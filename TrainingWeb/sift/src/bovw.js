/*
 * bovw.js —— 基于 SIFT 描述子的 Bag-of-Visual-Words 训练与推理
 *
 * 「训练」管线：
 *   1. 收集训练集所有 SIFT 描述子 → k-means 聚类得到 K 个视觉单词（词表）
 *   2. 每张图编码为 K 维单词频次直方图（归一化）
 *   3. 按类别求平均直方图 → 类原型
 * 「推理」：新图编码 → 与各类原型做余弦相似度 → 最近类即预测。
 *
 * 这是在经典（不可训练）SIFT 之上构建的可训练图像分类器，对应工业场景的
 * 「模板/类别学习」。k-means 与编码均用张量化实现，可运行在 WebGL/WebGPU。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.SiftTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.SiftTFJS = api;
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this), function (tf, SiftTFJS) {
  'use strict';

  /** 将多个描述子 Float32Array 拼成一个大数组 */
  function stackDescriptors(descList) {
    var total = 0;
    descList.forEach(function (d) { total += d.length; });
    var N = total / 128;
    var all = new Float32Array(total);
    var off = 0;
    descList.forEach(function (d) { all.set(d, off); off += d.length; });
    return { data: all, N: N };
  }

  /**
   * k-means 训练视觉词表
   * @param {Array<Float32Array>} descList 训练集所有描述子（每条 N*128）
   * @param {number} K 单词数
   * @param {object} opts { iters=50 }
   */
  async function trainVocabulary(descList, K, opts) {
    opts = opts || {};
    var iters = opts.iters != null ? opts.iters : 50;
    var stacked = stackDescriptors(descList);
    if (stacked.N < K) throw new Error('描述子数量(' + stacked.N + ')小于词表大小(' + K + ')');

    var X = tf.tensor2d(stacked.data, [stacked.N, 128]);
    var perm = tf.util.createShuffledIndices(stacked.N);
    var centerIdx = Array.prototype.slice.call(perm, 0, K);
    var centers = tf.gather(X, centerIdx);

    for (var it = 0; it < iters; it++) {
      var x2 = X.square().sum(1).reshape([-1, 1]);
      var c2 = centers.square().sum(1).reshape([1, -1]);
      var cross = X.matMul(centers.transpose());
      var dist = x2.add(c2).sub(cross.mul(2)); // 无需开方，argmin 不变
      var assign = dist.argMin(1);
      var onehot = tf.oneHot(assign, K).toFloat();
      var counts = onehot.sum(0).reshape([K, 1]);
      var sums = onehot.transpose().matMul(X);
      var newCenters = sums.div(counts.add(1e-9));
      var empty = counts.less(1e-6).reshape([K, 1]);
      var updated = tf.where(empty, centers, newCenters);

      x2.dispose(); c2.dispose(); cross.dispose(); dist.dispose();
      assign.dispose(); onehot.dispose(); counts.dispose(); sums.dispose();
      newCenters.dispose(); empty.dispose(); centers.dispose();
      centers = updated;

      if (typeof tf.nextFrame === 'function') await tf.nextFrame();
    }

    var arr = centers.dataSync();
    var Kk = centers.shape[0];
    centers.dispose(); X.dispose();
    return { centers: new Float32Array(arr), K: Kk };
  }

  /** 把一张图的 SIFT 特征编码为 K 维归一化词频直方图 */
  function encodeImage(features, vocab) {
    if (!features.numFeatures) return new Float32Array(vocab.K);
    return tf.tidy(function () {
      var X = tf.tensor2d(features.descriptors, [features.numFeatures, 128]);
      var C = tf.tensor2d(vocab.centers, [vocab.K, 128]);
      var x2 = X.square().sum(1).reshape([-1, 1]);
      var c2 = C.square().sum(1).reshape([1, -1]);
      var cross = X.matMul(C.transpose());
      var dist = x2.add(c2).sub(cross.mul(2));
      var assign = dist.argMin(1);
      var hist = tf.oneHot(assign, vocab.K).toFloat().sum(0);
      var norm = hist.sum().add(1e-9);
      return hist.div(norm).dataSync();
    });
  }

  /**
   * 训练分类器：词表 + 每类原型直方图
   * @param {Array<{label:string, features:object}>} samples 训练样本（特征已提取）
   * @param {object} opts { vocabSize=64, iters=50 }
   */
  async function trainClassifier(samples, opts) {
    opts = opts || {};
    var K = opts.vocabSize || 64;
    var descList = samples.map(function (s) { return s.features.descriptors; });
    var vocab = await trainVocabulary(descList, K, opts);

    var byClass = {};
    samples.forEach(function (s) {
      var h = encodeImage(s.features, vocab);
      if (!byClass[s.label]) byClass[s.label] = { sum: new Float32Array(K), count: 0 };
      for (var i = 0; i < K; i++) byClass[s.label].sum[i] += h[i];
      byClass[s.label].count++;
    });
    var prototypes = {};
    Object.keys(byClass).forEach(function (lbl) {
      var p = new Float32Array(K);
      for (var i = 0; i < K; i++) p[i] = byClass[lbl].sum[i] / byClass[lbl].count;
      prototypes[lbl] = p;
    });
    return { vocab: vocab, prototypes: prototypes, K: K, labels: Object.keys(prototypes) };
  }

  /** 推理：返回最近类原型（余弦相似度） */
  function classify(features, classifier) {
    var h = encodeImage(features, classifier.vocab);
    var labels = classifier.labels;
    var scores = {};
    var best = null, bestScore = -1;
    var nh = 0;
    for (var i = 0; i < classifier.K; i++) nh += h[i] * h[i];
    nh = Math.sqrt(nh) + 1e-12;
    labels.forEach(function (lbl) {
      var p = classifier.prototypes[lbl];
      var dot = 0, np = 0;
      for (var i = 0; i < classifier.K; i++) { dot += h[i] * p[i]; np += p[i] * p[i]; }
      var cos = dot / (nh * (Math.sqrt(np) + 1e-12));
      scores[lbl] = cos;
      if (cos > bestScore) { bestScore = cos; best = lbl; }
    });
    return { label: best, score: bestScore, scores: scores };
  }

  /** 序列化分类器（便于缓存到 localStorage / 文件） */
  function serializeClassifier(classifier) {
    var protos = {};
    Object.keys(classifier.prototypes).forEach(function (lbl) {
      protos[lbl] = Array.prototype.slice.call(classifier.prototypes[lbl]);
    });
    return JSON.stringify({
      K: classifier.K,
      labels: classifier.labels,
      vocab: Array.prototype.slice.call(classifier.vocab.centers),
      prototypes: protos
    });
  }
  function deserializeClassifier(json) {
    var obj = typeof json === 'string' ? JSON.parse(json) : json;
    var protos = {};
    Object.keys(obj.prototypes).forEach(function (lbl) { protos[lbl] = new Float32Array(obj.prototypes[lbl]); });
    return {
      K: obj.K,
      labels: obj.labels,
      vocab: { centers: new Float32Array(obj.vocab), K: obj.K },
      prototypes: protos
    };
  }

  SiftTFJS.trainVocabulary = trainVocabulary;
  SiftTFJS.encodeImage = encodeImage;
  SiftTFJS.trainClassifier = trainClassifier;
  SiftTFJS.classify = classify;
  SiftTFJS.serializeClassifier = serializeClassifier;
  SiftTFJS.deserializeClassifier = deserializeClassifier;

  return SiftTFJS;
});
