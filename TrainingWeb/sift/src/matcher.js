/*
 * matcher.js —— SIFT 特征匹配、相似度评分与模板缓存评估器
 *
 * 对齐参考实现 docs/SIFT参考代码.md：
 *   - Lowe 比率测试阈值 ratioThresh = 0.75
 *   - similarity = 1 - exp(-3 * (matches / minFeatures))，截断到 [0,1]
 *   - ImageSimilarityEvaluator：按 label 缓存模板特征（对应 TemplateCache）
 * 距离矩阵用张量化实现（tf.matMul 展开），对应 CUDA 的 descriptor_distances_kernel。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.SiftTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.SiftTFJS = api;
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this), function (tf, SiftTFJS) {
  'use strict';

  var DEFAULT_RATIO = 0.75;

  function descShape(feat) { return [feat.numFeatures, 128]; }

  /** 计算 [N,M] 欧氏距离矩阵（张量化） */
  function distanceMatrix(featA, featB) {
    var a = tf.tensor2d(featA.descriptors, descShape(featA));
    var b = tf.tensor2d(featB.descriptors, descShape(featB));
    var a2 = a.square().sum(1).reshape([-1, 1]);
    var b2 = b.square().sum(1).reshape([1, -1]);
    var cross = a.matMul(b.transpose());
    var dist = tf.sqrt(tf.relu(a2.add(b2).sub(cross.mul(2))).add(1e-12));
    a.dispose(); b.dispose(); a2.dispose(); b2.dispose(); cross.dispose();
    return dist;
  }

  /** 通过 Lowe 比率测试的匹配数量 */
  function countMatches(featA, featB, ratioThr) {
    ratioThr = ratioThr != null ? ratioThr : DEFAULT_RATIO;
    if (!featA.numFeatures || !featB.numFeatures) return 0;
    return tf.tidy(function () {
      var dist = distanceMatrix(featA, featB);
      var topk = tf.topk(tf.neg(dist), 2);
      var best = tf.neg(topk.values.slice([0, 0], [-1, 1])).squeeze([1]);
      var second = tf.neg(topk.values.slice([0, 1], [-1, 1])).squeeze([1]);
      var ratio = best.div(second.add(1e-12));
      return ratio.less(ratioThr).sum().dataSync()[0];
    });
  }

  /** 通过比率测试的匹配对列表 [{aIdx, bIdx, dist}] */
  function matchPairs(featA, featB, ratioThr) {
    ratioThr = ratioThr != null ? ratioThr : DEFAULT_RATIO;
    if (!featA.numFeatures || !featB.numFeatures) return [];
    return tf.tidy(function () {
      var dist = distanceMatrix(featA, featB);
      var topk = tf.topk(tf.neg(dist), 2);
      var bestVal = tf.neg(topk.values.slice([0, 0], [-1, 1])).squeeze([1]);
      var secondVal = tf.neg(topk.values.slice([0, 1], [-1, 1])).squeeze([1]);
      var bestIdx = topk.indices.slice([0, 0], [-1, 1]).squeeze([1]);
      var mask = bestVal.div(secondVal.add(1e-12)).less(ratioThr);
      var maskArr = mask.dataSync();
      var idxArr = bestIdx.dataSync();
      var valArr = bestVal.dataSync();
      var pairs = [];
      for (var i = 0; i < maskArr.length; i++) {
        if (maskArr[i]) pairs.push({ aIdx: i, bIdx: idxArr[i], dist: valArr[i] });
      }
      return pairs;
    });
  }

  /** 相似度评分（对齐参考实现 sift_matcher_compute_similarity） */
  function computeSimilarity(featA, featB, ratioThr) {
    var matches = countMatches(featA, featB, ratioThr);
    var minF = Math.min(featA.numFeatures, featB.numFeatures);
    if (minF === 0) return 0;
    var r = matches / minF;
    var score = 1 - Math.exp(-3 * r);
    return Math.max(0, Math.min(1, score));
  }

  /** 图像相似度评估器：按 label 缓存模板特征（对应 TemplateCache / ImageSimilarityEvaluator） */
  function ImageSimilarityEvaluator() {
    this.cache = new Map();
  }
  ImageSimilarityEvaluator.prototype.preloadTemplate = function (label, features) {
    this.cache.set(label, { descriptors: features.descriptors, numFeatures: features.numFeatures });
  };
  ImageSimilarityEvaluator.prototype.hasTemplate = function (label) { return this.cache.has(label); };
  ImageSimilarityEvaluator.prototype.clear = function (label) { this.cache.delete(label); };
  ImageSimilarityEvaluator.prototype.clearAll = function () { this.cache.clear(); };
  ImageSimilarityEvaluator.prototype.labels = function () { return Array.from(this.cache.keys()); };

  /** 用已提取的特征评估（同步） */
  ImageSimilarityEvaluator.prototype.evaluate = function (currentFeatures, label, templateFeatures) {
    if (templateFeatures) this.preloadTemplate(label, templateFeatures);
    var tpl = this.cache.get(label);
    if (!tpl) return 0;
    return computeSimilarity(currentFeatures, tpl);
  };

  /** 从图像评估（异步，自动提取当前特征；传 templateSource 则首次加载并缓存模板） */
  ImageSimilarityEvaluator.prototype.evaluateFromImages = async function (currentSource, label, opts, templateSource) {
    var cur = await SiftTFJS.extractFeatures(currentSource, opts);
    if (templateSource) {
      var tpl = await SiftTFJS.extractFeatures(templateSource, opts);
      this.preloadTemplate(label, tpl);
    }
    return { similarity: this.evaluate(cur, label), currentFeatures: cur };
  };

  /** 对应 C# CudaSift.CompareImages：两张图直接比较 */
  async function compareImages(sourceA, sourceB, opts) {
    var fa = await SiftTFJS.extractFeatures(sourceA, opts);
    var fb = await SiftTFJS.extractFeatures(sourceB, opts);
    var pairs = matchPairs(fa, fb, opts && opts.ratioThr);
    return {
      similarity: computeSimilarity(fa, fb, opts && opts.ratioThr),
      matches: pairs.length,
      pairs: pairs,
      featuresA: fa,
      featuresB: fb
    };
  }

  SiftTFJS.distanceMatrix = distanceMatrix;
  SiftTFJS.countMatches = countMatches;
  SiftTFJS.matchPairs = matchPairs;
  SiftTFJS.computeSimilarity = computeSimilarity;
  SiftTFJS.ImageSimilarityEvaluator = ImageSimilarityEvaluator;
  SiftTFJS.compareImages = compareImages;

  return SiftTFJS;
});
