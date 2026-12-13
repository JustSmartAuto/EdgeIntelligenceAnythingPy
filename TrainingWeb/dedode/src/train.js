/*
 * train.js —— 训练循环（对应文档第 6 节 train_one_epoch）
 *
 * 关键设定:
 *   - 编码器 lr = 2e-5，解码器 lr = 1e-4（3.4 节）
 *   - 10k 图像对即可（3.2 节；原版 800k 会过拟合可重复性指标）
 *   - 训练期 NMS h=3 + 逐对 top-k=1024（3.1 / 3.3 节）
 *   - 每次迭代: 增强 → 前向 → 生成目标 → 检测损失 → 分组反向更新
 *
 * 数据接口: 调用方提供 batchFn()，返回
 *   { imgA, imgB: [1,H,W,3], mvsA, mvsB: [1,H,W,1],
 *     ptsA, ptsB: [[x,y],...], corr: [[iA,iB],...],
 *     gridBA, gridAB: [1,H,W,2] }
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  var DL = api;

  /** 创建分组优化器 */
  function createOptimizers(opts) {
    opts = opts || {};
    return {
      encoder: tf.train.adam(opts.lrEncoder != null ? opts.lrEncoder : 2e-5),
      decoder: tf.train.adam(opts.lrDecoder != null ? opts.lrDecoder : 1e-4),
      weightDecay: opts.weightDecay != null ? opts.weightDecay : 0,
      wCov: opts.wCov != null ? opts.wCov : 1.0,
      covSigma: opts.covSigma != null ? opts.covSigma : 12.5,
      k: opts.k != null ? opts.k : 1024,
      nmsH: opts.nmsH != null ? opts.nmsH : 3,
      priorStrength: opts.priorStrength != null ? opts.priorStrength : 50,
      priorSigma: opts.priorSigma != null ? opts.priorSigma : 0.5
    };
  }

  /** 按变量名把梯度分成 encoder / decoder 两组，并可选解耦权重衰减 */
  function splitGradients(grads, model, weightDecay) {
    var encNames = {};
    model.encoderParams().forEach(function (p) { encNames[p.variable.name] = p.variable; });
    var decNames = {};
    model.decoderParams().forEach(function (p) { decNames[p.variable.name] = p.variable; });

    var encGrads = {};
    var decGrads = {};
    Object.keys(grads).forEach(function (name) {
      var g = grads[name];
      var v = encNames[name] || decNames[name];
      var gg = g;
      if (weightDecay > 0 && v) {
        gg = tf.tidy(function () { return g.add(v.mul(weightDecay)); });
        g.dispose();
      }
      if (encNames[name]) encGrads[name] = gg;
      else if (decNames[name]) decGrads[name] = gg;
      else gg.dispose();
    });
    return { encGrads: encGrads, decGrads: decGrads };
  }

  /**
   * 单步训练
   * @param {Detector} model
   * @param {object} opt createOptimizers 的返回值
   * @param {object} batch 见文件头数据接口
   * @param {object} extra { augment:bool, rng }
   * @returns {{loss:number, ce:number, cov:number}}
   */
  function trainStep(model, opt, batch, extra) {
    extra = extra || {};
    var b = batch;
    var trash = [];

    if (extra.augment !== false) {
      var aug = DL.augmentPair({
        imgA: batch.imgA, imgB: batch.imgB,
        mvsA: batch.mvsA, mvsB: batch.mvsB,
        ptsA: batch.ptsA || [], ptsB: batch.ptsB || [],
        gridBA: batch.gridBA, gridAB: batch.gridAB
      }, { rng: extra.rng });
      b = {
        imgA: aug.imgA, imgB: aug.imgB,
        mvsA: aug.mvsA, mvsB: aug.mvsB,
        ptsA: aug.ptsA, ptsB: aug.ptsB,
        corr: batch.corr,
        gridBA: aug.gridBA, gridAB: aug.gridAB
      };
      trash.push(aug.imgA, aug.imgB);
      if (aug.mvsA) trash.push(aug.mvsA);
      if (aug.mvsB) trash.push(aug.mvsB);
      if (aug.gridBA) trash.push(aug.gridBA);
      if (aug.gridAB) trash.push(aug.gridAB);
    }

    var lossRefs = {};
    var res = tf.variableGrads(function () {
      var lA = model.forward(b.imgA); trash.push(lA);
      var lB = model.forward(b.imgB); trash.push(lB);

      var H = lA.shape[1], W = lA.shape[2];
      var t = DL.makeTarget({
        logitA: lA, logitB: lB,
        ptsA: b.ptsA, ptsB: b.ptsB, corr: b.corr,
        gridBA: b.gridBA, gridAB: b.gridAB,
        k: opt.k, h: opt.nmsH,
        priorStrength: opt.priorStrength, priorSigma: opt.priorSigma
      });
      trash.push(t.tgtA, t.tgtB, t.priorA, t.priorB, t.pA, t.pB);

      var loss = DL.detectorLoss({
        logitA: lA, logitB: lB, tgtA: t.tgtA, tgtB: t.tgtB,
        mvsA: b.mvsA, mvsB: b.mvsB,
        wCov: opt.wCov, covSigma: opt.covSigma
      });
      // 梯度作用域内的中间张量会在作用域结束时回收，故先取值
      lossRefs.ce = loss.ce.dataSync()[0];
      lossRefs.cov = loss.cov.dataSync()[0];
      return loss.total;
    }, model.variables());

    var lossVal = res.value.dataSync()[0];
    res.value.dispose();

    var split = splitGradients(res.grads, model, opt.weightDecay);
    if (Object.keys(split.encGrads).length) opt.encoder.applyGradients(split.encGrads);
    if (Object.keys(split.decGrads).length) opt.decoder.applyGradients(split.decGrads);
    Object.keys(split.encGrads).forEach(function (k) { split.encGrads[k].dispose(); });
    Object.keys(split.decGrads).forEach(function (k) { split.decGrads[k].dispose(); });

    tf.dispose(trash);
    return { loss: lossVal, ce: lossRefs.ce, cov: lossRefs.cov };
  }

  /**
   * 训练循环
   * @param {Detector} model
   * @param {function} batchFn 生成 batch
   * @param {object} opts { steps=10000, logEvery=50, onLog, ...createOptimizers }
   */
  async function train(model, batchFn, opts) {
    opts = opts || {};
    var steps = opts.steps != null ? opts.steps : 10000;
    var logEvery = opts.logEvery != null ? opts.logEvery : 50;
    var opt = createOptimizers(opts);
    var history = [];

    for (var i = 0; i < steps; i++) {
      var batch = await batchFn(i);
      var r = trainStep(model, opt, batch, { augment: opts.augment, rng: opts.rng });
      tf.dispose(batch);
      history.push(r);
      if (logEvery > 0 && (i % logEvery === 0 || i === steps - 1)) {
        var msg = 'iter ' + (i + 1) + '/' + steps +
          '  loss=' + r.loss.toFixed(4) + '  ce=' + r.ce.toFixed(4) + '  cov=' + r.cov.toFixed(4);
        if (opts.onLog) opts.onLog(msg); else if (typeof console !== 'undefined') console.log(msg);
      }
      if (typeof tf.nextFrame === 'function' && i % 10 === 9) await tf.nextFrame();
    }
    return history;
  }

  api.createOptimizers = createOptimizers;
  api.splitGradients = splitGradients;
  api.trainStep = trainStep;
  api.train = train;

  return api;
});
