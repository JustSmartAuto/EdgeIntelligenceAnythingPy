/*
 * losses.js —— 检测损失
 *
 *   L_det = CE(p_fθ, p̂) + λ_cov · L_coverage            （文档 2.1 节）
 *   L_coverage = CE(N(0,σ²) * p_fθ, N(0,σ²) * p_MVS), σ = 12.5 px （式 1）
 *
 * CE 均使用逐像素平均的二元交叉熵；CE(p_fθ, p̂) 内部用 logits 形式以保证数值稳定。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  var DL = api;

  /** 数值稳定的 sigmoid 交叉熵（logits 形式，逐像素平均） */
  function bceWithLogits(logits, target) {
    return tf.tidy(function () {
      var maxVal = tf.maximum(logits, 0);
      // log(1 + exp(-|x|))
      var logTerm = tf.log1p(tf.exp(tf.neg(tf.abs(logits))));
      return maxVal.sub(logits.mul(target)).add(logTerm).mean();
    });
  }

  /** 普通概率形式的二元交叉熵（逐像素平均） */
  function binaryCrossEntropy(prob, target) {
    return tf.tidy(function () {
      var p = tf.clipByValue(prob, 1e-6, 1 - 1e-6);
      var loss = target.mul(tf.log(p)).add(tf.sub(1, target).mul(tf.log(tf.sub(1, p))));
      return tf.neg(loss.mean());
    });
  }

  /**
   * 覆盖率正则（式 1）：让预测概率在 MVS 区域上铺开
   * @param {tf.Tensor4D} prob 预测概率 [B,H,W,1]
   * @param {tf.Tensor4D} mvs  MVS 掩码 [B,H,W,1]
   * @param {number} sigma 默认 12.5 px
   */
  function coverageLoss(prob, mvs, sigma) {
    sigma = sigma || 12.5;
    return tf.tidy(function () {
      var sp = DL.gaussianBlur(prob, sigma);
      var sm = DL.gaussianBlur(mvs, sigma);
      return binaryCrossEntropy(sp, tf.clipByValue(sm, 0, 1));
    });
  }

  /**
   * 总检测损失
   * @param {object} p { logitA, logitB, tgtA, tgtB, mvsA, mvsB, wCov=1.0, covSigma=12.5 }
   * @returns {{total: tf.Scalar, ce: tf.Scalar, cov: tf.Scalar}}
   */
  function detectorLoss(p) {
    var wCov = p.wCov != null ? p.wCov : 1.0;
    var sigma = p.covSigma != null ? p.covSigma : 12.5;
    var ceA = bceWithLogits(p.logitA, p.tgtA);
    var ceB = bceWithLogits(p.logitB, p.tgtB);
    var ce = tf.tidy(function () { return ceA.add(ceB).mul(0.5); });
    ceA.dispose(); ceB.dispose();

    var pA = tf.sigmoid(p.logitA);
    var pB = tf.sigmoid(p.logitB);
    var covA = coverageLoss(pA, p.mvsA, sigma);
    var covB = coverageLoss(pB, p.mvsB, sigma);
    var cov = tf.tidy(function () { return covA.add(covB).mul(0.5); });
    covA.dispose(); covB.dispose();
    pA.dispose(); pB.dispose();

    var total = tf.tidy(function () { return ce.add(cov.mul(wCov)); });
    return { total: total, ce: ce, cov: cov };
  }

  api.bceWithLogits = bceWithLogits;
  api.binaryCrossEntropy = binaryCrossEntropy;
  api.coverageLoss = coverageLoss;
  api.detectorLoss = detectorLoss;

  return api;
});
