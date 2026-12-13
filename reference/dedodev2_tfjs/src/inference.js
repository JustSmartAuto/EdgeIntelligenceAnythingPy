/*
 * inference.js —— 推理：从 logit 图取 top-k 关键点（对应文档 6.1 节 detect）
 *
 *   logit = model(img);  prob = sigmoid(logit);
 *   score = NMS_h(prob)（可选，3.4 节：推理期 NMS 会略降性能，默认关闭）
 *   keypoints = TopK(score, k)
 *
 * 坐标约定: 与输入张量像素坐标一致（x 向右、y 向下），未做任何尺度还原。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  var DL = api;

  /** 把多种输入统一成 [1,H,W,3] 的 [0,1] 浮点张量（返回新张量，调用方负责 dispose） */
  function preprocess(source) {
    var internal = false;
    var t;
    if (source && source.shape && source.shape.length === 4) {
      t = source;
    } else if (source && source.shape && source.shape.length === 3) {
      t = tf.expandDims(source, 0);
      internal = true;
    } else if (typeof tf.browser !== 'undefined' && tf.browser.fromPixels) {
      t = tf.expandDims(tf.browser.fromPixels(source), 0); // canvas / img / ImageData
      internal = true;
    } else {
      throw new Error('preprocess 无法识别输入类型');
    }
    var f = t.toFloat();
    if (internal) t.dispose();
    // 若像素值落在 0..255 区间则归一化到 [0,1]
    var mx = f.max();
    var isByte = mx.dataSync()[0] > 1.5;
    mx.dispose();
    if (isByte) {
      var n = f.div(255);
      f.dispose();
      return n;
    }
    return f;
  }

  /**
   * 检测关键点
   * @param {Detector} model
   * @param {*} source [1,H,W,3] / [H,W,3] / canvas / img
   * @param {object} opts { k=1024, nms=false, nmsH=3, dispose=true }
   * @returns {{keypoints:Array<{x,y,score}>, width:number, height:number}}
   */
  function detect(model, source, opts) {
    opts = opts || {};
    var k = opts.k != null ? opts.k : 1024;
    var useNms = opts.nms === true;
    var nmsH = opts.nmsH != null ? opts.nmsH : 3;

    var x = preprocess(source);
    var logits = model.forward(x);
    var prob = tf.sigmoid(logits);
    var score = useNms ? DL.nms2d(prob, nmsH) : prob;
    var res = DL.topkPoints(score, k);

    var H = x.shape[1], W = x.shape[2];
    var kps = res[0].points.map(function (pt, i) {
      return { x: pt[0], y: pt[1], score: res[0].scores[i] };
    });
    // 按得分降序
    kps.sort(function (a, b) { return b.score - a.score; });

    if (score !== prob) score.dispose();
    prob.dispose();
    logits.dispose();
    x.dispose();

    return { keypoints: kps, width: W, height: H };
  }

  /**
   * 只返回概率热力图（用于可视化），调用方负责 dispose
   * @returns {tf.Tensor3D} [H,W]
   */
  function probabilityMap(model, source, opts) {
    var x = preprocess(source);
    var out = tf.tidy(function () {
      var logits = model.forward(x);
      return tf.sigmoid(logits).squeeze([0, 3]);
    });
    x.dispose();
    return out;
  }

  api.preprocess = preprocess;
  api.detect = detect;
  api.probabilityMap = probabilityMap;

  return api;
});
