/*
 * gaussian.js —— 高斯金字塔与 DoG 金字塔构建（张量化，运行在 WebGL/WebGPU 上）
 *
 * 对应参考实现 docs/SIFT参考代码.md 中 image_ops.cu 的高斯模糊与 sift_algorithm.cu 的金字塔构建。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.SiftTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.SiftTFJS = api;
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this), function (tf, SiftTFJS) {
  'use strict';

  /** 生成一维高斯核，返回 length=size 的 float32 张量 */
  function gaussianKernel1d(size, sigma) {
    var half = (size - 1) / 2;
    var x = tf.range(-half, half + 1, 1, 'float32');
    var k = tf.exp(x.square().div(-2 * sigma * sigma));
    var sum = k.sum();
    var out = k.div(sum);
    x.dispose(); k.dispose(); sum.dispose();
    return out;
  }

  /** 生成二维高斯核 [size, size] */
  function gaussianKernel2d(size, sigma) {
    var k1 = gaussianKernel1d(size, sigma);
    var k2 = tf.outerProduct(k1, k1);
    k1.dispose();
    var sum = k2.sum();
    var out = k2.div(sum);
    k2.dispose(); sum.dispose();
    return out;
  }

  /** 取不小于 sigma*6 的奇数核大小（至少 3） */
  function kernelSize(sigma) {
    var s = Math.max(3, Math.floor(sigma * 6));
    return s % 2 === 0 ? s + 1 : s;
  }

  /**
   * 高斯模糊：对单通道图像做卷积。
   * img: [1, H, W, 1] float32，取值 [0,1]
   */
  function blur(img, sigma) {
    var size = kernelSize(sigma);
    var k = gaussianKernel2d(size, sigma).reshape([size, size, 1, 1]);
    var out = tf.conv2d(img, k, 1, 'same');
    k.dispose();
    return out;
  }

  /** 下采样：行/列各取一半（对应参考实现的隔点采样） */
  function downsample(img) {
    var shape = img.shape; // [b,h,w,c]
    return tf.stridedSlice(img, [0, 0, 0, 0], shape, [1, 2, 2, 1]);
  }

  /** 上采样 2x（SIFT_IMG_DBL=1 时首层使用） */
  function upsample(img) {
    var shape = img.shape;
    return tf.image.resizeBilinear(img, [shape[1] * 2, shape[2] * 2]);
  }

  /**
   * 构建高斯金字塔。
   * @param {tf.Tensor} img  [1,H,W,1] float32 [0,1]
   * @param {object} opts { intvls=3, sigma=1.6, numOctaves=null, dbl=true, initSigma=0.5 }
   * @returns {Array<Array<tf.Tensor>>} pyramid[octave] = intvls+3 层模糊图
   */
  function buildGaussianPyramid(img, opts) {
    opts = opts || {};
    var intvls = opts.intvls != null ? opts.intvls : 3;
    var sigma = opts.sigma != null ? opts.sigma : 1.6;
    var dbl = opts.dbl !== false;
    var initSigma = opts.initSigma != null ? opts.initSigma : 0.5;

    var base = img;
    if (dbl) {
      // 原图上采样 2 倍后，其等效 sigma 变为 2*initSigma，需补模糊到 sigma
      base = upsample(base);
      var sigDiff = Math.sqrt(Math.max(0, sigma * sigma - (2 * initSigma) * (2 * initSigma)));
      if (sigDiff > 1e-6) base = blur(base, sigDiff);
    } else {
      var sd = Math.sqrt(Math.max(0, sigma * sigma - initSigma * initSigma));
      if (sd > 1e-6) base = blur(base, sd);
    }

    var bh = base.shape[1], bw = base.shape[2];
    var octaves = opts.numOctaves || Math.max(1, Math.floor(Math.log2(Math.min(bh, bw))) - 1);

    var pyramid = [];
    var cur = base;
    for (var o = 0; o < octaves; o++) {
      var levels = [cur];
      for (var i = 1; i <= intvls + 2; i++) {
        var sigPrev = sigma * Math.pow(2, (i - 1) / intvls);
        var sigTotal = sigma * Math.pow(2, i / intvls);
        var diff = Math.sqrt(Math.max(0, sigTotal * sigTotal - sigPrev * sigPrev));
        cur = blur(levels[i - 1], diff);
        levels.push(cur);
      }
      pyramid.push(levels);
      // 下一 octave 的首层 = 本 octave 第 intvls 层下采样 2 倍
      cur = downsample(levels[intvls]);
    }
    return pyramid;
  }

  /** 由高斯金字塔构建 DoG 金字塔：每对相邻层相减 */
  function buildDoGPyramid(gaussPyramid) {
    return gaussPyramid.map(function (levels) {
      var dog = [];
      for (var i = 0; i < levels.length - 1; i++) {
        dog.push(tf.sub(levels[i + 1], levels[i]));
      }
      return dog;
    });
  }

  SiftTFJS.gaussianKernel1d = gaussianKernel1d;
  SiftTFJS.gaussianKernel2d = gaussianKernel2d;
  SiftTFJS.blur = blur;
  SiftTFJS.downsample = downsample;
  SiftTFJS.upsample = upsample;
  SiftTFJS.buildGaussianPyramid = buildGaussianPyramid;
  SiftTFJS.buildDoGPyramid = buildDoGPyramid;

  return SiftTFJS;
});
