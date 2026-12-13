/*
 * sift.js —— SIFT 特征提取主流程（张量化极值检测 + 逐关键点方向/描述子）
 *
 * 算法常量对齐参考实现 docs/SIFT参考代码.md（sift_algorithm.cu）：
 *   SIFT_INTVLS=3, SIFT_SIGMA=1.6, SIFT_CONTR_THR=0.04, SIFT_CURV_THR=10,
 *   SIFT_IMG_DBL=1, SIFT_IMG_BORDER=5, SIFT_MAX_INTERP_STEPS=5,
 *   SIFT_ORI_HIST_BINS=36, SIFT_ORI_SIG_FCTR=1.5, SIFT_ORI_RADIUS=4.5,
 *   SIFT_ORI_SMOOTH_PASSES=2, SIFT_ORI_PEAK_RATIO=0.8,
 *   SIFT_DESCR_WIDTH=4, SIFT_DESCR_HIST_BINS=8, SIFT_DESCR_SCL_FCTR=3.0,
 *   SIFT_DESCR_MAG_THR=0.2, SIFT_INT_DESCR_FCTR=512.0
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.SiftTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.SiftTFJS = api;
})(typeof self !== 'undefined' ? self : (typeof globalThis !== 'undefined' ? globalThis : this), function (tf, SiftTFJS) {
  'use strict';

  var C = {
    INTVLS: 3, SIGMA: 1.6, CONTR_THR: 0.04, CURV_THR: 10,
    IMG_DBL: 1, IMG_BORDER: 5, MAX_INTERP_STEPS: 5,
    ORI_HIST_BINS: 36, ORI_SIG_FCTR: 1.5,
    ORI_RADIUS: 3.0 * 1.5, ORI_SMOOTH_PASSES: 2, ORI_PEAK_RATIO: 0.8,
    DESCR_WIDTH: 4, DESCR_HIST_BINS: 8, DESCR_SCL_FCTR: 3.0,
    DESCR_MAG_THR: 0.2, INT_DESCR_FCTR: 512.0,
    DESCR_DIM: 128
  };

  /* ---------------- 工具：3x3 矩阵 ---------------- */
  function det3(a, b, c, d, e, f, g, h, i) {
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  }
  // 逆矩阵（行优先 9 元素），已知 det
  function inv3(a, b, c, d, e, f, g, h, i, det) {
    var invDet = 1 / det;
    return [
      (e * i - f * h) * invDet, (c * h - b * i) * invDet, (b * f - c * e) * invDet,
      (f * g - d * i) * invDet, (a * i - c * g) * invDet, (c * d - a * f) * invDet,
      (d * h - e * g) * invDet, (b * g - a * h) * invDet, (a * e - b * d) * invDet
    ];
  }
  // 3x3x3 cube 的线性索引，顺序 (ds, dy, dx) ∈ [0..2]
  function cubeAt(ds, dy, dx) { return ds * 9 + dy * 3 + dx; }

  function disposePyramid(pyr) {
    pyr.forEach(function (levels) { levels.forEach(function (t) { if (t) t.dispose(); }); });
  }

  /* ---------------- 图像 -> [1,H,W,1] float32 [0,1] ---------------- */
  function toGrayTensor(source, opts) {
    opts = opts || {};
    if (source instanceof tf.Tensor) {
      var t = source.toFloat();
      if (t.rank === 2) t = t.expandDims(0).expandDims(-1);
      else if (t.rank === 3) t = t.expandDims(0);
      else if (t.rank === 4 && t.shape[3] > 1) {
        // 取灰度（ITU-R BT.601）
        var r = t.slice([0, 0, 0, 0], [-1, -1, -1, 1]);
        var g = t.slice([0, 0, 0, 1], [-1, -1, -1, 1]);
        var b = t.slice([0, 0, 0, 2], [-1, -1, -1, 1]);
        t = r.mul(0.299).add(g.mul(0.587)).add(b.mul(0.114));
      }
      return t;
    }
    if (typeof document === 'undefined') {
      throw new Error('toGrayTensor: 浏览器外请传入 tf.Tensor');
    }
    var canvas = document.createElement('canvas');
    var iw = source.naturalWidth || source.width;
    var ih = source.naturalHeight || source.height;
    var scale = 1;
    if (opts.maxDim && Math.max(iw, ih) > opts.maxDim) {
      scale = opts.maxDim / Math.max(iw, ih);
    }
    canvas.width = Math.max(1, Math.round(iw * scale));
    canvas.height = Math.max(1, Math.round(ih * scale));
    var ctx = canvas.getContext('2d');
    ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
    var img = tf.browser.fromPixels(canvas, 1).toFloat().div(255).expandDims(0);
    return img;
  }

  /* ---------------- 单层梯度（mag + ori） ---------------- */
  function gradLevel(img) {
    var sx = tf.tensor2d([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).reshape([3, 3, 1, 1]);
    var sy = tf.tensor2d([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).reshape([3, 3, 1, 1]);
    var gx = tf.conv2d(img, sx, 1, 'same');
    var gy = tf.conv2d(img, sy, 1, 'same');
    var mag = tf.sqrt(gx.square().add(gy.square()).add(1e-12));
    var ori = tf.atan2(gy, gx); // [-pi, pi]
    var h = img.shape[1], w = img.shape[2];
    var magArr = mag.dataSync();
    var oriArr = ori.dataSync();
    sx.dispose(); sy.dispose(); gx.dispose(); gy.dispose(); mag.dispose(); ori.dispose();
    return { mag: magArr, ori: oriArr, h: h, w: w };
  }

  /* ---------------- 张量化极值检测 ---------------- */
  // 说明：tfjs 的单参数 tf.where 不返回坐标（需异步 whereAsync）。
  // 这里改为对 bool 掩码做一次同步 dataSync，再在 JS 中遍历取坐标，
  // 小图（<512）的 bool 数组仅几十万字节，开销可忽略，且保持整体同步以兼容 tf.tidy。
  function detectExtrema(stack, S, H, W, border) {
    var maxMask = tf.maxPool3d(stack, [3, 3, 3], 1, 'same');
    var neg = tf.neg(stack);
    var minMask = tf.neg(tf.maxPool3d(neg, [3, 3, 3], 1, 'same'));
    var isMax = stack.equal(maxMask);
    var isMin = stack.equal(minMask);
    var extrema = tf.logicalOr(isMax, isMin);

    var depthBuf = tf.buffer([1, S, 1, 1, 1], 'bool');
    for (var s = 1; s <= S - 2; s++) depthBuf.set(true, 0, s, 0, 0, 0);
    var depthMask = depthBuf.toTensor();

    var borderBuf = tf.buffer([1, 1, H, W, 1], 'bool');
    for (var y = border; y < H - border; y++) {
      for (var x = border; x < W - border; x++) borderBuf.set(true, 0, 0, y, x, 0);
    }
    var borderMask = borderBuf.toTensor();

    var selected = tf.logicalAnd(extrema, tf.logicalAnd(depthMask, borderMask));
    var selArr = selected.dataSync(); // Uint8，true=1，布局 [1,S,H,W,1]

    maxMask.dispose(); neg.dispose(); minMask.dispose();
    isMax.dispose(); isMin.dispose(); extrema.dispose();
    depthMask.dispose(); borderMask.dispose(); selected.dispose();

    var out = [];
    var idx = 0;
    for (var s2 = 0; s2 < S; s2++) {
      for (var y2 = 0; y2 < H; y2++) {
        for (var x2 = 0; x2 < W; x2++) {
          if (selArr[idx]) out.push({ s: s2, y: y2, x: x2 });
          idx++;
        }
      }
    }
    return out;
  }

  /* ---------------- 关键点亚像素细化 + 对比度/边缘滤波 ---------------- */
  // stackArr: DoG 金字塔当前 octave 展平后的 Float32Array，布局 [1,S,H,W,1]
  function refineCandidate(stackArr, cand, S, H, W, border, contrastThr, curvThr) {
    var s = cand.s, y = cand.y, x = cand.x;
    function c(ds, dy, dx) { return stackArr[((s + ds) * H + (y + dy)) * W + (x + dx)]; }
    for (var step = 0; step < C.MAX_INTERP_STEPS; step++) {
      if (s < 1 || s > S - 2 || y < border || y >= H - border || x < border || x >= W - border) return null;

      var gs = (c(1, 0, 0) - c(-1, 0, 0)) / 2;
      var gy = (c(0, 1, 0) - c(0, -1, 0)) / 2;
      var gx = (c(0, 0, 1) - c(0, 0, -1)) / 2;

      var hss = c(1, 0, 0) + c(-1, 0, 0) - 2 * c(0, 0, 0);
      var hyy = c(0, 1, 0) + c(0, -1, 0) - 2 * c(0, 0, 0);
      var hxx = c(0, 0, 1) + c(0, 0, -1) - 2 * c(0, 0, 0);
      var hsy = (c(1, 1, 0) - c(1, -1, 0) - c(-1, 1, 0) + c(-1, -1, 0)) / 4;
      var hsx = (c(1, 0, 1) - c(1, 0, -1) - c(-1, 0, 1) + c(-1, 0, -1)) / 4;
      var hyx = (c(0, 1, 1) - c(0, 1, -1) - c(0, -1, 1) + c(0, -1, -1)) / 4;

      var detH = det3(hss, hsy, hsx, hsy, hyy, hyx, hsx, hyx, hxx);
      if (Math.abs(detH) < 1e-12) return null;
      var inv = inv3(hss, hsy, hsx, hsy, hyy, hyx, hsx, hyx, hxx, detH);

      var os = -(inv[0] * gs + inv[1] * gy + inv[2] * gx);
      var oy = -(inv[3] * gs + inv[4] * gy + inv[5] * gx);
      var ox = -(inv[6] * gs + inv[7] * gy + inv[8] * gx);

      // 对比度：|D + 0.5 * g·offset|
      var dHat = c(0, 0, 0) + 0.5 * (gs * os + gy * oy + gx * ox);
      if (Math.abs(dHat) < contrastThr) return null;

      // 边缘响应（x,y 平面 Hessian）
      var tr = hxx + hyy;
      var det2 = hxx * hyy - hyx * hyx;
      if (det2 <= 0) return null;
      var curv = (tr * tr) / det2;
      if (curv >= (curvThr + 1) * (curvThr + 1) / curvThr) return null;

      if (Math.abs(os) < 0.5 && Math.abs(oy) < 0.5 && Math.abs(ox) < 0.5) {
        return { x: x + ox, y: y + oy, s: s, val: dHat };
      }
      x += Math.round(ox); y += Math.round(oy); s += Math.round(os);
    }
    return null;
  }

  /* ---------------- 方向赋值 ---------------- */
  function smoothCircular(hist, bins) {
    var out = new Array(bins);
    for (var i = 0; i < bins; i++) {
      out[i] = (hist[(i - 1 + bins) % bins] + hist[i] + hist[(i + 1) % bins]) / 3;
    }
    return out;
  }

  function assignOrientations(kp, mag, ori, W, H) {
    var bins = C.ORI_HIST_BINS;
    var rad = Math.round(C.ORI_RADIUS * kp.sclOctv);
    var sigmaW = C.ORI_SIG_FCTR * kp.sclOctv;
    var hist = new Array(bins).fill(0);
    var x = Math.round(kp.x), y = Math.round(kp.y);
    for (var dy = -rad; dy <= rad; dy++) {
      for (var dx = -rad; dx <= rad; dx++) {
        if (dx * dx + dy * dy > rad * rad) continue;
        var yy = y + dy, xx = x + dx;
        if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
        var m = mag[yy * W + xx];
        if (m <= 0) continue;
        var o = ori[yy * W + xx];
        var bin = Math.floor(((o + Math.PI) / (2 * Math.PI)) * bins) % bins;
        if (bin < 0) bin += bins;
        hist[bin] += m * Math.exp(-(dx * dx + dy * dy) / (2 * sigmaW * sigmaW));
      }
    }
    for (var p = 0; p < C.ORI_SMOOTH_PASSES; p++) hist = smoothCircular(hist, bins);
    var omax = 0;
    for (var b = 0; b < bins; b++) if (hist[b] > omax) omax = hist[b];
    if (omax <= 0) return [];
    var peaks = [];
    for (var b2 = 0; b2 < bins; b2++) {
      var prev = hist[(b2 - 1 + bins) % bins], next = hist[(b2 + 1) % bins];
      if (hist[b2] >= prev && hist[b2] >= next && hist[b2] >= C.ORI_PEAK_RATIO * omax) {
        var denom = prev - 2 * hist[b2] + next;
        var offset = denom !== 0 ? 0.5 * (prev - next) / denom : 0;
        var angle = 2 * Math.PI * ((b2 + 0.5 + offset) / bins) - Math.PI;
        peaks.push(angle);
      }
    }
    return peaks;
  }

  /* ---------------- 128 维描述子（三线性插值） ---------------- */
  function computeDescriptor(kp, mag, ori, W, H) {
    var d = C.DESCR_WIDTH, n = C.DESCR_HIST_BINS;
    var scl = kp.sclOctv;
    var histWidth = C.DESCR_SCL_FCTR * scl;
    var theta = kp.orientation;
    var cosT = Math.cos(theta), sinT = Math.sin(theta);
    var len = Math.max(1, Math.round(histWidth * Math.SQRT2 * (d + 1) / 2));
    var feat = new Array(d * d * n).fill(0);
    // 关键点坐标必须取整后再索引 mag/ori 数组（亚像素坐标会产生非整数下标）
    var x = Math.round(kp.x), y = Math.round(kp.y);
    var sigmaW2 = 2 * (d / 2) * (d / 2);

    for (var dy = -len; dy <= len; dy++) {
      for (var dx = -len; dx <= len; dx++) {
        var xRot = (dx * cosT + dy * sinT) / histWidth;
        var yRot = (-dx * sinT + dy * cosT) / histWidth;
        if (Math.abs(xRot) >= d / 2 || Math.abs(yRot) >= d / 2) continue;
        var yy = y + dy, xx = x + dx;
        if (yy < 1 || yy >= H - 1 || xx < 1 || xx >= W - 1) continue;
        var m = mag[yy * W + xx];
        if (m <= 0) continue;
        var o = ori[yy * W + xx];
        var obin = ((o - theta) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI);
        var oriBin = (obin / (2 * Math.PI)) * n;
        var xBin = xRot + d / 2 - 0.5;
        var yBin = yRot + d / 2 - 0.5;
        var w = m * Math.exp(-(xRot * xRot + yRot * yRot) / sigmaW2);
        var x0 = Math.floor(xBin), y0 = Math.floor(yBin), o0 = Math.floor(oriBin);
        var xF = xBin - x0, yF = yBin - y0, oF = oriBin - o0;
        for (var yi = 0; yi < 2; yi++) {
          var yyB = y0 + yi;
          if (yyB < 0 || yyB >= d) continue;
          var wy = yi === 0 ? 1 - yF : yF;
          for (var xi = 0; xi < 2; xi++) {
            var xxB = x0 + xi;
            if (xxB < 0 || xxB >= d) continue;
            var wx = xi === 0 ? 1 - xF : xF;
            for (var oi = 0; oi < 2; oi++) {
              var ooB = (o0 + oi) % n;
              var wo = oi === 0 ? 1 - oF : oF;
              feat[(yyB * d + xxB) * n + ooB] += w * wx * wy * wo;
            }
          }
        }
      }
    }
    // 归一化 -> 阈值 0.2 -> 再归一化
    var norm = 0;
    for (var i = 0; i < feat.length; i++) norm += feat[i] * feat[i];
    norm = Math.sqrt(norm) + 1e-12;
    for (var i2 = 0; i2 < feat.length; i2++) feat[i2] /= norm;
    for (var i3 = 0; i3 < feat.length; i3++) if (feat[i3] > C.DESCR_MAG_THR) feat[i3] = C.DESCR_MAG_THR;
    var norm2 = 0;
    for (var i4 = 0; i4 < feat.length; i4++) norm2 += feat[i4] * feat[i4];
    norm2 = Math.sqrt(norm2) + 1e-12;
    for (var i5 = 0; i5 < feat.length; i5++) feat[i5] /= norm2;
    return feat;
  }

  /* ---------------- 主入口 ---------------- */
  /**
   * 提取 SIFT 特征。
   * @param {tf.Tensor|HTMLImageElement|HTMLCanvasElement} source
   * @param {object} opts { maxDim, intvls, contrastThr, curvThr, border, maxKeypoints, dbl }
   * @returns {Promise<{keypoints:Array, descriptors:Float32Array, numFeatures:number, imageSize:[H,W]}>}
   */
  function extractFeatures(source, opts) {
    return tf.tidy(function () {
      opts = opts || {};
      var intvls = opts.intvls != null ? opts.intvls : C.INTVLS;
      var contrastThr = opts.contrastThr != null ? opts.contrastThr : (C.CONTR_THR / intvls);
      var curvThr = opts.curvThr != null ? opts.curvThr : C.CURV_THR;
      var border = opts.border != null ? opts.border : C.IMG_BORDER;
      var maxKeypoints = opts.maxKeypoints || 0;
      var dbl = opts.dbl !== false;

      var img = toGrayTensor(source, opts);
      var imgShape = img.shape;
      var gaussPyr = SiftTFJS.buildGaussianPyramid(img, { intvls: intvls, dbl: dbl });
      var dogPyr = SiftTFJS.buildDoGPyramid(gaussPyr);

      var gradPyr = gaussPyr.map(function (levels) {
        return levels.map(function (level) { return gradLevel(level); });
      });

      var kps = [];
      for (var o = 0; o < dogPyr.length; o++) {
        var dog = dogPyr[o];
        var S = dog.length;
        if (S < 3) continue;
        var H = dog[0].shape[1], W = dog[0].shape[2];
        var stack = tf.stack(dog, 1); // [1,S,H,W,1]
        var stackArr = stack.dataSync(); // 一次性同步读取，供细化循环复用
        var cands = detectExtrema(stack, S, H, W, border);
        for (var ci = 0; ci < cands.length; ci++) {
          var refined = refineCandidate(stackArr, cands[ci], S, H, W, border, contrastThr, curvThr);
          if (!refined) continue;
          var lvlIdx = refined.s;
          var grad = gradPyr[o][lvlIdx + 1]; // dog 层 s 对应高斯层 s+1 的尺度
          if (!grad) continue;
          var sclOctv = C.SIGMA * Math.pow(2, (lvlIdx + 1) / intvls);
          var base = { octave: o, x: refined.x, y: refined.y, scaleIdx: lvlIdx, sclOctv: sclOctv, val: refined.val };
          var peaks = assignOrientations(base, grad.mag, grad.ori, grad.w, grad.h);
          for (var pi = 0; pi < peaks.length; pi++) {
            var kp = Object.assign({}, base, { orientation: peaks[pi] });
            var desc = computeDescriptor(kp, grad.mag, grad.ori, grad.w, grad.h);
            kps.push({ keypoint: kp, descriptor: desc });
          }
        }
        stack.dispose();
      }
      disposePyramid(gaussPyr);
      disposePyramid(dogPyr);

      if (maxKeypoints > 0 && kps.length > maxKeypoints) {
        kps.sort(function (a, b) { return Math.abs(b.keypoint.val) - Math.abs(a.keypoint.val); });
        kps = kps.slice(0, maxKeypoints);
      }

      return packResult(kps, imgShape, dbl);
    });
  }

  function packResult(kps, imgShape, dbl) {
    var H0 = imgShape[1], W0 = imgShape[2];
    var desc = new Float32Array(kps.length * C.DESCR_DIM);
    var keypoints = kps.map(function (k, i) {
      desc.set(k.descriptor, i * C.DESCR_DIM);
      var octScale = Math.pow(2, k.keypoint.octave);
      var denom = dbl ? 2 : 1;
      return {
        x: k.keypoint.x * octScale / denom,
        y: k.keypoint.y * octScale / denom,
        octave: k.keypoint.octave,
        scale: k.keypoint.sclOctv * octScale / denom,
        orientation: k.keypoint.orientation,
        response: k.keypoint.val
      };
    });
    return { keypoints: keypoints, descriptors: desc, numFeatures: kps.length, imageSize: [H0, W0] };
  }

  SiftTFJS.SIFT_CONST = C;
  SiftTFJS.toGrayTensor = toGrayTensor;
  SiftTFJS.extractFeatures = extractFeatures;

  return SiftTFJS;
});
