/*
 * ops.js —— DeDoDe v2 所需的张量算子
 *
 * 对应论文/参考实现中的:
 *   gaussian_kernel / gaussian_blur      → 检测先验平滑 (sigma=0.5) 与覆盖率正则平滑 (sigma=12.5)
 *   nms2d                                → 训练期 h×h NMS (3.1 节, h=3)
 *   topk_per_pair                        → 逐对 top-k 二值化目标 (3.3 节)
 *   scatter_keypoints                    → 3D 轨迹投影散点 → 基础目标图 (2.1 节)
 *   grid_sample                          → 双视图互 warp 相乘 (2.1 节)
 *   group_norm                           → 参考网络中的 GroupNorm(8, C)
 *   rot90 / flip                         → {0,90,180,270} 旋转 + 水平翻转增强 (3.3 节)
 *
 * 约定: 图像张量统一为 NHWC（TFJS 默认），与 PyTorch 参考实现的 NCHW 仅差一次 transpose。
 * 命名空间: 浏览器全局 window.DeDoDeTFJS，Node 通过 require 获取同一对象。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  /** 可分离高斯核（一维），半径 3*sigma */
  function gaussianKernel1d(sigma) {
    var radius = Math.max(1, Math.ceil(3 * sigma));
    var g = [];
    var sum = 0;
    for (var i = -radius; i <= radius; i++) {
      var v = Math.exp(-(i * i) / (2 * sigma * sigma));
      g.push(v);
      sum += v;
    }
    for (var j = 0; j < g.length; j++) g[j] /= sum;
    return g;
  }

  /**
   * 高斯模糊（逐通道 depthwise 卷积，等价于 PyTorch 的 groups=C conv2d）
   * @param {tf.Tensor4D} x NHWC
   * @param {number} sigma
   */
  function gaussianBlur(x, sigma) {
    return tf.tidy(function () {
      var g = gaussianKernel1d(sigma);
      var kh = g.length;
      var C = x.shape[3];
      var w = new Float32Array(kh * C);
      for (var i = 0; i < kh; i++) {
        for (var c = 0; c < C; c++) w[i * C + c] = g[i];
      }
      var filter = tf.tensor4d(w, [kh, 1, C, 1]);
      return tf.depthwiseConv2d(x, filter, 1, 'same');
    });
  }

  /**
   * 训练期 NMS：仅保留 h×h 邻域内的局部极大，其余置 0（3.1 节）
   * @param {tf.Tensor4D} score [B,1,H,W]
   * @param {number} h
   */
  function nms2d(score, h) {
    h = h || 3;
    return tf.tidy(function () {
      var pooled = tf.maxPool(score, h, 1, 'same');
      var keep = tf.greaterEqual(score, pooled.sub(1e-12)).toFloat();
      return score.mul(keep);
    });
  }

  /**
   * 逐对（逐张图）取 top-k 并二值化，返回 0/1 目标图（3.3 节）
   * @param {tf.Tensor4D} score [B,H,W,1]
   * @param {number} k
   */
  function topkPerPair(score, k) {
    var B = score.shape[0];
    var H = score.shape[1];
    var W = score.shape[2];
    var N = H * W;
    var kk = Math.min(k, N);
    return tf.tidy(function () {
      var flat = score.reshape([B, N]);
      var res = tf.topk(flat, kk);
      var idx = res.indices.dataSync();
      var out = new Float32Array(B * N);
      for (var b = 0; b < B; b++) {
        for (var i = 0; i < kk; i++) out[b * N + idx[b * kk + i]] = 1;
      }
      res.values.dispose();
      res.indices.dispose();
      return tf.tensor4d(out, [B, H, W, 1]);
    });
  }

  /**
   * 把关键点坐标散到 H×W 图上（对应参考实现的 scatter_keypoints）
   * @param {Array<Array<Array<number>>>} pointsList 每个 batch 的 [[x,y],...]
   * @param {number} B
   * @param {number} H
   * @param {number} W
   */
  function scatterPoints(pointsList, B, H, W) {
    var data = new Float32Array(B * H * W);
    for (var b = 0; b < B; b++) {
      var pts = pointsList[b] || [];
      for (var i = 0; i < pts.length; i++) {
        var x = Math.round(pts[i][0]);
        var y = Math.round(pts[i][1]);
        if (x >= 0 && x < W && y >= 0 && y < H) data[(b * H + y) * W + x] = 1;
      }
    }
    return tf.tensor4d(data, [B, H, W, 1]);
  }

  /** 双线性 grid_sample：x [B,H,W,C]，grid [B,oH,oW,2]（归一化到 [-1,1]，顺序为 (x,y)） */
  function gridSample(x, grid) {
    return tf.tidy(function () {
      var B = x.shape[0], H = x.shape[1], W = x.shape[2], C = x.shape[3];
      var oH = grid.shape[1], oW = grid.shape[2];

      var gx = grid.slice([0, 0, 0, 0], [B, oH, oW, 1]).squeeze([3]);
      var gy = grid.slice([0, 0, 0, 1], [B, oH, oW, 1]).squeeze([3]);
      var px = gx.add(1).mul((W - 1) / 2);
      var py = gy.add(1).mul((H - 1) / 2);

      var x0 = px.floor();
      var y0 = py.floor();
      var wx = px.sub(x0);
      var wy = py.sub(y0);

      var flat = x.reshape([B, H * W, C]);
      // gatherND 的索引作用于前导维，需显式给出 (batch, flatIndex)
      var bIdx = tf.range(0, B, 1, 'int32').reshape([B, 1, 1, 1]).tile([1, oH, oW, 1]);
      function gather(xx, yy) {
        var cx = tf.clipByValue(xx, 0, W - 1);
        var cy = tf.clipByValue(yy, 0, H - 1);
        var fIdx = cy.mul(W).add(cx).round().toInt().expandDims(-1); // [B,oH,oW,1]
        return tf.gatherND(flat, tf.concat([bIdx, fIdx], 3));        // [B,oH,oW,C]
      }

      var v00 = gather(x0, y0);
      var v01 = gather(x0.add(1), y0);
      var v10 = gather(x0, y0.add(1));
      var v11 = gather(x0.add(1), y0.add(1));

      var w00 = tf.sub(1, wx).mul(tf.sub(1, wy)).expandDims(-1);
      var w01 = wx.mul(tf.sub(1, wy)).expandDims(-1);
      var w10 = tf.sub(1, wx).mul(wy).expandDims(-1);
      var w11 = wx.mul(wy).expandDims(-1);

      return v00.mul(w00).add(v01.mul(w01)).add(v10.mul(w10)).add(v11.mul(w11));
    });
  }

  /** 分组归一化（无仿射参数；仿射由 Detector 的 gamma/beta 变量完成） */
  function groupNorm(x, groups, eps) {
    groups = groups || 8;
    eps = eps || 1e-5;
    return tf.tidy(function () {
      var B = x.shape[0], H = x.shape[1], W = x.shape[2], C = x.shape[3];
      // 通道数不能被组数整除时自动退化到最大可整除的组数
      var g = Math.min(groups, C);
      while (C % g !== 0) g--;
      var cg = C / g;
      var r = x.reshape([B, H, W, g, cg]);
      var mean = r.mean([1, 2, 4], true);
      var sub = r.sub(mean);
      var varr = sub.square().mean([1, 2, 4], true);
      var normed = sub.div(varr.add(eps).sqrt());
      return normed.reshape([B, H, W, C]);
    });
  }

  /** 90°×k 逆时针旋转（k=0..3），作用于 NHWC；始终返回新张量 */
  function rot90(x, k) {
    k = ((k % 4) + 4) % 4;
    if (k === 0) return tf.clone(x);
    if (k === 2) return tf.reverse(tf.reverse(x, 1), 2);
    var t = tf.transpose(x, [0, 2, 1, 3]); // [B,W,H,C]
    if (k === 1) return tf.reverse(t, 1);
    return tf.reverse(t, 2); // k === 3
  }

  /** 水平翻转（W 轴） */
  function flipX(x) {
    return tf.reverse(x, 2);
  }

  function sigmoid(x) {
    return tf.sigmoid(x);
  }

  /** 取 top-k 关键点坐标（推理用），返回 { points:[[x,y]...], scores:[] } */
  function topkPoints(score, k) {
    var B = score.shape[0], H = score.shape[1], W = score.shape[2];
    var N = H * W;
    return tf.tidy(function () {
      var flat = score.reshape([B, N]);
      var kk = Math.min(k, N);
      var res = tf.topk(flat, kk);
      var vals = res.values.dataSync();
      var idx = res.indices.dataSync();
      var out = [];
      for (var b = 0; b < B; b++) {
        var pts = [];
        var sc = [];
        for (var i = 0; i < kk; i++) {
          var id = idx[b * kk + i];
          pts.push([id % W, Math.floor(id / W)]);
          sc.push(vals[b * kk + i]);
        }
        out.push({ points: pts, scores: sc });
      }
      return out;
    });
  }

  /** 3×3 矩阵求逆（JS 侧，用于构造投影网格） */
  function invert3x3(m) {
    var a = m[0], b = m[1], c = m[2];
    var d = m[3], e = m[4], f = m[5];
    var g = m[6], h = m[7], i = m[8];
    var A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    var det = a * A + b * B + c * C;
    if (Math.abs(det) < 1e-12) throw new Error('K 矩阵不可逆');
    var invDet = 1 / det;
    return [
      A * invDet, -(b * i - c * h) * invDet, (b * f - c * e) * invDet,
      B * invDet, (a * i - c * g) * invDet, -(a * f - c * d) * invDet,
      C * invDet, -(a * h - b * g) * invDet, (a * e - b * d) * invDet
    ];
  }

  api.gaussianKernel1d = gaussianKernel1d;
  api.gaussianBlur = gaussianBlur;
  api.nms2d = nms2d;
  api.topkPerPair = topkPerPair;
  api.scatterPoints = scatterPoints;
  api.gridSample = gridSample;
  api.groupNorm = groupNorm;
  api.rot90 = rot90;
  api.flipX = flipX;
  api.sigmoid = sigmoid;
  api.topkPoints = topkPoints;
  api.invert3x3 = invert3x3;

  return api;
});
