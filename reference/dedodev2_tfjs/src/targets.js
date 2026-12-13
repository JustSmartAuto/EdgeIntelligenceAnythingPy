/*
 * targets.js —— 目标概率图生成（论文 2.1 节流程）
 *
 * 流程（与参考实现 make_target 一一对应）:
 *   (1) 基础目标: 两视图均可见的 3D 轨迹在各自视图的 2D 投影散点图
 *   (2) 高斯平滑（prior_sigma = 0.5）后，互相 warp 到对方视图并相乘
 *   (3) 自监督: 再乘以本视图的预测概率 sigmoid(logit)
 *   (4) 合并先验强度 w=50，做训练期 h×h NMS，再逐对 top-k → 二值目标
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  var DL = api;

  /**
   * 生成目标图
   * @param {object} p
   *   logitA/logitB  预测 logit [B,H,W,1]
   *   ptsA/ptsB      每个 batch 的关键点数组 [[x,y],...]
   *   corr           每个 batch 的配对 [[idxInPtsA, idxInPtsB],...]
   *   gridBA/gridAB  归一化采样网格 [B,H,W,2]（A 像素→B 坐标 / 反之）
   *   k=1024, h=3, priorStrength=50, priorSigma=0.5
   * @returns {{tgtA: tf.Tensor4D, tgtB: tf.Tensor4D}}
   */
  function makeTarget(p) {
    var k = p.k != null ? p.k : 1024;
    var h = p.h != null ? p.h : 3;
    var w = p.priorStrength != null ? p.priorStrength : 50;
    var sigma = p.priorSigma != null ? p.priorSigma : 0.5;
    var B = p.logitA.shape[0];
    var H = p.logitA.shape[1];
    var W = p.logitA.shape[2];

    // (1) 只保留在两视图都能看到（有 corr）的轨迹投影
    var selA = [], selB = [];
    for (var b = 0; b < B; b++) {
      var ptsA = p.ptsA[b] || [];
      var ptsB = p.ptsB[b] || [];
      var corr = p.corr[b] || [];
      var a = [], bb = [];
      for (var i = 0; i < corr.length; i++) {
        var ia = corr[i][0], ib = corr[i][1];
        if (ia < ptsA.length && ib < ptsB.length) { a.push(ptsA[ia]); bb.push(ptsB[ib]); }
      }
      selA.push(a);
      selB.push(bb);
    }

    var scA = DL.scatterPoints(selA, B, H, W);
    var scB = DL.scatterPoints(selB, B, H, W);
    var baseA = DL.gaussianBlur(scA, sigma);
    var baseB = DL.gaussianBlur(scB, sigma);
    scA.dispose(); scB.dispose();

    // (2) 互 warp 相乘
    var warpB = DL.gridSample(baseB, p.gridBA);
    var warpA = DL.gridSample(baseA, p.gridAB);
    var priorA = baseA.mul(warpB);
    var priorB = baseB.mul(warpA);
    baseA.dispose(); baseB.dispose(); warpA.dispose(); warpB.dispose();

    // (3) 自监督
    var pA = tf.sigmoid(p.logitA);
    var pB = tf.sigmoid(p.logitB);
    var postA = priorA.mul(pA);
    var postB = priorB.mul(pB);

    // (4) 合并先验强度 + 训练期 NMS + 逐对 top-k
    var scoreA = pA.add(postA.mul(w));
    var scoreB = pB.add(postB.mul(w));
    postA.dispose(); postB.dispose();
    var nmsA = DL.nms2d(scoreA, h);
    var nmsB = DL.nms2d(scoreB, h);
    scoreA.dispose(); scoreB.dispose();
    var tgtA = DL.topkPerPair(nmsA, k);
    var tgtB = DL.topkPerPair(nmsB, k);
    nmsA.dispose(); nmsB.dispose();

    return { tgtA: tgtA, tgtB: tgtB, priorA: priorA, priorB: priorB, pA: pA, pB: pB };
  }

  /**
   * 由相机内参/位姿/深度构造稠密投影采样网格（对应 build_warp_grid）
   * 对源视图每个像素 (u,v): ray = Ks^-1·[u,v,1]; X = ray·d; X' = [R|t]·X;
   * uv' = Kd·X'; 归一化到 [-1,1] 得到 grid。
   * @param {object} p { H, W, Ks:[9], Kd:[9], R:[9], t:[3], depth:Float32Array|tf.Tensor2D }
   * @returns {tf.Tensor4D} [1,H,W,2]
   */
  function buildWarpGrid(p) {
    var H = p.H, W = p.W;
    var Ks = p.Ks, Kd = p.Kd, R = p.R, t = p.t;
    var invKs = DL.invert3x3(Ks);
    var N = H * W;

    var depth;
    if (p.depth && p.depth.dataSync) depth = p.depth.dataSync();
    else if (p.depth) depth = p.depth;
    else throw new Error('buildWarpGrid 需要 depth');

    return tf.tidy(function () {
      // 像素齐次坐标 [N,3]
      var pix = new Float32Array(N * 3);
      for (var y = 0; y < H; y++) {
        for (var x = 0; x < W; x++) {
          var o = (y * W + x) * 3;
          pix[o] = x; pix[o + 1] = y; pix[o + 2] = 1;
        }
      }
      // 行向量 pix · (K⁻¹)ᵀ 等价于 K⁻¹ · pixᵀ
      var invKsT = tf.transpose(tf.tensor2d(invKs, [3, 3]));
      var rays = tf.tensor2d(pix, [N, 3]).matMul(invKsT); // [N,3]
      var d = tf.tensor2d(depth, [N, 1]);
      var pts3d = rays.mul(d);
      var ones = tf.ones([N, 1]);
      var homo = tf.concat([pts3d, ones], 1); // [N,4]

      var cam = [
        R[0], R[1], R[2], t[0],
        R[3], R[4], R[5], t[1],
        R[6], R[7], R[8], t[2],
        0, 0, 0, 1
      ];
      var camT = tf.transpose(tf.tensor2d(cam, [4, 4]));
      var proj = homo.matMul(camT); // [N,4]
      var camX = proj.slice([0, 0], [N, 3]);
      var uvHom = camX.matMul(tf.transpose(tf.tensor2d(Kd, [3, 3]))); // [N,3]
      var z = uvHom.slice([0, 2], [N, 1]).add(1e-6);
      var uv = uvHom.slice([0, 0], [N, 2]).div(z); // [N,2]

      var gx = uv.slice([0, 0], [N, 1]).mul(2 / (W - 1)).sub(1);
      var gy = uv.slice([0, 1], [N, 1]).mul(2 / (H - 1)).sub(1);
      var grid = tf.concat([gx, gy], 1).reshape([1, H, W, 2]);
      return grid;
    });
  }

  /**
   * 由单应矩阵构造采样网格（原理示意；参考实现用预计算网格）
   * @param {number} H
   * @param {number} W
   * @param {number[]} Hm 3×3，把源像素映射到目标视图像素
   * @returns {tf.Tensor4D} [1,H,W,2]
   */
  function buildHomographyGrid(H, W, Hm) {
    var grid = new Float32Array(H * W * 2);
    for (var y = 0; y < H; y++) {
      for (var x = 0; x < W; x++) {
        var z = Hm[6] * x + Hm[7] * y + Hm[8];
        var u = (Hm[0] * x + Hm[1] * y + Hm[2]) / z;
        var v = (Hm[3] * x + Hm[4] * y + Hm[5]) / z;
        var o = (y * W + x) * 2;
        grid[o] = 2 * u / (W - 1) - 1;
        grid[o + 1] = 2 * v / (H - 1) - 1;
      }
    }
    return tf.tensor4d(grid, [1, H, W, 2]);
  }

  /** 把单视图网格扩展到 batch */
  function tileGrid(grid, B) {
    if (B === 1) return grid;
    return tf.tidy(function () { return tf.tile(grid, [B, 1, 1, 1]); });
  }

  api.makeTarget = makeTarget;
  api.buildWarpGrid = buildWarpGrid;
  api.buildHomographyGrid = buildHomographyGrid;
  api.tileGrid = tileGrid;

  return api;
});
