/*
 * augment.js —— 数据增强（论文 3.3 节）
 *
 * 随机 {0,90,180,270} 旋转 + 随机水平翻转，图像 / MVS 掩码 / 关键点坐标 /
 * 采样网格同步变换。
 *
 * 旋转方向约定：rot90(x, k) 为逆时针 k 个 90°（与 np.rot90 / torch.rot90 一致）。
 * 关键点映射（原图 H×W）：
 *   k=1: (x,y) → (y, W-1-x)        新尺寸 H'=W, W'=H
 *   k=2: (x,y) → (W-1-x, H-1-y)
 *   k=3: (x,y) → (H-1-y, x)        新尺寸 H'=W, W'=H
 *   水平翻转: x → W'-1-x
 *
 * 注: 两视图采用同一随机变换，因此预计算的互相 warp 网格只需做坐标值变换即可保持
 * 几何一致（参考实现逐视图独立增强，是因为它每步用位姿重新构造 warp）。
 */
(function (global, factory) {
  var tf = global.tf || (typeof require === 'function' ? require('@tensorflow/tfjs') : null);
  var api = factory(tf, global.DeDoDeTFJS || {});
  if (typeof module === 'object' && module.exports) module.exports = api;
  global.DeDoDeTFJS = api;
})(typeof globalThis !== 'undefined' ? globalThis : (typeof self !== 'undefined' ? self : this), function (tf, api) {
  'use strict';

  var DL = api;

  /** 单点坐标变换，H/W 为变换前的图像尺寸 */
  function transformPoint(pt, k, flipped, H, W) {
    var x = pt[0], y = pt[1];
    var nx, ny;
    if (k === 1) { nx = y; ny = W - 1 - x; }
    else if (k === 2) { nx = W - 1 - x; ny = H - 1 - y; }
    else if (k === 3) { nx = H - 1 - y; ny = x; }
    else { nx = x; ny = y; }
    if (flipped) {
      var nW = (k % 2 === 1) ? H : W;
      nx = nW - 1 - nx;
    }
    return [nx, ny];
  }

  /**
   * 变换采样网格：grid [1,H,W,2] 归一化坐标 → 变换后的归一化坐标
   *
   * 目标像素 a' = F(a) 时，新网格需满足 g'[a'] = F( g[F⁻¹(a')] )：
   *   1) 先重索引：g∘F⁻¹ = rot90(g, k)（翻转自逆）
   *   2) 再对坐标值做前向变换 F（先旋转、后翻转）
   */
  function transformGrid(grid, k, flipped, H, W) {
    var odd = (k % 2 === 1);
    var H2 = odd ? W : H;
    var W2 = odd ? H : W;
    return tf.tidy(function () {
      var g = grid;
      if (k !== 0) g = DL.rot90(g, k);   // 重索引：g∘F_k⁻¹
      if (flipped) g = DL.flipX(g);      // 重索引：翻转自逆

      var gH = g.shape[1], gW = g.shape[2];
      var gx = g.slice([0, 0, 0, 0], [1, gH, gW, 1]).squeeze([3]);
      var gy = g.slice([0, 0, 0, 1], [1, gH, gW, 1]).squeeze([3]);
      var px = gx.add(1).mul((W - 1) / 2);
      var py = gy.add(1).mul((H - 1) / 2);

      var nx, ny;
      if (k === 1) { nx = py; ny = tf.sub(W - 1, px); }
      else if (k === 2) { nx = tf.sub(W - 1, px); ny = tf.sub(H - 1, py); }
      else if (k === 3) { nx = tf.sub(H - 1, py); ny = px; }
      else { nx = px; ny = py; }
      if (flipped) nx = tf.sub(W2 - 1, nx);

      var gx2 = nx.mul(2 / (W2 - 1)).sub(1).expandDims(-1);
      var gy2 = ny.mul(2 / (H2 - 1)).sub(1).expandDims(-1);
      return tf.concat([gx2, gy2], 3);
    });
  }

  /**
   * 对单个视图做旋转 + 翻转增强
   * @param {tf.Tensor4D} img [1,H,W,C]
   * @param {tf.Tensor4D|null} mvs [1,H,W,1]
   * @param {Array<Array<number>>} pts [[x,y],...]
   * @param {number} k 0..3（可选，缺省随机）
   * @param {boolean} flipped（可选，缺省随机）
   * @param {function} rng
   */
  function augmentView(img, mvs, pts, k, flipped, rng) {
    rng = rng || Math.random;
    var H = img.shape[1], W = img.shape[2];
    if (k == null) k = Math.floor(rng() * 4);
    if (flipped == null) flipped = rng() < 0.5;

    var outImg = DL.rot90(img, k);
    var outMvs = mvs ? DL.rot90(mvs, k) : null;
    var newPts = pts.map(function (pt) { return transformPoint(pt, k, flipped, H, W); });

    if (flipped) {
      outImg = DL.flipX(outImg);
      if (outMvs) outMvs = DL.flipX(outMvs);
    }
    return { img: outImg, mvs: outMvs, pts: newPts, k: k, flipped: flipped };
  }

  /**
   * 成对增强：两视图使用同一变换，并同步变换 warp 网格
   * @param {object} p { imgA, imgB, mvsA, mvsB, ptsA, ptsB, gridBA, gridAB }
   * @param {object} opts { k, flipped, rng }
   */
  function augmentPair(p, opts) {
    opts = opts || {};
    var rng = opts.rng || Math.random;
    var H = p.imgA.shape[1], W = p.imgA.shape[2];
    var k = opts.k != null ? opts.k : Math.floor(rng() * 4);
    var flipped = opts.flipped != null ? opts.flipped : rng() < 0.5;

    var a = augmentView(p.imgA, p.mvsA, p.ptsA, k, flipped, rng);
    var b = augmentView(p.imgB, p.mvsB, p.ptsB, k, flipped, rng);

    var gridBA = p.gridBA ? transformGrid(p.gridBA, k, flipped, H, W) : null;
    var gridAB = p.gridAB ? transformGrid(p.gridAB, k, flipped, H, W) : null;

    return {
      imgA: a.img, mvsA: a.mvs, ptsA: a.pts,
      imgB: b.img, mvsB: b.mvs, ptsB: b.pts,
      gridBA: gridBA, gridAB: gridAB,
      k: k, flipped: flipped
    };
  }

  api.transformPoint = transformPoint;
  api.transformGrid = transformGrid;
  api.augmentView = augmentView;
  api.augmentPair = augmentPair;

  return api;
});
