// 基础算子（UMD：浏览器挂挂在 window.NanoSAM，Node 挂在 globalThis.NanoSAM）
// 只放 TinyViT / PromptEncoder / MaskDecoder 共用的张量运算，保持与 PyTorch 语义一致。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('ops.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const NS = global.NanoSAM || (global.NanoSAM = {});

// ---------- GELU（精确 erf 版，对齐 nn.GELU() 默认 approximate='none'） ----------
// erf 用 Abramowitz-Stegun 7.1.26 近似（最大绝对误差 ~1.5e-7），
// TF.js 没有 tf.erf，用 tanh 近似会带来 1e-3 量级偏差，故走解析近似。
function erf(x) {
  const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
  const a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;
  const ax = TF.abs(x);
  const t = TF.div(1, TF.add(1, TF.mul(ax, p)));
  let poly = TF.add(TF.mul(t, a5), a4);
  poly = TF.add(TF.mul(poly, t), a3);
  poly = TF.add(TF.mul(poly, t), a2);
  poly = TF.add(TF.mul(poly, t), a1);
  const y = TF.sub(1, TF.mul(TF.mul(poly, t), TF.exp(TF.neg(TF.square(ax)))));
  return TF.mul(TF.sign(x), y);
}

function gelu(x) {
  return TF.tidy(() => {
    const scale = 1 / Math.sqrt(2);
    return TF.mul(x, TF.mul(TF.add(erf(TF.mul(x, scale)), 1), 0.5));
  });
}

// ---------- LayerNorm（最后一维，eps 对齐 nn.LayerNorm 默认 1e-5） ----------
function layerNorm(x, weight, bias, eps) {
  const { mean, variance } = TF.moments(x, -1, true);
  return TF.add(TF.mul(TF.mul(TF.sub(x, mean), TF.rsqrt(TF.add(variance, eps))), weight), bias);
}

// ---------- LayerNorm2d（通道在最后一维，eps 对齐 LayerNorm2d 的 1e-6） ----------
function layerNorm2d(x, weight, bias, eps) {
  return layerNorm(x, weight, bias, eps);
}

// ---------- 卷积 / 线性 ----------
// TF.js 卷积核是 HWIO，这里用 WeightStore 里预转置好的张量。
// 注意：stride=2 时 TF 的 'same' 会把多出来的 1 像素补在右下侧，而 PyTorch 的
// padding=1 是对称补边，采样位置会整体错开 1 像素。因此对 3x3/s2 的卷积显式补边后走 'valid'。
function conv2d(x, wHWIO, bias, stride, pad) {
  const y = pad
    ? TF.conv2d(TF.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]]), wHWIO, [stride, stride], 'valid')
    : TF.conv2d(x, wHWIO, [stride, stride], 'same');
  return bias ? TF.add(y, bias) : y;
}

function depthwiseConv2d(x, wHWIM, bias, stride, pad) {
  const y = pad
    ? TF.depthwiseConv2d(TF.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]]),
      wHWIM, [stride, stride], 'valid')
    : TF.depthwiseConv2d(x, wHWIM, [stride, stride], 'same');
  return bias ? TF.add(y, bias) : y;
}

function linear(x, wInOut, bias) {
  // 统一按 2D 矩阵乘，保证反传时权重梯度形状与权重一致（3D×2D 的 matmul 梯度会多出一维）
  const shape = x.shape;
  const x2 = x.reshape([-1, shape[shape.length - 1]]);
  const y = TF.matMul(x2, wInOut);
  const out = y.reshape(shape.slice(0, -1).concat([wInOut.shape[1]]));
  return bias ? TF.add(out, bias) : out;
}

// ---------- ConvTranspose2d(kernel=2, stride=2, padding=0) ----------
// MaskDecoder.output_upscaling 只用到这一种转置卷积，按 4 个核位置分别做矩阵乘再交错拼回：
//   out[b, 2h+kh, 2w+kw, o] = sum_i x[b,h,w,i] * W[i,o,kh,kw]
function convTranspose2x2(x, wIOKK /* [in,out,2,2] */, bias) {
  return TF.tidy(() => {
    const [B, H, W, Cin] = x.shape;
    const Cout = wIOKK.shape[1];
    const flat = x.reshape([B * H * W, Cin]);
    const chunks = [];
    for (let kh = 0; kh < 2; kh++) {
      for (let kw = 0; kw < 2; kw++) {
        const wSlice = wIOKK.slice([0, 0, kh, kw], [Cin, Cout, 1, 1]).reshape([Cin, Cout]);
        chunks.push(TF.matMul(flat, wSlice)); // [B*H*W, Cout]
      }
    }
    // 顺序 c00,c01,c10,c11 -> (kh,kw)
    const stack = TF.stack(chunks.map((c) => c.reshape([B, H, W, Cout])), -1); // [B,H,W,Cout,4]
    let grid = stack.reshape([B, H, W, Cout, 2, 2]).transpose([0, 1, 4, 2, 5, 3]);
    grid = grid.reshape([B, H * 2, W * 2, Cout]);
    return bias ? TF.add(grid, bias) : grid;
  });
}

// ---------- 双线性缩放（对齐 F.interpolate(..., align_corners=False)） ----------
function resizeBilinear(x, height, width) {
  return TF.image.resizeBilinear(x, [height, width], false);
}

NS.Ops = {
  erf, gelu, layerNorm, layerNorm2d,
  conv2d, depthwiseConv2d, linear, convTranspose2x2, resizeBilinear,
};
})(typeof window !== 'undefined' ? window : globalThis);
