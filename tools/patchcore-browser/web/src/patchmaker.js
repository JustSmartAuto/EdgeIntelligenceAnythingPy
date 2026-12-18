// PatchMaker（UMD）：PatchCore 的 patch 展开/还原，对应原工程
// src/patchcore/patchcore.py::PatchMaker
//   patchify: nn.Unfold(kernel=3, stride=1, padding=1) -> [B,L,C,3,3] 展平成 [B,H,W,C*9]
//   通道顺序与 Unfold 一致：(c, kh, kw) 展开，即 c*9 + kh*3 + kw
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('patchmaker.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');
const PC = global.PatchCore || (global.PatchCore = {});

// x: [B,H,W,C] -> [B,H,W,C*9]
function patchify(x, patchsize = 3) {
  const pad = Math.floor((patchsize - 1) / 2);
  return TF.tidy(() => {
    const [B, H, W, C] = x.shape;
    if (patchsize === 1) return x.clone();
    const p = pad > 0 ? TF.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]]) : x;
    const parts = [];
    for (let kh = 0; kh < patchsize; kh++) {
      for (let kw = 0; kw < patchsize; kw++) {
        parts.push(p.slice([0, kh, kw, 0], [B, H, W, C]));
      }
    }
    const stacked = TF.stack(parts, 4); // [B,H,W,C,K*K]
    return stacked.reshape([B, H, W, C * patchsize * patchsize]);
  });
}

// [N] -> [B, L]，再沿最后一维取 max（等价 PatchMaker.score）
function scoreMax(patchScores, batchsize) {
  return TF.tidy(() => {
    const x = patchScores.reshape([batchsize, -1]);
    return TF.max(x, 1);
  });
}

PC.patchify = patchify;
PC.scoreMax = scoreMax;
})(typeof window !== 'undefined' ? window : globalThis);
