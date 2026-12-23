// 指标（UMD）：对齐原工程 src/patchcore/metrics.py 的图像级 / 像素级 AUROC
// 说明：PRO 因授权原因不实现（与原仓库一致）。AUROC 用 Mann-Whitney 秩和公式，
// 平局取平均秩，与 sklearn.metrics.roc_auc_score 等价。
(function (global) {
'use strict';
const PC = global.PatchCore || (global.PatchCore = {});

function rocAuc(scores, labels) {
  const n = scores.length;
  if (n === 0) return NaN;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  const idx = Array.from(order).sort((a, b) => scores[a] - scores[b]);
  const ranks = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && scores[idx[j + 1]] === scores[idx[i]]) j++;
    const rank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[idx[k]] = rank;
    i = j + 1;
  }
  let pos = 0;
  let neg = 0;
  let rankSum = 0;
  for (let k = 0; k < n; k++) {
    if (labels[k]) { pos++; rankSum += ranks[k]; } else neg++;
  }
  if (pos === 0 || neg === 0) return NaN;
  return (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
}

function bestF1Threshold(scores, labels) {
  const n = scores.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  let pos = 0;
  for (let i = 0; i < n; i++) if (labels[i]) pos++;
  let tp = 0;
  let fp = 0;
  let best = { threshold: 0, f1: -1, precision: 0, recall: 0 };
  for (let i = 0; i < n; i++) {
    const k = idx[i];
    if (labels[k]) tp++; else fp++;
    const precision = tp / (tp + fp);
    const recall = pos ? tp / pos : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    if (f1 > best.f1) best = { threshold: scores[k], f1, precision, recall };
  }
  return best;
}

// 像素级：scores/masks 为一维数组（所有图像展平后）
function pixelAuroc(scores, masks) {
  return rocAuc(scores, masks);
}

PC.metrics = { rocAuc, bestF1Threshold, pixelAuroc };
})(typeof window !== 'undefined' ? window : globalThis);
