'use strict';

const tf = require('../runtime/tf');

function to2D(mask) {
  if (Array.isArray(mask)) return mask;
  if (mask && typeof mask.arraySync === 'function') return mask.arraySync();
  throw new Error('mask must be a 2D array or Tensor2D');
}

function binarize(mask, threshold = 0) {
  const m = to2D(mask);
  return m.map((row) => row.map((v) => (v > threshold ? 1 : 0)));
}

function maskArea(mask) {
  let area = 0;
  for (const row of mask) for (const v of row) area += v ? 1 : 0;
  return area;
}

/** 返回 [x1, y1, x2, y2]（右下开区间）。 */
function maskToBox(mask) {
  const h = mask.length;
  const w = mask[0].length;
  let x1 = w, y1 = h, x2 = 0, y2 = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (mask[y][x]) {
        x1 = Math.min(x1, x); y1 = Math.min(y1, y);
        x2 = Math.max(x2, x + 1); y2 = Math.max(y2, y + 1);
      }
    }
  }
  return x2 > x1 && y2 > y1 ? [x1, y1, x2, y2] : [0, 0, 0, 0];
}

function boxArea(box) {
  return Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
}

function boxIoU(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = boxArea(a) + boxArea(b) - inter;
  return union === 0 ? 0 : inter / union;
}

function maskIoU(a, b) {
  let inter = 0, union = 0;
  for (let y = 0; y < a.length; y++) {
    for (let x = 0; x < a[0].length; x++) {
      const av = a[y][x] ? 1 : 0, bv = b[y][x] ? 1 : 0;
      if (av && bv) inter++;
      if (av || bv) union++;
    }
  }
  return union === 0 ? 1 : inter / union;
}

/** 稳定性分数：阈值 ±offset 两个掩码的 IoU（SAM AMG 指标）。 */
function stabilityScore(mask, offset = 1, threshold = 0) {
  const hi = to2D(mask).map((row) => row.map((v) => (v > threshold + offset ? 1 : 0)));
  const lo = to2D(mask).map((row) => row.map((v) => (v > threshold - offset ? 1 : 0)));
  return maskIoU(hi, lo);
}

function nms(candidates, iouThreshold = 0.7) {
  const sorted = candidates.slice().sort((a, b) => b.score - a.score);
  const kept = [];
  for (const cand of sorted) {
    if (kept.every((k) => boxIoU(k.box, cand.box) < iouThreshold)) kept.push(cand);
  }
  return kept;
}

/**
 * 自动掩码生成（AMG）：网格点 → 批量预测 → 稳定性/IoU/面积过滤 → box NMS。
 * predict(points) 返回 { masks: Tensor3D|number[][][], scores: number[] }。
 */
async function generateMasks({
  predict,
  width,
  height,
  pointsPerSide = 16,
  pointsPerBatch = 16,
  predIoUThresh = 0.88,
  stabilityScoreThresh = 0.95,
  boxNmsThresh = 0.7,
  minArea = 0,
  stabilityOffset = 1,
  maskThreshold = 0,
}) {
  if (!width || !height) throw new Error('width/height are required');
  const points = [];
  const stepX = width / pointsPerSide;
  const stepY = height / pointsPerSide;
  for (let y = 0; y < pointsPerSide; y++) {
    for (let x = 0; x < pointsPerSide; x++) {
      points.push({ x: (x + 0.5) * stepX, y: (y + 0.5) * stepY });
    }
  }

  const candidates = [];
  for (let i = 0; i < points.length; i += pointsPerBatch) {
    const batch = points.slice(i, i + pointsPerBatch);
    const result = await predict(batch);
    if (!result || !result.masks) throw new Error('predict must return { masks, scores }');
    const masks = typeof result.masks.array === 'function' ? await result.masks.array() : result.masks;
    const scores = result.scores || [];
    for (let j = 0; j < masks.length; j++) {
      const binary = binarize(masks[j], maskThreshold);
      const area = maskArea(binary);
      if (area < minArea) continue;
      const score = Number(scores[j] ?? 1);
      if (score < predIoUThresh) continue;
      const stability = stabilityScore(masks[j], stabilityOffset, maskThreshold);
      if (stability < stabilityScoreThresh) continue;
      const box = maskToBox(binary);
      if (box[2] <= box[0]) continue;
      candidates.push({ mask: binary, score, stability, box, area, point: batch[j] });
    }
  }
  return nms(candidates, boxNmsThresh);
}

module.exports = {
  binarize,
  maskArea,
  maskToBox,
  boxIoU,
  maskIoU,
  stabilityScore,
  nms,
  generateMasks,
};
