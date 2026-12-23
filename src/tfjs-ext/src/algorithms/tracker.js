'use strict';

const { binarize, maskToBox, maskIoU } = require('./auto-mask');

function maskCentroid(mask) {
  let sumX = 0, sumY = 0, count = 0;
  for (let y = 0; y < mask.length; y++) {
    for (let x = 0; x < mask[0].length; x++) {
      if (mask[y][x]) { sumX += x; sumY += y; count++; }
    }
  }
  return count ? { x: sumX / count, y: sumY / count } : null;
}

/** 由上一帧掩码生成正/负提示点，供 SAM 类模型做跨帧传播。 */
function samplePromptPoints(mask, { positiveSamples = 1, negativeSamples = 4, margin = 8 } = {}) {
  const m = binarize(mask);
  const h = m.length, w = m[0].length;
  const center = maskCentroid(m);
  if (!center) throw new Error('mask has no foreground pixels');
  const box = maskToBox(m);
  const positives = [{ x: center.x, y: center.y, label: 1 }];
  for (let i = 1; i < positiveSamples; i++) {
    const t = i / positiveSamples;
    positives.push({
      x: box[0] + (box[2] - box[0]) * t,
      y: box[1] + (box[3] - box[1]) * t,
      label: 1,
    });
  }
  const corners = [
    [box[0] - margin, box[1] - margin],
    [box[2] + margin, box[1] - margin],
    [box[0] - margin, box[3] + margin],
    [box[2] + margin, box[3] + margin],
  ];
  const negatives = [];
  for (let i = 0; i < Math.min(negativeSamples, corners.length); i++) {
    const x = Math.max(0, Math.min(w - 1, corners[i][0]));
    const y = Math.max(0, Math.min(h - 1, corners[i][1]));
    if (!m[Math.floor(y)][Math.floor(x)]) negatives.push({ x, y, label: 0 });
  }
  return negatives.length ? positives.concat(negatives) : positives;
}

function selectBestMask(result) {
  if (!result || !result.masks) throw new Error('predict must return { masks, scores }');
  const masks = typeof result.masks.arraySync === 'function' ? result.masks.arraySync() : result.masks;
  const scores = result.scores || [];
  let best = 0;
  for (let i = 1; i < masks.length; i++) if ((scores[i] ?? 0) > (scores[best] ?? 0)) best = i;
  return { mask: binarize(masks[best]), score: Number(scores[best] ?? 1), index: best };
}

/**
 * 跨帧掩码跟踪：用上一帧掩码的质心/包围框生成提示点，
 * 让提示式分割模型在当前帧重新解码，并用分数决定是否接受更新。
 */
class MaskTracker {
  constructor({ predict, minScore = 0.5, positiveSamples = 1, negativeSamples = 4 } = {}) {
    if (typeof predict !== 'function') throw new Error('predict is required');
    this.predict = predict;
    this.minScore = minScore;
    this.positiveSamples = positiveSamples;
    this.negativeSamples = negativeSamples;
    this.mask = null;
    this.lastScore = 0;
  }

  reset(mask) {
    this.mask = binarize(mask);
    this.lastScore = 1;
  }

  async step() {
    if (!this.mask) throw new Error('call reset(mask) first');
    const points = samplePromptPoints(this.mask, {
      positiveSamples: this.positiveSamples,
      negativeSamples: this.negativeSamples,
    });
    const best = selectBestMask(await this.predict(points));
    if (best.score < this.minScore) {
      return { mask: this.mask, score: best.score, updated: false, points };
    }
    const iou = maskIoU(this.mask, best.mask);
    this.mask = best.mask;
    this.lastScore = best.score;
    return { mask: best.mask, score: best.score, iou, updated: true, points };
  }
}

module.exports = { maskCentroid, samplePromptPoints, selectBestMask, MaskTracker };
