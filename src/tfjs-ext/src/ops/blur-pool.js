'use strict';

const tf = require('../runtime/tf');

const BINOMIAL_5 = [1, 4, 6, 4, 1];

function binomialKernel(size = 5) {
  if (size === 5) return BINOMIAL_5.slice();
  if (size === 3) return [1, 2, 1];
  if (size === 1) return [1];
  throw new Error('supported blur kernel sizes: 1, 3, 5');
}

function outerProduct(kernel) {
  const out = [];
  for (let y = 0; y < kernel.length; y++) {
    for (let x = 0; x < kernel.length; x++) out.push(kernel[y] * kernel[x]);
  }
  const sum = out.reduce((a, b) => a + b, 0);
  return out.map((v) => v / sum);
}

/**
 * BlurPool2d：二项式低通滤波 + stride 下采样，NHWC。
 * 用于缓解 stride conv 的平移等变性误差（timm BlurPool2d 思路）。
 */
function blurPool2d(x, { stride = 2, kernelSize = 5, padding = 'same' } = {}) {
  return tf.tidy(() => {
    const rank = x.shape.length;
    if (rank !== 3 && rank !== 4) throw new Error('blurPool2d expects rank-3 HWC or rank-4 NHWC');
    const input = rank === 3 ? tf.expandDims(x, 0) : x;
    const channels = input.shape[3];
    const kernel = binomialKernel(kernelSize);
    const weights = outerProduct(kernel);
    const depthwise = new Array(channels).fill(weights).flat();
    const filter = tf.tensor4d(depthwise, [kernel.length, kernel.length, channels, 1]);
    const pad = Math.floor(kernel.length / 2);
    const padded = tf.mirrorPad(input, [[0, 0], [pad, pad], [pad, pad], [0, 0]], 'reflect');
    const blurred = tf.depthwiseConv2d(padded, filter, [stride, stride], 'valid', 'NHWC');
    return rank === 3 ? tf.squeeze(blurred, [0]) : blurred;
  });
}

module.exports = { BINOMIAL_5, binomialKernel, outerProduct, blurPool2d };
