'use strict';

const tf = require('../runtime/tf');
const { layerNorm, rmsNorm } = require('./fused-norm');

/**
 * FastNorm：不做显式 upcast 的归一化入口。
 * TFJS 在 CPU/WebGL 上均以 float32 计算；这里通过减少中间张量与
 * 提供 NHWC 通道归一化，贴近 timm FastNorm 的工程意图。
 */
function fastNorm(x, { kind = 'layer', axis = -1, epsilon = undefined, gamma = null, beta = null } = {}) {
  return tf.tidy(() => {
    if (kind === 'rms') return rmsNorm(x, { gamma, epsilon: epsilon ?? 1e-6, axis });
    if (kind !== 'layer') throw new Error(`unknown norm kind: ${kind}`);
    return layerNorm(x, { gamma, beta, epsilon: epsilon ?? 1e-5, axis });
  });
}

/** NHWC 图像特征图的通道归一化（LayerNorm2d 的等价形式）。 */
function fastNorm2d(x, { kind = 'layer', epsilon = undefined, gamma = null, beta = null } = {}) {
  if (x.shape.length !== 4) throw new Error('fastNorm2d expects NHWC rank-4 tensor');
  return fastNorm(x, { kind, axis: -1, epsilon, gamma, beta });
}

module.exports = { fastNorm, fastNorm2d };
