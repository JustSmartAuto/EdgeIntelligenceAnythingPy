'use strict';

const tf = require('../runtime/tf');

function normalizeAxis(rank, axis) {
  return axis < 0 ? rank + axis : axis;
}

/** LayerNorm（默认最后一维）。 */
function layerNorm(x, { gamma = null, beta = null, epsilon = 1e-5, axis = -1 } = {}) {
  return tf.tidy(() => {
    const dim = normalizeAxis(x.shape.length, axis);
    const { mean, variance } = tf.moments(x, dim, true);
    let y = tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, epsilon)));
    if (gamma) y = tf.mul(y, gamma);
    if (beta) y = tf.add(y, beta);
    return y;
  });
}

/** RMSNorm（默认最后一维）。 */
function rmsNorm(x, { gamma = null, epsilon = 1e-6, axis = -1 } = {}) {
  return tf.tidy(() => {
    const dim = normalizeAxis(x.shape.length, axis);
    const ms = tf.mean(tf.square(x), dim, true);
    let y = tf.mul(x, tf.rsqrt(tf.add(ms, epsilon)));
    if (gamma) y = tf.mul(y, gamma);
    return y;
  });
}

/** 反向 dropout：训练时按 keep 概率保留并放大，推理时恒等。 */
function invertedDropout(x, rate = 0, { training = true, seed = null } = {}) {
  if (!training || rate <= 0) return x;
  if (rate >= 1) throw new Error('dropout rate must be < 1');
  return tf.tidy(() => {
    const keep = 1 - rate;
    const random = tf.randomUniform(x.shape, 0, 1, 'float32', seed);
    const mask = tf.div(tf.cast(tf.greaterEqual(random, rate), 'float32'), keep);
    return tf.mul(x, mask);
  });
}

/**
 * 融合 Dropout + Add + LayerNorm/RMSNorm。
 * 语义等价于 norm(dropout(x) + residual)，但只暴露一个调用入口，
 * 便于后续替换为真正的单 kernel 实现。
 */
function fusedDropoutAddNorm(x, residual, {
  rate = 0,
  training = false,
  norm = 'layer',
  gamma = null,
  beta = null,
  epsilon = undefined,
  seed = null,
} = {}) {
  return tf.tidy(() => {
    const dropped = invertedDropout(x, rate, { training, seed });
    const summed = tf.add(dropped, residual);
    if (norm === 'rms') return rmsNorm(summed, { gamma, epsilon: epsilon ?? 1e-6 });
    if (norm !== 'layer') throw new Error(`unknown norm: ${norm}`);
    return layerNorm(summed, { gamma, beta, epsilon: epsilon ?? 1e-5 });
  });
}

module.exports = { layerNorm, rmsNorm, invertedDropout, fusedDropoutAddNorm };
