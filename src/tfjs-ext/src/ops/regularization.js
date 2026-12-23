'use strict';

const tf = require('../runtime/tf');

/**
 * Stochastic Depth / DropPath。
 * 每个样本独立保留残差分支；rate=0 或 training=false 时恒等。
 */
function dropPath(x, rate = 0, { training = true, seed = null } = {}) {
  if (!training || rate <= 0) return x;
  if (rate >= 1) throw new Error('dropPath rate must be < 1');
  return tf.tidy(() => {
    const keep = 1 - rate;
    const maskShape = [x.shape[0], ...new Array(x.shape.length - 1).fill(1)];
    const random = tf.randomUniform(maskShape, 0, 1, 'float32', seed);
    const mask = tf.div(tf.cast(tf.greaterEqual(random, rate), 'float32'), keep);
    return tf.mul(x, mask);
  });
}

/** LayerScale：按最后一维缩放。 */
function layerScale(x, gamma) {
  return tf.tidy(() => tf.mul(x, gamma));
}

/**
 * Global Response Normalization（ConvNeXt V2）。
 * 输入 NHWC；按样本、通道对 H×W 做 L2 归一化。
 */
function grn(x, { epsilon = 1e-6, gamma = null, beta = null } = {}) {
  if (x.shape.length !== 4) throw new Error('grn expects NHWC rank-4 tensor');
  return tf.tidy(() => {
    const gx = tf.sqrt(tf.add(tf.mean(tf.square(x), [1, 2], true), epsilon));
    let y = tf.div(x, gx);
    if (gamma) y = tf.mul(y, gamma);
    if (beta) y = tf.add(y, beta);
    return y;
  });
}

module.exports = { dropPath, layerScale, grn };
