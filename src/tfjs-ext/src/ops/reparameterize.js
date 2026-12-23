'use strict';

const tf = require('../runtime/tf');

function asTensor(value) {
  return value instanceof tf.Tensor ? value : tf.tensor(value);
}

/**
 * 把 Conv2d + BatchNorm 折叠为一组 weight/bias。
 * weight: [kh, kw, in, out]，bias: [out] 或 null。
 */
function fuseConvBatchNorm({ weight, bias = null, bn }) {
  const w = asTensor(weight);
  const b = bias ? asTensor(bias) : tf.zeros([w.shape[3]]);
  const gamma = asTensor(bn.gamma);
  const beta = asTensor(bn.beta);
  const mean = asTensor(bn.mean);
  const variance = asTensor(bn.variance);
  const epsilon = bn.epsilon ?? 1e-5;
  return tf.tidy(() => {
    const scale = tf.div(gamma, tf.sqrt(tf.add(variance, epsilon)));
    const fusedWeight = tf.mul(w, tf.reshape(scale, [1, 1, 1, -1]));
    const fusedBias = tf.add(tf.mul(tf.sub(b, mean), scale), beta);
    return { weight: fusedWeight, bias: fusedBias };
  });
}

/** 合并多个同形状卷积分支（RepVGG/FastViT 推理重参数化）。 */
function fuseConvBranches(branches) {
  if (!branches.length) throw new Error('branches must not be empty');
  return tf.tidy(() => {
    const shape = branches[0].weight.shape;
    let weight = tf.zeros(shape);
    let bias = tf.zeros([shape[3]]);
    for (const branch of branches) {
      const w = asTensor(branch.weight);
      if (w.shape.join(',') !== shape.join(',')) throw new Error('branch weight shape mismatch');
      weight = tf.add(weight, w);
      if (branch.bias) bias = tf.add(bias, asTensor(branch.bias));
    }
    return { weight, bias };
  });
}

/** 先合并分支，再折叠 BatchNorm；branches[i].bn 可选。 */
function reparameterizeConv({ branches, bn = null, epsilon = 1e-5 }) {
  return tf.tidy(() => {
    const fused = fuseConvBranches(branches);
    if (!bn) return fused;
    return fuseConvBatchNorm({ weight: fused.weight, bias: fused.bias, bn: { ...bn, epsilon } });
  });
}

module.exports = { fuseConvBatchNorm, fuseConvBranches, reparameterizeConv };
