'use strict';

const tf = require('../runtime/tf');

function asTensor(value) {
  return value instanceof tf.Tensor ? value : tf.tensor(value);
}

function reductionAxes(rank, axis) {
  const dim = axis < 0 ? rank + axis : axis;
  const axes = [];
  for (let i = 0; i < rank; i++) if (i !== dim) axes.push(i);
  return axes;
}

/**
 * 逐通道仿射量化（模拟 INT8/INT4 的 weight-only 量化）。
 * bits=32 时直接返回原值，便于做基线。
 */
function affineQuantize(weight, { bits = 8, axis = -1 } = {}) {
  const w = asTensor(weight);
  if (bits >= 32) {
    return { scale: tf.scalar(1), zeroPoint: tf.scalar(0), quantized: tf.round(w), dequantized: tf.clone(w), bits };
  }
  const qmax = 2 ** bits - 1;
  const axes = reductionAxes(w.shape.length, axis);
  return tf.tidy(() => {
    const min = axes.length ? tf.min(w, axes, true) : tf.min(w);
    const max = axes.length ? tf.max(w, axes, true) : tf.max(w);
    const scale = tf.maximum(tf.div(tf.sub(max, min), qmax), tf.scalar(1e-8));
    const zeroPoint = tf.round(tf.neg(tf.div(min, scale)));
    const quantized = tf.clipByValue(tf.round(tf.div(tf.sub(w, min), scale)), 0, qmax);
    const dequantized = tf.add(tf.mul(quantized, scale), min);
    return { scale, zeroPoint, quantized, dequantized, bits };
  });
}

/** 仅返回反量化后的张量（用于 QAT/精度评估）。 */
function fakeQuantize(weight, options = {}) {
  return affineQuantize(weight, options).dequantized;
}

function quantizationError(original, dequantized) {
  return tf.tidy(() => {
    const diff = tf.abs(tf.sub(original, dequantized));
    return {
      max: tf.max(diff).dataSync()[0],
      mean: tf.mean(diff).dataSync()[0],
    };
  });
}

/**
 * 量化矩阵：按后端/误差约束选择权重精度方案。
 * 默认误差是经验值，真实选型应用校准集重新测量。
 */
class QuantizationMatrix {
  constructor() {
    this.schemes = new Map();
    this.register('fp32', { bits: 32, memoryFactor: 1, backends: ['webgpu', 'webgl', 'cpu'], maxError: 0 });
    this.register('fp16', { bits: 16, memoryFactor: 0.5, backends: ['webgpu', 'webgl', 'cpu'], maxError: 1e-3 });
    this.register('int8', { bits: 8, memoryFactor: 0.25, backends: ['webgpu', 'webgl', 'cpu'], maxError: 5e-3 });
    this.register('q4f16', { bits: 4, memoryFactor: 0.25, backends: ['webgpu', 'cpu'], maxError: 2e-2 });
  }

  register(name, meta) {
    this.schemes.set(name, meta);
    return this;
  }

  choose({ backend = 'cpu', maxError = Infinity, prefer = ['q4f16', 'int8', 'fp16', 'fp32'] } = {}) {
    for (const name of prefer) {
      const scheme = this.schemes.get(name);
      if (scheme && scheme.backends.includes(backend) && scheme.maxError <= maxError) return name;
    }
    return 'fp32';
  }

  snapshot() {
    const out = {};
    for (const [name, meta] of this.schemes) out[name] = { ...meta, backends: meta.backends.slice() };
    return out;
  }
}

module.exports = { affineQuantize, fakeQuantize, quantizationError, QuantizationMatrix };
