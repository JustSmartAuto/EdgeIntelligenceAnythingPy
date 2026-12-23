'use strict';

const tfDefault = require('./tf');

/**
 * 算子能力矩阵：显式记录“某算子在某后端是否可用”，
 * 并提供按优先级回退与探测能力。
 */
class CapabilityMatrix {
  constructor() {
    this.ops = new Map();
  }

  register(op, backends, meta = {}) {
    this.ops.set(op, { backends: new Set(backends), ...meta });
    return this;
  }

  supports(op, backend) {
    const entry = this.ops.get(op);
    return Boolean(entry && entry.backends.has(backend));
  }

  require(op, backend) {
    if (!this.supports(op, backend)) throw new Error(`op "${op}" is not supported on backend "${backend}"`);
    return true;
  }

  fallback(op, order = ['webgpu', 'webgl', 'cpu']) {
    return order.find((backend) => this.supports(op, backend)) || null;
  }

  list(op) {
    const entry = this.ops.get(op);
    return entry ? Array.from(entry.backends) : [];
  }

  snapshot() {
    const out = {};
    for (const [op, entry] of this.ops) out[op] = Array.from(entry.backends);
    return out;
  }
}

/** 默认矩阵：只登记本项目实际使用的算子。 */
function createDefaultMatrix() {
  const all = ['webgpu', 'webgl', 'cpu'];
  return new CapabilityMatrix()
    .register('matMul', all)
    .register('conv2d', all)
    .register('depthwiseConv2d', all)
    .register('softmax', all)
    .register('sigmoid', all)
    .register('siluMul', all, { fused: true })
    .register('fusedNorm', all, { fused: true })
    .register('blurPool2d', all)
    .register('dropPath', all)
    .register('layerScale', all)
    .register('grn', all)
    .register('attentionMath', all)
    .register('attentionChunked', all)
    .register('attentionFlash', ['webgpu'], { optional: true })
    .register('quantizeAffine', ['cpu', 'webgl'])
    .register('quantizeQ4F16', ['webgpu', 'cpu'], { optional: true });
}

/**
 * 用最小张量探测算子可执行性。
 * probes: { opName: (tf) => Tensor|Promise<Tensor> }
 */
async function probeCapabilities(tf = tfDefault, matrix = createDefaultMatrix(), probes = {}) {
  const backend = tf.getBackend();
  const report = {};
  for (const [op, probe] of Object.entries(probes)) {
    try {
      const result = probe(tf);
      const tensor = await result;
      if (tensor && typeof tensor.dispose === 'function') tensor.dispose();
      report[op] = { ok: true, backend };
    } catch (error) {
      report[op] = { ok: false, backend, error: error.message };
      const entry = matrix.ops.get(op);
      if (entry) entry.backends.delete(backend);
    }
  }
  return report;
}

module.exports = { CapabilityMatrix, createDefaultMatrix, probeCapabilities };
