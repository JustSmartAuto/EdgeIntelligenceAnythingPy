'use strict';

const tf = require('../runtime/tf');

function causalMask(qLen, kLen, offset = 0) {
  const rows = tf.range(0, qLen).reshape([qLen, 1]).add(offset);
  const cols = tf.range(0, kLen).reshape([1, kLen]);
  const blocked = tf.cast(tf.greater(cols, rows), 'float32').mul(-1e9);
  return tf.reshape(blocked, [1, 1, qLen, kLen]);
}

function attend(q, k, v, { causal = false, scale = null, offset = 0 } = {}) {
  return tf.tidy(() => {
    const d = q.shape[3];
    let scores = tf.matMul(q, k, false, true);
    scores = tf.mul(scores, scale ?? 1 / Math.sqrt(d));
    if (causal) scores = tf.add(scores, causalMask(q.shape[2], k.shape[2], offset));
    return tf.matMul(tf.softmax(scores, -1), v);
  });
}

/** 标准 scaled dot-product attention，q/k/v 形状 [B,H,S,D]。 */
function mathAttention(q, k, v, options = {}) {
  return attend(q, k, v, options);
}

/**
 * 分块注意力：按 query 序列切块，降低峰值内存。
 * 与 mathAttention 数值等价，适合浏览器端长序列/高分辨率 token。
 */
function chunkedAttention(q, k, v, { chunkSize = 128, causal = false, scale = null } = {}) {
  return tf.tidy(() => {
    const seq = q.shape[2];
    if (seq <= chunkSize) return attend(q, k, v, { causal, scale, offset: 0 });
    const outputs = [];
    for (let start = 0; start < seq; start += chunkSize) {
      const len = Math.min(chunkSize, seq - start);
      const qChunk = tf.slice(q, [0, 0, start, 0], [q.shape[0], q.shape[1], len, q.shape[3]]);
      outputs.push(attend(qChunk, k, v, { causal, scale, offset: start }));
    }
    return tf.concat(outputs, 2);
  });
}

/**
 * 注意力后端调度：按后端能力、序列长度选择实现，失败自动回退。
 */
class AttentionScheduler {
  constructor({ backend = 'cpu', order = ['flash', 'sdpa', 'math'] } = {}) {
    this.backend = backend;
    this.order = order.slice();
    this.backends = new Map();
    this.register('flash', chunkedAttention, { backends: ['webgpu'], minSeq: 256 });
    this.register('sdpa', mathAttention, { backends: ['webgpu', 'webgl', 'cpu'], minSeq: 0 });
    this.register('math', mathAttention, { backends: ['webgpu', 'webgl', 'cpu'], minSeq: 0 });
  }

  register(name, fn, { backends = ['cpu'], minSeq = 0 } = {}) {
    this.backends.set(name, { fn, backends: new Set(backends), minSeq });
    return this;
  }

  choose({ seqLen = 1, backend = this.backend } = {}) {
    for (const name of this.order) {
      const entry = this.backends.get(name);
      if (entry && entry.backends.has(backend) && seqLen >= entry.minSeq) return name;
    }
    return 'math';
  }

  run(q, k, v, options = {}) {
    const seqLen = q.shape[2];
    const backend = options.backend || this.backend;
    const start = this.choose({ seqLen, backend });
    const startIndex = this.order.indexOf(start);
    const candidates = this.order.slice(startIndex < 0 ? 0 : startIndex);
    let lastError;
    for (const name of candidates) {
      const entry = this.backends.get(name);
      if (!entry || !entry.backends.has(backend)) continue;
      try {
        return entry.fn(q, k, v, options);
      } catch (error) {
        lastError = error;
      }
    }
    throw lastError || new Error('no attention backend available');
  }
}

module.exports = { causalMask, mathAttention, chunkedAttention, AttentionScheduler };
