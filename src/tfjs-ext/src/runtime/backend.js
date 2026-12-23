'use strict';

const tfDefault = require('./tf');

/**
 * 按优先顺序初始化后端，并在运行期发生错误时自动回退。
 * 适用于 WebGPU → WebGL → CPU 的浏览器/Node 统一策略。
 */
class BackendManager {
  constructor({ tf = tfDefault, order = ['webgpu', 'webgl', 'cpu'], probe = null } = {}) {
    this.tf = tf;
    this.order = order.slice();
    this.probe = probe;
    this.backend = null;
    this.failures = [];
  }

  async init() {
    for (const backend of this.order) {
      try {
        const ok = await this.tf.setBackend(backend);
        if (ok === false) throw new Error('setBackend returned false');
        await this.tf.ready();
        if (this.probe && !(await this.probe(backend))) throw new Error('probe failed');
        this.backend = backend;
        return backend;
      } catch (error) {
        this.failures.push({ backend, error: error.message });
      }
    }
    throw new Error(`no usable backend: ${this.failures.map((f) => `${f.backend}(${f.error})`).join(', ')}`);
  }

  /** 当前后端失败时，按剩余顺序尝试。 */
  async run(fn) {
    if (!this.backend) await this.init();
    const start = this.order.indexOf(this.backend);
    const candidates = this.order.slice(start < 0 ? 0 : start);
    let lastError;
    for (const backend of candidates) {
      try {
        await this.tf.setBackend(backend);
        await this.tf.ready();
        if (this.probe && !(await this.probe(backend))) throw new Error('probe failed');
        this.backend = backend;
        return await fn(backend);
      } catch (error) {
        lastError = error;
        this.failures.push({ backend, error: error.message });
      }
    }
    throw lastError || new Error('no usable backend');
  }
}

/** 纯函数：从可用后端中选择第一个受支持的后端。 */
function pickBackend(order, supported) {
  return order.find((backend) => supported.includes(backend)) || null;
}

module.exports = { BackendManager, pickBackend };
