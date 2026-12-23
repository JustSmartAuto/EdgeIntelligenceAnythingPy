'use strict';

const tf = require('../runtime/tf');

/**
 * 模型权重 EMA。用法：
 *   const ema = new ModelEMA(model.trainableWeights.map(w => w.val));
 *   ... 每步 optimizer 更新后 ema.update();
 *   ema.applyTo(model.trainableWeights.map(w => w.val));
 */
class ModelEMA {
  constructor(variables, { decay = 0.999, warmup = true } = {}) {
    if (!variables.length) throw new Error('variables must not be empty');
    this.decay = decay;
    this.warmup = warmup;
    this.step = 0;
    this.shadows = variables.map((v) => tf.variable(tf.clone(v)));
  }

  effectiveDecay() {
    if (!this.warmup) return this.decay;
    return Math.min(this.decay, (1 + this.step) / (10 + this.step));
  }

  update(variables) {
    if (variables.length !== this.shadows.length) throw new Error('variable count mismatch');
    const d = this.effectiveDecay();
    tf.tidy(() => {
      variables.forEach((v, i) => {
        const shadow = this.shadows[i];
        shadow.assign(tf.add(tf.mul(shadow, d), tf.mul(v, 1 - d)));
      });
    });
    this.step += 1;
    return d;
  }

  applyTo(variables) {
    if (variables.length !== this.shadows.length) throw new Error('variable count mismatch');
    tf.tidy(() => {
      variables.forEach((v, i) => v.assign(this.shadows[i]));
    });
  }

  state() {
    return this.shadows.map((s) => Array.from(s.dataSync()));
  }

  setState(state) {
    if (state.length !== this.shadows.length) throw new Error('state length mismatch');
    tf.tidy(() => {
      state.forEach((values, i) => this.shadows[i].assign(tf.tensor(values, this.shadows[i].shape)));
    });
  }

  dispose() {
    this.shadows.forEach((s) => s.dispose());
    this.shadows = [];
  }
}

module.exports = { ModelEMA };
