// LoRA 家族自定义层（UMD 兼容 Node 与浏览器）
// 对齐 reference/mLoRA-main 的四种变体：
//   lora   : Δ = (x·Aᵀ·Bᵀ)·α/r，A kaiming 初始化、B 置零、输入 dropout
//   dora   : W' = m ⊙ (W0 + Δᵀ)/‖W0 + Δᵀ‖_col，m 可训练（Weight-Decomposed）
//   vera   : Δ = diag(b)·B·diag(d)·A，A/B 冻结随机，仅训练 b/d（VeRA）
//   mlora  : N 个低秩专家 + 路由门控（见 MLoRALinear）
// 所有变体在训练 0 步时 Δ ≡ 0，与基座输出完全一致。
'use strict';
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');

function asTensor(inputs) {
  return Array.isArray(inputs) ? inputs[0] : inputs;
}

function isTraining(kwargs) {
  return !!(kwargs && kwargs.training);
}

// peft 默认：U(-1/√in, 1/√in)
function uniformInit(inDim, seed) {
  const bound = 1 / Math.sqrt(Math.max(1, inDim));
  return tf.initializers.randomUniform({ min: -bound, max: bound, seed });
}

// mLoRA 默认：kaiming_normal_(a=√5) → std = √(2/((1+a²)·fan_in)) = 1/√(3·fan_in)
function kaimingNormalInit(inDim, seed) {
  const std = 1 / Math.sqrt(3 * Math.max(1, inDim));
  return tf.initializers.truncatedNormal({ stddev: std, seed });
}

function makeInit(mode, inDim, seed) {
  if (mode === 'kaiming_normal' || mode === 'normal') return kaimingNormalInit(inDim, seed);
  if (mode === 'zeros') return tf.initializers.zeros();
  return uniformInit(inDim, seed);
}

// TopK 在 tfjs 中没有梯度，改为在 JS 侧求出 0/1 掩码再作为常量参与计算：
// 门控值仍可回传梯度给 router，TopK 不进入计算图。
function hardTopKGates(gates, k) {
  const shape = gates.shape;
  if (!shape || shape.length !== 2 || shape[0] == null) return gates;
  const [rows, experts] = shape;
  const values = gates.dataSync();
  const mask = new Float32Array(rows * experts);
  for (let b = 0; b < rows; b++) {
    const order = Array.from({ length: experts }, (_, i) => i)
      .sort((x, y) => values[b * experts + y] - values[b * experts + x]);
    for (let i = 0; i < Math.min(k, experts); i++) mask[b * experts + order[i]] = 1;
  }
  const maskT = tf.tensor2d(mask, [rows, experts], 'float32');
  const masked = tf.mul(gates, maskT);
  return tf.div(masked, tf.add(tf.sum(masked, -1, true), 1e-8));
}

// ---------------------------------------------------------------- LoRALinear
class LoRALinear extends tf.layers.Layer {
  static get className() {
    return 'LoRALinear';
  }

  constructor(args = {}) {
    super(args);
    this.rank = Math.max(1, args.rank || 4);
    this.alpha = args.alpha === undefined ? this.rank : args.alpha;
    this.outDim = args.outDim;
    this.inputDim = args.inputDim || 0;
    this.variant = args.variant || 'lora';
    this.dropout = args.dropout || 0;
    this.init = args.init || 'uniform';
    this.rsLora = !!args.rsLora;
    this.dInitial = args.dInitial === undefined ? 0.1 : args.dInitial;
    this.scale = this.rsLora
      ? this.alpha / Math.sqrt(this.rank)
      : this.alpha / this.rank;
    this.seed = args.seed || 1337;
    this.baseWeight = args.baseWeight || null;
  }

  build(inputShape) {
    const inDim = this.inputDim || inputShape[inputShape.length - 1];
    this.inputDim = inDim;
    const trainableLora = this.variant !== 'vera';
    this.loraA = this.addWeight(
      'lora_A', [this.rank, inDim], 'float32', makeInit(this.init, inDim, this.seed), trainableLora);
    this.loraB = this.addWeight(
      'lora_B', [this.outDim, this.rank], 'float32', zerosInit(), trainableLora);

    if (this.variant === 'dora') {
      // 幅值参数化：m = ‖W0‖ + Δm，Δm 零初始化，保证初始 W' = W0
      this.magDelta = this.addWeight(
        'magnitude_delta', [1, this.outDim], 'float32', tf.initializers.zeros(), true);
      if (!this.baseWeight) throw new Error('DoRA 需要 baseWeight（Dense 目标层权重）');
      this.baseW = tf.keep(this.baseWeight.clone());
      this.baseNorm = tf.keep(tf.tidy(() => tf.sqrt(tf.sum(tf.square(this.baseW), 0))));
    }
    if (this.variant === 'vera') {
      this.veraD = this.addWeight(
        'vera_d', [this.rank], 'float32',
        tf.initializers.constant({ value: this.dInitial }), true);
      this.veraB = this.addWeight(
        'vera_b', [this.outDim], 'float32', tf.initializers.zeros(), true);
    }
    this.built = true;
  }

  computeOutputShape(inputShape) {
    return inputShape.slice(0, -1).concat([this.outDim]);
  }

  lowRank(x, training) {
    if (this.variant === 'vera') {
      // VeRA 不使用 dropout / scaling
      const u = tf.matMul(x, this.loraA.read(), false, true); // [B, r]
      const du = tf.mul(u, this.veraD.read()); // [B, r]
      const v = tf.matMul(du, this.loraB.read(), false, true); // [B, out]
      return tf.mul(v, this.veraB.read()); // [B, out]
    }
    let xd = x;
    if (this.dropout > 0 && training) xd = tf.dropout(x, this.dropout);
    const u = tf.matMul(xd, this.loraA.read(), false, true);
    const v = tf.matMul(u, this.loraB.read(), false, true);
    return tf.mul(v, this.scale);
  }

  call(inputs, kwargs) {
    const x = asTensor(inputs);
    return tf.tidy(() => {
      if (this.variant === 'dora') {
        // DoRA 在权重空间做幅值分解（不放 dropout，保证可精确合并）：
        //   W' = m ⊙ (W0 + BA·s)/‖W0 + BA·s‖_col，输出 x·(W' − W0)
        const wDelta = tf.mul(tf.matMul(this.loraB.read(), this.loraA.read()), this.scale);
        const weights = tf.add(this.baseW, tf.transpose(wDelta)); // [in, out]
        const norm = tf.sqrt(tf.add(tf.sum(tf.square(weights), 0), tf.scalar(1e-12)));
        const magnitude = tf.add(this.baseNorm, tf.reshape(this.magDelta.read(), [this.outDim]));
        const wPrime = tf.mul(tf.div(weights, norm), magnitude); // [in, out]
        return tf.matMul(x, tf.sub(wPrime, this.baseW));
      }
      return this.lowRank(x, isTraining(kwargs)); // [B, out]
    });
  }

  getConfig() {
    return Object.assign({}, super.getConfig(), {
      rank: this.rank,
      alpha: this.alpha,
      outDim: this.outDim,
      inputDim: this.inputDim,
      variant: this.variant,
      dropout: this.dropout,
      init: this.init,
      rsLora: this.rsLora,
      dInitial: this.dInitial,
    });
  }
}

function zerosInit() {
  return tf.initializers.zeros();
}

// ---------------------------------------------------------------- LoRAConv2D
// 1x1 降维 + 1x1 升维，等价于给卷积核叠加一个 1x1 的 LoCon 增量。
class LoRAConv2D extends tf.layers.Layer {
  static get className() {
    return 'LoRAConv2D';
  }

  constructor(args = {}) {
    super(args);
    this.rank = Math.max(1, args.rank || 4);
    this.alpha = args.alpha === undefined ? this.rank : args.alpha;
    this.outDim = args.outDim;
    this.inputDim = args.inputDim || 0;
    this.dropout = args.dropout || 0;
    this.init = args.init || 'uniform';
    this.rsLora = !!args.rsLora;
    this.scale = this.rsLora ? this.alpha / Math.sqrt(this.rank) : this.alpha / this.rank;
    this.seed = args.seed || 1337;
  }

  build(inputShape) {
    const inDim = this.inputDim || inputShape[inputShape.length - 1];
    this.inputDim = inDim;
    this.loraA = this.addWeight(
      'lora_A', [1, 1, inDim, this.rank], 'float32', makeInit(this.init, inDim, this.seed), true);
    this.loraB = this.addWeight(
      'lora_B', [1, 1, this.rank, this.outDim], 'float32', zerosInit(), true);
    this.built = true;
  }

  computeOutputShape(inputShape) {
    return inputShape.slice(0, -1).concat([this.outDim]);
  }

  call(inputs, kwargs) {
    const x = asTensor(inputs);
    return tf.tidy(() => {
      const xd = this.dropout > 0 && isTraining(kwargs) ? tf.dropout(x, this.dropout) : x;
      const u = tf.conv2d(xd, this.loraA.read(), 1, 'same');
      const d = tf.conv2d(u, this.loraB.read(), 1, 'same');
      return tf.mul(d, this.scale);
    });
  }

  getConfig() {
    return Object.assign({}, super.getConfig(), {
      rank: this.rank,
      alpha: this.alpha,
      outDim: this.outDim,
      inputDim: this.inputDim,
      dropout: this.dropout,
      init: this.init,
      rsLora: this.rsLora,
    });
  }
}

// ---------------------------------------------------------------- mLoRALinear
// 多个低秩专家 + 输入相关路由：g = softmax(x·Wr/τ)，可选 top-k。
class MLoRALinear extends tf.layers.Layer {
  static get className() {
    return 'MLoRALinear';
  }

  constructor(args = {}) {
    super(args);
    this.rank = Math.max(1, args.rank || 4);
    this.alpha = args.alpha === undefined ? this.rank : args.alpha;
    this.outDim = args.outDim;
    this.inputDim = args.inputDim || 0;
    this.experts = Math.max(1, args.experts || 4);
    this.topK = args.topK || 0;
    this.temperature = args.temperature || 1;
    this.dropout = args.dropout || 0;
    this.init = args.init || 'uniform';
    this.rsLora = !!args.rsLora;
    this.scale = this.rsLora ? this.alpha / Math.sqrt(this.rank) : this.alpha / this.rank;
    this.seed = args.seed || 1337;
    this.lastGates = null;
  }

  build(inputShape) {
    const inDim = this.inputDim || inputShape[inputShape.length - 1];
    this.inputDim = inDim;
    const bound = 1 / Math.sqrt(Math.max(1, inDim));
    const init = () => makeInit(this.init, inDim, this.seed);
    this.expertA = [];
    this.expertB = [];
    for (let i = 0; i < this.experts; i++) {
      this.expertA.push(this.addWeight(
        `expert${i}_A`, [this.rank, inDim], 'float32', init(), true));
      this.expertB.push(this.addWeight(
        `expert${i}_B`, [this.outDim, this.rank], 'float32', zerosInit(), true));
    }
    this.routerW = this.addWeight(
      'router_W', [inDim, this.experts], 'float32',
      tf.initializers.randomUniform({ min: -bound, max: bound, seed: this.seed + 977 }), true);
    this.routerB = this.addWeight(
      'router_b', [this.experts], 'float32', zerosInit(), true);
    this.built = true;
  }

  computeOutputShape(inputShape) {
    return inputShape.slice(0, -1).concat([this.outDim]);
  }

  gates(inputs) {
    return tf.tidy(() => {
      const x = asTensor(inputs);
      let logits = tf.add(tf.matMul(x, this.routerW.read()), this.routerB.read());
      if (this.temperature !== 1) logits = tf.div(logits, this.temperature);
      let g = tf.softmax(logits);
      if (this.topK > 0 && this.topK < this.experts) g = hardTopKGates(g, this.topK);
      return g;
    });
  }

  call(inputs, kwargs) {
    const x = asTensor(inputs);
    return tf.tidy(() => {
      let logits = tf.add(tf.matMul(x, this.routerW.read()), this.routerB.read());
      if (this.temperature !== 1) logits = tf.div(logits, this.temperature);
      let g = tf.softmax(logits);
      if (this.topK > 0 && this.topK < this.experts) g = hardTopKGates(g, this.topK);
      if (this.lastGates) this.lastGates.dispose();
      this.lastGates = tf.keep(g);

      const xd = this.dropout > 0 && isTraining(kwargs) ? tf.dropout(x, this.dropout) : x;
      const parts = [];
      for (let i = 0; i < this.experts; i++) {
        const u = tf.matMul(xd, this.expertA[i].read(), false, true);
        const d = tf.matMul(u, this.expertB[i].read(), false, true);
        parts.push(tf.mul(d, tf.slice(g, [0, i], [-1, 1])));
      }
      const sum = parts.length === 1 ? parts[0] : tf.addN(parts);
      return tf.mul(sum, this.scale);
    });
  }

  // Switch Transformer 式负载均衡：N·Σ(mean_i − 1/N)²
  loadBalanceLoss() {
    if (!this.lastGates) return tf.scalar(0);
    return tf.tidy(() => {
      const mean = tf.mean(this.lastGates, 0);
      const target = tf.scalar(1 / this.experts);
      return tf.mul(tf.sum(tf.square(tf.sub(mean, target))), this.experts);
    });
  }

  getConfig() {
    return Object.assign({}, super.getConfig(), {
      rank: this.rank,
      alpha: this.alpha,
      outDim: this.outDim,
      inputDim: this.inputDim,
      experts: this.experts,
      topK: this.topK,
      temperature: this.temperature,
      dropout: this.dropout,
      init: this.init,
      rsLora: this.rsLora,
    });
  }

  // 静态门控合并：Σ g_i · (B_i A_i) α/r
  delta(gates) {
    return tf.tidy(() => {
      const weights = gates || new Array(this.experts).fill(1 / this.experts);
      const parts = [];
      for (let i = 0; i < this.experts; i++) {
        const base = tf.matMul(this.expertB[i].read(), this.expertA[i].read());
        parts.push(tf.mul(base, this.scale * weights[i]));
      }
      return tf.addN(parts);
    });
  }
}

tf.serialization.registerClass(LoRALinear);
tf.serialization.registerClass(LoRAConv2D);
tf.serialization.registerClass(MLoRALinear);

module.exports = { LoRALinear, LoRAConv2D, MLoRALinear };
