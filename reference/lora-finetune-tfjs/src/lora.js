// LoRA / mLoRA 自定义层（UMD 兼容 Node 与浏览器）
// 数学与 reference/sam3_lora-main 一致：
//   Δ = (x·Aᵀ·Bᵀ)·(α/r)，A ~ U(-1/√in, 1/√in)，B = 0
//   因此训练起始时 Δ ≡ 0，适配器模型与基座输出完全一致。
'use strict';
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');

function initBound(inDim) {
  return 1 / Math.sqrt(Math.max(1, inDim));
}

function zerosInit() {
  return tf.initializers.zeros();
}

function uniformInit(inDim, seed) {
  const bound = initBound(inDim);
  return tf.initializers.randomUniform({ min: -bound, max: bound, seed });
}

function asTensor(inputs) {
  return Array.isArray(inputs) ? inputs[0] : inputs;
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
    this.scale = this.alpha / this.rank;
    this.seed = args.seed || 1337;
  }

  build(inputShape) {
    const inDim = this.inputDim || inputShape[inputShape.length - 1];
    this.inputDim = inDim;
    this.loraA = this.addWeight(
      'lora_A', [this.rank, inDim], 'float32', uniformInit(inDim, this.seed), true);
    this.loraB = this.addWeight(
      'lora_B', [this.outDim, this.rank], 'float32', zerosInit(), true);
    this.built = true;
  }

  computeOutputShape(inputShape) {
    return inputShape.slice(0, -1).concat([this.outDim]);
  }

  call(inputs) {
    const x = asTensor(inputs);
    return tf.tidy(() => {
      const u = tf.matMul(x, this.loraA.read(), false, true); // [B, r]
      const d = tf.matMul(u, this.loraB.read(), false, true); // [B, out]
      return tf.mul(d, this.scale);
    });
  }

  getConfig() {
    return Object.assign({}, super.getConfig(), {
      rank: this.rank,
      alpha: this.alpha,
      outDim: this.outDim,
      inputDim: this.inputDim,
    });
  }

  // 合并用的增量矩阵 [out, in]
  delta() {
    return tf.tidy(() => tf.mul(tf.matMul(this.loraB.read(), this.loraA.read()), this.scale));
  }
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
    this.scale = this.alpha / this.rank;
    this.seed = args.seed || 1337;
  }

  build(inputShape) {
    const inDim = this.inputDim || inputShape[inputShape.length - 1];
    this.inputDim = inDim;
    this.loraA = this.addWeight(
      'lora_A', [1, 1, inDim, this.rank], 'float32', uniformInit(inDim, this.seed), true);
    this.loraB = this.addWeight(
      'lora_B', [1, 1, this.rank, this.outDim], 'float32', zerosInit(), true);
    this.built = true;
  }

  computeOutputShape(inputShape) {
    return inputShape.slice(0, -1).concat([this.outDim]);
  }

  call(inputs) {
    const x = asTensor(inputs);
    return tf.tidy(() => {
      const u = tf.conv2d(x, this.loraA.read(), 1, 'same');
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
    });
  }

  // 合并用的 1x1 卷积核 [1,1,in,out]
  delta() {
    return tf.tidy(() => {
      const a = this.loraA.read();
      const b = this.loraB.read();
      const flat = tf.matMul(
        tf.reshape(b, [this.outDim, this.rank]),
        tf.reshape(a, [this.rank, this.inputDim]));
      return tf.mul(tf.reshape(flat, [1, 1, this.inputDim, this.outDim]), this.scale);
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
    this.scale = this.alpha / this.rank;
    this.seed = args.seed || 1337;
    this.lastGates = null;
  }

  build(inputShape) {
    const inDim = this.inputDim || inputShape[inputShape.length - 1];
    this.inputDim = inDim;
    const bound = initBound(inDim);
    this.expertA = [];
    this.expertB = [];
    for (let i = 0; i < this.experts; i++) {
      this.expertA.push(this.addWeight(
        `expert${i}_A`, [this.rank, inDim], 'float32', uniformInit(inDim, this.seed + i), true));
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

  call(inputs) {
    const x = asTensor(inputs);
    return tf.tidy(() => {
      let logits = tf.add(tf.matMul(x, this.routerW.read()), this.routerB.read());
      if (this.temperature !== 1) logits = tf.div(logits, this.temperature);
      let g = tf.softmax(logits);
      if (this.topK > 0 && this.topK < this.experts) g = hardTopKGates(g, this.topK);
      if (this.lastGates) this.lastGates.dispose();
      this.lastGates = tf.keep(g);

      const parts = [];
      for (let i = 0; i < this.experts; i++) {
        const u = tf.matMul(x, this.expertA[i].read(), false, true);
        const d = tf.matMul(u, this.expertB[i].read(), false, true);
        const gi = tf.slice(g, [0, i], [-1, 1]);
        parts.push(tf.mul(d, gi));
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

module.exports = { LoRALinear, LoRAConv2D, MLoRALinear, initBound };
