// JEPA-MNIST 模型（TF.js，UMD：浏览器挂载 window.__jepa / Node 挂载 module.exports）
// 架构对齐 docs/jepa-theory-to-practice-zhihu.md、I-JEPA 与 LeWorldModel：
//
//   原图 x ── Target Encoder（EMA，stop-grad）── S_y（目标 patch 表征）
//   遮蔽图 ── Context Encoder ── S_x ── Predictor ── Ŝ_y ≈ S_y（MSE）
//
//   - Context/Target Encoder：PatchEmbed(Conv7x7/s7) + 可学习位置编码 + N×TransformerBlock + LN，
//     无 CLS token，输出 patch token 序列 [B,16,D]（I-JEPA 风格）；
//   - Predictor：更浅的 Transformer（默认 2 层），输入/输出均为 [B,16,D]；
//   - 目标 patch 由训练侧随机选取（默认 2x2 block），context 图像对应像素置 0；
//   - Target Encoder 参数是 Context Encoder 的指数滑动平均（emaUpdate），不回传梯度；
//   - 可选 SIGReg 正态性正则（sigregLoss，LeWorldModel/LeJEPA 的 Epps-Pulley 形式）防坍缩；
//   - 线性探测：buildClassifier 冻结 encoder，mean-pool + Linear(10)。
//
// 基础组件（PatchEmbed/MultiHeadSelfAttention/transformerBlock 等）写法复用
// ../vit-mnist-tfjs_2612111155/vit-mnist-tfjs/src/vit-model.js：
// 标准层功能性组合保证 trainableWeights 被跟踪、variableGrads 可求导。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('jepa-model.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

// ---------- 截断正态（对齐 nn.init.trunc_normal_(std=0.02)，截断 ±2*std） ----------
function truncNormalTensor(shape, std, seed) {
  const n = shape.reduce((a, b) => a * b, 1);
  const vals = new Float32Array(n);
  let s = (seed >>> 0) || 1;
  const rng = () => {
    s ^= s << 13; s >>>= 0;
    s ^= s >> 17;
    s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
  let i = 0;
  while (i < n) {
    const u1 = Math.max(rng(), 1e-9);
    const u2 = rng();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    if (z < -2 || z > 2) continue;
    vals[i++] = z * std;
  }
  return TF.tensor(vals, shape, 'float32');
}

// ---------- 输入常量归一化层（无可训练权重） ----------
class InputNormalize extends TF.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.mean = args.mean == null ? 0.1307 : args.mean;
    this.std = args.std == null ? 0.3081 : args.std;
  }
  call(inputs) {
    return TF.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      return x.sub(this.mean).div(this.std);
    });
  }
  computeOutputShape(inputShape) { return inputShape; }
  getConfig() {
    const base = super.getConfig();
    return { ...base, mean: this.mean, std: this.std };
  }
  static get className() { return 'InputNormalize'; }
}
TF.serialization.registerClass(InputNormalize);

// ---------- Patch Embedding：NHWC [B,28,28,1] -> [B,16,D] ----------
class PatchEmbed extends TF.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.imgSize = args.imgSize == null ? 28 : args.imgSize;
    this.patchSize = args.patchSize == null ? 7 : args.patchSize;
    this.inChans = args.inChans == null ? 1 : args.inChans;
    this.embedDim = args.embedDim == null ? 64 : args.embedDim;
    this.numPatches = (this.imgSize / this.patchSize) ** 2;
  }
  build(inputShape) {
    const k = this.patchSize;
    this.kernel = this.addWeight('kernel', [k, k, this.inChans, this.embedDim], 'float32', TF.initializers.glorotUniform());
    this.bias = this.addWeight('bias', [this.embedDim], 'float32', TF.initializers.zeros());
    this.built = true;
  }
  call(inputs) {
    return TF.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      const y = TF.conv2d(x, this.kernel.read(), this.patchSize, 'same', 'NHWC');
      const b = y.shape[0], h = y.shape[1], w = y.shape[2], c = y.shape[3];
      return TF.add(y, this.bias.read()).reshape([b, h * w, c]);
    });
  }
  computeOutputShape(inputShape) { return [inputShape[0], this.numPatches, this.embedDim]; }
  getConfig() {
    const base = super.getConfig();
    return { ...base, imgSize: this.imgSize, patchSize: this.patchSize, inChans: this.inChans, embedDim: this.embedDim };
  }
  static get className() { return 'PatchEmbed'; }
}
TF.serialization.registerClass(PatchEmbed);

// ---------- 可学习位置编码（无 CLS，I-JEPA 风格） ----------
class AddPos extends TF.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.numPatches = args.numPatches == null ? 16 : args.numPatches;
    this.embedDim = args.embedDim == null ? 64 : args.embedDim;
    this.seed = args.seed == null ? 11 : args.seed;
  }
  build(inputShape) {
    const posInit = truncNormalTensor([1, this.numPatches, this.embedDim], 0.02, this.seed * 1000 + 2);
    this.posEmbed = this.addWeight('pos_embed', [1, this.numPatches, this.embedDim], 'float32', TF.initializers.zeros());
    this.posEmbed.write(posInit);
    posInit.dispose();
    this.built = true;
  }
  call(inputs) {
    return TF.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      return x.add(this.posEmbed.read());
    });
  }
  computeOutputShape(inputShape) { return inputShape; }
  getConfig() {
    const base = super.getConfig();
    return { ...base, numPatches: this.numPatches, embedDim: this.embedDim, seed: this.seed };
  }
  static get className() { return 'AddPos'; }
}
TF.serialization.registerClass(AddPos);

// ---------- 多头自注意力（自定义层，对齐 nn.MultiheadAttention） ----------
// 注意：3D x 2D matMul 先展平成 2D 再 reshape（TF.js batchMatMul 对第二输入梯度形状有误）。
class MultiHeadSelfAttention extends TF.layers.Layer {
  constructor(args = {}) {
    super(args);
    this.embedDim = args.embedDim == null ? 64 : args.embedDim;
    this.numHeads = args.numHeads == null ? 4 : args.numHeads;
    if (this.embedDim % this.numHeads !== 0) throw new Error('embedDim 必须能被 numHeads 整除');
    this.headDim = this.embedDim / this.numHeads;
  }
  build(inputShape) {
    const d = this.embedDim;
    this.inProjWeight = this.addWeight('in_proj_weight', [3 * d, d], 'float32', TF.initializers.glorotUniform());
    this.inProjBias = this.addWeight('in_proj_bias', [3 * d], 'float32', TF.initializers.zeros());
    this.outProjWeight = this.addWeight('out_proj_weight', [d, d], 'float32', TF.initializers.glorotUniform());
    this.outProjBias = this.addWeight('out_proj_bias', [d], 'float32', TF.initializers.zeros());
    this.built = true;
  }
  call(inputs) {
    return TF.tidy(() => {
      const x = Array.isArray(inputs) ? inputs[0] : inputs;
      const [b, t, d] = x.shape;
      const h = this.numHeads;
      const hd = this.headDim;
      const x2d = x.reshape([b * t, d]);
      const qkv = TF.matMul(x2d, this.inProjWeight.read(), false, true).add(this.inProjBias.read());
      const q = qkv.slice([0, 0], [b * t, d]).reshape([b, t, d]);
      const k = qkv.slice([0, d], [b * t, d]).reshape([b, t, d]);
      const v = qkv.slice([0, 2 * d], [b * t, d]).reshape([b, t, d]);
      const splitHeads = (t2) => t2.reshape([b, t, h, hd]).transpose([0, 2, 1, 3]);
      const qh = splitHeads(q), kh = splitHeads(k), vh = splitHeads(v);
      const scores = TF.matMul(qh, kh, false, true).mul(1 / Math.sqrt(hd));
      const weights = TF.softmax(scores, 3);
      const ctx = TF.matMul(weights, vh);
      const merged = ctx.transpose([0, 2, 1, 3]).reshape([b * t, d]);
      return TF.matMul(merged, this.outProjWeight.read(), false, true)
        .add(this.outProjBias.read())
        .reshape([b, t, d]);
    });
  }
  computeOutputShape(inputShape) { return inputShape; }
  getConfig() {
    const base = super.getConfig();
    return { ...base, embedDim: this.embedDim, numHeads: this.numHeads };
  }
  static get className() { return 'MultiHeadSelfAttention'; }
}
TF.serialization.registerClass(MultiHeadSelfAttention);

// ---------- Transformer Block（Pre-LN + MHA + 残差；Pre-LN + MLP(GELU) + 残差） ----------
function transformerBlock(x, prefix, cfg) {
  const d = cfg.embedDim;
  const hidden = Math.floor(d * cfg.mlpRatio);
  const xn = TF.layers.layerNormalization({ epsilon: 1e-6, name: `${prefix}/norm1` }).apply(x);
  const attnOut = new MultiHeadSelfAttention({ embedDim: d, numHeads: cfg.numHeads, name: `${prefix}/attn` }).apply(xn);
  const h = TF.layers.add({ name: `${prefix}/add1` }).apply([x, attnOut]);
  const hn = TF.layers.layerNormalization({ epsilon: 1e-6, name: `${prefix}/norm2` }).apply(h);
  const g = TF.layers.activation({ activation: 'gelu', name: `${prefix}/mlp_act` })
    .apply(TF.layers.dense({ units: hidden, useBias: true, name: `${prefix}/mlp_fc1` }).apply(hn));
  const fc2 = TF.layers.dense({ units: d, useBias: true, name: `${prefix}/mlp_fc2` }).apply(g);
  return TF.layers.add({ name: `${prefix}/add2` }).apply([h, fc2]);
}

function normalizeModelCfg(c) {
  const m = {
    imgSize: c.imgSize == null ? 28 : c.imgSize,
    patchSize: c.patchSize == null ? 7 : c.patchSize,
    inChans: c.inChans == null ? 1 : c.inChans,
    embedDim: c.embedDim == null ? 64 : c.embedDim,
    depth: c.depth == null ? 6 : c.depth,
    numHeads: c.numHeads == null ? 4 : c.numHeads,
    mlpRatio: c.mlpRatio == null ? 4.0 : c.mlpRatio,
    predictorDepth: c.predictorDepth == null ? 2 : c.predictorDepth,
    predictorHeads: c.predictorHeads == null ? 4 : c.predictorHeads,
  };
  if (m.embedDim % m.numHeads !== 0) throw new Error('embedDim 必须能被 numHeads 整除');
  if (m.imgSize % m.patchSize !== 0) throw new Error('imgSize 必须能被 patchSize 整除');
  m.numPatches = (m.imgSize / m.patchSize) ** 2;
  return m;
}

// ---------- Context/Target Encoder：图像 -> patch tokens [B,16,D] ----------
// namePrefix 用于区分 online/target 两套同构模型的层名（TF.js 层名全局唯一）。
function buildEncoder(cfg, namePrefix = 'encoder') {
  const m = normalizeModelCfg(cfg || {});
  const input = TF.input({ shape: [m.imgSize, m.imgSize, m.inChans], name: `${namePrefix}_input`, dtype: 'float32' });
  const normed = new InputNormalize({
    mean: cfg.mean == null ? 0.1307 : cfg.mean,
    std: cfg.std == null ? 0.3081 : cfg.std,
    name: `${namePrefix}/input_norm`,
  }).apply(input);
  const embed = new PatchEmbed({
    imgSize: m.imgSize, patchSize: m.patchSize, inChans: m.inChans, embedDim: m.embedDim,
    name: `${namePrefix}/patch_embed`,
  }).apply(normed);
  let x = new AddPos({ numPatches: m.numPatches, embedDim: m.embedDim, seed: 11, name: `${namePrefix}/pos` }).apply(embed);
  for (let i = 0; i < m.depth; i++) x = transformerBlock(x, `${namePrefix}/blocks_${i}`, m);
  x = TF.layers.layerNormalization({ epsilon: 1e-6, name: `${namePrefix}/norm` }).apply(x);
  return TF.model({ inputs: input, outputs: x, name: namePrefix });
}

// ---------- Predictor：tokens [B,16,D] -> 预测表征 [B,16,D]（更浅的瓶颈 Transformer） ----------
function buildPredictor(cfg) {
  const m = normalizeModelCfg(cfg || {});
  const input = TF.input({ shape: [m.numPatches, m.embedDim], name: 'predictor_input', dtype: 'float32' });
  const pc = { ...m, numHeads: m.predictorHeads };
  let x = input;
  for (let i = 0; i < m.predictorDepth; i++) x = transformerBlock(x, `predictor/blocks_${i}`, pc);
  x = TF.layers.layerNormalization({ epsilon: 1e-6, name: 'predictor/norm' }).apply(x);
  return TF.model({ inputs: input, outputs: x, name: 'predictor' });
}

// ---------- 线性探测分类器：冻结 encoder，mean-pool -> Linear(numClasses) ----------
function buildClassifier(encoder, numClasses = 10) {
  encoder.trainable = false; // 线性探测协议：表征冻结，只训练分类头
  const pooled = TF.layers.globalAveragePooling1d({ name: 'probe_pool' }).apply(encoder.outputs[0]);
  const logits = TF.layers.dense({ units: numClasses, useBias: true, name: 'probe_head' }).apply(pooled);
  return TF.model({ inputs: encoder.inputs, outputs: logits, name: 'jepa_classifier' });
}

// ---------- Target Encoder EMA 更新：θ̄ ← τ θ̄ + (1-τ) θ ----------
// 两模型同构，weights 顺序一致；直接 read/write，避免 getWeights/setWeights 的额外拷贝。
function emaUpdate(target, online, tau) {
  const n = online.weights.length;
  for (let i = 0; i < n; i++) {
    const tw = target.weights[i];
    const ow = online.weights[i].read();
    const old = tw.read();
    const next = TF.tidy(() => old.mul(tau).add(ow.mul(1 - tau)));
    tw.write(next);   // assign 为拷贝语义，next 可立即释放
    next.dispose();
  }
}

// 把 online 权重复制到 target（训练开始时初始化 EMA 副本）
// 注意：getWeights() 返回的是变量底层 tf.Variable 引用而非拷贝，直接 dispose 会释放原权重；
// 必须 clone 后再 setWeights（assign 为拷贝语义），clone 由 tidy 统一回收。
function copyWeights(target, online) {
  TF.tidy(() => {
    target.setWeights(online.getWeights().map((w) => w.clone()));
  });
}

// ---------- SIGReg 正态性正则（LeWorldModel/LeJEPA，Epps-Pulley 形式） ----------
// z: [B,D] 表征；projW: [D,K] 固定随机投影（训练前以固定种子生成，不可训练）。
// 对每个投影方向标准化后，比较经验特征函数与标准正态特征函数：
//   loss = mean_{k,w}[(E cos(w·t) - e^{-w²/2})² + (E sin(w·t))²]
function sigregLoss(z, projW) {
  return TF.tidy(() => {
    const t = TF.matMul(z, projW); // [B,K]
    const mean = t.mean(0, true);
    const std = t.sub(mean).square().mean(0, true).add(1e-6).sqrt();
    const tn = t.sub(mean).div(std);
    const M = 8;
    const w = TF.tensor1d(Array.from({ length: M }, (_, i) => (i + 1) * 0.4)); // 频率网格 0.4..3.2
    const arg = tn.expandDims(2).mul(w.reshape([1, 1, M])); // [B,K,M]
    const ecos = arg.cos().mean(0); // [K,M]
    const esin = arg.sin().mean(0);
    const gauss = w.square().neg().div(2).exp().reshape([1, M]);
    return ecos.sub(gauss).square().add(esin.square()).mean();
  });
}

// SIGReg 随机投影矩阵（固定种子，训练全程不变）
function makeSigregProjection(embedDim, numProj, seed = 7) {
  const p = truncNormalTensor([embedDim, numProj], 1.0, seed);
  const scaled = TF.tidy(() => p.div(Math.sqrt(embedDim)));
  p.dispose();
  return scaled;
}

const api = {
  buildEncoder, buildPredictor, buildClassifier,
  emaUpdate, copyWeights, sigregLoss, makeSigregProjection,
  truncNormalTensor, InputNormalize, PatchEmbed, AddPos, MultiHeadSelfAttention, transformerBlock,
};
if (typeof module !== 'undefined' && module.exports) {
  module.exports = api;
} else {
  global.__jepa = api;
}
})(typeof window !== 'undefined' ? window : globalThis);
