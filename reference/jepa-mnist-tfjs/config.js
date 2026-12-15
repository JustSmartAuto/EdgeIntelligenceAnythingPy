// JEPA-MNIST TF.js 配置
// 架构对齐 docs/jepa-theory-to-practice-zhihu.md 与 I-JEPA / LeWorldModel：
//   Context Encoder（ViT）→ Predictor → 预测目标 patch 的潜表征；
//   Target Encoder 为 Context Encoder 的 EMA 副本（stop-grad 目标）；
//   损失 = 目标位置 MSE + sigregCoef × SIGReg（防表征坍缩，默认仅 EMA）。
// 结构组件复用 ../vit-mnist-tfjs_2612111155/vit-mnist-tfjs 的 PatchEmbed/TransformerBlock 写法。
const path = require('path');

const ROOT = __dirname;
// 默认数据目录（node download-data.js 下载 MNIST IDX 到此；缺失时自动回退合成数字）
const MNIST_DIR = path.join(ROOT, 'data', 'mnist');

const config = {
  dataDir: MNIST_DIR,
  numClasses: 10,
  imgSize: 28,
  channels: 1,

  // 归一化（与参考 ViT 工程一致，输入 0..1）
  mean: 0.1307,
  std: 0.3081,

  // 模型结构：28x28 / patch 7 -> 4x4=16 tokens（无 CLS，I-JEPA 风格）
  model: {
    imgSize: 28,
    patchSize: 7,
    inChans: 1,
    embedDim: 64,        // context/target encoder 宽度
    depth: 6,            // encoder TransformerBlock 数
    numHeads: 4,
    mlpRatio: 4.0,
    dropout: 0.0,        // 自监督预训练默认不用 dropout
    predictorDepth: 2,   // predictor 比 encoder 浅（瓶颈式预测器）
    predictorHeads: 4,
  },

  // JEPA 掩码：每步随机一个 targetBlock x targetBlock 的 patch 块作为预测目标，
  // context 图像把这些 patch 像素置 0；target encoder 看完整图像。
  mask: {
    targetBlock: 2,      // 2x2=4 个 patch（16 个中的 4 个，25%）
  },

  // 阶段一：自监督预训练（无标签）
  pretrain: {
    epochs: 20,
    batchSize: 128,
    learningRate: 1e-3,
    weightDecay: 1e-4,   // decoupled weight decay（AdamW 语义）
    gradClip: 1.0,
    emaMomentum: 0.996,  // target encoder EMA：θ̄ ← τ θ̄ + (1-τ) θ
    sigregCoef: 0.0,     // >0 时叠加 SIGReg 正态性正则（LeWorldModel 做法）
    sigregProj: 64,      // SIGReg 随机投影方向数
    warmupEpochs: 2,
    seed: 42,
  },

  // 阶段二：线性探测（冻结 encoder，仅训练 mean-pool -> Linear(10) 分类头）
  probe: {
    epochs: 10,
    batchSize: 128,
    learningRate: 1e-3,
    labelSmoothing: 0.1,
    gradClip: 1.0,
  },

  valSplit: 0.1,
  seed: 42,

  // 合成冒烟数据（无 MNIST IDX 时自动使用）：每类 train/test 张数
  synthetic: { trainPerClass: 600, testPerClass: 100 },

  // 输出（两个模型分目录存放，避免 weights.bin 互相覆盖）
  //   encoder/    ：JEPA 自监督表征模型（输出 patch tokens）
  //   classifier/ ：冻结 encoder + 池化 + 线性头（推理用）
  encoderPath: path.join(ROOT, 'models', 'encoder', 'model.json'),
  classifierPath: path.join(ROOT, 'models', 'classifier', 'model.json'),

  numTestSamples: 0, // 0 = 全量测试集（predict.js 用）
};

module.exports = { config, ROOT };
