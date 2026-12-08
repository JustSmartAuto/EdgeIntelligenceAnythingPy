// NanoDet-Plus TF.js 复刻版配置（参考 nanodet-main 的 modelOptions 风格）
const path = require('path');

const ROOT = __dirname;
const DATASET = path.resolve(ROOT, '..', '2806-P1-织带缺陷_2612071658');

const config = {
  // 数据集：目录名为类别名（OK / NG）
  datasetDir: DATASET,
  classNames: ['OK', 'NG'], // 索引即类别 id：0 -> OK, 1 -> NG
  positiveClass: 'NG', // sigmoid 输出表示“是 NG（缺陷）”的概率

  // 输入：原图约 643x643，缩放到统一尺寸
  inputSize: 64,
  channels: 3,

  // 训练超参数
  epochs: 60,
  batchSize: 16,
  learningRate: 0.003,
  validationSplit: 0.2,
  seed: 1234,

  // 数据增强
  augment: {
    horizontalFlip: true,
    verticalFlip: true,
    brightness: 0.12,
  },

  // 输出模型路径（TF.js graph/layers 格式：model.json + weights.bin）
  modelPath: path.join(ROOT, 'models', 'model.json'),

  // 推理选项（对齐 nanodet-main 的 modelOptions 字段）
  minScore: 0.5,
  maxResults: 1,
  scaleBox: 1.0,
  activateScore: false,
};

module.exports = { config, ROOT, DATASET };
