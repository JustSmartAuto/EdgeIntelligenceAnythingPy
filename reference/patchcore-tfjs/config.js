// 全局默认配置（Node 侧）。浏览器侧的同名常量见 browser/demo.js。
const path = require('path');

const ROOT = __dirname;

const config = {
  // 主干与特征
  backbone: 'wideresnet50',
  layers: ['layer2', 'layer3'],
  patchsize: 3,
  pretrainEmbedDim: 1024,
  targetEmbedDim: 1024,
  anomalyScoreNumNN: 1,
  smoothing: 4,
  // 预处理（对齐 sample_training.sh：--resize 256 --imagesize 224）
  resize: 256,
  imagesize: 224,
  // coreset
  sampler: {
    method: 'approx_greedy',
    percentage: 0.1,
    projectionDim: 128,
    startingPoints: 10,
    seed: 0,
  },
  // 目录
  modelDir: path.join(ROOT, 'models'),
  outputDir: path.join(ROOT, 'outputs'),
  dataDir: path.join(ROOT, 'data'),
  port: 8899,
};

module.exports = { config, ROOT };
