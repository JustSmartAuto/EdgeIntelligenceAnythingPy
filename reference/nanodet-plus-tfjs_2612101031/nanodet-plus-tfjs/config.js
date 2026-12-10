// NanoDet-Plus TF.js 复刻版配置：检测任务（TopCam2 部件定位）
// 结构对齐 nanodet-plus/config/nanodet-plus-m_416.yml
const path = require('path');

const ROOT = __dirname;
const DATASET = path.resolve(ROOT, '..', '2806-P1_TopCam2部件定位_2612081209_20261208_181822');
const SPLIT = path.join(DATASET, 'split', 'yolo');

const config = {
  // 数据集：split/yolo 下的 YOLO 格式（images/{train,test} + labels/{train,test}）
  datasetDir: SPLIT,
  trainDir: path.join(SPLIT, 'images', 'train'),
  testDir: path.join(SPLIT, 'images', 'test'),
  classNames: ['护套', '锁舌', 'D环', '扣公母'],
  numClasses: 4,

  // 输入尺寸（对齐 416 配置）
  inputSize: 416,
  channels: 3,

  // 模型结构（对齐 nanodet-plus-m_416.yml）
  backbone: {
    modelSize: '1.0x',
    outStages: [2, 3, 4],
    activation: 'LeakyReLU',
  },
  fpn: {
    inChannels: [116, 232, 464],
    outChannels: 96,
    kernelSize: 5,
    numExtraLevel: 1,
    useDepthwise: true,
    activation: 'LeakyReLU',
  },
  head: {
    numClasses: 4,
    inputSize: 416,
    featChannels: 96,
    stackedConvs: 2,
    kernelSize: 5,
    strides: [8, 16, 32, 64],
    regMax: 7,
    normType: 'BN',
    topk: 13,
    iouFactor: 3.0,
    minK: 9,
    assignIouThr: 0.1,
    lossQflWeight: 0.5,
    lossDflWeight: 0.25,
    lossBboxWeight: 3.0,
    qflBeta: 2.0,
  },
  auxHead: {
    numClasses: 4,
    inputChannel: 192, // 2 * fpn.outChannels
    featChannels: 192,
    stackedConvs: 4,
    strides: [8, 16, 32, 64],
    regMax: 7,
  },

  // 训练超参数（小数据集：适中学习率 + 余弦退火）
  epochs: 120,
  batchSize: 4,
  learningRate: 0.0015,
  weightDecay: 0.05,
  warmupSteps: 30,
  warmupRatio: 0.01,
  gradClip: 10,
  validationSplit: 0.0, // 已用 test 集作验证
  seed: 1234,
  detachEpoch: 0,

  // 数据增强（小样本下保留水平翻转，减弱亮度/对比度扰动）
  augment: {
    horizontalFlip: true,
    verticalFlip: false,
    brightness: 0.08,
    contrast: [0.85, 1.15],
  },

  // 归一化（对齐 416 配置的 mean/std）
  normalize: {
    mean: [103.53, 116.28, 123.675],
    std: [57.375, 57.12, 58.395],
  },

  // 输出模型路径（TF.js graph/layers 格式：model.json + weights.bin）
  modelPath: path.join(ROOT, 'models', 'model.json'),

  // 推理选项（对齐 nanodet-main 的 modelOptions 字段）
  scoreThr: 0.35,
  nmsIouThr: 0.6,
  maxResults: 100,
  scaleBox: 1.0,
  activateScore: false,

  // 每类分数阈值：小目标类（扣公母）分数天花板较低，用低阈值使其正确框入选 NMS
  classScoreThr: { 3: 0.40 },
};

module.exports = { config, ROOT, DATASET, SPLIT };
