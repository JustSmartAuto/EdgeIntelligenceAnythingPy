// MNIST IDX 原始文件解析 + 训练/验证/测试划分 + 批次采样
// 与 ../vit-mnist-tfjs_2612111155/vit-mnist-tfjs/src/data.js 同源。
// 数据源：node download-data.js 下载的 IDX 文件（train-images-idx3-ubyte 等）。
// IDX 格式（大端）：magic(4B) | size in dim0 (4B) | ... | data
const fs = require('fs');
const path = require('path');

function readIdx(filePath) {
  const buf = fs.readFileSync(filePath);
  const magic = buf.readUInt32BE(0);
  const elementType = (magic >> 8) & 0xff;
  const dims = magic & 0xff;
  if (elementType !== 0x08) throw new Error(`不支持的 IDX 元素类型: 0x${elementType.toString(16)} (${filePath})`);
  if (dims !== 1 && dims !== 3) throw new Error(`不支持的 IDX 维度: ${dims} (${filePath})`);
  const sizes = [];
  for (let i = 0; i < dims; i++) sizes.push(buf.readUInt32BE(4 + i * 4));
  const dataStart = 4 + dims * 4;
  const total = sizes.reduce((a, b) => a * b, 1);
  if (buf.length - dataStart < total) throw new Error(`IDX 数据不完整: ${filePath}`);
  return { buf, sizes, dataStart };
}

function loadImages(file) {
  const { buf, sizes, dataStart } = readIdx(file);
  if (sizes.length !== 3) throw new Error(`图像维度异常: ${file}`);
  return { images: new Uint8Array(buf.buffer, buf.byteOffset + dataStart, sizes[0] * sizes[1] * sizes[2]), sizes };
}

function loadLabels(file) {
  const { buf, sizes, dataStart } = readIdx(file);
  if (sizes.length !== 1) throw new Error(`标签维度异常: ${file}`);
  return new Uint8Array(buf.buffer, buf.byteOffset + dataStart, sizes[0]);
}

const IDX_FILES = [
  'train-images-idx3-ubyte', 'train-labels-idx1-ubyte',
  't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte',
];

function hasMnist(dataDir) {
  return IDX_FILES.every((f) => fs.existsSync(path.join(dataDir, f)));
}

// ---- 可复现随机数（mulberry32，与参考工程同源） ----
function mulberry32(seed) {
  let t = seed >>> 0;
  return function rng() {
    t += 0x6d2b79f5;
    let r = t;
    r = Math.imul(r ^ (r >>> 15), r | 1);
    r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

// 90/10 训练/验证划分（固定 seed 可复现）
function splitTrainVal(labels, valSplit, seed) {
  const n = labels.length;
  const nVal = Math.round(n * valSplit);
  const order = Array.from({ length: n }, (_, i) => i);
  const rng = mulberry32(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return { trainIdx: order.slice(0, n - nVal), valIdx: order.slice(n - nVal) };
}

function shuffledOrder(n, seed) {
  const order = Array.from({ length: n }, (_, i) => i);
  const rng = mulberry32(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

// 从 IDX 目录加载完整数据集（train/test + train/val 划分）
function loadImageSet(dataDir, valSplit = 0.1, seed = 42) {
  const train = loadImages(path.join(dataDir, IDX_FILES[0]));
  const trainLabels = loadLabels(path.join(dataDir, IDX_FILES[1]));
  const test = loadImages(path.join(dataDir, IDX_FILES[2]));
  const testLabels = loadLabels(path.join(dataDir, IDX_FILES[3]));
  const { trainIdx, valIdx } = splitTrainVal(trainLabels, valSplit, seed);
  return {
    trainImages: train.images,
    trainLabels,
    testImages: test.images,
    testLabels,
    trainIdx,
    valIdx,
    imgSize: train.sizes[1],
  };
}

module.exports = {
  readIdx, hasMnist, splitTrainVal, shuffledOrder, mulberry32, loadImageSet, IDX_FILES,
};
