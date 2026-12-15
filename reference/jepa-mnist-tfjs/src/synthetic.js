// 合成手写风格数字（28x28 灰度，0..255）：无 MNIST IDX 文件时的离线冒烟数据源。
// 思路与主工作台「内置示例·分类（手写数字）」一致：程序内生成，不依赖外部资源。
// 5x7 点阵字形 -> 随机缩放/平移/旋转 -> 最近邻栅格化 -> 高斯噪声。
const { mulberry32, splitTrainVal } = require('./data');

// 每行 5 bit，7 行
const FONT5x7 = [
  ['01110', '10001', '10011', '10101', '11001', '10001', '01110'], // 0
  ['00100', '01100', '00100', '00100', '00100', '00100', '01110'], // 1
  ['01110', '10001', '00001', '00010', '00100', '01000', '11111'], // 2
  ['11111', '00010', '00100', '00010', '00001', '10001', '01110'], // 3
  ['00010', '00110', '01010', '10010', '11111', '00010', '00010'], // 4
  ['11111', '10000', '11110', '00001', '00001', '10001', '01110'], // 5
  ['00110', '01000', '10000', '11110', '10001', '10001', '01110'], // 6
  ['11111', '00001', '00010', '00100', '01000', '01000', '01000'], // 7
  ['01110', '10001', '10001', '01110', '10001', '10001', '01110'], // 8
  ['01110', '10001', '10001', '01111', '00001', '00010', '01100'], // 9
];

function drawDigit(label, rng, size = 28) {
  const glyph = FONT5x7[label];
  const out = new Uint8Array(size * size);
  const scale = 2.6 + rng() * 0.9;                    // 字形放大倍数
  const rot = (rng() * 2 - 1) * 12 * Math.PI / 180;   // 旋转 ±12°
  const tx = (rng() * 2 - 1) * 2.5;                   // 平移（像素）
  const ty = (rng() * 2 - 1) * 2.5;
  const ink = 170 + rng() * 85;                       // 笔画强度
  const noise = 6 + rng() * 10;
  const cos = Math.cos(-rot), sin = Math.sin(-rot);
  const cx = (size - 1) / 2, cy = (size - 1) / 2;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      // 反向映射到 5x7 字形坐标
      const dx = x - cx - tx, dy = y - cy - ty;
      const gx = (cos * dx - sin * dy) / scale + 2.5;
      const gy = (sin * dx + cos * dy) / scale + 3.5;
      let v = 0;
      const ix = Math.floor(gx), iy = Math.floor(gy);
      if (ix >= 0 && ix < 5 && iy >= 0 && iy < 7 && glyph[iy][ix] === '1') v = ink;
      const n = (rng() + rng() + rng() - 1.5) * noise; // 近似高斯
      out[y * size + x] = Math.max(0, Math.min(255, Math.round(v + n)));
    }
  }
  return out;
}

// 生成与 loadImageSet 同构的数据集（含 train/val 划分）
function loadSyntheticSet({ trainPerClass = 600, testPerClass = 100, valSplit = 0.1, seed = 42 } = {}) {
  const size = 28;
  const nTrain = trainPerClass * 10;
  const nTest = testPerClass * 10;
  const trainImages = new Uint8Array(nTrain * size * size);
  const testImages = new Uint8Array(nTest * size * size);
  const trainLabels = new Uint8Array(nTrain);
  const testLabels = new Uint8Array(nTest);
  const rng = mulberry32(seed);
  for (let c = 0; c < 10; c++) {
    for (let k = 0; k < trainPerClass; k++) {
      const i = c * trainPerClass + k;
      trainImages.set(drawDigit(c, rng), i * size * size);
      trainLabels[i] = c;
    }
    for (let k = 0; k < testPerClass; k++) {
      const i = c * testPerClass + k;
      testImages.set(drawDigit(c, rng), i * size * size);
      testLabels[i] = c;
    }
  }
  const { trainIdx, valIdx } = splitTrainVal(trainLabels, valSplit, seed);
  return { trainImages, trainLabels, testImages, testLabels, trainIdx, valIdx, imgSize: size };
}

module.exports = { loadSyntheticSet, drawDigit, FONT5x7 };
