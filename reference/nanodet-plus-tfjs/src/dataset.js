// 数据集加载与预处理：OK/NG 目录 -> 归一化张量
const fs = require('fs');
const path = require('path');
const jpeg = require('jpeg-js');
const tf = require('@tensorflow/tfjs');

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

// 递归收集 jpg/jpeg/png 文件，目录名即类别名
function listSamples(config) {
  const samples = [];
  for (const className of config.classNames) {
    const dir = path.join(config.datasetDir, className);
    if (!fs.existsSync(dir)) throw new Error(`类别目录不存在: ${dir}`);
    const label = config.classNames.indexOf(className);
    for (const name of fs.readdirSync(dir)) {
      if (/\.(jpe?g|png)$/i.test(name)) {
        samples.push({ filePath: path.join(dir, name), label, className });
      }
    }
  }
  if (samples.length === 0) throw new Error('数据集中没有找到图片');
  return samples;
}

function shuffleSamples(samples, seed) {
  const rng = mulberry32(seed);
  const shuffled = samples.slice();
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

function splitSamples(samples, validationSplit, seed) {
  const shuffled = shuffleSamples(samples, seed);
  const valCount = Math.max(1, Math.round(shuffled.length * validationSplit));
  return {
    train: shuffled.slice(valCount),
    val: shuffled.slice(0, valCount),
  };
}

// 双线性缩放 + 可选翻转/亮度增强 -> Float32Array [size,size,3]，值域 0..1
function preprocessImage(decoded, size, augment, rng) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size * size * 3);
  const flipH = !!(augment && augment.horizontalFlip && rng() < 0.5);
  const flipV = !!(augment && augment.verticalFlip && rng() < 0.5);
  const brightness = augment && augment.brightness > 0
    ? 1 + (rng() * 2 - 1) * augment.brightness
    : 1;
  for (let y = 0; y < size; y++) {
    const fy = (y + 0.5) * (sh / size) - 0.5;
    const sy0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const sy1 = Math.max(0, Math.min(sh - 1, sy0 + 1));
    const wy = Math.max(0, Math.min(1, fy - sy0));
    for (let x = 0; x < size; x++) {
      const fx = (x + 0.5) * (sw / size) - 0.5;
      const sx0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const sx1 = Math.max(0, Math.min(sw - 1, sx0 + 1));
      const wx = Math.max(0, Math.min(1, fx - sx0));
      const tx = flipH ? size - 1 - x : x;
      const ty = flipV ? size - 1 - y : y;
      for (let c = 0; c < 3; c++) {
        const p00 = data[(sy0 * sw + sx0) * 4 + c];
        const p10 = data[(sy0 * sw + sx1) * 4 + c];
        const p01 = data[(sy1 * sw + sx0) * 4 + c];
        const p11 = data[(sy1 * sw + sx1) * 4 + c];
        const top = p00 * (1 - wx) + p10 * wx;
        const bottom = p01 * (1 - wx) + p11 * wx;
        const value = (top * (1 - wy) + bottom * wy) * brightness / 255;
        out[(ty * size + tx) * 3 + c] = Math.max(0, Math.min(1, value));
      }
    }
  }
  return out;
}

function decodeImage(filePath) {
  if (!fs.existsSync(filePath)) throw new Error(`图片不存在: ${filePath}`);
  return jpeg.decode(fs.readFileSync(filePath), { useTArray: true, formatAsRGBA: true });
}

function samplesToTensors(samples, config, augment, seed) {
  const rng = mulberry32(seed == null ? config.seed : seed);
  const n = samples.length;
  const xs = new Float32Array(n * config.inputSize * config.inputSize * 3);
  const ys = new Float32Array(n);
  samples.forEach((sample, i) => {
    const decoded = decodeImage(sample.filePath);
    xs.set(preprocessImage(decoded, config.inputSize, augment, rng), i * config.inputSize * config.inputSize * 3);
    ys[i] = sample.label;
  });
  return {
    xs: tf.tensor4d(xs, [n, config.inputSize, config.inputSize, 3]),
    ys: tf.tensor2d(ys, [n, 1]),
  };
}

module.exports = {
  listSamples,
  shuffleSamples,
  splitSamples,
  decodeImage,
  preprocessImage,
  samplesToTensors,
  mulberry32,
};
