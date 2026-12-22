// 数据集：内置合成数据、PNG 类别目录、通用 bin 数据包。
'use strict';
const fs = require('fs');
const path = require('path');
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');
const { decodePNG, resizeRGB, mulberry32, shuffleIndices, readJSON } = require('./common');

// 合成数据集：按类别生成不同颜色 + 纹理，离线可跑，标签线性可分性适中。
function synthetic(opts = {}) {
  const classes = opts.classes || 3;
  const perClass = opts.perClass || 8;
  const size = opts.size || 64;
  const seed = opts.seed || 1;
  const rand = mulberry32(seed);
  const total = classes * perClass;
  const images = new Float32Array(total * size * size * 3);
  const labels = new Int32Array(total);

  for (let i = 0; i < total; i++) {
    const label = Math.floor(i / perClass);
    labels[i] = label;
    const hue = label / classes;
    const base = [
      Math.cos(hue * Math.PI * 2) * 0.5 + 0.5,
      Math.cos((hue + 1 / 3) * Math.PI * 2) * 0.5 + 0.5,
      Math.cos((hue + 2 / 3) * Math.PI * 2) * 0.5 + 0.5,
    ];
    const freq = 2 + label * 3;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const stripe = 0.5 + 0.5 * Math.sin((x + y * 0.6) * freq * Math.PI / size);
        const noise = (rand() - 0.5) * 0.24;
        const offset = ((i * size + y) * size + x) * 3;
        for (let c = 0; c < 3; c++) {
          const value = base[c] * (0.45 + 0.55 * stripe) + noise;
          images[offset + c] = Math.min(1, Math.max(0, value));
        }
      }
    }
  }
  return { images, labels, classes, inputSize: size, names: Array.from({ length: classes }, (_, i) => `class_${i}`) };
}

// 类别子目录 + PNG；非目标尺寸做双线性缩放
function loadImageFolder(root, opts = {}) {
  const size = opts.size || 64;
  const names = fs.readdirSync(root, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  if (!names.length) throw new Error(`目录下没有类别子目录：${root}`);
  const samples = [];
  names.forEach((name, label) => {
    const dir = path.join(root, name);
    const files = fs.readdirSync(dir).filter((f) => /\.png$/i.test(f)).sort();
    for (const file of files) {
      const img = resizeRGB(decodePNG(fs.readFileSync(path.join(dir, file))), size);
      samples.push({ label, data: img.data });
    }
  });
  if (!samples.length) throw new Error(`没有找到 PNG 图片：${root}`);
  const images = new Float32Array(samples.length * size * size * 3);
  const labels = new Int32Array(samples.length);
  samples.forEach((sample, i) => {
    labels[i] = sample.label;
    for (let p = 0; p < sample.data.length; p++) images[i * sample.data.length + p] = sample.data[p] / 255;
  });
  return { images, labels, classes: names.length, inputSize: size, names };
}

// 通用数据包：pack.json + float32 原始文件（采样自外部导出脚本）
function loadPack(jsonFile, opts = {}) {
  const pack = readJSON(jsonFile);
  const size = opts.size || pack.inputSize;
  const baseDir = path.dirname(jsonFile);
  const total = pack.samples.length;
  const images = new Float32Array(total * size * size * 3);
  const labels = new Int32Array(total);
  pack.samples.forEach((sample, i) => {
    labels[i] = sample.label;
    const buffer = fs.readFileSync(path.join(baseDir, sample.file));
    const view = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength >> 2);
    const count = size * size * 3;
    for (let p = 0; p < count; p++) {
      images[i * count + p] = view[p] > 1 ? view[p] / 255 : view[p];
    }
  });
  return { images, labels, classes: pack.classes.length || pack.classes, inputSize: size, names: pack.classes };
}

function split(dataset, valRatio, seed) {
  const total = dataset.labels.length;
  const order = shuffleIndices(total, seed || 1);
  const valCount = Math.max(1, Math.floor(total * (valRatio || 0)));
  const trainIdx = order.slice(0, total - valCount);
  const valIdx = valCount ? order.slice(total - valCount) : [];
  const per = dataset.inputSize * dataset.inputSize * 3;
  const pick = (idx) => {
    const count = idx.length;
    const images = new Float32Array(count * per);
    const labels = new Int32Array(count);
    idx.forEach((src, i) => {
      labels[i] = dataset.labels[src];
      images.set(dataset.images.subarray(src * per, (src + 1) * per), i * per);
    });
    return {
      images, labels, classes: dataset.classes, inputSize: dataset.inputSize, names: dataset.names,
    };
  };
  return { train: pick(trainIdx), val: valCount ? pick(valIdx) : null };
}

function toTensors(dataset) {
  const [n, size] = [dataset.labels.length, dataset.inputSize];
  return {
    xs: tf.tensor4d(dataset.images, [n, size, size, 3]),
    ys: tf.tensor1d(Int32Array.from(dataset.labels), 'int32'),
  };
}

function loadDataset(spec, opts = {}) {
  if (!spec || spec === 'synthetic') {
    return synthetic({
      classes: opts.classes,
      perClass: opts.perClass || 8,
      size: opts.size,
      seed: opts.seed,
    });
  }
  const stat = fs.statSync(spec);
  if (stat.isDirectory()) return loadImageFolder(spec, opts);
  if (/\.json$/i.test(spec)) return loadPack(spec, opts);
  throw new Error(`无法识别的数据集：${spec}`);
}

module.exports = { synthetic, loadImageFolder, loadPack, loadDataset, split, toTensors };
