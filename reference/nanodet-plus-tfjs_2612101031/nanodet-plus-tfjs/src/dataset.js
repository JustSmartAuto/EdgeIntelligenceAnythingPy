// 检测数据集：读取 YOLO 格式（images/{train,test} + labels/{train,test}）
// 输出 416x416 张量与像素坐标系 GT bboxes，供 NanoDet-Plus 训练使用。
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

// 读取某个 split 目录（images/train 或 images/test），返回样本列表
function listSplit(splitDir, labelDir) {
  if (!fs.existsSync(splitDir)) throw new Error(`图片目录不存在: ${splitDir}`);
  if (!fs.existsSync(labelDir)) throw new Error(`标注目录不存在: ${labelDir}`);
  const split = path.basename(path.dirname(splitDir));
  const samples = [];
  for (const name of fs.readdirSync(splitDir).sort()) {
    if (!/\.(jpe?g|png)$/i.test(name)) continue;
    const stem = path.basename(name, path.extname(name));
    const labelPath = path.join(labelDir, `${stem}.txt`);
    const boxes = [];
    if (fs.existsSync(labelPath)) {
      for (const line of fs.readFileSync(labelPath, 'utf-8').split('\n')) {
        const parts = line.trim().split(/\s+/);
        if (parts.length < 5) continue;
        const cls = Number(parts[0]);
        const cx = Number(parts[1]);
        const cy = Number(parts[2]);
        const w = Number(parts[3]);
        const h = Number(parts[4]);
        if (!Number.isFinite(cls) || !Number.isFinite(cx) || !Number.isFinite(w)) continue;
        boxes.push({ label: cls, cx, cy, w, h });
      }
    }
    samples.push({ filePath: path.join(splitDir, name), stem, boxes, split });
  }
  if (samples.length === 0) throw new Error(`未找到图片: ${splitDir}`);
  return samples;
}

function listSamples(config) {
  return {
    train: listSplit(config.trainDir, path.join(config.datasetDir, 'labels', 'train')),
    test: listSplit(config.testDir, path.join(config.datasetDir, 'labels', 'test')),
  };
}

function decodeImage(filePath) {
  if (!fs.existsSync(filePath)) throw new Error(`图片不存在: ${filePath}`);
  return jpeg.decode(fs.readFileSync(filePath), { useTArray: true, formatAsRGBA: true });
}

// 双线性缩放到 inputSize；可选翻转/亮度/对比度增强。
// 返回 { data: Float32Array[size*size*3] (0..255), flipH, flipV }
function preprocessImage(decoded, size, augment, rng) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size * size * 3);
  const flipH = !!(augment && augment.horizontalFlip && rng() < 0.5);
  const flipV = !!(augment && augment.verticalFlip && rng() < 0.5);
  let brightness = 1;
  let contrast = 1;
  if (augment) {
    if (augment.brightness > 0) brightness = 1 + (rng() * 2 - 1) * augment.brightness;
    if (augment.contrast && augment.contrast[1] > augment.contrast[0]) {
      contrast = augment.contrast[0] + rng() * (augment.contrast[1] - augment.contrast[0]);
    }
  }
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
        let value = top * (1 - wy) + bottom * wy;
        value = (value - 128) * contrast + 128;
        value *= brightness;
        out[(ty * size + tx) * 3 + c] = Math.max(0, Math.min(255, value));
      }
    }
  }
  return { data: out, flipH, flipV };
}

// 把 YOLO 归一化框转换为当前 inputSize 像素坐标 xyxy，并应用同样的翻转
function boxesToPixel(boxes, srcW, srcH, size, flipH, flipV) {
  return boxes.map((b) => {
    let x1 = (b.cx - b.w / 2) * size;
    let y1 = (b.cy - b.h / 2) * size;
    let x2 = (b.cx + b.w / 2) * size;
    let y2 = (b.cy + b.h / 2) * size;
    if (flipH) {
      const t = x1;
      x1 = size - x2;
      x2 = size - t;
    }
    if (flipV) {
      const t = y1;
      y1 = size - y2;
      y2 = size - t;
    }
    return { label: b.label, x1, y1, x2, y2 };
  });
}

// 批量加载为 4D 张量 + GT 数组
function loadBatch(samples, config, augment, seed) {
  const rng = mulberry32(seed == null ? config.seed : seed);
  const n = samples.length;
  const xs = new Float32Array(n * config.inputSize * config.inputSize * 3);
  const gt = [];
  const meta = [];
  samples.forEach((sample, i) => {
    const decoded = decodeImage(sample.filePath);
    const prep = preprocessImage(decoded, config.inputSize, augment, rng);
    xs.set(prep.data, i * config.inputSize * config.inputSize * 3);
    gt.push(boxesToPixel(sample.boxes, decoded.width, decoded.height, config.inputSize, prep.flipH, prep.flipV));
    meta.push({ stem: sample.stem, srcW: decoded.width, srcH: decoded.height, filePath: sample.filePath });
  });
  return {
    xs: tf.tensor4d(xs, [n, config.inputSize, config.inputSize, 3]),
    gt, meta,
  };
}

module.exports = {
  mulberry32,
  listSplit,
  listSamples,
  decodeImage,
  preprocessImage,
  boxesToPixel,
  loadBatch,
};
