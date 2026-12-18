// 图像 IO 与预处理（UMD）
// Node 侧自带 PNG 编解码（zlib），浏览器侧走 canvas；预处理对齐 torchvision：
//   Resize(resize, bilinear, antialias=True) -> CenterCrop(imagesize) -> ToTensor -> Normalize(ImageNet)
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
const PC = global.PatchCore || (global.PatchCore = {});
const isNode = typeof window === 'undefined' && typeof require !== 'undefined';
const zlib = isNode ? require('zlib') : null;

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

// ------------------------------------------------------------------ PNG
function decodePNG(buffer) {
  const b = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  for (let i = 0; i < 8; i++) if (b[i] !== sig[i]) throw new Error('不是 PNG 文件');
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  const idat = [];
  while (pos < b.length) {
    const len = ((b[pos] << 24) | (b[pos + 1] << 16) | (b[pos + 2] << 8) | b[pos + 3]) >>> 0;
    const type = String.fromCharCode(b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]);
    const data = b.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = ((data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3]) >>> 0;
      height = ((data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7]) >>> 0;
      bitDepth = data[8];
      colorType = data[9];
      interlace = data[12];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  if (bitDepth !== 8) throw new Error(`仅支持 8bit PNG，当前 ${bitDepth}`);
  if (interlace !== 0) throw new Error('不支持隔行扫描 PNG');
  const channels = { 0: 1, 2: 3, 4: 2, 6: 4 }[colorType];
  if (!channels) throw new Error(`不支持的 PNG colorType=${colorType}`);
  const raw = zlib.inflateSync(Buffer.from(Buffer.concat(idat.map((d) => Buffer.from(d)))));
  const stride = width * channels;
  const out = new Uint8Array(height * stride);
  let p = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[p++];
    const row = out.subarray(y * stride, (y + 1) * stride);
    const prev = y > 0 ? out.subarray((y - 1) * stride, y * stride) : null;
    for (let x = 0; x < stride; x++) {
      const v = raw[p++];
      const a = x >= channels ? row[x - channels] : 0;
      const up = prev ? prev[x] : 0;
      const c = prev && x >= channels ? prev[x - channels] : 0;
      let val;
      switch (filter) {
        case 0: val = v; break;
        case 1: val = v + a; break;
        case 2: val = v + up; break;
        case 3: val = v + ((a + up) >> 1); break;
        case 4: {
          const pp = a + up - c;
          const pa = Math.abs(pp - a);
          const pb = Math.abs(pp - up);
          const pc = Math.abs(pp - c);
          const pr = pa <= pb && pa <= pc ? a : pb <= pc ? up : c;
          val = v + pr;
          break;
        }
        default: throw new Error(`未知 PNG 过滤器 ${filter}`);
      }
      row[x] = val & 0xff;
    }
  }
  // 统一转 RGB
  const data = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    if (channels === 1 || channels === 2) {
      const g = out[i * channels];
      data[i * 3] = g; data[i * 3 + 1] = g; data[i * 3 + 2] = g;
    } else {
      data[i * 3] = out[i * channels];
      data[i * 3 + 1] = out[i * channels + 1];
      data[i * 3 + 2] = out[i * channels + 2];
    }
  }
  return { width, height, data };
}

let _crcTable = null;
function crc32(buf) {
  if (!_crcTable) {
    _crcTable = new Int32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      _crcTable[n] = c;
    }
  }
  let c = -1;
  for (let i = 0; i < buf.length; i++) c = _crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function chunk(type, data) {
  const len = data.length;
  const out = Buffer.alloc(12 + len);
  out.writeUInt32BE(len, 0);
  out.write(type, 4, 'ascii');
  Buffer.from(data).copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + len)), 8 + len);
  return out;
}

function encodePNG(width, height, rgb) {
  const stride = width * 3;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0;
    Buffer.from(rgb.buffer, rgb.byteOffset + y * stride, stride).copy(raw, y * (stride + 1) + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

// ------------------------------------------------------------- 1D 重采样
// 对齐 torchvision Resize(antialias=True)：下采样用三角核按 in/out 展宽
function resampleWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const antialias = outSize < inSize;
  const result = [];
  for (let i = 0; i < outSize; i++) {
    const center = (i + 0.5) * scale - 0.5;
    if (!antialias) {
      let i0 = Math.floor(Math.max(center, 0));
      if (i0 > inSize - 1) i0 = inSize - 1;
      const i1 = Math.min(i0 + 1, inSize - 1);
      const frac = Math.max(center, 0) - i0;
      const idx = [];
      const w = [];
      idx.push(i0); w.push(1 - frac);
      if (i1 !== i0) { idx.push(i1); w.push(frac); }
      result.push({ idx: Int32Array.from(idx), w: Float32Array.from(w) });
    } else {
      const support = scale;
      const j0 = Math.floor(center - support);
      const j1 = Math.ceil(center + support);
      const idx = [];
      const w = [];
      let sum = 0;
      for (let j = j0; j <= j1; j++) {
        const ww = Math.max(0, 1 - Math.abs(j - center) / scale);
        if (ww <= 0) continue;
        const jc = Math.min(Math.max(j, 0), inSize - 1);
        idx.push(jc);
        w.push(ww);
        sum += ww;
      }
      for (let k = 0; k < w.length; k++) w[k] /= sum;
      result.push({ idx: Int32Array.from(idx), w: Float32Array.from(w) });
    }
  }
  return result;
}

function resizeImage(img, outW, outH) {
  if (img.width === outW && img.height === outH) return img;
  const wx = resampleWeights(img.width, outW);
  const wy = resampleWeights(img.height, outH);
  const tmp = new Float32Array(outW * img.height * 3);
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < outW; x++) {
      const { idx, w } = wx[x];
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < idx.length; k++) s += img.data[(y * img.width + idx[k]) * 3 + c] * w[k];
        tmp[(y * outW + x) * 3 + c] = s;
      }
    }
  }
  const out = new Uint8Array(outW * outH * 3);
  for (let y = 0; y < outH; y++) {
    const { idx, w } = wy[y];
    for (let x = 0; x < outW; x++) {
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let k = 0; k < idx.length; k++) s += tmp[(idx[k] * outW + x) * 3 + c] * w[k];
        out[(y * outW + x) * 3 + c] = Math.max(0, Math.min(255, Math.round(s)));
      }
    }
  }
  return { width: outW, height: outH, data: out };
}

function centerCrop(img, size) {
  const top = Math.round((img.height - size) / 2);
  const left = Math.round((img.width - size) / 2);
  if (top === 0 && left === 0 && img.width === size && img.height === size) return img;
  const out = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const sy = Math.min(Math.max(y + top, 0), img.height - 1);
      const sx = Math.min(Math.max(x + left, 0), img.width - 1);
      const si = (sy * img.width + sx) * 3;
      const di = (y * size + x) * 3;
      out[di] = img.data[si];
      out[di + 1] = img.data[si + 1];
      out[di + 2] = img.data[si + 2];
    }
  }
  return { width: size, height: size, data: out };
}

function preprocess(img, resize, imagesize) {
  let x = img;
  if (resize) x = resizeImage(x, resize, resize);
  x = centerCrop(x, imagesize);
  return x;
}

// -> tf.Tensor [1,H,W,3]，ImageNet 归一化
function toTensor(img) {
  const { width, height, data } = img;
  const out = new Float32Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    for (let c = 0; c < 3; c++) {
      out[i * 3 + c] = (data[i * 3 + c] / 255 - IMAGENET_MEAN[c]) / IMAGENET_STD[c];
    }
  }
  return TF.tensor4d(out, [1, height, width, 3]);
}

// 灰度掩码（MVTec ground_truth 为单通道 PNG），返回 Float32Array [H,W]，值域 [0,1]
function maskToFloat(img, resize, imagesize) {
  const x = preprocess(img, resize, imagesize);
  const out = new Float32Array(x.width * x.height);
  for (let i = 0; i < out.length; i++) out[i] = x.data[i * 3] / 255;
  return out;
}

// ------------------------------------------------------------- 可视化
function jet(v) {
  const t = Math.max(0, Math.min(1, v));
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 1)));
  return [r, g, b];
}

// img: 原始 RGB；mask: Float32Array [H,W]；返回 RGB Uint8Array（半透明叠加）
function overlayHeatmap(img, mask, opts = {}) {
  const alpha = opts.alpha === undefined ? 0.55 : opts.alpha;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] < min) min = mask[i];
    if (mask[i] > max) max = mask[i];
  }
  const span = max - min || 1;
  const out = new Uint8Array(img.width * img.height * 3);
  for (let i = 0; i < img.width * img.height; i++) {
    const v = (mask[i] - min) / span;
    const [r, g, b] = jet(v);
    out[i * 3] = Math.round(img.data[i * 3] * (1 - alpha) + r * 255 * alpha);
    out[i * 3 + 1] = Math.round(img.data[i * 3 + 1] * (1 - alpha) + g * 255 * alpha);
    out[i * 3 + 2] = Math.round(img.data[i * 3 + 2] * (1 - alpha) + b * 255 * alpha);
  }
  return out;
}

// ------------------------------------------------------------- Node 便捷
const image = {
  IMAGENET_MEAN,
  IMAGENET_STD,
  decodePNG,
  encodePNG,
  resizeImage,
  centerCrop,
  preprocess,
  toTensor,
  maskToFloat,
  overlayHeatmap,
  jet,
  isNode,
};

if (isNode) {
  const fs = require('fs');
  image.read = (file) => decodePNG(fs.readFileSync(file));
  image.savePNG = (file, width, height, rgb) => fs.writeFileSync(file, encodePNG(width, height, rgb));
}

PC.image = image;
})(typeof window !== 'undefined' ? window : globalThis);
