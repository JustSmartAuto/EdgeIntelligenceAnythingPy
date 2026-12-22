// 公共工具（Node）：TF.js 后端、参数解析、JSON/二进制 IO、PNG 解码、随机数。
// 浏览器侧同一套 src/*.js 以 UMD 方式复用，只需保证 window.tf 已加载。
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const tf = require('@tensorflow/tfjs');

// ---------------------------------------------------------------- 后端
async function useBackend(name) {
  const backend = name || 'cpu';
  if (backend !== 'cpu') {
    try {
      require('@tensorflow/tfjs-backend-webgpu');
    } catch (e) {
      /* 未安装 webgpu 包时回退 */
    }
  }
  try {
    await tf.setBackend(backend);
  } catch (e) {
    await tf.setBackend('cpu');
  }
  await tf.ready();
  return tf.getBackend();
}

// ---------------------------------------------------------------- CLI
function parseArgs(argv) {
  const flags = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (!token.startsWith('--')) {
      flags._.push(token);
      continue;
    }
    const key = token.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) {
      flags[key] = true;
      continue;
    }
    flags[key] = next;
    i++;
  }
  return flags;
}

function num(value, fallback) {
  if (value === undefined || value === null || value === '') return fallback;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function list(value, fallback) {
  if (value === undefined || value === null || value === '') return fallback;
  if (Array.isArray(value)) return value;
  return String(value).split(',').map((item) => item.trim()).filter(Boolean);
}

// ---------------------------------------------------------------- IO
function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function readJSON(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function writeJSON(file, value) {
  ensureDir(path.dirname(file));
  fs.writeFileSync(file, JSON.stringify(value, null, 2));
}

// arrays: Float32Array[]，按顺序紧密写入
function writeFloats(file, arrays) {
  ensureDir(path.dirname(file));
  const buffers = arrays.map((a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength));
  fs.writeFileSync(file, Buffer.concat(buffers));
  return buffers.reduce((sum, b) => sum + b.length, 0);
}

// 返回 { buffer, read(offset, length) }
function readFloats(file) {
  const buffer = fs.readFileSync(file);
  const view = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength >> 2);
  return {
    bytes: buffer.byteLength,
    read(offset, length) {
      return view.subarray(offset >> 2, (offset >> 2) + length);
    },
  };
}

// ---------------------------------------------------------------- LayersModel IO
// 纯 JS 读写 TF.js 模型，避免依赖 tfjs-node（Windows 上编译困难）。
async function loadLayersModelFromDir(dirOrFile) {
  const jsonPath = fs.statSync(dirOrFile).isDirectory()
    ? path.join(dirOrFile, 'model.json')
    : dirOrFile;
  const baseDir = path.dirname(jsonPath);
  const json = readJSON(jsonPath);
  const weightSpecs = [];
  const chunks = [];
  for (const group of json.weightsManifest || []) {
    for (const w of group.weights || []) weightSpecs.push(w);
    for (const p of group.paths || []) chunks.push(fs.readFileSync(path.join(baseDir, p)));
  }
  const merged = Buffer.concat(chunks);
  const weightData = merged.buffer.slice(merged.byteOffset, merged.byteOffset + merged.byteLength);
  return tf.loadLayersModel({
    load: async () => ({
      modelTopology: json.modelTopology,
      weightSpecs,
      weightData,
      format: json.format,
      generatedBy: json.generatedBy,
      convertedBy: json.convertedBy,
    }),
  });
}

async function saveLayersModelToDir(model, dir) {
  ensureDir(dir);
  return model.save({
    save: async (artifacts) => {
      writeJSON(path.join(dir, 'model.json'), {
        format: artifacts.format,
        generatedBy: artifacts.generatedBy,
        convertedBy: artifacts.convertedBy,
        modelTopology: artifacts.modelTopology,
        weightsManifest: [{ paths: ['weights.bin'], weights: artifacts.weightSpecs }],
        trainingConfig: artifacts.trainingConfig,
        userDefinedMetadata: artifacts.userDefinedMetadata,
      });
      fs.writeFileSync(path.join(dir, 'weights.bin'), Buffer.from(artifacts.weightData));
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
        },
      };
    },
  });
}

// ---------------------------------------------------------------- 随机数
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleIndices(n, seed) {
  const rand = mulberry32(seed);
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const t = idx[i];
    idx[i] = idx[j];
    idx[j] = t;
  }
  return idx;
}

// ---------------------------------------------------------------- PNG
// 仅支持 8bit 非隔行 PNG（训练图常见格式），返回 {width,height,data:RGB}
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
  const raw = zlib.inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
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
  const data = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    if (channels <= 2) {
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

// 双线性缩放到正方形（训练图统一尺寸）
function resizeRGB(img, size) {
  if (img.width === size && img.height === size) return img;
  const out = new Uint8Array(size * size * 3);
  const sxRatio = img.width / size;
  const syRatio = img.height / size;
  for (let y = 0; y < size; y++) {
    const sy = Math.min(Math.max((y + 0.5) * syRatio - 0.5, 0), img.height - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, img.height - 1);
    const wy = sy - y0;
    for (let x = 0; x < size; x++) {
      const sx = Math.min(Math.max((x + 0.5) * sxRatio - 0.5, 0), img.width - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, img.width - 1);
      const wx = sx - x0;
      for (let c = 0; c < 3; c++) {
        const p00 = img.data[(y0 * img.width + x0) * 3 + c];
        const p01 = img.data[(y0 * img.width + x1) * 3 + c];
        const p10 = img.data[(y1 * img.width + x0) * 3 + c];
        const p11 = img.data[(y1 * img.width + x1) * 3 + c];
        const top = p00 * (1 - wx) + p01 * wx;
        const bottom = p10 * (1 - wx) + p11 * wx;
        out[(y * size + x) * 3 + c] = Math.round(top * (1 - wy) + bottom * wy);
      }
    }
  }
  return { width: size, height: size, data: out };
}

module.exports = {
  tf,
  useBackend,
  parseArgs,
  num,
  list,
  ensureDir,
  readJSON,
  writeJSON,
  writeFloats,
  readFloats,
  loadLayersModelFromDir,
  saveLayersModelToDir,
  mulberry32,
  shuffleIndices,
  decodePNG,
  resizeRGB,
};
