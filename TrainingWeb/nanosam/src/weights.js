// 权重包加载（UMD）：manifest.json + weights.bin -> 具名张量表
// 格式见 scripts/convert_weights.py（BatchNorm 已折叠、attention 偏置已展开）。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('weights.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const NS = global.NanoSAM || (global.NanoSAM = {});
const isNode = typeof window === 'undefined';

function toArrayBuffer(maybeBuffer) {
  if (maybeBuffer instanceof ArrayBuffer) return maybeBuffer;
  // Node Buffer / TypedArray
  return maybeBuffer.buffer.slice(maybeBuffer.byteOffset, maybeBuffer.byteOffset + maybeBuffer.byteLength);
}

// 把二进制块解码成张量表；缓存三种常用布局（HWIO / depthwise / 线性转置）
class WeightStore {
  constructor(manifest, buffer) {
    this.manifest = manifest;
    this.meta = manifest.meta || {};
    this.tensors = new Map();
    this.cache = new Map();
    const u8 = new Uint8Array(toArrayBuffer(buffer));
    for (const spec of manifest.tensors) {
      const raw = u8.subarray(spec.offset, spec.offset + spec.bytes);
      const f32 = new Float32Array(spec.bytes / 4);
      new Uint8Array(f32.buffer).set(raw);
      this.tensors.set(spec.name, TF.tensor(f32, spec.shape, 'float32'));
    }
    this.paramCount = manifest.tensors.reduce(
      (acc, s) => acc + s.shape.reduce((a, b) => a * b, 1), 0);
  }

  get(name) {
    const t = this.tensors.get(name);
    if (!t) throw new Error(`权重缺失: ${name}`);
    return t;
  }

  has(name) {
    return this.tensors.has(name);
  }

  cached(key, build) {
    // 注意：预转置张量必须 tf.keep，否则首次在某个 tf.tidy 内构建时会被该 tidy 回收，
    // 之后的调用就会拿到已释放的张量（WebGPU 下报 "reading 'backend' of undefined"）。
    if (!this.cache.has(key)) this.cache.set(key, TF.keep(build()));
    return this.cache.get(key);
  }

  // PyTorch Conv2d: [out, in, kh, kw] -> TF.js: [kh, kw, in, out]
  conv(name) {
    return this.cached(`conv:${name}`, () => TF.tidy(() => this.get(name).transpose([2, 3, 1, 0])));
  }

  // PyTorch depthwise: [C, 1, kh, kw] -> TF.js: [kh, kw, C, 1]
  depthwise(name) {
    return this.cached(`dw:${name}`, () => TF.tidy(() => {
      const [C, , kh, kw] = this.get(name).shape;
      return this.get(name).reshape([C, kh, kw]).transpose([1, 2, 0]).expandDims(3);
    }));
  }

  // PyTorch Linear: [out, in] -> TF.js: [in, out]
  linear(name) {
    return this.cached(`lin:${name}`, () => TF.tidy(() => this.get(name).transpose()));
  }
}

async function loadFromDir(dir, manifestName, weightsName) {
  if (!isNode) throw new Error('loadFromDir 只能在 Node 下使用');
  const fs = require('fs');
  const path = require('path');
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, manifestName), 'utf8'));
  const buffer = fs.readFileSync(path.join(dir, weightsName));
  return new WeightStore(manifest, buffer);
}

async function loadFromUrl(baseUrl, manifestName, weightsName) {
  const base = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const manifest = await (await fetch(base + manifestName)).json();
  const buffer = await (await fetch(base + weightsName)).arrayBuffer();
  return new WeightStore(manifest, buffer);
}

NS.WeightStore = WeightStore;
NS.loadWeightsFromDir = loadFromDir;
NS.loadWeightsFromUrl = loadFromUrl;
})(typeof window !== 'undefined' ? window : globalThis);
