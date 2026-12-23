// 权重包加载与随机初始化（UMD）
// 权重格式与 scripts/convert_weights.py 约定一致：
//   manifest.json: {format, spec, file, tensors:[{name, shape, offset, length}]}
//   weights.bin  : 所有张量按 offset 顺序紧密排列的 float32 小端数据（BatchNorm 已折叠）
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('weights.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const PC = global.PatchCore || (global.PatchCore = {});
const weights = PC.weights || (PC.weights = {});

function buildTensors(manifest, arrayBuffer) {
  const tensors = {};
  let maxEnd = 0;
  for (const t of manifest.tensors) {
    const count = t.shape.reduce((a, b) => a * b, 1);
    const end = t.offset + count * 4;
    if (end > arrayBuffer.byteLength) {
      throw new Error(`权重 ${t.name} 越界: 需要 ${end} 字节，实际 ${arrayBuffer.byteLength}`);
    }
    if (end > maxEnd) maxEnd = end;
    const data = new Float32Array(arrayBuffer, t.offset, count);
    tensors[t.name] = TF.tensor(data, t.shape, 'float32');
  }
  return { tensors, bytes: maxEnd };
}

function describe(spec) {
  const stages = spec.stages.map((s) => `w${s.width}/o${s.out}`).join(',');
  return `stem=${spec.stemWidth} stages=[${stages}] blocks=[${spec.blocks}] strides=[${spec.strides}]`;
}

// Node：从模型目录同步加载
function loadSync(dir, fsModule) {
  const fs = fsModule || require('fs');
  const path = require('path');
  const manifestPath = path.join(dir, 'manifest.json');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const bin = fs.readFileSync(path.join(dir, manifest.file));
  const ab = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
  const { tensors } = buildTensors(manifest, ab);
  return { spec: manifest.spec, tensors, manifest, dir };
}

// 浏览器：fetch 模型目录下的 manifest.json + weights.bin
async function loadFromUrl(baseUrl) {
  const url = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
  const manifest = await (await fetch(url + 'manifest.json')).json();
  const buf = await (await fetch(url + manifest.file)).arrayBuffer();
  const { tensors } = buildTensors(manifest, buf);
  return { spec: manifest.spec, tensors, manifest };
}

// ---- 无权重时的随机初始化（冒烟测试 / 结构自检；与 torch 随机权重不通用） ----
function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function initRandom(spec, seed = 0) {
  const rand = mulberry32(seed >>> 0);
  const tensors = {};
  const make = (name, shape, fanIn) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const bound = 1 / Math.sqrt(fanIn);
    const data = new Float32Array(n);
    for (let i = 0; i < n; i++) data[i] = (rand() * 2 - 1) * bound;
    tensors[name] = TF.tensor(data, shape, 'float32');
  };
  const conv = (name, kh, kw, cin, cout) => {
    make(name + '.w', [kh, kw, cin, cout], kh * kw * cin);
    make(name + '.b', [cout], kh * kw * cin);
  };
  conv('conv1', 7, 7, 3, spec.stemWidth);
  let inCh = spec.stemWidth;
  for (let l = 0; l < spec.stages.length; l++) {
    const st = spec.stages[l];
    for (let i = 0; i < spec.blocks[l]; i++) {
      const pre = `layer${l + 1}.${i}.`;
      const stride = i === 0 ? spec.strides[l] : 1;
      conv(pre + 'conv1', 1, 1, inCh, st.width);
      conv(pre + 'conv2', 3, 3, st.width, st.width);
      conv(pre + 'conv3', 1, 1, st.width, st.out);
      if (i === 0 && (stride !== 1 || inCh !== st.out)) {
        conv(pre + 'downsample', 1, 1, inCh, st.out);
      }
      inCh = st.out;
    }
  }
  return { spec, tensors, manifest: { format: 'patchcore-tfjs.random', spec, tensors: [] } };
}

weights.buildTensors = buildTensors;
weights.loadSync = loadSync;
weights.loadFromUrl = loadFromUrl;
weights.initRandom = initRandom;
weights.mulberry32 = mulberry32;
weights.describe = describe;

// 把当前权重写回磁盘（用于随机初始化的小主干随模型一起保存）
weights.saveSync = function saveSync(store, dir, fsModule) {
  const fs = fsModule || require('fs');
  const path = require('path');
  const names = Object.keys(store.tensors).sort();
  const tensors = [];
  let offset = 0;
  const buffers = [];
  for (const name of names) {
    const t = store.tensors[name];
    const data = t.dataSync();
    buffers.push(Buffer.from(data.buffer, data.byteOffset, data.byteLength));
    tensors.push({ name, shape: t.shape.slice(), offset, length: data.length });
    offset += data.byteLength;
  }
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'weights.bin'), Buffer.concat(buffers));
  const manifest = {
    name: (store.manifest && store.manifest.name) || 'custom',
    format: 'patchcore-tfjs.v1',
    spec: store.spec,
    file: 'weights.bin',
    dtype: 'float32',
    tensors,
  };
  fs.writeFileSync(path.join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  return manifest;
};
})(typeof window !== 'undefined' ? window : globalThis);
