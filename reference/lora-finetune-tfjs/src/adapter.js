// 适配器（LoRA 参数）序列化、静态门控与合并导出。
// 适配器是自描述产物：lora.json 记录超参与基座指纹，adapter.bin 保存 A/B 浮点矩阵。
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');
const {
  readJSON, writeJSON, writeFloats, readFloats, ensureDir,
  loadLayersModelFromDir, saveLayersModelToDir,
} = require('./common');
const { wrapChain, wrapHead } = require('./wrap');

const FORMAT = 'lora-tfjs.v1';

function fingerprint(model) {
  const json = JSON.stringify(model.toJSON());
  return 'sha256:' + crypto.createHash('sha256').update(json).digest('hex').slice(0, 16);
}

// ---------------------------------------------------------------- 采集
function collect(handle) {
  const arrays = [];
  let offset = 0;
  const push = (tensor) => {
    const data = tensor.dataSync();
    const entry = { offset, length: data.length, shape: tensor.shape.slice() };
    arrays.push(data);
    offset += data.byteLength;
    return entry;
  };

  const layers = handle.entries.map((entry) => {
    const row = {
      name: entry.name,
      kind: entry.kind,
      inDim: entry.inDim,
      outDim: entry.outDim,
      experts: entry.experts || 1,
      variant: entry.layer.variant || 'lora',
    };
    if (entry.experts > 1) {
      row.expertA = entry.layer.expertA.map((w) => push(w.read()));
      row.expertB = entry.layer.expertB.map((w) => push(w.read()));
      row.routerW = push(entry.layer.routerW.read());
      row.routerB = push(entry.layer.routerB.read());
    } else {
      row.a = push(entry.layer.loraA.read());
      row.b = push(entry.layer.loraB.read());
      if (row.variant === 'dora') {
        row.magnitudeDelta = push(entry.layer.magDelta.read());
      } else if (row.variant === 'vera') {
        row.veraD = push(entry.layer.veraD.read());
        row.veraB = push(entry.layer.veraB.read());
      }
    }
    return row;
  });

  const extra = [];
  if (handle.mode === 'head' && handle.headOut) {
    const weights = handle.headOut.getWeights();
    extra.push({
      name: handle.headOut.name,
      weights: weights.map((w, i) => Object.assign({ role: i === 0 ? 'kernel' : 'bias' }, push(w))),
    });
  }
  return { layers, extra, arrays, bytes: offset };
}

function saveAdapter(dir, handle, meta = {}) {
  ensureDir(dir);
  const collected = collect(handle);
  const manifest = {
    format: FORMAT,
    created: new Date().toISOString(),
    mode: handle.mode,
    task: meta.task || 'classify',
    inputShape: handle.inputShape,
    classes: meta.classes || [],
    rank: handle.entries[0] ? handle.entries[0].layer.rank : 0,
    alpha: handle.entries[0] ? handle.entries[0].layer.alpha : 0,
    scale: handle.entries[0] ? handle.entries[0].layer.scale : 0,
    variant: meta.variant || (handle.entries[0] && handle.entries[0].layer.variant) || 'lora',
    init: meta.init || 'uniform',
    loraDropout: meta.loraDropout || 0,
    rsLora: !!meta.rsLora,
    experts: meta.experts || 1,
    topK: meta.topK || 0,
    targets: meta.targets || [],
    base: meta.base || {},
    layers: collected.layers,
    extra: collected.extra,
    gates: meta.gates || null,
    metrics: meta.metrics || {},
  };
  writeJSON(path.join(dir, 'lora.json'), manifest);
  writeFloats(path.join(dir, 'adapter.bin'), collected.arrays);
  return manifest;
}

function loadAdapter(dir) {
  const manifest = readJSON(path.join(dir, 'lora.json'));
  if (manifest.format !== FORMAT) {
    throw new Error(`适配器格式不支持：${manifest.format}`);
  }
  const bin = readFloats(path.join(dir, 'adapter.bin'));
  return { manifest, bin, dir };
}

// ---------------------------------------------------------------- 重建 + 载入
function setWeightsByShapes(layer, tensors) {
  layer.setWeights(tensors.map((t) => tf.tensor(t.data, t.shape, 'float32')));
}

function applyAdapter(handle, manifest, bin) {
  for (const row of manifest.layers) {
    const entry = handle.entries.find((e) => e.name === row.name);
    if (!entry) continue;
    if (row.experts > 1) {
      const weights = [];
      for (let i = 0; i < row.experts; i++) {
        weights.push({ data: bin.read(row.expertA[i].offset, row.expertA[i].length), shape: row.expertA[i].shape });
        weights.push({ data: bin.read(row.expertB[i].offset, row.expertB[i].length), shape: row.expertB[i].shape });
      }
      weights.push({ data: bin.read(row.routerW.offset, row.routerW.length), shape: row.routerW.shape });
      weights.push({ data: bin.read(row.routerB.offset, row.routerB.length), shape: row.routerB.shape });
      setWeightsByShapes(entry.layer, weights);
    } else {
      const weights = [
        { data: bin.read(row.a.offset, row.a.length), shape: row.a.shape },
        { data: bin.read(row.b.offset, row.b.length), shape: row.b.shape },
      ];
      if (row.variant === 'dora' && row.magnitudeDelta) {
        weights.push({
          data: bin.read(row.magnitudeDelta.offset, row.magnitudeDelta.length),
          shape: row.magnitudeDelta.shape,
        });
      } else if (row.variant === 'vera') {
        weights.push({ data: bin.read(row.veraD.offset, row.veraD.length), shape: row.veraD.shape });
        weights.push({ data: bin.read(row.veraB.offset, row.veraB.length), shape: row.veraB.shape });
      }
      setWeightsByShapes(entry.layer, weights);
    }
  }
  for (const extra of manifest.extra || []) {
    const layer = handle.model.getLayer(extra.name);
    if (!layer) continue;
    setWeightsByShapes(layer, extra.weights.map((w) => ({
      data: bin.read(w.offset, w.length), shape: w.shape,
    })));
  }
  return handle;
}

// 按适配器清单重建可训练模型（基座 + 适配器权重）
async function rebuild(baseDir, adapterDir) {
  const { manifest, bin } = loadAdapter(adapterDir);
  const base = await loadLayersModelFromDir(baseDir);
  const opts = {
    rank: manifest.rank,
    alpha: manifest.alpha,
    experts: manifest.experts,
    topK: manifest.topK,
    targets: manifest.targets,
    variant: manifest.variant || 'lora',
    init: manifest.init || 'uniform',
    rsLora: !!manifest.rsLora,
    classes: manifest.classes.length || base.outputs[0].shape[1],
    seed: 1337,
  };
  const handle = manifest.mode === 'head' ? wrapHead(base, opts) : wrapChain(base, opts);
  applyAdapter(handle, manifest, bin);
  return { handle, manifest, bin, base };
}

// ---------------------------------------------------------------- 合并
function deltaOf(row, bin, scale, gate) {
  const read = (t) => tf.tensor(bin.read(t.offset, t.length), t.shape, 'float32');
  if (row.experts > 1) {
    const g = gate || new Array(row.experts).fill(1 / row.experts);
    return tf.tidy(() => {
      const parts = [];
      for (let i = 0; i < row.experts; i++) {
        const a = read(row.expertA[i]);
        const b = read(row.expertB[i]);
        parts.push(tf.mul(tf.matMul(b, a), scale * g[i]));
      }
      return parts.length === 1 ? parts[0] : tf.addN(parts);
    });
  }
  return tf.tidy(() => {
    const a = read(row.a);
    const b = read(row.b);
    if (row.variant === 'vera') {
      // Δ = diag(b)·B·diag(d)·A，VeRA 不使用 dropout / scaling
      const d = tf.reshape(read(row.veraD), [1, row.a.shape[0]]);
      const bv = tf.reshape(read(row.veraB), [row.outDim, 1]);
      return tf.mul(tf.matMul(tf.mul(b, d), a), bv);
    }
    return tf.mul(tf.matMul(b, a), scale);
  });
}

// 卷积核只在中心 tap 叠加 1x1 增量：等价于原卷积 + 1x1 LoCon
function padConvDelta(delta, kernelShape) {
  const kh = kernelShape[0];
  const kw = kernelShape[1];
  const padH = Math.floor((kh - 1) / 2);
  const padW = Math.floor((kw - 1) / 2);
  return tf.pad(delta, [[padH, kh - 1 - padH], [padW, kw - 1 - padW], [0, 0], [0, 0]]);
}

// 把适配器合并进基座权重，返回新模型（就地修改传入的 baseModel）
function mergeIntoBase(baseModel, manifest, bin) {
  const scale = manifest.scale;
  const readTensor = (t) => tf.tensor(bin.read(t.offset, t.length), t.shape, 'float32');
  for (let i = 0; i < manifest.layers.length; i++) {
    const row = manifest.layers[i];
    const layer = baseModel.getLayer(row.name);
    if (!layer) throw new Error(`基座中找不到层 ${row.name}`);
    const weights = layer.getWeights();
    if (!weights.length) continue;
    const gate = manifest.gates && manifest.gates[i] ? manifest.gates[i] : null;
    const delta = deltaOf(row, bin, scale, gate); // [out, in]
    const kernel = weights[0];
    let merged;
    if (row.variant === 'dora') {
      // W' = m ⊙ (W0 + Δᵀ)/‖W0 + Δᵀ‖_col，m = ‖W0‖_col + Δm
      merged = tf.tidy(() => {
        const effective = tf.add(kernel, tf.transpose(delta)); // [in, out]
        const norm = tf.sqrt(tf.add(tf.sum(tf.square(effective), 0), tf.scalar(1e-12)));
        const baseNorm = tf.sqrt(tf.sum(tf.square(kernel), 0)); // [out]
        const magDelta = readTensor(row.magnitudeDelta);
        const magnitude = tf.add(baseNorm, tf.reshape(magDelta, [row.outDim]));
        return tf.mul(tf.div(effective, norm), magnitude);
      });
    } else if (row.kind === 'dense') {
      merged = tf.tidy(() => tf.add(kernel, tf.transpose(delta)));
    } else {
      const delta4 = tf.tidy(() => tf.reshape(delta, [1, 1, row.inDim, row.outDim]));
      const padded = padConvDelta(delta4, kernel.shape);
      merged = tf.tidy(() => tf.add(kernel, padded));
      delta4.dispose();
      padded.dispose();
    }
    delta.dispose();
    layer.setWeights([merged].concat(weights.slice(1)));
    merged.dispose();
  }
  return baseModel;
}

// head 模式折叠：低秩瓶颈 + 分类头 → 单个 Dense（在全新基座副本上重建）
async function foldHead(handle, outDir, baseDir) {
  const entry = handle.entries[0];
  const a = entry.layer.loraA.read(); // [r, in]
  const b = entry.layer.loraB.read(); // [out=r, r]
  const [kernel, bias] = handle.headOut.getWeights();
  const scale = entry.layer.scale;

  const folded = tf.tidy(() => {
    const ab = tf.matMul(a, b, true, true); // [in, r]
    // out = x·(s·Aᵀ·Bᵀ)·W2ᵀ  ⇒ kernel = s·Aᵀ·Bᵀ·W2，W2 为 [r, classes]
    return tf.matMul(tf.mul(ab, scale), kernel);
  });

  const base = await loadLayersModelFromDir(baseDir);
  base.layers.forEach((layer) => { layer.trainable = false; });
  const input = tf.input({ shape: handle.inputShape, name: 'head_fold_input' });
  let features = base.apply(input);
  if (features.shape.length === 4) {
    features = tf.layers.globalAveragePooling2d({ name: 'head_pool' }).apply(features);
  } else if (features.shape.length === 3) {
    features = tf.layers.globalAveragePooling1d({ name: 'head_pool' }).apply(features);
  }
  const dense = tf.layers.dense({
    units: folded.shape[1], activation: 'softmax', name: 'classifier',
  });
  const output = dense.apply(features);
  const plain = tf.model({ inputs: input, outputs: output, name: 'lora_head_merged' });
  plain.getLayer('classifier').setWeights([folded, bias]);
  folded.dispose();
  await saveLayersModelToDir(plain, outDir);
  return plain;
}

// ---------------------------------------------------------------- 静态门控
// 用训练集前若干批的前向结果估计平均门控，供合并时冻结使用。
async function computeStaticGates(handle, xs, batchSize = 8) {
  const rows = handle.entries.map((e) => (e.experts > 1 ? new Array(e.experts).fill(0) : null));
  const total = xs.shape[0];
  let seen = 0;
  for (let start = 0; start < total; start += batchSize) {
    const n = Math.min(batchSize, total - start);
    const batch = xs.slice([start, 0, 0, 0], [n].concat(xs.shape.slice(1)));
    handle.model.apply(batch, { training: false }).dispose();
    batch.dispose();
    handle.entries.forEach((entry, i) => {
      if (entry.experts <= 1 || !entry.layer.lastGates) return;
      const gates = entry.layer.lastGates.dataSync();
      for (let b = 0; b < n; b++) {
        for (let k = 0; k < entry.experts; k++) rows[i][k] += gates[b * entry.experts + k];
      }
    });
    seen += n;
  }
  const count = Math.max(1, seen);
  return rows.map((row) => {
    if (!row) return null;
    const sum = row.reduce((a, b) => a + b, 0) || 1;
    return row.map((v) => v / sum);
  });
}

// 合并 + 落盘：chain 直接合并权重；head 折叠为单层 Dense
async function exportPlain(handle, manifest, bin, outDir, baseDir) {
  ensureDir(outDir);
  if (handle.mode === 'head') {
    return foldHead(handle, outDir, baseDir);
  }
  const plain = mergeIntoBase(handle.baseModel, manifest, bin);
  await saveLayersModelToDir(plain, outDir);
  return plain;
}

module.exports = {
  FORMAT,
  fingerprint,
  collect,
  saveAdapter,
  loadAdapter,
  applyAdapter,
  rebuild,
  mergeIntoBase,
  exportPlain,
  computeStaticGates,
};
