// 浏览器端训练脚本（由 train-webgpu.js 通过 Puppeteer 驱动）
// 使用 TF.js WebGPU 后端；模型结构与 src/model.js 保持一致。
/* global tf */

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

function preprocess(raw, size, augment, rng) {
  const out = new Float32Array(size * size * 3);
  const flipH = !!(augment && augment.horizontalFlip && rng() < 0.5);
  const flipV = !!(augment && augment.verticalFlip && rng() < 0.5);
  const brightness = augment && augment.brightness > 0
    ? 1 + (rng() * 2 - 1) * augment.brightness
    : 1;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tx = flipH ? size - 1 - x : x;
      const ty = flipV ? size - 1 - y : y;
      const si = (y * size + x) * 3;
      const di = (ty * size + tx) * 3;
      out[di] = Math.max(0, Math.min(1, raw[si] * brightness));
      out[di + 1] = Math.max(0, Math.min(1, raw[si + 1] * brightness));
      out[di + 2] = Math.max(0, Math.min(1, raw[si + 2] * brightness));
    }
  }
  return out;
}

function bytesToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let str = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    str += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(str);
}

function buildModel(cfg) {
  const model = tf.sequential();
  model.add(tf.layers.conv2d({
    inputShape: [cfg.inputSize, cfg.inputSize, cfg.channels],
    filters: 8,
    kernelSize: 3,
    padding: 'same',
    activation: 'relu',
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  model.add(tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  model.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.globalAveragePooling2d({ dataFormat: 'channelsLast' }));
  model.add(tf.layers.dense({ units: 16, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
  model.compile({
    optimizer: tf.train.adam(cfg.learningRate),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

window.runTraining = async function runTraining(cfg) {
  await tf.setBackend('webgpu');
  await tf.ready();
  const backend = tf.getBackend();
  if (backend !== 'webgpu') throw new Error(`WebGPU 后端未激活，当前后端: ${backend}`);
  tf.util.now = () => performance.now();
  console.log(`[browser] TFJS ${tf.version_core} backend=${backend}`);

  const manifest = await (await fetch('/api/samples')).json();
  const { train, val } = manifest;
  console.log(`[browser] 训练集 ${train.length} 张, 验证集 ${val.length} 张`);

  // 预加载并解码所有图片到 64x64 RGB 数组
  const cache = new Map();
  async function loadRaw(item) {
    if (cache.has(item.id)) return cache.get(item.id);
    const bmp = await createImageBitmap(await (await fetch(item.url)).blob());
    const canvas = document.createElement('canvas');
    canvas.width = cfg.inputSize;
    canvas.height = cfg.inputSize;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bmp, 0, 0, cfg.inputSize, cfg.inputSize);
    const rgba = ctx.getImageData(0, 0, cfg.inputSize, cfg.inputSize).data;
    const rgb = new Float32Array(cfg.inputSize * cfg.inputSize * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      rgb[j] = rgba[i] / 255;
      rgb[j + 1] = rgba[i + 1] / 255;
      rgb[j + 2] = rgba[i + 2] / 255;
    }
    bmp.close && bmp.close();
    cache.set(item.id, rgb);
    return rgb;
  }

  const counts = train.reduce((acc, s) => { acc[s.label] += 1; return acc; }, { 0: 0, 1: 0 });
  const classWeight = {
    0: train.length / (2 * Math.max(1, counts[0])),
    1: train.length / (2 * Math.max(1, counts[1])),
  };
  console.log(`[browser] 类别数量 ${JSON.stringify(counts)}`);

  const model = buildModel(cfg);
  let latest = null;
  const saveHandler = tf.io.withSaveHandler(async (artifacts) => {
    latest = artifacts;
    return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
  });

  let bestAcc = -1;
  let bestLoss = Infinity;
  let bestArtifact = null;
  let bestEpoch = 0;

  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    const order = train.map((_, i) => i);
    const rng = mulberry32(cfg.seed + epoch);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    let lossSum = 0;
    let batches = 0;
    for (let i = 0; i < order.length; i += cfg.batchSize) {
      const idxs = order.slice(i, i + cfg.batchSize);
      const n = idxs.length;
      const xs = new Float32Array(n * cfg.inputSize * cfg.inputSize * 3);
      const ys = new Float32Array(n);
      const ws = new Float32Array(n);
      for (let k = 0; k < n; k++) {
        const item = train[idxs[k]];
        const raw = await loadRaw(item);
        xs.set(preprocess(raw, cfg.inputSize, cfg.augment, rng), k * cfg.inputSize * cfg.inputSize * 3);
        ys[k] = item.label;
        ws[k] = classWeight[item.label];
      }
      const xt = tf.tensor4d(xs, [n, cfg.inputSize, cfg.inputSize, 3]);
      const yt = tf.tensor2d(ys, [n, 1]);
      const wt = tf.tensor1d(ws);
      const result = await model.trainOnBatch(xt, yt, wt);
      xt.dispose(); yt.dispose(); wt.dispose();
      lossSum += Number(result[0]);
      batches++;
    }

    const vn = val.length;
    const vx = new Float32Array(vn * cfg.inputSize * cfg.inputSize * 3);
    const vy = new Float32Array(vn);
    for (let k = 0; k < vn; k++) {
      const raw = await loadRaw(val[k]);
      vx.set(preprocess(raw, cfg.inputSize, null, rng), k * cfg.inputSize * cfg.inputSize * 3);
      vy[k] = val[k].label;
    }
    const vxt = tf.tensor4d(vx, [vn, cfg.inputSize, cfg.inputSize, 3]);
    const pred = model.predict(vxt);
    const scores = await pred.data();
    let loss = 0;
    let correct = 0;
    for (let k = 0; k < vn; k++) {
      const p = Math.max(1e-7, Math.min(1 - 1e-7, scores[k]));
      loss += -(vy[k] * Math.log(p) + (1 - vy[k]) * Math.log(1 - p));
      if ((p >= 0.5 ? 1 : 0) === vy[k]) correct++;
    }
    const valLoss = loss / vn;
    const valAcc = correct / vn;
    pred.dispose(); vxt.dispose();

    if (valAcc > bestAcc || (valAcc === bestAcc && valLoss < bestLoss)) {
      bestAcc = valAcc;
      bestLoss = valLoss;
      bestEpoch = epoch;
      await model.save(saveHandler, { includeOptimizer: false });
      bestArtifact = {
        format: latest.format,
        generatedBy: latest.generatedBy,
        modelTopology: latest.modelTopology,
        weightSpecs: latest.weightSpecs,
        weightsBase64: bytesToBase64(latest.weightData),
      };
      console.log(`[browser] 最佳模型 epoch=${epoch} valLoss=${valLoss.toFixed(4)} valAcc=${(valAcc * 100).toFixed(1)}%`);
    }
    console.log(`[browser] Epoch ${epoch}/${cfg.epochs} loss=${(lossSum / batches).toFixed(4)} valLoss=${valLoss.toFixed(4)} valAcc=${(valAcc * 100).toFixed(1)}%`);
  }

  if (!bestArtifact) throw new Error('训练未产生可用模型');
  return {
    backend,
    bestEpoch,
    bestValLoss: bestLoss,
    bestValAccuracy: bestAcc,
    ...bestArtifact,
  };
};
