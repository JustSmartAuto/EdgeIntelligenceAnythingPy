// 浏览器端 JEPA-MNIST 训练（WebGPU 优先，自动回退 WebGL/CPU）
// 由 train-webgpu.js 通过 Puppeteer 驱动；数据通过 /api/data 由 Node 提供（MNIST IDX 或合成数字）。
//
// 两阶段流程：
//   阶段一 自监督预训练（无标签）：
//     每步随机一个 2x2 target patch block，context 图像对应像素置 0；
//     Ŝ_y = Predictor(ContextEncoder(遮蔽图))，S_y = TargetEncoder(原图)（EMA，stop-grad）；
//     损失 = MSE(Ŝ_y[target], S_y[target]) + sigregCoef × SIGReg(mean-pool 表征)；
//     Adam + 全局梯度裁剪 + decoupled WD + 余弦 LR（含 warmup），每步 EMA 更新 target encoder。
//   阶段二 线性探测：冻结 encoder，mean-pool + Linear(10)，label smoothing 交叉熵。
/* global tf */

const P = { cfg: null, data: null };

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

// ---------- 批次构造 ----------
// images: Uint8Array [N,28,28]，输出 Float32Array [B,28,28,1]（0..1，无几何增强——JEPA 的增强即掩码）
function makeBatch(images, idxs, size) {
  const n = size * size;
  const out = new Float32Array(idxs.length * n);
  for (let bi = 0; bi < idxs.length; bi++) {
    const base = idxs[bi] * n;
    for (let p = 0; p < n; p++) out[bi * n + p] = images[base + p] / 255;
  }
  return out;
}

function makeLabels(labels, idxs) {
  const out = new Int32Array(idxs.length);
  for (let i = 0; i < idxs.length; i++) out[i] = labels[idxs[i]];
  return out;
}

// 随机选取 targetBlock x targetBlock 的 patch 块，返回 patch 索引（每步一个，batch 内共享）
function sampleTargetBlock(rng, grid, block) {
  const span = grid - block + 1;
  const r0 = Math.floor(rng() * span);
  const c0 = Math.floor(rng() * span);
  const idxs = [];
  for (let r = r0; r < r0 + block; r++) {
    for (let c = c0; c < c0 + block; c++) idxs.push(r * grid + c);
  }
  return idxs;
}

// 把 target patch 对应像素置 0（0..1 空间，归一化在模型内部进行）
function maskBatch(xs, batch, size, patchSize, patchIdxs) {
  const out = new Float32Array(xs);
  const grid = size / patchSize;
  const n = size * size;
  for (const p of patchIdxs) {
    const r0 = Math.floor(p / grid) * patchSize;
    const c0 = (p % grid) * patchSize;
    for (let bi = 0; bi < batch; bi++) {
      for (let r = r0; r < r0 + patchSize; r++) {
        for (let c = c0; c < c0 + patchSize; c++) out[bi * n + r * size + c] = 0;
      }
    }
  }
  return out;
}

// ---------- 交叉熵 + label smoothing（线性探测用） ----------
function smoothingCrossEntropy(logits, labels, numClasses, smooth) {
  const onehot = tf.oneHot(labels, numClasses).cast('float32');
  const target = onehot.mul(1 - smooth).add(tf.sub(1, onehot).mul(smooth / (numClasses - 1)));
  const logp = tf.logSoftmax(logits);
  return logp.mul(target).sum(1).neg().mean();
}

// ---------- 分类评估 ----------
async function evaluateClassifier(model, images, labels, idxs, cfg) {
  const size = cfg.imgSize;
  const bs = 256;
  let correct = 0, lossSum = 0;
  for (let i = 0; i < idxs.length; i += bs) {
    const bIdx = idxs.slice(i, i + bs);
    const xs = makeBatch(images, bIdx, size);
    const xt = tf.tensor4d(xs, [bIdx.length, size, size, 1]);
    const yt = tf.tensor1d(makeLabels(labels, bIdx), 'int32');
    const logits = model.predict(xt);
    const loss = smoothingCrossEntropy(logits, yt, cfg.numClasses, cfg.labelSmoothing);
    lossSum += loss.dataSync()[0] * bIdx.length;
    loss.dispose();
    const pred = logits.argMax(1);
    correct += pred.equal(yt).sum().dataSync()[0];
    pred.dispose(); logits.dispose(); xt.dispose(); yt.dispose();
  }
  return { loss: lossSum / idxs.length, acc: correct / idxs.length };
}

// ---------- JEPA 验证：固定 mask 的预测损失 + 表征 std（坍缩监控） ----------
function evaluateJepa(online, target, predictor, images, idxs, cfg) {
  const size = cfg.model.imgSize;
  const bs = 256;
  const grid = size / cfg.model.patchSize;
  let lossSum = 0, seen = 0, stdSum = 0, stdN = 0;
  for (let i = 0; i < idxs.length; i += bs) {
    const bIdx = idxs.slice(i, i + bs);
    const B = bIdx.length;
    const rng = mulberry32(cfg.seed + i); // 固定 seed：各 epoch 验证 mask 一致，损失可比较
    const patchIdxs = sampleTargetBlock(rng, grid, cfg.mask.targetBlock);
    const xs = makeBatch(images, bIdx, size);
    const masked = maskBatch(xs, B, size, cfg.model.patchSize, patchIdxs);
    tf.tidy(() => {
      const xt = tf.tensor4d(xs, [B, size, size, 1]);
      const mt = tf.tensor4d(masked, [B, size, size, 1]);
      const gatherIdx = tf.tensor1d(patchIdxs, 'int32');
      const tgt = tf.gather(target.predict(xt), gatherIdx, 1);
      const ctx = online.predict(mt);
      const pred = tf.gather(predictor.predict(ctx), gatherIdx, 1);
      const loss = pred.sub(tgt).square().mean();
      lossSum += loss.dataSync()[0] * B;
      seen += B;
      const emb = ctx.mean(1); // [B,D]
      const m = tf.moments(emb, 0);
      stdSum += m.variance.sqrt().mean().dataSync()[0];
      stdN++;
    });
  }
  return { predLoss: lossSum / seen, embStd: stdSum / stdN };
}

// ---------- 模型导出 ----------
function bytesToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let str = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    str += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(str);
}

async function exportArtifacts(model) {
  let latest = null;
  const saveHandler = tf.io.withSaveHandler(async (artifacts) => {
    latest = artifacts;
    return { modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: 'JSON' } };
  });
  await model.save(saveHandler, { includeOptimizer: false });
  if (!latest) throw new Error('模型导出失败');
  return {
    format: latest.format,
    generatedBy: latest.generatedBy,
    modelTopology: latest.modelTopology,
    weightSpecs: latest.weightSpecs,
    weightsBase64: bytesToBase64(latest.weightData),
  };
}

// 全局梯度范数裁剪（对齐 PyTorch clip_grad_norm_）
// 返回 { applied, scaled }：applied 交给 optimizer；scaled 非空时为调用方需额外释放的缩放副本。
function clipGrads(grads, clip) {
  if (!(clip > 0)) return { applied: grads, scaled: null };
  const names = Object.keys(grads);
  // 所有梯度平方和合并为单个标量后再读回：WebGPU 下 dataSync 是同步 GPU->CPU 回读，
  // 逐张量读取（100+ 次/步）会成为训练瓶颈，合并后每步仅 1 次同步。
  const sqTensor = tf.tidy(() => tf.stack(names.map((n) => tf.sum(tf.square(grads[n])))).sum());
  const globalNorm = Math.sqrt(sqTensor.dataSync()[0]);
  sqTensor.dispose();
  if (!(globalNorm > clip)) return { applied: grads, scaled: null };
  const scale = clip / (globalNorm + 1e-6);
  const scaled = {};
  for (const name in grads) scaled[name] = grads[name].mul(scale);
  return { applied: scaled, scaled };
}

// decoupled weight decay：w -= lr * wd * w
function applyWeightDecay(models, lr, wd) {
  if (!(wd > 0)) return;
  for (const model of models) {
    for (const w of model.trainableWeights) {
      const v = w.read();
      const shrunk = v.sub(v.mul(lr * wd));
      w.write(shrunk);
      shrunk.dispose();
    }
  }
}

// ---------- 主训练入口 ----------
window.runTraining = async function runTraining(cfg) {
  // 后端：WebGPU 优先，失败回退 WebGL -> CPU（与主工作台训练模块约定一致）
  let backend = 'cpu';
  for (const b of ['webgpu', 'webgl', 'cpu']) {
    try {
      const ok = await tf.setBackend(b);
      if (ok) { await tf.ready(); backend = tf.getBackend(); if (backend === b) break; }
    } catch (e) { console.warn(`[browser] 后端 ${b} 初始化失败，尝试下一个`, e.message || e); }
  }
  console.log(`[browser] TFJS ${tf.version_core} backend=${backend}`);

  P.cfg = cfg;
  const m = cfg.model;
  const J = window.__jepa;

  // 拉取数据
  const resp = await fetch('/api/data');
  if (!resp.ok) throw new Error(`数据请求失败: ${resp.status}`);
  const meta = await resp.json();
  function b64ToU8(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8;
  }
  P.data = {
    trainImages: b64ToU8(meta.trainImages),
    trainLabels: b64ToU8(meta.trainLabels),
    testImages: b64ToU8(meta.testImages),
    testLabels: b64ToU8(meta.testLabels),
    trainIdx: meta.trainIdx,
    valIdx: meta.valIdx,
  };
  const numTrain = P.data.trainIdx.length;
  console.log(`[browser] 数据源=${meta.source} 训练集 ${numTrain} 验证集 ${P.data.valIdx.length} 测试集 ${P.data.testLabels.length}`);

  // ---------- 构建 JEPA 三件套 ----------
  const online = J.buildEncoder({ ...m, mean: cfg.mean, std: cfg.std }, 'encoder');
  const target = J.buildEncoder({ ...m, mean: cfg.mean, std: cfg.std }, 'target_encoder');
  J.copyWeights(target, online);
  target.trainable = false; // EMA 目标网络，不参与梯度
  const predictor = J.buildPredictor(m);
  const encParams = online.countParams();
  console.log(`[browser] encoder 参数量: ${encParams.toLocaleString()}，predictor 参数量: ${predictor.countParams().toLocaleString()}`);

  const pre = cfg.pretrain;
  const optimizer = tf.train.adam(pre.learningRate);
  // 显式 varList：只对 online encoder + predictor 求导（target 变量全局可训练标志不变，必须排除）
  const pretrainVars = [...online.trainableWeights, ...predictor.trainableWeights].map((w) => w.val);
  const sigregProj = pre.sigregCoef > 0 ? J.makeSigregProjection(m.embedDim, pre.sigregProj, 7) : null;

  const stepsPerEpoch = Math.ceil(numTrain / pre.batchSize);
  const totalSteps = pre.epochs * stepsPerEpoch;
  const warmupSteps = pre.warmupEpochs * stepsPerEpoch;
  function lrAt(s) {
    if (warmupSteps > 0 && s < warmupSteps) return pre.learningRate * (s + 1) / warmupSteps;
    const t = (s - warmupSteps) / Math.max(1, totalSteps - warmupSteps);
    return pre.learningRate * (1 + Math.cos(Math.PI * Math.min(1, Math.max(0, t)))) / 2;
  }

  const grid = m.imgSize / m.patchSize;
  const pretrainHistory = [];
  let step = 0;

  for (let epoch = 1; epoch <= pre.epochs; epoch++) {
    const rng = mulberry32(pre.seed + epoch);
    const order = P.data.trainIdx.slice();
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    let lossSum = 0, seen = 0, batches = 0;
    const t0 = performance.now();

    for (let bi = 0; bi < order.length; bi += pre.batchSize) {
      const idxs = order.slice(bi, bi + pre.batchSize);
      const B = idxs.length;
      const xs = makeBatch(P.data.trainImages, idxs, m.imgSize);
      const patchIdxs = sampleTargetBlock(rng, grid, cfg.mask.targetBlock);
      const masked = maskBatch(xs, B, m.imgSize, m.patchSize, patchIdxs);
      const xt = tf.tensor4d(xs, [B, m.imgSize, m.imgSize, 1]);
      const mt = tf.tensor4d(masked, [B, m.imgSize, m.imgSize, 1]);

      // EMA target 前向（常量，不回传梯度）
      const tgt = tf.tidy(() => {
        const gatherIdx = tf.tensor1d(patchIdxs, 'int32');
        return tf.gather(target.apply(xt), gatherIdx, 1); // [B,K,D]
      });

      const lr = lrAt(step);
      optimizer.learningRate = lr;

      const lossAndGrads = tf.variableGrads(() => {
        const ctx = online.apply(mt, { training: true });
        const gatherIdx = tf.tensor1d(patchIdxs, 'int32');
        const pred = tf.gather(predictor.apply(ctx, { training: true }), gatherIdx, 1);
        let loss = pred.sub(tgt).square().mean();
        if (sigregProj) {
          const z = ctx.mean(1);
          loss = loss.add(J.sigregLoss(z, sigregProj).mul(pre.sigregCoef));
        }
        return loss;
      }, pretrainVars);

      const clipRes = clipGrads(lossAndGrads.grads, pre.gradClip);
      optimizer.applyGradients(clipRes.applied);
      if (clipRes.scaled) for (const name in clipRes.scaled) clipRes.scaled[name].dispose();
      for (const name in lossAndGrads.grads) lossAndGrads.grads[name].dispose();
      applyWeightDecay([online, predictor], lr, pre.weightDecay);
      J.emaUpdate(target, online, pre.emaMomentum);

      const lv = lossAndGrads.value.dataSync()[0];
      if (!Number.isFinite(lv)) throw new Error(`预训练损失出现非有限值（epoch ${epoch} step ${step}），停止训练`);
      lossSum += lv * B;
      seen += B;
      lossAndGrads.value.dispose();
      xt.dispose(); mt.dispose(); tgt.dispose();
      step++; batches++;
      if (batches % 50 === 0) {
        console.log(`[browser]   pretrain epoch ${epoch} batch ${batches}/${stepsPerEpoch} loss=${(lossSum / seen).toFixed(4)} lr=${lr.toExponential(2)}`);
      }
      // 让出事件循环，避免 WebGPU 提交堆积
      if (batches % 20 === 0) await new Promise((r) => setTimeout(r, 0));
    }

    const val = evaluateJepa(online, target, predictor, P.data.trainImages, P.data.valIdx, cfg);
    console.log(`[browser] Pretrain Epoch ${epoch}/${pre.epochs} trainLoss=${(lossSum / seen).toFixed(4)} valPredLoss=${val.predLoss.toFixed(4)} embStd=${val.embStd.toFixed(4)} time=${((performance.now() - t0) / 1000).toFixed(1)}s`);
    if (val.embStd < 1e-4) console.warn('[browser]   警告：表征标准差接近 0，可能发生表征坍缩，可尝试开启 --sigreg');
    pretrainHistory.push({ epoch, trainLoss: lossSum / seen, valPredLoss: val.predLoss, embStd: val.embStd });
  }

  // 导出 JEPA encoder（表征模型）
  const encoderArtifacts = await exportArtifacts(online);
  const finalVal = evaluateJepa(online, target, predictor, P.data.trainImages, P.data.valIdx, cfg);

  // ---------- 阶段二：线性探测 ----------
  console.log('[browser] 进入线性探测：冻结 encoder，训练 mean-pool + Linear(10)');
  const classifier = J.buildClassifier(online, cfg.numClasses);
  const probe = cfg.probe;
  const probeOpt = tf.train.adam(probe.learningRate);
  const probeVars = classifier.trainableWeights.map((w) => w.val); // encoder 已冻结，仅分类头
  console.log(`[browser] 探测分类头参数: ${m.embedDim * cfg.numClasses + cfg.numClasses}（encoder 已冻结，trainable 变量 ${probeVars.length} 个）`);

  let bestAcc = 0, bestEpoch = 0;
  const probeHistory = [];

  for (let epoch = 1; epoch <= probe.epochs; epoch++) {
    const rng = mulberry32(cfg.seed + 1000 + epoch);
    const order = P.data.trainIdx.slice();
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    let lossSum = 0, seen = 0;
    const t0 = performance.now();
    for (let bi = 0; bi < order.length; bi += probe.batchSize) {
      const idxs = order.slice(bi, bi + probe.batchSize);
      const xs = makeBatch(P.data.trainImages, idxs, m.imgSize);
      const xt = tf.tensor4d(xs, [idxs.length, m.imgSize, m.imgSize, 1]);
      const yt = tf.tensor1d(makeLabels(P.data.trainLabels, idxs), 'int32');
      const lossAndGrads = tf.variableGrads(() => {
        const logits = classifier.apply(xt, { training: true });
        return smoothingCrossEntropy(logits, yt, cfg.numClasses, probe.labelSmoothing);
      }, probeVars);
      const clipRes = clipGrads(lossAndGrads.grads, probe.gradClip);
      probeOpt.applyGradients(clipRes.applied);
      if (clipRes.scaled) for (const name in clipRes.scaled) clipRes.scaled[name].dispose();
      for (const name in lossAndGrads.grads) lossAndGrads.grads[name].dispose();
      lossSum += lossAndGrads.value.dataSync()[0] * idxs.length;
      seen += idxs.length;
      lossAndGrads.value.dispose();
      xt.dispose(); yt.dispose();
    }
    const val = await evaluateClassifier(classifier, P.data.trainImages, P.data.trainLabels, P.data.valIdx, { ...cfg, labelSmoothing: probe.labelSmoothing });
    console.log(`[browser] Probe Epoch ${epoch}/${probe.epochs} trainLoss=${(lossSum / seen).toFixed(4)} valLoss=${val.loss.toFixed(4)} valAcc=${(val.acc * 100).toFixed(2)}% time=${((performance.now() - t0) / 1000).toFixed(1)}s`);
    probeHistory.push({ epoch, trainLoss: lossSum / seen, valLoss: val.loss, valAcc: val.acc });
    if (val.acc > bestAcc) { bestAcc = val.acc; bestEpoch = epoch; }
    await new Promise((r) => setTimeout(r, 0));
  }

  // 最终测试（全量、无掩码）
  const testIdx = Array.from({ length: P.data.testLabels.length }, (_, i) => i);
  const test = await evaluateClassifier(classifier, P.data.testImages, P.data.testLabels, testIdx, { ...cfg, labelSmoothing: probe.labelSmoothing });
  console.log(`[browser] Test Loss: ${test.loss.toFixed(4)}  Test Acc: ${(test.acc * 100).toFixed(2)}%`);
  console.log(`[browser] Best Val Acc: ${(bestAcc * 100).toFixed(2)}% @ Epoch ${bestEpoch}`);

  const classifierArtifacts = await exportArtifacts(classifier);

  if (sigregProj) sigregProj.dispose();
  return {
    backend,
    params: encParams,
    predictorParams: predictor.countParams(),
    finalPredLoss: finalVal.predLoss,
    finalEmbStd: finalVal.embStd,
    bestEpoch,
    bestValAcc: bestAcc,
    testAcc: test.acc,
    pretrainHistory,
    probeHistory,
    encoder: encoderArtifacts,
    classifier: classifierArtifacts,
  };
};
