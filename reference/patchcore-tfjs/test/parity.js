#!/usr/bin/env node
// 数值对齐：TF.js 实现 vs 原工程（PyTorch）逐阶段比对
// 前置（需要 Python + torch/torchvision）:
//   python scripts/convert_weights.py --backbone tiny --seed 0
//   python scripts/export_reference.py --model models/tiny --seed 0
// 运行:
//   node test/parity.js --model models/tiny
const fs = require('fs');
const path = require('path');
const { tf, PC, parseArgs } = require('../src/common');

function readBin(file) {
  const b = fs.readFileSync(file);
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}

function stats(a, b) {
  if (a.length !== b.length) throw new Error(`长度不一致 ${a.length} vs ${b.length}`);
  let max = 0;
  let sum = 0;
  let scale = 0;
  let bad = 0;
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) { bad++; continue; }
    const d = Math.abs(a[i] - b[i]);
    if (d > max) max = d;
    sum += d;
    scale = Math.max(scale, Math.abs(a[i]), Math.abs(b[i]));
  }
  return { max, mean: sum / a.length, scale, bad };
}

function nchwToNHWC(arr, B, C, H, W) {
  const out = new Float32Array(B * H * W * C);
  for (let b = 0; b < B; b++) {
    for (let c = 0; c < C; c++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          out[((b * H + y) * W + x) * C + c] = arr[((b * C + c) * H + y) * W + x];
        }
      }
    }
  }
  return out;
}

async function main() {
  const { flags } = parseArgs(process.argv.slice(2));
  await tf.ready();
  const modelDir = String(flags.model || 'models/tiny');
  const refDir = String(flags.reference || path.join(modelDir, 'reference'));
  const meta = JSON.parse(fs.readFileSync(path.join(refDir, 'meta.json'), 'utf8'));

  const store = PC.weights.loadSync(modelDir);
  const params = {
    layers: meta.layers,
    patchsize: 3,
    pretrainEmbedDim: meta.pretrainEmbedDim,
    targetEmbedDim: meta.targetEmbedDim,
    anomalyScoreNumNN: 1,
    smoothing: 4,
  };
  const pc = new PC.PatchCore(store, params);
  const failures = [];
  const report = (name, s, tol) => {
    const pass = s.max <= tol && s.bad === 0;
    console.log(`${pass ? 'PASS' : 'FAIL'}  ${name.padEnd(28)} max=${s.max.toExponential(2)} mean=${s.mean.toExponential(2)} bad=${s.bad} (tol ${tol})`);
    if (!pass) failures.push(name);
  };

  // 1) 预处理：PNG + Resize + CenterCrop + Normalize
  const firstTest = meta.test[0].path;
  const img = PC.image.preprocess(PC.image.read(firstTest), meta.resize, meta.imagesize);
  const ours = PC.image.toTensor(img);
  const oursNCHW = tf.tidy(() => ours.transpose([0, 3, 1, 2]).reshape([-1]).dataSync());
  ours.dispose();
  report('preprocess (torchvision)', stats(oursNCHW, readBin(path.join(refDir, 'preprocessed.bin'))), 2e-3);

  // 2) 主干 layer2 / layer3
  const [B, C, H, W] = [1, 3, meta.imagesize, meta.imagesize];
  const inputBuf = readBin(path.join(refDir, 'input_test.bin'));
  const single = tf.tensor4d(nchwToNHWC(inputBuf.subarray(0, C * H * W), 1, C, H, W), [1, H, W, C]);
  const outs = PC.backbone.forward(store, single, ['layer2', 'layer3']);
  for (const name of ['layer2', 'layer3']) {
    const ref = readBin(path.join(refDir, name + '.bin'));
    const shape = meta.layerShapes[name]; // [1,C,h,w]
    const got = tf.tidy(() => outs[name].transpose([0, 3, 1, 2]).reshape([-1]).dataSync());
    report(`backbone ${name}`, stats(got, ref), 2e-4);
    outs[name].dispose();
  }

  // 可选：逐阶段定位（配合 python scripts/dump_stages.py）
  if (flags.stages) {
    const stages = JSON.parse(fs.readFileSync(path.join(refDir, 'stages.json'), 'utf8'));
    const cmp = (name, tensor) => {
      const ref = readBin(path.join(refDir, `stage_${name}.bin`));
      const got = tf.tidy(() => tensor.transpose([0, 3, 1, 2]).reshape([-1]).dataSync());
      const s = stats(got, ref);
      console.log(`  ${name.padEnd(10)} shape=${stages[name]} max=${s.max.toExponential(2)} mean=${s.mean.toExponential(2)}`);
    };
    tf.tidy(() => {
      let h = PC.ops.relu(PC.ops.conv2d(single, store.tensors['conv1.w'], store.tensors['conv1.b'], 2, 3));
      cmp('stem', h);
      h = PC.ops.maxPool3x3s2(h);
      cmp('maxpool', h);
    });
  }
  single.dispose();

  // 3) patch 特征 + patch 分数 + 图像分数
  const trainFeats = [];
  for (const f of meta.train) {
    const im = PC.image.preprocess(PC.image.read(f), meta.resize, meta.imagesize);
    const t = PC.image.toTensor(im);
    const { features } = pc.embed(t);
    t.dispose();
    trainFeats.push(features);
  }
  const bank = tf.tidy(() => tf.concat(trainFeats, 0));
  trainFeats.forEach((t) => t.dispose());
  pc.setBank(bank);
  console.log(`bank: ${bank.shape[0]}x${bank.shape[1]} (参考 ${meta.bankSize}x${meta.featureDim})`);

  const testTensors = meta.test.map((p) => {
    const im = PC.image.preprocess(PC.image.read(p.path), meta.resize, meta.imagesize);
    return PC.image.toTensor(im);
  });
  const batch = tf.tidy(() => tf.concat(testTensors, 0));
  const emb = pc.embed(batch);
  const gotFeats = emb.features.dataSync();
  const refFeats = readBin(path.join(refDir, 'features_test.bin'));
  report('patch features', stats(gotFeats, refFeats), 2e-4);

  const { distances } = PC.ops.nearestNeighbours(emb.features, pc.bank, 1);
  const patchScores = new Float32Array(distances.length);
  for (let i = 0; i < distances.length; i++) patchScores[i] = distances[i];
  const refScores = readBin(path.join(refDir, 'patch_scores_test.bin'));
  report('patch scores (sqL2)', stats(patchScores, refScores), 2e-4);

  const perImage = meta.grid[0] * meta.grid[1];
  const imageScores = [];
  for (let i = 0; i < meta.test.length; i++) {
    let m = -Infinity;
    for (let k = i * perImage; k < (i + 1) * perImage; k++) m = Math.max(m, patchScores[k]);
    imageScores.push(m);
  }
  const imgStats = stats(Float32Array.from(imageScores), Float32Array.from(meta.imageScores));
  report('image scores', imgStats, 1e-3);
  console.log('  tfjs :', imageScores.map((v) => v.toFixed(5)).join(' '));
  console.log('  torch:', meta.imageScores.map((v) => v.toFixed(5)).join(' '));

  // 4) 异常图（双线性放大 + 高斯 sigma=4）
  const batchSize = meta.test.length;
  const maskT = tf.tidy(() => {
    const map = tf.tensor4d(patchScores, [batchSize, meta.grid[0], meta.grid[1], 1]);
    const up = PC.ops.bilinearResize(map, meta.imagesize, meta.imagesize);
    return PC.ops.gaussianFilter2d(up.reshape([batchSize, meta.imagesize, meta.imagesize]), 4);
  });
  const gotMask = maskT.dataSync();
  maskT.dispose();
  const refMask = readBin(path.join(refDir, 'masks_test.bin'));
  report('anomaly mask', stats(gotMask, refMask), 2e-3);

  emb.features.dispose();
  batch.dispose();
  testTensors.forEach((t) => t.dispose());

  console.log(failures.length ? `\n数值对齐失败: ${failures.join(', ')}` : '\n全部阶段数值对齐通过');
  if (failures.length) process.exit(1);
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
