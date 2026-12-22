#!/usr/bin/env node
// 合并一致性：chain 合并后与适配器模型逐元素等价；head 折叠后等价
'use strict';
const os = require('os');
const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const { useBackend, saveLayersModelToDir, loadLayersModelFromDir } = require('../src/common');
const { buildTinyCNN, buildBranchNet } = require('../src/models');
const { wrapChain, wrapHead } = require('../src/wrap');
const data = require('../src/data');
const adapter = require('../src/adapter');
const { finetune } = require('../src/trainer');

function assert(ok, message) {
  if (!ok) throw new Error('断言失败: ' + message);
  console.log('  ✓ ' + message);
}

function predict(model, xs) {
  return tf.tidy(() => model.apply(xs, { training: false }).dataSync());
}

function maxDiff(a, b) {
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}

async function main() {
  await useBackend('cpu');
  const size = 32;
  const classes = 3;
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lora-parity-'));
  const dataset = data.synthetic({ classes, perClass: 10, size, seed: 21 });
  const parts = data.split(dataset, 0.25, 23);
  const train = data.toTensors(parts.train);
  const val = parts.val ? data.toTensors(parts.val) : null;
  const sample = train.xs.slice([0, 0, 0, 0], [6].concat(train.xs.shape.slice(1)));

  // ---------------------------------------------------------------- chain
  console.log('[1] chain 合并一致性（LoRA rank 4）');
  const base = buildTinyCNN({ inputSize: size, classes });
  const baseDir = path.join(tmp, 'base');
  await saveLayersModelToDir(base, baseDir);
  const handle = wrapChain(base, { rank: 4, alpha: 8, targets: ['dense'], seed: 2 });
  await finetune({
    handle, train, val, steps: 25, epochs: 1, batchSize: 8,
    lr: 0.005, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0, classes, seed: 21,
  });
  const before = predict(handle.model, sample);
  const adapterDir = path.join(tmp, 'adapter');
  const manifest = adapter.saveAdapter(adapterDir, handle, {
    task: 'classify', classes: dataset.names, experts: 1, topK: 0, targets: ['dense'],
    base: { dir: 'base', fingerprint: adapter.fingerprint(base) },
  });
  const bin = adapter.loadAdapter(adapterDir).bin;
  const freshBase = await loadLayersModelFromDir(baseDir);
  const plain = adapter.mergeIntoBase(freshBase, manifest, bin);
  const after = predict(plain, sample);
  const diff = maxDiff(before, after);
  assert(diff < 1e-3, `合并前后最大误差 ${diff.toExponential(2)} < 1e-3`);

  const savedDir = path.join(tmp, 'merged');
  await adapter.exportPlain(handle, manifest, bin, savedDir, baseDir);
  const saved = await loadLayersModelFromDir(savedDir);
  const reloadedDiff = maxDiff(before, predict(saved, sample));
  assert(reloadedDiff < 1e-3, `导出模型重新加载误差 ${reloadedDiff.toExponential(2)} < 1e-3`);

  // ---------------------------------------------------------------- head
  console.log('[2] head 模式折叠一致性（分支基座）');
  const branchBase = buildBranchNet({ inputSize: size, classes });
  const branchDir = path.join(tmp, 'branch-base');
  await saveLayersModelToDir(branchBase, branchDir);
  const headHandle = wrapHead(branchBase, { rank: 6, alpha: 12, classes, seed: 9 });
  await finetune({
    handle: headHandle, train, val, steps: 25, epochs: 1, batchSize: 8,
    lr: 0.005, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0, classes, seed: 21,
  });
  const headBefore = predict(headHandle.model, sample);
  const headAdapterDir = path.join(tmp, 'head-adapter');
  const headManifest = adapter.saveAdapter(headAdapterDir, headHandle, {
    task: 'classify', classes: dataset.names, experts: 1, topK: 0, targets: [],
    base: { dir: 'branch-base', fingerprint: adapter.fingerprint(branchBase) },
  });
  const headBin = adapter.loadAdapter(headAdapterDir).bin;
  const headOutDir = path.join(tmp, 'head-merged');
  await adapter.exportPlain(headHandle, headManifest, headBin, headOutDir, branchDir);
  const headSaved = await loadLayersModelFromDir(headOutDir);
  const headDiff = maxDiff(headBefore, predict(headSaved, sample));
  assert(headDiff < 1e-3, `head 折叠误差 ${headDiff.toExponential(2)} < 1e-3`);

  // mLoRA 静态门控合并（近似）
  console.log('[3] mLoRA 静态门控合并');
  const mBase = buildTinyCNN({ inputSize: size, classes });
  const mHandle = wrapChain(mBase, {
    rank: 2, alpha: 4, experts: 4, topK: 2, targets: ['dense'], seed: 4,
  });
  await finetune({
    handle: mHandle, train, val, steps: 15, epochs: 1, batchSize: 8,
    lr: 0.005, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0.01, classes, seed: 21,
  });
  const gates = await adapter.computeStaticGates(mHandle, train.xs, 8);
  assert(gates.some((g) => g && Math.abs(g.reduce((a, b) => a + b, 0) - 1) < 1e-6), '静态门控归一化');
  const mBefore = predict(mHandle.model, sample);
  const mAdapterDir = path.join(tmp, 'mlora-adapter');
  const mManifest = adapter.saveAdapter(mAdapterDir, mHandle, {
    task: 'classify', classes: dataset.names, experts: 4, topK: 2, targets: ['dense'],
    base: { dir: 'base' }, gates,
  });
  const mBin = adapter.loadAdapter(mAdapterDir).bin;
  const mFresh = await loadLayersModelFromDir(baseDir);
  const mMerged = adapter.mergeIntoBase(mFresh, mManifest, mBin);
  const mAfter = predict(mMerged, sample);
  const mDiff = maxDiff(mBefore, mAfter);
  assert(mDiff < 0.35, `mLoRA 静态门控近似误差 ${mDiff.toFixed(4)}（允许近似）`);

  // ---------------------------------------------------------------- DoRA
  console.log('[4] DoRA 合并一致性（幅值分解）');
  const dBase = buildTinyCNN({ inputSize: size, classes });
  const dBaseDir = path.join(tmp, 'dora-base');
  await saveLayersModelToDir(dBase, dBaseDir);
  const dHandle = wrapChain(dBase, {
    rank: 4, alpha: 8, variant: 'dora', targets: ['dense'], seed: 6,
  });
  const dInitDiff = maxDiff(predict(dBase, sample), predict(dHandle.model, sample));
  assert(dInitDiff < 1e-4, `DoRA 初始等价（W′=W0，误差 ${dInitDiff.toExponential(2)}）`);
  await finetune({
    handle: dHandle, train, val, steps: 20, epochs: 1, batchSize: 8,
    lr: 0.005, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0, classes, seed: 21,
  });
  const dBefore = predict(dHandle.model, sample);
  const dAdapterDir = path.join(tmp, 'dora-adapter');
  const dManifest = adapter.saveAdapter(dAdapterDir, dHandle, {
    task: 'classify', classes: dataset.names, experts: 1, topK: 0,
    targets: ['dense'], variant: 'dora', base: { dir: 'dora-base' },
  });
  assert(dManifest.variant === 'dora', '适配器记录 variant=dora');
  const dBin = adapter.loadAdapter(dAdapterDir).bin;
  const dFresh = await loadLayersModelFromDir(dBaseDir);
  const dMerged = adapter.mergeIntoBase(dFresh, dManifest, dBin);
  const dDiff = maxDiff(dBefore, predict(dMerged, sample));
  assert(dDiff < 1e-3, `DoRA 合并误差 ${dDiff.toExponential(2)} < 1e-3`);

  // ---------------------------------------------------------------- VeRA
  console.log('[5] VeRA 合并一致性（冻结随机基 + 缩放向量）');
  const vBase = buildTinyCNN({ inputSize: size, classes });
  const vBaseDir = path.join(tmp, 'vera-base');
  await saveLayersModelToDir(vBase, vBaseDir);
  const vHandle = wrapChain(vBase, {
    rank: 4, alpha: 8, variant: 'vera', dInitial: 0.1, targets: ['dense'], seed: 8,
  });
  const vInitDiff = maxDiff(predict(vBase, sample), predict(vHandle.model, sample));
  assert(vInitDiff < 1e-6, `VeRA 初始等价（b=0，误差 ${vInitDiff.toExponential(2)}）`);
  await finetune({
    handle: vHandle, train, val, steps: 20, epochs: 1, batchSize: 8,
    lr: 0.005, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0, classes, seed: 21,
  });
  const vBefore = predict(vHandle.model, sample);
  const vAdapterDir = path.join(tmp, 'vera-adapter');
  const vManifest = adapter.saveAdapter(vAdapterDir, vHandle, {
    task: 'classify', classes: dataset.names, experts: 1, topK: 0,
    targets: ['dense'], variant: 'vera', base: { dir: 'vera-base' },
  });
  const vBin = adapter.loadAdapter(vAdapterDir).bin;
  const vFresh = await loadLayersModelFromDir(vBaseDir);
  const vMerged = adapter.mergeIntoBase(vFresh, vManifest, vBin);
  const vDiff = maxDiff(vBefore, predict(vMerged, sample));
  assert(vDiff < 1e-3, `VeRA 合并误差 ${vDiff.toExponential(2)} < 1e-3`);

  sample.dispose();
  train.xs.dispose(); train.ys.dispose();
  if (val) { val.xs.dispose(); val.ys.dispose(); }
  console.log('\n合并一致性测试通过');
}

main().then(() => process.exit(0)).catch((error) => {
  console.error('\n' + (error.stack || error.message));
  process.exit(1);
});
