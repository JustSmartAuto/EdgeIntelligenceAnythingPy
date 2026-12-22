#!/usr/bin/env node
// 冒烟测试：LoRA 初始等价、收敛、适配器读写、mLoRA 门控
'use strict';
const os = require('os');
const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const { useBackend, saveLayersModelToDir } = require('../src/common');
const { buildTinyCNN } = require('../src/models');
const { wrapChain } = require('../src/wrap');
const data = require('../src/data');
const adapter = require('../src/adapter');
const { finetune, evaluate } = require('../src/trainer');

function assert(ok, message) {
  if (!ok) throw new Error('断言失败: ' + message);
  console.log('  ✓ ' + message);
}

function predictTensor(model, xs) {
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
  const dataset = data.synthetic({ classes, perClass: 20, size, seed: 3 });
  const parts = data.split(dataset, 0.3, 5);
  const train = data.toTensors(parts.train);
  const val = parts.val ? data.toTensors(parts.val) : null;

  // ---------------------------------------------------------------- 1. LoRA
  console.log('[1] chain LoRA');
  const base = buildTinyCNN({ inputSize: size, classes });
  const handle = wrapChain(base, { rank: 16, alpha: 32, targets: ['dense'], seed: 7 });
  assert(handle.entries.length >= 2, `目标层数 ${handle.entries.length} ≥ 2`);
  assert(handle.trainableCount > 0, `可训练参数 ${handle.trainableCount}`);

  const sample = train.xs.slice([0, 0, 0, 0], [6].concat(train.xs.shape.slice(1)));
  const baseOut = predictTensor(base, sample);
  const loraOut = predictTensor(handle.model, sample);
  assert(maxDiff(baseOut, loraOut) < 1e-6, '初始时 LoRA 模型与基座输出一致（B=0）');

  const result = await finetune({
    handle, train, val, steps: 120, epochs: 1, batchSize: 8,
    lr: 0.003, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0, classes, seed: 3,
  });
  const firstLoss = result.history[0].loss;
  const lastLoss = result.history[result.history.length - 1].loss;
  assert(lastLoss < firstLoss * 0.7, `loss 下降 ${firstLoss.toFixed(3)} → ${lastLoss.toFixed(3)}`);
  const finalVal = result.val || await evaluate(handle.model, val || train, 8, classes);
  assert(finalVal.acc >= 0.8, `验证准确率 ${finalVal.acc.toFixed(3)} ≥ 0.8`);

  const trainedOut = predictTensor(handle.model, sample);
  assert(maxDiff(trainedOut, baseOut) > 1e-4, '训练后输出相对基座发生变化');

  // 适配器落盘 / 重载
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lora-smoke-'));
  const baseDir = path.join(tmp, 'base');
  const adapterDir = path.join(tmp, 'adapter');
  await saveLayersModelToDir(base, baseDir);
  adapter.saveAdapter(adapterDir, handle, {
    task: 'classify', classes: dataset.names, experts: 1, topK: 0,
    targets: ['dense'], base: { dir: 'base', fingerprint: adapter.fingerprint(base) },
    metrics: { steps: result.steps },
  });
  const { handle: reloaded } = await adapter.rebuild(baseDir, adapterDir);
  const reloadOut = predictTensor(reloaded.model, sample);
  assert(maxDiff(reloadOut, trainedOut) < 1e-4, '适配器保存并重载后输出一致');

  sample.dispose();
  train.xs.dispose(); train.ys.dispose();
  if (val) { val.xs.dispose(); val.ys.dispose(); }

  // ---------------------------------------------------------------- 2. mLoRA
  console.log('[2] mLoRA 多专家');
  const dataset2 = data.synthetic({ classes, perClass: 20, size, seed: 11 });
  const parts2 = data.split(dataset2, 0.25, 13);
  const train2 = data.toTensors(parts2.train);
  const val2 = parts2.val ? data.toTensors(parts2.val) : null;
  const base2 = buildTinyCNN({ inputSize: size, classes });
  const mhandle = wrapChain(base2, {
    rank: 4, alpha: 8, experts: 4, topK: 2, targets: ['dense'], seed: 5,
  });
  const mloraLayer = mhandle.entries.find((e) => e.experts > 1);
  assert(!!mloraLayer, '存在 mLoRA 层');
  const mresult = await finetune({
    handle: mhandle, train: train2, val: val2, steps: 120, epochs: 1, batchSize: 8,
    lr: 0.003, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0.01, classes, seed: 11,
  });
  const mFirst = mresult.history[0].loss;
  const mLast = mresult.history[mresult.history.length - 1].loss;
  assert(mLast < mFirst * 0.8, `mLoRA loss 下降 ${mFirst.toFixed(3)} → ${mLast.toFixed(3)}`);

  const gates = mloraLayer.layer.lastGates;
  const gateData = gates ? gates.dataSync() : null;
  assert(!!gateData, '门控已记录');
  let sums = 0;
  let nonzero = 0;
  const rows = gateData.length / 4;
  for (let i = 0; i < rows; i++) {
    let sum = 0;
    let count = 0;
    for (let k = 0; k < 4; k++) {
      const v = gateData[i * 4 + k];
      sum += v;
      if (v > 0.01) count++;
    }
    sums += Math.abs(sum - 1);
    nonzero += count;
  }
  assert(sums / rows < 1e-3, 'top-2 门控归一化（行和为 1）');
  assert(nonzero / rows <= 2.01, `每样本有效专家 ≤ 2（平均 ${(nonzero / rows).toFixed(2)}）`);

  const mAdapterDir = path.join(tmp, 'adapter-mlora');
  const mManifest = adapter.saveAdapter(mAdapterDir, mhandle, {
    task: 'classify', classes: dataset2.names, experts: 4, topK: 2,
    targets: ['dense'], base: { dir: 'base' }, metrics: { steps: mresult.steps },
  });
  assert(mManifest.layers.some((l) => l.experts === 4), '适配器记录 4 专家');

  // ---------------------------------------------------------------- 3. LoRA+
  console.log('[3] LoRA+ 分组学习率');
  const plusHandle = wrapChain(buildTinyCNN({ inputSize: size, classes }), {
    rank: 2, alpha: 4, targets: ['dense'], seed: 12,
  });
  const plusResult = await finetune({
    handle: plusHandle, train: train2, val: null, steps: 10, epochs: 1, batchSize: 8,
    lr: 0.002, minLr: 0.0005, warmup: 0.1, l2: 0, clipNorm: 1,
    auxWeight: 0, lrRatio: 10, classes, seed: 11,
  });
  assert(!!plusResult.loraPlus, 'LoRA+ 分组已启用');
  assert(plusResult.loraPlus.b > 0 && plusResult.loraPlus.ratio === 10,
    `B 组 ${plusResult.loraPlus.b} 个变量使用 10× 学习率`);

  train2.xs.dispose(); train2.ys.dispose();
  if (val2) { val2.xs.dispose(); val2.ys.dispose(); }

  console.log('\n冒烟测试通过');
}

main().then(() => process.exit(0)).catch((error) => {
  console.error('\n' + (error.stack || error.message));
  process.exit(1);
});
