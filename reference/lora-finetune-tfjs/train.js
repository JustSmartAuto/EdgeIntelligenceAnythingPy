#!/usr/bin/env node
// LoRA / mLoRA 微调入口
// 例：
//   node train.js --model tinycnn --data synthetic --mode chain --rank 8 --alpha 16 --steps 200
//   node train.js --model tinycnn --data synthetic --experts 4 --topk 2 --steps 300 --out outputs/mlora
//   node train.js --model base/model.json --data ./images --mode head --classes 3 --out outputs/head
'use strict';
const path = require('path');
const cfg = require('./config');
const {
  parseArgs, num, list, useBackend, ensureDir, writeJSON, saveLayersModelToDir,
} = require('./src/common');
const { loadBase } = require('./src/models');
const { wrapChain, wrapHead, isChainModel } = require('./src/wrap');
const { loadDataset, split, toTensors } = require('./src/data');
const { finetune } = require('./src/trainer');
const adapter = require('./src/adapter');

async function main() {
  const flags = parseArgs(process.argv.slice(2));
  const backend = await useBackend(flags.backend || cfg.backend);
  const inputSize = num(flags['input-size'], cfg.inputSize);
  const seed = num(flags.seed, cfg.seed);
  const classes = num(flags.classes, cfg.classes);
  const rank = num(flags.rank, cfg.rank);
  const alpha = num(flags.alpha, cfg.alpha);
  const experts = num(flags.experts, cfg.experts);
  const topK = num(flags.topk, cfg.topK);
  const steps = num(flags.steps, cfg.steps);
  const epochs = num(flags.epochs, cfg.epochs);
  const batchSize = num(flags.batch, cfg.batchSize);
  const outDir = path.resolve(flags.out || 'outputs/lora');
  const modelSpec = flags.model || 'tinycnn';
  const targetList = list(flags.targets, cfg.targets);

  console.log(`后端: ${backend}`);
  const dataset = loadDataset(flags.data, { size: inputSize, classes, seed });
  const names = dataset.names || Array.from({ length: dataset.classes }, (_, i) => `class_${i}`);
  const parts = split(dataset, num(flags['val-ratio'], cfg.valRatio), seed);
  const train = toTensors(parts.train);
  const val = parts.val ? toTensors(parts.val) : null;
  console.log(`数据: ${dataset.labels.length} 张（训练 ${parts.train.labels.length}，验证 ${parts.val ? parts.val.labels.length : 0}），类别 ${names.join('/')}`);

  const base = await loadBase(modelSpec, { inputSize, classes: dataset.classes });
  const mode = flags.mode || (isChainModel(base) ? 'chain' : 'head');
  const wrapOpts = {
    rank, alpha, experts, topK,
    temperature: num(flags.temperature, cfg.temperature),
    variant: flags.variant || cfg.variant,
    init: flags.init || cfg.init,
    dropout: num(flags['lora-dropout'], cfg.dropout),
    rsLora: flags.rslora === true || flags.rslora === 'true',
    dInitial: num(flags['d-initial'], cfg.dInitial),
    targets: targetList, classes: dataset.classes, seed,
  };
  const handle = mode === 'head' ? wrapHead(base, wrapOpts) : wrapChain(base, wrapOpts);
  console.log(`模式: ${mode}，目标层: ${handle.entries.map((e) => e.name).join(',') || '无'}`);
  console.log(`可训练参数: ${handle.trainableCount}`);

  const baseDir = path.join(outDir, 'base');
  ensureDir(baseDir);
  await saveLayersModelToDir(base, baseDir);

  const resumeDir = flags.resume ? path.resolve(flags.resume) : null;
  let resumedStep = 0;
  if (resumeDir) {
    const loaded = adapter.loadAdapter(resumeDir);
    adapter.applyAdapter(handle, loaded.manifest, loaded.bin);
    resumedStep = loaded.manifest.metrics && loaded.manifest.metrics.steps ? loaded.manifest.metrics.steps : 0;
    console.log(`续训: 载入 ${resumeDir}（已完成 ${resumedStep} 步，优化器状态不保留）`);
  }

  const adapterDir = path.join(outDir, 'adapter');
  const adapterMeta = {
    task: 'classify',
    classes: names,
    experts,
    topK,
    targets: targetList,
    variant: wrapOpts.variant,
    init: wrapOpts.init,
    loraDropout: wrapOpts.dropout,
    rsLora: wrapOpts.rsLora,
    base: { dir: 'base', fingerprint: adapter.fingerprint(base), inputShape: handle.inputShape },
  };
  const result = await finetune({
    handle,
    train,
    val,
    steps,
    epochs,
    batchSize,
    lr: num(flags.lr, cfg.lr),
    minLr: num(flags['min-lr'], cfg.minLr),
    warmup: num(flags.warmup, cfg.warmup),
    l2: num(flags.l2, cfg.l2),
    clipNorm: num(flags['clip-norm'], cfg.clipNorm),
    auxWeight: num(flags['aux-weight'], cfg.auxWeight),
    lrRatio: num(flags['lr-ratio'], cfg.lrRatio),
    classes: dataset.classes,
    seed,
    log: console.log,
    onStep: async (record, model) => {
      const every = num(flags['save-every'], cfg.saveEvery);
      if (every > 0 && record.step % every === 0) {
        adapter.saveAdapter(adapterDir, handle, Object.assign({}, adapterMeta, {
          metrics: { steps: record.step, loss: record.loss, acc: record.acc },
        }));
      }
    },
  });

  const gates = experts > 1
    ? await adapter.computeStaticGates(handle, train.xs, batchSize)
    : null;
  const metrics = {
    steps: result.steps,
    seconds: Number(result.seconds.toFixed(2)),
    trainableParams: result.trainableParams,
    finalLoss: result.history.length ? result.history[result.history.length - 1].loss : null,
    finalAcc: result.history.length ? result.history[result.history.length - 1].acc : null,
    valAcc: result.val ? result.val.acc : null,
    valLoss: result.val ? result.val.loss : null,
  };
  const manifest = adapter.saveAdapter(adapterDir, handle, Object.assign({}, adapterMeta, {
    gates,
    metrics,
  }));

  writeJSON(path.join(outDir, 'train_config.json'), {
    task: 'classify',
    backend,
    mode,
    model: modelSpec,
    inputSize,
    classes: names,
    lora: {
      rank, alpha, scale: wrapOpts.rsLora ? alpha / Math.sqrt(rank) : alpha / rank,
      experts, topK, targets: targetList,
      variant: wrapOpts.variant, init: wrapOpts.init, dropout: wrapOpts.dropout,
      rsLora: wrapOpts.rsLora, dInitial: wrapOpts.dInitial,
    },
    train: {
      steps: result.steps, batch: batchSize, lr: num(flags.lr, cfg.lr),
      l2: num(flags.l2, cfg.l2), clipNorm: num(flags['clip-norm'], cfg.clipNorm),
      valRatio: num(flags['val-ratio'], cfg.valRatio), seed,
      lrRatio: num(flags['lr-ratio'], cfg.lrRatio), loraPlus: result.loraPlus,
    },
    metrics,
    gates,
    history: result.history,
    created: new Date().toISOString(),
  });

  if (flags.merge !== 'false') {
    const mergedDir = path.join(outDir, 'merged');
    const loaded = adapter.loadAdapter(adapterDir);
    await adapter.exportPlain(handle, loaded.manifest, loaded.bin, mergedDir, baseDir);
    console.log(`合并模型: ${mergedDir}`);
  }

  console.log(`适配器: ${adapterDir}`);
  console.log(`验证: ${result.val ? `acc=${result.val.acc.toFixed(4)} loss=${result.val.loss.toFixed(4)}` : '未划分验证集'}`);
  console.log(`可训练参数 ${metrics.trainableParams}，用时 ${metrics.seconds}s`);
  console.log(`基座指纹: ${manifest.base.fingerprint}`);
  return 0;
}

main().then((code) => process.exit(code || 0)).catch((error) => {
  console.error(error.stack || error.message);
  process.exit(1);
});
