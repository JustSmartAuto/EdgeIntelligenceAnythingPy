#!/usr/bin/env node
// 评估：对比「基座」「基座 + 适配器」在同一数据上的指标
//   node eval.js --base outputs/lora/base --adapter outputs/lora/adapter --data synthetic
'use strict';
const path = require('path');
const cfg = require('./config');
const { parseArgs, num, useBackend, loadLayersModelFromDir } = require('./src/common');
const { loadDataset, split, toTensors } = require('./src/data');
const adapter = require('./src/adapter');
const { evaluate } = require('./src/trainer');

async function main() {
  const flags = parseArgs(process.argv.slice(2));
  await useBackend(flags.backend || cfg.backend);
  if (!flags.adapter) throw new Error('缺少 --adapter <适配器目录>');
  const inputSize = num(flags['input-size'], cfg.inputSize);
  const dataset = loadDataset(flags.data, { size: inputSize, classes: num(flags.classes, cfg.classes) });
  const parts = split(dataset, num(flags['val-ratio'], cfg.valRatio), num(flags.seed, cfg.seed));
  const evalPart = flags.all ? dataset : (parts.val || parts.train);
  const tensors = toTensors(evalPart);
  const batchSize = num(flags.batch, cfg.batchSize);

  const adapterDir = path.resolve(flags.adapter);
  const manifest = adapter.loadAdapter(adapterDir).manifest;
  const baseDir = flags.base ? path.resolve(flags.base) : path.join(adapterDir, '..', 'base');

  const base = await loadLayersModelFromDir(baseDir);
  const before = await evaluate(base, tensors, batchSize, dataset.classes);

  const { handle } = await adapter.rebuild(baseDir, adapterDir);
  const after = await evaluate(handle.model, tensors, batchSize, dataset.classes);

  console.log(`样本: ${evalPart.labels.length}，批次 ${batchSize}`);
  console.log(`基座          loss=${before.loss.toFixed(4)} acc=${before.acc.toFixed(4)}`);
  console.log(`基座 + 适配器 loss=${after.loss.toFixed(4)} acc=${after.acc.toFixed(4)}`);
  console.log(`提升: acc ${(after.acc - before.acc >= 0 ? '+' : '')}${((after.acc - before.acc) * 100).toFixed(2)}%`);
  console.log(`适配器: rank=${manifest.rank} alpha=${manifest.alpha} experts=${manifest.experts} mode=${manifest.mode}`);
  tensors.xs.dispose();
  tensors.ys.dispose();
  return 0;
}

main().then((code) => process.exit(code || 0)).catch((error) => {
  console.error(error.stack || error.message);
  process.exit(1);
});
