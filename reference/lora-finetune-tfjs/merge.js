#!/usr/bin/env node
// 合并：把 LoRA / mLoRA 适配器折叠进基座，导出普通 TF.js 模型（无自定义层）
//   node merge.js --base outputs/lora/base --adapter outputs/lora/adapter --out outputs/merged
'use strict';
const path = require('path');
const cfg = require('./config');
const { parseArgs, useBackend } = require('./src/common');
const adapter = require('./src/adapter');

async function main() {
  const flags = parseArgs(process.argv.slice(2));
  await useBackend(flags.backend || cfg.backend);
  if (!flags.adapter) throw new Error('缺少 --adapter <适配器目录>');
  const adapterDir = path.resolve(flags.adapter);
  const baseDir = flags.base ? path.resolve(flags.base) : path.join(adapterDir, '..', 'base');
  const outDir = path.resolve(flags.out || path.join(adapterDir, '..', 'merged'));

  const { handle, manifest, bin } = await adapter.rebuild(baseDir, adapterDir);
  const plain = await adapter.exportPlain(handle, manifest, bin, outDir, baseDir);
  const weights = plain.countParams ? plain.countParams() : 0;
  console.log(`模式: ${manifest.mode}，层数: ${manifest.layers.length}，专家: ${manifest.experts}`);
  console.log(`静态门控: ${manifest.gates ? JSON.stringify(manifest.gates.map((g) => (g ? g.map((v) => Number(v.toFixed(3))) : null))) : '无'}`);
  console.log(`参数: ${weights}`);
  console.log(`已导出: ${outDir}`);
  return 0;
}

main().then((code) => process.exit(code || 0)).catch((error) => {
  console.error(error.stack || error.message);
  process.exit(1);
});
