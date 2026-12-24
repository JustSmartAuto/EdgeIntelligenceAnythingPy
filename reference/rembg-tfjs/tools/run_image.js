#!/usr/bin/env node
/**
 * 命令行抠图：rembg i 的等价入口（Node 侧，仅支持 PNG 输入输出）。
 *
 * 用法：
 *   node tools/run_image.js 输入.png [输出目录]
 *
 * 产物：<输出目录>/<名字>.mask.png 与 <输出目录>/<名字>.cutout.png
 */

const fs = require('fs');
const path = require('path');
const { loadTf } = require('../test/tf');
const {
  decodePng, encodePng, loadModelFromDir, U2netSession,
} = require('../src');

async function main() {
  const input = process.argv[2];
  if (!input) {
    console.error('用法：node tools/run_image.js 输入.png [输出目录]');
    process.exit(1);
  }
  const outDir = process.argv[3] || path.join(__dirname, '..', 'out');
  fs.mkdirSync(outDir, { recursive: true });

  const tf = loadTf();
  await tf.ready();

  const img = decodePng(fs.readFileSync(input));
  console.log(`输入 ${input} ${img.width}x${img.height} channels=${img.channels}`);
  console.log(`后端 ${tf.getBackend()}`);

  const model = loadModelFromDir(path.join(__dirname, '..', 'models', 'u2net'), tf);
  const session = new U2netSession(model);

  const t0 = Date.now();
  const result = session.remove(img, { postProcessMask: false });
  const ms = Date.now() - t0;

  const base = path.basename(input, path.extname(input));
  const cutoutPath = path.join(outDir, `${base}.cutout.png`);
  fs.writeFileSync(cutoutPath, encodePng(result.rgba, result.width, result.height, 4));

  const mask = new Uint8Array(result.width * result.height);
  let opaque = 0;
  for (let i = 0; i < mask.length; i += 1) {
    mask[i] = result.rgba[i * 4 + 3];
    if (mask[i] > 127) opaque += 1;
  }
  const maskPath = path.join(outDir, `${base}.mask.png`);
  fs.writeFileSync(maskPath, encodePng(mask, result.width, result.height, 1));

  console.log(`耗时 ${ms} ms，前景占比 ${((opaque / mask.length) * 100).toFixed(1)}%`);
  console.log(`掩膜 ${maskPath}`);
  console.log(`抠图 ${cutoutPath}`);

  model.dispose();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
