#!/usr/bin/env node
// PatchCore 单图推理：异常分数 + 异常热图
// 用法:
//   node predict.js --model outputs/models/bottle --image data/mvtec/bottle/test/broken_large/000.png \
//                    [--out outputs/heatmaps/bottle_000.png]
const fs = require('fs');
const path = require('path');
const { tf, PC, parseArgs, ensureDir, loadModel, fmtMs, now } = require('./src/common');

async function main() {
  const { flags } = parseArgs(process.argv.slice(2));
  await tf.ready();
  if (!flags.model) throw new Error('缺少 --model <模型目录>');
  if (!flags.image) throw new Error('缺少 --image <图片路径>');

  const { pc, model } = loadModel(String(flags.model));
  const { resize, imagesize } = model.params;
  const src = PC.image.read(String(flags.image));
  const img = PC.image.preprocess(src, resize, imagesize);
  const tensor = PC.image.toTensor(img);

  const t0 = now();
  const result = pc.predict(tensor);
  const elapsed = now() - t0;
  tensor.dispose();

  const mask = result.mask.reshape([imagesize, imagesize]).dataSync();
  result.mask.dispose();

  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] < min) min = mask[i];
    if (mask[i] > max) max = mask[i];
  }
  const hot = max;
  let hotIdx = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] === hot) { hotIdx = i; break; }

  const outPath = flags.out
    ? String(flags.out)
    : path.join('outputs', 'heatmaps', `${path.basename(String(flags.image), path.extname(String(flags.image)))}_heat.png`);
  ensureDir(path.dirname(outPath));
  PC.image.savePNG(outPath, img.width, img.height, PC.image.overlayHeatmap(img, mask));

  console.log(JSON.stringify({
    image: path.resolve(String(flags.image)),
    score: Number(result.score.toFixed(6)),
    grid: result.grid,
    patchCount: result.grid[0] * result.grid[1],
    maskMin: Number(min.toFixed(6)),
    maskMax: Number(max.toFixed(6)),
    hotPixel: { x: hotIdx % imagesize, y: Math.floor(hotIdx / imagesize) },
    heatmap: path.resolve(outPath),
    elapsedMs: Number(elapsed.toFixed(1)),
    elapsed: fmtMs(elapsed),
  }, null, 2));
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
