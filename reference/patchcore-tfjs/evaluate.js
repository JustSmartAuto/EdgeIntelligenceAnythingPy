#!/usr/bin/env node
// PatchCore 评估：图像级 AUROC + 像素级 AUROC（对齐原工程 metrics.py）
// 用法:
//   node evaluate.js --model outputs/models/bottle --data data/mvtec --class bottle \
//                    [--out outputs/eval/bottle] [--save-images] [--limit 0]
const fs = require('fs');
const path = require('path');
const { tf, PC, parseArgs, ensureDir, loadModel, fmtMs, now } = require('./src/common');

async function main() {
  const { flags } = parseArgs(process.argv.slice(2));
  await tf.ready();
  if (!flags.model) throw new Error('缺少 --model <模型目录>');
  if (!flags.data) throw new Error('缺少 --data <MVTec 根目录>');
  if (!flags.class) throw new Error('缺少 --class <类别>');

  const { pc, model } = loadModel(String(flags.model));
  const { resize, imagesize } = model.params;
  const ds = PC.dataset.scan(String(flags.data), String(flags.class));
  let items = ds.test;
  if (flags.limit) items = items.slice(0, flags.limit);
  if (!items.length) throw new Error('测试集为空');

  const outDir = flags.out ? String(flags.out) : path.join('outputs', 'eval', String(flags.class));
  if (flags['save-images']) ensureDir(path.join(outDir, 'images'));

  const scores = [];
  const labels = [];
  const pixelScores = [];
  const pixelLabels = [];
  const t0 = now();

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const img = PC.image.preprocess(PC.image.read(item.path), resize, imagesize);
    const tensor = PC.image.toTensor(img);
    const tImg = now();
    const r = pc.predict(tensor);
    tensor.dispose();
    const mask = r.mask.reshape([imagesize, imagesize]).dataSync();
    r.mask.dispose();

    scores.push(r.score);
    labels.push(item.label);

    if (item.maskPath) {
      const gt = PC.image.maskToFloat(PC.image.read(item.maskPath), resize, imagesize);
      for (let k = 0; k < mask.length; k++) {
        pixelScores.push(mask[k]);
        // 原工程 mask 经 ToTensor 后为 [0,1]，metrics 里 astype(int) 截断 -> 只有 1.0 记为正样本
        pixelLabels.push(gt[k] >= 1 ? 1 : 0);
      }
    } else {
      for (let k = 0; k < mask.length; k++) {
        pixelScores.push(mask[k]);
        pixelLabels.push(0);
      }
    }

    if (flags['save-images']) {
      const name = `${String(item.defect)}_${path.basename(item.path, path.extname(item.path))}`;
      const heat = PC.image.overlayHeatmap(img, mask);
      PC.image.savePNG(path.join(outDir, 'images', `${name}.png`), img.width, img.height, heat);
    }
    if ((i + 1) % 10 === 0 || i === 0) {
      console.log(`  [${i + 1}/${items.length}] ${path.basename(item.path)} score=${r.score.toFixed(4)} label=${item.label} (${fmtMs(now() - tImg)})`);
    }
  }

  const auroc = PC.metrics.rocAuc(scores, labels);
  const best = PC.metrics.bestF1Threshold(scores, labels);
  const pixelAuroc = PC.metrics.pixelAuroc(pixelScores, pixelLabels);
  const positives = labels.reduce((a, b) => a + b, 0);

  const summary = {
    class: String(flags.class),
    images: items.length,
    anomalies: positives,
    imageAuroc: Number(auroc.toFixed(4)),
    imageBestF1: Number(best.f1.toFixed(4)),
    imageBestThreshold: Number(best.threshold.toFixed(6)),
    pixelAuroc: Number(pixelAuroc.toFixed(4)),
    bankSize: model.bank.rows,
    featureDim: model.bank.cols,
    elapsed: fmtMs(now() - t0),
  };

  ensureDir(outDir);
  fs.writeFileSync(path.join(outDir, 'results.json'), JSON.stringify(summary, null, 2));
  const csv = ['class,images,anomalies,image_auroc,image_best_f1,image_threshold,pixel_auroc,bank_size,elapsed'];
  csv.push([
    summary.class, summary.images, summary.anomalies, summary.imageAuroc,
    summary.imageBestF1, summary.imageBestThreshold, summary.pixelAuroc,
    summary.bankSize, summary.elapsed,
  ].join(','));
  fs.writeFileSync(path.join(outDir, 'results.csv'), csv.join('\n') + '\n');

  console.log('--- 评估结果 ---');
  console.log(JSON.stringify(summary, null, 2));
  console.log(`已写入 ${path.join(outDir, 'results.csv')}`);
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
