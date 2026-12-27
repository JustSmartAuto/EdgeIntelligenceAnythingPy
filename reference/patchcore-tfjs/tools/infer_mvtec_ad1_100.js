#!/usr/bin/env node
/**
 * Infer 100 images (all 78 MVTec AD1 grid test frames + 22 normal train frames)
 * at original 1024x1024 resolution with the saved reusable PatchCore model,
 * writing heatmap overlays and metric/per-sample JSON for the xlsx report.
 *
 * Usage:
 *   node tools/infer_mvtec_ad1_100.js [--model artifacts/mvtec_ad1_grid_1024] [--count 100]
 */
const fs = require('fs');
const path = require('path');
const { tf, PC, parseArgs, ensureDir, loadModel, fmtMs, now } = require('../src/common');

const ROOT = path.resolve(__dirname, '..');

async function main() {
  const { flags } = parseArgs(process.argv.slice(2));
  await tf.ready();
  const modelDir = path.resolve(ROOT, String(flags.model || 'artifacts/mvtec_ad1_grid_1024'));
  const dataDir = path.resolve(ROOT, String(flags.data || 'data/mvtec_ad1'));
  const count = Number(flags.count || 100);
  const heatDir = path.resolve(ROOT, String(flags['heat-dir'] || 'outputs/mvtec_ad1_grid_1024/heatmaps'));
  ensureDir(heatDir);
  const { pc, model } = loadModel(modelDir);
  const { resize, imagesize } = model.params;
  console.log(`模型: ${modelDir} (bank ${model.bank.rows}x${model.bank.cols}, ${resize}x${imagesize})`);

  const ds = PC.dataset.scan(dataDir, 'grid');
  const testItems = ds.test.map((x) => Object.assign({ source: 'test' }, x));
  const trainItems = ds.train.slice(0, Math.max(0, count - testItems.length)).map((file) => ({
    source: 'train', path: file, defect: 'good', label: 0, maskPath: null,
  }));
  const items = testItems.concat(trainItems).slice(0, count);
  console.log(`推理样本: ${items.length} 张 (test ${testItems.length} + train ${trainItems.length})`);

  const samples = [];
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
    const elapsed = now() - tImg;

    // 4x downsampled pixel-level AUROC arrays (256x256) to bound memory at 1024x1024
    let gt = null;
    if (item.maskPath) {
      const m = PC.image.read(item.maskPath);
      gt = m.data; // RGB, R channel is mask
    }
    for (let y = 0; y < imagesize; y += 4) {
      for (let x = 0; x < imagesize; x += 4) {
        const k = y * imagesize + x;
        pixelScores.push(mask[k]);
        pixelLabels.push(gt ? (gt[k * 3] >= 250 ? 1 : 0) : 0);
      }
    }

    const name = `${String(i + 1).padStart(3, '0')}_${item.defect}.png`;
    const heat = PC.image.overlayHeatmap(img, mask);
    PC.image.savePNG(path.join(heatDir, name), img.width, img.height, heat);
    samples.push({
      index: i + 1,
      source: item.source,
      defect: item.defect,
      true_label: item.label,
      score: Number(r.score.toFixed(6)),
      elapsedMs: Number(elapsed.toFixed(1)),
      heatmap: name,
      source_file: path.relative(dataDir, item.path),
    });
    if ((i + 1) % 10 === 0 || i === 0) {
      console.log(`  [${i + 1}/${items.length}] ${item.defect} score=${r.score.toFixed(4)} label=${item.label} (${fmtMs(elapsed)})`);
    }
  }

  const scores = samples.map((s) => s.score);
  const labels = samples.map((s) => s.true_label);
  const auroc = PC.metrics.rocAuc(scores, labels);
  const best = PC.metrics.bestF1Threshold(scores, labels);
  const pixelAuroc = PC.metrics.pixelAuroc(pixelScores, pixelLabels);
  const maxScore = Math.max(...scores);
  const minScore = Math.min(...scores);
  const thresholdCurve = [];
  for (let t = 0; t <= 40; t++) {
    const th = minScore + (maxScore - minScore) * (t / 40);
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < samples.length; i++) {
      const pred = scores[i] >= th ? 1 : 0;
      if (labels[i] && pred) tp++;
      else if (labels[i] && !pred) fn++;
      else if (!labels[i] && pred) fp++;
      else tn++;
    }
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    thresholdCurve.push({
      threshold: Number(th.toFixed(6)), precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)), f1: Number(f1.toFixed(4)),
      accuracy: Number(((tp + tn) / samples.length).toFixed(4)), tp, fp, tn, fn,
    });
  }
  for (const s of samples) {
    s.pred_label = s.score >= best.threshold ? 1 : 0;
    s.correct = s.pred_label === s.true_label;
  }
  const tp = samples.filter((s) => s.true_label && s.pred_label).length;
  const fp = samples.filter((s) => !s.true_label && s.pred_label).length;
  const tn = samples.filter((s) => !s.true_label && !s.pred_label).length;
  const fn = samples.filter((s) => s.true_label && !s.pred_label).length;
  const metrics = {
    count: samples.length,
    positives: labels.reduce((a, b) => a + b, 0),
    imageAuroc: Number(auroc.toFixed(4)),
    bestF1: Number(best.f1.toFixed(4)),
    bestThreshold: Number(best.threshold.toFixed(6)),
    bestPrecision: Number(best.precision.toFixed(4)),
    bestRecall: Number(best.recall.toFixed(4)),
    accuracy: Number(((tp + tn) / samples.length).toFixed(4)),
    tp, fp, tn, fn,
    pixelAuroc: Number(pixelAuroc.toFixed(4)),
    pixelDownsample: 4,
    minScore: Number(minScore.toFixed(6)),
    maxScore: Number(maxScore.toFixed(6)),
    elapsedMs: now() - t0,
  };
  const out = {
    modelDir,
    params: model.params,
    bank: model.bank,
    created: new Date().toISOString(),
    metrics,
    thresholdCurve,
    samples,
  };
  const outPath = path.join(ROOT, 'results', 'mvtec_ad1_grid_1024_infer.json');
  ensureDir(path.dirname(outPath));
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n', 'utf8');
  console.log('--- 评估结果 ---');
  console.log(JSON.stringify(metrics, null, 2));
  console.log(`逐样本与阈值曲线: ${outPath}`);
  console.log(`推理效果图: ${heatDir}`);
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
