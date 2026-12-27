#!/usr/bin/env node
/**
 * Train (build memory bank) PatchCore on MVTec AD1 `grid` AVIF frames at ORIGINAL
 * 1024x1024 resolution, save a self-contained reusable model (manifest.json,
 * weights.bin, model.json, bank.bin) and record coreset representation loss.
 *
 * PatchCore has no gradient/epoch loss; the recorded "training loss" is the
 * mean squared L2 distance from sampled training patches to the nearest bank
 * prototype (coreset representative error), measured at several coreset ratios.
 *
 * Usage:
 *   node tools/train_mvtec_ad1.js [--limit 24] [--out artifacts/mvtec_ad1_grid_1024]
 */
const fs = require('fs');
const path = require('path');
const { tf, PC, parseArgs, ensureDir, resolveBackbone, modelParams, saveModel, now, fmtMs } = require('../src/common');

const DEFAULT_DATA = path.join(__dirname, '..', 'data', 'mvtec_ad1');

async function main() {
  const { flags } = parseArgs(process.argv.slice(2));
  await tf.ready();
  const dataDir = String(flags.data || DEFAULT_DATA);
  const classname = String(flags.class || 'grid');
  const outDir = path.resolve(__dirname, '..', String(flags.out || 'artifacts/mvtec_ad1_grid_1024'));
  const limit = Number(flags.limit || 24);
  const ratios = String(flags.ratios || '0.0005,0.001,0.002,0.004').split(',').map(Number);
  const finalRatio = ratios.includes(Number(flags.coreset)) ? Number(flags.coreset) : ratios[2];

  const store = resolveBackbone({ flags: Object.assign({}, flags, { backbone: flags.backbone || 'tiny', seed: flags.seed || 0 }) });
  const params = modelParams(Object.assign({}, flags, {
    resize: flags.resize || 1024,
    imagesize: flags.imagesize || 1024,
    'pretrain-dim': flags['pretrain-dim'] || 32,
    'target-dim': flags['target-dim'] || 32,
    sampler: flags.sampler || 'approx_greedy',
    coreset: finalRatio,
    projection: flags.projection || 64,
  }));
  const pc = new PC.PatchCore(store, params);
  const ds = PC.dataset.scan(dataDir, classname);
  const files = ds.train.slice(0, limit);
  if (!files.length) throw new Error(`训练集为空: ${dataDir}/${classname}/train/good`);
  console.log(`主干: ${PC.weights.describe(store.spec)}`);
  console.log(`原始分辨率: ${params.resize}x${params.imagesize}, 训练正常帧: ${files.length}/${ds.train.length}`);

  const t0 = now();
  const embeddings = [];
  let patches = 0;
  for (let i = 0; i < files.length; i++) {
    const img = PC.image.preprocess(PC.image.read(files[i]), params.resize, params.imagesize);
    const tensor = PC.image.toTensor(img);
    const { features, grid } = pc.embed(tensor);
    tensor.dispose();
    patches += features.shape[0];
    embeddings.push(features);
    if ((i + 1) % 8 === 0 || i === 0) {
      console.log(`  [${i + 1}/${files.length}] grid=${grid[0]}x${grid[1]} patches=${features.shape[0]} (${fmtMs(now() - t0)})`);
    }
  }
  const embedMs = now() - t0;
  const all = tf.tidy(() => tf.concat(embeddings, 0));
  embeddings.forEach((e) => e.dispose());
  console.log(`特征提取完成: ${patches} patches, 维度=${all.shape[1]}, ${fmtMs(embedMs)}`);

  // 抽样用于评估 coreset 代表性误差（训练损失）
  const probeCount = Math.min(4096, all.shape[0]);
  const probeIdx = PC.sampler.pickRandom(all.shape[0], probeCount, 7);
  const probe = tf.tidy(() => tf.gather(all, probeIdx));

  const lossCurve = [];
  let finalBank = null;
  let coresetMsTotal = 0;
  for (const ratio of ratios) {
    const ts = now();
    const bank = PC.sampler.run('approx_greedy', all, Object.assign({}, params.sampler, { percentage: ratio }));
    const dt = now() - ts;
    coresetMsTotal += dt;
    const { distances } = PC.ops.nearestNeighbours(probe, bank, 1);
    let sum = 0;
    let maxD = 0;
    for (let i = 0; i < distances.length; i++) {
      sum += distances[i];
      if (distances[i] > maxD) maxD = distances[i];
    }
    const meanLoss = sum / distances.length;
    const entry = {
      ratio,
      bankSize: bank.shape[0],
      compression: Number((bank.shape[0] / all.shape[0]).toFixed(6)),
      meanLoss: Number(meanLoss.toFixed(6)),
      rmse: Number(Math.sqrt(meanLoss).toFixed(6)),
      maxLoss: Number(maxD.toFixed(6)),
      coresetMs: Number(dt.toFixed(1)),
    };
    lossCurve.push(entry);
    console.log(`  coreset p=${ratio}: ${all.shape[0]} -> ${bank.shape[0]}, meanLoss=${meanLoss.toFixed(6)}, ${fmtMs(dt)}`);
    if (ratio === finalRatio) finalBank = bank;
    else bank.dispose();
  }
  probe.dispose();
  if (!finalBank) {
    finalBank = PC.sampler.run('approx_greedy', all, Object.assign({}, params.sampler, { percentage: finalRatio }));
  }
  all.dispose();
  pc.setBank(finalBank);

  const model = saveModel(pc, store, outDir, {
    backboneName: 'tiny_seed0',
    stats: {
      dataset: 'mvtec_ad1/grid (animated AVIF, original resolution)',
      class: classname,
      trainFrames: files.length,
      availableTrainFrames: ds.train.length,
      resolution: [params.imagesize, params.imagesize],
      patches,
      bankSize: finalBank.shape[0],
      embedMs,
      coresetMs: coresetMsTotal,
      totalMs: now() - t0,
      probeCount,
      lossCurve,
      finalRatio,
    },
  });
  const report = {
    modelDir: outDir,
    created: model.created,
    params: model.params,
    stats: model.stats,
    bank: model.bank,
    backbone: { spec: model.backbone.spec, name: model.backbone.name },
  };
  const reportPath = path.resolve(__dirname, '..', 'results', 'mvtec_ad1_grid_1024_train.json');
  ensureDir(path.dirname(reportPath));
  fs.writeFileSync(reportPath, JSON.stringify(report, null, 2) + '\n', 'utf8');
  console.log(`模型已保存: ${outDir} (bank ${finalBank.shape[0]}x${finalBank.shape[1]})`);
  console.log(`训练记录: ${reportPath}, 总耗时 ${fmtMs(now() - t0)}`);
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
