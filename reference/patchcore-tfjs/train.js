#!/usr/bin/env node
// PatchCore 训练（建库）：正常样本 -> 特征 -> coreset -> memory bank
// 用法:
//   node train.js --data data/mvtec --class bottle --model models/wideresnet50 --out outputs/models/bottle
//   node train.js --data data/mvtec --class bottle --backbone tiny --imagesize 64 --resize 64 \
//                 --pretrain-dim 128 --target-dim 128 --coreset 0.2 --out outputs/models/bottle_tiny
const { tf, PC, parseArgs, ensureDir, resolveBackbone, modelParams, saveModel, now, fmtMs } = require('./src/common');

async function main() {
  const { flags } = parseArgs(process.argv.slice(2));
  await tf.ready();

  if (!flags.data) throw new Error('缺少 --data <MVTec 根目录>');
  if (!flags.class) throw new Error('缺少 --class <类别，如 bottle>');
  const outDir = flags.out || `outputs/models/${flags.class}`;

  const store = resolveBackbone({ flags });
  const params = modelParams(flags);
  const pc = new PC.PatchCore(store, params);
  const ds = PC.dataset.scan(flags.data, String(flags.class));
  let files = ds.train;
  if (flags.limit) files = files.slice(0, flags.limit);
  if (!files.length) throw new Error(`训练集为空: ${flags.data}/${flags.class}/train/good`);

  console.log(`主干: ${PC.weights.describe(store.spec)}`);
  console.log(`训练图像: ${files.length} 张  patchsize=${params.patchsize} 输入=${params.imagesize}`);

  const t0 = now();
  const embeddings = [];
  let patches = 0;
  for (let i = 0; i < files.length; i++) {
    const tImg = now();
    const img = PC.image.preprocess(PC.image.read(files[i]), params.resize, params.imagesize);
    const tensor = PC.image.toTensor(img);
    const { features, grid } = pc.embed(tensor);
    tensor.dispose();
    patches += features.shape[0];
    embeddings.push(features);
    if ((i + 1) % 10 === 0 || i === 0) {
      console.log(`  [${i + 1}/${files.length}] grid=${grid[0]}x${grid[1]} patches=${features.shape[0]} (${fmtMs(now() - tImg)})`);
    }
  }
  const embedMs = now() - t0;
  console.log(`特征提取完成: ${patches} 个 patch, ${fmtMs(embedMs)}`);

  const t1 = now();
  const all = tf.tidy(() => tf.concat(embeddings, 0));
  embeddings.forEach((e) => e.dispose());
  const bank = PC.sampler.run(params.sampler.method, all, params.sampler);
  all.dispose();
  pc.setBank(bank);
  const coresetMs = now() - t1;
  console.log(`coreset(${params.sampler.method}, p=${params.sampler.percentage}): ${patches} -> ${bank.shape[0]} 维=${bank.shape[1]} (${fmtMs(coresetMs)})`);

  ensureDir(outDir);
  saveModel(pc, store, outDir, {
    backboneName: (store.manifest && store.manifest.name) || flags.backbone,
    stats: { class: String(flags.class), trainImages: files.length, patches, bankSize: bank.shape[0], embedMs, coresetMs },
  });
  console.log(`模型已保存: ${outDir}`);
  console.log(`总耗时: ${fmtMs(now() - t0)}`);
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
