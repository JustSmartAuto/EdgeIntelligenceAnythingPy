#!/usr/bin/env node
// 端到端冒烟测试（纯 JS，无需 Python / 无需下载权重）
//   1. 生成合成 MVTec 结构数据（PNG）
//   2. train.js 建库（tiny 主干 + 随机权重）
//   3. predict.js 出热图
//   4. evaluate.js 算图像级/像素级 AUROC
//   5. 校验模型可重载且结果一致
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { tf, PC } = require('../src/common');

const ROOT = path.resolve(__dirname, '..');
const WORK = path.join(ROOT, 'outputs', 'smoke');
const DATA = path.join(WORK, 'data');
const CLASS = 'synthetic';
const SIZE = 64;

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function render(rand, defect) {
  const data = new Uint8Array(SIZE * SIZE * 3);
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const base = 0.45 + 0.12 * Math.sin((2 * Math.PI * 3 * x) / SIZE) + 0.1 * Math.cos((2 * Math.PI * 2 * y) / SIZE);
      const i = (y * SIZE + x) * 3;
      data[i] = Math.max(0, Math.min(255, Math.round((base + (rand() - 0.5) * 0.04) * 255)));
      data[i + 1] = Math.max(0, Math.min(255, Math.round((base * 0.95 + (rand() - 0.5) * 0.04) * 255)));
      data[i + 2] = Math.max(0, Math.min(255, Math.round((base * 1.05 + (rand() - 0.5) * 0.04) * 255)));
    }
  }
  const mask = new Uint8Array(SIZE * SIZE);
  if (defect) {
    const cx = 20 + Math.floor(rand() * 24);
    const cy = 20 + Math.floor(rand() * 24);
    const r = 6;
    for (let y = Math.max(0, cy - r); y < Math.min(SIZE, cy + r); y++) {
      for (let x = Math.max(0, cx - r); x < Math.min(SIZE, cx + r); x++) {
        const i = (y * SIZE + x) * 3;
        data[i] = Math.min(255, data[i] + 120);
        data[i + 1] = Math.min(255, data[i + 1] + 90);
        data[i + 2] = Math.max(0, data[i + 2] - 50);
        mask[y * SIZE + x] = 255;
      }
    }
  }
  return { data, mask };
}

function buildDataset() {
  if (fs.existsSync(DATA)) fs.rmSync(DATA, { recursive: true, force: true });
  const rand = rng(7);
  const dirs = {
    train: path.join(DATA, CLASS, 'train', 'good'),
    good: path.join(DATA, CLASS, 'test', 'good'),
    bad: path.join(DATA, CLASS, 'test', 'scratch'),
    gt: path.join(DATA, CLASS, 'ground_truth', 'scratch'),
  };
  Object.values(dirs).forEach((d) => fs.mkdirSync(d, { recursive: true }));
  for (let i = 0; i < 8; i++) {
    const { data } = render(rand, false);
    PC.image.savePNG(path.join(dirs.train, `${String(i).padStart(3, '0')}.png`), SIZE, SIZE, data);
  }
  for (let i = 0; i < 4; i++) {
    const { data } = render(rand, false);
    PC.image.savePNG(path.join(dirs.good, `${String(i).padStart(3, '0')}.png`), SIZE, SIZE, data);
  }
  for (let i = 0; i < 4; i++) {
    const { data, mask } = render(rand, true);
    PC.image.savePNG(path.join(dirs.bad, `${String(i).padStart(3, '0')}.png`), SIZE, SIZE, data);
    const rgb = new Uint8Array(SIZE * SIZE * 3);
    for (let k = 0; k < mask.length; k++) {
      rgb[k * 3] = mask[k];
      rgb[k * 3 + 1] = mask[k];
      rgb[k * 3 + 2] = mask[k];
    }
    PC.image.savePNG(path.join(dirs.gt, `${String(i).padStart(3, '0')}_mask.png`), SIZE, SIZE, rgb);
  }
}

function run(args) {
  return execFileSync(process.execPath, args, { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
}

async function main() {
  await tf.ready();
  console.log('[1/5] 生成合成数据集 ...');
  buildDataset();

  console.log('[2/5] 训练（tiny 主干，随机权重）...');
  const modelDir = path.join(WORK, 'model');
  const trainOut = run([
    'train.js', '--data', DATA, '--class', CLASS, '--backbone', 'tiny',
    '--imagesize', String(SIZE), '--resize', String(SIZE),
    '--pretrain-dim', '64', '--target-dim', '64',
    '--sampler', 'random', '--coreset', '0.5', '--seed', '1',
    '--out', modelDir,
  ]);
  const bankLine = trainOut.split('\n').find((l) => l.includes('coreset(')) || '';
  console.log('   ' + bankLine.trim());
  const model = JSON.parse(fs.readFileSync(path.join(modelDir, 'model.json'), 'utf8'));
  if (!model.bank || model.bank.rows <= 0) throw new Error('memory bank 为空');
  if (!fs.existsSync(path.join(modelDir, 'bank.bin'))) throw new Error('缺少 bank.bin');

  console.log('[3/5] 单图推理 ...');
  const scratchDir = path.join(DATA, CLASS, 'test', 'scratch');
  const goodDir = path.join(DATA, CLASS, 'test', 'good');
  const heatPath = path.join(WORK, 'heatmap.png');
  const predBad = JSON.parse(run(['predict.js', '--model', modelDir, '--image', path.join(scratchDir, '000.png'), '--out', heatPath]));
  const predGood = JSON.parse(run(['predict.js', '--model', modelDir, '--image', path.join(goodDir, '000.png')]));
  if (!fs.existsSync(heatPath)) throw new Error('未生成热图');
  console.log(`   缺陷图 score=${predBad.score} vs 正常图 score=${predGood.score}`);
  if (!(predBad.score > predGood.score)) throw new Error('缺陷图分数未高于正常图');

  console.log('[4/5] 评估 ...');
  const evalDir = path.join(WORK, 'eval');
  run(['evaluate.js', '--model', modelDir, '--data', DATA, '--class', CLASS, '--out', evalDir]);
  const summary = JSON.parse(fs.readFileSync(path.join(evalDir, 'results.json'), 'utf8'));
  console.log(`   imageAuroc=${summary.imageAuroc} pixelAuroc=${summary.pixelAuroc} bank=${summary.bankSize}`);

  console.log('[5/5] 重载一致性 ...');
  const { pc, model: reloaded } = require('../src/common').loadModel(modelDir);
  const img = PC.image.preprocess(PC.image.read(path.join(scratchDir, '000.png')), reloaded.params.resize, reloaded.params.imagesize);
  const t = PC.image.toTensor(img);
  const r = pc.predict(t);
  t.dispose();
  r.mask.dispose();
  const diff = Math.abs(r.score - predBad.score);
  console.log(`   重载后 score=${r.score.toFixed(6)}，与首次推理差=${diff.toExponential(2)}`);
  if (diff > 1e-5) throw new Error('重载后结果不一致');

  const ok = summary.imageAuroc >= 0.9 && predBad.score > predGood.score && diff <= 1e-5;
  console.log(ok ? '\n冒烟测试通过' : '\n冒烟测试失败');
  if (!ok) process.exit(1);
}

main().catch((e) => {
  console.error(e.stack || e.message);
  process.exit(1);
});
