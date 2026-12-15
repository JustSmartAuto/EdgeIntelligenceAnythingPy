// Node 侧推理：加载 JEPA 训练产物（TF.js layers 格式 model.json + weights.bin）
// 默认：models/classifier/model.json 在测试集上评估分类准确率 + 分类别准确率；
// --embed：加载 models/encoder/model.json，做 JEPA 表征质量检查
//         （同类数字的 mean-pool 表征余弦相似度应显著高于异类）。
// 用法: node predict.js [--model models/classifier/model.json] [--batch 256] [--limit 10000] [--show 16]
//        [--embed] [--data <MNIST_IDX目录>] [--synthetic]
const tf = require('@tensorflow/tfjs');
require('@tensorflow/tfjs-backend-cpu');
const path = require('path');
const { config } = require('./config');
const { loadImageSet, hasMnist, mulberry32 } = require('./src/data');
const { loadSyntheticSet } = require('./src/synthetic');
const { fileSystemHandler } = require('./src/io');
// 注册自定义层（InputNormalize/PatchEmbed/AddPos/MultiHeadSelfAttention），加载模型必需
require('./src/jepa-model.js');

function makeBatch(images, idxs, size) {
  const n = size * size;
  const out = new Float32Array(idxs.length * n);
  for (let bi = 0; bi < idxs.length; bi++) {
    const base = idxs[bi] * n;
    for (let p = 0; p < n; p++) out[bi * n + p] = images[base + p] / 255;
  }
  return out;
}

function argValue(name, fallback) {
  const idx = process.argv.indexOf(`--${name}`);
  if (idx === -1 || !process.argv[idx + 1]) return fallback;
  const v = process.argv[idx + 1];
  return Number.isNaN(Number(v)) ? v : Number(v);
}

function loadData() {
  const dataDir = argValue('data', config.dataDir);
  if (!process.argv.includes('--synthetic') && hasMnist(dataDir)) {
    return loadImageSet(dataDir, config.valSplit, config.seed);
  }
  return loadSyntheticSet({ ...config.synthetic, valSplit: config.valSplit, seed: config.seed });
}

// JEPA 表征检查：抽样若干图，比较同类/异类表征余弦相似度
async function embeddingCheck(model, data) {
  const size = 28;
  const perClass = 8;
  const rng = mulberry32(7);
  const byClass = Array.from({ length: 10 }, () => []);
  for (let i = 0; i < data.testLabels.length && byClass.some((a) => a.length < perClass); i++) {
    const c = data.testLabels[i];
    if (byClass[c].length < perClass) byClass[c].push(i);
  }
  const picked = byClass.flat();
  const labels = picked.map((i) => data.testLabels[i]);
  const xs = makeBatch(data.testImages, picked, size);
  const xt = tf.tensor4d(xs, [picked.length, size, size, 1]);
  const emb = tf.tidy(() => {
    const tokens = model.predict(xt);          // [B,16,D]
    const z = tokens.mean(1);                  // mean-pool [B,D]
    return z.div(z.norm(2, 1, true));          // L2 归一化
  });
  const sim = tf.matMul(emb, emb, false, true).dataSync(); // 余弦相似度矩阵
  let same = 0, sameN = 0, diff = 0, diffN = 0;
  for (let i = 0; i < picked.length; i++) {
    for (let j = i + 1; j < picked.length; j++) {
      const s = sim[i * picked.length + j];
      if (labels[i] === labels[j]) { same += s; sameN++; } else { diff += s; diffN++; }
    }
  }
  console.log(`\nJEPA 表征余弦相似度（抽样 ${picked.length} 张测试图）：`);
  console.log(`  同类数字: ${(same / sameN).toFixed(4)}（${sameN} 对）`);
  console.log(`  异类数字: ${(diff / diffN).toFixed(4)}（${diffN} 对）`);
  console.log(`  同类-异类间隔: ${(same / sameN - diff / diffN).toFixed(4)}（>0 说明表征具有类别语义）`);
  xt.dispose(); emb.dispose();
}

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();

  const embedMode = process.argv.includes('--embed');
  const modelPath = argValue('model', embedMode ? config.encoderPath : config.classifierPath);
  const batchSize = argValue('batch', 256);
  const limit = argValue('limit', 0);
  const showN = argValue('show', 0);

  console.log(`加载模型: ${modelPath}`);
  const model = await tf.loadLayersModel(fileSystemHandler(modelPath));
  model.summary();
  const meta = model.getUserDefinedMetadata ? model.getUserDefinedMetadata() : null;
  if (meta) {
    console.log('模型元信息:', {
      arch: meta.arch, backend: meta.backend, params: meta.params,
      bestEpoch: meta.bestEpoch, bestValAcc: meta.bestValAcc, testAcc: meta.testAcc,
      finalPredLoss: meta.finalPredLoss, finalEmbStd: meta.finalEmbStd,
    });
  }

  console.log('加载测试数据...');
  const data = loadData();

  if (embedMode) {
    await embeddingCheck(model, data);
    return;
  }

  const n = limit > 0 ? Math.min(limit, data.testLabels.length) : data.testLabels.length;
  let correct = 0, shown = 0;
  const perClass = Array.from({ length: 10 }, () => ({ correct: 0, total: 0 }));
  for (let start = 0; start < n; start += batchSize) {
    const end = Math.min(start + batchSize, n);
    const idxs = Array.from({ length: end - start }, (_, i) => start + i);
    const xs = makeBatch(data.testImages, idxs, 28);
    const xt = tf.tensor4d(xs, [idxs.length, 28, 28, 1]);
    const logits = model.predict(xt);
    const preds = logits.argMax(1).dataSync();
    for (let i = 0; i < idxs.length; i++) {
      const p = preds[i];
      const label = data.testLabels[idxs[i]];
      perClass[label].total++;
      if (p === label) { correct++; perClass[label].correct++; }
      if (shown < showN) {
        console.log(`  [${shown}] 预测=${p} 真实=${label} ${p === label ? '✓' : '✗'}`);
        shown++;
      }
    }
    xt.dispose(); logits.dispose();
  }
  console.log(`\n测试集准确率: ${correct}/${n} = ${(correct / n * 100).toFixed(2)}%`);
  if (meta && meta.testAcc) console.log(`模型元信息中记录的 testAcc: ${(meta.testAcc * 100).toFixed(2)}%（训练时测得）`);
  console.log('\n分类别准确率:');
  for (let c = 0; c < 10; c++) {
    const s = perClass[c];
    if (s.total > 0) console.log(`  数字 ${c}: ${s.correct}/${s.total} = ${(s.correct / s.total * 100).toFixed(2)}%`);
  }
}

main().catch((err) => {
  console.error('推理失败:', err);
  process.exitCode = 1;
});
