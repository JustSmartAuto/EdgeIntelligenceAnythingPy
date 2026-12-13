/*
 * demo/node-demo.js —— Node 端最小可运行示例（需先 npm install @tensorflow/tfjs）
 * 运行：node demo/node-demo.js
 *
 * 用生成的棋盘格图像演示：特征提取 → 匹配 → 相似度 → 模板缓存 → BoVW 训练/分类。
 * 预期：A-A 同图相似度最高，A-B（平移1px）次之，A-C（不同图案）最低；
 *      BoVW 分类应把 A/B 判为 A 类、C 判为 C 类。
 */
const tf = require('@tensorflow/tfjs');
const SiftTFJS = require('../index.js');

/** 生成棋盘格灰度图 [H,W] float32 [0,1] */
function checkerboard(H, W, cell, phaseX, phaseY) {
  const data = new Float32Array(H * W);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    data[y * W + x] = ((Math.floor((x + (phaseX || 0)) / cell) + Math.floor((y + (phaseY || 0)) / cell)) % 2) ? 1.0 : 0.15;
  }
  return tf.tensor2d(data, [H, W]);
}

(async () => {
  try { tf.setBackend('cpu'); } catch (e) {}
  await tf.ready();
  console.log('TF backend:', tf.getBackend());

  const H = 160, W = 160;
  const imgA = checkerboard(H, W, 20);          // 模板
  const imgB = checkerboard(H, W, 20, 1, 0);    // 平移 1px ≈ 同类
  const imgC = checkerboard(H, W, 13, 5, 3);    // 不同图案

  const t0 = Date.now();
  const fa = await SiftTFJS.extractFeatures(imgA, { maxDim: 160, maxKeypoints: 400 });
  const fb = await SiftTFJS.extractFeatures(imgB, { maxDim: 160, maxKeypoints: 400 });
  const fc = await SiftTFJS.extractFeatures(imgC, { maxDim: 160, maxKeypoints: 400 });
  console.log(`特征数 A=${fa.numFeatures} B=${fb.numFeatures} C=${fc.numFeatures}  提取耗时 ${Date.now() - t0}ms`);

  console.log(`相似度 A-A(同图)  = ${SiftTFJS.computeSimilarity(fa, fa).toFixed(4)} (${SiftTFJS.matchPairs(fa, fa).length}对)`);
  console.log(`相似度 A-B(平移1) = ${SiftTFJS.computeSimilarity(fa, fb).toFixed(4)} (${SiftTFJS.matchPairs(fa, fb).length}对)`);
  console.log(`相似度 A-C(不同)  = ${SiftTFJS.computeSimilarity(fa, fc).toFixed(4)} (${SiftTFJS.matchPairs(fa, fc).length}对)`);

  const ev = new SiftTFJS.ImageSimilarityEvaluator();
  ev.preloadTemplate('OK', fa);
  console.log(`模板[OK]=A  →  B 评分=${ev.evaluate(fb, 'OK').toFixed(4)}  C 评分=${ev.evaluate(fc, 'OK').toFixed(4)}`);

  const samples = [
    { label: 'A', features: fa },
    { label: 'A', features: fb },
    { label: 'C', features: fc }
  ];
  console.log('训练 BoVW 分类器（K=16, iters=30）...');
  const clf = await SiftTFJS.trainClassifier(samples, { vocabSize: 16, iters: 30 });
  for (const [name, f] of [['A', fa], ['B', fb], ['C', fc]]) {
    const p = SiftTFJS.classify(f, clf);
    const sc = Object.entries(p.scores).map(([k, v]) => `${k}=${v.toFixed(3)}`).join(' ');
    console.log(`预测图像 ${name} → ${p.label}  (${sc})`);
  }

  imgA.dispose(); imgB.dispose(); imgC.dispose();
  console.log('done');
})().catch(e => { console.error(e); process.exit(1); });
