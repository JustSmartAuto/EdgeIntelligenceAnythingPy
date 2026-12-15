// Node CPU 快速冒烟：验证 JEPA 模型构建、一步预训练（含 EMA/SIGReg）、线性探测与导出/加载闭环。
const path = require('path');
process.env.NODE_PATH = path.resolve(__dirname, '..', 'vit-mnist-tfjs_2612111155', 'vit-mnist-tfjs', 'node_modules');
require('module').Module._initPaths();
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const J = require('./src/jepa-model.js');
const { loadSyntheticSet } = require('./src/synthetic');
const { fileSystemHandler } = require('./src/io');

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();
  const m = config.model;
  const online = J.buildEncoder({ ...m, mean: config.mean, std: config.std }, 'encoder');
  const target = J.buildEncoder({ ...m, mean: config.mean, std: config.std }, 'target_encoder');
  J.copyWeights(target, online);
  target.trainable = false;
  const predictor = J.buildPredictor(m);
  console.log('encoder params:', online.countParams(), 'predictor params:', predictor.countParams());

  const data = loadSyntheticSet({ trainPerClass: 8, testPerClass: 2, seed: 42 });
  const B = 16;
  const idxs = data.trainIdx.slice(0, B);
  const n = 28 * 28;
  const xs = new Float32Array(B * n);
  for (let bi = 0; bi < B; bi++) for (let p = 0; p < n; p++) xs[bi * n + p] = data.trainImages[idxs[bi] * n + p] / 255;
  const xt = tf.tensor4d(xs, [B, 28, 28, 1]);
  const mt = xt.clone();
  const patchIdxs = [5, 6, 9, 10];
  const gatherIdx = tf.tensor1d(patchIdxs, 'int32');
  const tgt = tf.tidy(() => tf.gather(target.apply(xt), gatherIdx, 1));
  console.log('tgt shape:', tgt.shape);

  const vars = [...online.trainableWeights, ...predictor.trainableWeights].map((w) => w.val);
  console.log('pretrain vars:', vars.length);
  const proj = J.makeSigregProjection(m.embedDim, 16, 7);
  const opt = tf.train.adam(1e-3);
  const lg = tf.variableGrads(() => {
    const ctx = online.apply(mt, { training: true });
    const pred = tf.gather(predictor.apply(ctx, { training: true }), gatherIdx, 1);
    const mse = pred.sub(tgt).square().mean();
    const reg = J.sigregLoss(ctx.mean(1), proj);
    return mse.add(reg.mul(0.02));
  }, vars);
  console.log('loss:', lg.value.dataSync()[0], 'grads:', Object.keys(lg.grads).length);
  opt.applyGradients(lg.grads);
  J.emaUpdate(target, online, 0.996);
  console.log('EMA ok');

  // 线性探测
  const classifier = J.buildClassifier(online, 10);
  console.log('classifier params (head only expected):', classifier.countParams());
  const probeVars = classifier.trainableWeights.map((w) => w.val);
  console.log('probe vars:', probeVars.length);
  const yt = tf.tensor1d(idxs.map((i) => data.trainLabels[i]), 'int32');
  const lg2 = tf.variableGrads(() => {
    const logits = classifier.apply(xt, { training: true });
    return tf.logSoftmax(logits).mul(tf.oneHot(yt, 10)).sum(1).neg().mean();
  }, probeVars);
  console.log('probe loss:', lg2.value.dataSync()[0], 'grads:', Object.keys(lg2.grads).length);

  // 导出 + 重新加载闭环
  await online.save(fileSystemHandler(config.encoderPath));
  await classifier.save(fileSystemHandler(config.classifierPath));
  const loaded = await tf.loadLayersModel(fileSystemHandler(config.classifierPath));
  const out = loaded.predict(xt);
  console.log('reloaded classifier output shape:', out.shape);
  const enc = await tf.loadLayersModel(fileSystemHandler(config.encoderPath));
  const tokens = enc.predict(xt);
  console.log('reloaded encoder tokens shape:', tokens.shape);
  console.log('SMOKE OK');
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
