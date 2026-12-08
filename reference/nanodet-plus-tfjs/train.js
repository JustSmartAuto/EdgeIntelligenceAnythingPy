// 训练入口：使用 2806-P1-织带缺陷 数据集，在 TF.js 中训练 OK/NG 分类器
const process = require('process');
const tf = require('@tensorflow/tfjs');
const { config, ROOT } = require('./config');
const { listSamples, splitSamples, shuffleSamples, samplesToTensors } = require('./src/dataset');
const { buildModel } = require('./src/model');
const { fileSystemHandler } = require('./src/io');

function log(...args) {
  console.log(new Date().toISOString(), ...args);
}

function argValue(name, fallback) {
  const idx = process.argv.indexOf(`--${name}`);
  return idx !== -1 && process.argv[idx + 1] ? Number(process.argv[idx + 1]) : fallback;
}

async function main() {
  log('NanoDet-Plus TF.js 复刻版 - 训练开始');
  config.epochs = argValue('epochs', config.epochs);
  config.batchSize = argValue('batch', config.batchSize);

  await tf.setBackend('cpu');
  await tf.ready();
  log('TFJS 版本:', tf.version_core, '后端:', tf.getBackend());

  const samples = listSamples(config);
  const { train, val } = splitSamples(samples, config.validationSplit, config.seed);
  log('样本总数:', samples.length, '训练集:', train.length, '验证集:', val.length);

  const counts = train.reduce((acc, s) => { acc[s.label] += 1; return acc; }, { 0: 0, 1: 0 });
  const classWeight = {
    0: train.length / (2 * Math.max(1, counts[0])),
    1: train.length / (2 * Math.max(1, counts[1])),
  };
  log('类别数量:', counts, '类别权重:', classWeight);

  const model = buildModel(config);
  model.summary();

  const handler = fileSystemHandler(config.modelPath);
  let bestAccuracy = -1;
  let bestValLoss = Infinity;
  for (let epoch = 1; epoch <= config.epochs; epoch++) {
    // 每轮重新抽样，保证增强随机性
    const shuffled = shuffleSamples(train, config.seed + epoch);
    let totalLoss = 0;
    let batches = 0;
    for (let i = 0; i < shuffled.length; i += config.batchSize) {
      const batch = shuffled.slice(i, i + config.batchSize);
      const { xs, ys } = samplesToTensors(batch, config, config.augment, config.seed + epoch * 1000 + i);
      const weights = tf.tensor1d(Array.from(ys.dataSync(), (y) => classWeight[y]));
      const result = await model.trainOnBatch(xs, ys, weights);
      xs.dispose();
      ys.dispose();
      weights.dispose();
      totalLoss += Number(result[0]);
      batches += 1;
    }

    const { xs: vx, ys: vy } = samplesToTensors(val, config, null, config.seed);
    const pred = model.predict(vx);
    const scores = pred.dataSync();
    const labels = vy.dataSync();
    let lossSum = 0;
    let correct = 0;
    for (let i = 0; i < labels.length; i++) {
      const p = Math.max(1e-7, Math.min(1 - 1e-7, scores[i]));
      lossSum += -(labels[i] * Math.log(p) + (1 - labels[i]) * Math.log(1 - p));
      if ((p >= 0.5 ? 1 : 0) === labels[i]) correct++;
    }
    const valLoss = lossSum / labels.length;
    const valAccuracy = correct / labels.length;
    pred.dispose();
    vx.dispose();
    vy.dispose();
    if (valAccuracy > bestAccuracy || (valAccuracy === bestAccuracy && valLoss < bestValLoss)) {
      bestAccuracy = valAccuracy;
      bestValLoss = valLoss;
      await model.save(handler, { includeOptimizer: false });
      log(`已保存最佳模型 (valLoss=${valLoss.toFixed(4)}, valAcc=${(valAccuracy * 100).toFixed(1)}%)`);
    }

    log(
      `Epoch ${epoch}/${config.epochs}`,
      `loss=${(totalLoss / batches).toFixed(4)}`,
      `valLoss=${valLoss.toFixed(4)}`,
      `valAcc=${(valAccuracy * 100).toFixed(1)}%`,
    );
  }

  log('最终模型:', config.modelPath);
  log('最佳验证损失:', bestValLoss.toFixed(4), '最佳验证准确率:', `${(bestAccuracy * 100).toFixed(1)}%`);
}

main().catch((err) => {
  console.error('训练失败:', err);
  process.exitCode = 1;
});
