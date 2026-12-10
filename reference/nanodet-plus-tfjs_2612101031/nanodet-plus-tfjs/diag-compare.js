const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
const { fileSystemHandler } = require('./src/io');
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const init = buildNanoDetPlus(config, { forTraining: false }).model;
  const trained = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const wi = init.getWeights();
  const wt = trained.getWeights();
  console.log('init weights:', wi.length, 'trained weights:', wt.length);
  let same = 0, diff = 0, maxDiff = 0;
  for (let i = 0; i < Math.min(wi.length, wt.length); i++) {
    const a = wi[i].dataSync(), b = wt[i].dataSync();
    if (a.length !== b.length) { console.log(`shape mismatch ${wi[i].name} vs ${wt[i].name}`); continue; }
    let d = 0;
    for (let j = 0; j < a.length; j++) d = Math.max(d, Math.abs(a[j] - b[j]));
    if (d < 1e-6) same++; else { diff++; maxDiff = Math.max(maxDiff, d); }
    if (d >= 1e-6 && diff <= 25) console.log(`DIFF ${wi[i].name}[${wi[i].shape}] maxDiff=${d.toFixed(5)}`);
  }
  console.log(`\n相同权重: ${same}, 不同权重: ${diff}, 全局最大差: ${maxDiff.toFixed(5)}`);
})();
