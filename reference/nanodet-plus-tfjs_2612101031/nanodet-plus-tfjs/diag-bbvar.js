const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const fy = (y + 0.5) * (sh / size) - 0.5;
    const sy0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const sy1 = Math.max(0, Math.min(sh - 1, sy0 + 1));
    const wy = Math.max(0, Math.min(1, fy - sy0));
    for (let x = 0; x < size; x++) {
      const fx = (x + 0.5) * (sw / size) - 0.5;
      const sx0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const sx1 = Math.max(0, Math.min(sw - 1, sx0 + 1));
      const wx = Math.max(0, Math.min(1, fx - sx0));
      const i = (y * size + x) * 3;
      for (let c = 0; c < 3; c++) {
        const p00 = data[(sy0 * sw + sx0) * 4 + c], p10 = data[(sy0 * sw + sx1) * 4 + c];
        const p01 = data[(sy1 * sw + sx0) * 4 + c], p11 = data[(sy1 * sw + sx1) * 4 + c];
        out[i + c] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy - 128) / 128;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { train } = listSamples(config);
  const names = ['backbone/conv1/act','backbone/stage2/block0/cat','backbone/stage2/block3/cat','backbone/stage3/block7/cat','backbone/stage4/block3/cat'];
  const outs = names.map(n => model.getLayer(n).output);
  const sub = tf.model({ inputs: model.inputs, outputs: outs });
  const results = [];
  for (const idx of [0, 5]) {
    const decoded = decodeImage(train[idx].filePath);
    const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
    const ys = sub.predict(xt);
    const stats = [];
    for (const y of ys) {
      const d = y.dataSync();
      let mn=1e9,mx=-1e9,sum=0;
      for (const v of d){ if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; }
      stats.push({mean: sum/d.length, min: mn, max: mx});
      y.dispose();
    }
    results.push(stats);
    xt.dispose();
  }
  for (let i=0;i<names.length;i++) {
    console.log(`${names[i]}:`);
    console.log(`  图0 mean=${results[0][i].mean.toFixed(5)} min=${results[0][i].min.toFixed(4)} max=${results[0][i].max.toFixed(4)}`);
    console.log(`  图5 mean=${results[1][i].mean.toFixed(5)} min=${results[1][i].min.toFixed(4)} max=${results[1][i].max.toFixed(4)}`);
  }
})();
