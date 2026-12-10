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
  const { train, test } = listSamples(config);
  const scoreOf = async (s) => {
    const decoded = decodeImage(s.filePath);
    const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
    const p = model.predict(xt);
    const arr = Array.isArray(p) ? p[0] : p;
    const a = await arr.array();
    const N = a[0].length, C = 4;
    let mx = 0, sum = 0;
    for (let i=0;i<N;i++) for (let c=0;c<C;c++){ const v = 1/(1+Math.exp(-a[0][i][c])); if(v>mx)mx=v; sum+=v; }
    xt.dispose(); arr.dispose();
    return {mx, mean: sum/(N*C)};
  };
  let trMx = 0, trMean = 0;
  for (const s of train.slice(0,6)) { const r = await scoreOf(s); trMx+=r.mx; trMean+=r.mean; }
  let teMx = 0, teMean = 0;
  for (const s of test) { const r = await scoreOf(s); teMx+=r.mx; teMean+=r.mean; }
  console.log(`训练集(前6张): 平均 maxScore=${(trMx/6).toFixed(4)} 平均 meanScore=${(trMean/6).toFixed(4)}`);
  console.log(`测试集(5张):   平均 maxScore=${(teMx/5).toFixed(4)} 平均 meanScore=${(teMean/5).toFixed(4)}`);
})();
