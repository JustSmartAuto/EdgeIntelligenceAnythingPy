const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
const { buildNanoDetPlus } = require('./src/nanodet');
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
        out[i + c] = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const m = buildNanoDetPlus(config, { forTraining: false }).model;
  const decoded = decodeImage(path.join(config.testDir, 'img_00001.jpg'));
  const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
  let y = xt;
  const skip = new Set(['ZeroPadding2D','LeakyReLU','MaxPooling2D','ChannelShuffle','FlattenSpatial','Concatenate','InputLayer']);
  for (let i = 0; i < m.layers.length; i++) {
    const L = m.layers[i];
    try { y = L.apply(y); } catch(e) { console.log(`L${i} ${L.name} 跳过(${e.message})`); continue; }
    const cls = L.getClassName();
    if (skip.has(cls)) continue;
    const d = y.dataSync();
    let mn=1e9,mx=-1e9,sum=0,nan=0;
    for (const v of d){ if(Number.isNaN(v)){nan++;continue;} if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; }
    if (i < 14 || i > m.layers.length - 10 || nan>0) {
      console.log(`L${i} ${L.name}(${cls}) [${y.shape}] min=${mn.toFixed(2)} max=${mx.toFixed(2)} mean=${(sum/d.length).toFixed(4)} nan=${nan}`);
    }
    if (nan>0) break;
  }
})();
