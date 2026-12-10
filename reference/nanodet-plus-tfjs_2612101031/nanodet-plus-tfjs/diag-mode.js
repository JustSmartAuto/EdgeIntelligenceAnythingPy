const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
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
  const decoded = decodeImage(path.join(config.testDir, 'img_00001.jpg'));
  const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
  const C = 4, N = 3598;
  for (const training of [true, false]) {
    const p = model.apply(xt, { training });
    const arr = Array.isArray(p) ? p[0] : p;
    const a = await arr.array();
    const cls = a[0].map(row => row.slice(0, C));
    let mx = 0, sum = 0;
    for (const row of cls) for (const v of row) { const s = 1/(1+Math.exp(-v)); if (s>mx) mx=s; sum+=s; }
    console.log(`training=${training}: maxScore=${mx.toFixed(4)} meanScore=${(sum/(N*C)).toFixed(4)}`);
    p.dispose();
  }
})();
