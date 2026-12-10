const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
const { fileSystemHandler } = require('./src/io');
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
  const init = buildNanoDetPlus(config, { forTraining: false }).model;
  const files = ['img_00001.jpg','img_00004.jpg'];
  const outs = [];
  for (const f of files) {
    const decoded = decodeImage(path.join(config.testDir, f));
    const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
    const p = init.predict(xt);
    const a = await p.array();
    outs.push(a[0][0]);
    xt.dispose(); p.dispose();
  }
  console.log('初始模型 prior0 img1:', outs[0].slice(0,6).map(v=>v.toFixed(4)).join(','));
  console.log('初始模型 prior0 img4:', outs[1].slice(0,6).map(v=>v.toFixed(4)).join(','));
  let d=0; for (let i=0;i<outs[0].length;i++) d=Math.max(d,Math.abs(outs[0][i]-outs[1][i]));
  console.log('初始模型两图 prior0 最大差:', d.toFixed(6));
})();
