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
  const decoded = decodeImage(path.join(config.testDir, 'img_00001.jpg'));
  console.log('decoded:', decoded.width, 'x', decoded.height, 'data len=', decoded.data.length, 'expected=', decoded.width*decoded.height*4);
  const pre = preprocess(decoded, config.inputSize);
  let nan=0, mn=1e9, mx=-1e9;
  for (const v of pre){ if(Number.isNaN(v))nan++; if(v<mn)mn=v; if(v>mx)mx=v; }
  console.log('预处理后: NaN个数=', nan, 'min=', mn.toFixed(1), 'max=', mx.toFixed(1));
  const xt = tf.tensor4d(pre, [1, config.inputSize, config.inputSize, 3]);
  const d = xt.dataSync();
  let nan2=0; for (const v of d) if(Number.isNaN(v)) nan2++;
  console.log('tensor4d 后 NaN个数=', nan2, 'shape=', xt.shape);
})();
