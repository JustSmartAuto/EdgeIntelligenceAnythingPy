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
        out[i + c] = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const outs = [];
  for (const f of ['img_00001.jpg','img_00004.jpg']) {
    const decoded = decodeImage(path.join(config.testDir, f));
    const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
    const p = model.predict(xt);
    const a = await p.array();
    outs.push(a[0]);
    xt.dispose(); p.dispose();
  }
  // 计算两图输出的差异
  let maxd=0, sumd=0, n=0;
  for (let i=0;i<outs[0].length;i++) for (let c=0;c<36;c++){
    const d=Math.abs(outs[0][i][c]-outs[1][i][c]);
    if(d>maxd)maxd=d; sumd+=d; n++;
  }
  console.log('训练后模型: 两图输出 maxDiff=', maxd.toFixed(6), 'meanDiff=', (sumd/n).toFixed(6));
  console.log('输出值域: img1[', Math.min(...outs[0].flat()).toFixed(3), ',', Math.max(...outs[0].flat()).toFixed(3), ']');
})();
