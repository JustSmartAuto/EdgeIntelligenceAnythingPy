const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
function preprocess(decoded, size, norm) {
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
        let v = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy;
        if (norm) v = (v - 128) / 128;
        out[i + c] = v;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  for (const norm of [false, true]) {
    const outs = [];
    for (const f of ['img_00001.jpg','img_00004.jpg']) {
      const decoded = decodeImage(path.join(config.testDir, f));
      const xt = tf.tensor4d(preprocess(decoded, config.inputSize, norm), [1, config.inputSize, config.inputSize, 3]);
      const p = model.predict(xt);
      const a = await p.array();
      outs.push(a[0]);
      xt.dispose(); p.dispose();
    }
    const C = 4, N = outs[0].length;
    let mx = 0, sum = 0;
    const cls = [];
    for (let i=0;i<N;i++) for (let c=0;c<C;c++){
      const s = 1/(1+Math.exp(-outs[0][i][c]));
      cls.push(s); if (s>mx) mx=s; sum+=s;
    }
    let maxd=0; for (let i=0;i<N*36;i++){ const d=Math.abs(outs[0][Math.floor(i/36)][i%36]-outs[1][Math.floor(i/36)][i%36]); if(d>maxd)maxd=d; }
    console.log(`归一化=${norm}: 最大分数=${mx.toFixed(4)} 平均分数=${(sum/(N*C)).toFixed(4)} 两图maxDiff=${maxd.toFixed(4)}`);
  }
})();
