const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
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
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, regMax = 7, regCh = 32, size = config.inputSize;
  // 取一张训练图
  const s = train[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const p = model.apply(xt, { training: false });
  const arr = Array.isArray(p) ? p[0] : p;
  const a = await arr.array();
  const pred = a[0]; // [N,36]
  // 统计 cls logits
  let mn=1e9,mx=-1e9,sum=0;
  for (let i=0;i<N;i++) for (let c=0;c<C;c++){ const v=pred[i][c]; if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; }
  console.log(`cls logits: min=${mn.toFixed(2)} max=${mx.toFixed(2)} mean=${(sum/(N*C)).toFixed(3)}`);
  // 统计 reg softmax 平均
  const reg = [];
  for (let i=0;i<N;i++) reg.push(pred[i].slice(C));
  let rsum=0; for (const r of reg) for (const v of r) rsum+=Math.abs(v);
  console.log('reg 值平均|v|:', (rsum/(N*regCh)).toFixed(4));
  // GT
  console.log('GT boxes:', s.boxes.length, s.boxes.slice(0,2).map(b=>({label:b.label,cx:b.cx.toFixed(3),cy:b.cy.toFixed(3),w:b.w.toFixed(3),h:b.h.toFixed(3)})));
})();
