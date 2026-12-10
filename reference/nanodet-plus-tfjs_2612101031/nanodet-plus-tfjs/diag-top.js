const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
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
  const { test } = listSamples(config);
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, regMax = 7, regCh = 32, size = config.inputSize;
  const s = test[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const pred = model.predict(xt);
  const arr = Array.isArray(pred) ? pred[0] : pred;
  const a = await arr.array();
  // 找每个类别分数最高的 prior
  const top = [];
  for (let c=0;c<C;c++){
    let best=-1, bi=0;
    for (let i=0;i<N;i++){ const sc=1/(1+Math.exp(-a[0][i][c])); if(sc>best){best=sc;bi=i;} }
    top.push({c, i:bi, score:best});
  }
  console.log('GT:', s.boxes.map(b=>({label:b.label, cx:b.cx.toFixed(3), cy:b.cy.toFixed(3)})));
  for (const t of top) {
    const p = priors[t.i];
    const cx = (p[0]+p[2]/2)/size, cy=(p[1]+p[2]/2)/size;
    console.log(`类${t.c} 最高分=${t.score.toFixed(3)} prior=${t.i} 位置=(${cx.toFixed(3)},${cy.toFixed(3)})`);
  }
})();
