const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors, multiclassNms } = require('./src/detectUtil');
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
  // 解码所有框
  const scores = [], boxes = [];
  for (let i=0;i<N;i++){
    const sc = []; for(let c=0;c<C;c++) sc.push(1/(1+Math.exp(-a[0][i][c])));
    scores.push(sc);
    // 解码框
    const reg = a[0][i].slice(C);
    const dis = [];
    for (let k=0;k<4;k++){
      const seg = reg.slice(k*(regMax+1), (k+1)*(regMax+1));
      const mx = Math.max(...seg);
      let sum=0, val=0;
      for(let d=0;d<=regMax;d++){ const e=Math.exp(seg[d]-mx); sum+=e; val+=e*d; }
      dis.push(val/sum * priors[i][2]);
    }
    boxes.push([priors[i][0]-dis[0], priors[i][1]-dis[1], priors[i][0]+dis[2], priors[i][1]+dis[3]]);
  }
  for (const thr of [0.05, 0.1, 0.15]) {
    const res = multiclassNms(boxes, scores, C, thr, 0.6, 100);
    console.log(`\n阈值=${thr}: 检出 ${res.length} 个`);
    for (const r of res.slice(0,8)) console.log(`  类${r.label} 分数=${r.score.toFixed(3)} 框=[${r.box.map(v=>v.toFixed(0)).join(',')}]`);
  }
  console.log('\nGT(像素):', s.boxes.map(b=>{const x1=(b.cx-b.w/2)*decoded.width,y1=(b.cy-b.h/2)*decoded.height,x2=(b.cx+b.w/2)*decoded.width,y2=(b.cy+b.h/2)*decoded.height;return `类${b.label} [${x1.toFixed(0)},${y1.toFixed(0)},${x2.toFixed(0)},${y2.toFixed(0)}]`;}).join('  '));
})();
