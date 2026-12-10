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
  const N = priors.length, C = 4, size = config.inputSize;
  const s = train[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const p = model.predict(xt);
  const arr = Array.isArray(p) ? p[0] : p;
  const a = await arr.array();
  const gts = s.boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
  // 对每个 GT，找中心落在其内的先验，统计其 label 通道的平均分数
  for (const g of gts) {
    let sum=0, n=0, sumOther=0;
    for (let i=0;i<N;i++){
      const cx=priors[i][0], cy=priors[i][1];
      if (cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2){
        const sc = 1/(1+Math.exp(-a[0][i][g.label]));
        sum+=sc; n++;
        for(let c=0;c<C;c++) if(c!==g.label) sumOther+=1/(1+Math.exp(-a[0][i][c]));
      }
    }
    console.log(`GT类${g.label}: 覆盖${n}个先验, 正确类平均分数=${(sum/n).toFixed(4)}, 其他类平均=${(sumOther/(n*3)).toFixed(4)}`);
  }
  // 全图背景平均
  let bgSum=0, bgN=0;
  for (let i=0;i<N;i++){
    const cx=priors[i][0], cy=priors[i][1];
    const inAny = gts.some(g=>cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2);
    if(!inAny){ for(let c=0;c<C;c++) bgSum+=1/(1+Math.exp(-a[0][i][c])); bgN++; }
  }
  console.log(`背景先验平均分数=${(bgSum/(bgN*C)).toFixed(4)} (${bgN}个)`);
})();
