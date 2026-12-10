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
function computeIoU(a,b){const ix1=Math.max(a[0],b[0]),iy1=Math.max(a[1],b[1]),ix2=Math.min(a[2],b[2]),iy2=Math.min(a[3],b[3]);const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1);const inter=iw*ih;const aa=Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1]),ab=Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1]);const u=aa+ab-inter;return u>0?inter/u:0;}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { train } = listSamples(config);
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, regMax = 7, size = config.inputSize;
  const s = train[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const p = model.predict(xt);
  const arr = Array.isArray(p) ? p[0] : p;
  const a = await arr.array();
  // 解码预测框
  const predBoxes = [];
  for (let i=0;i<N;i++){
    const reg = a[0][i].slice(C);
    const dis = [];
    for (let k=0;k<4;k++){
      const seg = reg.slice(k*(regMax+1), (k+1)*(regMax+1));
      const mx = Math.max(...seg);
      let sum=0, val=0;
      for(let d=0;d<=regMax;d++){ const e=Math.exp(seg[d]-mx); sum+=e; val+=e*d; }
      dis.push(val/sum * priors[i][2]);
    }
    predBoxes.push([priors[i][0]-dis[0], priors[i][1]-dis[1], priors[i][0]+dis[2], priors[i][1]+dis[3]]);
  }
  const gts = s.boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
  // 每个 GT 的最佳预测框 IoU
  for (const g of gts){
    let best=0, bi=0;
    for (let i=0;i<N;i++){ const v=computeIoU(predBoxes[i],[g.x1,g.y1,g.x2,g.y2]); if(v>best){best=v;bi=i;} }
    console.log(`GT类${g.label}: 最佳预测框IoU=${best.toFixed(3)} (prior=${bi}, stride=${priors[bi][2]})`);
  }
  // 预测框尺寸分布
  const ws = predBoxes.map(b=>b[2]-b[0]), hs = predBoxes.map(b=>b[3]-b[1]);
  console.log('预测框宽: 中位=', ws.sort((a,b)=>a-b)[Math.floor(N/2)].toFixed(1), '最大=', Math.max(...ws).toFixed(1));
  console.log('GT框宽(416):', gts.map(g=>(g.x2-g.x1).toFixed(0)).join(','));
})();
