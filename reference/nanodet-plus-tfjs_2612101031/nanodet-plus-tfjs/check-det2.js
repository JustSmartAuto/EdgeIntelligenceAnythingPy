const tf = require('@tensorflow/tfjs');
const path = require('path');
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
        const p00 = data[(sy0*sw+sx0)*4+c], p10 = data[(sy0*sw+sx1)*4+c];
        const p01 = data[(sy1*sw+sx0)*4+c], p11 = data[(sy1*sw+sx1)*4+c];
        out[i+c] = ((p00*(1-wx)+p10*wx)*(1-wy)+(p01*(1-wx)+p11*wx)*wy-128)/128;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { test, train } = listSamples(config);
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, regMax = 7, size = 416;
  const evalOne = async (s) => {
    const decoded = decodeImage(s.filePath);
    const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
    const p = model.predict(xt);
    const a = await (Array.isArray(p)?p[0]:p).array();
    const scores = [], boxes = [];
    for (let i=0;i<N;i++){
      scores.push(a[0][i].slice(0,C).map(v=>1/(1+Math.exp(-v))));
      const reg = a[0][i].slice(C);
      const dis = [];
      for (let k=0;k<4;k++){
        const seg = reg.slice(k*(regMax+1),(k+1)*(regMax+1));
        const mx = Math.max(...seg); let sum=0,val=0;
        for(let d=0;d<=regMax;d++){const e=Math.exp(seg[d]-mx);sum+=e;val+=e*d;}
        dis.push(val/sum*priors[i][2]);
      }
      boxes.push([priors[i][0]-dis[0],priors[i][1]-dis[1],priors[i][0]+dis[2],priors[i][1]+dis[3]]);
    }
    xt.dispose();
    const res = multiclassNms(boxes, scores, C, 0.05, 0.45, 50);
    const gts = s.boxes.map(b=>({label:b.label, box:[(b.cx-b.w/2)*decoded.width,(b.cy-b.h/2)*decoded.height,(b.cx+b.w/2)*decoded.width,(b.cy+b.h/2)*decoded.height]}));
    let hit=0; const ious=[];
    for (const g of gts) {
      let best=0;
      for (const r of res) {
        if (r.label!==g.label) continue;
        const b=r.box.map(v=>v*decoded.width/size);
        const ix1=Math.max(b[0],g.box[0]),iy1=Math.max(b[1],g.box[1]),ix2=Math.min(b[2],g.box[2]),iy2=Math.min(b[3],g.box[3]);
        const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1),inter=iw*ih;
        const aa=Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1]),ab=Math.max(0,g.box[2]-g.box[0])*Math.max(0,g.box[3]-g.box[1]);
        const u=aa+ab-inter; const iou=u>0?inter/u:0;
        if(iou>best)best=iou;
      }
      ious.push(best);
      if (best>=0.5) hit++;
    }
    let mx=0; for (const sc of scores) for (const v of sc) if(v>mx) mx=v;
    return { n: res.length, hit, total: gts.length, ious, maxScore: mx };
  };
  console.log('=== 训练集 ===');
  for (const s of train.slice(0,3)) { const r = await evalOne(s); console.log(`${s.stem}: 检出${r.n} 命中${r.hit}/${r.total} IoU=[${r.ious.map(v=>v.toFixed(2)).join(',')}] maxScore=${r.maxScore.toFixed(3)}`); }
  console.log('=== 测试集 ===');
  for (const s of test) { const r = await evalOne(s); console.log(`${s.stem}: 检出${r.n} 命中${r.hit}/${r.total} IoU=[${r.ious.map(v=>v.toFixed(2)).join(',')}] maxScore=${r.maxScore.toFixed(3)}`); }
})();
