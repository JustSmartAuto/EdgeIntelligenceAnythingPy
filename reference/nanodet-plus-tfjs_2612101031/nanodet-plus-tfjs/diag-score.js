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
  const { train } = listSamples(config);
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, regMax = 7, size = 416;
  const s = train[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const p = model.predict(xt);
  const a = await (Array.isArray(p)?p[0]:p).array();
  const gts = s.boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
  // 对每个 GT，统计其候选层先验的「正确类分数」和「预测框IoU」
  for (const g of gts) {
    const gw=g.x2-g.x1, gh=g.y2-g.y1;
    const valid=[];
    for (let i=0;i<N;i++){
      const st=priors[i][2];
      if (st > Math.max(gw,gh)*2.0) continue;
      const cx=priors[i][0], cy=priors[i][1];
      if (cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2) continue;
      const dl=(cx-g.x1)/st, dt=(cy-g.y1)/st, dr=(g.x2-cx)/st, db=(g.y2-cy)/st;
      if (Math.max(dl,dt,dr,db)>regMax) continue;
      valid.push(i);
    }
    let scoreSum=0, iouSum=0;
    for (const i of valid) {
      scoreSum += 1/(1+Math.exp(-a[0][i][g.label]));
      const reg = a[0][i].slice(C);
      const dis=[];
      for (let k=0;k<4;k++){
        const seg=reg.slice(k*(regMax+1),(k+1)*(regMax+1));
        const mx=Math.max(...seg); let sum=0,val=0;
        for(let d=0;d<=regMax;d++){const e=Math.exp(seg[d]-mx);sum+=e;val+=e*d;}
        dis.push(val/sum*priors[i][2]);
      }
      const pb=[priors[i][0]-dis[0],priors[i][1]-dis[1],priors[i][0]+dis[2],priors[i][1]+dis[3]];
      const ix1=Math.max(pb[0],g.x1),iy1=Math.max(pb[1],g.y1),ix2=Math.min(pb[2],g.x2),iy2=Math.min(pb[3],g.y2);
      const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1),inter=iw*ih;
      const aa=Math.max(0,pb[2]-pb[0])*Math.max(0,pb[3]-pb[1]),ab=Math.max(0,g.x2-g.x1)*Math.max(0,g.y2-g.y1);
      const u=aa+ab-inter; iouSum += u>0?inter/u:0;
    }
    console.log(`类${g.label}: 候选${valid.length} 正确类平均分数=${(scoreSum/valid.length).toFixed(4)} 预测框平均IoU=${(iouSum/valid.length).toFixed(4)}`);
  }
  // 背景平均分数
  let bgSum=0,bgN=0;
  for (let i=0;i<N;i++){
    const cx=priors[i][0], cy=priors[i][1];
    const inGt = gts.some(g=>cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2);
    if(!inGt) for(let c=0;c<C;c++){bgSum+=1/(1+Math.exp(-a[0][i][c]));bgN++;}
  }
  console.log('背景平均分数=', (bgSum/bgN).toFixed(4));
})();
