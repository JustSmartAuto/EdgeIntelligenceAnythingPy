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
  const N = priors.length, C = 4, regMax = 7, size = config.inputSize;
  const s = train[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const p = model.predict(xt);
  const arr = Array.isArray(p) ? p[0] : p;
  const a = await arr.array();
  const pred = a[0];
  // 构造 targets（用动态分配逻辑：预测框与GT IoU）
  const gts = s.boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
  const predBoxes = [];
  for (let i=0;i<N;i++){
    const reg = pred[i].slice(C);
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
  const labels = new Int32Array(N).fill(C);
  const iouScores = new Float32Array(N);
  const bboxTargets = new Float32Array(N*4);
  for (let g=0; g<gts.length; g++){
    const gt = gts[g];
    const ious = predBoxes.map(pb => { const ix1=Math.max(pb[0],gt.x1),iy1=Math.max(pb[1],gt.y1),ix2=Math.min(pb[2],gt.x2),iy2=Math.min(pb[3],gt.y2); const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1); const inter=iw*ih; const aa=Math.max(0,pb[2]-pb[0])*Math.max(0,pb[3]-pb[1]),ab=Math.max(0,gt.x2-gt.x1)*Math.max(0,gt.y2-gt.y1); const u=aa+ab-inter; return u>0?inter/u:0; });
    const order = ious.map((v,i)=>({i,v})).sort((x,y)=>y.v-x.v).slice(0, 5);
    for (const o of order){ if(o.v<0.1) continue; labels[o.i]=gt.label; iouScores[o.i]=o.v; bboxTargets[o.i*4]=gt.x1; bboxTargets[o.i*4+1]=gt.y1; bboxTargets[o.i*4+2]=gt.x2; bboxTargets[o.i*4+3]=gt.y2; }
  }
  const numPos = labels.filter(l=>l<C).length;
  console.log('numPos=', numPos);
  // QFL 分项
  let neg=0, pos=0;
  for (let i=0;i<N;i++){
    const sc = []; for(let c=0;c<C;c++) sc.push(1/(1+Math.exp(-pred[i][c])));
    if (labels[i]>=C) { for(let c=0;c<C;c++) neg += -Math.log(1-sc[c]+1e-7)*Math.pow(sc[c],2); }
    else {
      const pp = sc[labels[i]]; const s = iouScores[i];
      pos += -(s*Math.log(pp+1e-7)+(1-s)*Math.log(1-pp+1e-7))*Math.pow(Math.abs(s-pp),2);
    }
  }
  console.log('QFL 负样本项=', neg.toFixed(3), ' 除以 numPos=', (neg/numPos).toFixed(4));
  console.log('QFL 正样本项=', pos.toFixed(3), ' 除以 numPos=', (pos/numPos).toFixed(4));
  console.log('正样本平均预测分数=', (()=>{let s=0,n=0;for(let i=0;i<N;i++)if(labels[i]<C){s+=1/(1+Math.exp(-pred[i][labels[i]]));n++;}return (s/n).toFixed(4);})());
  console.log('正样本平均IoU=', (()=>{let s=0,n=0;for(let i=0;i<N;i++)if(labels[i]<C){s+=iouScores[i];n++;}return (s/n).toFixed(4);})());
})();
