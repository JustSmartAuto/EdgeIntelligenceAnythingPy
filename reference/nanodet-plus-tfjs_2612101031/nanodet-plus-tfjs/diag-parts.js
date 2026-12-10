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
  const s = train[0];
  const decoded = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
  const p = model.apply(xt, { training: false });
  const arr = Array.isArray(p) ? p[0] : p;
  const pred = arr.slice([0,0,0],[1,N,C+regCh]).reshape([1,N,C+regCh]);
  // 构造简单 targets：所有 GT 用静态分配
  const gts = s.boxes.map(b => ({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
  const labels = new Int32Array(N).fill(C);
  const iouScores = new Float32Array(N);
  const bboxTargets = new Float32Array(N*4);
  for (let i=0;i<N;i++){
    const cx=priors[i][0], cy=priors[i][1];
    for (const g of gts){ if(cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2){ labels[i]=g.label; iouScores[i]=0.5; bboxTargets[i*4]=g.x1; bboxTargets[i*4+1]=g.y1; bboxTargets[i*4+2]=g.x2; bboxTargets[i*4+3]=g.y2; break; } }
  }
  const numPos = labels.filter(l=>l<C).length;
  console.log('numPos=', numPos);
  const clsPred = pred.slice([0,0,0],[1,N,C]);
  const predSigmoid = tf.sigmoid(clsPred);
  const ps = await predSigmoid.array();
  // QFL 负样本项（未除 numPos）
  let negSum=0;
  for (let i=0;i<N;i++) if(labels[i]>=C) for(let c=0;c<C;c++){ const pp=ps[0][i][c]; negSum += -Math.log(1-pp+1e-7)*Math.pow(pp,2); }
  console.log('QFL 负样本项(未归一)=', negSum.toFixed(2), ' 除以 numPos 后=', (negSum/Math.max(1,numPos)).toFixed(3));
  // 正样本项
  let posSum=0;
  for (let i=0;i<N;i++) if(labels[i]<C){ const pp=ps[0][i][labels[i]]; const s=iouScores[i]; posSum += -(s*Math.log(pp+1e-7)+(1-s)*Math.log(1-pp+1e-7))*Math.pow(Math.abs(s-pp),2); }
  console.log('QFL 正样本项(未归一)=', posSum.toFixed(2), ' 除以 numPos 后=', (posSum/Math.max(1,numPos)).toFixed(3));
  console.log('正样本平均预测分数=', (()=>{let s=0,n=0;for(let i=0;i<N;i++)if(labels[i]<C){s+=ps[0][i][labels[i]];n++;}return (s/n).toFixed(3);})());
  console.log('负样本平均预测分数=', (()=>{let s=0,n=0;for(let i=0;i<N;i++)if(labels[i]>=C){for(let c=0;c<C;c++){s+=ps[0][i][c];n++;}}return (s/n).toFixed(3);})());
})();
