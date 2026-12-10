const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
const { buildNanoDetPlus } = require('./src/nanodet');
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
  const { model } = buildNanoDetPlus(config, { forTraining: false });
  const { train } = listSamples(config);
  const d = decodeImage(train[0].filePath);
  const xt = tf.tensor4d(preprocess(d, 416), [1, 416, 416, 3]);
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, size = 416;
  const gts = train[0].boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
  const labels = new Int32Array(N).fill(C);
  for (let i=0;i<N;i++){
    const cx=priors[i][0], cy=priors[i][1];
    for (const g of gts){ if(cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2){ labels[i]=g.label; break; } }
  }
  const opt = tf.train.adam(0.01);
  for (let step=0; step<30; step++){
    const lg = tf.variableGrads(() => {
      const preds = model.apply(xt, { training: true });
      const p = preds.slice([0,0,0],[1,N,C]).reshape([1,N,C]);
      const ps = tf.sigmoid(p);
      const labelsT = tf.tensor2d(labels,[1,N],'int32');
      const posMask = tf.cast(tf.less(labelsT,C),'float32');
      const onehot = tf.oneHot(labelsT,C).cast('float32');
      // 目标：正样本通道 0.6，其他 0
      const target = tf.where(tf.cast(posMask,'bool'), tf.scalar(0.6), tf.scalar(0.0));
      const targetT = target.reshape([1,N,1]).mul(onehot); // 仅正样本标签通道 0.6
      const eps=1e-7;
      const bce = ps.mul(tf.log(ps.add(eps))).add(tf.sub(1,ps).mul(tf.log(tf.sub(1,ps).add(eps)))).neg();
      const loss = bce.mul(targetT.add(tf.sub(1,posMask).reshape([1,N,1]))).mean();
      return loss;
    });
    opt.applyGradients(lg.grads);
    lg.gradsSavedForBackward && lg.gradsSavedForBackward.forEach(t=>t.dispose());
    if (step%6===0) {
      const p = model.apply(xt, { training: false });
      const a = await (Array.isArray(p)?p[0]:p).array();
      let posSum=0,posN=0,bgSum=0,bgN=0;
      for (let i=0;i<N;i++){
        const cx=priors[i][0], cy=priors[i][1];
        let inGt=false;
        for (const g of gts) if(cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2){posSum+=1/(1+Math.exp(-a[0][i][g.label]));posN++;inGt=true;break;}
        if(!inGt) for(let c=0;c<C;c++){bgSum+=1/(1+Math.exp(-a[0][i][c]));bgN++;}
      }
      console.log(`step ${step}: GT位置分数=${(posSum/posN).toFixed(4)} 背景=${(bgSum/bgN).toFixed(4)}`);
      p.dispose();
    }
  }
})();
