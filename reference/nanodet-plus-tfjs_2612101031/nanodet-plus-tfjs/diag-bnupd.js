const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');
function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size*size*3);
  for (let y=0;y<size;y++){
    const fy=(y+0.5)*(sh/size)-0.5;
    const sy0=Math.max(0,Math.min(sh-1,Math.floor(fy))), sy1=Math.max(0,Math.min(sh-1,sy0+1));
    const wy=Math.max(0,Math.min(1,fy-sy0));
    for (let x=0;x<size;x++){
      const fx=(x+0.5)*(sw/size)-0.5;
      const sx0=Math.max(0,Math.min(sw-1,Math.floor(fx))), sx1=Math.max(0,Math.min(sw-1,sx0+1));
      const wx=Math.max(0,Math.min(1,fx-sx0));
      const i=(y*size+x)*3;
      for (let c=0;c<3;c++){
        const p00=data[(sy0*sw+sx0)*4+c], p10=data[(sy0*sw+sx1)*4+c];
        const p01=data[(sy1*sw+sx0)*4+c], p11=data[(sy1*sw+sx1)*4+c];
        out[i+c]=((p00*(1-wx)+p10*wx)*(1-wy)+(p01*(1-wx)+p11*wx)*wy-128)/128;
      }
    }
  }
  return out;
}
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining:false });
  const { train } = listSamples(config);
  const size=416;
  const d=decodeImage(train[0].filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  const bn=model.layers.find(l=>l.name==='backbone/conv1/bn');
  const before=bn.getWeights().map(w=>Array.from(w.dataSync()));
  // 做一次 training:true 前向 + variableGrads
  tf.variableGrads(()=>{ const p=model.apply(xt,{training:true}); return tf.sum(Array.isArray(p)?p[0]:p); });
  const after=bn.getWeights().map(w=>Array.from(w.dataSync()));
  for(let i=0;i<before.length;i++){
    let diff=0; for(let j=0;j<before[i].length;j++) diff+=Math.abs(before[i][j]-after[i][j]);
    console.log(`权重${i} (${['gamma','beta','moving_mean','moving_variance'][i]}): 总变化=${diff.toFixed(6)}`);
  }
})();
