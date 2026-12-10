const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
const { fileSystemHandler } = require('./src/io');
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
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { train, test } = listSamples(config);
  const priors = buildCenterPriors(config);
  const N=priors.length, C=4, size=416;
  for (const [tag, list] of [['train', train], ['test', test]]) {
    for (const s of list.slice(0,3)) {
      const d=decodeImage(s.filePath);
      const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
      const p=model.predict(xt);
      const a=await (Array.isArray(p)?p[0]:p).array();
      const all=[]; for(let i=0;i<N;i++) for(let c=0;c<C;c++) all.push(1/(1+Math.exp(-a[0][i][c])));
      all.sort((x,y)=>x-y);
      const q=(f)=>all[Math.floor(f*(all.length-1))].toFixed(4);
      // 每个类的最大分数
      const maxPerCls=[]; for(let c=0;c<C;c++){let m=0;for(let i=0;i<N;i++){const v=1/(1+Math.exp(-a[0][i][c]));if(v>m)m=v;}maxPerCls.push(m.toFixed(3));}
      console.log(`${tag}/${s.stem}: min=${all[0].toFixed(4)} p50=${q(0.5)} p90=${q(0.9)} p99=${q(0.99)} max=${all[all.length-1].toFixed(4)} 各类max=[${maxPerCls.join(',')}]`);
    }
  }
})();
