const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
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
  const { train } = listSamples(config);
  const size=416;
  const layerNames=['backbone/conv1/act','backbone/maxpool','backbone/stage2/block0/cat','backbone/stage2/block3/cat','backbone/stage3/block7/cat','backbone/stage4/block3/cat','fpn/reduce0/act','fpn/td0/add','fpn/bu0/add','fpn/extraAdd0','head/cls0_conv1/pwact','head/cls0/pred'];
  const subs=layerNames.map(nm=>{
    const l=model.layers.find(x=>x.name===nm);
    return l? tf.model({inputs:model.inputs, outputs:l.output}) : null;
  });
  const results={};
  for (const s of train.slice(0,2)) {
    const d=decodeImage(s.filePath);
    const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
    for (let k=0;k<layerNames.length;k++){
      const nm=layerNames[k], sub=subs[k];
      if(!sub){ results[nm]=results[nm]||[]; results[nm].push(null); continue; }
      const o=sub.predict(xt);
      const a=await o.data();
      results[nm]=results[nm]||[];
      results[nm].push(Array.from(a.slice(0,4)).map(v=>v.toFixed(4)));
      o.dispose();
    }
    xt.dispose();
  }
  for (const [k,v] of Object.entries(results)) {
    if(!v[0]||!v[1]){ console.log(`${k}: 缺`); continue; }
    let diff=0; for(let i=0;i<4;i++) diff+=Math.abs(v[0][i]-v[1][i]);
    console.log(`${k}: 图1=[${v[0]}] 图2=[${v[1]}] 前4差=${diff.toFixed(4)}`);
  }
})();
