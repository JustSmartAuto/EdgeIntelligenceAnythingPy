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
  const d=decodeImage(train[0].filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  // 检查 b1dw/dwnorm 的 BN 统计量
  const bn=model.layers.find(l=>l.name==='backbone/stage2/block0/b1dw/dwnorm');
  const ws=bn.getWeights();
  const ma=Array.from(ws[2].dataSync()), va=Array.from(ws[3].dataSync()), ga=Array.from(ws[0].dataSync());
  console.log(`b1dw/dwnorm: moving_mean[${Math.min(...ma).toFixed(3)},${Math.max(...ma).toFixed(3)}] moving_var[${Math.min(...va).toFixed(3)},${Math.max(...va).toFixed(3)}] var均值=${(va.reduce((s,v)=>s+v,0)/va.length).toFixed(3)} gamma均值=${(ga.reduce((s,v)=>s+v,0)/ga.length).toFixed(3)}`);
  // 用 apply(training:true) 前向，看该层输出 std
  const l=model.layers.find(l=>l.name==='backbone/stage2/block0/b1dw/dwact');
  const sub=tf.model({inputs:model.inputs, outputs:l.output});
  const o1=sub.predict(xt); const a1=await o1.data();
  const o2=model.apply(xt,{training:true});
  // 需要重新构建 training:true 的子模型
  const sub2=tf.model({inputs:model.inputs, outputs:l.output});
  // 手动前向 training:true 无法用 predict，改用 apply 整个模型再切层——简化：直接比较 dwnorm 前后
  let sum=0,sum2=0; for(let i=0;i<a1.length;i++){sum+=a1[i];sum2+=a1[i]*a1[i];}
  const mean=sum/a1.length, std=Math.sqrt(Math.max(0,sum2/a1.length-mean*mean));
  console.log(`b1dw/dwact 推理: mean=${mean.toFixed(4)} std=${std.toFixed(4)}`);
  xt.dispose();
})();
