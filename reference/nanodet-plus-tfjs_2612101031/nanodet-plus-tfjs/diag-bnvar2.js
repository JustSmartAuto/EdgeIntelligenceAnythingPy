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
  // 用 training:true 前向，抓取每层 BN 的 batch 统计量（通过 hook）
  // 简化：直接比较「推理」与「训练」模式下 stage2/block0/b1dw/dwact 的 std
  const l=model.layers.find(x=>x.name==='backbone/stage2/block0/b1dw/dwact');
  const sub=tf.model({inputs:model.inputs, outputs:l.output});
  const o=sub.predict(xt); const a=await o.data();
  let sum=0,sum2=0; for(let i=0;i<a.length;i++){sum+=a[i];sum2+=a[i]*a[i];}
  console.log(`推理模式 dwact: mean=${(sum/a.length).toFixed(4)} std=${Math.sqrt(Math.max(0,sum2/a.length-(sum/a.length)**2)).toFixed(4)}`);
  o.dispose(); xt.dispose();
  // 训练模式：用 variableGrads 前向并 hook BN 输出
  const xt2=tf.tensor4d(preprocess(decodeImage(train[0].filePath),size),[1,size,size,3]);
  let captured=null;
  const origCall = l.__proto__.call;
  // 直接用 tf.grad 不行，改用逐层 apply 不现实。改为：手动构造 training:true 前向，捕获 l 的输出
  const out = tf.tidy(()=>{ return model.apply(xt2,{training:true}); });
  // 无法直接拿中间层，跳过
  xt2.dispose();
  console.log('（训练模式中间层需另法，见下）');
})();
