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
  // 取 conv1 输出层
  const conv1=model.layers.find(l=>l.name==='backbone/conv1/conv');
  const sub=tf.model({inputs:model.inputs, outputs:conv1.output});
  const outs=[];
  for (const s of train.slice(0,2)) {
    const d=decodeImage(s.filePath);
    const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
    const o=sub.predict(xt);
    const a=await o.data();
    outs.push(Array.from(a.slice(0,8)));
    xt.dispose(); o.dispose();
  }
  sub.dispose();
  console.log('conv1 图1前8:', outs[0].map(v=>v.toFixed(4)));
  console.log('conv1 图2前8:', outs[1].map(v=>v.toFixed(4)));
  let diff=0; for(let i=0;i<8;i++) diff+=Math.abs(outs[0][i]-outs[1][i]);
  console.log('前8总差=', diff.toFixed(4));
})();
