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
  // conv1/conv 输出
  const names=['backbone/conv1/conv','backbone/conv1/bn','backbone/conv1/act'];
  const subs=names.map(nm=>{const l=model.layers.find(x=>x.name===nm); return l?tf.model({inputs:model.inputs,outputs:l.output}):null;});
  const outs=[[],[]];
  for(let k=0;k<2;k++){
    const d=decodeImage(train[k].filePath);
    const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
    for(let j=0;j<names.length;j++){
      const sub=subs[j]; if(!sub){outs[k].push(null);continue;}
      const o=sub.predict(xt); const a=await o.data();
      let sum=0,sum2=0; for(let i=0;i<a.length;i++){sum+=a[i];sum2+=a[i]*a[i];}
      const mean=sum/a.length, std=Math.sqrt(Math.max(0,sum2/a.length-mean*mean));
      outs[k].push({mean:mean.toFixed(5),std:std.toFixed(5)});
      o.dispose();
    }
    xt.dispose();
  }
  for(let j=0;j<names.length;j++){
    const dmean=Math.abs(outs[0][j].mean-outs[1][j].mean), dstd=Math.abs(outs[0][j].std-outs[1][j].std);
    console.log(`${names[j]}: 图0 mean=${outs[0][j].mean} std=${outs[0][j].std} | 图1 mean=${outs[1][j].mean} std=${outs[1][j].std} | Δmean=${dmean.toFixed(5)} Δstd=${dstd.toFixed(5)}`);
  }
})();
