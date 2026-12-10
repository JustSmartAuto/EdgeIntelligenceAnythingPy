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
  const diffOf = async (tag) => {
    const outs=[];
    for (const s of train.slice(0,2)) {
      const d=decodeImage(s.filePath);
      const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
      const p=model.predict(xt);
      const a=await (Array.isArray(p)?p[0]:p).array();
      let sum=0; for(let i=0;i<a[0].length;i++)for(let j=0;j<4;j++) sum+=a[0][i][j];
      outs.push(sum);
      xt.dispose();
    }
    console.log(`${tag}: 图1输出和=${outs[0].toFixed(3)} 图2输出和=${outs[1].toFixed(3)} 差=${Math.abs(outs[0]-outs[1]).toFixed(3)}`);
  };
  await diffOf('重置前');
  // 重置所有 BN 的 moving_mean=0, moving_variance=1
  const bns=model.layers.filter(l=>/norm|bn/i.test(l.name));
  for (const bn of bns) {
    const ws=bn.getWeights();
    const gamma=ws[0], beta=ws[1];
    const mean=tf.zerosLike(ws[2]);
    const vari=tf.onesLike(ws[3]);
    bn.setWeights([gamma,beta,mean,vari]);
  }
  await diffOf('重置后(mean=0,var=1)');
})();
