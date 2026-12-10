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
  const { train } = listSamples(config);
  const size=416;
  // 用两张不同图片，比较 backbone 第一个 conv 输出、以及最终输出
  const outs=[];
  for (const s of train.slice(0,2)) {
    const d=decodeImage(s.filePath);
    const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
    const p=model.predict(xt);
    const a=await (Array.isArray(p)?p[0]:p).array();
    outs.push(a);
    xt.dispose();
  }
  // 比较两张图输出差异
  let sumDiff=0, maxDiff=0, cnt=0;
  for (let i=0;i<outs[0][0].length;i++) for (let j=0;j<outs[0][0][i].length;j++){
    const dd=Math.abs(outs[0][0][i][j]-outs[1][0][i][j]);
    sumDiff+=dd; if(dd>maxDiff)maxDiff=dd; cnt++;
  }
  console.log(`两张不同图输出: 平均差=${(sumDiff/cnt).toFixed(6)} 最大差=${maxDiff.toFixed(6)}`);
  // 检查 BN 权重：moving_mean/variance
  const bns = model.layers.filter(l=>l.className==='BatchNormalization');
  console.log(`BN 层数=${bns.length}`);
  for (const bn of bns.slice(0,6)) {
    const [m,v,g,b] = bn.getWeights();
    const ma=Array.from(m.dataSync()), va=Array.from(v.dataSync());
    console.log(`${bn.name}: mean范围[${Math.min(...ma).toFixed(3)},${Math.max(...ma).toFixed(3)}] var范围[${Math.min(...va).toFixed(3)},${Math.max(...va).toFixed(3)}]`);
  }
})();
