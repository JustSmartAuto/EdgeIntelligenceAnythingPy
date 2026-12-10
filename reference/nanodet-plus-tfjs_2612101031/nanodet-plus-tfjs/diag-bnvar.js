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
  // 用 training:true 前向，逐层抓取 BN 层输入的 batch 方差（近似）
  // 简化：直接比较导出 moving_variance 与「重置为 batch 统计」后的差异——改为检查最后一层 BN 的统计量
  const bns=model.layers.filter(l=>/norm|bn/i.test(l.name));
  // 打印 head 最后一层 BN 和 backbone 最后一层 BN
  const targets=bns.filter(b=>/head\/cls3_conv1\/pwnorm|backbone\/stage4\/block3\/b2bn2/.test(b.name));
  for (const bn of targets) {
    const ws=bn.getWeights();
    const ma=Array.from(ws[2].dataSync()), va=Array.from(ws[3].dataSync());
    console.log(`${bn.name}: moving_mean[${Math.min(...ma).toFixed(3)},${Math.max(...ma).toFixed(3)}] moving_var[${Math.min(...va).toFixed(3)},${Math.max(...va).toFixed(3)}] var均值=${(va.reduce((s,v)=>s+v,0)/va.length).toFixed(3)}`);
  }
  // 统计所有 BN moving_variance 的分布
  let hist={}; let all=[];
  for(const bn of bns){ const ws=bn.getWeights(); const va=Array.from(ws[3].dataSync()); for(const v of va) all.push(v); }
  all.sort((a,b)=>a-b);
  const q=(f)=>all[Math.floor(f*(all.length-1))].toFixed(3);
  console.log(`全部 moving_var 分位: p10=${q(0.1)} p50=${q(0.5)} p90=${q(0.9)} max=${all[all.length-1].toFixed(3)}`);
})();
