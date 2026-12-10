const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  // head 各层的 BN
  const headBns = model.layers.filter(l=>/^head\/cls\d_conv\d\/(dwnorm|pwnorm)/.test(l.name));
  console.log('head BN 层数=', headBns.length);
  for (const bn of headBns.slice(0,6)) {
    const ws=bn.getWeights();
    const ma=Array.from(ws[2].dataSync()), va=Array.from(ws[3].dataSync());
    const ga=Array.from(ws[0].dataSync()), be=Array.from(ws[1].dataSync());
    console.log(`${bn.name}: mean[${Math.min(...ma).toFixed(3)},${Math.max(...ma).toFixed(3)}] var[${Math.min(...va).toFixed(3)},${Math.max(...va).toFixed(3)}] gamma[${Math.min(...ga).toFixed(3)},${Math.max(...ga).toFixed(3)}] beta[${Math.min(...be).toFixed(3)},${Math.max(...be).toFixed(3)}]`);
  }
  // 统计所有 BN 的 moving_variance 分布
  const allBn=model.layers.filter(l=>/norm|bn/i.test(l.name));
  let vmin=1e9,vmax=-1e9,vsum=0,vn=0;
  for(const bn of allBn){ const ws=bn.getWeights(); const va=Array.from(ws[3].dataSync()); for(const v of va){if(v<vmin)vmin=v;if(v>vmax)vmax=v;vsum+=v;vn++;} }
  console.log(`全部 BN moving_variance: min=${vmin.toFixed(4)} max=${vmax.toFixed(4)} mean=${(vsum/vn).toFixed(4)}`);
  let msum=0,mn=0,mabs=0; for(const bn of allBn){ const ws=bn.getWeights(); const ma=Array.from(ws[2].dataSync()); for(const v of ma){mabs+=Math.abs(v);mn++;} }
  console.log(`全部 BN moving_mean: 平均绝对值=${(mabs/mn).toFixed(4)}`);
})();
