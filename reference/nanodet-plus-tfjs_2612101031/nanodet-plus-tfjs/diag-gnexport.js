const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  // 加载导出模型
  const m1 = await tf.loadLayersModel(require('./src/io').fileSystemHandler(config.modelPath));
  // 用相同 config 重建（随机初始化）
  const { model: m2 } = buildNanoDetPlus(config, { forTraining:false });
  const w1 = m1.getWeights();
  const w2 = m2.getWeights();
  console.log('权重数: 加载=', w1.length, '重建=', w2.length);
  // 比较前几个权重
  let diffSum=0, n=0;
  for (let i=0;i<Math.min(w1.length,w2.length);i++){
    const a=w1[i].dataSync(), b=w2[i].dataSync();
    if (a.length!==b.length){ console.log(`权重${i} 长度不匹配 ${a.length} vs ${b.length}`); continue; }
    for(let j=0;j<a.length;j++){ diffSum+=Math.abs(a[j]-b[j]); n++; }
  }
  console.log('加载 vs 重建 平均差=', (diffSum/n).toFixed(6), '(应远大于0，因重建是随机初始化)');
})();
