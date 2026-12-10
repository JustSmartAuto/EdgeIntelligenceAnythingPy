const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  console.log('model.layers 长度=', model.layers.length);
  const byClass={};
  for(const l of model.layers){byClass[l.className]=(byClass[l.className]||0)+1;}
  console.log('加载后层类统计:', JSON.stringify(byClass,null,2));
  // 找几个 BN
  const bns=model.layers.filter(l=>/batchnorm/i.test(l.className)||/BatchNorm/i.test(l.name));
  console.log('含 BN 的层:', bns.slice(0,5).map(l=>l.name+'/'+l.className));
})();
