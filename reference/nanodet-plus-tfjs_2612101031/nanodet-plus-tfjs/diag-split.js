const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const splits=model.layers.filter(l=>/ChannelSplit/.test(l.className||'')||/split/i.test(l.name));
  console.log('ChannelSplit 层数=',splits.length);
  for (const s of splits.slice(0,3)) {
    console.log(`${s.name}: className=${s.className} 输出数=${Array.isArray(s.output)?s.output.length:1}`);
  }
  // 检查这些层在 model.layers 里的顺序与连接
  // 找 backbone/stage2/block1/split 的下游
  const sp=model.layers.find(l=>l.name==='backbone/stage2/block1/split');
  if (sp) {
    console.log('split output:', Array.isArray(sp.output)? sp.output.length : 1);
    console.log('split output shapes:', (Array.isArray(sp.output)?sp.output:[sp.output]).map(t=>JSON.stringify(t.shape)));
  }
})();
