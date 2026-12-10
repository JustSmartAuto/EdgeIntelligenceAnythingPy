const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const bns = model.layers.filter(l=>l.getClassName && /BatchNorm/i.test(l.getClassName()));
  console.log('BN 层数(getClassName)=', bns.length);
  const byName = model.layers.filter(l=>/bn|norm/i.test(l.name));
  console.log('名字含 bn/norm 的层数=', byName.length);
  for (const bn of byName.slice(0,8)) {
    const ws = bn.getWeights();
    const info = ws.map(w=>({name:w.name, shape:w.shape, min:Number(tf.min(w).dataSync()[0]).toFixed(3), max:Number(tf.max(w).dataSync()[0]).toFixed(3)}));
    console.log(bn.name, JSON.stringify(info));
  }
})();
