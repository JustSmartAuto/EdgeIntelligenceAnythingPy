const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining:false });
  const bns=model.layers.filter(l=>/norm|bn/i.test(l.name));
  console.log('BN 层数=',bns.length);
  for (const bn of bns.slice(0,4)) {
    const ws=bn.getWeights();
    console.log(`${bn.name}: gamma[${Array.from(ws[0].dataSync()).slice(0,3)}] beta[${Array.from(ws[1].dataSync()).slice(0,3)}] mean[${Array.from(ws[2].dataSync()).slice(0,3)}] var[${Array.from(ws[3].dataSync()).slice(0,3)}]`);
  }
})();
