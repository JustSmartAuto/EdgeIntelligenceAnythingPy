const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const gns=model.layers.filter(l=>/GroupNorm/.test(l.className||l.constructor.name)||/gn|norm/i.test(l.name));
  console.log('GN 层数=', gns.length);
  for (const g of gns.slice(0,4)) {
    const ws=g.getWeights();
    const info=ws.map(w=>({name:w.name.split('/').pop(), shape:w.shape, min:Number(tf.min(w).dataSync()[0]).toFixed(3), max:Number(tf.max(w).dataSync()[0]).toFixed(3)}));
    console.log(g.name, JSON.stringify(info), 'g=', g.g);
  }
  // 检查是否有 NaN
  let nan=0; for(const w of model.weights){ const a=w.dataSync? w.dataSync():null; if(a) for(const v of a) if(!isFinite(v)) nan++; }
  console.log('非有限权重数=', nan);
})();
