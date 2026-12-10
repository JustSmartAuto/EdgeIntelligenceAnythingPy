const fs = require('fs');
const tf = require('@tensorflow/tfjs');
const { fileSystemHandler } = require('./src/io');
const { buildNanoDetPlus } = require('./src/nanodet');
const { config } = require('./config');
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  console.log('总层数:', model.layers.length);
  for (const l of model.layers) {
    const ws = l.getWeights();
    const stats = ws.map(w => {
      const a = w.dataSync();
      let s=0, mx=0, mn=0;
      for (const v of a){ s+=Math.abs(v); if(v>mx)mx=v; if(v<mn)mn=v; }
      return `${w.name}[${w.shape}] mean|w|=${(s/a.length).toFixed(4)} min=${mn.toFixed(3)} max=${mx.toFixed(3)}`;
    });
    if (l.name.includes('head') || l.name.includes('cls') || l.name.includes('reg') || l.name.includes('aux') || l.name.includes('fpn') || l.name.includes('backbone') || l.name.includes('conv')) {
      console.log(`\n[${l.name}] class=${l.getClassName()} weights=${ws.length}`);
      for (const s of stats) console.log('   ', s);
    }
  }
  // 打印模型输入输出
  console.log('\ninputs:', model.inputs.map(i=>`${i.name}${i.shape}`));
  console.log('outputs:', model.outputs.map(o=>`${o.name}${o.shape}`));
})();
