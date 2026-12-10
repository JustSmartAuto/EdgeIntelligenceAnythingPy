const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  // head 预测层权重
  for (const nm of ['head/cls0/pred','head/cls1/pred','head/cls2/pred','head/cls3/pred']) {
    const l = model.layers.find(x=>x.name===nm);
    if (!l) { console.log(nm, '未找到'); continue; }
    const ws=l.getWeights();
    const info=ws.map(w=>({name:w.name.split('/').pop(), shape:w.shape, min:Number(tf.min(w).dataSync()[0]).toFixed(4), max:Number(tf.max(w).dataSync()[0]).toFixed(4), mean:Number(tf.mean(w).dataSync()[0]).toFixed(4)}));
    console.log(nm, JSON.stringify(info));
  }
  // 检查权重文件与 model.json 是否匹配
  const fs=require('fs');
  const m=require('./models/model.json');
  const wb=fs.readFileSync('./models/weights.bin');
  const specs=m.weightSpecs;
  let total=0; for(const s of specs) total += s.shape.reduce((a,b)=>a*b,0);
  console.log(`weightSpecs 总元素=${total} 权重文件字节=${wb.length} (float32 应为 ${total*4})`);
})();
