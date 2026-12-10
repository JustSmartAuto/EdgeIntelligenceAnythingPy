const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const names=['backbone/conv1/conv','backbone/stage2/block0/b1dw/dwconv','backbone/stage2/block0/b1dw/pwconv','backbone/stage2/block0/b1pw','backbone/stage2/block0/b2pw1','backbone/stage2/block0/b2dw/dwconv','backbone/stage2/block0/b2pw2'];
  for (const nm of names) {
    const l=model.layers.find(x=>x.name===nm);
    if(!l){ console.log(`${nm}: 缺`); continue; }
    const ws=l.getWeights();
    const k=ws[0];
    const a=Array.from(k.dataSync());
    let sum=0,sum2=0,abssum=0; for(const v of a){sum+=v;sum2+=v*v;abssum+=Math.abs(v);}
    const mean=sum/a.length, std=Math.sqrt(Math.max(0,sum2/a.length-mean*mean));
    console.log(`${nm}: 权重数=${a.length} mean=${mean.toFixed(5)} std=${std.toFixed(5)} 平均|w|=${(abssum/a.length).toFixed(5)}`);
  }
})();
