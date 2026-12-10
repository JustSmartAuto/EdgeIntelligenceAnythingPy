const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const size=416;
  const run = async (fill) => {
    const xt=tf.tensor4d(new Float32Array(size*size*3).fill(fill),[1,size,size,3]);
    const p=model.predict(xt);
    const a=await (Array.isArray(p)?p[0]:p).array();
    // 取前 5 个输出
    const head=[]; for(let i=0;i<3;i++) head.push(a[0][i].slice(0,6).map(v=>v.toFixed(4)));
    xt.dispose();
    return head;
  };
  console.log('全 -1 输入:', JSON.stringify(await run(-1)));
  console.log('全  0 输入:', JSON.stringify(await run(0)));
  console.log('全 +1 输入:', JSON.stringify(await run(1)));
})();
