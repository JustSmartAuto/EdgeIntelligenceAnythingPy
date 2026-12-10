const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining:false });
  const size=416;
  const run=async(fill)=>{
    const xt=tf.tensor4d(new Float32Array(size*size*3).fill(fill),[1,size,size,3]);
    const p=model.predict(xt);
    const arr=Array.isArray(p)?p[0]:p;
    const a=await arr.array();
    const flat=a[0].slice(0,3).map(r=>r.slice(0,4));
    xt.dispose();
    return flat;
  };
  console.log('全 -1:', JSON.stringify(await run(-1)));
  console.log('全  0:', JSON.stringify(await run(0)));
  console.log('全 +1:', JSON.stringify(await run(1)));
})();
