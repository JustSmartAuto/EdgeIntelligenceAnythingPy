// 最小 WebGPU 实验：训练 2 步，对比 BN moving 统计量「训练中」vs「导出后」
const tf = require('@tensorflow/tfjs');
require('@tensorflow/tfjs-backend-webgpu');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');
const { decodeImage, listSamples } = require('./src/dataset');
function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size*size*3);
  for (let y=0;y<size;y++){
    const fy=(y+0.5)*(sh/size)-0.5;
    const sy0=Math.max(0,Math.min(sh-1,Math.floor(fy))), sy1=Math.max(0,Math.min(sh-1,sy0+1));
    const wy=Math.max(0,Math.min(1,fy-sy0));
    for (let x=0;x<size;x++){
      const fx=(x+0.5)*(sw/size)-0.5;
      const sx0=Math.max(0,Math.min(sw-1,Math.floor(fx))), sx1=Math.max(0,Math.min(sw-1,sx0+1));
      const wx=Math.max(0,Math.min(1,fx-sx0));
      const i=(y*size+x)*3;
      for (let c=0;c<3;c++){
        const p00=data[(sy0*sw+sx0)*4+c], p10=data[(sy0*sw+sx1)*4+c];
        const p01=data[(sy1*sw+sx0)*4+c], p11=data[(sy1*sw+sx1)*4+c];
        out[i+c]=((p00*(1-wx)+p10*wx)*(1-wy)+(p01*(1-wx)+p11*wx)*wy-128)/128;
      }
    }
  }
  return out;
}
const bnSum = (model, name) => {
  const bn=model.layers.find(l=>l.name===name);
  const ws=bn.getWeights();
  const m=Array.from(ws[2].dataSync()), v=Array.from(ws[3].dataSync());
  return { mean: m.reduce((s,x)=>s+Math.abs(x),0)/m.length, var: v.reduce((s,x)=>s+x,0)/v.length };
};
(async()=>{
  await tf.setBackend('webgpu'); await tf.ready();
  console.log('backend=', tf.getBackend());
  const { model } = buildNanoDetPlus(config, { forTraining:false });
  const { train } = listSamples(config);
  const size=416;
  const d=decodeImage(train[0].filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  const opt=tf.train.adam(0.001);
  const name='backbone/conv1/bn';
  console.log('初始:', JSON.stringify(bnSum(model,name)));
  for (let step=0;step<3;step++){
    const lg=tf.variableGrads(()=>{
      const p=model.apply(xt,{training:true});
      const arr=Array.isArray(p)?p[0]:p;
      return tf.mean(tf.square(arr));
    });
    opt.applyGradients(lg.grads);
    lg.gradsSavedForBackward && lg.gradsSavedForBackward.forEach(t=>t.dispose());
    console.log(`step${step} 内存:`, JSON.stringify(bnSum(model,name)));
  }
  // 导出并重新加载
  const handler=tf.io.withSaveHandler(async(artifacts)=>{ return {modelArtifactsInfo:{dateSaved:new Date(),modelTopologyType:'JSON'}}; });
  await model.save(handler, {includeOptimizer:false});
  console.log('导出完成');
  // 用 CPU 重新加载导出权重
  await tf.setBackend('cpu'); await tf.ready();
  const { model: m2 } = buildNanoDetPlus(config, { forTraining:false });
  // 从 handler 拿 artifacts 权重
  console.log('（导出后需在 CPU 侧验证，见后续）');
})();
