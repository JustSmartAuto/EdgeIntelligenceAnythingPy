const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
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
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { train } = listSamples(config);
  const size=416;
  const run = async (s, training) => {
    const d=decodeImage(s.filePath);
    const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
    const p = training ? model.apply(xt,{training:true}) : model.predict(xt);
    const arr=Array.isArray(p)?p[0]:p;
    const a=await arr.array();
    const flat=a[0].map(row=>row.slice(0,4));
    xt.dispose();
    return flat;
  };
  const s1=train[0], s2=train[1];
  for (const training of [false,true]) {
    const a1=await run(s1,training), a2=await run(s2,training);
    let diff=0,cnt=0,maxd=0;
    for(let i=0;i<a1.length;i++)for(let j=0;j<4;j++){const dd=Math.abs(a1[i][j]-a2[i][j]);diff+=dd;cnt++;if(dd>maxd)maxd=dd;}
    console.log(`training=${training}: 两图输出平均差=${(diff/cnt).toFixed(6)} 最大差=${maxd.toFixed(6)}`);
  }
})();
