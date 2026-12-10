const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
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
  const priors=buildCenterPriors(config);
  const size=416;
  const s=train[0];
  const d=decodeImage(s.filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  const gts=s.boxes.map(b=>({label:b.label,cx:b.cx*size,cy:b.cy*size}));
  // 检查 cls 分支最后一层特征在 GT 中心 vs 背景
  const l=model.layers.find(x=>x.name==='head/cls0_conv1/pwact');
  const sub=tf.model({inputs:model.inputs, outputs:l.output});
  const o=sub.predict(xt);
  const a=await o.array();
  const stride=8, grid=52;
  let gtMean=0,gtN=0,bgMean=0,bgN=0;
  for(let gy=0;gy<grid;gy++)for(let gx=0;gx<grid;gx++){
    const px=(gx+0.5)*stride, py=(gy+0.5)*stride;
    let inGt=false;
    for(const g of gts){ if(Math.abs(px-g.cx)<30 && Math.abs(py-g.cy)<40){inGt=true;break;} }
    // 特征 L2 范数
    let n=0; for(let c=0;c<96;c++){ const v=a[0][gy][gx][c]; n+=v*v; }
    n=Math.sqrt(n);
    if(inGt){gtMean+=n;gtN++;} else {bgMean+=n;bgN++;}
  }
  console.log(`cls 分支特征: GT位置平均范数=${(gtMean/gtN).toFixed(3)}(n=${gtN}) 背景=${(bgMean/bgN).toFixed(3)}(n=${bgN})`);
  o.dispose(); xt.dispose();
})();
