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
  const N=priors.length, size=416;
  const s=train[0];
  const d=decodeImage(s.filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  // 取 head 最后一层卷积输出（head/cls0_conv1/pwact 是 4 个 FPN 层各自的，这里取 cls0）
  const l=model.layers.find(x=>x.name==='head/cls0_conv1/pwact');
  const sub=tf.model({inputs:model.inputs, outputs:l.output});
  const o=sub.predict(xt);
  const a=await o.array(); // [1,52,52,96]
  const gts=s.boxes.map(b=>({label:b.label,cx:b.cx*size,cy:b.cy*size}));
  // GT 中心 vs 背景的特征范数
  const feat=(x,y)=>{ const idx=(y*52+x)*96; const arr=[]; for(let c=0;c<96;c++) arr.push(a[0][y][x][c]); return arr; };
  let gtNorm=0,gtN=0,bgNorm=0,bgN=0;
  for(let y=0;y<52;y++)for(let x=0;x<52;x++){
    const v=feat(x,y); const n=Math.sqrt(v.reduce((s,q)=>s+q*q,0));
    const inGt=gts.some(g=>Math.abs(x+0.5-g.cx/8)<4 && Math.abs(y+0.5-g.cy/8)<4);
    if(inGt){gtNorm+=n;gtN++;} else {bgNorm+=n;bgN++;}
  }
  console.log(`head/cls0_conv1/pwact: GT位置特征平均范数=${(gtNorm/gtN).toFixed(3)} 背景=${(bgNorm/bgN).toFixed(3)}`);
  o.dispose(); xt.dispose();
})();
