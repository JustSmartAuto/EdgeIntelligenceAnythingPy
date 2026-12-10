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
  const N=priors.length, C=4, size=416;
  const s=train[0];
  const d=decodeImage(s.filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  const p=model.predict(xt);
  const a=await (Array.isArray(p)?p[0]:p).array();
  const gts=s.boxes.map(b=>({label:b.label,x1:(b.cx-b.w/2)*size,y1:(b.cy-b.h/2)*size,x2:(b.cx+b.w/2)*size,y2:(b.cy+b.h/2)*size}));
  // 对每个 GT，找 assigned（按 assignTargets 逻辑）并打印分数
  for(const g of gts){
    const gw=g.x2-g.x1, gh=g.y2-g.y1;
    const valid=[];
    for(let i=0;i<N;i++){
      const st=priors[i][2];
      if(st>Math.max(gw,gh)*2.0) continue;
      const cx=priors[i][0],cy=priors[i][1];
      if(cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2) continue;
      const dl=(cx-g.x1)/st,dt=(cy-g.y1)/st,dr=(g.x2-cx)/st,db=(g.y2-cy)/st;
      if(Math.max(dl,dt,dr,db)>config.head.regMax) continue;
      valid.push(i);
    }
    const scores=valid.map(i=>1/(1+Math.exp(-a[0][i][g.label])));
    scores.sort((a,b)=>b-a);
    console.log(`类${g.label}: 候选${valid.length} 正确类分数 max=${scores[0].toFixed(3)} top5=[${scores.slice(0,5).map(v=>v.toFixed(3))}] 平均=${(scores.reduce((s,v)=>s+v,0)/scores.length).toFixed(3)}`);
  }
  // 全图分数分布
  const all=[]; for(let i=0;i<N;i++)for(let c=0;c<C;c++) all.push(1/(1+Math.exp(-a[0][i][c])));
  all.sort((a,b)=>a-b);
  console.log(`全图分数: p50=${all[Math.floor(all.length*0.5)].toFixed(3)} p90=${all[Math.floor(all.length*0.9)].toFixed(3)} p99=${all[Math.floor(all.length*0.99)].toFixed(3)} max=${all[all.length-1].toFixed(3)}`);
})();
