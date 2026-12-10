// 纯分类过拟合测试：固定一张图，只用 QFL 分类损失训练，看分数能否拉到 0.9
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
const { buildNanoDetPlus } = require('./src/nanodet');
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
function assign(priors, gts, cfg){
  const N=priors.length, C=cfg.numClasses, regMax=cfg.regMax, topk=cfg.topk, minK=cfg.minK;
  const labels=new Int32Array(N).fill(C), iouScores=new Float32Array(N);
  for(const g of gts){
    const gw=g.x2-g.x1, gh=g.y2-g.y1;
    const valid=[];
    for(let i=0;i<N;i++){
      const s=priors[i][2];
      if(s>Math.max(gw,gh)*2.0) continue;
      const cx=priors[i][0],cy=priors[i][1];
      if(cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2) continue;
      const dl=(cx-g.x1)/s,dt=(cy-g.y1)/s,dr=(g.x2-cx)/s,db=(g.y2-cy)/s;
      if(Math.max(dl,dt,dr,db)>regMax) continue;
      valid.push(i);
    }
    // 选前 minK 个（按与 GT 中心距离）
    valid.sort((a,b)=>{
      const da=Math.abs(priors[a][0]-(g.x1+g.x2)/2)+Math.abs(priors[a][1]-(g.y1+g.y2)/2);
      const dbb=Math.abs(priors[b][0]-(g.x1+g.x2)/2)+Math.abs(priors[b][1]-(g.y1+g.y2)/2);
      return da-dbb;
    });
    for(let t=0;t<Math.min(minK,valid.length);t++){ labels[valid[t]]=g.label; iouScores[valid[t]]=0.8; }
  }
  return {labels, iouScores};
}
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining:false });
  const priors=buildCenterPriors(config);
  const N=priors.length, C=4, regMax=7, size=416;
  const { train } = listSamples(config);
  const s=train[0];
  const d=decodeImage(s.filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  const gts=s.boxes.map(b=>({label:b.label,x1:(b.cx-b.w/2)*size,y1:(b.cy-b.h/2)*size,x2:(b.cx+b.w/2)*size,y2:(b.cy+b.h/2)*size}));
  const {labels, iouScores}=assign(priors,gts,config.head);
  const labelsT=tf.tensor2d(labels,[1,N],'int32');
  const iouT=tf.tensor2d(iouScores,[1,N],'float32');
  const posMask=tf.cast(tf.less(labelsT,C),'float32');
  const numPos=posMask.sum().maximum(1);
  const opt=tf.train.adam(0.01);
  for(let step=0;step<30;step++){
    const lg=tf.variableGrads(()=>{
      const p=model.apply(xt,{training:true});
      const arr=Array.isArray(p)?p[0]:p;
      const regCh=4*(regMax+1), outCh=C+regCh;
      const pr=arr.rank===3?arr.slice([0,0,0],[1,N,outCh]).reshape([1,N,outCh]):arr;
      const clsPred=pr.slice([0,0,0],[1,N,C]);
      const ps=tf.sigmoid(clsPred);
      const onehot=tf.oneHot(labelsT,C).cast('float32');
      const eps=1e-7;
      const logP=tf.log(ps.add(eps)), log1mp=tf.log(tf.sub(1,ps).add(eps));
      const negChan=log1mp.neg();
      const qflNeg=negChan.mul(ps.pow(2)).sum(2).mul(tf.sub(1,posMask));
      const predAtLabel=ps.mul(onehot).sum(2);
      const scaleFactor=iouT.sub(predAtLabel).abs().pow(2);
      const posChan=logP.mul(iouT.reshape([1,N,1])).add(log1mp.mul(tf.sub(1,iouT).reshape([1,N,1]))).neg().mul(onehot).sum(2);
      const qflPos=posChan.mul(scaleFactor).mul(posMask);
      return qflNeg.add(qflPos).sum().div(numPos);
    });
    opt.applyGradients(lg.grads);
    lg.gradsSavedForBackward && lg.gradsSavedForBackward.forEach(t=>t.dispose());
    if(step%10===0){
      const p=model.predict(xt);
      const a=await (Array.isArray(p)?p[0]:p).array();
      let posSum=0,posN=0,bgSum=0,bgN=0;
      for(let i=0;i<N;i++){
        if(labels[i]<C){ posSum+=1/(1+Math.exp(-a[0][i][labels[i]])); posN++; }
        else { for(let c=0;c<C;c++){ bgSum+=1/(1+Math.exp(-a[0][i][c])); bgN++; } }
      }
      console.log(`step${step}: 正样本平均分数=${(posSum/posN).toFixed(4)} 背景平均=${(bgSum/bgN).toFixed(4)}`);
      p.dispose();
    }
  }
})();
