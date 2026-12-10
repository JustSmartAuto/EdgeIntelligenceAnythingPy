// 验证 variableGrads 返回的 value 是否带 __parts，以及 QFL 是否真在下降
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildCenterPriors } = require('./src/detectUtil');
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
function assignTargets(priors, gtsList, cfg) {
  const N=priors.length, C=cfg.numClasses, regMax=cfg.regMax;
  const B=gtsList.length;
  const labels=new Int32Array(B*N).fill(C), iouScores=new Float32Array(B*N), bboxTargets=new Float32Array(B*N*4);
  for (let bi=0;bi<B;bi++){
    const gts=gtsList[bi];
    for (const g of gts){
      const gw=g.x2-g.x1, gh=g.y2-g.y1;
      const valid=[];
      for (let i=0;i<N;i++){
        const s=priors[i][2];
        if (s>Math.max(gw,gh)*2.0) continue;
        const cx=priors[i][0], cy=priors[i][1];
        if (cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2) continue;
        const dl=(cx-g.x1)/s, dt=(cy-g.y1)/s, dr=(g.x2-cx)/s, db=(g.y2-cy)/s;
        if (Math.max(dl,dt,dr,db)>regMax) continue;
        valid.push(i);
      }
      for (const i of valid){ labels[bi*N+i]=g.label; iouScores[bi*N+i]=0.5; bboxTargets.set([g.x1,g.y1,g.x2,g.y2],(bi*N+i)*4); }
    }
  }
  return { labels, iouScores, bboxTargets, numPriors:N, numClasses:C, batchSize:B };
}
// 内联 batchLoss（复制自 train-browser.js）
function batchLoss(preds, targets, priors, cfg) {
  const C=cfg.numClasses, regMax=cfg.regMax, regCh=4*(regMax+1);
  const B=preds.shape[0], N=preds.shape[1];
  const priorsT=tf.tensor2d(priors,[N,4],'float32');
  const project=tf.linspace(0,regMax,regMax+1).reshape([1,1,1,regMax+1]);
  const labelsT=tf.tensor2d(targets.labels,[B,N],'int32');
  const iouT=tf.tensor2d(targets.iouScores,[B,N],'float32');
  const bboxT=tf.tensor2d(targets.bboxTargets,[B,N*4],'float32').reshape([B,N,4]);
  const clsPred=preds.slice([0,0,0],[B,N,C]);
  const regPred=preds.slice([0,0,C],[B,N,regCh]);
  const posMask=tf.cast(tf.less(labelsT,C),'float32');
  const numPos=posMask.sum().maximum(1);
  const predSigmoid=tf.sigmoid(clsPred);
  const onehot=tf.oneHot(labelsT,C).cast('float32');
  const eps=1e-7;
  const logP=tf.log(predSigmoid.add(eps));
  const log1mp=tf.log(tf.sub(1,predSigmoid).add(eps));
  const negChan=log1mp.neg();
  const qflNeg=negChan.mul(predSigmoid.pow(cfg.qflBeta)).sum(2).mul(tf.sub(1,posMask));
  const predAtLabel=predSigmoid.mul(onehot).sum(2);
  const scaleFactor=iouT.sub(predAtLabel).abs().pow(cfg.qflBeta);
  const posChan=logP.mul(iouT.reshape([B,N,1])).add(log1mp.mul(tf.sub(1,iouT).reshape([B,N,1]))).neg().mul(onehot).sum(2);
  const qflPos=posChan.mul(scaleFactor).mul(posMask);
  const lossQfl=qflNeg.add(qflPos).sum().div(numPos).mul(cfg.lossQflWeight);
  const regSoftmax=tf.softmax(regPred.reshape([B,N,4,regMax+1]),3);
  const disPred=regSoftmax.mul(project).sum(3);
  const disPredScaled=disPred.mul(priorsT.slice([0,2],[N,1]).reshape([1,N,1]));
  const pts=priorsT.slice([0,0],[N,2]).reshape([1,N,2]);
  const decoded=tf.concat([pts.sub(disPredScaled.slice([0,0,0],[B,N,2])),pts.add(disPredScaled.slice([0,0,2],[B,N,2]))],2);
  const distTarget=tf.concat([pts.sub(bboxT.slice([0,0,0],[B,N,2])),bboxT.slice([0,0,2],[B,N,2]).sub(pts)],2).div(priorsT.slice([0,2],[N,1]).reshape([1,N,1])).clipByValue(0,regMax-0.1);
  const left=distTarget.floor().cast('int32'), right=left.add(1).cast('int32');
  const wl=tf.cast(right,'float32').sub(distTarget), wr=distTarget.sub(tf.cast(left,'float32'));
  const ohL=tf.oneHot(left.reshape([-1]),regMax+1).cast('float32').reshape([B,N,4,regMax+1]);
  const ohR=tf.oneHot(right.reshape([-1]),regMax+1).cast('float32').reshape([B,N,4,regMax+1]);
  const logSoftmax=tf.log(regSoftmax.add(1e-9));
  const ceL=logSoftmax.mul(ohL).sum(3).neg(), ceR=logSoftmax.mul(ohR).sum(3).neg();
  const dfl=ceL.mul(wl).add(ceR.mul(wr)).sum(2).mul(posMask).sum().div(numPos.mul(4).maximum(1)).mul(cfg.lossDflWeight);
  const clsSigmoid=tf.sigmoid(clsPred);
  const wpp=clsSigmoid.max(2).reshape([B,N,1]).mul(posMask.reshape([B,N,1]));
  // giou 简化
  const M=B*N;
  const lt=tf.maximum(decoded.slice([0,0,0],[B,N,2]),bboxT.slice([0,0,0],[B,N,2]));
  const rb=tf.minimum(decoded.slice([0,0,2],[B,N,2]),bboxT.slice([0,0,2],[B,N,2]));
  const wh=rb.sub(lt).clipByValue(0,Infinity);
  const overlap=wh.slice([0,0,0],[B,N,1]).reshape([M]).mul(wh.slice([0,0,1],[B,N,1]).reshape([M]));
  const ap=decoded.slice([0,0,2],[B,N,1]).sub(decoded.slice([0,0,0],[B,N,1])).reshape([M]).mul(decoded.slice([0,0,3],[B,N,1]).sub(decoded.slice([0,0,1],[B,N,1])).reshape([M]));
  const ag=bboxT.slice([0,0,2],[B,N,1]).sub(bboxT.slice([0,0,0],[B,N,1])).reshape([M]).mul(bboxT.slice([0,0,3],[B,N,1]).sub(bboxT.slice([0,0,1],[B,N,1])).reshape([M]));
  const union=ap.add(ag).sub(overlap).maximum(1e-6);
  const ious=overlap.div(union);
  const eLt=tf.minimum(decoded.slice([0,0,0],[B,N,2]),bboxT.slice([0,0,0],[B,N,2]));
  const eRb=tf.maximum(decoded.slice([0,0,2],[B,N,2]),bboxT.slice([0,0,2],[B,N,2]));
  const eWh=eRb.sub(eLt).clipByValue(0,Infinity);
  const eArea=eWh.slice([0,0,0],[B,N,1]).reshape([M]).mul(eWh.slice([0,0,1],[B,N,1]).reshape([M])).maximum(1e-6);
  const gious=ious.sub(eArea.sub(union).div(eArea));
  const gAll=tf.ones([M]).sub(gious).reshape([B,N]);
  const lossBbox=gAll.mul(wpp.reshape([B,N])).sum().div(wpp.sum().maximum(1)).mul(cfg.lossBboxWeight);
  const total=lossQfl.add(lossBbox).add(dfl);
  total.__parts={qfl:lossQfl,bbox:lossBbox,dfl};
  return total;
}
(async()=>{
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining:false });
  const priors=buildCenterPriors(config);
  const N=priors.length, C=4, size=416;
  const { train } = listSamples(config);
  const d=decodeImage(train[0].filePath);
  const xt=tf.tensor4d(preprocess(d,size),[1,size,size,3]);
  const gts=train[0].boxes.map(b=>({label:b.label,x1:(b.cx-b.w/2)*size,y1:(b.cy-b.h/2)*size,x2:(b.cx+b.w/2)*size,y2:(b.cy+b.h/2)*size}));
  const targets=assignTargets(priors,[gts],config.head);
  for (const lr of [0.002]) {
    const opt=tf.train.adam(lr);
    for (let step=0;step<5;step++){
      const lg=tf.variableGrads(()=>{
        const preds=model.apply(xt,{training:true});
        const arr=Array.isArray(preds)?preds[0]:preds;
        const regCh=4*(config.head.regMax+1), outCh=4+regCh;
        const p=arr.rank===3?arr.slice([0,0,0],[1,N,outCh]).reshape([1,N,outCh]):arr;
        return batchLoss(p,targets,priors,config.head);
      });
      const v=lg.value.dataSync()[0];
      let q=null,b=null,dd=null;
      try { if (lg.value.__parts){ q=lg.value.__parts.qfl.dataSync()[0]; b=lg.value.__parts.bbox.dataSync()[0]; dd=lg.value.__parts.dfl.dataSync()[0]; } } catch(e){ q='err:'+e.message; }
      console.log(`step=${step} loss=${v.toFixed(3)} qfl=${q===null?'null':(typeof q==='string'?q:q.toFixed(3))} bbox=${b===null?'null':b.toFixed(3)} dfl=${dd===null?'null':dd.toFixed(3)}`);
      opt.applyGradients(lg.grads);
      lg.gradsSavedForBackward && lg.gradsSavedForBackward.forEach(t=>t.dispose());
    }
  }
})();
