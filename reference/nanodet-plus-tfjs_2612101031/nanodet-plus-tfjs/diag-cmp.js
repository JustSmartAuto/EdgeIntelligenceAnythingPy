// 在 Node 里复刻 train-browser 的 assignTargets + batchLoss（CPU），检查标签与损失
const {config}=require('./config');
const {listSamples}=require('./src/dataset');
const {buildCenterPriors}=require('./src/detectUtil');
const {buildNanoDetPlus}=require('./src/nanodet');
require('./src/nanodet');
const tf=require('@tensorflow/tfjs');
const size=416,N=buildCenterPriors(config).length,C=4;
const priors=buildCenterPriors(config);
const {train}=listSamples(config);
function computeIoU(a,b){const ix1=Math.max(a[0],b[0]),iy1=Math.max(a[1],b[1]),ix2=Math.min(a[2],b[2]),iy2=Math.min(a[3],b[3]);const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1),inter=iw*ih;const aa=Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1]),ab=Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1]);const u=aa+ab-inter;return u>0?inter/u:0;}
function assignTargets(gtsList,cfg){
  const topk=cfg.topk,iouFactor=cfg.iouFactor,regMax=cfg.regMax,B=gtsList.length;
  const labels=new Int32Array(B*N).fill(C),iouScores=new Float32Array(B*N),bboxTargets=new Float32Array(B*N*4);
  for(let bi=0;bi<B;bi++){const gts=gtsList[bi];if(!gts.length)continue;
    for(const g of gts){const gw=g.x2-g.x1,gh=g.y2-g.y1;const valid=[];
      for(let i=0;i<N;i++){const s=priors[i][2];if(s>Math.max(gw,gh)*2.0)continue;const cx=priors[i][0],cy=priors[i][1];if(cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2)continue;const dl=(cx-g.x1)/s,dt=(cy-g.y1)/s,dr=(g.x2-cx)/s,db=(g.y2-cy)/s;if(Math.max(dl,dt,dr,db)>7)continue;valid.push(i);}
      if(!valid.length)continue;
      const vBoxes=valid.map(i=>{const s=priors[i][2];return [priors[i][0]-s/2,priors[i][1]-s/2,priors[i][0]+s/2,priors[i][1]+s/2];});
      const ious=vBoxes.map(vb=>computeIoU(vb,[g.x1,g.y1,g.x2,g.y2]));
      const sorted=ious.slice().sort((a,b)=>b-a);const k=Math.min(topk,sorted.length);const sum=sorted.slice(0,k).reduce((s,v)=>s+v,0);
      const dk=Math.max(cfg.minK||1,Math.floor(sum));
      const order=valid.map((pi,a)=>({pi,cost:iouFactor*(-Math.log(ious[a]+1e-7))})).sort((x,y)=>x.cost-y.cost);
      let asg=0;
      for(let t=0;t<order.length&&asg<dk;t++){const pi=order[t].pi;const iv=ious[valid.indexOf(pi)];if(iv<0.02)continue;labels[bi*N+pi]=g.label;iouScores[bi*N+pi]=0.8;bboxTargets[(bi*N+pi)*4]=g.x1;bboxTargets[(bi*N+pi)*4+1]=g.y1;bboxTargets[(bi*N+pi)*4+2]=g.x2;bboxTargets[(bi*N+pi)*4+3]=g.y2;asg++;}
    }}
  return {labels,iouScores,bboxTargets,B};
}
(async()=>{
  await tf.setBackend('cpu');await tf.ready();
  const {model}=buildNanoDetPlus(config,{forTraining:false,variant:'split'});
  const gtList=train.slice(0,4).map(s=>s.boxes.map(b=>({label:b.label,x1:(b.cx-b.w/2)*size,y1:(b.cy-b.h/2)*size,x2:(b.cx+b.w/2)*size,y2:(b.cy+b.h/2)*size})));
  const t=assignTargets(gtList,config.head);
  let npos=0;for(let i=0;i<t.labels.length;i++)if(t.labels[i]<C)npos++;
  console.log('numPos',npos,'N',N);
  // 与 diag-real 的 prep 对比（diag-real 无尺度过滤 s>max*2）
  function prepDiag(gts){
    const labels=new Int32Array(N).fill(C),iouScores=new Float32Array(N);
    for(const g of gts){const gw=g.x2-g.x1,gh=g.y2-g.y1;const valid=[];
      for(let i=0;i<N;i++){const s=priors[i][2],cx=priors[i][0],cy=priors[i][1];if(s>Math.max(gw,gh)*2.0)continue;if(cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2)continue;const dl=(cx-g.x1)/s,dt=(cy-g.y1)/s,dr=(g.x2-cx)/s,db=(g.y2-cy)/s;if(Math.max(dl,dt,dr,db)>7)continue;valid.push(i);}
      valid.sort((a,b)=>{const da=Math.abs(priors[a][0]-(g.x1+g.x2)/2)+Math.abs(priors[a][1]-(g.y1+g.y2)/2);const db=Math.abs(priors[b][0]-(g.x1+g.x2)/2)+Math.abs(priors[b][1]-(g.y1+g.y2)/2);return da-db;});
      for(let k=0;k<Math.min(9,valid.length);k++){const i=valid[k];labels[i]=g.label;iouScores[i]=0.8;}
    }
    return {labels,iouScores};
  }
  const d0=prepDiag(gtList[0]);
  let diff=0;for(let i=0;i<N;i++)if(d0.labels[i]!==t.labels[i])diff++;
  console.log('标签差异(图0)',diff,'diag numPos',Array.from(d0.labels).filter(l=>l<C).length,'train numPos',Array.from(t.labels.slice(0,N)).filter(l=>l<C).length);
})();
