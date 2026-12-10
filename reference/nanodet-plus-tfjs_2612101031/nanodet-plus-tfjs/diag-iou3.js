const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
function computeIoU(a,b){const ix1=Math.max(a[0],b[0]),iy1=Math.max(a[1],b[1]),ix2=Math.min(a[2],b[2]),iy2=Math.min(a[3],b[3]);const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1),inter=iw*ih;const aa=Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1]),ab=Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1]);const u=aa+ab-inter;return u>0?inter/u:0;}
const { train } = listSamples(config);
const priors=buildCenterPriors(config);
const size=416, regMax=7;
const s=train[0];
const gts=s.boxes.map(b=>({label:b.label,x1:(b.cx-b.w/2)*size,y1:(b.cy-b.h/2)*size,x2:(b.cx+b.w/2)*size,y2:(b.cy+b.h/2)*size}));
console.log('GT 框:');
for(const g of gts) console.log(`  类${g.label} [${g.x1.toFixed(0)},${g.y1.toFixed(0)},${g.x2.toFixed(0)},${g.y2.toFixed(0)}] w=${(g.x2-g.x1).toFixed(0)} h=${(g.y2-g.y1).toFixed(0)}`);
// 统计每个 GT 的候选与 IoU 分布
for(const g of gts){
  const gw=g.x2-g.x1, gh=g.y2-g.y1;
  const valid=[];
  for(let i=0;i<priors.length;i++){
    const st=priors[i][2];
    if(st>Math.max(gw,gh)*2.0) continue;
    const cx=priors[i][0],cy=priors[i][1];
    if(cx<g.x1||cx>g.x2||cy<g.y1||cy>g.y2) continue;
    const dl=(cx-g.x1)/st,dt=(cy-g.y1)/st,dr=(g.x2-cx)/st,db=(g.y2-cy)/st;
    if(Math.max(dl,dt,dr,db)>regMax) continue;
    const vb=[cx-st/2,cy-st/2,cx+st/2,cy+st/2];
    valid.push({i, st, iou:computeIoU(vb,[g.x1,g.y1,g.x2,g.y2])});
  }
  const ious=valid.map(v=>v.iou).sort((a,b)=>b-a);
  const topk=ious.slice(0,13);
  const sum=topk.reduce((s,v)=>s+v,0);
  console.log(`类${g.label}: 候选${valid.length} IoU[min=${ious[ious.length-1].toFixed(3)} max=${ious[0].toFixed(3)}] top13和=${sum.toFixed(3)} dynamicK=${Math.max(5,Math.floor(sum))}`);
}
