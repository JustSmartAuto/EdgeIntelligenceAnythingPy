const { config } = require('./config');
const { listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
function computeIoU(a,b){const ix1=Math.max(a[0],b[0]),iy1=Math.max(a[1],b[1]),ix2=Math.min(a[2],b[2]),iy2=Math.min(a[3],b[3]);const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1);const inter=iw*ih;const aa=Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1]),ab=Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1]);const u=aa+ab-inter;return u>0?inter/u:0;}
const { train } = listSamples(config);
const priors = buildCenterPriors(config);
const N = priors.length, C = 4, size = config.inputSize;
const s = train[0];
const gts = s.boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
const iousAll = [];
for (let i=0;i<N;i++){
  const cx=priors[i][0], cy=priors[i][1];
  for (const g of gts){
    if (cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2){
      const st = priors[i][2];
      const vb = [priors[i][0]-st/2, priors[i][1]-st/2, priors[i][0]+st/2, priors[i][1]+st/2];
      iousAll.push(computeIoU(vb, [g.x1,g.y1,g.x2,g.y2]));
      break;
    }
  }
}
iousAll.sort((a,b)=>b-a);
console.log('修正先验后 IoU 分布: 数量=', iousAll.length);
console.log('  最大=', iousAll[0].toFixed(3), '中位=', iousAll[Math.floor(iousAll.length/2)].toFixed(3), '最小=', iousAll[iousAll.length-1].toFixed(3));
console.log('  平均=', (iousAll.reduce((a,b)=>a+b,0)/iousAll.length).toFixed(3));
console.log('  IoU>=0.3 的数量=', iousAll.filter(v=>v>=0.3).length);
console.log('  IoU>=0.5 的数量=', iousAll.filter(v=>v>=0.5).length);
