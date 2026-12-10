const { config } = require('./config');
const { listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
// 复刻 assignTargets（静态）逻辑
function computeIoU(a,b){const ix1=Math.max(a[0],b[0]),iy1=Math.max(a[1],b[1]),ix2=Math.min(a[2],b[2]),iy2=Math.min(a[3],b[3]);const iw=Math.max(0,ix2-ix1),ih=Math.max(0,iy2-iy1);const inter=iw*ih;const aa=Math.max(0,a[2]-a[0])*Math.max(0,a[3]-a[1]),ab=Math.max(0,b[2]-b[0])*Math.max(0,b[3]-b[1]);const u=aa+ab-inter;return u>0?inter/u:0;}
const { train } = listSamples(config);
const priors = buildCenterPriors(config);
const N = priors.length, C = 4, size = config.inputSize;
const s = train[0];
const gts = s.boxes.map(b=>({label:b.label, x1:(b.cx-b.w/2)*size, y1:(b.cy-b.h/2)*size, x2:(b.cx+b.w/2)*size, y2:(b.cy+b.h/2)*size}));
console.log('GT(416坐标):', gts.map(g=>({label:g.label, x1:g.x1.toFixed(0), y1:g.y1.toFixed(0), x2:g.x2.toFixed(0), y2:g.y2.toFixed(0)})));
const labels = new Int32Array(N).fill(C);
for (let i=0;i<N;i++){
  const cx=priors[i][0], cy=priors[i][1];
  for (const g of gts){ if(cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2){ labels[i]=g.label; break; } }
}
const counts = {};
for (const l of labels) counts[l]=(counts[l]||0)+1;
console.log('分配结果:', counts);
// 每个 GT 覆盖多少先验
for (const g of gts){
  let n=0; for (let i=0;i<N;i++){const cx=priors[i][0],cy=priors[i][1]; if(cx>=g.x1&&cx<=g.x2&&cy>=g.y1&&cy<=g.y2)n++;}
  console.log(`GT label=${g.label} 覆盖先验数=${n}`);
}
