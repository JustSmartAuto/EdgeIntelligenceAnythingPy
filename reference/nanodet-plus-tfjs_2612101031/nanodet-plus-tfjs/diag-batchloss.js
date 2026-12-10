const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
require('./src/nanodet');
// 复刻 batchLoss 的多样本版本，验证维度
function giou(pred, target) {
  const B = pred.shape[0], N = pred.shape[1], M = B*N;
  const lt = tf.maximum(pred.slice([0,0,0],[B,N,2]), target.slice([0,0,0],[B,N,2]));
  const rb = tf.minimum(pred.slice([0,0,2],[B,N,2]), target.slice([0,0,2],[B,N,2]));
  const wh = rb.sub(lt).clipByValue(0, Infinity);
  const overlap = wh.slice([0,0,0],[B,N,1]).reshape([M]).mul(wh.slice([0,0,1],[B,N,1]).reshape([M]));
  const ap = pred.slice([0,0,2],[B,N,1]).sub(pred.slice([0,0,0],[B,N,1])).reshape([M]).mul(pred.slice([0,0,3],[B,N,1]).sub(pred.slice([0,0,1],[B,N,1])).reshape([M]));
  const ag = target.slice([0,0,2],[B,N,1]).sub(target.slice([0,0,0],[B,N,1])).reshape([M]).mul(target.slice([0,0,3],[B,N,1]).sub(target.slice([0,0,1],[B,N,1])).reshape([M]));
  const union = ap.add(ag).sub(overlap).maximum(1e-6);
  const ious = overlap.div(union);
  const eLt = tf.minimum(pred.slice([0,0,0],[B,N,2]), target.slice([0,0,0],[B,N,2]));
  const eRb = tf.maximum(pred.slice([0,0,2],[B,N,2]), target.slice([0,0,2],[B,N,2]));
  const eWh = eRb.sub(eLt).clipByValue(0, Infinity);
  const eArea = eWh.slice([0,0,0],[B,N,1]).reshape([M]).mul(eWh.slice([0,0,1],[B,N,1]).reshape([M])).maximum(1e-6);
  const gious = ious.sub(eArea.sub(union).div(eArea));
  return tf.ones([M]).sub(gious).reshape([B,N]);
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining: false });
  const size = config.inputSize, N = 3598, C = 4, regMax = 7, regCh = 32;
  const xt = tf.randomNormal([4, size, size, 3]);
  const preds = model.apply(xt, { training: true });
  console.log('preds shape:', preds.shape);
  const arr = Array.isArray(preds) ? preds[0] : preds;
  const B = arr.shape[0];
  const p = arr.rank === 3 ? arr.slice([0,0,0],[B,N,C+regCh]).reshape([B,N,C+regCh]) : arr;
  console.log('p shape:', p.shape);
  // 构造假 targets
  const labels = new Int32Array(B*N).fill(C);
  labels[0]=0; labels[1]=1; labels[N]=2; labels[N+1]=3;
  const iouScores = new Float32Array(B*N); iouScores[0]=0.8; iouScores[1]=0.7; iouScores[N]=0.6; iouScores[N+1]=0.5;
  const bboxTargets = new Float32Array(B*N*4);
  for (let i=0;i<4;i++){ bboxTargets[i*4]=50; bboxTargets[i*4+1]=50; bboxTargets[i*4+2]=150; bboxTargets[i*4+3]=150; }
  const targets = { labels, iouScores, bboxTargets };
  // 简单计算 giou
  const clsPred = p.slice([0,0,0],[B,N,C]);
  const regPred = p.slice([0,0,C],[B,N,regCh]);
  const regSoftmax = tf.softmax(regPred.reshape([B,N,4,regMax+1]),3);
  const project = tf.linspace(0,regMax,regMax+1).reshape([1,1,1,regMax+1]);
  const disPred = regSoftmax.mul(project).sum(3);
  const priorsT = tf.tensor2d(Array.from({length:N},(_,i)=>{const s=config.head.strides[Math.floor(i/(Math.ceil(size/config.head.strides[0])**2))]||8; return [0,0,s];}),[N,4],'float32');
  const decoded = tf.concat([priorsT.slice([0,0],[N,2]).reshape([1,N,2]).sub(disPred.slice([0,0,0],[B,N,2])), priorsT.slice([0,0],[N,2]).reshape([1,N,2]).add(disPred.slice([0,0,2],[B,N,2]))],2);
  const bboxT = tf.tensor2d(bboxTargets,[B,N*4],'float32').reshape([B,N,4]);
  const g = giou(decoded, bboxT);
  console.log('giou shape:', g.shape, 'sample:', Array.from(g.slice([0,0],[1,4]).dataSync()).map(v=>v.toFixed(3)).join(','));
  console.log('OK 维度正确');
})();
