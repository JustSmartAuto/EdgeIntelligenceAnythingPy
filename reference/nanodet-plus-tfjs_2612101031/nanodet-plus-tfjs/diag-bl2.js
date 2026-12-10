const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { buildNanoDetPlus } = require('./src/nanodet');
const { buildCenterPriors } = require('./src/detectUtil');
require('./src/nanodet');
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
  const size = config.inputSize, N = buildCenterPriors(config).length, C = 4, regMax = 7, regCh = 32;
  console.log('N =', N);
  const xt = tf.randomNormal([4, size, size, 3]);
  const preds = model.apply(xt, { training: true });
  const arr = Array.isArray(preds) ? preds[0] : preds;
  const B = arr.shape[0];
  const p = arr.rank === 3 ? arr.slice([0,0,0],[B,N,C+regCh]).reshape([B,N,C+regCh]) : arr;
  const priors = buildCenterPriors(config);
  const priorsT = tf.tensor2d(priors, [N,4], 'float32').reshape([1,N,4]);
  const regPred = p.slice([0,0,C],[B,N,regCh]);
  const regSoftmax = tf.softmax(regPred.reshape([B,N,4,regMax+1]),3);
  const project = tf.linspace(0,regMax,regMax+1).reshape([1,1,1,regMax+1]);
  const disPred = regSoftmax.mul(project).sum(3).mul(priorsT.slice([0,0,2],[1,N,1]));
  const pts = priorsT.slice([0,0,0],[1,N,2]);
  const decoded = tf.concat([pts.sub(disPred.slice([0,0,0],[B,N,2])), pts.add(disPred.slice([0,0,2],[B,N,2]))],2);
  const bboxTargets = new Float32Array(B*N*4);
  for (let i=0;i<B*N;i++){ bboxTargets[i*4]=50; bboxTargets[i*4+1]=50; bboxTargets[i*4+2]=150; bboxTargets[i*4+3]=150; }
  const bboxT = tf.tensor2d(bboxTargets,[B,N*4],'float32').reshape([B,N,4]);
  const g = giou(decoded, bboxT);
  console.log('giou shape:', g.shape, 'sample:', Array.from(g.slice([0,0],[1,4]).dataSync()).map(v=>v.toFixed(3)).join(','));
  console.log('OK');
})();
