const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
const { buildCenterPriors, multiclassNms } = require('./src/detectUtil');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const fy = (y + 0.5) * (sh / size) - 0.5;
    const sy0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const sy1 = Math.max(0, Math.min(sh - 1, sy0 + 1));
    const wy = Math.max(0, Math.min(1, fy - sy0));
    for (let x = 0; x < size; x++) {
      const fx = (x + 0.5) * (sw / size) - 0.5;
      const sx0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const sx1 = Math.max(0, Math.min(sw - 1, sx0 + 1));
      const wx = Math.max(0, Math.min(1, fx - sx0));
      const i = (y * size + x) * 3;
      for (let c = 0; c < 3; c++) {
        const p00 = data[(sy0 * sw + sx0) * 4 + c], p10 = data[(sy0 * sw + sx1) * 4 + c];
        const p01 = data[(sy1 * sw + sx0) * 4 + c], p11 = data[(sy1 * sw + sx1) * 4 + c];
        out[i + c] = (p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const size = config.inputSize, N = buildCenterPriors(config).length, C = config.numClasses;
  const regCh = 4 * (config.head.regMax + 1);
  const dir = config.trainDir;
  const files = fs.readdirSync(dir).filter(f=>/\.(jpe?g|png)$/i.test(f)).sort();
  const priors = buildCenterPriors(config);
  let totMax = 0;
  for (const f of files) {
    const decoded = decodeImage(path.join(dir, f));
    const xt = tf.tensor4d(preprocess(decoded, size), [1, size, size, 3]);
    const pred = model.predict(xt);
    const arr = Array.isArray(pred) ? pred[0] : pred;
    const main = arr.rank === 3 ? arr.slice([0,0,0],[1,N,36]).reshape([N,36]) : arr;
    const scores = tf.sigmoid(main.slice([0,0],[N,C]));
    const s = await scores.array();
    let mx = 0, mxI = 0;
    for (let i=0;i<N;i++) for (let c=0;c<C;c++) if (s[i][c]>mx){mx=s[i][c];mxI=i;}
    totMax += mx;
    // 解码该最大分数框
    const reg = main.slice([0,C],[N,regCh]);
    const sm = tf.softmax(reg.reshape([N,4,config.head.regMax+1]),2);
    const proj = tf.linspace(0,config.head.regMax,config.head.regMax+1).reshape([1,1,config.head.regMax+1]);
    const dis = sm.mul(proj).sum(2).mul(tf.tensor1d(priors.map(p=>p[2]),'float32').reshape([N,1]));
    const pts = tf.tensor2d(priors.map(p=>[p[0],p[1]]),[N,2],'float32');
    const boxes = tf.concat([
      pts.slice([0,0],[N,1]).sub(dis.slice([0,0],[N,1])),
      pts.slice([0,1],[N,1]).sub(dis.slice([0,1],[N,1])),
      pts.slice([0,0],[N,1]).add(dis.slice([0,2],[N,1])),
      pts.slice([0,1],[N,1]).add(dis.slice([0,3],[N,1])),
    ],1).arraySync();
    console.log(`${f}: maxScore=${mx.toFixed(4)} prior=${mxI} box=[${boxes[mxI].map(v=>v.toFixed(0)).join(',')}]`);
    xt.dispose(); main.dispose(); scores.dispose(); reg.dispose(); sm.dispose(); dis.dispose(); pts.dispose();
  }
  console.log(`\n训练集平均 maxScore=${(totMax/files.length).toFixed(4)}`);
})();
