const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const jpeg = require('jpeg-js');
const { config, ROOT } = require('./config');
const { decodeImage } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
const { fileSystemHandler } = require('./src/io');
const { buildNanoDetPlus } = require('./src/nanodet');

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
        const p00 = data[(sy0 * sw + sx0) * 4 + c];
        const p10 = data[(sy0 * sw + sx1) * 4 + c];
        const p01 = data[(sy1 * sw + sx0) * 4 + c];
        const p11 = data[(sy1 * sw + sx1) * 4 + c];
        const top = p00 * (1 - wx) + p10 * wx;
        const bottom = p01 * (1 - wx) + p11 * wx;
        out[i + c] = ((top * (1 - wy) + bottom * wy) - 128) / 128;
      }
    }
  }
  return out;
}

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const size = config.inputSize;
  const N = buildCenterPriors(config).length;
  const dir = config.testDir;
  const files = fs.readdirSync(dir).filter(f=>/\.(jpe?g|png)$/i.test(f)).sort();
  for (const f of files) {
    const decoded = decodeImage(path.join(dir, f));
    const input = preprocess(decoded, size);
    const xt = tf.tensor4d(input, [1, size, size, 3]);
    const pred = model.predict(xt);
    const predArr = Array.isArray(pred) ? pred[0] : pred;
    const main = predArr.rank === 3 ? predArr.slice([0,0,0],[1,N,36]).reshape([N,36]) : predArr;
    const C = config.numClasses;
    const cls = main.slice([0,0],[N,C]);
    const scores = tf.sigmoid(cls);
    const arr = await scores.array();
    let maxS = 0, sumS = 0, maxIdx = 0;
    const perClassMax = new Array(C).fill(0);
    const perClassMean = new Array(C).fill(0);
    for (let i=0;i<N;i++){
      for (let c=0;c<C;c++){
        const v = arr[i][c];
        sumS += v;
        if (v > maxS) { maxS = v; maxIdx = i*C+c; }
        if (v > perClassMax[c]) perClassMax[c] = v;
        perClassMean[c] += v;
      }
    }
    // 统计 logits 分布
    const logitsArr = await cls.array();
    let lmin=1e9,lmax=-1e9,lsum=0;
    for (let i=0;i<N;i++) for (let c=0;c<C;c++){const v=logitsArr[i][c]; if(v<lmin)lmin=v; if(v>lmax)lmax=v; lsum+=v;}
    console.log(`${f}: maxScore=${maxS.toFixed(4)} meanScore=${(sumS/(N*C)).toFixed(4)} logits[${lmin.toFixed(2)},${lmax.toFixed(2)}] mean=${(lsum/(N*C)).toFixed(3)}`);
    console.log(`  perClassMax: ${perClassMax.map(v=>v.toFixed(3)).join(' ')}  perClassMean: ${perClassMean.map(v=>(v/N).toFixed(3)).join(' ')}`);
    xt.dispose(); main.dispose(); cls.dispose(); scores.dispose();
  }
}
main().catch(e=>{console.error(e); process.exitCode=1;});
