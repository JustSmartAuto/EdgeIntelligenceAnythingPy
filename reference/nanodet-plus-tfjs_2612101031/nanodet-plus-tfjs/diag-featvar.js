const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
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
        out[i + c] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy - 128) / 128;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { train } = listSamples(config);
  // 取两张不同训练图
  const feats = [];
  for (const idx of [0, 5]) {
    const decoded = decodeImage(train[idx].filePath);
    const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
    const sub = tf.model({ inputs: model.inputs, outputs: model.getLayer('head/merge').output });
    const y = sub.predict(xt);
    const a = await y.array();
    feats.push(a[0]); // [N,36]
    xt.dispose(); y.dispose(); sub.dispose();
  }
  const N = feats[0].length;
  // 空间变化：同一图内不同 prior 的 cls 差异
  let img0Var = 0, img1Var = 0;
  for (let c=0;c<4;c++){
    let m0=0,m1=0; for(let i=0;i<N;i++){m0+=feats[0][i][c];m1+=feats[1][i][c];} m0/=N;m1/=N;
    let v0=0,v1=0; for(let i=0;i<N;i++){v0+=(feats[0][i][c]-m0)**2;v1+=(feats[1][i][c]-m1)**2;}
    img0Var+=Math.sqrt(v0/N); img1Var+=Math.sqrt(v1/N);
  }
  console.log('图0 cls 空间 std(4类合计)=', img0Var.toFixed(4));
  console.log('图1 cls 空间 std(4类合计)=', img1Var.toFixed(4));
  // 图像间差异
  let d=0; for(let i=0;i<N;i++) for(let c=0;c<4;c++) d=Math.max(d,Math.abs(feats[0][i][c]-feats[1][i][c]));
  console.log('两图 cls logits maxDiff=', d.toFixed(4));
})();
