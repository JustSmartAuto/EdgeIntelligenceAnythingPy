const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
const { buildNanoDetPlus } = require('./src/nanodet');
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
  const m = buildNanoDetPlus(config, { forTraining: false }).model;
  const decoded = decodeImage(path.join(config.testDir, 'img_00001.jpg'));
  const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
  // 用子模型逐段前向
  const targets = ['backbone/conv1/conv','backbone/conv1/bn','backbone/stage2/block0/cat','fpn/reduce0','fpn/td0/b0/ghost1/cat','fpn/down0/pwact','head/cls0_conv0/pwact','head/cls0/pred','head/merge'];
  for (const t of targets) {
    const layer = m.getLayer(t);
    if (!layer) { console.log('找不到层', t); continue; }
    const sub = tf.model({ inputs: m.inputs, outputs: layer.output });
    const y = sub.predict(xt);
    const d = y.dataSync();
    let mn=1e9,mx=-1e9,sum=0;
    for (const v of d){ if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; }
    console.log(`${t} [${y.shape}] min=${mn.toFixed(2)} max=${mx.toFixed(2)} mean=${(sum/d.length).toFixed(4)} std≈${Math.sqrt(d.reduce((a,v)=>a+(v-sum/d.length)**2,0)/d.length).toFixed(3)}`);
    y.dispose(); sub.dispose();
  }
})();
