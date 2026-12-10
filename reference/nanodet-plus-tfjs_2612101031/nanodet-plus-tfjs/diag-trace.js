const tf = require('@tensorflow/tfjs');
const path = require('path');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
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
        out[i + c] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy - 128) / 128;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const { model } = buildNanoDetPlus(config, { forTraining: false });
  const { train } = listSamples(config);
  const decoded = decodeImage(train[0].filePath);
  const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
  // 用子模型逐段
  const names = ['backbone/conv1/act','backbone/maxpool','backbone/stage2/block0/cat','backbone/stage2/block3/cat','backbone/stage3/block7/cat','backbone/stage4/block3/cat','fpn/reduce0','fpn/td0/b0/ghost1/cat','fpn/bu0/b0/ghost1/cat','fpn/extraAdd0','head/cls0_conv0/pwact','head/cls0_conv1/pwact','head/cls0/pred','head/merge'];
  for (const n of names) {
    const layer = model.getLayer(n);
    if (!layer) { console.log('缺失', n); continue; }
    const sub = tf.model({ inputs: model.inputs, outputs: layer.output });
    const y = sub.predict(xt);
    const d = y.dataSync();
    let mn=1e9,mx=-1e9,sum=0,abs=0;
    for (const v of d){ if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; abs+=Math.abs(v); }
    console.log(`${n} [${y.shape}] min=${mn.toFixed(3)} max=${mx.toFixed(3)} mean=${(sum/d.length).toFixed(4)} mean|v|=${(abs/d.length).toFixed(4)}`);
    y.dispose(); sub.dispose();
  }
})();
