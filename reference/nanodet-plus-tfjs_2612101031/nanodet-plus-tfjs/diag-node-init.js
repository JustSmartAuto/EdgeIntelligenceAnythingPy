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
  console.log('输入尺寸:', decoded.width, 'x', decoded.height);
  const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
  console.log('输入统计: min=', Math.min(xt.dataSync()).toFixed(1), 'max=', Math.max(xt.dataSync()).toFixed(1), 'mean=', (xt.dataSync().reduce((a,b)=>a+b,0)/xt.dataSync().length).toFixed(1));
  // 逐层看输出
  let y = xt;
  const layers = m.layers;
  for (let i = 0; i < layers.length; i++) {
    y = layers[i].apply(y);
    if (['Conv2D','DepthwiseConv2D','BatchNormalization','LeakyReLU','GlobalAveragePooling2D','FlattenSpatial','Concatenate','Add'].includes(layers[i].getClassName())) {
      const s = y.shape;
      if (i < 12 || i > layers.length - 8) {
        const d = y.dataSync();
        let mn=1e9,mx=-1e9,sum=0;
        for (const v of d){ if(v<mn)mn=v; if(v>mx)mx=v; sum+=v; }
        console.log(`L${i} ${layers[i].name} [${s}] min=${mn.toFixed(3)} max=${mx.toFixed(3)} mean=${(sum/d.length).toFixed(4)}`);
      }
    }
  }
})();
