const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
const jpeg = require('jpeg-js');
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
  console.log('模型 outputs:', model.outputs.map(o => `${o.name} [${o.shape}]`));
  const files = ['img_00001.jpg','img_00004.jpg'];
  for (const f of files) {
    const decoded = decodeImage(require('path').join(config.testDir, f));
    const xt = tf.tensor4d(preprocess(decoded, config.inputSize), [1, config.inputSize, config.inputSize, 3]);
    const pred = model.predict(xt);
    console.log(`\n${f}: predict 返回 ${Array.isArray(pred)?'数组 len='+pred.length:'单张量'}`);
    const arr = Array.isArray(pred) ? pred : [pred];
    for (let i=0;i<arr.length;i++) {
      console.log(`  输出[${i}] shape=[${arr[i].shape}]`);
      const a = await arr[i].array();
      // 打印第一个样本前3个先验的 cls 部分
      const flat = arr[i].rank===3 ? a[0] : a;
      console.log('  样本0 prior0:', JSON.stringify(flat[0]));
      console.log('  样本0 prior1:', JSON.stringify(flat[1]));
    }
    xt.dispose();
  }
})();
