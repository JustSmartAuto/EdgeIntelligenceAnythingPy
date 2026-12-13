// demo/node-demo.js —— 构建 YOLO26n，校验层数/参数量并跑一次前向
'use strict';
const path = require('path');
const tf = require('@tensorflow/tfjs');
const YOLO26 = require(path.join(__dirname, '..', 'index.js'));

// 官方 yaml 注释给出的目标值（n 尺度）
const EXPECTED = { layers: 260, params: 2572280 };

(async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  const yamlPath = path.join(__dirname, '..', 'configs', 'yolo26.yaml');
  const model = await YOLO26.buildFromYaml(yamlPath, { scale: 'n' });
  const s = model.summary();

  console.log('scale      :', model.scale);
  console.log('layers     :', s.layerCount, '(expect', EXPECTED.layers + ')');
  console.log('params     :', s.totalParams.toLocaleString(), '(expect', EXPECTED.params.toLocaleString() + ')');
  console.log('nc/reg_max :', model.nc, '/', model.reg_max, 'end2end:', model.end2end);
  console.log('strides    :', model.detect.stride.join(', '));

  const layerOk = s.layerCount === EXPECTED.layers;
  const paramOk = s.totalParams === EXPECTED.params;
  console.log('CHECK layers:', layerOk ? 'PASS' : 'FAIL');
  console.log('CHECK params:', paramOk ? 'PASS' : 'FAIL', paramOk ? '' : ('(diff ' + (s.totalParams - EXPECTED.params) + ')'));

  // 小尺寸前向，仅验证 shape（CPU 后端，避免大分辨率耗时）
  const out = tf.tidy(() => {
    const x = tf.zeros([1, 64, 64, 3]);
    return model.forward(x);
  });
  console.log('forward output shape:', out.shape);
  out.dispose();

  model.dispose();
  if (!layerOk || !paramOk) process.exitCode = 1;
})();
