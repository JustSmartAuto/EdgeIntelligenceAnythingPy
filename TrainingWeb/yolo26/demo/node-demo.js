// demo/node-demo.js —— 构建 YOLO26n，校验参数量并跑一次前向（冒烟测试）
'use strict';
const path = require('path');
const tf = require('@tensorflow/tfjs');
const YOLO26 = require(path.join(__dirname, '..', 'index.js'));

// 官方 yaml 注释给出的目标值（n 尺度）：
//   参数量 2,572,280 是结构正确性的硬指标（与 ultralytics 真实模型逐位一致）。
//   "260 layers" 是 ultralytics 对叶子 nn.Module 的计数（含 BN/SiLU 独立子模块）；
//   本实现把 BN+激活折叠进 Conv 模块，故叶子计数口径不同，仅作信息展示。
const EXPECTED = { params: 2572280, topLayers: 24 };

// 递归统计：全部模块数 / 叶子模块数（_subs 为空）
function countModules(mod) {
  let total = 1, leaf = (mod._subs || []).length === 0 ? 1 : 0;
  for (const s of (mod._subs || [])) {
    const c = countModules(s);
    total += c.total; leaf += c.leaf;
  }
  return { total, leaf };
}

(async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  const yamlPath = path.join(__dirname, '..', 'configs', 'yolo26.yaml');
  const model = await YOLO26.buildFromYaml(yamlPath, { scale: 'n' });
  const s = model.summary();
  const mc = countModules(model);

  console.log('scale        :', model.scale);
  console.log('top layers   :', s.layerCount, '(expect', EXPECTED.topLayers + ')');
  console.log('all modules  :', mc.total, '| leaf modules:', mc.leaf);
  console.log('params       :', s.totalParams.toLocaleString(),
    '(expect', EXPECTED.params.toLocaleString() + ')');
  console.log('nc/reg_max   :', model.nc, '/', model.reg_max, 'end2end:', model.end2end);
  console.log('strides      :', model.detect.stride.join(', '));

  const layerOk = s.layerCount === EXPECTED.topLayers;
  const paramOk = s.totalParams === EXPECTED.params;
  const strideOk = model.detect.stride.join(',') === '8,16,32';
  console.log('CHECK top layers :', layerOk ? 'PASS' : 'FAIL');
  console.log('CHECK params     :', paramOk ? 'PASS' : 'FAIL',
    paramOk ? '' : ('(diff ' + (s.totalParams - EXPECTED.params) + ')'));
  console.log('CHECK strides    :', strideOk ? 'PASS' : 'FAIL');

  // 小尺寸前向，仅验证 shape（CPU 后端，避免大分辨率耗时）
  const out = tf.tidy(() => {
    const x = tf.zeros([1, 64, 64, 3]);
    return model.forward(x);
  });
  const shape = Array.isArray(out) ? out.map((t) => t.shape) : out.shape;
  console.log('forward output shape:', JSON.stringify(shape));
  // end2end 推理输出应为 [B, k, 6]
  const fwdOk = !Array.isArray(out) && out.shape.length === 3 && out.shape[2] === 6;
  console.log('CHECK forward    :', fwdOk ? 'PASS' : 'FAIL');
  if (Array.isArray(out)) out.forEach((t) => t.dispose()); else out.dispose();

  model.dispose();
  if (!(layerOk && paramOk && strideOk && fwdOk)) process.exitCode = 1;
  else console.log('\nALL CHECKS PASSED');
})();
