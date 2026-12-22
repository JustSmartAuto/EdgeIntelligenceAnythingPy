// 演示基座模型：单链 tinyCNN（适配 chain 模式）与分支 branchNet（适配 head 模式）。
// 真实产线基座可直接传 model.json 目录，由 common.loadLayersModelFromDir 加载。
'use strict';
const tf = (typeof window !== 'undefined' && window.tf) || require('@tensorflow/tfjs');
const { loadLayersModelFromDir } = require('./common');

function buildTinyCNN(opts = {}) {
  const inputSize = opts.inputSize || 64;
  const classes = opts.classes || 3;
  // 固定初始化种子，保证不同机器/多次运行可复现（基座本身不参与训练）
  const init = () => tf.initializers.glorotUniform({ seed: opts.seed || 42 });
  const model = tf.sequential({ name: 'base_tinycnn' });
  model.add(tf.layers.conv2d({
    filters: 8, kernelSize: 3, padding: 'same', activation: 'relu',
    kernelInitializer: init(),
    inputShape: [inputSize, inputSize, 3], name: 'conv_1',
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool_1' }));
  model.add(tf.layers.conv2d({
    filters: 16, kernelSize: 3, padding: 'same', activation: 'relu',
    kernelInitializer: init(), name: 'conv_2',
  }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool_2' }));
  model.add(tf.layers.conv2d({
    filters: 32, kernelSize: 3, padding: 'same', activation: 'relu',
    kernelInitializer: init(), name: 'conv_3',
  }));
  model.add(tf.layers.globalAveragePooling2d({ name: 'gap' }));
  model.add(tf.layers.dense({
    units: 64, activation: 'relu', kernelInitializer: init(), name: 'fc_1',
  }));
  model.add(tf.layers.dense({
    units: classes, activation: 'softmax', kernelInitializer: init(), name: 'fc_out',
  }));
  return model;
}

// 双分支结构：chain 模式会因分支被拒绝，用来验证 head 模式
function buildBranchNet(opts = {}) {
  const inputSize = opts.inputSize || 64;
  const classes = opts.classes || 3;
  const init = () => tf.initializers.glorotUniform({ seed: opts.seed || 42 });
  const input = tf.input({ shape: [inputSize, inputSize, 3], name: 'image' });
  const branchA = tf.layers.conv2d({
    filters: 8, kernelSize: 3, padding: 'same', activation: 'relu',
    kernelInitializer: init(), name: 'branch_a_conv',
  }).apply(input);
  const branchB = tf.layers.conv2d({
    filters: 8, kernelSize: 5, padding: 'same', activation: 'relu',
    kernelInitializer: init(), name: 'branch_b_conv',
  }).apply(input);
  const merged = tf.layers.concatenate({ name: 'merge' }).apply([branchA, branchB]);
  const pooled = tf.layers.globalAveragePooling2d({ name: 'gap' }).apply(merged);
  const hidden = tf.layers.dense({
    units: 32, activation: 'relu', kernelInitializer: init(), name: 'fc_hidden',
  }).apply(pooled);
  const output = tf.layers.dense({
    units: classes, activation: 'softmax', kernelInitializer: init(), name: 'fc_out',
  }).apply(hidden);
  return tf.model({ inputs: input, outputs: output, name: 'base_branchnet' });
}

async function loadBase(spec, opts = {}) {
  if (!spec || spec === 'tinycnn') return buildTinyCNN(opts);
  if (spec === 'branchnet') return buildBranchNet(opts);
  return loadLayersModelFromDir(spec);
}

module.exports = { buildTinyCNN, buildBranchNet, loadBase };
