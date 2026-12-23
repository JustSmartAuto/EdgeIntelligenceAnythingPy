'use strict';

const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { tf, setup } = require('./helpers');
const ops = require('../src/ops');

before(setup);
after(() => tf.disposeVariables());

test('siluMul 计算 silu(gate)*up', () => {
  const gate = tf.tensor1d([0, 1, -1]);
  const up = tf.tensor1d([2, 3, 4]);
  const out = ops.siluMul(gate, up);
  const expected = [0, 3 * 0.7310586, -4 * 0.2689414];
  out.dataSync().forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-5));
  [gate, up, out].forEach((t) => t.dispose());
});

test('splitSiluMul 与显式 split 等价', () => {
  const x = tf.tensor2d([[1, 2, 3, 4], [0, -1, 2, -3]]);
  const out = ops.splitSiluMul(x);
  const [g, u] = tf.split(x, 2, 1);
  const expected = ops.siluMul(g, u);
  assert.deepEqual(Array.from(out.dataSync()), Array.from(expected.dataSync()));
  [x, g, u, out, expected].forEach((t) => t.dispose());
});

test('layerNorm 默认最后一维', () => {
  const x = tf.tensor1d([1, 2, 3]);
  const out = ops.layerNorm(x);
  const mean = 2, variance = 2 / 3;
  const expected = [1, 2, 3].map((v) => (v - mean) / Math.sqrt(variance + 1e-5));
  out.dataSync().forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-5));
  [x, out].forEach((t) => t.dispose());
});

test('rmsNorm 不减均值', () => {
  const x = tf.tensor1d([3, 4]);
  const out = ops.rmsNorm(x);
  const denom = Math.sqrt((9 + 16) / 2 + 1e-6);
  assert.ok(Math.abs(out.dataSync()[0] - 3 / denom) < 1e-5);
  [x, out].forEach((t) => t.dispose());
});

test('fusedDropoutAddNorm rate=0 等价于 add+norm', () => {
  const x = tf.tensor1d([1, 2, 3]);
  const residual = tf.tensor1d([1, 1, 1]);
  const fused = ops.fusedDropoutAddNorm(x, residual, { rate: 0, training: true });
  const manual = ops.layerNorm(tf.add(x, residual));
  assert.deepEqual(Array.from(fused.dataSync()), Array.from(manual.dataSync()));
  [x, residual, fused, manual].forEach((t) => t.dispose());
});

test('invertedDropout training=false 为恒等', () => {
  const x = tf.tensor1d([1, 2, 3]);
  const out = ops.invertedDropout(x, 0.5, { training: false });
  assert.equal(out, x);
  x.dispose();
});

test('fastNorm 与 layerNorm 数值一致', () => {
  const x = tf.tensor2d([[1, 2, 3], [4, 5, 6]]);
  const a = ops.fastNorm(x, { kind: 'layer' });
  const b = ops.layerNorm(x);
  assert.deepEqual(Array.from(a.dataSync()), Array.from(b.dataSync()));
  [x, a, b].forEach((t) => t.dispose());
});

test('blurPool2d 常量图保持常量并下采样', () => {
  const x = tf.ones([1, 8, 8, 3]);
  const out = ops.blurPool2d(x, { stride: 2 });
  assert.deepEqual(out.shape, [1, 4, 4, 3]);
  out.dataSync().forEach((v) => assert.ok(Math.abs(v - 1) < 1e-5));
  [x, out].forEach((t) => t.dispose());
});

test('dropPath rate=0 恒等，rate>0 只缩放整样本', () => {
  const x = tf.ones([2, 4, 4, 3]);
  assert.equal(ops.dropPath(x, 0), x);
  const out = ops.dropPath(x, 0.5, { training: true, seed: 7 });
  assert.deepEqual(out.shape, x.shape);
  const values = out.dataSync();
  assert.ok(Array.from(values).every((v) => v === 0 || Math.abs(v - 2) < 1e-6));
  [x, out].forEach((t) => t.dispose());
});

test('layerScale 与 GRN', () => {
  const x = tf.ones([1, 2, 2, 3]);
  const scaled = ops.layerScale(x, tf.tensor1d([1, 2, 3]));
  assert.deepEqual(Array.from(scaled.dataSync()), [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3]);
  const grn = ops.grn(tf.mul(x, 2));
  grn.dataSync().forEach((v) => assert.ok(Math.abs(v - 1) < 1e-5));
  [x, scaled, grn].forEach((t) => t.dispose());
});

test('多分支卷积重参数化与逐分支求和一致', () => {
  const input = tf.randomNormal([1, 5, 5, 1], 0, 1, 'float32', 5);
  const w1 = tf.randomNormal([3, 3, 1, 2], 0, 0.2, 'float32', 6);
  const w2 = tf.randomNormal([3, 3, 1, 2], 0, 0.2, 'float32', 7);
  const b1 = tf.tensor1d([0.1, 0.2]);
  const b2 = tf.tensor1d([-0.1, 0.05]);
  const direct = tf.add(
    tf.add(tf.conv2d(input, w1, 1, 'same'), b1),
    tf.add(tf.conv2d(input, w2, 1, 'same'), b2),
  );
  const fused = ops.fuseConvBranches([
    { weight: w1, bias: b1 },
    { weight: w2, bias: b2 },
  ]);
  const result = tf.add(tf.conv2d(input, fused.weight, 1, 'same'), fused.bias);
  const diff = tf.max(tf.abs(tf.sub(direct, result))).dataSync()[0];
  assert.ok(diff < 1e-5, `diff=${diff}`);
  [input, w1, w2, b1, b2, direct, result, fused.weight, fused.bias].forEach((t) => t.dispose());
});

test('Conv+BN 折叠与直接计算一致', () => {
  const input = tf.randomNormal([1, 5, 5, 1], 0, 1, 'float32', 3);
  const weight = tf.randomNormal([3, 3, 1, 2], 0, 0.2, 'float32', 4);
  const bias = tf.tensor1d([0.1, -0.2]);
  const bn = {
    gamma: tf.tensor1d([1.2, 0.8]),
    beta: tf.tensor1d([0.0, 0.1]),
    mean: tf.tensor1d([0.05, -0.1]),
    variance: tf.tensor1d([0.5, 0.3]),
    epsilon: 1e-5,
  };
  const conv = tf.add(tf.conv2d(input, weight, [1, 1], 'same'), bias);
  const direct = tf.add(tf.mul(tf.div(tf.sub(conv, bn.mean), tf.sqrt(tf.add(bn.variance, bn.epsilon))), bn.gamma), bn.beta);
  const fused = ops.fuseConvBatchNorm({ weight, bias, bn });
  const folded = tf.conv2d(input, fused.weight, [1, 1], 'same');
  const result = tf.add(folded, fused.bias);
  const diff = tf.max(tf.abs(tf.sub(direct, result))).dataSync()[0];
  assert.ok(diff < 1e-4, `diff=${diff}`);
  [input, weight, bias, conv, direct, folded, result, fused.weight, fused.bias].forEach((t) => t.dispose());
});
