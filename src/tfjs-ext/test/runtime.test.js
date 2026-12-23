'use strict';

const { test, before } = require('node:test');
const assert = require('node:assert/strict');
const { tf, setup } = require('./helpers');
const runtime = require('../src/runtime/numeric');
const { CapabilityMatrix, createDefaultMatrix, probeCapabilities } = require('../src/runtime/capability');
const { BackendManager, pickBackend } = require('../src/runtime/backend');
const onnx = require('../src/export/onnx-dynamic');
const { benchmark } = require('../src/benchmark/bench');

before(setup);

test('numeric: assertClose / validateNumerical', () => {
  assert.doesNotThrow(() => runtime.assertClose([1, 2], [1, 2 + 1e-7]));
  assert.throws(() => runtime.assertClose([1, 2], [1, 2.1]), /index=1/);
  const report = runtime.validateNumerical('add', (c) => tf.add(c.a, c.b), [
    { name: 'basic', a: tf.tensor1d([1, 2]), b: tf.tensor1d([3, 4]), expected: [4, 6] },
    { name: 'bad', a: tf.tensor1d([1]), b: tf.tensor1d([1]), expected: [3] },
  ]);
  assert.equal(report.passed, false);
  assert.equal(report.cases[0].passed, true);
  assert.equal(report.cases[1].passed, false);
});

test('CapabilityMatrix 支持查询与回退', () => {
  const m = new CapabilityMatrix()
    .register('opA', ['webgpu', 'cpu'])
    .register('opB', ['cpu']);
  assert.equal(m.supports('opA', 'webgpu'), true);
  assert.equal(m.supports('opA', 'webgl'), false);
  assert.equal(m.fallback('opA', ['webgl', 'webgpu', 'cpu']), 'webgpu');
  assert.equal(m.fallback('opB', ['webgpu', 'webgl']), null);
  assert.throws(() => m.require('opB', 'webgpu'), /not supported/);
});

test('probeCapabilities 在 CPU 上探测真实算子', async () => {
  const matrix = createDefaultMatrix();
  const report = await probeCapabilities(tf, matrix, {
    matMul: (t) => t.matMul(t.ones([2, 3]), t.ones([3, 2])),
    conv2d: (t) => t.conv2d(t.ones([1, 4, 4, 1]), t.ones([3, 3, 1, 1]), 1, 'same'),
    softmax: (t) => t.softmax(t.ones([2, 2])),
  });
  assert.equal(report.matMul.ok, true);
  assert.equal(report.conv2d.ok, true);
  assert.equal(report.softmax.ok, true);
  assert.equal(matrix.supports('matMul', 'cpu'), true);
});

test('BackendManager 初始化跳过不可用后端', async () => {
  const calls = [];
  const fake = {
    setBackend: async (b) => { calls.push(b); return b !== 'webgpu'; },
    ready: async () => {},
  };
  const manager = new BackendManager({ tf: fake, order: ['webgpu', 'cpu'] });
  assert.equal(await manager.init(), 'cpu');
  assert.deepEqual(calls, ['webgpu', 'cpu']);
  assert.equal(await manager.run(async (b) => b), 'cpu');
  assert.equal(pickBackend(['webgpu', 'webgl', 'cpu'], ['webgl', 'cpu']), 'webgl');
});

test('ONNX 动态轴配置与 TensorRT profile', () => {
  const config = onnx.samDynamicAxes({ height: 1008, width: 1008, maxPoints: 10 });
  const validation = onnx.validateDynamicAxes(config);
  assert.equal(validation.valid, true, validation.errors.join(';'));
  assert.equal(config.profiles.point_coords.maxShapes, 'point_coords:1x10x2');
  const bad = onnx.validateDynamicAxes({
    inputs: { x: { shape: [1, 3], axes: { 3: 'bad' } } },
    outputs: {},
  });
  assert.equal(bad.valid, false);
});

test('benchmark 返回有限统计量', async () => {
  const stats = await benchmark(() => tf.tidy(() => tf.matMul(tf.ones([8, 8]), tf.ones([8, 8]))), {
    warmup: 1,
    iterations: 3,
  });
  assert.ok(stats.mean >= 0 && stats.median >= 0 && stats.p95 >= stats.median);
  assert.equal(stats.iterations, 3);
});
