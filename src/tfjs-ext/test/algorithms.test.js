'use strict';

const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { tf, setup } = require('./helpers');
const alg = require('../src/algorithms');

before(setup);
after(() => tf.disposeVariables());

function squareMask(size, cx, cy, w, h) {
  const mask = [];
  for (let y = 0; y < h; y++) {
    const row = [];
    for (let x = 0; x < w; x++) {
      row.push(Math.abs(x - cx) < size / 2 && Math.abs(y - cy) < size / 2 ? 1 : 0);
    }
    mask.push(row);
  }
  return mask;
}

test('EMA 收敛到目标值并可回写', () => {
  const v = tf.variable(tf.scalar(0));
  const ema = new alg.ModelEMA([v], { decay: 0.5, warmup: false });
  for (let i = 0; i < 20; i++) {
    v.assign(tf.scalar(10));
    ema.update([v]);
  }
  assert.ok(Math.abs(ema.shadows[0].dataSync()[0] - 10) < 0.01);
  v.assign(tf.scalar(0));
  ema.applyTo([v]);
  assert.ok(v.dataSync()[0] > 9.9);
  ema.dispose();
  v.dispose();
});

test('featureLoss 支持 mse/l1/huber', () => {
  const a = tf.tensor1d([1, 2]);
  const b = tf.tensor1d([2, 4]);
  assert.equal(alg.featureLoss(a, b, { loss: 'mse' }).dataSync()[0], 2.5);
  assert.equal(alg.featureLoss(a, b, { loss: 'l1' }).dataSync()[0], 1.5);
  assert.ok(Math.abs(alg.featureLoss(a, b, { loss: 'huber', delta: 1 }).dataSync()[0] - 1.0) < 1e-6);
  [a, b].forEach((t) => t.dispose());
});

test('无标签特征蒸馏让线性学生逼近教师', () => {
  const x = tf.tensor2d([[1], [2], [3], [4]]);
  const w = tf.variable(tf.scalar(0));
  const optimizer = tf.train.sgd(0.1);
  const history = alg.distill({
    inputs: x,
    studentForward: () => tf.mul(x, w),
    teacherForward: () => tf.mul(x, 3),
    variables: [w],
    optimizer,
    steps: 150,
    loss: 'mse',
  });
  assert.ok(Math.abs(w.dataSync()[0] - 3) < 0.1, `w=${w.dataSync()[0]}`);
  assert.ok(history[history.length - 1] < history[0]);
  x.dispose(); w.dispose();
});

test('stabilityScore 与 box NMS', () => {
  const soft = [[0, 1, 2], [0, 1, 2], [0, 1, 2]];
  assert.ok(Math.abs(alg.stabilityScore(soft, 1, 0) - 1 / 3) < 1e-6);
  const candidates = [
    { score: 0.9, box: [0, 0, 10, 10] },
    { score: 0.8, box: [1, 1, 9, 9] },
    { score: 0.7, box: [20, 20, 30, 30] },
  ];
  assert.equal(alg.nms(candidates, 0.5).length, 2);
});

test('generateMasks 网格预测 + 面积/稳定性过滤 + NMS', async () => {
  const w = 32, h = 32;
  const predictor = async (points) => ({
    masks: tf.tensor3d(points.map((p) => squareMask(6, p.x, p.y, w, h))),
    scores: points.map(() => 0.99),
  });
  const masks = await alg.generateMasks({
    predict: predictor,
    width: w,
    height: h,
    pointsPerSide: 4,
    pointsPerBatch: 8,
    predIoUThresh: 0.9,
    stabilityScoreThresh: 0,
    boxNmsThresh: 0.1,
    minArea: 1,
  });
  assert.equal(masks.length, 16);
  assert.ok(masks[0].area > 0);
});

test('generateMasks 对同一掩码去重', async () => {
  const w = 32, h = 32;
  const fixed = squareMask(8, 16, 16, w, h);
  const predictor = async (points) => ({
    masks: tf.tensor3d(points.map(() => fixed)),
    scores: points.map(() => 0.99),
  });
  const masks = await alg.generateMasks({
    predict: predictor, width: w, height: h, pointsPerSide: 3,
    predIoUThresh: 0.9, stabilityScoreThresh: 0, boxNmsThresh: 0.5,
  });
  assert.equal(masks.length, 1);
});

test('跨帧跟踪按提示点更新掩码', async () => {
  let call = 0;
  const w = 40, h = 40;
  const tracker = new alg.MaskTracker({
    predict: async (points) => {
      call += 1;
      const p = points.find((q) => q.label === 1);
      const mask = squareMask(8, p.x + 4, p.y, w, h);
      return { masks: tf.tensor3d([mask, mask]), scores: [0.6, 0.9] };
    },
    minScore: 0.5,
  });
  tracker.reset(squareMask(8, 10, 20, w, h));
  const step1 = await tracker.step();
  assert.equal(step1.updated, true);
  assert.ok(alg.maskCentroid(step1.mask).x > 12);
  const step2 = await tracker.step();
  assert.ok(alg.maskCentroid(step2.mask).x > alg.maskCentroid(step1.mask).x);
  assert.equal(call, 2);
});

test('mathAttention 与 chunkedAttention 数值一致（含 causal）', () => {
  const q = tf.randomNormal([1, 2, 6, 4], 0, 1, 'float32', 11);
  const k = tf.randomNormal([1, 2, 6, 4], 0, 1, 'float32', 12);
  const v = tf.randomNormal([1, 2, 6, 4], 0, 1, 'float32', 13);
  for (const causal of [false, true]) {
    const a = alg.mathAttention(q, k, v, { causal });
    const b = alg.chunkedAttention(q, k, v, { causal, chunkSize: 2 });
    const diff = tf.max(tf.abs(tf.sub(a, b))).dataSync()[0];
    assert.ok(diff < 1e-4, `causal=${causal} diff=${diff}`);
    a.dispose(); b.dispose();
  }
  [q, k, v].forEach((t) => t.dispose());
});

test('AttentionScheduler 按后端选择并回退', () => {
  const s = new alg.AttentionScheduler({ backend: 'cpu' });
  assert.equal(s.choose({ seqLen: 1024 }), 'sdpa');
  s.backend = 'webgpu';
  assert.equal(s.choose({ seqLen: 1024 }), 'flash');
  s.register('flash', () => { throw new Error('kernel missing'); }, { backends: ['webgpu'], minSeq: 0 });
  s.order = ['flash', 'sdpa'];
  const q = tf.randomNormal([1, 1, 4, 4]);
  const out = s.run(q, q, q, { backend: 'webgpu' });
  assert.deepEqual(out.shape, [1, 1, 4, 4]);
  [q, out].forEach((t) => t.dispose());
});

test('逐通道量化误差与量化矩阵选择', () => {
  const w = tf.tensor1d([-1, -0.5, 0, 0.5, 1]);
  const q = alg.affineQuantize(w, { bits: 8 });
  const err = alg.quantizationError(w, q.dequantized);
  assert.ok(err.max < 0.01, `err=${err.max}`);
  const matrix = new alg.QuantizationMatrix();
  assert.equal(matrix.choose({ backend: 'cpu', maxError: 1e-2 }), 'int8');
  assert.equal(matrix.choose({ backend: 'webgpu', maxError: 1e-1 }), 'q4f16');
  [w, q.scale, q.zeroPoint, q.quantized, q.dequantized].forEach((t) => t.dispose());
});
