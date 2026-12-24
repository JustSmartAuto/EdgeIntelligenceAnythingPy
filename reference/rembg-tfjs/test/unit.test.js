/**
 * 单元测试：缩放、归一化、掩膜后处理、扣图、图执行器。
 * 这些用例不依赖真实权重，可在任何机器上离线运行。
 */

const assert = require('assert');
const { loadTf } = require('./tf');
const {
  lanczos,
  buildCoeffs,
  resizeLanczos3,
  normalizeRgb,
  resizeLanczos3: resize,
  minMaxNormalize,
  maskFromPrediction,
  postProcessMask,
  naiveCutout,
  putAlphaCutout,
  applyBackgroundColor,
  GraphModel,
  preprocess,
} = require('../src');

const cases = [];
function test(name, fn) {
  cases.push({ name, fn });
}

// ---------- Lanczos ----------
test('lanczos 核在 0 处为 1，在 ±1 处为 0，超出支撑区间为 0', () => {
  assert.ok(Math.abs(lanczos(0) - 1) < 1e-12);
  assert.ok(Math.abs(lanczos(1)) < 1e-12);
  assert.ok(Math.abs(lanczos(2)) < 1e-12);
  assert.strictEqual(lanczos(3), 0);
  assert.strictEqual(lanczos(-4), 0);
});

test('缩放系数归一化且不越界', () => {
  const coeffs = buildCoeffs(7, 3);
  assert.strictEqual(coeffs.length, 3);
  for (const { start, weights } of coeffs) {
    const sum = weights.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1) < 1e-9, `权重和 ${sum}`);
    assert.ok(start >= 0);
    assert.ok(start + weights.length <= 7);
  }
});

test('同尺寸缩放是恒等变换', () => {
  const src = Uint8Array.from([1, 2, 3, 4, 5, 6]);
  const out = resizeLanczos3(src, 2, 1, 2, 1, 3);
  assert.deepStrictEqual(Array.from(out), Array.from(src));
});

test('常量图缩放后仍是同一常量', () => {
  const w = 5;
  const h = 4;
  const src = new Uint8Array(w * h * 3).fill(128);
  const out = resize(src, w, h, 9, 6, 3);
  for (const v of out) assert.ok(Math.abs(v - 128) <= 1, `越界 ${v}`);
});

// ---------- 归一化 ----------
test('归一化按全图最大像素值缩放，与 rembg 的 LUT 一致', () => {
  // 像素最大值为 200，所以 level = v/200
  const rgb = Uint8Array.from([0, 100, 200, 200, 0, 100]);
  const { data } = normalizeRgb(rgb, 2, 1, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
  const expected0 = (0 / 200 - 0.485) / 0.229;
  const expected1 = (100 / 200 - 0.456) / 0.224;
  const expected2 = (200 / 200 - 0.406) / 0.225;
  assert.ok(Math.abs(data[0] - expected0) < 1e-6);
  assert.ok(Math.abs(data[1] - expected1) < 1e-6);
  assert.ok(Math.abs(data[2] - expected2) < 1e-6);
});

test('全黑图不产生除零', () => {
  const { data } = normalizeRgb(new Uint8Array(6), 2, 1, [0, 0, 0], [1, 1, 1]);
  for (const v of data) assert.ok(Number.isFinite(v));
});

// ---------- 后处理 ----------
test('最小最大归一化把区间拉到 [0,1]', () => {
  const out = minMaxNormalize(Float32Array.from([-2, 0, 2]));
  assert.deepStrictEqual(Array.from(out), [0, 0.5, 1]);
});

test('常量预测返回全 0 而不是 NaN', () => {
  const out = minMaxNormalize(Float32Array.from([5, 5, 5]));
  assert.deepStrictEqual(Array.from(out), [0, 0, 0]);
});

test('掩膜按截断取整，与原图尺寸不同时走 Lanczos', () => {
  const pred = Float32Array.from([0, 0.5, 1, 1]);
  const mask = maskFromPrediction(pred, 2, 2, 2, 2);
  assert.deepStrictEqual(Array.from(mask), [0, 127, 255, 255]);
  const big = maskFromPrediction(pred, 2, 2, 4, 4);
  assert.strictEqual(big.length, 16);
});

test('post_process 开运算去掉孤立噪点，保留成片前景', () => {
  const w = 21;
  const h = 21;
  const mask = new Uint8Array(w * h);
  // 11x11 实心块 + 一个孤立点：开运算消掉孤立点，高斯后中心仍是前景
  for (let y = 5; y <= 15; y += 1) for (let x = 5; x <= 15; x += 1) mask[y * w + x] = 255;
  mask[0] = 255;
  const out = postProcessMask(mask, w, h);
  assert.strictEqual(out[0], 0, '孤立点应被抹掉');
  assert.strictEqual(out[10 * w + 10], 255, '中心块应保留');
  // 语义保持：前景像素数不应显著膨胀
  const before = mask.filter((v) => v > 127).length;
  const after = out.filter((v) => v > 127).length;
  assert.ok(Math.abs(after - before) / before < 0.2, `前景数量变化过大 ${before} -> ${after}`);
});

// ---------- 扣图 ----------
test('naiveCutout 逐通道混合，RGB 被 alpha 预乘', () => {
  const pixels = Uint8Array.from([100, 150, 200, 255]);
  const mask = Uint8Array.from([128]);
  const out = naiveCutout(pixels, 1, 1, mask, 4);
  assert.deepStrictEqual(Array.from(out), [50, 75, 100, 128]);
});

test('putAlphaCutout 保留原色', () => {
  const pixels = Uint8Array.from([100, 150, 200, 255]);
  const mask = Uint8Array.from([128]);
  const out = putAlphaCutout(pixels, 1, 1, mask, 4);
  assert.deepStrictEqual(Array.from(out), [100, 150, 200, 128]);
});

test('applyBackgroundColor 合成到不透明底色', () => {
  const rgba = Uint8Array.from([255, 0, 0, 0]);
  const out = applyBackgroundColor(rgba, 1, 1, [0, 0, 255, 255]);
  assert.deepStrictEqual(Array.from(out), [0, 0, 255, 255]);
});

// ---------- 图执行器 ----------
test('图执行器跑通 Conv/Relu/MaxPool/Resize/Add/Sigmoid/Concat', async () => {
  const tf = loadTf();
  const W = 4;
  const C = 2;
  // 输入：2 通道，左半 1、右半 -1
  const input = new Float32Array(W * W * C);
  for (let y = 0; y < W; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const v = x < W / 2 ? 1 : -1;
      input[(y * W + x) * C] = v;
      input[(y * W + x) * C + 1] = -v;
    }
  }

  const graph = {
    input: { name: 'x', shape: [1, W, W, C] },
    outputs: [{ name: 'out', shape: [1, W, W, C] }],
    nodes: [
      {
        op: 'Conv', name: 'c1', inputs: ['x'], output: 'a',
        weight: 'c1/w', bias: 'c1/b',
        pads: [1, 1, 1, 1], strides: [1, 1], dilations: [1, 1], kernel: [3, 3],
      },
      { op: 'Relu', name: 'r1', inputs: ['a'], output: 'b' },
      { op: 'MaxPool', name: 'p1', inputs: ['b'], output: 'c', kernel: [2, 2], strides: [2, 2] },
      { op: 'Resize', name: 'u1', inputs: ['c'], output: 'd', size: [4, 4], shape: [1, 4, 4, 2] },
      { op: 'Add', name: 'add', inputs: ['b', 'd'], output: 'e' },
      { op: 'Concat', name: 'cat', inputs: ['e', 'e'], output: 'f', axis: 3 },
      { op: 'Sigmoid', name: 'sig', inputs: ['f'], output: 'out' },
    ],
  };

  // 3x3 恒等卷积：中心权重 1，其余 0；偏置 0.5
  const weights = new Float32Array(3 * 3 * C * C);
  for (let c = 0; c < C; c += 1) {
    weights[(1 * 3 + 1) * C * C + c * C + c] = 1;
  }
  const bias = new Float32Array([0.5, 0.5]);
  const all = new Float32Array(weights.length + bias.length);
  all.set(weights, 0);
  all.set(bias, weights.length);

  const manifest = {
    entries: [
      { name: 'c1/w', shape: [3, 3, C, C], offset: 0, count: weights.length },
      { name: 'c1/b', shape: [C], offset: weights.length * 4, count: bias.length },
    ],
  };

  const model = new GraphModel(graph, manifest, all, tf);
  const x = tf.tensor4d(input, [1, W, W, C]);
  const outs = model.run(x);
  const out = outs.out;
  assert.deepStrictEqual(out.shape, [1, W, W, 2 * C]);

  const values = out.dataSync();
  // 手工核算第一个像素：x=1 → relu(1+0.5)=1.5；pool 后 2x2 块内最大仍是 1.5；
  // resize 后仍为 1.5；相加 3.0；sigmoid(3.0)≈0.9526；concat 后两段相同
  const sigmoid = (v) => 1 / (1 + Math.exp(-v));
  assert.ok(Math.abs(values[0] - sigmoid(3)) < 1e-5, `实测 ${values[0]}`);

  for (const key of Object.keys(outs)) outs[key].dispose();
  x.dispose();
  model.dispose();
});

test('preprocess 输出形状与取值范围', () => {
  const w = 64;
  const h = 48;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < rgba.length; i += 1) rgba[i] = (i * 7) % 256;
  const { data, width, height } = preprocess(rgba, w, h, 4, 320);
  assert.strictEqual(width, 320);
  assert.strictEqual(height, 320);
  assert.strictEqual(data.length, 320 * 320 * 3);
  let min = Infinity;
  let max = -Infinity;
  for (const v of data) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  assert.ok(Number.isFinite(min) && Number.isFinite(max));
  // ImageNet 归一化后大致落在 [-2.2, 2.7]
  assert.ok(min > -3 && max < 3, `范围 ${min}..${max}`);
});

async function main() {
  let failed = 0;
  for (const { name, fn } of cases) {
    try {
      // eslint-disable-next-line no-await-in-loop
      await fn();
      console.log(`PASS  ${name}`);
    } catch (err) {
      failed += 1;
      console.log(`FAIL  ${name}\n      ${err.message}`);
    }
  }
  return failed;
}

module.exports = { main };
