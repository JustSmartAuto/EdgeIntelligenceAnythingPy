/**
 * 数值对齐测试：与 onnxruntime 的结果逐段比对。
 *
 * 需要先用 tools/convert_onnx.py 生成 models/u2net/，并保证
 * test/fixtures/ 下的夹具存在（tools/make_fixture.py 产出）。
 * 权重是大文件、不入库，缺失时本用例跳过而不是失败。
 */

const fs = require('fs');
const path = require('path');
const { loadTf } = require('./tf');
const {
  decodePng,
  loadModelFromDir,
  U2netSession,
  preprocess,
  maskFromPrediction,
} = require('../src');

const ROOT = path.join(__dirname, '..');
const FIXTURES = path.join(__dirname, 'fixtures');
const MODEL_DIR = path.join(ROOT, 'models', 'u2net');

function maxAbsDiff(a, b) {
  let max = 0;
  let sum = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d > max) max = d;
    sum += d;
  }
  return { max, mean: sum / n, count: n };
}

async function main() {
  if (!fs.existsSync(path.join(MODEL_DIR, 'weights.bin'))) {
    console.log('SKIP  数值对齐（缺少 models/u2net/weights.bin，先跑 tools/convert_onnx.py）');
    return 0;
  }
  const refPredPath = path.join(FIXTURES, 'ref_pred_320.bin');
  if (!fs.existsSync(refPredPath)) {
    console.log('SKIP  数值对齐（缺少 test/fixtures/ref_pred_320.bin，先跑 tools/make_fixture.py）');
    return 0;
  }

  const tf = loadTf();
  await tf.ready();
  console.log(`     后端 ${tf.getBackend()}`);

  const img = decodePng(fs.readFileSync(path.join(FIXTURES, 'input.png')));
  console.log(`     输入 ${img.width}x${img.height}，${img.channels} 通道`);

  const model = loadModelFromDir(MODEL_DIR, tf);
  const session = new U2netSession(model);

  // 1) 原始预测张量对齐
  const { data, width, height } = preprocess(
    img.data, img.width, img.height, img.channels, 320,
  );
  const input = tf.tensor4d(data, [1, height, width, 3]);
  const t0 = Date.now();
  const outs = model.run(input);
  const pred = outs[model.outputNames[0]].dataSync();
  const elapsed = Date.now() - t0;
  for (const key of Object.keys(outs)) outs[key].dispose();
  input.dispose();

  const refBuf = fs.readFileSync(refPredPath);
  const refPred = new Float32Array(
    refBuf.buffer, refBuf.byteOffset, refBuf.byteLength / 4,
  );
  const diff = maxAbsDiff(pred, refPred);
  console.log(`     推理耗时 ${elapsed} ms`);
  console.log(`     预测对齐 max|Δ|=${diff.max.toExponential(3)} mean|Δ|=${diff.mean.toExponential(3)}`);
  // 实测 CPU 后端 max|Δ|≈1.5e-4，这里留一个数量级余量
  if (!(diff.max < 1e-2)) {
    console.log(`FAIL  预测张量偏差过大（${diff.max}）`);
    return 1;
  }

  // 2) 最终掩膜对齐
  const mask = maskFromPrediction(pred, width, height, img.width, img.height);
  const refMaskPng = decodePng(fs.readFileSync(path.join(FIXTURES, 'ref_mask.png')));
  const refMask = refMaskPng.data;
  let bad = 0;
  let maxDelta = 0;
  for (let i = 0; i < mask.length; i += 1) {
    const d = Math.abs(mask[i] - refMask[i]);
    if (d > maxDelta) maxDelta = d;
    if (d > 2) bad += 1;
  }
  const badRatio = bad / mask.length;
  console.log(`     掩膜对齐 超差像素 ${(badRatio * 100).toFixed(3)}%，max|Δ|=${maxDelta}`);
  if (badRatio > 0.005) {
    console.log('FAIL  掩膜与参考差异超过 0.5%');
    return 1;
  }

  // 3) 完整扣图链路
  const t1 = Date.now();
  const cut = session.remove(img, { postProcessMask: false });
  console.log(`     端到端扣图 ${Date.now() - t1} ms，输出 ${cut.width}x${cut.height} RGBA`);
  let opaque = 0;
  for (let i = 3; i < cut.rgba.length; i += 4) {
    if (cut.rgba[i] > 127) opaque += 1;
  }
  const coverage = opaque / (cut.width * cut.height);
  console.log(`     前景占比 ${(coverage * 100).toFixed(1)}%`);
  if (coverage < 0.01 || coverage > 0.95) {
    console.log('FAIL  前景占比异常');
    return 1;
  }

  model.dispose();
  console.log('PASS  数值对齐');
  return 0;
}

module.exports = { main };
