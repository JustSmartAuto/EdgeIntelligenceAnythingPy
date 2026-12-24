/**
 * 分阶段排查工具：把“预处理偏差”和“图执行偏差”分开量化。
 *
 * 用法：node tools/check_stages.js
 * 依赖 test/fixtures/ 下的夹具与 models/u2net/ 的转换产物。
 */

const fs = require('fs');
const path = require('path');
const { loadTf } = require('../test/tf');
const {
  decodePng, preprocess, loadModelFromDir,
} = require('../src');

const FIX = path.join(__dirname, '..', 'test', 'fixtures');
const MODEL = path.join(__dirname, '..', 'models', 'u2net');

function readF32(file) {
  const buf = fs.readFileSync(file);
  return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
}

function stats(a, b) {
  let max = 0;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i += 1) {
    const d = Math.abs(a[i] - b[i]);
    if (d > max) max = d;
    sum += d;
    count += 1;
  }
  return { max, mean: sum / count, count };
}

async function main() {
  const tf = loadTf();
  await tf.ready();

  const refInput = readF32(path.join(FIX, 'ref_input_320.bin'));
  const refPred = readF32(path.join(FIX, 'ref_pred_320.bin'));

  // 阶段 1：预处理
  const img = decodePng(fs.readFileSync(path.join(FIX, 'input.png')));
  const pre = preprocess(img.data, img.width, img.height, img.channels, 320);
  const s1 = stats(pre.data, refInput);
  console.log(`预处理  max=${s1.max.toExponential(3)} mean=${s1.mean.toExponential(3)}`);

  // 阶段 2：图执行（喂参考输入，排除预处理误差）
  const model = loadModelFromDir(MODEL, tf);
  const input = tf.tensor4d(refInput, [1, 320, 320, 3]);
  const t0 = Date.now();
  const outs = model.run(input);
  const pred = outs[model.outputNames[0]].dataSync();
  console.log(`图执行  ${Date.now() - t0} ms，输出 ${pred.length}`);
  const s2 = stats(pred, refPred);
  console.log(`图执行  max=${s2.max.toExponential(3)} mean=${s2.mean.toExponential(3)}`);

  // 定位最大偏差位置
  let worst = 0;
  for (let i = 1; i < pred.length; i += 1) {
    if (Math.abs(pred[i] - refPred[i]) > Math.abs(pred[worst] - refPred[worst])) worst = i;
  }
  const y = Math.floor(worst / 320);
  const x = worst % 320;
  console.log(`最大偏差位置 (${x},${y})：js=${pred[worst].toFixed(4)} ref=${refPred[worst].toFixed(4)}`);

  // 判断偏差是否来自整体错位：对若干平移量求平均绝对差
  const W = 320;
  for (let dy = -2; dy <= 2; dy += 1) {
    const row = [];
    for (let dx = -2; dx <= 2; dx += 1) {
      let sum = 0;
      let n = 0;
      for (let yy = 2; yy < W - 2; yy += 1) {
        for (let xx = 2; xx < W - 2; xx += 1) {
          sum += Math.abs(pred[(yy + dy) * W + (xx + dx)] - refPred[yy * W + xx]);
          n += 1;
        }
      }
      row.push((sum / n).toFixed(4));
    }
    console.log(`     shift dy=${dy}: ${row.join('  ')}`);
  }

  const outDir = path.join(__dirname, '..', 'out');
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, 'js_pred.raw'), Buffer.from(pred.buffer));

  for (const k of Object.keys(outs)) outs[k].dispose();
  input.dispose();
  model.dispose();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
