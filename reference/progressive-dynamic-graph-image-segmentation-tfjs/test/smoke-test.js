/*!
 * Node 端回归测试：验证渐进式动态图分割在真实织带图片上可收敛
 *
 * 用法（需先用 tools/prepare_test_input.py 把 AVIF 转成 RGB 原始字节）：
 *   node test/smoke-test.js --raw <rgb.bin> --width 640 --height 156 --steps 60
 * 不带参数时使用内置合成图像自检。
 */
"use strict";

const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
global.window = global;
global.tf = require(path.join(ROOT, "..", "..", "TrainingWeb", "vendor", "tfjs", "tf.min.js"));
require(path.join(ROOT, "js", "pdg-core.js"));
const tf = global.tf;
const PDG = global.PDG;

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) {
    const key = argv[i].replace(/^--/, "");
    args[key] = argv[i + 1];
  }
  return args;
}

function syntheticImage(width, height) {
  const rgb = new Uint8Array(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      const inBand = y > height * 0.3 && y < height * 0.62 && x > width * 0.1 && x < width * 0.88;
      const base = inBand ? 190 + 25 * Math.sin(x / 37) : 45 + 12 * Math.sin(y / 11);
      const noise = (Math.random() - 0.5) * 18;
      rgb[i] = Math.max(0, Math.min(255, base + noise));
      rgb[i + 1] = Math.max(0, Math.min(255, base + noise * 0.8));
      rgb[i + 2] = Math.max(0, Math.min(255, base + noise * 1.1));
    }
  }
  return rgb;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  let width = Number(args.width || 640);
  let height = Number(args.height || 200);
  let rgb;
  if (args.raw) {
    rgb = new Uint8Array(fs.readFileSync(args.raw));
    if (rgb.length !== width * height * 3) {
      throw new Error(`原始像素长度不匹配：期望 ${width * height * 3}，实际 ${rgb.length}`);
    }
  } else {
    rgb = syntheticImage(width, height);
  }

  const nodeCount = Number(args.nodes || 128);
  const iterations = Number(args.iterations || 5);
  const steps = Number(args.steps || 60);
  const lr = Number(args.lr || 0.003);
  // CPU 后端下主干卷积是主要开销，测试可下调特征维以缩短耗时（浏览器/WebGL 保持 32）
  const featureDim = Number(args.features || 32);

  console.log(`IMAGE=${width}x${height} NODES=${nodeCount} ITER=${iterations} STEPS=${steps}`);

  // ---------- 1. 轮廓初始化（论文 §1.1） ----------
  const info = PDG.estimateForeground(rgb, width, height);
  const box = info.box;
  console.log(`BOX=${JSON.stringify(box)} AREA_RATIO=${((box.x2 - box.x1) * (box.y2 - box.y1) / (width * height)).toFixed(3)}`);
  if (box.x2 - box.x1 < 4 || box.y2 - box.y1 < 4) throw new Error("前景估计失败，边界框退化");

  // 目标边界点：由紧贴目标的八边形沿法向吸附到图像边缘得到（论文用真值轮廓点）
  const margin = Math.max(3, Math.min(24, 0.04 * Math.max(box.x2 - box.x1, box.y2 - box.y1)));
  const tightOctagon = info.frame
    ? PDG.octagonFromFrame(info.frame, 0)
    : PDG.octagonFromBox(box, info.extremes);
  const tightContour = PDG.resamplePolygon(tightOctagon, nodeCount);
  const searchRadius = Math.max(6, Math.round(Math.min(box.x2 - box.x1, box.y2 - box.y1) * 0.12));
  const targets = PDG.smoothCyclic(PDG.boundaryTargets(tightContour, info.edge, width, height, searchRadius), 5);

  // 初始轮廓：检测框略大于目标，八边形完整包住目标（论文 §1.1）
  const initOctagon = info.frame
    ? PDG.octagonFromFrame(info.frame, margin)
    : PDG.octagonFromBox(PDG.inflateBox(box, 0.06, width, height), info.extremes);
  const initial = PDG.resamplePolygon(initOctagon, nodeCount);

  const initialDistance = PDG.meanDistance(initial, targets);
  console.log(`INIT_DISTANCE=${initialDistance.toFixed(2)}px PERIMETER=${PDG.perimeter(initial).toFixed(1)}`);

  // ---------- 2. 网络与训练 ----------
  const net = new PDG.ProgressiveDynamicGraph({ nodeCount: nodeCount, layers: 8, k: 4, featureDim: featureDim }).build(height, width);
  const image = tf.tidy(() => tf.tensor4d(Array.from(rgb, (v) => v / 255), [1, height, width, 3]));
  const coords0 = tf.tensor2d(PDG.toFlat(initial.map((p) => ({ x: p.x / width, y: p.y / height }))), [nodeCount, 2]);
  const targetNorm = tf.tensor2d(PDG.toFlat(targets.map((p) => ({ x: p.x / width, y: p.y / height }))), [nodeCount, 2]);
  const optimizer = tf.train.adam(lr);

  const tensorsAfterBuild = tf.memory().numTensors;
  const losses = [];
  let tensorsAfterFirstStep = 0;
  for (let step = 0; step < steps; step++) {
    const loss = net.trainStep(image, coords0, targetNorm, iterations, optimizer, 0.01);
    if (!isFinite(loss)) throw new Error(`第 ${step} 步损失非有限值`);
    losses.push(loss);
    if (step === 1) tensorsAfterFirstStep = tf.memory().numTensors;
    if (step % 10 === 0 || step === steps - 1) {
      console.log(`STEP=${step} LOSS=${loss.toFixed(6)} TENSORS=${tf.memory().numTensors}`);
    }
  }
  const first = losses[0];
  const tail = losses.slice(-5).reduce((a, b) => a + b, 0) / 5;
  console.log(`LOSS_FIRST=${first.toFixed(6)} LOSS_TAIL=${tail.toFixed(6)} RATIO=${(tail / first).toFixed(3)}`);

  // ---------- 3. 推理与精度 ----------
  const contours = net.predict(image, coords0, iterations, width, height);
  const final = contours[contours.length - 1];
  const finalDistance = PDG.meanDistance(final, targets);
  const finite = final.every((p) => isFinite(p.x) && isFinite(p.y));
  console.log(`FINAL_DISTANCE=${finalDistance.toFixed(2)}px IMPROVE=${(initialDistance - finalDistance).toFixed(2)}px FINITE=${finite}`);
  console.log(`TENSORS_BUILD=${tensorsAfterBuild} TENSORS_END=${tf.memory().numTensors}`);

  // ---------- 4. 断言 ----------
  const assert = require("assert");
  assert(finite, "最终轮廓存在非有限坐标");
  assert(tail < first * 0.9, `损失未下降：${first} → ${tail}`);
  assert(finalDistance <= initialDistance, `最终距离未改善：${initialDistance} → ${finalDistance}`);
  // 首步会创建 Adam 动量槽（一次性），此后不应继续增长
  assert(tf.memory().numTensors - tensorsAfterFirstStep <= 12, "训练过程存在张量泄漏");

  image.dispose(); coords0.dispose(); targetNorm.dispose();
  console.log("SMOKE_TEST_OK");
}

main().catch((error) => {
  console.error("SMOKE_TEST_FAILED", error);
  process.exit(1);
});
