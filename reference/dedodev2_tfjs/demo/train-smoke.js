/*
 * demo/train-smoke.js —— 训练冒烟测试：合成视图对 + 完整训练目标 + 分组优化器
 * 运行: node demo/train-smoke.js
 *
 * 说明: 这里用「同一张图平移」构造带真值对应的视图对，只为验证训练链路
 * (增强 → 前向 → 目标生成 → 损失 → 反向 → checkpoint) 能跑通、损失能下降。
 * 真实训练需接入 MegaDepth 图像对（10k 对，512×512，单卡约 20 分钟）。
 */
const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const DL = require('../index.js');

const H = 48, W = 48;
const SHIFT = [2, 1];

function makeImage(h, w, phase) {
  const data = new Float32Array(h * w * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const checker = ((Math.floor((x + phase) / 8) + Math.floor(y / 8)) % 2) ? 0.8 : 0.2;
      const ring = Math.abs(Math.hypot(x - 16, y - 18) - 7) < 1.6 ? 1 : 0;
      const ring2 = Math.abs(Math.hypot(x - 34, y - 32) - 5) < 1.4 ? 1 : 0;
      const v = Math.min(1, checker * 0.75 + 0.5 * (ring + ring2));
      const o = (y * w + x) * 3;
      data[o] = v; data[o + 1] = v; data[o + 2] = v;
    }
  }
  return tf.tensor4d(data, [1, h, w, 3]);
}

/** 视图 A 与视图 B = A 平移 SHIFT 像素；返回带真值对应的 batch */
function makeBatch() {
  const imgA = makeImage(H, W, 0);
  const imgB = makeImage(H, W, SHIFT[0]); // 用相位平移模拟内容平移
  const mvsA = tf.ones([1, H, W, 1]);
  const mvsB = tf.ones([1, H, W, 1]);

  const ptsA = [], ptsB = [], corr = [];
  const step = 8;
  for (let y = 6; y < H - 6; y += step) {
    for (let x = 6; x < W - 6; x += step) {
      const bx = x + SHIFT[0], by = y + SHIFT[1];
      if (bx >= W - 1 || by >= H - 1) continue;
      corr.push([ptsA.length, ptsB.length]);
      ptsA.push([x, y]);
      ptsB.push([bx, by]);
    }
  }

  // A 像素 → B 坐标（用于采样 B）；B 像素 → A 坐标（用于采样 A）
  const gridBA = DL.buildHomographyGrid(H, W, [1, 0, SHIFT[0], 0, 1, SHIFT[1], 0, 0, 1]);
  const gridAB = DL.buildHomographyGrid(H, W, [1, 0, -SHIFT[0], 0, 1, -SHIFT[1], 0, 0, 1]);

  return { imgA, imgB, mvsA, mvsB, ptsA, ptsB, corr, gridBA, gridAB };
}

(async () => {
  await tf.ready();
  console.log('tf backend:', tf.getBackend());

  const model = new DL.Detector({ base: 4 });
  const steps = 6;
  const t0 = Date.now();

  const history = await DL.train(model, makeBatch, {
    steps,
    logEvery: 2,
    lrEncoder: 2e-5,
    lrDecoder: 1e-4,
    k: 16,          // 演示用小 k；论文用 1024
    nmsH: 3,
    priorStrength: 50,
    priorSigma: 0.5,
    wCov: 1.0,
    augment: true
  });

  console.log(`训练 ${steps} 步耗时 ${Date.now() - t0}ms`);
  console.log(`loss: 首步 ${history[0].loss.toFixed(4)} → 末步 ${history[history.length - 1].loss.toFixed(4)}`);

  // checkpoint 落盘
  const dir = path.join(__dirname, '..', 'checkpoints');
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, 'detector-demo.json');
  fs.writeFileSync(file, JSON.stringify(model.toJSON()));
  console.log('已保存 checkpoint:', file);

  const loaded = DL.Detector.fromJSON(JSON.parse(fs.readFileSync(file, 'utf8')));
  const p = DL.detect(loaded, makeImage(H, W, 0), { k: 16 });
  console.log(`从 checkpoint 恢复后检测到 ${p.keypoints.length} 个关键点`);

  tf.disposeVariables();
  console.log('done');
})().catch(e => { console.error(e); process.exit(1); });
