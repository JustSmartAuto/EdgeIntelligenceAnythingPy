/*
 * demo/node-demo.js —— 推理演示：构造一对合成视图，检测关键点并做增强可视化信息输出
 * 运行: node demo/node-demo.js
 */
const tf = require('@tensorflow/tfjs');
const DL = require('../index.js');

const H = 128, W = 128;

/** 生成有结构（角点/边缘丰富）的合成图像 [1,H,W,3] */
function makeImage(h, w) {
  const data = new Float32Array(h * w * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      // 棋盘 + 圆环 + 渐变，保证有可检测结构
      const checker = ((Math.floor(x / 16) + Math.floor(y / 16)) % 2) ? 0.75 : 0.25;
      const r1 = Math.hypot(x - 40, y - 40), r2 = Math.hypot(x - 90, y - 88);
      const ring = (Math.abs(r1 - 18) < 3 || Math.abs(r2 - 22) < 3) ? 0.95 : 0;
      const grad = 0.3 * x / w;
      const v = Math.min(1, checker * 0.7 + ring + grad);
      const o = (y * w + x) * 3;
      data[o] = v; data[o + 1] = v * 0.9; data[o + 2] = v * 0.8;
    }
  }
  return tf.tensor4d(data, [1, h, w, 3]);
}

(async () => {
  await tf.ready();
  console.log('tf backend:', tf.getBackend());

  const model = new DL.Detector({ base: 8 });
  const img = makeImage(H, W);

  // ---- 1. 推理 ----
  const t0 = Date.now();
  const out = DL.detect(model, img, { k: 64, nms: false });
  console.log(`检测到 ${out.keypoints.length} 个关键点，耗时 ${Date.now() - t0}ms`);
  console.log('前 5 个关键点:', out.keypoints.slice(0, 5).map(k => `(${k.x},${k.y}) p=${k.score.toFixed(3)}`).join(' '));

  const outNms = DL.detect(model, img, { k: 64, nms: true, nmsH: 3 });
  console.log(`开启推理期 NMS 后: ${outNms.keypoints.length} 个（论文 3.4 节指出推理期 NMS 会略降性能，默认关闭）`);

  // ---- 2. 增强示例：{0,90,180,270} 旋转 + 水平翻转 ----
  const pts = [[10, 20], [40, 60], [100, 30]];
  for (let k = 0; k < 4; k++) {
    const r = DL.augmentView(img, null, pts, k, false);
    console.log(`rot k=${k}: ${pts.map(p => `(${p})`).join(' ')} → ${r.pts.map(p => `(${p[0]},${p[1]})`).join(' ')}`);
    r.img.dispose(); if (r.mvs) r.mvs.dispose();
  }

  // ---- 3. 权重持久化（JSON）----
  const obj = model.toJSON();
  const model2 = DL.Detector.fromJSON(obj);
  const a = model.variables()[0].dataSync()[0];
  const b = model2.variables()[0].dataSync()[0];
  console.log('权重序列化/恢复一致:', a === b, `(${Object.keys(obj.weights).length} 个变量)`);

  img.dispose();
  tf.disposeVariables();
  console.log('done');
})().catch(e => { console.error(e); process.exit(1); });
