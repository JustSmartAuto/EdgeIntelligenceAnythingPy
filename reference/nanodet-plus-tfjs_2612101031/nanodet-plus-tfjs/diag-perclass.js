// 检查每个 GT 的最佳匹配候选：分数、IoU、类别是否正确
const tf = require('@tensorflow/tfjs');
const { config } = require('./config');
const { decodeImage, listSamples } = require('./src/dataset');
const { buildCenterPriors } = require('./src/detectUtil');
const { fileSystemHandler } = require('./src/io');
require('./src/nanodet');
function preprocess(decoded, size) {
  const { width: sw, height: sh, data } = decoded;
  const out = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const fy = (y + 0.5) * (sh / size) - 0.5;
    const sy0 = Math.max(0, Math.min(sh - 1, Math.floor(fy))), sy1 = Math.max(0, Math.min(sh - 1, sy0 + 1));
    const wy = Math.max(0, Math.min(1, fy - sy0));
    for (let x = 0; x < size; x++) {
      const fx = (x + 0.5) * (sw / size) - 0.5;
      const sx0 = Math.max(0, Math.min(sw - 1, Math.floor(fx))), sx1 = Math.max(0, Math.min(sw - 1, sx0 + 1));
      const wx = Math.max(0, Math.min(1, fx - sx0));
      const i = (y * size + x) * 3;
      for (let c = 0; c < 3; c++) {
        const p00 = data[(sy0 * sw + sx0) * 4 + c], p10 = data[(sy0 * sw + sx1) * 4 + c];
        const p01 = data[(sy1 * sw + sx0) * 4 + c], p11 = data[(sy1 * sw + sx1) * 4 + c];
        out[i + c] = ((p00 * (1 - wx) + p10 * wx) * (1 - wy) + (p01 * (1 - wx) + p11 * wx) * wy - 128) / 128;
      }
    }
  }
  return out;
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const model = await tf.loadLayersModel(fileSystemHandler(config.modelPath));
  const { train } = listSamples(config);
  const priors = buildCenterPriors(config);
  const N = priors.length, C = 4, regMax = 7, size = 416;
  const s = train[0];
  const d = decodeImage(s.filePath);
  const xt = tf.tensor4d(preprocess(d, size), [1, size, size, 3]);
  const p = model.predict(xt);
  const a = await (Array.isArray(p) ? p[0] : p).array();
  const scores = [], boxes = [];
  for (let i = 0; i < N; i++) {
    scores.push(a[0][i].slice(0, C).map((v) => 1 / (1 + Math.exp(-v))));
    const reg = a[0][i].slice(C);
    const dis = [];
    for (let k = 0; k < 4; k++) {
      const seg = reg.slice(k * (regMax + 1), (k + 1) * (regMax + 1));
      const mx = Math.max(...seg); let sum = 0, val = 0;
      for (let dd = 0; dd <= regMax; dd++) { const e = Math.exp(seg[dd] - mx); sum += e; val += e * dd; }
      dis.push(val / sum * priors[i][2]);
    }
    boxes.push([priors[i][0] - dis[0], priors[i][1] - dis[1], priors[i][0] + dis[2], priors[i][1] + dis[3]]);
  }
  const iou = (A, B) => {
    const ix1 = Math.max(A[0], B[0]), iy1 = Math.max(A[1], B[1]), ix2 = Math.min(A[2], B[2]), iy2 = Math.min(A[3], B[3]);
    const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1), inter = iw * ih;
    const aa = Math.max(0, A[2] - A[0]) * Math.max(0, A[3] - A[1]);
    const ab = Math.max(0, B[2] - B[0]) * Math.max(0, B[3] - B[1]);
    const u = aa + ab - inter;
    return u > 0 ? inter / u : 0;
  };
  console.log('样本', s.stem, 'GT:');
  for (const g of s.boxes) {
    const gb = [(g.cx - g.w / 2) * size, (g.cy - g.h / 2) * size, (g.cx + g.w / 2) * size, (g.cy + g.h / 2) * size];
    let best = null;
    for (let i = 0; i < N; i++) {
      const iv = iou(boxes[i], gb);
      if (!best || iv > best.iou) best = { i, iou: iv, sc: scores[i].slice(), box: boxes[i].map((v) => +(v / size).toFixed(3)) };
    }
    // 该 GT 内部分数最高的候选
    let bestScore = null;
    for (let i = 0; i < N; i++) {
      const cx = priors[i][0], cy = priors[i][1];
      if (cx >= gb[0] && cx <= gb[2] && cy >= gb[1] && cy <= gb[3]) {
        const sc = scores[i][g.label];
        if (!bestScore || sc > bestScore.sc) bestScore = { i, sc, iou: iou(boxes[i], gb), box: boxes[i].map((v) => +(v / size).toFixed(3)) };
      }
    }
    console.log(`  类${g.label} GTbox=[${gb.map((v) => +(v / size).toFixed(3))}]`);
    console.log(`    最佳IoU候选: i=${best.i} IoU=${best.iou.toFixed(3)} 分数=[${best.sc.map((v) => v.toFixed(3))}] box=${best.box}`);
    if (bestScore) console.log(`    GT内最高分类候选: i=${bestScore.i} 分数=${bestScore.sc.toFixed(3)} IoU=${bestScore.iou.toFixed(3)} box=${bestScore.box}`);
  }
  // 全局 top20 分数
  const flat = [];
  for (let i = 0; i < N; i++) for (let c = 0; c < C; c++) flat.push({ i, c, sc: scores[i][c] });
  flat.sort((x, y) => y.sc - x.sc);
  console.log('全局 top15 分数:', flat.slice(0, 15).map((x) => `i${x.i}/c${x.c}=${x.sc.toFixed(3)}`).join(' '));
})();
