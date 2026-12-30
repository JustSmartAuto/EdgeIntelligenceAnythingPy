const assert = require('assert');
const path = require('path');
const fs = require('fs');
const { LM, tf, loadJpegTensor, loadTemplate, evaluateHits } = require('../demo/common.js');

function makeTexture(w, h) {
  const d = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = 127 + 60 * Math.sin(x * 0.23) * Math.cos(y * 0.19) + 40 * Math.sin((x + y) * 0.11) + 25 * Math.cos(x * 0.53 + y * 0.41);
      const i = (y * w + x) * 3;
      d[i] = d[i + 1] = d[i + 2] = Math.max(0, Math.min(255, v));
    }
  }
  return tf.tensor3d(d, [h, w, 3]);
}

async function testBilinear() {
  const img = tf.tensor3d([0, 10, 20, 30], [2, 2, 1]).toFloat();
  const out = LM.bilinearSample(img, tf.tensor1d([0.5, 0]), tf.tensor1d([0.5, 0])).dataSync();
  assert(Math.abs(out[0] - 15) < 1e-4, `expected 15, got ${out[0]}`);
  assert(Math.abs(out[1] - 0) < 1e-4, `expected 0, got ${out[1]}`);
  img.dispose();
  const src = tf.tensor3d([10,20,30,40],[1,4,1]).reshape([1,2,2]).expandDims(-1).concat ? tf.tidy(() => tf.tensor3d(Float32Array.from([0,50,100,150]),[2,2,1]).concat(tf.zeros([2,2,2]),2)) : null;
  const w0 = LM.applySyntheticWrinkle(src,{amplitude:0});
  const w1 = LM.applySyntheticWrinkle(src,{amplitude:5});
  assert(w1.shape[0] === 2 && w1.shape[2] === 3 && w0.shape[2] === 3);
  w0.dispose(); w1.dispose(); src.dispose();
  console.log('PASS bilinearSample and synthetic wrinkle');
}

async function testIdentityMapping() {
  const tpl = makeTexture(160, 160);
  const xs = new Float32Array(240 * 240), ys = new Float32Array(240 * 240);
  for (let y = 0; y < 240; y++) for (let x = 0; x < 240; x++) { xs[y * 240 + x] = x - 40; ys[y * 240 + x] = y - 40; }
  const scene = LM.bilinearSample(tpl, tf.tensor1d(xs), tf.tensor1d(ys)).reshape([240, 240, 3]).toFloat();
  const r = await LM.refineFromPose(scene, tpl, null, { cx: 119.5, cy: 119.5, theta: 0, scale: 1 }, { maxDim: 240, baseScale: 1, transRadius: 6, maxDeformation: 4, refinementPasses: 1 });
  assert(r.score > 0.995, `identity score should be ~1, got ${r.score}`);
  assert(r.score >= r.affineScore - 1e-6, 'mesh blend must never reduce affine score');
  const rec = LM.renderRectified(scene, r, 160, 160);
  assert.deepStrictEqual(rec.shape, [160, 160, 3]);
  rec.dispose(); scene.dispose(); tpl.dispose();
  console.log(`PASS identity mapping (score=${r.score.toFixed(4)})`);
}

async function testLocalDeformationRecovery() {
  const tpl = makeTexture(160, 160);
  const xs = new Float32Array(240 * 240), ys = new Float32Array(240 * 240);
  for (let y = 0; y < 240; y++) for (let x = 0; x < 240; x++) { xs[y * 240 + x] = x - 40; ys[y * 240 + x] = y - 40; }
  const clean = LM.bilinearSample(tpl, tf.tensor1d(xs), tf.tensor1d(ys)).reshape([240, 240, 3]).toFloat();
  const dx = new Float32Array(240 * 240), dy = new Float32Array(240 * 240), wx = new Float32Array(240 * 240), wy = new Float32Array(240 * 240);
  for (let y = 0; y < 240; y++) for (let x = 0; x < 240; x++) {
    const env = Math.exp(-((x - 120) ** 2 + (y - 118) ** 2) / (2 * 48 * 48)), i = y * 240 + x;
    dx[i] = 11 * env; dy[i] = 5 * env; wx[i] = x + dx[i]; wy[i] = y + dy[i];
  }
  const warped = LM.bilinearSample(clean, tf.tensor1d(wx), tf.tensor1d(wy)).reshape([240, 240, 3]).toFloat();
  const r = await LM.refineFromPose(warped, tpl, null, { cx: 119.5, cy: 119.5, theta: 0, scale: 1 }, {
    transRadius: 5, gridSize: 4, maxDim: 240, baseScale: 1, patchRadius: 6, patchStep: 2,
    maxDeformation: 20, smoothness: 10, refinementPasses: 4, normalSearchSteps: 41, priorStrength: 0.02
  });
  assert(r.nodes.length === 4 && r.nodes[0].length === 4, 'expects 4x4 nodes');
  assert(r.gridLines.length === 8, 'expects 2*G grid polylines');
  assert(r.maxNodeDisplacement <= 20.5, `displacement clamp violated: ${r.maxNodeDisplacement}`);
  assert(r.score >= r.affineScore - 1e-5, `mesh score regressed: ${r.score} < ${r.affineScore}`);
  let eA = 0, eM = 0, c = 0;
  const G = 4, mp = r.pose;
  for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) {
    const u = j / 8 * 159, v = i / 8 * 159, px = 40 + u, py = 40 + v;
    let qx = px, qy = py;
    for (let k = 0; k < 8; k++) { const ix = Math.round(qx), iy = Math.round(qy), idx = iy * 240 + ix; qx = px - dx[idx]; qy = py - dy[idx]; }
    const gi = v / 159 * (G - 1), gj = u / 159 * (G - 1), i0 = Math.min(G - 2, gi | 0), j0 = Math.min(G - 2, gj | 0), fi = gi - i0, fj = gj - j0, N = r.nodes;
    const mx = (1 - fj) * ((1 - fi) * N[i0][j0].x + fi * N[i0 + 1][j0].x) + fj * ((1 - fi) * N[i0][j0 + 1].x + fi * N[i0 + 1][j0 + 1].x);
    const my = (1 - fj) * ((1 - fi) * N[i0][j0].y + fi * N[i0 + 1][j0].y) + fj * ((1 - fi) * N[i0][j0 + 1].y + fi * N[i0 + 1][j0 + 1].y);
    const ax = mp.cx + mp.scale * (u - 79.5), ay = mp.cy + mp.scale * (v - 79.5);
    eA += Math.hypot(ax - qx, ay - qy) ** 2; eM += Math.hypot(mx - qx, my - qy) ** 2; c++;
  }
  const rmseA = Math.sqrt(eA / c), rmseM = Math.sqrt(eM / c);
  assert(rmseM < rmseA, `mesh RMSE (${rmseM}) should improve over affine (${rmseA})`);
  warped.dispose(); clean.dispose(); tpl.dispose();
  console.log(`PASS local deformation recovery (NCC ${r.affineScore.toFixed(3)} -> ${r.score.toFixed(3)}, RMSE ${rmseA.toFixed(2)} -> ${rmseM.toFixed(2)}px)`);
}

async function testRealD2S() {
  const windowBefore = new Set(Object.keys(tf.engine().state.tensorInfo));
  const root = path.resolve(__dirname, '..');
  const { tpl, tm } = loadTemplate(root);
  const manifest = JSON.parse(fs.readFileSync(path.join(root, 'assets/manifest.json'), 'utf8'));
  const scene = loadJpegTensor(path.join(root, 'assets/images/D2S_000800.jpg'));
  const res = await LM.matchLocalMesh(scene, tpl, tm, { maxTargets: 3 });
  const ev = evaluateHits(res.matches, manifest.images[0].targets, 140);
  assert.strictEqual(res.matches.length, 3, 'expects 3 predicted targets on D2S_000800');
  assert.strictEqual(ev.hits, 3, 'expects 3/3 ground-truth hits');
  for (const m of res.matches) assert(m.score > 0.5, `score too low: ${m.score}`);
  const rec = LM.renderRectified(scene, res.matches[0], 116, 203);
  assert.deepStrictEqual(rec.shape, [203, 116, 3]);
  rec.dispose(); scene.dispose(); tpl.dispose(); tm.dispose();
  const left = Object.keys(tf.engine().state.tensorInfo).filter(k => !windowBefore.has(k));
  assert.strictEqual(left.length, 0, 'tensors leaked during real-image matching: ' + JSON.stringify(left));
  console.log('PASS real D2S_000800 multi-target 3/3 and zero tensor leak');
}

(async () => {
  await tf.ready();
  await testBilinear();
  await testIdentityMapping();
  await testLocalDeformationRecovery();
  await testRealD2S();
  console.log('ALL TESTS PASSED');
  process.exit(0);
})().catch(e => { console.error(e); process.exit(1); });
