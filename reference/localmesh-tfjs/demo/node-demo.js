const fs = require('fs');
const path = require('path');
const { LM, tf, loadJpegTensor, loadTemplate } = require('./common.js');
const { Surface } = require('./png.js');

async function main() {
  const root = path.resolve(__dirname, '..');
  const toDocs = process.argv.includes('--docs');
  const outDir = toDocs ? path.join(root, 'docs') : path.join(root, 'outputs');
  fs.mkdirSync(outDir, { recursive: true });
  const imgArg = process.argv.find(a => a.startsWith('--image='));
  const imageName = imgArg ? imgArg.split('=')[1] : 'D2S_000800.jpg';

  const { tpl, tm, meta } = loadTemplate(root);
  const scene = loadJpegTensor(path.join(root, 'assets/images', imageName));
  const t0 = Date.now();
  const res = await LM.matchLocalMesh(scene, tpl, tm, { maxTargets: 3 });
  console.log(`${imageName}: ${res.matches.length} targets, timings=${JSON.stringify(res.timings)}, wall=${Date.now() - t0}ms`);
  res.matches.forEach((m, i) => console.log(`  #${i + 1} score=${m.score.toFixed(3)} affine=${m.affineScore.toFixed(3)} gain=${m.nccGain.toFixed(4)} center=${m.centerNatural.map(Math.round)} inliers=${m.inliers}`));

  const W = 960, H = 720, scale = W / scene.shape[1];
  const smallRgb = scene.resizeBilinear([H, W]).toFloat();
  const surf = new Surface(W, H);
  surf.pasteTensor(smallRgb.dataSync(), W, H, 0, 0, W, H);
  smallRgb.dispose();
  const colors = [[0, 220, 255], [90, 240, 150], [255, 185, 70], [235, 120, 255]];
  res.matches.forEach((m, i) => {
    const col = colors[i % colors.length];
    const aff = [[0, 0], [m.templateSize[0] - 1, 0], [m.templateSize[0] - 1, m.templateSize[1] - 1], [0, m.templateSize[1] - 1]].map(([u, v]) => {
      const c = Math.cos(m.pose.theta) * m.pose.scale, s = Math.sin(m.pose.theta) * m.pose.scale;
      const du = u - (m.templateSize[0] - 1) / 2, dv = v - (m.templateSize[1] - 1) / 2;
      return [(m.pose.cx + c * du - s * dv) * (scene.shape[1] / res.workingSize[0]) * scale, (m.pose.cy + s * du + c * dv) * (scene.shape[1] / res.workingSize[0]) * scale];
    });
    surf.polyline(aff, [230, 235, 245], 2, true, true);
    for (const line of m.gridLinesNatural) surf.polyline(line.map(p => [p[0] * scale, p[1] * scale]), col, 2);
    for (const row of m.nodesNatural) for (const n of row) surf.disc(n.x * scale, n.y * scale, 3, col);
  });
  const overlayPath = path.join(outDir, toDocs ? 'demo-overlay.png' : `${imageName.replace('.jpg', '')}_localmesh.png`);
  surf.save(overlayPath);

  const m0 = res.matches[0];
  if (m0) {
    const [wsW, wsH] = res.workingSize;
    const sceneWork = scene.resizeBilinear([wsH, wsW]).toFloat();
    const [twW, thW] = res.templateWorkingSize;
    const [tw0, th0] = [meta.width, meta.height];
    const rect = LM.renderRectified(sceneWork, { mapPoint: (u, v) => m0.mapPoint(u * twW / tw0, v * thW / th0) }, tw0, th0);
    const comp = new Surface(tw0 * 2 + 60, th0 + 40);
    comp.pasteTensor(tpl.dataSync(), tw0, th0, 20, 20, tw0, th0);
    comp.pasteTensor(rect.dataSync(), tw0, th0, tw0 + 40, 20, tw0, th0);
    const rectPath = path.join(outDir, toDocs ? 'demo-rectified.png' : `${imageName.replace('.jpg', '')}_rectified.png`);
    comp.save(rectPath);
    rect.dispose(); sceneWork.dispose();
    console.log('saved', rectPath);
  }
  scene.dispose(); tpl.dispose(); tm.dispose();
  process.exit(0);
}

main().catch(e => { console.error(e); process.exit(1); });
