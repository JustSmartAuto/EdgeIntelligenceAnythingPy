const fs = require('fs');
const path = require('path');
const { LM, tf, loadJpegTensor, loadTemplate, evaluateHits } = require('./common.js');

async function main() {
  const root = path.resolve(__dirname, '..');
  const manifest = JSON.parse(fs.readFileSync(path.join(root, 'assets/manifest.json'), 'utf8'));
  const { tpl, tm } = loadTemplate(root);
  const rows = [];
  let hits = 0, gtTotal = 0, predTotal = 0, msSum = 0, gainSum = 0, gainCount = 0;
  const tensBefore = tf.memory().numTensors;

  for (const item of manifest.images) {
    const scene = loadJpegTensor(path.join(root, item.file));
    const res = await LM.matchLocalMesh(scene, tpl, tm, { maxTargets: 3 });
    scene.dispose();
    const ev = evaluateHits(res.matches, item.targets, 140);
    hits += ev.hits; gtTotal += ev.total; predTotal += ev.predicted;
    msSum += res.timings.totalMs;
    const gains = res.matches.map(m => m.nccGain);
    gains.forEach(g => { gainSum += g; gainCount++; });
    rows.push({ id: item.id, image: item.file, hits: ev.hits, total: ev.total, predicted: ev.predicted, scores: res.matches.map(m => +m.score.toFixed(3)), meanNccGain: +(gains.reduce((a, b) => a + b, 0) / Math.max(1, gains.length)).toFixed(4), timingsMs: res.timings });
    console.log(`D2S_${item.id}: ${ev.hits}/${ev.total} targets, predicted=${ev.predicted}, compute=${res.timings.totalMs}ms, scores=[${res.matches.map(m => m.score.toFixed(3)).join(', ')}]`);
  }
  const summary = {
    images: rows.length, targets: gtTotal, hits, recall: +(hits / gtTotal).toFixed(4),
    precision: +(hits / Math.max(1, predTotal)).toFixed(4), predicted: predTotal,
    meanNccGain: +(gainSum / Math.max(1, gainCount)).toFixed(5),
    meanComputeMs: Math.round(msSum / rows.length), tensorLeakDelta: tf.memory().numTensors - tensBefore
  };
  const outDir = path.join(root, 'outputs');
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, 'benchmark.json'), JSON.stringify({ summary, rows }, null, 2));
  console.log('SUMMARY', JSON.stringify(summary));
  tpl.dispose(); tm.dispose();
  process.exit(summary.tensorLeakDelta === 0 ? 0 : 1);
}

main().catch(e => { console.error(e); process.exit(1); });
