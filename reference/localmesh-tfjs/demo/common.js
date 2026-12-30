const fs = require('fs');
const path = require('path');
const tf = require('@tensorflow/tfjs');
const jpeg = require('jpeg-js');
const LM = require('../src/localmesh.js');

function loadJpegTensor(file) {
  return tf.tidy(() => {
    const r = jpeg.decode(fs.readFileSync(file), { useTArray: true });
    return tf.tensor3d(r.data, [r.height, r.width, 4]).slice([0, 0, 0], [r.height, r.width, 3]).toFloat();
  });
}

function loadTemplate(root) {
  const assets = path.join(root, 'assets');
  const meta = JSON.parse(fs.readFileSync(path.join(assets, 'template_meta.json'), 'utf8'));
  const rgb = fs.readFileSync(path.join(assets, 'template.rgb'));
  const mask = fs.readFileSync(path.join(assets, 'template.mask'));
  const tpl = tf.tensor3d(new Uint8Array(rgb), [meta.height, meta.width, 3]).toFloat();
  const tm = tf.tensor2d(Float32Array.from(mask, v => v / 255), [meta.height, meta.width]);
  return { tpl, tm, meta };
}

function evaluateHits(matches, targets, tolPx = 140) {
  const used = new Set();
  let hits = 0;
  const details = matches.map(m => {
    let bi = -1, bd = Infinity;
    targets.forEach((g, i) => {
      if (used.has(i)) return;
      const d = Math.hypot(g.cx - m.centerNatural[0], g.cy - m.centerNatural[1]);
      if (d < bd) { bd = d; bi = i; }
    });
    const hit = bi >= 0 && bd <= tolPx;
    if (hit) { used.add(bi); hits++; }
    return { distanceToGt: +bd.toFixed(1), matchedGt: hit ? bi : -1, hit };
  });
  return { hits, total: targets.length, predicted: matches.length, details };
}

module.exports = { LM, tf, loadJpegTensor, loadTemplate, evaluateHits };
