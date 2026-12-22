#!/usr/bin/env node
// 数值对齐：TF.js 实现 vs PyTorch 参考实现（scripts/torch_ref.py）
// 前置：
//   python scripts/export_reference.py
//   python scripts/convert_weights.py --input models/ref/ref.pth --outdir models/ref --config models/ref/config.json
// 用法：node test/parity.js [--dir models/ref] [--tol 1e-4]

const fs = require('fs');
const path = require('path');
const { makeConfig } = require('../config');
const { tf, makeRng } = require('../src/ops');
const { buildVariables, loadWeights } = require('../src/weights');
const { MiniMindOmni } = require('../src/model');
const { parseArgs, initBackend } = require('../src/common');

function loadGolden(dir) {
  const index = JSON.parse(fs.readFileSync(path.join(dir, 'golden.json'), 'utf8'));
  const buf = fs.readFileSync(path.join(dir, 'golden.bin'));
  const flat = new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
  const map = new Map();
  for (const e of index.tensors) {
    map.set(e.name, { shape: e.shape, data: flat.subarray(e.offset, e.offset + e.numel) });
  }
  return { index, map };
}

function stats(a, b) {
  let maxAbs = 0;
  let maxRel = 0;
  let nan = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (!Number.isFinite(d)) {
      nan += 1;
      continue;
    }
    if (d > maxAbs) maxAbs = d;
    const denom = Math.max(Math.abs(b[i]), 1e-6);
    const rel = d / denom;
    if (rel > maxRel) maxRel = rel;
  }
  return { maxAbs, maxRel, nan, n };
}

function fmt(v) {
  return v === 0 ? '0' : v.toExponential(2);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const dir = args.dir || 'models/ref';
  const tol = args.tol || 2e-4;
  await initBackend(args.backend || 'cpu');

  const golden = loadGolden(dir);
  const inputs = golden.index.inputs;
  const cfg = makeConfig({ overrides: golden.index.config });
  const { config, tensors } = loadWeights(dir, 'model');
  const merged = makeConfig({ overrides: { ...golden.index.config, ...config } });
  const params = buildVariables(merged, tensors);
  const model = new MiniMindOmni(merged, params);
  model.cacheWeights = true;

  const { C, T } = { C: merged.num_codebooks || 8, T: inputs.text_ids.length };
  const textTensor = tf.tensor2d([inputs.text_ids], [1, T], 'int32');
  const audioFlat = new Int32Array(C * T);
  for (let c = 0; c < C; c++) audioFlat.set(inputs.audio_ids[c], c * T);
  const audioTensor = tf.tensor3d(audioFlat, [1, C, T], 'int32');
  const spk = tf.tensor2d([inputs.spk_emb], [1, merged.spk_emb_size], 'float32');
  const audioEmb = tf.tensor2d(inputs.audio_emb.flat(), [inputs.audio_emb.length, merged.audio_hidden_size], 'float32');
  const visionEmb = tf.tensor2d(inputs.vision_emb.flat(), [inputs.vision_emb.length, merged.image_hidden_size], 'float32');

  const rows = [];
  let failures = 0;

  const compare = (label, actualTensor, goldenName) => {
    const g = golden.map.get(goldenName);
    if (!g) throw new Error(`黄金张量缺失: ${goldenName}`);
    const a = actualTensor.dataSync();
    const s = stats(a, g.data);
    const ok = s.maxAbs <= tol && s.nan === 0;
    if (!ok) failures += 1;
    rows.push({ label: goldenName, maxAbs: s.maxAbs, maxRel: s.maxRel, ok });
  };

  // 第 0 步：完整序列 + 模态注入 + KV cache
  let out = model.forward({
    textIds: textTensor,
    audioIds: audioTensor,
    spkEmb: spk,
    audioFeatList: [audioEmb],
    visionFeatList: [visionEmb],
    useCache: true,
    returnHidden: true
  });
  const pickLast = (t) => {
    const S = t.shape[1];
    return tf.slice(t, [0, S - 1, 0], [1, 1, t.shape[2]]).reshape([t.shape[2]]);
  };
  compare('thinker 隐状态', out.hThinker && pickLast(out.hThinker), 'step0.h_thinker');
  compare('talker 隐状态', out.hTalker && pickLast(out.hTalker), 'step0.h_talker');
  compare('文本 logits', pickLast(out.textLogits), 'step0.text_logits');
  for (let c = 0; c < C; c++) compare(`音频 logits[${c}]`, pickLast(out.audioLogits[c]), `step0.audio_logits_${c}`);

  let past = out.presents;
  out.textLogits.dispose();
  out.audioLogits.forEach((t) => t.dispose());
  if (out.hThinker) out.hThinker.dispose();
  if (out.hTalker) out.hTalker.dispose();
  out.auxLoss.dispose();

  // 第 1、2 步：单 token + KV cache
  for (let si = 1; si <= inputs.next_tokens.length; si++) {
    const tok = inputs.next_tokens[si - 1];
    const col = new Int32Array(C).fill(merged.audio_pad_token);
    const tIds = tf.tensor2d([[tok]], [1, 1], 'int32');
    const aIds = tf.tensor3d(col, [1, C, 1], 'int32');
    const step = model.forward({ textIds: tIds, audioIds: aIds, spkEmb: spk, past, useCache: true });
    tIds.dispose();
    aIds.dispose();
    compare(`step${si} 文本 logits`, pickLast(step.textLogits), `step${si}.text_logits`);
    for (let c = 0; c < C; c++) compare(`step${si} 音频 logits[${c}]`, pickLast(step.audioLogits[c]), `step${si}.audio_logits_${c}`);
    step.textLogits.dispose();
    step.audioLogits.forEach((t) => t.dispose());
    step.auxLoss.dispose();
    for (const p of past) {
      p.k.dispose();
      p.v.dispose();
    }
    past = step.presents;
  }

  const groups = new Map();
  for (const r of rows) {
    const key = r.label.replace(/\[\d+\]/, '[c]');
    const prev = groups.get(key);
    if (!prev || r.maxAbs > prev.maxAbs) groups.set(key, r);
  }
  console.log('\n阶段                                  max|Δ|      max rel    结果');
  console.log('-------------------------------------------------------------------');
  for (const [key, r] of groups) {
    console.log(`${key.padEnd(34)} ${fmt(r.maxAbs).padStart(10)}  ${fmt(r.maxRel).padStart(10)}   ${r.ok ? 'PASS' : 'FAIL'}`);
  }
  console.log('-------------------------------------------------------------------');
  console.log(`阈值 ${tol}，通过 ${rows.length - failures}/${rows.length} 项`);

  textTensor.dispose();
  audioTensor.dispose();
  spk.dispose();
  audioEmb.dispose();
  visionEmb.dispose();
  model.dispose();
  process.exitCode = failures === 0 ? 0 : 1;
}

main().catch((e) => {
  console.error('[parity] 失败:', e);
  process.exitCode = 1;
});
