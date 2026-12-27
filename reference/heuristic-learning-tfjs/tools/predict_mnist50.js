#!/usr/bin/env node
/**
 * Batch MNIST prediction on the first N test images using the frozen v6_tuned
 * Heuristic Learning policy (no neural network, no gradient descent).
 *
 * Outputs results/predict_50.json with predictions, confidence, top-5 and raw
 * 28x28 grayscale pixels for the xlsx report generator.
 *
 * Usage: node tools/predict_mnist50.js [--count 50] [--out results/predict_50.json]
 */
const fs = require('fs');
const path = require('path');
const { loadDataset, splitConfig } = require('../src/idx');
const { buildState, TOPO_NAMES } = require('../src/features');
const {
  resolvePolicy,
  buildMemory,
  devMemoryIndices,
  scoreBatch,
} = require('../src/policies');
const { BEST_CONFIG_PATH } = require('../src/search');
const { gitCommit } = require('../src/ledger');

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) {
      const key = argv[i].slice(2);
      const next = argv[i + 1];
      if (next === undefined || next.startsWith('--')) out[key] = true;
      else {
        out[key] = next;
        i++;
      }
    }
  }
  return out;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const count = Number(args.count || 50);
  const version = args.version || 'v6_tuned';
  const config = fs.existsSync(BEST_CONFIG_PATH) && version === 'v6_tuned'
    ? JSON.parse(fs.readFileSync(BEST_CONFIG_PATH, 'utf8'))
    : null;
  const dataset = loadDataset(args.data);
  const cfg = splitConfig('audit'); // pool = test, start = 0
  if (count < 1 || count > dataset.test.count) {
    throw new Error(`count ${count} out of range [1, ${dataset.test.count}]`);
  }
  const indices = Array.from({ length: count }, (_, i) => cfg.start + i);
  const pool = cfg.pool;
  const policy = resolvePolicy(version, config);
  const memory = buildMemory(dataset, devMemoryIndices(policy), policy);
  const state = buildState(dataset, indices, {
    align: policy.spec.align,
    deskew: policy.spec.deskew,
    deskewSign: policy.config.deskewSign,
    topoThreshold: policy.config.topoThreshold,
  }, pool);
  const scored = scoreBatch(state, memory, policy);
  const rows = [];
  let correct = 0;
  for (let i = 0; i < indices.length; i++) {
    const truth = dataset[pool].labels[indices[i]];
    const prediction = scored.predictions[i];
    const ok = prediction === truth;
    if (ok) correct++;
    const order = Array.from({ length: 10 }, (_, d) => d)
      .sort((a, b) => scored.digitProbs[i * 10 + b] - scored.digitProbs[i * 10 + a]);
    const start = indices[i] * dataset.rows * dataset.cols;
    const pixels = Buffer.from(dataset[pool].images.subarray(start, start + dataset.rows * dataset.cols));
    rows.push({
      index: indices[i],
      true_label: truth,
      prediction,
      correct: ok,
      confidence: Number(scored.probs[i].toFixed(6)),
      top_k: order.slice(0, 5).map((d) => ({
        digit: d,
        confidence: Number(scored.digitProbs[i * 10 + d].toFixed(6)),
      })),
      topology: Object.fromEntries(TOPO_NAMES.map((name, j) => [name, Number(state.topoData[i * TOPO_NAMES.length + j].toFixed(4))])),
      pixels_base64: pixels.toString('base64'),
    });
  }
  state.dispose();
  memory.dispose();

  const confusion = Array.from({ length: 10 }, () => new Array(10).fill(0));
  for (const r of rows) confusion[r.true_label][r.prediction]++;
  const out = {
    version,
    split: 'test',
    pool,
    start: cfg.start,
    count: rows.length,
    correct,
    accuracy: Number((correct / rows.length).toFixed(6)),
    rows: dataset.rows,
    cols: dataset.cols,
    config: policy.config,
    git_commit: gitCommit(),
    generated_at: new Date().toISOString(),
    confusion,
    samples: rows,
  };
  const outPath = path.resolve(__dirname, '..', args.out || 'results/predict_50.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2) + '\n', 'utf8');
  console.log(`[${version}] MNIST test[0..${rows.length - 1}]: ` +
    `${(out.accuracy * 100).toFixed(2)}% (${correct}/${rows.length})`);
  console.log('written:', outPath);
}

if (require.main === module) main();
