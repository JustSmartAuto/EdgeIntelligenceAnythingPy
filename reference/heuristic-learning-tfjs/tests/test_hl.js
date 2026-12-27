/**
 * HL regression & invariant tests (no external test framework required).
 * Run: npm test
 */

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const { loadDataset, readIdx, sampleIndices, splitConfig, assertSplitAllowed, SPLITS } = require('../src/idx');
const { buildState, tf, TOPO_DIM } = require('../src/features');
const { resolvePolicy, buildMemory, devMemoryIndices, scoreBatch, evaluateIndices } = require('../src/policies');
const { GOLDEN_PATH, checkRegression, stats } = require('../src/evaluate');
const { BEST_CONFIG_PATH, candidateConfigs } = require('../src/search');
const { validateEntry, readEntries, REQUIRED_FIELDS } = require('../src/ledger');

let passed = 0;
let failed = 0;
function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}: ${err.message}`);
  }
}

console.log('Heuristic Learning TFJS MNIST — regression tests');
const dataset = loadDataset();

test('IDX headers and counts match MNIST spec', () => {
  assert.strictEqual(dataset.rows, 28);
  assert.strictEqual(dataset.cols, 28);
  assert.strictEqual(dataset.train.count, 60000);
  assert.strictEqual(dataset.test.count, 10000);
  assert.strictEqual(dataset.train.images.length, 60000 * 784);
  assert.strictEqual(dataset.test.labels.length, 10000);
});

test('three-way seed split is deterministic and disjoint', () => {
  const a = sampleIndices('dev', 0, 100);
  const b = sampleIndices('dev', 0, 100);
  assert.deepStrictEqual(a, b);
  assert.strictEqual(new Set(a).size, 100);
  assert(a.every((i) => i >= 0 && i < 20000));
  assert(sampleIndices('holdout', 1000, 100).every((i) => i >= 20000 && i < 30000));
  assert(sampleIndices('audit', 2000, 100).every((i) => i >= 0 && i < 10000));
  assert.strictEqual(SPLITS.dev.seeds[0], 0);
  assert.strictEqual(SPLITS.holdout.seeds[0], 1000);
  assert.strictEqual(SPLITS.audit.seeds[0], 2000);
});

test('holdout/audit seeds are hard-gated for search and structural edits', () => {
  assert.doesNotThrow(() => assertSplitAllowed('dev', 'search'));
  assert.throws(() => assertSplitAllowed('holdout', 'search'), /may not use holdout/);
  assert.throws(() => assertSplitAllowed('audit', 'search'), /may not use audit/);
  assert.throws(() => assertSplitAllowed('holdout', 'structural'), /dev only/);
});

test('TFJS state representation returns finite tensors', () => {
  const idx = sampleIndices('dev', 0, 8);
  const state = buildState(dataset, idx, { align: true, deskew: true });
  try {
    assert.strictEqual(state.raw.shape[1], 784);
    assert.strictEqual(state.grid.shape[1], 196);
    assert.strictEqual(state.proj.shape[1], 56);
    assert.strictEqual(state.topo.shape[1], TOPO_DIM);
    assert.strictEqual(state.topoData.length, 8 * TOPO_DIM);
    assert(state.raw.dataSync().every(Number.isFinite));
    assert(state.grid.dataSync().every(Number.isFinite));
    assert(state.topoData.every(Number.isFinite));
  } finally {
    state.dispose();
  }
});

test('ledger schema rejects incomplete entries and existing ledger is valid', () => {
  assert.throws(() => validateEntry({}), /missing required fields/);
  const partial = Object.fromEntries(REQUIRED_FIELDS.map((k) => [k, null]));
  partial.score_stats = { mean: 0.9, std: 0.01, median: 0.9, min: 0.8, max: 1.0 };
  partial.seed_range = { split: 'dev', start: 0, stop_exclusive: 20, seeds: [0] };
  assert.doesNotThrow(() => validateEntry(partial));
  const entries = readEntries();
  assert(entries.length >= 5, 'expected at least 5 ledger entries from npm run run');
  assert(entries.every((e) => typeof e.failure_analysis === 'string' && e.failure_analysis.length > 0));
  assert(entries.every((e) => typeof e.next_hypothesis === 'string' && e.next_hypothesis.length > 0));
  assert(entries.every((e) => e.seed_range.split === 'dev' || e.change_type === 'frozen evaluation'));
});

test('scalar search space is bounded and dev-only', () => {
  const c = candidateConfigs();
  assert(c.length > 0 && c.length <= 108);
  assert(c.every((x) => x.prototypesPerClass === 30 && x.wRaw === 0));
});

test('frozen golden regression trace passes for final policy', () => {
  assert(fs.existsSync(GOLDEN_PATH), 'golden trace missing');
  assert(fs.existsSync(BEST_CONFIG_PATH), 'best config missing');
  const golden = JSON.parse(fs.readFileSync(GOLDEN_PATH, 'utf8'));
  const best = JSON.parse(fs.readFileSync(BEST_CONFIG_PATH, 'utf8'));
  const policy = resolvePolicy('v6_tuned', best);
  const memory = buildMemory(dataset, devMemoryIndices(policy), policy);
  try {
    const reg = checkRegression(dataset, policy, memory, golden);
    assert(reg.passed, `golden regression failed: ${reg.correct}/${reg.minCorrect}`);
    assert(reg.correct >= golden.min_correct);
  } finally {
    memory.dispose();
  }
});

test('inference is deterministic and matches evaluated prediction', () => {
  const best = JSON.parse(fs.readFileSync(BEST_CONFIG_PATH, 'utf8'));
  const policy = resolvePolicy('v6_tuned', best);
  const memory = buildMemory(dataset, devMemoryIndices(policy), policy);
  try {
    const idx = [1234, 5678];
    const r = evaluateIndices(dataset, idx, policy, memory, 'test');
    const state = buildState(dataset, [idx[0]], {
      align: policy.spec.align,
      deskew: policy.spec.deskew,
      deskewSign: policy.config.deskewSign,
      topoThreshold: policy.config.topoThreshold,
    }, 'test');
    const s = scoreBatch(state, memory, policy);
    assert.strictEqual(s.predictions[0], r.predictions[0]);
    assert(s.probs[0] > 0 && s.probs[0] <= 1);
    state.dispose();
  } finally {
    memory.dispose();
  }
});

test('stats helper computes finite summary', () => {
  const s = stats([0.9, 0.92, 0.91, 0.88]);
  assert(Math.abs(s.mean - 0.9025) < 1e-9);
  assert(s.std > 0);
  assert.strictEqual(s.min, 0.88);
  assert.strictEqual(s.max, 0.92);
});

console.log(`\n${passed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
