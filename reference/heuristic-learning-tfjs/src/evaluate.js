/**
 * HL evaluation entry: seed split guard, regression tests, append-only ledger.
 */

const fs = require('fs');
const path = require('path');
const { assertSplitAllowed, splitConfig, sampleIndices } = require('./idx');
const { buildState } = require('./features');
const { resolvePolicy, buildMemory, devMemoryIndices, evaluateState } = require('./policies');
const {
  RESULTS_DIR,
  appendEntry,
  makeTrialEntry,
  writeSummaryCsv,
} = require('./ledger');

const GOLDEN_PATH = path.join(RESULTS_DIR, 'regression_golden.json');

function stats(values) {
  if (!values.length) return { mean: null, std: null, median: null, min: null, max: null };
  const arr = values.slice().sort((a, b) => a - b);
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  const variance = arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length;
  const mid = Math.floor(arr.length / 2);
  const median = arr.length % 2 ? arr[mid] : (arr[mid - 1] + arr[mid]) / 2;
  return { mean, std: Math.sqrt(variance), median, min: arr[0], max: arr[arr.length - 1] };
}

function expandSeedIndices(split, seeds, episodes) {
  const cfg = splitConfig(split);
  const seen = new Set();
  const indices = [];
  for (const seed of seeds) {
    for (const idx of sampleIndices(split, seed, episodes)) {
      if (!seen.has(idx)) {
        seen.add(idx);
        indices.push(idx);
      }
    }
  }
  return { indices, pool: cfg.pool, start: cfg.start, stopExclusive: cfg.stopExclusive };
}

/** Load or create the frozen regression golden trace (dev seed 0, 64 samples). */
function loadOrCreateGolden(dataset, baselineVersion = 'v1_raw_centroid') {
  if (fs.existsSync(GOLDEN_PATH)) return JSON.parse(fs.readFileSync(GOLDEN_PATH, 'utf8'));
  const indices = sampleIndices('dev', 0, 64);
  const baseline = resolvePolicy(baselineVersion);
  const memory = buildMemory(dataset, devMemoryIndices(baseline), baseline);
  const result = evaluateIndicesInternal(dataset, indices, baseline, memory, 'train');
  memory.dispose();
  const golden = {
    created_by: baselineVersion,
    split: 'dev',
    seed: 0,
    episodes: 64,
    indices,
    labels: indices.map((i) => dataset.train.labels[i]),
    min_correct: Math.floor(result.correct * 0.85),
    note: 'Frozen regression trace: any later policy must keep at least min_correct predictions correct.',
  };
  fs.mkdirSync(RESULTS_DIR, { recursive: true });
  fs.writeFileSync(GOLDEN_PATH, JSON.stringify(golden, null, 2) + '\n', 'utf8');
  return golden;
}

function evaluateIndicesInternal(dataset, indices, policy, memory, pool) {
  const state = buildState(dataset, indices, {
    align: policy.spec.align,
    deskew: policy.spec.deskew,
    deskewSign: policy.config.deskewSign,
    topoThreshold: policy.config.topoThreshold,
  }, pool);
  try {
    const labels = indices.map((i) => dataset[pool].labels[i]);
    return evaluateState(state, labels, policy, memory);
  } finally {
    state.dispose();
  }
}

function checkRegression(dataset, policy, memory, golden) {
  const result = evaluateIndicesInternal(dataset, golden.indices, policy, memory, 'train');
  return {
    passed: result.correct >= golden.min_correct,
    correct: result.correct,
    minCorrect: golden.min_correct,
    total: golden.indices.length,
  };
}

/**
 * Run one audited trial. Structural edits and scalar search are restricted to dev;
 * holdout/audit may only be used for frozen evaluation.
 */
function runTrial({
  dataset,
  policyVersion,
  configOverride = null,
  split = 'dev',
  seeds = null,
  episodes = 100,
  changeType = 'structural',
  changeSummary,
  failureAnalysis,
  nextHypothesis,
  agentIterations = 0,
  codeEdits = 0,
  golden = null,
  ledgerPath = undefined,
  summaryPath = undefined,
  memoryOverride = null,
}) {
  const mode = changeType === 'structural' || changeType === 'scalar/config tuning' ? 'search' : 'eval';
  assertSplitAllowed(split, mode);
  if (split !== 'dev' && changeType !== 'frozen evaluation') {
    throw new Error(`non-dev split ${split} requires change_type='frozen evaluation'`);
  }
  const policy = resolvePolicy(policyVersion, configOverride);
  const seedList = seeds || splitConfig(split).seeds;
  const { indices, pool, start, stopExclusive } = expandSeedIndices(split, seedList, episodes);
  const t0 = Date.now();
  const memory = memoryOverride || buildMemory(dataset, devMemoryIndices(policy), policy);
  const result = evaluateIndicesInternal(dataset, indices, policy, memory, pool);
  const regression = golden ? checkRegression(dataset, policy, memory, golden) : null;
  const wallClock = (Date.now() - t0) / 1000;
  const testsRun = ['ledger_schema', 'split_guard'];
  if (regression) testsRun.push('golden_regression_trace');
  const passFail = regression && !regression.passed ? 'fail' : 'pass';

  const posByIndex = new Map();
  for (let i = 0; i < indices.length; i++) posByIndex.set(indices[i], i);
  const perSeedAccuracies = seedList.map((seed) => {
    const sub = sampleIndices(split, seed, episodes);
    let ok = 0;
    const truth = dataset[pool].labels;
    for (const idx of sub) {
      const pos = posByIndex.get(idx);
      if (pos !== undefined && result.predictions[pos] === truth[idx]) ok++;
    }
    return ok / sub.length;
  });
  const accStats = stats(perSeedAccuracies);
  const entry = makeTrialEntry({
    policy_version: policyVersion,
    config: policy.config,
    seed_split: split,
    seeds: seedList,
    episodes: indices.length,
    score_stats: {
      mean: accStats.mean,
      std: accStats.std,
      median: accStats.median,
      min: accStats.min,
      max: accStats.max,
      accuracy: result.accuracy,
    },
    environment_steps: indices.length * 784,
    wall_clock_seconds: wallClock,
    tests_run: testsRun,
    pass_fail: passFail,
    change_summary: changeSummary,
    failure_analysis: failureAnalysis,
    next_hypothesis: nextHypothesis,
    change_type: changeType,
    agent_iterations: agentIterations,
    code_edits: codeEdits,
    per_episode: [{ regression, correct: result.correct, total: result.total }],
  });
  appendEntry(entry, ledgerPath);
  writeSummaryCsv(ledgerPath, summaryPath);
  if (!memoryOverride) memory.dispose();
  return { entry, result, regression };
}

module.exports = {
  GOLDEN_PATH,
  stats,
  expandSeedIndices,
  loadOrCreateGolden,
  checkRegression,
  evaluateIndicesInternal,
  runTrial,
};
