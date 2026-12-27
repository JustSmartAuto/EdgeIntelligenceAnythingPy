/**
 * Scalar/config search baseline, strictly separated from structural code edits.
 *
 * Faithful to HL benchmark: search may only use dev seeds; holdout/audit are
 * hard-gated. Selection score = mean - std_penalty * std on dev seeds.
 */

const fs = require('fs');
const path = require('path');
const { assertSplitAllowed, splitConfig, sampleIndices } = require('./idx');
const { buildState } = require('./features');
const { resolvePolicy, buildMemoryFromState, devMemoryIndices, evaluateState } = require('./policies');
const { stats, expandSeedIndices, checkRegression } = require('./evaluate');
const { RESULTS_DIR, appendEntry, makeTrialEntry, writeSummaryCsv } = require('./ledger');

const BEST_CONFIG_PATH = path.join(RESULTS_DIR, 'search_best_mnist.json');

function candidateConfigs() {
  const configs = [];
  for (const wGrid of [0.7, 1.0, 1.3]) {
    for (const wProj of [0.1, 0.25, 0.45]) {
      for (const wTopo of [0.2, 0.35, 0.55]) {
        for (const ruleGain of [0.0, 0.6, 1.0, 1.5]) {
          configs.push({
            wGrid,
            wProj,
            wTopo,
            wRaw: 0.0,
            ruleGain,
            prototypesPerClass: 30,
            deskewSign: 1,
            topoThreshold: 0.28,
          });
        }
      }
    }
  }
  return configs;
}

function runScalarSearch(dataset, {
  policyVersion = 'v6_tuned',
  seeds = null,
  episodes = 100,
  stdPenalty = 0.5,
  maxCandidates = 108,
  golden = null,
  appendLedger = true,
} = {}) {
  assertSplitAllowed('dev', 'search');
  const seedList = seeds || splitConfig('dev').seeds;
  const { indices } = expandSeedIndices('dev', seedList, episodes);
  const devLabels = indices.map((i) => dataset.train.labels[i]);
  const policy = resolvePolicy(policyVersion);
  const spec = policy.spec;
  const baseConfig = policy.config;

  // Feature extraction and prototype memory are structural; build them once,
  // then evaluate all scalar candidates on the cached TFJS tensors.
  const devState = buildState(dataset, indices, {
    align: spec.align,
    deskew: spec.deskew,
    deskewSign: baseConfig.deskewSign,
    topoThreshold: baseConfig.topoThreshold,
  }, 'train');
  const memoryIndices = devMemoryIndices(policy);
  const memoryState = buildState(dataset, memoryIndices, {
    align: spec.align,
    deskew: spec.deskew,
    deskewSign: baseConfig.deskewSign,
    topoThreshold: baseConfig.topoThreshold,
  }, 'train');
  const memoryLabels = memoryIndices.map((i) => dataset.train.labels[i]);
  const memory = buildMemoryFromState(memoryState, memoryLabels, spec, baseConfig);

  const candidates = candidateConfigs().slice(0, maxCandidates);
  let bestConfig = null;
  let bestScore = -Infinity;
  let bestEntry = null;
  const t0 = Date.now();

  try {
    for (let i = 0; i < candidates.length; i++) {
      const config = candidates[i];
      for (const key of ['prototypesPerClass', 'deskewSign', 'topoThreshold']) {
        if (config[key] !== baseConfig[key]) {
          throw new Error(`scalar search may not vary structural key ${key}`);
        }
      }
      const candidatePolicy = resolvePolicy(policyVersion, config);
      const result = evaluateState(devState, devLabels, candidatePolicy, memory);
      const regression = golden ? checkRegression(dataset, candidatePolicy, memory, golden) : null;
      const selectionScore = result.accuracy - stdPenalty * 0.0; // per-seed std below
      const posByIndex = new Map();
      for (let j = 0; j < indices.length; j++) posByIndex.set(indices[j], j);
      const seedAccuracies = seedList.map((seed) => {
        const sub = sampleIndices('dev', seed, episodes);
        let ok = 0;
        for (const idx of sub) {
          const pos = posByIndex.get(idx);
          if (pos !== undefined && result.predictions[pos] === dataset.train.labels[idx]) ok++;
        }
        return ok / sub.length;
      });
      const s = stats(seedAccuracies);
      const robust = s.mean - stdPenalty * s.std;
      const passFail = regression && !regression.passed ? 'fail' : 'pass';
      if (passFail === 'pass' && robust > bestScore) {
        bestScore = robust;
        bestConfig = config;
        bestEntry = { config, accuracy: result.accuracy, mean: s.mean, std: s.std, robust };
      }
      if (appendLedger) {
        const entry = makeTrialEntry({
          policy_version: policyVersion,
          config,
          seed_split: 'dev',
          seeds: seedList,
          episodes: indices.length,
          score_stats: { ...s, accuracy: result.accuracy, robust_selection: robust },
          environment_steps: indices.length * 784,
          wall_clock_seconds: (Date.now() - t0) / 1000,
          tests_run: regression ? ['ledger_schema', 'split_guard', 'golden_regression_trace'] : ['ledger_schema', 'split_guard'],
          pass_fail: passFail,
          change_summary: `Scalar search candidate ${i + 1}/${candidates.length} on dev; no structural logic changed.`,
          failure_analysis: 'Evaluated all scalar candidates on dev seeds; failures retained in ledger.',
          next_hypothesis: `Select best scalar config on dev only using mean - ${stdPenalty} * std.`,
          change_type: 'scalar/config tuning',
          agent_iterations: 1,
          code_edits: 0,
          per_episode: [{ accuracy: result.accuracy, robust_selection: robust, selection_score: selectionScore }],
        });
        appendEntry(entry);
        writeSummaryCsv();
      }
    }
    if (bestConfig) {
      fs.mkdirSync(RESULTS_DIR, { recursive: true });
      fs.writeFileSync(BEST_CONFIG_PATH, JSON.stringify(bestConfig, null, 2) + '\n', 'utf8');
    }
    return { bestEntry, bestConfig, candidates: candidates.length };
  } finally {
    memory.dispose();
    memoryState.dispose();
    devState.dispose();
  }
}

module.exports = { BEST_CONFIG_PATH, candidateConfigs, runScalarSearch };
