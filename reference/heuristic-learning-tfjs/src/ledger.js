/**
 * Append-only trial ledger (HL benchmark schema).
 *
 * Every structural edit, scalar search candidate and frozen evaluation appends
 * an immutable JSONL record containing failure_analysis and next_hypothesis.
 * Older records are never rewritten.
 */

const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { execFileSync } = require('child_process');

const RESULTS_DIR = path.resolve(__dirname, '../results');
const DEFAULT_LEDGER_PATH = path.join(RESULTS_DIR, 'trials.jsonl');
const DEFAULT_SUMMARY_PATH = path.join(RESULTS_DIR, 'summary.csv');

const REQUIRED_FIELDS = [
  'timestamp',
  'environment',
  'policy_version',
  'git_commit',
  'diff_identifier',
  'config',
  'seed_range',
  'episodes',
  'score_stats',
  'environment_steps',
  'wall_clock_seconds',
  'tests_run',
  'pass_fail',
  'change_summary',
  'failure_analysis',
  'next_hypothesis',
  'change_type',
  'agent_iterations',
  'code_edits',
  'llm_cost',
  'runtime_metadata',
];

function utcNowIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
}

function runGit(args) {
  try {
    return execFileSync('git', args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  } catch (_) {
    return 'unavailable';
  }
}

function gitCommit() {
  return runGit(['rev-parse', '--short', 'HEAD']);
}

function diffIdentifier() {
  const diff = runGit(['diff', '--', '.']);
  if (diff === 'unavailable') return 'unavailable';
  if (!diff) return 'clean';
  return crypto.createHash('sha256').update(diff).digest('hex').slice(0, 12);
}

function runtimeMetadata() {
  return {
    runtime: 'node',
    node_version: process.version,
    tfjs_version: require('@tensorflow/tfjs').version.tfjs,
    platform: process.platform,
    arch: process.arch,
    dataset: 'tests/mnist (IDX)',
  };
}

function validateEntry(entry) {
  const missing = REQUIRED_FIELDS.filter((f) => !(f in entry)).sort();
  if (missing.length) throw new Error(`ledger entry missing required fields: ${missing.join(', ')}`);
  for (const key of ['mean', 'std', 'median', 'min', 'max']) {
    if (!(key in entry.score_stats)) throw new Error(`score_stats missing ${key}`);
  }
  for (const key of ['split', 'start', 'stop_exclusive', 'seeds']) {
    if (!(key in entry.seed_range)) throw new Error(`seed_range missing ${key}`);
  }
}

function makeTrialEntry({
  environment = 'MNIST-IDX',
  policy_version,
  config,
  seed_split,
  seeds,
  episodes,
  score_stats,
  environment_steps,
  wall_clock_seconds,
  tests_run = [],
  pass_fail = 'pass',
  change_summary,
  failure_analysis,
  next_hypothesis,
  change_type,
  agent_iterations = 0,
  code_edits = 0,
  per_episode = [],
  error = null,
}) {
  const start = seeds.length ? Math.min(...seeds) : null;
  const stop = seeds.length ? Math.max(...seeds) + 1 : null;
  return {
    timestamp: utcNowIso(),
    environment,
    policy_version,
    git_commit: gitCommit(),
    diff_identifier: diffIdentifier(),
    config,
    seed_range: { split: seed_split, start, stop_exclusive: stop, seeds },
    episodes,
    score_stats,
    environment_steps,
    wall_clock_seconds: Number(wall_clock_seconds.toFixed(6)),
    tests_run,
    pass_fail,
    change_summary,
    failure_analysis,
    next_hypothesis,
    change_type,
    agent_iterations,
    code_edits,
    llm_cost: {
      calls: 'unavailable',
      prompt_tokens: 'unavailable',
      completion_tokens: 'unavailable',
      total_tokens: 'unavailable',
      source: 'not exposed by local runtime',
    },
    runtime_metadata: runtimeMetadata(),
    per_episode,
    error,
  };
}

function appendEntry(entry, ledgerPath = DEFAULT_LEDGER_PATH) {
  validateEntry(entry);
  fs.mkdirSync(path.dirname(ledgerPath), { recursive: true });
  fs.appendFileSync(ledgerPath, JSON.stringify(entry) + '\n', 'utf8');
}

function readEntries(ledgerPath = DEFAULT_LEDGER_PATH) {
  if (!fs.existsSync(ledgerPath)) return [];
  return fs.readFileSync(ledgerPath, 'utf8')
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line, idx) => {
      const entry = JSON.parse(line);
      try {
        validateEntry(entry);
      } catch (err) {
        throw new Error(`${ledgerPath}:${idx + 1}: ${err.message}`);
      }
      return entry;
    });
}

function fmt(v) {
  return v === null || v === undefined ? '' : Number(v).toPrecision(6);
}

function writeSummaryCsv(ledgerPath = DEFAULT_LEDGER_PATH, summaryPath = DEFAULT_SUMMARY_PATH) {
  const entries = readEntries(ledgerPath);
  const fields = [
    'timestamp', 'environment', 'policy_version', 'change_type', 'split',
    'seed_start', 'seed_stop_exclusive', 'episodes', 'mean', 'std', 'median',
    'min', 'max', 'environment_steps', 'wall_clock_seconds', 'pass_fail',
    'git_commit', 'diff_identifier', 'agent_iterations', 'code_edits',
    'change_summary', 'failure_analysis', 'next_hypothesis',
  ];
  const rows = [fields.join(',')];
  const esc = (s) => `"${String(s ?? '').replace(/"/g, '""')}"`;
  for (const e of entries) {
    const s = e.score_stats;
    const r = e.seed_range;
    rows.push([
      e.timestamp, e.environment, e.policy_version, e.change_type, r.split,
      r.start, r.stop_exclusive, e.episodes, fmt(s.mean), fmt(s.std), fmt(s.median),
      fmt(s.min), fmt(s.max), e.environment_steps, e.wall_clock_seconds, e.pass_fail,
      e.git_commit, e.diff_identifier, e.agent_iterations, e.code_edits,
      esc(e.change_summary), esc(e.failure_analysis), esc(e.next_hypothesis),
    ].join(','));
  }
  fs.mkdirSync(path.dirname(summaryPath), { recursive: true });
  fs.writeFileSync(summaryPath, rows.join('\n') + '\n', 'utf8');
}

module.exports = {
  RESULTS_DIR,
  DEFAULT_LEDGER_PATH,
  DEFAULT_SUMMARY_PATH,
  REQUIRED_FIELDS,
  utcNowIso,
  gitCommit,
  diffIdentifier,
  runtimeMetadata,
  validateEntry,
  makeTrialEntry,
  appendEntry,
  readEntries,
  writeSummaryCsv,
};
