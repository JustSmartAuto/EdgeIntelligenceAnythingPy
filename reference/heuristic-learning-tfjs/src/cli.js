#!/usr/bin/env node
/**
 * Heuristic Learning TFJS MNIST CLI.
 *
 * Commands:
 *   run                     Full HL iteration loop (v1..v5 structural, v6 scalar search, holdout/audit)
 *   search                  Scalar/config search on dev only
 *   eval --version v6_tuned --split audit
 *   infer --split audit --index 12 [--top 5] [--json]
 *   infer --idx-file <path> --index 0
 *   report                  Generate results/report.md from the append-only ledger
 */

const fs = require('fs');
const path = require('path');
const { loadDataset, splitConfig } = require('./idx');
const { buildState, TOPO_NAMES } = require('./features');
const { resolvePolicy, buildMemory, devMemoryIndices, scoreBatch, evaluateIndices } = require('./policies');
const { runTrial, loadOrCreateGolden, stats } = require('./evaluate');
const { runScalarSearch, BEST_CONFIG_PATH } = require('./search');
const { RESULTS_DIR, readEntries, writeSummaryCsv, gitCommit } = require('./ledger');

function parseArgs(argv) {
  const out = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const key = a.slice(2);
      const next = argv[i + 1];
      if (next === undefined || next.startsWith('--')) out[key] = true;
      else {
        out[key] = next;
        i++;
      }
    } else out._.push(a);
  }
  return out;
}

const STRUCTURAL_ITERATIONS = [
  {
    version: 'v1_raw_centroid',
    changeSummary: 'Baseline code-as-policy: 28x28 raw-intensity nearest class mean, no geometric detector.',
    failureAnalysis: 'Raw pixel templates are sensitive to writing position; stroke drift produces large L2 distance.',
    nextHypothesis: 'Add explicit center-of-mass detector and integer-shift alignment before template matching.',
    codeEdits: 1,
  },
  {
    version: 'v2_aligned_centroid',
    changeSummary: 'Structural edit: TFJS intensity centroid + padded gather alignment; raw nearest class mean preserved.',
    failureAnalysis: 'Centroid alignment removes translation but 784-d raw templates remain noisy and slant-sensitive.',
    nextHypothesis: 'Add second-moment deskew and 14x14 pooled grid + projection profile channels.',
    codeEdits: 2,
  },
  {
    version: 'v3_deskew_grid',
    changeSummary: 'Structural edit: second-moment skew detector, bucketed bilinear TFJS deskew, 14x14 pooled grid + row/column projections.',
    failureAnalysis: 'Bilinear deskew interpolation blurs strokes and hurts accuracy once pooled features are used; template distance alone also confuses topologically distinct pairs (0/8, 6/9, 1/7).',
    nextHypothesis: 'Drop deskew (keep centroid alignment), add 16 discrete topology detectors with explicit loop/aspect/quadrant rule guards.',
    codeEdits: 3,
  },
  {
    version: 'v4_hybrid_rules',
    changeSummary: 'Structural edit: remove deskew; 16 topological features + explicit loop/aspect/quadrant rule guards combined with grid/projection distances.',
    failureAnalysis: 'A single class mean under-represents multimodal handwriting styles within each digit class.',
    nextHypothesis: 'Replace class means with deterministic k-means++ / Lloyd clustered prototype memory (K=30) per digit.',
    codeEdits: 4,
  },
  {
    version: 'v5_multi_prototype',
    changeSummary: 'Structural edit: K=30 deterministic clustered prototypes per digit from 10,000 dev samples; hybrid channels + rules retained.',
    failureAnalysis: 'Channel weights and rule gain are still hand-picked; farthest-point medoids were rejected because extreme outliers degraded typical samples.',
    nextHypothesis: 'Freeze structure and run scalar-only config search on dev seeds with mean - 0.5*std selection.',
    codeEdits: 5,
  },
];

function cmdRun(args) {
  const dataset = loadDataset(args.data);
  const episodes = Number(args.episodes || 100);
  const maxCandidates = Number(args['max-candidates'] || 108);
  const golden = loadOrCreateGolden(dataset);
  console.log(`Golden regression trace: min_correct=${golden.min_correct}/${golden.indices.length}`);

  let bestDev = 0;
  for (const iter of STRUCTURAL_ITERATIONS) {
    const { entry, result, regression } = runTrial({
      dataset,
      policyVersion: iter.version,
      split: 'dev',
      episodes,
      changeType: 'structural',
      changeSummary: iter.changeSummary,
      failureAnalysis: iter.failureAnalysis,
      nextHypothesis: iter.nextHypothesis,
      agentIterations: 1,
      codeEdits: iter.codeEdits,
      golden,
    });
    bestDev = Math.max(bestDev, result.accuracy);
    console.log(
      `${iter.version.padEnd(20)} dev acc=${(result.accuracy * 100).toFixed(2)}% ` +
      `seed_mean=${(entry.score_stats.mean * 100).toFixed(2)}% ` +
      `regression=${regression.correct}/${regression.minCorrect} pass=${entry.pass_fail}`
    );
  }

  console.log(`Scalar search on dev (max ${maxCandidates} candidates)...`);
  const search = runScalarSearch(dataset, {
    policyVersion: 'v6_tuned',
    episodes,
    maxCandidates,
    golden,
  });
  if (!search.bestEntry) throw new Error('scalar search found no passing candidate');
  console.log(
    `v6_tuned best dev acc=${(search.bestEntry.accuracy * 100).toFixed(2)}% ` +
    `robust=${(search.bestEntry.robust * 100).toFixed(2)}% config=${JSON.stringify(search.bestConfig)}`
  );

  // Frozen evaluations: holdout (frozen comparison), audit (once, t10k).
  for (const split of ['holdout', 'audit']) {
    const { entry, result, regression } = runTrial({
      dataset,
      policyVersion: 'v6_tuned',
      configOverride: search.bestConfig,
      split,
      episodes: split === 'audit' ? 500 : 200,
      changeType: 'frozen evaluation',
      changeSummary: `Frozen final policy v6_tuned evaluated once on ${split} seeds (no tuning).`,
      failureAnalysis: 'See per-class confusion matrix in results/report.md for remaining heuristic failure modes.',
      nextHypothesis: 'Structural rule refinement on dev only, followed by a fresh frozen holdout/audit run.',
      golden,
    });
    console.log(
      `${split.padEnd(20)} acc=${(result.accuracy * 100).toFixed(2)}% ` +
      `(${result.correct}/${result.total}) seed_mean=${(entry.score_stats.mean * 100).toFixed(2)}% ` +
      `pass=${entry.pass_fail}`
    );
  }
  cmdReport({});
}

function cmdSearch(args) {
  const dataset = loadDataset(args.data);
  const golden = fs.existsSync(require('./evaluate').GOLDEN_PATH)
    ? JSON.parse(fs.readFileSync(require('./evaluate').GOLDEN_PATH, 'utf8'))
    : null;
  const search = runScalarSearch(dataset, {
    policyVersion: 'v6_tuned',
    episodes: Number(args.episodes || 100),
    maxCandidates: Number(args['max-candidates'] || 108),
    golden,
  });
  console.log('best:', JSON.stringify(search.bestEntry));
}

function cmdEval(args) {
  const dataset = loadDataset(args.data);
  const version = args.version || 'v6_tuned';
  const split = args.split || 'audit';
  const config = fs.existsSync(BEST_CONFIG_PATH) && version === 'v6_tuned'
    ? JSON.parse(fs.readFileSync(BEST_CONFIG_PATH, 'utf8'))
    : null;
  const policy = resolvePolicy(version, config);
  const memory = buildMemory(dataset, devMemoryIndices(policy), policy);
  const cfg = splitConfig(split);
  const indices = [];
  for (let i = cfg.start; i < cfg.stopExclusive; i++) indices.push(i);
  const result = evaluateIndices(dataset, indices, policy, memory, cfg.pool);
  memory.dispose();
  console.log(`${version} on ${split} (${cfg.pool}[${cfg.start},${cfg.stopExclusive})): ` +
    `${(result.accuracy * 100).toFixed(2)}% (${result.correct}/${result.total})`);
  console.log('confusion (rows=true, cols=pred):');
  console.log('    ' + Array.from({ length: 10 }, (_, i) => String(i).padStart(5)).join(''));
  result.confusion.forEach((row, i) => {
    console.log(String(i).padStart(3) + ' ' + row.map((v) => String(v).padStart(5)).join(''));
  });
  if (args.log) {
    const { entry } = runTrial({
      dataset,
      policyVersion: version,
      configOverride: config,
      split,
      episodes: Number(args.episodes || 500),
      changeType: 'frozen evaluation',
      changeSummary: `Explicit frozen evaluation of ${version} on ${split}.`,
      failureAnalysis: 'See confusion matrix.',
      nextHypothesis: 'Continue dev-only structural refinement.',
    });
    console.log('logged entry:', entry.timestamp);
  }
}

function cmdInfer(args) {
  const dataset = loadDataset(args.data);
  const split = args.split || 'audit';
  const cfg = splitConfig(split);
  const index = Number(args.index ?? 0);
  const pool = cfg.pool;
  const globalIndex = cfg.start + index;
  if (globalIndex < 0 || globalIndex >= dataset[pool].labels.length) {
    throw new Error(`index ${index} out of range for split ${split}`);
  }
  const version = args.version || 'v6_tuned';
  const config = fs.existsSync(BEST_CONFIG_PATH) && version === 'v6_tuned'
    ? JSON.parse(fs.readFileSync(BEST_CONFIG_PATH, 'utf8'))
    : null;
  const policy = resolvePolicy(version, config);
  const memory = buildMemory(dataset, devMemoryIndices(policy), policy);
  const state = buildState(dataset, [globalIndex], {
    align: policy.spec.align,
    deskew: policy.spec.deskew,
    deskewSign: policy.config.deskewSign,
    topoThreshold: policy.config.topoThreshold,
  }, pool);
  const scored = scoreBatch(state, memory, policy);
  const topK = Number(args.top || 5);
  const order = Array.from({ length: 10 }, (_, d) => d)
    .sort((a, b) => scored.digitProbs[b] - scored.digitProbs[a])
    .slice(0, topK);
  const truth = dataset[pool].labels[globalIndex];
  const prediction = scored.predictions[0];
  const out = {
    version,
    split,
    index,
    global_index: globalIndex,
    true_label: truth,
    prediction,
    correct: prediction === truth,
    confidence: scored.probs[0],
    top_k: order.map((d) => ({ digit: d, confidence: scored.digitProbs[d] })),
    topology: Object.fromEntries(TOPO_NAMES.map((name, i) => [name, Number(state.topoData[i].toFixed(4))])),
    config: policy.config,
    git_commit: gitCommit(),
  };
  state.dispose();
  memory.dispose();
  if (args.json) {
    console.log(JSON.stringify(out, null, 2));
  } else {
    console.log(`[${version}] ${split}#${index} (${pool}[${globalIndex}]) true=${truth} pred=${prediction} ` +
      `${prediction === truth ? 'OK' : 'WRONG'} conf=${(out.confidence * 100).toFixed(1)}%`);
    console.log('top-' + topK + ': ' + out.top_k.map((x) => `${x.digit}:${(x.confidence * 100).toFixed(1)}%`).join('  '));
    console.log('topology: ' + Object.entries(out.topology).map(([k, v]) => `${k}=${v}`).join(' '));
  }
}

function cmdReport() {
  const entries = readEntries();
  const structural = entries.filter((e) => e.change_type === 'structural');
  const searches = entries.filter((e) => e.change_type === 'scalar/config tuning');
  const frozen = entries.filter((e) => e.change_type === 'frozen evaluation');
  const best = searches.reduce((a, b) =>
    (!a || (b.score_stats.robust_selection ?? -1) > (a.score_stats.robust_selection ?? -1)) ? b : a, null);
  const lines = [
    '# Heuristic Learning TFJS MNIST — 实验报告',
    '',
    `- 提交：\`${gitCommit()}\` · 账本记录：${entries.length} 条（append-only \`results/trials.jsonl\`）`,
    '- Policy 形态：代码即策略（TFJS 张量运算 + 显式拓扑规则 + 确定性原型记忆），无神经网络与梯度下降。',
    '',
    '## 一、结构性迭代（dev seeds 0..19）',
    '',
    '| 版本 | dev 准确率 | seed 均值 | 回归测试 | 结构改动 |',
    '| --- | ---: | ---: | --- | --- |',
  ];
  for (const e of structural) {
    lines.push(`| \`${e.policy_version}\` | ${(e.score_stats.accuracy * 100).toFixed(2)}% | ` +
      `${(e.score_stats.mean * 100).toFixed(2)}% | ${e.pass_fail} | ${e.change_summary.replace(/\|/g, '/')} |`);
  }
  lines.push('', '## 二、标量/配置搜索（仅 dev，mean - 0.5*std）', '',
    `- 候选数：${searches.length}；最佳候选：\`${best ? best.policy_version : 'n/a'}\` ` +
    `dev 准确率 ${best ? (best.score_stats.accuracy * 100).toFixed(2) : 'n/a'}%，` +
    `稳健分 ${best ? (best.score_stats.robust_selection * 100).toFixed(2) : 'n/a'}%`,
    `- 最佳配置：\`${best ? JSON.stringify(best.config) : '{}'}\``,
    '', '## 三、冻结评估（holdout / audit）', '',
    '| split | 准确率 | 样本数 | 备注 |', '| --- | ---: | ---: | --- |');
  for (const e of frozen) {
    lines.push(`| ${e.seed_range.split} | ${(e.score_stats.accuracy * 100).toFixed(2)}% | ` +
      `${e.episodes} | ${e.change_summary.replace(/\|/g, '/')} |`);
  }
  lines.push('', '## 四、失败分析与下一轮假设', '');
  for (const e of structural) {
    lines.push(`### ${e.policy_version}`, '', `- **失败分析**：${e.failure_analysis}`,
      `- **下一假设**：${e.next_hypothesis}`, '');
  }
  lines.push('## 五、复现命令', '',
    '```bash',
    'cd reference/heuristic-learning-tfjs',
    'npm install --registry=https://registry.npmmirror.com',
    'npm run run                                   # 完整 HL 迭代 + 搜索 + 冻结评估',
    'node src/cli.js infer --split audit --index 12 # 单样本推理',
    'node src/cli.js eval --version v6_tuned --split audit',
    'npm test',
    '```',
    '');
  fs.mkdirSync(RESULTS_DIR, { recursive: true });
  const out = path.join(RESULTS_DIR, 'report.md');
  fs.writeFileSync(out, lines.join('\n'), 'utf8');
  console.log('report written:', out);
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const cmd = args._[0] || 'run';
  switch (cmd) {
    case 'run': cmdRun(args); break;
    case 'search': cmdSearch(args); break;
    case 'eval': cmdEval(args); break;
    case 'infer': cmdInfer(args); break;
    case 'report': cmdReport(args); break;
    default:
      console.error(`unknown command: ${cmd}`);
      process.exit(1);
  }
}

if (require.main === module) main();

module.exports = { parseArgs, cmdRun, cmdSearch, cmdEval, cmdInfer, cmdReport };
