'use strict';

const { performance } = require('perf_hooks');

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[index];
}

/**
 * 通用基准：warmup 后统计 mean/median/p95/min/max（毫秒）。
 * fn 可以返回 Tensor/Promise；本函数只负责计时，不自动 dispose。
 */
async function benchmark(fn, { warmup = 3, iterations = 10 } = {}) {
  for (let i = 0; i < warmup; i++) await fn();
  const samples = [];
  for (let i = 0; i < iterations; i++) {
    const start = performance.now();
    await fn();
    samples.push(performance.now() - start);
  }
  const sorted = samples.slice().sort((a, b) => a - b);
  const mean = samples.reduce((a, b) => a + b, 0) / samples.length;
  return {
    mean,
    median: percentile(sorted, 50),
    p95: percentile(sorted, 95),
    min: sorted[0],
    max: sorted[sorted.length - 1],
    iterations,
    samples,
  };
}

/** 批量基准：cases = [{ name, fn, warmup?, iterations? }]。 */
async function benchmarkCases(cases, options = {}) {
  const results = [];
  for (const c of cases) {
    const stats = await benchmark(c.fn, { ...options, ...c });
    results.push({ name: c.name, ...stats });
  }
  return results;
}

module.exports = { benchmark, benchmarkCases, percentile };
