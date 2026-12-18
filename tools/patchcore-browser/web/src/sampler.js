// Coreset 采样（UMD）：对齐原工程 src/patchcore/sampler.py
//   identity       : IdentitySampler
//   random         : RandomSampler（不放回随机抽样）
//   greedy         : GreedyCoresetSampler（完整 N×N 距离矩阵，内存 O(N²)，仅小数据）
//   approx_greedy  : ApproximateGreedyCoresetSampler（默认，PatchCore 论文用的近似贪心）
// 说明：torch 版把特征投影到 128 维只用随机 Linear（每次运行不同），这里用固定种子的
// 同分布均匀初始化，并把种子写进模型参数，保证可复现。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('sampler.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');
const PC = global.PatchCore || (global.PatchCore = {});
const ops = PC.ops || (PC.ops = require('./ops'));
const weights = PC.weights || (PC.weights = require('./weights'));

const sampler = PC.sampler || (PC.sampler = {});

function project(features, outDim, seed) {
  const [N, D] = features.shape;
  if (outDim <= 0 || D === outDim) return { reduced: features.clone(), projection: null };
  const rand = weights.mulberry32(seed >>> 0);
  const bound = 1 / Math.sqrt(D); // torch.nn.Linear 默认 kaiming_uniform(a=sqrt(5)) 的等价区间
  const data = new Float32Array(D * outDim);
  for (let i = 0; i < data.length; i++) data[i] = (rand() * 2 - 1) * bound;
  const p = TF.tensor2d(data, [D, outDim]);
  const reduced = TF.tidy(() => TF.matMul(features, p));
  return { reduced, projection: data };
}

function sqrtInPlace(arr) {
  for (let i = 0; i < arr.length; i++) arr[i] = Math.sqrt(arr[i]);
  return arr;
}

function argMax(arr) {
  let best = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      best = i;
    }
  }
  return best;
}

function pickRandom(n, count, seed) {
  const rand = weights.mulberry32(seed >>> 0);
  const pool = new Int32Array(n);
  for (let i = 0; i < n; i++) pool[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const t = pool[i];
    pool[i] = pool[j];
    pool[j] = t;
  }
  return Array.from(pool.slice(0, count));
}

// 近似贪心：每步只算“全量 vs 已选点”的距离，避免 N×N 矩阵
function approximateGreedy(features, percentage, opts = {}) {
  const N = features.shape[0];
  const numSamples = Math.max(1, Math.floor(N * percentage));
  const seed = opts.seed || 0;
  const { reduced } = project(features, opts.projectionDim || 128, seed);
  const numStart = Math.min(opts.startingPoints || 10, N);
  const startIdx = pickRandom(N, numStart, seed + 1);

  const startRows = TF.tidy(() => TF.gather(reduced, startIdx));
  const initDist = sqrtInPlace(ops.squaredDistances(reduced, startRows));
  const anchor = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let j = 0; j < numStart; j++) s += initDist[i * numStart + j];
    anchor[i] = s / numStart;
  }
  startRows.dispose();

  const selected = new Int32Array(numSamples);
  for (let t = 0; t < numSamples; t++) {
    const idx = argMax(anchor);
    selected[t] = idx;
    const row = TF.tidy(() => reduced.slice([idx, 0], [1, reduced.shape[1]]));
    const d = sqrtInPlace(ops.squaredDistances(reduced, row));
    for (let i = 0; i < N; i++) if (d[i] < anchor[i]) anchor[i] = d[i];
    row.dispose();
  }
  reduced.dispose();
  return selected;
}

// 精确贪心：完整 N×N 距离矩阵（对齐 GreedyCoresetSampler）
function greedy(features, percentage, opts = {}) {
  const N = features.shape[0];
  const numSamples = Math.max(1, Math.floor(N * percentage));
  if (N > (opts.maxN || 20000)) {
    throw new Error(`greedy 需要 N×N 距离矩阵，N=${N} 过大；请用 approx_greedy`);
  }
  const { reduced } = project(features, opts.projectionDim || 128, opts.seed || 0);
  const dm = sqrtInPlace(ops.squaredDistances(reduced, reduced)); // [N,N]
  const anchor = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let j = 0; j < N; j++) s += dm[i * N + j] * dm[i * N + j];
    anchor[i] = Math.sqrt(s); // torch.norm(distance_matrix, dim=1)
  }
  const selected = new Int32Array(numSamples);
  for (let t = 0; t < numSamples; t++) {
    const idx = argMax(anchor);
    selected[t] = idx;
    for (let i = 0; i < N; i++) {
      const d = dm[i * N + idx];
      if (d < anchor[i]) anchor[i] = d;
    }
  }
  reduced.dispose();
  return selected;
}

function randomSelect(features, percentage, opts = {}) {
  const N = features.shape[0];
  const numSamples = Math.max(1, Math.floor(N * percentage));
  return Int32Array.from(pickRandom(N, numSamples, opts.seed || 0).sort((a, b) => a - b));
}

// 返回 coreset 后的特征张量（调用方负责 dispose）
function run(method, features, opts = {}) {
  const percentage = opts.percentage === undefined ? 0.1 : opts.percentage;
  const N = features.shape[0];
  if (method === 'identity' || percentage >= 1) return features.clone();
  let idx;
  if (method === 'random') idx = randomSelect(features, percentage, opts);
  else if (method === 'greedy') idx = greedy(features, percentage, opts);
  else if (method === 'approx_greedy') idx = approximateGreedy(features, percentage, opts);
  else throw new Error(`未知 sampler: ${method}`);
  const sorted = Array.from(idx);
  return TF.tidy(() => TF.gather(features, sorted));
}

sampler.run = run;
sampler.pickRandom = pickRandom;
sampler.project = project;
})(typeof window !== 'undefined' ? window : globalThis);
