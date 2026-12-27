/**
 * Heuristic Learning policies for MNIST: CODE IS THE POLICY.
 *
 * There is no neural network and no gradient descent. A policy is a readable
 * program composed of:
 *   1) state detectors (src/features.js),
 *   2) deterministic prototype memory built from dev samples (class means or
 *      farthest-point medoids),
 *   3) explicit distance + rule-guard scoring code (this file),
 *   4) scalar config parameters tuned on dev only (src/search.js).
 *
 * Structural edits (v1..v5) are separate from scalar/config tuning (v6),
 * matching the Structural vs Scalar separation of the HL benchmark.
 */

const { tf, buildState, TOPO_DIM } = require('./features');
const { sampleIndices } = require('./idx');

const TOPO_SCALE = Float32Array.from([
  4.0, 1.2, 0.6, 0.6, 0.15, 0.15, 1.0, 1.0,
  1.0, 1.0, 1.0, 0.4, 0.4, 2.0, 1.0, 1.0,
]);

const DEFAULT_CONFIG = {
  wGrid: 1.0,
  wProj: 0.25,
  wTopo: 0.35,
  wRaw: 0.0,
  ruleGain: 1.0,
  deskewSign: -1,
  prototypesPerClass: 1,
  topoThreshold: 0.28,
};

/** Structural evolution of the policy code (no scalar tuning in these versions). */
const POLICY_VERSIONS = {
  v1_raw_centroid: {
    align: false,
    deskew: false,
    useChannels: ['raw'],
    rules: false,
    memorySamplesPerClass: 300,
    config: { wRaw: 1.0, wGrid: 0, wProj: 0, wTopo: 0, ruleGain: 0, prototypesPerClass: 1 },
  },
  v2_aligned_centroid: {
    align: true,
    deskew: false,
    useChannels: ['raw'],
    rules: false,
    memorySamplesPerClass: 300,
    config: { wRaw: 1.0, wGrid: 0, wProj: 0, wTopo: 0, ruleGain: 0, prototypesPerClass: 1 },
  },
  v3_deskew_grid: {
    align: true,
    deskew: true,
    useChannels: ['grid', 'proj'],
    rules: false,
    memorySamplesPerClass: 300,
    memoryPoolSize: 2000,
    config: { wGrid: 1.0, wProj: 0.25, wRaw: 0, wTopo: 0, ruleGain: 0, prototypesPerClass: 1, deskewSign: 1 },
  },
  v4_hybrid_rules: {
    align: true,
    deskew: false,
    useChannels: ['grid', 'proj', 'topo'],
    rules: true,
    memorySamplesPerClass: 300,
    memoryPoolSize: 2000,
    config: { wGrid: 1.0, wProj: 0.25, wTopo: 0.35, wRaw: 0, ruleGain: 1.0, prototypesPerClass: 1, deskewSign: 1 },
  },
  v5_multi_prototype: {
    align: true,
    deskew: false,
    useChannels: ['grid', 'proj', 'topo'],
    rules: true,
    memorySamplesPerClass: 1000,
    memoryPoolSize: 10000,
    config: { wGrid: 1.0, wProj: 0.25, wTopo: 0.35, wRaw: 0, ruleGain: 1.0, prototypesPerClass: 30, deskewSign: 1 },
  },
  v6_tuned: {
    align: true,
    deskew: false,
    useChannels: ['grid', 'proj', 'topo'],
    rules: true,
    memorySamplesPerClass: 1000,
    memoryPoolSize: 10000,
    // Structural settings are identical to v5; scalar fields are overridden by
    // results/search_best_mnist.json after dev-only search.
    config: { wGrid: 1.0, wProj: 0.25, wTopo: 0.35, wRaw: 0, ruleGain: 1.0, prototypesPerClass: 30, deskewSign: 1, topoThreshold: 0.28 },
  },
};

function resolvePolicy(version, overrideConfig = null) {
  const spec = POLICY_VERSIONS[version];
  if (!spec) throw new Error(`unknown policy version: ${version}`);
  const config = { ...DEFAULT_CONFIG, ...(spec.config || {}), ...(overrideConfig || {}) };
  return { version, spec, config };
}

/** Deterministic dev-pool indices used to construct prototype memory. */
function devMemoryIndices(policy) {
  return sampleIndices('dev', 1, policy.spec.memoryPoolSize || 2000);
}

function channelDimensions() {
  return { raw: 784, grid: 196, proj: 56, topo: TOPO_DIM };
}

function scaledTopo(topoData) {
  const out = new Float32Array(topoData.length);
  for (let i = 0; i < topoData.length; i++) {
    out[i] = topoData[i] * TOPO_SCALE[i % TOPO_DIM];
  }
  return out;
}

function extractChannel(state, name) {
  if (name === 'topo') return tf.tensor2d(scaledTopo(state.topoData), [state.n, TOPO_DIM]);
  return state[name];
}

/**
 * Deterministic k-means++ / Lloyd clustering into explicit prototype memory.
 * This is unsupervised centroid clustering on dev samples, NOT gradient-based
 * neural network training: the policy remains readable distance + rule code.
 */
function clusterPrototypes(features, k, seed = 7, iterations = 12) {
  const n = features.shape[0];
  if (k <= 1 || n <= k) return null;
  const data = features.dataSync();
  const dim = features.shape[1];
  let state = (seed * 2654435761) >>> 0;
  const rand = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const distTo = (row, proto) => {
    let d = 0;
    for (let j = 0; j < dim; j++) {
      const v = row[j] - proto[j];
      d += v * v;
    }
    return d;
  };
  const centers = [];
  const minDist = new Float32Array(n).fill(Infinity);
  // k-means++ seeding: start from the most typical sample, then weighted diversity.
  centers.push(data.subarray(0, dim));
  for (let i = 0; i < n; i++) minDist[i] = distTo(data.subarray(i * dim, (i + 1) * dim), centers[0]);
  for (let c = 1; c < k; c++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += minDist[i];
    if (sum <= 1e-12) break;
    let target = rand() * sum;
    let pick = n - 1;
    for (let i = 0; i < n; i++) {
      target -= minDist[i];
      if (target <= 0) {
        pick = i;
        break;
      }
    }
    const center = Float32Array.from(data.subarray(pick * dim, (pick + 1) * dim));
    centers.push(center);
    for (let i = 0; i < n; i++) {
      const d = distTo(data.subarray(i * dim, (i + 1) * dim), center);
      if (d < minDist[i]) minDist[i] = d;
    }
  }
  const kEff = centers.length;
  const assign = new Int32Array(n);
  for (let it = 0; it < iterations; it++) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      const row = data.subarray(i * dim, (i + 1) * dim);
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < kEff; c++) {
        const d = distTo(row, centers[c]);
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      if (assign[i] !== best) {
        assign[i] = best;
        changed++;
      }
    }
    const sums = Array.from({ length: kEff }, () => new Float32Array(dim));
    const counts = new Int32Array(kEff);
    for (let i = 0; i < n; i++) {
      const c = assign[i];
      counts[c]++;
      const row = data.subarray(i * dim, (i + 1) * dim);
      for (let j = 0; j < dim; j++) sums[c][j] += row[j];
    }
    for (let c = 0; c < kEff; c++) {
      if (counts[c] === 0) continue;
      for (let j = 0; j < dim; j++) centers[c][j] = sums[c][j] / counts[c];
    }
    if (changed === 0) break;
  }
  return tf.tensor2d(Float32Array.from(centers.reduce((a, b) => a.concat(Array.from(b)), [])), [kEff, dim]);
}

/**
 * Build explicit prototype memory from dev samples only.
 * Returns { channels: { name: tf.Tensor2D [10*K, dim] }, perClass: number[],
 *           labels: number[], meta: {...} }
 */
function buildMemoryFromState(state, labels, spec, config) {
  const channels = {};
  const K = Math.max(1, Number(config.prototypesPerClass) || 1);
  const rowLabels = [];
  for (const name of spec.useChannels) {
    const feat = extractChannel(state, name);
    const protoBlocks = [];
    rowLabels.length = 0;
    for (let digit = 0; digit < 10; digit++) {
      const classRows = [];
      for (let i = 0; i < labels.length; i++) {
        if (labels[i] === digit) classRows.push(i);
      }
      if (classRows.length === 0) throw new Error(`no dev memory samples for digit ${digit}`);
      const classFeat = tf.gather(feat, classRows);
      const clustered = K === 1 ? null : clusterPrototypes(classFeat, K, 7 + digit);
      if (clustered) {
        protoBlocks.push(clustered);
        for (let k = 0; k < clustered.shape[0]; k++) rowLabels.push(digit);
      } else {
        protoBlocks.push(tf.expandDims(tf.mean(classFeat, 0), 0));
        rowLabels.push(digit);
      }
      classFeat.dispose();
    }
    channels[name] = tf.concat(protoBlocks, 0);
    for (const b of protoBlocks) b.dispose();
    if (name === 'topo') feat.dispose();
  }
  return {
    channels,
    prototypesPerClass: rowLabels.length / 10,
    rowLabels,
    memorySamples: labels.length,
    meta: { align: spec.align, deskew: spec.deskew, deskewSign: config.deskewSign },
    dispose() {
      for (const name of Object.keys(channels)) channels[name].dispose();
    },
  };
}

function buildMemory(dataset, devIndices, policy) {
  const { spec, config } = policy;
  const memoryIndices = [];
  const memoryLabels = [];
  const perLabel = new Map();
  for (const idx of devIndices) {
    const label = dataset.train.labels[idx];
    const count = perLabel.get(label) || 0;
    if (count < spec.memorySamplesPerClass) {
      perLabel.set(label, count + 1);
      memoryIndices.push(idx);
      memoryLabels.push(label);
    }
  }
  const state = buildState(dataset, memoryIndices, {
    align: spec.align,
    deskew: spec.deskew,
    deskewSign: config.deskewSign,
    topoThreshold: config.topoThreshold,
  }, 'train');
  try {
    return buildMemoryFromState(state, memoryLabels, spec, config);
  } finally {
    state.dispose();
  }
}

/**
 * Explicit rule guards. Returns a [N, 10] Float32Array of score bonuses
 * (higher = more plausible digit); subtracted from total distance.
 */
function ruleBonuses(topoData, gain) {
  const n = topoData.length / TOPO_DIM;
  const bonus = new Float32Array(n * 10);
  if (!gain) return bonus;
  for (let i = 0; i < n; i++) {
    const b = bonus.subarray(i * 10, (i + 1) * 10);
    const t = topoData.subarray(i * TOPO_DIM, (i + 1) * TOPO_DIM);
    const ink = t[0];
    const holes = t[1];
    const components = t[2];
    const endpoints = t[4];
    const aspect = t[6];
    const leftMinusRight = t[8];
    const topMinusBottom = t[9];
    const centerInk = t[10];
    const topRight = t[14];
    const bottomLeft = t[15];

    if (ink < 0.005) continue; // empty stroke: no rule evidence

    // Topology loop guards: 8 has two holes; 0/6/9/4 have one; 1/2/3/5/7 none.
    if (holes >= 2) {
      b[8] += 1.2;
      for (const d of [0, 1, 2, 3, 4, 5, 6, 7, 9]) b[d] -= 0.35;
    } else if (holes === 1) {
      b[0] += 0.35;
      b[6] += 0.35;
      b[9] += 0.35;
      b[4] += 0.25;
      b[8] -= 0.45;
    } else {
      b[8] -= 0.75;
      b[0] -= 0.25;
      b[1] += 0.20;
    }

    // Narrow vertical stroke strongly indicates 1.
    if (aspect < 0.38) {
      b[1] += 0.75;
      b[0] -= 0.20;
      b[7] -= 0.15;
    }
    // Wide, low-aspect strokes are unlikely to be 1.
    if (aspect > 0.72) b[1] -= 0.45;

    // 7: heavy upper bar, ink concentrated top-right, no holes.
    if (holes === 0 && topMinusBottom > 0.06 && topRight > 0.05 && leftMinusRight < 0.0) {
      b[7] += 0.55;
    }
    // 2: heavy upper-right + bottom-left baseline, no holes.
    if (holes === 0 && topRight > 0.04 && bottomLeft > 0.04) {
      b[2] += 0.30;
    }
    // 0 / 8: ink distributed around a hollow center.
    if (centerInk < 0.12 && holes >= 1 && components === 1) {
      b[0] += 0.15;
      b[8] += 0.15;
    }
    // Detached components: 4 and 9 often split into two blobs.
    if (components >= 2 && holes <= 1) {
      b[4] += 0.20;
      b[9] += 0.15;
    }
    // Endpoint guards: 1 has few endpoints; 2/3/5 have two loose ends.
    if (endpoints <= 2 && holes === 0 && aspect < 0.55) b[1] += 0.20;
    if (endpoints >= 3 && holes === 0) b[3] += 0.10;

    for (let d = 0; d < 10; d++) b[d] *= gain;
  }
  return bonus;
}

/** Squared L2 distance matrix [N, 10*K] using TFJS matMul. */
function squaredDistance(sample, proto) {
  return tf.tidy(() => {
    const s2 = tf.reshape(tf.sum(tf.square(sample), 1), [-1, 1]);
    const p2 = tf.reshape(tf.sum(tf.square(proto), 1), [1, -1]);
    const dot = tf.matMul(sample, proto, false, true);
    return tf.maximum(tf.add(tf.sub(tf.add(s2, p2), tf.mul(tf.scalar(2), dot)), tf.scalar(0)), tf.scalar(0));
  });
}

/**
 * Score a batch of samples against prototype memory.
 * Returns { scores: Float32Array[N], probs: Float32Array[N], predictions: Int32Array[N] }
 * where scores are normalized negative distances used only for confidence display.
 */
function scoreBatch(state, memory, policy) {
  const { spec, config } = policy;
  const n = state.n;
  const slots = 10 * memory.prototypesPerClass;
  const total = tf.tidy(() => {
    let dist = tf.zeros([n, slots]);
    for (const name of spec.useChannels) {
      const w = Number(config[`w${name[0].toUpperCase()}${name.slice(1)}`] || 0);
      if (w <= 0) continue;
      const sample = extractChannel(state, name);
      const d2 = squaredDistance(sample, memory.channels[name]);
      dist = tf.add(dist, tf.mul(d2, tf.scalar(w)));
      // extractChannel returns an owned state tensor for non-topo channels;
      // only the temporary topo tensor created above must be released here.
      if (name === 'topo') sample.dispose();
    }
    return dist;
  });
  try {
    const distData = new Float32Array(total.dataSync());
    const bonus = spec.rules ? ruleBonuses(state.topoData, config.ruleGain) : null;
    const predictions = new Int32Array(n);
    const scores = new Float32Array(n);
    const probs = new Float32Array(n);
    const digitProbs = new Float32Array(n * 10);
    // Reduce K prototypes per digit by min distance, then apply rule bonus.
    for (let i = 0; i < n; i++) {
      const best = new Float32Array(10).fill(Infinity);
      for (let d = 0; d < 10; d++) {
        for (let k = 0; k < memory.prototypesPerClass; k++) {
          const v = distData[i * slots + d * memory.prototypesPerClass + k];
          if (v < best[d]) best[d] = v;
        }
        if (bonus) best[d] -= bonus[i * 10 + d];
      }
      let arg = 0;
      let minVal = best[0];
      for (let d = 1; d < 10; d++) {
        if (best[d] < minVal) {
          minVal = best[d];
          arg = d;
        }
      }
      predictions[i] = arg;
      // Confidence = softmax(-distance / scale), display-only normalization.
      let maxLogit = -Infinity;
      for (let d = 0; d < 10; d++) maxLogit = Math.max(maxLogit, -best[d] * 2.0);
      let sum = 0;
      const exp = new Float32Array(10);
      for (let d = 0; d < 10; d++) {
        exp[d] = Math.exp(-best[d] * 2.0 - maxLogit);
        sum += exp[d];
      }
      for (let d = 0; d < 10; d++) digitProbs[i * 10 + d] = exp[d] / sum;
      probs[i] = digitProbs[i * 10 + arg];
      scores[i] = -minVal;
    }
    return { predictions, scores, probs, digitProbs };
  } finally {
    total.dispose();
  }
}

/** Score a prebuilt state against labels; avoids recomputing features. */
function evaluateState(state, labels, policy, memory) {
  const { predictions, probs } = scoreBatch(state, memory, policy);
  const confusion = Array.from({ length: 10 }, () => new Array(10).fill(0));
  let correct = 0;
  for (let i = 0; i < state.n; i++) {
    const truth = labels[i];
    confusion[truth][predictions[i]]++;
    if (truth === predictions[i]) correct++;
  }
  return {
    accuracy: correct / state.n,
    correct,
    total: state.n,
    predictions: Array.from(predictions),
    probs: Array.from(probs),
    confusion,
    perEpisode: Array.from({ length: state.n }, (_, i) => ({ index: i, truth: labels[i], pred: predictions[i] })),
  };
}

/** Evaluate a policy on explicit dataset indices; returns accuracy + confusion. */
function evaluateIndices(dataset, indices, policy, memory, pool = 'train') {
  const state = buildState(dataset, indices, {
    align: policy.spec.align,
    deskew: policy.spec.deskew,
    deskewSign: policy.config.deskewSign,
    topoThreshold: policy.config.topoThreshold,
  }, pool);
  try {
    const labels = indices.map((idx) => dataset[pool].labels[idx]);
    return evaluateState(state, labels, policy, memory);
  } finally {
    state.dispose();
  }
}

module.exports = {
  TOPO_SCALE,
  DEFAULT_CONFIG,
  POLICY_VERSIONS,
  channelDimensions,
  resolvePolicy,
  devMemoryIndices,
  extractChannel,
  buildMemoryFromState,
  buildMemory,
  ruleBonuses,
  squaredDistance,
  scoreBatch,
  evaluateState,
  evaluateIndices,
};
