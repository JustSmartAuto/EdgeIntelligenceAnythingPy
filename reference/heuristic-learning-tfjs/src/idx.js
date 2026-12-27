/**
 * IDX (MNIST) binary loader + HL three-way seed split.
 *
 * No neural network, no gradient descent: this module only provides raw
 * observations and deterministic, auditable index splits.
 */

const fs = require('fs');
const path = require('path');

const IMAGES_MAGIC = 2051;
const LABELS_MAGIC = 2049;

const DEFAULT_DATA_DIR = path.resolve(__dirname, '../../../tests/mnist');

function readIdx(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.length < 8) throw new Error(`${filePath}: truncated IDX header`);
  const magic = buf.readUInt32BE(0);
  const count = buf.readUInt32BE(4);
  if (magic === IMAGES_MAGIC) {
    if (buf.length < 16) throw new Error(`${filePath}: truncated image header`);
    const rows = buf.readUInt32BE(8);
    const cols = buf.readUInt32BE(12);
    const expected = 16 + count * rows * cols;
    if (buf.length < expected) throw new Error(`${filePath}: expected ${expected} bytes, got ${buf.length}`);
    return {
      kind: 'images',
      magic,
      count,
      rows,
      cols,
      data: buf.subarray(16, expected),
    };
  }
  if (magic === LABELS_MAGIC) {
    const expected = 8 + count;
    if (buf.length < expected) throw new Error(`${filePath}: expected ${expected} bytes, got ${buf.length}`);
    return {
      kind: 'labels',
      magic,
      count,
      data: buf.subarray(8, expected),
    };
  }
  throw new Error(`${filePath}: unsupported IDX magic ${magic}`);
}

function loadDataset(dataDir = DEFAULT_DATA_DIR) {
  const trainImages = readIdx(path.join(dataDir, 'train-images-idx3-ubyte'));
  const trainLabels = readIdx(path.join(dataDir, 'train-labels-idx1-ubyte'));
  const testImages = readIdx(path.join(dataDir, 't10k-images-idx3-ubyte'));
  const testLabels = readIdx(path.join(dataDir, 't10k-labels-idx1-ubyte'));
  if (trainImages.count !== trainLabels.count || testImages.count !== testLabels.count) {
    throw new Error('image/label count mismatch');
  }
  return {
    dataDir,
    rows: trainImages.rows,
    cols: trainImages.cols,
    train: { images: trainImages.data, labels: trainLabels.data, count: trainImages.count },
    test: { images: testImages.data, labels: testLabels.data, count: testImages.count },
  };
}

/**
 * HL-style three-way split, faithful to the reference benchmark:
 *  - dev:     seed 0..19,     pool = train[0..20000)
 *  - holdout: seed 1000..1029, pool = train[20000..30000)
 *  - audit:   seed 2000..2019, pool = test[0..10000)
 *
 * A "seed" deterministically draws `episodes` distinct sample indices from the
 * split's pool. Structural edits and scalar search may ONLY use dev; holdout is
 * frozen comparison; audit is executed once at the end.
 */
const SPLITS = {
  dev: { pool: 'train', start: 0, stopExclusive: 20000, seeds: Array.from({ length: 20 }, (_, i) => i) },
  holdout: {
    pool: 'train',
    start: 20000,
    stopExclusive: 30000,
    seeds: Array.from({ length: 30 }, (_, i) => 1000 + i),
  },
  audit: {
    pool: 'test',
    start: 0,
    stopExclusive: 10000,
    seeds: Array.from({ length: 20 }, (_, i) => 2000 + i),
  },
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function splitConfig(split) {
  const cfg = SPLITS[split];
  if (!cfg) throw new Error(`unknown split: ${split}`);
  return cfg;
}

function sampleIndices(split, seed, episodes) {
  const cfg = splitConfig(split);
  const rand = mulberry32(Number(seed));
  const poolSize = cfg.stopExclusive - cfg.start;
  const take = Math.min(Math.max(1, episodes), poolSize);
  // Partial Fisher-Yates over a deterministic permutation of the pool.
  const pool = new Int32Array(poolSize);
  for (let i = 0; i < poolSize; i++) pool[i] = cfg.start + i;
  for (let i = 0; i < take; i++) {
    const j = i + Math.floor(rand() * (poolSize - i));
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
  }
  return Array.from(pool.subarray(0, take));
}

function assertSplitAllowed(split, operation) {
  splitConfig(split);
  if (operation === 'search' && split !== 'dev') {
    throw new Error(`scalar/config search may not use ${split} seeds (dev only)`);
  }
  if (operation === 'structural' && split !== 'dev') {
    throw new Error(`structural code edits may not be validated on ${split} seeds (dev only)`);
  }
}

module.exports = {
  DEFAULT_DATA_DIR,
  IMAGES_MAGIC,
  LABELS_MAGIC,
  SPLITS,
  readIdx,
  loadDataset,
  splitConfig,
  sampleIndices,
  mulberry32,
  assertSplitAllowed,
};
