/**
 * TFJS state representation for Heuristic Learning on MNIST.
 *
 * Everything here is explicit, inspectable code (detectors, moments,
 * alignment, projections, topology). No trainable weights and no gradients.
 * TFJS provides the tensor algebra; JS provides discrete topology rules.
 */

const tf = require('@tensorflow/tfjs');

const ROWS = 28;
const COLS = 28;
const PIXELS = ROWS * COLS;
const PAD = 3;
const PADDED = ROWS + 2 * PAD;
const TOPO_DIM = 16;
const TOPO_NAMES = [
  'ink',
  'holes',
  'components',
  'euler',
  'endpoints',
  'branchpoints',
  'aspect',
  'bboxFill',
  'leftMinusRightInk',
  'topMinusBottomInk',
  'centerInk',
  'hCrossings',
  'vCrossings',
  'strokeWidthProxy',
  'topRightInk',
  'bottomLeftInk',
];

function coordGrid(size) {
  return tf.tidy(() => tf.range(0, size, 1, 'float32'));
}

const X_GRID = coordGrid(COLS);
const Y_GRID = coordGrid(ROWS);

/** Return raw [N, 784] float32 tensor in [0,1] for the given dataset indices. */
function rawBatch(dataset, indices, pool = 'train') {
  const src = dataset[pool].images;
  const buf = new Float32Array(indices.length * PIXELS);
  for (let i = 0; i < indices.length; i++) {
    const base = indices[i] * PIXELS;
    const off = i * PIXELS;
    for (let p = 0; p < PIXELS; p++) buf[off + p] = src[base + p] / 255;
  }
  return tf.tensor2d(buf, [indices.length, PIXELS]);
}

/** Compute per-image intensity centroid + second-moment skew angle using TFJS. */
function computeMoments(t2d) {
  const n = t2d.shape[0];
  return tf.tidy(() => {
    const img = t2d.reshape([n, ROWS, COLS]);
    const mass = tf.sum(img, [1, 2]); // [N]
    const safeMass = tf.maximum(mass, tf.scalar(1e-6));
    const cx = tf.div(tf.sum(tf.mul(img, X_GRID), [1, 2]), safeMass);
    const cy = tf.div(tf.sum(tf.mul(img, Y_GRID), [1, 2]), safeMass);
    const dx = tf.sub(tf.scalar(13.5), cx);
    const dy = tf.sub(tf.scalar(13.5), cy);

    const xc = tf.sub(X_GRID, tf.reshape(cx, [n, 1]));
    const yc = tf.sub(Y_GRID, tf.reshape(cy, [n, 1]));
    const x2 = tf.reshape(tf.square(xc), [n, 1, COLS]);
    const y2 = tf.reshape(tf.square(yc), [n, ROWS, 1]);
    const xy = tf.mul(tf.reshape(xc, [n, 1, COLS]), tf.reshape(yc, [n, ROWS, 1]));
    const mu20 = tf.div(tf.sum(tf.mul(img, x2), [1, 2]), safeMass);
    const mu02 = tf.div(tf.sum(tf.mul(img, y2), [1, 2]), safeMass);
    const mu11 = tf.div(tf.sum(tf.mul(img, xy), [1, 2]), safeMass);
    const theta = tf.mul(
      tf.scalar(0.5),
      tf.atan2(tf.mul(tf.scalar(2), mu11), tf.sub(mu20, mu02))
    );
    return {
      dx: Array.from(dx.dataSync()),
      dy: Array.from(dy.dataSync()),
      theta: Array.from(theta.dataSync()),
    };
  });
}

/** Group indices by a discrete key. */
function groupBy(values, keyFn) {
  const groups = new Map();
  for (let i = 0; i < values.length; i++) {
    const key = keyFn(values[i], i);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(i);
  }
  return groups;
}

const shiftMapCache = new Map();
function getShiftMap(dx, dy) {
  const key = `${dx},${dy}`;
  if (shiftMapCache.has(key)) return shiftMapCache.get(key);
  const map = new Int32Array(PIXELS);
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const sr = Math.max(0, Math.min(PADDED - 1, r + PAD + dy));
      const sc = Math.max(0, Math.min(PADDED - 1, c + PAD + dx));
      map[r * COLS + c] = sr * PADDED + sc;
    }
  }
  shiftMapCache.set(key, map);
  return map;
}

const rotMapCache = new Map();
function getRotationMap(bucket, step) {
  if (rotMapCache.has(bucket)) return rotMapCache.get(bucket);
  const angle = bucket * step;
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);
  const idx = [new Int32Array(PIXELS), new Int32Array(PIXELS), new Int32Array(PIXELS), new Int32Array(PIXELS)];
  const w = [new Float32Array(PIXELS), new Float32Array(PIXELS), new Float32Array(PIXELS), new Float32Array(PIXELS)];
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const p = r * COLS + c;
      const xr = c - 13.5;
      const yr = r - 13.5;
      const sx = Math.max(0, Math.min(COLS - 1.0001, xr * ca + yr * sa + 13.5));
      const sy = Math.max(0, Math.min(ROWS - 1.0001, -xr * sa + yr * ca + 13.5));
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const x1 = Math.min(COLS - 1, x0 + 1);
      const y1 = Math.min(ROWS - 1, y0 + 1);
      const fx = sx - x0;
      const fy = sy - y0;
      idx[0][p] = y0 * COLS + x0;
      idx[1][p] = y0 * COLS + x1;
      idx[2][p] = y1 * COLS + x0;
      idx[3][p] = y1 * COLS + x1;
      w[0][p] = (1 - fx) * (1 - fy);
      w[1][p] = fx * (1 - fy);
      w[2][p] = (1 - fx) * fy;
      w[3][p] = fx * fy;
    }
  }
  const result = { angle, idx, w };
  rotMapCache.set(bucket, result);
  return result;
}

/** Centroid-align [N,784] via TFJS padded gather grouped by integer shift. */
function alignByCentroid(t2d, dxArr, dyArr, maxShift = 6) {
  const n = t2d.shape[0];
  const out = new Float32Array(n * PIXELS);
  const clampedDx = dxArr.map((d) => Math.max(-maxShift, Math.min(maxShift, Math.round(d))));
  const clampedDy = dyArr.map((d) => Math.max(-maxShift, Math.min(maxShift, Math.round(d))));
  const groups = groupBy(clampedDx, (_, i) => `${clampedDx[i]},${clampedDy[i]}`);
  const padded = tf.tidy(() => {
    const img = t2d.reshape([n, ROWS, COLS]);
    const p = tf.pad(img, [
      [0, 0],
      [PAD, PAD],
      [PAD, PAD],
    ]);
    return p.reshape([n, PADDED * PADDED]);
  });
  try {
    for (const [key, positions] of groups) {
      const [dx, dy] = key.split(',').map(Number);
      const map = getShiftMap(dx, dy);
      const mapTensor = tf.tensor1d(map, 'int32');
      const rows = tf.gather(padded, positions);
      const shifted = tf.gather(rows, mapTensor, 1);
      const data = shifted.dataSync();
      for (let j = 0; j < positions.length; j++) {
        out.set(data.subarray(j * PIXELS, (j + 1) * PIXELS), positions[j] * PIXELS);
      }
      mapTensor.dispose();
      rows.dispose();
      shifted.dispose();
    }
  } finally {
    padded.dispose();
  }
  return tf.tensor2d(out, [n, PIXELS]);
}

/** Deskew [N,784] via TFJS bucketed bilinear gather. */
function deskew(t2d, thetaArr, sign = -1, step = 0.025, maxAngle = 0.36) {
  const n = t2d.shape[0];
  const out = new Float32Array(n * PIXELS);
  const buckets = thetaArr.map((t) => {
    const a = Math.max(-maxAngle, Math.min(maxAngle, sign * t));
    return Math.round(a / step);
  });
  const groups = groupBy(buckets, (_, i) => buckets[i]);
  for (const [bucketStr, positions] of groups) {
    const bucket = Number(bucketStr);
    const map = getRotationMap(bucket, step);
    const rows = tf.gather(t2d, positions);
    const gathered = tf.tidy(() => {
      const parts = [];
      for (let k = 0; k < 4; k++) {
        const idxTensor = tf.tensor1d(map.idx[k], 'int32');
        const wTensor = tf.tensor1d(map.w[k], 'float32');
        parts.push(tf.mul(tf.gather(rows, idxTensor, 1), wTensor));
        idxTensor.dispose();
        wTensor.dispose();
      }
      return tf.addN(parts);
    });
    const data = gathered.dataSync();
    for (let j = 0; j < positions.length; j++) {
      out.set(data.subarray(j * PIXELS, (j + 1) * PIXELS), positions[j] * PIXELS);
    }
    rows.dispose();
    gathered.dispose();
  }
  return tf.tensor2d(out, [n, PIXELS]);
}

/** 14x14 average-pooled grid + normalized row/column projections (TFJS). */
function computeGridAndProj(t2d) {
  return tf.tidy(() => {
    const n = t2d.shape[0];
    const img = t2d.reshape([n, ROWS, COLS]);
    const pooled = tf.mean(img.reshape([n, 14, 2, 14, 2]), [2, 4]).reshape([n, 196]);
    const rowSum = tf.sum(img, 2); // [N,28]
    const colSum = tf.sum(img, 1); // [N,28]
    const rowNorm = tf.div(rowSum, tf.maximum(tf.max(rowSum, 1, true), tf.scalar(1e-5)));
    const colNorm = tf.div(colSum, tf.maximum(tf.max(colSum, 1, true), tf.scalar(1e-5)));
    const proj = tf.concat([rowNorm, colNorm], 1); // [N,56]
    return { grid: pooled, proj };
  });
}

/** Zhang-Suen morphological thinning: deterministic skeleton for stroke detectors. */
function thinBinary(binary) {
  const img = Uint8Array.from(binary);
  for (let iter = 0; iter < 20; iter++) {
    let changed = false;
    for (let step = 0; step < 2; step++) {
      const remove = [];
      for (let r = 1; r < ROWS - 1; r++) {
        for (let c = 1; c < COLS - 1; c++) {
          const p = r * COLS + c;
          if (!img[p]) continue;
          const p2 = img[p - COLS], p3 = img[p - COLS + 1], p4 = img[p + 1],
            p5 = img[p + COLS + 1], p6 = img[p + COLS], p7 = img[p + COLS - 1],
            p8 = img[p - 1], p9 = img[p - COLS - 1];
          const b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          if (b < 2 || b > 6) continue;
          let a = 0;
          if (!p2 && p3) a++;
          if (!p3 && p4) a++;
          if (!p4 && p5) a++;
          if (!p5 && p6) a++;
          if (!p6 && p7) a++;
          if (!p7 && p8) a++;
          if (!p8 && p9) a++;
          if (!p9 && p2) a++;
          if (a !== 1) continue;
          if (step === 0) {
            if (p2 * p4 * p6 !== 0 || p4 * p6 * p8 !== 0) continue;
          } else if (p2 * p4 * p8 !== 0 || p2 * p6 * p8 !== 0) continue;
          remove.push(p);
        }
      }
      if (remove.length) {
        changed = true;
        for (const p of remove) img[p] = 0;
      }
    }
    if (!changed) break;
  }
  return img;
}

/** Discrete topological detectors on a single 28x28 binary image. */
function topoOne(binary) {
  const visited = new Uint8Array(PIXELS); // foreground connected-component visitation
  const stack = new Int32Array(PIXELS);
  let components = 0;
  let endpoints = 0;
  let branchpoints = 0;
  let perimeter = 0;

  const skeleton = thinBinary(binary);
  for (let p = 0; p < PIXELS; p++) {
    if (!skeleton[p]) continue;
    let deg = 0;
    const r = (p / COLS) | 0;
    const c = p % COLS;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < ROWS && nc >= 0 && nc < COLS && skeleton[nr * COLS + nc]) deg++;
      }
    }
    if (deg <= 1) endpoints++;
    if (deg >= 3) branchpoints++;
  }
  for (let p = 0; p < PIXELS; p++) {
    if (!binary[p]) continue;
    const r = (p / COLS) | 0;
    const c = p % COLS;
    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        if (Math.abs(dr) + Math.abs(dc) !== 1) continue;
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || !binary[nr * COLS + nc]) perimeter++;
      }
    }
  }

  // Foreground connected components (4-connectivity).
  for (let p = 0; p < PIXELS; p++) {
    if (binary[p] && !visited[p]) {
      components++;
      visited[p] = 1;
      let sp = 0;
      stack[sp++] = p;
      while (sp > 0) {
        const q = stack[--sp];
        const r = (q / COLS) | 0;
        const c = q % COLS;
        if (r > 0 && binary[q - COLS] && !visited[q - COLS]) {
          visited[q - COLS] = 1;
          stack[sp++] = q - COLS;
        }
        if (r < ROWS - 1 && binary[q + COLS] && !visited[q + COLS]) {
          visited[q + COLS] = 1;
          stack[sp++] = q + COLS;
        }
        if (c > 0 && binary[q - 1] && !visited[q - 1]) {
          visited[q - 1] = 1;
          stack[sp++] = q - 1;
        }
        if (c < COLS - 1 && binary[q + 1] && !visited[q + 1]) {
          visited[q + 1] = 1;
          stack[sp++] = q + 1;
        }
      }
    }
  }

  // Enclosed background components = holes (flood fill from image border).
  const bg = new Int32Array(PIXELS);
  let sp = 0;
  const pushBg = (p) => {
    if (!binary[p] && bg[p] === 0) {
      bg[p] = 1;
      stack[sp++] = p;
    }
  };
  for (let c = 0; c < COLS; c++) {
    pushBg(c);
    pushBg((ROWS - 1) * COLS + c);
  }
  for (let r = 0; r < ROWS; r++) {
    pushBg(r * COLS);
    pushBg(r * COLS + COLS - 1);
  }
  while (sp > 0) {
    const q = stack[--sp];
    const r = (q / COLS) | 0;
    const c = q % COLS;
    if (r > 0) pushBg(q - COLS);
    if (r < ROWS - 1) pushBg(q + COLS);
    if (c > 0) pushBg(q - 1);
    if (c < COLS - 1) pushBg(q + 1);
  }
  let holes = 0;
  for (let p = 0; p < PIXELS; p++) {
    if (binary[p] || bg[p]) continue;
    holes++;
    bg[p] = 2;
    sp = 0;
    stack[sp++] = p;
    while (sp > 0) {
      const q = stack[--sp];
      const r = (q / COLS) | 0;
      const c = q % COLS;
      const check = (nb) => {
        if (!binary[nb] && bg[nb] === 0) {
          bg[nb] = 2;
          stack[sp++] = nb;
        }
      };
      if (r > 0) check(q - COLS);
      if (r < ROWS - 1) check(q + COLS);
      if (c > 0) check(q - 1);
      if (c < COLS - 1) check(q + 1);
    }
  }

  let ink = 0;
  let minR = ROWS, maxR = -1, minC = COLS, maxC = -1;
  let left = 0, right = 0, top = 0, bottom = 0, center = 0, topRight = 0, bottomLeft = 0;
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      if (!binary[r * COLS + c]) continue;
      ink++;
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
      if (c < minC) minC = c;
      if (c > maxC) maxC = c;
      if (c < 14) left++; else right++;
      if (r < 14) top++; else bottom++;
      if (r >= 9 && r < 19 && c >= 9 && c < 19) center++;
      if (r < 14 && c >= 14) topRight++;
      if (r >= 14 && c < 14) bottomLeft++;
    }
  }
  if (ink === 0) return new Float32Array(TOPO_DIM);

  let hCrossings = 0;
  let vCrossings = 0;
  for (let r = 9; r < 19; r++) {
    for (let c = 1; c < COLS; c++) {
      if (binary[r * COLS + c] !== binary[r * COLS + c - 1]) hCrossings++;
    }
  }
  for (let c = 9; c < 19; c++) {
    for (let r = 1; r < ROWS; r++) {
      if (binary[r * COLS + c] !== binary[(r - 1) * COLS + c]) vCrossings++;
    }
  }

  const bw = Math.max(1, maxC - minC + 1);
  const bh = Math.max(1, maxR - minR + 1);
  const invInk = 1 / ink;
  return Float32Array.from([
    ink / PIXELS,
    holes,
    components,
    components - holes,
    Math.min(endpoints, 20),
    Math.min(branchpoints, 20),
    bw / bh,
    ink / (bw * bh),
    (left - right) * invInk,
    (top - bottom) * invInk,
    center * invInk,
    hCrossings / 10,
    vCrossings / 10,
    ink / Math.max(1, perimeter),
    topRight * invInk,
    bottomLeft * invInk,
  ]);
}

/**
 * Build the full state representation for a batch of samples.
 *
 * options:
 *   align: boolean (center-of-mass alignment)
 *   deskew: boolean (second-moment deskew)
 *   deskewSign: +1 or -1
 *   topoThreshold: binarization threshold
 */
function buildState(dataset, indices, options = {}, pool = 'train') {
  const opts = {
    align: true,
    deskew: true,
    deskewSign: -1,
    topoThreshold: 0.28,
    ...options,
  };
  const n = indices.length;
  const raw0 = rawBatch(dataset, indices, pool);
  const moments = computeMoments(raw0);
  // Topo features use contiguous 28x28 rows with integer shift (no padding).
  const topoData = topoFromAligned(raw0.dataSync(), moments.dx, moments.dy, opts.topoThreshold);
  let aligned = raw0;
  if (opts.align) {
    aligned = alignByCentroid(raw0, moments.dx, moments.dy);
    raw0.dispose();
  }
  if (opts.deskew) {
    // Recompute moments after alignment for a stable skew estimate.
    const m2 = computeMoments(aligned);
    const rotated = deskew(aligned, m2.theta, opts.deskewSign);
    aligned.dispose();
    aligned = rotated;
  }
  const { grid, proj } = computeGridAndProj(aligned);
  return {
    n,
    raw: aligned,
    grid,
    proj,
    topo: tf.tensor2d(topoData, [n, TOPO_DIM]),
    topoData,
    moments,
    dispose() {
      aligned.dispose();
      grid.dispose();
      proj.dispose();
      this.topo.dispose();
    },
  };
}

function topoFromAligned(data, dxArr, dyArr, threshold) {
  const n = dxArr.length;
  const out = new Float32Array(n * TOPO_DIM);
  for (let i = 0; i < n; i++) {
    const src = data.subarray(i * PIXELS, (i + 1) * PIXELS);
    const binary = new Uint8Array(PIXELS);
    const dx = Math.max(-6, Math.min(6, Math.round(dxArr[i])));
    const dy = Math.max(-6, Math.min(6, Math.round(dyArr[i])));
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const sr = Math.max(0, Math.min(ROWS - 1, r + dy));
        const sc = Math.max(0, Math.min(COLS - 1, c + dx));
        binary[r * COLS + c] = src[sr * ROWS + sc] >= threshold ? 1 : 0;
      }
    }
    out.set(topoOne(binary), i * TOPO_DIM);
  }
  return out;
}

module.exports = {
  tf,
  ROWS,
  COLS,
  PIXELS,
  TOPO_DIM,
  TOPO_NAMES,
  rawBatch,
  computeMoments,
  alignByCentroid,
  deskew,
  computeGridAndProj,
  topoFromAligned,
  buildState,
};
