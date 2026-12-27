// 基础算子（UMD：浏览器挂 window.PatchCore，Node 挂 globalThis.PatchCore）
// 只放 PatchCore 各模块共用的张量运算，语义严格对齐 PyTorch / FAISS：
//   - conv: PyTorch 的对称补边（TF.js 'same' 在 stride=2 时补边方向不同，故显式 pad + 'valid'）
//   - adaptive_avg_pool1d: F.adaptive_avg_pool1d 的分箱规则
//   - bilinear: F.interpolate(mode='bilinear', align_corners=False)
//   - gaussian: scipy.ndimage.gaussian_filter(sigma, truncate=4.0, mode='reflect')
//   - 最近邻: faiss.IndexFlatL2 返回的“平方” L2 距离
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('ops.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const PC = global.PatchCore || (global.PatchCore = {});
const ops = PC.ops || (PC.ops = {});

// ---------------------------------------------------------------- 卷积
function conv2d(x, w, b, stride = 1, pad = 0) {
  let y = x;
  if (pad > 0) y = TF.pad(y, [[0, 0], [pad, pad], [pad, pad], [0, 0]]);
  y = TF.conv2d(y, w, [stride, stride], 'valid');
  if (b) y = TF.add(y, b);
  return y;
}

function conv1x1(x, w, b, stride = 1) {
  return conv2d(x, w, b, stride, 0);
}

function relu(x) {
  return TF.relu(x);
}

// PyTorch 的 MaxPool2d(3, stride=2, padding=1) 是四边都补 -inf；
// TF.js 的 'same' 在偶数尺寸上只补右下角，会整体错位，故显式补边后走 'valid'。
function maxPool3x3s2(x, pad = 1) {
  const padded = TF.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]], -Infinity);
  return TF.maxPool(padded, 3, 2, 'valid');
}

// -------------------------------------------------- adaptive_avg_pool1d
// PyTorch: start = floor(j*L/out), end = ceil((j+1)*L/out)，区间可以重叠（out > L 时）。
// 用 cumsum 做区间和，避免 [L,out] 稠密矩阵（4608x1024 太占内存）。
const _binCache = new Map();
function adaptiveBins(L, out) {
  const key = L + ':' + out;
  let bins = _binCache.get(key);
  if (bins) return bins;
  const starts = new Int32Array(out);
  const ends = new Int32Array(out);
  const counts = new Float32Array(out);
  for (let j = 0; j < out; j++) {
    const s = Math.floor((j * L) / out);
    const e = Math.ceil(((j + 1) * L) / out);
    starts[j] = s;
    ends[j] = Math.min(Math.max(e, s + 1), L);
    counts[j] = ends[j] - s;
  }
  const gatherIdx = new Int32Array(out * 2);
  gatherIdx.set(ends, 0);
  gatherIdx.set(starts, out);
  bins = { starts, ends, counts, gatherIdx };
  _binCache.set(key, bins);
  return bins;
}

function adaptiveAvgPool1d(x, out) {
  return TF.tidy(() => {
    const [N, L] = x.shape;
    const { counts, gatherIdx } = adaptiveBins(L, out);
    const c = TF.cumsum(x, 1); // [N, L]
    const c0 = TF.concat([TF.zeros([N, 1]), c], 1); // [N, L+1]，c0[:, i] = sum(x[:, :i])
    const t = TF.tensor1d(gatherIdx, 'int32');
    const g = TF.gather(c0, t, 1); // [N, 2*out]，前半是 end，后半是 start
    const e = g.slice([0, 0], [N, out]);
    const s = g.slice([0, out], [N, out]);
    const cnt = TF.tensor2d(counts, [1, out]);
    return TF.div(TF.sub(e, s), cnt);
  });
}

// ------------------------------------------------------------- 双线性缩放
const _bilinearCache = new Map();
function bilinearMatrix(inSize, outSize) {
  const key = inSize + '>' + outSize;
  const hit = _bilinearCache.get(key);
  if (hit) return hit;
  const data = new Float32Array(outSize * inSize);
  const scale = inSize / outSize;
  for (let d = 0; d < outSize; d++) {
    let src = (d + 0.5) * scale - 0.5;
    if (src < 0) src = 0;
    if (src > inSize - 1) src = inSize - 1;
    const i0 = Math.floor(src);
    const i1 = Math.min(i0 + 1, inSize - 1);
    const frac = src - i0;
    data[d * inSize + i0] += 1 - frac;
    if (i1 !== i0) data[d * inSize + i1] += frac;
  }
  const m = { data, inSize, outSize };
  _bilinearCache.set(key, m);
  return m;
}

// x: [B,H,W,C]
function bilinearResize(x, outH, outW) {
  return TF.tidy(() => {
    const [B, H, W, C] = x.shape;
    let y = x;
    if (W !== outW) {
      const { data, inSize, outSize } = bilinearMatrix(W, outW);
      // data 布局为 [outW, W]（每行是一个输出位置的权重），因此右乘其转置
      const aw = TF.tensor2d(data, [outSize, inSize]);
      y = y.transpose([0, 1, 3, 2]).reshape([B * H * C, W]);
      y = TF.matMul(y, aw, false, true);
      y = y.reshape([B, H, C, outW]).transpose([0, 1, 3, 2]);
    }
    if (H !== outH) {
      const { data, inSize, outSize } = bilinearMatrix(H, outH);
      const ah = TF.tensor2d(data, [outSize, inSize]);
      y = y.transpose([0, 2, 3, 1]).reshape([B * outW * C, H]);
      y = TF.matMul(y, ah, false, true);
      y = y.reshape([B, outW, C, outH]).transpose([0, 3, 1, 2]);
    }
    return y;
  });
}

// ------------------------------------------------------------- 高斯平滑
function gaussianKernel(sigma, truncate = 4.0) {
  const radius = Math.floor(truncate * sigma + 0.5);
  const k = new Float32Array(2 * radius + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-0.5 * (i * i) / (sigma * sigma));
    k[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < k.length; i++) k[i] /= sum;
  return { kernel: k, radius };
}

// x: [B,H,W]，与 scipy.ndimage.gaussian_filter 一致（mode='reflect'）
// Node 侧纯 JS 可分离卷积：与下方 TF 版同 kernel、同 reflect 边界，但避免
// 1024x1024 大图上 2*(2*radius+1) 次 slice/mul/add 的调度开销（约 30x 加速）。
function gaussianFilter2dCpu(x, sigma, truncate) {
  const { kernel, radius } = gaussianKernel(sigma, truncate);
  const [B, H, W] = x.shape;
  const src = x.dataSync();
  const out = new Float32Array(B * H * W);
  const row = new Float32Array(W + 2 * radius);
  const tmp = new Float32Array(H * W);
  for (let b = 0; b < B; b++) {
    const off = b * H * W;
    for (let y = 0; y < H; y++) {
      const base = off + y * W;
      for (let x0 = 0; x0 < W; x0++) row[x0 + radius] = src[base + x0];
      for (let j = 0; j < radius; j++) {
        row[radius - 1 - j] = src[base + Math.min(j + 1, W - 1)];
        row[W + radius + j] = src[base + Math.max(W - 2 - j, 0)];
      }
      for (let x0 = 0; x0 < W; x0++) {
        let s = 0;
        for (let k = 0; k < kernel.length; k++) s += row[x0 + k] * kernel[k];
        tmp[y * W + x0] = s;
      }
    }
    const col = new Float32Array(H + 2 * radius);
    for (let x0 = 0; x0 < W; x0++) {
      for (let y = 0; y < H; y++) col[y + radius] = tmp[y * W + x0];
      for (let j = 0; j < radius; j++) {
        col[radius - 1 - j] = tmp[Math.min(j + 1, H - 1) * W + x0];
        col[H + radius + j] = tmp[Math.max(H - 2 - j, 0) * W + x0];
      }
      for (let y = 0; y < H; y++) {
        let s = 0;
        for (let k = 0; k < kernel.length; k++) s += col[y + k] * kernel[k];
        out[off + y * W + x0] = s;
      }
    }
  }
  return TF.tensor3d(out, [B, H, W], 'float32');
}

function gaussianFilter2d(x, sigma, truncate = 4.0) {
  const isNode = typeof window === 'undefined' && typeof require !== 'undefined';
  if (isNode && x.shape.length === 3 && sigma > 0) return gaussianFilter2dCpu(x, sigma, truncate);
  return TF.tidy(() => {
    if (!(sigma > 0)) return x.clone();
    const { kernel, radius } = gaussianKernel(sigma, truncate);
    const [B, H, W] = x.shape;

    // 先横向
    let p = x.expandDims(3); // [B,H,W,1]
    p = TF.mirrorPad(p, [[0, 0], [0, 0], [radius, radius], [0, 0]], 'reflect');
    let acc = null;
    for (let i = 0; i < kernel.length; i++) {
      const seg = p.slice([0, 0, i, 0], [B, H, W, 1]);
      const term = TF.mul(seg, kernel[i]);
      acc = acc ? TF.add(acc, term) : term;
    }
    let y = acc.reshape([B, H, W]);

    // 再纵向
    let p2 = y.expandDims(3);
    p2 = TF.mirrorPad(p2, [[0, 0], [radius, radius], [0, 0], [0, 0]], 'reflect');
    let acc2 = null;
    for (let i = 0; i < kernel.length; i++) {
      const seg = p2.slice([0, i, 0, 0], [B, H, W, 1]);
      const term = TF.mul(seg, kernel[i]);
      acc2 = acc2 ? TF.add(acc2, term) : term;
    }
    return acc2.reshape([B, H, W]);
  });
}

// ------------------------------------------------------ 最近邻（平方 L2）
// 返回与 faiss.IndexFlatL2.search 相同语义：距离为平方欧氏距离，升序。
function nearestNeighbours(query, bank, k = 1, opts = {}) {
  const [N, D] = query.shape;
  const [M, MD] = bank.shape;
  if (D !== MD) throw new Error(`特征维度不一致: query ${D} vs bank ${MD}`);
  const maxBlock = opts.maxBlock || 4e6; // 单块元素上限，控制内存
  const rows = Math.max(1, Math.floor(maxBlock / Math.max(M, 1)));
  const distances = new Float32Array(N * k);
  const indices = new Int32Array(N * k);

  const bankT = bank.transpose();
  const bankSq = TF.sum(TF.square(bank), 1); // [M]
  for (let s = 0; s < N; s += rows) {
    const n = Math.min(rows, N - s);
    const out = TF.tidy(() => {
      const q = query.slice([s, 0], [n, D]);
      const qSq = TF.sum(TF.square(q), 1).reshape([n, 1]);
      const sim = TF.matMul(q, bankT); // [n,M]
      const d2 = TF.clipByValue(
        TF.add(TF.sub(qSq, TF.mul(sim, 2)), bankSq), 0, Infinity);
      const top = TF.topk(TF.neg(d2), k);
      return { d: TF.neg(top.values), i: top.indices };
    });
    distances.set(out.d.dataSync(), s * k);
    indices.set(out.i.dataSync(), s * k);
    out.d.dispose();
    out.i.dispose();
  }
  bankT.dispose();
  bankSq.dispose();
  return { distances, indices, numQuery: N, k };
}

// 平方 L2 距离矩阵（分块），供 coreset 使用；query/bank 都是 [N,D]
function squaredDistances(query, bank, opts = {}) {
  const [N, D] = query.shape;
  const [M] = bank.shape;
  const block = opts.block || 4096;
  const rows = Math.max(1, Math.floor(block / Math.max(M, 1)));
  const out = new Float32Array(N * M);
  const bankT = bank.transpose();
  const bankSq = TF.sum(TF.square(bank), 1);
  for (let s = 0; s < N; s += rows) {
    const n = Math.min(rows, N - s);
    const d2 = TF.tidy(() => {
      const q = query.slice([s, 0], [n, D]);
      const qSq = TF.sum(TF.square(q), 1).reshape([n, 1]);
      const sim = TF.matMul(q, bankT);
      return TF.clipByValue(TF.add(TF.sub(qSq, TF.mul(sim, 2)), bankSq), 0, Infinity);
    });
    out.set(d2.dataSync(), s * M);
    d2.dispose();
  }
  bankT.dispose();
  bankSq.dispose();
  return out;
}

ops.conv2d = conv2d;
ops.conv1x1 = conv1x1;
ops.relu = relu;
ops.maxPool3x3s2 = maxPool3x3s2;
ops.adaptiveAvgPool1d = adaptiveAvgPool1d;
ops.adaptiveBins = adaptiveBins;
ops.bilinearResize = bilinearResize;
ops.bilinearMatrix = bilinearMatrix;
ops.gaussianKernel = gaussianKernel;
ops.gaussianFilter2d = gaussianFilter2d;
ops.nearestNeighbours = nearestNeighbours;
ops.squaredDistances = squaredDistances;
})(typeof window !== 'undefined' ? window : globalThis);
