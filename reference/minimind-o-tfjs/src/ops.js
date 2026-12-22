// 基础算子：全部用 @tensorflow/tfjs 原语从 0 拼装，与 PyTorch 参考实现逐项对齐。
// 约定：所有 nn.Linear 权重在 TF.js 侧已转置为 [in, out]（由 scripts/convert_weights.py 完成），
//       因此这里统一用 matMul(x, w) 而不是 matMul(x, w, false, true)。
//
// 注意：这里的基础算子**不加 tf.tidy**，由调用方（model.forward / computeLoss）统一包裹，
// 否则每次都把中间张量 keep 出来会造成持续的张量泄漏。

const tf = require('@tensorflow/tfjs');

/**
 * RMSNorm：x * rsqrt(mean(x^2, -1) + eps) * weight
 * 对应 model_minimind.py::RMSNorm
 */
function rmsNorm(x, weight, eps = 1e-6) {
  const ms = x.square().mean(-1, true);
  return x.div(ms.add(eps).sqrt()).mul(weight);
}

/** LayerNorm（elementwise_affine=True），对应 nn.LayerNorm */
function layerNorm(x, weight, bias, eps = 1e-5) {
  const mean = x.mean(-1, true);
  const centered = x.sub(mean);
  const variance = centered.square().mean(-1, true);
  return centered.div(variance.add(eps).sqrt()).mul(weight).add(bias);
}

/** y = x @ w，w 形状 [in, out]；支持任意前导维度 */
function linear(x, w) {
  const inDim = x.shape[x.rank - 1];
  const outDim = w.shape[1];
  const flat = x.rank === 2 ? x : x.reshape([-1, inDim]);
  const y = tf.matMul(flat, w);
  if (x.rank === 2) return y;
  return y.reshape(x.shape.slice(0, x.rank - 1).concat([outDim]));
}

function linearBias(x, w, b) {
  return linear(x, w).add(b);
}

/** SiLU / Swish */
function silu(x) {
  return x.mul(tf.sigmoid(x));
}

/** erf 的 Abramowitz-Stegun 7.1.26 近似（max|err| ≈ 1.5e-7），用于精确版 GELU */
function erf(x) {
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;
  const sign = tf.sign(x);
  const ax = tf.abs(x);
  const t = tf.scalar(1.0).div(tf.scalar(p).mul(ax).add(1.0));
  const t2 = t.square();
  const t3 = t2.mul(t);
  const t4 = t3.mul(t);
  const t5 = t4.mul(t);
  const poly = t.mul(a1).add(t2.mul(a2)).add(t3.mul(a3)).add(t4.mul(a4)).add(t5.mul(a5));
  const y = tf.scalar(1.0).sub(poly.mul(tf.exp(ax.square().neg())));
  return sign.mul(y);
}

/** nn.GELU() 精确版：0.5 * x * (1 + erf(x / sqrt(2))) */
function gelu(x) {
  return x.mul(erf(x.div(Math.sqrt(2))).add(1.0)).mul(0.5);
}

function act(x, name) {
  if (name === 'silu' || name === 'swish') return silu(x);
  if (name === 'gelu') return gelu(x);
  if (name === 'relu') return tf.relu(x);
  throw new Error(`未支持的激活函数: ${name}`);
}

/**
 * 预计算 RoPE 的 cos/sin 表，对应 precompute_freqs_cis。
 * 返回 Float32Array（[end, dim]），前一半与后一半相同（cat([cos, cos])）。
 * ropeScaling: 原工程的 YaRN 配置对象或 null。
 */
function ropeTable(dim, end, base = 1e6, ropeScaling = null) {
  const half = dim / 2;
  const freqs = new Float64Array(half);
  for (let i = 0; i < half; i++) freqs[i] = 1.0 / Math.pow(base, (2 * i) / dim);
  let attnFactor = 1.0;
  if (ropeScaling) {
    const origMax = ropeScaling.original_max_position_embeddings || 2048;
    const factor = ropeScaling.factor || 16;
    const betaFast = ropeScaling.beta_fast || 32;
    const betaSlow = ropeScaling.beta_slow || 1;
    attnFactor = ropeScaling.attention_factor || 1.0;
    if (end / origMax > 1.0) {
      const invDim = (b) => (dim * Math.log(origMax / (b * 2 * Math.PI))) / (2 * Math.log(base));
      const low = Math.max(Math.floor(invDim(betaFast)), 0);
      const high = Math.min(Math.ceil(invDim(betaSlow)), half - 1);
      for (let i = 0; i < half; i++) {
        const ramp = Math.min(Math.max((i - low) / Math.max(high - low, 0.001), 0), 1);
        freqs[i] *= 1 - ramp + ramp / factor;
      }
    }
  }
  const cos = new Float32Array(end * dim);
  const sin = new Float32Array(end * dim);
  for (let t = 0; t < end; t++) {
    for (let i = 0; i < half; i++) {
      const angle = t * freqs[i];
      const c = Math.cos(angle) * attnFactor;
      const s = Math.sin(angle) * attnFactor;
      cos[t * dim + i] = c;
      cos[t * dim + half + i] = c;
      sin[t * dim + i] = s;
      sin[t * dim + half + i] = s;
    }
  }
  return { cos, sin };
}

/**
 * RoPE 施加，对应 apply_rotary_pos_emb。
 * x: [B, H, S, D]；cosTable/sinTable: [end, D] 的 Tensor，取 [startPos, startPos+S)
 */
function applyRope(x, cosTable, sinTable, startPos) {
  const S = x.shape[2];
  const D = x.shape[3];
  const cos = cosTable.slice([startPos, 0], [S, D]).reshape([1, 1, S, D]);
  const sin = sinTable.slice([startPos, 0], [S, D]).reshape([1, 1, S, D]);
  const halves = tf.split(x, 2, 3); // [B,H,S,D/2] x2
  const rotated = tf.concat([halves[1].neg(), halves[0]], 3);
  return x.mul(cos).add(rotated.mul(sin));
}

/** repeat_kv：把 KV 头按 n_rep 复制到 Q 头数量（用 expandDims+concat 实现，保证可反向传播） */
function repeatKv(x, nRep) {
  if (nRep === 1) return x;
  const [B, KV, S, D] = x.shape;
  const expanded = tf.expandDims(x, 2); // [B,KV,1,S,D]
  const parts = [];
  for (let i = 0; i < nRep; i++) parts.push(expanded);
  return tf.concat(parts, 2).reshape([B, KV * nRep, S, D]);
}

/** 因果掩码（可带历史长度），返回 [Sq, Sk] 的 0 / -1e9 加性掩码 */
function causalMaskTensor(sq, sk, pastLen = 0) {
  const rows = tf.range(0, sq).add(pastLen).reshape([sq, 1]);
  const cols = tf.range(0, sk).reshape([1, sk]);
  const allow = tf.lessEqual(cols, rows);
  return tf.where(allow, tf.zeros([sq, sk]), tf.fill([sq, sk], -1e9));
}

/**
 * 多头注意力（含可选 KV cache）。
 * q: [B, H, S, D]，k/v: [B, KV, S, D]（未 repeat）
 * returnKv 为 true 时把合并后的 K/V keep 出来，供解码缓存使用
 * 返回 { out: [B, S, H*D], k, v }
 */
function attention(q, k, v, { nRep, mask = null, pastK = null, pastV = null, returnKv = false }) {
  const [B, H, Sq, D] = q.shape;
  let kk = k;
  let vv = v;
  if (pastK) {
    kk = tf.concat([pastK, k], 2);
    vv = tf.concat([pastV, v], 2);
  }
  const Sk = kk.shape[2];
  const kRep = repeatKv(kk, nRep);
  const vRep = repeatKv(vv, nRep);
  // 折叠 batch 与 head 维做批量矩阵乘
  const qf = q.reshape([B * H, Sq, D]);
  const kf = kRep.reshape([B * H, Sk, D]);
  const vf = vRep.reshape([B * H, Sk, D]);
  let scores = tf.matMul(qf, kf, false, true).div(Math.sqrt(D));
  if (mask) scores = scores.add(mask.reshape([1, Sq, Sk]));
  const probs = tf.softmax(scores, -1);
  const out = tf.matMul(probs, vf).reshape([B, H, Sq, D]);
  const merged = tf.transpose(out, [0, 2, 1, 3]).reshape([B, Sq, H * D]);
  return {
    out: merged,
    k: returnKv ? tf.keep(kk) : null,
    v: returnKv ? tf.keep(vv) : null
  };
}

/**
 * 交叉熵（带掩码与可选权重），完全对齐训练脚本里的 reduction='none' + mask 归一化写法。
 * logits: [N, V]，labels: Int32Array/Array 长度 N（-100 表示忽略）
 * 返回 { loss: scalar tensor, count: number }
 */
function maskedCrossEntropy(logits, labels, weights = null) {
  const N = logits.shape[0];
  const V = logits.shape[1];
  const idx = new Int32Array(N);
  const valid = new Float32Array(N);
  let count = 0;
  for (let i = 0; i < N; i++) {
    const y = labels[i];
    if (y === -100 || y < 0) {
      idx[i] = 0;
      valid[i] = 0;
    } else {
      idx[i] = y;
      valid[i] = weights ? weights[i] : 1;
      count += 1;
    }
  }
  const loss = tf.tidy(() => {
    const logProbs = tf.logSoftmax(logits);
    const oneHot = tf.oneHot(tf.tensor1d(idx, 'int32'), V);
    const picked = logProbs.mul(oneHot).sum(-1);
    const maskT = tf.tensor1d(valid, 'float32');
    return picked.mul(maskT).sum().neg().div(Math.max(count, 1));
  });
  return { loss, count };
}

/** 全局范数（用于梯度裁剪） */
function globalNorm(tensors) {
  return tf.tidy(() => {
    const parts = tensors.map((t) => t.square().sum());
    if (parts.length === 0) return tf.scalar(0);
    return tf.sqrt(tf.addN(parts));
  });
}

/** softmax 采样：按概率抽样（JS 侧，避免 torch.multinomial 的差异） */
function sampleFromProbs(probs, rng) {
  let acc = 0;
  const r = rng();
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r <= acc) return i;
  }
  return probs.length - 1;
}

/** mulberry32：可复现随机源 */
function makeRng(seed = 42) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

module.exports = {
  tf,
  rmsNorm,
  layerNorm,
  linear,
  linearBias,
  silu,
  gelu,
  erf,
  act,
  ropeTable,
  applyRope,
  repeatKv,
  causalMaskTensor,
  attention,
  maskedCrossEntropy,
  globalNorm,
  sampleFromProbs,
  makeRng
};
