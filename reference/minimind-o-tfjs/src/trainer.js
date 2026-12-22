// 训练：文本 + 8 层音频双损失、AdamW、余弦退火、梯度裁剪、断点续训。
// 损失结构与 reference/minimind-o-master/trainer/train_sft_omni.py 一致：
//   text_loss  = CE(logits, labels) 只在 assistant 区间、按有效 token 数归一化
//   audio_loss = Σ_c CE(audio_logits[c], audio_labels[c]) 按层求均值，stop token 权重 ×10
//   total      = text_loss + audio_loss + aux_loss

const fs = require('fs');
const path = require('path');
const { tf, maskedCrossEntropy, globalNorm } = require('./ops');
const { saveWeights, loadWeights } = require('./weights');

/** 余弦退火：初始 1.0×base，最终 0.1×base（对齐 trainer_utils.get_lr） */
function getLr(step, totalSteps, baseLr) {
  return baseLr * (0.1 + 0.45 * (1 + Math.cos((Math.PI * step) / Math.max(totalSteps, 1))));
}

function freezePredicate(cfg, opts = {}) {
  const mode = opts.mode || 'all';
  const freezeBackbone = opts.freezeBackbone || 'none';
  return (name) => {
    if (mode === 'audio_proj') return !name.startsWith('audio_proj.');
    if (mode === 'vision_proj') return !name.startsWith('vision_proj.');
    if (freezeBackbone === 'all') return name.startsWith('model.');
    if (freezeBackbone === 'last1') {
      if (!name.startsWith('model.')) return false;
      const m = name.match(/^model\.layers\.(\d+)\./);
      if (!m) return true;
      return Number(m[1]) !== cfg.num_hidden_layers - 1;
    }
    return false;
  };
}

/** 前向 + 双损失。返回的张量需要调用方 dispose */
function computeLoss(model, cfg, batch) {
  const { B, T, C, spkDim } = batch.shape;
  const textT = tf.tensor2d(batch.textIds, [B, T], 'int32');
  const audioT = tf.tensor3d(batch.audioIds, [B, C, T], 'int32');
  const spkT = tf.tensor2d(batch.spkEmb, [B, spkDim], 'float32');
  const out = model.forward({ textIds: textT, audioIds: audioT, spkEmb: spkT, useCache: false });
  textT.dispose();
  audioT.dispose();
  spkT.dispose();

  const V = cfg.vocab_size;
  const textFlat = out.textLogits.reshape([B * T, V]);
  const { loss: textLoss } = maskedCrossEntropy(textFlat, batch.textLabels);
  textFlat.dispose();

  let audioLoss = tf.scalar(0);
  const Va = cfg.audio_vocab_size;
  for (let c = 0; c < C; c++) {
    // 该层标签在 batch 内按样本重复（logits 为 [B*T, Va]）
    const labels = new Int32Array(B * T);
    const weights = new Float32Array(B * T);
    for (let b = 0; b < B; b++) {
      for (let i = 0; i < T; i++) {
        const v = batch.audioLabels[c * T + i];
        labels[b * T + i] = v;
        weights[b * T + i] = v === cfg.audio_stop_token ? 10 : 1;
      }
    }
    const flat = out.audioLogits[c].reshape([B * T, Va]);
    const { loss } = maskedCrossEntropy(flat, labels, weights);
    flat.dispose();
    const next = audioLoss.add(loss);
    audioLoss.dispose();
    loss.dispose();
    audioLoss = next;
  }
  const audioMean = audioLoss.div(C);
  audioLoss.dispose();

  const aux = out.auxLoss;
  const total = textLoss.add(audioMean).add(aux);
  out.textLogits.dispose();
  out.audioLogits.forEach((t) => t.dispose());
  if (out.hThinker) out.hThinker.dispose();
  if (out.hTalker) out.hTalker.dispose();
  return { total, textLoss, audioLoss: audioMean, aux };
}

/** AdamW（decoupled weight decay），逐参数维护一阶/二阶矩 */
class AdamW {
  constructor(cfg, params, opts = {}) {
    this.beta1 = (cfg.betas && cfg.betas[0]) || 0.9;
    this.beta2 = (cfg.betas && cfg.betas[1]) || 0.999;
    this.eps = cfg.adam_eps || 1e-8;
    this.weightDecay = opts.weightDecay ?? cfg.weight_decay ?? 0.01;
    this.lr = opts.lr ?? cfg.learning_rate;
    this.step = 0;
    this.m = new Map();
    this.v = new Map();
    this.frozen = freezePredicate(cfg, opts);
    this.params = params;
  }

  setLr(lr) {
    this.lr = lr;
  }

  update(grads, scale = 1) {
    this.step += 1;
    const bc1 = 1 - Math.pow(this.beta1, this.step);
    const bc2 = 1 - Math.pow(this.beta2, this.step);
    for (const [name, variable] of this.params) {
      if (this.frozen(name)) continue;
      const grad = grads[name];
      if (!grad) continue;
      tf.tidy(() => {
        const g = scale === 1 ? grad : grad.mul(scale);
        const prevM = this.m.get(name) || tf.zerosLike(g);
        const prevV = this.v.get(name) || tf.zerosLike(g);
        const m = prevM.mul(this.beta1).add(g.mul(1 - this.beta1));
        const v = prevV.mul(this.beta2).add(g.square().mul(1 - this.beta2));
        prevM.dispose();
        prevV.dispose();
        this.m.set(name, tf.keep(m));
        this.v.set(name, tf.keep(v));
        const mHat = m.div(bc1);
        const vHat = v.div(bc2);
        const update = mHat.div(vHat.sqrt().add(this.eps)).add(variable.mul(this.weightDecay));
        variable.assign(variable.sub(update.mul(this.lr)));
      });
    }
  }

  async state() {
    return { step: this.step, m: this.m, v: this.v };
  }

  async save(dir, prefix = 'optimizer', cfg = null) {
    const dir2 = path.join(dir);
    fs.mkdirSync(dir2, { recursive: true });
    const map = new Map();
    for (const [name, t] of this.m) map.set(`m.${name}`, t);
    for (const [name, t] of this.v) map.set(`v.${name}`, t);
    if (map.size === 0) return null;
    return saveWeights(dir2, prefix, cfg || {}, map, { step: this.step });
  }

  async load(dir, prefix = 'optimizer') {
    const manifestPath = path.join(dir, `${prefix}.manifest.json`);
    if (!fs.existsSync(manifestPath)) return false;
    const { tensors, manifest } = loadWeights(dir, prefix);
    this.m.clear();
    this.v.clear();
    for (const [name, t] of tensors) {
      if (name.startsWith('m.')) this.m.set(name.slice(2), t);
      else if (name.startsWith('v.')) this.v.set(name.slice(2), t);
    }
    this.step = manifest.step || 0;
    return true;
  }

  dispose() {
    for (const t of this.m.values()) t.dispose();
    for (const t of this.v.values()) t.dispose();
    this.m.clear();
    this.v.clear();
  }
}

/**
 * 单步训练。
 * @returns {object} { loss, text, audio, aux, gradNorm }
 */
function trainStep(model, cfg, batch, optimizer, gradClip = 1.0) {
  model.training = true;
  let stats = {};
  let parts = null;
  const result = tf.variableGrads(() => {
    parts = computeLoss(model, cfg, batch);
    stats = {
      loss: parts.total.dataSync()[0],
      text: parts.textLoss.dataSync()[0],
      audio: parts.audioLoss.dataSync()[0],
      aux: parts.aux.dataSync()[0]
    };
    return parts.total;
  });
  parts.textLoss.dispose();
  parts.audioLoss.dispose();
  parts.aux.dispose();
  result.value.dispose();

  const gradList = Object.values(result.grads).filter((g) => g && g.size > 0);
  let scale = 1;
  let norm = 0;
  if (gradList.length) {
    const n = globalNorm(gradList).dataSync()[0];
    norm = Number.isFinite(n) ? n : 0;
    if (gradClip > 0 && norm > gradClip) scale = gradClip / (norm + 1e-6);
  }
  // variableGrads 以变量名（带 #序号 后缀）为键，这里还原成参数键
  const named = {};
  for (const [key, g] of Object.entries(result.grads)) named[key.split('#')[0]] = g;
  optimizer.update(named, scale);
  for (const g of gradList) g.dispose();
  model.training = false;
  return { ...stats, gradNorm: norm };
}

/** 构造训练批次（保持样本顺序，便于断点续训对齐） */
function makeBatches(samples, batchSize, shuffleRng = null, collateFn) {
  const order = samples.map((_, i) => i);
  if (shuffleRng) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(shuffleRng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
  }
  const batches = [];
  for (let i = 0; i < order.length; i += batchSize) {
    const idx = order.slice(i, i + batchSize);
    batches.push(collateFn(idx.map((k) => samples[k])));
  }
  return batches;
}

module.exports = { getLr, freezePredicate, computeLoss, AdamW, trainStep, makeBatches };
