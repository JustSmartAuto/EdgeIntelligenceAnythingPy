// MiniMind-O 前向：Thinker（文本）+ Talker（语音 MTP）+ 模态投影层 + KV cache
// 严格对齐 reference/minimind-o-master/model/model_omni.py 与 model_minimind.py 的计算顺序。

const {
  tf,
  rmsNorm,
  layerNorm,
  linear,
  linearBias,
  act,
  ropeTable,
  applyRope,
  attention,
  causalMaskTensor
} = require('./ops');
const { talkerDim, numCodebooks } = require('./weights');

class MiniMindOmni {
  /**
   * @param {object} cfg OmniConfig
   * @param {Map<string, tf.Variable|tf.Tensor>} params 参数表（Variable 可训练，Tensor 只推理）
   */
  constructor(cfg, params) {
    this.cfg = cfg;
    this.params = params;
    this.t = talkerDim(cfg);
    this.nCodebooks = numCodebooks(cfg);
    this.ropeTables = new Map();
    this.training = false;
    this.cacheWeights = false; // 推理时缓存 tying 权重的转置结果
    this._embedT = null;
  }

  p(name) {
    const t = this.params.get(name);
    if (!t) throw new Error(`缺少参数: ${name}`);
    return t;
  }

  /** RoPE 表（thinker / talker 各自一套） */
  rope(prefix) {
    if (this.ropeTables.has(prefix)) return this.ropeTables.get(prefix);
    const isTalker = prefix === 'talker';
    const dim = isTalker ? this.t.headDim : this.cfg.head_dim;
    const table = ropeTable(
      dim,
      this.cfg.max_position_embeddings,
      this.cfg.rope_theta,
      this.cfg.inference_rope_scaling
        ? {
            beta_fast: 32,
            beta_slow: 1,
            factor: 16,
            original_max_position_embeddings: 2048,
            attention_factor: 1.0
          }
        : null
    );
    const entry = {
      cos: tf.keep(tf.tensor2d(table.cos, [this.cfg.max_position_embeddings, dim])),
      sin: tf.keep(tf.tensor2d(table.sin, [this.cfg.max_position_embeddings, dim]))
    };
    this.ropeTables.set(prefix, entry);
    return entry;
  }

  /** MiniMindBlock：pre-norm 残差 + 注意力 + 前馈（调用方负责 tidy） */
  block(prefix, hidden, heads, kvHeads, headDim, positionEmbeddings, past, useCache) {
    const attnPrefix = `${prefix}.self_attn`;
    const [B, S] = hidden.shape;
    const x = rmsNorm(hidden, this.p(`${prefix}.input_layernorm.weight`), this.cfg.rms_norm_eps);
    const q = linear(x, this.p(`${attnPrefix}.q_proj.weight`)).reshape([B, S, heads, headDim]);
    const k = linear(x, this.p(`${attnPrefix}.k_proj.weight`)).reshape([B, S, kvHeads, headDim]);
    const v = linear(x, this.p(`${attnPrefix}.v_proj.weight`)).reshape([B, S, kvHeads, headDim]);
    const qn = rmsNorm(q, this.p(`${attnPrefix}.q_norm.weight`), this.cfg.rms_norm_eps);
    const kn = rmsNorm(k, this.p(`${attnPrefix}.k_norm.weight`), this.cfg.rms_norm_eps);
    const qR = applyRope(tf.transpose(qn, [0, 2, 1, 3]), positionEmbeddings.cos, positionEmbeddings.sin, positionEmbeddings.start);
    const kR = applyRope(tf.transpose(kn, [0, 2, 1, 3]), positionEmbeddings.cos, positionEmbeddings.sin, positionEmbeddings.start);
    const vT = tf.transpose(v, [0, 2, 1, 3]);
    const pastK = past ? past.k : null;
    const pastV = past ? past.v : null;
    const pastLen = pastK ? pastK.shape[2] : 0;
    const mask = S === 1 && pastK ? null : causalMaskTensor(S, pastLen + S, pastLen);
    const attn = attention(qR, kR, vT, { nRep: heads / kvHeads, mask, pastK, pastV, returnKv: useCache });
    const projected = linear(attn.out, this.p(`${attnPrefix}.o_proj.weight`));
    const afterAttn = hidden.add(projected);
    const mlpIn = rmsNorm(afterAttn, this.p(`${prefix}.post_attention_layernorm.weight`), this.cfg.rms_norm_eps);
    const mlpOut = this.mlp(`${prefix}.mlp`, mlpIn);
    return {
      hidden: afterAttn.add(mlpOut.out),
      present: useCache ? { k: attn.k, v: attn.v } : null,
      aux: mlpOut.aux || null
    };
  }

  /** 前馈：SwiGLU 或 MoE，返回 {out, aux} */
  mlp(prefix, x) {
    const cfg = this.cfg;
    if (!cfg.use_moe) {
      const gate = act(linear(x, this.p(`${prefix}.gate_proj.weight`)), cfg.hidden_act);
      const up = linear(x, this.p(`${prefix}.up_proj.weight`));
      return { out: linear(gate.mul(up), this.p(`${prefix}.down_proj.weight`)), aux: null };
    }
    return this.moe(prefix, x);
  }

  /**
   * MOEFeedForward：路由权重与 aux loss 对齐原实现；
   * 用「全专家稠密计算 + 权重掩码求和」替代 index_add_（数学等价，无稀疏派发）。
   */
  moe(prefix, x) {
    const cfg = this.cfg;
    const E = cfg.num_experts;
    const k = cfg.num_experts_per_tok;
    const shape = x.shape;
    const flat = x.reshape([-1, shape[shape.length - 1]]);
    const scores = tf.softmax(linear(flat, this.p(`${prefix}.gate.weight`)), -1);
    const top = tf.topk(scores, k);
    let weights = top.values;
    if (cfg.norm_topk_prob) {
      if (k > 1) {
        weights = weights.div(weights.sum(-1, true).add(1e-20));
      } else {
        // k=1：前向恒为 1.0，梯度直通（top1 - top1.detach() + 1.0）
        weights = weights.sub(tf.stopGradient(weights)).add(1.0);
      }
    }
    const indices = top.indices;
    let y = tf.zeros(flat.shape);
    for (let e = 0; e < E; e++) {
      const hit = tf.cast(tf.equal(indices, e), 'float32');
      const w = tf.sum(hit.mul(weights), -1).reshape([-1, 1]);
      const gateE = act(linear(flat, this.p(`${prefix}.experts.${e}.gate_proj.weight`)), cfg.hidden_act);
      const upE = linear(flat, this.p(`${prefix}.experts.${e}.up_proj.weight`));
      const outE = linear(gateE.mul(upE), this.p(`${prefix}.experts.${e}.down_proj.weight`));
      y = y.add(outE.mul(w));
    }
    let aux = null;
    if (this.training && cfg.router_aux_loss_coef > 0) {
      const oneHot = tf.oneHot(indices, E);
      const load = tf.mean(tf.sum(oneHot, 1), 0);
      const meanScore = tf.mean(scores, 0);
      aux = tf.sum(load.mul(meanScore)).mul(E).mul(cfg.router_aux_loss_coef);
    }
    return { out: y.reshape(shape), aux };
  }

  /** 模态投影：LayerNorm -> Linear -> GELU -> Linear */
  projector(prefix, x) {
    const h = layerNorm(x, this.p(`${prefix}.0.weight`), this.p(`${prefix}.0.bias`), 1e-5);
    const h1 = linearBias(h, this.p(`${prefix}.1.weight`), this.p(`${prefix}.1.bias`));
    return linearBias(act(h1, 'gelu'), this.p(`${prefix}.3.weight`), this.p(`${prefix}.3.bias`));
  }

  /** 把连续占位符替换为特征序列（inject_audio_features / count_vision_proj 统一实现） */
  injectRuns(hidden, idsB, feat, marker) {
    const S = idsB.length;
    if (!feat) return hidden;
    const parts = [];
    let i = 0;
    let pos = 0;
    while (i < S) {
      if (idsB[i] === marker) {
        const start = i;
        while (i < S && idsB[i] === marker) i++;
        const runLen = i - start;
        if (start > pos) parts.push(hidden.slice([pos], [start - pos]));
        const take = Math.min(feat.shape[0], runLen);
        parts.push(feat.slice([0], [take]));
        pos = start + take;
      } else {
        i++;
      }
    }
    if (pos < S) parts.push(hidden.slice([pos], [S - pos]));
    if (parts.length === 0) return hidden;
    return tf.concat(parts, 0);
  }

  /**
   * 前向（整体包在 tidy 中，返回的张量已 keep）。
   * @param {object} input
   *   textIds: int32 [B,S]
   *   audioIds: int32 [B,C,S]
   *   audioFeatList / visionFeatList: Array<tf.Tensor|null> 原始编码器输出（未投影）
   *   spkEmb: float32 [B, spk_emb_size] 或 null
   *   past: 上一轮 presents
   *   useCache: bool
   *   logitsToKeep: 0 表示保留全部位置
   *   returnHidden: bool 是否返回隐藏态（对齐验证用）
   */
  forward(input) {
    if (this.cacheWeights && !this._embedT) {
      this._embedT = tf.keep(tf.transpose(this.p('model.embed_tokens.weight')));
    }
    return tf.tidy(() => {
      const cfg = this.cfg;
      const { textIds, audioIds, spkEmb = null, past = null, useCache = false, logitsToKeep = 0 } = input;
      const audioFeatList = input.audioFeatList || null;
      const visionFeatList = input.visionFeatList || null;
      const [B, S] = textIds.shape;
      const startPos = past && past.length ? past[0].k.shape[2] : 0;

      let hidden = tf.gather(this.p('model.embed_tokens.weight'), textIds);

      if (startPos === 0 && (audioFeatList || visionFeatList)) {
        const idsArr = Array.from(textIds.dataSync());
        const rows = [];
        for (let b = 0; b < B; b++) {
          const idsB = idsArr.slice(b * S, (b + 1) * S);
          let hb = hidden.slice([b, 0, 0], [1, S, hidden.shape[2]]).reshape([S, hidden.shape[2]]);
          if (audioFeatList && audioFeatList[b]) {
            const projected = this.projector('audio_proj.mlp', audioFeatList[b]);
            hb = this.injectRuns(hb, idsB, projected, cfg.audio_ids[0]);
          }
          if (visionFeatList && visionFeatList[b]) {
            const projected = this.projector('vision_proj.mlp', visionFeatList[b]);
            hb = this.injectRuns(hb, idsB, projected, cfg.image_ids[0]);
          }
          rows.push(hb.expandDims(0));
        }
        hidden = tf.concat(rows, 0);
      }

      // ===== Thinker =====
      const posThinker = { cos: this.rope('thinker').cos, sin: this.rope('thinker').sin, start: startPos };
      let bridge = hidden;
      const presents = [];
      let auxTotal = tf.scalar(0);
      for (let i = 0; i < cfg.num_hidden_layers; i++) {
        const out = this.block(
          `model.layers.${i}`,
          hidden,
          cfg.num_attention_heads,
          cfg.num_key_value_heads,
          cfg.head_dim,
          posThinker,
          past && past[i] ? past[i] : null,
          useCache
        );
        hidden = out.hidden;
        if (out.aux) auxTotal = auxTotal.add(out.aux);
        if (i === cfg.bridge_layer) bridge = hidden;
        if (useCache) presents.push(out.present);
      }
      const hThinker = rmsNorm(hidden, this.p('model.norm.weight'), cfg.rms_norm_eps);
      const keptThinker = input.returnHidden ? tf.keep(hThinker.clone()) : null;

      // ===== 文本头（权重与 embedding 共享）=====
      let textLogits = (() => {
        const flat = hThinker.reshape([-1, hThinker.shape[2]]);
        const embedT = this._embedT ? this._embedT : tf.transpose(this.p('model.embed_tokens.weight'));
        const logits = tf.matMul(flat, embedT).reshape([B, S, cfg.vocab_size]);
        if (logitsToKeep > 0 && logitsToKeep < S) {
          return tf.slice(logits, [0, S - logitsToKeep, 0], [B, logitsToKeep, cfg.vocab_size]);
        }
        return logits;
      })();

      // ===== Talker 输入 =====
      let talkerEmb = this.talkerEmbedding(audioIds);
      if (spkEmb) {
        // 掩码广播：audio_ids[:,0,:] == <|audio_spk|> 的位置换成说话人向量
        const maskF = tf.cast(tf.equal(tf.gather(audioIds, 0, 1), cfg.audio_spk_token), 'float32').expandDims(-1);
        const spk = linear(spkEmb, this.p('talker.spk_proj.weight')).expandDims(1);
        talkerEmb = talkerEmb.mul(tf.scalar(1).sub(maskF)).add(spk.mul(maskF));
      }
      const embProj = (() => {
        const h = act(linearBias(bridge, this.p('talker.embed_proj.0.weight'), this.p('talker.embed_proj.0.bias')), 'gelu');
        const h2 = linearBias(h, this.p('talker.embed_proj.2.weight'), this.p('talker.embed_proj.2.bias'));
        return rmsNorm(h2, this.p('talker.embed_proj.3.weight'), cfg.rms_norm_eps);
      })();
      const codec = (() => {
        const h = act(linearBias(talkerEmb, this.p('talker.codec_proj.0.weight'), this.p('talker.codec_proj.0.bias')), 'gelu');
        const h2 = linearBias(h, this.p('talker.codec_proj.2.weight'), this.p('talker.codec_proj.2.bias'));
        return rmsNorm(h2, this.p('talker.codec_proj.3.weight'), cfg.rms_norm_eps);
      })();
      const textScale = this.p('talker.text_scale');
      const audioScale = this.p('talker.audio_scale');
      let talkerHidden = embProj.mul(textScale).add(codec.mul(audioScale));

      // ===== Talker 层 =====
      const posTalker = { cos: this.rope('talker').cos, sin: this.rope('talker').sin, start: startPos };
      for (let i = 0; i < cfg.num_talker_hidden_layers; i++) {
        const idx = cfg.num_hidden_layers + i;
        const out = this.block(
          `talker.layers.${i}`,
          talkerHidden,
          this.t.heads,
          this.t.kv,
          this.t.headDim,
          posTalker,
          past && past[idx] ? past[idx] : null,
          useCache
        );
        talkerHidden = out.hidden;
        if (out.aux) auxTotal = auxTotal.add(out.aux);
        if (useCache) presents.push(out.present);
      }
      const hTalker = rmsNorm(talkerHidden, this.p('talker.norm.weight'), cfg.rms_norm_eps);

      // ===== 音频头：base + 每个 codebook 的 adapter =====
      const keepRows = logitsToKeep > 0 && logitsToKeep < S ? logitsToKeep : S;
      const hSel = keepRows < S
        ? tf.slice(hTalker, [0, S - keepRows, 0], [B, keepRows, hTalker.shape[2]])
        : hTalker;
      const hSelFlat = hSel.reshape([-1, hSel.shape[2]]);
      const baseOut = linear(hSelFlat, this.p('talker.lm_head.base.weight'));
      const audioLogits = [];
      for (let c = 0; c < this.nCodebooks; c++) {
        const mid = act(linear(hSelFlat, this.p(`talker.lm_head.adapters.${c}.0.weight`)), 'gelu');
        const head = linear(mid, this.p(`talker.lm_head.adapters.${c}.2.weight`));
        audioLogits.push(baseOut.add(head).reshape([B, keepRows, cfg.audio_vocab_size]));
      }

      return {
        textLogits: tf.keep(textLogits),
        audioLogits: audioLogits.map((t) => tf.keep(t)),
        presents: useCache ? presents : [],
        auxLoss: tf.keep(auxTotal),
        hThinker: keptThinker,
        hTalker: input.returnHidden ? tf.keep(hTalker.clone()) : null
      };
    });
  }

  /** TalkerEmbedding：C 个 codebook 各自 adapter 编码后取平均 */
  talkerEmbedding(audioIds) {
    const [B, , S] = audioIds.shape;
    const parts = [];
    for (let c = 0; c < this.nCodebooks; c++) {
      const ids = tf.gather(audioIds, c, 1);
      const base = tf.gather(this.p('talker.embed_tokens.base.weight'), ids);
      const e = tf.gather(this.p(`talker.embed_tokens.adapters.${c}.0.weight`), ids);
      const adapter = linear(act(e, 'gelu'), this.p(`talker.embed_tokens.adapters.${c}.2.weight`));
      parts.push(base.add(adapter));
    }
    return tf.addN(parts).div(this.nCodebooks).reshape([B, S, this.t.hidden]);
  }

  dispose() {
    for (const { cos, sin } of this.ropeTables.values()) {
      cos.dispose();
      sin.dispose();
    }
    this.ropeTables.clear();
    if (this._embedT) {
      this._embedT.dispose();
      this._embedT = null;
    }
  }
}

module.exports = { MiniMindOmni };
