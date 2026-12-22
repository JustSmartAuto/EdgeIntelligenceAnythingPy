// 流式生成：Thinker 先出文本，Talker 用 MTP 逐层出 8 层 Mimi code。
// 逐行对齐 reference/minimind-o-master/model/model_omni.py::MiniMindOmni.stream_generate。

const { tf, makeRng } = require('./ops');

function softmaxStable(values) {
  let max = -Infinity;
  for (const v of values) if (v > max) max = v;
  const out = new Float64Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const e = Math.exp(values[i] - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/** 温度 + 重复惩罚 + nucleus 过滤，返回概率分布 */
function buildProbs(logits, { temperature = 1.0, topP = 1.0, repetitionPenalty = 1.0, seen = null } = {}) {
  const V = logits.length;
  const vals = new Float64Array(V);
  const temp = Math.max(temperature, 1e-9);
  for (let i = 0; i < V; i++) vals[i] = logits[i] / temp;
  if (repetitionPenalty !== 1.0 && seen) {
    for (const id of seen) {
      const s = vals[id];
      vals[id] = s > 0 ? s / repetitionPenalty : s * repetitionPenalty;
    }
  }
  if (topP >= 1.0) return softmaxStable(vals);
  // 排序 + 累积概率裁剪（保留到累积概率首次超过 topP 的位置）
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => vals[b] - vals[a]);
  const sorted = order.map((i) => vals[i]);
  const probs = softmaxStable(sorted);
  const keep = new Uint8Array(V);
  let cum = 0;
  for (let i = 0; i < V; i++) {
    keep[i] = cum <= topP ? 1 : 0;
    cum += probs[i];
  }
  keep[0] = 1;
  const out = new Float64Array(V);
  let sum = 0;
  for (let i = 0; i < V; i++) {
    if (keep[i]) {
      out[order[i]] = probs[i];
      sum += probs[i];
    }
  }
  if (sum <= 0) return softmaxStable(vals);
  for (let i = 0; i < V; i++) out[i] /= sum;
  return out;
}

function sample(probs, rng) {
  let acc = 0;
  const r = rng();
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r <= acc) return i;
  }
  return probs.length - 1;
}

function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

/** 音频单层采样：温度 0.2 + 近 3 帧重复惩罚 1.05 + top-50 */
function sampleAudioCode(logits, prevCodes, rng, greedy) {
  const vals = Float64Array.from(logits, (v) => v / 0.2);
  const recent = prevCodes.slice(-3);
  for (const code of recent) {
    if (code < 0 || code >= vals.length) continue;
    const s = vals[code];
    vals[code] = s > 0 ? s / 1.05 : s * 1.05;
  }
  if (greedy) return argmax(vals);
  const order = Array.from({ length: vals.length }, (_, i) => i).sort((a, b) => vals[b] - vals[a]);
  const top = order.slice(0, 50);
  const probs = softmaxStable(top.map((i) => vals[i]));
  return top[sample(probs, rng)];
}

/**
 * 流式生成器。
 * @param {MiniMindOmni} model
 * @param {object} cfg
 * @param {object} opts
 *   promptIds: number[]（已含 chat template）
 *   maxNewTokens, temperature, topP, repetitionPenalty, openThinking, greedy
 *   spkEmb: tf.Tensor [1, spk] | null
 *   refCodes: Array<Array<number>> [C][R] | null
 *   audioEmb / visionEmb: tf.Tensor | null（外部冻结编码器输出）
 *   enterTokenId（默认 201）、padTokenId（默认 0）
 *   rngSeed
 * @yields {{ids:number[]|null, audioFrame:number[]|null, textFinished:boolean, step:number}}
 */
function* streamGenerate(model, cfg, opts) {
  const C = model.nCodebooks;
  const rng = opts.rng || makeRng(opts.rngSeed ?? 2024);
  const maxNewTokens = opts.maxNewTokens ?? 512;
  const temperature = opts.temperature ?? 0.7;
  const topP = opts.topP ?? 0.85;
  const rp = opts.repetitionPenalty ?? 1.0;
  const greedy = !!opts.greedy;
  const openThinking = !!opts.openThinking;
  const enterTokenId = opts.enterTokenId ?? 201;
  const padTokenId = opts.padTokenId ?? 0;
  const eosTokenId = cfg.eos_token_id;

  const promptIds = opts.promptIds.slice();
  const startPos = promptIds.length;
  const inputIds = promptIds.slice();
  const seen = new Set(inputIds);

  const audioBuffer = [];
  for (let c = 0; c < C; c++) audioBuffer.push(new Array(startPos).fill(cfg.audio_pad_token));
  const refCodes = opts.refCodes || null;
  const refLen = refCodes && refCodes.length ? refCodes[0].length : 0;
  const spkReserve = opts.spkEmb ? 1 : 0;
  const fillEnd = startPos;
  const fillStart = Math.max(spkReserve, startPos - refLen);
  if (refCodes && fillStart < fillEnd) {
    for (let c = 0; c < C; c++) {
      const src = refCodes[c] || [];
      const take = fillEnd - fillStart;
      const offset = Math.max(0, src.length - take);
      for (let i = 0; i < take; i++) audioBuffer[c][fillStart + i] = src[offset + i];
    }
  }
  if (opts.spkEmb && fillStart > 0) {
    for (let c = 0; c < C; c++) audioBuffer[c][fillStart - 1] = cfg.audio_spk_token;
  }

  let past = null;
  let textFinished = false;
  let firstFinished = true;
  let thinkEndStep = null;
  const generated = openThinking ? [] : null;
  const audioCodes = Array.from({ length: C }, () => []);
  const audioStopPos = new Array(C).fill(null);

  let step = 0;
  while (inputIds.length < startPos + maxNewTokens) {
    // ---- 前向 ----
    let out;
    if (!past) {
      const flatAudio = new Int32Array(C * inputIds.length);
      for (let c = 0; c < C; c++) flatAudio.set(audioBuffer[c], c * inputIds.length);
      const textIds = tf.tensor2d([inputIds], [1, inputIds.length], 'int32');
      const audioIds = tf.tensor3d(flatAudio, [1, C, inputIds.length], 'int32');
      out = model.forward({
        textIds,
        audioIds,
        spkEmb: opts.spkEmb,
        audioFeatList: opts.audioEmb ? [opts.audioEmb] : null,
        visionFeatList: opts.visionEmb ? [opts.visionEmb] : null,
        useCache: true
      });
      textIds.dispose();
      audioIds.dispose();
    } else {
      const col = new Int32Array(C);
      for (let c = 0; c < C; c++) col[c] = audioBuffer[c][audioBuffer[c].length - 1];
      const textIds = tf.tensor2d([[inputIds[inputIds.length - 1]]], [1, 1], 'int32');
      const audioIds = tf.tensor3d(col, [1, C, 1], 'int32');
      out = model.forward({
        textIds,
        audioIds,
        spkEmb: opts.spkEmb,
        past,
        useCache: true
      });
      textIds.dispose();
      audioIds.dispose();
    }

    const S = out.textLogits.shape[1];
    const textRow = Array.from(
      out.textLogits.slice([0, S - 1, 0], [1, 1, cfg.vocab_size]).reshape([cfg.vocab_size]).dataSync()
    );

    // ---- 文本采样 ----
    let textToken;
    if (greedy) {
      textToken = argmax(textRow);
    } else {
      const probs = buildProbs(textRow, { temperature, topP, repetitionPenalty: rp, seen });
      textToken = sample(probs, rng);
    }

    const stepIdx = inputIds.length - startPos;
    let audioStep = stepIdx - 1;
    if (generated !== null) {
      generated.push(textToken);
      if (thinkEndStep === null) {
        const tail = generated.slice(-cfg.think_end_ids.length);
        if (tail.join(',') === cfg.think_end_ids.join(',')) thinkEndStep = stepIdx + 2;
      }
      audioStep = thinkEndStep ? stepIdx - thinkEndStep : -1;
    }

    if (textFinished) {
      textToken = firstFinished ? enterTokenId : padTokenId;
      firstFinished = false;
    }

    // ---- 音频逐层采样 ----
    for (let c = 0; c < C; c++) {
      if (audioStep < c) {
        audioCodes[c].push(cfg.audio_pad_token);
      } else {
        const rowS = out.audioLogits[c].shape[1];
        const row = Array.from(
          out.audioLogits[c].slice([0, rowS - 1, 0], [1, 1, cfg.audio_vocab_size]).reshape([cfg.audio_vocab_size]).dataSync()
        );
        const code = sampleAudioCode(row, audioCodes[c], rng, greedy);
        audioCodes[c].push(code);
        if (audioStopPos[c] === null && code >= 2048) audioStopPos[c] = audioCodes[c].length - 1;
      }
    }

    // ---- 释放本步张量 ----
    out.textLogits.dispose();
    out.audioLogits.forEach((t) => t.dispose());
    if (out.hThinker) out.hThinker.dispose();
    if (out.hTalker) out.hTalker.dispose();
    if (out.auxLoss) out.auxLoss.dispose();
    if (out.presents && out.presents.length) {
      if (past) for (const p of past) {
        p.k.dispose();
        p.v.dispose();
      }
      past = out.presents;
    }

    if (textFinished && audioStopPos.every((p) => p !== null)) break;

    inputIds.push(textToken);
    seen.add(textToken);
    audioBuffer.forEach((row) => row.push(cfg.audio_pad_token));
    const fillLayers = Math.min(audioStep + 1, C);
    for (let c = 0; c < fillLayers; c++) audioBuffer[c][audioBuffer[c].length - 1] = audioCodes[c][audioCodes[c].length - 1];

    let audioFrame = null;
    if (opts.returnAudioCodes && audioStep >= C - 1) {
      const frame = [];
      let valid = true;
      for (let c = 0; c < C; c++) {
        const idx = stepIdx - (C - 1) + c;
        const code = audioCodes[c][idx];
        if (code === undefined) valid = false;
        frame.push(code);
      }
      const active = audioCodes.reduce((acc, codes, c) => {
        const at = stepIdx - (C - 1) + c;
        return acc + (audioStopPos[c] === null || at < audioStopPos[c] ? 1 : 0);
      }, 0);
      if (valid && active >= C) audioFrame = frame;
    }

    step += 1;
    if (!textFinished) {
      yield { ids: inputIds.slice(startPos), audioFrame, textFinished: false, step };
      if (textToken === eosTokenId) textFinished = true;
    } else {
      yield { ids: null, audioFrame, textFinished: true, step };
    }
  }

  if (past) for (const p of past) {
    p.k.dispose();
    p.v.dispose();
  }
}

module.exports = { streamGenerate, buildProbs, sampleAudioCode, softmaxStable, argmax };
