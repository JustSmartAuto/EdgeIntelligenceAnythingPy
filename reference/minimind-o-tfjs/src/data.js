// 数据管线：JSONL -> (9 × T) 多路输入 + 文本/音频双标签
// 逐行对齐 reference/minimind-o-master/dataset/omni_dataset.py::OmniDataset.__getitem__。
//
// 单条样本字段（JSONL）：
// {
//   "messages": [{"role":"user","content":"..."},{"role":"assistant","content":"..."}],
//   "audio_codes": [c0,c1,...,c7, c0,c1,...],   // 可选，8 层 Mimi code 交错排列
//   "ref_codes":   [ ... ],                      // 可选，音色克隆参考 code
//   "spk_emb":     [192 floats],                 // 可选，CAMPPlus 说话人向量
//   "audio_emb":   [[...], ...],                 // 可选，SenseVoice 编码器输出（已冻结，外部提供）
//   "vision_emb":  [[...], ...]                  // 可选，SigLIP2 编码器输出（已冻结，外部提供）
// }

const fs = require('fs');
const { makeRng } = require('./ops');

const SYSTEM_PROMPTS = [
  '你是一个知识丰富的AI，尽力为用户提供准确的信息。',
  '你是minimind，一个小巧但有用的语言模型。',
  '你是一个专业的AI助手，请提供有价值的回答。',
  '你是minimind，请尽力帮助用户解决问题。',
  '你是一个可靠的AI，请给出准确的回答。',
  'You are a helpful AI assistant.',
  'You are minimind, a lightweight intelligent assistant.',
  'You are a friendly chatbot. Please answer the user\'s questions carefully.',
  'You are a knowledgeable AI. Try your best to provide accurate information.',
  'You are minimind, a small but useful language model.'
];

function findSub(arr, sub, from = 0, to = null) {
  const end = to === null ? arr.length : to;
  for (let i = from; i + sub.length <= end; i++) {
    let ok = true;
    for (let j = 0; j < sub.length; j++) {
      if (arr[i + j] !== sub[j]) {
        ok = false;
        break;
      }
    }
    if (ok) return i;
  }
  return -1;
}

/** 生成文本标签：只在最后一个 assistant 区间内保留 */
function generateTextLabels(ids, anchors, maxLength) {
  const labels = new Int32Array(maxLength).fill(-100);
  const { bosIds, eosIds } = anchors;
  const ranges = [];
  let i = 0;
  const len = Math.min(ids.length, maxLength);
  while (i < len) {
    if (findSub(ids, bosIds, i, len) === i) {
      const start = i + bosIds.length;
      let end = start;
      while (end < len) {
        if (findSub(ids, eosIds, end, len) === end) break;
        end += 1;
      }
      ranges.push([start, end]);
      for (let j = start; j < Math.min(end + eosIds.length, maxLength); j++) labels[j] = ids[j];
      i = end + eosIds.length;
    } else {
      i += 1;
    }
  }
  for (const [start, end] of ranges.slice(0, -1)) {
    const maskEnd = Math.min(end + eosIds.length, maxLength);
    for (let j = start; j < maskEnd; j++) labels[j] = -100;
  }
  return { labels, ranges };
}

function preProcessChat(conversations, rng, addSystemRatio) {
  if (conversations.some((c) => c.tools)) return conversations;
  if (conversations[0].role !== 'system' && rng() < addSystemRatio) {
    const pick = SYSTEM_PROMPTS[Math.floor(rng() * SYSTEM_PROMPTS.length)];
    return [{ role: 'system', content: pick }].concat(conversations);
  }
  return conversations;
}

function postProcessChat(prompt, rng, emptyThinkRatio) {
  if (prompt.includes('<think>\n\n</think>\n\n') && rng() > emptyThinkRatio) {
    return prompt.replace('<think>\n\n</think>\n\n', '');
  }
  return prompt;
}

/**
 * 构造单条训练样本。
 * @returns {object} 含 9 路输入、双标签与模态特征
 */
function buildSample(record, tokenizer, cfg, opts = {}) {
  const rng = opts.rng || makeRng(42);
  const maxLength = opts.maxLength || cfg.max_seq_len;
  const audioFeaturesLength = record.audio_emb ? record.audio_emb.length : 0;
  const audioToken = cfg.audio_special_token;
  const imageTokenLen = cfg.image_token_len;

  let conversations = preProcessChat(JSON.parse(JSON.stringify(record.messages)), rng, cfg.add_system_ratio ?? 0.2);

  // 最后一个 user 轮次里插入音频占位符（与原实现的 4 种排列保持一致）
  const lastUserIdx = conversations.map((c, i) => (c.role === 'user' ? i : -1)).filter((i) => i >= 0).pop();
  if (lastUserIdx !== undefined && audioFeaturesLength > 0) {
    const ap = audioToken.repeat(audioFeaturesLength);
    let content = conversations[lastUserIdx].content || '';
    const r = rng();
    if (r < 0.4) content = ap;
    else if (r < 0.6) content = content;
    else if (r < 0.8) content = ap + '\n\n' + content;
    else content = content + '\n\n' + ap;
    conversations[lastUserIdx].content = content;
  }

  // 图像占位符位置随机化
  for (const turn of conversations) {
    if ((turn.content || '').includes('<image>')) {
      const r = rng();
      const cleaned = turn.content.replace('<image>', '').trim();
      if (r < 0.2) turn.content = `<image>\n${cleaned}`;
      else if (r < 0.4) turn.content = `<image>\n\n${cleaned}`;
      else if (r < 0.6) turn.content = `${cleaned}\n<image>`;
      else turn.content = `${cleaned}\n\n<image>`;
    }
  }

  let prompt = tokenizer.applyChatTemplate(conversations, { addGenerationPrompt: false });
  prompt = postProcessChat(prompt, rng, 0.2);

  const hasVision = !!record.vision_emb;
  if (hasVision) prompt = prompt.split('<image>').join(cfg.image_special_token.repeat(imageTokenLen));

  let ids = tokenizer.encode(prompt).slice(0, maxLength);
  const validLen = ids.length;
  while (ids.length < maxLength) ids.push(tokenizer.padId);

  const anchors = opts.anchors || tokenizer.labelAnchors();
  const { labels: textLabels, ranges } = generateTextLabels(ids, anchors, maxLength);

  // ===== 音频目标 =====
  const C = cfg.num_codebooks || 8;
  const Y = [];
  const audioLabels = [];
  for (let c = 0; c < C; c++) {
    Y.push(new Int32Array(maxLength).fill(cfg.audio_pad_token));
    audioLabels.push(new Int32Array(maxLength).fill(-100));
  }
  const codes = record.audio_codes || [];
  if (ranges.length && codes.length >= C) {
    const lastCodes = [];
    for (let c = 0; c < C; c++) lastCodes.push([]);
    for (let i = 0; i + C - 1 < codes.length; i += C) {
      for (let c = 0; c < C; c++) lastCodes[c].push(codes[i + c]);
    }
    for (const layer of lastCodes) layer.push(cfg.audio_stop_token);

    let [assistantStart, assistantEnd] = ranges[ranges.length - 1];
    for (let pos = assistantStart; pos < Math.min(assistantEnd, assistantStart + 50); pos++) {
      if (findSub(ids, anchors.thinkEndIds, pos, Math.min(ids.length, pos + anchors.thinkEndIds.length)) === pos) {
        assistantStart = pos + anchors.thinkEndIds.length;
        break;
      }
    }
    const hasSpk = Array.isArray(record.spk_emb) && record.spk_emb.length > 0;
    const hasRef = Array.isArray(record.ref_codes) && record.ref_codes.length >= C && rng() > 0.5;
    const spkReserve = hasSpk ? 1 : 0;
    let refStart = assistantStart;
    if (hasRef) {
      const refLayers = [];
      for (let c = 0; c < C; c++) refLayers.push([]);
      for (let i = 0; i + C - 1 < record.ref_codes.length; i += C) {
        for (let c = 0; c < C; c++) refLayers[c].push(record.ref_codes[i + c]);
      }
      const refLen = refLayers[0].length;
      refStart = Math.max(spkReserve, assistantStart - refLen);
      for (let c = 0; c < C; c++) {
        const take = refLen > assistantStart - refStart ? refLayers[c].slice(-(assistantStart - refStart)) : refLayers[c];
        take.forEach((code, i) => {
          if (refStart + i < maxLength) Y[c][refStart + i] = code;
        });
      }
    }
    if (hasSpk && refStart > 0) {
      for (let c = 0; c < C; c++) Y[c][refStart - 1] = cfg.audio_spk_token;
    }
    for (let c = 0; c < C; c++) {
      const startPos = assistantStart + c + 1;
      lastCodes[c].forEach((code, i) => {
        if (startPos + i < maxLength) {
          Y[c][startPos + i] = code;
          audioLabels[c][startPos + i] = code;
        }
      });
    }
  }

  // ===== 拼 9 路输入（8 路音频 + 1 路文本），并整体左移一位作为 next-token 目标 =====
  const T = maxLength - 1;
  const textIds = new Int32Array(T);
  const textLab = new Int32Array(T);
  const audioIds = new Int32Array(C * T);
  const audioLab = new Int32Array(C * T);
  for (let i = 0; i < T; i++) {
    textIds[i] = ids[i];
    textLab[i] = textLabels[i + 1];
    for (let c = 0; c < C; c++) {
      audioIds[c * T + i] = Y[c][i];
      audioLab[c * T + i] = audioLabels[c][i + 1];
    }
  }

  // ===== Scheduled Sampling =====
  const ssProb = opts.scheduledSampling ?? cfg.scheduled_sampling ?? 0;
  if (ssProb > 0) {
    const imageTokenId = cfg.image_ids[0];
    for (let i = 0; i < T; i++) {
      let hasAudio = false;
      for (let c = 0; c < C; c++) if (audioLab[c * T + i] !== -100) hasAudio = true;
      if (hasAudio && rng() < ssProb) {
        for (let c = 0; c < C; c++) audioIds[c * T + i] = Math.floor(rng() * cfg.audio_vocab_size);
      }
      if (textLab[i] !== -100 && textIds[i] !== imageTokenId && rng() < ssProb) {
        textIds[i] = Math.floor(rng() * cfg.vocab_size);
      }
    }
  }

  const spkEmb = new Float32Array(cfg.spk_emb_size);
  if (Array.isArray(record.spk_emb)) {
    for (let i = 0; i < Math.min(record.spk_emb.length, cfg.spk_emb_size); i++) spkEmb[i] = record.spk_emb[i];
  }

  return {
    textIds,
    audioIds,
    textLabels: textLab,
    audioLabels: audioLab,
    spkEmb,
    audioEmb: record.audio_emb || null,
    visionEmb: record.vision_emb || null,
    seqLen: T,
    validLen,
    numCodebooks: C
  };
}

/** 读取 JSONL 数据集 */
function loadJsonl(file) {
  const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/).filter((l) => l.trim().length);
  return lines.map((l, i) => {
    try {
      return JSON.parse(l);
    } catch (e) {
      throw new Error(`JSONL 第 ${i + 1} 行解析失败: ${e.message}`);
    }
  });
}

/** 内置示例数据：无需外部文件即可跑通训练/推理链路 */
function builtinConversations() {
  const pairs = [
    ['你好', '你好！我是 minimind，一个轻量级的多模态助手。'],
    ['介绍一下你自己', '我是 MiniMind-O，可以理解文字、语音和图片，并用文字和语音回复。'],
    ['今天天气怎么样', '我没有实时天气数据，建议你查看本地天气应用。'],
    ['给我讲个笑话', '一个程序员去买菜，老板问要不要塑料袋，他说不用，我用 Git 提交就行。'],
    ['1 加 1 等于几', '1 加 1 等于 2。'],
    ['Tell me a fact about space.', 'Space is silent because there is no air to carry sound waves.'],
    ['What is machine learning?', 'Machine learning lets programs improve from data instead of hand-written rules.'],
    ['请用一句话介绍春天', '春天是万物复苏、气温回升的季节。']
  ];
  return pairs.map(([q, a], idx) => {
    const codes = [];
    const frames = 4 + (idx % 3);
    for (let f = 0; f < frames; f++) {
      for (let c = 0; c < 8; c++) codes.push((idx * 37 + f * 11 + c * 7) % 2048);
    }
    const spk = [];
    for (let i = 0; i < 192; i++) spk.push(Math.sin(i * 0.11 + idx) * 0.1);
    return {
      messages: [
        { role: 'user', content: q },
        { role: 'assistant', content: a }
      ],
      audio_codes: codes,
      spk_emb: spk
    };
  });
}

/** 批处理：把样本堆成连续数组（张量由调用方按需创建，避免额外显存占用） */
function collate(samples) {
  const B = samples.length;
  const T = samples[0].seqLen;
  const C = samples[0].numCodebooks;
  const text = new Int32Array(B * T);
  const audio = new Int32Array(B * C * T);
  const textLab = new Int32Array(B * T);
  const audioLab = new Int32Array(B * C * T);
  const spkDim = samples[0].spkEmb.length;
  const spk = new Float32Array(B * spkDim);
  for (let b = 0; b < B; b++) {
    const s = samples[b];
    text.set(s.textIds, b * T);
    audio.set(s.audioIds, b * C * T);
    textLab.set(s.textLabels, b * T);
    audioLab.set(s.audioLabels, b * C * T);
    spk.set(s.spkEmb, b * spkDim);
  }
  return {
    shape: { B, T, C, spkDim },
    textIds: text,
    audioIds: audio,
    textLabels: textLab,
    audioLabels: audioLab,
    spkEmb: spk,
    audioEmbList: samples.map((s) => s.audioEmb),
    visionEmbList: samples.map((s) => s.visionEmb)
  };
}

module.exports = {
  buildSample,
  loadJsonl,
  builtinConversations,
  generateTextLabels,
  collate,
  SYSTEM_PROMPTS
};
