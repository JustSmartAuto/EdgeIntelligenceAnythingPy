// 从 0 实现的 ByteLevel BPE 分词器，直接读取原工程 model/tokenizer.json，
// 并复刻 tokenizer_config.json 里 chat_template 的 MiniMind 分支（无 tools）。
// Node / 浏览器通用：文件读取仅在 load() 中惰性 require('fs')。

const GPT2_PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function utf8Bytes(str) {
  if (typeof Buffer !== 'undefined') return Array.from(Buffer.from(str, 'utf8'));
  return Array.from(new TextEncoder().encode(str));
}

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }
  const byteToChar = new Map();
  const charToByte = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar.set(bs[i], ch);
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

class Tokenizer {
  constructor(tokenizerJson, configJson = null) {
    this.json = tokenizerJson;
    this.config = configJson || {};
    const model = tokenizerJson.model;
    this.vocab = new Map();
    for (const [tok, id] of Object.entries(model.vocab)) this.vocab.set(tok, id);
    this.idToToken = new Array(Object.keys(model.vocab).length);
    for (const [tok, id] of this.vocab) this.idToToken[id] = tok;
    this.merges = new Map();
    const merges = model.merges || [];
    merges.forEach((m, rank) => {
      const parts = Array.isArray(m) ? m : m.split(' ');
      this.merges.set(`${parts[0]} ${parts[1]}`, rank);
    });
    const { byteToChar, charToByte } = bytesToUnicode();
    this.byteToChar = byteToChar;
    this.charToByte = charToByte;

    this.addedTokens = (tokenizerJson.added_tokens || []).slice();
    // 特殊 token 直接进词表（id 固定）
    for (const t of this.addedTokens) {
      this.idToToken[t.id] = t.content;
      if (!this.vocab.has(t.content)) this.vocab.set(t.content, t.id);
    }
    const specials = this.addedTokens.filter((t) => t.special).map((t) => t.content);
    this.specialTokens = new Set(specials);
    // HF 的 added_tokens 无论 special 与否都会在编码时被切分出来（如 </think> 非 special）
    const allAdded = this.addedTokens.map((t) => t.content);
    this.addedTokenIds = new Set(this.addedTokens.map((t) => t.id));
    this.specialPattern = allAdded.length
      ? new RegExp(allAdded.slice().sort((a, b) => b.length - a.length).map(escapeRegExp).join('|'), 'g')
      : null;

    this.unkId = this.config.unk_token ? this.vocab.get(this.config.unk_token) ?? 0 : 0;
    this.padId = this.config.pad_token ? this.vocab.get(this.config.pad_token) ?? 0 : 0;
    this.bosToken = this.config.bos_token || '<|im_start|>';
    this.eosToken = this.config.eos_token || '<|im_end|>';
    this.bosId = this.vocab.get(this.bosToken);
    this.eosId = this.vocab.get(this.eosToken);
    this.encoder = new TextDecoder('utf-8', { fatal: false });
  }

  static load(dir) {
    const fs = require('fs');
    const path = require('path');
    const tokPath = path.join(dir, 'tokenizer.json');
    const cfgPath = path.join(dir, 'tokenizer_config.json');
    const tok = JSON.parse(fs.readFileSync(tokPath, 'utf8'));
    const cfg = fs.existsSync(cfgPath) ? JSON.parse(fs.readFileSync(cfgPath, 'utf8')) : null;
    return new Tokenizer(tok, cfg);
  }

  static fromJSON(tokJson, cfgJson = null) {
    return new Tokenizer(tokJson, cfgJson);
  }

  /** 单个 BPE 片段（已是 byte-level 字符序列） */
  bpe(tokenChars) {
    let symbols = Array.from(tokenChars);
    if (symbols.length === 1) return [this.vocab.get(symbols[0]) ?? this.unkId];
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.merges.get(`${symbols[i]} ${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx < 0) break;
      const merged = symbols[bestIdx] + symbols[bestIdx + 1];
      symbols = symbols.slice(0, bestIdx).concat([merged], symbols.slice(bestIdx + 2));
    }
    return symbols.map((s) => {
      const id = this.vocab.get(s);
      return id === undefined ? this.unkId : id;
    });
  }

  encodeRaw(text) {
    const ids = [];
    const pieces = text.match(GPT2_PATTERN) || [];
    for (const piece of pieces) {
      const bytes = utf8Bytes(piece);
      let mapped = '';
      for (const b of bytes) mapped += this.byteToChar.get(b);
      for (const id of this.bpe(mapped)) ids.push(id);
    }
    return ids;
  }

  /** 编码文本，自动切出 added tokens（含 <|im_start|> 等，与 HF 行为一致） */
  encode(text) {
    if (!this.specialPattern) return this.encodeRaw(text);
    const ids = [];
    let last = 0;
    const pattern = new RegExp(this.specialPattern.source, 'g');
    let m;
    while ((m = pattern.exec(text)) !== null) {
      if (m.index > last) ids.push(...this.encodeRaw(text.slice(last, m.index)));
      ids.push(this.vocab.get(m[0]));
      last = m.index + m[0].length;
    }
    if (last < text.length) ids.push(...this.encodeRaw(text.slice(last)));
    return ids;
  }

  decodeToken(id) {
    const tok = this.idToToken[id];
    if (tok === undefined) return '';
    if (this.addedTokenIds.has(id)) return tok;
    const bytes = [];
    for (const ch of tok) {
      const b = this.charToByte.get(ch);
      if (b === undefined) return tok;
      bytes.push(b);
    }
    return this.encoder.decode(Uint8Array.from(bytes));
  }

  decode(ids, { skipSpecialTokens = true } = {}) {
    let out = '';
    for (const id of ids) {
      const tok = this.idToToken[id];
      if (tok === undefined) continue;
      if (this.specialTokens.has(tok)) {
        if (!skipSpecialTokens) out += tok;
        continue;
      }
      out += this.decodeToken(id);
    }
    return out;
  }

  /** 复刻 tokenizer_config.json 的 chat_template（MiniMind 分支） */
  applyChatTemplate(messages, { addGenerationPrompt = false, openThinking = false } = {}) {
    let out = '';
    if (messages.length && messages[0].role === 'system') {
      out += `<|im_start|>system\n${messages[0].content}<|im_end|>\n`;
    }
    for (const message of messages) {
      let content = typeof message.content === 'string' ? message.content : '';
      if (message.role === 'user' || (message.role === 'system' && messages[0] !== message)) {
        out += `<|im_start|>${message.role}\n${content}<|im_end|>\n`;
      } else if (message.role === 'assistant') {
        let reasoning = '';
        if (typeof message.reasoning_content === 'string') {
          reasoning = message.reasoning_content;
        } else if (content.includes('</think>')) {
          reasoning = content
            .split('</think>')[0]
            .replace(/\n+$/, '')
            .split('<think>')
            .pop()
            .replace(/^\n+/, '');
          content = content.split('</think>').pop().replace(/^\n+/, '');
        }
        out += `<|im_start|>assistant\n<think>\n${reasoning.replace(/^\n+|\n+$/g, '')}\n</think>\n\n${content.replace(/^\n+/, '')}`;
        if (Array.isArray(message.tool_calls)) {
          for (const call of message.tool_calls) {
            const fn = call.function || call;
            const args = typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments || {});
            out += `\n<tool_call>\n{"name": "${fn.name}", "arguments": ${args}}\n</tool_call>`;
          }
        }
        out += '<|im_end|>\n';
      } else if (message.role === 'tool') {
        out += `<|im_start|>user\n<tool_response>\n${content}\n</tool_response><|im_end|>\n`;
      }
    }
    if (addGenerationPrompt) {
      out += '<|im_start|>assistant\n';
      out += openThinking ? '<think>\n' : '<think>\n\n</think>\n\n';
    }
    return out;
  }

  /** 训练标签定位用的固定串（与 OmniDataset 一致） */
  labelAnchors() {
    const bosIds = this.encode(`${this.bosToken}assistant\n`);
    const eosIds = this.encode(`${this.eosToken}\n`);
    const thinkEndIds = this.encode('</think>\n\n');
    return { bosIds, eosIds, thinkEndIds };
  }
}

module.exports = { Tokenizer };
