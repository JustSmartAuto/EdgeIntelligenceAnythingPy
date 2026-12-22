// 参数清单、随机初始化、manifest + weights.bin 存取。
// manifest 与 bin 的格式与 reference/patchcore-tfjs 保持一致，便于同工具链复用。
// 说明：fs/path 仅在 Node 侧按需 require，浏览器侧使用 parseWeights()。

const { tf } = require('./ops');

const FORMAT = 'minimind-o-tfjs';
const VERSION = 1;

// TF.js 的变量名全局唯一，多实例共存时加序号后缀避免重名（外部仍按参数键索引）
let variableSeq = 0;

/** Talker 侧的 MiniMindConfig(hidden_size=talker_hidden_size) 派生配置 */
function talkerDim(cfg) {
  const hidden = cfg.talker_hidden_size;
  const heads = cfg.talker_num_attention_heads || 8;
  const kv = cfg.talker_num_key_value_heads || 4;
  const headDim = Math.floor(hidden / heads);
  const inter = Math.ceil((hidden * Math.PI) / 64) * 64;
  return { hidden, heads, kv, headDim, inter };
}

function numCodebooks(cfg) {
  return cfg.num_codebooks || 8;
}

/** 生成全部可训练参数清单（顺序固定，方便 diff 与调试） */
function paramSpecs(cfg) {
  const specs = [];
  const push = (name, shape) => specs.push({ name, shape });
  const H = cfg.hidden_size;
  const HD = cfg.head_dim;
  const NH = cfg.num_attention_heads;
  const NKV = cfg.num_key_value_heads;

  const block = (prefix, hidden, heads, kv, headDim, inter, moe) => {
    push(`${prefix}.self_attn.q_proj.weight`, [hidden, heads * headDim]);
    push(`${prefix}.self_attn.k_proj.weight`, [hidden, kv * headDim]);
    push(`${prefix}.self_attn.v_proj.weight`, [hidden, kv * headDim]);
    push(`${prefix}.self_attn.o_proj.weight`, [heads * headDim, hidden]);
    push(`${prefix}.self_attn.q_norm.weight`, [headDim]);
    push(`${prefix}.self_attn.k_norm.weight`, [headDim]);
    push(`${prefix}.input_layernorm.weight`, [hidden]);
    push(`${prefix}.post_attention_layernorm.weight`, [hidden]);
    if (!moe) {
      push(`${prefix}.mlp.gate_proj.weight`, [hidden, inter]);
      push(`${prefix}.mlp.up_proj.weight`, [hidden, inter]);
      push(`${prefix}.mlp.down_proj.weight`, [inter, hidden]);
    } else {
      push(`${prefix}.mlp.gate.weight`, [hidden, cfg.num_experts]);
      for (let e = 0; e < cfg.num_experts; e++) {
        const ei = cfg.moe_intermediate_size;
        push(`${prefix}.mlp.experts.${e}.gate_proj.weight`, [hidden, ei]);
        push(`${prefix}.mlp.experts.${e}.up_proj.weight`, [hidden, ei]);
        push(`${prefix}.mlp.experts.${e}.down_proj.weight`, [ei, hidden]);
      }
    }
  };

  // Thinker
  push('model.embed_tokens.weight', [cfg.vocab_size, H]);
  for (let i = 0; i < cfg.num_hidden_layers; i++) {
    block(`model.layers.${i}`, H, NH, NKV, HD, cfg.intermediate_size, cfg.use_moe);
  }
  push('model.norm.weight', [H]);

  // Talker
  const t = talkerDim(cfg);
  for (let i = 0; i < cfg.num_talker_hidden_layers; i++) {
    block(`talker.layers.${i}`, t.hidden, t.heads, t.kv, t.headDim, t.inter, cfg.use_moe);
  }
  push('talker.norm.weight', [t.hidden]);
  push('talker.lm_head.base.weight', [t.hidden, cfg.audio_vocab_size]);
  push('talker.embed_tokens.base.weight', [cfg.audio_vocab_size, t.hidden]);
  for (let c = 0; c < numCodebooks(cfg); c++) {
    push(`talker.lm_head.adapters.${c}.0.weight`, [t.hidden, cfg.talker_rank]);
    push(`talker.lm_head.adapters.${c}.2.weight`, [cfg.talker_rank, cfg.audio_vocab_size]);
    push(`talker.embed_tokens.adapters.${c}.0.weight`, [cfg.audio_vocab_size, cfg.talker_rank]);
    push(`talker.embed_tokens.adapters.${c}.2.weight`, [cfg.talker_rank, t.hidden]);
  }
  // codec_proj / embed_proj 的 Linear 带 bias（原实现未指定 bias=False）
  push('talker.codec_proj.0.weight', [t.hidden, t.hidden]);
  push('talker.codec_proj.0.bias', [t.hidden]);
  push('talker.codec_proj.2.weight', [t.hidden, t.hidden]);
  push('talker.codec_proj.2.bias', [t.hidden]);
  push('talker.codec_proj.3.weight', [t.hidden]);
  push('talker.embed_proj.0.weight', [H, H]);
  push('talker.embed_proj.0.bias', [H]);
  push('talker.embed_proj.2.weight', [H, t.hidden]);
  push('talker.embed_proj.2.bias', [t.hidden]);
  push('talker.embed_proj.3.weight', [t.hidden]);
  push('talker.text_scale', [1]);
  push('talker.audio_scale', [1]);
  push('talker.spk_proj.weight', [cfg.spk_emb_size, t.hidden]);

  // 模态投影层（LayerNorm 带 affine 参数，两个 Linear 带 bias）
  const projName = 'mlp';
  push(`audio_proj.${projName}.0.weight`, [cfg.audio_hidden_size]);
  push(`audio_proj.${projName}.0.bias`, [cfg.audio_hidden_size]);
  push(`audio_proj.${projName}.1.weight`, [cfg.audio_hidden_size, H]);
  push(`audio_proj.${projName}.1.bias`, [H]);
  push(`audio_proj.${projName}.3.weight`, [H, H]);
  push(`audio_proj.${projName}.3.bias`, [H]);
  push(`vision_proj.${projName}.0.weight`, [cfg.image_hidden_size]);
  push(`vision_proj.${projName}.0.bias`, [cfg.image_hidden_size]);
  push(`vision_proj.${projName}.1.weight`, [cfg.image_hidden_size, H]);
  push(`vision_proj.${projName}.1.bias`, [H]);
  push(`vision_proj.${projName}.3.weight`, [H, H]);
  push(`vision_proj.${projName}.3.bias`, [H]);
  return specs;
}

function numel(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

/** 按 PyTorch 语义随机初始化（仅用于冒烟/自测，对齐验证走权重转换） */
function initTensor(spec, rng) {
  const name = spec.name;
  const shape = spec.shape;
  const n = numel(shape);
  const out = new Float32Array(n);
  if (name.endsWith('text_scale')) {
    out[0] = 3.0;
  } else if (name.endsWith('audio_scale')) {
    out[0] = 1.0;
  } else if (/norm\.weight$|layernorm\.weight$|\.0\.weight$/.test(name) && shape.length === 1) {
    out.fill(1);
  } else if (/\.bias$/.test(name)) {
    out.fill(0);
  } else if (/embed_tokens(\.base)?\.weight$/.test(name) || /embed_tokens\.adapters\.\d+\.0\.weight$/.test(name)) {
    for (let i = 0; i < n; i++) {
      // Box-Muller
      const u1 = Math.max(rng(), 1e-12);
      const u2 = rng();
      out[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
  } else if (shape.length === 2) {
    // 权重已转置为 [in, out]，fan_in = shape[0]
    const bound = 1 / Math.sqrt(shape[0]);
    for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * bound;
  } else {
    for (let i = 0; i < n; i++) out[i] = (rng() * 2 - 1) * 0.02;
  }
  return tf.tensor(out, shape);
}

/**
 * 构建变量表。source 为 null 时随机初始化；否则要求 source 覆盖全部参数。
 * 返回 Map<string, tf.Variable>
 */
function buildVariables(cfg, source = null, seed = 1234) {
  const specs = paramSpecs(cfg);
  let rngState = seed >>> 0;
  const rng = () => {
    rngState = (rngState + 0x6d2b79f5) >>> 0;
    let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const vars = new Map();
  const missing = [];
  for (const spec of specs) {
    let base = null;
    if (source) {
      base = source.get(spec.name) || null;
      if (!base) {
        missing.push(spec.name);
      } else if (base.shape.join(',') !== spec.shape.join(',')) {
        throw new Error(`参数形状不匹配 ${spec.name}: 期望 ${spec.shape} 实际 ${base.shape}`);
      }
    }
    const value = base ? base.clone() : initTensor(spec, rng);
    variableSeq += 1;
    vars.set(spec.name, tf.variable(value, true, `${spec.name}#${variableSeq}`));
    value.dispose();
  }
  if (source && missing.length) {
    throw new Error(`权重缺失 ${missing.length} 项，例如: ${missing.slice(0, 5).join(', ')}`);
  }
  return vars;
}

/** 从 manifest 与二进制缓冲区解析出参数张量表（Node / 浏览器通用） */
function parseWeights(manifest, arrayBuffer) {
  if (manifest.format !== FORMAT) throw new Error(`manifest 格式不匹配: ${manifest.format}`);
  const flat = new Float32Array(arrayBuffer, 0, Math.floor(arrayBuffer.byteLength / 4));
  const tensors = new Map();
  let offset = 0;
  for (const e of manifest.entries) {
    const n = numel(e.shape);
    tensors.set(e.name, tf.tensor(flat.subarray(offset, offset + n), e.shape.slice()));
    offset += n;
  }
  return tensors;
}

/** 读取目录下的 manifest.json + weights.bin（仅 Node） */
function loadWeights(dir, prefix = 'model') {
  const fs = require('fs');
  const path = require('path');
  const manifestPath = path.join(dir, `${prefix}.manifest.json`);
  const binPath = path.join(dir, `${prefix}.bin`);
  if (!fs.existsSync(manifestPath) || !fs.existsSync(binPath)) {
    throw new Error(`未找到权重文件: ${manifestPath} 或 ${binPath}`);
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const buf = fs.readFileSync(binPath);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return { manifest, config: manifest.config, tensors: parseWeights(manifest, ab) };
}

/** 保存参数表（Variable 或 Tensor）为 manifest + bin（仅 Node） */
async function saveWeights(dir, prefix, cfg, map, extra = {}) {
  const fs = require('fs');
  const path = require('path');
  fs.mkdirSync(dir, { recursive: true });
  const names = Array.from(map.keys());
  const entries = [];
  const chunks = [];
  let offset = 0;
  for (const name of names) {
    const t = map.get(name);
    const data = await t.data();
    const f32 = data instanceof Float32Array ? data : Float32Array.from(data);
    entries.push({ name, shape: t.shape.slice(), numel: f32.length, offset });
    chunks.push(f32);
    offset += f32.length;
  }
  const all = new Float32Array(offset);
  let at = 0;
  for (const c of chunks) {
    all.set(c, at);
    at += c.length;
  }
  const manifest = {
    format: FORMAT,
    version: VERSION,
    createdAt: new Date().toISOString(),
    config: cfg,
    entries,
    ...extra
  };
  fs.writeFileSync(path.join(dir, `${prefix}.manifest.json`), JSON.stringify(manifest, null, 2));
  fs.writeFileSync(path.join(dir, `${prefix}.bin`), Buffer.from(all.buffer, all.byteOffset, all.byteLength));
  return manifest;
}

module.exports = {
  FORMAT,
  paramSpecs,
  talkerDim,
  numCodebooks,
  buildVariables,
  parseWeights,
  loadWeights,
  saveWeights,
  numel
};
