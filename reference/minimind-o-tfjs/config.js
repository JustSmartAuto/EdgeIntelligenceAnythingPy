// MiniMind-O 默认超参，逐项对齐原工程 model/model_omni.py 的 OmniConfig
// 说明：数值与默认值完全一致，仅把 Python 的计算表达式预先算成常量。

const DEFAULT_CONFIG = {
  // ==== MiniMind 主干（Thinker）====
  hidden_size: 768,
  num_hidden_layers: 8,
  use_moe: false,
  vocab_size: 6400,
  bos_token_id: 1,
  eos_token_id: 2,
  num_attention_heads: 8,
  num_key_value_heads: 4,
  head_dim: 96, // 768 / 8
  hidden_act: 'silu',
  intermediate_size: 2432, // ceil(768 * pi / 64) * 64
  max_position_embeddings: 32768,
  rms_norm_eps: 1e-6,
  rope_theta: 1e6,
  inference_rope_scaling: false,
  tie_word_embeddings: true,
  dropout: 0.0,

  // ==== MoE ====
  num_experts: 4,
  num_experts_per_tok: 1,
  moe_intermediate_size: 2432,
  norm_topk_prob: true,
  router_aux_loss_coef: 5e-4,

  // ==== Talker（语音路径）====
  // 注意：原实现里 Talker 用的是独立的 MiniMindConfig(hidden_size=talker_hidden_size)，
  // 因此注意力头数取的是该类默认值 8 / 4，而不是 Thinker 的配置。
  num_talker_hidden_layers: 4,
  talker_hidden_size: 768,
  talker_num_attention_heads: 8,
  talker_num_key_value_heads: 4,
  talker_rank: 256,

  // ==== 音频 / 视觉接口 ====
  audio_ids: [16],
  audio_special_token: '<|audio_pad|>',
  audio_hidden_size: 512,
  audio_vocab_size: 2112,
  audio_pad_token: 2049,
  audio_stop_token: 2050,
  audio_spk_token: 2051,
  spk_emb_size: 192,
  image_ids: [12],
  image_special_token: '<|image_pad|>',
  image_hidden_size: 768,
  image_token_len: 64,

  // ==== 其他 ====
  bridge_layer: 3, // num_hidden_layers // 2 - 1
  think_end_ids: [26, 234, 234], // tokenizer.encode('</think>\n\n')

  // ==== 训练超参（对齐 trainer/train_sft_omni.py 默认值）====
  learning_rate: 5e-4,
  epochs: 15,
  batch_size: 32,
  grad_clip: 1.0,
  accumulation_steps: 1,
  max_seq_len: 512,
  weight_decay: 0.01, // torch.optim.AdamW 默认
  betas: [0.9, 0.999],
  adam_eps: 1e-8,
  warmup: 0,
  scheduled_sampling: 0.05,
  log_interval: 10,
  save_interval: 500
};

// 小模型预设：用于冒烟 / 对齐验证，结构不变、尺寸缩小
const TINY_CONFIG = {
  hidden_size: 32,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  head_dim: 8,
  intermediate_size: 64,
  max_position_embeddings: 256,
  num_talker_hidden_layers: 2,
  talker_hidden_size: 32,
  talker_rank: 8,
  audio_hidden_size: 16,
  image_hidden_size: 16,
  image_token_len: 8,
  spk_emb_size: 12,
  bridge_layer: 0,
  num_experts: 2,
  moe_intermediate_size: 32
};

function deepClone(obj) {
  return JSON.parse(JSON.stringify(obj));
}

/**
 * 生成一份完整配置。preset: 'default' | 'tiny'，overrides 覆盖任意字段。
 * bridge_layer 若未显式给出，按 num_hidden_layers // 2 - 1 重算。
 */
function makeConfig({ preset = 'default', overrides = {} } = {}) {
  const base = preset === 'tiny' ? TINY_CONFIG : {};
  const cfg = Object.assign(deepClone(DEFAULT_CONFIG), base, overrides);
  cfg.head_dim = cfg.head_dim || Math.floor(cfg.hidden_size / cfg.num_attention_heads);
  if (overrides.bridge_layer === undefined) {
    cfg.bridge_layer = Math.floor(cfg.num_hidden_layers / 2) - 1;
  }
  if (overrides.intermediate_size === undefined && preset === 'default') {
    cfg.intermediate_size = Math.ceil((cfg.hidden_size * Math.PI) / 64) * 64;
    if (overrides.moe_intermediate_size === undefined) cfg.moe_intermediate_size = cfg.intermediate_size;
  }
  return cfg;
}

module.exports = { DEFAULT_CONFIG, TINY_CONFIG, makeConfig, deepClone };
