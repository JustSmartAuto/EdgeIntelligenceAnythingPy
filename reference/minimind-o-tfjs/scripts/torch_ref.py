#!/usr/bin/env python3
"""MiniMind-O 的纯 PyTorch 参考实现（无 transformers / funasr 依赖）。

代码逐段移植自 reference/minimind-o-master/model/model_minimind.py 与 model_omni.py，
只做两处工程化处理：
  1. 去掉 HuggingFace 基类（PreTrainedModel / GenerationMixin），改为普通 nn.Module；
  2. 冻结的 SenseVoice / SigLIP2 编码器改为接收「已编码特征」，便于与 TF.js 侧对齐。
结构、参数名、计算顺序与原实现保持一致，用于生成数值对齐用的黄金张量。
"""

import math
import torch
import torch.nn.functional as F
from torch import nn


class MiniMindConfig:
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.use_moe = use_moe
        self.dropout = kwargs.get("dropout", 0.0)
        self.vocab_size = kwargs.get("vocab_size", 6400)
        self.bos_token_id = kwargs.get("bos_token_id", 1)
        self.eos_token_id = kwargs.get("eos_token_id", 2)
        self.flash_attn = kwargs.get("flash_attn", False)
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.hidden_act = kwargs.get("hidden_act", "silu")
        self.intermediate_size = kwargs.get(
            "intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64
        )
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)
        self.num_experts = kwargs.get("num_experts", 4)
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)


class OmniConfig(MiniMindConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_talker_hidden_layers = kwargs.get("num_talker_hidden_layers", 4)
        self.talker_hidden_size = kwargs.get("talker_hidden_size", 768)
        self.talker_num_attention_heads = kwargs.get("talker_num_attention_heads", 8)
        self.talker_num_key_value_heads = kwargs.get("talker_num_key_value_heads", 4)
        self.talker_rank = kwargs.get("talker_rank", 256)
        self.num_codebooks = kwargs.get("num_codebooks", 8)
        self.audio_ids = kwargs.get("audio_ids", [16])
        self.audio_hidden_size = kwargs.get("audio_hidden_size", 512)
        self.audio_vocab_size = kwargs.get("audio_vocab_size", 2112)
        self.audio_pad_token = kwargs.get("audio_pad_token", 2049)
        self.audio_stop_token = kwargs.get("audio_stop_token", 2050)
        self.audio_spk_token = kwargs.get("audio_spk_token", 2051)
        self.spk_emb_size = kwargs.get("spk_emb_size", 192)
        self.think_end_ids = kwargs.get("think_end_ids", [26, 234, 234])
        self.image_ids = kwargs.get("image_ids", [12])
        self.image_hidden_size = kwargs.get("image_hidden_size", 768)
        self.image_token_len = kwargs.get("image_token_len", 64)
        self.bridge_layer = kwargs.get("bridge_layer", self.num_hidden_layers // 2 - 1)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)


def precompute_freqs_cis(dim, end=32768, rope_base=1e6, rope_scaling=None):
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed


def repeat_kv(x, n_rep):
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    def __init__(self, config, heads=None, kv_heads=None, head_dim=None):
        super().__init__()
        self.n_local_heads = heads or config.num_attention_heads
        self.n_local_kv_heads = kv_heads or config.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = head_dim or config.head_dim
        self.is_causal = True
        hidden = config.hidden_size
        hd = self.head_dim
        self.q_proj = nn.Linear(hidden, self.n_local_heads * hd, bias=False)
        self.k_proj = nn.Linear(hidden, self.n_local_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(hidden, self.n_local_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(self.n_local_heads * hd, hidden, bias=False)
        self.q_norm = RMSNorm(hd, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(hd, eps=config.rms_norm_eps)
        self.flash = False  # 对齐验证强制走显式 softmax 分支

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2),
        )
        scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
        if self.is_causal:
            scores[:, :, :, -seq_len:] += torch.full(
                (seq_len, seq_len), float("-inf")
            ).triu(1)
        output = F.softmax(scores, dim=-1).type_as(xq) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.o_proj(output), past_kv


class FeedForward(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MOEFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)]
        )
        self.aux_loss = torch.zeros(1)

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = topk_idx == i
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)


class MiniMindBlock(nn.Module):
    def __init__(self, layer_id, config, heads=None, kv_heads=None, head_dim=None, intermediate_size=None):
        super().__init__()
        self.self_attn = Attention(config, heads=heads, kv_heads=kv_heads, head_dim=head_dim)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.use_moe:
            self.mlp = MOEFeedForward(config)
        else:
            self.mlp = FeedForward(config, intermediate_size=intermediate_size)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, past_key_value, use_cache, attention_mask
        )
        hidden_states = hidden_states + residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present


class MMProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))

    def forward(self, x):
        return self.mlp(x)


class TalkerHead(nn.Module):
    def __init__(self, in_features, out_features, num_layers=8, rank=256):
        super().__init__()
        self.num_layers = num_layers
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(in_features, rank, bias=False), nn.GELU(), nn.Linear(rank, out_features, bias=False))
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        base_out = self.base(x)
        return [base_out + adapter(x) for adapter in self.adapters]


class TalkerEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_layers=8, rank=256):
        super().__init__()
        self.num_layers = num_layers
        self.base = nn.Embedding(num_embeddings, embedding_dim)
        self.adapters = nn.ModuleList(
            [
                nn.Sequential(nn.Embedding(num_embeddings, rank), nn.GELU(), nn.Linear(rank, embedding_dim, bias=False))
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        base_out = self.base(x)
        return sum(base_out[:, i, :] + self.adapters[i](x[:, i, :]) for i in range(len(self.adapters))) / self.num_layers


class MiniMindOmniRef(nn.Module):
    """与 MiniMindOmni 同构，但模态编码器由外部提供特征。"""

    def __init__(self, config: OmniConfig):
        super().__init__()
        self.config = config
        self.model = MiniMindModelLite(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight
        self.talker = TalkerModule(config)
        self.audio_proj = MMProjector(config.audio_hidden_size, config.hidden_size)
        self.vision_proj = MMProjector(config.image_hidden_size, config.hidden_size)

    def forward(self, input_ids, spk_emb=None, audio_emb=None, vision_emb=None, past_key_values=None, use_cache=False):
        cfg = self.config
        if input_ids.dim() == 3:
            text_ids, audio_ids = input_ids[:, cfg.num_codebooks, :], input_ids[:, : cfg.num_codebooks, :]
        else:
            text_ids = input_ids
            audio_ids = torch.full(
                (input_ids.shape[0], cfg.num_codebooks, input_ids.shape[1]), cfg.audio_pad_token, dtype=torch.long
            )
        n_thinker, n_talker = len(self.model.layers), len(self.talker.layers)
        past_key_values = past_key_values or ([None] * (n_thinker + n_talker))
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        seq_length = text_ids.shape[1]
        presents = []

        hidden_states = self.model.embed_tokens(text_ids)
        if audio_emb is not None and start_pos == 0:
            hidden_states = _inject(hidden_states, text_ids, self.audio_proj(audio_emb), cfg.audio_ids[0])
        if vision_emb is not None and start_pos == 0:
            hidden_states = _inject(hidden_states, text_ids, self.vision_proj(vision_emb), cfg.image_ids[0])

        position_embeddings = (
            self.model.freqs_cos[start_pos : start_pos + seq_length],
            self.model.freqs_sin[start_pos : start_pos + seq_length],
        )
        bridge_states = hidden_states
        for i, (layer, pkv) in enumerate(zip(self.model.layers, past_key_values[:n_thinker])):
            hidden_states, present = layer(hidden_states, position_embeddings, past_key_value=pkv, use_cache=use_cache)
            presents.append(present)
            if i == cfg.bridge_layer:
                bridge_states = hidden_states
        h_thinker = self.model.norm(hidden_states)

        talker_emb = self.talker.embed_tokens(audio_ids)
        if spk_emb is not None:
            spk_mask = (audio_ids[:, 0, :] == cfg.audio_spk_token).unsqueeze(-1)
            talker_emb = torch.where(spk_mask, self.talker.spk_proj(spk_emb).unsqueeze(1), talker_emb)
        hidden_states = self.talker.embed_proj(bridge_states) * self.talker.text_scale + self.talker.codec_proj(
            talker_emb
        ) * self.talker.audio_scale
        talker_pos = (
            self.talker.freqs_cos[start_pos : start_pos + seq_length],
            self.talker.freqs_sin[start_pos : start_pos + seq_length],
        )
        for layer, pkv in zip(self.talker.layers, past_key_values[n_thinker:]):
            hidden_states, present = layer(hidden_states, talker_pos, past_key_value=pkv, use_cache=use_cache)
            presents.append(present)
        h_talker = self.talker.norm(hidden_states)

        text_logits = self.lm_head(h_thinker)
        audio_logits = self.talker.lm_head(h_talker)
        return text_logits, audio_logits, presents, h_thinker, h_talker


class MiniMindModelLite(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([MiniMindBlock(i, config) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)


class TalkerModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        tcfg = MiniMindConfig(
            hidden_size=config.talker_hidden_size,
            use_moe=config.use_moe,
            num_attention_heads=config.talker_num_attention_heads,
            num_key_value_heads=config.talker_num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            max_position_embeddings=config.max_position_embeddings,
            flash_attn=False,
        )
        self.talker_config = tcfg
        self.layers = nn.ModuleList(
            [MiniMindBlock(l, tcfg) for l in range(config.num_talker_hidden_layers)]
        )
        self.norm = RMSNorm(config.talker_hidden_size, eps=config.rms_norm_eps)
        self.lm_head = TalkerHead(
            config.talker_hidden_size, config.audio_vocab_size, config.num_codebooks, config.talker_rank
        )
        self.embed_tokens = TalkerEmbedding(
            config.audio_vocab_size, config.talker_hidden_size, config.num_codebooks, config.talker_rank
        )
        self.codec_proj = nn.Sequential(
            nn.Linear(config.talker_hidden_size, config.talker_hidden_size),
            nn.GELU(),
            nn.Linear(config.talker_hidden_size, config.talker_hidden_size),
            RMSNorm(config.talker_hidden_size, eps=config.rms_norm_eps),
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.talker_hidden_size),
            RMSNorm(config.talker_hidden_size, eps=config.rms_norm_eps),
        )
        self.text_scale = nn.Parameter(torch.tensor(3.0))
        self.audio_scale = nn.Parameter(torch.tensor(1.0))
        self.spk_proj = nn.Linear(config.spk_emb_size, config.talker_hidden_size, bias=False)
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=tcfg.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)


def _inject(h, tokens, feats, marker):
    """把连续占位符替换为特征序列（对应 inject_audio_features / count_vision_proj）。"""
    feats = feats.to(h.dtype)
    out = []
    for b in range(h.shape[0]):
        hb, seq, i, used = h[b], tokens[b].tolist(), 0, False
        while i < len(seq):
            if seq[i] == marker:
                start = i
                while i < len(seq) and seq[i] == marker:
                    i += 1
                if not used:
                    take = min(feats.shape[1], i - start)
                    hb = torch.cat((hb[:start], feats[b, :take], hb[start + take :]), dim=0)
                    used = True
            else:
                i += 1
        out.append(hb)
    return torch.stack(out)


def config_from_dict(cfg: dict) -> OmniConfig:
    return OmniConfig(**cfg)
