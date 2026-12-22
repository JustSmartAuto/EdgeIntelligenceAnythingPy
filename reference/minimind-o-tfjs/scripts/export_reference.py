#!/usr/bin/env python3
"""生成 TF.js 对齐用的参考权重与黄金张量。

产物（默认 models/ref/）：
  ref.pth            纯 PyTorch 参考实现的 state_dict（含 _config）
  config.json        与 config.js 中 tiny 预设一致的模型结构
  golden.json        黄金张量的索引（含输入 id 与形状）
  golden.bin         float32 拼接的黄金张量

随后执行 convert_weights.py 把 ref.pth 转成 model.manifest.json/model.bin，
node test/parity.js 会逐阶段比对。
"""

import argparse
import json
import os
import struct

import torch

from torch_ref import config_from_dict, MiniMindOmniRef


def tiny_config():
    return {
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "use_moe": False,
        "vocab_size": 6400,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "num_talker_hidden_layers": 2,
        "talker_hidden_size": 32,
        "talker_num_attention_heads": 8,
        "talker_num_key_value_heads": 4,
        "talker_rank": 8,
        "audio_hidden_size": 16,
        "image_hidden_size": 16,
        "image_token_len": 8,
        "spk_emb_size": 12,
        "bridge_layer": 0,
        "audio_vocab_size": 2112,
        "audio_pad_token": 2049,
        "audio_stop_token": 2050,
        "audio_spk_token": 2051,
        "num_codebooks": 8,
        "audio_ids": [16],
        "image_ids": [12],
        "think_end_ids": [26, 234, 234],
        "flash_attn": False,
    }


def build_inputs(cfg, gen):
    """构造含音频/图像占位符的固定输入，覆盖投影层与注入逻辑。"""
    T = 23
    text = [1, 100, 200, 300]
    text += [cfg["audio_ids"][0]] * 4
    text += [400, 500, 26, 234, 234]
    text += [cfg["image_ids"][0]] * 8
    text += [600, 2]
    assert len(text) == T, len(text)

    codes = torch.full((cfg["num_codebooks"], T), cfg["audio_pad_token"], dtype=torch.long)
    # 音频行 0 放一个说话人占位符，其余行散布真实 code，覆盖 TalkerEmbedding 与 spk_proj
    codes[0, 2] = cfg["audio_spk_token"]
    for c in range(cfg["num_codebooks"]):
        for i in range(10, 14):
            codes[c, i] = int(torch.randint(0, 2048, (1,), generator=gen))

    spk = torch.randn(1, cfg["spk_emb_size"], generator=gen)
    audio_emb = torch.randn(1, 4, cfg["audio_hidden_size"], generator=gen)
    vision_emb = torch.randn(1, cfg["image_token_len"], cfg["image_hidden_size"], generator=gen)
    return text, codes, spk, audio_emb, vision_emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="models/ref")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cfg = tiny_config()
    with open(os.path.join(args.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    torch.manual_seed(args.seed)
    model = MiniMindOmniRef(config_from_dict(cfg)).eval()
    gen = torch.Generator().manual_seed(2024)
    text, codes, spk, audio_emb, vision_emb = build_inputs(cfg, gen)

    state = {k: v for k, v in model.state_dict().items() if not k.startswith(("audio_encoder.", "vision_encoder."))}
    torch.save({"_config": cfg, **state}, os.path.join(args.outdir, "ref.pth"))

    tensors = []

    def add(name, t):
        arr = t.detach().to(torch.float32).reshape(-1).tolist()
        tensors.append((name, list(t.shape), arr))

    text_in = torch.tensor([text], dtype=torch.long)
    audio_in = codes.unsqueeze(0)

    with torch.no_grad():
        # 第 0 步：完整序列（含模态注入 + 生成 KV cache）
        text_logits, audio_logits, presents, h_thinker, h_talker = model(
            torch.cat((audio_in, text_in.unsqueeze(1)), dim=1),
            spk_emb=spk,
            audio_emb=audio_emb,
            vision_emb=vision_emb,
            use_cache=True,
        )
        add("step0.text_logits", text_logits[0, -1, :])
        for c, al in enumerate(audio_logits):
            add(f"step0.audio_logits_{c}", al[0, -1, :])
        add("step0.h_thinker", h_thinker[0, -1, :])
        add("step0.h_talker", h_talker[0, -1, :])

        # 第 1/2 步：单 token + KV cache
        step_text = [700, 701]
        past = presents
        for si, tok in enumerate(step_text, start=1):
            col = torch.full((1, cfg["num_codebooks"], 1), cfg["audio_pad_token"], dtype=torch.long)
            x = torch.cat((col, torch.tensor([[[tok]]], dtype=torch.long)), dim=1)
            text_logits, audio_logits, past, _, _ = model(x, spk_emb=spk, past_key_values=past, use_cache=True)
            add(f"step{si}.text_logits", text_logits[0, -1, :])
            for c, al in enumerate(audio_logits):
                add(f"step{si}.audio_logits_{c}", al[0, -1, :])

    blob = bytearray()
    index = []
    offset = 0
    for name, shape, arr in tensors:
        data = struct.pack("<%df" % len(arr), *arr)
        index.append({"name": name, "shape": shape, "numel": len(arr), "offset": offset})
        blob.extend(data)
        offset += len(arr)
    with open(os.path.join(args.outdir, "golden.bin"), "wb") as f:
        f.write(blob)
    with open(os.path.join(args.outdir, "golden.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": cfg,
                "inputs": {
                    "text_ids": text,
                    "audio_ids": codes.tolist(),
                    "spk_emb": spk[0].tolist(),
                    "audio_emb": audio_emb[0].tolist(),
                    "vision_emb": vision_emb[0].tolist(),
                    "next_tokens": [700, 701],
                },
                "tensors": index,
            },
            f,
            indent=2,
        )

    print(f"参考权重: {os.path.join(args.outdir, 'ref.pth')}")
    print(f"黄金张量: {len(tensors)} 个 -> golden.bin ({offset*4/1024:.1f} KiB)")
    print("下一步: python scripts/convert_weights.py --input %s/ref.pth --outdir %s --config %s/config.json"
          % (args.outdir, args.outdir, args.outdir))


if __name__ == "__main__":
    main()
