#!/usr/bin/env python3
"""PyTorch(.pth) -> TF.js(manifest.json + weights.bin) 权重转换。

用法:
    python scripts/convert_weights.py --input out/sft_omni_768.pth \
        --outdir models/minimind-3o --prefix model --config config/omni_768.json

约定（与 src/weights.js 保持一致）:
  * 所有 nn.Linear 的权重 [out, in] 转置为 [in, out]，TF.js 侧统一 matMul(x, w)
  * nn.Embedding 权重保持 [num_embeddings, dim]
  * RMSNorm / LayerNorm 的 1D weight、bias 保持不变
  * 标量（talker.text_scale / audio_scale）写成 shape [1]
  * 剔除 lm_head.weight（与 embed_tokens 共享）以及冻结的 audio_encoder./vision_encoder.*
"""

import argparse
import json
import os
import re
import struct
import sys

import torch

# 这些名字的 2D 权重是 Embedding，不做转置
EMBED_PATTERN = re.compile(r"(embed_tokens(\.base)?\.weight$|embed_tokens\.adapters\.\d+\.0\.weight$)")
SKIP_PREFIX = ("audio_encoder.", "vision_encoder.")
SKIP_KEYS = {"lm_head.weight"}


def should_transpose(name, tensor):
    if tensor.dim() != 2:
        return False
    return not EMBED_PATTERN.search(name)


def load_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        obj = obj["model"]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="torch 权重 .pth")
    ap.add_argument("--outdir", required=True, help="输出目录")
    ap.add_argument("--prefix", default="model")
    ap.add_argument("--config", default="", help="模型配置 JSON（缺省时尝试读取权重内的 _config）")
    ap.add_argument("--dtype", default="float32", choices=["float32"])
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    state = load_state(args.input)
    cfg = None
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    elif isinstance(state, dict) and "_config" in state:
        cfg = state.pop("_config")

    entries = []
    chunks = []
    transposed = []
    skipped = []
    for name in sorted(state.keys()):
        tensor = state[name]
        if not torch.is_tensor(tensor):
            continue
        if name in SKIP_KEYS or name.startswith(SKIP_PREFIX):
            skipped.append(name)
            continue
        t = tensor.detach().to(torch.float32)
        if t.dim() == 0:
            t = t.reshape(1)
        if should_transpose(name, t):
            t = t.transpose(0, 1).contiguous()
            transposed.append(name)
        entries.append({"name": name, "shape": list(t.shape), "numel": int(t.numel())})
        chunks.append(t.reshape(-1).numpy())

    os.makedirs(args.outdir, exist_ok=True)
    total = sum(e["numel"] for e in entries)
    blob = bytearray(total * 4)
    offset = 0
    for e, arr in zip(entries, chunks):
        data = struct.pack("<%df" % arr.size, *arr.tolist())
        blob[offset * 4 : offset * 4 + len(data)] = data
        e["offset"] = offset
        offset += e["numel"]

    manifest = {
        "format": "minimind-o-tfjs",
        "version": 1,
        "source": os.path.basename(args.input),
        "config": cfg or {},
        "entries": entries,
        "transposed": transposed,
    }
    with open(os.path.join(args.outdir, f"{args.prefix}.manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.outdir, f"{args.prefix}.bin"), "wb") as f:
        f.write(blob)

    if not args.quiet:
        print(f"导出 {len(entries)} 个张量（{total/1e6:.2f}M 参数）-> {args.outdir}")
        print(f"转置 {len(transposed)} 个 Linear 权重；跳过 {len(skipped)} 个冻结/共享权重")
        if not cfg:
            print("警告: 未提供 --config，manifest 中 config 为空，推理时需用 --config 指定结构", file=sys.stderr)


if __name__ == "__main__":
    main()
