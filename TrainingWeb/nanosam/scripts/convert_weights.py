#!/usr/bin/env python
"""把 MobileSAM (TinyViT) 的 PyTorch state_dict 转换成 TF.js 可直接加载的权重包。

产物（models/ 目录）：
  manifest.json  - 张量清单（name / shape / dtype / offset）+ 模型元信息
  weights.bin    - 所有张量按 float32 小端顺序拼接

转换规则：
  1. Conv2d_BN 在推理态把 BatchNorm 折叠进卷积：w' = w * (gamma / sqrt(var + eps))，
     b' = beta - mean * gamma / sqrt(var + eps)（eps=1e-5，PyTorch BatchNorm2d 默认值）。
     折叠后名字去掉 `.c`：`xxx.conv1.c.weight` -> `xxx.conv1.weight`。
  2. `attn.attention_biases` 是 (heads, n_offsets) 的偏置表，前向时用索引表展开成
     (heads, N, N)。索引表是 register_buffer(persistent=False)，不在 state_dict 里，
     这里按 Attention.__init__ 的算法精确重建后直接导出展开结果 `attn.ab`。
  3. 未参与推理的分类头（norm_head / head）不导出。
  4. num_batches_tracked 等非浮点统计量跳过。

用法（仓库根目录的 .venv 里已装 torch / timm）：
  .venv/Scripts/python.exe reference/nanosam-tfjs/scripts/convert_weights.py
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                    # reference/nanosam-tfjs
NANOSAM_DIR = os.path.join(ROOT, '..', 'nvidia-docs', 'nanosam-main')
CKPT = os.path.join(NANOSAM_DIR, 'assets', 'mobile_sam.pt')
OUT_DIR = os.path.join(ROOT, 'models')

BN_EPS = 1e-5
SKIP_PREFIX = ('image_encoder.norm_head.', 'image_encoder.head.')


def load_attention_bias_ab():
    """取出模型里真正生效的相对位置偏置表 ab。

    坑：TinyViT 的 Attention 在前向里用 self.ab（eval 时缓存的
    `attention_biases[:, attention_bias_idxs]`），而 build_sam_vit_t 是「先 eval()
    再 load_state_dict」，所以缓存下来的 ab 还是初始化值（全 0），
    训练得到的 attention_biases 并不参与推理。这里严格按模型实际行为导出：
    ab 全 0 就不写进权重包，JS 侧跳过这项加法（与 PyTorch 参考输出一致）。

    注意：这里不能再次调用 model.eval()，那会用训练好的 attention_biases
    重新刷新 ab，得到的就不是参考实现的推理行为了。
    """
    sys.path.insert(0, os.path.abspath(NANOSAM_DIR))
    from nanosam.mobile_sam.build_sam import build_sam_vit_t  # noqa: E402

    model = build_sam_vit_t(checkpoint=CKPT)
    out = {}
    for name, module in model.named_modules():
        ab = getattr(module, 'ab', None)
        if ab is not None and name.endswith('attn'):
            out[name + '.ab'] = ab.detach().numpy().astype(np.float32)
    zeros = sum(1 for v in out.values() if not np.any(v))
    print(f'  ab 表 {len(out)} 个，其中全 0 {zeros} 个（全 0 跳过导出）')
    return out


def fuse_conv_bn(sd, conv_key):
    """Conv2d + BatchNorm2d -> Conv2d(weight, bias)。"""
    prefix = conv_key[:-len('.c.weight')]
    w = sd[conv_key].float().numpy()
    gamma = sd[prefix + '.bn.weight'].float().numpy()
    beta = sd[prefix + '.bn.bias'].float().numpy()
    mean = sd[prefix + '.bn.running_mean'].float().numpy()
    var = sd[prefix + '.bn.running_var'].float().numpy()
    scale = gamma / np.sqrt(var + BN_EPS)
    w = w * scale[:, None, None, None]
    b = beta - mean * scale
    return w.astype(np.float32), b.astype(np.float32)


def build_tensors(sd, ab_map):
    """返回 (普通张量列表, 折叠后的卷积列表)。"""
    out = []
    conv_keys = sorted(k for k in sd if k.endswith('.c.weight'))
    conv_prefixes = {k[:-len('.c.weight')]: k for k in conv_keys}

    for name in sd:
        if name.startswith(SKIP_PREFIX):
            continue
        if name.endswith('num_batches_tracked'):
            continue
        # Conv2d_BN 的原始分量：折叠进卷积后丢弃
        if name.endswith('.c.weight') or '.bn.' in name:
            continue
        if name.endswith('attention_biases'):
            ab_key = name.replace('attention_biases', 'ab')
            ab = ab_map.get(ab_key)
            if ab is None or not np.any(ab):
                continue                      # 模型实际未生效（全 0），不导出
            out.append((ab_key, ab))
            continue
        out.append((name, sd[name].float().numpy().astype(np.float32)))

    # 折叠后的卷积，插在对应前缀处（顺序只影响可读性）
    fused = []
    for prefix, key in conv_prefixes.items():
        w, b = fuse_conv_bn(sd, key)
        fused.append((prefix + '.weight', w))
        fused.append((prefix + '.bias', b))
    return out, fused


def main():
    if not os.path.exists(CKPT):
        raise SystemExit(f'权重文件不存在: {CKPT}')
    print(f'读取 PyTorch 权重: {CKPT}')
    sd = torch.load(CKPT, map_location='cpu')
    ab_map = load_attention_bias_ab()

    plain, fused = build_tensors(sd, ab_map)
    tensors = plain + fused

    os.makedirs(OUT_DIR, exist_ok=True)
    offsets = []
    offset = 0
    blobs = []
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr, dtype='<f4')
        blobs.append(arr.tobytes())
        offsets.append({
            'name': name,
            'shape': list(arr.shape),
            'dtype': 'float32',
            'offset': offset,
            'bytes': arr.nbytes,
        })
        offset += arr.nbytes

    with open(os.path.join(OUT_DIR, 'weights.bin'), 'wb') as f:
        for blob in blobs:
            f.write(blob)

    params = int(sum(int(np.prod(t['shape'])) for t in offsets))
    manifest = {
        'format': 'nanosam-tfjs-weights-v1',
        'source': 'nvidia-docs/nanosam-main/assets/mobile_sam.pt (MobileSAM ViT-T)',
        'meta': {
            'imageSize': 1024,
            'embedDim': 256,
            'imageEmbeddingSize': 64,
            'maskInChans': 16,
            'numMultimaskOutputs': 3,
            'transformerDepth': 2,
            'transformerHeads': 8,
            'pixelMean': [123.675, 116.28, 103.53],
            'pixelStd': [58.395, 57.12, 57.375],
            'maskThreshold': 0.0,
            'numTensors': len(offsets),
            'numParams': params,
            'bnFused': True,
            'bnEps': BN_EPS,
        },
        'tensors': offsets,
    }
    with open(os.path.join(OUT_DIR, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f'导出张量 {len(offsets)} 个，参数 {params:,} 个，权重 {offset / 1048576:.2f} MB')
    print(f'  -> {os.path.join(OUT_DIR, "manifest.json")}')
    print(f'  -> {os.path.join(OUT_DIR, "weights.bin")}')


if __name__ == '__main__':
    sys.exit(main())
