#!/usr/bin/env python
"""导出 PyTorch 侧中间层张量，配合浏览器 `?stagedebug=1` 逐阶段定位数值偏差。

产物（写入 models/reference/）：
  dbg_patch_embed.f32 / dbg_stage0.f32 / dbg_downsample0.f32 / ... / dbg_neck.f32
      编码器各阶段输出（NHWC 或 token 序列 [1,N,C]）
  dbgw_xn / q / k / v / logits / attn / proj .f32
      layers.1.blocks.0 第一个窗口内的注意力中间结果

用法：
  .venv/Scripts/python.exe reference/nanosam-tfjs/scripts/dump_stages.py
然后：
  node predict.js --stagedebug --no-shot
（这些文件是调试缓存，不纳入版本库，见 .gitignore）
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NANOSAM = os.path.join(ROOT, '..', 'nvidia-docs', 'nanosam-main')
OUT = os.path.join(ROOT, 'models', 'reference')

sys.path.insert(0, os.path.abspath(NANOSAM))
from nanosam.mobile_sam.build_sam import build_sam_vit_t  # noqa: E402


def dump(prefix, name, arr):
    if hasattr(arr, 'detach'):
        arr = arr.detach().numpy()
    path = os.path.join(OUT, '%s_%s.f32' % (prefix, name))
    np.ascontiguousarray(arr, dtype='<f4').tofile(path)
    print('  %-16s %-20s min=%.4f max=%.4f n=%d' % (name, arr.shape, arr.min(), arr.max(), arr.size))


def to_nhwc(t):
    a = t.detach().numpy()
    return a.transpose(0, 2, 3, 1) if a.ndim == 4 else a


def main():
    sam = build_sam_vit_t(checkpoint=os.path.join(NANOSAM, 'assets', 'mobile_sam.pt'))
    ref = json.load(open(os.path.join(OUT, 'ref.json'), encoding='utf-8'))
    h, w = ref['inputSize']
    inp = np.fromfile(os.path.join(OUT, 'ref_input.u8'), dtype=np.uint8).reshape(h, w, 3)
    x = sam.preprocess(torch.from_numpy(inp.copy()).float().permute(2, 0, 1)[None])
    enc = sam.image_encoder

    print('编码器各阶段：')
    t = enc.patch_embed(x)
    dump('dbg', 'patch_embed', to_nhwc(t))
    for blk in enc.layers[0].blocks:
        t = blk(t)
    dump('dbg', 'stage0', to_nhwc(t))
    t = enc.layers[0].downsample(t)
    dump('dbg', 'downsample0', to_nhwc(t))
    stage_in = {}
    for s in range(1, 4):
        stage_in[s] = t
        for blk in enc.layers[s].blocks:
            t = blk(t)
        dump('dbg', 'stage%d' % s, to_nhwc(t))
        if enc.layers[s].downsample is not None:
            t = enc.layers[s].downsample(t)
            dump('dbg', 'downsample%d' % s, to_nhwc(t))
    b, _, c = t.size()
    dump('dbg', 'neck', to_nhwc(enc.neck(t.view(b, 64, 64, c).permute(0, 3, 1, 2))))

    print('layers.1.blocks.0 第一个窗口内的注意力：')
    blk = enc.layers[1].blocks[0]
    attn = blk.attn
    ws, grid = blk.window_size, 128
    idx = [hh * grid + ww for hh in range(ws) for ww in range(ws)]
    tw = stage_in[1][:, idx, :]
    xn = attn.norm(tw)
    dump('dbgw', 'xn', xn[0])
    qkv = attn.qkv(xn)
    q, k, v = qkv.view(1, ws * ws, attn.num_heads, -1).split(
        [attn.key_dim, attn.key_dim, attn.d], dim=3)
    q, k, v = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
    dump('dbgw', 'q', q[0])
    dump('dbgw', 'k', k[0])
    dump('dbgw', 'v', v[0])
    logits = (q @ k.transpose(-2, -1)) * attn.scale + attn.ab.unsqueeze(0)
    dump('dbgw', 'logits', logits[0])
    attn_out = logits.softmax(dim=-1)
    dump('dbgw', 'attn', attn_out[0])
    out = attn.proj((attn_out @ v).transpose(1, 2).reshape(1, ws * ws, attn.dh))
    dump('dbgw', 'proj', out[0])
    print(f'完成，输出目录 {OUT}')


if __name__ == '__main__':
    sys.exit(main())
