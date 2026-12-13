#!/usr/bin/env python
"""用 PyTorch 版 NanoSAM/MobileSAM 生成参考输出，供 TF.js 侧做数值对齐。

产物（models/reference/）：
  ref.json         - 元信息（原图尺寸、输入尺寸、box、scores、耗时）
  ref_input.u8     - 缩放后（未归一化、未补边）的 RGB 图，HxWx3 uint8
  ref_features.f32 - 图像编码器输出，(1,64,64,256) NHWC
  ref_lowres.f32   - mask decoder 低分辨率 logits，(256,256,3) NHWC
  ref_iou.f32      - 3 个 mask 的质量预测
  ref_masks.u8     - 上采样 + 阈值后的二值掩码，(3,760,1180) uint8

用法：
  .venv/Scripts/python.exe reference/nanosam-tfjs/scripts/export_reference.py
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                            # reference/nanosam-tfjs
NANOSAM = os.path.join(ROOT, '..', 'nvidia-docs', 'nanosam-main')
OUT_DIR = os.path.join(ROOT, 'models', 'reference')

IMAGE = os.path.join(NANOSAM, 'assets', 'dogs.jpg')
CKPT = os.path.join(NANOSAM, 'assets', 'mobile_sam.pt')
BOX = [100, 100, 850, 759]          # 原图坐标 XYXY

sys.path.insert(0, os.path.abspath(NANOSAM))
from nanosam.mobile_sam.build_sam import build_sam_vit_t          # noqa: E402
from nanosam.mobile_sam.predictor import SamPredictor              # noqa: E402


def dump(path, arr, dtype):
    arr = np.ascontiguousarray(arr, dtype=dtype)
    arr.tofile(path)
    return list(arr.shape), int(arr.nbytes)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'加载模型: {CKPT}')
    t0 = time.time()
    sam = build_sam_vit_t(checkpoint=CKPT)
    predictor = SamPredictor(sam)
    print(f'  加载耗时 {time.time() - t0:.2f}s')

    image = np.array(Image.open(IMAGE).convert('RGB'))
    h, w = image.shape[:2]
    print(f'图像: {IMAGE} {w}x{h}')

    t0 = time.time()
    predictor.set_image(image)
    enc = time.time() - t0
    t0 = time.time()
    masks, iou, low_res = predictor.predict(box=np.asarray(BOX), multimask_output=True)
    dec = time.time() - t0
    print(f'  编码 {enc:.2f}s / 解码 {dec:.2f}s / scores={iou.round(4).tolist()}')

    # 与 predictor 完全一致的输入（缩放后未归一化）
    # 注意：torchvision.transforms.resize 默认 BILINEAR，必须和 PIL 默认的 BICUBIC 区分开，
    # 否则浏览器侧拿同一份像素也无法复现同样的特征。
    target = predictor.transform.get_preprocess_shape(h, w, sam.image_encoder.img_size)
    resized = np.array(Image.fromarray(image).resize((target[1], target[0]), Image.BILINEAR))

    info = {
        'source': 'assets/dogs.jpg',
        'originalSize': [h, w],
        'inputSize': [target[0], target[1]],
        'box': BOX,
        'maskThreshold': 0.0,
        'scores': iou.astype(float).tolist(),
        'encodeSeconds': round(enc, 3),
        'decodeSeconds': round(dec, 3),
        'files': {},
    }

    info['files']['input'] = dump(os.path.join(OUT_DIR, 'ref_input.u8'), resized, np.uint8)
    feats = predictor.features[0].permute(1, 2, 0).numpy()          # C,H,W -> H,W,C
    info['files']['features'] = dump(os.path.join(OUT_DIR, 'ref_features.f32'), feats, '<f4')
    info['files']['lowres'] = dump(
        os.path.join(OUT_DIR, 'ref_lowres.f32'), low_res.transpose(1, 2, 0), '<f4')
    info['files']['iou'] = dump(os.path.join(OUT_DIR, 'ref_iou.f32'), iou, '<f4')
    info['files']['masks'] = dump(
        os.path.join(OUT_DIR, 'ref_masks.u8'), masks.astype(np.uint8), np.uint8)

    with open(os.path.join(OUT_DIR, 'ref.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1)

    total = sum(v[1] for v in info['files'].values())
    print(f'参考数据已写入 {OUT_DIR}（{total / 1048576:.2f} MB）')
    for k, v in info['files'].items():
        print(f'  {k:9s} shape={v[0]} bytes={v[1]}')


if __name__ == '__main__':
    sys.exit(main())
