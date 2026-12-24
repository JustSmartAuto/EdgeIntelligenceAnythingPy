#!/usr/bin/env python3
"""生成数值对齐用的测试夹具。

用 onnxruntime 原样跑一遍 rembg 的预处理与后处理，把中间结果落盘，
让 JS 侧可以逐段对比，而不是只对比最终图片。

产物（默认 test/fixtures/）：
  input.png        240x180 的输入图（非正方形，能同时覆盖放大与缩小两条缩放路径）
  ref_pred_320.bin 模型原始输出 [320,320] float32
  ref_mask.png     最终 8 bit 掩膜（240x180）

用法：
  python tools/make_fixture.py path/to/u2net.onnx path/to/example.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZE = 320
OUT_W, OUT_H = 240, 180


def main():
    onnx_path, image_path = sys.argv[1], sys.argv[2]
    root = Path(__file__).resolve().parent.parent
    fix = root / "test" / "fixtures"
    fix.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    # 居中裁剪成 4:3 再缩到 240x180，避免拉伸失真影响观感
    w, h = img.size
    target_ratio = OUT_W / OUT_H
    if w / h > target_ratio:
        new_w = int(round(h * target_ratio))
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    else:
        new_h = int(round(w / target_ratio))
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    img = img.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
    img.save(fix / "input.png")

    # rembg BaseSession.normalize
    im = img.convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(im)
    levels = np.arange(256, dtype=np.float64) / max(pixels.max(), 1e-6)
    tensor = np.empty((1, 3, SIZE, SIZE), dtype=np.float32)
    for c in range(3):
        lookup = ((levels - MEAN[c]) / STD[c]).astype(np.float32)
        tensor[0, c] = lookup[pixels[:, :, c]]

    sess = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    pred = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
    pred2d = np.ascontiguousarray(pred[0, 0])
    pred2d.astype("<f4").tofile(fix / "ref_pred_320.bin")

    # 归一化后的输入张量，按 NHWC 存，便于把“预处理偏差”和“图执行偏差”分开定位
    nhwc = np.ascontiguousarray(tensor[0].transpose(1, 2, 0))
    nhwc.astype("<f4").tofile(fix / "ref_input_320.bin")

    # rembg U2netSession.predict
    ma, mi = pred2d.max(), pred2d.min()
    norm = (pred2d - mi) / (ma - mi)
    mask = Image.fromarray((np.clip(norm, 0, 1) * 255).astype("uint8"), mode="L")
    mask = mask.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
    mask.save(fix / "ref_mask.png")

    arr = np.asarray(mask)
    print(f"输入图      {fix / 'input.png'} {img.size}")
    print(f"参考预测    min={mi:.5f} max={ma:.5f}")
    print(f"参考掩膜    前景占比 {(arr > 127).mean() * 100:.1f}%")
    print(f"夹具目录    {fix}")


if __name__ == "__main__":
    main()
