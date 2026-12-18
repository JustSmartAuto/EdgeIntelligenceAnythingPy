"""导出主干各阶段输出，配合 test/parity.js --stages 定位偏差来源。

用法:
  python scripts/dump_stages.py --model models/tiny --reference models/tiny/reference
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from convert_weights import SPECS, build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "tiny"))
    ap.add_argument("--reference", default=None)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ref_dir = args.reference or os.path.join(args.model, "reference")
    meta = json.load(open(os.path.join(ref_dir, "meta.json"), encoding="utf-8"))
    backbone = args.backbone or meta["backbone"]
    spec = SPECS[backbone]
    model = build_model(spec, seed=args.seed)

    raw = np.fromfile(os.path.join(ref_dir, "input_test.bin"), dtype=np.float32)
    B, C, H, W = meta["testBatch"], 3, meta["imagesize"], meta["imagesize"]
    x = torch.from_numpy(raw.reshape(B, C, H, W))[:1]

    stages = {}
    with torch.no_grad():
        h = model.relu(model.bn1(model.conv1(x)))
        stages["stem"] = h
        h = model.maxpool(h)
        stages["maxpool"] = h
        for l in range(1, 5):
            h = getattr(model, f"layer{l}")(h)
            stages[f"layer{l}"] = h

    out = {}
    for name, t in stages.items():
        arr = t.numpy().astype(np.float32)
        np.ascontiguousarray(arr).tofile(os.path.join(ref_dir, f"stage_{name}.bin"))
        out[name] = list(arr.shape)
        print(f"  {name}: {list(arr.shape)}")
    json.dump(out, open(os.path.join(ref_dir, "stages.json"), "w"), indent=2)
    print(f"阶段输出已写入 {ref_dir}")


if __name__ == "__main__":
    main()
