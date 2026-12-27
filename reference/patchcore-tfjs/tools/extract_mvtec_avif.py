#!/usr/bin/env python3
"""Unpack animated AVIF frames of MVTec AD1 `grid` into a MVTec-style PNG directory.

Every frame keeps its original resolution (1024x1024) and RGB pixels exactly;
AVIF -> PNG is lossless with respect to the decoded frame. Files are named
`000.png` / `000_mask.png` to match `src/dataset.js`.

Usage:
    /usr/bin/python3 tools/extract_mvtec_avif.py
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT.parent.parent / "tests" / "mvtec_ad1" / "grid"
DST = ROOT / "data" / "mvtec_ad1" / "grid"

DEFECTS = ["bent", "broken", "glue", "metal_contamination", "thread"]


def dump_frames(src_name: str, out_dir: Path, suffix: str) -> list[dict]:
    src = SRC / src_name
    with Image.open(src) as im:
        w, h = im.size
        n = getattr(im, "n_frames", 1)
        out_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for i in range(n):
            im.seek(i)
            frame = im.convert("RGB")
            name = f"{i:03d}{suffix}.png"
            frame.save(out_dir / name, format="PNG")
            with Image.open(out_dir / name) as check:
                assert check.size == (w, h) and check.convert("RGB").tobytes() == frame.tobytes()
            entries.append({"source": src_name, "frame": i, "file": str(out_dir / name), "size": [w, h]})
        return entries


def main() -> None:
    assert SRC.is_dir(), f"missing {SRC}"
    meta = {"source": str(SRC), "resolution": [1024, 1024], "groups": {}}
    meta["groups"]["train_good"] = dump_frames("train__good.avif", DST / "train" / "good", "")
    meta["groups"]["test_good"] = dump_frames("test__good.avif", DST / "test" / "good", "")
    for defect in DEFECTS:
        meta["groups"][f"test_{defect}"] = dump_frames(f"test__{defect}.avif", DST / "test" / defect, "")
        meta["groups"][f"gt_{defect}"] = dump_frames(
            f"ground_truth__{defect}.avif", DST / "ground_truth" / defect, "_mask"
        )
    DST.mkdir(parents=True, exist_ok=True)
    (DST / "manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total = sum(len(v) for v in meta["groups"].values())
    print(f"extracted {total} frames at original resolution 1024x1024 -> {DST}")
    for k, v in meta["groups"].items():
        print(f"  {k:22s} {len(v):3d}")


if __name__ == "__main__":
    main()
