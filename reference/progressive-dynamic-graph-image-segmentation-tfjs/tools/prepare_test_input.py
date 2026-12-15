"""把 tests 目录下的 AVIF 测试图转换为 Node 回归测试可读的 RGB 原始字节。

用法：
    python tools/prepare_test_input.py --max-side 640 --out build/test-input

输出：
    <out>/<name>.rgb    # uint8 RGB 原始像素（行优先）
    <out>/<name>.json   # {"width": W, "height": H, "source": "..."}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    sys.exit("需要 Pillow（支持 AVIF 的版本）：python -m pip install pillow")

REPO_ROOT = Path(__file__).resolve().parents[3]
TEST_DIR = REPO_ROOT / "tests"


def convert(source: Path, out_dir: Path, max_side: int) -> tuple[int, int]:
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        scale = min(1.0, max_side / max(rgb.width, rgb.height))
        width = max(2, round(rgb.width * scale))
        height = max(2, round(rgb.height * scale))
        resized = rgb.resize((width, height), Image.BILINEAR)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{source.stem}.rgb").write_bytes(resized.tobytes())
        (out_dir / f"{source.stem}.json").write_text(
            json.dumps({"width": width, "height": height, "source": source.name}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return width, height


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--out", type=Path, default=Path("build/test-input"))
    args = parser.parse_args()

    images = sorted(p for p in TEST_DIR.glob("*.avif"))
    if not images:
        print(f"未在 {TEST_DIR} 找到测试图片", file=sys.stderr)
        return 1
    out_dir = args.out if args.out.is_absolute() else Path.cwd() / args.out
    for image in images:
        width, height = convert(image, out_dir, args.max_side)
        print(f"{image.name} -> {out_dir / image.stem}.rgb ({width}x{height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
