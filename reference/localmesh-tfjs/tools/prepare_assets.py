"""Extract selected D2S images and the masked Cocoba template from the archives in Compressed.

Usage:
  python tools/prepare_assets.py --dir "C:/Users/Lenovo/Downloads/Compressed"
"""
import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

IDS = list(range(800, 810))
TEMPLATE_BBOX = [745, 125, 349, 609]


def decode_rle(rle):
    counts = []
    s = rle["counts"]
    if isinstance(s, list):
        counts = s
    else:
        p, m = 0, 0
        while p < len(s):
            x, k, more = 0, 0, 1
            while more:
                c = ord(s[p]) - 48
                p += 1
                x |= (c & 0x1F) << (5 * k)
                more = c & 0x20
                k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if m > 2:
                x += counts[m - 2]
            counts.append(x)
            m += 1
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        if val == 1:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((h, w), order="F")


def mask_pose(mask, ox, oy):
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean() + ox, ys.mean() + oy
    dx, dy = xs - xs.mean(), ys - ys.mean()
    angle = 0.5 * np.degrees(np.arctan2(2 * (dx * dy).mean(), (dx * dx).mean() - (dy * dy).mean()))
    return {"cx": float(cx), "cy": float(cy), "angle": float(angle), "area": int(len(xs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="C:/Users/Lenovo/Downloads/Compressed")
    args = ap.parse_args()
    root = Path(args.dir)
    out = Path(__file__).resolve().parent.parent / "assets"
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    want = {f"images/D2S_{i:06d}.jpg": i for i in IDS}
    found = {}
    with tarfile.open(root / "d2s_amodal_images_v1.tar.xz", "r|xz") as tf:
        for m in tf:
            if m.name in want and m.name not in found:
                found[m.name] = tf.extractfile(m).read()
                if len(found) == len(want):
                    break
    for name, data in found.items():
        (img_dir / Path(name).name).write_bytes(data)

    with tarfile.open(root / "d2s_amodal_annotations_v1.tar.xz", "r|xz") as tf:
        for m in tf:
            if m.name.endswith("D2S_amodal_validation.json"):
                ann = json.load(tf.extractfile(m))
                break

    t_ann = next(a for a in ann["annotations"] if a["image_id"] == 800 and a["bbox"] == TEMPLATE_BBOX)
    x, y, w, h = [int(round(v)) for v in t_ann["bbox"]]
    full_mask = decode_rle(t_ann["segmentation"])
    sub = full_mask[y:y + h, x:x + w]
    ys, xs = np.nonzero(sub)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop_mask = sub[y0:y1, x0:x1]
    im = np.array(Image.open(img_dir / "D2S_000800.jpg").convert("RGB"))
    crop_rgb = im[y + y0:y + y1, x + x0:x + x1]
    th, tw = crop_mask.shape

    Image.fromarray(crop_rgb).save(out / "template.png")
    Image.fromarray((crop_mask * 255).astype(np.uint8)).save(out / "template_mask.png")
    (out / "template.rgb").write_bytes(crop_rgb.tobytes())
    (out / "template.mask").write_bytes((crop_mask * 255).astype(np.uint8).tobytes())
    meta = {
        "width": int(tw),
        "height": int(th),
        "source": "D2S_000800.jpg",
        "sourceCrop": [int(x + x0), int(y + y0), int(tw), int(th)],
        "category": "cocoba_fruehstueckskakao",
    }
    (out / "template_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    manifest = {"template": meta, "images": []}
    for i in IDS:
        name = f"D2S_{i:06d}.jpg"
        with Image.open(img_dir / name) as im0:
            iw, ih = im0.size
        anns = [a for a in ann["annotations"] if a["image_id"] == i]
        targets = []
        for a in anns:
            bx, by, bw, bh = [int(round(v)) for v in a["bbox"]]
            m = decode_rle(a["segmentation"])[by:by + bh, bx:bx + bw]
            targets.append(mask_pose(m, bx, by))
        manifest["images"].append({"file": f"assets/images/{name}", "id": i, "width": iw, "height": ih, "targets": targets})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(found)} images; template {tw}x{th}; manifest targets={[len(x['targets']) for x in manifest['images']]}")


if __name__ == "__main__":
    main()
