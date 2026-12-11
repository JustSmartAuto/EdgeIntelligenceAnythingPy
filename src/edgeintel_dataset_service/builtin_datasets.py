from __future__ import annotations

"""内置示例数据集（类似 MNIST 的最小可训练/可点检数据）。

三个任务各生成一个数据集，写入软件自带数据集库（与扫描入库共用的训练表）：
- 分类 classify：0-9 手写风格数字，64x64 PNG，classify_label 为数字；
- 检测 locate：160x160 几何形状图，标注为矩形框；
- 分割 segment：160x160 几何形状图，标注为多边形。

图像与标注均在内存中用 Pillow 生成，不依赖外部资源文件；重复导入会按数据集名称跳过。
"""

import hashlib
import io
import math
import random
from typing import Any

from .app_log import log_info
from .database import DatasetStore, gzip_text

try:  # Pillow 是本项目运行依赖；缺失时给出可读错误
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # noqa: BLE001
    Image = None  # type: ignore

_SEED = 20261211
_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\seguisb.ttf",
    r"C:\Windows\Fonts\tahomabd.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
)

_SHAPE_CLASSES = ("圆形", "方形", "三角形")
_SHAPE_COLORS = {
    "圆形": (44, 120, 237),
    "方形": (52, 168, 108),
    "三角形": (235, 154, 52),
}

_DATASET_SPECS = (
    {
        "task": "classify",
        "name": "内置示例·分类（手写数字）",
        "description": "自动生成的 0-9 手写风格数字，用于快速验证分类训练与推理。",
        "tool": "classify",
        "classes": [str(i) for i in range(10)],
        "per_class": 5,
    },
    {
        "task": "locate",
        "name": "内置示例·检测（几何形状）",
        "description": "自动生成的几何形状图，含矩形框标注，用于快速验证检测训练与推理。",
        "tool": "locate",
        "classes": list(_SHAPE_CLASSES),
        "count": 24,
    },
    {
        "task": "segment",
        "name": "内置示例·分割（几何形状）",
        "description": "自动生成的几何形状图，含多边形标注，用于快速验证分割训练与推理。",
        "tool": "segment",
        "classes": list(_SHAPE_CLASSES),
        "count": 18,
    },
)


def _color_hex(name: str) -> str:
    color = _SHAPE_COLORS.get(name)
    if isinstance(color, tuple):
        return "#%02x%02x%02x" % color
    return color or "#2c78ed"


def _require_pillow() -> None:
    if Image is None:
        raise RuntimeError("缺少 Pillow，无法生成内置示例数据集")


def _load_font(rng: random.Random, size: int):
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def _png_bytes(img: "Image.Image") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _thumb(img: "Image.Image") -> tuple[int, int, bytes]:
    thumb = img.copy()
    thumb.thumbnail((120, 120))
    return thumb.width, thumb.height, _png_bytes(thumb)


def _xany(width: int, height: int, shapes: list[dict[str, Any]], classify: str = "") -> str:
    payload = {
        "version": "2.4.0",
        "flags": {"classify": classify} if classify else {},
        "shapes": shapes,
        "imagePath": "",
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }
    import json

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _digit_image(digit: int, rng: random.Random) -> "Image.Image":
    size = 64
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_font(rng, rng.randint(30, 46))
    text = str(digit)
    try:
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        tw, th = r - l, b - t
    except Exception:  # noqa: BLE001
        tw, th = font.getsize(text)  # type: ignore[attr-defined]
        l = t = 0
    x = (size - tw) / 2 - l + rng.uniform(-5, 5)
    y = (size - th) / 2 - t + rng.uniform(-5, 5)
    draw.text((x, y), text, fill=(10, 10, 10), font=font)
    if rng.random() < 0.7:
        img = img.rotate(rng.uniform(-18, 18), resample=Image.BILINEAR, fillcolor=(255, 255, 255))
    # 少量噪点，增加一点多样性
    for _ in range(rng.randint(0, 12)):
        px, py = rng.randint(0, size - 1), rng.randint(0, size - 1)
        v = rng.randint(150, 235)
        img.putpixel((px, py), (v, v, v))
    return img


def _shape_spec(name: str, rng: random.Random, width: int, height: int) -> dict[str, Any]:
    r = rng.randint(18, 36)
    cx = rng.randint(r + 8, width - r - 8)
    cy = rng.randint(r + 8, height - r - 8)
    if name == "圆形":
        points = [
            [cx + r * math.cos(a), cy + r * math.sin(a)]
            for a in [i * 3.1415926 * 2 / 16 for i in range(16)]
        ]
        box = [cx - r, cy - r, cx + r, cy + r]
    elif name == "方形":
        box = [cx - r, cy - r, cx + r, cy + r]
        points = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
    else:
        points = [[cx, cy - r], [cx - r, cy + r], [cx + r, cy + r]]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        box = [min(xs), min(ys), max(xs), max(ys)]
    return {"name": name, "box": box, "points": points}


def _render_scene(rng: random.Random, width: int, height: int, segment: bool) -> tuple["Image.Image", list[dict[str, Any]]]:
    img = Image.new("RGB", (width, height), (246, 246, 246))
    draw = ImageDraw.Draw(img)
    shapes: list[dict[str, Any]] = []
    for _ in range(rng.randint(1, 2)):
        name = rng.choice(_SHAPE_CLASSES)
        spec = _shape_spec(name, rng, width, height)
        color = _SHAPE_COLORS[name]
        b = spec["box"]
        if name == "圆形":
            draw.ellipse(b, fill=color, outline=(30, 30, 30), width=2)
        elif name == "方形":
            draw.rectangle(b, fill=color, outline=(30, 30, 30), width=2)
        else:
            draw.polygon([tuple(p) for p in spec["points"]], fill=color, outline=(30, 30, 30))
        if segment:
            points = [[round(p[0], 1), round(p[1], 1)] for p in spec["points"]]
            stype = "polygon"
        else:
            points = [[round(b[0], 1), round(b[1], 1)], [round(b[2], 1), round(b[3], 1)]]
            stype = "rectangle"
        shapes.append(
            {
                "label": name,
                "score": None,
                "points": points,
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": stype,
                "shapeType": stype,
                "flags": {},
                "attributes": {},
            }
        )
    return img, shapes


def _insert(
    store: DatasetStore,
    dataset_id: int,
    task: str,
    filename: str,
    img: "Image.Image",
    annotation_json: str,
    shape_count: int,
    classify_label: str,
) -> bool:
    data = _png_bytes(img)
    sha = hashlib.sha256(data).hexdigest()
    image_id = store.add_image(
        dataset_id,
        f"builtin://{task}/{filename}",
        sha,
        data,
        "image/png",
        img.width,
        img.height,
        "内置示例",
    )
    if not image_id:
        return False
    tw, th, thumb = _thumb(img)
    store.save_thumb(image_id, tw, th, thumb)
    store.save_annotation(
        image_id,
        dataset_id,
        gzip_text(annotation_json),
        shape_count,
        classify_label,
        "builtin",
    )
    return True


def seed(store: DatasetStore, force: bool = False) -> list[dict[str, Any]]:
    """生成/补齐三个内置示例数据集，返回每个数据集的结果摘要。"""
    _require_pillow()
    existing = {d["name"]: d for d in store.list_datasets()}
    result: list[dict[str, Any]] = []
    for spec in _DATASET_SPECS:
        name = spec["name"]
        if name in existing and not force:
            row = existing[name]
            result.append(
                {
                    "task": spec["task"],
                    "name": name,
                    "id": row["id"],
                    "images": row.get("image_count", 0),
                    "skipped": True,
                }
            )
            continue

        dataset_id = existing[name]["id"] if name in existing else store.create_dataset(
            name, spec["description"], spec["tool"]
        )
        store.replace_classes(
            dataset_id,
            [
                {
                    "name": cls,
                    "tool": spec["tool"],
                    "color": _color_hex(cls),
                    "sort_order": i,
                }
                for i, cls in enumerate(spec["classes"])
            ],
        )

        added = 0
        task = spec["task"]
        if task == "classify":
            for digit in range(10):
                for k in range(spec["per_class"]):
                    rng = random.Random(_SEED + digit * 100 + k)
                    img = _digit_image(digit, rng)
                    if _insert(
                        store,
                        dataset_id,
                        task,
                        f"digit_{digit}_{k + 1}.png",
                        img,
                        _xany(img.width, img.height, [], str(digit)),
                        0,
                        str(digit),
                    ):
                        added += 1
        else:
            for idx in range(spec["count"]):
                rng = random.Random(_SEED + (0 if task == "locate" else 5000) + idx)
                img, shapes = _render_scene(rng, 160, 160, segment=(task == "segment"))
                if _insert(
                    store,
                    dataset_id,
                    task,
                    f"{task}_{idx + 1:03d}.png",
                    img,
                    _xany(img.width, img.height, shapes),
                    len(shapes),
                    "",
                ):
                    added += 1

        result.append(
            {"task": task, "name": name, "id": dataset_id, "images": added, "skipped": False}
        )
        log_info(f"内置示例数据集已生成：{name} id={dataset_id} images={added}")
    return result
