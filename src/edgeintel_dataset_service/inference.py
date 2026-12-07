"""MQTT 推理引擎：分割 / 分类 / 定位。

在没有模型权重的情况下使用经典图像处理（阈值 + 连通域 + 模板相似度）给出可用结果，
并在响应 flags 中标明 engine，便于后续接入 PyTorch/ONNX 模型时替换实现。
"""

from __future__ import annotations

import base64
import io
import math
import random
import time
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from . import __version__

MAX_WORK_EDGE = 800
DEFAULT_MIN_AREA = 30


def decode_request_image(request: dict[str, Any]) -> Optional[Image.Image]:
    raw = request.get("imageData") or request.get("image") or request.get("image_data")
    if not raw:
        return None
    if isinstance(raw, str) and raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw)
    except Exception:
        return None
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img.convert("RGB")
    except Exception:
        return None


def _gray_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def _otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = float(hist.sum())
    if total <= 0:
        return 128
    levels = np.arange(256, dtype=np.float64)
    sum_all = float((hist * levels).sum())
    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_t = 128
    for t in range(256):
        weight_bg += float(hist[t])
        if weight_bg <= 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg <= 0:
            break
        sum_bg += float(hist[t] * t)
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return int(best_t)


def _label_components(mask: np.ndarray) -> list[dict[str, Any]]:
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    components: list[dict[str, Any]] = []
    ys, xs = np.nonzero(mask)
    current = 0
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        current += 1
        stack = [(y0, x0)]
        labels[y0, x0] = current
        min_x = max_x = x0
        min_y = max_y = y0
        area = 0
        while stack:
            y, x = stack.pop()
            area += 1
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1),
                           (y + 1, x + 1), (y + 1, x - 1), (y - 1, x + 1), (y - 1, x - 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and labels[ny, nx] == 0:
                    labels[ny, nx] = current
                    stack.append((ny, nx))
        components.append({
            "x": min_x, "y": min_y, "width": max_x - min_x + 1,
            "height": max_y - min_y + 1, "area": area,
        })
    return components


def _prepare_mask(gray: np.ndarray, request: dict[str, Any]) -> tuple[np.ndarray, int]:
    threshold = request.get("threshold")
    if threshold is None:
        threshold = _otsu_threshold(gray)
    threshold = int(max(0, min(255, int(threshold))))
    invert = bool(request.get("invert") or request.get("invertImage"))
    mask = gray >= threshold if invert else gray <= threshold
    return mask, threshold


def _shape_from_box(box: dict[str, Any], scale: float, label: str, score: float = 1.0) -> dict[str, Any]:
    x = box["x"] * scale
    y = box["y"] * scale
    w = box["width"] * scale
    h = box["height"] * scale
    return {
        "label": label,
        "shapeType": "rectangle",
        "points": [[round(x, 2), round(y, 2)], [round(x + w, 2), round(y, 2)],
                   [round(x + w, 2), round(y + h, 2)], [round(x, 2), round(y + h, 2)]],
        "score": round(float(score), 4),
        "groupId": None,
        "description": "",
    }


def _boxes_shapes(img: Image.Image, request: dict[str, Any], label: str) -> list[dict[str, Any]]:
    work = img
    scale = 1.0
    longest = max(img.width, img.height)
    if longest > MAX_WORK_EDGE:
        ratio = MAX_WORK_EDGE / float(longest)
        work = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))), Image.BILINEAR)
        scale = img.width / float(work.width)
    gray = _gray_array(work)
    mask, _ = _prepare_mask(gray, request)
    min_area = float(request.get("minArea") or DEFAULT_MIN_AREA)
    max_shapes = int(request.get("maxShapes") or 100)
    components = [c for c in _label_components(mask) if c["area"] >= min_area * (scale ** 2)]
    components.sort(key=lambda c: c["area"], reverse=True)
    shapes = [_shape_from_box(c, scale, label, min(1.0, c["area"] / 10000.0 + 0.5))
              for c in components[:max_shapes]]
    return shapes


def _similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def _template_array(image_data: str) -> Optional[np.ndarray]:
    img = decode_request_image({"imageData": image_data})
    if img is None:
        return None
    return _gray_array(img.resize((32, 32), Image.BILINEAR).convert("L"))


def run_classify(img: Image.Image, request: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    templates = request.get("templates") or []
    if not templates:
        return [], {"error": "classify 需要提供 templates：[{label, imageData}]"}
    target = _gray_array(img.resize((32, 32), Image.BILINEAR).convert("L"))
    best_label = ""
    best_score = -1.0
    for item in templates:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "")
        arr = _template_array(str(item.get("imageData") or ""))
        if arr is None:
            continue
        score = _similarity(target, arr)
        if score > best_score:
            best_score = score
            best_label = label
    if not best_label:
        return [], {"error": "templates 中没有可解码的图片"}
    score = round(max(0.0, min(1.0, (best_score + 1.0) / 2.0)), 4)
    shape = {
        "label": best_label,
        "shapeType": "rectangle",
        "points": [[0.0, 0.0], [float(img.width), 0.0], [float(img.width), float(img.height)], [0.0, float(img.height)]],
        "score": score,
        "groupId": None,
        "description": "",
    }
    return [shape], {"label": best_label, "score": score}


BUILTIN_TEST_MARKER = "_test"


def is_builtin_test_request(request: dict[str, Any]) -> bool:
    """请求 description 中含 _test 时走内建测试用例，不依赖真实图像内容与模型。"""
    description = request.get("description")
    return isinstance(description, str) and BUILTIN_TEST_MARKER in description.lower()


def _rotate_point(x: float, y: float, angle: float) -> tuple[float, float]:
    cos_value = math.cos(angle)
    sin_value = math.sin(angle)
    return x * cos_value - y * sin_value, x * sin_value + y * cos_value


def _random_rotated_box(width: int, height: int, rng: random.Random) -> list[list[float]]:
    box_width = rng.uniform(0.12, 0.35) * width
    box_height = rng.uniform(0.12, 0.35) * height
    center_x = rng.uniform(box_width / 2.0, max(box_width / 2.0, width - box_width / 2.0))
    center_y = rng.uniform(box_height / 2.0, max(box_height / 2.0, height - box_height / 2.0))
    angle = rng.uniform(-math.pi / 6.0, math.pi / 6.0)
    locals_ = [
        (-box_width / 2.0, -box_height / 2.0),
        (box_width / 2.0, -box_height / 2.0),
        (box_width / 2.0, box_height / 2.0),
        (-box_width / 2.0, box_height / 2.0),
    ]
    points: list[list[float]] = []
    for lx, ly in locals_:
        rx, ry = _rotate_point(lx, ly, angle)
        px = min(max(center_x + rx, 0.0), float(width - 1))
        py = min(max(center_y + ry, 0.0), float(height - 1))
        points.append([round(px, 2), round(py, 2)])
    return points


def _random_polygon(width: int, height: int, rng: random.Random) -> list[list[float]]:
    center_x = rng.uniform(0.25, 0.75) * width
    center_y = rng.uniform(0.25, 0.75) * height
    base_radius = rng.uniform(0.10, 0.22) * min(width, height)
    count = rng.randint(5, 8)
    start_angle = rng.uniform(0.0, math.pi * 2.0)
    points: list[list[float]] = []
    for index in range(count):
        angle = start_angle + math.pi * 2.0 * index / float(count)
        radius = base_radius * rng.uniform(0.6, 1.4)
        px = min(max(center_x + radius * math.cos(angle), 0.0), float(width - 1))
        py = min(max(center_y + radius * math.sin(angle), 0.0), float(height - 1))
        points.append([round(px, 2), round(py, 2)])
    return points


def _builtin_test_shapes(task: str, request: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    """内建测试用例：classify/locate 返回随机旋转矩形，segment 返回随机多边形。"""
    rng = random.Random()
    label = str(request.get("label") or request.get("prompt") or task + "_test")
    shapes: list[dict[str, Any]] = []

    if task == "segment":
        count = rng.randint(1, 2)
        for index in range(count):
            shapes.append({
                "label": label if count == 1 else f"{label}_{index + 1}",
                "shapeType": "polygon",
                "shape_type": "polygon",
                "points": _random_polygon(width, height, rng),
                "score": round(rng.uniform(0.80, 0.99), 4),
                "groupId": None,
                "description": "",
            })
        return shapes

    count = 1 if task == "classify" else rng.randint(1, 4)
    for index in range(count):
        shapes.append({
            "label": label if count == 1 else f"{label}_{index + 1}",
            "shapeType": "rotation",
            "shape_type": "rotation",
            "points": _random_rotated_box(width, height, rng),
            "score": round(rng.uniform(0.75, 0.99), 4),
            "groupId": None,
            "description": "",
        })
    return shapes


def _annotate(img: Image.Image, shapes: list[dict[str, Any]]) -> bytes:
    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    for shape in shapes:
        points = shape.get("points") or []
        if len(points) < 2:
            continue
        flat = [(float(p[0]), float(p[1])) for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
        if len(flat) >= 3:
            draw.line(flat + [flat[0]], fill=(255, 40, 40), width=2)
        else:
            draw.rectangle([flat[0], flat[-1]], outline=(255, 40, 40), width=2)
        label = str(shape.get("label") or "")
        if label:
            draw.text((flat[0][0] + 3, flat[0][1] + 3), label, fill=(255, 255, 0))
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def run_inference(task: str, request: dict[str, Any], default_return_image: bool = False) -> dict[str, Any]:
    started = time.time()
    image_hash = str(request.get("imageHash") or request.get("image_hash") or "")
    version = str(request.get("clientVersion") or __version__)
    flags: dict[str, Any] = {
        "task": task,
        "engine": "classical",
        "isResponse": True,
        "version": __version__,
        "elapsedMs": 0,
    }
    shapes: list[dict[str, Any]] = []
    status = "ok"
    error = ""

    img = decode_request_image(request)
    if is_builtin_test_request(request) and task in {"segment", "classify", "locate"}:
        # 内建测试用例：description 含 _test，直接返回随机标注，不要求可解码图像。
        width = img.width if img is not None else max(1, int(request.get("imageWidth") or 640))
        height = img.height if img is not None else max(1, int(request.get("imageHeight") or 480))
        shapes = _builtin_test_shapes(task, request, width, height)
        flags["engine"] = "builtin-test"
        flags["isTest"] = True
        flags["imageWidth"] = width
        flags["imageHeight"] = height
    elif img is None:
        status = "failed"
        error = "缺少可解码的 imageData（Base64）"
        flags["error"] = error
    else:
        flags["imageWidth"] = img.width
        flags["imageHeight"] = img.height
        try:
            if task == "classify":
                shapes, extra = run_classify(img, request)
                if extra.get("error"):
                    status = "failed"
                    error = extra["error"]
                    flags.update(extra)
                else:
                    flags.update(extra)
            elif task == "locate":
                label = str(request.get("label") or request.get("prompt") or "object")
                regions = request.get("regions")
                if isinstance(regions, list) and regions:
                    shapes = [s for s in regions if isinstance(s, dict)]
                else:
                    shapes = _boxes_shapes(img, request, label)
            elif task == "segment":
                label = str(request.get("label") or "segment")
                shapes = _boxes_shapes(img, request, label)
            else:
                status = "failed"
                error = f"未知任务：{task}"
                flags["error"] = error
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            error = f"推理异常：{exc}"
            flags["error"] = error

    flags["status"] = status
    flags["shapeCount"] = len(shapes)
    flags["elapsedMs"] = int((time.time() - started) * 1000)
    response: dict[str, Any] = {
        "imageHash": image_hash,
        "version": version,
        "flags": flags,
        "shapes": shapes,
    }
    if error:
        response["error"] = error
    want_image = bool(request.get("returnImageData", default_return_image))
    if want_image and img is not None:
        try:
            response["imageData"] = "data:image/png;base64," + base64.b64encode(_annotate(img, shapes)).decode("ascii")
        except Exception:
            pass
    return response
