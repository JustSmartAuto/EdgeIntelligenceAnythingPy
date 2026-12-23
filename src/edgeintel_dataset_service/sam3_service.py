from __future__ import annotations

import base64
import io
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .paths import sam3_model_dir

INPUT_SIZE = 1008
MODEL_FILES = (
    "vision_encoder_q4f16.onnx",
    "vision_encoder_q4f16.onnx_data",
    "prompt_encoder_mask_decoder_q4f16.onnx",
    "prompt_encoder_mask_decoder_q4f16.onnx_data",
)
MAX_IMAGES = 4
MAX_EMBEDDINGS = 3
MAX_RESULTS = 4
MAX_UPLOAD_BYTES = 96 * 1024 * 1024
POLYGON_MAX_EDGE = 1600
OVERLAY_PREVIEW_EDGE = 1600


def _resize_bilinear(source: np.ndarray, width: int, height: int) -> np.ndarray:
    """双线性缩放到目标尺寸，语义与 WPF 工具中的 ResizeBilinear 一致。"""
    source_height, source_width = source.shape[-2], source.shape[-1]
    scale_x = source_width / float(width)
    scale_y = source_height / float(height)
    ys = (np.arange(height, dtype=np.float32) + 0.5) * scale_y - 0.5
    xs = (np.arange(width, dtype=np.float32) + 0.5) * scale_x - 0.5
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0).astype(np.float32)
    fx = (xs - x0).astype(np.float32)
    y1 = np.clip(y0 + 1, 0, source_height - 1)
    x1 = np.clip(x0 + 1, 0, source_width - 1)
    y0 = np.clip(y0, 0, source_height - 1)
    x0 = np.clip(x0, 0, source_width - 1)
    top = source[..., y0, :][..., x0] * (1 - fx) + source[..., y0, :][..., x1] * fx
    bottom = source[..., y1, :][..., x0] * (1 - fx) + source[..., y1, :][..., x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def _preprocess(frame: Image.Image) -> np.ndarray:
    resized = frame.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    data = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    return np.ascontiguousarray(data.transpose(2, 0, 1)[None, ...])


def _overlay_rgba(frame: Image.Image, mask: np.ndarray) -> Image.Image:
    height, width = mask.shape
    edge = np.zeros_like(mask, dtype=bool)
    edge[1:, :] |= mask[1:, :] & ~mask[:-1, :]
    edge[:-1, :] |= mask[:-1, :] & ~mask[1:, :]
    edge[:, 1:] |= mask[:, 1:] & ~mask[:, :-1]
    edge[:, :-1] |= mask[:, :-1] & ~mask[:, 1:]
    edge[0, :] = mask[0, :]
    edge[-1, :] = mask[-1, :]
    edge[:, 0] = mask[:, 0]
    edge[:, -1] = mask[:, -1]
    color = np.array([176, 125, 43], dtype=np.float32)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    # 按行分块，避免 4K/9K 原图导出时同时保留多份 float32 大数组
    for top in range(0, height, 512):
        bottom = min(height, top + 512)
        band = np.asarray(frame.crop((0, top, width, bottom)), dtype=np.float32)
        band_mask = mask[top:bottom]
        band_edge = edge[top:bottom]
        out = rgba[top:bottom]
        blended = band * 0.52 + color * 0.48
        out[band_mask, :3] = np.clip(blended[band_mask], 0, 255).astype(np.uint8)
        out[band_mask, 3] = 255
        out[band_edge, :3] = color.astype(np.uint8)
        out[band_edge, 3] = 255
    return Image.fromarray(rgba, mode="RGBA")


def _encode_png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()


def _encode_avif(image: Image.Image, lossless: bool) -> bytes:
    out = io.BytesIO()
    try:
        image.convert("RGB").save(out, format="AVIF", quality=100 if lossless else 92)
    except Exception:  # noqa: BLE001 - 缺 AVIF 编码器时退回 PNG
        return b""
    return out.getvalue()


# 行进方块边表：按 2×2 单元掩码连接边中点。
_EDGE_TABLE: tuple[tuple[tuple[int, int], ...], ...] = (
    (),
    ((3, 0),),
    ((0, 1),),
    ((3, 1),),
    ((1, 2),),
    ((3, 2), (0, 1)),
    ((0, 2),),
    ((3, 2),),
    ((2, 3),),
    ((0, 2),),
    ((0, 1), (2, 3)),
    ((1, 2),),
    ((1, 3),),
    ((0, 1),),
    ((3, 0),),
    (),
)


def _build_segments(mask: np.ndarray) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask.astype(np.uint8)
    codes = (
        padded[:-1, :-1].astype(np.uint8)
        | (padded[:-1, 1:].astype(np.uint8) << 1)
        | (padded[1:, 1:].astype(np.uint8) << 2)
        | (padded[1:, :-1].astype(np.uint8) << 3)
    )
    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for code in range(1, 15):
        pairs = _EDGE_TABLE[code]
        if not pairs:
            continue
        ys, xs = np.nonzero(codes == code)
        for y, x in zip(ys.tolist(), xs.tolist()):
            cell_x = x - 1
            cell_y = y - 1
            edges = (
                (2 * cell_x + 1, 2 * cell_y),
                (2 * cell_x + 2, 2 * cell_y + 1),
                (2 * cell_x + 1, 2 * cell_y + 2),
                (2 * cell_x, 2 * cell_y + 1),
            )
            for start, end in pairs:
                segments.append((edges[start], edges[end]))
    return segments


def _polygon_area(points: list[tuple[float, float]]) -> float:
    total = 0.0
    for index, point in enumerate(points):
        nxt = points[(index + 1) % len(points)]
        total += point[0] * nxt[1] - nxt[0] * point[1]
    return abs(total) / 2.0


def _point_segment_distance(point, start, end) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if dx == 0 and dy == 0:
        return float(np.hypot(point[0] - start[0], point[1] - start[1]))
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    x = start[0] + t * dx
    y = start[1] + t * dy
    return float(np.hypot(point[0] - x, point[1] - y))


def _rdp(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    if len(points) < 3:
        return points
    maximum = 0.0
    index = 0
    for i in range(1, len(points) - 1):
        distance = _point_segment_distance(points[i], points[0], points[-1])
        if distance > maximum:
            maximum = distance
            index = i
    if maximum > epsilon:
        left = _rdp(points[: index + 1], epsilon)
        right = _rdp(points[index:], epsilon)
        return left[:-1] + right
    return [points[0], points[-1]]


def _simplify_closed(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    if len(points) <= 4:
        return points
    if len(points) > 2000:
        step = (len(points) + 1999) // 2000
        points = points[::step]
    farthest = 1
    distance = -1.0
    for i in range(1, len(points)):
        current = float(np.hypot(points[i][0] - points[0][0], points[i][1] - points[0][1]))
        if current > distance:
            distance = current
            farthest = i
    first = _rdp(points[: farthest + 1], epsilon)
    second = _rdp(points[farthest:] + [points[0]], epsilon)
    return first[:-1] + second[:-1]


def _extract_polygons(mask: np.ndarray) -> list[list[list[float]]]:
    height, width = mask.shape
    scale = min(1.0, POLYGON_MAX_EDGE / float(max(width, height)))
    if scale < 1.0:
        small_w = max(1, int(round(width * scale)))
        small_h = max(1, int(round(height * scale)))
        small = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize((small_w, small_h), Image.NEAREST)
        ) > 127
    else:
        small = mask
        small_w, small_h = width, height

    segments = _build_segments(small)
    if not segments:
        return []
    adjacency: dict[tuple[int, int], list[int]] = {}
    for index, (start, end) in enumerate(segments):
        adjacency.setdefault(start, []).append(index)
        adjacency.setdefault(end, []).append(index)

    used = [False] * len(segments)
    epsilon = max(1.0, min(small_w, small_h) * 0.002)
    min_area = max(16.0, small_w * small_h * 0.0002)
    polygons: list[tuple[float, list[list[float]]]] = []
    for start_index, segment in enumerate(segments):
        if used[start_index]:
            continue
        used[start_index] = True
        start = segment[0]
        current = segment[1]
        loop = [start, current]
        while current != start:
            next_index = -1
            for candidate in adjacency.get(current, ()):
                if not used[candidate]:
                    next_index = candidate
                    break
            if next_index < 0:
                break
            used[next_index] = True
            a, b = segments[next_index]
            current = b if a == current else a
            loop.append(current)
        if current != start or len(loop) < 4:
            continue
        points = [
            (
                max(0.0, min(float(small_w), x / 2.0)),
                max(0.0, min(float(small_h), y / 2.0)),
            )
            for x, y in loop
        ]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        simplified = _simplify_closed(points, epsilon)
        area = _polygon_area(simplified)
        if area < min_area or len(simplified) < 3:
            continue
        factor_x = width / float(small_w)
        factor_y = height / float(small_h)
        polygons.append((area * factor_x * factor_y, [
            [round(x * factor_x, 3), round(y * factor_y, 3)] for x, y in simplified
        ]))
    polygons.sort(key=lambda item: item[0], reverse=True)
    return [points for _, points in polygons]


class Sam3Engine:
    """懒加载的 SAM3 Q4F16 ONNX 编码器与提示解码器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._encoder = None
        self._decoder = None
        self._error = ""
        self._loaded_at = ""

    def _load(self):
        if self._encoder is not None and self._decoder is not None:
            return
        root = sam3_model_dir()
        if root is None:
            raise RuntimeError("未找到 SAM3 ONNX 模型，请把 Q4F16 权重放到 pretrain_models/sam3_onnx/onnx/")
        missing = [name for name in MODEL_FILES if not (root / name).is_file()]
        if missing:
            raise RuntimeError("SAM3 模型文件不完整：" + "、".join(missing))
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        self._encoder = ort.InferenceSession(
            str(root / MODEL_FILES[0]), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._decoder = ort.InferenceSession(
            str(root / MODEL_FILES[2]), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._loaded_at = time.strftime("%Y-%m-%d %H:%M:%S")
        self._error = ""

    def status(self) -> dict[str, Any]:
        root = sam3_model_dir()
        return {
            "available": root is not None,
            "loaded": self._encoder is not None and self._decoder is not None,
            "loadedAt": self._loaded_at,
            "modelDir": str(root) if root else "",
            "error": self._error,
        }

    def encode(self, frame: Image.Image) -> tuple[dict[str, np.ndarray], float]:
        with self._lock:
            self._load()
            started = time.time()
            outputs = self._encoder.run(None, {"pixel_values": _preprocess(frame)})
            elapsed = (time.time() - started) * 1000
            names = [item.name for item in self._encoder.get_outputs()]
            return {name: np.asarray(value) for name, value in zip(names, outputs)}, elapsed

    def decode(
        self,
        embedding: dict[str, np.ndarray],
        points: list[dict[str, Any]],
        box: dict[str, float] | None,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray, int, float]:
        with self._lock:
            self._load()
            point_data = np.zeros((1, 1, max(1, len(points)), 2), dtype=np.float32)
            label_data = np.zeros((1, 1, max(1, len(points))), dtype=np.int64)
            for index, point in enumerate(points):
                point_data[0, 0, index, 0] = float(point["x"]) * INPUT_SIZE / width
                point_data[0, 0, index, 1] = float(point["y"]) * INPUT_SIZE / height
                label_data[0, 0, index] = int(point.get("label", 1))
            if box:
                box_data = np.array([[
                    float(box["x1"]) * INPUT_SIZE / width,
                    float(box["y1"]) * INPUT_SIZE / height,
                    float(box["x2"]) * INPUT_SIZE / width,
                    float(box["y2"]) * INPUT_SIZE / height,
                ]], dtype=np.float32)[None, ...]
            else:
                box_data = np.zeros((1, 0, 4), dtype=np.float32)
            feeds = {
                "input_points": point_data,
                "input_labels": label_data,
                "input_boxes": box_data,
                **embedding,
            }
            started = time.time()
            outputs = self._decoder.run(None, feeds)
            elapsed = (time.time() - started) * 1000
            names = [item.name for item in self._decoder.get_outputs()]
            result = {name: np.asarray(value) for name, value in zip(names, outputs)}
            scores = np.asarray(result["iou_scores"]).reshape(-1)
            masks = np.asarray(result["pred_masks"])
            mask_h, mask_w = masks.shape[-2], masks.shape[-1]
            masks = masks.reshape(-1, mask_h, mask_w)
            best = int(np.argmax(scores)) if scores.size else 0
            selected = _resize_bilinear(masks[best], INPUT_SIZE, INPUT_SIZE)
            selected = _resize_bilinear(selected, width, height)
            return scores, selected > 0.0, best, elapsed


class Sam3Service:
    """SAM3 图片会话、嵌入缓存、分割结果与导出。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._images: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._embeddings: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._results: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self.engine = Sam3Engine()

    def status(self) -> dict[str, Any]:
        status = self.engine.status()
        status["images"] = len(self._images)
        status["cachedEmbeddings"] = len(self._embeddings)
        return status

    def add_image(self, data: bytes) -> dict[str, Any]:
        if not data:
            raise ValueError("缺少图片数据")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("图片超过 96 MB 上限")
        image = Image.open(io.BytesIO(data))
        frames = max(1, int(getattr(image, "n_frames", 1) or 1))
        image.seek(0)
        if frames == 1:
            image = ImageOps.exif_transpose(image)
        width, height = image.size
        image.close()
        image_id = uuid.uuid4().hex[:16]
        with self._lock:
            self._images[image_id] = {
                "id": image_id,
                "data": data,
                "frames": frames,
                "width": int(width),
                "height": int(height),
                "created": time.time(),
            }
            while len(self._images) > MAX_IMAGES:
                evicted, _ = self._images.popitem(last=False)
                self._drop_image_cache(evicted)
        return {
            "id": image_id,
            "frameCount": frames,
            "width": int(width),
            "height": int(height),
        }

    def remove_image(self, image_id: str) -> bool:
        with self._lock:
            existed = self._images.pop(image_id, None) is not None
            self._drop_image_cache(image_id)
            return existed

    def _drop_image_cache(self, image_id: str) -> None:
        for key in [key for key in self._embeddings if key[0] == image_id]:
            self._embeddings.pop(key, None)
        for key in [key for key in self._results if key[0] == image_id]:
            self._results.pop(key, None)

    def _entry(self, image_id: str) -> dict[str, Any]:
        entry = self._images.get(image_id)
        if entry is None:
            raise KeyError("图片会话不存在或已过期")
        return entry

    def _frame(self, entry: dict[str, Any], index: int) -> Image.Image:
        image = Image.open(io.BytesIO(entry["data"]))
        total = max(1, int(getattr(image, "n_frames", 1) or 1))
        if index < 0 or index >= total:
            image.close()
            raise IndexError(f"帧序号越界：{index + 1}/{total}")
        image.seek(index)
        if total == 1:
            image = ImageOps.exif_transpose(image)
        rgb = image.convert("RGB")
        image.close()
        return rgb

    def frame_jpeg(self, image_id: str, index: int, max_edge: int = 0) -> bytes:
        with self._lock:
            entry = self._entry(image_id)
        frame = self._frame(entry, index)
        if max_edge and max(frame.size) > max_edge:
            frame.thumbnail((max_edge, max_edge), Image.LANCZOS)
        out = io.BytesIO()
        frame.save(out, format="JPEG", quality=92, optimize=True)
        return out.getvalue()

    def _embedding(self, entry: dict[str, Any], frame_index: int, frame: Image.Image):
        key = (entry["id"], frame_index)
        with self._lock:
            cached = self._embeddings.get(key)
            if cached is not None:
                self._embeddings.move_to_end(key)
                return cached, 0.0
        embedding, elapsed = self.engine.encode(frame)
        with self._lock:
            self._embeddings[key] = {"embedding": embedding}
            while len(self._embeddings) > MAX_EMBEDDINGS:
                self._embeddings.popitem(last=False)
        return {"embedding": embedding}, elapsed

    def segment(
        self,
        image_id: str,
        frame_index: int,
        points: list[dict[str, Any]],
        box: dict[str, float] | None,
    ) -> dict[str, Any]:
        with self._lock:
            entry = self._entry(image_id)
        frame = self._frame(entry, frame_index)
        width, height = frame.size
        clean_points = []
        for point in points or []:
            try:
                clean_points.append({
                    "x": max(0.0, min(float(width), float(point["x"]))),
                    "y": max(0.0, min(float(height), float(point["y"]))),
                    "label": 0 if int(point.get("label", 1)) == 0 else 1,
                })
            except (KeyError, TypeError, ValueError):
                continue
        clean_box = None
        if box:
            try:
                x1 = max(0.0, min(float(width), float(box["x1"])))
                y1 = max(0.0, min(float(height), float(box["y1"])))
                x2 = max(0.0, min(float(width), float(box["x2"])))
                y2 = max(0.0, min(float(height), float(box["y2"])))
                if x2 - x1 >= 3 and y2 - y1 >= 3:
                    clean_box = {"x1": min(x1, x2), "y1": min(y1, y2), "x2": max(x1, x2), "y2": max(y1, y2)}
            except (KeyError, TypeError, ValueError):
                clean_box = None
        if not clean_points and clean_box is None:
            raise ValueError("请先添加至少一个点或框选提示")

        cached, encode_ms = self._embedding(entry, frame_index, frame)
        scores, mask, best, decode_ms = self.engine.decode(
            cached["embedding"], clean_points, clean_box, width, height
        )
        polygons = _extract_polygons(mask)

        preview = frame.copy()
        preview.thumbnail((OVERLAY_PREVIEW_EDGE, OVERLAY_PREVIEW_EDGE), Image.LANCZOS)
        preview_mask = np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(preview.size, Image.NEAREST)
        ) > 127
        overlay = _overlay_rgba(preview, preview_mask)
        overlay_b64 = base64.b64encode(_encode_png(overlay)).decode("ascii")
        foreground = int(mask.sum())

        key = (image_id, frame_index)
        with self._lock:
            self._results[key] = {
                "mask": mask,
                "scores": [float(value) for value in scores.tolist()],
                "best": best,
                "width": width,
                "height": height,
                "polygons": polygons,
                "created": time.time(),
            }
            self._results.move_to_end(key)
            while len(self._results) > MAX_RESULTS:
                self._results.popitem(last=False)

        return {
            "imageId": image_id,
            "frameIndex": frame_index,
            "width": width,
            "height": height,
            "scores": [round(float(value), 6) for value in scores.tolist()],
            "bestIndex": best,
            "foregroundRatio": round(foreground / float(max(1, width * height)), 6),
            "polygons": polygons,
            "overlayPng": overlay_b64,
            "encodeMs": round(encode_ms),
            "decodeMs": round(decode_ms),
        }

    def _result(self, image_id: str, frame_index: int) -> dict[str, Any]:
        with self._lock:
            result = self._results.get((image_id, frame_index))
            if result is None:
                raise KeyError("该帧还没有分割结果，请先执行分割")
            return result

    def result_png(self, image_id: str, frame_index: int, kind: str) -> bytes:
        result = self._result(image_id, frame_index)
        if kind == "mask":
            image = Image.fromarray(result["mask"].astype(np.uint8) * 255, mode="L")
            return _encode_png(image)
        with self._lock:
            entry = self._entry(image_id)
        frame = self._frame(entry, frame_index)
        return _encode_png(_overlay_rgba(frame, result["mask"]))

    def export_json(self, image_id: str, frame_index: int, kind: str) -> dict[str, Any]:
        result = self._result(image_id, frame_index)
        with self._lock:
            entry = self._entry(image_id)
        frame = self._frame(entry, frame_index)
        if kind == "mask":
            image = Image.fromarray(result["mask"].astype(np.uint8) * 255, mode="L").convert("RGB")
        else:
            image = _overlay_rgba(frame, result["mask"]).convert("RGB")
        avif = _encode_avif(image, kind == "mask")
        image_format = "avif"
        if not avif:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG", optimize=True)
            avif = buffer.getvalue()
            image_format = "png"
        score = result["scores"][result["best"]] if result["scores"] else None
        shapes = []
        for index, points in enumerate(result["polygons"]):
            shapes.append({
                "label": "sam3" if len(result["polygons"]) == 1 else f"sam3_{index + 1}",
                "score": round(float(score), 6) if score is not None else None,
                "points": points,
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "polygon",
                "flags": {"tool": "segment"},
                "attributes": {"tool": "segment", "source": "Sam3OnnxWorkbench"},
                "kie_linking": [],
                "direction": 0,
            })
        return {
            "version": "3.2.1",
            "flags": {
                "classify": "",
                "dataset": "",
                "tool_version": "1.1",
                "result": kind,
                "image_format": image_format,
                "frame_index": frame_index,
            },
            "shapes": shapes,
            "imagePath": "",
            "imageData": base64.b64encode(avif).decode("ascii"),
            "imageHeight": result["height"],
            "imageWidth": result["width"],
        }


_SERVICE: Sam3Service | None = None
_SERVICE_LOCK = threading.Lock()


def get_sam3_service() -> Sam3Service:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = Sam3Service()
        return _SERVICE
