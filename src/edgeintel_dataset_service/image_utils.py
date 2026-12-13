from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Optional

try:
    from PIL import Image, ImageOps  # type: ignore
except Exception:  # noqa: BLE001
    Image = None  # type: ignore
    ImageOps = None  # type: ignore


EXTENSION_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".avif": "image/avif",
    ".avifs": "image/avif",
}

BROWSER_SAFE = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}
SCAN_EXTENSIONS = set(EXTENSION_MIME)

AVIF_BRANDS = {b"avif", b"avis"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SCAN_EXTENSIONS


def mime_from_path(path: Path) -> str:
    return EXTENSION_MIME.get(path.suffix.lower(), "image/jpeg")


def avif_brands(data: bytes, limit: int = 64) -> set[bytes]:
    """读取 ftyp 兼容品牌，用于区分普通 AVIF（avif）与动画 AVIF（avis）。"""
    if len(data) < 12 or data[4:8] != b"ftyp":
        return set()
    end = min(len(data), limit)
    box_size = int.from_bytes(data[0:4], "big")
    if 16 <= box_size < end:
        end = box_size  # 只在 ftyp 盒内读取，避免把后续 box 当成品牌
    brands = {data[8:12]}
    pos = 16
    while pos + 4 <= end:
        brands.add(data[pos:pos + 4])
        pos += 4
    return brands


def avif_size(data: bytes, limit: int = 4 * 1024 * 1024) -> tuple[int, int]:
    """不依赖解码器，从 ISOBMFF 的 ispe 盒读取 AVIF/动画 AVIF 的宽高。"""
    idx = data.find(b"ispe", 0, min(len(data), limit))
    if idx < 8:
        return (0, 0)
    off = idx + 4
    if off + 12 > len(data):
        return (0, 0)
    width = int.from_bytes(data[off + 4:off + 8], "big")
    height = int.from_bytes(data[off + 8:off + 12], "big")
    return (width, height) if width and height else (0, 0)


def mime_from_header(data: bytes, fallback: str = "image/jpeg") -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if avif_brands(data) & AVIF_BRANDS:
        return "image/avif"
    return fallback


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _open_image(data: bytes):
    if Image is None:
        return None
    try:
        img = Image.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return None
    try:
        # 动画 AVIF/GIF/WebP 统一取第一帧做尺寸与缩略图
        if getattr(img, "is_animated", False):
            img.seek(0)
    except Exception:  # noqa: BLE001
        pass
    return img


def _flatten_rgb(img):
    """把带透明通道的图像铺到白底上，避免转 JPEG 后出现黑边。"""
    if img.mode in ("RGB", "L"):
        return img
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.split()[-1])
        return canvas
    return img.convert("RGB")


def image_size(data: bytes) -> tuple[int, int]:
    img = _open_image(data)
    if img is not None:
        try:
            width, height = int(img.width or 0), int(img.height or 0)
            if width and height:
                return (width, height)
        finally:
            img.close()
    # Pillow 缺少 AVIF 解码能力时，退化为读取容器内的 ispe 尺寸
    if avif_brands(data) & AVIF_BRANDS:
        return avif_size(data)
    return (0, 0)


def make_thumb(data: bytes, max_edge: int = 240) -> Optional[bytes]:
    img = _open_image(data)
    if img is None:
        return None
    try:
        img = ImageOps.exif_transpose(img)
        img.thumbnail((max_edge, max_edge))
        img = _flatten_rgb(img)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=82, optimize=True)
        return out.getvalue()
    except Exception:  # noqa: BLE001
        return None
    finally:
        img.close()


def _save_jpeg(img, max_width: int, quality: int) -> bytes:
    if max_width > 0 and img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((max_width, max(1, int(img.height * ratio))), Image.LANCZOS)
    img = _flatten_rgb(img)
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality, optimize=True)
    return out.getvalue()


def ensure_storable_image(path: Path, data: bytes, mime: str, max_blob_bytes: int):
    """必要时压缩到数据库可接受尺寸，返回 (data, mime, width, height)。"""
    width, height = image_size(data)
    if len(data) <= max_blob_bytes:
        return data, mime, width, height

    img = _open_image(data)
    if img is None:
        return data, mime, width, height
    try:
        img = ImageOps.exif_transpose(img)
        for max_width in (1920, 1280, 960, 640):
            for quality in (85, 72, 60):
                candidate = _save_jpeg(img, max_width, quality)
                if len(candidate) <= max_blob_bytes:
                    width, height = image_size(candidate)
                    return candidate, "image/jpeg", width, height
        candidate = _save_jpeg(img, 480, 50)
        width, height = image_size(candidate)
        return candidate, "image/jpeg", width, height
    finally:
        img.close()


def make_display_image(data: bytes, mime: str) -> tuple[bytes, str]:
    if mime in BROWSER_SAFE and len(data) < 8 * 1024 * 1024:
        return data, mime
    img = _open_image(data)
    if img is None:
        return data, mime
    try:
        img = ImageOps.exif_transpose(img)
        if img.width > 2560:
            ratio = 2560 / float(img.width)
            img = img.resize((2560, max(1, int(img.height * ratio))), Image.LANCZOS)
        img = _flatten_rgb(img)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=88, optimize=True)
        return out.getvalue(), "image/jpeg"
    finally:
        img.close()


def animated_frame_count(data: bytes) -> int:
    """返回动画帧数；静态图或无法解码时返回 1 / 0。"""
    img = _open_image(data)
    if img is None:
        return 0
    try:
        return max(1, int(getattr(img, "n_frames", 1) or 1))
    finally:
        img.close()


def iter_animated_frames(data: bytes, max_frames: int = 0, quality: int = 88):
    """按序解码动画帧并逐帧编码为 JPEG，yield (帧序号(从 1 开始), jpeg 字节)。

    只解码到 max_frames（<=0 表示全部），避免超长序列占满内存。
    """
    img = _open_image(data)
    if img is None:
        return
    try:
        total = max(1, int(getattr(img, "n_frames", 1) or 1))
        limit = total if not max_frames or max_frames <= 0 else min(total, max_frames)
        for index in range(limit):
            img.seek(index)
            frame = _flatten_rgb(img)
            out = io.BytesIO()
            frame.save(out, format="JPEG", quality=quality, optimize=True)
            yield index + 1, out.getvalue()
    finally:
        img.close()


def resolve_camera(source_path: str, camera_names: list[str]) -> str:
    text = source_path.replace("\\", "/").lower()
    for name in camera_names or []:
        if name and name.lower() in text:
            return name
    parts = [p for p in re.split(r"[\\/]", source_path) if p]
    for part in reversed(parts):
        lowered = part.lower()
        if any(token in lowered for token in ("cam", "camera", "top", "side", "front", "back")):
            return part
    return ""
