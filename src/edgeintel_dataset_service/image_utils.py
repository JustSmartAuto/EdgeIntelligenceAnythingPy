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
}

BROWSER_SAFE = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"}
SCAN_EXTENSIONS = set(EXTENSION_MIME)


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SCAN_EXTENSIONS


def mime_from_path(path: Path) -> str:
    return EXTENSION_MIME.get(path.suffix.lower(), "image/jpeg")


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
    if data[4:8] == b"ftypavif" or data[4:12] == b"ftypavis":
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
        return Image.open(io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return None


def image_size(data: bytes) -> tuple[int, int]:
    img = _open_image(data)
    if img is None:
        return (0, 0)
    try:
        return (int(img.width or 0), int(img.height or 0))
    finally:
        img.close()


def make_thumb(data: bytes, max_edge: int = 240) -> Optional[bytes]:
    img = _open_image(data)
    if img is None:
        return None
    try:
        img = ImageOps.exif_transpose(img)
        img.thumbnail((max_edge, max_edge))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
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
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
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
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=88, optimize=True)
        return out.getvalue(), "image/jpeg"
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
