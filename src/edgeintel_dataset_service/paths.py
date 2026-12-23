from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """只读资源目录：源码运行时为包目录，PyInstaller 运行时为 _MEIPASS。"""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


def executable_dir() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def writable_data_dir() -> Path:
    """可写数据目录：优先 exe 同级 data，失败时回退用户目录。"""
    candidates = [
        executable_dir() / "data",
        Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "EdgeIntelDatasetService",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            test = candidate / ".write_test"
            test.write_text("ok", encoding="utf-8")
            test.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir()) / "EdgeIntelDatasetService"


def static_dir() -> Path:
    return bundle_dir() / "static"


def training_web_dir() -> Path | None:
    """TrainingWeb 静态目录：PyInstaller 解包目录、exe 同级或源码工程根目录。"""
    for base in (bundle_dir(), executable_dir()):
        candidate = base / "TrainingWeb"
        if (candidate / "index.html").is_file():
            return candidate
    return None


def model_viewer_dir() -> Path | None:
    """ModelViewer 静态目录：PyInstaller 解包目录、exe 同级或源码工程根目录。"""
    for base in (bundle_dir(), executable_dir()):
        candidate = base / "ModelViewer"
        if (candidate / "index.html").is_file():
            return candidate
    return None


def sam3_model_dir() -> Path | None:
    """SAM3 Q4F16 ONNX 模型目录：PyInstaller 解包目录、exe 同级或源码工程根目录。"""
    relatives = (
        Path("pretrain_models") / "sam3_onnx" / "onnx",
        Path("models") / "sam3_onnx" / "onnx",
    )
    for base in (bundle_dir(), executable_dir()):
        for rel in relatives:
            candidate = base / rel
            if (candidate / "vision_encoder_q4f16.onnx").is_file():
                return candidate
    return None


def default_config_path() -> Path:
    return writable_data_dir() / "config.json"


def default_db_path(prefix: str = "EdgeIntelligence") -> Path:
    return writable_data_dir() / f"{prefix or 'EdgeIntelligence'}_training_dataset.db"


def default_export_root() -> Path:
    return writable_data_dir() / "exports"


def default_log_path() -> Path:
    return writable_data_dir() / "service.log"
