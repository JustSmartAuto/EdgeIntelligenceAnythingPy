from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

from .paths import bundle_dir, executable_dir, is_frozen


def torch_info() -> dict[str, object]:
    info: dict[str, object] = {"available": False, "version": None, "cudaAvailable": False, "cudaVersion": None}
    try:
        import torch  # type: ignore

        info["available"] = True
        info["version"] = getattr(torch, "__version__", None)
        info["cudaAvailable"] = bool(getattr(torch.cuda, "is_available", lambda: False)())
        info["cudaVersion"] = getattr(torch.version, "cuda", None)
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
    return info


def environment_info() -> dict[str, object]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "torch": torch_info(),
    }


def _empty_build_info() -> dict[str, object]:
    return {
        "available": False,
        "source": not is_frozen(),
        "builtAt": "",
        "version": "",
        "commit": "",
        "commitFull": "",
        "branch": "",
        "dirty": False,
    }


def _read_build_hash() -> dict[str, object] | None:
    """读取打包时生成的 build_hash.json（解包目录、exe 同级、源码工程根目录）。"""
    candidates = [bundle_dir() / "build_hash.json", executable_dir() / "build_hash.json"]
    if not is_frozen():
        candidates.append(Path(__file__).resolve().parents[2] / "build_hash.json")
    for path in candidates:
        try:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def _git_field(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except Exception:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _normalize_build(data: dict[str, object], source: bool) -> dict[str, object]:
    return {
        "available": True,
        "source": source,
        "builtAt": str(data.get("builtAt") or ""),
        "version": str(data.get("version") or ""),
        "commit": str(data.get("commit") or ""),
        "commitFull": str(data.get("commitFull") or ""),
        "branch": str(data.get("branch") or ""),
        "dirty": bool(data.get("dirty")),
    }


def build_info() -> dict[str, object]:
    """构建信息：打包运行时读 build_hash.json，源码运行时优先读取当前 git 状态。"""
    if is_frozen():
        data = _read_build_hash()
        return _normalize_build(data, False) if data else _empty_build_info()

    root = Path(__file__).resolve().parents[2]
    commit = _git_field(root, "rev-parse", "HEAD")
    if commit:
        return _normalize_build(
            {
                "version": "",
                "commit": commit[:12],
                "commitFull": commit,
                "branch": _git_field(root, "rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(_git_field(root, "status", "--porcelain")),
            },
            True,
        )

    data = _read_build_hash()
    return _normalize_build(data, True) if data else _empty_build_info()
