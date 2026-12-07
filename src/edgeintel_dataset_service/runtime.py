from __future__ import annotations

import platform
import sys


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
