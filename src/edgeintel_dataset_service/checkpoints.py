"""训练断点（checkpoint）持久化管理。

镜像 SpaceManager 的存储模式，把 TrainingWeb 浏览器端训练的模型权重、
优化器状态、训练历史与配置快照落到 ``data/checkpoints/{run_id}/``，供刷新
页面 / 重启 EXE 后从最近一个 epoch 恢复训练。

目录结构::

    data/checkpoints/{run_id}/
        manifest.json    # 元信息 + 配置快照 + history + 数据指纹 + modelTopology/weightsSpecs
        weights.bin      # model.save 的 weightData（二进制）
        optimizer.json   # 优化器权重序列化结果（可能为空对象）
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .app_log import log_warning
from .paths import writable_data_dir

_RUN_ID_RE = re.compile(r"^[a-z0-9_-]+$")
_VALID_STATUSES = {"training", "paused", "done", "failed"}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _safe_run_id(run_id: Any) -> str:
    text = str(run_id or "").strip()
    if not text or not _RUN_ID_RE.match(text):
        raise ValueError(f"非法的 runId：{run_id!r}")
    return text


def _replace_with_retry(tmp: Path, path: Path) -> None:
    # Windows 杀毒软件或索引器可能短暂占用目标文件，使 os.replace 抛出 WinError 5。
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (2**attempt))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    _replace_with_retry(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace_with_retry(tmp, path)


class CheckpointManager:
    def __init__(self, root: Path | None = None):
        self.root = (root or (writable_data_dir() / "checkpoints")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------- 内部工具 -------------

    def _run_dir(self, run_id: str) -> Path:
        safe = _safe_run_id(run_id)
        target = (self.root / safe).resolve()
        try:
            target.relative_to(self.root.resolve())
        except ValueError as exc:
            raise ValueError(f"非法的 runId：{run_id!r}") from exc
        return target

    @staticmethod
    def _read_manifest(run_dir: Path) -> dict[str, Any] | None:
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception as exc:  # noqa: BLE001
            log_warning(f"Checkpoint manifest 读取失败：{run_dir.name}：{exc}")
        return None

    @staticmethod
    def _summary(manifest: dict[str, Any]) -> dict[str, Any]:
        config = manifest.get("config") or {}
        fp = manifest.get("dataFingerprint") or {}
        history = manifest.get("history") or []
        return {
            "runId": manifest.get("runId"),
            "task": manifest.get("task"),
            "arch": manifest.get("arch"),
            "detArch": manifest.get("detArch"),
            "segArch": manifest.get("segArch"),
            "status": manifest.get("status") or "training",
            "startEpoch": manifest.get("startEpoch") or 0,
            "epochs": config.get("epochs"),
            "historyLength": len(history) if isinstance(history, list) else 0,
            "inputSize": manifest.get("inputSize"),
            "classes": manifest.get("classes") or [],
            "dataFingerprint": {
                "sampleCount": fp.get("sampleCount"),
                "classes": fp.get("classes") or [],
                "fileNamesHash": fp.get("fileNamesHash"),
                "split": fp.get("split"),
            },
            "backend": manifest.get("backend"),
            "tfjsVersion": manifest.get("tfjsVersion"),
            "createdAt": manifest.get("createdAt"),
            "updatedAt": manifest.get("updatedAt"),
            "hasTopology": isinstance(manifest.get("modelTopology"), dict),
            "hasWeights": bool(manifest.get("weightsSpecs")),
        }

    # ------------- 查询 -------------

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            result: list[dict[str, Any]] = []
            if not self.root.is_dir():
                return result
            for child in sorted(self.root.iterdir()):
                if not child.is_dir():
                    continue
                manifest = self._read_manifest(child)
                if manifest is None:
                    continue
                try:
                    result.append(self._summary(manifest))
                except Exception as exc:  # noqa: BLE001
                    log_warning(f"Checkpoint 摘要生成失败：{child.name}：{exc}")
            return result

    def get(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            run_dir = self._run_dir(run_id)
            manifest = self._read_manifest(run_dir)
            if manifest is None:
                return None
            weights_path = run_dir / "weights.bin"
            weights_b64 = ""
            if weights_path.is_file():
                try:
                    weights_b64 = base64.b64encode(weights_path.read_bytes()).decode("ascii")
                except Exception as exc:  # noqa: BLE001
                    log_warning(f"Checkpoint 权重读取失败：{run_id}：{exc}")
            optimizer: dict[str, Any] = {}
            opt_path = run_dir / "optimizer.json"
            if opt_path.is_file():
                try:
                    data = json.loads(opt_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        optimizer = data
                except Exception as exc:  # noqa: BLE001
                    log_warning(f"Checkpoint optimizer 读取失败：{run_id}：{exc}")
            return {
                "runId": manifest.get("runId") or run_id,
                "manifest": manifest,
                "weightsBase64": weights_b64,
                "optimizer": optimizer,
            }

    def manifest(self, run_id: str) -> dict[str, Any] | None:
        """只读取 manifest（不加载权重），供模型结构查看器合成 model.json。"""
        with self._lock:
            return self._read_manifest(self._run_dir(run_id))

    def artifact(self, run_id: str, name: str) -> bytes | None:
        """读取断点目录内的原始产物（白名单），避免整份权重转 Base64。"""
        if name not in {"weights.bin", "manifest.json", "optimizer.json"}:
            raise ValueError(f"不支持的断点文件：{name}")
        with self._lock:
            path = self._run_dir(run_id) / name
            return path.read_bytes() if path.is_file() else None

    # ------------- 写入 -------------

    def save(self, run_id: str, body: dict[str, Any]) -> dict[str, Any]:
        body = body or {}
        safe_id = _safe_run_id(run_id or body.get("runId"))
        with self._lock:
            run_dir = self._run_dir(safe_id)
            run_dir.mkdir(parents=True, exist_ok=True)

            # 权重二进制
            weights_b64 = body.get("weightsBase64")
            if isinstance(weights_b64, str) and weights_b64.strip():
                try:
                    raw = base64.b64decode(weights_b64, validate=False)
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(f"weightsBase64 不是合法 Base64：{exc}") from exc
                if len(raw) < 4:
                    raise ValueError("weightsBase64 解码后为空或过小")
                _atomic_write_bytes(run_dir / "weights.bin", raw)

            # 优化器状态
            optimizer = body.get("optimizer")
            if isinstance(optimizer, dict):
                _atomic_write_text(
                    run_dir / "optimizer.json",
                    json.dumps(optimizer, ensure_ascii=False, separators=(",", ":")),
                )

            # manifest
            manifest = body.get("manifest")
            if not isinstance(manifest, dict):
                manifest = {}
            manifest = dict(manifest)
            manifest["runId"] = safe_id
            status = str(body.get("status") or manifest.get("status") or "training")
            if status not in _VALID_STATUSES:
                status = "training"
            manifest["status"] = status
            now = _now_iso()
            if not manifest.get("createdAt"):
                manifest["createdAt"] = now
            manifest["updatedAt"] = body.get("updatedAt") or now
            _atomic_write_text(
                run_dir / "manifest.json",
                json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
            )
            return self._summary(manifest)

    def set_status(self, run_id: str, status: str) -> dict[str, Any] | None:
        safe_status = str(status or "training")
        if safe_status not in _VALID_STATUSES:
            safe_status = "training"
        with self._lock:
            run_dir = self._run_dir(run_id)
            manifest = self._read_manifest(run_dir)
            if manifest is None:
                return None
            manifest["status"] = safe_status
            manifest["updatedAt"] = _now_iso()
            _atomic_write_text(
                run_dir / "manifest.json",
                json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
            )
            return self._summary(manifest)

    # ------------- 删除 -------------

    def delete(self, run_id: str) -> None:
        with self._lock:
            run_dir = self._run_dir(run_id)
            if not run_dir.exists():
                raise ValueError(f"Checkpoint 不存在：{run_id}")
            shutil.rmtree(run_dir, ignore_errors=True)
