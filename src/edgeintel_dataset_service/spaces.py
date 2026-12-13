"""推理 Space：注册表、模型加载、参数与请求处理。

一个 Space 对应一个可独立启停的推理单元。当前最小实现支持 TrainingWeb
导出的轻量 CNN 分类模型（TFJS LayersModel，NumPy 后端），并预留 topics、
enable、params 与 preload 等字段，后续可替换为 QuickJS 预处理/后处理。
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .app_log import log_info, log_warning
from .inference import decode_request_image
from .model_cards import ModelCardManager
from .paths import writable_data_dir
from .tfjs_runtime import TfjsLayersModel, TfjsModelError

SPACE_TOPIC_TEMPLATE = "/justsmart/edgeintelligence/space/{space_id}/{task}/raw"
DEFAULT_CONF = 0.0


def _now_text() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _default_schema() -> list[dict[str, Any]]:
    return [
        {
            "key": "conf",
            "label": "置信度阈值",
            "type": "number",
            "min": 0,
            "max": 1,
            "step": 0.01,
            "default": DEFAULT_CONF,
        }
    ]


def _slug(value: Any) -> str:
    text = re.sub(r"[^a-z0-9_-]+", "-", str(value or "").lower()).strip("-")
    return text[:48]


@dataclass
class Space:
    id: str
    name: str
    task: str
    arch: str
    input_size: int
    classes: list[str]
    topics: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    params_schema: list[dict[str, Any]] = field(default_factory=_default_schema)
    enabled: bool = False
    preload: bool = True
    model_version: str = ""
    state: str = "disabled"
    last_error: str = ""
    model: TfjsLayersModel | None = None
    loaded_at: float = 0.0
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def dir(self) -> Path:
        return self.model_dir.parent

    model_dir: Path = field(default=Path("."))

    def dto(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "task": self.task,
            "arch": self.arch,
            "inputSize": self.input_size,
            "classes": list(self.classes),
            "topics": list(self.topics),
            "params": dict(self.params),
            "paramsSchema": list(self.params_schema),
            "enabled": self.enabled,
            "preload": self.preload,
            "modelVersion": self.model_version,
            "state": self.state,
            "lastError": self.last_error,
            "loadedAt": self.loaded_at,
            "hasCard": (self.dir / "model_card.json").is_file(),
            "hasModel": (self.model_dir / "model.json").is_file(),
        }


class SpaceManager:
    def __init__(self, root: Path | None = None):
        self.root = (root or (writable_data_dir() / "spaces")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.root / "spaces.json"
        self._lock = threading.RLock()
        self._spaces: dict[str, Space] = {}
        self._by_topic: dict[str, str] = {}
        self.cards = ModelCardManager(self.root)
        self._load_all()

    # ------------- 加载与持久化 -------------

    def _read_registry(self) -> dict[str, Any]:
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("spaces"), dict):
                return data
        except Exception:
            pass
        return {"spaces": {}}

    def _persist_registry(self) -> None:
        payload = {
            "spaces": {
                space.id: {"enabled": space.enabled, "params": dict(space.params)}
                for space in self._spaces.values()
            }
        }
        tmp = self.registry_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.registry_path)

    def _load_all(self) -> None:
        registry = self._read_registry()
        enabled_map = registry.get("spaces") or {}
        for child in sorted(self.root.iterdir()):
            if not child.is_dir():
                continue
            space_file = child / "space.json"
            if not space_file.is_file():
                continue
            try:
                data = json.loads(space_file.read_text(encoding="utf-8"))
                space_id = str(data.get("id") or child.name)
                override = enabled_map.get(space_id) or {}
                params = dict(data.get("params") or {})
                params.update(override.get("params") or {})
                space = Space(
                    id=space_id,
                    name=str(data.get("name") or space_id),
                    task=str(data.get("task") or "classify").lower(),
                    arch=str(data.get("arch") or "cnn").lower(),
                    input_size=int(data.get("inputSize") or 160),
                    classes=[str(c) for c in (data.get("classes") or [])],
                    topics=[str(t) for t in (data.get("topics") or [])]
                    or [SPACE_TOPIC_TEMPLATE.format(space_id=space_id, task=str(data.get("task") or "classify"))],
                    params=params,
                    params_schema=list(data.get("paramsSchema") or _default_schema()),
                    enabled=bool(override.get("enabled", data.get("enabled", False))),
                    preload=bool(data.get("preload", True)),
                    model_version=str(data.get("modelVersion") or ""),
                    model_dir=child / "model",
                )
                self._spaces[space_id] = space
            except Exception as exc:  # noqa: BLE001
                log_warning(f"Space 配置读取失败：{child.name}：{exc}")
        self._rebuild_topics()

    def _rebuild_topics(self) -> None:
        self._by_topic = {}
        for space in self._spaces.values():
            conflict = ""
            for topic in space.topics:
                owner = self._by_topic.get(topic)
                if owner and owner != space.id:
                    conflict = f"主题 {topic} 已被 Space {owner} 占用"
                    break
                self._by_topic[topic] = space.id
            if conflict:
                space.state = "error"
                space.last_error = conflict
                log_warning(f"Space {space.id} 主题冲突：{conflict}")

    def _write_space_json(self, space: Space) -> None:
        payload = {
            "id": space.id,
            "name": space.name,
            "task": space.task,
            "arch": space.arch,
            "inputSize": space.input_size,
            "classes": list(space.classes),
            "topics": list(space.topics),
            "preload": space.preload,
            "timeoutMs": 5000,
            "modelVersion": space.model_version,
            "params": dict(space.params),
            "paramsSchema": list(space.params_schema),
        }
        (space.dir / "space.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ------------- 生命周期 -------------

    def preload(self) -> None:
        with self._lock:
            for space in list(self._spaces.values()):
                if not space.enabled:
                    space.state = "disabled"
                    continue
                if not space.preload:
                    space.state = "idle"
                    continue
                with space.lock:
                    self._load_model_locked(space)

    def _load_model_locked(self, space: Space) -> None:
        space.state = "loading"
        space.last_error = ""
        try:
            for topic in space.topics:
                owner = self._by_topic.get(topic)
                if owner and owner != space.id:
                    raise TfjsModelError(f"主题冲突：{topic} 已被 Space {owner} 占用")
            if space.task != "classify" or space.arch != "cnn":
                raise TfjsModelError(
                    f"最小系统暂只支持 classify + cnn，当前为 {space.task} + {space.arch}"
                )
            if len(space.classes) < 2:
                raise TfjsModelError("Space 至少需要 2 个类别")
            space.model = TfjsLayersModel(space.model_dir)
            space.state = "ready"
            space.loaded_at = time.time()
            log_info(f"Space 已就绪：{space.id}（{space.name}）")
        except Exception as exc:  # noqa: BLE001
            space.model = None
            space.state = "error"
            space.last_error = str(exc)
            log_warning(f"Space 加载失败：{space.id}：{exc}")

    def stop(self) -> None:
        with self._lock:
            for space in self._spaces.values():
                with space.lock:
                    space.model = None
                    space.state = "disabled"

    # ------------- 查询与操作 -------------

    def list_dto(self) -> list[dict[str, Any]]:
        with self._lock:
            return [space.dto() for space in sorted(self._spaces.values(), key=lambda s: s.name)]

    def get(self, space_id: str) -> Space | None:
        with self._lock:
            return self._spaces.get(space_id)

    def route(self, topic: str) -> Space | None:
        with self._lock:
            space_id = self._by_topic.get(topic)
            return self._spaces.get(space_id) if space_id else None

    def topics(self) -> list[str]:
        with self._lock:
            return list(self._by_topic.keys())

    def summary(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": space.id,
                    "name": space.name,
                    "enabled": space.enabled,
                    "state": space.state,
                    "topics": list(space.topics),
                }
                for space in self._spaces.values()
            ]

    def set_enabled(self, space_id: str, enabled: bool) -> dict[str, Any]:
        with self._lock:
            space = self._spaces.get(space_id)
            if space is None:
                raise ValueError("Space 不存在")
            with space.lock:
                space.enabled = bool(enabled)
                if space.enabled and space.preload:
                    self._load_model_locked(space)
                elif space.enabled:
                    space.model = None
                    space.state = "idle"
                    space.last_error = ""
                else:
                    space.model = None
                    space.state = "disabled"
                    space.last_error = ""
            self._persist_registry()
            return space.dto()

    def set_params(self, space_id: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            space = self._spaces.get(space_id)
            if space is None:
                raise ValueError("Space 不存在")
            schema = {str(item.get("key")): item for item in space.params_schema if item.get("key")}
            merged = dict(space.params)
            reload_needed = False
            for key, value in (params or {}).items():
                field = schema.get(key)
                if field is None:
                    continue
                merged[key] = self._coerce_param(field, value)
                if field.get("reload") and merged[key] != space.params.get(key):
                    reload_needed = True
            space.params = merged
            if reload_needed and space.enabled:
                with space.lock:
                    self._load_model_locked(space)
            self._persist_registry()
            return space.dto()

    def reload(self, space_id: str) -> dict[str, Any]:
        with self._lock:
            space = self._spaces.get(space_id)
            if space is None:
                raise ValueError("Space 不存在")
            with space.lock:
                space.model = None
                if space.enabled:
                    self._load_model_locked(space)
                else:
                    space.state = "disabled"
            return space.dto()

    def delete(self, space_id: str) -> None:
        with self._lock:
            space = self._spaces.pop(space_id, None)
            if space is None:
                raise ValueError("Space 不存在")
            with space.lock:
                space.model = None
            self.cards.delete(space_id)
            shutil.rmtree(space.dir, ignore_errors=True)
            self._persist_registry()
            self._rebuild_topics()

    # ------------- 模型卡片 -------------

    @staticmethod
    def _read_train_config(space: Space) -> dict[str, Any] | None:
        path = space.model_dir / "train_config.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001
            log_warning(f"train_config 读取失败：{space.id}：{exc}")
            return None

    def _regenerate_card(self, space: Space, patch: dict[str, Any] | None = None) -> dict[str, Any]:
        """从 train_config 重算自动字段，再合并人工字段后落盘。"""
        base = self.cards.generate_from_space(space, self._read_train_config(space))
        card = self.cards.merge_user_fields(base, patch or {})
        return self.cards.save(space.id, card)

    def card(self, space_id: str) -> dict[str, Any] | None:
        if self.get(space_id) is None:
            raise ValueError("Space 不存在")
        return self.cards.get(space_id)

    def update_card(self, space_id: str, patch: dict[str, Any] | None) -> dict[str, Any]:
        space = self.get(space_id)
        if space is None:
            raise ValueError("Space 不存在")
        return self._regenerate_card(space, patch if isinstance(patch, dict) else {})

    def regenerate_card(self, space_id: str) -> dict[str, Any]:
        return self.update_card(space_id, {})

    def card_markdown(self, space_id: str) -> str | None:
        card = self.card(space_id)
        if card is None:
            return None
        return self.cards.render_markdown(card)

    def has_card(self, space_id: str) -> bool:
        return self.cards.exists(space_id)

    # ------------- 导入 -------------

    def import_space(self, payload: dict[str, Any]) -> dict[str, Any]:
        train_bundle = payload.get("trainConfig") or {}
        train_config = train_bundle.get("config") if isinstance(train_bundle, dict) else {}
        train_config = train_config if isinstance(train_config, dict) else {}

        task = str(payload.get("task") or train_config.get("task") or "classify").lower()
        arch = str(payload.get("arch") or train_config.get("arch") or "cnn").lower()
        if task != "classify":
            raise ValueError("最小系统目前只支持 classify 任务（图像分类）")
        if arch != "cnn":
            raise ValueError("最小系统目前只支持 cnn 架构（轻量 CNN 分类模型）")

        classes = payload.get("classes") or train_config.get("classes") or []
        classes = [str(item) for item in classes if str(item).strip()]
        if len(classes) < 2:
            raise ValueError("分类模型至少需要 2 个类别")

        try:
            input_size = int(payload.get("inputSize") or train_config.get("inputSize") or 160)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"inputSize 非法：{exc}") from exc
        if not 32 <= input_size <= 2048:
            raise ValueError("inputSize 必须在 32 到 2048 之间")

        model_text = self._decode_model_json(payload)
        try:
            model_data = json.loads(model_text)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"model.json 不是合法 JSON：{exc}") from exc
        if not isinstance(model_data, dict):
            raise ValueError("model.json 必须是对象")

        weights_raw = self._decode_base64(payload.get("weightsBase64"), "weightsBase64")
        if len(weights_raw) < 16:
            raise ValueError("weights.bin 为空或过小")

        name = str(payload.get("name") or "分类 Space").strip() or "分类 Space"
        space_id = self._unique_id(payload.get("id") or name)
        topics = payload.get("topics")
        if not isinstance(topics, list) or not topics:
            topics = [SPACE_TOPIC_TEMPLATE.format(space_id=space_id, task="classify")]
        topics = [str(topic) for topic in topics if str(topic).strip()]
        for topic in topics:
            if not topic.startswith("/"):
                raise ValueError(f"topic 必须以 / 开头：{topic}")
            owner = self._by_topic.get(topic)
            if owner and owner != space_id:
                raise ValueError(f"topic 已被 Space {owner} 占用：{topic}")

        target = self.root / space_id
        if target.exists():
            raise ValueError(f"Space 目录已存在：{space_id}")
        model_dir = target / "model"
        model_dir.mkdir(parents=True)

        try:
            (model_dir / "model.json").write_text(model_text, encoding="utf-8")
            (model_dir / "weights.bin").write_bytes(weights_raw)
            (model_dir / "train_config.json").write_text(
                json.dumps(train_bundle or {"config": train_config}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            model = TfjsLayersModel(model_dir)
            version = str(train_config.get("createdAt") or _now_text())
            space = Space(
                id=space_id,
                name=name,
                task=task,
                arch=arch,
                input_size=input_size,
                classes=classes,
                topics=topics,
                params={"conf": DEFAULT_CONF},
                params_schema=_default_schema(),
                enabled=False,
                preload=bool(payload.get("preload", True)),
                model_version=version,
                state="disabled",
                model_dir=model_dir,
            )
            self._write_space_json(space)
            # 发布时自动生成模型卡片，人工字段可由 payload.card 预填
            card_patch = payload.get("card") if isinstance(payload.get("card"), dict) else None
            self._regenerate_card(space, card_patch)
            with self._lock:
                self._spaces[space_id] = space
                self._persist_registry()
                self._rebuild_topics()
            if bool(payload.get("enabled", False)):
                return self.set_enabled(space_id, True)
            del model
            return space.dto()
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(target, ignore_errors=True)
            with self._lock:
                self._spaces.pop(space_id, None)
                self._rebuild_topics()
            if isinstance(exc, ValueError):
                raise
            raise ValueError(f"模型导入失败：{exc}") from exc

    # ------------- 推理 -------------

    def handle(self, space: Space, request: dict[str, Any], topic: str = "") -> dict[str, Any]:
        started = time.time()
        image_hash = str(request.get("imageHash") or request.get("image_hash") or "")
        with space.lock:
            if not space.enabled:
                return self._error(space, "space_disabled", "Space 未启用", image_hash)
            if space.model is None and space.state != "error":
                self._load_model_locked(space)
            if space.state == "error" or space.model is None:
                return self._error(space, "model_error", space.last_error or "模型未就绪", image_hash)

            image = decode_request_image(request)
            if image is None:
                return self._error(space, "image_decode_failed", "缺少可解码的 imageData（Base64）", image_hash)

            try:
                work = image.resize((space.input_size, space.input_size), Image.BILINEAR)
                pixels = np.asarray(work, dtype=np.float32) / 127.5 - 1.0
                outputs = np.asarray(space.model.predict(pixels[np.newaxis, ...]))
                probs = outputs.reshape(-1).astype(np.float64)
                if len(probs) != len(space.classes):
                    raise ValueError(
                        f"模型输出 {len(probs)} 类，但 Space 配置了 {len(space.classes)} 类"
                    )
            except Exception as exc:  # noqa: BLE001
                return self._error(space, "model_error", f"推理失败：{exc}", image_hash)

            order = np.argsort(-probs)
            best = int(order[0])
            confidence = float(probs[best])
            conf_threshold = float(space.params.get("conf") or 0.0)
            shapes: list[dict[str, Any]] = []
            if confidence >= conf_threshold:
                shapes.append({
                    "label": space.classes[best],
                    "shapeType": "rectangle",
                    "points": [
                        [0.0, 0.0],
                        [float(image.width), 0.0],
                        [float(image.width), float(image.height)],
                        [0.0, float(image.height)],
                    ],
                    "score": round(confidence, 4),
                    "groupId": None,
                    "description": "",
                })

            top = [
                {"label": space.classes[int(index)], "score": round(float(probs[int(index)]), 4)}
                for index in order[:5]
            ]
            flags = {
                "task": "classify",
                "engine": "space",
                "space": space.id,
                "spaceVersion": space.model_version,
                "isResponse": True,
                "status": "ok",
                "version": __version__,
                "imageWidth": image.width,
                "imageHeight": image.height,
                "shapeCount": len(shapes),
                "elapsedMs": int((time.time() - started) * 1000),
                "label": space.classes[best],
                "confidence": round(confidence, 4),
                "probabilities": top,
                "topic": topic,
            }
            return {
                "imageHash": image_hash,
                "version": __version__,
                "flags": flags,
                "shapes": shapes,
            }

    def test_inference(self, space_id: str, request: dict[str, Any]) -> dict[str, Any]:
        space = self.get(space_id)
        if space is None:
            raise ValueError("Space 不存在")
        return self.handle(space, request)

    # ------------- 内部工具 -------------

    def _decode_model_json(self, payload: dict[str, Any]) -> str:
        if payload.get("modelJsonBase64"):
            raw = self._decode_base64(payload.get("modelJsonBase64"), "modelJsonBase64")
            try:
                return raw.decode("utf-8")
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"modelJsonBase64 不是 UTF-8：{exc}") from exc
        text = payload.get("modelJson")
        if isinstance(text, str) and text.strip():
            return text
        raise ValueError("缺少 modelJson 或 modelJsonBase64")

    @staticmethod
    def _decode_base64(value: Any, field: str) -> bytes:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"缺少 {field}")
        text = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
        try:
            return base64.b64decode(text, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{field} 不是合法 Base64：{exc}") from exc

    @staticmethod
    def _coerce_param(field: dict[str, Any], value: Any) -> Any:
        kind = str(field.get("type") or "string")
        if kind in {"number", "integer"}:
            number = float(value)
            if kind == "integer":
                number = int(number)
            if field.get("min") is not None and number < float(field["min"]):
                raise ValueError(f"{field.get('key')} 不能小于 {field['min']}")
            if field.get("max") is not None and number > float(field["max"]):
                raise ValueError(f"{field.get('key')} 不能大于 {field['max']}")
            return number
        if kind == "boolean":
            return bool(value)
        if kind == "select":
            options = field.get("options") or []
            if value not in options:
                raise ValueError(f"{field.get('key')} 只能是 {options}")
            return value
        return str(value)

    def _unique_id(self, value: Any) -> str:
        base = _slug(value)
        if not base:
            base = "space"
        with self._lock:
            candidate = base
            index = 1
            while candidate in self._spaces or (self.root / candidate).exists():
                index += 1
                candidate = f"{base}-{index}"
            return candidate

    @staticmethod
    def _error(space: Space | None, code: str, message: str, image_hash: str = "") -> dict[str, Any]:
        return {
            "imageHash": image_hash,
            "version": __version__,
            "flags": {
                "task": space.task if space else "",
                "engine": "space",
                "space": space.id if space else "",
                "isResponse": True,
                "status": "failed",
                "shapeCount": 0,
                "version": __version__,
                "errorCode": code,
                "error": message,
            },
            "shapes": [],
            "error": message,
        }
