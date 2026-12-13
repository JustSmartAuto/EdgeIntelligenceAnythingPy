"""人工处理队列：没有训练模型时，由操作员在倒计时内完成标注并回执 MQTT。

请求来自 MQTT 的 classify / locate / segment 主题，图片随请求以 Base64 传入。
任务在超时前提交则把 X-AnyLabeling 形状翻译为推理响应并发布；超时则发布失败响应，
同时把人工标注写入数据集，供后续训练使用。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
import time
from typing import Any, Callable, Optional

from PIL import Image

from . import __version__
from .app_log import log_error, log_info, log_warning
from .config import ServiceConfig
from .database import DatasetStore, gzip_text

BROWSER_MIME = {"image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"}
MAX_HISTORY = 60
HISTORY_KEEP_MS = 10 * 60 * 1000
MIN_TIMEOUT_MS = 5000
MAX_TIMEOUT_MS = 300000


def _now_ms() -> int:
    return int(time.time() * 1000)


def _guess_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) > 12 and data[4:8] == b"ftyp" and data[8:12] in {b"avif", b"avis", b"mif1", b"msf1"}:
        return "image/avif"
    return "image/jpeg"


def _extract_image(request: dict[str, Any]) -> Optional[dict[str, Any]]:
    """解码请求里的 imageData，返回可直接交给浏览器的图片字节与尺寸。"""
    raw = request.get("imageData") or request.get("image") or request.get("image_data")
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.startswith("data:") and "," in text:
        text = text.split(",", 1)[1]
    try:
        data = base64.b64decode(text)
    except Exception:
        return None
    if not data:
        return None

    mime = _guess_mime(data)
    width = height = 0
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        width, height = img.size
    except Exception:
        img = None

    if mime not in BROWSER_MIME and img is not None:
        # 浏览器不一定能解码的格式（例如 AVIF）统一转成 PNG 再交给标注页面。
        try:
            buffer = io.BytesIO()
            img.convert("RGB").save(buffer, "PNG")
            data = buffer.getvalue()
            mime = "image/png"
        except Exception:
            pass

    return {"data": data, "mime": mime, "width": width, "height": height}


class HumanTaskQueue:
    def __init__(self, config: ServiceConfig, store: DatasetStore):
        self.config = config
        self.store = store
        self._lock = threading.RLock()
        self._tasks: dict[int, dict[str, Any]] = {}
        self._next_id = 1
        self._publisher: Optional[Callable[[str, str, dict[str, Any]], Any]] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._dataset_id = 0

    # ------------- 生命周期 -------------

    def set_publisher(self, publisher: Callable[[str, str, dict[str, Any]], Any]) -> None:
        self._publisher = publisher

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._sweep_loop, daemon=True, name="HumanTaskSweeper")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._thread = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.human.enabled)

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if t["status"] == "pending")

    # ------------- 请求入队 -------------

    def submit(self, task: str, topic: str, request_id: str, request: dict[str, Any]) -> Optional[dict[str, Any]]:
        image = _extract_image(request)
        if image is None:
            return None

        timeout_ms = request.get("timeoutMs") or request.get("timeout_ms") or self.config.human.timeout_ms
        try:
            timeout_ms = int(timeout_ms)
        except Exception:
            timeout_ms = self.config.human.timeout_ms
        timeout_ms = max(MIN_TIMEOUT_MS, min(MAX_TIMEOUT_MS, timeout_ms))

        created = _now_ms()
        with self._lock:
            self._prune_locked(created)
            task_id = self._next_id
            self._next_id += 1
            record = {
                "id": task_id,
                "task": task,
                "label": str(request.get("label") or ""),
                "description": str(request.get("description") or ""),
                "topic": topic,
                "requestId": request_id,
                "imageHash": str(request.get("imageHash") or ""),
                "imageData": image["data"],
                "imageMime": image["mime"],
                "width": int(image["width"] or 0),
                "height": int(image["height"] or 0),
                "requestedTimeoutMs": timeout_ms,
                "createdAt": created,
                "deadline": created + timeout_ms,
                "status": "pending",
                "elapsedMs": 0,
                "shapeCount": 0,
                "classifyLabel": "",
                "annotationJson": "",
                "error": "",
                "finishedAt": 0,
            }
            self._tasks[task_id] = record
        log_info(
            f"人工处理任务 #{task_id} 入队：task={task} topic={topic} timeout={timeout_ms}ms "
            f"image={image['mime']} bytes={len(image['data'])}"
        )
        return self._task_dto(record)

    # ------------- 查询 -------------

    def list_tasks(self) -> dict[str, Any]:
        now = _now_ms()
        with self._lock:
            self._prune_locked(now)
            records = sorted(self._tasks.values(), key=lambda t: (t["status"] != "pending", t["id"]))
            tasks = [self._task_dto(t, now) for t in records]
        return {
            "tasks": tasks,
            "timeoutMs": int(self.config.human.timeout_ms),
            "pending": sum(1 for t in tasks if t["status"] == "pending"),
        }

    def get_task(self, task_id: int) -> Optional[dict[str, Any]]:
        now = _now_ms()
        with self._lock:
            record = self._tasks.get(int(task_id))
            if record is None:
                return None
            dto = self._task_dto(record, now)
            dto["annotationJson"] = record.get("annotationJson") or ""
        return dto

    def get_image(self, task_id: int) -> Optional[tuple[bytes, str]]:
        with self._lock:
            record = self._tasks.get(int(task_id))
            if record is None:
                return None
            return record["imageData"], record["imageMime"]

    def _task_dto(self, record: dict[str, Any], now: Optional[int] = None) -> dict[str, Any]:
        now = now or _now_ms()
        remaining = max(0, int(record["deadline"] - now)) if record["status"] == "pending" else 0
        return {
            "id": record["id"],
            "task": record["task"],
            "label": record["label"],
            "description": record["description"],
            "topic": record["topic"],
            "imageHash": record["imageHash"],
            "width": record["width"],
            "height": record["height"],
            "createdAt": record["createdAt"],
            "deadline": record["deadline"],
            "remainingMs": remaining,
            "timeoutMs": record["requestedTimeoutMs"],
            "status": record["status"],
            "elapsedMs": record["elapsedMs"],
            "shapeCount": record["shapeCount"],
            "classifyLabel": record["classifyLabel"],
            "error": record["error"],
            "finishedAt": record["finishedAt"],
        }

    # ------------- 提交标注 -------------

    def annotate(self, task_id: int, xany_json: Any, classify_label: str = "") -> dict[str, Any]:
        with self._lock:
            record = self._tasks.get(int(task_id))
            if record is None:
                return {"ok": False, "error": "任务不存在"}
            if record["status"] != "pending":
                return {"ok": False, "error": f"任务已结束（{record['status']}）"}
            record["status"] = "done"
            record["finishedAt"] = _now_ms()
            record["elapsedMs"] = max(0, record["finishedAt"] - record["createdAt"])
            text = json.dumps(xany_json, ensure_ascii=False, separators=(",", ":")) if not isinstance(xany_json, str) else xany_json
            record["annotationJson"] = text
            try:
                parsed = json.loads(text)
            except Exception:
                record["status"] = "pending"
                record["finishedAt"] = 0
                record["elapsedMs"] = 0
                record["annotationJson"] = ""
                return {"ok": False, "error": "标注 JSON 不是合法 JSON"}
            label = str(classify_label or (parsed.get("flags") or {}).get("classify") or "")
            record["classifyLabel"] = label
            try:
                response = self._build_response(record, parsed, label)
            except Exception as exc:  # noqa: BLE001
                record["status"] = "pending"
                record["finishedAt"] = 0
                record["elapsedMs"] = 0
                record["annotationJson"] = ""
                record["classifyLabel"] = ""
                return {"ok": False, "error": f"标注转换失败：{exc}"}
            record["shapeCount"] = len(response["shapes"])
            record["error"] = ""
            snapshot = dict(record)

        self._publish(snapshot["topic"], snapshot["requestId"], response)
        self._save_training(snapshot, response, label)
        self._record_inference(snapshot, response)
        log_info(
            f"人工处理任务 #{snapshot['id']} 已提交：shapes={len(response['shapes'])} label={label} "
            f"elapsed={snapshot['elapsedMs']}ms"
        )
        return {
            "ok": True,
            "id": snapshot["id"],
            "shapeCount": len(response["shapes"]),
            "classifyLabel": label,
            "status": "done",
            "elapsedMs": snapshot["elapsedMs"],
        }

    # ------------- 超时 -------------

    def _sweep_loop(self) -> None:
        while not self._stop.wait(0.5):
            try:
                self._sweep_expired()
            except Exception as exc:  # noqa: BLE001
                log_error("人工处理队列超时检查失败", exc)

    def _sweep_expired(self) -> None:
        now = _now_ms()
        expired: list[dict[str, Any]] = []
        with self._lock:
            for record in self._tasks.values():
                if record["status"] == "pending" and record["deadline"] <= now:
                    record["status"] = "timeout"
                    record["finishedAt"] = now
                    record["elapsedMs"] = max(0, now - record["createdAt"])
                    record["error"] = "人工处理超时"
                    expired.append(dict(record))
        for record in expired:
            response = self._timeout_response(record)
            self._publish(record["topic"], record["requestId"], response)
            self._record_inference(record, response)
            log_warning(f"人工处理任务 #{record['id']} 超时未处理，已回执失败")

    # ------------- 响应与存储 -------------

    def _build_response(self, record: dict[str, Any], xany: dict[str, Any], classify_label: str) -> dict[str, Any]:
        shapes = self._convert_shapes(xany, record)
        if record["task"] == "classify" and not shapes and classify_label:
            width = int(record.get("width") or xany.get("imageWidth") or 0)
            height = int(record.get("height") or xany.get("imageHeight") or 0)
            if width > 0 and height > 0:
                shapes = [{
                    "label": classify_label,
                    "shapeType": "rectangle",
                    "points": [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]],
                    "score": 1.0,
                    "groupId": None,
                    "description": "",
                }]
        flags = {
            "task": record["task"],
            "engine": "human",
            "isResponse": True,
            "status": "ok",
            "shapeCount": len(shapes),
            "imageWidth": int(record.get("width") or 0),
            "imageHeight": int(record.get("height") or 0),
            "elapsedMs": int(record.get("elapsedMs") or 0),
            "version": __version__,
            "classify": classify_label,
        }
        return {
            "imageHash": record["imageHash"],
            "version": __version__,
            "flags": flags,
            "shapes": shapes,
        }

    def _convert_shapes(self, xany: dict[str, Any], record: dict[str, Any]) -> list[dict[str, Any]]:
        raw_shapes = xany.get("shapes") if isinstance(xany, dict) else None
        if not isinstance(raw_shapes, list):
            return []
        default_label = record.get("label") or record.get("task") or "object"
        result: list[dict[str, Any]] = []
        for shape in raw_shapes:
            if not isinstance(shape, dict):
                continue
            label = str(shape.get("label") or default_label)
            score = shape.get("score")
            try:
                score = float(score) if score is not None else 1.0
            except Exception:
                score = 1.0
            shape_type = str(shape.get("shape_type") or shape.get("shapeType") or "rotation").strip().lower()
            points = shape.get("points")
            if shape_type == "circle" and isinstance(points, list) and len(points) >= 3:
                try:
                    cx, cy, radius = float(points[0]), float(points[1]), float(points[2])
                except Exception:
                    continue
                points = [
                    [cx - radius, cy - radius], [cx + radius, cy - radius],
                    [cx + radius, cy + radius], [cx - radius, cy + radius],
                ]
                shape_type = "rectangle"
            if not isinstance(points, list) or len(points) < 2:
                continue
            result.append({
                "label": label,
                "shapeType": shape_type,
                "points": points,
                "score": round(max(0.0, min(1.0, score)), 4),
                "groupId": shape.get("group_id") or shape.get("groupId"),
                "description": str(shape.get("description") or ""),
                "flags": shape.get("flags") or {},
            })
        return result

    def _timeout_response(self, record: dict[str, Any]) -> dict[str, Any]:
        message = f"人工处理超时（{record['requestedTimeoutMs']}ms）"
        return {
            "imageHash": record["imageHash"],
            "version": __version__,
            "flags": {
                "task": record["task"],
                "engine": "human",
                "isResponse": True,
                "status": "failed",
                "shapeCount": 0,
                "version": __version__,
                "error": message,
            },
            "shapes": [],
            "error": message,
        }

    def _publish(self, topic: str, request_id: str, response: dict[str, Any]) -> None:
        publisher = self._publisher
        if publisher is None:
            return
        try:
            publisher(topic, request_id or "", response)
        except Exception as exc:  # noqa: BLE001
            log_error(f"人工处理回执发布失败 topic={topic}", exc)

    def _record_inference(self, record: dict[str, Any], response: dict[str, Any]) -> None:
        try:
            flags = response.get("flags") or {}
            result_text = json.dumps(
                {"flags": flags, "shapes": response.get("shapes") or []},
                ensure_ascii=False,
            )
            if len(result_text) > 200_000:
                result_text = result_text[:200_000]
            self.store.save_inference_record(
                task=record["task"],
                topic=record["topic"],
                request_id=record["requestId"],
                image_hash=record["imageHash"],
                width=int(flags.get("imageWidth") or record.get("width") or 0),
                height=int(flags.get("imageHeight") or record.get("height") or 0),
                status=str(flags.get("status") or "ok"),
                elapsed_ms=int(record.get("elapsedMs") or 0),
                shape_count=len(response.get("shapes") or []),
                result_json=result_text,
                error=str(flags.get("error") or record.get("error") or ""),
            )
        except Exception as exc:  # noqa: BLE001
            log_warning(f"人工处理推理记录写入失败：{exc}")

    def _save_training(self, record: dict[str, Any], response: dict[str, Any], classify_label: str) -> None:
        """把人工标注图片与标注写入数据集，供后续训练导出。"""
        try:
            dataset_id = self._ensure_dataset()
            if not dataset_id:
                return
            data = record["imageData"]
            sha = hashlib.sha256(data).hexdigest()
            image_id = self.store.add_image(
                dataset_id,
                f"human:{record['requestId'] or record['id']}",
                sha,
                data,
                record["imageMime"],
                int(record.get("width") or 0),
                int(record.get("height") or 0),
                "human",
            )
            if not image_id:
                existing = self.store.find_image_by_sha(dataset_id, sha)
                if not existing:
                    return
                image_id = int(existing["id"])
            text = record.get("annotationJson") or json.dumps(response, ensure_ascii=False)
            self.store.save_annotation(
                image_id,
                dataset_id,
                gzip_text(text),
                int(record.get("shapeCount") or 0),
                classify_label,
                "human",
            )
        except Exception as exc:  # noqa: BLE001
            log_warning(f"人工标注写入数据集失败：{exc}")

    def _ensure_dataset(self) -> int:
        if self._dataset_id:
            return self._dataset_id
        name = self.config.human.dataset_name or "人工处理标注"
        try:
            for dataset in self.store.list_datasets():
                if dataset.get("name") == name:
                    self._dataset_id = int(dataset["id"])
                    return self._dataset_id
            self._dataset_id = int(self.store.create_dataset(name, "MQTT 人工处理任务自动归档", "locate"))
        except Exception as exc:  # noqa: BLE001
            log_warning(f"人工处理数据集准备失败：{exc}")
            self._dataset_id = 0
        return self._dataset_id

    def _prune_locked(self, now: int) -> None:
        finished = [t for t in self._tasks.values() if t["status"] != "pending"]
        finished.sort(key=lambda t: t["finishedAt"])
        while len(finished) > MAX_HISTORY:
            old = finished.pop(0)
            self._tasks.pop(old["id"], None)
        for record in list(self._tasks.values()):
            if record["status"] != "pending" and now - record["finishedAt"] > HISTORY_KEEP_MS:
                self._tasks.pop(record["id"], None)
