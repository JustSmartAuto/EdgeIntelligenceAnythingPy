from __future__ import annotations

import base64
import json
import mimetypes
import queue
import socket
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .app_log import log_error, log_info, log_warning
from .checkpoints import CheckpointManager
from .cli import CliService
from .config import ServiceConfig, save_config
from .database import DatasetStore, gzip_text, parse_json_body
from .human_service import HumanTaskQueue
from .image_utils import make_display_image, make_thumb
from .log_stream import get_hub
from .paths import bundle_dir, executable_dir, model_viewer_dir, static_dir, training_web_dir
from .runtime import build_info, environment_info
from .sam3_service import Sam3Service
from .spaces import SpaceManager
from . import tasks


def _camel(value: Any) -> Any:
    if isinstance(value, dict):
        return {_to_camel(k): _camel(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_camel(v) for v in value]
    return value


def _to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


class _PortScanHTTPServer(ThreadingHTTPServer):
    """Windows 下用独占地址绑定，端口被其他进程占用时 bind 必然失败，便于自动递推端口。"""

    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class DatasetServer:
    # 端口被占用/被系统保留时向后尝试的次数
    PORT_SCAN_LIMIT = 20

    def __init__(self, config: ServiceConfig):
        self.config = config
        self.store = DatasetStore(config)
        self.store.open()
        try:
            self.store.backfill_cameras(config.camera_names)
        except Exception:
            pass
        self.base_url = self._build_base_url()
        self.started_at_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.mqtt: Any = None
        self.spaces = SpaceManager()
        self.checkpoints = CheckpointManager()
        self.human = HumanTaskQueue(config, self.store)
        self.sam3 = Sam3Service()
        self.cli = CliService(self)

    def _build_base_url(self) -> str:
        host = "127.0.0.1"
        if self.config.allow_lan:
            try:
                host = socket.gethostbyname(socket.gethostname())
            except Exception:
                host = "0.0.0.0"
        return f"http://{host}:{self.config.port}"

    @property
    def local_url(self) -> str:
        """供系统浏览器使用的本机地址。

        allow_lan 时 base_url 取主机名解析 IP，可能落到代理 fake-ip 网段
        （如 198.18.x.x），系统代理的 bypass 列表通常不含该网段，
        浏览器访问会被代理返回 502。localhost 在 bypass 列表内且指向本机。
        """
        return f"http://localhost:{self.config.port}"

    def start(self, block: bool = False) -> None:
        self.human.start()
        self.spaces.preload()
        handler = _make_handler(self)
        base_port = int(self.config.port)
        hosts = ["0.0.0.0", "127.0.0.1"] if self.config.allow_lan else ["127.0.0.1"]
        last_error: OSError | None = None
        bound_host = ""
        bound_port = base_port
        for offset in range(self.PORT_SCAN_LIMIT):
            port = base_port + offset
            if port > 65535:
                break
            for host in hosts:
                try:
                    self._httpd = _PortScanHTTPServer((host, port), handler)
                except OSError as exc:
                    last_error = exc
                    continue
                bound_host, bound_port = host, port
                break
            if self._httpd is not None:
                break
        if self._httpd is None:
            raise last_error or OSError("没有可用的监听端口")
        if bound_host == "127.0.0.1" and self.config.allow_lan:
            self.config.allow_lan = False
            log_info("局域网监听失败，已回退本机访问")
        self.config.port = bound_port
        self.base_url = self._build_base_url()
        if bound_port != base_port:
            log_info(f"端口 {base_port} 已被占用，自动改用 {bound_port}")
        log_info(f"数据集服务已启动：{self.base_url}")
        if block:
            self._httpd.serve_forever()
        else:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="DatasetHttpServer")
            self._thread.start()

    def stop(self) -> None:
        self.human.stop()
        self.spaces.stop()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        self.store.close()


def _make_handler(server: DatasetServer):
    class Handler(BaseHTTPRequestHandler):
        server_version = "EdgeIntelDatasetService/1.0"

        def log_message(self, fmt, *args):  # noqa: A003
            return

        # ---- 响应 ----
        def send_json(self, status: int, data: Any):
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Token")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,PUT,DELETE,OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def send_text(self, status: int, content_type: str, text: str):
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_bytes(self, status: int, mime: str, data: bytes):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def bad(self, message: str, status: int = 400):
            self.send_json(status, {"error": message})

        def token_ok(self, query=None) -> bool:
            token = server.config.token
            if not token:
                return True
            header = self.headers.get("X-Token")
            current_query = query or parse_qs(urlsplit(self.path).query)
            query_token = (current_query.get("token") or [""])[0]
            return header == token or query_token == token

        # ---- 解析 ----
        def split_path(self):
            parsed = urlsplit(self.path)
            path = unquote(parsed.path).rstrip("/") or "/"
            parts = [p for p in path.split("/") if p]
            query = parse_qs(parsed.query)
            return path, parts, query

        def body_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            return parse_json_body(raw)

        def sync_space_subscriptions(self):
            try:
                if server.mqtt is not None:
                    server.mqtt.refresh_space_subscriptions()
            except Exception as exc:  # noqa: BLE001
                log_error("同步 Space 主题失败", exc)

        # ---- HTTP ----
        def do_OPTIONS(self):  # noqa: N802
            self.send_json(200, {"ok": True})

        def do_GET(self):  # noqa: N802
            try:
                path, parts, query = self.split_path()
                if not parts or parts == ["webui"]:
                    return self.serve_static("index.html")
                if parts[0] == "dataset" and len(parts) >= 2:
                    return self.serve_static("dataset.html")
                if parts[0] == "annotator":
                    return self.serve_static("annotator.html")
                if parts[0] == "training":
                    return self.serve_training(parts[1:])
                if parts[0] == "sam3":
                    return self.serve_static("sam3.html")
                if parts[0] == "viewer":
                    return self.serve_viewer(parts[1:])
                if parts[0] in {"assets", "webui"}:
                    return self.serve_static(parts[-1])
                if len(parts) >= 2 and parts[0] == "api":
                    return self.route_api_get(parts[1:], query)
                if Path(path).name in {
                    "index.html", "dataset.html", "annotator.html", "sam3.html", "app.js", "claude-style.css",
                    "xterm.js", "xterm.css", "xterm-addon-fit.js", "solid-glass.css",
                }:
                    return self.serve_static(Path(path).name)
                self.bad("页面不存在", 404)
            except Exception as exc:  # noqa: BLE001
                log_error("GET 请求失败", exc)
                self.bad(f"服务器内部错误：{exc}", 500)

        def do_POST(self): self.route_write("POST")  # noqa: N802, E701
        def do_PUT(self): self.route_write("PUT")  # noqa: N802, E701
        def do_DELETE(self): self.route_write("DELETE")  # noqa: N802, E701

        def route_write(self, method: str):
            try:
                _, parts, _ = self.split_path()
                if parts[:1] != ["api"]:
                    return self.bad("接口不存在", 404)
                if not self.token_ok():
                    return self.send_json(401, {"error": "未授权"})
                self.route_api_write(parts[1:], method)
            except Exception as exc:  # noqa: BLE001
                log_error(f"{method} 请求失败", exc)
                self.bad(f"服务器内部错误：{exc}", 500)

        # ---- 静态 ----
        def serve_static(self, name: str):
            file_path = static_dir() / name
            if not file_path.is_file() and name == "solid-glass.css":
                for base in (executable_dir(), bundle_dir()):
                    candidate = base / "assets" / name
                    if candidate.is_file():
                        file_path = candidate
                        break
            if not file_path.exists() or not file_path.is_file():
                return self.bad("静态文件不存在", 404)
            data = file_path.read_bytes()
            mime, _ = mimetypes.guess_type(str(file_path))
            self.send_bytes(200, mime or "application/octet-stream", data)

        def serve_training(self, seg: list[str]):
            """服务工程根目录的 TrainingWeb，供训练管理器 iframe 直接内嵌。"""
            root = training_web_dir()
            if root is None:
                return self.bad("未找到 TrainingWeb 目录", 404)
            rel = "/".join(seg) if seg else "index.html"
            root_resolved = root.resolve()
            file_path = (root / rel).resolve()
            try:
                file_path.relative_to(root_resolved)
            except ValueError:
                return self.bad("非法的训练页路径", 400)
            if file_path.is_dir():
                file_path = file_path / "index.html"
            if not file_path.is_file():
                return self.bad("训练页文件不存在", 404)
            data = file_path.read_bytes()
            mime, _ = mimetypes.guess_type(str(file_path))
            self.send_bytes(200, mime or "application/octet-stream", data)

        def serve_viewer(self, seg: list[str]):
            """服务工程根目录的 ModelViewer，供模型结构查看器使用。"""
            root = model_viewer_dir()
            if root is None:
                return self.bad("未找到查看器目录", 404)
            rel = "/".join(seg) if seg else "index.html"
            root_resolved = root.resolve()
            file_path = (root / rel).resolve()
            try:
                file_path.relative_to(root_resolved)
            except ValueError:
                return self.bad("非法的查看器路径", 400)
            if file_path.is_dir():
                file_path = file_path / "index.html"
            if not file_path.is_file():
                return self.bad("查看器文件不存在", 404)
            # 仅允许 Web 运行资源，避免源码/配置文件外泄
            if file_path.suffix.lower() not in {
                ".html", ".js", ".css", ".json", ".svg", ".png", ".ico",
                ".txt", ".md", ".woff", ".woff2",
            }:
                return self.bad("不支持的查看器文件类型", 403)
            data = file_path.read_bytes()
            mime, _ = mimetypes.guess_type(str(file_path))
            self.send_bytes(200, mime or "application/octet-stream", data)

        # ---- API GET ----
        def stream_logs(self):
            """SSE：先补发历史日志，再持续推送新日志。"""
            try:
                last_id = int(self.headers.get("Last-Event-ID") or 0)
            except ValueError:
                last_id = 0
            hub = get_hub()
            channel = hub.subscribe()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                self.close_connection = True

                def emit(seq: int, text: str) -> None:
                    payload = json.dumps({"line": text}, ensure_ascii=False)
                    self.wfile.write(f"id: {seq}\ndata: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()

                snapshot = hub.snapshot(last_id)
                for seq, text in snapshot:
                    emit(seq, text)
                last_sent = snapshot[-1][0] if snapshot else last_id

                while True:
                    try:
                        seq, text = channel.get(timeout=10)
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        continue
                    if seq <= last_sent:
                        continue
                    emit(seq, text)
                    last_sent = seq
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                hub.unsubscribe(channel)

        # ---- SAM3 分割工作台 ----
        @staticmethod
        def sam3_payload(body: dict) -> bytes:
            raw = str(body.get("imageData") or "").strip()
            if not raw:
                raise ValueError("缺少 imageData")
            if raw.startswith("data:"):
                raw = raw.split(",", 1)[-1]
            return base64.b64decode(raw)

        def route_sam3_get(self, seg: list[str], q):
            service = server.sam3
            try:
                if seg == ["sam3", "status"]:
                    return self.send_json(200, service.status())
                if len(seg) == 4 and seg[0] == "sam3" and seg[1] == "images" and seg[3] == "frame":
                    index = int(q("index", "0") or 0)
                    max_edge = int(q("maxEdge", "0") or 0)
                    return self.send_bytes(200, "image/jpeg", service.frame_jpeg(seg[2], index, max_edge))
                if len(seg) == 5 and seg[0] == "sam3" and seg[1] == "result":
                    kind = seg[4].replace(".png", "")
                    if kind not in {"mask", "overlay"}:
                        return self.bad("不支持的结果类型", 400)
                    return self.send_bytes(200, "image/png", service.result_png(seg[2], int(seg[3]), kind))
            except KeyError as exc:
                return self.bad(str(exc.args[0]) if exc.args else "资源不存在", 404)
            except (ValueError, IndexError, RuntimeError, OSError) as exc:
                return self.bad(str(exc), 400)
            return self.bad("接口不存在", 404)

        def route_sam3_write(self, seg: list[str], method: str):
            service = server.sam3
            try:
                body = self.body_json()
                if method == "POST" and seg == ["sam3", "images"]:
                    return self.send_json(200, service.add_image(self.sam3_payload(body)))
                if method == "POST" and seg == ["sam3", "segment"]:
                    return self.send_json(200, service.segment(
                        str(body.get("imageId") or ""),
                        int(body.get("frameIndex") or 0),
                        body.get("points") or [],
                        body.get("box") or None,
                    ))
                if method == "POST" and seg == ["sam3", "export"]:
                    kind = str(body.get("kind") or "overlay")
                    if kind not in {"mask", "overlay"}:
                        return self.bad("不支持的结果类型", 400)
                    return self.send_json(200, service.export_json(
                        str(body.get("imageId") or ""),
                        int(body.get("frameIndex") or 0),
                        kind,
                    ))
                if method == "DELETE" and len(seg) == 3 and seg[1] == "images":
                    return self.send_json(200, {"ok": service.remove_image(seg[2])})
            except KeyError as exc:
                return self.bad(str(exc.args[0]) if exc.args else "资源不存在", 404)
            except (ValueError, IndexError, RuntimeError, OSError) as exc:
                return self.bad(str(exc), 400)
            return self.bad("接口不存在", 404)

        def route_api_get(self, seg: list[str], query: dict[str, list[str]]):
            store = server.store
            q = lambda key, default="": (query.get(key) or [default])[0]
            if not self.token_ok(query):
                return self.send_json(401, {"error": "未授权"})
            if seg[:1] == ["sam3"]:
                return self.route_sam3_get(seg, q)
            if seg == ["logs"]:
                hub = get_hub()
                return self.send_json(200, {
                    "lines": [{"seq": seq, "text": text} for seq, text in hub.snapshot()],
                })
            if seg == ["logs", "stream"]:
                return self.stream_logs()
            if seg == ["health"]:
                return self.send_json(200, {
                    "status": "ok",
                    "baseUrl": server.base_url,
                    "startedAt": server.started_at_text,
                    "dbPath": store.path,
                    "backend": store.backend,
                    "environment": environment_info(),
                    "build": build_info(),
                })
            if seg == ["environment"]:
                return self.send_json(200, environment_info())
            if seg == ["mariadb"]:
                cfg = server.config.mariadb
                port = int(cfg.port)
                if not 0 < port < 65536:
                    port = 8306
                return self.send_json(200, {
                    "enabled": bool(cfg.enabled),
                    "host": cfg.host,
                    "port": port,
                    "user": cfg.user,
                    "database": cfg.database,
                    "passwordSet": bool(cfg.password),
                    "backend": store.backend,
                    "dbPath": store.path,
                    "lastError": getattr(store, "last_error", ""),
                })
            if seg == ["mqtt", "status"]:
                status = server.mqtt.status() if server.mqtt is not None else {"enabled": False, "connected": False}
                try:
                    status["recordCount"] = store.count_inference_records()
                except Exception:
                    status["recordCount"] = 0
                try:
                    status["humanPending"] = server.human.pending_count()
                    status["humanEnabled"] = bool(server.human.enabled)
                except Exception:
                    status["humanPending"] = 0
                return self.send_json(200, status)
            if seg == ["human", "tasks"]:
                return self.send_json(200, server.human.list_tasks())
            if seg == ["spaces"]:
                return self.send_json(200, {"spaces": server.spaces.list_dto()})
            if seg == ["model-cards", "presets"]:
                return self.send_json(200, {"presets": server.spaces.cards.presets()})
            if len(seg) == 3 and seg[0] == "spaces" and seg[2] in {
                "model.json", "weights.bin", "train_config.json", "model_card.json",
            }:
                space = server.spaces.get(seg[1])
                if space is None:
                    return self.bad("Space 不存在", 404)
                filename = seg[2]
                path = (space.dir / filename) if filename == "model_card.json" else (space.model_dir / filename)
                if not path.is_file():
                    return self.bad(f"Space 缺少 {filename}", 404)
                mime = "application/octet-stream" if filename == "weights.bin" else "application/json; charset=utf-8"
                return self.send_bytes(200, mime, path.read_bytes())
            if len(seg) == 3 and seg[0] == "spaces" and seg[2] == "card":
                try:
                    card = server.spaces.card(seg[1])
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 404)
                if card is None:
                    return self.bad("该模型暂无卡片，可调用卡片生成接口补生成", 404)
                return self.send_json(200, {"ok": True, "card": card})
            if len(seg) == 3 and seg[0] == "spaces" and seg[2] == "card.md":
                try:
                    text = server.spaces.card_markdown(seg[1])
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 404)
                if text is None:
                    return self.bad("该模型暂无卡片", 404)
                return self.send_text(200, "text/markdown; charset=utf-8", text)
            if seg == ["checkpoints"]:
                return self.send_json(200, {"checkpoints": server.checkpoints.list()})
            if len(seg) == 2 and seg[0] == "checkpoints":
                cp = server.checkpoints.get(seg[1])
                if not cp:
                    return self.bad("断点不存在", 404)
                return self.send_json(200, cp)
            if len(seg) == 3 and seg[0] == "checkpoints" and seg[2] in {
                "model.json", "weights.bin", "train_config.json",
            }:
                run_id = seg[1]
                try:
                    manifest = server.checkpoints.manifest(run_id)
                except ValueError as exc:
                    return self.bad(str(exc), 400)
                if manifest is None:
                    return self.bad("训练断点不存在", 404)
                if seg[2] == "weights.bin":
                    data = server.checkpoints.artifact(run_id, "weights.bin")
                    if data is None:
                        return self.bad("断点缺少 weights.bin", 404)
                    return self.send_bytes(200, "application/octet-stream", data)
                if seg[2] == "train_config.json":
                    return self.send_json(200, {
                        "task": manifest.get("task"),
                        "arch": manifest.get("arch"),
                        "detArch": manifest.get("detArch"),
                        "segArch": manifest.get("segArch"),
                        "inputSize": manifest.get("inputSize"),
                        "classes": manifest.get("classes") or [],
                        "config": manifest.get("config") or {},
                        "metrics": manifest.get("metrics") or [],
                        "history": manifest.get("history") or [],
                        "status": manifest.get("status"),
                    })
                topology = manifest.get("modelTopology")
                if not isinstance(topology, dict):
                    return self.bad("该断点缺少模型结构快照（modelTopology）", 409)
                model_json = {
                    "format": "layers-model",
                    "generatedBy": f"tfjs {manifest.get('tfjsVersion') or ''}".strip(),
                    "convertedBy": None,
                    "modelTopology": topology,
                    "weightsManifest": [{
                        "paths": ["weights.bin"],
                        "weights": manifest.get("weightsSpecs") or [],
                    }],
                }
                return self.send_bytes(
                    200, "application/json; charset=utf-8",
                    json.dumps(model_json, ensure_ascii=False).encode("utf-8"),
                )
            if len(seg) == 3 and seg[:2] == ["human", "tasks"]:
                task = server.human.get_task(int(seg[2]))
                if not task:
                    return self.bad("人工处理任务不存在", 404)
                return self.send_json(200, task)
            if len(seg) == 4 and seg[:2] == ["human", "tasks"] and seg[3] == "image":
                image = server.human.get_image(int(seg[2]))
                if not image:
                    return self.bad("人工处理任务不存在", 404)
                return self.send_bytes(200, image[1], image[0])
            if seg == ["datasets"]:
                return self.send_json(200, {"datasets": [dataset_dto(r) for r in store.list_datasets()]})
            if seg == ["cameras"]:
                dataset_id = int(q("dataset", "0") or 0)
                seen = []
                for name in server.config.camera_names:
                    if name not in seen:
                        seen.append(name)
                if dataset_id:
                    for name in store.distinct_cameras(dataset_id):
                        if name not in seen:
                            seen.append(name)
                return self.send_json(200, {"cameras": seen})
            if len(seg) == 2 and seg[0] == "datasets":
                dataset = store.get_dataset(int(seg[1]))
                if not dataset:
                    return self.bad("数据集不存在", 404)
                dto = dataset_dto(dataset)
                dto["classes"] = [class_dto(c) for c in store.list_classes(int(seg[1]))]
                return self.send_json(200, dto)
            if len(seg) == 3 and seg[0] == "datasets" and seg[2] == "classes":
                return self.send_json(200, {"classes": [class_dto(c) for c in store.list_classes(int(seg[1]))]})
            if len(seg) == 3 and seg[0] == "datasets" and seg[2] == "images":
                page = int(q("page", "1") or 1)
                size = int(q("size", "60") or 60)
                annotated = int(q("annotated", "-1") or -1)
                result = store.list_images(int(seg[1]), page, size, annotated, q("camera"))
                suffix = f"?token={server.config.token}" if server.config.token else ""
                for item in result["items"]:
                    item["thumbUrl"] = f"/api/images/{item['id']}/thumb{suffix}"
                    item["rawUrl"] = f"/api/images/{item['id']}/raw{suffix}"
                return self.send_json(200, _camel(result))
            if len(seg) == 3 and seg[0] == "images" and seg[2] in {"thumb", "raw", "display", "xany"}:
                image_id = int(seg[1])
                if seg[2] == "thumb":
                    thumb = store.get_thumb(image_id)
                    if not thumb:
                        data, mime = store.get_image_data(image_id)
                        if not data:
                            return self.bad("图片不存在", 404)
                        thumb = make_thumb(data, server.config.thumb_max_edge)
                        if not thumb:
                            return self.bad("缩略图生成失败", 500)
                        w, h = _image_size_fast(thumb)
                        store.save_thumb(image_id, w, h, thumb)
                    return self.send_bytes(200, "image/jpeg", thumb)
                if seg[2] == "raw":
                    data, mime = store.get_image_data(image_id)
                    if not data:
                        return self.bad("图片不存在", 404)
                    return self.send_bytes(200, mime, data)
                if seg[2] == "display":
                    data, mime = store.get_image_data(image_id)
                    if not data:
                        return self.bad("图片不存在", 404)
                    out, out_mime = make_display_image(data, mime)
                    return self.send_bytes(200, out_mime, out)
                text, _, _ = store.get_annotation_json(image_id)
                if text is None:
                    return self.bad("该图片尚无标注", 404)
                return self.send_text(200, "application/json; charset=utf-8", text)
            if len(seg) == 3 and seg[0] == "datasets" and seg[2] == "snapshots":
                dataset_id = int(seg[1])
                if not store.get_dataset(dataset_id):
                    return self.bad("数据集不存在", 404)
                state = store.dataset_snapshot_state(dataset_id)
                rows = store.list_dataset_snapshots(dataset_id)
                return self.send_json(200, {
                    "snapshots": [snapshot_dto(r, state["digest"]) for r in rows],
                    "currentDigest": state["digest"],
                    "imageCount": state["image_count"],
                    "annotatedCount": state["annotated_count"],
                })
            if len(seg) == 2 and seg[0] == "dataset-snapshots":
                row = store.get_dataset_snapshot(int(seg[1]))
                if not row:
                    return self.bad("快照不存在", 404)
                state = store.dataset_snapshot_state(int(row["dataset_id"]))
                return self.send_json(200, snapshot_dto(row, state["digest"]))
            if len(seg) == 3 and seg[0] == "dataset-snapshots" and seg[2] == "compare":
                result = store.compare_dataset_snapshot(int(seg[1]))
                if not result:
                    return self.bad("快照不存在", 404)
                return self.send_json(200, {
                    "changed": result["changed"],
                    "snapshot": snapshot_dto(result["snapshot"]),
                    "current": _camel(result["current"]),
                    "delta": _camel(result["delta"]),
                })
            if seg == ["training-runs"]:
                return self.send_json(200, {"runs": [training_run_dto(r) for r in store.list_training_runs()]})
            if len(seg) == 2 and seg[0] == "training-runs":
                row = store.get_training_run(int(seg[1]))
                if not row:
                    return self.bad("训练记录不存在", 404)
                dto = training_run_dto(row)
                dto["history"] = _json_list(row.get("history_json"))
                return self.send_json(200, dto)
            if len(seg) == 3 and seg[0] == "training-runs" and seg[2] == "train_config.json":
                row = store.get_training_run(int(seg[1]))
                if not row:
                    return self.bad("训练记录不存在", 404)
                dto = training_run_dto(row)
                dto["history"] = _json_list(row.get("history_json"))
                return self.send_json(200, dto)
            if len(seg) == 3 and seg[0] == "training-runs" and seg[2] in {"model.json", "weights.bin"}:
                payload = store.get_training_run_payload(int(seg[1]))
                if payload is None:
                    return self.bad("训练记录不存在", 404)
                if seg[2] == "model.json":
                    return self.send_bytes(200, "application/json; charset=utf-8", payload[0].encode("utf-8"))
                return self.send_bytes(200, "application/octet-stream", payload[1])
            if len(seg) == 2 and seg[0] == "tasks":
                task = store.get_task(int(seg[1]))
                if not task:
                    return self.bad("任务不存在", 404)
                return self.send_json(200, task_dto(task))
            if len(seg) == 2 and seg[0] == "report" and seg[1] == "image":
                return self.bad("未找到检测图片", 404)
            if len(seg) == 2 and seg[0] == "report" and seg[1] == "link":
                cycle = q("cycle")
                return self.send_json(200, {"annotatorUrl": f"{server.base_url}/annotator?src=report:{cycle}:0", "cycle": cycle, "seq": 0})
            self.bad("接口不存在：/" + "/".join(seg), 404)

        # ---- API 写 ----
        def apply_mariadb(self):
            """应用设置页提交的 MariaDB 参数：持久化后立即重连，失败回退本机 SQLite。"""
            body = self.body_json()
            store = server.store
            cfg = server.config.mariadb
            if body.get("enabled") is False:
                cfg.enabled = False
                try:
                    store.reconnect()
                except Exception as exc:  # noqa: BLE001
                    log_error("切换本机 SQLite 失败", exc)
                    return self.send_json(200, {
                        "ok": False,
                        "backend": store.backend,
                        "dbPath": store.path,
                        "enabled": False,
                        "message": f"切换本机 SQLite 失败：{exc}",
                    })
                save_config(server.config)
                log_info("数据库已切换到本机 SQLite")
                return self.send_json(200, {
                    "ok": True,
                    "backend": store.backend,
                    "dbPath": store.path,
                    "enabled": False,
                    "message": "已切换到本机 SQLite",
                })

            host = str(body.get("host") or "").strip()
            user = str(body.get("user") or "").strip()
            if not host:
                return self.bad("MariaDB 主机地址不能为空")
            if not user:
                return self.bad("MariaDB 用户名不能为空")
            try:
                port = int(body.get("port") or cfg.port)
            except (TypeError, ValueError):
                return self.bad("MariaDB 端口必须是数字")
            if not 0 < port < 65536:
                return self.bad("MariaDB 端口超出范围")
            database = str(body.get("database") or "").strip() or server.config.database_name_prefix
            password = body.get("password")

            cfg.enabled = True
            cfg.host = host
            cfg.port = port
            cfg.user = user
            cfg.database = database
            # 密码留空表示沿用当前密码，避免设置页回填明文密码
            if isinstance(password, str) and password:
                cfg.password = password
            # 先持久化，保证训练机重启后仍按填写的地址重试
            save_config(server.config)
            try:
                store.reconnect()
            except Exception as exc:  # noqa: BLE001
                log_error("MariaDB 连接失败，本次回退本机 SQLite", exc)
                cfg.enabled = False
                try:
                    store.reconnect()
                except Exception:  # noqa: BLE001
                    pass
                cfg.enabled = True
                save_config(server.config)
                return self.send_json(200, {
                    "ok": False,
                    "backend": store.backend,
                    "dbPath": store.path,
                    "enabled": True,
                    "message": f"连接失败，已回退本机 SQLite：{exc}",
                })

            ok = store.backend == "mariadb"
            if ok:
                log_info(f"MariaDB 已连接：{store.path}")
                message = "MariaDB 连接成功"
            else:
                message = f"连接失败，已回退本机 SQLite：{getattr(store, 'last_error', '') or '未知错误'}"
                log_warning(message)
            return self.send_json(200, {
                "ok": ok,
                "backend": store.backend,
                "dbPath": store.path,
                "enabled": True,
                "lastError": getattr(store, "last_error", ""),
                "message": message,
            })

        def route_api_write(self, seg: list[str], method: str):
            store = server.store
            if seg[:1] == ["sam3"]:
                return self.route_sam3_write(seg, method)
            if seg == ["mariadb"] and method == "POST":
                return self.apply_mariadb()
            if seg == ["cli"] and method == "POST":
                body = self.body_json()
                try:
                    result = server.cli.execute(body)
                except Exception as exc:  # noqa: BLE001
                    return self.send_json(400, {"ok": False, "error": str(exc)})
                return self.send_json(200, result)
            if seg == ["spaces", "import"] and method == "POST":
                body = self.body_json()
                try:
                    space = server.spaces.import_space(body)
                except Exception as exc:  # noqa: BLE001
                    return self.bad(f"Space 导入失败：{exc}", 400)
                self.sync_space_subscriptions()
                return self.send_json(200, {"ok": True, "space": space, "message": "Space 已发布"})
            if len(seg) == 3 and seg[0] == "spaces" and method == "POST":
                body = self.body_json()
                try:
                    if seg[2] == "enable":
                        space = server.spaces.set_enabled(seg[1], bool(body.get("enabled")))
                    elif seg[2] == "params":
                        space = server.spaces.set_params(seg[1], body.get("params") or {})
                    elif seg[2] == "reload":
                        space = server.spaces.reload(seg[1])
                    elif seg[2] == "test":
                        return self.send_json(200, server.spaces.test_inference(seg[1], body))
                    else:
                        return self.bad("接口不存在", 404)
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 400)
                self.sync_space_subscriptions()
                return self.send_json(200, {"ok": True, "space": space, "message": "已更新"})
            if len(seg) == 3 and seg[0] == "spaces" and seg[2] == "card" and method == "PUT":
                body = self.body_json()
                try:
                    card = server.spaces.update_card(seg[1], body)
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 400)
                return self.send_json(200, {"ok": True, "card": card, "message": "模型卡片已保存"})
            if len(seg) == 4 and seg[0] == "spaces" and seg[2] == "card" and seg[3] == "regenerate" and method == "POST":
                try:
                    card = server.spaces.regenerate_card(seg[1])
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 400)
                return self.send_json(200, {"ok": True, "card": card, "message": "模型卡片已生成"})
            if len(seg) == 2 and seg[0] == "spaces" and method == "DELETE":
                try:
                    server.spaces.delete(seg[1])
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 404)
                self.sync_space_subscriptions()
                return self.send_json(200, {"ok": True, "message": "Space 已删除"})
            if seg == ["checkpoints"] and method == "POST":
                body = self.body_json()
                try:
                    cp = server.checkpoints.save(body.get("runId"), body)
                except Exception as exc:  # noqa: BLE001
                    return self.bad(f"断点保存失败：{exc}", 400)
                return self.send_json(200, {"ok": True, "checkpoint": cp})
            if len(seg) == 2 and seg[0] == "dataset-snapshots" and method == "DELETE":
                ok = store.delete_dataset_snapshot(int(seg[1]))
                return self.send_json(
                    200 if ok else 404,
                    {"ok": ok, "id": int(seg[1]), "message": "已删除" if ok else "快照不存在"},
                )
            if len(seg) == 2 and seg[0] == "checkpoints" and method == "DELETE":
                try:
                    server.checkpoints.delete(seg[1])
                except Exception as exc:  # noqa: BLE001
                    return self.bad(str(exc), 404)
                return self.send_json(200, {"ok": True, "message": "断点已删除"})
            if len(seg) == 3 and seg[0] == "checkpoints" and seg[2] == "status" and method == "POST":
                body = self.body_json()
                cp = server.checkpoints.set_status(seg[1], body.get("status"))
                if not cp:
                    return self.bad("断点不存在", 404)
                return self.send_json(200, {"ok": True, "checkpoint": cp})
            if seg == ["training-runs"] and method == "POST":
                body = self.body_json()
                model_json = body.get("modelJson")
                if isinstance(model_json, dict):
                    model_json = json.dumps(model_json, ensure_ascii=False)
                if not isinstance(model_json, str) or not model_json.strip():
                    return self.bad("缺少 modelJson")
                weights_b64 = body.get("weightsBase64") or ""
                try:
                    weights = base64.b64decode(weights_b64, validate=False) if weights_b64 else b""
                except Exception as exc:  # noqa: BLE001
                    return self.bad(f"weightsBase64 不是合法 Base64：{exc}")
                try:
                    run_id = store.save_training_run(body, model_json, weights)
                except Exception as exc:  # noqa: BLE001
                    log_error("训练历史保存失败", exc)
                    return self.bad(f"训练历史保存失败：{exc}")
                return self.send_json(200, {"ok": True, "id": run_id, "message": "模型已保存到数据库"})
            if len(seg) == 2 and seg[0] == "training-runs" and method == "DELETE":
                ok = store.delete_training_run(int(seg[1]))
                return self.send_json(200 if ok else 404, {"ok": ok, "id": int(seg[1]), "message": "已删除" if ok else "训练记录不存在"})
            if seg == ["datasets"] and method == "POST":
                body = self.body_json()
                if not str(body.get("name") or "").strip():
                    return self.bad("数据集名称不能为空")
                try:
                    new_id = store.create_dataset(body.get("name"), body.get("description"), body.get("defaultTool"))
                    return self.send_json(200, {"ok": True, "id": new_id, "message": "已创建"})
                except Exception as exc:  # noqa: BLE001
                    return self.bad(f"创建失败：名称可能已存在（{exc}）")
            if seg == ["annotations"] and method == "POST":
                return self.save_annotation()
            if len(seg) == 4 and seg[:2] == ["human", "tasks"] and seg[3] == "annotate" and method == "POST":
                return self.save_human_annotation(int(seg[2]))
            if len(seg) == 2 and seg[0] == "annotations" and method == "DELETE":
                store.delete_annotation(int(seg[1]))
                return self.send_json(200, {"ok": True, "id": int(seg[1]), "message": "标注已清空"})
            if seg == ["datasets", "builtin"] and method == "POST":
                from . import builtin_datasets

                body = self.body_json()
                try:
                    result = builtin_datasets.seed(store, force=bool(body.get("force")))
                    return self.send_json(200, {"ok": True, "datasets": result, "message": "内置示例数据集已就绪"})
                except Exception as exc:  # noqa: BLE001
                    return self.bad(f"生成内置示例数据集失败：{exc}")
            if len(seg) >= 2 and seg[0] == "datasets":
                dataset_id = int(seg[1])
                if len(seg) == 2 and method == "PUT":
                    body = self.body_json()
                    if not str(body.get("name") or "").strip():
                        return self.bad("数据集名称不能为空")
                    ok = store.update_dataset(dataset_id, body.get("name"), body.get("description"), body.get("defaultTool"))
                    return self.send_json(200 if ok else 404, {"ok": ok, "id": dataset_id, "message": "已保存" if ok else "数据集不存在"})
                if len(seg) == 2 and method == "DELETE":
                    ok = store.soft_delete_dataset(dataset_id)
                    return self.send_json(200 if ok else 404, {"ok": ok, "id": dataset_id, "message": "已删除" if ok else "数据集不存在"})
                if len(seg) == 3 and seg[2] == "classes" and method == "POST":
                    return self.save_classes(dataset_id)
                if len(seg) == 4 and seg[2] == "classes" and method == "DELETE":
                    ok = store.delete_class(dataset_id, int(seg[3]))
                    return self.send_json(200 if ok else 404, {"ok": ok, "id": int(seg[3]), "message": "已删除" if ok else "类别不存在"})
                if len(seg) == 4 and seg[2] == "images" and seg[3] == "scan" and method == "POST":
                    return self.start_scan(dataset_id)
                if len(seg) == 4 and seg[2] == "images" and seg[3] == "import-report" and method == "POST":
                    return self.start_import_report(dataset_id)
                if len(seg) == 4 and seg[2] == "images" and method == "DELETE":
                    ok = store.delete_image(dataset_id, int(seg[3]))
                    return self.send_json(200 if ok else 404, {"ok": ok, "id": int(seg[3]), "message": "已移除" if ok else "图片不存在"})
                if len(seg) == 3 and seg[2] == "snapshots" and method == "POST":
                    body = self.body_json()
                    try:
                        row = store.create_dataset_snapshot(
                            dataset_id, body.get("name") or "", body.get("note") or ""
                        )
                    except ValueError as exc:
                        return self.bad(str(exc), 404)
                    except Exception as exc:  # noqa: BLE001
                        return self.bad(f"创建快照失败：{exc}")
                    return self.send_json(200, {
                        "ok": True,
                        "snapshot": snapshot_dto(row, str(row.get("digest") or "")),
                        "message": "快照已创建",
                    })
                if len(seg) == 3 and seg[2] == "export" and method == "POST":
                    return self.start_export(dataset_id)
            self.bad("接口不存在：/" + "/".join(seg), 404)

        def save_classes(self, dataset_id: int):
            body = self.body_json()
            rows = []
            if body.get("classes"):
                rows = [c for c in body.get("classes") if str(c.get("name") or "").strip()]
            elif body.get("class"):
                rows = store.list_classes(dataset_id)
                rows.append(body.get("class"))
            else:
                return self.bad("类别清单为空")
            store.replace_classes(dataset_id, rows)
            return self.send_json(200, {"ok": True, "id": dataset_id, "message": "类别已保存"})

        def save_annotation(self):
            store = server.store
            body = self.body_json()
            image_id = int(body.get("imageId") or 0)
            if image_id <= 0:
                return self.bad("参数无效：缺少 imageId")
            image = store.get_image(image_id)
            if not image:
                return self.bad("图片不存在", 404)
            xany = body.get("xanyJson")
            if isinstance(xany, str):
                xany = json.loads(xany)
            if not isinstance(xany, dict):
                return self.bad("缺少标注 JSON")
            dataset_id = int(body.get("datasetId") or 0) or int(image["dataset_id"])
            if int(image["dataset_id"]) != dataset_id:
                return self.bad("图片不属于该数据集")
            shapes = xany.get("shapes") or []
            shape_count = len(shapes) if isinstance(shapes, list) else 0
            classify = body.get("classifyLabel") or ""
            if not classify and isinstance(xany.get("flags"), dict):
                classify = xany["flags"].get("classify") or ""
            store.save_annotation(image_id, dataset_id, gzip_text(json.dumps(xany, ensure_ascii=False, separators=(",", ":"))), shape_count, classify, "web")
            self.send_json(200, {"ok": True, "imageId": image_id, "shapeCount": shape_count, "classifyLabel": classify})

        def save_human_annotation(self, task_id: int):
            body = self.body_json()
            xany = body.get("xanyJson")
            if isinstance(xany, str):
                try:
                    xany = json.loads(xany)
                except Exception:
                    return self.bad("标注 JSON 不是合法 JSON")
            if not isinstance(xany, dict):
                return self.bad("缺少标注 JSON")
            result = server.human.annotate(task_id, xany, str(body.get("classifyLabel") or ""))
            return self.send_json(200 if result.get("ok") else 409, result)

        def start_scan(self, dataset_id: int):
            store = server.store
            if not store.get_dataset(dataset_id):
                return self.bad("数据集不存在", 404)
            body = self.body_json()
            if not str(body.get("rootFolder") or "").strip():
                body["rootFolder"] = server.config.image_scan_root
            active = store.find_active_task(dataset_id, "scan")
            if active:
                return self.send_json(200, {"ok": True, "id": active, "message": "已有扫描任务进行中"})
            task_id = store.create_task(dataset_id, "scan", "", "", 0)
            tasks.start_background(tasks.run_scan, store, server.config, dataset_id, task_id, body)
            return self.send_json(200, {"ok": True, "id": task_id, "message": "扫描任务已开始"})

        def start_import_report(self, dataset_id: int):
            store = server.store
            if not store.get_dataset(dataset_id):
                return self.bad("数据集不存在", 404)
            body = self.body_json()
            active = store.find_active_task(dataset_id, "import")
            if active:
                return self.send_json(200, {"ok": True, "id": active, "message": "已有导入任务进行中"})
            task_id = store.create_task(dataset_id, "import", "", "", 0)
            tasks.start_background(tasks.run_import_report, store, dataset_id, task_id, body)
            return self.send_json(200, {"ok": True, "id": task_id, "message": "导入任务已开始"})

        def start_export(self, dataset_id: int):
            store = server.store
            if not store.get_dataset(dataset_id):
                return self.bad("数据集不存在", 404)
            body = self.body_json()
            if not body.get("format"):
                body["format"] = "xanylabeling"
            total = len(store.list_image_metas(dataset_id, False))
            task_id = store.create_task(dataset_id, "export", body.get("format"), "", total)
            tasks.start_background(tasks.run_export, store, server.config, dataset_id, task_id, body)
            return self.send_json(200, {"ok": True, "id": task_id, "message": "导出任务已开始"})

    return Handler


def _image_size_fast(data: bytes) -> tuple[int, int]:
    from .image_utils import image_size

    return image_size(data)


def _json_load(text: Any, default: Any) -> Any:
    try:
        if isinstance(text, str) and text.strip():
            return json.loads(text)
    except Exception:  # noqa: BLE001
        pass
    return default


def _json_list(text: Any) -> list[Any]:
    value = _json_load(text, [])
    return value if isinstance(value, list) else []


def training_run_dto(row: dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    data["classes"] = _json_load(data.pop("classes_json", ""), [])
    data["config"] = _json_load(data.pop("config_json", ""), {})
    data["metrics"] = _json_load(data.pop("metrics_json", ""), {})
    data["historyLength"] = len(_json_list(data.pop("history_json", "")))
    return _camel(data)


def dataset_dto(row: dict[str, Any]) -> dict[str, Any]:
    return _camel(row)


def class_dto(row: dict[str, Any]) -> dict[str, Any]:
    return _camel(row)


def snapshot_dto(row: dict[str, Any], current_digest: str = "") -> dict[str, Any]:
    data = dict(row)
    data["class_counts"] = _json_list(data.pop("class_counts_json", ""))
    data["split_counts"] = _json_load(data.pop("split_json", ""), {})
    digest = str(data.get("digest") or "")
    data["short_digest"] = digest[:12]
    data["changed"] = bool(current_digest) and digest != current_digest
    return _camel(data)


def task_dto(row: dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    data["total"] = data.pop("image_total", 0)
    data["done"] = data.pop("image_done", 0)
    return _camel(data)
