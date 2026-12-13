"""MQTT 推理服务：订阅 segment / classify / locate 三个 raw 主题并同步发布结果。"""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from . import __version__
from .app_log import log_error, log_info, log_warning
from .config import ServiceConfig
from .database import DatasetStore
from .inference import is_builtin_test_request, run_inference

WRAPPER_ID_KEY = "_mqtt_id"


class MqttInferenceService:
    def __init__(self, config: ServiceConfig, store: DatasetStore, spaces: Any = None):
        self.config = config
        self.store = store
        self.spaces = spaces
        mqtt_config = config.mqtt
        self._topics: dict[str, str] = {
            "segment": (mqtt_config.topics or {}).get("segment", "/justsmart/edgeintelligence/segment/raw"),
            "classify": (mqtt_config.topics or {}).get("classify", "/justsmart/edgeintelligence/classify/raw"),
            "locate": (mqtt_config.topics or {}).get("locate", "/justsmart/edgeintelligence/locate/raw"),
        }
        # CLI 命令主题：与推理主题分开处理，避免被当成模型任务路由。
        self._cli_topic = (mqtt_config.topics or {}).get(
            "cli", "/justsmart/edgeintelligence/cli/raw"
        )
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="InferenceWorker")
        self._client: Any = None
        self._connected = False
        self._last_error = ""
        self._client_id = f"{mqtt_config.client_id_prefix}-{uuid.uuid4().hex[:8]}"
        self._subscribed: set[str] = set()
        # 人工处理队列由 main 注入；enabled 时除 _test 请求外都转人工标注。
        self.human: Any = None
        # CLI 命令执行器由 main 注入（DatasetServer.cli）。
        self.cli: Any = None

    @property
    def cli_topic(self) -> str:
        return self._cli_topic

    # ------------- 生命周期 -------------

    def start(self) -> bool:
        if not self.config.mqtt.enabled:
            log_info("MQTT 推理服务未启用")
            return False
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"paho-mqtt 未安装：{exc}"
            log_warning(self._last_error)
            return False

        try:
            client = mqtt.Client(
                mqtt.CallbackAPIVersion.VERSION2,
                client_id=self._client_id,
                clean_session=True,
            )
            if self.config.mqtt.username:
                client.username_pw_set(self.config.mqtt.username, self.config.mqtt.password or None)
            client.reconnect_delay_set(min_delay=1, max_delay=30)
            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            self._client = client
            client.connect_async(self.config.mqtt.host, int(self.config.mqtt.port), int(self.config.mqtt.keepalive))
            client.loop_start()
            log_info(f"MQTT 推理服务启动：{self.config.mqtt.host}:{self.config.mqtt.port} topics={list(self._topics.values())}")
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"MQTT 启动失败：{exc}"
            log_error(self._last_error, exc)
            return False

    def stop(self) -> None:
        client = self._client
        if client is not None:
            try:
                client.loop_stop()
                client.disconnect()
            except Exception:
                pass
        self._client = None
        self._connected = False
        self._executor.shutdown(wait=False)

    def _all_topics(self) -> set[str]:
        topics = set(self._topics.values())
        topics.add(self._cli_topic)
        if self.spaces is not None:
            topics.update(self.spaces.topics())
        return topics

    def refresh_space_subscriptions(self) -> None:
        """Space 启用/停用后同步订阅，避免重启 MQTT 客户端。"""
        client = self._client
        if client is None or not self._connected:
            return
        try:
            wanted = self._all_topics()
            for topic in self._subscribed - wanted:
                client.unsubscribe(topic)
            for topic in wanted - self._subscribed:
                client.subscribe(topic, qos=int(self.config.mqtt.qos))
            self._subscribed = wanted
            log_info("MQTT 已同步推理主题：" + ", ".join(sorted(wanted)))
        except Exception as exc:  # noqa: BLE001
            log_error("MQTT 同步 Space 主题失败", exc)

    def status(self) -> dict[str, Any]:
        result = {
            "enabled": bool(self.config.mqtt.enabled),
            "connected": self._connected,
            "host": self.config.mqtt.host,
            "port": self.config.mqtt.port,
            "clientId": self._client_id,
            "qos": self.config.mqtt.qos,
            "topics": dict(self._topics),
            "cliTopic": self._cli_topic,
            "databaseNamePrefix": self.config.database_name_prefix,
            "recordTable": self.store.inference_table(),
            "lastError": self._last_error,
        }
        if self.spaces is not None:
            result["spaceTopics"] = sorted(self.spaces.topics())
            result["spaces"] = self.spaces.summary()
        return result

    # ------------- paho 回调 -------------

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        try:
            if int(getattr(reason_code, "value", reason_code)) != 0:
                self._connected = False
                self._last_error = f"MQTT 连接被拒绝：{reason_code}"
                log_warning(self._last_error)
                return
            self._connected = True
            self._last_error = ""
            topics = self._all_topics()
            for topic in topics:
                client.subscribe(topic, qos=int(self.config.mqtt.qos))
            self._subscribed = set(topics)
            log_info("MQTT 已连接并订阅推理主题：" + ", ".join(sorted(topics)))
        except Exception as exc:  # noqa: BLE001
            log_error("MQTT 订阅失败", exc)

    def _on_disconnect(self, client, userdata, flags, reason_code, properties=None):
        self._connected = False
        self._subscribed = set()
        if int(getattr(reason_code, "value", reason_code) or 0) != 0:
            log_warning(f"MQTT 连接断开：{reason_code}，将自动重连")

    def _on_message(self, client, userdata, message):
        topic = str(message.topic)
        payload = bytes(message.payload or b"")
        self._executor.submit(self._handle_safely, topic, payload, None)

    # ------------- 业务处理 -------------

    def publish_response(self, topic: str, request_id: str, response: dict[str, Any]) -> dict[str, Any]:
        """供人工处理队列在标注完成/超时后回执，复用统一的发布逻辑。"""
        return self._respond(topic, request_id, response, None)

    def _handle_safely(self, topic: str, payload: bytes, publish: Optional[Callable[[str, str, int], Any]]) -> None:
        try:
            self.handle_message(topic, payload, publish)
        except Exception as exc:  # noqa: BLE001
            log_error(f"MQTT 消息处理失败 topic={topic}", exc)

    def _task_for_topic(self, topic: str) -> str:
        for task, mapped in self._topics.items():
            if mapped == topic:
                return task
        return ""

    def handle_message(self, topic: str, payload: bytes | str,
                       publish: Optional[Callable[[str, str, int], Any]] = None) -> Optional[dict[str, Any]]:
        """处理一条请求消息并返回响应；publish 为空时只处理不发送（便于测试）。"""
        started_text = payload.decode("utf-8", "ignore") if isinstance(payload, bytes) else str(payload)
        request_id = ""
        is_cli = topic == self._cli_topic
        try:
            body = json.loads(started_text) if started_text.strip() else {}
        except Exception:
            if not is_cli:
                return self._respond(topic, "", self._error_response("", "请求不是合法 JSON"), publish)
            # CLI 主题允许直接发送纯文本命令行，例如 "status" 或 "infer demo a.jpg"
            body = {"line": started_text.strip()}

        if not isinstance(body, dict):
            if not is_cli:
                return self._respond(topic, "", self._error_response("", "请求必须是 JSON 对象"), publish)
            body = {"line": started_text.strip()}

        if body.get("payload") is not None and isinstance(body.get("payload"), str):
            request_id = str(body.get(WRAPPER_ID_KEY) or "")
            try:
                inner = json.loads(body["payload"])
            except Exception:
                return self._respond(topic, request_id, self._error_response("", "payload 不是合法 JSON"), publish)
            if not isinstance(inner, dict):
                return self._respond(topic, request_id, self._error_response("", "payload 必须是 JSON 对象"), publish)
            body = inner
        else:
            request_id = str(body.get(WRAPPER_ID_KEY) or "")

        # 回执也在同一主题发布，必须忽略，否则 CLI 主题会把自己的响应当命令再执行一次。
        flags = body.get("flags")
        if isinstance(flags, dict) and flags.get("isResponse"):
            return None

        if is_cli:
            return self._handle_cli(topic, body, request_id, publish)

        space = self.spaces.route(topic) if self.spaces is not None else None
        if space is not None:
            # Space 主题优先于人工队列与经典推理；禁用/加载失败由 Space 自己回执。
            response = self.spaces.handle(space, body, topic)
            response["flags"]["requestId"] = request_id or None
            self._record(space.task, topic, request_id, body, response)
            return self._respond(topic, request_id, response, publish)

        task = str(body.get("task") or "").strip().lower() or self._task_for_topic(topic)
        if task not in {"segment", "classify", "locate"}:
            return self._respond(topic, request_id, self._error_response(
                str(body.get("imageHash") or ""), f"无法识别任务，topic={topic}"), publish)

        if self.human is not None and self.human.enabled and not is_builtin_test_request(body):
            # 暂未接入模型：真实请求进入人工处理队列，由操作员在倒计时内标注后回执。
            submitted = self.human.submit(task, topic, request_id, body)
            if submitted is None:
                return self._respond(topic, request_id, self._error_response(
                    str(body.get("imageHash") or ""), "人工处理请求缺少可解码的 imageData"), publish)
            return None

        response = run_inference(task, body, self.config.mqtt.return_image_data)
        response["flags"]["topic"] = topic
        response["flags"]["requestId"] = request_id or None
        self._record(task, topic, request_id, body, response)
        return self._respond(topic, request_id, response, publish)

    def _handle_cli(self, topic: str, body: dict[str, Any], request_id: str,
                    publish: Optional[Callable[[str, str, int], Any]]) -> dict[str, Any]:
        """执行 CLI 命令并回执 JSON，主题与推理主题共用包装格式。"""
        started = time.time()
        command = str(body.get("command") or body.get("cmd") or "")
        if not command and isinstance(body.get("line"), str):
            command = body["line"].strip().split(" ")[0]
        try:
            if self.cli is None:
                raise RuntimeError("CLI 未初始化")
            response = self.cli.execute(body)
        except Exception as exc:  # noqa: BLE001
            response = {"ok": False, "command": command, "error": str(exc)}
        response["command"] = response.get("command") or command
        response["elapsedMs"] = int((time.time() - started) * 1000)
        response["topic"] = topic
        response["version"] = __version__
        response["flags"] = {
            "task": "cli",
            "isResponse": True,
            "status": "ok" if response.get("ok") else "failed",
            "command": response["command"],
            "elapsedMs": response["elapsedMs"],
        }
        log_info(
            f"MQTT CLI 命令 {response['command'] or '<空>'} → "
            + ("ok" if response.get("ok") else f"failed：{response.get('error')}")
        )
        return self._respond(topic, request_id, response, publish)

    def _respond(self, topic: str, request_id: str, response: dict[str, Any],
                 publish: Optional[Callable[[str, str, int], Any]]) -> dict[str, Any]:
        text = json.dumps(response, ensure_ascii=False)
        outbound = text
        if request_id:
            outbound = json.dumps({WRAPPER_ID_KEY: request_id, "payload": text}, ensure_ascii=False)
        if publish is not None:
            try:
                publish(topic, outbound, int(self.config.mqtt.qos))
            except Exception as exc:  # noqa: BLE001
                log_error(f"MQTT 发布失败 topic={topic}", exc)
        elif self._client is not None and self._connected:
            try:
                self._client.publish(topic, outbound, qos=int(self.config.mqtt.qos))
            except Exception as exc:  # noqa: BLE001
                log_error(f"MQTT 发布失败 topic={topic}", exc)
        return response

    def _error_response(self, image_hash: str, message: str) -> dict[str, Any]:
        return {
            "imageHash": image_hash,
            "version": __version__,
            "flags": {
                "task": "",
                "engine": "classical",
                "isResponse": True,
                "status": "failed",
                "shapeCount": 0,
                "version": __version__,
                "error": message,
            },
            "shapes": [],
            "error": message,
        }

    def _record(self, task: str, topic: str, request_id: str, request: dict[str, Any], response: dict[str, Any]) -> None:
        try:
            flags = response.get("flags") or {}
            result_text = json.dumps(
                {
                    "flags": {k: v for k, v in flags.items() if k != "topic"},
                    "shapes": response.get("shapes") or [],
                },
                ensure_ascii=False,
            )
            if len(result_text) > 200_000:
                result_text = result_text[:200_000]
            self.store.save_inference_record(
                task=task,
                topic=topic,
                request_id=request_id,
                image_hash=str(response.get("imageHash") or ""),
                width=int(flags.get("imageWidth") or 0),
                height=int(flags.get("imageHeight") or 0),
                status=str(flags.get("status") or "ok"),
                elapsed_ms=int(flags.get("elapsedMs") or 0),
                shape_count=len(response.get("shapes") or []),
                result_json=result_text,
                error=str(flags.get("error") or ""),
            )
        except Exception as exc:  # noqa: BLE001
            log_warning(f"推理记录写入失败：{exc}")
