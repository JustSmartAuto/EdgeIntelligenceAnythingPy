from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import webbrowser

from .app_log import log_error, log_info
from .config import load_config
from .mqtt_service import MqttInferenceService
from .runtime import torch_info
from .server import DatasetServer


def _ensure_stdio() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EdgeIntelligence 训练数据集服务")
    parser.add_argument("--serve", action="store_true", help="仅启动 HTTP 服务，不打开桌面窗口")
    parser.add_argument("--config", default="", help="配置文件路径")
    parser.add_argument("--port", type=int, default=0, help="覆盖监听端口")
    parser.add_argument("--host", default="", help="覆盖监听地址")
    return parser.parse_args(argv)


def _wait_forever() -> None:
    stop = {"value": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("value", True))
    while not stop["value"]:
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    _ensure_stdio()
    args = parse_args(argv)
    config = load_config(args.config or None)
    if args.port:
        config.port = args.port
    if args.host:
        config.host = args.host
        config.allow_lan = args.host == "0.0.0.0"

    server = DatasetServer(config)
    try:
        server.start(block=False)
    except Exception as exc:  # noqa: BLE001
        log_error("服务启动失败", exc)
        return 1

    mqtt_service = MqttInferenceService(config, server.store)
    server.mqtt = mqtt_service
    try:
        mqtt_service.start()
    except Exception as exc:  # noqa: BLE001
        log_error("MQTT 推理服务启动异常，HTTP 服务继续运行", exc)

    log_info(f"PyTorch: {torch_info()}")
    print(f"数据集服务已启动：{server.base_url}", flush=True)
    print(f"MQTT 推理主题：{', '.join(config.mqtt.topics.values())}", flush=True)

    if args.serve:
        try:
            webbrowser.open(server.base_url)
        except Exception:
            pass
        _wait_forever()
        return 0

    try:
        import webview  # type: ignore

        window = webview.create_window(
            "Edge Intelligence 数据集服务",
            server.base_url,
            width=1440,
            height=900,
            min_size=(1024, 700),
        )
        webview.start()
        return 0
    except Exception as exc:  # noqa: BLE001
        log_error("桌面窗口启动失败，回退纯服务模式", exc)
        print(f"桌面窗口不可用，已回退 HTTP 服务：{server.base_url}", flush=True)
        try:
            webbrowser.open(server.base_url)
        except Exception:
            pass
        _wait_forever()
        return 0
    finally:
        mqtt_service.stop()
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
