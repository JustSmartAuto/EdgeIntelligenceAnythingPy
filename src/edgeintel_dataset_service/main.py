from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
import webbrowser

from .app_log import log_error, log_info, log_warning
from .config import load_config
from .paths import bundle_dir, executable_dir

WINDOW_TITLE = "JustSmart EdgeIntelligence边缘深度学习工作台"
APP_USER_MODEL_ID = "JustSmart.EdgeIntelligenceStudio"


def _ensure_stdio() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = sys.stdout


def _hide_console() -> None:
    """脱离并隐藏 Windows 控制台，避免启动时出现 python.exe 黑框。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        hwnd = kernel32.GetConsoleWindow()
        if not hwnd:
            return
        detached = bool(kernel32.FreeConsole())
        user32.ShowWindow(hwnd, 0)
        log_info(f"控制台已关闭（hwnd={hwnd}, detached={detached}）")
    except Exception as exc:  # noqa: BLE001
        log_warning(f"关闭控制台失败：{exc}")


def _relaunch_without_console(args: argparse.Namespace) -> bool:
    """源码运行时若带控制台，改用 pythonw 重启，彻底避免黑框闪现。"""
    if sys.platform != "win32" or getattr(sys, "frozen", False):
        return False
    if args.serve or args.console or os.environ.get("EDGEINTEL_NO_RELAUNCH") == "1":
        return False
    try:
        import ctypes

        if not ctypes.windll.kernel32.GetConsoleWindow():
            return False
    except Exception:
        return False
    pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if not os.path.exists(pythonw):
        return False
    try:
        env = dict(os.environ)
        env["EDGEINTEL_NO_RELAUNCH"] = "1"
        subprocess.Popen(
            [pythonw, "-m", "edgeintel_dataset_service", *sys.argv[1:]],
            env=env,
            close_fds=True,
            creationflags=0x00000008,  # DETACHED_PROCESS
        )
        return True
    except Exception:
        return False


def _set_app_user_model_id() -> None:
    """让任务栏使用本程序图标而不是 Python 的默认图标。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except Exception:
        pass


def _icon_path():
    for base in (executable_dir(), bundle_dir()):
        path = base / "assets" / "pytorch.ico"
        if path.exists():
            return path
    return None


def _set_window_icon(title: str) -> None:
    """给 pywebview 主窗口设置标题栏与任务栏图标。"""
    if sys.platform != "win32":
        return
    icon = _icon_path()
    if icon is None:
        return
    try:
        import ctypes

        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.LoadImageW.restype = ctypes.c_void_p
        user32.LoadImageW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
        ]
        user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]

        hwnd = 0
        for _ in range(50):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
            time.sleep(0.1)
        if not hwnd:
            log_warning("未找到主窗口，图标未设置")
            return

        image_icon = 1
        load_from_file = 0x10
        wm_seticon = 0x80
        small = user32.LoadImageW(None, str(icon), image_icon, 16, 16, load_from_file)
        big = user32.LoadImageW(None, str(icon), image_icon, 32, 32, load_from_file)
        if small:
            user32.SendMessageW(hwnd, wm_seticon, 0, small)
        if big:
            user32.SendMessageW(hwnd, wm_seticon, 1, big)
        log_info("主窗口图标已设置")
    except Exception as exc:  # noqa: BLE001
        log_warning(f"设置主窗口图标失败：{exc}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EdgeIntelligence 训练数据集服务")
    parser.add_argument("--serve", action="store_true", help="仅启动 HTTP 服务，不打开桌面窗口")
    parser.add_argument("--config", default="", help="配置文件路径")
    parser.add_argument("--port", type=int, default=0, help="覆盖监听端口")
    parser.add_argument("--host", default="", help="覆盖监听地址")
    parser.add_argument("--console", action="store_true", help="保留控制台窗口（调试用）")
    parser.add_argument("--url", default="", help="CLI 客户端连接的服务地址（默认 http://127.0.0.1:19090）")
    parser.add_argument(
        "--cli",
        nargs=argparse.REMAINDER,
        help="执行内置 CLI 命令后退出，例如 --cli status；其他参数需放在 --cli 之前",
    )
    parser.add_argument("--no-banner", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _wait_forever() -> None:
    stop = {"value": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("value", True))
    while not stop["value"]:
        time.sleep(0.5)


def _start_banner(args: argparse.Namespace):
    """主窗口显示前的启动横幅；--serve 模式或 Tk 不可用时跳过。"""
    if args.serve or args.no_banner:
        return None
    try:
        from .banner import StartupBanner

        banner = StartupBanner()
        banner.start()
        return banner
    except Exception as exc:  # noqa: BLE001
        log_warning(f"启动横幅不可用：{exc}")
        return None


def main(argv: list[str] | None = None) -> int:
    _ensure_stdio()
    args = parse_args(argv)
    if args.cli is not None:
        from .cli import run_client

        return run_client(list(args.cli), url=args.url)
    if _relaunch_without_console(args):
        return 0

    from .log_stream import install as install_log_capture

    install_log_capture()
    if not args.serve and not args.console:
        _hide_console()
    _set_app_user_model_id()

    banner = _start_banner(args)
    if banner is not None:
        banner.report("正在加载配置…")

    ipc = None
    if not args.serve:
        from .startup_ipc import start as start_banner_ipc

        ipc = start_banner_ipc()
        ipc.status("正在加载配置…")

    config = load_config(args.config or None)
    if args.port:
        config.port = args.port
    if args.host:
        config.host = args.host
        config.allow_lan = args.host == "0.0.0.0"

    from .mqtt_service import MqttInferenceService
    from .runtime import torch_info
    from .server import DatasetServer

    if banner is not None:
        banner.report("正在启动数据标注与推理服务…")
    if ipc is not None:
        ipc.status("正在启动数据标注与推理服务…")
    server = DatasetServer(config)
    try:
        server.start(block=False)
    except Exception as exc:  # noqa: BLE001
        log_error("服务启动失败", exc)
        if banner is not None:
            banner.close()
        if ipc is not None:
            ipc.close()
        return 1

    if banner is not None:
        banner.report("正在连接 MQTT 推理服务…")
    if ipc is not None:
        ipc.status("正在连接 MQTT 推理服务…")
    mqtt_service = MqttInferenceService(config, server.store, server.spaces)
    server.mqtt = mqtt_service
    server.human.set_publisher(mqtt_service.publish_response)
    mqtt_service.human = server.human
    mqtt_service.cli = server.cli
    try:
        mqtt_service.start()
    except Exception as exc:  # noqa: BLE001
        log_error("MQTT 推理服务启动异常，HTTP 服务继续运行", exc)

    if banner is not None:
        banner.report("正在加载运行时环境…")
    if ipc is not None:
        ipc.status("正在加载运行时环境…")
    log_info(f"PyTorch: {torch_info()}")
    print(f"数据集服务已启动：{server.base_url}", flush=True)
    inference_topics = [v for k, v in config.mqtt.topics.items() if k != "cli"]
    print(f"MQTT 推理主题：{', '.join(inference_topics)}", flush=True)
    print(f"MQTT CLI 主题：{mqtt_service.cli_topic}", flush=True)
    print(f"CLI 示例：edgeintel-cli --url {server.base_url} status", flush=True)

    if args.serve:
        try:
            webbrowser.open(server.local_url)
        except Exception:
            pass
        _wait_forever()
        return 0

    try:
        import webview  # type: ignore

        if sys.platform == "win32":
            from webview.platforms import edgechromium  # type: ignore

            base_webview2 = edgechromium.WebView2
            if not getattr(base_webview2, "_edgeintel_high_performance", False):
                class HighPerformanceWebView2(base_webview2):  # type: ignore
                    _edgeintel_high_performance = True

                    def EnsureCoreWebView2Async(self, *args):
                        # pywebview 会覆盖环境参数，在初始化前补入独显首选项。
                        props = self.CreationProperties
                        if props is not None:
                            current = props.AdditionalBrowserArguments or ""
                            force_gpu = "--force-high-performance-gpu"
                            if force_gpu not in current:
                                props.AdditionalBrowserArguments = (current + " " + force_gpu).strip()
                            # 主界面 URL 是本机网卡地址（allow_lan 时可能落在代理
                            # fake-ip 网段，如 198.18.x.x），系统代理对它返回 502。
                            # 本机界面必须直连，禁用 WebView2 的系统代理。
                            no_proxy = "--no-proxy-server"
                            if no_proxy not in props.AdditionalBrowserArguments:
                                props.AdditionalBrowserArguments = (
                                    props.AdditionalBrowserArguments + " " + no_proxy
                                ).strip()
                        return base_webview2.EnsureCoreWebView2Async(self, *args)

                edgechromium.WebView2 = HighPerformanceWebView2

        if banner is not None:
            banner.report("正在打开主窗口…")
        if ipc is not None:
            ipc.status("正在打开主窗口…")
        window = webview.create_window(
            WINDOW_TITLE,
            server.base_url,
            width=1440,
            height=900,
            min_size=(1024, 700),
        )

        def on_shown():
            threading.Thread(target=_set_window_icon, args=(WINDOW_TITLE,), daemon=True).start()
            if banner is not None:
                banner.close()
            if ipc is not None:
                ipc.close()

        window.events.shown += on_shown
        webview.start()
        return 0
    except Exception as exc:  # noqa: BLE001
        log_error("桌面窗口启动失败，回退纯服务模式", exc)
        if banner is not None:
            banner.close()
        print(f"桌面窗口不可用，已回退 HTTP 服务：{server.local_url}", flush=True)
        try:
            webbrowser.open(server.local_url)
        except Exception:
            pass
        _wait_forever()
        return 0
    finally:
        if banner is not None:
            banner.close()
        if ipc is not None:
            ipc.close()
        mqtt_service.stop()
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
