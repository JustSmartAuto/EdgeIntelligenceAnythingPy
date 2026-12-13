"""内置 CLI：统一的命令解析、执行与轻量 HTTP 客户端。

同一套命令既可以通过 HTTP ``POST /api/cli`` 执行，也可以由 MQTT 命令主题
（默认 ``/justsmart/edgeintelligence/cli/raw``）下发，方便在没有桌面窗口时
做快速测试。``edgeintel-cli`` 只是把命令行参数转成一次 HTTP 请求。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .log_stream import get_hub

DEFAULT_URL = os.environ.get("EDGEINTEL_CLI_URL", "http://127.0.0.1:19090")
DEFAULT_TOKEN = os.environ.get("EDGEINTEL_CLI_TOKEN", "")

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_TRUE_TEXT = {"1", "true", "on", "yes", "enable", "enabled", "开", "启用"}
_FALSE_TEXT = {"0", "false", "off", "no", "disable", "disabled", "关", "停用", "禁用"}

_COMMANDS: dict[str, dict[str, Any]] = {}


class CliError(Exception):
    """命令参数或执行错误；消息会原样返回给 HTTP / MQTT 调用方。"""


def command(name: str, usage: str, summary: str) -> Callable:
    def register(fn: Callable) -> Callable:
        _COMMANDS[name] = {"usage": usage, "summary": summary, "handler": fn}
        return fn

    return register


# ---------------------------------------------------------------- 解析工具


def _split_line(line: str) -> list[str]:
    """按空白切分命令行，保留引号内的空格与 Windows 路径反斜杠。"""
    tokens: list[str] = []
    buffer: list[str] = []
    quote = ""
    for char in line:
        if quote:
            if char == quote:
                quote = ""
            else:
                buffer.append(char)
        elif char in {'"', "'"}:
            quote = char
        elif char.isspace():
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
        else:
            buffer.append(char)
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def _split_options(tokens: list[str]) -> tuple[list[str], dict[str, Any]]:
    """把 ``--key value`` / ``--key=value`` 拆成选项，其余保留为位置参数。"""
    positional: list[str] = []
    options: dict[str, Any] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--") and len(token) > 2:
            key = token[2:]
            if "=" in key:
                key, value = key.split("=", 1)
            elif index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                index += 1
                value = tokens[index]
            else:
                value = True
            options[key.replace("-", "_")] = value
        else:
            positional.append(token)
        index += 1
    return positional, options


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_TEXT:
        return True
    if text in _FALSE_TEXT:
        return False
    raise CliError(f"无法识别的布尔值：{value}")


def _parse_request(request: Any) -> tuple[str, list[str], dict[str, Any]]:
    """接受字符串命令行，或 ``{command,args}`` / ``{line}`` 形式的 JSON 对象。"""
    if isinstance(request, str):
        request = {"line": request}
    if not isinstance(request, dict):
        raise CliError("命令必须是字符串或 JSON 对象")

    name = str(request.get("command") or request.get("cmd") or "").strip()
    line = request.get("line")
    if not name and isinstance(line, str):
        tokens = _split_line(line.strip())
        if not tokens:
            raise CliError("命令为空")
        positional, options = _split_options(tokens[1:])
        return tokens[0].lower(), positional, options
    if not name:
        raise CliError("缺少 command 或 line")

    raw_args = request.get("args")
    if isinstance(raw_args, dict):
        positional, options = [], {
            str(key).replace("-", "_"): value for key, value in raw_args.items()
        }
    elif isinstance(raw_args, list):
        positional, options = _split_options([str(item) for item in raw_args])
    else:
        positional, options = [], {}
    for key in ("space", "image", "id", "enabled", "limit"):
        if key in request and key not in options:
            options[key] = request[key]
    return name.lower(), positional, options


def _resolve_space(service: "CliService", positional: list[str], options: dict[str, Any]) -> Any:
    server = service.server
    target = str(
        options.get("space") or options.get("id") or (positional[0] if positional else "")
    ).strip()
    if not target:
        raise CliError("缺少 Space 标识（id 或名称）")
    for dto in server.spaces.list_dto():
        if target in {str(dto.get("id")), str(dto.get("name"))} or target.lower() == str(
            dto.get("name")
        ).lower():
            space = server.spaces.get(str(dto.get("id")))
            if space is not None:
                return space
    raise CliError(f"Space 不存在：{target}")


# ---------------------------------------------------------------- 命令实现


class CliService:
    """绑定到一个 DatasetServer 的命令执行器。"""

    def __init__(self, server: Any):
        self.server = server

    def execute(self, request: Any) -> dict[str, Any]:
        name, positional, options = _parse_request(request)
        entry = _COMMANDS.get(name)
        if entry is None:
            raise CliError(
                f"未知命令：{name}；可用命令：{', '.join(sorted(_COMMANDS))}"
            )
        result = entry["handler"](self, positional, options)
        return {"ok": True, "command": name, "result": result}


@command("help", "help", "列出全部命令")
def _cmd_help(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    return {
        "version": __version__,
        "commands": [
            {"name": name, "usage": item["usage"], "summary": item["summary"]}
            for name, item in sorted(_COMMANDS.items())
        ],
    }


@command("ping", "ping", "连通性测试")
def _cmd_ping(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    return {
        "pong": True,
        "version": __version__,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


@command("status", "status", "查看服务 / 数据库 / MQTT / Space 运行状态")
def _cmd_status(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    server = service.server
    mqtt: dict[str, Any] = {"enabled": False, "connected": False}
    if server.mqtt is not None:
        try:
            mqtt = server.mqtt.status()
        except Exception as exc:  # noqa: BLE001
            mqtt = {"error": str(exc)}
    result: dict[str, Any] = {
        "version": __version__,
        "baseUrl": getattr(server, "base_url", ""),
        "startedAt": getattr(server, "started_at_text", ""),
        "database": {
            "backend": getattr(server.store, "backend", ""),
            "path": str(getattr(server.store, "path", "")),
        },
        "mqtt": {
            key: mqtt.get(key)
            for key in ("enabled", "connected", "host", "port", "cliTopic", "topics", "lastError")
            if key in mqtt
        },
        "spaces": server.spaces.summary(),
    }
    try:
        result["datasetCount"] = len(server.store.list_datasets())
    except Exception as exc:  # noqa: BLE001
        result["datasetCount"] = f"读取失败：{exc}"
    try:
        result["inferenceRecords"] = server.store.count_inference_records()
    except Exception as exc:  # noqa: BLE001
        result["inferenceRecords"] = f"读取失败：{exc}"
    try:
        result["humanPending"] = server.human.pending_count()
    except Exception:  # noqa: BLE001
        result["humanPending"] = 0
    return result


@command("datasets", "datasets", "列出数据集及图片/标注数量")
def _cmd_datasets(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    rows = service.server.store.list_datasets()
    return {
        "datasets": [
            {
                "id": row.get("id"),
                "name": row.get("name"),
                "images": row.get("image_count", 0),
                "annotated": row.get("annotated_count", 0),
                "classes": row.get("class_count", 0),
            }
            for row in rows
        ]
    }


@command("spaces", "spaces", "列出推理 Space 及启停状态")
def _cmd_spaces(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "name", "task", "arch", "enabled", "state", "topics", "modelVersion", "lastError")
    return {
        "spaces": [
            {key: dto.get(key) for key in keys}
            for dto in service.server.spaces.list_dto()
        ]
    }


@command("space", "space <id|名称>", "查看单个 Space 详情")
def _cmd_space(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    space = _resolve_space(service, positional, options)
    return {"space": space.dto()}


def _set_space_enabled(
    service: CliService, positional: list[str], options: dict[str, Any]
) -> dict[str, Any]:
    space = _resolve_space(service, positional, options)
    value: Any = options.get("enabled")
    if value is None:
        value = positional[1] if len(positional) > 1 else True
    enabled = _as_bool(value)
    dto = service.server.spaces.set_enabled(space.id, enabled)
    try:
        if service.server.mqtt is not None:
            service.server.mqtt.refresh_space_subscriptions()
    except Exception:  # noqa: BLE001
        pass
    return {"space": dto}


@command("space-enable", "space-enable <id|名称> <on|off>", "启用或停用 Space")
def _cmd_space_enable(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    return _set_space_enabled(service, positional, options)


@command("space-reload", "space-reload <id|名称>", "重新加载 Space 模型")
def _cmd_space_reload(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    space = _resolve_space(service, positional, options)
    return {"space": service.server.spaces.reload(space.id)}


@command("infer", "infer <Space> <图片路径>", "用指定 Space 对本地图片推理一次")
def _cmd_infer(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    space = _resolve_space(service, positional, options)
    image_text = str(options.get("image") or (positional[1] if len(positional) > 1 else "")).strip()
    if not image_text:
        raise CliError("缺少图片路径：infer <Space> <图片路径>")
    image_path = Path(image_text).expanduser()
    if not image_path.is_file():
        raise CliError(f"图片不存在：{image_path}")
    data = image_path.read_bytes()
    if not data:
        raise CliError(f"图片为空：{image_path}")
    request = {
        "imageHash": str(options.get("hash") or image_path.stem),
        "imageData": base64.b64encode(data).decode("ascii"),
    }
    response = service.server.spaces.test_inference(space.id, request)
    flags = response.get("flags") or {}
    if str(flags.get("status") or "") != "ok":
        raise CliError(str(flags.get("error") or "推理失败"))
    return {
        "space": space.id,
        "image": str(image_path),
        "flags": flags,
        "shapes": response.get("shapes") or [],
    }


@command("logs", "logs [行数]", "读取最近的运行日志")
def _cmd_logs(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    raw_limit: Any = options.get("limit") or (positional[0] if positional else 50)
    try:
        limit = max(1, min(500, int(raw_limit)))
    except (TypeError, ValueError) as exc:
        raise CliError(f"行数非法：{raw_limit}") from exc
    snapshot = get_hub().snapshot()[-limit:]
    return {"lines": [_ANSI.sub("", text) for _, text in snapshot]}


@command("checkpoints", "checkpoints", "列出训练断点")
def _cmd_checkpoints(service: CliService, positional: list[str], options: dict[str, Any]) -> dict[str, Any]:
    return {"checkpoints": service.server.checkpoints.list()}


# ---------------------------------------------------------------- HTTP 客户端


def run_client(tokens: list[str], url: str = "", token: str = "", timeout: float = 30.0) -> int:
    """把命令行参数转发到运行中的服务并打印 JSON 回执。"""
    if not tokens:
        print(
            "用法：edgeintel-cli [--url http://127.0.0.1:19090] <命令> [参数...]",
            file=sys.stderr,
        )
        print(
            "示例：edgeintel-cli status / edgeintel-cli spaces / edgeintel-cli infer <Space> <图片>",
            file=sys.stderr,
        )
        return 2
    payload = json.dumps(
        {"command": tokens[0], "args": tokens[1:]}, ensure_ascii=False
    ).encode("utf-8")
    endpoint = (url or DEFAULT_URL).rstrip("/") + "/api/cli"
    headers = {"Content-Type": "application/json"}
    if token:
        headers["X-Token"] = token
    request = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
            status = int(response.status)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        status = int(exc.code)
    except Exception as exc:  # noqa: BLE001
        print(f"无法连接服务 {endpoint}：{exc}", file=sys.stderr)
        return 2
    try:
        data = json.loads(body)
    except Exception:  # noqa: BLE001
        print(body)
        return 0 if status == 200 else 1
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0 if status == 200 and data.get("ok", True) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="edgeintel-cli", description="EdgeIntelligence 内置命令行客户端"
    )
    parser.add_argument(
        "--url", default="", help=f"服务地址（默认 {DEFAULT_URL}，需放在命令之前）"
    )
    parser.add_argument(
        "--token", default=DEFAULT_TOKEN, help="服务访问令牌（可选，默认取 EDGEINTEL_CLI_TOKEN）"
    )
    parser.add_argument("tokens", nargs=argparse.REMAINDER, help="CLI 命令及参数")
    args = parser.parse_args(argv)
    tokens = list(args.tokens)
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    return run_client(tokens, url=args.url, token=args.token)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
