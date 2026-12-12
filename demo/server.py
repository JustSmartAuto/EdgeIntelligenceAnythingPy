#!/usr/bin/env python3
"""手机拍照分类 Demo 服务器。

同一个端口同时提供：
- ``/``：单文件 HTML 页面；
- ``/mqtt``：WebSocket ↔ Mosquitto TCP 的透明桥接，浏览器用 MQTT over WebSocket
  直接访问工作台使用的 MQTT Broker。

默认随机选择高端口，并打印局域网访问地址。仅使用 Python 标准库。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import socket
import socketserver
import struct
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "index.html"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
SPACE_ID = "test-cnn"


class DemoServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    mqtt_address: tuple[str, int] = ("127.0.0.1", 8907)
    service_url: str = "http://127.0.0.1:19191"


class Handler(socketserver.StreamRequestHandler):
    timeout = 60

    def handle(self) -> None:
        try:
            request = self.rfile.readline(65536)
            if not request:
                return
            parts = request.decode("latin1").strip().split()
            if len(parts) < 2:
                return
            method, target = parts[0], parts[1]
            headers: dict[str, str] = {}
            while True:
                raw = self.rfile.readline(65536)
                if not raw or raw in (b"\r\n", b"\n"):
                    break
                name, _, value = raw.decode("latin1").partition(":")
                headers[name.strip().lower()] = value.strip()
            path = target.split("?", 1)[0]
            if path == "/mqtt":
                self._bridge(headers)
            elif path in ("/", "/index.html"):
                self._serve_index()
            elif path == "/health":
                self._send_json({
                    "ok": True,
                    "mqtt": list(self.server.mqtt_address),
                    "service": self.server.service_url,
                    "space": SPACE_ID,
                })
            elif path == "/favicon.ico":
                self._send(204, b"", "text/plain")
            else:
                self._send(404, b"Not Found", "text/plain; charset=utf-8")
        except (ConnectionError, OSError):
            pass
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[demo] {exc}\n")

    # ------------- HTTP -------------

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        reason = {200: "OK", 204: "No Content", 400: "Bad Request", 404: "Not Found"}.get(status, "OK")
        head = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin1")
        self.wfile.write(head + body)
        self.wfile.flush()

    def _send_json(self, payload: dict[str, Any]) -> None:
        self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _serve_index(self) -> None:
        if not INDEX.is_file():
            self._send(500, b"index.html missing", "text/plain; charset=utf-8")
            return
        self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")

    # ------------- WebSocket ↔ MQTT -------------

    def _bridge(self, headers: dict[str, str]) -> None:
        if headers.get("upgrade", "").lower() != "websocket":
            self._send(400, b"WebSocket upgrade required", "text/plain; charset=utf-8")
            return
        key = headers.get("sec-websocket-key", "")
        if not key:
            self._send(400, b"Missing Sec-WebSocket-Key", "text/plain; charset=utf-8")
            return
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        response = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
        )
        protocol = headers.get("sec-websocket-protocol", "").split(",")[0].strip()
        if protocol:
            response += f"Sec-WebSocket-Protocol: {protocol}\r\n"
        self.wfile.write((response + "\r\n").encode("latin1"))
        self.wfile.flush()
        self._pump()

    def _pump(self) -> None:
        try:
            self.connection.settimeout(None)
            upstream = socket.create_connection(self.server.mqtt_address, timeout=10)
            upstream.settimeout(None)
        except OSError as exc:
            sys.stderr.write(f"[demo] MQTT 连接失败：{exc}\n")
            self.wfile.write(bytes([0x88, 0x00]))
            self.wfile.flush()
            return

        stop = threading.Event()
        write_lock = threading.Lock()

        def send_frame(opcode: int, payload: bytes) -> None:
            if stop.is_set():
                return
            header = bytearray([0x80 | opcode])
            length = len(payload)
            if length < 126:
                header.append(length)
            elif length < 65536:
                header.append(126)
                header += struct.pack(">H", length)
            else:
                header.append(127)
                header += struct.pack(">Q", length)
            with write_lock:
                try:
                    self.wfile.write(bytes(header) + payload)
                    self.wfile.flush()
                except OSError:
                    stop.set()

        def tcp_to_ws() -> None:
            try:
                while not stop.is_set():
                    data = upstream.recv(8192)
                    if not data:
                        break
                    send_frame(0x2, data)
            except OSError:
                pass
            finally:
                stop.set()
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        reader = threading.Thread(target=tcp_to_ws, name="mqtt-to-ws", daemon=True)
        reader.start()
        try:
            while not stop.is_set():
                frame = self._read_frame()
                if frame is None:
                    break
                opcode, payload = frame
                if opcode == 0x8:
                    send_frame(0x8, payload)
                    break
                if opcode == 0x9:
                    send_frame(0xA, payload)
                    continue
                if opcode in (0x0, 0x1, 0x2):
                    upstream.sendall(payload)
        except (OSError, ConnectionError):
            pass
        finally:
            stop.set()
            try:
                upstream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                upstream.close()
            except OSError:
                pass
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            reader.join(timeout=1)

    def _read_frame(self) -> tuple[int, bytes] | None:
        head = self.rfile.read(2)
        if len(head) < 2:
            return None
        opcode = head[0] & 0x0F
        masked = bool(head[1] & 0x80)
        length = head[1] & 0x7F
        if length == 126:
            raw = self.rfile.read(2)
            if len(raw) < 2:
                return None
            length = struct.unpack(">H", raw)[0]
        elif length == 127:
            raw = self.rfile.read(8)
            if len(raw) < 8:
                return None
            length = struct.unpack(">Q", raw)[0]
        mask = self.rfile.read(4) if masked else b""
        if masked and len(mask) < 4:
            return None
        payload = self.rfile.read(length)
        if len(payload) < length:
            return None
        if masked:
            payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        return opcode, payload


def pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("0.0.0.0", 0))
        return int(sock.getsockname()[1])


def lan_addresses() -> list[str]:
    addresses: set[str] = set()
    try:
        for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = item[4][0]
            if not address.startswith("127."):
                addresses.add(address)
    except OSError:
        pass
    return sorted(addresses)


def check_space(service_url: str) -> None:
    url = service_url.rstrip("/") + "/api/spaces"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"[demo] 未连接工作台服务 {service_url}：{exc}")
        print("[demo] 请先启动新版工作台，并确保 test-cnn Space 已启用。")
        return
    spaces = data.get("spaces") or []
    matched = [item for item in spaces if item.get("id") == SPACE_ID]
    if not matched:
        print(f"[demo] 工作台中还没有 {SPACE_ID} Space，请运行 python demo/install_space.py。")
        return
    space = matched[0]
    print(f"[demo] Space {SPACE_ID}: state={space.get('state')} enabled={space.get('enabled')} topic={space.get('topics')}")
    if not space.get("enabled"):
        print("[demo] Space 尚未启用，请到“推理管理器”勾选启用。")


def main() -> None:
    parser = argparse.ArgumentParser(description="手机拍照分类 Demo 服务器")
    parser.add_argument("--port", type=int, default=0, help="监听端口，默认随机高端口")
    parser.add_argument("--mqtt-host", default="127.0.0.1")
    parser.add_argument("--mqtt-port", type=int, default=8907)
    parser.add_argument("--service", default="http://127.0.0.1:19191", help="工作台 HTTP 地址，用于启动检查")
    args = parser.parse_args()

    DemoServer.mqtt_address = (args.mqtt_host, args.mqtt_port)
    DemoServer.service_url = args.service
    port = args.port or pick_port()
    server = DemoServer(("0.0.0.0", port), Handler)
    actual_port = server.server_address[1]

    check_space(args.service)
    print(f"[demo] 监听 0.0.0.0:{actual_port}")
    print(f"[demo] 本机访问：http://127.0.0.1:{actual_port}/")
    for address in lan_addresses():
        print(f"[demo] 手机访问：http://{address}:{actual_port}/")
    print(f"[demo] MQTT 桥：ws://<host>:{actual_port}/mqtt -> {args.mqtt_host}:{args.mqtt_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] 已停止")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
