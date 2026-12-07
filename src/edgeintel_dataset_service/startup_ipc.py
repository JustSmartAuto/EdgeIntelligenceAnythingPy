"""启动横幅 IPC 客户端（命名管道 + protobuf 线格式）。

与 launcher/StartupBannerIpc.cs 对应：
  message StartupBannerMessage {
    enum Command { UNKNOWN = 0; STATUS = 1; CLOSE = 2; }
    Command command = 1; int32 percent = 2; string text = 3; int64 timestamp_ms = 4;
  }
帧格式：4 字节小端长度 + protobuf 载荷。
横幅不存在时静默失败，不影响主流程。
"""

from __future__ import annotations

import queue
import threading
import time

PIPE_NAME = r"\\.\pipe\JustSmart.EdgeIntelligence.StartupBanner"

_COMMAND_STATUS = 1
_COMMAND_CLOSE = 2


def _varint(value: int) -> bytes:
    value &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        part = value & 0x7F
        value >>= 7
        if value:
            out.append(part | 0x80)
        else:
            out.append(part)
            return bytes(out)


def _frame(command: int, text: str = "", percent: int = -1) -> bytes:
    payload = bytearray()
    payload += b"\x08" + _varint(command)
    if percent != 0:
        payload += b"\x10" + _varint(percent)
    if text:
        data = text.encode("utf-8")
        payload += b"\x1a" + _varint(len(data)) + data
    payload += b"\x20" + _varint(int(time.time() * 1000))
    return len(payload).to_bytes(4, "little") + bytes(payload)


class StartupBannerClient:
    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._started = False
        self._stopped = False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._run, name="StartupBannerIpc", daemon=True).start()

    def status(self, text: str, percent: int = -1) -> None:
        self._put(_COMMAND_STATUS, text, percent)

    def close(self) -> None:
        self._put(_COMMAND_CLOSE, "", 0)

    def _put(self, command: int, text: str, percent: int) -> None:
        if self._stopped:
            return
        try:
            self._queue.put_nowait((command, text, percent))
        except Exception:
            pass

    def _run(self) -> None:
        pipe = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                pipe = open(PIPE_NAME, "wb", buffering=0)
                break
            except OSError:
                time.sleep(0.25)
        if pipe is None:
            self._stopped = True
            return
        try:
            while True:
                command, text, percent = self._queue.get()
                pipe.write(_frame(command, text, percent))
                if command == _COMMAND_CLOSE:
                    break
        except OSError:
            pass
        finally:
            self._stopped = True
            try:
                pipe.close()
            except OSError:
                pass


_client = StartupBannerClient()


def start() -> StartupBannerClient:
    _client.start()
    return _client


def status(text: str, percent: int = -1) -> None:
    _client.status(text, percent)


def close() -> None:
    _client.close()
