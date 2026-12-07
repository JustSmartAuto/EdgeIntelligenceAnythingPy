from __future__ import annotations

import re
import sys
import threading
from collections import deque
from datetime import datetime
from typing import Any


_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")


class LogHub:
    """保存最近的日志行，并广播给所有 SSE 订阅者。"""

    def __init__(self, capacity: int = 3000) -> None:
        self._lock = threading.Lock()
        self._lines: deque[tuple[int, str]] = deque(maxlen=capacity)
        self._subscribers: list[Any] = []
        self._seq = 0

    def publish(self, text: str) -> None:
        text = str(text).replace("\r\n", "\n").rstrip("\n")
        if not text:
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            for line in text.split("\n"):
                line = line.rstrip("\r")
                if not _TIMESTAMP.match(line):
                    line = f"\x1b[90m{stamp}\x1b[0m {line}"
                self._seq += 1
                item = (self._seq, line)
                self._lines.append(item)
                for channel in list(self._subscribers):
                    try:
                        channel.put_nowait(item)
                    except Exception:
                        try:
                            channel.get_nowait()
                        except Exception:
                            pass
                        try:
                            channel.put_nowait(item)
                        except Exception:
                            pass

    def snapshot(self, after: int = 0) -> list[tuple[int, str]]:
        with self._lock:
            return [item for item in self._lines if item[0] > after]

    def subscribe(self):
        import queue

        channel: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._subscribers.append(channel)
        return channel

    def unsubscribe(self, channel) -> None:
        with self._lock:
            try:
                self._subscribers.remove(channel)
            except ValueError:
                pass


class _Tee:
    """把 stdout/stderr 同步写入原流与日志中心，并保留常用流属性。"""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._buffer = ""
        self._lock = threading.Lock()

    def write(self, data: str) -> int:
        if not isinstance(data, str):
            data = str(data)
        try:
            self._stream.write(data)
        except Exception:
            pass
        with self._lock:
            self._buffer += data
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                if line:
                    _hub.publish(line)
        return len(data)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._stream.fileno()

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self._stream, "errors", "replace")

    @property
    def buffer(self):
        return self._stream.buffer


_hub = LogHub()
_installed = False


def install() -> LogHub:
    """接管 stdout/stderr；需在创建日志处理器之前调用。"""
    global _installed
    if _installed:
        return _hub
    _installed = True
    if sys.stdout is not None:
        sys.stdout = _Tee(sys.stdout)
    if sys.stderr is not None:
        sys.stderr = _Tee(sys.stderr)
    return _hub


def is_installed() -> bool:
    return _installed


def get_hub() -> LogHub:
    return _hub
