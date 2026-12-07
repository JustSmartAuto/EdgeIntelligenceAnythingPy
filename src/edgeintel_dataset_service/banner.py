"""启动横幅：主窗口显示前的居中提示窗。

参考 JustSmart.StartupBanner 的做法：无边框、置顶、居中、不抢焦点，
初始化期间显示 Logo、状态文案、循环进度条与已用秒数；
主窗口首帧显示后调用 ``close()`` 关闭，长时间无消息则自动退出。
UI 运行在独立线程，初始化工作仍在主线程执行，避免阻塞。
"""

from __future__ import annotations

import gc
import queue
import threading
import time
import tkinter as tk
from typing import Any

from .app_log import log_error
from .paths import bundle_dir, executable_dir

TITLE = "Edge Intelligence边缘深度学习框架"
DEFAULT_DETAIL = "©2026 JustSmartAuto Guangzhou Inc.\nMIT LICENSE\n正在初始化，请稍候…"
IDLE_TIMEOUT_S = 15 * 60
POLL_MS = 60

_CARD_BG = "#ffffff"
_BACKDROP = "#f1efe8"
_CARD_LINE = "#e6e2d8"
_INK = "#29261b"
_MUTED = "#6b6455"
_TRACK = "#efece4"
_ACCENT = "#d97757"

_WINDOW_W = 404
_WINDOW_H = 364
_CARD = (12, 12, 392, 352)
_PROGRESS_LINE = (50, 284, 330, 96)


def _rounded_points(x1: int, y1: int, x2: int, y2: int, r: int) -> list[int]:
    """圆角矩形的平滑多边形顶点（配合 smooth=True 使用）。"""
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


def _load_logo(max_size: int = 120) -> Any:
    """从 assets 加载应用图标；失败时返回 None，由界面绘制占位图形。"""
    for base in (executable_dir(), bundle_dir()):
        path = base / "assets" / "pytorch.jpg"
        if not path.exists():
            continue
        try:
            from PIL import Image, ImageTk

            image = Image.open(path).convert("RGB")
            image.thumbnail((max_size, max_size), Image.LANCZOS)
            return ImageTk.PhotoImage(image)
        except Exception:
            continue
    return None


class StartupBanner:
    """启动横幅控制器：非阻塞启动，线程安全地上报状态与关闭。"""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._closed = threading.Event()
        self._started_at = 0.0
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None
        self._detail: int | None = None
        self._bar: int | None = None
        self._elapsed: int | None = None
        self._logo: Any = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="StartupBanner", daemon=True)
        self._thread.start()

    def report(self, text: str) -> None:
        if self._closed.is_set():
            return
        self._queue.put(("status", text))

    def close(self, timeout: float = 3.0) -> None:
        if self._closed.is_set():
            return
        self._queue.put(("close", ""))
        if self._thread is not None:
            self._thread.join(timeout)

    # ------------- 以下均在横幅线程中执行 -------------

    def _run(self) -> None:
        try:
            self._build_and_loop()
        except Exception as exc:  # noqa: BLE001
            log_error("启动横幅异常退出", exc)
        finally:
            self._closed.set()

    def _build_and_loop(self) -> None:
        root = tk.Tk()
        root.withdraw()
        root.title(TITLE)
        root.overrideredirect(True)
        root.resizable(False, False)
        root.configure(bg=_BACKDROP)
        root.attributes("-topmost", True)
        try:
            root.wm_attributes("-transparentcolor", _BACKDROP)
        except tk.TclError:
            pass

        canvas = tk.Canvas(
            root,
            width=_WINDOW_W,
            height=_WINDOW_H,
            bg=_BACKDROP,
            highlightthickness=0,
            bd=0,
        )
        canvas.pack()

        card = _rounded_points(*_CARD, r=18)
        canvas.create_polygon(card, smooth=True, splinesteps=24, fill=_CARD_BG, outline=_CARD_LINE, width=1)

        logo = _load_logo()
        self._logo = logo  # 保持引用，避免被回收
        if logo is not None:
            canvas.create_image(_WINDOW_W // 2, 100, image=logo)
        else:
            mark = _rounded_points(152, 40, 252, 140, r=22)
            canvas.create_polygon(mark, smooth=True, splinesteps=24, fill="#f6f3ec", outline=_CARD_LINE)
            canvas.create_text(_WINDOW_W // 2, 90, text="</>", font=("Consolas", 26, "bold"), fill=_ACCENT)

        canvas.create_text(
            _WINDOW_W // 2, 184, text=TITLE,
            font=("Microsoft YaHei UI", 15, "bold"), fill=_INK,
        )
        detail = canvas.create_text(
            _WINDOW_W // 2, 232, text=DEFAULT_DETAIL,
            font=("Microsoft YaHei UI", 11), fill=_MUTED,
            width=310, justify="center",
        )

        x1, y, x2, _ = _PROGRESS_LINE
        canvas.create_line(x1, y, x2, y, width=6, capstyle=tk.ROUND, fill=_TRACK)
        bar = canvas.create_line(x1, y, x1, y, width=6, capstyle=tk.ROUND, fill=_ACCENT)

        elapsed = canvas.create_text(
            _WINDOW_W // 2, 318, text="已用 0 s",
            font=("Microsoft YaHei UI", 9), fill=_MUTED,
        )

        self._root = root
        self._canvas = canvas
        self._detail = detail
        self._bar = bar
        self._elapsed = elapsed
        self._last_tick = time.monotonic()
        self._last_activity = self._last_tick

        root.update_idletasks()
        x = max(0, (root.winfo_screenwidth() - _WINDOW_W) // 2)
        y_pos = max(0, (root.winfo_screenheight() - _WINDOW_H) // 2)
        root.geometry(f"{_WINDOW_W}x{_WINDOW_H}+{x}+{y_pos}")
        root.deiconify()
        root.lift()
        root.after(POLL_MS, self._poll)
        try:
            root.mainloop()
        finally:
            # Tk 对象必须在创建它的线程里释放，否则解释器退出时会触发
            # "Tcl_AsyncDelete: async handler deleted by the wrong thread"
            try:
                root.destroy()
            except Exception:
                pass
            self._root = None
            self._canvas = None
            self._detail = None
            self._bar = None
            self._elapsed = None
            self._logo = None
            gc.collect()

    def _poll(self) -> None:
        closing = False
        try:
            while True:
                kind, text = self._queue.get_nowait()
                if kind == "status":
                    if text:
                        self._last_activity = time.monotonic()
                        self._canvas.itemconfigure(self._detail, text=text)
                elif kind == "close":
                    closing = True
        except queue.Empty:
            pass

        now = time.monotonic()
        if closing or self._closed.is_set() or now - self._last_activity > IDLE_TIMEOUT_S:
            self._destroy()
            return

        if now - self._last_tick >= 1.0:
            self._last_tick = now
            self._canvas.itemconfigure(self._elapsed, text=f"已用 {int(now - self._started_at)} s")

        x1, y, x2, length = _PROGRESS_LINE
        span = x2 - x1
        travel = span + length
        pos = x1 - length + ((now - self._started_at) * 120 % travel)
        self._canvas.coords(self._bar, pos, y, pos + length, y)

        self._root.after(POLL_MS, self._poll)

    def _destroy(self) -> None:
        if self._root is None:
            return
        try:
            self._root.destroy()
        except Exception:
            pass
