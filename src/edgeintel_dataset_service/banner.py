"""启动横幅：主窗口显示前的居中提示窗。

样式对齐 ``launcher/StartupLauncher.cs`` 的 .NET 4.8 横幅：白色圆角窗体（404×364）、
内嵌 1px 描边卡片、Logo 居中、标题/版权/状态/计时文本、循环滚动的强调色进度条，
以及右下角公司 Logo。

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

TITLE = "EdgeIntelligence边缘深度学习框架"
DEFAULT_DETAIL = "©2026 JustSmartAuto Guangzhou Co.,Ltd\nMIT LICENSE\n工作台正在初始化，请稍候…"
IDLE_TIMEOUT_S = 15 * 60
POLL_MS = 30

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
_PROGRESS_PERIOD_S = 3.0
_BRAND_SIZE = 64
_BRAND_MARGIN = 12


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
        for name in ("pytorch.jpg", "pytorch.png", "pytorch.ico"):
            path = base / "assets" / name
            if not path.exists():
                continue
            try:
                from PIL import Image, ImageTk

                image = Image.open(path)
                image = image.convert("RGB") if path.suffix.lower() == ".jpg" else image.convert("RGBA")
                image.thumbnail((max_size, max_size), Image.LANCZOS)
                return ImageTk.PhotoImage(image)
            except Exception:
                continue
    return None


def _load_brand(size: int = _BRAND_SIZE) -> Any:
    """右下角公司 Logo；与 .NET 启动器一致，按固定尺寸拉伸绘制。"""
    for base in (executable_dir(), bundle_dir()):
        path = base / "assets" / "JustSmart.png"
        if not path.exists():
            continue
        try:
            from PIL import Image, ImageTk

            image = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
            return ImageTk.PhotoImage(image)
        except Exception:
            continue
    return None


def _work_area(root: tk.Tk) -> tuple[int, int, int, int]:
    """Windows 工作区（不含任务栏）；取不到时退回整屏。"""
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        # SPI_GETWORKAREA = 0x0030
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
    except Exception:
        pass
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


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
        self._brand: Any = None
        self._last_tick = 0.0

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

        # 外层白色圆角窗体（对应 .NET 的 Region 圆角 + 白色 BackColor）
        outer = _rounded_points(0, 0, _WINDOW_W, _WINDOW_H, r=18)
        canvas.create_polygon(outer, smooth=True, splinesteps=24, fill=_CARD_BG, outline="")

        # 内嵌卡片描边（12px 外边距）
        card = _rounded_points(*_CARD, r=18)
        canvas.create_polygon(
            card, smooth=True, splinesteps=24, fill=_CARD_BG, outline=_CARD_LINE, width=1
        )

        logo = _load_logo()
        self._logo = logo  # 保持引用，避免被回收
        if logo is not None:
            canvas.create_image(_WINDOW_W // 2, 100, image=logo)
        else:
            mark = _rounded_points(152, 40, 252, 140, r=22)
            canvas.create_polygon(mark, smooth=True, splinesteps=24, fill="#f6f3ec", outline=_CARD_LINE)
            canvas.create_text(_WINDOW_W // 2, 90, text="</>", font=("Consolas", 24, "bold"), fill=_ACCENT)

        canvas.create_text(
            _WINDOW_W // 2, 183, text=TITLE,
            font=("Microsoft YaHei UI", 15, "bold"), fill=_INK,
        )
        detail = canvas.create_text(
            _WINDOW_W // 2, 235, text=DEFAULT_DETAIL,
            font=("Microsoft YaHei UI", 11), fill=_MUTED,
            width=344, justify="center",
        )

        x1, y, x2, _ = _PROGRESS_LINE
        canvas.create_line(x1, y, x2, y, width=6, capstyle=tk.ROUND, fill=_TRACK)
        bar = canvas.create_line(x1, y, x1, y, width=6, capstyle=tk.ROUND, fill=_ACCENT, state="hidden")

        elapsed = canvas.create_text(
            _WINDOW_W // 2, 316, text="已用 0 s",
            font=("Microsoft YaHei UI", 9), fill=_MUTED,
        )

        # 公司 Logo 浮在右下角，最后绘制避免被进度条遮挡
        brand = _load_brand()
        self._brand = brand
        if brand is not None:
            canvas.create_image(
                _WINDOW_W - _BRAND_MARGIN - _BRAND_SIZE,
                _WINDOW_H - _BRAND_MARGIN - _BRAND_SIZE,
                image=brand, anchor="nw",
            )

        self._root = root
        self._canvas = canvas
        self._detail = detail
        self._bar = bar
        self._elapsed = elapsed
        self._last_tick = time.monotonic()

        root.update_idletasks()
        left, top, area_w, area_h = _work_area(root)
        x = max(left, left + (area_w - _WINDOW_W) // 2)
        y_pos = max(top, top + (area_h - _WINDOW_H) // 2)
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
            self._brand = None
            gc.collect()

    def _poll(self) -> None:
        closing = False
        try:
            while True:
                kind, text = self._queue.get_nowait()
                if kind == "status":
                    if text:
                        self._canvas.itemconfigure(self._detail, text=text)
                elif kind == "close":
                    closing = True
        except queue.Empty:
            pass

        now = time.monotonic()
        elapsed_s = now - self._started_at
        # 与 .NET 启动器一致：无论是否有状态更新，15 分钟后自动退出
        if closing or self._closed.is_set() or elapsed_s > IDLE_TIMEOUT_S:
            self._destroy()
            return

        if now - self._last_tick >= 1.0:
            self._last_tick = now
            self._canvas.itemconfigure(self._elapsed, text=f"已用 {int(elapsed_s)} s")

        x1, y, x2, length = _PROGRESS_LINE
        travel = x2 - x1 + length
        phase = (elapsed_s / _PROGRESS_PERIOD_S) % 1.0
        pos = x1 - length + phase * travel
        # 将滑块裁剪在轨道范围内（圆形线帽两端各留 3px），避免越过卡片边界
        left = max(float(x1), min(float(x2), pos))
        right = max(float(x1), min(float(x2), pos + length))
        if right - left >= 0.5:
            self._canvas.coords(self._bar, left, y, right, y)
            self._canvas.itemconfigure(self._bar, state="normal")
        else:
            self._canvas.itemconfigure(self._bar, state="hidden")

        self._root.after(POLL_MS, self._poll)

    def _destroy(self) -> None:
        if self._root is None:
            return
        try:
            self._root.destroy()
        except Exception:
            pass
