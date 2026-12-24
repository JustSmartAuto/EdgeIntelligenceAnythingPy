#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
watch.py — eGPU 热插拔监控(USB4/Thunderbolt PCIe 隧道断连重连)。

USB4 显卡坞的断连表现为: PCIe 功能在配置空间消失(VID 读回 0xFFFF);
重新枚举后 BAR 保持平台分配, 但命令寄存器的 MEM/BM 位可能被清
(取决于 ACPI hotplug 路径), 固件状态机也需要重新同步。

策略: 周期性探测 MTT GPU 配置头; 变化时回调;
重连后自动重新执行 bring-up(ensure_enabled)。
"""

from __future__ import annotations

import time
from typing import Callable, Optional

from . import power
from .pci import PciDevice, WIDTH_WORD, scan_bus

MTT_VEN = 0x1ED5

STATE_ABSENT = "absent"
STATE_PRESENT = "present"


def _probe(dev: PciDevice) -> Optional[tuple]:
    try:
        vid = dev.vid
    except Exception:
        return None
    if vid in (0xFFFF, 0x0000):
        return None
    try:
        return (vid, dev.did, dev.cmd)
    except Exception:
        return (vid, None, None)


class EGpuWatcher:
    """轮询式 eGPU 生命周期监控。"""

    def __init__(self, io, interval: float = 1.0,
                 on_event: Optional[Callable[[str, str, dict], None]] = None):
        """io: kernel_io.IoBackend; on_event(kind, state, info)。

        kind: "attach" | "detach" | "reconnected" | "disabled"(命令位丢失)
        """
        self.io = io
        self.interval = interval
        self.on_event = on_event
        self._running = False
        self._state: dict[tuple, str] = {}      # bdf -> STATE_*
        self._devices: dict[tuple, PciDevice] = {}

    # -- 一次扫描 --------------------------------------------------------
    def poll_once(self) -> list[tuple]:
        events = []
        seen: set[tuple] = set()
        for dev in scan_bus(self.io, buses=range(256)):
            try:
                if dev.vid != MTT_VEN:
                    continue
            except Exception:
                continue
            bdf = (dev.bus, dev.dev, dev.fn)
            seen.add(bdf)
            probe = _probe(dev)
            if probe is None:
                continue
            prev = self._state.get(bdf)
            if prev == STATE_ABSENT or prev is None:
                self._state[bdf] = STATE_PRESENT
                self._devices[bdf] = dev
                events.append((bdf, "attach",
                               {"vid": probe[0], "did": probe[1]}))
            else:
                # 存在性检查后, 检查命令位是否被清(断电恢复态)
                if probe[2] is not None and not (probe[2] & 0x0006):
                    events.append((bdf, "disabled", {"cmd": probe[2]}))
        # 消失的设备
        for bdf in list(self._state):
            if self._state[bdf] == STATE_PRESENT and bdf not in seen:
                self._state[bdf] = STATE_ABSENT
                self._devices.pop(bdf, None)
                events.append((bdf, "detach", {}))
        return events

    # -- 事件处理 ----------------------------------------------------------
    def handle(self, events: list[tuple]) -> None:
        for bdf, kind, info in events:
            if kind == "attach":
                dev = self._devices.get(bdf)
                if dev is not None:
                    try:
                        bars = power.ensure_bars_assigned(dev)
                        info["bars"] = len(bars)
                    except Exception as e:
                        info["bars_error"] = str(e)
                    try:
                        power.ensure_enabled(dev)
                        info["cmd"] = dev.cmd
                    except Exception as e:
                        info["enable_error"] = str(e)
            if kind == "disabled":
                dev = self._devices.get(bdf)
                if dev is not None:
                    try:
                        power.ensure_enabled(dev)
                        info["recovered_cmd"] = dev.cmd
                        kind = "reconnected"
                    except Exception as e:
                        info["enable_error"] = str(e)
            if self.on_event:
                self.on_event(kind, f"{bdf[0]:02X}:{bdf[1]:02X}.{bdf[2]}", info)

    def run_forever(self) -> None:
        self._running = True
        while self._running:
            try:
                self.handle(self.poll_once())
            except Exception as e:
                if self.on_event:
                    self.on_event("error", "-", {"error": str(e)})
            time.sleep(self.interval)

    def stop(self) -> None:
        self._running = False
