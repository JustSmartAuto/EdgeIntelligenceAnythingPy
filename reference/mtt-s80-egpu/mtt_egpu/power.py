#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
power.py — 设备 bring-up 与功耗/时钟管理(经 PCI 配置/Vendor 能力)。

职责:
  - BAR 地址分配(若固件/未 OS 分配时兜底: 仅当 BAR 为 0 时手动分配)
  - 使能 MEM 空间 + Bus Master
  - BME (Bus Master Enable) 复位后恢复(USB4 断连重连)
  - 从 vendor 能力/已知寄存器读板级功率与温度(只读探测, 失败不致命)

注: 原厂 mtkm64.sys 不支持外置拓扑; 本层只做事半功倍的部分——
    让设备在"任何 PCIe 插槽等效"状态就绪, 供 compute 客户端使用。
"""

from __future__ import annotations

from typing import Optional

from .pci import (CAP_ID_VNDR, PCI_CMD, WIDTH_DWORD, PciDevice)

CMD_MEM = 0x0002
CMD_BM = 0x0004


class BringUpError(OSError):
    pass


def ensure_enabled(dev: PciDevice) -> int:
    """使能 MEM + Bus Master; USB4 重连后必须重新调用。"""
    cmd = dev.cmd
    if not (cmd & CMD_MEM):
        cmd |= CMD_MEM
    if not (cmd & CMD_BM):
        cmd |= CMD_BM
    dev.set_cmd(cmd)
    got = dev.cmd
    if not (got & CMD_MEM):
        raise BringUpError("MEM 空间使能失败(设备拒绝)")
    return got


def ensure_bars_assigned(dev: PciDevice) -> list[dict]:
    """检查 BAR 是否已被平台分配(地址 != 0)。

    正常情况下 Windows PCI 驱动已为设备分配好 BAR —— 我们只读不写。
    只有地址为 0 时才给出警告(不自动分配, 避免与 PnP 冲突)。
    """
    bars = dev.bars()
    unassigned = [b for b in bars if b.get("addr") == 0]
    dev._has_unassigned_bars = bool(unassigned)   # type: ignore[attr-defined]
    return bars


def vendor_caps(dev: PciDevice) -> list[dict]:
    return [c for c in dev.caps() if c["id"] == CAP_ID_VNDR]


def read_link_status(dev: PciDevice) -> Optional[dict]:
    for c in dev.caps():
        if c["id"] == 0x10 and "link" in c:
            return c["link"]
    return None


def link_speed_gts(speed_code: int) -> float:
    """PCIe 速率码 -> GT/s。"""
    return {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0, 6: 64.0}.get(speed_code, 0.0)


def link_bandwidth_gbps(link: Optional[dict]) -> float:
    if not link or not link.get("speed"):
        return 0.0
    # PCIe 吞吐 ≈ 速率 * 宽度 * 128/130b 编码效率(Gen3+) / 8 (bit->Byte)
    eff = {1: 0.8, 2: 0.8}.get(link["speed"], 128 / 130)
    return link_speed_gts(link["speed"]) * link.get("width", 0) * eff / 8
