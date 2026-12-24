#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pci.py — 纯标准库 PCI 配置空间访问(机制一)与 MTT GPU 枚举。

通过 kernel_io.PortIoClient 的 0xCF8/0xCFC 端口对访问 PCIe 配置空间。
USB4/Thunderbolt 显卡坞中的 GPU 在主机 PCIe 枚举后与内置卡无异,
一样可以用本层发现并读写其配置头。

功能:
  - PCI 配置读 (8/16/32 位)
  - 全总线扫描 (总线 0..255, 设备 0..31, 函数 0..7)
  - 解码: 类型 0/1 头、BAR、MSI/MSI-X、扩展能力链、链路状态
  - 定位 VEN_1ED5 (摩尔线程) GPU 并汇总资源/链路信息
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional

from .kernel_io import IoBackend, PortIoClient, WIDTH_BYTE, WIDTH_DWORD, WIDTH_WORD

MTT_VEN_ID = 0x1ED5

CF8_ADDR_PORT = 0x0CF8
CFC_DATA_PORT = 0x0CFC

# 配置命令寄存器位
CMD_MEM_SPACE = 0x0002
CMD_BUS_MASTER = 0x0004

# 状态寄存器位
STS_CAP_LIST = 0x0010

# BAR 字段
BAR_IO = 0x1
BAR_MEM_MASK = 0xFFFFFFF0
BAR_IO_MASK = 0xFFFFFFFC
BAR_MEM_64 = 0x4
BAR_PREFETCH = 0x8

PCI_CACHE_LINE = 0x0C  # 2 字节, 高 8 位 = PrimaryStatus? 实际: CacheLineSize/LatencyTimer/HeaderType/BIST
PCI_CMD = 0x04
PCI_STS = 0x06
PCI_BAR0 = 0x10
PCI_CAP_PTR = 0x34
PCI_INT_LINE = 0x3C
PCI_INTR_PIN = 0x3D

HDR_TYPE = 0x0E

CAP_ID_MSI = 0x05
CAP_ID_MSIX = 0x11
CAP_ID_PCIE = 0x10
CAP_ID_VNDR = 0x09

# PCIe 能力寄存器 (cap + 偏移)
PCIE_CAP_LINKCTRL = 0x10
PCIE_CAP_LINKSTAT = 0x12

# MSI-X
MSIX_MSGCTL = 0x02
MSIX_TABLE_OFF = 0x04   # 4 字节: BAR 索引低 3 位 + 表偏移
MSIX_PBA_OFF = 0x08

MSIX_ENABLE = 0x8000
MSIX_FUNC_MASK = 0x4000


class PciError(OSError):
    pass


def _cf8(bus: int, dev: int, fn: int, off: int) -> int:
    """构造 0xCF8 配置地址机制一的双字 (含使能位 31)。"""
    if not (0 <= bus <= 255 and 0 <= dev <= 31 and 0 <= fn <= 7
            and 0 <= off <= 252 and off % 4 == 0):
        raise PciError(f"非法 BDF/偏移: {bus:02X}:{dev:02X}.{fn}+{off:#x}")
    return (0x8000_0000
            | (bus & 0xFF) << 16
            | (dev & 0x1F) << 11
            | (fn & 0x07) << 8
            | (off & 0xFC))


class PciDevice:
    """单个 PCI 功能的配置空间视图。"""

    def __init__(self, io: IoBackend, bdf: tuple):
        self.io = io
        self.bus, self.dev, self.fn = bdf
        self._raw_header: Optional[bytes] = None

    # -- 基础读写 ------------------------------------------------------
    def read(self, off: int, width: int = WIDTH_DWORD) -> int:
        """读配置空间 (off 须按宽度对齐)。"""
        aligned = off & ~0x3
        sh = (off & 0x3) * 8
        if width == WIDTH_DWORD:
            self.io.out32(CF8_ADDR_PORT, _cf8(self.bus, self.dev, self.fn, aligned))
            return self.io.in32(CFC_DATA_PORT)
        if width == WIDTH_WORD:
            self.io.out32(CF8_ADDR_PORT, _cf8(self.bus, self.dev, self.fn, aligned))
            return (self.io.in32(CFC_DATA_PORT) >> sh) & 0xFFFF
        if width == WIDTH_BYTE:
            self.io.out32(CF8_ADDR_PORT, _cf8(self.bus, self.dev, self.fn, aligned))
            return (self.io.in32(CFC_DATA_PORT) >> sh) & 0xFF
        raise PciError(f"宽度 {width}")

    def write(self, off: int, value: int, width: int = WIDTH_DWORD) -> None:
        aligned = off & ~0x3
        sh = (off & 0x3) * 8
        if width == WIDTH_DWORD:
            self.io.out32(CF8_ADDR_PORT, _cf8(self.bus, self.dev, self.fn, aligned))
            self.io.out32(CFC_DATA_PORT, value & 0xFFFFFFFF)
            return
        # 窄写走读-改-写
        old = self.read(aligned, WIDTH_DWORD)
        mask = ((1 << (8 * {WIDTH_BYTE: 1, WIDTH_WORD: 2}[width])) - 1) << sh
        new = (old & ~mask) | ((value << sh) & mask)
        self.write(aligned, new, WIDTH_DWORD)

    # -- 头部解码 -------------------------------------------------------
    def header_bytes(self, length: int = 64) -> bytes:
        out = bytearray()
        for off in range(0, length, 4):
            out += struct.pack("<I", self.read(off, WIDTH_DWORD))
        return bytes(out)

    @property
    def vid(self) -> int:
        return self.read(0x00, WIDTH_WORD)

    @property
    def did(self) -> int:
        return self.read(0x02, WIDTH_WORD)

    @property
    def cmd(self) -> int:
        return self.read(PCI_CMD, WIDTH_WORD)

    def set_cmd(self, value: int) -> None:
        self.write(PCI_CMD, value, WIDTH_WORD)

    @property
    def sts(self) -> int:
        return self.read(PCI_STS, WIDTH_WORD)

    @property
    def rev_id(self) -> int:
        return self.read(0x08, WIDTH_BYTE)

    @property
    def prog_if(self) -> int:
        return self.read(0x09, WIDTH_BYTE)

    @property
    def subclass(self) -> int:
        return self.read(0x0A, WIDTH_BYTE)

    @property
    def class_code(self) -> int:
        return self.read(0x0B, WIDTH_BYTE)

    @property
    def hdr_type(self) -> int:
        return self.read(HDR_TYPE, WIDTH_BYTE) & 0x7F

    def is_multi_function(self) -> bool:
        return bool(self.read(HDR_TYPE, WIDTH_BYTE) & 0x80)

    def class_str(self) -> str:
        c, s, p = self.class_code, self.subclass, self.prog_if
        if (c, s) == (0x03, 0x00):
            return {0: "VGA", 2: "3D", 0x80: "Other Display"}.get(p, f"Display/{p:#x}")
        if (c, s) == (0x0C, 0x03):
            return {0x00: "USB Host", 0xFE: "USB Device"}.get(p, f"USB/{p:#x}")
        if (c, s) == (0x06, 0x04):
            return "PCI-PCI Bridge"
        if (c, s) == (0x0C, 0x06):
            return "Host Fabric"
        names = {
            (0x00, 0x00): "Host Bridge", (0x01, 0x06): "SATA", (0x02, 0x00): "Ethernet",
            (0x04, 0x03): "Audio Device", (0x05, 0x00): "RAM", (0x08, 0x05): "SMBus",
            (0x0C, 0x05): "SMBus-ish", (0x11, 0x80): "Processing Accel",
        }
        return names.get((c, s), f"{c:02X}{s:02X}/{p:02X}")

    # -- BAR -------------------------------------------------------------
    def bars(self) -> List[Dict]:
        """解码全部 BAR (类型 0 头: 最多 6 个; 类型 1: 前 2 个)。"""
        n = 6 if self.hdr_type == 0 else 2
        out = []
        i = 0
        while i < n:
            off = PCI_BAR0 + 4 * i
            raw = self.read(off, WIDTH_DWORD)
            if raw == 0:
                i += 1
                continue
            if raw & BAR_IO:
                # I/O BAR: 计算大小
                self._write_raw(off, 0xFFFF_FFF0 | (raw & 0x3))
                sz = self._read_raw(off)
                self._write_raw(off, raw)
                size = (~(sz & 0xFFFFFFFC) & 0xFFFF) + 1 if (sz & 0xFFFF) != 0xFFFF else 0
                out.append({"idx": i, "type": "io", "addr": raw & BAR_IO_MASK,
                            "size": size, "raw": raw})
                i += 1
            elif raw & BAR_MEM_64:
                raw2 = self._read_raw(off + 4)
                self._write_raw(off, 0xFFFF_FFF0 | (raw & 0xF))
                self._write_raw(off + 4, 0xFFFF_FFFF)
                s0 = self._read_raw(off)
                s1 = self._read_raw(off + 4)
                self._write_raw(off, raw)
                self._write_raw(off + 4, raw2)
                full = s0 | (s1 << 32)
                size = (~full & ((1 << 64) - 1)) + 1
                out.append({"idx": i, "type": "mem64",
                            "addr": (raw & BAR_MEM_MASK) | (raw2 << 32),
                            "size": size, "prefetch": bool(raw & BAR_PREFETCH),
                            "raw": raw})
                i += 2  # 64 位 BAR 占两项
            else:
                self._write_raw(off, 0xFFFF_FFF0 | (raw & 0xF))
                sz = self._read_raw(off)
                self._write_raw(off, raw)
                size = (~(sz & BAR_MEM_MASK) & 0xFFFFFFFF)
                size = size + 1 if size else 0
                out.append({"idx": i, "type": "mem32", "addr": raw & BAR_MEM_MASK,
                            "size": size, "prefetch": bool(raw & BAR_PREFETCH),
                            "raw": raw})
                i += 1
        return out

    def _read_raw(self, off: int) -> int:
        self.io.out32(CF8_ADDR_PORT, _cf8(self.bus, self.dev, self.fn, off))
        return self.io.in32(CFC_DATA_PORT)

    def _write_raw(self, off: int, v: int) -> None:
        self.io.out32(CF8_ADDR_PORT, _cf8(self.bus, self.dev, self.fn, off))
        self.io.out32(CFC_DATA_PORT, v)

    # -- 能力链 ------------------------------------------------------------
    def caps(self) -> List[Dict]:
        out = []
        if not (self.sts & STS_CAP_LIST):
            return out
        ptr = self.read(PCI_CAP_PTR, WIDTH_BYTE) & 0xFC
        seen = set()
        while ptr and ptr not in seen:
            seen.add(ptr)
            cid = self.read(ptr, WIDTH_BYTE)
            cap = {"ptr": ptr, "id": cid, "name": _CAP_NAMES.get(cid, f"cap{cid:02X}")}
            if cid == CAP_ID_PCIE:
                # 链路能力/状态
                ls = self.read(ptr + PCIE_CAP_LINKSTAT, WIDTH_WORD)
                cap["link"] = {
                    "speed": (ls & 0xF) or None,
                    "width": (ls >> 4) & 0x3F,
                    "raw": ls,
                }
            if cid == CAP_ID_MSIX:
                ctrl = self.read(ptr + MSIX_MSGCTL, WIDTH_WORD)
                tbl = self._read_raw(ptr + MSIX_TABLE_OFF)
                pba = self._read_raw(ptr + MSIX_PBA_OFF)
                cap["msix"] = {
                    "count": (ctrl & 0x7FF) + 1,
                    "enabled": bool(ctrl & MSIX_ENABLE),
                    "masked": bool(ctrl & MSIX_FUNC_MASK),
                    "table_bar": tbl & 0x7,
                    "table_off": tbl & ~0x7,
                    "pba_bar": pba & 0x7,
                    "pba_off": pba & ~0x7,
                }
            out.append(cap)
            ptr = self.read(ptr + 1, WIDTH_BYTE) & 0xFC
        return out

    def extended_caps(self, limit: int = 40) -> List[Dict]:
        """PCIe 扩展配置空间能力链 (0x100..0xFFF)。"""
        out = []
        off = 0x100
        seen = set()
        while off and off not in seen and len(out) < limit:
            seen.add(off)
            v = self.read(off, WIDTH_DWORD)
            if v == 0xFFFFFFFF:
                break
            cid, nxt = v & 0xFFFF, (v >> 20) & 0xFFC
            out.append({"off": off, "id": cid,
                        "name": _EXT_CAP_NAMES.get(cid, f"ext{cid:04X}")})
            off = nxt
        return out

    # -- 控制 -------------------------------------------------------------
    def enable_mmio_bus_master(self) -> int:
        """设定 MEM 空间 + Bus Master 使能; 返回新命令字。"""
        cmd = self.cmd
        cmd |= CMD_MEM_SPACE | CMD_BUS_MASTER
        self.set_cmd(cmd)
        return self.cmd

    def describe(self) -> str:
        b = self.bdf_str()
        return (f"{b} [{self.vid:04X}:{self.did:04X}] rev {self.rev_id:02X} "
                f"{self.class_str()}")


def bdf_str(bus, dev, fn) -> str:
    return f"{bus:02X}:{dev:02X}.{fn}"


_CAP_NAMES = {
    0x01: "PCI Power Mgmt", 0x03: "VPD", 0x04: "SlotID", 0x05: "MSI",
    0x06: "CompactPCI hotswap", 0x09: "Vendor", 0x0A: "Debug", 0x0D: "Bridge",
    0x10: "PCIe", 0x11: "MSI-X",
}

_EXT_CAP_NAMES = {
    0x0001: "AER", 0x0002: "VC", 0x0003: "SerialNumber", 0x0004: "PowerBudget",
    0x000B: "Vendor", 0x0010: "ATS", 0x0015: "L1 PM Substates", 0x001D: "AFU",
    0x0021: "PASID", 0x001E: "LNKC", 0x0025: "DPC", 0x0019: "ARI",
}


# ---------------------------------------------------------------------------
# 总线扫描
# ---------------------------------------------------------------------------

def scan_bus(io: IoBackend, buses: Optional[range] = None,
             hotplug_only_mtt: bool = False) -> List[PciDevice]:
    """扫描全部总线/设备/函数, 返回存在的设备列表。"""
    devices: List[PciDevice] = []
    if buses is None:
        buses = range(256)
    for bus in buses:
        for dev in range(32):
            probe = PciDevice(io, (bus, dev, 0))
            # VID 读取本身即探测: 无设备时返回 0xFFFF (大多平台)
            try:
                vid = probe.vid
            except Exception:
                continue
            if vid in (0xFFFF, 0x0000):
                continue
            if probe.is_multi_function():
                fns = range(8)
            else:
                fns = (0,)
            for fn in fns:
                if fn == 0:
                    devices.append(probe)
                    continue
                f = PciDevice(io, (bus, dev, fn))
                try:
                    if f.vid in (0xFFFF, 0x0000):
                        continue
                except Exception:
                    continue
                devices.append(f)
    return devices


def find_mtt_gpus(io: IoBackend) -> List[PciDevice]:
    """返回所有摩尔线程 GPU (VID 0x1ED5, 分类 Display/3D)。"""
    out = []
    for d in scan_bus(io):
        try:
            if d.vid == MTT_VEN_ID:
                out.append(d)
        except Exception:
            continue
    return out
