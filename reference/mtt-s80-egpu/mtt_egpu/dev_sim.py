#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dev_sim.py — 开发自测用仿真后端。

不依赖任何真实硬件/内核组件, 在纯用户态模拟:
  1) didriver64.sys 的端口 I/O 语义 (同 didriver64_repro 模拟器)
  2) x86 PCI 配置机制一 (0xCF8/0xCFC) 背后的配置空间
  3) 一台插了 MTT GPU 的虚拟主机: 若干常规设备 + 一张卡在"显卡坞"
     (eGPU 视作普通 PCIe 功能 43:00.0, VEN_1ED5 DEV_0201=S80 风格)

用途: mtt_egpu 全栈离线自测 / CI。
"""

from __future__ import annotations

import struct

from .kernel_io import (WIDTH_BYTE, WIDTH_DWORD, WIDTH_WORD)

CF8 = 0x0CF8
CFC = 0x0CFC


class FakeConfigSpace:
    """软件实现的 PCI 配置空间 + 机制一寄存器语义。"""

    def __init__(self) -> None:
        # 256 总线 * 32 设备 * 8 函数 * 4KB 配置空间(前 64B 用到)
        self.cfg: dict[int, bytearray] = {}
        self.writes: list[tuple] = []      # (bus, dev, fn, off, value) 轨迹
        self._cf8 = 0

    # -- 映射帮助 ------------------------------------------------------
    def add_function(self, bus: int, dev: int, fn: int, header: bytes,
                     ext: bytes = b"") -> None:
        key = (bus << 8) | (dev << 3) | fn
        buf = bytearray(0x1000)
        buf[0:len(header)] = header
        buf[0x100:0x100 + len(ext)] = ext
        self.cfg[key] = buf

    def _get(self, bus, dev, fn) -> bytearray | None:
        return self.cfg.get((bus << 8) | (dev << 3) | fn)

    # -- 机制一 ----------------------------------------------------------
    def port_in(self, port: int, width: int) -> int:
        if port == CF8:
            return self._cf8
        if port == CFC:
            if not (self._cf8 & 0x8000_0000):
                return 0xFFFF_FFFF
            addr = self._cf8 & 0x7F_FF_FF_FC
            bus, rest = addr >> 16, addr & 0xFFFF
            devfn, off = rest >> 8, rest & 0xFF
            buf = self._get(bus, (devfn >> 3) & 0x1F, devfn & 7)
            if buf is None:
                return 0xFFFF_FFFF
            return int.from_bytes(buf[off:off + 4], "little")
        # 其余端口: 浮空
        return 0xFFFF_FFFF

    def port_out(self, port: int, width: int, value: int) -> None:
        if port == CF8:
            self._cf8 = value & 0xFFFF_FFFF
        elif port == CFC:
            if not (self._cf8 & 0x8000_0000):
                return
            addr = self._cf8 & 0x7F_FF_FF_FC
            bus, rest = addr >> 16, addr & 0xFFFF
            devfn, off = rest >> 8, rest & 0xFF
            buf = self._get(bus, (devfn >> 3) & 0x1F, devfn & 7)
            if buf is None:
                return
            self.writes.append((bus, (devfn >> 3) & 0x1F, devfn & 7, off, value))
            buf[off:off + 4] = struct.pack("<I", value & 0xFFFF_FFFF)


def _std_cfg(vid: int, did: int, cls: tuple, rev: int = 0x01,
             bar_sizes: list[int] | None = None) -> bytearray:
    """小端 64 字节类型 0 配置头模板。bar_sizes: 每项是 2 的幂大小。"""
    b = bytearray(64)
    struct.pack_into("<HH", b, 0x00, vid, did)
    struct.pack_into("<HH", b, 0x04, 0x0007, 0x0010)   # cmd=io|mem|bm, sts=caplist
    struct.pack_into("<BBBB", b, 0x08, rev, cls[2], cls[1], cls[0])
    b[0x0E] = 0x00                                     # HeaderType 0, 单功能
    if bar_sizes:
        for i, sz in enumerate(bar_sizes):
            struct.pack_into("<I", b, 0x10 + 4 * i, 0)  # BAR 地址位图(未指定地址)
            # 大小直接编码为低位掩码(地址位全 1)
    # 无能力链指针演示最小形态: cap ptr=0, 但 sts 已置 caplist 不严谨? 撤掉
    struct.pack_into("<H", b, 0x06, 0x0000)            # sts: 无 caplist
    return b


class SimKernelBackend:
    """IoBackend 实现: 直连 FakeConfigSpace, 模拟 didriver64 的 in/out。"""

    def __init__(self, cfg: FakeConfigSpace) -> None:
        self.cfg = cfg
        self.port_writes: list[tuple] = []   # (port, width, value)

    def inp(self, port: int, width_code: int) -> int:
        width = {WIDTH_BYTE: 1, WIDTH_WORD: 2, WIDTH_DWORD: 4}[width_code]
        v = self.cfg.port_in(port, width) & ((1 << (8 * width)) - 1)
        return v

    def outp(self, port: int, width_code: int, value: int) -> None:
        self.port_writes.append((port, width_code, value))
        self.cfg.port_out(port, width_code, value)

    # 语义化别名(与 kernel_io.PortIoClient 一致)
    def in8(self, port: int) -> int:
        return self.inp(port, WIDTH_BYTE)

    def in16(self, port: int) -> int:
        return self.inp(port, WIDTH_WORD)

    def in32(self, port: int) -> int:
        return self.inp(port, WIDTH_DWORD)

    def out8(self, port: int, v: int) -> None:
        self.outp(port, WIDTH_BYTE, v)

    def out16(self, port: int, v: int) -> None:
        self.outp(port, WIDTH_WORD, v)

    def out32(self, port: int, v: int) -> None:
        self.outp(port, WIDTH_DWORD, v)


def build_test_host() -> FakeConfigSpace:
    """构造一台测试主机的配置空间。

    00:00.0 Host Bridge (0600)
    00:02.0 VGA 兼容 (内显, 非重点) 1234:1111
    00:1C.4 PCIe Root Port —— 下挂外接坞
    43:00.0 Moore Threads S80 风格 GPU (VEN_1ED5 DEV_0201, 3D 控制器 030200)
    43:00.1 MTT 音频功能 (040100)
    """
    cfg = FakeConfigSpace()

    # Host bridge
    hb = bytearray(64)
    struct.pack_into("<HH", hb, 0, 0x1234, 0x1111)
    struct.pack_into("<BBBB", hb, 8, 0x00, 0x00, 0x00, 0x06)
    cfg.add_function(0, 0, 0, bytes(hb))

    # 内置 VGA
    vga = bytearray(64)
    struct.pack_into("<HH", vga, 0, 0x1234, 0x1111)
    struct.pack_into("<BBBB", vga, 8, 0x02, 0x00, 0x00, 0x03)
    cfg.add_function(0, 2, 0, bytes(vga))

    # Root port (类型 1 头, 简化) —— 帮助扫描器确认桥后存在总线 0x43
    rp = bytearray(64)
    struct.pack_into("<HH", rp, 0, 0x8086, 0x15D1 if False else 0x1901)
    struct.pack_into("<BBBB", rp, 8, 0x00, 0x00, 0x04, 0x06)
    rp[0x0E] = 0x01                                     # HeaderType 1
    struct.pack_into("<B", rp, 0x18, 0x43)              # SecondaryBus = 0x43
    cfg.add_function(0, 0x1C, 4, bytes(rp))

    def mtt_gpu_header() -> bytearray:
        """整 256 字节前配置空间: 头 64B + 能力链 @0x40/0x50/0x60。"""
        b = bytearray(256)
        struct.pack_into("<HH", b, 0x00, 0x1ED5, 0x0201)      # S80
        struct.pack_into("<HH", b, 0x04, 0x0007, 0x0010)      # 全使能, 有 CapList
        struct.pack_into("<BBBB", b, 0x08, 0x01, 0x00, 0x02, 0x03)  # 3D (030200)
        b[0x0E] = 0x80                                        # 多功能
        b[0x34] = 0x40                                        # CapPtr -> 0x40
        # 能力链:
        #   0x40: MSI  (id 05, next 0x50)
        #   0x50: PCIe (id 10, next 0x70)  LinkCtrl/LinkStat @ +0x10(=0x62 区域, 无冲突)
        #   0x70: MSI-X(id 11, next 00)    MsgCtrl@+2 Table@+4 PBA@+8
        struct.pack_into("<BB", b, 0x40, 0x05, 0x50)
        struct.pack_into("<BB", b, 0x50, 0x10, 0x70)
        # LinkStat @0x50+0x12 = 0x62: speed=3(Gen3) width=4
        struct.pack_into("<H", b, 0x50 + 0x12, (4 << 4) | 3)
        struct.pack_into("<BB", b, 0x70, 0x11, 0x00)
        struct.pack_into("<H", b, 0x70 + 2, 0x0007)           # 8 向量, 未启用
        struct.pack_into("<I", b, 0x70 + 4, 0x2000 | 0x2)     # 表: BAR2 +0x2000
        struct.pack_into("<I", b, 0x70 + 8, 0x3000 | 0x2)     # PBA: BAR2 +0x3000
        # BAR0/BAR2: 平台"已分配"地址(模拟 Windows PnP 结果)
        struct.pack_into("<I", b, 0x10, 0xF400_0000)          # BAR0 32位 MMIO
        struct.pack_into("<I", b, 0x18, 0xF600_0000)          # BAR2 32位 MMIO
        return b

    hdr = mtt_gpu_header()
    cfg.add_function(0x43, 0, 0, bytes(hdr))

    # 音频功能 1
    au = bytearray(64)
    struct.pack_into("<HH", au, 0, 0x1ED5, 0x0200)
    struct.pack_into("<BBBB", au, 8, 0x01, 0x00, 0x01, 0x04)  # CC_040100
    au[0x0E] = 0x00
    cfg.add_function(0x43, 0, 1, bytes(au))
    return cfg
