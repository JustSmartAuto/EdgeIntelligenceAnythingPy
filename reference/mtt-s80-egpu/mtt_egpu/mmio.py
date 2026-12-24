#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mmio.py — GPU BAR 的物理内存映射访问。

现状与约束(本机实测, 见 README):
  - didriver64.sys 只提供端口 I/O(0xCF8/0xCFC 已够配置空间用)
  - \\Device\\PhysicalMemory 在现代 Windows 默认 ACL 拒绝访问(0xC0000022)
  - 无 WDK/测试签名 -> 不能现编译自定义 MMIO 内核驱动

因此本模块实现:
  1) MmioBackend 抽象(读写寄存器/批量 copy)
  2) SectionMmio —— 尝试 \\Device\\PhysicalMemory(适用于宽松 ACL 环境,
     或已用 'reg add ... ObUnsecureGlobalNames' 放开的机器)
  3) 占位 KernelMapMmio —— 预留给后续可用的映射通道
  4) BarMap —— BAR 生命周期管理(枚举->映射->解映射)

GPU 运算路径需要的最小 MMIO 集(依据 mtkm64 逆向):
  - doorbell / fence 寄存器(每引擎 KICK, 见 mtfw dm_*.c 字符串)
  - VMC/MHI 共享内存窗口
未获得映射通道时, compute 层会拒绝启动 —— 不做无证据的猜测访问。
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
from typing import Optional, Protocol


class MmioError(OSError):
    pass


class MmioRegion:
    """一段已映射的寄存器区域。"""

    def __init__(self, base: int, size: int, view: memoryview):
        self.base = base          # 物理基址(GPU 侧 BAR 地址)
        self.size = size
        self._view = view
        self._map = {}            # offset -> struct.Struct helper cache

    def read32(self, off: int) -> int:
        self._check(off, 4)
        return struct.unpack_from("<I", self._view, off)[0]

    def write32(self, off: int, value: int) -> None:
        self._check(off, 4)
        struct.pack_into("<I", self._view, off, value & 0xFFFFFFFF)

    def read64(self, off: int) -> int:
        self._check(off, 8)
        return struct.unpack_from("<Q", self._view, off)[0]

    def write64(self, off: int, value: int) -> None:
        self._check(off, 8)
        struct.pack_into("<Q", self._view, off, value & 0xFFFFFFFFFFFFFFFF)

    def _check(self, off: int, n: int) -> None:
        if off < 0 or off + n > self.size:
            raise MmioError(f"MMIO 越界: +{off:#x}(size {self.size:#x})")


class MmioBackend(Protocol):
    def map(self, phys: int, size: int) -> MmioRegion: ...
    def unmap(self, region: MmioRegion) -> None: ...


# ---------------------------------------------------------------------------
# \\Device\\PhysicalMemory 尝试通道(在可用环境自动生效, 否则明确报错)
# ---------------------------------------------------------------------------

class UnicodeString(ctypes.Structure):
    _fields_ = [("Length", wt.USHORT), ("MaximumLength", wt.USHORT),
                ("Buffer", ctypes.c_wchar_p)]


class ObjectAttributes(ctypes.Structure):
    _fields_ = [("Length", wt.ULONG), ("RootDirectory", wt.HANDLE),
                ("ObjectName", ctypes.POINTER(UnicodeString)),
                ("Attributes", wt.ULONG),
                ("SecurityDescriptor", ctypes.c_void_p),
                ("SecurityQualityOfService", ctypes.c_void_p)]


NT_SUCCESS = lambda s: (s & 0xFF000000) != 0xC0000000


class SectionMmio:
    """经 \\Device\\PhysicalMemory 的物理内存映射。

    适用条件(任一):
      - 系统把 PhysicalMemory 加入了 ObUnsecureGlobalNames
      - 进程具备 SeLockMemoryPrivilege 等受限权限(Securable 环境)
      - 旧版/嵌入式系统默认策略
    打开失败时抛出 MmioError 并给出可操作提示。
    """

    _SECTION_MAP_READ = 0x0004
    _SECTION_MAP_WRITE = 0x0002
    _OBJ_CASE_INSENSITIVE = 0x40

    def __init__(self):
        import sys
        if sys.platform != "win32":
            raise MmioError("仅支持 Windows")
        self._ntdll = ctypes.WinDLL("ntdll")
        self._ntdll.NtOpenSection.argtypes = [
            ctypes.POINTER(wt.HANDLE), wt.ULONG,
            ctypes.POINTER(ObjectAttributes)]
        self._k32 = ctypes.WinDLL("kernel32")
        self._section = None

    def _ensure_section(self) -> None:
        if self._section is not None:
            return
        name = "\\Device\\PhysicalMemory"
        us = UnicodeString(len(name) * 2, (len(name) + 1) * 2, name)
        oa = ObjectAttributes(
            ctypes.sizeof(ObjectAttributes), None,
            ctypes.cast(ctypes.byref(us), ctypes.POINTER(UnicodeString)),
            self._OBJ_CASE_INSENSITIVE, None, None)
        h = wt.HANDLE()
        st = self._ntdll.NtOpenSection(
            ctypes.byref(h),
            self._SECTION_MAP_READ | self._SECTION_MAP_WRITE,
            ctypes.byref(oa))
        if not NT_SUCCESS(st):
            raise MmioError(
                f"打开 \\Device\\PhysicalMemory 失败 ({st & 0xFFFFFFFF:#x})。"
                "现代 Windows 默认拒绝; 解决途径: 管理员执行"
                " reg add \"HKLM\\SYSTEM\\CurrentControlSet\\Control\\Session Manager"
                "\\Memory Management\" /v ObUnsecureGlobalNames /t REG_MULTI_SZ "
                "/d PhysicalMemory /f 后重启, 或接入其他 MMIO 通道。")
        self._section = h

    def map(self, phys: int, size: int) -> MmioRegion:
        self._ensure_section()
        PAGE_SIZE = 0x1000
        if phys % PAGE_SIZE or size % PAGE_SIZE:
            raise MmioError("物理地址/大小必须页对齐")
        base = ctypes.c_void_p()
        usize = ctypes.c_size_t(size)
        off = ctypes.c_longlong(phys)
        # SectionInherit=ViewShare(1), AllocationType=0, Protect=READWRITE(4)
        st = self._ntdll.NtMapViewOfSection(
            self._section, ctypes.c_void_p(-1), ctypes.byref(base),
            ctypes.c_size_t(0), ctypes.byref(usize),
            ctypes.byref(off), 1, 0, 4)
        if not NT_SUCCESS(st):
            raise MmioError(f"映射物理 {phys:#x}({size:#x}) 失败: {st & 0xFFFFFFFF:#x}")
        buf = (ctypes.c_ubyte * size).from_address(base.value)
        region = MmioRegion(phys, size, memoryview(buf))
        region._view_obj = (base, buf)     # 防止被 GC
        return region

    def unmap(self, region: MmioRegion) -> None:
        base = getattr(region, "_view_obj", None)
        if base:
            self._k32.UnmapViewOfFile(ctypes.c_void_p(base[0].value))
            region._view_obj = None


# ---------------------------------------------------------------------------
# BAR 生命周期管理
# ---------------------------------------------------------------------------

class BarMap:
    """把 PciDevice 的 BAR 映射为 MmioRegion(经给定后端)。"""

    def __init__(self, backend: MmioBackend):
        self.backend = backend
        self._regions: dict[int, MmioRegion] = {}

    def map_bars(self, device) -> dict[int, MmioRegion]:
        """映射设备全部已分配的 MMIO BAR。返回 {BAR 索引: region}。"""
        out = {}
        for bar in device.bars():
            if bar["type"] == "io":
                continue                      # I/O BAR 不走 MMIO
            if not bar.get("addr"):
                continue                      # 未分配(由 power.ensure_bars_assigned 报告)
            # 64 位/32 位统一后端处理; 页对齐化
            size = bar["size"]
            phys = bar["addr"]
            align = 0x1000
            phys_a = phys & ~(align - 1)
            size_a = ((phys + size + align - 1) & ~(align - 1)) - phys_a
            try:
                region = self.backend.map(phys_a, size_a)
            except MmioError:
                raise
            # region 内 GPU 寄存器偏移 = (phys - phys_a) + 寄存器偏移
            region.gpu_off = phys - phys_a    # type: ignore[attr-defined]
            out[bar["idx"]] = region
        self._regions.update(out)
        return out

    def unmap_all(self) -> None:
        for r in self._regions.values():
            try:
                self.backend.unmap(r)
            except Exception:
                pass
        self._regions.clear()
