# -*- coding: utf-8 -*-
"""
pnp.py — 用户态 PCI 设备探测通道 (纯标准库 ctypes, 无需内核驱动).

为什么需要它:
  kernel_io.PortIoClient 依赖 didriver64.sys 做端口 I/O, 受内核代码完整性
  策略限制; 在驱动未加载/被拒的机器上, 我们仍然需要"看见"坞内的 GPU.
  Windows 的 PnP 栈本身知道有哪些 PCI 设备、OS 给它们分配了哪些资源,
  这些信息通过 SetupAPI 的设备属性即可读取 —— 全部在用户态完成.

提供:
  - list_pci_devices()      枚举本机已连接的 PCI 设备 (实例 ID / 硬件 ID)
  - find_mtt_devices()      过滤 VEN_1ED5 (摩尔线程) 设备
  - bus_ranges(instance_id) 读取该设备被 OS 分配的 BAR / 总线资源区间
  - device_info(...)        组装成 dict, 便于 CLI / JSON 输出

边界: SetupAPI 只能给出 OS 已分配的资源, 无法给出 BAR 原始寄存器值, 也无法
      读取扩展配置空间; 那些仍需 kernel_io 的配置空间通道.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
try:
    from ctypes import ole32
except ImportError:  # pragma: no cover
    ole32 = ctypes.WinDLL("ole32")
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# PCI 总线类 (注意: 4d36e968 是 Display 类, PCI Bus 类为 4d36e970)
GUID_DEVCLASS_PCI = "{4d36e970-e325-11ce-bfc1-08002be10318}"
GUID_DEVCLASS_DISPLAY = "{4d36e968-e325-11ce-bfc1-08002be10318}"
GUID_DEVCLASS_USB = "{36fc9e60-c465-11cf-8056-444553540000}"
GUID_DEVCLASS_SYSTEM = "{4d36e97d-e325-11ce-bfc1-08002be10318}"

# 逐一按类枚举 (NULL GUID 的全设备枚举在 Win10 上不可枚举)
ENUM_CLASS_GUIDS = [GUID_DEVCLASS_PCI, GUID_DEVCLASS_DISPLAY, GUID_DEVCLASS_USB,
                    GUID_DEVCLASS_SYSTEM]

DIGCF_PRESENT = 0x02
DIGCF_ALLCLASSES = 0x100
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

SPDRP_HARDWAREID = 1
SPDRP_FRIENDLYNAME = 12
SPDRP_MFG = 11
SPDRP_SERVICE = 0x4C

# DEVPKEY_Device_Resource_BusRanges = {a45c254e-df1c-4efd-8020-67d146a850e0} 19
_PKEY_FMTID = (0xA45C254E, 0xDF1C, 0x4EFD, 0x8020, 0x67D146A850E0)
DEVPKEY_Resource_BusRanges = _PKEY_FMTID + (19,)

# 资源类型 (CM_RESOURCE_TYPE)
RESOURCE_MEMORY = 1
RESOURCE_IO = 2
RESOURCE_IRQ = 3

RESOURCE_TYPE_NAMES = {1: "Memory", 2: "IO", 3: "IRQ"}


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def parse(cls, text: str) -> "GUID":
        g = cls()
        ole32.CLSIDFromString(ctypes.c_wchar_p(text), ctypes.byref(g))
        return g


class PROPERTYKEY(ctypes.Structure):
    _fields_ = [
        ("fmtid", GUID),
        ("pid", ctypes.c_ulong),
    ]


class SP_DEVINFO_DATA(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("ClassGuid", GUID),
        ("DevInst", wintypes.DWORD),
        ("Reserved", ctypes.POINTER(wintypes.DWORD)),
    ]


class PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wintypes.USHORT),
        ("wReserved1", wintypes.USHORT),
        ("wReserved2", wintypes.USHORT),
        ("wReserved3", wintypes.USHORT),
        ("data", ctypes.c_byte * 8),
    ]


# ---------------------------------------------------------------------------
# SetupAPI 绑定
# ---------------------------------------------------------------------------

def _setupapi():
    dll = ctypes.WinDLL("setupapi", use_last_error=True)
    dll.SetupDiGetClassDevsW.argtypes = [ctypes.POINTER(GUID), wintypes.LPCWSTR,
                                         wintypes.HWND, wintypes.DWORD]
    dll.SetupDiGetClassDevsW.restype = ctypes.c_void_p
    dll.SetupDiEnumDeviceInfo.argtypes = [ctypes.c_void_p, wintypes.DWORD,
                                          ctypes.POINTER(SP_DEVINFO_DATA)]
    dll.SetupDiEnumDeviceInfo.restype = wintypes.BOOL
    dll.SetupDiGetDeviceInstanceIdW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(SP_DEVINFO_DATA), wintypes.LPWSTR,
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    dll.SetupDiGetDeviceInstanceIdW.restype = wintypes.BOOL
    dll.SetupDiGetDeviceRegistryPropertyW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(SP_DEVINFO_DATA), wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    dll.SetupDiGetDeviceRegistryPropertyW.restype = wintypes.BOOL
    dll.SetupDiGetDevicePropertyW.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(SP_DEVINFO_DATA),
        ctypes.POINTER(PROPERTYKEY), ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    dll.SetupDiGetDevicePropertyW.restype = wintypes.BOOL
    dll.SetupDiDestroyDeviceInfoList.argtypes = [ctypes.c_void_p]
    dll.SetupDiDestroyDeviceInfoList.restype = wintypes.BOOL
    return dll


def _reg_property(dll, hdev, devinfo, prop) -> Optional[str]:
    buf = ctypes.create_unicode_buffer(2048)
    needed = wintypes.DWORD()
    if dll.SetupDiGetDeviceRegistryPropertyW(hdev, ctypes.byref(devinfo), prop,
                                             buf, ctypes.sizeof(buf),
                                             ctypes.byref(needed)):
        return buf.value
    return None


def _multi_sz(dll, hdev, devinfo, prop) -> List[str]:
    """读取 REG_MULTI_SZ 型注册表属性 (如 SPDRP_HARDWAREID)."""
    size = wintypes.DWORD(0)
    dll.SetupDiGetDeviceRegistryPropertyW(hdev, ctypes.byref(devinfo), prop,
                                         None, 0, ctypes.byref(size))
    if size.value == 0:
        return []
    buf = ctypes.create_unicode_buffer(size.value // 2 + 1)
    if not dll.SetupDiGetDeviceRegistryPropertyW(hdev, ctypes.byref(devinfo), prop,
                                                 buf, ctypes.sizeof(buf),
                                                 ctypes.byref(size)):
        return []
    return [s for s in buf.value.split("\x00") if s]


# ---------------------------------------------------------------------------
# 枚举
# ---------------------------------------------------------------------------

def list_pci_devices(present_only: bool = True) -> List[Dict]:
    """枚举本机所有 PCI 功能 (实例 ID 以 'PCI\\' 开头).

    做法: 按若干设备类 GUID 逐个 SetupDiGetClassDevs, 合并去重。
    """
    dll = _setupapi()
    flags = DIGCF_PRESENT if present_only else 0
    out: List[Dict] = []
    seen = set()
    for gtext in ENUM_CLASS_GUIDS:
        guid = GUID.parse(gtext)
        hdev = dll.SetupDiGetClassDevsW(ctypes.byref(guid), None, None, flags)
        if hdev == INVALID_HANDLE_VALUE:
            continue
        try:
            idx = 0
            while True:
                info = SP_DEVINFO_DATA()
                info.cbSize = ctypes.sizeof(SP_DEVINFO_DATA)
                if not dll.SetupDiEnumDeviceInfo(hdev, idx, ctypes.byref(info)):
                    break
                idx += 1
                need = wintypes.DWORD(0)
                dll.SetupDiGetDeviceInstanceIdW(hdev, ctypes.byref(info), None, 0,
                                               ctypes.byref(need))
                ibuf = ctypes.create_unicode_buffer(need.value + 1)
                if not dll.SetupDiGetDeviceInstanceIdW(hdev, ctypes.byref(info), ibuf,
                                                       ctypes.sizeof(ibuf),
                                                       ctypes.byref(need)):
                    continue
                iid = ibuf.value
                if not iid.upper().startswith("PCI\\"):
                    continue
                if iid in seen:
                    continue
                seen.add(iid)
                out.append({
                    "instance_id": iid,
                    "friendly": _reg_property(dll, hdev, info,
                                              SPDRP_FRIENDLYNAME) or "",
                    "mfg": _reg_property(dll, hdev, info, SPDRP_MFG) or "",
                    "service": _reg_property(dll, hdev, info, SPDRP_SERVICE) or "",
                    "hardware_ids": _multi_sz(dll, hdev, info, SPDRP_HARDWAREID),
                })
        finally:
            dll.SetupDiDestroyDeviceInfoList(hdev)
    return out


def bus_ranges(instance_id: str) -> List[Dict]:
    """读取设备被 OS 分配的总线资源 (BAR 内存 / IO 区间)."""
    dll = _setupapi()
    guid = GUID.parse(GUID_DEVCLASS_PCI)
    hdev = dll.SetupDiGetClassDevsW(ctypes.byref(guid), None, None,
                                     DIGCF_PRESENT)
    if hdev == INVALID_HANDLE_VALUE:
        return []
    out: List[Dict] = []
    try:
        idx = 0
        while True:
            info = SP_DEVINFO_DATA()
            info.cbSize = ctypes.sizeof(SP_DEVINFO_DATA)
            if not dll.SetupDiEnumDeviceInfo(hdev, idx, ctypes.byref(info)):
                break
            idx += 1
            need = wintypes.DWORD(0)
            dll.SetupDiGetDeviceInstanceIdW(hdev, ctypes.byref(info), None, 0,
                                           ctypes.byref(need))
            ibuf = ctypes.create_unicode_buffer(need.value + 1)
            if not dll.SetupDiGetDeviceInstanceIdW(hdev, ctypes.byref(info), ibuf,
                                                   ctypes.sizeof(ibuf),
                                                   ctypes.byref(need)):
                continue
            if ibuf.value != instance_id:
                continue
            pk = PROPERTYKEY(fmtid=GUID.parse(
                "{%08X-%04X-%04X-%04X-%012X}" % (
                    _PKEY_FMTID[0], _PKEY_FMTID[1], _PKEY_FMTID[2],
                    _PKEY_FMTID[3], _PKEY_FMTID[4])), pid=19)
            size = wintypes.DWORD(0)
            dll.SetupDiGetDevicePropertyW(hdev, ctypes.byref(info),
                                          ctypes.byref(pk), None, 0,
                                          ctypes.byref(size), 0)
            if size.value == 0:
                return out
            buf = ctypes.create_string_buffer(size.value)
            if not dll.SetupDiGetDevicePropertyW(hdev, ctypes.byref(info),
                                                 ctypes.byref(pk), buf,
                                                 ctypes.sizeof(buf),
                                                 ctypes.byref(size), 0):
                return out
            raw = buf.raw[:size.value]
            # CM_RESOURCE_RANGE: Start, Length, Type (各 4 字节)
            n = len(raw) // 12
            for i in range(n):
                start, length, rtype = (
                    int.from_bytes(raw[i * 12:i * 12 + 4], "little"),
                    int.from_bytes(raw[i * 12 + 4:i * 12 + 8], "little"),
                    int.from_bytes(raw[i * 12 + 8:i * 12 + 12], "little"))
                out.append({"start": start, "length": length, "type": rtype,
                            "type_name": RESOURCE_TYPE_NAMES.get(rtype,
                                                                str(rtype))})
            break
    finally:
        dll.SetupDiDestroyDeviceInfoList(hdev)
    return out


def find_mtt_devices(vid: int = 0x1ED5) -> List[Dict]:
    """返回所有摩尔线程 (VID 0x1ED5) 的 PCI 功能."""
    out = []
    for d in list_pci_devices():
        for hid in d["hardware_ids"]:
            if f"VEN_{vid:04X}" in hid.upper():
                d = dict(d)
                d["is_mtt"] = True
                out.append(d)
                break
    return out


def parse_pci_id(instance_id: str) -> Dict:
    """从实例 ID 解析 BDF / VID / DID / SUBSYS."""
    import re
    m = re.match(r"PCI\\VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})"
                 r"(?:&SUBSYS_([0-9A-F]{8}))?&REV_([0-9A-F]{2})"
                 r"\\([^\\]+)", instance_id, re.I)
    if not m:
        return {}
    tail = m.group(5)
    bdf = tail.split("&")[0]
    out = {"vid": int(m.group(1), 16), "did": int(m.group(2), 16),
           "rev": int(m.group(4), 16)}
    if m.group(3):
        out["subsys"] = m.group(3).upper()
    if bdf and ")" in bdf:
        out["bdf"] = bdf
    return out


if __name__ == "__main__":
    import json
    devs = list_pci_devices()
    print(f"PCI 设备 {len(devs)} 个")
    for d in devs:
        if not d["hardware_ids"]:
            continue
        print(" ", d["instance_id"])
    print("--- MTT ---")
    print(json.dumps(find_mtt_devices(), ensure_ascii=False, indent=2))
