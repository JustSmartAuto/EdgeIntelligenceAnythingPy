#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kernel_io.py — mtt_egpu 内核 I/O 通道。

利用逆向得到的已签名驱动 didriver64.sys (摩尔线程签名, PES 包自带)
作为内核代理, 从纯 Python 用户态获得:

  1) 服务生命周期管理 —— Service Control Manager (advapi32, ctypes)
  2) I/O 端口读写     —— \\\\.\\MtDirectIO, IOCTL 0x8D103440/0x8D103444
                        (协议见 ../didriver64_repro, 偏移证据同)

本文件只用 Python 标准库。
"""

from __future__ import annotations

import ctypes
import struct
import sys
from typing import Optional, Protocol

# ---------------------------------------------------------------------------
# 逆向协议常量 (didriver64.sys sub_140001020)
# ---------------------------------------------------------------------------

USER_MODE_NAME = "\\\\.\\MtDirectIO"
IOCTL_READ_PORT = 0x8D103440    # CTL_CODE(0x8D10, 0xD10, METHOD_BUFFERED, ANY)
IOCTL_WRITE_PORT = 0x8D103444   # CTL_CODE(0x8D10, 0xD11, METHOD_BUFFERED, ANY)
INPUT_BUFFER_MIN = 12           # WORD port + pad + DWORD value + DWORD width

WIDTH_BYTE, WIDTH_WORD, WIDTH_DWORD = 1, 2, 3


class IoBackend(Protocol):
    """端口 I/O 后端抽象: 真实驱动与模拟器共用同一接口。"""

    def inp(self, port: int, width: int) -> int: ...
    def outp(self, port: int, width: int, value: int) -> None: ...


# ---------------------------------------------------------------------------
# 服务管理 (SCM)
# ---------------------------------------------------------------------------

SERVICE_NAME = "MtDirectIO"

_SC_MANAGER_ALL_ACCESS = 0xF003F
_SERVICE_ALL_ACCESS = 0xF01FF
_SERVICE_KERNEL_DRIVER = 0x00001
_SERVICE_DEMAND_START = 0x00003
_SERVICE_ERROR_IGNORE = 0x00000
_SERVICE_CONTROL_STOP = 0x00001
_SERVICE_QUERY_STATUS = 0x00004

_ERROR_SERVICE_EXISTS = 1073
_ERROR_SERVICE_NOT_ACTIVE = 1062
_ERROR_SERVICE_DOES_NOT_EXIST = 1060


class ServiceError(OSError):
    pass


def _advapi() -> ctypes.WinDLL:
    if sys.platform != "win32":
        raise ServiceError("仅支持 Windows")
    return ctypes.WinDLL("advapi32", use_last_error=True)


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def require_admin() -> None:
    if not is_admin():
        raise ServiceError("需要管理员权限 (请以管理员身份运行)")


class SERVICE_STATUS(ctypes.Structure):
    _fields_ = [
        ("dwServiceType", ctypes.c_ulong),
        ("dwCurrentState", ctypes.c_ulong),
        ("dwControlsAccepted", ctypes.c_ulong),
        ("dwWin32ExitCode", ctypes.c_ulong),
        ("dwServiceSpecificExitCode", ctypes.c_ulong),
        ("dwCheckPoint", ctypes.c_ulong),
        ("dwWaitHint", ctypes.c_ulong),
    ]


class DirectIOService:
    """didriver64.sys 的 SCM 生命周期管理。"""

    STATE_NAMES = {
        1: "STOPPED", 2: "START_PENDING", 3: "STOP_PENDING",
        4: "RUNNING", 5: "CONTINUE_PENDING", 6: "PAUSE_PENDING", 7: "PAUSED",
    }

    def __init__(self, sys_path: Optional[str] = None):
        self.sys_path = sys_path
        self._adv = _advapi()
        # 64 位句柄必须显式声明, 否则默认 int 截断成无效句柄(错误 6)
        self._adv.OpenSCManagerW.restype = ctypes.c_void_p
        self._adv.OpenSCManagerW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p,
                                             ctypes.c_ulong]
        self._adv.OpenServiceW.restype = ctypes.c_void_p
        self._adv.OpenServiceW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p,
                                           ctypes.c_ulong]
        self._adv.CreateServiceW.restype = ctypes.c_void_p
        self._adv.CreateServiceW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_ulong,
            ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_wchar_p,
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_wchar_p,
            ctypes.c_wchar_p]
        self._adv.CloseServiceHandle.argtypes = [ctypes.c_void_p]
        self._adv.QueryServiceStatus.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._adv.StartServiceW.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                            ctypes.c_void_p]
        self._adv.ControlService.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                             ctypes.c_void_p]
        self._adv.DeleteService.argtypes = [ctypes.c_void_p]
        self._scm = None

    # -- 内部 ---------------------------------------------------------
    def _open_scm(self):
        if self._scm is None:
            self._scm = self._adv.OpenSCManagerW(
                None, None, _SC_MANAGER_ALL_ACCESS)
            if not self._scm:
                raise ServiceError(f"OpenSCManager 失败: {ctypes.get_last_error()}")
        return self._scm
    def _open_service(self, desired: int = _SERVICE_ALL_ACCESS):
        h = self._adv.OpenServiceW(
            self._open_scm(), SERVICE_NAME, desired)
        if not h:
            err = ctypes.get_last_error()
            if err == _ERROR_SERVICE_DOES_NOT_EXIST:
                raise ServiceError(f"服务 {SERVICE_NAME} 未安装 (先 install)")
            raise ServiceError(f"OpenService 失败: {err}")
        return h

    # -- 公共操作 ------------------------------------------------------
    def status(self) -> str:
        try:
            h = self._open_service(_SERVICE_QUERY_STATUS)
        except ServiceError as e:
            if "未安装" in str(e):
                return "NOT_INSTALLED"
            raise
        try:
            st = SERVICE_STATUS()
            if not self._adv.QueryServiceStatus(h, ctypes.byref(st)):
                raise ServiceError(f"QueryServiceStatus: {ctypes.get_last_error()}")
            return self.STATE_NAMES.get(st.dwCurrentState, str(st.dwCurrentState))
        finally:
            self._adv.CloseServiceHandle(h)

    def install(self) -> None:
        """把 didriver64.sys 注册为内核驱动服务。"""
        require_admin()
        if not self.sys_path:
            raise ServiceError("install 需要 --sys <didriver64.sys 路径>")
        import os
        sys_path = os.path.abspath(self.sys_path)
        if not os.path.isfile(sys_path):
            raise ServiceError(f"文件不存在: {sys_path}")
        try:
            existing = self._open_service()
            self._adv.CloseServiceHandle(existing)
            raise ServiceError(f"服务已存在 (可直接 start): {SERVICE_NAME}")
        except ServiceError as e:
            if "未安装" not in str(e):
                raise
        h = self._adv.CreateServiceW(
            self._open_scm(), SERVICE_NAME, SERVICE_NAME,
            _SERVICE_ALL_ACCESS, _SERVICE_KERNEL_DRIVER,
            _SERVICE_DEMAND_START, _SERVICE_ERROR_IGNORE,
            sys_path, None, None, None, None, None)
        if not h:
            err = ctypes.get_last_error()
            if err == _ERROR_SERVICE_EXISTS:
                return  # 竞态: 已被别人装好
            raise ServiceError(f"CreateService 失败: {err}")
        self._adv.CloseServiceHandle(h)

    def start(self) -> None:
        require_admin()
        h = self._open_service()
        try:
            if not self._adv.StartServiceW(h, 0, None):
                err = ctypes.get_last_error()
                if err in (1056,):  # ERROR_SERVICE_ALREADY_RUNNING
                    pass
                elif err == 577:  # ERROR_INVALID_IMAGE_HASH: 签名被拒
                    raise ServiceError(
                        "StartService 被签名策略拒绝 (0x577)。该系统强制要求 "
                        "Microsoft 签名的内核驱动; 需开启测试签名或换用可加载的系统。")
                else:
                    raise ServiceError(f"StartService 失败: {err}")
        finally:
            self._adv.CloseServiceHandle(h)

    def stop(self) -> None:
        require_admin()
        h = self._open_service()
        try:
            st = SERVICE_STATUS()
            if not self._adv.ControlService(
                    h, _SERVICE_CONTROL_STOP, ctypes.byref(st)):
                err = ctypes.get_last_error()
                if err != _ERROR_SERVICE_NOT_ACTIVE:
                    raise ServiceError(f"ControlService(STOP) 失败: {err}")
        finally:
            self._adv.CloseServiceHandle(h)

    def uninstall(self) -> None:
        require_admin()
        h = self._open_service()
        try:
            self._adv.ControlService(h, _SERVICE_CONTROL_STOP,
                                     ctypes.byref(SERVICE_STATUS()))
        except ServiceError:
            pass
        finally:
            try:
                if not self._adv.DeleteService(h):
                    raise ServiceError(
                        f"DeleteService 失败: {ctypes.get_last_error()}")
            finally:
                self._adv.CloseServiceHandle(h)


# ---------------------------------------------------------------------------
# 端口 I/O 客户端 (与真实 didriver64.sys 通信)
# ---------------------------------------------------------------------------

class PortIoClient(IoBackend):
    """经 \\\\.\\MtDirectIO 的端口 I/O(`in`/`out` 指令)。

    每次操作一个往返; 扫描 PCI 总线时约 65536 次 DWORD 读的上限,
    但空设备先读 VID 一次即可跳过, 实际只 32k*2 次左右, 可接受。
    """

    def __init__(self, name: str = USER_MODE_NAME):
        if sys.platform != "win32":
            raise OSError("真实客户端仅支持 Windows")
        self.name = name
        self.handle = None
        k32 = ctypes.windll.kernel32
        k32.CreateFileW.restype = ctypes.c_void_p
        self._CreateFileW = k32.CreateFileW
        self._DeviceIoControl = k32.DeviceIoControl
        self._CloseHandle = k32.CloseHandle

    def open(self) -> "PortIoClient":
        h = self._CreateFileW(
            self.name, 0xC0000000, 0, None, 3, 0x80, None)  # R|W, EXISTING, NORMAL
        if h in (None, -1, 0xFFFFFFFFFFFFFFFF):
            raise OSError(f"打开 {self.name} 失败 (GetLastError="
                          f"{ctypes.get_last_error()}); 设备是否已 Start?")
        self.handle = h
        return self

    def close(self) -> None:
        if self.handle:
            self._CloseHandle(self.handle)
            self.handle = None

    def __enter__(self) -> "PortIoClient":
        return self.open()

    def __exit__(self, *_exc) -> None:
        self.close()

    # -- IoBackend ------------------------------------------------------
    def _ctl(self, code: int, port: int, value: int, width: int) -> int:
        in_buf = struct.pack("<H2xII", port, value, width)
        out_buf = ctypes.create_string_buffer(INPUT_BUFFER_MIN)
        n = ctypes.c_ulong(0)
        ok = self._DeviceIoControl(
            self.handle, code,
            in_buf, len(in_buf),
            out_buf, ctypes.sizeof(out_buf), ctypes.byref(n), None)
        if not ok:
            raise OSError(f"DeviceIoControl(0x{code:08X}) 失败: "
                          f"{ctypes.get_last_error()}")
        # 读操作: 值在返回缓冲头部 (驱动把 [rcx+4] 复制到 [rcx])
        return struct.unpack_from("<I", out_buf.raw, 0)[0]

    def inp(self, port: int, width_code: int = WIDTH_DWORD) -> int:
        return self._ctl(IOCTL_READ_PORT, port, 0, width_code)

    def outp(self, port: int, width_code: int, value: int) -> None:
        self._ctl(IOCTL_WRITE_PORT, port, value, width_code)

    # 语义化别名 --------------------------------------------------------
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
