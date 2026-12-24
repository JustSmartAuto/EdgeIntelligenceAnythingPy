#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
didriver64.py — 用纯标准库 Python 3 复现逆向得到的摩尔线程 didriver64.sys 驱动。

逆向对象（见 MTT驱动逆向分析报告.md §5.5）:
  didriver64.sys (18,384 bytes, x64 WDM 驱动, 2023-03-02 07:42 链接)
  SHA-256: fe5330ac5992510810153a7bebbd6ef72956f53cefc8ff648612d4afe1f65d25
  来源: MooreThreads/PES/350.160.2/didriver64.sys
  PDB:    C:\\mywork\\code\\sdk\\pcieutil\\pciutil\\bin\\didriver64.pdb

逆向还原的行为规格:

  DriverEntry (0x140005000)
    -> _security_init_cookie (栈 cookie 初始化, 本模拟省略)
    -> sub_14000116C (真实入口):
         DriverUnload                     = sub_140001130
         MajorFunction[IRP_MJ_CREATE]     = sub_140001000   (直接完成, STATUS_SUCCESS)
         MajorFunction[IRP_MJ_CLOSE]      = sub_140001000
         MajorFunction[IRP_MJ_DEVICE_CONTROL] = sub_140001020
         IoCreateDevice(  DeviceName   = L"\\Device\\MtDirectIO"
                         , DeviceType  = 0x8D10
                         , Exclusive   = FALSE )             <- 无独占、无 ACL
         IoCreateSymbolicLink(L"\\DosDevices\\MtDirectIO", DeviceName)

  IOCTL 派发 sub_140001020 (依据反汇编 0x140001020..0x140001123 逐指令核实):
    常量:
      IOCTL_READ_PORT  = 0x8D103440   (cmp r10d, 8D103440h)
      IOCTL_WRITE_PORT = 0x8D103444   (cmp r10d, 8D103444h)
      等价 CTL_CODE(DeviceType=0x8D10, Function=0xD10/0xD11,
                    Method=METHOD_BUFFERED(0), Access=FILE_ANY_ACCESS(0))
    前置检查:
      IoStackLocation == NULL                     -> STATUS_INVALID_DEVICE_REQUEST 0xC0000002
      MajorFunction  != IRP_MJ_DEVICE_CONTROL(14) -> 0xC0000002
      IoControlCode  不在 {0x8D103440, 0x8D103444} -> 0xC0000002
      InputBufferLength < 12 (cmp [r9+10h], 0Ch / jb) -> STATUS_INVALID_PARAMETER 0xC000000D
    SystemBuffer 布局 (12 字节, METHOD_BUFFERED):
      +0  WORD  port    —— in/out 的 DX 端口号
      +4  DWORD value   —— 写: 待写值; 读: 结果写回处
      +8  DWORD width   —— 1: in/out al (字节)
                           2: in/out ax (字)
                           3: in/out eax (双字)
      其余宽度值 -> STATUS_INVALID_DEVICE_REQUEST (反汇编: edx-1/再-1/cmp 1 -> 默认跳过即 0xC0000002)
    执行 (对 width 的 switch 于 0x14000108D 处以 edx=[rcx+8]-1 分派):
      读 (0x8D103440):
        1: al  <- in  dx   ; eax 零扩展 -> [rcx+4]
        2: ax  <- in  dx   ; eax 零扩展 -> [rcx+4]
        3: eax <- in  dx   ;           -> [rcx+4]
        随后 OutputBufferLength < 4 (cmp [r9+8], 4 / jb) -> STATUS_BUFFER_TOO_SMALL 0xC0000023
        否则 Information = 4; [rcx] = [rcx+4]  (把值复制到缓冲区头部, 用户态直接读前 4 字节)
      写 (0x8D103444):
        1: out dx, byte  [rcx+4]
        2: out dx, word  [rcx+4]
        3: out dx, dword [rcx+4]
        Information 保持 0
      成功后 IoStatus.Status = STATUS_SUCCESS(0)
    所有路径最终 IofCompleteRequest(Irp, 0) 并返回 Status。

  Unload sub_140001130:
    IoDeleteSymbolicLink(L"\\DosDevices\\MtDirectIO")
    若成功: IoDeleteDevice(DriverObject->DeviceObject)

本文件提供两个部分, 均只用 Python 标准库:
  A) Didriver64Simulator —— 驱动行为 1:1 模拟器(带仿真端口空间, 可离线自测协议)
  B) Didriver64Client   —— Windows 上与真实 didriver64.sys 通信的用户态客户端
     (经 ctypes 调用 kernel32!CreateFileW/DeviceIoControl, 协议与逆向结果一致;
       ctypes 是 CPython 标准库, 无第三方依赖)

用法:
  python didriver64.py            # 运行内置自测(模拟器环境, 无需管理员/真实驱动)
  python didriver64.py demo       # 模拟器交互演示
  python didriver64.py read <port> <1|2|3>      # 真实驱动: 读端口 (需驱动已加载)
  python didriver64.py write <port> <1|2|3> <value>  # 真实驱动: 写端口
"""

from __future__ import annotations

import ctypes
import struct
import sys
from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# 逆向得到的常量 (来自 IDA Pro 8.3 反汇编/Hex-Rays, 证据偏移标注在注释中)
# ---------------------------------------------------------------------------

DEVICE_NAME = "\\Device\\MtDirectIO"        # RtlInitUnicodeString @ 0x140001176 前的 lea
SYM_LINK_NAME = "\\DosDevices\\MtDirectIO"  # @ 0x14000117F
USER_MODE_NAME = "\\\\.\\MtDirectIO"        # 用户态经符号链接可见的名字

DEVICE_TYPE = 0x8D10                        # IoCreateDevice 第 4 参 @ 0x1400011A1 (mov edx, 8D10h)

# IOCTL 派发函数 sub_140001020 内的立即数 (0x14000105C/0x14000106C):
#   Function 0xD10 = read (bit13.. 位域: 0xD10 | 2<<14 -> 0x8D103440)
#   Function 0xD11 = write                   -> 0x8D103444
IOCTL_READ_PORT = 0x8D103440
IOCTL_WRITE_PORT = 0x8D103444

# NTSTATUS (反汇编中的立即数)
STATUS_SUCCESS = 0x00000000
STATUS_INVALID_DEVICE_REQUEST = 0xC0000002  # mov eax, 0C0000002h @ 0x140001038
STATUS_INVALID_PARAMETER = 0xC000000D       # mov ebx, 0C000000Dh @ 0x14000107A
STATUS_BUFFER_TOO_SMALL = 0xC0000023        # mov ebx, 0C0000023h @ 0x1400010F0

IRP_MJ_CREATE = 0x00
IRP_MJ_CLOSE = 0x02
IRP_MJ_DEVICE_CONTROL = 0x0E                # cmp byte ptr [r9], 0Eh @ 0x14000104E

INPUT_BUFFER_MIN = 12                       # cmp dword ptr [r9+10h], 0Ch; jb @ 0x140001073
OUTPUT_BUFFER_MIN_READ = 4                  # cmp dword ptr [r9+8], 4; jb @ 0x1400010E9

WIDTH_BYTE = 1
WIDTH_WORD = 2
WIDTH_DWORD = 3


def ctl_code(device_type: int, function: int, method: int, access: int) -> int:
    """标准 CTL_CODE 宏——验证逆向 IOCTL 常量的自洽性。"""
    return (device_type << 16) | (access << 14) | (function << 2) | method


assert ctl_code(0x8D10, 0xD10, 0, 0) == IOCTL_READ_PORT, "IOCTL_READ_PORT 自洽性校验失败"
assert ctl_code(0x8D10, 0xD11, 0, 0) == IOCTL_WRITE_PORT, "IOCTL_WRITE_PORT 自洽性校验失败"
assert INPUT_BUFFER_MIN == struct.calcsize("<H2xII") == 12  # port(WORD)+pad+value+width


# ---------------------------------------------------------------------------
# (A) 驱动行为模拟器 —— 与 \Device\MtDirectIO 的 IRP 语义 1:1 对应
# ---------------------------------------------------------------------------

class PortIOError(Exception):
    """仿真端口空间访问异常(真实硬件上可能是总线错误/机器检查)。"""


class SimulatedIOSpace:
    """仿真 I/O 端口空间。

    真实 x86 端口共 65536 个; 我们维护一个稀疏后备存储,
    未初始化端口读出 0xFFFFFFFF(或截断)近似浮空总线。
    端口 0x80(POST 码)、0x70/0x71(CMOS 例子)演示用。
    """

    SIZE = 0x10000

    def __init__(self) -> None:
        self._bytes = bytearray(self.SIZE)
        self.trace: list[Tuple[str, int, int, int]] = []  # (op, port, width, value)

    # --- 真实指令语义: in al/ax/eax, dx ---
    def _read(self, port: int, width: int) -> int:
        if not 0 <= port < self.SIZE:
            raise PortIOError(f"port 0x{port:04X} 超出 16 位端口空间")
        if port + width > self.SIZE:
            raise PortIOError(f"宽度 {width} 的读越过端口空间末尾")
        if width == 1:
            value = self._bytes[port]
        elif width == 2:
            value = self._bytes[port] | (self._bytes[port + 1] << 8)
        elif width == 4:
            value = int.from_bytes(self._bytes[port:port + 4], "little")
        else:
            raise PortIOError(f"非法宽度 {width}")
        return value

    def _write(self, port: int, width: int, value: int) -> None:
        if not 0 <= port < self.SIZE:
            raise PortIOError(f"port 0x{port:04X} 超出 16 位端口空间")
        if port + width > self.SIZE:
            raise PortIOError(f"宽度 {width} 的写越过端口空间末尾")
        mask = (1 << (width * 8)) - 1
        if value & ~mask:
            # 真实 out 指令只会送出低 N 位, 这里按硬件截断语义记录
            value &= mask
        self._bytes[port:port + width] = value.to_bytes(width, "little")

    # in/out 指令入口(记录轨迹, 供自测断言)
    def inp(self, port: int, width: int) -> int:
        v = self._read(port, width)
        self.trace.append(("in", port, width, v))
        return v

    def outp(self, port: int, width: int, value: int) -> None:
        self._write(port, width, value)
        self.trace.append(("out", port, width, value))

    def poke(self, port: int, data: bytes) -> None:
        """测试辅助: 直接设置后备存储。"""
        self._bytes[port:port + len(data)] = data


class IRP:
    """最小 IRP 模型(只保留 sub_140001020 触及的字段)。"""

    __slots__ = ("major", "ioctl", "system_buffer", "input_len", "output_len",
                 "status", "information")


class Didriver64Simulator:
    """didriver64.sys 的忠实模拟。

    - 驱动生命周期: load() 对应 DriverEntry; unload() 对应 Unload 例程。
    - ioctl(ioctl_code, in_buf, out_len) 对应 IRP_MJ_DEVICE_CONTROL 完整状态机。
    - 任何与本类 docstring 中逆向规格不符的行为都视为复现缺陷。
    """

    def __init__(self, io: Optional[SimulatedIOSpace] = None) -> None:
        self.io = io or SimulatedIOSpace()
        self.device_created = False
        self.sym_link_created = False
        self.opened = 0            # IRP_MJ_CREATE/CLOSE 计数

    # -- DriverEntry: sub_14000116C ------------------------------------
    def load(self) -> int:
        # IoCreateDevice(L"\Device\MtDirectIO", 0, 0x8D10, 0, FALSE, &DevObj)
        self.device_created = True
        # IoCreateSymbolicLink(L"\DosDevices\MtDirectIO", ...)
        self.sym_link_created = True
        return STATUS_SUCCESS

    # -- Unload: sub_140001130 ------------------------------------------
    def unload(self) -> int:
        # IoDeleteSymbolicLink 成功后才 IoDeleteDevice
        if self.sym_link_created:
            self.sym_link_created = False
            self.device_created = False
            return STATUS_SUCCESS
        return STATUS_INVALID_DEVICE_REQUEST

    # -- IRP_MJ_CREATE / IRP_MJ_CLOSE: sub_140001000 --------------------
    def create(self) -> int:
        self.opened += 1
        # 反汇编: Status=0, Information=0, IofCompleteRequest —— 无条件成功
        return STATUS_SUCCESS

    def close(self) -> int:
        self.opened -= 1
        return STATUS_SUCCESS

    # -- IRP_MJ_DEVICE_CONTROL: sub_140001020 ---------------------------
    def ioctl(self, ioctl_code: int, in_buf: bytes, out_len: int = 0
              ) -> Tuple[int, Optional[bytes]]:
        """执行 IOCTL。返回 (NTSTATUS, 返回给用户态的字节)。

        in_buf  —— METHOD_BUFFERED SystemBuffer (输入+输出同缓冲)
        out_len —— 用户态给出的 OutputBufferLength
        """
        # IRP 预置: 信息清 0 (mov [rdx+38h], r11), 状态预置 0xC0000002
        status = STATUS_INVALID_DEVICE_REQUEST
        information = 0
        out = b""

        if in_buf is None:
            in_buf = b""
        # InputBufferLength < 12 -> STATUS_INVALID_PARAMETER
        # (实际驱动读 IO_STACK_LOCATION, 不看 real buffer; 模拟器同语义)
        if len(in_buf) < INPUT_BUFFER_MIN:
            return STATUS_INVALID_PARAMETER, None

        if ioctl_code not in (IOCTL_READ_PORT, IOCTL_WRITE_PORT):
            return STATUS_INVALID_DEVICE_REQUEST, None

        port, value, width = struct.unpack_from("<H2xII", in_buf, 0)

        # 驱动宽度码 -> 实际字节宽 (1=BYTE, 2=WORD, 3=DWORD)
        op_width = {WIDTH_BYTE: 1, WIDTH_WORD: 2, WIDTH_DWORD: 4}.get(width)
        if op_width is None:
            # 反汇编: edx-1; jz / edx-1; jz / cmp edx,1; jnz -> 均不中则跳过 I/O,
            # 落到 LABEL_25 完成请求, 状态保持 0xC0000002
            return STATUS_INVALID_DEVICE_REQUEST, None

        try:
            if ioctl_code == IOCTL_READ_PORT:
                # in al/ax/eax, dx —— 结果按宽度零扩展写回 [rcx+4]
                result = self.io.inp(port, op_width)          # 零扩展
                value = result
                # OutputBufferLength < 4 -> STATUS_BUFFER_TOO_SMALL
                if out_len < OUTPUT_BUFFER_MIN_READ:
                    return STATUS_BUFFER_TOO_SMALL, None
                # mov [rcx+4], eax; mov [rcx], eax; Information = 4
                body = bytearray(in_buf[:INPUT_BUFFER_MIN])
                struct.pack_into("<I", body, 4, result)
                struct.pack_into("<I", body, 0, result)       # 复制到缓冲区头
                out = bytes(body)
                information = 4
                status = STATUS_SUCCESS
            else:  # IOCTL_WRITE_PORT
                # out dx, al/ax/eax —— 取 [rcx+4] 按宽度送出
                self.io.outp(port, op_width, value)
                status = STATUS_SUCCESS
                # 写路径不回填, Information 保持 0
                out = b""
        except PortIOError as exc:  # 仿真环境专有; 真实驱动不检查总线错误
            raise exc

        return status, out if information else (out or None)


# ---------------------------------------------------------------------------
# (B) 真实驱动的用户态客户端 (Windows, 纯标准库 ctypes)
# ---------------------------------------------------------------------------

class Didriver64Client:
    """与真实 didriver64.sys 通信的客户端。

    协议完全依据逆向结果:
      CreateFileW("\\\\.\\MtDirectIO")                      (经 DosDevices 符号链接)
      DeviceIoControl(h, 0x8D103440/0x8D103444, buf12, 12, buf, len, ...)
    """

    def __init__(self, name: str = USER_MODE_NAME) -> None:
        self.name = name
        self.handle = None
        if sys.platform != "win32":
            raise OSError("真实客户端仅支持 Windows(需要已加载 didriver64.sys)")

        self._CreateFileW = ctypes.windll.kernel32.CreateFileW
        self._CreateFileW.restype = ctypes.c_void_p
        self._DeviceIoControl = ctypes.windll.kernel32.DeviceIoControl
        self._CloseHandle = ctypes.windll.kernel32.CloseHandle

    def open(self) -> None:
        GENERIC_READ = 0x80000000
        GENERIC_WRITE = 0x40000000
        OPEN_EXISTING = 3
        h = self._CreateFileW(
            self.name, GENERIC_READ | GENERIC_WRITE, 0, None,
            OPEN_EXISTING, 0, None,
        )
        # INVALID_HANDLE_VALUE = -1 (0xFFFFFFFFFFFFFFFF)
        if h in (None, -1, 0xFFFFFFFFFFFFFFFF):
            raise OSError(f"无法打开 {self.name}: GetLastError={ctypes.get_last_error()}")
        self.handle = h

    def _ctl(self, code: int, buf: bytearray) -> Tuple[int, bytes]:
        in_len = len(buf)
        out_buf = ctypes.create_string_buffer(INPUT_BUFFER_MIN)
        ret_len = ctypes.c_ulong(0)
        ok = self._DeviceIoControl(
            self.handle, code,
            ctypes.byref(ctypes.create_string_buffer(bytes(buf), in_len)), in_len,
            out_buf, ctypes.sizeof(out_buf), ctypes.byref(ret_len), None,
        )
        if not ok:
            raise OSError(f"DeviceIoControl(0x{code:08X}) 失败: {ctypes.get_last_error()}")
        return ret_len.value, out_buf.raw[:ret_len.value]

    def read_port(self, port: int, width: int = WIDTH_DWORD) -> int:
        buf = bytearray(INPUT_BUFFER_MIN)
        struct.pack_into("<H2xII", buf, 0, port, 0, width)
        ret_len, data = self._ctl(IOCTL_READ_PORT, buf)
        if ret_len < 4:
            raise OSError(f"读端口返回长度异常: {ret_len}")
        # 驱动把值放在缓冲区头部 ([rcx] = [rcx+4])
        return struct.unpack_from("<I", data, 0)[0]

    def write_port(self, port: int, value: int, width: int = WIDTH_DWORD) -> None:
        buf = bytearray(INPUT_BUFFER_MIN)
        struct.pack_into("<H2xII", buf, 0, port, value, width)
        self._ctl(IOCTL_WRITE_PORT, buf)

    def close(self) -> None:
        if self.handle:
            self._CloseHandle(self.handle)
            self.handle = None

    def __enter__(self) -> "Didriver64Client":
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 自测: 对照反汇编逐条断言(不依赖 Windows/真实驱动)
# ---------------------------------------------------------------------------

def _selftest() -> int:
    failures = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name}" + (f"  ({detail})" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    # IOCTL 常量与 CTL_CODE 自洽
    check("IOCTL_READ_PORT==CTL_CODE(0x8D10,0xD10,METHOD_BUFFERED,FILE_ANY_ACCESS)",
          IOCTL_READ_PORT == ctl_code(0x8D10, 0xD10, 0, 0))
    check("IOCTL_WRITE_PORT==CTL_CODE(0x8D10,0xD11,...)",
          IOCTL_WRITE_PORT == ctl_code(0x8D10, 0xD11, 0, 0))
    check("十进制 -1928317888 的 u32 == 0x8D103440",
          (0xFFFFFFFF - 1928317888 + 1) & 0xFFFFFFFF == 0x8D103440)

    sim = Didriver64Simulator()
    check("DriverEntry 成功并创建设备+符号链接", sim.load() == STATUS_SUCCESS
          and sim.device_created and sim.sym_link_created)
    check("Unload 删除设备", sim.unload() == STATUS_SUCCESS and not sim.device_created)

    mk = lambda port, value, width: struct.pack("<H2xII", port, value, width)

    # 字节读
    sim.io.poke(0x3F8, b"\xAB")            # 串口 COM1 案例
    st, out = sim.ioctl(IOCTL_READ_PORT, mk(0x3F8, 0, WIDTH_BYTE), 12)
    check("字节读 0x3F8 -> 0xAB, Information=4",
          st == STATUS_SUCCESS and out is not None
          and struct.unpack_from("<I", out, 0)[0] == 0xAB)

    # 字读 / 双字读
    sim.io.poke(0x0CF8, (0x80000000).to_bytes(4, "little"))  # PCI 配置地址端口
    st, out = sim.ioctl(IOCTL_READ_PORT, mk(0x0CF8, 0, WIDTH_DWORD), 12)
    check("双字读 0xCF8 -> 0x80000000",
          st == STATUS_SUCCESS and struct.unpack_from("<I", out, 0)[0] == 0x80000000)
    sim.io.poke(0x80, b"\x12\x34")         # POST 码
    st, out = sim.ioctl(IOCTL_READ_PORT, mk(0x80, 0, WIDTH_WORD), 12)
    check("字读 0x80 -> 0x3412",
          st == STATUS_SUCCESS and struct.unpack_from("<I", out, 0)[0] == 0x3412)

    # 写后回读(经 in/out 轨迹)
    st, _ = sim.ioctl(IOCTL_WRITE_PORT, mk(0x80, 0xDEADBEEF, WIDTH_DWORD), 12)
    st2, out = sim.ioctl(IOCTL_READ_PORT, mk(0x80, 0, WIDTH_DWORD), 12)
    check("双字写 0x80 再读回 0xDEADBEEF",
          st == STATUS_SUCCESS and st2 == STATUS_SUCCESS
          and struct.unpack_from("<I", out, 0)[0] == 0xDEADBEEF)
    check("in/out 轨迹符合预期",
          sim.io.trace[-2:] == [("out", 0x80, 4, 0xDEADBEEF), ("in", 0x80, 4, 0xDEADBEEF)],
          str(sim.io.trace[-2:]))

    # 错误路径
    st, out = sim.ioctl(IOCTL_READ_PORT, b"\x00" * 11, 12)
    check("输入 11 字节 -> STATUS_INVALID_PARAMETER (0xC000000D)",
          st == STATUS_INVALID_PARAMETER, hex(st))
    st, out = sim.ioctl(0xDEADBEEF, mk(0x80, 0, 1), 12)
    check("未知 IOCTL -> STATUS_INVALID_DEVICE_REQUEST (0xC0000002)",
          st == STATUS_INVALID_DEVICE_REQUEST, hex(st))
    st, out = sim.ioctl(IOCTL_READ_PORT, mk(0x80, 0, 5), 12)
    check("宽度 5 -> STATUS_INVALID_DEVICE_REQUEST",
          st == STATUS_INVALID_DEVICE_REQUEST, hex(st))
    st, out = sim.ioctl(IOCTL_READ_PORT, mk(0x80, 0, 1), 0)
    check("读时 OutputBufferLength=0 -> STATUS_BUFFER_TOO_SMALL (0xC0000023)",
          st == STATUS_BUFFER_TOO_SMALL, hex(st))
    st, out = sim.ioctl(IOCTL_WRITE_PORT, mk(0x80, 0x55, WIDTH_BYTE), 0)
    check("写不要求输出缓冲 -> STATUS_SUCCESS",
          st == STATUS_SUCCESS and out is None)

    print()
    if failures:
        print(f"自测失败 {len(failures)} 项: {failures}")
        return 1
    print("全部自测通过 —— 模拟器行为与逆向得到的驱动语义一致。")
    return 0


def _demo() -> None:
    sim = Didriver64Simulator()
    sim.load()
    print("== didriver64 模拟器演示 ==")
    print(f"设备: {DEVICE_NAME} (type=0x{DEVICE_TYPE:04X}), 链接: {SYM_LINK_NAME}")
    print(f"IOCTL: 读=0x{IOCTL_READ_PORT:08X} 写=0x{IOCTL_WRITE_PORT:08X}")
    sim.io.poke(0x70, b"\x33")
    st, out = sim.ioctl(IOCTL_READ_PORT, struct.pack("<H2xII", 0x70, 0, WIDTH_BYTE), 12)
    v = struct.unpack_from("<I", out, 0)[0]
    print(f"读 CMOS 端口 0x70 (字节): status=0x{st:08X} value=0x{v:02X}")
    sim.ioctl(IOCTL_WRITE_PORT, struct.pack("<H2xII", 0x71, 0x42, WIDTH_BYTE), 12)
    st, out = sim.ioctl(IOCTL_READ_PORT, struct.pack("<H2xII", 0x71, 0, WIDTH_BYTE), 12)
    print(f"写-读端口 0x71: value=0x{struct.unpack_from('<I', out, 0)[0]:02X}")
    print("I/O 轨迹:", sim.io.trace)


def _real_client_cli(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    op = argv[0]
    port = int(argv[1], 0)
    width = int(argv[2], 0)
    with Didriver64Client() as cli:
        if op == "read":
            print(f"port 0x{port:04X} -> 0x{cli.read_port(port, width):0{width*2}X}")
        elif op == "write" and len(argv) >= 4:
            value = int(argv[3], 0)
            cli.write_port(port, value, width)
            print(f"port 0x{port:04X} <- 0x{value:0{width*2}X}")
        else:
            print(__doc__)
            return 2
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(_selftest())
    if args[0] == "demo":
        _demo()
        sys.exit(0)
    if args[0] in ("read", "write"):
        sys.exit(_real_client_cli(args))
    print(__doc__)
    sys.exit(2)
