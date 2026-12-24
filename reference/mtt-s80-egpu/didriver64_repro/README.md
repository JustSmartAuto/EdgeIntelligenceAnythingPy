# didriver64.sys 纯标准库 Python 复现

## 范围

对 `MooreThreads/PES/350.160.2/didriver64.sys`（SHA-256
`fe5330ac5992510810153a7bebbd6ef72956f53cefc8ff648612d4afe1f65d25`）
逆向得到的全部驱动行为，用**纯 Python 3 标准库** 1:1 复现。

其余四个内核驱动（mtkm64/mtvpukm64/mtdispkm64/mtaudiokm64）依赖
WDF/PortCls/DxgKrnl 内核框架与 52 MB 内嵌固件，无法脱离 Windows 内核
宿主复现，不在本目录范围内（其静态情报见上级 `MTT驱动逆向分析报告.md`）。

## 逆向规格（依据 IDA Pro 8.3 反汇编逐指令核实）

- 设备：`\Device\MtDirectIO`，类型 `0x8D10`，非独占、无 ACL，符号链接 `\DosDevices\MtDirectIO`
- IOCTL（`CTL_CODE(0x8D10, 0xD10/0xD11, METHOD_BUFFERED, FILE_ANY_ACCESS)`）：
  - `0x8D103440` 读端口（`in al/ax/eax, dx`）
  - `0x8D103444` 写端口（`out dx, al/ax/eax`）
- SystemBuffer 12 字节：`+0 WORD port`、`+4 DWORD value`、`+8 DWORD width(1/2/3)`
- 读：结果零扩展写回 `[+4]` 并复制到 `[+0]`，`Information=4`
- 状态码：未知 IOCTL/非法宽度 → `0xC0000002`；输入 <12 → `0xC000000D`；读输出 <4 → `0xC0000023`
- Create/Close 直接成功；Unload 删符号链接后删设备

## 文件

- `didriver64.py` —— 单文件复现：
  - `Didriver64Simulator`：驱动行为模拟器（仿真 I/O 端口空间 + IRP 状态机）
  - `Didriver64Client`：与**真实**驱动通信的 Windows 用户态客户端（ctypes 标准库）
  - 内置 15 项自测，逐条对照反汇编断言

## 用法

```sh
# 自测（离线，无需驱动/管理员）
python didriver64.py

# 模拟器演示
python didriver64.py demo

# 真实驱动（需 didriver64.sys 已加载，管理员）
python didriver64.py read  <端口> <1|2|3>
python didriver64.py write <端口> <1|2|3> <值>
```

自测输出：15/15 PASS。
