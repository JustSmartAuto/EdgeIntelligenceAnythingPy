#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_selftest.py — mtt_egpu 全栈离线自测(仿真后端, 不需要硬件/管理员)。

用 dev_sim 仿真的主机(含 MTT eGPU 43:00.0)走一遍:
  PCI 机制一读写 -> 枚举 -> MTT 定位 -> 型号识别 -> BAR/能力解码
  -> bring-up 命令位 -> 热插拔事件
"""

from __future__ import annotations

import struct
import sys

from mtt_egpu import identity, pci, power
from mtt_egpu.dev_sim import SimKernelBackend, build_test_host
from mtt_egpu.watch import EGpuWatcher

fails = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def main() -> int:
    cfg = build_test_host()
    io = SimKernelBackend(cfg)

    # --- PCI 机制一 --------------------------------------------------
    d = pci.PciDevice(io, (0x43, 0, 0))
    check("读 VID=1ED5", d.vid == 0x1ED5, hex(d.vid))
    check("读 DID=0201(S80)", d.did == 0x0201, hex(d.did))
    check("class=3D 控制器", (d.class_code, d.subclass) == (0x03, 0x02))
    check("多功能头(0x80)", d.is_multi_function())

    # 无效地址读回全 F
    ghost = pci.PciDevice(io, (0x44, 0, 0))
    check("空槽 VID=FFFF", ghost.vid == 0xFFFF)

    # 窄读: 8/16 位 (读-改-写路径在模拟后端走整字读 + 移位)
    check("rev_id 窄读", d.rev_id == 0x01, hex(d.rev_id))
    v16 = d.read(0x00, pci.WIDTH_WORD)
    check("WORD 读 VID", v16 == 0x1ED5, hex(v16))

    # 写读回环(能力指针旁的安全寄存器? 用 cmd)
    d.set_cmd(0x0007)
    check("命令字写读回环", d.cmd == 0x0007, hex(d.cmd))

    # --- 枚举 ----------------------------------------------------------
    devices = pci.scan_bus(io)
    bdfs = {(x.bus, x.dev, x.fn) for x in devices}
    print(f"    枚举到 {len(devices)} 个功能: "
          + " ".join(f"{b:02X}:{dv:02X}.{f}" for b, dv, f in sorted(bdfs)))
    check("发现 eGPU 43:00.0", (0x43, 0, 0) in bdfs)
    check("发现音频功能 43:00.1", (0x43, 0, 1) in bdfs)
    check("发现 Host Bridge 00:00.0", (0, 0, 0) in bdfs)

    gpus = pci.find_mtt_gpus(io)
    check("find_mtt_gpus 命中 2 个(3D+音频)", len(gpus) == 2, str(len(gpus)))

    # --- 型号识别 --------------------------------------------------------
    gpu0 = next(g for g in gpus if g.fn == 0)
    check("identity: 0201 -> MTT S80",
          identity.model_of(0x1ED5, 0x0201) == "MTT S80")
    check("identity: 音频 0201? 0200 -> Gen2 音频",
          identity.model_of(0x1ED5, 0x0200) == "MTT.Audio (Gen2 音频功能)")
    check("identity: 非 MTT VID -> None", identity.model_of(0x10DE, 0x2860) is None)

    # --- 能力链 -----------------------------------------------------
    caps = gpu0.caps()
    names = [c["name"] for c in caps]
    print("    能力链:", names)
    check("能力链含 MSI/PCIe/MSI-X", {"MSI", "PCIe", "MSI-X"} <= set(names))
    pcie = next(c for c in caps if c["id"] == pci.CAP_ID_PCIE)
    check("PCIe 链路 Gen3 x4 解码",
          pcie["link"]["speed"] == 3 and pcie["link"]["width"] == 4,
          str(pcie.get("link")))
    msix = next(c for c in caps if c["id"] == pci.CAP_ID_MSIX)
    check("MSI-X 8 向量", msix["msix"]["count"] == 8, str(msix["msix"]))
    check("MSI-X 表在 BAR2 偏移 0x2000",
          msix["msix"]["table_bar"] == 2 and msix["msix"]["table_off"] == 0x2000)

    # --- 链路带宽 -----------------------------------------------------
    bw = power.link_bandwidth_gbps(pcie["link"])
    print(f"    链路带宽 ≈ {bw:.1f} GB/s")
    check("Gen3 x4 ≈ 3.94 GB/s", abs(bw - 3.938) < 0.01, str(bw))

    # --- bring-up ------------------------------------------------------
    cmd0 = gpu0.cmd
    gpu0.set_cmd(cmd0 & ~0x0006)                 # 模拟 USB4 重连后失能
    check("模拟失能后 MEM/BM=0", (gpu0.cmd & 0x0006) == 0)
    power.ensure_enabled(gpu0)
    check("ensure_enabled 恢复 MEM|BM", (gpu0.cmd & 0x0006) == 0x0006,
          hex(gpu0.cmd))

    # --- 热插拔监控 ------------------------------------------------------
    w = EGpuWatcher(io, interval=0.01)
    events = w.poll_once()
    kinds = [e[1] for e in events]
    check("首次轮询产生 attach 事件", "attach" in kinds, str(events))
    w.handle(events)

    # 模拟拔出: 清空该功能的配置空间
    cfg.cfg.pop((0x43 << 8) | 1)                 # 音频功能消失
    ev2 = w.poll_once()
    detaches = [e for e in ev2 if e[1] == "detach"]
    check("拔出产生 detach 事件", len(detaches) >= 1, str(ev2))

    # 重新插回: 恢复头
    au = bytearray(64)
    struct.pack_into("<HH", au, 0, 0x1ED5, 0x0200)
    struct.pack_into("<BBBB", au, 8, 0x01, 0x00, 0x01, 0x04)
    cfg.add_function(0x43, 0, 1, bytes(au))
    ev3 = w.poll_once()
    attaches = [e for e in ev3 if e[1] == "attach"]
    check("重新插入产生 attach 事件", len(attaches) >= 1, str(ev3))

    # --- didriver64 端口语义(通道正确性, 机制一前后字节序) --------------
    io.out32(0x0CF8, 0x80000000)                 # bus0 dev0 fn0 off0
    v = io.in32(0x0CFC)
    check("机制一配置地址使能位读回", v == int.from_bytes(
        struct.pack("<HH", 0x1234, 0x1111), "little"), hex(v))

    print()
    if fails:
        print(f"自测失败 {len(fails)} 项: {fails}")
        return 1
    print("全部自测通过 —— mtt_egpu 栈在仿真主机上行为正确。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
