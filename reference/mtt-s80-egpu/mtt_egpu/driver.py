#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
driver.py — mtt_egpu 主入口: 安装/启动/枚举/监控 eGPU。

命令:
  init --sys <didriver64.sys>   安装并启动内核 I/O 服务
  status                        服务与设备状态
  scan                          枚举全 PCI 树
  gpu                           列出 MTT GPU(含型号/BAR/链路/能力)
  bringup                       对全部 MTT GPU 执行使能(MEM|BM)+BAR 检查
  watch [--interval N]          热插拔监控循环(Ctrl-C 退出)
  shutdown                      停止并卸载服务

示例:
  python -m mtt_egpu.driver init --sys D:\\path\\didriver64.sys
  python -m mtt_egpu.driver gpu
  python -m mtt_egpu.driver watch --interval 0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from . import identity, pci, pnp, power
from .kernel_io import DirectIOService, PortIoClient
from .watch import EGpuWatcher


def _get_io(args) -> PortIoClient:
    svc = DirectIOService()
    st = svc.status()
    if st != "RUNNING":
        print(f"[!] 服务状态: {st} (先 init)", file=sys.stderr)
        sys.exit(2)
    return PortIoClient().open()


def _device_info(dev: pci.PciDevice) -> dict:
    d = {"bdf": f"{dev.bus:02X}:{dev.dev:02X}.{dev.fn}",
         "vid": f"{dev.vid:04X}", "did": f"{dev.did:04X}",
         "model": identity.model_of(dev.vid, dev.did),
         "class": dev.class_str(), "rev": dev.rev_id,
         "cmd": f"{dev.cmd:04X}"}
    try:
        d["bars"] = [{"idx": b["idx"], "type": b["type"],
                      "addr": hex(b["addr"]), "size": hex(b["size"])}
                     for b in dev.bars()]
    except Exception as e:
        d["bars_error"] = str(e)
    caps = dev.caps()
    if caps:
        d["caps"] = [c["name"] for c in caps]
        for c in caps:
            if c["id"] == pci.CAP_ID_PCIE and "link" in c:
                lk = c["link"]
                d["link"] = {
                    "gen": lk["speed"], "width": lk["width"],
                    "bandwidth_gbps": round(power.link_bandwidth_gbps(lk), 1),
                }
            if c["id"] == pci.CAP_ID_MSIX and "msix" in c:
                d["msix_vectors"] = c["msix"]["count"]
    return d


def cmd_init(args) -> int:
    svc = DirectIOService(args.sys)
    if svc.status() == "NOT_INSTALLED":
        svc.install()
        print("[+] 服务已安装")
    svc.start()
    print(f"[+] 服务状态: {svc.status()}")
    with PortIoClient() as io:
        probe = io.in32(0x0CF8)
        print(f"[+] 端口自检: 0xCF8 读回 {probe & 0x8000_0000 and '含使能位' or probe:#010x}")
    return 0


def cmd_status(args) -> int:
    svc = DirectIOService()
    print(f"服务: {svc.status()}")
    if svc.status() != "RUNNING":
        return 0
    try:
        with PortIoClient() as io:
            gpus = pci.find_mtt_gpus(io)
            print(f"MTT GPU: {len(gpus)} 个")
            for g in gpus:
                print("  ", g.describe())
    except OSError as e:
        print("设备打开失败:", e)
    return 0


def cmd_scan(args) -> int:
    io = _get_io(args)
    devices = pci.scan_bus(io)
    print(f"共 {len(devices)} 个 PCI 功能:")
    for d in devices:
        print("  ", d.describe())
    return 0


def cmd_gpu(args) -> int:
    io = _get_io(args)
    gpus = pci.find_mtt_gpus(io)
    if not gpus:
        print("未发现摩尔线程 GPU (VID 0x1ED5)。检查显卡坞是否已连接/上电。")
        return 1
    info = [_device_info(g) for g in gpus]
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_bringup(args) -> int:
    io = _get_io(args)
    gpus = pci.find_mtt_gpus(io)
    if not gpus:
        print("未发现 MTT GPU")
        return 1
    rc = 0
    for g in gpus:
        print(f"[{g.describe()}]")
        bars = power.ensure_bars_assigned(g)
        warn = [b for b in bars if b.get("addr") == 0]
        for b in bars:
            mark = "!" if b.get("addr") == 0 else " "
            print(f" {mark} BAR{b['idx']}: {b['type']:5s} {b['addr']:#012x} +{b['size']:#x}")
        if warn:
            print(" [!] 存在未分配 BAR —— 设备可能未被 PnP 正常启动")
            rc = 1
        try:
            cmd = power.ensure_enabled(g)
            print(f" [+] CMD = {cmd:04X} (MEM|BUS MASTER 已使能)")
        except power.BringUpError as e:
            print(f" [!] 使能失败: {e}")
            rc = 1
    return rc


def cmd_watch(args) -> int:
    io = _get_io(args)

    def on_event(kind: str, bdf: str, info: dict) -> None:
        print(f"[{kind:12s}] {bdf} {info}")

    w = EGpuWatcher(io, interval=args.interval, on_event=on_event)
    print(f"监控中 (interval={args.interval}s, Ctrl-C 退出)")
    try:
        w.run_forever()
    except KeyboardInterrupt:
        w.stop()
        print("已停止")
    return 0


def cmd_pnp(args) -> int:
    """用户态设备探测: 无需内核驱动, 列出 PCI 设备与坞内 MTT GPU."""
    devs = pnp.list_pci_devices()
    print(f"PCI 功能 {len(devs)} 个 (SetupAPI 枚举)")
    mtts = pnp.find_mtt_devices()
    if not mtts:
        print("未发现摩尔线程设备 (VID 0x1ED5)")
    for d in mtts:
        ids = pnp.parse_pci_id(d["instance_id"])
        model = identity.model_of(ids.get("vid", 0), ids.get("did", 0),
                                 ids.get("subsys"))
        print(f"  {d['instance_id']}")
        print(f"    型号: {model}  VID={ids.get('vid', 0):04X} "
              f"DID={ids.get('did', 0):04X} SUBSYS={ids.get('subsys', '-')}")
        print(f"    名称: {d['friendly']}  服务: {d['service'] or '-'}")
        for hid in d["hardware_ids"][:4]:
            print(f"    HID: {hid}")
        for r in pnp.bus_ranges(d["instance_id"]):
            print(f"    资源: {r['type_name']} 0x{r['start']:X} +0x{r['length']:X}")
    return 0


def cmd_probe(args) -> int:
    """综合探测: 优先内核配置空间通道, 失败则回退用户态 PnP 枚举."""
    svc = DirectIOService()
    st = svc.status()
    print(f"[内核通道] didriver64 服务: {st}")
    if st == "RUNNING":
        try:
            with PortIoClient() as io:
                gpus = pci.find_mtt_gpus(io)
                print(f"[内核通道] 配置空间枚举到 MTT GPU: {len(gpus)} 个")
                for g in gpus:
                    print("  ", g.describe())
                    for b in g.bars():
                        print(f"    BAR{b['idx']} {b['type']:6s} "
                              f"0x{b['addr']:X} +0x{b['size']:X}")
                return 0 if gpus else 1
        except OSError as e:
            print(f"[内核通道] 失败: {e}")
    print("[用户态] 改用 SetupAPI 枚举:")
    return cmd_pnp(args)


def cmd_shutdown(args) -> int:
    svc = DirectIOService()
    if svc.status() == "NOT_INSTALLED":
        print("服务未安装")
        return 0
    svc.stop()
    svc.uninstall()
    print(f"[+] 服务状态: {svc.status()} (已卸载)")
    return 0


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(prog="mtt_egpu", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("init", help="安装并启动内核 I/O 服务")
    sp.add_argument("--sys", required=True, help="didriver64.sys 路径")
    sp.set_defaults(fn=cmd_init)

    for name, help_, fn in (("status", "服务与设备状态", cmd_status),
                            ("scan", "枚举 PCI 树", cmd_scan),
                            ("gpu", "MTT GPU 详情", cmd_gpu),
                            ("bringup", "使能 GPU (MEM|BM)+BAR 检查", cmd_bringup),
                            ("pnp", "用户态枚举 (无需内核驱动)", cmd_pnp),
                            ("probe", "综合探测 (内核优先, 回退用户态)", cmd_probe)):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)

    sp = sub.add_parser("watch", help="热插拔监控")
    sp.add_argument("--interval", type=float, default=1.0)
    sp.set_defaults(fn=cmd_watch)

    sp = sub.add_parser("shutdown", help="停止并卸载服务")
    sp.set_defaults(fn=cmd_shutdown)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
