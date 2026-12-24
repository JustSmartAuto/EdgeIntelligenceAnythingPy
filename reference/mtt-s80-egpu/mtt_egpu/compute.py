#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute.py — 运算任务接口(eGPU 计算路径)。

诚实的边界说明(依据逆向证据):
  GPU 运算的完整路径需要:
    1) PCIe 配置层本就绪(BAR/MSI-X/命令位)     —— 本栈已实现(pci/power)
    2) GPU 固件装载(mtfw, 见 mtkm64 逆向:       —— 未实现
       "Loading firmware, %s" / boot stage 状态机)
    3) VMC/MHI 会话与 DM 队列 doorbell(KICK)     —— 未实现
    4) 内核态命令缓冲映射与 fence 通知           —— 未实现

  2-4 依赖与固件的私有协议。逆向已给出协议名称与结构线索
  (mhi_hw_transfer / SubmitCommandDecodeCb / Kick-DM DM %d workItem ...),
  但没有实际显卡坞硬件无法录制真实报文序列, 贸然猜测寄存器写入
  会损坏设备/触发 FW_PANIC。因此本模块提供:

  - ComputeContext: 把一枚已 bring-up 的 GPU 封装为运算设备句柄
  - 设备就绪检查(BAR/命令位/链路/MSI-X 数量)
  - 访客模式(guest)接口探测 —— 与 mtvpukm64 的 vGPU 协议对应,
    供后续在获得真实硬件后接入命令通道

  在没有 MMIO 通道的机器上, ComputeContext 只能提供设备清单/状态,
  不做任何 GPU 寄存器写入。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from . import identity, pci, power
from .mmio import BarMap, MmioBackend, MmioError


@dataclass
class GpuStatus:
    bdf: str
    model: Optional[str]
    enabled: bool
    link: Optional[dict]
    msix_vectors: Optional[int]
    bars: list = field(default_factory=list)
    mmio_ready: bool = False
    notes: list = field(default_factory=list)


class ComputeContext:
    """一枚 MTT eGPU 的运算上下文。"""

    def __init__(self, io, backend: Optional[MmioBackend] = None):
        self.io = io
        self.backend = backend
        self._barmap: Optional[BarMap] = None

    def discover(self) -> list[pci.PciDevice]:
        return pci.find_mtt_gpus(self.io)

    def status(self, dev: pci.PciDevice) -> GpuStatus:
        st = GpuStatus(
            bdf=f"{dev.bus:02X}:{dev.dev:02X}.{dev.fn}",
            model=identity.model_of(dev.vid, dev.did),
            enabled=bool(dev.cmd & 0x0006),
            link=power.read_link_status(dev),
        )
        try:
            caps = dev.caps()
            for c in caps:
                if c["id"] == pci.CAP_ID_MSIX and "msix" in c:
                    st.msix_vectors = c["msix"]["count"]
        except Exception as e:
            st.notes.append(f"能力读取失败: {e}")
        try:
            st.bars = dev.bars()
        except Exception as e:
            st.notes.append(f"BAR 解码失败: {e}")
        if any(b.get("addr") == 0 for b in st.bars):
            st.notes.append("存在未分配 BAR")
        return st

    def open(self, dev: pci.PciDevice) -> None:
        """使能设备并尝试映射 BAR(需 MMIO 后端可用)。"""
        power.ensure_enabled(dev)
        if self.backend is None:
            raise MmioError(
                "无 MMIO 后端: 纯端口 I/O 通道无法访问 GPU 寄存器。"
                "见 mmio.py 注释与 README 的通道说明。")
        self._barmap = BarMap(self.backend)
        regions = self._barmap.map_bars(dev)
        if not regions:
            raise MmioError("没有可映射的 MMIO BAR")

    def close(self) -> None:
        if self._barmap:
            self._barmap.unmap_all()
            self._barmap = None
