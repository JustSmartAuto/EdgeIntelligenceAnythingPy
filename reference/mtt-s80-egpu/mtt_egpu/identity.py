#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
identity.py — MTT GPU 型号识别与资源清单。

DEV ID 映射来源: 逆向 wddm_driver.inf (§4.1) + mtkm64.sys 内嵌字符串表。
"""

from __future__ import annotations

from typing import Optional

# (VID, DID) -> (商用型号, 内部代号/世代提示)
# DID 来自 INF; 代号来自 mtkm64/mtvpu.bin 固件字符串(SUDI/QY1/QY2/PH1/PH1S/LS/M1000)
MTT_DEVICES: dict[int, tuple[str, Optional[str]]] = {
    0x0100: ("MTT.Audio (Gen1 音频功能)", None),
    0x0101: ("MTT.Audio (Gen1 音频功能)", None),
    0x0102: ("MTT S30", "Gen1 (SUDI 级)"),      # INF: S30 = 0102
    0x0105: ("MTT S50", "Gen1"),                 # INF: S50 = 0105
    0x0106: ("MTT.Audio (Gen1 音频功能)", None),
    0x0107: ("MTT X100", None),                  # INF: X100 = 0107
    0x0111: ("MTT.Audio (Gen1 音频功能)", None),
    0x0121: ("MTT.Audio (Gen1 音频功能)", None),
    0x0122: ("MTT.Audio (Gen1 音频功能)", None),
    0x0123: ("MTT.Audio (Gen1 音频功能)", None),
    0x01FF: ("MTT.Audio (Gen1 音频功能)", None),
    0x0200: ("MTT.Audio (Gen2 音频功能)", None),
    0x0201: ("MTT S80", "Gen2 (QY2 级)"),        # INF: S80 = 0201
    0x0202: ("MTT S70", "Gen2"),                 # INF: S70 = 0202
    0x0211: ("MTT X300", None),                  # INF: X300 = 0211
    0x0222: ("MTT S3000", None),                 # INF: S3000 = 0222
    0x0225: ("MTT S3000E", None),                # INF: S3000E = 0225
    0x0226: ("MTT S3000E", None),                # INF: S3000E = 0226
    0x02FF: ("MTT.Audio (Gen2 音频功能)", None),
    0x03FF: ("MTT.Audio (Gen3 音频功能)", None),
}

# mtkm64.sys "Moore Threads MTT xxx" 字符串表中的全集(INF 未必全列)
MTT_MARKETING_NAMES = [
    "S10", "S30", "S50", "S60", "S70", "S80", "S90",
    "S3000", "S3000E", "S4000", "X100", "X300",
]

# 显示类 class code
DISPLAY_CLASS = (0x03, 0x00)      # subclass 00, prog_if 00=VGA 02=3D 80=Other
AUDIO_CLASS = (0x04, 0x01)        # multimedia/audio


# (VID, DID) -> (商用型号, 内部代号/世代提示)
# 实机确认（2026-12-23，USB4 显卡坞）：
#   MTT S80 = DEV_0201, SUBSYS_02011ED5, 显示功能 CC_030000, 音频功能 DEV_02FF/CC_040100
MTT_SUBSYS: dict[str, str] = {
    "02011ED5": "摩尔线程自研板卡 (S80 eGPU, USB4 坞内实测)",
}


def model_of(vid: int, did: int, subsys: Optional[str] = None) -> Optional[str]:
    if vid != 0x1ED5:
        return None
    entry = MTT_DEVICES.get(did)
    name = entry[0] if entry else None
    if name and subsys and subsys in MTT_SUBSYS:
        return f"{name} [{MTT_SUBSYS[subsys]}]"
    return name


def is_gpu_function(vid: int, did: int, cls: tuple[int, int, int]) -> bool:
    """VID 匹配且 class code 为显示控制器(030000/030200/038000)。"""
    return vid == 0x1ED5 and cls[0] == 0x03


def is_audio_function(cls: tuple[int, int, int]) -> bool:
    return cls[0] == 0x04 and cls[1] == 0x01
