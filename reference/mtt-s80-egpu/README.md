# mtt_egpu — 摩尔线程 MTT 外置显卡（USB4 显卡坞）纯 Python3 驱动

在**不使用原厂驱动栈**（mtkm64/mtvpukm64/mtdispkm64 不支持外置拓扑）的前提下，
用纯 Python 3 标准库（ctypes/struct 等，无任何第三方依赖）驱动 USB4 显卡坞中的
MTT GPU 承担运算任务。

## 架构

```
用户态 Python (本包)
├─ driver.py     CLI 主入口
├─ kernel_io.py  内核通道: didriver64.sys(逆向复用,摩尔线程签名) # 端口 I/O
├─ pci.py        PCI 配置空间(机制一 0xCF8/0xCFC)+枚举/BAR/能力解码
├─ pnp.py        用户态探测(SetupAPI): 无需内核驱动即可枚举 PCI/识别 MTT
├─ identity.py   DEV ID -> 型号(来自 INF+固件字符串逆向+实机确认)
├─ power.py      bring-up: MEM|BUS MASTER 使能、链路带宽
├─ watch.py      USB4 热插拔监控(断连重连自动重新 bring-up)
├─ mmio.py       BAR 映射(\\Device\\PhysicalMemory 通道, 条件可用)
├─ compute.py    运算上下文(就绪检查; 命令通道边界见其 docstring)
├─ dev_sim.py    仿真后端(纯软件模拟一台插了 MTT eGPU 的主机)
└─ test_selftest.py 全栈离线自测(25 项断言,不依赖硬件)
```

## 快速开始

```sh
# 1) 离线自测(无需硬件/管理员)
python test_selftest.py

# 2) 真实环境(管理员 PowerShell)
python -m mtt_egpu.driver init --sys <PES目录>\didriver64.sys
python -m mtt_egpu.driver scan    # 枚举 PCI 树
python -m mtt_egpu.driver gpu     # MTT GPU 详情(型号/BAR/链路/MSI-X)
python -m mtt_egpu.driver bringup # 使能 MEM|BUS MASTER
python -m mtt_egpu.driver watch   # 热插拔监控
python -m mtt_egpu.driver shutdown

# 3) 用户态探测(不需要内核驱动; 内核通道不可用时的回退路径)
python -m mtt_egpu.driver pnp     # 用户态枚举
python -m mtt_egpu.driver probe   # 内核通道优先, 失败自动回退 pnp
```

## 内核通道说明（重要）

GPU 驱动需要两类底层访问，通道现状：

| 访问类型 | 通道 | 状态 |
|---|---|---|
| PCI 配置空间 | didriver64.sys 端口 I/O（0xCF8/0xCFC） | 已实现（见下） |
| GPU 寄存器 MMIO | \\Device\\PhysicalMemory 映射 | 代码就绪；本机默认 ACL 拒绝（见 mmio.py 提示） |

**didriver64.sys 加载**：该驱动具有摩尔线程 Authenticode 签名（非微软交叉签名）。
Win10 1607+ 默认内核代码完整性策略会拒绝（StartService 错误 0x577，
本机 Win10 21H2 实测）。解决途径（三选一）：

1. `bcdedit /set testsigning on` + 重启（加载任意签名驱动；桌面显示水印）—— **本项目采用**
2. `bcdedit /set nointegritychecks on`（不推荐，弱化安全性）
3. 目标机使用已装载过 PES 的系统（该驱动此前已被原包安装服务）

**PhysicalMemory MMIO**：打开失败 0xC0000022 时，管理员执行：

```
reg add "HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management" /v ObUnsecureGlobalNames /t REG_MULTI_SZ /d PhysicalMemory /f
```

重启后生效（该内核选项允许用户态映射物理内存，本身是高风险设置，
仅在专用测试机启用）。

## 运算能力的边界（诚实的现状）

本栈目前完成 PCIe 层全部工作（枚举、识别、BAR、链路、bring-up、热插拔）。
**尚未实现** GPU 命令提交，原因与依据：

- 命令通道需要 GPU 固件配合（mtkm64 逆向证据：`Loading firmware, %s`、
  boot stage 状态机、`NotifyFirmwareConnect`）
- VPU 路径走 MHI 协议（`mhi_hw_transfer`/`SubmitCommandDecodeCb`），
  图形路径走 DM 队列 doorbell（`Kick-DM DM %d workItem`）——协议名与日志格式
  已从逆向掌握，但寄存器级报文序列需要真实硬件抓包确认；盲目写入会触发 FW_PANIC/设备复位

接入真实显卡坞后的推荐路径：先用 `driver.py watch` + `gpu` 确认设备就绪，
再基于 compute.py 的 ComputeContext 扩展命令通道（需要抓取一次原厂商的
初始化序列作为参照，可用本栈的 PCI 配置读写在另一台装载原厂驱动的机器上对照）。

## 测试

- `test_selftest.py`：25/25 通过（仿真主机：PCI 机制一、枚举、型号识别、
  能力链/BAR/链路解码、bring-up 回环、热插拔事件、端口语义）
- 真实环境已验证：服务安装/启动链路（SCM ctypes 全栈）、0x577 拒绝路径
  报错明确；用户态 SetupAPI 枚举实测可枚举 29 个 PCI 功能

---

## 实机联调（2026-12-23，USB4 显卡坞已插入）

完整记录见 **docs/USB4_eGPU_实机联调记录.md**，要点：

1. **坞内 GPU = MTT S80**：`PCI\VEN_1ED5&DEV_0201&SUBSYS_02011ED5`，class CC_030000，
   外加 HDMI/DP 音频功能 `DEV_02FF / CC_040100`；实例 ID 尾部 `&0&00080038`
   说明它是通过 USB4 PCIe 隧道挂在 Bus 08 上的。
2. **Win11 能枚举、Win10 不能**：本机 USB4 主机路由器 `PCI\VEN_8086&DEV_7EC2`
   在 Win10 21H2 上是 Code 28（无驱动）；Win11 侧靠微软 inbox
   `Usb4HostRouter.sys` + 兼容 ID `USB4_MS_CM` 工作。Win10 必须装
   **Intel Thunderbolt Controller (TBB15 / 1.41.1423.0)**。
3. **didriver64 被内核代码完整性拒绝（0x577）**：该驱动由摩尔线程（GlobalSign）签名，
   非 WHQL。已 `bcdedit /set testsigning on`，**重启后**即可加载。
4. **新增用户态通道 pnp.py**：纯 SetupAPI，本机实测枚举 29 个 PCI 功能正常，
   内核驱动不可用时 `probe` 命令会自动回退到它。

### 目录中新增的驱动准备物

| 路径 | 内容 |
|---|---|
| drivers/signed/didriver64.sys | 厂商原版副本（未改动，SHA-256 fe5330ac...f65d25）。曾用 PowerShell Set-AuthenticodeSignature 重签，文件被截断成 6544 字节，已回退；加载靠测试签名模式 |
| drivers/testcert/MTTTestCert2.cer | 测试证书（代码签名 + 内核模式 EKU），已导入 Root/TrustedPublisher |
| drivers/usb4/ | 从另一套 Windows(Win11) 提取的微软 USB4 HostRouter/DeviceRouter/P2PNetAdapter（备用） |
| scripts/after_reboot_test.ps1 | 重启后的一键验证脚本 |
| docs/USB4_eGPU_实机联调记录.md | 完整实测记录 |

### 重启后的验证顺序

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\after_reboot_test.ps1
# 或逐步执行：
python -m mtt_egpu.driver init --sys .\drivers\signed\didriver64.sys
python -m mtt_egpu.driver probe      # 先看内核通道是否活了
python -m mtt_egpu.driver scan       # 配置空间全树
python -m mtt_egpu.driver gpu        # 找 VEN_1ED5 -> 期望 S80
python -m mtt_egpu.driver bringup    # 使能 MEM|BUS MASTER 并回读 BAR
```
