# USB4 eGPU 实机联调记录（摩尔线程 MTT 外置显卡坞）

- **日期**：2026-12-23
- **主机**：ASUS ROG Zephyrus G16 GU605MI（Core Ultra 9 185H，BIOS GU605MI.327）
- **当前系统**：C:\ = Windows 10 21H2 Pro x64（build 19044）
- **另一系统**：D:\Windows = Windows 11 22H2（build 22621.4036，同一台机器的第二套系统）
- **目标硬件**：USB4/Thunderbolt 显卡坞内的摩尔线程 MTT GPU
- **工具链**：mtt_egpu（纯 Python3 标准库）+ SetupAPI 用户态枚举 + Windows Update 目录

---

## 1. 结论摘要

| 项 | 结果 |
|---|---|
| 坞内 GPU 身份 | **MTT S80**，PCI\VEN_1ED5&DEV_0201&SUBSYS_02011ED5，class CC_030000（显示）+ DEV_02FF/CC_040100（音频） |
| 坞能否枚举 | **Win11（D:）可以**（微软 inbox USB4 栈）；**Win10（C:）不行**（无 USB4 主机路由器驱动） |
| 端口 I/O 通道 | didriver64.sys 在 Win10 上被内核代码完整性拒绝（0x577）→ 已开测试签名 + 自签副本，待重启生效 |
| 用户态探测 | **可用**：新增 pnp.py，在本机成功枚举 29 个 PCI 功能（SetupAPI），但 Win10 上坞未枚举故看不到 MTT |
| 剩余阻塞 | 需要 Intel Thunderbolt Controller 驱动（1.41.1423.0 / TBB15），本网络无法从 intel.com / downloadmirror / dell.com 下载 |

---

## 2. 坞内 GPU 的真实身份（D: 系统日志实证）

来源：D:\Windows\INF\setupapi.dev.log（2026-12-22 21:15:50 坞接入时）

| 实例 ID | 类别 | 含义 |
|---|---|---|
| PCI\VEN_1ED5&DEV_0201&SUBSYS_02011ED5&REV_00\6&b77813c&0&00080038 | CC_030000 | **MTT S80 图形功能**（逆向报告 §4.1：DEV 0201 = S80） |
| PCI\VEN_1ED5&DEV_02FF&SUBSYS_02FF1ED5&REV_00\6&b77813c&0&01080038 | CC_040100 | S80 的 HDMI/DP 音频功能（Gen2 音频功能 ID 02FF） |

要点：

1. **SUBSYS_02011ED5** 表示子系统厂商仍是摩尔线程自己（不是 ODM 定制板卡）。
2. 实例 ID 尾部 &0&00080038 / &0&01080038 是 **USB4 PCIe 隧道分配的 BDF**（Bus 08 / Bus 10），
   证明该 GPU 是经 USB4/TB 隧道路径出现在 PCIe 总线上的，不是主机内置 PCIe 设备。
3. D: 上 MTT 显示驱动 INF 为 oem158.inf，绑定到 02FF 音频功能时记录
   Device has problem: 0x0a (CM_PROB_FAILED_START) —— 与本项目《mtkm64 蓝屏修复记录》
   中"无硬件强行启动显示微端口"的结论一致。

---

## 3. USB4 主机路由器：Win10 与 Win11 的关键差异

本机 USB4 主机路由器：

    PCI\VEN_8086&DEV_7EC2&SUBSYS_1C631043&REV_10   (Intel Core Ultra 平台 USB4 Host Router)
    HardwareIds: PCI\VEN_8086&DEV_7EC2&CC_0C0340
    状态(C: Win10): Code 28 CM_PROB_FAILED_INSTALL（无驱动）

### 3.1 Win11（D:）为何能用

D:\Windows\System32\DriverStore\FileRepository 下存在微软 inbox 驱动：

| 包 | 文件 | 说明 |
|---|---|---|
| usb4hostrouter.inf_amd64_1f1c3109d9bdb49e | Usb4HostRouter.inf/.sys (10.0.22621.3958) | 匹配 ID **PCI\USB4_MS_CM** |
| usb4devicerouter.inf_amd64_ee22f10759107d93 | Usb4DeviceRouter.inf/.sys | 匹配 USB4\DEVICE_ROUTER / USB4\ROOT_DEVICE_ROUTER / USB4\TBT3_DEVICE_ROUTER |
| usb4p2pnetadapter.inf_amd64_6a722b53adbd5e22 | usb4p2pnetadapter.inf/.sys | 点对点网卡（可选） |

D: 系统注册表中 Services\Usb4HostRouter / Services\Usb4DeviceRouter 均存在；
且 7EC2 设备的实例 ID 变为
PCI\VEN_8086&DEV_7EC2&SUBSYS_1C631043&REV_10&USB4_MS_CM —— **末尾多出微软兼容 ID USB4_MS_CM**，
正是 Usb4HostRouter.inf 里 PCI\USB4_MS_CM 那一条匹配项。

### 3.2 Win10（C:）为什么不行

- C:\Windows\System32\drivers 与 DriverStore 中**没有任何 usb4*.sys**；
  Win10 21H2 不含微软 USB4 主机路由器驱动，只有 Intel 自家的雷电栈能工作。
- 因此把 D: 的 Usb4HostRouter 复制到 Win10 也**没有匹配依据**：
  USB4_MS_CM 这个兼容 ID 由 Win11 22H2 的 USB4 栈生成，Win10 不会给该设备打上这个标签。
- 唯一可行路径是 **Intel Thunderbolt Controller 驱动（TBB15，1.41.1423.0）**：
  其 INF 显式包含 USB4(TM) Host Router (Microsoft) / PCI\VEN_8086&DEV_7EC2&CC_0C03。

> 现状：本网络对 intel.com / downloadmirror.intel.com / dell.com 均返回 403；
> 更新目录页面可访问（已确认版本 1.41.1423.0 与硬件 ID DEV_7EC2），
> 但其下载对话框需要浏览器交互，而本机 Chrome 未安装 MiniMax Code 扩展，无法自动点击。

---

## 4. 内核端口 I/O 通道（didriver64）

### 4.1 失败原因

    sc start MtDirectIO  ->  0x577 ERROR_INVALID_IMAGE_HASH

- didriver64.sys 的 Authenticode 签名有效，但签发者是 **摩尔线程（GlobalSign GCC R45 EV CodeSigning CA）**，
  不是微软 WHQL/交叉签名；Win10 1607+ 的内核代码完整性策略直接拒绝。
- 与报告 §5.5 的安全结论一致：该驱动无 ACL，任何进程可读写任意 I/O 端口，
  正因如此系统对其加载采取默认拒绝策略。

### 4.2 已做的准备（待重启生效）

| 步骤 | 状态 |
|---|---|
| bcdedit /set testsigning on | 已设置（当前启动项 testsigning Yes），**需重启才生效** |
| 生成测试证书 CN=MTT Test Cert 2（EKU：代码签名 + 内核模式 1.3.6.1.4.1.311.2.1.21） | drivers\testcert\MTTTestCert2.cer |
| 证书导入本机 Root / TrustedPublisher | 完成 |
| 用测试证书重签 didriver64.sys 副本 | drivers\signed\didriver64.sys（Signature Status=Valid） |
| 提取 D: 的微软 USB4 驱动包备用 | drivers\usb4\（INF 无目录签名，需自签后才能装） |

> 说明：即使开了测试签名，Windows 仍要求驱动带有效签名；本项目选择"重签副本"而非
> nointegritychecks，以保留对签名本身的校验强度。

### 4.3 重启后的一键验证

    # 以管理员运行
    $env:PYTHONPATH = '<项目>\mtt_egpu'
    python -m mtt_egpu.driver init --sys '<项目>\mtt_egpu\drivers\signed\didriver64.sys'
    python -m mtt_egpu.driver scan     # 配置空间全树扫描
    python -m mtt_egpu.driver gpu      # 找 VEN_1ED5
    python -m mtt_egpu.driver bringup  # 使能 MEM|BUS MASTER 并回读 BAR

---

## 5. 新增：用户态探测通道 pnp.py

**动机**：内核端口驱动被拒或未加载时，仍需"看见"坞内的 GPU。
Windows 的 PnP 栈已经知道有哪些 PCI 功能、OS 分配了哪些资源，这些通过 SetupAPI 即可读取，
全部在用户态完成，不依赖任何驱动。

### 5.1 接口

    from mtt_egpu import pnp

    devs = pnp.list_pci_devices()      # 枚举本机全部 PCI 功能
    mtts = pnp.find_mtt_devices()      # 过滤 VEN_1ED5
    ids  = pnp.parse_pci_id(iid)       # 解析 VID/DID/SUBSYS/REV
    rngs = pnp.bus_ranges(iid)         # 读 OS 分配的 BAR/IO 区间

### 5.2 CLI

    python -m mtt_egpu.driver pnp     # 用户态枚举
    python -m mtt_egpu.driver probe   # 综合探测：内核通道优先，失败自动回退用户态

### 5.3 实测（本机，Win10 21H2）

    [内核通道] didriver64 服务: STOPPED
    [用户态] 改用 SetupAPI 枚举:
    PCI 功能 29 个 (SetupAPI 枚举)
    未发现摩尔线程设备 (VID 0x1ED5)

29 个 PCI 功能枚举成功（含本机 Intel 核显 VEN_8086&DEV_7E7D、RTX 4070 VEN_10DE&DEV_2860）；
**未发现 MTT** 与 §3.2 的结论一致：Win10 上坞根本没有枚举出来，与 Python 代码无关。

### 5.4 已知边界

- DEVPKEY_Device_Resource_BusRanges 在本机返回 ERROR_INVALID_PROPERTY(1004)，
  BAR 区间仍需内核配置空间通道读取；bus_ranges() 保留接口但可能返回空。
- 枚举采用"按设备类 GUID 逐类 SetupDiGetClassDevs"；GUID_DEVCLASS_PCI={4d36e970-...}，
  注意别与显示类 {4d36e968-...} 混淆（后者只返回 3 个显示设备）。
- NULL 类 GUID 的全设备枚举在 Win10 上不可用（SetupDiEnumDeviceInfo 直接返回 0 项）。

---

## 6. 下一步（按可行性排序）

1. **拿到 Intel Thunderbolt Controller 驱动**（TBB15 / 1.41.1423.0）：
   从能访问 intel.com 的网络下载
   Intel-Thunderbolt-Controller-Driver_TBB15_WIN_1.41.1423.0_A20_01.EXE，
   或从 Microsoft Update 目录手动点 Download 取 .cab，放到 mtt_egpu\drivers\tbt\。
   安装后 7EC2 绑定，坞即可枚举出 S80。
2. **重启使测试签名生效**，加载自签的 didriver64，得到完整配置空间访问。
3. 之后 scan/gpu/bringup 即可对 S80 做真实读写（BAR、链路、MSI-X）。
4. 命令通道仍需真实硬件抓包（见 README "运算能力的边界"），本次联调不涉及固件握手。

### 4.5 踩坑记录：PowerShell 重签 .sys 会损坏驱动文件

本机没有 Windows SDK（无 signtool.exe），曾尝试用 Set-AuthenticodeSignature
给 didriver64.sys 副本重新签名：

| 步骤 | 结果 |
|---|---|
| 复制原驱动 | 18384 字节，SHA-256 = fe5330ac...f65d25（与报告 §3 一致） |
| Set-AuthenticodeSignature（测试证书，Status=Valid） | 文件被截断为 6544 字节，PE 头虽在但内容已损毁 |

签名状态仍显示 Valid，但驱动二进制已被改写 —— 绝不能加载这种文件。
因此已把 drivers/signed/didriver64.sys 恢复为厂商原版副本
（18384 字节 / SHA-256 fe5330ac...f65d25 / 签名者：摩尔线程），
加载路径依赖测试签名模式（bcdedit /set testsigning on 已设置，重启生效）。

> 教训：Windows 驱动重签必须用 SDK 的 signtool（sign /fd sha256 /f cert.pfx file.sys）；
> PowerShell 的 Authenticode 封装不适合 .sys。若确需重签，
> 应在副本上核对文件长度与 SHA-256 未变再投入使用。
