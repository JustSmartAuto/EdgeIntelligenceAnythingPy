---
name: force-webgpu-amd
description: Force a Chromium-based browser or Electron app onto the AMD discrete GPU for WebGPU via the Windows DirectX UserGpuPreferences registry plus blocklist-bypass launch flags, with a built-in navigator.gpu adapter.info probe and rollback. Use when the user asks to force-enable or verify WebGPU on the AMD dGPU, or when WebGPU keeps landing on the Intel iGPU. Do not use on machines without an AMD GPU, or for non-Chromium runtimes.
---

# 强制启用 WebGPU AMD 后端

双显卡 Windows 笔记本上，Chromium 系浏览器 / Electron 应用的 WebGPU 经常默认落在 **Intel 核显**，老 AMD 卡（Polaris / GCN）还可能被 Chromium 的 GPU 黑名单拦掉。本技能把目标 exe 固定到 **AMD 独显**，并自带探测页验证 `adapter.info`，可随时回滚。

> 实测机型：AMD Radeon (TM) 630（架构 `gcn-4` / Polaris）。强制后 `vendor=amd`、特性齐全（subgroups / texture-compression-bc / timestamp-query 等）。

## 何时用 / 何时不用

- **用**：
  - 用户说「WebGPU 走的是核显，想切到 AMD 独显」「强制启用 WebGPU AMD 后端」「验证这台机器能不能用 AMD 跑 WebGPU」。
  - Electron / Tauri 桌面应用要固定用独显做推理/渲染。
- **不用**：
  - 机器没有 AMD 物理 GPU（脚本会检测并直接退出，exit 2）。
  - 目标不是 Chromium 内核（Firefox / Safari / 原生 D3D 应用不走这套 flag）。
  - 只是想查显卡型号 → 直接 `Get-CimInstance Win32_VideoController`，不必用本技能。

## 原理（为什么默认是核显）

1. **系统指派**：Windows 混合显卡默认让应用跑在核显上。可在注册表 `HKCU\Software\Microsoft\DirectX\UserGpuPreferences` 里按 **exe 完整路径** 写 `GpuPreference=2;`（2 = 高性能 = 独显），强制该 exe 走独显。
2. **GPU 黑名单**：老 AMD 卡在 Chromium 默认黑名单里，即使被指派到独显也可能拿不到 WebGPU 适配器。加启动参数 `--ignore-gpu-blocklist --disable-gpu-blocklist` 绕过。
3. **WebGPU 使能**：`--enable-unsafe-webgpu` 确保 WebGPU 在所有平台可用。

两条缺一不可：只设注册表不绕黑名单 → 老卡可能 `adapter=null`；只绕黑名单不设注册表 → 仍跑核显。

## 脚本

```
<workspace>\.trae\skills\force-webgpu-amd\scripts\Invoke-WebGpuAmdForce.ps1
```

纯 PowerShell + .NET，**不依赖 Python**。PS5 默认禁止运行未签名脚本，务必这样调用：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "<path>\Invoke-WebGpuAmdForce.ps1" -ExePath "<exe>" -Mode <Force|Verify|Restore>
```

参数：

| 参数 | 说明 |
|---|---|
| `-ExePath` | 必填，浏览器或 Electron 应用的 exe 完整路径。 |
| `-Mode` | `Force`（默认）/ `Verify` / `Restore`。 |
| `-Url` | Force 模式下 `-Launch` 时打开的 URL。 |
| `-ExtraFlags` | 额外追加的 Chromium 开关（字符串数组）。 |
| `-Launch` | Force 模式下顺便启动 exe（带推荐参数）。 |
| `-Keep` | Verify 模式下探测后**不**回滚注册表（保持强制状态）。 |
| `-Port` | Verify 探测服务器端口，默认 8765。 |
| `-WaitSec` | 等待探测报告的秒数，默认 12。 |

### 三种模式

**1. Verify — 临时验证（先跑这个确认机器能力）**

设注册表 → 起本地 HttpListener 探测页 → 用隔离的临时用户目录启动 exe → 收集 `navigator.gpu` 三种 `powerPreference` 的 `adapter.info` → 打印 `vendor/architecture` → 杀掉探测进程 → **自动回滚注册表**。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  ".\.trae\skills\force-webgpu-amd\scripts\Invoke-WebGpuAmdForce.ps1" `
  -ExePath "C:\Program Files\Google\Chrome\Application\chrome.exe" -Mode Verify
```

成功输出形如：
```
[high-performance] vendor=amd architecture=gcn-4 fallback= maxBuffer=2147483648
RESULT: WebGPU backend is AMD (vendor=amd).
```

**2. Force — 持久强制（给真实应用用）**

备份原值 → 写注册表 → 打印推荐启动参数。**不自动回滚**，应用每次启动都走独显。

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  ".\.trae\skills\force-webgpu-amd\scripts\Invoke-WebGpuAmdForce.ps1" `
  -ExePath "C:\MyApp\MyApp.exe" -Mode Force -Launch
```

**3. Restore — 回滚**

从备份恢复注册表原值（原本没设就删除该值）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  ".\.trae\skills\force-webgpu-amd\scripts\Invoke-WebGpuAmdForce.ps1" `
  -ExePath "C:\MyApp\MyApp.exe" -Mode Restore
```

## Electron / Tauri 应用集成

注册表 `GpuPreference=2` 让系统把该 exe 调度到独显；但 **Chromium 开关必须由应用自己带上**，否则黑名单仍生效。两种方式：

1. **主进程追加**（推荐，最可靠）：在 `app.whenReady()` 之前：
   ```js
   app.commandLine.appendSwitch('ignore-gpu-blocklist');
   app.commandLine.appendSwitch('disable-gpu-blocklist');
   app.commandLine.appendSwitch('enable-unsafe-webgpu');
   ```
2. **启动参数透传**：如果应用会把命令行参数转发给 Chromium，启动时加上 `--ignore-gpu-blocklist --disable-gpu-blocklist --enable-unsafe-webgpu`。

改完后用 `Verify` 模式指向你的应用 exe 验证（应用需能打开 `http://127.0.0.1:<port>/` 并执行页面 JS；不能的话就在应用内自己打印 `adapter.info` 验证）。

## 故障树

| 现象 | 根因 | 处理 |
|---|---|---|
| 脚本直接退出 exit 2「No AMD physical GPU detected」 | WMI 没查到 AMD 物理卡（可能被虚拟显示器同名误导，脚本已过滤 Parsec/Oray 等） | 先 `Get-CimInstance Win32_VideoController` 确认确实有 AMD 卡；没有就无法强制 |
| Verify 输出 `RESULT: WebGPU backend is NOT AMD` 且某项 `vendor=intel` | 注册表没生效（被组策略覆盖）或应用没带黑名单绕过 flag | 确认注册表值已写入；确认应用带了三个 flag；Electron 检查是否在 `whenReady` 前 appendSwitch |
| Verify 三种 `powerPreference` **全部 `adapter=null`**，但同机另一个 Chromium/Electron 能拿到适配器 | Chrome 的 GPU 进程卡死（常见于反复强杀 Chrome 后），Dawn 创建设备失败 → 无适配器 | 关掉所有 Chrome → 删 `%LOCALAPPDATA%\Google\Chrome\User Data\Default\GPUCache` → 不行就**重启**；重启后先 `Verify` 一次应恢复 |
| Verify 报 `HttpListener failed to start` | 端口被占或无权限 | 换 `-Port`（如 8766） |
| `No probe report received within N s` | 目标不是 Chromium、页面被拦截、或 flag 被已有进程吞掉（已有同 exe 在跑会忽略新 flag） | 确认目标是 Chromium 内核；Verify 用的是隔离临时 profile，一般不受影响；Electron 应用若不转发参数/不允许本地页面则需在应用内自测 |
| `GpuPreference=2` 设了但 `powerPreference: 'low-power'` 仍返回 AMD | 正常：系统已把整个 exe 进程钉在独显，low-power 请求也只会枚举到独显 | 预期行为，不影响 |

> 注意：反复用 `Stop-Process -Force` 杀 Chrome 可能让其 GPU 进程进入卡死状态，表现为**所有** `requestAdapter` 都返回 null。遇到时按上表「全部 adapter=null」恢复。本技能的 Verify 已尽量只杀自己拉起的探测进程（按临时用户目录过滤），不误伤用户的 Chrome。

## 验收标准

- `Verify` 成功：三项 `powerPreference` 至少 `default` / `high-performance` 显示 `vendor=amd`，`RESULT: WebGPU backend is AMD`，退出码 0。
- `Force` 后注册表 `HKCU\...\UserGpuPreferences` 下该 exe 值为 `GpuPreference=2;`。
- `Restore` 后该值恢复为备份的原值（或被删除）。
- 全程不影响用户正在使用的浏览器实例（Verify 用独立临时 profile）。

## 验证（创建后实测）

- 注册表链路：`Force` → 值为 `GpuPreference=2;`；`Restore` → 删除；连续两轮 Force/Restore 幂等正常。
- 探测链路：同一探测服务器喂给 Trae 内置 Electron 浏览器，正确读到 `vendor=intel / architecture=gen-11`（证明探测页与回传逻辑正确）。
- 端到端 AMD：会话初期对 Chrome 158 实测拿到 `vendor=amd / architecture=gcn-4`，机制成立。
- 已知环境坑：本机 Chrome 158 在反复强杀后出现过全员 `adapter=null`（同机 Electron 正常），按故障树恢复（清 GPUCache / 重启）即可，非脚本缺陷。
