# DeskDive：10 MB 级 Rust 开源 AI 桌面接管工具

DeskDive 是跨 Linux、macOS、Windows 的开源 OpenAI Skydive 替代方案。它不使用 Electron、不依赖 CUDA，可接入本地 Ollama、DeepSeek、Gemini Live，也可通过原生 MCP 接入 Claude Code、Cursor 等 Coding Agent。

图中版本为 v0.4.2，采用 MIT / Apache-2.0 双许可证，代码约 90.6% 为 Rust。

## 关键指标

- **单文件体积**：10～14 MiB；macOS 10.2 MiB、Windows 11.4 MiB、Linux 13.8 MiB。
- **1080p 截屏延迟**：5.74 ms（Linux X11）；悬浮 HUD 自动从截屏画面中剔除。
- **急停响应**：10.74 ms；双击 Esc 或点击 HUD Stop 立即停止。
- **原生 MCP 工具**：6 个，通过 stdio 直连 Claude Code、Codex、Cursor 等。

## 1. 四层 Rust 架构与本地安全刹车

### Layer 01：入口

- 终端 TUI，支持 8 种语言。
- Coding Agent MCP，支持 Claude Code、Codex、Cursor、Antigravity。
- 19 条 CLI 和本地 ACP，支持 `--json` 输出及 qwen、gemini 等。
- 自带 `skills/deskdive/SKILL.md`。

### Layer 02：安全闸门

单写常驻 Daemon，提供 4 道本地物理安全刹车：

- 动鼠标或敲键盘即可秒接管，立刻暂停 AI 并释放按键。
- 双击 Esc 可在约 10.74 ms 内急停。
- 高危 Confirm 弹窗仅认可本机物理点击，MCP 无法绕过。
- HUD 截屏自动隐身，避免模型被自己的遮罩干扰。
- Fail-Closed 机制在 Wayland 严格校验；无法验证物理点击来源时，确认弹窗直接拒绝放行。

### Layer 03：模型路由

5 个角色可插拔：Speech、Brain、Decide、Motor、Verify，只有 Brain 必须配置。

- 全本地零费用：Ollama + Whisper，数据不离开本机或局域网，默认免 CUDA。
- 按轮 API：DeepSeek、Claude、OpenAI，仅发送去除 HUD 的截屏与提示词。
- 实时语音屏幕：Gemini 4 Live / Qwen，直接开口语音指挥电脑操作。

### Layer 04：系统后端

- Linux X11：13.8 MiB，5.74 ms 截屏，完整 HUD 确认。
- Linux Wayland：内置 KWin 21.24 ms，Sway 动态缩放。
- macOS：10.2 MiB，M4 实测接管释放 5.57～10.63 ms。
- Windows 10/11：11.4 MiB，分层 HUD，支持 100%/150% DPI。

## 2. 与 OpenAI Skydive 的核心差异

| 对比维度 | DeskDive v0.4.2 | OpenAI Skydive |
| --- | --- | --- |
| 开源协议 | MIT / Apache-2.0 双许可 | 闭源商业软件 |
| 支持模型 | 5 个角色任换，支持 Ollama、DeepSeek、Gemini 等 | 仅限 OpenAI 自家模型 |
| 系统平台 | Linux（X11/Wayland）、macOS、Windows | macOS、Windows ChatGPT 应用，无 Linux |
| 体积与费用 | 10～14 MB 单文件；本地零费用或自带 Key | ChatGPT Pro（100～500 美元/月）或企业高阶版 |
| 开发者接口 | 8 语种 TUI、19 条 CLI、MCP、本地 ACP | 消费级桌面图形界面 |

## 3. 安装与接入 Coding Agent

macOS / Linux 一键安装：

```bash
curl -fsSL https://raw.githubusercontent.com/lymvista/DeskDive/main/scripts/install.sh | sh
```

Windows 使用 `install.ps1`。

无需 API Key 即可检查本机截屏与权限：

```bash
deskdive doctor --json
```

注册到 AI 编程工具：

```bash
deskdive connect claude-code
```

同样支持 Codex、OpenCode、Cursor、Antigravity。也可让 Agent 执行 `npx skills add lymvista/DeskDive` 安装官方 Skill，自动完成环境检测与 MCP 注册。

## 4. 上手前的三点边界

- **二进制暂未代码签名**：macOS 与 Windows 首次运行需要放行。只从 GitHub Releases 下载并核对 SHA256SUMS；macOS 需执行 `xattr -d com.apple.quarantine` 并授予录屏和辅助功能权限；Windows SmartScreen 弹窗需选择“仍要运行”。
- **速度瓶颈**：DeskDive 将截屏、点按和急停压到约 6～15 ms，但完整任务快慢仍主要取决于接入的云端或本地推理模型。
- **数据边界**：纯本地模式可做到零外发；接入云端 API 时只发送去除 HUD 的截屏与提示词。Windows 多屏混 DPI 支持仍在完善。

> 图中信息来源：GitHub `lymvista/DeskDive` v0.4.2，2026-12-22 实测；延迟与体积均为项目官方多平台实测。
