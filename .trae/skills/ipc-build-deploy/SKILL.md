---
name: ipc-build-deploy
description: Sync changed files to the 192.168.1.99 IPC and compile with build.py (optionally --kill). Use when asked to compile on the IPC, deploy or sync code to the IPC, or run build.py --kill. Not for local builds, SSH, or whole-repo sync.
---

# IPC Build & Deploy

把本地改动的源文件增量同步到 192.168.1.99 工控机，在工控机上执行 `build.py`（可选 `--kill`）编译，确认成功后由**用户自行验证软件可用性**。本技能只覆盖「单文件/少量文件改动后的增量部署 + 快速编译」，不做全仓同步、不做运行时功能验证。

脚本全部用 **Python 3** 编写（本地已装 3.13），不再有 PowerShell 5.1 的 GBK/无 BOM 编码坑；中文路径与中文日志天然正确。

## 何时用 / 何时不用

- **用**：用户改了少量源码（几个 `.cs`/`.xaml`/配置），要求「在工控机编译」「同步到工控机」「部署」「跑 build.py --kill」。
- **不用**：
  - 全仓同步（几十上百个文件）→ 用 `http-shell-ipc-powershell` 技能的 `Sync-CodeToIpc.ps1 -Build`。
  - 本机编译 → 直接本地 `build.py`，不要走工控机。
  - SSH 目标 → 本技能走 HTTP Shell（端口 10022），不支持 SSH。
  - 需要运行时验证软件行为 → 编译成功后交给用户验证，不要替用户点界面。

## 前置约定（本项目硬约束）

- 工控机地址 `http://192.168.1.99:10022`，HTTP Shell，先 `/health` 确认 `status=running`。
- 本地源码仓库：`<workspace>\CodeBase\SeatBeltInspection_2611161017`；工控机仓库：`D:\JustSmartAuto\SeatBeltInspection_2611161012`。
- **工控机 git 工作区已与本地分叉**，部署一律用「文件覆盖」，**绝不 `git pull`**。本地工作区是唯一事实源。
- 主程序严禁在本机编译（库版本不一致），必须在工控机编译。
- 编译很快：`build.py --kill` 约 **4–20 秒**，一次阻塞调用即可拿到结果，不要长时间等待。

## 标准流程

1. **确定改动文件**：`git status --short` 或 `git diff --name-only` 列出本次改动的仓库相对路径（正斜杠）。
2. **健康检查**：`python scripts/sync_changed_files.py ...` 与 `build_ipc.py` 内部都会先 `/health`，失败会直接报错。
3. **同步文件**（`scripts/sync_changed_files.py`）：
   - 对比本地与工控机每个文件的 SHA256，只上传有差异或远端缺失的；上传后回读哈希校验一致。
   - 自动在远端创建缺失的父目录（上传接口本身不建目录，缺目录会 500）。
   - 中文路径直接传，无需再拷到 ASCII 临时路径。
4. **编译**（`scripts/build_ipc.py`）：
   - 默认 `--kill`（终止运行中的 App/PanoramaWorker/VoiceWorker/UvcWorker 后编译，build.py 会自动拉起）；用户明确说不杀进程时加 `--no-kill`。
   - 远端生成 `D:\JustSmartAuto\_sync\run_build.bat` → 同步执行 → 用 `$LASTEXITCODE` 拿真实退出码；日志重定向到 `build_out.txt`。
5. **判定成功**：退出码 0 且 `error CS` / `Build FAILED` 计数为 0。失败会自动打印日志尾部（中文正常显示）。
6. **报告**：告诉用户编译已成功、exe 已刷新，**软件可用性由用户验证**。不要自作主张启动/操作界面。
7. **（可选）提交**：用户要求时再 `git commit`。

## 脚本

三个文件都在 `scripts/` 下，`ipc_client.py` 是公共客户端（被另两个 import，需同目录运行）。

- `scripts/sync_changed_files.py` — 增量同步 + SHA256 校验。
  - 参数：`--files`（仓库相对路径，可多个）、`--files-file`（每行一个路径的清单文件）、`--url`、`--local-repo`、`--remote-repo`、`--what-if`、`--force`。
  - 示例：
    ```powershell
    python ".\.trae\skills\ipc-build-deploy\scripts\sync_changed_files.py" --files "JustSmart.App/MainWindow.xaml" "JustSmart.App/Resources/Language_zh-Hans.xaml"
    python ".\.trae\skills\ipc-build-deploy\scripts\sync_changed_files.py" --files-file changed.txt --what-if
    ```
- `scripts/build_ipc.py` — 工控机编译 + 结果报告。
  - 参数：`--url`、`--remote-repo`、`--no-kill`、`--timeout-sec`（默认 240）、`--tail-lines`（默认 30）、`--what-if`。
  - 示例：
    ```powershell
    python ".\.trae\skills\ipc-build-deploy\scripts\build_ipc.py"
    python ".\.trae\skills\ipc-build-deploy\scripts\build_ipc.py" --no-kill --tail-lines 50
    ```
  - 退出码：0 成功，1 失败（BUILD_FAILED）。

## 关键避坑（实测教训）

1. **上传接口契约**：`POST /rfb/file/upload` 用 multipart 两个字段 `file`（文件内容）+ `path`（远端完整路径）；**不是** query 参数 `?dest=`，也**不会自动建父目录**（缺目录返回 HTTP 500，落点会退化成服务端工作目录）。`ipc_client.upload()` 已封装并会校验返回的 `saved_as`。
2. **`/exec` 的 `exit_code` 字段不可信**：命令无 stdout 时它恒返回 1。判编译结果要用远端打印的 `BUILD_EXIT=<code>`（源自 `$LASTEXITCODE`），不要依赖响应里的 `exit_code`。
3. **`Start-Process -PassThru` 的 `.ExitCode` 不可靠**：本机实测带 `-RedirectStandardOutput` 时取到空值、参数含空格时还会错位。改用 `.bat + $LASTEXITCODE` 同步执行。
4. **远端日志编码是本地代码页（GBK）**：不要用 `Get-Content -Encoding UTF8` 读，会乱码。正确做法是把日志尾部按**原始字节** base64 传回，本地按 UTF-8 → GBK 依次尝试解码（`ipc_client.decode_bytes`）。
5. **远端命令里的中文**：`/exec` 的 JSON 全程 UTF-8，实测中文命令与中文输出都不失真；但路径字面量仍统一用 base64(UTF-8) 传给 PowerShell（`ipc_client.b64`），彻底避免引号/转义问题。
6. **全仓同步不要用本技能**：文件多、有工控机侧分叉时，用 `Sync-CodeToIpc.ps1`（带哈希全量校验 + `-Build`）。
7. **helper 的 stdout 无法被捕获**：`Invoke-RemotePowerShell.ps1` 用 `[Console]::Out.Write` 输出，本环境既不能被变量赋值捕获、也不能被 `>` 重定向捕获。需要解析远端结果的场景一律直接 POST `/exec` 读 JSON（Python 脚本已这样做）。

## 验证（创建/更新后）

- `python scripts/sync_changed_files.py --files <已同步文件> --what-if` 应全部 `[OK]`（无差异），证明哈希链路通。
- `python scripts/build_ipc.py --what-if` 应打印 WhatIf 行并退出 0。
- 真实链路已实测：中文文件名（`docs/结果汇总逻辑脚本化实施方案.md`）上传 + 校验通过；`build_ipc.py` 真实编译退出码 0 / `BUILD_SUCCESS`，失败路径（错误仓库路径）正确报 `BUILD_FAILED (exit=2)`。
