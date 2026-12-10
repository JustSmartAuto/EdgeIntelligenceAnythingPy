---
name: "connect-server"
description: "Connect to a server/IPC via HTTP Shell (:10022) for remote PowerShell, file transfer and noVNC. Invoke when asked to connect to a server, run remote commands or check status. Not for SSH."
---

# 连接服务器（HTTP Shell）

用项目自带的 HTTP Shell 客户端连接远程工控机/服务器，**不走 SSH**。用于：建立连接并验证、远程执行 PowerShell、传文件、打开远程桌面。

更完整的排错手册见 `.trae/skills/http-shell-ipc-powershell/SKILL.md`；本技能是「连接 + 日常使用」的快查版。

## 0. 先确认（不要猜）

- 目标地址和端口。**默认目标 `192.168.0.155:10022`**（实测主机 `WIT-26A02KQ3` / `WIT_User` / Windows 10 专业版 / PS 5.1；本机 `192.168.0.207/24` 与之同网段）。
- 用户没给地址 → 先问，不要猜 IP、不要扫端口。
- 端口默认 `10022`；被占用时服务端可能自动递推到 `10023`（见 §5）。

### 关键路径

| 用途 | 路径 |
|---|---|
| 客户端 exe（取时间戳最新的一个） | `d:\JustStupid\httpshell远程操作工控机_2605201359\InternetProxyPy\assets\http_shell_cli_vnc_*.exe` |
| 辅助脚本（推荐，UTF-8 JSON 传输） | `.trae/skills/http-shell-ipc-powershell/scripts/Invoke-RemotePowerShell.ps1` |
| noVNC 桌面 | `http://<ip>:10022/vnc/vnc.html` |

每次 PowerShell 调用都是新会话，变量不跨命令保留；需要时在同一段命令里重新解析 `$exe`。

## 1. 健康检查（每次会话先做一次）

`curl.exe` 输出比 `Invoke-RestMethod` 更可靠，优先用它：

```powershell
$ip = "192.168.0.155"; $port = 10022
$base = "http://{0}:{1}" -f $ip, $port
$out = & curl.exe -sS -m 6 --connect-timeout 3 "$base/health" 2>&1
Write-Output ("CURL_EXIT=" + $LASTEXITCODE + " BODY=" + ($out -join ' '))
```

返回 `{"status":"running","shell":"C:\\Windows\\...\\powershell.exe",...}` 才能继续；`shell` 字段是服务端实际 Shell。

## 2. 连不通时的诊断（按顺序做一次，不要反复重试）

```powershell
# 1) 本机是否在目标网段
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -like "192.168.0.*" } | Select-Object InterfaceAlias, IPAddress
# 2) 主机是否在线
Test-Connection -ComputerName $ip -Count 2
# 3) 端口是否监听
(Test-NetConnection -ComputerName $ip -Port $port -WarningAction SilentlyContinue).TcpTestSucceeded
```

- **ping 通、端口不通**：服务端未启动或防火墙拦截。首次连接失败常见原因是服务端当时未就绪，**直接重试一次 §1** 往往就通了（本技能实测如此）；仍不通再让用户现场确认服务端 `& $exe -role server -host 0.0.0.0 -port 10022`。
- **ping 不通**：网段/网线/防火墙问题，停止，上报用户。
- 可顺带测 `10023`（文档明确的递推端口），但不要扫端口段。

## 3. 执行远程命令（推荐：辅助脚本模式）

直接用 exe 的 `-c` 传含嵌套引号的命令会报 `ParserError: MissingEndParenthesisInExpression`（技能 §2 的已知坑）。**统一走 `Invoke-RemotePowerShell.ps1`**，它用 UTF-8 JSON POST `/exec`，避开所有引号/编码问题：

```powershell
$ps1 = ".trae/skills/http-shell-ipc-powershell/scripts/Invoke-RemotePowerShell.ps1"
& $ps1 -Url $base -Command '[Console]::OutputEncoding = [Text.Encoding]::UTF8; "HOST=" + $env:COMPUTERNAME; "OS=" + (Get-CimInstance Win32_OperatingSystem).Caption; "USER=" + $env:USERNAME; "TIME=" + (Get-Date -Format "yyyy-MM-dd HH:mm:ss")' -Timeout 30
Write-Output ("REMOTE_EXIT=" + $LASTEXITCODE)
```

- 外层用**单引号**，防止本地 PowerShell 先展开 `$env:` / `$true`。
- 中文结果在远端命令最前面加 `[Console]::OutputEncoding = [Text.Encoding]::UTF8;`。
- 多行/长脚本：写成 UTF-8 的 `.ps1`，用 `-ScriptFile .\task.ps1 -WorkDir "C:\app" -Timeout 600`。
- 只做健康检查：`& $ps1 -Url $base -Health`。
- 脚本以远端退出码退出，适合判断成功失败。

### 备选：exe 单次模式（仅简单、无嵌套引号的命令）

```powershell
$exe = (Get-ChildItem "d:\JustStupid\httpshell远程操作工控机_2605201359\InternetProxyPy\assets\http_shell_cli_vnc_*.exe" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
& $exe -role client -url $base -timeout 30 -c 'hostname; Get-Date -Format yyyy-MM-dd'
```

`-timeout` 同时控制客户端与远端超时，慢操作必须显式放大；`-w "C:\app"` 指定远端工作目录。

## 4. 其他通道

```powershell
# 交互式终端（给人用；支持 cd / upload / download / rsync / rfb-* / !<本地命令> / exit）
& $exe -role client -url $base

# 文件传输
curl.exe -X POST "$base/upload"   -F "file=@.\local.txt" -F "path=C:/remote/dir/"
curl.exe -X POST "$base/download" -F "path=C:/remote/dir/file.txt" -o .\file.txt

# 远程桌面（仅 Windows 工控机，默认无密码）
# 浏览器打开 http://<ip>:10022/vnc/vnc.html
```

## 5. 常见坑（实测）

| 现象 | 原因 | 处理 |
|---|---|---|
| 首次 `/health` 「无法连接到远程服务器」，稍后重试即通 | 服务端当时未就绪 | 按 §2 诊断后**重试一次 §1**，不要反复盲试 |
| `/health` 秒回但 `/exec` 永久挂起 | 服务端控制台被鼠标框选（QuickEdit）冻住 stdout | noVNC 打开桌面，点控制台按两次 Esc；不要 taskkill exe |
| exe `-c` 命令报 `MissingEndParenthesisInExpression` | 嵌套引号被破坏 | 改用 §3 辅助脚本 |
| 中文输出乱码（如 `×¨Òµ°æ`） | PS 5.1 重定向按 GBK 输出、服务端按 UTF-8 解码 | 命令开头加 `[Console]::OutputEncoding = [Text.Encoding]::UTF8;` |
| `context deadline exceeded` / 退出码 -1 | `/exec` 约 30 秒上限 | 加大 `-Timeout`，或远端 `Start-Process` 后台跑 + 轮询日志 |
| 10022 不通但 10023 通 | 端口被占用后服务端递推 | 用 `Get-NetTCPConnection -State Listen -LocalPort 10022,10023` 看 OwningProcess；Go 版返回 `status=running`、本软件返回 `status=ok` |
| 目标是精简 PE | `/exec` 实际跑 cmd，无 PowerShell | 见原技能 §9；长任务用 `.bat` + `start /b` 后台 + 轮询日志 |

## 6. 安全边界

该服务**没有身份认证**，只用于内网 / 离线环境。不要暴露到公网；不要把密码等凭据写进命令或日志；传输敏感文件前先确认网络环境。默认只做只读验证，涉及部署、改配置、重启服务等操作需用户明确授权。
