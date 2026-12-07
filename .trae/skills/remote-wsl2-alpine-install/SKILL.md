---
name: remote-wsl2-alpine-install
description: 通过项目 HTTP Shell 技能在远程 Windows 离线部署 WSL2 Alpine，并可配置 OpenSSH 与 SSHFS。用于远程安装 Alpine、重启续装、安装 sshd 或将 Alpine root 自动挂载到 Z 盘；不用于本机安装、Ubuntu 或通过 SSH 管理主机。
---

# 远程离线安装 WSL2 Alpine

先调用 `http-shell-ipc-powershell` 并复用其 `Invoke-RemotePowerShell.ps1`。所有 WSL 命令必须明确运行在目标 Windows 用户上下文中，不要默认沿用 HTTP Shell 的 SYSTEM 身份。

## 1. 确认输入与安全边界

确认以下信息后再操作：

- 远程 IP、HTTP Shell 端口和目标 Windows 用户名。
- 本地离线目录包含 `wsl_update_x64.msi`、`Alpine.zip`；压缩包内必须直接包含 `Alpine.exe` 和 `rootfs.tar.gz`。
- 目标是 x64 Windows 10 19041 及以上或 Windows 11，远程有管理员权限。
- 默认安装到 `C:\WSL\Alpine`。用户指定其他路径时以用户为准。
- 重启前必须获得明确许可；存储服务器重启会中断业务与远程连接。
- 不为安装 WSL 擅自开启自动登录、保存密码或修改凭据。

先做健康检查，返回 `status=running` 才继续：

```powershell
Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 5
```

## 2. 检查安装包和远程前置条件

本地记录文件长度与 SHA256，检查压缩包目录：

```powershell
Get-Item "$Pkg\wsl_update_x64.msi", "$Pkg\Alpine.zip" | Select-Object FullName,Length
Get-FileHash "$Pkg\wsl_update_x64.msi", "$Pkg\Alpine.zip" -Algorithm SHA256
tar -tf "$Pkg\Alpine.zip"
```

远程检查并记录：

- `Win32_OperatingSystem` 的版本、Build、LastBootUpTime。
- 当前身份是否管理员、当前 SessionId。
- `Win32_Processor.VirtualizationFirmwareEnabled` 应为 True。
- `quser.exe` 中目标用户是否有活动交互会话。
- `HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Lxss` 下是否已有同名发行版。
- `C:\WSL\Alpine` 是否已有文件。已有发行版或虚拟磁盘时停止并询问，禁止直接覆盖。

逐项查询功能，不能把两个名称作为数组传给 `-FeatureName`：

```powershell
Get-WindowsOptionalFeature -Online -FeatureName Microsoft-Windows-Subsystem-Linux
Get-WindowsOptionalFeature -Online -FeatureName VirtualMachinePlatform
```

只需 WSL 与 VirtualMachinePlatform，不要为了 WSL2 安装完整 Hyper-V。

## 3. 上传并校验离线包

先创建远程目录，再优先走 `/rfb/file/upload`，避免控制台 QuickEdit 阻塞普通上传接口：

```powershell
curl.exe -sS -X POST "$Url/rfb/file/upload" -F "file=@$Pkg\Alpine.zip" -F "path=C:/WSL/Alpine/Alpine.zip"
curl.exe -sS -X POST "$Url/rfb/file/upload" -F "file=@$Pkg\wsl_update_x64.msi" -F "path=C:/WSL/Alpine/wsl_update_x64.msi"
```

两端分别计算 SHA256，逐文件一致后才继续。随后远程执行：

```powershell
Expand-Archive -LiteralPath "C:\WSL\Alpine\Alpine.zip" -DestinationPath "C:\WSL\Alpine" -Force
```

## 4. 启用功能并处理重启

功能未启用时执行：

```powershell
$wsl = Enable-WindowsOptionalFeature -Online -FeatureName Microsoft-Windows-Subsystem-Linux -All -NoRestart
$vmp = Enable-WindowsOptionalFeature -Online -FeatureName VirtualMachinePlatform -All -NoRestart
```

任一结果的 `RestartNeeded=True`，先停止安装流程并取得重启许可。**重启后再安装内核 MSI**，不要在刚启用功能后强行安装。

获得许可后：

```powershell
shutdown.exe /r /t 0
```

轮询 `/health` 等待离线再恢复。恢复后必须同时确认：

- `LastBootUpTime` 已更新，避免把旧服务响应当成重启完成。
- 两个功能均为 `Enabled`。
- HTTP Shell 进程、端口、身份和 SessionId 符合预期。

若配置了 SYSTEM 开机 HTTP Shell，它只能作为恢复通道，不代表 Alpine 应安装到 SYSTEM。

## 5. 安装 WSL2 内核

重启后或无需重启时执行静默安装并保留独立日志：

```powershell
$p = Start-Process msiexec.exe -Wait -PassThru -ArgumentList "/i","C:\WSL\Alpine\wsl_update_x64.msi","/qn","/norestart","/L*v","C:\WSL\Alpine\wsl_update_install.log"
$p.ExitCode
```

要求退出码为 0，且 `C:\Windows\System32\lxss\tools\kernel` 存在。

实测：功能刚启用但尚未重启时，MSI 可能返回 1603。日志会显示 `LxssManager\Parameters` 不存在，安装程序误判当前机器没有 WSL。这不是包损坏；启用功能并重启后再装即可，不要重复盲装。

## 6. 在目标用户会话注册 Alpine

WSL 发行版、默认版本和 HKCU 注册表均按用户隔离。优先使用目标用户已登录的交互会话，通过一次性计划任务以最高权限运行安装脚本：

```powershell
$action = New-ScheduledTaskAction -Execute "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"C:\WSL\Alpine\InstallAlpine.ps1`""
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddHours(1)
$principal = New-ScheduledTaskPrincipal -UserId "MACHINE\USERNAME" -LogonType Interactive -RunLevel Highest
Register-ScheduledTask -TaskName "InstallAlpineWSL2Once" -Action $action -Trigger $trigger -Principal $principal -Force
Start-ScheduledTask -TaskName "InstallAlpineWSL2Once"
```

目标用户没有活动会话时，请其登录或确认其他安装身份；不要悄悄改装到 SYSTEM，也不要未经验证改用 S4U。

安装脚本在目标用户会话中依次执行并记录各项退出码：

```powershell
Set-Location "C:\WSL\Alpine"
wsl.exe --set-default-version 2
& "C:\WSL\Alpine\Alpine.exe" install --root
```

`Alpine.exe install --root` 必须返回 0。默认版本设置和 Alpine 注册都在目标用户上下文执行，不能只在 SYSTEM 中设置一次。

安装后先读目标用户的发行版注册表：

```powershell
$root = "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Lxss"
Get-ChildItem $root | ForEach-Object { Get-ItemProperty $_.PSPath } |
  Select-Object DistributionName,Version,State,BasePath,DefaultUid
```

只有 `Alpine` 的 `Version` 不是 2 时才执行：

```powershell
wsl.exe --set-version Alpine 2
```

已经是 WSL2 时不要重复转换。实测重复执行可能返回 -1，但发行版实际正常，应通过注册表、`wsl -l -v` 和 Alpine 命令结果判断，不能只凭该返回值宣告失败。

## 7. 验证并清理

仍通过目标用户的交互任务执行独立验证，避免被原安装进程状态误导：

```powershell
wsl.exe --list --verbose
wsl.exe -d Alpine -e /bin/sh -c 'echo ALPINE_SHELL_OK; cat /etc/alpine-release; uname -a; id'
```

通过标准：

- `wsl --list --verbose` 显示 `Alpine` 且 `VERSION=2`。
- 出现 `ALPINE_SHELL_OK`。
- `/etc/alpine-release` 能返回版本。
- `uname -a` 包含 `microsoft-standard-WSL2`。
- `id` 默认显示 `uid=0(root)`。
- 注册表 `BasePath` 指向预期目录，`DefaultUid=0`，`ext4.vhdx` 存在。

HTTP 通道中的旧版 `wsl.exe` 常输出 UTF-16，表现为 NUL 字符或中文乱码。把输出写入目标用户日志，结合退出码、注册表和 `ALPINE_SHELL_OK` 判断；不要为了乱码反复安装。

如果 Alpine 注册进程暂未退出，但已出现 `vmmem`、注册表项和虚拟磁盘，先运行上述独立诊断，不要立即杀进程或重装。

验证完成后：

- 注销 `InstallAlpineWSL2Once` 和临时诊断任务。
- 删除临时安装/诊断 `.ps1`，保留安装日志与验证日志。
- 保留原有 HTTP Shell 开机任务和当前可用端口。
- 默认保留 MSI、ZIP、exe、rootfs 和 VHDX，除非用户明确要求清理安装包。

## 8. 可选：安装并验证 sshd

仅在用户要求时配置 OpenSSH，仍通过目标 Windows 用户的交互任务执行。精简 Alpine 可能只有 `openssh` 而没有 OpenRC，导致 `rc-update: not found`，因此两个包一起安装：

```sh
apk update
apk add openssh openrc
ssh-keygen -A
mkdir -p /run/sshd
rc-update add sshd default
/usr/sbin/sshd -t
pidof sshd >/dev/null 2>&1 || /usr/sbin/sshd
nc -z 127.0.0.1 22
netstat -lntp 2>/dev/null | grep ':22 '
```

`rc-service sshd status` 在 WSL 中可能提示“system which openrc did not boot”。只要 `pidof sshd`、配置测试和 22 端口检查通过，不要仅凭该警告重装。不要擅自修改 root 密码、`PermitRootLogin`、密码认证或 `authorized_keys`；认证配置与 sshd 安装分开确认。

### 使用 Windows 登录任务自动启动

不要把 `/etc/wsl.conf` 的 `[boot] command` 作为旧版 Windows 10 WSL 的首选。实测该环境中 `/sbin/openrc default` 和 `/usr/sbin/sshd` 两种启动命令都会让后续 `wsl.exe` 会话阻塞。改用目标用户的登录任务：

```powershell
$action = New-ScheduledTaskAction -Execute "C:\Windows\System32\wsl.exe" -Argument "-d Alpine -e /bin/sh -c `"pidof sshd >/dev/null 2>&1 || /usr/sbin/sshd`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "MACHINE\USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId "MACHINE\USERNAME" -LogonType Interactive -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "AlpineSshdAutoStart" -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Force
```

核对任务的 Execute、Arguments、交互用户和 `ExecutionTimeLimit=PT0S`。该任务要保留，不能与一次性安装任务一起删除。

若已经因 `[boot] command` 阻塞：先停止临时验证任务及其目标用户 `wsl.exe` 进程，再从目标用户会话重新进入 Alpine，备份并移除对应 boot 命令；保留 `wsl.conf` 中其他无关配置。恢复后立即验证 Shell 和 sshd，不要连续执行 `wsl --shutdown` 盲试。

### 验证自动恢复和连接

确认没有需要保留的 WSL 工作负载后，才可执行 `wsl --shutdown`。随后手动 `Start-ScheduledTask -TaskName AlpineSshdAutoStart`，模拟下次登录，并轮询最多 20 秒：

```sh
pidof sshd
nc -z 127.0.0.1 22
netstat -lntp 2>/dev/null | grep ':22 '
ip -4 addr show eth0
```

同时从 Windows 宿主机对 WSL IP 的 22 端口执行 `Test-NetConnection`。WSL IP 重启后可能变化，可用 `wsl -d Alpine -- hostname -i` 或 `ip -4 addr show eth0` 查询；Alpine BusyBox 的 `hostname` 不支持 GNU 的 `-I`。该 NAT 地址通常只供宿主机访问，局域网访问需要另行配置 Windows 端口转发。

清理一次性安装/诊断任务与脚本，保留 `AlpineSshdAutoStart`、HTTP Shell 任务和日志。

### 可选：SSHFS 自动挂载 root 到 Z 盘

仅在用户明确要求时配置。先确认 SSHFS-Win、WinFsp 和 Windows OpenSSH 客户端可用，`WinFsp.Launcher` 正在运行，且 `Z:` 未被其他驱动器占用。密钥生成、SSH 验证和挂载都通过目标 Windows 用户的交互任务执行；不要使用 SYSTEM 的映射结果判断目标用户是否能看到 Z 盘。

优先使用专用密钥，不把 root 密码写入命令、脚本或计划任务。先用 `sshd -T` 确认 `pubkeyauthentication yes` 且 root 允许密钥登录，不要为了挂载擅自放宽密码认证。目标用户没有默认密钥时生成一次，已有密钥不要覆盖：

```powershell
$sshDir = Join-Path $env:USERPROFILE ".ssh"
$key = Join-Path $sshDir "id_ed25519"
New-Item -ItemType Directory -Force -Path $sshDir | Out-Null
if (-not (Test-Path $key)) {
  & ssh-keygen.exe -t ed25519 -f $key -N '""' -C "alpine-sshfs"
}
$pub = (Get-Content "$key.pub" -Raw).Trim()
$pub64 = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes($pub))
```

旧版 WSL 可能拆分含空格的公钥参数，并破坏复杂 `sh -c` 的嵌套引号。不要把原始公钥或长内联命令直接传给 `wsl.exe`。上传一个临时 `.sh`，把公钥以 Base64 作为单个参数传入：

```sh
#!/bin/sh
set -eu
umask 077
mkdir -p /root/.ssh
touch /root/.ssh/authorized_keys
key="$(printf '%s' "$1" | base64 -d)"
grep -qxF "$key" /root/.ssh/authorized_keys || printf '%s\n' "$key" >> /root/.ssh/authorized_keys
chmod 700 /root/.ssh
chmod 600 /root/.ssh/authorized_keys
```

```powershell
& wsl.exe -d Alpine -e /bin/sh /mnt/c/WSL/Alpine/install_sshfs_key.sh $pub64
& ssh.exe -i $key -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 root@127.0.0.1 true
```

要求安装脚本和 SSH 验证均返回 0。该 Shell 脚本应保留其他已有公钥，不能整体覆盖 `authorized_keys`；若先前转义错误已写入损坏行，先备份再仅清理已确认的损坏行。成功后删除临时安装脚本，持久挂载时改用 `StrictHostKeyChecking=yes`。

SSHFS-Win 的 `.kr` 前缀表示密钥认证并挂载远程根目录，`.k` 则表示远程用户主目录。使用后台进程启动，默认就是读写模式：

```powershell
$sshfsWin = "C:\Program Files\SSHFS-Win\bin\sshfs-win.exe"
$p = Start-Process -FilePath $sshfsWin -ArgumentList @("svc", "\sshfs.kr\root@127.0.0.1", "Z:") -WindowStyle Hidden -PassThru
```

不要直接调用并捕获 `sshfs-win.exe svc` 的输出后等待退出。实测它会与 `sshfs.exe`、`ssh.exe` 一起常驻，导致挂载已成功但脚本和任务一直处于运行状态。启动后轮询 `Z:\etc\alpine-release`，再做实际读写验证。

把持久挂载脚本作为 `AlpineSshdAutoStart` 的第二个 Action，让第一个 Action 先启动 sshd，避免依赖两个独立登录任务的执行顺序。保留原任务的 AtLogOn 触发器、目标交互用户、最高权限、`MultipleInstances=IgnoreNew` 和 `ExecutionTimeLimit=PT0S`。第二个 Action 使用：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "C:\WSL\Alpine\AutoMountAlpineSshfs.ps1"
```

持久脚本应依次确保 sshd 已启动、轮询密钥登录、检查 Z 盘占用、后台启动 SSHFS 并验证 Alpine 根目录。若 Z 盘已被无关驱动器占用，停止并询问，不要直接删除映射。

验证时在目标用户会话检查 `Get-PSDrive Z` 和 `Z:\etc\alpine-release`，在 `Z:\root` 创建测试文件，核对读回内容后删除并确认清理。不同登录任务可能属于不同登录会话，`net use Z:` 即使返回 2250，也不能单独证明另一个会话中的 Z 盘不可用，应以同一目标用户上下文的实际文件 I/O 为准。

确认没有需要保留的 WSL 工作负载后，执行一次 `wsl --shutdown`，再手动启动 `AlpineSshdAutoStart`。要求任务 `LastTaskResult=0`、挂载进程保持运行，并重复上述根目录和读写检查。清理一次性任务与脚本，保留持久挂载脚本和日志。

## 9. 汇报内容

最终报告应包含目标用户、Alpine 版本、WSL 版本、安装路径、默认 UID、验证命令结果、HTTP Shell 恢复状态及日志位置。配置 sshd 时还需报告 OpenSSH 版本、监听地址、自动启动验证和认证未改动情况。配置 SSHFS 时报告映射前缀、目标盘符、密钥认证、读写结果、WSL 关闭后的恢复结果及用户会话边界。若某一步未验证，明确指出，不能把注册表存在等同于安装成功。
