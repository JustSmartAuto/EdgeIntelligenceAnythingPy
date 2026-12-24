---
name: edgeintelligence-build-deploy
description: Package and deploy the EdgeIntelligenceStudio exe on the 192.168.1.99 IPC fully offline, including wheelhouse dependency install, PyInstaller packaging, deployment and config migration. Use when asked to build or redeploy this service. Not for the SeatBelt .NET build.
---

# EdgeIntelligenceStudio 工控机打包部署

在 192.168.1.99 工控机上把 Python 数据集服务打成交付用的单文件 exe 并部署。工控机**无外网**，依赖一律靠本机下载好的 wheelhouse 离线安装。

## 路径与约定

- 本地仓库：`d:\JustStupid\edgeintelligence边缘智能_2611220841`（唯一事实源）
- 工控机源码：`D:\JustSmartAuto\edgeintelligence`
- 工控机产物目录：`C:\JustSmart\EdgeIntelligenceStudio`（exe 带时间戳）
- 运行时解压目录：`C:\Users\admin\AppData\Local\EdgeIntelligenceStudio\App\`，配置在 `data\config.json`
- 桌面快捷方式：`C:\Users\admin\Desktop\深度学习工作台.lnk`
- 构建链：`build_exe.py` = PyInstaller onefile → `dist\EdgeIntelligenceStudio_<stamp>.exe`（约 204 MB）→ csc 把主程序内嵌进 .NET 4.8 启动横幅
- 远程执行用 `http-shell-ipc-powershell` 技能的 `Invoke-RemotePowerShell.ps1`（UTF-8 JSON 传命令，避开引号嵌套）

## 流程

### 1. 上传源码

`git archive HEAD` 不含未提交改动，**凡是未提交的文件必须单独补传**（实测漏传过 `config.py` 的迁移逻辑）。

```powershell
git -C <repo> archive HEAD --format=zip -o $env:TEMP\edge_src_build.zip src launcher assets build_exe.py pyproject.toml uv.lock
```

zip 放 ASCII 路径（`$env:TEMP`）。中文路径经 curl 上传会损坏字节，`config.py` 也先 `Copy-Item` 到 `$env:TEMP` 再传。

上传：`curl.exe -X POST "http://192.168.1.99:10022/upload" -F "file=@<zip>" -F "path=D:/JustSmartAuto/_build/"`，然后在工控机 `Expand-Archive` 到 `D:\JustSmartAuto\edgeintelligence`。

### 2. 离线装依赖（关键）

`uv sync --offline` 会失败——缓存里只有 torch，缺 `mysql-connector-python` 等。**不要反复试缓存**，直接做 wheelhouse：

本机（有网，两处环境都与工控机同为 Python 3.13.9）：

```powershell
# 1) 从 lock 导出精确依赖
uv export --format requirements-txt --no-hashes --no-emit-project -o reqs.txt
# 2) 用系统 Python 构建全部 wheel（uv 建的 .venv 没有 pip；uv 0.11.23 也没有 pip download 子命令）
python -m pip wheel -r reqs.txt -w wheelhouse --extra-index-url https://download.pytorch.org/whl/cpu --progress-bar off --disable-pip-version-check
# 3) 压缩上传（含 reqs.txt）
```

- 不要加 `--only-binary=:all:`：`proxy-tools` 只有 sdist，会被判为无解而在解析阶段直接中止（表现为 0 个文件）。
- 用 `pip wheel` 而不是 `pip download`，它会把 sdist 在本地编译成 wheel，产出的 wheelhouse 可以直接离线安装。
- 实测 27 个 wheel、约 170 MB（torch 121 MB）。

工控机：

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe --offline --no-index --find-links D:\JustSmartAuto\_build\wheelhouse -r D:\JustSmartAuto\_build\wheelhouse\reqs.txt
```

装完先冒烟：`python -c "import torch, numpy, mysql.connector, webview, paho, PIL; import PyInstaller"`。

wheelhouse 留在 `D:\JustSmartAuto\_build\wheelhouse` 复用，下次换机或重建不必重下。

### 3. 打包

```powershell
cd D:\JustSmartAuto\edgeintelligence
.\.venv\Scripts\python.exe build_exe.py
```

PyInstaller 收集 torch 较慢（实测总耗时约 3.5 分钟）。`/exec` 默认 30 秒超时，用「后台启动 + 日志重定向 + 轮询」：

```powershell
Start-Process -FilePath <venv python> -ArgumentList @("build_exe.py") -WorkingDirectory <proj> `
  -RedirectStandardOutput D:\JustSmartAuto\_build\build_out.txt -RedirectStandardError D:\JustSmartAuto\_build\build_err.txt -NoNewWindow
```

轮询 `dist\` 是否出现新 exe；成功标志是日志里 `Build complete!`、`打包完成：` 以及 `dist\EdgeIntelligenceStudio_<stamp>.exe`。启动调用本身超时属正常，构建仍在跑。

### 4. 部署

```powershell
Copy-Item <dist exe> C:\JustSmart\EdgeIntelligenceStudio\ -Force
C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe C:\JustSmart\EdgeIntelligenceStudio\update_shortcut.py
```

- `update_shortcut.py` 把桌面「深度学习工作台.lnk」指向目录下时间戳最新的 exe，每次上传新 exe 后跑一次。
- 启动横幅 launcher 每次启动会先删除再重新解压 `App\EdgeIntelligenceStudio.exe`，**无需手动清理旧解压产物**。
- 启动：`Start-Process C:\JustSmart\EdgeIntelligenceStudio\EdgeIntelligenceStudio_<stamp>.exe`，等约 25 秒服务就绪。

### 5. 验证

```powershell
(Invoke-WebRequest http://127.0.0.1:19090/api/health -UseBasicParsing).Content
(Invoke-WebRequest http://127.0.0.1:19090/api/mqtt/status -UseBasicParsing).Content
Get-NetTCPConnection -State Listen -LocalPort 19090
```

期望：`backend=mariadb`、`dbPath=mysql://127.0.0.1:8306/edge_intelligence`、监听 `0.0.0.0:19090`；MQTT 为 `connected: true`、`port: 8907`、`lastError: ""`。再从本机访问 `http://192.168.1.99:19090/api/health` 验证局域网可达。

工控机 broker 是 mosquitto，监听 `0.0.0.0:8907`，匿名可连。排查连接问题时先确认 8907 有监听、`config.json` 的 `mqtt.port` 不是旧的 1883。

**配置自愈回归**（改了迁移逻辑必做）：备份 `config.json` → 删除 `config_version`、host 改 `127.0.0.1`、`allow_lan=false`、`mariadb.enabled=false`/port 3306/user root、`mqtt.port=1883` → 结束进程 → 重新启动 → 期望 `config_version=3`，host/allow_lan/mariadb 与 `mqtt.port=8907` 全部被 `_migrate` 纠正回新默认值。

## 配置迁移机制

`src/edgeintel_dataset_service/config.py`：`CURRENT_CONFIG_VERSION = 3`，`_migrate(data, loaded_version)` 只在版本缺失或低于当前值时按版本逐级迁移，并写回 `config_version`；已是当前版本的配置完全不动。`token`/`camera_names`/`db_path` 等用户字段始终不动。

- **v2**：`host` / `allow_lan` / `mariadb` 整块重置为新默认值（历史上被深度合并永久保留的 127.0.0.1、allow_lan=False、mariadb 关闭等问题）。
- **v3**：仅当 `mqtt.port` 仍是旧默认值 `1883` 时改为 `8907`（现场 mosquitto broker 端口），不覆盖用户自定义端口。

字段重置按版本分层（`if version < 2:` / `if version < 3:`），升级 v3 时不会再把 v2 已迁移的 host 等字段重复覆盖。

默认值：`host=0.0.0.0`、`allow_lan=True`、`mariadb.enabled=True`、`port=8306`、`user/password=justsmart`、`database=edge_intelligence`；`mqtt.enabled=True`、`host=127.0.0.1`、`port=8907`。修改默认值时记得递增 `CURRENT_CONFIG_VERSION` 并在 `_migrate` 中补对应版本的迁移分支，否则老配置不会迁移。

## 避坑

1. **先部署新 exe，再往 config.json 写 `config_version`**。旧 exe 的 `ServiceConfig` 没有该字段，`ServiceConfig(**data)` 会抛 `TypeError: unexpected keyword argument 'config_version'` 直接启动崩溃。
2. **别用 `CommandLine -like "*EdgeIntelligenceStudio*"` 杀进程**：远程 PowerShell 会话自身命令行也含该字符串，会把自己杀掉（表现为末尾 `无法将值 4294967295 转换为 Int32`）。只用 `Get-Process -Name EdgeIntelligenceStudio` 或排除当前 PID。
3. **本地 PowerShell 不要嵌套 here-string**：外层 `@'...'@` 里再放内层 `@'...'@`，内层开头的 `'@` 会提前闭合外层导致解析失败。多行脚本改用 `-ScriptFile`，或纯 PowerShell 操作 JSON（`ConvertFrom-Json` → 改属性 → `ConvertTo-Json`）。
4. **杀进程后要等几秒**再确认端口释放，否则重启会端口冲突（新 exe 有自动递推端口，但会让验证地址对不上）。
5. **MariaDB 手工验证**：`mysql -h127.0.0.1` 会被解析成 host=`127`，必须 `"--host=127.0.0.1" "--port=8306" "--user=justsmart" "--password=justsmart" "--ssl=0"`。
6. **本机下载走系统 Python**：`uv venv` 生成的环境没有 pip。
7. **源码 zip 一律用 Python `zipfile` 生成与解压，不要用两端 bsdtar**。本机 `tar.exe -a -c -f x.zip` + 工控机 `tar.exe -xf` 的组合实测产出严重错乱：`build_exe.py`/`pyproject.toml`/ONNX 权重长度不变但内容全是 `00`，`TrainingWeb/index.html` 尺寸对但同属一批次损坏，直到 Python 报 `source code cannot contain null bytes` 才暴露。稳妥做法：本机 `python make_zip.py`（`os.walk` + `ZIP_DEFLATED, compresslevel=1`，排除 `__pycache__`），上传后工控机跑 `extract_zip.py`（先 `testzip()` 校验 CRC 再 `extractall`），解压后抽查 `build_exe.py` 头部字节应为 `22 22 22`（`"""`）。另外 Git Bash 里 `tar -f C:\...` 会被当成远程主机，必须加 `--force-local`。
8. **SAM3 权重走 Git LFS**：`pretrain_models/sam3_onnx/onnx/*` 命中 LFS 规则，`git archive HEAD` 导出的是指针文本而非权重。打包输入要直接压工作区文件，不要依赖 `git archive`；只打包部署时若跳过 `pretrain_models`，产物会缺 SAM3 推理能力（体积从约 535 MB 掉回 270 MB）。
9. **`/exec` 报「连接超时」不代表命令没执行**：`Start-Process` 启动 `build_exe.py` 那次客户端报连接超时，但远端构建其实已正常起跑。不要立刻重复启动，先查 `build_err.txt` 是否有新日志、再决定是否重跑，否则会起两个 PyInstaller。
10. **远端 `Expand-Archive` 静默不生效时换 `tar.exe -xf` 或 Python 解压**；`Invoke-RemotePowerShell.ps1 -Command` 里嵌 Python `-c` 的双层引号极易被吃掉（报 `Expected one or more names after 'import'`），凡是要在远端跑的 Python 一律先写成 `.py` 上传再执行。
11. **新增 Python 依赖后必须补 wheelhouse**：例如 `onnxruntime>=1.21` 加入后，旧 wheelhouse 只有 27 个 wheel 不够。本机用 `python -m pip wheel onnxruntime==<lock版本> flatbuffers==<...> protobuf==<...> numpy==<...> packaging==<...> sympy==<...> typing-extensions==<...> -w wheels_delta`（版本以 `uv export` 的 reqs.txt 为准），上传解压合并进 `D:\JustSmartAuto\_build\wheelhouse` 并覆盖 `reqs.txt`，再 `uv pip install --offline --no-index --find-links ... -r reqs.txt`。冒烟用 `python -c "import onnxruntime; print(onnxruntime.__version__)"`，别在 print 里写带引号的字符串。
12. **主界面 HTTP 502（本机装有 Clash/FlClash 等系统代理时）**：服务本身正常，是 WebView2 走系统代理访问 `server.base_url`（`allow_lan=true` 时取主机名解析 IP，可能落到 fake-ip 网段 `198.18.x.x`），代理返回 502。修复：`main.py` 给 WebView2 `CreationProperties.AdditionalBrowserArguments` 追加 `--no-proxy-server`；`--serve` 与窗口回退改用 `server.local_url`（`localhost`，在系统代理 bypass 列表内）。诊断：`curl --noproxy '*' http://<addr>:<port>/api/health` 直连对比 `curl -x http://127.0.0.1:7890 ...` 走代理，前者 200 后者 502 即确诊。不要简单把窗口 URL 改成 `127.0.0.1`，本机 TUN 环境下回环直连反而可能超时。
13. **本机验证打包 exe**：`Start-Process` 启动的进程会随 Shell 会话结束被回收，表现为"启动后静默退出"，应改用 WMI 独立启动（`Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine=...}`，写成 .ps1 再执行避免引号转义）。onefile 解包 + 初始化在本机约需 2 分钟（工控机约 45 秒），未到时间不要判定卡死，以 `App/data/service.log` 出现「数据集服务已启动」为准。主界面是否正常用 Computer Use 读 UIA 树（`document` 的 URL + 「服务正常」文本）确认，比截图可靠。

## 192.168.99.219 打包记录（2026-12-24）

- 该主机名 `OPTPC`，同样预置 `D:\JustSmartAuto\edgeintelligence`（含 `.venv`）与 `D:\JustSmartAuto\_build\wheelhouse`，Python 3.13.9 + `C:\Program Files\uv\uv.exe`，源码/产物目录布局与 192.168.1.99 完全一致，可直接复用本流程。
- 只打包不部署时，做完第 3 步即可用 `curl -X POST http://192.168.99.219:10022/download -F "path=D:/JustSmartAuto/edgeintelligence/dist/<exe>" -o <本地 dist>` 拉回，**下载后务必比对两端 SHA-256**。
- 本次产物 `EdgeIntelligenceStudio_20261224091959.exe`，561,045,504 字节（约 535 MB，比无 SAM3 权重的旧构建大约 290 MB），PyInstaller → csc 启动器全链路约 5 分钟。
- 同日修复主界面 502（仅改 `server.py`/`main.py` 两个文件，增量上传即可，不必重传整包源码）后重新构建：`EdgeIntelligenceStudio_20261224095505.exe`，561,046,016 字节，SHA-256 `9ee37ba485961008d4c8d24ff19f4e24b0bf43ed127df77d65e93753932c5909`，本机与工控机均验证主界面正常、`/api/health` 200。
