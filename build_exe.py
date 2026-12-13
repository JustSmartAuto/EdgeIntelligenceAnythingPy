"""PyInstaller + .NET 4.8 打包：生成自解压单文件 exe，命名 EdgeIntelligenceStudio_{时间}。

流程：
  1. PyInstaller 生成主程序 EdgeIntelligenceStudio.exe（不压缩、不裁剪，优先打包速度）
  2. csc 将主程序内嵌进 .NET 4.8 启动横幅，输出单个自解压 exe

产物（dist/）：
  EdgeIntelligenceStudio_{stamp}.exe

双击后立即显示原生横幅，同时在后台把主程序解压到
%LOCALAPPDATA%\\EdgeIntelligenceStudio\\App 并启动，主窗口出现后横幅自动关闭。

用法：uv run python build_exe.py
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SRC = ROOT / "src"
ENTRY = SRC / "edgeintel_dataset_service" / "app.py"
STATIC = SRC / "edgeintel_dataset_service" / "static"
TRAINING_WEB = ROOT / "TrainingWeb"
MODEL_VIEWER = ROOT / "ModelViewer"
LAUNCHER = ROOT / "launcher" / "StartupLauncher.cs"
LAUNCHER_IPC = ROOT / "launcher" / "StartupBannerIpc.cs"
ICON = ASSETS / "pytorch.ico"
SPLASH_LOGO = ASSETS / "pytorch.jpg"
PUBLISH = ROOT / "build" / "publish"
APP_NAME = "EdgeIntelligenceStudio"
CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
VENV_PYTHON = (ROOT / ".venv" / "Scripts" / "python.exe").resolve()


def reexec_in_venv() -> None:
    """不在项目 venv 里时，改用 .venv 解释器重跑自身。"""
    if Path(sys.executable).resolve() == VENV_PYTHON:
        return
    if not VENV_PYTHON.exists():
        sys.exit("未找到 .venv，请先运行 `uv sync` 安装依赖")
    print(f"当前解释器不含项目依赖，切换到 venv 重跑：{VENV_PYTHON}")
    raise SystemExit(
        subprocess.run([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]).returncode
    )


def check_deps() -> None:
    """打包前确认关键依赖可导入，缺了就明确报错而不是产出坏 exe。"""
    missing = [name for name in ("torch", "webview", "PIL", "mysql.connector", "paho.mqtt", "PyInstaller")
               if importlib.util.find_spec(name) is None]
    if missing:
        sys.exit(f"缺少依赖：{', '.join(missing)}，请先运行 `uv sync`")


def build_launcher(name: str, app_exe: Path) -> Path:
    """把主程序内嵌进 .NET 4.8 启动横幅，生成自解压单文件 exe。"""
    if not LAUNCHER.exists():
        sys.exit(f"未找到启动横幅源码：{LAUNCHER}")
    if not LAUNCHER_IPC.exists():
        sys.exit(f"未找到横幅 IPC 源码：{LAUNCHER_IPC}")
    if not CSC.exists():
        sys.exit(f"未找到 .NET Framework 编译器：{CSC}")
    if not SPLASH_LOGO.exists():
        sys.exit(f"未找到横幅 Logo：{SPLASH_LOGO}")
    if not app_exe.exists():
        sys.exit(f"未找到 PyInstaller 主程序：{app_exe}")

    output = ROOT / "dist" / f"{name}.exe"
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(CSC),
        "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/codepage:65001",
        f"/out:{output}",
        f"/win32icon:{ICON}",
        f"/resource:{SPLASH_LOGO},pytorch.jpg",
        f"/resource:{ASSETS / 'JustSmart.png'},JustSmart.png",
        f"/resource:{app_exe},EdgeIntelligenceStudio.App.exe",
        "/r:System.dll", "/r:System.Core.dll", "/r:System.Drawing.dll", "/r:System.Windows.Forms.dll",
        str(LAUNCHER),
        str(LAUNCHER_IPC),
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    return output


def main() -> None:
    reexec_in_venv()
    check_deps()
    if not ICON.exists():
        sys.exit(f"未找到图标文件：{ICON}")
    if not ENTRY.exists():
        sys.exit(f"未找到入口文件：{ENTRY}")
    if not TRAINING_WEB.exists():
        sys.exit(f"未找到训练页目录：{TRAINING_WEB}")
    if not MODEL_VIEWER.exists():
        sys.exit(f"未找到查看器目录：{MODEL_VIEWER}")

    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    name = f"{APP_NAME}_{stamp}"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile", "--windowed", "--noconfirm",
        # 优先打包速度：不使用 UPX、不压缩/归档 Python 模块、不做字节码优化，
        # 并保留全部依赖库（产物更大，但构建更快）。
        "--noupx",
        "--debug", "noarchive",
        "--optimize", "0",
        "--name", APP_NAME,
        "--distpath", str(PUBLISH),
        "--icon", str(ICON),
        "--paths", str(SRC),
        "--add-data", f"{ASSETS};assets",
        "--add-data", f"{STATIC};static",
        "--add-data", f"{TRAINING_WEB};TrainingWeb",
        "--add-data", f"{MODEL_VIEWER};ModelViewer",
        "--collect-all", "torch",
        "--collect-all", "PIL",
        "--collect-all", "webview",
        "--collect-all", "mysql",
        "--collect-all", "paho",
        "--hidden-import", "edgeintel_dataset_service",
        "--hidden-import", "edgeintel_dataset_service.main",
        "--hidden-import", "edgeintel_dataset_service.banner",
        "--hidden-import", "edgeintel_dataset_service.startup_ipc",
        "--hidden-import", "edgeintel_dataset_service.server",
        "--hidden-import", "edgeintel_dataset_service.database",
        "--hidden-import", "edgeintel_dataset_service.tasks",
        "--hidden-import", "edgeintel_dataset_service.image_utils",
        "--hidden-import", "edgeintel_dataset_service.inference",
        "--hidden-import", "edgeintel_dataset_service.mqtt_service",
        "--hidden-import", "webview.platforms.winforms",
        "--hidden-import", "webview.platforms.edgechromium",
        str(ENTRY),
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)

    launcher = build_launcher(name, PUBLISH / f"{APP_NAME}.exe")
    print("打包完成：")
    print(f"  自解压单文件: {launcher}")
    print(f"  内嵌主程序:   {PUBLISH / (APP_NAME + '.exe')}")


if __name__ == "__main__":
    main()
