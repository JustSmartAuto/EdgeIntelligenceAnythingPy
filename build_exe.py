"""PyInstaller 打包：单文件 exe，命名 EdgeIntelDatasetService_{yyyyMMddHHmmss}。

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
ICON = ASSETS / "pytorch.ico"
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


def main() -> None:
    reexec_in_venv()
    check_deps()
    if not ICON.exists():
        sys.exit(f"未找到图标文件：{ICON}")
    if not ENTRY.exists():
        sys.exit(f"未找到入口文件：{ENTRY}")

    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    name = f"EdgeIntelDatasetService_{stamp}"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile", "--windowed", "--noconfirm", "--clean",
        "--name", name,
        "--icon", str(ICON),
        "--paths", str(SRC),
        "--add-data", f"{ASSETS};assets",
        "--add-data", f"{STATIC};static",
        "--collect-all", "torch",
        "--collect-all", "PIL",
        "--collect-all", "webview",
        "--collect-all", "mysql",
        "--collect-all", "paho",
        "--hidden-import", "edgeintel_dataset_service",
        "--hidden-import", "edgeintel_dataset_service.main",
        "--hidden-import", "edgeintel_dataset_service.banner",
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
    print(f"打包完成: {ROOT / 'dist' / (name + '.exe')}")


if __name__ == "__main__":
    main()
