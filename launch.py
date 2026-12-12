"""直接从源码启动 EdgeIntelligence 工作台（不打包）。

用法：
  .venv\\Scripts\\python.exe launch.py            # 桌面窗口模式
  .venv\\Scripts\\python.exe launch.py --serve    # 仅 HTTP 服务并打开浏览器
  .venv\\Scripts\\python.exe launch.py --console  # 保留控制台窗口，便于观察日志
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
VENV_PYTHON = (ROOT / ".venv" / "Scripts" / "python.exe").resolve()


def reexec_in_venv() -> None:
    """当前解释器不是项目 venv 时，改用 .venv 重跑自身。"""
    if Path(sys.executable).resolve() == VENV_PYTHON:
        return
    if not VENV_PYTHON.exists():
        sys.exit("未找到 .venv，请先运行 `uv sync` 安装依赖")
    print(f"切换到项目 venv 运行：{VENV_PYTHON}")
    raise SystemExit(
        subprocess.run([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]).returncode
    )


def main() -> int:
    reexec_in_venv()
    sys.path.insert(0, str(SRC))
    from edgeintel_dataset_service.main import main as app_main

    return app_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
