"""PyInstaller + .NET 4.8 打包：生成自解压单文件 exe，命名 EdgeIntelligenceStudio_{时间}。

流程：
  1. 生成 build_hash.json（构建时间、commit、分支），随主程序一起打包
  2. PyInstaller 生成主程序 EdgeIntelligenceStudio.exe（不压缩、不裁剪，优先打包速度）
  3. csc 将主程序内嵌进 .NET 4.8 启动横幅，输出单个自解压 exe

产物（dist/）：
  EdgeIntelligenceStudio_{stamp}.exe

双击后立即显示原生横幅，同时在后台把主程序解压到
%LOCALAPPDATA%\\EdgeIntelligenceStudio\\App 并启动，主窗口出现后横幅自动关闭。

用法：uv run python build_exe.py

详细构建日志追加保存到项目根目录的 build_exe.log。
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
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
SAM3_MODELS = ROOT / "pretrain_models" / "sam3_onnx" / "onnx"
LAUNCHER = ROOT / "launcher" / "StartupLauncher.cs"
LAUNCHER_IPC = ROOT / "launcher" / "StartupBannerIpc.cs"
ICON = ASSETS / "pytorch.ico"
SPLASH_LOGO = ASSETS / "pytorch.jpg"
PUBLISH = ROOT / "build" / "publish"
APP_NAME = "EdgeIntelligenceStudio"
CSC = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
VENV_PYTHON = (ROOT / ".venv" / "Scripts" / "python.exe").resolve()
LOG_FILE = ROOT / "build_exe.log"
BUILD_HASH = ROOT / "build_hash.json"
LOGGER = logging.getLogger("build_exe")


def setup_logging() -> None:
    """详细日志同时输出到控制台和项目根目录的 build_exe.log。"""
    if LOGGER.handlers:
        return
    LOGGER.setLevel(logging.DEBUG)
    LOGGER.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(console_handler)


def run_command(cmd: list[str]) -> None:
    """执行外部命令，实时记录合并后的标准输出与标准错误。"""
    LOGGER.info("工作目录：%s", ROOT)
    LOGGER.info("执行命令：%s", subprocess.list2cmdline(cmd))
    process = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        LOGGER.info("%s", line.rstrip("\r\n"))
    returncode = process.wait()
    LOGGER.info("命令退出码：%d", returncode)
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)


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


def git_output(*args: str) -> str:
    """读取当前仓库的 git 信息，git 不可用时返回空字符串。"""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except Exception:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def project_version() -> str:
    """从 pyproject.toml 读取项目版本号，解析失败时返回空字符串。"""
    try:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(r'(?m)^\s*version\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else ""


def write_build_hash() -> Path:
    """生成 build_hash.json，记录构建时间与 commit，并在打包时嵌入主程序。"""
    commit = git_output("rev-parse", "HEAD")
    branch = git_output("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(git_output("status", "--porcelain"))
    data = {
        "builtAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "version": project_version(),
        "commit": commit[:12],
        "commitFull": commit,
        "branch": branch,
        "dirty": dirty,
    }
    BUILD_HASH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info(
        "构建信息：时间=%s commit=%s 分支=%s 未提交改动=%s",
        data["builtAt"],
        data["commit"] or "未知",
        data["branch"] or "未知",
        "是" if dirty else "否",
    )
    LOGGER.info("构建信息文件：%s", BUILD_HASH)
    return BUILD_HASH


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
    run_command(cmd)
    return output


def main() -> None:
    reexec_in_venv()
    setup_logging()
    LOGGER.info("%s", "=" * 78)
    LOGGER.info("开始构建，日志文件：%s", LOG_FILE)
    LOGGER.info("项目目录：%s", ROOT)
    LOGGER.info("Python：%s", sys.executable)
    LOGGER.info("Python 版本：%s", sys.version.replace("\n", " "))
    LOGGER.info("启动参数：%s", subprocess.list2cmdline(sys.argv))
    check_deps()
    LOGGER.info("依赖检查通过")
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
    build_hash = write_build_hash()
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
        "--add-data", f"{build_hash};.",
        "--add-data", f"{STATIC};static",
        "--add-data", f"{TRAINING_WEB};TrainingWeb",
        "--add-data", f"{MODEL_VIEWER};ModelViewer",
        "--collect-all", "torch",
        "--collect-all", "PIL",
        "--collect-all", "webview",
        "--collect-all", "mysql",
        "--collect-all", "paho",
        "--collect-all", "onnxruntime",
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
        "--hidden-import", "edgeintel_dataset_service.sam3_service",
        "--hidden-import", "webview.platforms.winforms",
        "--hidden-import", "webview.platforms.edgechromium",
        str(ENTRY),
    ]
    if SAM3_MODELS.is_dir():
        cmd[-1:-1] = ["--add-data", f"{SAM3_MODELS};pretrain_models/sam3_onnx/onnx"]
    else:
        LOGGER.warning("未找到 SAM3 模型目录，打包产物将不包含 SAM3 推理权重：%s", SAM3_MODELS)
    run_command(cmd)

    launcher = build_launcher(name, PUBLISH / f"{APP_NAME}.exe")
    LOGGER.info("打包完成")
    LOGGER.info("自解压单文件：%s", launcher)
    LOGGER.info("内嵌主程序：%s", PUBLISH / (APP_NAME + ".exe"))


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        if LOGGER.handlers and exc.code not in (None, 0):
            LOGGER.error("构建终止：%s", exc.code)
        raise
    except Exception:
        if LOGGER.handlers:
            LOGGER.exception("构建失败，详细异常如下")
        raise
