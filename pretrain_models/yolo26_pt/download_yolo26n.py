#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载 Ultralytics/YOLO26 仓库中所有 yolo26n*.pt 权重到本目录，
然后用 Git LFS 跟踪并提交（git commit）。

用法:
    python download_yolo26n.py

可选环境变量:
    HF_ENDPOINT     指定 Hugging Face 端点，默认先试 https://hf-mirror.com，
                    再回退到 https://huggingface.co
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Windows 控制台默认是 GBK，强制 UTF-8 以正确显示中文/符号
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

REPO_ID = "Ultralytics/YOLO26"
PATTERN = "yolo26n*.pt"          # 匹配 yolo26n.pt / yolo26n-cls.pt / ...
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
os.environ["HF_ENDPOINT"] = HF_ENDPOINT   # 供 huggingface_hub 使用（须在 import 前设置）
ENDPOINTS = [HF_ENDPOINT, "https://huggingface.co"]
CHUNK = 1 << 20                  # 1 MiB
TIMEOUT = 60                     # 单次连接超时（秒）
RETRIES = 3                      # 每个文件下载重试次数

HERE = Path(__file__).resolve().parent   # 下载到脚本所在目录（本目录）

try:  # 优先用官方库（能正确处理 LFS / Xet 重定向）
    from huggingface_hub import hf_hub_download
except ImportError:              # 没装则退回纯 urllib 实现
    hf_hub_download = None


def _open(url: str):
    """带 UA 的 urlopen，urllib 会自动跟随 LFS 的重定向。"""
    req = urllib.request.Request(url, headers={"User-Agent": "yolo26n-downloader/1.0"})
    return urllib.request.urlopen(req, timeout=TIMEOUT)


def _try_endpoints(path: str, *, as_json: bool = False):
    """依次尝试各个端点，返回第一个成功的响应内容。"""
    last = None
    for base in ENDPOINTS:
        url = f"{base}/{path}"
        try:
            with _open(url) as resp:
                data = resp.read()
            return base, json.loads(data) if as_json else data
        except Exception as exc:  # noqa: BLE001 - 网络错误类型多，统一处理
            last = exc
            print(f"  端点 {base} 不可用: {exc}")
    raise RuntimeError(f"所有端点均失败: {last}")


def list_files() -> tuple[str, list[dict]]:
    """列出仓库 main 分支里匹配 PATTERN 的文件（含大小与 sha256）。"""
    print(f"[1/3] 查询 {REPO_ID} 文件列表 (匹配 {PATTERN}) ...")
    base, entries = _try_endpoints(
        f"api/models/{REPO_ID}/tree/main?recursive=true", as_json=True
    )
    matched = [
        e for e in entries
        if e.get("type") == "file" and fnmatch.fnmatch(e["path"], PATTERN)
    ]
    if not matched:
        raise RuntimeError(f"仓库中未找到任何匹配 {PATTERN} 的文件")
    for e in matched:
        lfs = e.get("lfs") or {}
        e["_sha256"] = lfs.get("oid")     # LFS 对象的 sha256
        e["_size"] = lfs.get("size", e.get("size"))
        print(f"  - {e['path']}  ({e['_size']:,} bytes)")
    return base, matched


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _already_ok(dest: Path, size: int, sha256: str | None) -> bool:
    if not dest.is_file() or dest.stat().st_size != size:
        return False
    if sha256 and _sha256_of(dest).lower() != sha256.lower():
        return False
    return True


def _download_via_hub(name: str, dest: Path) -> Path:
    """用 huggingface_hub 下载（自动处理 LFS/Xet 重定向）。"""
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    return Path(hf_hub_download(REPO_ID, name, local_dir=str(HERE)))


def _download_via_urllib(base: str, name: str, dest: Path, size: int) -> Path:
    """纯 urllib 后备下载方案。"""
    url = f"{base}/{REPO_ID}/resolve/main/{name}?download=true"
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    got = 0
    with _open(url) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(CHUNK)
            if not chunk:
                break
            out.write(chunk)
            got += len(chunk)
    if got != size:
        raise RuntimeError(f"大小不符: 期望 {size}, 实际 {got}")
    tmp.replace(dest)
    return dest


def download_one(base: str, entry: dict) -> Path:
    name = entry["path"]
    dest = HERE / name
    size, sha256 = entry["_size"], entry["_sha256"]

    if _already_ok(dest, size, sha256):
        print(f"  已存在且校验通过，跳过: {name}")
        return dest

    for attempt in range(1, RETRIES + 1):
        print(f"  下载 {name} ({size / 1024 / 1024:.2f} MiB) [{attempt}/{RETRIES}] ...")
        try:
            if hf_hub_download is not None:
                got = _download_via_hub(name, dest)
            else:
                got = _download_via_urllib(base, name, dest, size)
            if sha256 and _sha256_of(got).lower() != sha256.lower():
                got.unlink(missing_ok=True)
                raise RuntimeError("sha256 校验失败")
            print(f"  ✓ {name} 校验通过")
            return got
        except Exception as exc:  # noqa: BLE001
            print(f"  失败: {exc}")
            if attempt == RETRIES:
                dest.unlink(missing_ok=True)
                raise
            time.sleep(2 * attempt)
    raise RuntimeError("不应到达此处")  # pragma: no cover


def run_git(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["git", *args]
    print("  $ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=HERE, check=check, text=True,
                          capture_output=True, encoding="utf-8", errors="replace")


def git_lfs_track_and_commit(files: list[Path]) -> None:
    print("[3/3] Git LFS 跟踪并提交 ...")
    run_git(["lfs", "track", "*.pt"])
    run_git(["add", ".gitattributes", *[p.name for p in files]])

    # 若还未配置提交身份，设置一个仅对本仓库生效的默认值，保证 commit 成功
    for key, value in (("user.name", "yolo26n-downloader"),
                       ("user.email", "yolo26n-downloader@localhost")):
        cp = run_git(["config", key], check=False)
        if not cp.stdout.strip():
            run_git(["config", "--local", key, value])

    cp = run_git(["commit", "-m", "Add YOLO26n weights (Git LFS)"], check=False)
    if cp.returncode != 0:
        print(cp.stdout, end="")
        print(cp.stderr, end="")
        raise RuntimeError("git commit 失败（若只是没有改动，文件可能已提交过）")
    print(cp.stdout.strip() or "  提交完成")
    print("  工作区状态:")
    status = run_git(["status", "--short"], check=False)
    print(status.stdout.strip() or "  (clean)")


def main() -> int:
    _, entries = list_files()
    print(f"\n[2/3] 下载到: {HERE}")
    files = [download_one(HF_ENDPOINT, e) for e in entries]
    print()
    git_lfs_track_and_commit(files)
    print("\n完成。已下载文件:")
    for p in files:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"\n错误: {exc}", file=sys.stderr)
        sys.exit(1)
