# -*- coding: utf-8 -*-
"""增量同步改动文件到工控机（SHA256 校验，Python 3 版）。

用法示例：
    python sync_changed_files.py --files JustSmart.App/MainWindow.xaml JustSmart.App/JustSmart.App.csproj
    python sync_changed_files.py --files-file changed.txt --what-if
    python sync_changed_files.py --files "docs/结果汇总逻辑脚本化实施方案.md"

行为：
    1. 本地/远端逐个文件算 SHA256，只上传有差异或远端缺失的文件
    2. 上传前在远端批量创建父目录（上传接口不会自动建目录）
    3. 上传后回读远端哈希校验，全部一致才算成功
    退出码：0 成功（含“无需上传”），1 失败。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ipc_client import (
    DEFAULT_REMOTE_REPO,
    DEFAULT_URL,
    IpcClient,
    IpcError,
    default_local_repo,
    norm_sep,
    setup_console,
    sha256_file,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="增量同步改动文件到工控机（SHA256 校验）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--files", nargs="+", default=[], help="仓库相对路径列表（可用正斜杠）")
    parser.add_argument(
        "--files-file",
        default="",
        help="从文本文件读取路径列表（每行一个，# 开头为注释）",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="工控机 HTTP Shell 地址")
    parser.add_argument("--local-repo", default="", help="本地仓库根（默认自动探测）")
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO, help="工控机仓库根")
    parser.add_argument("--what-if", action="store_true", help="只报告差异，不上传")
    parser.add_argument("--force", action="store_true", help="忽略哈希，全部重传")
    return parser.parse_args(argv)


def collect_files(args) -> list[str]:
    files = [f.strip() for f in args.files if f.strip()]
    if args.files_file:
        text = Path(args.files_file).read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                files.append(line)
    out, seen = [], set()
    for f in files:
        rel = f.replace("\\", "/").lstrip("/")
        if rel not in seen:
            seen.add(rel)
            out.append(rel)
    return out


def main(argv=None) -> int:
    setup_console()
    args = parse_args(argv)

    files = collect_files(args)
    if not files:
        print("[sync] 没有指定文件（--files / --files-file）")
        return 2

    local_repo = Path(args.local_repo) if args.local_repo else default_local_repo()
    if not (local_repo / ".git").exists():
        print("[sync] 本地仓库无效（缺 .git）：%s" % local_repo)
        return 2

    print("[sync] localRepo  = %s" % local_repo)
    print("[sync] remoteRepo = %s" % args.remote_repo)
    print("[sync] url        = %s" % args.url)
    print("[sync] files      = %d" % len(files))

    client = IpcClient(args.url)
    try:
        client.health()
    except IpcError as exc:
        print("[sync] %s" % exc)
        return 1

    # 1) 本地哈希
    local_hash: dict[str, str | None] = {}
    for rel in files:
        path = local_repo / rel.replace("/", "\\")
        if path.is_file():
            local_hash[rel] = sha256_file(path)
        else:
            local_hash[rel] = None
            print("  [LOCAL_MISSING] %s" % rel)

    # 2) 远端哈希
    try:
        remote_hash = client.remote_hashes(args.remote_repo, files)
    except IpcError as exc:
        print("[sync] 读取远端哈希失败：%s" % exc)
        return 1

    # 3) 差异
    to_upload = []
    for rel in files:
        lh = local_hash.get(rel)
        if not lh:
            continue
        rh = remote_hash.get(rel)
        if args.force or lh != rh:
            print("  [DIFF] %s  local=%s remote=%s" % (rel, lh[:12], (rh or "MISSING")[:12]))
            to_upload.append(rel)
        else:
            print("  [OK] %s" % rel)

    if not to_upload:
        print("[sync] 远端与本地一致，无需上传。")
        return 0
    if args.what_if:
        print("[sync] WhatIf：将上传 %d 个文件（未做任何修改）。" % len(to_upload))
        return 0

    # 4) 建父目录
    parents = []
    for rel in to_upload:
        parent = str(Path(norm_sep(rel)).parent)
        if parent and parent != ".":
            parents.append(str(Path(args.remote_repo) / parent))
    try:
        made = client.ensure_dirs(parents)
        print("[sync] 远端目录检查完成（新建 %d 个）" % made)
    except IpcError as exc:
        print("[sync] 创建远端目录失败：%s" % exc)
        return 1

    # 5) 上传
    failed = []
    for rel in to_upload:
        src = local_repo / rel.replace("/", "\\")
        dest = str(Path(args.remote_repo) / norm_sep(rel))
        try:
            client.upload(src, dest)
            print("  [UPLOAD] %s -> %s" % (rel, dest))
        except (IpcError, OSError) as exc:
            print("  [UPLOAD_FAIL] %s : %s" % (rel, exc))
            failed.append(rel)

    # 6) 回读校验
    verify_failed = []
    try:
        remote_after = client.remote_hashes(args.remote_repo, to_upload)
    except IpcError as exc:
        print("[sync] 回读远端哈希失败：%s" % exc)
        return 1

    for rel in to_upload:
        if rel in failed:
            continue
        lh = local_hash[rel]
        rh = remote_after.get(rel)
        if lh == rh:
            print("  [VERIFIED] %s" % rel)
        else:
            print("  [VERIFY_FAIL] %s local=%s remote=%s" % (rel, lh, rh or "MISSING"))
            verify_failed.append(rel)

    if failed or verify_failed:
        print("[sync] 失败：upload_failed=%d verify_fail=%d" % (len(failed), len(verify_failed)))
        return 1

    print("[sync] 全部 %d 个文件已上传并校验通过。" % len(to_upload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
