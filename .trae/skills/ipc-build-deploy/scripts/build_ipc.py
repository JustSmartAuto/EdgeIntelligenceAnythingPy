# -*- coding: utf-8 -*-
"""在工控机执行 build.py（默认 --kill）并报告编译结果（Python 3 版）。

用法示例：
    python build_ipc.py                 # 默认 --kill
    python build_ipc.py --no-kill       # 保留运行中的进程
    python build_ipc.py --what-if       # 只打印将要执行的命令
    python build_ipc.py --timeout-sec 300 --tail-lines 40

实现要点：
    * 远端先生成 ASCII 的 run_build.bat（cd 到仓库 → python build.py ... > 日志），
      再同步执行并读取 $LASTEXITCODE，得到真实退出码。
    * 远端日志按原始字节取回，本地按 UTF-8 → GBK 解码，中文不再乱码。
    * 判定通过：退出码 0 且 error CS = 0 且 Build FAILED = 0。
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time

from ipc_client import (
    DEFAULT_REMOTE_REPO,
    DEFAULT_URL,
    REMOTE_SYNC_DIR,
    IpcClient,
    IpcError,
    b64,
    decode_bytes,
    norm_sep,
    setup_console,
)

LOG_PATH = REMOTE_SYNC_DIR + r"\build_out.txt"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="在工控机执行 build.py 并报告结果",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="工控机 HTTP Shell 地址")
    parser.add_argument("--remote-repo", default=DEFAULT_REMOTE_REPO, help="工控机仓库根")
    parser.add_argument("--no-kill", action="store_true", help="不终止运行中的 App，直接编译")
    parser.add_argument("--timeout-sec", type=int, default=240, help="等待编译完成的最长秒数")
    parser.add_argument("--tail-lines", type=int, default=30, help="显示的日志尾部行数")
    parser.add_argument("--what-if", action="store_true", help="只打印将要执行的命令")
    return parser.parse_args(argv)


def build_command(remote_repo: str, kill: bool) -> str:
    extra = " --kill" if kill else ""
    return (
        "$ErrorActionPreference='Stop'\n"
        "$repo=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('%s'))\n"
        "$sync='%s'\n"
        "$log=Join-Path $sync 'build_out.txt'\n"
        "$bat=Join-Path $sync 'run_build.bat'\n"
        "New-Item -ItemType Directory -Force -Path $sync | Out-Null\n"
        "$lines=@('@echo off',('cd /d \"' + $repo + '\"'),"
        "('python build.py%s > \"' + $log + '\" 2>&1'),'exit /b %%ERRORLEVEL%%')\n"
        "Set-Content -LiteralPath $bat -Value $lines -Encoding ASCII\n"
        "& $bat\n"
        "Write-Output ('BUILD_EXIT=' + $LASTEXITCODE)\n"
        % (b64(remote_repo), REMOTE_SYNC_DIR, extra)
    )


def read_tail(client: IpcClient, path: str, keep_bytes: int = 12000) -> str:
    cmd = (
        "$p='%s'\n"
        "$out=''\n"
        "if (Test-Path -LiteralPath $p) {\n"
        "  $b=[IO.File]::ReadAllBytes($p)\n"
        "  if ($b.Length -gt 0) {\n"
        "    $start=[Math]::Max(0, $b.Length - %d)\n"
        "    $seg=New-Object byte[] ($b.Length - $start)\n"
        "    [Array]::Copy($b, $start, $seg, 0, $seg.Length)\n"
        "    $out=[Convert]::ToBase64String($seg)\n"
        "  }\n"
        "}\n"
        "Write-Output ('TAIL64=' + $out)\n" % (path, keep_bytes)
    )
    out = client.run(cmd, 60).get("stdout") or ""
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("TAIL64="):
            payload = line[len("TAIL64=") :]
            return decode_bytes(base64.b64decode(payload)) if payload else ""
    return ""


def read_counts(client: IpcClient, log_path: str) -> dict:
    cmd = (
        "$log='%s'\n"
        "$cs=(Select-String -LiteralPath $log -Pattern 'error CS' -SimpleMatch -ErrorAction SilentlyContinue).Count\n"
        "$msb=(Select-String -LiteralPath $log -Pattern 'error MSB' -SimpleMatch -ErrorAction SilentlyContinue).Count\n"
        "$fail=(Select-String -LiteralPath $log -Pattern 'Build FAILED' -SimpleMatch -ErrorAction SilentlyContinue).Count\n"
        "$warn=(Select-String -LiteralPath $log -Pattern 'warning ' -SimpleMatch -ErrorAction SilentlyContinue).Count\n"
        "$size=0\n"
        "if (Test-Path -LiteralPath $log) { $size=(Get-Item -LiteralPath $log).Length }\n"
        "Write-Output ('RESULT errorCS=' + $cs + ' errorMSB=' + $msb + ' buildFailed=' + $fail +"
        " ' warnings=' + $warn + ' logBytes=' + $size)\n" % log_path
    )
    out = client.run(cmd, 60, check=False).get("stdout") or ""
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("RESULT "):
            data = {}
            for token in line[len("RESULT ") :].split():
                if "=" in token:
                    key, value = token.split("=", 1)
                    data[key] = int(value) if value.lstrip("-").isdigit() else value
            return data
    return {}


def tail_lines(text: str, count: int) -> str:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines[-count:]) if count > 0 else "\n".join(lines)


def main(argv=None) -> int:
    setup_console()
    args = parse_args(argv)

    kill = not args.no_kill
    log_path = norm_sep(LOG_PATH)
    print("[build] url        = %s" % args.url)
    print("[build] remoteRepo = %s" % args.remote_repo)
    print("[build] kill       = %s" % kill)

    if args.what_if:
        print(
            "[build] WhatIf：将在 %s 执行 python build.py%s"
            % (args.remote_repo, " --kill" if kill else "")
        )
        return 0

    client = IpcClient(args.url)
    try:
        client.health()
    except IpcError as exc:
        print("[build] %s" % exc)
        return 1

    print("[build] 开始编译（最长等待 %ds）..." % args.timeout_sec)
    started = time.time()
    try:
        result = client.run(build_command(args.remote_repo, kill), args.timeout_sec)
    except IpcError as exc:
        print("[build] %s" % exc)
        tail = read_tail(client, log_path)
        if tail.strip():
            print("--- 日志尾部 ---")
            print(tail_lines(tail, args.tail_lines))
        return 1
    elapsed = time.time() - started

    exit_code = None
    for line in (result.get("stdout") or "").splitlines():
        line = line.strip()
        if line.startswith("BUILD_EXIT="):
            value = line[len("BUILD_EXIT=") :].strip()
            if value.lstrip("-").isdigit():
                exit_code = int(value)

    counts = read_counts(client, log_path)
    if counts:
        print(
            "[build] 退出码=%s  errorCS=%s  errorMSB=%s  buildFailed=%s  warnings=%s  用时=%.1fs"
            % (
                exit_code,
                counts.get("errorCS"),
                counts.get("errorMSB"),
                counts.get("buildFailed"),
                counts.get("warnings"),
                elapsed,
            )
        )

    if args.tail_lines > 0:
        tail = read_tail(client, log_path)
        if tail.strip():
            print("--- 日志尾部 ---")
            print(tail_lines(tail, args.tail_lines))

    passed = exit_code == 0
    if counts:
        passed = (
            passed
            and int(counts.get("errorCS") or 0) == 0
            and int(counts.get("buildFailed") or 0) == 0
        )

    if passed:
        print("[build] BUILD_SUCCESS")
        return 0
    print("[build] BUILD_FAILED (exit=%s)" % exit_code)
    return 1


if __name__ == "__main__":
    sys.exit(main())
