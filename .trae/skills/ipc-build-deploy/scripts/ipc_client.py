# -*- coding: utf-8 -*-
"""与工控机 HTTP Shell (http://192.168.1.99:10022) 交互的公共客户端。

Python 3 全程 UTF-8，中文路径/中文日志不再受 PowerShell 5.1 GBK 编码问题影响。
所有远端路径字面量都以 base64(UTF-8) 传给 PowerShell，避免引号与编码转义的坑。

对外接口：
    IpcClient(url).health()                      -> dict
    IpcClient(url).run(cmd, timeout)             -> dict(stdout/stderr/exit_code)
    IpcClient(url).ensure_dirs([r"D:\\a\\b"])    -> dict
    IpcClient(url).upload(local, remote)         -> dict
    IpcClient(url).remote_hashes(root, rels)     -> {rel: "HASH" | None}
"""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

DEFAULT_URL = "http://192.168.1.99:10022"
DEFAULT_REMOTE_REPO = r"D:\JustSmartAuto\SeatBeltInspection_2611161012"
REMOTE_SYNC_DIR = r"D:\JustSmartAuto\_sync"
DEFAULT_BRANCH_DIR = "SeatBeltInspection_2611161017"


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def setup_console() -> None:
    """避免控制台编码不支持时 print 直接抛异常。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def norm_sep(path) -> str:
    return str(path).replace("/", "\\")


def b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def decode_bytes(raw: bytes) -> str:
    """远端日志可能是 UTF-8 也可能是本地代码页(GBK)，依次尝试。"""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def workspace_dir() -> Path:
    # <workspace>/.trae/skills/ipc-build-deploy/scripts/ipc_client.py
    # parents: [0]=scripts [1]=ipc-build-deploy [2]=skills [3]=.trae [4]=<workspace>
    return Path(__file__).resolve().parents[4]


def default_local_repo() -> Path:
    workspace = workspace_dir()
    codebase = workspace / "CodeBase"
    if codebase.is_dir():
        candidates = [
            p for p in codebase.glob("SeatBeltInspection_*") if (p / ".git").exists()
        ]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return candidates[0]
        return codebase / DEFAULT_BRANCH_DIR
    # 技能放在仓库内的 .trae/skills 下时，workspace 本身就是 git 仓库
    if (workspace / ".git").exists():
        return workspace
    return codebase / DEFAULT_BRANCH_DIR


class IpcError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# 客户端
# --------------------------------------------------------------------------- #
class IpcClient:
    def __init__(self, url: str = DEFAULT_URL, http_timeout: int = 60) -> None:
        base = (url or DEFAULT_URL).strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = "http://" + base
        self.base = base
        self.http_timeout = http_timeout

    # -- HTTP ------------------------------------------------------------- #
    def _request(self, path: str, data: bytes, content_type: str, timeout: float):
        req = urllib.request.Request(
            self.base + path, data=data, headers={"Content-Type": content_type}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise IpcError("HTTP %s %s: %s" % (exc.code, path, body[:400])) from exc
        except urllib.error.URLError as exc:
            raise IpcError("无法连接 %s: %s" % (self.base, exc.reason)) from exc

    def health(self) -> dict:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=8) as resp:
                info = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise IpcError("健康检查失败 %s/health: %s" % (self.base, exc)) from exc
        if info.get("status") not in ("running", "ok"):
            raise IpcError("工控机 HTTP Shell 未运行: %s" % json.dumps(info, ensure_ascii=False))
        return info

    # -- 远端 PowerShell --------------------------------------------------- #
    def run(self, command: str, timeout: int = 30, check: bool = True) -> dict:
        payload = json.dumps({"command": command, "timeout": timeout}).encode("utf-8")
        _, raw = self._request(
            "/exec", payload, "application/json; charset=utf-8", timeout + 30
        )
        result = json.loads(raw.decode("utf-8"))
        if result.get("status") != "success":
            raise IpcError("远端执行失败: %s" % json.dumps(result, ensure_ascii=False)[:500])
        if result.get("timeout"):
            raise IpcError("远端命令超时(%ss): %s" % (timeout, command[:200]))
        if check and result.get("exit_code"):
            raise IpcError(
                "远端命令退出码 %s: %s\n%s"
                % (result.get("exit_code"), command[:200], (result.get("stderr") or "")[:500])
            )
        return result

    def ensure_dirs(self, dirs) -> int:
        """批量创建远端目录（上传接口不会自动建父目录）。"""
        unique = []
        seen = set()
        for d in dirs:
            d = norm_sep(d)
            if d and d not in seen:
                seen.add(d)
                unique.append(d)
        if not unique:
            return 0
        encoded = ",".join("'%s'" % b64(d) for d in unique)
        cmd = (
            "$ErrorActionPreference='Stop'\n"
            "$made=0\n"
            "foreach($b in @(%s)){\n"
            "  $p=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b))\n"
            "  if(-not (Test-Path -LiteralPath $p)){ New-Item -ItemType Directory -Force -Path $p | Out-Null; $made++ }\n"
            "}\n"
            "Write-Output ('MADE=' + $made)\n" % encoded
        )
        out = self.run(cmd, 90).get("stdout") or ""
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("MADE="):
                return int(line[5:] or 0)
        return 0

    def upload(self, local_path, remote_path, retries: int = 2) -> dict:
        local_path = Path(local_path)
        remote_path = norm_sep(remote_path)
        with open(local_path, "rb") as fh:
            content = fh.read()

        last_err = None
        for attempt in range(retries + 1):
            boundary = "----ipc" + uuid.uuid4().hex
            safe_name = "up_" + uuid.uuid4().hex + local_path.suffix
            head = (
                '--%s\r\nContent-Disposition: form-data; name="file"; filename="%s"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n" % (boundary, safe_name)
            ).encode("utf-8")
            tail = (
                '\r\n--%s\r\nContent-Disposition: form-data; name="path"\r\n\r\n%s\r\n'
                "--%s--\r\n" % (boundary, remote_path, boundary)
            ).encode("utf-8")
            body = head + content + tail
            try:
                _, raw = self._request(
                    "/rfb/file/upload",
                    body,
                    "multipart/form-data; boundary=" + boundary,
                    180,
                )
                info = json.loads(raw.decode("utf-8", "replace"))
                if info.get("status") != "success":
                    raise IpcError("上传被拒绝: %s" % json.dumps(info, ensure_ascii=False)[:300])
                saved = info.get("saved_as") or ""
                if saved and norm_sep(saved).lower() != remote_path.lower():
                    raise IpcError(
                        "上传落点异常: 期望 %s，实际 %s（检查远端父目录是否存在）" % (remote_path, saved)
                    )
                return info
            except IpcError as exc:
                last_err = exc
                if "HTTP 500" in str(exc):
                    break  # 父目录不存在等确定性错误，重试无意义
                if attempt < retries:
                    time.sleep(1.0)
        raise last_err  # type: ignore[misc]

    def remote_hashes(self, remote_root, rel_paths, batch: int = 100) -> dict:
        """返回 {rel_path: SHA256大写 | None}，None 表示远端不存在。"""
        root = norm_sep(remote_root)
        rels = [str(r).replace("\\", "/") for r in rel_paths]
        result = {}
        for start in range(0, len(rels), batch):
            chunk = rels[start : start + batch]
            encoded = ",".join("'%s'" % b64(r) for r in chunk)
            cmd = (
                "$ErrorActionPreference='Stop'\n"
                "$root=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('%s'))\n"
                "$rels=@(%s)\n"
                "for($i=0;$i -lt $rels.Count;$i++){\n"
                "  $rel=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($rels[$i]))\n"
                "  $p=Join-Path $root ($rel -replace '/','\\')\n"
                "  if(Test-Path -LiteralPath $p){ Write-Output ($i.ToString()+'|'+(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash) }\n"
                "  else { Write-Output ($i.ToString()+'|MISSING') }\n"
                "}\n" % (b64(root), encoded)
            )
            out = self.run(cmd, 120).get("stdout") or ""
            for line in out.splitlines():
                line = line.strip()
                if "|" not in line:
                    continue
                idx_text, value = line.split("|", 1)
                try:
                    idx = int(idx_text)
                except ValueError:
                    continue
                if 0 <= idx < len(chunk):
                    result[chunk[idx]] = None if value == "MISSING" else value.upper()
        return result
