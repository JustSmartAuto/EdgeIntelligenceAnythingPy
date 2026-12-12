#!/usr/bin/env python3
"""把 demo/model 下的颜色分类模型导入工作台，并启用 test-cnn Space。"""

from __future__ import annotations

import argparse
import base64
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="导入并启用 test-cnn 演示 Space")
    parser.add_argument("--service", default="http://127.0.0.1:19191")
    parser.add_argument("--id", default="test-cnn")
    parser.add_argument("--name", default="test-cnn 颜色分类")
    args = parser.parse_args()

    for name in ("model.json", "weights.bin", "train_config.json"):
        if not (MODEL / name).is_file():
            raise SystemExit(f"缺少模型文件：{MODEL / name}")

    spaces = get(args.service.rstrip("/") + "/api/spaces").get("spaces") or []
    existing = next((item for item in spaces if item.get("id") == args.id), None)
    if existing:
        print(f"Space {args.id} 已存在，状态：{existing.get('state')}，直接启用。")
    else:
        train_config = json.loads((MODEL / "train_config.json").read_text(encoding="utf-8"))
        payload = {
            "id": args.id,
            "name": args.name,
            "task": "classify",
            "arch": "cnn",
            "inputSize": int(train_config["config"].get("inputSize") or 64),
            "classes": train_config["config"].get("classes") or ["红", "绿", "蓝"],
            "modelJsonBase64": base64.b64encode((MODEL / "model.json").read_bytes()).decode("ascii"),
            "weightsBase64": base64.b64encode((MODEL / "weights.bin").read_bytes()).decode("ascii"),
            "trainConfig": train_config,
            "enabled": False,
        }
        result = post(args.service.rstrip("/") + "/api/spaces/import", payload)
        print(f"已导入 Space：{result['space']['id']}")

    result = post(args.service.rstrip("/") + f"/api/spaces/{args.id}/enable", {"enabled": True})
    space = result["space"]
    print(f"Space 状态：{space['state']}，主题：{space['topics']}")


if __name__ == "__main__":
    main()
