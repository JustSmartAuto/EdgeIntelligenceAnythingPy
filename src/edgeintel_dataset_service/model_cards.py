"""模型卡片（Model Card）：结构化描述每个推理 Space 的特性、用法与限制。

参考 HuggingFace Model Card 规范并做工业视觉场景裁剪。卡片以独立文件
``data/spaces/{space_id}/model_card.json`` 与 ``space.json`` 平级存放，避免
与运行时配置互相覆盖（``_write_space_json`` 只写固定字段）。

字段分三层：
- 自动推导：发布时从 ``train_config.json`` + ``space.json`` 生成，PUT 时始终重算；
- 半自动（架构预设）：按 ``task + arch`` 套用模板，允许人工覆盖；
- 人工填写：描述、标签、用途、风险等，只有这部分能被 PUT 修改。
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from .app_log import log_warning
from .paths import writable_data_dir

SCHEMA_VERSION = 1

_SPACE_ID_RE = re.compile(r"^[a-z0-9_-]+$")

# 各任务的主指标在 history 中的候选字段名（TrainingWeb 与旧导出格式并存）
_PRIMARY_METRIC_FIELDS: dict[str, tuple[str, list[str]]] = {
    "classify": ("valAcc", ["valAcc", "valAccuracy"]),
    "locate": ("mAP50", ["mAP50", "valMAP50"]),
    "segment": ("dice", ["dice", "valDice"]),
}

# 后端 Space 推理当前只放行 classify + cnn（见 spaces.py 的 _load_model_locked）
_DEPLOY_SUPPORTED = {("classify", "cnn")}


def _now_text() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _tagline(template: str, **values: Any) -> str:
    try:
        return template.format(**values)
    except Exception:  # noqa: BLE001
        return template


# ------------- 架构特性预设 -------------

ARCH_PRESETS: dict[tuple[str, str], dict[str, Any]] = {
    ("classify", "cnn"): {
        "type": "classify-cnn",
        "features": ["4 层 Conv2d + BN + MaxPool", "全局平均池化", "Softmax 输出"],
        "strengths": ["体积极小（<100KB）", "推理极快（<5ms）", "从零训练无需预训练权重"],
        "limitations": ["仅支持单标签分类", "对旋转/光照敏感"],
        "backend": "NumPy / TFJS LayersModel",
        "tagline": "轻量 CNN 分类，{inputSize}×{inputSize}，识别 {n} 类",
        "knownIssues": [],
    },
    ("classify", "vit"): {
        "type": "classify-vit",
        "features": ["Patch Embedding", "多头自注意力", "MLP 分类头"],
        "strengths": ["全局感受野", "对整体结构敏感", "适合较大输入分辨率"],
        "limitations": ["参数量大", "需更多训练数据", "训练与推理较慢"],
        "backend": "TFJS LayersModel",
        "tagline": "ViT 图像分类，patch {patchSize}，识别 {n} 类",
        "knownIssues": ["后端 Space 推理暂不支持 ViT，仅可在 TrainingWeb 内推理"],
    },
    ("locate", "grid"): {
        "type": "locate-grid",
        "features": ["7×7 网格回归", "单框置信度 + 坐标回归"],
        "strengths": ["结构简单训练快", "单图单目标定位稳定"],
        "limitations": ["精度有限", "密集/多目标场景效果差"],
        "backend": "TFJS LayersModel",
        "tagline": "网格回归定位，{inputSize}×{inputSize}，grid 7",
        "knownIssues": ["后端 Space 推理暂不支持目标定位，仅可在 TrainingWeb 内推理"],
    },
    ("locate", "nanodet"): {
        "type": "locate-nanodet",
        "features": ["NanoDet-Plus anchor-free 检测头", "动态标签分配", "EMA 权重"],
        "strengths": ["支持多目标检测", "anchor-free 无需调框", "模型轻量"],
        "limitations": ["训练较慢", "小目标召回有限"],
        "backend": "TFJS LayersModel",
        "tagline": "NanoDet-Plus 目标检测，{inputSize}×{inputSize}，{n} 类",
        "knownIssues": ["后端 Space 推理暂不支持 NanoDet，仅可在 TrainingWeb 内推理"],
    },
    ("segment", "unet"): {
        "type": "segment-unet",
        "features": ["U-Net-lite 编解码结构", "跳跃连接", "逐像素 Sigmoid 输出"],
        "strengths": ["像素级分割", "结构简单易训练"],
        "limitations": ["仅单通道前景", "小目标与细边界效果差"],
        "backend": "TFJS LayersModel",
        "tagline": "U-Net-lite 语义分割，{inputSize}×{inputSize}",
        "knownIssues": ["后端 Space 推理暂不支持语义分割，仅可在 TrainingWeb 内推理"],
    },
    ("segment", "nanosam"): {
        "type": "segment-nanosam",
        "features": ["TinyViT 图像编码器", "提示编码器（点/框）", "掩码解码器"],
        "strengths": ["零样本提示分割", "点选或画框即可出掩码", "内置 37MB 权重"],
        "limitations": ["需要人工提示", "非训练产出", "模型体积大"],
        "backend": "TFJS（内置权重）",
        "tagline": "NanoSAM 提示分割，点击/画框生成掩码",
        "knownIssues": ["NanoSAM 为零样本提示分割工具，非训练产出，不支持作为 Space 部署"],
    },
}


def _preset(task: str, arch: str) -> dict[str, Any]:
    return ARCH_PRESETS.get((task, arch)) or {
        "type": f"{task}-{arch}",
        "features": [],
        "strengths": [],
        "limitations": [],
        "backend": "TFJS LayersModel",
        "tagline": "{task} 模型，{inputSize}×{inputSize}",
        "knownIssues": [],
    }


def _metric_of(record: Any, fields: list[str]) -> float | None:
    if not isinstance(record, dict):
        return None
    for key in fields:
        value = record.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


class ModelCardManager:
    def __init__(self, root: Path | None = None):
        self.root = (root or (writable_data_dir() / "spaces")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------- 路径 -------------

    def _checked_id(self, space_id: Any) -> str:
        text = str(space_id or "").strip()
        if not text or not _SPACE_ID_RE.match(text):
            raise ValueError(f"非法的 Space ID：{space_id!r}")
        return text

    def card_path(self, space_id: str) -> Path:
        safe = self._checked_id(space_id)
        target = (self.root / safe).resolve()
        try:
            target.relative_to(self.root.resolve())
        except ValueError as exc:
            raise ValueError(f"非法的 Space ID：{space_id!r}") from exc
        return target / "model_card.json"

    # ------------- 读写 -------------

    def exists(self, space_id: str) -> bool:
        try:
            return self.card_path(space_id).is_file()
        except ValueError:
            return False

    def get(self, space_id: str) -> dict[str, Any] | None:
        with self._lock:
            path = self.card_path(space_id)
            if not path.is_file():
                return None
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception as exc:  # noqa: BLE001
                log_warning(f"模型卡片读取失败：{space_id}：{exc}")
            return None

    def save(self, space_id: str, card: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            path = self.card_path(space_id)
            payload = copy.deepcopy(card or {})
            payload["schemaVersion"] = SCHEMA_VERSION
            payload["spaceId"] = self._checked_id(space_id)
            payload["identity"] = payload.get("identity") or {}
            payload["identity"]["updatedAt"] = _now_text()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
            return payload

    def delete(self, space_id: str) -> None:
        with self._lock:
            path = self.card_path(space_id)
            try:
                path.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                log_warning(f"模型卡片删除失败：{space_id}：{exc}")

    # ------------- 自动生成 -------------

    def generate_from_space(self, space: Any, train_config: dict[str, Any] | None) -> dict[str, Any]:
        """按 Space + train_config 推导初始卡片；人工字段留空待补。"""
        task = str(getattr(space, "task", "") or "classify").lower()
        arch = str(getattr(space, "arch", "") or "cnn").lower()
        input_size = int(getattr(space, "input_size", 0) or 0)
        classes = [str(item) for item in (getattr(space, "classes", None) or [])]
        class_count = len(classes)
        topics = [str(t) for t in (getattr(space, "topics", None) or [])]
        params_schema = list(getattr(space, "params_schema", None) or [])
        params = dict(getattr(space, "params", None) or {})

        preset = _preset(task, arch)
        metric_key, metric_fields = _PRIMARY_METRIC_FIELDS.get(task, ("valAcc", ["valAcc", "valAccuracy"]))

        bundle = train_config if isinstance(train_config, dict) else {}
        config = bundle.get("config") if isinstance(bundle.get("config"), dict) else {}
        history = bundle.get("history") if isinstance(bundle.get("history"), list) else []
        history = [rec for rec in history if isinstance(rec, dict)]

        values: list[float] = []
        for rec in history:
            value = _metric_of(rec, metric_fields)
            if value is not None:
                values.append(value)
        best_value = max(values) if values else None
        last_value = values[-1] if values else None

        # 体积
        size_bytes = None
        model_dir = getattr(space, "model_dir", None)
        if model_dir is not None:
            try:
                weights = Path(model_dir) / "weights.bin"
                if weights.is_file():
                    size_bytes = weights.stat().st_size
            except Exception:  # noqa: BLE001
                size_bytes = None

        tagline = _tagline(
            preset["tagline"],
            inputSize=input_size,
            n=class_count,
            patchSize=config.get("patchSize") or 8,
            task=task,
        )

        known_issues = list(preset.get("knownIssues") or [])
        if (task, arch) not in _DEPLOY_SUPPORTED:
            deploy_note = f"后端 Space 推理当前仅支持 classify + cnn，本模型（{task} + {arch}）不可直接部署"
            if deploy_note not in known_issues:
                known_issues.append(deploy_note)

        return {
            "schemaVersion": SCHEMA_VERSION,
            "spaceId": str(getattr(space, "id", "") or ""),
            "name": str(getattr(space, "name", "") or ""),
            "identity": {
                "task": task,
                "arch": arch,
                "inputSize": input_size,
                "classes": classes,
                "version": str(getattr(space, "model_version", "") or ""),
                "createdAt": str(config.get("createdAt") or getattr(space, "model_version", "") or ""),
                "updatedAt": _now_text(),
            },
            "summary": {
                "tagline": tagline,
                "description": "",
                "tags": [],
            },
            "intendedUse": {"primary": [], "outOfScope": []},
            "architecture": {
                "type": preset["type"],
                "features": list(preset["features"]),
                "strengths": list(preset["strengths"]),
                "limitations": list(preset["limitations"]),
                "backend": preset["backend"],
            },
            "training": {
                "dataset": {
                    "name": "",
                    "source": "用户导入",
                    "sampleCount": None,
                    "classCounts": {},
                    "split": "80% 训练 / 20% 验证（固定种子分层抽样）",
                    "preprocessing": (
                        f"resize 到 {input_size}×{input_size}，像素 /127.5 - 1（归一化到 [-1,1]）"
                        if input_size
                        else ""
                    ),
                },
                "config": {
                    "epochs": config.get("epochs"),
                    "batchSize": config.get("batch"),
                    "learningRate": config.get("lr"),
                    "optimizer": config.get("optimizer") or ("adam" if config else None),
                    "backend": config.get("backend"),
                    "patience": config.get("patience"),
                },
                "history": history,
            },
            "evaluation": {
                "primaryMetric": metric_key,
                "primaryValue": best_value,
                "metrics": {"best": best_value, "last": last_value},
                "confidenceThreshold": float(params.get("conf") or 0.0),
                "notes": "",
            },
            "usage": {
                "topics": topics,
                "requestExample": {"imageData": "<base64>", "imageHash": "可选"},
                "responseExample": self._response_example(task, str(getattr(space, "id", "") or ""), classes),
                "params": [
                    {
                        "key": str(item.get("key")),
                        "label": str(item.get("label") or item.get("key")),
                        "default": item.get("default"),
                        "range": [item.get("min"), item.get("max")],
                    }
                    for item in params_schema
                    if item.get("key")
                ],
            },
            "limitations": {
                "modelSizeBytes": size_bytes,
                "inferenceLatencyMs": None,
                "knownIssues": known_issues,
                "risks": [],
            },
            "custom": {},
        }

    @staticmethod
    def _response_example(task: str, space_id: str, classes: list[str]) -> dict[str, Any]:
        label = classes[0] if classes else ""
        flags: dict[str, Any] = {
            "task": task,
            "engine": "space",
            "space": space_id,
            "isResponse": True,
            "status": "ok",
            "shapeCount": 1 if task == "classify" else 0,
        }
        if task == "classify":
            flags["label"] = label
            flags["confidence"] = 0.99
            shapes = [{"label": label, "shapeType": "rectangle", "score": 0.99}]
        elif task == "locate":
            shapes = [{"label": label, "shapeType": "rectangle", "points": [[10, 10], [60, 10], [60, 60], [10, 60]], "score": 0.92}]
        else:
            shapes = [{"label": label, "shapeType": "polygon", "points": [[0, 0], [64, 0], [64, 64], [0, 64]], "score": 0.95}]
        return {"imageHash": "可选", "flags": flags, "shapes": shapes}

    # ------------- 人工字段合并 -------------

    @staticmethod
    def merge_user_fields(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
        """只接受人工/半自动字段，其余一律以 base（自动重算）为准。"""
        out = copy.deepcopy(base)
        patch = patch if isinstance(patch, dict) else {}

        summary = patch.get("summary") or {}
        if isinstance(summary.get("tagline"), str) and summary["tagline"].strip():
            out["summary"]["tagline"] = summary["tagline"].strip()
        if isinstance(summary.get("description"), str):
            out["summary"]["description"] = summary["description"]
        if isinstance(summary.get("tags"), list):
            out["summary"]["tags"] = [str(t).strip() for t in summary["tags"] if str(t).strip()]

        intended = patch.get("intendedUse") or {}
        if isinstance(intended.get("primary"), list):
            out["intendedUse"]["primary"] = [str(t) for t in intended["primary"] if str(t).strip()]
        if isinstance(intended.get("outOfScope"), list):
            out["intendedUse"]["outOfScope"] = [str(t) for t in intended["outOfScope"] if str(t).strip()]

        dataset = ((patch.get("training") or {}).get("dataset")) or {}
        for key in ("name", "source"):
            if isinstance(dataset.get(key), str):
                out["training"]["dataset"][key] = dataset[key]
        if isinstance(dataset.get("sampleCount"), (int, float)) and not isinstance(dataset.get("sampleCount"), bool):
            out["training"]["dataset"]["sampleCount"] = int(dataset["sampleCount"])
        if isinstance(dataset.get("classCounts"), dict):
            out["training"]["dataset"]["classCounts"] = {
                str(k): int(v) for k, v in dataset["classCounts"].items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }

        evaluation = patch.get("evaluation") or {}
        if isinstance(evaluation.get("notes"), str):
            out["evaluation"]["notes"] = evaluation["notes"]

        limitations = patch.get("limitations") or {}
        for key in ("risks", "knownIssues"):
            if isinstance(limitations.get(key), list):
                out["limitations"][key] = [str(t) for t in limitations[key] if str(t).strip()]

        architecture = patch.get("architecture") or {}
        for key in ("features", "strengths", "limitations"):
            if isinstance(architecture.get(key), list):
                out["architecture"][key] = [str(t) for t in architecture[key] if str(t).strip()]

        if isinstance(patch.get("custom"), dict):
            out["custom"] = patch["custom"]
        if isinstance(patch.get("name"), str) and patch["name"].strip():
            out["name"] = patch["name"].strip()
        return out

    # ------------- Markdown 导出 -------------

    def render_markdown(self, card: dict[str, Any]) -> str:
        card = card or {}
        identity = card.get("identity") or {}
        summary = card.get("summary") or {}
        intended = card.get("intendedUse") or {}
        architecture = card.get("architecture") or {}
        training = card.get("training") or {}
        dataset = training.get("dataset") or {}
        config = training.get("config") or {}
        evaluation = card.get("evaluation") or {}
        usage = card.get("usage") or {}
        limitations = card.get("limitations") or {}

        def bullets(items: Any, empty: str = "（未填写）") -> str:
            values = [str(item) for item in (items or []) if str(item).strip()]
            if not values:
                return f"- {empty}"
            return "\n".join(f"- {item}" for item in values)

        def cell(value: Any) -> str:
            if value is None or value == "":
                return "-"
            return str(value)

        lines: list[str] = []
        lines.append(f"# {cell(card.get('name'))}")
        lines.append("")
        if summary.get("tagline"):
            lines.append(f"> {summary['tagline']}")
            lines.append("")
        if summary.get("description"):
            lines.append(str(summary["description"]))
            lines.append("")
        tags = [str(t) for t in (summary.get("tags") or []) if str(t).strip()]
        if tags:
            lines.append(" ".join(f"`{t}`" for t in tags))
            lines.append("")

        lines.append("## 模型信息")
        lines.append("")
        lines.append("| 项目 | 值 |")
        lines.append("| --- | --- |")
        lines.append(f"| Space | {cell(card.get('spaceId'))} |")
        lines.append(f"| 任务 | {cell(identity.get('task'))} |")
        lines.append(f"| 架构 | {cell(identity.get('arch'))} |")
        lines.append(f"| 输入尺寸 | {cell(identity.get('inputSize'))} |")
        lines.append(f"| 类别 | {cell('、'.join(identity.get('classes') or []))} |")
        lines.append(f"| 版本 | {cell(identity.get('version'))} |")
        lines.append(f"| 模型体积 | {cell(limitations.get('modelSizeBytes'))} 字节 |")
        lines.append("")

        lines.append("## 适用场景")
        lines.append("")
        lines.append(bullets(intended.get("primary")))
        lines.append("")
        lines.append("**不适用场景**")
        lines.append("")
        lines.append(bullets(intended.get("outOfScope")))
        lines.append("")

        lines.append("## 架构特性")
        lines.append("")
        lines.append(f"类型：`{cell(architecture.get('type'))}` · 后端：`{cell(architecture.get('backend'))}`")
        lines.append("")
        lines.append("**结构**")
        lines.append("")
        lines.append(bullets(architecture.get("features")))
        lines.append("")
        lines.append("**优势**")
        lines.append("")
        lines.append(bullets(architecture.get("strengths")))
        lines.append("")
        lines.append("**局限**")
        lines.append("")
        lines.append(bullets(architecture.get("limitations")))
        lines.append("")

        lines.append("## 训练信息")
        lines.append("")
        lines.append("| 项目 | 值 |")
        lines.append("| --- | --- |")
        lines.append(f"| 数据集 | {cell(dataset.get('name') or dataset.get('source'))} |")
        lines.append(f"| 样本数 | {cell(dataset.get('sampleCount'))} |")
        lines.append(f"| 划分 | {cell(dataset.get('split'))} |")
        lines.append(f"| 预处理 | {cell(dataset.get('preprocessing'))} |")
        lines.append(f"| epochs | {cell(config.get('epochs'))} |")
        lines.append(f"| batch | {cell(config.get('batchSize'))} |")
        lines.append(f"| 学习率 | {cell(config.get('learningRate'))} |")
        lines.append(f"| 优化器 | {cell(config.get('optimizer'))} |")
        lines.append(f"| 早停 patience | {cell(config.get('patience'))} |")
        lines.append("")

        lines.append("## 评估结果")
        lines.append("")
        lines.append(f"主指标 **{cell(evaluation.get('primaryMetric'))}** = {cell(evaluation.get('primaryValue'))}")
        lines.append("")
        metrics = evaluation.get("metrics") or {}
        if metrics:
            lines.append("| 指标 | 值 |")
            lines.append("| --- | --- |")
            for key, value in metrics.items():
                lines.append(f"| {cell(key)} | {cell(value)} |")
            lines.append("")
        if evaluation.get("notes"):
            lines.append(str(evaluation["notes"]))
            lines.append("")

        lines.append("## 使用方法")
        lines.append("")
        for topic in usage.get("topics") or []:
            lines.append(f"- 主题：`{topic}`")
        lines.append("")
        lines.append("请求示例：")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(usage.get("requestExample") or {}, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
        lines.append("响应示例：")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(usage.get("responseExample") or {}, ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")
        params = usage.get("params") or []
        if params:
            lines.append("| 参数 | 说明 | 默认值 | 范围 |")
            lines.append("| --- | --- | --- | --- |")
            for item in params:
                rng = item.get("range") or [None, None]
                lines.append(f"| {cell(item.get('key'))} | {cell(item.get('label'))} | {cell(item.get('default'))} | {cell(rng[0])} ~ {cell(rng[1])} |")
            lines.append("")

        lines.append("## 限制与风险")
        lines.append("")
        lines.append("**已知问题**")
        lines.append("")
        lines.append(bullets(limitations.get("knownIssues")))
        lines.append("")
        lines.append("**风险提示**")
        lines.append("")
        lines.append(bullets(limitations.get("risks")))
        lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    # ------------- 预设导出 -------------

    @staticmethod
    def presets() -> dict[str, dict[str, Any]]:
        return {f"{task}/{arch}": dict(value) for (task, arch), value in ARCH_PRESETS.items()}
