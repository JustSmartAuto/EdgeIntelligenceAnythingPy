"""TensorFlow.js LayersModel 的最小 NumPy 推理后端。

TrainingWeb 导出的是 ``model.json`` + ``weights.bin``。本模块只覆盖轻量 CNN
分类模型所需的常见层，使工作台在没有 TensorFlow 运行时的机器上也能直接加载
训练产物并完成推理。遇到未实现的层时会在加载阶段明确报错，而不是静默给出
错误结果。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class TfjsModelError(RuntimeError):
    """模型格式或层类型不受支持。"""


def _pair(value: Any, default: int) -> tuple[int, int]:
    if value is None:
        return default, default
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return int(value[0]), int(value[0])
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _same_padding(size: int, kernel: int, stride: int) -> tuple[int, int, int]:
    """返回 (out_size, pad_before, pad_after)，与 TensorFlow SAME 规则一致。"""
    out_size = (size + stride - 1) // stride
    total = max((out_size - 1) * stride + kernel - size, 0)
    before = total // 2
    return out_size, before, total - before


def _activation(x: np.ndarray, name: str | None) -> np.ndarray:
    key = str(name or "linear").lower()
    if key in {"linear", "none"}:
        return x
    if key == "relu":
        return np.maximum(x, 0.0)
    if key == "softmax":
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=-1, keepdims=True)
    if key == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    raise TfjsModelError(f"暂不支持的激活函数：{name}")


def _group_weights(specs: list[dict[str, Any]], raw: bytes) -> dict[str, dict[str, np.ndarray]]:
    groups: dict[str, dict[str, np.ndarray]] = {}
    offset = 0
    total_bytes = len(raw)
    for spec in specs:
        name = str(spec.get("name") or "")
        shape = [int(v) for v in (spec.get("shape") or [])]
        dtype = str(spec.get("dtype") or "float32").lower()
        if dtype not in {"float32", "float"}:
            raise TfjsModelError(f"暂不支持的权重类型：{name} ({dtype})")
        count = 1
        for size in shape:
            count *= size
        end = offset + count * 4
        if end > total_bytes:
            raise TfjsModelError(f"weights.bin 长度不足，读取 {name} 时越界")
        array = np.frombuffer(raw, dtype=np.float32, count=count, offset=offset).copy()
        offset = end
        prefix, _, suffix = name.partition("/")
        groups.setdefault(prefix, {})[suffix or "value"] = array.reshape(shape)
    if offset > total_bytes:
        raise TfjsModelError("weights.bin 与 weightsManifest 不匹配")
    return groups


class TfjsLayersModel:
    """加载并执行 TFJS Sequential LayersModel（推理模式）。"""

    def __init__(self, model_dir: Path | str):
        self.model_dir = Path(model_dir)
        self.layers: list[dict[str, Any]] = []
        self.weights: dict[str, dict[str, np.ndarray]] = {}
        self._load()

    def _load(self) -> None:
        model_path = self.model_dir / "model.json"
        weights_path = self.model_dir / "weights.bin"
        if not model_path.is_file():
            raise TfjsModelError(f"缺少 model.json：{model_path}")
        if not weights_path.is_file():
            raise TfjsModelError(f"缺少 weights.bin：{weights_path}")
        try:
            data = json.loads(model_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise TfjsModelError(f"model.json 解析失败：{exc}") from exc

        topology = data.get("modelTopology") or {}
        if not topology and isinstance(data.get("model_config"), dict):
            topology = {"class_name": "Sequential", "config": data["model_config"]}
        class_name = str(topology.get("class_name") or "")
        config = topology.get("config") or {}
        layers = config.get("layers")
        if class_name != "Sequential" or not isinstance(layers, list):
            raise TfjsModelError(
                f"当前 NumPy 运行时只支持 Sequential 模型，收到 {class_name or '未知类型'}"
            )

        specs: list[dict[str, Any]] = []
        for manifest in data.get("weightsManifest") or []:
            specs.extend(manifest.get("weights") or [])
        if not specs:
            raise TfjsModelError("model.json 中没有 weightsManifest")
        self.weights = _group_weights(specs, weights_path.read_bytes())

        unsupported = []
        for layer in layers:
            layer_class = str(layer.get("class_name") or "")
            if layer_class not in {
                "InputLayer", "Conv2D", "BatchNormalization", "MaxPooling2D",
                "GlobalAveragePooling2D", "Dropout", "Dense", "Flatten",
                "Activation", "ZeroPadding2D", "Rescaling", "ReLU", "Softmax",
                "LeakyReLU",
            }:
                unsupported.append(layer_class)
        if unsupported:
            raise TfjsModelError("暂不支持的层：" + "、".join(sorted(set(unsupported))))
        self.layers = layers

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim == 3:
            x = x[np.newaxis, ...]
        if x.ndim != 4:
            raise TfjsModelError(f"输入张量应为 4 维，收到 {x.shape}")
        for layer in self.layers:
            x = self._apply_layer(layer, x)
        return x

    def _apply_layer(self, layer: dict[str, Any], x: np.ndarray) -> np.ndarray:
        layer_class = str(layer.get("class_name") or "")
        cfg = layer.get("config") or {}
        name = str(cfg.get("name") or "")
        weights = self.weights.get(name, {})
        if layer_class == "InputLayer":
            return x
        if layer_class == "Conv2D":
            return self._conv2d(x, cfg, weights)
        if layer_class == "BatchNormalization":
            return self._batch_norm(x, cfg, weights)
        if layer_class == "MaxPooling2D":
            return self._max_pool(x, cfg)
        if layer_class == "GlobalAveragePooling2D":
            result = np.mean(x, axis=(1, 2), keepdims=bool(cfg.get("keepdims")))
            return result
        if layer_class == "Dropout":
            return x
        if layer_class == "Flatten":
            return x.reshape(x.shape[0], -1)
        if layer_class == "Dense":
            kernel = weights.get("kernel")
            if kernel is None:
                raise TfjsModelError(f"Dense 层缺少 kernel：{name}")
            out = x @ kernel
            bias = weights.get("bias")
            if bias is not None:
                out = out + bias
            return _activation(out, cfg.get("activation"))
        if layer_class == "Activation":
            return _activation(x, cfg.get("activation"))
        if layer_class == "ZeroPadding2D":
            top, bottom = _pair(cfg.get("padding"), 0)
            return np.pad(x, ((0, 0), (top, bottom), (top, bottom), (0, 0)))
        if layer_class == "Rescaling":
            return x * float(cfg.get("scale", 1.0)) + float(cfg.get("offset", 0.0))
        if layer_class == "ReLU":
            max_value = cfg.get("max_value")
            out = np.maximum(x, 0.0)
            if max_value is not None:
                out = np.minimum(out, float(max_value))
            return out
        if layer_class == "Softmax":
            return _activation(x, "softmax")
        if layer_class == "LeakyReLU":
            alpha = float(cfg.get("alpha", 0.3))
            return np.where(x >= 0, x, x * alpha)
        raise TfjsModelError(f"暂不支持的层：{layer_class}")

    def _conv2d(self, x: np.ndarray, cfg: dict[str, Any], weights: dict[str, np.ndarray]) -> np.ndarray:
        kernel = weights.get("kernel")
        if kernel is None:
            raise TfjsModelError(f"Conv2D 层缺少 kernel：{cfg.get('name')}")
        kh, kw, cin, cout = kernel.shape
        if x.shape[-1] != cin:
            raise TfjsModelError(f"Conv2D 输入通道不匹配：{x.shape[-1]} != {cin}")
        sh, sw = _pair(cfg.get("strides"), 1)
        padding = str(cfg.get("padding") or "valid").lower()
        if padding == "same":
            out_h, pad_top, pad_bottom = _same_padding(x.shape[1], kh, sh)
            out_w, pad_left, pad_right = _same_padding(x.shape[2], kw, sw)
            padded = np.pad(
                x,
                ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
            )
        elif padding == "valid":
            out_h = (x.shape[1] - kh) // sh + 1
            out_w = (x.shape[2] - kw) // sw + 1
            padded = x
        else:
            raise TfjsModelError(f"暂不支持的卷积 padding：{padding}")

        windows = sliding_window_view(padded, (kh, kw), axis=(1, 2))
        # (N, out_h, out_w, C, kh, kw) -> (N, out_h, out_w, kh, kw, C)
        windows = windows.transpose(0, 1, 2, 4, 5, 3)
        if sh != 1 or sw != 1:
            windows = windows[:, ::sh, ::sw]
        flat = windows.reshape(-1, kh * kw * cin)
        out = flat @ kernel.reshape(kh * kw * cin, cout)
        out = out.reshape(x.shape[0], out_h, out_w, cout)
        bias = weights.get("bias")
        if bias is not None:
            out = out + bias.reshape(1, 1, 1, cout)
        return _activation(out, cfg.get("activation"))

    def _batch_norm(self, x: np.ndarray, cfg: dict[str, Any], weights: dict[str, np.ndarray]) -> np.ndarray:
        axis = int(cfg.get("axis", -1))
        if axis < 0:
            axis += x.ndim
        if axis != x.ndim - 1:
            raise TfjsModelError(f"BatchNormalization 只支持通道在最后一维，收到 axis={axis}")
        channels = x.shape[-1]
        shape = (1,) * (x.ndim - 1) + (channels,)

        def value(key: str, default: float) -> np.ndarray:
            array = weights.get(key)
            if array is None:
                return np.full(channels, default, dtype=np.float32).reshape(shape)
            return array.reshape(shape)

        gamma = value("gamma", 1.0)
        beta = value("beta", 0.0)
        mean = value("moving_mean", 0.0)
        variance = value("moving_variance", 1.0)
        epsilon = float(cfg.get("epsilon", 0.001))
        return (x - mean) / np.sqrt(variance + epsilon) * gamma + beta

    def _max_pool(self, x: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
        pool_h, pool_w = _pair(cfg.get("pool_size"), 2)
        stride_h, stride_w = _pair(cfg.get("strides"), pool_h)
        padding = str(cfg.get("padding") or "valid").lower()
        if padding != "valid":
            raise TfjsModelError(f"暂不支持的池化 padding：{padding}")
        windows = sliding_window_view(x, (pool_h, pool_w), axis=(1, 2))
        if stride_h != 1 or stride_w != 1:
            windows = windows[:, ::stride_h, ::stride_w]
        return windows.max(axis=(4, 5))
