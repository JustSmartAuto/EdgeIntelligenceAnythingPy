#!/usr/bin/env python3
"""把 rembg 的 ONNX 分割模型转换成 TF.js 可直接执行的图 + 权重包。

产物（默认写到 models/<name>/）：
  graph.json     计算图（只保留真正参与计算的节点，NHWC 布局）
  weights.bin    全部卷积权重与偏置，float32 小端顺序拼接
  manifest.json  权重索引（名字、形状、偏移、字节数）

转换要点：
  1. PyTorch 导出时装了 38 个 Resize 的“形状脚手架”（Shape/Gather/Unsqueeze/
     Slice/Cast/Constant + 一串 Concat）。这些节点不能简单当成固定 2 倍上采样：
     RSU 里部分 Resize 的目标尺寸取自另一路张量的形状，硬编码 2 倍会把
     160x160 误放大成 320x320，导致后面的 Concat 报形状不一致。
     这里对脚手架做常量求值，把每个 Resize 的实际目标尺寸算出来写进图里。
  2. Conv 权重 [O, I, kh, kw] 转成 TF.js 的 [kh, kw, I, O]，Concat 的 axis 1 改成 3，
     后续 JS 执行器全程 NHWC。
  3. 逐节点校验算子与属性是否在执行器支持范围内，遇到不支持的组合直接报错，
     不做静默降级。

用法：
  python tools/convert_onnx.py u2net.onnx -o models/u2net
  python tools/convert_onnx.py u2netp.onnx -o models/u2netp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

# JS 执行器支持的算子，超出范围即转换失败
COMPUTE_OPS = {"Conv", "Relu", "Sigmoid", "Add", "Concat", "MaxPool", "Resize"}

# 只用于计算 Resize 目标尺寸的脚手架算子
SCAFFOLD_OPS = {"Shape", "Gather", "Unsqueeze", "Slice", "Cast", "Constant"}


def attr_map(node):
    out = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            out[a.name] = int(a.i)
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = float(a.f)
        elif a.type == onnx.AttributeProto.INTS:
            out[a.name] = [int(v) for v in a.ints]
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode("utf-8")
        elif a.type == onnx.AttributeProto.TENSOR:
            out[a.name] = numpy_helper.to_array(a.t)
    return out


class ScaffoldEvaluator:
    """对形状脚手架做常量求值，只支持这几类算子。"""

    def __init__(self, graph, inits, shape_env):
        self.producers = {}
        for node in graph.node:
            for o in node.output:
                self.producers[o] = node
        self.inits = inits
        self.shape_env = shape_env
        self.cache = {}
        self.active = set()

    def value(self, name):
        if name in self.cache:
            return self.cache[name]
        if name in self.inits:
            self.cache[name] = self.inits[name]
            return self.cache[name]
        if name in self.shape_env:
            # Shape 的输出是形状本身
            arr = np.array(self.shape_env[name], dtype=np.int64)
            self.cache[name] = arr
            return arr

        node = self.producers.get(name)
        if node is None:
            return None
        if name in self.active:
            raise SystemExit(f"形状脚手架出现环：{name}")
        self.active.add(name)
        try:
            arr = self._eval(node)
        finally:
            self.active.discard(name)
        self.cache[name] = arr
        return arr

    def _eval(self, node):
        op = node.op_type
        if op == "Constant":
            attrs = attr_map(node)
            return np.asarray(attrs["value"])
        if op == "Shape":
            shape = self.shape_env.get(node.input[0])
            if shape is None:
                raise SystemExit(f"Shape 的输入 {node.input[0]} 没有已知形状")
            return np.array(shape, dtype=np.int64)
        if op == "Gather":
            data = self.value(node.input[0])
            idx = self.value(node.input[1])
            axis = attr_map(node).get("axis", 0)
            return np.take(data, idx.astype(np.int64), axis=axis)
        if op == "Unsqueeze":
            data = self.value(node.input[0])
            axes = attr_map(node).get("axes")
            if axes is None:
                axes = self.value(node.input[1]).astype(np.int64).tolist()
            out = data
            for ax in sorted(int(a) for a in axes):
                out = np.expand_dims(out, ax)
            return out
        if op == "Slice":
            data = self.value(node.input[0])
            starts = self.value(node.input[1])
            ends = self.value(node.input[2])
            axes = None
            steps = None
            if len(node.input) > 3 and node.input[3]:
                axes = self.value(node.input[3])
            if len(node.input) > 4 and node.input[4]:
                steps = self.value(node.input[4])
            sl = [slice(None)] * data.ndim
            for i in range(len(starts)):
                ax = int(axes[i]) if axes is not None else i
                st = int(steps[i]) if steps is not None else 1
                sl[ax] = slice(int(starts[i]), int(ends[i]), st)
            return data[tuple(sl)]
        if op == "Cast":
            data = self.value(node.input[0])
            return data.astype(np.int64)
        if op == "Concat":
            parts = [self.value(i) for i in node.input]
            axis = attr_map(node).get("axis", 0)
            return np.concatenate([p.reshape(-1) if axis == 0 else p for p in parts], axis=axis)
        raise SystemExit(f"脚手架里出现未支持的算子 {op}（节点 {node.name}）")


def conv_out_size(in_size, k, s, d, pad_begin, pad_end):
    return (in_size + pad_begin + pad_end - d * (k - 1) - 1) // s + 1


def to_nhwc(shape):
    """ONNX 的 NCHW 形状转成执行器使用的 NHWC。"""
    if not shape or len(shape) != 4:
        return shape
    n, c, h, w = shape
    return [n, h, w, c]


def pool_out_size(in_size, k, s, pad_begin, pad_end, ceil_mode):
    raw = (in_size + pad_begin + pad_end - k) / s + 1
    return int(np.ceil(raw)) if ceil_mode else int(np.floor(raw))


def simulate_shapes(graph, inits):
    """按拓扑序推一遍形状，Resize 的目标尺寸用脚手架求值。

    返回 (shape_env, resize_targets)，resize_targets 为 节点名 -> (h, w)。
    """
    env = {}
    for i in graph.input:
        env[i.name] = [d.dim_value for d in i.type.tensor_type.shape.dim]

    evaluator = ScaffoldEvaluator(graph, inits, env)
    resize_targets = {}

    for node in graph.node:
        op = node.op_type
        if op in SCAFFOLD_OPS:
            continue

        if op == "Conv":
            attrs = attr_map(node)
            n, c, h, w = env[node.input[0]]
            pads = attrs.get("pads", [0, 0, 0, 0])
            strides = attrs.get("strides", [1, 1])
            dils = attrs.get("dilations", [1, 1])
            k = attrs["kernel_shape"]
            out_c = inits[node.input[1]].shape[0]
            oh = conv_out_size(h, k[0], strides[0], dils[0], pads[0], pads[2])
            ow = conv_out_size(w, k[1], strides[1], dils[1], pads[1], pads[3])
            env[node.output[0]] = [n, out_c, oh, ow]
        elif op in ("Relu", "Sigmoid"):
            env[node.output[0]] = list(env[node.input[0]])
        elif op == "Add":
            env[node.output[0]] = list(env[node.input[0]])
        elif op == "Concat":
            # 形状脚手架里也有 Concat（拼接 size 向量），它的输入不是计算张量
            if any(i not in env for i in node.input):
                continue
            shapes = [env[i] for i in node.input]
            axis = attr_map(node).get("axis", 0)
            out = list(shapes[0])
            total = sum(s[axis] for s in shapes)
            out[axis] = total
            env[node.output[0]] = out
        elif op == "MaxPool":
            attrs = attr_map(node)
            n, c, h, w = env[node.input[0]]
            k = attrs["kernel_shape"]
            s = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            ceil_mode = bool(attrs.get("ceil_mode", 0))
            oh = pool_out_size(h, k[0], s[0], pads[0], pads[2], ceil_mode)
            ow = pool_out_size(w, k[1], s[1], pads[1], pads[3], ceil_mode)
            env[node.output[0]] = [n, c, oh, ow]
        elif op == "Resize":
            n, c, h, w = env[node.input[0]]
            sizes = None
            if len(node.input) > 3 and node.input[3]:
                sizes = evaluator.value(node.input[3])
            if sizes is not None:
                sizes = [int(v) for v in np.asarray(sizes).reshape(-1)]
                oh, ow = sizes[2], sizes[3]
            else:
                scales = evaluator.value(node.input[2])
                scales = [float(v) for v in np.asarray(scales).reshape(-1)]
                oh, ow = int(round(h * scales[2])), int(round(w * scales[3]))
            env[node.output[0]] = [n, c, oh, ow]
            resize_targets[node.name] = (oh, ow)
        else:
            raise SystemExit(f"不支持的算子 {op}（节点 {node.name}）")

    return env, resize_targets


def collect_nodes(graph):
    """从图输出反向遍历，只保留计算节点；Resize 的尺寸输入不再继续回溯。"""
    producers = {}
    for node in graph.node:
        for o in node.output:
            producers[o] = node

    keep = []
    seen = set()
    stack = [o.name for o in graph.output]
    while stack:
        name = stack.pop()
        node = producers.get(name)
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if node.op_type in SCAFFOLD_OPS:
            continue
        if node.op_type not in COMPUTE_OPS:
            raise SystemExit(
                f"不支持的算子 {node.op_type}（节点 {node.name}），"
                f"当前执行器只覆盖 {sorted(COMPUTE_OPS)}"
            )
        keep.append(node)
        if node.op_type == "Resize":
            stack.append(node.input[0])
        else:
            stack.extend(node.input)
    order = {id(n): i for i, n in enumerate(graph.node)}
    keep.sort(key=lambda n: order[id(n)])
    return keep


def conv_params(node, inits, weights, env):
    attrs = attr_map(node)
    group = attrs.get("group", 1)
    if group != 1:
        raise SystemExit(f"Conv {node.name} 的 group={group}，执行器只支持普通卷积")
    if "auto_pad" in attrs:
        raise SystemExit(f"Conv {node.name} 使用了 auto_pad，执行器只支持显式 pads")

    w = inits.get(node.input[1])
    if w is None:
        raise SystemExit(f"Conv {node.name} 的权重不在 initializer 里")
    b = inits.get(node.input[2])

    # [O, I, kh, kw] -> [kh, kw, I, O]
    w_nhwc = np.ascontiguousarray(w.transpose(2, 3, 1, 0), dtype=np.float32)
    weight_name = f"{node.name}/weight"
    weights.append((weight_name, w_nhwc))

    bias_name = None
    if b is not None:
        bias_name = f"{node.name}/bias"
        weights.append((bias_name, np.ascontiguousarray(b, dtype=np.float32)))

    return {
        "op": "Conv",
        "name": node.name,
        "inputs": [node.input[0]],
        "output": node.output[0],
        "shape": to_nhwc(env.get(node.output[0])),
        "weight": weight_name,
        "bias": bias_name,
        "pads": attrs.get("pads", [0, 0, 0, 0]),
        "strides": attrs.get("strides", [1, 1]),
        "dilations": attrs.get("dilations", [1, 1]),
        "kernel": attrs.get("kernel_shape", [w.shape[2], w.shape[3]]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path")
    ap.add_argument("-o", "--out-dir", required=True)
    ap.add_argument("--name", default=None, help="模型名，默认取输入文件名")
    args = ap.parse_args()

    src = Path(args.onnx_path)
    out_dir = Path(args.out_dir)
    name = args.name or src.stem

    model = onnx.load(str(src))
    graph = model.graph

    inputs = []
    for i in graph.input:
        dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
        inputs.append({"name": i.name, "shape": dims})
    if len(inputs) != 1:
        raise SystemExit(f"期望单输入，实际 {len(inputs)} 个")

    outputs = []
    for o in graph.output:
        dims = []
        for d in o.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.HasField("dim_value") else -1)
        outputs.append({"name": o.name, "shape": to_nhwc(dims)})

    inits = {}
    for init in graph.initializer:
        inits[init.name] = numpy_helper.to_array(init)

    env, resize_targets = simulate_shapes(graph, inits)
    nodes = collect_nodes(graph)

    out_nodes = []
    weights = []
    counts = {}
    for node in nodes:
        op = node.op_type
        counts[op] = counts.get(op, 0) + 1
        if op == "Conv":
            out_nodes.append(conv_params(node, inits, weights, env))
        elif op in ("Relu", "Sigmoid"):
            out_nodes.append({"op": op, "name": node.name,
                              "inputs": [node.input[0]], "output": node.output[0],
                              "shape": to_nhwc(env.get(node.output[0]))})
        elif op == "Add":
            out_nodes.append({"op": "Add", "name": node.name,
                              "inputs": [node.input[0], node.input[1]],
                              "output": node.output[0],
                              "shape": to_nhwc(env.get(node.output[0]))})
        elif op == "Concat":
            attrs = attr_map(node)
            axis = attrs.get("axis", 0)
            if axis != 1:
                raise SystemExit(f"Concat {node.name} 的 axis={axis}，执行器只支持通道维")
            out_nodes.append({"op": "Concat", "name": node.name,
                              "inputs": list(node.input), "output": node.output[0],
                              "axis": 3, "shape": to_nhwc(env.get(node.output[0]))})
        elif op == "MaxPool":
            attrs = attr_map(node)
            pads = attrs.get("pads", [0, 0, 0, 0])
            if any(pads):
                raise SystemExit(f"MaxPool {node.name} 带 pad={pads}，执行器只支持无填充")
            out_nodes.append({"op": "MaxPool", "name": node.name,
                              "inputs": [node.input[0]], "output": node.output[0],
                              "kernel": attrs["kernel_shape"],
                              "strides": attrs.get("strides", [1, 1]),
                              "shape": to_nhwc(env.get(node.output[0]))})
        elif op == "Resize":
            attrs = attr_map(node)
            mode = attrs.get("mode", "nearest")
            if mode != "linear":
                raise SystemExit(f"Resize {node.name} 的 mode={mode}，执行器只支持双线性")
            target = resize_targets.get(node.name)
            if target is None:
                raise SystemExit(f"Resize {node.name} 的目标尺寸求值失败")
            out_nodes.append({"op": "Resize", "name": node.name,
                              "inputs": [node.input[0]], "output": node.output[0],
                              "mode": "linear",
                              "coordinateTransformation":
                                  attrs.get("coordinate_transformation_mode", "half_pixel"),
                              "size": [target[0], target[1]],
                              "shape": to_nhwc(env.get(node.output[0]))})
        else:  # pragma: no cover
            raise SystemExit(f"未处理算子 {op}")

    # 权重落盘
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    offset = 0
    parts = []
    for wname, arr in weights:
        flat = arr.reshape(-1).astype("<f4")
        parts.append(flat.tobytes())
        entries.append({
            "name": wname,
            "shape": list(arr.shape),
            "offset": offset,
            "count": int(flat.size),
        })
        offset += int(flat.size) * 4

    (out_dir / "weights.bin").write_bytes(b"".join(parts))
    (out_dir / "manifest.json").write_text(
        json.dumps({
            "model": name,
            "byteLength": offset,
            "dtype": "float32",
            "entries": entries,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    (out_dir / "graph.json").write_text(
        json.dumps({
            "format": "rembg-tfjs-graph/1",
            "model": name,
            "source": src.name,
            "opset": [(o.domain or "ai.onnx", o.version) for o in model.opset_import],
            "layout": "NHWC",
            "input": inputs[0],
            "outputs": outputs,
            "nodes": out_nodes,
        }, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    total = sum(e["count"] for e in entries)
    print(f"模型        {name}")
    print(f"输入        {inputs[0]['name']} {inputs[0]['shape']}")
    print(f"输出        {', '.join(o['name'] for o in outputs)}")
    print(f"保留节点    {len(out_nodes)} / 原始 {len(graph.node)}  {counts}")
    print(f"权重        {len(entries)} 个张量，{total} 个参数，{offset / 1048576:.1f} MB")
    print(f"输出目录    {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
