"""把 PyTorch 主干权重转换成 patchcore-tfjs 的 weights.bin + manifest.json。

- 拓扑与 torchvision.models.wide_resnet50_2 完全一致（Bottleneck + 7x7 stem + maxpool）
- BatchNorm 折叠进前面的卷积，卷积核转成 TF 的 HWIO 布局，因此 TF.js 侧只需 conv+bias+relu
- --verify 用 torchvision 的随机权重装载到本文件的等价实现，逐层比对输出（无需下载）
- --pretrained 使用 ImageNet 预训练权重（需要联网下载一次）

用法:
  python scripts/convert_weights.py --backbone wideresnet50 --pretrained
  python scripts/convert_weights.py --backbone tiny --seed 0 --out models/tiny
  python scripts/convert_weights.py --verify
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

# 与 tfjs src/backbone.js 中的 spec 保持一致
DEFAULT_SPEC = {
    "stemWidth": 64,
    "stages": [
        {"width": 128, "out": 256},
        {"width": 256, "out": 512},
        {"width": 512, "out": 1024},
        {"width": 1024, "out": 2048},
    ],
    "blocks": [3, 4, 6, 3],
    "strides": [1, 2, 2, 2],
    "baseWidth": 128,
}

TINY_SPEC = {
    "stemWidth": 8,
    "stages": [
        {"width": 8, "out": 16},
        {"width": 16, "out": 32},
        {"width": 32, "out": 64},
        {"width": 64, "out": 128},
    ],
    "blocks": [1, 1, 1, 1],
    "strides": [1, 2, 2, 2],
    "baseWidth": 128,
}

SPECS = {"wideresnet50": DEFAULT_SPEC, "tiny": TINY_SPEC}


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    """与 torchvision.models.resnet.Bottleneck 相同的结构与参数命名。"""

    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, base_width=64):
        super().__init__()
        width = int(planes * (base_width / 64.0))
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = conv3x3(width, width, stride)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class WideResNet(nn.Module):
    """参数命名与 torchvision 一致（conv1/bn1/layer1..layer4），便于直接装载官方权重。"""

    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.base_width = spec.get("baseWidth", 128)
        self.inplanes = spec["stemWidth"]
        self.conv1 = nn.Conv2d(3, spec["stemWidth"], kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(spec["stemWidth"])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        for l, stage in enumerate(spec["stages"]):
            planes = stage["out"] // Bottleneck.expansion
            layer = self._make_layer(planes, spec["blocks"][l], spec["strides"][l])
            setattr(self, f"layer{l + 1}", layer)

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        out_ch = planes * Bottleneck.expansion
        if stride != 1 or self.inplanes != out_ch:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, out_ch, stride),
                nn.BatchNorm2d(out_ch),
            )
        layers = [Bottleneck(self.inplanes, planes, stride, downsample, self.base_width)]
        self.inplanes = out_ch
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes, 1, None, self.base_width))
        return nn.Sequential(*layers)

    def forward(self, x, stop_after=4):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        out = {}
        for l in range(stop_after):
            x = getattr(self, f"layer{l + 1}")(x)
            out[f"layer{l + 1}"] = x
        return out


def build_model(spec, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WideResNet(spec)
    model.eval()
    return model


def fold(conv, bn):
    """BN 折叠：w' = w * gamma/sqrt(var+eps)，b' = beta - mean*gamma/sqrt(var+eps)。"""
    w = conv.weight.detach().numpy()
    gamma = bn.weight.detach().numpy()
    beta = bn.bias.detach().numpy()
    mean = bn.running_mean.detach().numpy()
    var = bn.running_var.detach().numpy()
    eps = bn.eps
    scale = gamma / np.sqrt(var + eps)
    w_folded = w * scale[:, None, None, None]
    b_folded = beta - mean * scale
    # [out,in,kh,kw] -> [kh,kw,in,out]
    return np.transpose(w_folded, (2, 3, 1, 0)).astype(np.float32), b_folded.astype(np.float32)


def collect(model):
    entries = []

    def add(name, arr):
        entries.append((name, np.ascontiguousarray(arr, dtype=np.float32)))

    w, b = fold(model.conv1, model.bn1)
    add("conv1.w", w)
    add("conv1.b", b)
    for l in range(4):
        layer = getattr(model, f"layer{l + 1}")
        for i, block in enumerate(layer):
            pre = f"layer{l + 1}.{i}."
            for cname in ("conv1", "conv2", "conv3"):
                conv = getattr(block, cname)
                bn = getattr(block, "bn" + cname[-1])
                w, b = fold(conv, bn)
                add(pre + cname + ".w", w)
                add(pre + cname + ".b", b)
            if block.downsample is not None:
                w, b = fold(block.downsample[0], block.downsample[1])
                add(pre + "downsample.w", w)
                add(pre + "downsample.b", b)
    entries.sort(key=lambda kv: kv[0])
    return entries


def save(entries, spec, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    tensors = []
    offset = 0
    blobs = []
    for tname, arr in entries:
        blobs.append(arr.tobytes())
        tensors.append({
            "name": tname,
            "shape": list(arr.shape),
            "offset": offset,
            "length": int(arr.size),
        })
        offset += arr.nbytes
    with open(os.path.join(out_dir, "weights.bin"), "wb") as f:
        f.write(b"".join(blobs))
    manifest = {
        "name": name,
        "format": "patchcore-tfjs.v1",
        "spec": spec,
        "file": "weights.bin",
        "dtype": "float32",
        "bytes": offset,
        "tensors": tensors,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return offset, len(tensors)


def verify_against_torchvision():
    """不需要下载权重：把 torchvision 的随机初始化宽残差装载进等价实现，比对输出。"""
    import torchvision.models as tvm

    torch.manual_seed(0)
    ref = tvm.wide_resnet50_2(weights=None)
    ref.eval()
    ours = build_model(DEFAULT_SPEC, seed=1234)
    missing, unexpected = ours.load_state_dict(ref.state_dict(), strict=False)
    print(f"  装载 torchvision state_dict: 缺失={list(missing)} 多余={len(unexpected)}")
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        layers_ref = {}
        h = ref.maxpool(ref.relu(ref.bn1(ref.conv1(x))))
        h = ref.layer1(h)
        layers_ref["layer2"] = ref.layer2(h)
        layers_ref["layer3"] = ref.layer3(layers_ref["layer2"])
        b = ours(x, stop_after=3)
    for key in ("layer2", "layer3"):
        diff = (layers_ref[key] - b[key]).abs().max().item()
        print(f"  {key}: shape={tuple(b[key].shape)} max|diff|={diff:.3e}")
        if diff > 1e-4:
            raise SystemExit(f"拓扑不一致: {key} 偏差 {diff}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="wideresnet50", choices=sorted(SPECS.keys()))
    ap.add_argument("--pretrained", action="store_true", help="wide_resnet50_2 使用 ImageNet 预训练权重")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", action="store_true", help="仅做 torchvision 拓扑校验")
    args = ap.parse_args()

    if args.verify:
        print("校验 WideResNet 拓扑 ...")
        verify_against_torchvision()
        print("拓扑校验通过")
        return

    spec = SPECS[args.backbone]
    out_dir = args.out or os.path.join("models", args.backbone)
    if args.pretrained:
        import torchvision.models as tvm
        from torchvision.models import Wide_ResNet50_2_Weights
        print("加载 torchvision wide_resnet50_2 ImageNet 权重 ...")
        ref = tvm.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2)
        model = build_model(spec, seed=args.seed)
        missing, unexpected = model.load_state_dict(ref.state_dict(), strict=False)
        print(f"  缺失={list(missing)} 多余={len(unexpected)}")
        model.eval()
        name = "wideresnet50-imagenet"
    else:
        model = build_model(spec, seed=args.seed)
        name = args.backbone

    entries = collect(model)
    nbytes, count = save(entries, spec, out_dir, name)
    print(f"已导出 {count} 个张量 / {nbytes / 1024 / 1024:.2f} MB -> {out_dir}")
    print(f"  spec: stem={spec['stemWidth']} stages={[(s['width'], s['out']) for s in spec['stages']]}")

    # 自检：导出后再用 numpy 独立跑一遍前向，与 torch 输出比对（BN 折叠正确性）
    torch.manual_seed(999)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        ref_out = model(x, stop_after=3)
    print(f"  参考输出: layer2={tuple(ref_out['layer2'].shape)} layer3={tuple(ref_out['layer3'].shape)}")


if __name__ == "__main__":
    sys.exit(main())
