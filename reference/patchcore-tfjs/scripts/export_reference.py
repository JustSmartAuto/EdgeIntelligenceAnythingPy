"""用原工程（patchcore-inspection）产出 PyTorch 参考结果，供 TF.js 侧逐阶段对齐。

做的事：
1. 生成一份合成 MVTec 结构的小数据集（PNG，正常纹理 + 亮斑缺陷）
2. 直接调用原仓库的 PatchCore / NetworkFeatureAggregator / PatchMaker 数学实现
   （faiss / scipy / timm 用轻量 stub 替代，最近邻用 numpy 暴力搜索，语义与 faiss IndexFlatL2 一致：平方 L2）
3. 导出 layer2 / layer3 特征、patch 特征、patch 分数、图像分数、以及 torchvision 预处理后的张量

用法:
  python scripts/export_reference.py --model models/tiny --seed 0 --out models/tiny/reference
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(ROOT, "..", "patchcore-inspection-main"))

sys.path.insert(0, HERE)
from convert_weights import SPECS, build_model  # noqa: E402

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- stub 注入
def _gaussian_kernel(sigma, truncate=4.0):
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), radius


def gaussian_filter(img, sigma, truncate=4.0, mode="reflect"):
    """与 scipy.ndimage.gaussian_filter(sigma=4) 等价的分离卷积实现。"""
    k, r = _gaussian_kernel(sigma, truncate)
    pad = np.pad(img.astype(np.float64), ((r, r), (r, r)), mode="reflect")
    h, w = pad.shape
    tmp = np.zeros((h, w - 2 * r))
    for i, wgt in enumerate(k):
        tmp += wgt * pad[:, i:i + w - 2 * r]
    out = np.zeros((h - 2 * r, tmp.shape[1]))
    for i, wgt in enumerate(k):
        out += wgt * tmp[i:i + h - 2 * r, :]
    return out


def install_stubs():
    faiss = types.ModuleType("faiss")
    faiss.omp_set_num_threads = lambda n: None
    faiss.GpuClonerOptions = object
    faiss.StandardGpuResources = object
    faiss.IndexFlatL2 = object
    faiss.IndexIVFPQ = object
    faiss.index_cpu_to_gpu = lambda *a, **k: None
    faiss.index_gpu_to_cpu = lambda *a, **k: None
    faiss.write_index = lambda *a, **k: None
    faiss.read_index = lambda *a, **k: None
    sys.modules.setdefault("faiss", faiss)

    scipy = types.ModuleType("scipy")
    ndimage = types.ModuleType("scipy.ndimage")
    ndimage.gaussian_filter = gaussian_filter
    scipy.ndimage = ndimage
    sys.modules.setdefault("scipy", scipy)
    sys.modules.setdefault("scipy.ndimage", ndimage)

    timm = types.ModuleType("timm")
    timm.create_model = lambda *a, **k: None
    sys.modules.setdefault("timm", timm)


class NumpyNN:
    """语义对齐 faiss.IndexFlatL2：返回平方 L2 距离与索引。"""

    def __init__(self):
        self.features = None

    def fit(self, features):
        self.features = np.ascontiguousarray(features, dtype=np.float32)

    def run(self, n_nearest_neighbours, query, index_features=None):
        bank = self.features if index_features is None else np.ascontiguousarray(index_features, dtype=np.float32)
        q = np.ascontiguousarray(query, dtype=np.float32)
        q_sq = (q ** 2).sum(1)[:, None]
        b_sq = (bank ** 2).sum(1)[None, :]
        d2 = np.maximum(q_sq + b_sq - 2.0 * q @ bank.T, 0.0)
        idx = np.argsort(d2, axis=1)[:, :n_nearest_neighbours]
        dist = np.take_along_axis(d2, idx, axis=1)
        return dist.astype(np.float32), idx


# ------------------------------------------------------------ 合成数据集
def make_dataset(out_dir, size=64, seed=0):
    from PIL import Image

    rng = np.random.RandomState(seed)
    classes = ["synthetic"]
    grid = np.linspace(0, 1, size, dtype=np.float32)
    xx, yy = np.meshgrid(grid, grid)
    base = (0.45 + 0.12 * np.sin(2 * np.pi * 3 * xx) + 0.10 * np.cos(2 * np.pi * 2 * yy))
    paths = {"train": [], "test": []}

    def render(defect):
        img = np.stack([base, base * 0.95, base * 1.05], axis=-1)
        img = img + rng.normal(0, 0.02, img.shape)
        mask = np.zeros((size, size), dtype=np.float32)
        if defect:
            cy, cx = rng.randint(size // 3, 2 * size // 3, size=2)
            r = size // 10
            y0, y1 = max(0, cy - r), min(size, cy + r)
            x0, x1 = max(0, cx - r), min(size, cx + r)
            img[y0:y1, x0:x1, 0] += 0.5
            img[y0:y1, x0:x1, 1] += 0.35
            img[y0:y1, x0:x1, 2] -= 0.2
            mask[y0:y1, x0:x1] = 1.0
        img = np.clip(img, 0, 1)
        return (img * 255).astype(np.uint8), (mask * 255).astype(np.uint8)

    cls_dir = os.path.join(out_dir, classes[0])
    for split, count, defects in (("train", 6, [False] * 6), ("test", 8, [False, False, False, True, True, True, True, True])):
        for i in range(count):
            defect = defects[i]
            sub = "good" if not defect else "scratch"
            d = os.path.join(cls_dir, split, sub)
            os.makedirs(d, exist_ok=True)
            rgb, mask = render(defect)
            Image.fromarray(rgb).save(os.path.join(d, f"{i:03d}.png"))
            if split == "test":
                paths["test"].append({
                    "path": os.path.join(d, f"{i:03d}.png"),
                    "defect": sub,
                    "label": 0 if not defect else 1,
                })
                if defect:
                    md = os.path.join(cls_dir, "ground_truth", sub)
                    os.makedirs(md, exist_ok=True)
                    Image.fromarray(mask).save(os.path.join(md, f"{i:03d}_mask.png"))
            else:
                paths["train"].append(os.path.join(d, f"{i:03d}.png"))
    return classes[0], paths


def preprocess_tensor(path, resize, imagesize):
    from PIL import Image
    import torchvision.transforms as T
    transform = T.Compose([
        T.Resize(resize),
        T.CenterCrop(imagesize),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform(Image.open(path).convert("RGB"))


def dump(path, array):
    np.ascontiguousarray(array, dtype=np.float32).tofile(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "tiny"))
    ap.add_argument("--backbone", default="tiny", choices=sorted(SPECS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "synthetic"))
    ap.add_argument("--imagesize", type=int, default=64)
    ap.add_argument("--resize", type=int, default=64)
    ap.add_argument("--pretrain-dim", type=int, default=512)
    ap.add_argument("--target-dim", type=int, default=128)
    args = ap.parse_args()

    out_dir = args.out or os.path.join(args.model, "reference")
    os.makedirs(out_dir, exist_ok=True)

    install_stubs()
    sys.path.insert(0, os.path.join(REPO, "src"))
    from patchcore.patchcore import PatchCore  # noqa: E402
    from patchcore.sampler import IdentitySampler  # noqa: E402

    classname, paths = make_dataset(args.data, size=args.imagesize, seed=args.seed)
    print(f"合成数据集: {args.data}/{classname} train={len(paths['train'])} test={len(paths['test'])}")

    spec = SPECS[args.backbone]
    model = build_model(spec, seed=args.seed)
    device = torch.device("cpu")

    pc = PatchCore(device=device)
    pc.load(
        backbone=model,
        layers_to_extract_from=["layer2", "layer3"],
        device=device,
        input_shape=(3, args.imagesize, args.imagesize),
        pretrain_embed_dimension=args.pretrain_dim,
        target_embed_dimension=args.target_dim,
        patchsize=3,
        patchstride=1,
        anomaly_score_num_nn=1,
        featuresampler=IdentitySampler(),
        nn_method=NumpyNN(),
    )

    def load_tensors(files):
        return [preprocess_tensor(f, args.resize, args.imagesize).unsqueeze(0) for f in files]

    train_tensors = load_tensors(paths["train"])
    pc.fit(train_tensors)

    test_tensors = torch.cat(load_tensors([p["path"] for p in paths["test"]]), 0)
    with torch.no_grad():
        feats = np.asarray(pc._embed(test_tensors))
        patch_scores, distances, _ = pc.anomaly_scorer.predict([feats])
    patch_scores = np.asarray(patch_scores, dtype=np.float32)
    # 用实际特征图尺寸确定 patch 网格
    with torch.no_grad():
        agg_out = pc.forward_modules["feature_aggregator"](test_tensors[:1])
    grid_h = agg_out["layer2"].shape[-2]
    grid_w = agg_out["layer2"].shape[-1]
    batch = len(paths["test"])
    scores_2d = patch_scores.reshape(batch, grid_h, grid_w)
    image_scores = scores_2d.reshape(batch, -1).max(axis=1)

    with torch.no_grad():
        masks = pc.anomaly_segmentor.convert_to_segmentation(torch.from_numpy(scores_2d))

    meta = {
        "backbone": args.backbone,
        "spec": spec,
        "imagesize": args.imagesize,
        "resize": args.resize,
        "pretrainEmbedDim": args.pretrain_dim,
        "targetEmbedDim": args.target_dim,
        "layers": ["layer2", "layer3"],
        "train": paths["train"],
        "test": paths["test"],
        "grid": [int(grid_h), int(grid_w)],
        "bankSize": int(pc.anomaly_scorer.detection_features.shape[0]),
        "featureDim": int(pc.anomaly_scorer.detection_features.shape[1]),
        "layerShapes": {
            "layer2": list(agg_out["layer2"].shape),
            "layer3": list(agg_out["layer3"].shape),
        },
        "testBatch": batch,
    }

    dump(os.path.join(out_dir, "input_test.bin"), test_tensors.numpy())
    dump(os.path.join(out_dir, "layer2.bin"), agg_out["layer2"].numpy())
    dump(os.path.join(out_dir, "layer3.bin"), agg_out["layer3"].numpy())
    dump(os.path.join(out_dir, "features_test.bin"), feats)
    dump(os.path.join(out_dir, "patch_scores_test.bin"), patch_scores)
    dump(os.path.join(out_dir, "masks_test.bin"), np.stack(masks))
    dump(os.path.join(out_dir, "preprocessed.bin"),
         preprocess_tensor(paths["test"][0]["path"], args.resize, args.imagesize).numpy())
    meta["imageScores"] = [float(s) for s in image_scores]
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"参考输出已写入 {out_dir}")
    print(f"  bank={meta['bankSize']}x{meta['featureDim']} grid={grid_h}x{grid_w}")
    print(f"  image scores={np.round(image_scores, 4).tolist()}")


if __name__ == "__main__":
    main()
