#!/usr/bin/env python3
"""
后处理扰动脚本：对 cleaned.json 进行亮度扰动和高斯模糊扰动

功能：
- 读取 x-anylabeling 格式的 cleaned JSON 文件（包含 imageData）
- 应用亮度扰动（Brightness）：随机或指定增强系数
- 应用高斯模糊扰动（GaussianBlur）：随机或指定模糊半径
- 保持标注框不变，仅修改 imageData
- 分别保存为新的 JSON 文件

用法：
    # 单文件处理（随机扰动参数）
    python postprocess_augment.py output/轴距_u0028_mm_u0029__cleaned.json

    # 批量目录处理
    python postprocess_augment.py output/ --suffix _cleaned

    # 指定亮度范围和高斯模糊半径
    python postprocess_augment.py output/ --suffix _cleaned \
        --brightness 0.8 1.2 --blur 0.5 1.5

    # 固定参数（非随机）
    python postprocess_augment.py output/ --suffix _cleaned \
        --brightness 1.1 1.1 --blur 1.0 1.0
"""

import argparse
import base64
import io
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def decode_image(image_data_b64: str) -> Image.Image:
    """从 Base64 字符串解码为 PIL Image"""
    img_bytes = base64.b64decode(image_data_b64)
    return Image.open(io.BytesIO(img_bytes))


def encode_image(img: Image.Image) -> str:
    """将 PIL Image 编码为 Base64 PNG 字符串"""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def apply_brightness(img: Image.Image, factor: float) -> Image.Image:
    """
    应用亮度扰动

    参数:
        img: PIL Image
        factor: 亮度系数，>1 变亮，<1 变暗
    返回:
        扰动后的 PIL Image
    """
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor)


def apply_gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    """
    应用高斯模糊扰动

    参数:
        img: PIL Image
        radius: 高斯模糊半径（像素）
    返回:
        扰动后的 PIL Image
    """
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def process_single_augmentation(
    data: dict,
    aug_type: str,
    param: float,
) -> dict:
    """
    对单个 JSON 数据应用一种扰动

    参数:
        data: 原始 JSON 数据
        aug_type: 扰动类型，"brightness" 或 "blur"
        param: 扰动参数值
    返回:
        新的 JSON 数据（深拷贝，仅修改 imageData）
    """
    # 深拷贝，避免修改原始数据
    new_data = json.loads(json.dumps(data))

    # 解码图片
    img = decode_image(data["imageData"])

    # 应用扰动
    if aug_type == "brightness":
        img_aug = apply_brightness(img, param)
        aug_label = f"brightness_{param:.2f}"
    elif aug_type == "blur":
        img_aug = apply_gaussian_blur(img, param)
        aug_label = f"blur_{param:.2f}"
    else:
        raise ValueError(f"未知的扰动类型: {aug_type}")

    # 更新 imageData
    new_data["imageData"] = encode_image(img_aug)

    # 在 flags 中记录扰动信息
    if "flags" not in new_data:
        new_data["flags"] = {}
    new_data["flags"]["augmentation"] = aug_label
    new_data["flags"]["augmentation_type"] = aug_type
    new_data["flags"]["augmentation_param"] = param

    return new_data


def generate_augmented_json(
    input_path: str,
    output_dir: str = None,
    brightness_range: tuple = (0.85, 1.15),
    blur_radius_range: tuple = (0.5, 1.5),
    seed: int = None,
) -> list:
    """
    对单个 JSON 文件生成两种扰动版本

    参数:
        input_path: 输入 JSON 文件路径
        output_dir: 输出目录（默认与输入同目录）
        brightness_range: 亮度系数范围 (min, max)
        blur_radius_range: 高斯模糊半径范围 (min, max)
        seed: 随机种子（可选）
    返回:
        生成的输出文件路径列表
    """
    if seed is not None:
        random.seed(seed)

    # 读取原始数据
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    basename = os.path.basename(input_path)
    name, ext = os.path.splitext(basename)
    # 去掉 _cleaned 后缀（如果存在）
    if name.endswith("_cleaned"):
        base_name = name[:-8]
    else:
        base_name = name

    if output_dir is None:
        output_dir = os.path.dirname(input_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    output_paths = []

    # 1. 亮度扰动
    brightness_factor = random.uniform(*brightness_range)
    bright_data = process_single_augmentation(data, "brightness", brightness_factor)
    bright_path = os.path.join(output_dir, f"{base_name}_brightness{ext}")
    with open(bright_path, "w", encoding="utf-8") as f:
        json.dump(bright_data, f, ensure_ascii=False, indent=2)
    output_paths.append(bright_path)
    print(f"  亮度扰动 (factor={brightness_factor:.3f}) -> {bright_path}")

    # 2. 高斯模糊扰动
    blur_radius = random.uniform(*blur_radius_range)
    blur_data = process_single_augmentation(data, "blur", blur_radius)
    blur_path = os.path.join(output_dir, f"{base_name}_blur{ext}")
    with open(blur_path, "w", encoding="utf-8") as f:
        json.dump(blur_data, f, ensure_ascii=False, indent=2)
    output_paths.append(blur_path)
    print(f"  高斯模糊 (radius={blur_radius:.3f}) -> {blur_path}")

    return output_paths


def process_directory(
    input_dir: str,
    suffix: str = "_cleaned",
    output_dir: str = None,
    brightness_range: tuple = (0.85, 1.15),
    blur_radius_range: tuple = (0.5, 1.5),
    seed: int = None,
):
    """
    批量处理目录中的 JSON 文件

    参数:
        input_dir: 输入目录
        suffix: 文件名后缀过滤（如 _cleaned）
        output_dir: 输出目录（默认与输入同目录）
        brightness_range: 亮度系数范围
        blur_radius_range: 高斯模糊半径范围
        seed: 随机种子
    """
    json_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith(".json") and (not suffix or f.endswith(f"{suffix}.json"))
    ]

    if not json_files:
        print(f"目录中没有匹配的 JSON 文件: {input_dir} (后缀: {suffix})")
        return

    print(f"找到 {len(json_files)} 个匹配文件")

    for json_path in sorted(json_files):
        print(f"\n处理: {json_path}")
        try:
            generate_augmented_json(
                json_path,
                output_dir=output_dir,
                brightness_range=brightness_range,
                blur_radius_range=blur_radius_range,
                seed=seed,
            )
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()


def verify_augmentation(json_path: str, original_path: str = None):
    """
    验证扰动后的 JSON 文件

    参数:
        json_path: 扰动后的 JSON 文件路径
        original_path: 原始 JSON 文件路径（可选，用于对比）
    """
    print(f"\n验证: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 检查 flags
    flags = data.get("flags", {})
    aug_type = flags.get("augmentation_type", "unknown")
    aug_param = flags.get("augmentation_param", "unknown")
    print(f"  扰动类型: {aug_type}, 参数: {aug_param}")

    # 解码图片
    img = decode_image(data["imageData"])
    print(f"  图片尺寸: {img.size}, 模式: {img.mode}")

    # 如果有原始图片，计算差异
    if original_path and os.path.exists(original_path):
        with open(original_path, "r", encoding="utf-8") as f:
            orig_data = json.load(f)
        orig_img = decode_image(orig_data["imageData"])

        orig_np = np.array(orig_img).astype(float)
        aug_np = np.array(img).astype(float)

        diff = np.abs(orig_np - aug_np)
        max_diff = diff.max()
        mean_diff = diff.mean()

        print(f"  与原始图片对比:")
        print(f"    最大像素差异: {max_diff:.2f}")
        print(f"    平均像素差异: {mean_diff:.2f}")

        if max_diff < 1:
            print(f"  ⚠ 警告: 像素差异很小，扰动可能未生效")
        else:
            print(f"  ✓ 扰动已生效")
    else:
        print(f"  ✓ 文件格式正确")


def main():
    parser = argparse.ArgumentParser(
        description="对 cleaned.json 进行亮度扰动和高斯模糊扰动"
    )
    parser.add_argument("input", help="输入 JSON 文件或目录")
    parser.add_argument(
        "-o", "--output", help="输出目录（默认与输入同目录）"
    )
    parser.add_argument(
        "--suffix", default="_cleaned",
        help="目录模式下过滤文件名后缀（默认: _cleaned）"
    )
    parser.add_argument(
        "--brightness", nargs=2, type=float, default=[0.85, 1.15],
        metavar=("MIN", "MAX"),
        help="亮度系数范围（默认: 0.85 1.15）"
    )
    parser.add_argument(
        "--blur", nargs=2, type=float, default=[0.5, 1.5],
        metavar=("MIN", "MAX"),
        help="高斯模糊半径范围（默认: 0.5 1.5）"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="随机种子（用于可复现）"
    )
    parser.add_argument(
        "-v", "--verify", action="store_true",
        help="处理后验证"
    )
    args = parser.parse_args()

    brightness_range = tuple(args.brightness)
    blur_radius_range = tuple(args.blur)

    if os.path.isdir(args.input):
        process_directory(
            args.input,
            suffix=args.suffix,
            output_dir=args.output,
            brightness_range=brightness_range,
            blur_radius_range=blur_radius_range,
            seed=args.seed,
        )

        if args.verify:
            output_dir = args.output or args.input
            for f in sorted(os.listdir(output_dir)):
                if "_brightness" in f or "_blur" in f:
                    aug_path = os.path.join(output_dir, f)
                    # 推断原始文件路径
                    base = f.replace("_brightness", "").replace("_blur", "")
                    orig_path = os.path.join(output_dir, base)
                    verify_augmentation(aug_path, orig_path)
    else:
        output_paths = generate_augmented_json(
            args.input,
            output_dir=args.output,
            brightness_range=brightness_range,
            blur_radius_range=blur_radius_range,
            seed=args.seed,
        )

        if args.verify:
            for p in output_paths:
                verify_augmentation(p, args.input)


if __name__ == "__main__":
    main()
