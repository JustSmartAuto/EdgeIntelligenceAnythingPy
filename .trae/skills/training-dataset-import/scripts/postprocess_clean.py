#!/usr/bin/env python3
"""
后处理脚本：根据 rotation 标注框去除标注框外的残留黑色/灰色像素

功能：
- 读取 x-anylabeling 格式的 JSON 文件（包含 imageData）
- 解析 rotation 类型的标注框（四边形，但当前实现为轴对齐矩形）
- 将所有不在任何标注框内的非白色像素设为白色（255, 255, 255）
- 更新 imageData 并保存为新的 JSON 文件

用法：
    python postprocess_clean.py <input_json> [output_json]
    python postprocess_clean.py output/轴距_u0028_mm_u0029_.json
    python postprocess_clean.py output/  # 处理整个目录
"""

import argparse
import base64
import io
import json
import os
import sys

import numpy as np
from PIL import Image


def decode_image(image_data_b64: str) -> Image.Image:
    """从 Base64 字符串解码为 PIL Image"""
    img_bytes = base64.b64decode(image_data_b64)
    return Image.open(io.BytesIO(img_bytes))


def encode_image(img: Image.Image) -> str:
    """将 PIL Image 编码为 Base64 PNG 字符串"""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def get_bbox_from_rotation_points(points):
    """
    从 rotation 类型的四边形点获取轴对齐 bbox。
    points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    返回: (x_min, y_min, x_max, y_max)
    """
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def clean_stray_pixels(img: Image.Image, shapes: list, gray_threshold: int = 250) -> Image.Image:
    """
    去除所有标注框外的非白色像素。

    参数:
        img: PIL Image (RGB)
        shapes: x-anylabeling shapes 列表
        gray_threshold: 灰度阈值，低于此值的像素被视为"非白色"需要处理
    返回:
        清理后的 PIL Image
    """
    img_np = np.array(img)
    h, w = img_np.shape[:2]

    # 创建所有标注框的并集掩码
    bbox_mask = np.zeros((h, w), dtype=bool)

    for shape in shapes:
        if shape.get("shape_type") != "rotation":
            continue
        points = shape["points"]
        if len(points) != 4:
            continue
        x1, y1, x2, y2 = get_bbox_from_rotation_points(points)
        # 裁剪到图像边界
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x1 < x2 and y1 < y2:
            bbox_mask[y1:y2, x1:x2] = True

    # 计算灰度图
    if len(img_np.shape) == 3:
        gray = np.mean(img_np, axis=2)
    else:
        gray = img_np.astype(float)

    # 非白色像素掩码（低于阈值）
    non_white = gray < gray_threshold

    # 在标注框外且非白色的像素
    stray_mask = non_white & ~bbox_mask

    stray_count = np.count_nonzero(stray_mask)
    if stray_count == 0:
        print(f"  无需清理，没有残留像素")
        return img

    print(f"  发现 {stray_count} 个残留像素，正在清理...")

    # 将残留像素设为白色
    img_clean = img_np.copy()
    img_clean[stray_mask] = [255, 255, 255]

    return Image.fromarray(img_clean)


def process_json(input_path: str, output_path: str = None, gray_threshold: int = 250):
    """处理单个 JSON 文件"""
    print(f"处理: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 解码图片
    img = decode_image(data["imageData"])
    print(f"  图片尺寸: {img.size}, 模式: {img.mode}")

    # 清理残留像素
    img_clean = clean_stray_pixels(img, data.get("shapes", []), gray_threshold)

    # 更新 imageData
    data["imageData"] = encode_image(img_clean)

    # 确定输出路径
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = base + "_cleaned" + ext

    # 保存
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"  已保存: {output_path}")
    return output_path


def process_directory(input_dir: str, output_dir: str = None, gray_threshold: int = 250):
    """处理目录中的所有 JSON 文件"""
    json_files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith(".json")
    ]

    if not json_files:
        print(f"目录中没有 JSON 文件: {input_dir}")
        return

    if output_dir is None:
        output_dir = input_dir
    os.makedirs(output_dir, exist_ok=True)

    print(f"找到 {len(json_files)} 个 JSON 文件")
    for json_path in sorted(json_files):
        basename = os.path.basename(json_path)
        name, ext = os.path.splitext(basename)
        out_path = os.path.join(output_dir, name + "_cleaned" + ext)
        try:
            process_json(json_path, out_path, gray_threshold)
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()


def verify_cleaned(json_path: str, gray_threshold: int = 250):
    """验证清理后的 JSON 是否还有残留像素"""
    print(f"\n验证: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    img = decode_image(data["imageData"])
    img_np = np.array(img)
    h, w = img_np.shape[:2]

    # 创建 bbox 掩码
    bbox_mask = np.zeros((h, w), dtype=bool)
    for shape in data.get("shapes", []):
        if shape.get("shape_type") != "rotation":
            continue
        points = shape["points"]
        if len(points) != 4:
            continue
        x1, y1, x2, y2 = get_bbox_from_rotation_points(points)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x1 < x2 and y1 < y2:
            bbox_mask[y1:y2, x1:x2] = True

    gray = np.mean(img_np, axis=2)
    non_white = gray < gray_threshold
    stray_mask = non_white & ~bbox_mask
    stray_count = np.count_nonzero(stray_mask)

    if stray_count == 0:
        print(f"  ✓ 验证通过，无残留像素")
        return True
    else:
        print(f"  ✗ 仍有 {stray_count} 个残留像素!")
        ys, xs = np.where(stray_mask)
        for i in range(min(10, len(xs))):
            print(f"    ({xs[i]}, {ys[i]}): gray={gray[ys[i], xs[i]]:.0f}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="根据 rotation 标注框去除标注框外的残留黑色/灰色像素"
    )
    parser.add_argument("input", help="输入 JSON 文件或目录")
    parser.add_argument("-o", "--output", help="输出路径（文件或目录）")
    parser.add_argument(
        "-t", "--threshold", type=int, default=250,
        help="灰度阈值，低于此值的像素视为非白色（默认: 250）"
    )
    parser.add_argument(
        "-v", "--verify", action="store_true",
        help="处理后验证是否还有残留像素"
    )
    args = parser.parse_args()

    if os.path.isdir(args.input):
        process_directory(args.input, args.output, args.threshold)
        if args.verify:
            output_dir = args.output or args.input
            for f in sorted(os.listdir(output_dir)):
                if f.endswith("_cleaned.json"):
                    verify_cleaned(os.path.join(output_dir, f), args.threshold)
    else:
        output_path = process_json(args.input, args.output, args.threshold)
        if args.verify:
            verify_cleaned(output_path, args.threshold)


if __name__ == "__main__":
    main()
