#!/usr/bin/env python3
"""
ViT 字符级分割合成数据生成器（Windows 离线版）
- 用 Pillow + FreeType（simsun.ttc）精确排版，替代原 LaTeX + tectonic + sips 方案
  （工控机无 tectonic/poppler/ghostscript，且 tectonic 首次编译需联网拉取 TeX 包）
- OpenCV 连通域检测精确边界框（与原实现一致）
- 全角字符：田字格排版（80x80）
- 半角字符：日字格排版（40x80）
- 输出 x-anylabeling 格式 JSON（imageData 存储）

用法：
    python generate_synthetic_data.py [字符串文件] [输出目录]
"""

import base64
import io
import json
import os
import sys
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ==================== 配置 ====================
FONT_CANDIDATES = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "simsun.ttc"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "simsun.ttf"),
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simsun.ttf",
]
FONT_PATH = next((p for p in FONT_CANDIDATES if os.path.exists(p)), FONT_CANDIDATES[-1])

CELL_HEIGHT = 80
FULL_WIDTH = 80      # 全角：田字格
HALF_WIDTH = 40      # 半角：日字格
FONT_SIZE = 76
MARGIN = 4           # 上下留白，避免字形顶边被裁切

DEFAULT_STRINGS = "strings.md"
DEFAULT_OUTPUT = "output"


def get_char_type(c):
    cat = unicodedata.category(c)
    if "\u4e00" <= c <= "\u9fff":
        return "chinese"
    if "\uff01" <= c <= "\uff5e" or "\u3000" <= c <= "\u303f":
        return "fullwidth"
    if cat.startswith("P") or cat in ("Sm", "Sc", "Sk", "So"):
        return "halfwidth_punct"
    if cat.startswith("L"):
        return "halfwidth_letter"
    if cat.startswith("N"):
        return "halfwidth_digit"
    return "other"


def is_fullwidth_char(c):
    return get_char_type(c) in ("chinese", "fullwidth")


def plan_cells(text):
    """按字符类型规划格子：全角 80 宽，半角 40 宽。"""
    cells = []
    x_offset = 0
    for i, c in enumerate(text):
        full = is_fullwidth_char(c)
        width = FULL_WIDTH if full else HALF_WIDTH
        cells.append({
            "char": c,
            "index": i,
            "type": "tianzi" if full else "rizi",
            "x_offset": x_offset,
            "width": width,
        })
        x_offset += width
    return cells, x_offset


def render_text(text):
    """用 Pillow 渲染，每个字符居中于自己的格子。"""
    cells, total_width = plan_cells(text)
    canvas_w = max(1, total_width)
    canvas_h = CELL_HEIGHT + MARGIN * 2

    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

    for info in cells:
        cx = info["x_offset"] + info["width"] / 2.0
        cy = MARGIN + CELL_HEIGHT / 2.0
        # 半角字符原实现带 3pt 上抬，这里统一居中，实际 bbox 由连通域检测决定
        draw.text((cx, cy), info["char"], font=font, fill=(0, 0, 0), anchor="mm")

    return img, cells


def detect_char_bboxes(img_rgb, char_info):
    """
    使用OpenCV连通域检测每个字符的精确bbox
    （算法与原实现一致；输入改为内存图像，纵向扣除 MARGIN 偏移）
    """
    img_cv = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # 二值化：THRESH_BINARY_INV 提取黑色文字
    _, binary = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY_INV)

    # 形态学操作（3x3矩形核）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    results = []
    for info in char_info:
        x_start = info["x_offset"]
        x_end = x_start + info["width"]
        char_binary = binary[:, x_start:x_end]

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            char_binary, connectivity=8
        )
        if num_labels <= 1:
            results.append(dict(info, bbox=(x_start, 0, 0, 0)))
            continue

        all_x, all_y, all_x_end, all_y_end = [], [], [], []
        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if area < 5:
                continue
            all_x.append(x)
            all_y.append(y)
            all_x_end.append(x + w)
            all_y_end.append(y + h)

        if not all_x:
            results.append(dict(info, bbox=(x_start, 0, 0, 0)))
            continue

        merged_x = min(all_x)
        merged_y = min(all_y)
        merged_w = max(all_x_end) - merged_x
        merged_h = max(all_y_end) - merged_y

        # 转换为全局坐标（图像已含 MARGIN 上留白，以图像坐标为准）
        global_bbox = (
            int(x_start + merged_x),
            int(merged_y),
            int(merged_w),
            int(merged_h),
        )
        results.append(dict(info, bbox=global_bbox))

    return results


def image_to_base64(img):
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def bbox_to_rotation_points(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def generate_json(img, results):
    shapes = []
    for r in results:
        bx, by, bw, bh = r["bbox"]
        if bw <= 0 or bh <= 0:
            continue
        shapes.append({
            "label": r["char"],
            "score": None,
            "points": bbox_to_rotation_points(bx, by, bw, bh),
            "group_id": r["index"],
            "description": "char_" + str(r["index"]),
            "difficult": False,
            "shape_type": "rotation",
            "flags": {"tool": "locate"},
            "attributes": {"tool": "locate", "color": "#2c78ed", "char_type": r["type"]},
            "kie_linking": [],
            "direction": 0,
        })

    return {
        "version": "3.2.1",
        "flags": {"classify": "", "tool_version": "1.0"},
        "shapes": shapes,
        "imagePath": "",
        "imageData": image_to_base64(img),
        "imageHeight": img.height,
        "imageWidth": img.width,
    }


def safe_name(text):
    return "".join(
        c if c.isalnum() else "_u" + format(ord(c), "04x") + "_" for c in text
    )


def process_string(text, output_dir):
    print("\n处理: " + text)
    img, cells = render_text(text)
    results = detect_char_bboxes(img, cells)
    print("  图片尺寸: " + str(img.size))

    prefix = os.path.join(output_dir, safe_name(text))
    for r in results:
        print("  \"" + r["char"] + "\": " + str(r["bbox"]))

    img.save(prefix + ".png")
    json_data = generate_json(img, results)
    with open(prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)

    print("  已保存: " + prefix + ".png, " + prefix + ".json")
    return img, results


def main():
    strings_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_STRINGS
    output_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT

    print("字体: " + FONT_PATH)
    with open(strings_file, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    os.makedirs(output_dir, exist_ok=True)
    print("共 " + str(len(texts)) + " 个字符串")
    print("方案: Pillow/FreeType 精确排版 + OpenCV连通域精确bbox")

    for text in texts:
        try:
            process_string(text, output_dir)
        except Exception as e:
            print("  错误: " + str(e))
            import traceback
            traceback.print_exc()

    print("\n完成! 输出: " + output_dir + "/")


if __name__ == "__main__":
    main()
