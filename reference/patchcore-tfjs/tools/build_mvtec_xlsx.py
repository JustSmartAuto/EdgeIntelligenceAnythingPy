#!/usr/bin/env python3
"""Build the MVTec AD1 grid PatchCore xlsx report with WPS DISPIMG cell images.

Reads tools/train_mvtec_ad1.js and tools/infer_mvtec_ad1_100.js outputs, renders
100 annotated inference thumbnails plus 4 charts, and writes a 3-sheet xlsx:
  1. 训练概览与损失  (params, coreset loss curve, charts)
  2. 100张推理明细   (per-sample score / verdict / cell-embedded heatmap)
  3. 阈值与F1分析    (threshold sweep, F1/precision/recall/pixel AUROC)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
TRAIN_JSON = ROOT / "results" / "mvtec_ad1_grid_1024_train.json"
INFER_JSON = ROOT / "results" / "mvtec_ad1_grid_1024_infer.json"
HEAT_DIR = ROOT / "outputs" / "mvtec_ad1_grid_1024" / "heatmaps"
DATA_DIR = ROOT / "data" / "mvtec_ad1" / "grid"
OUT_XLSX = ROOT / "results" / "mvtec_ad1_grid_1024_report.xlsx"

EMU_PER_PX = 9525
CELL_IMAGES_NS = "http://www.wps.cn/officeDocument/2017/etCustomData"
CELL_IMAGE_REL = "http://www.wps.cn/officeDocument/2020/cellImage"


def load_font(size: int):
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def png_size(data: bytes) -> tuple[int, int]:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    return (240, 180)


def col_letter(n: int) -> str:
    s = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        s = chr(65 + rem) + s
    return s


def text_cell(ref: str, value: str, style: int = 0) -> str:
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def num_cell(ref: str, value: float | int, style: int = 0) -> str:
    return f'<c r="{ref}" s="{style}"><v>{value}</v></c>'


def sheet_xml(rows: dict[int, list[str]], col_widths: dict[str, float], row_heights: dict[int, float]) -> str:
    cols = "".join(
        f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>'
        for i, (_, w) in enumerate(col_widths.items(), start=1)
    )
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        f"<cols>{cols}</cols><sheetData>",
    ]
    for r in sorted(rows):
        ht = f' ht="{row_heights[r]}" customHeight="1"' if r in row_heights else ""
        parts.append(f'<row r="{r}"{ht}>' + "".join(rows[r]) + "</row>")
    parts.append("</sheetData></worksheet>")
    return "".join(parts)


def render_thumbnail(sample: dict, font: ImageFont.FreeTypeFont) -> bytes:
    heat = Image.open(HEAT_DIR / sample["heatmap"]).convert("RGB")
    heat.thumbnail((168, 168), Image.Resampling.LANCZOS)
    w, h = 176, 204
    ok = sample["correct"]
    accent = (46, 125, 50) if ok else (198, 40, 40)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w - 1, h - 1], outline=accent, width=3)
    draw.rectangle([3, 3, w - 4, 30], fill=accent)
    truth = "正常" if sample["true_label"] == 0 else "异常"
    pred = "正常" if sample["pred_label"] == 0 else "异常"
    draw.text((7, 7), f"#{sample['index']:03d} {sample['defect'][:10]} T:{truth}", fill=(255, 255, 255), font=font)
    canvas.paste(heat, ((w - heat.width) // 2, 35))
    draw.line([(8, 168), (w - 9, 168)], fill=(220, 220, 220), width=1)
    draw.text((7, 172), f"P:{pred} {'OK' if ok else 'WRONG'}", fill=accent, font=font)
    draw.text((7, 187), f"score {sample['score']:.4f}", fill=(60, 60, 60), font=font)
    buf = __import__("io").BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_contact_sheet(thumbs: list[bytes], font: ImageFont.FreeTypeFont) -> bytes:
    cols = 10
    rows = math.ceil(len(thumbs) / cols)
    cw, ch = 94, 114
    w, h = cols * cw + 16, rows * ch + 40
    canvas = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "MVTec AD1 grid - 100 inference heatmaps (original 1024x1024)", fill=(30, 30, 30), font=font)
    for i, png in enumerate(thumbs):
        r, c = divmod(i, cols)
        im = Image.open(__import__("io").BytesIO(png)).convert("RGB")
        im.thumbnail((84, 102), Image.Resampling.LANCZOS)
        canvas.paste(im, (8 + c * cw + (cw - im.width) // 2, 34 + r * ch + (ch - im.height) // 2))
    buf = __import__("io").BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_loss_curve(train: dict, font: ImageFont.FreeTypeFont) -> bytes:
    curve = train["stats"]["lossCurve"]
    w, h = 640, 300
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), "Coreset representation loss (mean squared L2 to bank)", fill=(30, 30, 30), font=font)
    x0, y0, pw, ph = 60, 42, 540, 210
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(160, 160, 160))
    xs = [math.log10(e["ratio"]) for e in curve]
    ys = [e["meanLoss"] for e in curve]
    xmin, xmax = min(xs) - 0.1, max(xs) + 0.1
    ymin, ymax = 0, max(ys) * 1.15 or 1
    pts = []
    for e, lx, ly in zip(curve, xs, ys):
        px = x0 + (lx - xmin) / (xmax - xmin) * pw
        py = y0 + ph - (ly - ymin) / (ymax - ymin) * ph
        pts.append((px, py))
        draw.text((px - 20, y0 + ph + 6), f"p={e['ratio']}", fill=(60, 60, 60), font=font)
        draw.text((px - 24, py - 20), f"{ly:.4f}", fill=(31, 78, 121), font=font)
    draw.line(pts, fill=(31, 78, 121), width=3)
    for px, py in pts:
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(198, 40, 40))
    draw.text((14, 275), "x = log10(coreset ratio), y = mean squared L2 (training bank loss)", fill=(90, 90, 90), font=font)
    buf = __import__("io").BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_threshold_curve(infer: dict, font: ImageFont.FreeTypeFont) -> bytes:
    curve = infer["thresholdCurve"]
    best = infer["metrics"]["bestThreshold"]
    w, h = 640, 320
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), "Threshold sweep: F1 / Precision / Recall", fill=(30, 30, 30), font=font)
    x0, y0, pw, ph = 55, 40, 545, 210
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(160, 160, 160))
    smin, smax = curve[0]["threshold"], curve[-1]["threshold"]
    for key, color in (("f1", (198, 40, 40)), ("precision", (31, 78, 121)), ("recall", (46, 125, 50))):
        pts = [(x0 + (e["threshold"] - smin) / (smax - smin or 1) * pw,
                y0 + ph - e[key] * ph) for e in curve]
        draw.line(pts, fill=color, width=2)
    bx = x0 + (best - smin) / (smax - smin or 1) * pw
    draw.line([(bx, y0), (bx, y0 + ph)], fill=(120, 120, 120), width=1)
    draw.text((14, 292), f"red=F1  blue=precision  green=recall  gray=best threshold {best:.6f}", fill=(90, 90, 90), font=font)
    for i in (0, 10, 20, 30, 40):
        draw.text((x0 + i * pw / 40 - 22, y0 + ph + 6), f"{curve[i]['threshold']:.3f}", fill=(70, 70, 70), font=font)
    buf = __import__("io").BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_score_distribution(infer: dict, font: ImageFont.FreeTypeFont) -> bytes:
    samples = infer["samples"]
    best = infer["metrics"]["bestThreshold"]
    w, h = 640, 260
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), "Image anomaly score distribution (100 samples, sorted)", fill=(30, 30, 30), font=font)
    x0, y0, pw, ph = 55, 40, 550, 175
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], outline=(160, 160, 160))
    smin, smax = infer["metrics"]["minScore"], infer["metrics"]["maxScore"]
    for i, s in enumerate(samples):
        px = x0 + i / len(samples) * pw
        py = y0 + ph - (s["score"] - smin) / (smax - smin or 1) * ph
        color = (198, 40, 40) if s["true_label"] else (31, 78, 121)
        draw.line([(px, y0 + ph), (px, py)], fill=color, width=4)
    by = y0 + ph - (best - smin) / (smax - smin or 1) * ph
    draw.line([(x0, by), (x0 + pw, by)], fill=(46, 125, 50), width=2)
    draw.text((14, 226), f"blue=good  red=anomaly  green=best threshold {best:.6f}", fill=(90, 90, 90), font=font)
    buf = __import__("io").BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


class CellImage:
    def __init__(self, sheet: str, cell: str, data: bytes, image_id: str, rid: str):
        self.sheet, self.cell, self.data, self.image_id, self.rid = sheet, cell, data, image_id, rid
        self.w, self.h = png_size(data)


def build_xlsx(train: dict, infer: dict, thumbs: list[bytes], charts: dict[str, bytes], out_path: Path) -> dict:
    counter = {"n": 0}
    images: list[CellImage] = []

    def image_cell(sheet: str, ref: str, png: bytes, style: int = 3) -> str:
        counter["n"] += 1
        n = counter["n"]
        image_id = f"ID_{hashlib.sha1(f'{sheet}!{ref}'.encode()).hexdigest()[:12].upper()}"
        rid = f"rId{n}"
        images.append(CellImage(sheet, ref, png, image_id, rid))
        return (f'<c r="{ref}" s="{style}" t="str">'
                f'<f>_xlfn.DISPIMG("{image_id}",1)</f>'
                f'<v>=DISPIMG("{image_id}",1)</v></c>')

    m = infer["metrics"]
    st = train["stats"]
    p = train["params"]
    # ---- Sheet 1 ----
    s1: dict[int, list[str]] = {1: [text_cell("A1", "PatchCore · MVTec AD1 grid 原始分辨率 1024×1024 训练与推理报表", 1)]}
    overview = [
        ("数据集", "MVTec AD1 / grid（动画 AVIF 逐帧，原始 1024×1024，AVIF→PNG 无损）"),
        ("模型目录", train["modelDir"]),
        ("主干", f"tiny (stem={train['backbone']['spec']['stemWidth']}, seed=0，权重随模型保存可复用)"),
        ("输入分辨率", f"{p['imagesize']}×{p['imagesize']}（无 resize / centerCrop）"),
        ("coreset 参数", f"{p['sampler']['method']}, p={st['finalRatio']}, projection={p['sampler']['projectionDim']}"),
        ("训练正常帧", f"{st['trainFrames']} / {st['availableTrainFrames']}"),
        ("训练 patch 总数", st["patches"]),
        ("memory bank", f"{train['bank']['rows']} × {train['bank']['cols']} ({p['targetEmbedDim']} 维)"),
        ("特征提取耗时(ms)", st["embedMs"]),
        ("coreset 耗时(ms)", st["coresetMs"]),
        ("最终建库损失(MSE)", st["lossCurve"][-1]["meanLoss"]),
        ("建库损失 RMSE", st["lossCurve"][-1]["rmse"]),
        ("推理图片数", m["count"]),
        ("图像级 AUROC", m["imageAuroc"]),
        ("最佳 F1", m["bestF1"]),
        ("最佳阈值", m["bestThreshold"]),
        ("最佳精确率 / 召回率", f"{m['bestPrecision']} / {m['bestRecall']}"),
        ("判定准确率", m["accuracy"]),
        ("TP / FP / TN / FN", f"{m['tp']} / {m['fp']} / {m['tn']} / {m['fn']}"),
        ("像素级 AUROC(4×下采样)", m["pixelAuroc"]),
        ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("查看提示", "单元格图片请使用 WPS 表格打开；Excel 会显示 DISPIMG 公式文本"),
    ]
    for i, (k, v) in enumerate(overview, start=3):
        row = [text_cell(f"A{i}", k, 2)]
        if k in ("图像级 AUROC", "最佳 F1", "判定准确率", "像素级 AUROC(4×下采样)"):
            row.append(num_cell(f"B{i}", v, 4))
        elif isinstance(v, (int, float)):
            row.append(num_cell(f"B{i}", v))
        else:
            row.append(text_cell(f"B{i}", str(v)))
        s1[i] = row
    s1[26] = [text_cell("A26", "建库损失曲线（coreset 代表性误差，无梯度/epoch）", 1)]
    s1[27] = [image_cell("训练概览与损失", "A27", charts["loss"])]
    headers_loss = ["coreset 比例", "bank 行数", "压缩率", "平均损失(MSE)", "RMSE", "最大损失", "coreset 耗时(ms)"]
    s1[45] = [text_cell(f"{col_letter(i)}45", h, 2) for i, h in enumerate(headers_loss, 1)]
    for i, e in enumerate(st["lossCurve"], start=46):
        s1[i] = [
            num_cell(f"A{i}", e["ratio"]), num_cell(f"B{i}", e["bankSize"]),
            num_cell(f"C{i}", e["compression"]), num_cell(f"D{i}", e["meanLoss"]),
            num_cell(f"E{i}", e["rmse"]), num_cell(f"F{i}", e["maxLoss"]),
            num_cell(f"G{i}", e["coresetMs"]),
        ]
    s1[52] = [text_cell("A52", "100 张推理热图总览（单元格内嵌）", 1)]
    s1[53] = [image_cell("训练概览与损失", "A53", charts["contact"])]

    # ---- Sheet 2 ----
    s2headers = ["序号", "来源", "类别", "真值", "预测", "异常分数", "判定", "耗时(ms)", "推理效果图（单元格内嵌）"]
    s2: dict[int, list[str]] = {1: [text_cell(f"{col_letter(i)}1", h, 2) for i, h in enumerate(s2headers, 1)]}
    for i, s in enumerate(infer["samples"]):
        r = i + 2
        s2[r] = [
            num_cell(f"A{r}", s["index"]),
            text_cell(f"B{r}", "测试集" if s["source"] == "test" else "训练集正常帧"),
            text_cell(f"C{r}", s["defect"]),
            text_cell(f"D{r}", "正常" if s["true_label"] == 0 else "异常"),
            text_cell(f"E{r}", "正常" if s["pred_label"] == 0 else "异常"),
            num_cell(f"F{r}", s["score"]),
            text_cell(f"G{r}", "正确" if s["correct"] else "误判", 2),
            num_cell(f"H{r}", s["elapsedMs"]),
            image_cell("100张推理明细", f"I{r}", thumbs[i]),
        ]
    tw, th = png_size(thumbs[0])
    s2_heights = {r: th * 0.75 + 6 for r in range(2, len(infer["samples"]) + 2)}

    # ---- Sheet 3 ----
    s3: dict[int, list[str]] = {1: [text_cell("A1", "阈值扫描与 F1 / 精确率 / 召回率", 1)]}
    s3[2] = [image_cell("阈值与F1分析", "A2", charts["threshold"])]
    hrow = 20
    c3 = ["阈值", "精确率", "召回率", "F1", "准确率", "TP", "FP", "TN", "FN"]
    s3[hrow] = [text_cell(f"{col_letter(i)}{hrow}", h, 2) for i, h in enumerate(c3, 1)]
    for i, e in enumerate(infer["thresholdCurve"], start=hrow + 1):
        s3[i] = [num_cell(f"{col_letter(j)}{i}", e[k]) for j, k in enumerate(
            ["threshold", "precision", "recall", "f1", "accuracy", "tp", "fp", "tn", "fn"], 1)]
    s3[64] = [text_cell("A64", "异常分数分布（按真值着色）", 1)]
    s3[65] = [image_cell("阈值与F1分析", "A65", charts["score"])]

    sheets = [
        ("训练概览与损失", sheet_xml(s1, {"A": 28, "B": 88, "C": 14, "D": 16, "E": 14, "F": 14, "G": 16},
                                 {27: png_size(charts["loss"])[1] * 0.75 + 6,
                                  53: png_size(charts["contact"])[1] * 0.75 + 6})),
        ("100张推理明细", sheet_xml(s2, {"A": 8, "B": 16, "C": 22, "D": 8, "E": 8, "F": 13, "G": 9, "H": 12,
                                     "I": tw / 7 + 2}, s2_heights)),
        ("阈值与F1分析", sheet_xml(s3, {"A": 14, "B": 12, "C": 12, "D": 12, "E": 12, "F": 9, "G": 9, "H": 9, "I": 9},
                                {2: png_size(charts["threshold"])[1] * 0.75 + 6,
                                 65: png_size(charts["score"])[1] * 0.75 + 6})),
    ]

    ct = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Default Extension="png" ContentType="image/png"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        '<Override PartName="/xl/cellimages.xml" ContentType="application/vnd.wps-officedocument.cellimage+xml"/>',
    ]
    for i in range(1, len(sheets) + 1):
        ct.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                  'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
    ct.append("</Types>")

    wb = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
          '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>']
    wbr = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
           '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for i, (name, _) in enumerate(sheets, start=1):
        wb.append(f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>')
        wbr.append(f'<Relationship Id="rId{i}" '
                   'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                   f'Target="worksheets/sheet{i}.xml"/>')
    wb.append("</sheets></workbook>")
    wbr.append(f'<Relationship Id="rId{len(sheets) + 1}" '
               'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>')
    wbr.append(f'<Relationship Id="rIdCellImages" Type="{CELL_IMAGE_REL}" Target="cellimages.xml"/></Relationships>')

    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="3"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="13"/><color rgb="FF1F4E79"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/></patternFill></fill></fills>'
        '<borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border>'
        '<border><left style="thin"><color rgb="FFD9D9D9"/></left><right style="thin"><color rgb="FFD9D9D9"/></right>'
        '<top style="thin"><color rgb="FFD9D9D9"/></top><bottom style="thin"><color rgb="FFD9D9D9"/></bottom><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="5">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        '<xf numFmtId="0" fontId="2" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyAlignment="1" applyBorder="1">'
        '<alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="10" fontId="2" fillId="2" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1"/>'
        '</cellXfs></styleSheet>'
    )

    ci = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
          f'<etc:cellImages xmlns:etc="{CELL_IMAGES_NS}" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
          'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing">']
    cir = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
           '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for idx, img in enumerate(images, start=1):
        ci.append(
            '<etc:cellImage><xdr:pic><xdr:nvPicPr>'
            f'<xdr:cNvPr id="{idx}" name="{img.image_id}"/>'
            '<xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr></xdr:nvPicPr><xdr:blipFill>'
            f'<a:blip r:embed="{img.rid}"/><a:stretch><a:fillRect/></a:stretch></xdr:blipFill><xdr:spPr>'
            f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{img.w * EMU_PER_PX}" cy="{img.h * EMU_PER_PX}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln w="9525"><a:noFill/></a:ln>'
            '</xdr:spPr></xdr:pic></etc:cellImage>'
        )
        cir.append(f'<Relationship Id="{img.rid}" '
                   'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
                   f'Target="media/dispimg{idx}.png"/>')
    ci.append("</etc:cellImages>")
    cir.append("</Relationships>")

    entries = {
        "[Content_Types].xml": "".join(ct),
        "_rels/.rels": ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
                        '</Relationships>'),
        "xl/workbook.xml": "".join(wb),
        "xl/_rels/workbook.xml.rels": "".join(wbr),
        "xl/styles.xml": styles,
        "xl/cellimages.xml": "".join(ci),
        "xl/_rels/cellimages.xml.rels": "".join(cir),
    }
    for i, (_, xml) in enumerate(sheets, start=1):
        entries[f"xl/worksheets/sheet{i}.xml"] = xml
    for i, img in enumerate(images, start=1):
        entries[f"xl/media/dispimg{i}.png"] = img.data

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content.encode("utf-8") if isinstance(content, str) else content)
    return validate_xlsx(out_path, images)


def validate_xlsx(path: Path, images: list[CellImage]) -> dict:
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        ct = zf.read("[Content_Types].xml").decode("utf-8")
        assert "application/vnd.wps-officedocument.cellimage+xml" in ct
        wb_rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        assert any(r.attrib.get("Type") == CELL_IMAGE_REL for r in wb_rels)
        ci = ET.fromstring(zf.read("xl/cellimages.xml"))
        ci_rels = {r.attrib["Id"]: r.attrib["Target"] for r in ET.fromstring(zf.read("xl/_rels/cellimages.xml.rels"))}
        id_to_rid = {}
        for pic in ci.findall(f".//{{{CELL_IMAGES_NS}}}cellImage"):
            c = pic.find(f".//{{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}}cNvPr")
            b = pic.find(f".//{{http://schemas.openxmlformats.org/drawingml/2006/main}}blip")
            id_to_rid[c.attrib["name"]] = b.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"]
        used = []
        for name in names:
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                sheet = ET.fromstring(zf.read(name))
                ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                for c in sheet.findall(f".//{ns}c"):
                    f = c.find(f"{ns}f")
                    if f is not None and f.text and "_xlfn.DISPIMG" in f.text:
                        mm = re.search(r'DISPIMG\("(ID_[0-9A-F]+)",1\)', f.text)
                        assert mm and c.attrib.get("r")
                        used.append(mm.group(1))
        assert len(used) == len(images) and set(used) == set(id_to_rid)
        for i, img in enumerate(images, start=1):
            assert ci_rels[img.rid] == f"media/dispimg{i}.png"
            assert zf.read(f"xl/{ci_rels[img.rid]}") == img.data
        return {"images": len(images), "formula_cells": len(used), "zip_entries": len(names)}


def main() -> None:
    train = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))
    infer = json.loads(INFER_JSON.read_text(encoding="utf-8"))
    font = load_font(12)
    thumbs = [render_thumbnail(s, font) for s in infer["samples"]]
    charts = {
        "loss": render_loss_curve(train, font),
        "threshold": render_threshold_curve(infer, font),
        "score": render_score_distribution(infer, font),
        "contact": render_contact_sheet(thumbs, font),
    }
    result = build_xlsx(train, infer, thumbs, charts, OUT_XLSX)
    m = infer["metrics"]
    print(f"AUROC={m['imageAuroc']} F1={m['bestF1']} acc={m['accuracy']} pixelAUROC={m['pixelAuroc']} "
          f"({m['tp']}/{m['tp']+m['fp']+m['tn']+m['fn']})")
    print(f"xlsx: {OUT_XLSX} ({OUT_XLSX.stat().st_size / 1024:.1f} KB)")
    print(f"validated: {result['formula_cells']} DISPIMG cells, {result['images']} PNGs, {result['zip_entries']} entries")


if __name__ == "__main__":
    main()
