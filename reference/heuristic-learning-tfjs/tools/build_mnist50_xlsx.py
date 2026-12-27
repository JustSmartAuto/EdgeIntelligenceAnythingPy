#!/usr/bin/env python3
"""Build an xlsx report for the 50-image MNIST HL prediction test.

Images are embedded *into cells* using WPS DISPIMG (xl/cellimages.xml + formula),
following docs/导出训练xlsx报表功能实施方案.md. Zero third-party Excel libraries;
Pillow is used only to render the prediction result PNG thumbnails.

Usage:
    /usr/bin/python3 tools/build_mnist50_xlsx.py
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import struct
import zipfile
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
INPUT_JSON = ROOT / "results" / "predict_50.json"
OUTPUT_XLSX = ROOT / "results" / "mnist50_predictions.xlsx"

EMU_PER_PX = 9525
EMU_PER_PT = 12700
CELL_IMAGES_NS = "http://www.wps.cn/officeDocument/2017/etCustomData"
CELL_IMAGE_REL = "http://www.wps.cn/officeDocument/2020/cellImage"


def load_font(size: int):
    for candidate in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_sample_image(sample: dict, rows: int, cols: int, font: ImageFont.FreeTypeFont) -> bytes:
    """Render 28x28 MNIST digit with prediction banner into one PNG."""
    scale = 4
    digit = Image.frombytes("L", (cols, rows), base64.b64decode(sample["pixels_base64"]))
    digit = digit.resize((cols * scale, rows * scale), Image.Resampling.NEAREST).convert("RGB")
    ok = sample["correct"]
    accent = (46, 125, 50) if ok else (198, 40, 40)
    w, h = 168, 196
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, w - 1, h - 1], outline=accent, width=3)
    draw.rectangle([3, 3, w - 4, 32], fill=accent)
    verdict = "OK" if ok else "WRONG"
    header = f"#{sample['index'] + 1:02d}  T:{sample['true_label']}  P:{sample['prediction']}  {verdict}"
    draw.text((9, 8), header, fill=(255, 255, 255), font=font)
    x0 = (w - digit.width) // 2
    y0 = 40 + (112 - digit.height) // 2
    canvas.paste(digit, (x0, y0))
    draw.line([(10, 158), (w - 11, 158)], fill=(220, 220, 220), width=1)
    top2 = ", ".join(f"{x['digit']}:{x['confidence'] * 100:.0f}%" for x in sample["top_k"][:2])
    draw.text((9, 164), f"conf {sample['confidence'] * 100:.1f}%", fill=(60, 60, 60), font=font)
    draw.text((9, 180), top2, fill=(90, 90, 90), font=font)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_overview_grid(data: dict, sample_images: list[bytes], font: ImageFont.FreeTypeFont) -> bytes:
    """Render a 10x5 contact sheet of all 50 prediction thumbnails."""
    cols, rows = 10, 5
    cell_w, cell_h = 64, 82
    w, h = cols * cell_w + 20, rows * cell_h + 46
    canvas = Image.new("RGB", (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "MNIST test[0..49] - Heuristic Learning v6_tuned", fill=(30, 30, 30), font=font)
    for idx, png in enumerate(sample_images):
        r, c = divmod(idx, cols)
        thumb = Image.open(io.BytesIO(png)).convert("RGB")
        thumb.thumbnail((56, 74), Image.Resampling.LANCZOS)
        x = 10 + c * cell_w + (cell_w - thumb.width) // 2
        y = 40 + r * cell_h + (cell_h - thumb.height) // 2
        canvas.paste(thumb, (x, y))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def render_confusion(data: dict, font: ImageFont.FreeTypeFont) -> bytes:
    """Render the 10x10 confusion matrix as a PNG."""
    cm = data["confusion"]
    max_v = max(max(row) for row in cm) or 1
    cell = 38
    left, top = 46, 42
    w, h = left + 10 * cell + 20, top + 10 * cell + 24
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "Confusion matrix (rows=true, cols=pred, n=50)", fill=(30, 30, 30), font=font)
    for d in range(10):
        draw.text((left + d * cell + 12, top - 20), str(d), fill=(50, 50, 50), font=font)
        draw.text((12, top + d * cell + 10), str(d), fill=(50, 50, 50), font=font)
    for r in range(10):
        for c in range(10):
            v = cm[r][c]
            intensity = int(255 - 210 * (v / max_v) ** 0.6) if v else 255
            x, y = left + c * cell, top + r * cell
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(intensity, intensity, intensity), outline=(210, 210, 210))
            if v:
                fg = (255, 255, 255) if intensity < 140 else (20, 20, 20)
                draw.text((x + 12, y + 10), str(v), fill=fg, font=font)
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def png_size(data: bytes) -> tuple[int, int]:
    """Read PNG IHDR width/height as big-endian uint32 (1 px = 9525 EMU)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    return (240, 180)


class CellImage:
    def __init__(self, sheet: str, cell: str, data: bytes, image_id: str, rid: str):
        self.sheet = sheet
        self.cell = cell
        self.data = data
        self.image_id = image_id
        self.rid = rid
        self.w, self.h = png_size(data)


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
        for i, (letter, w) in enumerate(col_widths.items(), start=1)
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


def build_xlsx(data: dict, sample_images: list[bytes], overview_png: bytes, confusion_png: bytes, out_path: Path) -> dict:
    font = load_font(13)
    images: list[CellImage] = []
    counter = {"n": 0}

    def register(sheet: str, cell: str, png: bytes) -> str:
        counter["n"] += 1
        n = counter["n"]
        image_id = f"ID_{hashlib.sha1(f'{sheet}!{cell}'.encode()).hexdigest()[:12].upper()}"
        rid = f"rId{n}"
        images.append(CellImage(sheet, cell, png, image_id, rid))
        return image_id

    def image_cell(sheet: str, ref: str, png: bytes, style: int = 3) -> str:
        image_id = register(sheet, ref, png)
        return (
            f'<c r="{ref}" s="{style}" t="str">'
            f'<f>_xlfn.DISPIMG("{image_id}",1)</f>'
            f'<v>=DISPIMG("{image_id}",1)</v></c>'
        )

    # ---- Sheet 1: overview ----
    s1_rows: dict[int, list[str]] = {}
    s1_rows[1] = [text_cell("A1", "MNIST 50 张预测测试报表 · Heuristic Learning (代码即策略)", 1)]
    overview_items = [
        ("策略版本", data["version"]),
        ("测试集", f"MNIST t10k [{data['start']}..{data['start'] + data['count'] - 1}]"),
        ("样本数", data["count"]),
        ("正确数", data["correct"]),
        ("误判数", data["count"] - data["correct"]),
        ("准确率", data["accuracy"]),
        ("方法", "TFJS 张量代数 + 16 维拓扑特征 + 显式规则守卫 + 确定性原型记忆（无神经网络 / 无梯度）"),
        ("代码提交", data.get("git_commit", "")),
        ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("查看提示", "单元格图片请使用 WPS 表格打开查看；Excel 会显示 DISPIMG 公式文本"),
    ]
    for i, (k, v) in enumerate(overview_items, start=3):
        row = [text_cell(f"A{i}", k, 2)]
        if k == "准确率":
            row.append(num_cell(f"B{i}", v, 4))
        elif isinstance(v, int):
            row.append(num_cell(f"B{i}", v))
        else:
            row.append(text_cell(f"B{i}", str(v)))
        s1_rows[i] = row
    s1_rows[14] = [text_cell("A14", "50 张预测结果总览（单元格内嵌）", 1)]
    s1_rows[15] = [image_cell("预测汇总", "A15", overview_png)]

    # ---- Sheet 2: 50 prediction details ----
    headers = ["序号", "真实标签", "预测标签", "置信度", "判定", "预测结果图（单元格内嵌）"]
    s2_rows: dict[int, list[str]] = {
        1: [text_cell(f"{col_letter(i)}1", h, 2) for i, h in enumerate(headers, start=1)]
    }
    for i, sample in enumerate(data["samples"]):
        r = i + 2
        s2_rows[r] = [
            num_cell(f"A{r}", i + 1),
            num_cell(f"B{r}", sample["true_label"]),
            num_cell(f"C{r}", sample["prediction"]),
            num_cell(f"D{r}", sample["confidence"]),
            text_cell(f"E{r}", "正确" if sample["correct"] else "误判", 2),
            image_cell("50张预测明细", f"F{r}", sample_images[i]),
        ]
    summary_row = data["count"] + 2
    s2_rows[summary_row] = [
        text_cell(f"A{summary_row}", "准确率", 1),
        num_cell(f"B{summary_row}", data["accuracy"], 4),
        text_cell(f"C{summary_row}", f"正确 {data['correct']}/{data['count']}", 2),
    ]
    img_w, img_h = png_size(sample_images[0])
    s2_heights = {r: img_h * 0.75 + 6 for r in range(2, data["count"] + 2)}

    # ---- Sheet 3: confusion matrix ----
    s3_rows: dict[int, list[str]] = {
        1: [text_cell("A1", "混淆矩阵（行=真实标签，列=预测标签）", 1)],
        2: [text_cell("A2", "true \\ pred", 2)] + [num_cell(f"{col_letter(c + 2)}2", c, 2) for c in range(10)],
    }
    for r in range(10):
        row = [num_cell(f"A{r + 3}", r, 2)]
        for c in range(10):
            row.append(num_cell(f"{col_letter(c + 2)}{r + 3}", data["confusion"][r][c]))
        s3_rows[r + 3] = row
    s3_rows[15] = [text_cell("A15", "混淆矩阵图（单元格内嵌）", 1)]
    s3_rows[16] = [image_cell("混淆矩阵", "A16", confusion_png)]

    sheets = [
        ("预测汇总", sheet_xml(s1_rows, {"A": 26, "B": 90}, {15: png_size(overview_png)[1] * 0.75 + 6})),
        ("50张预测明细", sheet_xml(s2_rows, {"A": 9, "B": 12, "C": 12, "D": 12, "E": 12, "F": img_w / 7 + 2}, s2_heights)),
        ("混淆矩阵", sheet_xml(s3_rows, {"A": 16, **{col_letter(c + 2): 8 for c in range(10)}}, {16: png_size(confusion_png)[1] * 0.75 + 6})),
    ]

    # ---- OOXML parts ----
    content_types = [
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
        content_types.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    content_types.append("</Types>")

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>',
    ]
    wb_rels = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
               '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">']
    for i, (name, _) in enumerate(sheets, start=1):
        workbook.append(f'<sheet name={quoteattr(name)} sheetId="{i}" r:id="rId{i}"/>')
        wb_rels.append(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
        )
    workbook.append("</sheets></workbook>")
    wb_rels.append(
        f'<Relationship Id="rId{len(sheets) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    wb_rels.append(f'<Relationship Id="rIdCellImages" Type="{CELL_IMAGE_REL}" Target="cellimages.xml"/>')
    wb_rels.append("</Relationships>")

    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="3">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="13"/><color rgb="FF1F4E79"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDDEBF7"/><bgColor indexed="64"/></patternFill></fill>'
        '</fills>'
        '<borders count="2">'
        '<border><left/><right/><top/><bottom/><diagonal/></border>'
        '<border><left style="thin"><color rgb="FFD9D9D9"/></left><right style="thin"><color rgb="FFD9D9D9"/></right>'
        '<top style="thin"><color rgb="FFD9D9D9"/></top><bottom style="thin"><color rgb="FFD9D9D9"/></bottom><diagonal/></border>'
        '</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="5">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        '<xf numFmtId="0" fontId="2" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyAlignment="1" applyBorder="1">'
        '<alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="10" fontId="2" fillId="2" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )

    cellimages = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        f'<etc:cellImages xmlns:etc="{CELL_IMAGES_NS}" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing">',
    ]
    cellimage_rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]
    for idx, img in enumerate(images, start=1):
        cellimages.append(
            '<etc:cellImage><xdr:pic><xdr:nvPicPr>'
            f'<xdr:cNvPr id="{idx}" name="{img.image_id}"/>'
            '<xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr>'
            '</xdr:nvPicPr><xdr:blipFill>'
            f'<a:blip r:embed="{img.rid}"/><a:stretch><a:fillRect/></a:stretch>'
            '</xdr:blipFill><xdr:spPr>'
            f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{img.w * EMU_PER_PX}" cy="{img.h * EMU_PER_PX}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            '<a:noFill/><a:ln w="9525"><a:noFill/></a:ln>'
            '</xdr:spPr></xdr:pic></etc:cellImage>'
        )
        cellimage_rels.append(
            f'<Relationship Id="{img.rid}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="media/dispimg{idx}.png"/>'
        )
    cellimages.append("</etc:cellImages>")
    cellimage_rels.append("</Relationships>")

    entries: dict[str, bytes | str] = {
        "[Content_Types].xml": "".join(content_types),
        "_rels/.rels": root_rels,
        "xl/workbook.xml": "".join(workbook),
        "xl/_rels/workbook.xml.rels": "".join(wb_rels),
        "xl/styles.xml": styles,
        "xl/cellimages.xml": "".join(cellimages),
        "xl/_rels/cellimages.xml.rels": "".join(cellimage_rels),
    }
    for i, (_, xml) in enumerate(sheets, start=1):
        entries[f"xl/worksheets/sheet{i}.xml"] = xml
    for i, img in enumerate(images, start=1):
        entries[f"xl/media/dispimg{i}.png"] = img.data

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content.encode("utf-8") if isinstance(content, str) else content)

    report = validate_xlsx(out_path, images)
    return report


def validate_xlsx(path: Path, images: list[CellImage]) -> dict:
    """Validate OOXML structure and the complete DISPIMG reference chain."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        ct = zf.read("[Content_Types].xml").decode("utf-8")
        assert "application/vnd.wps-officedocument.cellimage+xml" in ct
        assert '<Default Extension="png" ContentType="image/png"/>' in ct
        wb_rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        assert any(rel.attrib.get("Type") == CELL_IMAGE_REL for rel in wb_rels)

        ci = ET.fromstring(zf.read("xl/cellimages.xml"))
        ci_rels = {rel.attrib["Id"]: rel.attrib["Target"] for rel in ET.fromstring(zf.read("xl/_rels/cellimages.xml.rels"))}
        id_to_rid = {}
        for pic in ci.findall(f".//{{{CELL_IMAGES_NS}}}cellImage"):
            c_nv_pr = pic.find(f".//{{http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing}}cNvPr")
            blip = pic.find(f".//{{http://schemas.openxmlformats.org/drawingml/2006/main}}blip")
            id_to_rid[c_nv_pr.attrib["name"]] = blip.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"]

        used_ids = []
        formula_cells = 0
        for name in names:
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                sheet = ET.fromstring(zf.read(name))
                ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
                for cell in sheet.findall(f".//{ns}c"):
                    f = cell.find(f"{ns}f")
                    if f is not None and f.text and "_xlfn.DISPIMG" in f.text:
                        formula_cells += 1
                        m = re.search(r'DISPIMG\("(ID_[0-9A-F]+)",1\)', f.text)
                        assert m, f"bad DISPIMG formula in {name}: {f.text}"
                        used_ids.append(m.group(1))
                        assert cell.attrib.get("r"), "cell coordinate lost"

        assert len(used_ids) == len(images), f"formula count {len(used_ids)} != images {len(images)}"
        assert set(used_ids) == set(id_to_rid), "DISPIMG ID mismatch"
        for i, img in enumerate(images):
            target = ci_rels[img.rid]
            media = f"xl/{target}"
            assert media in names, f"missing media {media}"
            assert zf.read(media) == img.data, f"image binary mismatch for {media}"
            assert hashlib.sha256(img.data).hexdigest() == hashlib.sha256(zf.read(media)).hexdigest()
        assert formula_cells == len(images)
        return {"images": len(images), "formula_cells": formula_cells, "zip_entries": len(names)}


def main() -> None:
    data = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    font = load_font(13)
    sample_images = [render_sample_image(s, data["rows"], data["cols"], font) for s in data["samples"]]
    overview_png = render_overview_grid(data, sample_images, font)
    confusion_png = render_confusion(data, font)
    result = build_xlsx(data, sample_images, overview_png, confusion_png, OUTPUT_XLSX)
    print(f"accuracy: {data['accuracy'] * 100:.2f}% ({data['correct']}/{data['count']})")
    print(f"xlsx: {OUTPUT_XLSX} ({OUTPUT_XLSX.stat().st_size / 1024:.1f} KB)")
    print(f"validated: {result['formula_cells']} DISPIMG cells, {result['images']} embedded PNGs, "
          f"{result['zip_entries']} ZIP entries")


if __name__ == "__main__":
    main()
