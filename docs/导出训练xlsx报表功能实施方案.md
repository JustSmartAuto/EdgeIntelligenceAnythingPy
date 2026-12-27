# 导出训练 xlsx 报表功能实施方案

> 来源整理：[摸鱼笔记[15]-xlsx单元格嵌入图片 - qsBye - 博客园](https://www.cnblogs.com/qsbye/p/23702100)（SingleFile 快照保存于 2026-12-27 17:16:06）。
> 方案目标：把博客中「仅用标准库生成 Office Open XML + ZIP、以 WPS `DISPIMG` 将图片内嵌到单元格」的做法落地到本项目，用于导出**训练 xlsx 报表**——在同一份表格中同时呈现训练损失/验证指标等结构化数据，以及测试集图片推理效果图、损失曲线、混淆矩阵、热力图等可视化图片。
> 适用范围：`TrainingWeb` 训练页（分类 CNN/ViT、定位 Grid-CNN/NanoDet-Plus、分割 U-Net-lite/NanoSAM）、训练历史列表、`src/edgeintel_dataset_service` 本地服务端。

---

## 1. 背景与目标

### 1.1 现状与痛点

项目已有完整的训练历史与可视化基础，但缺少「一份可归档、可打印、可发给客户」的训练报表：

| 已有能力 | 代码位置 | 现状 |
| --- | --- | --- |
| 逐 epoch 训练记录 | `TrainingWeb/js/model-classify.js`、`model-detect.js`、`model-segment.js` | 分类写入 `{epoch, loss, valAccuracy, valF1}`；定位写入 `valMAP50`；分割写入 `valDice`；训练结束经 `training-history.js` 的 `saveRun` 存入服务端 SQLite（`database.py` 的 `history_json`） |
| 训练历史查询与下载 | `TrainingWeb/js/training-history.js`、`src/edgeintel_dataset_service/server.py`（`/api/training-runs`） | DTO 仅返回 `historyLength`、`metrics`、`config`、`classes`、`status`，不导出逐 epoch 明细与图片 |
| 曲线/混淆矩阵绘制 | `TrainingWeb/js/plot.js` | `Plot.drawLines`、`Plot.drawConfusion`、`Plot.canvasPngBase64` 已可直接产出 PNG base64；画布为 `train.html` 的 `#lossChart`、`#metricChart`、`#confusion` |
| 预览与推理效果图 | `TrainingWeb/js/heatmap-preview.js`、`TrainingWeb/predict.html`（`#view`）、`src/edgeintel_dataset_service/inference.py` | 热力图、分割掩码、推理标注图均以 canvas / base64 形式存在，没有落入报表 |

报表需要同时包含「训练损失等数据」与「测试集图片推理效果图」。如果用常见的浮动图片（`xdr:twoCellAnchor`）贴在表格上方，图片与对应数据行之间没有稳定绑定关系，**筛选、排序、插入行、打印时容易错位**。而训练报表恰恰需要按样本行逐条对应推理效果图，因此选用博客中的 **WPS `DISPIMG` 单元格图片方案**。

### 1.2 目标

1. 新增「导出训练报表 xlsx」功能：一键生成包含训练概览、逐 epoch 损失与指标、测试集推理效果图、混淆矩阵与热力图的 `.xlsx`。
2. 所有图片以 `DISPIMG` 公式**归属于单元格**，随行筛选/排序/插入行移动，不依赖浮动锚点。
3. 生成器**零第三方 Excel 库依赖**（沿用项目 Python 标准库栈），不引入 EPPlus/NPOI/ClosedXML/openpyxl。
4. 内置结构校验与内容校验，保证「ZIP 里有图片」不等于「报表可用」，必须验证完整引用链。
5. 兼容现有 `training-runs` 存储与前端交互，不破坏已有模型导出（3 个文件）流程。

---

## 2. 参考方案原理（博客核心结论）

### 2.1 两种嵌图方案

| 方案 | 实现方式 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 浮动图片 | `xl/drawings/drawingN.xml` + `xdr:twoCellAnchor` | Excel、WPS 普遍支持 | 图片浮在单元格上方，筛选、排序或插入行后容易错位 |
| 单元格图片 | `xl/cellimages.xml` + `=_xlfn.DISPIMG("ID_xxx",1)` | 图片归属于单元格，随行列移动，WPS 原生支持 | 属于 WPS 私有扩展，需同时维护多处包结构 |

**关键认知**：`DISPIMG` 的关键不是把图片文件放进 ZIP，而是建立完整引用链：

```
单元格 <f>_xlfn.DISPIMG("ID_xxx",1)</f>
   └─ ID_xxx ─→ xl/cellimages.xml 中 <xdr:cNvPr name="ID_xxx">
                   └─ <a:blip r:embed="rIdN"/>
                       └─ xl/_rels/cellimages.xml.rels 中 rIdN
                           └─ Target="media/dispimgN.png" ─→ 图片二进制
```

此外还要由 `[Content_Types].xml`、`xl/_rels/workbook.xml.rels` 声明部件与工作簿关系，缺一处即可能不显示。

### 2.2 xlsx 包内结构

xlsx 本质是按 OPC 组织的 ZIP 包，加入单元格图片后涉及五处结构：

```text
[Content_Types].xml                  # 增加 cellimages Override 与图片扩展名 Default
_rels/.rels
xl/
  workbook.xml
  _rels/workbook.xml.rels            # 增加 cellImage 关系
  styles.xml
  cellimages.xml                     # 图片 ID、显示尺寸(EMU)与关系 ID
  _rels/cellimages.xml.rels          # 关系 ID → 图片二进制
  media/
    dispimg1.png
    dispimg2.png
  worksheets/
    sheet1.xml                       # 目标单元格写入 DISPIMG 公式
    _rels/sheet1.xml.rels
```

### 2.3 五处关键 XML

**(1) `xl/cellimages.xml`（图片元数据）**

```xml
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<etc:cellImages xmlns:etc="http://www.wps.cn/officeDocument/2017/etCustomData"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing">
  <etc:cellImage>
    <xdr:pic>
      <xdr:nvPicPr>
        <xdr:cNvPr id="1" name="ID_xxxxxxxx"/>
        <xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr>
      </xdr:nvPicPr>
      <xdr:blipFill>
        <a:blip r:embed="rId1"/><a:stretch><a:fillRect/></a:stretch>
      </xdr:blipFill>
      <xdr:spPr>
        <a:xfrm><a:off x="0" y="0"/><a:ext cx="2286000" cy="1714500"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        <a:noFill/><a:ln w="9525"><a:noFill/></a:ln>
      </xdr:spPr>
    </xdr:pic>
  </etc:cellImage>
</etc:cellImages>
```

约束：
- 命名空间**只在 `etc:cellImages` 根节点声明一次**，内部节点不要重复声明，否则部分 WPS 版本解析失败；
- `<xdr:cNvPr name="ID_xxx">` 与单元格公式中的图片 ID 对应；
- `<a:blip r:embed="rId1">` 指向图片关系文件；
- `<a:ext cx cy>` 为显示尺寸，单位 EMU（`1 px = 9525 EMU`，96 DPI）。

**(2) `xl/_rels/cellimages.xml.rels`（图片关系）**

```xml
<Relationship Id="rId1"
  Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
  Target="media/dispimg1.png"/>
```

**(3) `[Content_Types].xml`（内容类型）**

```xml
<Override PartName="/xl/cellimages.xml"
  ContentType="application/vnd.wps-officedocument.cellimage+xml"/>
<Default Extension="png" ContentType="image/png"/>
```

使用 JPEG/BMP 时也要补对应 `Default Extension`（`image/jpeg`、`image/bmp`）。

**(4) `xl/_rels/workbook.xml.rels`（工作簿关系）**

```xml
<Relationship Id="rIdCellImages"
  Type="http://www.wps.cn/officeDocument/2020/cellImage"
  Target="cellimages.xml"/>
```

生成前扫描已有关系 ID；若 `rIdCellImages` 已被占用，在末尾追加 `X` 直到唯一。

**(5) 目标单元格 `xl/worksheets/sheetN.xml`**

```xml
<c r="B2" s="12" t="str">
  <f>_xlfn.DISPIMG("ID_XXXXXXXX",1)</f>
  <v>=DISPIMG("ID_XXXXXXXX",1)</v>
</c>
```

改写公式时保留 `r` 坐标与 `s` 样式属性；`t="str"` 表示公式结果为字符串，`<v>` 仅缓存占位，WPS 打开后按公式重新渲染图片。

### 2.4 图片尺寸解析

单元格图片尺寸使用 EMU，按 96 DPI 换算：`(pxW * 9525, pxH * 9525)`。不引入 PIL/ImageSharp 等图像库，直接读取文件头获取宽高，解析失败回退 `240×180`。

| 格式 | 文件识别 | 宽高位置 | 字节序 |
| --- | --- | --- | --- |
| PNG | `89 50 4E 47` | IHDR 数据，偏移 16/20 | **大端** |
| JPEG | `FF D8 FF` | 扫描 `FFC0/FFC2` 段，偏移 +5/+7 | 大端 |
| BMP | `42 4D` | BITMAPINFOHEADER 偏移 18/22 | 小端 |

PNG 宽高最易写错：四字节必须按大端组合 `(b16<<24)|(b17<<16)|(b18<<8)|b19`；误按小端会得到 1 像素，图片在表格中几乎不可见。

---

## 3. 本项目数据接入设计

### 3.1 数据来源与字段映射

报表由「训练运行元数据 + 逐 epoch 历史 + 测试集样本推理结果 + 可视化图片」四部分组成：

| 报表区块 | 数据来源 | 关键字段 |
| --- | --- | --- |
| 训练概览 | `GET /api/training-runs` 的 DTO（`training_run_dto`） | `name/task/arch/status/createdAt/classes/config/metrics.best/dataSplit` |
| 训练损失与指标明细 | `database.py` 的 `history_json`（前端 history 数组） | 分类 `epoch,loss,valAccuracy,valF1`；定位 `epoch,loss,valMAP50`；分割 `epoch,loss,valDice` |
| 测试集推理效果图 | 训练页测试集评估 / 推理管理器 `predict.html` / `inference.py` | `sampleName, trueLabel, predLabel, confidence, iou/dice, imageData(base64)` |
| 曲线/混淆矩阵/热力图 | `Plot.canvasPngBase64` 作用于 `#lossChart`、`#metricChart`、`#confusion`、`#heatmapCanvas` | PNG base64 字符串 |

任务指标列按 `task` 动态选择：分类输出 `valAccuracy / valF1`，定位输出 `valMAP50`，分割输出 `valDice`；不可用的列写 `—`，不填 0 以免误导。

### 3.2 前端接入点

- `TrainingWeb/train.html` 的 `exportPanel` 增加按钮 `<button id="exportXlsx">导出训练报表（xlsx）</button>`，与现有 `#save`（导出模型 3 个文件）并列；
- `TrainingWeb/js/training-history.js` 的 `saveBlob` 可直接复用，新增 `exportReport(runId, options)` 调用后端接口；训练历史列表每条记录增加「导出报表」操作；
- 图片采集统一走 `Plot.canvasPngBase64(canvas)`，测试集推理效果图在评估完成后按「每类若干 + 全部错误样本优先」抽样，避免一次塞入上千张大图；
- 选项：包含曲线图（默认开）、包含混淆矩阵（默认开）、测试集效果图样本上限（默认 24，最大 60）、缩略图最长边（默认 320 px）。

### 3.3 推荐技术路线

| 路线 | 实现 | 优点 | 缺点 |
| --- | --- | --- | --- |
| **A（推荐）后端 Python 标准库生成器** | `src/edgeintel_dataset_service/xlsx_report.py`，`zipfile` + `xml.etree.ElementTree`，前端 POST JSON 报表载荷，后端返回 `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet` | 零第三方依赖，与 `inference.py`（Pillow/numpy）同栈；多工作表、关系 ID 冲突、UTF-8 与校验都在一处处理；可按 `runId` 从 SQLite 补全 history | 需新增 1 个 API |
| B 纯前端 JS 生成器 | `TrainingWeb/js/xlsx-report.js`，自行拼 ZIP（STORE 模式）或引入压缩库 | 离线可用、无需后端 | 需额外处理 ZIP CRC32/UTF-8 与大量 base64 内存占用；与后端校验逻辑重复 |

**选择路线 A**：前端只负责收集 canvas base64 与评估明细，后端负责 XML/ZIP 组装与校验。这样既保留博客「仅用标准库」的最小依赖原则，又便于写自动化测试。

---

## 4. 训练报表结构与单元格布局

### 4.1 Sheet 1：`训练概览`

| 单元格 | 内容 | 说明 |
| --- | --- | --- |
| `A1` | 训练报表标题 | 如 `训练报表 · <run.name>` |
| `A3:B3` | 任务类型 / 模型架构 / 状态 / 创建时间 / 训练轮次 | 来自 run DTO |
| `A10:B10` | 关键指标（分类准确率/mAP@0.5/Dice、macro-F1、最优 epoch） | 来自 `metrics.best` 与 `history` 计算 |
| `A16:B16` | 数据集划分与类别清单 | `config.dataSplit`、`classes` |
| `A22:B22` | 报表生成时间、兼容性提示 | 注明「单元格图片请使用 WPS 查看」 |

### 4.2 Sheet 2：`训练损失与指标`

- `A1:F1` 表头：`epoch / loss / valAccuracy / valF1 / valMAP50 / valDice`（按任务裁剪列）；
- `A2:F{N+1}`：逐 epoch 数值，`loss` 保留 6 位小数，指标保留 4 位；
- `A{N+3}` 起为「损失与指标曲线」标题，**`B{N+4}` 嵌入损失曲线 PNG**（由 `#lossChart` 导出），**`B{N+20}` 嵌入指标曲线 PNG**（由 `#metricChart` 导出）；
- 行高与列宽按第 5 节公式设置，保证图片完整落在单元格内。

### 4.3 Sheet 3：`测试集推理效果图`

每行对应一条测试样本，图片单元格使用 `DISPIMG`：

| 列 | 字段 | 示例 |
| --- | --- | --- |
| A | 序号 | 1 |
| B | 样本名 | `sheet_metal_test_good_003.png` |
| C | 真实标签 | `good` |
| D | 预测标签 | `ng` |
| E | 置信度 / IoU / Dice | `0.932` |
| F | 判定 | `正确` / `误判` |
| G | 推理说明 | 检测框数、缺陷类别等 |
| **H** | **推理效果图（单元格内嵌）** | `=DISPIMG("ID_...",1)` |

- 误判样本优先排前，便于审阅；
- `H` 列宽按缩略图宽度设置（如 `320 px → 46` 字符宽），对应行高按缩略图高度设置（如 `240 px → 180 pt`）；
- 若存在多张图（原图 + 叠加图 + 热力图），依次占 `H/I/J` 列，各自独立 `ID_xxx` 与 `rIdN`。

### 4.4 Sheet 4：`可视化附件`

| 单元格 | 内容 |
| --- | --- |
| `B2` | 混淆矩阵图（`#confusion` 导出） |
| `B20` | 固定样本热力图预览（`#heatmapCanvas` 导出） |
| `A1:G16` | 混淆矩阵数值表（分类任务） |

### 4.5 尺寸与行列换算

```text
1 px = 9525 EMU (96 DPI)
1 pt = 12700 EMU  →  行高(pt) = 图片高(px) * 9525 / 12700 ≈ 图片高(px) * 0.75
列宽(字符) ≈ 图片宽(px) / 7 + 2
```

图片先按 `maxEdge`（默认 320 px）等比缩放再写入 `xl/media/`，`a:ext cx/cy` 填缩放后的 EMU 尺寸；行高上限为 409 pt，超出时须同步缩小 `maxEdge`。

---

## 5. 实施方案

### 5.1 数据契约（前端 → 后端）

```json
{
  "runId": "run_20261227_001",
  "title": "安全带织带缺陷分类训练报表",
  "overview": {
    "task": "classify", "arch": "cnn", "status": "success",
    "createdAt": "2026-12-27 16:40:00", "classes": ["good", "ng"],
    "config": {"epochs": 30, "dataSplit": {"mode": "ratio", "trainCount": 640, "testCount": 160}},
    "metrics": {"best": {"valAccuracy": 0.9632, "valF1": 0.9588}}
  },
  "history": [
    {"epoch": 1, "loss": 0.6842, "valAccuracy": 0.7125, "valF1": 0.6901}
  ],
  "images": {
    "lossCurve": "iVBORw0KGgo...",
    "metricCurve": "iVBORw0KGgo...",
    "confusion": "iVBORw0KGgo...",
    "heatmap": "iVBORw0KGgo..."
  },
  "testSamples": [
    {
      "name": "sheet_metal_test_ng_012.png",
      "truth": "ng", "pred": "good", "score": 0.412,
      "verdict": "误判", "note": "",
      "imageData": "iVBORw0KGgo..."
    }
  ],
  "options": {"maxEdge": 320, "maxSamples": 24, "includeImages": true}
}
```

约束：`imageData` 可为带 `data:image/png;base64,` 前缀或纯 base64；支持 PNG/JPEG/BMP；`history` 为空时后端按 `runId` 从 `database.py` 补全；`overview` 为空时按 `runId` 从 `training_run_dto` 补全。

### 5.2 模块设计

新增 `src/edgeintel_dataset_service/xlsx_report.py`：

| 组件 | 职责 |
| --- | --- |
| `image_size(data: bytes) -> tuple[int,int]` | 读 PNG/JPEG/BMP 文件头取宽高，失败回退 `(240, 180)` |
| `scale_dimensions(w, h, max_edge)` | 等比缩放并计算 `(pxW, pxH, emuW, emuH, rowPt, colWidth)` |
| `CellImage` | `{sheet, cell, data, ext, width_px, height_px}`；分配唯一 `ID_<uuid4 hex>` 与 `rIdN` |
| `WorkbookBuilder` | 生成 `[Content_Types].xml`、`_rels/.rels`、`xl/workbook.xml`、`workbook.xml.rels`、`styles.xml`、各 `sheetN.xml` 与 `sheetN.xml.rels` |
| `DispImgInjector.inject(entries, images)` | 写入 `media/`、`cellimages.xml`、`cellimages.xml.rels`，补内容类型与工作簿关系，最后改写目标单元格 |
| `export_training_report(payload, out_path)` | 组装报表各 sheet、汇总 `CellImage`、调用注入器、写 ZIP |
| `validate_xlsx(path, expected_images)` | 结构校验 + 引用链一致性校验 + 图片二进制一致性校验 |

### 5.3 生成顺序

1. 构建内存字典 `entries: dict[str, bytes | str]`，先生成基础 OOXML 部件（内容类型、包关系、工作簿、样式）；
2. 按 `overview / history / testSamples / 可视化附件` 生成 `sheet1.xml..sheet4.xml` 与各自空的 `sheetN.xml.rels`；
3. 汇总所有工作表的 `CellImage`，调用 `DispImgInjector.inject(entries, images)`；
4. 对全部 XML 做转义与 UTF-8 编码，一次性写入 `zipfile.ZipFile(..., ZIP_DEFLATED)`；
5. 调用 `validate_xlsx` 自检，失败则删除临时文件并抛错；
6. 通过 HTTP 以附件形式返回（文件名 `训练报表_<run.name>_yyyyMMdd_HHmmss.xlsx`）。

### 5.4 `DispImgInjector.inject` 详细步骤

1. 为每张图片分配文件内唯一 `ID_<GUID>` 与递增 `rIdN`；
2. 解码 base64、读取真实像素并按 `maxEdge` 缩放（>320 px 时可用 Pillow 等比缩略，避免报表体积过大；不缩放时直接写入原始字节）；
3. 写入 `xl/media/dispimgN.<ext>`，在 `cellimages.xml` 中追加 `<etc:cellImage>`，`<a:ext cx/cy>` 填 EMU 显示尺寸；
4. 在 `xl/_rels/cellimages.xml.rels` 追加 `rIdN → media/dispimgN.<ext>`；
5. 向 `[Content_Types].xml` 补 `cellimages.xml` Override 与实际扩展名 Default（去重）；
6. 向 `xl/_rels/workbook.xml.rels` 补唯一 `rIdCellImages*` 关系；
7. 解析 `workbook.xml` 与 `workbook.xml.rels`，建立「工作表名 → `sheetN.xml`」映射，**按属性名读取 `Id` 与 `Target`**（不得假定属性顺序固定），再按工作表分组只改写对应单元格；
8. 改写单元格时清理旧子节点但保留 `r` 与 `s` 属性，写入 `<f>_xlfn.DISPIMG("ID_xxx",1)</f>` 与 `<v>=DISPIMG("ID_xxx",1)</v>`，并设置 `t="str"`。

### 5.5 后端 API 与前端调用

新增 `src/edgeintel_dataset_service/server.py` 路由：

```text
POST /api/training-runs/{id}/report.xlsx   # 按 runId 从数据库补全 history/overview，body 为图片与 samples
POST /api/reports/training-xlsx            # 直接提交完整 TrainingReportPayload
```

前端 `TrainingWeb/js/xlsx-report.js`（或并入 `training-history.js`）：

```js
async function exportReport(runId, options) {
  const payload = {
    runId,
    overview: await fetchRunOverview(runId),
    history: collectHistory(runId),
    images: {
      lossCurve: Plot.canvasPngBase64(document.getElementById("lossChart")),
      metricCurve: Plot.canvasPngBase64(document.getElementById("metricChart")),
      confusion: Plot.canvasPngBase64(document.getElementById("confusion")),
      heatmap: Plot.canvasPngBase64(document.getElementById("heatmapCanvas")),
    },
    testSamples: collectTestSampleImages(options.maxSamples),
    options,
  };
  const resp = await fetch(apiUrl("/api/training-runs/" + encodeURIComponent(runId) + "/report.xlsx"), {
    method: "POST", headers: authHeaders(), body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).error || "HTTP " + resp.status);
  saveBlob(await resp.blob(), "训练报表_" + runId + ".xlsx");
}
```

---

## 6. 踩坑记录与训练报表特化注意

### 6.1 原博客踩坑表

| 现象 | 根因与处理 |
| --- | --- |
| 单元格坐标丢失、表格错位，图片不显示 | `XElement.RemoveAll()` 会连同属性一起删除，`r` 坐标也被清掉；清理子节点后显式写回 `r` 和 `s` |
| 所有图片都不显示，单元格中没有公式 | 按工作表分组时提前把图片字典 key 全部 `Remove`，后续循环得到空集合；改为逐组处理，只删除已改写的 key |
| 图片显示为极小的点 | PNG 的 IHDR 宽高误按小端解析；改为大端读取 |
| 部分 WPS 版本无法打开 | `cellimages.xml` 内部重复声明命名空间；只在根节点声明一次 |
| 工作表与图片对应错误 | 用固定属性顺序的正则解析 `workbook.xml.rels`；改为按属性名读取 `Id` 与 `Target` |

排障原则：沿「单元格公式 → 图片 ID → 关系 ID → 图片二进制 → 内容类型」引用链逐层检查，而不是只检查 ZIP 里是否存在图片文件。

### 6.2 本项目特化项

- **XML 转义**：样本名、类别名、备注可能含 `& < > "`，所有文本值必须经 `xml.sax.saxutils.escape` / `quoteattr`；工作表名禁用 `: \ / ? * [ ]` 且不超过 31 字符；
- **图片体积**：24 张 320 px PNG 约 2~6 MB；默认抽样「全部误判 + 每类 2 张正确样本」，超过 `maxSamples` 截断并在概览页注明抽样规则；
- **重复图片**：同一张图（如同一混淆矩阵）被多处引用时，二进制可复用但 `ID_xxx` 与 `rIdN` 必须各自独立分配或不重复引用，避免 ID 冲突；
- **行高限制**：单行行高上限 409 pt，超出时缩小 `maxEdge`，否则图片被裁切；
- **缓存占位 `<v>`**：保持 `=DISPIMG("ID_xxx",1)` 形式，Excel 侧显示为文本公式属于预期行为；
- **空图片降级**：无图片时回退纯文本报表，不创建 `cellimages.xml` 与 `media/` 部件，保证 Excel 全版本可打开。

---

## 7. 验证与验收

### 7.1 结构校验（无需打开 WPS）

把 xlsx 当 ZIP 解开，确认存在 `xl/cellimages.xml`、`xl/_rels/cellimages.xml.rels`、`xl/media/dispimg*`，并确认：

- `[Content_Types].xml` 含 `cellimage` Override 与图片扩展名 Default；
- `xl/_rels/workbook.xml.rels` 含 `http://www.wps.cn/officeDocument/2020/cellImage`；
- 所有关系 `Target` 指向的部件真实存在且扩展名与内容类型一致。

### 7.2 内容校验（引用链闭环）

```python
import re, zipfile, hashlib

def validate_chain(path: str, expected_images: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names = set(z.namelist())
        assert "xl/cellimages.xml" in names and "xl/_rels/cellimages.xml.rels" in names
        assert "http://www.wps.cn/officeDocument/2020/cellImage" in z.read("xl/_rels/workbook.xml.rels").decode()
        cellimages = z.read("xl/cellimages.xml").decode()
        rels = z.read("xl/_rels/cellimages.xml.rels").decode()
        rel_map = dict(re.findall(r'Id="([^"]+)"[^>]*Target="([^"]+)"', rels))
        ids = set(re.findall(r'<xdr:cNvPr[^>]*name="([^"]+)"', cellimages))
        embeds = dict(re.findall(r'<xdr:cNvPr[^>]*name="([^"]+)".*?<a:blip r:embed="([^"]+)"', cellimages, re.S))
        # 每个工作表单元格中的 DISPIMG ID 必须能在 cellimages 中找到
        for n in sorted(x for x in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", x)):
            sheet = z.read(n).decode()
            for img_id in re.findall(r'_xlfn\.DISPIMG\("([^"]+)",1\)', sheet):
                assert img_id in ids and img_id in embeds, (n, img_id)
                target = rel_map[embeds[img_id]]
                assert "xl/" + target in names, target
        # 图片二进制与原始一致
        for target in rel_map.values():
            data = z.read("xl/" + target)
            assert hashlib.sha256(data).digest() in {hashlib.sha256(b).digest() for b in expected_images.values()}
```

### 7.3 打开校验

在 WPS 中打开文件，验证：

1. `训练损失与指标` 的损失曲线、指标曲线在指定单元格完整显示；
2. `测试集推理效果图` 每条样本行右侧效果图与同行标签一致；
3. 执行**筛选（如只看「误判」）、排序、插入一行、打印预览**，确认图片跟随目标单元格移动；
4. Excel 兼容性按第 8 节说明执行，不把「Excel 能打开」作为图片渲染的验收条件。

### 7.4 测试用例

| 用例 | 输入 | 预期 |
| --- | --- | --- |
| 纯文本报表 | 无图片、有 history | 不生成 `cellimages.xml`，Excel/WPS 均可打开 |
| 单图最小样例 | 1 张 PNG → `B2` | 引用链闭环，`B2` 含 DISPIMG 公式，图片二进制一致 |
| 多工作表多图 | 曲线图 + 24 张测试集效果图 | 每个 ID 唯一、分组正确、行高列宽匹配 |
| 中文与特殊字符 | 类别名含 `&`、`<`、中文 | XML 解析通过、文本无乱码/破坏 |
| 损坏 base64 | 非法图片数据 | 返回明确错误，不写出半截 xlsx |
| 大图缩放 | 1680×945 截图 | 缩放至 `maxEdge`，行高不超 409 pt |

---

## 8. 限制与兼容性

- `DISPIMG` 是 **WPS 私有扩展**，不是通用 OOXML 单元格图片标准；WPS 原生支持，Excel 2016/2019 只能看到公式文本，不能渲染图片；Excel 2021+ 与 Office 365 的识别取决于具体版本与更新状态，部署前按实际客户端验证；
- 单元格图片按单元格大小显示，必须预先设置合适的列宽与行高；
- 图片 ID 只需在文件内唯一，每次导出重新分配 ID 与关系 ID，避免复用旧引用；
- 不应把「ZIP 中存在图片」当作成功标准，必须同时验证公式、ID、关系和内容类型；
- 如目标环境要求 Excel 全版本兼容，应改用浮动图片方案，或提供「CSV 明细 + 图片压缩包」降级导出。

---

## 9. 改动文件清单与分阶段实施

| 文件 | 改动 |
| --- | --- |
| `src/edgeintel_dataset_service/xlsx_report.py` | **新增**：报表构建、DISPIMG 注入、图片尺寸解析、校验 |
| `src/edgeintel_dataset_service/server.py` | 新增 `POST /api/training-runs/{id}/report.xlsx` 与 `POST /api/reports/training-xlsx` |
| `TrainingWeb/js/xlsx-report.js` | **新增**：采集 canvas/测试集图片、组装 payload、下载报表 |
| `TrainingWeb/train.html` | `exportPanel` 增加「导出训练报表（xlsx）」按钮与选项 |
| `TrainingWeb/js/training-history.js` | 训练历史列表增加「导出报表」入口 |
| `tests/test_xlsx_report.py` | **新增**：结构/内容/引用链/降级用例 |

阶段划分：

1. **P0 最小闭环**：`xlsx_report.py` 支持单图嵌入 `B2` + 标准库验证脚本（附录 Python 验证工程改造成 pytest 用例），在 WPS 中打开确认；
2. **P1 数据表与曲线**：接入 `history` 与 `Plot.canvasPngBase64` 的曲线/混淆矩阵图，完成 Sheet 1/2/4；
3. **P2 测试集效果图**：接入推理效果图列表，完成 Sheet 3 与抽样/缩放/行高联动；
4. **P3 UI 与验收**：接入训练页按钮与训练历史入口，完成筛选/排序/插入行/打印预览实测与兼容性说明。

---

## 附录 A：参考博客原文完整整理

> 以下为博客《摸鱼笔记[15]-xlsx单元格嵌入图片》正文与验证工程的完整转写（仅调整图片链接为本地资源、标题层级降一级），便于多年后按原实现复刻。

### 摘要
检测项清单等报表导出时，需要把工装摆放图、总成结构图一并写入 xlsx。普通浮动图片在筛选、排序、插入行和打印时容易错位，因此项目采用 WPS 的 `DISPIMG` 单元格图片方案。实现仅使用 .NET 标准库，直接生成 Office Open XML 与 ZIP 包，不依赖 EPPlus、NPOI 或 ClosedXML。本文记录包内结构、图片关系、像素尺寸解析和联调问题，便于后续复刻。

### 声明
本文内容由 AI 辅助生成，已经人工审核和编辑。
「本文是项目的记忆存档，力求以高信息密度记录关键细节，便于多年后复刻项目。」

### 背景与目标
检测项清单导出后通常还要翻阅、筛选和打印。如果把图片作为浮动对象贴在表格上方，图片与对应数据行之间没有稳定关系，插入行、调整筛选条件或重新排序后就可能偏离原位置。
本项目要求图片归属于目标单元格，能够随单元格移动和缩放，同时不引入第三方 Excel 库。实现位置为：

```text
Your.App/XlsxExporter.cs
```
导出器负责生成完整的 xlsx2007 文件，并在已有表格结构上补入 WPS 单元格图片所需的 XML 部件。

### 两种嵌图方案

| 方案 | 实现方式 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 浮动图片 | xl/drawings/drawingN.xml + xdr:twoCellAnchor | Excel、WPS 普遍支持 | 图片浮在单元格上方，筛选、排序或插入行后容易错位 |
| 单元格图片 | xl/cellimages.xml + =_xlfn.DISPIMG("ID_xxx",1) | 图片归属于单元格，随行、列移动，WPS 原生支持 | 属于 WPS 私有扩展，需要同时维护多处包结构 |
````

````本项目选择 `DISPIMG`。它的关键不是把图片文件放进 ZIP，而是建立“单元格公式 → 图片 ID → 图片关系 → 图片二进制”的完整引用链。
参考实现：`Reference/cameratinymes/src/cameratinymes/wpsdispimg.py`。

### xlsx 包内结构
xlsx 本质上是遵循 OPC 组织的 ZIP 包。加入单元格图片后，相关文件如下：

```text
[Content_Types].xml                 # 增加 cellimages Override 和图片扩展名 Default
_rels/.rels
xl/
  workbook.xml
  _rels/workbook.xml.rels           # 增加 cellimage 关系
  styles.xml
  cellimages.xml                    # 图片 ID、显示尺寸与关系 ID
  _rels/cellimages.xml.rels         # 关系 ID 指向图片二进制
  media/
    dispimg1.png
    dispimg2.png
  worksheets/
    sheet1.xml                      # 目标单元格写入 DISPIMG 公式
    _rels/sheet1.xml.rels
```
需要同时处理五处结构，缺少任意一处都可能导致 WPS 不显示图片。

#### 图片元数据
`xl/cellimages.xml` 保存图片 ID、显示尺寸和图片关系：

```text
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<etc:cellImages xmlns:etc="http://www.wps.cn/officeDocument/2017/etCustomData"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing">
  <etc:cellImage>
    <xdr:pic>
      <xdr:nvPicPr>
        <xdr:cNvPr id="1" name="ID_xxxxxxxx"/>
        <xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr>
      </xdr:nvPicPr>
      <xdr:blipFill>
        <a:blip r:embed="rId1"/><a:stretch><a:fillRect/></a:stretch>
      </xdr:blipFill>
      <xdr:spPr>
        <a:xfrm><a:off x="0" y="0"/><a:ext cx="2286000" cy="1714500"/></a:xfrm>
        <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
        <a:noFill/><a:ln w="9525"><a:noFill/></a:ln>
      </xdr:spPr>
    </xdr:pic>
  </etc:cellImage>
</etc:cellImages>
```
注意：

- 命名空间只在 `etc:cellImages` 根节点声明一次，内部节点不要重复声明，否则部分 WPS 版本会解析失败；

- `<xdr:cNvPr name="ID_xxx">` 与单元格公式中的图片 ID 对应；

- `<a:blip r:embed="rId1">` 指向图片关系文件；

- `<a:ext cx cy>` 是图片显示尺寸，单位为 EMU。

#### 图片关系
`xl/_rels/cellimages.xml.rels` 将关系 ID 映射到实际图片：

```text
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
                Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
                Target="media/dispimg1.png"/>
</Relationships>
```

#### 内容类型
`[Content_Types].xml` 需要声明单元格图片部件以及实际使用的图片格式：

```text
<Override PartName="/xl/cellimages.xml"
          ContentType="application/vnd.wps-officedocument.cellimage+xml"/>
<Default Extension="png" ContentType="image/png"/>
```
使用 JPEG、BMP 等格式时，也要补充对应的 `Default Extension`。

#### 工作簿关系
`xl/_rels/workbook.xml.rels` 增加工作簿到 `cellimages.xml` 的关系：

```text
<Relationship Id="rIdCellImages"
              Type="http://www.wps.cn/officeDocument/2020/cellImage"
              Target="cellimages.xml"/>
```
生成前需要扫描已有关系 ID；如果 `rIdCellImages` 已被占用，就在末尾追加 `X`，直到得到唯一 ID。

#### 目标单元格
原单元格可能已有样式或文本，改写公式时应保留 `r` 坐标和 `s` 样式属性：

```text
<c r="B2" s="12" t="str">
  <f>_xlfn.DISPIMG("ID_XXXXXXXX",1)</f>
  <v>=DISPIMG("ID_XXXXXXXX",1)</v>
</c>
```
`t="str"` 表示公式结果为字符串。`<v>` 只是缓存占位，WPS 或兼容的 Excel 打开文件后会重新解析公式并渲染图片。

### 导出器实现

#### 对外接口

```text
// 纯文本表格
XlsxExporter.Export(path, sheetName, headers, rows);

// 多工作表，每个工作表可携带自己的 DISPIMG 图片
XlsxExporter.ExportMulti(path, new[] {
    (sheetName, headers, rows, (IList<DispImage>)null),
    ("工装与总成结构图", new[]{"图片位置","内容"}, displayRows, dispImgs)
});

// 文本工作表加图片工作表
XlsxExporter.ExportWithImages(
    path, "检测项清单", headers, rows,
    "工装与总成结构图",
    ("B2", fixtureImagePath),
    ("E2", assemblyImagePath));
```
`DispImage` 包含以下字段：

| 字段 | 含义 |
| --- | --- |
| Cell | 目标单元格，例如 B2 |
| Data | 图片二进制内容 |
| Extension | png、jpg 等扩展名 |
| Sheet | 所属工作表；为空时写入第一个工作表 |
``
``

``

``
````

``
#### 生成顺序
`ExportMulti` 先构建内存中的 `Dictionary<string, byte[]> entries`，再一次性写入 `ZipArchive`：

1. 生成 `[Content_Types].xml`、`_rels/.rels`、`xl/workbook.xml` 及其关系、`xl/styles.xml`；

1. 为每个工作表生成 `xl/worksheets/sheetN.xml` 和空的 `sheetN.xml.rels`；

1. 汇总所有工作表的图片，调用 `InjectDispImg(entries, images)`；

1. 将全部部件写入 xlsx 文件。

#### 图片注入
`InjectDispImg` 按以下步骤补齐引用链：

1. 为每张图片分配唯一的 `ID_<GUID>` 和 `rIdN`；

1. 写入 `xl/media/dispimgN.<ext>`，读取图片真实像素并计算显示尺寸；

1. 生成 `xl/cellimages.xml` 和 `xl/_rels/cellimages.xml.rels`；

1. 向 `[Content_Types].xml` 补充内容类型；

1. 向 `xl/_rels/workbook.xml.rels` 补充 cellimage 关系；

1. 解析 `workbook.xml` 及其关系文件，建立“工作表名 → sheetN.xml”映射，再按工作表分组改写目标单元格。
解析关系时不能假定 `<Relationship>` 的 `Id` 一定位于 `Target` 之前。XML 属性顺序没有业务含义，逐个属性解析比固定顺序的正则更可靠。

### 图片尺寸解析
单元格图片尺寸使用 EMU，按 96 DPI 换算：

```text
// 1 px = 9525 EMU
return (pxW * 9525, pxH * 9525);
```
项目没有使用 PIL、ImageSharp 等图像库，而是直接读取文件头获取宽高。解析失败时回退到 `240×180`。

| 格式 | 文件识别 | 宽高位置 | 字节序 |
| --- | --- | --- | --- |
| PNG | 89 50 4E 47 | IHDR 数据，偏移 16/20 | 大端 |
| JPEG | FF D8 FF | 扫描 FFC0/FFC2 段，偏移 +5/+7 | 大端 |
| BMP | 42 4D | BITMAPINFOHEADER 偏移 18/22 | 小端 |
``

``
````

``PNG 宽高最容易写错：四个字节必须按大端组合，例如宽度为 `(b16<<24)|(b17<<16)|(b18<<8)|b19`。如果按小端解析，最终图片可能被解释为 1 像素，打开表格后几乎不可见。

### 踩坑记录

| 现象 | 根因与处理 |
| --- | --- |
| 单元格坐标丢失、表格错位，图片不显示 | XElement.RemoveAll() 会连同属性一起删除，r 坐标也被清掉；清理子节点后显式写回 r 和 s |
| 所有图片都不显示，单元格中没有公式 | 按工作表分组时提前把图片字典 key 全部 Remove，后续循环得到空集合；改为逐组处理，只删除已改写的 key |
| 图片显示为极小的点 | PNG 的 IHDR 宽高误按小端解析；改为大端读取 |
| 部分 WPS 版本无法打开 | cellimages.xml 内部重复声明命名空间；只在根节点声明一次 |
| 工作表与图片对应错误 | 用固定属性顺序的正则解析 workbook.xml.rels；改为按属性名读取 Id 与 Target |
````````

``

``

``````这些问题表面上都表现为“图片没出来”，实际可能分别位于单元格坐标、工作表映射、图片尺寸或 XML 兼容性环节。排障时应沿引用链逐层检查，而不是只检查图片文件是否存在。

### 调用方与输出位置
调用方位于：

```text
Your.App/WPFForm/InspectionItemChecklistWindow.cs
```
检测项清单导出规则如下：

- 输出目录为 `D:\Your\SeatBeltInspection`，不存在时自动创建；

- 文件名为 `检测项清单_yyyyMMdd_HHmmss.xlsx`；

- 图片工作表名为 `工装与总成结构图`，A1、B1 为说明表头；

- 优先把“工装摆放图”写入 `B2`，不足两张时追加“总成结构图”到 `E2`；

- 没有可嵌入图片时回退到 `Export(...)`，只生成纯文本表格，不创建 cellimages 部件。

### 验证方法

#### 结构校验
无需打开 WPS，先把 xlsx 当作 ZIP 解开，确认存在：

```text
xl/cellimages.xml
xl/_rels/cellimages.xml.rels
xl/media/dispimg*
```
同时确认：

- `[Content_Types].xml` 含有 `cellimage`；

- `xl/_rels/workbook.xml.rels` 含有 `http://www.wps.cn/officeDocument/2020/cellImage`；

- 图片关系的目标文件真实存在，扩展名与内容类型一致。

#### 内容校验
检查 `xl/worksheets/sheetN.xml`，目标单元格应包含：

```text
<f>_xlfn.DISPIMG("ID_...",1)</f>
```
该 ID 必须能在 `cellimages.xml` 中找到，对应 `r:embed` 又必须能在 `cellimages.xml.rels` 中找到。

#### 打开校验
WPS 可直接显示图片；兼容的 Excel 版本可识别 `_xlfn.DISPIMG`。最终还应实际执行筛选、排序、插入行和打印预览，确认图片跟随目标单元格，而不只是打开时位置正确。
工控机上的实测输出为：

```text
D:\Your\SeatBeltInspection\verify_export.xlsx
```

### 限制与注意事项

- `DISPIMG` 是 WPS 私有扩展，不是通用 OOXML 单元格图片标准；WPS 原生支持，Excel 2016/2019 只能看到公式文本，不能渲染图片；

- Excel 2021 及以上对 `_xlfn.DISPIMG` 的识别仍取决于具体版本与更新状态，Office 365 还可能需要启用相关功能，部署前应按实际客户端验证；

- 单元格图片按单元格大小显示，需要预先设置合适的列宽和行高；

- 图片 ID 只需在文件内唯一，每次导出重新分配 ID 和关系 ID，避免复用旧引用；

- 不应把“ZIP 中存在图片”当作成功标准，必须同时验证公式、ID、关系和内容类型；

- 如果目标环境要求 Excel 全版本兼容，应改用浮动图片或重新评估兼容性要求。

### Python 标准库验证工程
使用 uv 创建无第三方依赖的测试工程：

```text
uv init --bare --name xlsx-embedded-images xlsx-embedded-images
cd xlsx-embedded-images
```
将以下代码保存为 `main.py`。默认读取工程上一级的 `annotation_2026-10-31_105047.png`，把图片嵌入 `B2`，生成 `embedded-image.xlsx`，并自动检查 ZIP、公式、关系和图片内容。

```text
import struct
import sys
import zipfile
from pathlib import Path

def png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("仅支持 PNG 图片")
    return struct.unpack(">II", data[16:24])

def write_xlsx(image_path: Path, output_path: Path) -> None:
    image_data = image_path.read_bytes()
    width, height = png_size(image_data)
    image_id = "ID_TEST_IMAGE_1"
    entries = {
        "[Content_Types].xml": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
  <Override PartName="/xl/cellimages.xml" ContentType="application/vnd.wps-officedocument.cellimage+xml"/>
</Types>""",
        "_rels/.rels": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>""",
        "xl/workbook.xml": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="嵌入图片" sheetId="1" r:id="rId1"/></sheets>
</workbook>""",
        "xl/_rels/workbook.xml.rels": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rIdCellImages" Type="http://www.wps.cn/officeDocument/2020/cellImage" Target="cellimages.xml"/>
</Relationships>""",
        "xl/styles.xml": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
  <fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>
</styleSheet>""",
        "xl/worksheets/sheet1.xml": f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <cols><col min="1" max="1" width="20" customWidth="1"/><col min="2" max="2" width="90" customWidth="1"/></cols>
  <sheetData>
    <row r="1"><c r="A1" t="inlineStr"><is><t>图片</t></is></c><c r="B1" t="inlineStr"><is><t>{image_path.name}</t></is></c></row>
    <row r="2" ht="450" customHeight="1"><c r="B2" t="str"><f>_xlfn.DISPIMG("{image_id}",1)</f><v>=DISPIMG("{image_id}",1)</v></c></row>
  </sheetData>
</worksheet>""",
        "xl/worksheets/_rels/sheet1.xml.rels": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"/>""",
        "xl/cellimages.xml": f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<etc:cellImages xmlns:etc="http://www.wps.cn/officeDocument/2017/etCustomData" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing">
  <etc:cellImage><xdr:pic>
    <xdr:nvPicPr><xdr:cNvPr id="1" name="{image_id}"/><xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr></xdr:nvPicPr>
    <xdr:blipFill><a:blip r:embed="rId1"/><a:stretch><a:fillRect/></a:stretch></xdr:blipFill>
    <xdr:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width * 9525}" cy="{height * 9525}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln w="9525"><a:noFill/></a:ln></xdr:spPr>
  </xdr:pic></etc:cellImage>
</etc:cellImages>""",
        "xl/_rels/cellimages.xml.rels": """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/dispimg1.png"/>
</Relationships>""",
        "xl/media/dispimg1.png": image_data,
    }
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)

def validate_xlsx(path: Path, original_image: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        required = {
            "xl/cellimages.xml",
            "xl/_rels/cellimages.xml.rels",
            "xl/media/dispimg1.png",
        }
        assert required <= names
        sheet = archive.read("xl/worksheets/sheet1.xml").decode()
        cell_images = archive.read("xl/cellimages.xml").decode()
        workbook_rels = archive.read("xl/_rels/workbook.xml.rels").decode()
        assert '_xlfn.DISPIMG("ID_TEST_IMAGE_1",1)' in sheet
        assert 'name="ID_TEST_IMAGE_1"' in cell_images and 'r:embed="rId1"' in cell_images
        assert "http://www.wps.cn/officeDocument/2020/cellImage" in workbook_rels
        assert archive.read("xl/media/dispimg1.png") == original_image.read_bytes()

def main() -> None:
    project_dir = Path(__file__).resolve().parent
    image_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else project_dir.parent / "annotation_2026-10-31_105047.png"
    output_path = project_dir / "embedded-image.xlsx"
    write_xlsx(image_path, output_path)
    validate_xlsx(output_path, image_path)
    print(f"生成并校验成功：{output_path}")

if __name__ == "__main__":
    main()
```
运行：

```text
uv run python main.py
```
也可以显式指定其他 PNG 图片：

```text
uv run python main.py /path/to/image.png
```

### 效果图

![WPS 中的单元格嵌入图片效果图](assets/xlsx-dispimg/wps-cell-image-effect.png)
