---
name: training-dataset-import
description: 把合成或已有 X-AnyLabeling 数据写入工控机 MariaDB 数据集库（training_* 表），含合成字符数据生成、框外像素清理与批量入库。当需要新增/批量导入训练数据集、复现 vit-dataset-gen 管线时使用。不负责标注界面与模型训练。
---

# 训练数据集导入（写入 MariaDB training_* 表）

把 X-AnyLabeling 格式的数据（自建、外部标注、合成生成）批量写入工控机 MariaDB 的数据集库，
让软件「训练 → 数据集管理器」直接可见、可标注、可导出。

## 什么时候用

- 手上有一批带 `imageData` 的 x-anylabeling JSON，要变成软件里的一个数据集；
- 需要生成字符级合成数据（ViT 训练用）；
- 数据库里数据集/图片数量与文件夹不一致，需要核对口径。

不适用：在界面里手工标注（走数据集管理器）、训练/推理、导出 YOLO/COCO（走界面导出）。

## 铁律

1. **标注 JSON 必须保留 `imageData`**（强制规范，任何情况都不裁剪、不省略，哪怕占空间）。
2. 图片按 `(dataset_id, sha256)` 去重，重复插入必须被忽略，不能产生重复样本。
3. 直接写库时必须同步维护：`training_image.annotated=1`、`training_annotation`（`shape_count`）、
   `training_dataset_class`、`training_dataset.image_count/updated_at`，否则界面统计与筛选会错。
4. 缩略图（`training_image_thumb`）**不需要**预生成：`/api/images/{id}/thumb` 首次访问会自动生成并回写。
5. 不要改运行中软件的内存配置；本流程只写数据库，不改 `SystemSetting.json`。
6. 数据库连接、表结构以 `JustSmart.App/DatasetWeb/DatasetStore.cs` 为准；改库前先看代码，别凭记忆写 DDL。
7. 合成数据部署与运行一律用**纯 ASCII 路径**（`D:\JustSmartAuto\...`），中文路径经 HTTP Shell 会损坏。

## 环境与连接

| 项 | 值 |
|---|---|
| 工控机 | `192.168.1.99`，HTTP Shell `http://192.168.1.99:10022`（见 `http-shell-ipc-powershell` 技能） |
| Python | 工控机 `C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe`（3.13） |
| 已装依赖 | numpy、opencv-python、pillow、PyMySQL |
| 未装工具 | tectonic / poppler / ghostscript / mysql 客户端（**LaTeX 方案不可用，见下**） |
| 数据库 | `127.0.0.1:8306`，`justsmart/justsmart`，库 `edge_intelligence` |
| 配置来源 | `C:\JustSmart\Configs\SystemSetting.json` → `InspectionReport.Host/Port/User/Password/Database` |
| 数据集服务 | `http://127.0.0.1:18090`（`/api/datasets`，Token 默认为空） |

## 表结构（MariaDB 版，与代码一致）

```
training_dataset(id, name UNIQUE, description, default_tool, image_count, created_at, updated_at, deleted)
training_dataset_class(id, dataset_id, name, tool, color, sort_order, UNIQUE(dataset_id,name))
training_image(id, dataset_id, source_path, sha256, width, height, size_bytes, mime, data LONGBLOB,
               imported_at, annotated, split, camera, UNIQUE(dataset_id,sha256))
training_annotation(id, image_id UNIQUE, dataset_id, xany_json_gz LONGBLOB, shape_count,
                    classify_label, saved_at, saved_by)
training_image_thumb(image_id PK, width, height, data MEDIUMBLOB)
training_task(...)
```

- `default_tool` / `tool` 取值：`classify` / `locate` / `segment`（非法值按 `locate` 归一化）。
- 默认颜色：classify `#1ba27a`、segment `#ed6262`、locate `#2c78ed`。
- 时间戳统一为**毫秒** Unix 时间（`DatasetStore.NowMs()`）。
- `xany_json_gz` 是标准 gzip（.NET `GZipStream` 可解），内容是完整 x-anylabeling JSON 字符串。

## 标注 JSON 形态

```json
{
  "version": "3.2.1",
  "flags": {"classify": "", "tool_version": "1.0"},
  "shapes": [
    {"label": "轴", "score": null, "points": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]],
     "group_id": 0, "description": "char_0", "difficult": false,
     "shape_type": "rotation",
     "flags": {"tool": "locate"}, "attributes": {"tool": "locate", "color": "#2c78ed"},
     "kie_linking": [], "direction": 0}
  ],
  "imagePath": "",
  "imageData": "<base64 PNG/JPG>",
  "imageHeight": 88, "imageWidth": 640
}
```

- 只用 `imageData`，**不写 `imagePath` 路径依赖**。
- `rotation` 用 4 点轴对齐矩形；`polygon` 用 N 点；`circle` 用 `[cx,cy,r]`。

## 流程 A：已有 X-AnyLabeling JSON 批量入库

脚本：`scripts/import_to_mariadb.py`

```powershell
# 1) 上传到 ASCII 目录（先建目录，见 http-shell-ipc-powershell）
#    curl.exe -X POST http://192.168.1.99:10022/rfb/file/upload -F "file=@..." -F "path=D:/JustSmartAuto/<dir>/xxx.py"

# 2) 远端执行（必须指定 UTF-8，否则中文只显示乱码）
& Invoke-RemotePowerShell.ps1 -Url "http://192.168.1.99:10022" -Timeout 120 `
  -WorkDir "D:\JustSmartAuto\<dir>" `
  -Command '[Console]::OutputEncoding=[Text.Encoding]::UTF8; $env:PYTHONIOENCODING="utf-8"; python import_to_mariadb.py --input output --suffix _cleaned --dataset-name "xxx_20261208" 2>&1; Write-Output ("EXIT=" + $LASTEXITCODE)'

# 3) 先试运行看文件名匹配：--suffix 只导入指定后缀，避免 cleaned/原始/扰动重复入库
#    需要扰动样本时：--include-augment
```

要点：

- `--suffix _cleaned` 用于只导入清理后的文件；不加后缀会把原始图一起入库（sha 不同，会变成双份）。
- 同名数据集**复用**（`deleted=0`），重复导入按 sha 去重，可安全重跑。
- `--camera` 可写相机名；合成数据留空。

## 流程 B：合成字符数据生成（ViT）

脚本：`scripts/generate_synthetic_data.py` + `scripts/postprocess_clean.py` + `strings.md`

```powershell
python generate_synthetic_data.py strings.md output     # 每行一个字符串
python postprocess_clean.py output -v                   # 清理框外残留像素，产出 *_cleaned.json
python import_to_mariadb.py --input output --suffix _cleaned --dataset-name "ViT合成字符_YYYYMMDD"
```

渲染方案（与参考实现 `Reference/vit-dataset-gen` 的差异，必须知道）：

- 原实现 `tectonic → PDF → sips(PNG)` 只适用于 macOS 且有网；
- 工控机无 tectonic，tectonic 首次编译还要联网拉 TeX 包，**不能照搬**；
- 现实现用 Pillow + FreeType 加载 `C:\Windows\Fonts\simsun.ttc`，按 80×80（全角）/40×80（半角）格子居中绘制；
- **OpenCV 连通域 bbox 算法保持原样**（阈值 250 反相二值化 + 3×3 开闭运算 + 8 连通合并笔画），
  标注框精度由连通域决定，与排版方式无关；
- 字体查找顺序：脚本目录 `fonts\simsun.ttc` → `fonts\simsun.ttf` → `C:\Windows\Fonts\simsun.ttc`。

产物：`output/<安全文件名>.png` + `.json`（含 imageData），清理后多一份 `_cleaned.json`。

## 校验（必做）

```sql
SELECT id,name,default_tool,image_count FROM training_dataset WHERE deleted=0 ORDER BY id DESC;
SELECT i.id,i.width,i.height,i.mime,i.annotated,a.shape_count,LENGTH(a.xany_json_gz)
FROM training_image i JOIN training_annotation a ON a.image_id=i.id WHERE i.dataset_id=<id>;
SELECT name,tool,color FROM training_dataset_class WHERE dataset_id=<id> ORDER BY sort_order;
```

再用服务接口确认软件侧可见（应与库内一致）：

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:18090/api/datasets" -TimeoutSec 10
```

对 `xany_json_gz` 做一次解压抽查，确认 `imageData` 非空：

```python
import gzip, json
d = json.loads(gzip.decompress(gz).decode("utf-8"))
assert d.get("imageData"), "imageData 丢失"
```

## 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| 导入后图片数比文件多一倍 | 原始与 `_cleaned` 都入库 | 加 `--suffix _cleaned` |
| 界面缩略图 500 | 原图格式不被浏览器/GDI+ 支持 | 入库前转 PNG/JPEG |
| `image_count` 与实际不符 | 绕过软件直接写库未回写 | 按上一节 SQL 重算并 `UPDATE training_dataset` |
| 单条 BLOB 写入失败 | MariaDB `max_allowed_packet` 限制 | 大图转 JPEG 并按需缩放，或调大服务端包上限 |
| 中文乱码 | PowerShell 5.1 默认 GBK 输出 | `[Console]::OutputEncoding=[Text.Encoding]::UTF8` + `PYTHONIOENCODING=utf-8` |
| 数据集接口 404/连不上 | 数据集服务未启动（仅管理员可见/启动失败回退本机） | 查 18090 监听与软件日志，不影响库内数据 |
| 合成字被裁切 | 半角字符超出 40px 格宽 | 调小 `FONT_SIZE` 或加宽 `HALF_WIDTH`，重跑生成后核对 bbox 宽 |

## 相关代码

- 表结构与插入口径：`JustSmart.App/DatasetWeb/DatasetStore.cs`
- 扫描导入/缩略图/超大图压缩：`JustSmart.App/DatasetWeb/DatasetWebTasks.cs`
- 标注保存与 imageData 约定：`JustSmart.App/DatasetWeb/DatasetWebHandlers.cs`、`Static/annotator.html`
- 参考实现（LaTeX 版，仅存档）：`Reference/vit-dataset-gen/vit-dataset-gen-code/`
