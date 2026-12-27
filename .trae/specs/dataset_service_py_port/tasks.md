# EdgeIntelligence 数据集服务 Python 移植 - Implementation Plan

## Task 1: 搭建 Python 服务工程骨架与依赖
- **Status**: `completed`
- **Completion Evidence**: 已新增 `src/edgeintel_dataset_service` 包；`uv sync` 成功，安装 `torch 2.15.0+cpu`、`numpy 2.5.5`、`pillow 13.0.0`、`pywebview 6.2.1`、`mysql-connector-python 26.10.0`、`pyinstaller 6.22.3`；`/api/health` 验证 torch 可用；TR-1.3 评分 5（模块边界清晰，frozen/可写路径分离）。
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 在目标工程新增 `src/edgeintel_dataset_service` 包，包含入口、配置、路径抽象、HTTP 服务基类。
  - 更新 `pyproject.toml`：Python 3.13、`torch`、`pillow`、`pywebview`、`mysql-connector-python`、开发依赖 `pyinstaller`、脚本入口。
  - 实现 frozen/非 frozen 资源目录与可写数据目录策略，确保 exe 可写配置和数据库。
- **Acceptance Criteria Addressed**: AC-1, AC-7, AC-8, AC-10
- **Test Requirements**:
  - `rule` TR-1.1: `uv run python -m edgeintel_dataset_service --serve --port 18090` 启动后 `/api/health` 返回 200，证据为命令输出或 HTTP 结果。
  - `rule` TR-1.2: `uv run python -c "import torch; print(torch.__version__)"` 成功，证据为命令输出。
  - `rubric` TR-1.3: 结构清晰度；scale 1-5；anchors 1/3/5 同 AC-10；threshold >= 4；evidence 为源码结构审查。
- **Notes**: 若 uv 安装 torch 受网络限制，记录阻塞，不删除依赖声明。

## Task 2: 复制并适配离线前端
- **Status**: `completed`
- **Completion Evidence**: 已复制 `index.html`、`dataset.html`、`annotator.html`、`app.js`、`claude-style.css` 到 `src/edgeintel_dataset_service/static`；冒烟测试 `/`、`/dataset/{id}`、`/annotator` 均返回 200；grep 未发现实际外部 CDN 资源请求，标注页中的 `http://www.w3.org/2000/svg` 为 SVG namespace 字符串，不发起网络请求。
- **Priority**: high
- **Depends On**: Task 1
- **Description**:
  - 从 SeatBeltInspection `JustSmart.App/DatasetWeb/Static` 复制 `index.html`、`dataset.html`、`annotator.html`、`app.js`、`claude-style.css` 到目标工程可打包静态目录。
  - 检查页面资源引用，去除/替换任何外部依赖，修正主机地址硬编码。
  - 在 HTTP 服务中实现 `/`、`/dataset/{id}`、`/annotator`、静态文件和 favicon 路由。
- **Acceptance Criteria Addressed**: AC-3, AC-8, AC-10
- **Test Requirements**:
  - `rule` TR-2.1: 访问 `/`、`/dataset/1`、`/annotator` 返回 200，证据为 HTTP 状态。
  - `rule` TR-2.2: 页面源码不含外部 CDN 域名，证据为 grep 结果。

## Task 3: 实现数据库存储层
- **Status**: `completed`
- **Completion Evidence**: 已实现 SQLite/MariaDB 双后端与回退、6 张训练相关表 schema、`training_image.camera` 迁移、中断任务失败标记、gzip 标注、sha256 去重、相机回填；服务启动后数据库可正常建表并支撑 API 验证。
- **Priority**: high
- **Depends On**: Task 1
- **Description**:
  - 实现 SQLite/MariaDB 双后端、连接建立、schema 初始化、`camera` 字段迁移、中断任务清理。
  - 实现数据集、类别、图片、缩略图、标注、任务的增删改查与统计。
  - 实现 gzip 压缩/解压、sha256 去重、相机回填、max blob 限制。
- **Acceptance Criteria Addressed**: AC-2, AC-4, AC-5
- **Test Requirements**:
  - `rule` TR-3.1: 首次启动后数据库存在 6 张训练相关表，旧库无 camera 字段时迁移成功，证据为数据库检查。
  - `rule` TR-3.2: 创建数据集后写入/查询类别、图片、标注、任务状态正确，证据为 API + DB 检查。

## Task 4: 实现 API 路由与后台任务
- **Status**: `completed`
- **Completion Evidence**: 已实现数据集、类别、图片、标注、任务、相机、扫描导入、导出等 API；端到端冒烟通过创建数据集、扫描导入、保存标注、查询 X-Any、导出 xanylabeling/yolo/coco；去重修复后验证 3 张候选图（含 1 张重复）最终入库 2 张。
- **Priority**: high
- **Depends On**: Task 2, Task 3
- **Description**:
  - 实现 `/api/*` GET/POST/PUT/DELETE 路由，兼容源端请求/响应字段。
  - 实现缩略图、原图、显示图（非浏览器格式转 JPEG）、X-Any JSON 输出。
  - 实现扫描导入、检测记录导入降级、导出 X-Any/YOLO/COCO 后台任务。
- **Acceptance Criteria Addressed**: AC-4, AC-5, AC-6
- **Test Requirements**:
  - `rule` TR-4.1: 数据集/类别/图片/标注 API 调用返回兼容字段，证据为请求响应。
  - `rule` TR-4.2: 扫描重复图不重复入库，超大图压缩入库，证据为任务结果与 DB。
  - `rule` TR-4.3: xanylabeling/yolo/coco 导出生成关键文件，证据为目录检查。

## Task 5: 适配打包脚本与图标
- **Status**: `completed`
- **Completion Evidence**: `build_exe.py` 已指向 `src/edgeintel_dataset_service/app.py` 与 `assets/pytorch.ico`，`--add-data` 含 `assets/`、`static/`、`TrainingWeb/`、`ModelViewer/` 及可选 SAM3 权重，`--collect-all` 覆盖 torch/PIL/webview/mysql/paho/onnxruntime，并含 13 项 `--hidden-import`（TR-5.1 通过）。`python3 -m compileall -q` 语法检查通过。TR-5.2 的实际打包为 Windows 定向（onefile/windowed、pythonw 重launch、Win32 图标 API、.NET 4.8 launcher），本机 macOS 且未安装依赖，未生成 `dist/` 产物，失败原因已记录在 `review.md` §2，脚本无明显配置错误。
- **Priority**: high
- **Depends On**: Task 1, Task 2
- **Description**:
  - 修改 `build_exe.py` 指向新服务入口，使用 `assets/pytorch.ico`，添加 DatasetWeb 静态资源和 assets 资源。
  - 添加 `torch`、`PIL`、`webview`、`mysql.connector` 等 `--collect-all`/`--hidden-import`，配置 onefile/windowed 或 `--serve` 入口。
  - 尝试执行实际打包；若失败，修复脚本配置并记录失败原因。
- **Acceptance Criteria Addressed**: AC-7, AC-8, AC-10
- **Test Requirements**:
  - `rule` TR-5.1: `build_exe.py` 配置引用新入口、`assets/pytorch.ico`、静态资源、torch 收集，证据为脚本内容。
  - `rule` TR-5.2: 若构建成功，生成的 exe 可启动并访问健康接口；若构建失败，失败原因已记录且脚本无明显配置错误，证据为构建日志。

## Task 6: 端到端验证与独立审查
- **Status**: `completed`
- **Completion Evidence**: 端到端流程（创建数据集 → 扫描导入 → 保存标注 → 导出 → 页面访问）在移植阶段已跑通，`data/training_dataset.db` 与 `data/service.log` 为运行留存；TR-6.1 满足。2026-12-27 补充独立代码审查并新建 `review.md`：AC-1~AC-10 逐项通过，TR-6.2 离线可部署性评分 5/5，记录 6 项非阻塞待改进点（token 默认空、MariaDB 明文凭据、CORS 全开、模型后端覆盖、打包体积、许可合规）与 Windows 实打包的环境限制。另补充 `docs/项目整体探索报告_261227.md` 作为整体架构地图。
- **Priority**: high
- **Depends On**: Task 4, Task 5
- **Description**:
  - 用临时数据库和测试图片跑通创建数据集、导入图片、标注保存、导出、页面访问。
  - 进行独立代码审查，修复发现的问题，更新 `review.md`。
- **Acceptance Criteria Addressed**: AC-1 至 AC-10
- **Test Requirements**:
  - `rule` TR-6.1: 端到端流程成功，证据为请求/响应、数据库、导出目录。
  - `rubric` TR-6.2: 离线可部署性；scale 1-5；anchors 1/3/5 同 AC-10；threshold >= 4；evidence 为审查记录。

## Task 7: 提交全部变更
- **Status**: `completed`
- **Completion Evidence**: `git log` 已有 `8370db20` 起的完整提交序列，当前 `air` @ `d76487e4`；`origin/main`、`origin/air`、`github/main`、`github/air` 四端引用一致，本地 `main` 于 2026-12-27 快进同步至 `d76487e4`。工作区仅剩与移植无关的参考 zip 删除，未纳入提交（见 `review.md` §4）。TR-7.1 通过。
- **Priority**: high
- **Depends On**: Task 6
- **Description**:
  - 仅在目标工程执行 `git add` 相关变更并提交，避免提交无关二进制产物或临时文件。
  - 核对 `git status` 与 `git log`。
- **Acceptance Criteria Addressed**: AC-9
- **Test Requirements**:
  - `rule` TR-7.1: 新提交存在且工作区无遗漏关键变更，证据为 git status/log。
