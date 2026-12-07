# EdgeIntelligence 数据集服务 Python 移植 - Product Requirements Document

## Overview
- **Summary**: 在 `d:/JustStupid/edgeintelligence边缘智能_2611220841` 中新增一个可通过 `uv run` 运行、并由 PyInstaller 打包为独立 Windows exe 的数据集服务，复刻 SeatBeltInspection 主程序中“连接数据集数据库”和“数据集标注”功能。
- **Purpose**: 让边缘智能工程脱离 C# WPF 主程序，独立提供训练数据集管理、图片入库、标注编辑与导出能力，并保持 PyTorch 运行时依赖。
- **Target Users**: 现场调试/算法人员，需要在工控机或开发机上离线管理训练数据集与标注。

## Goals
- 提供 Python 3.13 + uv + PyInstaller 打包的独立 exe 服务。
- 复刻数据集数据库连接、SQLite/MariaDB 初始化、图片/标注/类别/任务等数据能力。
- 复用 SeatBeltInspection 的离线前端页面，提供数据集列表、详情、标注编辑界面。
- 支持扫描导入、缩略图/显示图生成、标注保存/删除、X-AnyLabeling/YOLO/COCO 导出。
- 打包产物使用 `assets/pytorch.ico` 作为图标，并包含 PyTorch 运行时。

## Non-Goals
- 不移植 SeatBeltInspection 的 WPF 主窗口、检测流程、PLC、训练管理器训练页面或改善报告完整功能。
- 不修改 SeatBeltInspection 源工程。
- 不保证与现场检测记录数据库完全打通；检测记录导入在缺少报表库配置时以明确失败降级处理。
- 不新增云端或外部 CDN 依赖；前端必须离线可用。

## Background & Context
- 目标工程当前包含 `pyproject.toml`、`build_exe.py`、`TrainingWeb`、模型资料和 `assets/pytorch.ico`，但没有实际 `src` 服务代码；`build_exe.py` 仍引用旧的 `src/svgoverlay/app.py`。
- 源功能位于 `d:/JustSmart/261010优易达松原安全带/CodeBase/SeatBeltInspection_2611161017/JustSmart.App/DatasetWeb`，核心文件包括 `DatasetWebServer.cs`、`DatasetWebHandlers.cs`、`DatasetStore.cs`、`DatasetWebTasks.cs`、`DatasetWebModels.cs` 和 `Static/` 页面。
- 既有经验：PyInstaller 打包需要区分只读资源目录（`_MEIPASS`）和可写用户数据目录；图标、静态资源、动态导入模块必须在 `build_exe.py` 显式声明。

## Functional Requirements
- **FR-1**: 启动一个 HTTP 服务，默认监听 `18090`，支持配置文件覆盖端口、绑定地址、局域网访问、token、数据库路径、导出根目录、扫描根目录、缩略图尺寸；局域网绑定失败自动回退本机。
- **FR-2**: 默认使用 SQLite 数据库，路径默认可写目录下的 `training_dataset.db`；若配置 MariaDB 连接信息则优先 MariaDB，连接/初始化失败回退 SQLite，运行过程中不切换后端。
- **FR-3**: 数据库 schema 与源端兼容：`training_dataset`、`training_dataset_class`、`training_image`、`training_annotation`、`training_image_thumb`、`training_task`，并对旧库自动补齐 `camera` 字段。
- **FR-4**: 启动时把未结束任务标记为失败；后台扫描/导入/导出任务通过任务表轮询状态。
- **FR-5**: 提供与前端兼容的 API：数据集、类别、图片列表/删除、缩略图/原图/显示图/X-Any JSON、相机列表、标注保存/删除、任务状态、扫描导入、导出；静态页面 `/`、`/dataset/{id}`、`/annotator` 正常访问。
- **FR-6**: 复制并服务 SeatBeltInspection `DatasetWeb/Static` 的离线页面，不依赖外部 CDN。
- **FR-7**: 扫描导入支持递归遍历图片，按 sha256 + dataset 去重；图片过大时压缩转换为可入库 JPEG；自动识别相机名；支持日期过滤。
- **FR-8**: 标注保存兼容 X-AnyLabeling JSON，gzip 存储；删除标注同步清除已标注状态；分类标签支持 body 与 flags 来源。
- **FR-9**: 导出支持 X-AnyLabeling、YOLO、COCO，目录结构、`data.yaml`、标签映射、train/val/test 拆分与源端保持一致。
- **FR-10**: PyTorch 作为运行依赖进入工程与打包产物，并通过健康/环境接口暴露版本和可用性。
- **FR-11**: 默认以桌面窗口打开数据集服务页面；若桌面组件不可用或显式传 `--serve`，则作为纯 HTTP 服务运行并打印访问地址。
- **FR-12**: `build_exe.py` 适配新工程入口、资源目录、图标和依赖收集；`pyproject.toml` 使用 uv 管理 Python 3.13 与所需依赖。
- **FR-13**: 完成实现与验证后，在目标仓库提交全部变更。

## Non-Functional Requirements
- **NFR-1**: 代码兼容 Python 3.13，核心服务可在未安装 MariaDB/PyTorch 模型的环境中降级运行，但 PyTorch 包本身需在 uv 依赖中声明并可导入。
- **NFR-2**: 打包后的 exe 能正确定位内嵌静态资源与图标；配置、日志、数据库写入 exe 同级或用户可写目录。
- **NFR-3**: 前端请求和响应字段保持 camelCase，错误 JSON 使用 `error` 或 `message` 字段，兼容现有前端解析。
- **NFR-4**: 服务异常不得导致进程整体退出；后台任务失败应写入任务状态。

## Constraints
- **Technical**: Python 3.13、uv、PyInstaller、Windows x64；优先使用标准库 HTTP 服务与 sqlite3，图像处理使用 Pillow，桌面窗口使用 pywebview，MariaDB 使用纯 Python MySQL 驱动。
- **Business**: 仅修改目标工程；源工程只读参考；最终需 git commit 目标工程全部变更。
- **Dependencies**: `torch`、`pillow`、`pywebview`、`mysql-connector-python`、`pyinstaller`；如 uv 环境无法安装，需在结果中明确阻塞原因。

## Assumptions
- 目标机器可运行 `uv sync` 安装依赖；若 PyTorch 下载受网络限制，至少保证 `pyproject.toml`、`build_exe.py` 与源码配置正确，并记录实际构建结果。
- 现有 `DatasetWeb/Static` 页面可直接复制使用；若页面中存在主机地址硬编码，需在 Python 端做最小兼容修正。

## Acceptance Criteria

### AC-1: 目标工程存在可运行的 Python 数据集服务入口
- **Type**: `rule`
- **Given**: 目标工程已完成源码与依赖配置修改
- **When**: 在目标工程执行 `uv run python -m <服务模块>` 或等价入口
- **Then**: HTTP 服务启动，`/api/health` 返回 `status=ok` 并包含 baseUrl、启动时间、数据库路径/后端信息
- **Pass Condition**: 健康接口返回 200 且字段存在
- **Evidence**: 本地命令输出或 HTTP 请求结果

### AC-2: 数据库连接与 schema 初始化
- **Type**: `rule`
- **Given**: 无历史数据库
- **When**: 服务首次启动
- **Then**: 创建兼容源端的 6 张训练相关表，旧库自动补齐 `training_image.camera`，未完成任务被标记失败
- **Pass Condition**: SQLite/MariaDB 中存在表结构且启动无致命错误
- **Evidence**: 数据库检查表、启动日志

### AC-3: 前端页面离线可用
- **Type**: `rule`
- **Given**: 服务已启动
- **When**: 浏览器访问 `/`、`/dataset/{id}`、`/annotator`
- **Then**: 页面成功返回且不请求外部 CDN
- **Pass Condition**: 三个路由返回 200，页面资源均来自本地服务
- **Evidence**: HTTP 状态与页面源码检查

### AC-4: 数据集、类别、图片、标注 API 可用
- **Type**: `rule`
- **Given**: 服务已启动并创建一个数据集
- **When**: 依次调用创建/更新数据集、保存类别、扫描导入图片、保存标注、查询图片列表、删除标注/图片、删除数据集
- **Then**: 接口返回兼容前端的 JSON 字段，数据库状态同步更新
- **Pass Condition**: 各操作返回成功且可被页面消费
- **Evidence**: API 调用序列与数据库查询结果

### AC-5: 扫描导入与去重
- **Type**: `rule`
- **Given**: 一个含重复图片和超大图片的测试目录
- **When**: 触发扫描导入并轮询任务
- **Then**: 重复 sha256 不重复入库，超大图片压缩后入库，任务最终为 done 或失败并带原因
- **Pass Condition**: 入库数量与重复/压缩统计符合预期
- **Evidence**: 任务状态、数据库图片数、日志

### AC-6: 导出功能
- **Type**: `rule`
- **Given**: 数据集含图片与标注
- **When**: 分别导出 xanylabeling、yolo、coco
- **Then**: 生成对应目录与文件，YOLO 生成 `data.yaml`，COCO 生成标注 JSON 与图片目录
- **Pass Condition**: 导出目录存在关键文件
- **Evidence**: 文件系统检查

### AC-7: PyTorch 运行时集成
- **Type**: `rule`
- **Given**: uv 依赖安装完成
- **When**: 服务启动并查询环境信息
- **Then**: 可导入 `torch`，环境接口或日志显示 PyTorch 版本；PyInstaller 配置收集 `torch`
- **Pass Condition**: `import torch` 成功且 build 配置包含 torch 收集
- **Evidence**: Python 导入结果、build_exe.py 配置

### AC-8: PyInstaller 打包配置适配
- **Type**: `rule`
- **Given**: 目标工程已修改 `build_exe.py` 与 `pyproject.toml`
- **When**: 执行打包脚本（或在网络/依赖允许时完成实际构建）
- **Then**: 脚本入口指向新服务，图标为 `assets/pytorch.ico`，静态资源与关键 hidden-import 被声明，产物命名符合边缘智能服务
- **Pass Condition**: 脚本配置正确；若实际执行，生成 exe 且可启动
- **Evidence**: 脚本内容、构建日志、产物启动验证

### AC-9: 全部变更提交
- **Type**: `rule`
- **Given**: 实现和验证完成
- **When**: 在目标工程执行 git 提交
- **Then**: 所有相关源码、配置、静态资源、规格文档变更进入一个新提交，工作区无遗漏关键变更
- **Pass Condition**: `git status` 干净或仅剩明确的忽略产物，`git log` 显示新提交
- **Evidence**: git status/log 输出

### AC-10: 工程可维护性与离线兼容性
- **Type**: `rubric`
- **Dimension**: 结构清晰度与离线可部署性
- **Scale**: 1-5
- **Anchors**: 1 = 资源/路径/依赖混乱，无法离线运行；3 = 基本可用但路径或资源声明有明显缺口；5 = 模块边界清晰，frozen/非 frozen 路径抽象完整，离线资源与图标声明完备
- **Pass Threshold**: >= 4
- **Evidence**: 代码审查与打包验证

## Open Questions
- [ ] 是否要求本次必须实际完成 PyInstaller 构建并产出 exe？默认会尝试；若 PyTorch 下载/构建超时或失败，将保留可执行配置并报告阻塞。
