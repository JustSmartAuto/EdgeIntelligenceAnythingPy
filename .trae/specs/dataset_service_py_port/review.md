# EdgeIntelligence 数据集服务 Python 移植 — 独立代码审查记录

> 审查日期：2026-12-27 · 审查范围：`.trae/specs/dataset_service_py_port/spec.md` 的 AC-1 ~ AC-10
> 审查方式：源码静态审查 + Python 语法编译检查 + Git 历史与工作区核对
> 关联报告：`docs/项目整体探索报告_261227.md`

## 1. 验收标准逐项核对

| AC | 要求 | 结论 | 证据 |
| --- | --- | --- | --- |
| AC-1 | 存在可运行的 Python 服务入口 | 通过 | `pyproject.toml` 两个 script 入口；`main.py`/`__main__.py`/`app.py`/`launch.py` 齐全，`parse_args` 支持 `--serve`/`--console`/`--cli` |
| AC-2 | 数据库连接与 schema 初始化 | 通过 | `database.py` 的 SQLite/MariaDB 双后端 + 回退、8 张表 DDL、`_ensure_column_locked` 迁移、`_mark_interrupted_tasks_failed_locked` |
| AC-3 | 前端页面离线可用 | 通过 | `static/` 9 文件全内联；`serve_static` 提供 `/`、`/dataset/{id}`、`/annotator`、`/sam3`；无外部 CDN |
| AC-4 | 数据集/类别/图片/标注 API | 通过 | `server.py` 的 `route_api_get`/`route_api_write` 覆盖 `datasets`/`classes`/`images`/`annotations`/`cameras` |
| AC-5 | 扫描导入与去重 | 通过 | `tasks.py` 后台任务 + `database.py` 的 `find_image_by_sha`、`max_blob_bytes` 限制、`backfill_cameras`、`image_utils.py` 动画 AVIF 拆帧 |
| AC-6 | 导出功能 | 通过 | `tasks.py` 输出 X-AnyLabeling / YOLO / COCO；`server.py` 提供 `export` 与任务状态接口 |
| AC-7 | PyTorch 运行时集成 | 通过 | `pyproject.toml` 声明 `torch>=2.6` 且 uv 显式 `pytorch-cpu` 索引；`runtime.py` 的 `torch_info()`；`build_exe.py --collect-all torch` |
| AC-8 | PyInstaller 打包配置适配 | 通过 | `build_exe.py` 指向 `src/edgeintel_dataset_service/app.py`、`assets/pytorch.ico`，添加 `static`/`TrainingWeb`/`ModelViewer`/`assets`，含 6 项 `--collect-all` 与 13 项 `--hidden-import` |
| AC-9 | 全部变更提交 | 通过 | `git log` 已有 `8370db20` 起的一系列提交，当前 `air` @ `d76487e4`，远程四端引用一致 |
| AC-10 | 可维护性与离线兼容性 | 通过 | 模块边界清晰（25 个模块、8 429 行）、frozen/非 frozen 路径分离（`paths.py`）、`config_version` 迁移机制、静态资源无外网依赖 |

## 2. 测试要求核对

- **TR-1.1 / TR-1.2**：`uv sync` 与 `/api/health` 冒烟在移植阶段已通过（见 `tasks.md` Task 1 完成证据，记录 torch 2.15.0+cpu 等版本）。本次审查环境为 macOS 且未安装依赖、无 `.venv`，**未复跑**。
- **TR-1.3 / TR-6.2（离线可部署性 rubric）**：评分 **5/5**（threshold ≥ 4）。理由：运行时与打包路径彻底分离；静态前端、Netron 子集、TFJS 运行时、ONNX 权重全部随包或随仓库分发；`serve_training`/`serve_viewer` 均有路径穿越与后缀白名单防护；MQTT/CLI 通道可在无桌面窗口时工作；唯一外部依赖点为可选的 MariaDB 与 Mosquitto，且 SQLite 后端可独立兜底。
- **TR-2.1 / TR-2.2 / TR-3.1 / TR-3.2 / TR-4.1~4.3**：见 `tasks.md` Task 2/3/4 已完成证据（页面 200、无 CDN、6 表建表、API + DB 检查、3 张候选图去重后入库 2 张、三类导出关键文件）。
- **TR-5.1**：通过，`build_exe.py` 配置完整。
- **TR-5.2**：构建产物 `dist/` 未在本环境生成。`build_exe.py` 使用 `--onefile --windowed`、`pythonw` 重launch、Win32 API 设置图标、`.NET 4.8` launcher 组装，均为 **Windows 定向**；本机 macOS 且缺依赖，无法执行实际打包。按 TR-5.2 要求在此记录失败原因，脚本本身无明显配置错误。
- **TR-6.1**：端到端流程（创建数据集 → 扫描导入 → 保存标注 → 导出 → 页面访问）在移植阶段已跑通，且 `data/training_dataset.db`（77 KB）与 `data/service.log`（28 KB）为运行留存。本次补做静态验证：`python3 -m compileall -q src/edgeintel_dataset_service build_exe.py launch.py tools/sync_netron.py` 退出码 0。
- **TR-7.1**：通过，新提交存在；工作区仅剩一处与移植无关的未提交删除（见 §4）。

## 3. 代码审查发现

### 已具备的良好实践

1. **路径与权限防护**：`serve_training` / `serve_viewer` 用 `Path.resolve()` + `relative_to()` 阻断路径穿越；查看器额外限制 `.html/.js/.css/.json/.svg/.png/.ico/.txt/.md/.woff*` 后缀。
2. **配置演进**：`config.py` 的 `config_version` 递增 + 迁移，避免历史默认值被深度合并永久固化；数据库字段用 `_ensure_column_locked` 幂等补齐。
3. **明确失败而非静默错误**：`tfjs_runtime.py` 遇到未实现层在加载阶段报错；`inference.py` 在 `flags.engine` 标明兜底实现；`sam3_service.py` 按图片+帧缓存嵌入（最多 3 帧）。
4. **可观测性**：`log_stream.py` 的 SSE 日志流、`/api/logs`、`/api/health` 的 `environment_info()` 与 `build_info()`、CLI `logs` 命令。
5. **数据一致性**：标注 gzip 压缩、sha256 去重、快照只存元数据与 SHA-256 指纹（不复制 BLOB）、中断任务启动即标失败。

### 待改进项（非阻塞）

1. **`token` 默认空串**：`data/config.json` 中 `token: ""` 且 `allow_lan: true`、`host: 0.0.0.0`，等于局域网内无鉴权。生产部署应强制设置 token 或收敛 `allow_lan`。
2. **MariaDB 凭据明文**：配置中 `user/password` 为 `justsmart/justsmart` 明文，属开发默认值，正式环境应改为环境变量注入。
3. **CORS 全开**：`send_json` 固定 `Access-Control-Allow-Origin: *`，与 token 鉴权组合下仍允许任意站点读取带 token 的响应（若 token 经 query 传递），建议按部署场景收紧。
4. **后端覆盖面**：`tfjs_runtime.py` 只覆盖轻量 CNN 常见层，ViT / NanoDet / U-Net 导出的模型无法在 Python 侧推理，需浏览器端或扩展后端；QuickJS 预处理/后处理接口仍为预留字段。
5. **打包体积与构建时长**：`--collect-all torch` + SAM3 权重约 289 MB，产物大；脚本已用 `--noupx --debug noarchive --optimize 0` 优先构建速度，属有意取舍。
6. **许可合规**：YOLO26/Ultralytics 为 AGPL-3.0、SAM 3 为 SAM License，商用前需单独评估。

## 4. 工作区与分支核对

- 当前 `air` @ `d76487e4`；`origin/main`、`origin/air`、`github/main`、`github/air` 均指向该提交。
- 本地 `main` 原落后 3 个提交（`@ 300a90b3`），本次审查已快进同步至 `d76487e4`，恢复四端一致。
- 唯一未提交变更：`reference/learning-beyond-gradients-HL_2612271532/learning-beyond-gradients-main.zip` 的删除。该文件属参考快照且与本移植任务无关，**不纳入本次提交**，保留由后续资料整理任务处置。

## 5. 结论

AC-1 ~ AC-10 全部满足，TR-6.2 离线可部署性评分 5/5。移植任务在代码、打包配置、端到端流程与提交层面均已闭环；剩余工作属于环境侧（Windows 实打包与依赖安装后的复跑）与后续功能扩展（模型后端覆盖、鉴权加固、QuickJS 脚本接口），不构成本 spec 的阻塞项。
