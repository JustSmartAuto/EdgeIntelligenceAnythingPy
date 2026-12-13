# TFJS 训练断点恢复功能实施方案

> 适用范围：`TrainingWeb` 内嵌的浏览器端训练（分类 CNN/ViT、定位 Grid-CNN/NanoDet、分割 U-Net-lite/NanoSAM）。
> 目标：训练过程中刷新页面、重启 EXE、关闭浏览器后，能从**最近一个 epoch** 恢复训练，且恢复后的 loss/metric 曲线与不中断连续训练**数值一致**。

---

## 1. 背景与现状

当前训练的全部状态都保存在 [train.html](../TrainingWeb/train.html) 内联脚本的内存对象 `state` 中：

```js
var state = { model:null, info:null, train:[], val:[], history:[],
              running:false, paused:false, stop:false, arch:"cnn", ... };
```

页面 `beforeunload` 时直接 `state.model.dispose()` 释放模型，刷新后一切清零。现有「暂停 / 继续」仅在**同一会话**内有效：暂停时 `state.stop=true` 让训练循环在当前 epoch 结束后停下，模型与 `state.history` 仍留在内存，点继续时跳过 `prepare()` 直接以 `startEpoch = state.history.length` 续训（见 [train.html](../TrainingWeb/train.html) 的 `$("start").onclick` 与 `run()`）。

对 `TrainingWeb/` 全量检索持久化关键词（`localstorage://`、`indexeddb://`、`localStorage`、`IndexedDB`、`model.save` 训练中调用、`getWeights`/`setWeights`）均无命中，确认当前**没有任何 checkpoint 持久化**。`model.save` 仅出现在「导出 / 发布」按钮（[model-io.js](../TrainingWeb/js/model-io.js)、各 `model-*.js` 的 `save()`），生成 `model.json` + `weights.bin`，不含优化器状态。

---

## 2. 断点恢复所需的状态清单

| 状态 | 当前位置 | 是否需要持久化 | 说明 |
| --- | --- | --- | --- |
| 模型拓扑 + 权重 | `state.model`（内存） | 是 | `model.save` artifacts |
| 优化器状态（Adam 的 m/v 动量） | `state.model.optimizer`（内存） | **是，关键** | 当前从不保存；丢失后续训曲线会偏移 |
| 训练历史 | `state.history`（内存数组） | 是 | 决定 `startEpoch` 与曲线连续性 |
| 当前进度 | `startEpoch = history.length` | 是 | 由 history 推导 |
| 配置快照 | 表单值 + `state.info` | 是 | task/arch/inputSize/lr/batch/epochs/patience/classes/classCount/vit 选项/nanodet 选项/种子 |
| 早停状态 | `bestAcc`、`badEpochs`（[model-classify.js](../TrainingWeb/js/model-classify.js) 中 `train()` 的局部变量，每次调用重置） | 是 | 不恢复会导致 patience 从头计，提前早停或延迟早停 |
| 训练/验证数据 | `state.train` / `state.val`（解码后的张量，来自 `<input>` 文件） | 否（无法持久化 File） | 恢复时需用户**重新选择相同文件**，依赖固定种子保证划分与打乱一致 |
| 数据指纹 | 无 | 新增 | 校验恢复时所选文件与中断前一致 |

### 固定种子是数据一致性的基础

- 数据集划分：[train.html](../TrainingWeb/train.html) `prepare()` 调用 `DataLoader.stratifiedSplit(all, .2, 20261202)`（分类）或 `DataLoader.shuffle(all, 20261202)`（定位/分割），种子固定。
- 每 epoch 打乱：[model-classify.js:94](../TrainingWeb/js/model-classify.js) `DataLoader.shuffle(working.slice(), 7919 + ep * 131)`，种子由 epoch 推导。

> 只要恢复时选择的**文件集合完全相同**，划分与每个 epoch 的 batch 顺序就与中断前完全一致。这是恢复后数值一致的前提，必须在 UI 上明确提示并做指纹校验。

---

## 3. 存储方案选型

| 方案 | 优点 | 缺点 |
| --- | --- | --- |
| A. 浏览器 IndexedDB（`model.save('indexeddb://...')`） | 纯前端、无需改服务端；WebView2 用户数据目录持久化，EXE 重启仍在 | 优化器状态仍需单独序列化；清浏览器数据即丢；工作台/服务端不可见；不同设备不共享 |
| B. 服务端存储 `data/checkpoints/` | 与「发布到推理管理器」（`POST /api/spaces/import`）模式统一；持久可靠；工作台可见；不受 WebView 清理影响 | 权重需 base64 走 HTTP，大模型（NanoSAM 37MB）POST 体积大（~50MB） |

**推荐：B 为主（第一期），A 为大模型降级（第二期）。**

理由：项目所有运行时数据都落在 `data/`（Space 存 `data/spaces/`，见 [spaces.py:105](../src/edgeintel_dataset_service/spaces.py)），checkpoint 归入 `data/checkpoints/` 符合现有架构，且重启 EXE 后必然可恢复。第一期已可发布为 Space 的轻量 CNN 分类模型体积 < 1MB，base64 上传开销可忽略；NanoDet/NanoSAM 等大模型第二期再走 IndexedDB 本地缓存或分块上传。

---

## 4. 详细设计

### 4.1 Checkpoint 目录与清单结构

```
data/checkpoints/{run_id}/
  manifest.json     # 元信息 + 配置快照 + history + 早停状态 + 数据指纹
  weights.bin       # model.save 的 weightData（二进制）
  optimizer.json    # 优化器权重序列化结果
```

`manifest.json` 示例：

```json
{
  "runId": "classify-cnn-a1b2c3",
  "task": "classify",
  "arch": "cnn",
  "detArch": "grid",
  "segArch": "unet",
  "inputSize": 160,
  "classes": ["OK", "NG"],
  "classCount": 2,
  "config": {
    "lr": 0.001, "batch": 16, "epochs": 50, "patience": 10,
    "seed": 20261202, "classWeights": true, "counts": [60, 60],
    "vit": null, "nanodet": null
  },
  "loss": "categoricalCrossentropy",
  "metrics": ["accuracy"],
  "startEpoch": 12,
  "history": [
    {"epoch": 1, "loss": 0.612, "valAccuracy": 0.72, "valF1": 0.70},
    {"epoch": 2, "loss": 0.488, "valAccuracy": 0.81, "valF1": 0.79}
  ],
  "bestMetric": 0.92,
  "badEpochs": 2,
  "dataFingerprint": {
    "sampleCount": 120,
    "classes": ["OK", "NG"],
    "classCounts": [60, 60],
    "fileNamesHash": "sha1:..."
  },
  "weightsSpecs": [{"name": "...", "dtype": "float32", "shape": [3,3,3,16]}],
  "backend": "webgl",
  "tfjsVersion": "4.22.0",
  "status": "paused",
  "createdAt": "2026-12-13T10:00:00",
  "updatedAt": "2026-12-13T10:05:00"
}
```

`runId` 规则：`{task}-{arch}-{fileNamesHash前8位}`，保证同一数据集 + 同一任务 + 同一架构复用同一个 checkpoint（中断再开自动续上），换数据则自动新建。

`optimizer.json` 结构：

```json
{
  "type": "adam",
  "weights": [
    {"name": "m/conv2d/kernel", "dtype": "float32", "shape": [3,3,3,16], "dataBase64": "..."},
    {"name": "v/conv2d/kernel", "dtype": "float32", "shape": [3,3,3,16], "dataBase64": "..."}
  ]
}
```

### 4.2 服务端：新增 `checkpoints.py`

镜像 [SpaceManager](../src/edgeintel_dataset_service/spaces.py) 的模式，新建 `src/edgeintel_dataset_service/checkpoints.py`：

```python
class CheckpointManager:
    def __init__(self, root: Path | None = None):
        self.root = (root or (writable_data_dir() / "checkpoints")).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def list(self) -> list[dict]: ...          # 返回各 run_id 的 manifest 摘要（不含权重二进制）
    def get(self, run_id: str) -> dict | None: ...  # 返回完整恢复包：manifest + weightsBase64 + optimizer
    def save(self, run_id: str, body: dict) -> dict: ...  # 写 manifest.json / weights.bin / optimizer.json
    def delete(self, run_id: str) -> None: ...
    def set_status(self, run_id: str, status: str) -> dict | None: ...
```

要点：
- `save` 幂等：同 `run_id` 覆盖写（latest 语义）。
- 写入时先写临时文件再 `os.replace` 原子替换，避免写一半被读到。
- 权重从 body 的 `weightsBase64` 解码后直接写二进制，避免 JSON 里塞大块 base64 占用内存。

### 4.3 服务端：注册路由（修改 `server.py`）

在 `DatasetServer.__init__` 增加 `self.checkpoints = CheckpointManager()`，然后在路由分发里加分支：

| 方法 | 路径 | 处理 | 参照位置 |
| --- | --- | --- | --- |
| GET | `/api/checkpoints` | `self.checkpoints.list()` | [server.py route_api_get](../src/edgeintel_dataset_service/server.py) 的 `seg == ["spaces"]` 分支旁 |
| GET | `/api/checkpoints/{run_id}` | `self.checkpoints.get(run_id)` | 仿 `seg == ["datasets", id]` |
| POST | `/api/checkpoints` | `self.checkpoints.save(body)` | [server.py route_api_write](../src/edgeintel_dataset_service/server.py) 的 `seg == ["spaces","import"]` 分支旁 |
| DELETE | `/api/checkpoints/{run_id}` | `self.checkpoints.delete(run_id)` | 仿 spaces 删除分支 |

所有写接口走 `token_ok()` 鉴权，与现有 `/api/spaces/*` 一致。

### 4.4 前端：新增 `TrainingWeb/js/checkpoint.js`

封装 checkpoint 的保存与恢复，挂到 `window.Checkpoint`。

**保存 `Checkpoint.save(state, runId)`**：

```js
// 伪代码
async function save(state, runId) {
  // 1. 模型权重（复用 model.save + withSaveHandler，同 model-io.js）
  var artifacts;
  await state.model.save(tf.io.withSaveHandler(a => { artifacts = a; return Promise.resolve(...); }));
  var weightsBase64 = abToBase64(artifacts.weightData);

  // 2. 优化器状态
  var opt = state.model.optimizer;
  var optTensors = opt.getWeights();          // tf.Tensor[]
  var optWeights = optTensors.map(t => ({
    dtype: t.dtype, shape: t.shape,
    dataBase64: abToBase64(t.dataSync().buffer)
  }));
  optTensors.forEach(t => t.dispose());

  // 3. 组装 manifest，POST /api/checkpoints
  ...
}
```

**恢复 `Checkpoint.apply(state, runId)`**：

```js
// 伪代码
async function apply(state, cp) {
  // 1. 用现有 build() 重建同结构模型（保证 compile 的 loss/metrics 与保存时一致）
  state.model = buildModelByArch(state.info, cp.config);  // 复用 train.html prepare() 的 build 分支

  // 2. 载入模型权重
  var loaded = await tf.loadLayersModel(tf.io.fromMemory({
    modelTopology: cp.modelTopology, weightSpecs: cp.weightsSpecs,
    weightData: base64ToAb(cp.weightsBase64)
  }));
  state.model.setWeights(loaded.getWeights());
  loaded.dispose();

  // 3. 恢复优化器状态（见下方「优化器状态恢复的坑」）
  restoreOptimizer(state.model, cp.optimizer);

  // 4. 恢复训练状态
  state.history = cp.history;
  state.paused = true;          // 触发 start 时跳过 prepare() 的建模型分支
  // state.train / state.val 已由调用方提前解码就绪
}
```

**优化器状态恢复的坑（必须处理）**：TFJS 的 Adam 槽变量（m/v）在**第一次 `trainOnBatch`** 时才创建，`compile` 后立即 `optimizer.getWeights()` 可能返回空。因此恢复时需先实例化槽变量：

```js
async function restoreOptimizer(model, savedOpt) {
  // 用真实 batch 跑一步，触发槽变量创建（会轻微更新权重）
  var xs = DataLoader.makeBatchTensor(state.train.slice(0, 1), size);
  var ys = DataLoader.makeLabelTensor(state.train.slice(0, 1), classCount);
  try { await model.trainOnBatch(xs, ys); }
  finally { xs.dispose(); ys.dispose(); }

  // 校验数量/形状，一致才恢复
  var cur = model.optimizer.getWeights();
  if (!checkShapes(cur, savedOpt.weights)) {
    cur.forEach(t => t.dispose());
    throw new Error("优化器权重形状不匹配，放弃优化器恢复");
  }
  var tensors = savedOpt.weights.map(o => tf.tensor(base64ToAb(o.dataBase64), o.shape, o.dtype));
  model.optimizer.setWeights(tensors);
  tensors.forEach(t => t.dispose());
  cur.forEach(t => t.dispose());

  // 上面那一步 dummy 更新改了权重，用保存的权重再覆盖一次，保证权重精确
  model.setWeights(savedWeights);  // 即第 2 步载入的权重
}
```

形状/数量校验失败时降级：仅恢复模型权重，重置优化器动量，并在日志提示「优化器状态未恢复，续训曲线可能有轻微偏移」。

### 4.5 前端：训练循环接入保存（修改 `train.html`）

1. **拆分 `prepare()`**：当前 `prepare()` 同时做「解码数据」和「建模型」。恢复流程需要「解码数据但不重建模型」，因此拆为：
   - `prepareData()`：划分 + `decodeSamples` → `state.train` / `state.val`
   - `prepareModel()`：`build()` 建模型 + 清空 `state.history`

2. **生成 runId 并自动恢复探测**：页面加载（IIFE 末尾）调用 `Checkpoint.list(task)`；若存在 `status=paused` 的 checkpoint，在 UI 顶部显示横幅：`发现未完成训练（已完成 12/50 epoch），选择相同数据后可恢复`。

3. **每 epoch 保存**：在 `run()` 的 `onEpoch` 回调末尾（此时 `state.history` 已被 `train()` push 新记录）触发 `Checkpoint.save(state, runId)`。为避免阻塞训练，用 promise 链串行化：

   ```js
   var saveChain = Promise.resolve();
   callbacks.onEpoch = function(rec, val){
     ...原有 UI 更新...
     saveChain = saveChain.then(() => Checkpoint.save(state, runId)).catch(e => log("checkpoint 保存失败："+e.message));
   };
   ```

4. **恢复按钮流程**：
   - 用户选择图片/标注 → 点「读取数据」→ 计算 `dataFingerprint`，与 checkpoint 比对。
   - 指纹一致：「开始训练」按钮变为「恢复训练（12/50）」；点击 → `prepareData()` 解码 → `Checkpoint.apply(state, runId)` 载入 → `run()`（因 `state.paused=true` 走续训分支）。
   - 指纹不一致：提示「当前数据与断点不一致，恢复将从头开始」，让用户确认丢弃 checkpoint 或重新选文件。

5. **完成/中止时清理**：训练自然完成（`onFinish`）或用户点「中止」释放模型时，`DELETE /api/checkpoints/{run_id}`，避免残留。

### 4.6 各 `model-*.js`：早停状态恢复

当前 `train()` 中 `bestAcc = -1, badEpochs = 0` 是局部变量，每次调用重置（[model-classify.js:91](../TrainingWeb/js/model-classify.js)）。恢复训练时会重新进入 `train()`，若不处理，早停 patience 会从头计数。

改法：在 `train()` 循环开始前，若 `opts.history` 非空，从历史推导初值：

```js
var bestAcc = -1, badEpochs = 0;
if (history.length) {
  history.forEach(function(rec){
    var v = rec.valAccuracy;            // 不同任务取对应主指标
    if (v > bestAcc + 0.0001) { bestAcc = v; badEpochs = 0; }
    else badEpochs++;
  });
}
```

需对 `model-classify.js`（valAccuracy）、`model-detect.js`（mAP50）、`model-segment.js`（dice）、`model-nanodet.js`、`model-vit.js` 做同样处理，主指标字段各任务不同。

> 保存时 manifest 的 `bestMetric` / `badEpochs` 仅供展示与校验，真正恢复以从 `history` 重算为准，避免两份数据不一致。

---

## 5. 改动文件清单

| 文件 | 改动 |
| --- | --- |
| `src/edgeintel_dataset_service/checkpoints.py` | **新增** `CheckpointManager` |
| `src/edgeintel_dataset_service/server.py` | `DatasetServer.__init__` 注册 manager；`route_api_get` / `route_api_write` 各加 1~2 个分支 |
| `TrainingWeb/js/checkpoint.js` | **新增** 保存/恢复/指纹模块 |
| `TrainingWeb/train.html` | 引入 `<script src="js/checkpoint.js">`；拆分 `prepare()`；加恢复横幅 UI；`onEpoch` 接入保存；恢复按钮流程；完成/中止清理 |
| `TrainingWeb/js/model-classify.js` | `train()` 从 `history` 初始化早停状态 |
| `TrainingWeb/js/model-detect.js` | 同上 |
| `TrainingWeb/js/model-nanodet.js` | 同上 |
| `TrainingWeb/js/model-segment.js` | 同上 |
| `TrainingWeb/js/model-vit.js` | 同上 |
| `EdgeIntelligenceStudio.spec` / `build_exe.py` | 确认 `TrainingWeb/` 整个目录已打入 PyInstaller datas（当前已包含，新增 `js/checkpoint.js` 会自动随目录进入） |

---

## 6. 分阶段实施

| 里程碑 | 内容 | 可独立验证 |
| --- | --- | --- |
| M1 | 服务端 `CheckpointManager` + 4 个路由 | `curl` 上传/下载/列表/删除一个 manifest |
| M2 | 前端 `checkpoint.js` 保存/加载 + 优化器序列化（先在浏览器控制台手动调用验证） | 训练 2 epoch → 刷新 → `Checkpoint.apply` → 检查权重与优化器张量数量/形状一致 |
| M3 | `train.html` 接入每 epoch 保存 + 恢复入口 + 数据指纹校验 | 端到端：训练中断→恢复→续训 |
| M4 | 各 `model-*.js` 早停状态恢复 + 边界测试 | 见第 7 节 |
| M5（可选） | 工作台 `index.html` 模型/训练页展示未完成 checkpoint 列表 | UI 可见 |
| M6（可选） | 大模型（NanoDet/NanoSAM）降级到 IndexedDB，避免大体积 HTTP POST | 大模型中断恢复 |

---

## 7. 测试要点

1. **数值一致性（核心）**：连续训练 5 epoch 记录 loss/metric；另一次训练 3 epoch 后刷新页面恢复续训 2 epoch，两条曲线应重合。若不重合，优先排查优化器 `setWeights` 是否生效。
2. **数据不匹配拦截**：恢复时选不同文件，指纹校验应失败并提示。
3. **EXE 重启恢复**：用 `build_exe.py` 打包后运行，训练中断→关闭 EXE→重新打开→恢复，验证 `data/checkpoints/` 持久化与 WebView 重新加载。
4. **训练完成清理**：自然完成或主动中止后，对应 checkpoint 应被删除，`GET /api/checkpoints` 不再列出。
5. **降级路径**：故意制造优化器形状不匹配，验证仅恢复权重、日志给出提示、训练仍能继续。
6. **并发写**：同一会话内 `state.running` 已互斥；服务端 `_lock` 防止同 run_id 并发写损坏。

---

## 8. 风险与注意事项

1. **优化器槽变量懒加载**：如 4.4 所述，必须先跑一步 dummy batch 再 `setWeights`，否则 `getWeights` 为空。恢复后务必用保存的权重再覆盖一次，消除 dummy step 对权重的影响。
2. **TFJS 版本耦合**：Adam 槽变量的创建顺序在不同 TFJS 版本间理论上稳定，但跨版本升级后可能错位。缓解：恢复时校验张量**数量与每个 shape**，不一致则降级为仅恢复模型权重。当前 `vendor/tfjs/tf.min.js` 版本固定（4.22.0），风险可控。
3. **大模型 POST 体积**：NanoSAM 权重 37MB → base64 ~50MB，单次 HTTP 可能慢或超时。第一期仅对 classify CNN（<1MB）启用服务端 checkpoint；其他架构 M6 再走 IndexedDB。需在 `Checkpoint.save` 里按 `task/arch` 做路由判断。
4. **File 不可持久化**：恢复必须重新选择文件，UX 略重。数据指纹校验是必须的安全网，防止用户选错数据却静默续训导致曲线错乱。
5. **`bestMetric` 字段语义**：分类用 valAccuracy、定位用 mAP50、分割用 dice，早停比较的指标各任务不同。`train()` 内重算初值时必须取**与早停判断相同的字段**，否则恢复后 bestMetric 基准错误。
6. **`train.html` 是单文件大页**：确认其通过 `<script src="js/...">` 外部引用各模型模块（已确认），新增 `js/checkpoint.js` 只需追加一个 `<script>` 标签，无需改打包方式。

---

## 9. 验收标准

- [ ] 浏览器训练中途刷新，可从断点 epoch 恢复，loss/metric 与不中断训练一致。
- [ ] EXE 打包后关闭重开，断点仍可恢复。
- [ ] 数据不一致时拒绝恢复并明确提示。
- [ ] 训练完成/中止后 checkpoint 自动清理，不残留。
- [ ] 优化器恢复失败时优雅降级，不阻塞训练。
