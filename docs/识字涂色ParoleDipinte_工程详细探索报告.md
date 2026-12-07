# 识字涂色（ParoleDipinte）工程详细探索报告

> **报告生成日期**：2026-12-07
> **被探索工程**：`D:\JustStupid\ParoleDipinte识字涂色_2604150835\识字涂色_2604150835`
> **报告输出位置**：`D:\JustStupid\edgeintelligence边缘智能_2611220841\docs\识字涂色ParoleDipinte_工程详细探索报告.md`
> **探索方式**：只读静态分析（源码逐文件阅读 + 文档/构建脚本/资源清单梳理），未修改被探索工程的任何文件。
> **路径约定**：下文如未特别说明，源码路径均相对于
> `ROOT = 识字涂色_2604150835/src/main/java/com/honda/paroledipinte/`，引用格式为 `文件:行号`。

---

## 0. 摘要

识字涂色（ParoleDipinte）是一套面向**车辆证书图像场景**的桌面端 OCR 服务：以 Java 8 + Swing 编写，通过 MQTT 接收图像识别请求，提供「经典 OCR 字符定位 / 单字符分类 / 图像二值化」三类服务，并以飞桨 ONNX 模型、Lua 脚本、字符串预设、字符相对位置先验等机制增强识别精度。项目当前版本 **v1.0.59**，共 31 个 Java 源文件（约 1.3 万行），配套 ONNX 模型、字体、文档、字符串标注数据与三个技能包。

软件的核心竞争力在于「**正确字符串先验 + 字符相对位置**」的定位纠错链路：当连通域分割结果字符数不匹配时，通过 `TextBlobDetector.correctByMatchingAndInterpolation()` 做窄区域合并、贪心匹配与锚点插值修正。但探索也发现多处**未完成功能（TODO 占位）**、**两套存储（H2/XML）不一致**、**Lua 执行时序缺陷**、**MQTT 重连不重新订阅**、**X-AnyLabeling 字段命名不兼容**等现实问题，详见第 12 节。

---

## 1. 工程定位与基本信息

| 项目 | 内容 |
|---|---|
| 软件名称 | 识字涂色（ParoleDipinte）— OCR 服务 |
| 版本 | 1.0.59（`build.gradle:6`、`CHANGELOG.md:3`） |
| 包名 | `com.honda.paroledipinte` |
| 主类 | `com.honda.paroledipinte.ParoleDipinteApp`（`build.gradle:100`） |
| 技术栈 | Java 8 + Swing + FlatLaf 3.5.4 + Gradle + H2 2.2.224 + LuaJ 3.0.1 + RSyntaxTextArea 3.3.4 + Paho MQTT 1.2.5 + JavaCV/OpenCV 4.10 + 飞桨 ONNX Runtime（Honda 私有库） |
| 界面语言 | 简体中文；窗口默认 1000×750，宽高比 4:3 可调 |
| 主题 | 深蓝色主题 `DarkBlueTheme` + FlatDarkLaf + Noto Sans CJK 全局字体 |
| 支持平台 | macOS（ARM64/x86_64）、Windows AMD64、Linux |
| 许可 | Copyright © 2026 Honda，版权所有（`README.md:282`） |

### 1.1 版本演进主线（来自 `TODO.md` / `CHANGELOG.md`）

- **v1.0.0–v1.0.7**：基础架构、ConfigManager、H2 字符库（首次启动生成约 5000 字符图片）、字符生成/相似度、连通域检测、三类 MQTT 服务、Lua 脚本、多标签 GUI、图片预处理与 OpenCV Lua API。
- **v1.0.8**：新增图像二值化 MQTT 主题 `/ampinspection/binarize/260407/raw`。
- **v1.0.17**：强制宽度分割（参考 HALCON `PartitionRectangle`）、多行排序、OCR 后处理脚本标签页。
- **v1.0.32**：文本定位脚本获得全部 OCR 参数与 `correctString`，按首字符判断全角/半角决定合并阈值。
- **v1.0.35–v1.0.37**：行基线与坐标空间、区域拆分/合并、字符串预设（H2 存储）。
- **v1.0.43–v1.0.47**：预设 XML 伪数据库存储、字符串预设图片预览、字符相对位置模型与 `TextBlobDetector` 相对位置定位。
- **v1.0.48–v1.0.52**：「添加到预设」「使用预设」闭环、屏幕坐标/图像左上角坐标修复、图像原点校准。
- **v1.0.57–v1.0.59**：字符定位脚本 `preset`/`rawRegions`/`correctedRegions` API、字符位置推断算法、OCR 参数界面字符相对位置列表、参数还原；v1.0.59 重构 `detectByRelativePosition` 的「情况 3」，新增 `correctByMatchingAndInterpolation()` 并提供独立 Lua 调试脚本。

---

## 2. 目录结构

```
识字涂色_2604150835/
├── build.gradle                  Gradle 构建（FatJar / copyModels / copyDependencies / dist）
├── build.py                      Python 构建封装（切 Java 8、打包、复制 jar）
├── settings.gradle
├── config.properties             示例配置（含脚本与字符相对位置 JSON）
├── README.md                     中英双语功能/协议/构建说明
├── CHANGELOG.md                  1622 行版本日志
├── PROGRAMMING.md                1010 行编程手册（架构、Lua API、扩展指南）
├── TODO.md                       599 行开发计划（34 个任务组，全部标记完成）
├── elephant.png                  Dock/窗口图标
├── docs/                         算法论文与原理文档（PDF/TYP/PNG/MD）
├── fonts/                        NotoSansCJKsc-Regular.ttf、simsun.ttf
├── libs/（当前包缺失）            依赖 jar 与 honda-paddleocr-lib-*.jar
├── models/                       det.onnx / rec.onnx / dict.txt + paddleocr-onnx 多语言模型
├── scripts/                      text_location_detectByRelativePosition.lua（算法复现调试脚本）
├── skills/                       umi-ocr-skill / preview-xanylabeling-skill / matrix-cli-skill
├── src/main/
│   ├── java/com/honda/paroledipinte/
│   │   ├── ParoleDipinteApp.java                 入口
│   │   ├── config/ConfigManager.java             静态配置中心
│   │   ├── db/DatabaseService.java               H2 持久化
│   │   ├── db/XmlPresetStorage.java              XML 伪数据库
│   │   ├── image/CharacterGenerator.java         模板字符图生成
│   │   ├── image/ImageProcessor.java             预处理 + 相似度
│   │   ├── image/TextBlobDetector.java           文本检测/定位（1610 行，核心）
│   │   ├── lua/LuaScriptEngine.java              三类 OCR Lua 引擎
│   │   ├── lua/LogScriptEngine.java              日志过滤/任务 Lua 引擎
│   │   ├── model/{CharRelativePosition,StringPreset,OcrRequest,OcrResponse,Shape,XAnyLabelingJson}.java
│   │   ├── mqtt/{MqttService,MqttPayloadWrapper}.java
│   │   ├── ui/{MainFrame,LogPanel,OcrSettingsPanel,MqttSettingsPanel,PathSettingsPanel,
│   │   │       SoftwareSettingsPanel,LuaScriptPanel,OcrTestPanel,ClassifyTestPanel,
│   │   │       OcrResultPanel,ImagePreprocessPanel,PreprocessScriptPanel,
│   │   │       StringPresetPanel,SmartDimensionTool}.java
│   │   ├── ui/theme/DarkBlueTheme.java
│   │   └── util/{FontLoader,GlobalKvCore,LogUtil,ModelResourceLoader,XAnyLabelingJsonLoader}.java
│   └── resources/                icon.png、fonts/、models/（det.onnx、rec.onnx、dict.txt）
├── strings/                      证书字符串编号体系与 OCR 工具链
└── __MACOSX/                     macOS 压缩包元数据（可忽略）
```

> **重要现状**：当前分发包中**没有 `libs/` 目录、没有打包好的 FatJar**。`build.gradle:67` 依赖私有库 `libs/honda-paddleocr-lib-1.0.0-20260409085535-lib.jar`，缺少该 jar 时无法编译；`README.md:245` 给出的 Gradle 构建流程需先补齐依赖。

---

## 3. 构建与运行

### 3.1 `build.gradle` 关键点

- 源码/目标兼容 Java 8（`build.gradle:8-11`），编译编码 UTF-8（`:165-168`）。
- 依赖：FlatLaf、Gson、H2、JavaCV/OpenCV（含四平台 native classifier）、OpenBLAS（含四平台）、LuaJ、Paho、RSyntaxTextArea、Honda PaddleOCR 私有库（`:20-68`）。
- `copyModels`（`:76-91`）把 `models/{det.onnx,rec.onnx,dict.txt}` 复制到 `src/main/resources/models`，`processResources` 依赖它。
- `jar`（`:94-122`）生成 `ParoleDipinte-{version}-{timestamp}.jar`，把全部 runtimeClasspath 展开打进 FatJar，并放入模型文件，`Main-Class` 指向入口；`duplicatesStrategy = EXCLUDE`。
- `copyDependencies`（`:125-131`）复制依赖到 `libs/` 以支持离线编译；`dist`（`:134-157`）打包 jar + README/CHANGELOG/PROGRAMMING/elephant.png + fonts。
- `build.py`（`:27-30`）通过 `/usr/libexec/java_home -v 1.8` 切到系统 Java 8，执行 `./gradlew jar`，把最新 jar 复制到工程根与 `fatjar/`（`:84-127`）——脚本为 macOS 设计，Windows 下不可用。

### 3.2 运行

```bash
java -jar ParoleDipinte-1.0.59-{timestamp}.jar   # 或双击 jar
```

首次启动：`ConfigManager.init()` → `DarkBlueTheme.apply()` → `FontLoader.setGlobalFont()` → `MainFrame`（`ParoleDipinteApp.java:17-49`）。后台线程初始化 H2，若字符库为空则生成约 5000 个字符模板图（`MainFrame.java:1006-1014`、`1083-1097`），随后按配置自动启动 MQTT 服务与本地 Broker（`:1070-1072`、`:888-997`）。

---

## 4. 整体架构

```
┌─────────────────────────────── 表现层（Swing / 14 个标签页 + 菜单栏） ───────────────────────────────┐
│ MainFrame │ OcrTestPanel │ ClassifyTestPanel │ ImagePreprocessPanel │ OcrResultPanel │ StringPresetPanel │
│ LogPanel │ OcrSettingsPanel │ MqttSettingsPanel │ PathSettingsPanel │ SoftwareSettingsPanel │ LuaScriptPanel×3 │
└───────────┬────────────────────────────────────────────────────────────────────────────────────────┘
            │ 服务注入 / GlobalKvCore("dbService") / LogUtil 回调
┌───────────▼─────────────────────── 业务层 ──────────────────────────────────────────────────────────┐
│ MqttService（三主题 + 嵌套 JSON） │ LuaScriptEngine（定位/分类/后处理） │ LogScriptEngine（过滤/清理） │
│ TextBlobDetector（连通域 + 相对位置定位） │ ImageProcessor │ CharacterGenerator │ PaddleOcrEngine     │
└───────────┬────────────────────────────────────────────────────────────────────────────────────────┘
            │ Gson JSON / OpenCV Mat / Base64
┌───────────▼─────────────────────── 数据层 ──────────────────────────────────────────────────────────┐
│ ConfigManager(config.properties) │ DatabaseService(H2) │ XmlPresetStorage(XML) │ 模型资源(临时目录)      │
└────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**三条主链路**：

1. **MQTT 业务链**：`MainFrame:1056` 创建 `MqttService` → `start()` 订阅三主题 → `messageArrived` → `processMessage`（解包 + 分发）→ OCR/分类/二值化处理器 → `publishResponse`（QoS 1）。
2. **Lua 脚本链**：`LuaScriptPanel`（配置读写）→ 注入 `MqttService`/`OcrTestPanel` → 仅 `TEXT_LOCATION` 实际生效：`TextBlobDetector.detect():1414-1417` → `applyLuaPostProcess():1486` → `executeTextLocation`。
3. **日志链**：`LogUtil.log()` → 静态回调 → `LogPanel.appendLog` → 缓冲队列（10ms/50 条批量）→ `processLog` → `LogScriptEngine.executeFilter/executeTask` → 分页显示。

---

## 5. 配置与持久化层

### 5.1 `ConfigManager`（`config/ConfigManager.java`，791 行）

纯静态配置中心，唯一配置源为与 JAR 同目录的 `config.properties`。`getJarDirectory()`（`:23-36`）通过 CodeSource 定位；`init()`（`:166`）幂等，`loadDefaults()`（`:211-281`）只在文件缺失时调用并回写。

**配置键与默认值（完整）**：

| 分类 | 键 | 默认值 |
|---|---|---|
| MQTT | `mqtt.broker` | `tcp://127.0.0.1:8907` |
| | `mqtt.topic.ocr` | `/ampinspection/ocr/260407/raw` |
| | `mqtt.topic.classify` | `/ampinspection/classify/260407/raw` |
| | `mqtt.topic.binarize` | `/ampinspection/binarize/260407/raw` |
| | `mqtt.returnImageData` | `false` |
| 路径 | `path.data` / `path.images` / `path.logs` | `$HOME/ampinspection/{data,images,logs}` |
| 应用 | `app.autoStart` / `app.autoStartMqtt` | `true` / `true` |
| | `app.windowWidth` / `app.windowHeight` | `1000` / `750` |
| OCR 基础 | `ocr.service` | `""` |
| | `ocr.grayscale` / `ocr.gamma` | `128` / `0.5` |
| | `ocr.minArea` / `ocr.maxArea` | `15` / `100000` |
| | `ocr.minWidth` / `ocr.maxWidth` | `3` / `500` |
| | `ocr.minHeight` / `ocr.maxHeight` | `3` / `200` |
| | `ocr.minRowGap/maxRowGap/minColGap/maxColGap` | `2/50/2/50` |
| OCR 扩展 | `ocr.thresholdOffset` | `-20`（无公开常量，字面量在 `:660`、`:667`） |
| | `ocr.forceWidthSplit` / `ocr.forceSplitWidth` | `false` / `31` |
| | `ocr.multiLineSort` / `ocr.rowGapThreshold` | `false` / `20` |
| | `ocr.maxInternalVerticalGap` / `ocr.maxInternalHorizontalGap` | `197` / `497` |
| | `ocr.ignoreBorderWidth` | `5` |
| | `ocr.charRelativePositions` / `ocr.charRelativePositionEnabled` | `""` / `false` |
| Lua | `lua.textLocationScript` / `lua.charClassifyScript` | 未写入默认值 |
| | `lua.textLocationEnabled` / `lua.charClassifyEnabled` | `false` / `false` |
| | `lua.logScript` / `lua.logScriptEnabled` | `""` / `false` |
| | `lua.preprocessScript` / `lua.preprocessScriptEnabled` | `""` / `false` |
| | `lua.ocrPostProcessScript` / `lua.ocrPostProcessScriptEnabled` | `""` / `false` |
| 存储 | `stringPreset.storageMode` | `"xml"`（XML 为默认） |

`loadConfig()`（`:188`）只 `properties.load()` 到已有静态对象，不清理旧键；`setProperty()`（`:321`）只改内存，依赖调用方显式 `saveConfig()`（如 `OcrSettingsPanel.java:478`）。每个 getter 都打两次 `LogUtil.log`（如 `:302`、`:304`），而 `LogUtil.log` 每次抓调用栈并通知 UI，高频读取有明显开销。仅 `init()` 是 `synchronized`，其余静态读写在 MQTT 线程与 EDT 间存在竞态。

### 5.2 `DatabaseService`（`db/DatabaseService.java`，428 行）

H2 文件库 `jdbc:h2:<dataDir>/character_db`（sa/空密码，`:41-43`）。三张表：

```sql
character_images(char_name VARCHAR(10) PK, image_data BLOB, created_at TIMESTAMP)
ocr_records(id BIGINT AUTO_INCREMENT PK, image_hash VARCHAR(64), request_json CLOB,
            response_json CLOB, created_at TIMESTAMP)
string_presets(id INT AUTO_INCREMENT PK, preset_name VARCHAR(255), correct_string VARCHAR(1000),
            standard_image BLOB, image_path VARCHAR(500), grayscale INT, gamma DOUBLE,
            min_area INT, max_area INT, min_width INT, max_width INT, min_height INT, max_height INT,
            text_location_script CLOB, char_classify_script CLOB, ocr_post_process_script CLOB,
            *_script_enabled BOOLEAN, char_relative_position_enabled BOOLEAN,
            char_relative_positions_json CLOB, created_at, updated_at)
```

主要 API：`init/isEmpty/getCharacterCount`、`saveCharacterImage/loadCharacterImage/characterExists/deleteCharacterImage`、`saveOcrRecord`、`saveStringPreset/addStringPreset/updateStringPreset/deleteStringPreset/getStringPreset/getAllStringPresets`、`close`。

注意：`saveStringPreset` 的 MERGE 列清单（`:221-226`）**遗漏了字符相对位置两列**，而 `add/update` 包含它们，行为不一致；`ocr_records` 无清理机制；`dbPath` 在构造时快照，改路径需重建实例（对应 UI 的「重连数据库」）。

### 5.3 `XmlPresetStorage`（`db/XmlPresetStorage.java`，305 行）

以单文件 `string_presets.xml` 实现预设 CRUD，是 `stringPreset.storageMode=xml` 的后端。结构：

```xml
<StringPresets version="1.0">
  <Preset>
    <Id>…</Id><PresetName>…</PresetName><CorrectString>…</CorrectString>
    <Grayscale>…</Grayscale><Gamma>…</Gamma><MinArea>…</MinArea><MaxArea>…</MaxArea>
    <MinWidth>…</MinWidth><MaxWidth>…</MaxWidth><MinHeight>…</MinHeight><MaxHeight>…</MaxHeight>
    <TextLocationScript>…</TextLocationScript><CharClassifyScript>…</CharClassifyScript>
    <OcrPostProcessScript>…</OcrPostProcessScript>
    <TextLocationScriptEnabled>…</TextLocationScriptEnabled> …
    <CharRelativePositionEnabled>…</CharRelativePositionEnabled>
    <CharRelativePositionsJson>…</CharRelativePositionsJson>
  </Preset>
</StringPresets>
```

问题：① XML 声明 UTF-8（`:76`、`:265`）却用平台默认编码的 `FileWriter/FileReader`（`:74`、`:182`），中文 Windows 下会乱码；② 每次 CRUD 全量读写且无锁/非原子；③ 解析异常被静默吞掉（`:253-255`）；④ **不持久化标准图片**；⑤ 与 `StringPresetPanel.exportToXml/importFromXml` 的 schema（`<Preset id="…">` 属性 + `StandardImageBase64`）**不兼容**，跨格式迁移会丢 ID/图片/字符相对位置。

### 5.4 `GlobalKvCore`（`util/GlobalKvCore.java`，177 行）

静态 `ConcurrentHashMap`（键统一转小写）实现全局 KV，实际仅用作服务定位器：`MainFrame:1021` 写入 `"dbService"`，`StringPresetPanel:164`、`OcrTestPanel:83` 读取。类型不安全（裸强转 `get()`），`toLowerCase()` 未用 `Locale.ROOT`，`setValue(key,null)` 会抛 NPE（应用 `remove`）。

---

## 6. 数据模型层

| 模型 | 行数 | 要点 |
|---|---|---|
| `CharRelativePosition` | 297 | 字符相对首字符的 `relativeX/relativeY/width/height` 及 min/max 范围、与前字符 `spacing` 及范围、`charType`（`FULL_WIDTH/HALF_WIDTH/HALF_WIDTH_UPPER/HALF_WIDTH_LOWER/HALF_WIDTH_DIGIT/PUNCTUATION/CHINESE/OTHER`）。`setCharacter()`（`:166-170`）会自动检测类型覆盖手动设置。分类顺序导致全角标点（如「：、（）」）被归为 `FULL_WIDTH` 而非 `PUNCTUATION`（`:82-84` vs `:117-126`）。 |
| `StringPreset` | 385 | 一条预设 = 名称 + 正确字符串 + 标准图片(byte[]/Base64) + 8 项 OCR 参数 + 3 段 Lua 脚本及开关 + `List<CharRelativePosition>`（Gson JSON 持久化）。`generateDefaultCharRelativePositions()`（`:289`）按字符类型给默认宽高/步进（全角 30/35，半角 15×20/18）。 |
| `OcrRequest` | 212 | MQTT 请求 Gson 模型，全部数值字段用包装类型（支持「请求未给 → 回退预设/配置」），含 `imageHash/imageData/correctString/presetName/service/extraParams` 与扩展参数。`service`、`extraParams` 无实际使用点。 |
| `OcrResponse` | 67 | `imageHash/version("3.3.4")/flags/shapes/imageData`；`flags` 在 MQTT 路径从未赋值；`imageData` 默认关闭，开启时回传的是**原始请求 Base64**而非结果图。 |
| `Shape` | 99 | `label/score/points(4 角点)/groupId/description/difficult/shapeType("rotation")/direction`。字段为 camelCase，与 X-AnyLabeling 标准的 `group_id`/`shape_type`（snake_case）**不兼容**；UI 拆分/合并只复制 label/score/points，其余元数据丢失。 |
| `XAnyLabelingJson` | 109 | 标注文件根对象，`imagePath/imageData/imageHeight/imageWidth` 用 `@SerializedName` 映射；`fromJson("")` 返回 null 会让调用方 NPE。 |

---

## 7. 图像处理与 OCR 算法层

### 7.1 `ImageProcessor`（`image/ImageProcessor.java`，266 行）

尺寸闭环：模板与输入统一归一化到 **70×76**（`:22-23`），与 `CharacterGenerator` 一致。

`preprocess(Mat)`（`:110-141`）五步：灰度化 → `resize(INTER_AREA)` 到 70×76 → Gamma 校正（256 项 LUT，`pow(i/255,gamma)*255`，`gamma=0.5`）→ **动态阈值 = 校正后全局均值 + offset（默认 −20）** → `THRESH_BINARY`（背景白 255、笔画黑 0）。

`compareSimilarity(ref,input)`（`:165-185`）：对两图都执行 `preprocess` → 对输入做 −3°~+3° 共 7 个角度旋转（白色填充）→ 取最大 **IoU**（`countNonZero(and)/countNonZero(or)`）。`grayscaleValue` 为未使用字段；`isBinaryImage` 中的 `findNonZero` 结果为死代码；无平移/缩放搜索。

### 7.2 `CharacterGenerator`（`image/CharacterGenerator.java`，186 行）

- 字体三级回退（`:34-67`）：classpath `/fonts/simsun.ttf` → 工作目录 `fonts/simsun.ttf` → 系统 `SimSun`（若为 Dialog 再退 `Serif`）。
- `generateCharacterImage(ch)`（`:72-100`）：70×76 灰度白底、抗锯齿、56 号字体、`FontRenderContext.getStringBounds` 计算边界，居中公式 `x=(70−bounds.w)/2−bounds.x`、`y=(76−bounds.h)/2−bounds.y`。
- `getCommonCharacters()`（`:105-162`）：90 个高频汉字 + `0x4E00~0x63D4` 连续区约 4900 字 + A-Z/a-z + 0-9 + 标点，合计约 5075 个。
- `getCharFolderName()`（`:168-185`）：ASCII 用十进制码（如 `65`），非 ASCII 用 `U+%04X`（如 `U+4E2D`）。

### 7.3 `TextBlobDetector`（`image/TextBlobDetector.java`，1610 行，核心）

**参数**（`:29-48`）：`ocrGray=135`、`minArea=15`、`minWidth/minHeight=3/3`、`maxWidth/maxHeight=500/200`、`invertImage=false`；开关 `forceWidthSplit=false`、`multiLineSort=false`、`forceSplitWidth=31`、`rowGapThreshold=20`；`maxInternalVerticalGap=197`、`maxInternalHorizontalGap=497`（默认极大，合并非常激进）；`ignoreBorderWidth=5`。另有 Lua 注入字段（`luaScriptEngine/correctString/presetParams/rawRegions/correctedRegions`，`:50-57`）。

**内部类**：`Region(x,y,width,height)`（`:76-92`）、`DetectionResult(textRegions, blobRegions, missedRegions, visualizedImage)`（`:97-112`）、`CharLocationParams`（`:1297-1357`，按 CharType 设宽高/搜索半径，但**全库无调用点**）、`MatchPair`（`:1109-1121`）。

**`detect(Mat)` 主流程（`:1362-1435`）**：
1. `preprocessImage()`（`:289-333`）：灰度 → 可选反色 → min/max 线性拉伸到 0–255 → 3×3 锐化核 `[[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]` 卷积。
2. `segmentCharacters()`（`:343-408`）：二值化（`invertImage=true` 时用 `35×35` 局部均值−7 的 HALCON 式自适应路径；否则固定 `THRESH_BINARY_INV` at `ocrGray`）→ 8 邻域 `connectedComponentsWithStats` → 面积 `minArea..9000` + 宽高范围筛选 → 构造字符掩码 → `1×21` 垂直闭运算连接断裂笔画。
3. 对掩码再次连通域分析，提取 `textRegions`（仅下限 `area/minWidth/minHeight`，无上限）+ 边界过滤。
4. `mergeOverlappingRegionsWithGap()`（`:586-665`）：矩形重叠或「在另一轴有投影重叠且 gap ≤ 内部空隙阈值」即合并（用于「二」「川」等多笔画字）。
5. `forceWidthSplit(textRegions, 0)`（`:1408`）—— **`expectedCount=0` 使该主流程分支实际为 no-op**。
6. `sortMultiLineRegions()`（`:455-483`）：按 Y 分行的多行排序，或仅按 X 排序。
7. `applyLuaPostProcess()`（`:1457-1513`）执行 `executeTextLocation`。
8. `findMissedRegions()`（`:670-722`）：二值前景减去已检框（外扩 2px）后做连通域，找漏字框。
9. `visualize()`（`:1519-1609`）：顶部 100px 信息栏 + 图例，绿=Text、橙=Blob、红=Missed。

**字符相对位置定位 `detectByRelativePosition`（`:734-830`）**：
- 基准 = 首字符框；`scaleX/Y = firstCharRegion / firstPos` 的宽高比。
- 调用 `detect()` 取 `textRegions + missedRegions` 按 X 排序为 `allBlobRegions`（不含 blobRegions）。
- 估算每个字符的 `expectedX/Y/Width/Height`。
- **情况 1/2**：框数等于字符数且所有框宽高比在 `[0.5,2.0]` → 直接返回排序后的分割框。
- **情况 3**：进入 `correctByMatchingAndInterpolation()`（`:837-1104`）：
  - 步骤 0（`:849-924`）合并相邻异常窄框：`gap≤10`、`高度差<35%`、有垂直重叠、且原框 `宽高比<0.5 && 宽≥35`、合并后更接近方形且宽≤80（专门处理「能」「公」等被拆成窄片的汉字，避免误伤正常半角字符）。
  - 步骤 1（`:928-965`）构建匹配对：`score = 中心距 + (宽差+高差)*20 + Y差*2`，并过滤 `distance>max(pos.width*1.5,50)`、`尺寸差>1.0`、`Y差>max(pos.height*0.5,20)`。
  - 步骤 2（`:967-979`）贪心分配最佳匹配对。
  - 步骤 3（`:983-1011`）基于已匹配锚点重算平均缩放；无锚点回退首字符缩放。
  - 步骤 4（`:1013-1101`）未匹配字符：双侧锚点线性插值（两侧 Y 差>20 时用左锚点 Y + 相对偏移）、单侧锚点相对偏移、无锚点用 `findBestMatchingRegion()`（`:1186-1291`，最小搜索半径 40、放宽尺寸、面积≥10、无匹配返回 20×20 估计框）兜底。

**Lua 参数表**（`:1469-1479`）：`grayscale=ocrGray`、`gamma=0.5（硬编码）`、`minArea/maxArea=maxWidth*maxHeight`、`min/maxWidth/Height`、`maxMergeWidth`（全角 maxWidth / 半角 maxWidth/2）、`isFullWidth`。

### 7.4 `ModelResourceLoader`（`util/ModelResourceLoader.java`，180 行）

从 fatjar classpath 提取 `models/det.onnx`、`rec.onnx`、`dict.txt` 到 `java.io.tmpdir/paroledipinte_models_{timestamp}`（`:31-71`），`deleteOnExit()` + 显式 `cleanup()`；`OcrTestPanel:807-813` 用它检查可用性并把三条路径交给 `PaddleOcrEngine`。

---

## 8. 通信与脚本层

### 8.1 `MqttService`（`mqtt/MqttService.java`，993 行）

**连接（`:148-205`）**：clientId=`paroledipinte-{nanoTime}`，`MemoryPersistence`、`cleanSession=true`、`automaticReconnect=true`、10s 超时；订阅三个主题（OCR/分类/二值化，QoS 0），响应用 QoS 1（`:974-976`）。`connectionLost` 仅记录日志，**未实现重连后重新订阅**（缺 `MqttCallbackExtended.connectComplete`），存在「连上却收不到消息」风险。

**消息入口 `processMessage`**（`:236-281`）：`isResponseMessage()`（含 `shapes`/`shapeType` 即视为自响应，字符串匹配可能误判）→ `MqttPayloadWrapper.tryParse()` 解包 → 按主题分发。

**嵌套协议**（`mqtt/MqttPayloadWrapper.java`，77 行）：`{"_mqtt_id":"xxx","payload":"<业务JSON字符串>"}`；`tryParse` 用字符串包含判断，失败静默按普通 payload 处理。

**主题一：OCR（`:295-632`）**：
- 参数优先级：**请求 > 预设 > 配置**（`:350-383`）。
- 文本定位脚本在 `detector.detect()` 内部执行（`:446` → `TextBlobDetector:1414`）；`rawRegions/correctedRegions` 却在 detect 之后才注入（`:449-472`），脚本执行时拿到 `null`。
- 逐区域生成 `Shape`（`:497-562`）：label 取去空白的 `correctString[i]`，score 来自动态生成的字符模板相似度（无模板时固定 0.5），截图存 `imageDir/<folder>/<ts>_i.png`。
- **步骤 5/6「字符分类脚本、OCR 后处理脚本」为 TODO（`:564-578`）**。
- 响应 `OcrResponse` 发布到 OCR 主题；原始 `responseJson` 落 `ocr_records`。

**主题二：字符分类（`:646-742`）**：取 `correctString` 首字符，加载/生成模板，`compareSimilarity`，响应 `{imageHash,char,score,version}`；不写库；`charClassifyScriptEngine` 未被调用。

**主题三：二值化（`:758-895`）**：请求 `{imageHash,imageData,grayscale,gamma}` → `gammaCorrection` + `THRESH_BINARY` → 响应 `{imageHash, imageData:"data:image/png;base64,..."}`。

`requestIdMap` 名义上追踪 `_mqtt_id`，实际三个处理器在同一次调用内 `remove`，包装直接用局部变量——**冗余设计**。

### 8.2 `LuaScriptEngine`（`lua/LuaScriptEngine.java`，1039 行）

- 类型（`ScriptType`，`:26-30`）：`TEXT_LOCATION` / `CHAR_CLASSIFY` / `OCR_POST_PROCESS`。
- 注册全局函数（`:73-182`）：`print`、`contains`、`starts_with`、`ends_with`、`matches`、`abs`、`min`、`max`、`sqrt`；基于 `JsePlatform.standardGlobals()`，Lua 标准库（`table/string/math/utf8`）可用。
- `executeTextLocation` 三重载（`:388-472`）：完整版接收 `imageInfo, regions, ocrParams, correctString, presetParams, rawRegions, correctedRegions`，后三者动态注入为全局变量 `preset/rawRegions/correctedRegions`，调用 `locate_text(imageInfo, regions, ocrParams, correctString)`，返回 `List<Map{x,y,width,height}>`。
- `executeCharClassify`（`:477-505`）与 `executeOcrPostProcess`（`:657-688`）**全库无调用点**（MqttService 对应逻辑为 TODO）。
- `getDefaultScript()`（`:693-990`）为三种类型提供可直接使用的模板，定位脚本含 `infer_char_positions`、`adjust_spacing`（强制等宽分割）、`get_max_merge_width`（半角减半）等辅助函数。

### 8.3 `LogScriptEngine`（`lua/LogScriptEngine.java`，554 行）

默认脚本（`:28-49`）：`filter(log)` 恒 true；`task(stats)` 在 `total≥10000` 时返回 `{action="clear"}`。`executeFilter`（`:256-282`）与 `executeTask`（`:291-339`）所有异常/未启用路径均降级为「不过滤 / 默认清理」，保证 UI 不被脚本卡死。`LogPanel:520-562` 接入过滤与清理，日志分页 `PAGE_SIZE=100`。

### 8.4 工具

- `LogUtil`（`util/LogUtil.java`，217 行）：统一日志 + 静态回调总线，`SimpleDateFormat` 静态共享（线程安全隐患），方法入口/出口成对日志造成大量冗余。
- `XAnyLabelingJsonLoader`（`util/XAnyLabelingJsonLoader.java`，257 行）：UTF-8 读 JSON → Gson 解析 → 优先 `imageData` Base64、否则按「绝对路径 / JSON 父目录 / 文件名」三级查找 `imagePath` → 取出 `shapes` 交 `OcrResultPanel`；`isXAnyLabelingJson()` 要求含 `shapes` 且含 `imageData` 或 `imagePath`。

---

## 9. UI 层

### 9.1 窗口骨架（`ui/MainFrame.java`，1178 行）

- `JFrame` 单例，工具栏 `[启动服务]/[停止服务]`，中央 `JTabbedPane`，底部状态栏（含版本 `v1.0.59`，`:643`）。
- **实际可见 14 个标签页**（`:136-241`）：OCR识别测试、字符分类测试、图片预处理、软件日志、OCR参数、MQTT设置、路径设置、软件设置、文本定位脚本、字符分类脚本、OCR后处理脚本、编程（显示 PROGRAMMING.md）、关于、字符串预设。源码多处注释称「不添加到标签栏」，但实现全部 `addTab`，菜单只是快捷跳转。
- 菜单栏（`:343-421`）：`设置`（MQTT/路径/软件设置）、`参数`（OCR参数、字符串预设、还原参数[初始禁用]）、`编辑`（行基线、单元格[占位]、标签、得分、拆分/合并/删除区域、更新标签）、`脚本`（三类）、`更多`（编程/关于）。`updateEditMenuState()`（`:528-551`）仅在「OCR识别测试」标签启用编辑项。
- 服务生命周期：`initServices()`（`:999-1081`）后台初始化 H2/字符图/`GlobalKvCore`/预设面板/MqttService；`checkAndStartMqttBroker()`（`:888-921`）探测 8907 端口，先试 `mosquitto`，失败则临时生成 Python `paho.mqtt.broker` 脚本（Windows 下 `which mosquitto` 不可用，直接走回退）。
- 主题/字体：`DarkBlueTheme.apply()`（`:55-155`）批量 `UIManager.put` + FlatDarkLaf；`FontLoader`（`:115-151`）把 Noto Sans CJK 13 写入所有 `*.font`。

### 9.2 各面板要点

| 面板 | 关键内容 |
|---|---|
| `LogPanel`（730 行） | 日志页（100 条/页、页码跳转、清空）+ 脚本页（filter/task Lua 编辑器、验证/测试、调试控制台）；10ms/50 条批量缓冲。 |
| `OcrSettingsPanel`（582 行） | 上下分割：表单（阈值、Gamma、面积/宽高/间距滑块、内部空隙、边界、强制分割、多行排序）+「字符相对位置」8 列表格；Gson JSON 持久化到 ConfigManager。面板说明写「优先 MQTT 请求参数」，但 UI 测试时实际优先当前预设。 |
| `MqttSettingsPanel`（196 行） | Broker、三主题、自动连接、`imageData` 回传开关；失焦自动保存，改后需重启服务。 |
| `PathSettingsPanel`（208 行） | 数据/图片/日志目录 + 浏览按钮；「打开数据目录」实际打开其父目录。 |
| `SoftwareSettingsPanel`（336 行） | MQTT 自动启动、存储方式（XML/数据库，默认 XML）、窗口尺寸（4:3 联动 + 四档预设，重启生效）。 |
| `LuaScriptPanel`（353 行） | 按类型独立引擎，编辑器/验证/测试/模板/控制台，脚本持久化到 ConfigManager。 |
| `ClassifyTestPanel`（479 行） | 拖放单字符图、阈值/Gamma、预期字符、相似度结果（≥0.8 绿 / ≥0.5 黄 / 否则红）、保存图片到 `imageDir/分类测试/…`。 |
| `OcrTestPanel`（1546 行） | 详见 9.3。 |
| `OcrResultPanel`（1759 行） | 详见 9.4–9.7。 |
| `ImagePreprocessPanel`（684 行） | 图像二值化子标签 + 脚本子标签；阈值/Gamma/偏移/反色实时预览，左右分栏，Gamma LUT + 动态阈值。 |
| `PreprocessScriptPanel`（883 行） | 注册 23 个 `cv_*` 函数，但**均为桩实现**（直接返回入参或固定值），「覆盖内部二值化」尚未落地。 |
| `StringPresetPanel`（1510 行） | 9 列表格 + 图片预览 + 状态栏 + 8 个操作按钮；使用预设 → 备份参数 → 同步到界面；XML/DB 双后端；导入导出。 |

### 9.3 OCR 识别测试流程（`OcrTestPanel.runOcr()`，`:517-759`）

1. 参数：8 项基础参数优先取 `currentPreset`，否则 ConfigManager；扩展参数一律取 ConfigManager。
2. 构造 14 参 `TextBlobDetector` → 注入 Lua 引擎、`correctString`、`presetParams`（含字符相对位置 List<Map>）。
3. `detect()`（内部已执行文本定位 Lua）→ 备份 `rawRegions`。
4. 若预设启用且有相对位置：以**第一个检测框为基准**调用 `detectByRelativePosition()` → `finalRegions` + `setCorrectedRegions()`。
5. 逐区域生成 `Shape`（label=`correctString[i]`，score=0.5，points=4 角点图像坐标）。
6. **字符分类脚本 / OCR 后处理脚本分支仅日志 TODO（`:707-721`）**。
7. 结果写入 `OcrResultPanel`，可视化图保存，释放 Mat。

`runPaddleOcr()`（`:784-925`）：后台线程写临时图 → `ModelResourceLoader` 取模型 → `PaddleOcrEngine.initialize/runOcr/close`；按平均 Y 差>20 分行、同行按 X 排序，识别文本**回填「正确字符串」输入框**。

其他：`saveCharacterScreenshots()`（`:932-1056`）按字符分目录截图；`exportToJson()`（`:1367-1433`）导出 XAnyLabeling 兼容 JSON 到 `imageDir/JSON标注/`；`addToPreset()`（`:1092-1233`）把当前结果写回预设（字符相对位置由 `currentShapes` 按 X 排序生成，首字符基准 `(0,0)`）。

### 9.4 预设使用与参数还原闭环

- `StringPresetPanel.useSelectedPreset()`（`:706-782`）：`backupParametersBeforePreset()` → `ocrTestPanel.setCurrentPreset()`（填字符串、绿色「当前预设: X」标签）→ 8 项参数 + 字符相对位置写回 ConfigManager → 刷新 OCR 参数界面 → 切到 OCR 测试标签。
- `MainFrame.backupParametersBeforePreset()` / `restoreParameters()`（`:460-522`）：备份/还原 8 项参数 + 字符相对位置；还原后清除当前预设。备份**不含**行列间距、强制分割、多行排序、内部空隙、边界（与预设字段集一致）。
- 隐患：`StringPresetPanel.saveCurrentPreset()`（`:827-833`）无条件以 `getDbService()==null` 判定失败，XML 模式下 `dbService` 通常为 null，可能导致「保存预设」不可用。

### 9.5 坐标空间（`OcrResultPanel`，`:81-83`、`:624-707`、`:1116-1202`）

定义三套空间：`图像坐标空间`、`屏幕坐标空间`、`归一化坐标空间`，但下拉框只加入前两项（归一化分支存在却不可选）。四层坐标：**画布坐标**（相对 canvasPanel）→ **面板坐标**（+canvasPanel.getX/Y）→ 图像↔画布（`canvasToImage/imageToCanvas`，按 `scaleFactor` 与 `imgX/imgY`）。状态栏显示鼠标坐标、所在像素 RGB（灰度时单值）、`<图像> 坐标 = canvasPanel.getLocationOnScreen() + (imgX,imgY)`。

### 9.6 区域编辑与行基线

编辑模式互斥：拆分（紫色竖线 at 鼠标 X→图像坐标，单击切成两个 Shape）、合并（点击两框取外接矩形）、删除（点击即删）、元素选择（黄色粗框 + 红心 + Center/Size/Area）、图像原点（见 9.7）。注意编辑直接改 `OcrResultPanel.shapes`，**不会自动回写** `OcrTestPanel.currentShapes`。

行基线（`:1204-1375`）：四线本风格——顶线橙（取 minY）、中线绿（top+0.33h）、中线粉（top+0.66h）、基线黄（取 maxY）；`calculateRowAngle()` 用最小二乘线性回归求倾角，四条虚线平行倾斜。

### 9.7 图像原点校准与智能尺寸工具

- 原点校准（`:399-500`、`:1729-1758`）：进入模式后红色原点跟随图像左上角；点击命中（≤15px）后用屏幕坐标差修正 `offsetX/Y`，使鼠标坐标与图像坐标重合。
- `SmartDimensionTool`（780 行）：类 CAD 测量，10px 内吸附字符框边线，左键两次选边或右键候选菜单，按 `scaleFactor` 还原为原图像素距离；青色尺寸线 + 黄色 `"XX.Xpx"` 文字 + 品红端点。

---

## 10. 配套资源

### 10.1 `docs/`

OCR 算法论文与原理文档：`Real-time Scene Text Detection with Differentiable Binarization`（DBNet）、`DB-EAC and LSTR`、`DBNET三篇论文对比分析`、`广本OCR系统算法对比分析`、`字符级识别方案`、`文本区域探测原理`、`OCR算法总结`、`坐标系统详解`（.typ/.pdf）、`ROI区域编辑工具_20261124.md`，以及两张 OCRMax 界面截图。

### 10.2 `strings/`——证书字符串编号体系

面向四类车辆证书的字符串字典与重编号工具：

| 证书类型 | 标识 | 新编号范围 | 数量 |
|---|---|---|---|
| 环保清单 | env | 1001–1999 | 50 |
| 一致性证书 | coc | 2001–2999 | 123 |
| 合格证 | cert | 3001–3999 | 71 |
| 能耗证书 | energy | 4001–4999 | 6 |

共 250 个字符串实例（`strings/README.md:35`）。配套 `example_*.xml/xlsx`、`reassign_strings.py`（重分配编号）、`generate_xml.py`、`xml_to_xlsx.py`、`log_to_txt.py`、`log_to_typst.py`、`string_mapping.txt`、`ocr_directory.typ/pdf`、`tree_OCR识别_*.log`。子目录 `env1000/coc2000/cert3000/energy4000/` 各含 `strings.xml` 与 `strings.xlsx`，为「字符串预设」提供业务词典来源。

### 10.3 `scripts/`

`text_location_detectByRelativePosition.lua`：完整复现 `detectByRelativePosition` 算法（不依赖 OpenCV，可在任意 Lua 环境运行），可直接粘贴到软件「文本定位脚本」面板作为 `locate_text` 入口，用于 Java/Lua 两端结果对比验证（`PROGRAMMING.md:244-259`）。

### 10.4 `skills/`

- `umi-ocr-skill`：SKILL.md 为空文件（预留）。
- `preview-xanylabeling-skill`：基于 p5.js 的 Web 标注预览工具说明（支持 rotation/rectangle、缩放平移、标签切换），使用标准 snake_case JSON。
- `matrix-cli-skill`：Matrix 聊天室消息/文件发送 CLI（Python + `matrix-nio`）。**注意：其 SKILL.md 中包含明文访问令牌与密码示例，建议脱敏后再纳入版本库/文档流转**；本报告不复述这些凭据。

### 10.5 `models/`

`det.onnx`/`rec.onnx`/`dict.txt`（主用，同时复制到 resources）；`paddleocr-onnx/` 含 detection v3/v5、preprocessing（doc-orientation、doc-unwarping、textline-orientation）及 11 种语言（arabic/chinese/english/eslav/greek/hindi/korean/latin/tamil/telugu/thai）的 rec + dict + config。

---

## 11. 关键业务流程时序

### 11.1 启动

`ParoleDipinteApp.main` → `ConfigManager.init()` → `DarkBlueTheme.apply()` → `FontLoader.setGlobalFont()` → `new MainFrame()`（14 标签页 + 菜单 + 服务注入）→ 后台：H2 初始化/字符图生成 → `GlobalKvCore.setValue("dbService")` → `new MqttService` + 注入 3 个 Lua 引擎 → 按配置自动启动服务/Broker。

### 11.2 MQTT OCR 请求

`broker` → `messageArrived` → `processMessage`（过滤自响应、解包 `_mqtt_id`）→ 解析 `OcrRequest` → Base64 解码 → 参数合并（请求>预设>配置）→ `findPresetByName`（先 H2 后 XML）→ 构造 `TextBlobDetector` → `detect()`（内部执行文本定位 Lua）→ `detectByRelativePosition()`（若启用）→ 逐区域相似度/截图 → `OcrResponse` → QoS1 发布（必要时包装）→ `ocr_records` 落库。

### 11.3 UI OCR / 飞桨 OCR / 预设 / 日志

见 9.3、9.4 与第 4 节三条主链路。

---

## 12. 实现现状观察与风险清单

> 以下为静态分析发现的**客观事实**，按影响面分类，供后续维护优先级排序。

### 12.1 未完成 / 占位功能

1. `MqttService.java:564-578`：OCR 路径的字符分类脚本与 OCR 后处理脚本为 TODO；`executeCharClassify`/`executeOcrPostProcess` 全库无调用点。
2. `PreprocessScriptPanel.java:306-567`：23 个 `cv_*` 函数均为桩实现，无真实图像处理。
3. `OcrResultPanel`/`MainFrame:566-568`：「显示/隐藏单元格」仅打日志「待实现」。
4. `OcrResultPanel:81-83,183,1176-1180`：归一化坐标空间有常量与分支但下拉不可选。
5. `OcrTestPanel:294-298`：「显示/隐藏得分」按钮创建但未加入界面（菜单项仍可用）。
6. `StringPresetPanel:1274-1278`：「自动计算位置」为提示占位，且文案指向不存在的按钮名。
7. `OcrRequest.service`、`extraParams`、`ImageProcessor.grayscaleValue`、`CharLocationParams`、`isRegionSizeReasonable`、`extractAllBlobRegions`、`findBestMatchingRegion` 的 `charType` 参数均为未被使用的字段/代码。

### 12.2 数据一致性

1. H2 与 XML 两套预设存储 schema 不一致：`saveStringPreset` 漏写字符相对位置列；`XmlPresetStorage` 不存图片且与面板 XML 导入导出 schema 不兼容（丢 ID/图片/相对位置）。
2. `Shape` 的 camelCase 字段与 X-AnyLabeling 标准 snake_case 不兼容，外部工具互操作困难；UI 拆分/合并丢失 `groupId/description/difficult/shapeType/direction`。
3. `StringPresetPanel.updatePresetWithCurrentData()` 写回的是 ConfigManager 的值而非本次识别实际使用的预设值。
4. UI 编辑的 `OcrResultPanel.shapes` 不回写 `OcrTestPanel.currentShapes`。
5. 默认值在 `ConfigManager`、`StringPreset`、`OcrSettingsPanel` 三处重复定义（如恢复默认时 maxArea=100000 而表单默认 7000），易漂移。

### 12.3 时序与逻辑缺陷

1. **Lua 执行时序**：`rawRegions/correctedRegions` 在 `detect()` 之后才注入，脚本执行时读到 null（`MqttService:449-472` vs `TextBlobDetector:1482-1487,1416`）。
2. `detect()` 调用 `forceWidthSplit(textRegions, 0)` 使强制宽度分割在主流程永不触发。
3. `correctByMatchingAndInterpolation` 步骤 3 中 `sumScaleX` 与 `sumScaleY` 共用 `scaleCount`（仅 width>0 时递增）。
4. `mergeOverlappingRegionsWithGap` 默认空隙阈值 497/197 极大，合并过于激进；gap 用 `r1/r2` 计算而 bbox 用 `current[]`，多次合并后可能不一致。
5. `isResponseMessage`/`MqttPayloadWrapper.tryParse` 用朴素字符串包含判断，可能误判业务请求；解析失败静默降级。
6. `requestIdMap` 冗余；`OcrResponse.imageData` 回传原始请求图而非结果图；`flags` 从未赋值。
7. `CharRelativePosition.detectCharType` 分类顺序使全角标点被归为 `FULL_WIDTH`；`setCharacter()` 自动覆盖类型导致调用顺序敏感；仅按 UTF-16 首码元判断，代理对处理不正确。

### 12.4 并发、资源与性能

1. `ConfigManager` 静态属性仅 `init()` 同步，多线程读写存在竞态；每个 getter 打两次含调用栈的日志。
2. `LogUtil` 静态 `SimpleDateFormat` 非线程安全；方法入口/出口日志冗余严重。
3. `XmlPresetStorage` 全量读写无锁、非原子，异常可破坏文件；`MqttService.findPresetByName` 每次新建实例并全量解析。
4. `DatabaseService` 手工资源管理、无事务、无认证/加密；`ocr_records` 无限增长。
5. `GlobalKvCore.get()` 裸强转类型不安全；`key.toLowerCase()` 未用 `Locale.ROOT`（土耳其语区域问题）；`setValue(key,null)` 抛 NPE。
6. `MqttService` 重连后不重新订阅（cleanSession + MemoryPersistence + 无 connectComplete 补偿）。
7. `ModelResourceLoader` 临时目录名精确到秒，同秒重建可能复用。

### 12.5 跨平台与配置

1. `ConfigManager.getJarDirectory()` 用 `URI.getPath()`，Windows 中文/空格路径可能异常；开发态配置写到 `build/classes/java/main`。
2. `build.gradle` 的 `dist` 未包含 `config.properties`，首次运行必走默认配置；`build.py` 依赖 macOS `/usr/libexec/java_home`，Windows 不可用。
3. `MainFrame:941` 用 Unix `which mosquitto` 探测 Broker，Windows 上直接走 Python 回退。
4. 版本信息不一致：状态栏 `v1.0.59` vs 「关于」内置 `v1.0.0 / 2026-04-06`（`MainFrame:727-729`）。
5. 当前工程缺 `libs/` 与私有飞桨 jar，缺依赖无法编译/运行。
6. `skills/matrix-cli-skill` 含明文凭据，需脱敏。

---

## 13. 结论与建议

识字涂色是一套**功能完成度高、业务针对性强**的桌面 OCR 服务：GUI、MQTT 协议、字符定位算法、脚本扩展、词典资源都已成体系，v1.0.59 的相对位置定位算法尤其体现了针对「汉字被拆窄框」等真实场景的精细打磨。但其工程状态仍偏「快速迭代原型」：多处 TODO 占位、双存储不一致、脚本时序缺陷、协议字段名不兼容、线程与资源配置粗放。

建议优先级：

1. **P0**：补全 Lua 时序（先设 raw/corrected 再 detect 或拆分脚本执行点）；统一预设存储 schema（XML 与 H2 字段对齐、补图片与相对位置）；修复 MQTT 重连重新订阅。
2. **P1**：实现字符分类/OCR 后处理脚本接入与 `cv_*` 真实逻辑；统一 `Shape` 字段命名策略兼容 X-AnyLabeling；修复 `saveCurrentPreset` 在 XML 模式的 DB 依赖。
3. **P2**：收敛 ConfigManager 并发与日志开销、修复 `LogUtil` 日期格式线程安全、`GlobalKvCore` 用 `Locale.ROOT`；清理死代码与占位按钮；脱敏技能文档凭据。
4. **P3**：补齐 `libs/` 与构建验证，统一版本信息，完善 Windows 平台兼容性（Broker 探测、路径处理、构建脚本）。

---

## 附录 A：源码文件索引

| 路径（相对 ROOT） | 行数 | 职责 |
|---|---|---|
| `ParoleDipinteApp.java` | 50 | 入口：配置/主题/字体/主窗口 |
| `config/ConfigManager.java` | 791 | 静态配置中心 |
| `db/DatabaseService.java` | 428 | H2 持久化（字符图/OCR 记录/预设） |
| `db/XmlPresetStorage.java` | 305 | XML 伪数据库 |
| `image/CharacterGenerator.java` | 186 | 模板字符图生成（70×76/SimSun） |
| `image/ImageProcessor.java` | 266 | 预处理、动态阈值、IoU 相似度 |
| `image/TextBlobDetector.java` | 1610 | 检测、相对位置定位、Lua 后处理、可视化 |
| `lua/LuaScriptEngine.java` | 1039 | 定位/分类/后处理脚本引擎 |
| `lua/LogScriptEngine.java` | 554 | 日志过滤/任务脚本引擎 |
| `model/CharRelativePosition.java` | 297 | 字符相对位置模型 |
| `model/StringPreset.java` | 385 | 字符串预设模型 |
| `model/OcrRequest.java` / `OcrResponse.java` / `Shape.java` / `XAnyLabelingJson.java` | 212 / 67 / 99 / 109 | MQTT 与标注 JSON 模型 |
| `mqtt/MqttService.java` / `MqttPayloadWrapper.java` | 993 / 77 | MQTT 三主题服务 / 嵌套 JSON |
| `ui/MainFrame.java` | 1178 | 主窗口、菜单、服务生命周期 |
| `ui/LogPanel.java` / `OcrSettingsPanel.java` / `MqttSettingsPanel.java` / `PathSettingsPanel.java` / `SoftwareSettingsPanel.java` | 730 / 582 / 196 / 208 / 336 | 日志与设置面板 |
| `ui/LuaScriptPanel.java` / `OcrTestPanel.java` / `ClassifyTestPanel.java` / `OcrResultPanel.java` | 353 / 1546 / 479 / 1759 | 脚本、OCR 测试、分类测试、结果画布 |
| `ui/ImagePreprocessPanel.java` / `PreprocessScriptPanel.java` / `StringPresetPanel.java` / `SmartDimensionTool.java` | 684 / 883 / 1510 / 780 | 预处理、预处理脚本、预设管理、智能尺寸 |
| `ui/theme/DarkBlueTheme.java` | 237 | 深蓝主题与语法高亮配色 |
| `util/FontLoader.java` / `GlobalKvCore.java` / `LogUtil.java` / `ModelResourceLoader.java` / `XAnyLabelingJsonLoader.java` | 161 / 177 / 217 / 180 / 257 | 字体、全局 KV、日志、模型资源、标注加载 |

## 附录 B：协议速查

**MQTT 主题**：`/ampinspection/ocr/260407/raw`（经典 OCR）、`/ampinspection/classify/260407/raw`（字符分类）、`/ampinspection/binarize/260407/raw`（二值化）。

**嵌套包装**：`{"_mqtt_id":"<id>","payload":"<业务JSON字符串>"}`（收发一致）。

**OCR 响应**：`{"imageHash":"…","version":"3.3.4","shapes":[{"label":"字","score":0.95,"points":[[x1,y1],[x2,y2],[x3,y3],[x4,y4]],"shapeType":"rotation","direction":0.0}]}`；`flags` 通常缺省，`imageData` 默认不返回。

**分类响应**：`{"imageHash":"…","char":"字","score":0.95,"version":"3.3.4"}`。

**二值化请求/响应**：请求 `{imageHash,imageData,grayscale=128,gamma=0.5}`，响应 `{imageHash,imageData:"data:image/png;base64,..."}`。

**默认路径**：`$HOME/ampinspection/{data,images,logs}`；结果图 `imageDir/ocr_test_*.png`、字符截图 `imageDir/character_images/<folder>/…`、导出 JSON `imageDir/JSON标注/ocr_result_*.json`。
