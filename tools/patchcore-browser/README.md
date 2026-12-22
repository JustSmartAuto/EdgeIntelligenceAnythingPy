# PatchCore 离线异常检测（PatchCoreBrowser）

把 [reference/patchcore-tfjs](../../reference/patchcore-tfjs) 的 TF.js 实现打包成的**独立离线小工具**：单个 EXE 内嵌网页、TF.js 运行时、主干权重、memory bank、示例图片以及 **WebView2 界面**，双击即用，不依赖 Node/Python/网络。

打包方式参考 [tools/sam3-onnx-browser](../sam3-onnx-browser)：`dotnet build` 出单文件 EXE + 应用图标。

## 使用

```powershell
.\dist\PatchCoreBrowser.exe        # 打开内嵌 WebView2 窗口
```

- 窗口顶部工具条：地址、刷新、外部浏览器、退出；底部显示模型来源与加载状态。
- 「使用内置 Grid 训练」读取内嵌的 `train__good.avif` 全部 264 帧建立 memory bank；也可选择自己的正常样本动画 AVIF，调整 Coreset 比例与训练帧上限。
- 「训练输入」可选 **模型尺寸**（Resize + CenterCrop 到模型输入，默认 64px）或 **原图尺寸**（不缩放，仅居中裁成 32 的整数倍正方形，Grid 即 1024px）；原图尺寸训练结束后检测自动沿用同一尺度。
- 高分辨率训练时 patch 总量可达数百万，页面用固定上限的 patch 池（默认 50000）按帧均匀蓄水池采样后再做 coreset，内存与耗时可控；64px 训练量低于上限，结果与全量完全一致。
- 「选择 AVIF / 图片」支持普通图片、静态 AVIF 和动画 AVIF；动画可按帧号逐帧检测。
- 「推理输入」可选 **随模型**（使用训练时的输入尺寸）或 **原图尺寸**（按当前图片自身分辨率推理，不缩放）。
- 内置 Grid 测试集包含 21 张正常帧与 57 张缺陷帧，可按类别、帧号或随机抽帧测试；「评估全部 Grid 测试帧」计算图像级 AUROC、最佳 F1 与判定阈值。
- 「随机合成样例」保留原有的合成纹理演示。分数 = 每个 patch 到 memory bank 的最近邻平方 L2 距离的图像级最大值，**不同模型/类别之间不可比较**。
- 右侧异常热图：patch 分数 → 双线性放大 → 高斯平滑（σ=4）。
- 若系统缺少 WebView2 Runtime，窗口会给出提示并自动改用外部浏览器打开同一地址。

命令行参数：

| 参数 | 说明 |
| --- | --- |
| `--port <n>` | 指定端口（默认随机空闲端口） |
| `--no-browser` | 不自动回退到外部浏览器 |
| `--serve-only` | 无界面模式，仅供脚本/无桌面环境调用 |

## 替换为自己的模型

内置模型是 **tiny 主干 + 合成数据 bank**，只用于验证流程，不具备工业检测能力。要检测真实工件：

1. 在 [reference/patchcore-tfjs](../../reference/patchcore-tfjs) 里准备主干与模型：
   ```bash
   python scripts/convert_weights.py --backbone wideresnet50 --pretrained   # 生成 models/wideresnet50
   node train.js --data /path/to/mvtec --class bottle --backbone wideresnet50 \
                 --resize 256 --imagesize 224 --out outputs/models/bottle
   ```
2. 把模型目录放到 **EXE 同级的 `model\`** 下（需要包含 `model.json`、`bank.bin`；主干按 `model.json` 里的 `backbone.dir` 相对路径解析，找不到时回退到 `model\` 内）：
   ```
   PatchCoreBrowser.exe
   model\
     model.json  bank.bin  manifest.json  weights.bin   # 小主干会自带权重
   ```
3. 重新启动 EXE，窗口会显示「模型来源：exe 同目录 model\（外部模型）」。

## 目录

```
patchcore-browser/
├── PatchCoreBrowser.csproj      # net48 WinExe，web/ 全部作为内嵌资源
├── Program.cs                   # 本地 HTTP 服务 + WebView2 主窗口（含外部浏览器回退）
├── FodyWeavers.xml              # Costura：把 WebView2 托管 DLL 并入 EXE
├── build.ps1                    # 构建并复制到 dist/
├── Assets/patchcore.ico|png     # 应用图标（EXE 图标 + 页面 favicon）
├── native/WebView2Loader.dll    # WebView2 原生加载器（构建时内嵌，运行时解压到临时目录）
├── web/                         # 内嵌的离线站点（来自 reference/patchcore-tfjs）
│   ├── index.html  demo.js  samples.json  samples/*.png  patchcore.ico
│   ├── src/*.js                 # PatchCore TF.js 实现（ops/backbone/patchcore/...）
│   ├── vendor/tf.min.js  tf-backend-webgpu.min.js
│   ├── dataset/grid.json        # Grid 训练/测试清单（264 训练帧、78 测试帧）
│   ├── dataset/grid/            # 构建时从 tests/mvtec_ad1/grid 复制，不重复提交
│   └── model/                   # 内置示例模型（tiny 主干 + bank）
└── dist/PatchCoreBrowser.exe    # 构建产物（单文件，可直接分发）
```

资源映射约定：EXE 内资源名形如 `pcwebsrc\ops.js`，HTTP 路径 `/src/ops.js` 直接对应；`/tf.js`、`/tf-backend-webgpu.js`、`/model/*`、`/backbone/*`、`/samples/*`、`/samples.json`、`/patchcore.ico` 由 `Program.cs` 路由。

## 重新构建

```powershell
.\build.ps1     # dotnet restore/build，输出 dist\PatchCoreBrowser.exe
```

需要 .NET SDK（本机 9.0 已验证，目标框架 net48）。`web/` 变化后无需改代码，重新 build 即可重新内嵌。

构建脚本会先把 `../../tests/mvtec_ad1/grid/` 原样同步到 `web/dataset/grid/`，再由 `web/**/*` 内嵌规则打进 EXE；该复制目录已加入 `.gitignore`，数据集仍只在 `tests/` 下维护一份。分发的 EXE 可脱离源码目录独立运行。

## 已知限制

- 需要系统安装 **WebView2 Runtime**（Windows 10/11 通常随 Edge 自带；缺失时回退到外部浏览器）。动画 AVIF 逐帧解码依赖 Chromium `ImageDecoder`；不支持时普通图片和静态 AVIF 仍可使用，动画建库会给出升级提示。
- 首次构建需联网还原 `Microsoft.Web.WebView2` 与 `Costura.Fody` 包；产物本身离线可用。
- 内置示例模型是随机初始化的 tiny 主干，适合验证 AVIF 建库与检测链路；真实精度取决于 ImageNet 主干与真实训练数据。
- 原图尺寸训练受限于浏览器内存：patch 超过池上限时按帧均匀采样，等价于对 patch 集合做固定容量抽样，指标可能略低于全量 coreset。
- Grid 数据来自 MVTec AD，许可证为 **CC BY-NC-SA 4.0**，内嵌的 `license.txt` 保留完整条款；商用前需确认授权边界。
- 浏览器后端优先 WebGPU，其次 WebGL，最后 CPU；WebGL 首次推理含着色器编译约需数秒。
- 服务只监听本机回环地址，不做局域网共享；关闭窗口即停止服务。
- 上传图片只在 WebView2 内存中处理，不上传、不落盘。
