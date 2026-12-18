# PatchCore 0.2.0：浏览器操作指南

在支持 WebAssembly 以及摄像头或麦克风的浏览器中，通过 HTTPS 打开 [PatchCore](https://patchcore.org/)。
其响应式 HTML、CSS 与 JavaScript 界面会以 WebAssembly 的形式，在本机运行共享的 Rust PatchCore 推理核心。
兼容地址 [https://patchcore.org/app.html](https://patchcore.org/app.html) 打开的是同一个应用。
无需安装原生程序或浏览器扩展。

## 启动作业站

1. 选择要监控的摄像头和/或麦克风，然后开始采集。浏览器询问时，请为所选输入授予权限。
2. 保持摄像头、光照与麦克风位置稳定。在学习阶段以及随后的独立校准阶段，只展示已确认的正常运行状态。
3. 观察状态、分数与异常视图。要在实际设备上，用未参与学习的正常运行样本和有代表性的异常样本来验证正常参考；仅有分数并不能证明过程是安全的。
4. 关闭页面前导出已学习的特征库（bank）。导入兼容的特征库可复用同一份参考；但架构、输入分辨率与区域布局必须一致。区域集合使用 `.pcbundle`；一旦改动布局，就需要重新学习正常参考。
5. 选择“停止”以释放采集。这只会停止浏览器中的监控，不会停止任何已连接的机械设备。

操作员布局位于 [https://patchcore.org/?operator=1](https://patchcore.org/?operator=1)。
在移动设备上请让页面保持在前台。浏览器/设备的能力决定了可用的摄像头、麦克风与加速选项。
可用触摸、鼠标或键盘操作屏幕控件。

## 模型与完整性

视觉推理会从预训练的 Small、Medium、Large 三种 MobileNetV4 模型中选择。
首次下载模型需要联网。声学推理使用确定性的 16 kHz 单声道频谱 patch，不依赖预训练音频权重。
原生可执行文件与源码归档不属于本次浏览器部署的一部分。

| 预训练视觉模型 | SHA-256 |
| --- | --- |
| [mobilenetv4-small-128.pcm](https://patchcore.org/downloads/mobilenetv4-small-128.pcm) | `01c46a4de869c2f4deb9fcdb7662ae0a4a80333402f574458a7e4c3a7ec1682d` |
| [mobilenetv4-medium-128.pcm](https://patchcore.org/downloads/mobilenetv4-medium-128.pcm) | `11b1a1aa61867fe4a8de3861678914faa3dd973182d26b09053178ebc1b7f62a` |
| [mobilenetv4-large-128.pcm](https://patchcore.org/downloads/mobilenetv4-large-128.pcm) | `51d375046cdd7887a11f0ed61a65c1d700611b7b08220cab9724d3a7174d5f7f` |

当前 [manifest](https://patchcore.org/downloads/manifest.json) 与
[SHA256SUMS](https://patchcore.org/downloads/SHA256SUMS) 列出了已发布的全部资产。
[打包元数据](https://patchcore.org/downloads/mobilenetv4-bundle.json) 标明了每种架构及其校验和；
相邻的 JSON 文件记录了来源信息。
请保留[项目许可证](https://patchcore.org/downloads/LICENSE)、
[模型许可证](https://patchcore.org/downloads/LICENSE-MOBILENET) 以及
[浏览器依赖声明](https://patchcore.org/downloads/THIRD-PARTY-NOTICES.txt)。

## 隐私与参考变更

摄像头画面、麦克风采样、已学习的特征库以及会话分数都在本地处理。
该静态网站只提供应用代码与模型文件，没有任何采集数据的上传接口或分析脚本。
采集权限仅在操作员启动某个输入时请求。导出特征库或会话会生成本地下载文件；是否分享该文件由用户自行决定。

当前会话与基线复核队列只保存在浏览器内存中。在重新加载或关闭标签页之前，请先导出所需内容。
基线更新建议要求逐条复核每个采集样本。只接受已确认的正常运行状态；启用建议并不会自动批准样本。
更换模型、场景、麦克风增益或区域布局都可能需要重新训练。

## 面向 AI 智能体的说明

使用浏览器应用及其真实控件。仅对用户已授权的输入启动采集。
只学习已确认的正常运行状态，并使用独立的正常观测样本进行校准。
绝不自动接受基线建议。替换参考之前，先保存本地已学习的特征库。
分发资产时校验公开的模型哈希值。不要在共享产物中包含凭据、采集的媒体、个人标识符与本地路径。
