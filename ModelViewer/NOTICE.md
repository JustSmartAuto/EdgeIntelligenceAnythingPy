# 第三方组件声明：Netron 浏览器版

- 来源：https://github.com/lutzroeder/netron
- 版本：9.4.0
- 许可证：MIT（见 `LICENSE-NETRON`）
- 同步脚本：`tools/sync_netron.py`（`.venv\Scripts\python.exe tools\sync_netron.py`）

## 同步方式

`tools/sync_netron.py` 将 `reference/netron-main/source/` 下全部文件复制到本目录，
仅排除与 Electron 桌面壳、Python 服务端绑定的文件：

`app.js`、`desktop.mjs`、`node.js`、`server.py`、`onnx.py`、`pytorch.py`、`__init__.py`、`index.html`。

本目录下的下列文件由本项目自行维护，不会在同步时被覆盖：

`index.html`、`host.js`、`viewer-main.js`、`tfjs.js`、`i18n.js`、`NOTICE.md`、`.netron-version`。

## 修改点

1. `view.js`（由同步脚本打补丁）
   - 在 `ModelFactoryService` 构造函数首部注册 `./tfjs`：让 `.json` 优先按 TensorFlow.js
     LayersModel / GraphModel 解析。
   - `ModelFactoryService.import()` 只预加载 `./message`，其余格式模块按需动态加载，
     降低首屏体积。
2. `index.js`（由同步脚本打补丁）
   - `preload()` 的模块列表改为 `viewer-main` / `host` / `view` / 基础格式模块，
     移除 `hdf5`、`python` 等大模块的预加载。
   - 页面 `load` 时不再直接构造 `browser.Host`，改为调用 `window.exports['viewer-main'].start()`。
3. 本项目新增文件
   - `index.html`：产品化入口页（标题、隐藏 Netron 品牌、中文欢迎文案、主题、CSP）。
   - `host.js`：继承 `browser.Host`，注入 token、去掉年龄检查/Consent/遥测、中文消息层。
   - `viewer-main.js`：启动入口，解析 `token` / `title` / `source` / `theme` 参数并与父页面通信。
   - `tfjs.js`：TensorFlow.js LayersModel / GraphModel 解析器（Netron 原生不支持）。
   - `i18n.js`：中文界面翻译层。

上游文件保持原样，升级 Netron 时只需替换 `reference/netron-main/` 后重新运行同步脚本。
