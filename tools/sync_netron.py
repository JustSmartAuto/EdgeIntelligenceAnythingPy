"""把 Netron 9.4.0 的浏览器子集同步到 ModelViewer/ 并打上定制补丁。

用法：
    .venv\\Scripts\\python.exe tools\\sync_netron.py

同步策略：
- 复制 reference/netron-main/source/ 下全部文件到 ModelViewer/，排除桌面/服务端文件与 index.html；
- 写入 .netron-version 版本标记；
- 对 view.js、index.js 打补丁（幂等，锚点缺失直接失败退出）；
- 复制 LICENSE 到 ModelViewer/LICENSE-NETRON，生成 ModelViewer/NOTICE.md。

本项目自有文件（index.html、host.js、viewer-main.js、tfjs.js、i18n.js、NOTICE.md）不在同步覆盖范围内。
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "reference" / "netron-main" / "source"
LICENSE = ROOT / "reference" / "netron-main" / "LICENSE"
TARGET = ROOT / "ModelViewer"
VERSION = "9.4.0"

EXCLUDE = {
    "app.js",
    "desktop.mjs",
    "node.js",
    "server.py",
    "onnx.py",
    "pytorch.py",
    "__init__.py",
    "index.html",
}

OWNED = {
    ".netron-version",
    "NOTICE.md",
    "index.html",
    "host.js",
    "viewer-main.js",
    "tfjs.js",
    "i18n.js",
}

# ---------------------------------------------------------------------------
# view.js 补丁
# ---------------------------------------------------------------------------

TFJS_REGISTER = (
    "        this.register('./tfjs', ['.json'], [], "
    '[/^\\s*\\{\\s*"format"\\s*:\\s*"layers-model"/, /^\\s*\\{[\\s\\S]{0,200}"modelTopology"/]);\n'
)
TFJS_REGISTER_ANCHOR = "        this.register('./message', "
TFJS_REGISTER_MARK = "this.register('./tfjs'"

VIEW_IMPORT_ORIGINAL = """    async import() {
        if (this._host.type === 'Browser' || this._host.type === 'Python') {
            const modules = ['./message', './onnx', './pytorch', './tflite', './mlnet', './onnx-proto', './onnx-schema', './tflite-schema'];
            const assets = ['onnx-metadata.json', 'pytorch-metadata.json', 'tflite-metadata.json'];
            await Promise.all([
                ...modules.map((module) => this._host.require(module).catch(() => {})),
                ...assets.map((asset) => this._host.asset(asset).catch(() => {})),
            ]);
        }
    }"""

VIEW_IMPORT_PATCHED = """    async import() {
        if (this._host.type === 'Browser' || this._host.type === 'Python') {
            // 仅保留 message 模块；其余格式在首次匹配时由 _require 动态加载。
            await this._host.require('./message').catch(() => {});
        }
    }"""

# ---------------------------------------------------------------------------
# index.js 补丁
# ---------------------------------------------------------------------------

INDEX_MODULES_ORIGINAL = """    var modules = [
        ['view'],
        ['json', 'xml', 'protobuf', 'hdf5', 'grapher', 'browser'],
        ['base', 'text', 'flatbuffers', 'flexbuffers', 'zip',  'tar', 'python']
    ];"""

INDEX_MODULES_PATCHED = """    var modules = [
        ['viewer-main'],
        ['host'],
        ['view'],
        ['json', 'xml', 'protobuf', 'grapher', 'browser'],
        ['base', 'text', 'flatbuffers', 'flexbuffers', 'zip', 'tar']
    ];"""

INDEX_START_ORIGINAL = """    window.exports.preload(function(value, error) {
        if (error) {
            window.exports.terminate(error.message);
        } else {
            var host = new window.exports.browser.Host();
            window.__view__ = new window.exports.view.View(host);
            window.__view__.start();
        }
    });"""

INDEX_START_PATCHED = """    window.exports.preload(function(value, error) {
        if (error) {
            window.exports.terminate(error.message);
        } else {
            window.exports['viewer-main'].start();
        }
    });"""

NOTICE = """# 第三方组件声明：Netron 浏览器版

- 来源：https://github.com/lutzroeder/netron
- 版本：{version}
- 许可证：MIT（见 `LICENSE-NETRON`）
- 同步脚本：`tools/sync_netron.py`（`.venv\\Scripts\\python.exe tools\\sync_netron.py`）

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
"""


class PatchError(Exception):
    pass


def read_text(path):
    return path.read_text(encoding="utf-8")


def write_text(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")


def copy_sources():
    if not SOURCE.is_dir():
        raise PatchError(f"未找到 Netron 源码目录：{SOURCE}")
    TARGET.mkdir(parents=True, exist_ok=True)
    copied = 0
    for file in sorted(SOURCE.iterdir()):
        if not file.is_file() or file.name in EXCLUDE:
            continue
        if file.name in OWNED:
            raise PatchError(f"同步文件与自有文件冲突：{file.name}")
        shutil.copy2(file, TARGET / file.name)
        copied += 1
    return copied


def patch_view_register(text):
    if TFJS_REGISTER_MARK in text:
        return text
    index = text.find(TFJS_REGISTER_ANCHOR)
    if index == -1:
        raise PatchError("view.js 中找不到构造函数锚点 this.register('./message', ...)")
    text = text[:index] + TFJS_REGISTER + text[index:]
    if text.count(TFJS_REGISTER_MARK) != 1:
        raise PatchError("view.js 补丁后 ./tfjs 注册行数量不为 1")
    return text


def patch_view_import(text):
    if VIEW_IMPORT_PATCHED in text:
        return text
    if VIEW_IMPORT_ORIGINAL not in text:
        raise PatchError("view.js 中找不到 ModelFactoryService.import() 原始实现")
    return text.replace(VIEW_IMPORT_ORIGINAL, VIEW_IMPORT_PATCHED, 1)


def patch_index_modules(text):
    if "['viewer-main']" in text:
        return text
    if INDEX_MODULES_ORIGINAL not in text:
        raise PatchError("index.js 中找不到 preload 模块列表")
    return text.replace(INDEX_MODULES_ORIGINAL, INDEX_MODULES_PATCHED, 1)


def patch_index_start(text):
    if "window.exports['viewer-main'].start()" in text:
        return text
    if INDEX_START_ORIGINAL not in text:
        raise PatchError("index.js 中找不到 window load 启动块")
    return text.replace(INDEX_START_ORIGINAL, INDEX_START_PATCHED, 1)


def apply_patches():
    view_path = TARGET / "view.js"
    if not view_path.is_file():
        raise PatchError(f"未找到 {view_path}")
    text = read_text(view_path)
    text = patch_view_register(text)
    text = patch_view_import(text)
    write_text(view_path, text)

    index_path = TARGET / "index.js"
    if not index_path.is_file():
        raise PatchError(f"未找到 {index_path}")
    text = read_text(index_path)
    text = patch_index_modules(text)
    text = patch_index_start(text)
    write_text(index_path, text)


def copy_license():
    if LICENSE.is_file():
        shutil.copy2(LICENSE, TARGET / "LICENSE-NETRON")
        return True
    return False


def main():
    try:
        copied = copy_sources()
        write_text(TARGET / ".netron-version", f"{VERSION}\n")
        apply_patches()
        licensed = copy_license()
        write_text(TARGET / "NOTICE.md", NOTICE.format(version=VERSION))
    except PatchError as error:
        sys.exit(f"同步失败：{error}")
    print(f"Netron {VERSION} 同步完成：{copied} 个文件 -> {TARGET}")
    print("补丁：view.js 注册 ./tfjs + import() 精简；index.js 启动 viewer-main")
    if not licensed:
        print("警告：未找到 LICENSE，已跳过 LICENSE-NETRON")


if __name__ == "__main__":
    main()
