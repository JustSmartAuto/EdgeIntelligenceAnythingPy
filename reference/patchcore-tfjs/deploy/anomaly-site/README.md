# lab.siyuanchen.org/anomaly 静态镜像

来源：<https://lab.siyuanchen.org/anomaly/>（抓取时间 2026-12-18）。作为 [../DEPLOY.md](../DEPLOY.md) 中 PatchCore 浏览器部署资料的补充。

## 内容

共 29 个文件 / 354 KB，按站点根路径原样保存，可直接当作静态站点根目录：

```
anomaly-site/
├── anomaly/index.html                 # 页面主体（含 #ad-data 样例/模型清单 JSON）
├── anomaly/gallery/*.jpg              # 25 张 MVTec 样例缩略图
├── _astro/Base.DKAivlqM.css           # 站点共享样式
├── _astro/index.astro_..._0_lang.CK15C2BV.js  # 页面脚本
└── favicon.svg
```

抓取明细见 [../anomaly-site.crawl.json](../anomaly-site.crawl.json)（每个文件的字节数与 Content-Type，错误列表为空）。

## 离线查看

页面使用 `/anomaly/...`、`/_astro/...` 等**绝对路径**，需以本站根目录启动一个静态服务器：

```bash
npx serve deploy/anomaly-site      # 或 python -m http.server -d deploy/anomaly-site 8080
# 打开 http://127.0.0.1:3000/anomaly/
```

## 已知限制

- 页面的「运行模型」按钮会 `POST /api/ad/predict` 到线上服务端，推理本身**不在浏览器内**完成，因此离线镜像只能查看页面与画廊，无法离线执行检测。
- `#ad-data` 中的 `file` 字段指向 `anomaly/gallery/*.png` 原图，这些原图仅服务端可读（公开访问返回 404），镜像中保留的是页面上实际展示的 `.jpg` 缩略图。
- 站点其它页面（`/veripsm/`、`/about-this-site/` 等）不在 `anomaly/` 路径下，未纳入本次镜像。

## 授权

页面内容遵循 CC BY-NC-SA 4.0（页面页脚链接），算法出自论文 <https://doi.org/10.1016/j.engappai.2025.110740>，样例图片来自 MVTec AD。仅作本地技术参考，请勿用于商业再分发。
