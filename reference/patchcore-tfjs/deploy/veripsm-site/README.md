# lab.siyuanchen.org/veripsm 静态镜像

来源：<https://lab.siyuanchen.org/veripsm/>（抓取时间 2026-12-18）。与 [../anomaly-site/](../anomaly-site/) 同属该站点页面镜像，作为 PatchCore 浏览器部署资料的补充参考。

## 内容

共 8 个文件 / 152 KB，按站点根路径原样保存：

```
veripsm-site/
├── veripsm/index.html                  # 演示主页（含 #demo-data 内联 JSON）
├── veripsm/how-it-works/index.html     # 原理页
├── _astro/Base.DKAivlqM.css            # 站点共享样式
├── _astro/index.astro_..._0_lang.Cuogxp3k.js  # 页面脚本（fetch /api/prove、/api/verify）
├── fonts/inter-latin-{400,500,600}-normal.woff2
└── favicon.svg
```

抓取明细见 [../veripsm-site.crawl.json](../veripsm-site.crawl.json)（每文件字节数与 Content-Type，错误列表为空）。

## 离线查看

页面使用 `/veripsm/...`、`/_astro/...`、`/fonts/...` 绝对路径，需以本站根目录启动静态服务器：

```bash
npx serve deploy/veripsm-site      # 或 python -m http.server -d deploy/veripsm-site 8080
# 打开 http://127.0.0.1:3000/veripsm/
```

## 已知限制

- 零知识证明与校验都在服务端完成：页面脚本请求 `POST /api/prove`、`POST /api/verify`，离线镜像只能查看界面，无法离线生成或验证证明。
- 页面通过 Cloudflare Insights 引入第三方统计脚本（`static.cloudflareinsights.com`），未纳入镜像。
- 站内其它区段（`/`、`/about-this-site/`、`/anomaly/`）不属于 `/veripsm/` 内容，未包含；其中 `/anomaly/` 另有 [../anomaly-site/](../anomaly-site/) 镜像。因此离线打开时这三处链接会 404。

## 授权

页面未标注具体许可，算法内容对应论文 <https://arxiv.org/abs/2611.34662>。镜像仅作本地技术参考，请勿再分发。
