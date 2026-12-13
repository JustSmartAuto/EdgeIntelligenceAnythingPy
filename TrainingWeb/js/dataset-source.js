/* 从数据集管理器（服务端 /api/datasets）直接读取训练数据：图片 + X-AnyLabeling 标注 */
(function () {
  "use strict";

  function getToken() {
    try { return new URLSearchParams(location.search).get("token") || ""; } catch (e) { return ""; }
  }
  function apiUrl(path) {
    var t = getToken();
    return t ? path + (path.indexOf("?") >= 0 ? "&" : "?") + "token=" + encodeURIComponent(t) : path;
  }
  function authHeaders() {
    var h = {}, t = getToken();
    if (t) h["X-Token"] = t;
    return h;
  }
  async function fetchJson(path) {
    var resp = await fetch(apiUrl(path), { headers: authHeaders() });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }

  async function listDatasets() {
    var data = await fetchJson("/api/datasets");
    return data.datasets || [];
  }

  async function listAllImages(datasetId) {
    var items = [], page = 1, total = Infinity;
    while (items.length < total) {
      var data = await fetchJson("/api/datasets/" + datasetId + "/images?page=" + page + "&size=500");
      var batch = data.items || [];
      total = data.total || 0;
      items = items.concat(batch);
      if (!batch.length) break;
      page++;
    }
    return items;
  }

  // 有限并发下载，避免一次性发起过多请求
  async function mapLimit(items, limit, worker, onProgress) {
    var results = new Array(items.length), index = 0, done = 0, errors = [];
    async function run() {
      while (index < items.length) {
        var i = index++;
        try { results[i] = await worker(items[i], i); }
        catch (e) { results[i] = null; errors.push(e.message || String(e)); }
        done++;
        if (onProgress) onProgress(done, items.length);
      }
    }
    var workers = [];
    for (var k = 0; k < Math.min(limit, items.length); k++) workers.push(run());
    await Promise.all(workers);
    if (errors.length && errors.length === items.length) throw new Error(errors[0]);
    return { results: results, failed: errors.length };
  }

  function baseName(path) { return String(path || "").replace(/\\/g, "/").split("/").pop(); }
  function extOf(item) {
    var m = /\.[A-Za-z0-9]{1,5}$/.exec(baseName(item.sourcePath));
    if (m) return m[0].toLowerCase();
    return { "image/png": ".png", "image/bmp": ".bmp", "image/webp": ".webp", "image/tiff": ".tif", "image/avif": ".avif" }[String(item.mime || "").toLowerCase()] || ".jpg";
  }
  function safeLabel(label) { return String(label || "").replace(/[\\/:*?"<>|]+/g, "_").trim() || "未分类"; }

  async function fetchFile(item, task) {
    var resp = await fetch(apiUrl("/api/images/" + item.id + "/raw"), { headers: authHeaders() });
    if (!resp.ok) throw new Error("图片下载失败 id=" + item.id);
    var blob = await resp.blob();
    var name = "img_" + item.id + extOf(item);
    // 分类任务沿用“父目录即类别”的约定，与本地目录导入保持一致
    if (task === "classify") name = safeLabel(item.classifyLabel) + "/" + name;
    return new File([blob], name, { type: item.mime || blob.type || "image/jpeg" });
  }

  function convertShape(s, task) {
    var shapeType = s.shapeType || s.shape_type || "";
    var tool = s.tool || "";
    if (!tool) tool = (task === "segment" && String(shapeType).toLowerCase() === "polygon") ? "segment" : "locate";
    return { label: s.label, points: s.points, box: s.box, shapeType: shapeType, tool: tool };
  }

  async function fetchAnnotation(rec, task) {
    var resp = await fetch(apiUrl("/api/images/" + rec.item.id + "/xany"), { headers: authHeaders() });
    if (resp.status === 404) return null;
    if (!resp.ok) throw new Error("标注读取失败 id=" + rec.item.id);
    var obj = await resp.json();
    var width = obj.imageWidth || rec.item.width || 0, height = obj.imageHeight || rec.item.height || 0;
    if (!width || !height) return null;
    return {
      file: rec.file.name, name: rec.file.name,
      width: width, height: height,
      shapes: (obj.shapes || []).map(function (s) { return convertShape(s, task); })
    };
  }

  /**
   * 加载整个数据集为训练页可用的 files + annotations。
   * onProgress(done, total, phase)，phase 为“下载图片”或“读取标注”。
   */
  async function load(dataset, task, onProgress) {
    var items = await listAllImages(dataset.id);
    var skipped = 0;
    var picked = items.filter(function (it) {
      if (task === "classify") return !!String(it.classifyLabel || "").trim();
      return !!it.annotated;
    });
    skipped = items.length - picked.length;
    if (!picked.length) {
      throw new Error(task === "classify" ? "该数据集没有带分类标签的图片，请先在数据标注页设置分类" : "该数据集没有已标注图片，请先在数据标注页完成标注");
    }
    var downloaded = await mapLimit(picked, 4, function (item) {
      return fetchFile(item, task).then(function (file) { return { item: item, file: file }; });
    }, function (done, total) { if (onProgress) onProgress(done, total, "下载图片"); });
    var records = downloaded.results.filter(Boolean);
    skipped += downloaded.failed;
    if (!records.length) throw new Error("图片全部下载失败");

    var files = records.map(function (r) { return r.file; }), annotations = [];
    if (task !== "classify") {
      var anns = await mapLimit(records, 4, function (rec) { return fetchAnnotation(rec, task); },
        function (done, total) { if (onProgress) onProgress(done, total, "读取标注"); });
      annotations = anns.results.filter(Boolean);
      skipped += records.length - annotations.length;
    }
    var sourceByFile = {};
    records.forEach(function (rec) {
      sourceByFile[rec.file.name] = {
        datasetId: String(dataset.id),
        imageId: String(rec.item.id),
        sourcePath: rec.item.sourcePath || rec.item.fileName || "",
        splitKey: "dataset:" + dataset.id + "/image:" + rec.item.id
      };
    });
    return { files: files, annotations: annotations, skipped: skipped, total: items.length, items: items, sourceByFile: sourceByFile };
  }

  window.DatasetSource = { listDatasets: listDatasets, listAllImages: listAllImages, load: load };
})();
