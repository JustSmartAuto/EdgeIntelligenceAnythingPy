/* 训练历史：训练结束后把模型与参数保存到服务端数据库，并提供列表 / 下载 / 删除 */
(function () {
  "use strict";

  function getToken() {
    try { return new URLSearchParams(location.search).get("token") || ""; } catch (e) { return ""; }
  }
  function apiUrl(path) {
    var t = getToken();
    return t ? path + (path.indexOf("?") >= 0 ? "&" : "?") + "token=" + encodeURIComponent(t) : path;
  }
  function authHeaders(extra) {
    var h = { "Content-Type": "application/json" }, t = getToken();
    if (t) h["X-Token"] = t;
    if (extra) for (var k in extra) h[k] = extra[k];
    return h;
  }

  async function listRuns() {
    var resp = await fetch(apiUrl("/api/training-runs"), { headers: authHeaders() });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data.runs || [];
  }

  async function saveRun(payload) {
    var resp = await fetch(apiUrl("/api/training-runs"), {
      method: "POST", headers: authHeaders(), body: JSON.stringify(payload || {})
    });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }

  async function deleteRun(id) {
    var resp = await fetch(apiUrl("/api/training-runs/" + id), { method: "DELETE", headers: authHeaders() });
    var data = await resp.json().catch(function () { return {}; });
    if (!resp.ok) throw new Error(data.error || ("HTTP " + resp.status));
    return data;
  }

  function saveBlob(blob, name) {
    var a = document.createElement("a"), url = URL.createObjectURL(blob);
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1500);
  }

  async function download(id, kind, name) {
    var resp = await fetch(apiUrl("/api/training-runs/" + id + "/" + kind), { headers: authHeaders() });
    if (!resp.ok) {
      var data = await resp.json().catch(function () { return {}; });
      throw new Error(data.error || ("HTTP " + resp.status));
    }
    saveBlob(await resp.blob(), name || kind);
  }

  // ---------- 展示工具 ----------
  var TASK_LABEL = { classify: "分类", locate: "定位", segment: "分割" };
  var ARCH_LABEL = { cnn: "轻量 CNN", vit: "ViT", grid: "网格 CNN", nanodet: "NanoDet-Plus", unet: "U-Net-lite", nanosam: "NanoSAM" };
  var STATUS_LABEL = { success: "成功", done: "成功", paused: "已暂停", failed: "失败", training: "训练中" };

  function fmtTime(ms) {
    if (!ms) return "-";
    var d = new Date(Number(ms));
    function p2(n) { return (n < 10 ? "0" : "") + n; }
    return d.getFullYear() + "-" + p2(d.getMonth() + 1) + "-" + p2(d.getDate()) + " " + p2(d.getHours()) + ":" + p2(d.getMinutes());
  }
  function fmtBytes(n) {
    n = Number(n) || 0;
    if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
    if (n >= 1024) return (n / 1024).toFixed(1) + " KB";
    return n + " B";
  }
  function metricText(run) {
    var m = run.metrics || {}, best = m.best || {};
    var field = run.task === "classify" ? "valAccuracy" : run.task === "locate" ? "valMAP50" : "valDice";
    var v = best[field];
    if (typeof v !== "number" || isNaN(v)) v = m[field];
    var label = run.task === "classify" ? "准确率" : run.task === "locate" ? "mAP@0.5" : "Dice";
    return (typeof v === "number" && !isNaN(v)) ? label + " " + v.toFixed(4) : "无验证指标";
  }
  function archText(run) {
    var a = run.task === "classify" ? run.arch : run.task === "locate" ? run.detArch : run.segArch;
    return ARCH_LABEL[a] || a || "-";
  }
  function epochText(run) {
    var done = Number(run.historyLength || 0);
    var total = Number((run.config || {}).epochs || 0);
    return done + "/" + (total || "?") + " epoch";
  }
  function splitText(run) {
    var ds = run.config && run.config.dataSplit;
    if (!ds) return "自动 8:2（旧版默认）";
    var counts = "训练 " + (ds.trainCount == null ? "?" : ds.trainCount) + " / 测试 " + (ds.testCount == null ? "?" : ds.testCount);
    if (ds.mode === "manual") return "手动划分（" + counts + "）";
    if (ds.mode === "ratio") {
      var t = Math.round(Number(ds.testRatio || 0.2) * 10);
      return "训练 " + (10 - t) + " : 测试 " + t + "（" + counts + "）";
    }
    return "自动 8:2（" + counts + "）";
  }

  function renderItem(run, host) {
    var item = document.createElement("div");
    item.className = "th-item";
    var status = String(run.status || "success");
    var head = document.createElement("div");
    head.className = "th-row";
    var name = document.createElement("span");
    name.className = "th-name";
    name.textContent = run.name || ((TASK_LABEL[run.task] || run.task || "") + "模型");
    name.title = name.textContent;
    var badge = document.createElement("span");
    badge.className = "th-badge " + (status === "failed" ? "fail" : status === "paused" ? "warn" : "ok");
    badge.textContent = STATUS_LABEL[status] || status;
    head.appendChild(name); head.appendChild(badge);

    var meta = document.createElement("div");
    meta.className = "th-meta";
    meta.textContent = (TASK_LABEL[run.task] || run.task || "-") + " · " + archText(run) +
      " · " + (run.inputSize || "-") + "×" + (run.inputSize || "-") + " · " + epochText(run) +
      " · " + splitText(run);

    var info = document.createElement("div");
    info.className = "th-info";
    info.textContent = metricText(run) + " · " + fmtTime(run.createdAt) + " · " + fmtBytes(run.weightsBytes);

    var acts = document.createElement("div");
    acts.className = "th-acts";
    var btnParams = document.createElement("button");
    btnParams.type = "button"; btnParams.className = "btn th-btn"; btnParams.textContent = "参数";
    var btnDown = document.createElement("button");
    btnDown.type = "button"; btnDown.className = "btn th-btn"; btnDown.textContent = "下载模型";
    var btnDel = document.createElement("button");
    btnDel.type = "button"; btnDel.className = "btn th-btn danger"; btnDel.textContent = "删除";
    acts.appendChild(btnParams); acts.appendChild(btnDown); acts.appendChild(btnDel);

    var params = document.createElement("pre");
    params.className = "th-params";
    params.hidden = true;
    params.textContent = JSON.stringify({
      status: status, error: run.error || "",
      arch: { classify: run.arch, locate: run.detArch, segment: run.segArch },
      inputSize: run.inputSize, classes: run.classes,
      dataSplit: (run.config && run.config.dataSplit) || "自动 8:2（旧版默认）",
      config: run.config
    }, null, 2);

    btnParams.onclick = function () { params.hidden = !params.hidden; };
    btnDown.onclick = async function () {
      btnDown.disabled = true;
      try {
        await download(run.id, "model.json", "model_" + run.id + ".json");
        await download(run.id, "weights.bin", "weights_" + run.id + ".bin");
      } catch (e) { alert("下载失败：" + e.message); }
      finally { btnDown.disabled = false; }
    };
    btnDel.onclick = async function () {
      if (!confirm("确定删除该训练记录及模型文件？此操作不可恢复。")) return;
      btnDel.disabled = true;
      try { await deleteRun(run.id); item.remove(); if (host && host.onChanged) host.onChanged(); }
      catch (e) { alert("删除失败：" + e.message); btnDel.disabled = false; }
    };

    item.appendChild(head); item.appendChild(meta); item.appendChild(info);
    item.appendChild(acts); item.appendChild(params);
    return item;
  }

  /**
   * 挂载历史列表：container 为容器元素，opts.onLog 可选。
   * 返回 { refresh } 供训练结束后刷新。
   */
  function mount(container, opts) {
    opts = opts || {};
    var host = { container: container, onChanged: null };
    container.innerHTML = "";
    var head = document.createElement("div");
    head.className = "th-head";
    var title = document.createElement("span");
    title.className = "th-title";
    title.textContent = "已保存模型";
    var btn = document.createElement("button");
    btn.type = "button"; btn.className = "btn th-btn"; btn.textContent = "刷新";
    head.appendChild(title); head.appendChild(btn);
    var list = document.createElement("div");
    list.className = "th-list";
    container.appendChild(head); container.appendChild(list);

    async function refresh() {
      btn.disabled = true;
      try {
        var runs = await listRuns();
        list.innerHTML = "";
        if (!runs.length) {
          var empty = document.createElement("div");
          empty.className = "th-empty";
          empty.textContent = "还没有训练记录，训练结束后会自动保存";
          list.appendChild(empty);
        } else {
          runs.forEach(function (run) { list.appendChild(renderItem(run, { onChanged: refresh })); });
        }
        title.textContent = "已保存模型（" + runs.length + "）";
      } catch (e) {
        list.innerHTML = "";
        var err = document.createElement("div");
        err.className = "th-empty";
        err.textContent = "历史读取失败：" + e.message;
        list.appendChild(err);
        if (opts.onLog) opts.onLog("训练历史读取失败：" + e.message);
      } finally { btn.disabled = false; }
    }
    btn.onclick = refresh;
    refresh();
    return { refresh: refresh };
  }

  window.TrainingHistory = {
    listRuns: listRuns,
    saveRun: saveRun,
    deleteRun: deleteRun,
    download: download,
    mount: mount
  };
})();
