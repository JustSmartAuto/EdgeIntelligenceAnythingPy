/* 数据集工作台前端（原生 JS，无外部依赖） */
(function () {
  "use strict";

  var TOKEN = new URLSearchParams(location.search).get("token") || "";

  function withToken(path) {
    if (!TOKEN) return path;
    return path + (path.indexOf("?") >= 0 ? "&" : "?") + "token=" + encodeURIComponent(TOKEN);
  }

  function api(path, options) {
    options = options || {};
    var headers = options.headers || {};
    if (TOKEN) headers["X-Token"] = TOKEN;
    if (options.body) headers["Content-Type"] = "application/json";
    return fetch(withToken(path), {
      method: options.method || "GET",
      headers: headers,
      body: options.body ? JSON.stringify(options.body) : undefined
    }).then(function (resp) {
      return resp.text().then(function (text) {
        var data = null;
        try { data = text ? JSON.parse(text) : null; } catch (e) { data = null; }
        if (!resp.ok) {
          var msg = (data && (data.error || data.message)) || ("HTTP " + resp.status);
          throw new Error(msg);
        }
        return data;
      });
    });
  }

  var toastEl = document.getElementById("toast");
  var toastTimer = 0;
  function toast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { toastEl.classList.remove("show"); }, 2200);
  }

  function fmtTime(ms) {
    if (!ms) return "-";
    var d = new Date(ms);
    function p(n) { return n < 10 ? "0" + n : "" + n; }
    return d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) + " " + p(d.getHours()) + ":" + p(d.getMinutes());
  }

  var TOOL_COLOR = { classify: "#1ba27a", locate: "#2c78ed", segment: "#ed6262" };
  var TOOL_NAME = { classify: "分类", locate: "定位", segment: "分割" };

  // ================= 列表页 =================
  function initIndex() {
    var cards = document.getElementById("cards");
    var empty = document.getElementById("empty");
    var modal = document.getElementById("modal");
    var editingId = 0;

    function openModal(ds) {
      editingId = ds ? ds.id : 0;
      document.getElementById("modalTitle").textContent = ds ? "编辑数据集" : "新建数据集";
      document.getElementById("fName").value = ds ? ds.name : "";
      document.getElementById("fDesc").value = ds ? (ds.description || "") : "";
      document.getElementById("fTool").value = ds ? (ds.defaultTool || "locate") : "locate";
      modal.classList.add("open");
      document.getElementById("fName").focus();
    }

    function closeModal() { modal.classList.remove("open"); }

    function load() {
      api("/api/datasets").then(function (data) {
        var list = (data && data.datasets) || [];
        cards.innerHTML = "";
        empty.style.display = list.length ? "none" : "block";
        document.getElementById("summary").textContent = "共 " + list.length + " 个数据集";
        list.forEach(function (ds) {
          var card = document.createElement("div");
          card.className = "card";
          var desc = ds.description || "（无描述）";
          card.innerHTML =
            '<h3></h3>' +
            '<div class="desc"></div>' +
            '<div class="meta"><span>图片 <b>' + ds.imageCount + '</b></span>' +
            '<span>已标注 <b>' + ds.annotatedCount + '</b></span>' +
            '<span>类别 <b>' + ds.classCount + '</b></span></div>' +
            '<div class="meta"><span>更新 <b>' + fmtTime(ds.updatedAt) + '</b></span></div>' +
            '<div class="ops"><button class="open">打开</button><button class="edit">编辑</button><button class="del">删除</button></div>';
          card.querySelector("h3").textContent = ds.name;
          card.querySelector(".desc").textContent = desc;
          card.querySelector(".open").onclick = function () {
            location.href = withToken("/dataset/" + ds.id);
          };
          card.querySelector(".edit").onclick = function () { openModal(ds); };
          card.querySelector(".del").onclick = function () {
            if (!confirm("确定删除数据集「" + ds.name + "」？图片与标注将一并隐藏。")) return;
            api("/api/datasets/" + ds.id, { method: "DELETE" }).then(function () {
              toast("已删除");
              load();
            }).catch(function (e) { toast(e.message); });
          };
          cards.appendChild(card);
        });
      }).catch(function (e) { toast(e.message); });
    }

    document.getElementById("btnCreate").onclick = function () { openModal(null); };
    document.getElementById("btnRefresh").onclick = load;
    document.getElementById("btnCancel").onclick = closeModal;
    document.getElementById("btnSave").onclick = function () {
      var body = {
        name: document.getElementById("fName").value.trim(),
        description: document.getElementById("fDesc").value.trim(),
        defaultTool: document.getElementById("fTool").value
      };
      if (!body.name) { toast("请填写数据集名称"); return; }
      var p = editingId
        ? api("/api/datasets/" + editingId, { method: "PUT", body: body })
        : api("/api/datasets", { method: "POST", body: body });
      p.then(function () { closeModal(); toast("已保存"); load(); })
        .catch(function (e) { toast(e.message); });
    };
    modal.addEventListener("click", function (e) { if (e.target === modal) closeModal(); });

    load();
  }

  // ================= 详情页 =================
  function initDataset() {
    var m = /\/dataset\/(\d+)/.exec(location.pathname);
    var datasetId = m ? parseInt(m[1], 10) : 0;
    if (!datasetId) { location.href = withToken("/index.html"); return; }

    var state = { page: 1, size: 60, total: 0, annotated: -1, classes: [], dataset: null, polling: 0 };

    function loadDataset() {
      return api("/api/datasets/" + datasetId).then(function (ds) {
        state.dataset = ds;
        state.classes = ds.classes || [];
        document.getElementById("dsName").textContent = ds.name;
        document.getElementById("dsMeta").textContent =
          "图片 " + ds.imageCount + " · 已标注 " + ds.annotatedCount + " · 更新 " + fmtTime(ds.updatedAt);
        document.getElementById("statImages").textContent = ds.imageCount;
        document.getElementById("statAnnotated").textContent = ds.annotatedCount;
        document.getElementById("statClasses").textContent = ds.classCount;
        document.getElementById("statTool").textContent = TOOL_NAME[ds.defaultTool] || "定位";
        renderClasses();
      });
    }

    function renderClasses() {
      var box = document.getElementById("classList");
      box.innerHTML = "";
      if (!state.classes.length) {
        box.innerHTML = '<div class="hint">暂无类别，请在下方添加。</div>';
        return;
      }
      state.classes.forEach(function (c, idx) {
        var row = document.createElement("div");
        row.className = "cls-row";
        row.innerHTML =
          '<span class="dot" style="background:' + (c.color || TOOL_COLOR[c.tool] || "#2c78ed") + '"></span>' +
          '<input class="name" value="">' +
          '<select><option value="locate">定位</option><option value="segment">分割</option><option value="classify">分类</option></select>' +
          '<button title="删除">✕</button>';
        row.querySelector("input").value = c.name;
        row.querySelector("select").value = c.tool || "locate";
        row.querySelector("input").oninput = function () { c.name = this.value; };
        row.querySelector("select").onchange = function () { c.tool = this.value; };
        row.querySelector("button").onclick = function () {
          state.classes.splice(idx, 1);
          renderClasses();
        };
        box.appendChild(row);
      });
    }

    document.getElementById("btnAddClass").onclick = function () {
      var name = document.getElementById("newClassName").value.trim();
      var tool = document.getElementById("newClassTool").value;
      if (!name) { toast("请输入类别名"); return; }
      state.classes.push({ name: name, tool: tool, color: TOOL_COLOR[tool] });
      document.getElementById("newClassName").value = "";
      renderClasses();
    };

    document.getElementById("btnSaveClasses").onclick = function () {
      var body = { classes: state.classes.map(function (c) {
        return { name: (c.name || "").trim(), tool: c.tool || "locate", color: c.color || TOOL_COLOR[c.tool] || "" };
      }).filter(function (c) { return c.name; }) };
      api("/api/datasets/" + datasetId + "/classes", { method: "POST", body: body })
        .then(function () { toast("类别已保存"); return loadDataset(); })
        .catch(function (e) { toast(e.message); });
    };

    function loadImages() {
      api("/api/datasets/" + datasetId + "/images?page=" + state.page + "&size=" + state.size + "&annotated=" + state.annotated)
        .then(function (data) {
          state.total = data.total;
          var grid = document.getElementById("imgGrid");
          grid.innerHTML = "";
          if (!data.items || !data.items.length) {
            grid.innerHTML = '<div class="empty">该数据集还没有图片，请先扫描导入。</div>';
          } else {
            data.items.forEach(function (img) {
              var div = document.createElement("div");
              div.className = "thumb";
              var cls = img.classifyLabel || "";
              var color = "#2c78ed";
              state.classes.forEach(function (c) {
                if (c.name === cls) color = c.color || TOOL_COLOR[c.tool] || color;
              });
              div.innerHTML =
                '<img loading="lazy" alt="">' +
                '<span class="num">#' + img.id + '</span>' +
                (img.annotated ? '<span class="badge" style="background:' + color + '"></span>' : '') +
                (cls ? '<span class="cls"></span>' : '');
              div.querySelector("img").src = img.thumbUrl || ("/api/images/" + img.id + "/thumb");
              if (cls) div.querySelector(".cls").textContent = cls;
              div.title = (img.width || 0) + "×" + (img.height || 0) + (img.annotated ? " · 已标注" : " · 未标注");
              div.onclick = function () {
                location.href = withToken("/annotator?dataset=" + datasetId + "&image=" + img.id);
              };
              grid.appendChild(div);
            });
          }
          var pages = Math.max(1, Math.ceil(state.total / state.size));
          document.getElementById("pageInfo").textContent = state.page + " / " + pages;
          document.getElementById("imgTotal").textContent = "共 " + state.total + " 张";
        }).catch(function (e) { toast(e.message); });
    }

    document.getElementById("btnPrev").onclick = function () {
      if (state.page > 1) { state.page--; loadImages(); }
    };
    document.getElementById("btnNext").onclick = function () {
      var pages = Math.max(1, Math.ceil(state.total / state.size));
      if (state.page < pages) { state.page++; loadImages(); }
    };
    document.getElementById("btnReloadImages").onclick = loadImages;
    document.getElementById("filterAnnotated").onchange = function () {
      state.annotated = parseInt(this.value, 10);
      state.page = 1;
      loadImages();
    };

    // ---- 后台任务 ----
    function pollTask(taskId, label) {
      clearInterval(state.polling);
      state.polling = setInterval(function () {
        api("/api/tasks/" + taskId).then(function (t) {
          var pct = t.total > 0 ? Math.min(100, Math.round(t.done * 100 / t.total)) : 0;
          document.getElementById("taskBar").style.width = pct + "%";
          document.getElementById("taskText").textContent =
            label + "：" + t.status + " · " + t.done + (t.total > 0 ? ("/" + t.total) : "") + (t.error ? (" · " + t.error) : "");
          if (t.status === "done" || t.status === "failed") {
            clearInterval(state.polling);
            document.getElementById("taskBar").style.width = (t.status === "done" ? "100%" : "0") + "%";
            if (t.status === "done") {
              if (t.targetDir) document.getElementById("taskText").textContent =
                label + "完成，输出目录：" + t.targetDir;
              toast(label + "完成");
            } else {
              toast(label + "失败：" + (t.error || ""));
            }
            loadDataset();
            loadImages();
          }
        }).catch(function (e) { clearInterval(state.polling); toast(e.message); });
      }, 1200);
    }

    document.getElementById("btnScan").onclick = function () {
      var body = {
        rootFolder: document.getElementById("scanRoot").value.trim(),
        dateFrom: document.getElementById("scanFrom").value,
        dateTo: document.getElementById("scanTo").value
      };
      api("/api/datasets/" + datasetId + "/images/scan", { method: "POST", body: body })
        .then(function (r) { toast("扫描任务已开始"); pollTask(r.id, "扫描导入"); })
        .catch(function (e) { toast(e.message); });
    };

    document.getElementById("btnImportReport").onclick = function () {
      var body = {
        dateFrom: document.getElementById("reportFrom").value,
        dateTo: document.getElementById("reportTo").value,
        onlyNg: document.getElementById("reportOnlyNg").checked
      };
      api("/api/datasets/" + datasetId + "/images/import-report", { method: "POST", body: body })
        .then(function (r) { toast("导入任务已开始"); pollTask(r.id, "导入检测图"); })
        .catch(function (e) { toast(e.message); });
    };

    document.getElementById("btnExport").onclick = function () {
      var body = { format: document.getElementById("exportFormat").value };
      document.getElementById("taskBar").style.width = "0";
      document.getElementById("taskText").textContent = "导出任务已提交…";
      api("/api/datasets/" + datasetId + "/export", { method: "POST", body: body })
        .then(function (r) { pollTask(r.id, "导出"); })
        .catch(function (e) { toast(e.message); });
    };

    loadDataset().then(loadImages).catch(function (e) { toast(e.message); });
  }

  var page = document.body.getAttribute("data-page");
  if (page === "index") initIndex();
  else if (page === "dataset") initDataset();
})();
