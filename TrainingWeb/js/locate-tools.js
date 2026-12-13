/* 定位训练页的经典特征工具弹层：统一承载 SIFT 与 DeDoDe v2 工作台 */
(function () {
  "use strict";

  var TOOLS = {
    sift: { path: "sift/index.html", title: "SIFT 特征定位工作台" },
    dedode: { path: "dedode/index.html", title: "DeDoDe v2 特征定位工作台" }
  };
  var currentTool = "";
  var frameLoaded = false;

  function $(id) { return document.getElementById(id); }

  function setStatus(text) {
    var el = $("locateModalStatus");
    if (el) el.textContent = text;
  }

  function open(tool) {
    var config = TOOLS[tool];
    if (!config) return;
    var modal = $("locateModal");
    var frame = $("locateFrame");
    if (!modal || !frame) {
      window.open(config.path, "_blank");
      return;
    }
    if (currentTool !== tool || !frameLoaded) {
      currentTool = tool;
      frameLoaded = true;
      $("locateTitle").textContent = config.title;
      setStatus("正在加载工具…");
      frame.src = config.path + "?embed=1";
    }
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    document.body.classList.add("sift-open");
  }

  function close() {
    var modal = $("locateModal");
    if (!modal) return;
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    document.body.classList.remove("sift-open");
  }

  function openNewTab(tool) {
    var config = TOOLS[tool];
    if (config) window.open(config.path, "_blank");
  }

  function bind() {
    var bindings = [
      ["btnSiftOpen", function () { open("sift"); }],
      ["btnSiftNewTab", function () { openNewTab("sift"); }],
      ["btnDedodeOpen", function () { open("dedode"); }],
      ["btnDedodeNewTab", function () { openNewTab("dedode"); }],
      ["btnLocateModalClose", close],
      ["btnLocateModalNew", function () { if (currentTool) openNewTab(currentTool); }]
    ];
    bindings.forEach(function (item) {
      var el = $(item[0]);
      if (el) el.addEventListener("click", item[1]);
    });
    var modal = $("locateModal");
    if (modal) {
      modal.addEventListener("click", function (event) {
        if (event.target === modal) close();
      });
    }
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && modal && modal.classList.contains("open")) close();
    });
    window.addEventListener("message", function (event) {
      if (event.origin !== location.origin) return;
      var data = event.data || {};
      if (data.type === "sift-ready" || data.type === "locate-tool-ready") {
        setStatus("就绪 · " + (data.backend || "tfjs"));
      } else if (data.type === "tool-ready") {
        setStatus("工具已加载，点击“加载模型”");
      } else if (data.type === "sift-error" || data.type === "tool-error") {
        setStatus("打开失败：" + (data.message || "未知错误"));
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bind);
  } else {
    bind();
  }

  window.LocateTools = { open: open, close: close };
})();
