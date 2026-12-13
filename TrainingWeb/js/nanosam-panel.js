/* NanoSAM 提示式分割工作台：在分割训练页内以弹层 iframe 打开完整 Demo */
(function () {
  "use strict";

  var VIEWER_PATH = "nanosam/index.html";
  var frameLoaded = false;

  function $(id) { return document.getElementById(id); }

  function setStatus(text) {
    var el = $("nanosamModalStatus");
    if (el) el.textContent = text;
  }

  function open() {
    var modal = $("nanosamModal");
    var frame = $("nanosamFrame");
    if (!modal || !frame) {
      window.open(VIEWER_PATH, "_blank");
      return;
    }
    if (!frameLoaded) {
      frame.src = VIEWER_PATH + "?embed=1";
      frameLoaded = true;
      setStatus("正在加载权重（42MB）…");
    }
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    document.body.classList.add("sift-open");
  }

  function close() {
    var modal = $("nanosamModal");
    if (!modal) return;
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    document.body.classList.remove("sift-open");
  }

  function openNewTab() {
    window.open(VIEWER_PATH, "_blank");
  }

  function bind() {
    var openButton = $("btnNanosamOpen");
    var newButton = $("btnNanosamNewTab");
    var closeButton = $("btnNanosamModalClose");
    var modalNewButton = $("btnNanosamModalNew");
    var modal = $("nanosamModal");

    if (openButton) openButton.addEventListener("click", open);
    if (newButton) newButton.addEventListener("click", openNewTab);
    if (closeButton) closeButton.addEventListener("click", close);
    if (modalNewButton) modalNewButton.addEventListener("click", openNewTab);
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
      if (data.type === "nanosam-ready") {
        var params = data.params ? " · " + Number(data.params).toLocaleString() + " 参数" : "";
        setStatus("权重就绪 · " + (data.backend || "tfjs") + params);
      } else if (data.type === "nanosam-encoded") {
        setStatus("已编码 · " + (data.encMs ? Number(data.encMs).toFixed(0) + "ms" : "完成") + "，可点选/框选提示");
      } else if (data.type === "nanosam-error") {
        setStatus("打开失败：" + (data.message || "未知错误"));
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bind);
  } else {
    bind();
  }

  window.NanosamPanel = { open: open, close: close };
})();
