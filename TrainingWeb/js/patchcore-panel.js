/* 训练页的 PatchCore 异常检测工作台：在弹层 iframe 中打开完整工具 */
(function () {
  "use strict";
  var VIEWER_PATH = "patchcore/index.html";
  var frameLoaded = false;

  function $(id) { return document.getElementById(id); }
  function setStatus(text) {
    var el = $("patchcoreModalStatus");
    if (el) el.textContent = text;
  }

  function open() {
    var modal = $("patchcoreModal"), frame = $("patchcoreFrame");
    if (!modal || !frame) { window.open(VIEWER_PATH, "_blank"); return; }
    if (!frameLoaded) {
      frameLoaded = true;
      setStatus("正在加载本地 TFJS 与 PatchCore 模型…");
      frame.src = VIEWER_PATH + "?embed=1";
    }
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    document.body.classList.add("sift-open");
  }

  function close() {
    var modal = $("patchcoreModal");
    if (!modal) return;
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    document.body.classList.remove("sift-open");
  }

  function openNewTab() {
    window.open(VIEWER_PATH, "_blank");
  }

  function bind() {
    [["btnPatchcoreOpen", open], ["btnPatchcoreNewTab", openNewTab],
     ["btnPatchcoreModalClose", close], ["btnPatchcoreModalNew", openNewTab]]
      .forEach(function (b) { var el = $(b[0]); if (el) el.addEventListener("click", b[1]); });
    var modal = $("patchcoreModal");
    if (modal) modal.addEventListener("click", function (e) { if (e.target === modal) close(); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && modal && modal.classList.contains("open")) close();
    });
    window.addEventListener("message", function (event) {
      if (event.origin !== location.origin) return;
      var data = event.data || {};
      if (data.type === "patchcore-ready") setStatus("就绪 · " + (data.backend || "tfjs") + " · memory bank " + (data.bank || "-"));
      else if (data.type === "patchcore-trained") setStatus("建库完成 · " + (data.frames || 0) + " 帧 · bank " + (data.bank || "-"));
      else if (data.type === "patchcore-error") setStatus("出错：" + (data.message || "未知错误"));
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.PatchcorePanel = { open: open, close: close };
})();
