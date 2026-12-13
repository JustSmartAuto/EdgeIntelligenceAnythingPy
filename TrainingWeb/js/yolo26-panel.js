/* 训练页的 YOLO26 工作台弹层：按当前任务（分类/定位/分割）打开对应训练与推理 */
(function () {
  "use strict";
  var frameLoaded = false;
  var currentTask = "";

  function $(id) { return document.getElementById(id); }
  function task() {
    try {
      var t = new URLSearchParams(location.search).get("task") || "classify";
      return ["classify", "locate", "segment"].indexOf(t) >= 0 ? t : "classify";
    } catch (e) { return "classify"; }
  }
  function label(t) { return { classify: "图像分类", locate: "目标定位", segment: "图像分割" }[t] || t; }
  function setStatus(text) { if ($("yolo26ModalStatus")) $("yolo26ModalStatus").textContent = text; }

  function open() {
    var t = task();
    var modal = $("yolo26Modal"), frame = $("yolo26Frame");
    if (!modal || !frame) { window.open("yolo26/index.html?task=" + t, "_blank"); return; }
    if (!frameLoaded || currentTask !== t) {
      currentTask = t;
      frameLoaded = true;
      $("yolo26Title").textContent = "YOLO26 工作台 · " + label(t);
      setStatus("正在加载本地 TFJS 与 YOLO26…");
      frame.src = "yolo26/index.html?task=" + t + "&embed=1";
    }
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    document.body.classList.add("sift-open");
  }
  function close() {
    var modal = $("yolo26Modal");
    if (!modal) return;
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
    document.body.classList.remove("sift-open");
  }
  function openNewTab() {
    window.open("yolo26/index.html?task=" + task(), "_blank");
  }

  function bind() {
    [["btnYolo26Open", open], ["btnYolo26NewTab", openNewTab], ["btnYolo26ModalClose", close], ["btnYolo26ModalNew", openNewTab]]
      .forEach(function (b) { var el = $(b[0]); if (el) el.addEventListener("click", b[1]); });
    var modal = $("yolo26Modal");
    if (modal) modal.addEventListener("click", function (e) { if (e.target === modal) close(); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && modal && modal.classList.contains("open")) close();
    });
    window.addEventListener("message", function (event) {
      if (event.origin !== location.origin) return;
      var data = event.data || {};
      if (data.type === "yolo26-ready") setStatus("就绪 · " + (data.backend || "tfjs") + " · " + label(data.task || currentTask));
      else if (data.type === "yolo26-trained") setStatus("训练完成 · " + (data.params ? data.params.toLocaleString() + " 参数" : label(data.task)));
      else if (data.type === "yolo26-error") setStatus("出错：" + (data.message || "未知错误"));
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", bind);
  else bind();

  window.Yolo26Panel = { open: open, close: close };
})();
