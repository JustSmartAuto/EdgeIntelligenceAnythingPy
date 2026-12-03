/* 原生 canvas 曲线与混淆矩阵绘制（零依赖） */
(function () {
  "use strict";

  function prep(canvas) {
    var dpr = window.devicePixelRatio || 1;
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(200, rect.width || canvas.clientWidth || 600);
    var h = Math.max(120, rect.height || canvas.clientHeight || 220);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  function drawLines(canvas, series, options) {
    options = options || {};
    var p = prep(canvas), ctx = p.ctx, w = p.w, h = p.h;
    var padL = 44, padR = 14, padT = 16, padB = 28;
    ctx.fillStyle = "#1a2530";
    ctx.fillRect(0, 0, w, h);

    var maxY = 0, maxLen = 0;
    series.forEach(function (s) {
      maxLen = Math.max(maxLen, s.data.length);
      s.data.forEach(function (v) { if (isFinite(v)) maxY = Math.max(maxY, v); });
    });
    if (maxY <= 0) maxY = 1;
    maxY *= 1.15;
    var plotW = w - padL - padR, plotH = h - padT - padB;

    ctx.strokeStyle = "rgba(255,255,255,.08)";
    ctx.fillStyle = "#8d9aa6";
    ctx.font = "10px Consolas, monospace";
    ctx.lineWidth = 1;
    for (var i = 0; i <= 4; i++) {
      var y = padT + plotH * i / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText((maxY * (1 - i / 4)).toFixed(2), 4, y + 3);
    }

    var xFor = function (idx) {
      if (maxLen <= 1) return padL;
      return padL + plotW * idx / (maxLen - 1);
    };
    var yFor = function (v) { return padT + plotH * (1 - Math.max(0, v) / maxY); };

    series.forEach(function (s) {
      ctx.strokeStyle = s.color || "#d97757";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      var started = false;
      s.data.forEach(function (v, idx) {
        if (!isFinite(v)) return;
        var x = xFor(idx), y = yFor(v);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });

    // 图例
    var lx = padL + 4, ly = padT + 4;
    series.forEach(function (s) {
      ctx.fillStyle = s.color || "#d97757";
      ctx.fillRect(lx, ly - 4, 10, 3);
      ctx.fillStyle = "#c9d3dc";
      ctx.font = "11px 'Segoe UI', 'Microsoft YaHei', sans-serif";
      ctx.fillText(s.name, lx + 14, ly);
      lx += ctx.measureText(s.name).width + 34;
    });
  }

  function drawConfusion(canvas, matrix, labels) {
    var p = prep(canvas), ctx = p.ctx, w = p.w, h = p.h;
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, w, h);
    var n = matrix.length;
    if (!n) return;
    var pad = 52;
    var size = Math.min(w - pad - 8, h - pad - 8);
    var cell = size / n;
    var maxV = 1;
    matrix.forEach(function (row) { row.forEach(function (v) { maxV = Math.max(maxV, v); }); });

    ctx.font = "10px 'Segoe UI', 'Microsoft YaHei', sans-serif";
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var v = matrix[i][j];
        var a = 0.08 + 0.85 * (v / maxV);
        ctx.fillStyle = "rgba(217,119,87," + a.toFixed(3) + ")";
        ctx.fillRect(pad + j * cell, pad + i * cell, cell - 1, cell - 1);
        if (v > 0 && cell > 26) {
          ctx.fillStyle = a > 0.55 ? "#fff" : "#29261b";
          ctx.fillText(String(v), pad + j * cell + cell / 2 - 4, pad + i * cell + cell / 2 + 3);
        }
      }
    }
    ctx.fillStyle = "#6b6455";
    for (var k = 0; k < n; k++) {
      var label = labels[k] || ("C" + k);
      if (label.length > 6) label = label.slice(0, 6);
      ctx.fillText(label, 4, pad + k * cell + cell / 2 + 3);
      ctx.save();
      ctx.translate(pad + k * cell + cell / 2, h - 26);
      ctx.rotate(-Math.PI / 5);
      ctx.fillText(label, 0, 0);
      ctx.restore();
    }
  }

  /** canvas → PNG base64（去掉 data:image/png;base64, 前缀） */
  function canvasPngBase64(canvas) {
    var url = canvas.toDataURL("image/png");
    var idx = url.indexOf(",");
    return idx >= 0 ? url.slice(idx + 1) : "";
  }

  window.Plot = {
    drawLines: drawLines,
    drawConfusion: drawConfusion,
    canvasPngBase64: canvasPngBase64
  };
})();
