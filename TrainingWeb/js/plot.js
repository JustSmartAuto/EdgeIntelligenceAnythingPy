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

  function colorWithAlpha(color, alpha) {
    var match = /^#([0-9a-f]{6})$/i.exec(color || "");
    if (!match) return "rgba(10,132,255," + alpha + ")";
    var hex = match[1];
    return "rgba(" + parseInt(hex.slice(0, 2), 16) + "," +
      parseInt(hex.slice(2, 4), 16) + "," + parseInt(hex.slice(4, 6), 16) + "," + alpha + ")";
  }

  /** Catmull-Rom 转三次贝塞尔：曲线经过每个真实数据点，避免折线生硬转折。 */
  function traceSmoothPath(ctx, points) {
    ctx.moveTo(points[0].x, points[0].y);
    for (var i = 0; i < points.length - 1; i++) {
      var p0 = points[i - 1] || points[i];
      var p1 = points[i];
      var p2 = points[i + 1];
      var p3 = points[i + 2] || p2;
      ctx.bezierCurveTo(
        p1.x + (p2.x - p0.x) / 6, p1.y + (p2.y - p0.y) / 6,
        p2.x - (p3.x - p1.x) / 6, p2.y - (p3.y - p1.y) / 6,
        p2.x, p2.y
      );
    }
  }

  function drawLines(canvas, series, options) {
    options = options || {};
    var p = prep(canvas), ctx = p.ctx, w = p.w, h = p.h;
    var padL = 44, padR = 14, padT = 16, padB = 28;
    ctx.fillStyle = "#f7faff";
    ctx.fillRect(0, 0, w, h);

    var maxY = 0, maxLen = 0;
    series.forEach(function (s) {
      maxLen = Math.max(maxLen, s.data.length);
      s.data.forEach(function (v) { if (isFinite(v)) maxY = Math.max(maxY, v); });
    });
    if (maxY <= 0) maxY = 1;
    maxY *= 1.15;
    var plotW = w - padL - padR, plotH = h - padT - padB;

    ctx.strokeStyle = "rgba(20,40,80,.10)";
    ctx.fillStyle = "#8496ad";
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
      var color = s.color || "#d97757";
      var points = [];
      s.data.forEach(function (v, idx) {
        if (!isFinite(v)) return;
        points.push({ x: xFor(idx), y: yFor(v) });
      });
      if (!points.length) return;

      if (points.length > 1) {
        var baseY = padT + plotH;
        var fill = ctx.createLinearGradient(0, padT, 0, baseY);
        fill.addColorStop(0, colorWithAlpha(color, 0.16));
        fill.addColorStop(1, colorWithAlpha(color, 0));
        ctx.beginPath();
        traceSmoothPath(ctx, points);
        ctx.lineTo(points[points.length - 1].x, baseY);
        ctx.lineTo(points[0].x, baseY);
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();

        ctx.save();
        ctx.beginPath();
        traceSmoothPath(ctx, points);
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.4;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.shadowColor = colorWithAlpha(color, 0.24);
        ctx.shadowBlur = 6;
        ctx.stroke();
        ctx.restore();
      }

      // 曲线保留真实峰值位置，数据点避免平滑后误读；末点稍大以突出当前 epoch。
      points.forEach(function (point, idx) {
        var last = idx === points.length - 1;
        ctx.beginPath();
        ctx.arc(point.x, point.y, last ? 3.4 : 2.1, 0, Math.PI * 2);
        ctx.fillStyle = "#fff";
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = last ? 2 : 1.3;
        ctx.stroke();
      });
    });

    // 图例
    var lx = padL + 4, ly = padT + 4;
    series.forEach(function (s) {
      ctx.fillStyle = s.color || "#d97757";
      ctx.fillRect(lx, ly - 4, 10, 3);
      ctx.fillStyle = "#4b5d75";
      ctx.font = "11px 'Segoe UI', 'Microsoft YaHei', sans-serif";
      ctx.fillText(s.name, lx + 14, ly);
      lx += ctx.measureText(s.name).width + 34;
    });
  }

  function drawConfusion(canvas, matrix, labels) {
    var p = prep(canvas), ctx = p.ctx, w = p.w, h = p.h;
    ctx.fillStyle = "#fbfdff";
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
        ctx.fillStyle = "rgba(10,132,255," + a.toFixed(3) + ")";
        ctx.fillRect(pad + j * cell, pad + i * cell, cell - 1, cell - 1);
        if (v > 0 && cell > 26) {
          ctx.fillStyle = a > 0.55 ? "#fff" : "#123a63";
          ctx.fillText(String(v), pad + j * cell + cell / 2 - 4, pad + i * cell + cell / 2 + 3);
        }
      }
    }
    ctx.fillStyle = "#6b7f97";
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

  var HEAT_STOPS = [[0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0]];
  function heatColor(v) {
    v = Math.max(0, Math.min(1, v));
    var t = v * (HEAT_STOPS.length - 1);
    var i = Math.min(HEAT_STOPS.length - 2, Math.floor(t));
    var f = t - i, a = HEAT_STOPS[i], b = HEAT_STOPS[i + 1];
    return [
      Math.round(a[0] + (b[0] - a[0]) * f),
      Math.round(a[1] + (b[1] - a[1]) * f),
      Math.round(a[2] + (b[2] - a[2]) * f)
    ];
  }

  /** 原图 + 热力图 + GT/预测标注叠加 */
  function drawHeatmap(canvas, sample, result) {
    result = result || {};
    var p = prep(canvas), ctx = p.ctx, w = p.w, h = p.h;
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);
    if (!sample || !sample.data) return;
    var n = Math.round(Math.sqrt(sample.data.length / 3));
    if (!n || n * n * 3 !== sample.data.length) return;

    var pad = 10;
    var side = Math.max(40, Math.min(w - pad * 2, h - pad * 2));
    var x0 = (w - side) / 2, y0 = (h - side) / 2;

    var base = document.createElement("canvas");
    base.width = base.height = n;
    var bctx = base.getContext("2d");
    var img = bctx.createImageData(n, n);
    for (var i = 0, j = 0; i < n * n; i++, j += 3) {
      img.data[i * 4] = sample.data[j];
      img.data[i * 4 + 1] = sample.data[j + 1];
      img.data[i * 4 + 2] = sample.data[j + 2];
      img.data[i * 4 + 3] = 255;
    }
    bctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(base, x0, y0, side, side);

    var hw = result.width | 0, hh = result.height | 0;
    if (result.values && hw > 0 && hh > 0 && result.values.length === hw * hh) {
      var heat = document.createElement("canvas");
      heat.width = hw;
      heat.height = hh;
      var hctx = heat.getContext("2d");
      var hid = hctx.createImageData(hw, hh);
      for (var k = 0; k < hw * hh; k++) {
        var v = result.values[k];
        if (!isFinite(v) || v < 0.02) continue;
        var c = heatColor(v);
        hid.data[k * 4] = c[0];
        hid.data[k * 4 + 1] = c[1];
        hid.data[k * 4 + 2] = c[2];
        hid.data[k * 4 + 3] = 115;
      }
      hctx.putImageData(hid, 0, 0);
      ctx.drawImage(heat, x0, y0, side, side);
    }

    function drawBox(b, color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x0 + b.x * side, y0 + b.y * side, b.w * side, b.h * side);
    }
    var gt = result.gt || {};
    if (gt.boxes) gt.boxes.forEach(function (b) { drawBox(b, "#16a34a"); });
    if (result.predictions) result.predictions.forEach(function (b) { drawBox(b, "#2563eb"); });

    if (gt.mask && gt.size) {
      var maskCanvas = document.createElement("canvas");
      maskCanvas.width = maskCanvas.height = gt.size;
      var mctx = maskCanvas.getContext("2d");
      var mid = mctx.createImageData(gt.size, gt.size);
      for (var y = 0; y < gt.size; y++) {
        for (var x = 0; x < gt.size; x++) {
          var idx = y * gt.size + x;
          if (!gt.mask[idx]) continue;
          var edge = x === 0 || y === 0 || x === gt.size - 1 || y === gt.size - 1 ||
            !gt.mask[idx - 1] || !gt.mask[idx + 1] || !gt.mask[idx - gt.size] || !gt.mask[idx + gt.size];
          if (!edge) continue;
          mid.data[idx * 4] = 22;
          mid.data[idx * 4 + 1] = 163;
          mid.data[idx * 4 + 2] = 74;
          mid.data[idx * 4 + 3] = 255;
        }
      }
      mctx.putImageData(mid, 0, 0);
      ctx.drawImage(maskCanvas, x0, y0, side, side);
    }

    ctx.strokeStyle = "rgba(255,255,255,.18)";
    ctx.lineWidth = 1;
    ctx.strokeRect(x0 + .5, y0 + .5, side - 1, side - 1);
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
    drawHeatmap: drawHeatmap,
    canvasPngBase64: canvasPngBase64
  };
})();
