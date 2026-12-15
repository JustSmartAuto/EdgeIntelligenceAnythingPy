/*!
 * 渐进式动态图图像分割（Progressive Dynamic Graph, PDG）算法核心
 *
 * 参考：王紫娇, 许春燕, 周传伟, 等. 利用渐进式动态图进行图像分割[J]. 武汉大学学报,
 *      DOI: 10.13203/j.whugis20220070
 *
 * 本文件只包含算法本体，不依赖 DOM，可在浏览器与 Node 中共用。
 * 与论文的对应关系见 README.md。
 */
(function (global) {
  "use strict";

  function tfw() {
    var t = global.tf;
    if (!t) throw new Error("未找到 tfjs，请先加载 tf.min.js");
    return t;
  }

  // ======================= 一、几何与数值工具 =======================

  /**
   * 平滑 L1 损失（论文式 (5)，Fast R-CNN 提出）。
   * 采用等价可导形式 delta*(sqrt(1+(d/delta)^2)-1)：
   * |d| 远小于 delta 时退化为 d^2/(2*delta)，远大于时退化为 |d|-delta，
   * 既保留平滑 L1 对离群点鲁棒、避免梯度爆炸的特性，又对 TFJS 全算子可导。
   */
  function smoothL1(pred, target, delta) {
    var tf = tfw();
    var diff = tf.div(tf.sub(pred, target), delta);
    return tf.mul(tf.sub(tf.sqrt(tf.add(tf.mul(diff, diff), 1)), 1), delta);
  }

  /** 由扁平数组 [x0,y0,x1,y1,...] 生成点数组 */
  function toPoints(flat) {
    var points = [];
    for (var i = 0; i < flat.length; i += 2) points.push({ x: flat[i], y: flat[i + 1] });
    return points;
  }

  /** 点数组转为扁平数组 */
  function toFlat(points) {
    var flat = [];
    for (var i = 0; i < points.length; i++) flat.push(points[i].x, points[i].y);
    return flat;
  }

  /** 闭合多边形周长 */
  function perimeter(points) {
    var total = 0;
    for (var i = 0; i < points.length; i++) {
      var a = points[i], b = points[(i + 1) % points.length];
      total += Math.hypot(b.x - a.x, b.y - a.y);
    }
    return total;
  }

  /** 闭合多边形有向面积（鞋带公式） */
  function signedArea(points) {
    var sum = 0;
    for (var i = 0; i < points.length; i++) {
      var a = points[i], b = points[(i + 1) % points.length];
      sum += a.x * b.y - b.x * a.y;
    }
    return sum / 2;
  }

  /** 按弧长均匀重采样闭合多边形（论文 §1.2.1 的 N 点均匀采样） */
  function resamplePolygon(points, count) {
    var n = points.length;
    if (n < 2 || count < 3) return points.slice();
    var lengths = [], total = 0;
    for (var i = 0; i < n; i++) {
      var a = points[i], b = points[(i + 1) % n];
      var d = Math.hypot(b.x - a.x, b.y - a.y);
      lengths.push(d);
      total += d;
    }
    if (total <= 1e-9) return points.slice();
    var step = total / count;
    var out = [], segIndex = 0, segStart = 0;
    for (var k = 0; k < count; k++) {
      var arc = k * step;
      while (segIndex < n - 1 && segStart + lengths[segIndex] < arc) {
        segStart += lengths[segIndex];
        segIndex++;
      }
      var segLen = lengths[segIndex] || 1e-9;
      var ratio = Math.min(1, Math.max(0, (arc - segStart) / segLen));
      var p0 = points[segIndex], p1 = points[(segIndex + 1) % n];
      out.push({ x: p0.x + (p1.x - p0.x) * ratio, y: p0.y + (p1.y - p0.y) * ratio });
    }
    return out;
  }

  /** 环状滑动平均，用于抑制边界目标点抖动 */
  function smoothCyclic(points, window) {
    var n = points.length, half = Math.floor(window / 2), out = [];
    for (var i = 0; i < n; i++) {
      var sx = 0, sy = 0;
      for (var j = -half; j <= half; j++) {
        var p = points[(i + j + n * 2) % n];
        sx += p.x; sy += p.y;
      }
      out.push({ x: sx / (2 * half + 1), y: sy / (2 * half + 1) });
    }
    return out;
  }

  /** 点到多边形各点的平均距离（像素） */
  function meanDistance(a, b) {
    var n = Math.min(a.length, b.length), sum = 0;
    for (var i = 0; i < n; i++) sum += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
    return n ? sum / n : 0;
  }

  // ======================= 二、轮廓初始化（论文 §1.1） =======================

  /**
   * 由边界框与 4 个极点构造八边形轮廓。
   * 论文 §1.1 步骤 3)：在每个极点处沿边界框方向延伸长度为边长 1/4 的线段，连接线段端点。
   */
  function octagonFromBox(box, extremes) {
    var x1 = box.x1, y1 = box.y1, x2 = box.x2, y2 = box.y2;
    var w = Math.max(1, x2 - x1), h = Math.max(1, y2 - y1);
    var ax = w / 4, ay = h / 4;
    var left = extremes.left || { x: x1, y: (y1 + y2) / 2 };
    var right = extremes.right || { x: x2, y: (y1 + y2) / 2 };
    var top = extremes.top || { x: (x1 + x2) / 2, y: y1 };
    var bottom = extremes.bottom || { x: (x1 + x2) / 2, y: y2 };
    function clampX(v) { return Math.min(x2, Math.max(x1, v)); }
    function clampY(v) { return Math.min(y2, Math.max(y1, v)); }
    // 顺时针：上边 → 右边 → 下边 → 左边
    return [
      { x: clampX(top.x - ax), y: clampY(y1) },
      { x: clampX(top.x + ax), y: clampY(y1) },
      { x: clampX(x2), y: clampY(right.y - ay) },
      { x: clampX(x2), y: clampY(right.y + ay) },
      { x: clampX(bottom.x + ax), y: clampY(y2) },
      { x: clampX(bottom.x - ax), y: clampY(y2) },
      { x: clampX(x1), y: clampY(left.y + ay) },
      { x: clampX(x1), y: clampY(left.y - ay) }
    ];
  }

  /**
   * 膨胀边界框：论文中检测器输出的框通常比目标略大，
   * 八边形需要把目标完整包住，这里按长边比例外扩后作为初始轮廓来源。
   */
  function inflateBox(box, ratio, width, height) {
    var w = box.x2 - box.x1, h = box.y2 - box.y1;
    var margin = Math.max(3, ratio * Math.max(w, h));
    return {
      x1: Math.max(0, box.x1 - margin),
      y1: Math.max(0, box.y1 - margin),
      x2: Math.min(width - 1, box.x2 + margin),
      y2: Math.min(height - 1, box.y2 + margin)
    };
  }

  /**
   * 由掩码主成分方向构造有向边界框（局部坐标系 u/v）。
   * 斜向织带的轴对齐框会退化成整幅图，改用主轴方向后八边形仍能贴合目标。
   */
  function orientedFrame(mask, width, height) {
    var count = 0, sumX = 0, sumY = 0, x, y, index;
    for (y = 0; y < height; y++) {
      for (x = 0; x < width; x++) {
        if (!mask[y * width + x]) continue;
        count++; sumX += x; sumY += y;
      }
    }
    if (count < 16) return null;
    var cx = sumX / count, cy = sumY / count;
    var sxx = 0, syy = 0, sxy = 0;
    for (y = 0; y < height; y++) {
      for (x = 0; x < width; x++) {
        if (!mask[y * width + x]) continue;
        var dx = x - cx, dy = y - cy;
        sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
      }
    }
    var theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    var ux = Math.cos(theta), uy = Math.sin(theta);
    var vx = -uy, vy = ux;
    var minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    var left = null, right = null, top = null, bottom = null;
    for (y = 0; y < height; y++) {
      for (x = 0; x < width; x++) {
        index = y * width + x;
        if (!mask[index]) continue;
        var u = (x - cx) * ux + (y - cy) * uy;
        var v = (x - cx) * vx + (y - cy) * vy;
        if (u < minU) { minU = u; left = { u: u, v: v }; }
        if (u > maxU) { maxU = u; right = { u: u, v: v }; }
        if (v < minV) { minV = v; top = { u: u, v: v }; }
        if (v > maxV) { maxV = v; bottom = { u: u, v: v }; }
      }
    }
    return {
      cx: cx, cy: cy, ux: ux, uy: uy, vx: vx, vy: vy,
      minU: minU, maxU: maxU, minV: minV, maxV: maxV,
      extremes: { left: left, right: right, top: top, bottom: bottom }
    };
  }

  /** 局部坐标 → 图像坐标 */
  function frameToImage(frame, u, v) {
    return { x: frame.cx + u * frame.ux + v * frame.vx, y: frame.cy + u * frame.uy + v * frame.vy };
  }

  /** 在有向框上按论文 §1.1 步骤 3) 构造八边形（margin 为各边外扩像素） */
  function octagonFromFrame(frame, margin) {
    var minU = frame.minU - margin, maxU = frame.maxU + margin;
    var minV = frame.minV - margin, maxV = frame.maxV + margin;
    var extendU = (frame.maxU - frame.minU) / 4, extendV = (frame.maxV - frame.minV) / 4;
    var ex = frame.extremes;
    var clampU = function (value) { return Math.min(maxU, Math.max(minU, value)); };
    var clampV = function (value) { return Math.min(maxV, Math.max(minV, value)); };
    var local = [
      { u: clampU(ex.top.u - extendU), v: minV },
      { u: clampU(ex.top.u + extendU), v: minV },
      { u: maxU, v: clampV(ex.right.v - extendV) },
      { u: maxU, v: clampV(ex.right.v + extendV) },
      { u: clampU(ex.bottom.u + extendU), v: maxV },
      { u: clampU(ex.bottom.u - extendU), v: maxV },
      { u: minU, v: clampV(ex.left.v + extendV) },
      { u: minU, v: clampV(ex.left.v - extendV) }
    ];
    return local.map(function (p) { return frameToImage(frame, p.u, p.v); });
  }

  /** 从二值掩码求 4 个极点与边界框（论文图 1 的极点来源） */
  function extremesFromMask(mask, width, height) {
    var left = null, right = null, top = null, bottom = null;
    var minX = width, maxX = -1, minY = height, maxY = -1;
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        if (!mask[y * width + x]) continue;
        if (x < minX) { minX = x; left = { x: x, y: y }; }
        if (x > maxX) { maxX = x; right = { x: x, y: y }; }
        if (y < minY) { minY = y; top = { x: x, y: y }; }
        if (y > maxY) { maxY = y; bottom = { x: x, y: y }; }
      }
    }
    if (maxX < 0) return null;
    return {
      box: { x1: minX, y1: minY, x2: maxX + 1, y2: maxY + 1 },
      extremes: { left: left, right: right, top: top, bottom: bottom }
    };
  }

  // ======================= 三、目标边界生成 =======================

  /** 灰度图（Float32Array，0..255） */
  function toGray(rgb, width, height) {
    var gray = new Float32Array(width * height);
    for (var i = 0, p = 0; i < gray.length; i++, p += 3) {
      gray[i] = 0.299 * rgb[p] + 0.587 * rgb[p + 1] + 0.114 * rgb[p + 2];
    }
    return gray;
  }

  /** Sobel 梯度幅值，作为轮廓吸附的能量场（对应 Snake 的光滑能量项） */
  function edgeMagnitude(gray, width, height) {
    var edge = new Float32Array(width * height);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        var x0 = Math.max(0, x - 1), x1 = Math.min(width - 1, x + 1);
        var y0 = Math.max(0, y - 1), y1 = Math.min(height - 1, y + 1);
        var gx = -gray[y * width + x0] - 2 * gray[y0 * width + x0] - gray[y1 * width + x0]
          + gray[y * width + x1] + 2 * gray[y0 * width + x1] + gray[y1 * width + x1];
        var gy = -gray[y0 * width + x0] - 2 * gray[y0 * width + x] - gray[y0 * width + x1]
          + gray[y1 * width + x0] + 2 * gray[y1 * width + x] + gray[y1 * width + x1];
        edge[y * width + x] = Math.hypot(gx, gy) / 4;
      }
    }
    return edge;
  }

  function bilinearSample(field, width, height, x, y) {
    var cx = Math.min(width - 1.001, Math.max(0, x));
    var cy = Math.min(height - 1.001, Math.max(0, y));
    var ix = Math.floor(cx), iy = Math.floor(cy);
    var fx = cx - ix, fy = cy - iy;
    var x2 = Math.min(width - 1, ix + 1), y2 = Math.min(height - 1, iy + 1);
    var v00 = field[iy * width + ix], v10 = field[iy * width + x2];
    var v01 = field[y2 * width + ix], v11 = field[y2 * width + x2];
    return v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) + v01 * (1 - fx) * fy + v11 * fx * fy;
  }

  /** 沿轮廓法向搜索边缘响应最强的位置，作为该顶点的目标边界点 */
  function boundaryTargets(points, edge, width, height, radius) {
    var n = points.length;
    var cx = 0, cy = 0;
    for (var i = 0; i < n; i++) { cx += points[i].x; cy += points[i].y; }
    cx /= n; cy /= n;
    var radiusInt = Math.max(1, Math.round(radius));
    var targets = [];
    for (var k = 0; k < n; k++) {
      var prev = points[(k - 1 + n) % n], next = points[(k + 1) % n];
      var tx = next.x - prev.x, ty = next.y - prev.y;
      var len = Math.hypot(tx, ty) || 1;
      var nx = ty / len, ny = -tx / len;
      // 保证法向指向轮廓外侧
      if (nx * (points[k].x - cx) + ny * (points[k].y - cy) < 0) { nx = -nx; ny = -ny; }
      var bestScore = -Infinity, bestOffset = 0;
      for (var off = -radiusInt; off <= radiusInt; off++) {
        var sx = points[k].x + nx * off, sy = points[k].y + ny * off;
        if (sx < 0 || sy < 0 || sx > width - 1 || sy > height - 1) continue;
        var score = bilinearSample(edge, width, height, sx, sy);
        if (score > bestScore) { bestScore = score; bestOffset = off; }
      }
      targets.push({
        x: Math.min(width - 1, Math.max(0, points[k].x + nx * bestOffset)),
        y: Math.min(height - 1, Math.max(0, points[k].y + ny * bestOffset))
      });
    }
    return targets;
  }

  // ======================= 四、前景初始化（替代 CenterNet 检测器） =======================

  /** Otsu 阈值 */
  function otsuThreshold(values, bins) {
    bins = bins || 256;
    var hist = new Float64Array(bins), total = values.length;
    var min = Infinity, max = -Infinity;
    for (var i = 0; i < total; i++) {
      if (values[i] < min) min = values[i];
      if (values[i] > max) max = values[i];
    }
    if (!(max > min)) return min;
    var scale = (bins - 1) / (max - min);
    for (var j = 0; j < total; j++) hist[Math.round((values[j] - min) * scale)]++;
    var sum = 0;
    for (var b = 0; b < bins; b++) sum += b * hist[b];
    var sumB = 0, wB = 0, best = 0, bestVar = -1;
    for (var t = 0; t < bins; t++) {
      wB += hist[t];
      if (!wB) continue;
      var wF = total - wB;
      if (!wF) break;
      sumB += t * hist[t];
      var mB = sumB / wB, mF = (sum - sumB) / wF;
      var between = wB * wF * (mB - mF) * (mB - mF);
      if (between > bestVar) { bestVar = between; best = t; }
    }
    return min + best / scale;
  }

  function median(values) {
    var copy = Array.prototype.slice.call(values).sort(function (a, b) { return a - b; });
    return copy.length ? copy[Math.floor(copy.length / 2)] : 0;
  }

  /** 取最大连通域 */
  function largestComponent(mask, width, height) {
    var visited = new Uint8Array(mask.length), best = null, bestArea = 0;
    var stack = [];
    for (var start = 0; start < mask.length; start++) {
      if (!mask[start] || visited[start]) continue;
      var area = 0;
      stack.length = 0;
      stack.push(start);
      visited[start] = 1;
      while (stack.length) {
        var idx = stack.pop();
        area++;
        var x = idx % width, y = (idx - x) / width;
        if (x > 0 && mask[idx - 1] && !visited[idx - 1]) { visited[idx - 1] = 1; stack.push(idx - 1); }
        if (x < width - 1 && mask[idx + 1] && !visited[idx + 1]) { visited[idx + 1] = 1; stack.push(idx + 1); }
        if (y > 0 && mask[idx - width] && !visited[idx - width]) { visited[idx - width] = 1; stack.push(idx - width); }
        if (y < height - 1 && mask[idx + width] && !visited[idx + width]) { visited[idx + width] = 1; stack.push(idx + width); }
      }
      if (area > bestArea) {
        bestArea = area;
        best = new Uint8Array(mask.length);
        for (var k = 0; k < visited.length; k++) if (visited[k] && mask[k]) best[k] = 1;
      }
    }
    return best;
  }

  /**
   * 由图像估计前景掩码、边界框与 4 个极点。
   * 论文使用 CenterNet 检测器，这里用背景色差 + Otsu + 最大连通域替代，
   * 以保持整条流程可离线、端到端运行。
   */
  function estimateForeground(rgb, width, height) {
    var gray = toGray(rgb, width, height);
    var border = [];
    for (var x = 0; x < width; x++) { border.push(gray[x]); border.push(gray[(height - 1) * width + x]); }
    for (var y = 0; y < height; y++) { border.push(gray[y * width]); border.push(gray[y * width + width - 1]); }
    var background = median(border);
    var diff = new Float32Array(gray.length);
    for (var i = 0; i < gray.length; i++) diff[i] = Math.abs(gray[i] - background);
    var threshold = otsuThreshold(diff);
    var mask = new Uint8Array(gray.length);
    for (var j = 0; j < diff.length; j++) mask[j] = diff[j] > threshold ? 1 : 0;
    var component = largestComponent(mask, width, height) || mask;
    var covered = 0;
    for (var c = 0; c < component.length; c++) covered += component[c];
    var maskRatio = covered / (width * height);
    var info = null;
    // 前景占比异常说明背景估计失败，退化为画面中心的默认框
    if (maskRatio > 0.02 && maskRatio <= 0.65) info = extremesFromMask(component, width, height);
    if (!info) {
      info = {
        box: { x1: Math.round(width * 0.15), y1: Math.round(height * 0.15), x2: Math.round(width * 0.85), y2: Math.round(height * 0.85) },
        extremes: {}
      };
    }
    info.mask = component;
    // 掩码不可信时不提供有向框，调用方退回轴对齐八边形
    info.frame = maskRatio > 0.02 && maskRatio <= 0.65 ? orientedFrame(component, width, height) : null;
    info.edge = edgeMagnitude(gray, width, height);
    info.gray = gray;
    return info;
  }

  // ======================= 五、渐进式动态图网络（论文 §1.2） =======================

  /** 固定拓扑的环状邻域索引：每个节点度 2，k 邻域取前后各 k/2 个点 */
  function neighbourIndex(count, k) {
    var half = Math.max(1, Math.floor(k / 2)), data = [];
    for (var i = 0; i < count; i++) {
      for (var j = 1; j <= half; j++) {
        data.push((i - j + count) % count);
        data.push((i + j) % count);
      }
    }
    return { data: data, shape: [count, half * 2] };
  }

  /** 图传播：聚合 k 邻域特征后与本节点特征拼接（论文式 (1)(2) 的实现） */
  function aggregate(nodes, index) {
    var tf = tfw();
    var gathered = tf.gather(nodes, index);
    return tf.mean(gathered, 1);
  }

  /**
   * 在特征图上按顶点坐标做双线性插值采样（论文 §1.2.1 的 F(x_i)）。
   * 用 oneHot 权重 + matMul 实现：既避免依赖无梯度实现的 GatherNd/CropAndResize，
   * 又能让梯度完整回传到主干网络。
   */
  function sampleFeatures(featureMap, coords) {
    var tf = tfw();
    var features = tf.squeeze(featureMap, [0]);          // [Hf, Wf, C]
    var featureHeight = features.shape[0], featureWidth = features.shape[1], channels = features.shape[2];
    var count = coords.shape[0];
    var xs = tf.clipByValue(tf.mul(tf.slice(coords, [0, 0], [count, 1]), featureWidth - 1), 0, featureWidth - 1.001);
    var ys = tf.clipByValue(tf.mul(tf.slice(coords, [0, 1], [count, 1]), featureHeight - 1), 0, featureHeight - 1.001);
    var xLow = tf.floor(xs), yLow = tf.floor(ys);
    var xHigh = tf.minimum(tf.add(xLow, 1), featureWidth - 1);
    var yHigh = tf.minimum(tf.add(yLow, 1), featureHeight - 1);
    var dx = tf.sub(xs, xLow), dy = tf.sub(ys, yLow);

    // 行方向（y）双线性权重 [N, Hf]
    var rowWeights = tf.add(
      tf.mul(tf.oneHot(tf.reshape(tf.cast(yLow, "int32"), [count]), featureHeight), tf.sub(1, dy)),
      tf.mul(tf.oneHot(tf.reshape(tf.cast(yHigh, "int32"), [count]), featureHeight), dy)
    );
    var flatFeatures = tf.reshape(features, [featureHeight, featureWidth * channels]);
    var rows = tf.reshape(tf.matMul(rowWeights, flatFeatures), [count, featureWidth, channels]);

    // 列方向（x）双线性权重 [N, Wf]
    var columnWeights = tf.add(
      tf.mul(tf.oneHot(tf.reshape(tf.cast(xLow, "int32"), [count]), featureWidth), tf.sub(1, dx)),
      tf.mul(tf.oneHot(tf.reshape(tf.cast(xHigh, "int32"), [count]), featureWidth), dx)
    );
    return tf.sum(tf.mul(rows, tf.reshape(columnWeights, [count, featureWidth, 1])), 1);
  }

  function ProgressiveDynamicGraph(options) {
    options = options || {};
    this.nodeCount = options.nodeCount || 128;
    this.featureDim = options.featureDim || 32;
    this.layers = options.layers || 8;         // 论文主干网络 8 层
    this.k = options.k || 4;                   // 论文 k = 4
    this.baseFilters = options.baseFilters || 24;
    this.offsetScale = options.offsetScale || 0.08;
    this.built = false;
    this.index = null;
    this.backbone = null;
    this.graphLayers = [];
    this.fuseLayer = null;
    this.headLayers = [];
  }

  ProgressiveDynamicGraph.prototype.build = function (inputHeight, inputWidth) {
    var tf = tfw();
    var self = this;
    this.inputHeight = inputHeight;
    this.inputWidth = inputWidth;
    this.index = tf.tensor2d(neighbourIndex(this.nodeCount, this.k).data, [this.nodeCount, this.k], "int32");
    this.indexFlat = neighbourIndex(this.nodeCount, this.k);

    var input = tf.input({ shape: [inputHeight, inputWidth, 3], name: "image" });
    var x = tf.layers.conv2d({ filters: this.baseFilters, kernelSize: 3, strides: 2, padding: "same", activation: "relu", name: "bb_conv1" }).apply(input);
    x = tf.layers.conv2d({ filters: this.baseFilters * 2, kernelSize: 3, strides: 2, padding: "same", activation: "relu", name: "bb_conv2" }).apply(x);
    x = tf.layers.conv2d({ filters: this.featureDim, kernelSize: 3, strides: 1, padding: "same", activation: "relu", name: "bb_conv3" }).apply(x);
    this.backbone = tf.model({ inputs: input, outputs: x, name: "backbone" });

    var channels = this.featureDim;
    this.graphLayers = [];
    for (var i = 0; i < this.layers; i++) {
      this.graphLayers.push(tf.layers.dense({ units: channels, activation: "relu", name: "gconv_" + i }));
    }
    this.fuseLayer = tf.layers.dense({ units: channels, activation: "relu", name: "fusion" });
    this.headLayers = [
      tf.layers.dense({ units: channels, activation: "relu", name: "head_1" }),
      tf.layers.dense({ units: channels, activation: "relu", name: "head_2" }),
      tf.layers.dense({ units: 2, name: "head_3" })
    ];

    // 预热一次前向，让所有层的变量在图注册表中就位（variableGrads 需要）
    var warm = tf.tidy(function () {
      return self.forwardTensor(
        tf.zeros([1, inputHeight, inputWidth, 3]),
        tf.zeros([self.nodeCount, 2]),
        1
      );
    });
    warm.forEach(function (tensor) { tensor.dispose(); });
    this.built = true;
    return this;
  };

  /** 前向：一次特征提取 + iterations 次图推理与轮廓变形（论文式 (3)） */
  ProgressiveDynamicGraph.prototype.forwardTensor = function (image, coords0, iterations) {
    var tf = tfw();
    var features = this.backbone.apply(image);
    var coords = coords0;
    var results = [];
    for (var t = 0; t < iterations; t++) {
      var sampled = sampleFeatures(features, coords);
      var position = tf.sub(tf.mul(coords, 2), 1);          // 顶点坐标编码，映射到 [-1,1]
      var nodes = tf.concat([sampled, position], 1);        // f_i = [F(x_i); x_i]
      var layerOutputs = [];
      var current = nodes;
      for (var l = 0; l < this.layers; l++) {
        var agg = aggregate(current, this.index);
        var fusedInput = tf.concat([current, agg], 1);
        current = this.graphLayers[l].apply(fusedInput);
        layerOutputs.push(current);
      }
      // 融合块：拼接各层特征 → 1×1 卷积 → 全局最大池化 → 与原顶点特征拼接
      var multi = tf.concat(layerOutputs, 1);
      var fused = this.fuseLayer.apply(multi);
      var global = tf.max(fused, 0, true);
      var tiled = tf.tile(global, [this.nodeCount, 1]);
      var headInput = tf.concat([fused, tiled], 1);
      var offsets = this.headLayers[0].apply(headInput);
      offsets = this.headLayers[1].apply(offsets);
      offsets = this.headLayers[2].apply(offsets);
      coords = tf.clipByValue(tf.add(coords, tf.mul(offsets, this.offsetScale)), 0, 1);
      results.push(coords);
    }
    return results;
  };

  /** 推理：返回每次迭代的轮廓（像素坐标） */
  ProgressiveDynamicGraph.prototype.predict = function (imageTensor, coords0, iterations, width, height) {
    var tf = tfw();
    var self = this;
    var flatList = tf.tidy(function () {
      var results = self.forwardTensor(imageTensor, coords0, iterations);
      return results.map(function (tensor) { return Array.from(tensor.dataSync()); });
    });
    return flatList.map(function (flat) {
      var points = toPoints(flat);
      return points.map(function (p) { return { x: p.x * width, y: p.y * height }; });
    });
  };

  /** 单步训练：多次迭代全部参与损失（论文 §1.3，Liter 为点对平滑 L1 误差之和） */
  ProgressiveDynamicGraph.prototype.trainStep = function (image, coords0, targets, iterations, optimizer, delta) {
    var tf = tfw();
    var self = this;
    var result = tf.variableGrads(function () {
      return tf.tidy(function () {
        var results = self.forwardTensor(image, coords0, iterations);
        var loss = tf.scalar(0), totalWeight = 0;
        for (var t = 0; t < results.length; t++) {
          // 越靠后的迭代越接近目标边界，权重线性递增
          var weight = (t + 1) / results.length;
          loss = tf.add(loss, tf.mul(smoothL1(results[t], targets, delta || 0.01).mean(), weight));
          totalWeight += weight;
        }
        return tf.div(loss, tf.scalar(totalWeight));
      });
    });
    var lossValue = result.value.dataSync()[0];
    var nonFinite = !isFinite(lossValue);
    if (!nonFinite) optimizer.applyGradients(result.grads);
    result.value.dispose();
    for (var name in result.grads) result.grads[name].dispose();
    return nonFinite ? NaN : lossValue;
  };

  /** 冻结网络权重（推理时使用） */
  ProgressiveDynamicGraph.prototype.getWeightTensors = function () {
    return this.backbone.getWeights()
      .concat(this.fuseLayer.getWeights())
      .concat(this.headLayers.reduce(function (acc, l) { return acc.concat(l.getWeights()); }, []))
      .concat(this.graphLayers.reduce(function (acc, l) { return acc.concat(l.getWeights()); }, []));
  };

  // ======================= 六、导出 =======================

  global.PDG = {
    smoothL1: smoothL1,
    toPoints: toPoints,
    toFlat: toFlat,
    perimeter: perimeter,
    signedArea: signedArea,
    resamplePolygon: resamplePolygon,
    smoothCyclic: smoothCyclic,
    meanDistance: meanDistance,
    octagonFromBox: octagonFromBox,
    inflateBox: inflateBox,
    orientedFrame: orientedFrame,
    octagonFromFrame: octagonFromFrame,
    extremesFromMask: extremesFromMask,
    toGray: toGray,
    edgeMagnitude: edgeMagnitude,
    bilinearSample: bilinearSample,
    boundaryTargets: boundaryTargets,
    estimateForeground: estimateForeground,
    otsuThreshold: otsuThreshold,
    largestComponent: largestComponent,
    neighbourIndex: neighbourIndex,
    ProgressiveDynamicGraph: ProgressiveDynamicGraph
  };
})(typeof window !== "undefined" ? window : globalThis);
