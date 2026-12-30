(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const LM = window.LocalMeshTFJS;
  const COLORS = ['#18dcff', '#5af08f', '#ffb445', '#ea78ff', '#ff6b7a', '#8ea8ff'];
  const state = { manifest: null, tplImg: null, maskImg: null, tplTensor: null, maskTensor: null, sceneImage: null, customScene: null, workScene: null, baseWork: null, workSize: null, result: null, selected: 0, lastWrinkle: null, tplGrid: { G: 4, dx: null, dy: null }, tplDrag: -1, tplBaseData: null, maskBaseData: null, tplWarpCanvas: null, maskWarpCanvas: null, tplFlatMode: false };

  function log(msg) { $('log').textContent = String(msg) + '\n' + $('log').textContent.split('\n').slice(0, 14).join('\n'); }

  function loadImage(src) {
    return new Promise((resolve, reject) => { const im = new Image(); im.onload = () => resolve(im); im.onerror = reject; im.src = src; });
  }

  function tensorToCanvas(tensor, canvas, targetW, targetH) {
    const [th, tw] = tensor.shape;
    const data = tensor.dataSync();
    const off = document.createElement('canvas'); off.width = tw; off.height = th;
    const octx = off.getContext('2d'), img = octx.createImageData(tw, th);
    for (let i = 0; i < tw * th; i++) { img.data[i * 4] = data[i * 3]; img.data[i * 4 + 1] = data[i * 3 + 1]; img.data[i * 4 + 2] = data[i * 3 + 2]; img.data[i * 4 + 3] = 255; }
    octx.putImageData(img, 0, 0);
    canvas.width = targetW || tw; canvas.height = targetH || th;
    const ctx = canvas.getContext('2d'); ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }

  function optionsFromUI() {
    return {
      gridSize: Number($('gridSize').value),
      maxTargets: Number($('maxTargets').value),
      maxDeformation: Number($('maxDeformation').value),
      smoothness: Number($('smoothness').value)
    };
  }

  function affineCornersWork(m) {
    const [tw, th] = state.result ? state.result.templateWorkingSize : m.templateSize;
    const c = Math.cos(m.pose.theta) * m.pose.scale, s = Math.sin(m.pose.theta) * m.pose.scale;
    return [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]].map(([u, v]) => {
      const du = u - (tw - 1) / 2, dv = v - (th - 1) / 2;
      return [m.pose.cx + c * du - s * dv, m.pose.cy + s * du + c * dv];
    });
  }

  function drawOverlay(warpedTensor, gridSource, isWrinkle) {
    const canvas = $('mainCanvas');
    const naturalW = state.customScene ? state.sceneImage.width : state.manifest.images[Number($('preset').value)].width;
    const naturalH = state.customScene ? state.sceneImage.height : state.manifest.images[Number($('preset').value)].height;
    canvas.width = 960; canvas.height = Math.round(960 * naturalH / naturalW);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(state.sceneImage, 0, 0, canvas.width, canvas.height);
    if (warpedTensor) {
      const tmp = document.createElement('canvas');
      tensorToCanvas(warpedTensor, tmp);
      ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
    }
    const sx = canvas.width / (state.workSize ? state.workSize[0] : naturalW);
    const sy = canvas.height / (state.workSize ? state.workSize[1] : naturalH);
    const natScale = state.workSize ? naturalW / state.workSize[0] : 1;

    if ($('showGt').checked && !isWrinkle && !state.customScene && state.workSize) {
      const row = state.manifest.images[Number($('preset').value)];
      ctx.strokeStyle = '#7dffea'; ctx.lineWidth = 1.6;
      for (const g of row.targets) {
        const x = g.cx * (canvas.width / naturalW), y = g.cy * (canvas.height / naturalH);
        ctx.beginPath(); ctx.arc(x, y, 11, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x - 16, y); ctx.lineTo(x + 16, y); ctx.moveTo(x, y - 16); ctx.lineTo(x, y + 16); ctx.stroke();
      }
    }

    (gridSource || []).forEach((m, i) => {
      const col = COLORS[i % COLORS.length];
      if (!isWrinkle) {
        const ac = affineCornersWork(m).map(p => [p[0] * sx, p[1] * sy]);
        ctx.save(); ctx.strokeStyle = 'rgba(240,245,255,0.85)'; ctx.lineWidth = 1.5; ctx.setLineDash([6, 5]);
        ctx.beginPath(); ac.forEach((p, k) => k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); ctx.stroke(); ctx.restore();
      }
      ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.fillStyle = col;
      const lines = m.gridLinesNatural ? m.gridLinesNatural : m.gridLines.map(l => l.map(p => [p[0] * natScale, p[1] * natScale]));
      for (const line of lines) {
        ctx.beginPath();
        line.forEach((p, k) => {
          const x = isWrinkle ? p[0] * sx : p[0] * canvas.width / naturalW, y = isWrinkle ? p[1] * sy : p[1] * canvas.height / naturalH;
          if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      if (isWrinkle) {
        for (const row of m.nodes) for (const n of row) { ctx.beginPath(); ctx.arc(n.x * sx, n.y * sy, 3, 0, Math.PI * 2); ctx.fill(); }
      } else {
        for (const row of m.nodesNatural) for (const n of row) { ctx.beginPath(); ctx.arc(n.x * canvas.width / naturalW, n.y * canvas.height / naturalH, 3, 0, Math.PI * 2); ctx.fill(); }
      }
      const c = m.centerNatural ? [m.centerNatural[0] * canvas.width / naturalW, m.centerNatural[1] * canvas.height / naturalH] : [m.cx * sx, m.cy * sy];
      ctx.font = 'bold 15px sans-serif'; ctx.fillText('#' + (i + 1) + ' ' + m.score.toFixed(3), c[0] + 8, c[1] - 10);
    });
  }

  function initTplGrid(force) {
    const G = Number($('gridSize').value);
    if (force || state.tplGrid.G !== G) {
      state.tplGrid = { G, dx: new Float32Array(G * G), dy: new Float32Array(G * G) };
    }
  }

  function tplMap(u, v) {
    const { G, dx, dy } = state.tplGrid, W = 349, H = 609;
    const gi = Math.max(0, Math.min(G - 1, v / (H - 1) * (G - 1)));
    const gj = Math.max(0, Math.min(G - 1, u / (W - 1) * (G - 1)));
    const i0 = Math.floor(gi), j0 = Math.floor(gj), i1 = Math.min(G - 1, i0 + 1), j1 = Math.min(G - 1, j0 + 1);
    const fi = gi - i0, fj = gj - j0;
    const bilerp = arr => (arr[i0 * G + j0] * (1 - fj) + arr[i0 * G + j1] * fj) * (1 - fi) + (arr[i1 * G + j0] * (1 - fj) + arr[i1 * G + j1] * fj) * fi;
    return [u + bilerp(dx), v + bilerp(dy)];
  }

  function sampleBilinearRGBA(data, u, v, W, H, fallback) {
    if (u < 0 || v < 0 || u > W - 1 || v > H - 1) return fallback;
    const x0 = Math.floor(u), y0 = Math.floor(v), x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
    const fx = u - x0, fy = v - y0, out = [0, 0, 0, 0];
    for (let c = 0; c < 4; c++) {
      out[c] = (data[(y0 * W + x0) * 4 + c] * (1 - fx) + data[(y0 * W + x1) * 4 + c] * fx) * (1 - fy) +
               (data[(y1 * W + x0) * 4 + c] * (1 - fx) + data[(y1 * W + x1) * 4 + c] * fx) * fy;
    }
    return out;
  }

  function rebuildWarpedTemplate(updateTensors) {
    initTplGrid(false);
    const W = 349, H = 609;
    if (!state.tplBaseData) {
      const read = im => { const oc = document.createElement('canvas'); oc.width = W; oc.height = H; const ox = oc.getContext('2d'); ox.drawImage(im, 0, 0, W, H); return ox.getImageData(0, 0, W, H).data; };
      state.tplBaseData = read(state.tplImg);
      state.maskBaseData = read(state.maskImg);
      state.tplWarpCanvas = document.createElement('canvas'); state.tplWarpCanvas.width = W; state.tplWarpCanvas.height = H;
      state.maskWarpCanvas = document.createElement('canvas'); state.maskWarpCanvas.width = W; state.maskWarpCanvas.height = H;
    }
    const tctx = state.tplWarpCanvas.getContext('2d'), mctx = state.maskWarpCanvas.getContext('2d');
    const tImg = tctx.createImageData(W, H), mImg = mctx.createImageData(W, H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const [u, v] = tplMap(x, y);
        const tp = sampleBilinearRGBA(state.tplBaseData, u, v, W, H, [5, 11, 18, 255]);
        const mp = sampleBilinearRGBA(state.maskBaseData, u, v, W, H, [0, 0, 0, 255]);
        const o = (y * W + x) * 4;
        for (let c = 0; c < 4; c++) { tImg.data[o + c] = tp[c]; mImg.data[o + c] = mp[c]; }
      }
    }
    tctx.putImageData(tImg, 0, 0); mctx.putImageData(mImg, 0, 0);
    if (updateTensors) {
      const nt = tf.tidy(() => tf.browser.fromPixels(state.tplWarpCanvas).toFloat());
      const nm = tf.tidy(() => tf.browser.fromPixels(state.maskWarpCanvas).mean(2).toFloat());
      if (state.tplTensor) state.tplTensor.dispose();
      if (state.maskTensor) state.maskTensor.dispose();
      state.tplTensor = nt; state.maskTensor = nm;
    }
  }

  function drawTemplatePreview() {
    initTplGrid(false);
    const c = $('tplCanvas'); c.width = 349; c.height = 609;
    const ctx = c.getContext('2d');
    ctx.drawImage(state.tplFlatMode && state.tplWarpCanvas ? state.tplWarpCanvas : state.tplImg, 0, 0, 349, 609);
    const { G, dx, dy } = state.tplGrid;
    ctx.strokeStyle = 'rgba(24,220,255,0.8)'; ctx.lineWidth = 1.6;
    if (state.tplFlatMode) {
      for (let i = 1; i < G; i++) {
        ctx.beginPath(); ctx.moveTo(0, i / (G - 1) * 608); ctx.lineTo(348, i / (G - 1) * 608); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(i / (G - 1) * 348, 0); ctx.lineTo(i / (G - 1) * 348, 609); ctx.stroke();
      }
      return;
    }
    for (let i = 0; i < G; i++) {
      ctx.beginPath();
      for (let k = 0; k <= 24; k++) { const p = tplMap(k / 24 * 348, i / (G - 1) * 608); k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }
      ctx.stroke();
      ctx.beginPath();
      for (let k = 0; k <= 24; k++) { const p = tplMap(i / (G - 1) * 348, k / 24 * 608); k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); }
      ctx.stroke();
    }
    for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
      const n = i * G + j, x = j / (G - 1) * 348 + dx[n], y = i / (G - 1) * 608 + dy[n];
      ctx.beginPath(); ctx.arc(x, y, n === state.tplDrag ? 8 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = n === state.tplDrag ? '#ffcc44' : (dx[n] || dy[n] ? '#5af08f' : '#18dcff'); ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = '#07111d'; ctx.stroke();
    }
  }

  function tplEventPos(e) {
    const c = $('tplCanvas'), r = c.getBoundingClientRect();
    const s = Math.min(r.width / c.width, r.height / c.height);
    return [(e.clientX - r.left - (r.width - c.width * s) / 2) / s, (e.clientY - r.top - (r.height - c.height * s) / 2) / s];
  }

  function setupTplGridEditor() {
    initTplGrid(true);
    rebuildWarpedTemplate(false);
    const c = $('tplCanvas');
    const hitNode = pos => {
      const { G, dx, dy } = state.tplGrid;
      let best = -1, bd = 18;
      for (let i = 0; i < G; i++) for (let j = 0; j < G; j++) {
        const n = i * G + j, x = j / (G - 1) * 348 + dx[n], y = i / (G - 1) * 608 + dy[n];
        const d = Math.hypot(pos[0] - x, pos[1] - y);
        if (d < bd) { bd = d; best = n; }
      }
      return best;
    };
    c.onpointerdown = e => {
      if (state.tplFlatMode) return;
      const n = hitNode(tplEventPos(e));
      if (n < 0) return;
      state.tplDrag = n; c.setPointerCapture(e.pointerId); c.style.cursor = 'grabbing';
      drawTemplatePreview(); e.preventDefault();
    };
    c.onpointermove = e => {
      const pos = tplEventPos(e);
      if (state.tplDrag < 0) { c.style.cursor = hitNode(pos) >= 0 ? 'grab' : 'default'; return; }
      const n = state.tplDrag, G = state.tplGrid.G, i = Math.floor(n / G), j = n % G;
      let dx = pos[0] - j / (G - 1) * 348, dy = pos[1] - i / (G - 1) * 608;
      const len = Math.hypot(dx, dy);
      if (len > 90) { dx *= 90 / len; dy *= 90 / len; }
      state.tplGrid.dx[n] = dx; state.tplGrid.dy[n] = dy;
      drawTemplatePreview();
    };
    const endDrag = () => {
      if (state.tplDrag < 0) return;
      state.tplDrag = -1; c.style.cursor = 'grab';
      rebuildWarpedTemplate(false); drawTemplatePreview();
      log('模板畸变格点已调整，可点击「预览展平后模板」查看效果，或点击「应用展平模板并重匹配」。');
    };
    c.onpointerup = endDrag; c.onpointercancel = endDrag;
    $('gridSize').addEventListener('change', () => { initTplGrid(true); rebuildWarpedTemplate(true); drawTemplatePreview(); });
    $('btnResetTplGrid').onclick = () => {
      initTplGrid(true); rebuildWarpedTemplate(true); drawTemplatePreview();
      log('模板控制格点已重置为规则网格。');
    };
    $('btnToggleTplView').onclick = () => {
      state.tplFlatMode = !state.tplFlatMode;
      if (state.tplFlatMode) rebuildWarpedTemplate(false);
      $('btnToggleTplView').textContent = state.tplFlatMode ? '返回原图网格编辑' : '预览展平后模板';
      drawTemplatePreview();
    };
    $('btnApplyTplGrid').onclick = async () => {
      rebuildWarpedTemplate(true);
      log('已应用展平后的模板网格，开始重新匹配…');
      await runMatch();
    };
  }

  function renderSelectedTarget() {
    if (!state.result || !state.result.matches.length || !state.workScene) return;
    const m = state.result.matches[state.selected] || state.result.matches[0];
    const [twW, thW] = state.result.templateWorkingSize;
    const rec = LM.renderRectified(state.workScene, m, twW, thW);
    tensorToCanvas(rec, $('rectCanvas')); rec.dispose();
    // Affine-only rectification from m.pose in working coordinates.
    const [tw, th] = [twW, thW];
    const c = Math.cos(m.pose.theta) * m.pose.scale, s = Math.sin(m.pose.theta) * m.pose.scale;
    const u0 = (tw - 1) / 2, v0 = (th - 1) / 2;
    const affMatch = { mapPoint: (u, v) => { const du = u - u0, dv = v - v0; return [m.pose.cx + c * du - s * dv, m.pose.cy + s * du + c * dv]; }, workingSize: state.workSize };
    const affRec = LM.renderRectified(state.workScene, affMatch, twW, thW);
    tensorToCanvas(affRec, $('affCanvas')); affRec.dispose();

    document.querySelectorAll('#targetButtons button').forEach((b, i) => b.style.background = i === state.selected ? '#2b93cc' : '');
    const tb = document.querySelector('#detailTable tbody');
    tb.innerHTML = state.result.matches.map((x, i) => `<tr><td>#${i + 1}</td><td>${x.score.toFixed(3)}</td><td>${x.affineScore.toFixed(3)}</td><td>${(x.nccGain >= 0 ? '+' : '') + x.nccGain.toFixed(4)}</td><td>${x.maxNodeDisplacement.toFixed(1)} px</td><td>${x.meshBlend}</td><td>(${Math.round(x.centerNatural[0])}, ${Math.round(x.centerNatural[1])})</td><td>${x.inliers}</td></tr>`).join('');
    renderRectGallery();
    void m;
  }

  let galleryResult = null;
  function renderRectGallery() {
    const box = $('rectGallery');
    if (!state.result || !state.result.matches.length || !state.workScene) { box.innerHTML = ''; galleryResult = null; return; }
    if (galleryResult !== state.result) {
      galleryResult = state.result;
      box.innerHTML = '';
      const [twW, thW] = state.result.templateWorkingSize;
      state.result.matches.forEach((m, i) => {
        const card = document.createElement('div');
        card.style.cssText = 'background:#091624;border:1px solid #1d3f60;border-radius:8px;padding:8px;cursor:pointer';
        card.onclick = () => { state.selected = i; renderSelectedTarget(); };
        const title = document.createElement('div');
        title.style.cssText = 'font-size:12px;color:#bfe6ff;margin-bottom:6px';
        title.textContent = `#${i + 1} NCC ${m.score.toFixed(3)}`;
        const pair = document.createElement('div');
        pair.style.cssText = 'display:grid;grid-template-columns:1fr 1fr;gap:4px';
        const mkCell = labelText => {
          const wrap = document.createElement('div');
          const lbl = document.createElement('div');
          lbl.style.cssText = 'font-size:10px;color:#8fb3d1;text-align:center;margin-top:3px';
          lbl.textContent = labelText;
          const cv = document.createElement('canvas');
          cv.width = twW; cv.height = thW;
          cv.style.height = 'auto';
          wrap.appendChild(cv); wrap.appendChild(lbl);
          return { wrap, cv };
        };
        const c1 = mkCell('LocalMesh'), c2 = mkCell('仿射');
        pair.appendChild(c1.wrap); pair.appendChild(c2.wrap);
        card.appendChild(title); card.appendChild(pair);
        box.appendChild(card);
        const rec = LM.renderRectified(state.workScene, m, twW, thW);
        tensorToCanvas(rec, c1.cv, twW, thW); rec.dispose();
        const [tw, th] = [twW, thW], u0 = (tw - 1) / 2, v0 = (th - 1) / 2;
        const c = Math.cos(m.pose.theta) * m.pose.scale, s = Math.sin(m.pose.theta) * m.pose.scale;
        const affMatch = { mapPoint: (u, v) => { const du = u - u0, dv = v - v0; return [m.pose.cx + c * du - s * dv, m.pose.cy + s * du + c * dv]; }, workingSize: state.workSize };
        const aff = LM.renderRectified(state.workScene, affMatch, twW, thW);
        tensorToCanvas(aff, c2.cv, twW, thW); aff.dispose();
      });
    }
    Array.from(box.children).forEach((card, i) => {
      card.style.borderColor = i === state.selected ? '#36d6ff' : '#1d3f60';
      card.style.boxShadow = i === state.selected ? '0 0 0 1px #36d6ff' : 'none';
    });
  }

  function updateMetrics(matches, timings, isWrinkle) {
    $('mCount').textContent = matches.length;
    $('mScore').textContent = matches.length ? (matches.reduce((a, b) => a + b.score, 0) / matches.length).toFixed(3) : '-';
    const gains = matches.map(m => m.nccGain);
    $('mGain').textContent = matches.length ? ((gains.reduce((a, b) => a + b, 0) / gains.length) >= 0 ? '+' : '') + (gains.reduce((a, b) => a + b, 0) / gains.length).toFixed(4) : '-';
    $('mTime').textContent = timings ? (timings.localMeshMs || 0) + ' ms' : '-';
    let hitText = '-';
    if (!isWrinkle && !state.customScene && state.result) {
      const row = state.manifest.images[Number($('preset').value)], used = new Set(); let h = 0;
      for (const m of matches) {
        let bi = -1, bd = 1e9;
        row.targets.forEach((g, i) => { if (used.has(i)) return; const d = Math.hypot(g.cx - m.centerNatural[0], g.cy - m.centerNatural[1]); if (d < bd) { bd = d; bi = i; } });
        if (bi >= 0 && bd < 140) { used.add(bi); h++; }
      }
      hitText = `${h} / ${row.targets.length}`;
    }
    $('mHit').textContent = hitText;
  }

  async function prepareWorkingScene(image) {
    const natW = image.width, natH = image.height;
    const w = Math.round(natW * (640 / Math.max(natW, natH))), h = Math.round(natH * (w / natW));
    const off = document.createElement('canvas'); off.width = w; off.height = h;
    off.getContext('2d').drawImage(image, 0, 0, w, h);
    const t = tf.tidy(() => tf.browser.fromPixels(off).toFloat());
    return { tensor: t, width: w, height: h, natW, natH };
  }

  async function runMatch() {
    $('btnRun').disabled = true;
    try {
      const prep = await prepareWorkingScene(state.sceneImage);
      if (state.baseWork) state.baseWork.dispose();
      state.baseWork = prep.tensor;
      if (state.workScene && state.workScene !== state.baseWork) state.workScene.dispose();
      state.workScene = prep.tensor;
      state.workSize = [prep.width, prep.height];
      const opts = Object.assign({}, optionsFromUI(), {
        width: prep.width, height: prep.height, maxDim: prep.width, naturalWidth: prep.natW,
        baseScale: prep.width / prep.natW, computeRectified: false
      });
      const t0 = performance.now();
      const res = await LM.matchLocalMesh(prep.tensor, state.tplTensor, state.maskTensor, opts);
      res.wallMs = Math.round(performance.now() - t0);
      state.result = res; state.selected = 0;
      $('targetButtons').innerHTML = res.matches.map((m, i) => `<button data-i="${i}">目标 #${i + 1}</button>`).join('');
      Array.from($('targetButtons').children).forEach((b, i) => b.onclick = () => { state.selected = i; renderSelectedTarget(); });
      drawOverlay(null, res.matches, false);
      drawTemplatePreview();
      updateMetrics(res.matches, res.timings, false);
      renderSelectedTarget();
      log(`匹配完成：${res.matches.length} 个目标，总计算 ${res.timings.totalMs}ms（特征 ${res.timings.featuresMs} / 粗定位 ${res.timings.coarseMs} / 局部网格 ${res.timings.localMeshMs}），关键点和候选：${JSON.stringify(res.counts)}`);
      window.__lastResult = { count: res.matches.length, scores: res.matches.map(m => +m.score.toFixed(4)), gains: res.matches.map(m => +m.nccGain.toFixed(5)), timings: res.timings, backend: tf.getBackend() };
      document.body.dataset.ready = 'true';
    } catch (err) { console.error(err); log('运行出错：' + err.message); }
    finally { $('btnRun').disabled = false; }
  }

  async function runWrinkleExperiment() {
    if (!state.result || !state.result.matches.length || !state.baseWork) { log('请先运行一次真实场景匹配。'); return; }
    $('btnWrinkle').disabled = true;
    $('btnWrinkle').dataset.done = '';
    try {
      const amp = Number($('wrinkleAmp').value);
      const warped = LM.applySyntheticWrinkle(state.baseWork, { amplitude: amp, wavelength: 150, seed: 42 });
      const [ww, wh] = state.workSize;
      const natW = state.sceneImage.width, scaleBack = natW / ww;
      const wrMatches = [];
      for (const orig of state.result.matches) {
        const p = Object.assign({}, orig.pose);
        const r = await LM.refineFromPose(warped, state.tplTensor, state.maskTensor, p, Object.assign({}, optionsFromUI(), {
          width: ww, height: wh, maxDim: ww, baseScale: ww / natW,
          maxDeformation: Math.max(Number($('maxDeformation').value), amp + 8), smoothness: Math.min(14, Number($('smoothness').value)), transRadius: 10
        }));
        r.cx *= 1; r.gridLinesNat = r.gridLines;
        wrMatches.push(r);
      }
      // Display using working-coordinate polylines scaled in drawOverlay isWrinkle branch.
      const canvas = $('mainCanvas');
      canvas.width = 960; canvas.height = Math.round(960 * state.sceneImage.height / state.sceneImage.width);
      const ctx = canvas.getContext('2d'); ctx.drawImage(state.sceneImage, 0, 0, canvas.width, canvas.height);
      const tmp = document.createElement('canvas'); tensorToCanvas(warped, tmp); ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
      const sx = canvas.width / ww, sy = canvas.height / wh;
      wrMatches.forEach((m, i) => {
        const col = COLORS[i % COLORS.length];
        ctx.strokeStyle = col; ctx.lineWidth = 2.4;
        for (const line of m.gridLines) { ctx.beginPath(); line.forEach((p, k) => k ? ctx.lineTo(p[0] * sx, p[1] * sy) : ctx.moveTo(p[0] * sx, p[1] * sy)); ctx.stroke(); }
        ctx.fillStyle = col;
        for (const row of m.nodes) for (const n of row) { ctx.beginPath(); ctx.arc(n.x * sx, n.y * sy, 3.2, 0, Math.PI * 2); ctx.fill(); }
        ctx.font = 'bold 15px sans-serif'; ctx.fillText(`#${i + 1} NCC ${m.score.toFixed(3)} (仿射 ${m.affineScore.toFixed(3)})`, m.cx * sx + 8, m.cy * sy - 10);
      });
      const meanAff = wrMatches.reduce((a, b) => a + b.affineScore, 0) / wrMatches.length;
      const meanMesh = wrMatches.reduce((a, b) => a + b.score, 0) / wrMatches.length;
      $('wrinkleSummary').innerHTML = `形变强度 ${amp}px · 目标数 ${wrMatches.length}<br>平均仿射 NCC：<b>${meanAff.toFixed(4)}</b> → 平均 LocalMesh NCC：<b>${meanMesh.toFixed(4)}</b>（增益 ${(meanMesh - meanAff >= 0 ? '+' : '') + (meanMesh - meanAff).toFixed(4)}）`;
      state.lastWrinkle = { amp, meanAffine: +meanAff.toFixed(4), meanMesh: +meanMesh.toFixed(4), count: wrMatches.length };
      $('btnWrinkle').dataset.done = '1';
      log($('wrinkleSummary').textContent.replace(/<br>/g, ' ').replace(/<[^>]+>/g, ''));
      void scaleBack;
      warped.dispose();
    } catch (e) { console.error(e); log('褶皱实验出错：' + e.message); }
    finally { $('btnWrinkle').disabled = false; }
  }

  async function runBenchmark() {
    $('btnBench').disabled = true; $('btnRun').disabled = true;
    let hits = 0, total = 0, pred = 0;
    const t0 = performance.now();
    try {
      for (let i = 0; i < state.manifest.images.length; i++) {
        const row = state.manifest.images[i];
        $('benchBar').style.width = Math.round(i / state.manifest.images.length * 100) + '%';
        const im = await loadImage(row.file);
        const prep = await prepareWorkingScene(im);
        const res = await LM.matchLocalMesh(prep.tensor, state.tplTensor, state.maskTensor, { width: prep.width, height: prep.height, maxDim: prep.width, naturalWidth: prep.natW, baseScale: prep.width / prep.natW, maxTargets: 3, gridSize: 4, maxDeformation: 16, smoothness: 19 });
        prep.tensor.dispose();
        const used = new Set(); let h = 0;
        for (const m of res.matches) {
          pred++; let bi = -1, bd = 1e9;
          row.targets.forEach((g, k) => { if (used.has(k)) return; const d = Math.hypot(g.cx - m.centerNatural[0], g.cy - m.centerNatural[1]); if (d < bd) { bd = d; bi = k; } });
          if (bi >= 0 && bd < 140) { used.add(bi); h++; hits++; }
        }
        total += row.targets.length;
        $('benchSummary').innerHTML = `进行中 ${i + 1}/${state.manifest.images.length}：D2S_${row.id} 命中 ${h}/${row.targets.length}，累计 ${hits}/${total}…`;
        await new Promise(r => setTimeout(r, 10));
      }
      $('benchBar').style.width = '100%';
      $('benchSummary').innerHTML = `完成：<b>${hits}/${total}</b> 目标命中（召回 ${(hits / total * 100).toFixed(1)}%），检出 ${pred} 个（精度 ${(hits / Math.max(1, pred) * 100).toFixed(1)}%），浏览器总耗时 ${((performance.now() - t0) / 1000).toFixed(1)}s。`;
      window.__benchSummary = { hits, total, predicted: pred, recall: hits / total, precision: hits / Math.max(1, pred) };
    } finally { $('btnBench').disabled = false; $('btnRun').disabled = false; }
  }

  async function init() {
    const params = new URLSearchParams(location.search);
    const wantBackend = params.get('backend');
    if (wantBackend) { const ok = await tf.setBackend(wantBackend); if (!ok) await tf.setBackend('cpu'); }
    else { try { const ok = await tf.setBackend('webgl'); if (!ok) await tf.setBackend('cpu'); } catch (e) { await tf.setBackend('cpu'); } }
    await tf.ready();
    $('badgeBackend').textContent = 'TF.js ' + tf.version.tfjs + ' · ' + tf.getBackend().toUpperCase();

    state.manifest = await (await fetch('assets/manifest.json')).json();
    state.tplImg = await loadImage('assets/template.png');
    state.maskImg = await loadImage('assets/template_mask.png');
    const tc = document.createElement('canvas'); tc.width = state.tplImg.width; tc.height = state.tplImg.height;
    tc.getContext('2d').drawImage(state.tplImg, 0, 0); state.tplTensor = tf.browser.fromPixels(tc).toFloat();
    const mc = document.createElement('canvas'); mc.width = tc.width; mc.height = tc.height;
    const mctx = mc.getContext('2d'); mctx.drawImage(state.maskImg, 0, 0);
    state.maskTensor = tf.tidy(() => tf.browser.fromPixels(mc).mean(2).toFloat());
    setupTplGridEditor();

    const sel = $('preset');
    state.manifest.images.forEach((r, i) => { const o = document.createElement('option'); o.value = i; o.textContent = `D2S_${String(r.id).padStart(6, '0')}.jpg（${r.targets.length} 目标）`; sel.appendChild(o); });
    const loadPreset = async () => {
      state.customScene = null;
      state.sceneImage = await loadImage(state.manifest.images[Number(sel.value)].file);
      await runMatch();
    };
    sel.onchange = loadPreset;
    $('fileScene').onchange = async e => {
      if (!e.target.files.length) return;
      const url = URL.createObjectURL(e.target.files[0]);
      state.customScene = await loadImage(url); state.sceneImage = state.customScene;
      $('preset').value = 0;
      await runMatch();
    };
    $('btnRun').onclick = runMatch;
    $('btnBench').onclick = runBenchmark;
    $('btnWrinkle').onclick = runWrinkleExperiment;
    $('showGt').onchange = () => { if (state.result && state.result.matches.length && !state.customScene) drawOverlay(null, state.result.matches, false); };
    $('wrinkleAmp').oninput = () => $('ampVal').textContent = $('wrinkleAmp').value;
    await loadPreset();
  }

  window.__app = { state, runMatch, runWrinkleExperiment, runBenchmark };
  init().catch(e => { console.error(e); log('初始化失败：' + e.message); $('badgeBackend').textContent = '初始化失败'; });
})();
