(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const LM = window.LocalMeshTFJS;
  const COLORS = ['#18dcff', '#5af08f', '#ffb445', '#ea78ff', '#ff6b7a', '#8ea8ff'];
  const state = { manifest: null, tplImg: null, maskImg: null, tplTensor: null, maskTensor: null, sceneImage: null, customScene: null, workScene: null, baseWork: null, workSize: null, result: null, selected: 0, lastWrinkle: null };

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

  function drawTemplatePreview() {
    const c = $('tplCanvas'); c.width = 349; c.height = 609;
    const ctx = c.getContext('2d'); ctx.drawImage(state.tplImg, 0, 0, 349, 609);
    ctx.strokeStyle = 'rgba(24,220,255,0.7)'; ctx.lineWidth = 1.5;
    for (let i = 1; i < 4; i++) { ctx.beginPath(); ctx.moveTo(i * 349 / 4, 0); ctx.lineTo(i * 349 / 4, 609); ctx.stroke(); ctx.beginPath(); ctx.moveTo(0, i * 609 / 4); ctx.lineTo(349, i * 609 / 4); ctx.stroke(); }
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
    void m;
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
