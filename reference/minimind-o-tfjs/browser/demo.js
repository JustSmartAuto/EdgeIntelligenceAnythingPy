/* MiniMind-O 浏览器推理 Demo（依赖 window.MiniMindO 与全局 tf） */
(function () {
  const $ = (id) => document.getElementById(id);
  const state = {
    tokenizer: null,
    model: null,
    cfg: null,
    params: null,
    running: false,
    abort: false
  };

  function setStatus(text, cls) {
    const el = $('status');
    el.textContent = text;
    el.className = `status${cls ? ' ' + cls : ''}`;
  }

  async function pickBackend() {
    const wanted = $('backend').value;
    const candidates = [wanted, 'webgl', 'cpu'];
    for (const name of candidates) {
      try {
        await tf.setBackend(name);
        await tf.ready();
        $('infoBackend').textContent = tf.getBackend();
        return tf.getBackend();
      } catch (e) {
        /* 继续尝试下一个后端 */
      }
    }
    $('infoBackend').textContent = 'cpu（回退）';
    return tf.getBackend();
  }

  async function fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url} -> HTTP ${res.status}`);
    return res.json();
  }

  async function loadModel() {
    const dir = $('modelDir').value.replace(/\/$/, '');
    setStatus('加载中…');
    $('loadBtn').disabled = true;
    try {
      await pickBackend();
      const [tokJson, tokCfg, manifest] = await Promise.all([
        fetchJson(`${dir}/tokenizer.json`),
        fetchJson(`${dir}/tokenizer_config.json`).catch(() => null),
        fetchJson(`${dir}/model.manifest.json`)
      ]);
      const bin = await fetch(`${dir}/model.bin`);
      if (!bin.ok) throw new Error(`model.bin -> HTTP ${bin.status}`);
      const buffer = await bin.arrayBuffer();

      const M = window.MiniMindO;
      state.tokenizer = M.Tokenizer.fromJSON(tokJson, tokCfg);
      const cfg = M.makeConfig({ overrides: manifest.config || {} });
      if (tokCfg) cfg.think_end_ids = state.tokenizer.labelAnchors().thinkEndIds;
      const tensors = M.parseWeights(manifest, buffer);
      const params = M.buildVariables(cfg, tensors);
      for (const t of tensors.values()) t.dispose();
      state.cfg = cfg;
      state.params = params;
      state.model = new M.MiniMindOmni(cfg, params);
      state.model.cacheWeights = true;

      const count = Array.from(params.values()).reduce((a, t) => a + t.size, 0);
      $('infoParams').textContent = `${(count / 1e6).toFixed(2)}M`;
      $('infoConfig').textContent = `h=${cfg.hidden_size} · L=${cfg.num_hidden_layers} · talker=${cfg.num_talker_hidden_layers}层 · MoE=${cfg.use_moe ? 'on' : 'off'}`;
      setStatus(`模型就绪（${manifest.entries.length} 个张量）`, 'ok');
      $('genBtn').disabled = false;
    } catch (e) {
      console.error(e);
      setStatus(`加载失败：${e.message}`, 'err');
      $('genBtn').disabled = true;
    } finally {
      $('loadBtn').disabled = false;
    }
  }

  function resetAudioGrid() {
    $('audioGrid').innerHTML = '';
  }

  function renderAudioGrid(codes, stops) {
    const grid = $('audioGrid');
    const cols = codes[0].length;
    let html = '';
    for (let c = 0; c < codes.length; c++) {
      html += `<div class="code-row"><span class="idx">c${c}</span>`;
      for (let i = 0; i < cols; i++) {
        const v = codes[c][i];
        const cls = stops[c] !== null && i >= stops[c] ? 'cell stop' : v >= 2048 ? 'cell pad' : 'cell';
        const label = v >= 2048 ? '·' : String(v % 1000).padStart(3, '0');
        html += `<span class="${cls}" title="code ${v}">${label}</span>`;
      }
      html += '</div>';
    }
    grid.innerHTML = html;
  }

  async function generate() {
    if (!state.model || state.running) return;
    state.running = true;
    state.abort = false;
    $('genBtn').disabled = true;
    $('stopBtn').disabled = false;
    $('output').textContent = '';
    $('meta').textContent = '';
    resetAudioGrid();
    setStatus('生成中…');

    const M = window.MiniMindO;
    const cfg = state.cfg;
    const C = cfg.num_codebooks || 8;
    const messages = [];
    const sys = $('system').value.trim();
    if (sys) messages.push({ role: 'system', content: sys });
    messages.push({ role: 'user', content: $('prompt').value });
    const text = state.tokenizer.applyChatTemplate(messages, {
      addGenerationPrompt: true,
      openThinking: $('openThinking').checked
    });
    const promptIds = state.tokenizer.encode(text);

    const codes = Array.from({ length: C }, () => []);
    const stops = new Array(C).fill(null);
    const t0 = performance.now();
    let lastRender = 0;
    let textTokens = 0;

    try {
      const gen = M.streamGenerate(state.model, cfg, {
        promptIds,
        maxNewTokens: Number($('maxNew').value) || 64,
        temperature: Number($('temperature').value) || 0.7,
        topP: Number($('topP').value) || 0.85,
        repetitionPenalty: Number($('rp').value) || 1.0,
        openThinking: $('openThinking').checked,
        greedy: $('greedy').checked,
        returnAudioCodes: true,
        rngSeed: Date.now() % 100000
      });

      for (const step of gen) {
        if (state.abort) break;
        if (step.ids) {
          textTokens = step.ids.length;
          $('output').textContent = state.tokenizer.decode(step.ids, { skipSpecialTokens: true });
        }
        if (step.audioFrame) {
          const frameIdx = codes[0].length;
          for (let c = 0; c < C; c++) codes[c].push(step.audioFrame[c]);
          for (let c = 0; c < C; c++) if (stops[c] === null && step.audioFrame[c] >= 2048) stops[c] = frameIdx;
        }
        const now = performance.now();
        if (now - lastRender > 120) {
          renderAudioGrid(codes, stops);
          lastRender = now;
          await new Promise((r) => requestAnimationFrame(r));
        }
      }
      renderAudioGrid(codes, stops);
      const frames = codes[0].filter((v) => v < 2048).length;
      const ms = performance.now() - t0;
      $('meta').textContent = `文本 ${textTokens} token · 音频帧 ${frames} · 耗时 ${(ms / 1000).toFixed(2)}s · ${(textTokens / Math.max(ms / 1000, 1e-3)).toFixed(1)} tok/s`;
      setStatus(state.abort ? '已停止' : '完成', state.abort ? '' : 'ok');
    } catch (e) {
      console.error(e);
      setStatus(`生成失败：${e.message}`, 'err');
    } finally {
      state.running = false;
      $('genBtn').disabled = false;
      $('stopBtn').disabled = true;
    }
  }

  $('loadBtn').addEventListener('click', loadModel);
  $('genBtn').addEventListener('click', generate);
  $('stopBtn').addEventListener('click', () => {
    state.abort = true;
  });
  $('backend').addEventListener('change', async () => {
    await pickBackend();
  });

  setStatus('请点击「加载模型」');
})();
