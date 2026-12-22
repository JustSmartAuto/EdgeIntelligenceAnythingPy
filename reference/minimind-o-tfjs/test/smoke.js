#!/usr/bin/env node
// 端到端冒烟：纯 JS，无需 Python。
//   1) 小模型随机初始化 + 若干步 SFT（文本/音频双损失）
//   2) 权重存取往返（保存 -> 重新加载 -> logits 一致）
//   3) 流式生成（文本 + 8 层音频 code）
//   4) 张量泄漏检查
// 用法：node test/smoke.js [--seq-len 20] [--steps 3]

const os = require('os');
const fs = require('fs');
const path = require('path');
const { makeConfig } = require('../config');
const { tf, makeRng } = require('../src/ops');
const { Tokenizer } = require('../src/tokenizer');
const { buildSample, builtinConversations, collate } = require('../src/data');
const { buildVariables, loadWeights, saveWeights } = require('../src/weights');
const { MiniMindOmni } = require('../src/model');
const { AdamW, trainStep, getLr } = require('../src/trainer');
const { streamGenerate } = require('../src/generate');
const { parseArgs, initBackend, formatParams, copyTokenizer } = require('../src/common');

function log(...a) {
  console.log(...a);
}

function maxAbsDiff(a, b) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function lastLogits(model, cfg, textIds, audioIds, spk) {
  const T = textIds.length;
  const C = cfg.num_codebooks || 8;
  const audioFlat = new Int32Array(C * T);
  audioFlat.set(audioIds, 0);
  const tIds = tf.tensor2d([Array.from(textIds)], [1, T], 'int32');
  const aIds = tf.tensor3d(audioFlat, [1, C, T], 'int32');
  const sIds = tf.tensor2d([Array.from(spk)], [1, spk.length], 'float32');
  const out = model.forward({ textIds: tIds, audioIds: aIds, spkEmb: sIds, useCache: false });
  const S = out.textLogits.shape[1];
  const v = Array.from(out.textLogits.slice([0, S - 1, 0], [1, 1, cfg.vocab_size]).reshape([cfg.vocab_size]).dataSync());
  out.textLogits.dispose();
  out.audioLogits.forEach((t) => t.dispose());
  out.auxLoss.dispose();
  tIds.dispose();
  aIds.dispose();
  sIds.dispose();
  return v;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const backend = await initBackend(args.backend || 'auto');
  const seqLen = args['seq-len'] || 32;
  const steps = args.steps || 3;
  const cfg = makeConfig({ preset: 'tiny', overrides: { max_seq_len: seqLen, scheduled_sampling: 0 } });
  cfg.add_system_ratio = 0; // 冒烟样本短，关掉随机 system prompt 注入以保证音频目标落在窗口内
  log(`[smoke] backend=${backend} seq_len=${seqLen}`);

  const tokenizer = Tokenizer.load(path.resolve(__dirname, '..', '..', 'minimind-o-master', 'model'));
  const anchors = tokenizer.labelAnchors();
  cfg.think_end_ids = anchors.thinkEndIds;

  // 短对话 + 3 帧音频：确保在短序列内也能覆盖音频目标
  const makeRecord = (i) => ({
    messages: [
      { role: 'user', content: i === 0 ? 'hi' : 'hello' },
      { role: 'assistant', content: i === 0 ? 'ok' : 'fine' }
    ],
    audio_codes: Array.from({ length: 24 }, (_, k) => (i * 17 + k * 13) % 2048),
    spk_emb: Array.from({ length: cfg.spk_emb_size }, (_, k) => Math.sin(k + i) * 0.1)
  });
  const records = [makeRecord(0), makeRecord(1)];
  const samples = records.map((r, i) =>
    buildSample(r, tokenizer, cfg, { maxLength: seqLen, anchors, rng: makeRng(7 + i), scheduledSampling: 0 })
  );
  const withAudio = samples.filter((s) => s.audioLabels.some((v) => v !== -100)).length;
  log(`[smoke] 样本=${samples.length}，含音频目标 ${withAudio}`);
  if (withAudio === 0) throw new Error('内置样本没有音频目标，检查 buildSample');

  const params = buildVariables(cfg, null, 42);
  const model = new MiniMindOmni(cfg, params);
  log(`[smoke] 参数=${formatParams(params)}`);

  // ===== 1. 训练 =====
  const batch = collate(samples);
  const optimizer = new AdamW(cfg, params, { lr: 5e-4 });
  const losses = [];
  for (let i = 0; i < steps; i++) {
    const t0 = Date.now();
    optimizer.setLr(getLr(i, steps, cfg.learning_rate));
    const stats = trainStep(model, cfg, batch, optimizer, cfg.grad_clip);
    losses.push(stats.loss);
    log(
      `[train] step ${i + 1}/${steps} loss=${stats.loss.toFixed(3)} text=${stats.text.toFixed(3)} ` +
        `audio=${stats.audio.toFixed(3)} |g|=${stats.gradNorm.toFixed(2)} (${((Date.now() - t0) / 1000).toFixed(1)}s)`
    );
    for (const k of ['loss', 'text', 'audio', 'aux', 'gradNorm']) {
      if (!Number.isFinite(stats[k])) throw new Error(`第 ${i + 1} 步 ${k} 非有限值: ${stats[k]}`);
    }
  }
  const decreasing = losses[losses.length - 1] < losses[0];
  log(`[train] 损失 ${losses[0].toFixed(3)} -> ${losses[losses.length - 1].toFixed(3)}（${decreasing ? '下降' : '未下降（小步数下可接受）'}）`);

  // ===== 2. 权重存取往返 =====
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'minimind-o-tfjs-'));
  await saveWeights(tmpDir, 'model', cfg, params);
  copyTokenizer(path.resolve(__dirname, '..', '..', 'minimind-o-master', 'model'), tmpDir);
  const s0 = samples[0];
  const refLogits = lastLogits(model, cfg, s0.textIds, s0.audioIds.subarray(0, s0.seqLen), s0.spkEmb);

  const reloaded = loadWeights(tmpDir, 'model');
  const params2 = buildVariables(makeConfig({ overrides: { ...reloaded.config, max_seq_len: seqLen } }), reloaded.tensors);
  const model2 = new MiniMindOmni(makeConfig({ overrides: { ...reloaded.config, max_seq_len: seqLen } }), params2);
  const newLogits = lastLogits(model2, cfg, s0.textIds, s0.audioIds.subarray(0, s0.seqLen), s0.spkEmb);
  const diff = maxAbsDiff(refLogits, newLogits);
  log(`[save/load] 往返 logits max|Δ| = ${diff.toExponential(2)}`);
  if (!(diff < 1e-5)) throw new Error(`权重往返误差过大: ${diff}`);

  // ===== 3. 流式生成 =====
  const prompt = tokenizer.applyChatTemplate([{ role: 'user', content: '你好' }], { addGenerationPrompt: true, openThinking: false });
  const promptIds = tokenizer.encode(prompt);
  model.cacheWeights = true;
  const gen = streamGenerate(model, cfg, {
    promptIds,
    maxNewTokens: args['max-new'] || 8,
    temperature: 1.0,
    topP: 1.0,
    greedy: true,
    spkEmb: tf.tensor2d([Array.from(s0.spkEmb)], [1, cfg.spk_emb_size], 'float32'),
    returnAudioCodes: true,
    rngSeed: 1
  });
  let textIds = [];
  const frames = [];
  let stepCount = 0;
  for (const st of gen) {
    stepCount += 1;
    if (st.ids) textIds = st.ids;
    if (st.audioFrame) {
      if (st.audioFrame.length !== (cfg.num_codebooks || 8)) throw new Error('音频帧长度不等于 codebook 数');
      frames.push(st.audioFrame);
    }
  }
  log(`[generate] 步数=${stepCount} 文本=${textIds.length} token 音频帧=${frames.length}`);
  log(`[generate] 文本: ${JSON.stringify(tokenizer.decode(textIds, { skipSpecialTokens: true }))}`);
  if (stepCount === 0) throw new Error('生成器没有产出任何 step');
  if (textIds.length !== stepCount) throw new Error('文本 token 数与生成步数不一致');

  // ===== 4. 张量泄漏（只围绕重复前向，排除新建模型带来的变量）=====
  const before = tf.memory().numTensors;
  for (let i = 0; i < 3; i++) {
    lastLogits(model, cfg, s0.textIds, s0.audioIds.subarray(0, s0.seqLen), s0.spkEmb);
  }
  const after = tf.memory().numTensors;
  log(`[memory] 重复前向张量数 ${before} -> ${after}（增量 ${after - before}）`);
  if (after - before > 30) throw new Error(`疑似张量泄漏: +${after - before}`);

  fs.rmSync(tmpDir, { recursive: true, force: true });
  model.dispose();
  model2.dispose();
  for (const v of params.values()) v.dispose();
  for (const v of params2.values()) v.dispose();
  optimizer.dispose();
  log('\n[smoke] 全部通过');
}

main().catch((e) => {
  console.error('[smoke] 失败:', e);
  process.exitCode = 1;
});
