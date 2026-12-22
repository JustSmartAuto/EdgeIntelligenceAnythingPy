// 训练入口：MiniMind-O 的 SFT 链路（文本 + 8 层音频）
// 用法：
//   node train.js --builtin --preset tiny --epochs 2 --out outputs/demo
//   node train.js --data data/sft_omni.jsonl --hidden-size 768 --layers 8 --epochs 15

const fs = require('fs');
const path = require('path');
const { makeConfig } = require('./config');
const { tf, makeRng } = require('./src/ops');
const { Tokenizer } = require('./src/tokenizer');
const { buildSample, loadJsonl, builtinConversations, collate } = require('./src/data');
const { buildVariables, loadWeights, saveWeights, paramSpecs } = require('./src/weights');
const { MiniMindOmni } = require('./src/model');
const { AdamW, trainStep, makeBatches, getLr } = require('./src/trainer');
const { parseArgs, initBackend, ensureDir, formatParams, copyTokenizer, DEFAULT_TOKENIZER_DIR, log } = require('./src/common');

async function main() {
  const t0 = Date.now();
  const args = parseArgs(process.argv.slice(2));
  const backend = await initBackend(args.backend || 'cpu');
  log(`[train] backend=${backend}`);

  const cfg = makeConfig({
    preset: args.preset || (args.tiny ? 'tiny' : 'default'),
    overrides: Object.fromEntries(
      [
        ['hidden_size', args['hidden-size']],
        ['num_hidden_layers', args.layers],
        ['num_talker_hidden_layers', args['talker-layers']],
        ['max_seq_len', args['seq-len']],
        ['use_moe', args['use-moe'] === undefined ? undefined : !!args['use-moe']],
        ['vocab_size', args['vocab-size']],
        ['audio_vocab_size', args['audio-vocab']],
        ['image_token_len', args['image-token-len']],
        ['learning_rate', args.lr],
        ['epochs', args.epochs],
        ['batch_size', args['batch-size']],
        ['grad_clip', args['grad-clip']],
        ['max_position_embeddings', args['max-pos']]
      ].filter(([, v]) => v !== undefined)
    )
  });
  const tokenizerDir = args.tokenizer || DEFAULT_TOKENIZER_DIR;
  const tokenizer = Tokenizer.load(tokenizerDir);
  const anchors = tokenizer.labelAnchors();
  cfg.think_end_ids = anchors.thinkEndIds;

  // ===== 数据 =====
  const records = args.data ? loadJsonl(args.data) : builtinConversations();
  const seed = args.seed || 42;
  const samples = records.map((r, i) =>
    buildSample(r, tokenizer, cfg, {
      maxLength: cfg.max_seq_len,
      anchors,
      rng: makeRng(seed + i),
      scheduledSampling: args['no-scheduled-sampling'] ? 0 : cfg.scheduled_sampling
    })
  );
  const withAudio = samples.filter((s) => s.audioLabels.some((v) => v !== -100)).length;
  log(`[train] 样本=${samples.length}（含音频目标 ${withAudio}） seq_len=${cfg.max_seq_len} 来源=${args.data || '内置示例'}`);

  // ===== 模型 =====
  const outDir = args.out || path.join('outputs', `run-${Date.now()}`);
  ensureDir(outDir);
  let params;
  if (args.init) {
    const { tensors, config: initCfg } = loadWeights(args.init);
    log(`[train] 载入初始权重 ${args.init}（hidden=${initCfg.hidden_size}, layers=${initCfg.num_hidden_layers}）`);
    params = buildVariables(cfg, tensors);
  } else {
    params = buildVariables(cfg, null, seed);
  }
  const model = new MiniMindOmni(cfg, params);
  log(`[train] 参数=${formatParams(params)}（${paramSpecs(cfg).length} 张量）`);

  const optimizer = new AdamW(cfg, params, {
    lr: cfg.learning_rate,
    weightDecay: args['weight-decay'] ?? cfg.weight_decay,
    mode: args.mode || 'all',
    freezeBackbone: args['freeze-backbone'] || 'none'
  });

  // ===== 断点续训 =====
  let startEpoch = 0;
  let startStep = 0;
  if (args.resume) {
    const ck = loadWeights(outDir, 'model');
    for (const [name, t] of ck.tensors) {
      const v = params.get(name);
      if (v) v.assign(t);
      t.dispose();
    }
    if (await optimizer.load(outDir)) {
      const metaPath = path.join(outDir, 'train_state.json');
      if (fs.existsSync(metaPath)) {
        const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
        startEpoch = meta.epoch || 0;
        startStep = meta.step || 0;
      }
    }
    log(`[train] 断点续训：epoch=${startEpoch} step=${startStep}`);
  }

  // ===== 轮次循环 =====
  const epochs = args.epochs || cfg.epochs;
  const batchSize = args['batch-size'] || cfg.batch_size;
  const saveInterval = args['save-interval'] || cfg.save_interval;
  const gradClip = args['grad-clip'] ?? cfg.grad_clip;
  const maxSteps = args['max-steps'] || Infinity;

  let globalStep = 0;
  const batchesPerEpoch = Math.max(1, Math.ceil(samples.length / batchSize));
  const totalSteps = Math.max(1, epochs * batchesPerEpoch) * (cfg.accumulation_steps || 1);
  const history = [];
  let stop = false;

  for (let epoch = startEpoch; epoch < epochs && !stop; epoch++) {
    const rng = makeRng(seed + epoch);
    const batches = makeBatches(samples, batchSize, rng, collate);
    const epochStart = Date.now();
    for (let bi = startEpoch === epoch ? startStep : 0; bi < batches.length; bi++) {
      const lr = getLr(epoch * batchesPerEpoch + bi, totalSteps, cfg.learning_rate);
      optimizer.setLr(lr);
      const stats = trainStep(model, cfg, batches[bi], optimizer, gradClip);
      globalStep += 1;
      history.push({ step: globalStep, epoch, lr, ...stats });
      if (globalStep % (args['log-interval'] || cfg.log_interval) === 0 || bi === 0) {
        log(
          `Epoch:[${epoch + 1}/${epochs}](${bi + 1}/${batches.length}) loss: ${stats.loss.toFixed(4)} ` +
            `text: ${stats.text.toFixed(4)} audio: ${stats.audio.toFixed(4)} aux: ${stats.aux.toFixed(5)} ` +
            `lr: ${lr.toExponential(2)} |g|: ${stats.gradNorm.toFixed(2)}`
        );
      }
      if (globalStep % saveInterval === 0) {
        await saveWeights(outDir, 'model', cfg, params, { step: globalStep, epoch });
        await optimizer.save(outDir, 'optimizer', cfg);
        fs.writeFileSync(
          path.join(outDir, 'train_state.json'),
          JSON.stringify({ epoch, step: bi + 1, globalStep, updatedAt: new Date().toISOString() }, null, 2)
        );
        log(`[train] 已保存检查点 -> ${outDir}（step ${globalStep}）`);
      }
      if (globalStep >= maxSteps) {
        stop = true;
        break;
      }
    }
    log(`[train] epoch ${epoch + 1} 用时 ${((Date.now() - epochStart) / 1000).toFixed(1)}s`);
    startStep = 0;
  }

  // ===== 收尾保存 =====
  await saveWeights(outDir, 'model', cfg, params, { step: globalStep, epoch: epochs });
  await optimizer.save(outDir, 'optimizer', cfg);
  copyTokenizer(tokenizerDir, outDir);
  fs.writeFileSync(
    path.join(outDir, 'train_config.json'),
    JSON.stringify(
      {
        config: cfg,
        train: { epochs, batchSize, globalStep, lr: cfg.learning_rate, gradClip, samples: samples.length },
        history: history.slice(-500),
        finishedAt: new Date().toISOString()
      },
      null,
      2
    )
  );
  fs.writeFileSync(path.join(outDir, 'train_state.json'), JSON.stringify({ epoch: epochs, step: 0, globalStep }, null, 2));
  log(`[train] 完成，模型已保存到 ${outDir}，总耗时 ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  optimizer.dispose();
  model.dispose();
}

main().catch((e) => {
  console.error('[train] 失败:', e);
  process.exitCode = 1;
});
