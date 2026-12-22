// 推理入口：文本 / 语音 / 图像 -> 文本 + 8 层 Mimi code
// 用法：
//   node predict.js --model outputs/demo --prompt "介绍一下你自己"
//   node predict.js --model outputs/demo --prompt "请描述这张图片" --vision-emb data/img.json

const fs = require('fs');
const path = require('path');
const { makeConfig } = require('./config');
const { tf } = require('./src/ops');
const { Tokenizer } = require('./src/tokenizer');
const { buildVariables, loadWeights } = require('./src/weights');
const { MiniMindOmni } = require('./src/model');
const { streamGenerate } = require('./src/generate');
const { parseArgs, initBackend, findManifest, DEFAULT_TOKENIZER_DIR, log } = require('./src/common');

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function toEmbTensor(file) {
  if (!file) return null;
  const data = readJson(file);
  const rows = Array.isArray(data[0]) ? data : [data];
  const dim = rows[0].length;
  const flat = new Float32Array(rows.length * dim);
  rows.forEach((r, i) => flat.set(r, i * dim));
  return tf.tensor2d(flat, [rows.length, dim], 'float32');
}

function refCodesFromFile(file, C) {
  if (!file) return null;
  const data = readJson(file);
  if (Array.isArray(data[0])) return data; // [C][R]
  const layers = Array.from({ length: C }, () => []);
  for (let i = 0; i + C - 1 < data.length; i += C) for (let c = 0; c < C; c++) layers[c].push(data[i + c]);
  return layers;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const backend = await initBackend(args.backend || 'cpu');
  const modelDir = args.model || findManifest('models');
  if (!modelDir) throw new Error('未找到模型，请先运行 node train.js 或指定 --model');
  const { manifest, config, tensors } = loadWeights(modelDir, args.prefix || 'model');
  const cfg = makeConfig({ overrides: config });
  const params = buildVariables(cfg, tensors);
  const model = new MiniMindOmni(cfg, params);
  model.cacheWeights = true;

  const tokenizerDir = args.tokenizer || (fs.existsSync(path.join(modelDir, 'tokenizer.json')) ? modelDir : DEFAULT_TOKENIZER_DIR);
  const tokenizer = Tokenizer.load(tokenizerDir);
  cfg.think_end_ids = tokenizer.labelAnchors().thinkEndIds;

  const prompt = args.prompt || (args['prompt-file'] ? fs.readFileSync(args['prompt-file'], 'utf8').trim() : '介绍一下你自己');
  const messages = [];
  if (args.system) messages.push({ role: 'system', content: args.system });
  messages.push({ role: 'user', content: prompt });
  let text = tokenizer.applyChatTemplate(messages, { addGenerationPrompt: true, openThinking: !!args['open-thinking'] });

  const spkEmb = args.spk ? tf.tensor2d([readJson(args.spk)], [1, cfg.spk_emb_size], 'float32') : null;
  const audioEmb = toEmbTensor(args['audio-emb']);
  const visionEmb = toEmbTensor(args['vision-emb']);
  const refCodes = refCodesFromFile(args['ref-codes'], cfg.num_codebooks || 8);
  if (audioEmb) text = text.replace('<audio>', '');
  if (visionEmb) text = text.split('<image>').join(cfg.image_special_token.repeat(cfg.image_token_len));

  const promptIds = tokenizer.encode(text);
  log(`[predict] backend=${backend} model=${modelDir} tokens=${promptIds.length} 参数=${manifest.entries.length} 张量`);
  log(`[prompt] ${prompt}`);

  const gen = streamGenerate(model, cfg, {
    promptIds,
    maxNewTokens: args['max-new-tokens'] || 256,
    temperature: args.temperature ?? 0.7,
    topP: args['top-p'] ?? 0.85,
    repetitionPenalty: args.rp ?? 1.0,
    openThinking: !!args['open-thinking'],
    greedy: !!args.greedy,
    spkEmb,
    refCodes,
    audioEmb,
    visionEmb,
    returnAudioCodes: true,
    rngSeed: args.seed || 2024
  });

  let printed = 0;
  let audioFrames = [];
  const outputIds = [];
  for (const step of gen) {
    if (step.ids) {
      const full = tokenizer.decode(step.ids, { skipSpecialTokens: true });
      if (full.length > printed) {
        process.stdout.write(full.slice(printed));
        printed = full.length;
      }
      outputIds.splice(0, outputIds.length, ...step.ids);
    }
    if (step.audioFrame) audioFrames.push(step.audioFrame);
  }
  process.stdout.write('\n');
  log(`[predict] 文本 token=${outputIds.length}，音频帧=${audioFrames.length}`);

  if (args['save-audio']) {
    fs.writeFileSync(args['save-audio'], JSON.stringify({ frames: audioFrames, textIds: outputIds }, null, 2));
    log(`[predict] 音频 code 已写入 ${args['save-audio']}（外部 Mimi 解码器可将其还原为 24kHz 波形）`);
  }
  if (args.json) {
    log(JSON.stringify({ textIds: outputIds, audioFrames }));
  }

  if (spkEmb) spkEmb.dispose();
  if (audioEmb) audioEmb.dispose();
  if (visionEmb) visionEmb.dispose();
  model.dispose();
}

main().catch((e) => {
  console.error('[predict] 失败:', e);
  process.exitCode = 1;
});
