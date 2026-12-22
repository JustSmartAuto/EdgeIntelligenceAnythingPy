#!/usr/bin/env node
// 分词对齐：JS ByteLevel BPE vs HuggingFace tokenizers
// 需要 Python 侧安装 tokenizers（pip install tokenizers==0.20.3），否则自动跳过。
// 用法：node test/tokenizer-parity.js [--tokenizer ../minimind-o-master/model]

const path = require('path');
const { execFileSync } = require('child_process');
const { Tokenizer } = require('../src/tokenizer');
const { parseArgs, DEFAULT_TOKENIZER_DIR } = require('../src/common');

function main() {
  const args = parseArgs(process.argv.slice(2));
  const dir = args.tokenizer || DEFAULT_TOKENIZER_DIR;
  const tokenizerPath = path.join(dir, 'tokenizer.json');

  let ref;
  try {
    const out = execFileSync('python', [path.join(__dirname, '..', 'scripts', 'dump_tokenizer_ref.py'), '--tokenizer', tokenizerPath], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe']
    });
    ref = JSON.parse(out);
  } catch (e) {
    console.log('[tokenizer] 跳过：未找到可用的 Python tokenizers（pip install tokenizers==0.20.3）');
    return;
  }

  const tk = Tokenizer.load(dir);
  let failed = 0;
  console.log('文本                                                 JS id 数  HF id 数  结果');
  for (let i = 0; i < ref.texts.length; i++) {
    const jsIds = tk.encode(ref.texts[i]);
    const hfIds = ref.ids[i];
    const same = jsIds.length === hfIds.length && jsIds.every((v, k) => v === hfIds[k]);
    if (!same) failed += 1;
    const shown = ref.texts[i].length > 42 ? `${ref.texts[i].slice(0, 40)}…` : ref.texts[i];
    console.log(`${JSON.stringify(shown).padEnd(46)} ${String(jsIds.length).padStart(6)} ${String(hfIds.length).padStart(8)}  ${same ? 'PASS' : 'FAIL'}`);
    if (!same) {
      console.log(`  JS: ${JSON.stringify(jsIds)}`);
      console.log(`  HF: ${JSON.stringify(hfIds)}`);
    }
  }
  console.log(`\n通过 ${ref.texts.length - failed}/${ref.texts.length}`);
  process.exitCode = failed === 0 ? 0 : 1;
}

main();
