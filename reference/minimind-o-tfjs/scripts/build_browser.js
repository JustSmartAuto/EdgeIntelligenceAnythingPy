#!/usr/bin/env node
// 把 Node 侧的 CommonJS 模块打成一个浏览器可用的 IIFE 包（无需打包器）。
// 用法：node scripts/build_browser.js
// 产物：browser/minimind-o.js，暴露 window.MiniMindO

const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'browser', 'minimind-o.js');

// 浏览器侧只需要：配置、算子、权重解析、模型、分词器、生成
const MODULES = [
  ['config', 'config.js'],
  ['ops', 'src/ops.js'],
  ['weights', 'src/weights.js'],
  ['model', 'src/model.js'],
  ['tokenizer', 'src/tokenizer.js'],
  ['generate', 'src/generate.js']
];

const EXPORTS = ['config', 'ops', 'weights', 'model', 'tokenizer', 'generate'];

function rewrite(src) {
  return src
    .replace(/require\('\.\/([^']+)'\)/g, "require('$1')")
    .replace(/require\('\.\.\/([^']+)'\)/g, "require('$1')");
}

function main() {
  const parts = [];
  parts.push('/* MiniMind-O TF.js 浏览器包（由 scripts/build_browser.js 生成，请勿手改） */');
  parts.push('(function (global) {');
  parts.push("  'use strict';");
  parts.push('  const __modules = {};');
  parts.push('  const __cache = {};');
  parts.push('  function __require(name) {');
  parts.push("    if (name === '@tensorflow/tfjs') return global.tf;");
  parts.push('    if (__cache[name]) return __cache[name].exports;');
  parts.push('    const m = { exports: {} };');
  parts.push('    __cache[name] = m;');
  parts.push('    __modules[name](m, m.exports, __require);');
  parts.push('    return m.exports;');
  parts.push('  }');
  for (const [key, file] of MODULES) {
    const src = rewrite(fs.readFileSync(path.join(ROOT, file), 'utf8'));
    parts.push(`  __modules['${key}'] = function (module, exports, require) {`);
    parts.push(src);
    parts.push('  };');
  }
  parts.push('  const __api = {};');
  for (const key of EXPORTS) {
    parts.push(`  Object.assign(__api, __require('${key}'));`);
  }
  parts.push('  global.MiniMindO = __api;');
  parts.push("})(typeof window !== 'undefined' ? window : globalThis);");
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, parts.join('\n'));
  const kb = (fs.statSync(OUT).size / 1024).toFixed(1);
  console.log(`[build_browser] 生成 ${path.relative(ROOT, OUT)}（${kb} KiB，${MODULES.length} 个模块）`);
}

main();
