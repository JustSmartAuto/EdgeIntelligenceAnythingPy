'use strict';
const path = require('path');
const fs = require('fs');
const tf = require('@tensorflow/tfjs');
const YOLO26 = require(path.join(__dirname, '..', 'index.js'));
function walk(mod, name, depth) {
  const pad = '  '.repeat(depth);
  const own = (mod._params || []).reduce((s, p) => s + p.size, 0);
  console.log(`${pad}${name} [${mod.constructor.name}] own=${own} total=${mod.numParams()} subs=${(mod._subs||[]).length}`);
  for (const s of (mod._subs || [])) walk(s, '', depth + 1);
}
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const text = fs.readFileSync(path.join(__dirname,'..','configs','yolo26.yaml'),'utf8');
  const cfg = YOLO26.yaml.parseYaml(text);
  const model = YOLO26.model.buildModel(cfg, 3, 'n');
  console.log('total', model.numParams().toLocaleString());
  for (const i of [6, 8]) {
    console.log('\n##### my layer', i, '#####');
    walk(model.layers[i].module, 'root', 0);
  }
  model.dispose();
})();
