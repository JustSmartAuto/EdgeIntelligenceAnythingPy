'use strict';
const path = require('path');
const fs = require('fs');
const tf = require('@tensorflow/tfjs');
const YOLO26 = require(path.join(__dirname, '..', 'index.js'));
(async () => {
  await tf.setBackend('cpu'); await tf.ready();
  const text = fs.readFileSync(path.join(__dirname,'..','configs','yolo26.yaml'),'utf8');
  for (const e2e of [true, false]) {
    const cfg = YOLO26.yaml.parseYaml(text);
    cfg.end2end = e2e;
    const model = YOLO26.model.buildModel(cfg, 3, 'n');
    const s = model.summary();
    console.log('==== end2end=', e2e, 'total=', s.totalParams.toLocaleString());
    s.layers.forEach(l => console.log(String(l.i).padStart(2), String(l.params).padStart(9), l.type));
    model.dispose();
  }
})();
