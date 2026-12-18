// MVTec AD 目录扫描（Node only），对齐 src/patchcore/datasets/mvtec.py 的取数顺序
//   <root>/<class>/train/good/*.png
//   <root>/<class>/test/<defect>/*.png
//   <root>/<class>/ground_truth/<defect>/<name>_mask.png
(function (global) {
'use strict';
const PC = global.PatchCore || (global.PatchCore = {});
const isNode = typeof window === 'undefined' && typeof require !== 'undefined';
if (!isNode) {
  PC.dataset = null;
} else {
  const fs = require('fs');
  const path = require('path');

  function listPNG(dir) {
    if (!fs.existsSync(dir)) return [];
    return fs.readdirSync(dir)
      .filter((f) => /\.(png|jpg|jpeg)$/i.test(f))
      .sort()
      .map((f) => path.join(dir, f));
  }

  function listDirs(dir) {
    if (!fs.existsSync(dir)) return [];
    return fs.readdirSync(dir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name)
      .sort();
  }

  function scan(root, classname) {
    const base = path.join(root, classname);
    if (!fs.existsSync(base)) throw new Error(`找不到数据集类别目录: ${base}`);
    const train = listPNG(path.join(base, 'train', 'good'));
    const test = [];
    for (const defect of listDirs(path.join(base, 'test'))) {
      const files = listPNG(path.join(base, 'test', defect));
      for (const file of files) {
        const maskName = path.basename(file).replace(/\.(png|jpg|jpeg)$/i, '_mask.png');
        const maskPath = path.join(base, 'ground_truth', defect, maskName);
        test.push({
          path: file,
          defect,
          label: defect === 'good' ? 0 : 1,
          maskPath: defect !== 'good' && fs.existsSync(maskPath) ? maskPath : null,
        });
      }
    }
    return { classname, train, test };
  }

  function classes(root) {
    return listDirs(root);
  }

  PC.dataset = { scan, classes, listPNG };
}
})(typeof window !== 'undefined' ? window : globalThis);
