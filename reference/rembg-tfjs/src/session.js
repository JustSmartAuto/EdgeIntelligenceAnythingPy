/**
 * 会话层：复刻 rembg 的 U2netSession.predict + bg.remove 的组合方式。
 */

const { GraphModel } = require('./graph');
const { preprocess } = require('./preprocess');
const { maskFromPrediction } = require('./postprocess');
const {
  postProcessMask,
  naiveCutout,
  putAlphaCutout,
  applyBackgroundColor,
} = require('./cutout');

/** 从内存中的三段数据构建模型。 */
function createModel(graph, manifest, weights, tfModule) {
  return new GraphModel(graph, manifest, weights, tfModule);
}

/** Node 环境：从 <dir> 读取 graph.json / manifest.json / weights.bin。 */
function loadModelFromDir(dir, tfModule) {
  // eslint-disable-next-line global-require
  const fs = require('fs');
  const path = require('path');
  const graph = JSON.parse(fs.readFileSync(path.join(dir, 'graph.json'), 'utf8'));
  const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
  const buf = fs.readFileSync(path.join(dir, 'weights.bin'));
  const weights = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  return new GraphModel(graph, manifest, weights, tfModule);
}

/** 浏览器环境：从 <baseUrl> 拉取三个文件。 */
async function loadModelFromUrl(baseUrl, tfModule) {
  const join = (p) => `${baseUrl.replace(/\/$/, '')}/${p}`;
  const [g, m, w] = await Promise.all([
    fetch(join('graph.json')).then((r) => r.json()),
    fetch(join('manifest.json')).then((r) => r.json()),
    fetch(join('weights.bin')).then((r) => r.arrayBuffer()),
  ]);
  return new GraphModel(g, m, new Float32Array(w), tfModule);
}

class U2netSession {
  /**
   * @param {GraphModel} model
   * @param {object} [options]
   * @param {number} [options.size=320] 模型输入边长
   */
  constructor(model, options = {}) {
    this.model = model;
    this.size = options.size || 320;
    this.outputName = model.outputNames[0];
  }

  /**
   * 预测掩膜。
   * @param {{data: Uint8Array|Uint8ClampedArray, width: number, height: number, channels: number}} image
   * @returns {Uint8Array} 与原图同尺寸的 8 bit 灰度掩膜
   */
  predict(image) {
    const { data } = image;
    const channels = image.channels || 4;
    const { data: normalized, width, height } = preprocess(
      data, image.width, image.height, channels, this.size,
    );

    const tf = this.model.tf;
    const input = tf.tensor4d(normalized, [1, height, width, 3]);
    let outputs;
    let values;
    try {
      outputs = this.model.run(input);
      values = outputs[this.outputName].dataSync();
    } finally {
      if (outputs) {
        for (const key of Object.keys(outputs)) outputs[key].dispose();
      }
      input.dispose();
    }

    // u2net 与 silueta 的差别只在 Python 侧是否 clip 到 [0,1]，
    // 而最小最大归一化后取值已落在 [0,1]，因此两条路径结果相同。
    return maskFromPrediction(values, width, height, image.width, image.height);
  }

  /**
   * 完整扣图，对标 rembg 的 remove()。
   * @param {object} image {data, width, height, channels}
   * @param {object} [options]
   * @param {'naive'|'putalpha'} [options.cutout='naive']
   * @param {boolean} [options.postProcessMask=false]
   * @param {[number,number,number,number]} [options.bgcolor]
   * @param {boolean} [options.onlyMask=false]
   * @returns {{rgba: Uint8Array, width: number, height: number}}
   */
  remove(image, options = {}) {
    const channels = image.channels || 4;
    let mask = this.predict(image);
    if (options.postProcessMask) {
      mask = postProcessMask(mask, image.width, image.height);
    }
    if (options.onlyMask) {
      return { rgba: mask, width: image.width, height: image.height };
    }
    let rgba;
    if (options.cutout === 'putalpha') {
      rgba = putAlphaCutout(image.data, image.width, image.height, mask, channels);
    } else {
      rgba = naiveCutout(image.data, image.width, image.height, mask, channels);
    }
    if (options.bgcolor) {
      rgba = applyBackgroundColor(rgba, image.width, image.height, options.bgcolor);
    }
    return { rgba, width: image.width, height: image.height };
  }
}

module.exports = {
  U2netSession,
  createModel,
  loadModelFromDir,
  loadModelFromUrl,
};
