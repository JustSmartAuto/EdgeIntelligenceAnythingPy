/* 由 tools/build_browser.js 自动生成，请勿手改 */
(function (global) {
  const modules = {
  "preprocess.js": function (require, module, exports) {
/**
 * 预处理：与 rembg 的 BaseSession.normalize 对齐。
 *
 * Python 侧做的是：
 *   im = img.convert("RGB").resize((320, 320), LANCZOS)
 *   levels = arange(256) / max(pixels.max(), 1e-6)
 *   tensor[c] = ((levels - mean[c]) / std[c])[pixels[:, :, c]]
 *
 * 也就是先用 8 bit Lanczos3 缩放，再按全图最大像素值归一化，最后逐通道
 * 做均值方差变换。这里逐条复刻，包括“除以最大像素值”这个容易漏掉的步骤。
 */

const LANCZOS_SUPPORT = 3;

function lanczos(x) {
  if (x === 0) return 1;
  const ax = Math.abs(x);
  if (ax >= LANCZOS_SUPPORT) return 0;
  const pix = Math.PI * x;
  return (LANCZOS_SUPPORT * Math.sin(pix) * Math.sin(pix / LANCZOS_SUPPORT)) / (pix * pix);
}

/**
 * 计算一维重采样系数，规则与 Pillow 的 ImagingResample 一致：
 * 缩小时把滤波核按比例拉宽（抗锯齿），系数归一化后丢弃越界项。
 */
function buildCoeffs(srcSize, dstSize) {
  const scale = srcSize / dstSize;
  const filterscale = Math.max(scale, 1);
  const support = LANCZOS_SUPPORT * filterscale;
  const out = new Array(dstSize);
  for (let xx = 0; xx < dstSize; xx += 1) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.floor(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.floor(center + support + 0.5);
    if (xmax > srcSize) xmax = srcSize;
    if (xmax <= xmin) {
      xmin = Math.max(0, Math.min(srcSize - 1, xmin));
      xmax = Math.min(srcSize, xmin + 1);
    }
    const count = xmax - xmin;
    const weights = new Float64Array(count);
    let sum = 0;
    for (let i = 0; i < count; i += 1) {
      const w = lanczos((i + xmin + 0.5 - center) / filterscale);
      weights[i] = w;
      sum += w;
    }
    if (sum === 0) {
      weights[0] = 1;
      sum = 1;
    }
    for (let i = 0; i < count; i += 1) weights[i] /= sum;
    out[xx] = { start: xmin, weights };
  }
  return out;
}

/**
 * Lanczos3 重采样（8 bit，等价于 Pillow 的 Image.Resampling.LANCZOS）。
 * @param {Uint8Array|Uint8ClampedArray} src 按行排列的像素
 * @param {number} srcW
 * @param {number} srcH
 * @param {number} dstW
 * @param {number} dstH
 * @param {number} channels 通道数（3 或 4）
 * @returns {Uint8Array}
 */
function resizeLanczos3(src, srcW, srcH, dstW, dstH, channels) {
  if (srcW === dstW && srcH === dstH) return Uint8Array.from(src);

  const xCoeffs = buildCoeffs(srcW, dstW);
  const yCoeffs = buildCoeffs(srcH, dstH);

  // 横向。Pillow 的两趟重采样每一趟都会把结果截断回 8 bit，
  // 这里必须同样处理：只在最后统一取整会让高对比边缘的振铃跨趟累积，
  // 实测会造成个别像素相差 20 级。
  const tmp = new Uint8Array(dstW * srcH * channels);
  for (let y = 0; y < srcH; y += 1) {
    const rowIn = y * srcW * channels;
    const rowOut = y * dstW * channels;
    for (let x = 0; x < dstW; x += 1) {
      const { start, weights } = xCoeffs[x];
      for (let c = 0; c < channels; c += 1) {
        let acc = 0;
        for (let i = 0; i < weights.length; i += 1) {
          acc += weights[i] * src[rowIn + (start + i) * channels + c];
        }
        const v = Math.round(acc);
        tmp[rowOut + x * channels + c] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
  }

  // 纵向
  const dst = new Uint8Array(dstW * dstH * channels);
  for (let y = 0; y < dstH; y += 1) {
    const { start, weights } = yCoeffs[y];
    const rowOut = y * dstW * channels;
    for (let x = 0; x < dstW; x += 1) {
      for (let c = 0; c < channels; c += 1) {
        let acc = 0;
        for (let i = 0; i < weights.length; i += 1) {
          acc += weights[i] * tmp[(start + i) * dstW * channels + x * channels + c];
        }
        const v = Math.round(acc);
        dst[rowOut + x * channels + c] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
  }
  return dst;
}

/** RGBA / RGB 原始像素转 RGB（丢弃 alpha，等价 Pillow 的 convert("RGB")）。 */
function toRgb(pixels, width, height, channels) {
  if (channels === 3) return Uint8Array.from(pixels);
  const out = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < width * height; i += 1, j += channels) {
    out[i * 3] = pixels[j];
    out[i * 3 + 1] = pixels[j + 1];
    out[i * 3 + 2] = pixels[j + 2];
  }
  return out;
}

/**
 * RGB 8 bit -> 归一化后的 NHWC float32。
 * @returns {{data: Float32Array, channelLut: Float32Array[]}}
 */
function normalizeRgb(rgb, width, height, mean, std) {
  let maxVal = 0;
  for (let i = 0; i < rgb.length; i += 1) {
    if (rgb[i] > maxVal) maxVal = rgb[i];
  }
  const denom = Math.max(maxVal, 1e-6);

  // 每个通道只有 256 种取值，先做查找表再查表，与 Python 侧一致
  const luts = [];
  for (let c = 0; c < 3; c += 1) {
    const lut = new Float32Array(256);
    for (let v = 0; v < 256; v += 1) {
      const level = v / denom;
      lut[v] = Math.fround((level - mean[c]) / std[c]);
    }
    luts.push(lut);
  }

  const data = new Float32Array(width * height * 3);
  for (let i = 0, p = 0; i < width * height; i += 1, p += 3) {
    data[p] = luts[0][rgb[p]];
    data[p + 1] = luts[1][rgb[p + 1]];
    data[p + 2] = luts[2][rgb[p + 2]];
  }
  return { data, luts };
}

const U2NET_MEAN = [0.485, 0.456, 0.406];
const U2NET_STD = [0.229, 0.224, 0.225];

/**
 * 完整预处理：任意尺寸 RGB(A) -> [1, size, size, 3] 的 Float32Array。
 * @param {Uint8Array|Uint8ClampedArray} pixels
 * @param {number} width
 * @param {number} height
 * @param {number} channels 3 或 4
 * @param {number} [size=320]
 */
function preprocess(pixels, width, height, channels, size = 320) {
  const rgb = toRgb(pixels, width, height, channels);
  const resized = resizeLanczos3(rgb, width, height, size, size, 3);
  const { data } = normalizeRgb(resized, size, size, U2NET_MEAN, U2NET_STD);
  return { data, width: size, height: size };
}

module.exports = {
  lanczos,
  buildCoeffs,
  resizeLanczos3,
  toRgb,
  normalizeRgb,
  preprocess,
  U2NET_MEAN,
  U2NET_STD,
};

  },
  "postprocess.js": function (require, module, exports) {
/**
 * 后处理：与 rembg 的 U2netSession.predict 对齐。
 *
 *   pred = output[0][:, 0, :, :]        # [1, 1, 320, 320]
 *   pred = (pred - min) / (max - min)
 *   mask = uint8(clip(pred, 0, 1) * 255)
 *   mask = mask.resize(img.size, LANCZOS)
 */

const { resizeLanczos3 } = require('./preprocess');

/**
 * 最小最大归一化。
 * 注意：整图常量输出时 Python 侧会除以 0 得到 NaN，numpy 转 uint8 后
 * 落到 0；这里显式返回全 0，避免 NaN 继续传播。
 */
function minMaxNormalize(values) {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const v = values[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const out = new Float32Array(values.length);
  const span = max - min;
  if (!Number.isFinite(span) || span === 0) return out;
  for (let i = 0; i < values.length; i += 1) {
    out[i] = (values[i] - min) / span;
  }
  return out;
}

/**
 * 模型输出 -> 原图尺寸的 8 bit 灰度掩膜。
 * Python 侧用 astype("uint8") 截断而非四舍五入，这里保持同样取整方式。
 * @param {Float32Array} values 单通道预测，长度 width*height
 * @param {number} width 模型输出宽
 * @param {number} height 模型输出高
 * @param {number} targetW 原图宽
 * @param {number} targetH 原图高
 */
function maskFromPrediction(values, width, height, targetW, targetH) {
  const norm = minMaxNormalize(values);
  const scaled = new Uint8Array(norm.length);
  for (let i = 0; i < norm.length; i += 1) {
    const v = norm[i] < 0 ? 0 : norm[i] > 1 ? 1 : norm[i];
    scaled[i] = Math.floor(v * 255);
  }
  if (width === targetW && height === targetH) return scaled;
  return resizeLanczos3(scaled, width, height, targetW, targetH, 1);
}

module.exports = { minMaxNormalize, maskFromPrediction };

  },
  "cutout.js": function (require, module, exports) {
/**
 * 掩膜后处理与扣图，对齐 rembg/bg.py。
 *
 * 复刻的函数：
 *   post_process()        灰度开运算(3x3 十字) + 高斯 sigma=2 + 阈值 127
 *   naive_cutout()        Image.composite(img, empty, mask)
 *   putalpha_cutout()     RGBA 副本把 alpha 换成 mask
 *   apply_background_color()  alpha 合成到纯色背景
 *
 * 未复刻（见 README 能力边界）：alpha_matting_cutout 的 pymatting 闭式抠图、
 * decontaminate_cutout 的前景估计、ViTMatte 精修。它们都依赖稀疏线性求解，
 * 不在纯浏览器合理的算力预算内。
 */

// skimage.morphology.disk(1) 同尺寸的 3x3 十字结构元
const CROSS = [
  [0, 1, 0],
  [1, 1, 1],
  [0, 1, 0],
];

function clampByte(v) {
  if (v < 0) return 0;
  if (v > 255) return 255;
  return Math.round(v);
}

/** 灰度腐蚀（footprint 十字），边界按最近像素延拓。 */
function greyErode(mask, width, height) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let min = 255;
      for (let ky = -1; ky <= 1; ky += 1) {
        for (let kx = -1; kx <= 1; kx += 1) {
          if (CROSS[ky + 1][kx + 1] === 0) continue;
          const sy = Math.min(height - 1, Math.max(0, y + ky));
          const sx = Math.min(width - 1, Math.max(0, x + kx));
          const v = mask[sy * width + sx];
          if (v < min) min = v;
        }
      }
      out[y * width + x] = min;
    }
  }
  return out;
}

/** 灰度膨胀（footprint 十字）。 */
function greyDilate(mask, width, height) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let max = 0;
      for (let ky = -1; ky <= 1; ky += 1) {
        for (let kx = -1; kx <= 1; kx += 1) {
          if (CROSS[ky + 1][kx + 1] === 0) continue;
          const sy = Math.min(height - 1, Math.max(0, y + ky));
          const sx = Math.min(width - 1, Math.max(0, x + kx));
          const v = mask[sy * width + sx];
          if (v > max) max = v;
        }
      }
      out[y * width + x] = max;
    }
  }
  return out;
}

function gaussianKernel(sigma) {
  const radius = Math.floor(4.0 * sigma + 0.5); // scipy 默认 truncate=4.0
  const size = radius * 2 + 1;
  const kernel = new Float64Array(size);
  let sum = 0;
  for (let i = 0; i < size; i += 1) {
    const d = i - radius;
    const w = Math.exp(-(d * d) / (2 * sigma * sigma));
    kernel[i] = w;
    sum += w;
  }
  for (let i = 0; i < size; i += 1) kernel[i] /= sum;
  return { kernel, radius };
}

/** 可分离高斯，边界按反射延拓（对应 scipy 的 mode="reflect"）。 */
function gaussianBlur(src, width, height, sigma) {
  const { kernel, radius } = gaussianKernel(sigma);
  const tmp = new Float32Array(src.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let i = -radius; i <= radius; i += 1) {
        let sx = x + i;
        if (sx < 0) sx = -sx - 1;
        if (sx >= width) sx = width - (sx - width) - 1;
        if (sx < 0) sx = 0;
        if (sx >= width) sx = width - 1;
        acc += kernel[i + radius] * src[y * width + sx];
      }
      tmp[y * width + x] = acc;
    }
  }
  const out = new Float32Array(src.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let i = -radius; i <= radius; i += 1) {
        let sy = y + i;
        if (sy < 0) sy = -sy - 1;
        if (sy >= height) sy = height - (sy - height) - 1;
        if (sy < 0) sy = 0;
        if (sy >= height) sy = height - 1;
        acc += kernel[i + radius] * tmp[sy * width + x];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

/** rembg 的 post_process：开运算 -> 高斯 -> 二值化。 */
function postProcessMask(mask, width, height) {
  const opened = greyDilate(greyErode(mask, width, height), width, height);
  const blurred = gaussianBlur(opened, width, height, 2);
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i += 1) {
    out[i] = blurred[i] < 127 ? 0 : 255;
  }
  return out;
}

/**
 * Image.composite(img, empty, mask) 的等价实现。
 * Pillow 对 RGBA 逐通道混合，因此 RGB 会被 alpha 预乘，这里保持同样语义。
 */
function naiveCutout(pixels, width, height, mask, channels) {
  const out = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const a = mask[i] / 255;
    const si = i * channels;
    out[i * 4] = clampByte(pixels[si] * a);
    out[i * 4 + 1] = clampByte(pixels[si + 1] * a);
    out[i * 4 + 2] = clampByte(pixels[si + 2] * a);
    out[i * 4 + 3] = mask[i];
  }
  return out;
}

/** putalpha_cutout：保留原色，只把 alpha 换成掩膜。 */
function putAlphaCutout(pixels, width, height, mask, channels) {
  const out = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const si = i * channels;
    out[i * 4] = pixels[si];
    out[i * 4 + 1] = pixels[si + 1];
    out[i * 4 + 2] = pixels[si + 2];
    out[i * 4 + 3] = channels === 4 ? clampByte(pixels[si + 3] * (mask[i] / 255)) : mask[i];
  }
  return out;
}

/** apply_background_color：RGBA 合成到纯色背景。 */
function applyBackgroundColor(rgba, width, height, color) {
  const [br, bg, bb, ba] = color;
  const out = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const a = rgba[i * 4 + 3] / 255;
    const na = a + (ba / 255) * (1 - a);
    const blend = (src, dst) => (na === 0 ? 0 : (src * a + dst * (ba / 255) * (1 - a)) / na);
    out[i * 4] = clampByte(blend(rgba[i * 4], br));
    out[i * 4 + 1] = clampByte(blend(rgba[i * 4 + 1], bg));
    out[i * 4 + 2] = clampByte(blend(rgba[i * 4 + 2], bb));
    out[i * 4 + 3] = clampByte(na * 255);
  }
  return out;
}

module.exports = {
  greyErode,
  greyDilate,
  gaussianBlur,
  postProcessMask,
  naiveCutout,
  putAlphaCutout,
  applyBackgroundColor,
};

  },
  "graph.js": function (require, module, exports) {
/**
 * rembg ONNX 子集图执行器（TF.js / NHWC）。
 *
 * 只覆盖 rembg 分割模型实际用到的算子：Conv、Relu、Sigmoid、Add、Concat、
 * MaxPool、Resize。图与权重由 tools/convert_onnx.py 生成，卷积权重已转成
 * [kh, kw, in, out]，Concat 轴已改成通道维，因此这里全程 NHWC。
 *
 * 显存管理：按引用计数释放中间张量。u2net 在 320x320 下中间特征最大
 * 512x10x10 到 64x320x320，不释放会很快耗尽 WebGL 显存。
 */

/* global tf */

function resolveTf(tfModule) {
  if (tfModule) return tfModule;
  if (typeof globalThis !== 'undefined' && globalThis.tf) return globalThis.tf;
  // eslint-disable-next-line global-require
  return require('@tensorflow/tfjs');
}

class ConvPlan {
  constructor(node) {
    this.node = node;
    const k = node.kernel;
    const s = node.strides;
    const d = node.dilations;
    const pads = node.pads; // [top, left, bottom, right]
    this.stride = s[1];
    this.dilation = d[1];
    this.kernel = k;
    // PyTorch 导出的 3x3 pad=1、dilation=1 属于对称填充，可直接用 same。
    const symmetric =
      pads[0] === pads[2] && pads[1] === pads[3] &&
      pads[0] === Math.floor(((k[0] - 1) * d[0]) / 2) &&
      pads[1] === Math.floor(((k[1] - 1) * d[1]) / 2);
    this.same = symmetric;
    this.pads = pads;
  }
}

class GraphModel {
  /**
   * @param {object} graph graph.json 内容
   * @param {object} manifest manifest.json 内容
   * @param {ArrayBuffer|Float32Array} weights weights.bin
   * @param {object} [tfModule] 显式注入的 tf 命名空间
   */
  constructor(graph, manifest, weights, tfModule) {
    this.tf = resolveTf(tfModule);
    this.graph = graph;
    this.manifest = manifest;
    this.rawWeights = weights instanceof Float32Array ? weights : new Float32Array(weights);
    this.weightCache = new Map();
    this.plans = new Map();

    for (const node of graph.nodes) {
      if (node.op === 'Conv') this.plans.set(node.name, new ConvPlan(node));
    }

    this.entryByName = new Map(manifest.entries.map((e) => [e.name, e]));
    this.inputName = graph.input.name;
    this.outputNames = graph.outputs.map((o) => o.name);
    this.outputSet = new Set(this.outputNames);
    // 打开后逐节点校验实际输出形状与 graph.json 记录是否一致，
    // 转换器与执行器一旦对不上会立即报错，而不是等到下游 Concat 炸掉。
    this.strictShapes = true;
    // 调试用：列在这里的中间张量不会在引用计数归零时释放，并随结果返回。
    this.captureNames = new Set();
  }

  /** 浏览器：从目录加载三个文件；Node：传本地路径前缀亦可（由调用方读入）。 */
  static async fromPieces(graph, manifest, weightsBuffer, tfModule) {
    return new GraphModel(graph, manifest, weightsBuffer, tfModule);
  }

  weight(name) {
    const cached = this.weightCache.get(name);
    if (cached) return cached;
    const entry = this.entryByName.get(name);
    if (!entry) throw new Error(`权重缺失：${name}`);
    const slice = this.rawWeights.subarray(entry.offset / 4, entry.offset / 4 + entry.count);
    const tensor = this.tf.tensor(slice, entry.shape);
    this.weightCache.set(name, tensor);
    return tensor;
  }

  /** 释放缓存权重（浏览器端切换模型时调用）。 */
  dispose() {
    for (const t of this.weightCache.values()) t.dispose();
    this.weightCache.clear();
  }

  /**
   * 执行整图。
   * @param {object} inputTensor 形状 [1, H, W, 3] 的 tf.Tensor4D
   * @returns {Object<string, object>} 输出名 -> tf.Tensor（调用方负责释放）
   */
  run(inputTensor) {
    const tf = this.tf;
    const tensors = new Map();
    const remaining = new Map();

    const bump = (name) => {
      if (name == null) return;
      remaining.set(name, (remaining.get(name) || 0) + 1);
    };
    for (const node of this.graph.nodes) {
      for (const i of node.inputs) bump(i);
    }

    tensors.set(this.inputName, inputTensor);

    const consume = (name) => {
      if (name == null) return;
      const left = (remaining.get(name) || 0) - 1;
      remaining.set(name, left);
      if (left <= 0 && !this.outputSet.has(name) && !this.captureNames.has(name)) {
        const t = tensors.get(name);
        if (t) {
          t.dispose();
          tensors.delete(name);
        }
      }
    };

    for (const node of this.graph.nodes) {
      const args = node.inputs.map((n) => {
        const t = tensors.get(n);
        if (!t) throw new Error(`节点 ${node.name} 取不到输入 ${n}`);
        return t;
      });
      const out = this.execNode(node, args);
      if (this.strictShapes && node.shape) {
        const actual = out.shape;
        const expected = node.shape;
        let ok = actual.length === expected.length;
        if (ok) {
          for (let i = 0; i < expected.length; i += 1) {
            if (expected[i] >= 0 && expected[i] !== actual[i]) { ok = false; break; }
          }
        }
        if (!ok) {
          out.dispose();
          throw new Error(
            `节点 ${node.name}（${node.op}）输出形状 ${actual} 与转换时记录的 ${expected} 不一致`,
          );
        }
      }
      tensors.set(node.output, out);
      for (const n of node.inputs) consume(n);
    }

    const result = {};
    for (const name of this.outputNames) {
      const t = tensors.get(name);
      if (!t) throw new Error(`缺少输出 ${name}`);
      result[name] = t;
    }
    for (const name of this.captureNames) {
      const t = tensors.get(name);
      if (t) result[name] = t;
    }
    // 清理未被引用的中间张量
    for (const [name, t] of tensors) {
      if (!this.outputSet.has(name) && !this.captureNames.has(name) && t !== inputTensor) {
        t.dispose();
      }
    }
    return result;
  }

  execNode(node, args) {
    const tf = this.tf;
    switch (node.op) {
      case 'Conv': {
        const plan = this.plans.get(node.name);
        const w = this.weight(node.weight);
        let x = args[0];
        let padded = x;
        if (!plan.same) {
          const [pt, pl, pb, pr] = plan.pads;
          if (pt || pl || pb || pr) {
            padded = tf.pad(x, [[0, 0], [pt, pb], [pl, pr], [0, 0]]);
          }
        }
        const conv = tf.conv2d(
          padded,
          w,
          [1, plan.stride, plan.stride, 1],
          plan.same ? 'same' : 'valid',
          'NHWC',
          [plan.dilation, plan.dilation],
        );
        if (padded !== x) padded.dispose();
        if (node.bias) {
          const b = this.weight(node.bias);
          const shaped = tf.reshape(b, [1, 1, 1, b.shape[0]]);
          const out = tf.add(conv, shaped);
          conv.dispose();
          shaped.dispose();
          return out;
        }
        return conv;
      }
      case 'Relu':
        return tf.relu(args[0]);
      case 'Sigmoid':
        return tf.sigmoid(args[0]);
      case 'Add':
        return tf.add(args[0], args[1]);
      case 'Concat':
        return tf.concat(args, node.axis != null ? node.axis : 3);
      case 'MaxPool': {
        const k = node.kernel[0];
        const s = node.strides[0];
        return tf.maxPool(args[0], [k, k], [s, s], 'valid');
      }
      case 'Resize': {
        // 目标尺寸在转换时已按 ONNX 的形状脚手架求值，不能假设固定 2 倍：
        // RSU 内部有若干 Resize 是对齐到另一路特征图尺寸的。
        //
        // 第 4 个参数 halfPixelCenters 必须显式传 true：tfjs 默认是 false，
        // 采样点取 dst * in/out，比 PyTorch 的 pytorch_half_pixel
        // （(dst+0.5) * in/out - 0.5）整体偏半个像素。不传的话每经过一次
        // Resize 就积累一点错位，实测首个 Resize 就有 0.6 的最大偏差。
        const [, targetH, targetW] = node.shape;
        return tf.image.resizeBilinear(args[0], [targetH, targetW], false, true);
      }
      default:
        throw new Error(`未实现的算子：${node.op}（节点 ${node.name}）`);
    }
  }
}

module.exports = { GraphModel, ConvPlan };

  },
  "session.js": function (require, module, exports) {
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

  },
  "png.js": function (require, module, exports) {
/**
 * 极简 PNG 读写（仅 8 bit、非隔行），供 Node 侧测试与示例使用。
 *
 * 之所以自己实现而不是引入依赖：这个目录是参考工程，测试应当在无原生依赖、
 * 无网络的环境下也能跑。浏览器端不需要它，直接用 canvas。
 */

const SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

// 延迟取 zlib：这个模块也会被浏览器端的 bundle 引入，
// 顶层 require('zlib') 会在浏览器里直接抛错。
function zlibModule() {
  // eslint-disable-next-line global-require
  return require('zlib');
}

const CHANNELS_BY_COLOR_TYPE = { 0: 1, 2: 3, 4: 2, 6: 4 };

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

/**
 * 解码 PNG。
 * @param {Buffer} buffer
 * @returns {{width:number,height:number,channels:number,data:Uint8Array}}
 */
function decodePng(buffer) {
  if (!buffer.subarray(0, 8).equals(SIGNATURE)) throw new Error('不是 PNG 文件');

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  const idat = [];

  while (offset < buffer.length) {
    const length = buffer.readUInt32BE(offset);
    const type = buffer.toString('ascii', offset + 4, offset + 8);
    const dataStart = offset + 8;
    const data = buffer.subarray(dataStart, dataStart + length);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
      interlace = data[12];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset = dataStart + length + 4;
  }

  if (bitDepth !== 8) throw new Error(`只支持 8 bit PNG，当前 ${bitDepth}`);
  if (interlace !== 0) throw new Error('不支持隔行 PNG');
  const channels = CHANNELS_BY_COLOR_TYPE[colorType];
  if (!channels) throw new Error(`不支持的颜色类型 ${colorType}`);

  const raw = zlibModule().inflateSync(Buffer.concat(idat));
  const stride = width * channels;
  const out = new Uint8Array(width * height * channels);

  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)];
    const lineStart = y * (stride + 1) + 1;
    const outStart = y * stride;
    for (let x = 0; x < stride; x += 1) {
      const rawValue = raw[lineStart + x];
      const left = x >= channels ? out[outStart + x - channels] : 0;
      const up = y > 0 ? out[outStart - stride + x] : 0;
      const upLeft = y > 0 && x >= channels ? out[outStart - stride + x - channels] : 0;
      let value;
      switch (filter) {
        case 0: value = rawValue; break;
        case 1: value = rawValue + left; break;
        case 2: value = rawValue + up; break;
        case 3: value = rawValue + ((left + up) >> 1); break;
        case 4: value = rawValue + paeth(left, up, upLeft); break;
        default: throw new Error(`未知的过滤类型 ${filter}`);
      }
      out[outStart + x] = value & 0xff;
    }
  }

  return { width, height, channels, data: out };
}

function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcTable = [];
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crcTable[n] = c >>> 0;
  }
  let crc = 0xffffffff;
  const body = Buffer.concat([typeBuf, data]);
  for (let i = 0; i < body.length; i += 1) crc = crcTable[(crc ^ body[i]) & 0xff] ^ (crc >>> 8);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE((crc ^ 0xffffffff) >>> 0, 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

/**
 * 编码 PNG（1 通道灰度、3 通道 RGB、4 通道 RGBA）。
 * @param {Uint8Array} data
 * @param {number} width
 * @param {number} height
 * @param {number} channels 1、3 或 4
 * @returns {Buffer}
 */
function encodePng(data, width, height, channels) {
  const colorType = { 1: 0, 3: 2, 4: 6 }[channels];
  if (colorType === undefined) throw new Error(`不支持 ${channels} 通道的 PNG 编码`);
  const stride = width * channels;
  const raw = Buffer.alloc(height * (stride + 1));
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    Buffer.from(data.buffer, data.byteOffset + y * stride, stride).copy(
      raw, y * (stride + 1) + 1,
    );
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = colorType;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  return Buffer.concat([
    SIGNATURE,
    chunk('IHDR', ihdr),
    chunk('IDAT', zlibModule().deflateSync(raw, { level: 6 })),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

module.exports = { decodePng, encodePng };

  },
  "index.js": function (require, module, exports) {
/**
 * rembg-tfjs：用 TensorFlow.js 复刻 rembg 的去背景流程。
 */

const { GraphModel, ConvPlan } = require('./graph');
const {
  preprocess, resizeLanczos3, normalizeRgb, toRgb, buildCoeffs, lanczos,
  U2NET_MEAN, U2NET_STD,
} = require('./preprocess');
const { minMaxNormalize, maskFromPrediction } = require('./postprocess');
const {
  postProcessMask, naiveCutout, putAlphaCutout, applyBackgroundColor,
  greyErode, greyDilate, gaussianBlur,
} = require('./cutout');
const {
  U2netSession, createModel, loadModelFromDir, loadModelFromUrl,
} = require('./session');
const { decodePng, encodePng } = require('./png');

module.exports = {
  GraphModel,
  ConvPlan,
  U2netSession,
  createModel,
  loadModelFromDir,
  loadModelFromUrl,
  preprocess,
  resizeLanczos3,
  normalizeRgb,
  toRgb,
  buildCoeffs,
  lanczos,
  U2NET_MEAN,
  U2NET_STD,
  minMaxNormalize,
  maskFromPrediction,
  postProcessMask,
  naiveCutout,
  putAlphaCutout,
  applyBackgroundColor,
  greyErode,
  greyDilate,
  gaussianBlur,
  decodePng,
  encodePng,
};

  }
  };
  const cache = {};

  function normalize(name) {
    if (name.startsWith('./')) name = name.slice(2);
    if (!name.endsWith('.js')) name += '.js';
    return name;
  }

  function require(name) {
    if (name === '@tensorflow/tfjs') {
      if (!global.tf) throw new Error('浏览器环境需要先引入 TensorFlow.js');
      return global.tf;
    }
    const key = normalize(name);
    if (cache[key]) return cache[key].exports;
    const factory = modules[key];
    if (!factory) throw new Error('找不到模块 ' + name);
    const mod = { exports: {} };
    cache[key] = mod;
    factory(require, mod, mod.exports);
    return mod.exports;
  }

  global.RembgTfjs = require('./index.js');
})(typeof window !== 'undefined' ? window : globalThis);
