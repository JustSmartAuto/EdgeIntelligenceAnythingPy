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
