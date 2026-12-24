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
