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
