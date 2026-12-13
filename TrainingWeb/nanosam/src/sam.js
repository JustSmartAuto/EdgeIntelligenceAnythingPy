// Sam 封装（UMD）：预处理 -> 图像编码 -> 提示编码 -> mask 解码 -> 后处理
// 对齐 nanosam/mobile_sam/modeling/sam.py 与 mobile_sam/predictor.py 的推理流程。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('sam.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const NS = global.NanoSAM || (global.NanoSAM = {});
const O = NS.Ops;

const IMAGE_SIZE = 1024;
const PIXEL_MEAN = [123.675, 116.28, 103.53];
const PIXEL_STD = [58.395, 57.12, 57.375];
const MASK_THRESHOLD = 0.0;

// ResizeLongestSide.get_preprocess_shape
function getPreprocessShape(h, w, target = IMAGE_SIZE) {
  const scale = (target * 1.0) / Math.max(h, w);
  return [Math.floor(h * scale + 0.5), Math.floor(w * scale + 0.5)];
}

// 把 inputH x inputW 的 RGB 像素归一化后放到 1024x1024 左上角，其余补 0
// （对齐 Sam.preprocess：先归一化，再 F.pad(x, (0,padw,0,padh))）
function buildInputTensor(pixels, inputH, inputW) {
  const out = new Float32Array(IMAGE_SIZE * IMAGE_SIZE * 3);
  for (let y = 0; y < inputH; y++) {
    for (let x = 0; x < inputW; x++) {
      const src = (y * inputW + x) * 3;
      const dst = (y * IMAGE_SIZE + x) * 3;
      for (let c = 0; c < 3; c++) {
        out[dst + c] = (pixels[src + c] - PIXEL_MEAN[c]) / PIXEL_STD[c];
      }
    }
  }
  return TF.tensor4d(out, [1, IMAGE_SIZE, IMAGE_SIZE, 3], 'float32');
}

// 图像编码：pixels 是已缩放到 inputH x inputW 的 RGB 数据
function encode(store, pixels, inputH, inputW, onStage) {
  return TF.tidy(() => {
    const input = buildInputTensor(pixels, inputH, inputW);
    return NS.TinyViT.encode(input, store, onStage);
  });
}

// 原图坐标 -> 模型输入坐标（ResizeLongestSide.apply_coords）
function applyCoords(coords, originalSize, inputSize) {
  const [oh, ow] = originalSize;
  const [nh, nw] = inputSize;
  return coords.map(([x, y]) => [x * (nw / ow), y * (nh / oh)]);
}

function normalizePoints(points, originalSize, inputSize) {
  if (!points || !points.length) return null;
  const coords = applyCoords(points.map((p) => [p.x, p.y]), originalSize, inputSize);
  const labels = points.map((p) => (p.label === undefined ? 1 : p.label));
  return {
    coords: TF.tensor3d([].concat(...coords), [1, coords.length, 2], 'float32'),
    labels: TF.tensor2d(labels, [1, labels.length], 'float32'),
  };
}

function normalizeBox(box, originalSize, inputSize) {
  if (!box) return null;
  const [x0, y0, x1, y1] = box;
  const [a, b] = applyCoords([[x0, y0], [x1, y1]], originalSize, inputSize);
  return TF.tensor2d([a[0], a[1], b[0], b[1]], [1, 4], 'float32');
}

// 后处理：256x256 -> 1024x1024 -> 裁掉补边 -> 原图尺寸（bilinear，align_corners=False）
function postprocessMasks(masksNCHW, inputSize, originalSize) {
  return TF.tidy(() => {
    let m = masksNCHW.transpose([0, 2, 3, 1]);
    const K = m.shape[3];
    m = O.resizeBilinear(m, IMAGE_SIZE, IMAGE_SIZE);
    m = m.slice([0, 0, 0, 0], [1, inputSize[0], inputSize[1], K]);
    return O.resizeBilinear(m, originalSize[0], originalSize[1]);   // [1,oh,ow,K]
  });
}

/**
 * 提示式分割。
 * @param {Object} store       权重表
 * @param {tf.Tensor} features encode() 的产物 [1,64,64,256]
 * @param {Object} opts        {originalSize:[h,w], inputSize:[h,w], points:[{x,y,label}], box:[x0,y0,x1,y1], multimask:boolean}
 * @returns {{logits:tf.Tensor, masks:tf.Tensor, iou:tf.Tensor}}
 *          logits/masks: [1,oh,ow,K]（NHWC），iou: [1,K]
 */
function predict(store, features, opts) {
  const { originalSize, inputSize } = opts;
  const multimask = opts.multimask !== false;
  return TF.tidy(() => {
    const points = normalizePoints(opts.points, originalSize, inputSize);
    const box = normalizeBox(opts.box, originalSize, inputSize);
    if (!points && !box) throw new Error('至少需要 points 或 box 之一');

    const pe = NS.PromptEncoder.densePE(store, features.shape[1], features.shape[2]);
    const { sparse, dense } = NS.PromptEncoder.encodePrompts(store, { points, boxes: box });
    const { masks, iou } = NS.MaskDecoder.predictMasks(features, pe, sparse, dense, multimask, store);
    const logits = postprocessMasks(masks, inputSize, originalSize);
    return {
      logits,
      masks: TF.cast(TF.greater(logits, MASK_THRESHOLD), 'float32'),
      lowRes: masks,          // [1,K,256,256]
      iou,
    };
  });
}

// 掩码 IoU（两个同尺寸的二值数组）
function iouOfBinary(aFlat, bFlat) {
  let inter = 0, uni = 0;
  for (let i = 0; i < aFlat.length; i++) {
    const a = aFlat[i] > 0.5 ? 1 : 0;
    const b = bFlat[i] > 0.5 ? 1 : 0;
    if (a || b) {
      uni++;
      if (a && b) inter++;
    }
  }
  return uni === 0 ? 1 : inter / uni;
}

NS.Sam = {
  IMAGE_SIZE, PIXEL_MEAN, PIXEL_STD, MASK_THRESHOLD,
  getPreprocessShape, buildInputTensor, encode, predict, postprocessMasks,
  applyCoords, iouOfBinary,
};
})(typeof window !== 'undefined' ? window : globalThis);
