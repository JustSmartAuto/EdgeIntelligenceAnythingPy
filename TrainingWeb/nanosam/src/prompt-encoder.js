// PromptEncoder（UMD）
// 对齐 nanosam/mobile_sam/modeling/prompt_encoder.py：
//   - PositionEmbeddingRandom：随机高斯频率位置编码（sin/cos 各 128 维）
//   - 点 / 框提示 -> sparse embeddings；无 mask 提示时用 no_mask_embed 广播成 dense embeddings
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('prompt-encoder.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const NS = global.NanoSAM || (global.NanoSAM = {});

const IMAGE_SIZE = 1024;     // input_image_size
const EMBED_DIM = 256;

// _pe_encoding: coords in [0,1]^2 -> sin/cos 位置编码
function peEncode(coords, gaussian) {
  const shape = coords.shape;
  let c = TF.sub(TF.mul(coords, 2), 1);
  // 2D 矩阵乘，反传时 gaussian 梯度形状保持 [2,128]（3D×2D 会多出一维）
  c = TF.matMul(c.reshape([-1, shape[shape.length - 1]]), gaussian);
  c = c.reshape(shape.slice(0, -1).concat([gaussian.shape[1]]));
  c = TF.mul(c, 2 * Math.PI);
  return TF.concat([TF.sin(c), TF.cos(c)], -1);
}

// get_dense_pe(): 对 64x64 网格生成 [1,64,64,256]
function densePE(store, h, w) {
  return TF.tidy(() => {
    const gaussian = store.get('prompt_encoder.pe_layer.positional_encoding_gaussian_matrix');
    const xx = TF.range(0, w).add(0.5).div(w).reshape([1, w]).tile([h, 1]);
    const yy = TF.range(0, h).add(0.5).div(h).reshape([h, 1]).tile([1, w]);
    const coords = TF.stack([xx, yy], -1);          // [h,w,2]（顺序是 x,y）
    return peEncode(coords, gaussian).expandDims(0);
  });
}

function embedPoints(coords, labels, pad, store) {
  return TF.tidy(() => {
    let points = TF.add(coords, 0.5);                       // 像素中心
    let lbs = labels;
    if (pad) {
      // 没有 box 时补一个 label=-1 的空点（对齐 _embed_points 的 pad 分支）
      points = TF.concat([points, TF.zeros([1, 1, 2])], 1);
      lbs = TF.concat([lbs, TF.fill([1, 1], -1, 'float32')], 1);
    }
    const gaussian = store.get('prompt_encoder.pe_layer.positional_encoding_gaussian_matrix');
    const pe = peEncode(TF.div(points, IMAGE_SIZE), gaussian);  // [1,n,256]

    const maskNeg = TF.cast(TF.equal(lbs, -1), 'float32').expandDims(-1);
    const mask0 = TF.cast(TF.equal(lbs, 0), 'float32').expandDims(-1);
    const mask1 = TF.cast(TF.equal(lbs, 1), 'float32').expandDims(-1);

    let out = TF.mul(pe, TF.sub(1, maskNeg));               // label=-1 的位置先清零
    out = TF.add(out, TF.mul(maskNeg, store.get('prompt_encoder.not_a_point_embed.weight').expandDims(0)));
    out = TF.add(out, TF.mul(mask0, store.get('prompt_encoder.point_embeddings.0.weight').expandDims(0)));
    out = TF.add(out, TF.mul(mask1, store.get('prompt_encoder.point_embeddings.1.weight').expandDims(0)));
    return out;
  });
}

function embedBoxes(boxes, store) {
  return TF.tidy(() => {
    const gaussian = store.get('prompt_encoder.pe_layer.positional_encoding_gaussian_matrix');
    const corners = TF.add(boxes, 0.5).reshape([1, 2, 2]);
    let pe = peEncode(TF.div(corners, IMAGE_SIZE), gaussian);   // [1,2,256]
    pe = TF.add(pe, TF.stack([
      store.get('prompt_encoder.point_embeddings.2.weight').reshape([EMBED_DIM]),
      store.get('prompt_encoder.point_embeddings.3.weight').reshape([EMBED_DIM]),
    ], 0).expandDims(0));
    return pe;
  });
}

function embedMasks(masks, store) {
  return TF.tidy(() => {
    const O = NS.Ops;
    let y = O.conv2d(masks, store.conv('prompt_encoder.mask_downscaling.0.weight'),
      store.get('prompt_encoder.mask_downscaling.0.bias'), 2);
    y = O.layerNorm2d(y, store.get('prompt_encoder.mask_downscaling.1.weight'),
      store.get('prompt_encoder.mask_downscaling.1.bias'), 1e-6);
    y = O.gelu(y);
    y = O.conv2d(y, store.conv('prompt_encoder.mask_downscaling.3.weight'),
      store.get('prompt_encoder.mask_downscaling.3.bias'), 2);
    y = O.layerNorm2d(y, store.get('prompt_encoder.mask_downscaling.4.weight'),
      store.get('prompt_encoder.mask_downscaling.4.bias'), 1e-6);
    y = O.gelu(y);
    return O.conv2d(y, store.conv('prompt_encoder.mask_downscaling.6.weight'),
      store.get('prompt_encoder.mask_downscaling.6.bias'), 1);
  });
}

// points: {coords: [1,n,2], labels: [1,n]}；boxes: [1,4] (XYXY)；masks: [1,256,256,1] 或 null
function encodePrompts(store, { points, boxes, masks } = {}) {
  return TF.tidy(() => {
    const h = 64, w = 64;
    const chunks = [];
    if (points) {
      chunks.push(embedPoints(points.coords, points.labels, !boxes, store));
    }
    if (boxes) {
      chunks.push(embedBoxes(boxes, store));
    }
    const sparse = chunks.length ? TF.concat(chunks, 1) : TF.zeros([1, 0, EMBED_DIM]);
    let dense;
    if (masks) {
      dense = embedMasks(masks, store);
    } else {
      dense = TF.tile(store.get('prompt_encoder.no_mask_embed.weight').reshape([1, 1, 1, EMBED_DIM]),
        [1, h, w, 1]);
    }
    return { sparse, dense };
  });
}

NS.PromptEncoder = { densePE, encodePrompts, peEncode, embedPoints, embedBoxes };
})(typeof window !== 'undefined' ? window : globalThis);
