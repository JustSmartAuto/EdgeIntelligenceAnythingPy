// MaskDecoder + TwoWayTransformer（UMD）
// 对齐 nanosam/mobile_sam/modeling/mask_decoder.py 与 transformer.py：
//   tokens(iou + 4 mask) ⊕ sparse prompt -> 2 层 TwoWayAttentionBlock
//   -> output_upscaling(ConvTranspose2d 256->64 -> LN2d -> GELU -> ConvTranspose2d 64->32 -> GELU)
//   -> 与 4 个超网络 MLP 输出做点积得到 4 个 256x256 logits + iou 预测
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('mask-decoder.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const NS = global.NanoSAM || (global.NanoSAM = {});
const O = NS.Ops;

const DIM = 256;
const NUM_HEADS = 8;
const NUM_MASKS = 4;        // 3 multimask + 1 single
const LN_EPS = 1e-5;

// transformer.Attention：q/k/v 投影 + 多头缩放点积 + out_proj（支持注意力维度下采样）
function attention(q, k, v, prefix, store) {
  return TF.tidy(() => {
    const qp = O.linear(q, store.linear(`${prefix}.q_proj.weight`), store.get(`${prefix}.q_proj.bias`));
    const kp = O.linear(k, store.linear(`${prefix}.k_proj.weight`), store.get(`${prefix}.k_proj.bias`));
    const vp = O.linear(v, store.linear(`${prefix}.v_proj.weight`), store.get(`${prefix}.v_proj.bias`));
    const [B, Nq] = qp.shape;
    const Nk = kp.shape[1];
    const cpd = qp.shape[2] / NUM_HEADS;
    const sep = (t, n) => t.reshape([B, n, NUM_HEADS, cpd]).transpose([0, 2, 1, 3]);
    const qh = sep(qp, Nq), kh = sep(kp, Nk), vh = sep(vp, Nk);
    const logits = TF.div(TF.matMul(qh, kh.transpose([0, 1, 3, 2])), Math.sqrt(cpd));
    const attn = TF.softmax(logits, -1);
    const out = TF.matMul(attn, vh).transpose([0, 2, 1, 3]).reshape([B, Nq, NUM_HEADS * cpd]);
    return O.linear(out, store.linear(`${prefix}.out_proj.weight`), store.get(`${prefix}.out_proj.bias`));
  });
}

// common.MLPBlock（ReLU）
function mlpBlock(x, prefix, store) {
  return TF.tidy(() => {
    const h = TF.relu(O.linear(x, store.linear(`${prefix}.lin1.weight`), store.get(`${prefix}.lin1.bias`)));
    return O.linear(h, store.linear(`${prefix}.lin2.weight`), store.get(`${prefix}.lin2.bias`));
  });
}

// mask_decoder.MLP（中间层 ReLU，最后一层线性）
function mlp(x, prefix, numLayers, store) {
  let y = x;
  for (let i = 0; i < numLayers; i++) {
    y = O.linear(y, store.linear(`${prefix}.layers.${i}.weight`), store.get(`${prefix}.layers.${i}.bias`));
    if (i < numLayers - 1) y = TF.relu(y);
  }
  return y;
}

function twoWayAttentionBlock(queries, keys, queryPE, keyPE, prefix, store, skipFirstPE) {
  const ln = (x, name) => O.layerNorm(x, store.get(`${prefix}.${name}.weight`),
    store.get(`${prefix}.${name}.bias`), LN_EPS);
  let q = queries;
  let k = keys;

  // 1. 稀疏 token 自注意力（第一层跳过位置编码，且不留残差，与 PyTorch 一致）
  if (skipFirstPE) {
    q = attention(q, q, q, `${prefix}.self_attn`, store);
  } else {
    const qIn = TF.add(q, queryPE);
    q = TF.add(q, attention(qIn, qIn, q, `${prefix}.self_attn`, store));
  }
  q = ln(q, 'norm1');

  // 2. token -> image 交叉注意力
  q = TF.add(q, attention(TF.add(q, queryPE), TF.add(k, keyPE), k,
    `${prefix}.cross_attn_token_to_image`, store));
  q = ln(q, 'norm2');

  // 3. MLP
  q = TF.add(q, mlpBlock(q, `${prefix}.mlp`, store));
  q = ln(q, 'norm3');

  // 4. image -> token 交叉注意力
  const kIn = TF.add(k, keyPE);
  const qIn = TF.add(q, queryPE);
  k = TF.add(k, attention(kIn, qIn, q, `${prefix}.cross_attn_image_to_token`, store));
  k = ln(k, 'norm4');
  return { queries: q, keys: k };
}

// TwoWayTransformer.forward，输入 image_embedding / image_pe 为 NHWC [1,64,64,256]
function twoWayTransformer(features, imagePE, sparse, store) {
  return TF.tidy(() => {
    const [B, h, w, c] = features.shape;
    let keys = features.reshape([B, h * w, c]);
    const keyPE = imagePE.reshape([B, h * w, c]);
    let queries = sparse;
    const queryPE = sparse;

    for (let i = 0; i < 2; i++) {
      const out = twoWayAttentionBlock(queries, keys, queryPE, keyPE,
        `mask_decoder.transformer.layers.${i}`, store, i === 0);
      queries = out.queries;
      keys = out.keys;
    }
    const attnOut = attention(TF.add(queries, queryPE), TF.add(keys, keyPE), keys,
      'mask_decoder.transformer.final_attn_token_to_image', store);
    queries = O.layerNorm(TF.add(queries, attnOut),
      store.get('mask_decoder.transformer.norm_final_attn.weight'),
      store.get('mask_decoder.transformer.norm_final_attn.bias'), LN_EPS);
    return { queries, keys, h, w, c };
  });
}

// 返回 { masks: [1, K, 256, 256], iou: [1, K] }，K = 3（multimask）或 1
function predictMasks(features, imagePE, sparse, dense, multimaskOutput, store) {
  return TF.tidy(() => {
    const Ops = NS.Ops;
    const iouToken = store.get('mask_decoder.iou_token.weight').reshape([1, DIM]);
    const maskTokens = store.get('mask_decoder.mask_tokens.weight').reshape([1, NUM_MASKS, DIM]);
    const outputTokens = TF.concat([iouToken.reshape([1, 1, DIM]), maskTokens], 1);
    const tokens = TF.concat([outputTokens, sparse], 1);

    // 图像特征按 prompt 数复制（本移植只跑 batch=1）
    const src = TF.add(features, dense);
    const { queries, keys, h, w, c } = twoWayTransformer(src, imagePE, tokens, store);

    const iouTokenOut = queries.slice([0, 0, 0], [1, 1, DIM]).reshape([1, DIM]);
    const maskTokensOut = queries.slice([0, 1, 0], [1, NUM_MASKS, DIM]);

    // output_upscaling：64x64 -> 256x256，通道 256 -> 32
    let up = keys.reshape([1, h, w, c]);
    up = Ops.convTranspose2x2(up, store.get('mask_decoder.output_upscaling.0.weight'),
      store.get('mask_decoder.output_upscaling.0.bias'));
    up = Ops.layerNorm2d(up, store.get('mask_decoder.output_upscaling.1.weight'),
      store.get('mask_decoder.output_upscaling.1.bias'), 1e-6);
    up = Ops.gelu(up);
    up = Ops.convTranspose2x2(up, store.get('mask_decoder.output_upscaling.3.weight'),
      store.get('mask_decoder.output_upscaling.3.bias'));
    up = Ops.gelu(up);                                  // [1,256,256,32]

    const hyper = [];
    for (let i = 0; i < NUM_MASKS; i++) {
      const tok = maskTokensOut.slice([0, i, 0], [1, 1, DIM]).reshape([1, DIM]);
      hyper.push(mlp(tok, `mask_decoder.output_hypernetworks_mlps.${i}`, 3, store));
    }
    const hyperIn = TF.stack(hyper, 1);                 // [1,4,32]
    // up 是 NHWC，先转成 [1,32,H*W] 再和超网络向量做点积（对应 PyTorch 的 .view(b,c,h*w)）
    const flat = up.transpose([0, 3, 1, 2])
      .reshape([1, up.shape[3], up.shape[1] * up.shape[2]]);
    let masks = TF.matMul(hyperIn, flat);               // [1,4,H*W]
    masks = masks.reshape([1, NUM_MASKS, up.shape[1], up.shape[2]]);
    if (NS._decTrace) NS._decTrace({ queries, keys, maskTokensOut, up, hyperIn, masks });

    let iou = mlp(iouTokenOut, 'mask_decoder.iou_prediction_head', 3, store);

    if (multimaskOutput) {
      masks = masks.slice([0, 1, 0, 0], [1, NUM_MASKS - 1, up.shape[1], up.shape[2]]);
      iou = iou.slice([0, 1], [1, NUM_MASKS - 1]);
    } else {
      masks = masks.slice([0, 0, 0, 0], [1, 1, up.shape[1], up.shape[2]]);
      iou = iou.slice([0, 0], [1, 1]);
    }
    return { masks, iou };
  });
}

NS.MaskDecoder = { attention, mlp, mlpBlock, twoWayTransformer, predictMasks };
})(typeof window !== 'undefined' ? window : globalThis);
