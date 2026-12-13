// TinyViT 图像编码器（UMD）
// 对齐 nanosam/mobile_sam/modeling/tiny_vit_sam.py:
//   PatchEmbed(2x Conv3x3/s2 + GELU) -> [ConvLayer(MBConv x2) + PatchMerging]
//   -> 3 x BasicLayer(window attention + depthwise local_conv + MLP + PatchMerging)
//   -> neck(1x1 conv + LayerNorm2d + 3x3 conv + LayerNorm2d) 输出 256x64x64
// 布局说明：PyTorch 用 NCHW，这里全程 NHWC（TF.js 原生），张量语义一一对应。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('tinyvit.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');

const NS = global.NanoSAM || (global.NanoSAM = {});
const O = NS.Ops;

// build_sam_vit_t 的固定结构参数
const ARCH = {
  embedDims: [64, 128, 160, 320],
  depths: [2, 2, 6, 2],
  numHeads: [2, 4, 5, 10],
  windowSizes: [7, 7, 14, 7],
  resolution: 256,        // 1024 / 4
  mlpRatio: 4,
  localConvSize: 3,
};

const LN_EPS = 1e-5;      // nn.LayerNorm 默认
const LN2D_EPS = 1e-6;    // LayerNorm2d 默认

// ---------- 基础块 ----------
function patchEmbed(x, store) {
  let y = O.conv2d(x, store.conv('image_encoder.patch_embed.seq.0.weight'),
    store.get('image_encoder.patch_embed.seq.0.bias'), 2, 1);
  y = O.gelu(y);
  return O.conv2d(y, store.conv('image_encoder.patch_embed.seq.2.weight'),
    store.get('image_encoder.patch_embed.seq.2.bias'), 2, 1);
}

function mbconv(x, store, prefix) {
  let y = O.conv2d(x, store.conv(`${prefix}.conv1.weight`), store.get(`${prefix}.conv1.bias`), 1);
  y = O.gelu(y);
  y = O.depthwiseConv2d(y, store.depthwise(`${prefix}.conv2.weight`),
    store.get(`${prefix}.conv2.bias`), 1);
  y = O.gelu(y);
  y = O.conv2d(y, store.conv(`${prefix}.conv3.weight`), store.get(`${prefix}.conv3.bias`), 1);
  return O.gelu(TF.add(y, x));
}

// PatchMerging：输入/输出都是 NHWC 4D；outDim=320 时空间步长退化为 1（保持 64x64）
function patchMerging(x, store, prefix, outDim, stride) {
  let y = O.conv2d(x, store.conv(`${prefix}.conv1.weight`), store.get(`${prefix}.conv1.bias`), 1);
  y = O.gelu(y);
  y = O.depthwiseConv2d(y, store.depthwise(`${prefix}.conv2.weight`),
    store.get(`${prefix}.conv2.bias`), stride, 1);
  y = O.gelu(y);
  return O.conv2d(y, store.conv(`${prefix}.conv3.weight`), store.get(`${prefix}.conv3.bias`), 1);
}

// 窗口切分：[B,H,W,C] -> [B*nH*nW, ws*ws, C]
function windowPartition(x, H, W, ws) {
  const [B, , , C] = x.shape;
  const padB = (ws - (H % ws)) % ws;
  const padR = (ws - (W % ws)) % ws;
  const pH = H + padB, pW = W + padR;
  let y = x;
  if (padB || padR) y = TF.pad(y, [[0, 0], [0, padB], [0, padR], [0, 0]]);
  const nH = pH / ws, nW = pW / ws;
  const win = y.reshape([B, nH, ws, nW, ws, C])
    .transpose([0, 1, 3, 2, 4, 5])
    .reshape([B * nH * nW, ws * ws, C]);
  return { win, B, C, nH, nW, pH, pW, padB, padR };
}

function windowReverse(w, meta, H, W, ws) {
  const { B, C, nH, nW, pH, pW, padB, padR } = meta;
  let y = w.reshape([B, nH, nW, ws, ws, C])
    .transpose([0, 1, 3, 2, 4, 5])
    .reshape([B, pH, pW, C]);
  if (padB || padR) y = y.slice([0, 0, 0, 0], [B, H, W, C]);
  return y.reshape([B, H * W, C]);
}

function windowAttention(x, H, W, cfg, store, prefix) {
  const ws = cfg.windowSize;
  const heads = cfg.numHeads;
  const meta = windowPartition(x.reshape([x.shape[0], H, W, x.shape[2]]), H, W, ws);
  const { win } = meta;
  const dim = win.shape[2];
  const N = ws * ws;
  const kd = dim / heads;
  const scale = 1 / Math.sqrt(kd);

  const xn = O.layerNorm(win, store.get(`${prefix}.attn.norm.weight`),
    store.get(`${prefix}.attn.norm.bias`), LN_EPS);
  const qkv = O.linear(xn, store.linear(`${prefix}.attn.qkv.weight`),
    store.get(`${prefix}.attn.qkv.bias`));
  const grouped = qkv.reshape([meta.win.shape[0], N, heads, 3 * kd]);
  const slice = (start) => grouped.slice([0, 0, 0, start], [-1, N, heads, kd]).transpose([0, 2, 1, 3]);
  const q = slice(0);
  const k = slice(kd);
  const v = slice(2 * kd);

  // 相对位置偏置 ab：该 checkpoint 下 PyTorch 缓存的 ab 恒为 0（见 convert_weights.py 说明），
  // 因此权重包里通常不存在该张量；存在时才做加法。
  let logits = TF.mul(TF.matMul(q, k.transpose([0, 1, 3, 2])), scale);
  if (store.has(`${prefix}.attn.ab`)) logits = TF.add(logits, store.get(`${prefix}.attn.ab`));
  const attn = TF.softmax(logits, -1);
  let out = TF.matMul(attn, v).transpose([0, 2, 1, 3]).reshape([meta.win.shape[0], N, dim]);
  out = O.linear(out, store.linear(`${prefix}.attn.proj.weight`),
    store.get(`${prefix}.attn.proj.bias`));
  if (NS._traceHook) NS._traceHook(prefix, { xn, q, k, v, logits, attn, out });
  return windowReverse(out, meta, H, W, ws);
}

function tinyvitBlock(x, H, W, cfg, store, prefix) {
  const [B, , C] = x.shape;
  const attnOut = windowAttention(x, H, W, cfg, store, prefix);
  let y = TF.add(x, attnOut);

  // depthwise local_conv（注意力与 MLP 之间）
  const y4 = y.reshape([B, H, W, C]);
  y = O.depthwiseConv2d(y4, store.depthwise(`${prefix}.local_conv.weight`),
    store.get(`${prefix}.local_conv.bias`), 1).reshape([B, H * W, C]);

  // MLP
  const xn = O.layerNorm(y, store.get(`${prefix}.mlp.norm.weight`),
    store.get(`${prefix}.mlp.norm.bias`), LN_EPS);
  let h = O.linear(xn, store.linear(`${prefix}.mlp.fc1.weight`), store.get(`${prefix}.mlp.fc1.bias`));
  h = O.gelu(h);
  h = O.linear(h, store.linear(`${prefix}.mlp.fc2.weight`), store.get(`${prefix}.mlp.fc2.bias`));
  return TF.add(y, h);
}

// ---------- 编码器主体 ----------
// x: [1,1024,1024,3]（已按 pixel_mean/std 归一化）-> [1,64,64,256]
function encode(x, store, onStage) {
  return TF.tidy(() => {
    let t = patchEmbed(x, store);                       // [1,256,256,64]
    if (onStage) onStage('patch_embed', t);

    // stage 0：ConvLayer（MBConv x2）后接 PatchMerging
    for (let i = 0; i < ARCH.depths[0]; i++) {
      t = mbconv(t, store, `image_encoder.layers.0.blocks.${i}`);
    }
    if (onStage) onStage('stage0', t);
    t = patchMerging(t, store, 'image_encoder.layers.0.downsample', ARCH.embedDims[1], 2);
    let H = t.shape[1], W = t.shape[2];                 // 128 x 128
    let tensors = t.reshape([1, H * W, t.shape[3]]);    // 展平成 token 序列
    if (onStage) onStage('downsample0', tensors);

    // stage 1~3：窗口注意力层
    for (let s = 1; s < 4; s++) {
      const cfg = {
        windowSize: ARCH.windowSizes[s],
        numHeads: ARCH.numHeads[s],
      };
      for (let i = 0; i < ARCH.depths[s]; i++) {
        tensors = tinyvitBlock(tensors, H, W, cfg, store, `image_encoder.layers.${s}.blocks.${i}`);
      }
      if (onStage) onStage(`stage${s}`, tensors);
      if (s < 3) {
        const outDim = ARCH.embedDims[s + 1];
        const stride = outDim === 320 ? 1 : 2;
        const x4 = tensors.reshape([1, H, W, tensors.shape[2]]);
        const merged = patchMerging(x4, store, `image_encoder.layers.${s}.downsample`, outDim, stride);
        H = merged.shape[1];
        W = merged.shape[2];
        tensors = merged.reshape([1, H * W, outDim]);
        if (onStage) onStage(`downsample${s}`, tensors);
      }
    }

    // neck：1x1 conv -> LN2d -> 3x3 conv -> LN2d（均无 bias）
    let f = tensors.reshape([1, H, W, ARCH.embedDims[3]]);
    f = O.conv2d(f, store.conv('image_encoder.neck.0.weight'), null, 1);
    f = O.layerNorm2d(f, store.get('image_encoder.neck.1.weight'),
      store.get('image_encoder.neck.1.bias'), LN2D_EPS);
    f = O.conv2d(f, store.conv('image_encoder.neck.2.weight'), null, 1);
    f = O.layerNorm2d(f, store.get('image_encoder.neck.3.weight'),
      store.get('image_encoder.neck.3.bias'), LN2D_EPS);
    if (onStage) onStage('neck', f);
    return f;                                            // [1,64,64,256]
  });
}

NS.TinyViT = { ARCH, encode, patchEmbed, mbconv, patchMerging, tinyvitBlock };
})(typeof window !== 'undefined' ? window : globalThis);
