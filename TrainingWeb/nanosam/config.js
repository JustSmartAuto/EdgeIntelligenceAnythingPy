// NanoSAM / MobileSAM · TensorFlow.js 移植版配置
// 结构对齐 ../nvidia-docs/nanosam-main/nanosam/mobile_sam/build_sam.py::build_sam_vit_t
//   TinyViT(img=1024, embed=[64,128,160,320], depths=[2,2,6,2], heads=[2,4,5,10], win=[7,7,14,7])
//   + PromptEncoder(embed=256, mask_in_chans=16)
//   + MaskDecoder(transformer_dim=256, TwoWayTransformer(depth=2, heads=8, mlp=2048), iou_head_depth=3)
const path = require('path');

const ROOT = __dirname;

const config = {
  // 模型权重包（scripts/convert_weights.py 产出的自定义格式）
  modelDir: path.join(ROOT, 'models'),
  manifestName: 'manifest.json',
  weightsName: 'weights.bin',

  // PyTorch 参考输出（scripts/export_reference.py 产出，用于数值对齐）
  refDir: path.join(ROOT, 'models', 'reference'),

  // 图像编码器
  imageSize: 1024,
  patchSize: 16,          // 仅用于说明：TinyViT 用 4x 下采样卷积，等价 patch 16
  embedDim: 256,          // prompt / mask decoder 通道
  embeddingSize: 64,      // 1024 / 16

  // 归一化（Sam 里 register_buffer 的 pixel_mean / pixel_std，作用在 0..255 RGB 上）
  pixelMean: [123.675, 116.28, 103.53],
  pixelStd: [58.395, 57.12, 57.375],

  maskThreshold: 0.0,     // Sam.mask_threshold，logits > 0 视为前景

  // TinyViT 结构参数（与 build_sam_vit_t 完全一致）
  tinyvit: {
    embedDims: [64, 128, 160, 320],
    depths: [2, 2, 6, 2],
    numHeads: [2, 4, 5, 10],
    windowSizes: [7, 7, 14, 7],
    mlpRatio: 4.0,
    mbconvExpandRatio: 4.0,
    localConvSize: 3,
    stageResolution: [256, 128, 64, 64], // 各 stage 的 token 网格边长（1024/4 起，逐级 /2）
  },

  // 浏览器侧服务
  port: 8888,
};

module.exports = { config, ROOT };
