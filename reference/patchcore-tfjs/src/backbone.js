// Wide-ResNet / ResNet 主干（UMD）
// 拓扑严格对齐 torchvision.models.wide_resnet50_2（Bottleneck + 7x7 stem + maxpool），
// 只是把 BatchNorm 折叠进卷积（转换脚本已完成折叠），因此每层只需 conv+bias+relu。
// 前向只算到最后一个需要抽取特征的阶段（默认 layer3），与 PatchCore 的
// NetworkFeatureAggregator（到达最后抽取层即抛异常终止）行为一致。
(function (global) {
'use strict';
const TF = global.tf || (typeof require !== 'undefined' ? require('@tensorflow/tfjs') : null);
if (!TF) throw new Error('backbone.js 需要全局 tf 或可 require 的 @tensorflow/tfjs');
const PC = global.PatchCore || (global.PatchCore = {});
const ops = PC.ops || (PC.ops = require('./ops'));

const backbone = PC.backbone || (PC.backbone = {});

const DEFAULT_SPEC = {
  stemWidth: 64,
  stages: [
    { width: 128, out: 256 },
    { width: 256, out: 512 },
    { width: 512, out: 1024 },
    { width: 1024, out: 2048 },
  ],
  blocks: [3, 4, 6, 3],
  strides: [1, 2, 2, 2],
};

// 小号主干：用于 Node CPU 冒烟与数值对齐（结构相同，宽深缩小）
const TINY_SPEC = {
  stemWidth: 8,
  stages: [
    { width: 8, out: 16 },
    { width: 16, out: 32 },
    { width: 32, out: 64 },
    { width: 64, out: 128 },
  ],
  blocks: [1, 1, 1, 1],
  strides: [1, 2, 2, 2],
};

function get(tensors, name) {
  const t = tensors[name];
  if (!t) throw new Error(`缺少权重张量: ${name}`);
  return t;
}

// input: [B,H,W,3]，已做 ImageNet 归一化
// 返回 { 'layer2': [B,h,w,C], 'layer3': [...] }，只保留需要抽取的层
function forward(store, input, layers = ['layer2', 'layer3']) {
  const spec = store.spec;
  const tensors = store.tensors;
  const wanted = new Set(layers);
  const lastLayer = Math.max(...layers.map((n) => parseInt(n.replace('layer', ''), 10)));

  return TF.tidy(() => {
    let x = ops.relu(ops.conv2d(input, get(tensors, 'conv1.w'), get(tensors, 'conv1.b'), 2, 3));
    x = ops.maxPool3x3s2(x);

    const out = {};
    let inCh = spec.stemWidth;
    for (let l = 0; l < spec.stages.length; l++) {
      const st = spec.stages[l];
      for (let i = 0; i < spec.blocks[l]; i++) {
        const pre = `layer${l + 1}.${i}.`;
        const stride = i === 0 ? spec.strides[l] : 1;
        const useDown = i === 0 && (stride !== 1 || inCh !== st.out);
        const residual = useDown
          ? ops.conv1x1(x, get(tensors, pre + 'downsample.w'), get(tensors, pre + 'downsample.b'), stride)
          : x;
        let y = ops.relu(ops.conv1x1(x, get(tensors, pre + 'conv1.w'), get(tensors, pre + 'conv1.b'), 1));
        y = ops.relu(ops.conv2d(y, get(tensors, pre + 'conv2.w'), get(tensors, pre + 'conv2.b'), stride, 1));
        y = ops.conv1x1(y, get(tensors, pre + 'conv3.w'), get(tensors, pre + 'conv3.b'), 1);
        x = ops.relu(TF.add(y, residual));
        inCh = st.out;
      }
      const name = `layer${l + 1}`;
      if (wanted.has(name)) out[name] = x;
      if (l + 1 >= lastLayer) break;
    }
    return out;
  });
}

backbone.DEFAULT_SPEC = DEFAULT_SPEC;
backbone.TINY_SPEC = TINY_SPEC;
backbone.forward = forward;
})(typeof window !== 'undefined' ? window : globalThis);
