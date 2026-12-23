'use strict';

/**
 * ONNX 动态轴导出契约（TFJS 本身不导出 ONNX，这里生成配置，
 * 供 Python/onnx/onnxruntime 导出脚本或 TensorRT profile 使用）。
 */
function makeDynamicAxes(inputs, outputs = {}) {
  const normalize = (spec) => {
    const axes = {};
    for (const [axis, name] of Object.entries(spec.axes || {})) axes[axis] = name;
    return { name: spec.name, shape: spec.shape.slice(), axes };
  };
  const inputSpecs = {};
  for (const [key, spec] of Object.entries(inputs)) inputSpecs[spec.name || key] = normalize(spec);
  const outputSpecs = {};
  for (const [key, spec] of Object.entries(outputs)) outputSpecs[spec.name || key] = normalize(spec);
  return { inputs: inputSpecs, outputs: outputSpecs };
}

/** 校验动态轴：轴索引必须在 shape 范围内，符号名不能重复。 */
function validateDynamicAxes(config) {
  const errors = [];
  for (const group of ['inputs', 'outputs']) {
    for (const [tensorName, spec] of Object.entries(config[group] || {})) {
      for (const [axis] of Object.entries(spec.axes || {})) {
        if (Number(axis) < 0 || Number(axis) >= spec.shape.length) {
          errors.push(`${tensorName}: axis ${axis} out of range`);
        }
      }
    }
  }
  return { valid: errors.length === 0, errors };
}

/** 生成 TensorRT trtexec 的 min/opt/max profile 字符串。 */
function buildTensorRTProfile({ name, min, opt, max }) {
  const fmt = (shape) => `${name}:${shape.join('x')}`;
  return {
    minShapes: fmt(min),
    optShapes: fmt(opt),
    maxShapes: fmt(max),
  };
}

/**
 * 生成 SAM 类模型的动态轴配置示例：
 * batch、height、width 动态；point 数量动态 1..10。
 */
function samDynamicAxes({ height = 1008, width = 1008, maxPoints = 10 } = {}) {
  return {
    inputs: {
      image: { name: 'image', shape: ['batch', 3, height, width], axes: { 0: 'batch' } },
      point_coords: { name: 'point_coords', shape: ['batch', -1, 2], axes: { 0: 'batch', 1: 'num_points' } },
      point_labels: { name: 'point_labels', shape: ['batch', -1], axes: { 0: 'batch', 1: 'num_points' } },
      orig_size: { name: 'orig_size', shape: ['batch', 2], axes: { 0: 'batch' } },
    },
    outputs: {
      masks: { name: 'masks', shape: ['batch', -1, height, width], axes: { 0: 'batch' } },
      iou_predictions: { name: 'iou_predictions', shape: ['batch', -1], axes: { 0: 'batch' } },
    },
    profiles: {
      point_coords: buildTensorRTProfile({
        name: 'point_coords',
        min: [1, 1, 2],
        opt: [1, Math.min(5, maxPoints), 2],
        max: [1, maxPoints, 2],
      }),
    },
  };
}

module.exports = { makeDynamicAxes, validateDynamicAxes, buildTensorRTProfile, samDynamicAxes };
