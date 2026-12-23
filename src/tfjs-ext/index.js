'use strict';

const runtime = {
  tf: require('./src/runtime/tf'),
  ...require('./src/runtime/numeric'),
  ...require('./src/runtime/backend'),
  ...require('./src/runtime/capability'),
};

const ops = require('./src/ops');
const algorithms = require('./src/algorithms');
const onnx = require('./src/export/onnx-dynamic');
const benchmark = require('./src/benchmark/bench');

module.exports = { runtime, ops, algorithms, onnx, benchmark };
