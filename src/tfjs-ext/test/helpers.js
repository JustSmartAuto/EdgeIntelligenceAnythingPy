'use strict';

const path = require('path');
process.env.TFJS_PATH = process.env.TFJS_PATH || path.resolve(
  __dirname,
  '../../../reference/patchcore-tfjs/node_modules/@tensorflow/tfjs',
);

const tf = require('../src/runtime/tf');

async function setup() {
  await tf.setBackend('cpu');
  await tf.ready();
}

module.exports = { tf, setup, path };
