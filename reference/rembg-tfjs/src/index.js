/**
 * rembg-tfjs：用 TensorFlow.js 复刻 rembg 的去背景流程。
 */

const { GraphModel, ConvPlan } = require('./graph');
const {
  preprocess, resizeLanczos3, normalizeRgb, toRgb, buildCoeffs, lanczos,
  U2NET_MEAN, U2NET_STD,
} = require('./preprocess');
const { minMaxNormalize, maskFromPrediction } = require('./postprocess');
const {
  postProcessMask, naiveCutout, putAlphaCutout, applyBackgroundColor,
  greyErode, greyDilate, gaussianBlur,
} = require('./cutout');
const {
  U2netSession, createModel, loadModelFromDir, loadModelFromUrl,
} = require('./session');
const { decodePng, encodePng } = require('./png');

module.exports = {
  GraphModel,
  ConvPlan,
  U2netSession,
  createModel,
  loadModelFromDir,
  loadModelFromUrl,
  preprocess,
  resizeLanczos3,
  normalizeRgb,
  toRgb,
  buildCoeffs,
  lanczos,
  U2NET_MEAN,
  U2NET_STD,
  minMaxNormalize,
  maskFromPrediction,
  postProcessMask,
  naiveCutout,
  putAlphaCutout,
  applyBackgroundColor,
  greyErode,
  greyDilate,
  gaussianBlur,
  decodePng,
  encodePng,
};
