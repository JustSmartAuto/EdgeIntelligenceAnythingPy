/*!
 * 图像预处理：加载图片、缩放到工作分辨率、转张量。
 */
(function (global) {
  "use strict";

  function loadImage(url) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () { resolve(img); };
      img.onerror = function () { reject(new Error("图片加载失败：" + url)); };
      img.src = url;
    });
  }

  /** 缩放到最长边不超过 maxSide，返回离屏画布（保持宽高比） */
  function toWorkingCanvas(image, maxSide) {
    var scale = Math.min(1, maxSide / Math.max(image.naturalWidth, image.naturalHeight));
    var width = Math.max(2, Math.round(image.naturalWidth * scale));
    var height = Math.max(2, Math.round(image.naturalHeight * scale));
    var canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, width, height);
    return { canvas: canvas, width: width, height: height, scale: scale };
  }

  function readRgb(canvas) {
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    var data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    var rgb = new Uint8Array(canvas.width * canvas.height * 3);
    for (var i = 0, p = 0; i < data.length; i += 4, p += 3) {
      rgb[p] = data[i];
      rgb[p + 1] = data[i + 1];
      rgb[p + 2] = data[i + 2];
    }
    return rgb;
  }

  function rgbToTensor(rgb, width, height) {
    var tf = global.tf;
    var values = new Float32Array(rgb.length);
    for (var i = 0; i < rgb.length; i++) values[i] = rgb[i] / 255;
    return tf.tensor4d(values, [1, height, width, 3]);
  }

  global.PDGImage = { loadImage: loadImage, toWorkingCanvas: toWorkingCanvas, readRgb: readRgb, rgbToTensor: rgbToTensor };
})(typeof window !== "undefined" ? window : globalThis);
