/* TensorFlow.js LayersModel 的本地下载与导入 */
(function () {
  "use strict";
  function download(blob, name) {
    var a = document.createElement("a"), url = URL.createObjectURL(blob);
    a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }
  async function exportModel(model, config, history) {
    var artifacts;
    await model.save(tf.io.withSaveHandler(function (a) {
      artifacts = a;
      return Promise.resolve({ modelArtifactsInfo: { dateSaved: new Date(), modelTopologyType: "JSON" } });
    }));
    var json = { format: "layers-model", generatedBy: "TensorFlow.js " + tf.version.tfjs, convertedBy: null, modelTopology: artifacts.modelTopology, weightsManifest: [{ paths: ["weights.bin"], weights: artifacts.weightSpecs }] };
    download(new Blob([JSON.stringify(json)], { type: "application/json" }), "model.json");
    download(new Blob([artifacts.weightData], { type: "application/octet-stream" }), "weights.bin");
    download(new Blob([JSON.stringify({ config: config, history: history }, null, 2)], { type: "application/json" }), "train_config.json");
  }
  async function importModel(files) {
    var list = Array.from(files), jsonFile = list.filter(function (f) { return f.name === "model.json"; })[0];
    if (!jsonFile) throw new Error("请选择训练时导出的 model.json 和 weights.bin");
    var json = JSON.parse(await jsonFile.text());
    var paths = ((json.weightsManifest || [])[0] || {}).paths || [];
    var buffers = [];
    for (var i = 0; i < paths.length; i++) {
      var f = list.filter(function (x) { return x.name === paths[i]; })[0];
      if (!f) throw new Error("缺少权重文件：" + paths[i]);
      buffers.push(await f.arrayBuffer());
    }
    var total = buffers.reduce(function (n, b) { return n + b.byteLength; }, 0), joined = new Uint8Array(total), offset = 0;
    buffers.forEach(function (b) { joined.set(new Uint8Array(b), offset); offset += b.byteLength; });
    var specs = [];
    (json.weightsManifest || []).forEach(function (m) { specs = specs.concat(m.weights); });
    return tf.loadLayersModel(tf.io.fromMemory({ modelTopology: json.modelTopology, weightSpecs: specs, weightData: joined.buffer }));
  }
  window.ModelIO = { exportModel: exportModel, importModel: importModel };
})();
