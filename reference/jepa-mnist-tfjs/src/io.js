// 自定义 TF.js IOHandler：把模型保存为 model.json + weights.bin
// 与 ../vit-mnist-tfjs_2612111155/vit-mnist-tfjs/src/io.js 同源：Node 显式文件系统读写，不依赖 tfjs-node。
const fs = require('fs');
const path = require('path');

function ensureDir(file) {
  const dir = path.dirname(file);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
}

function fileSystemHandler(modelJsonPath, weightsFileName = 'weights.bin') {
  const modelPath = path.resolve(modelJsonPath);
  const weightsPath = path.join(path.dirname(modelPath), weightsFileName);

  return {
    async save(modelArtifacts) {
      ensureDir(modelPath);
      const manifest = {
        format: modelArtifacts.format,
        generatedBy: modelArtifacts.generatedBy,
        convertedBy: modelArtifacts.convertedBy,
        modelTopology: modelArtifacts.modelTopology,
        weightSpecs: modelArtifacts.weightSpecs,
        userDefinedMetadata: modelArtifacts.userDefinedMetadata,
      };
      const clean = JSON.parse(JSON.stringify(manifest));
      await fs.promises.writeFile(modelPath, JSON.stringify(clean, null, 2));
      if (modelArtifacts.weightData) {
        await fs.promises.writeFile(weightsPath, Buffer.from(modelArtifacts.weightData));
      }
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelConfigBytes: fs.statSync(modelPath).size,
          weightsBytes: fs.existsSync(weightsPath) ? fs.statSync(weightsPath).size : 0,
        },
      };
    },

    async load() {
      if (!fs.existsSync(modelPath)) throw new Error(`模型文件不存在: ${modelPath}`);
      const manifest = JSON.parse(await fs.promises.readFile(modelPath, 'utf8'));
      let weightData = null;
      if (fs.existsSync(weightsPath)) {
        const buf = await fs.promises.readFile(weightsPath);
        weightData = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      }
      return {
        format: manifest.format || 'layers-model',
        generatedBy: manifest.generatedBy || '',
        convertedBy: manifest.convertedBy || '',
        modelTopology: manifest.modelTopology,
        weightSpecs: manifest.weightSpecs || [],
        weightData,
        userDefinedMetadata: manifest.userDefinedMetadata,
      };
    },
  };
}

module.exports = { fileSystemHandler };
