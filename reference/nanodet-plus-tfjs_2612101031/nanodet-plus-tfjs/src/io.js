// 自定义 TF.js IOHandler：把模型保存为 model.json + weights.bin
// 由于纯 JS 版 @tensorflow/tfjs 在 Node 下不注册 file:// handler，
// 这里显式实现文件系统读写，从而不依赖 @tensorflow/tfjs-node 的原生绑定。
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
        signature: modelArtifacts.signature,
        userDefinedMetadata: {
          ...(modelArtifacts.userDefinedMetadata || {}),
          classNames: modelArtifacts.userDefinedMetadata?.classNames || ['OK', 'NG'],
        },
        trainingConfig: modelArtifacts.trainingConfig,
      };
      // 删除 undefined 字段，保证 JSON 干净
      const clean = JSON.parse(JSON.stringify(manifest));
      await fs.promises.writeFile(modelPath, JSON.stringify(clean, null, 2));
      if (modelArtifacts.weightData) {
        const buf = Buffer.from(modelArtifacts.weightData);
        await fs.promises.writeFile(weightsPath, buf);
      }
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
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
        trainingConfig: manifest.trainingConfig,
        userDefinedMetadata: manifest.userDefinedMetadata,
        signature: manifest.signature,
      };
    },
  };
}

module.exports = { fileSystemHandler };
