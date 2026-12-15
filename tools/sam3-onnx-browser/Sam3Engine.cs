using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Sam3SegmentationStudio
{
    internal sealed class PromptPoint
    {
        public double X { get; set; }
        public double Y { get; set; }
        public long Label { get; set; }
    }

    internal sealed class PromptBox
    {
        public double X1 { get; set; }
        public double Y1 { get; set; }
        public double X2 { get; set; }
        public double Y2 { get; set; }
    }

    internal sealed class ImageEmbedding
    {
        public float[][] Features { get; set; }
    }

    internal sealed class SegmentationResult
    {
        public bool[] Mask { get; set; }
        public float[] Scores { get; set; }
        public int BestIndex { get; set; }
        public int Width { get; set; }
        public int Height { get; set; }
        public long DecoderMilliseconds { get; set; }
    }

    internal sealed class Sam3Engine : IDisposable
    {
        public const int InputSize = 1008;
        private const string ResourcePrefix = "Sam3SegmentationStudio.Models.";
        private static readonly string[] ModelNames =
        {
            "vision_encoder_q4f16.onnx",
            "vision_encoder_q4f16.onnx_data",
            "prompt_encoder_mask_decoder_q4f16.onnx",
            "prompt_encoder_mask_decoder_q4f16.onnx_data"
        };

        private readonly object _sync = new object();
        private InferenceSession _encoder;
        private InferenceSession _decoder;
        private bool _initialized;

        public Task InitializeAsync()
        {
            return Task.Run(() =>
            {
                lock (_sync)
                {
                    if (_initialized) return;
                    string modelDirectory = ExtractModels();
                    using (var options = CreateOptions())
                    {
                        _encoder = new InferenceSession(Path.Combine(modelDirectory, ModelNames[0]), options);
                    }
                    using (var options = CreateOptions())
                    {
                        _decoder = new InferenceSession(Path.Combine(modelDirectory, ModelNames[2]), options);
                    }
                    _initialized = true;
                }
            });
        }

        public Task<ImageEmbedding> EncodeAsync(float[] pixels)
        {
            return Task.Run(() =>
            {
                lock (_sync)
                {
                    EnsureInitialized();
                    var input = new DenseTensor<float>(pixels, new[] { 1, 3, InputSize, InputSize });
                    using (var results = _encoder.Run(new[] { NamedOnnxValue.CreateFromTensor("pixel_values", input) }))
                    {
                        return new ImageEmbedding
                        {
                            Features = new[]
                            {
                                results.First(x => x.Name == "image_embeddings.0").AsEnumerable<float>().ToArray(),
                                results.First(x => x.Name == "image_embeddings.1").AsEnumerable<float>().ToArray(),
                                results.First(x => x.Name == "image_embeddings.2").AsEnumerable<float>().ToArray()
                            }
                        };
                    }
                }
            });
        }

        public Task<SegmentationResult> SegmentAsync(
            ImageEmbedding embedding,
            IList<PromptPoint> points,
            PromptBox box,
            int originalWidth,
            int originalHeight)
        {
            return Task.Run(() =>
            {
                lock (_sync)
                {
                    EnsureInitialized();
                    var stopwatch = Stopwatch.StartNew();
                    int pointCount = points.Count;
                    var pointData = new float[pointCount * 2];
                    var labelData = new long[pointCount];
                    for (int i = 0; i < pointCount; i++)
                    {
                        pointData[i * 2] = (float)(points[i].X * InputSize / originalWidth);
                        pointData[i * 2 + 1] = (float)(points[i].Y * InputSize / originalHeight);
                        labelData[i] = points[i].Label;
                    }

                    var pointTensor = new DenseTensor<float>(pointData, new[] { 1, 1, pointCount, 2 });
                    var labelTensor = new DenseTensor<long>(labelData, new[] { 1, 1, pointCount });
                    float[] boxData;
                    int boxCount;
                    if (box == null)
                    {
                        boxData = new float[0];
                        boxCount = 0;
                    }
                    else
                    {
                        boxData = new[]
                        {
                            (float)(box.X1 * InputSize / originalWidth),
                            (float)(box.Y1 * InputSize / originalHeight),
                            (float)(box.X2 * InputSize / originalWidth),
                            (float)(box.Y2 * InputSize / originalHeight)
                        };
                        boxCount = 1;
                    }

                    var boxTensor = new DenseTensor<float>(boxData, new[] { 1, boxCount, 4 });
                    var inputs = new List<NamedOnnxValue>
                    {
                        NamedOnnxValue.CreateFromTensor("input_points", pointTensor),
                        NamedOnnxValue.CreateFromTensor("input_labels", labelTensor),
                        NamedOnnxValue.CreateFromTensor("input_boxes", boxTensor)
                    };
                    for (int i = 0; i < 3; i++)
                    {
                        int[] shape = EmbeddingShape(i);
                        inputs.Add(NamedOnnxValue.CreateFromTensor(
                            "image_embeddings." + i,
                            new DenseTensor<float>(embedding.Features[i], shape)));
                    }

                    using (var results = _decoder.Run(inputs))
                    {
                        float[] scores = results.First(x => x.Name == "iou_scores").AsEnumerable<float>().ToArray();
                        var maskValue = results.First(x => x.Name == "pred_masks");
                        var maskTensor = maskValue.AsTensor<float>();
                        int[] dimensions = maskTensor.Dimensions.ToArray();
                        float[] masks = maskTensor.ToArray();
                        int best = 0;
                        for (int i = 1; i < scores.Length; i++)
                        {
                            if (scores[i] > scores[best]) best = i;
                        }

                        int maskHeight = dimensions[dimensions.Length - 2];
                        int maskWidth = dimensions[dimensions.Length - 1];
                        int maskArea = maskHeight * maskWidth;
                        var selected = new float[maskArea];
                        Array.Copy(masks, best * maskArea, selected, 0, maskArea);
                        float[] modelSize = ResizeBilinear(selected, maskWidth, maskHeight, InputSize, InputSize);
                        float[] originalSize = ResizeBilinear(modelSize, InputSize, InputSize, originalWidth, originalHeight);
                        var mask = new bool[originalSize.Length];
                        for (int i = 0; i < originalSize.Length; i++) mask[i] = originalSize[i] > 0f;

                        stopwatch.Stop();
                        return new SegmentationResult
                        {
                            Mask = mask,
                            Scores = scores,
                            BestIndex = best,
                            Width = originalWidth,
                            Height = originalHeight,
                            DecoderMilliseconds = stopwatch.ElapsedMilliseconds
                        };
                    }
                }
            });
        }

        private static int[] EmbeddingShape(int index)
        {
            switch (index)
            {
                case 0: return new[] { 1, 32, 288, 288 };
                case 1: return new[] { 1, 64, 144, 144 };
                default: return new[] { 1, 256, 72, 72 };
            }
        }

        private static float[] ResizeBilinear(float[] source, int sourceWidth, int sourceHeight, int width, int height)
        {
            var output = new float[width * height];
            float scaleX = (float)sourceWidth / width;
            float scaleY = (float)sourceHeight / height;
            for (int y = 0; y < height; y++)
            {
                float sy = (y + 0.5f) * scaleY - 0.5f;
                int y0 = (int)Math.Floor(sy);
                int y1 = y0 + 1;
                float fy = sy - y0;
                y0 = Math.Max(0, Math.Min(sourceHeight - 1, y0));
                y1 = Math.Max(0, Math.Min(sourceHeight - 1, y1));
                for (int x = 0; x < width; x++)
                {
                    float sx = (x + 0.5f) * scaleX - 0.5f;
                    int x0 = (int)Math.Floor(sx);
                    int x1 = x0 + 1;
                    float fx = sx - x0;
                    x0 = Math.Max(0, Math.Min(sourceWidth - 1, x0));
                    x1 = Math.Max(0, Math.Min(sourceWidth - 1, x1));
                    float top = source[y0 * sourceWidth + x0] * (1f - fx) + source[y0 * sourceWidth + x1] * fx;
                    float bottom = source[y1 * sourceWidth + x0] * (1f - fx) + source[y1 * sourceWidth + x1] * fx;
                    output[y * width + x] = top * (1f - fy) + bottom * fy;
                }
            }
            return output;
        }

        private static SessionOptions CreateOptions()
        {
            return new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING
            };
        }

        private static string ExtractModels()
        {
            string directory = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "EdgeIntelligence", "Sam3SegmentationStudio", "Models", "q4f16");
            Directory.CreateDirectory(directory);
            Assembly assembly = typeof(Sam3Engine).Assembly;
            foreach (string name in ModelNames)
            {
                using (Stream resource = assembly.GetManifestResourceStream(ResourcePrefix + name))
                {
                    if (resource == null)
                    {
                        throw new InvalidOperationException("EXE 中缺少模型资源：" + name + "。请先执行 build.ps1 构建完整版本。");
                    }
                    string target = Path.Combine(directory, name);
                    if (File.Exists(target) && new FileInfo(target).Length == resource.Length) continue;
                    string temporary = target + ".tmp";
                    using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        resource.CopyTo(file);
                    }
                    if (File.Exists(target)) File.Delete(target);
                    File.Move(temporary, target);
                }
            }
            return directory;
        }

        private void EnsureInitialized()
        {
            if (!_initialized) throw new InvalidOperationException("模型尚未加载完成。");
        }

        public void Dispose()
        {
            _encoder?.Dispose();
            _decoder?.Dispose();
        }
    }
}
