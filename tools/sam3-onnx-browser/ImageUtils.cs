using System;
using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using ImageMagick;

namespace Sam3SegmentationStudio
{
    internal static class ImageUtils
    {
        public static BitmapSource Load(string path, int frameIndex = 0)
        {
            if (IsAvif(path)) return LoadAvifFrame(path, frameIndex);
            var image = new BitmapImage();
            image.BeginInit();
            image.CacheOption = BitmapCacheOption.OnLoad;
            image.CreateOptions = BitmapCreateOptions.IgnoreColorProfile;
            image.UriSource = new Uri(path, UriKind.Absolute);
            image.EndInit();
            var converted = new FormatConvertedBitmap(image, PixelFormats.Bgr24, null, 0);
            converted.Freeze();
            return converted;
        }

        public static int GetFrameCount(string path)
        {
            return IsAvif(path) ? AvifFrameInfo.GetFrameCount(path) : 1;
        }

        private static bool IsAvif(string path)
        {
            string extension = Path.GetExtension(path);
            return string.Equals(extension, ".avif", StringComparison.OrdinalIgnoreCase) ||
                   string.Equals(extension, ".avifs", StringComparison.OrdinalIgnoreCase);
        }

        private static BitmapSource LoadAvifFrame(string path, int frameIndex)
        {
            var settings = new MagickReadSettings
            {
                FrameIndex = (uint)frameIndex,
                FrameCount = 1u
            };
            using (var image = new MagickImage(path, settings))
            {
                image.AutoOrient();
                int width = (int)image.Width;
                int height = (int)image.Height;
                byte[] pixels = image.GetPixels().ToByteArray(PixelMapping.BGR);
                var bitmap = BitmapSource.Create(width, height, 96, 96, PixelFormats.Bgr24, null, pixels, width * 3);
                bitmap.Freeze();
                return bitmap;
            }
        }

        public static float[] CreateInputTensor(BitmapSource source)
        {
            const int size = Sam3Engine.InputSize;
            var visual = new DrawingVisual();
            RenderOptions.SetBitmapScalingMode(visual, BitmapScalingMode.HighQuality);
            using (DrawingContext context = visual.RenderOpen())
            {
                context.DrawImage(source, new Rect(0, 0, size, size));
            }
            var resized = new RenderTargetBitmap(size, size, 96, 96, PixelFormats.Pbgra32);
            resized.Render(visual);
            resized.Freeze();
            int stride = size * 4;
            var bgr = new byte[stride * size];
            resized.CopyPixels(bgr, stride, 0);
            int plane = size * size;
            var tensor = new float[plane * 3];
            for (int i = 0; i < plane; i++)
            {
                int offset = i * 4;
                tensor[i] = bgr[offset + 2] / 127.5f - 1f;
                tensor[plane + i] = bgr[offset + 1] / 127.5f - 1f;
                tensor[plane * 2 + i] = bgr[offset] / 127.5f - 1f;
            }
            return tensor;
        }

        public static BitmapSource CreateOverlay(BitmapSource source, bool[] mask)
        {
            int width = source.PixelWidth;
            int height = source.PixelHeight;
            int sourceStride = width * 3;
            var bgr = new byte[sourceStride * height];
            source.CopyPixels(bgr, sourceStride, 0);
            int targetStride = width * 4;
            var bgra = new byte[targetStride * height];
            const byte maskB = 43;
            const byte maskG = 125;
            const byte maskR = 176;
            const double alpha = 0.48;
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    int index = y * width + x;
                    int sourceOffset = index * 3;
                    int targetOffset = index * 4;
                    if (mask[index])
                    {
                        bool edge = x == 0 || y == 0 || x == width - 1 || y == height - 1 ||
                                    !mask[index - 1] || !mask[index + 1] ||
                                    !mask[index - width] || !mask[index + width];
                        if (edge)
                        {
                            bgra[targetOffset] = 31;
                            bgra[targetOffset + 1] = 102;
                            bgra[targetOffset + 2] = 150;
                        }
                        else
                        {
                            bgra[targetOffset] = Blend(bgr[sourceOffset], maskB, alpha);
                            bgra[targetOffset + 1] = Blend(bgr[sourceOffset + 1], maskG, alpha);
                            bgra[targetOffset + 2] = Blend(bgr[sourceOffset + 2], maskR, alpha);
                        }
                    }
                    else
                    {
                        bgra[targetOffset] = bgr[sourceOffset];
                        bgra[targetOffset + 1] = bgr[sourceOffset + 1];
                        bgra[targetOffset + 2] = bgr[sourceOffset + 2];
                    }
                    bgra[targetOffset + 3] = 255;
                }
            }
            var overlay = BitmapSource.Create(width, height, 96, 96, PixelFormats.Bgra32, null, bgra, targetStride);
            overlay.Freeze();
            return overlay;
        }

        public static BitmapSource CreateMask(SegmentationResult result)
        {
            int stride = result.Width;
            var pixels = new byte[stride * result.Height];
            for (int i = 0; i < pixels.Length; i++) pixels[i] = result.Mask[i] ? (byte)255 : (byte)0;
            var image = BitmapSource.Create(result.Width, result.Height, 96, 96, PixelFormats.Gray8, null, pixels, stride);
            image.Freeze();
            return image;
        }

        public static byte[] EncodeAvif(BitmapSource source, bool lossless)
        {
            BitmapSource bgrSource = source.Format == PixelFormats.Bgr24
                ? source
                : new FormatConvertedBitmap(source, PixelFormats.Bgr24, null, 0);
            int width = bgrSource.PixelWidth;
            int height = bgrSource.PixelHeight;
            int stride = width * 3;
            var pixels = new byte[stride * height];
            bgrSource.CopyPixels(pixels, stride, 0);
            var settings = new MagickReadSettings
            {
                Format = MagickFormat.Bgr,
                Width = (uint)width,
                Height = (uint)height,
                Depth = 8u
            };
            using (var image = new MagickImage(pixels, settings))
            {
                image.Format = MagickFormat.Avif;
                image.Quality = lossless ? 100u : 92u;
                if (lossless) image.Settings.SetDefine("heic:lossless", "true");
                using (var stream = new MemoryStream())
                {
                    image.Write(stream, MagickFormat.Avif);
                    return stream.ToArray();
                }
            }
        }

        public static void SavePng(BitmapSource source, string path)
        {
            var encoder = new PngBitmapEncoder();
            encoder.Frames.Add(BitmapFrame.Create(source));
            using (var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None))
            {
                encoder.Save(stream);
            }
        }

        private static byte Blend(byte source, byte overlay, double alpha)
        {
            return (byte)Math.Round(source * (1.0 - alpha) + overlay * alpha);
        }
    }
}
