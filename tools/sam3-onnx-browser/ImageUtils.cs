using System;
using System.IO;
using System.Windows;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace Sam3SegmentationStudio
{
    internal static class ImageUtils
    {
        public static BitmapSource Load(string path)
        {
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
