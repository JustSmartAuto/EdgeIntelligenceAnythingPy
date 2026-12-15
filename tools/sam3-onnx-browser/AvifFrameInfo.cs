using System;
using System.IO;
using System.Text;

namespace Sam3SegmentationStudio
{
    internal static class AvifFrameInfo
    {
        public static int GetFrameCount(string path)
        {
            using (var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read))
            {
                while (TryReadBox(stream, stream.Length, out string type, out long content, out long end))
                {
                    if (type != "moov")
                    {
                        stream.Position = end;
                        continue;
                    }
                    int count = FindSampleCount(stream, content, end);
                    return Math.Max(1, count);
                }
            }
            return 1;
        }

        private static int FindSampleCount(Stream stream, long start, long end)
        {
            stream.Position = start;
            while (TryReadBox(stream, end, out string type, out long content, out long boxEnd))
            {
                if (type == "stsz" && boxEnd - content >= 12)
                {
                    stream.Position = content + 4;
                    ReadUInt32(stream);
                    uint count = ReadUInt32(stream);
                    if (count > 0 && count <= int.MaxValue) return (int)count;
                }
                if (type == "trak" || type == "mdia" || type == "minf" || type == "stbl")
                {
                    int count = FindSampleCount(stream, content, boxEnd);
                    if (count > 0) return count;
                }
                stream.Position = boxEnd;
            }
            return 0;
        }

        private static bool TryReadBox(Stream stream, long limit, out string type, out long content, out long end)
        {
            type = null;
            content = 0;
            end = 0;
            long start = stream.Position;
            if (start < 0 || start + 8 > limit) return false;
            uint size32 = ReadUInt32(stream);
            type = Encoding.ASCII.GetString(ReadBytes(stream, 4));
            long size = size32;
            long header = 8;
            if (size32 == 1)
            {
                size = ReadUInt64(stream);
                header = 16;
            }
            else if (size32 == 0)
            {
                size = limit - start;
            }
            if (size < header || start + size > limit) return false;
            content = start + header;
            end = start + size;
            return true;
        }

        private static uint ReadUInt32(Stream stream)
        {
            byte[] bytes = ReadBytes(stream, 4);
            return ((uint)bytes[0] << 24) | ((uint)bytes[1] << 16) | ((uint)bytes[2] << 8) | bytes[3];
        }

        private static long ReadUInt64(Stream stream)
        {
            byte[] bytes = ReadBytes(stream, 8);
            ulong value = 0;
            for (int i = 0; i < 8; i++) value = (value << 8) | bytes[i];
            if (value > long.MaxValue) throw new InvalidDataException("AVIF box 大小超出支持范围。");
            return (long)value;
        }

        private static byte[] ReadBytes(Stream stream, int count)
        {
            var bytes = new byte[count];
            int offset = 0;
            while (offset < count)
            {
                int read = stream.Read(bytes, offset, count - offset);
                if (read <= 0) throw new EndOfStreamException("AVIF 文件头不完整。");
                offset += read;
            }
            return bytes;
        }
    }
}
