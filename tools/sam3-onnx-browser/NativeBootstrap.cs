using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using ImageMagick;

namespace Sam3SegmentationStudio
{
    internal static class NativeBootstrap
    {
        private static readonly Dictionary<string, long> Libraries = new Dictionary<string, long>
        {
            { "onnxruntime_providers_shared.dll", 22048 },
            { "onnxruntime.dll", 13006392 },
            { "Magick.Native-Q8-x64.dll", 25172144 }
        };
        private static readonly List<IntPtr> Handles = new List<IntPtr>();

        public static void Initialize()
        {
            string directory = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "EdgeIntelligence", "Sam3SegmentationStudio", "Native", "1.21.0-avif15.1.2");
            Directory.CreateDirectory(directory);
            Assembly assembly = typeof(NativeBootstrap).Assembly;
            foreach (var item in Libraries)
            {
                string target = Path.Combine(directory, item.Key);
                if (!File.Exists(target) || new FileInfo(target).Length != item.Value)
                {
                    Extract(assembly, item.Key, target);
                }
            }
            if (!SetDllDirectory(directory)) throw new Win32Exception(Marshal.GetLastWin32Error());
            foreach (string name in Libraries.Keys)
            {
                IntPtr handle = LoadLibrary(Path.Combine(directory, name));
                if (handle == IntPtr.Zero) throw new Win32Exception(Marshal.GetLastWin32Error(), "无法加载内嵌原生库：" + name);
                Handles.Add(handle);
            }
            MagickNET.Initialize();
        }

        private static void Extract(Assembly assembly, string name, string target)
        {
            string resourceName = "costura." + name.ToLowerInvariant() + ".compressed";
            using (Stream resource = assembly.GetManifestResourceStream(resourceName))
            {
                if (resource == null) throw new InvalidOperationException("EXE 中缺少原生库资源：" + name);
                string temporary = target + ".tmp";
                using (var deflate = new DeflateStream(resource, CompressionMode.Decompress))
                using (var file = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    deflate.CopyTo(file);
                }
                if (new FileInfo(temporary).Length != Libraries[name])
                {
                    throw new InvalidDataException("内嵌原生库大小校验失败：" + name);
                }
                if (File.Exists(target)) File.Delete(target);
                File.Move(temporary, target);
            }
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool SetDllDirectory(string path);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr LoadLibrary(string path);
    }
}
