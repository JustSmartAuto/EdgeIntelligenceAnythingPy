using System;
using System.IO;
using System.IO.Pipes;
using System.Text;
using System.Threading;

namespace JustSmart.EdgeIntelLauncher
{
    /// <summary>
    /// 启动横幅 IPC（命名管道 + protobuf 线格式）：
    ///   message StartupBannerMessage {
    ///     enum Command { UNKNOWN = 0; STATUS = 1; CLOSE = 2; }
    ///     Command command = 1; int32 percent = 2; string text = 3; int64 timestamp_ms = 4;
    ///   }
    /// 帧格式：4 字节小端长度 + protobuf 载荷。横幅为服务端，主程序为客户端。
    /// </summary>
    internal static class StartupBannerIpc
    {
        public const string PipeName = "JustSmart.EdgeIntelligence.StartupBanner";

        private const int MaxFrameLength = 64 * 1024;
        private const int CommandStatus = 1;
        private const int CommandClose = 2;

        public static void Trace(string message)
        {
            try
            {
                string path = Path.Combine(Path.GetTempPath(), "JustSmart_EdgeIntelligence_StartupBanner.log");
                File.AppendAllText(
                    path,
                    DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff") + "  " + message + Environment.NewLine);
            }
            catch
            {
                // 日志失败不影响启动
            }
        }

        /// <summary>启动管道服务线程，等待主程序连接。</summary>
        public static Thread Start(Action<string> onStatus, Action onClose, Func<bool> shuttingDown)
        {
            Thread thread = new Thread(delegate()
            {
                while (!shuttingDown())
                {
                    NamedPipeServerStream server = null;
                    try
                    {
                        server = new NamedPipeServerStream(
                            PipeName,
                            PipeDirection.In,
                            1,
                            PipeTransmissionMode.Byte,
                            PipeOptions.None);
                        Trace("等待主程序连接");
                        server.WaitForConnection();
                        Trace("主程序已连接");

                        byte[] payload;
                        while (!shuttingDown() && ReadFrame(server, out payload))
                        {
                            int command;
                            string text;
                            Parse(payload, out command, out text);
                            Trace("收到消息 command=" + command + " text=" + text);
                            if (command == CommandClose)
                            {
                                onClose();
                                return;
                            }
                            if (command == CommandStatus && onStatus != null)
                            {
                                onStatus(text);
                            }
                        }
                        Trace("主程序断开连接，重新等待");
                    }
                    catch (Exception ex)
                    {
                        bool transient = ex is IOException
                                         || ex is ObjectDisposedException
                                         || ex is InvalidOperationException;
                        Trace("管道异常: " + ex.GetType().Name + " " + ex.Message);
                        if (!transient)
                        {
                            Trace("管道服务终止: " + ex);
                            return;
                        }
                        if (shuttingDown())
                        {
                            return;
                        }
                        Trace("重新等待主程序连接");
                    }
                    finally
                    {
                        if (server != null)
                        {
                            try
                            {
                                server.Dispose();
                            }
                            catch
                            {
                                // 忽略
                            }
                        }
                    }
                }
            });
            thread.IsBackground = true;
            thread.Name = "StartupBannerPipeServer";
            thread.Start();
            return thread;
        }

        private static void Parse(byte[] data, out int command, out string text)
        {
            command = 0;
            text = "";
            int position = 0;
            while (position < data.Length)
            {
                ulong key = ReadVarint(data, ref position);
                int field = (int)(key >> 3);
                int wire = (int)(key & 7);
                if (wire == 0)
                {
                    ulong value = ReadVarint(data, ref position);
                    if (field == 1)
                    {
                        command = (int)value;
                    }
                }
                else if (wire == 2)
                {
                    int length = (int)ReadVarint(data, ref position);
                    if (length < 0 || position + length > data.Length)
                    {
                        return;
                    }
                    if (field == 3)
                    {
                        text = Encoding.UTF8.GetString(data, position, length);
                    }
                    position += length;
                }
                else if (wire == 5)
                {
                    position += 4;
                }
                else if (wire == 1)
                {
                    position += 8;
                }
                else
                {
                    return;
                }
            }
        }

        private static ulong ReadVarint(byte[] data, ref int position)
        {
            ulong result = 0;
            int shift = 0;
            while (position < data.Length && shift < 64)
            {
                byte b = data[position++];
                result |= (ulong)(b & 0x7F) << shift;
                if ((b & 0x80) == 0)
                {
                    break;
                }
                shift += 7;
            }
            return result;
        }

        private static bool ReadFrame(Stream stream, out byte[] payload)
        {
            payload = null;
            byte[] header = new byte[4];
            if (!ReadExact(stream, header, header.Length))
            {
                return false;
            }
            if (!BitConverter.IsLittleEndian)
            {
                Array.Reverse(header);
            }
            int length = BitConverter.ToInt32(header, 0);
            if (length <= 0 || length > MaxFrameLength)
            {
                return false;
            }
            byte[] body = new byte[length];
            if (!ReadExact(stream, body, length))
            {
                return false;
            }
            payload = body;
            return true;
        }

        private static bool ReadExact(Stream stream, byte[] buffer, int count)
        {
            int offset = 0;
            while (offset < count)
            {
                int read = stream.Read(buffer, offset, count - offset);
                if (read <= 0)
                {
                    return false;
                }
                offset += read;
            }
            return true;
        }
    }
}
