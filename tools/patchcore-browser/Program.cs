using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

namespace PatchCoreBrowser
{
    internal static class Program
    {
        [STAThread]
        private static void Main(string[] args)
        {
            int port = 0;
            bool openBrowser = true;
            bool serveOnly = false;
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--port" && i + 1 < args.Length) int.TryParse(args[i + 1], out port);
                else if (args[i] == "--no-browser") openBrowser = false;
                else if (args[i] == "--serve-only") { serveOnly = true; openBrowser = false; }
            }

            Assets.Load();
            LocalServer server;
            try
            {
                server = new LocalServer(port);
                server.Start();
            }
            catch (Exception ex)
            {
                MessageBox.Show("启动本地服务失败：" + ex.Message, "PatchCore 离线检测", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            if (serveOnly)
            {
                // 无界面模式：仅供脚本/无桌面环境使用，Ctrl+C 结束
                Console.WriteLine("PatchCore 离线检测服务: " + server.Url);
                while (true) Thread.Sleep(1000);
            }

            if (openBrowser) OpenInBrowser(server.Url);

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm(server));
        }

        public static void OpenInBrowser(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch (Exception ex)
            {
                MessageBox.Show("无法打开浏览器：" + ex.Message + "\n请手动访问 " + url, "PatchCore 离线检测");
            }
        }
    }

    /// <summary>内嵌的 web/ 资源（LogicalName = pcweb|相对路径）。</summary>
    internal static class Assets
    {
        private static readonly Dictionary<string, string> Map =
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        private static Assembly _asm;

        public static void Load()
        {
            _asm = Assembly.GetExecutingAssembly();
            foreach (var name in _asm.GetManifestResourceNames())
            {
                // MSBuild 会去掉 LogicalName 里的 '|'，最终形如 pcwebsrc\ops.js
                if (name.StartsWith("pcweb", StringComparison.Ordinal))
                {
                    Map[name.Substring(5).Replace('\\', '/')] = name;
                }
            }
        }

        public static bool Exists(string relative)
        {
            return Map.ContainsKey(Normalize(relative));
        }

        public static byte[] Read(string relative)
        {
            string name;
            if (!Map.TryGetValue(Normalize(relative), out name)) return null;
            using (var stream = _asm.GetManifestResourceStream(name))
            {
                if (stream == null) return null;
                var buffer = new byte[stream.Length];
                int read = 0;
                while (read < buffer.Length)
                {
                    int n = stream.Read(buffer, read, buffer.Length - read);
                    if (n <= 0) break;
                    read += n;
                }
                if (read == buffer.Length) return buffer;
                var trimmed = new byte[read];
                Array.Copy(buffer, trimmed, read);
                return trimmed;
            }
        }

        private static string Normalize(string relative)
        {
            return relative.Replace('\\', '/').TrimStart('/');
        }
    }

    /// <summary>极简 HTTP/1.1 静态服务器（TcpListener，回环地址，无需 URL ACL）。</summary>
    internal sealed class LocalServer
    {
        private static readonly Dictionary<string, string> Mime =
            new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                { ".html", "text/html; charset=utf-8" },
                { ".js", "application/javascript; charset=utf-8" },
                { ".css", "text/css; charset=utf-8" },
                { ".json", "application/json; charset=utf-8" },
                { ".png", "image/png" },
                { ".jpg", "image/jpeg" },
                { ".jpeg", "image/jpeg" },
                { ".svg", "image/svg+xml" },
                { ".ico", "image/x-icon" },
                { ".bin", "application/octet-stream" },
                { ".woff2", "font/woff2" },
            };

        private readonly TcpListener _listener;
        private readonly string _modelDir;
        private readonly string _backboneOverride;
        private volatile bool _running = true;

        public int Port { get; private set; }
        public string Url { get { return "http://127.0.0.1:" + Port + "/"; } }
        public bool UsingExternalModel { get; private set; }

        public LocalServer(int port)
        {
            Port = port > 0 ? port : FreePort();
            _modelDir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "model");
            _backboneOverride = ResolveExternalBackbone();
            UsingExternalModel = File.Exists(Path.Combine(_modelDir, "model.json"));
            _listener = new TcpListener(IPAddress.Loopback, Port);
        }

        private static int FreePort()
        {
            var l = new TcpListener(IPAddress.Loopback, 0);
            l.Start();
            int port = ((IPEndPoint)l.LocalEndpoint).Port;
            l.Stop();
            return port;
        }

        /// <summary>外部 model/model.json 里的 backbone.dir（相对模型目录）。</summary>
        private string ResolveExternalBackbone()
        {
            try
            {
                string file = Path.Combine(_modelDir, "model.json");
                if (!File.Exists(file)) return null;
                string text = File.ReadAllText(file, Encoding.UTF8);
                var m = Regex.Match(text, "\"backbone\"\\s*:\\s*\\{[^}]*?\"dir\"\\s*:\\s*\"([^\"]*)\"", RegexOptions.Singleline);
                if (!m.Success) return null;
                string dir = m.Groups[1].Value.Replace("\\\\", "\\").Replace('/', Path.DirectorySeparatorChar);
                string full = Path.GetFullPath(Path.Combine(_modelDir, dir));
                return Directory.Exists(full) ? full : null;
            }
            catch
            {
                return null;
            }
        }

        public void Start()
        {
            _listener.Start();
            var thread = new Thread(Loop) { IsBackground = true, Name = "patchcore-http" };
            thread.Start();
        }

        public void Stop()
        {
            _running = false;
            try { _listener.Stop(); } catch { }
        }

        private void Loop()
        {
            while (_running)
            {
                TcpClient client;
                try { client = _listener.AcceptTcpClient(); }
                catch { break; }
                ThreadPool.QueueUserWorkItem(_ => Handle(client));
            }
        }

        private void Handle(TcpClient client)
        {
            using (client)
            {
                try
                {
                    client.ReceiveTimeout = 10000;
                    client.SendTimeout = 10000;
                    var stream = client.GetStream();
                    string requestLine = ReadLine(stream);
                    if (string.IsNullOrEmpty(requestLine))
                    {
                        Respond(stream, 400, "text/plain; charset=utf-8", Encoding.UTF8.GetBytes("Bad Request"));
                        return;
                    }
                    // 读掉剩余请求头
                    string line;
                    do { line = ReadLine(stream); } while (!string.IsNullOrEmpty(line));

                    string[] parts = requestLine.Split(' ');
                    if (parts.Length < 2 || parts[0] != "GET")
                    {
                        Respond(stream, 405, "text/plain; charset=utf-8", Encoding.UTF8.GetBytes("Method Not Allowed"));
                        return;
                    }
                    string path = parts[1];
                    int q = path.IndexOf('?');
                    if (q >= 0) path = path.Substring(0, q);
                    path = Uri.UnescapeDataString(path);

                    byte[] body;
                    string mime;
                    if (!TryResolve(path, out body, out mime))
                    {
                        Respond(stream, 404, "text/plain; charset=utf-8",
                            Encoding.UTF8.GetBytes("Not Found: " + path));
                        return;
                    }
                    Respond(stream, 200, mime, body);
                }
                catch
                {
                    // 单个请求失败不影响服务
                }
            }
        }

        private bool TryResolve(string urlPath, out byte[] body, out string mime)
        {
            body = null;
            mime = "application/octet-stream";
            string path = urlPath == "/" ? "/index.html" : urlPath;

            // 兼容前端的固定入口
            if (path == "/tf.js") path = "/vendor/tf.min.js";
            else if (path == "/tf-backend-webgpu.js") path = "/vendor/tf-backend-webgpu.min.js";
            else if (path == "/demo.js") path = "/demo.js";

            if (path.StartsWith("/model/", StringComparison.Ordinal))
            {
                string relative = path.Substring("/model/".Length);
                body = ReadExternal(_modelDir, relative) ?? Assets.Read("model/" + relative);
            }
            else if (path.StartsWith("/backbone/", StringComparison.Ordinal))
            {
                string relative = path.Substring("/backbone/".Length);
                if (_backboneOverride != null) body = ReadExternal(_backboneOverride, relative);
                if (body == null) body = ReadExternal(_modelDir, relative);
                if (body == null) body = Assets.Read("model/" + relative);
            }
            else
            {
                body = Assets.Read(path.TrimStart('/'));
            }

            if (body == null) return false;
            mime = MimeFor(path);
            return true;
        }

        private static byte[] ReadExternal(string dir, string relative)
        {
            try
            {
                if (relative.IndexOf("..", StringComparison.Ordinal) >= 0) return null;
                string file = Path.Combine(dir, relative.Replace('/', Path.DirectorySeparatorChar));
                return File.Exists(file) ? File.ReadAllBytes(file) : null;
            }
            catch
            {
                return null;
            }
        }

        private static string MimeFor(string path)
        {
            string ext = Path.GetExtension(path);
            string mime;
            return Mime.TryGetValue(ext, out mime) ? mime : "application/octet-stream";
        }

        private static string ReadLine(Stream stream)
        {
            var sb = new StringBuilder();
            int prev = -1;
            while (true)
            {
                int b = stream.ReadByte();
                if (b < 0) break;
                if (b == '\n' && prev == '\r')
                {
                    sb.Length -= 1;
                    break;
                }
                sb.Append((char)b);
                prev = b;
                if (sb.Length > 8192) break;
            }
            return sb.ToString();
        }

        private static void Respond(Stream stream, int status, string mime, byte[] body)
        {
            string header = "HTTP/1.1 " + status + " " + (status == 200 ? "OK" : status == 404 ? "Not Found" : "Error") + "\r\n" +
                            "Content-Type: " + mime + "\r\n" +
                            "Content-Length: " + body.Length + "\r\n" +
                            "Cache-Control: no-store\r\n" +
                            "Connection: close\r\n\r\n";
            byte[] head = Encoding.ASCII.GetBytes(header);
            stream.Write(head, 0, head.Length);
            stream.Write(body, 0, body.Length);
            stream.Flush();
        }
    }

    internal sealed class MainForm : Form
    {
        private readonly LocalServer _server;

        public MainForm(LocalServer server)
        {
            _server = server;
            Text = "PatchCore 离线异常检测 v1.0";
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(520, 260);
            BackColor = Color.FromArgb(15, 17, 21);
            ForeColor = Color.FromArgb(230, 232, 238);
            Font = new Font("Microsoft YaHei UI", 9f);

            try
            {
                var bytes = Assets.Read("patchcore.ico");
                if (bytes != null) Icon = new Icon(new MemoryStream(bytes));
            }
            catch { }

            var title = new Label
            {
                Text = "PatchCore · 离线异常检测",
                Font = new Font("Microsoft YaHei UI", 14f, FontStyle.Bold),
                ForeColor = Color.White,
                AutoSize = true,
                Location = new Point(24, 22),
            };

            var sub = new Label
            {
                Text = "TensorFlow.js 推理 · 全部资源内嵌，无需联网",
                ForeColor = Color.FromArgb(152, 160, 179),
                AutoSize = true,
                Location = new Point(26, 56),
            };

            var urlLabel = new Label
            {
                Text = server.Url,
                ForeColor = Color.FromArgb(76, 154, 255),
                AutoSize = true,
                Location = new Point(26, 96),
                Font = new Font("Consolas", 10f),
            };

            var modelLabel = new Label
            {
                Text = server.UsingExternalModel
                    ? "模型来源：exe 同目录 model\\（外部模型）"
                    : "模型来源：内嵌示例模型（tiny 主干 + 合成数据 memory bank）",
                ForeColor = Color.FromArgb(152, 160, 179),
                AutoSize = true,
                Location = new Point(26, 122),
            };

            var open = new Button
            {
                Text = "在浏览器中打开",
                Location = new Point(26, 160),
                Size = new Size(140, 34),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(76, 154, 255),
                ForeColor = Color.FromArgb(8, 17, 31),
            };
            open.FlatAppearance.BorderSize = 0;
            open.Click += (s, e) => Program.OpenInBrowser(_server.Url);

            var copy = new Button
            {
                Text = "复制地址",
                Location = new Point(176, 160),
                Size = new Size(100, 34),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(42, 48, 64),
                ForeColor = Color.White,
            };
            copy.FlatAppearance.BorderSize = 0;
            copy.Click += (s, e) =>
            {
                try { Clipboard.SetText(_server.Url); } catch { }
            };

            var quit = new Button
            {
                Text = "退出",
                Location = new Point(286, 160),
                Size = new Size(100, 34),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(42, 48, 64),
                ForeColor = Color.White,
            };
            quit.FlatAppearance.BorderSize = 0;
            quit.Click += (s, e) => Close();

            var hint = new Label
            {
                Text = "提示：把训练好的模型目录放到 exe 旁的 model\\ 下即可替换内置示例。",
                ForeColor = Color.FromArgb(120, 128, 145),
                AutoSize = false,
                Size = new Size(470, 40),
                Location = new Point(26, 205),
            };

            Controls.AddRange(new Control[] { title, sub, urlLabel, modelLabel, open, copy, quit, hint });
            FormClosing += (s, e) => _server.Stop();
        }
    }
}
