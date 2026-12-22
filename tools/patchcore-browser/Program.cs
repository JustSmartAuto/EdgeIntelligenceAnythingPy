using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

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
            EnsureWebView2Loader();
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

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new MainForm(server, openBrowser));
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

        [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr LoadLibrary(string lpFileName);

        [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern bool SetDllDirectory(string lpPathName);

        /// <summary>把内嵌的 WebView2Loader.dll 解压到临时目录并预加载，避免依赖外部文件。</summary>
        private static void EnsureWebView2Loader()
        {
            try
            {
                var bytes = Assets.ReadResource("native.WebView2Loader.dll");
                if (bytes == null) return;
                string dir = Path.Combine(Path.GetTempPath(), "PatchCoreBrowser", "native");
                Directory.CreateDirectory(dir);
                string file = Path.Combine(dir, "WebView2Loader.dll");
                if (!File.Exists(file) || new FileInfo(file).Length != bytes.Length)
                {
                    File.WriteAllBytes(file, bytes);
                }
                SetDllDirectory(dir);
                LoadLibrary(file);
            }
            catch
            {
                // 加载失败时 WebView2 会给出明确错误并回退到外部浏览器
            }
        }
    }

    /// <summary>内嵌的 web/ 资源（资源名 = pcweb + 相对路径）。</summary>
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

        /// <summary>按完整资源名读取（用于 native/WebView2Loader.dll 等非 web 资源）。</summary>
        public static byte[] ReadResource(string resourceName)
        {
            using (var stream = _asm.GetManifestResourceStream(resourceName))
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
                return buffer;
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
                { ".avif", "image/avif" },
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
                    client.ReceiveTimeout = 20000;
                    client.SendTimeout = 20000;
                    var stream = client.GetStream();
                    string requestLine = ReadLine(stream);
                    if (string.IsNullOrEmpty(requestLine))
                    {
                        Respond(stream, 400, "text/plain; charset=utf-8", Encoding.UTF8.GetBytes("Bad Request"));
                        return;
                    }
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

            if (path == "/tf.js") path = "/vendor/tf.min.js";
            else if (path == "/tf-backend-webgpu.js") path = "/vendor/tf-backend-webgpu.min.js";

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

    /// <summary>主窗口：顶部工具条 + WebView2 内嵌页面。</summary>
    internal sealed class MainForm : Form
    {
        private readonly LocalServer _server;
        private readonly WebView2 _web;
        private readonly Label _status;
        private bool _autoOpenedExternal;

        public MainForm(LocalServer server, bool openExternalBrowser)
        {
            _server = server;
            Text = "PatchCore 离线异常检测 v1.0";
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(1080, 760);
            MinimumSize = new Size(900, 600);
            BackColor = Color.FromArgb(242, 235, 223);
            ForeColor = Color.FromArgb(61, 51, 37);
            Font = new Font("Microsoft YaHei UI", 9f);

            try
            {
                var bytes = Assets.Read("patchcore.ico");
                if (bytes != null) Icon = new Icon(new MemoryStream(bytes));
            }
            catch { }

            // ---------- 顶部工具条 ----------
            var bar = new Panel
            {
                Dock = DockStyle.Top,
                Height = 46,
                BackColor = Color.FromArgb(251, 247, 239),
                Padding = new Padding(12, 0, 12, 0),
            };

            var title = new Label
            {
                Text = "PatchCore · 离线异常检测",
                Font = new Font("Microsoft YaHei UI", 11f, FontStyle.Bold),
                ForeColor = Color.FromArgb(59, 49, 35),
                AutoSize = true,
                Location = new Point(14, 13),
            };

            var url = new LinkLabel
            {
                Text = server.Url,
                LinkColor = Color.FromArgb(176, 125, 43),
                ActiveLinkColor = Color.FromArgb(150, 102, 31),
                AutoSize = true,
                Location = new Point(260, 14),
                Font = new Font("Consolas", 9.5f),
            };
            url.LinkClicked += (s, e) => Program.OpenInBrowser(_server.Url);

            var refresh = MakeButton("刷新", Color.FromArgb(255, 252, 246), Color.FromArgb(61, 51, 37));
            refresh.Click += (s, e) => { try { _web.CoreWebView2?.Reload(); } catch { } };

            var external = MakeButton("外部浏览器", Color.FromArgb(255, 252, 246), Color.FromArgb(61, 51, 37));
            external.Click += (s, e) => Program.OpenInBrowser(_server.Url);

            var quit = MakeButton("退出", Color.FromArgb(255, 248, 242), Color.FromArgb(184, 92, 82));
            quit.Click += (s, e) => Close();

            bar.Controls.AddRange(new Control[] { title, url, refresh, external, quit });
            bar.Resize += (s, e) =>
            {
                quit.Left = bar.Width - quit.Width - 14;
                external.Left = quit.Left - external.Width - 8;
                refresh.Left = external.Left - refresh.Width - 8;
            };

            // ---------- WebView2 ----------
            _web = new WebView2 { Dock = DockStyle.Fill };

            // ---------- 底部状态 ----------
            var bottom = new Panel
            {
                Dock = DockStyle.Bottom,
                Height = 26,
                BackColor = Color.FromArgb(251, 247, 239),
            };
            _status = new Label
            {
                Dock = DockStyle.Fill,
                ForeColor = Color.FromArgb(139, 123, 99),
                TextAlign = ContentAlignment.MiddleLeft,
                Padding = new Padding(12, 0, 12, 0),
                Text = server.UsingExternalModel
                    ? "模型来源：exe 同目录 model\\（外部模型）"
                    : "模型来源：内嵌示例模型（tiny 主干 + 合成数据 memory bank）",
            };
            bottom.Controls.Add(_status);

            Controls.Add(_web);
            Controls.Add(bottom);
            Controls.Add(bar);

            Shown += async (s, e) =>
            {
                await InitializeWebViewAsync(openExternalBrowser);
            };
            FormClosing += (s, e) =>
            {
                try { _web.Dispose(); } catch { }
                _server.Stop();
            };
        }

        private static Button MakeButton(string text, Color back, Color fore)
        {
            var button = new Button
            {
                Text = text,
                Size = new Size(text.Length > 3 ? 96 : 64, 28),
                Top = 9,
                FlatStyle = FlatStyle.Flat,
                BackColor = back,
                ForeColor = fore,
                TabStop = false,
            };
            button.FlatAppearance.BorderSize = 1;
            button.FlatAppearance.BorderColor = Color.FromArgb(215, 200, 180);
            button.FlatAppearance.MouseOverBackColor = Color.FromArgb(243, 232, 214);
            return button;
        }

        private async Task InitializeWebViewAsync(bool openExternalBrowser)
        {
            try
            {
                string userData = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "PatchCoreBrowser", "WebView2");
                Directory.CreateDirectory(userData);

                var env = await CoreWebView2Environment.CreateAsync(null, userData);
                await _web.EnsureCoreWebView2Async(env);

                var core = _web.CoreWebView2;
                core.Settings.AreDevToolsEnabled = false;
                core.Settings.AreDefaultContextMenusEnabled = false;
                core.Settings.IsStatusBarEnabled = false;
                core.Settings.IsZoomControlEnabled = true;
                core.NavigationCompleted += (s, e) =>
                {
                    _status.Text = e.IsSuccess
                        ? "已加载 · " + _server.Url
                        : "页面加载失败：" + (e.WebErrorStatus.ToString());
                };
                core.Navigate(_server.Url);
            }
            catch (Exception ex)
            {
                _status.Text = "WebView2 不可用：" + ex.Message;
                if (openExternalBrowser && !_autoOpenedExternal)
                {
                    _autoOpenedExternal = true;
                    Program.OpenInBrowser(_server.Url);
                }
            }
        }
    }
}
