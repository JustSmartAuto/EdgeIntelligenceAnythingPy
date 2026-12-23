using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace JustSmart.EdgeIntelLauncher
{
    /// <summary>
    /// 启动入口：立即显示 .NET 4.8 原生横幅，同时拉起 PyInstaller 主程序；
    /// 检测到主窗口后再关闭横幅，避免单文件解包期间桌面没有任何反馈。
    /// </summary>
    internal static class Program
    {
        private const string MutexName = "JustSmart.EdgeIntelligence.StartupLauncher";

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [STAThread]
        private static void Main(string[] args)
        {
            try
            {
                SetProcessDPIAware();
            }
            catch
            {
                // 高 DPI 设置失败不影响启动
            }

            bool createdNew;
            using (Mutex mutex = new Mutex(true, MutexName, out createdNew))
            {
                if (!createdNew)
                {
                    return;
                }
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new BannerForm(args));
            }
        }
    }

    internal sealed class BannerForm : Form
    {
        private const string TitleText = "EdgeIntelligence边缘深度学习框架";
        private const string CopyrightText = "©2026 JustSmartAuto Guangzhou Co.,Ltd";
        private const string LicenseText = "MIT LICENSE";
        private const string DetailText = "工作台正在初始化，请稍候…";
        private const string AppResource = "EdgeIntelligenceStudio.App.exe";
        private const string AppExeName = "EdgeIntelligenceStudio.exe";
        private const string AppProcessName = "EdgeIntelligenceStudio";

        private static readonly Color Ink = Color.FromArgb(41, 38, 27);
        private static readonly Color Muted = Color.FromArgb(107, 100, 85);
        private static readonly Color CardLine = Color.FromArgb(230, 226, 216);
        private static readonly Color TrackColor = Color.FromArgb(239, 236, 228);
        private static readonly Color AccentColor = Color.FromArgb(217, 119, 87);

        private const int CardWidth = 380;
        private const int CardHeight = 340;
        private const int BrandSize = 64;
        private const int BrandMargin = 12;
        private const int ProgressLeft = 50;
        private const int ProgressRight = 330;
        private const int ProgressY = 284;
        private const int ProgressLength = 96;

        // 文字绘制区域：字体按这些矩形自动缩放，避免高 DPI 或长状态文案溢出卡片。
        private static readonly RectangleF TitleRect = new RectangleF(16, 170, 372, 26);
        private static readonly RectangleF BodyRect = new RectangleF(30, 202, 344, 66);
        private static readonly RectangleF SmallRect = new RectangleF(12, 306, CardWidth, 20);

        private readonly string[] _args;
        private readonly Font _titleFont;
        private readonly Font _bodyFont;
        private readonly Font _smallFont;
        private Font _titleFitFont;
        private Font _bodyFitFont;
        private Font _smallFitFont;
        private string _bodyFitText;
        private string _smallFitText;
        private readonly Image _logo;
        private readonly Image _brand;
        private readonly System.Windows.Forms.Timer _timer;
        private readonly Stopwatch _clock = new Stopwatch();
        private Process _child;
        private float _phase;
        private bool _started;
        private volatile bool _shuttingDown;
        private string _detail = DetailText;

        [DllImport("user32.dll")]
        private static extern bool IsWindowVisible(IntPtr hWnd);

        [DllImport("user32.dll")]
        private static extern bool SetForegroundWindow(IntPtr hWnd);

        /// <summary>
        /// 单文件 PyInstaller 会再派生一个子进程承载窗口，父进程的 MainWindowHandle 永远为 0，
        /// 所以遍历进程，找到标题匹配的主窗口。
        /// </summary>
        private static IntPtr FindAppWindow()
        {
            foreach (Process process in Process.GetProcesses())
            {
                try
                {
                    IntPtr handle = process.MainWindowHandle;
                    if (handle == IntPtr.Zero || !IsWindowVisible(handle))
                    {
                        continue;
                    }
                    string title = process.MainWindowTitle;
                    if (!string.IsNullOrEmpty(title)
                        && (title.StartsWith("JustSmart EdgeIntelligence", StringComparison.Ordinal)
                            || title.IndexOf("边缘深度学习工作台", StringComparison.Ordinal) >= 0))
                    {
                        return handle;
                    }
                }
                catch
                {
                    // 进程可能已退出或无权限读取
                }
                finally
                {
                    process.Dispose();
                }
            }
            return IntPtr.Zero;
        }

        public BannerForm(string[] args)
        {
            _args = args ?? new string[0];
            Text = TitleText;
            FormBorderStyle = FormBorderStyle.None;
            StartPosition = FormStartPosition.Manual;
            ShowInTaskbar = false;
            TopMost = true;
            BackColor = Color.White;
            DoubleBuffered = true;
            ClientSize = new Size(12 + CardWidth + 12, 12 + CardHeight + 12);

            _titleFont = new Font("Microsoft YaHei UI", 15f, FontStyle.Bold, GraphicsUnit.Point);
            _bodyFont = new Font("Microsoft YaHei UI", 11f, FontStyle.Regular, GraphicsUnit.Point);
            _smallFont = new Font("Microsoft YaHei UI", 9f, FontStyle.Regular, GraphicsUnit.Point);
            _logo = LoadImage("pytorch.jpg");
            _brand = LoadImage("JustSmart.png");

            using (GraphicsPath path = RoundedPath(new Rectangle(0, 0, ClientSize.Width, ClientSize.Height), 18))
            {
                Region = new Region(path);
            }

            _timer = new System.Windows.Forms.Timer();
            _timer.Interval = 30;
            _timer.Tick += OnTimerTick;
        }

        protected override bool ShowWithoutActivation
        {
            get { return true; }
        }

        protected override void OnShown(EventArgs e)
        {
            base.OnShown(e);
            Rectangle area = Screen.PrimaryScreen.WorkingArea;
            Location = new Point(
                area.Left + (area.Width - Width) / 2,
                area.Top + (area.Height - Height) / 2);

            _clock.Start();
            _timer.Start();

            StartupBannerIpc.Start(
                delegate(string text)
                {
                    if (string.IsNullOrWhiteSpace(text))
                    {
                        return;
                    }
                    try
                    {
                        BeginInvoke(new Action(delegate()
                        {
                            _detail = text;
                            Invalidate();
                        }));
                    }
                    catch
                    {
                        // 窗口已释放时忽略
                    }
                },
                CloseFromWatcher,
                delegate() { return _shuttingDown; });

            if (!_started)
            {
                _started = true;
                Thread watcher = new Thread(StartAndWatchChild);
                watcher.IsBackground = true;
                watcher.Name = "StartupLauncherWatcher";
                watcher.Start();
            }
        }

        protected override void OnFormClosed(FormClosedEventArgs e)
        {
            _shuttingDown = true;
            _timer.Stop();
            _timer.Dispose();
            _titleFont.Dispose();
            _bodyFont.Dispose();
            _smallFont.Dispose();
            DisposeFont(ref _titleFitFont);
            DisposeFont(ref _bodyFitFont);
            DisposeFont(ref _smallFitFont);
            if (_logo != null)
            {
                _logo.Dispose();
            }
            if (_brand != null)
            {
                _brand.Dispose();
            }
            base.OnFormClosed(e);
        }

        private void OnTimerTick(object sender, EventArgs e)
        {
            _phase += 0.01f;
            if (_phase > 1f)
            {
                _phase = 0f;
            }
            if (_clock.Elapsed.TotalMinutes > 15)
            {
                CloseFromWatcher();
                return;
            }
            Invalidate();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            base.OnPaint(e);
            Graphics g = e.Graphics;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.ClearTypeGridFit;
            g.Clear(Color.White);

            using (GraphicsPath card = RoundedPath(new Rectangle(12, 12, CardWidth, CardHeight), 18))
            using (SolidBrush fill = new SolidBrush(Color.White))
            using (Pen border = new Pen(CardLine, 1f))
            {
                g.FillPath(fill, card);
                g.DrawPath(border, card);
            }

            DrawLogo(g);
            EnsureFittedFonts(g);

            using (StringFormat titleFormat = new StringFormat())
            using (StringFormat bodyFormat = new StringFormat())
            using (SolidBrush ink = new SolidBrush(Ink))
            using (SolidBrush muted = new SolidBrush(Muted))
            {
                // 标题保持单行：字体已按可用宽度缩放，仍超宽时用省略号兜底
                titleFormat.Alignment = StringAlignment.Center;
                titleFormat.LineAlignment = StringAlignment.Center;
                titleFormat.FormatFlags = StringFormatFlags.NoWrap;
                titleFormat.Trimming = StringTrimming.EllipsisCharacter;

                // 正文允许换行；字体已按可用区域缩放，仍超高/超宽时用省略号兜底
                bodyFormat.Alignment = StringAlignment.Center;
                bodyFormat.LineAlignment = StringAlignment.Center;
                bodyFormat.Trimming = StringTrimming.EllipsisCharacter;

                g.DrawString(TitleText, _titleFitFont, ink, TitleRect, titleFormat);
                g.DrawString(BodyText(), _bodyFitFont, muted, BodyRect, bodyFormat);
                g.DrawString(SmallText(), _smallFitFont, muted, SmallRect, titleFormat);
            }

            using (Pen track = new Pen(TrackColor, 6f))
            {
                track.StartCap = LineCap.Round;
                track.EndCap = LineCap.Round;
                g.DrawLine(track, ProgressLeft, ProgressY, ProgressRight, ProgressY);
            }

            float travel = ProgressRight - ProgressLeft + ProgressLength;
            float x = ProgressLeft - ProgressLength + _phase * travel;
            // 将滑块裁剪在轨道范围内：线帽为圆形，两端各需留出半个笔宽(3px)，
            // 否则滑块到达终点时会越过轨道并画出卡片/窗口边界。
            GraphicsState clipState = g.Save();
            g.SetClip(new RectangleF(
                ProgressLeft - 3f,
                ProgressY - 8f,
                ProgressRight - ProgressLeft + 6f,
                16f));
            using (Pen bar = new Pen(AccentColor, 6f))
            {
                bar.StartCap = LineCap.Round;
                bar.EndCap = LineCap.Round;
                g.DrawLine(bar, x, ProgressY, x + ProgressLength, ProgressY);
            }
            g.Restore(clipState);

            // 公司 Logo 浮在右下角，最后绘制避免被进度条遮挡
            DrawBrand(g);
        }

        private string BodyText()
        {
            return CopyrightText + "\n" + LicenseText + "\n" + _detail;
        }

        private string SmallText()
        {
            return "已用 " + (int)_clock.Elapsed.TotalSeconds + " s";
        }

        /// <summary>
        /// 按卡片内可用区域自动缩放字体，避免高 DPI 或长状态文案溢出。
        /// 结果按文案缓存，文案变化时才重新测量。
        /// </summary>
        private void EnsureFittedFonts(Graphics g)
        {
            if (_titleFitFont == null)
            {
                _titleFitFont = FitFont(g, _titleFont, TitleText, TitleRect.Width, TitleRect.Height, 9f, true);
            }

            string small = SmallText();
            if (_smallFitFont == null || _smallFitText != small)
            {
                DisposeFont(ref _smallFitFont);
                _smallFitFont = FitFont(g, _smallFont, small, SmallRect.Width, SmallRect.Height, 7f, true);
                _smallFitText = small;
            }

            string body = BodyText();
            if (_bodyFitFont == null || _bodyFitText != body)
            {
                DisposeFont(ref _bodyFitFont);
                _bodyFitFont = FitFont(g, _bodyFont, body, BodyRect.Width, BodyRect.Height, 7f, false);
                _bodyFitText = body;
            }
        }

        /// <summary>从基础字号开始逐步缩小，直到文字完整落在给定区域内。</summary>
        private static Font FitFont(
            Graphics g, Font baseFont, string text, float maxWidth, float maxHeight, float minSize, bool noWrap)
        {
            using (StringFormat format = new StringFormat())
            {
                format.Alignment = StringAlignment.Center;
                format.LineAlignment = StringAlignment.Center;
                if (noWrap)
                {
                    format.FormatFlags = StringFormatFlags.NoWrap;
                }

                for (float size = baseFont.SizeInPoints; size > minSize; size -= 0.25f)
                {
                    using (Font candidate = new Font(baseFont.FontFamily, size, baseFont.Style, GraphicsUnit.Point))
                    {
                        SizeF measured = g.MeasureString(text, candidate, new SizeF(maxWidth, float.MaxValue), format);
                        if (measured.Width <= maxWidth && measured.Height <= maxHeight)
                        {
                            return new Font(baseFont.FontFamily, size, baseFont.Style, GraphicsUnit.Point);
                        }
                    }
                }
            }
            return new Font(baseFont.FontFamily, minSize, baseFont.Style, GraphicsUnit.Point);
        }

        private static void DisposeFont(ref Font font)
        {
            if (font != null)
            {
                font.Dispose();
                font = null;
            }
        }

        private void DrawLogo(Graphics g)
        {
            if (_logo != null)
            {
                float scale = Math.Min(120f / _logo.Width, 120f / _logo.Height);
                int width = (int)Math.Round(_logo.Width * scale);
                int height = (int)Math.Round(_logo.Height * scale);
                g.DrawImage(_logo, new Rectangle(12 + (CardWidth - width) / 2, 100 - height / 2, width, height));
                return;
            }

            using (GraphicsPath mark = RoundedPath(new Rectangle(152, 40, 100, 100), 22))
            using (SolidBrush fill = new SolidBrush(Color.FromArgb(246, 243, 236)))
            using (Pen border = new Pen(CardLine, 1f))
            using (Font font = new Font("Consolas", 24f, FontStyle.Bold, GraphicsUnit.Point))
            using (StringFormat format = new StringFormat())
            using (SolidBrush accent = new SolidBrush(AccentColor))
            {
                g.FillPath(fill, mark);
                g.DrawPath(border, mark);
                format.Alignment = StringAlignment.Center;
                format.LineAlignment = StringAlignment.Center;
                g.DrawString("</>", font, accent, new RectangleF(152, 40, 100, 100), format);
            }
        }

        private void StartAndWatchChild()
        {
            try
            {
                string appDirectory = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "EdgeIntelligenceStudio",
                    "App");
                Directory.CreateDirectory(appDirectory);
                string appPath = Path.Combine(appDirectory, AppExeName);
                ExtractResource(AppResource, appPath);

                StringBuilder arguments = new StringBuilder();
                foreach (string arg in _args)
                {
                    arguments.Append(' ').Append(Quote(arg));
                }
                arguments.Append(" --no-banner");

                ProcessStartInfo info = new ProcessStartInfo(appPath, arguments.ToString().Trim());
                info.WorkingDirectory = appDirectory;
                info.UseShellExecute = false;

                _child = Process.Start(info);
                if (_child == null)
                {
                    CloseFromWatcher();
                    return;
                }

                DateTime started = DateTime.UtcNow;
                while (!_child.HasExited)
                {
                    IntPtr handle = FindAppWindow();
                    if (handle != IntPtr.Zero)
                    {
                        try
                        {
                            SetForegroundWindow(handle);
                        }
                        catch
                        {
                            // 前台切换失败不影响关闭横幅
                        }
                        CloseFromWatcher();
                        return;
                    }
                    // 兜底：即使窗口检测失败，也不让横幅一直停留。
                    if ((DateTime.UtcNow - started).TotalSeconds > 60)
                    {
                        CloseFromWatcher();
                        return;
                    }
                    Thread.Sleep(300);
                }
                CloseFromWatcher();
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "启动主程序失败：" + ex.Message,
                    "Edge Intelligence",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                CloseFromWatcher();
            }
        }

        private void CloseFromWatcher()
        {
            try
            {
                BeginInvoke(new Action(Close));
            }
            catch
            {
                // 窗口已释放时忽略
            }
        }

        private static void ExtractResource(string name, string destination)
        {
            using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(name))
            {
                if (stream == null)
                {
                    throw new InvalidOperationException("内嵌资源缺失：" + name);
                }
                if (File.Exists(destination))
                {
                    TryDeleteFile(destination);
                }
                using (FileStream output = new FileStream(destination, FileMode.Create, FileAccess.Write))
                {
                    stream.CopyTo(output);
                }
            }
        }

        /// <summary>删除旧主程序；若被残留进程占用，先结束进程再重试。</summary>
        private static void TryDeleteFile(string path)
        {
            if (!File.Exists(path))
            {
                return;
            }
            for (int attempt = 0; attempt < 4; attempt++)
            {
                try
                {
                    File.Delete(path);
                    return;
                }
                catch (IOException)
                {
                    // 文件被占用，稍后重试
                }
                catch (UnauthorizedAccessException)
                {
                    // 权限或占用，稍后重试
                }
                if (attempt == 0)
                {
                    foreach (Process process in Process.GetProcessesByName(AppProcessName))
                    {
                        try
                        {
                            process.Kill();
                            process.WaitForExit(3000);
                        }
                        catch
                        {
                            // 进程可能已退出
                        }
                    }
                }
                Thread.Sleep(500);
            }
            File.Delete(path);
        }

        private static string Quote(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return "\"\"";
            }
            if (value.IndexOf(' ') < 0 && value.IndexOf('"') < 0)
            {
                return value;
            }
            return "\"" + value.Replace("\"", "\\\"") + "\"";
        }

        private void DrawBrand(Graphics g)
        {
            if (_brand == null)
            {
                return;
            }
            Rectangle rect = new Rectangle(
                ClientSize.Width - BrandMargin - BrandSize,
                ClientSize.Height - BrandMargin - BrandSize,
                BrandSize,
                BrandSize);
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
            g.DrawImage(_brand, rect);
        }

        private static Image LoadImage(string resourceName)
        {
            try
            {
                Assembly assembly = Assembly.GetExecutingAssembly();
                using (Stream stream = assembly.GetManifestResourceStream(resourceName))
                {
                    if (stream == null)
                    {
                        return null;
                    }
                    using (Image source = Image.FromStream(stream))
                    {
                        return new Bitmap(source);
                    }
                }
            }
            catch
            {
                return null;
            }
        }

        private static GraphicsPath RoundedPath(Rectangle rect, int radius)
        {
            int diameter = radius * 2;
            GraphicsPath path = new GraphicsPath();
            path.AddArc(rect.X, rect.Y, diameter, diameter, 180, 90);
            path.AddArc(rect.Right - diameter, rect.Y, diameter, diameter, 270, 90);
            path.AddArc(rect.Right - diameter, rect.Bottom - diameter, diameter, diameter, 0, 90);
            path.AddArc(rect.X, rect.Bottom - diameter, diameter, diameter, 90, 90);
            path.CloseFigure();
            return path;
        }
    }
}
