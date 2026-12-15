using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using Microsoft.Win32;
using IOPath = System.IO.Path;

namespace Sam3SegmentationStudio
{
    internal sealed class MainWindow : Window
    {
        private readonly Sam3Engine _engine = new Sam3Engine();
        private readonly List<PromptPoint> _points = new List<PromptPoint>();
        private PromptBox _box;
        private BitmapSource _original;
        private ImageEmbedding _embedding;
        private SegmentationResult _result;
        private string _imagePath;
        private int _frameCount = 1;
        private int _frameIndex;
        private bool _busy;
        private bool _modelReady;
        private bool _dragging;
        private System.Windows.Point _dragStart;
        private Rectangle _dragRectangle;

        private readonly Grid _surface = new Grid();
        private readonly Canvas _promptCanvas = new Canvas { Background = Brushes.Transparent };
        private readonly Image _originalImage = new Image { Stretch = Stretch.Fill };
        private readonly Image _overlayImage = new Image { Stretch = Stretch.Fill, IsHitTestVisible = false };
        private readonly Viewbox _viewbox = new Viewbox { Stretch = Stretch.Uniform };
        private readonly Grid _emptyState = new Grid();
        private readonly TextBlock _status = Theme.Label("正在准备模型…", 12, true);
        private readonly TextBlock _modelStatus = Theme.Label("正在加载本地模型…", 12, true);
        private readonly TextBlock _imageInfo = Theme.Label("尚未打开图片", 12, true);
        private readonly TextBlock _scoreInfo = Theme.Label("尚未生成分割结果。", 12, true);
        private readonly RadioButton _positiveMode = new RadioButton { Content = "正点（目标内）", GroupName = "PromptMode", IsChecked = true };
        private readonly RadioButton _negativeMode = new RadioButton { Content = "负点（背景内）", GroupName = "PromptMode" };
        private readonly RadioButton _boxMode = new RadioButton { Content = "框选（拖拽目标）", GroupName = "PromptMode" };
        private readonly Button _openButton = Theme.Button("打开图片", true);
        private readonly Button _segmentButton = Theme.Button("开始分割", true);
        private readonly Button _clearPromptsButton = Theme.Button("清除提示");
        private readonly Button _clearResultButton = Theme.Button("清除结果");
        private readonly Button _saveOverlayButton = Theme.Button("保存叠加图");
        private readonly Button _saveMaskButton = Theme.Button("导出黑白掩码");
        private readonly Button _saveOverlayJsonButton = Theme.Button("叠加 JSON");
        private readonly Button _saveMaskJsonButton = Theme.Button("掩膜 JSON");
        private readonly Button _previousFrameButton = Theme.Button("上一帧");
        private readonly Button _nextFrameButton = Theme.Button("下一帧");
        private readonly TextBlock _frameInfo = Theme.Label("", 12, true);
        private readonly StackPanel _frameControls = new StackPanel { Orientation = Orientation.Horizontal, Visibility = Visibility.Collapsed };

        public MainWindow()
        {
            Title = "SAM3 分割工作台 · ONNX Q4F16";
            Width = 1280;
            Height = 840;
            MinWidth = 1040;
            MinHeight = 700;
            WindowStartupLocation = WindowStartupLocation.CenterScreen;
            Background = Theme.Background;
            FontFamily = new FontFamily("Microsoft YaHei UI");
            AllowDrop = true;
            Icon = LoadLogo();
            Content = BuildLayout();
            BuildImageSurface();
            WireEvents();
            UpdateControls();
        }

        private UIElement BuildLayout()
        {
            var root = new Grid();
            root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            var topbar = new Border
            {
                Background = Theme.Color("#F7F1E6"),
                BorderBrush = Theme.Line,
                BorderThickness = new Thickness(0, 0, 0, 1),
                Padding = new Thickness(22, 13, 22, 13)
            };
            var header = new Grid();
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            var logo = new Image { Source = LoadLogo(), Width = 44, Height = 44, Margin = new Thickness(0, 0, 12, 0) };
            Grid.SetColumn(logo, 0);
            header.Children.Add(logo);
            var brand = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
            brand.Children.Add(Theme.Label("SAM3 分割工作台", 20));
            brand.Children.Add(Theme.Label("Segment Anything with Concepts · 本地 ONNX 推理", 11, true));
            Grid.SetColumn(brand, 1);
            header.Children.Add(brand);
            var actions = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            actions.Children.Add(_openButton);
            _segmentButton.Margin = new Thickness(10, 0, 0, 0);
            actions.Children.Add(_segmentButton);
            Grid.SetColumn(actions, 2);
            header.Children.Add(actions);
            topbar.Child = header;
            root.Children.Add(topbar);

            var content = new Grid { Margin = new Thickness(18) };
            content.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(278) });
            content.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(18) });
            content.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            Grid.SetRow(content, 1);
            content.Children.Add(BuildSidebar());
            var canvasCard = BuildCanvasCard();
            Grid.SetColumn(canvasCard, 2);
            content.Children.Add(canvasCard);
            root.Children.Add(content);

            var statusBorder = new Border
            {
                Background = Theme.Color("#F7F1E6"),
                BorderBrush = Theme.Line,
                BorderThickness = new Thickness(0, 1, 0, 0),
                Padding = new Thickness(22, 7, 22, 7),
                Child = _status
            };
            Grid.SetRow(statusBorder, 2);
            root.Children.Add(statusBorder);
            return root;
        }

        private UIElement BuildSidebar()
        {
            var panel = new StackPanel();
            panel.Children.Add(Theme.Label("提示方式", 15));
            panel.Children.Add(Theme.Label("添加目标先验，再执行掩码解码。", 11, true));
            var modes = new StackPanel { Margin = new Thickness(0, 14, 0, 8) };
            foreach (RadioButton radio in new[] { _positiveMode, _negativeMode, _boxMode })
            {
                radio.FontSize = 13;
                radio.Foreground = Theme.Ink;
                radio.Margin = new Thickness(0, 5, 0, 5);
                modes.Children.Add(radio);
            }
            panel.Children.Add(modes);
            panel.Children.Add(Theme.Label("正/负点模式：左键添加当前提示，右键直接添加负点。框选模式：按住左键拖拽。", 11, true));

            var promptButtons = new Grid { Margin = new Thickness(0, 16, 0, 16) };
            promptButtons.ColumnDefinitions.Add(new ColumnDefinition());
            promptButtons.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(8) });
            promptButtons.ColumnDefinitions.Add(new ColumnDefinition());
            promptButtons.Children.Add(_clearPromptsButton);
            Grid.SetColumn(_clearResultButton, 2);
            promptButtons.Children.Add(_clearResultButton);
            panel.Children.Add(promptButtons);

            panel.Children.Add(new Separator { Margin = new Thickness(0, 0, 0, 16), Foreground = Theme.Line });
            panel.Children.Add(Theme.Label("分割结果", 15));
            _scoreInfo.Margin = new Thickness(0, 10, 0, 14);
            _scoreInfo.MinHeight = 68;
            panel.Children.Add(_scoreInfo);
            var exports = new Grid();
            exports.ColumnDefinitions.Add(new ColumnDefinition());
            exports.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(8) });
            exports.ColumnDefinitions.Add(new ColumnDefinition());
            exports.Children.Add(_saveOverlayButton);
            Grid.SetColumn(_saveMaskButton, 2);
            exports.Children.Add(_saveMaskButton);
            exports.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            exports.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            _saveOverlayJsonButton.Margin = new Thickness(0, 7, 0, 0);
            _saveMaskJsonButton.Margin = new Thickness(0, 7, 0, 0);
            Grid.SetRow(_saveOverlayJsonButton, 1);
            Grid.SetRow(_saveMaskJsonButton, 1);
            Grid.SetColumn(_saveMaskJsonButton, 2);
            exports.Children.Add(_saveOverlayJsonButton);
            exports.Children.Add(_saveMaskJsonButton);
            panel.Children.Add(exports);

            panel.Children.Add(new Separator { Margin = new Thickness(0, 20, 0, 16), Foreground = Theme.Line });
            panel.Children.Add(Theme.Label("离线模型", 14));
            _modelStatus.Margin = new Thickness(0, 8, 0, 5);
            panel.Children.Add(_modelStatus);
            panel.Children.Add(Theme.Label("onnx-community/sam3-tracker-ONNX\nQ4F16 · 1008 × 1008\n权重已内嵌，无需网络与 Python。", 11, true));
            var card = Theme.Card(panel);
            card.VerticalAlignment = VerticalAlignment.Top;
            return card;
        }

        private UIElement BuildCanvasCard()
        {
            var layout = new Grid();
            layout.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            layout.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
            var toolbar = new Border
            {
                Background = Theme.PanelSoft,
                BorderBrush = Theme.Line,
                BorderThickness = new Thickness(1, 1, 1, 0),
                CornerRadius = new CornerRadius(12, 12, 0, 0),
                Padding = new Thickness(15, 6, 15, 6),
                Child = CreateImageToolbar()
            };
            layout.Children.Add(toolbar);
            var workspace = new Border
            {
                Background = Theme.Color("#E9DFCF"),
                BorderBrush = Theme.Line,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0, 0, 12, 12),
                Padding = new Thickness(14)
            };
            var host = new Grid { ClipToBounds = true };
            host.Children.Add(_viewbox);
            var emptyContent = new StackPanel
            {
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center
            };
            var emptyLogo = new Image { Source = LoadLogo(), Width = 76, Height = 70, Opacity = 0.75 };
            emptyContent.Children.Add(emptyLogo);
            var title = Theme.Label("拖入图片，或点击「打开图片」", 17);
            title.HorizontalAlignment = HorizontalAlignment.Center;
            title.Margin = new Thickness(0, 18, 0, 7);
            emptyContent.Children.Add(title);
            var formats = Theme.Label("PNG · JPEG · BMP · TIFF · GIF · AVIF\n支持动画 AVIF 逐帧浏览，所有推理均在本机完成", 12, true);
            formats.TextAlignment = TextAlignment.Center;
            emptyContent.Children.Add(formats);
            _emptyState.Children.Add(emptyContent);
            host.Children.Add(_emptyState);
            workspace.Child = host;
            Grid.SetRow(workspace, 1);
            layout.Children.Add(workspace);
            return layout;
        }

        private UIElement CreateImageToolbar()
        {
            var toolbar = new Grid();
            toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            toolbar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            _imageInfo.VerticalAlignment = VerticalAlignment.Center;
            _imageInfo.TextTrimming = TextTrimming.CharacterEllipsis;
            toolbar.Children.Add(_imageInfo);
            _frameControls.VerticalAlignment = VerticalAlignment.Center;
            _previousFrameButton.MinHeight = 28;
            _previousFrameButton.Padding = new Thickness(10, 3, 10, 3);
            _nextFrameButton.MinHeight = 28;
            _nextFrameButton.Padding = new Thickness(10, 3, 10, 3);
            _nextFrameButton.Margin = new Thickness(6, 0, 0, 0);
            _frameInfo.VerticalAlignment = VerticalAlignment.Center;
            _frameInfo.Margin = new Thickness(10, 0, 10, 0);
            _frameControls.Children.Add(_previousFrameButton);
            _frameControls.Children.Add(_frameInfo);
            _frameControls.Children.Add(_nextFrameButton);
            Grid.SetColumn(_frameControls, 1);
            toolbar.Children.Add(_frameControls);
            return toolbar;
        }

        private void BuildImageSurface()
        {
            _surface.Children.Add(_originalImage);
            _surface.Children.Add(_overlayImage);
            _surface.Children.Add(_promptCanvas);
            _viewbox.Child = _surface;
            _viewbox.Visibility = Visibility.Collapsed;
        }

        private void WireEvents()
        {
            Loaded += OnLoaded;
            Closing += OnClosing;
            _openButton.Click += OnOpenClick;
            _segmentButton.Click += OnSegmentClick;
            _clearPromptsButton.Click += (s, e) => ClearPrompts();
            _clearResultButton.Click += (s, e) => ClearResult();
            _saveOverlayButton.Click += OnSaveOverlay;
            _saveMaskButton.Click += OnSaveMask;
            _saveOverlayJsonButton.Click += async (s, e) => await SaveResultJson(true);
            _saveMaskJsonButton.Click += async (s, e) => await SaveResultJson(false);
            _previousFrameButton.Click += async (s, e) => await ChangeFrame(-1);
            _nextFrameButton.Click += async (s, e) => await ChangeFrame(1);
            _promptCanvas.MouseLeftButtonDown += OnCanvasLeftDown;
            _promptCanvas.MouseLeftButtonUp += OnCanvasLeftUp;
            _promptCanvas.MouseMove += OnCanvasMove;
            _promptCanvas.MouseRightButtonDown += OnCanvasRightDown;
            DragOver += OnDragOver;
            Drop += OnDrop;
        }

        private async void OnLoaded(object sender, RoutedEventArgs e)
        {
            try
            {
                SetBusy(true, "正在释放并加载 Q4F16 模型，首次启动需要写入本机缓存…");
                await _engine.InitializeAsync();
                _modelReady = true;
                _modelStatus.Text = "模型已就绪 · CPU 离线推理";
                _modelStatus.Foreground = Theme.Green;
                _status.Text = "就绪。打开图片后，图像编码只执行一次。";
            }
            catch (Exception ex)
            {
                _modelStatus.Text = "模型加载失败";
                _modelStatus.Foreground = Theme.Red;
                _status.Text = "模型加载失败：" + ex.GetBaseException().Message;
                MessageBox.Show(this, ex.GetBaseException().Message, "模型加载失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally
            {
                SetBusy(false, null);
            }
        }

        private void OnOpenClick(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Filter = "图片文件|*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.gif;*.avif;*.avifs|AVIF 图片|*.avif;*.avifs|所有文件|*.*",
                Multiselect = false
            };
            if (dialog.ShowDialog(this) == true) _ = OpenImage(dialog.FileName);
        }

        private async System.Threading.Tasks.Task OpenImage(string path)
        {
            if (_busy || !_modelReady) return;
            try
            {
                SetBusy(true, "正在读取图片…");
                int frameCount = ImageUtils.GetFrameCount(path);
                _imagePath = path;
                _frameCount = frameCount;
                _frameIndex = 0;
                await LoadCurrentFrame();
            }
            catch (Exception ex)
            {
                _embedding = null;
                _status.Text = "图片处理失败：" + ex.GetBaseException().Message;
                MessageBox.Show(this, ex.GetBaseException().Message, "图片处理失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally
            {
                SetBusy(false, null);
            }
        }

        private async System.Threading.Tasks.Task ChangeFrame(int delta)
        {
            if (_busy || _original == null) return;
            int target = _frameIndex + delta;
            if (target < 0 || target >= _frameCount) return;
            try
            {
                _frameIndex = target;
                SetBusy(true, "正在读取 AVIF 第 " + (_frameIndex + 1) + " 帧…");
                await LoadCurrentFrame();
            }
            catch (Exception ex)
            {
                _embedding = null;
                _status.Text = "帧读取失败：" + ex.GetBaseException().Message;
                MessageBox.Show(this, ex.GetBaseException().Message, "帧读取失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally
            {
                SetBusy(false, null);
            }
        }

        private async System.Threading.Tasks.Task LoadCurrentFrame()
        {
            await System.Threading.Tasks.Task.Yield();
            BitmapSource source = ImageUtils.Load(_imagePath, _frameIndex);
            _original = source;
            _embedding = null;
            ClearPrompts();
            _surface.Width = source.PixelWidth;
            _surface.Height = source.PixelHeight;
            _originalImage.Source = source;
            _emptyState.Visibility = Visibility.Collapsed;
            _viewbox.Visibility = Visibility.Visible;
            _imageInfo.Text = IOPath.GetFileName(_imagePath) + "  ·  " + source.PixelWidth + " × " + source.PixelHeight;
            _frameInfo.Text = "帧 " + (_frameIndex + 1) + " / " + _frameCount;
            _status.Text = _frameCount > 1
                ? "正在预处理并编码 AVIF 第 " + (_frameIndex + 1) + " / " + _frameCount + " 帧…"
                : "正在预处理并编码图片…";
            if (_frameCount > 1)
            {
                _status.Text = "AVIF 第 " + (_frameIndex + 1) + " / " + _frameCount + " 帧已就绪。可切换帧，或添加提示后分割当前帧。";
                return;
            }
            float[] input = ImageUtils.CreateInputTensor(source);
            await System.Threading.Tasks.Task.Yield();
            _embedding = await _engine.EncodeAsync(input);
            _status.Text = "图片编码完成。添加提示后点击「开始分割」。";
        }

        private async void OnSegmentClick(object sender, RoutedEventArgs e)
        {
            if (_busy || _original == null) return;
            if (_points.Count == 0 && _box == null)
            {
                _status.Text = "请先添加至少一个点或一个框选提示。";
                return;
            }
            try
            {
                SetBusy(true, _embedding == null ? "正在编码当前 AVIF 帧…" : "正在解码掩码…");
                if (_embedding == null)
                {
                    float[] input = ImageUtils.CreateInputTensor(_original);
                    await System.Threading.Tasks.Task.Yield();
                    _embedding = await _engine.EncodeAsync(input);
                    _status.Text = "当前帧编码完成，正在解码掩码…";
                }
                var points = _points.Select(p => new PromptPoint { X = p.X, Y = p.Y, Label = p.Label }).ToList();
                PromptBox box = _box == null ? null : new PromptBox { X1 = _box.X1, Y1 = _box.Y1, X2 = _box.X2, Y2 = _box.Y2 };
                _result = await _engine.SegmentAsync(_embedding, points, box, _original.PixelWidth, _original.PixelHeight);
                _overlayImage.Source = ImageUtils.CreateOverlay(_original, _result.Mask);
                int foreground = _result.Mask.Count(value => value);
                double ratio = 100.0 * foreground / _result.Mask.Length;
                _scoreInfo.Text = string.Format(
                    "候选 IoU：{0}\n最佳掩码：#{1} · 前景 {2:F2}%\n解码耗时：{3} ms",
                    string.Join(" / ", _result.Scores.Select(score => score.ToString("F3"))),
                    _result.BestIndex + 1,
                    ratio,
                    _result.DecoderMilliseconds);
                _scoreInfo.Foreground = Theme.Ink;
                _status.Text = "分割完成。可继续调整提示，或导出叠加图与掩码。";
            }
            catch (Exception ex)
            {
                _status.Text = "分割失败：" + ex.GetBaseException().Message;
                MessageBox.Show(this, ex.GetBaseException().Message, "分割失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally
            {
                SetBusy(false, null);
            }
        }

        private void OnCanvasLeftDown(object sender, MouseButtonEventArgs e)
        {
            if (_original == null || _busy) return;
            System.Windows.Point position = Clamp(e.GetPosition(_promptCanvas));
            if (_boxMode.IsChecked == true)
            {
                _dragging = true;
                _dragStart = position;
                _promptCanvas.CaptureMouse();
                _dragRectangle = new Rectangle
                {
                    Stroke = Theme.AccentStrong,
                    StrokeThickness = Math.Max(_original.PixelWidth, _original.PixelHeight) / 300.0,
                    Fill = Theme.Color("#22B07D2B")
                };
                Canvas.SetLeft(_dragRectangle, position.X);
                Canvas.SetTop(_dragRectangle, position.Y);
                _promptCanvas.Children.Add(_dragRectangle);
            }
            else
            {
                AddPoint(position, _negativeMode.IsChecked == true ? 0 : 1);
            }
            e.Handled = true;
        }

        private void OnCanvasRightDown(object sender, MouseButtonEventArgs e)
        {
            if (_original == null || _busy || _boxMode.IsChecked == true) return;
            AddPoint(Clamp(e.GetPosition(_promptCanvas)), 0);
            e.Handled = true;
        }

        private void OnCanvasMove(object sender, MouseEventArgs e)
        {
            if (!_dragging || _dragRectangle == null) return;
            System.Windows.Point current = Clamp(e.GetPosition(_promptCanvas));
            double x = Math.Min(_dragStart.X, current.X);
            double y = Math.Min(_dragStart.Y, current.Y);
            Canvas.SetLeft(_dragRectangle, x);
            Canvas.SetTop(_dragRectangle, y);
            _dragRectangle.Width = Math.Abs(current.X - _dragStart.X);
            _dragRectangle.Height = Math.Abs(current.Y - _dragStart.Y);
        }

        private void OnCanvasLeftUp(object sender, MouseButtonEventArgs e)
        {
            if (!_dragging) return;
            _dragging = false;
            _promptCanvas.ReleaseMouseCapture();
            System.Windows.Point current = Clamp(e.GetPosition(_promptCanvas));
            double width = Math.Abs(current.X - _dragStart.X);
            double height = Math.Abs(current.Y - _dragStart.Y);
            if (width >= 3 && height >= 3)
            {
                _box = new PromptBox
                {
                    X1 = Math.Min(_dragStart.X, current.X),
                    Y1 = Math.Min(_dragStart.Y, current.Y),
                    X2 = Math.Max(_dragStart.X, current.X),
                    Y2 = Math.Max(_dragStart.Y, current.Y)
                };
                ClearResult();
            }
            _dragRectangle = null;
            RenderPrompts();
            e.Handled = true;
        }

        private void AddPoint(System.Windows.Point position, long label)
        {
            _points.Add(new PromptPoint { X = position.X, Y = position.Y, Label = label });
            ClearResult();
            RenderPrompts();
            _status.Text = label == 1 ? "已添加正点。" : "已添加负点。";
        }

        private void RenderPrompts()
        {
            _promptCanvas.Children.Clear();
            if (_original == null) return;
            double unit = Math.Max(_original.PixelWidth, _original.PixelHeight) / 700.0;
            double diameter = Math.Max(6, unit * 12);
            foreach (PromptPoint point in _points)
            {
                var marker = new Ellipse
                {
                    Width = diameter,
                    Height = diameter,
                    Fill = point.Label == 1 ? Theme.Green : Theme.Red,
                    Stroke = Theme.Color("#FFFAF0"),
                    StrokeThickness = Math.Max(1, unit * 1.8),
                    IsHitTestVisible = false
                };
                Canvas.SetLeft(marker, point.X - diameter / 2);
                Canvas.SetTop(marker, point.Y - diameter / 2);
                _promptCanvas.Children.Add(marker);
            }
            if (_box != null)
            {
                var rectangle = new Rectangle
                {
                    Width = _box.X2 - _box.X1,
                    Height = _box.Y2 - _box.Y1,
                    Stroke = Theme.AccentStrong,
                    StrokeThickness = Math.Max(2, unit * 2.4),
                    Fill = Theme.Color("#18B07D2B"),
                    IsHitTestVisible = false
                };
                Canvas.SetLeft(rectangle, _box.X1);
                Canvas.SetTop(rectangle, _box.Y1);
                _promptCanvas.Children.Add(rectangle);
            }
            UpdateControls();
        }

        private void ClearPrompts()
        {
            _points.Clear();
            _box = null;
            _dragRectangle = null;
            ClearResult();
            RenderPrompts();
        }

        private void ClearResult()
        {
            _result = null;
            _overlayImage.Source = null;
            _scoreInfo.Text = "尚未生成分割结果。";
            _scoreInfo.Foreground = Theme.Muted;
            UpdateControls();
        }

        private void OnSaveOverlay(object sender, RoutedEventArgs e)
        {
            if (_result == null || _original == null) return;
            string path = SavePath("_叠加图.png");
            if (path == null) return;
            try
            {
                ImageUtils.SavePng(_overlayImage.Source as BitmapSource, path);
                _status.Text = "叠加图已保存：" + path;
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, ex.GetBaseException().Message, "保存失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }

        private void OnSaveMask(object sender, RoutedEventArgs e)
        {
            if (_result == null) return;
            string path = SavePath("_掩码.png");
            if (path == null) return;
            try
            {
                ImageUtils.SavePng(ImageUtils.CreateMask(_result), path);
                _status.Text = "黑白掩码已保存：" + path;
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, ex.GetBaseException().Message, "导出失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }

        private async System.Threading.Tasks.Task SaveResultJson(bool overlay)
        {
            if (_result == null || _busy) return;
            string path = SaveJsonPath(overlay ? "_叠加图.json" : "_掩膜.json");
            if (path == null) return;
            BitmapSource source = overlay ? _overlayImage.Source as BitmapSource : ImageUtils.CreateMask(_result);
            string kind = overlay ? "overlay" : "mask";
            try
            {
                SetBusy(true, "正在编码 AVIF 并导出 X-AnyLabeling JSON…");
                await System.Threading.Tasks.Task.Run(() => XAnyLabelingExporter.Export(path, source, _result, kind));
                _status.Text = "X-AnyLabeling JSON 已保存：" + path;
            }
            catch (Exception ex)
            {
                _status.Text = "JSON 导出失败：" + ex.GetBaseException().Message;
                MessageBox.Show(this, ex.GetBaseException().Message, "JSON 导出失败", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally
            {
                SetBusy(false, null);
            }
        }

        private string SaveJsonPath(string suffix)
        {
            string name = string.IsNullOrEmpty(_imagePath) ? "sam3-result" : IOPath.GetFileNameWithoutExtension(_imagePath);
            if (_frameCount > 1) name += "_帧" + (_frameIndex + 1).ToString("D4");
            var dialog = new SaveFileDialog
            {
                Filter = "X-AnyLabeling JSON|*.json",
                FileName = name + "_" + DateTime.Now.ToString("yyyyMMdd_HHmmss") + suffix,
                AddExtension = true
            };
            return dialog.ShowDialog(this) == true ? dialog.FileName : null;
        }

        private string SavePath(string suffix)
        {
            string name = string.IsNullOrEmpty(_imagePath) ? "sam3-result" : IOPath.GetFileNameWithoutExtension(_imagePath);
            if (_frameCount > 1) name += "_帧" + (_frameIndex + 1).ToString("D4");
            var dialog = new SaveFileDialog
            {
                Filter = "PNG 图片|*.png",
                FileName = name + "_" + DateTime.Now.ToString("yyyyMMdd_HHmmss") + suffix,
                AddExtension = true
            };
            return dialog.ShowDialog(this) == true ? dialog.FileName : null;
        }

        private void OnDragOver(object sender, DragEventArgs e)
        {
            e.Effects = HasDroppedFile(e.Data) && !_busy ? DragDropEffects.Copy : DragDropEffects.None;
            e.Handled = true;
        }

        private async void OnDrop(object sender, DragEventArgs e)
        {
            if (!HasDroppedFile(e.Data) || _busy) return;
            string[] files = (string[])e.Data.GetData(DataFormats.FileDrop);
            if (files.Length > 0) await OpenImage(files[0]);
        }

        private static bool HasDroppedFile(IDataObject data)
        {
            return data.GetDataPresent(DataFormats.FileDrop);
        }

        private System.Windows.Point Clamp(System.Windows.Point point)
        {
            return new System.Windows.Point(
                Math.Max(0, Math.Min(_original.PixelWidth, point.X)),
                Math.Max(0, Math.Min(_original.PixelHeight, point.Y)));
        }

        private void SetBusy(bool busy, string message)
        {
            _busy = busy;
            if (message != null) _status.Text = message;
            UpdateControls();
        }

        private void UpdateControls()
        {
            _openButton.IsEnabled = !_busy && _modelReady;
            _segmentButton.IsEnabled = !_busy && _original != null && (_embedding != null || _frameCount > 1) && (_points.Count > 0 || _box != null);
            _clearPromptsButton.IsEnabled = !_busy && _original != null;
            _clearResultButton.IsEnabled = !_busy && _result != null;
            _saveOverlayButton.IsEnabled = !_busy && _result != null;
            _saveMaskButton.IsEnabled = !_busy && _result != null;
            _saveOverlayJsonButton.IsEnabled = !_busy && _result != null;
            _saveMaskJsonButton.IsEnabled = !_busy && _result != null;
            _frameControls.Visibility = _frameCount > 1 ? Visibility.Visible : Visibility.Collapsed;
            _previousFrameButton.IsEnabled = !_busy && _frameIndex > 0;
            _nextFrameButton.IsEnabled = !_busy && _frameIndex + 1 < _frameCount;
        }

        private void OnClosing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            if (_busy)
            {
                e.Cancel = true;
                _status.Text = "推理正在进行，请等待当前任务完成后再关闭。";
                return;
            }
            _engine.Dispose();
        }

        private static BitmapSource LoadLogo()
        {
            return new BitmapImage(new Uri("pack://application:,,,/Assets/huggingface_logo.png", UriKind.Absolute));
        }
    }
}
