using System;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;

namespace Sam3SegmentationStudio
{
    internal static class Theme
    {
        public static readonly Brush Background = Color("#F2EBDF");
        public static readonly Brush Panel = Color("#FFFCF6");
        public static readonly Brush PanelSoft = Color("#F8F3E9");
        public static readonly Brush Accent = Color("#B07D2B");
        public static readonly Brush AccentStrong = Color("#96661F");
        public static readonly Brush AccentSoft = Color("#EADDC3");
        public static readonly Brush Ink = Color("#3D3325");
        public static readonly Brush Muted = Color("#8B7B63");
        public static readonly Brush Line = Color("#DDD0BC");
        public static readonly Brush Green = Color("#3F9B6E");
        public static readonly Brush Red = Color("#B85C52");

        public static Brush Color(string hex)
        {
            var brush = new SolidColorBrush((System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString(hex));
            brush.Freeze();
            return brush;
        }

        public static Border Card(UIElement child)
        {
            return new Border
            {
                Background = Panel,
                BorderBrush = Line,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(12),
                Padding = new Thickness(16),
                Child = child,
                Effect = new System.Windows.Media.Effects.DropShadowEffect
                {
                    Color = System.Windows.Media.Color.FromRgb(90, 66, 35),
                    BlurRadius = 18,
                    ShadowDepth = 3,
                    Opacity = 0.09
                }
            };
        }

        public static TextBlock Label(string text, double size = 13, bool muted = false)
        {
            return new TextBlock
            {
                Text = text,
                FontSize = size,
                Foreground = muted ? Muted : Ink,
                TextWrapping = TextWrapping.Wrap
            };
        }

        public static Button Button(string content, bool primary = false)
        {
            return new Button
            {
                Content = content,
                Style = ButtonStyle(primary),
                Padding = new Thickness(15, 8, 15, 8),
                MinHeight = 36,
                Cursor = System.Windows.Input.Cursors.Hand
            };
        }

        private static Style ButtonStyle(bool primary)
        {
            var style = new Style(typeof(System.Windows.Controls.Button));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.BackgroundProperty, primary ? Accent : Panel));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.ForegroundProperty, primary ? Theme.Color("#FFFAF0") : Ink));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.BorderBrushProperty, primary ? AccentStrong : Line));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.BorderThicknessProperty, new Thickness(1)));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.FontFamilyProperty, new FontFamily("Microsoft YaHei UI")));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.FontSizeProperty, 13.0));
            style.Setters.Add(new Setter(System.Windows.Controls.Button.SnapsToDevicePixelsProperty, true));

            var template = new ControlTemplate(typeof(System.Windows.Controls.Button));
            var border = new FrameworkElementFactory(typeof(Border), "Chrome");
            border.SetValue(Border.CornerRadiusProperty, new CornerRadius(8));
            border.SetValue(Border.BackgroundProperty, new TemplateBindingExtension(System.Windows.Controls.Button.BackgroundProperty));
            border.SetValue(Border.BorderBrushProperty, new TemplateBindingExtension(System.Windows.Controls.Button.BorderBrushProperty));
            border.SetValue(Border.BorderThicknessProperty, new TemplateBindingExtension(System.Windows.Controls.Button.BorderThicknessProperty));
            border.SetValue(Border.PaddingProperty, new TemplateBindingExtension(System.Windows.Controls.Button.PaddingProperty));
            var content = new FrameworkElementFactory(typeof(ContentPresenter));
            content.SetValue(ContentPresenter.HorizontalAlignmentProperty, HorizontalAlignment.Center);
            content.SetValue(ContentPresenter.VerticalAlignmentProperty, VerticalAlignment.Center);
            content.SetValue(ContentPresenter.RecognizesAccessKeyProperty, true);
            border.AppendChild(content);
            template.VisualTree = border;

            var hover = new Trigger { Property = System.Windows.Controls.Button.IsMouseOverProperty, Value = true };
            hover.Setters.Add(new Setter(Border.BackgroundProperty, primary ? AccentStrong : PanelSoft, "Chrome"));
            hover.Setters.Add(new Setter(Border.BorderBrushProperty, Accent, "Chrome"));
            template.Triggers.Add(hover);
            var disabled = new Trigger { Property = System.Windows.Controls.Button.IsEnabledProperty, Value = false };
            disabled.Setters.Add(new Setter(UIElement.OpacityProperty, 0.42));
            template.Triggers.Add(disabled);
            style.Setters.Add(new Setter(System.Windows.Controls.Button.TemplateProperty, template));
            return style;
        }
    }
}
