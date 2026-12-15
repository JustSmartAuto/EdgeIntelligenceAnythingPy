using System;
using System.Windows;

namespace Sam3SegmentationStudio
{
    internal static class Program
    {
        [STAThread]
        private static int Main()
        {
            try
            {
                NativeBootstrap.Initialize();
                var app = new Application
                {
                    ShutdownMode = ShutdownMode.OnMainWindowClose
                };
                var window = new MainWindow();
                app.MainWindow = window;
                window.Show();
                return app.Run();
            }
            catch (Exception ex)
            {
                MessageBox.Show(ex.ToString(), "SAM3 启动失败", MessageBoxButton.OK, MessageBoxImage.Error);
                return 1;
            }
        }
    }
}
