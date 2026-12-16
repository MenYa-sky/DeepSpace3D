// Windowed entry point for the isolated, movable Python distribution.
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class DeepSkyCraft {
    [STAThread]
    public static int Main(string[] args) {
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string command = "-B -X utf8 -m deepskycraft.cli ui";
            if (args.Length > 0) {
                if (args.Length != 1 || !File.Exists(args[0]))
                    throw new ArgumentException("请选择一个有效的工程文件或照片。");
                string input = Path.GetFullPath(args[0]);
                command += " --sample \"" + input + "\"";
            }
            ProcessStartInfo info = new ProcessStartInfo(
                Path.Combine(root, @".venv\Scripts\pythonw.exe"), command);
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardError = true;
            info.StandardErrorEncoding = System.Text.Encoding.UTF8;
            using (Process editor = Process.Start(info)) {
                string detail = "";
                editor.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) {
                    if (e.Data != null) {
                        detail += e.Data + Environment.NewLine;
                        if (detail.Length > 1200) detail = detail.Substring(detail.Length - 1200);
                    }
                };
                editor.BeginErrorReadLine();
                editor.WaitForExit();
                if (editor.ExitCode != 0)
                    throw new ApplicationException("工作台启动失败，请检查程序文件或修复安装。"
                        + Environment.NewLine + detail);
                return editor.ExitCode;
            }
        }
        catch (Exception e) {
            MessageBox.Show(e.Message, "DeepSkyCraft", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
