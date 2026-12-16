"""Create a Windows shortcut to the DeepSkyCraft workbench launcher in this checkout."""

import argparse
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "启动工作台.cmd"
ICON = ROOT / "src" / "deepskycraft" / "ui" / "assets" / "DeepSkyCraft.ico"
SHORTCUT_NAME = "DeepSkyCraft 工作台.lnk"

# Keep paths as Unicode data, including names with spaces and PowerShell metacharacters.
CREATE_SHORTCUT = r"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$path = $env:DEEPSKYCRAFT_SHORTCUT_OUTPUT
if (-not $path) {
    $desktop = $shell.SpecialFolders.Item('Desktop')
    $path = Join-Path $desktop $env:DEEPSKYCRAFT_SHORTCUT_NAME
}
if (-not [IO.Directory]::Exists([IO.Path]::GetDirectoryName($path))) {
    throw 'Shortcut destination folder does not exist.'
}
$exists = Test-Path -LiteralPath $path
$link = $shell.CreateShortcut($path)
$icon = $env:DEEPSKYCRAFT_ICON + ',0'
if ($exists) {
    if ($link.TargetPath -eq $env:DEEPSKYCRAFT_LAUNCHER -and
        $link.WorkingDirectory -eq $env:DEEPSKYCRAFT_ROOT -and -not $link.Arguments) {
        if ($link.IconLocation -ne $icon) {
            $link.IconLocation = $icon
            $link.Save()
        }
        Write-Output $path
        exit 0
    }
    throw 'A different item already exists at the shortcut destination.'
}
$link.TargetPath = $env:DEEPSKYCRAFT_LAUNCHER
$link.WorkingDirectory = $env:DEEPSKYCRAFT_ROOT
$link.Description = 'DeepSkyCraft'
$link.IconLocation = $icon
$link.Save()
Write-Output $path
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Alternative .lnk path in an existing folder")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("This tool requires Windows.")
    if not LAUNCHER.is_file():
        parser.error(f"Launcher not found: {LAUNCHER}")
    if not ICON.is_file():
        parser.error(f"Icon not found: {ICON}")
    output = args.output
    if output is not None:
        if output.suffix.lower() != ".lnk":
            parser.error("--output must end in .lnk")
        if output.resolve().is_relative_to(Path("E:/photo_out/0-深空天体")):
            parser.error("Original photo directory is read-only.")

    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    env = dict(os.environ, DEEPSKYCRAFT_ROOT=str(ROOT), DEEPSKYCRAFT_LAUNCHER=str(LAUNCHER), DEEPSKYCRAFT_ICON=str(ICON),
               DEEPSKYCRAFT_SHORTCUT_NAME=SHORTCUT_NAME, DEEPSKYCRAFT_SHORTCUT_OUTPUT=str(output.absolute()) if output else "")
    result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", CREATE_SHORTCUT], env=env)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
