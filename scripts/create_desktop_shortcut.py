"""Create a Windows shortcut to the workbench launcher in this checkout."""

import argparse
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "启动工作台.cmd"
SHORTCUT_NAME = "DeepSpace3D 工作台.lnk"

# Keep paths as Unicode data, including names with spaces and PowerShell metacharacters.
CREATE_SHORTCUT = r"""
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
$path = $env:DS3D_SHORTCUT_OUTPUT
if (-not $path) {
    $desktop = $shell.SpecialFolders.Item('Desktop')
    $path = Join-Path $desktop $env:DS3D_SHORTCUT_NAME
}
if (-not [IO.Directory]::Exists([IO.Path]::GetDirectoryName($path))) {
    throw 'Shortcut destination folder does not exist.'
}
$exists = Test-Path -LiteralPath $path
$link = $shell.CreateShortcut($path)
if ($exists) {
    if ($link.TargetPath -eq $env:DS3D_LAUNCHER -and
        $link.WorkingDirectory -eq $env:DS3D_ROOT -and -not $link.Arguments) {
        Write-Output $path
        exit 0
    }
    throw 'A different item already exists at the shortcut destination.'
}
$link.TargetPath = $env:DS3D_LAUNCHER
$link.WorkingDirectory = $env:DS3D_ROOT
$link.Description = 'DeepSpace3D'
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
    output = args.output
    if output is not None:
        if output.suffix.lower() != ".lnk":
            parser.error("--output must end in .lnk")
        if output.resolve().is_relative_to(Path("E:/photo_out/0-深空天体")):
            parser.error("Original photo directory is read-only.")

    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    env = dict(os.environ, DS3D_ROOT=str(ROOT), DS3D_LAUNCHER=str(LAUNCHER),
               DS3D_SHORTCUT_NAME=SHORTCUT_NAME, DS3D_SHORTCUT_OUTPUT=str(output.absolute()) if output else "")
    result = subprocess.run([powershell, "-NoProfile", "-NonInteractive", "-Command", CREATE_SHORTCUT], env=env)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
