"""Build the private Windows x64 runtime from installed packages, never from user data."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
RUNTIME = Path(".venv")
SITE = RUNTIME / "Lib/site-packages"
LIBRARIES = set("""
    _yaml astropy astropy_iers_data astroquery bs4 certifi cffi charset_normalizer colorama
    cv2 erfa glcontext html5lib idna imageio_ffmpeg jaraco keyring moderngl more_itertools
    numpy numpy.libs packaging PIL pycparser pyvo rendercanvas requests scipy scipy.libs
    shiboken6 soupsieve urllib3 webencodings wgpu win32ctypes yaml
""".split())
METADATA = LIBRARIES | set("""
    beautifulsoup4 jaraco_context jaraco_functools jaraco.classes opencv_python pillow pyerfa
    pyside6 pyside6_essentials pywin32_ctypes pyyaml six typing_extensions
""".split())
QT = set("""
    __init__.py _config.py _git_pyside_version.py pyside6.abi3.dll
    QtCore.pyd QtGui.pyd QtWidgets.pyd QtSvg.pyd
    Qt6Core.dll Qt6Gui.dll Qt6Widgets.dll Qt6Svg.dll Qt6Network.dll Qt6DBus.dll
    Qt6OpenGL.dll msvcp140.dll msvcp140_1.dll msvcp140_2.dll msvcp140_codecvt_ids.dll
    vcruntime140.dll vcruntime140_1.dll concrt140.dll opengl32sw.dll
""".split())


def inputs():
    python = Path(sys.base_prefix)
    for name in ("python.exe", "pythonw.exe", "python312.dll", "python3.dll", "vcruntime140.dll",
                 "vcruntime140_1.dll", "LICENSE.txt"):
        yield python / name, RUNTIME / "Scripts" / name
    for folder in ("DLLs", "Lib"):
        for path in (python / folder).rglob("*"):
            rel = path.relative_to(python)
            if (path.is_file() and not set(rel.parts).intersection(
                    {"__pycache__", "site-packages", "idlelib", "ensurepip", "test", "tests", "venv", "tkinter"})
                    and not path.name.startswith(("_test", "_tkinter", "_ctypes_test"))
                    and path.suffix.lower() in {".py", ".pyd", ".dll", ".txt", ".pem", ".crt", ".pickle"}):
                yield path, RUNTIME / rel
    packages = Path(sys.prefix) / "Lib/site-packages"
    for header in (packages / "wgpu/resources").glob("*.h"):
        yield header, SITE / "wgpu/resources" / header.name
    for runner in ("__init__.py", "runner.py"):
        yield packages / "astropy/tests" / runner, SITE / "astropy/tests" / runner
    for folder in packages.iterdir():
        name = folder.name
        if folder.is_file():
            if name in ("_moderngl.py", "six.py", "typing_extensions.py") or name.startswith("_cffi_backend."):
                yield folder, SITE / name
            continue
        if name.endswith(".dist-info"):
            if name.split("-")[0] not in METADATA:
                continue
        elif name not in LIBRARIES | {"PySide6"}:
            continue
        for path in folder.rglob("*"):
            rel = path.relative_to(folder)
            if (not path.is_file() or set(rel.parts).intersection({"__pycache__", "test", "tests", "examples"})
                    or path.name in {"direct_url.json", "RECORD", "INSTALLER"}
                    or path.suffix.lower() in {".pyc", ".pyo", ".pdb", ".lib", ".h", ".pyi", ".whl"}):
                continue
            if name == "PySide6" and not (rel.as_posix() in QT or rel.as_posix().startswith(
                    ("plugins/platforms/", "plugins/imageformats/", "plugins/styles/", "translations/qtbase_zh_CN."))):
                continue
            yield path, SITE / name / rel
    base = ROOT / "src/deepskycraft"
    for pattern in ("*.py", "constellations_j2000.json", "renderers/*.py", "ui/*.py", "ui/assets/DeepSkyCraft.ico",
                    "ui/assets/DeepSkyCraft-1.8s.mp4", "web/index.html", "web/viewer.js"):
        for path in base.glob(pattern):
            yield path, path.relative_to(ROOT)


def digest(path):
    with path.open("rb") as source:
        import hashlib
        return hashlib.file_digest(source, "sha256").hexdigest()


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    for path, rel in inputs():
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Link in distribution input: {path}")
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    scripts = out / RUNTIME / "Scripts"
    (scripts / "python312._pth").write_text(
        ".\n../DLLs\n../Lib\n../Lib/site-packages\n../../src\n", "ascii")
    launcher(out)
    manifest(out)


def launcher(out):
    csc = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(csc), "/nologo", "/target:winexe", "/platform:x64", "/optimize+", "/codepage:65001",
                    "/reference:System.Windows.Forms.dll", "/win32icon:" + str(out / "src/deepskycraft/ui/assets/DeepSkyCraft.ico"),
                    "/out:" + str(out / "DeepSkyCraft.exe"), str(ROOT / "scripts/windows_launcher.cs")],
                   check=True, creationflags=subprocess.CREATE_NO_WINDOW)


def manifest(out):
    files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out.parent / (out.name + ".manifest.json")).write_text(json.dumps(files, indent=2), encoding="utf-8")
    print(f"{len(files)} files, {sum((out / n).stat().st_size for n in files):,} bytes")


def verify(out):
    manifest = json.loads((out.parent / (out.name + ".manifest.json")).read_text("utf-8"))
    allowed = {path.as_posix() for _, path in inputs()} | {"DeepSkyCraft.exe", ".venv/Scripts/python312._pth"}
    if allowed != set(manifest):
        raise ValueError("Runtime manifest and distribution inputs do not match")
    for name, expected in manifest.items():
        path = out / name
        if not path.resolve().is_relative_to(out) or digest(path) != expected:
            raise ValueError(f"Invalid distribution file: {name}")
    return sorted(manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--msi", action="store_true", help="Package an already built and verified folder")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        parser.error("Use the Windows x64 project environment (Python 3.12)")
    out = args.folder.resolve()
    if not args.msi:
        build(out)
    else:
        from windows_msi import write_installer
        write_installer(out, verify(out), VERSION, ROOT / ".cache/studio1215/installer")


if __name__ == "__main__":
    main()
