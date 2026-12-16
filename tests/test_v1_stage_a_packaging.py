import os
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_distribution_package():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["name"] == "DeepSkyCraft"
    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/deepskycraft"]
    packages = {p.parent.name for p in (ROOT / "src").glob("*/__init__.py")}
    assert packages == {"deepskycraft"}


def test_cli_product_name():
    result = subprocess.run(
        [sys.executable, "-m", "deepskycraft.cli", "--help"], cwd=ROOT, check=True, capture_output=True,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
    )
    assert b"DeepSkyCraft" in result.stdout and b"deepskycraft.cli" in result.stdout


def test_photo_site_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from deepskycraft import SceneImageSet, HdCloudConfig, NebulaDepthConfig
    from deepskycraft import contracts, hd_cloud, nebula_depth
    from deepskycraft.astro_catalog import GaiaCatalogCache
    from deepskycraft.star_separation import StarSeparationConfig
    assert contracts.SceneImageSet is SceneImageSet
    assert hd_cloud.HdCloudConfig is HdCloudConfig
    assert nebula_depth.NebulaDepthConfig is NebulaDepthConfig
    assert GaiaCatalogCache.__module__ == "deepskycraft.astro_catalog"
    assert StarSeparationConfig.__module__ == "deepskycraft.star_separation"


def test_settings_and_presets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    from deepskycraft.pipeline import _hd_working_edge
    from deepskycraft.user_presets import UserPresets
    monkeypatch.setenv("DEEPSKYCRAFT_HD_WORKING_EDGE", "2048")
    assert _hd_working_edge() == 2048

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    current = tmp_path / ".deepskycraft" / "user_presets.json"
    assert UserPresets().path == current
    assert UserPresets().names("camera") == []
    current.parent.mkdir()
    current.write_text('{"camera":{"M45":{}},"reconstruction":{}}', encoding="utf-8")
    assert UserPresets().names("camera") == ["M45"]


@pytest.mark.parametrize(("document", "topics", "has_iframe"), [
    ("README.md", ("快速上手", "命令行", "开源合规"), False),
    ("docs/使用指南.md", ("导入素材", "深度与厚度雕刻", "运镜", "动态预览", "批量",
                       "自由探索快捷键", "个人摄影主页", "iOS Safari", "Android Chrome", "常见问题"), True),
])
def test_user_documentation(document, topics, has_iframe):
    content = (ROOT / document).read_text(encoding="utf-8")
    assert "DeepSkyCraft" in content.splitlines()[0]
    for topic in topics:
        assert topic in content
    if has_iframe:
        assert "<iframe" in content and "</iframe>" in content
        assert "_web/index.html" in content
    else:
        assert "个人摄影主页" not in content


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Shell shortcut integration")
def test_shortcut_target_and_working_directory(tmp_path):
    destination = tmp_path / "DeepSkyCraft.lnk"
    subprocess.run([sys.executable, ROOT / "scripts/create_desktop_shortcut.py", "--output", destination],
                   cwd=tmp_path, check=True)
    assert destination.is_file() and destination.stat().st_size > 0

    # Read the saved link independently via COM without launching the workbench.
    read_link = """
        $ErrorActionPreference = 'Stop'
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:TEST_LINK)
        if ($link.TargetPath -ne $env:TEST_TARGET) { throw 'Unexpected shortcut target' }
        if ($link.WorkingDirectory -ne $env:TEST_ROOT) { throw 'Unexpected working directory' }
        if ($link.IconLocation -ne ($env:TEST_ICON + ',0')) { throw 'Unexpected shortcut icon' }
        if ($link.Arguments) { throw 'Unexpected launcher arguments' }
        if ($link.Description -ne 'DeepSkyCraft') { throw 'Unexpected product name' }
    """
    env = dict(os.environ, TEST_LINK=str(destination), TEST_ROOT=str(ROOT),
               TEST_ICON=str(ROOT / "src/deepskycraft/ui/assets/DeepSkyCraft.ico"), TEST_TARGET=str(ROOT / "启动工作台.cmd"))
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", read_link],
                   cwd=tmp_path, env=env, check=True)
