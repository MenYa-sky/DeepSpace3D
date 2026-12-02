import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("document", "topics", "has_iframe"), [
    ("README.md", ("快速上手", "命令行", "开源合规"), False),
    ("docs/使用指南.md", ("导入素材", "深度与厚度雕刻", "运镜", "动态预览", "批量",
                       "自由探索快捷键", "个人摄影主页", "iOS Safari", "Android Chrome", "常见问题"), True),
])
def test_user_documentation(document, topics, has_iframe):
    content = (ROOT / document).read_text(encoding="utf-8")
    for topic in topics:
        assert topic in content
    if has_iframe:
        assert "<iframe" in content and "</iframe>" in content
        assert "_web/index.html" in content
    else:
        assert "个人摄影主页" not in content


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Shell shortcut integration")
def test_shortcut_target_and_working_directory(tmp_path):
    destination = tmp_path / "DeepSpace3D.lnk"
    subprocess.run([sys.executable, ROOT / "scripts/create_desktop_shortcut.py", "--output", destination],
                   cwd=tmp_path, check=True)
    assert destination.is_file() and destination.stat().st_size > 0

    # Read the saved link independently via COM without launching the workbench.
    read_link = """
        $ErrorActionPreference = 'Stop'
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut($env:TEST_LINK)
        if ($link.TargetPath -ne $env:TEST_TARGET) { throw 'Unexpected shortcut target' }
        if ($link.WorkingDirectory -ne $env:TEST_ROOT) { throw 'Unexpected working directory' }
        if ($link.Arguments) { throw 'Unexpected launcher arguments' }
    """
    env = dict(os.environ, TEST_LINK=str(destination), TEST_ROOT=str(ROOT), TEST_TARGET=str(ROOT / "启动工作台.cmd"))
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", read_link],
                   cwd=tmp_path, env=env, check=True)
