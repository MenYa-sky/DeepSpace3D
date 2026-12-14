"""Keep GUI smoke tests out of the desktop user's recovery session."""

import pytest


@pytest.fixture(autouse=True)
def isolated_workbench_cache(monkeypatch, tmp_path):
    # A window can autosave on close even when a test never clicks Save.
    # Explicit cache_root arguments still take precedence in recovery tests.
    monkeypatch.setenv("DEEPSKYCRAFT_WORKBENCH_CACHE", str(tmp_path / "workbench-cache"))
