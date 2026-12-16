"""Keep GUI smoke tests out of the desktop user's recovery session."""

import sys

import pytest


@pytest.fixture(autouse=True)
def isolated_workbench_cache(monkeypatch, tmp_path):
    # A window can autosave on close even when a test never clicks Save.
    # Explicit cache_root arguments still take precedence in recovery tests.
    monkeypatch.setenv("DEEPSKYCRAFT_WORKBENCH_CACHE", str(tmp_path / "workbench-cache"))
    # A non-interactive close preserves the recovery snapshot. Prompt branches
    # are exercised explicitly in the studio workflow tests.
    from deepskycraft.ui import workflow
    def skip_prompt(*_):
        from PySide6.QtWidgets import QMessageBox
        return QMessageBox.StandardButton.Discard

    monkeypatch.setattr(workflow, "ask_unsaved", skip_prompt)
    yield
    # Tests share one QApplication. Dispose closed editors and their owned native
    # popups before another test starts an event loop on the same thread.
    module = sys.modules.get("deepskycraft.ui.workbench")
    if module is not None:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication

        if QApplication.instance() is not None:
            for window in QApplication.topLevelWidgets():
                if isinstance(window, module.DeepSkyCraftWorkbench) and window._closing:
                    window.deleteLater()
                    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


@pytest.fixture
def wait_gui():
    """Pump Qt events until a worker has delivered the requested frame."""
    from time import monotonic
    from PySide6.QtTest import QTest

    def wait(condition, timeout=12):
        deadline = monotonic() + timeout
        while not condition():
            if monotonic() > deadline:
                pytest.fail("Timed out waiting for the workbench")
            QTest.qWait(10)

    return wait
