"""Run a headless browser in a process tree owned only by this test."""

from contextlib import contextmanager
import os
import signal
import subprocess
import sys
import time


@contextmanager
def _windows_browser(args, **options):
    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE

    class Accounting(ct.Structure):
        _fields_ = [("times", ct.c_longlong * 4), ("faults", DWORD), ("total", DWORD),
                    ("active", DWORD), ("terminated", DWORD)]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = HANDLE
    job = HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ct.WinError(ct.get_last_error())

    # Wait for job assignment before starting Chromium. Otherwise it can
    # launch GPU and renderer children before they inherit the job.
    launcher = ("import subprocess, sys; "
                "sys.exit(subprocess.call(sys.argv[1:]) if sys.stdin.buffer.read(1) else 1)")
    try:
        with subprocess.Popen([sys.executable, "-I", "-S", "-c", launcher, *args],
                              stdin=subprocess.PIPE, **options) as process:
            if not kernel.AssignProcessToJobObject(job, HANDLE(int(process._handle))):
                raise ct.WinError(ct.get_last_error())
            try:
                process.stdin.write(b"1")
                process.stdin.close()
                yield process
            finally:
                if not kernel.TerminateJobObject(job, 1):
                    process.kill()
                    raise ct.WinError(ct.get_last_error())
                stats = Accounting()
                deadline = time.monotonic() + 10
                while True:
                    if not kernel.QueryInformationJobObject(job, 1, ct.byref(stats), ct.sizeof(stats), None):
                        raise ct.WinError(ct.get_last_error())
                    if not stats.active:
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{stats.active} browser processes still running")
                    time.sleep(0.02)
    finally:
        kernel.CloseHandle(job)


@contextmanager
def headless_browser(args):
    options = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.name == "nt":
        with _windows_browser(args, **options) as process:
            yield process
    else:
        with subprocess.Popen(args, start_new_session=True, **options) as process:
            try:
                yield process
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
