# SPDX-FileCopyrightText: 2026 ArcHitecture contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Windows Job Object (KILL_ON_JOB_CLOSE) and sleep inhibitor (prevent_sleep) for serve/server.py.

No-op outside Windows so child process management stays cross-platform.
"""
from __future__ import annotations

import atexit
import os
import sys
import threading
from typing import Any

JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class WinJob:
    """Attach child processes to a Windows Job Object so they end when the server exits."""

    def __init__(self) -> None:
        self.handle: Any = None
        self.active = False
        self._ct: Any = None
        self._wt: Any = None
        self._k32: Any = None
        if os.name != "nt":
            return
        try:
            import ctypes
            from ctypes import wintypes

            self._ct, self._wt = ctypes, wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
            ]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            self._k32 = k32
            h = k32.CreateJobObjectW(None, None)
            if not h:
                return
            size_t = ctypes.c_size_t

            class _Basic(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", size_t),
                    ("MaximumWorkingSetSize", size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_void_p),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _Io(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in ("a", "b", "c", "d", "e", "f")]

            class _Ext(ctypes.Structure):
                _fields_ = [
                    ("Basic", _Basic),
                    ("Io", _Io),
                    ("ProcessMemoryLimit", size_t),
                    ("JobMemoryLimit", size_t),
                    ("PeakProcessMemoryUsed", size_t),
                    ("PeakJobMemoryUsed", size_t),
                ]

            info = _Ext()
            info.Basic.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(
                h, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info),
            ):
                k32.CloseHandle(h)
                return
            self.handle, self.active = h, True
        except Exception:
            self.handle, self.active = None, False

    def assign(self, pid_or_popen: Any) -> bool:
        """Attach a Popen or PID to this job. Returns False when inactive or unsupported."""
        if not self.active or self.handle is None:
            return False
        try:
            raw_handle = getattr(pid_or_popen, "_handle", None)
            if raw_handle:
                ph, own = int(raw_handle), False
            else:
                pid = pid_or_popen.pid if hasattr(pid_or_popen, "pid") else int(pid_or_popen)
                ph = self._k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
                own = True
                if not ph:
                    return False
            ok = bool(self._k32.AssignProcessToJobObject(self.handle, self._wt.HANDLE(ph)))
            if own:
                self._k32.CloseHandle(self._wt.HANDLE(ph))
            return ok
        except Exception:
            return False

    def close(self) -> None:
        h, self.handle, self.active = self.handle, None, False
        if h is not None and self._k32 is not None:
            try:
                self._k32.CloseHandle(h)
            except Exception:
                pass

    def __enter__(self) -> WinJob:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


_job_lock = threading.Lock()
_default_job: WinJob | None = None


def default_job() -> WinJob:
    """Process-wide WinJob closed at exit; no-op outside Windows."""
    global _default_job
    with _job_lock:
        if _default_job is None:
            _default_job = WinJob()
            if _default_job.active:
                atexit.register(_default_job.close)
        return _default_job


def assign_default(pid_or_popen: Any) -> bool:
    """Attach a spawned child process to the process-wide Windows Job Object."""
    if os.name != "nt":
        return False
    return default_job().assign(pid_or_popen)


def _set_thread_execution_state_fn() -> Any:
    import ctypes

    fn = ctypes.windll.kernel32.SetThreadExecutionState  # type: ignore[attr-defined]
    fn.argtypes = [ctypes.c_uint32]
    fn.restype = ctypes.c_uint32
    return fn


class KeepAwake:
    """Windows sleep inhibitor while requests are active/queued (reference-counted on one worker thread)."""

    def __init__(self, call: Any = None) -> None:
        self._call = call
        self._count = 0
        self._cond = threading.Condition()
        self._closed = False
        self._thread: threading.Thread | None = None

    @classmethod
    def create(cls, enabled: bool, say: Any = print) -> KeepAwake | None:
        if not enabled:
            return None
        if not sys.platform.startswith("win"):
            say('[xestrata] "prevent_sleep" is Windows-only: ignored here', flush=True)
            return None
        try:
            ka = cls(_set_thread_execution_state_fn())
        except (ImportError, AttributeError, OSError) as e:
            say(f'[xestrata] "prevent_sleep" could not be initialized: {e}', flush=True)
            return None
        atexit.register(ka.close)
        say("[xestrata] prevent_sleep: keeping Windows awake while a request runs", flush=True)
        return ka

    def _loop(self) -> None:
        held = False
        while True:
            with self._cond:
                while not self._closed and (self._count > 0) == held:
                    self._cond.wait()
                if self._closed:
                    break
                want = self._count > 0
            try:
                if self._call is not None:
                    self._call(ES_CONTINUOUS | ES_SYSTEM_REQUIRED if want else ES_CONTINUOUS)
            except Exception:
                pass
            held = want
        try:
            if self._call is not None:
                self._call(ES_CONTINUOUS)
        except Exception:
            pass

    def acquire(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._count += 1
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, daemon=True, name="xestrata-keepawake")
                self._thread.start()
            self._cond.notify_all()

    def release(self) -> None:
        with self._cond:
            self._count = max(0, self._count - 1)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2)
