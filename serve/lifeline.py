# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""Ensure spawned child processes terminate when the server dies abnormally.

Graceful shutdown sends QUIT / SIGTERM / SIGKILL via ``serve.line_process``.
This module provides the kernel-level backstop when none of that runs (SIGKILL,
a crash, or a closed console):

* Linux: every child is spawned from one long-lived daemon anchor thread and
  receives ``PR_SET_PDEATHSIG = SIGKILL``.  Because Linux binds
  ``PR_SET_PDEATHSIG`` to the forking thread rather than the process, spawning
  through a dedicated anchor thread prevents a short-lived request thread from
  falsely killing an engine when that thread exits.
* Windows: attaches the child to the process-wide kill-on-close Job Object
  (``serve.winjob.assign_default``) and puts it in its own process group.
* POSIX: gives the child its own process group unless the caller already asked
  for ``start_new_session`` or an explicit ``process_group``, so terminal Ctrl+C
  reaches only the server.
"""
from __future__ import annotations

import concurrent.futures
import os
import queue
import signal
import subprocess
import sys
import threading
from typing import Any, Callable

from serve import winjob

WINDOWS = os.name == "nt"
LINUX = sys.platform.startswith("linux")
NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)

PR_SET_PDEATHSIG = 1
_prctl: Any = None
if LINUX:
    try:
        import ctypes

        _prctl = ctypes.CDLL(None, use_errno=True).prctl
        _prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
    except (OSError, AttributeError):
        _prctl = None


class _Anchor:
    """Long-lived daemon thread that performs every POSIX ``Popen`` call."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[Callable[[], Any], concurrent.futures.Future[Any]]] = queue.Queue()
        threading.Thread(target=self._run, name="xestrata-engine-anchor", daemon=True).start()

    def _run(self) -> None:
        while True:
            fn, future = self._jobs.get()
            try:
                future.set_result(fn())
            except BaseException as exc:  # noqa: BLE001 - propagated to caller thread
                future.set_exception(exc)

    def call(self, fn: Callable[[], Any]) -> Any:
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._jobs.put((fn, future))
        return future.result()


_anchor: _Anchor | None = None
_anchor_lock = threading.Lock()


def _the_anchor() -> _Anchor:
    global _anchor
    with _anchor_lock:
        if _anchor is None:
            _anchor = _Anchor()
        return _anchor


def _child_setup(
    parent_pid: int, *, own_pgrp: bool = True, then: Callable[[], Any] | None = None,
) -> Callable[[], None]:
    """Child ``preexec_fn``: optional own process group, Linux PDEATHSIG, and chained hook."""
    def run() -> None:
        if own_pgrp:
            os.setpgid(0, 0)
        if _prctl is not None:
            _prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
            if os.getppid() != parent_pid:  # parent died between fork and prctl
                os.kill(os.getpid(), signal.SIGKILL)
        if then is not None:
            then()
    return run


_children: list[subprocess.Popen[Any]] = []
_children_lock = threading.Lock()


def _remember(child: subprocess.Popen[Any]) -> subprocess.Popen[Any]:
    with _children_lock:
        _children[:] = [c for c in _children if c.poll() is None]
        _children.append(child)
    return child


def popen(args: Any, **kw: Any) -> subprocess.Popen[Any]:
    """``subprocess.Popen(args, **kw)`` for a child process that must not outlive this server."""
    if WINDOWS:
        kw["creationflags"] = kw.get("creationflags", 0) | NEW_PROCESS_GROUP
        child = subprocess.Popen(args, **kw)
        winjob.assign_default(child)
        return _remember(child)
    own_pgrp = not bool(kw.get("start_new_session")) and kw.get("process_group") is None
    kw["preexec_fn"] = _child_setup(os.getpid(), own_pgrp=own_pgrp, then=kw.get("preexec_fn"))
    return _remember(_the_anchor().call(lambda: subprocess.Popen(args, **kw)))


def reap(grace: float = 5.0) -> int:
    """Terminate and, after ``grace`` seconds, kill any remembered child still running."""
    with _children_lock:
        running = [c for c in _children if c.poll() is None]
    for child in running:
        try:
            child.terminate()
        except OSError:
            pass
    for child in running:
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                child.kill()
                child.wait(timeout=grace)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass
    return len(running)
