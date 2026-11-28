#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for setup.check_compaction container io_uring warning (#34/#42)."""
from __future__ import annotations

import errno
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402


class CheckCompactionContainerTests(unittest.TestCase):
    def _run(self, *, in_container: bool, cua: str, memlock: float, io_uring_err: int) -> list[str]:
        warns: list[str] = []
        orig_exists = Path.exists
        orig_read_text = Path.read_text

        def fake_exists(p: Path) -> bool:
            if str(p) == "/run/.containerenv":
                return in_container
            if str(p) == "/.dockerenv":
                return False
            return orig_exists(p)

        def fake_read_text(p: Path, *args, **kwargs) -> str:
            if str(p) == "/proc/sys/vm/compact_unevictable_allowed":
                return cua + "\n"
            return orig_read_text(p, *args, **kwargs)

        with (
            mock.patch.object(setup, "WIN", False),
            mock.patch.object(setup, "wsl_version", return_value=0),
            mock.patch.object(setup, "memlock_gib", return_value=memlock),
            mock.patch.object(setup, "io_uring_blocked_errno", return_value=io_uring_err),
            mock.patch.object(setup, "warn", side_effect=warns.append),
            mock.patch.object(setup, "say"),
            mock.patch.object(Path, "exists", fake_exists),
            mock.patch.object(Path, "read_text", fake_read_text),
        ):
            setup.check_compaction({"intel"})
        return warns

    def test_container_eperm_warns(self) -> None:
        warns = self._run(in_container=True, cua="1", memlock=64.0, io_uring_err=errno.EPERM)
        self.assertTrue(any("io_uring is blocked in this container" in w and "Podman compose" in w for w in warns),
                        warns)

    def test_container_enosys_warns(self) -> None:
        warns = self._run(in_container=True, cua="1", memlock=64.0, io_uring_err=errno.ENOSYS)
        self.assertTrue(any("io_uring is blocked in this container" in w and "Incus/LXC" in w for w in warns), warns)

    def test_container_allowed_no_io_uring_warn(self) -> None:
        warns = self._run(in_container=True, cua="1", memlock=64.0, io_uring_err=0)
        self.assertFalse(any("io_uring is blocked" in w for w in warns), warns)

    def test_container_cua0_and_memlock_ok_no_warn(self) -> None:
        warns = self._run(in_container=True, cua="0", memlock=64.0, io_uring_err=errno.EPERM)
        self.assertEqual(warns, [])

    def test_container_cua0_but_low_memlock_warns(self) -> None:
        warns = self._run(in_container=True, cua="0", memlock=1.0, io_uring_err=errno.ENOSYS)
        self.assertTrue(any("io_uring is blocked in this container" in w for w in warns), warns)

    def test_host_never_emits_container_warning(self) -> None:
        warns = self._run(in_container=False, cua="1", memlock=64.0, io_uring_err=errno.EPERM)
        self.assertFalse(any("io_uring is blocked in this container" in w for w in warns), warns)


if __name__ == "__main__":
    unittest.main()
