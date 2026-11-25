# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The folder this user's serve processes share (serve/private_dir.py): the private folder on Linux, and on Windows the
state folder's, the grant at its making, the repair of one that cannot be written and the temp folder's fallback - all
with icacls and the platform mocked, since this machine has no Windows.

    python -m unittest serve.test_private_dir
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import private_dir  # noqa: E402


class Linux(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.win = mock.patch.object(private_dir, "WIN", False)
        self.win.start()
        self.addCleanup(self.win.stop)

    def test_the_folder_is_private_under_the_base(self):
        got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.base / f"xestrata-vram-{private_dir.user()}")
        self.assertTrue(got.is_dir())
        self.assertEqual(got.stat().st_mode & 0o777, 0o700)
        self.assertEqual(list(got.iterdir()), [])

    def test_a_planted_link_is_refused(self):
        root = self.base / f"xestrata-vram-{private_dir.user()}"
        (self.base / "elsewhere").mkdir()
        root.symlink_to(self.base / "elsewhere")
        with self.assertRaises(PermissionError):
            private_dir.folder("vram", str(self.base))

    def test_a_file_at_the_name_is_refused(self):
        (self.base / f"xestrata-vram-{private_dir.user()}").write_text("not a folder")
        with self.assertRaises(FileExistsError):
            private_dir.folder("vram", str(self.base))


class Windows(unittest.TestCase):
    """The Windows branches with icacls, the write probe and the temp folder mocked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.win = mock.patch.object(private_dir, "WIN", True)
        self.win.start()
        self.addCleanup(self.win.stop)

    def root(self, name: str = "vram") -> Path:
        return self.base / f"xestrata-{name}-{private_dir.user()}"

    def test_a_folder_it_makes_is_granted(self):
        with mock.patch.object(private_dir, "_grant", return_value=True) as grant, \
                mock.patch.object(private_dir, "_writable", return_value=True):
            got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.root())
        self.assertEqual([c.args[0] for c in grant.call_args_list], [self.root()])

    def test_a_folder_it_finds_writable_is_not_granted(self):
        self.root().mkdir()
        with mock.patch.object(private_dir, "_grant") as grant, \
                mock.patch.object(private_dir, "_writable", return_value=True):
            got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.root())
        grant.assert_not_called()

    def test_a_folder_it_cannot_write_is_repaired(self):
        self.root().mkdir()
        probes = []

        def writable(path):
            probes.append(path)
            return len(probes) > 1              # not writable at first, writable after the grant
        with mock.patch.object(private_dir, "_grant", return_value=True), \
                mock.patch.object(private_dir, "_writable", side_effect=writable):
            got = private_dir.folder("vram", str(self.base))
        self.assertEqual(got, self.root())
        self.assertEqual(probes, [self.root(), self.root()])

    def test_an_unrepairable_folder_falls_back_to_the_temp_one(self):
        self.root().mkdir()
        temp = self.base / "temp"
        temp.mkdir()
        with mock.patch.object(private_dir, "_base", return_value=self.base), \
                mock.patch.object(private_dir, "_grant", return_value=False) as grant, \
                mock.patch.object(private_dir, "_writable", side_effect=lambda p: p == temp / self.root().name), \
                mock.patch.object(private_dir.tempfile, "gettempdir", return_value=str(temp)):
            got = private_dir.folder("vram")
        self.assertEqual(got, temp / self.root().name)
        self.assertEqual([c.args[0] for c in grant.call_args_list], [self.root(), temp / self.root().name])

    def test_no_folder_this_user_can_write_is_a_permission_error(self):
        self.root().mkdir()
        temp = self.base / "temp"
        temp.mkdir()
        with mock.patch.object(private_dir, "_base", return_value=self.base), \
                mock.patch.object(private_dir, "_grant", return_value=False), \
                mock.patch.object(private_dir, "_writable", return_value=False), \
                mock.patch.object(private_dir.tempfile, "gettempdir", return_value=str(temp)):
            with self.assertRaises(PermissionError):
                private_dir.folder("vram")

    def test_the_state_folder_and_its_parent_are_made_and_granted(self):
        state = self.base / "xestrata" / "state"
        with mock.patch.object(private_dir.places, "user_dir", return_value=state), \
                mock.patch.object(private_dir, "_grant", return_value=True) as grant, \
                mock.patch.object(private_dir, "_writable", return_value=True):
            got = private_dir.folder("disk")
        self.assertEqual(got, state / f"xestrata-disk-{private_dir.user()}")
        self.assertEqual([c.args[0] for c in grant.call_args_list], [state.parent, state, got])


if __name__ == "__main__":
    unittest.main()
