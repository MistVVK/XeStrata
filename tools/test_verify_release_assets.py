#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for tools/package/verify_release_assets.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "tools" / "package"
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import verify_release_assets as vra  # noqa: E402


class VerifyReleaseAssetsTests(unittest.TestCase):
    def _make_tree(
        self,
        root: Path,
        *,
        commit: str = "abcdef1234567890",
        engine_extra: bytes = b"",
        include_78: bool = True,
        include_41: bool = True,
    ) -> None:
        eng_dir = root / "usr" / "lib64" / "xestrata" / "engine"
        share_dir = root / "usr" / "share" / "xestrata"
        eng_dir.mkdir(parents=True)
        share_dir.mkdir(parents=True)
        meta: dict[str, object] = {"source": "package", "version": "0.2.21-1"}
        if commit is not None:
            meta["commit"] = commit
        (eng_dir / "BUILD.json").write_text(json.dumps(meta), encoding="utf-8")
        eng_bytes = b"\x7fELF" + engine_extra
        if include_78:
            eng_bytes += b"\x00".join(s.encode("utf-8") for s in vra.REQUIRED_ENGINE_STRINGS)
        (eng_dir / "xestrata-engine").write_bytes(eng_bytes)
        for exe in vra.REQUIRED_ENGINE_EXES:
            if exe != "xestrata-engine":
                (eng_dir / exe).write_bytes(b"\x7fELF")
        setup_text = "# setup\n"
        if include_41:
            setup_text += "\n".join(vra.REQUIRED_SETUP_STRINGS) + "\n"
        (share_dir / "setup.py").write_text(setup_text, encoding="utf-8")

    def test_valid_tree_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root)
            res = vra.inspect_extracted(Path("dummy.rpm"), root, expected_commit="abcdef123456")
            self.assertEqual(res.errors, [])
            self.assertEqual(res.commit, "abcdef1234567890")

    def test_missing_78_and_41_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root, commit="", include_78=False, include_41=False)
            res = vra.inspect_extracted(Path("old.deb"), root)
            self.assertTrue(any("empty/missing commit" in e for e in res.errors), res.errors)
            self.assertTrue(any("mtp draft: timed out" in e for e in res.errors), res.errors)
            self.assertTrue(any("LISTING_SELECTOR" in e for e in res.errors), res.errors)

    def test_commit_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root, commit="111111111111")
            res = vra.inspect_extracted(Path("wrong.deb"), root, expected_commit="222222222222")
            self.assertTrue(any("does not match" in e for e in res.errors), res.errors)

    def test_extra_required_strings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root, engine_extra=b"joint_matrix 8x8x16/8")
            ok = vra.inspect_extracted(
                Path("ok.rpm"), root,
                engine_strings=vra.REQUIRED_ENGINE_STRINGS + ("joint_matrix 8x8x16/8",),
            )
            self.assertEqual(ok.errors, [])
            bad = vra.inspect_extracted(
                Path("bad.rpm"), root,
                engine_strings=vra.REQUIRED_ENGINE_STRINGS + ("missing-marker",),
            )
            self.assertTrue(any("missing-marker" in e for e in bad.errors), bad.errors)

    def test_missing_packaged_exe_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root)
            (root / "usr" / "lib64" / "xestrata" / "engine" / "xestrata-device").unlink()
            (root / "usr" / "lib64" / "xestrata" / "engine" / "xestrata-image-mf-train").unlink()
            res = vra.inspect_extracted(Path("missing.deb"), root)
            self.assertIn("missing xestrata-device", res.errors)
            self.assertIn("missing xestrata-image-mf-train", res.errors)

    def test_archive_members_checks_win_exes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_tree(root)
            members = [f"XeStrata-0.2.23/app/engine/{exe}.exe" for exe in vra.REQUIRED_ENGINE_EXES]
            ok = vra.inspect_extracted(Path("ok.7z"), root, archive_members=members)
            self.assertEqual(ok.errors, [])
            members.remove("XeStrata-0.2.23/app/engine/xestrata-device.exe")
            bad = vra.inspect_extracted(Path("bad.7z"), root, archive_members=members)
            self.assertIn("missing xestrata-device", bad.errors)


if __name__ == "__main__":
    unittest.main()
