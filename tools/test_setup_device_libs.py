# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""An engine whose GPU library is not beside it says so (the completion review §7 line 20): setup's check-model adds
the sentence to ld.so's "cannot open shared object file" with the library's name, and to "undefined symbol" as before.

    python -m unittest tools.test_setup_device_libs
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

LD_SO = ("/opt/xestrata/engine/xestrata-engine: error while loading shared libraries: "
         "libxestrata_dev_engine.spir64.so: cannot open shared object file: No such file or directory")
UNDEFINED = "/opt/xestrata/engine/xestrata-engine: undefined symbol: xestrata_dev_engine_init"
SYCL = ("/opt/xestrata/engine/xestrata-engine: error while loading shared libraries: libsycl.so.9: "
        "cannot open shared object file: No such file or directory")


class EngineCheck(unittest.TestCase):
    def check(self, stderr: str) -> str:
        """engine_check's OSError for an engine that writes `stderr` and leaves as ld.so does (127): a program with
        --check-model in it, as setup looks for."""
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        exe = Path(d.name) / "xestrata-engine"
        exe.write_text(f"#!{sys.executable}\n# --check-model\nimport sys\n"
                       f"sys.stderr.write({stderr!r} + chr(10))\nsys.exit(127)\n", encoding="utf-8")
        exe.chmod(0o755)
        gguf = Path(d.name) / "model.gguf"
        gguf.write_bytes(b"GGUF")
        with self.assertRaises(OSError) as cm:
            setup.engine_check(exe, [], gguf)
        return str(cm.exception)

    def test_a_library_that_is_not_beside_the_engine_says_where_it_goes(self):
        got = self.check(LD_SO)
        self.assertIn("cannot find its GPU libraries (libxestrata_dev_*)", got)
        self.assertIn("same folder", got)

    def test_another_builds_library_is_named_as_before(self):
        self.assertIn("from different builds; reinstall them together", self.check(UNDEFINED))

    def test_another_library_missing_adds_nothing(self):
        got = self.check(SYCL)
        self.assertNotIn("libxestrata_dev_*", got)
        self.assertNotIn("reinstall them together", got)


if __name__ == "__main__":
    unittest.main()
