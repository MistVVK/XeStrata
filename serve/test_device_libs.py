# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""An engine's failure about its device libraries says what to do (the completion review §7 line 20): another build's
library (ld.so's "undefined symbol: xestrata_dev_...") and one that is not there ("cannot open shared object file",
which names the library on the same line).

    python -m unittest serve.test_device_libs
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import device_libs  # noqa: E402

LD_SO = ("/opt/xestrata/engine/xestrata-engine: error while loading shared libraries: "
         "libxestrata_dev_engine.spir64.so: cannot open shared object file: No such file or directory")
SYCL = ("/opt/xestrata/engine/xestrata-engine: error while loading shared libraries: libsycl.so.9: "
        "cannot open shared object file: No such file or directory")


class Hint(unittest.TestCase):
    def test_a_library_that_is_not_there_says_where_it_goes(self):
        h = device_libs.hint(LD_SO)
        self.assertIn("libxestrata_dev_*", h)
        self.assertIn("same folder", h)
        self.assertIn("reinstall them together", h)      # the package puts them a folder below: a reinstall

    def test_another_builds_library_is_named_as_before(self):
        self.assertIn("from different builds; reinstall them together",
                      device_libs.hint("xestrata-engine: undefined symbol: xestrata_dev_engine_init\n"))

    def test_another_library_and_another_failure_add_nothing(self):
        self.assertEqual(device_libs.hint(SYCL), "")     # not a device library's
        self.assertEqual(device_libs.hint("xestrata serve: cannot open the pack\n"), "")
        self.assertEqual(device_libs.hint(""), "")

    def test_the_two_words_of_different_lines_are_not_one_librarys_failure(self):
        text = "loaded libxestrata_dev_engine.spir64.so\n" + SYCL + "\n"
        self.assertEqual(device_libs.hint(text), "")     # ld.so writes both on the library's own line


class Log(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)

    def test_only_the_lines_the_log_gained_from_the_position(self):
        p = self.d / "xestrata-image.log"
        p.write_text(LD_SO + "\n", encoding="utf-8")                    # an earlier start's
        at = device_libs.log_position(p)
        self.assertEqual(at, p.stat().st_size)
        self.assertIn("same folder", device_libs.hint_of_log(p))        # the whole log
        self.assertEqual(device_libs.hint_of_log(p, at), "")            # nothing of this start's
        with open(p, "a", encoding="utf-8") as f:
            f.write("the image engine did not start: the image engine ended (exit code 127)\n")
        self.assertEqual(device_libs.hint_of_log(p, at), "")            # the daemon's line alone
        with open(p, "a", encoding="utf-8") as f:
            f.write(LD_SO + "\n")
        self.assertIn("same folder", device_libs.hint_of_log(p, at))

    def test_a_log_that_is_not_there(self):
        self.assertEqual(device_libs.log_position(self.d / "missing.log"), 0)
        self.assertEqual(device_libs.hint_of_log(self.d / "missing.log"), "")


if __name__ == "__main__":
    unittest.main()
