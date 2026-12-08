# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for tools/lint/repo_rules.py and tools/release_notes_check.py.

    python -m unittest tools.test_repo_rules
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import release_notes_check  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("repo_rules", ROOT / "tools/lint/repo_rules.py")
assert _SPEC and _SPEC.loader
repo_rules = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(repo_rules)


class RepoRulesTests(unittest.TestCase):
    def test_current_repository_passes_all_rules(self) -> None:
        self.assertEqual(repo_rules.run_all(ROOT), [])

    def test_igc_gep_catches_probe_and_passes_real_kernels(self) -> None:
        self.assertEqual(repo_rules.check_igc_gep(ROOT, ["src/kernels/igc_gep_probe.cpp"], include_probes=False), [])
        hits = repo_rules.check_igc_gep(ROOT, ["src/kernels/igc_gep_probe.cpp"], include_probes=True)
        self.assertTrue(any("xt[N]" in h for h in hits), hits)

    def test_option_scope_detects_missing_and_overlapping_options(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            (r / "src/program").mkdir(parents=True)
            (r / "include/strata/program").mkdir(parents=True)
            (r / "src/program/generate.cpp").write_text(
                'if (a == "--shared" || a == "--only-q38" || a == "--leaked") {}'
            )
            (r / "src/program/plain_generate.cpp").write_text('if (a == "--shared") {}')
            (r / "include/strata/program/shared_options.hpp").write_text('if (a == "--also-shared") {}')
            (r / "src/program/option_scope.cpp").write_text(
                'const char* const kQwen38Only[] = {"--only-q38", "--also-shared", "--dead-flag"};'
            )
            errs = repo_rules.check_option_scope(r)
            self.assertEqual(len(errs), 3, errs)
            self.assertTrue(any("--leaked" in e for e in errs))
            self.assertTrue(any("--also-shared" in e for e in errs))
            self.assertTrue(any("--dead-flag" in e for e in errs))

    def test_env_hardware_platform_hygiene_and_docs_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            for sub in ("src/core", "include/strata/program", "serve", "docs"):
                (r / sub).mkdir(parents=True)
            (r / "src/core/bad.cpp").write_text(
                '#ifdef WIN32\n#endif\n'
                'void f() {\n'
                '  auto e = std::getenv("XESTRATA_FOO");\n'
                '  setenv("XESTRATA_FOO", "1", 1);\n'
                '  if (dev_name == "RTX 4070") {}\n'
                '}\n'
            )
            (r / "include/strata/program/bad.hpp").write_text(
                'inline void g() { _putenv_s("XESTRATA_PREFILL_AUTO_MAX", "0"); }\n'
            )
            (r / "serve/bad.py").write_text('import os\nx = os.environ.get("XESTRATA_BAR")\n# hy3 model\n')
            (r / "docs/FOO.ja.md").write_text("# 見出し\n\n## 節A\n\n未検証の記述\n")
            long_prose = "- " + ("word " * 32).strip()
            long_table = "| " + ("cell | " * 30)
            (r / "docs/FOO.md").write_text(f"# Title\n\n{long_prose}\n\n{long_table}\n")
            files = [
                "src/core/bad.cpp",
                "include/strata/program/bad.hpp",
                "serve/bad.py",
                "docs/FOO.ja.md",
                "docs/FOO.md",
            ]

            env_errs = repo_rules.check_env_access(r, files)
            self.assertEqual(len(env_errs), 4, env_errs)
            self.assertEqual(sum("setenv/_putenv_s" in e for e in env_errs), 2, env_errs)
            self.assertEqual(len(repo_rules.check_hardware_independence(r, files)), 1)
            self.assertTrue(any("_WIN32" in e for e in repo_rules.check_platform_and_cmake(r, files)))
            self.assertTrue(any("hy3" in e for e in repo_rules.check_repo_hygiene(r, files)))
            doc_errs = repo_rules.check_docs_parity(r, files, diff_files={"docs/FOO.ja.md"})
            self.assertTrue(any("heading structure mismatch" in e for e in doc_errs), doc_errs)
            self.assertTrue(any("same commit" in e for e in doc_errs), doc_errs)
            self.assertTrue(any("unverified" in e for e in doc_errs), doc_errs)
            self.assertEqual(sum("wrap English Markdown prose" in e for e in doc_errs), 1, doc_errs)

    def test_release_notes_skeleton_and_validator(self) -> None:
        prelim = release_notes_check.skeleton("0.2.24-1", "preliminary")
        self.assertEqual(release_notes_check.validate(prelim, "preliminary"), [])
        bad = prelim + "\nsudo apt install libze-intel-gpu1 unverified\n"
        errs = release_notes_check.validate(bad, "preliminary")
        self.assertTrue(any("libze-intel-gpu1" in e for e in errs), errs)
        self.assertTrue(any("unverified" in e for e in errs), errs)
        final = release_notes_check.skeleton("0.2.24-1", "final")
        self.assertEqual(release_notes_check.validate(final, "final"), [])


if __name__ == "__main__":
    unittest.main()
