# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for setup.py's table of options (OPTIONS): every option is one of the command line's, and setup's question
for it offers what --describe offers.  No GPU, no downloads, no prompts.

    python -m unittest tools.test_setup_options
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


def parser() -> argparse.ArgumentParser:
    """The command line as setup's main() makes it: its parser, kept from main() before anything is parsed."""
    made: list = []

    def keep(self, *args, **kwargs):
        made.append(self)
        raise SystemExit(0)

    with mock.patch.object(argparse.ArgumentParser, "parse_args", keep), \
            mock.patch.object(setup, "wsl_version", return_value=0), mock.patch.object(sys, "argv", ["setup.py"]):
        try:
            setup.main()
        except SystemExit:
            pass
    return made[0]


class Options(unittest.TestCase):
    def test_every_option_is_on_the_command_line(self):
        actions = {a.option_strings[0]: a for a in parser()._actions if a.option_strings}
        self.assertNotIn("context", {o["name"] for o in setup.OPTIONS})
        self.assertIn("--context", actions)
        for o in setup.OPTIONS:
            if o["kind"] == "password":               # given in the environment, never on a command line
                self.assertTrue(o.get("env"), o["name"])
                continue
            name = "--" + o["name"]
            self.assertIn(name, actions)
            a = actions[name]
            self.assertEqual(o["help"], a.help, name)
            free = "choices" in o.get("cli", {}) and o["cli"]["choices"] is None    # any value (--host's addresses)
            if o["kind"] == "choice" and not o.get("gpu_choices") and not o.get("path_choice") and not free:
                for v, _ in o["choices"]:
                    if v:
                        self.assertIn(v, a.choices, f"{name} {v}")
            if o["kind"] == "flag":
                self.assertEqual(o.get("values"), list(a.choices) if a.choices else None, name)

    def test_the_questions_offer_what_describe_offers(self):
        with mock.patch.object(setup, "load_settings", return_value={}), mock.patch.object(setup, "_qimage") as qi:
            qi.return_value.SAM3_LICENSE = "a license"
            described = {o["name"]: o for o in setup.options_described()}
            for o in setup.OPTIONS:
                if not o.get("question"):
                    continue
                with mock.patch.object(setup, "ask", side_effect=lambda q, choices, default, yes: default) as ask:
                    got = setup.ask_option(o["name"], True)
                offered = ask.call_args.args[2]
                if o["kind"] == "flag":
                    values = o.get("values") or [True, False]
                    self.assertEqual(values[0 if described[o["name"]]["default"] else 1], got, o["name"])
                else:
                    self.assertEqual(described[o["name"]]["default"], offered, o["name"])
                    self.assertIn(offered, ask.call_args.args[1], o["name"])

    def test_the_ranges_are_checked(self):
        self.assertIsNone(setup.option_problem("port", 8095))
        self.assertEqual("--port takes a port number, 1 to 65535", setup.option_problem("port", 70000))
        self.assertIsNone(setup.option_problem("layer-split", "16,32"))
        self.assertIsNotNone(setup.option_problem("layer-split", "16;32"))

    def test_parse_context_arg_supports_auto_and_positive_ints(self):
        self.assertEqual(setup._parse_context_arg("auto"), 0)
        self.assertEqual(setup._parse_context_arg(" AUTO "), 0)
        self.assertEqual(setup._parse_context_arg("8192"), 8192)
        self.assertEqual(setup._parse_context_arg("262144"), 262144)
        for bad in ("0", "-1", "-4096", "abc", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(argparse.ArgumentTypeError):
                    setup._parse_context_arg(bad)

    def test_choices_from_config_and_text_ram_gb_accept_auto_max_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "xestrata-qwen3.8-flash-next-iq3_s.json"
            p.write_text(json.dumps({
                "model_name": "qwen3.8-flash-next-iq3_s",
                "family": "qwen",
                "args": ["--pack", "/tmp/p", "--max-context", "auto"],
                "port": 8095,
            }), encoding="utf-8")
            ch = setup.choices_from_config(p)
            self.assertEqual(ch["context"], 0)
        gb = setup.text_ram_gb(["--kv-resident", "32768", "--max-context", "auto"], 64.0, "IQ3_S")
        self.assertGreater(gb, 0.0)

    def test_describe_prepends_zero_context_on_gpu_only(self):
        fake_gpu = [{"index": 0, "name": "Test GPU", "vendor": "intel", "vram_gb": 32.0,
                     "integrated": False, "pci": "0000:03:00.0"}]
        with mock.patch.object(setup, "gpus", return_value=fake_gpu), \
                mock.patch.object(setup, "gpu_problem", return_value=None), \
                mock.patch.object(setup, "usable_ram_gb", return_value=64.0), \
                mock.patch.object(setup, "ram_gb", return_value=64.0), \
                mock.patch.object(setup, "installed_configs", return_value=[]), \
                mock.patch.object(setup, "image_descriptions", return_value=[]), \
                mock.patch.object(setup, "load_settings", return_value={}), \
                mock.patch.object(setup.telemetry, "hags", return_value=None):
            with mock.patch.object(setup, "ARGS", argparse.Namespace(device="gpu", data_dir=None, custom=None)):
                gpu_desc = setup.describe()
            for fam in gpu_desc["families"]:
                if fam["image_only"]:
                    self.assertEqual(fam["contexts"], [])
                else:
                    self.assertEqual(fam["contexts"][0], 0, fam["id"])
                    for m in fam["models"]:
                        self.assertEqual(m["context"], 0, f"{fam['id']}/{m['id']}")

            with mock.patch.object(setup, "ARGS", argparse.Namespace(device="cpu", data_dir=None, custom=None)):
                cpu_desc = setup.describe()
            for fam in cpu_desc["families"]:
                if not fam["image_only"]:
                    self.assertNotIn(0, fam["contexts"], fam["id"])
                    for m in fam["models"]:
                        self.assertGreater(m["context"], 0, f"{fam['id']}/{m['id']}")


if __name__ == "__main__":
    unittest.main()
