# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for opt-in BETA API-entry context compression (serve/context_compress.py).

    python -m unittest serve.test_context_compress -v
"""
from __future__ import annotations

import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from serve import context_compress  # noqa: E402
from serve import prometheus as prom  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


def _make_build_log(total_lines: int = 160, error_line: int = 80) -> str:
    lines = []
    for i in range(total_lines):
        if i == error_line:
            lines.append("error[E0425]: cannot find value `missing_symbol` in this scope")
        else:
            lines.append(f"[{i + 1}/{total_lines}] Compiling module_{i}.cpp -> module_{i}.o")
    return "\n".join(lines)


def _make_git_diff(changed_lines: int = 140) -> str:
    lines = [
        "diff --git a/src/example.py b/src/example.py",
        "index 1111111..2222222 100644",
        "--- a/src/example.py",
        "+++ b/src/example.py",
        f"@@ -1,{changed_lines} +1,{changed_lines} @@",
    ]
    for i in range(changed_lines):
        lines.append(f"-old_line_{i} = {i}")
        lines.append(f"+new_line_{i} = {i + 1}")
    return "\n".join(lines)


class ContextCompressUnitTests(unittest.TestCase):
    def test_parse_and_setting_precedence(self):
        self.assertIsNone(context_compress.parse(None))
        self.assertIsNone(context_compress.parse(""))
        self.assertEqual(context_compress.parse(False), "off")
        self.assertEqual(context_compress.parse(True), {"mode": "tool"})
        self.assertEqual(context_compress.parse("OFF"), "off")
        self.assertEqual(context_compress.parse("auto"), {"mode": "auto"})
        self.assertEqual(context_compress.parse({"mode": "AUTO"}), {"mode": "auto"})
        self.assertEqual(context_compress.parse("lossless"), {"mode": "lossless"})
        self.assertEqual(context_compress.parse("Tool"), {"mode": "tool"})
        self.assertEqual(context_compress.parse({"mode": "lossless"}), {"mode": "lossless"})
        self.assertEqual(context_compress.parse({"mode": "off"}), "off")
        with self.assertRaises(ValueError):
            context_compress.parse("aggressive")
        with self.assertRaises(ValueError):
            context_compress.parse({"mode": "tool", "extra": 1})

        # Env overrides config; fallback to config when env empty
        self.assertEqual(
            context_compress.setting({"context_compress": "lossless"}, {"XESTRATA_CONTEXT_COMPRESS": "tool"}),
            {"mode": "tool"},
        )
        self.assertEqual(
            context_compress.setting({"context_compress": "lossless"}, {"XESTRATA_CONTEXT_COMPRESS": ""}),
            {"mode": "lossless"},
        )
        self.assertEqual(context_compress.name({"mode": "lossless"}), "lossless")
        self.assertEqual(context_compress.name("off"), "off")
        self.assertEqual(context_compress.name(None), "off")

    def test_lossless_ansi_cr_repeats_and_json(self):
        # ANSI + \r progress overwrite + repeated lines
        lines = ["\x1b[32mok\x1b[0m\r10%\r100% done"] * 12
        lines.extend(["", "", "", "", "tail line " + ("x" * 600)])
        raw = "\n".join(lines)
        out = context_compress.compress_text(raw, "lossless")
        self.assertNotIn("\x1b", out)
        self.assertNotIn("10%", out)
        self.assertIn("100% done", out)
        self.assertIn("[... repeated 11 more times]", out)
        self.assertNotIn("\n\n\n", out)
        self.assertLess(len(out), len(raw))

        # Uniform JSON array -> TSV compaction
        items = [{"id": i, "name": f"pkg_{i}", "status": "installed", "arch": "x86_64"} for i in range(25)]
        raw_json = json.dumps(items, indent=2)
        out_json = context_compress.compress_text(raw_json, "lossless")
        self.assertTrue(out_json.startswith("[25 items: id\tname\tstatus\tarch]\n"), out_json[:120])
        self.assertLess(len(out_json), len(raw_json) // 2)

        # Nested JSON -> minification
        nested = json.dumps({"records": [{"k": i, "tags": ["a", "b", "c"]} for i in range(25)]}, indent=4)
        out_nested = context_compress.compress_text(nested, "lossless")
        self.assertNotIn("\n", out_nested)
        self.assertLess(len(out_nested), len(nested))

        # Inflation guard keeps short or non-compressible text verbatim
        short = "hello world " * 45
        self.assertEqual(context_compress.compress_text(short, "lossless"), short)

    def test_tool_mode_transforms_and_error_protection(self):
        # Build log preserves head, tail, and middle error + context
        log = _make_build_log(160, error_line=80)
        comp_log = context_compress.compress_text(log, "tool", "bash")
        self.assertIn("error[E0425]: cannot find value", comp_log)
        self.assertIn("lines omitted (context_compress BETA)", comp_log)
        self.assertIn("[1/160]", comp_log)
        self.assertIn("[160/160]", comp_log)
        self.assertLess(len(comp_log), len(log))

        # Short error outputs (<= 12000 chars), including mainplane non-zero exit lines, stay verbatim
        short_err_big = "error: failed step\n" + "\n".join(
            f"[{i}/170] Compiling very_long_filename_module_{i:03d}.cpp" for i in range(170)
        )
        self.assertGreater(len(short_err_big), 4000)
        self.assertLessEqual(len(short_err_big), 12000)
        self.assertEqual(context_compress.compress_text(short_err_big, "tool", "bash"), short_err_big)

        exit_err = "exit 2\n" + "\n".join(
            f"[{i}/120] Compiling mainplane_worker_module_{i:03d}.cpp" for i in range(120)
        )
        self.assertGreater(len(exit_err), 4000)
        self.assertLessEqual(len(exit_err), 12000)
        self.assertEqual(context_compress.compress_text(exit_err, "tool", "run"), exit_err)

        # Git diff trimming
        diff = _make_git_diff(140)
        comp_diff = context_compress.compress_text(diff, "tool", "git")
        self.assertIn("diff --git a/src/example.py b/src/example.py", comp_diff)
        self.assertIn("diff lines omitted (+140/-140) (context_compress BETA)", comp_diff)
        self.assertLess(len(comp_diff), len(diff))

        # Grep grouping
        grep_lines = [f"src/mod_{i // 20}.py:{i + 1}:matched_symbol_usage_line_{i} = True" for i in range(80)]
        grep_raw = "\n".join(grep_lines)
        comp_grep = context_compress.compress_text(grep_raw, "tool", "ripgrep")
        self.assertIn("## src/mod_0.py", comp_grep)
        self.assertIn("more matches in src/mod_0.py", comp_grep)
        self.assertLess(len(comp_grep), len(grep_raw))

        # HTML text extraction
        html = (
            "<!DOCTYPE html><html><head><style>.x{color:red}</style>"
            "<script>var huge='" + ("a" * 4500) + "';</script></head>"
            "<body><h1>Documentation</h1><p>Useful paragraph " + ("word " * 120) + "</p></body></html>"
        )
        comp_html = context_compress.compress_text(html, "tool", "fetch")
        self.assertTrue(comp_html.startswith("[HTML text extracted (context_compress BETA)]\n"))
        self.assertIn("Documentation", comp_html)
        self.assertNotIn("color:red", comp_html)
        self.assertNotIn("var huge", comp_html)
        self.assertLess(len(comp_html), len(html))

        # Long plain text fallback
        plain = "\n".join(
            f"Paragraph {i}: ordinary narrative line without special format markers." for i in range(220)
        )
        comp_plain = context_compress.compress_text(plain, "tool", "fetch")
        self.assertIn("chars omitted (context_compress BETA)", comp_plain)
        self.assertLess(len(comp_plain), len(plain))

    def test_excluded_tools_untouched_in_both_modes(self):
        payload = "\n".join(f"\x1b[31m{i}: same line\x1b[0m" for i in range(80))
        excluded = (
            "Read", "read_file", "Edit", "Write", "patch", "apply_patch", "multiedit",
            "skill", "artifact_read", "read_mcp_resource", "lsp", "todowrite",
            "board", "team", "copy", "session.read", "mcp__fs__read_file", "worker__patch",
        )
        for tool in excluded:
            for mode in ("lossless", "tool"):
                self.assertEqual(context_compress.compress_text(payload, mode, tool), payload, tool)

    def test_prefix_stability_across_turns_and_fail_open(self):
        log1 = _make_build_log(160, error_line=80)
        log2 = _make_build_log(140, error_line=70)
        turn2 = [
            {"role": "user", "content": "build"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"_call_id": "c1", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log1, "_call_id": "c1"},
        ]
        turn3 = turn2 + [
            {"role": "assistant", "content": "next", "tool_calls": [
                {"_call_id": "c2", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log2, "_call_id": "c2"},
        ]
        out2, st2 = context_compress.compress_messages(turn2, {"mode": "tool"})
        out3, st3 = context_compress.compress_messages(turn3, {"mode": "tool"})
        self.assertEqual(out2[2]["content"], out3[2]["content"])
        self.assertGreater(st2["chars_before"] - st2["chars_after"], 0)
        self.assertEqual(st3["compressed"], 2)
        # Original dicts were not mutated
        self.assertEqual(turn2[2]["content"], log1)

        # Prompt tokens share exact prefix between turn2 and turn3
        tpl = ChatTemplate(ROOT / "serve/test_chat_template.jinja")
        tok = ByteTokenizer()
        ids2 = tok.encode(tpl.render(out2, add_generation_prompt=False))
        ids3 = tok.encode(tpl.render(out3, add_generation_prompt=False))
        self.assertEqual(ids3[:len(ids2)], ids2)

        # Fail-open on internal exception
        with mock.patch.object(context_compress, "compress_text", side_effect=RuntimeError("boom")):
            bad_out, bad_st = context_compress.compress_messages(turn2, {"mode": "tool"})
        self.assertIs(bad_out, turn2)
        self.assertTrue(bad_st.get("error"))

    def test_auto_monotonic_watermark_preserves_prefix_across_turns(self):
        tok = ByteTokenizer()

        def count_fn(s: str) -> int:
            return len(tok.encode(s))

        log1 = _make_build_log(80, error_line=40)    # ~4.8k bytes (< 75% of 8000 = 6000)
        log2 = _make_build_log(120, error_line=60)   # crosses 6000 watermark
        log3 = _make_build_log(120, error_line=55)   # subsequent turn past watermark

        turn1 = [
            {"role": "user", "content": "step 1"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"_call_id": "c1", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log1, "_call_id": "c1"},
        ]
        out1, st1 = context_compress.compress_messages(
            turn1, {"mode": "auto"}, max_context=8000, count_tokens=count_fn
        )
        self.assertEqual(st1["compressed"], 0)
        self.assertEqual(out1[2]["content"], log1)

        turn2 = turn1 + [
            {"role": "assistant", "content": "step 2", "tool_calls": [
                {"_call_id": "c2", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log2, "_call_id": "c2"},
        ]
        out2, st2 = context_compress.compress_messages(
            turn2, {"mode": "auto"}, max_context=8000, count_tokens=count_fn
        )
        # Early turn (0..75%) stays verbatim; turn crossing 75% is compressed with "tool"
        self.assertEqual(out2[2]["content"], log1)
        self.assertIn("lines omitted (context_compress BETA)", out2[4]["content"])
        self.assertEqual(st2["compressed"], 1)

        turn3 = turn2 + [
            {"role": "assistant", "content": "step 3", "tool_calls": [
                {"_call_id": "c3", "function": {"name": "bash", "arguments": {}}}]},
            {"role": "tool", "content": log3, "_call_id": "c3"},
        ]
        out3, st3 = context_compress.compress_messages(
            turn3, {"mode": "auto"}, max_context=8000, count_tokens=count_fn
        )
        self.assertEqual(st3["compressed"], 2)
        self.assertEqual(out3[:len(out2)], out2)

        tpl = ChatTemplate(ROOT / "serve/test_chat_template.jinja")
        ids1 = tok.encode(tpl.render(out1, add_generation_prompt=False))
        ids2 = tok.encode(tpl.render(out2, add_generation_prompt=False))
        ids3 = tok.encode(tpl.render(out3, add_generation_prompt=False))
        self.assertEqual(ids2[:len(ids1)], ids1)
        self.assertEqual(ids3[:len(ids2)], ids2)


class ContextCompressHttpTests(unittest.TestCase):
    tok: ByteTokenizer
    engine: MockEngine
    svc: Service
    httpd: Any
    port: int

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "ok", max_context=32768)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.context_compress = None
        self.svc.shared = {}
        self.svc.context_compress_counts = {"requests": 0, "compressed": 0, "chars_saved": 0, "errors": 0}

    def _req(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            hdrs = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body)
                hdrs.setdefault("Content-Type", "application/json")
            c.request(method, path, payload, hdrs)
            r = c.getresponse()
            raw = r.read()
            ctype = r.getheader("Content-Type") or ""
            return r.status, ctype, json.loads(raw) if "json" in ctype else raw.decode("utf-8", "replace")
        finally:
            c.close()

    def test_chat_completions_anthropic_count_tokens_and_responses(self):
        log = _make_build_log(160, error_line=80)
        read_payload = _make_build_log(160, error_line=80)

        openai_body = {
            "model": "mock",
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {}}},
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": log},
                {"role": "tool", "tool_call_id": "c2", "content": read_payload},
            ],
        }
        seen_msgs: list = []
        orig_encode = self.svc.encode_prompt

        def capture(messages, tools, kwargs, store=True, forced=False):
            seen_msgs.append(messages)
            return orig_encode(messages, tools, kwargs, store=store, forced=forced)

        with mock.patch.object(self.svc, "encode_prompt", side_effect=capture):
            # Default off leaves everything intact
            st, _, _ = self._req("POST", "/v1/chat/completions", openai_body)
            self.assertEqual(st, 200)
            self.assertEqual(seen_msgs[-1][2]["content"], log)

            # Header activates tool mode; read_file stays verbatim
            st, _, _ = self._req("POST", "/v1/chat/completions", openai_body,
                                 {"X-XeStrata-Context-Compress": "tool"})
            self.assertEqual(st, 200)
            self.assertIn("lines omitted (context_compress BETA)", seen_msgs[-1][2]["content"])
            self.assertEqual(seen_msgs[-1][3]["content"], read_payload)

            # Body "off" overrides server default & header
            self.svc.context_compress = {"mode": "tool"}
            st, _, _ = self._req("POST", "/v1/chat/completions", {**openai_body, "context_compress": "off"},
                                 {"X-XeStrata-Context-Compress": "tool"})
            self.assertEqual(st, 200)
            self.assertEqual(seen_msgs[-1][2]["content"], log)

            # Anthropic /v1/messages & /v1/messages/count_tokens
            self.svc.context_compress = None
            anth_body = {
                "model": "mock",
                "max_tokens": 32,
                "messages": [
                    {"role": "user", "content": "run"},
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "bash", "input": {}},
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": log},
                    ]},
                ],
            }
            st0, _, cnt0 = self._req("POST", "/v1/messages/count_tokens", anth_body)
            st1, _, cnt1 = self._req("POST", "/v1/messages/count_tokens", {**anth_body, "context_compress": "tool"})
            self.assertEqual((st0, st1), (200, 200))
            self.assertLess(cnt1["input_tokens"], cnt0["input_tokens"])

            st2, _, _ = self._req("POST", "/v1/messages", anth_body, {"X-XeStrata-Context-Compress": "tool"})
            self.assertEqual(st2, 200)
            self.assertIn("lines omitted (context_compress BETA)", seen_msgs[-1][2]["content"])

            # Responses API /v1/responses
            resp_body = {
                "model": "mock",
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "run"}]},
                    {"type": "function_call", "call_id": "fc_1", "name": "bash", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "fc_1", "output": log},
                ],
            }
            st3, _, _ = self._req("POST", "/v1/responses", resp_body, {"X-XeStrata-Context-Compress": "tool"})
            self.assertEqual(st3, 200)
            self.assertIn("lines omitted (context_compress BETA)", seen_msgs[-1][2]["content"])

        # /props, /metrics, Prometheus, and /settings precedence
        st, _, props = self._req("GET", "/props")
        self.assertEqual(st, 200)
        self.assertEqual(props["context_compress"], "off")

        st, _, _ = self._req("POST", "/settings", {"defaults": {"context_compress": "lossless"}})
        self.assertEqual(st, 200)
        st, _, props = self._req("GET", "/props")
        self.assertEqual(props["context_compress"], "lossless")

        st, _, metrics = self._req("GET", "/metrics")
        self.assertEqual(st, 200)
        self.assertIn("context_compress", metrics)
        self.assertEqual(metrics["context_compress"]["requests"], 3)
        self.assertEqual(metrics["context_compress"]["compressed"], 3)
        self.assertGreater(metrics["context_compress"]["chars_saved"], 0)
        st_p, _, prom_text = self._req("GET", "/metrics?format=prometheus")
        self.assertEqual(st_p, 200)
        self.assertRegex(prom_text, r"strata:context_compress_requests_total\{[^}]*\}\s+3\b")
        self.assertRegex(prom_text, r"strata:context_compress_compressed_total\{[^}]*\}\s+3\b")
        rendered = prom.render(metrics, prom.Latencies().snapshot())
        self.assertRegex(rendered, r"strata:context_compress_chars_saved_total\{[^}]*\}\s+\d+\b")

    def test_invalid_values_return_400(self):
        for path, body in (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "context_compress": "bad"}),
            ("/v1/messages", {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}],
                              "context_compress": "bad"}),
            ("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}],
                                           "context_compress": "bad"}),
            ("/v1/responses", {"input": "hi", "context_compress": "bad"}),
        ):
            st, _, _ = self._req("POST", path, body)
            self.assertEqual(st, 400, path)

        st, _, _ = self._req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            {"X-XeStrata-Context-Compress": "bad"},
        )
        self.assertEqual(st, 400)


class ContextCompressSetupTests(unittest.TestCase):
    def test_setup_asks_and_saves_setting(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            with mock.patch.object(setup, "settings_path", return_value=path):
                self.assertEqual(setup.option_default("context-compress"), "off")

                args = mock.Mock(
                    context_compress=None, update=False, bench=False, bench_verbose=False,
                    bench_original_compat=None, calibrate=False, yes=False, setup=False,
                )
                with mock.patch.object(setup.sys.stdin, "isatty", return_value=True), \
                        mock.patch.object(setup, "ask_option", return_value="tool") as ask:
                    setup.context_compress_setup(args)
                ask.assert_called_once_with("context-compress", False)
                self.assertEqual(setup.load_settings().get("context_compress"), "tool")
                self.assertEqual(setup.option_default("context-compress"), "tool")

                # Already set without --setup does not prompt again
                with mock.patch.object(setup.sys.stdin, "isatty", return_value=True), \
                        mock.patch.object(setup, "ask_option") as ask2:
                    setup.context_compress_setup(args)
                ask2.assert_not_called()

                # With --setup it prompts again
                args.setup = True
                with mock.patch.object(setup.sys.stdin, "isatty", return_value=True), \
                        mock.patch.object(setup, "ask_option", return_value="lossless") as ask3:
                    setup.context_compress_setup(args)
                ask3.assert_called_once_with("context-compress", False)
                self.assertEqual(setup.load_settings().get("context_compress"), "lossless")


if __name__ == "__main__":
    unittest.main()
