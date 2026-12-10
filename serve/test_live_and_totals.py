# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for /v1/answer_now, --thinking-max-codeblocks, /tokenize, /detokenize,
session affinity headers, /props capabilities, and atomic lifetime totals persistence.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server, totals as totals_api  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "serve/test_chat_template.jinja"


class _PausedThinkEngine(server.MockEngine):
    """Pauses mid-thinking on pass 1 so a test can call POST /v1/answer_now deterministically."""

    def __init__(self, tok):
        super().__init__(tok, "long thought</think>\n\nfallback", max_context=8192)
        self.gate = threading.Event()
        self.in_thinking = threading.Event()
        self.calls = 0
        self.seen_sampling: list[dict] = []

    def reset_run(self) -> None:
        self.calls = 0
        self.gate.clear()
        self.in_thinking.clear()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        call_no = self.calls
        self.seen_sampling.append(dict(sampling or {}))
        if call_no == 1:
            toks = self.tok.encode("thinking token one two three four five six seven eight", parse_special=True)
            emitted = 0
            try:
                for i, t in enumerate(toks):
                    if i == 5:
                        self.in_thinking.set()
                        self.gate.wait(5.0)
                    if cancel.is_set():
                        break
                    emitted += 1
                    yield t
            finally:
                self.last = {"prompt_ms": 12.0, "decode_ms": 20.0, "generated": emitted, "reused": 0, "finish": "stop"}
        else:
            toks = self.tok.encode("Concise answer after wrap-up.", parse_special=True)
            try:
                for t in toks:
                    yield t
            finally:
                self.last = {
                    "prompt_ms": 3.5, "decode_ms": 15.0, "generated": len(toks), "reused": len(ids), "finish": "stop",
                }


class AnswerNowAndSessionApi(unittest.TestCase):
    tok: server.ByteTokenizer
    engine: _PausedThinkEngine
    svc: server.Service
    httpd: server.ThreadingHTTPServer
    base: str

    @classmethod
    def setUpClass(cls):
        cls.tok = server.ByteTokenizer()
        cls.engine = _PausedThinkEngine(cls.tok)
        cls.svc = server.Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE))
        cls.svc.answer_room = False
        cls.httpd = server.serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _post(self, path: str, body: dict, headers: dict | None = None) -> tuple[int, dict, dict]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, dict(r.headers), json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, dict(e.headers), json.loads(e.read())

    def test_props_reports_xestrata_capabilities(self):
        with urllib.request.urlopen(self.base + "/props", timeout=10) as r:
            props = json.loads(r.read())
        caps = props.get("xestrata", {}).get("capabilities", [])
        for name in ("answer_now", "documents", "tokenize", "logprobs"):
            self.assertIn(name, caps)

    def test_answer_now_by_client_id_and_session_header_and_refusals(self):
        st, _, err = self._post("/v1/answer_now", {})
        self.assertEqual((st, err["error"]["code"]), (400, "no_target"))
        st, _, err = self._post("/v1/answer_now", {"request_id": "missing-id"})
        self.assertEqual((st, err["error"]["code"]), (404, "unknown_request"))
        st, _, err = self._post("/v1/answer_now", {"session_id": "missing-session"})
        self.assertEqual((st, err["error"]["code"]), (404, "unknown_session"))

        # 1) Chat Completions targeted by x-client-request-id, verifying wrap_up_ms separation
        self.engine.reset_run()
        self.engine.seen_sampling.clear()
        box: dict = {}

        def run_chat():
            box["res"] = self._post(
                "/v1/chat/completions",
                {"model": "m", "max_tokens": 200, "messages": [{"role": "user", "content": "hi"}]},
                headers={"x-client-request-id": "cli-req-1", "x-claude-code-session-id": "cc-sess-1"},
            )

        t = threading.Thread(target=run_chat)
        t.start()
        self.assertTrue(self.engine.in_thinking.wait(5.0))
        st, _, reply = self._post("/v1/answer_now", {"request_id": "cli-req-1"})
        self.assertEqual((st, reply["object"], reply["state"]), (200, "answer_now", "thinking"))
        self.engine.gate.set()
        t.join(5.0)
        st, hdrs, body = box["res"]
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Request-Id"), body["id"])
        self.assertEqual(body["id"], reply["request_id"])
        self.assertIn("Concise answer", body["choices"][0]["message"]["content"])
        self.assertEqual(body["timings"]["prompt_ms"], 12.0)
        self.assertEqual(body["timings"]["wrap_up_ms"], 3.5)
        self.assertEqual(self.engine.seen_sampling[0].get("prompt_cache_key"), "cc-sess-1")

        # Late call after finish -> 409 finished
        st, _, err = self._post("/v1/answer_now", {"request_id": "cli-req-1"})
        self.assertEqual((st, err["error"]["code"], err["error"]["state"]), (409, "not_thinking", "finished"))

        # 2) Anthropic Messages targeted by generic session header
        self.engine.reset_run()
        box.clear()

        def run_msg():
            box["res"] = self._post(
                "/v1/messages",
                {"model": "m", "max_tokens": 200, "thinking": {"type": "adaptive"},
                 "messages": [{"role": "user", "content": "hi"}]},
                headers={"x-session-affinity": "aff-sess-2"},
            )

        t = threading.Thread(target=run_msg)
        t.start()
        self.assertTrue(self.engine.in_thinking.wait(5.0))
        st, _, reply2 = self._post("/v1/answer_now", {}, headers={"x-session-affinity": "aff-sess-2"})
        self.assertEqual((st, reply2["state"]), (200, "thinking"))
        self.engine.gate.set()
        t.join(5.0)
        st, hdrs, body = box["res"]
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Request-Id"), body["id"])
        self.assertTrue(any("Concise answer" in b.get("text", "") for b in body["content"] if b["type"] == "text"))

    def test_tokenize_and_detokenize_routes(self):
        st, _, b = self._post("/tokenize", {"content": "hi<|im_end|>", "parse_special": True})
        self.assertEqual(st, 200)
        self.assertEqual(b["tokens"], self.tok.encode("hi<|im_end|>", parse_special=True))

        st, _, b = self._post("/tokenize", {"content": "hi<|im_end|>", "parse_special": False})
        self.assertEqual(st, 200)
        self.assertEqual(b["tokens"], self.tok.encode("hi<|im_end|>", parse_special=False))

        st, _, b = self._post("/detokenize", {"tokens": self.tok.encode("hello", parse_special=True)})
        self.assertEqual((st, b["content"]), (200, "hello"))

        for path, bad in (("/tokenize", {"content": 123}), ("/tokenize", {"content": "x", "parse_special": "yes"}),
                          ("/detokenize", {"tokens": ["a"]}), ("/detokenize", {"tokens": [999999]})):
            st, _, _ = self._post(path, bad)
            self.assertEqual(st, 400, (path, bad))

    def test_thinking_max_codeblocks_wraps_up_thinking(self):
        eng = server.MockEngine(self.tok, [
            "draft 1\n```py\nx=1\n```\ndraft 2\n```py\nx=2\n```\ndraft 3\n```py\nx=3\n```\ntail",
            "Final answer after cap.",
        ], max_context=8192)
        svc = server.Service(eng, self.tok, ChatTemplate(TEMPLATE))
        svc.answer_room = False
        svc.thinking_max_codeblocks = 2
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": "code"}], None, {}, 300)
        evs = list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))
        content = "".join(x.text for k, x in evs if k == "event" and x.kind == "content")
        reasoning = "".join(x.text for k, x in evs if k == "event" and x.kind == "reasoning")
        self.assertIn("Final answer after cap.", content)
        self.assertNotIn("draft 3", reasoning)


class TotalsPersistence(unittest.TestCase):
    def test_atomic_save_reload_cost_and_reset(self):
        tok = server.ByteTokenizer()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.totals.json"
            self.assertEqual(totals_api.totals_path_of(None, str(Path(td) / "model.json")), str(path))
            self.assertIsNone(totals_api.totals_path_of("off", str(Path(td) / "model.json")))

            svc = server.Service(
                server.MockEngine(tok, "</think>\n\nok", max_context=8192), tok, ChatTemplate(TEMPLATE),
            )
            svc.cost_rates = (2.0, 10.0, 2.5, 0.5)
            svc.load_totals(str(path))
            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "hi"}], None, {}, 64)
            list(svc.run(ids, thinking, None, max_new, {}, threading.Event()))

            self.assertTrue(path.is_file())
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["requests"], 1)
            self.assertIn("cost_usd", saved)

            svc2 = server.Service(server.MockEngine(tok, "ok", max_context=8192), tok, ChatTemplate(TEMPLATE))
            svc2.load_totals(str(path))
            self.assertEqual(svc2.totals["requests"], 1)
            self.assertEqual(svc2.totals["prompt_tokens"], svc.totals["prompt_tokens"])

            prev = svc2.reset_totals()
            self.assertIsNotNone(prev)
            assert prev is not None
            self.assertTrue(Path(prev).is_file())
            self.assertEqual(svc2.totals["requests"], 0)


if __name__ == "__main__":
    unittest.main()
