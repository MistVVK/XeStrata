# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/test_model_card_sampling.py - a request that sends no sampling gets the model card's, not greedy (mock engine).

Qwen's "Best Practices": thinking mode temperature 1.0 / top_p 0.95 / top_k 20, non-thinking 0.7 / 0.8 / 20 with
presence_penalty 1.5.  The request's own fields win, then the Chat settings shared with apps, then the config's
`sampling` block, then the card; temperature 0 asked for is still greedy.

    python -m unittest serve.test_model_card_sampling -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, StrataEngine, asks_greedy,  # noqa: E402
                          auto_base_sampling, custom_gguf_base_temp, effective_sampling_mode,
                          model_card_sampling, serve)

ROOT = Path(__file__).resolve().parents[1]


class Recording(MockEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class ModelCardSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = Recording(cls.tok, "<think>\nhm\n</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.model_arch = "qwen4exp"
        self.svc.sampling_defaults = {}
        self.svc.shared = {}
        self.svc.config_effort = None

    def tearDown(self):
        self.svc.model_arch = None
        self.svc.mtp_greedy = False
        self.svc.sampling_mode = "card"
        self.svc.custom_base_temp = None

    def keys(self, **body):
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **body}
        self.engine.sampling = {}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        return StrataEngine.sampling_keys(self.engine.sampling)

    def test_tables(self):
        self.assertEqual(model_card_sampling("qwen4exp", True), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(model_card_sampling("qwen4exp", False),
                         {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
        self.assertEqual(model_card_sampling("qwen35moe", True)["presence_penalty"], 1.5)
        self.assertEqual(model_card_sampling("suzume", False),
                         {"temperature": 0.55, "top_p": 0.9, "repetition_penalty": 1.18, "no_repeat_ngram_size": 3})
        self.assertEqual(model_card_sampling("suzume", False, greedy=True), {"temperature": 0.55, "top_p": 0.9})
        self.assertEqual(model_card_sampling(None, True), {})
        self.assertEqual(model_card_sampling("unknown", False), {})

    def test_suzume_no_repeat_ngram_keys(self):
        self.svc.model_arch = "suzume"
        k = self.keys()
        self.assertIn("temperature=0.55", k)
        self.assertIn("top_p=0.9", k)
        self.assertIn("penalty_repeat=1.18", k)
        self.assertIn("no_repeat_ngram_size=3", k)
        k_greedy = self.keys(temperature=0)
        self.assertNotIn("no_repeat_ngram_size", k_greedy)
        self.assertNotIn("penalty_repeat", k_greedy)

    def test_mtp_greedy_opt_in(self):
        # "mtp_greedy": true (upstream d353539037, opt-in here): a request naming no sampling stays greedy; one that
        # names any keeps the card for the rest, as without it
        self.svc.mtp_greedy = True
        self.assertNotIn("temperature=1.0", self.keys())
        k = self.keys(top_p=0.9)
        self.assertIn("temperature=1.0", k)
        self.assertIn("top_p=0.9", k)
        self.svc.sampling_defaults = {"temperature": 0.6}
        self.assertIn("temperature=0.6", self.keys())

    def test_thinking_default(self):
        k = self.keys()
        self.assertIn("temperature=1.0", k)
        self.assertIn("top_p=0.95", k)
        self.assertIn("top_k=20", k)
        self.assertNotIn("penalty_present", k)

    def test_non_thinking_default(self):
        k = self.keys(reasoning_effort="none")
        self.assertIn("temperature=0.7", k)
        self.assertIn("top_p=0.8", k)
        self.assertIn("penalty_present=1.5", k)

    def test_request_wins_and_zero_is_greedy(self):
        k = self.keys(temperature=0)
        self.assertNotIn("temperature", k)
        self.assertIn("top_k=20", k)
        k = self.keys(temperature=0.3, top_p=0.5)
        self.assertIn("temperature=0.3", k)
        self.assertIn("top_p=0.5", k)

    def test_config_block_and_shared_settings_win_over_the_card(self):
        self.svc.sampling_defaults = {"temperature": 0.6, "top_k": 40}
        k = self.keys()
        self.assertIn("temperature=0.6", k)
        self.assertIn("top_k=40", k)
        self.assertIn("top_p=0.95", k)
        self.svc.shared = {"temperature": 0.2}
        self.assertIn("temperature=0.2", self.keys())
        self.svc.sampling_defaults = {"temperature": 0}
        self.svc.shared = {}
        self.assertNotIn("temperature", self.keys())     # a config that asks for greedy gets it

    def test_no_family_no_defaults(self):
        self.svc.model_arch = None
        self.assertEqual(self.keys(), "")


class GreedyCard(ModelCardSampling):
    """台帳 0791（upstream d7ce708baf、issue #69）: temperature 0 ではカードの penalty を落とす。"""

    def test_greedy_gets_no_card_penalty(self):
        k = self.keys(temperature=0, reasoning_effort="none")
        self.assertNotIn("penalty_present", k)
        self.svc.model_arch = "qwen35moe"
        self.assertNotIn("penalty_present", self.keys(temperature=0))
        self.assertNotIn("penalty_present", self.keys(temperature=0, reasoning_effort="none"))
        self.assertIn("penalty_present=1.2", self.keys(temperature=0, presence_penalty=1.2))
        self.assertIn("penalty_present=1.5", self.keys(temperature=0.3))
        self.svc.sampling_defaults = {"temperature": 0}
        self.assertNotIn("penalty_present", self.keys())
        self.assertIn("penalty_present=1.5", self.keys(temperature=0.7))
        self.svc.sampling_defaults = {}
        self.svc.shared = {"temperature": 0}
        self.assertNotIn("penalty_present", self.keys())

    def test_asks_greedy(self):
        self.assertTrue(asks_greedy({"temperature": 0}))
        self.assertTrue(asks_greedy({}, {"temperature": 0.0}))
        self.assertFalse(asks_greedy({"temperature": 0.5}, {"temperature": 0}))
        self.assertFalse(asks_greedy({"temperature": None}, {}))
        self.assertFalse(asks_greedy())
        self.assertEqual(model_card_sampling("qwen35moe", True, greedy=True),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

    def test_non_thinking_template_prepares_without_thinking(self):
        tpl = ChatTemplate(source="{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}assistant:")
        self.assertEqual(tpl.thinking, {"levels": [], "default": None})
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, ["plain answer"]), tok, tpl)
        _, thinking, _ = svc.prepare([{"role": "user", "content": "hi"}], None, {}, max_new=16)
        self.assertFalse(thinking)


class PhaseSpecialTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>",
        "<|end_message|>", "<|content_model_end_sampling|>",
    ]


class PhaseAndEdtAutoSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = PhaseSpecialTokenizer()
        cls.engine = Recording(cls.tok, "<think>\nhm\n</think>\n\nok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/test_chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.model_arch = "qwen4exp"
        self.svc.sampling_mode = "auto"
        self.svc.custom_base_temp = None
        self.svc.sampling_defaults = {}
        self.svc.shared = {}
        self.svc.mtp_greedy = False

    def keys(self, **body):
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, **body}
        self.engine.sampling = {}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        return StrataEngine.sampling_keys(self.engine.sampling)

    def test_auto_qwen4exp_emits_phase_and_edt_keys(self):
        k = self.keys()
        self.assertIn("temperature=0.6", k)
        self.assertIn("think_temperature=0.9", k)
        self.assertIn("tool_temperature=0.25", k)
        self.assertIn("top_k=64", k)
        self.assertIn("min_p=0.05", k)
        self.assertNotIn(" top_p=", k)
        self.assertIn("edt=1", k)
        self.assertIn("edt_min=0.3", k)
        self.assertIn("edt_max=0.8", k)
        self.assertIn("phase_think_ids=", k)
        self.assertIn("phase_ans_ids=", k)
        self.assertIn("phase_tool_ids=", k)
        self.assertIn("phase_end_ids=", k)

    def test_auto_qwen35moe_scopes_presence_penalty_to_thinking(self):
        self.svc.model_arch = "qwen35moe"
        k = self.keys()
        self.assertNotIn(" penalty_present=", k)
        self.assertIn("think_penalty_present=1.5", k)
        self.assertIn("penalty_last_n=64", k)

    def test_auto_preserves_suzume_and_llmjp_and_mtp_greedy(self):
        self.svc.model_arch = "suzume"
        ks = self.keys()
        self.assertIn("penalty_repeat=1.18", ks)
        self.assertIn("no_repeat_ngram_size=3", ks)
        self.assertIn("edt=1", ks)
        self.svc.model_arch = None
        self.assertEqual(self.keys(), "")
        self.assertIsNone(custom_gguf_base_temp({"model_name": "llm-jp-4-8b", "gguf": "/tmp/x.gguf"}))
        self.assertEqual(custom_gguf_base_temp({"model_name": "my-custom-7b", "gguf": "/tmp/x.gguf"}), 1.0)
        self.svc.model_arch = "qwen35moe"
        self.svc.mtp_greedy = True
        self.assertEqual(self.keys(), "")

    def test_explicit_scalar_temperature_fixes_all_phases(self):
        k = self.keys(temperature=0.7)
        self.assertIn("temperature=0.7", k)
        self.assertNotIn("edt=1", k)
        self.assertNotIn("think_temperature=", k)
        self.assertNotIn("tool_temperature=", k)
        # Request scalar temperature still wins when lower layers carry auto / thinking_temperature
        self.svc.shared = {"sampling_mode": "auto", "thinking_temperature": 0.9}
        k_override = self.keys(temperature=0.2)
        self.assertIn("temperature=0.2", k_override)
        self.assertNotIn("edt=1", k_override)
        self.assertNotIn("think_temperature=", k_override)
        self.assertNotIn("tool_temperature=", k_override)
        # Custom scalar temperature + custom thinking_temperature keeps both without leaking EDT
        self.svc.shared = {}
        k_custom_pair = self.keys(temperature=0.5, thinking_temperature=0.85, top_p=0.9, top_k=20)
        self.assertIn("temperature=0.5", k_custom_pair)
        self.assertIn("think_temperature=0.85", k_custom_pair)
        self.assertNotIn("edt=1", k_custom_pair)
        self.assertNotIn("tool_temperature=", k_custom_pair)
        self.assertEqual(self.keys(temperature=0), "")

    def test_inkling_phase_ids_omit_shared_end_message(self):
        ids = self.svc._phase_token_ids(None, inkling=True)
        end_msg_id = self.tok.encode("<|end_message|>", parse_special=True)[0]
        end_smp_id = self.tok.encode("<|content_model_end_sampling|>", parse_special=True)[0]
        self.assertIn(end_smp_id, ids.get("phase_end_ids", []))
        self.assertNotIn(end_msg_id, ids.get("phase_end_ids", []))

    def test_effective_sampling_mode_precedence(self):
        self.assertEqual(effective_sampling_mode({}, {}), "auto")
        self.assertEqual(effective_sampling_mode({}, {"sampling_mode": "card"}), "card")
        self.assertEqual(effective_sampling_mode({"sampling_mode": "greedy"}, {"sampling_mode": "card"}), "greedy")
        self.assertEqual(auto_base_sampling("ornith", True)["thinking_temperature"], 0.54)


if __name__ == "__main__":
    unittest.main()
