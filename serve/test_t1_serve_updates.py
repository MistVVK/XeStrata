# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Unit tests for v0.2.20..v0.2.23 serve updates (Inkling dialect, slot routing, hardening, api_keys)."""

import os
import threading
import time
import unittest
from unittest import mock

from serve import frontend, inkling_dialect, inkling_kind, server


class InklingDialectAndSamplingTests(unittest.TestCase):
    def test_effort_of_levels_and_default(self):
        self.assertEqual(inkling_dialect.effort_of({}), ("low", 0.2))
        self.assertEqual(inkling_dialect.effort_of({"enable_thinking": False}), ("none", 0.0))
        self.assertEqual(inkling_dialect.effort_of({"reasoning_effort": "high"}), ("high", 0.9))
        self.assertEqual(inkling_dialect.effort_of({"reasoning_effort": "medium"}), ("medium", 0.7))

    def test_prepare_messages_and_finish_prompt(self):
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "name": "f", "content": "ok"},
        ]
        prep = inkling_dialect.prepare_messages(msgs, has_tools=True, thinking=False)
        self.assertEqual(prep[1]["reasoning_content"], inkling_dialect._EMPTY_THINK_MARK)
        finished = inkling_dialect.finish_prompt(
            f"<|message_thought|>{inkling_dialect._EMPTY_THINK_MARK}<|message_model|>ok"
        )
        self.assertNotIn(inkling_dialect._EMPTY_THINK_MARK, finished)

    def test_model_card_sampling_inkling(self):
        self.assertEqual(server.card_family({"model_name": "inkling-2-mini"}), "inkling2_loop")
        s_think = server.model_card_sampling("inkling2_loop", True)
        self.assertEqual(s_think, {"temperature": 1.0})
        self.assertEqual(server.model_card_sampling("inkling2_loop", False), {"temperature": 1.0})

    def test_inkling_reader_channels(self):
        parser = frontend.OutputParser(thinking=False)
        reader = inkling_kind.Reader(parser)
        evs = reader.feed(
            f"{inkling_dialect.MSG_MODEL}{inkling_dialect.CONTENT_THINK}thinking...{inkling_dialect.END_MSG}"
            f"{inkling_dialect.MSG_MODEL}{inkling_dialect.CONTENT_TEXT}hello{inkling_dialect.END_MSG}"
        ) + reader.finish()
        self.assertTrue(any(e.kind == "reasoning" and "thinking" in e.text for e in evs))
        self.assertTrue(any(e.kind == "content" and "hello" in e.text for e in evs))

    def test_inkling_kind_keeps_dspark(self):
        self.assertEqual(inkling_kind.drafting_info([], {"drafting": "dspark"}).get("drafting"), "dspark")
        self.assertEqual(inkling_kind.drafting_info([], {"drafting": "dflash2"}).get("drafting"), "dflash2")

    def test_inkling_parallel_cap_at_16(self):
        self.assertEqual(inkling_kind.MAX_PARALLEL, 16)
        args_16 = inkling_kind.engine_args({"arch": inkling_kind.ARCH, "parallel": 16, "args": []}, announce=False)
        self.assertIn("--slots", args_16)
        self.assertEqual(args_16[args_16.index("--slots") + 1], "16")
        args_32 = inkling_kind.engine_args({"arch": inkling_kind.ARCH, "parallel": 32, "args": []}, announce=False)
        self.assertIn("--slots", args_32)
        self.assertEqual(args_32[args_32.index("--slots") + 1], "16")


class InklingSlotRoutingTests(unittest.TestCase):
    def _make_engine(self, batch: int = 2, drafting: str = "dspark"):
        eng = object.__new__(server.StrataEngine)
        eng.batch = batch
        eng.slot_order = list(range(batch))
        eng.slot_group = [0] * batch
        eng.slot_groups = 1
        eng.slot_gs = 0
        eng.slot_busy = [False] * batch
        eng.slot_held = [[] for _ in range(batch)]
        eng.slot_prompt = [[] for _ in range(batch)]
        eng.slot_used = [0.0] * batch
        eng.slot_key = [None] * batch
        eng.slot_cv = threading.Condition()
        eng.inkling_engine = True
        eng.info = {"drafting": drafting, "ckpt_key": "1"}
        return eng

    def test_drafter_in_slot_zero_accepts_dspark_and_dflash2(self):
        self.assertTrue(self._make_engine(drafting="dspark").drafter_in_slot_zero())
        self.assertTrue(self._make_engine(drafting="dflash2").drafter_in_slot_zero())
        self.assertFalse(self._make_engine(drafting="none").drafter_in_slot_zero())

    def test_side_request_avoids_evicting_long_slot0_chat(self):
        eng = self._make_engine(batch=2)
        long_chat = list(range(100, 100 + eng.SIDE_REQUEST_MIN + 100))
        eng.slot_held[0] = long_chat
        eng.slot_prompt[0] = long_chat[:eng.SIDE_REQUEST_MIN]
        eng.slot_used[0] = time.time()
        short_side = [999, 998, 997]
        self.assertEqual(eng._inkling_route(short_side), 1)
        self.assertEqual(eng.pick_slot(short_side), 1)
        follow_up = long_chat[:eng.SIDE_REQUEST_MIN - 1] + [7777, 7778]
        self.assertEqual(eng._inkling_route(follow_up), 0)

    def test_patience_waits_for_busy_own_slot(self):
        eng = self._make_engine(batch=2)
        eng.slot_busy[0] = True
        eng.slot_prompt[0] = [1, 2, 3, 4]
        self.assertIsNone(eng.pick_slot([1, 2, 3, 4, 5, 6], patience_until=time.monotonic() + 10.0))
        self.assertEqual(eng.pick_slot([1, 2, 3, 4, 5, 6], patience_until=time.monotonic() - 1.0), 1)

    def test_keep_ckpt_key_emits_ckpt0(self):
        keys = server.StrataEngine.sampling_keys({server.KEEP_CKPT_KEY: True})
        self.assertIn(" ckpt=0", keys)


class ServeHardeningTests(unittest.TestCase):
    def test_matched_key_and_key_limits(self):
        self.assertEqual(server.matched_key("k2", ["k1", "k2"]), "k2")
        self.assertIsNone(server.matched_key("nope", ["k1", "k2"]))
        pols = server.api_key_limits_of({
            "k1": {"name": "alpha", "max_concurrent": 1},
            "k2": {"name": "beta", "max_concurrent": 1, "reserved_capacity": 1},
        }, slots=2)
        kl = server.KeyLimits(pols, lambda: 2)
        kl.acquire("k1")
        snap = kl.snapshot()
        self.assertEqual(snap["slots"], 2)
        self.assertEqual(snap["keys"][0]["inflight"], 1)
        self.assertEqual(snap["unlisted"]["max"], 1)
        with self.assertRaises(server.QueueWaitExpired):
            kl.acquire("k1", deadline=time.monotonic() + 0.05)
        kl.release("k1")

    def test_crash_loop_skips_missing_process_and_trips_at_three(self):
        svc = object.__new__(server.Service)
        eng = mock.MagicMock()
        eng.proc = None
        svc.engine = eng
        svc._note_crash_loop(None)
        self.assertEqual(len(svc.__dict__.get("_crash_times", [])), 0)

        for pid in (101, 102):
            eng.proc = mock.MagicMock(pid=pid)
            svc._note_crash_loop(-11)
        eng.proc = mock.MagicMock(pid=103)
        eng.last_err = "boom"
        eng.log_path = None
        with self.assertRaises(server.EngineDied) as ctx:
            svc._note_crash_loop(-11)
        self.assertIn("stopped 3 times", str(ctx.exception))

    def test_death_note_crash_not_blamed_on_ram(self):
        eng = object.__new__(server.StrataEngine)
        eng.silent_note = ""
        eng.log_path = None
        eng.last_err = ""
        eng.proc = mock.MagicMock()
        eng.proc.poll.return_value = 0xC0000005
        with mock.patch.object(server, "engine_crashed", return_value=True), \
             mock.patch.object(server, "engine_exit_words", return_value="access violation"):
            note = eng.death_note()
        self.assertIn("not a lack of memory", note)

    def test_inkling_keep_chats_env(self):
        with mock.patch.dict(os.environ, {"XESTRATA_INKLING_KEEP_CHATS": "0"}):
            self.assertFalse(server.StrataEngine.inkling_keep_chats())
        with mock.patch.dict(os.environ, {"XESTRATA_INKLING_KEEP_CHATS": "1"}):
            self.assertTrue(server.StrataEngine.inkling_keep_chats())


if __name__ == "__main__":
    unittest.main()
