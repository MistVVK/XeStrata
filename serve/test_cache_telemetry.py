# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for serve/cache_telemetry.py and Prometheus cache-inspector metrics."""
import unittest
from types import SimpleNamespace

from serve import cache_telemetry, prometheus


class CacheTelemetryTests(unittest.TestCase):
    def test_classify_hit_partial_and_miss_reasons(self):
        # Empty (first request)
        r0 = cache_telemetry.classify_cache_outcome([1, 2, 3, 4], 0)
        self.assertEqual(r0, {"status": "miss", "matched": 0, "miss_pos": 0, "miss_reason": "empty"})

        # Disabled
        r_dis = cache_telemetry.classify_cache_outcome([1, 2, 3, 4], 0, prev_ids=[1, 2, 3], prompt_cache_enabled=False)
        self.assertEqual(r_dis["miss_reason"], "disabled")

        # Full hit (reused >= len - 1)
        r_hit = cache_telemetry.classify_cache_outcome([1, 2, 3, 4], 3, prev_ids=[1, 2, 3])
        self.assertEqual(r_hit, {"status": "hit", "matched": 3, "miss_pos": 3, "miss_reason": "none"})

        # Partial hit with token mismatch
        r_part = cache_telemetry.classify_cache_outcome([1, 2, 9, 10], 2, prev_ids=[1, 2, 3, 4])
        self.assertEqual(r_part, {"status": "partial", "matched": 2, "miss_pos": 2, "miss_reason": "token_mismatch"})

        # Image mismatch
        r_img = cache_telemetry.classify_cache_outcome(
            [1, 2, 3, 4], 1, prev_ids=[1, 2, 3, 4], image_keys=("imgB",), prev_image_keys=("imgA",))
        self.assertEqual(r_img["miss_reason"], "image_mismatch")

        # Shorter than cached
        r_short = cache_telemetry.classify_cache_outcome([1, 2, 3], 0, prev_ids=[1, 2, 3, 4, 5])
        self.assertEqual(r_short["miss_reason"], "prompt_shorter_than_cached")

        # Evicted or reset (long common prefix >= 16 but reused=0)
        base = list(range(32))
        r_ev = cache_telemetry.classify_cache_outcome(base + [99], 0, prev_ids=base + [88])
        self.assertEqual(r_ev["miss_reason"], "evicted_or_reset")

    def test_headers_inspector_and_prometheus(self):
        insp = cache_telemetry.CacheInspector()
        hit = cache_telemetry.classify_cache_outcome([1, 2, 3], 2, prev_ids=[1, 2])
        miss = cache_telemetry.classify_cache_outcome([9, 8, 7], 0, prev_ids=[1, 2])
        insp.record(hit)
        insp.record(miss)
        hdrs = cache_telemetry.cache_headers(miss)
        self.assertEqual(hdrs["X-Xe-Cache-Status"], "miss")
        self.assertEqual(hdrs["X-Xe-Cache-Matched"], "0")
        self.assertEqual(hdrs["X-Xe-Cache-Miss-Pos"], "0")
        self.assertEqual(hdrs["X-Xe-Cache-Miss-Reason"], "token_mismatch")

        snap = insp.snapshot()
        self.assertEqual(snap["status"]["hit"], 1)
        self.assertEqual(snap["status"]["miss"], 1)
        self.assertEqual(snap["miss_reasons"]["token_mismatch"], 1)

        lat = prometheus.Latencies().snapshot()
        text = prometheus.render({"engine": {"model": "test"}, "cache_inspector": snap}, lat)
        self.assertIn('strata:cache_status_total{model_name="test",status="hit"} 1', text)
        self.assertIn('strata:cache_miss_reason_total{model_name="test",reason="token_mismatch"} 1', text)

    def test_think_close_token_id(self):
        tok = SimpleNamespace(special_tokens={"</think>": 151668, "</ernie:think>": 42}, tokens=[""] * 200000)
        self.assertEqual(cache_telemetry.think_close_token_id(tok, None, SimpleNamespace()), 151668)
        self.assertEqual(cache_telemetry.think_close_token_id(tok, None, SimpleNamespace(ernie5_5=True)), 42)
        self.assertIsNone(cache_telemetry.think_close_token_id(tok, None, SimpleNamespace(harmony=True)))
        self.assertIsNone(cache_telemetry.think_close_token_id(tok, None, SimpleNamespace(), inkling=True))


if __name__ == "__main__":
    unittest.main()
