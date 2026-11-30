# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for image detail tiers (setup.py <-> serve/server.py parity, caps, and ENCB)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import setup  # noqa: E402
from serve import frontend, responses, server  # noqa: E402


class TierTableParityTest(unittest.TestCase):
    def test_setup_and_serve_tables_match_exactly(self):
        self.assertEqual(setup.VISION_DETAIL_TIERS, server.VISION_DETAIL_TIERS)
        self.assertEqual(setup.VISION_DETAIL_TIERS["low"], {"gpu": (1024, 1024), "cpu": (300, 0)})
        self.assertEqual(setup.VISION_DETAIL_TIERS["high"], {"gpu": (4096, 1024), "cpu": (1024, 1024)})
        self.assertEqual(setup.VISION_DETAIL_TIERS["xhigh"], {"gpu": (8192, 1024), "cpu": (1024, 1024)})

    def test_vram_formula_matches_between_setup_and_serve(self):
        for mt in (0, 300, 1024, 4096, 8192):
            self.assertEqual(setup.vision_vram_mib(mt), server.vision_vram_mib(mt))
        self.assertEqual(server.vision_vram_mib(1024), 1342)
        self.assertEqual(server.vision_reader_needs_mib(1024), 1536)
        self.assertEqual(server.vision_reader_needs_mib(4096), 2432)
        self.assertEqual(server.vision_reader_needs_mib(8192), 3456)
        self.assertEqual(server.vision_elastic_mib(1024), 2048)
        self.assertEqual(server.vision_elastic_mib(4096), 2816)
        self.assertEqual(server.vision_elastic_mib(8192), 3840)


class SetupVisionDetailResolutionTest(unittest.TestCase):
    def _resolve(self, asked_detail, asked_tokens, vision, ctx, old_cfg=None):
        with tempfile.TemporaryDirectory() as td:
            earlier = Path(td) / "xestrata-test.json"
            if old_cfg is not None:
                earlier.write_text(json.dumps(old_cfg), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                return setup.resolve_vision_budget(asked_detail, asked_tokens, vision, ctx, earlier)

    def test_first_install_context_recommendation_gpu_and_cpu(self):
        # Context rule: high at ctx >= 131072 for BOTH GPU and CPU, else low
        g_hi = self._resolve("", None, "gpu", 131072)
        self.assertEqual(g_hi["detail"], "high")
        self.assertEqual((g_hi["max_tokens"], g_hi["min_tokens"]), (4096, 1024))
        self.assertEqual((g_hi["cpu_max_tokens"], g_hi["cpu_min_tokens"]), (1024, 1024))

        c_hi = self._resolve("", None, "cpu", 262144)
        self.assertEqual(c_hi["detail"], "high")
        self.assertEqual((c_hi["max_tokens"], c_hi["min_tokens"]), (1024, 1024))

        g_lo = self._resolve("", None, "gpu", 65536)
        self.assertEqual(g_lo["detail"], "low")
        self.assertEqual((g_lo["max_tokens"], g_lo["min_tokens"]), (1024, 1024))
        self.assertEqual((g_lo["cpu_max_tokens"], g_lo["cpu_min_tokens"]), (300, 0))

        c_lo = self._resolve("", None, "cpu", 32768)
        self.assertEqual(c_lo["detail"], "low")
        self.assertEqual((c_lo["max_tokens"], c_lo["min_tokens"]), (300, 0))

    def test_reinstall_without_detail_uses_context_rule(self):
        # Existing config without vision.detail and without hand-edited tokens follows the context rule
        old = {"vision": {"gpu": True, "max_tokens": 1024}}
        got = self._resolve("", None, "gpu", 262144, old_cfg=old)
        self.assertEqual(got["detail"], "high")
        self.assertEqual((got["max_tokens"], got["min_tokens"]), (4096, 1024))
        self.assertEqual((got["cpu_max_tokens"], got["cpu_min_tokens"]), (1024, 1024))

        got_lo = self._resolve("", None, "gpu", 65536, old_cfg=old)
        self.assertEqual(got_lo["detail"], "low")
        self.assertEqual((got_lo["max_tokens"], got_lo["min_tokens"]), (1024, 1024))
        self.assertEqual((got_lo["cpu_max_tokens"], got_lo["cpu_min_tokens"]), (300, 0))

        # Existing text-only config enabling vision follows the same context rule
        got2 = self._resolve("", None, "gpu", 262144, old_cfg={"args": []})
        self.assertEqual(got2["detail"], "high")

        # Saved vision.detail="low" is still preserved across re-installs
        old_saved_low = {"vision": {"gpu": True, "detail": "low", "max_tokens": 1024, "min_tokens": 1024}}
        got3 = self._resolve("", None, "gpu", 262144, old_cfg=old_saved_low)
        self.assertEqual(got3["detail"], "low")
        self.assertEqual((got3["max_tokens"], got3["min_tokens"]), (1024, 1024))
        self.assertEqual((got3["cpu_max_tokens"], got3["cpu_min_tokens"]), (300, 0))

    def test_hand_edited_max_and_min_preserved(self):
        # F2 §2.2(b): hand-edited values differing from tier table are preserved
        old = {"vision": {"gpu": True, "detail": "high", "max_tokens": 3000, "min_tokens": 512}}
        got = self._resolve("", None, "gpu", 262144, old_cfg=old)
        self.assertEqual(got["detail"], "high")
        self.assertEqual((got["max_tokens"], got["min_tokens"]), (3000, 512))

        # Hand-edited min_tokens=0 on GPU low is preserved
        old_min = {"vision": {"gpu": True, "detail": "low", "max_tokens": 1024, "min_tokens": 0}}
        got_min = self._resolve("", None, "gpu", 32768, old_cfg=old_min)
        self.assertEqual((got_min["max_tokens"], got_min["min_tokens"]), (1024, 0))

        # Legacy --vision-tokens custom value without detail is preserved on same device
        old_custom = {"vision": {"gpu": True, "max_tokens": 2048}}
        got_custom = self._resolve("", None, "gpu", 262144, old_cfg=old_custom)
        self.assertIsNone(got_custom["detail"])
        self.assertEqual(got_custom["max_tokens"], 2048)

    def test_detail_carried_across_reader_kind_switch(self):
        old = {"vision": {"gpu": True, "detail": "high", "max_tokens": 4096, "min_tokens": 1024}}
        got = self._resolve("", None, "cpu", 262144, old_cfg=old)
        self.assertEqual(got["detail"], "high")
        self.assertEqual((got["max_tokens"], got["min_tokens"]), (1024, 1024))

        # Legacy custom --vision-tokens without detail falls through to the context rule on device switch
        old_custom = {"vision": {"gpu": True, "max_tokens": 2048}}
        got2 = self._resolve("", None, "cpu", 262144, old_cfg=old_custom)
        self.assertEqual(got2["detail"], "high")
        self.assertEqual((got2["max_tokens"], got2["min_tokens"]), (1024, 1024))
        got3 = self._resolve("", None, "cpu", 65536, old_cfg=old_custom)
        self.assertEqual(got3["detail"], "low")
        self.assertEqual((got3["max_tokens"], got3["min_tokens"]), (300, 0))

    def test_explicit_vision_tokens_clears_detail_and_carry_over_does_not_restore(self):
        old = {"vision": {"gpu": True, "detail": "high", "max_tokens": 4096, "min_tokens": 1024, "elastic_mib": 3072}}
        got = self._resolve("", 2048, "gpu", 262144, old_cfg=old)
        self.assertIsNone(got["detail"])
        self.assertEqual(got["max_tokens"], 2048)
        self.assertIsNone(got["min_tokens"])

        cfg = {"vision": setup.build_vision_config(Path("/eng"), Path("/m.gguf"), Path("/t.gguf"),
                                                   "gpu", {"pci": "0000:03:00.0"}, got)}
        self.assertNotIn("detail", cfg["vision"])
        self.assertNotIn("min_tokens", cfg["vision"])
        setup.carry_over(old, cfg)
        self.assertNotIn("detail", cfg["vision"])
        self.assertNotIn("min_tokens", cfg["vision"])
        self.assertEqual(cfg["vision"]["elastic_mib"], 3072)

    def test_cli_rejects_vision_tokens_and_vision_detail_together(self):
        r = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--vision-tokens", "2048",
                            "--vision-detail", "high"], capture_output=True, text=True, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--vision-tokens and --vision-detail cannot be given together", r.stderr)

    def test_vision_detail_option_definition(self):
        opt = setup.OPTION["vision-detail"]
        self.assertEqual(opt["place"], "install")
        self.assertEqual(opt["when"], ["vision", "vision!=no"])
        self.assertEqual([v for v, _ in opt["choices"]], ["", "low", "high", "xhigh"])
        self.assertEqual(opt["default"], "")
        self.assertNotIn("auto", [v for v, _ in opt["choices"]])
        self.assertNotIn("question", opt)
        names = [o["name"] for o in setup.OPTIONS]
        self.assertEqual(names.index("vision-detail"), names.index("vision") + 1)

    def test_vram_warning_only_never_downgrades(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            setup.warn_vision_vram("gpu", 8192, "xhigh", {"vram_gb": 16.0})
        self.assertIn("kept as chosen", buf.getvalue())
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            setup.warn_vision_vram("gpu", 8192, "xhigh", {"vram_gb": 2.0})
        self.assertIn("more than this 2 GB card holds", buf2.getvalue())


class ServeVisionDetailC1Test(unittest.TestCase):
    def test_pdf_side_and_page_estimate_formula(self):
        self.assertEqual(server.pdf_page_side(300), 640)
        self.assertEqual(server.pdf_page_side(1024), 1216)
        self.assertEqual(server.pdf_page_side(4096), 2432)
        self.assertEqual(server.pdf_page_side(8192), 3424)
        self.assertEqual(server.pdf_page_side(0), 1216)
        # Check max pages at 32768 cap: low=32, high=8, xhigh=4
        self.assertEqual(32768 // server.pdf_est_page_tokens(1024, 1024), 32)
        self.assertEqual(32768 // server.pdf_est_page_tokens(4096, 1024), 8)
        self.assertEqual(32768 // server.pdf_est_page_tokens(8192, 1024), 4)

    def test_pdf_pre_render_page_check_refuses_before_pdftoppm(self):
        # 10 pages text from pdftotext, max_pages=8 -> ValueError raised before pdftoppm runs
        out_txt = b"".join(f"page {i}\f".encode() for i in range(10))
        fake_text = SimpleNamespace(returncode=0, stdout=out_txt, stderr=b"")
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd[0])
            return fake_text

        with mock.patch.object(server.subprocess, "run", side_effect=fake_run):
            with self.assertRaises(ValueError) as cm:
                server._pdf_poppler(b"%PDF-1.4", "File: doc.pdf", True, page_side=2432, max_pages=8)
        self.assertEqual(calls, ["pdftotext"])
        self.assertIn("at most 8 pages", str(cm.exception))

    def _make_vision(self, d: Path, *, max_tokens=4096, min_tokens=1024, tokens_per_img=1024, sve_bytes=b"x" * 16,
                     cache_max_bytes=512 << 20):
        v: Any = server.Vision.__new__(server.Vision)
        v.dir, v.cache, v.lock = d, {}, threading.RLock()
        v.configured_gpu, v.on_cpu = True, False
        v.gpu_max_tokens, v.gpu_min_tokens = max_tokens, min_tokens
        v.cpu_max_tokens, v.cpu_min_tokens = 1024, 1024
        v.max_tokens, v.min_tokens = max_tokens, min_tokens
        v.cache_max_bytes = cache_max_bytes
        v.cache_batches = 0
        v.dead = None
        v.load = lambda src: src
        v.normalize = staticmethod(lambda data: data)
        v.calls = []

        class Pipe:
            def __init__(self):
                self.last = ""

            def write(self, text):
                self.last = text
                v.calls.append(text.strip())

            def flush(self):
                parts = self.last.strip().split()
                (d / parts[-1]).write_bytes(sve_bytes)

        pipe = Pipe()
        v.proc = SimpleNamespace(stdin=pipe, stdout=pipe)
        v._line = lambda timeout: f"OK {tokens_per_img} 32 32 10\n"
        return v

    def test_cache_key_includes_reader_kind_and_preserves_16hex_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            v = self._make_vision(Path(td))
            img = b"sample-picture-bytes"
            import hashlib
            prefix16 = hashlib.sha256(img).hexdigest()[:16]
            p_gpu, _ = v.encode(img)
            self.assertEqual(p_gpu.stem[:16], prefix16)
            self.assertTrue(v.all_cached([img]))
            # Switch to CPU reader: must NOT hit GPU cache entry
            v.on_cpu = True
            v.max_tokens, v.min_tokens = v.cpu_max_tokens, v.cpu_min_tokens
            self.assertFalse(v.all_cached([img]))
            p_cpu, _ = v.encode(img)
            self.assertEqual(p_cpu.stem[:16], prefix16)
            self.assertNotEqual(p_gpu, p_cpu)
            self.assertEqual(len(v.calls), 2)

    def test_byte_capped_cache_eviction(self):
        with tempfile.TemporaryDirectory() as td:
            # Each .sve is 100 bytes; cap is 250 bytes -> keeps at most 2 entries
            v = self._make_vision(Path(td), sve_bytes=b"A" * 100, cache_max_bytes=250)
            p1, _ = v.encode(b"img1")
            p2, _ = v.encode(b"img2")
            p3, _ = v.encode(b"img3")
            self.assertFalse(p1.exists())
            self.assertTrue(p2.exists())
            self.assertTrue(p3.exists())
            self.assertEqual(len(v.cache), 2)

    def test_new_image_token_cap_excludes_cached_and_rolls_back_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            v = self._make_vision(Path(td), tokens_per_img=1000)
            # Turn 1: 3 images (3000 new tokens <= 3500) -> passes and stays cached
            imgs_t1 = [f"t1-{i}".encode() for i in range(3)]
            res1 = v.encode_all(imgs_t1, max_new_tokens=3500)
            self.assertEqual(len(res1), 3)
            # Turn 2: resend Turn 1 (cached = 0 new) + 3 new images (3000 new <= 3500) -> total 6000 > 3500 but PASSES!
            imgs_t2 = imgs_t1 + [f"t2-{i}".encode() for i in range(3)]
            res2 = v.encode_all(imgs_t2, max_new_tokens=3500)
            self.assertEqual(len(res2), 6)
            # Turn 3: 5 brand-new images (5000 > 3500) -> stops early at 4th image, raises ImageTokenLimitError
            calls_before = len(v.calls)
            imgs_t3 = [f"t3-{i}".encode() for i in range(5)]
            with self.assertRaises(server.ImageTokenLimitError):
                v.encode_all(imgs_t3, max_new_tokens=3500)
            # Stopped at 4th new image (4000 > 3500), never encoded the 5th
            self.assertEqual(len(v.calls) - calls_before, 4)
            # Rolled back newly added keys from rejected request so retry still fails
            with self.assertRaises(server.ImageTokenLimitError):
                v.encode_all(imgs_t3, max_new_tokens=3500)
            # Turn 1 & 2 cached entries remain untouched
            self.assertTrue(v.all_cached(imgs_t2))


class ServeVisionDetailC2Test(unittest.TestCase):
    def test_frontend_normalizes_image_detail_and_ignores_auto_or_unknown(self):
        content = [
            {"type": "text", "text": "compare"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "detail": "low"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB", "detail": "HIGH"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,CC", "detail": "xhigh"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,DD", "detail": "auto"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,EE", "detail": "ultra"}},
        ]
        got = frontend._parts_of(content)
        self.assertEqual(got[1].get("detail"), "low")
        self.assertEqual(got[2].get("detail"), "high")
        self.assertEqual(got[3].get("detail"), "xhigh")
        self.assertNotIn("detail", got[4])
        self.assertNotIn("detail", got[5])

    def test_responses_preserves_input_image_detail(self):
        req = {"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "read"},
            {"type": "input_image", "image_url": "data:image/png;base64,AA", "detail": "low"},
            {"type": "input_image", "image_url": "data:image/png;base64,BB", "detail": "auto"},
        ]}]}
        got = responses.input_messages(req)[0]["content"]
        self.assertEqual(got[1].get("detail"), "low")
        self.assertNotIn("detail", got[2])

    def test_legacy_low_detail_helper_removed(self):
        self.assertFalse(hasattr(server, "low_detail"))
        self.assertFalse(hasattr(server, "LOW_DETAIL_SIDE"))

    def test_effective_budget_is_downward_only(self):
        v = server.Vision.__new__(server.Vision)
        v.configured_gpu, v.on_cpu = True, False
        v.max_tokens, v.min_tokens = 4096, 1024
        self.assertEqual(v.effective_budget(None), (4096, 1024))
        self.assertEqual(v.effective_budget("low"), (1024, 1024))
        self.assertEqual(v.effective_budget("high"), (4096, 1024))
        self.assertEqual(v.effective_budget("xhigh"), (4096, 1024))  # clamped to startup max

        # Custom hand-edited budget (2000/0): downward-only never raises min or max
        v.max_tokens, v.min_tokens = 2000, 0
        self.assertEqual(v.effective_budget("low"), (1024, 0))
        self.assertEqual(v.effective_budget("high"), (2000, 0))

        # CPU fallback reader uses CPU table
        v.on_cpu = True
        v.cpu_max_tokens, v.cpu_min_tokens = 1024, 1024
        self.assertEqual(v.effective_budget("low"), (300, 0))
        self.assertEqual(v.effective_budget("high"), (1024, 1024))
        self.assertEqual(v.effective_budget("xhigh"), (1024, 1024))

    def test_encb_used_when_lowering_and_legacy_reader_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            v = ServeVisionDetailC1Test()._make_vision(d, max_tokens=8192, min_tokens=1024)
            img = b"same-image"
            # Default (xhigh) uses ENC
            p_def, _ = v.encode(img, detail="xhigh")
            self.assertTrue(v.calls[-1].startswith("ENC "))
            # Lowering to high or low uses ENCB with separate cache entries & same 16-hex stem prefix
            p_hi, _ = v.encode(img, detail="high")
            self.assertTrue(v.calls[-1].startswith("ENCB 4096 1024 "))
            p_lo, _ = v.encode(img, detail="low")
            self.assertTrue(v.calls[-1].startswith("ENCB 1024 1024 "))
            self.assertEqual(p_def.stem[:16], p_hi.stem[:16])
            self.assertEqual(p_def.stem[:16], p_lo.stem[:16])
            self.assertEqual(len({p_def, p_hi, p_lo}), 3)
            self.assertTrue(v.all_cached([img, img, img], ["xhigh", "high", "low"]))

            # Legacy ENC-only reader rejecting ENCB produces an explicit upgrade error
            v._line = lambda timeout: "ERR expected: ENC <image> <output>\n"
            with self.assertRaises(ValueError) as cm:
                v.encode(b"another-image", detail="low")
            self.assertIn("too old", str(cm.exception))
            self.assertIn("ENCB", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
