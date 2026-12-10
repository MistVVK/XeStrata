# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for in-engine Dynamic Vision Loan (serve/server.py EngineVision) and setup.py dynamic config.

    python -m unittest serve.test_vision_dynamic
"""
import contextlib
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import serve.server as server  # noqa: E402
import setup as setup_mod  # noqa: E402


# Minimal valid 1x1 RGB PNG so Vision.normalize passes without Pillow or external fixtures.
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeEngine:
    def __init__(self, *, dynamic: bool = True, media_cache: bool = True, fail_msg: str | None = None):
        self.proc = object()
        self.info = {
            "vision_dynamic": "1" if dynamic else "0",
            "media_cache": "1" if media_cache else "0",
        }
        self.fail_msg = fail_msg
        self.calls: list[tuple[int, bool, int, int]] = []
        self._seq = 0

    def encode_images(self, jobs, *, register=False, max_tokens=0, min_tokens=0, timeout=None):
        self.calls.append((len(jobs), register, max_tokens, min_tokens))
        if self.fail_msg is not None:
            raise ValueError(self.fail_msg)
        out = []
        for _, dst in jobs:
            self._seq += 1
            Path(dst).write_bytes(b"SVE1" + b"\x00" * 16)
            suffix = f" media=1-{self._seq}" if register else ""
            out.append(f"OK 16 4 4 2560{suffix}")
        return out


class DynamicVisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.procs: list[subprocess.Popen] = []
        self.addCleanup(self._stop_procs)

    def _stop_procs(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                p.wait(timeout=10)

    def _cpu_script(self) -> str:
        script = self.dir / "cpu_reader.py"
        script.write_text(
            "#!/usr/bin/env python3\n"
            + textwrap.dedent("""
                import sys
                from pathlib import Path
                print("READY 2560", flush=True)
                for line in sys.stdin:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if parts[0] == "ENC" and len(parts) == 3:
                        Path(parts[2]).write_bytes(b"SVE1" + b"\\x00" * 16)
                        print("OK 12 3 4 2560", flush=True)
                    elif parts[0] == "ENCB" and len(parts) == 5:
                        Path(parts[4]).write_bytes(b"SVE1" + b"\\x00" * 16)
                        print("OK 12 3 4 2560", flush=True)
                    elif parts[0] == "QUIT":
                        break
            """),
            encoding="utf-8",
        )
        script.chmod(0o755)
        return str(script)

    def _make_vision(self) -> server.EngineVision:
        cpu = self._cpu_script()
        cfg = {
            "mode": "dynamic",
            "exe": cpu,
            "mmproj": str(self.dir / "mmproj.gguf"),
            "model": str(self.dir / "model.gguf"),
            "gpu": True,
            "max_tokens": 1024,
            "min_tokens": 256,
            "fallback": {"exe": cpu, "gpu": False, "max_tokens": 300},
        }
        v = server.EngineVision(cfg, env={"XESTRATA_ORPHAN_IMG_SPLICE": "0"})
        self.addCleanup(v.shutdown)
        return v

    def test_batch_encode_cache_reuse_and_manifest_handles(self):
        v = self._make_vision()
        eng = FakeEngine()
        v.attach(eng)
        res1 = v.encode_all([TINY_PNG])
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0][1], 16)
        self.assertEqual(len(eng.calls), 1)
        self.assertTrue(eng.calls[0][1])
        handles = v.manifest_handles([res1[0][0]])
        self.assertEqual(handles, ["1-1"])

        # Repeat request reuses cached embedding and handle without invoking encode_images again.
        res2 = v.encode_all([TINY_PNG])
        self.assertEqual(res2, res1)
        self.assertEqual(len(eng.calls), 1)

        # Invalidation and engine process epoch change drop stale handles.
        v.invalidate_handles(["1-1"])
        self.assertIsNone(v.manifest_handles([res1[0][0]]))
        eng.proc = object()
        self.assertIsNone(v.manifest_handles([res1[0][0]]))

    def test_no_room_falls_back_to_cpu_sidecar(self):
        v = self._make_vision()
        eng = FakeEngine(fail_msg="no_room: cannot borrow enough VRAM")
        v.attach(eng)

        def keep_popen(what, args, **kw):
            kw.pop("role", None)
            p = subprocess.Popen(args, **kw)
            self.procs.append(p)
            return p

        with mock.patch.object(server, "popen", keep_popen):
            res = v.encode_all([TINY_PNG])
        self.assertTrue(v.on_cpu)
        self.assertEqual(res[0][1], 12)
        self.assertIn("no_room", v.fallback_why or "")
        v.close()

    def test_setup_dynamic_config_and_budget(self):
        self.assertEqual(setup_mod.VISION["dynamic"]["reserve_mib"], 0)
        budget = setup_mod.resolve_vision_budget("high", None, "dynamic", 131072, self.dir / "none.json")
        self.assertEqual(budget["max_tokens"], 4096)
        cfg = setup_mod.build_vision_config(
            self.dir, self.dir / "mm.gguf", self.dir / "m.gguf", "dynamic", {"pci": "0000:03:00.0"}, budget
        )
        self.assertEqual(cfg["mode"], "dynamic")
        self.assertTrue(cfg["gpu"])
        self.assertFalse(cfg["fallback"]["gpu"])
        self.assertEqual(server.vision_label(cfg), "the dynamic GPU encoder")
        self.assertFalse(server.vision_elastic_on({"vision": cfg, "args": []}))


if __name__ == "__main__":
    unittest.main()
