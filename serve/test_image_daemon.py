# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""An image engine that ends before READY says who else holds the GPU's VRAM: the daemon's line in the engine's log,
and the server's ImageJobFailed (records/2026-11-26-laptop-serve-fix §3.4).

    python -m unittest serve.test_image_daemon
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import image_daemon, images  # noqa: E402

CFG = {"exe": "/tools/xestrata-image", "diffusion_model": "/models/dit.gguf", "vae": "/models/vae.gguf"}
NOTE = "; another engine holds the GPU's VRAM: image 1640 MiB (pid 10444)"


def ended(code=None) -> SimpleNamespace:
    """A process whose lines have ended (the engine's stdout closed) and whose exit code is `code` yet."""
    return SimpleNamespace(stdout=io.StringIO("xestrata plain: a dense model\n"), poll=lambda: code,
                           wait=lambda timeout=None: 0, terminate=lambda: None, kill=lambda: None)


class DaemonStart(unittest.TestCase):
    def test_an_engine_that_ends_before_ready_says_who_holds_the_vram(self):
        d = image_daemon.Daemon(["xestrata-image"], 1800, io.StringIO(), gpu_key="gpu0")
        with mock.patch.object(image_daemon.line_process, "popen", return_value=ended(1)), \
                mock.patch.object(image_daemon.vram_ledger, "other_holders", return_value=NOTE):
            with self.assertRaises(RuntimeError) as cm:
                d.start()
        self.assertIn("the image engine ended (exit code 1)", str(cm.exception))
        self.assertIn(NOTE, str(cm.exception))

    def test_without_a_gpu_key_the_ledger_is_not_read(self):
        d = image_daemon.Daemon(["xestrata-image"], 1800, io.StringIO())
        with mock.patch.object(image_daemon.line_process, "popen", return_value=ended(1)), \
                mock.patch.object(image_daemon.vram_ledger, "other_holders") as holders:
            with self.assertRaises(RuntimeError) as cm:
                d.start()
        holders.assert_not_called()
        self.assertEqual(str(cm.exception), "the image engine ended (exit code 1)")


class EngineStart(unittest.TestCase):
    def test_a_daemon_that_ends_before_ready_says_who_holds_the_vram(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = Path(tmp.name) / "xestrata-image.log"
        addr = str(Path(tmp.name) / "image.port")
        eng = images.ImageEngine(CFG, {"XESTRATA_GPU_PCI": "0000:01:00.0"}, log, lambda text: None)
        with mock.patch.object(images, "daemon_address", return_value=addr), \
                mock.patch.object(eng, "_connect", return_value=False), \
                mock.patch.object(eng, "_spawn", return_value=ended(1)), \
                mock.patch.object(images.vram_ledger, "other_holders", return_value=NOTE) as holders:
            with self.assertRaises(images.ImageJobFailed) as cm:
                eng.start()
        self.assertIn(f"the image engine did not start{NOTE}; its log: {log}", str(cm.exception))
        holders.assert_called_once()


if __name__ == "__main__":
    unittest.main()
