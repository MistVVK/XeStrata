# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""linux_nvidia_libs checks the exact soname major versions for cuDNN (9), CUDA runtime (12 or 13) and cuBLAS.

    python -m unittest tools.test_setup_nvidia_libs
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class LinuxNvidiaLibs(unittest.TestCase):
    def _run(self, data: Path, names: list[str], ldcache: str = "") -> tuple[list[str], list[str]]:
        warns: list[str] = []
        says: list[str] = []
        with (mock.patch.object(setup, "WIN", False),
              mock.patch.object(setup, "ldconfig_print", return_value=ldcache),
              mock.patch.object(setup, "warn", warns.append),
              mock.patch.object(setup, "say", says.append)):
            setup.linux_nvidia_libs({"nvidia"}, data, names)
        return warns, says

    def test_cudnn8_does_not_satisfy_cudnn9(self):
        with tempfile.TemporaryDirectory() as d:
            warns, says = self._run(
                Path(d),
                ["nvidia-cudnn-cu13", "nvidia-cuda-runtime==13.*"],
                ldcache="\tlibcudnn.so.8 (libc6,x86-64) => /usr/lib/libcudnn.so.8\n"
                        "\tlibcudart.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.13\n",
            )
            self.assertEqual(len(warns), 1)
            self.assertIn("cuDNN", warns[0])
            self.assertTrue(any("nvidia-cudnn-cu13" in s for s in says))

    def test_missing_cudart13_still_warns_when_cudnn9_present(self):
        with tempfile.TemporaryDirectory() as d:
            warns, says = self._run(
                Path(d),
                ["nvidia-cudnn-cu13", "nvidia-cuda-runtime==13.*"],
                ldcache="\tlibcudnn.so.9 (libc6,x86-64) => /usr/lib/libcudnn.so.9\n"
                        "\tlibcudart.so.12 (libc6,x86-64) => /usr/lib/libcudart.so.12\n",
            )
            self.assertEqual(len(warns), 1)
            self.assertIn("CUDA runtime", warns[0])
            self.assertTrue(any("nvidia-cuda-runtime==13.*" in s for s in says))

    def test_cudnn9_and_cudart13_in_nvidia_libs_dir_silent(self):
        with tempfile.TemporaryDirectory() as d:
            nv = Path(d) / "nvidia-libs" / "nvidia"
            (nv / "cudnn" / "lib").mkdir(parents=True)
            (nv / "cu13" / "lib").mkdir(parents=True)
            (nv / "cudnn" / "lib" / "libcudnn.so.9").write_bytes(b"")
            (nv / "cu13" / "lib" / "libcudart.so.13").write_bytes(b"")
            warns, says = self._run(Path(d), ["nvidia-cudnn-cu13", "nvidia-cuda-runtime==13.*"])
            self.assertEqual(warns, [])
            self.assertEqual(says, [])

    def test_cuda12_requires_cudart12_not_cudart13(self):
        with tempfile.TemporaryDirectory() as d:
            warns, _ = self._run(
                Path(d),
                ["nvidia-cudnn-cu12", "nvidia-cuda-runtime-cu12"],
                ldcache="\tlibcudnn.so.9 (libc6,x86-64) => /usr/lib/libcudnn.so.9\n"
                        "\tlibcudart.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.13\n",
            )
            self.assertEqual(len(warns), 1)
            self.assertIn("CUDA runtime", warns[0])

    def test_fedora_cublas13_checked(self):
        with tempfile.TemporaryDirectory() as d:
            warns, _ = self._run(
                Path(d),
                ["nvidia-cudnn-cu13", "nvidia-cuda-runtime==13.*", "nvidia-cublas==13.*"],
                ldcache="\tlibcudnn.so.9 (libc6,x86-64) => /usr/lib/libcudnn.so.9\n"
                        "\tlibcudart.so.13 (libc6,x86-64) => /usr/local/cuda/lib64/libcudart.so.13\n"
                        "\tlibcublas.so.12 (libc6,x86-64) => /usr/lib/libcublas.so.12\n",
            )
            self.assertEqual(len(warns), 1)
            self.assertIn("cuBLAS", warns[0])


if __name__ == "__main__":
    unittest.main()
