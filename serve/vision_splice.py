# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded SVE sidecar for pictures that leave the hot cache or a conversation branch."""
import contextlib
import hashlib
import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile


class SpliceStore:
    def __init__(self, cache: Path, budget: int):
        self.root = cache.with_name(cache.name + ".imgs")
        self.budget = budget

    def _path(self, scope: str, stem: str) -> Path:
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.root.lstat()
        if not stat.S_ISDIR(st.st_mode) or (os.name != "nt" and (st.st_uid != os.getuid() or st.st_mode & 0o077)):
            raise OSError("image splice directory must be private")
        return self.root / f"{scope}-{stem}.sve"

    @staticmethod
    def _info(file) -> tuple[int, int]:
        hdr = file.read(20)
        if len(hdr) == 20:
            magic, n, nx, ny, dim = struct.unpack("<4s4i", hdr)
            if magic == b"SVE1" and min(n, nx, ny, dim) > 0 and nx * ny == n:
                return n, 20 + 4 * n * dim
        return 0, 0

    @staticmethod
    def _forget(path: Path) -> int:
        path.unlink(missing_ok=True)
        return 0

    def restore(self, scope: str, stem: str, out: Path) -> int:
        try:
            path = self._path(scope, stem)
            if not stat.S_ISREG(path.lstat().st_mode):
                return 0
            with path.open("rb") as f:
                n, size = self._info(f)
                if not (0 < size <= self.budget and os.fstat(f.fileno()).st_size == size + 32):
                    return self._forget(path)
                f.seek(0)
                data = f.read(size)
                if len(data) != size or hashlib.sha256(data).digest() != f.read(32):
                    return self._forget(path)
            out.write_bytes(data)  # the caller holds the hot-cache lock; publish only after the copy finishes
            with contextlib.suppress(OSError):
                os.utime(path)
            return n
        except OSError:
            return 0

    def remember(self, scope: str, src: Path, tokens: int) -> None:
        tmp = None
        try:
            path = self._path(scope, src.stem)
            if path.is_file():
                os.utime(path)
                return
            with src.open("rb") as f:
                n, size = self._info(f)
                if n != tokens or not (0 < size and size + 32 <= self.budget and src.stat().st_size == size):
                    return
                f.seek(0)
                with tempfile.NamedTemporaryFile(dir=self.root, suffix=".tmp", delete=False) as dst:
                    tmp = Path(dst.name)
                    shutil.copyfileobj(f, dst)
                    if dst.tell() != size:
                        return
                with tmp.open("rb+") as dst:
                    digest = hashlib.file_digest(dst, "sha256").digest()
                    dst.seek(0, os.SEEK_END)
                    dst.write(digest)
                tmp.replace(path)
            # Keep this sidecar independently bounded, including old reader/model revisions.
            files = [(p.lstat(), p) for p in self.root.glob("*.sve")]
            files = [(st, p) for st, p in files if stat.S_ISREG(st.st_mode)]
            total = sum(st.st_size for st, _ in files)
            for st, p in sorted(files, key=lambda pair: pair[0].st_mtime_ns):
                if total <= self.budget:
                    break
                p.unlink(missing_ok=True)
                total -= st.st_size
        except OSError:
            pass  # an optional cache; the encoded request remains usable
        finally:
            if tmp is not None:
                with contextlib.suppress(OSError):
                    tmp.unlink(missing_ok=True)
