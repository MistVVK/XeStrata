# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/private_dir.py - the folder this user's serve processes share: the VRAM ledger's (vram_ledger.py) and the
disk watch's state (disk_watch.py).

On Linux it is `xestrata-<name>-<uid>` in the system temp folder, mode 0700, as it always was: another user can
neither enter it nor plant a file in it.  On Windows it is under the user's own state folder (places.user_dir("state")),
not the temp folder's: a folder made there at 00:48 by an elevated process kept that process's token's DACL (SYSTEM and
Administrators, no ACE for the user; mode writes no DACL) and every normal start after it got `Permission denied`
(records/2026-11-26-laptop-serve-fix, fault 3).  A folder this module makes on Windows is given this account's ACE as
it is made (icacls), so that a later normal process can write it too; one that exists but that this process cannot
write (an older XeStrata's, another program's) is repaired the same way, and where that fails the temp folder's old
path is used instead, so that a normal start is never refused for the folder alone.

The Windows part is unverified on a real machine (the record of the fix says so): only its branches are tested, with
icacls and the temp folder's fallback mocked.
"""
from __future__ import annotations

import contextlib
import os
import re
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

from serve import places

WIN = os.name == "nt"


def user() -> str:
    """This user's name in the folder's: the uid, or on Windows the user name without characters a path cannot hold."""
    return str(os.getuid()) if hasattr(os, "getuid") else re.sub(r"\W", "", os.environ.get("USERNAME", "user"))


def _account() -> str:
    """The account this process runs as, as icacls names it (`DOMAIN\\user`, or the bare name without a domain)."""
    name = os.environ.get("USERNAME") or ""
    domain = os.environ.get("USERDOMAIN") or ""
    return f"{domain}\\{name}" if name and domain else name


def _grant(path: Path) -> bool:
    """Give this process's account full control of `path` and of what is made in it below (Windows: icacls; True when
    the command said it did)."""
    who = _account()
    if not who:
        return False
    try:
        got = subprocess.run(["icacls", str(path), "/grant:r", f"{who}:(OI)(CI)F"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return got.returncode == 0


def _writable(path: Path) -> bool:
    """Whether this process can make a file in `path` and remove it (the folder's DACL as this process's token sees
    it; the folder's mode says nothing of it on Windows)."""
    probe = path / f".probe-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(probe)
        return False


def _base() -> Path:
    """Where the private folders go: the system temp folder, or on Windows the user's state folder and the folders
    above it, made first (each given this account's ACE, should an elevated process have made it)."""
    if not WIN:
        return Path(tempfile.gettempdir())
    root = places.user_dir("state")
    for p in (root.parent, root):
        if not p.exists():
            p.mkdir(exist_ok=True)
            _grant(p)
    return root


def folder(name: str, base: str | None = None) -> Path:
    """The folder `xestrata-<name>-<user>`, made if missing; `base`: the folder it is under (the tests'), else the
    platform's (_base()).  PermissionError when it is not this user's (a link, a file, another user's folder), or when
    on Windows no folder this process can write is found."""
    root = Path(base or _base()) / f"xestrata-{name}-{user()}"
    made = not root.exists()
    root.mkdir(mode=0o700, exist_ok=True)
    if WIN:
        if made:
            _grant(root)             # a folder made under an elevated token gets no ACE for the normal one
        if not _writable(root) and not (_grant(root) and _writable(root)):
            if base is not None:
                raise PermissionError(f"{root} is not a folder this user can write")
            temp = Path(tempfile.gettempdir()) / root.name    # an older XeStrata's, made before this fix
            fresh = not temp.exists()
            temp.mkdir(mode=0o700, exist_ok=True)
            if fresh:
                _grant(temp)
            if not _writable(temp):
                raise PermissionError(f"{root} is not a folder this user can write, and neither is {temp}")
            root = temp
    own = root.lstat()               # not is_dir(): a link to someone else's folder is not ours
    if not stat.S_ISDIR(own.st_mode) or (hasattr(os, "getuid") and own.st_uid != os.getuid()):
        raise PermissionError(f"{root} is not this user's directory")
    return root
