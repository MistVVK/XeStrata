# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/device_libs.py - what an engine's failure says about its device libraries (`libxestrata_dev_*`, the GPU code
the engine's libraries carry; `xestrata_dev_*.dll` on Windows), in words a user can act on: libraries of another build
(ld.so's "undefined symbol: xestrata_dev_...") and libraries that are not found ("cannot open shared object file",
which says nothing of the symbol and so of the build).

setup.py (its engine check; the system's python3 in a package), server.py (the text engine's start) and images.py (the
image engine's start) all use it, so it imports nothing beyond the standard library.
"""
from __future__ import annotations

import os

OTHER_BUILD = ". The engine and its GPU libraries are from different builds; reinstall them together."
NOT_FOUND = (". The engine cannot find its GPU libraries (libxestrata_dev_*): put the engine and its GPU libraries in "
             "the same folder (a program looks for them in its own folder first), or reinstall them together.")


def hint(text: str) -> str:
    """The sentence to add to an engine's failure `text` (its stderr, or the lines its log gained): "" when the failure
    is not about its GPU libraries.  ld.so writes a library it cannot open with its name and "cannot open shared object
    file" on one line: both on one line is what makes it that library's failure (another library's is not)."""
    if "undefined symbol: xestrata_dev_" in text:
        return OTHER_BUILD
    if any("cannot open shared object file" in line and "libxestrata_dev_" in line for line in text.splitlines()):
        return NOT_FOUND
    return ""


def log_position(path) -> int:
    """Where the lines the log at `path` gains from now begin (its size; 0 when it is not there yet)."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def hint_of_log(path, since: int = 0, limit: int = 64 * 1024) -> str:
    """hint() of what the log at `path` says after `since` (log_position() taken before the start that failed): "" when
    there is no log or nothing in it from that start."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            end = f.tell()
            if end <= since:
                return ""
            f.seek(max(since, end - limit))
            return hint(f.read().decode("utf-8", "replace"))
    except (OSError, ValueError):
        return ""
