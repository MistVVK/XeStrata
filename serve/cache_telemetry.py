# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Prefix-cache miss inspector, response headers, and thinking-close token helper."""
from __future__ import annotations

import threading
from typing import Any

CACHE_STATUSES = ("hit", "partial", "miss")
CACHE_MISS_REASONS = (
    "none",
    "disabled",
    "empty",
    "image_mismatch",
    "prompt_shorter_than_cached",
    "evicted_or_reset",
    "token_mismatch",
)
EXPOSE_CACHE_HEADERS = (
    "X-Xe-Cache-Status",
    "X-Xe-Cache-Matched",
    "X-Xe-Cache-Miss-Pos",
    "X-Xe-Cache-Miss-Reason",
)


def common_prefix_len(a: list[int] | tuple[int, ...] | None, b: list[int] | tuple[int, ...] | None) -> int:
    if not a or not b:
        return 0
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def classify_cache_outcome(
    prompt_ids: list[int] | tuple[int, ...],
    reused: int | None,
    *,
    prev_ids: list[int] | tuple[int, ...] | None = None,
    prompt_cache_enabled: bool = True,
    image_keys: tuple[Any, ...] | None = None,
    prev_image_keys: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Classify a finished request's prefix-cache reuse into status, matched tokens, miss position, and reason."""
    total = len(prompt_ids)
    matched = max(0, min(int(reused or 0), total))
    full_target = max(0, total - 1)
    if matched > 0 and matched >= full_target:
        return {"status": "hit", "matched": matched, "miss_pos": matched, "miss_reason": "none"}

    status = "partial" if matched > 0 else "miss"
    if not prompt_cache_enabled:
        return {"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "disabled"}

    if prev_ids is None:
        return {"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "empty"}

    cur_imgs = tuple(image_keys or ())
    old_imgs = tuple(prev_image_keys or ())
    if (cur_imgs or old_imgs) and cur_imgs != old_imgs:
        return {"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "image_mismatch"}

    common = common_prefix_len(prompt_ids, prev_ids)
    if common == total and total <= len(prev_ids):
        return {"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "prompt_shorter_than_cached"}
    if common > matched and common >= 16:
        return {"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "evicted_or_reset"}
    return {"status": status, "matched": matched, "miss_pos": matched, "miss_reason": "token_mismatch"}


def cache_headers(info: dict[str, Any] | None) -> dict[str, str]:
    """Build X-Xe-Cache-* HTTP headers from a classified cache outcome."""
    if not isinstance(info, dict):
        return {}
    return {
        "X-Xe-Cache-Status": str(info.get("status", "miss")),
        "X-Xe-Cache-Matched": str(int(info.get("matched", 0))),
        "X-Xe-Cache-Miss-Pos": str(int(info.get("miss_pos", 0))),
        "X-Xe-Cache-Miss-Reason": str(info.get("miss_reason", "empty")),
    }


def think_close_token_id(tok: Any, parser: Any, template: Any, *, inkling: bool = False) -> int | None:
    """Single-token thinking closer ID to veto when thinking is pre-closed (off), or None.

    Inkling (<|content_text|>) and Harmony reuse channel markers for visible answers, so they are skipped.
    """
    if tok is None or inkling or getattr(template, "harmony", False):
        return None
    closer = getattr(parser, "think_close", None) or getattr(template, "think_close", None)
    if not isinstance(closer, str) or not closer:
        closer = "</ernie:think>" if getattr(template, "ernie5_5", False) else "</think>"
    special_map = getattr(tok, "special_tokens", None)
    tokens = getattr(tok, "tokens", None)
    n_vocab = len(tokens) if tokens else None
    if isinstance(special_map, dict) and closer in special_map:
        tid = special_map[closer]
        if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0 and (n_vocab is None or tid < n_vocab):
            return tid
        return None
    try:
        tids = tok.encode(closer, parse_special=True)
    except Exception:
        return None
    if not isinstance(tids, list) or len(tids) != 1 or not isinstance(tids[0], int) or isinstance(tids[0], bool):
        return None
    tid = tids[0]
    if tid < 0 or (n_vocab is not None and tid >= n_vocab):
        return None
    return tid


class CacheInspector:
    """Thread-safe counters and last-event record for prefix-cache status and miss reasons."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._status = {k: 0 for k in CACHE_STATUSES}
        self._reasons = {k: 0 for k in CACHE_MISS_REASONS}
        self._last: dict[str, Any] | None = None

    def record(self, info: dict[str, Any]) -> None:
        status = str(info.get("status", "miss"))
        reason = str(info.get("miss_reason", "token_mismatch"))
        with self._lock:
            self._status[status] = self._status.get(status, 0) + 1
            self._reasons[reason] = self._reasons.get(reason, 0) + 1
            self._last = dict(info)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": dict(self._status),
                "miss_reasons": dict(self._reasons),
                "last": dict(self._last) if self._last is not None else None,
            }
