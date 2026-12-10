# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic persistence and optional cost accounting for server lifetime totals."""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

TOTALS_KEYS = (
    "requests",
    "prompt_tokens",
    "reused",
    "output_tokens",
    "prompt_ms",
    "decode_ms",
    "drafts_offered",
    "drafts_accepted",
)
_LEGACY_ALIASES = {"prompt": "prompt_tokens", "written": "output_tokens"}


def totals_path_of(given: str | None, config: str | None) -> str | None:
    """Resolve totals file path: ``--totals-file``, else ``<config>.totals.json``; ``none``/``off`` disables."""
    if given and given.strip().lower() in ("none", "off"):
        return None
    if given and given.strip():
        return given.strip()
    if not config:
        return None
    return str(Path(config).with_suffix("")) + ".totals.json"


def totals_load_file(path: str | Path) -> dict[str, Any]:
    """Load saved totals from JSON; missing, unreadable, or non-dict files return ``{}``."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _finite_number(v: Any) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def totals_add_saved(totals: dict[str, Any], saved: dict[str, Any]) -> dict[str, Any]:
    """Merge finite counters from ``saved`` into ``totals`` and move ``since`` back to the earliest timestamp."""
    if not saved:
        return totals
    normalized = dict(saved)
    for old_key, new_key in _LEGACY_ALIASES.items():
        if new_key not in normalized and old_key in normalized:
            normalized[new_key] = normalized[old_key]
    for key in TOTALS_KEYS:
        v = normalized.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and _finite_number(v) and v >= 0:
            totals[key] = totals.get(key, 0) + v
    since = normalized.get("since")
    if (
        isinstance(since, (int, float))
        and not isinstance(since, bool)
        and _finite_number(since)
        and float(since) < float(totals.get("since", float("inf")))
    ):
        totals["since"] = since
    return totals


def totals_write_file(path: str | Path, totals: dict[str, Any]) -> None:
    """Atomically persist ``totals`` to ``path`` via a temp file in the same directory and ``os.replace``."""
    data: dict[str, Any] = {"since": totals.get("since", time.time())}
    for key in TOTALS_KEYS:
        data[key] = totals.get(key, 0)
    for key in (
        "cost_input_per_million",
        "cost_output_per_million",
        "cost_cache_write_per_million",
        "cost_cache_hit_per_million",
        "cost_usd",
    ):
        if key in totals:
            data[key] = totals[key]
    target = os.path.abspath(path)
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def totals_reset_file(path: str | Path | None) -> Path | None:
    """Rotate the current totals file to ``.prev.json`` and return its path, or None if absent."""
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    prev = p.with_suffix(".prev.json")
    p.replace(prev)
    return prev


def totals_cost(
    totals: dict[str, Any],
    in_per_million: float = 0.0,
    out_per_million: float = 0.0,
    cache_write_per_million: float | None = None,
    cache_hit_per_million: float | None = None,
) -> float:
    """Compute equivalent API cost in USD, splitting prompt tokens into cache-write and cache-hit shares."""
    given = float(totals.get("prompt_tokens", totals.get("prompt", 0)) or 0)
    held = min(float(totals.get("reused", 0) or 0), given)
    written = float(totals.get("output_tokens", totals.get("written", 0)) or 0)
    plain = float(in_per_million or 0.0)
    write = plain if cache_write_per_million is None else float(cache_write_per_million or 0.0)
    read = plain if cache_hit_per_million is None else float(cache_hit_per_million or 0.0)
    return ((given - held) * write + held * read + written * float(out_per_million or 0.0)) / 1e6


def totals_with_cost(
    totals: dict[str, Any],
    in_per_million: float = 0.0,
    out_per_million: float = 0.0,
    cache_write_per_million: float | None = None,
    cache_hit_per_million: float | None = None,
) -> dict[str, Any]:
    """Attach pricing rates and rounded ``cost_usd`` to ``totals``."""
    plain = float(in_per_million or 0.0)
    totals["cost_input_per_million"] = plain
    totals["cost_output_per_million"] = float(out_per_million or 0.0)
    totals["cost_cache_write_per_million"] = (
        plain if cache_write_per_million is None else float(cache_write_per_million)
    )
    totals["cost_cache_hit_per_million"] = (
        plain if cache_hit_per_million is None else float(cache_hit_per_million)
    )
    totals["cost_usd"] = round(
        totals_cost(totals, in_per_million, out_per_million, cache_write_per_million, cache_hit_per_million),
        4,
    )
    return totals
