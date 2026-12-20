# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/conversation_cache.py - Shared conversation cache helpers for XeStrata's HTTP server:

1. Structural slot/keep-cache lease tracking (`SlotLease`, `#11` / `#156` / `#160`) so request cancellation,
   early generator close, or engine restarts never leak `slot_busy` / `slot_claims` / `slot_releasing` or leave
   cancelled prompts holding keep-cache reservations.
2. External conversation cache exchange (`ConversationCacheExchange`, `--conversation-cache-exchange`, `#12`)
   for listing, saving, loading, and deleting conversation cache snapshots across runs or instances.
3. Mid-prompt edit checkpoint reuse (`CheckpointIndex`, `#17`) so editing a system or middle message in a
   multi-turn conversation still routes to and reuses the deepest valid checkpoint strictly before the edit point,
   minimizing re-prefill.
"""
from __future__ import annotations

import os
import stat
import threading
import time
from typing import Any, Callable, NamedTuple

from serve import envvars


# ------------------------------------------------------------------ #17: mid-prompt edit checkpoint reuse
DEFAULT_CHECKPOINT_CAP = 32
DEFAULT_RECENT_CONVS = 16
DEFAULT_HEAD_PROTECT_MIN_TOKENS = 16


def head_boundary_tokens(
    ids: list[int],
    messages: list[dict[str, Any]] | None,
    tools: Any = None,
    *,
    turn_id: int = 248045,
    min_tokens: int = DEFAULT_HEAD_PROTECT_MIN_TOKENS,
    resolve_messages: Callable[[int], int] | None = None,
) -> int:
    """Return the system-prompt / tool-definitions head boundary length in `ids` for Candidate 8 (`head=N`).

    Returns 0 when there is no leading system/developer message or tool schema, when no non-system turn follows
    the head, or when the boundary falls outside `[min_tokens, len(ids) - 2]`.
    """
    if not ids or not messages or len(ids) < 2:
        return 0
    sys_count = 0
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
            sys_count += 1
        else:
            break
    has_tools = bool(tools)
    if sys_count == 0 and not has_tools:
        return 0
    if sys_count >= len(messages):
        return 0
    n = 0
    if turn_id >= 0 and ids[0] == turn_id and sys_count <= 1:
        for i in range(1, len(ids) - 1):
            if ids[i] == turn_id:
                n = i
                break
    elif resolve_messages is not None and sys_count > 0:
        try:
            n = int(resolve_messages(sys_count))
        except Exception:
            n = 0
    elif turn_id >= 0 and ids[0] == turn_id and sys_count > 1:
        seen = 0
        for i in range(1, len(ids) - 1):
            if ids[i] == turn_id:
                seen += 1
                if seen == sys_count:
                    n = i
                    break
    floor = max(1, int(min_tokens))
    if n < floor or n >= len(ids) - 1:
        return 0
    return n


class CheckpointMatch(NamedTuple):
    """Best reusable checkpoint in a cached token stream for a new prompt."""
    reuse: int            # tokens reusable from the checkpoint (always < len(prompt))
    common: int           # full token-level common prefix length (capped at len(prompt) - 1)
    mid_edit: bool        # True when prompt diverged before the end of the cached stream
    kind: str             # "none", "full", "checkpoint", "turn", "prompt_end", "last_msg"


def longest_common_prefix(a: list[int], b: list[int], limit: int | None = None) -> int:
    """Length of the longest common prefix of token sequences `a` and `b`, bounded by `limit`."""
    n = min(len(a), len(b))
    if limit is not None:
        n = min(n, max(0, limit))
    if n <= 0:
        return 0
    if a[:n] == b[:n]:
        return n
    # Binary search for the first mismatch: O(log n) slice comparisons (C-level list equality in CPython)
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def turn_boundaries(ids: list[int], turn_id: int, limit: int | None = None) -> list[int]:
    """Sorted positive offsets of `turn_id` in `ids` up to `limit` (exclusive of 0)."""
    if turn_id < 0 or not ids:
        return []
    hi = len(ids) if limit is None else min(len(ids), max(0, limit))
    return [i for i in range(1, hi) if ids[i] == turn_id]


def spread_prune(points: list[int], cap: int, pinned: set[int] | None = None) -> list[int]:
    """Keep at most `cap` sorted checkpoint positions, preserving root, newest, and pinned points while
    thinning intermediate points geometrically (matching `conv_cache.hpp`'s `spread_victim`)."""
    pts = sorted({p for p in points if p > 0})
    if cap <= 0 or len(pts) <= cap:
        return pts
    pin = pinned or set()
    while len(pts) > cap:
        if len(pts) < 3 or cap < 2:
            pts.pop(0)
            continue
        victim = -1
        best_gap = float("inf")
        newest = pts[-1]
        for i in range(1, len(pts) - 1):
            if pts[i] in pin:
                continue
            denom = float(newest - pts[i - 1])
            gap = float(pts[i + 1] - pts[i - 1]) / denom if denom > 0 else 0.0
            if gap < best_gap:
                best_gap = gap
                victim = i
        if victim < 0:
            victim = 1
        pts.pop(victim)
    return pts


def match_cached_prefix(
    held: list[int],
    prompt: list[int],
    *,
    checkpoints: list[int] | tuple[int, ...] = (),
    turn_id: int = 248045,
    prompt_end: list[int] | None = None,
    inkling: bool = False,
    last_msg: int = 0,
) -> CheckpointMatch:
    """Find the deepest reusable checkpoint in `held` (and `prompt_end`) for `prompt`.

    Handles both normal continuations (`len(prompt) > len(held)`) and mid-prompt edits / truncations
    (`prompt` diverges inside `held`, or `len(prompt) <= len(held)`).  The returned `reuse` is always
    strictly less than `len(prompt)` so the engine evaluates at least the final prompt token.
    """
    max_usable = len(prompt) - 1
    if max_usable <= 0:
        return CheckpointMatch(0, 0, False, "none")

    common = longest_common_prefix(held, prompt, limit=max_usable) if held else 0

    # Fast path: the entire held stream is a strict prefix of the new prompt.
    if held and common == len(held):
        return CheckpointMatch(len(held), common, False, "full")

    best_pos = 0
    best_kind = "none"

    def consider(pos: int, kind: str) -> None:
        nonlocal best_pos, best_kind
        if 0 < pos <= common and pos > best_pos:
            best_pos, best_kind = pos, kind

    # 1. Explicit recorded checkpoints (turn boundaries, pinned prefixes, spread checkpoints)
    for cp in checkpoints:
        if 0 < cp <= common:
            consider(cp, "checkpoint")

    # 2. Inkling prompt-end checkpoint (may outlive a truncated held stream)
    if inkling and prompt_end:
        pe_n = len(prompt_end) - 1
        if 0 < pe_n <= max_usable and prompt[:pe_n] == prompt_end[:pe_n]:
            if pe_n > best_pos:
                best_pos, best_kind = pe_n, "prompt_end"

    # 3. Turn boundaries inside the common prefix (enables reusing any earlier turn before a mid-prompt edit)
    if not inkling and held and common > 0 and turn_id >= 0:
        # Walk backwards from `common` (inclusive if held[common] == turn_id, else <= common) to find the
        # deepest turn boundary whose prefix matches `prompt` identically.
        scan_hi = min(common, len(held) - 1)
        for i in range(scan_hi, 0, -1):
            if held[i] == turn_id:
                consider(i, "turn")
                break

    # 4. Caller-supplied last_msg boundary (second-to-last turn in prompt)
    if not inkling and 0 < last_msg <= common:
        consider(last_msg, "last_msg")

    if best_pos <= 0:
        return CheckpointMatch(0, common, False, "none")

    is_mid_edit = bool(held) and best_pos < len(held)
    return CheckpointMatch(best_pos, common, is_mid_edit, best_kind)


class CheckpointIndex:
    """Tracks checkpoint boundaries per batch slot and recent conversations for mid-prompt edit reuse."""

    def __init__(self, slots: int = 0, *, cap: int = DEFAULT_CHECKPOINT_CAP, recent_cap: int = DEFAULT_RECENT_CONVS):
        self._lock = threading.Lock()
        self.cap = max(2, int(cap))
        self.recent_cap = max(1, int(recent_cap))
        self._slot_points: list[list[int]] = [[] for _ in range(max(0, slots))]
        self._slot_pins: list[set[int]] = [set() for _ in range(max(0, slots))]
        # Recent conversations: list of (ids_snapshot, checkpoints, pinned_set) most-recent last
        self._recent: list[tuple[list[int], list[int], set[int]]] = []
        self._stats = {
            "lookups": 0,
            "hits": 0,
            "mid_edit_hits": 0,
            "mid_edit_reused_tokens": 0,
        }

    def resize(self, slots: int) -> None:
        with self._lock:
            n = max(0, int(slots))
            self._slot_points = [[] for _ in range(n)]
            self._slot_pins = [set() for _ in range(n)]

    def clear_slot(self, slot: int) -> None:
        with self._lock:
            if 0 <= slot < len(self._slot_points):
                self._slot_points[slot] = []
                self._slot_pins[slot] = set()

    def record_slot(
        self,
        slot: int,
        ids: list[int],
        *,
        turn_id: int = 248045,
        prompt_len: int = 0,
        pin: int = 0,
    ) -> None:
        """Record checkpoint boundaries for `slot` from its held stream `ids`."""
        pts = turn_boundaries(ids, turn_id)
        if 0 < prompt_len < len(ids):
            pts.append(prompt_len)
        pins: set[int] = set()
        if 0 < pin < len(ids):
            pts.append(pin)
            pins.add(pin)
        if pts:
            pins.add(pts[0])  # root checkpoint stays pinned (matching conv_cache.hpp)
        pruned = spread_prune(pts, self.cap, pins)
        with self._lock:
            if 0 <= slot < len(self._slot_points):
                self._slot_points[slot] = pruned
                self._slot_pins[slot] = pins & set(pruned)

    def record_conversation(
        self,
        ids: list[int],
        *,
        turn_id: int = 248045,
        prompt_len: int = 0,
        pin: int = 0,
    ) -> None:
        """Record a completed conversation's tokens and checkpoint boundaries for mid-edit detection."""
        if len(ids) < 2:
            return
        pts = turn_boundaries(ids, turn_id)
        if 0 < prompt_len < len(ids):
            pts.append(prompt_len)
        pins: set[int] = set()
        if 0 < pin < len(ids):
            pts.append(pin)
            pins.add(pin)
        if pts:
            pins.add(pts[0])
        pruned = spread_prune(pts, self.cap, pins)
        snap = list(ids)
        with self._lock:
            # Replace an older entry if this conversation directly extends it
            replaced = False
            for i in range(len(self._recent) - 1, -1, -1):
                old_ids = self._recent[i][0]
                if len(old_ids) <= len(snap) and snap[:len(old_ids)] == old_ids:
                    self._recent.pop(i)
                    replaced = True
                    break
            self._recent.append((snap, pruned, pins & set(pruned)))
            if not replaced and len(self._recent) > self.recent_cap:
                self._recent.pop(0)

    def slot_checkpoints(self, slot: int) -> list[int]:
        with self._lock:
            if 0 <= slot < len(self._slot_points):
                return list(self._slot_points[slot])
            return []

    def match_slot(
        self,
        slot: int,
        held: list[int],
        prompt: list[int],
        *,
        turn_id: int = 248045,
        slot_prompt: list[int] | None = None,
        inkling: bool = False,
        last_msg: int = 0,
        count_stats: bool = False,
    ) -> CheckpointMatch:
        cps = self.slot_checkpoints(slot)
        m = match_cached_prefix(
            held,
            prompt,
            checkpoints=cps,
            turn_id=turn_id,
            prompt_end=slot_prompt,
            inkling=inkling,
            last_msg=last_msg,
        )
        if count_stats:
            with self._lock:
                self._stats["lookups"] += 1
                if m.reuse > 0:
                    self._stats["hits"] += 1
                if m.mid_edit:
                    self._stats["mid_edit_hits"] += 1
                    self._stats["mid_edit_reused_tokens"] += m.reuse
        return m

    def best_mid_edit_checkpoint(
        self,
        prompt: list[int],
        *,
        turn_id: int = 248045,
        min_tokens: int = 64,
    ) -> CheckpointMatch:
        """Check whether `prompt` edits an earlier conversation and return the deepest shared checkpoint."""
        best = CheckpointMatch(0, 0, False, "none")
        with self._lock:
            recent = list(self._recent)
        for ids, cps, _ in reversed(recent):
            m = match_cached_prefix(ids, prompt, checkpoints=cps, turn_id=turn_id)
            if m.reuse > best.reuse:
                best = m
        if best.reuse < min_tokens:
            return CheckpointMatch(0, best.common, False, "none")
        with self._lock:
            self._stats["lookups"] += 1
            if best.reuse > 0:
                self._stats["hits"] += 1
            if best.mid_edit:
                self._stats["mid_edit_hits"] += 1
                self._stats["mid_edit_reused_tokens"] += best.reuse
        return best

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)


# ------------------------------------------------------------------ #11: structural slot / keep-cache lease
class SlotLease:
    """Generation-pinned ownership of a single batch slot, preventing leaks on cancel or restart.

    All mutations of `slot_busy`, `slot_claims`, and `slot_releasing` happen under `engine.slot_cv`, and every
    release checks `engine.gen == born` so a cancelled request from an earlier engine process can never clear a
    slot belonging to its replacement.
    """

    def __init__(self, engine: Any, slot: int, born: int, cache_key: str | tuple | None = None):
        self.engine = engine
        self.slot = slot
        self.born = born
        self.active = True
        self.handed_off = False
        self.prev_key: str | None = None
        self.prev_prompt: list[int] | None = None
        # Capture per-process arrays so even if `engine.restart()` replaces them, our references remain safe.
        self._busy = engine.slot_busy
        self._claims = engine.slot_claims
        self._releasing = engine.slot_releasing
        self._key = engine.slot_key
        self._live = engine.slot_live
        self._prompt = getattr(engine, "slot_prompt", None)
        with engine.slot_cv:
            self.prev_key = self._key[slot] if slot < len(self._key) else None
            if self._prompt is not None and slot < len(self._prompt):
                self.prev_prompt = list(self._prompt[slot])
            self._busy[slot] = True
            self._claims.add(slot)
            if slot < len(self._key):
                self._key[slot] = cache_key

    def is_current_engine(self) -> bool:
        return getattr(self.engine, "gen", None) == self.born

    def restore_on_abort(self) -> None:
        """Undo speculative keep-cache metadata updates if admission was cancelled before running."""
        if not self.active or not self.is_current_engine():
            return
        with self.engine.slot_cv:
            if self.slot < len(self._key):
                self._key[self.slot] = self.prev_key
            if self._prompt is not None and self.slot < len(self._prompt) and self.prev_prompt is not None:
                self._prompt[self.slot] = self.prev_prompt

    def release(self, *, clear_live: bool = True) -> None:
        """Idempotently release this slot claim back to the pool."""
        if not self.active:
            return
        self.active = False
        with self.engine.slot_cv:
            if clear_live and self.slot < len(self._live):
                self._live[self.slot] = None
            self._claims.discard(self.slot)
            if self.slot not in self._releasing and self.slot < len(self._busy):
                self._busy[self.slot] = False
            self.engine.slot_cv.notify_all()

    def hand_to_releasing(self) -> bool:
        """Atomically move ownership from `slot_claims` to `slot_releasing` under `slot_cv`.

        Returns True if the caller should spawn the background BDONE waiter, False if already released or
        from a dead/replaced engine generation.
        """
        if not self.active:
            return False
        self.active = False
        if not self.is_current_engine():
            with self.engine.slot_cv:
                self._claims.discard(self.slot)
                if self.slot < len(self._busy):
                    self._busy[self.slot] = False
                self.engine.slot_cv.notify_all()
            return False
        with self.engine.slot_cv:
            if self.slot < len(self._live):
                self._live[self.slot] = None
            self._releasing.add(self.slot)
            self._claims.discard(self.slot)
        self.handed_off = True
        return True


# ------------------------------------------------------------------ #12 & #17: CLI/config arg wiring
def _truthy_env(name: str, env=None) -> bool | None:
    raw = (envvars.get(name, env=env) or "").strip().lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def exchange_dir_setting(cfg: dict | None, cli_value: str | None = None, env=None) -> str | None:
    """Resolve `--conversation-cache-exchange` from CLI, `XESTRATA_CONVERSATION_CACHE_EXCHANGE`, or config."""
    if isinstance(cli_value, str) and cli_value.strip():
        return cli_value.strip()
    raw = (envvars.get("CONVERSATION_CACHE_EXCHANGE", env=env) or "").strip()
    if raw:
        return raw
    v = (cfg or {}).get("conversation_cache_exchange")
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def conversation_exchange_args(
    cfg: dict,
    args: list[str],
    *,
    engine_has_text: Callable[[str, bytes], bool | None] | None = None,
    env=None,
) -> list[str]:
    """Forward `--conversation-cache-exchange DIR` to the engine when configured and supported."""
    if "--conversation-cache-exchange" in args:
        return args
    folder = exchange_dir_setting(cfg, env=env)
    if not folder:
        return args
    exe = os.path.join(cfg.get("cwd") or ".", str(cfg["exe"])) if cfg.get("exe") else None
    if exe and engine_has_text is not None and engine_has_text(exe, b"--conversation-cache-exchange") is False:
        return args
    return args + ["--conversation-cache-exchange", folder]


def prompt_cache_spread_args(cfg: dict, args: list[str], env=None) -> list[str]:
    """Wire `--prompt-cache-spread` and `--prompt-cache-tail` when configured (opt-in)."""
    out = list(args)
    spread_env = _truthy_env("PROMPT_CACHE_SPREAD", env=env)
    spread = spread_env if spread_env is not None else (cfg.get("prompt_cache_spread") is True)
    if spread and "--prompt-cache-spread" not in out:
        out.append("--prompt-cache-spread")
    tail_env = _truthy_env("PROMPT_CACHE_TAIL", env=env)
    tail = tail_env if tail_env is not None else (cfg.get("prompt_cache_tail") is True)
    if tail and "--prompt-cache-tail" not in out:
        out.append("--prompt-cache-tail")
    return out


# ------------------------------------------------------------------ #12: external exchange manager
class ConversationCacheExchange:
    """External conversation cache exchange (`--conversation-cache-exchange DIR`): list, save, load, delete."""

    def __init__(self, directory: str):
        self.directory = directory

    @staticmethod
    def _error(code: int, message: str) -> tuple[int, dict[str, Any]]:
        return code, {
            "error": {
                "code": code,
                "message": message,
                "type": "invalid_request_error" if code < 500 else "server_error",
            }
        }

    def list_files(self) -> list[dict[str, Any]]:
        """List regular files stored in the exchange directory (symlinks and hidden temp files skipped)."""
        entries: list[dict[str, Any]] = []
        try:
            names = sorted(os.listdir(self.directory))
        except OSError:
            return entries
        for name in names:
            if name.startswith("."):
                continue
            full = os.path.join(self.directory, name)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            entries.append({
                "filename": name,
                "bytes": int(st.st_size),
                "mtime": int(st.st_mtime),
            })
        return entries

    def action(
        self,
        svc: Any,
        action: str,
        filename: Any,
        *,
        validate_filename: Callable[[Any], str | None],
        session_refused_type: type[BaseException],
    ) -> tuple[int, dict[str, Any]]:
        """Execute an exchange action (`save`, `load`/`restore`, `delete`) against `self.directory`."""
        act = str(action or "").strip().lower()
        if act == "restore":
            act = "load"
        if act not in ("save", "load", "delete"):
            return self._error(400, "action must be save, load (or restore), or delete")
        why = validate_filename(filename)
        if why:
            return self._error(400, f"filename {why}")
        path = os.path.join(self.directory, filename)

        if act == "delete":
            try:
                st = os.lstat(path)
            except OSError:
                return self._error(404, f"no conversation cache file named {filename}")
            if not stat.S_ISREG(st.st_mode):
                return self._error(400, f"{filename} is not a regular file")
            try:
                os.unlink(path)
            except OSError as e:
                return self._error(500, f"could not delete {filename}: {e.strerror or e}")
            return 200, {"deleted": True, "filename": filename}

        if not hasattr(svc.engine, "session_file"):
            return self._error(501, "this engine does not support conversation cache exchange (SAVE/RESTORE)")
        if getattr(svc.engine, "batch", 0):
            return self._error(501, 'conversation cache exchange is not available with parallel requests ("parallel")')

        if act == "load":
            try:
                st = os.lstat(path)
            except OSError:
                return self._error(404, f"no conversation cache file named {filename}")
            if stat.S_ISLNK(st.st_mode):
                return self._error(400, f"{filename}: a symbolic link, not a file")

        svc.last_request_at = time.time()
        with svc.status_lock:
            svc.status["queued"] += 1
        waiting = True
        cl = getattr(svc, "card_lease", None)
        ticket: str | None = None
        turn_cm = svc._turn() if hasattr(svc, "_turn") else svc.fifo
        try:
            with turn_cm:
                with svc.status_lock:
                    svc.status["queued"] -= 1
                waiting = False
                if not svc.loaded():
                    return self._error(503, "the model is not loaded")
                if cl is not None:
                    ticket = cl.acquire_exec_ticket("conv_cache")
                    if ticket is None:
                        return self._error(503, "the model topology is changing; retry shortly")
                with svc.status_lock:
                    svc.status.update(
                        busy=True,
                        phase="saving conversation cache" if act == "save" else "loading conversation cache",
                        started=time.time(),
                        first_token=None,
                        prompt_tokens=None,
                        generated=None,
                        max_tokens=None,
                    )
                try:
                    engine_act = "save" if act == "save" else "restore"
                    if engine_act == "save" and getattr(svc.engine, "session_save_reclaim", False):
                        from serve.session_save_retry import session_file
                        r = session_file(svc, engine_act, path, session_refused_type)
                    else:
                        r = svc.engine.session_file(engine_act, path)
                except session_refused_type as e:
                    code = int(getattr(e, "status", 400))
                    body = self._error(code, str(e))
                    body[1]["error"]["kind"] = getattr(e, "kind", "invalid")
                    if getattr(e, "published", False):
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:
                    return self._error(400, str(e))
                finally:
                    with svc.status_lock:
                        svc.status["busy"] = False
                    svc.last_request_at = time.time()
                    if cl is not None:
                        cl.release_exec_ticket(ticket)
        finally:
            if waiting:
                with svc.status_lock:
                    svc.status["queued"] -= 1

        if act == "save":
            return 200, {
                "action": "save",
                "filename": filename,
                "tokens": r["tokens"],
                "bytes": r["bytes"],
                "ms": r["ms"],
            }
        return 200, {
            "action": "load",
            "filename": filename,
            "tokens": r["tokens"],
            "bytes": r["bytes"],
            "ms": r["ms"],
        }
