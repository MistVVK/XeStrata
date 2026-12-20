# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/elastic_pool.py - Elastic multi-GPU pool (E0 primary + on-demand standby replicas E1..).

Implements Phase 4 of the environment-aware multi-GPU auto-orchestration plan (v2 §5.1–§5.6, B18–B22, M09–M13):
  - `SharedArenaHandle`: parent-owned single `os.memfd_create(..., MFD_CLOEXEC)` fd passed strictly via `pass_fds`,
    header-ready verification (`STRATA-ARENA-V1`, `reserved[0] == 1`) before reader attachment, and safe refcount close.
  - `AsyncSessionSpool`: mode-0700 private `/dev/shm` spool with `(parent_gen, seq)` atomic `os.replace` publishing,
    live `sycl_backend` compatibility gating (skipping cross-backend session transfer on heterogeneous hosts), and
    guaranteed cleanup on load/error/exit.
  - `ChildActor`: per-child actor with per-request isolated `last`/`progress`/`reused` context (`B18`) and
    disconnect-safe `exec_ticket` ownership held until `STOP` drains to `DONE`/`BDONE` or verified exit (`B19`).
  - `ElasticPoolEngine`: E0-pinned idle routing (`M11`), ETA-gated busy routing (`MULTI_COMPUTE_GAIN_PCT`, default 8%)
    with atomic pre-spawn `CardLeaseManager.reserve_replica_wake` CAS (`B21`), single pre-publish fallback to E0
    (`B20`), and zero-E0-restart standby eviction/recovery for `xestrata-image` (`B21`, `B22`).
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import stat
import struct
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from serve import card_lease, envvars, replicas, vram_ledger

ARENA_MAGIC = b"STRATA-ARENA-V1\x00"
ARENA_HEADER_FMT = "<16sIIQQ4Q"
ARENA_HEADER_SIZE = struct.calcsize(ARENA_HEADER_FMT)
DEFAULT_GAIN_PCT = 8.0
DEFAULT_PREFILL_TOK_S = 1200.0
DEFAULT_DECODE_TOK_S = 60.0
DEFAULT_WAKE_MS = 2500.0
DEFAULT_EST_NEW_TOKENS = 128


def _gain_pct() -> float:
    raw = str(envvars.get("MULTI_COMPUTE_GAIN_PCT") or "").strip()
    if not raw:
        return DEFAULT_GAIN_PCT
    try:
        v = float(raw)
        return max(0.0, min(90.0, v))
    except ValueError:
        return DEFAULT_GAIN_PCT


class SharedArenaHandle:
    """Parent-owned Linux memfd arena descriptor sharing read-only RAM experts across E0 and E1.. (M09, M10)."""

    def __init__(self, fd: int):
        self.fd: int | None = int(fd)
        self.path: str = f"/proc/self/fd/{int(fd)}"
        self._lock = threading.Lock()
        self._attached: set[str] = set()
        self._closed = False

    @classmethod
    def create_linux_memfd(cls, name: str = "xestrata-arena") -> SharedArenaHandle | None:
        if os.name != "posix" or not hasattr(os, "memfd_create"):
            return None
        flags = getattr(os, "MFD_CLOEXEC", 0)
        try:
            fd = os.memfd_create(name, flags)
        except OSError:
            return None
        return cls(fd)

    def attach(self, child_id: str) -> int | None:
        with self._lock:
            if self._closed or self.fd is None:
                return None
            self._attached.add(child_id)
            return self.fd

    def detach(self, child_id: str) -> None:
        close_fd: int | None = None
        with self._lock:
            self._attached.discard(child_id)
            if self._closed and not self._attached and self.fd is not None:
                close_fd = self.fd
                self.fd = None
        if close_fd is not None:
            with contextlib.suppress(OSError):
                os.close(close_fd)

    def can_drop_arena(self) -> bool:
        """Destructive ARENA DROP is forbidden while more than one child shares this arena (M10)."""
        with self._lock:
            return len(self._attached) <= 1

    def refcount(self) -> int:
        with self._lock:
            return len(self._attached)

    def verify_ready(self) -> bool:
        """Verify SharedArenaHeader magic, version, arena_bytes, and durable ready bit (reserved[0] == 1)."""
        with self._lock:
            fd = self.fd
        if fd is None:
            return False
        try:
            st = os.fstat(fd)
            if st.st_size < ARENA_HEADER_SIZE:
                return False
            raw = os.pread(fd, ARENA_HEADER_SIZE, 0)
        except OSError:
            return False
        if len(raw) < ARENA_HEADER_SIZE:
            return False
        magic, version, hdr_bytes, arena_bytes, _pack_hash, r0, r1, _r2, _r3 = struct.unpack(ARENA_HEADER_FMT, raw)
        return magic == ARENA_MAGIC and version == 1 and hdr_bytes >= 4096 and arena_bytes > 0 and r0 == 1 and r1 == 0

    def close(self) -> None:
        close_fd: int | None = None
        with self._lock:
            self._closed = True
            if not self._attached and self.fd is not None:
                close_fd = self.fd
                self.fd = None
        if close_fd is not None:
            with contextlib.suppress(OSError):
                os.close(close_fd)


class AsyncSessionSpool:
    """Private mode-0700 `/dev/shm` session spool for same-backend Case 4 async prefill handoff (B20, M13)."""

    def __init__(self, parent_gen: int = 1, base_dir: str | None = None):
        self.parent_gen = int(parent_gen)
        self._lock = threading.Lock()
        self._seq = 0
        self._files: set[Path] = set()
        root = (
            Path(base_dir)
            if base_dir
            else (Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()))
        )
        self._dir: Path | None = None
        try:
            d = Path(tempfile.mkdtemp(prefix=f"xestrata-spool-{os.getpid()}-g{self.parent_gen}-", dir=str(root)))
            os.chmod(d, stat.S_IRWXU)
            self._dir = d
        except OSError:
            self._dir = None

    @staticmethod
    def can_transfer_session(info_src: dict[str, Any] | None, info_dst: dict[str, Any] | None) -> bool:
        """Session transfer requires identical live `sycl_backend`, KV format, context, and non-batch engines (B20)."""
        if not isinstance(info_src, dict) or not isinstance(info_dst, dict):
            return False
        b0 = str(info_src.get("sycl_backend") or "").strip().lower()
        b1 = str(info_dst.get("sycl_backend") or "").strip().lower()
        if not b0 or not b1 or b0 == "unknown" or b0 != b1:
            return False
        if str(info_src.get("kv") or "") != str(info_dst.get("kv") or ""):
            return False
        if int(info_src.get("context") or 0) != int(info_dst.get("context") or 0):
            return False
        if int(info_src.get("batch_slots") or 0) > 0 or int(info_dst.get("batch_slots") or 0) > 0:
            return False
        return True

    def allocate_pair(self) -> tuple[Path, Path] | None:
        with self._lock:
            if self._dir is None:
                return None
            self._seq += 1
            seq = self._seq
            tmp = self._dir / f"s-g{self.parent_gen}-{seq}.tmp"
            final = self._dir / f"s-g{self.parent_gen}-{seq}.sess"
            self._files.add(tmp)
            self._files.add(final)
            return tmp, final

    def publish(self, tmp: Path, final: Path) -> bool:
        try:
            os.replace(tmp, final)
            with self._lock:
                self._files.discard(tmp)
            return True
        except OSError:
            self.remove(tmp)
            self.remove(final)
            return False

    def remove(self, path: Path | None) -> None:
        if path is None:
            return
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        with self._lock:
            self._files.discard(path)

    def cleanup(self) -> None:
        with self._lock:
            files = list(self._files)
            self._files.clear()
            d = self._dir
            self._dir = None
        for f in files:
            with contextlib.suppress(OSError):
                f.unlink(missing_ok=True)
        if d is not None:
            with contextlib.suppress(OSError):
                shutil.rmtree(d, ignore_errors=True)


_NO_DONE: dict[str, Any] = {}


@dataclasses.dataclass
class RequestContext:
    req_id: str
    child_id: str
    last: dict[str, Any] = dataclasses.field(default_factory=dict)
    got_done: bool = False
    progress: Any = None
    progress_ms: int = 0
    reused: int = 0
    first_token_published: bool = False


class _TurnCancel:
    """Per-attempt cancel wrapper so stopping a failed standby turn never mutates the caller's Event (F4)."""

    def __init__(self, parent: threading.Event):
        object.__setattr__(self, "_parent", parent)
        object.__setattr__(self, "_local", threading.Event())

    def is_set(self) -> bool:
        return bool(self._local.is_set() or self._parent.is_set())

    def set(self) -> None:
        self._local.set()

    def clear(self) -> None:
        self._local.clear()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        return bool(self._parent.wait(timeout=timeout))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._parent, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_parent", "_local"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._parent, name, value)


class ChildActor:
    """Per-child request actor with isolated per-request state (B18) and disconnect-safe ticket ownership (B19)."""

    def __init__(
        self,
        child_id: str,
        pci: str,
        role: str,
        engine: Any = None,
        *,
        topo_gen: int = 0,
        card_lease_mgr: card_lease.CardLeaseManager | None = None,
    ):
        self.child_id = child_id
        self.pci = card_lease.normalize_pci(pci)
        self.role = role
        self.engine = engine
        self.topo_gen = int(topo_gen)
        self.card_lease = card_lease_mgr
        self._mu = threading.Lock()
        self._turn_lock = threading.Lock()  # Serializes non-batch turns on this child ONLY (never cross-child!).
        self.active_requests = 0
        self.queued_requests = 0
        self.queued_tokens = 0
        self.last_used_mono = time.monotonic()
        self.prefill_tok_s = DEFAULT_PREFILL_TOK_S
        self.decode_tok_s = DEFAULT_DECODE_TOK_S
        self.wake_ms = 0.0 if engine is not None else DEFAULT_WAKE_MS
        self.last_reason = "primary" if role == "primary" else "standby_cold"
        self._zombie_procs: list[Any] = []

    def alive(self) -> bool:
        eng = self.engine
        return eng is not None and bool(eng.alive())

    def info(self) -> dict[str, Any]:
        eng = self.engine
        return dict(getattr(eng, "info", None) or {}) if eng is not None else {}

    def batch_capacity(self) -> int:
        eng = self.engine
        return int(getattr(eng, "batch", 0) or 0) if eng is not None else 0

    def estimate_eta_ms(
        self, prompt_len: int, matched_tokens: int, max_new: int, *, include_wake: bool = False,
    ) -> float:
        with self._mu:
            q_reqs = self.queued_requests + self.active_requests
            q_toks = self.queued_tokens
            pf_tps = max(1.0, self.prefill_tok_s)
            dec_tps = max(1.0, self.decode_tok_s)
            w_ms = self.wake_ms if include_wake else 0.0
            bcap = max(1, self.batch_capacity())
        queued_remaining_ms = 0.0
        if q_reqs > 0:
            # Estimate remaining queue drain on this child, accounting for batch concurrency when available.
            waves = max(1.0, float(q_reqs) / float(bcap))
            queued_remaining_ms = waves * (1000.0 * float(DEFAULT_EST_NEW_TOKENS) / dec_tps) + (
                1000.0 * float(q_toks) / pf_tps
            )
        new_prompt = max(0, int(prompt_len) - max(0, int(matched_tokens)))
        est_new = min(max(1, int(max_new)), DEFAULT_EST_NEW_TOKENS) if int(max_new) > 0 else DEFAULT_EST_NEW_TOKENS
        return queued_remaining_ms + w_ms + (1000.0 * new_prompt / pf_tps) + (1000.0 * est_new / dec_tps)

    def _update_rates(self, stats: dict[str, Any]) -> None:
        if not isinstance(stats, dict):
            return
        with self._mu:
            pf_t = float(stats.get("prefill_tokens") or stats.get("prompt_tokens") or 0)
            pf_ms = float(stats.get("prefill_ms") or 0)
            if pf_t >= 32.0 and pf_ms > 1.0:
                rate = 1000.0 * pf_t / pf_ms
                self.prefill_tok_s = 0.7 * self.prefill_tok_s + 0.3 * max(10.0, rate)
            gen_t = float(stats.get("generated") or 0)
            dec_ms = float(stats.get("decode_ms") or 0)
            if gen_t >= 4.0 and dec_ms > 1.0:
                rate = 1000.0 * gen_t / dec_ms
                self.decode_tok_s = 0.7 * self.decode_tok_s + 0.3 * max(1.0, rate)

    def run_turn(
        self,
        ids: list[int],
        max_new: int,
        sampling: dict[str, Any] | None,
        cancel: threading.Event,
        embeddings: Any,
        ctx: RequestContext,
        *,
        on_stats: Callable[[RequestContext], None] | None = None,
    ):
        """Run one turn on this child, holding `exec_ticket` until STOP drains to DONE/BDONE or exit (B19)."""
        eng = self.engine
        if eng is None or not eng.alive():
            raise RuntimeError(f"child {self.child_id} engine unavailable")

        ticket: str | None = None
        if self.card_lease is not None:
            pcis = {self.pci} if self.pci else None
            ticket = self.card_lease.acquire_exec_ticket(f"pool:{self.child_id}", pcis=pcis)
            if ticket is None:
                raise RuntimeError(f"admission closed on child {self.child_id} ({self.pci})")

        with self._mu:
            self.queued_requests += 1
            self.queued_tokens += len(ids)

        batched = bool(getattr(eng, "batch", 0))
        locked = False
        try:
            if not batched:
                self._turn_lock.acquire()
                locked = True
            with self._mu:
                self.queued_requests = max(0, self.queued_requests - 1)
                self.queued_tokens = max(0, self.queued_tokens - len(ids))
                self.active_requests += 1
                self.last_used_mono = time.monotonic()

            turn_cancel = _TurnCancel(cancel)
            eng_last_before = getattr(eng, "last", None)
            eng_last_snap = dict(eng_last_before) if isinstance(eng_last_before, dict) else None
            gen_iter = (
                eng.generate(ids, max_new, sampling, turn_cancel, embeddings=embeddings)
                if embeddings is not None
                else eng.generate(ids, max_new, sampling, turn_cancel)
            )
            try:
                for tok in gen_iter:
                    ctx.progress = getattr(eng, "progress", None)
                    ctx.progress_ms = int(getattr(eng, "progress_ms", 0) or 0)
                    ctx.reused = int(getattr(eng, "reused", 0) or 0)
                    if tok is not None:
                        ctx.first_token_published = True
                    yield tok
            except BaseException:
                # Disconnect / GeneratorExit / child error: stop ONLY this child attempt so caller's cancel stays clean
                # for pre-first-token E0 fallback (B19, F4).
                turn_cancel.set()
                with contextlib.suppress(BaseException):
                    gen_iter.close()
                raise
            finally:
                raw_last = getattr(eng, "last", None)
                if isinstance(raw_last, dict) and raw_last and (
                    raw_last is not eng_last_before or raw_last != eng_last_snap
                ):
                    ctx.last = dict(raw_last)
                    ctx.got_done = True
                    self._update_rates(ctx.last)
                ctx.progress = getattr(eng, "progress", None)
                ctx.progress_ms = int(getattr(eng, "progress_ms", 0) or 0)
                ctx.reused = int(getattr(eng, "reused", 0) or 0)
                if on_stats is not None:
                    on_stats(ctx)
        finally:
            with self._mu:
                self.active_requests = max(0, self.active_requests - 1)
                self.last_used_mono = time.monotonic()
            if locked:
                self._turn_lock.release()
            if ticket is not None and self.card_lease is not None:
                self.card_lease.release_exec_ticket(ticket)

    def unload_and_verify_exit(self) -> tuple[bool, int | None, float | None]:
        """Gracefully close/unload child process and verify PID exit without SIGKILL on B70 (B22)."""
        eng = self.engine
        if eng is None:
            return True, None, None
        proc = getattr(eng, "proc", None) or getattr(eng, "p", None)
        pid = proc.pid if proc is not None else None
        pstart = vram_ledger.process_start(pid) if pid is not None else None
        try:
            if hasattr(eng, "unload"):
                eng.unload()
            elif hasattr(eng, "close"):
                eng.close()
        except Exception:  # noqa: BLE001
            return False, pid, pstart
        if proc is not None:
            try:
                proc.wait(timeout=30.0)
            except Exception:  # noqa: BLE001
                return False, pid, pstart
        if pid is not None:
            live_start = vram_ledger.process_start(pid)
            still_same = live_start is not None and (pstart is None or abs(live_start - pstart) < 1e-3)
            if still_same:
                return False, pid, pstart
        self.engine = None
        return True, pid, pstart


class ElasticPoolEngine:
    """Engine-compatible multi-child elastic pool: E0 primary + lazy on-demand standby replicas E1.. (Phase 4)."""

    NOT_HERE = {"session_file", "vram", "ctl", "slot_cv"}
    PROPAGATE = {"silence_s", "gpu_busy"}
    _last_fallback: dict[str, Any]

    def __init__(
        self,
        primary_engine: Any,
        primary_pci: str,
        standby_specs: list[dict[str, Any]],
        spawn_standby_fn: Callable[[str, str, int, SharedArenaHandle | None], Any],
        *,
        card_lease_mgr: card_lease.CardLeaseManager | None = None,
        shared_arena: SharedArenaHandle | None = None,
        orchestration: str = "auto",
        free_probe_fn: Callable[[str], int | None] | None = None,
        say: Callable[[str], None] | None = None,
    ):
        d = self.__dict__
        d["_mu"] = threading.Lock()
        d["_tls"] = threading.local()
        d["_say"] = say or (lambda msg: print(f"[xestrata] elastic-pool: {msg}", flush=True))
        d["_spawn_fn"] = spawn_standby_fn
        d["_free_probe_fn"] = free_probe_fn
        d["card_lease"] = card_lease_mgr
        d["shared_arena"] = shared_arena
        d["orchestration"] = str(orchestration or "auto").strip().lower()
        d["primary"] = ChildActor(
            "E0",
            primary_pci,
            "primary",
            primary_engine,
            topo_gen=int(getattr(primary_engine, "topo_gen", 0) or 0),
            card_lease_mgr=card_lease_mgr,
        )
        if shared_arena is not None:
            shared_arena.attach("E0")
        standbys: list[ChildActor] = []
        standby_by_pci: dict[str, ChildActor] = {}
        for idx, sp in enumerate(standby_specs, start=1):
            pci = card_lease.normalize_pci(sp.get("pci"))
            if not pci or pci == card_lease.normalize_pci(primary_pci):
                continue
            cid = f"E{idx}"
            actor = ChildActor(cid, pci, "standby", None, topo_gen=0, card_lease_mgr=card_lease_mgr)
            standbys.append(actor)
            standby_by_pci[pci] = actor
            if card_lease_mgr is not None:
                card_lease_mgr.register_standby(pci, card_env=sp.get("env"))
        d["standbys"] = standbys
        d["_standby_by_pci"] = standby_by_pci
        d["router"] = replicas.Router(1 + len(standbys))
        d["spool"] = AsyncSessionSpool(parent_gen=max(1, int(getattr(primary_engine, "gen", 1) or 1)))
        d["_last_fallback"] = {}
        d["_waking_pcis"] = set()
        d["is_elastic_pool"] = True
        d["_on_exit_cb"] = None

    def _ctx(self) -> RequestContext | None:
        return getattr(self._tls, "active_ctx", None) or getattr(self._tls, "done_ctx", None)

    @property
    def last(self) -> dict[str, Any]:
        c = self._ctx()
        if c is not None:
            return c.last if c.got_done else _NO_DONE
        p_last = getattr(self.primary.engine, "last", None)
        if isinstance(p_last, dict) and p_last:
            return p_last
        return self._last_fallback

    @property
    def progress(self) -> Any:
        c = self._ctx()
        if c is not None:
            return c.progress
        return getattr(self.primary.engine, "progress", None)

    @property
    def progress_ms(self) -> int:
        c = self._ctx()
        if c is not None:
            return c.progress_ms
        return int(getattr(self.primary.engine, "progress_ms", 0) or 0)

    @property
    def reused(self) -> int:
        c = self._ctx()
        if c is not None:
            return c.reused
        return int(getattr(self.primary.engine, "reused", 0) or 0)

    @property
    def info(self) -> dict[str, Any]:
        return self.primary.info()

    @property
    def max_context(self) -> int:
        return int(getattr(self.primary.engine, "max_context", 4096) or 4096)

    @max_context.setter
    def max_context(self, value: int) -> None:
        if self.primary.engine is not None:
            self.primary.engine.max_context = int(value)

    @property
    def batch(self) -> int:
        # Pool supports concurrent requests across E0 + standby children without serializing on global svc.fifo (B18).
        base = self.primary.batch_capacity()
        return max(base, 1 + len(self.standbys)) if self.standbys else base

    def __getattr__(self, name: str):
        if name in self.NOT_HERE:
            raise AttributeError(name)
        return getattr(self.primary.engine, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_pending_topo_gen":
            if self.primary.engine is not None:
                setattr(self.primary.engine, name, value)
            return
        self.__dict__[name] = value
        if name in self.PROPAGATE:
            if self.primary.engine is not None:
                setattr(self.primary.engine, name, value)
            for st in self.standbys:
                if st.engine is not None:
                    setattr(st.engine, name, value)

    def alive(self) -> bool:
        return self.primary.alive()

    def has_active_activity(self) -> bool:
        """True if any child has in-flight/queued turns, a wake in progress, or an active standby lease (deep_sleep)."""
        with self._mu:
            if self._waking_pcis:
                return True
        if self.primary.active_requests > 0 or self.primary.queued_requests > 0:
            return True
        for st in self.standbys:
            if st.active_requests > 0 or st.queued_requests > 0:
                return True
            if self.card_lease is not None:
                s = self.card_lease.standby_state(st.pci)
                if s in (card_lease.REPLICA_WAKING, card_lease.REPLICA_DRAINING, card_lease.IMAGE_RESERVING):
                    return True
        return False

    def standby_busy_for_pcis(self, pcis: set[str] | frozenset[str]) -> bool:
        """True if any standby child on `pcis` has active/queued turns or an in-progress wake (F19)."""
        norm = {card_lease.normalize_pci(p) for p in pcis if card_lease.normalize_pci(p)}
        if not norm:
            return False
        with self._mu:
            if self._waking_pcis & norm:
                return True
        for st in self.standbys:
            if st.pci in norm and (st.active_requests > 0 or st.queued_requests > 0):
                return True
        return False

    def _wake_standby(self, actor: ChildActor) -> bool:
        """Atomically reserve `STANDBY_FREE -> REPLICA_WAKING`, spawn E_r, verify INFO, promote to OPEN (B21)."""
        if self.card_lease is None:
            return False
        arena = self.shared_arena
        if arena is not None and not arena.verify_ready():
            actor.last_reason = "arena_not_ready"
            return False
        ok, gen, nonce, why = self.card_lease.reserve_replica_wake(actor.pci, actor.child_id)
        if not ok:
            actor.last_reason = why
            return False
        with self._mu:
            self._waking_pcis.add(actor.pci)
        t0 = time.monotonic()
        spawn_started = False
        arena_attached = False
        eng: Any = None
        try:
            if not self.card_lease.is_wake_still_valid(actor.pci, actor.child_id, gen, nonce):
                self.card_lease.cancel_replica_wake(
                    actor.pci, actor.child_id, gen, nonce, spawn_started=False, verified_exited=True
                )
                actor.last_reason = "preempted_before_spawn"
                return False
            if arena is not None:
                arena.attach(actor.child_id)
                arena_attached = True
            spawn_started = True
            eng = self._spawn_fn(actor.pci, actor.child_id, gen, arena)
            if eng is None or not eng.alive():
                raise RuntimeError("standby child failed to reach READY")
            proc = getattr(eng, "proc", None) or getattr(eng, "p", None)
            pid = proc.pid if proc is not None else None
            pstart = vram_ledger.process_start(pid) if pid is not None else None
            einfo = dict(getattr(eng, "info", None) or {})
            snap = self.card_lease.register_child_topology(
                actor.child_id,
                einfo,
                expected_topo_gen=gen,
                pid=pid,
                proc_start=pstart,
            )
            confirmed = self.card_lease.confirm_replica_open(actor.pci, actor.child_id, gen, nonce, snap)
            if not confirmed:
                # Image preemption arrived while waking or INFO failed validation: unload immediately.
                actor.engine = eng
                exited_ok, _, _ = actor.unload_and_verify_exit()
                if exited_ok:
                    self.card_lease.unregister_child(actor.child_id, expected_topo_gen=gen)
                self.card_lease.cancel_replica_wake(
                    actor.pci, actor.child_id, gen, nonce, spawn_started=True, verified_exited=exited_ok
                )
                if exited_ok and arena_attached and arena is not None:
                    arena.detach(actor.child_id)
                actor.last_reason = "preempted_during_wake"
                return False
            actor.engine = eng
            actor.topo_gen = gen
            actor.wake_ms = max(100.0, (time.monotonic() - t0) * 1000.0)
            actor.last_reason = "standby_open"
            self._say(f"{actor.child_id} ready on {actor.pci} in {actor.wake_ms:.0f} ms (gen={gen})")
            return True
        except Exception as e:  # noqa: BLE001
            exited_ok = not spawn_started
            if eng is not None:
                actor.engine = eng
                exited_ok, _, _ = actor.unload_and_verify_exit()
            elif spawn_started:
                if getattr(e, "_verified_exited", False) is True:
                    sp_pid = getattr(e, "_spawn_pid", None)
                    sp_start = getattr(e, "_spawn_proc_start", None)
                    if sp_pid is None:
                        exited_ok = True
                    else:
                        live_start = vram_ledger.process_start(sp_pid)
                        still_same = live_start is not None and (
                            sp_start is None or abs(live_start - sp_start) < 1e-3
                        )
                        exited_ok = not still_same
                if not exited_ok:
                    sp_proc = getattr(e, "_spawn_proc", None)
                    if sp_proc is not None:
                        actor._zombie_procs.append(sp_proc)
            if exited_ok:
                self.card_lease.unregister_child(actor.child_id, expected_topo_gen=gen)
            self.card_lease.cancel_replica_wake(
                actor.pci, actor.child_id, gen, nonce, spawn_started=spawn_started, verified_exited=exited_ok
            )
            if exited_ok and arena_attached and arena is not None:
                arena.detach(actor.child_id)
            actor.last_reason = f"wake_failed:{e}"
            self._say(f"{actor.child_id} wake on {actor.pci} failed: {e}")
            return False
        finally:
            with self._mu:
                self._waking_pcis.discard(actor.pci)

    def _pick_actor(self, ids: list[int], max_new: int) -> tuple[int, ChildActor, str]:
        """Idle/single-request pinned to E0 (M11); when E0 is busy, pick lowest ETA requiring >= gain_pct win."""
        if not self.standbys or self.orchestration == "off":
            return 0, self.primary, "single_or_off"
        # M11: when logical active+queued on E0 == 0, NEVER wake E1 or round-robin single requests.
        if self.primary.active_requests == 0 and self.primary.queued_requests == 0:
            return 0, self.primary, "e0_idle_pinned"

        matched = self.router.matched(ids)
        eta_e0 = self.primary.estimate_eta_ms(len(ids), matched[0], max_new, include_wake=False)
        gain_mult = 1.0 - (_gain_pct() / 100.0)
        best_idx = 0
        best_actor = self.primary
        best_eta = eta_e0
        best_reason = "e0_eta_best"

        for idx, st in enumerate(self.standbys, start=1):
            st_state = self.card_lease.standby_state(st.pci) if self.card_lease is not None else None
            if st.alive() and st_state in (None, card_lease.REPLICA_OPEN):
                eta_st = st.estimate_eta_ms(len(ids), matched[idx], max_new, include_wake=False)
                if eta_st <= eta_e0 * gain_mult and eta_st < best_eta:
                    best_idx, best_actor, best_eta, best_reason = idx, st, eta_st, "standby_open_eta_win"
            elif st_state == card_lease.STANDBY_FREE and not st.alive():
                eta_st = st.estimate_eta_ms(len(ids), 0, max_new, include_wake=True)
                if eta_st <= eta_e0 * gain_mult and eta_st < best_eta:
                    best_idx, best_actor, best_eta, best_reason = idx, st, eta_st, "standby_cold_eta_win"

        if best_idx > 0 and not best_actor.alive():
            if not self._wake_standby(best_actor):
                return 0, self.primary, "wake_fallback_e0"
        return best_idx, best_actor, best_reason

    def generate(self, ids: list[int], max_new: int, sampling: dict[str, Any] | None, cancel: threading.Event,
                 embeddings: Any = None):
        req_id = uuid.uuid4().hex[:10]
        # Images/embeddings stay on E0 (vision encoder is attached to primary).
        if embeddings is not None:
            idx, actor, reason = 0, self.primary, "vision_e0"
        else:
            idx, actor, reason = self._pick_actor(ids, max_new)

        ctx = RequestContext(req_id=req_id, child_id=actor.child_id)
        self._tls.active_ctx = ctx
        out_tokens: list[int] = []
        try:
            try:
                for tok in actor.run_turn(ids, max_new, sampling, cancel, embeddings, ctx):
                    if tok is not None:
                        out_tokens.append(int(tok))
                    yield tok
                actor.last_reason = reason
                if out_tokens:
                    self.router.note(idx, list(ids) + out_tokens)
                if ctx.got_done and ctx.last:
                    self._last_fallback = ctx.last
                return
            except Exception as e:  # noqa: BLE001
                # Pre-publish single fallback to E0 when a secondary child fails before emitting its first token (B20).
                if idx > 0 and not ctx.first_token_published and not cancel.is_set():
                    self._say(f"{actor.child_id} failed before first token ({e}); falling back once to E0")
                    ctx2 = RequestContext(req_id=req_id, child_id="E0")
                    self._tls.active_ctx = ctx2
                    out_tokens.clear()
                    for tok in self.primary.run_turn(ids, max_new, sampling, cancel, embeddings, ctx2):
                        if tok is not None:
                            out_tokens.append(int(tok))
                        yield tok
                    if out_tokens:
                        self.router.note(0, list(ids) + out_tokens)
                    if ctx2.got_done and ctx2.last:
                        self._last_fallback = ctx2.last
                    return
                raise
        finally:
            self._tls.done_ctx = self._tls.active_ctx
            self._tls.active_ctx = None

    def evict_standby_for_image(
        self,
        pci: str,
        owner: str,
        need_mib: int,
        *,
        cancel: threading.Event | None = None,
        say: Callable[[str], None] | None = None,
    ) -> card_lease.LeaseToken | None:
        """Evict secondary standby replica for `xestrata-image` with 0 E0 restarts (B21, B22)."""
        p = card_lease.normalize_pci(pci)
        actor = self._standby_by_pci.get(p)
        if actor is None or self.card_lease is None:
            return None

        def _unload() -> tuple[bool, int | None, float | None]:
            ok, pid, pstart = actor.unload_and_verify_exit()
            if ok and self.shared_arena is not None:
                self.shared_arena.detach(actor.child_id)
            idx = self.standbys.index(actor) + 1
            self.router.forget(idx)
            actor.last_reason = "evicted_for_image" if ok else "evict_unload_failed"
            return ok, pid, pstart

        probe = (lambda: self._free_probe_fn(p)) if self._free_probe_fn is not None else None
        return self.card_lease.evict_standby_for_image(
            p,
            owner,
            need_mib,
            unload_fn=_unload,
            free_probe_fn=probe,
            cancel=cancel,
            say=say or self._say,
        )

    def consume_standby_image_reservation(self, token: card_lease.LeaseToken | None) -> None:
        if self.card_lease is not None and token is not None:
            self.card_lease.consume_standby_image_reservation(token)

    def return_standby_after_image(
        self, token: card_lease.LeaseToken | None, *, say: Callable[[str], None] | None = None,
    ) -> None:
        if self.card_lease is not None and token is not None:
            self.card_lease.return_standby_image(token, say=say or self._say)

    def slots_view(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if self.primary.engine is not None and hasattr(self.primary.engine, "slots_view"):
            for s in self.primary.engine.slots_view() or []:
                out.append({**s, "child_id": "E0", "pci": self.primary.pci})
        for st in self.standbys:
            if st.engine is not None and hasattr(st.engine, "slots_view"):
                for s in st.engine.slots_view() or []:
                    out.append({**s, "child_id": st.child_id, "pci": st.pci})
        return out

    def status_snapshot(self) -> list[dict[str, Any]]:
        """Per-child telemetry snapshot for `/metrics` and `/v1/status` (v2 §6.4)."""
        rows: list[dict[str, Any]] = []
        for actor in [self.primary, *self.standbys]:
            einfo = actor.info()
            lease_state = (
                self.card_lease.standby_state(actor.pci)
                if (self.card_lease is not None and actor.role == "standby")
                else (self.card_lease.classify(actor.pci) if self.card_lease is not None else "active")
            )
            rows.append({
                "generation": actor.topo_gen or int(einfo.get("topo_gen") or 0),
                "child_id": actor.child_id,
                "role": str(einfo.get("topo_role") or actor.role),
                "stage_pcis": str(einfo.get("stage_pcis") or actor.pci),
                "tp_degree": int(einfo.get("tp_degree") or 0),
                "transport": str(einfo.get("tp_transport") or einfo.get("sycl_backend") or "none"),
                "codec": str(einfo.get("tp_codec") or "fp32"),
                "pipeline_windows": int(einfo.get("pipeline_windows") or 0),
                "groups": int(einfo.get("batch_groups") or 1),
                "lease_state": lease_state or "unknown",
                "queue_ms": round(actor.estimate_eta_ms(0, 0, 1, include_wake=not actor.alive()), 1),
                "reason": actor.last_reason,
                "alive": actor.alive(),
                "active": actor.active_requests,
                "queued": actor.queued_requests,
            })
        return rows

    def _reap_zombie_procs(self, st: ChildActor) -> bool:
        """Poll any retained unverified-exit processes; return True iff none remain alive."""
        if not st._zombie_procs:
            return True
        still_alive: list[Any] = []
        for zp in st._zombie_procs:
            if zp.poll() is None:
                with contextlib.suppress(Exception):
                    zp.terminate()
                with contextlib.suppress(Exception):
                    zp.wait(timeout=2.0)
            if zp.poll() is None:
                still_alive.append(zp)
        st._zombie_procs = still_alive
        return not still_alive

    def has_unreclaimed_standbys(self) -> bool:
        """True if any standby child still holds an engine handle or unverified-exit process."""
        for st in self.standbys:
            if st.engine is not None or st._zombie_procs:
                return True
        return False

    def _teardown_standby(self, idx: int, st: ChildActor) -> bool:
        zombies_clear = self._reap_zombie_procs(st)
        if st.engine is None:
            return zombies_clear
        prev_gen = st.topo_gen
        ok, pid, pstart = st.unload_and_verify_exit()
        ok = ok and zombies_clear
        self.router.forget(idx)
        if self.card_lease is not None:
            if ok:
                self.card_lease.unregister_child(st.child_id, expected_topo_gen=prev_gen or None)
            self.card_lease.release_standby_replica(
                st.pci, st.child_id, prev_gen, verified_exited=ok, pid=pid, proc_start=pstart,
            )
        if ok:
            st.topo_gen = 0
            st.last_reason = "unloaded"
            if self.shared_arena is not None:
                self.shared_arena.detach(st.child_id)
        else:
            st.last_reason = "unload_failed_isolated"
        return ok

    def restart(self, tries: int = 3, *, topo_gen: int | None = None) -> None:
        if self.primary.engine is not None and hasattr(self.primary.engine, "restart"):
            if topo_gen is not None:
                self.primary.engine.restart(tries, topo_gen=topo_gen)
            else:
                self.primary.engine.restart(tries)
            self.primary.topo_gen = int(getattr(self.primary.engine, "topo_gen", 0) or 0)
            self.router.forget(0)

    def unload(self) -> None:
        failed: list[str] = []
        for idx, st in enumerate(self.standbys, start=1):
            if not self._teardown_standby(idx, st):
                failed.append(f"{st.child_id}({st.pci})")
        if self.primary.engine is not None and hasattr(self.primary.engine, "unload"):
            self.primary.engine.unload()
        if failed:
            from serve.server import EngineStuck
            raise EngineStuck(
                f"standby replica(s) did not exit cleanly during unload: {', '.join(failed)}"
            )

    def close(self) -> None:
        all_ok = True
        for idx, st in enumerate(self.standbys, start=1):
            if not self._teardown_standby(idx, st):
                all_ok = False
        if self.primary.engine is not None and hasattr(self.primary.engine, "close"):
            self.primary.engine.close()
        if self.shared_arena is not None:
            self.shared_arena.detach("E0")
            if all_ok:
                self.shared_arena.close()
        self.spool.cleanup()
