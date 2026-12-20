# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/deep_sleep.py - Native Deep Sleep (`POST /sleep` & `POST /wake`) for VRAM handoff without model reload.

Manages explicit state transitions (`awake` -> `sleeping` -> `asleep` -> `waking` -> `awake`) so another GPU consumer
(such as image generation, video tools, or an external service) can borrow the GPU's VRAM without tearing down the
server or forcing a cold disk reload of model weights:

  Level 1 ("vram", default):
    1. If the engine advertises native deep sleep (`INFO deep_sleep=1`), sends `SLEEP 1` / `WAKE` directly.
    2. Otherwise shrinks the elastic expert cache (`VRAM <target>`) and pauses any helper GPU (`HELPER off`) while
       keeping the engine process and host expert arena alive (zero model reload on `/wake`).
    3. If the engine has neither native sleep nor `--vram-elastic` (and `allow_unload` is true), saves the active
       conversation session when single-slot and unloads while preserving `KeptArena` in RAM when available.

  Level 2 ("full"):
    1. Uses native `SLEEP 2` when advertised (`INFO deep_sleep=1`).
    2. Otherwise saves the active conversation session (single-slot) and unloads the GPU process (keeping
       `KeptArena` in RAM when available so wake avoids disk re-read).

Incoming inference requests transparently wake a sleeping engine when `auto_wake` is enabled (the default), or receive
503 `GpuBusy` while held asleep with `auto_wake=false`.
"""
from __future__ import annotations

import contextlib
import os
import secrets
import threading
import time
from typing import Any

from serve import envvars, idle_watch, private_dir

AWAKE = "awake"
SLEEPING = "sleeping"
ASLEEP = "asleep"
WAKING = "waking"

LEVEL_VRAM = 1
LEVEL_FULL = 2

# Large target free-VRAM reserve (1 TiB, safe in int64 << 20) that tells `--vram-elastic` `VRAM <mib>` to shrink
# the expert cache all the way to its minimum floor without killing the engine process.
MAX_ELASTIC_RESERVE_MIB = 1 << 20
WAKE_GROW_WAIT_S = 5.0
BUSY_POLL_S = 0.1


def parse_sleep_level(value: Any) -> int:
    """Parse a sleep level: 1 / "vram" / "light" (default) or 2 / "full" / "deep"."""
    if value is None or value == "":
        return LEVEL_VRAM
    if isinstance(value, bool):
        raise ValueError('level must be 1 ("vram") or 2 ("full")')
    if isinstance(value, int):
        if value in (LEVEL_VRAM, LEVEL_FULL):
            return value
        raise ValueError('level must be 1 ("vram") or 2 ("full")')
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ("1", "vram", "light"):
            return LEVEL_VRAM
        if word in ("2", "full", "deep"):
            return LEVEL_FULL
    raise ValueError('level must be 1 ("vram") or 2 ("full")')


def auto_wake_setting(cfg: dict | None, env=None) -> bool:
    """Whether an incoming generation request wakes a sleeping engine (default True)."""
    raw = (envvars.get("DEEP_SLEEP_AUTO_WAKE", env=env) or "").strip().lower()
    if raw:
        if raw in ("0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
    v = (cfg or {}).get("deep_sleep_auto_wake")
    return True if v is None else bool(v)


def idle_sleep_setting(cfg: dict | None, cli_value: float | None = None, env=None) -> float:
    """Seconds of idle time before entering level-1 deep sleep (0 = off)."""
    if cli_value is not None:
        return max(0.0, float(cli_value))
    raw = (envvars.get("IDLE_SLEEP_S", env=env) or "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    v = (cfg or {}).get("idle_sleep_s")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return float(v)
    return 0.0


def _parallel_idle(eng: Any) -> bool:
    """Whether every batch slot of `eng` is idle and unowned."""
    if not getattr(eng, "batch", 0):
        return True
    cv = getattr(eng, "slot_cv", None)
    if cv is None:
        return not any(getattr(eng, "slot_busy", ()))
    with cv:
        busy = any(getattr(eng, "slot_busy", ()))
        claims = bool(getattr(eng, "slot_claims", ()))
        releasing = bool(getattr(eng, "slot_releasing", ()))
        return not (busy or claims or releasing)


def _supports_native_sleep(eng: Any) -> bool:
    info = getattr(eng, "info", None) or {}
    return str(info.get("deep_sleep")) == "1" and hasattr(eng, "sleep") and hasattr(eng, "wake")


def _cleanup_file(path: str | None) -> None:
    if path:
        with contextlib.suppress(OSError):
            os.unlink(path)


class DeepSleepController:
    """Thread-safe deep-sleep state machine bound to one `Service` instance."""

    def __init__(self, svc: Any, *, auto_wake: bool = True, idle_sleep_s: float = 0.0):
        self.svc = svc
        self._lock = threading.Lock()
        self.state: str = AWAKE
        self.level: int = 0
        self.mode: str | None = None
        self.auto_wake_default: bool = bool(auto_wake)
        self.auto_wake: bool = bool(auto_wake)
        self.idle_sleep_s: float = max(0.0, float(idle_sleep_s))
        self.slept_at: float | None = None
        self.woke_at: float | None = None
        self.wake_ms: float | None = None
        self.freed_mib: int | None = None
        self.vram_free_mib: int | None = None
        self.sleep_count: int = 0
        self.wake_count: int = 0
        self._prev_vram_reserve: int | None = None
        self._prev_vram_reserve_asked: bool = False
        self._helper_off: bool = False
        self._sleep_token: Any = None
        self._waking_gen: int = 0
        self._saved_session: str | None = None

    def is_asleep(self) -> bool:
        with self._lock:
            return self.state in (SLEEPING, ASLEEP)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": self.state,
                "asleep": self.state == ASLEEP,
                "level": self.level,
                "mode": self.mode,
                "auto_wake": self.auto_wake,
                "slept_at": int(self.slept_at) if self.slept_at is not None else None,
                "woke_at": int(self.woke_at) if self.woke_at is not None else None,
                "wake_ms": self.wake_ms,
                "freed_mib": self.freed_mib,
                "vram_free_mib": self.vram_free_mib,
                "sleep_count": self.sleep_count,
                "wake_count": self.wake_count,
            }

    def _acquire_exclusive(self, wait_s: float) -> tuple[bool, Any]:
        """Acquire `svc.fifo` (and parallel `ctl` when batched) only when no request is running or queued."""
        svc = self.svc
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            if svc.fifo.acquire(blocking=False):
                eng = svc.engine
                ctl = getattr(eng, "ctl", None) if getattr(eng, "batch", 0) else None
                ctl_held = False
                try:
                    with svc.status_lock:
                        active = bool(svc.status.get("busy") or svc.status.get("queued"))
                    if not active:
                        if ctl is not None:
                            ctl_held = ctl.acquire(blocking=False)
                            if ctl_held and _parallel_idle(eng):
                                return True, ctl
                        elif _parallel_idle(eng):
                            return True, None
                except BaseException:
                    if ctl_held and ctl is not None:
                        ctl.release()
                    svc.fifo.release()
                    raise
                if ctl_held and ctl is not None:
                    ctl.release()
                svc.fifo.release()
            left = deadline - time.monotonic()
            if left <= 0:
                return False, None
            time.sleep(min(BUSY_POLL_S, left))

    def _stop_vision_locked(self) -> None:
        svc = self.svc
        v = getattr(svc, "vision", None)
        if v is None:
            return
        if getattr(v, "elastic", False) and hasattr(svc, "_vision_release_locked"):
            svc._vision_release_locked("for deep sleep")
        elif hasattr(v, "unload"):
            v.unload()
            svc.vision_held = False

    def _save_session_for_sleep(self, eng: Any) -> str | None:
        batch = getattr(eng, "batch", 0)
        if not hasattr(eng, "session_file") or bool(batch):
            return None
        try:
            root = private_dir.folder("sleep")
            path = str(root / f"llm-sleep-{secrets.token_hex(6)}.bin")
        except OSError:
            return None
        try:
            r = eng.session_file("save", path)
            print(f"[xestrata] deep sleep: saved conversation ({r.get('tokens')} tokens) before unloading", flush=True)
            return path
        except Exception as e:  # noqa: BLE001 - sleeping still frees the GPU
            _cleanup_file(path)
            print(f"[xestrata] deep sleep: conversation not saved ({e}); continuing", flush=True)
            return None

    def sleep(
        self,
        level: Any = LEVEL_VRAM,
        *,
        wait_s: float = 0.0,
        reserve_mib: int | None = None,
        allow_unload: bool = True,
        auto_wake: bool | None = None,
        idle_for: float | None = None,
    ) -> dict[str, Any]:
        """Put the engine into deep sleep and release VRAM without discarding server state."""
        lvl = parse_sleep_level(level)
        if reserve_mib is not None and (isinstance(reserve_mib, bool) or not isinstance(reserve_mib, int)
                                        or reserve_mib < 0):
            raise ValueError("reserve_mib must be a whole number of MiB (0 or more)")
        if auto_wake is not None and not isinstance(auto_wake, bool):
            raise ValueError("auto_wake must be true or false")
        if not isinstance(allow_unload, bool):
            raise ValueError("allow_unload must be true or false")

        want_auto_wake = self.auto_wake_default if auto_wake is None else auto_wake

        with self._lock:
            if self.state == ASLEEP and lvl <= self.level:
                if auto_wake is not None:
                    self.auto_wake = auto_wake
                return {"status": "asleep", "already": True, **self._status_unlocked()}
            if self.state in (SLEEPING, WAKING):
                return {"status": "busy", **self._status_unlocked()}

        got, ctl = self._acquire_exclusive(wait_s)
        if not got:
            return {"status": "busy", **self.status()}

        svc = self.svc
        prev_state = AWAKE
        prev_level = 0
        prev_mode: str | None = None
        try:
            if idle_for is not None:
                last = float(getattr(svc, "last_request_at", None) or getattr(svc, "started_at", 0.0) or 0.0)
                if time.time() - last < idle_for:
                    return {"status": "busy", **self.status()}
            eng_chk = getattr(svc, "engine", None)
            if eng_chk is not None and hasattr(eng_chk, "has_active_activity") and eng_chk.has_active_activity():
                return {"status": "busy", **self.status()}

            with self._lock:
                if self.state == ASLEEP and lvl <= self.level:
                    if auto_wake is not None:
                        self.auto_wake = auto_wake
                    return {"status": "asleep", "already": True, **self._status_unlocked()}
                if self.state in (SLEEPING, WAKING):
                    return {"status": "busy", **self._status_unlocked()}
                prev_state, prev_level, prev_mode = self.state, self.level, self.mode
                if prev_state == AWAKE and not svc.loaded():
                    return {"status": "not loaded", **self._status_unlocked()}
                self.state = SLEEPING

            eng = svc.engine
            vram_before = svc.free_vram_mib() if hasattr(svc, "free_vram_mib") else None
            self._stop_vision_locked()

            out: dict[str, Any] = {}
            mode: str | None = None
            helper_off = self._helper_off
            sleep_token = self._sleep_token
            saved_session = self._saved_session
            prev_reserve = self._prev_vram_reserve if prev_state == ASLEEP else getattr(svc, "vram_reserve", None)
            prev_asked = (self._prev_vram_reserve_asked if prev_state == ASLEEP
                          else bool(getattr(svc, "vram_reserve_asked", False)))
            cl = getattr(svc, "card_lease", None)

            if _supports_native_sleep(eng) and svc.loaded():
                out = eng.sleep(lvl) or {}
                mode = "native"
            elif lvl == LEVEL_VRAM and hasattr(eng, "vram") and svc.loaded():
                if not helper_off:
                    if cl is not None:
                        hpci = cl.snapshot().helper_pci
                        if hpci and cl.snapshot().verified and cl.snapshot().helper_lendable == 1:
                            try:
                                sleep_token = cl.borrow_helper(
                                    hpci, "deep_sleep", internal_sleep=True, hold_fifo=True
                                )
                                helper_off = sleep_token is not None
                            except Exception:
                                pass
                    elif hasattr(eng, "helper"):
                        try:
                            eng.helper(False)
                            helper_off = True
                        except ValueError:
                            pass
                target = MAX_ELASTIC_RESERVE_MIB if reserve_mib is None else int(reserve_mib)
                try:
                    out = eng.vram(target) or {}
                    svc.vram_reserve = target
                    svc.vram_reserve_asked = True
                    mode = "vram_elastic"
                except ValueError as e:
                    if helper_off and not allow_unload:
                        mode = "helper_off"
                    elif not allow_unload:
                        raise ValueError(
                            f"engine cannot enter process-preserving deep sleep ({e}); "
                            "pass allow_unload=true or start with --vram-elastic"
                        ) from e
            if mode is None:
                if not allow_unload:
                    raise ValueError(
                        "level 2 deep sleep without unloading requires an engine with deep_sleep=1 "
                        "(or pass allow_unload=true)"
                    )
                if not hasattr(eng, "unload"):
                    raise ValueError("this engine cannot sleep or unload")
                if cl is not None:
                    ext_tokens = cl.active_token_count() - (1 if sleep_token is not None else 0)
                    if ext_tokens > 0:
                        with self._lock:
                            self.state = prev_state
                            self.level = prev_level
                            self.mode = prev_mode
                        return {"status": "busy", **self.status()}
                if svc.loaded():
                    if saved_session is None:
                        saved_session = self._save_session_for_sleep(eng)
                    if getattr(eng, "kept_arena", None) is not None:
                        eng.unload(keep_arena=True)
                        mode = "arena_unload"
                    else:
                        eng.unload()
                        mode = "unload"
                    helper_off = False
                    sleep_token = None
                else:
                    mode = prev_mode or "unload"

            vram_after = out.get("vram_free_mib")
            if vram_after is None and hasattr(svc, "free_vram_mib"):
                vram_after = svc.free_vram_mib()
            freed = out.get("freed_mib")
            if freed is None and isinstance(vram_before, (int, float)) and isinstance(vram_after, (int, float)):
                freed = max(0, int(vram_after) - int(vram_before))

            with self._lock:
                self.state = ASLEEP
                self.level = lvl
                self.mode = mode
                self.auto_wake = want_auto_wake
                self.slept_at = time.time()
                self.freed_mib = int(freed) if isinstance(freed, (int, float)) else None
                self.vram_free_mib = int(vram_after) if isinstance(vram_after, (int, float)) else None
                self.sleep_count += 1
                self._prev_vram_reserve = prev_reserve
                self._prev_vram_reserve_asked = prev_asked
                self._helper_off = helper_off
                self._sleep_token = sleep_token
                self._saved_session = saved_session
                snap = self._status_unlocked()

            freed_txt = f", freed {snap['freed_mib']} MiB" if snap["freed_mib"] is not None else ""
            print(f"[xestrata] deep sleep: level {lvl} ({mode}{freed_txt}, auto_wake={want_auto_wake})", flush=True)
            return {"status": "asleep", "already": False, **snap}
        except BaseException:
            with self._lock:
                self.state = prev_state
                self.level = prev_level
                self.mode = prev_mode
            raise
        finally:
            if ctl is not None:
                ctl.release()
            svc.fifo.release()

    def _status_unlocked(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "asleep": self.state == ASLEEP,
            "level": self.level,
            "mode": self.mode,
            "auto_wake": self.auto_wake,
            "slept_at": int(self.slept_at) if self.slept_at is not None else None,
            "woke_at": int(self.woke_at) if self.woke_at is not None else None,
            "wake_ms": self.wake_ms,
            "freed_mib": self.freed_mib,
            "vram_free_mib": self.vram_free_mib,
            "sleep_count": self.sleep_count,
            "wake_count": self.wake_count,
        }

    def wake(self, *, reason: str = "api", hold_fifo: bool = False) -> dict[str, Any]:
        """Wake the engine from deep sleep and restore its VRAM allocation and conversation state (v5 §5.2.1, §5.3.3).
        Never acquires `eng.ctl` prior to calling `svc.ensure_loaded()` (no `hold_ctl` deadlock with PreDrain)."""
        with self._lock:
            if self.state == AWAKE:
                return {"status": "awake", "already": True, **self._status_unlocked()}
            if self.state in (SLEEPING, WAKING):
                return {"status": "busy", **self._status_unlocked()}

        svc = self.svc
        acquired_fifo = False
        if not hold_fifo:
            acquired_fifo = svc.fifo.acquire(timeout=getattr(svc, "vram_wait_s", 300.0))
            if not acquired_fifo:
                return {"status": "busy", **self.status()}
        try:
            return self.wake_restore(hold_fifo=True, reason=reason)
        finally:
            if acquired_fifo:
                svc.fifo.release()

    def wake_restore(self, *, hold_fifo: bool, reason: str = "api") -> dict[str, Any]:
        """Restore sleeping engine under held `svc.fifo` (never `hold_ctl`), carrying a monotonic `waking_gen`."""
        svc = self.svc
        eng = svc.engine
        cl = getattr(svc, "card_lease", None)
        with self._lock:
            if self.state == AWAKE:
                return {"status": "awake", "already": True, **self._status_unlocked()}
            mode = self.mode
            prev_reserve = self._prev_vram_reserve
            prev_asked = self._prev_vram_reserve_asked
            helper_off = self._helper_off
            sleep_token = self._sleep_token
            saved_session = self._saved_session
            self._saved_session = None
            self._waking_gen += 1
            waking_gen = self._waking_gen
            self.state = WAKING

        t0 = time.perf_counter()
        out: dict[str, Any] = {}
        try:
            try:
                if mode == "native" and svc.loaded() and hasattr(eng, "wake"):
                    ctl = getattr(eng, "ctl", None) if getattr(eng, "batch", 0) else None
                    if ctl is not None and not ctl.acquire(timeout=getattr(svc, "vram_wait_s", 300.0)):
                        with self._lock:
                            self.state = ASLEEP
                        return {"status": "busy", **self.status()}
                    try:
                        out = eng.wake() or {}
                    finally:
                        if ctl is not None:
                            ctl.release()
                elif mode in ("vram_elastic", "helper_off") and svc.loaded():
                    svc.vram_reserve = prev_reserve
                    svc.vram_reserve_asked = prev_asked
                    if mode == "vram_elastic" and hasattr(eng, "vram"):
                        ctl = getattr(eng, "ctl", None) if getattr(eng, "batch", 0) else None
                        if ctl is not None and not ctl.acquire(timeout=getattr(svc, "vram_wait_s", 300.0)):
                            with self._lock:
                                self.state = ASLEEP
                            return {"status": "busy", **self.status()}
                        try:
                            restore_reserve = prev_reserve if prev_asked else None
                            out = self._grow_back_elastic(eng, restore_reserve)
                        finally:
                            if ctl is not None:
                                ctl.release()
                    if sleep_token is not None and cl is not None:
                        hpci = sleep_token.pci
                        cl.return_helper(sleep_token)
                        # Reopen helper only if no external borrower still holds a token; otherwise primary runs alone.
                        if cl.active_token_count(hpci) == 0:
                            cl.reopen_helper(hpci, waking_gen=waking_gen, hold_fifo=hold_fifo)
                    elif helper_off and hasattr(eng, "helper") and cl is None:
                        try:
                            eng.helper(True)
                        except ValueError as e:
                            print(f"[xestrata] deep sleep wake: helper GPU did not refill ({e})", flush=True)
                else:
                    # Restart / unload recovery: NEVER hold eng.ctl across PreDrain ensure_loaded() (v5 §5.2.1).
                    svc.vram_reserve = prev_reserve
                    svc.vram_reserve_asked = prev_asked
                    svc.ensure_loaded()
                    if saved_session and hasattr(eng, "session_file") and not getattr(eng, "batch", 0):
                        try:
                            r = eng.session_file("restore", saved_session)
                            print(f"[xestrata] deep sleep wake: restored conversation ({r.get('tokens')} tokens)",
                                  flush=True)
                        except Exception as e:  # noqa: BLE001 - awake engine still serves requests
                            print(f"[xestrata] deep sleep wake: conversation not restored ({e}); "
                                  "the next request reads its prompt again", flush=True)
            finally:
                _cleanup_file(saved_session)

            wake_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            vram_free = out.get("vram_free_mib")
            if vram_free is None and hasattr(svc, "free_vram_mib"):
                vram_free = svc.free_vram_mib()
            with self._lock:
                if self._waking_gen == waking_gen:
                    self.state = AWAKE
                    self.level = 0
                    self.mode = None
                    self._helper_off = False
                    self._sleep_token = None
                    self.woke_at = time.time()
                    self.wake_ms = wake_ms
                    self.vram_free_mib = int(vram_free) if isinstance(vram_free, (int, float)) else None
                    self.wake_count += 1
                snap = self._status_unlocked()
            svc.last_request_at = time.time()
            if cl is not None:
                cl.notify_vram_freed(getattr(svc, "gpu_pci", None))
            print(f"[xestrata] deep sleep wake ({reason}): awake in {wake_ms:.1f} ms", flush=True)
            return {"status": "awake", "already": False, **snap}
        except BaseException:
            with self._lock:
                if self._waking_gen == waking_gen:
                    self.state = AWAKE if svc.loaded() else ASLEEP
                    if self.state == AWAKE:
                        self.level = 0
                        self.mode = None
                        self._helper_off = False
                        self._sleep_token = None
                leftover = self._saved_session
                self._saved_session = None
            _cleanup_file(leftover)
            raise

    @staticmethod
    def _grow_back_elastic(eng: Any, reserve: int | None) -> dict[str, Any]:
        """Grow the elastic expert cache back to its pre-sleep reserve, tolerating brief driver counter lag."""
        end = time.monotonic() + WAKE_GROW_WAIT_S
        out: dict[str, Any] = {}
        while True:
            try:
                out = eng.vram(reserve) or {}
                slots = out.get("expert_slots")
                full = out.get("expert_slots_full")
                if not isinstance(slots, int) or not isinstance(full, int) or full <= 0 or slots >= full:
                    return out
            except ValueError as e:
                print(f"[xestrata] deep sleep wake: expert cache did not grow back ({e})", flush=True)
                return out
            if time.monotonic() >= end:
                return out
            time.sleep(0.25)

    def before_request(self, *, hold_fifo: bool = False) -> None:
        """Called before a generation request runs: auto-wakes or raises GpuBusy when held asleep."""
        with self._lock:
            if self.state in (AWAKE, WAKING):
                return
            allow_auto = self.auto_wake
            st = self.state
        if not allow_auto:
            from serve.server import GpuBusy
            raise GpuBusy(
                f"the model is in deep sleep ({st}); call POST /wake to resume",
                retry_after=5,
            )
        r = self.wake(reason="request", hold_fifo=hold_fifo)
        if r.get("status") == "busy":
            from serve.server import GpuBusy
            raise GpuBusy("the model is transitioning sleep state; retry shortly", retry_after=2)

    def on_unload(self) -> None:
        """Reset deep-sleep state when the engine is explicitly unloaded."""
        with self._lock:
            saved = self._saved_session
            self._saved_session = None
            self.state = AWAKE
            self.level = 0
            self.mode = None
            self._helper_off = False
            self._sleep_token = None
        _cleanup_file(saved)

    def start_idle_sleep(self) -> None:
        """Start periodic idle deep sleep when `idle_sleep_s > 0`."""
        if self.idle_sleep_s <= 0:
            return
        print(f"[xestrata] deep sleep: the model enters VRAM sleep after {self.idle_sleep_s:g} s idle", flush=True)

        def check():
            if self.is_asleep():
                return
            try:
                self.sleep(LEVEL_VRAM, idle_for=self.idle_sleep_s)
            except Exception as e:  # noqa: BLE001 - retried on the next tick
                print(f"[xestrata] idle deep sleep: {e}", flush=True)

        idle_watch.watch.add(max(1.0, min(30.0, self.idle_sleep_s / 4)), check, repeat=True)
