# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/card_lease.py - Verified topology snapshot, admission gate, TurnGuard, and 6-state CardLeaseManager.

Implements the single reservation authority for GPU topology & Helper lending (v5 §5.1–§5.4):
  - Exclusive 8-key INFO parsing/validation and `XESTRATA_TOPO_GEN` binding (no silent legacy merge).
  - `legacy_unverified_topology` safe mode for pre-8-key binaries, ReplicaEngine/SplitEngine, and test fakes.
  - Strict lock hierarchy `svc.fifo -> engine.ctl -> models.gpu` (ascending PCI), with leaf `lease_mu` never
    acquiring external locks or blocking on I/O.
  - Priority-reacquire `FifoGate` / `TurnGuard` with same-start PreDrain coalescing.
  - Strict 1-line `HELPER off|on topo_gen=G req_seq=Q` protocol with 6-state Helper lease
    (`OPEN`, `CLOSING`, `LOANED`, `REOPENING`, `NO_ROOM`, `UNKNOWN`) and `Isolated` quarantine.
"""
from __future__ import annotations

import contextlib
import dataclasses
import re
import threading
import time
import uuid
from typing import Any, Callable

from serve import idle_watch, vram_ledger

# Mandatory 8 topology INFO keys emitted by engines before READY (v5 §3.4, §5.1).
TOPO_INFO_KEYS: tuple[str, ...] = (
    "topo_role",
    "stage_pcis",
    "helper_pcis",
    "helper_pci",
    "helper_lendable",
    "helper_mib",
    "helper_fixed_mib",
    "topo_gen",
)
TOPO_INFO_KEY_SET: frozenset[str] = frozenset(TOPO_INFO_KEYS)

# §5.1 card classification states.
CLASS_PRE_DRAIN = "PreDrain"
CLASS_SEPARATE_FREE = "SeparateFree"
CLASS_SEPARATE_HELPER = "HelperOpen"
CLASS_SHARED_STAGE = "SharedStage"
CLASS_SERIAL_IMAGE = "SerialImage"
CLASS_ISOLATED = "Isolated"

# §5.3.2 6-state Helper lease states.
LEASE_OPEN = "OPEN"
LEASE_CLOSING = "CLOSING"
LEASE_LOANED = "LOANED"
LEASE_REOPENING = "REOPENING"
LEASE_NO_ROOM = "NO_ROOM"
LEASE_UNKNOWN = "UNKNOWN"

# v2 §5.6 8-state Standby/Elastic secondary card lifecycle states (B21, B22).
STANDBY_FREE = "STANDBY_FREE"
REPLICA_WAKING = "REPLICA_WAKING"
REPLICA_OPEN = "REPLICA_OPEN"
REPLICA_DRAINING = "REPLICA_DRAINING"
IMAGE_RESERVING = "IMAGE_RESERVING"
REPLICA_LOANED = "REPLICA_LOANED"
RETURNING = "RETURNING"
STANDBY_ISOLATED = "ISOLATED"

REOPEN_DELAY_S = 2.0
NO_ROOM_POLL_S = 30.0
NO_ROOM_MIN_DELTA_MIB = 32

_PCI_FULL_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")
_PCI_SHORT_RE = re.compile(r"^[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")
_UINT_RE = re.compile(r"^[0-9]+$")


class LeaseError(RuntimeError):
    """Base error for CardLeaseManager failures."""


class HelperRefused(LeaseError):
    """Engine explicitly refused `HELPER off` while guaranteeing the prior OPEN state remains intact."""


class TopologyIsolated(LeaseError):
    """Topology or Helper state could not be verified and has been quarantined to Isolated."""


def normalize_pci(raw: Any) -> str:
    """Normalize a PCI address to lowercase `dddd:bb:dd.f`, or return '' if invalid."""
    if raw is None:
        return ""
    s = str(raw).strip().lower()
    if not s or s == "none":
        return ""
    if _PCI_FULL_RE.fullmatch(s):
        return s
    if _PCI_SHORT_RE.fullmatch(s):
        return "0000:" + s
    return ""


def parse_info_line_checked(line: str) -> tuple[dict[str, Any], list[str]]:
    """Parse one `INFO k=v ...` line, detecting duplicate keys before dictionary construction (v5 §5.1)."""
    parsed: dict[str, Any] = {}
    dups: list[str] = []
    if not line.startswith("INFO "):
        return parsed, dups
    for kv in line.split()[1:]:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            continue
        if k in parsed:
            dups.append(k)
            continue
        parsed[k] = int(v) if (v.lstrip("-").isdigit() and v != "-") else v
    return parsed, dups


def _parse_pci_list(raw: Any) -> tuple[bool, tuple[str, ...]]:
    """Parse a comma-separated PCI list or `'none'`. Rejects empty items, mixed `none`, invalid or duplicate PCIs."""
    if raw is None:
        return False, ()
    s = str(raw).strip().lower()
    if s == "none":
        return True, ()
    if not s:
        return False, ()
    parts = s.split(",")
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        if not p or p == "none":
            return False, ()
        norm = normalize_pci(p)
        if not norm or norm in seen:
            return False, ()
        seen.add(norm)
        out.append(norm)
    return True, tuple(out)


def _parse_nonneg_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    s = str(raw).strip()
    if not _UINT_RE.fullmatch(s):
        return None
    return int(s)


@dataclasses.dataclass(frozen=True)
class TopoSnapshot:
    verified: bool = False
    legacy_unverified: bool = False
    isolated: bool = False
    error_reason: str = ""
    topo_role: str = ""
    stage_pcis: tuple[str, ...] = ()
    helper_pcis: tuple[str, ...] = ()
    helper_pci: str = ""
    helper_lendable: int = 0
    helper_mib: int = 0
    helper_fixed_mib: int = 0
    topo_gen: int = 0
    tp_degree: int = 0
    pid: int | None = None
    proc_start: float | None = None

    @property
    def active_pcis(self) -> frozenset[str]:
        return frozenset(self.stage_pcis) | frozenset(self.helper_pcis)

    def classify(self, pci: str) -> str:
        """Classify managed PCI `pci` per v5 §5.1."""
        p = normalize_pci(pci)
        if self.legacy_unverified:
            return CLASS_SHARED_STAGE
        if self.isolated or not self.verified or not p:
            return CLASS_ISOLATED
        in_s = p in self.stage_pcis
        in_h = p in self.helper_pcis
        if not in_s and not in_h:
            return CLASS_SEPARATE_FREE
        if in_h and len(self.helper_pcis) == 1 and self.topo_role == "helper" and self.helper_lendable == 1:
            return CLASS_SEPARATE_HELPER
        return CLASS_SHARED_STAGE


def validate_topo_info(
    info: dict[str, Any],
    *,
    expected_topo_gen: int,
    duplicate_keys: list[str] | None = None,
    known_pcis: set[str] | None = None,
    configured_pcis: set[str] | None = None,
    legacy_binary: bool = False,
    pid: int | None = None,
    proc_start: float | None = None,
) -> TopoSnapshot:
    """Validate the 8 mandatory topology INFO keys strictly against v5 §5.1."""
    present = [k for k in TOPO_INFO_KEYS if k in info]
    if not present and legacy_binary:
        return TopoSnapshot(
            verified=False,
            legacy_unverified=True,
            isolated=False,
            topo_gen=int(expected_topo_gen),
            pid=pid,
            proc_start=proc_start,
        )

    def bad(reason: str) -> TopoSnapshot:
        return TopoSnapshot(
            verified=False,
            legacy_unverified=False,
            isolated=True,
            error_reason=reason,
            topo_gen=int(expected_topo_gen),
            pid=pid,
            proc_start=proc_start,
        )

    if duplicate_keys:
        dup_topo = [k for k in duplicate_keys if k in TOPO_INFO_KEY_SET]
        if dup_topo:
            return bad(f"duplicate topology INFO key(s): {', '.join(dup_topo)}")
        return bad(f"duplicate INFO key(s): {', '.join(duplicate_keys)}")

    missing = [k for k in TOPO_INFO_KEYS if k not in info]
    if missing:
        return bad(f"missing topology INFO key(s): {', '.join(missing)}")

    role = str(info["topo_role"]).strip().lower()
    if role not in ("alone", "helper", "split", "cpu", "tp"):
        return bad(f"unknown topo_role={info['topo_role']!r}")

    ok_s, stage_pcis = _parse_pci_list(info["stage_pcis"])
    if not ok_s:
        return bad(f"invalid stage_pcis={info['stage_pcis']!r}")
    ok_h, helper_pcis = _parse_pci_list(info["helper_pcis"])
    if not ok_h:
        return bad(f"invalid helper_pcis={info['helper_pcis']!r}")

    raw_hpci = str(info["helper_pci"]).strip().lower()
    if raw_hpci == "none":
        helper_pci = ""
    else:
        helper_pci = normalize_pci(raw_hpci)
        if not helper_pci:
            return bad(f"invalid helper_pci={info['helper_pci']!r}")

    if helper_pcis:
        if helper_pci != helper_pcis[0]:
            return bad(f"helper_pci={raw_hpci!r} does not match helper_pcis[0]={helper_pcis[0]!r}")
    elif helper_pci:
        return bad(f"helper_pci={raw_hpci!r} must be 'none' when helper_pcis is empty")

    if set(stage_pcis) & set(helper_pcis):
        return bad("stage_pcis and helper_pcis overlap")

    lendable = _parse_nonneg_int(info["helper_lendable"])
    if lendable not in (0, 1):
        return bad(f"invalid helper_lendable={info['helper_lendable']!r}")
    helper_mib = _parse_nonneg_int(info["helper_mib"])
    if helper_mib is None:
        return bad(f"invalid helper_mib={info['helper_mib']!r}")
    helper_fixed_mib = _parse_nonneg_int(info["helper_fixed_mib"])
    if helper_fixed_mib is None:
        return bad(f"invalid helper_fixed_mib={info['helper_fixed_mib']!r}")
    topo_gen = _parse_nonneg_int(info["topo_gen"])
    if topo_gen is None or topo_gen <= 0:
        return bad(f"invalid topo_gen={info['topo_gen']!r}")
    if expected_topo_gen > 0 and topo_gen != int(expected_topo_gen):
        return bad(f"topo_gen mismatch: got {topo_gen}, expected {expected_topo_gen}")

    # Role invariants (v5 §5.1 + v2 §5.1 B17).
    tp_degree = 0
    if "tp_degree" in info:
        parsed_tp = _parse_nonneg_int(info["tp_degree"])
        if parsed_tp is None:
            return bad(f"invalid tp_degree={info['tp_degree']!r}")
        tp_degree = parsed_tp

    if role == "cpu":
        if stage_pcis or helper_pcis:
            return bad("topo_role=cpu requires empty stage_pcis and helper_pcis")
        if tp_degree != 0:
            return bad(f"topo_role=cpu requires tp_degree=0 (got {tp_degree})")
    elif role == "alone":
        if len(stage_pcis) != 1 or helper_pcis:
            return bad(f"topo_role=alone requires 1 stage and 0 helpers "
                       f"(got S={len(stage_pcis)}, H={len(helper_pcis)})")
        if tp_degree != 0:
            return bad(f"topo_role=alone requires tp_degree=0 (got {tp_degree})")
    elif role == "helper":
        if len(stage_pcis) != 1 or not helper_pcis:
            return bad(f"topo_role=helper requires 1 stage and >=1 helper "
                       f"(got S={len(stage_pcis)}, H={len(helper_pcis)})")
        if tp_degree != 0:
            return bad(f"topo_role=helper requires tp_degree=0 (got {tp_degree})")
    elif role == "split":
        if len(stage_pcis) < 2:
            return bad(f"topo_role=split requires >=2 stages (got S={len(stage_pcis)})")
        if tp_degree != 0:
            return bad(f"topo_role=split requires tp_degree=0 (got {tp_degree})")
    elif role == "tp":
        if tp_degree not in (2, 4):
            return bad(f"topo_role=tp requires tp_degree in (2, 4) (got {tp_degree!r})")
        if len(stage_pcis) != tp_degree:
            return bad(f"topo_role=tp with tp_degree={tp_degree} requires {tp_degree} distinct stage_pcis "
                       f"(got S={len(stage_pcis)})")
        if helper_pcis or helper_pci or lendable != 0 or helper_mib != 0 or helper_fixed_mib != 0:
            return bad("topo_role=tp forbids helpers and requires helper_lendable=0, helper_mib=0, helper_fixed_mib=0")

    if lendable == 1 and not (role == "helper" and len(helper_pcis) == 1):
        return bad("helper_lendable=1 requires topo_role=helper and exactly 1 helper PCI")
    if helper_pcis and helper_mib <= 0:
        return bad("non-empty helper_pcis requires positive helper_mib")
    if not helper_pcis and helper_mib != 0:
        return bad("empty helper_pcis requires helper_mib=0")

    all_reported = set(stage_pcis) | set(helper_pcis)
    if known_pcis:
        norm_known = {normalize_pci(p) for p in known_pcis if normalize_pci(p)}
        unknown = all_reported - norm_known
        if unknown:
            return bad(f"unknown PCI(s) not in OS enumeration: {', '.join(sorted(unknown))}")
    if configured_pcis:
        norm_cfg = {normalize_pci(p) for p in configured_pcis if normalize_pci(p)}
        unreserved = all_reported - norm_cfg
        if unreserved:
            return bad(f"unreserved PCI(s) outside configured_pcis: {', '.join(sorted(unreserved))}")

    return TopoSnapshot(
        verified=True,
        legacy_unverified=False,
        isolated=False,
        error_reason="",
        topo_role=role,
        stage_pcis=stage_pcis,
        helper_pcis=helper_pcis,
        helper_pci=helper_pci,
        helper_lendable=lendable,
        helper_mib=helper_mib,
        helper_fixed_mib=helper_fixed_mib,
        topo_gen=topo_gen,
        tp_degree=tp_degree,
        pid=pid,
        proc_start=proc_start,
    )


def format_helper_cmd(direction: str, topo_gen: int, req_seq: int) -> str:
    """Format the strict 1-line `HELPER` command (v5 §5.3.1)."""
    if direction not in ("off", "on"):
        raise ValueError(f"invalid HELPER direction: {direction!r}")
    if int(topo_gen) <= 0 or int(req_seq) <= 0:
        raise ValueError("topo_gen and req_seq must be positive integers")
    return f"HELPER {direction} topo_gen={int(topo_gen)} req_seq={int(req_seq)}\n"


@dataclasses.dataclass(frozen=True)
class HelperReply:
    ok: bool
    protocol_error: bool = False
    direction: str = ""
    topo_gen: int = 0
    req_seq: int = 0
    status: str = ""       # "off" | "open" | "no_room"
    code: str = ""         # "refused" | "error" | "unknown"
    experts: int = 0
    vram_free_mib: int = 0
    held_mib: int = 0
    ms: int = 0
    reason: str = ""


def parse_helper_reply(
    line: str,
    expected_direction: str,
    expected_gen: int,
    expected_seq: int,
    *,
    max_experts: int | None = None,
    max_mib: int | None = None,
) -> HelperReply:
    """Strictly parse a single `HELPER` or `ERR HELPER` reply line (v5 §5.3.1)."""
    raw = line.rstrip("\r\n")
    if not raw or "  " in raw or raw != raw.strip():
        return HelperReply(ok=False, protocol_error=True, reason=f"malformed whitespace in HELPER reply: {raw!r}")
    parts = raw.split(" ")

    def parse_kv(tok: str, key: str) -> str | None:
        k, sep, v = tok.partition("=")
        if not sep or k != key or not v:
            return None
        return v

    if parts[0] == "ERR":
        if len(parts) != 6 or parts[1] != "HELPER":
            return HelperReply(ok=False, protocol_error=True, reason=f"unexpected ERR HELPER syntax: {raw!r}")
        d = parts[2]
        gv = parse_kv(parts[3], "topo_gen")
        qv = parse_kv(parts[4], "req_seq")
        cv = parse_kv(parts[5], "code")
        if d != expected_direction or gv is None or qv is None or cv not in ("refused", "error", "unknown"):
            return HelperReply(ok=False, protocol_error=True, reason=f"mismatched ERR HELPER fields: {raw!r}")
        g = _parse_nonneg_int(gv)
        q = _parse_nonneg_int(qv)
        if g != int(expected_gen) or q != int(expected_seq) or g is None or g <= 0 or q is None or q <= 0:
            return HelperReply(ok=False, protocol_error=True, reason=f"mismatched ERR HELPER gen/seq: {raw!r}")
        return HelperReply(ok=False, protocol_error=False, direction=d, topo_gen=g, req_seq=q, code=cv, reason=raw)

    if parts[0] == "HELPER":
        if len(parts) != 9:
            return HelperReply(ok=False, protocol_error=True, reason=f"unexpected HELPER reply token count: {raw!r}")
        d = parts[1]
        gv = parse_kv(parts[2], "topo_gen")
        qv = parse_kv(parts[3], "req_seq")
        sv = parse_kv(parts[4], "status")
        nv = parse_kv(parts[5], "experts")
        fv = parse_kv(parts[6], "vram_free_mib")
        hv = parse_kv(parts[7], "held_mib")
        mv = parse_kv(parts[8], "ms")
        if d != expected_direction or None in (gv, qv, sv, nv, fv, hv, mv):
            return HelperReply(ok=False, protocol_error=True, reason=f"invalid HELPER reply fields: {raw!r}")
        g = _parse_nonneg_int(gv)
        q = _parse_nonneg_int(qv)
        n = _parse_nonneg_int(nv)
        f = _parse_nonneg_int(fv)
        h = _parse_nonneg_int(hv)
        m = _parse_nonneg_int(mv)
        if None in (g, q, n, f, h, m) or g != int(expected_gen) or q != int(expected_seq) or g <= 0 or q <= 0:
            return HelperReply(ok=False, protocol_error=True, reason=f"mismatched HELPER reply integers: {raw!r}")
        assert g is not None and q is not None and n is not None and f is not None and h is not None and m is not None
        if sv == "off":
            if d != "off" or n != 0 or h != 0:
                return HelperReply(ok=False, protocol_error=True, reason=f"non-zero off reply: {raw!r}")
        elif sv == "open":
            if d != "on" or n <= 0 or h <= 0:
                return HelperReply(ok=False, protocol_error=True, reason=f"non-positive open reply: {raw!r}")
        elif sv == "no_room":
            if d != "on" or n != 0 or h != 0:
                return HelperReply(ok=False, protocol_error=True, reason=f"non-zero no_room reply: {raw!r}")
        else:
            return HelperReply(ok=False, protocol_error=True, reason=f"unknown HELPER status {sv!r}: {raw!r}")
        if max_experts is not None and max_experts > 0 and n > max_experts:
            return HelperReply(ok=False, protocol_error=True, reason=f"experts {n} exceeds bound {max_experts}")
        if max_mib is not None and max_mib > 0 and h > max_mib:
            return HelperReply(ok=False, protocol_error=True, reason=f"held_mib {h} exceeds bound {max_mib}")
        return HelperReply(
            ok=True,
            protocol_error=False,
            direction=d,
            topo_gen=g,
            req_seq=q,
            status=sv,
            experts=n,
            vram_free_mib=f,
            held_mib=h,
            ms=m,
        )

    return HelperReply(ok=False, protocol_error=True, reason=f"unrecognized HELPER reply: {raw!r}")


class FifoGate:
    """Short entrance gate around `svc.fifo` supporting priority reacquire for `TurnGuard` (v5 §5.2.1).

    The underlying `svc.fifo` lock object remains intact so existing unit tests (`with svc.fifo:`) continue
    to work unchanged. Entrance mutex `_mu` NEVER blocks on `fifo.acquire()` and NEVER nests with `lease_mu`.
    """

    def __init__(self, fifo: threading.Lock):
        self._fifo = fifo
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self._priority_tid: int | None = None
        self._closed_by: int | None = None

    def acquire(self, *, timeout: float | None = None, cancel: threading.Event | None = None,
                priority: bool = False) -> bool:
        tid = threading.get_ident()
        deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._mu:
                blocked = (
                    (self._priority_tid is not None and self._priority_tid != tid)
                    or (self._closed_by is not None and self._closed_by != tid and not priority)
                )
                if not blocked:
                    if self._fifo.acquire(blocking=False):
                        if self._priority_tid == tid:
                            self._priority_tid = None
                            self._cv.notify_all()
                        return True
            if cancel is not None and cancel.is_set():
                return False
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                wait_s = min(0.02, rem)
            else:
                wait_s = 0.02
            with self._mu:
                self._cv.wait(timeout=wait_s)

    def release(self) -> None:
        self._fifo.release()
        with self._mu:
            self._cv.notify_all()

    def set_priority_owner(self, tid: int | None) -> None:
        with self._mu:
            self._priority_tid = tid
            self._cv.notify_all()

    def set_closed_owner(self, tid: int | None) -> None:
        with self._mu:
            self._closed_by = tid
            self._cv.notify_all()


class TurnGuard:
    """Single owner of a caller's held `svc.fifo` during `ensure_loaded(hold_fifo=True)` (v5 §5.2.1).

    Allows temporarily releasing `svc.fifo` while reserving a priority-reacquire slot, and guarantees in
    `restore()` / `__exit__` that `svc.fifo` is reacquired with priority before returning or propagating
    any exception.
    """

    def __init__(self, gate: FifoGate, *, owned: bool = True):
        self._gate = gate
        self.owned = bool(owned)
        self._tid = threading.get_ident()
        self._priority_reserved = False

    def release_temporarily(self, *, reserve_priority: bool = True) -> None:
        if not self.owned:
            return
        if reserve_priority:
            self._gate.set_priority_owner(self._tid)
            self._priority_reserved = True
        else:
            if self._priority_reserved:
                self._gate.set_priority_owner(None)
                self._priority_reserved = False
        self.owned = False
        self._gate.release()

    def restore(self) -> None:
        if self.owned:
            if self._priority_reserved:
                self._gate.set_priority_owner(None)
                self._priority_reserved = False
            return
        # Wait until fifo is free; when priority_reserved is set, no new waiter can take fifo ahead of us.
        ok = self._gate.acquire(timeout=None, priority=self._priority_reserved)
        if not ok:
            if self._priority_reserved:
                self._gate.set_priority_owner(None)
                self._priority_reserved = False
            raise TopologyIsolated("TurnGuard failed to restore fifo ownership")
        self.owned = True
        self._priority_reserved = False

    def release_final(self) -> None:
        if self._priority_reserved:
            self._gate.set_priority_owner(None)
            self._priority_reserved = False
        if self.owned:
            self.owned = False
            self._gate.release()


@dataclasses.dataclass(frozen=True)
class LeaseToken:
    token_id: str
    pci: str
    topo_gen: int
    pid: int | None
    proc_start: float | None
    owner: str
    internal_sleep: bool = False
    noop_free: bool = False


@dataclasses.dataclass
class _HelperSlot:
    pci: str
    state: str = LEASE_OPEN
    topo_gen: int = 0
    pid: int | None = None
    proc_start: float | None = None
    active_tokens: dict[str, LeaseToken] = dataclasses.field(default_factory=dict)
    reopen_nonce: int = 0
    held_mib: int = 0
    fixed_mib: int = 0
    experts: int = 0
    ledger_entry_id: str | None = None
    last_no_room_free_mib: int | None = None
    last_return_mono: float = 0.0
    card_env: dict[str, str] | None = None
    timings: dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class ChildRecord:
    """Multi-child topology & process identity record tracked by CardLeaseManager v2 (v2 §5.1, B17)."""
    child_id: str
    pid: int | None = None
    proc_start: float | None = None
    topo_gen: int = 0
    attempt: int = 0
    stage_pcis: tuple[str, ...] = ()
    helper_pcis: tuple[str, ...] = ()
    topo_role: str = ""
    tp_degree: int = 0
    state: str = "IDLE"
    snapshot: TopoSnapshot | None = None


@dataclasses.dataclass
class StandbySlot:
    """8-state lifecycle slot for an Elastic secondary GPU (`STANDBY_FREE`..`ISOLATED`; v2 §5.6, B21, B22)."""
    pci: str
    state: str = STANDBY_FREE
    child_id: str = ""
    topo_gen: int = 0
    nonce: int = 0
    wake_nonce: int = 0
    wake_ticket_id: str | None = None
    pid: int | None = None
    proc_start: float | None = None
    owner: str = ""
    active_tokens: dict[str, LeaseToken] = dataclasses.field(default_factory=dict)
    image_waiting: bool = False
    image_reserve_eid: str | None = None
    replica_ledger_eid: str | None = None
    held_mib: int = 0
    card_env: dict[str, str] | None = None
    last_return_mono: float = 0.0
    isolated_reason: str = ""


class CardLeaseManager:
    """Service-wide sole reservation authority for topology generations, admission gating, and Helper leases."""

    def __init__(self, svc: Any):
        self.svc = svc
        self._mu = threading.Lock()
        self._cv = threading.Condition(self._mu)
        self.fifo_gate = FifoGate(svc.fifo)

        self._next_topo_gen: int = 2
        self._next_req_seq: int = 0
        self._snapshot: TopoSnapshot = TopoSnapshot(verified=False, legacy_unverified=True, topo_gen=1)
        self._last_published_proc: tuple[int | None, float | None] = (None, None)
        self._configured_pcis: set[str] = set()
        self._known_pcis: set[str] = set()

        # Admission & drain tracking (protected strictly by leaf self._mu).
        self._closed_pcis: dict[str, int] = {}
        self._global_closed: int = 0
        self._tickets: dict[str, tuple[str, int, frozenset[str]]] = {}
        self._predrain_active: bool = False
        self._predrain_owner: int | None = None
        self._predrain_gen: int = 0
        self._predrain_op_id: str = ""
        self._predrain_waiters: int = 0

        # Per-PCI Helper lease slots and isolated markers.
        self._helpers: dict[str, _HelperSlot] = {}
        # v2 §5.1 / §5.6: multi-child registry & 8-state standby slots (B17, B21, B22).
        self._children: dict[str, ChildRecord] = {}
        self._standby: dict[str, StandbySlot] = {}
        self._isolated_pcis: set[str] = set()
        self._quarantined_channels: set[tuple[int | None, int]] = set()
        self._eviction_hooks: list[tuple[int, str, Callable[[set[str], float], None]]] = []
        self._no_room_watch_started: bool = False

    # ------------------------------------------------------------------ leaf helpers (never wait on external locks)
    def next_topo_gen(self) -> int:
        with self._mu:
            g = max(self._next_topo_gen, int(self._snapshot.topo_gen) + 1)
            self._next_topo_gen = g + 1
            return g

    def current_topo_gen(self) -> int:
        with self._mu:
            return self._snapshot.topo_gen

    def snapshot(self) -> TopoSnapshot:
        with self._mu:
            return self._snapshot

    def set_configured_pcis(self, pcis: list[str] | set[str], known_pcis: list[str] | set[str] | None = None) -> None:
        with self._mu:
            self._configured_pcis = {normalize_pci(p) for p in pcis if normalize_pci(p)}
            if known_pcis is not None:
                self._known_pcis = {normalize_pci(p) for p in known_pcis if normalize_pci(p)}

    def register_eviction_hook(self, priority: int, name: str, fn: Callable[[set[str], float], None]) -> None:
        """Register a lower-priority eviction callback (lower numeric priority evicted first: LoRA=10, Translate=20)."""
        with self._mu:
            self._eviction_hooks = [(p, n, f) for (p, n, f) in self._eviction_hooks if n != name]
            self._eviction_hooks.append((int(priority), name, fn))
            self._eviction_hooks.sort(key=lambda x: x[0])

    def notify_eviction(self, pcis: set[str], deadline: float) -> None:
        with self._mu:
            hooks = list(self._eviction_hooks)
        norm = {normalize_pci(p) for p in pcis if normalize_pci(p)}
        for _, _, fn in hooks:
            with contextlib.suppress(Exception):
                fn(norm, deadline)

    def classify(self, pci: str) -> str:
        p = normalize_pci(pci)
        with self._mu:
            if p and p in self._isolated_pcis:
                return CLASS_ISOLATED
            if self._predrain_active:
                return CLASS_PRE_DRAIN
            return self._snapshot.classify(p)

    def lease_state(self, pci: str) -> str | None:
        p = normalize_pci(pci)
        with self._mu:
            slot = self._helpers.get(p)
            return slot.state if slot is not None else None

    def is_isolated(self, pci: str | None = None) -> bool:
        with self._mu:
            if self._snapshot.isolated:
                return True
            if pci:
                return normalize_pci(pci) in self._isolated_pcis
            return bool(self._isolated_pcis)

    def active_token_count(self, pci: str | None = None) -> int:
        with self._mu:
            if pci:
                slot = self._helpers.get(normalize_pci(pci))
                return len(slot.active_tokens) if slot is not None else 0
            return sum(len(s.active_tokens) for s in self._helpers.values())

    def card_telemetry_meta(self, pci: str) -> dict[str, Any]:
        """Extra fields for Telemetry / `/metrics` without altering existing `roles` strings (v5 §6.3)."""
        p = normalize_pci(pci)
        with self._mu:
            snap = self._snapshot
            slot = self._helpers.get(p)
            iso = snap.isolated or (p in self._isolated_pcis)
            out: dict[str, Any] = {
                "topo_gen": snap.topo_gen,
                "isolated": bool(iso),
            }
            if slot is not None:
                out["lease_state"] = slot.state
                out["helper_held_mib"] = slot.held_mib
                out["helper_fixed_mib"] = slot.fixed_mib
            elif p in self._standby:
                st = self._standby[p]
                out["lease_state"] = st.state
                out["standby_child_id"] = st.child_id
                out["standby_topo_gen"] = st.topo_gen
                out["standby_held_mib"] = st.held_mib
            else:
                out["lease_state"] = CLASS_ISOLATED if iso else snap.classify(p)
            if snap.tp_degree > 0:
                out["tp_degree"] = snap.tp_degree
            return out

    # ------------------------------------------------------------------ admission & execution tickets (§5.2.1)
    def acquire_exec_ticket(self, kind: str, *, pcis: set[str] | None = None,
                            allow_while_closing: bool = False) -> str | None:
        """Atomically check admission open + generation alive and register an in-flight ticket."""
        norm = frozenset(normalize_pci(p) for p in (pcis or ()) if normalize_pci(p))
        with self._mu:
            if self._snapshot.isolated:
                return None
            if not allow_while_closing:
                if self._global_closed > 0 or self._predrain_active:
                    return None
                check = norm or self._snapshot.active_pcis
                for p in check:
                    if self._closed_pcis.get(p, 0) > 0 or p in self._isolated_pcis:
                        return None
            tid = uuid.uuid4().hex
            self._tickets[tid] = (kind, self._snapshot.topo_gen, norm or self._snapshot.active_pcis)
            return tid

    def release_exec_ticket(self, tid: str | None) -> None:
        if not tid:
            return
        with self._mu:
            if tid in self._tickets:
                del self._tickets[tid]
                self._cv.notify_all()

    @contextlib.contextmanager
    def exec_ticket(self, kind: str, *, pcis: set[str] | None = None, wait_s: float = 0.0,
                    cancel: threading.Event | None = None):
        deadline = time.monotonic() + max(0.0, float(wait_s))
        tid = self.acquire_exec_ticket(kind, pcis=pcis)
        while tid is None:
            if self.is_isolated():
                raise TopologyIsolated("topology is isolated pending resync")
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled while waiting for admission")
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            with self._mu:
                self._cv.wait(timeout=min(0.05, rem))
            tid = self.acquire_exec_ticket(kind, pcis=pcis)
        try:
            yield tid
        finally:
            self.release_exec_ticket(tid)

    def _close_admission(self, pcis: set[str] | None = None) -> tuple[bool, frozenset[str]]:
        with self._mu:
            if pcis is None:
                self._global_closed += 1
                self._cv.notify_all()
                return True, frozenset()
            norm = frozenset(normalize_pci(p) for p in pcis if normalize_pci(p))
            for p in norm:
                self._closed_pcis[p] = self._closed_pcis.get(p, 0) + 1
            self._cv.notify_all()
            return False, norm

    def _open_admission(self, is_global: bool, pcis: frozenset[str]) -> None:
        with self._mu:
            if is_global:
                self._global_closed = max(0, self._global_closed - 1)
            else:
                for p in pcis:
                    c = self._closed_pcis.get(p, 0) - 1
                    if c <= 0:
                        self._closed_pcis.pop(p, None)
                    else:
                        self._closed_pcis[p] = c
            self._cv.notify_all()

    def _in_flight_count_locked(self, pcis: frozenset[str], exclude_ticket: str | None = None) -> int:
        n = 0
        for tid, (_, _, tpcis) in self._tickets.items():
            if tid == exclude_ticket:
                continue
            if not pcis or not tpcis or (pcis & tpcis):
                n += 1
        return n

    def has_in_flight(self, pcis: set[str] | None = None, *, exclude_ticket: str | None = None) -> bool:
        norm = frozenset(normalize_pci(p) for p in (pcis or ()) if normalize_pci(p))
        with self._mu:
            return self._in_flight_count_locked(norm, exclude_ticket=exclude_ticket) > 0

    def wait_admission_change(self, timeout: float = 0.05) -> None:
        with self._mu:
            self._cv.wait(timeout=max(0.005, float(timeout)))

    def wait_drain(self, pcis: set[str] | None, deadline: float, *, exclude_ticket: str | None = None,
                   cancel: threading.Event | None = None) -> bool:
        """Wait without holding any external locks until target in-flight tickets and active requests hit 0."""
        norm = frozenset(normalize_pci(p) for p in (pcis or ()) if normalize_pci(p))
        while True:
            with self._mu:
                inflight = self._in_flight_count_locked(norm, exclude_ticket=exclude_ticket)
                standby_only = (
                    bool(norm)
                    and not (norm & self._snapshot.active_pcis)
                    and all(p in self._standby for p in norm)
                )
            if standby_only:
                eng = getattr(self.svc, "engine", None)
                if eng is not None and getattr(eng, "is_elastic_pool", False) and hasattr(eng, "standby_busy_for_pcis"):
                    live = 1 if eng.standby_busy_for_pcis(norm) else 0
                else:
                    live = 0
            else:
                live = len(getattr(self.svc, "live_reqs", None) or ())
            if inflight == 0 and live == 0:
                return True
            if cancel is not None and cancel.is_set():
                return False
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            with self._mu:
                self._cv.wait(timeout=min(0.05, rem))

    # ------------------------------------------------------------------ PreDrain lifecycle & coalescing (§5.2.2)
    def begin_predrain(
        self,
        target_pcis: set[str],
        *,
        turn_guard: TurnGuard | None = None,
        deadline: float | None = None,
    ) -> tuple[bool, int, str]:
        """Begin exclusive PreDrain, or coalesce onto an in-progress startup PreDrain (v5 §5.2.1).

        Returns `(is_leader, pending_gen, op_id)`. When `is_leader` is False, another request completed
        the startup PreDrain while we waited outside the gate and restored `turn_guard`.
        """
        dl = deadline if deadline is not None else time.monotonic() + float(getattr(self.svc, "vram_wait_s", 300.0))
        me = threading.get_ident()
        while True:
            with self._mu:
                if not self._predrain_active:
                    self._predrain_active = True
                    self._predrain_owner = me
                    g = max(self._next_topo_gen, int(self._snapshot.topo_gen) + 1)
                    self._next_topo_gen = g + 1
                    self._predrain_gen = g
                    op_id = uuid.uuid4().hex
                    self._predrain_op_id = op_id
                    # Bump all helper reopen nonces so no stale timer fires during PreDrain.
                    for slot in self._helpers.values():
                        slot.reopen_nonce += 1
                    self._cv.notify_all()
                    return True, g, op_id
                if self._predrain_owner == me:
                    return True, self._predrain_gen, self._predrain_op_id
                self._predrain_waiters += 1
            # Coalesce: temporarily drop fifo via TurnGuard so the leader can acquire fifo and complete startup.
            if turn_guard is not None:
                turn_guard.release_temporarily()
            try:
                while True:
                    rem = dl - time.monotonic()
                    with self._mu:
                        if not self._predrain_active:
                            break
                        if rem <= 0:
                            break
                        self._cv.wait(timeout=min(0.1, rem))
            finally:
                with self._mu:
                    self._predrain_waiters = max(0, self._predrain_waiters - 1)
                if turn_guard is not None:
                    turn_guard.restore()
            if self.svc.loaded() and not self.is_isolated():
                return False, self.current_topo_gen(), ""
            if time.monotonic() >= dl:
                raise LeaseError("timed out waiting for in-progress startup PreDrain")

    def publish_topology(
        self,
        info: dict[str, Any],
        *,
        expected_topo_gen: int,
        duplicate_keys: list[str] | None = None,
        legacy_binary: bool = False,
        pid: int | None = None,
        proc_start: float | None = None,
        op_id: str | None = None,
        free_mib_by_pci: dict[str, int] | None = None,
    ) -> TopoSnapshot:
        """Validate new child INFO, rebase helper ledger if verified, and atomically publish the new generation."""
        with self._mu:
            known = set(self._known_pcis)
            cfg_pcis = set(self._configured_pcis)
        snap = validate_topo_info(
            info,
            expected_topo_gen=expected_topo_gen,
            duplicate_keys=duplicate_keys,
            known_pcis=known or None,
            configured_pcis=cfg_pcis or None,
            legacy_binary=legacy_binary,
            pid=pid,
            proc_start=proc_start,
        )
        # Rebase ledger outside leaf _mu when verified helper exists (v5 §5.3.3).
        ledger_eids: dict[str, str | None] = {}
        if snap.verified and snap.helper_pcis and pid is not None and free_mib_by_pci:
            from serve import images as img
            for hpci in snap.helper_pcis:
                fm = free_mib_by_pci.get(hpci)
                if fm is not None:
                    env = {"XESTRATA_GPU_PCI": hpci}
                    with contextlib.suppress(OSError, ValueError):
                        led = vram_ledger.Ledger(img.gpu_key(env))
                        eid = led.rebase_hold(
                            (hpci, pid, proc_start, snap.topo_gen),
                            snap.helper_mib if len(snap.helper_pcis) == 1 else snap.helper_mib,
                            int(fm),
                            purpose="helper",
                        )
                        ledger_eids[hpci] = eid

        with self._mu:
            prev_gen = self._snapshot.topo_gen
            prev_verified = self._snapshot.verified
            prev_proc = self._last_published_proc
            self._snapshot = snap
            self._last_published_proc = (pid, proc_start)
            self._next_topo_gen = max(self._next_topo_gen, int(snap.topo_gen) + 1)
            if snap.isolated:
                self._isolated_pcis |= set(self._configured_pcis) | set(snap.active_pcis)
            else:
                self._isolated_pcis.clear()
                proc_changed = pid is not None and (pid, proc_start) != prev_proc
                need_helper_rebuild = (
                    len(snap.helper_pcis) == 1
                    and snap.topo_role == "helper"
                    and snap.helper_lendable == 1
                    and snap.helper_pcis[0] not in self._helpers
                )
                if snap.verified and (
                    not prev_verified or snap.topo_gen != prev_gen or proc_changed or need_helper_rebuild
                ):
                    new_helpers: dict[str, _HelperSlot] = {}
                    if len(snap.helper_pcis) == 1 and snap.topo_role == "helper" and snap.helper_lendable == 1:
                        hpci = snap.helper_pcis[0]
                        new_helpers[hpci] = _HelperSlot(
                            pci=hpci,
                            state=LEASE_OPEN,
                            topo_gen=snap.topo_gen,
                            pid=pid,
                            proc_start=proc_start,
                            held_mib=snap.helper_mib,
                            fixed_mib=snap.helper_fixed_mib,
                            ledger_entry_id=ledger_eids.get(hpci),
                        )
                    self._helpers = new_helpers
                elif snap.legacy_unverified:
                    self._helpers.clear()
            if op_id is not None and self._predrain_op_id == op_id:
                self._predrain_active = False
                self._predrain_owner = None
                self._predrain_op_id = ""
            self._cv.notify_all()
        return snap

    def finish_predrain(self, op_id: str, *, isolate_pcis: set[str] | None = None) -> None:
        with self._mu:
            if isolate_pcis:
                self._isolated_pcis |= {normalize_pci(p) for p in isolate_pcis if normalize_pci(p)}
            if self._predrain_op_id == op_id:
                self._predrain_active = False
                self._predrain_owner = None
                self._predrain_op_id = ""
            self._cv.notify_all()

    def on_engine_exit(self, pid: int | None, proc_start: float | None, topo_gen: int) -> None:
        """Handle child process death/exit (overrides any lease state; deletes ONLY dead generation ledger entry)."""
        dead_slots: list[tuple[str, str | None]] = []
        with self._mu:
            for pci, slot in list(self._helpers.items()):
                if slot.topo_gen == topo_gen or (pid is not None and slot.pid == pid):
                    slot.reopen_nonce += 1
                    slot.state = LEASE_UNKNOWN
                    dead_slots.append((pci, slot.ledger_entry_id))
                    del self._helpers[pci]
            self._cv.notify_all()
        if pid is not None and dead_slots:
            from serve import images as img
            for pci, eid in dead_slots:
                with contextlib.suppress(OSError, ValueError):
                    led = vram_ledger.Ledger(img.gpu_key({"XESTRATA_GPU_PCI": pci}))
                    led.drop_generation((pci, pid, proc_start, topo_gen), purpose="helper", entry_id=eid)

    # ------------------------------------------------------------------ 6-state Helper borrow / return / reopen (§5.3)
    def _send_helper_checked(
        self,
        direction: str,
        topo_gen: int,
        *,
        timeout: float = 120.0,
        max_mib: int | None = None,
    ) -> tuple[HelperReply, bool]:
        """Send strict 1-line `HELPER D topo_gen=G req_seq=Q` under held `fifo` (+ `ctl` when batched).

        Returns `(reply, write_started)`. Quarantines the channel if EOF/timeout/malformed after write.
        """
        eng = self.svc.engine
        proc = getattr(eng, "proc", None)
        if not hasattr(eng, "alive") or not eng.alive() or proc is None or proc.stdin is None:
            return HelperReply(ok=False, protocol_error=True, reason="engine not running"), False
        with self._mu:
            key = (proc.pid, topo_gen)
            if key in self._quarantined_channels:
                return HelperReply(ok=False, protocol_error=True, reason="channel quarantined"), False
            self._next_req_seq += 1
            req_seq = self._next_req_seq

        cmd = format_helper_cmd(direction, topo_gen, req_seq)
        write_started = False
        try:
            write_started = True
            proc.stdin.write(cmd)
            proc.stdin.flush()
        except Exception as e:
            with self._mu:
                self._quarantined_channels.add((proc.pid, topo_gen))
            return HelperReply(ok=False, protocol_error=True, reason=f"write failed: {e}"), write_started

        deadline = time.monotonic() + float(timeout)
        lines_q = getattr(eng, "lines", None)
        if lines_q is None:
            with self._mu:
                self._quarantined_channels.add((proc.pid, topo_gen))
            return HelperReply(ok=False, protocol_error=True, reason="no engine line queue"), write_started
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                with self._mu:
                    self._quarantined_channels.add((proc.pid, topo_gen))
                return HelperReply(ok=False, protocol_error=True, reason="timeout waiting for HELPER reply"), True
            try:
                line = lines_q.get(timeout=min(0.25, rem))
            except Exception:
                continue
            if line is None:
                with self._mu:
                    self._quarantined_channels.add((proc.pid, topo_gen))
                return HelperReply(ok=False, protocol_error=True, reason="EOF waiting for HELPER reply"), True
            s = line.strip()
            if s.startswith("HELPER ") or s.startswith("ERR "):
                rep = parse_helper_reply(s, direction, topo_gen, req_seq, max_mib=max_mib)
                if rep.protocol_error:
                    with self._mu:
                        self._quarantined_channels.add((proc.pid, topo_gen))
                return rep, True

    def _quarantine_helper(self, pci: str, reason: str, say: Callable[[str], None] | None = None) -> None:
        p = normalize_pci(pci)
        with self._mu:
            slot = self._helpers.get(p)
            if slot is not None:
                slot.state = LEASE_UNKNOWN
                slot.reopen_nonce += 1
            self._isolated_pcis.add(p)
            self._cv.notify_all()
        if say:
            say(f"helper GPU {p} quarantined (Isolated): {reason}")

    def borrow_helper(
        self,
        pci: str,
        owner: str,
        *,
        cancel: threading.Event | None = None,
        deadline: float | None = None,
        card_env: dict[str, str] | None = None,
        say: Callable[[str], None] | None = None,
        internal_sleep: bool = False,
        hold_fifo: bool = False,
    ) -> LeaseToken | None:
        """Borrow a lendable Helper GPU (`HELPER off` when OPEN, or join LOANED/NO_ROOM without re-sending OFF).

        Returns `None` when `pci` is not a lendable Helper (e.g. `SEPARATE_FREE` or `legacy_unverified`).
        Raises `HelperRefused` on clean pre-release refusal, `TopologyIsolated` on UNKNOWN/protocol error.
        """
        p = normalize_pci(pci)
        if not p:
            return None
        t_req = time.monotonic()
        dl = deadline if deadline is not None else t_req + float(getattr(self.svc, "vram_wait_s", 300.0))

        # Fast path / wait if another control op is in flight.
        while True:
            with self._mu:
                if self._snapshot.legacy_unverified:
                    return None
                if self._snapshot.isolated or p in self._isolated_pcis:
                    raise TopologyIsolated(f"GPU {p} is isolated")
                slot = self._helpers.get(p)
                if slot is None:
                    return None
                if slot.state == LEASE_UNKNOWN:
                    self._isolated_pcis.add(p)
                    raise TopologyIsolated(f"helper GPU {p} is in UNKNOWN state")
                if slot.state in (LEASE_LOANED, LEASE_NO_ROOM):
                    tok = LeaseToken(
                        token_id=uuid.uuid4().hex,
                        pci=p,
                        topo_gen=slot.topo_gen,
                        pid=slot.pid,
                        proc_start=slot.proc_start,
                        owner=owner,
                        internal_sleep=internal_sleep,
                    )
                    slot.active_tokens[tok.token_id] = tok
                    slot.reopen_nonce += 1
                    slot.state = LEASE_LOANED
                    if card_env is not None:
                        slot.card_env = dict(card_env)
                    self._cv.notify_all()
                    return tok
                if slot.state == LEASE_OPEN:
                    slot.state = LEASE_CLOSING
                    slot.reopen_nonce += 1
                    if card_env is not None:
                        slot.card_env = dict(card_env)
                    target_gen = slot.topo_gen
                    target_pid = slot.pid
                    target_start = slot.proc_start
                    entry_id = slot.ledger_entry_id
                    break
                # CLOSING or REOPENING: wait for transition to settle.
                rem = dl - time.monotonic()
                if rem <= 0 or (cancel is not None and cancel.is_set()):
                    raise HelperRefused("timed out or cancelled waiting for helper state transition")
                self._cv.wait(timeout=min(0.05, rem))

        # We own the OPEN -> CLOSING transition. Follow strict order: close -> drain -> fifo -> ctl.
        adm = self._close_admission({p} | set(self._snapshot.stage_pcis))
        got_fifo = False
        ctl = None
        got_ctl = False
        write_started = False
        try:
            if not self.wait_drain({p} | set(self._snapshot.stage_pcis), dl, cancel=cancel):
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.state == LEASE_CLOSING and slot.topo_gen == target_gen:
                        slot.state = LEASE_OPEN
                        self._cv.notify_all()
                raise HelperRefused("cancelled or timed out draining active requests before HELPER off")

            if not hold_fifo:
                rem = max(0.0, dl - time.monotonic())
                got_fifo = self.fifo_gate.acquire(timeout=rem, cancel=cancel)
                if not got_fifo:
                    with self._mu:
                        slot = self._helpers.get(p)
                        if slot is not None and slot.state == LEASE_CLOSING and slot.topo_gen == target_gen:
                            slot.state = LEASE_OPEN
                            self._cv.notify_all()
                    raise HelperRefused("cancelled or timed out acquiring fifo before HELPER off")

            eng = self.svc.engine
            if getattr(eng, "batch", 0) and hasattr(eng, "ctl"):
                ctl = eng.ctl
                rem = max(0.0, dl - time.monotonic())
                got_ctl = ctl.acquire(timeout=rem)
                if not got_ctl:
                    with self._mu:
                        slot = self._helpers.get(p)
                        if slot is not None and slot.state == LEASE_CLOSING and slot.topo_gen == target_gen:
                            slot.state = LEASE_OPEN
                            self._cv.notify_all()
                    raise HelperRefused("timed out acquiring engine.ctl before HELPER off")

            # Re-verify generation and live process right before sending wire command.
            proc = getattr(eng, "proc", None)
            live_pid = getattr(proc, "pid", None)
            live_start = vram_ledger.process_start(live_pid) if live_pid is not None else None
            if (
                live_pid != target_pid
                or live_start is None
                or (target_start is not None and abs(live_start - target_start) >= 1e-3)
                or self.current_topo_gen() != target_gen
            ):
                self._quarantine_helper(p, "process or generation changed before HELPER off", say)
                raise TopologyIsolated("process or generation changed before HELPER off")

            rep, write_started = self._send_helper_checked("off", target_gen, timeout=max(5.0, dl - time.monotonic()))
            t_ack = time.monotonic()

            if rep.ok and rep.status == "off":
                # Update ledger under generation identity BEFORE publishing LOANED.
                env = card_env or {"XESTRATA_GPU_PCI": p}
                from serve import images as img
                led = vram_ledger.Ledger(img.gpu_key(env))
                ok_led, new_eid = led.update_generation_hold(
                    (p, target_pid, target_start, target_gen),
                    0,
                    purpose="helper",
                    entry_id=entry_id,
                    req_seq=rep.req_seq,
                )
                if not ok_led:
                    # Ledger vanished/mismatched: rebase safely with verified live free_mib.
                    new_eid = led.rebase_hold(
                        (p, target_pid, target_start, target_gen),
                        0,
                        rep.vram_free_mib,
                        purpose="helper",
                    )
                    if new_eid is None:
                        self._quarantine_helper(p, "ledger update failed after HELPER off", say)
                        raise TopologyIsolated("ledger update failed after HELPER off")

                tok = LeaseToken(
                    token_id=uuid.uuid4().hex,
                    pci=p,
                    topo_gen=target_gen,
                    pid=target_pid,
                    proc_start=target_start,
                    owner=owner,
                    internal_sleep=internal_sleep,
                )
                cancelled_after_send = cancel is not None and cancel.is_set()
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is None or slot.topo_gen != target_gen:
                        self._isolated_pcis.add(p)
                        raise TopologyIsolated("helper slot vanished during HELPER off")
                    slot.state = LEASE_LOANED
                    slot.held_mib = 0
                    slot.experts = 0
                    slot.ledger_entry_id = new_eid
                    slot.timings["borrow_wait_plus_off_ms"] = round((t_ack - t_req) * 1000.0, 2)
                    slot.timings["internal_off_ms"] = float(rep.ms)
                    slot.active_tokens[tok.token_id] = tok
                    self._cv.notify_all()
                if say:
                    say(f"the text model's helper GPU handed over ({rep.vram_free_mib} MiB free there, {rep.ms} ms)")
                if cancelled_after_send:
                    # v5 §5.3.2: cancel after OFF send must return the confirmed token AND arm 2.0s reopen timer.
                    self.return_helper(tok, say=say)
                    raise HelperRefused("cancelled during HELPER off; token returned and reopen scheduled")
                return tok

            if not rep.protocol_error and rep.code == "refused":
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_CLOSING:
                        slot.state = LEASE_OPEN
                        self._cv.notify_all()
                raise HelperRefused(f"engine refused HELPER off: {rep.reason}")

            self._quarantine_helper(p, rep.reason or "unexpected HELPER off failure", say)
            raise TopologyIsolated(rep.reason or "unexpected HELPER off failure")
        except BaseException:
            if not write_started:
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_CLOSING:
                        slot.state = LEASE_OPEN
                        self._cv.notify_all()
            raise
        finally:
            if got_ctl and ctl is not None:
                ctl.release()
            if got_fifo:
                self.fifo_gate.release()
            self._open_admission(*adm)

    def return_helper(
        self,
        token: LeaseToken | None,
        *,
        say: Callable[[str], None] | None = None,
        trigger_reopen_now: bool = False,
    ) -> None:
        """Return a Helper lease token. Schedules 2.0s reopen timer when the last external token returns."""
        if token is None or token.noop_free:
            return
        schedule_nonce: int | None = None
        p = normalize_pci(token.pci)
        with self._mu:
            slot = self._helpers.get(p)
            if slot is None or slot.topo_gen != token.topo_gen:
                return
            if token.token_id not in slot.active_tokens:
                return
            del slot.active_tokens[token.token_id]
            remaining = len(slot.active_tokens)
            if remaining == 0 and not token.internal_sleep and slot.state == LEASE_LOANED:
                slot.reopen_nonce += 1
                slot.last_return_mono = time.monotonic()
                schedule_nonce = slot.reopen_nonce
            self._cv.notify_all()

        if schedule_nonce is not None:
            nonce_val = int(schedule_nonce)
            if trigger_reopen_now:
                self.reopen_helper(p, expected_nonce=nonce_val, say=say)
            else:
                def _reopen_cb(pci_cap: str = p, nonce_cap: int = nonce_val) -> None:
                    with contextlib.suppress(Exception):
                        self.reopen_helper(pci_cap, expected_nonce=nonce_cap, say=say)
                idle_watch.watch.add(REOPEN_DELAY_S, _reopen_cb)

    def reopen_helper(
        self,
        pci: str,
        *,
        expected_nonce: int | None = None,
        waking_gen: int | None = None,
        hold_fifo: bool = False,
        say: Callable[[str], None] | None = None,
    ) -> str:
        """Attempt `LOANED|NO_ROOM -> REOPENING -> OPEN|NO_ROOM` once all reopen preconditions hold (v5 §5.3.2)."""
        p = normalize_pci(pci)
        ds = getattr(self.svc, "deep_sleep", None)
        if ds is not None and waking_gen is None and ds.is_asleep():
            return "asleep"

        t_reopen_req = time.monotonic()
        with self._mu:
            if self._predrain_active or self._snapshot.isolated or p in self._isolated_pcis:
                return "skipped"
            slot = self._helpers.get(p)
            if slot is None or slot.state not in (LEASE_LOANED, LEASE_NO_ROOM):
                return "skipped"
            if slot.active_tokens:
                return "skipped"
            if expected_nonce is not None and slot.reopen_nonce != expected_nonce:
                return "stale_nonce"
            prev_state = slot.state
            slot.state = LEASE_REOPENING
            target_gen = slot.topo_gen
            target_pid = slot.pid
            target_start = slot.proc_start
            entry_id = slot.ledger_entry_id
            card_env = dict(slot.card_env) if slot.card_env else {"XESTRATA_GPU_PCI": p}
            last_ret = slot.last_return_mono
            self._cv.notify_all()

        dl = time.monotonic() + float(getattr(self.svc, "vram_wait_s", 300.0))
        adm = self._close_admission({p} | set(self._snapshot.stage_pcis))
        got_fifo = False
        ctl = None
        got_ctl = False
        write_started = False
        try:
            if not self.wait_drain({p} | set(self._snapshot.stage_pcis), dl):
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_REOPENING:
                        slot.state = prev_state
                        self._cv.notify_all()
                return "busy"

            if not hold_fifo:
                got_fifo = self.fifo_gate.acquire(timeout=max(0.0, dl - time.monotonic()))
                if not got_fifo:
                    with self._mu:
                        slot = self._helpers.get(p)
                        if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_REOPENING:
                            slot.state = prev_state
                            self._cv.notify_all()
                    return "busy"

            eng = self.svc.engine
            if getattr(eng, "batch", 0) and hasattr(eng, "ctl"):
                ctl = eng.ctl
                got_ctl = ctl.acquire(timeout=max(0.0, dl - time.monotonic()))
                if not got_ctl:
                    with self._mu:
                        slot = self._helpers.get(p)
                        if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_REOPENING:
                            slot.state = prev_state
                            self._cv.notify_all()
                    return "busy"

            # Final precondition check under exclusive locks before wire write.
            if (ds is not None and waking_gen is None and ds.is_asleep()) or (
                getattr(self.svc, "live_reqs", None)
            ):
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_REOPENING:
                        slot.state = prev_state
                        self._cv.notify_all()
                return "busy"

            proc = getattr(eng, "proc", None)
            live_pid = getattr(proc, "pid", None)
            live_start = vram_ledger.process_start(live_pid) if live_pid is not None else None
            if (
                live_pid != target_pid
                or live_start is None
                or (target_start is not None and abs(live_start - target_start) >= 1e-3)
                or self.current_topo_gen() != target_gen
            ):
                self._quarantine_helper(p, "process or generation changed before HELPER on", say)
                return "isolated"

            rep, write_started = self._send_helper_checked("on", target_gen, timeout=max(5.0, dl - time.monotonic()))

            from serve import images as img
            led = vram_ledger.Ledger(img.gpu_key(card_env))

            if rep.ok and rep.status == "open":
                ok_led, new_eid = led.update_generation_hold(
                    (p, target_pid, target_start, target_gen),
                    rep.held_mib,
                    purpose="helper",
                    entry_id=entry_id,
                    req_seq=rep.req_seq,
                )
                if not ok_led:
                    new_eid = led.rebase_hold(
                        (p, target_pid, target_start, target_gen),
                        rep.held_mib,
                        rep.vram_free_mib,
                        purpose="helper",
                    )
                    if new_eid is None:
                        self._quarantine_helper(p, "ledger update failed after HELPER on", say)
                        return "isolated"
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen:
                        slot.state = LEASE_OPEN
                        slot.held_mib = rep.held_mib
                        slot.experts = rep.experts
                        slot.ledger_entry_id = new_eid
                        slot.last_no_room_free_mib = None
                        if last_ret > 0:
                            slot.timings["return_to_reopen_ms"] = round((t_reopen_req - last_ret) * 1000.0, 2)
                        slot.timings["internal_on_ms"] = float(rep.ms)
                        self._cv.notify_all()
                if say:
                    say(f"the text model's helper GPU filled again ({rep.experts} experts, {rep.ms} ms)")
                return "open"

            if rep.ok and rep.status == "no_room":
                ok_led, new_eid = led.update_generation_hold(
                    (p, target_pid, target_start, target_gen),
                    0,
                    purpose="helper",
                    entry_id=entry_id,
                    req_seq=rep.req_seq,
                )
                if not ok_led:
                    new_eid = led.rebase_hold(
                        (p, target_pid, target_start, target_gen),
                        0,
                        rep.vram_free_mib,
                        purpose="helper",
                    )
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen:
                        slot.state = LEASE_NO_ROOM
                        slot.held_mib = 0
                        slot.experts = 0
                        slot.ledger_entry_id = new_eid
                        slot.last_no_room_free_mib = rep.vram_free_mib
                        self._cv.notify_all()
                self._ensure_no_room_monitor()
                if say:
                    say(f"the text model's helper GPU has no room yet ({rep.vram_free_mib} MiB free); waiting for VRAM")
                return "no_room"

            # v5 §5.3.2: ANY ERR on HELPER on (regardless of code) or protocol error transitions to UNKNOWN/Isolated.
            self._quarantine_helper(p, rep.reason or f"HELPER on failed ({rep.code})", say)
            return "isolated"
        except BaseException:
            if not write_started:
                with self._mu:
                    slot = self._helpers.get(p)
                    if slot is not None and slot.topo_gen == target_gen and slot.state == LEASE_REOPENING:
                        slot.state = prev_state
                        self._cv.notify_all()
            raise
        finally:
            if got_ctl and ctl is not None:
                ctl.release()
            if got_fifo:
                self.fifo_gate.release()
            self._open_admission(*adm)

    def notify_vram_freed(self, pci: str | None = None, *, free_mib: int | None = None,
                          say: Callable[[str], None] | None = None) -> None:
        """Re-evaluate NO_ROOM helper(s) after VRAM becomes free (image/translation/train/vision/wake/30s monitor)."""
        candidates: list[str] = []
        p = normalize_pci(pci) if pci else ""
        with self._mu:
            for hpci, slot in self._helpers.items():
                if p and hpci != p:
                    continue
                if slot.state == LEASE_NO_ROOM and not slot.active_tokens:
                    if (
                        free_mib is None
                        or slot.last_no_room_free_mib is None
                        or int(free_mib) >= int(slot.last_no_room_free_mib) + NO_ROOM_MIN_DELTA_MIB
                    ):
                        candidates.append(hpci)
        for hpci in candidates:
            with contextlib.suppress(Exception):
                self.reopen_helper(hpci, say=say)

    def _ensure_no_room_monitor(self) -> None:
        with self._mu:
            if self._no_room_watch_started:
                return
            self._no_room_watch_started = True

        def _poll_no_room() -> None:
            with self._mu:
                check = [
                    (hpci, slot.last_no_room_free_mib)
                    for hpci, slot in self._helpers.items()
                    if slot.state == LEASE_NO_ROOM and not slot.active_tokens
                ]
            if not check:
                return
            from serve import telemetry
            for hpci, prev_free in check:
                cur_free = None
                with contextlib.suppress(Exception):
                    g = telemetry._gpu(hpci)
                    if g.ok():
                        r = g.read()
                        tot = r.get("mem_total")
                        used = r.get("mem_used")
                        if isinstance(tot, (int, float)) and isinstance(used, (int, float)) and tot > 0:
                            cur_free = max(0, int(round((tot - used) * 1024)))
                if cur_free is not None and (
                    prev_free is None or cur_free >= int(prev_free) + NO_ROOM_MIN_DELTA_MIB
                ):
                    self.notify_vram_freed(hpci, free_mib=cur_free)

        idle_watch.watch.add(NO_ROOM_POLL_S, _poll_no_room, repeat=True)

    # ------------------------------------------------------------ v2 multi-child & 8-state Standby (B17, B21, B22)
    def register_child_topology(
        self,
        child_id: str,
        info: dict[str, Any],
        *,
        expected_topo_gen: int,
        attempt: int = 1,
        duplicate_keys: list[str] | None = None,
        known_pcis: set[str] | None = None,
        configured_pcis: set[str] | None = None,
        legacy_binary: bool = False,
        pid: int | None = None,
        proc_start: float | None = None,
    ) -> TopoSnapshot:
        """Validate one child's topology INFO and register it in the multi-child union without clobbering siblings."""
        with self._mu:
            known = known_pcis if known_pcis is not None else (self._known_pcis or None)
            cfg = configured_pcis if configured_pcis is not None else (self._configured_pcis or None)
        snap = validate_topo_info(
            info,
            expected_topo_gen=expected_topo_gen,
            duplicate_keys=duplicate_keys,
            known_pcis=known,
            configured_pcis=cfg,
            legacy_binary=legacy_binary,
            pid=pid,
            proc_start=proc_start,
        )
        with self._mu:
            prev = self._children.get(child_id)
            if prev is not None and prev.topo_gen > int(expected_topo_gen):
                # Stale generation callback has zero side effects (v2 §5.1).
                return prev.snapshot or snap
            if snap.verified:
                # Verify PCI exclusivity across all other live children.
                my_pcis = set(snap.stage_pcis) | set(snap.helper_pcis)
                for other_id, other in self._children.items():
                    if other_id == child_id or other.state == "STOPPED":
                        continue
                    other_pcis = set(other.stage_pcis) | set(other.helper_pcis)
                    overlap = my_pcis & other_pcis
                    if overlap:
                        snap = TopoSnapshot(
                            verified=False,
                            legacy_unverified=False,
                            isolated=True,
                            error_reason=f"PCI overlap with child {other_id}: {', '.join(sorted(overlap))}",
                            topo_gen=int(expected_topo_gen),
                            pid=pid,
                            proc_start=proc_start,
                        )
                        for op in overlap:
                            self._isolated_pcis.add(op)
                        break
            self._next_topo_gen = max(self._next_topo_gen, int(snap.topo_gen) + 1)
            self._children[child_id] = ChildRecord(
                child_id=child_id,
                pid=pid,
                proc_start=proc_start,
                topo_gen=int(expected_topo_gen),
                attempt=int(attempt),
                stage_pcis=snap.stage_pcis,
                helper_pcis=snap.helper_pcis,
                topo_role=snap.topo_role,
                tp_degree=snap.tp_degree,
                state="READY" if snap.verified else ("ISOLATED" if snap.isolated else "LEGACY"),
                snapshot=snap,
            )
            self._cv.notify_all()
        return snap

    def unregister_child(self, child_id: str, *, expected_topo_gen: int | None = None) -> None:
        with self._mu:
            rec = self._children.get(child_id)
            if rec is None:
                return
            if expected_topo_gen is not None and rec.topo_gen != int(expected_topo_gen):
                return
            del self._children[child_id]
            self._cv.notify_all()

    def children_snapshot(self) -> dict[str, ChildRecord]:
        with self._mu:
            return {k: dataclasses.replace(v) for k, v in self._children.items()}

    def register_standby(self, pci: str, *, card_env: dict[str, str] | None = None) -> bool:
        """Register an idle discrete secondary PCI as a StandbySlot (`STANDBY_FREE`)."""
        p = normalize_pci(pci)
        if not p:
            return False
        with self._mu:
            if p in self._standby:
                return True
            if p in self._isolated_pcis or p in self._snapshot.stage_pcis or p in self._snapshot.helper_pcis:
                return False
            self._standby[p] = StandbySlot(
                pci=p,
                state=STANDBY_FREE,
                card_env=dict(card_env) if card_env else {"XESTRATA_GPU_PCI": p},
            )
            self._cv.notify_all()
            return True

    def standby_state(self, pci: str) -> str | None:
        p = normalize_pci(pci)
        with self._mu:
            sl = self._standby.get(p)
            return sl.state if sl is not None else None

    def _release_wake_ticket_locked(self, sl: StandbySlot) -> None:
        wtid = sl.wake_ticket_id
        if wtid is not None:
            sl.wake_ticket_id = None
            self._tickets.pop(wtid, None)

    def reserve_replica_wake(self, pci: str, child_id: str) -> tuple[bool, int, int, str]:
        """Atomic pre-spawn CAS: `STANDBY_FREE -> REPLICA_WAKING` BEFORE launching any child process (v2 §5.6, B21)."""
        p = normalize_pci(pci)
        with self._mu:
            if (
                self._predrain_active
                or self._snapshot.isolated
                or p in self._isolated_pcis
                or self._global_closed > 0
                or self._closed_pcis.get(p, 0) > 0
            ):
                return False, 0, 0, "predrain_or_isolated_or_closed"
            sl = self._standby.get(p)
            if sl is None:
                return False, 0, 0, "not_registered_standby"
            if sl.state != STANDBY_FREE or sl.image_waiting or sl.active_tokens:
                return False, 0, 0, f"standby_busy:{sl.state}"
            gen = max(self._next_topo_gen, int(self._snapshot.topo_gen) + 1)
            self._next_topo_gen = gen + 1
            sl.wake_nonce += 1
            sl.state = REPLICA_WAKING
            sl.child_id = child_id
            sl.topo_gen = gen
            sl.pid = None
            sl.proc_start = None
            sl.owner = child_id
            wtid = uuid.uuid4().hex
            sl.wake_ticket_id = wtid
            self._tickets[wtid] = (f"wake:{child_id}", gen, frozenset({p}))
            self._cv.notify_all()
            return True, gen, sl.wake_nonce, ""

    def is_wake_still_valid(self, pci: str, child_id: str, topo_gen: int, wake_nonce: int) -> bool:
        """True iff this wake reservation is still the active, unpreempted owner before calling spawn."""
        p = normalize_pci(pci)
        with self._mu:
            sl = self._standby.get(p)
            if sl is None:
                return False
            return bool(
                sl.child_id == child_id
                and sl.topo_gen == topo_gen
                and sl.wake_nonce == wake_nonce
                and sl.state == REPLICA_WAKING
                and not sl.image_waiting
                and not self._predrain_active
                and not self._snapshot.isolated
                and p not in self._isolated_pcis
                and self._global_closed == 0
                and self._closed_pcis.get(p, 0) == 0
            )

    def confirm_replica_open(
        self,
        pci: str,
        child_id: str,
        topo_gen: int,
        nonce: int,
        snap: TopoSnapshot,
        *,
        held_mib: int = 0,
        ledger_eid: str | None = None,
    ) -> bool:
        """Promote `REPLICA_WAKING -> REPLICA_OPEN` iff `(pci, child_id, topo_gen, wake_nonce)` still matches and
        no image preemption transitioned the slot to `REPLICA_DRAINING` during spawn (B21)."""
        p = normalize_pci(pci)
        with self._mu:
            sl = self._standby.get(p)
            if sl is None or sl.child_id != child_id or sl.topo_gen != topo_gen or sl.wake_nonce != nonce:
                return False
            if not snap.verified or snap.topo_role != "alone" or snap.stage_pcis != (p,):
                sl.state = STANDBY_ISOLATED
                sl.nonce += 1
                sl.isolated_reason = f"standby child INFO invalid ({snap.error_reason or snap.topo_role})"
                self._isolated_pcis.add(p)
                self._cv.notify_all()
                return False
            if sl.state != REPLICA_WAKING or sl.image_waiting:
                # Image arrived while waking: keep wake ticket held until caller unloads and calls cancel_replica_wake.
                sl.pid = snap.pid
                sl.proc_start = snap.proc_start
                sl.held_mib = max(0, int(held_mib))
                sl.replica_ledger_eid = ledger_eid
                self._cv.notify_all()
                return False
            sl.state = REPLICA_OPEN
            sl.pid = snap.pid
            sl.proc_start = snap.proc_start
            sl.held_mib = max(0, int(held_mib))
            sl.replica_ledger_eid = ledger_eid
            self._release_wake_ticket_locked(sl)
            self._cv.notify_all()
            return True

    def cancel_replica_wake(
        self,
        pci: str,
        child_id: str,
        topo_gen: int,
        nonce: int,
        *,
        spawn_started: bool = False,
        verified_exited: bool = True,
    ) -> None:
        """Safely unwind a cancelled or failed `REPLICA_WAKING` reservation without leaking ownership (B21)."""
        p = normalize_pci(pci)
        with self._mu:
            sl = self._standby.get(p)
            if sl is None or sl.child_id != child_id or sl.topo_gen != topo_gen or sl.wake_nonce != nonce:
                return
            self._release_wake_ticket_locked(sl)
            if sl.state == STANDBY_ISOLATED or p in self._isolated_pcis:
                sl.state = STANDBY_ISOLATED
                if verified_exited:
                    sl.child_id = ""
                    sl.pid = None
                    sl.proc_start = None
                    sl.held_mib = 0
                    sl.replica_ledger_eid = None
            elif spawn_started and not verified_exited:
                sl.state = STANDBY_ISOLATED
                sl.nonce += 1
                sl.isolated_reason = "wake failed with unverified child exit"
                self._isolated_pcis.add(p)
            elif sl.state == REPLICA_DRAINING or sl.image_waiting:
                # Image eviction owns the transition; clear child identity without clobbering REPLICA_DRAINING.
                sl.child_id = ""
                sl.pid = None
                sl.proc_start = None
                sl.held_mib = 0
                sl.replica_ledger_eid = None
            else:
                sl.state = STANDBY_FREE
                sl.child_id = ""
                sl.pid = None
                sl.proc_start = None
                sl.held_mib = 0
                sl.replica_ledger_eid = None
            self._cv.notify_all()

    def release_standby_replica(
        self,
        pci: str,
        child_id: str,
        topo_gen: int,
        *,
        verified_exited: bool,
        pid: int | None = None,
        proc_start: float | None = None,
    ) -> None:
        """Reset a standby slot to `STANDBY_FREE` after verified unload/close, or isolate on unverified exit."""
        p = normalize_pci(pci)
        drop_env: dict[str, str] | None = None
        drop_eid: str | None = None
        drop_pid = pid
        drop_start = proc_start
        drop_gen = topo_gen
        with self._mu:
            sl = self._standby.get(p)
            if sl is None:
                return
            if child_id and sl.child_id and sl.child_id != child_id:
                return
            if topo_gen > 0 and sl.topo_gen > 0 and sl.topo_gen != topo_gen:
                return
            drop_env = dict(sl.card_env) if sl.card_env else {"XESTRATA_GPU_PCI": p}
            drop_eid = sl.replica_ledger_eid
            if drop_pid is None:
                drop_pid = sl.pid
            if drop_start is None:
                drop_start = sl.proc_start
            if drop_gen <= 0:
                drop_gen = sl.topo_gen
            self._release_wake_ticket_locked(sl)
            if not verified_exited:
                sl.state = STANDBY_ISOLATED
                sl.nonce += 1
                sl.isolated_reason = "standby child unload could not verify process exit"
                self._isolated_pcis.add(p)
            elif sl.state in (REPLICA_OPEN, REPLICA_WAKING) and not sl.image_waiting and not sl.active_tokens:
                sl.state = STANDBY_FREE
                sl.child_id = ""
                sl.pid = None
                sl.proc_start = None
                sl.held_mib = 0
                sl.replica_ledger_eid = None
            self._cv.notify_all()
        if verified_exited and drop_pid is not None and drop_gen > 0 and drop_env is not None:
            from serve import images as img
            with contextlib.suppress(Exception):
                led = vram_ledger.Ledger(img.gpu_key(drop_env))
                led.drop_generation((p, drop_pid, drop_start, drop_gen), entry_id=drop_eid)

    def evict_standby_for_image(
        self,
        pci: str,
        owner: str,
        need_mib: int,
        *,
        unload_fn: Callable[[], tuple[bool, int | None, float | None]] | None = None,
        free_probe_fn: Callable[[], int | None] | None = None,
        cancel: threading.Event | None = None,
        deadline_s: float = 120.0,
        say: Callable[[str], None] | None = None,
    ) -> LeaseToken:
        """Evict a StandbySlot (`STANDBY_FREE|REPLICA_WAKING|REPLICA_OPEN -> IMAGE_RESERVING -> REPLICA_LOANED`)
        using verified PID exit, generation-scoped ledger drop, settling + 2x fresh free AND check (B21, B22)."""
        p = normalize_pci(pci)
        dl = time.monotonic() + max(1.0, float(deadline_s))

        with self._mu:
            if self._predrain_active or self._snapshot.isolated or p in self._isolated_pcis:
                raise TopologyIsolated(f"standby PCI {p} is isolated or under global PreDrain")
            sl = self._standby.get(p)
            if sl is None:
                raise LeaseError(f"PCI {p} is not a registered standby slot")
            if sl.state == STANDBY_ISOLATED:
                raise TopologyIsolated(f"standby PCI {p} is isolated: {sl.isolated_reason}")

            # Wait briefly if another transition is already draining/returning.
            while sl.state in (REPLICA_DRAINING, IMAGE_RESERVING, RETURNING):
                if cancel is not None and cancel.is_set():
                    raise LeaseError("cancelled waiting for standby slot transition")
                rem = dl - time.monotonic()
                if rem <= 0:
                    raise LeaseError(f"timed out waiting for standby PCI {p} (state={sl.state})")
                self._cv.wait(timeout=min(0.05, rem))

            if sl.state == REPLICA_LOANED:
                # Re-entrant image borrow on an already-loaned standby slot.
                tok = LeaseToken(
                    token_id=uuid.uuid4().hex,
                    pci=p,
                    topo_gen=sl.topo_gen,
                    pid=None,
                    proc_start=None,
                    owner=owner,
                )
                sl.active_tokens[tok.token_id] = tok
                self._cv.notify_all()
                return tok

            was_free = (sl.state == STANDBY_FREE)
            prev_state = sl.state
            prev_child_id = sl.child_id
            prev_gen = sl.topo_gen
            prev_pid = sl.pid
            prev_start = sl.proc_start
            prev_card_env = dict(sl.card_env) if sl.card_env else {"XESTRATA_GPU_PCI": p}
            sl.image_waiting = True
            sl.nonce += 1
            op_nonce = sl.nonce
            if was_free:
                sl.state = IMAGE_RESERVING
            else:
                sl.state = REPLICA_DRAINING
            self._cv.notify_all()

        # Step 1: close admission for ONLY this secondary PCI (never blocks E0!).
        adm = self._close_admission({p})
        try:
            if not was_free:
                if not self.wait_drain({p}, dl, cancel=cancel):
                    cancelled = cancel is not None and cancel.is_set()
                    same_alive = False
                    if cancelled and prev_pid is not None:
                        live_start = vram_ledger.process_start(prev_pid)
                        same_alive = (
                            live_start is not None
                            and (prev_start is None or abs(live_start - prev_start) < 1e-3)
                        )
                    with self._mu:
                        sl = self._standby.get(p)
                        if sl is not None and sl.nonce == op_nonce:
                            if cancelled:
                                sl.image_waiting = False
                                if prev_state == REPLICA_WAKING:
                                    if sl.wake_ticket_id is not None and sl.wake_ticket_id in self._tickets:
                                        sl.state = REPLICA_WAKING
                                    elif sl.state == STANDBY_ISOLATED or p in self._isolated_pcis:
                                        sl.state = STANDBY_ISOLATED
                                    else:
                                        sl.state = STANDBY_FREE
                                else:
                                    sl.state = prev_state if same_alive else STANDBY_FREE
                            else:
                                sl.state = STANDBY_ISOLATED
                                sl.isolated_reason = "standby drain deadline exceeded before image eviction"
                                sl.image_waiting = False
                                self._isolated_pcis.add(p)
                            self._cv.notify_all()
                    if cancelled:
                        raise LeaseError(f"cancelled while waiting for standby PCI {p} to drain")
                    raise TopologyIsolated(f"standby PCI {p} failed to drain before image eviction")

                exited_ok = True
                child_pid = prev_pid
                child_start = prev_start
                if unload_fn is not None:
                    exited_ok, child_pid, child_start = unload_fn()

                # Verify process genuinely exited (no PID reuse) rather than trusting callback/flag alone (B22).
                if not exited_ok:
                    with self._mu:
                        sl = self._standby.get(p)
                        if sl is not None and sl.nonce == op_nonce:
                            sl.state = STANDBY_ISOLATED
                            sl.isolated_reason = "standby child unload did not complete cleanly"
                            sl.image_waiting = False
                            self._isolated_pcis.add(p)
                            self._cv.notify_all()
                    raise TopologyIsolated(f"standby PCI {p} child unload failed")

                if child_pid is not None:
                    live_start = vram_ledger.process_start(child_pid)
                    still_same_proc = (
                        live_start is not None
                        and (child_start is None or abs(live_start - child_start) < 1e-3)
                    )
                    if still_same_proc:
                        with self._mu:
                            sl = self._standby.get(p)
                            if sl is not None and sl.nonce == op_nonce:
                                sl.state = STANDBY_ISOLATED
                                sl.isolated_reason = f"standby child pid={child_pid} still alive after unload"
                                sl.image_waiting = False
                                self._isolated_pcis.add(p)
                                self._cv.notify_all()
                        raise TopologyIsolated(f"standby PCI {p} child pid={child_pid} still alive after unload")

                # Drop ONLY this exact child generation's hold in vram_ledger (never touch other holders).
                if child_pid is not None and prev_gen > 0:
                    from serve import images as img
                    led_drop = vram_ledger.Ledger(img.gpu_key(prev_card_env))
                    with contextlib.suppress(Exception):
                        led_drop.drop_generation((p, child_pid, child_start, prev_gen))

                if prev_child_id:
                    self.unregister_child(prev_child_id, expected_topo_gen=prev_gen)

                with self._mu:
                    sl = self._standby.get(p)
                    if sl is None or sl.nonce != op_nonce or sl.state == STANDBY_ISOLATED or p in self._isolated_pcis:
                        raise TopologyIsolated(f"standby PCI {p} state mutated or isolated during eviction")
                    sl.state = IMAGE_RESERVING
                    sl.child_id = ""
                    sl.pid = None
                    sl.proc_start = None
                    sl.held_mib = 0
                    sl.replica_ledger_eid = None
                    self._cv.notify_all()

            # Step 2: settling + 2 fresh free VRAM samples + ledger.room AND ledger.reserve (B22).
            time.sleep(0.15)
            s1 = free_probe_fn() if free_probe_fn is not None else None
            time.sleep(0.05)
            s2 = free_probe_fn() if free_probe_fn is not None else None
            if free_probe_fn is not None and (s1 is None or s2 is None):
                with self._mu:
                    sl = self._standby.get(p)
                    if sl is not None and sl.nonce == op_nonce:
                        sl.state = STANDBY_ISOLATED
                        sl.isolated_reason = "fresh free VRAM unreadable during IMAGE_RESERVING"
                        sl.image_waiting = False
                        self._isolated_pcis.add(p)
                        self._cv.notify_all()
                raise TopologyIsolated(f"standby PCI {p} fresh free VRAM unreadable")

            fresh_free = min(s1, s2) if (s1 is not None and s2 is not None) else None
            from serve import images as img
            led = vram_ledger.Ledger(img.gpu_key(prev_card_env))
            room = led.room(fresh_free) if fresh_free is not None else None
            eff_avail = min(x for x in (fresh_free, room) if x is not None) if (
                fresh_free is not None or room is not None
            ) else None
            if eff_avail is not None and int(need_mib) > int(eff_avail):
                with self._mu:
                    sl = self._standby.get(p)
                    if sl is not None and sl.nonce == op_nonce:
                        sl.state = STANDBY_FREE
                        sl.image_waiting = False
                        self._cv.notify_all()
                raise LeaseError(
                    f"standby PCI {p} insufficient verified VRAM ({eff_avail} MiB < {need_mib} MiB)"
                )

            reserve_eid = led.reserve(max(1, int(need_mib)), owner, fresh_free) if fresh_free is not None else None
            if fresh_free is not None and reserve_eid is None:
                with self._mu:
                    sl = self._standby.get(p)
                    if sl is not None and sl.nonce == op_nonce:
                        sl.state = STANDBY_FREE
                        sl.image_waiting = False
                        self._cv.notify_all()
                raise LeaseError(f"standby PCI {p} vram_ledger.reserve refused {need_mib} MiB")

            with self._mu:
                sl = self._standby.get(p)
                if sl is None or sl.nonce != op_nonce or sl.state != IMAGE_RESERVING:
                    if reserve_eid is not None:
                        with contextlib.suppress(Exception):
                            led.remove(reserve_eid)
                    raise TopologyIsolated(f"standby PCI {p} state mutated before LOANED")
                sl.state = REPLICA_LOANED
                sl.image_waiting = False
                sl.image_reserve_eid = reserve_eid
                tok = LeaseToken(
                    token_id=uuid.uuid4().hex,
                    pci=p,
                    topo_gen=sl.topo_gen,
                    pid=None,
                    proc_start=None,
                    owner=owner,
                )
                sl.active_tokens[tok.token_id] = tok
                self._cv.notify_all()
            if say:
                say(f"standby GPU {p} handed over to {owner} ({fresh_free} MiB verified free)")
            return tok
        finally:
            self._open_admission(*adm)

    def consume_standby_image_reservation(self, token: LeaseToken | None) -> None:
        """Drop the temporary handover RESERVED ledger entry once image's own `ledger_fit` takes ownership."""
        if token is None or token.noop_free:
            return
        p = normalize_pci(token.pci)
        release_eid: str | None = None
        card_env: dict[str, str] | None = None
        with self._mu:
            sl = self._standby.get(p)
            if sl is None or token.token_id not in sl.active_tokens:
                return
            if sl.image_reserve_eid is not None:
                release_eid = sl.image_reserve_eid
                sl.image_reserve_eid = None
                card_env = dict(sl.card_env) if sl.card_env else {"XESTRATA_GPU_PCI": p}
        if release_eid is not None and card_env is not None:
            from serve import images as img
            with contextlib.suppress(Exception):
                vram_ledger.Ledger(img.gpu_key(card_env)).remove(release_eid)

    def return_standby_image(
        self,
        token: LeaseToken | None,
        *,
        cooldown_s: float = REOPEN_DELAY_S,
        say: Callable[[str], None] | None = None,
    ) -> None:
        """Return an image LeaseToken on a StandbySlot: `REPLICA_LOANED -> RETURNING -> STANDBY_FREE` after cooldown."""
        if token is None or token.noop_free:
            return
        p = normalize_pci(token.pci)
        release_eid: str | None = None
        card_env: dict[str, str] | None = None
        arm_nonce: int | None = None
        with self._mu:
            sl = self._standby.get(p)
            if sl is None or token.token_id not in sl.active_tokens:
                return
            del sl.active_tokens[token.token_id]
            if not sl.active_tokens and sl.state == REPLICA_LOANED:
                sl.state = RETURNING
                sl.nonce += 1
                arm_nonce = sl.nonce
                sl.last_return_mono = time.monotonic()
                release_eid = sl.image_reserve_eid
                sl.image_reserve_eid = None
                card_env = dict(sl.card_env) if sl.card_env else {"XESTRATA_GPU_PCI": p}
            self._cv.notify_all()

        if release_eid is not None and card_env is not None:
            from serve import images as img
            with contextlib.suppress(Exception):
                vram_ledger.Ledger(img.gpu_key(card_env)).remove(release_eid)

        if arm_nonce is not None:
            nonce_cap = int(arm_nonce)

            def _finish_return(pci_cap: str = p, nonce_expect: int = nonce_cap) -> None:
                with self._mu:
                    sl2 = self._standby.get(pci_cap)
                    if sl2 is None or sl2.nonce != nonce_expect or sl2.state != RETURNING:
                        return
                    if sl2.active_tokens or sl2.image_waiting:
                        return
                    sl2.state = STANDBY_FREE
                    self._cv.notify_all()
                if say:
                    say(f"standby GPU {pci_cap} returned to STANDBY_FREE after cooldown")

            if cooldown_s <= 0.0:
                _finish_return()
            else:
                idle_watch.watch.add(float(cooldown_s), _finish_return)

    def resync_isolated_standby(self, pci: str, *, verified_clean: bool = True) -> bool:
        """Explicit recovery `ISOLATED -> STANDBY_FREE` after verified child exit and VRAM resync (v2 §5.6)."""
        p = normalize_pci(pci)
        if not verified_clean:
            return False
        with self._mu:
            sl = self._standby.get(p)
            if sl is None or sl.state != STANDBY_ISOLATED:
                return False
            self._release_wake_ticket_locked(sl)
            sl.state = STANDBY_FREE
            sl.isolated_reason = ""
            sl.child_id = ""
            sl.pid = None
            sl.proc_start = None
            sl.held_mib = 0
            sl.image_waiting = False
            sl.active_tokens.clear()
            self._isolated_pcis.discard(p)
            self._cv.notify_all()
            return True
