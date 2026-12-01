# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/diagnose.py - self-measurement and reproducibility verification suite for XeStrata servers.

Runs a fixed four-point workload against a running XeStrata server (both generate.cpp and plain_generate.cpp engines)
and writes DIR/diagnose.json and DIR/diagnose.md:

  1. decode by category : code, reasoning, prose, json, file_edit, summarization prompts to EOS
  2. concurrency sweep  : 1, 2, 4, 8 parallel fixed-length decode streams (levels above server max_slots are skipped)
  3. prefill sweep      : 1k, 4k, 16k, 64k token prefill + short decode (depths above max_context are skipped)
  4. interference       : arriving prefill injected while a decode stream is active (arriving TTFT and active stall)

Each point runs once unmeasured as a warmup, followed by `runs` measured repetitions (default 3).  Every request
carries a deterministic per-run/per-stream tag; any prefix-cache hit (`cached_tokens > 0` or `cache_n > 0`) or request
failure marks the verdict `NOT A MEASUREMENT` and exits non-zero.  `--baseline FILE` verifies `workload.fingerprint`
and exact generated token parity against an earlier `diagnose.json`.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import datetime
import glob
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from serve import envvars, hardware

SCHEMA_VERSION = 1
MAX_SPREAD_PCT = 5.0
MAX_START_TEMP_SPREAD_C = 10.0

DEFAULT_RUNS = 3
DEFAULT_CONCURRENCY: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_PREFILL_TOKENS: tuple[int, ...] = (1024, 4096, 16384, 65536)
DEFAULT_CATEGORY_MAX_TOKENS = 256
DEFAULT_CONCURRENCY_TOKENS = 128
DEFAULT_PREFILL_DECODE_TOKENS = 32
DEFAULT_INTERFERENCE_DECODE_TOKENS = 192
DEFAULT_INTERFERENCE_PREFILL_TOKENS = 2048
DEFAULT_TEMPERATURE = 1.0
DEFAULT_SEED_BASE = 1000
DEFAULT_TAG_PREFIX = "xestrata-diag-v1"
DEFAULT_TIMEOUT_S = 1800.0
CTX_SAFETY_MARGIN = 64

# Allow-listed environment variable names recorded by NAME ONLY (never values, paths, or secrets).
ENV_ALLOWLIST_XESTRATA: tuple[str, ...] = (
    "ADMIT_MAX_WAIT_S",
    "ADMIT_SHORT_FIRST",
    "BLOCKING_CONSOLE",
    "CONTEXT_COMPRESS",
    "DEVICE",
    "DRAFT_COSTS_DIR",
    "EXP_MODE",
    "GPU_PCI",
    "KV_GROW_HOLD",
    "LAYER_SPLIT",
    "LOOP_GUARD",
    "MAX_ALLOC_MIB",
    "NO_XMX",
    "REASONING_LOOP_RECOVERY",
    "REASONING_NO_REOPEN",
    "SCRIPT_GUARD",
    "THREADS",
    "VRAM_LIMIT_MIB",
)

ENV_ALLOWLIST_RUNTIME: tuple[str, ...] = (
    "CUDA_VISIBLE_DEVICES",
    "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
    "HIP_VISIBLE_DEVICES",
    "HSA_OVERRIDE_GFX_VERSION",
    "OMP_NUM_THREADS",
    "ONEAPI_DEVICE_SELECTOR",
    "ROCR_VISIBLE_DEVICES",
    "SYCL_CACHE_PERSISTENT",
    "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS",
    "ZE_AFFINITY_MASK",
)

NOT_MEASURED_ITEMS: tuple[str, ...] = (
    "Per-dispatch device kernel time (requires engine-internal profiler / play-path hooks)",
    "Expert-streaming, placement migration, and PCIe link traffic counters per phase",
    "Op-level oracle correctness window against reference kernels",
)

CATEGORY_ORDER: tuple[str, ...] = (
    "code",
    "reasoning",
    "prose",
    "json",
    "file_edit",
    "summarization",
)

CATEGORY_PROMPTS: dict[str, str] = {
    "code": (
        "Write a concise, self-contained Python class `TTLCache` implementing an LRU cache with O(1) "
        "`get(key)` and `put(key, value, ttl_s)` using `collections.OrderedDict` and `time.monotonic`. "
        "Include type annotations and a brief docstring."
    ),
    "reasoning": (
        "Three sealed crates are labeled 'Apples', 'Oranges', and 'Mixed', and every label is wrong. "
        "You may draw one fruit from a single crate without looking inside. Explain step by step which "
        "crate to draw from and how to deduce the true contents of all three crates, then state the rule clearly."
    ),
    "prose": (
        "Write three concise paragraphs explaining how deep ocean thermohaline circulation transports heat "
        "from low latitudes toward polar regions, why salinity and temperature gradients drive sinking water "
        "masses, and how regional climate patterns respond to changes in overturning strength."
    ),
    "json": (
        "Return only a valid JSON object (no markdown fences or commentary) representing a release manifest "
        "with keys `release` (string), `date` (YYYY-MM-DD), and `modules` (array of 4 objects each with "
        "`name`, `version`, `sha256_prefix`, and `depends_on` list)."
    ),
    "file_edit": (
        "Inspect the Python function below, which has two bugs (an off-by-one boundary error and an unclosed "
        "file handle on exception), and reply with a concise unified diff fixing both bugs:\n\n"
        "```python\n"
        "def read_tail_lines(path: str, limit: int) -> list[str]:\n"
        "    if limit <= 0:\n"
        "        return []\n"
        "    fh = open(path, 'r', encoding='utf-8')\n"
        "    lines = fh.read().splitlines()\n"
        "    fh.close()\n"
        "    if len(lines) <= limit:\n"
        "        return lines\n"
        "    return lines[len(lines) - limit + 1:]\n"
        "```"
    ),
    "summarization": (
        "Summarize the following technical passage in five concise bullet points:\n\n"
        "Replicated state machines maintain fault tolerance by recording every state transition in an "
        "append-only log replicated across a quorum of nodes. A leader orders client commands, assigns "
        "monotonically increasing log indices and term numbers, and commits entries once a majority "
        "acknowledges durable storage. Over long uptimes, unbounded log growth increases recovery time "
        "and disk consumption. To bound log size, nodes periodically serialize their current state machine "
        "memory into an immutable snapshot tagged with the last included index and term, then discard earlier "
        "log segments. Followers that fall far behind receive the snapshot in chunks before catching up via "
        "regular append RPCs. Because snapshotting runs concurrently with request execution, implementations "
        "often use copy-on-write pages or versioned trees so foreground latency stays predictable."
    ),
}

_CORPUS_WORDS: tuple[str, ...] = (
    "river", "stone", "market", "lantern", "copper", "winter", "garden", "signal",
    "harbor", "needle", "orbit", "velvet", "canyon", "ember", "ledger", "quartz",
    "meadow", "anchor", "violet", "thunder", "timber", "silver", "beacon", "canvas",
    "bridge", "mirror", "marble", "forest", "planet", "stream", "glacier", "compass",
)

_LINK_SPEED_GEN: dict[float, int] = {
    2.5: 1,
    5.0: 2,
    8.0: 3,
    16.0: 4,
    32.0: 5,
    64.0: 6,
}


# ------------------------------------------------------------------------------------------------ config & helpers
@dataclasses.dataclass(frozen=True)
class DiagnoseConfig:
    """Configuration for a diagnose measurement run."""

    runs: int = DEFAULT_RUNS
    concurrency_levels: tuple[int, ...] = DEFAULT_CONCURRENCY
    prefill_tokens: tuple[int, ...] = DEFAULT_PREFILL_TOKENS
    category_max_tokens: int = DEFAULT_CATEGORY_MAX_TOKENS
    concurrency_tokens: int = DEFAULT_CONCURRENCY_TOKENS
    prefill_decode_tokens: int = DEFAULT_PREFILL_DECODE_TOKENS
    interference_decode_tokens: int = DEFAULT_INTERFERENCE_DECODE_TOKENS
    interference_prefill_tokens: int = DEFAULT_INTERFERENCE_PREFILL_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    seed_base: int = DEFAULT_SEED_BASE
    tag_prefix: str = DEFAULT_TAG_PREFIX
    timeout_s: float = DEFAULT_TIMEOUT_S
    warmup: bool = True
    max_spread_pct: float = MAX_SPREAD_PCT
    max_start_temp_spread_c: float = MAX_START_TEMP_SPREAD_C
    categories: tuple[str, ...] = CATEGORY_ORDER


def parse_token_list(raw: str) -> tuple[int, ...]:
    """Parse comma-separated token sizes such as '1k,4k,16k,64k' or '1024,4096'."""
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        mult = 1
        if s.endswith("k"):
            mult = 1024
            s = s[:-1]
        elif s.endswith("m"):
            mult = 1024 * 1024
            s = s[:-1]
        val = int(s) * mult
        if val <= 0:
            raise ValueError(f"token count must be positive, got {part!r}")
        out.append(val)
    if not out:
        raise ValueError("token list must not be empty")
    return tuple(out)


def parse_int_list(raw: str) -> tuple[int, ...]:
    """Parse comma-separated positive integers."""
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val <= 0:
            raise ValueError(f"value must be positive, got {part!r}")
        out.append(val)
    if not out:
        raise ValueError("list must not be empty")
    return tuple(out)


def deterministic_seed(seed_base: int, key: str) -> int:
    """Return a deterministic positive 31-bit integer seed (always >= 1, since seed <= 0 is unset)."""
    digest = hashlib.sha256(f"{seed_base}|{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return val if val > 0 else 1


def canonical_sha256(obj: Any) -> str:
    """Stable SHA-256 hex digest of a JSON-serializable object."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def sanitize_model_name(name: str | None) -> str:
    """Ensure a model identifier carries no filesystem path."""
    if not name:
        return "unknown"
    text = str(name).strip()
    if "/" in text or "\\" in text:
        base = os.path.basename(text.rstrip("/\\"))
        return base or "unknown"
    return text


def build_prefill_prompt(target_tokens: int, tag: str) -> str:
    """Build a deterministic prompt of approximately `target_tokens` BPE tokens prefixed with `tag`."""
    # Each space-prefixed common word encodes to ~1 BPE token; reserve headroom for header, tail, and template tokens.
    words_needed = max(32, target_tokens - 48)
    rng = random.Random(deterministic_seed(7919, f"prefill:{target_tokens}"))
    body = " ".join(rng.choice(_CORPUS_WORDS) for _ in range(words_needed))
    return (
        f"[{tag}]\n"
        "Read the token stream below and then produce a continuous technical catalog of themes without stopping "
        "early.\n"
        f"{body}\n\n"
        "List and elaborate on the recurring motifs in continuous prose."
    )


def build_fixed_decode_prompt(tag: str, target_tokens: int) -> str:
    """Build a deterministic prompt intended to decode continuously to `target_tokens`."""
    min_words = max(120, int(target_tokens * 1.5))
    return (
        f"[{tag}]\n"
        f"Write a continuous, uninterrupted technical specification of at least {min_words} words covering "
        "memory hierarchy, cache coherence, instruction scheduling, branch prediction, virtual memory translation, "
        "and GPU warp/sub-group execution. Do not conclude early or add a summary until complete."
    )


def build_category_prompt(category: str, tag: str) -> str:
    """Return the tagged prompt for a decode category."""
    return f"[{tag}]\n{CATEGORY_PROMPTS[category]}"


# ------------------------------------------------------------------------------------------------ pure statistics
def percentile(values: Sequence[float], q: float) -> float | None:
    """Compute percentile q in [0, 100] with linear interpolation; None for an empty sequence."""
    if not values:
        return None
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    frac = pos - lo
    return xs[lo] * (1.0 - frac) + xs[hi] * frac


def _round_opt(val: float | None, digits: int = 3) -> float | None:
    return round(val, digits) if val is not None and math.isfinite(val) else None


def summarize_series(values: Sequence[float | None], digits: int = 3) -> dict[str, Any]:
    """Summarize numeric samples; every statistic over an empty set is None with count=0."""
    xs = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(xs)
    if n == 0:
        return {
            "count": 0,
            "min": None,
            "median": None,
            "p95": None,
            "max": None,
            "mean": None,
            "stdev": None,
            "spread_pct": None,
        }
    mn = min(xs)
    mx = max(xs)
    med = float(statistics.median(xs))
    p95 = percentile(xs, 95.0)
    mean = float(statistics.fmean(xs))
    stdev = float(statistics.stdev(xs)) if n >= 2 else 0.0
    spread_pct: float | None = None
    if n >= 2:
        if med > 0.0:
            spread_pct = ((mx - mn) / med) * 100.0
        elif mx == mn:
            spread_pct = 0.0
    return {
        "count": n,
        "min": _round_opt(mn, digits),
        "median": _round_opt(med, digits),
        "p95": _round_opt(p95, digits),
        "max": _round_opt(mx, digits),
        "mean": _round_opt(mean, digits),
        "stdev": _round_opt(stdev, digits),
        "spread_pct": _round_opt(spread_pct, 3),
    }


def evaluate_stability(
    headline_metrics: Sequence[tuple[str, dict[str, Any]]],
    max_spread_pct: float = MAX_SPREAD_PCT,
) -> dict[str, Any]:
    """Judge stability from headline metric summaries (`spread_pct > max_spread_pct` -> UNSTABLE)."""
    checked: list[dict[str, Any]] = []
    unstable: list[dict[str, Any]] = []
    for name, summary in headline_metrics:
        count = int(summary.get("count") or 0)
        spread = summary.get("spread_pct")
        if count < 2 or spread is None:
            continue
        entry = {
            "metric": name,
            "count": count,
            "median": summary.get("median"),
            "min": summary.get("min"),
            "max": summary.get("max"),
            "spread_pct": spread,
        }
        checked.append(entry)
        if float(spread) > max_spread_pct:
            unstable.append(entry)
    if not checked:
        verdict = "not judged"
    elif unstable:
        verdict = "UNSTABLE"
    else:
        verdict = "stable"
    return {
        "verdict": verdict,
        "max_spread_pct": max_spread_pct,
        "checked": checked,
        "unstable": unstable,
    }


# ------------------------------------------------------------------------------------------------ host & GPU probes
def _read_text_opt(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int_opt(path: str | Path) -> int | None:
    text = _read_text_opt(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_pcie_gen(text: str | None) -> int | None:
    if not text:
        return None
    try:
        return _LINK_SPEED_GEN.get(float(text.split()[0]))
    except (ValueError, IndexError):
        return None


def collect_env_names(env: Mapping[str, str] | None = None) -> list[str]:
    """Return sorted allow-listed environment variable NAMES that are set (never values)."""
    src = os.environ if env is None else env
    names: list[str] = []
    for short in ENV_ALLOWLIST_XESTRATA:
        val = envvars.get(short, env=src)
        if val is not None and str(val) != "":
            names.append("XESTRATA_" + short)
    for var in ENV_ALLOWLIST_RUNTIME:
        val = src.get(var)
        if val is not None and str(val) != "":
            names.append(var)
    return sorted(set(names))


def collect_host_conditions(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Collect OS, kernel, CPU governor, THP, IOMMU, and memory facts (unavailable fields are None)."""
    is_linux = sys.platform.startswith("linux")
    governor: str | list[str] | None = None
    energy_pref: str | list[str] | None = None
    thp: str | None = None
    iommu: str | None = None
    load_1m: float | None = None

    if is_linux:
        govs = sorted({
            v for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")
            if (v := _read_text_opt(p))
        })
        if len(govs) == 1:
            governor = govs[0]
        elif govs:
            governor = govs

        epps = sorted({
            v for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/energy_performance_preference")
            if (v := _read_text_opt(p))
        })
        if len(epps) == 1:
            energy_pref = epps[0]
        elif epps:
            energy_pref = epps

        thp_raw = _read_text_opt("/sys/kernel/mm/transparent_hugepage/enabled")
        if thp_raw:
            m = re.search(r"\[([^]]+)\]", thp_raw)
            thp = m.group(1) if m else thp_raw

        cmdline = _read_text_opt("/proc/cmdline") or ""
        iommu_flags = [
            tok for tok in cmdline.split()
            if tok.startswith(("iommu=", "intel_iommu=", "amd_iommu="))
        ]
        if iommu_flags:
            iommu = " ".join(sorted(set(iommu_flags)))
        elif os.path.isdir("/sys/kernel/iommu_groups"):
            try:
                groups = os.listdir("/sys/kernel/iommu_groups")
                iommu = "enabled" if groups else "none"
            except OSError:
                iommu = None

        try:
            load_1m = round(os.getloadavg()[0], 2)
        except (AttributeError, OSError):
            load_1m = None

    ram = hardware.ram_gb()
    return {
        "os": platform.system() or None,
        "os_release": platform.release() or None,
        "kernel_release": platform.release() or None,
        "machine": platform.machine() or None,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(ram, 2) if ram > 0 else None,
        "cpu_governor": governor,
        "cpu_energy_pref": energy_pref,
        "thp": thp,
        "iommu": iommu,
        "load_1m": load_1m,
        "env_set": collect_env_names(env),
    }


def _intel_card_state(card_idx: int, dev: str, driver: str) -> dict[str, Any]:
    vendor_id = _read_text_opt(os.path.join(dev, "vendor"))
    device_id = _read_text_opt(os.path.join(dev, "device"))
    name = (
        hardware.pci_product_name(vendor_id, device_id)
        if vendor_id and device_id else None
    ) or f"Intel GPU ({driver})"

    temp_c: float | None = None
    mem_temp_c: float | None = None
    power_w: float | None = None
    power_cap_w: float | None = None
    hwmons = sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))
    if hwmons:
        hw = hwmons[0]
        temps: dict[str, float] = {}
        for f in sorted(glob.glob(os.path.join(hw, "temp*_input"))):
            v = _read_int_opt(f)
            if v is not None and v > 0:
                lbl = _read_text_opt(f.replace("_input", "_label")) or os.path.basename(f)
                temps[lbl] = v / 1000.0
        if temps:
            temp_c = temps.get("pkg", max(temps.values()))
            vram_temps = [v for k, v in temps.items() if k.startswith("vram")]
            if vram_temps:
                mem_temp_c = max(vram_temps)
        pw = _read_int_opt(os.path.join(hw, "power1_average"))
        if pw is None:
            pw = _read_int_opt(os.path.join(hw, "power1_input"))
        if pw is not None:
            power_w = round(pw / 1e6, 2)
        cap = _read_int_opt(os.path.join(hw, "power1_cap")) or _read_int_opt(os.path.join(hw, "power1_max"))
        if cap is not None and cap > 0:
            power_cap_w = round(cap / 1e6, 2)

    freq_cur = freq_min = freq_max = None
    if driver == "xe":
        fdir = os.path.join(dev, "tile0", "gt0", "freq0")
        freq_cur = _read_int_opt(os.path.join(fdir, "act_freq")) or _read_int_opt(os.path.join(fdir, "cur_freq"))
        freq_min = _read_int_opt(os.path.join(fdir, "min_freq"))
        freq_max = _read_int_opt(os.path.join(fdir, "max_freq"))
    else:
        drm_cards = sorted(glob.glob(os.path.join(dev, "drm", "card[0-9]*")))
        if drm_cards:
            cdir = drm_cards[0]
            freq_cur = _read_int_opt(os.path.join(cdir, "gt_act_freq_mhz")) or _read_int_opt(
                os.path.join(cdir, "gt_cur_freq_mhz")
            )
            freq_min = _read_int_opt(os.path.join(cdir, "gt_min_freq_mhz"))
            freq_max = _read_int_opt(os.path.join(cdir, "gt_max_freq_mhz"))

    perf_level: str | None = None
    if freq_min is not None and freq_max is not None:
        perf_level = "fixed" if freq_min == freq_max else "auto"

    return {
        "id": f"intel:{card_idx}",
        "vendor": "intel",
        "driver": driver,
        "name": name,
        "temp_c": round(temp_c, 1) if temp_c is not None else None,
        "junction_temp_c": None,
        "mem_temp_c": round(mem_temp_c, 1) if mem_temp_c is not None else None,
        "power_w": power_w,
        "power_cap_w": power_cap_w,
        "freq_cur_mhz": freq_cur,
        "freq_min_mhz": freq_min,
        "freq_max_mhz": freq_max,
        "perf_level": perf_level,
        "pcie_gen": _parse_pcie_gen(_read_text_opt(os.path.join(dev, "current_link_speed"))),
        "pcie_width": _read_int_opt(os.path.join(dev, "current_link_width")),
    }


def _amd_card_state(card_idx: int, dev: str) -> dict[str, Any]:
    vendor_id = _read_text_opt(os.path.join(dev, "vendor"))
    device_id = _read_text_opt(os.path.join(dev, "device"))
    name = (
        _read_text_opt(os.path.join(dev, "product_name"))
        or (hardware.pci_product_name(vendor_id, device_id) if vendor_id and device_id else None)
        or "AMD Radeon"
    )

    temp_c: float | None = None
    junction_temp_c: float | None = None
    mem_temp_c: float | None = None
    power_w: float | None = None
    power_cap_w: float | None = None
    hwmons = sorted(glob.glob(os.path.join(dev, "hwmon", "hwmon*")))
    if hwmons:
        hw = hwmons[0]
        for f in sorted(glob.glob(os.path.join(hw, "temp*_input"))):
            v = _read_int_opt(f)
            if v is None:
                continue
            lbl = (_read_text_opt(f.replace("_input", "_label")) or "").lower()
            c = round(v / 1000.0, 1)
            if lbl == "edge" or (not lbl and temp_c is None):
                temp_c = c
            elif lbl == "junction":
                junction_temp_c = c
            elif lbl == "mem":
                mem_temp_c = c
        if temp_c is None:
            t1 = _read_int_opt(os.path.join(hw, "temp1_input"))
            if t1 is not None:
                temp_c = round(t1 / 1000.0, 1)
        pw = _read_int_opt(os.path.join(hw, "power1_average"))
        if pw is None:
            pw = _read_int_opt(os.path.join(hw, "power1_input"))
        if pw is not None:
            power_w = round(pw / 1e6, 2)
        cap = _read_int_opt(os.path.join(hw, "power1_cap"))
        if cap is not None and cap > 0:
            power_cap_w = round(cap / 1e6, 2)

    perf_level = _read_text_opt(os.path.join(dev, "power_dpm_force_performance_level"))
    freq_cur = freq_min = freq_max = None
    sclk = _read_text_opt(os.path.join(dev, "pp_dpm_sclk"))
    if sclk:
        freqs: list[int] = []
        for line in sclk.splitlines():
            m = re.search(r"(\d+)\s*mhz", line, re.I)
            if m:
                mhz = int(m.group(1))
                freqs.append(mhz)
                if "*" in line:
                    freq_cur = mhz
        if freqs:
            freq_min, freq_max = min(freqs), max(freqs)

    return {
        "id": f"amd:{card_idx}",
        "vendor": "amd",
        "driver": "amdgpu",
        "name": name,
        "temp_c": temp_c,
        "junction_temp_c": junction_temp_c,
        "mem_temp_c": mem_temp_c,
        "power_w": power_w,
        "power_cap_w": power_cap_w,
        "freq_cur_mhz": freq_cur,
        "freq_min_mhz": freq_min,
        "freq_max_mhz": freq_max,
        "perf_level": perf_level,
        "pcie_gen": _parse_pcie_gen(_read_text_opt(os.path.join(dev, "current_link_speed"))),
        "pcie_width": _read_int_opt(os.path.join(dev, "current_link_width")),
    }


def _parse_smi_float(token: str) -> float | None:
    s = token.strip()
    if not s or "n/a" in s.lower() or "not supported" in s.lower():
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_smi_int(token: str) -> int | None:
    v = _parse_smi_float(token)
    return int(round(v)) if v is not None else None


def _nvidia_cards_state() -> list[dict[str, Any]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,temperature.gpu,power.draw,power.limit,"
        "clocks.current.graphics,clocks.max.graphics,pstate,pcie.link.gen.current,pcie.link.width.current",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0 or not res.stdout.strip():
        return []
    cards: list[dict[str, Any]] = []
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        idx = parts[0]
        pstate = parts[7] if parts[7] and "n/a" not in parts[7].lower() else None
        temp = _parse_smi_float(parts[2])
        power = _parse_smi_float(parts[3])
        cap = _parse_smi_float(parts[4])
        cards.append({
            "id": f"nvidia:{idx}",
            "vendor": "nvidia",
            "driver": "nvidia",
            "name": parts[1] or "NVIDIA GPU",
            "temp_c": round(temp, 1) if temp is not None else None,
            "junction_temp_c": None,
            "mem_temp_c": None,
            "power_w": round(power, 2) if power is not None else None,
            "power_cap_w": round(cap, 2) if cap is not None else None,
            "freq_cur_mhz": _parse_smi_int(parts[5]),
            "freq_min_mhz": None,
            "freq_max_mhz": _parse_smi_int(parts[6]),
            "perf_level": pstate,
            "pcie_gen": _parse_smi_int(parts[8]),
            "pcie_width": _parse_smi_int(parts[9]),
        })
    return cards


def sample_gpu_cards() -> list[dict[str, Any]]:
    """Best-effort snapshot of local GPU cards across Intel sysfs, AMD sysfs, and NVIDIA nvidia-smi."""
    cards: list[dict[str, Any]] = []
    if sys.platform.startswith("linux"):
        seen_devs: set[str] = set()
        intel_idx = 0
        amd_idx = 0
        for card in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
            if "-" in os.path.basename(card):
                continue
            dev = os.path.realpath(os.path.join(card, "device"))
            if not os.path.isdir(dev) or dev in seen_devs:
                continue
            drv_link = os.path.join(dev, "driver")
            driver = os.path.basename(os.path.realpath(drv_link)) if os.path.exists(drv_link) else ""
            if driver in ("xe", "i915"):
                seen_devs.add(dev)
                cards.append(_intel_card_state(intel_idx, dev, driver))
                intel_idx += 1
            elif driver == "amdgpu":
                seen_devs.add(dev)
                cards.append(_amd_card_state(amd_idx, dev))
                amd_idx += 1
    cards.extend(_nvidia_cards_state())
    if not cards and sys.platform == "win32":
        # Best-effort fallback for non-NVIDIA GPUs on Windows through serve.telemetry.
        try:
            from serve import telemetry
            gpu = telemetry._gpu(None)
            if gpu.ok():
                reading = gpu.read()
                cards.append({
                    "id": "gpu:0",
                    "vendor": "unknown",
                    "driver": "wddm",
                    "name": (gpu.name() or "GPU").split(" at ")[0],
                    "temp_c": round(float(reading["temp"]), 1) if reading.get("temp") is not None else None,
                    "junction_temp_c": None,
                    "mem_temp_c": None,
                    "power_w": round(float(reading["power"]), 2) if reading.get("power") is not None else None,
                    "power_cap_w": (
                        round(float(reading["power_limit"]), 2) if reading.get("power_limit") is not None else None
                    ),
                    "freq_cur_mhz": None,
                    "freq_min_mhz": None,
                    "freq_max_mhz": None,
                    "perf_level": None,
                    "pcie_gen": reading.get("pcie_gen"),
                    "pcie_width": reading.get("pcie_width"),
                })
        except Exception:  # noqa: BLE001
            pass
    return cards


def static_card_conditions(cards: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Extract stable card attributes suitable for `conditions.fingerprint`."""
    return [
        {
            "id": c.get("id"),
            "vendor": c.get("vendor"),
            "driver": c.get("driver"),
            "name": c.get("name"),
            "power_cap_w": c.get("power_cap_w"),
            "freq_min_mhz": c.get("freq_min_mhz"),
            "freq_max_mhz": c.get("freq_max_mhz"),
            "perf_level": c.get("perf_level"),
            "pcie_gen": c.get("pcie_gen"),
            "pcie_width": c.get("pcie_width"),
        }
        for c in cards
    ]


def summarize_thermal(
    run_card_pairs: Sequence[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    max_start_temp_spread_c: float = MAX_START_TEMP_SPREAD_C,
) -> dict[str, Any]:
    """Summarize card temperature/power/perf-level ranges across measured runs and flag thermal drift."""
    by_card: dict[str, dict[str, Any]] = {}
    for before_cards, after_cards in run_card_pairs:
        for card in before_cards:
            cid = str(card.get("id") or "gpu:0")
            rec = by_card.setdefault(cid, {
                "id": cid,
                "name": card.get("name"),
                "vendor": card.get("vendor"),
                "start_temps": [],
                "end_temps": [],
                "powers": [],
                "perf_levels": set(),
            })
            if card.get("temp_c") is not None:
                rec["start_temps"].append(float(card["temp_c"]))
            if card.get("power_w") is not None:
                rec["powers"].append(float(card["power_w"]))
            if card.get("perf_level") is not None:
                rec["perf_levels"].add(str(card["perf_level"]))
        for card in after_cards:
            cid = str(card.get("id") or "gpu:0")
            rec = by_card.setdefault(cid, {
                "id": cid,
                "name": card.get("name"),
                "vendor": card.get("vendor"),
                "start_temps": [],
                "end_temps": [],
                "powers": [],
                "perf_levels": set(),
            })
            if card.get("temp_c") is not None:
                rec["end_temps"].append(float(card["temp_c"]))
            if card.get("power_w") is not None:
                rec["powers"].append(float(card["power_w"]))
            if card.get("perf_level") is not None:
                rec["perf_levels"].add(str(card["perf_level"]))

    cards_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    for cid in sorted(by_card):
        rec = by_card[cid]
        st = rec["start_temps"]
        et = rec["end_temps"]
        pw = rec["powers"]
        perf_levels = sorted(rec["perf_levels"])
        start_spread = round(max(st) - min(st), 1) if len(st) >= 2 else (0.0 if len(st) == 1 else None)
        temp_warn = start_spread is not None and start_spread > max_start_temp_spread_c
        perf_warn = len(perf_levels) > 1
        if temp_warn:
            warnings.append(
                f"thermal drift on {cid} ({rec['name']}): start temperature spread {start_spread:.1f} C "
                f"exceeds {max_start_temp_spread_c:.1f} C ({min(st):.1f}..{max(st):.1f} C)"
            )
        if perf_warn:
            warnings.append(
                f"performance level changed on {cid} ({rec['name']}): {', '.join(perf_levels)}"
            )
        cards_out.append({
            "id": cid,
            "name": rec["name"],
            "vendor": rec["vendor"],
            "start_temp_c_min": round(min(st), 1) if st else None,
            "start_temp_c_max": round(max(st), 1) if st else None,
            "start_temp_spread_c": start_spread,
            "end_temp_c_min": round(min(et), 1) if et else None,
            "end_temp_c_max": round(max(et), 1) if et else None,
            "power_w_min": round(min(pw), 2) if pw else None,
            "power_w_max": round(max(pw), 2) if pw else None,
            "perf_levels_seen": perf_levels,
            "start_temp_warning": temp_warn,
            "perf_level_changed": perf_warn,
        })
    return {
        "max_start_temp_spread_c": max_start_temp_spread_c,
        "cards": cards_out,
        "warnings": warnings,
    }


def build_conditions(
    host: Mapping[str, Any],
    cards: Sequence[Mapping[str, Any]],
    server_info: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble `conditions` and compute `conditions.fingerprint` over static machine/build fields."""
    static_host = {
        k: host.get(k)
        for k in (
            "os",
            "os_release",
            "kernel_release",
            "machine",
            "cpu_count",
            "ram_gb",
            "cpu_governor",
            "cpu_energy_pref",
            "thp",
            "iommu",
        )
    }
    static_cards = static_card_conditions(cards)
    env_set = list(host.get("env_set") or [])
    fp_payload = {
        "host": static_host,
        "cards": static_cards,
        "env_set": env_set,
        "server": {
            "model": server_info.get("model"),
            "engine": server_info.get("engine"),
            "max_context": server_info.get("max_context"),
            "max_slots": server_info.get("max_slots"),
        },
    }
    return {
        "fingerprint": canonical_sha256(fp_payload),
        "host": dict(static_host, python=host.get("python"), load_1m=host.get("load_1m")),
        "cards": static_cards,
        "env_set": env_set,
    }


def build_workload_descriptor(cfg: DiagnoseConfig, server_info: Mapping[str, Any]) -> dict[str, Any]:
    """Build workload specification and deterministic `workload.fingerprint`."""
    cat_hashes = {cat: canonical_sha256(CATEGORY_PROMPTS[cat]) for cat in cfg.categories}
    payload = {
        "schema_version": SCHEMA_VERSION,
        "tag_prefix": cfg.tag_prefix,
        "runs": cfg.runs,
        "temperature": cfg.temperature,
        "seed_base": cfg.seed_base,
        "categories": list(cfg.categories),
        "category_prompt_hashes": cat_hashes,
        "category_max_tokens": cfg.category_max_tokens,
        "concurrency_levels": list(cfg.concurrency_levels),
        "concurrency_tokens": cfg.concurrency_tokens,
        "prefill_tokens": list(cfg.prefill_tokens),
        "prefill_decode_tokens": cfg.prefill_decode_tokens,
        "interference_decode_tokens": cfg.interference_decode_tokens,
        "interference_prefill_tokens": cfg.interference_prefill_tokens,
        "max_context": server_info.get("max_context"),
        "chat_template_sha256": server_info.get("chat_template_sha256"),
        "sampling_defaults": server_info.get("sampling_defaults") or {},
    }
    return {
        "fingerprint": canonical_sha256(payload),
        **payload,
    }


# ------------------------------------------------------------------------------------------------ HTTP client
class ServerClient:
    """Minimal stdlib HTTP/SSE client for XeStrata's OpenAI-compatible server."""

    def __init__(self, base_url: str, api_key: str = "", timeout_s: float = DEFAULT_TIMEOUT_S):
        self.base = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.timeout_s = timeout_s

    def _headers(self, content_type: str | None = None) -> dict[str, str]:
        h: dict[str, str] = {}
        if content_type:
            h["Content-Type"] = content_type
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def get_json(self, path: str, timeout: float = 15.0) -> Any | None:
        req = urllib.request.Request(self.base + path, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            return None

    def probe_server(self, model_override: str | None = None) -> dict[str, Any]:
        """Inspect /health, /props, /v1/status, /slots, and /v1/models."""
        health = self.get_json("/health")
        status = self.get_json("/v1/status")
        props = self.get_json("/props")
        slots = self.get_json("/slots")
        models = self.get_json("/v1/models")

        if not any(x is not None for x in (health, status, props, models)):
            raise RuntimeError(f"cannot reach server at {self.base}")

        model = model_override
        if not model and isinstance(status, dict) and status.get("model"):
            model = str(status["model"])
        if not model and isinstance(health, dict) and health.get("model"):
            model = str(health["model"])
        if not model and isinstance(props, dict) and props.get("model_alias"):
            model = str(props["model_alias"])
        if not model and isinstance(models, dict):
            data = models.get("data")
            if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("id"):
                model = str(data[0]["id"])
        model_clean = sanitize_model_name(model or "xestrata")

        max_context: int | None = None
        if isinstance(status, dict):
            ctx_obj = status.get("context")
            if isinstance(ctx_obj, dict) and isinstance(ctx_obj.get("max_positions"), int):
                max_context = int(ctx_obj["max_positions"])
            elif isinstance(status.get("cache_max_tokens"), int):
                max_context = int(status["cache_max_tokens"])
        if max_context is None and isinstance(health, dict) and isinstance(health.get("max_context"), int):
            max_context = int(health["max_context"])
        if max_context is None and isinstance(props, dict):
            dgs = props.get("default_generation_settings")
            if isinstance(dgs, dict) and isinstance(dgs.get("n_ctx"), int):
                max_context = int(dgs["n_ctx"])

        max_slots: int | None = None
        if isinstance(status, dict):
            conc = status.get("concurrency")
            if isinstance(conc, dict) and isinstance(conc.get("serving"), int):
                max_slots = max(1, int(conc["serving"]))
        if max_slots is None and isinstance(props, dict) and isinstance(props.get("total_slots"), int):
            max_slots = max(1, int(props["total_slots"]))
        if max_slots is None and isinstance(slots, list) and slots:
            max_slots = len(slots)

        engine_version: str | None = None
        if isinstance(status, dict) and status.get("engine"):
            engine_version = str(status["engine"])
        elif isinstance(props, dict) and props.get("build_info"):
            engine_version = str(props["build_info"])

        downgrades: dict[str, Any] = {}
        if isinstance(status, dict) and isinstance(status.get("downgrades"), dict):
            downgrades = dict(status["downgrades"])

        chat_template_sha256: str | None = None
        has_chat_template: bool | None = None
        sampling_defaults: dict[str, Any] = {}
        if isinstance(props, dict):
            tpl = props.get("chat_template")
            if isinstance(tpl, str) and tpl:
                has_chat_template = True
                chat_template_sha256 = hashlib.sha256(tpl.encode("utf-8")).hexdigest()
            elif "chat_template" in props:
                has_chat_template = False
            dgs = props.get("default_generation_settings")
            if isinstance(dgs, dict) and isinstance(dgs.get("params"), dict):
                sampling_defaults = {
                    k: dgs["params"][k]
                    for k in ("top_k", "top_p", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty")
                    if k in dgs["params"]
                }

        return {
            "model": model_clean,
            "engine": engine_version,
            "max_context": max_context,
            "max_slots": max_slots,
            "downgrades": downgrades,
            "has_chat_template": has_chat_template,
            "chat_template_sha256": chat_template_sha256,
            "sampling_defaults": sampling_defaults,
        }

    def stream_chat(
        self,
        *,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool = False,
        on_token: Callable[[int, float], None] | None = None,
    ) -> dict[str, Any]:
        """Run one streamed /v1/chat/completions request and collect timings, tokens, and cache counts."""
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": max(1, int(seed)),
            "stream": True,
            "stream_options": {"include_usage": True},
            "loop_guard": False,
            "script_guard": "off",
            "context_compress": "off",
        }
        if ignore_eos:
            body["ignore_eos"] = True

        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers("application/json"),
            method="POST",
        )

        t0 = time.perf_counter()
        token_times: list[float] = []
        tokens: list[str] = []
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None
        finish_reason: str | None = None
        error: str | None = None
        http_status: int | None = None
        context_overflow = False

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                http_status = int(getattr(resp, "status", 200) or 200)
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        err_obj = chunk["error"]
                        error = str(err_obj.get("message") if isinstance(err_obj, dict) else err_obj)[:300]
                        continue
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    if isinstance(chunk.get("timings"), dict):
                        timings = chunk["timings"]
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    ch0 = choices[0]
                    if not isinstance(ch0, dict):
                        continue
                    if ch0.get("finish_reason") is not None:
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    r_piece = delta.get("reasoning_content")
                    c_piece = delta.get("content")
                    r_str = r_piece if isinstance(r_piece, str) else ""
                    c_str = c_piece if isinstance(c_piece, str) else ""
                    if r_str or c_str:
                        now = time.perf_counter()
                        token_times.append(now)
                        if r_str:
                            reasoning_parts.append(r_str)
                        if c_str:
                            content_parts.append(c_str)
                        # Preserve channel separation in parity token list.
                        piece = f"<think>{r_str}" if (r_str and not c_str) else (c_str if not r_str else r_str + c_str)
                        tokens.append(piece)
                        if on_token is not None:
                            on_token(len(token_times), now)
        except urllib.error.HTTPError as e:
            http_status = int(e.code)
            raw_err = e.read().decode("utf-8", errors="replace")[:400]
            try:
                j_err = json.loads(raw_err)
                err_dict = j_err.get("error") if isinstance(j_err, dict) else None
                if isinstance(err_dict, dict):
                    code_s = str(err_dict.get("code") or "")
                    msg_s = str(err_dict.get("message") or raw_err)
                    if code_s == "context_length_exceeded" or "context" in msg_s.lower() and "exceed" in msg_s.lower():
                        context_overflow = True
                    error = f"HTTP {http_status}: {msg_s[:260]}"
                else:
                    error = f"HTTP {http_status}: {raw_err[:260]}"
            except ValueError:
                error = f"HTTP {http_status}: {raw_err[:260]}"
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"[:300]

        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000.0
        ttft_ms = (token_times[0] - t0) * 1000.0 if token_times else None
        iti_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
        iti_summary = summarize_series(iti_ms, digits=3)
        jitter_ms: float | None = None
        if iti_summary["p95"] is not None and iti_summary["median"] is not None:
            jitter_ms = round(float(iti_summary["p95"]) - float(iti_summary["median"]), 3)

        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        usage_cached = 0
        if isinstance(usage, dict):
            if isinstance(usage.get("prompt_tokens"), int):
                prompt_tokens = int(usage["prompt_tokens"])
            if isinstance(usage.get("completion_tokens"), int):
                completion_tokens = int(usage["completion_tokens"])
            prompt_details = usage.get("prompt_tokens_details")
            if isinstance(prompt_details, dict) and isinstance(prompt_details.get("cached_tokens"), int):
                usage_cached = max(0, int(prompt_details["cached_tokens"]))
        if completion_tokens is None:
            completion_tokens = len(tokens)

        timings_cached = 0
        prompt_ms: float | None = None
        prefill_tok_s: float | None = None
        decode_tok_s: float | None = None
        engine_ms_per_token: float | None = None
        draft_offered: int | None = None
        draft_accepted: int | None = None

        if isinstance(timings, dict):
            for ck in ("cache_n", "n_cached", "cached_tokens"):
                if isinstance(timings.get(ck), int):
                    timings_cached = max(timings_cached, int(timings[ck]))
            if isinstance(timings.get("prompt_ms"), (int, float)):
                prompt_ms = float(timings["prompt_ms"])
            if isinstance(timings.get("prompt_per_second"), (int, float)):
                prefill_tok_s = float(timings["prompt_per_second"])
            if isinstance(timings.get("predicted_per_second"), (int, float)):
                decode_tok_s = float(timings["predicted_per_second"])
            if isinstance(timings.get("predicted_per_token_ms"), (int, float)):
                engine_ms_per_token = float(timings["predicted_per_token_ms"])
            if isinstance(timings.get("draft_n"), int):
                draft_offered = int(timings["draft_n"])
            elif isinstance(timings.get("drafts_offered"), int):
                draft_offered = int(timings["drafts_offered"])
            if isinstance(timings.get("draft_n_accepted"), int):
                draft_accepted = int(timings["draft_n_accepted"])
            elif isinstance(timings.get("drafts_accepted"), int):
                draft_accepted = int(timings["drafts_accepted"])

        cached_tokens = max(usage_cached, timings_cached)

        if prefill_tok_s is None and prompt_tokens and prompt_tokens > 0:
            p_ms = prompt_ms if (prompt_ms is not None and prompt_ms > 0) else ttft_ms
            if p_ms is not None and p_ms > 0:
                prefill_tok_s = (prompt_tokens - cached_tokens) / (p_ms / 1000.0)

        if decode_tok_s is None and completion_tokens >= 2 and len(token_times) >= 2:
            span_s = token_times[-1] - token_times[0]
            if span_s > 0:
                decode_tok_s = (completion_tokens - 1) / span_s

        ms_per_step = engine_ms_per_token if engine_ms_per_token is not None else iti_summary["median"]
        draft_rate = (
            round(draft_accepted / draft_offered, 4)
            if draft_offered is not None and draft_offered > 0 and draft_accepted is not None
            else None
        )

        return {
            "ok": error is None,
            "error": error,
            "http_status": http_status,
            "context_overflow": context_overflow,
            "t_start": t0,
            "t_end": t_end,
            "token_times": token_times,
            "total_ms": round(total_ms, 3),
            "ttft_ms": _round_opt(ttft_ms, 3),
            "prompt_ms": _round_opt(prompt_ms, 3),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "requested_max_tokens": max_tokens,
            "finish_reason": finish_reason,
            "prefill_tok_s": _round_opt(prefill_tok_s, 2),
            "decode_tok_s": _round_opt(decode_tok_s, 2),
            "ms_per_step": _round_opt(ms_per_step, 3),
            "engine_ms_per_token": _round_opt(engine_ms_per_token, 3),
            "iti_ms": {**iti_summary, "jitter_ms": jitter_ms},
            "draft_offered": draft_offered,
            "draft_accepted": draft_accepted,
            "draft_acceptance_rate": draft_rate,
            "tokens": tokens,
            "tokens_sha256": canonical_sha256(tokens),
        }


def _strip_transient_times(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Drop monotonic perf_counter timestamps before writing JSON."""
    return {k: v for k, v in rec.items() if k not in ("t_start", "t_end", "token_times")}


# ------------------------------------------------------------------------------------------------ baseline parity
def _flatten_report_requests(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract every measured request keyed by stable logical ID for parity comparison."""
    out: dict[str, dict[str, Any]] = {}
    phases = report.get("phases") or {}

    cat_block = (phases.get("decode_by_category") or {}).get("categories") or {}
    for cat, entry in cat_block.items():
        for run in entry.get("runs") or []:
            key = f"cat:{cat}:r{run.get('run')}"
            out[key] = run

    conc_block = (phases.get("concurrency_sweep") or {}).get("points") or {}
    for level_str, entry in conc_block.items():
        if entry.get("skipped"):
            continue
        for run in entry.get("runs") or []:
            for st in run.get("streams") or []:
                key = f"conc:{level_str}:r{run.get('run')}:s{st.get('stream')}"
                out[key] = st

    pref_block = (phases.get("prefill_sweep") or {}).get("points") or {}
    for tok_str, entry in pref_block.items():
        if entry.get("skipped"):
            continue
        for run in entry.get("runs") or []:
            key = f"prefill:{tok_str}:r{run.get('run')}"
            out[key] = run

    inter = phases.get("interference") or {}
    if not inter.get("skipped"):
        for run in inter.get("runs") or []:
            r_idx = run.get("run")
            if isinstance(run.get("background"), dict):
                out[f"interference:r{r_idx}:background"] = run["background"]
            if isinstance(run.get("arriving"), dict):
                out[f"interference:r{r_idx}:arriving"] = run["arriving"]
    return out


def _diff_dicts(cur: Any, base: Any, prefix: str = "") -> list[dict[str, Any]]:
    """Return a list of leaf differences between two nested JSON-like values."""
    diffs: list[dict[str, Any]] = []
    if isinstance(cur, dict) and isinstance(base, dict):
        for k in sorted(set(cur) | set(base)):
            sub = f"{prefix}.{k}" if prefix else str(k)
            if k not in cur or k not in base:
                diffs.append({"field": sub, "current": cur.get(k), "baseline": base.get(k)})
            else:
                diffs.extend(_diff_dicts(cur[k], base[k], sub))
    elif cur != base:
        diffs.append({"field": prefix, "current": cur, "baseline": base})
    return diffs


def compare_baseline(current: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Compare current diagnose report against an earlier baseline report.

    Refuses to compare when `workload.fingerprint` differs.  Points present on only one side are reported as
    missing (not equal).  Any token mismatch fails parity (`passed=False`).
    """
    cur_wl = current.get("workload") or {}
    base_wl = baseline.get("workload") or {}
    cur_fp = cur_wl.get("fingerprint")
    base_fp = base_wl.get("fingerprint")

    cur_cond = current.get("conditions") or {}
    base_cond = baseline.get("conditions") or {}
    cond_diff = _diff_dicts(
        {k: cur_cond.get(k) for k in ("host", "cards", "env_set")},
        {k: base_cond.get(k) for k in ("host", "cards", "env_set")},
    )
    # Exclude transient load_1m from conditions diff.
    cond_diff = [d for d in cond_diff if d["field"] != "host.load_1m"]

    if not cur_fp or not base_fp or cur_fp != base_fp:
        wl_diff = _diff_dicts(
            {k: v for k, v in cur_wl.items() if k != "fingerprint"},
            {k: v for k, v in base_wl.items() if k != "fingerprint"},
        )
        return {
            "baseline_compatible": False,
            "passed": False,
            "reason": f"workload fingerprint mismatch (current={cur_fp}, baseline={base_fp})",
            "workload_diff": wl_diff,
            "conditions_diff": cond_diff,
            "compared_requests": 0,
            "matched_requests": 0,
            "mismatched_requests": 0,
            "missing_requests": 0,
            "mismatches": [],
            "missing": [],
            "draft_acceptance_note": None,
        }

    cur_reqs = _flatten_report_requests(current)
    base_reqs = _flatten_report_requests(baseline)
    all_keys = sorted(set(cur_reqs) | set(base_reqs))

    missing: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    matched = 0
    compared = 0
    draft_drops: list[tuple[str, float, float]] = []

    for key in all_keys:
        if key not in cur_reqs:
            missing.append({"request": key, "missing_in": "current"})
            continue
        if key not in base_reqs:
            missing.append({"request": key, "missing_in": "baseline"})
            continue
        compared += 1
        c_rec = cur_reqs[key]
        b_rec = base_reqs[key]
        c_toks = list(c_rec.get("tokens") or [])
        b_toks = list(b_rec.get("tokens") or [])

        c_rate = c_rec.get("draft_acceptance_rate")
        b_rate = b_rec.get("draft_acceptance_rate")
        if isinstance(c_rate, (int, float)) and isinstance(b_rate, (int, float)) and c_rate < b_rate:
            draft_drops.append((key, float(b_rate), float(c_rate)))

        if c_toks == b_toks and c_rec.get("completion_tokens") == b_rec.get("completion_tokens"):
            matched += 1
            continue

        first_idx = 0
        while first_idx < len(c_toks) and first_idx < len(b_toks) and c_toks[first_idx] == b_toks[first_idx]:
            first_idx += 1
        mismatches.append({
            "request": key,
            "first_diff_index": first_idx,
            "current_len": len(c_toks),
            "baseline_len": len(b_toks),
            "current_completion_tokens": c_rec.get("completion_tokens"),
            "baseline_completion_tokens": b_rec.get("completion_tokens"),
            "current_token": c_toks[first_idx] if first_idx < len(c_toks) else None,
            "baseline_token": b_toks[first_idx] if first_idx < len(b_toks) else None,
        })

    draft_note: str | None = None
    if compared > 0 and len(draft_drops) == compared:
        mean_base = statistics.fmean(x[1] for x in draft_drops)
        mean_cur = statistics.fmean(x[2] for x in draft_drops)
        draft_note = (
            f"draft acceptance dropped across all {compared} requests "
            f"(mean {mean_base:.3f} -> {mean_cur:.3f}; not a token correctness failure)"
        )

    passed = (len(mismatches) == 0) and (len(missing) == 0)
    reason = "all requests matched exactly" if passed else (
        f"{len(mismatches)} token mismatch(es), {len(missing)} missing request(s)"
    )
    return {
        "baseline_compatible": True,
        "passed": passed,
        "reason": reason,
        "workload_diff": [],
        "conditions_diff": cond_diff,
        "compared_requests": compared,
        "matched_requests": matched,
        "mismatched_requests": len(mismatches),
        "missing_requests": len(missing),
        "mismatches": mismatches,
        "missing": missing,
        "draft_acceptance_note": draft_note,
    }


# ------------------------------------------------------------------------------------------------ interference math
def compute_interference_stall(
    bg_token_times: Sequence[float],
    t_inject: float,
    t_arriving_first: float | None,
    t_arriving_end: float,
) -> dict[str, Any]:
    """Compute background stream baseline inter-token interval and stall caused by an arriving prefill."""
    pre_intervals = [
        (bg_token_times[i] - bg_token_times[i - 1]) * 1000.0
        for i in range(1, len(bg_token_times))
        if bg_token_times[i] <= t_inject
    ]
    baseline_iti = float(statistics.median(pre_intervals)) if pre_intervals else None

    window_end = t_arriving_first if t_arriving_first is not None else t_arriving_end
    overlap_gaps = [
        (bg_token_times[i] - bg_token_times[i - 1]) * 1000.0
        for i in range(1, len(bg_token_times))
        if bg_token_times[i] >= t_inject and bg_token_times[i - 1] <= window_end
    ]
    max_gap = max(overlap_gaps) if overlap_gaps else None
    stall_ms: float | None = None
    if max_gap is not None:
        stall_ms = max(0.0, max_gap - (baseline_iti or 0.0))

    overlapped = bool(bg_token_times and bg_token_times[-1] >= t_inject)
    return {
        "baseline_iti_ms": _round_opt(baseline_iti, 3),
        "max_gap_ms": _round_opt(max_gap, 3),
        "stall_ms": _round_opt(stall_ms, 3),
        "overlapped": overlapped,
    }


# ------------------------------------------------------------------------------------------------ execution driver
def _draft_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    offered_vals = [int(r["draft_offered"]) for r in records if isinstance(r.get("draft_offered"), int)]
    accepted_vals = [int(r["draft_accepted"]) for r in records if isinstance(r.get("draft_accepted"), int)]
    if not offered_vals or not accepted_vals:
        return {"offered": None, "accepted": None, "acceptance_rate": None}
    tot_off = sum(offered_vals)
    tot_acc = sum(accepted_vals)
    rate = round(tot_acc / tot_off, 4) if tot_off > 0 else None
    return {"offered": tot_off, "accepted": tot_acc, "acceptance_rate": rate}


def run_diagnose(
    base_url: str,
    out_dir: str | Path,
    *,
    config: DiagnoseConfig | None = None,
    api_key: str = "",
    model: str | None = None,
    baseline_path: str | Path | None = None,
    log: Callable[[str], None] | None = None,
    card_sampler: Callable[[], list[dict[str, Any]]] = sample_gpu_cards,
    host_collector: Callable[[], dict[str, Any]] = collect_host_conditions,
) -> tuple[dict[str, Any], int]:
    """Execute the full diagnose suite, write DIR/diagnose.json and DIR/diagnose.md, and return (report, exit_code)."""
    cfg = config or DiagnoseConfig()
    say = log or (lambda msg: print(f"[xestrata-diagnose] {msg}", flush=True))

    client = ServerClient(base_url, api_key=api_key, timeout_s=cfg.timeout_s)
    server_info = client.probe_server(model_override=model)
    target_model = str(server_info["model"])
    max_context = server_info.get("max_context")
    max_slots = server_info.get("max_slots")

    host_info = host_collector()
    initial_cards = card_sampler()
    conditions = build_conditions(host_info, initial_cards, server_info)
    workload = build_workload_descriptor(cfg, server_info)

    say(
        f"server model={target_model} context={max_context} max_slots={max_slots} "
        f"runs={cfg.runs} temperature={cfg.temperature}"
    )

    verdict_reasons: list[str] = []
    warnings: list[str] = []
    run_card_pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    headline_metrics: list[tuple[str, dict[str, Any]]] = []

    def check_request_integrity(label: str, rec: Mapping[str, Any]) -> None:
        if not rec.get("ok"):
            verdict_reasons.append(f"request failed in {label}: {rec.get('error')}")
            return
        cached = int(rec.get("cached_tokens") or 0)
        if cached > 0:
            verdict_reasons.append(f"prefix cache hit in {label}: cached_tokens={cached}")
        if int(rec.get("completion_tokens") or 0) <= 0:
            verdict_reasons.append(f"zero completion tokens in {label}")

    # ------------------------------------------------------------------ Phase 1: decode by category
    say("phase 1/4: decode by category")
    categories_out: dict[str, Any] = {}
    all_cat_records: list[dict[str, Any]] = []
    for cat in cfg.categories:
        if cfg.warmup:
            w_tag = f"{cfg.tag_prefix}:w:cat:{cat}:s0"
            w_seed = deterministic_seed(cfg.seed_base, f"w:cat:{cat}:s0")
            w_rec = client.stream_chat(
                model=target_model,
                prompt=build_category_prompt(cat, w_tag),
                max_tokens=cfg.category_max_tokens,
                temperature=cfg.temperature,
                seed=w_seed,
            )
            if not w_rec["ok"]:
                verdict_reasons.append(f"warmup failed in cat:{cat}: {w_rec['error']}")

        cat_runs: list[dict[str, Any]] = []
        for r_idx in range(1, cfg.runs + 1):
            before = card_sampler()
            tag = f"{cfg.tag_prefix}:m:cat:{cat}:r{r_idx}:s0"
            seed = deterministic_seed(cfg.seed_base, f"m:cat:{cat}:r{r_idx}:s0")
            rec = client.stream_chat(
                model=target_model,
                prompt=build_category_prompt(cat, tag),
                max_tokens=cfg.category_max_tokens,
                temperature=cfg.temperature,
                seed=seed,
            )
            after = card_sampler()
            run_card_pairs.append((before, after))
            check_request_integrity(f"cat:{cat}:r{r_idx}", rec)
            clean = _strip_transient_times(rec)
            clean["run"] = r_idx
            clean["seed"] = seed
            clean["cards"] = {"before": before, "after": after}
            cat_runs.append(clean)
            all_cat_records.append(clean)

        cat_summary = {
            "decode_tok_s": summarize_series([r["decode_tok_s"] for r in cat_runs], digits=2),
            "ms_per_step": summarize_series([r["ms_per_step"] for r in cat_runs], digits=3),
            "ttft_ms": summarize_series([r["ttft_ms"] for r in cat_runs], digits=3),
            "completion_tokens": summarize_series([r["completion_tokens"] for r in cat_runs], digits=1),
            "draft": _draft_summary(cat_runs),
        }
        headline_metrics.append((f"cat:{cat}:ms_per_step", cat_summary["ms_per_step"]))
        categories_out[cat] = {"runs": cat_runs, "summary": cat_summary}
        say(
            f"  cat {cat}: decode={cat_summary['decode_tok_s']['median']} tok/s, "
            f"ms/step={cat_summary['ms_per_step']['median']} (spread={cat_summary['ms_per_step']['spread_pct']}%)"
        )

    decode_by_category_phase = {
        "categories": categories_out,
        "summary": {
            "decode_tok_s": summarize_series([r["decode_tok_s"] for r in all_cat_records], digits=2),
            "ms_per_step": summarize_series([r["ms_per_step"] for r in all_cat_records], digits=3),
            "ttft_ms": summarize_series([r["ttft_ms"] for r in all_cat_records], digits=3),
            "draft": _draft_summary(all_cat_records),
        },
    }

    # ------------------------------------------------------------------ Phase 2: concurrency sweep
    say("phase 2/4: concurrency sweep")
    conc_points: dict[str, Any] = {}

    def run_concurrency_wave(level: int, stage: str, r_idx: int) -> tuple[list[dict[str, Any]], float]:
        barrier = threading.Barrier(level)

        def worker(s_idx: int) -> dict[str, Any]:
            tag = f"{cfg.tag_prefix}:{stage}:conc:c{level}:r{r_idx}:s{s_idx}"
            seed = deterministic_seed(cfg.seed_base, f"{stage}:conc:c{level}:r{r_idx}:s{s_idx}")
            prompt = build_fixed_decode_prompt(tag, cfg.concurrency_tokens)
            barrier.wait()
            rec = client.stream_chat(
                model=target_model,
                prompt=prompt,
                max_tokens=cfg.concurrency_tokens,
                temperature=cfg.temperature,
                seed=seed,
                ignore_eos=True,
            )
            clean = _strip_transient_times(rec)
            clean["stream"] = s_idx
            clean["seed"] = seed
            return clean

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
            futs = [pool.submit(worker, s) for s in range(level)]
            streams = [f.result() for f in futs]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return streams, wall_ms

    for level in cfg.concurrency_levels:
        lkey = str(level)
        if max_slots is not None and level > max_slots:
            reason = f"concurrency {level} exceeds server max_slots ({max_slots})"
            conc_points[lkey] = {
                "concurrency": level,
                "skipped": True,
                "skip_reason": reason,
                "runs": [],
                "summary": None,
            }
            say(f"  concurrency {level}: SKIPPED ({reason})")
            continue

        if cfg.warmup:
            w_streams, _ = run_concurrency_wave(level, "w", 0)
            for st in w_streams:
                if not st["ok"]:
                    verdict_reasons.append(f"warmup failed in conc:{level}:s{st['stream']}: {st['error']}")

        c_runs: list[dict[str, Any]] = []
        for r_idx in range(1, cfg.runs + 1):
            before = card_sampler()
            streams, wall_ms = run_concurrency_wave(level, "m", r_idx)
            after = card_sampler()
            run_card_pairs.append((before, after))
            for st in streams:
                check_request_integrity(f"conc:{level}:r{r_idx}:s{st['stream']}", st)
            tot_tokens = sum(int(s.get("completion_tokens") or 0) for s in streams)
            agg_tok_s = round(tot_tokens / (wall_ms / 1000.0), 2) if wall_ms > 0 and tot_tokens > 0 else None
            ms_vals = [s["ms_per_step"] for s in streams if s.get("ms_per_step") is not None]
            tps_vals = [s["decode_tok_s"] for s in streams if s.get("decode_tok_s") is not None]
            ttft_vals = [s["ttft_ms"] for s in streams if s.get("ttft_ms") is not None]
            early_eos = sum(
                1 for s in streams
                if s.get("finish_reason") == "stop" and int(s.get("completion_tokens") or 0) < cfg.concurrency_tokens
            )
            c_runs.append({
                "run": r_idx,
                "wall_ms": round(wall_ms, 3),
                "total_completion_tokens": tot_tokens,
                "aggregate_tok_s": agg_tok_s,
                "per_stream_tok_s_median": (
                    round(float(statistics.median(tps_vals)), 2) if tps_vals else None
                ),
                "ms_per_step_median": (
                    round(float(statistics.median(ms_vals)), 3) if ms_vals else None
                ),
                "ttft_ms_median": (
                    round(float(statistics.median(ttft_vals)), 3) if ttft_vals else None
                ),
                "early_eos_streams": early_eos,
                "streams": streams,
                "cards": {"before": before, "after": after},
            })

        c_summary = {
            "aggregate_tok_s": summarize_series([r["aggregate_tok_s"] for r in c_runs], digits=2),
            "per_stream_tok_s": summarize_series([r["per_stream_tok_s_median"] for r in c_runs], digits=2),
            "ms_per_step": summarize_series([r["ms_per_step_median"] for r in c_runs], digits=3),
            "ttft_ms": summarize_series([r["ttft_ms_median"] for r in c_runs], digits=3),
            "draft": _draft_summary([s for r in c_runs for s in r["streams"]]),
        }
        headline_metrics.append((f"conc:{level}:ms_per_step", c_summary["ms_per_step"]))
        conc_points[lkey] = {
            "concurrency": level,
            "skipped": False,
            "skip_reason": None,
            "runs": c_runs,
            "summary": c_summary,
        }
        say(
            f"  concurrency {level}: agg={c_summary['aggregate_tok_s']['median']} tok/s, "
            f"ms/step={c_summary['ms_per_step']['median']} (spread={c_summary['ms_per_step']['spread_pct']}%)"
        )

    concurrency_phase = {"points": conc_points}

    # ------------------------------------------------------------------ Phase 3: prefill sweep
    say("phase 3/4: prefill sweep")
    prefill_points: dict[str, Any] = {}
    for target in cfg.prefill_tokens:
        tkey = str(target)
        needed = target + cfg.prefill_decode_tokens + CTX_SAFETY_MARGIN
        if max_context is not None and needed > max_context:
            reason = (
                f"target_tokens ({target}) + decode ({cfg.prefill_decode_tokens}) + margin ({CTX_SAFETY_MARGIN}) "
                f"exceeds max_context ({max_context})"
            )
            prefill_points[tkey] = {
                "target_tokens": target,
                "skipped": True,
                "skip_reason": reason,
                "runs": [],
                "summary": None,
            }
            say(f"  prefill {target}: SKIPPED ({reason})")
            continue

        skipped_overflow = False
        overflow_reason: str | None = None
        if cfg.warmup:
            w_tag = f"{cfg.tag_prefix}:w:prefill:{target}:s0"
            w_seed = deterministic_seed(cfg.seed_base, f"w:prefill:{target}:s0")
            w_rec = client.stream_chat(
                model=target_model,
                prompt=build_prefill_prompt(target, w_tag),
                max_tokens=cfg.prefill_decode_tokens,
                temperature=cfg.temperature,
                seed=w_seed,
                ignore_eos=True,
            )
            if w_rec.get("context_overflow"):
                skipped_overflow = True
                overflow_reason = f"server rejected prompt at {target} tokens (context_length_exceeded)"
            elif not w_rec["ok"]:
                verdict_reasons.append(f"warmup failed in prefill:{target}: {w_rec['error']}")

        if skipped_overflow:
            prefill_points[tkey] = {
                "target_tokens": target,
                "skipped": True,
                "skip_reason": overflow_reason,
                "runs": [],
                "summary": None,
            }
            say(f"  prefill {target}: SKIPPED ({overflow_reason})")
            continue

        p_runs: list[dict[str, Any]] = []
        for r_idx in range(1, cfg.runs + 1):
            before = card_sampler()
            tag = f"{cfg.tag_prefix}:m:prefill:{target}:r{r_idx}:s0"
            seed = deterministic_seed(cfg.seed_base, f"m:prefill:{target}:r{r_idx}:s0")
            rec = client.stream_chat(
                model=target_model,
                prompt=build_prefill_prompt(target, tag),
                max_tokens=cfg.prefill_decode_tokens,
                temperature=cfg.temperature,
                seed=seed,
                ignore_eos=True,
            )
            after = card_sampler()
            if rec.get("context_overflow"):
                skipped_overflow = True
                overflow_reason = f"server rejected prompt at {target} tokens (context_length_exceeded)"
                break
            run_card_pairs.append((before, after))
            check_request_integrity(f"prefill:{target}:r{r_idx}", rec)
            clean = _strip_transient_times(rec)
            clean["run"] = r_idx
            clean["seed"] = seed
            clean["cards"] = {"before": before, "after": after}
            p_runs.append(clean)

        if skipped_overflow:
            prefill_points[tkey] = {
                "target_tokens": target,
                "skipped": True,
                "skip_reason": overflow_reason,
                "runs": [],
                "summary": None,
            }
            say(f"  prefill {target}: SKIPPED ({overflow_reason})")
            continue

        p_summary = {
            "prompt_tokens": summarize_series([r["prompt_tokens"] for r in p_runs], digits=1),
            "ttft_ms": summarize_series([r["ttft_ms"] for r in p_runs], digits=3),
            "prefill_tok_s": summarize_series([r["prefill_tok_s"] for r in p_runs], digits=2),
            "decode_tok_s": summarize_series([r["decode_tok_s"] for r in p_runs], digits=2),
            "ms_per_step": summarize_series([r["ms_per_step"] for r in p_runs], digits=3),
            "draft": _draft_summary(p_runs),
        }
        headline_metrics.append((f"prefill:{target}:ttft_ms", p_summary["ttft_ms"]))
        headline_metrics.append((f"prefill:{target}:prefill_tok_s", p_summary["prefill_tok_s"]))
        prefill_points[tkey] = {
            "target_tokens": target,
            "skipped": False,
            "skip_reason": None,
            "runs": p_runs,
            "summary": p_summary,
        }
        say(
            f"  prefill {target}: prompt={p_summary['prompt_tokens']['median']} tok, "
            f"prefill={p_summary['prefill_tok_s']['median']} tok/s, "
            f"TTFT={p_summary['ttft_ms']['median']} ms"
        )

    prefill_phase = {"points": prefill_points}

    # ------------------------------------------------------------------ Phase 4: interference
    say("phase 4/4: interference")
    inter_needed = cfg.interference_prefill_tokens + cfg.prefill_decode_tokens + CTX_SAFETY_MARGIN
    interference_phase: dict[str, Any]
    if max_context is not None and inter_needed > max_context:
        reason = (
            f"interference prefill ({cfg.interference_prefill_tokens}) + decode ({cfg.prefill_decode_tokens}) "
            f"+ margin ({CTX_SAFETY_MARGIN}) exceeds max_context ({max_context})"
        )
        interference_phase = {"skipped": True, "skip_reason": reason, "runs": [], "summary": None}
        say(f"  interference: SKIPPED ({reason})")
    else:
        trigger_after_tokens = min(8, max(2, cfg.interference_decode_tokens // 16))

        def run_interference_once(stage: str, r_idx: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            inject_ready = threading.Event()
            inject_time_box: list[float] = []

            def on_bg_token(count: int, now: float) -> None:
                if count == trigger_after_tokens and not inject_ready.is_set():
                    inject_time_box.append(now)
                    inject_ready.set()

            bg_tag = f"{cfg.tag_prefix}:{stage}:interference:r{r_idx}:bg"
            bg_seed = deterministic_seed(cfg.seed_base, f"{stage}:interference:r{r_idx}:bg")
            arr_tag = f"{cfg.tag_prefix}:{stage}:interference:r{r_idx}:arriving"
            arr_seed = deterministic_seed(cfg.seed_base, f"{stage}:interference:r{r_idx}:arriving")

            def bg_worker() -> dict[str, Any]:
                try:
                    return client.stream_chat(
                        model=target_model,
                        prompt=build_fixed_decode_prompt(bg_tag, cfg.interference_decode_tokens),
                        max_tokens=cfg.interference_decode_tokens,
                        temperature=cfg.temperature,
                        seed=bg_seed,
                        ignore_eos=True,
                        on_token=on_bg_token,
                    )
                finally:
                    if not inject_ready.is_set():
                        inject_time_box.append(time.perf_counter())
                        inject_ready.set()

            def arr_worker() -> dict[str, Any]:
                inject_ready.wait(timeout=cfg.timeout_s)
                return client.stream_chat(
                    model=target_model,
                    prompt=build_prefill_prompt(cfg.interference_prefill_tokens, arr_tag),
                    max_tokens=cfg.prefill_decode_tokens,
                    temperature=cfg.temperature,
                    seed=arr_seed,
                    ignore_eos=True,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                bg_fut = pool.submit(bg_worker)
                arr_fut = pool.submit(arr_worker)
                bg_rec = bg_fut.result()
                arr_rec = arr_fut.result()

            t_inject = arr_rec["t_start"]
            t_arr_first = arr_rec["token_times"][0] if arr_rec["token_times"] else None
            stall = compute_interference_stall(bg_rec["token_times"], t_inject, t_arr_first, arr_rec["t_end"])
            bg_clean = _strip_transient_times(bg_rec)
            bg_clean["seed"] = bg_seed
            arr_clean = _strip_transient_times(arr_rec)
            arr_clean["seed"] = arr_seed
            return bg_clean, arr_clean, stall

        if cfg.warmup:
            w_bg, w_arr, _ = run_interference_once("w", 0)
            if not w_bg["ok"]:
                verdict_reasons.append(f"warmup failed in interference:background: {w_bg['error']}")
            if not w_arr["ok"]:
                verdict_reasons.append(f"warmup failed in interference:arriving: {w_arr['error']}")

        i_runs: list[dict[str, Any]] = []
        for r_idx in range(1, cfg.runs + 1):
            before = card_sampler()
            bg_clean, arr_clean, stall = run_interference_once("m", r_idx)
            after = card_sampler()
            run_card_pairs.append((before, after))
            check_request_integrity(f"interference:r{r_idx}:background", bg_clean)
            check_request_integrity(f"interference:r{r_idx}:arriving", arr_clean)
            i_runs.append({
                "run": r_idx,
                "single_slot_serialized": (max_slots == 1),
                "arriving_ttft_ms": arr_clean["ttft_ms"],
                "arriving_prefill_tok_s": arr_clean["prefill_tok_s"],
                **stall,
                "background": bg_clean,
                "arriving": arr_clean,
                "cards": {"before": before, "after": after},
            })

        i_summary: dict[str, Any] = {
            "arriving_ttft_ms": summarize_series([r["arriving_ttft_ms"] for r in i_runs], digits=3),
            "arriving_prefill_tok_s": summarize_series([r["arriving_prefill_tok_s"] for r in i_runs], digits=2),
            "baseline_iti_ms": summarize_series([r["baseline_iti_ms"] for r in i_runs], digits=3),
            "max_gap_ms": summarize_series([r["max_gap_ms"] for r in i_runs], digits=3),
            "stall_ms": summarize_series([r["stall_ms"] for r in i_runs], digits=3),
            "overlapped_runs": sum(1 for r in i_runs if r.get("overlapped")),
        }
        headline_metrics.append(("interference:arriving_ttft_ms", i_summary["arriving_ttft_ms"]))
        interference_phase = {
            "skipped": False,
            "skip_reason": None,
            "runs": i_runs,
            "summary": i_summary,
        }
        say(
            f"  interference: arriving TTFT={i_summary['arriving_ttft_ms']['median']} ms, "
            f"bg stall={i_summary['stall_ms']['median']} ms"
        )

    # ------------------------------------------------------------------ Reproducibility & warnings
    stability = evaluate_stability(headline_metrics, max_spread_pct=cfg.max_spread_pct)
    thermal = summarize_thermal(run_card_pairs, max_start_temp_spread_c=cfg.max_start_temp_spread_c)
    warnings.extend(thermal["warnings"])

    repro_notes: list[str] = []
    if cfg.runs < 5:
        repro_notes.append(f"fewer than 5 runs per point (runs={cfg.runs}); use --runs 5 or more for A/B comparisons")
    for card in conditions["cards"]:
        if card.get("perf_level") == "auto":
            repro_notes.append(
                f"{card.get('id')} ({card.get('name')}) is at performance level 'auto' (firmware-managed clocks)"
            )
    if max_slots == 1:
        repro_notes.append("server exposes 1 serving slot (concurrency > 1 skipped; interference is FIFO-serialized)")

    if server_info.get("has_chat_template") is False:
        warnings.append("server reported no chat template (raw text prompt behavior differs from chat traffic)")
    if server_info.get("downgrades"):
        warnings.append(f"server reported active downgrades: {', '.join(sorted(server_info['downgrades']))}")
    load_1m = host_info.get("load_1m")
    cpu_count = host_info.get("cpu_count") or 1
    if isinstance(load_1m, (int, float)) and load_1m > max(2.0, 0.5 * cpu_count):
        warnings.append(f"busy host during measurement (1-minute load average {load_1m} on {cpu_count} CPUs)")

    verdict = "MEASUREMENT" if not verdict_reasons else "NOT A MEASUREMENT"

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "verdict_reasons": verdict_reasons,
        "server": {
            "model": target_model,
            "engine": server_info.get("engine"),
            "max_context": max_context,
            "max_slots": max_slots,
            "downgrades": server_info.get("downgrades") or {},
        },
        "workload": workload,
        "conditions": conditions,
        "warnings": warnings,
        "reproducibility": {
            "stability": stability,
            "thermal": thermal,
            "notes": repro_notes,
        },
        "phases": {
            "decode_by_category": decode_by_category_phase,
            "concurrency_sweep": concurrency_phase,
            "prefill_sweep": prefill_phase,
            "interference": interference_phase,
        },
        "parity": None,
        "not_measured": list(NOT_MEASURED_ITEMS),
    }

    parity_failed = False
    if baseline_path is not None:
        base_doc = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        parity = compare_baseline(report, base_doc)
        report["parity"] = parity
        if not parity["passed"]:
            parity_failed = True
            say(f"baseline parity FAILED: {parity['reason']}")
        else:
            say(f"baseline parity PASSED ({parity['matched_requests']}/{parity['compared_requests']} exact)")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "diagnose.json"
    md_path = out_path / "diagnose.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    exit_code = 0 if (verdict == "MEASUREMENT" and not parity_failed) else 1
    say(
        f"verdict={verdict} stability={stability['verdict']} "
        f"wrote {json_path.name} and {md_path.name} (exit={exit_code})"
    )
    return report, exit_code


# ------------------------------------------------------------------------------------------------ Markdown renderer
def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "–"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}{suffix}"
    return str(val)


def _fmt_stat(summary: Mapping[str, Any] | None, digits: int = 2, suffix: str = "") -> str:
    if not summary or int(summary.get("count") or 0) == 0 or summary.get("median") is None:
        cnt = int((summary or {}).get("count") or 0)
        return f"– (n={cnt})"
    med = _fmt_num(summary["median"], digits, suffix)
    sp = summary.get("spread_pct")
    if sp is not None:
        return f"{med} (spread {sp:.1f}%)"
    return med


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a self-contained, path-free Markdown report from a diagnose report dict."""
    lines: list[str] = []
    verdict = report.get("verdict", "UNKNOWN")
    srv = report.get("server") or {}
    wl = report.get("workload") or {}
    cond = report.get("conditions") or {}
    repro = report.get("reproducibility") or {}
    stab = repro.get("stability") or {}
    therm = repro.get("thermal") or {}
    phases = report.get("phases") or {}

    lines.append("# XeStrata Diagnose Report")
    lines.append("")
    lines.append(f"- **Verdict**: `{verdict}`")
    lines.append(f"- **Stability**: `{stab.get('verdict', 'not judged')}`")
    lines.append(f"- **Timestamp (UTC)**: `{report.get('timestamp_utc')}`")
    lines.append(
        f"- **Model**: `{srv.get('model')}` | **Engine**: `{srv.get('engine') or '–'}` | "
        f"**Context**: `{srv.get('max_context') or '–'}` | **Slots**: `{srv.get('max_slots') or '–'}`"
    )
    lines.append(f"- **Runs per point**: `{wl.get('runs')}` (plus 1 unmeasured warmup)")
    lines.append(f"- **Workload fingerprint**: `{wl.get('fingerprint')}`")
    lines.append(f"- **Conditions fingerprint**: `{cond.get('fingerprint')}`")
    lines.append("")

    reasons = report.get("verdict_reasons") or []
    if reasons:
        lines.append("## Measurement Integrity Failures")
        lines.append("")
        for r in reasons:
            lines.append(f"- {r}")
        lines.append("")

    warns = report.get("warnings") or []
    if warns:
        lines.append("## Warnings")
        lines.append("")
        for w in warns:
            lines.append(f"- {w}")
        lines.append("")

    # Phase 1: Decode by category
    lines.append("## 1. Decode by Category")
    lines.append("")
    lines.append("| Category | Runs | Decode tok/s | ms/step | TTFT (ms) | Tokens (med) | Draft acc |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    cats = (phases.get("decode_by_category") or {}).get("categories") or {}
    for cat, entry in cats.items():
        s = entry.get("summary") or {}
        dr = s.get("draft") or {}
        dr_txt = (
            f"{dr['acceptance_rate'] * 100:.1f}% ({dr['accepted']}/{dr['offered']})"
            if dr.get("acceptance_rate") is not None else "–"
        )
        lines.append(
            f"| `{cat}` | {len(entry.get('runs') or [])} | "
            f"{_fmt_stat(s.get('decode_tok_s'), 1)} | "
            f"{_fmt_stat(s.get('ms_per_step'), 2)} | "
            f"{_fmt_stat(s.get('ttft_ms'), 1)} | "
            f"{_fmt_num((s.get('completion_tokens') or {}).get('median'), 0)} | "
            f"{dr_txt} |"
        )
    lines.append("")

    # Phase 2: Concurrency sweep
    lines.append("## 2. Concurrency Sweep")
    lines.append("")
    lines.append("| Streams | Status | Aggregate tok/s | Per-stream tok/s | ms/step | TTFT (ms) |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    conc_pts = (phases.get("concurrency_sweep") or {}).get("points") or {}
    for key in sorted(conc_pts, key=lambda x: int(x)):
        pt = conc_pts[key]
        if pt.get("skipped"):
            lines.append(f"| {pt.get('concurrency')} | SKIPPED ({pt.get('skip_reason')}) | – | – | – | – |")
            continue
        s = pt.get("summary") or {}
        lines.append(
            f"| {pt.get('concurrency')} | ok ({len(pt.get('runs') or [])}) | "
            f"{_fmt_stat(s.get('aggregate_tok_s'), 1)} | "
            f"{_fmt_stat(s.get('per_stream_tok_s'), 1)} | "
            f"{_fmt_stat(s.get('ms_per_step'), 2)} | "
            f"{_fmt_stat(s.get('ttft_ms'), 1)} |"
        )
    lines.append("")

    # Phase 3: Prefill sweep
    lines.append("## 3. Prefill Sweep")
    lines.append("")
    lines.append("| Target tokens | Status | Prompt tokens | Prefill tok/s | TTFT (ms) | Decode tok/s |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    pref_pts = (phases.get("prefill_sweep") or {}).get("points") or {}
    for key in sorted(pref_pts, key=lambda x: int(x)):
        pt = pref_pts[key]
        if pt.get("skipped"):
            lines.append(f"| {pt.get('target_tokens')} | SKIPPED ({pt.get('skip_reason')}) | – | – | – | – |")
            continue
        s = pt.get("summary") or {}
        lines.append(
            f"| {pt.get('target_tokens')} | ok ({len(pt.get('runs') or [])}) | "
            f"{_fmt_num((s.get('prompt_tokens') or {}).get('median'), 0)} | "
            f"{_fmt_stat(s.get('prefill_tok_s'), 1)} | "
            f"{_fmt_stat(s.get('ttft_ms'), 1)} | "
            f"{_fmt_stat(s.get('decode_tok_s'), 1)} |"
        )
    lines.append("")

    # Phase 4: Interference
    lines.append("## 4. Interference")
    lines.append("")
    inter = phases.get("interference") or {}
    if inter.get("skipped"):
        lines.append(f"- SKIPPED: {inter.get('skip_reason')}")
    else:
        s = inter.get("summary") or {}
        lines.append(
            "| Runs | Arriving TTFT (ms) | Arriving prefill tok/s | Bg baseline ITI (ms) "
            "| Bg max gap (ms) | Bg stall (ms) | Overlapped |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        lines.append(
            f"| {len(inter.get('runs') or [])} | "
            f"{_fmt_stat(s.get('arriving_ttft_ms'), 1)} | "
            f"{_fmt_stat(s.get('arriving_prefill_tok_s'), 1)} | "
            f"{_fmt_stat(s.get('baseline_iti_ms'), 2)} | "
            f"{_fmt_stat(s.get('max_gap_ms'), 2)} | "
            f"{_fmt_stat(s.get('stall_ms'), 2)} | "
            f"{s.get('overlapped_runs', 0)}/{len(inter.get('runs') or [])} |"
        )
    lines.append("")

    # Reproducibility
    lines.append("## Reproducibility")
    lines.append("")
    lines.append(
        f"- **Stability**: `{stab.get('verdict', 'not judged')}` "
        f"(threshold `{stab.get('max_spread_pct', MAX_SPREAD_PCT)}%`)"
    )
    if stab.get("unstable"):
        for item in stab["unstable"]:
            lines.append(
                f"  - `{item['metric']}`: spread `{item['spread_pct']:.2f}%` "
                f"(min={item['min']}, med={item['median']}, max={item['max']}, n={item['count']})"
            )
    host = cond.get("host") or {}
    lines.append(
        f"- **Host**: OS `{host.get('os') or '–'}` kernel `{host.get('kernel_release') or '–'}` "
        f"arch `{host.get('machine') or '–'}` CPUs `{host.get('cpu_count') or '–'}` "
        f"RAM `{host.get('ram_gb') or '–'} GB`"
    )
    lines.append(
        f"- **Host tuning**: governor=`{host.get('cpu_governor') or '–'}` "
        f"epp=`{host.get('cpu_energy_pref') or '–'}` "
        f"THP=`{host.get('thp') or '–'}` IOMMU=`{host.get('iommu') or '–'}`"
    )
    env_names = cond.get("env_set") or []
    env_display = ", ".join(f"`{e}`" for e in env_names) if env_names else "none"
    lines.append(f"- **Allow-listed env vars set (names only)**: {env_display}")
    t_cards = therm.get("cards") or []
    if t_cards:
        lines.append("")
        lines.append("| Card | Start temp (C) | Start spread (C) | End temp (C) | Power (W) | Perf levels |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for c in t_cards:
            st_s = (
                f"{c['start_temp_c_min']}..{c['start_temp_c_max']}"
                if c.get("start_temp_c_min") is not None else "–"
            )
            et_s = (
                f"{c['end_temp_c_min']}..{c['end_temp_c_max']}"
                if c.get("end_temp_c_min") is not None else "–"
            )
            pw_s = (
                f"{c['power_w_min']}..{c['power_w_max']}"
                if c.get("power_w_min") is not None else "–"
            )
            pl = ", ".join(c.get("perf_levels_seen") or []) or "–"
            lines.append(
                f"| `{c.get('id')}` ({c.get('name') or '–'}) | {st_s} | "
                f"{_fmt_num(c.get('start_temp_spread_c'), 1)} | {et_s} | {pw_s} | {pl} |"
            )
    notes = repro.get("notes") or []
    if notes:
        lines.append("")
        for note in notes:
            lines.append(f"- Note: {note}")
    lines.append("")

    # Parity
    parity = report.get("parity")
    if isinstance(parity, dict):
        lines.append("## Parity (vs Baseline)")
        lines.append("")
        lines.append(f"- **Compatible workload**: `{parity.get('baseline_compatible')}`")
        lines.append(f"- **Result**: `{'PASS' if parity.get('passed') else 'FAIL'}` ({parity.get('reason')})")
        if parity.get("baseline_compatible"):
            lines.append(
                f"- **Requests**: matched `{parity.get('matched_requests')}/{parity.get('compared_requests')}`, "
                f"mismatched `{parity.get('mismatched_requests')}`, missing `{parity.get('missing_requests')}`"
            )
        if parity.get("draft_acceptance_note"):
            lines.append(f"- **Draft acceptance**: {parity['draft_acceptance_note']}")
        for mm in (parity.get("mismatches") or [])[:10]:
            lines.append(
                f"  - mismatch `{mm['request']}` at index {mm['first_diff_index']}: "
                f"current={mm['current_token']!r} (len {mm['current_len']}) vs "
                f"baseline={mm['baseline_token']!r} (len {mm['baseline_len']})"
            )
        for ms in (parity.get("missing") or [])[:10]:
            lines.append(f"  - missing `{ms['request']}` (absent in {ms['missing_in']})")
        if parity.get("conditions_diff"):
            lines.append(f"- **Conditions differences** (informational, {len(parity['conditions_diff'])} field(s)):")
            for cd in parity["conditions_diff"][:10]:
                lines.append(f"  - `{cd['field']}`: current=`{cd['current']}` vs baseline=`{cd['baseline']}`")
        lines.append("")

    # Not measured
    lines.append("## Not Measured")
    lines.append("")
    for item in report.get("not_measured") or []:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)
