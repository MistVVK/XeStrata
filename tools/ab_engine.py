# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""A/B two engine builds or environments on one config: restart the server per arm, alternate arms over rounds.

    python tools/ab_engine.py strata-q2_0.json A:exe=/path/a B:exe=/path/b,XESTRATA_EXP_MODE=0 [--rounds 3]

An arm is NAME:key=value,...; `exe` replaces the config's engine, `xargs` appends ';'-separated engine arguments, every
other key is set in the engine's environment.  Each round starts the server once per arm (the arms' order alternates),
warms it up with one short answer, then sends the same requests: greedy, fixed prompts, a short chat set and one long
prompt.  Prints the server's own timings (llama.cpp's `timings`: decode and prompt tokens per second) per request and
the per-arm medians.  Decode numbers move run to run (the adaptive expert tier, the OS), so compare medians over rounds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List ten practical tips for learning a new language as an adult, one sentence each.",
)


def long_prompt(words: int) -> str:
    rng = random.Random(7)
    vocab = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
             "ledger quartz meadow anchor violet thunder").split()
    body = " ".join(rng.choice(vocab) for _ in range(words))
    return f"Here is a list of words:\n{body}\n\nSummarize what kinds of words appear in the list, in five sentences."


def post(port: int, prompt: str, max_tokens: int) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                         "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                         "script_guard": "off", "context_compress": "off"}).encode(),  # never in a measurement
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 1800) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    post(port, "Say hi.", 8)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError("server not ready")


def start_server(config: Path, port: int, env: dict):
    return subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "xestrata",
                             "--config", str(config), "--port", str(port)], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_server(proc) -> None:
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(5)


def abba_schedule(
    arms: Sequence[tuple[str, dict[str, str]]], blocks: int
) -> list[tuple[int, int, str, dict[str, str]]]:
    """Return interleaved A->B->B->A schedule slots as (block_idx, slot_idx, name, env)."""
    schedule: list[tuple[int, int, str, dict[str, str]]] = []
    rev = list(reversed(arms))
    for blk in range(blocks):
        slot = 0
        for name, env in list(arms) + rev:
            schedule.append((blk, slot, name, env))
            slot += 1
    return schedule


def pair_abba_blocks(a_vals: Sequence[float], b_vals: Sequence[float], abba: bool) -> tuple[list[float], list[float]]:
    """Pair A/B runs; in multi-block ABBA mode average each block's halves to cancel linear drift."""
    n = min(len(a_vals), len(b_vals))
    if abba and n >= 4 and n % 2 == 0:
        pa = [0.5 * (a_vals[i] + a_vals[i + 1]) for i in range(0, n, 2)]
        pb = [0.5 * (b_vals[i] + b_vals[i + 1]) for i in range(0, n, 2)]
        return pa, pb
    return list(a_vals[:n]), list(b_vals[:n])


def paired_bootstrap_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for relative speedup % of B over A: (mean(B) - mean(A)) / mean(A) * 100."""
    pairs = [(a, b) for a, b in zip(a_vals, b_vals) if a > 0.0 and b > 0.0]
    if not pairs:
        return (float("nan"), float("nan"), float("nan"))
    mean_a = statistics.mean(a for a, _ in pairs)
    mean_b = statistics.mean(b for _, b in pairs)
    point = (mean_b - mean_a) / mean_a * 100.0
    m = len(pairs)
    if m == 1 or n_boot <= 0:
        return (point, point, point)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        sa = 0.0
        sb = 0.0
        for _ in range(m):
            a_i, b_i = pairs[rng.randrange(m)]
            sa += a_i
            sb += b_i
        boots.append((sb - sa) / sa * 100.0)
    boots.sort()
    lo_idx = max(0, min(len(boots) - 1, int(math.floor((alpha / 2.0) * (len(boots) - 1)))))
    hi_idx = max(0, min(len(boots) - 1, int(math.ceil((1.0 - alpha / 2.0) * (len(boots) - 1)))))
    return (point, boots[lo_idx], boots[hi_idx])


def detect_monotonic_drift(series: Sequence[float], min_drop_frac: float = 0.05) -> tuple[bool, float]:
    """Detect monotonic thermal/frequency drift across >= 3 chronological runs of one arm."""
    vals = [v for v in series if v > 0.0]
    if len(vals) < 3:
        return (False, 0.0)
    rel = (vals[-1] - vals[0]) / vals[0]
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    mono_down = all(d <= 0.0 for d in diffs) and any(d < 0.0 for d in diffs)
    mono_up = all(d >= 0.0 for d in diffs) and any(d > 0.0 for d in diffs)
    drifted = (mono_down or mono_up) and abs(rel) >= min_drop_frac
    return (drifted, rel * 100.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--long-words", type=int, default=6000)
    ap.add_argument("--log", default="ab_engine.jsonl")
    ap.add_argument("--abba", action="store_true",
                    help="interleave A->B->B->A blocks (--rounds blocks) for thermal-drift cancellation")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="paired bootstrap resamples for 95%% CI (default: 2000)")
    ap.add_argument("--drift-threshold", type=float, default=0.05,
                    help="relative monotonic drift fraction that triggers a thermal drift warning (default: 0.05)")
    ap.add_argument("--gate-min-pct", type=float, default=None,
                    help="optional CI gate: exit non-zero if decode 95%% CI lower bound < this %% or drift triggers")
    a = ap.parse_args()
    base = json.loads(Path(a.config).read_text())
    arms: list[tuple[str, dict[str, str]]] = []
    for s in a.arms:
        name, _, kv = s.partition(":")
        env = dict(x.split("=", 1) for x in kv.split(",") if x)
        arms.append((name, env))
    reqs = [(f"chat{i}", p) for i, p in enumerate(PROMPTS)] + [("long", long_prompt(a.long_words))]
    res: dict[str, dict[str, list[dict]]] = {n: {} for n, _ in arms}
    schedule: list[tuple[int, int, str, dict[str, str]]]
    if a.abba:
        schedule = abba_schedule(arms, a.rounds)
    else:
        schedule = []
        for rnd in range(a.rounds):
            order = arms if rnd % 2 == 0 else arms[::-1]
            for slot, (name, env) in enumerate(order):
                schedule.append((rnd, slot, name, env))
    with open(a.log, "a") as out:
        for rnd, slot, name, env in schedule:
            cfg = dict(base)
            e = dict(env)
            if "exe" in e:
                cfg["exe"] = e.pop("exe")
            if "xargs" in e:                       # extra engine arguments, ';'-separated
                cfg["args"] = list(base["args"]) + e.pop("xargs").split(";")
            cfg["port"] = a.port
            cfg["log"] = str(Path(tempfile.gettempdir()) / f"ab_{name}_r{rnd}_s{slot}.log")
            cpath = Path(tempfile.gettempdir()) / f"ab_{name}.json"
            cpath.write_text(json.dumps(cfg, indent=1))
            penv = dict(os.environ, **e)
            proc = start_server(cpath, a.port, penv)
            try:
                t0 = time.time()
                wait_ready(a.port, proc)
                print(f"round {rnd} slot {slot} {name}: ready in {time.time() - t0:.0f} s", flush=True)
                for tag, p in reqs:
                    r = post(a.port, p, a.max_new)
                    t = r.get("timings", {})
                    row = {"round": rnd, "slot": slot, "abba": a.abba, "arm": name, "req": tag,
                           "decode": t.get("predicted_per_second"),
                           "prompt": t.get("prompt_per_second"), "prompt_n": t.get("prompt_n"),
                           "n": r.get("usage", {}).get("completion_tokens"),
                           "text": r["choices"][0]["message"].get("content", "")[:80]}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    res[name].setdefault(tag, []).append(row)
                    print(f"  {tag:6s} decode {row['decode']} tok/s  prompt {row['prompt']} tok/s ({row['prompt_n']})  "
                          f"n {row['n']}", flush=True)
            finally:
                stop_server(proc)
    print("\nmedians over rounds:")
    for tag, _ in reqs:
        cells = []
        for name, _ in arms:
            rows = res[name].get(tag, [])
            d = statistics.median([x["decode"] for x in rows if x["decode"]]) if rows else float("nan")
            pr = statistics.median([x["prompt"] for x in rows if x["prompt"]]) if rows else float("nan")
            cells.append(f"{name}: decode {d:6.1f}  prompt {pr:7.1f}")
        print(f"  {tag:6s} | " + " | ".join(cells))
    gate_failed = False
    if len(arms) == 2:
        arm_a, arm_b = arms[0][0], arms[1][0]
        print(f"\npaired bootstrap 95% CI ({arm_b} vs {arm_a}, {'ABBA' if a.abba else 'alternating'}, "
              f"n_boot={a.bootstrap}):")
        for tag, _ in reqs:
            da = [float(x["decode"]) for x in res[arm_a].get(tag, []) if x.get("decode")]
            db = [float(x["decode"]) for x in res[arm_b].get(tag, []) if x.get("decode")]
            pa, pb = pair_abba_blocks(da, db, a.abba)
            d_pt, d_lo, d_hi = paired_bootstrap_ci(pa, pb, n_boot=a.bootstrap, seed=0)
            pra = [float(x["prompt"]) for x in res[arm_a].get(tag, []) if x.get("prompt")]
            prb = [float(x["prompt"]) for x in res[arm_b].get(tag, []) if x.get("prompt")]
            ppa, ppb = pair_abba_blocks(pra, prb, a.abba)
            p_pt, p_lo, p_hi = paired_bootstrap_ci(ppa, ppb, n_boot=a.bootstrap, seed=1)
            print(f"  {tag:6s} | decode {d_pt:+6.2f}% [{d_lo:+6.2f}%, {d_hi:+6.2f}%] | "
                  f"prompt {p_pt:+6.2f}% [{p_lo:+6.2f}%, {p_hi:+6.2f}%]")
            if a.gate_min_pct is not None and (math.isnan(d_lo) or d_lo < a.gate_min_pct):
                gate_failed = True
            for arm_name, series in ((arm_a, da), (arm_b, db)):
                drifted, drift_pct = detect_monotonic_drift(series, min_drop_frac=a.drift_threshold)
                if drifted:
                    print(f"  [WARN] monotonic thermal drift detected on {arm_name}/{tag}: {drift_pct:+.2f}% "
                          f"across {len(series)} runs")
                    if a.gate_min_pct is not None:
                        gate_failed = True
    return 2 if gate_failed else 0


if __name__ == "__main__":
    sys.exit(main())
