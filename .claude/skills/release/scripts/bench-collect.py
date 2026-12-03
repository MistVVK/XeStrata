# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reads bench.sh's OUT/runs/*.txt and writes OUT/matrix.json (every run) and, per GPU, the prompt and output tables
(the median of the rounds; a cell no run finished is "-", one bench.sh stopped as too slow "too slow") as Markdown to
stdout.  An upstream run bench.sh stopped as too slow has "stopped" (prompt or output); one stopped in its output
takes its prompt rate from the last PP line.  XeStrata's runs' downgrades (the engine's "xestrata: downgrade KEY:"
lines, src/platform/downgrade.cpp: a library the build and the GPU promise that it could not take) are listed per
GPU after the tables: a release does not go out with one it did not expect.

    python .claude/skills/release/scripts/bench-collect.py OUT XE_NAME UP_NAME   # e.g. OUT xe0.1.41 v0.1.41
"""
import json
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
NAMES = {"xe": sys.argv[2], "up": sys.argv[3]}
ALL_TIERS = ["1k", "4k", "32k", "64k", "128k", "262k"]
BASE_TIERS = {"1k", "4k", "32k", "262k"}


def grab(pat, text, cast=float):
    m = re.search(pat, text, re.M)
    return cast(m.group(1)) if m else None


rows = []
for f in sorted((out / "runs").glob("*.txt")):
    m = re.fullmatch(r"(.+)-(xe|up)-(\w+)-(\d+)", f.stem)
    if not m:                                 # the warm-ups
        continue
    s = f.read_text(errors="replace")
    stopped = grab(r"^bench: stopped, upstream's (\w+)", s, str)
    pp = re.findall(r"^PP (\d+) (\d+) \d+ ([\d.]+)$", s, re.M)
    rows.append({
        "gpu": m.group(1), "engine": NAMES[m.group(2)], "tier": m.group(3), "round": int(m.group(4)),
        "prompt_tokens": grab(r"^prefill\s+(\d+) tokens", s, int),
        "prefill_tok_s": grab(r"^prefill\s+.*->\s+([\d.]+) tok/s", s),
        "decoded": grab(r"^decode\s+(\d+) tokens", s, int),
        "decode_tok_s": grab(r"^decode\s+.*->\s+([\d.]+) tok/s", s),
        "spec_accept": grab(r"^speculation\s+.*\(([\d.]+)\)", s),
        "stopped": stopped,
        "downgrades": sorted(set(re.findall(r"^xestrata: downgrade (\S+):", s, re.M))),
    })
    if stopped == "output" and pp and pp[-1][0] == pp[-1][1]:   # stopped after the prompt: its rate from PP
        rows[-1]["prefill_tok_s"] = float(pp[-1][2])
(out / "matrix.json").write_text(json.dumps(rows, indent=1) + "\n")
TIERS = [t for t in ALL_TIERS if t in BASE_TIERS or any(r["tier"] == t for r in rows)]

for gpu in sorted({r["gpu"] for r in rows}):
    for key, title, fmt in (("prefill_tok_s", "Prefill (tokens/s)", "{:,.0f}"),
                            ("decode_tok_s", "Decode (tokens/s)", "{:.1f}")):
        print(f"\n### {gpu}: {title}\n\n| Engine | " + " | ".join(t.upper() for t in TIERS) + " |")
        print("| --- |" + " ---: |" * len(TIERS))
        for name in NAMES.values():
            cells = []
            for t in TIERS:
                v = [r[key] for r in rows if (r["gpu"], r["engine"], r["tier"]) == (gpu, name, t) and r[key]]
                slow = [r for r in rows if (r["gpu"], r["engine"], r["tier"]) == (gpu, name, t) and r["stopped"]]
                cells.append(fmt.format(statistics.median(v)) if v else "too slow" if slow else "-")
            print(f"| {name} | " + " | ".join(cells) + " |")

for gpu in sorted({r["gpu"] for r in rows}):
    keys = sorted({k for r in rows if r["gpu"] == gpu and r["engine"] == NAMES["xe"] for k in r["downgrades"]})
    print(f"\n{gpu}: XeStrata's downgrades: " + (", ".join(keys) + " - check them before the release" if keys
                                                 else "none"))
