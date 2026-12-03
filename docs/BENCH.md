<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Measuring Speed

English | [日本語](BENCH.ja.md)

XeStrata uses one shared benchmark runner (`tools/bench_core.py`) across three text workloads (generate, serve, everyday
usage) plus image generation, so user records and development records compare directly.

## xestrata --bench

Measures your installed model and basic system bandwidth (RAM, PCIe, SSD), saving results under
`<data>/records/bench-<timestamp>/` (nothing is uploaded).

```bash
xestrata --bench                                  # standard run (~40 min)
xestrata --bench-verbose                          # add stage/kernel timings, GPU load/temp, output fingerprints
xestrata --bench --bench-rounds 3                 # repeat count (default 2)
xestrata --bench --bench-temperature 1.0          # temperature for serve & usage (default 0.7)
xestrata --bench --model IQ2_XS                   # model other than IQ3_XXS (e.g., --model IQ1_M --family coder)
xestrata --bench --original-strata v0.2.23        # interleaved comparison against an upstream Strata tag
```

| Workload | Method | Measures |
| --- | --- | --- |
| `generate` | Single-shot `xestrata-engine` (1K / 32K / 64K, 256 tokens, greedy) | Raw kernel and speculative decoding speed |
| `serve` | 4-turn conversation over `xestrata-engine --serve` | Server output loop and checkpoint resume latency |
| Everyday usage | `/v1/chat/completions` (5 JA + 5 EN turns + 7-step coding agent) | End-to-end speed including templates, thinking, and tools |
| Image generation | 1024x1024, 8 steps, seed 42 when `"images"` is configured | Sampling, VAE decode, and total time per image |

- Stop any running XeStrata server before starting. `summary.md` is ready to paste into reports.
- `--original-strata` builds or fetches upstream Strata per GPU (official release on NVIDIA, HIP build on AMD, Podman
  container on Intel; skipped for NVIDIA/Intel in `free` builds).

## xestrata --bench-original-compat

Runs upstream Strata's `tools/strata_bench.py` benchmark mode directly for apples-to-apples comparison with upstream
community reports.

```bash
xestrata --setup --bench-original-compat --long --clients 4
xestrata --setup --bench-original-compat --compare <previous-dir>
```

- Takes 3-10 minutes after model load and writes redacted results to `records/<date>-community-<GPU>-<model>/`.

## Upstream-sync and release benchmarks

- **Upstream sync:** `.claude/skills/upstream-sync/scripts/` (`bench_generate.py`, `bench_serve.py`, `bench_usage.py`,
  `ab_pair.py`) interleaves XeStrata and upstream on B70, RTX 4070, and RX 9060 XT; `judge.py` enforces <1% prefill and
  <5% other regressions.
- **Release tables:** `.claude/skills/release/scripts/bench.sh` builds the release speed comparison tables.

## Served PPL parity gate (`tools/served_ppl_check.py`)

Sends a corpus to a running server (`POST /v1/completions`, `echo=true`, `prompt_logprobs`) and checks **Served PPL
relative error** (default <= 1.0%), **mean KL**, **top-1 agreement**, and **32-token block-bootstrap 95% CI** against a
reference JSON or server (fail-closed exit code 1 on mismatch or BOS/token alignment error).

```bash
python3 tools/served_ppl_check.py --base http://127.0.0.1:8095 --corpus wt2=corpus.txt --out ref.json
python3 tools/served_ppl_check.py --base http://127.0.0.1:8096 --corpus wt2=corpus.txt --ref-json ref.json --tol-pct 1.0
```
