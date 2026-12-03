<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# Multi-GPU Execution

English | [日本語](MULTIGPU.ja.md)

Combine two or more GPUs in one PC — including mixed Intel, AMD, and NVIDIA cards (mixing NVIDIA requires the
`contrib-llvm` build). On systems with 2+ GPUs where it fits, `xestrata --setup` recommends **SC117 Swift**
(`IQ3_S` / `IQ3_XXS`) first.

> **Contents:** [Choosing a mode](#choosing-a-mode) · [Layer split and helper cache](#layer-split-and-helper-cache) ·
> [Replicas and split serving](#replicas-and-split-serving) · [Pipelined windows and limits](#pipelined-windows-and-limits)

## Choosing a mode

| Mode | Setting | Best for |
| --- | --- | --- |
| **Layer split** | `--gpus 1,2` / `--layer-split auto` | Spreading experts across GPUs when one card cannot fit them, cutting CPU offload |
| **Helper expert cache** | `--split-roles helper` / `--expert-cache-device1` | Sharing GPU 2 with image generation while offloading cold experts when idle |
| **Replicas** | Config JSON `"replicas": N` | Running independent engines per GPU for concurrent requests when the model fits on one card |
| **Split serving** | Config JSON `"split_serve": true` | Dedicating one GPU to prefill and another to decode so long prompts never stall decode |

## Layer split and helper cache

```bash
xestrata --setup --gpus 1,2                    # automatic split (--layer-split auto)
xestrata --setup --gpus 1,2 --layer-split 36   # start GPU 2 at layer 36
xestrata --gpu 1                               # run on GPU 1 for this session only
```

- **GPU numbering:** GPU 0 is the primary card (`XESTRATA_GPU_PCI` / `--gpu`); remaining GPUs are ordered by discrete
  first, then VRAM size and compute units (integrated GPUs are used only when explicitly named). Log labels `CUDA0`,
  `CUDA1`, etc. are device indices regardless of vendor.
- **Automatic split (`--layer-split auto`):** measures VRAM bandwidth, free VRAM, PCIe link speed, and CPU RAM
  bandwidth at startup to pick the fastest split point and stage order (`--split-order auto`). On two GPUs, it also
  compares helper-cache and single-GPU timings, using GPU 2 only when estimated gain exceeds 5%
  (`XESTRATA_SPLIT_GAIN_PCT`).
- **Inter-GPU handoff:** prefill chunks pipeline in 8 slices by default (`XESTRATA_HANDOFF_PIPE=2..16`, `0` disables)
  using shared peer-registered host memory (`XESTRATA_TP2_PEER=0` disables) to avoid redundant copies.
- **Plain engine:** Qwen3.6-35B-A3B, Ornith-1.5, and other plain models share the same layer-split and helper-cache
  machinery (defaulting to free-VRAM ratio split; override with `XESTRATA_SPLIT_ROLE=split|helper`).
- **Sharing GPU 2 with images:** when `--image-gpu auto` picks GPU 2, the text model uses GPU 2 only as a helper cache
  and releases it in tens of milliseconds during image jobs ([IMAGE](IMAGE.md#sharing-the-gpus-memory)).

### Key flags and environment variables

| Option / variable | Meaning |
| --- | --- |
| `--layer-split auto\|K[,K2..]` | Auto split, or starting layer for each subsequent GPU (e.g., `24,36,42` for 4 GPUs) |
| `--split-device D[,D2..]` | GPU index or PCI address for each stage |
| `--split-order auto\|as-given` | Auto-optimize stage order or preserve given order |
| `--split-skip-if-fits` | Stay on GPU 0 if all profiled experts fit (default `auto`) |
| `--batch-groups G\|auto` | With `--batch N`, divide slots into G groups to pipeline across stages ([BATCHING](BATCHING.md)) |
| `XESTRATA_DECODE_TIMING=1` | Log `GPU-reach wait` and per-layer CPU expert counts |

## Replicas and split serving

- **Replicas (`"replicas"`):** when a model fits on one GPU, launch independent engine instances per GPU to serve
  concurrent requests in parallel without slowing single-request decode.
- **Split serving (`"split_serve"`):** separates prefill and decode onto different GPUs and transfers KV / GDN state so
  long prompts do not block ongoing decode.

## Pipelined windows and limits

- **`--pipeline-windows 2`:** overlaps stage 0's next verification window with stage 1's current window on a single
  conversation.
- **Saved conversations:** `--conversation-save` files load only on an engine with the same split points.
- **Windows multi-GPU:** automatically partitions non-local memory budgets, uses atomic allocations, and suppresses iGPU
  tiers.
- **Helper-cache limits:** models with BF16 experts and Inkling-2-Mini reject `--expert-cache-device1..3`.
