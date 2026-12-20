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
| **Auto multi-GPU** | `--gpus auto` | Automatic discrete-GPU topology selection across GGUF, plain, and `.mix` models |
| **Tensor parallelism (TP)** | `--tp auto\|2\|4` | Splitting per-layer compute and weights across 2 or 4 homogeneous same-backend P2P GPUs |
| **Layer split** | `--gpus 1,2` / `--layer-split auto` | Spreading experts across GPUs when one card cannot fit them, cutting CPU offload |
| **Helper expert cache** | `--split-roles auto-elastic\|helper` / `--expert-cache-device1` / `--mix-helper-device` | Sharing GPU 2 with image generation while offloading cold experts when idle |
| **Elastic pool & replicas** | `--orchestration auto\|throughput` / `"replicas": N` | Running independent engines per GPU for concurrent bursts (auto-scaled standby GPUs) |
| **Split serving** | Config JSON `"split_serve": true` | Dedicating one GPU to prefill and another to decode so long prompts never stall decode |

## Layer split and helper cache

```bash
xestrata --setup --gpus auto                   # automatic multi-GPU selection
xestrata --setup --gpus 1,2                    # automatic split (--layer-split auto)
xestrata --setup --gpus 1,2 --layer-split 36   # start GPU 2 at layer 36
xestrata --gpu 1                               # run on GPU 1 for this session only
```

- **Priority order:** `XESTRATA_LAYER_SPLIT=off` is the top-level single-GPU override across setup, server, and engine
  CLIs, suppressing split, helper, and remote options without editing the saved config. Passing `--gpu` and `--gpus`
  together is rejected.
- **GPU numbering:** GPU 0 is the primary card (`XESTRATA_GPU_PCI` / `--gpu`); remaining GPUs are ordered by discrete
  first, then VRAM size and compute units (integrated GPUs are considered only via `XESTRATA_REMOTE_IGPU` or explicit
  selection, never as a Layer Split stage). Log labels `CUDA0`, `CUDA1`, etc. are device indices regardless of vendor.
- **Automatic split (`--layer-split auto`):** `TopologyProbe` v2 measures VRAM bandwidth, free VRAM, PCIe H2D/D2H
  bandwidth, pairwise P2P capability, CPU RAM bandwidth, and helper round-trip latency (cached in
  `<data>/topology-probe.json`) and invokes `choose_execution_plan` to pick the fastest verified plan across single-GPU,
  native SYCL TP=2/4 (homogeneous same-backend P2P), Helper, and asymmetric Layer Split for GGUF, plain, and `.mix`
  models. When a model fits on one card, the selector also evaluates 4 multi-GPU speedup paths: prefill piece-pipelining
  (Case 1), elastic burst replicas / `--batch-groups auto` (Case 2), `--pipeline-windows auto` overlap (Case 3), and
  async prefill or zero-restart standby image coexistence (Case 4).
- **Native SYCL tensor parallelism (`--tp auto|off|2|4`):** splits Q/K/V/O attention, GDN projections, dense FFN, and MoE
  expert projections (EP-TP) across 2 or 4 GPUs with FP32/BF16 collective AllReduce (`XESTRATA_TP_CODEC=auto|fp32|bf16`)
  and strict lockstep commit voting. `--tp auto` enables TP only when same-backend P2P cards pass VRAM, alignment, and
  predicted speedup gates; heterogeneous pairs stay off auto-TP unless explicitly requested.
- **Role constraints (`--split-roles`):** `any` evaluates all modes; `helper` forbids Split; `auto-elastic` prefers
  elastic Helper when GPU 2 is shared with image generation and automatically promotes to Split if the primary GPU
  cannot fit full-model dense weights and KV.
- **Inter-GPU handoff:** prefill chunks pipeline in 8 slices by default (`XESTRATA_HANDOFF_PIPE=2..16`, `0` disables)
  using shared peer-registered host memory (`XESTRATA_SHARED_PINNED=0`, `XESTRATA_TP2_PEER=0`, `XESTRATA_P2P=0` each
  disable their respective transport independently). Optional wire codecs `XESTRATA_HANDOFF_BF16=1` (Split) and
  `XESTRATA_REMOTE_FP16=1` / `XESTRATA_REMOTE_REDUCE=1` (Helper on-helper reduction) cut PCIe transfer volume.
- **Plain and `.mix` engines:** Qwen3.6-35B-A3B, Ornith-1.5, dense/loop plain models, and Qwen4-35B-A3B `.mix` share
  the same selector, `MixHelperGpu`, asymmetric layer split, and checked `HELPER` lease wire.
- **Sharing GPU 2 with images:** when `--image-gpu auto` picks GPU 2, the server verifies 8-key `INFO` topology lines
  tagged with `XESTRATA_TOPO_GEN` and uses checked `HELPER off/on topo_gen=G req_seq=Q` replies to lease GPU 2 in tens
  of milliseconds ([IMAGE](IMAGE.md#sharing-the-gpus-memory)). Unconfirmed faults fail closed (`Isolated`) until resync.

### Key flags and environment variables

| Option / variable | Meaning |
| --- | --- |
| `--gpus auto\|D1,D2[,..]` | Auto-select usable discrete GPUs, or specify an explicit stage list |
| `--tp auto\|off\|2\|4` | Native SYCL tensor parallelism degree (`auto` enables on verified homogeneous P2P cards) |
| `--layer-split auto\|K[,K2..]` | Auto split, or starting layer for each subsequent GPU (e.g., `24,36,42` for 4 GPUs) |
| `--pipeline-windows auto\|0\|1\|2` | Verification window overlap (`auto` enables `2` on split stages when gain exceeds threshold) |
| `--orchestration auto\|latency\|throughput\|off` | Server-level multi-GPU orchestration policy (elastic standby pool and image coexistence) |
| `--split-device D[,D2..]` | GPU index or PCI address for each stage |
| `--split-order auto\|as-given` | Auto-optimize stage order or preserve given order |
| `--split-roles any\|helper\|auto-elastic` | Role policy for `--layer-split auto` (server uses `auto-elastic` with image sharing) |
| `--split-skip-if-fits` | Stay on GPU 0 if all profiled experts fit (default `auto`) |
| `--mix-helper-device D` | Force `.mix` `MixHelperGpu` onto GPU index or PCI `D` |
| `--batch-groups G\|auto` | With `--batch N`, divide slots into G groups to pipeline across stages ([BATCHING](BATCHING.md)) |
| `XESTRATA_LAYER_SPLIT=off` | Top-level single-GPU override suppressing all split/helper/remote modes |
| `XESTRATA_TP_CODEC=auto\|fp32\|bf16` | Collective AllReduce wire precision for native SYCL TP |
| `XESTRATA_MULTI_COMPUTE_GAIN_PCT` | Minimum predicted ETA gain (%) before waking an elastic standby replica (default `8`) |
| `XESTRATA_PREFILL_LAMBDA` | Prefill vs decode weight ratio for `choose_execution_plan` cost scoring |
| `XESTRATA_TOPO_GEN=G` | Monotonic topology generation echoed in `INFO` and checked on every `HELPER` command |
| `XESTRATA_P2P=0` / `XESTRATA_TP2_PEER=0` / `XESTRATA_SHARED_PINNED=0` | Independently disable direct P2P, peer registration, or shared pinned staging |
| `XESTRATA_HANDOFF_BF16=1` / `XESTRATA_REMOTE_FP16=1` | Enable BF16 stage handoff or IEEE FP16 helper wire codec |
| `XESTRATA_TOPOLOGY_PROBE=fresh` | Ignore cached `<data>/topology-probe.json` and re-measure |
| `XESTRATA_DECODE_TIMING=1` | Log `GPU-reach wait` and per-layer CPU expert counts |

## Replicas and split serving

- **Elastic standby pool (`--orchestration auto|throughput`):** when a model fits on GPU 0 alone (`topo_role=alone`) and
  another discrete GPU is unused, `ElasticPoolEngine` keeps single-user latency pinned to GPU 0 (`E0`) and wakes a
  standby replica on demand during concurrent bursts whenever ETA gain exceeds `XESTRATA_MULTI_COMPUTE_GAIN_PCT`. If an
  image job needs the standby card, `CardLeaseManager` v2 evicts the standby child cleanly without restarting `E0`.
- **Replicas (`"replicas"`):** launch fixed independent engine instances per GPU to serve concurrent requests in parallel
  without slowing single-request decode.
- **Split serving (`"split_serve"`):** separates prefill and decode onto different GPUs and transfers KV / GDN state so
  long prompts do not block ongoing decode.

## Pipelined windows and limits

- **`--pipeline-windows auto|2`:** overlaps stage 0's next verification window with stage 1's current window on a single
  conversation. `auto` selects `2` when split stages benefit from overlap and falls back cleanly on non-finite logits
  before commit.
- **Saved conversations:** `--conversation-save` files load only on an engine with the same split points.
- **Windows multi-GPU:** automatically partitions non-local memory budgets, uses atomic allocations, and suppresses iGPU
  tiers.
- **Helper-cache limits:** models with BF16 experts reject `--expert-cache-device1..3`; legacy engines without 8-key
  `INFO` topology or unconfirmed helper close faults transition the card to `Isolated` and refuse concurrent lending
  until resync.
