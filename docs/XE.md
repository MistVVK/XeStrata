<!--
SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
SPDX-License-Identifier: LGPL-3.0-or-later
-->
# SYCL Computing Engine and Runtime Design (XE)

English | [日本語](XE.ja.md)

Architecture, runtime contracts, CPU/PCIe expert splitting, vision encoding, and test coverage for XeStrata's SYCL
backend (Intel Level Zero, AMD HIP, and NVIDIA CUDA).

> **Contents:** [Shared computing engine](#shared-computing-engine) ·
> [Runtime contracts and determinism](#runtime-contracts-and-determinism) ·
> [CPU vs PCIe split for cache-miss experts](#cpu-vs-pcie-split-for-cache-miss-experts) ·
> [Vision encoder](#vision-encoder) · [Mixed-precision tensors (IQ2_XS example)](#mixed-precision-tensors-iq2_xs-example) ·
> [Verification and test suite](#verification-and-test-suite)

## Shared computing engine

Every text model (Qwen3.8-Flash-Next and plain engine) and image model (DiT, VAE, text encoder, upscaler) runs on one
shared set of SYCL and CPU building blocks:

| Area | Shared components | Notes |
| --- | --- | --- |
| **Dense GEMM** | `src/prefill/gemm.cpp`, `mma_gemm` | `free`: Intel own kernels / AMD rocBLAS; `contrib-llvm`: oneMKL / rocBLAS / cuBLAS via oneMath, auto-selected per shape against own kernels |
| **Quantized GEMM/GEMV** | `iq_mmq`, `i8_gemm`, `s_gemv` / `s2_gemv` | Selects XMX / WMMA / Tensor Core from device matrix capabilities, falling back to DP4a |
| **Attention and KV** | `flash_attn` (XeFlash), `kv_q8` / `kv_q4` / `kv_stream` | Compressed KV (`i4r` / `i6r` / `int8`); image attention uses Intel oneDNN / AMD AOTriton / NVIDIA cuDNN (or own kernels) |
| **Row ops** | `dit_rows.hpp`, `rms_norm_rows`, `qk_norm_rope.hpp` | Register-resident Walsh-Hadamard transform, QK norm + RoPE, activation quantization |
| **CPU paths** | `src/kernels/cpu/` (AVX2 / AVX-VNNI / AVX-512) | Runtime CPUID dispatch to AVX-512 (F/BW/VL/VNNI/VBMI); verified under Intel SDE (`-icx`) |
| **Safety** | `--spill-scan`, GPU hang failsafe | Register-spill checks and GPU hang protection shared across all three GPU vendors |

## Runtime contracts and determinism

- **Adaptive fast paths:** startup measures per-shape GEMM backends, `--spec-window auto`, and short-prefill CPU/GPU
  ratios, which can introduce last-bit rounding differences in greedy output across runs.
- **Bit-reproducible comparison runs (A/A checks):** combine `XESTRATA_NO_BLAS=1` (force XeStrata's own dense kernels),
  `--spec-window min-p --spec-min-p 0` with `--suffix-draft 0` (fixed window size), and `XESTRATA_EXACT=1` (fixed-point
  integer reduction across CPU and GPU experts; ~7% slower 1K prefill, ~3% slower decode, opt-in).
- **Small-GPU VRAM reserve:** defaults to 1/32 of VRAM (700-768 MiB) and automatically lowers to as little as 300 MiB
  (never below `--vram-reserve-mib`) when needed to fit a 256-token prefill chunk.
- **Pre-READY page-migration settle (Linux):** waits up to 30 seconds for `/proc/vmstat` `pgmigrate_success` to drop
  below 10,000 pages/s for 2 consecutive seconds before reporting READY (`XESTRATA_SETTLE_S=0` disables).

## CPU vs PCIe split for cache-miss experts

Startup measures CPU pool expert time, PCIe `fetch_blobs` time, VRAM expert time, and host memory bandwidth, then
balances cache misses so the slower of CPU and PCIe finishes earliest:

- **Bandwidth contention:** models shared host-RAM contention and routes misses over PCIe only when estimated >= 10%
  faster than CPU-only.
- **Runtime refinement:** if observed CPU time diverges > 15% from startup estimates, re-tunes up to 3 times at calls
  512, 1,024, and 2,048 (`XESTRATA_PCIE_SPLIT_REFINE=0` disables).
- **Level Zero host USM:** migrates expert arenas to host USM only when PCIe direct reads are selected
  (`XESTRATA_ARENA_HOST_USM=0|1` overrides).

## Vision encoder

Text and image engines share `xestrata-vision` (`src/core/vision.cpp`):

- **Fallback order:** GPU encoder (selected by PCI address) -> CPU encoder (int8 quantized with AVX2 / AVX-VNNI /
  AVX-512 VNNI; `XESTRATA_VISION_CPU_I8=0` selects BF16).
- **Failsafe:** if vision fails to start or exits, text chat keeps running and `/v1/status` reports `vision.error`.

## Mixed-precision tensors (IQ2_XS example)

`IQ2_XS` packs mix 12 storage formats (no individual tensor is stored as `IQ2_XS`):

| Tensor role | Storage formats |
| --- | --- |
| Routed expert gate / up | `IQ2_S` (34L), `IQ2_XXS` (11L), `IQ1_M` (3L) |
| Routed expert down | `Q2_0` (all 48L) |
| Dense weights & shared experts | `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q6_K`, `Q8_0`, `Q2_0` |
| Token embeddings / output head / PLE n-gram | `IQ4_XS` / `IQ4_NL` |
| HC, router, SSM, indexer / norms | `BF16` / `F32` (PLE conv `F16`) |

## Verification and test suite

- **CTest (`ctest -j$(nproc) -LE slow` / full `ctest -j$(nproc)`):** `xestrata-device --selftest`,
  `elementwise_parity`, `s_gemv*`, `s2_gemv*`, `rope_parity`, `router_top10_parity`, `bf16_gemv_parity`,
  `quantize_act_parity`, `qsa_parity`, `kv_q8/q4/stream_parity`, `gdn_parity`, `gr_parity`, `cvec_parity`,
  `shared_expert_parity`, `sampler_parity`, `gguf_reader_test`, `suffix_drafter_test`, `controller_test`,
  `conv_cache_test`, etc.
- **Model-backed probes:** `native_expert_parity`, `iq_parity`, `qsa_prompt_attn_parity`, and `ple_parity` run manually
  against real shards/fixtures.
- **Small-GPU / no-XMX checks:** verified with
  `XESTRATA_VRAM_LIMIT_MIB=8192 XESTRATA_MAX_ALLOC_MIB=4096 XESTRATA_NO_XMX=1`.
- **Python and GUI tests:** `python -m unittest` (`serve/`, `tools/`), `dotnet test launcher/Tests`, and
  `python tools/launcher_i18n.py`.
