// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/moe_route.hpp - device-side MoE routing and per-expert dispatch list builders shared across
// LLMs (PlainModel / Qwen3.8 / Nemotron-H) and image DiTs (HunyuanImage 3.0).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Whether GPU-side MoE router grouping is enabled (default true; XESTRATA_GPU_ROUTER_GROUP=0 falls back to legacy
/// host grouping for Leave-One-Out A/B diagnosis).
bool moe_route_gpu_enabled() noexcept;

/// Device-side histogram of `n` routed expert ids (`idx[0..n)`) into `counts[0..E)`:
///   - `counts` (`E + 1` int32, device pointer): `counts[0..E-1]` holds each expert's count; `counts[E]` is non-zero
///     if any entry was out of range (`< (allow_neg1 ? -1 : 0)` or `>= E`).
///   - `routed_acc` (`E` int32, device pointer, optional): adds `counts[e]` into `routed_acc[e]` on device.
void moe_route_histogram(const int32_t* idx, int64_t n, int64_t E, int32_t* counts, void* stream,
                         bool allow_neg1 = false, int32_t* routed_acc = nullptr);

/// Device-side scatter of `T * K` routed assignments (`idx[t * K + k]`, optional `wt`) using caller-supplied
/// per-expert starting offsets `offsets[0..E)` on the device.
///
/// Output buffers (device pointers):
///   - `rows` (`T * K` int32, optional): token index `t = i / K` for each grouped slot.
///   - `w` (`T * K` float, optional): corresponding routing weight `wt[i]`.
///   - `cursor` (`E` int32): device scratch buffer, used where the ordered scatter does not fit (`E > 2048` or too
///     little local memory): initialized from `offsets` and incremented atomically, the order within an expert lost.
///   - `slot` (`T * K` int32, optional): inverse map `slot[t * K + k] = grouped_pos` (`0` for `-1` sentinel).
///   - `entry` (`T * K` int32, optional): forward map `entry[grouped_pos] = t * K + k`.
///
/// Within an expert the entries keep their order `i = t * K + k` (as `moe_route_lists`).
void moe_route_scatter_from_offsets(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E,
                                    const int32_t* offsets, int32_t* rows, float* w, int32_t* cursor, void* stream,
                                    int32_t* slot = nullptr, int32_t* entry = nullptr);

/// Group `T * K` routed assignments (`idx[t * K + k]` in `[0, E)`, weight `wt[t * K + k]`) by expert on the device.
///
/// Output buffers (device pointers):
///   - `bounds` (`E + 1` int32): CSR offsets, `bounds[0] == 0`, `bounds[E] == active_rows`; expert `e`'s rows lie in
///     `[bounds[e], bounds[e + 1])`.
///   - `rows` (`T * K` int32, optional): token index `t = i / K` for each grouped slot; within an expert the entries
///     keep their order `i = t * K + k`, as the host grouping places them (deterministic).
///   - `w` (`T * K` float, optional): corresponding routing weight `wt[i]`.
///   - `cursor` (`E` int32): device scratch buffer for the atomic scatter, taken where the ordered one does not fit
///     (`E > 2048` or too little local memory; the order within an expert is then the atomics').
///   - `slot` (`T * K` int32, optional): inverse map `slot[t * K + k] = grouped_pos`, so callers can map per-token
///     assignments directly to grouped expert slots (e.g. `moe_combine` / `quantize_scatter`).
///   - `entry` (`T * K` int32, optional): forward map `entry[grouped_pos] = t * K + k`.
///   - `routed_acc` (`E` int32, optional): accumulates each expert's routed count on device.
///
/// Purely shape-driven: works for any `T >= 0`, `K > 0`, `E > 0`.  `stream` null synchronizes before returning.
void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot = nullptr,
                     int32_t* entry = nullptr, int32_t* routed_acc = nullptr);

/// Softmax top-K router (`logits [T][E]` -> `idx [T][K]`, `wt [T][K]`, renormalized over top-K).
/// Delegates to `router_top10` (`K <= 32`, `E <= 1024`).
void moe_route_softmax(const float* logits, int64_t T, int64_t E, int64_t K, int32_t* idx, float* wt, void* stream);

/// Sigmoid top-K router with optional correction bias (`logits [T][E]`, `bias [E]` or null -> `idx [T][K]`,
/// `wt [T][K]`, optional renormalization and scaling).  Delegates to `glm5_router_sigmoid` (`K <= 32`).
void moe_route_sigmoid(const float* logits, const float* bias, int64_t T, int64_t E, int64_t K, bool norm, float scale,
                       int32_t* idx, float* wt, void* stream);

/// One-call routing + per-expert CSR dispatch list build: routes `logits [T][E]` via softmax (`sigmoid == false`) or
/// sigmoid (`sigmoid == true`, using optional `bias`, `norm`, `scale`) into `idx`/`wt [T][K]`, then groups by expert
/// into `bounds`/`rows`/`w` (and optional `slot`).
void moe_route_dispatch_lists(const float* logits, const float* bias, bool sigmoid, bool norm, float scale, int64_t T,
                              int64_t E, int64_t K, int32_t* idx, float* wt, int32_t* bounds, int32_t* rows, float* w,
                              int32_t* cursor, void* stream, int32_t* slot = nullptr);

}  // namespace strata::kernels
