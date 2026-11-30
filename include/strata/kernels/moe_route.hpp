// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/moe_route.hpp - device-side MoE routing and per-expert dispatch list builders shared across
// LLMs (PlainModel / Qwen3.8 / Nemotron-H) and image DiTs (HunyuanImage 3.0).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Group `T * K` routed assignments (`idx[t * K + k]` in `[0, E)`, weight `wt[t * K + k]`) by expert on the device.
///
/// Output buffers (device pointers):
///   - `bounds` (`E + 1` int32): CSR offsets, `bounds[0] == 0`, `bounds[E] == T * K`; expert `e`'s rows lie in
///     `[bounds[e], bounds[e + 1])`.
///   - `rows` (`T * K` int32): token index `t = i / K` for each grouped slot (order within an expert follows device
///     atomics, which does not change any token's independent expert product).
///   - `w` (`T * K` float): corresponding routing weight `wt[i]` (optional: may be null if caller only needs `rows` or
///     `slot`).
///   - `cursor` (`E` int32): device scratch buffer used for atomic scatter.
///   - `slot` (`T * K` int32, optional): inverse map `slot[t * K + k] = grouped_pos`, so callers can map per-token
///     assignments directly to grouped expert slots (e.g. `moe_combine` / `quantize_scatter`).
///
/// Purely shape-driven: works for any `T >= 0`, `K > 0`, `E > 0`.  `stream` null synchronizes before returning.
void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot = nullptr);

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
