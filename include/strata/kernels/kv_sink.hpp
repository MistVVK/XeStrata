// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/kv_sink.hpp - Uncompressed BF16 attention-sink buffer contract (pos 0..3)
// for low-bit rotated KV caches (kv_i4r / kv_tcq).
#pragma once

#include "strata/platform/env.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Number of leading sequence positions protected in exact BF16 (rotated domain when applicable).
inline constexpr int kKvSinkTokens = 4;

/// Bytes for one plane (K or V) of BF16 attention sinks: [kKvSinkTokens, n_head_kv, head_dim] * 2 B.
inline constexpr uint64_t kv_sink_plane_bytes(int64_t n_head_kv, int64_t head_dim) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0;
    return static_cast<uint64_t>(kKvSinkTokens) * static_cast<uint64_t>(n_head_kv) *
           static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
}

/// Element offset into a BF16 sink plane for (pos, kv_head).
inline constexpr int64_t kv_sink_row_offset(int64_t pos, int64_t kv_head, int64_t n_head_kv, int64_t head_dim) noexcept {
    return (pos * n_head_kv + kv_head) * head_dim;
}

/// True when `pos` falls inside the protected attention-sink window.
inline constexpr bool kv_is_sink_pos(int64_t pos) noexcept {
    return pos >= 0 && pos < kKvSinkTokens;
}

/// XESTRATA_KV_SINK=1 enables BF16 sink protection (opt-in; unset or 0 disables).
inline bool kv_sink_enabled() noexcept {
    const char* v = strata::env_get("KV_SINK");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

}  // namespace strata::kernels
