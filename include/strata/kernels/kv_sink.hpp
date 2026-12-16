// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/kv_sink.hpp - Uncompressed BF16 attention-sink buffer contract (pos 0..n_sink-1,
// default 4, up to 16) for low-bit rotated KV caches (kv_i4r / kv_tcq).
//
// Configurable Sink-16 retention upper bound derived from kusuriya-labs/shelf
// (0a70273cc1c2a86bfe54079f9fde51d755da6916, MIT).
#pragma once

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

/// Default number of leading sequence positions protected in exact BF16 (rotated domain when applicable).
inline constexpr int kKvSinkTokens = 4;

/// Maximum configurable number of protected leading sequence positions (Sink-16).
inline constexpr int kKvSinkMaxTokens = 16;

/// Bytes for one plane (K or V) of BF16 attention sinks: [n_sink, n_head_kv, head_dim] * 2 B.
inline constexpr uint64_t kv_sink_plane_bytes(int64_t n_head_kv, int64_t head_dim, int n_sink) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0 || n_sink <= 0) return 0;
    return static_cast<uint64_t>(n_sink) * static_cast<uint64_t>(n_head_kv) *
           static_cast<uint64_t>(head_dim) * sizeof(uint16_t);
}

inline constexpr uint64_t kv_sink_plane_bytes(int64_t n_head_kv, int64_t head_dim) noexcept {
    return kv_sink_plane_bytes(n_head_kv, head_dim, kKvSinkTokens);
}

/// Element offset into a BF16 sink plane for (pos, kv_head).
inline constexpr int64_t kv_sink_row_offset(int64_t pos, int64_t kv_head, int64_t n_head_kv, int64_t head_dim) noexcept {
    return (pos * n_head_kv + kv_head) * head_dim;
}

/// True when `pos` falls inside the protected attention-sink window [0, n_sink).
inline constexpr bool kv_is_sink_pos(int64_t pos, int n_sink) noexcept {
    return pos >= 0 && pos < n_sink;
}

inline constexpr bool kv_is_sink_pos(int64_t pos) noexcept {
    return kv_is_sink_pos(pos, kKvSinkTokens);
}

/// Configured BF16 sink count from XESTRATA_KV_SINK: 0 (unset/0), 4 ("1"/default enabled), or 2..kKvSinkMaxTokens.
inline int kv_sink_tokens() noexcept {
    const char* v = strata::env_get("KV_SINK");
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) return 0;
    if (v[0] == '1' && v[1] == '\0') return kKvSinkTokens;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end != v && *end == '\0' && n >= 2) {
        return static_cast<int>(std::min<long long>(n, kKvSinkMaxTokens));
    }
    return kKvSinkTokens;
}

/// XESTRATA_KV_SINK!=0 enables BF16 sink protection (opt-in; unset or 0 disables).
inline bool kv_sink_enabled() noexcept {
    return kv_sink_tokens() > 0;
}

}  // namespace strata::kernels
