// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/kv_admission.hpp - Chunk-exact admission for VMM elastic KV pools.
//
// Each reserved VMM range (K, V, indexer, optional K/V scales per layer) rounds up independently to
// whole physical chunks (typically 2 MiB on Xe2), so dividing total pool bytes by bytes-per-token
// overstates real single-request capacity.  This header is GPU-free so unit tests and host schedulers
// share the exact chunk accounting.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// One reserved KV range: bytes(tokens) = ceil(tokens / group_tokens) * group_bytes.
struct KvRangeShape {
    uint64_t group_tokens = 1;
    uint64_t group_bytes = 0;
};

inline uint64_t kv_range_bytes(const KvRangeShape& r, uint64_t tokens) noexcept {
    if (tokens == 0 || r.group_bytes == 0) return 0;
    const uint64_t g = r.group_tokens ? r.group_tokens : 1;
    return ((tokens + g - 1) / g) * r.group_bytes;
}

inline uint64_t kv_chunks_for_bytes(uint64_t bytes, uint64_t chunk_bytes) noexcept {
    if (bytes == 0 || chunk_bytes == 0) return 0;
    return (bytes + chunk_bytes - 1) / chunk_bytes;
}

/// Geometry of one QSA/attention serving slot for chunk-exact admission.
struct KvSlotGeometry {
    int qsa_layers = 0;
    uint64_t page_tokens = 1;
    uint64_t kv_page_bytes = 0;
    bool scaled = false;
    uint64_t kv_scale_page_bytes = 0;
    uint64_t idx_group_tokens = 1;
    uint64_t idx_group_bytes = 0;
    bool mtp = false;
    uint64_t mtp_page_bytes = 0;
    uint64_t mtp_scale_page_bytes = 0;
};

inline std::vector<KvRangeShape> kv_slot_ranges(const KvSlotGeometry& g) {
    std::vector<KvRangeShape> out;
    const auto add_layer = [&](uint64_t page_b, uint64_t scale_b, bool with_idx) {
        out.push_back({g.page_tokens, page_b});   // K
        out.push_back({g.page_tokens, page_b});   // V
        if (with_idx && g.idx_group_bytes > 0) out.push_back({g.idx_group_tokens, g.idx_group_bytes});
        if (g.scaled && scale_b > 0) {
            out.push_back({g.page_tokens, scale_b});
            out.push_back({g.page_tokens, scale_b});
        }
    };
    for (int l = 0; l < g.qsa_layers; ++l) add_layer(g.kv_page_bytes, g.kv_scale_page_bytes, true);
    if (g.mtp && g.mtp_page_bytes > 0) add_layer(g.mtp_page_bytes, g.mtp_scale_page_bytes, false);
    return out;
}

/// Lifetime chunk commit of one slot grown to `tokens`. `mapped` holds current per-range mapped chunks (empty: fresh).
inline uint64_t kv_slot_commit_chunks(const std::vector<KvRangeShape>& ranges, const std::vector<uint64_t>& mapped,
                                      uint64_t tokens, uint64_t chunk_bytes) noexcept {
    if (chunk_bytes == 0) return 0;
    uint64_t total = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const uint64_t want = tokens ? kv_chunks_for_bytes(kv_range_bytes(ranges[i], tokens), chunk_bytes) : 0;
        const uint64_t cur = i < mapped.size() ? mapped[i] : 0;
        total += std::max(want, cur);
    }
    return total;
}

/// Largest token count in [0, max_tokens] whose fresh slot fits `max_chunks`.
inline uint64_t kv_max_tokens_alone(const std::vector<KvRangeShape>& ranges, uint64_t chunk_bytes, uint64_t max_chunks,
                                    uint64_t max_tokens) noexcept {
    if (ranges.empty() || chunk_bytes == 0) return max_tokens;
    const std::vector<uint64_t> none;
    uint64_t lo = 0, hi = max_tokens;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1) / 2;
        if (kv_slot_commit_chunks(ranges, none, mid, chunk_bytes) <= max_chunks) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

enum class KvAdmit : int { Fits = 0, Wait = 1, Never = 2 };

struct KvAdmitVerdict {
    KvAdmit kind = KvAdmit::Fits;
    uint64_t need_chunks = 0;
    uint64_t committed_chunks = 0;
    uint64_t max_chunks = 0;

    uint64_t available_chunks() const noexcept {
        return max_chunks > committed_chunks ? max_chunks - committed_chunks : 0;
    }
};

inline KvAdmitVerdict kv_admit(uint64_t committed_chunks, uint64_t need_chunks, uint64_t max_chunks) noexcept {
    KvAdmitVerdict v{KvAdmit::Fits, need_chunks, committed_chunks, max_chunks};
    if (need_chunks > max_chunks) v.kind = KvAdmit::Never;
    else if (committed_chunks > max_chunks - need_chunks) v.kind = KvAdmit::Wait;
    return v;
}

inline KvAdmitVerdict kv_admit_worse(const KvAdmitVerdict& a, const KvAdmitVerdict& b) noexcept {
    if (a.kind != b.kind) return static_cast<int>(a.kind) > static_cast<int>(b.kind) ? a : b;
    const int64_t ha = static_cast<int64_t>(a.available_chunks()) - static_cast<int64_t>(a.need_chunks);
    const int64_t hb = static_cast<int64_t>(b.available_chunks()) - static_cast<int64_t>(b.need_chunks);
    return ha <= hb ? a : b;
}

inline std::string kv_admit_message(const KvAdmitVerdict& v, uint64_t request_tokens, uint64_t capacity_tokens,
                                    uint64_t chunk_bytes) {
    const uint64_t mib = chunk_bytes >> 20;
    return "Elastic KV pool: " + std::to_string(request_tokens) + " tokens require " +
           std::to_string(v.need_chunks) + " x " + std::to_string(mib ? mib : 1) + " MiB chunks; " +
           std::to_string(v.available_chunks()) + " of " + std::to_string(v.max_chunks) +
           " chunks are available (max single request: " + std::to_string(capacity_tokens) + " tokens)";
}

}  // namespace strata::core
