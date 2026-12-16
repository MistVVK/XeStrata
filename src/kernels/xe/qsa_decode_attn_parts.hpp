// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_decode_attn_parts.hpp - qsa_decode_attn.cpp's kernels and their launches (run_shape), shared
// by qsa_decode_attn.cpp and qsa_decode_attn_part1..3.cpp: each part instantiates run_shape for its (HD, GS) pairs
// (STRATA_QSA_SHAPES_<n>), so that no one source's compile for every target is the build's longest chain
// (qsa_decode_attn.cpp alone took 1,919 s of a contrib package's 18 targets, 28-thread host, 2026-11-26).  How the
// attention works: qsa_decode_attn.cpp.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/q8_act.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_sink.hpp"
#include "kv_i4r_parts.hpp"
#include "kv_tcq_parts.hpp"
#include "hadamard_device.hpp"
#include "nv_mma.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/probe_cache.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

namespace strata::kernels::qsa_xe {
// The (head_dim, query heads a work-group) pairs run_form and time_form take (with_split's), by part
#define STRATA_QSA_SHAPES_1(X) X(128, 16) X(128, 10) X(128, 8)
#define STRATA_QSA_SHAPES_2(X) X(128, 6) X(128, 4) X(128, 3) X(128, 2) X(128, 1)
#define STRATA_QSA_SHAPES_3(X) X(256, 12) X(256, 8) X(256, 6) X(256, 4) X(256, 3) X(256, 2) X(256, 1)
#define STRATA_QSA_SHAPE_PARAMS                                                                                   \
    const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,                 \
    const QsaShapes& s, float* scratch, float* attn, size_t n_q, long long stride, void* stream, int window, int nc,   \
    int split, int min_chunk, const QsaAttnPoolsRows& row_pools, float* out_m, float* out_l,                          \
    const float* q_full, uint8_t* xq
// run_shape<HD, GS> of the part the pair is in
template <int HD, int GS>
void shape(STRATA_QSA_SHAPE_PARAMS);
#define STRATA_QSA_DECLARE(HD, GS) template <> void shape<HD, GS>(STRATA_QSA_SHAPE_PARAMS);
STRATA_QSA_SHAPES_1(STRATA_QSA_DECLARE)
STRATA_QSA_SHAPES_2(STRATA_QSA_DECLARE)
STRATA_QSA_SHAPES_3(STRATA_QSA_DECLARE)
#undef STRATA_QSA_DECLARE
bool nv_mma_attn_ok(sycl::queue& q);
}  // namespace strata::kernels::qsa_xe

// Internal to each source that includes this (as they were in qsa_decode_attn.cpp alone): the device compiler keeps a
// source's kernels and their helpers its own, and each part instantiates its own pairs.
namespace strata::kernels {
namespace {   // NOLINT(google-build-namespaces,cert-dcl59-cpp,misc-anonymous-namespace-in-header)

constexpr int CHUNK = 64;        // cells per work-group (at most: chunk_of)

// The cells a chunk takes: CHUNK, or for every cell (a dense query, no selection) on a short context fewer, so that its
// cells spread over kShortChunks chunks of `min_chunk` cells or more: one group took a 64-cell chunk's heads in turn,
// 11 us a layer on the RTX 4070 where llama.cpp's took 4.  From kShortChunks * CHUNK cells on, whole chunks: smaller
// ones there cost more in partials than the groups gain (16-cell chunks: PLaMo 3 Translate 0.8B's decode after 12K
// cells 447 -> 429 tok/s on the B70).  The selection's chunks (Qwen3.8-Flash-Next's) stay whole.
constexpr int kShortChunks = 8;
inline int chunk_of(bool dense, int n_ids, int n_slots, int min_chunk) {
    if (!dense || min_chunk >= CHUNK) return CHUNK;
    // (a slot takes one chunk at most where it keeps its partials: n_slots chunks at most)
    const int per = sycl::max((n_ids + kShortChunks - 1) / kShortChunks, (n_ids + n_slots - 1) / n_slots);
    return per < min_chunk ? min_chunk : per > CHUNK ? CHUNK : per;
}
constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += strata_shfl_xor(sg, v, o);
    return v;
}
inline float warp_max(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(v, strata_shfl_xor(sg, v, o));
    return v;
}
template <int SG>
[[maybe_unused]] inline float warp_sum_sg(const sycl::sub_group& sg, float v) {
#pragma unroll
    for (int o = SG / 2; o > 0; o >>= 1) v += strata_shfl_xor(sg, v, o);
    return v;
}
template <int SG>
[[maybe_unused]] inline float warp_max_sg(const sycl::sub_group& sg, float v) {
#pragma unroll
    for (int o = SG / 2; o > 0; o >>= 1) v = sycl::fmax(v, strata_shfl_xor(sg, v, o));
    return v;
}
inline float h2f(uint16_t bits) { return (float) sycl::bit_cast<sycl::half>(bits); }

// The G <= 16 heads' lane sums (`part[G..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5 (upstream fd95405).  Lane l ends holding head head_of_lane(l); lanes l and l^1
// agree.
inline float reduce12(const sycl::sub_group& sg, const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + strata_shfl_xor(sg, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + strata_shfl_xor(sg, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + strata_shfl_xor(sg, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + strata_shfl_xor(sg, hi2 ? r2[0] : r2[1], 2);
    return r1 + strata_shfl_xor(sg, r1, 1);
}
// reduce12 for G <= 4 heads: the same pairing order (xor 16, 8, 4, 2, 1), so the same sums bit for bit, in 6 shuffles
// instead of 16.  Lane l ends holding head head_of_lane4(l); the 8 lanes l & ~7 .. l | 7 agree.
inline float reduce4(const sycl::sub_group& sg, const float (&part)[4], int lane) {
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 16) != 0;
        r2[i] = (hi ? part[i + 2] : part[i]) + strata_shfl_xor(sg, hi ? part[i] : part[i + 2], 16);
    }
    const bool hi8 = (lane & 8) != 0;
    float r = (hi8 ? r2[1] : r2[0]) + strata_shfl_xor(sg, hi8 ? r2[0] : r2[1], 8);
    r += strata_shfl_xor(sg, r, 4);
    r += strata_shfl_xor(sg, r, 2);
    return r + strata_shfl_xor(sg, r, 1);
}
inline int head_of_lane4(int lane) { return ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1); }
template <int SG>
[[maybe_unused]] inline float reduce4_sg(const sycl::sub_group& sg, float p0, float p1, float p2, float p3, int lane) {
    if constexpr (SG == 32) {
        const bool hi16 = (lane & 16) != 0;
        const float r2_0 = (hi16 ? p2 : p0) + strata_shfl_xor(sg, hi16 ? p0 : p2, 16);
        const float r2_1 = (hi16 ? p3 : p1) + strata_shfl_xor(sg, hi16 ? p1 : p3, 16);
        const bool hi8 = (lane & 8) != 0;
        float r = (hi8 ? r2_1 : r2_0) + strata_shfl_xor(sg, hi8 ? r2_0 : r2_1, 8);
        r += strata_shfl_xor(sg, r, 4);
        r += strata_shfl_xor(sg, r, 2);
        return r + strata_shfl_xor(sg, r, 1);
    } else {
        const bool hi8 = (lane & 8) != 0;
        const float r2_0 = (hi8 ? p2 : p0) + strata_shfl_xor(sg, hi8 ? p0 : p2, 8);
        const float r2_1 = (hi8 ? p3 : p1) + strata_shfl_xor(sg, hi8 ? p1 : p3, 8);
        const bool hi4 = (lane & 4) != 0;
        float r = (hi4 ? r2_1 : r2_0) + strata_shfl_xor(sg, hi4 ? r2_0 : r2_1, 4);
        r += strata_shfl_xor(sg, r, 2);
        return r + strata_shfl_xor(sg, r, 1);
    }
}
template <int SG>
[[maybe_unused]] inline int head_of_lane4_sg(int lane) {
    if constexpr (SG == 32) return head_of_lane4(lane);
    else return (lane >> 2) & 3;
}
inline int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The host copy (KV streaming) as attention pools: the same fields, so the loads below read it with the one code
// path. Its page table is unused (the host row is the identity layout, computed where the cell is mapped).
inline QsaAttnPools host_pools(const KvHostPools& h, int i4r_bits = 0) {
    QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q;
    p.k_scale = h.k_scale; p.v_scale = h.v_scale; p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.k_i4r = h.k_i4r; p.v_i4r = h.v_i4r; p.i4r_bits = i4r_bits;
    return p;
}

// One lane's share of q.k from preloaded float4 query slices: the N products summed left to right,
// which for N = 8 is the expression this file wrote out (bit for bit identical).
template <int N>
inline float dotn4(const float* k, sycl::float4 qa, sycl::float4 qb) {
    static_assert(N == 4 || N == 8, "N must be 4 or 8");
    float s = k[0] * qa.x();
    s = s + k[1] * qa.y();
    s = s + k[2] * qa.z();
    s = s + k[3] * qa.w();
    if constexpr (N == 8) {
        s = s + k[4] * qb.x();
        s = s + k[5] * qb.y();
        s = s + k[6] * qb.z();
        s = s + k[7] * qb.w();
    }
    return s;
}

// LOOP: a slot reads more than one chunk (n_slots below the chunks); without it every expression is the one this file
// had before the slots.
// PERCELL: a work-item takes one selected cell and all its head products (percell_pick's choice).
// ROWS: a batch window's rows, each with its own slot's pools.  A template argument, not a test of rows.n in the
// kernel: the pools picked per work-item cost the B70 8 times the kernel's time (69 -> 532 us at 8192 cells) and the
// RTX 4070 some, for every caller.
// Compact per-mode projection of QsaAttnPools for kernel arguments so launch_chunk<ROWS=true> (kQsaRowsMax rows)
// stays well under Intel IGC's 2048-byte kernel argument limit regardless of how many KV formats exist.
struct CompactPools {
    const void* k = nullptr;
    const void* v = nullptr;
    const uint16_t* k_scale = nullptr;
    const uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr;
    const void* hk = nullptr;
    const void* hv = nullptr;
    const uint16_t* hk_scale = nullptr;
    const uint16_t* hv_scale = nullptr;
    const uint8_t* tc_ring = nullptr;
    const uint32_t* tree_mask = nullptr;
    int32_t bits = 0;
    int32_t tc_ring_kv = 0;
    int32_t resident = 0;
    int32_t tree_pos0 = 0;
    int32_t kv_sink_tokens = kKvSinkTokens;
    uint32_t flags = 0;   // bit 0: sparse_host, bit 1: vram_only
};

struct CompactPoolsRows {
    CompactPools p[kQsaRowsMax];
};

template <int KV_MODE>
inline CompactPools pack_compact_pools(const QsaAttnPools& p) {
    CompactPools c;
    if constexpr (KV_MODE == 0) {
        c.k = p.k_pool; c.v = p.v_pool;
        c.hk = p.host.k_pool; c.hv = p.host.v_pool;
    } else if constexpr (KV_MODE == 1) {
        c.k = p.k_q; c.v = p.v_q; c.k_scale = p.k_scale; c.v_scale = p.v_scale;
        c.hk = p.host.k_q; c.hv = p.host.v_q; c.hk_scale = p.host.k_scale; c.hv_scale = p.host.v_scale;
    } else if constexpr (KV_MODE == 2) {
        c.k = p.k_q4; c.v = p.v_q4;
        c.hk = p.host.k_q4; c.hv = p.host.v_q4;
    } else if constexpr (KV_MODE == 3) {
        c.k = p.k_q; c.v = p.v_q4; c.k_scale = p.k_scale;
        c.hk = p.host.k_q; c.hv = p.host.v_q4; c.hk_scale = p.host.k_scale;
    } else if constexpr (KV_MODE == 4) {
        c.k = p.k_tc; c.v = p.v_tc; c.tc_ring = p.tc_ring;
        c.bits = p.tc_bits; c.tc_ring_kv = p.tc_ring_kv;
    } else if constexpr (KV_MODE == 5) {
        c.k = p.k_i4r; c.v = p.v_i4r; c.bits = p.i4r_bits;
        c.hk = p.host.k_i4r; c.hv = p.host.v_i4r;
        // Reuse unused scale pointer slots for optional exact BF16 attention sinks (pos 0..kv_sink_tokens-1).
        c.k_scale = p.k_sink; c.v_scale = p.v_sink;
        c.kv_sink_tokens = p.kv_sink_tokens;
    }
    c.page_table = p.page_table;
    c.tree_mask = p.tree_mask;
    c.resident = p.resident;
    c.tree_pos0 = p.tree_pos0;
    c.flags = (p.sparse_host ? 1u : 0u) | (p.vram_only ? 2u : 0u);
    return c;
}

#if defined(__clang__) || defined(__GNUC__)
#define STRATA_QSA_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define STRATA_QSA_ALWAYS_INLINE __forceinline
#else
#define STRATA_QSA_ALWAYS_INLINE inline
#endif

STRATA_QSA_ALWAYS_INLINE CompactPools pick_compact_pools(const CompactPoolsRows& cr, int z) {
    switch (z) {
        case 0: return cr.p[0];
        case 1: return cr.p[1];
        case 2: return cr.p[2];
        case 3: return cr.p[3];
        case 4: return cr.p[4];
        case 5: return cr.p[5];
        case 6: return cr.p[6];
        default: return cr.p[7];
    }
}

template <int HD, int KV_MODE>
STRATA_QSA_ALWAYS_INLINE float load_v1_compact(const CompactPools& c, bool use_host, long long row, int d,
                                               const float* tab, int ring) {
    if constexpr (KV_MODE == 0) {
        const auto* vp = static_cast<const uint16_t*>(use_host ? c.hv : c.v);
        return h2f(vp[row * HD + d]);
    } else if constexpr (KV_MODE == 1) {
        const auto* vq = static_cast<const int8_t*>(use_host ? c.hv : c.v);
        const uint16_t* vs = use_host ? c.hv_scale : c.v_scale;
        const float sc = h2f(vs[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]);
        return (float) vq[row * HD + d] * sc;
    } else if constexpr (KV_MODE == 5) {
        if (ring >= 0 && c.v_scale != nullptr)
            return sycl::bit_cast<float>(static_cast<uint32_t>(c.v_scale[(long long) ring * HD + d]) << 16);
        const auto* vi = static_cast<const uint8_t*>(use_host ? c.hv : c.v);
        return i4r::value(vi + row * (long long) i4r::row_bytes(HD, c.bits, true), HD, c.bits, d, true);
    } else if constexpr (KV_MODE == 4) {
        if (ring >= 0) {
            const int8_t* codes = tcq::ring_codes(c.tc_ring, ring, HD);
            return (float) codes[d] * h2f(tcq::ring_scales(c.tc_ring, ring, HD, c.tc_ring_kv)[d / 64]);
        }
        const auto* vt = static_cast<const uint8_t*>(c.v);
        return tcq::value(vt + row * (long long) tcq::row_bytes(HD, c.bits), HD, c.bits, d, tab);
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const auto* v4 = static_cast<const uint8_t*>(use_host ? c.hv : c.v);
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(v4 + row * bytes_per_head) + b;
        const float dd = h2f(blk->d);
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int HD, int KV_MODE>
STRATA_QSA_ALWAYS_INLINE void loadn_compact(const CompactPools& c, bool use_host, bool value, long long row, int d0,
                                            float* out, const float* tab, int ring) {
    constexpr int N = HD / WARP;
    if constexpr (KV_MODE == 5) {
        const uint16_t* sp = value ? c.v_scale : c.k_scale;
        if (ring >= 0 && sp != nullptr) {
            const uint16_t* rowp = sp + (long long) ring * HD + d0;
#pragma unroll
            for (int j = 0; j < N; ++j) out[j] = sycl::bit_cast<float>(static_cast<uint32_t>(rowp[j]) << 16);
            return;
        }
        const auto* ptr = static_cast<const uint8_t*>(use_host ? (value ? c.hv : c.hk) : (value ? c.v : c.k));
        i4r::values<N>(ptr + row * (long long) i4r::row_bytes(HD, c.bits, value), HD, c.bits, d0, out, value);
    } else if constexpr (KV_MODE == 4) {
        if (ring >= 0) {
            const int8_t* codes = tcq::ring_codes(c.tc_ring, ring, HD) + d0;
            const float sc = h2f(tcq::ring_scales(c.tc_ring, ring, HD, c.tc_ring_kv)[d0 / 64]);
            for (int j = 0; j < N; ++j) out[j] = (float) codes[j] * sc;
            return;
        }
        const auto* ptr = static_cast<const uint8_t*>(value ? c.v : c.k);
        tcq::values<N>(ptr + row * (long long) tcq::row_bytes(HD, c.bits), HD, c.bits, d0, out, tab);
    } else if constexpr (KV_MODE == 3) {
        if (value) loadn_compact<HD, 2>(c, use_host, true, row, d0, out, tab, ring);
        else loadn_compact<HD, 1>(c, use_host, false, row, d0, out, tab, ring);
    } else if constexpr (KV_MODE == 0) {
        const auto* base = static_cast<const uint16_t*>(use_host ? (value ? c.hv : c.hk) : (value ? c.v : c.k)) +
                           row * HD + d0;
        if constexpr (N == 8) {
            const auto v = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(base);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto h2 = sycl::bit_cast<sycl::vec<sycl::half, 2>>(v[j]);
                out[(size_t) j * 2] = (float) h2[0];
                out[(size_t) j * 2 + 1] = (float) h2[1];
            }
        } else if constexpr (N == 4) {
            const auto v = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(base);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto h2 = sycl::bit_cast<sycl::vec<sycl::half, 2>>(v[j]);
                out[(size_t) j * 2] = (float) h2[0];
                out[(size_t) j * 2 + 1] = (float) h2[1];
            }
        } else {
            for (int j = 0; j < N; ++j) out[j] = h2f(base[j]);
        }
    } else if constexpr (KV_MODE == 1) {
        const auto* codes = static_cast<const int8_t*>(use_host ? (value ? c.hv : c.hk) : (value ? c.v : c.k)) +
                            row * HD + d0;
        const uint16_t* scales = use_host ? (value ? c.hv_scale : c.hk_scale) : (value ? c.v_scale : c.k_scale);
        const float sc = h2f(scales[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP]);
        if constexpr (N == 8) {
            const auto v = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(codes);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t w = v[j];
                out[4 * j + 0] = (float) (int8_t) (w & 0xFFu) * sc;
                out[4 * j + 1] = (float) (int8_t) ((w >> 8) & 0xFFu) * sc;
                out[4 * j + 2] = (float) (int8_t) ((w >> 16) & 0xFFu) * sc;
                out[4 * j + 3] = (float) (int8_t) ((w >> 24) & 0xFFu) * sc;
            }
        } else if constexpr (N == 4) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(codes);
            out[0] = (float) (int8_t) (w & 0xFFu) * sc;
            out[1] = (float) (int8_t) ((w >> 8) & 0xFFu) * sc;
            out[2] = (float) (int8_t) ((w >> 16) & 0xFFu) * sc;
            out[3] = (float) (int8_t) ((w >> 24) & 0xFFu) * sc;
        } else {
            for (int j = 0; j < N; ++j) out[j] = (float) codes[j] * sc;
        }
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d0 / QK4_0;
        const int rem = d0 % QK4_0;
        const auto* ptr = static_cast<const uint8_t*>(use_host ? (value ? c.hv : c.hk) : (value ? c.v : c.k));
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(ptr + row * bytes_per_head) + b;
        const float d = h2f(blk->d);
        const uint8_t* bytes = blk->qs + (rem & 15);
        if (rem < 16) {
            for (int k = 0; k < N; ++k) out[k] = (float) ((int) (bytes[k] & 0x0F) - 8) * d;
        } else {
            for (int k = 0; k < N; ++k) out[k] = (float) ((int) (bytes[k] >> 4) - 8) * d;
        }
    }
}

inline bool compact_host_present(const CompactPools& c) {
    return c.hk != nullptr || c.hv != nullptr;
}

template <int HD, int G, int KV_MODE, bool LOOP, int NC, bool PERCELL, bool ROWS>
sycl::event launch_chunk(sycl::queue& queue, const float* q_all, const QsaAttnPools pools, const int32_t* ids_all,
                         const int32_t* step_all, int n_kv_heads, int page_size, float scale, float* part_acc_all,
                         float* part_m_all, float* part_l_all, int n_slots, size_t n_q, int cap,
                         long long scratch_stride, int window, int kv_div, int min_chunk,
                         const QsaAttnPoolsRows rows) {
    static_assert(G >= 1 && G <= 16, "reduce12 sums at most 16 heads");
    static_assert(HD % 128 == 0 && HD <= 256, "a lane holds HD/32 dimensions inside one Q4_0 half");
    constexpr int THREADS = HD;           // one work-item per dimension in the value loop
    constexpr int WARPS = THREADS / WARP;
    constexpr int N = HD / WARP;          // dimensions a lane holds in the score loop
    constexpr int GP = (G + 3) / 4 * 4;   // a cell's weights padded to whole float4s
    // ids_all null: every cell, slot c of the chunk is cell c0 + c, and the count is the cache's (step[kStepNKv])
    const bool dense = ids_all == nullptr;
    const auto c_arg = [&]() {
        if constexpr (ROWS) {
            CompactPoolsRows cr;
            const int lim = rows.n < kQsaRowsMax ? rows.n : kQsaRowsMax;
            for (int i = 0; i < lim; ++i) cr.p[i] = pack_compact_pools<KV_MODE>(rows.p[i]);
            return cr;
        } else {
            return pack_compact_pools<KV_MODE>(pools);
        }
    }();
    return queue.submit([&](sycl::handler& hd) {
        constexpr int HD4 = HD / 4;
        // this KV head's query heads as float4s (XOR-swizzled for N==8 so 8-lane quarter-warps hit distinct banks)
        sycl::local_accessor<sycl::float4, 1> sq4(sycl::range<1>(G * HD4), hd);
        sycl::local_accessor<float, 1> stab(sycl::range<1>(KV_MODE == 4 ? 256 : 1), hd);   // the trellis codebook
        // scores (written by the score phase) then probabilities in place (written by softmax), cell-major float4s;
        // folding sp into spt keeps HD=256 G=12 SLM under 16 KiB (3 WGs/SM on 48 KiB SM, 4 WGs/CU on 64 KiB CU)
        sycl::local_accessor<sycl::float4, 1> spt(sycl::range<1>(CHUNK * GP / 4), hd);
        sycl::local_accessor<long long, 1> srow(sycl::range<1>(CHUNK), hd);     // pool row of each cell
        // KV_MODE 4, deferred coding: each cell's K row in the ring (a cell not coded yet), else -1
        sycl::local_accessor<int, 1> sring(sycl::range<1>((KV_MODE == 4 || KV_MODE == 5) ? CHUNK : 1), hd);
        sycl::local_accessor<uint8_t, 1> shost(sycl::range<1>(CHUNK), hd);      // 1: the cell's row is in the host copy
        // LOOP: [0..G) running max, [G..2G) running sum, [2G..3G) rescale alpha (fused into softmax, no extra barrier
        // or per-thread run_m/run_l/acc arrays); !LOOP: [0..G) chunk max, [G..2G) chunk sum
        sycl::local_accessor<float, 1> sml(sycl::range<1>(LOOP ? 3 * G : 2 * G), hd);
        sycl::local_accessor<uint32_t, 1> sv_raw(sycl::range<1>(KV_MODE == 5 ? (size_t) HD : 1), hd);
        hd.parallel_for(sycl::nd_range<3>({n_q, (size_t) n_kv_heads, (size_t) n_slots * THREADS}, {1, 1, THREADS}),
                        [=](sycl::nd_item<3> it) [[sycl::reqd_work_group_size(1, 1, THREADS),
                                                   sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const size_t z = it.get_group(0);
            // batched form: query z, with its own q row, selection, step and scratch; a batch window's row reads
            // its own slot's CompactPools via static switch so IGC never spills 200+ B QsaAttnPools to private memory
            const CompactPools cp = [&]() -> CompactPools {
                if constexpr (ROWS) return pick_compact_pools(c_arg, (int) z);
                else return c_arg;
            }();
            const bool sparse_host = (cp.flags & 1u) != 0u;
            const bool vram_only = (cp.flags & 2u) != 0u;
            const bool has_host = (dense || sparse_host) && compact_host_present(cp);
            const float* q = q_all + z * (size_t) (n_kv_heads * G) * HD;
            const int32_t* ids = dense ? nullptr : ids_all + z * (size_t) cap;
            const int32_t* step = step_all + z * kStepCount;
            float* part_acc = part_acc_all + z * (size_t) scratch_stride;
            float* part_m = part_m_all + z * (size_t) scratch_stride;
            float* part_l = part_l_all + z * (size_t) scratch_stride;
            const int n_all = dense ? step[kStepNKv] : step[kStepWidth];
            const int lo = dense && window > 0 ? sycl::max(0, n_all - window) : 0;   // a window's first cell
            const int n_ids = n_all - lo;
            // kvh: the group's query heads (G of them); kv_div groups share a KV head (the query heads split
            // across work-groups, each reading the KV head's cells: kv_div 1, one group a KV head)
            const int first = (int) it.get_group(2), kvh = (int) it.get_group(1), kv_real = kvh / kv_div;
            const int n_kv_real = n_kv_heads / kv_div;
            const int t = (int) it.get_local_id(2);
            const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
            const int slot = kvh * n_slots + first;
            const int csz = chunk_of(dense, n_ids, n_slots, min_chunk);
            if (first * csz >= n_ids) {                           // uniform across the group
                if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
                return;
            }
            const sycl::float4* q4 = reinterpret_cast<const sycl::float4*>(q + (size_t) (kvh * G) * HD);
            for (int i = t; i < G * HD4; i += THREADS) {
                const int d4 = i & (HD4 - 1);
                const int swz = (N == 8) ? (d4 ^ ((d4 >> 3) & 1)) : d4;
                sq4[(i - d4) + swz] = q4[i];
            }
            // the codebook's values over 256 (a code's value is it times the row's scale): a value read from local
            // memory, not a gather from the constant table, in the loops below (the barrier after srow orders it)
            if constexpr (KV_MODE == 4)
                for (int i = t; i < 256; i += THREADS) stab[i] = (float) tcq::code_of(cp.bits, i) * (1.0f / 256.0f);
            const float* tab = KV_MODE == 4 ? &stab[0] : nullptr;
            // the cells below `coded` are trellis-coded, the rest still in the ring (kv_tcq.hpp); V's rows follow K's
            const int coded =
                KV_MODE == 4 && cp.tc_ring != nullptr ? tcq::ring_coded(cp.tc_ring, HD, cp.tc_ring_kv) : 1 << 30;
            const int v_ring = KV_MODE == 4 ? kTcqRing * cp.tc_ring_kv : 0;
            const auto ring_of = [&](int c) -> int {
                if constexpr (KV_MODE == 4 || KV_MODE == 5) return sring[c];
                else return -1;
            };
            // chunks first, first + n_slots, ... in turn, each folded into the running max, sum and values (online
            // softmax); with one chunk a slot (n_slots the chunks) these are the chunk's own, as before
            float run_acc[LOOP ? GP : 1];
            if constexpr (LOOP) {
#pragma unroll
                for (int h = 0; h < GP; ++h) run_acc[h] = 0.0f;
                if (t < G) { sml[t] = -FLT_MAX; sml[G + t] = 0.0f; sml[2 * G + t] = 0.0f; }
            }
            float* pt = reinterpret_cast<float*>(&spt[0]);
            for (int chunk = first; chunk * csz < n_ids; chunk += n_slots) {
                const int c0 = chunk * csz;
                const int n_here = sycl::min(csz, n_ids - c0);
                if (t < CHUNK) {
                    long long r = -1;
                    int rr = -1;
                    uint8_t host = 0;
                    if (t < n_here) {
                        const int cell = dense ? lo + c0 + t : ids[c0 + t];
                        bool tree_ok = true;
                        if (cp.tree_mask != nullptr) {
                            const int32_t tpos0 = cp.tree_pos0 >= 0
                                                      ? cp.tree_pos0
                                                      : static_cast<int32_t>(cp.tree_mask[kWindowMaxT]);
                            tree_ok = cell < tpos0 ||
                                      (cell - tpos0 < 32 && ((cp.tree_mask[z] >> (unsigned) (cell - tpos0)) & 1u) != 0u);
                        }
                        if (!tree_ok) {
                            // non-ancestor tree sibling: keep r = -1 so its score is -FLT_MAX and weight is 0
                        } else if (has_host && cell < step[kStepNKv] - cp.resident) {
                            if (!vram_only) {
                                // the host copy, identity layout: block cell / page_size, its own KV head's run
                                r = ((long long) (cell / page_size) * n_kv_real + kv_real) * page_size + (cell % page_size);
                                host = 1;
                            }
                        } else {
                            const long long page = (long long) cp.page_table[cell / page_size];
                            // a block the KV streaming could not make resident keeps page -1; its cells are masked (score
                            // -FLT_MAX, weight 0) instead of being read from before the pool (upstream f3925cf)
                            if (page >= 0) r = (page * n_kv_real + kv_real) * page_size + (cell % page_size);
                        }
                        if constexpr (KV_MODE == 4) {
                            if (!host && cell >= coded) rr = tcq::ring_row(0, cell % kTcqRing, kv_real, cp.tc_ring_kv);
                        } else if constexpr (KV_MODE == 5) {
                            if (r >= 0 && kv_is_sink_pos(cell, cp.kv_sink_tokens) && cp.k_scale != nullptr &&
                                cp.v_scale != nullptr)
                                rr = cell * n_kv_real + kv_real;
                        }
                    }
                    srow[t] = r;
                    if constexpr (KV_MODE == 4 || KV_MODE == 5) sring[t] = rr;
                    shost[t] = host;
                }
                sycl::group_barrier(grp);
                if constexpr (PERCELL) {
                    // A work-item takes one selected cell and all its head products.  This trades the subgroup
                    // butterflies for a serial dot and changes the FP32 addition order.
                    if (t < CHUNK) {
                        float sums[G] = {};
                        if (t < n_here && srow[t] >= 0) {
                            const bool use_h = has_host && shost[t];
                            if constexpr (KV_MODE != 4 && G <= 4) {
#pragma clang loop unroll(disable)
                                for (int d = 0; d < HD; d += N) {
                                    float key[N];
                                    loadn_compact<HD, KV_MODE>(cp, use_h, false, srow[t], d, key, tab, ring_of(t));
                                    const int d4 = d >> 2;
                                    const int qflip = (N == 8) ? ((d4 >> 3) & 1) : 0;
                                    for (int h = 0; h < G; ++h) {
                                        const sycl::float4 qa = sq4[(size_t) h * HD4 + (d4 ^ qflip)];
                                        const sycl::float4 qb =
                                            (N == 8) ? sq4[(size_t) h * HD4 + ((d4 + 1) ^ qflip)] : sycl::float4(0.0f);
                                        sums[h] += dotn4<N>(key, qa, qb);
                                    }
                                }
                            } else {
                                for (int d = 0; d < HD; d += N) {
                                    float key[N];
                                    loadn_compact<HD, KV_MODE>(cp, use_h, false, srow[t], d, key, tab, ring_of(t));
                                    const int d4 = d >> 2;
                                    const int qflip = (N == 8) ? ((d4 >> 3) & 1) : 0;
                                    for (int h = 0; h < G; ++h) {
                                        const sycl::float4 qa = sq4[(size_t) h * HD4 + (d4 ^ qflip)];
                                        const sycl::float4 qb =
                                            (N == 8) ? sq4[(size_t) h * HD4 + ((d4 + 1) ^ qflip)] : sycl::float4(0.0f);
                                        sums[h] += dotn4<N>(key, qa, qb);
                                    }
                                }
                            }
                        }
                        for (int h = 0; h < G; ++h)
                            pt[(size_t) t * GP + h] = t < n_here && srow[t] >= 0 ? sums[h] * scale : -FLT_MAX;
                    }
                } else {
                // scores: each sub-group takes cells warp, warp+WARPS, ...; each lane holds N of the HD dimensions.
                // NC cells per step (warp + WARPS * (i + j)): a lane's q slice comes out of local memory once for all
                // of them (upstream fd95405); every dot product is the same expression as for a single cell, so the
                // scores are unchanged.  NC is the GPU's own (form_of, timed by qsa_dense_attn_tune).
                const int hd_lane = head_of_lane(lane);
                const int d4 = lane * (N / 4);
                const int qflip = (N == 8) ? ((d4 >> 3) & 1) : 0;
                const int d4_0 = d4 ^ qflip;
                const int d4_1 = (d4 + 1) ^ qflip;
                for (int i = 0; i < (n_here + WARPS - 1) / WARPS; i += NC) {
                    int cc[NC];
                    bool all_ok = true;
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        cc[j] = warp + WARPS * (i + j);
                        all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
                    }
                    if (all_ok) {
                        float kk[NC][N];
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            loadn_compact<HD, KV_MODE>(cp, has_host && shost[cc[j]], false, srow[cc[j]], lane * N,
                                                       kk[j], tab, ring_of(cc[j]));
                        if constexpr (G > 4 && (NC >= 4 || (LOOP && HD >= 256))) {
                            // Reduce 4 heads at a time via reduce4 (identical xor 16,8,4,2,1 pairing order to reduce12,
                            // bit for bit) so pp holds 4*NC partials instead of 16*NC across the head loop.
#pragma clang loop unroll(disable)
                            for (int h0 = 0; h0 < G; h0 += 4) {
                                float pp[NC][4];
    #pragma unroll
                                for (int dh = 0; dh < 4; ++dh) {
                                    const int h = h0 + dh;
                                    if (h < G) {
                                        const sycl::float4 qa = sq4[(size_t) h * HD4 + d4_0];
                                        const sycl::float4 qb =
                                            (N == 8) ? sq4[(size_t) h * HD4 + d4_1] : sycl::float4(0.0f);
    #pragma unroll
                                        for (int j = 0; j < NC; ++j) pp[j][dh] = dotn4<N>(kk[j], qa, qb);
                                    } else {
    #pragma unroll
                                        for (int j = 0; j < NC; ++j) pp[j][dh] = 0.0f;
                                    }
                                }
                                const int h_out = h0 + head_of_lane4(lane);
    #pragma unroll
                                for (int j = 0; j < NC; ++j) {
                                    const float sj = reduce4(sg, pp[j], lane);
                                    if ((lane & 7) == 0 && h_out < G)
                                        pt[(size_t) cc[j] * GP + h_out] = sj * scale;
                                }
                            }
                        } else {
                            constexpr int HP = G <= 4 ? 4 : 16;   // the heads reduce4 or reduce12 sums
                            float pp[NC][HP];
    #pragma unroll
                            for (int h = 0; h < G; ++h) {
                                const sycl::float4 qa = sq4[(size_t) h * HD4 + d4_0];
                                const sycl::float4 qb =
                                    (N == 8) ? sq4[(size_t) h * HD4 + d4_1] : sycl::float4(0.0f);
    #pragma unroll
                                for (int j = 0; j < NC; ++j) pp[j][h] = dotn4<N>(kk[j], qa, qb);
                            }
    #pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                for (int h = G; h < HP; ++h) pp[j][h] = 0.0f;
                                if constexpr (G <= 4) {
                                    const float sj = reduce4(sg, pp[j], lane);
                                    if ((lane & 7) == 0 && head_of_lane4(lane) < G)
                                        pt[(size_t) cc[j] * GP + head_of_lane4(lane)] = sj * scale;
                                } else {
                                    const float sj = reduce12(sg, pp[j], lane);
                                    if ((lane & 1) == 0 && hd_lane < G) pt[(size_t) cc[j] * GP + hd_lane] = sj * scale;
                                }
                            }
                        }
                    } else {
                        // a masked or out-of-range cell in the step: one cell at a time
                        for (int j = 0; j < NC; ++j) {
                            const int c = cc[j];
                            if (c >= n_here || srow[c] < 0) {
                                if (c < n_here && lane < G) pt[(size_t) c * GP + lane] = -FLT_MAX;
                                continue;
                            }
                            float kn[N];
                            loadn_compact<HD, KV_MODE>(cp, has_host && shost[c], false, srow[c], lane * N, kn, tab,
                                                       ring_of(c));
                            constexpr int HP = G <= 4 ? 4 : 16;
                            float part[HP];
                            for (int h = 0; h < G; ++h) {
                                const sycl::float4 qa = sq4[(size_t) h * HD4 + d4_0];
                                const sycl::float4 qb =
                                    (N == 8) ? sq4[(size_t) h * HD4 + d4_1] : sycl::float4(0.0f);
                                part[h] = dotn4<N>(kn, qa, qb);
                            }
                            for (int h = G; h < HP; ++h) part[h] = 0.0f;
                            if constexpr (G <= 4) {
                                const float sc = reduce4(sg, part, lane);
                                if ((lane & 7) == 0 && head_of_lane4(lane) < G)
                                    pt[(size_t) c * GP + head_of_lane4(lane)] = sc * scale;
                            } else {
                                const float sc = reduce12(sg, part, lane);
                                if ((lane & 1) == 0 && hd_lane < G) pt[(size_t) c * GP + hd_lane] = sc * scale;
                            }
                        }
                    }
                }
                }
                sycl::group_barrier(grp);
                // per-head chunk max and exp-sum in place in spt: sub-group w handles heads w, w+WARPS, ...
                for (int h = warp; h < G; h += WARPS) {
                    constexpr int PER = CHUNK / WARP;   // the cells a lane takes
                    float sv[PER];
                    float mx = -FLT_MAX;
    #pragma unroll
                    for (int k = 0; k < PER; ++k) {   // the cells past n_here hold no score of this chunk
                        const int c = lane + WARP * k;
                        sv[k] = (c < n_here) ? pt[(size_t) c * GP + h] : -FLT_MAX;
                        mx = sycl::fmax(mx, sv[k]);
                    }
                    const float m = warp_max(sg, mx);
                    if constexpr (LOOP) {
                        const float rm = sml[h];
                        const float m2 = sycl::fmax(rm, m);
                        const float alpha =
                            (rm == -FLT_MAX || m2 == -FLT_MAX) ? 0.0f : sycl::native::exp(rm - m2);
                        float sum = 0.0f;
    #pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + WARP * k;
                            const float e = (c < n_here && srow[c] >= 0 && m != -FLT_MAX)
                                                ? sycl::native::exp(sv[k] - m2)
                                                : 0.0f;
                            pt[(size_t) c * GP + h] = e;
                            sum += e;
                        }
                        const float l_scaled = warp_sum(sg, sum);
                        if (lane == 0) {
                            sml[h] = m2;
                            sml[G + h] = sml[G + h] * alpha + l_scaled;
                            sml[2 * G + h] = alpha;
                        }
                    } else {
                        float sum = 0.0f;
    #pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + WARP * k;
                            const float e = (c < n_here && srow[c] >= 0 && m != -FLT_MAX)
                                                ? sycl::native::exp(sv[k] - m)
                                                : 0.0f;
                            pt[(size_t) c * GP + h] = e;
                            sum += e;
                        }
                        const float l = warp_sum(sg, sum);
                        if (lane == 0) { sml[h] = m; sml[G + h] = l; }
                    }
                }
                sycl::group_barrier(grp);
                // values: work-item t owns dimension t for all G heads.  LOOP folds directly into run_acc after
                // rescaling by alpha (no second acc[GP] array, no extra barrier).
                float acc_single[LOOP ? 1 : GP];
                if constexpr (LOOP) {
    #pragma unroll
                    for (int h = 0; h < G; ++h) run_acc[h] *= sml[2 * G + h];
                } else {
    #pragma unroll
                    for (int h = 0; h < GP; ++h) acc_single[h] = 0.0f;
                }
                // one cell's weights (GP/4 float4 loads from local memory) into the accumulators; the cells are folded
                // in ascending order, so the sums are the plain loop's, bit for bit (upstream fd95405).  The padding
                // slots past G accumulate whatever local memory holds and are never stored.
                const auto fold = [&](int c, float v) {
                    float* dst = [&]() {
                        if constexpr (LOOP) return run_acc;
                        else return acc_single;
                    }();
    #pragma unroll
                    for (int g4 = 0; g4 < GP / 4; ++g4) {
                        const sycl::float4 w = spt[(size_t) c * (GP / 4) + g4];
                        const size_t h4 = (size_t) g4 * 4;
                        dst[h4] = sycl::fma(w.x(), v, dst[h4]);
                        dst[h4 + 1] = sycl::fma(w.y(), v, dst[h4 + 1]);
                        dst[h4 + 2] = sycl::fma(w.z(), v, dst[h4 + 2]);
                        dst[h4 + 3] = sycl::fma(w.w(), v, dst[h4 + 3]);
                    }
                };
                int c = 0;
                // four cells at a time with their V loads issued together; a group holding a masked cell (page -1,
                // rare) leaves this loop and the one below finishes the chunk
                for (; c + 4 <= n_here; c += 4) {
                    const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                    if ((r0 | r1 | r2 | r3) < 0) break;
                    float v0, v1, v2, v3;
                    if constexpr (KV_MODE == 5) {
                        constexpr int kRowWordsCap = HD / 4;
                        const int rb = i4r::row_bytes(HD, cp.bits, true);
                        const int rw = rb >> 2;
                        const int ci = t / kRowWordsCap;
                        const int wi = t - ci * kRowWordsCap;
                        if (wi < rw) {
                            const long long r_ci = srow[c + ci];
                            const uint8_t* vp =
                                (has_host && shost[c + ci] ? static_cast<const uint8_t*>(cp.hv)
                                                           : static_cast<const uint8_t*>(cp.v)) +
                                r_ci * (long long) rb;
                            sv_raw[t] = reinterpret_cast<const uint32_t*>(vp)[wi];
                        }
                        sycl::group_barrier(grp);
                        const uint8_t* sb = reinterpret_cast<const uint8_t*>(&sv_raw[0]);
                        constexpr ptrdiff_t kRowCapBytes = static_cast<ptrdiff_t>(kRowWordsCap) * 4;
                        v0 = i4r::value(sb + 0 * kRowCapBytes, HD, cp.bits, t, true);
                        v1 = i4r::value(sb + 1 * kRowCapBytes, HD, cp.bits, t, true);
                        v2 = i4r::value(sb + 2 * kRowCapBytes, HD, cp.bits, t, true);
                        v3 = i4r::value(sb + 3 * kRowCapBytes, HD, cp.bits, t, true);
                        sycl::group_barrier(grp);
                    } else {
                        const auto vr = [&](int k) { const int g = ring_of(c + k); return g >= 0 ? g + v_ring : -1; };
                        v0 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c], r0, t, tab, vr(0));
                        v1 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 1], r1, t, tab, vr(1));
                        v2 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 2], r2, t, tab, vr(2));
                        v3 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 3], r3, t, tab, vr(3));
                    }
                    fold(c, v0);
                    fold(c + 1, v1);
                    fold(c + 2, v2);
                    fold(c + 3, v3);
                }
                for (; c < n_here; ++c) {
                    if (srow[c] < 0) continue;   // masked above, weight 0
                    const int g = ring_of(c);
                    fold(c, load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c], srow[c], t, tab,
                                                         g >= 0 ? g + v_ring : -1));
                }
                if constexpr (!LOOP) {   // the chunk's own partials
                    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc_single[h];
                    if (t < G) { part_m[slot * G + t] = sml[t]; part_l[slot * G + t] = sml[G + t]; }
                    break;
                }
                sycl::group_barrier(grp);   // the next chunk writes srow and spt
            }
            if constexpr (LOOP) {
                for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = run_acc[h];
                if (t < G) { part_m[slot * G + t] = sml[t]; part_l[slot * G + t] = sml[G + t]; }
            }
        });
    });
}

// Multi-query dense/SWA decode chunk kernel (ids == nullptr, !ROWS, window >= 0): one work-group processes up to QB
// consecutive queries for one KV head and one chunk-slot, reading each K and V cell ONCE from DRAM (or host copy for
// streamed KV) for all QB queries (cutting 32K/64K speculative-verify KV bandwidth by up to 8-16x across all 3 GPUs).
// All run_acc accesses use compile-time constant indices so the accumulators stay in registers (no local-memory spills)
// while spt keeps scores/weights in cell-major float4 layout (12 KiB SLM for G=6, QB=8 -> 3+ WGs/SM).
template <int HD, int G, int KV_MODE>
sycl::event launch_chunk_mq(sycl::queue& queue, const float* q_all, const QsaAttnPools pools, const int32_t* step_all,
                            int n_kv_heads, int page_size, float scale, float* part_acc_all, float* part_m_all,
                            float* part_l_all, int n_slots, size_t n_q, long long scratch_stride, int window = 0) {
    static_assert(G >= 1 && G <= 16, "reduce4 handles up to 16 heads");
    static_assert(HD % 128 == 0 && HD <= 256, "a lane holds HD/32 dimensions inside one Q4_0 half");
    constexpr int THREADS = HD;
    constexpr int WARPS = THREADS / WARP;
    constexpr int N = HD / WARP;
    constexpr int QB = (G <= 4) ? 8 : (G <= 6) ? 4 : 2;
    constexpr int QH = QB * G;
    constexpr int QHP = (QH + 3) / 4 * 4;
    constexpr int KTILE = (HD == 256) ? 8 : 16;   // 8 KiB SLM K-tile: cuts Q global loads 8-16x
    const CompactPools cp = pack_compact_pools<KV_MODE>(pools);
    const size_t n_q_blocks = (n_q + (size_t) QB - 1) / (size_t) QB;
    return queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> stab(sycl::range<1>(KV_MODE == 4 ? 256 : 1), hd);
        sycl::local_accessor<sycl::float4, 1> spt(sycl::range<1>((size_t) CHUNK * (QHP / 4)), hd);
        sycl::local_accessor<float, 1> sk(sycl::range<1>((size_t) KTILE * HD), hd);
        sycl::local_accessor<long long, 1> srow(sycl::range<1>(CHUNK), hd);
        sycl::local_accessor<int, 1> sring(sycl::range<1>((KV_MODE == 4 || KV_MODE == 5) ? CHUNK : 1), hd);
        sycl::local_accessor<int, 1> shost(sycl::range<1>(CHUNK), hd);
        sycl::local_accessor<int, 1> snall(sycl::range<1>(QB), hd);
        sycl::local_accessor<float, 1> srm(sycl::range<1>(QH), hd);
        sycl::local_accessor<float, 1> srl(sycl::range<1>(QH), hd);
        sycl::local_accessor<sycl::float4, 1> salpha4(sycl::range<1>(QHP / 4), hd);
        hd.parallel_for(
            sycl::nd_range<3>({n_q_blocks, (size_t) n_kv_heads, (size_t) n_slots * THREADS}, {1, 1, THREADS}),
            [=](sycl::nd_item<3> it) [[sycl::reqd_work_group_size(1, 1, THREADS), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const bool has_host = compact_host_present(cp);
                const bool vram_only = (cp.flags & 2u) != 0u;
                float* sp_f = reinterpret_cast<float*>(&spt[0]);
                float* salpha = reinterpret_cast<float*>(&salpha4[0]);
                const size_t z0 = it.get_group(0) * (size_t) QB;
                const int q_here = (int) sycl::min((size_t) QB, n_q - z0);
                const int kvh = (int) it.get_group(1);
                const int first = (int) it.get_group(2);
                const int t = (int) it.get_local_id(2);
                const int lane = (int) sg.get_local_linear_id(), warp = (int) sg.get_group_linear_id();
                const int slot = kvh * n_slots + first;
                if (t < QB) snall[t] = t < q_here ? step_all[(z0 + (size_t) t) * kStepCount + kStepNKv] : 0;
                if constexpr (KV_MODE == 4)
                    for (int i = t; i < 256; i += THREADS)
                        stab[i] = (float) tcq::code_of(cp.bits, i) * (1.0f / 256.0f);
                if (t < QH) { srm[t] = -FLT_MAX; srl[t] = 0.0f; }
                if (t < QHP) salpha[t] = 0.0f;
                sycl::group_barrier(grp);
                int max_all = 0;
                int min_lo_raw = 0x7fffffff;
                for (int qb = 0; qb < q_here; ++qb) {
                    max_all = sycl::max(max_all, snall[qb]);
                    if (window > 0) min_lo_raw = sycl::min(min_lo_raw, sycl::max(0, snall[qb] - window));
                }
                const int min_lo = (window > 0 && q_here > 0) ? (min_lo_raw & ~(CHUNK - 1)) : 0;
                if (min_lo + first * CHUNK >= max_all) {
                    if (t < G) {
                        for (int qb = 0; qb < q_here; ++qb) {
                            const size_t z = z0 + (size_t) qb;
                            part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + t] = -FLT_MAX;
                            part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + t] = 0.0f;
                        }
                    }
                    return;
                }
                const float* tab = KV_MODE == 4 ? &stab[0] : nullptr;
                const int coded = KV_MODE == 4 && cp.tc_ring != nullptr
                                      ? tcq::ring_coded(cp.tc_ring, HD, cp.tc_ring_kv)
                                      : 1 << 30;
                const int v_ring = KV_MODE == 4 ? kTcqRing * cp.tc_ring_kv : 0;
                const auto ring_of = [&](int c) -> int {
                    if constexpr (KV_MODE == 4 || KV_MODE == 5) return sring[c];
                    else return -1;
                };
                float run_acc[QHP];
#pragma unroll
                for (int i = 0; i < QHP; ++i) run_acc[i] = 0.0f;
                const size_t q_stride = (size_t) (n_kv_heads * G) * HD;
                const int n_qh = q_here * G;
                for (int chunk = first; min_lo + chunk * CHUNK < max_all; chunk += n_slots) {
                    const int c0 = min_lo + chunk * CHUNK;
                    const int n_here = sycl::min(CHUNK, max_all - c0);
                    if (t < CHUNK) {
                        long long r = -1;
                        int rr = -1;
                        int host = 0;
                        if (t < n_here) {
                            const int cell = c0 + t;
                            if (has_host && cell < max_all - cp.resident) {
                                if (!vram_only) {
                                    r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                                    host = 1;
                                }
                            } else {
                                const long long page = (long long) cp.page_table[cell / page_size];
                                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                            }
                            if constexpr (KV_MODE == 4) {
                                if (!host && cell >= coded) rr = tcq::ring_row(0, cell % kTcqRing, kvh, cp.tc_ring_kv);
                            } else if constexpr (KV_MODE == 5) {
                                if (r >= 0 && kv_is_sink_pos(cell, cp.kv_sink_tokens) && cp.k_scale != nullptr &&
                                    cp.v_scale != nullptr)
                                    rr = cell * n_kv_heads + kvh;
                            }
                        }
                        srow[t] = r;
                        if constexpr (KV_MODE == 4 || KV_MODE == 5) sring[t] = rr;
                        shost[t] = host;
                    }
                    sycl::group_barrier(grp);
                    // Phase 1: cooperatively stage KTILE K cells in lane-coalesced SLM sk (0 bank conflicts), then
                    // score all n_qh query-heads in parallel (loading each query vector once per KTILE cells via float4).
                    for (int c_base = 0; c_base < n_here; c_base += KTILE) {
                        const int k_here = sycl::min(KTILE, n_here - c_base);
                        for (int k = warp; k < k_here; k += WARPS) {
                            const int c = c_base + k;
                            const long long rc = srow[c];
                            if (rc >= 0) {
                                float kn[N];
                                loadn_compact<HD, KV_MODE>(cp, has_host && shost[c], false, rc, lane * N, kn, tab,
                                                           ring_of(c));
#pragma unroll
                                for (int e = 0; e < N; ++e) sk[((size_t) k * N + (size_t) e) * WARP + (size_t) lane] = kn[e];
                            }
                        }
                        sycl::group_barrier(grp);
                        for (int qh = warp; qh < n_qh; qh += WARPS) {
                            const int qb = qh / G;
                            const int h = qh - qb * G;
                            const int q_lim = snall[qb];
                            const int q_lo = window > 0 ? sycl::max(0, q_lim - window) : 0;
                            const float* qz = q_all + (z0 + (size_t) qb) * q_stride + (size_t) (kvh * G + h) * HD +
                                              (size_t) lane * N;
                            float qv[N];
#pragma unroll
                            for (int e4 = 0; e4 < N / 4; ++e4) {
                                const sycl::float4 v4 = reinterpret_cast<const sycl::float4*>(qz)[e4];
                                qv[4 * e4] = v4.x();
                                qv[4 * e4 + 1] = v4.y();
                                qv[4 * e4 + 2] = v4.z();
                                qv[4 * e4 + 3] = v4.w();
                            }
#pragma clang loop unroll(disable)
                            for (int k0 = 0; k0 < k_here; k0 += 4) {
                                float part[4];
#pragma unroll
                                for (int dk = 0; dk < 4; ++dk) {
                                    const int k = k0 + dk;
                                    const int c = c_base + k;
                                    const int cell = c0 + c;
                                    if (k < k_here && srow[c] >= 0 && cell >= q_lo && cell < q_lim) {
                                        float s = sk[((size_t) k * N) * WARP + (size_t) lane] * qv[0];
#pragma unroll
                                        for (int e = 1; e < N; ++e)
                                            s = s + sk[((size_t) k * N + (size_t) e) * WARP + (size_t) lane] * qv[e];
                                        part[dk] = s;
                                    } else {
                                        part[dk] = 0.0f;
                                    }
                                }
                                const float sc = reduce4(sg, part, lane);
                                const int k_out = k0 + head_of_lane4(lane);
                                if ((lane & 7) == 0 && k_out < k_here) {
                                    const int c = c_base + k_out;
                                    const int cell = c0 + c;
                                    sp_f[(size_t) c * QHP + qh] =
                                        (srow[c] >= 0 && cell >= q_lo && cell < q_lim) ? sc * scale : -FLT_MAX;
                                }
                            }
                        }
                        sycl::group_barrier(grp);
                    }
                    // Phase 2: online softmax per (qb, h) in place inside cell-major spt, zeroing padded slots
                    for (int qh = warp; qh < QHP; qh += WARPS) {
                        constexpr int PER = CHUNK / WARP;
                        if (qh >= n_qh) {
#pragma unroll
                            for (int k = 0; k < PER; ++k) sp_f[(size_t) (lane + WARP * k) * QHP + qh] = 0.0f;
                            if (lane == 0) salpha[qh] = 0.0f;
                            continue;
                        }
                        const int qb = qh / G;
                        const int q_lim = snall[qb];
                        const int q_lo = window > 0 ? sycl::max(0, q_lim - window) : 0;
                        const int c_lo = sycl::max(0, q_lo - c0);
                        const int n_q_here = sycl::min(n_here, sycl::max(0, q_lim - c0));
                        float mx = -FLT_MAX;
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + WARP * k;
                            if (c >= c_lo && c < n_q_here) mx = sycl::fmax(mx, sp_f[(size_t) c * QHP + qh]);
                        }
                        const float m = warp_max(sg, mx);
                        const float rm = srm[qh];
                        const float m2 = sycl::fmax(rm, m);
                        const float alpha_s = (rm == -FLT_MAX) ? 0.0f : sycl::native::exp(rm - m2);
                        float sum = 0.0f;
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + WARP * k;
                            const float e = (c >= c_lo && c < n_q_here && srow[c] >= 0 && m != -FLT_MAX)
                                                ? sycl::native::exp(sp_f[(size_t) c * QHP + qh] - m2)
                                                : 0.0f;
                            sp_f[(size_t) c * QHP + qh] = e;
                            sum += e;
                        }
                        const float l_scaled = warp_sum(sg, sum);
                        if (lane == 0) {
                            srm[qh] = m2;
                            srl[qh] = srl[qh] * alpha_s + l_scaled;
                            salpha[qh] = alpha_s;
                        }
                    }
                    sycl::group_barrier(grp);
                    // Phase 3: rescale register accumulators and load V[c] once per cell for all (qb, h) via float4
#pragma unroll
                    for (int g4 = 0; g4 < QHP / 4; ++g4) {
                        const sycl::float4 al = salpha4[g4];
                        run_acc[4 * g4] *= al.x();
                        run_acc[4 * g4 + 1] *= al.y();
                        run_acc[4 * g4 + 2] *= al.z();
                        run_acc[4 * g4 + 3] *= al.w();
                    }
                    const auto fold = [&](int c, float v) {
#pragma unroll
                        for (int g4 = 0; g4 < QHP / 4; ++g4) {
                            const sycl::float4 w = spt[(size_t) c * (QHP / 4) + g4];
                            run_acc[4 * g4] = sycl::fma(w.x(), v, run_acc[4 * g4]);
                            run_acc[4 * g4 + 1] = sycl::fma(w.y(), v, run_acc[4 * g4 + 1]);
                            run_acc[4 * g4 + 2] = sycl::fma(w.z(), v, run_acc[4 * g4 + 2]);
                            run_acc[4 * g4 + 3] = sycl::fma(w.w(), v, run_acc[4 * g4 + 3]);
                        }
                    };
                    int c = 0;
                    for (; c + 4 <= n_here; c += 4) {
                        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                        if ((r0 | r1 | r2 | r3) < 0) break;
                        const auto vr = [&](int k) { const int g = ring_of(c + k); return g >= 0 ? g + v_ring : -1; };
                        const float v0 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c], r0, t, tab, vr(0));
                        const float v1 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 1], r1, t, tab, vr(1));
                        const float v2 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 2], r2, t, tab, vr(2));
                        const float v3 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 3], r3, t, tab, vr(3));
                        fold(c, v0);
                        fold(c + 1, v1);
                        fold(c + 2, v2);
                        fold(c + 3, v3);
                    }
                    for (; c < n_here; ++c) {
                        if (srow[c] < 0) continue;
                        const int g = ring_of(c);
                        fold(c, load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c], srow[c], t, tab,
                                                             g >= 0 ? g + v_ring : -1));
                    }
                    sycl::group_barrier(grp);
                }
#pragma unroll
                for (int qb = 0; qb < QB; ++qb) {
                    if (qb < q_here) {
                        const size_t z = z0 + (size_t) qb;
                        float* p_acc = part_acc_all + z * (size_t) scratch_stride;
                        float* p_m = part_m_all + z * (size_t) scratch_stride;
                        float* p_l = part_l_all + z * (size_t) scratch_stride;
#pragma unroll
                        for (int h = 0; h < G; ++h) p_acc[((size_t) slot * G + h) * HD + t] = run_acc[qb * G + h];
                        if (t < G) {
                            p_m[slot * G + t] = srm[qb * G + t];
                            p_l[slot * G + t] = srl[qb * G + t];
                        }
                    }
                }
            });
    });
}

// Non-MMA multi-query chunk attention for FP16 (KV_MODE == 0) and INT8 (KV_MODE == 1), supporting both dense/SWA
// (SEL == false, ids == nullptr) and selected QSA batches (SEL == true, ids != nullptr).
// Uses native sub-group width SG (16 on Xe iGPU/dGPU for 0 B register spill and QB up to 8/4/2; 32 fallback).
// Stages dequantized K tiles (scaled by 1/sqrt(HD)) in 8 KiB lane-coalesced SLM (<= 17.5 KiB total SLM, 0 bank
// conflicts) so both FP16 and INT8 share one pure-FMA scoring loop at full FP32 accuracy (~3e-6 vs FP64).
// For SEL == true, checks per 64-cell chunk whether all QB queries agree on selected cell IDs (100% of causal
// prefill chunks, ~90% of sparse QSA chunks) to share a single KV read across all QB*G heads, with an exact per-query
// fallback whenever a chunk has divergent selections.
template <int HD, int G, int KV_MODE, bool SEL, int SG>
struct ChunkMqDp4aKernel {
    static constexpr int THREADS = HD;
    static constexpr int WARPS = THREADS / SG;
    static constexpr int QB = (SG == 16) ? ((G <= 4) ? 8 : (G <= 8) ? 4 : 2) : ((G <= 4) ? 4 : (G <= 8) ? 2 : 1);
    static constexpr int QH = QB * G;
    static constexpr int QHP = ((QH + 3) / 4) * 4;
    static constexpr int NG = HD / KV_Q8_GROUP;
    static constexpr int KTILE = (HD == 256) ? 8 : 16;
    static constexpr int N_FP = HD / SG;

    const float* q_all;
    CompactPools cp;
    const int32_t* ids_all;
    const int32_t* step_all;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc_all;
    float* part_m_all;
    float* part_l_all;
    int n_slots;
    size_t n_q;
    int cap;
    long long scratch_stride;
    int window;
    sycl::local_accessor<sycl::float4, 1> spt;
    sycl::local_accessor<float, 1> sk_f;
    sycl::local_accessor<long long, 1> srow;
    sycl::local_accessor<uint8_t, 1> shost;
    sycl::local_accessor<int, 1> snall;
    sycl::local_accessor<int, 1> snkv;
    sycl::local_accessor<float, 1> srm;
    sycl::local_accessor<float, 1> srl;
    sycl::local_accessor<sycl::float4, 1> salpha4;
    sycl::local_accessor<int, 1> sdiff;

    [[sycl::reqd_work_group_size(1, 1, THREADS), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<3> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const bool sparse_host = (cp.flags & 1u) != 0u;
            const bool vram_only = (cp.flags & 2u) != 0u;
            const bool has_host = ((!SEL) || sparse_host) && compact_host_present(cp);
            float* sp_f = reinterpret_cast<float*>(&spt[0]);
            float* salpha = reinterpret_cast<float*>(&salpha4[0]);
            const size_t z0 = it.get_group(0) * (size_t) QB;
            const int q_here = (int) sycl::min((size_t) QB, n_q - z0);
            const int kvh = (int) it.get_group(1);
            const int first = (int) it.get_group(2);
            const int t = (int) it.get_local_id(2);
            const int lane = (int) sg.get_local_linear_id();
            const int warp = (int) sg.get_group_linear_id();
            const int slot = kvh * n_slots + first;

            if (t < QB) {
                snall[t] =
                    (t < q_here) ? step_all[(z0 + (size_t) t) * kStepCount + (SEL ? kStepWidth : kStepNKv)] : 0;
                snkv[t] = (t < q_here) ? step_all[(z0 + (size_t) t) * kStepCount + kStepNKv] : 0;
            }
            if (t < QH) {
                srm[t] = -FLT_MAX;
                srl[t] = 0.0f;
            }
            if (t < QHP) salpha[t] = 0.0f;
            sycl::group_barrier(grp);

            int max_all = 0;
            int qb_ref = 0;
            int min_lo_raw = 0x7fffffff;
            for (int qb = 0; qb < q_here; ++qb) {
                if (snall[qb] > max_all) {
                    max_all = snall[qb];
                    qb_ref = qb;
                }
                if constexpr (!SEL) {
                    if (window > 0) min_lo_raw = sycl::min(min_lo_raw, sycl::max(0, snall[qb] - window));
                }
            }
            const int min_lo = (!SEL && window > 0 && q_here > 0) ? (min_lo_raw & ~(CHUNK - 1)) : 0;
            if (min_lo + first * CHUNK >= max_all) {
                if (t < G) {
                    for (int qb = 0; qb < q_here; ++qb) {
                        const size_t z = z0 + (size_t) qb;
                        part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + t] = -FLT_MAX;
                        part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + t] = 0.0f;
                    }
                }
                return;
            }

            const size_t q_stride = (size_t) (n_kv_heads * G) * HD;
            const int n_qh = q_here * G;
            const int k_grp = (lane * N_FP) / KV_Q8_GROUP;

            auto resolve_cell = [&](int cell, int nkv_ref, long long& out_r, uint8_t& out_host) {
                out_r = -1;
                out_host = 0;
                if (cell < 0) return;
                if (has_host && cell < nkv_ref - cp.resident) {
                    if (!vram_only) {
                        out_r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                        out_host = 1;
                    }
                } else {
                    const long long page = (long long) cp.page_table[cell / page_size];
                    if (page >= 0) out_r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
            };

            constexpr int kWriteMask = (SG / 4) - 1;
            constexpr int PER = CHUNK / SG;
            float run_acc[QHP];
#pragma unroll
            for (int i = 0; i < QHP; ++i) run_acc[i] = 0.0f;

            for (int chunk = first; min_lo + chunk * CHUNK < max_all; chunk += n_slots) {
                const int c0 = min_lo + chunk * CHUNK;
                const int n_here = sycl::min(CHUNK, max_all - c0);
                int diff = 0;
                if (t < CHUNK) {
                    long long r = -1;
                    uint8_t host = 0;
                    if (t < n_here) {
                        const int ref_cell =
                            SEL ? ids_all[(z0 + (size_t) qb_ref) * (size_t) cap + (size_t) (c0 + t)] : (c0 + t);
                        if constexpr (SEL) {
                            const bool ref_host = has_host && (ref_cell < snkv[qb_ref] - cp.resident);
                            for (int qb = 0; qb < q_here; ++qb) {
                                if (c0 + t < snall[qb]) {
                                    const int cq = ids_all[(z0 + (size_t) qb) * (size_t) cap + (size_t) (c0 + t)];
                                    if (cq != ref_cell) diff = 1;
                                    if (has_host && ((ref_cell < snkv[qb] - cp.resident) != ref_host)) diff = 1;
                                }
                            }
                        }
                        resolve_cell(ref_cell, SEL ? snkv[qb_ref] : max_all, r, host);
                    }
                    srow[t] = r;
                    shost[t] = host;
                }
                if constexpr (SEL) {
                    const int wd = sycl::any_of_group(sg, diff != 0) ? 1 : 0;
                    if (lane == 0) sdiff[warp] = wd;
                }
                sycl::group_barrier(grp);

                bool is_shared = true;
                if constexpr (SEL) {
                    int any_diff = 0;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) any_diff |= sdiff[w];
                    is_shared = (any_diff == 0);
                }

                const int n_passes = (SEL && !is_shared) ? q_here : 1;
                for (int pass = 0; pass < n_passes; ++pass) {
                    const int n_cells = (!SEL || is_shared) ? n_here : sycl::min(CHUNK, sycl::max(0, snall[pass] - c0));
                    if constexpr (SEL) {
                        if (!is_shared) {
                            if (n_cells <= 0) continue;
                            if (t < CHUNK) {
                                long long r = -1;
                                uint8_t host = 0;
                                if (t < n_cells) {
                                    const int cell = ids_all[(z0 + (size_t) pass) * (size_t) cap + (size_t) (c0 + t)];
                                    resolve_cell(cell, snkv[pass], r, host);
                                }
                                srow[t] = r;
                                shost[t] = host;
                            }
                            sycl::group_barrier(grp);
                        }
                    }
                    const int qh_begin = (!SEL || is_shared) ? 0 : (pass * G);
                    const int qh_end = (!SEL || is_shared) ? n_qh : (pass * G + G);
                    const int n_range = qh_end - qh_begin;

                    // Phase 1: cooperatively stage KTILE dequantized K cells in SLM and compute Q@K^T
                    for (int c_base = 0; c_base < n_cells; c_base += KTILE) {
                        const int k_here = sycl::min(KTILE, n_cells - c_base);
                        if constexpr (KV_MODE == 1) {
                            const auto* kd = static_cast<const int8_t*>(cp.k);
                            const auto* kh = static_cast<const int8_t*>(cp.hk);
                            for (int k = warp; k < k_here; k += WARPS) {
                                const int c = c_base + k;
                                const long long rc = srow[c];
                                if (rc >= 0) {
                                    const bool use_h = has_host && shost[c] != 0;
                                    const int8_t* kp =
                                        (use_h ? kh : kd) + rc * HD + static_cast<ptrdiff_t>(lane) * N_FP;
                                    const uint16_t* ksp = (use_h ? cp.hk_scale : cp.k_scale) + rc * NG;
                                    const float ksc = h2f(ksp[k_grp]) * scale;
#pragma unroll
                                    for (int e = 0; e < N_FP; ++e) {
                                        sk_f[((size_t) k * N_FP + (size_t) e) * SG + (size_t) lane] =
                                            static_cast<float>(kp[e]) * ksc;
                                    }
                                }
                            }
                        } else if constexpr (KV_MODE == 5) {
                            const auto* kd = static_cast<const uint8_t*>(cp.k);
                            const auto* kh = static_cast<const uint8_t*>(cp.hk);
                            const int bits = cp.bits;
                            const int rb = i4r::row_bytes(HD, bits, false);
                            for (int k = warp; k < k_here; k += WARPS) {
                                const int c = c_base + k;
                                const long long rc = srow[c];
                                if (rc >= 0) {
                                    const bool use_h = has_host && shost[c] != 0;
                                    const uint8_t* kp = (use_h ? kh : kd) + rc * (long long) rb;
                                    float vals[N_FP];
                                    if constexpr (N_FP % 8 == 0) {
#pragma unroll
                                        for (int e8 = 0; e8 < N_FP; e8 += 8) {
                                            i4r::values<8>(kp, HD, bits, lane * N_FP + e8, vals + e8, false);
                                        }
                                    } else {
#pragma unroll
                                        for (int e4 = 0; e4 < N_FP; e4 += 4) {
                                            i4r::values<4>(kp, HD, bits, lane * N_FP + e4, vals + e4, false);
                                        }
                                    }
#pragma unroll
                                    for (int e = 0; e < N_FP; ++e) {
                                        sk_f[((size_t) k * N_FP + (size_t) e) * SG + (size_t) lane] = vals[e] * scale;
                                    }
                                }
                            }
                        } else {
                            const auto* kd = static_cast<const uint16_t*>(cp.k);
                            const auto* kh = static_cast<const uint16_t*>(cp.hk);
                            for (int k = warp; k < k_here; k += WARPS) {
                                const int c = c_base + k;
                                const long long rc = srow[c];
                                if (rc >= 0) {
                                    const bool use_h = has_host && shost[c] != 0;
                                    const uint16_t* kp =
                                        (use_h ? kh : kd) + rc * HD + static_cast<ptrdiff_t>(lane) * N_FP;
#pragma unroll
                                    for (int e = 0; e < N_FP; ++e) {
                                        sk_f[((size_t) k * N_FP + (size_t) e) * SG + (size_t) lane] = h2f(kp[e]) * scale;
                                    }
                                }
                            }
                        }
                        sycl::group_barrier(grp);

                        for (int qh_off = warp; qh_off < n_range; qh_off += WARPS) {
                            const int qh = qh_begin + qh_off;
                            const int qb = qh / G;
                            const int h = qh - qb * G;
                            const int q_lim = snall[qb];
                            const int q_lo = (!SEL && window > 0) ? sycl::max(0, q_lim - window) : 0;
                            const float* qz = q_all + (z0 + (size_t) qb) * q_stride + (size_t) (kvh * G + h) * HD +
                                              (size_t) lane * N_FP;
                            float qv[N_FP];
#pragma unroll
                            for (int e4 = 0; e4 < N_FP / 4; ++e4) {
                                const sycl::float4 v4 = reinterpret_cast<const sycl::float4*>(qz)[e4];
                                qv[4 * e4] = v4.x();
                                qv[4 * e4 + 1] = v4.y();
                                qv[4 * e4 + 2] = v4.z();
                                qv[4 * e4 + 3] = v4.w();
                            }
#pragma clang loop unroll(disable)
                            for (int k0 = 0; k0 < k_here; k0 += 4) {
                                auto dot_k = [&](int dk) -> float {
                                    const int k = k0 + dk;
                                    const int c = c_base + k;
                                    const int pos = c0 + c;
                                    if (k >= k_here || srow[c] < 0 || pos < q_lo || pos >= q_lim) return 0.0f;
                                    float s = sk_f[((size_t) k * N_FP) * SG + (size_t) lane] * qv[0];
#pragma unroll
                                    for (int e = 1; e < N_FP; ++e) {
                                        s = sycl::fma(sk_f[((size_t) k * N_FP + (size_t) e) * SG + (size_t) lane], qv[e],
                                                      s);
                                    }
                                    return s;
                                };
                                const float p0 = dot_k(0);
                                const float p1 = dot_k(1);
                                const float p2 = dot_k(2);
                                const float p3 = dot_k(3);
                                const float sc = reduce4_sg<SG>(sg, p0, p1, p2, p3, lane);
                                const int k_out = k0 + head_of_lane4_sg<SG>(lane);
                                if ((lane & kWriteMask) == 0 && k_out < k_here) {
                                    const int c = c_base + k_out;
                                    const int pos = c0 + c;
                                    sp_f[(size_t) c * QHP + qh] =
                                        (srow[c] >= 0 && pos >= q_lo && pos < q_lim) ? sc : -FLT_MAX;
                                }
                            }
                        }
                        sycl::group_barrier(grp);
                    }

                    // Phase 2: online softmax per (qb, h); inactive heads keep salpha = 1, sp_f = 0
                    for (int qh = warp; qh < QHP; qh += WARPS) {
                        if (qh < qh_begin || qh >= qh_end) {
#pragma unroll
                            for (int k = 0; k < PER; ++k) sp_f[(size_t) (lane + SG * k) * QHP + qh] = 0.0f;
                            if (lane == 0) salpha[qh] = (qh < n_qh) ? 1.0f : 0.0f;
                            continue;
                        }
                        const int qb = qh / G;
                        const int q_lim = snall[qb];
                        const int q_lo = (!SEL && window > 0) ? sycl::max(0, q_lim - window) : 0;
                        const int c_lo = sycl::max(0, q_lo - c0);
                        const int n_q_here = sycl::min(n_cells, sycl::max(0, q_lim - c0));
                        float mx = -FLT_MAX;
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + SG * k;
                            if (c >= c_lo && c < n_q_here) mx = sycl::fmax(mx, sp_f[(size_t) c * QHP + qh]);
                        }
                        const float m = warp_max_sg<SG>(sg, mx);
                        const float rm = srm[qh];
                        const float m2 = sycl::fmax(rm, m);
                        const float alpha_s =
                            (rm == -FLT_MAX || m2 == -FLT_MAX) ? 0.0f : sycl::native::exp(rm - m2);
                        float sum = 0.0f;
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + SG * k;
                            const float e = (c >= c_lo && c < n_q_here && srow[c] >= 0 && m != -FLT_MAX)
                                                ? sycl::native::exp(sp_f[(size_t) c * QHP + qh] - m2)
                                                : 0.0f;
                            sp_f[(size_t) c * QHP + qh] = e;
                            sum += e;
                        }
                        const float l_scaled = warp_sum_sg<SG>(sg, sum);
                        if (lane == 0) {
                            srm[qh] = m2;
                            srl[qh] = srl[qh] * alpha_s + l_scaled;
                            salpha[qh] = alpha_s;
                        }
                    }
                    sycl::group_barrier(grp);

                    // Phase 3: rescale register accumulators and fold V[c] using compile-time constant indices
#pragma unroll
                    for (int g4 = 0; g4 < QHP / 4; ++g4) {
                        const sycl::float4 al = salpha4[g4];
                        run_acc[4 * g4] *= al.x();
                        run_acc[4 * g4 + 1] *= al.y();
                        run_acc[4 * g4 + 2] *= al.z();
                        run_acc[4 * g4 + 3] *= al.w();
                    }
                    int c = 0;
                    for (; c + 4 <= n_cells; c += 4) {
                        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                        if ((r0 | r1 | r2 | r3) < 0) break;
                        float v0, v1, v2, v3;
                        if constexpr (KV_MODE == 5) {
                            constexpr int kRowWordsCap = HD / 4;
                            const int rb = i4r::row_bytes(HD, cp.bits, true);
                            const int rw = rb >> 2;
                            const int ci = t / kRowWordsCap;
                            const int wi = t - ci * kRowWordsCap;
                            auto* sv_raw = reinterpret_cast<uint32_t*>(&sk_f[0]);
                            if (wi < rw) {
                                const long long r_ci = srow[c + ci];
                                const uint8_t* vp =
                                    (has_host && shost[c + ci] != 0 ? static_cast<const uint8_t*>(cp.hv)
                                                                    : static_cast<const uint8_t*>(cp.v)) +
                                    r_ci * (long long) rb;
                                sv_raw[t] = reinterpret_cast<const uint32_t*>(vp)[wi];
                            }
                            sycl::group_barrier(grp);
                            const uint8_t* sb = reinterpret_cast<const uint8_t*>(sv_raw);
                            constexpr ptrdiff_t kRowCapBytes = static_cast<ptrdiff_t>(kRowWordsCap) * 4;
                            v0 = i4r::value(sb + 0 * kRowCapBytes, HD, cp.bits, t, true);
                            v1 = i4r::value(sb + 1 * kRowCapBytes, HD, cp.bits, t, true);
                            v2 = i4r::value(sb + 2 * kRowCapBytes, HD, cp.bits, t, true);
                            v3 = i4r::value(sb + 3 * kRowCapBytes, HD, cp.bits, t, true);
                            sycl::group_barrier(grp);
                        } else {
                            v0 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c] != 0, r0, t, nullptr, -1);
                            v1 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 1] != 0, r1, t, nullptr, -1);
                            v2 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 2] != 0, r2, t, nullptr, -1);
                            v3 = load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c + 3] != 0, r3, t, nullptr, -1);
                        }
                        // Fold one V scalar across all QHP accumulators at a time to eliminate back-to-back
                        // FMA RAW stalls and keep only one float4 weight live in registers.
#pragma unroll
                        for (int g4 = 0; g4 < QHP / 4; ++g4) {
                            const sycl::float4 w = spt[(size_t) c * (QHP / 4) + g4];
                            run_acc[4 * g4] = sycl::fma(w.x(), v0, run_acc[4 * g4]);
                            run_acc[4 * g4 + 1] = sycl::fma(w.y(), v0, run_acc[4 * g4 + 1]);
                            run_acc[4 * g4 + 2] = sycl::fma(w.z(), v0, run_acc[4 * g4 + 2]);
                            run_acc[4 * g4 + 3] = sycl::fma(w.w(), v0, run_acc[4 * g4 + 3]);
                        }
#pragma unroll
                        for (int g4 = 0; g4 < QHP / 4; ++g4) {
                            const sycl::float4 w = spt[(size_t) (c + 1) * (QHP / 4) + g4];
                            run_acc[4 * g4] = sycl::fma(w.x(), v1, run_acc[4 * g4]);
                            run_acc[4 * g4 + 1] = sycl::fma(w.y(), v1, run_acc[4 * g4 + 1]);
                            run_acc[4 * g4 + 2] = sycl::fma(w.z(), v1, run_acc[4 * g4 + 2]);
                            run_acc[4 * g4 + 3] = sycl::fma(w.w(), v1, run_acc[4 * g4 + 3]);
                        }
#pragma unroll
                        for (int g4 = 0; g4 < QHP / 4; ++g4) {
                            const sycl::float4 w = spt[(size_t) (c + 2) * (QHP / 4) + g4];
                            run_acc[4 * g4] = sycl::fma(w.x(), v2, run_acc[4 * g4]);
                            run_acc[4 * g4 + 1] = sycl::fma(w.y(), v2, run_acc[4 * g4 + 1]);
                            run_acc[4 * g4 + 2] = sycl::fma(w.z(), v2, run_acc[4 * g4 + 2]);
                            run_acc[4 * g4 + 3] = sycl::fma(w.w(), v2, run_acc[4 * g4 + 3]);
                        }
#pragma unroll
                        for (int g4 = 0; g4 < QHP / 4; ++g4) {
                            const sycl::float4 w = spt[(size_t) (c + 3) * (QHP / 4) + g4];
                            run_acc[4 * g4] = sycl::fma(w.x(), v3, run_acc[4 * g4]);
                            run_acc[4 * g4 + 1] = sycl::fma(w.y(), v3, run_acc[4 * g4 + 1]);
                            run_acc[4 * g4 + 2] = sycl::fma(w.z(), v3, run_acc[4 * g4 + 2]);
                            run_acc[4 * g4 + 3] = sycl::fma(w.w(), v3, run_acc[4 * g4 + 3]);
                        }
                    }
                    for (; c < n_cells; ++c) {
                        if (srow[c] < 0) continue;
                        const float v =
                            load_v1_compact<HD, KV_MODE>(cp, has_host && shost[c] != 0, srow[c], t, nullptr, -1);
#pragma unroll
                        for (int g4 = 0; g4 < QHP / 4; ++g4) {
                            const sycl::float4 w = spt[(size_t) c * (QHP / 4) + g4];
                            run_acc[4 * g4] = sycl::fma(w.x(), v, run_acc[4 * g4]);
                            run_acc[4 * g4 + 1] = sycl::fma(w.y(), v, run_acc[4 * g4 + 1]);
                            run_acc[4 * g4 + 2] = sycl::fma(w.z(), v, run_acc[4 * g4 + 2]);
                            run_acc[4 * g4 + 3] = sycl::fma(w.w(), v, run_acc[4 * g4 + 3]);
                        }
                    }
                    sycl::group_barrier(grp);
                }
            }

#pragma unroll
            for (int qb = 0; qb < QB; ++qb) {
                if (qb < q_here) {
                    const size_t z = z0 + (size_t) qb;
                    float* p_acc = part_acc_all + z * (size_t) scratch_stride;
                    float* p_m = part_m_all + z * (size_t) scratch_stride;
                    float* p_l = part_l_all + z * (size_t) scratch_stride;
#pragma unroll
                    for (int h = 0; h < G; ++h) p_acc[((size_t) slot * G + h) * HD + t] = run_acc[qb * G + h];
                    if (t < G) {
                        p_m[slot * G + t] = srm[qb * G + t];
                        p_l[slot * G + t] = srl[qb * G + t];
                    }
                }
            }
        }
    }
};

template <int HD, int G, int KV_MODE, bool SEL, int SG>
sycl::event launch_chunk_mq_dp4a(sycl::queue& queue, const float* q_all, const QsaAttnPools pools,
                                 const int32_t* ids_all, const int32_t* step_all, int n_kv_heads, int page_size,
                                 float scale, float* part_acc_all, float* part_m_all, float* part_l_all, int n_slots,
                                 size_t n_q, int cap, long long scratch_stride, int window = 0) {
    static_assert(KV_MODE == 0 || KV_MODE == 1 || KV_MODE == 5, "launch_chunk_mq_dp4a handles FP16, INT8, and i4r/i6r KV");
    static_assert(SG == 16 || SG == 32, "SG must be 16 or 32");
    static_assert(HD == 128 || HD == 256, "HD must be 128 or 256");
    using K_t = ChunkMqDp4aKernel<HD, G, KV_MODE, SEL, SG>;
    const CompactPools cp = pack_compact_pools<KV_MODE>(pools);
    const size_t n_q_blocks = (n_q + (size_t) K_t::QB - 1) / (size_t) K_t::QB;
    return queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<sycl::float4, 1> spt(sycl::range<1>((size_t) CHUNK * (K_t::QHP / 4)), hd);
        sycl::local_accessor<float, 1> sk_f(sycl::range<1>((size_t) K_t::KTILE * HD), hd);
        sycl::local_accessor<long long, 1> srow(sycl::range<1>(CHUNK), hd);
        sycl::local_accessor<uint8_t, 1> shost(sycl::range<1>(CHUNK), hd);
        sycl::local_accessor<int, 1> snall(sycl::range<1>(K_t::QB), hd);
        sycl::local_accessor<int, 1> snkv(sycl::range<1>(K_t::QB), hd);
        sycl::local_accessor<float, 1> srm(sycl::range<1>(K_t::QH), hd);
        sycl::local_accessor<float, 1> srl(sycl::range<1>(K_t::QH), hd);
        sycl::local_accessor<sycl::float4, 1> salpha4(sycl::range<1>(K_t::QHP / 4), hd);
        sycl::local_accessor<int, 1> sdiff(sycl::range<1>(SEL ? K_t::WARPS : 1), hd);
        hd.parallel_for(
            sycl::nd_range<3>({n_q_blocks, (size_t) n_kv_heads, (size_t) n_slots * K_t::THREADS},
                              {1, 1, K_t::THREADS}),
            K_t{q_all, cp, ids_all, step_all, n_kv_heads, page_size, scale, part_acc_all, part_m_all, part_l_all,
                n_slots, n_q, cap, scratch_stride, window, spt, sk_f, srow, shost, snall, snkv, srm, srl, salpha4,
                sdiff});
    });
}

#if STRATA_NV_MMA
inline void ldsm4_trans_attn(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
template <int BYTES>
inline void cp_async_ca_attn(void* dst, const void* src, bool ok) {
    static_assert(BYTES == 4 || BYTES == 8, "cp_async_ca_attn supports 4 or 8 bytes");
    const uint32_t s = xe::nv::smem_addr(dst);
    const uint32_t sz = ok ? (uint32_t) BYTES : 0u;
    if constexpr (BYTES == 8) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" : : "r"(s), "l"(src), "r"(sz) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" : : "r"(s), "l"(src), "r"(sz) : "memory");
    }
}
inline uint32_t pack_h2_attn(float lo, float hi) {
    return sycl::bit_cast<uint32_t>(sycl::vec<sycl::half, 2>(sycl::half(lo), sycl::half(hi)));
}
inline float ex2_ftz_attn(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
// Two int8 codes (low byte first) as an exact unscaled half2 via FP16 mantissa bias trick (zero I2F/F2F).
inline uint32_t i8x2_to_h2_raw(uint32_t x) {
    const uint32_t y = ((((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u) | 0x64006400u);
    const auto h2 = sycl::bit_cast<sycl::vec<sycl::half, 2>>(y) - sycl::vec<sycl::half, 2>(sycl::half(1152.0f));
    return sycl::bit_cast<uint32_t>(h2);
}
inline uint32_t i8x2_to_h2_attn(uint32_t x, sycl::vec<sycl::half, 2> sc2) {
    const auto h2 = sycl::bit_cast<sycl::vec<sycl::half, 2>>(i8x2_to_h2_raw(x)) * sc2;
    return sycl::bit_cast<uint32_t>(h2);
}
template <int D_WARP>
inline int kv_swz16_attn(int row, int col16) {
    if constexpr (D_WARP == 64) return col16 ^ (row & 7);
    else return col16 ^ ((row >> 1) & 3);
}
template <int HD, int KV_MODE>
inline sycl::vec<uint32_t, 4> load_kv8_h16(const QsaAttnPools& p, bool value, long long row, int d0, const float* tab,
                                           int ring) {
    using u32x4 = sycl::vec<uint32_t, 4>;
    if constexpr (KV_MODE == 0) {
        const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
        return *reinterpret_cast<const u32x4*>(base);
    } else if constexpr (KV_MODE == 1) {
        const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
        const sycl::half sch = sycl::bit_cast<sycl::half>(
            (value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP]);
        const sycl::vec<sycl::half, 2> sc2(sch, sch);
        const auto v = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(codes);
        return u32x4{i8x2_to_h2_attn(v[0], sc2), i8x2_to_h2_attn(v[0] >> 16, sc2),
                     i8x2_to_h2_attn(v[1], sc2), i8x2_to_h2_attn(v[1] >> 16, sc2)};
    } else if constexpr (KV_MODE == 3) {
        return value ? load_kv8_h16<HD, 2>(p, true, row, d0, tab, ring)
                     : load_kv8_h16<HD, 1>(p, false, row, d0, tab, ring);
    } else if constexpr (KV_MODE == 2) {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d0 / QK4_0;
        const int rem = d0 % QK4_0;
        const block_q4_0* blk =
            reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
        const float dd = h2f(blk->d);
        const uint8_t* bytes = blk->qs + (rem & 15);
        u32x4 out;
        if (rem < 16) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = (float) ((int) (bytes[2 * k] & 0x0Fu) - 8) * dd;
                const float v1 = (float) ((int) (bytes[2 * k + 1] & 0x0Fu) - 8) * dd;
                out[k] = pack_h2_attn(v0, v1);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = (float) ((int) (bytes[2 * k] >> 4) - 8) * dd;
                const float v1 = (float) ((int) (bytes[2 * k + 1] >> 4) - 8) * dd;
                out[k] = pack_h2_attn(v0, v1);
            }
        }
        return out;
    } else if constexpr (KV_MODE == 5) {
        float vals[8];
        const uint16_t* sp = value ? p.v_sink : p.k_sink;
        if (ring >= 0 && sp != nullptr) {
            const uint16_t* rowp = sp + (long long) ring * HD + d0;
#pragma unroll
            for (int j = 0; j < 8; ++j) vals[j] = sycl::bit_cast<float>(static_cast<uint32_t>(rowp[j]) << 16);
        } else {
            const int bits = p.i4r_bits;
            i4r::values<8>((value ? p.v_i4r : p.k_i4r) + row * (long long) i4r::row_bytes(HD, bits, value), HD, bits,
                           d0, vals, value);
        }
        u32x4 out;
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = pack_h2_attn(vals[2 * k], vals[2 * k + 1]);
        return out;
    } else {
        float vals[8];
        if (ring >= 0) {
            const int8_t* c = tcq::ring_codes(p.tc_ring, ring, HD) + d0;
            const float sc = h2f(tcq::ring_scales(p.tc_ring, ring, HD, p.tc_ring_kv)[d0 / 64]);
#pragma unroll
            for (int j = 0; j < 8; ++j) vals[j] = (float) c[j] * sc;
        } else {
            const int bits = p.tc_bits;
            tcq::values<8>((value ? p.v_tc : p.k_tc) + row * (long long) tcq::row_bytes(HD, bits), HD, bits, d0, vals,
                           tab);
        }
        u32x4 out;
#pragma unroll
        for (int k = 0; k < 4; ++k) out[k] = pack_h2_attn(vals[2 * k], vals[2 * k + 1]);
        return out;
    }
}
#endif

// Matrix-engine multi-query dense decode chunk kernel (sm_80+ MMA m16n8k16): 4 warps (128 threads) split HD (64 dims
// per warp for HD=256, 32 for HD=128) and keep Q fragments and FP32 O accumulators in registers while reading each
// K and V cell once per QB queries via coalesced 128-bit loads into XOR-swizzled per-warp local memory (22.5 KiB SLM
// for HD=256, G=6, QB=8 -> 2+ WGs/SM, 2 work-group barriers per 16 cells, zero register spills).
template <int HD, int G, int KV_MODE>
struct ChunkMqNvKernel {
    static constexpr int WARPS = 4;
    static constexpr int THREADS = WARPS * WARP;
    static constexpr int D_WARP = HD / WARPS;
    static constexpr int QB = (G <= 8) ? 8 : (G <= 12) ? 4 : 2;
    static constexpr int QH = QB * G;
    static constexpr int M_TILES = (QH + 15) / 16;
    static constexpr int QHM = M_TILES * 16;
    static constexpr int KV_CH = 16;

    const float* q_all;
    QsaAttnPools pools;
    const int32_t* step_all;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc_all;
    float* part_m_all;
    float* part_l_all;
    int n_slots;
    size_t n_q;
    long long scratch_stride;
    int window;
    sycl::local_accessor<sycl::half, 1> s_kv;
    sycl::local_accessor<float, 1> s_part;
    sycl::local_accessor<sycl::half, 1> s_p;
    sycl::local_accessor<long long, 1> srow;
    sycl::local_accessor<uint8_t, 1> shost;
    sycl::local_accessor<int, 1> sring;
    sycl::local_accessor<float, 1> stab;
    sycl::local_accessor<int, 1> snall;
    sycl::local_accessor<float, 1> srm;
    sycl::local_accessor<float, 1> srl;
    sycl::local_accessor<float, 1> salpha;

    [[sycl::reqd_work_group_size(1, 1, THREADS), sycl::reqd_sub_group_size(WARP)]] void operator()(
        sycl::nd_item<3> it) const {
#if !STRATA_NV_MMA
        (void) it;
#else
        constexpr int K_STEPS = D_WARP / 16;
        constexpr int N_TILES = D_WARP / 8;
        const auto grp = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const QsaAttnPools hp = host_pools(pools.host, pools.i4r_bits);
        const size_t z0 = it.get_group(0) * (size_t) QB;
        const int q_here = (int) sycl::min((size_t) QB, n_q - z0);
        const int n_qh = q_here * G;
        const int kvh = (int) it.get_group(1);
        const int first = (int) it.get_group(2);
        const int t = (int) it.get_local_id(2);
        const int lane = t & 31;
        const int warp = t >> 5;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int dim0 = warp * D_WARP;
        const int slot = kvh * n_slots + first;
        if (t < QB) snall[t] = t < q_here ? step_all[(z0 + (size_t) t) * kStepCount + kStepNKv] : 0;
        if constexpr (KV_MODE == 4)
            for (int i = t; i < 256; i += THREADS)
                stab[i] = (float) tcq::code_of(pools.tc_bits, i) * (1.0f / 256.0f);
        if (t < QHM) {
            srm[t] = -FLT_MAX;
            srl[t] = 0.0f;
            salpha[t] = 0.0f;
        }
        sycl::group_barrier(grp);
        int max_all = 0;
        int min_lo_raw = 0x7fffffff;
        for (int qb = 0; qb < q_here; ++qb) {
            max_all = sycl::max(max_all, snall[qb]);
            if (window > 0) min_lo_raw = sycl::min(min_lo_raw, sycl::max(0, snall[qb] - window));
        }
        const int min_lo = (window > 0 && q_here > 0) ? (min_lo_raw & ~(CHUNK - 1)) : 0;
        if (min_lo + first * CHUNK >= max_all) {
            for (int r = t; r < n_qh; r += THREADS) {
                const int qb = r / G;
                const int h = r - qb * G;
                const size_t z = z0 + (size_t) qb;
                part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = -FLT_MAX;
                part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = 0.0f;
            }
            return;
        }
        const float* tab = KV_MODE == 4 ? &stab[0] : nullptr;
        const int coded = KV_MODE == 4 && pools.tc_ring != nullptr
                              ? tcq::ring_coded(pools.tc_ring, HD, pools.tc_ring_kv)
                              : 1 << 30;
        const int v_ring = KV_MODE == 4 ? kTcqRing * pools.tc_ring_kv : 0;
        const auto ring_of = [&](int c) -> int {
            if constexpr (KV_MODE == 4 || KV_MODE == 5) return sring[c];
            else return -1;
        };
        // Load this warp's [dim0, dim0 + D_WARP) slice of Q into m16n8k16 A fragments
        const size_t q_stride = (size_t) (n_kv_heads * G) * HD;
        uint32_t qa[M_TILES][K_STEPS][4];
#pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            const int r0 = m * 16 + gid;
            const int r1 = m * 16 + gid + 8;
            const float* q0 = r0 < n_qh
                                  ? q_all + (z0 + (size_t) (r0 / G)) * q_stride +
                                        (size_t) (kvh * G + (r0 % G)) * HD + dim0
                                  : nullptr;
            const float* q1 = r1 < n_qh
                                  ? q_all + (z0 + (size_t) (r1 / G)) * q_stride +
                                        (size_t) (kvh * G + (r1 % G)) * HD + dim0
                                  : nullptr;
#pragma unroll
            for (int kk = 0; kk < K_STEPS; ++kk) {
                const int d_lo = kk * 16 + 2 * tig;
                if (q0) {
                    qa[m][kk][0] = pack_h2_attn(q0[d_lo], q0[d_lo + 1]);
                    qa[m][kk][2] = pack_h2_attn(q0[d_lo + 8], q0[d_lo + 9]);
                } else {
                    qa[m][kk][0] = 0u;
                    qa[m][kk][2] = 0u;
                }
                if (q1) {
                    qa[m][kk][1] = pack_h2_attn(q1[d_lo], q1[d_lo + 1]);
                    qa[m][kk][3] = pack_h2_attn(q1[d_lo + 8], q1[d_lo + 9]);
                } else {
                    qa[m][kk][1] = 0u;
                    qa[m][kk][3] = 0u;
                }
            }
        }
        float o_acc[M_TILES][N_TILES][4];
#pragma unroll
        for (int m = 0; m < M_TILES; ++m)
#pragma unroll
            for (int n = 0; n < N_TILES; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) o_acc[m][n][e] = 0.0f;

        sycl::half* s_kv_w =
            s_kv.template get_multi_ptr<sycl::access::decorated::no>().get() + (size_t) warp * KV_CH * D_WARP;
        sycl::half* s_p_raw = s_p.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_part_raw = s_part.template get_multi_ptr<sycl::access::decorated::no>().get();

        const auto load_warp_kv = [&](bool value, int c_base, int k_here) {
            using u32x4 = sycl::vec<uint32_t, 4>;
            constexpr int COLS16 = D_WARP / 8;       // 8 for HD=256, 4 for HD=128
            constexpr int ROWS_STEP = WARP / COLS16; // 4 for HD=256, 8 for HD=128
            const int col16 = lane & (COLS16 - 1);
            const int row0 = lane / COLS16;
            const int d_abs = dim0 + col16 * 8;
            if constexpr (KV_MODE == 0) {
                if (!pools.host.present()) {
                    const uint16_t* base = value ? pools.v_pool : pools.k_pool;
#pragma unroll
                    for (int ri = 0; ri < KV_CH; ri += ROWS_STEP) {
                        const int r = ri + row0;
                        const int c = c_base + r;
                        const long long rc = r < k_here ? srow[c] : -1LL;
                        const bool ok = rc >= 0;
                        const int swz = kv_swz16_attn<D_WARP>(r, col16);
                        const void* src = ok ? static_cast<const void*>(base + rc * HD + d_abs)
                                             : static_cast<const void*>(base);
                        xe::nv::cp_async_cg(s_kv_w + (size_t) r * D_WARP + (size_t) swz * 8, src, ok);
                    }
                    xe::nv::cp_async_commit();
                    return;
                }
            }
#pragma unroll
            for (int ri = 0; ri < KV_CH; ri += ROWS_STEP) {
                const int r = ri + row0;
                const int c = c_base + r;
                u32x4 v4(0u);
                if (r < k_here) {
                    const long long rc = srow[c];
                    if (rc >= 0) {
                        const int rg = ring_of(c);
                        const int ring_idx = rg >= 0 ? (value ? rg + v_ring : rg) : -1;
                        v4 = load_kv8_h16<HD, KV_MODE>(shost[c] ? hp : pools, value, rc, d_abs, tab, ring_idx);
                    }
                }
                const int swz = kv_swz16_attn<D_WARP>(r, col16);
                *reinterpret_cast<u32x4*>(s_kv_w + (size_t) r * D_WARP + (size_t) swz * 8) = v4;
            }
        };

        constexpr float kLog2E = 1.4426950408889634f;
        constexpr float kLn2 = 0.6931471805599453f;
        const float scale_log2 = scale * kLog2E;

        for (int chunk = first; min_lo + chunk * CHUNK < max_all; chunk += n_slots) {
            const int c0 = min_lo + chunk * CHUNK;
            const int n_here = sycl::min(CHUNK, max_all - c0);
            if (t < CHUNK) {
                long long r = -1;
                int rr = -1;
                uint8_t host = 0;
                if (t < n_here) {
                    const int cell = c0 + t;
                    if (pools.host.present() && cell < max_all - pools.resident) {
                        if (!pools.vram_only) {
                            r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size +
                                (cell % page_size);
                            host = 1;
                        }
                    } else {
                        const long long page = (long long) pools.page_table[cell / page_size];
                        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                    }
                    if constexpr (KV_MODE == 4) {
                        if (!host && cell >= coded) rr = tcq::ring_row(0, cell % kTcqRing, kvh, pools.tc_ring_kv);
                    } else if constexpr (KV_MODE == 5) {
                        if (r >= 0 && kv_is_sink_pos(cell, pools.kv_sink_tokens) && pools.k_sink != nullptr &&
                            pools.v_sink != nullptr)
                            rr = cell * n_kv_heads + kvh;
                    }
                }
                srow[t] = r;
                if constexpr (KV_MODE == 4 || KV_MODE == 5) sring[t] = rr;
                shost[t] = host;
            }
            sycl::group_barrier(grp);

            for (int c_base = 0; c_base < n_here; c_base += KV_CH) {
                const int k_here = sycl::min(KV_CH, n_here - c_base);
                // Step 1: warp-private coalesced load of K[c_base .. c_base + k_here) into s_kv[warp]
                load_warp_kv(false, c_base, k_here);
                if constexpr (KV_MODE == 0) {
                    if (!pools.host.present()) xe::nv::cp_async_wait<0>();
                }
                sycl::group_barrier(sg);

                // Step 2: warp-private Q[m] @ K^T -> s_part[warp][QHM][16]
                const int kr = (lane >> 4) * 8 + (lane & 7);
                const int kc_half = (lane >> 3) & 1;
#pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kk = 0; kk < K_STEPS; ++kk) {
                        uint32_t kf[4];
                        const int swz = kv_swz16_attn<D_WARP>(kr, kk * 2 + kc_half);
                        xe::nv::ldsm4(kf, xe::nv::smem_addr(s_kv_w + (size_t) kr * D_WARP + (size_t) swz * 8));
                        xe::nv::mma_f16<false>(s0, qa[m][kk], kf[0], kf[1]);
                        xe::nv::mma_f16<false>(s1, qa[m][kk], kf[2], kf[3]);
                    }
                    const int r0 = m * 16 + gid;
                    const int r1 = m * 16 + gid + 8;
                    const size_t base0 = (size_t) (warp * QHM + r0) * KV_CH;
                    const size_t base1 = (size_t) (warp * QHM + r1) * KV_CH;
                    s_part_raw[base0 + (size_t) (2 * tig)] = s0[0];
                    s_part_raw[base0 + (size_t) (2 * tig + 1)] = s0[1];
                    s_part_raw[base1 + (size_t) (2 * tig)] = s0[2];
                    s_part_raw[base1 + (size_t) (2 * tig + 1)] = s0[3];
                    s_part_raw[base0 + (size_t) (8 + 2 * tig)] = s1[0];
                    s_part_raw[base0 + (size_t) (8 + 2 * tig + 1)] = s1[1];
                    s_part_raw[base1 + (size_t) (8 + 2 * tig)] = s1[2];
                    s_part_raw[base1 + (size_t) (8 + 2 * tig + 1)] = s1[3];
                }
                sycl::group_barrier(grp);   // Barrier #1: all warps finished writing s_part

                // Step 3a: issue V load into s_kv[warp] (async for FP16 device pools -> overlaps with Softmax)
                load_warp_kv(true, c_base, k_here);

                // Step 3b: cross-warp reduction of s_part + online softmax (log2-base ex2.approx.ftz) -> s_p, salpha
                const int half_w = lane >> 4;
                const int col = lane & 15;
                for (int r_base = warp * 2; r_base < QHM; r_base += WARPS * 2) {
                    const int r = r_base + half_w;
                    if (r >= n_qh) {
                        s_p_raw[(size_t) r * KV_CH + col] = sycl::half(0.0f);
                        if (col == 0) salpha[r] = 0.0f;
                        continue;
                    }
                    const int qb = r / G;
                    const int c = c_base + col;
                    const int q_lim = snall[qb];
                    const int q_lo = window > 0 ? sycl::max(0, q_lim - window) : 0;
                    const int cell = c0 + c;
                    const bool valid = col < k_here && srow[c] >= 0 && cell >= q_lo && cell < q_lim;
                    float sc = -FLT_MAX;
                    if (valid) {
                        const float sum = s_part_raw[(size_t) (0 * QHM + r) * KV_CH + col] +
                                          s_part_raw[(size_t) (1 * QHM + r) * KV_CH + col] +
                                          s_part_raw[(size_t) (2 * QHM + r) * KV_CH + col] +
                                          s_part_raw[(size_t) (3 * QHM + r) * KV_CH + col];
                        sc = sum * scale_log2;
                    }
                    float mx = sc;
                    mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, 8));
                    mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, 4));
                    mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, 2));
                    mx = sycl::fmax(mx, strata_shfl_xor(sg, mx, 1));
                    const float rm = srm[r];
                    const float m2 = sycl::fmax(rm, mx);
                    const float alpha_s = (rm == -FLT_MAX || m2 == -FLT_MAX) ? 0.0f : ex2_ftz_attn(rm - m2);
                    const float e = (valid && mx != -FLT_MAX) ? ex2_ftz_attn(sc - m2) : 0.0f;
                    s_p_raw[(size_t) r * KV_CH + col] = sycl::half(e);
                    float l_sub = e;
                    l_sub += strata_shfl_xor(sg, l_sub, 8);
                    l_sub += strata_shfl_xor(sg, l_sub, 4);
                    l_sub += strata_shfl_xor(sg, l_sub, 2);
                    l_sub += strata_shfl_xor(sg, l_sub, 1);
                    if (col == 0) {
                        srm[r] = m2;
                        srl[r] = srl[r] * alpha_s + l_sub;
                        salpha[r] = alpha_s;
                    }
                }
                if constexpr (KV_MODE == 0) {
                    if (!pools.host.present()) xe::nv::cp_async_wait<0>();
                }
                sycl::group_barrier(grp);   // Barrier #2: s_p, salpha and s_kv[warp] ready; s_part free

                // Step 4: rescale O accumulators and accumulate P @ V via ldsm4 + ldsm4_trans + mma_f16
                const int vr = lane & 15;
                const int vc_half = lane >> 4;
                uint32_t pf[M_TILES][4];
#pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    const float a0 = salpha[m * 16 + gid];
                    const float a1 = salpha[m * 16 + gid + 8];
                    if (a0 != 1.0f) {
#pragma unroll
                        for (int n = 0; n < N_TILES; ++n) {
                            o_acc[m][n][0] *= a0;
                            o_acc[m][n][1] *= a0;
                        }
                    }
                    if (a1 != 1.0f) {
#pragma unroll
                        for (int n = 0; n < N_TILES; ++n) {
                            o_acc[m][n][2] *= a1;
                            o_acc[m][n][3] *= a1;
                        }
                    }
                    xe::nv::ldsm4(pf[m], xe::nv::smem_addr(s_p_raw + (size_t) (m * 16 + (lane & 15)) * KV_CH +
                                                           (size_t) ((lane >> 4) * 8)));
                }
#pragma unroll
                for (int n2 = 0; n2 < N_TILES / 2; ++n2) {
                    uint32_t vf[4];
                    const int swz = kv_swz16_attn<D_WARP>(vr, n2 * 2 + vc_half);
                    ldsm4_trans_attn(vf, xe::nv::smem_addr(s_kv_w + (size_t) vr * D_WARP + (size_t) swz * 8));
#pragma unroll
                    for (int m = 0; m < M_TILES; ++m) {
                        xe::nv::mma_f16<false>(o_acc[m][2 * n2], pf[m], vf[0], vf[1]);
                        xe::nv::mma_f16<false>(o_acc[m][2 * n2 + 1], pf[m], vf[2], vf[3]);
                    }
                }
            }
        }

        // Store per-slot partial O accumulators and online-softmax stats
#pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            const int r0 = m * 16 + gid;
            const int r1 = m * 16 + gid + 8;
            if (r0 < n_qh) {
                const int qb = r0 / G;
                const int h = r0 - qb * G;
                float* dst0 = part_acc_all + (z0 + (size_t) qb) * (size_t) scratch_stride +
                              ((size_t) slot * G + h) * HD + dim0;
#pragma unroll
                for (int n = 0; n < N_TILES; ++n) {
                    dst0[n * 8 + 2 * tig] = o_acc[m][n][0];
                    dst0[n * 8 + 2 * tig + 1] = o_acc[m][n][1];
                }
            }
            if (r1 < n_qh) {
                const int qb = r1 / G;
                const int h = r1 - qb * G;
                float* dst1 = part_acc_all + (z0 + (size_t) qb) * (size_t) scratch_stride +
                              ((size_t) slot * G + h) * HD + dim0;
#pragma unroll
                for (int n = 0; n < N_TILES; ++n) {
                    dst1[n * 8 + 2 * tig] = o_acc[m][n][2];
                    dst1[n * 8 + 2 * tig + 1] = o_acc[m][n][3];
                }
            }
        }
        for (int r = t; r < n_qh; r += THREADS) {
            const int qb = r / G;
            const int h = r - qb * G;
            const size_t z = z0 + (size_t) qb;
            const float rm = srm[r];
            part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = (rm == -FLT_MAX) ? -FLT_MAX : rm * kLn2;
            part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = srl[r];
        }
#endif
    }
};

template <int HD, int G, int KV_MODE>
sycl::event launch_chunk_mq_nv(sycl::queue& queue, const float* q_all, const QsaAttnPools pools,
                               const int32_t* step_all, int n_kv_heads, int page_size, float scale,
                               float* part_acc_all, float* part_m_all, float* part_l_all, int n_slots, size_t n_q,
                               long long scratch_stride, int window = 0) {
    static_assert(HD == 128 || HD == 256, "HD must be 128 or 256");
    using K = ChunkMqNvKernel<HD, G, KV_MODE>;
    const size_t n_q_blocks = (n_q + (size_t) K::QB - 1) / (size_t) K::QB;
    return queue.submit([&](sycl::handler& hd) {
        K kern{
            q_all,
            pools,
            step_all,
            n_kv_heads,
            page_size,
            scale,
            part_acc_all,
            part_m_all,
            part_l_all,
            n_slots,
            n_q,
            scratch_stride,
            window,
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::WARPS * K::KV_CH * K::D_WARP), hd),
            sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::WARPS * K::QHM * K::KV_CH), hd),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::QHM * K::KV_CH), hd),
            sycl::local_accessor<long long, 1>(sycl::range<1>(CHUNK), hd),
            sycl::local_accessor<uint8_t, 1>(sycl::range<1>(CHUNK), hd),
            sycl::local_accessor<int, 1>(sycl::range<1>((KV_MODE == 4 || KV_MODE == 5) ? CHUNK : 1), hd),
            sycl::local_accessor<float, 1>(sycl::range<1>(KV_MODE == 4 ? 256 : 1), hd),
            sycl::local_accessor<int, 1>(sycl::range<1>(K::QB), hd),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::QHM), hd),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::QHM), hd),
            sycl::local_accessor<float, 1>(sycl::range<1>(K::QHM), hd),
        };
        hd.parallel_for(
            sycl::nd_range<3>({n_q_blocks, (size_t) n_kv_heads, (size_t) n_slots * K::THREADS}, {1, 1, K::THREADS}),
            kern);
    });
}

// Warp-per-16-query-rows double-buffered cp.async FlashDecoding kernel (sm_80+ MMA m16n8k16) for FP16 (KV_MODE==0)
// and INT8 (KV_MODE==1) pools, both device-resident (cp.async) and host-streamed (pools.host.present(): synchronous
// 128-bit loads from host USM for cells below max_all - pools.resident, VRAM ring otherwise, keeping streamed outputs
// bitwise identical to resident): each warp holds 16 query-heads x HD dims in registers and pipelines K and V across
// two buffers (16-16.5 KiB SLM -> 2 WGs/SM on 48 KiB default SLM).  For INT8, all threads cooperatively unpack each
// tile into an 8 KiB XOR-swizzled FP16 staging tile while the opposite K/V tile transfers asynchronously, so both FP16
// and INT8 share the exact same ldsm4 / ldsm4_trans MMA loops with zero register spills.
template <int HD, int G, int KV_MODE>
struct ChunkMqNvFastKernel {
    static_assert((HD == 128 || HD == 256) && (KV_MODE == 0 || KV_MODE == 1), "HD in {128,256}, KV_MODE in {0,1}");
    static constexpr int QB = (G <= 6) ? 8 : (G <= 12) ? 4 : 2;
    static constexpr int QH = QB * G;
    static constexpr int WARPS = (QH + 15) / 16;
    static constexpr int THREADS = WARPS * WARP;
    static constexpr int KT = (HD == 256) ? 16 : 32;
    static constexpr int BUF_BYTES = (KV_MODE == 1) ? (KT * HD) : (KT * HD * 2);
    static constexpr int KV_BYTES = 2 * BUF_BYTES;   // buf 0 = K, buf 1 = V
    static constexpr int H16_HALVES = (KV_MODE == 1) ? (KT * HD) : 1;
    static constexpr int SC_HALVES = (KV_MODE == 1) ? (2 * KT * (HD / KV_Q8_GROUP)) : 1;

    const float* q_all;
    QsaAttnPools pools;
    const int32_t* step_all;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc_all;
    float* part_m_all;
    float* part_l_all;
    int n_slots;
    size_t n_q;
    long long scratch_stride;
    int window;
    sycl::local_accessor<uint8_t, 1> s_kv;
    sycl::local_accessor<sycl::half, 1> s_h16;
    sycl::local_accessor<uint16_t, 1> s_sc;
    sycl::local_accessor<int, 1> snall;

    [[sycl::reqd_work_group_size(1, 1, THREADS), sycl::reqd_sub_group_size(WARP)]] void operator()(
        sycl::nd_item<3> it) const {
#if !STRATA_NV_MMA
        (void) it;
#else
        constexpr int K_STEPS = HD / 16;
        constexpr int N_TILES = HD / 8;
        constexpr int TILES_PER_CHUNK = CHUNK / KT;
        constexpr float kLog2E = 1.4426950408889634f;
        constexpr float kLn2 = 0.6931471805599453f;

        const auto grp = it.get_group();
        const sycl::sub_group sg = it.get_sub_group();
        const size_t z0 = it.get_group(0) * (size_t) QB;
        const int q_here = (int) sycl::min((size_t) QB, n_q - z0);
        const int n_qh = q_here * G;
        const int kvh = (int) it.get_group(1);
        const int first = (int) it.get_group(2);
        const int t = (int) it.get_local_id(2);
        const int lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int slot = kvh * n_slots + first;

        if (t < QB) snall[t] = t < q_here ? step_all[(z0 + (size_t) t) * kStepCount + kStepNKv] : 0;
        sycl::group_barrier(grp);
        int max_all = 0;
        int min_lo_raw = 0x7fffffff;
        for (int qb = 0; qb < q_here; ++qb) {
            max_all = sycl::max(max_all, snall[qb]);
            if (window > 0) min_lo_raw = sycl::min(min_lo_raw, sycl::max(0, snall[qb] - window));
        }
        const int min_lo = (window > 0 && q_here > 0) ? (min_lo_raw & ~(CHUNK - 1)) : 0;
        if (min_lo + first * CHUNK >= max_all) {
            for (int r = t; r < n_qh; r += THREADS) {
                const int qb = r / G, h = r - qb * G;
                const size_t z = z0 + (size_t) qb;
                part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = -FLT_MAX;
                part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = 0.0f;
            }
            return;
        }

        const int rem_cells = max_all - (min_lo + first * CHUNK);
        const int stride_cells = n_slots * CHUNK;
        const int full_chunks = rem_cells / stride_cells;
        const int tail_cells = rem_cells - full_chunks * stride_cells;
        const int last_here = sycl::min(CHUNK, tail_cells);
        const int n_tiles = full_chunks * TILES_PER_CHUNK + (last_here > 0 ? (last_here + KT - 1) / KT : 0);

        const bool has_host = pools.host.present();
        const int host_lim = has_host ? (max_all - pools.resident) : 0;
        const QsaAttnPools hp = host_pools(pools.host);
        const bool ps_pow2 = page_size > 0 && (page_size & (page_size - 1)) == 0;
        const int ps_shift = ps_pow2 ? sycl::ctz(page_size) : 0;
        const int ps_mask = page_size - 1;
        const bool same_page = !has_host && ps_pow2 && page_size >= KT;

        uint8_t* s_kv_raw = s_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
        sycl::half* s_h16_raw = s_h16.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* s_sc_raw = s_sc.template get_multi_ptr<sycl::access::decorated::no>().get();

        auto cell0_of = [&](int ti) -> int {
            const int ch_ord = ti / TILES_PER_CHUNK;
            const int sub = ti - ch_ord * TILES_PER_CHUNK;
            return min_lo + (first + ch_ord * n_slots) * CHUNK + sub * KT;
        };

        auto row_of_cell = [&](int cell, long long tile_row0) -> long long {
            if (cell >= max_all) return -1LL;
            if (same_page) return tile_row0 >= 0 ? tile_row0 + (long long) (cell & (KT - 1)) : -1LL;
            const int pi = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int off = ps_pow2 ? (cell & ps_mask) : (cell - pi * page_size);
            const long long pg = (long long) pools.page_table[pi];
            return pg >= 0 ? (pg * n_kv_heads + kvh) * page_size + off : -1LL;
        };

        auto row_of_cell_host = [&](int cell, bool& is_h) -> long long {
            is_h = false;
            if (cell >= max_all) return -1LL;
            const int pi = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int off = ps_pow2 ? (cell & ps_mask) : (cell - pi * page_size);
            if (cell < host_lim) {
                if (pools.vram_only) return -1LL;
                is_h = true;
                return ((long long) pi * n_kv_heads + kvh) * page_size + off;
            }
            const long long pg = (long long) pools.page_table[pi];
            return pg >= 0 ? (pg * n_kv_heads + kvh) * page_size + off : -1LL;
        };

        auto tile_row0_of = [&](int cell0) -> long long {
            if (!same_page || cell0 >= max_all) return -1LL;
            const long long pg = (long long) pools.page_table[cell0 >> ps_shift];
            return pg >= 0 ? (pg * n_kv_heads + kvh) * page_size + (cell0 & ps_mask) : -1LL;
        };

        auto load_buf = [&](int ti, int is_v) {
            const int cell0 = cell0_of(ti);
            if constexpr (KV_MODE == 0) {
                constexpr int CHUNKS16 = HD / 8;   // 16-byte chunks per FP16 row (32 for HD=256, 16 for HD=128)
                constexpr int TOTAL = KT * CHUNKS16;
                auto* dst_base = reinterpret_cast<sycl::half*>(s_kv_raw + (size_t) is_v * BUF_BYTES);
                if (!has_host) {
                    const long long tile_row0 = tile_row0_of(cell0);
                    const uint16_t* base = is_v ? pools.v_pool : pools.k_pool;
                    for (int idx = t; idx < TOTAL; idx += THREADS) {
                        const int key = idx / CHUNKS16;
                        const int c16 = idx - key * CHUNKS16;
                        const long long rc = row_of_cell(cell0 + key, tile_row0);
                        const bool ok = rc >= 0;
                        const void* src = ok ? static_cast<const void*>(base + rc * HD + c16 * 8)
                                             : static_cast<const void*>(base);
                        const int swz = c16 ^ (key & 7);
                        xe::nv::cp_async_cg(dst_base + (size_t) key * HD + (size_t) swz * 8, src, ok);
                    }
                } else {
                    using u32x4 = sycl::vec<uint32_t, 4>;
                    const uint16_t* d_base = is_v ? pools.v_pool : pools.k_pool;
                    const uint16_t* h_base = is_v ? hp.v_pool : hp.k_pool;
                    for (int idx = t; idx < TOTAL; idx += THREADS) {
                        const int key = idx / CHUNKS16;
                        const int c16 = idx - key * CHUNKS16;
                        bool is_h = false;
                        const long long rc = row_of_cell_host(cell0 + key, is_h);
                        const u32x4 v4 =
                            rc >= 0 ? *reinterpret_cast<const u32x4*>((is_h ? h_base : d_base) + rc * HD + c16 * 8)
                                    : u32x4(0u);
                        const int swz = c16 ^ (key & 7);
                        *reinterpret_cast<u32x4*>(dst_base + (size_t) key * HD + (size_t) swz * 8) = v4;
                    }
                }
            } else {
                constexpr int CHUNKS16 = HD / 16;   // 16-byte chunks per INT8 row (16 for HD=256, 8 for HD=128)
                constexpr int TOTAL = KT * CHUNKS16;
                constexpr int NGRP = HD / KV_Q8_GROUP;
                auto* dst_base = reinterpret_cast<int8_t*>(s_kv_raw + (size_t) is_v * BUF_BYTES);
                uint16_t* sc_base = s_sc_raw + (size_t) is_v * KT * NGRP;
                if (!has_host) {
                    const long long tile_row0 = tile_row0_of(cell0);
                    const int8_t* base = is_v ? pools.v_q : pools.k_q;
                    for (int idx = t; idx < TOTAL; idx += THREADS) {
                        const int key = idx / CHUNKS16;
                        const int c16 = idx - key * CHUNKS16;
                        const long long rc = row_of_cell(cell0 + key, tile_row0);
                        const bool ok = rc >= 0;
                        const void* src = ok ? static_cast<const void*>(base + rc * HD + c16 * 16)
                                             : static_cast<const void*>(base);
                        xe::nv::cp_async_cg(dst_base + (size_t) key * HD + (size_t) c16 * 16, src, ok);
                    }
                    // Asynchronous cp.async.ca transfer of per-cell FP16 scales (8B for HD=256, 4B for HD=128) so scales
                    // overlap completely with Q@K^T / P@V instead of stalling on synchronous DRAM loads.
                    const uint16_t* sc_src = is_v ? pools.v_scale : pools.k_scale;
                    if (t < KT) {
                        const long long rc = row_of_cell(cell0 + t, tile_row0);
                        const bool ok = rc >= 0;
                        const void* src = ok ? static_cast<const void*>(sc_src + rc * NGRP)
                                             : static_cast<const void*>(sc_src);
                        cp_async_ca_attn<NGRP * 2>(sc_base + (size_t) t * NGRP, src, ok);
                    }
                } else {
                    using u32x4 = sycl::vec<uint32_t, 4>;
                    const int8_t* d_base = is_v ? pools.v_q : pools.k_q;
                    const int8_t* h_base = is_v ? hp.v_q : hp.k_q;
                    for (int idx = t; idx < TOTAL; idx += THREADS) {
                        const int key = idx / CHUNKS16;
                        const int c16 = idx - key * CHUNKS16;
                        bool is_h = false;
                        const long long rc = row_of_cell_host(cell0 + key, is_h);
                        const u32x4 v4 =
                            rc >= 0 ? *reinterpret_cast<const u32x4*>((is_h ? h_base : d_base) + rc * HD + c16 * 16)
                                    : u32x4(0u);
                        *reinterpret_cast<u32x4*>(dst_base + (size_t) key * HD + (size_t) c16 * 16) = v4;
                    }
                    const uint16_t* d_sc = is_v ? pools.v_scale : pools.k_scale;
                    const uint16_t* h_sc = is_v ? hp.v_scale : hp.k_scale;
                    if (t < KT) {
                        bool is_h = false;
                        const long long rc = row_of_cell_host(cell0 + t, is_h);
                        if (rc >= 0) {
                            const uint16_t* src = (is_h ? h_sc : d_sc) + rc * NGRP;
#pragma unroll
                            for (int g = 0; g < NGRP; ++g) sc_base[(size_t) t * NGRP + (size_t) g] = src[g];
                        } else {
#pragma unroll
                            for (int g = 0; g < NGRP; ++g) sc_base[(size_t) t * NGRP + (size_t) g] = 0u;
                        }
                    }
                }
            }
        };

        // Issue K[0] cp.async immediately so it overlaps with loading Q fragments into registers!
        if (n_tiles > 0) {
            load_buf(0, 0);
            if (!has_host) xe::nv::cp_async_commit();
        }

        // Load this warp's 16 query-heads x all HD dims into m16n8k16 A fragments once (64 regs for HD=256)
        const size_t q_stride = (size_t) (n_kv_heads * G) * HD;
        const int r0 = warp * 16 + gid;
        const int r1 = warp * 16 + gid + 8;
        const int q_lim0 = r0 < n_qh ? snall[r0 / G] : 0;
        const int q_lim1 = r1 < n_qh ? snall[r1 / G] : 0;
        const int q_lo0 = (window > 0 && r0 < n_qh) ? sycl::max(0, q_lim0 - window) : 0;
        const int q_lo1 = (window > 0 && r1 < n_qh) ? sycl::max(0, q_lim1 - window) : 0;
        uint32_t qa[K_STEPS][4];
        {
            const float* q0 =
                r0 < n_qh ? q_all + (z0 + (size_t) (r0 / G)) * q_stride + (size_t) (kvh * G + (r0 % G)) * HD : nullptr;
            const float* q1 =
                r1 < n_qh ? q_all + (z0 + (size_t) (r1 / G)) * q_stride + (size_t) (kvh * G + (r1 % G)) * HD : nullptr;
#pragma unroll
            for (int kp = 0; kp < K_STEPS; ++kp) {
                const int d_lo = kp * 16 + 2 * tig;
                if (q0) {
                    qa[kp][0] = pack_h2_attn(q0[d_lo], q0[d_lo + 1]);
                    qa[kp][2] = pack_h2_attn(q0[d_lo + 8], q0[d_lo + 9]);
                } else {
                    qa[kp][0] = 0u;
                    qa[kp][2] = 0u;
                }
                if (q1) {
                    qa[kp][1] = pack_h2_attn(q1[d_lo], q1[d_lo + 1]);
                    qa[kp][3] = pack_h2_attn(q1[d_lo + 8], q1[d_lo + 9]);
                } else {
                    qa[kp][1] = 0u;
                    qa[kp][3] = 0u;
                }
            }
        }

        auto unpack_i8_to_h16 = [&](int is_v) {
            if constexpr (KV_MODE == 1) {
                using u32x4 = sycl::vec<uint32_t, 4>;
                constexpr int CHUNKS16 = HD / 16;
                constexpr int TOTAL = KT * CHUNKS16;
                constexpr int NGRP = HD / KV_Q8_GROUP;
                const auto* src_i8 = reinterpret_cast<const int8_t*>(s_kv_raw + (size_t) is_v * BUF_BYTES);
                const uint16_t* sc_base = s_sc_raw + (size_t) is_v * KT * NGRP;
                for (int idx = t; idx < TOTAL; idx += THREADS) {
                    const int key = idx / CHUNKS16;
                    const int c16 = idx - key * CHUNKS16;
                    const int g64 = c16 >> 2;
                    const sycl::half sch = sycl::bit_cast<sycl::half>(sc_base[(size_t) key * NGRP + g64]);
                    const sycl::vec<sycl::half, 2> sc2(sch, sch);
                    const u32x4 u = *reinterpret_cast<const u32x4*>(src_i8 + (size_t) key * HD + (size_t) c16 * 16);
                    const u32x4 h0(i8x2_to_h2_attn(u[0], sc2), i8x2_to_h2_attn(u[0] >> 16, sc2),
                                   i8x2_to_h2_attn(u[1], sc2), i8x2_to_h2_attn(u[1] >> 16, sc2));
                    const u32x4 h1(i8x2_to_h2_attn(u[2], sc2), i8x2_to_h2_attn(u[2] >> 16, sc2),
                                   i8x2_to_h2_attn(u[3], sc2), i8x2_to_h2_attn(u[3] >> 16, sc2));
                    const int swz0 = (c16 * 2) ^ (key & 7);
                    const int swz1 = (c16 * 2 + 1) ^ (key & 7);
                    *reinterpret_cast<u32x4*>(s_h16_raw + (size_t) key * HD + (size_t) swz0 * 8) = h0;
                    *reinterpret_cast<u32x4*>(s_h16_raw + (size_t) key * HD + (size_t) swz1 * 8) = h1;
                }
                sycl::group_barrier(grp);
            }
        };

        float o_acc[N_TILES][4];
#pragma unroll
        for (int n = 0; n < N_TILES; ++n) o_acc[n][0] = o_acc[n][1] = o_acc[n][2] = o_acc[n][3] = 0.0f;
        float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
        const float scale_log2 = scale * kLog2E;

        for (int ti = 0; ti < n_tiles; ++ti) {
            // Issue V[ti] -> buf 1 while waiting for K[ti] in buf 0
            load_buf(ti, 1);
            if (!has_host) {
                xe::nv::cp_async_commit();
                xe::nv::cp_async_wait<1>();
            }
            sycl::group_barrier(grp);

            if constexpr (KV_MODE == 1) unpack_i8_to_h16(0);

            const int cell0 = cell0_of(ti);
            const bool tile_pg_ok = same_page && cell0 < max_all && pools.page_table[cell0 >> ps_shift] >= 0;
            auto cell_ok = [&](int cell) -> bool {
                if (cell >= max_all) return false;
                if (has_host && cell < host_lim) return !pools.vram_only;
                if (same_page) return tile_pg_ok;
                return pools.page_table[ps_pow2 ? (cell >> ps_shift) : (cell / page_size)] >= 0;
            };
            constexpr int NJ = KT / 8;
            float s[NJ][4];

            {
                const auto* ks = (KV_MODE == 0) ? reinterpret_cast<const sycl::half*>(s_kv_raw) : s_h16_raw;
                const int kr_off = (lane >> 4) * 8 + (lane & 7);
                const int kc_half = (lane >> 3) & 1;
#pragma unroll
                for (int j2 = 0; j2 < KT / 16; ++j2) {
                    s[2 * j2][0] = s[2 * j2][1] = s[2 * j2][2] = s[2 * j2][3] = 0.0f;
                    s[2 * j2 + 1][0] = s[2 * j2 + 1][1] = s[2 * j2 + 1][2] = s[2 * j2 + 1][3] = 0.0f;
                    const int kr = j2 * 16 + kr_off;
#pragma unroll
                    for (int kp = 0; kp < K_STEPS; ++kp) {
                        uint32_t kf[4];
                        const int swz = (kp * 2 + kc_half) ^ (kr & 7);
                        xe::nv::ldsm4(kf, xe::nv::smem_addr(ks + (size_t) kr * HD + (size_t) swz * 8));
                        xe::nv::mma_f16<false>(s[2 * j2], qa[kp], kf[0], kf[1]);
                        xe::nv::mma_f16<false>(s[2 * j2 + 1], qa[kp], kf[2], kf[3]);
                    }
                }
            }

            // In-register online softmax (only 2 XOR shuffles, ex2.approx.ftz, zero SLM)
            float x0 = -FLT_MAX, x1 = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int k_even = cell0 + 8 * j + 2 * tig;
                const int k_odd = k_even + 1;
                const bool pg_e = cell_ok(k_even);
                const bool pg_o = cell_ok(k_odd);
                s[j][0] = (pg_e && k_even >= q_lo0 && k_even < q_lim0) ? s[j][0] * scale_log2 : -FLT_MAX;
                s[j][1] = (pg_o && k_odd >= q_lo0 && k_odd < q_lim0) ? s[j][1] * scale_log2 : -FLT_MAX;
                s[j][2] = (pg_e && k_even >= q_lo1 && k_even < q_lim1) ? s[j][2] * scale_log2 : -FLT_MAX;
                s[j][3] = (pg_o && k_odd >= q_lo1 && k_odd < q_lim1) ? s[j][3] * scale_log2 : -FLT_MAX;
                x0 = sycl::fmax(x0, sycl::fmax(s[j][0], s[j][1]));
                x1 = sycl::fmax(x1, sycl::fmax(s[j][2], s[j][3]));
            }
            x0 = sycl::fmax(x0, strata_shfl_xor(sg, x0, 1));
            x0 = sycl::fmax(x0, strata_shfl_xor(sg, x0, 2));
            x1 = sycl::fmax(x1, strata_shfl_xor(sg, x1, 1));
            x1 = sycl::fmax(x1, strata_shfl_xor(sg, x1, 2));
            const float m0_new = sycl::fmax(m0, x0);
            const float m1_new = sycl::fmax(m1, x1);
            const float c0 = (m0 == -FLT_MAX || m0_new == -FLT_MAX) ? 0.0f : ex2_ftz_attn(m0 - m0_new);
            const float c1 = (m1 == -FLT_MAX || m1_new == -FLT_MAX) ? 0.0f : ex2_ftz_attn(m1 - m1_new);
            m0 = m0_new;
            m1 = m1_new;
            float r0s = 0.0f, r1s = 0.0f;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                s[j][0] = (s[j][0] > -FLT_MAX && m0 > -FLT_MAX) ? ex2_ftz_attn(s[j][0] - m0) : 0.0f;
                s[j][1] = (s[j][1] > -FLT_MAX && m0 > -FLT_MAX) ? ex2_ftz_attn(s[j][1] - m0) : 0.0f;
                s[j][2] = (s[j][2] > -FLT_MAX && m1 > -FLT_MAX) ? ex2_ftz_attn(s[j][2] - m1) : 0.0f;
                s[j][3] = (s[j][3] > -FLT_MAX && m1 > -FLT_MAX) ? ex2_ftz_attn(s[j][3] - m1) : 0.0f;
                r0s += s[j][0] + s[j][1];
                r1s += s[j][2] + s[j][3];
            }
            r0s += strata_shfl_xor(sg, r0s, 1);
            r0s += strata_shfl_xor(sg, r0s, 2);
            r1s += strata_shfl_xor(sg, r1s, 1);
            r1s += strata_shfl_xor(sg, r1s, 2);
            l0 = l0 * c0 + r0s;
            l1 = l1 * c1 + r1s;
            if (sycl::any_of_group(sg, c0 != 1.0f || c1 != 1.0f)) {
#pragma unroll
                for (int n = 0; n < N_TILES; ++n) {
                    o_acc[n][0] *= c0;
                    o_acc[n][1] *= c0;
                    o_acc[n][2] *= c1;
                    o_acc[n][3] *= c1;
                }
            }

            // All warps finished reading K[ti] (buf 0 / s_h16) -> issue K[ti+1] -> buf 0 while waiting for V[ti] (buf 1)
            sycl::group_barrier(grp);
            if (ti + 1 < n_tiles) {
                load_buf(ti + 1, 0);
                if (!has_host) {
                    xe::nv::cp_async_commit();
                    xe::nv::cp_async_wait<1>();
                }
            } else if (!has_host) {
                xe::nv::cp_async_wait<0>();
            }
            sycl::group_barrier(grp);

            if constexpr (KV_MODE == 1) unpack_i8_to_h16(1);

            // P @ V directly from in-register P (reads buf 1 for FP16 or s_h16 for INT8)
            {
                const auto* vs = (KV_MODE == 0) ? reinterpret_cast<const sycl::half*>(s_kv_raw + BUF_BYTES) : s_h16_raw;
                const int vr_off = lane & 15;
                const int vc_half = lane >> 4;
#pragma unroll
                for (int kk = 0; kk < KT / 16; ++kk) {
                    const uint32_t pa[4] = {pack_h2_attn(s[2 * kk][0], s[2 * kk][1]),
                                            pack_h2_attn(s[2 * kk][2], s[2 * kk][3]),
                                            pack_h2_attn(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                            pack_h2_attn(s[2 * kk + 1][2], s[2 * kk + 1][3])};
                    const int vr = kk * 16 + vr_off;
#pragma unroll
                    for (int np = 0; np < N_TILES / 2; ++np) {
                        uint32_t vf[4];
                        const int swz = (np * 2 + vc_half) ^ (vr & 7);
                        ldsm4_trans_attn(vf, xe::nv::smem_addr(vs + (size_t) vr * HD + (size_t) swz * 8));
                        xe::nv::mma_f16<false>(o_acc[2 * np], pa, vf[0], vf[1]);
                        xe::nv::mma_f16<false>(o_acc[2 * np + 1], pa, vf[2], vf[3]);
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (r0 < n_qh) {
            const int qb = r0 / G, h = r0 - qb * G;
            const size_t z = z0 + (size_t) qb;
            float* dst0 = part_acc_all + z * (size_t) scratch_stride + ((size_t) slot * G + h) * HD;
#pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                dst0[n * 8 + 2 * tig] = o_acc[n][0];
                dst0[n * 8 + 2 * tig + 1] = o_acc[n][1];
            }
            if (tig == 0) {
                part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = (m0 == -FLT_MAX) ? -FLT_MAX : m0 * kLn2;
                part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = l0;
            }
        }
        if (r1 < n_qh) {
            const int qb = r1 / G, h = r1 - qb * G;
            const size_t z = z0 + (size_t) qb;
            float* dst1 = part_acc_all + z * (size_t) scratch_stride + ((size_t) slot * G + h) * HD;
#pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                dst1[n * 8 + 2 * tig] = o_acc[n][2];
                dst1[n * 8 + 2 * tig + 1] = o_acc[n][3];
            }
            if (tig == 0) {
                part_m_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = (m1 == -FLT_MAX) ? -FLT_MAX : m1 * kLn2;
                part_l_all[z * (size_t) scratch_stride + (size_t) slot * G + h] = l1;
            }
        }
#endif
    }
};

template <int HD, int G, int KV_MODE>
sycl::event launch_chunk_mq_nv_fast(sycl::queue& queue, const float* q_all, const QsaAttnPools pools,
                                    const int32_t* step_all, int n_kv_heads, int page_size, float scale,
                                    float* part_acc_all, float* part_m_all, float* part_l_all, int n_slots, size_t n_q,
                                    long long scratch_stride, int window = 0) {
    using K = ChunkMqNvFastKernel<HD, G, KV_MODE>;
    const size_t n_q_blocks = (n_q + (size_t) K::QB - 1) / (size_t) K::QB;
    return queue.submit([&](sycl::handler& hd) {
        K kern{
            q_all, pools, step_all, n_kv_heads, page_size, scale, part_acc_all, part_m_all, part_l_all, n_slots, n_q,
            scratch_stride, window,
            sycl::local_accessor<uint8_t, 1>(sycl::range<1>((size_t) K::KV_BYTES), hd),
            sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::H16_HALVES), hd),
            sycl::local_accessor<uint16_t, 1>(sycl::range<1>((size_t) K::SC_HALVES), hd),
            sycl::local_accessor<int, 1>(sycl::range<1>((size_t) K::QB), hd),
        };
        hd.parallel_for(
            sycl::nd_range<3>({n_q_blocks, (size_t) n_kv_heads, (size_t) n_slots * K::THREADS}, {1, 1, K::THREADS}),
            kern);
    });
}

// steps_all (with `dense` and `window` as launch_chunk's): only the slots the query's cells reached are read (the others
// hold no cells); null: every slot
template <int HD, int G, bool PREFETCH>
sycl::event launch_merge(sycl::queue& queue, const float* part_acc_all, const float* part_m_all, const float* part_l_all,
                         int n_slots, float* attn_all, size_t n_head, size_t n_q, long long scratch_stride,
                         const int32_t* steps_all = nullptr, bool dense = true, int window = 0, int min_chunk = CHUNK,
                         float* out_m_all = nullptr, float* out_l_all = nullptr) {
    return queue.parallel_for(
        sycl::nd_range<2>({n_q, n_head * HD}, {1, HD}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, HD)]] {
        const size_t y = it.get_group(0);
        int n_chunks = n_slots;
        if (steps_all != nullptr) {
            const int32_t* step = steps_all + y * kStepCount;
            const int n_all = dense ? step[kStepNKv] : step[kStepWidth];
            const int n_ids = n_all - (dense && window > 0 ? sycl::max(0, n_all - window) : 0);
            const int csz = chunk_of(dense, n_ids, n_slots, min_chunk);
            n_chunks = sycl::min(n_slots, (n_ids + csz - 1) / csz);
        }
        const float* part_acc = part_acc_all + y * (size_t) scratch_stride;
        const float* part_m = part_m_all + y * (size_t) scratch_stride;
        const float* part_l = part_l_all + y * (size_t) scratch_stride;
        float* attn = attn_all + y * n_head * HD;
        const int h = (int) it.get_group(1);                 // global query head
        const int kvh = h / G, hl = h % G;
        const int d = (int) it.get_local_id(1);
        float M = -FLT_MAX;
        int c = 0;
        if constexpr (PREFETCH) {
            for (; c + 8 <= n_chunks; c += 8) {
                float maxima[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) maxima[j] = part_m[(kvh * n_slots + c + j) * G + hl];
#pragma unroll
                for (int j = 0; j < 8; ++j) M = sycl::fmax(M, maxima[j]);
            }
        }
        for (; c < n_chunks; ++c) M = sycl::fmax(M, part_m[(kvh * n_slots + c) * G + hl]);
        float L = 0.0f, acc = 0.0f;
        c = 0;
        if constexpr (PREFETCH) {
            for (; c + 8 <= n_chunks; c += 8) {
                float maxima[8], sums[8], values[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int slot = kvh * n_slots + c + j;
                    maxima[j] = part_m[slot * G + hl];
                    if (maxima[j] != -FLT_MAX) {
                        sums[j] = part_l[slot * G + hl];
                        values[j] = part_acc[((size_t) slot * G + hl) * HD + d];
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (maxima[j] == -FLT_MAX) continue;
                    const float w = sycl::native::exp(maxima[j] - M);
                    L = sycl::fma(sums[j], w, L);
                    acc = sycl::fma(values[j], w, acc);
                }
            }
        }
        for (; c < n_chunks; ++c) {
            const int slot = kvh * n_slots + c;
            const float m = part_m[slot * G + hl];
            if (m == -FLT_MAX) continue;
            const float w = sycl::native::exp(m - M);
            L = sycl::fma(part_l[slot * G + hl], w, L);
            acc = sycl::fma(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
        }
        if (out_m_all != nullptr && out_l_all != nullptr) {
            attn[(size_t) h * HD + d] = acc;
            if (d == 0) {
                out_m_all[y * n_head + (size_t) h] = M;
                out_l_all[y * n_head + (size_t) h] = L;
            }
        } else {
            attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
        }
    });
}

// XeStrata-890M: launch_merge with the two launches that follow it in a decode window as its tail: the gate
// (native_qsa_gate_apply's expression on the merged value) and the q8_1 image of the gated rows
// (quantize_q8_1 Decode: a work-group is one head of HD values, whole 32-value blocks, a sub-group each).
// The same arithmetic on the same values, so xq has the three launches' bytes; attn itself is not stored.
template <int HD, int G, bool PREFETCH>
sycl::event launch_merge_gate_q8(sycl::queue& queue, const float* part_acc_all, const float* part_m_all,
                                 const float* part_l_all, int n_slots, size_t n_head, size_t n_q,
                                 long long scratch_stride, const float* q_full, uint8_t* xq,
                                 const int32_t* steps_all = nullptr, bool dense = true, int window = 0,
                                 int min_chunk = CHUNK) {
    return queue.parallel_for(
        sycl::nd_range<2>({n_q, n_head * HD}, {1, HD}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, HD), sycl::reqd_sub_group_size(WARP)]] {
        const size_t y = it.get_group(0);
        int n_chunks = n_slots;
        if (steps_all != nullptr) {
            const int32_t* step = steps_all + y * kStepCount;
            const int n_all = dense ? step[kStepNKv] : step[kStepWidth];
            const int n_ids = n_all - (dense && window > 0 ? sycl::max(0, n_all - window) : 0);
            const int csz = chunk_of(dense, n_ids, n_slots, min_chunk);
            n_chunks = sycl::min(n_slots, (n_ids + csz - 1) / csz);
        }
        const float* part_acc = part_acc_all + y * (size_t) scratch_stride;
        const float* part_m = part_m_all + y * (size_t) scratch_stride;
        const float* part_l = part_l_all + y * (size_t) scratch_stride;
        const int h = (int) it.get_group(1);                 // global query head
        const int kvh = h / G, hl = h % G;
        const int d = (int) it.get_local_id(1);
        float M = -FLT_MAX;
        int c = 0;
        if constexpr (PREFETCH) {
            for (; c + 8 <= n_chunks; c += 8) {
                float maxima[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) maxima[j] = part_m[(kvh * n_slots + c + j) * G + hl];
#pragma unroll
                for (int j = 0; j < 8; ++j) M = sycl::fmax(M, maxima[j]);
            }
        }
        for (; c < n_chunks; ++c) M = sycl::fmax(M, part_m[(kvh * n_slots + c) * G + hl]);
        float L = 0.0f, acc = 0.0f;
        c = 0;
        if constexpr (PREFETCH) {
            for (; c + 8 <= n_chunks; c += 8) {
                float maxima[8], sums[8], values[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int slot = kvh * n_slots + c + j;
                    maxima[j] = part_m[slot * G + hl];
                    if (maxima[j] != -FLT_MAX) {
                        sums[j] = part_l[slot * G + hl];
                        values[j] = part_acc[((size_t) slot * G + hl) * HD + d];
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (maxima[j] == -FLT_MAX) continue;
                    const float w = sycl::native::exp(maxima[j] - M);
                    L = sycl::fma(sums[j], w, L);
                    acc = sycl::fma(values[j], w, acc);
                }
            }
        }
        for (; c < n_chunks; ++c) {
            const int slot = kvh * n_slots + c;
            const float m = part_m[slot * G + hl];
            if (m == -FLT_MAX) continue;
            const float w = sycl::native::exp(m - M);
            L = sycl::fma(part_l[slot * G + hl], w, L);
            acc = sycl::fma(part_acc[((size_t) slot * G + hl) * HD + d], w, acc);
        }
        const float a = L > 0.0f ? acc / L : 0.0f;
        // the gate: the head's second half of q_full
        const size_t head = y * n_head + (size_t) h;
        const float raw = q_full[head * 2 * HD + HD + (size_t) d];
        const float sigmoid = 1.0f / (1.0f + sycl::exp(-raw));
        const float o = a * sigmoid;
        // the q8_1 block of the 32 values of this sub-group (q8act::Ggml / Q81Rule::Decode)
        const sycl::sub_group sg = it.get_sub_group();
        const float amax = warp_max(sg, sycl::fabs(o));
        const float sum = warp_sum(sg, o);
        const float ds = q8act::Ggml::scale(amax);
        const int8_t qv = q8act::Ggml::value(o, ds, 0.0f, amax);
        const size_t i = head * HD + (size_t) d;
        uint8_t* const block = xq + (i / 32) * 36;
        reinterpret_cast<int8_t*>(block + 4)[i % 32] = qv;
        if (i % 32 == 0)
            *reinterpret_cast<sycl::half2*>(block) = sycl::half2(sycl::half(ds), sycl::half(q8act::finite(sum)));
    });
}

// The work-groups a KV head's cells are spread over (a slot each; chunk c to slot c % slots, in turn): every chunk its
// own unless the chunks are at least twice what the GPU's compute units hold (8 groups a unit, all queries' and KV
// heads' together), then that many slots, each reading its chunks in turn, and the merge reads fewer partials.  The
// RTX 4070 (46 units) at a 32K context (2026-10-27): 516 chunks a KV head to 92 slots, Qwen3.5-9B's decode 64.6 ->
// 67.6 tok/s; the B70 (256 units) keeps one a chunk (with 512 slots for 516 chunks its decode was 0.8% slower).
inline int slots_for(sycl::queue& q, int64_t cap, int nkv, size_t n_q) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    const int64_t cu = (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>();
    const int64_t want = std::max<int64_t>(1, cu * 8 / std::max<int64_t>(1, (int64_t) nkv * (int64_t) n_q));
    return (int) (chunks >= 2 * want ? want : chunks);
}

int kv_mode_of(const QsaAttnPools& pools) {
    if (pools.k_i4r != nullptr) return 5;
    if (pools.k_tc != nullptr) return 4;
    return pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3 : (pools.k_q != nullptr ? 1 : 0));
}

template <int HD, int G, bool LOOP, bool PERCELL, bool ROWS>
void launch_kv_form(int kv_mode, int nc, sycl::queue& queue, const float* q, const QsaAttnPools& pools, const int32_t* ids,
               const int32_t* steps, int nkv, int ps, float scale, float* part_acc, float* part_m, float* part_l,
               int n_slots, size_t n_q, int cap, long long stride, int window, int kv_div,
               int min_chunk, const QsaAttnPoolsRows& rows) {
    constexpr int N8 = PERCELL ? 2 : 8, N4 = PERCELL ? 2 : 4;   // the per-cell form has no cells-a-step forms
    if (kv_mode == 5) launch_chunk<HD, G, 5, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else if (kv_mode == 4) launch_chunk<HD, G, 4, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else if (kv_mode == 3) launch_chunk<HD, G, 3, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else if (kv_mode == 2) launch_chunk<HD, G, 2, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else if (kv_mode == 1) launch_chunk<HD, G, 1, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else if (nc == 8) launch_chunk<HD, G, 0, LOOP, N8, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else if (nc == 4) launch_chunk<HD, G, 0, LOOP, N4, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
    else launch_chunk<HD, G, 0, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
}

template <int HD, int G, bool LOOP>
void launch_kv(int kv_mode, int nc, sycl::queue& queue, const float* q, const QsaAttnPools& pools, const int32_t* ids,
               const int32_t* steps, int nkv, int ps, float scale, float* part_acc, float* part_m, float* part_l,
               int n_slots, size_t n_q, int cap, long long stride, int window, int kv_div, int min_chunk, bool percell,
               const QsaAttnPoolsRows& rows) {
    const auto go = [&]<bool CELL, bool ROWS>() {
        launch_kv_form<HD, G, LOOP, CELL, ROWS>(kv_mode, nc, queue, q, pools, ids, steps, nkv, ps, scale, part_acc,
                                                part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk,
                                                rows);
    };
    if (rows.n > 0) { if (percell) go.template operator()<true, true>(); else go.template operator()<false, true>(); }
    else if (percell) go.template operator()<true, false>();
    else go.template operator()<false, false>();
}

// The decode attention's form on a GPU, for a shape (head_dim, query heads per KV head): the cells a step of the fp16
// score loop takes (NC) and the ways a KV head's query heads are split over work-groups (each reading the KV head's
// cells).  2 and 1 unless qsa_dense_attn_tune timed this GPU and shape.  NC 2, 4 and 8 are not the same on every GPU
// (Qwen3.5-9B's 32K decode, 2026-10-27: the RX 9060 XT 38.9 / 40.2 / 40.5 tok/s, the RTX 4070 67.7 / 67.4 / 64.0, the
// B70 43.1 / 42.9 / 40.3).  The split puts more work-groups on a short context, where one group a KV head leaves the
// GPU idle: PLaMo 3 Translate 0.8B (16 heads on 1 KV head) decoded 343 -> 504 tok/s after 64 cells on the B70 split 4
// ways, 567 -> 593 on the RTX 4070; past a few ways the cells read again cost more than the groups gain (16 ways: 430
// against 451 tok/s at 12K cells on the B70), and the 2B (6 heads a KV head) took 2 ways (2026-11-09).
struct Form {
    int nc = 2, split = 1, min_chunk = 16;   // min_chunk: chunk_of's
};
template <int HD, int G>
core::PerDevice<Form>& form_store() {
    static core::PerDevice<Form> store;
    return store;
}
template <int HD, int G>
Form form_of(sycl::queue& q) {
    Form f = form_store<HD, G>().get(q.get_device(), [] { return Form{}; });
    if (const char* e = strata::env_get("QSA_NC")) {   // 2, 4 or 8 over the timed choice (the parity test, --bench)
        const long v = std::strtol(e, nullptr, 10);
        if (v == 2 || v == 4 || v == 8) f.nc = (int) v;
    }
    if (const char* e = strata::env_get("QSA_SPLIT")) {   // the ways over the timed choice (A/B), one that divides G
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 1 && G % v == 0) f.split = (int) v;
    }
    if (const char* e = strata::env_get("QSA_MIN_CHUNK")) {   // the least cells a chunk (64: whole chunks), A/B
        const long v = std::strtol(e, nullptr, 10);
        if (v >= 4 && v <= CHUNK) f.min_chunk = (int) v;
    }
    return f;
}

// Whether the merge reads eight slots' partials into registers before it folds them (the same fold order, the same
// bits): timed once for a device and a head count, on partials of its own and on a queue of its own, since the
// callers' queues are recording a graph when the decode windows first come here.  Below 8 slots the two forms are one.
// One timing serves every slot count: the forms' ratio held from 33 to 640 slots on the B70 (4.0 / 2.7 us to 38.2 /
// 19.2) and from 23 to 184 on the RTX 4070 (2.3 / 2.2 to 6.2 / 5.3), and a timing a slot count put 1 to 3% of a
// 256-token decode into the windows' capture.
// The B70 at a 32K context (2026-11-14): Ornith-1.5's window 22.53 -> 21.77 ms, Qwen3.8-Flash-Next's drafts 5.06 ->
// 4.63 ms a round; the RTX 4070 the same within its noise.
template <int HD, int G>
bool merge_prefetch(sycl::queue& queue, int n_slots, size_t n_head) {
    if (n_slots < 8) return false;
    static core::TimedCache<sycl::device, int, bool> choices;
    const int key = (int) n_head;
    n_slots = std::max(n_slots, 64);
    if (const auto cached = choices.get(queue.get_device(), key)) return *cached;
    if (core::timing_depth != 0) return false;
    const auto disk_key = core::tune_fields({HD, G, (int64_t) n_head});
    int64_t val[1]{};
    if (core::probe_load(queue, "probe.attn_merge", disk_key, val) && (val[0] == 0 || val[0] == 1))
        return choices.put(queue.get_device(), key, val[0] != 0);
    sycl::queue probe(queue.get_context(), queue.get_device(), sycl::property::queue::in_order{});
    const size_t n_ml = (size_t) n_slots * n_head, n_acc = n_ml * HD;
    float* acc = sycl::malloc_device<float>(n_acc, probe);
    float* m = sycl::malloc_device<float>(n_ml, probe);
    float* l = sycl::malloc_device<float>(n_ml, probe);
    float* out = sycl::malloc_device<float>(n_head * HD, probe);
    bool pick = false;
    if (acc && m && l && out) {
        probe.fill(acc, 0.01f, n_acc);
        probe.fill(m, 0.5f, n_ml);
        probe.fill(l, 1.0f, n_ml).wait_and_throw();
        const auto run = [&](bool prefetch) {
            for (int i = 0; i < 8; ++i) {
                if (prefetch) launch_merge<HD, G, true>(probe, acc, m, l, n_slots, out, n_head, 1, 0);
                else launch_merge<HD, G, false>(probe, acc, m, l, n_slots, out, n_head, 1, 0);
            }
            return true;
        };
        const auto measured = core::timed_choice({{[&] { return run(false); }}, {[&] { return run(true); }}},
                                                 [&] { probe.wait_and_throw(); }, 5, 1.05, 0.005);
        pick = measured.pick == 1;
        core::probe_save(queue, "probe.attn_merge", disk_key, pick ? "1" : "0");
        std::fprintf(stderr, "xestrata: attention merge %s (%d slots, %zu heads of %d; %.1f / %.1f us)\n",
                     pick ? "prefetch" : "plain", n_slots, n_head, HD, measured.seconds[0] * 1e6 / 8,
                     measured.seconds[1] * 1e6 / 8);
    }
    for (float* x : {acc, m, l, out})
        if (x) sycl::free(x, probe);
    return choices.put(queue.get_device(), key, pick);
}

// Whether a work-item takes one cell and all its head products (PERCELL) instead of the sub-groups' butterflies: the
// same products in another FP32 addition order.  Timed once for a device, a pool format (FP16, or the int8 codes for
// every quantized format) and a class of cell counts, on pools of its own and on a queue of its own (the callers'
// queues are recording a graph when the decode windows first come here); taken only where the whole attention is a
// quarter faster and its output within 1e-4 of the output's scale (upstream's parity line).  A quarter, not a tenth:
// the form changes the answer's bits, and a choice near the line would differ from start to start (the RTX 4070 timed
// 112.4 / 100.4 us on FP16 pools of 8192 cells, and its window did not change).  The RX 9060 XT at a 32K
// context (2026-11-14, Qwen3.6-35B-A3B, int8 pools): the window 44.03 -> 35.75 ms, 65.3 -> 82.3 tok/s; the B70 and
// the RTX 4070 are slower with it (the B70's Qwen3.8-Flash-Next window 17.19 -> 17.39 ms, the RTX 4070's Ornith-1.5
// 38.51 -> 39.63 ms) and keep the sub-groups.
template <int HD, int G>
bool percell_pick(sycl::queue& queue, int kv_mode, int64_t cap, const QsaShapes& s, int nc, int split, int min_chunk) {
    using Key = std::tuple<int, int64_t, int, int>;
    static core::TimedCache<sycl::device, Key, bool> choices;
    const bool i8 = kv_mode != 0;
    const Key key{i8 ? 1 : 0, core::timed_key_class(cap), (int) s.n_head, split};
    if (const auto cached = choices.get(queue.get_device(), key)) return *cached;
    if (core::timing_depth != 0 || s.page_size <= 0) return false;
    const auto disk_key = core::tune_fields({HD, G, i8, core::timed_key_class(cap), s.n_head, split});
    int64_t val[1]{};
    if (core::probe_load(queue, "probe.attn_percell", disk_key, val) && (val[0] == 0 || val[0] == 1))
        return choices.put(queue.get_device(), key, val[0] != 0);
    sycl::queue probe(queue.get_context(), queue.get_device(), sycl::property::queue::in_order{});
    const int64_t ps = s.page_size, pages = (std::min<int64_t>(cap, 32768) + ps - 1) / ps, cells = pages * ps;
    const int nkv = (int) s.n_head_kv * split;
    const size_t rows = (size_t) (pages * s.n_head_kv * ps), heads = (size_t) s.n_head * HD;
    const size_t n_scratch = (size_t) qsa_decode_attn_scratch_floats(cells, s);
    std::vector<void*> owned;
    const auto take = [&](size_t bytes) { void* x = sycl::malloc_device(bytes, probe); owned.push_back(x); return x; };
    QsaAttnPools pools;
    bool ok = true;
    if (i8) {
        auto* kq = static_cast<int8_t*>(take(rows * HD));
        auto* vq = static_cast<int8_t*>(take(rows * HD));
        auto* ks = static_cast<uint16_t*>(take(rows * (HD / KV_Q8_GROUP) * 2));
        auto* vs = static_cast<uint16_t*>(take(rows * (HD / KV_Q8_GROUP) * 2));
        ok = kq && vq && ks && vs;
        if (ok) {
            probe.fill(reinterpret_cast<uint32_t*>(kq), 0x10101010u, (rows * HD) / 4u);
            probe.fill(reinterpret_cast<uint32_t*>(vq), 0x10101010u, (rows * HD) / 4u);
            probe.fill(reinterpret_cast<uint32_t*>(ks), 0x1c001c00u, (rows * (HD / KV_Q8_GROUP)) / 2u);   // 2^-8: 16 codes are 0.0625
            probe.fill(reinterpret_cast<uint32_t*>(vs), 0x1c001c00u, (rows * (HD / KV_Q8_GROUP)) / 2u);
        }
        pools.k_q = kq; pools.v_q = vq; pools.k_scale = ks; pools.v_scale = vs;
    } else {
        auto* k = static_cast<uint16_t*>(take(rows * HD * 2));
        auto* v = static_cast<uint16_t*>(take(rows * HD * 2));
        ok = k && v;
        if (ok) {
            probe.fill(k, (uint16_t) 0x2c00, rows * HD);   // 0.0625: moderate scores
            probe.fill(v, (uint16_t) 0x2c00, rows * HD);
        }
        pools.k_pool = k; pools.v_pool = v;
    }
    auto* table = static_cast<int32_t*>(take((size_t) pages * sizeof(int32_t)));
    auto* step = static_cast<int32_t*>(take(kStepCount * sizeof(int32_t)));
    auto* qv = static_cast<float*>(take(heads * sizeof(float)));
    auto* scratch = static_cast<float*>(take(n_scratch * sizeof(float)));
    auto* attn = static_cast<float*>(take(heads * sizeof(float)));
    ok = ok && table && step && qv && scratch && attn;
    bool pick = false;
    if (ok) {
        std::vector<int32_t> pt((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) pt[(size_t) i] = (int32_t) i;
        int32_t hs[kStepCount];
        qsa_step_fill(hs, cells - 1, s);
        probe.fill(qv, 0.01f, heads);
        probe.memcpy(table, pt.data(), pt.size() * sizeof(int32_t));
        probe.memcpy(step, hs, sizeof(hs)).wait_and_throw();
        pools.page_table = table;
        const int n_slots = slots_for(probe, cells, nkv, 1);
        float* part_m = scratch + (size_t) n_slots * s.n_head * HD;
        float* part_l = part_m + (size_t) n_slots * s.n_head;
        const float scale = 1.0f / std::sqrt((float) HD);
        const int mode = i8 ? 1 : 0;
        const auto run = [&](bool cell) {
            if (n_slots < (cells + CHUNK - 1) / CHUNK)
                launch_kv<HD, G, true>(mode, nc, probe, qv, pools, nullptr, step, nkv, ps, scale, scratch, part_m, part_l,
                                       n_slots, 1, (int) cells, 0, 0, split, min_chunk, cell, {});
            else
                launch_kv<HD, G, false>(mode, nc, probe, qv, pools, nullptr, step, nkv, ps, scale, scratch, part_m, part_l,
                                        n_slots, 1, (int) cells, 0, 0, split, min_chunk, cell, {});
            launch_merge<HD, G, false>(probe, scratch, part_m, part_l, n_slots, attn, (size_t) s.n_head, 1, 0, step, true,
                                       0, min_chunk);
            return true;
        };
        std::vector<float> base(heads), cand(heads);
        run(false);
        probe.memcpy(base.data(), attn, heads * sizeof(float)).wait_and_throw();
        run(true);
        probe.memcpy(cand.data(), attn, heads * sizeof(float)).wait_and_throw();
        float diff = 0.0f, out_scale = 0.0f;
        bool finite = true;
        for (size_t i = 0; i < heads; ++i) {
            finite = finite && std::isfinite(base[i]) && std::isfinite(cand[i]);
            diff = std::max(diff, std::fabs(base[i] - cand[i]));
            out_scale = std::max(out_scale, std::fabs(base[i]));
        }
        if (finite && diff <= 1e-4f * out_scale) {
            const auto measured = core::timed_choice({{[&] { return run(false); }}, {[&] { return run(true); }}},
                                                     [&] { probe.wait_and_throw(); }, 5, 1.25, 0.005);
            pick = measured.pick == 1;
            std::fprintf(stderr, "xestrata: attention cells %s (%s pools, %lld cells, %lld heads of %d; %.1f / %.1f us, "
                                 "difference %.3g)\n", pick ? "per work-item" : "per sub-group", i8 ? "int8" : "FP16",
                         (long long) cells, (long long) s.n_head, HD, measured.seconds[0] * 1e6,
                         measured.seconds[1] * 1e6, diff);
        }
    }
    for (void* x : owned)
        if (x) sycl::free(x, probe);
    if (ok) core::probe_save(queue, "probe.attn_percell", disk_key, pick ? "1" : "0");
    return choices.put(queue.get_device(), key, pick);
}

// G: the query heads a work-group takes, the KV head's own split `split` ways
template <int HD, int G>
void run_shape(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* scratch, float* attn, size_t n_q, long long stride, void* stream,
               int window, int nc, int split, int min_chunk = CHUNK, const QsaAttnPoolsRows& row_pools = {},
               float* out_m = nullptr, float* out_l = nullptr,
               const float* q_full = nullptr, uint8_t* xq = nullptr) {
    const int kv_mode = kv_mode_of(pools);
    auto& queue = queue_for(stream);
    const int nkv = (int) s.n_head_kv * split, ps = (int) s.page_size;
    constexpr bool kMqInst = (HD == 256 && (G == 12 || G == 8 || G == 6 || G == 4)) ||
                             (HD == 128 && (G == 16 || G == 10 || G == 8 || G == 6));
    if constexpr (kMqInst) {
        const bool use_nv = qsa_xe::nv_mma_attn_ok(queue);
        const bool allow_dense_mq =
            (ids == nullptr && row_pools.n == 0 && pools.tree_mask == nullptr && n_q > 1 && split == 1 && window >= 0);
        const bool allow_sel_mq =
            (!use_nv && ids != nullptr && row_pools.n == 0 && pools.tree_mask == nullptr &&
             (n_q >= 4 && (kv_mode == 0 || kv_mode == 1)) && split == 1 && window == 0);
        if (allow_dense_mq || allow_sel_mq) {
            const bool use_nv_fast = use_nv && (kv_mode == 0 || kv_mode == 1);
            const bool use_dp4a_mq = !use_nv && (kv_mode == 0 || kv_mode == 1 || kv_mode == 5);
            const int dp4a_sg = xe::has_sub_group(queue.get_device(), 16) ? 16 : 32;
            const int qb = use_nv_fast  ? ((G <= 6) ? 8 : (G <= 12) ? 4 : 2)
                         : use_nv       ? ((G <= 8) ? 8 : (G <= 12) ? 4 : 2)
                         : use_dp4a_mq  ? ((dp4a_sg == 16) ? ((G <= 4) ? 8 : (G <= 8) ? 4 : 2)
                                                           : ((G <= 4) ? 4 : (G <= 8) ? 2 : 1))
                                        : ((G <= 4) ? 8 : (G <= 6) ? 4 : 2);
            const size_t n_q_blocks = (n_q + (size_t) qb - 1) / (size_t) qb;
            const int64_t eff_cap =
                (!allow_sel_mq && window > 0) ? std::min<int64_t>(cap, (int64_t) window + (int64_t) n_q + CHUNK) : cap;
            int n_slots = slots_for(queue, eff_cap, nkv, n_q_blocks);
            if (use_dp4a_mq) {
                // Amortize merge partial traffic across multiple chunks per WG while keeping the device saturated
                // (~0.5 WGs/CU -> 128 WGs on a 256-CU discrete GPU, 16 WGs on a 32-CU iGPU).
                const int64_t chunks = (eff_cap + CHUNK - 1) / CHUNK;
                const int64_t cu = (int64_t) queue.get_device().get_info<sycl::info::device::max_compute_units>();
                const int64_t target_wgs = std::max<int64_t>(1, (cu + 1) / 2);
                const int64_t want =
                    std::max<int64_t>(1, target_wgs / std::max<int64_t>(1, (int64_t) nkv * (int64_t) n_q_blocks));
                n_slots = (int) (chunks >= 2 * want ? want : chunks);
            }
            float* part_acc = scratch;
            float* part_m = scratch + (size_t) n_slots * s.n_head * HD;
            float* part_l = part_m + (size_t) n_slots * s.n_head;
            const float scale = 1.0f / std::sqrt((float) HD);
            if (use_nv) {
                if (kv_mode == 5)
                    launch_chunk_mq_nv<HD, G, 5>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                                 n_slots, n_q, stride, window);
                else if (kv_mode == 4)
                    launch_chunk_mq_nv<HD, G, 4>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                                 n_slots, n_q, stride, window);
                else if (kv_mode == 3)
                    launch_chunk_mq_nv<HD, G, 3>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                                 n_slots, n_q, stride, window);
                else if (kv_mode == 2)
                    launch_chunk_mq_nv<HD, G, 2>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                                 n_slots, n_q, stride, window);
                else if (kv_mode == 1)
                    launch_chunk_mq_nv_fast<HD, G, 1>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                                      n_slots, n_q, stride, window);
                else
                    launch_chunk_mq_nv_fast<HD, G, 0>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                                      n_slots, n_q, stride, window);
            } else if (use_dp4a_mq) {
                auto dispatch_dp4a = [&](auto kv_tag, auto sel_tag) {
                    constexpr int KM = decltype(kv_tag)::value;
                    constexpr bool IS_SEL = decltype(sel_tag)::value;
                    if (dp4a_sg == 16)
                        launch_chunk_mq_dp4a<HD, G, KM, IS_SEL, 16>(queue, q, pools, ids, steps, nkv, ps, scale,
                                                                    part_acc, part_m, part_l, n_slots, n_q, (int) cap,
                                                                    stride, window);
                    else
                        launch_chunk_mq_dp4a<HD, G, KM, IS_SEL, 32>(queue, q, pools, ids, steps, nkv, ps, scale,
                                                                    part_acc, part_m, part_l, n_slots, n_q, (int) cap,
                                                                    stride, window);
                };
                if (kv_mode == 5) {
                    if (allow_sel_mq) dispatch_dp4a(std::integral_constant<int, 5>{}, std::true_type{});
                    else dispatch_dp4a(std::integral_constant<int, 5>{}, std::false_type{});
                } else if (kv_mode == 1) {
                    if (allow_sel_mq) dispatch_dp4a(std::integral_constant<int, 1>{}, std::true_type{});
                    else dispatch_dp4a(std::integral_constant<int, 1>{}, std::false_type{});
                } else {
                    if (allow_sel_mq) dispatch_dp4a(std::integral_constant<int, 0>{}, std::true_type{});
                    else dispatch_dp4a(std::integral_constant<int, 0>{}, std::false_type{});
                }
            } else {
                if (kv_mode == 5)
                    launch_chunk_mq<HD, G, 5>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                              n_q, stride, window);
                else if (kv_mode == 4)
                    launch_chunk_mq<HD, G, 4>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                              n_q, stride, window);
                else if (kv_mode == 3)
                    launch_chunk_mq<HD, G, 3>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                              n_q, stride, window);
                else
                    launch_chunk_mq<HD, G, 2>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                              n_q, stride, window);
            }
            static const int merge_mode = strata::env_auto("ATTN_MERGE_PREFETCH");
            const bool prefetch = merge_mode >= 0 ? merge_mode == 1 : merge_prefetch<HD, G>(queue, n_slots, (size_t) s.n_head);
            const int32_t* merge_steps = (!allow_sel_mq && window > 0) ? nullptr : steps;
            const bool merge_dense = !allow_sel_mq;
            const auto e = xq != nullptr
                ? (prefetch
                    ? launch_merge_gate_q8<HD, G, true>(queue, part_acc, part_m, part_l, n_slots, (size_t) s.n_head,
                                                        n_q, stride, q_full, xq, merge_steps, merge_dense, 0, CHUNK)
                    : launch_merge_gate_q8<HD, G, false>(queue, part_acc, part_m, part_l, n_slots, (size_t) s.n_head,
                                                         n_q, stride, q_full, xq, merge_steps, merge_dense, 0, CHUNK))
                : (prefetch
                    ? launch_merge<HD, G, true>(queue, part_acc, part_m, part_l, n_slots, attn, (size_t) s.n_head, n_q,
                                                stride, merge_steps, merge_dense, 0, CHUNK, out_m, out_l)
                    : launch_merge<HD, G, false>(queue, part_acc, part_m, part_l, n_slots, attn, (size_t) s.n_head, n_q,
                                                 stride, merge_steps, merge_dense, 0, CHUNK, out_m, out_l));
            if (!stream) core::Runtime::get().wait(e, "qsa_decode_attn");
            return;
        }
    }
    // a batch window's rows keep one row's slot count, so each row's sums are its own 1-row call's bits
    const int n_slots = slots_for(queue, cap, nkv, row_pools.n > 0 ? 1 : n_q);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_slots * s.n_head * HD;
    float* part_l = part_m + (size_t) n_slots * s.n_head;
    const float scale = 1.0f / std::sqrt((float) HD);
    const QsaAttnPoolsRows pools_rows = row_pools;
    static const int cell_mode = strata::env_auto("QSA_PERCELL");
    const bool percell = cell_mode >= 0 ? cell_mode == 1 : percell_pick<HD, G>(queue, kv_mode, cap, s, nc, split, min_chunk);
    if (n_slots < (cap + CHUNK - 1) / CHUNK)
        launch_kv<HD, G, true>(kv_mode, nc, queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l,
                               n_slots, n_q, (int) cap, stride, window, split, min_chunk, percell, pools_rows);
    else
        launch_kv<HD, G, false>(kv_mode, nc, queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l,
                                n_slots, n_q, (int) cap, stride, window, split, min_chunk, percell, pools_rows);
    // The merge's form: with XESTRATA_ATTN_MERGE_PREFETCH unset or auto, the one merge_prefetch timed for this device
    // and slot count.
    auto merge = [&](bool prefetch, size_t rows) {
        if (xq != nullptr) {
            return prefetch
                ? launch_merge_gate_q8<HD, G, true>(queue, part_acc, part_m, part_l, n_slots, (size_t) s.n_head, rows,
                                                    stride, q_full, xq, steps, ids == nullptr, window, min_chunk)
                : launch_merge_gate_q8<HD, G, false>(queue, part_acc, part_m, part_l, n_slots, (size_t) s.n_head, rows,
                                                     stride, q_full, xq, steps, ids == nullptr, window, min_chunk);
        }
        return prefetch
            ? launch_merge<HD, G, true>(queue, part_acc, part_m, part_l, n_slots, attn, (size_t) s.n_head, rows,
                                        stride, steps, ids == nullptr, window, min_chunk, out_m, out_l)
            : launch_merge<HD, G, false>(queue, part_acc, part_m, part_l, n_slots, attn, (size_t) s.n_head, rows,
                                         stride, steps, ids == nullptr, window, min_chunk, out_m, out_l);
    };
    static const int merge_mode = strata::env_auto("ATTN_MERGE_PREFETCH");
    const bool prefetch = merge_mode >= 0 ? merge_mode == 1 : merge_prefetch<HD, G>(queue, n_slots, (size_t) s.n_head);
    const auto e = merge(prefetch, n_q);
    if (!stream) core::Runtime::get().wait(e, "qsa_decode_attn");
}

}  // namespace
}  // namespace strata::kernels
