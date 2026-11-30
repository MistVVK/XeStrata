// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_decode_attn_parts.hpp - qsa_decode_attn.cpp's kernels and their launches (run_shape), shared
// by qsa_decode_attn.cpp and qsa_decode_attn_part1..3.cpp: each part instantiates run_shape for its (HD, GS) pairs
// (STRATA_QSA_SHAPES_<n>), so that no one source's compile for every target is the build's longest chain
// (qsa_decode_attn.cpp alone took 1,919 s of a contrib package's 18 targets, 28-thread host, 2026-11-26).  How the
// attention works: qsa_decode_attn.cpp.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "kv_tcq_parts.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    int split, int min_chunk, const QsaAttnPoolsRows& row_pools, float* out_m, float* out_l
// run_shape<HD, GS> of the part the pair is in
template <int HD, int GS>
void shape(STRATA_QSA_SHAPE_PARAMS);
#define STRATA_QSA_DECLARE(HD, GS) template <> void shape<HD, GS>(STRATA_QSA_SHAPE_PARAMS);
STRATA_QSA_SHAPES_1(STRATA_QSA_DECLARE)
STRATA_QSA_SHAPES_2(STRATA_QSA_DECLARE)
STRATA_QSA_SHAPES_3(STRATA_QSA_DECLARE)
#undef STRATA_QSA_DECLARE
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
    for (int o = 16; o > 0; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float warp_max(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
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
        r8[i] = (hi ? part[i + 8] : part[i]) + sycl::permute_group_by_xor(sg, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + sycl::permute_group_by_xor(sg, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + sycl::permute_group_by_xor(sg, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi2 ? r2[0] : r2[1], 2);
    return r1 + sycl::permute_group_by_xor(sg, r1, 1);
}
// reduce12 for G <= 4 heads: the same pairing order (xor 16, 8, 4, 2, 1), so the same sums bit for bit, in 6 shuffles
// instead of 16.  Lane l ends holding head head_of_lane4(l); the 8 lanes l & ~7 .. l | 7 agree.
inline float reduce4(const sycl::sub_group& sg, const float (&part)[4], int lane) {
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 16) != 0;
        r2[i] = (hi ? part[i + 2] : part[i]) + sycl::permute_group_by_xor(sg, hi ? part[i] : part[i + 2], 16);
    }
    const bool hi8 = (lane & 8) != 0;
    float r = (hi8 ? r2[1] : r2[0]) + sycl::permute_group_by_xor(sg, hi8 ? r2[0] : r2[1], 8);
    r += sycl::permute_group_by_xor(sg, r, 4);
    r += sycl::permute_group_by_xor(sg, r, 2);
    return r + sycl::permute_group_by_xor(sg, r, 1);
}
inline int head_of_lane4(int lane) { return ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1); }
inline int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// The host copy (KV streaming) as attention pools: the same fields, so the loads below read it with the one code
// path. Its page table is unused (the host row is the identity layout, computed where the cell is mapped).
inline QsaAttnPools host_pools(const KvHostPools& h) {
    QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q;
    p.k_scale = h.k_scale; p.v_scale = h.v_scale; p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    return p;
}

// One V element of pool row `row`, dimension `d` (the value loop's own work-item), per KV format.
// tab: the trellis code's codebook in local memory (KV_MODE 4; the kernel fills it), else null
template <int HD, int KV_MODE>
inline float load_v1(const QsaAttnPools& p, long long row, int d, const float* tab, int ring) {
    if constexpr (KV_MODE == 0) {
        return h2f(p.v_pool[row * HD + d]);
    } else if constexpr (KV_MODE == 1) {
        const float sc = h2f(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]);
        return (float) p.v_q[row * HD + d] * sc;
    } else if constexpr (KV_MODE == 4) {   // trellis-coded, rotated (kv_tcq.hpp); the caller rotates the output back
        if (ring >= 0) {   // a cell not coded yet: the ring's INT8 (V's plane, ring + kTcqRing x the KV heads)
            const int8_t* c = tcq::ring_codes(p.tc_ring, ring, HD);
            return (float) c[d] * h2f(tcq::ring_scales(p.tc_ring, ring, HD, p.tc_ring_kv)[d / 64]);
        }
        const int bits = p.tc_bits;
        return tcq::value(p.v_tc + row * (long long) tcq::row_bytes(HD, bits), HD, bits, d, tab);
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = h2f(blk->d);
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

// N = HD / 32 consecutive values of one cell's key or value row, dimensions [d0, d0+N).  KV_MODE 0: FP16, 1: INT8,
// 2: rotated Q4_0, 3: the hybrid K8V4 (K as INT8, V as rotated Q4_0; upstream 2aa8f72), 4: trellis-coded K and V
// (kv_tcq.hpp).  N divides 16, so the run stays inside one Q4_0 half (the low nibbles hold elements 0-15 of a block,
// the high ones 16-31) and inside one chain of the trellis code.
template <int HD, int KV_MODE>
inline void loadn(const QsaAttnPools& p, bool value, long long row, int d0, float* out, const float* tab, int ring) {
    constexpr int N = HD / WARP;
    if constexpr (KV_MODE == 4) {
        if (ring >= 0) {   // a cell not coded yet: the ring's INT8 (K's plane)
            const int8_t* c = tcq::ring_codes(p.tc_ring, ring, HD) + d0;
            const float sc = h2f(tcq::ring_scales(p.tc_ring, ring, HD, p.tc_ring_kv)[d0 / 64]);
            for (int j = 0; j < N; ++j) out[j] = (float) c[j] * sc;
            return;
        }
        const int bits = p.tc_bits;
        tcq::values<N>((value ? p.v_tc : p.k_tc) + row * (long long) tcq::row_bytes(HD, bits), HD, bits,
                       d0, out, tab);
    } else if constexpr (KV_MODE == 3) {
        if (value) loadn<HD, 2>(p, true, row, d0, out, tab, ring);
        else loadn<HD, 1>(p, false, row, d0, out, tab, ring);
    } else if constexpr (KV_MODE == 0) {
        const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
        for (int j = 0; j < N; ++j) out[j] = h2f(base[j]);
    } else if constexpr (KV_MODE == 1) {
        const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD + d0;
        const float sc = h2f((value ? p.v_scale : p.k_scale)[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP]);
        for (int j = 0; j < N; ++j) out[j] = (float) codes[j] * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d0 / QK4_0;
        const int rem = d0 % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
        const float d = h2f(blk->d);
        const uint8_t* bytes = blk->qs + (rem & 15);
        if (rem < 16) {
            for (int k = 0; k < N; ++k) out[k] = (float) ((int) (bytes[k] & 0x0F) - 8) * d;
        } else {
            for (int k = 0; k < N; ++k) out[k] = (float) ((int) (bytes[k] >> 4) - 8) * d;
        }
    }
}

// One lane's share of q.k: the N products summed left to right, which for N = 8 is the expression this file wrote out.
template <int N>
inline float dotn(const float* k, const float* q) {
    float s = k[0] * q[0];
#pragma unroll
    for (int e = 1; e < N; ++e) s = s + k[e] * q[e];
    return s;
}

// LOOP: a slot reads more than one chunk (n_slots below the chunks); without it every expression is the one this file
// had before the slots.
// PERCELL: a work-item takes one selected cell and all its head products (percell_pick's choice).
// ROWS: a batch window's rows, each with its own slot's pools.  A template argument, not a test of rows.n in the
// kernel: the pools picked per work-item cost the B70 8 times the kernel's time (69 -> 532 us at 8192 cells) and the
// RTX 4070 some, for every caller.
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
    return queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sq(sycl::range<1>(G * HD), hd);          // this KV head's query heads
        sycl::local_accessor<float, 1> stab(sycl::range<1>(KV_MODE == 4 ? 256 : 1), hd);   // the trellis codebook
        sycl::local_accessor<float, 1> sp(sycl::range<1>((size_t) G * CHUNK), hd);       // scores
        sycl::local_accessor<sycl::float4, 1> spt(sycl::range<1>(CHUNK * GP / 4), hd);  // probabilities, cell-major
        sycl::local_accessor<long long, 1> srow(sycl::range<1>(CHUNK), hd);     // pool row of each cell
        // KV_MODE 4, deferred coding: each cell's K row in the ring (a cell not coded yet), else -1
        sycl::local_accessor<int, 1> sring(sycl::range<1>(KV_MODE == 4 ? CHUNK : 1), hd);
        sycl::local_accessor<int, 1> shost(sycl::range<1>(CHUNK), hd);         // 1: the cell's row is in the host copy
        // a chunk's max and sum per head; LOOP (non-PERCELL) with G > 4 keeps run_m and run_l in local memory
        // when NC >= 4 or HD >= 256 (higher register pressure)
        constexpr bool SML_RUN = LOOP && !PERCELL && (G > 4) && (NC >= 4 || HD >= 256);
        sycl::local_accessor<float, 1> sml(sycl::range<1>(SML_RUN ? 4 * G : 2 * G), hd);
        hd.parallel_for(sycl::nd_range<3>({n_q, (size_t) n_kv_heads, (size_t) n_slots * THREADS}, {1, 1, THREADS}),
                        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const size_t z = it.get_group(0);
            // batched form: query z, with its own q row, selection, step and scratch; a batch window's row reads
            // its own slot's pools (ROWS)
            const QsaAttnPools& p = [&]() -> const QsaAttnPools& {
                if constexpr (ROWS) return rows.p[z];
                else return pools;
            }();
            const QsaAttnPools hp = host_pools(p.host);   // the host copy as pools (streamed dense attention)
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
            for (int i = t; i < G * HD; i += THREADS) sq[i] = q[(size_t) (kvh * G) * HD + i];
            // the codebook's values over 256 (a code's value is it times the row's scale): a value read from local
            // memory, not a gather from the constant table, in the loops below (the barrier after srow orders it)
            if constexpr (KV_MODE == 4)
                for (int i = t; i < 256; i += THREADS) stab[i] = (float) tcq::code_of(p.tc_bits, i) * (1.0f / 256.0f);
            const float* tab = KV_MODE == 4 ? &stab[0] : nullptr;
            // the cells below `coded` are trellis-coded, the rest still in the ring (kv_tcq.hpp); V's rows follow K's
            const int coded =
                KV_MODE == 4 && p.tc_ring != nullptr ? tcq::ring_coded(p.tc_ring, HD, p.tc_ring_kv) : 1 << 30;
            const int v_ring = kTcqRing * p.tc_ring_kv;
            const auto ring_of = [&](int c) -> int {
                if constexpr (KV_MODE == 4) return sring[c];
                else return -1;
            };
            // chunks first, first + n_slots, ... in turn, each folded into the running max, sum and values (online
            // softmax); with one chunk a slot (n_slots the chunks) these are the chunk's own, as before
            float run_acc[LOOP ? G : 1];
            float run_m[LOOP && !SML_RUN ? G : 1], run_l[LOOP && !SML_RUN ? G : 1];
            if constexpr (LOOP) {
                for (int h = 0; h < G; ++h) run_acc[h] = 0.0f;
                if constexpr (SML_RUN) {
                    if (t < G) { sml[2 * G + t] = -FLT_MAX; sml[3 * G + t] = 0.0f; }
                } else {
                    for (int h = 0; h < G; ++h) { run_m[h] = -FLT_MAX; run_l[h] = 0.0f; }
                }
            }
            for (int chunk = first; chunk * csz < n_ids; chunk += n_slots) {
                const int c0 = chunk * csz;
                const int n_here = sycl::min(csz, n_ids - c0);
                if (t < CHUNK) {
                    long long r = -1;
                    int rr = -1;
                    int host = 0;
                    if (t < n_here) {
                        const int cell = dense ? lo + c0 + t : ids[c0 + t];
                        const bool tree_ok =
                            p.tree_mask == nullptr || cell < p.tree_pos0 ||
                            (cell - p.tree_pos0 < 32 && ((p.tree_mask[z] >> (unsigned) (cell - p.tree_pos0)) & 1u) != 0u);
                        if (!tree_ok) {
                            // non-ancestor tree sibling: keep r = -1 so its score is -FLT_MAX and weight is 0
                        } else if ((dense || p.sparse_host) && p.host.present() && cell < step[kStepNKv] - p.resident) {
                            if (!p.vram_only) {
                                // the host copy, identity layout: block cell / page_size, its own KV head's run
                                r = ((long long) (cell / page_size) * n_kv_real + kv_real) * page_size + (cell % page_size);
                                host = 1;
                            }
                        } else {
                            const long long page = (long long) p.page_table[cell / page_size];
                            // a block the KV streaming could not make resident keeps page -1; its cells are masked (score
                            // -FLT_MAX, weight 0) instead of being read from before the pool (upstream f3925cf)
                            if (page >= 0) r = (page * n_kv_real + kv_real) * page_size + (cell % page_size);
                        }
                        if (!host && cell >= coded) rr = tcq::ring_row(0, cell % kTcqRing, kv_real, p.tc_ring_kv);
                    }
                    srow[t] = r;
                    if constexpr (KV_MODE == 4) sring[t] = rr;
                    shost[t] = host;
                }
                sycl::group_barrier(grp);
                if constexpr (PERCELL) {
                    // A work-item takes one selected cell and all its head products.  This trades the subgroup
                    // butterflies for a serial dot and changes the FP32 addition order.
                    if (t < CHUNK) {
                        float sums[G] = {};
                        if (t < n_here && srow[t] >= 0) {
                            if constexpr (KV_MODE != 4 && G <= 4) {
#pragma clang loop unroll(disable)
                                for (int d = 0; d < HD; d += N) {
                                    float key[N];
                                    loadn<HD, KV_MODE>(shost[t] ? hp : p, false, srow[t], d, key, tab, ring_of(t));
                                    for (int h = 0; h < G; ++h) sums[h] += dotn<N>(key, &sq[h * HD + d]);
                                }
                            } else {
                                for (int d = 0; d < HD; d += N) {
                                    float key[N];
                                    loadn<HD, KV_MODE>(shost[t] ? hp : p, false, srow[t], d, key, tab, ring_of(t));
                                    for (int h = 0; h < G; ++h) sums[h] += dotn<N>(key, &sq[h * HD + d]);
                                }
                            }
                        }
                        for (int h = 0; h < G; ++h)
                            sp[h * CHUNK + t] = t < n_here && srow[t] >= 0 ? sums[h] * scale : -FLT_MAX;
                    }
                } else {
                // scores: each sub-group takes cells warp, warp+WARPS, ...; each lane holds N of the HD dimensions.
                // NC cells per step (warp + WARPS * (i + j)): a lane's q slice comes out of local memory once for all
                // of them (upstream fd95405); every dot product is the same expression as for a single cell, so the
                // scores are unchanged.  NC is the GPU's own (form_of, timed by qsa_dense_attn_tune).
                const int hd_lane = head_of_lane(lane);
                for (int i = 0; i < (n_here + WARPS - 1) / WARPS; i += NC) {
                    int cc[NC];
                    bool all_ok = true;
                    for (int j = 0; j < NC; ++j) {
                        cc[j] = warp + WARPS * (i + j);
                        all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
                    }
                    if (all_ok) {
                        float kk[NC][N];
                        for (int j = 0; j < NC; ++j)
                            loadn<HD, KV_MODE>(shost[cc[j]] ? hp : p, false, srow[cc[j]], lane * N, kk[j], tab, ring_of(cc[j]));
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
                                        const float* qa = &sq[h * HD + lane * N];
    #pragma unroll
                                        for (int j = 0; j < NC; ++j) pp[j][dh] = dotn<N>(kk[j], qa);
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
                                        sp[h_out * CHUNK + cc[j]] = sj * scale;
                                }
                            }
                        } else {
                            constexpr int HP = G <= 4 ? 4 : 16;   // the heads reduce4 or reduce12 sums
                            float pp[NC][HP];
    #pragma unroll
                            for (int h = 0; h < G; ++h) {
                                const float* qa = &sq[h * HD + lane * N];
    #pragma unroll
                                for (int j = 0; j < NC; ++j) pp[j][h] = dotn<N>(kk[j], qa);
                            }
    #pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                for (int h = G; h < HP; ++h) pp[j][h] = 0.0f;
                                if constexpr (G <= 4) {
                                    const float sj = reduce4(sg, pp[j], lane);
                                    if ((lane & 7) == 0 && head_of_lane4(lane) < G)
                                        sp[head_of_lane4(lane) * CHUNK + cc[j]] = sj * scale;
                                } else {
                                    const float sj = reduce12(sg, pp[j], lane);
                                    if ((lane & 1) == 0 && hd_lane < G) sp[hd_lane * CHUNK + cc[j]] = sj * scale;
                                }
                            }
                        }
                    } else {
                        // a masked or out-of-range cell in the step: one cell at a time
                        for (int j = 0; j < NC; ++j) {
                            const int c = cc[j];
                            if (c >= n_here || srow[c] < 0) {
                                if (lane < G) sp[lane * CHUNK + c] = -FLT_MAX;
                                continue;
                            }
                            float kn[N];
                            loadn<HD, KV_MODE>(shost[c] ? hp : p, false, srow[c], lane * N, kn, tab, ring_of(c));
                            constexpr int HP = G <= 4 ? 4 : 16;
                            float part[HP];
                            for (int h = 0; h < G; ++h) part[h] = dotn<N>(kn, &sq[h * HD + lane * N]);
                            for (int h = G; h < HP; ++h) part[h] = 0.0f;
                            if constexpr (G <= 4) {
                                const float sc = reduce4(sg, part, lane);
                                if ((lane & 7) == 0 && head_of_lane4(lane) < G)
                                    sp[head_of_lane4(lane) * CHUNK + c] = sc * scale;
                            } else {
                                const float sc = reduce12(sg, part, lane);
                                if ((lane & 1) == 0 && hd_lane < G) sp[hd_lane * CHUNK + c] = sc * scale;
                            }
                        }
                    }
                }
                }
                sycl::group_barrier(grp);
                // per-head chunk max and exp-sum: sub-group w handles heads w, w+WARPS, ...
                for (int h = warp; h < G; h += WARPS) {
                    constexpr int PER = CHUNK / WARP;   // the cells a lane takes
                    float mx = -FLT_MAX;
    #pragma unroll
                    for (int k = 0; k < PER; ++k) {   // the cells past n_here hold no score of this chunk
                        const int c = lane + WARP * k;
                        if (c < n_here) mx = sycl::fmax(mx, sp[h * CHUNK + c]);
                    }
                    const float m = warp_max(sg, mx);
                    float* pt = reinterpret_cast<float*>(&spt[0]);
                    float sum = 0.0f;
    #pragma unroll
                    for (int k = 0; k < PER; ++k) {
                        const int c = lane + WARP * k;
                        const float e = (c < n_here && srow[c] >= 0) ? sycl::exp(sp[h * CHUNK + c] - m) : 0.0f;
                        pt[c * GP + h] = e;
                        sum += e;
                    }
                    const float l = warp_sum(sg, sum);
                    if (lane == 0) { sml[h] = m; sml[G + h] = l; }
                }
                sycl::group_barrier(grp);
                // values: work-item t owns dimension t for all G heads.
                float acc[GP];
                for (int h = 0; h < GP; ++h) acc[h] = 0.0f;
                // one cell's weights (GP/4 float4 loads from local memory) into the accumulators; the cells are folded
                // in ascending order, so the sums are the plain loop's, bit for bit (upstream fd95405).  The padding
                // slots past G accumulate whatever local memory holds and are never stored.
                const auto fold = [&](int c, float v) {
    #pragma unroll
                    for (int g4 = 0; g4 < GP / 4; ++g4) {
                        const sycl::float4 w = spt[(size_t) c * (GP / 4) + g4];
                        acc[4 * g4] = sycl::fma(w.x(), v, acc[4 * g4]);
                        acc[4 * g4 + 1] = sycl::fma(w.y(), v, acc[4 * g4 + 1]);
                        acc[4 * g4 + 2] = sycl::fma(w.z(), v, acc[4 * g4 + 2]);
                        acc[4 * g4 + 3] = sycl::fma(w.w(), v, acc[4 * g4 + 3]);
                    }
                };
                int c = 0;
                // four cells at a time with their V loads issued together; a group holding a masked cell (page -1,
                // rare) leaves this loop and the one below finishes the chunk
                for (; c + 4 <= n_here; c += 4) {
                    const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
                    if ((r0 | r1 | r2 | r3) < 0) break;
                    const auto vr = [&](int k) { const int g = ring_of(c + k); return g >= 0 ? g + v_ring : -1; };
                    const float v0 = load_v1<HD, KV_MODE>(shost[c] ? hp : p, r0, t, tab, vr(0));
                    const float v1 = load_v1<HD, KV_MODE>(shost[c + 1] ? hp : p, r1, t, tab, vr(1));
                    const float v2 = load_v1<HD, KV_MODE>(shost[c + 2] ? hp : p, r2, t, tab, vr(2));
                    const float v3 = load_v1<HD, KV_MODE>(shost[c + 3] ? hp : p, r3, t, tab, vr(3));
                    fold(c, v0);
                    fold(c + 1, v1);
                    fold(c + 2, v2);
                    fold(c + 3, v3);
                }
                for (; c < n_here; ++c) {
                    if (srow[c] < 0) continue;   // masked above, weight 0
                    const int g = ring_of(c);
                    fold(c, load_v1<HD, KV_MODE>(shost[c] ? hp : p, srow[c], t, tab, g >= 0 ? g + v_ring : -1));
                }
                if constexpr (!LOOP) {   // the chunk's own partials
                    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
                    if (t < G) { part_m[slot * G + t] = sml[t]; part_l[slot * G + t] = sml[G + t]; }
                    break;
                }
                if constexpr (SML_RUN) {
                    if (t < G) {
                        const float rm = sml[2 * G + t], m = sml[t], m2 = sycl::fmax(rm, m);
                        const float a = sycl::exp(rm - m2), b = sycl::exp(m - m2);
                        sml[2 * G + t] = m2;
                        sml[3 * G + t] = sml[3 * G + t] * a + sml[G + t] * b;
                        sml[t] = a;
                        sml[G + t] = b;
                    }
                    sycl::group_barrier(grp);
#pragma unroll
                    for (int h = 0; h < G; ++h) run_acc[h] = run_acc[h] * sml[h] + acc[h] * sml[G + h];
                } else {
                    for (int h = 0; h < G; ++h) {
                        const float m = sml[h], m2 = sycl::fmax(run_m[h], m);
                        const float a = sycl::exp(run_m[h] - m2), b = sycl::exp(m - m2);
                        run_acc[h] = run_acc[h] * a + acc[h] * b;
                        run_l[h] = run_l[h] * a + sml[G + h] * b;
                        run_m[h] = m2;
                    }
                }
                sycl::group_barrier(grp);   // the next chunk writes srow, sp, spt and sml
            }
            if constexpr (LOOP) {
                for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = run_acc[h];
                if constexpr (SML_RUN) {
                    if (t < G) { part_m[slot * G + t] = sml[2 * G + t]; part_l[slot * G + t] = sml[3 * G + t]; }
                } else {
                    if (t < G) { part_m[slot * G + t] = run_m[t]; part_l[slot * G + t] = run_l[t]; }
                }
            }
        });
    });
}

// Multi-query dense decode chunk kernel (ids == nullptr, !ROWS, window == 0): one work-group processes up to QB
// consecutive queries for one KV head and one chunk-slot, reading each K and V cell ONCE from DRAM (or host copy for
// streamed KV) for all QB queries (cutting 32K/64K speculative-verify KV bandwidth by up to 8-16x across all 3 GPUs).
// All run_acc accesses use compile-time constant indices so the accumulators stay in registers (no local-memory spills)
// while spt keeps scores/weights in cell-major float4 layout (12 KiB SLM for G=6, QB=8 -> 3+ WGs/SM).
template <int HD, int G, int KV_MODE>
sycl::event launch_chunk_mq(sycl::queue& queue, const float* q_all, const QsaAttnPools pools, const int32_t* step_all,
                            int n_kv_heads, int page_size, float scale, float* part_acc_all, float* part_m_all,
                            float* part_l_all, int n_slots, size_t n_q, long long scratch_stride) {
    static_assert(G >= 1 && G <= 16, "reduce4 handles up to 16 heads");
    static_assert(HD % 128 == 0 && HD <= 256, "a lane holds HD/32 dimensions inside one Q4_0 half");
    constexpr int THREADS = HD;
    constexpr int WARPS = THREADS / WARP;
    constexpr int N = HD / WARP;
    constexpr int QB = (G <= 6) ? 8 : (G <= 8) ? 4 : 2;
    constexpr int QH = QB * G;
    constexpr int QHP = (QH + 3) / 4 * 4;
    constexpr int KTILE = (HD == 256) ? 8 : 16;   // 8 KiB SLM K-tile: cuts Q global loads 8-16x
    const size_t n_q_blocks = (n_q + (size_t) QB - 1) / (size_t) QB;
    return queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> stab(sycl::range<1>(KV_MODE == 4 ? 256 : 1), hd);
        sycl::local_accessor<sycl::float4, 1> spt(sycl::range<1>((size_t) CHUNK * (QHP / 4)), hd);
        sycl::local_accessor<float, 1> sk(sycl::range<1>((size_t) KTILE * HD), hd);
        sycl::local_accessor<long long, 1> srow(sycl::range<1>(CHUNK), hd);
        sycl::local_accessor<int, 1> sring(sycl::range<1>(KV_MODE == 4 ? CHUNK : 1), hd);
        sycl::local_accessor<int, 1> shost(sycl::range<1>(CHUNK), hd);
        sycl::local_accessor<int, 1> snall(sycl::range<1>(QB), hd);
        sycl::local_accessor<float, 1> srm(sycl::range<1>(QH), hd);
        sycl::local_accessor<float, 1> srl(sycl::range<1>(QH), hd);
        sycl::local_accessor<sycl::float4, 1> salpha4(sycl::range<1>(QHP / 4), hd);
        hd.parallel_for(
            sycl::nd_range<3>({n_q_blocks, (size_t) n_kv_heads, (size_t) n_slots * THREADS}, {1, 1, THREADS}),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const QsaAttnPools hp = host_pools(pools.host);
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
                        stab[i] = (float) tcq::code_of(pools.tc_bits, i) * (1.0f / 256.0f);
                if (t < QH) { srm[t] = -FLT_MAX; srl[t] = 0.0f; }
                if (t < QHP) salpha[t] = 0.0f;
                sycl::group_barrier(grp);
                int max_all = 0;
                for (int qb = 0; qb < q_here; ++qb) max_all = sycl::max(max_all, snall[qb]);
                if (first * CHUNK >= max_all) {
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
                const int coded = KV_MODE == 4 && pools.tc_ring != nullptr
                                      ? tcq::ring_coded(pools.tc_ring, HD, pools.tc_ring_kv)
                                      : 1 << 30;
                const int v_ring = kTcqRing * pools.tc_ring_kv;
                const auto ring_of = [&](int c) -> int {
                    if constexpr (KV_MODE == 4) return sring[c];
                    else return -1;
                };
                float run_acc[QHP];
#pragma unroll
                for (int i = 0; i < QHP; ++i) run_acc[i] = 0.0f;
                const size_t q_stride = (size_t) (n_kv_heads * G) * HD;
                const int n_qh = q_here * G;
                for (int chunk = first; chunk * CHUNK < max_all; chunk += n_slots) {
                    const int c0 = chunk * CHUNK;
                    const int n_here = sycl::min(CHUNK, max_all - c0);
                    if (t < CHUNK) {
                        long long r = -1;
                        int rr = -1;
                        int host = 0;
                        if (t < n_here) {
                            const int cell = c0 + t;
                            if (pools.host.present() && cell < max_all - pools.resident) {
                                if (!pools.vram_only) {
                                    r = ((long long) (cell / page_size) * n_kv_heads + kvh) * page_size + (cell % page_size);
                                    host = 1;
                                }
                            } else {
                                const long long page = (long long) pools.page_table[cell / page_size];
                                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                            }
                            if (!host && cell >= coded) rr = tcq::ring_row(0, cell % kTcqRing, kvh, pools.tc_ring_kv);
                        }
                        srow[t] = r;
                        if constexpr (KV_MODE == 4) sring[t] = rr;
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
                                loadn<HD, KV_MODE>(shost[c] ? hp : pools, false, rc, lane * N, kn, tab, ring_of(c));
#pragma unroll
                                for (int e = 0; e < N; ++e) sk[((size_t) k * N + (size_t) e) * WARP + (size_t) lane] = kn[e];
                            }
                        }
                        sycl::group_barrier(grp);
                        for (int qh = warp; qh < n_qh; qh += WARPS) {
                            const int qb = qh / G;
                            const int h = qh - qb * G;
                            const int q_lim = snall[qb];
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
                                    if (k < k_here && srow[c] >= 0 && (c0 + c) < q_lim) {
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
                                    sp_f[(size_t) c * QHP + qh] = (srow[c] >= 0 && (c0 + c) < q_lim) ? sc * scale : -FLT_MAX;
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
                        const int n_q_here = sycl::min(n_here, sycl::max(0, snall[qb] - c0));
                        float mx = -FLT_MAX;
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + WARP * k;
                            if (c < n_q_here) mx = sycl::fmax(mx, sp_f[(size_t) c * QHP + qh]);
                        }
                        const float m = warp_max(sg, mx);
                        const float rm = srm[qh];
                        const float m2 = sycl::fmax(rm, m);
                        const float alpha_s = (rm == -FLT_MAX) ? 0.0f : sycl::exp(rm - m2);
                        float sum = 0.0f;
#pragma unroll
                        for (int k = 0; k < PER; ++k) {
                            const int c = lane + WARP * k;
                            const float e = (c < n_q_here && srow[c] >= 0 && m != -FLT_MAX)
                                                ? sycl::exp(sp_f[(size_t) c * QHP + qh] - m2)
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
                        const float v0 = load_v1<HD, KV_MODE>(shost[c] ? hp : pools, r0, t, tab, vr(0));
                        const float v1 = load_v1<HD, KV_MODE>(shost[c + 1] ? hp : pools, r1, t, tab, vr(1));
                        const float v2 = load_v1<HD, KV_MODE>(shost[c + 2] ? hp : pools, r2, t, tab, vr(2));
                        const float v3 = load_v1<HD, KV_MODE>(shost[c + 3] ? hp : pools, r3, t, tab, vr(3));
                        fold(c, v0);
                        fold(c + 1, v1);
                        fold(c + 2, v2);
                        fold(c + 3, v3);
                    }
                    for (; c < n_here; ++c) {
                        if (srow[c] < 0) continue;
                        const int g = ring_of(c);
                        fold(c, load_v1<HD, KV_MODE>(shost[c] ? hp : pools, srow[c], t, tab, g >= 0 ? g + v_ring : -1));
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

// steps_all (with `dense` and `window` as launch_chunk's): only the slots the query's cells reached are read (the others
// hold no cells); null: every slot
template <int HD, int G, bool PREFETCH>
sycl::event launch_merge(sycl::queue& queue, const float* part_acc_all, const float* part_m_all, const float* part_l_all,
                         int n_slots, float* attn_all, size_t n_head, size_t n_q, long long scratch_stride,
                         const int32_t* steps_all = nullptr, bool dense = true, int window = 0, int min_chunk = CHUNK,
                         float* out_m_all = nullptr, float* out_l_all = nullptr) {
    return queue.parallel_for(sycl::nd_range<2>({n_q, n_head * HD}, {1, HD}), [=](sycl::nd_item<2> it) {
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
                    const float w = sycl::exp(maxima[j] - M);
                    L = sycl::fma(sums[j], w, L);
                    acc = sycl::fma(values[j], w, acc);
                }
            }
        }
        for (; c < n_chunks; ++c) {
            const int slot = kvh * n_slots + c;
            const float m = part_m[slot * G + hl];
            if (m == -FLT_MAX) continue;
            const float w = sycl::exp(m - M);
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
    if (pools.k_tc != nullptr) return 4;
    return pools.k_q4 != nullptr ? 2 : (pools.k_q != nullptr && pools.v_q4 != nullptr ? 3 : (pools.k_q != nullptr ? 1 : 0));
}

template <int HD, int G, bool LOOP, bool PERCELL, bool ROWS>
void launch_kv_form(int kv_mode, int nc, sycl::queue& queue, const float* q, const QsaAttnPools& pools, const int32_t* ids,
               const int32_t* steps, int nkv, int ps, float scale, float* part_acc, float* part_m, float* part_l,
               int n_slots, size_t n_q, int cap, long long stride, int window, int kv_div,
               int min_chunk, const QsaAttnPoolsRows& rows) {
    constexpr int N8 = PERCELL ? 2 : 8, N4 = PERCELL ? 2 : 4;   // the per-cell form has no cells-a-step forms
    if (kv_mode == 4) launch_chunk<HD, G, 4, LOOP, 2, PERCELL, ROWS>(queue, q, pools, ids, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots, n_q, cap, stride, window, kv_div, min_chunk, rows);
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
            probe.fill(kq, (int8_t) 16, rows * HD);
            probe.fill(vq, (int8_t) 16, rows * HD);
            probe.fill(ks, (uint16_t) 0x1c00, rows * (HD / KV_Q8_GROUP));   // 2^-8: 16 codes are 0.0625
            probe.fill(vs, (uint16_t) 0x1c00, rows * (HD / KV_Q8_GROUP));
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
    return choices.put(queue.get_device(), key, pick);
}

// G: the query heads a work-group takes, the KV head's own split `split` ways
template <int HD, int G>
void run_shape(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* scratch, float* attn, size_t n_q, long long stride, void* stream,
               int window, int nc, int split, int min_chunk = CHUNK, const QsaAttnPoolsRows& row_pools = {},
               float* out_m = nullptr, float* out_l = nullptr) {
    const int kv_mode = kv_mode_of(pools);
    auto& queue = queue_for(stream);
    const int nkv = (int) s.n_head_kv * split, ps = (int) s.page_size;
    constexpr bool kMqInst = (HD == 256 && (G == 12 || G == 8 || G == 6 || G == 4)) ||
                             (HD == 128 && (G == 16 || G == 10 || G == 8 || G == 6));
    if constexpr (kMqInst) {
        if (ids == nullptr && row_pools.n == 0 && pools.tree_mask == nullptr && n_q > 1 && split == 1 && window == 0) {
            constexpr int QB = (G <= 6) ? 8 : (G <= 8) ? 4 : 2;
            const size_t n_q_blocks = (n_q + (size_t) QB - 1) / (size_t) QB;
            const int n_slots = slots_for(queue, cap, nkv, n_q_blocks);
            float* part_acc = scratch;
            float* part_m = scratch + (size_t) n_slots * s.n_head * HD;
            float* part_l = part_m + (size_t) n_slots * s.n_head;
            const float scale = 1.0f / std::sqrt((float) HD);
            if (kv_mode == 4)
                launch_chunk_mq<HD, G, 4>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                          n_q, stride);
            else if (kv_mode == 3)
                launch_chunk_mq<HD, G, 3>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                          n_q, stride);
            else if (kv_mode == 2)
                launch_chunk_mq<HD, G, 2>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                          n_q, stride);
            else if (kv_mode == 1)
                launch_chunk_mq<HD, G, 1>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                          n_q, stride);
            else
                launch_chunk_mq<HD, G, 0>(queue, q, pools, steps, nkv, ps, scale, part_acc, part_m, part_l, n_slots,
                                          n_q, stride);
            static const int merge_mode = strata::env_auto("ATTN_MERGE_PREFETCH");
            const bool prefetch = merge_mode >= 0 ? merge_mode == 1 : merge_prefetch<HD, G>(queue, n_slots, (size_t) s.n_head);
            const auto e = prefetch
                ? launch_merge<HD, G, true>(queue, part_acc, part_m, part_l, n_slots, attn, (size_t) s.n_head, n_q,
                                            stride, steps, true, 0, CHUNK, out_m, out_l)
                : launch_merge<HD, G, false>(queue, part_acc, part_m, part_l, n_slots, attn, (size_t) s.n_head, n_q,
                                             stride, steps, true, 0, CHUNK, out_m, out_l);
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
