// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/twindex.cpp - hardware-independent SYCL 2020 implementation of Twindex
// (arXiv:2611.25078) compressed QSA index cache, fused coarse-to-fine screening,
// exact FP32 rescore over host USM pooled keys + direct-mapped VRAM hot buffer, and
// register-resident exact radix top-k selection with fused hot-buffer promotion.
#include "strata/kernels/twindex.hpp"

#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_twindex
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int D = kTwindexIdxDim;            // 128
constexpr int P = kTwindexProjDim;           // 64
constexpr int ROT = kTwindexRotDim;          // 64
constexpr int RPAIRS = kTwindexRotPairs;     // 32
constexpr int HEADS = kTwindexHeads;         // 4
constexpr int R = 4;                         // idx_block
constexpr int WARP = 32;
constexpr int WG = 256;
constexpr int WARPS_PER_WG = WG / WARP;      // 8
constexpr int HIST_BINS = kTwindexHistBins;  // 512
constexpr int COARSE_WGS = 128;              // 1024 warps = 32K threads (full occupancy across 3 GPU vendors)
constexpr int COMPACT_WGS = 64;
constexpr float kTwoPiF = 6.28318530717958647692f;

// E2M1 FP4 magnitude levels (NVFP4 block-16).
constexpr float kFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

using local_atomic_i32 = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;
using global_atomic_i32 = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>;

inline sycl::queue& queue_for(void* stream) {
    return core::Runtime::get().stream(stream);
}

inline void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

inline uint64_t align_up64(uint64_t x, uint64_t a = 64) {
    return (x + a - 1) & ~(a - 1);
}

// IEEE-754 order-preserving key (matches src/kernels/xe/qsa_select.cpp).
inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Maps non-negative coarse score to 9-bit bin [0..511] covering exponent [112..143] (2^-15..2^17) x 4 mantissa bits.
// 2 KiB SLM per query (8 KiB for nq=4) keeps 100% occupancy across all 3 GPU vendors with ~6% bin width.
inline uint32_t score_to_bin9(float s) {
    if (!(s > 0.0f)) return 0u;
    const uint32_t bits = sycl::bit_cast<uint32_t>(s);
    const uint32_t raw = (bits >> 19) & 0xFFFu;   // 8 exp bits | 4 mantissa bits
    constexpr uint32_t kBase = 112u << 4;         // 1792 (2^-15)
    constexpr uint32_t kMax = (144u << 4) - 1u;   // 2303 (just below 2^17)
    if (raw <= kBase) return 0u;
    if (raw >= kMax) return HIST_BINS - 1u;
    return raw - kBase;
}

// UE5M3 unsigned positive scale encoding: 5 exp bits (bias 15, f32 exp 112..143) + 3 mantissa bits.
inline uint8_t encode_ue5m3(float v) {
    if (!(v > 0.0f)) return 0u;
    const uint32_t bits = sycl::bit_cast<uint32_t>(v) + (1u << 19);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 112;
    const uint32_t mant = (bits >> 20) & 7u;
    if (exp < 0) return 0u;
    if (exp > 31) return 255u;
    const uint32_t u = (static_cast<uint32_t>(exp) << 3) | mant;
    return static_cast<uint8_t>(u == 0u ? 1u : u);
}

inline float decode_ue5m3(uint32_t u) {
    return u == 0u ? 0.0f : sycl::bit_cast<float>((u + (112u << 3)) << 20);
}

inline uint8_t quant_fp4_nibble(float v, float inv_scale) {
    const uint8_t sign = v < 0.0f ? 8u : 0u;
    const float a = (v < 0.0f ? -v : v) * inv_scale;
    uint8_t idx = 0u;
    if (a >= 0.25f) idx = 1u;
    if (a >= 0.75f) idx = 2u;
    if (a >= 1.25f) idx = 3u;
    if (a >= 1.75f) idx = 4u;
    if (a >= 2.5f) idx = 5u;
    if (a >= 3.5f) idx = 6u;
    if (a >= 5.0f) idx = 7u;
    return static_cast<uint8_t>(sign | idx);
}

inline float warp_sum(const sycl::sub_group& sg, float x) {
    for (int off = 16; off > 0; off >>= 1) x += sycl::permute_group_by_xor(sg, x, off);
    return x;
}

// 4-head butterfly reduction across a 32-lane sub-group (same pairing as qsa_select.cpp::score_row_heads).
inline void reduce_4heads(const sycl::sub_group& sg, int lane, float d0, float d1, float d2, float d3,
                          float& h0, float& h1, float& h2, float& h3) {
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const float s0 = sycl::permute_group_by_xor(sg, hi16 ? d0 : d2, 16);
    const float s1 = sycl::permute_group_by_xor(sg, hi16 ? d1 : d3, 16);
    const float a0 = (hi16 ? d2 : d0) + s0;
    const float a1 = (hi16 ? d3 : d1) + s1;
    const float s2 = sycl::permute_group_by_xor(sg, hi8 ? a0 : a1, 8);
    float c = (hi8 ? a1 : a0) + s2;
    for (int o = 4; o > 0; o >>= 1) c += sycl::permute_group_by_xor(sg, c, o);
    h0 = c;
    h1 = sycl::select_from_group(sg, c, 8);
    h2 = sycl::select_from_group(sg, c, 16);
    h3 = sycl::select_from_group(sg, c, 24);
}

// Exact RoPE cos/sin for offline/online block compression (matches native_qsa_indexer.cpp).
inline void rope_pair_cs_exact(int32_t rope_pos, int pair, const TwindexRopeArgs& rope, float& c, float& s) {
    const float angle = static_cast<float>(rope_pos) * rope.inv_freq[pair];
    c = sycl::cos(angle) * rope.mscale;
    s = sycl::sin(angle) * rope.mscale;
    if (rope.bf16_table) {
        c = f32_from_bf16(bf16_from_f32(c));
        s = f32_from_bf16(bf16_from_f32(s));
    }
}

// Fast SFU RoPE cos/sin for Pass 2 coarse screening: double-split cycle reduction keeps angle in [0, 2pi)
// to <1e-6 accuracy up to 1M tokens while letting sycl::native::cos/sin run in 1 SFU cycle under -fno-fast-math.
inline void rope_pair_cs_fast(int32_t rope_pos, float cyc_hi, float cyc_lo, float mscale, float& c, float& s) {
    const float pf = static_cast<float>(rope_pos);
    const float chi = pf * cyc_hi;
    const float frac = (chi - sycl::floor(chi)) + pf * cyc_lo;
    const float ang = frac * kTwoPiF;
    c = sycl::native::cos(ang) * mscale;
    s = sycl::native::sin(ang) * mscale;
}

template <TwindexFmt Fmt>
inline void load_code_pair(const void* codes, const uint32_t* scales, int64_t b, int lane, int group_shift,
                           float& c0, float& c1) {
    if constexpr (Fmt == TwindexFmt::Nvfp4) {
        const uint8_t byte = reinterpret_cast<const uint8_t*>(codes)[static_cast<size_t>(b) * 32 + lane];
        const uint32_t sc_pack = scales[b];
        const float sc_val = decode_ue5m3((sc_pack >> group_shift) & 0xFFu);
        c0 = kFp4Lut[byte & 15u] * sc_val;
        c1 = kFp4Lut[byte >> 4] * sc_val;
    } else if constexpr (Fmt == TwindexFmt::Fp16) {
        const uint32_t pair16 = reinterpret_cast<const uint32_t*>(codes)[static_cast<size_t>(b) * 32 + lane];
        c0 = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(pair16 & 0xFFFFu)));
        c1 = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(pair16 >> 16)));
    } else {
        const uint32_t pair16 = reinterpret_cast<const uint32_t*>(codes)[static_cast<size_t>(b) * 32 + lane];
        c0 = sycl::bit_cast<float>((pair16 & 0xFFFFu) << 16);
        c1 = sycl::bit_cast<float>(pair16 & 0xFFFF0000u);
    }
}

// Shared device helper: compresses one completed block `b` from layer.host_pooled[b] into VRAM codes/scales,
// optionally populating hot_keys/hot_tags. Runs across a full 256-thread work-group (8 sub-groups of 32).
inline void compress_one_block(const sycl::nd_item<1>& it, const TwindexLayerBufs& layer, int64_t b,
                               bool write_hot, const TwindexRopeArgs& rope, float* s_res, float* s_code,
                               uint8_t* s_sc) {
    const auto grp = it.get_group();
    const sycl::sub_group sg = it.get_sub_group();
    const int t = static_cast<int>(it.get_local_id(0));
    const int warp = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    const int64_t hot_slot = (write_hot && layer.hot_cap > 0) ? (b & (layer.hot_cap - 1)) : -1;
    if (t < D) {
        const float kv = layer.host_pooled[static_cast<size_t>(b) * D + t];
        if (hot_slot >= 0) layer.hot_keys[static_cast<size_t>(hot_slot) * D + t] = kv;
        float mu_r = layer.mu[t];
        if (t < ROT) {
            const int pair = t & (RPAIRS - 1);
            float c = 0.0f, s = 0.0f;
            rope_pair_cs_exact(rope.pos_base + R * static_cast<int32_t>(b), pair, rope, c, s);
            const float ma = layer.mu[pair];
            const float mz = layer.mu[pair + RPAIRS];
            mu_r = (t < RPAIRS) ? (ma * c - mz * s) : (ma * s + mz * c);
        }
        s_res[t] = kv - mu_r;
        if (t == 0 && hot_slot >= 0) layer.hot_tags[hot_slot] = static_cast<int32_t>(b);
    }
    sycl::group_barrier(grp);

    // Project residual [128] -> code [64] using A [64, 128], 1 warp per output dim j.
    const int lane4 = lane * 4;
    const float r0 = s_res[lane4 + 0];
    const float r1 = s_res[lane4 + 1];
    const float r2 = s_res[lane4 + 2];
    const float r3 = s_res[lane4 + 3];
    for (int j = warp; j < P; j += WARPS_PER_WG) {
        const float* arow = layer.proj_a + static_cast<size_t>(j) * D + lane4;
        float sum = sycl::fma(arow[0], r0, arow[1] * r1);
        sum = sycl::fma(arow[2], r2, sum);
        sum = sycl::fma(arow[3], r3, sum);
        sum = warp_sum(sg, sum);
        if (lane == 0) s_code[j] = sum;
    }
    sycl::group_barrier(grp);

    if (layer.fmt == TwindexFmt::Fp16) {
        if (t < P) {
            auto* dst = reinterpret_cast<uint16_t*>(layer.codes) + static_cast<size_t>(b) * P;
            dst[t] = f16_from_f32(s_code[t]);
        }
    } else if (layer.fmt == TwindexFmt::Bf16) {
        if (t < P) {
            auto* dst = reinterpret_cast<uint16_t*>(layer.codes) + static_cast<size_t>(b) * P;
            dst[t] = bf16_from_f32(s_code[t]);
        }
    } else {
        if (t < 4) {
            const int g = t;
            const int base = g * 16;
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const float v = s_code[base + i];
                const float av = v < 0.0f ? -v : v;
                if (av > amax) amax = av;
            }
            const uint8_t sb = encode_ue5m3(amax / 6.0f);
            s_sc[g] = sb;
            const float sc = decode_ue5m3(sb);
            const float inv_sc = sc > 0.0f ? (1.0f / sc) : 0.0f;
            auto* dst = reinterpret_cast<uint8_t*>(layer.codes) + static_cast<size_t>(b) * 32 + static_cast<size_t>(g) * 8;
            for (int k = 0; k < 8; ++k) {
                const uint8_t lo = quant_fp4_nibble(s_code[base + 2 * k], inv_sc);
                const uint8_t hi = quant_fp4_nibble(s_code[base + 2 * k + 1], inv_sc);
                dst[k] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        sycl::group_barrier(grp);
        if (t == 0) {
            layer.scales[b] = static_cast<uint32_t>(s_sc[0]) | (static_cast<uint32_t>(s_sc[1]) << 8) |
                              (static_cast<uint32_t>(s_sc[2]) << 16) | (static_cast<uint32_t>(s_sc[3]) << 24);
        }
    }
}

// Same 256-bin descending radix digit selector as src/kernels/xe/qsa_select.cpp.
template <class G, class A>
inline void pick_digit(const G& grp, int t, int32_t h, int32_t above, int32_t target, A& s_digit_above) {
    const int32_t incl = sycl::inclusive_scan_over_group(grp, h, sycl::plus<int32_t>());
    const int32_t excl = incl - h;
    if (t < 255) {
        if (above + excl < target && above + incl >= target) {
            s_digit_above[0] = 255 - t;
            s_digit_above[1] = above + excl;
        }
    } else if (above + excl < target) {
        s_digit_above[0] = 0;
        s_digit_above[1] = above + excl;
    }
    sycl::group_barrier(grp);
}

// Pass 1: compute q_tilde [nq, 4, 64], alpha/beta [nq, 4, 32], s_nope [nq, 4], and zero hist & sel_ctrl.
void launch_prep_query(sycl::queue& q, const TwindexLayerBufs& layer, const float* q_idx, int64_t nq,
                       const TwindexScratch& sc) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_q(sycl::range<1>(HEADS * D), h);
        sycl::local_accessor<float, 1> s_mu(sycl::range<1>(D), h);
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(nq), static_cast<size_t>(WG)},
                                         {1, static_cast<size_t>(WG)}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(1));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const float* qsrc = q_idx + static_cast<size_t>(qi) * HEADS * D;
            for (int i = t; i < HEADS * D; i += WG) s_q[i] = qsrc[i];
            if (t < D) s_mu[t] = layer.mu[t];
            for (int i = t; i < HIST_BINS; i += WG) sc.hist[static_cast<size_t>(qi) * HIST_BINS + i] = 0;
            if (t < 8) sc.sel_ctrl[static_cast<size_t>(qi) * 8 + t] = 0;
            sycl::group_barrier(grp);

            const int lane4 = lane * 4;
            float* qt_out = sc.q_tilde + static_cast<size_t>(qi) * HEADS * P;
            for (int j = warp; j < P; j += WARPS_PER_WG) {
                const float* brow = layer.proj_bt + static_cast<size_t>(j) * D + lane4;
                const float b0 = brow[0], b1 = brow[1], b2 = brow[2], b3 = brow[3];
                float d[HEADS];
                for (int hh = 0; hh < HEADS; ++hh) {
                    const int base = hh * D + lane4;
                    float v = sycl::fma(b0, s_q[base + 0], b1 * s_q[base + 1]);
                    v = sycl::fma(b2, s_q[base + 2], v);
                    d[hh] = sycl::fma(b3, s_q[base + 3], v);
                }
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
                reduce_4heads(sg, lane, d[0], d[1], d[2], d[3], h0, h1, h2, h3);
                if (lane == 0) {
                    qt_out[0 * P + j] = h0;
                    qt_out[1 * P + j] = h1;
                    qt_out[2 * P + j] = h2;
                    qt_out[3 * P + j] = h3;
                }
            }

            if (warp < HEADS) {
                const int hh = warp;
                const int qbase = hh * D;
                const float ql = s_q[qbase + lane];
                const float qh = s_q[qbase + lane + RPAIRS];
                const float ml = s_mu[lane];
                const float mh = s_mu[lane + RPAIRS];
                sc.alpha[(static_cast<size_t>(qi) * HEADS + hh) * RPAIRS + lane] = sycl::fma(ql, ml, qh * mh);
                sc.beta[(static_cast<size_t>(qi) * HEADS + hh) * RPAIRS + lane] = sycl::fma(qh, ml, -ql * mh);

                const int nope_d = ROT + lane * 2;
                float sn = sycl::fma(s_q[qbase + nope_d], s_mu[nope_d], s_q[qbase + nope_d + 1] * s_mu[nope_d + 1]);
                sn = warp_sum(sg, sn);
                if (lane == 0) sc.s_nope[static_cast<size_t>(qi) * HEADS + hh] = sn;
            }
        });
    });
}

// Pass 2 (fused multi-query decode path for nq in 2..4): loads codes/scales and computes native::cos/sin ONCE
// per block across all nq queries. Keeps only s_hist (4-8 KiB) in SLM and reads small query state from L1 cache
// with unroll disabled on qi to avoid VGPR spilling and maintain 100% occupancy across all 3 GPU vendors.
template <TwindexFmt Fmt>
void launch_coarse_fused_small_nq(sycl::queue& q, const TwindexLayerBufs& layer, const int32_t* steps, int64_t nq,
                                  int64_t cand_m, int64_t idx_top_k, const TwindexRopeArgs& rope,
                                  const TwindexScratch& sc, int64_t reach) {
    const int nq_i = static_cast<int>(nq);
    const int64_t need_wgs = (reach + WARPS_PER_WG - 1) / WARPS_PER_WG;
    const int64_t n_wg_x = std::max<int64_t>(1, std::min<int64_t>(COARSE_WGS, need_wgs));
    const int64_t skip_nkv = idx_top_k + (R - 1);
    const int64_t max_blocks = layer.max_blocks;
    const void* codes = layer.codes;
    const uint32_t* scales = layer.scales;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_hist(sycl::range<1>(static_cast<size_t>(nq_i) * HIST_BINS), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wg_x) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t wx = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            int64_t q_nbid[4];
            bool q_active[4];
            int64_t max_nbid = 0;
            bool any_active = false;
            for (int qi = 0; qi < nq_i; ++qi) {
                const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
                const int64_t n_kv = st[kStepNKv];
                const int64_t n_bid = st[kStepNBid] < max_blocks ? st[kStepNBid] : max_blocks;
                q_nbid[qi] = n_bid;
                q_active[qi] = (n_kv > skip_nkv && n_bid > cand_m);
                if (q_active[qi]) {
                    any_active = true;
                    if (n_bid > max_nbid) max_nbid = n_bid;
                }
            }
            if (!any_active) return;

            for (int i = t; i < nq_i * HIST_BINS; i += WG) s_hist[i] = 0;
            sycl::group_barrier(grp);

            const float cyc_hi = rope.inv_cyc_hi[lane];
            const float cyc_lo = rope.inv_cyc_lo[lane];
            const float mscale = rope.mscale;
            const int64_t warp_id = wx * WARPS_PER_WG + warp;
            const int64_t warp_stride = n_wg_x * WARPS_PER_WG;
            const int group_shift = (lane >> 3) * 8;

            for (int64_t b = warp_id; b < max_nbid; b += warp_stride) {
                float c = 0.0f, s = 0.0f;
                rope_pair_cs_fast(rope.pos_base + R * static_cast<int32_t>(b), cyc_hi, cyc_lo, mscale, c, s);
                float c0 = 0.0f, c1 = 0.0f;
                load_code_pair<Fmt>(codes, scales, b, lane, group_shift, c0, c1);

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
                for (int qi = 0; qi < nq_i; ++qi) {
                    if (!q_active[qi] || b >= q_nbid[qi]) continue;
                    const float* ap = sc.alpha + static_cast<size_t>(qi) * HEADS * RPAIRS + lane;
                    const float* bp = sc.beta + static_cast<size_t>(qi) * HEADS * RPAIRS + lane;
                    const float* qtp = sc.q_tilde + static_cast<size_t>(qi) * HEADS * P + lane * 2;
                    const float* sp = sc.s_nope + static_cast<size_t>(qi) * HEADS;
                    float d0 = sycl::fma(ap[0 * RPAIRS], c,
                                         sycl::fma(bp[0 * RPAIRS], s, lane == 0 ? sp[0] : 0.0f));
                    float d1 = sycl::fma(ap[1 * RPAIRS], c,
                                         sycl::fma(bp[1 * RPAIRS], s, lane == 0 ? sp[1] : 0.0f));
                    float d2 = sycl::fma(ap[2 * RPAIRS], c,
                                         sycl::fma(bp[2 * RPAIRS], s, lane == 0 ? sp[2] : 0.0f));
                    float d3 = sycl::fma(ap[3 * RPAIRS], c,
                                         sycl::fma(bp[3 * RPAIRS], s, lane == 0 ? sp[3] : 0.0f));
                    d0 = sycl::fma(c0, qtp[0 * P], sycl::fma(c1, qtp[0 * P + 1], d0));
                    d1 = sycl::fma(c0, qtp[1 * P], sycl::fma(c1, qtp[1 * P + 1], d1));
                    d2 = sycl::fma(c0, qtp[2 * P], sycl::fma(c1, qtp[2 * P + 1], d2));
                    d3 = sycl::fma(c0, qtp[3 * P], sycl::fma(c1, qtp[3 * P + 1], d3));

                    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
                    reduce_4heads(sg, lane, d0, d1, d2, d3, h0, h1, h2, h3);
                    if (lane == 0) {
                        float score = 0.0f;
                        score += h0 > 0.0f ? h0 : 0.0f;
                        score += h1 > 0.0f ? h1 : 0.0f;
                        score += h2 > 0.0f ? h2 : 0.0f;
                        score += h3 > 0.0f ? h3 : 0.0f;
                        const uint32_t bin = score_to_bin9(score);
                        sc.coarse_key16[static_cast<size_t>(qi) * static_cast<size_t>(max_blocks) + b] =
                            static_cast<uint16_t>(bin);
                        local_atomic_i32(s_hist[static_cast<size_t>(qi) * HIST_BINS + bin]).fetch_add(1);
                    }
                }
            }

            sycl::group_barrier(grp);
            for (int qi = 0; qi < nq_i; ++qi) {
                if (!q_active[qi]) continue;
                int32_t* g_hist = sc.hist + static_cast<size_t>(qi) * HIST_BINS;
                const int base = qi * HIST_BINS;
                for (int i = t; i < HIST_BINS; i += WG) {
                    const int32_t cnt = s_hist[base + i];
                    if (cnt > 0) global_atomic_i32(g_hist[i]).fetch_add(cnt);
                }
            }
        });
    });
}

// Pass 2 (general path for nq == 1 or nq > 4): register-pinned query parameters, 2 KiB SLM.
template <TwindexFmt Fmt>
void launch_coarse_score_hist(sycl::queue& q, const TwindexLayerBufs& layer, const int32_t* steps, int64_t nq,
                              int64_t cand_m, int64_t idx_top_k, const TwindexRopeArgs& rope,
                              const TwindexScratch& sc, int64_t reach) {
    if (nq >= 2 && nq <= 4) {
        launch_coarse_fused_small_nq<Fmt>(q, layer, steps, nq, cand_m, idx_top_k, rope, sc, reach);
        return;
    }

    const int64_t need_wgs = (reach + WARPS_PER_WG - 1) / WARPS_PER_WG;
    const int64_t n_wg_x = std::max<int64_t>(1, std::min<int64_t>(COARSE_WGS, need_wgs));
    const int64_t skip_nkv = idx_top_k + (R - 1);
    const int64_t max_blocks = layer.max_blocks;
    const void* codes = layer.codes;
    const uint32_t* scales = layer.scales;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_hist(sycl::range<1>(HIST_BINS), h);
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(nq), static_cast<size_t>(n_wg_x) * WG},
                                         {1, static_cast<size_t>(WG)}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int64_t wx = static_cast<int64_t>(it.get_group(1));
            const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
            const int64_t n_kv = st[kStepNKv];
            const int64_t n_bid = st[kStepNBid] < max_blocks ? st[kStepNBid] : max_blocks;
            if (n_kv <= skip_nkv || n_bid <= cand_m) return;

            const int t = static_cast<int>(it.get_local_id(1));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            for (int i = t; i < HIST_BINS; i += WG) s_hist[i] = 0;
            sycl::group_barrier(grp);

            const float cyc_hi = rope.inv_cyc_hi[lane];
            const float cyc_lo = rope.inv_cyc_lo[lane];
            const float mscale = rope.mscale;
            float a[HEADS], bt[HEADS], qt0[HEADS], qt1[HEADS], sn[HEADS];
            const float* qtp = sc.q_tilde + static_cast<size_t>(qi) * HEADS * P;
            const float* ap = sc.alpha + static_cast<size_t>(qi) * HEADS * RPAIRS;
            const float* bp = sc.beta + static_cast<size_t>(qi) * HEADS * RPAIRS;
            const float* sp = sc.s_nope + static_cast<size_t>(qi) * HEADS;
            for (int hh = 0; hh < HEADS; ++hh) {
                a[hh] = ap[hh * RPAIRS + lane];
                bt[hh] = bp[hh * RPAIRS + lane];
                qt0[hh] = qtp[hh * P + lane * 2];
                qt1[hh] = qtp[hh * P + lane * 2 + 1];
                sn[hh] = (lane == 0) ? sp[hh] : 0.0f;
            }

            uint16_t* out_key16 = sc.coarse_key16 + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
            const int64_t warp_id = wx * WARPS_PER_WG + warp;
            const int64_t warp_stride = n_wg_x * WARPS_PER_WG;
            const int group_shift = (lane >> 3) * 8;

            for (int64_t b = warp_id; b < n_bid; b += warp_stride) {
                float c = 0.0f, s = 0.0f;
                rope_pair_cs_fast(rope.pos_base + R * static_cast<int32_t>(b), cyc_hi, cyc_lo, mscale, c, s);
                float c0 = 0.0f, c1 = 0.0f;
                load_code_pair<Fmt>(codes, scales, b, lane, group_shift, c0, c1);

                float d0 = sycl::fma(a[0], c, sycl::fma(bt[0], s, sn[0]));
                float d1 = sycl::fma(a[1], c, sycl::fma(bt[1], s, sn[1]));
                float d2 = sycl::fma(a[2], c, sycl::fma(bt[2], s, sn[2]));
                float d3 = sycl::fma(a[3], c, sycl::fma(bt[3], s, sn[3]));
                d0 = sycl::fma(c0, qt0[0], sycl::fma(c1, qt1[0], d0));
                d1 = sycl::fma(c0, qt0[1], sycl::fma(c1, qt1[1], d1));
                d2 = sycl::fma(c0, qt0[2], sycl::fma(c1, qt1[2], d2));
                d3 = sycl::fma(c0, qt0[3], sycl::fma(c1, qt1[3], d3));

                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
                reduce_4heads(sg, lane, d0, d1, d2, d3, h0, h1, h2, h3);
                if (lane == 0) {
                    float score = 0.0f;
                    score += h0 > 0.0f ? h0 : 0.0f;
                    score += h1 > 0.0f ? h1 : 0.0f;
                    score += h2 > 0.0f ? h2 : 0.0f;
                    score += h3 > 0.0f ? h3 : 0.0f;
                    const uint32_t bin = score_to_bin9(score);
                    out_key16[b] = static_cast<uint16_t>(bin);
                    local_atomic_i32(s_hist[bin]).fetch_add(1);
                }
            }

            sycl::group_barrier(grp);
            int32_t* g_hist = sc.hist + static_cast<size_t>(qi) * HIST_BINS;
            for (int i = t; i < HIST_BINS; i += WG) {
                const int32_t cnt = s_hist[i];
                if (cnt > 0) global_atomic_i32(g_hist[i]).fetch_add(cnt);
            }
        });
    });
}

// Pass 3: find exact coarse threshold bin & counts from g_hist[511..0] (2 bins per work-item).
void launch_hist_threshold(sycl::queue& q, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cand_m,
                           int64_t idx_top_k, const TwindexScratch& sc) {
    static_assert(HIST_BINS == WG * 2, "launch_hist_threshold expects 2 bins per work-item");
    const int64_t skip_nkv = idx_top_k + (R - 1);
    const int32_t m_i32 = static_cast<int32_t>(cand_m);
    q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nq) * WG, WG), [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int64_t qi = static_cast<int64_t>(it.get_group(0));
        const int t = static_cast<int>(it.get_local_id(0));
        const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
        const int64_t n_kv = st[kStepNKv];
        const int64_t n_bid = st[kStepNBid] < max_blocks ? st[kStepNBid] : max_blocks;
        int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(qi) * 8;

        if (n_kv <= skip_nkv) {
            if (t == 0) {
                ctrl[5] = 0;
                ctrl[6] = 0;
            }
            return;
        }
        if (n_bid <= cand_m) {
            if (t == 0) {
                ctrl[5] = static_cast<int32_t>(n_bid);
                ctrl[6] = 1;
            }
            return;
        }

        const int32_t* g_hist = sc.hist + static_cast<size_t>(qi) * HIST_BINS;
        const int b_hi = (HIST_BINS - 1) - t * 2;
        const int32_t v0 = g_hist[b_hi];
        const int32_t v1 = g_hist[b_hi - 1];
        const int32_t s2 = v0 + v1;
        const int32_t incl = sycl::inclusive_scan_over_group(grp, s2, sycl::plus<int32_t>());
        const int32_t excl = incl - s2;
        if (excl < m_i32 && incl >= m_i32) {
            if (excl + v0 >= m_i32) {
                ctrl[0] = b_hi;
                ctrl[1] = excl;
                ctrl[2] = m_i32 - excl;
            } else {
                ctrl[0] = b_hi - 1;
                ctrl[1] = excl + v0;
                ctrl[2] = m_i32 - (excl + v0);
            }
            ctrl[3] = 0;
            ctrl[4] = 0;
            ctrl[5] = m_i32;
            ctrl[6] = 2;
        } else if (t == WG - 1 && incl < m_i32) {
            ctrl[0] = 0;
            ctrl[1] = 0;
            ctrl[2] = m_i32;
            ctrl[3] = 0;
            ctrl[4] = 0;
            ctrl[5] = m_i32;
            ctrl[6] = 2;
        }
    });
}

// Pass 4 (fused compaction + exact FP32 rescore): eliminates a full kernel launch and intermediate cand_ids
// round-trip, caches q_idx[qi] in 2 KiB SLM, hoists pooled key loads out of the 4-head loop, and batches
// compacted candidates through an SLM staging buffer so all 8 warps rescore in lockstep.
void launch_compact_and_rescore(sycl::queue& q, const TwindexLayerBufs& layer, const float* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t cand_m, bool with_current,
                                const TwindexScratch& sc, int64_t reach) {
    const int64_t need_wgs = (reach + WARPS_PER_WG - 1) / WARPS_PER_WG;
    const int64_t n_wg_x = std::max<int64_t>(1, std::min<int64_t>(COMPACT_WGS, need_wgs));
    const int64_t cand_stride = cand_m + 1;
    const int64_t max_blocks = layer.max_blocks;
    const float* host_pooled = layer.host_pooled;
    const float* hot_keys = layer.hot_keys;
    const int32_t* hot_tags = layer.hot_tags;
    const int64_t hot_cap = layer.hot_cap;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_q(sycl::range<1>(HEADS * D), h);
        sycl::local_accessor<int32_t, 1> s_cb(sycl::range<1>(320), h);
        sycl::local_accessor<int32_t, 1> s_cp(sycl::range<1>(320), h);
        sycl::local_accessor<int32_t, 1> s_base(sycl::range<1>(3), h);
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(nq), static_cast<size_t>(n_wg_x) * WG},
                                         {1, static_cast<size_t>(WG)}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int64_t wx = static_cast<int64_t>(it.get_group(1));
            int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(qi) * 8;
            const int32_t mode = ctrl[6];
            if (mode == 0) return;

            const int t = static_cast<int>(it.get_local_id(1));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int lane4 = lane * 4;

            const float* qsrc = q_idx + static_cast<size_t>(qi) * HEADS * D;
            for (int i = t; i < HEADS * D; i += WG) s_q[i] = qsrc[i];
            sycl::group_barrier(grp);

            // Exact same FP32 4-head ReLU summation order as qsa_select.cpp::qsa_block_scores.
            auto score_key = [&](const float* key) -> float {
                const float* kp = key + lane4;
                const float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
                float score = 0.0f;
                for (int hh = 0; hh < HEADS; ++hh) {
                    const int qo = hh * D + lane4;
                    float d = k0 * s_q[qo + 0] + k1 * s_q[qo + 1] + k2 * s_q[qo + 2] + k3 * s_q[qo + 3];
                    d = warp_sum(sg, d);
                    score += d > 0.0f ? d : 0.0f;
                }
                return score;
            };

            auto lookup_key = [&](int64_t b) -> const float* {
                if (hot_cap > 0) {
                    const int64_t slot = b & (hot_cap - 1);
                    if (hot_tags[slot] == static_cast<int32_t>(b)) return hot_keys + static_cast<size_t>(slot) * D;
                }
                return host_pooled + static_cast<size_t>(b) * D;
            };

            const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
            const int64_t n_kv = st[kStepNKv];
            const int64_t raw_nbid = st[kStepNBid];
            const int64_t n_bid = raw_nbid < max_blocks ? raw_nbid : max_blocks;
            const int64_t n_cands = ctrl[5];
            const bool has_tail = (!with_current) && ((n_kv % R) != 0);

            int32_t* out_ids = sc.cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(cand_stride);
            float* out_scores = sc.cand_scores + static_cast<size_t>(qi) * static_cast<size_t>(cand_stride);

            if (wx == 0 && warp == 0 && has_tail) {
                const float sc_tail = score_key(dead);
                if (lane == 0) out_scores[n_cands] = sc_tail + 1e9f;
            }

            if (mode == 1) {
                for (int64_t b = wx * WARPS_PER_WG + warp; b < n_cands; b += n_wg_x * WARPS_PER_WG) {
                    const float sc_val = score_key(lookup_key(b));
                    if (lane == 0) out_scores[b] = sc_val;
                }
                return;
            }

            const int32_t thr = ctrl[0];
            const int32_t gt_count = ctrl[1];
            const int32_t eq_budget = ctrl[2];
            const uint16_t* key16 = sc.coarse_key16 + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);

            int32_t buf_n = 0;
            auto flush_buf = [&]() {
                for (int32_t j = warp; j < buf_n; j += WARPS_PER_WG) {
                    const int64_t b = s_cb[j];
                    const int32_t pos = s_cp[j];
                    const float sc_val = score_key(lookup_key(b));
                    if (lane == 0) {
                        out_ids[pos] = static_cast<int32_t>(b);
                        out_scores[pos] = sc_val;
                    }
                }
                sycl::group_barrier(grp);
                buf_n = 0;
            };

            for (int64_t base = wx * WG; base < n_bid; base += n_wg_x * WG) {
                const int64_t b = base + t;
                const bool valid = b < n_bid;
                const int32_t bin = valid ? static_cast<int32_t>(key16[b]) : -1;
                const int32_t is_gt = (valid && bin > thr) ? 1 : 0;
                const int32_t is_eq = (valid && bin == thr) ? 1 : 0;

                const int32_t gt_incl = sycl::inclusive_scan_over_group(grp, is_gt, sycl::plus<int32_t>());
                const int32_t eq_incl = sycl::inclusive_scan_over_group(grp, is_eq, sycl::plus<int32_t>());
                if (t == WG - 1) {
                    s_base[0] = gt_incl > 0 ? global_atomic_i32(ctrl[3]).fetch_add(gt_incl) : 0;
                    s_base[1] = eq_incl > 0 ? global_atomic_i32(ctrl[4]).fetch_add(eq_incl) : 0;
                }
                sycl::group_barrier(grp);

                int32_t my_pos = -1;
                if (is_gt) {
                    const int32_t p = s_base[0] + gt_incl - 1;
                    if (p < gt_count) my_pos = p;
                } else if (is_eq) {
                    const int32_t p = s_base[1] + eq_incl - 1;
                    if (p < eq_budget) my_pos = gt_count + p;
                }
                const int32_t take = my_pos >= 0 ? 1 : 0;
                const int32_t take_incl = sycl::inclusive_scan_over_group(grp, take, sycl::plus<int32_t>());
                if (take) {
                    const int32_t slot = buf_n + take_incl - 1;
                    s_cb[slot] = static_cast<int32_t>(b);
                    s_cp[slot] = my_pos;
                }
                if (t == WG - 1) s_base[2] = buf_n + take_incl;
                sycl::group_barrier(grp);
                buf_n = s_base[2];
                if (buf_n >= 32) flush_buf();
            }
            if (buf_n > 0) flush_buf();
        });
    });
}

// Pass 6: register-resident exact radix top-k, fast single-block tie path, sub-group-tiled bitonic sort
// (10 WG barriers instead of 55), exact with_current union, and fused race-free hot-buffer promotion (qi == nq - 1).
template <int MAX_REG>
void launch_final_topk(sycl::queue& q, const TwindexLayerBufs& layer, int32_t* steps, int64_t nq, int64_t cap,
                       int64_t cand_m, int64_t idx_top_k, bool with_current, const TwindexScratch& sc,
                       int32_t* out_ids) {
    const int64_t cand_stride = cand_m + 1;
    const float* host_pooled = layer.host_pooled;
    float* hot_keys = layer.hot_keys;
    int32_t* hot_tags = layer.hot_tags;
    int32_t* hot_claim = layer.hot_claim;
    const int64_t hot_cap = layer.hot_cap;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_hist(sycl::range<1>(256), h);
        sycl::local_accessor<int32_t, 1> s_da(sycl::range<1>(2), h);
        sycl::local_accessor<int32_t, 1> s_wb(sycl::range<1>(1024), h);
        sycl::local_accessor<int8_t, 1> s_ww(sycl::range<1>(1024), h);
        sycl::local_accessor<int32_t, 1> s_miss(sycl::range<1>(WG), h);
        sycl::local_accessor<int32_t, 1> s_tmp(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nq) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
            const int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(qi) * 8;
            const int32_t mode = ctrl[6];
            int32_t* out = out_ids + static_cast<size_t>(qi) * static_cast<size_t>(cap);

            if (mode == 0) {
                const int64_t n_kv =
                    with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
                for (int64_t j = t; j < n_kv; j += WG) out[j] = static_cast<int32_t>(j);
                if (with_current && t == 0) {
                    st[kStepNKv] = static_cast<int32_t>(n_kv);
                    st[kStepWidth] = static_cast<int32_t>(n_kv);
                }
                return;
            }

            const int64_t n_kv =
                with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
            const int64_t n_bid = st[kStepNBid];
            const int64_t n_cands = ctrl[5];
            const bool has_tail = (!with_current) && ((n_kv % R) != 0);
            const int64_t total_c = n_cands + (has_tail ? 1 : 0);
            const int32_t target = static_cast<int32_t>(with_current ? idx_top_k : st[kStepWidth]);
            const int32_t tail_w = static_cast<int32_t>(n_kv - n_bid * R);

            const int32_t* cids = sc.cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(cand_stride);
            const float* csc = sc.cand_scores + static_cast<size_t>(qi) * static_cast<size_t>(cand_stride);

            uint32_t reg_k[MAX_REG > 0 ? MAX_REG : 1];
            int32_t reg_b[MAX_REG > 0 ? MAX_REG : 1];
            int8_t reg_w[MAX_REG > 0 ? MAX_REG : 1];
            int reg_n = 0;
            if constexpr (MAX_REG > 0) {
                for (int64_t i = t; i < total_c; i += WG) {
                    reg_k[reg_n] = order_key(csc[i]);
                    reg_b[reg_n] = (i == n_cands) ? static_cast<int32_t>(n_bid)
                                                  : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                    reg_w[reg_n] = static_cast<int8_t>(i == n_cands ? tail_w : R);
                    ++reg_n;
                }
            }

            // 4-pass 256-bin radix select on order_key(score).
            uint32_t prefix = 0u;
            int32_t above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                s_hist[t] = 0;
                sycl::group_barrier(grp);
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                if constexpr (MAX_REG > 0) {
                    for (int r = 0; r < reg_n; ++r) {
                        const uint32_t k = reg_k[r];
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic_i32(s_hist[(k >> shift) & 255u]).fetch_add(static_cast<int32_t>(reg_w[r]));
                    }
                } else {
                    for (int64_t i = t; i < total_c; i += WG) {
                        const uint32_t k = order_key(csc[i]);
                        const int32_t w = (i == n_cands) ? tail_w : R;
                        if ((k & hi_mask) == (prefix & hi_mask))
                            local_atomic_i32(s_hist[(k >> shift) & 255u]).fetch_add(w);
                    }
                }
                sycl::group_barrier(grp);
                pick_digit(grp, t, s_hist[255 - t], above, target, s_da);
                prefix |= static_cast<uint32_t>(s_da[0]) << shift;
                above = s_da[1];
                sycl::group_barrier(grp);
            }
            const uint32_t thr = prefix;
            const int32_t eq_budget = target - above;

            // Count tied cells at thr and track min block ID for the 99.9% single-block-at-threshold fast path.
            int32_t my_eq = 0;
            int32_t my_min_eq_b = INT32_MAX;
            if constexpr (MAX_REG > 0) {
                for (int r = 0; r < reg_n; ++r) {
                    if (reg_k[r] == thr) {
                        my_eq += static_cast<int32_t>(reg_w[r]);
                        if (reg_b[r] < my_min_eq_b) my_min_eq_b = reg_b[r];
                    }
                }
            } else {
                for (int64_t i = t; i < total_c; i += WG) {
                    if (order_key(csc[i]) == thr) {
                        const int32_t b = (i == n_cands) ? static_cast<int32_t>(n_bid)
                                                         : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                        my_eq += (i == n_cands) ? tail_w : R;
                        if (b < my_min_eq_b) my_min_eq_b = b;
                    }
                }
            }
            const int32_t eq_total = sycl::reduce_over_group(grp, my_eq, sycl::plus<int32_t>());

            int32_t b_cut = INT32_MAX;
            int32_t eq_rem_at_cut = 0;
            if (eq_budget <= 0) {
                b_cut = -1;
            } else if (eq_total > eq_budget) {
                if (eq_total <= R) {
                    // Single block at threshold (99.9% of F1 partial-width queries): O(1) min-reduce instead of 4 passes.
                    b_cut = sycl::reduce_over_group(grp, my_min_eq_b, sycl::minimum<int32_t>());
                    eq_rem_at_cut = eq_budget;
                } else {
                    // Multi-block exact tie: deterministic 4-pass radix select on lowest block ID.
                    uint32_t b_inv_prefix = 0u;
                    int32_t b_above = 0;
                    for (int shift = 24; shift >= 0; shift -= 8) {
                        s_hist[t] = 0;
                        sycl::group_barrier(grp);
                        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                        if constexpr (MAX_REG > 0) {
                            for (int r = 0; r < reg_n; ++r) {
                                if (reg_k[r] != thr) continue;
                                const uint32_t bk = ~static_cast<uint32_t>(reg_b[r]);
                                if ((bk & hi_mask) == (b_inv_prefix & hi_mask))
                                    local_atomic_i32(s_hist[(bk >> shift) & 255u]).fetch_add(static_cast<int32_t>(reg_w[r]));
                            }
                        } else {
                            for (int64_t i = t; i < total_c; i += WG) {
                                if (order_key(csc[i]) != thr) continue;
                                const int32_t b = (i == n_cands) ? static_cast<int32_t>(n_bid)
                                                                 : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                                const int32_t w = (i == n_cands) ? tail_w : R;
                                const uint32_t bk = ~static_cast<uint32_t>(b);
                                if ((bk & hi_mask) == (b_inv_prefix & hi_mask))
                                    local_atomic_i32(s_hist[(bk >> shift) & 255u]).fetch_add(w);
                            }
                        }
                        sycl::group_barrier(grp);
                        pick_digit(grp, t, s_hist[255 - t], b_above, eq_budget, s_da);
                        b_inv_prefix |= static_cast<uint32_t>(s_da[0]) << shift;
                        b_above = s_da[1];
                        sycl::group_barrier(grp);
                    }
                    b_cut = static_cast<int32_t>(~b_inv_prefix);
                    eq_rem_at_cut = eq_budget - b_above;
                }
            }

            // Collect winning (block_id, cell_count) pairs into SLM (<= 514 blocks -> pad to 1024).
            int32_t my_win = 0;
            auto calc_take = [&](uint32_t k, int32_t b, int32_t w) -> int32_t {
                if (k > thr) return w;
                if (k == thr) {
                    if (b < b_cut) return w;
                    if (b == b_cut) return eq_rem_at_cut < w ? eq_rem_at_cut : w;
                }
                return 0;
            };
            if constexpr (MAX_REG > 0) {
                for (int r = 0; r < reg_n; ++r)
                    if (calc_take(reg_k[r], reg_b[r], static_cast<int32_t>(reg_w[r])) > 0) ++my_win;
            } else {
                for (int64_t i = t; i < total_c; i += WG) {
                    const uint32_t k = order_key(csc[i]);
                    const int32_t b = (i == n_cands) ? static_cast<int32_t>(n_bid)
                                                     : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                    const int32_t w = (i == n_cands) ? tail_w : R;
                    if (calc_take(k, b, w) > 0) ++my_win;
                }
            }
            const int32_t win_incl = sycl::inclusive_scan_over_group(grp, my_win, sycl::plus<int32_t>());
            int32_t wpos = win_incl - my_win;
            if (t == WG - 1) s_tmp[0] = win_incl;
            for (int j = t; j < 1024; j += WG) {
                s_wb[j] = INT32_MAX;
                s_ww[j] = 0;
            }
            sycl::group_barrier(grp);
            const int32_t n_win = s_tmp[0];

            if constexpr (MAX_REG > 0) {
                for (int r = 0; r < reg_n; ++r) {
                    const int32_t tw = calc_take(reg_k[r], reg_b[r], static_cast<int32_t>(reg_w[r]));
                    if (tw > 0 && wpos < 1024) {
                        s_wb[wpos] = reg_b[r];
                        s_ww[wpos] = static_cast<int8_t>(tw);
                        ++wpos;
                    }
                }
            } else {
                for (int64_t i = t; i < total_c; i += WG) {
                    const uint32_t k = order_key(csc[i]);
                    const int32_t b = (i == n_cands) ? static_cast<int32_t>(n_bid)
                                                     : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                    const int32_t w = (i == n_cands) ? tail_w : R;
                    const int32_t tw = calc_take(k, b, w);
                    if (tw > 0 && wpos < 1024) {
                        s_wb[wpos] = b;
                        s_ww[wpos] = static_cast<int8_t>(tw);
                        ++wpos;
                    }
                }
            }
            sycl::group_barrier(grp);

            // Sub-group-tiled bitonic sort of 1024 pairs ascending by block ID.
            // Every stride <= 32 stays strictly inside each sub-group's 64-element tile, needing only group_barrier(sg),
            // cutting work-group barriers from 55 down to 10 (only strides >= 64 synchronize across warps).
            auto bitonic_cmp = [&](int pos, int partner, int sz) {
                const bool asc = ((pos & sz) == 0);
                const int32_t a = s_wb[pos];
                const int32_t b = s_wb[partner];
                if ((asc && a > b) || (!asc && a < b)) {
                    s_wb[pos] = b;
                    s_wb[partner] = a;
                    const int8_t wa = s_ww[pos];
                    s_ww[pos] = s_ww[partner];
                    s_ww[partner] = wa;
                }
            };
            // Stages sz = 2..64: each warp independently sorts two 64-element tiles (zero WG barriers!).
            for (int tile = warp; tile < 16; tile += WARPS_PER_WG) {
                const int p0 = tile * 32 + lane;
                for (int sz = 2; sz <= 64; sz <<= 1) {
                    for (int stride = sz >> 1; stride > 0; stride >>= 1) {
                        const int pos = 2 * p0 - (p0 & (stride - 1));
                        bitonic_cmp(pos, pos + stride, sz);
                        sycl::group_barrier(sg);
                    }
                }
            }
            sycl::group_barrier(grp);
            // Stages sz = 128..1024: WG barriers only for stride >= 64, then sub-group-local finish for stride 32..1.
            for (int sz = 128; sz <= 1024; sz <<= 1) {
                for (int stride = sz >> 1; stride >= 64; stride >>= 1) {
                    for (int p = t; p < 512; p += WG) {
                        const int pos = 2 * p - (p & (stride - 1));
                        bitonic_cmp(pos, pos + stride, sz);
                    }
                    sycl::group_barrier(grp);
                }
                for (int tile = warp; tile < 16; tile += WARPS_PER_WG) {
                    const int p0 = tile * 32 + lane;
                    for (int stride = 32; stride > 0; stride >>= 1) {
                        const int pos = 2 * p0 - (p0 & (stride - 1));
                        bitonic_cmp(pos, pos + stride, sz);
                        sycl::group_barrier(sg);
                    }
                }
                sycl::group_barrier(grp);
            }

            // Prefix-sum cell weights and write ascending cell IDs (3 chunks cover up to 768 winning blocks).
            int32_t chunk_base = 0;
            for (int c = 0; c < 3; ++c) {
                const int idx = c * WG + t;
                const int32_t w = (idx < n_win) ? static_cast<int32_t>(s_ww[idx]) : 0;
                const int32_t incl = sycl::inclusive_scan_over_group(grp, w, sycl::plus<int32_t>());
                const int32_t off = chunk_base + incl - w;
                if (idx < n_win && w > 0) {
                    const int32_t blk = s_wb[idx];
                    for (int32_t j = 0; j < w; ++j) out[off + j] = blk * R + j;
                }
                if (t == WG - 1) s_tmp[1] = incl;
                sycl::group_barrier(grp);
                chunk_base += s_tmp[1];
                sycl::group_barrier(grp);
            }

            // Exact qsa_block_topk_with_current union of current block + kStepWidth update.
            if (with_current && t == 0) {
                const int32_t n = static_cast<int32_t>(n_kv);
                const int32_t complete = n - (n % R);
                int32_t width = target;
                if (n != complete) {
                    for (int32_t cell = complete; cell < n; ++cell) out[width++] = cell;
                } else if (n > width && out[width - 1] != n - 1) {
                    for (int32_t cell = n - R; cell < n; ++cell) out[width++] = cell;
                }
                st[kStepNKv] = n;
                st[kStepWidth] = width;
            }

            // Fused race-free hot-buffer promotion: only the final query WG (qi == nq - 1) updates hot_keys/hot_tags.
            // Promotes all candidate blocks (n_cands) so runner-up candidates also hit VRAM on consecutive decode
            // steps and multi-query verify windows, with winning top-k blocks taking priority on hash collisions.
            if (qi == nq - 1 && hot_cap > 0 && hot_keys != nullptr && hot_tags != nullptr && hot_claim != nullptr) {
                int32_t n_comp = n_win;
                if (n_comp > 0 && s_wb[n_comp - 1] == static_cast<int32_t>(n_bid)) --n_comp;
                if (n_comp > kTwindexMaxWin) n_comp = kTwindexMaxWin;
                const int64_t mask = hot_cap - 1;
                for (int64_t j = t; j < n_cands; j += WG) {
                    const int32_t b = (mode == 1) ? static_cast<int32_t>(j) : cids[j];
                    const int64_t slot = static_cast<int64_t>(b) & mask;
                    if (hot_tags[slot] != b) hot_claim[slot] = b;
                }
                sycl::group_barrier(grp);
                for (int32_t j = t; j < n_comp; j += WG) {
                    const int32_t b = s_wb[j];
                    const int64_t slot = static_cast<int64_t>(b) & mask;
                    if (hot_tags[slot] != b) hot_claim[slot] = b;
                }
                sycl::group_barrier(grp);

                for (int64_t base = 0; base < n_cands; base += WG) {
                    const int64_t idx = base + t;
                    int32_t is_m = 0;
                    int32_t b = -1;
                    if (idx < n_cands) {
                        b = (mode == 1) ? static_cast<int32_t>(idx) : cids[idx];
                        const int64_t slot = static_cast<int64_t>(b) & mask;
                        if (hot_tags[slot] != b && hot_claim[slot] == b) is_m = 1;
                    }
                    const int32_t incl = sycl::inclusive_scan_over_group(grp, is_m, sycl::plus<int32_t>());
                    if (is_m) s_miss[incl - 1] = b;
                    if (t == WG - 1) s_tmp[1] = incl;
                    sycl::group_barrier(grp);
                    const int32_t n_m = s_tmp[1];
                    for (int32_t m = warp; m < n_m; m += WARPS_PER_WG) {
                        const int32_t mb = s_miss[m];
                        const int64_t slot = static_cast<int64_t>(mb) & mask;
                        const float* src = host_pooled + static_cast<size_t>(mb) * D + static_cast<ptrdiff_t>(lane) * 4;
                        float* dst = hot_keys + static_cast<size_t>(slot) * D + static_cast<ptrdiff_t>(lane) * 4;
                        dst[0] = src[0];
                        dst[1] = src[1];
                        dst[2] = src[2];
                        dst[3] = src[3];
                        if (lane == 0) hot_tags[slot] = mb;
                    }
                    sycl::group_barrier(grp);
                }
            }
        });
    });
}

void validate_layer(const TwindexLayerBufs& layer, const char* who) {
    if (!layer.mu || !layer.proj_a || !layer.proj_bt || !layer.host_pooled || !layer.codes || layer.max_blocks <= 0)
        throw std::invalid_argument(std::string(who) + ": invalid TwindexLayerBufs");
    if (layer.fmt == TwindexFmt::Nvfp4 && !layer.scales)
        throw std::invalid_argument(std::string(who) + ": NVFP4 requires scales buffer");
    if (layer.hot_cap < 0 || (layer.hot_cap > 0 && (layer.hot_cap & (layer.hot_cap - 1)) != 0))
        throw std::invalid_argument(std::string(who) + ": hot_cap must be 0 or power of 2");
    if (layer.hot_cap > 0 && (!layer.hot_keys || !layer.hot_tags || !layer.hot_claim))
        throw std::invalid_argument(std::string(who) + ": hot_cap > 0 requires hot buffers");
}

}  // namespace

TwindexRopeArgs twindex_make_rope_args(const RopeScaling& rs, int n_rot, bool bf16_table, int32_t pos_base) {
    TwindexRopeArgs out;
    out.pos_base = pos_base;
    out.bf16_table = bf16_table;
    if (n_rot != ROT) throw std::invalid_argument("twindex_make_rope_args: only n_rot == 64 supported");
    const bool scaled = rs.type != RopeScalingType::None;
    const RopeKernelArgs ka = rs.kernel_args(n_rot);
    out.mscale = scaled ? static_cast<float>(rs.mscale()) : 1.0f;
    constexpr double kInvTwoPi = 1.0 / (2.0 * 3.14159265358979323846);
    for (int pair = 0; pair < RPAIRS; ++pair) {
        const double denom = std::pow(rs.freq_base, 2.0 * static_cast<double>(pair) / static_cast<double>(n_rot));
        const double extrap = 1.0 / denom;
        double inv_f = extrap;
        if (scaled) {
            const double interp = rs.freq_scale() / denom;
            const double ramp = static_cast<double>(rope_yarn_ramp(ka.corr_low, ka.corr_high, pair)) *
                                static_cast<double>(ka.ext_factor);
            inv_f = interp * (1.0 - ramp) + extrap * ramp;
        }
        out.inv_freq[pair] = static_cast<float>(inv_f);
        const double inv_cyc = inv_f * kInvTwoPi;
        const float hi = static_cast<float>(inv_cyc);
        out.inv_cyc_hi[pair] = hi;
        out.inv_cyc_lo[pair] = static_cast<float>(inv_cyc - static_cast<double>(hi));
    }
    return out;
}

uint64_t twindex_codes_bytes(int64_t max_blocks, TwindexFmt fmt) {
    if (max_blocks <= 0) return 0;
    const uint64_t per = (fmt == TwindexFmt::Nvfp4) ? 32u : static_cast<uint64_t>(P) * 2u;
    return align_up64(static_cast<uint64_t>(max_blocks) * per);
}

uint64_t twindex_scales_bytes(int64_t max_blocks, TwindexFmt fmt) {
    if (max_blocks <= 0 || fmt != TwindexFmt::Nvfp4) return 0;
    return align_up64(static_cast<uint64_t>(max_blocks) * sizeof(uint32_t));
}

uint64_t twindex_scratch_bytes(int64_t max_nq, int64_t max_blocks, int64_t cand_m) {
    if (max_nq <= 0 || max_blocks <= 0 || cand_m <= 0) return 0;
    const uint64_t nq = static_cast<uint64_t>(max_nq);
    const uint64_t cs = static_cast<uint64_t>(cand_m + 1);
    uint64_t n = 0;
    n += align_up64(nq * HEADS * P * sizeof(float));
    n += align_up64(nq * HEADS * RPAIRS * sizeof(float));
    n += align_up64(nq * HEADS * RPAIRS * sizeof(float));
    n += align_up64(nq * HEADS * sizeof(float));
    n += align_up64(nq * static_cast<uint64_t>(max_blocks) * sizeof(uint16_t));
    n += align_up64(nq * HIST_BINS * sizeof(int32_t));
    n += align_up64(nq * 8u * sizeof(int32_t));
    n += align_up64(nq * cs * sizeof(int32_t));
    n += align_up64(nq * cs * sizeof(float));
    return n + 256u;
}

uint64_t twindex_scratch_init(int64_t max_nq, int64_t max_blocks, int64_t cand_m, void* base, TwindexScratch& sc) {
    sc = TwindexScratch{};
    sc.max_nq = max_nq;
    sc.max_blocks = max_blocks;
    sc.cand_m = cand_m;
    if (!base || max_nq <= 0 || max_blocks <= 0 || cand_m <= 0) return 0;
    auto* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> void* {
        void* r = p + off;
        off += align_up64(bytes);
        return r;
    };
    const uint64_t nq = static_cast<uint64_t>(max_nq);
    const uint64_t cs = static_cast<uint64_t>(cand_m + 1);
    sc.q_tilde = static_cast<float*>(take(nq * HEADS * P * sizeof(float)));
    sc.alpha = static_cast<float*>(take(nq * HEADS * RPAIRS * sizeof(float)));
    sc.beta = static_cast<float*>(take(nq * HEADS * RPAIRS * sizeof(float)));
    sc.s_nope = static_cast<float*>(take(nq * HEADS * sizeof(float)));
    sc.coarse_key16 = static_cast<uint16_t*>(take(nq * static_cast<uint64_t>(max_blocks) * sizeof(uint16_t)));
    sc.hist = static_cast<int32_t*>(take(nq * HIST_BINS * sizeof(int32_t)));
    sc.sel_ctrl = static_cast<int32_t*>(take(nq * 8u * sizeof(int32_t)));
    sc.cand_ids = static_cast<int32_t*>(take(nq * cs * sizeof(int32_t)));
    sc.cand_scores = static_cast<float*>(take(nq * cs * sizeof(float)));
    return off;
}

void twindex_reset_hot(const TwindexLayerBufs& layer, void* stream) {
    if (layer.hot_cap <= 0 || !layer.hot_tags || !layer.hot_claim) return;
    auto& q = queue_for(stream);
    int32_t* tags = layer.hot_tags;
    int32_t* claim = layer.hot_claim;
    const int64_t cap = layer.hot_cap;
    const auto ev = q.parallel_for(sycl::range<1>(static_cast<size_t>(cap)), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        tags[i] = -1;
        claim[i] = -1;
    });
    finish(stream, ev, "twindex_reset_hot");
}

void twindex_compress_range(const TwindexLayerBufs& layer, int64_t b0, int64_t count, const TwindexRopeArgs& rope,
                            void* stream) {
    if (count <= 0) return;
    validate_layer(layer, "twindex_compress_range");
    if (b0 < 0 || b0 + count > layer.max_blocks)
        throw std::invalid_argument("twindex_compress_range: block range out of bounds");
    const int64_t hot_start = (layer.hot_cap > 0 && count > layer.hot_cap) ? (b0 + count - layer.hot_cap) : b0;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_res(sycl::range<1>(D), h);
        sycl::local_accessor<float, 1> s_code(sycl::range<1>(P), h);
        sycl::local_accessor<uint8_t, 1> s_sc(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(count) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t b = b0 + static_cast<int64_t>(it.get_group(0));
            compress_one_block(it, layer, b, layer.hot_cap > 0 && b >= hot_start, rope,
                               &s_res[0], &s_code[0], &s_sc[0]);
        });
    });
    finish(stream, ev, "twindex_compress_range");
}

void twindex_compress_steps(const TwindexLayerBufs& layer, const int32_t* pos_dev, int pos_stride, int n_steps,
                            int64_t max_cells, const TwindexRopeArgs& rope, void* stream) {
    if (n_steps <= 0) return;
    validate_layer(layer, "twindex_compress_steps");
    if (!pos_dev || max_cells <= 0) throw std::invalid_argument("twindex_compress_steps: invalid pos_dev/max_cells");
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_res(sycl::range<1>(D), h);
        sycl::local_accessor<float, 1> s_code(sycl::range<1>(P), h);
        sycl::local_accessor<uint8_t, 1> s_sc(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_steps) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int step = static_cast<int>(it.get_group(0));
            const int32_t pos = pos_dev[static_cast<size_t>(step) * static_cast<size_t>(pos_stride)];
            if (pos < R - 1 || (pos % R) != (R - 1) || static_cast<int64_t>(pos) >= max_cells) return;
            const int64_t b = static_cast<int64_t>(pos) / R;
            if (b >= layer.max_blocks) return;
            compress_one_block(it, layer, b, layer.hot_cap > 0, rope, &s_res[0], &s_code[0], &s_sc[0]);
        });
    });
    finish(stream, ev, "twindex_compress_steps");
}

void twindex_compress_steps_layers(const TwindexCompressLayers& batch, const int32_t* pos_dev, int pos_stride,
                                   int n_steps, int64_t max_cells, const TwindexRopeArgs& rope, void* stream) {
    if (n_steps <= 0 || batch.n <= 0) return;
    if (batch.n > TwindexCompressLayers::kMax || !pos_dev || max_cells <= 0)
        throw std::invalid_argument("twindex_compress_steps_layers: invalid batch or parameters");
    for (int i = 0; i < batch.n; ++i) validate_layer(batch.layers[i], "twindex_compress_steps_layers");
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_res(sycl::range<1>(D), h);
        sycl::local_accessor<float, 1> s_code(sycl::range<1>(P), h);
        sycl::local_accessor<uint8_t, 1> s_sc(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(batch.n) * static_cast<size_t>(n_steps) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t wg_idx = static_cast<int64_t>(it.get_group(0));
            const int li = static_cast<int>(wg_idx / n_steps);
            const int step = static_cast<int>(wg_idx % n_steps);
            const int32_t pos = pos_dev[static_cast<size_t>(step) * static_cast<size_t>(pos_stride)];
            if (pos < R - 1 || (pos % R) != (R - 1) || static_cast<int64_t>(pos) >= max_cells) return;
            const TwindexLayerBufs& layer = batch.layers[li];
            const int64_t b = static_cast<int64_t>(pos) / R;
            if (b >= layer.max_blocks) return;
            compress_one_block(it, layer, b, layer.hot_cap > 0, rope, &s_res[0], &s_code[0], &s_sc[0]);
        });
    });
    finish(stream, ev, "twindex_compress_steps_layers");
}

void twindex_select(const TwindexLayerBufs& layer, const float* dead, const float* q_idx, int32_t* steps_dev,
                    int64_t nq, int64_t cap, int64_t cand_m, bool with_current, const QsaShapes& s,
                    const TwindexRopeArgs& rope, const TwindexScratch& sc, int32_t* out_ids, void* stream,
                    int64_t active_blocks) {
    if (nq <= 0) return;
    validate_layer(layer, "twindex_select");
    if (!dead || !q_idx || !steps_dev || !out_ids)
        throw std::invalid_argument("twindex_select: null input/output pointer");
    if (s.idx_dim != D || s.idx_n_head != HEADS || s.idx_block != R || s.idx_top_k <= 0 || s.idx_top_k > 2048 ||
        (s.idx_top_k % R) != 0)
        throw std::invalid_argument("twindex_select: unsupported QSA indexer geometry");
    const int64_t min_cap = with_current ? (s.idx_top_k + R) : qsa_selection_width(kTopkMaxCells, s);
    if (cap < min_cap) throw std::invalid_argument("twindex_select: out_ids cap too small");
    if (nq > sc.max_nq || layer.max_blocks > sc.max_blocks || cand_m < s.idx_top_k / R || cand_m > sc.cand_m)
        throw std::invalid_argument("twindex_select: scratch capacity exceeded");

    auto& q = queue_for(stream);
    const int64_t reach = (active_blocks > 0 && active_blocks < layer.max_blocks) ? active_blocks : layer.max_blocks;

    // Pass 1: query projection & shared RoPE coefficients + zero histograms/control.
    launch_prep_query(q, layer, q_idx, nq, sc);

    // Pass 2: fused coarse scan (fast SFU RoPE + multi-query code reuse for nq=2..4) + 9-bit SLM histogram.
    if (layer.fmt == TwindexFmt::Nvfp4)
        launch_coarse_score_hist<TwindexFmt::Nvfp4>(q, layer, steps_dev, nq, cand_m, s.idx_top_k, rope, sc, reach);
    else if (layer.fmt == TwindexFmt::Fp16)
        launch_coarse_score_hist<TwindexFmt::Fp16>(q, layer, steps_dev, nq, cand_m, s.idx_top_k, rope, sc, reach);
    else
        launch_coarse_score_hist<TwindexFmt::Bf16>(q, layer, steps_dev, nq, cand_m, s.idx_top_k, rope, sc, reach);

    // Pass 3: exact threshold bin & candidate budget from 512-bin histogram.
    launch_hist_threshold(q, steps_dev, nq, layer.max_blocks, cand_m, s.idx_top_k, sc);

    // Pass 4: fused compaction + exact FP32 rescore from VRAM hot buffer / host USM pooled keys (+ dead tail).
    launch_compact_and_rescore(q, layer, dead, q_idx, steps_dev, nq, cand_m, with_current, sc, reach);

    // Pass 5: register-resident exact radix top-k + sub-group-tiled bitonic sort + priority hot-buffer promotion.
    if (cand_m + 1 <= WG * 9)
        launch_final_topk<9>(q, layer, steps_dev, nq, cap, cand_m, s.idx_top_k, with_current, sc, out_ids);
    else
        launch_final_topk<0>(q, layer, steps_dev, nq, cap, cand_m, s.idx_top_k, with_current, sc, out_ids);

    if (!stream) core::Runtime::get().finish(q);
}

void twindex_select_const_steps(const TwindexLayerBufs& layer, const float* dead, const float* q_idx,
                                const int32_t* steps_dev, int64_t nq, int64_t cap, int64_t cand_m, const QsaShapes& s,
                                const TwindexRopeArgs& rope, const TwindexScratch& sc, int32_t* out_ids, void* stream,
                                int64_t active_blocks) {
    twindex_select(layer, dead, q_idx, const_cast<int32_t*>(steps_dev), nq, cap, cand_m, false, s, rope, sc, out_ids,
                   stream, active_blocks);
}

}  // namespace strata::kernels
