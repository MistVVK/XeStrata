// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/twindex.cpp - hardware-independent SYCL 2020 implementation of Twindex
// (arXiv:2611.25078) compressed QSA index cache, 4-launch fused coarse-to-fine band
// screening (10-bit histogram), single-read multi-query union exact FP32 rescore over
// host USM pooled keys + 4-way set-associative VRAM hot buffer with VRAM miss-staging,
// and register-resident exact radix top-k selection.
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
#include <string>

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
constexpr int HIST_BINS = kTwindexHistBins;  // 1024
constexpr int HOT_WAYS = kTwindexHotWays;    // 4
constexpr int CTRL_STRIDE = 12;
constexpr int MAX_BATCH = kTwindexMaxBatch;  // 4
constexpr size_t kQElems = static_cast<size_t>(HEADS) * static_cast<size_t>(D);
constexpr size_t kQtElems = static_cast<size_t>(HEADS) * static_cast<size_t>(P);
constexpr float kTwoPiF = 6.28318530717958647692f;

// Band-only rescore upper margin on the 10-bit (32 bins/octave, ~3.1%/bin) coarse histogram.
// Blocks strictly above thr_mid + 8 (~+28% above the 512th-block coarse score, >4x NVFP4 RMS noise)
// skip exact rescore while keeping the full cand_m lower threshold (thr_lo = thr_m) so candidate
// recall matches full M-block screening across both flat and peaky score distributions.
constexpr int32_t kBandHiMargin = 8;
constexpr int32_t kSureReserveBlocks = 16;   // keep >= 16 blocks (64 cells) for exact band selection

// Branchless 4-op IEEE-754 ALU decode for E2M1 FP4 nibble (0, 0.5, 1, 1.5, 2, 3, 4, 6 with sign bit).
// Avoids dynamic constant-array indexing inside the coarse-scan inner loop on all 3 GPU architectures.
inline float decode_fp4_nibble(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const uint32_t sign = (nib & 8u) << 28;
    const uint32_t adj = (mag > 1u) ? (mag + 252u) : (mag * 252u);
    return sycl::bit_cast<float>(sign | (adj << 22));
}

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

// Hardware-independent wave width derived from reported compute units:
// keeps one exact wave at short contexts and two waves at long contexts across all 3 GPU vendors.
inline int64_t device_wave_wgs(sycl::queue& q) {
    const int64_t cu = static_cast<int64_t>(q.get_device().get_info<sycl::info::device::max_compute_units>());
    return std::clamp<int64_t>(cu, 32, 64);
}

inline int64_t scratch_eff_nq(int64_t max_nq) {
    return std::min<int64_t>(max_nq, MAX_BATCH);
}

inline int64_t scratch_max_miss(int64_t max_nq, int64_t cand_m) {
    return std::min<int64_t>(cand_m * scratch_eff_nq(max_nq), 2048);
}

// IEEE-754 order-preserving key (matches src/kernels/xe/qsa_select.cpp).
inline uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Maps non-negative coarse score to 10-bit bin [0..1023] covering exponent [112..143] (2^-15..2^17) x 5 mantissa bits.
// 4 KiB SLM per WG preserves full occupancy across all 3 GPU vendors while halving LDS atomic contention vs 512 bins.
inline uint32_t score_to_bin10(float s) {
    if (!(s > 0.0f)) return 0u;
    const uint32_t bits = sycl::bit_cast<uint32_t>(s);
    const uint32_t raw = (bits >> 18) & 0x1FFFu;   // 8 exp bits | 5 mantissa bits
    constexpr uint32_t kBase = 112u << 5;          // 3584 (2^-15)
    constexpr uint32_t kMax = (144u << 5) - 1u;    // 4607 (just below 2^17)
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

// Compact RoPE parameters for compression kernels (keeps multi-layer kernel args well below
// Intel Level Zero IGC's 2048-byte kernel argument limit).
struct CompressRope {
    float inv_freq[RPAIRS] = {};
    float mscale = 1.0f;
    int32_t pos_base = 0;
    bool bf16_table = false;
};

inline CompressRope make_compress_rope(const TwindexRopeArgs& r) {
    CompressRope cr;
    for (int i = 0; i < RPAIRS; ++i) cr.inv_freq[i] = r.inv_freq[i];
    cr.mscale = r.mscale;
    cr.pos_base = r.pos_base;
    cr.bf16_table = r.bf16_table;
    return cr;
}

struct CompressLayerPtrs {
    const float* mu = nullptr;
    const float* proj_a = nullptr;
    const float* host_pooled = nullptr;
    void* codes = nullptr;
    uint32_t* scales = nullptr;
    float* hot_keys = nullptr;
    int32_t* hot_tags = nullptr;
};

struct CompressLayersPacked {
    CompressLayerPtrs layers[TwindexCompressLayers::kMax] = {};
    int64_t max_blocks = 0;
    int64_t hot_cap = 0;
    TwindexFmt fmt = TwindexFmt::Nvfp4;
    int n = 0;
};

inline CompressLayerPtrs pack_compress_layer(const TwindexLayerBufs& layer) {
    return CompressLayerPtrs{layer.mu, layer.proj_a, layer.host_pooled, layer.codes,
                             layer.scales, layer.hot_keys, layer.hot_tags};
}

// Exact RoPE cos/sin for offline/online block compression (matches native_qsa_indexer.cpp).
inline void rope_pair_cs_exact(int32_t rope_pos, int pair, const CompressRope& rope, float& c, float& s) {
    const float angle = static_cast<float>(rope_pos) * rope.inv_freq[pair];
    c = sycl::cos(angle) * rope.mscale;
    s = sycl::sin(angle) * rope.mscale;
    if (rope.bf16_table) {
        c = f32_from_bf16(bf16_from_f32(c));
        s = f32_from_bf16(bf16_from_f32(s));
    }
}

// Fast SFU RoPE cos/sin for coarse screening: double-split cycle reduction keeps angle in [0, 2pi)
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
        c0 = decode_fp4_nibble(byte & 15u) * sc_val;
        c1 = decode_fp4_nibble(byte >> 4) * sc_val;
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

// 4-way set-associative VRAM hot-cache lookup (16 contiguous tag bytes per set).
inline int64_t lookup_hot_4way(const int32_t* hot_tags, int64_t hot_set_mask, int32_t b) {
    const int64_t base_slot = (static_cast<int64_t>(b) & hot_set_mask) * HOT_WAYS;
    if (hot_tags[base_slot + 0] == b) return base_slot + 0;
    if (hot_tags[base_slot + 1] == b) return base_slot + 1;
    if (hot_tags[base_slot + 2] == b) return base_slot + 2;
    if (hot_tags[base_slot + 3] == b) return base_slot + 3;
    return -1;
}

// Shared device helper: compresses one completed block `b` from layer.host_pooled[b] into VRAM codes/scales,
// optionally populating hot_keys/hot_tags. Any `hot_cap` consecutive blocks map bijectively onto the 4-way
// sets with zero atomics and zero collisions: set = b & (n_sets - 1), way = (b / n_sets) & 3.
inline void compress_one_block(const sycl::nd_item<1>& it, const CompressLayerPtrs& layer, int64_t hot_cap,
                               TwindexFmt fmt, int64_t b, bool write_hot, const CompressRope& rope, float* s_res,
                               float* s_code, uint8_t* s_sc) {
    const auto grp = it.get_group();
    const sycl::sub_group sg = it.get_sub_group();
    const int t = static_cast<int>(it.get_local_id(0));
    const int warp = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());

    int64_t hot_slot = -1;
    if (write_hot && hot_cap > 0) {
        const int64_t n_sets = hot_cap / HOT_WAYS;
        const int64_t set = b & (n_sets - 1);
        const int64_t way = (b / n_sets) & (HOT_WAYS - 1);
        hot_slot = set * HOT_WAYS + way;
    }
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

    if (fmt == TwindexFmt::Fp16) {
        if (t < P) {
            auto* dst = reinterpret_cast<uint16_t*>(layer.codes) + static_cast<size_t>(b) * P;
            dst[t] = f16_from_f32(s_code[t]);
        }
    } else if (fmt == TwindexFmt::Bf16) {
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

// Launch 1: fused query projection + register-pinned contiguous-block coarse scan + 10-bit SLM histogram.
// Each warp streams a contiguous range [b_start, b_end) so codes/scales/bins hit L1 sequentially and
// RoPE cos/sin advances via 4-FMA complex rotation (refreshed every 32 blocks; max err < 1.6e-6 up to 1M ctx),
// eliminating per-block SFU cos/sin bottlenecks. 7.5 KiB SLM keeps 100% occupancy for both nq=1 and nq=2..4.
template <TwindexFmt Fmt>
void launch_prep_and_coarse(sycl::queue& q, const TwindexLayerBufs& layer, const float* q_idx, const int32_t* steps,
                            int64_t nq, int64_t cand_m, int64_t idx_top_k, bool with_current,
                            const TwindexRopeArgs& rope, const TwindexScratch& sc, int64_t reach, int sink_blocks,
                            int local_blocks) {
    const int64_t wave = device_wave_wgs(q);
    const int64_t target_total = (reach > wave * 512) ? (wave * 2) : wave;
    const int64_t want_x = std::max<int64_t>(1, (target_total + nq - 1) / nq);
    const int64_t need_x = std::max<int64_t>(1, (reach + WARPS_PER_WG - 1) / WARPS_PER_WG);
    const int64_t n_wg_x = std::min<int64_t>(want_x, need_x);
    const int64_t skip_nkv = idx_top_k + (R - 1);
    const int64_t max_blocks = layer.max_blocks;
    const void* codes = layer.codes;
    const uint32_t* scales = layer.scales;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_q(sycl::range<1>(kQElems), h);
        sycl::local_accessor<float, 1> s_mu(sycl::range<1>(static_cast<size_t>(D)), h);
        sycl::local_accessor<float, 1> s_qt(sycl::range<1>(kQtElems), h);
        sycl::local_accessor<int32_t, 1> s_hist(sycl::range<1>(static_cast<size_t>(HIST_BINS)), h);
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(nq), static_cast<size_t>(n_wg_x) * WG},
                                         {1, static_cast<size_t>(WG)}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int64_t wx = static_cast<int64_t>(it.get_group(1));
            const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
            const int64_t n_kv =
                with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
            const int64_t n_bid = st[kStepNBid] < max_blocks ? st[kStepNBid] : max_blocks;
            if (n_kv <= skip_nkv || n_bid <= cand_m) return;

            const int t = static_cast<int>(it.get_local_id(1));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());

            const float* qsrc = q_idx + static_cast<size_t>(qi) * kQElems;
            for (int i = t; i < static_cast<int>(kQElems); i += WG) s_q[i] = qsrc[i];
            if (t < D) s_mu[t] = layer.mu[t];
            for (int i = t; i < HIST_BINS; i += WG) s_hist[i] = 0;
            sycl::group_barrier(grp);

            // Project q_tilde [4, 64] from L2-cached proj_bt [64, 128] into SLM (8 iterations/warp).
            const int lane4 = lane * 4;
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
                    s_qt[0 * P + j] = h0;
                    s_qt[1 * P + j] = h1;
                    s_qt[2 * P + j] = h2;
                    s_qt[3 * P + j] = h3;
                }
            }
            sycl::group_barrier(grp);

            // Pin per-lane query coefficients in registers; each lane holds its own partial nope dot product
            // so reduce_4heads folds all 32 lanes directly without a separate nope warp_sum.
            const float cyc_hi = rope.inv_cyc_hi[lane];
            const float cyc_lo = rope.inv_cyc_lo[lane];
            const float dc = rope.step_cos[lane];
            const float ds = rope.step_sin[lane];
            const float mscale = rope.mscale;
            const float ml = s_mu[lane];
            const float mh = s_mu[lane + RPAIRS];
            const int nope_d = ROT + lane * 2;
            const float mn0 = s_mu[nope_d];
            const float mn1 = s_mu[nope_d + 1];
            float a[HEADS], bt[HEADS], qt0[HEADS], qt1[HEADS], sn[HEADS];
            for (int hh = 0; hh < HEADS; ++hh) {
                const int qbase = hh * D;
                const float ql = s_q[qbase + lane];
                const float qh = s_q[qbase + lane + RPAIRS];
                a[hh] = sycl::fma(ql, ml, qh * mh);
                bt[hh] = sycl::fma(qh, ml, -ql * mh);
                qt0[hh] = s_qt[hh * P + lane * 2];
                qt1[hh] = s_qt[hh * P + lane * 2 + 1];
                sn[hh] = sycl::fma(s_q[qbase + nope_d], mn0, s_q[qbase + nope_d + 1] * mn1);
            }

            uint16_t* out_bins = sc.coarse_bins + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
            const int64_t warp_id = wx * WARPS_PER_WG + warp;
            const int64_t total_warps = n_wg_x * WARPS_PER_WG;
            const int64_t chunk = (n_bid + total_warps - 1) / total_warps;
            const int64_t b_start = warp_id * chunk;
            const int64_t b_end = (b_start + chunk < n_bid) ? (b_start + chunk) : n_bid;
            const int group_shift = (lane >> 3) * 8;

            int32_t rem = 0;
            float c = 0.0f, s = 0.0f;
            for (int64_t b = b_start; b < b_end; ++b) {
                if (rem == 0) {
                    rope_pair_cs_fast(rope.pos_base + R * static_cast<int32_t>(b), cyc_hi, cyc_lo, mscale, c, s);
                    rem = 31;
                } else {
                    const float nc = sycl::fma(c, dc, -s * ds);
                    const float ns = sycl::fma(s, dc, c * ds);
                    c = nc;
                    s = ns;
                    --rem;
                }
                uint32_t bin = HIST_BINS - 1u;
                if (!(b < sink_blocks || b >= n_bid - local_blocks)) {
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
                        bin = score_to_bin10(score);
                    }
                }
                if (lane == 0) {
                    out_bins[b] = static_cast<uint16_t>(bin);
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

// Launch 2: compute band-only rescore thresholds from g_hist[1023..0] (4 bins/thread) and immediately
// zero g_hist & sc.miss_count[0] in place so sc.hist remains zero after every call (graph-replay safe).
void launch_hist_threshold_and_reset(sycl::queue& q, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                     int64_t cand_m, int64_t idx_top_k, bool with_current, const TwindexScratch& sc) {
    static_assert(HIST_BINS == WG * 4, "launch_hist_threshold_and_reset expects 4 bins per work-item");
    const int64_t skip_nkv = idx_top_k + (R - 1);
    const int32_t m_i32 = static_cast<int32_t>(cand_m);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_cum(sycl::range<1>(static_cast<size_t>(HIST_BINS)), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nq) * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            if (qi == 0 && t == 0 && sc.miss_count != nullptr) sc.miss_count[0] = 0;

            const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
            const int64_t n_kv =
                with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
            const int64_t n_bid = st[kStepNBid] < max_blocks ? st[kStepNBid] : max_blocks;
            int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(qi) * CTRL_STRIDE;

            if (n_kv <= skip_nkv) {
                if (t == 0) {
                    ctrl[2] = 0;
                    ctrl[8] = 0;
                    ctrl[9] = 0;
                }
                return;
            }
            if (n_bid <= cand_m) {
                if (t == 0) {
                    ctrl[2] = 0;
                    ctrl[8] = static_cast<int32_t>(n_bid);
                    ctrl[9] = 1;
                }
                return;
            }

            int32_t* g_hist = sc.hist + static_cast<size_t>(qi) * HIST_BINS;
            const int b0 = (HIST_BINS - 1) - t * 4;
            const int32_t v0 = g_hist[b0];
            const int32_t v1 = g_hist[b0 - 1];
            const int32_t v2 = g_hist[b0 - 2];
            const int32_t v3 = g_hist[b0 - 3];
            g_hist[b0] = 0;
            g_hist[b0 - 1] = 0;
            g_hist[b0 - 2] = 0;
            g_hist[b0 - 3] = 0;

            const int32_t s4 = v0 + v1 + v2 + v3;
            const int32_t incl = sycl::inclusive_scan_over_group(grp, s4, sycl::plus<int32_t>());
            const int32_t excl = incl - s4;
            s_cum[b0] = excl + v0;
            s_cum[b0 - 1] = excl + v0 + v1;
            s_cum[b0 - 2] = excl + v0 + v1 + v2;
            s_cum[b0 - 3] = incl;
            sycl::group_barrier(grp);

            if (t == 0) {
                auto find_bin = [&](int32_t need) -> int32_t {
                    int32_t lo = 0;
                    int32_t hi = HIST_BINS - 1;
                    while (lo < hi) {
                        const int32_t mid = (lo + hi + 1) >> 1;
                        if (s_cum[mid] >= need) lo = mid;
                        else hi = mid - 1;
                    }
                    return lo;
                };

                const bool has_tail = (!with_current) && ((n_kv % R) != 0);
                const int32_t target = static_cast<int32_t>(with_current ? idx_top_k : st[kStepWidth]);
                const int32_t tail_w = has_tail ? static_cast<int32_t>(n_kv - n_bid * R) : 0;
                const int32_t full_need = (target - tail_w + R - 1) / R;
                const int32_t k_need = full_need < m_i32 ? full_need : m_i32;
                int32_t safe_sure_max = (target - tail_w) / R - kSureReserveBlocks;
                if (safe_sure_max < 0) safe_sure_max = 0;
                if (safe_sure_max > kTwindexMaxWin - 16) safe_sure_max = kTwindexMaxWin - 16;

                const int32_t thr_mid = find_bin(k_need);
                const int32_t thr_m = find_bin(m_i32);

                int32_t thr_hi = thr_mid + kBandHiMargin;
                if (thr_hi > HIST_BINS - 1) thr_hi = HIST_BINS - 1;
                int32_t sure_count = (thr_hi < HIST_BINS - 1) ? s_cum[thr_hi + 1] : 0;
                while (sure_count > safe_sure_max && thr_hi < HIST_BINS - 1) {
                    ++thr_hi;
                    sure_count = (thr_hi < HIST_BINS - 1) ? s_cum[thr_hi + 1] : 0;
                }

                int32_t thr_lo = thr_m;
                if (thr_lo > thr_hi) thr_lo = thr_hi;

                const int32_t above_lo = (thr_lo < HIST_BINS - 1) ? s_cum[thr_lo + 1] : 0;
                const int32_t gt_band_count = above_lo > sure_count ? (above_lo - sure_count) : 0;
                const int32_t eq_avail = s_cum[thr_lo] - above_lo;
                const int32_t max_eq = m_i32 - sure_count - gt_band_count;
                const int32_t eq_band_budget = (max_eq <= 0) ? 0 : (eq_avail < max_eq ? eq_avail : max_eq);
                const int32_t band_count = gt_band_count + eq_band_budget;

                ctrl[0] = thr_lo;
                ctrl[1] = thr_hi;
                ctrl[2] = sure_count;
                ctrl[3] = gt_band_count;
                ctrl[4] = eq_band_budget;
                ctrl[5] = 0;
                ctrl[6] = 0;
                ctrl[7] = 0;
                ctrl[8] = band_count;
                ctrl[9] = 2;
                ctrl[10] = 0;
                ctrl[11] = 0;
            }
        });
    });
}

// Launch 3A (nq == 1): fused tile-strided band compaction + 4-way hot-cache lookup + single-read exact FP32 rescore
// + VRAM miss-staging. Tile-striding (32 contiguous blocks/warp transposed across WGs) keeps 64B coalesced bin loads
// while spreading clustered attention sinks and recent windows evenly across all WGs.
void launch_compact_and_rescore_1q(sycl::queue& q, const TwindexLayerBufs& layer, const float* dead, const float* q_idx,
                                   const int32_t* steps, int64_t cand_m, bool with_current, const TwindexScratch& sc,
                                   int64_t reach, int sink_blocks, int local_blocks) {
    const int64_t wave = device_wave_wgs(q);
    const int64_t cap_wgs = (reach > wave * 256) ? (wave * 2) : wave;
    const int64_t need_wgs = std::max<int64_t>(1, (reach + WG - 1) / WG);
    const int64_t n_wg = std::min<int64_t>(cap_wgs, need_wgs);
    const int64_t max_blocks = layer.max_blocks;
    const float* host_pooled = layer.host_pooled;
    const float* hot_keys = layer.hot_keys;
    const int32_t* hot_tags = layer.hot_tags;
    const int64_t hot_cap = layer.hot_cap;
    const int64_t hot_set_mask = hot_cap > 0 ? (hot_cap / HOT_WAYS - 1) : 0;
    const int32_t max_miss = static_cast<int32_t>(sc.max_miss);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_q(sycl::range<1>(kQElems), h);
        sycl::local_accessor<int32_t, 1> s_band_b(sycl::range<1>(static_cast<size_t>(WG)), h);
        sycl::local_accessor<int32_t, 1> s_band_pos(sycl::range<1>(static_cast<size_t>(WG)), h);
        sycl::local_accessor<uint32_t, 1> s_wtot(sycl::range<1>(static_cast<size_t>(WARPS_PER_WG)), h);
        sycl::local_accessor<int32_t, 1> s_wbase(sycl::range<1>(static_cast<size_t>(WARPS_PER_WG) * 3u), h);
        sycl::local_accessor<int32_t, 1> s_btot(sycl::range<1>(static_cast<size_t>(WARPS_PER_WG)), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wg) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            int32_t* ctrl = sc.sel_ctrl;
            const int32_t mode = ctrl[9];
            if (mode == 0) return;

            const int64_t wx = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int lane4 = lane * 4;

            for (int i = t; i < static_cast<int>(kQElems); i += WG) s_q[i] = q_idx[i];
            sycl::group_barrier(grp);

            const int64_t n_kv =
                with_current ? static_cast<int64_t>(steps[kStepPos] + 1) : static_cast<int64_t>(steps[kStepNKv]);
            const int64_t n_bid = steps[kStepNBid] < max_blocks ? steps[kStepNBid] : max_blocks;
            const bool has_tail = (!with_current) && ((n_kv % R) != 0);
            const int64_t total_warps = n_wg * WARPS_PER_WG;

            auto score_key_regs = [&](float k0, float k1, float k2, float k3) -> float {
                float d[HEADS];
                for (int hh = 0; hh < HEADS; ++hh) {
                    const int qoff = hh * D + lane4;
                    float v = sycl::fma(k0, s_q[qoff + 0], k1 * s_q[qoff + 1]);
                    v = sycl::fma(k2, s_q[qoff + 2], v);
                    d[hh] = sycl::fma(k3, s_q[qoff + 3], v);
                }
                float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
                reduce_4heads(sg, lane, d[0], d[1], d[2], d[3], h0, h1, h2, h3);
                float score = 0.0f;
                score += h0 > 0.0f ? h0 : 0.0f;
                score += h1 > 0.0f ? h1 : 0.0f;
                score += h2 > 0.0f ? h2 : 0.0f;
                score += h3 > 0.0f ? h3 : 0.0f;
                return score;
            };

            auto rescore_block = [&](int32_t bb) -> float {
                if (bb < sink_blocks || bb >= n_bid - local_blocks) return 1e6f;
                int64_t hit_slot = -1;
                if (hot_cap > 0) {
                    if (lane == 0) hit_slot = lookup_hot_4way(hot_tags, hot_set_mask, bb);
                    hit_slot = sycl::group_broadcast(sg, hit_slot, 0);
                }
                const float* kp = (hit_slot >= 0)
                                      ? (hot_keys + static_cast<size_t>(hit_slot) * D + lane4)
                                      : (host_pooled + static_cast<size_t>(bb) * D + lane4);
                const sycl::float4 kv = *reinterpret_cast<const sycl::float4*>(kp);
                if (hit_slot < 0 && hot_cap > 0 && sc.miss_keys != nullptr) {
                    int32_t ms = 0;
                    if (lane == 0) ms = global_atomic_i32(sc.miss_count[0]).fetch_add(1);
                    ms = sycl::group_broadcast(sg, ms, 0);
                    if (ms < max_miss) {
                        float* dst = sc.miss_keys + static_cast<size_t>(ms) * D + lane4;
                        *reinterpret_cast<sycl::float4*>(dst) = kv;
                        if (lane == 0) sc.miss_bids[ms] = bb;
                    }
                }
                return score_key_regs(kv.x(), kv.y(), kv.z(), kv.w());
            };

            if (mode == 1) {
                const int64_t warp_id = wx * WARPS_PER_WG + warp;
                for (int64_t b = warp_id; b < n_bid; b += total_warps) {
                    const float score = rescore_block(static_cast<int32_t>(b));
                    if (lane == 0) sc.cand_scores[b] = score;
                }
                if (has_tail && wx == 0 && warp == 0) {
                    const float* kp = dead + lane4;
                    const float score = score_key_regs(kp[0], kp[1], kp[2], kp[3]);
                    if (lane == 0) sc.cand_scores[n_bid] = score + 1e9f;
                }
                return;
            }

            const int32_t thr_lo = ctrl[0];
            const int32_t thr_hi = ctrl[1];
            const int32_t sure_count = ctrl[2];
            const int32_t gt_band_count = ctrl[3];
            const int32_t eq_band_budget = ctrl[4];
            const int32_t band_count = ctrl[8];
            const uint16_t* bins = sc.coarse_bins;
            const int64_t n_tiles = (n_bid + WARP - 1) / WARP;

            for (int64_t iter = 0; iter * total_warps < n_tiles; ++iter) {
                const int64_t tile = iter * total_warps + static_cast<int64_t>(warp) * n_wg + wx;
                const int64_t b = tile * WARP + lane;
                const bool valid = b < n_bid;
                const int32_t bin = valid ? static_cast<int32_t>(bins[b]) : -1;
                const int32_t is_sure = (valid && bin > thr_hi) ? 1 : 0;
                const int32_t is_gt = (valid && bin > thr_lo && bin <= thr_hi) ? 1 : 0;
                const int32_t is_eq = (valid && bin == thr_lo) ? 1 : 0;

                const uint32_t packed = static_cast<uint32_t>(is_sure) | (static_cast<uint32_t>(is_gt) << 10) |
                                        (static_cast<uint32_t>(is_eq) << 20);
                const uint32_t wpincl = sycl::inclusive_scan_over_group(sg, packed, sycl::plus<uint32_t>());
                if (lane == WARP - 1) s_wtot[warp] = wpincl;
                sycl::group_barrier(grp);

                uint32_t wg_tot = 0u;
                for (int w = 0; w < WARPS_PER_WG; ++w) wg_tot += s_wtot[w];
                if (wg_tot == 0u) {
                    sycl::group_barrier(grp);
                    continue;
                }

                if (warp == 0) {
                    const uint32_t wt = (lane < WARPS_PER_WG) ? s_wtot[lane] : 0u;
                    const uint32_t wg_pincl = sycl::inclusive_scan_over_group(sg, wt, sycl::plus<uint32_t>());
                    const uint32_t tot = sycl::group_broadcast(sg, wg_pincl, WARPS_PER_WG - 1);
                    int32_t b0 = 0, b1 = 0, b2 = 0;
                    if (lane == 0) {
                        const int32_t stot = static_cast<int32_t>(tot & 0x3FFu);
                        const int32_t gtot = static_cast<int32_t>((tot >> 10) & 0x3FFu);
                        const int32_t etot = static_cast<int32_t>((tot >> 20) & 0x3FFu);
                        b0 = stot > 0 ? global_atomic_i32(ctrl[5]).fetch_add(stot) : 0;
                        b1 = gtot > 0 ? global_atomic_i32(ctrl[6]).fetch_add(gtot) : 0;
                        b2 = etot > 0 ? global_atomic_i32(ctrl[7]).fetch_add(etot) : 0;
                    }
                    b0 = sycl::group_broadcast(sg, b0, 0);
                    b1 = sycl::group_broadcast(sg, b1, 0);
                    b2 = sycl::group_broadcast(sg, b2, 0);
                    if (lane < WARPS_PER_WG) {
                        const uint32_t excl = wg_pincl - wt;
                        s_wbase[lane * 3 + 0] = b0 + static_cast<int32_t>(excl & 0x3FFu);
                        s_wbase[lane * 3 + 1] = b1 + static_cast<int32_t>((excl >> 10) & 0x3FFu);
                        s_wbase[lane * 3 + 2] = b2 + static_cast<int32_t>((excl >> 20) & 0x3FFu);
                    }
                }
                sycl::group_barrier(grp);

                if (is_sure) {
                    const int32_t pos = s_wbase[warp * 3 + 0] + static_cast<int32_t>(wpincl & 0x3FFu) - 1;
                    if (pos < sure_count) sc.sure_ids[pos] = static_cast<int32_t>(b);
                }
                int32_t my_band = 0;
                int32_t my_pos = -1;
                if (is_gt) {
                    const int32_t pos = s_wbase[warp * 3 + 1] + static_cast<int32_t>((wpincl >> 10) & 0x3FFu) - 1;
                    if (pos < gt_band_count) {
                        my_band = 1;
                        my_pos = pos;
                    }
                } else if (is_eq) {
                    const int32_t pos = s_wbase[warp * 3 + 2] + static_cast<int32_t>((wpincl >> 20) & 0x3FFu) - 1;
                    if (pos < eq_band_budget) {
                        my_band = 1;
                        my_pos = gt_band_count + pos;
                    }
                }

                const int32_t wb_incl = sycl::inclusive_scan_over_group(sg, my_band, sycl::plus<int32_t>());
                if (lane == WARP - 1) s_btot[warp] = wb_incl;
                sycl::group_barrier(grp);

                int32_t w_boff = 0;
                int32_t n_b = 0;
                for (int w = 0; w < WARPS_PER_WG; ++w) {
                    const int32_t c = s_btot[w];
                    if (w < warp) w_boff += c;
                    n_b += c;
                }
                if (n_b > 0) {
                    if (my_band) {
                        const int32_t bi = w_boff + wb_incl - 1;
                        s_band_b[bi] = static_cast<int32_t>(b);
                        s_band_pos[bi] = my_pos;
                    }
                    sycl::group_barrier(grp);
                    for (int32_t j = warp; j < n_b; j += WARPS_PER_WG) {
                        const int32_t bb = s_band_b[j];
                        const int32_t cpos = s_band_pos[j];
                        const float score = rescore_block(bb);
                        if (lane == 0 && cpos <= static_cast<int32_t>(cand_m)) {
                            sc.cand_ids[cpos] = bb;
                            sc.cand_scores[cpos] = score;
                        }
                    }
                }
                sycl::group_barrier(grp);
            }

            if (has_tail && wx == 0 && warp == 0) {
                const float* kp = dead + lane4;
                const float score = score_key_regs(kp[0], kp[1], kp[2], kp[3]);
                if (lane == 0) sc.cand_scores[band_count] = score + 1e9f;
            }
        });
    });
}

// Launch 3B (nq in [2..4]): zero-hash-table multi-query candidate union single-read rescore.
// Visits each block `b` in [0, max_nbid) exactly once across all queries, reading hot_keys or host_pooled
// ONCE per unique candidate block and scoring all active queries in `qmask` from SLM `s_q`.
void launch_union_compact_and_rescore_multi(sycl::queue& q, const TwindexLayerBufs& layer, const float* dead,
                                            const float* q_idx, const int32_t* steps, int64_t nq, int64_t cand_m,
                                            bool with_current, const TwindexScratch& sc, int64_t reach,
                                            int sink_blocks, int local_blocks) {
    const int nq_i = static_cast<int>(nq);
    const int64_t wave = device_wave_wgs(q);
    const int64_t cap_wgs = (reach > wave * 256) ? (wave * 2) : wave;
    const int64_t need_wgs = std::max<int64_t>(1, (reach + WG - 1) / WG);
    const int64_t n_wg = std::min<int64_t>(cap_wgs, need_wgs);
    const int64_t max_blocks = layer.max_blocks;
    const int64_t cand_stride = cand_m + 1;
    const float* host_pooled = layer.host_pooled;
    const float* hot_keys = layer.hot_keys;
    const int32_t* hot_tags = layer.hot_tags;
    const int64_t hot_cap = layer.hot_cap;
    const int64_t hot_set_mask = hot_cap > 0 ? (hot_cap / HOT_WAYS - 1) : 0;
    const int32_t max_miss = static_cast<int32_t>(sc.max_miss);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_q(sycl::range<1>(static_cast<size_t>(nq) * kQElems), h);
        sycl::local_accessor<int32_t, 1> s_ub(sycl::range<1>(static_cast<size_t>(WG)), h);
        sycl::local_accessor<uint8_t, 1> s_um(sycl::range<1>(static_cast<size_t>(WG)), h);
        sycl::local_accessor<int32_t, 1> s_upos(sycl::range<1>(static_cast<size_t>(nq) * WG), h);
        sycl::local_accessor<uint32_t, 1> s_wtot(sycl::range<1>(static_cast<size_t>(MAX_BATCH) * WARPS_PER_WG), h);
        sycl::local_accessor<int32_t, 1> s_wbase(sycl::range<1>(static_cast<size_t>(MAX_BATCH) * WARPS_PER_WG * 3u), h);
        sycl::local_accessor<int32_t, 1> s_utot(sycl::range<1>(static_cast<size_t>(WARPS_PER_WG)), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_wg) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            int32_t q_mode[MAX_BATCH] = {};
            int64_t q_nkv[MAX_BATCH] = {};
            int64_t q_nbid[MAX_BATCH] = {};
            int32_t q_thr_lo[MAX_BATCH] = {};
            int32_t q_thr_hi[MAX_BATCH] = {};
            int32_t q_sure_cnt[MAX_BATCH] = {};
            int32_t q_gt_cnt[MAX_BATCH] = {};
            int32_t q_eq_bud[MAX_BATCH] = {};
            int32_t q_band_cnt[MAX_BATCH] = {};
            int64_t max_nbid = 0;

            for (int qi = 0; qi < nq_i; ++qi) {
                const int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(qi) * CTRL_STRIDE;
                const int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
                q_mode[qi] = ctrl[9];
                q_nkv[qi] = with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
                q_nbid[qi] = st[kStepNBid] < max_blocks ? st[kStepNBid] : max_blocks;
                q_thr_lo[qi] = ctrl[0];
                q_thr_hi[qi] = ctrl[1];
                q_sure_cnt[qi] = ctrl[2];
                q_gt_cnt[qi] = ctrl[3];
                q_eq_bud[qi] = ctrl[4];
                q_band_cnt[qi] = ctrl[8];
                if (q_mode[qi] != 0 && q_nbid[qi] > max_nbid) max_nbid = q_nbid[qi];
            }
            if (max_nbid <= 0) return;

            const int64_t wx = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int lane4 = lane * 4;

            const int total_q = nq_i * static_cast<int>(kQElems);
            for (int i = t; i < total_q; i += WG) s_q[i] = q_idx[i];
            sycl::group_barrier(grp);

            const int64_t n_tiles = (max_nbid + WARP - 1) / WARP;
            const int64_t total_warps = n_wg * WARPS_PER_WG;

            for (int64_t iter = 0; iter * total_warps < n_tiles; ++iter) {
                const int64_t tile = iter * total_warps + static_cast<int64_t>(warp) * n_wg + wx;
                const int64_t b = tile * WARP + lane;
                uint8_t my_qmask = 0u;
                int32_t my_pos[MAX_BATCH] = {-1, -1, -1, -1};
                uint8_t q_flags[MAX_BATCH] = {};
                uint32_t q_wpincl[MAX_BATCH] = {};
                bool any_mode2 = false;

                for (int qi = 0; qi < nq_i; ++qi) {
                    const int32_t mode = q_mode[qi];
                    if (mode == 0) continue;
                    const bool valid = b < q_nbid[qi];
                    if (mode == 1) {
                        if (valid) {
                            my_qmask |= static_cast<uint8_t>(1u << qi);
                            my_pos[qi] = static_cast<int32_t>(b);
                        }
                        continue;
                    }
                    any_mode2 = true;
                    const uint16_t* bins = sc.coarse_bins + static_cast<size_t>(qi) * static_cast<size_t>(max_blocks);
                    const int32_t bin = valid ? static_cast<int32_t>(bins[b]) : -1;
                    const int32_t is_sure = (valid && bin > q_thr_hi[qi]) ? 1 : 0;
                    const int32_t is_gt = (valid && bin > q_thr_lo[qi] && bin <= q_thr_hi[qi]) ? 1 : 0;
                    const int32_t is_eq = (valid && bin == q_thr_lo[qi]) ? 1 : 0;
                    q_flags[qi] = static_cast<uint8_t>(is_sure | (is_gt << 1) | (is_eq << 2));
                    const uint32_t packed = static_cast<uint32_t>(is_sure) | (static_cast<uint32_t>(is_gt) << 10) |
                                            (static_cast<uint32_t>(is_eq) << 20);
                    const uint32_t wpincl = sycl::inclusive_scan_over_group(sg, packed, sycl::plus<uint32_t>());
                    q_wpincl[qi] = wpincl;
                    if (lane == WARP - 1) s_wtot[qi * WARPS_PER_WG + warp] = wpincl;
                }
                if (any_mode2) {
                    sycl::group_barrier(grp);
                    if (warp < nq_i && q_mode[warp] == 2) {
                        const uint32_t wt = (lane < WARPS_PER_WG) ? s_wtot[warp * WARPS_PER_WG + lane] : 0u;
                        const uint32_t wg_pincl = sycl::inclusive_scan_over_group(sg, wt, sycl::plus<uint32_t>());
                        const uint32_t tot = sycl::group_broadcast(sg, wg_pincl, WARPS_PER_WG - 1);
                        int32_t b0 = 0, b1 = 0, b2 = 0;
                        if (lane == 0 && tot != 0u) {
                            int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(warp) * CTRL_STRIDE;
                            const int32_t stot = static_cast<int32_t>(tot & 0x3FFu);
                            const int32_t gtot = static_cast<int32_t>((tot >> 10) & 0x3FFu);
                            const int32_t etot = static_cast<int32_t>((tot >> 20) & 0x3FFu);
                            b0 = stot > 0 ? global_atomic_i32(ctrl[5]).fetch_add(stot) : 0;
                            b1 = gtot > 0 ? global_atomic_i32(ctrl[6]).fetch_add(gtot) : 0;
                            b2 = etot > 0 ? global_atomic_i32(ctrl[7]).fetch_add(etot) : 0;
                        }
                        b0 = sycl::group_broadcast(sg, b0, 0);
                        b1 = sycl::group_broadcast(sg, b1, 0);
                        b2 = sycl::group_broadcast(sg, b2, 0);
                        if (lane < WARPS_PER_WG) {
                            const uint32_t excl = wg_pincl - wt;
                            const size_t idx = (static_cast<size_t>(warp) * WARPS_PER_WG + lane) * 3u;
                            s_wbase[idx + 0] = b0 + static_cast<int32_t>(excl & 0x3FFu);
                            s_wbase[idx + 1] = b1 + static_cast<int32_t>((excl >> 10) & 0x3FFu);
                            s_wbase[idx + 2] = b2 + static_cast<int32_t>((excl >> 20) & 0x3FFu);
                        }
                    }
                    sycl::group_barrier(grp);
                    for (int qi = 0; qi < nq_i; ++qi) {
                        const uint8_t fl = q_flags[qi];
                        if (fl == 0u) continue;
                        const size_t idx = (static_cast<size_t>(qi) * WARPS_PER_WG + warp) * 3u;
                        const uint32_t wp = q_wpincl[qi];
                        if (fl & 1u) {
                            const int32_t pos = s_wbase[idx + 0] + static_cast<int32_t>(wp & 0x3FFu) - 1;
                            if (pos < q_sure_cnt[qi])
                                sc.sure_ids[static_cast<size_t>(qi) * kTwindexMaxWin + pos] = static_cast<int32_t>(b);
                        }
                        if (fl & 2u) {
                            const int32_t pos = s_wbase[idx + 1] + static_cast<int32_t>((wp >> 10) & 0x3FFu) - 1;
                            if (pos < q_gt_cnt[qi]) {
                                my_qmask |= static_cast<uint8_t>(1u << qi);
                                my_pos[qi] = pos;
                            }
                        } else if (fl & 4u) {
                            const int32_t pos = s_wbase[idx + 2] + static_cast<int32_t>((wp >> 20) & 0x3FFu) - 1;
                            if (pos < q_eq_bud[qi]) {
                                my_qmask |= static_cast<uint8_t>(1u << qi);
                                my_pos[qi] = q_gt_cnt[qi] + pos;
                            }
                        }
                    }
                }

                const int32_t has_u = my_qmask != 0u ? 1 : 0;
                const int32_t wu_incl = sycl::inclusive_scan_over_group(sg, has_u, sycl::plus<int32_t>());
                if (lane == WARP - 1) s_utot[warp] = wu_incl;
                sycl::group_barrier(grp);

                int32_t w_uoff = 0;
                int32_t n_u = 0;
                for (int w = 0; w < WARPS_PER_WG; ++w) {
                    const int32_t c = s_utot[w];
                    if (w < warp) w_uoff += c;
                    n_u += c;
                }
                if (n_u == 0) {
                    sycl::group_barrier(grp);
                    continue;
                }

                if (has_u) {
                    const int32_t ui = w_uoff + wu_incl - 1;
                    s_ub[ui] = static_cast<int32_t>(b);
                    s_um[ui] = my_qmask;
                    for (int qi = 0; qi < nq_i; ++qi) s_upos[static_cast<size_t>(qi) * WG + ui] = my_pos[qi];
                }
                sycl::group_barrier(grp);
                for (int32_t u = warp; u < n_u; u += WARPS_PER_WG) {
                    const int32_t bb = s_ub[u];
                    const uint8_t qm = s_um[u];
                    bool need_key = false;
                    for (int qi = 0; qi < nq_i; ++qi) {
                        if ((qm & static_cast<uint8_t>(1u << qi)) == 0u) continue;
                        if (!(bb < sink_blocks || bb >= q_nbid[qi] - local_blocks)) need_key = true;
                    }
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                    if (need_key) {
                        int64_t hit_slot = -1;
                        if (hot_cap > 0) {
                            if (lane == 0) hit_slot = lookup_hot_4way(hot_tags, hot_set_mask, bb);
                            hit_slot = sycl::group_broadcast(sg, hit_slot, 0);
                        }
                        const float* kp = (hit_slot >= 0)
                                              ? (hot_keys + static_cast<size_t>(hit_slot) * D + lane4)
                                              : (host_pooled + static_cast<size_t>(bb) * D + lane4);
                        const sycl::float4 kv = *reinterpret_cast<const sycl::float4*>(kp);
                        k0 = kv.x(); k1 = kv.y(); k2 = kv.z(); k3 = kv.w();
                        if (hit_slot < 0 && hot_cap > 0 && sc.miss_keys != nullptr) {
                            int32_t ms = 0;
                            if (lane == 0) ms = global_atomic_i32(sc.miss_count[0]).fetch_add(1);
                            ms = sycl::group_broadcast(sg, ms, 0);
                            if (ms < max_miss) {
                                float* dst = sc.miss_keys + static_cast<size_t>(ms) * D + lane4;
                                *reinterpret_cast<sycl::float4*>(dst) = kv;
                                if (lane == 0) sc.miss_bids[ms] = bb;
                            }
                        }
                    }

                    for (int qi = 0; qi < nq_i; ++qi) {
                        if ((qm & static_cast<uint8_t>(1u << qi)) == 0u) continue;
                        float score = 1e6f;
                        if (!(bb < sink_blocks || bb >= q_nbid[qi] - local_blocks)) {
                            const int qbase = qi * static_cast<int>(kQElems) + lane4;
                            float d[HEADS];
                            for (int hh = 0; hh < HEADS; ++hh) {
                                const int qoff = qbase + hh * D;
                                float v = sycl::fma(k0, s_q[qoff + 0], k1 * s_q[qoff + 1]);
                                v = sycl::fma(k2, s_q[qoff + 2], v);
                                d[hh] = sycl::fma(k3, s_q[qoff + 3], v);
                            }
                            float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
                            reduce_4heads(sg, lane, d[0], d[1], d[2], d[3], h0, h1, h2, h3);
                            score = 0.0f;
                            score += h0 > 0.0f ? h0 : 0.0f;
                            score += h1 > 0.0f ? h1 : 0.0f;
                            score += h2 > 0.0f ? h2 : 0.0f;
                            score += h3 > 0.0f ? h3 : 0.0f;
                        }
                        if (lane == 0) {
                            const int32_t cpos = s_upos[static_cast<size_t>(qi) * WG + u];
                            const size_t out_off = static_cast<size_t>(qi) * static_cast<size_t>(cand_stride) +
                                                   static_cast<size_t>(cpos);
                            if (q_mode[qi] == 2) sc.cand_ids[out_off] = bb;
                            sc.cand_scores[out_off] = score;
                        }
                    }
                }
                sycl::group_barrier(grp);
            }

            if (wx == 0 && warp < nq_i) {
                const int qi = warp;
                if (q_mode[qi] != 0 && (!with_current) && ((q_nkv[qi] % R) != 0)) {
                    const float* kp = dead + lane4;
                    const float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
                    const int qbase = qi * static_cast<int>(kQElems) + lane4;
                    float score = 0.0f;
                    for (int hh = 0; hh < HEADS; ++hh) {
                        const int qoff = qbase + hh * D;
                        float d = k0 * s_q[qoff + 0] + k1 * s_q[qoff + 1] + k2 * s_q[qoff + 2] + k3 * s_q[qoff + 3];
                        d = warp_sum(sg, d);
                        score += d > 0.0f ? d : 0.0f;
                    }
                    if (lane == 0) {
                        const size_t out_off = static_cast<size_t>(qi) * static_cast<size_t>(cand_stride) +
                                               static_cast<size_t>(q_band_cnt[qi]);
                        sc.cand_scores[out_off] = score + 1e9f;
                    }
                }
            }
        });
    });
}

// Launch 4: register-resident exact radix top-(rem_target) over band candidates, merge with sure_ids,
// sub-group-tiled bitonic sort (10 WG barriers), exact with_current union, and zero-second-PCIe
// VRAM-to-VRAM 4-way hot-cache commit from sc.miss_keys (qi == 0).
template <int MAX_REG>
void launch_final_topk_and_hot_commit(sycl::queue& q, const TwindexLayerBufs& layer, int32_t* steps, int64_t nq,
                                      int64_t cap, int64_t cand_m, int64_t idx_top_k, bool with_current,
                                      const TwindexScratch& sc, int32_t* out_ids) {
    const int64_t cand_stride = cand_m + 1;
    float* hot_keys = layer.hot_keys;
    int32_t* hot_tags = layer.hot_tags;
    int32_t* hot_claim = layer.hot_claim;
    int32_t* hot_rr = layer.hot_rr;
    const int64_t hot_cap = layer.hot_cap;
    const int64_t hot_set_mask = hot_cap > 0 ? (hot_cap / HOT_WAYS - 1) : 0;
    const int32_t max_miss = static_cast<int32_t>(sc.max_miss);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_hist(sycl::range<1>(256), h);
        sycl::local_accessor<int32_t, 1> s_da(sycl::range<1>(2), h);
        sycl::local_accessor<int32_t, 1> s_wb(sycl::range<1>(1024), h);
        sycl::local_accessor<int8_t, 1> s_ww(sycl::range<1>(1024), h);
        sycl::local_accessor<int32_t, 1> s_miss_slot(sycl::range<1>(static_cast<size_t>(WG)), h);
        sycl::local_accessor<int32_t, 1> s_tmp(sycl::range<1>(3), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nq) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t qi = static_cast<int64_t>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            const int warp = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            int32_t* st = steps + static_cast<size_t>(qi) * kStepCount;
            const int32_t* ctrl = sc.sel_ctrl + static_cast<size_t>(qi) * CTRL_STRIDE;
            const int32_t mode = ctrl[9];
            int32_t* out = out_ids + static_cast<size_t>(qi) * static_cast<size_t>(cap);

            if (mode == 0) {
                const int64_t n_kv =
                    with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
                for (int64_t j = t; j < n_kv; j += WG) out[j] = static_cast<int32_t>(j);
                if (with_current && t == 0) {
                    st[kStepNKv] = static_cast<int32_t>(n_kv);
                    st[kStepWidth] = static_cast<int32_t>(n_kv);
                }
            } else {
                const int64_t n_kv =
                    with_current ? static_cast<int64_t>(st[kStepPos] + 1) : static_cast<int64_t>(st[kStepNKv]);
                const int64_t n_bid = st[kStepNBid];
                const int32_t sure_count = ctrl[2];
                const int64_t band_count = ctrl[8];
                const bool has_tail = (!with_current) && ((n_kv % R) != 0);
                const int64_t total_c = band_count + (has_tail ? 1 : 0);
                const int32_t target = static_cast<int32_t>(with_current ? idx_top_k : st[kStepWidth]);
                const int32_t rem_target = target - sure_count * R;
                const int32_t tail_w = static_cast<int32_t>(n_kv - n_bid * R);

                const int32_t* cids = sc.cand_ids + static_cast<size_t>(qi) * static_cast<size_t>(cand_stride);
                const float* csc = sc.cand_scores + static_cast<size_t>(qi) * static_cast<size_t>(cand_stride);
                const int32_t* sids = sc.sure_ids + static_cast<size_t>(qi) * kTwindexMaxWin;

                uint32_t reg_k[MAX_REG > 0 ? MAX_REG : 1];
                int32_t reg_b[MAX_REG > 0 ? MAX_REG : 1];
                int8_t reg_w[MAX_REG > 0 ? MAX_REG : 1];
                int reg_n = 0;
                if constexpr (MAX_REG > 0) {
                    for (int64_t i = t; i < total_c; i += WG) {
                        reg_k[reg_n] = order_key(csc[i]);
                        reg_b[reg_n] = (i == band_count) ? static_cast<int32_t>(n_bid)
                                                         : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                        reg_w[reg_n] = static_cast<int8_t>(i == band_count ? tail_w : R);
                        ++reg_n;
                    }
                }

                // 4-pass 256-bin radix select on order_key(score) for rem_target cells.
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
                            const int32_t w = (i == band_count) ? tail_w : R;
                            if ((k & hi_mask) == (prefix & hi_mask))
                                local_atomic_i32(s_hist[(k >> shift) & 255u]).fetch_add(w);
                        }
                    }
                    sycl::group_barrier(grp);
                    pick_digit(grp, t, s_hist[255 - t], above, rem_target, s_da);
                    prefix |= static_cast<uint32_t>(s_da[0]) << shift;
                    above = s_da[1];
                    sycl::group_barrier(grp);
                }
                const uint32_t thr = prefix;
                const int32_t eq_budget = rem_target - above;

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
                            const int32_t b = (i == band_count) ? static_cast<int32_t>(n_bid)
                                                                : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                            my_eq += (i == band_count) ? tail_w : R;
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
                        b_cut = sycl::reduce_over_group(grp, my_min_eq_b, sycl::minimum<int32_t>());
                        eq_rem_at_cut = eq_budget;
                    } else {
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
                                        local_atomic_i32(s_hist[(bk >> shift) & 255u])
                                            .fetch_add(static_cast<int32_t>(reg_w[r]));
                                }
                            } else {
                                for (int64_t i = t; i < total_c; i += WG) {
                                    if (order_key(csc[i]) != thr) continue;
                                    const int32_t b = (i == band_count) ? static_cast<int32_t>(n_bid)
                                                                        : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                                    const int32_t w = (i == band_count) ? tail_w : R;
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

                // Collect sure blocks + winning full band blocks into SLM (<= 512 blocks -> 512-way sort).
                // The incomplete tail block (b == n_bid) is strictly greater than all full block IDs, so it is
                // kept out of the bitonic sort and appended directly at s_wb[n_sort] afterwards.
                int32_t my_win = 0;
                auto calc_take = [&](uint32_t k, int32_t b, int32_t w) -> int32_t {
                    if (k > thr) return w;
                    if (k == thr) {
                        if (b < b_cut) return w;
                        if (b == b_cut) return eq_rem_at_cut < w ? eq_rem_at_cut : w;
                    }
                    return 0;
                };
                if (t == 0) s_tmp[2] = 0;
                const int32_t tail_bid = static_cast<int32_t>(n_bid);
                if constexpr (MAX_REG > 0) {
                    for (int r = 0; r < reg_n; ++r) {
                        const int32_t tw = calc_take(reg_k[r], reg_b[r], static_cast<int32_t>(reg_w[r]));
                        if (tw > 0) {
                            if (has_tail && reg_b[r] == tail_bid) s_tmp[2] = tw;
                            else ++my_win;
                        }
                    }
                } else {
                    for (int64_t i = t; i < total_c; i += WG) {
                        const uint32_t k = order_key(csc[i]);
                        const int32_t b = (i == band_count) ? tail_bid
                                                            : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                        const int32_t w = (i == band_count) ? tail_w : R;
                        const int32_t tw = calc_take(k, b, w);
                        if (tw > 0) {
                            if (has_tail && b == tail_bid) s_tmp[2] = tw;
                            else ++my_win;
                        }
                    }
                }
                const int32_t win_incl = sycl::inclusive_scan_over_group(grp, my_win, sycl::plus<int32_t>());
                int32_t wpos = sure_count + (win_incl - my_win);
                if (t == WG - 1) s_tmp[0] = sure_count + win_incl;
                for (int j = t; j < 1024; j += WG) {
                    if (j < sure_count) {
                        s_wb[j] = sids[j];
                        s_ww[j] = static_cast<int8_t>(R);
                    } else {
                        s_wb[j] = INT32_MAX;
                        s_ww[j] = 0;
                    }
                }
                sycl::group_barrier(grp);
                const int32_t n_sort = s_tmp[0];
                const int32_t tail_tw = s_tmp[2];

                if constexpr (MAX_REG > 0) {
                    for (int r = 0; r < reg_n; ++r) {
                        if (has_tail && reg_b[r] == tail_bid) continue;
                        const int32_t tw = calc_take(reg_k[r], reg_b[r], static_cast<int32_t>(reg_w[r]));
                        if (tw > 0 && wpos < 1024) {
                            s_wb[wpos] = reg_b[r];
                            s_ww[wpos] = static_cast<int8_t>(tw);
                            ++wpos;
                        }
                    }
                } else {
                    for (int64_t i = t; i < total_c; i += WG) {
                        const int32_t b = (i == band_count) ? tail_bid
                                                            : (mode == 1 ? static_cast<int32_t>(i) : cids[i]);
                        if (has_tail && b == tail_bid) continue;
                        const uint32_t k = order_key(csc[i]);
                        const int32_t w = (i == band_count) ? tail_w : R;
                        const int32_t tw = calc_take(k, b, w);
                        if (tw > 0 && wpos < 1024) {
                            s_wb[wpos] = b;
                            s_ww[wpos] = static_cast<int8_t>(tw);
                            ++wpos;
                        }
                    }
                }
                sycl::group_barrier(grp);

                // Sub-group-tiled bitonic sort ascending by block ID: 512 elements (7 WG barriers) when n_sort <= 512,
                // else 1024 elements (10 WG barriers).
                const int sort_n = (n_sort <= 512) ? 512 : 1024;
                const int sort_tiles = sort_n >> 6;   // 8 tiles for 512, 16 tiles for 1024
                const int sort_half = sort_n >> 1;    // 256 for 512, 512 for 1024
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
                for (int tile = warp; tile < sort_tiles; tile += WARPS_PER_WG) {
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
                for (int sz = 128; sz <= sort_n; sz <<= 1) {
                    for (int stride = sz >> 1; stride >= 64; stride >>= 1) {
                        for (int p = t; p < sort_half; p += WG) {
                            const int pos = 2 * p - (p & (stride - 1));
                            bitonic_cmp(pos, pos + stride, sz);
                        }
                        sycl::group_barrier(grp);
                    }
                    for (int tile = warp; tile < sort_tiles; tile += WARPS_PER_WG) {
                        const int p0 = tile * 32 + lane;
                        for (int stride = 32; stride > 0; stride >>= 1) {
                            const int pos = 2 * p0 - (p0 & (stride - 1));
                            bitonic_cmp(pos, pos + stride, sz);
                            sycl::group_barrier(sg);
                        }
                    }
                    sycl::group_barrier(grp);
                }

                // Prefix-sum cell weights for the sorted full blocks and write ascending cell IDs,
                // then append the tail block directly (avoids a 3rd scan chunk when n_sort <= 512).
                const int n_chunks = (n_sort <= 512) ? 2 : 3;
                int32_t chunk_base = 0;
                for (int c = 0; c < n_chunks; ++c) {
                    const int idx = c * WG + t;
                    const int32_t w = (idx < n_sort) ? static_cast<int32_t>(s_ww[idx]) : 0;
                    const int32_t incl = sycl::inclusive_scan_over_group(grp, w, sycl::plus<int32_t>());
                    const int32_t off = chunk_base + incl - w;
                    if (idx < n_sort && w > 0) {
                        const int32_t blk = s_wb[idx];
                        for (int32_t j = 0; j < w; ++j) out[off + j] = blk * R + j;
                    }
                    if (t == WG - 1) s_tmp[1] = incl;
                    sycl::group_barrier(grp);
                    chunk_base += s_tmp[1];
                    sycl::group_barrier(grp);
                }
                if (tail_tw > 0 && t == 0) {
                    for (int32_t j = 0; j < tail_tw; ++j) out[chunk_base + j] = tail_bid * R + j;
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
            }

            // VRAM-to-VRAM 4-way hot-cache commit from sc.miss_keys (zero second PCIe read!).
            // Always runs on qi == 0 regardless of qi == 0's mode so misses staged by qi > 0 are committed.
            if (qi == 0 && hot_cap > 0 && hot_keys != nullptr && hot_tags != nullptr && hot_claim != nullptr &&
                hot_rr != nullptr && sc.miss_count != nullptr && sc.miss_keys != nullptr && sc.miss_bids != nullptr) {
                const int32_t raw_miss = sc.miss_count[0];
                const int32_t n_miss = raw_miss < max_miss ? raw_miss : max_miss;
                if (n_miss <= 0) return;

                sycl::group_barrier(grp);
                const int lane4 = lane * 4;
                for (int32_t base = 0; base < n_miss; base += WG) {
                    const int32_t chunk_n = (n_miss - base < WG) ? (n_miss - base) : WG;
                    const int32_t midx = base + t;
                    int32_t my_slot = -1;
                    if (t < chunk_n) {
                        const int32_t b = sc.miss_bids[midx];
                        const int64_t set = static_cast<int64_t>(b) & hot_set_mask;
                        const int64_t bslot = set * HOT_WAYS;
                        if (hot_tags[bslot + 0] != b && hot_tags[bslot + 1] != b && hot_tags[bslot + 2] != b &&
                            hot_tags[bslot + 3] != b) {
                            const int32_t way = global_atomic_i32(hot_rr[set]).fetch_add(1) & (HOT_WAYS - 1);
                            my_slot = static_cast<int32_t>(bslot + way);
                            hot_claim[my_slot] = midx;
                        }
                    }
                    s_miss_slot[t] = my_slot;
                    sycl::group_barrier(grp);

                    for (int32_t c = warp; c < chunk_n; c += WARPS_PER_WG) {
                        const int32_t slot = s_miss_slot[c];
                        const int32_t midx2 = base + c;
                        if (slot < 0 || hot_claim[slot] != midx2) continue;
                        const float* src = sc.miss_keys + static_cast<size_t>(midx2) * D + lane4;
                        float* dst = hot_keys + static_cast<size_t>(slot) * D + lane4;
                        *reinterpret_cast<sycl::float4*>(dst) = *reinterpret_cast<const sycl::float4*>(src);
                        if (lane == 0) hot_tags[slot] = sc.miss_bids[midx2];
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
    if (layer.hot_cap < 0 ||
        (layer.hot_cap > 0 && (layer.hot_cap < HOT_WAYS || (layer.hot_cap & (layer.hot_cap - 1)) != 0)))
        throw std::invalid_argument(std::string(who) + ": hot_cap must be 0 or power of 2 >= 4");
    if (layer.hot_cap > 0 && (!layer.hot_keys || !layer.hot_tags || !layer.hot_claim || !layer.hot_rr))
        throw std::invalid_argument(std::string(who) + ": hot_cap > 0 requires hot buffers");
}

}  // namespace

TwindexRopeArgs twindex_make_rope_args(const RopeScaling& rs, int n_rot, bool bf16_table, int32_t pos_base) {
    TwindexRopeArgs out;
    out.pos_base = pos_base;
    out.bf16_table = bf16_table;
    if (n_rot == 0) {
        out.mscale = 1.0f;
        out.bf16_table = false;
        for (int pair = 0; pair < RPAIRS; ++pair) {
            out.inv_freq[pair] = 0.0f;
            out.inv_cyc_hi[pair] = 0.0f;
            out.inv_cyc_lo[pair] = 0.0f;
            out.step_cos[pair] = 1.0f;
            out.step_sin[pair] = 0.0f;
        }
        return out;
    }
    if (n_rot != ROT) throw std::invalid_argument("twindex_make_rope_args: only n_rot == 0 or 64 supported");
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
        const double step_ang = static_cast<double>(R) * inv_f;
        out.step_cos[pair] = static_cast<float>(std::cos(step_ang));
        out.step_sin[pair] = static_cast<float>(std::sin(step_ang));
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
    const uint64_t nq = static_cast<uint64_t>(scratch_eff_nq(max_nq));
    const uint64_t cs = static_cast<uint64_t>(cand_m + 1);
    const uint64_t mm = static_cast<uint64_t>(scratch_max_miss(max_nq, cand_m));
    uint64_t n = 0;
    n += align_up64(nq * static_cast<uint64_t>(max_blocks) * sizeof(uint16_t));
    n += align_up64(nq * static_cast<uint64_t>(HIST_BINS) * sizeof(int32_t));
    n += align_up64(nq * static_cast<uint64_t>(CTRL_STRIDE) * sizeof(int32_t));
    n += align_up64(nq * static_cast<uint64_t>(kTwindexMaxWin) * sizeof(int32_t));
    n += align_up64(nq * cs * sizeof(int32_t));
    n += align_up64(nq * cs * sizeof(float));
    n += align_up64(mm * sizeof(int32_t));
    n += align_up64(mm * static_cast<uint64_t>(D) * sizeof(float));
    n += align_up64(sizeof(int32_t));
    return n + 256u;
}

uint64_t twindex_scratch_init(int64_t max_nq, int64_t max_blocks, int64_t cand_m, void* base, TwindexScratch& sc) {
    sc = TwindexScratch{};
    sc.max_nq = max_nq;
    sc.max_blocks = max_blocks;
    sc.cand_m = cand_m;
    sc.max_miss = scratch_max_miss(max_nq, cand_m);
    if (!base || max_nq <= 0 || max_blocks <= 0 || cand_m <= 0) return 0;
    auto* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) -> void* {
        void* r = p + off;
        off += align_up64(bytes);
        return r;
    };
    const uint64_t nq = static_cast<uint64_t>(scratch_eff_nq(max_nq));
    const uint64_t cs = static_cast<uint64_t>(cand_m + 1);
    const uint64_t mm = static_cast<uint64_t>(sc.max_miss);
    sc.coarse_bins = static_cast<uint16_t*>(take(nq * static_cast<uint64_t>(max_blocks) * sizeof(uint16_t)));
    sc.hist = static_cast<int32_t*>(take(nq * static_cast<uint64_t>(HIST_BINS) * sizeof(int32_t)));
    sc.sel_ctrl = static_cast<int32_t*>(take(nq * static_cast<uint64_t>(CTRL_STRIDE) * sizeof(int32_t)));
    sc.sure_ids = static_cast<int32_t*>(take(nq * static_cast<uint64_t>(kTwindexMaxWin) * sizeof(int32_t)));
    sc.cand_ids = static_cast<int32_t*>(take(nq * cs * sizeof(int32_t)));
    sc.cand_scores = static_cast<float*>(take(nq * cs * sizeof(float)));
    sc.miss_bids = static_cast<int32_t*>(take(mm * sizeof(int32_t)));
    sc.miss_keys = static_cast<float*>(take(mm * static_cast<uint64_t>(D) * sizeof(float)));
    sc.miss_count = static_cast<int32_t*>(take(sizeof(int32_t)));
    return off;
}

void twindex_scratch_reset(const TwindexScratch& sc, void* stream) {
    if (!sc.hist || sc.max_nq <= 0) return;
    auto& q = queue_for(stream);
    const size_t n_hist = static_cast<size_t>(scratch_eff_nq(sc.max_nq)) * static_cast<size_t>(HIST_BINS);
    int32_t* hist = sc.hist;
    int32_t* miss_count = sc.miss_count;
    const auto ev = q.parallel_for(sycl::range<1>(n_hist), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        hist[i] = 0;
        if (i == 0 && miss_count != nullptr) miss_count[0] = 0;
    });
    finish(stream, ev, "twindex_scratch_reset");
}

void twindex_reset_hot(const TwindexLayerBufs& layer, void* stream) {
    if (layer.hot_cap <= 0 || !layer.hot_tags || !layer.hot_claim || !layer.hot_rr) return;
    auto& q = queue_for(stream);
    int32_t* tags = layer.hot_tags;
    int32_t* claim = layer.hot_claim;
    int32_t* rr = layer.hot_rr;
    const size_t cap = static_cast<size_t>(layer.hot_cap);
    const size_t n_sets = cap / static_cast<size_t>(HOT_WAYS);
    const auto ev = q.parallel_for(sycl::range<1>(cap), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        tags[i] = -1;
        claim[i] = -1;
        if (i < n_sets) rr[i] = 0;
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
    const CompressLayerPtrs lp = pack_compress_layer(layer);
    const CompressRope cr = make_compress_rope(rope);
    const int64_t hot_cap = layer.hot_cap;
    const TwindexFmt fmt = layer.fmt;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_res(sycl::range<1>(static_cast<size_t>(D)), h);
        sycl::local_accessor<float, 1> s_code(sycl::range<1>(static_cast<size_t>(P)), h);
        sycl::local_accessor<uint8_t, 1> s_sc(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(count) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t b = b0 + static_cast<int64_t>(it.get_group(0));
            compress_one_block(it, lp, hot_cap, fmt, b, hot_cap > 0 && b >= hot_start, cr,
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
    const CompressLayerPtrs lp = pack_compress_layer(layer);
    const CompressRope cr = make_compress_rope(rope);
    const int64_t max_blocks = layer.max_blocks;
    const int64_t hot_cap = layer.hot_cap;
    const TwindexFmt fmt = layer.fmt;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_res(sycl::range<1>(static_cast<size_t>(D)), h);
        sycl::local_accessor<float, 1> s_code(sycl::range<1>(static_cast<size_t>(P)), h);
        sycl::local_accessor<uint8_t, 1> s_sc(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_steps) * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int step = static_cast<int>(it.get_group(0));
            const int32_t pos = pos_dev[static_cast<size_t>(step) * static_cast<size_t>(pos_stride)];
            if (pos < R - 1 || (pos % R) != (R - 1) || static_cast<int64_t>(pos) >= max_cells) return;
            const int64_t b = static_cast<int64_t>(pos) / R;
            if (b >= max_blocks) return;
            compress_one_block(it, lp, hot_cap, fmt, b, hot_cap > 0, cr, &s_res[0], &s_code[0], &s_sc[0]);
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
    const CompressRope cr = make_compress_rope(rope);
    auto& q = queue_for(stream);
    sycl::event last_ev;
    for (int i0 = 0; i0 < batch.n;) {
        CompressLayersPacked packed;
        packed.max_blocks = batch.layers[i0].max_blocks;
        packed.hot_cap = batch.layers[i0].hot_cap;
        packed.fmt = batch.layers[i0].fmt;
        while (i0 < batch.n && batch.layers[i0].max_blocks == packed.max_blocks &&
               batch.layers[i0].hot_cap == packed.hot_cap && batch.layers[i0].fmt == packed.fmt) {
            packed.layers[packed.n++] = pack_compress_layer(batch.layers[i0++]);
        }
        last_ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_res(sycl::range<1>(static_cast<size_t>(D)), h);
            sycl::local_accessor<float, 1> s_code(sycl::range<1>(static_cast<size_t>(P)), h);
            sycl::local_accessor<uint8_t, 1> s_sc(sycl::range<1>(4), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(packed.n) * static_cast<size_t>(n_steps) * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const int64_t wg_idx = static_cast<int64_t>(it.get_group(0));
                const int li = static_cast<int>(wg_idx / n_steps);
                const int step = static_cast<int>(wg_idx % n_steps);
                const int32_t pos = pos_dev[static_cast<size_t>(step) * static_cast<size_t>(pos_stride)];
                if (pos < R - 1 || (pos % R) != (R - 1) || static_cast<int64_t>(pos) >= max_cells) return;
                const int64_t b = static_cast<int64_t>(pos) / R;
                if (b >= packed.max_blocks) return;
                compress_one_block(it, packed.layers[li], packed.hot_cap, packed.fmt, b, packed.hot_cap > 0, cr,
                                   &s_res[0], &s_code[0], &s_sc[0]);
            });
        });
    }
    finish(stream, last_ev, "twindex_compress_steps_layers");
}

void twindex_select(const TwindexLayerBufs& layer, const float* dead, const float* q_idx, int32_t* steps_dev,
                    int64_t nq, int64_t cap, int64_t cand_m, bool with_current, const QsaShapes& s,
                    const TwindexRopeArgs& rope, const TwindexScratch& sc, int32_t* out_ids, void* stream,
                    int64_t active_blocks, int sink_blocks, int local_blocks) {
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

    const int eff_sink = std::max(0, sink_blocks);
    const int eff_local = std::max(0, local_blocks);
    auto& q = queue_for(stream);
    const int64_t reach = (active_blocks > 0 && active_blocks < layer.max_blocks) ? active_blocks : layer.max_blocks;
    const int64_t q_stride = static_cast<int64_t>(kQElems);

    // Process in chunks of at most MAX_BATCH (4) queries so multi-query union rescore stays in <= 13 KiB SLM.
    for (int64_t off = 0; off < nq; off += MAX_BATCH) {
        const int64_t sub = std::min<int64_t>(MAX_BATCH, nq - off);
        const float* q_sub = q_idx + off * q_stride;
        int32_t* st_sub = steps_dev + off * kStepCount;
        int32_t* out_sub = out_ids + off * cap;

        // Launch 1: fused query projection + contiguous FMA-RoPE coarse scan + 10-bit SLM histogram.
        if (layer.fmt == TwindexFmt::Nvfp4)
            launch_prep_and_coarse<TwindexFmt::Nvfp4>(q, layer, q_sub, st_sub, sub, cand_m, s.idx_top_k, with_current,
                                                      rope, sc, reach, eff_sink, eff_local);
        else if (layer.fmt == TwindexFmt::Fp16)
            launch_prep_and_coarse<TwindexFmt::Fp16>(q, layer, q_sub, st_sub, sub, cand_m, s.idx_top_k, with_current,
                                                     rope, sc, reach, eff_sink, eff_local);
        else
            launch_prep_and_coarse<TwindexFmt::Bf16>(q, layer, q_sub, st_sub, sub, cand_m, s.idx_top_k, with_current,
                                                     rope, sc, reach, eff_sink, eff_local);

        // Launch 2: 10-bit band threshold computation + in-place histogram & miss_count zero reset.
        launch_hist_threshold_and_reset(q, st_sub, sub, layer.max_blocks, cand_m, s.idx_top_k, with_current, sc);

        // Launch 3: fused band compaction + single-read 4-way hot lookup / PCIe rescore + VRAM miss-staging.
        if (sub == 1)
            launch_compact_and_rescore_1q(q, layer, dead, q_sub, st_sub, cand_m, with_current, sc, reach, eff_sink,
                                          eff_local);
        else
            launch_union_compact_and_rescore_multi(q, layer, dead, q_sub, st_sub, sub, cand_m, with_current, sc, reach,
                                                   eff_sink, eff_local);

        // Launch 4: exact radix top-rem_target + sure/band merge + bitonic sort + VRAM-to-VRAM 4-way hot commit.
        if (cand_m + 1 <= static_cast<int64_t>(WG) * 9)
            launch_final_topk_and_hot_commit<9>(q, layer, st_sub, sub, cap, cand_m, s.idx_top_k, with_current, sc,
                                                out_sub);
        else
            launch_final_topk_and_hot_commit<0>(q, layer, st_sub, sub, cap, cand_m, s.idx_top_k, with_current, sc,
                                                out_sub);
    }

    if (!stream) core::Runtime::get().finish(q);
}

void twindex_select_const_steps(const TwindexLayerBufs& layer, const float* dead, const float* q_idx,
                                const int32_t* steps_dev, int64_t nq, int64_t cap, int64_t cand_m, const QsaShapes& s,
                                const TwindexRopeArgs& rope, const TwindexScratch& sc, int32_t* out_ids, void* stream,
                                int64_t active_blocks, int sink_blocks, int local_blocks) {
    twindex_select(layer, dead, q_idx, const_cast<int32_t*>(steps_dev), nq, cap, cand_m, false, s, rope, sc, out_ids,
                   stream, active_blocks, sink_blocks, local_blocks);
}

}  // namespace strata::kernels
