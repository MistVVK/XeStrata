// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's IQR products to multiple matrix engines with a low-memory fallback.
// src/kernels/xe/iqr_mma.cpp - 3-GPU int8 matrix-engine kernels (Intel XMX 8x16x32 / 8x8x32, NVIDIA sm_80+ mma.sync
// m16n8k32, AMD RDNA3/4 WMMA 16x16x16, and portable joint_matrix 16x16x16) for IQR-V4 computed-trellis (TrellisMad),
// SignedI8, and multi-class vhead lm_head. Includes 2-stage dequant-once + BM=64 x BN=128 tiled INT8 MMA for large-M
// prefill across all three GPU architectures, with automatic zero-scratch fused fallback when VRAM is tight.
#include "amd_wmma.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "iqr_parts.hpp"
#include "nv_mma.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/tune_cache.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/act_contract.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_iqr_mma
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define IQR_MMA_ESIMD_BODY 0
#if defined(__AMDGCN__)
#define SYCL_ESIMD_KERNEL __attribute__((sycl_explicit_simd))
#define SYCL_ESIMD_FUNCTION __attribute__((sycl_explicit_simd))
#else
#include <sycl/ext/intel/esimd.hpp>
#endif
#else
#define IQR_MMA_ESIMD_BODY 1
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <vector>

namespace strata::kernels::iqr {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using namespace xe_detail;

template<typename E>
inline auto iqr_global(const E* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
        const_cast<E*>(p));
}

#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#define IQR_MMA_JOINT 0
#define IQR_MMA_WMMA STRATA_AMD_WMMA
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && (STRATA_NV_ARCH < 720)
#define IQR_MMA_JOINT 0
#define IQR_MMA_WMMA 0
#else
#define IQR_MMA_JOINT 1
#define IQR_MMA_WMMA 0
#endif
#define IQR_MMA_INTEL (IQR_MMA_JOINT && !STRATA_DEVICE_NOT_INTEL)

constexpr int kGrpN = 8;
constexpr size_t kMaxI8ScratchBytes = size_t{256} * 1024u * 1024u;  // cap per-device dequant scratch at 256 MiB

template<typename T>
inline auto local_as(
    sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) noexcept {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(
        static_cast<V>(p));
}

struct MmaArgs {
    DevCtx c;
    const int8_t* xq = nullptr;
    const int8_t* xq_lo = nullptr;
    const float* xs = nullptr;
    float* y_f32 = nullptr;
    uint16_t* y_bf16 = nullptr;
    uint16_t* y_f16 = nullptr;
    const int32_t* row_ids = nullptr;
    int64_t ldy = 0;
    int M = 0;
    int a_rows_cap = 0;
    int vocab_offset = 0;
    uint32_t n_vocab = 0;
    bool add = false;
    sycl::local_accessor<uint8_t, 1> lm;
};

struct EmptyPair {};

struct PairSide {
    DevCtx c1{};
    const int8_t* w8_1 = nullptr;
    float* y1_f32 = nullptr;
    uint16_t* y1_bf16 = nullptr;
    uint16_t* y1_f16 = nullptr;
    int64_t ldy1 = 0;
    int n_tn0 = 0;
};

template<bool Paired, int kBn = 128>
inline void unpack_tile_128(MmaArgs& a, const int8_t*& w8, const std::conditional_t<Paired, PairSide, EmptyPair>& pr,
                            int gid, int bm, int& tm, int& tn) noexcept {
    int n_tn = (static_cast<int>(a.c.N) + kBn - 1) / kBn;
    if constexpr (Paired) {
        n_tn = pr.n_tn0 + (static_cast<int>(pr.c1.N) + kBn - 1) / kBn;
    }
    const int n_tm = (a.M + bm - 1) / bm;
    const int grp_sz = n_tm * kGrpN;
    const int g_idx = gid / grp_sz;
    const int rem = gid - g_idx * grp_sz;
    const int tn0 = g_idx * kGrpN;
    const int gn = sycl::min(kGrpN, n_tn - tn0);
    tm = rem / gn;
    tn = tn0 + (rem - tm * gn);
    if constexpr (Paired) {
        if (tn >= pr.n_tn0) {
            a.c = pr.c1;
            if (w8 != nullptr) w8 = pr.w8_1;
            a.y_f32 = pr.y1_f32;
            a.y_bf16 = pr.y1_bf16;
            a.y_f16 = pr.y1_f16;
            a.ldy = pr.ldy1;
            tn -= pr.n_tn0;
        }
    }
}

template<bool Paired>
inline uint32_t unpack_tile_16(MmaArgs& a, const std::conditional_t<Paired, PairSide, EmptyPair>& pr,
                               uint32_t gid) noexcept {
    if constexpr (Paired) {
        const uint32_t n0 = static_cast<uint32_t>(pr.n_tn0);
        if (gid >= n0) {
            a.c = pr.c1;
            a.y_f32 = pr.y1_f32;
            a.y_bf16 = pr.y1_bf16;
            a.y_f16 = pr.y1_f16;
            a.ldy = pr.ldy1;
            return gid - n0;
        }
    }
    return gid;
}

[[maybe_unused]] inline float eval_fold_scale_dyn(const DevCtx& c, uint32_t r, uint32_t kb) noexcept {
    switch (static_cast<ScaleKind>(c.scale_kind)) {
        case ScaleKind::RowF32: return eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, r, kb);
        case ScaleKind::Bf16Group128: return eval_fold_scale<static_cast<int>(ScaleKind::Bf16Group128)>(c, r, kb);
        case ScaleKind::E4m3Group128TensorF32:
            return eval_fold_scale<static_cast<int>(ScaleKind::E4m3Group128TensorF32)>(c, r, kb);
        case ScaleKind::E4m3Group128RowF32:
            return eval_fold_scale<static_cast<int>(ScaleKind::E4m3Group128RowF32)>(c, r, kb);
        default: return eval_fold_scale<static_cast<int>(ScaleKind::U8Group256RowBf16)>(c, r, kb);
    }
}

[[maybe_unused]] inline float eval_row_scale_dyn(const DevCtx& c, uint32_t r) noexcept {
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        return eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r);
    }
    return 1.0f;
}

[[maybe_unused]] inline float eval_act_scale(const MmaArgs& a, int tok, uint32_t kb) noexcept {
    if (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) {
        return a.xs[static_cast<size_t>(tok) * static_cast<size_t>(a.c.nkb >> 1) + static_cast<size_t>(kb >> 1)];
    }
    return a.xs[static_cast<size_t>(tok) * static_cast<size_t>(a.c.nkb) + static_cast<size_t>(kb)];
}

[[maybe_unused]] inline void store_out(const MmaArgs& a, int tok, uint32_t r, float val) noexcept {
    if (tok >= a.M || r >= a.c.N) return;
    const float out_v = val * eval_row_scale_dyn(a.c, r);
    if (a.row_ids != nullptr) {
        const int32_t vid = a.row_ids[r] - a.vocab_offset;
        if (vid >= 0 && static_cast<uint32_t>(vid) < a.n_vocab) {
            a.y_f32[static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + static_cast<size_t>(vid)] = out_v;
        }
        return;
    }
    const size_t yoff = static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + static_cast<size_t>(r);
    if (a.y_f16 != nullptr) {
        a.y_f16[yoff] = dev_hf_sat_bits(out_v);
    } else if (a.y_bf16 != nullptr) {
        a.y_bf16[yoff] = dev_bf16_from_f32(out_v);
    } else {
        a.y_f32[yoff] = a.add ? (a.y_f32[yoff] + out_v) : out_v;
    }
}

/// Decode an already-fetched 16x128 trellis unit (`B = 2..7`) into row-major transposed SLM `s_tr[r][lane]`.
template<int B, int TR_LD>
inline void decode_raw_to_str32(const RawUnit<B, true>& raw, const DevCtx& c, int lane, uint32_t* s_tr) noexcept {
    uint32_t cw[4][RawUnit<B, true>::NW];
    uint32_t mw[4][RawUnit<B, true>::NW];
    build_trellis_columns<B>(raw, cw);
    build_trellis_mids<B>(cw, mw);
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    dispatch_mad24(a24, [&](auto m24_tag) {
        constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            uint32_t v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
            }
            s_tr[static_cast<size_t>(15 - q) * static_cast<size_t>(TR_LD) + static_cast<size_t>(lane)] =
                pack4_i8(v[0], v[1], v[2], v[3]);
        }
    });
}

// Sentinel B codes for Kind::TrellisMadG (plan §3.1 allowlist) inside MMA templates:
//   10 = (g=4, k=5) 1.25b, 11 = (g=2, k=3) 1.50b, 12 = (g=4, k=7) 1.75b, 13 = (g=2, k=5) 2.50b.
[[maybe_unused]] constexpr bool is_madg_b(int B) noexcept { return B >= 10 && B <= 13; }
[[maybe_unused]] constexpr int madg_g_of(int B) noexcept { return (B == 10 || B == 12) ? 4 : 2; }
[[maybe_unused]] constexpr int madg_k_of(int B) noexcept { return (B == 11) ? 3 : ((B == 12) ? 7 : 5); }

/// Decode an already-fetched 16x128 `TrellisMadG` unit directly into row-major transposed SLM `s_tr[r][0..31]`
/// without a 16-dword register staging array (preserving 128-GRF / low-register Small8 occupancy).
template<int G, int KBITS, int TR_LD>
inline void decode_madg_raw_to_str32(const MadgRawUnit<G, KBITS>& raw, const DevCtx& c, int lane,
                                     uint32_t* s_tr) noexcept {
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int p = 0; p < kPrev; ++p) {
        const uint32_t pk = raw.prev[p];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
        }
    }
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        const uint32_t pk = raw.cur[s];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
        }
#pragma unroll
        for (int j = 0; j < G; ++j) {
            const uint32_t aj = c.mad_a_g[j];
            const uint32_t bj = c.mad_b_g[j];
            uint32_t v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t h = mad_hash24(st[e], aj, bj);
                v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
            }
            s_tr[static_cast<size_t>(s * G + j) * static_cast<size_t>(TR_LD) + static_cast<size_t>(lane)] =
                pack4_i8(v[0], v[1], v[2], v[3]);
        }
    }
}

template<int G, int KBITS, int TR_LD>
inline void decode_madg_to_str32(const DevCtx& c, uint32_t rt, uint32_t kb, int lane, uint32_t* s_tr) noexcept {
    const MadgRawUnit<G, KBITS> raw =
        fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
    decode_madg_raw_to_str32<G, KBITS, TR_LD>(raw, c, lane, s_tr);
}

/// Decode one 16x128 unit (`B=2..7` TrellisMad, `B=8` SignedI8, or `B=10..13` TrellisMadG) into SLM `s_tr[r][0..31]`.
template<int B, int TR_LD>
inline void decode_unit_to_str32(const DevCtx& c, uint32_t rt, uint32_t kb, int lane, uint32_t* s_tr) noexcept {
    if constexpr (B == 8) {
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
        const uint32_t row0 = rt * 16u;
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        const int dr = lane >> 3;
        const int c16 = lane & 7;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const uint32_t r = row0 + static_cast<uint32_t>(rr + dr);
            u32x4 v{0u, 0u, 0u, 0u};
            if (r < c.N) {
                v = *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                                    static_cast<size_t>(c16) * 16u);
            }
            uint32_t* dst =
                s_tr + static_cast<size_t>(rr + dr) * static_cast<size_t>(TR_LD) + static_cast<size_t>(c16) * 4u;
            dst[0] = v[0];
            dst[1] = v[1];
            dst[2] = v[2];
            dst[3] = v[3];
        }
    } else if constexpr (is_madg_b(B)) {
        decode_madg_to_str32<madg_g_of(B), madg_k_of(B), TR_LD>(c, rt, kb, lane, s_tr);
    } else {
        const auto raw = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
        decode_raw_to_str32<B, TR_LD>(raw, c, lane, s_tr);
    }
}

/// VNNI SLM row stride in uint32_t dwords (16-byte aligned; +4 dwords breaks 8-way Xe2 bank conflicts).
template<int JN>
constexpr int kVnniLd = (JN == 16) ? 20 : 12;

/// Decode an already-fetched 16x128 trellis unit (`B=2..7`) into Intel XMX `ext_intel_packed` VNNI SLM `bw_sg`.
template<int JN, int B>
inline void decode_raw_to_vnni(const RawUnit<B, true> (&raws)[32 / JN], const DevCtx& c, int lane, int r_half,
                               uint32_t* bw_sg) noexcept {
    constexpr int kVPerLane = 32 / JN;
    constexpr size_t kLd = static_cast<size_t>(kVnniLd<JN>);
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    dispatch_mad24(a24, [&](auto m24_tag) {
        constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
        for (int vi = 0; vi < kVPerLane; ++vi) {
            const uint32_t vl = static_cast<uint32_t>(lane + vi * JN);
            uint32_t cw[4][RawUnit<B, true>::NW];
            uint32_t mw[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(raws[vi], cw);
            build_trellis_mids<B>(cw, mw);
            if constexpr (JN == 16) {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    uint32_t v[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                        v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                    }
                    bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(15 - q)] =
                        pack4_i8(v[0], v[1], v[2], v[3]);
                }
            } else {
                const int q0 = (r_half == 0) ? 8 : 0;
#pragma unroll
                for (int qi = 0; qi < 8; ++qi) {
                    const int q = q0 + qi;
                    uint32_t v[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                        v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                    }
                    bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(7 - qi)] =
                        pack4_i8(v[0], v[1], v[2], v[3]);
                }
            }
        }
    });
}

template<int JN, int G, int KBITS>
inline void decode_madg_raw_to_vnni(const MadgRawUnit<G, KBITS> (&raws)[32 / JN], const DevCtx& c, int lane, int r_half,
                                    uint32_t* bw_sg) noexcept {
    constexpr int kVPerLane = 32 / JN;
    constexpr size_t kLd = static_cast<size_t>(kVnniLd<JN>);
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    const int r0 = (JN == 16) ? 0 : (r_half * 8);
#pragma unroll
    for (int vi = 0; vi < kVPerLane; ++vi) {
        const uint32_t vl = static_cast<uint32_t>(lane + vi * JN);
        const MadgRawUnit<G, KBITS>& raw = raws[vi];
        uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int p = 0; p < kPrev; ++p) {
            const uint32_t pk = raw.prev[p];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
                st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
            }
        }
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            const uint32_t pk = raw.cur[s];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
                st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
            }
            if constexpr (JN == 16) {
                if constexpr (G == 4) {
                    uint32_t pk4[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t aj = c.mad_a_g[j];
                        const uint32_t bj = c.mad_b_g[j];
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash24(st[e], aj, bj);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        pk4[j] = pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                    *reinterpret_cast<sycl::uint4*>(bw_sg + static_cast<size_t>(vl) * kLd + static_cast<size_t>(s * 4)) =
                        sycl::uint4(pk4[0], pk4[1], pk4[2], pk4[3]);
                } else {
#pragma unroll
                    for (int j = 0; j < G; ++j) {
                        const uint32_t aj = c.mad_a_g[j];
                        const uint32_t bj = c.mad_b_g[j];
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash24(st[e], aj, bj);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(s * G + j)] =
                            pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                }
            } else {
                const int s_row = s * G;
                if (s_row >= r0 && s_row < r0 + 8) {
#pragma unroll
                    for (int j = 0; j < G; ++j) {
                        const uint32_t aj = c.mad_a_g[j];
                        const uint32_t bj = c.mad_b_g[j];
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash24(st[e], aj, bj);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(s_row + j - r0)] =
                            pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                }
            }
        }
    }
}

template<int JN, int G, int KBITS>
inline void decode_madg_to_vnni(const DevCtx& c, uint32_t rt, uint32_t kb, int lane, int r_half,
                                uint32_t* bw_sg) noexcept {
    constexpr int kVPerLane = 32 / JN;
    MadgRawUnit<G, KBITS> raws[kVPerLane];
#pragma unroll
    for (int vi = 0; vi < kVPerLane; ++vi) {
        const uint32_t vl = static_cast<uint32_t>(lane + vi * JN);
        raws[vi] = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl, true);
    }
    decode_madg_raw_to_vnni<JN, G, KBITS>(raws, c, lane, r_half, bw_sg);
}

template<int JN, int B>
inline void decode_unit_to_vnni(const DevCtx& c, uint32_t rt, uint32_t kb, int lane, int r_half,
                                uint32_t* bw_sg) noexcept {
    constexpr size_t kLd = static_cast<size_t>(kVnniLd<JN>);
    if constexpr (B == 8) {
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
        const uint32_t row0 = rt * 16u + static_cast<uint32_t>(r_half * 8);
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        if constexpr (JN == 16) {
            const int dr = lane >> 3;
            const int c16 = lane & 7;
#pragma unroll
            for (int rr = 0; rr < 16; rr += 2) {
                const uint32_t r = row0 + static_cast<uint32_t>(rr + dr);
                u32x4 v{0u, 0u, 0u, 0u};
                if (r < c.N) {
                    v = *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                                        static_cast<size_t>(c16) * 16u);
                }
                const int r_loc = rr + dr;
                bw_sg[static_cast<size_t>(c16 * 4 + 0) * kLd + static_cast<size_t>(r_loc)] = v[0];
                bw_sg[static_cast<size_t>(c16 * 4 + 1) * kLd + static_cast<size_t>(r_loc)] = v[1];
                bw_sg[static_cast<size_t>(c16 * 4 + 2) * kLd + static_cast<size_t>(r_loc)] = v[2];
                bw_sg[static_cast<size_t>(c16 * 4 + 3) * kLd + static_cast<size_t>(r_loc)] = v[3];
            }
        } else {
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const uint32_t r = row0 + static_cast<uint32_t>(rr);
                u32x4 v{0u, 0u, 0u, 0u};
                if (r < c.N) {
                    v = *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                                        static_cast<size_t>(lane) * 16u);
                }
                bw_sg[static_cast<size_t>(lane * 4 + 0) * kLd + static_cast<size_t>(rr)] = v[0];
                bw_sg[static_cast<size_t>(lane * 4 + 1) * kLd + static_cast<size_t>(rr)] = v[1];
                bw_sg[static_cast<size_t>(lane * 4 + 2) * kLd + static_cast<size_t>(rr)] = v[2];
                bw_sg[static_cast<size_t>(lane * 4 + 3) * kLd + static_cast<size_t>(rr)] = v[3];
            }
        }
    } else if constexpr (is_madg_b(B)) {
        decode_madg_to_vnni<JN, madg_g_of(B), madg_k_of(B)>(c, rt, kb, lane, r_half, bw_sg);
    } else {
        constexpr int kVPerLane = 32 / JN;
        RawUnit<B, true> raws[kVPerLane];
#pragma unroll
        for (int vi = 0; vi < kVPerLane; ++vi) {
            raws[vi] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane + vi * JN),
                                           true);
        }
        decode_raw_to_vnni<JN, B>(raws, c, lane, r_half, bw_sg);
    }
}

// ============================================================================
// 0. Stage-1 Dequant-Once Kernel: TrellisMad -> contiguous int8_t[N, K]
// ============================================================================

template<int B>
struct IqrDequantToI8Kernel {
    static constexpr int kWaves = 4;
    static constexpr int kLanes = kWaves * 32;  // 128 threads
    static constexpr int kTrLd = 33;            // 16 * 33 * 4 = 2112 B per wave
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kLocal = kWaves * kTrDwords * 4;
    DevCtx c;
    int8_t* dst;
    float* ws_kn;  // optional [K/group_k, ws_ld] float weight scales for oneDNN group-K INT8 matmul
    uint32_t ws_ld;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t n_tiles = c.N / 16u;
        const uint32_t total = n_tiles * c.nkb;
        const uint32_t uid = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kWaves) +
                             static_cast<uint32_t>(sgid);
        if (uid >= total) return;
        const uint32_t rt = uid / c.nkb;
        const uint32_t kb = uid - rt * c.nkb;

        auto* s_tr = reinterpret_cast<uint32_t*>(lm.template get_multi_ptr<sycl::access::decorated::no>().get()) +
                     static_cast<size_t>(sgid) * kTrDwords;
        decode_unit_to_str32<B, kTrLd>(c, rt, kb, lane, s_tr);
        sycl::group_barrier(sg);

        const uint32_t row0 = rt * 16u;
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        const int dr = lane >> 3;  // 0..3
        const int c16 = lane & 7;  // 0..7
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const uint32_t* src =
                s_tr + static_cast<size_t>(rr + dr) * kTrLd + static_cast<size_t>(c16) * 4u;
            const u32x4 v{src[0], src[1], src[2], src[3]};
            *reinterpret_cast<u32x4*>(dst + static_cast<size_t>(row0 + static_cast<uint32_t>(rr + dr)) *
                                                static_cast<size_t>(c.K) +
                                      k0 + static_cast<size_t>(c16) * 16u) = v;
        }
        if (ws_kn != nullptr && lane < 16) {
            const uint32_t r = row0 + static_cast<uint32_t>(lane);
            const size_t wld = static_cast<size_t>(ws_ld > 0u ? ws_ld : c.N);
            if (r < c.N) {
                if (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) {
                    if ((kb & 1u) == 0u) {
                        ws_kn[static_cast<size_t>(kb >> 1) * wld + static_cast<size_t>(r)] =
                            eval_fold_scale_dyn(c, r, kb) * eval_row_scale_dyn(c, r);
                    }
                } else {
                    ws_kn[static_cast<size_t>(kb) * wld + static_cast<size_t>(r)] =
                        eval_fold_scale_dyn(c, r, kb) * eval_row_scale_dyn(c, r);
                }
            }
        }
    }
};

template<int G, int KBITS>
struct IqrDequantMadgToI8Kernel {
    static constexpr int kWaves = 4;
    static constexpr int kLanes = kWaves * 32;  // 128 threads
    static constexpr int kTrLd = 33;            // 16 * 33 * 4 = 2112 B per wave
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kLocal = kWaves * kTrDwords * 4;
    DevCtx c;
    int8_t* dst;
    float* ws_kn;  // optional [K/group_k, ws_ld] float weight scales for oneDNN group-K INT8 matmul
    uint32_t ws_ld;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t n_tiles = c.N / 16u;
        const uint32_t total = n_tiles * c.nkb;
        const uint32_t uid = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kWaves) +
                             static_cast<uint32_t>(sgid);
        if (uid >= total) return;
        const uint32_t rt = uid / c.nkb;
        const uint32_t kb = uid - rt * c.nkb;

        uint32_t wt[16];
        decode_madg_unit_i8<G, KBITS>(c, rt, kb, static_cast<uint32_t>(lane), wt);

        auto* s_tr = reinterpret_cast<uint32_t*>(lm.template get_multi_ptr<sycl::access::decorated::no>().get()) +
                     static_cast<size_t>(sgid) * kTrDwords;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_tr[static_cast<size_t>(r) * kTrLd + static_cast<size_t>(lane)] = wt[r];
        }
        sycl::group_barrier(sg);

        const uint32_t row0 = rt * 16u;
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        const int dr = lane >> 3;  // 0..3
        const int c16 = lane & 7;  // 0..7
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const uint32_t* src =
                s_tr + static_cast<size_t>(rr + dr) * kTrLd + static_cast<size_t>(c16) * 4u;
            const u32x4 v{src[0], src[1], src[2], src[3]};
            *reinterpret_cast<u32x4*>(dst + static_cast<size_t>(row0 + static_cast<uint32_t>(rr + dr)) *
                                                static_cast<size_t>(c.K) +
                                      k0 + static_cast<size_t>(c16) * 16u) = v;
        }
        if (ws_kn != nullptr && lane < 16) {
            const uint32_t r = row0 + static_cast<uint32_t>(lane);
            const size_t wld = static_cast<size_t>(ws_ld > 0u ? ws_ld : c.N);
            if (r < c.N) {
                if (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) {
                    if ((kb & 1u) == 0u) {
                        ws_kn[static_cast<size_t>(kb >> 1) * wld + static_cast<size_t>(r)] =
                            eval_fold_scale_dyn(c, r, kb) * eval_row_scale_dyn(c, r);
                    }
                } else {
                    ws_kn[static_cast<size_t>(kb) * wld + static_cast<size_t>(r)] =
                        eval_fold_scale_dyn(c, r, kb) * eval_row_scale_dyn(c, r);
                }
            }
        }
    }
};

struct IqrExtractScalesKernel {
    static constexpr int kLanes = 256;
    DevCtx c;
    float* ws_kn;

    [[sycl::reqd_work_group_size(kLanes)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t idx = static_cast<uint32_t>(it.get_global_linear_id());
        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t n_grp = g256 ? (c.nkb >> 1) : c.nkb;
        const uint32_t total = n_grp * c.N;
        if (idx >= total) return;
        const uint32_t g = idx / c.N;
        const uint32_t r = idx - g * c.N;
        const uint32_t kb = g256 ? (g << 1) : g;
        ws_kn[idx] = eval_fold_scale_dyn(c, r, kb) * eval_row_scale_dyn(c, r);
    }
};

// ============================================================================
// 1. Intel XMX (8x16x32 Xe2 and 8x8x32 Xe-HPG)
// ============================================================================

template<int B, bool TWO_RT, bool VHEAD, bool GLOBAL_A = false, bool Paired = false, int KW_V = 4,
         bool GRF256 = false>
struct IqrXmx16SmallKernel {
    static constexpr int KW = KW_V;
    static constexpr int JN = 16;
    static constexpr int IM = 8;
    static constexpr int IK = 32;
    static constexpr int kLanes = KW * JN;
    static constexpr int kBwLd = kVnniLd<JN>;
    static constexpr int kBwBytes = 32 * kBwLd * 4;
    static constexpr int kAlRows = TWO_RT ? 16 : 8;
    // B >= 5 / MadG / SignedI8 carry double-buffered weight units + trellis intermediates alongside joint_matrix tiles;
    // on Xe2 wide/medium projections (N >= 2048) benefit from 256 GRFs to avoid spills, while narrow-N (shared/kv)
    // keeps 128 GRFs for higher occupancy.
    static constexpr int kGrf = (TWO_RT || GRF256) ? 256 : 128;
    // GLOBAL_A: the A operand is read straight from global (2D block loads), so no activation SLM is staged; the smaller
    // work-group footprint lets more work-groups reside per Xe core, reducing the narrow-N wave tail.
    static constexpr int kAlBytes = GLOBAL_A ? 0 : kAlRows * kBlockK * (VHEAD ? 2 : 1);
    static constexpr int kSgBytes = kBwBytes + kAlBytes;
    static constexpr int kLocal = KW * kSgBytes;
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_INTEL
        MmaArgs a = a_in;
        const uint32_t rt = unpack_tile_16<Paired>(a, pr, static_cast<uint32_t>(it.get_group(0)));
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t row0 = rt * 16u;
        const uint32_t r = row0 + static_cast<uint32_t>(lane);

        const auto base = a.lm.template get_multi_ptr<sycl::access::decorated::no>();
        const auto sg_mem = base + static_cast<ptrdiff_t>(sgid) * kSgBytes;
        auto bl = local_as<int8_t>(sg_mem);
        auto* bw_sg = reinterpret_cast<uint32_t*>(sg_mem.get());
        // Compute SLM pointers only in the staged path; GLOBAL_A has no activation allocation.
        [[maybe_unused]] auto slm_a = [&](bool lo) {
            return local_as<int8_t>(sg_mem + kBwBytes + (lo ? kAlRows * kBlockK : 0));
        };

        float acc0[IM] = {};
        float acc1[IM] = {};

        // The host dispatches global A only for full row tiles. K is already a multiple of kBlockK.
        [[maybe_unused]] auto load_am_global = [&](auto& am, const int8_t* xsrc, int m0, size_t kx) {
            const auto offset = static_cast<ptrdiff_t>(static_cast<size_t>(m0) * a.c.K + kx);
            mx::joint_matrix_load(sg, am, iqr_global(xsrc) + offset, a.c.K);
        };

        [[maybe_unused]] auto load_a_block = [&](auto dst, const int8_t* src_x, int t0, uint32_t kb) {
            const int rr = lane >> 1;
            const int c_half = (lane & 1) * 16;
            const int tr = t0 + rr;
            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(c_half);
            if (tr < a.M) {
                const int8_t* row_p = src_x + static_cast<size_t>(tr) * static_cast<size_t>(a.c.K) + base_k;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const u32x4 val = *reinterpret_cast<const u32x4*>(row_p + static_cast<size_t>(p * IK));
                    *reinterpret_cast<u32x4*>(dst.get() + static_cast<size_t>(rr * kBlockK + p * IK + c_half)) = val;
                }
            } else {
                const u32x4 z{0u, 0u, 0u, 0u};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    *reinterpret_cast<u32x4*>(dst.get() + static_cast<size_t>(rr * kBlockK + p * IK + c_half)) = z;
                }
            }
        };

        constexpr int kMgG = is_madg_b(B) ? madg_g_of(B) : 4;
        constexpr int kMgK = is_madg_b(B) ? madg_k_of(B) : 5;
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r[2];
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r[2];
        [[maybe_unused]] MadgRawUnit<kMgG, kMgK> cur_m[2];
        [[maybe_unused]] MadgRawUnit<kMgG, kMgK> nxt_m[2];
        [[maybe_unused]] std::conditional_t<B == 8, u32x4, uint8_t> cur_i8[B == 8 ? 8 : 1];
        if constexpr (B < 8) {
            const bool live0 = static_cast<uint32_t>(sgid) < a.c.nkb;
            cur_r[0] = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                           static_cast<uint32_t>(lane), live0);
            cur_r[1] = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                           static_cast<uint32_t>(lane + 16), live0);
        } else if constexpr (is_madg_b(B)) {
            const bool live0 = static_cast<uint32_t>(sgid) < a.c.nkb;
            cur_m[0] = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                                   static_cast<uint32_t>(lane), live0);
            cur_m[1] = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                                   static_cast<uint32_t>(lane + 16), live0);
        } else if constexpr (B == 8) {
            const auto* w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
            const int dr = lane >> 3;
            const int c16 = lane & 7;
            const bool live0 = static_cast<uint32_t>(sgid) < a.c.nkb;
            const size_t k0 = static_cast<size_t>(sgid) * kBlockK + static_cast<size_t>(c16) * 16u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t rr = row0 + static_cast<uint32_t>(i * 2 + dr);
                cur_i8[i] = (live0 && rr < a.c.N)
                                ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(rr) * static_cast<size_t>(a.c.K) + k0)
                                : u32x4{0u, 0u, 0u, 0u};
            }
        }

        for (uint32_t kb = static_cast<uint32_t>(sgid); kb < a.c.nkb; kb += static_cast<uint32_t>(KW)) {
            if constexpr (B < 8) {
                if (kb + static_cast<uint32_t>(KW) < a.c.nkb) {
                    nxt_r[0] = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt,
                                                   kb + static_cast<uint32_t>(KW), static_cast<uint32_t>(lane), true);
                    nxt_r[1] =
                        fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                            static_cast<uint32_t>(lane + 16), true);
                }
                decode_raw_to_vnni<JN, B>(cur_r, a.c, lane, 0, bw_sg);
                cur_r[0] = nxt_r[0];
                cur_r[1] = nxt_r[1];
            } else if constexpr (is_madg_b(B)) {
                if (kb + static_cast<uint32_t>(KW) < a.c.nkb) {
                    nxt_m[0] =
                        fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt,
                                                    kb + static_cast<uint32_t>(KW), static_cast<uint32_t>(lane), true);
                    nxt_m[1] = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt,
                                                           kb + static_cast<uint32_t>(KW),
                                                           static_cast<uint32_t>(lane + 16), true);
                }
                decode_madg_raw_to_vnni<JN, kMgG, kMgK>(cur_m, a.c, lane, 0, bw_sg);
                cur_m[0] = nxt_m[0];
                cur_m[1] = nxt_m[1];
            } else if constexpr (B == 8) {
                const auto* w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
                const int dr = lane >> 3;
                const int c16 = lane & 7;
                const bool has_nxt = (kb + static_cast<uint32_t>(KW)) < a.c.nkb;
                const size_t k_nxt =
                    static_cast<size_t>(kb + static_cast<uint32_t>(KW)) * kBlockK + static_cast<size_t>(c16) * 16u;
                constexpr size_t kLd = static_cast<size_t>(kVnniLd<JN>);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r_loc = i * 2 + dr;
                    const uint32_t rr = row0 + static_cast<uint32_t>(r_loc);
                    const u32x4 nxt_v =
                        (has_nxt && rr < a.c.N)
                            ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(rr) * static_cast<size_t>(a.c.K) + k_nxt)
                            : u32x4{0u, 0u, 0u, 0u};
                    const u32x4 v = cur_i8[i];
                    bw_sg[static_cast<size_t>(c16 * 4 + 0) * kLd + static_cast<size_t>(r_loc)] = v[0];
                    bw_sg[static_cast<size_t>(c16 * 4 + 1) * kLd + static_cast<size_t>(r_loc)] = v[1];
                    bw_sg[static_cast<size_t>(c16 * 4 + 2) * kLd + static_cast<size_t>(r_loc)] = v[2];
                    bw_sg[static_cast<size_t>(c16 * 4 + 3) * kLd + static_cast<size_t>(r_loc)] = v[3];
                    cur_i8[i] = nxt_v;
                }
            } else {
                decode_unit_to_vnni<JN, B>(a.c, rt, kb, lane, 0, bw_sg);
            }
            if constexpr (!GLOBAL_A) {
                load_a_block(slm_a(false), a.xq, 0, kb);
                if constexpr (TWO_RT) load_a_block(slm_a(false) + ptrdiff_t{IM} * kBlockK, a.xq, IM, kb);
                if constexpr (VHEAD) {
                    load_a_block(slm_a(true), a.xq_lo, 0, kb);
                    if constexpr (TWO_RT) load_a_block(slm_a(true) + ptrdiff_t{IM} * kBlockK, a.xq_lo, IM, kb);
                }
            }
            sycl::group_barrier(sg);

            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> ci0, ci1;
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> cil0, cil1;
            mx::joint_matrix_fill(sg, ci0, 0);
            if constexpr (TWO_RT) mx::joint_matrix_fill(sg, ci1, 0);
            if constexpr (VHEAD) {
                mx::joint_matrix_fill(sg, cil0, 0);
                if constexpr (TWO_RT) mx::joint_matrix_fill(sg, cil1, 0);
            }

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const ptrdiff_t p_ik = static_cast<ptrdiff_t>(p) * IK;
                const size_t kx = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(p_ik);
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, JN, mx::layout::ext_intel_packed> bm;
                mx::joint_matrix_load(sg, bm, bl + static_cast<ptrdiff_t>(p) * 8 * kBwLd * 4, size_t{kBwLd} * 4u);
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> am;
                if constexpr (GLOBAL_A) load_am_global(am, a.xq, 0, kx);
                else mx::joint_matrix_load(sg, am, slm_a(false) + p_ik, kBlockK);
                mx::joint_matrix_mad(sg, ci0, am, bm, ci0);
                if constexpr (TWO_RT) {
                    if constexpr (GLOBAL_A) load_am_global(am, a.xq, IM, kx);
                    else mx::joint_matrix_load(sg, am, slm_a(false) + ptrdiff_t{IM} * kBlockK + p_ik, kBlockK);
                    mx::joint_matrix_mad(sg, ci1, am, bm, ci1);
                }
                if constexpr (VHEAD) {
                    if constexpr (GLOBAL_A) load_am_global(am, a.xq_lo, 0, kx);
                    else mx::joint_matrix_load(sg, am, slm_a(true) + p_ik, kBlockK);
                    mx::joint_matrix_mad(sg, cil0, am, bm, cil0);
                    if constexpr (TWO_RT) {
                        if constexpr (GLOBAL_A) load_am_global(am, a.xq_lo, IM, kx);
                        else mx::joint_matrix_load(sg, am, slm_a(true) + ptrdiff_t{IM} * kBlockK + p_ik, kBlockK);
                        mx::joint_matrix_mad(sg, cil1, am, bm, cil1);
                    }
                }
            }
            sycl::group_barrier(sg);

            const float ws = (r < a.c.N) ? eval_fold_scale_dyn(a.c, r, kb) : 0.0f;
            {
                int idx = 0;
                mx::joint_matrix_apply(sg, ci0, [&](int32_t& v) {
                    if (idx < a.M) {
                        const float as = eval_act_scale(a, idx, kb);
                        const float dv = VHEAD ? (128.0f * static_cast<float>(v)) : static_cast<float>(v);
                        acc0[idx] = sycl::fma(dv, ws * as, acc0[idx]);
                    }
                    ++idx;
                });
                if constexpr (VHEAD) {
                    idx = 0;
                    mx::joint_matrix_apply(sg, cil0, [&](int32_t& v) {
                        if (idx < a.M) {
                            const float as = eval_act_scale(a, idx, kb);
                            acc0[idx] = sycl::fma(static_cast<float>(v), ws * as, acc0[idx]);
                        }
                        ++idx;
                    });
                }
            }
            if constexpr (TWO_RT) {
                int idx = 0;
                mx::joint_matrix_apply(sg, ci1, [&](int32_t& v) {
                    const int tok = IM + idx;
                    if (tok < a.M) {
                        const float as = eval_act_scale(a, tok, kb);
                        const float dv = VHEAD ? (128.0f * static_cast<float>(v)) : static_cast<float>(v);
                        acc1[idx] = sycl::fma(dv, ws * as, acc1[idx]);
                    }
                    ++idx;
                });
                if constexpr (VHEAD) {
                    idx = 0;
                    mx::joint_matrix_apply(sg, cil1, [&](int32_t& v) {
                        const int tok = IM + idx;
                        if (tok < a.M) {
                            const float as = eval_act_scale(a, tok, kb);
                            acc1[idx] = sycl::fma(static_cast<float>(v), ws * as, acc1[idx]);
                        }
                        ++idx;
                    });
                }
            }
        }

        sycl::group_barrier(grp);
        auto* s_red = reinterpret_cast<float*>(base.get());
#pragma unroll
        for (int i = 0; i < IM; ++i) {
            s_red[static_cast<size_t>((sgid * kAlRows + i) * JN + lane)] = acc0[i];
            if constexpr (TWO_RT) s_red[static_cast<size_t>((sgid * kAlRows + IM + i) * JN + lane)] = acc1[i];
        }
        sycl::group_barrier(grp);

        for (int t = sgid; t < kAlRows; t += KW) {
            if (t < a.M) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KW; ++w) {
                    sum += s_red[static_cast<size_t>((w * kAlRows + t) * JN + lane)];
                }
                store_out(a, t, r, sum);
            }
        }
#else
        (void) it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<kGrf>,
                                  syclex::sub_group_size<STRATA_SUB_GROUP(JN)>};
    }
};

template<int JN, int B, int BM_V, bool VHEAD, bool Paired = false>
struct IqrXmxPrefillKernel {
    static constexpr int IM = 8;
    static constexpr int IK = 32;
    static constexpr int BN = 64;
    static constexpr int BM = BM_V;
    static constexpr int kSgs = BN / JN;
    static constexpr int kLanes = BN;
    static constexpr int MT = BM / IM;
    static constexpr int kBwLd = kVnniLd<JN>;
    static constexpr int kSaBytes = BM * kBlockK * (VHEAD ? 2 : 1);
    static constexpr int kBwSgBytes = 32 * kBwLd * 4;
    static constexpr int kLocal = kSaBytes + kSgs * kBwSgBytes;
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_INTEL
        MmaArgs a = a_in;
        const int8_t* dummy_w8 = nullptr;
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        int tm = 0, tn = 0;
        unpack_tile_128<Paired, BN>(a, dummy_w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const uint32_t rt =
            (JN == 16) ? static_cast<uint32_t>(tn * 4 + sgid) : static_cast<uint32_t>(tn * 4 + (sgid >> 1));
        const int r_half = (JN == 16) ? 0 : (sgid & 1);
        const uint32_t row0 = rt * 16u;
        const uint32_t r = row0 + static_cast<uint32_t>(r_half * 8 + lane);
        const bool sg_live = (row0 < a.c.N);

        const auto base = a.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto sA_hi = local_as<int8_t>(base);
        auto sA_lo = local_as<int8_t>(base + (VHEAD ? (BM * kBlockK) : 0));
        auto bl = local_as<int8_t>(base + kSaBytes + static_cast<ptrdiff_t>(sgid) * kBwSgBytes);
        auto* bw_sg = reinterpret_cast<uint32_t*>(bl.get());

        float acc[MT][IM] = {};

        auto load_sA = [&](auto dst, const int8_t* src_x, uint32_t kb) {
            constexpr int kChunks = (BM * kBlockK) / 16;
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
#pragma unroll
            for (int c = lid; c < kChunks; c += kLanes) {
                const int rr = c >> 3;
                const int c16 = c & 7;
                const int tok = t_base + rr;
                const u32x4 v =
                    (tok < a.M)
                        ? *reinterpret_cast<const u32x4*>(src_x + static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) +
                                                          k0 + static_cast<size_t>(c16) * 16u)
                        : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(dst.get() + static_cast<size_t>(rr * kBlockK + c16 * 16)) = v;
            }
        };

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            load_sA(sA_hi, a.xq, kb);
            if constexpr (VHEAD) load_sA(sA_lo, a.xq_lo, kb);
            if (sg_live) {
                decode_unit_to_vnni<JN, B>(a.c, rt, kb, lane, r_half, bw_sg);
            }
            sycl::group_barrier(grp);

            if (sg_live) {
                static_assert(MT == 2 || MT == 4, "IqrXmxPrefillKernel supports BM=16 (MT=2) or BM=32 (MT=4)");
                mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> ci0, ci1, ci2, ci3;
                mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> cil0, cil1;
                mx::joint_matrix_fill(sg, ci0, 0);
                mx::joint_matrix_fill(sg, ci1, 0);
                if constexpr (MT == 4) {
                    mx::joint_matrix_fill(sg, ci2, 0);
                    mx::joint_matrix_fill(sg, ci3, 0);
                }
                if constexpr (VHEAD) {
                    mx::joint_matrix_fill(sg, cil0, 0);
                    mx::joint_matrix_fill(sg, cil1, 0);
                }

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, JN, mx::layout::ext_intel_packed> bm;
                    mx::joint_matrix_load(sg, bm, bl + static_cast<ptrdiff_t>(p) * 8 * kBwLd * 4, size_t{kBwLd} * 4u);
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> am;
                    mx::joint_matrix_load(sg, am, sA_hi + static_cast<ptrdiff_t>(p) * IK, kBlockK);
                    mx::joint_matrix_mad(sg, ci0, am, bm, ci0);
                    mx::joint_matrix_load(sg, am, sA_hi + ptrdiff_t{IM} * kBlockK + static_cast<ptrdiff_t>(p) * IK,
                                          kBlockK);
                    mx::joint_matrix_mad(sg, ci1, am, bm, ci1);
                    if constexpr (MT == 4) {
                        mx::joint_matrix_load(sg, am, sA_hi + ptrdiff_t{2} * IM * kBlockK + static_cast<ptrdiff_t>(p) * IK,
                                              kBlockK);
                        mx::joint_matrix_mad(sg, ci2, am, bm, ci2);
                        mx::joint_matrix_load(sg, am, sA_hi + ptrdiff_t{3} * IM * kBlockK + static_cast<ptrdiff_t>(p) * IK,
                                              kBlockK);
                        mx::joint_matrix_mad(sg, ci3, am, bm, ci3);
                    }
                    if constexpr (VHEAD) {
                        mx::joint_matrix_load(sg, am, sA_lo + static_cast<ptrdiff_t>(p) * IK, kBlockK);
                        mx::joint_matrix_mad(sg, cil0, am, bm, cil0);
                        mx::joint_matrix_load(sg, am, sA_lo + ptrdiff_t{IM} * kBlockK + static_cast<ptrdiff_t>(p) * IK,
                                              kBlockK);
                        mx::joint_matrix_mad(sg, cil1, am, bm, cil1);
                    }
                }

                const float ws = (r < a.c.N) ? eval_fold_scale_dyn(a.c, r, kb) : 0.0f;
                {
                    int idx = 0;
                    mx::joint_matrix_apply(sg, ci0, [&](int32_t& v) {
                        const int tok = t_base + idx;
                        if (tok < a.M) {
                            const float as = eval_act_scale(a, tok, kb);
                            const float dv = VHEAD ? (128.0f * static_cast<float>(v)) : static_cast<float>(v);
                            acc[0][idx] = sycl::fma(dv, ws * as, acc[0][idx]);
                        }
                        ++idx;
                    });
                    if constexpr (VHEAD) {
                        idx = 0;
                        mx::joint_matrix_apply(sg, cil0, [&](int32_t& v) {
                            const int tok = t_base + idx;
                            if (tok < a.M) {
                                const float as = eval_act_scale(a, tok, kb);
                                acc[0][idx] = sycl::fma(static_cast<float>(v), ws * as, acc[0][idx]);
                            }
                            ++idx;
                        });
                    }
                }
                {
                    int idx = 0;
                    mx::joint_matrix_apply(sg, ci1, [&](int32_t& v) {
                        const int tok = t_base + IM + idx;
                        if (tok < a.M) {
                            const float as = eval_act_scale(a, tok, kb);
                            const float dv = VHEAD ? (128.0f * static_cast<float>(v)) : static_cast<float>(v);
                            acc[1][idx] = sycl::fma(dv, ws * as, acc[1][idx]);
                        }
                        ++idx;
                    });
                    if constexpr (VHEAD) {
                        idx = 0;
                        mx::joint_matrix_apply(sg, cil1, [&](int32_t& v) {
                            const int tok = t_base + IM + idx;
                            if (tok < a.M) {
                                const float as = eval_act_scale(a, tok, kb);
                                acc[1][idx] = sycl::fma(static_cast<float>(v), ws * as, acc[1][idx]);
                            }
                            ++idx;
                        });
                    }
                }
                if constexpr (MT == 4) {
                    int idx = 0;
                    mx::joint_matrix_apply(sg, ci2, [&](int32_t& v) {
                        const int tok = t_base + 2 * IM + idx;
                        if (tok < a.M) {
                            const float as = eval_act_scale(a, tok, kb);
                            acc[2][idx] = sycl::fma(static_cast<float>(v), ws * as, acc[2][idx]);
                        }
                        ++idx;
                    });
                    idx = 0;
                    mx::joint_matrix_apply(sg, ci3, [&](int32_t& v) {
                        const int tok = t_base + 3 * IM + idx;
                        if (tok < a.M) {
                            const float as = eval_act_scale(a, tok, kb);
                            acc[3][idx] = sycl::fma(static_cast<float>(v), ws * as, acc[3][idx]);
                        }
                        ++idx;
                    });
                }
            }
            sycl::group_barrier(grp);
        }

        if (sg_live) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int i = 0; i < IM; ++i) {
                    store_out(a, t_base + mt * IM + i, r, acc[mt][i]);
                }
            }
        }
#else
        (void) it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(JN)>};
    }
};

/// High-throughput Intel Xe2 XMX16 2-stage double-buffered INT8 GEMM (BM=64, BN=128, BK=64, 16 SGs = 256 threads,
/// ~26.8 KiB SLM = 2 stages + s_xs, 1 barrier/step, overlapping global loads with XMX compute) over int8_t W[N, K].
template<bool Paired = false>
struct IqrXmx16I8GemmKernel {
    [[maybe_unused]] static constexpr int IM = 8;
    [[maybe_unused]] static constexpr int JN = 16;
    [[maybe_unused]] static constexpr int IK = 32;
    static constexpr int BM = 64;
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = 64;
    [[maybe_unused]] static constexpr int kSaLd = BK + 16;   // 80 B (16B aligned, bank-padded)
    [[maybe_unused]] static constexpr int kSbLd = BN + 4;    // 132 dwords = 528 B (16B aligned, bank-padded)
    static constexpr int kLanes = 256;                       // 16 SGs: 4 M-SGs (16 tok) x 4 N-SGs (32 rows)
    [[maybe_unused]] static constexpr int kSaBytes = BM * kSaLd;            // 5120 B
    [[maybe_unused]] static constexpr int kSbBytes = (BK / 4) * kSbLd * 4;  // 8448 B (VNNI packed)
    [[maybe_unused]] static constexpr int kStageBytes = kSaBytes + kSbBytes;  // 13568 B
    [[maybe_unused]] static constexpr int kXsBytes = BM * 4;                  // 256 B
    static constexpr int kLocal = 2 * kStageBytes + kXsBytes;                 // 27392 B (fits 32 KiB)
    MmaArgs a_in;
    const int8_t* w8_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_INTEL
        MmaArgs a = a_in;
        const int8_t* w8 = w8_in;
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wm = sgid >> 2;  // 0..3 (16 tokens each)
        const int wn = sgid & 3;   // 0..3 (32 rows each)

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + lane);
        const uint32_t r1 = r0 + 16u;

        const auto base = a.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto* s_xs = reinterpret_cast<float*>(base.get() + static_cast<ptrdiff_t>(2) * kStageBytes);

        float acc[2][2][IM] = {};
        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> ci00, ci01, ci10, ci11;
        mx::joint_matrix_fill(sg, ci00, 0);
        mx::joint_matrix_fill(sg, ci01, 0);
        mx::joint_matrix_fill(sg, ci10, 0);
        mx::joint_matrix_fill(sg, ci11, 0);

        const int ld_ar = lid >> 2;  // 0..63
        const int ld_ac = lid & 3;   // 0..3
        const int ld_br0 = lid >> 2;
        const int ld_br1 = ld_br0 + 64;
        const int ld_bc = lid & 3;
        const int tok_ld = t_base + ld_ar;
        const int nr0 = n_base + ld_br0;
        const int nr1 = n_base + ld_br1;

        auto load_step_regs = [&](uint32_t step, u32x4& av, u32x4& bv0, u32x4& bv1) {
            const size_t k0 = static_cast<size_t>(step) * BK + static_cast<size_t>(ld_ac) * 16u;
            av = (tok_ld < a.M)
                     ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok_ld) * static_cast<size_t>(a.c.K) +
                                                       k0)
                     : u32x4{0u, 0u, 0u, 0u};
            bv0 = (nr0 < static_cast<int>(a.c.N))
                      ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(nr0) * static_cast<size_t>(a.c.K) + k0)
                      : u32x4{0u, 0u, 0u, 0u};
            bv1 = (nr1 < static_cast<int>(a.c.N))
                      ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(nr1) * static_cast<size_t>(a.c.K) + k0)
                      : u32x4{0u, 0u, 0u, 0u};
        };

        auto store_step_slm = [&](int stage, const u32x4& av, const u32x4& bv0, const u32x4& bv1) {
            const auto st = base + static_cast<ptrdiff_t>(stage) * kStageBytes;
            auto sA = local_as<int8_t>(st);
            auto* sB_u32 = reinterpret_cast<uint32_t*>(local_as<int8_t>(st + kSaBytes).get());
            *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(ld_ar * kSaLd + ld_ac * 16)) = av;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sB_u32[static_cast<size_t>(ld_bc * 4 + j) * kSbLd + static_cast<size_t>(ld_br0)] = bv0[j];
                sB_u32[static_cast<size_t>(ld_bc * 4 + j) * kSbLd + static_cast<size_t>(ld_br1)] = bv1[j];
            }
        };

        const uint32_t n_steps = a.c.nkb * 2u;  // BK = 64 -> 2 steps per 128-K block
        const bool g256 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((a.c.nkb & 1u) == 0u) && (a.c.scale2 != nullptr);
        const uint32_t nkb256 = a.c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(a.c.scale);
        const uint32_t flush_mask = g256 ? 3u : 1u;
        u32x4 av, bv0, bv1;
        load_step_regs(0u, av, bv0, bv1);
        store_step_slm(0, av, bv0, bv1);
        if (lid < BM) {
            const int t_xs = t_base + lid;
            s_xs[lid] = (t_xs < a.M) ? eval_act_scale(a, t_xs, 0u) : 0.0f;
        }
        sycl::group_barrier(grp);

        for (uint32_t step = 0; step < n_steps; ++step) {
            const int cur = static_cast<int>(step & 1u);
            const int nxt = cur ^ 1;
            const bool has_next = (step + 1u < n_steps);
            if (has_next) {
                load_step_regs(step + 1u, av, bv0, bv1);
            }

            const auto st = base + static_cast<ptrdiff_t>(cur) * kStageBytes;
            const auto sA = local_as<int8_t>(st);
            const auto sB_i8 = local_as<int8_t>(st + kSaBytes);

#pragma unroll
            for (int p = 0; p < 2; ++p) {
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, JN, mx::layout::ext_intel_packed> b0, b1;
                mx::joint_matrix_load(
                    sg, b0, sB_i8 + (static_cast<ptrdiff_t>(p) * 8 * kSbLd + static_cast<ptrdiff_t>(wn) * 32) * 4,
                    size_t{kSbLd} * 4u);
                mx::joint_matrix_load(
                    sg, b1, sB_i8 + (static_cast<ptrdiff_t>(p) * 8 * kSbLd + static_cast<ptrdiff_t>(wn) * 32 + 16) * 4,
                    size_t{kSbLd} * 4u);
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> a0, a1;
                mx::joint_matrix_load(sg, a0,
                                      sA + static_cast<ptrdiff_t>(wm) * 16 * kSaLd + static_cast<ptrdiff_t>(p) * IK,
                                      kSaLd);
                mx::joint_matrix_load(
                    sg, a1, sA + (static_cast<ptrdiff_t>(wm) * 16 + 8) * kSaLd + static_cast<ptrdiff_t>(p) * IK, kSaLd);
                mx::joint_matrix_mad(sg, ci00, a0, b0, ci00);
                mx::joint_matrix_mad(sg, ci01, a0, b1, ci01);
                mx::joint_matrix_mad(sg, ci10, a1, b0, ci10);
                mx::joint_matrix_mad(sg, ci11, a1, b1, ci11);
            }

            if ((step & flush_mask) == flush_mask) {
                const uint32_t kb = step >> 1;
                const float ws0 = (r0 < a.c.N)
                                      ? (g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r0) * nkb256 + (kb >> 1)])
                                              : eval_fold_scale_dyn(a.c, r0, kb))
                                      : 0.0f;
                const float ws1 = (r1 < a.c.N)
                                      ? (g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r1) * nkb256 + (kb >> 1)])
                                              : eval_fold_scale_dyn(a.c, r1, kb))
                                      : 0.0f;
                const float* as0 = s_xs + static_cast<ptrdiff_t>(wm) * 16;
                const float* as1 = as0 + IM;
                int idx = 0;
                mx::joint_matrix_apply(sg, ci00, [&](int32_t& v) {
                    acc[0][0][idx] = sycl::fma(static_cast<float>(v), ws0 * as0[idx], acc[0][0][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci01, [&](int32_t& v) {
                    acc[0][1][idx] = sycl::fma(static_cast<float>(v), ws1 * as0[idx], acc[0][1][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci10, [&](int32_t& v) {
                    acc[1][0][idx] = sycl::fma(static_cast<float>(v), ws0 * as1[idx], acc[1][0][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci11, [&](int32_t& v) {
                    acc[1][1][idx] = sycl::fma(static_cast<float>(v), ws1 * as1[idx], acc[1][1][idx]);
                    ++idx;
                });
                if (has_next) {
                    mx::joint_matrix_fill(sg, ci00, 0);
                    mx::joint_matrix_fill(sg, ci01, 0);
                    mx::joint_matrix_fill(sg, ci10, 0);
                    mx::joint_matrix_fill(sg, ci11, 0);
                }
            }

            if (has_next) {
                store_step_slm(nxt, av, bv0, bv1);
                if ((step & flush_mask) == flush_mask && lid < BM) {
                    const int t_xs = t_base + lid;
                    s_xs[lid] = (t_xs < a.M) ? eval_act_scale(a, t_xs, (step + 1u) >> 1) : 0.0f;
                }
                sycl::group_barrier(grp);
            }
        }

        const float rsc0 = (g256 && r0 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r0]) : 1.0f;
        const float rsc1 = (g256 && r1 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r1]) : 1.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < IM; ++i) {
                const int tok = t_base + wm * 16 + mt * IM + i;
                store_out(a, tok, r0, acc[mt][0][i] * rsc0);
                store_out(a, tok, r1, acc[mt][1][i] * rsc1);
            }
        }
#else
        (void) it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                  syclex::sub_group_size<STRATA_SUB_GROUP(JN)>};
    }
};

/// Fused in-register dequant + Intel Xe2 XMX16 tiled INT8 GEMM (BM=64, BN=128, BK=128, 16 SGs = 256 threads,
/// 256 GRF, ~25.5 KiB SLM, zero VRAM weight scratch). Each pair of SGs (32 threads) decodes one 16x128 trellis unit
/// (1 virtual lane per thread) directly into bank-padded VNNI SLM while prefetching the next K-block's compressed unit.
template<int B, bool Paired = false>
struct IqrXmx16FusedGemmKernel {
    [[maybe_unused]] static constexpr int IM = 8;
    [[maybe_unused]] static constexpr int JN = 16;
    [[maybe_unused]] static constexpr int IK = 32;
    static constexpr int BM = 64;
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = kBlockK;                     // 128
    [[maybe_unused]] static constexpr int kSaLd = BK + 16;                  // 144 B (16B aligned, bank-padded)
    [[maybe_unused]] static constexpr int kSbLd = BN + 4;                   // 132 dwords = 528 B (16B aligned)
    static constexpr int kLanes = 256;                                      // 16 SGs: 4 M-SGs x 4 N-SGs
    [[maybe_unused]] static constexpr int kSaBytes = BM * kSaLd;            // 9216 B
    [[maybe_unused]] static constexpr int kSbBytes = (BK / 4) * kSbLd * 4;  // 16896 B (VNNI packed)
    static constexpr int kLocal = kSaBytes + kSbBytes;                      // 26112 B
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_INTEL
        MmaArgs a = a_in;
        const int8_t* dummy_w8 = nullptr;
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wm = sgid >> 2;  // 0..3 (16 tokens each)
        const int wn = sgid & 3;   // 0..3 (32 rows each)

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, dummy_w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + lane);
        const uint32_t r1 = r0 + 16u;

        // Cooperative weight decode: 16 SGs = 8 pairs -> 8 units of 16x128, 1 virtual lane per thread.
        const int u = sgid >> 1;
        const uint32_t vl = static_cast<uint32_t>(((sgid & 1) << 4) | lane);
        const uint32_t rt_u = static_cast<uint32_t>(tn * 8 + u);
        const bool u_live = (rt_u * 16u < a.c.N);

        const auto base = a.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto sA = local_as<int8_t>(base);
        auto sB_i8 = local_as<int8_t>(base + kSaBytes);
        auto* sB_u32 = reinterpret_cast<uint32_t*>(sB_i8.get());

        float acc[2][2][IM] = {};
        const int ld_r0 = lid >> 3;       // 0..31
        const int ld_r1 = ld_r0 + 32;     // 32..63
        const int ld_c16 = lid & 7;       // 0..7
        const int tok_ld0 = t_base + ld_r0;
        const int tok_ld1 = t_base + ld_r1;

        const uint32_t st_mask = (1u << a.c.state_bits) - 1u;
        const uint32_t a24 = a.c.mad_a24;
        const uint32_t mb = a.c.mad_b;
        const bool row_only_scale =
            (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && a.c.scale2 == nullptr);

        RawUnit<B, true> cur_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt_u, 0u, vl, u_live);
        RawUnit<B, true> nxt_r{};

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            if (kb + 1u < a.c.nkb) {
                nxt_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt_u, kb + 1u, vl, u_live);
            }

            // Cooperative load of sA (2 u32x4 per thread = 64 x 128 B)
            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
            const u32x4 av0 =
                (tok_ld0 < a.M)
                    ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok_ld0) * static_cast<size_t>(a.c.K) + k0)
                    : u32x4{0u, 0u, 0u, 0u};
            const u32x4 av1 =
                (tok_ld1 < a.M)
                    ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok_ld1) * static_cast<size_t>(a.c.K) + k0)
                    : u32x4{0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(ld_r0 * kSaLd + ld_c16 * 16)) = av0;
            *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(ld_r1 * kSaLd + ld_c16 * 16)) = av1;

            // In-register trellis decode directly to VNNI SLM (zero global weight scratch)
            if (u_live) {
                uint32_t cw[4][RawUnit<B, true>::NW];
                uint32_t mw[4][RawUnit<B, true>::NW];
                build_trellis_columns<B>(cur_r, cw);
                build_trellis_mids<B>(cw, mw);
                dispatch_mad24(a24, [&](auto m24_tag) {
                    constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        sB_u32[static_cast<size_t>(vl) * kSbLd + static_cast<size_t>(u * 16 + (15 - q))] =
                            pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                });
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    sB_u32[static_cast<size_t>(vl) * kSbLd + static_cast<size_t>(u * 16 + q)] = 0u;
                }
            }
            cur_r = nxt_r;
            sycl::group_barrier(grp);

            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> ci00, ci01, ci10, ci11;
            mx::joint_matrix_fill(sg, ci00, 0);
            mx::joint_matrix_fill(sg, ci01, 0);
            mx::joint_matrix_fill(sg, ci10, 0);
            mx::joint_matrix_fill(sg, ci11, 0);

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, JN, mx::layout::ext_intel_packed> b0, b1;
                mx::joint_matrix_load(
                    sg, b0, sB_i8 + (static_cast<ptrdiff_t>(p) * 8 * kSbLd + static_cast<ptrdiff_t>(wn) * 32) * 4,
                    size_t{kSbLd} * 4u);
                mx::joint_matrix_load(
                    sg, b1, sB_i8 + (static_cast<ptrdiff_t>(p) * 8 * kSbLd + static_cast<ptrdiff_t>(wn) * 32 + 16) * 4,
                    size_t{kSbLd} * 4u);
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> a0, a1;
                mx::joint_matrix_load(sg, a0,
                                      sA + static_cast<ptrdiff_t>(wm) * 16 * kSaLd + static_cast<ptrdiff_t>(p) * IK,
                                      kSaLd);
                mx::joint_matrix_load(
                    sg, a1, sA + (static_cast<ptrdiff_t>(wm) * 16 + 8) * kSaLd + static_cast<ptrdiff_t>(p) * IK, kSaLd);
                mx::joint_matrix_mad(sg, ci00, a0, b0, ci00);
                mx::joint_matrix_mad(sg, ci01, a0, b1, ci01);
                mx::joint_matrix_mad(sg, ci10, a1, b0, ci10);
                mx::joint_matrix_mad(sg, ci11, a1, b1, ci11);
            }

            float as0[IM], as1[IM];
#pragma unroll
            for (int i = 0; i < IM; ++i) {
                const int t0 = t_base + wm * 16 + i;
                const int t1 = t0 + IM;
                as0[i] = (t0 < a.M) ? eval_act_scale(a, t0, kb) : 0.0f;
                as1[i] = (t1 < a.M) ? eval_act_scale(a, t1, kb) : 0.0f;
            }
            if (row_only_scale) {
                int idx = 0;
                mx::joint_matrix_apply(sg, ci00, [&](int32_t& v) {
                    acc[0][0][idx] = sycl::fma(static_cast<float>(v), as0[idx], acc[0][0][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci01, [&](int32_t& v) {
                    acc[0][1][idx] = sycl::fma(static_cast<float>(v), as0[idx], acc[0][1][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci10, [&](int32_t& v) {
                    acc[1][0][idx] = sycl::fma(static_cast<float>(v), as1[idx], acc[1][0][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci11, [&](int32_t& v) {
                    acc[1][1][idx] = sycl::fma(static_cast<float>(v), as1[idx], acc[1][1][idx]);
                    ++idx;
                });
            } else {
                const float ws0 = (r0 < a.c.N) ? eval_fold_scale_dyn(a.c, r0, kb) : 0.0f;
                const float ws1 = (r1 < a.c.N) ? eval_fold_scale_dyn(a.c, r1, kb) : 0.0f;
                int idx = 0;
                mx::joint_matrix_apply(sg, ci00, [&](int32_t& v) {
                    acc[0][0][idx] = sycl::fma(static_cast<float>(v), ws0 * as0[idx], acc[0][0][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci01, [&](int32_t& v) {
                    acc[0][1][idx] = sycl::fma(static_cast<float>(v), ws1 * as0[idx], acc[0][1][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci10, [&](int32_t& v) {
                    acc[1][0][idx] = sycl::fma(static_cast<float>(v), ws0 * as1[idx], acc[1][0][idx]);
                    ++idx;
                });
                idx = 0;
                mx::joint_matrix_apply(sg, ci11, [&](int32_t& v) {
                    acc[1][1][idx] = sycl::fma(static_cast<float>(v), ws1 * as1[idx], acc[1][1][idx]);
                    ++idx;
                });
            }
            sycl::group_barrier(grp);
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < IM; ++i) {
                const int tok = t_base + wm * 16 + mt * IM + i;
                store_out(a, tok, r0, acc[mt][0][i]);
                store_out(a, tok, r1, acc[mt][1][i]);
            }
        }
#else
        (void) it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                  syclex::sub_group_size<STRATA_SUB_GROUP(JN)>};
    }
};

template<int B> using Xmx16Fused64 = IqrXmx16FusedGemmKernel<B, false>;
template<int B> using Xmx16Fused64Pair = IqrXmx16FusedGemmKernel<B, true>;
template<int B> using Xmx16Small8 = IqrXmx16SmallKernel<B, false, false>;
template<int B> using Xmx16Small8G256 = IqrXmx16SmallKernel<B, false, false, false, false, 4, true>;
template<int B> using Xmx16Small8Kw8 = IqrXmx16SmallKernel<B, false, false, false, false, 8>;
template<int B> using Xmx16Small8Kw8G256 = IqrXmx16SmallKernel<B, false, false, false, false, 8, true>;
template<int B> using Xmx16Small16 = IqrXmx16SmallKernel<B, true, false>;
template<int B> using Xmx16Small8Pair = IqrXmx16SmallKernel<B, false, false, false, true>;
template<int B> using Xmx16Small8Kw8Pair = IqrXmx16SmallKernel<B, false, false, false, true, 8>;
template<int B> using Xmx16Small8Kw8G256Pair = IqrXmx16SmallKernel<B, false, false, false, true, 8, true>;
template<int B> using Xmx16Small16Pair = IqrXmx16SmallKernel<B, true, false, false, true>;
template<int B> using Xmx16Small8Vh = IqrXmx16SmallKernel<B, false, true>;
template<int B> using Xmx16Small16Vh = IqrXmx16SmallKernel<B, true, true>;
template<int B> using Xmx16Small8Global = IqrXmx16SmallKernel<B, false, false, true>;
template<int B> using Xmx16Small8G256Global = IqrXmx16SmallKernel<B, false, false, true, false, 4, true>;
template<int B> using Xmx16Small8Kw8Global = IqrXmx16SmallKernel<B, false, false, true, false, 8>;
template<int B> using Xmx16Small8Kw8G256Global = IqrXmx16SmallKernel<B, false, false, true, false, 8, true>;
template<int B> using Xmx16Small16Global = IqrXmx16SmallKernel<B, true, false, true>;
template<int B> using Xmx16Small8GlobalPair = IqrXmx16SmallKernel<B, false, false, true, true>;
template<int B> using Xmx16Small8Kw8GlobalPair = IqrXmx16SmallKernel<B, false, false, true, true, 8>;
template<int B> using Xmx16Small8Kw8G256GlobalPair = IqrXmx16SmallKernel<B, false, false, true, true, 8, true>;
template<int B> using Xmx16Small16GlobalPair = IqrXmx16SmallKernel<B, true, false, true, true>;
template<int B> using Xmx16Small8VhGlobal = IqrXmx16SmallKernel<B, false, true, true>;
template<int B> using Xmx16Small16VhGlobal = IqrXmx16SmallKernel<B, true, true, true>;
template<int B> using Xmx16Pref32 = IqrXmxPrefillKernel<16, B, 32, false>;
template<int B> using Xmx16Pref16Vh = IqrXmxPrefillKernel<16, B, 16, true>;
template<int B> using Xmx8Pref32 = IqrXmxPrefillKernel<8, B, 32, false>;
template<int B> using Xmx8Small16Pair = IqrXmxPrefillKernel<8, B, 16, false, true>;
template<int B> using Xmx8Pref16Vh = IqrXmxPrefillKernel<8, B, 16, true>;

// ---- 1b. Intel Xe2 ESIMD XMX dpas8 Tile-Packed SLM Dense IQR GEMM (BM=64/128, BN=128, BK=128) ----
// 1 WG = 16 ESIMD HW threads (4 M-threads x 4 N-threads), 256 GRF, 24 / 32 KiB SLM (B=2..7) or 8 / 16 KiB SLM (B=8).
// Mirrors IqrMoeXmx128EsimdKernel: TrellisMad (B=2..7) decodes with 4-way ILP dp4a and scatters into contiguous 512 B
// sB tiles; SignedI8 (B=8, or 2-stage dequantized w8) bypasses sB via hardware-transposed lsc_load_2d and shares B loads
// across both 64-row passes at BM=128 (0 B GRF spill across all B=2..8, BM=64/128, single & paired).

struct EsimdMmaArgs {
    DevCtx c;
    const int8_t* w8 = nullptr;
    const int8_t* xq = nullptr;
    const float* xs = nullptr;
    float* y_f32 = nullptr;
    uint16_t* y_bf16 = nullptr;
    uint16_t* y_f16 = nullptr;
    int64_t ldy = 0;
    int M = 0;
    bool add = false;
};

#if IQR_MMA_ESIMD_BODY
namespace mma_esimd {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace exp = sycl::ext::intel::experimental::esimd;

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 16> dpas1(const simd<int, 16>& acc, const simd<int, 128>& b,
                                                                const simd<int, 8>& a) {
    return xmx::dpas<8, 1, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 32> dpas2(const simd<int, 32>& acc, const simd<int, 128>& b,
                                                                const simd<int, 16>& a) {
    return xmx::dpas<8, 2, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas8(const simd<int, 128>& acc, const simd<int, 128>& b,
                                                                 const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 16> bf16_from_f32_16(simd<float, 16> f) {
    simd<uint32_t, 16> i = f.template bit_cast_view<uint32_t>();
    const simd_mask<16> is_nan = (i & 0x7FFFFFFFu) > 0x7F800000u;
    simd<uint32_t, 16> r = (i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u;
    r.merge((i >> 16u) | 64u, is_nan);
    return simd<uint16_t, 16>(r);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 16> hf_sat_bits_16(simd<float, 16> f) {
    simd<uint32_t, 16> bits = f.template bit_cast_view<uint32_t>();
    const simd_mask<16> is_nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
    simd<float, 16> c = f;
    c.merge(simd<float, 16>(65504.0f), (!is_nan) & (c > 65504.0f));
    c.merge(simd<float, 16>(-65504.0f), (!is_nan) & (c < -65504.0f));
    simd<sycl::half, 16> h = c;
    return h.template bit_cast_view<uint16_t>();
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline uint16_t bf16_from_f32_s(float f) {
    const uint32_t i = sycl::bit_cast<uint32_t>(f);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16u) | 64u);
    return static_cast<uint16_t>((i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float f32_from_bf16_s(uint16_t h) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16u);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float f32_from_e4m3_s(uint8_t u) {
    const uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24u;
    const uint32_t exp_v = (u >> 3u) & 0x0Fu;
    const uint32_t man = u & 0x07u;
    uint32_t out = 0u;
    if (exp_v == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            uint32_t m = man;
            int e = -6;
            while ((m & 0x08u) == 0u) {
                m <<= 1u;
                --e;
            }
            out = sign | (static_cast<uint32_t>(e + 127) << 23u) | ((m & 0x07u) << 20u);
        }
    } else if (exp_v == 15u && man == 7u) {
        out = sign | 0x7FC00000u;
    } else {
        out = sign | ((exp_v - 7u + 127u) << 23u) | (man << 20u);
    }
    return sycl::bit_cast<float>(out);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float eval_fold_scale_s(const DevCtx& c, uint32_t r, uint32_t kb) {
    switch (static_cast<ScaleKind>(c.scale_kind)) {
        case ScaleKind::RowF32:
            return c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
        case ScaleKind::Bf16Group128: {
            const size_t idx =
                (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                    ? (static_cast<size_t>(r) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb))
                    : ((static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                       static_cast<size_t>(r & 15u));
            return f32_from_bf16_s(static_cast<const uint16_t*>(c.scale)[idx]);
        }
        case ScaleKind::E4m3Group128TensorF32:
        case ScaleKind::E4m3Group128RowF32: {
            const size_t idx =
                (static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                static_cast<size_t>(r & 15u);
            const uint8_t e = static_cast<const uint8_t*>(c.scale)[idx];
            const float s2 = static_cast<const float*>(
                c.scale2)[c.scale_kind == static_cast<uint32_t>(ScaleKind::E4m3Group128RowF32) ? r : 0u];
            return f32_from_bf16_s(bf16_from_f32_s(s2 * f32_from_e4m3_s(e)));
        }
        default: {
            const uint32_t nkb256 = c.nkb >> 1;
            const uint8_t s1 =
                static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(nkb256) + (kb >> 1)];
            const float s2 = f32_from_bf16_s(static_cast<const uint16_t*>(c.scale2)[r]);
            return static_cast<float>(s1) * s2;
        }
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 16> eval_fold_scale_vec16(const DevCtx& c, uint32_t col0,
                                                                                  uint32_t kb, bool g256) {
    if (col0 >= c.N) return simd<float, 16>(0.0f);
    if (g256) {
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);
        const uint32_t g = kb >> 1;
        const simd<uint32_t, 16> lane(0u, 1u);
        const simd<uint32_t, 16> rows = simd<uint32_t, 16>(col0) + lane;
        const simd_mask<16> ok = rows < c.N;
        const simd<uint32_t, 16> off = rows * nkb256 + g;
        const simd<uint8_t, 16> sv = gather<uint8_t, 16>(s1_u8, off, ok, simd<uint8_t, 16>(0u));
        return simd<float, 16>(sv);
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) {
        if (c.kind != static_cast<uint32_t>(Kind::SignedI8) && col0 + 16u <= c.N) {
            const size_t base =
                (static_cast<size_t>(col0 >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u;
            const simd<uint32_t, 8> p = block_load<uint32_t, 8>(
                reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(c.scale) + base),
                properties{alignment<16>});
            simd<uint32_t, 16> u;
            u.template select<8, 2>(0) = p << 16u;
            u.template select<8, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            const simd<uint32_t, 16> lane(0u, 1u);
            const simd<uint32_t, 16> rows = simd<uint32_t, 16>(col0) + lane;
            const simd_mask<16> ok = rows < c.N;
            const simd<uint32_t, 16> off = (rows * c.nkb + kb) * 2u;
            const simd<uint16_t, 16> h =
                gather<uint16_t, 16>(static_cast<const uint16_t*>(c.scale), off, ok, simd<uint16_t, 16>(0u));
            simd<uint32_t, 16> u = simd<uint32_t, 16>(h) << 16u;
            return u.template bit_cast_view<float>();
        }
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const float cf = c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
        simd<float, 16> out = cf;
        if (col0 + 16u > c.N) {
            const simd<uint32_t, 16> lane(0u, 1u);
            out.merge(simd<float, 16>(0.0f), (simd<uint32_t, 16>(col0) + lane) >= c.N);
        }
        return out;
    }
    simd<float, 16> out = 0.0f;
#pragma nounroll
    for (int l = 0; l < 16; ++l) {
        const uint32_t r = col0 + static_cast<uint32_t>(l);
        if (r < c.N) out[l] = eval_fold_scale_s(c, r, kb);
    }
    return out;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 16> eval_row_scale_vec16(const DevCtx& c, uint32_t col0,
                                                                                 bool g256) {
    if (col0 >= c.N) return simd<float, 16>(0.0f);
    if (g256) {
        const auto* s2 = static_cast<const uint16_t*>(c.scale2);
        if (col0 + 16u <= c.N) {
            const simd<uint32_t, 8> p =
                block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(s2 + col0), properties{alignment<16>});
            simd<uint32_t, 16> u;
            u.template select<8, 2>(0) = p << 16u;
            u.template select<8, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        simd<float, 16> out = 0.0f;
#pragma nounroll
        for (int l = 0; l < 16; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = f32_from_bf16_s(s2[r]);
        }
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const auto* s = static_cast<const float*>(c.scale);
        if (col0 + 16u <= c.N) return block_load<float, 16>(s + col0, properties{alignment<16>});
        simd<float, 16> out = 0.0f;
#pragma nounroll
        for (int l = 0; l < 16; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = s[r];
        }
        return out;
    }
    return simd<float, 16>(1.0f);
}

template<int B>
struct RawUnitVec16 {
    static constexpr int ND = 2 * B;
    static constexpr int CB = 16 * B;
    static constexpr int NW = (15 * B + 16 + 31) / 32;
    simd<uint32_t, 16> d[ND];
    simd<uint32_t, 16> p[4];
};

template<int B>
struct RawUnitNoP {
    static constexpr int kN4 = B / 2;
    static constexpr int kOdd = B & 1;
    simd<uint32_t, 64> g4[kN4];
    simd<uint32_t, 32> g2[1];
};

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_unit_nop(const uint32_t* w_u32, uint32_t nkb, uint32_t rt, uint32_t kb,
                                               uint32_t vl0, RawUnitNoP<B>& out) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kN4 = B / 2;
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        out.g4[g] = block_load<uint32_t, 64>(unit + static_cast<size_t>(g) * 128u + static_cast<size_t>(vl0) * 4u);
    }
    if constexpr ((B & 1) != 0) {
        out.g2[0] = block_load<uint32_t, 32>(unit + static_cast<size_t>(kN4) * 128u + static_cast<size_t>(vl0) * 2u);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void extract_p_from_nop(RawUnitNoP<B>& raw, simd<uint32_t, 16> (&p)[4]) {
    if constexpr (B == 2) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(1);
        p[2] = raw.g4[0].template select<16, 4>(2);
        p[3] = raw.g4[0].template select<16, 4>(3);
    } else if constexpr (B == 3) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(1);
        p[2] = raw.g4[0].template select<16, 4>(3);
        p[3] = raw.g2[0].template select<16, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(2);
        p[2] = raw.g4[1].template select<16, 4>(0);
        p[3] = raw.g4[1].template select<16, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(2);
        p[2] = raw.g4[1].template select<16, 4>(1);
        p[3] = raw.g4[1].template select<16, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(3);
        p[2] = raw.g4[1].template select<16, 4>(2);
        p[3] = raw.g4[2].template select<16, 4>(1);
    } else {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(3);
        p[2] = raw.g4[1].template select<16, 4>(3);
        p[3] = raw.g4[2].template select<16, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_p_only(const uint32_t* w_u32, uint32_t nkb, uint32_t rp, uint32_t kb,
                                             uint32_t vl0, simd<uint32_t, 16> (&p)[4]) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kP4 = (B <= 3) ? 1 : ((B <= 5) ? 2 : 3);
    const uint32_t* up =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
    simd<uint32_t, 64> p4[kP4];
#pragma unroll
    for (int i = 0; i < kP4; ++i) {
        p4[i] = block_load<uint32_t, 64>(up + static_cast<size_t>(i) * 128u + static_cast<size_t>(vl0) * 4u);
    }
    if constexpr (B == 2) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(1);
        p[2] = p4[0].template select<16, 4>(2);
        p[3] = p4[0].template select<16, 4>(3);
    } else if constexpr (B == 3) {
        simd<uint32_t, 32> p2 = block_load<uint32_t, 32>(up + 128u + static_cast<size_t>(vl0) * 2u);
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(1);
        p[2] = p4[0].template select<16, 4>(3);
        p[3] = p2.template select<16, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(2);
        p[2] = p4[1].template select<16, 4>(0);
        p[3] = p4[1].template select<16, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(2);
        p[2] = p4[1].template select<16, 4>(1);
        p[3] = p4[1].template select<16, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(3);
        p[2] = p4[1].template select<16, 4>(2);
        p[3] = p4[2].template select<16, 4>(1);
    } else {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(3);
        p[2] = p4[1].template select<16, 4>(3);
        p[3] = p4[2].template select<16, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void publish_p_to_slm(RawUnitNoP<B>& raw, uint32_t sp_my) {
    simd<uint32_t, 16> np[4];
    extract_p_from_nop<B>(raw, np);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        slm_block_store<uint32_t, 16>(sp_my + static_cast<uint32_t>(e) * 64u, np[e]);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline RawUnitVec16<B> unpack_unit_nop(RawUnitNoP<B>& raw, bool p_from_slm, bool p_ext,
                                                           uint32_t sp_src, const simd<uint32_t, 16> (&ext_p)[4]) {
    RawUnitVec16<B> r{};
    constexpr int kN4 = B / 2;
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        r.d[4 * g + 0] = raw.g4[g].template select<16, 4>(0);
        r.d[4 * g + 1] = raw.g4[g].template select<16, 4>(1);
        r.d[4 * g + 2] = raw.g4[g].template select<16, 4>(2);
        r.d[4 * g + 3] = raw.g4[g].template select<16, 4>(3);
    }
    if constexpr ((B & 1) != 0) {
        r.d[4 * kN4 + 0] = raw.g2[0].template select<16, 2>(0);
        r.d[4 * kN4 + 1] = raw.g2[0].template select<16, 2>(1);
    }
    if (p_from_slm) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            r.p[e] = slm_block_load<uint32_t, 16>(sp_src + static_cast<uint32_t>(e) * 64u);
        }
    } else if (p_ext) {
#pragma unroll
        for (int e = 0; e < 4; ++e) r.p[e] = ext_p[e];
    } else {
        r.p[0] = r.d[0];
        r.p[1] = r.d[(16 * B) >> 5];
        r.p[2] = r.d[(32 * B) >> 5];
        r.p[3] = r.d[(48 * B) >> 5];
    }
    return r;
}

template<int ND, int BitOff, int Width>
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> extract_bits_vec16(const simd<uint32_t, 16> (&d)[ND]) {
    constexpr int q = BitOff >> 5;
    constexpr int s = BitOff & 31;
    constexpr uint32_t mask = (Width == 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(Width)) - 1u);
    if constexpr (s + Width <= 32) {
        if constexpr (s == 0) return d[q] & mask;
        else return (d[q] >> static_cast<uint32_t>(s)) & mask;
    } else {
        const simd<uint32_t, 16> lo = d[q] >> static_cast<uint32_t>(s);
        if constexpr (q + 1 < ND) {
            return (lo | (d[q + 1] << static_cast<uint32_t>(32 - s))) & mask;
        } else {
            return lo & mask;
        }
    }
}

template<int... Is, class Fn>
SYCL_ESIMD_FUNCTION inline void unroll_seq(std::integer_sequence<int, Is...>, Fn&& fn) {
    (fn(std::integral_constant<int, Is>{}), ...);
}

template<int N, class Fn>
SYCL_ESIMD_FUNCTION inline void unroll_n(Fn&& fn) {
    unroll_seq(std::make_integer_sequence<int, N>{}, fn);
}

template<int B, int E, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_col_e(const RawUnitVec16<B>& r, uint32_t st_mask, uint32_t a24,
                                                     uint32_t mb, simd<uint32_t, 128>& w_lo,
                                                     simd<uint32_t, 128>& w_hi) {
    constexpr int CB = 16 * B;
    constexpr int ND = 2 * B;
    constexpr int NW = RawUnitVec16<B>::NW;
    constexpr int pbit = (E * CB) & 31;
    constexpr int oe = E * CB + CB;

    simd<uint32_t, 16> cw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        constexpr int a = E * CB + 32 * i;
        constexpr int q = a >> 5;
        constexpr int s = a & 31;
        if constexpr (a + 32 <= oe) {
            if constexpr (s == 0) cw[i] = r.d[q];
            else cw[i] = (r.d[q] >> static_cast<uint32_t>(s)) | (r.d[q + 1] << static_cast<uint32_t>(32 - s));
        } else if constexpr (a >= oe) {
            constexpr int sh = pbit + (a - oe);
            if constexpr (sh < 32) {
                if constexpr (sh == 0) cw[i] = r.p[E];
                else cw[i] = r.p[E] >> static_cast<uint32_t>(sh);
            } else {
                cw[i] = 0u;
            }
        } else {
            constexpr int n0 = oe - a;
            const simd<uint32_t, 16> lo = extract_bits_vec16<ND, a, n0>(r.d);
            const simd<uint32_t, 16> hi = (pbit == 0) ? r.p[E] : (r.p[E] >> static_cast<uint32_t>(pbit));
            cw[i] = lo | (hi << static_cast<uint32_t>(n0));
        }
    });
    simd<uint32_t, 16> mw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        if constexpr (i + 1 < NW) mw[i] = (cw[i] >> 16u) | (cw[i + 1] << 16u);
        else mw[i] = 0u;
    });

    unroll_n<4>([&](auto qb_tag) SYCL_ESIMD_FUNCTION {
        constexpr int q0 = decltype(qb_tag)::value * 4;
        simd<uint32_t, 16> st[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            constexpr int o = q * B;
            constexpr int wi = o >> 5;
            constexpr int ws = o & 31;
            simd<uint32_t, 16> raw_st;
            if constexpr (ws + 16 <= 32) {
                raw_st = (ws == 0 ? cw[wi] : (cw[wi] >> static_cast<uint32_t>(ws)));
            } else {
                raw_st = (ws == 16 ? mw[wi] : (mw[wi] >> static_cast<uint32_t>(ws - 16)));
            }
            if constexpr (SB16) st[j] = raw_st & 0xFFFFu;
            else st[j] = raw_st & st_mask;
        });
        simd<uint32_t, 16> h[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            h[j] = (st[j] * a24 + mb) & 0x3F3F3F3Fu;
        });
        const simd<int32_t, 16> c_m126(-126);
        const simd<int32_t, 16> c_ones(0x01010101);
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            const simd<int32_t, 16> hi32 = h[j].template bit_cast_view<int32_t>();
            const simd<int32_t, 16> v = dp4a<int32_t>(c_m126, hi32, c_ones);
            constexpr int n_loc = 15 - q;
            if constexpr (n_loc < 8) {
                w_lo.template bit_cast_view<int8_t>().template select<16, 4>(n_loc * 64 + E) = simd<int8_t, 16>(v);
            } else {
                w_hi.template bit_cast_view<int8_t>().template select<16, 4>((n_loc - 8) * 64 + E) = simd<int8_t, 16>(v);
            }
        });
    });
}

template<int B, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_vec_to_sb(const RawUnitVec16<B>& r, uint32_t st_mask, uint32_t a24,
                                                         uint32_t mb, uint32_t sb_p0_off) {
    simd<uint32_t, 128> w_lo;
    simd<uint32_t, 128> w_hi;
    decode_trellis_col_e<B, 0, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e<B, 1, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e<B, 2, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e<B, 3, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    const simd<uint32_t, 16> lane(0u, 1u);
    const simd<uint32_t, 16> off0 = simd<uint32_t, 16>(sb_p0_off) + lane * 64u;
    exp::lsc_slm_scatter<uint32_t, 8>(off0, w_lo);
    exp::lsc_slm_scatter<uint32_t, 8>(off0 + 32u, w_hi);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row16_mma(float* y_f32, uint16_t* y_bf16, uint16_t* y_f16,
                                                                 int64_t ldy, uint32_t row, uint32_t col0, uint32_t N,
                                                                 bool aligned_y, bool add, const simd<float, 16>& v) {
    if (col0 >= N) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
    if (y_f16 != nullptr) {
        simd<uint16_t, 16> h = hf_sat_bits_16(v);
        if (aligned_y && col0 + 16u <= N) {
            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_f16 + off),
                                     h.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            const uint32_t lim = (col0 + 16u <= N) ? 16u : (N - col0);
#pragma nounroll
            for (uint32_t l = 0u; l < lim; ++l) y_f16[off + l] = h[static_cast<int>(l)];
        }
    } else if (y_bf16 != nullptr) {
        simd<uint16_t, 16> h = bf16_from_f32_16(v);
        if (aligned_y && col0 + 16u <= N) {
            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                     h.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            const uint32_t lim = (col0 + 16u <= N) ? 16u : (N - col0);
#pragma nounroll
            for (uint32_t l = 0u; l < lim; ++l) y_bf16[off + l] = h[static_cast<int>(l)];
        }
    } else if (add) {
        if (aligned_y && col0 + 16u <= N) {
            const simd<float, 16> prev = block_load<float, 16>(y_f32 + off, properties{alignment<16>});
            block_store<float, 16>(y_f32 + off, prev + v, properties{alignment<16>});
        } else {
            const uint32_t lim = (col0 + 16u <= N) ? 16u : (N - col0);
#pragma nounroll
            for (uint32_t l = 0u; l < lim; ++l) y_f32[off + l] += v[static_cast<int>(l)];
        }
    } else {
        if (aligned_y && col0 + 16u <= N) {
            block_store<float, 16>(y_f32 + off, v, properties{alignment<16>});
        } else {
            const uint32_t lim = (col0 + 16u <= N) ? 16u : (N - col0);
#pragma nounroll
            for (uint32_t l = 0u; l < lim; ++l) y_f32[off + l] = v[static_cast<int>(l)];
        }
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row32_pair_mma(float* y_f32, uint16_t* y_bf16, uint16_t* y_f16,
                                                                      int64_t ldy, uint32_t row, uint32_t col0,
                                                                      uint32_t N, bool aligned_y, bool add,
                                                                      const simd<float, 16>& v0,
                                                                      const simd<float, 16>& v1) {
    if (aligned_y && col0 + 32u <= N && (y_f16 != nullptr || y_bf16 != nullptr)) {
        simd<uint16_t, 32> h32;
        if (y_f16 != nullptr) {
            h32.template select<16, 1>(0) = hf_sat_bits_16(v0);
            h32.template select<16, 1>(16) = hf_sat_bits_16(v1);
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(y_f16 + off),
                                      h32.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            h32.template select<16, 1>(0) = bf16_from_f32_16(v0);
            h32.template select<16, 1>(16) = bf16_from_f32_16(v1);
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                      h32.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        }
        return;
    }
    store_row16_mma(y_f32, y_bf16, y_f16, ldy, row, col0, N, aligned_y, add, v0);
    store_row16_mma(y_f32, y_bf16, y_f16, ldy, row, col0 + 16u, N, aligned_y, add, v1);
}

// ---- Xe1 (SIMD8 XMX, 128-GRF, 1D LSC only) ESIMD helpers ----

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 64> dpas8_xe1(const simd<int, 64>& acc, const simd<int, 64>& b,
                                                                    const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 8> bf16_from_f32_8(simd<float, 8> f) {
    simd<uint32_t, 8> i = f.template bit_cast_view<uint32_t>();
    const simd_mask<8> is_nan = (i & 0x7FFFFFFFu) > 0x7F800000u;
    simd<uint32_t, 8> r = (i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u;
    r.merge((i >> 16u) | 64u, is_nan);
    return simd<uint16_t, 8>(r);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 8> hf_sat_bits_8(simd<float, 8> f) {
    simd<uint32_t, 8> bits = f.template bit_cast_view<uint32_t>();
    const simd_mask<8> is_nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
    simd<float, 8> c = f;
    c.merge(simd<float, 8>(65504.0f), (!is_nan) & (c > 65504.0f));
    c.merge(simd<float, 8>(-65504.0f), (!is_nan) & (c < -65504.0f));
    simd<sycl::half, 8> h = c;
    return h.template bit_cast_view<uint16_t>();
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 8> eval_fold_scale_vec8(const DevCtx& c, uint32_t col0,
                                                                                uint32_t kb, bool g256) {
    if (col0 >= c.N) return simd<float, 8>(0.0f);
    if (g256) {
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);
        const uint32_t g = kb >> 1;
        uint8_t raw[8] = {};
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) raw[l] = s1_u8[static_cast<size_t>(r) * static_cast<size_t>(nkb256) + g];
        }
        simd<float, 8> out;
#pragma unroll
        for (int l = 0; l < 8; ++l) out[l] = static_cast<float>(raw[l]);
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) {
        if (c.kind != static_cast<uint32_t>(Kind::SignedI8) && col0 + 8u <= c.N && ((col0 & 7u) == 0u)) {
            const size_t base =
                (static_cast<size_t>(col0 >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                static_cast<size_t>(col0 & 8u);
            const simd<uint32_t, 4> p = block_load<uint32_t, 4>(
                reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(c.scale) + base),
                properties{alignment<16>});
            simd<uint32_t, 8> u;
            u.template select<4, 2>(0) = p << 16u;
            u.template select<4, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        const auto* s16 = static_cast<const uint16_t*>(c.scale);
        uint16_t raw[8] = {};
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) {
                const size_t idx =
                    (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                        ? (static_cast<size_t>(r) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb))
                        : ((static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                           static_cast<size_t>(r & 15u));
                raw[l] = s16[idx];
            }
        }
        simd<float, 8> out;
#pragma unroll
        for (int l = 0; l < 8; ++l) out[l] = f32_from_bf16_s(raw[l]);
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const float cf = c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
        simd<float, 8> out = cf;
        if (col0 + 8u > c.N) {
            const simd<uint32_t, 8> lane(0u, 1u);
            out.merge(simd<float, 8>(0.0f), (simd<uint32_t, 8>(col0) + lane) >= c.N);
        }
        return out;
    }
    simd<float, 8> out = 0.0f;
#pragma nounroll
    for (int l = 0; l < 8; ++l) {
        const uint32_t r = col0 + static_cast<uint32_t>(l);
        if (r < c.N) out[l] = eval_fold_scale_s(c, r, kb);
    }
    return out;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 8> eval_row_scale_vec8(const DevCtx& c, uint32_t col0,
                                                                               bool g256) {
    if (col0 >= c.N) return simd<float, 8>(0.0f);
    if (g256) {
        const auto* s2 = static_cast<const uint16_t*>(c.scale2);
        if (col0 + 8u <= c.N && ((reinterpret_cast<uintptr_t>(s2 + col0) & 15u) == 0u)) {
            const simd<uint32_t, 4> p =
                block_load<uint32_t, 4>(reinterpret_cast<const uint32_t*>(s2 + col0), properties{alignment<16>});
            simd<uint32_t, 8> u;
            u.template select<4, 2>(0) = p << 16u;
            u.template select<4, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        simd<float, 8> out = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = f32_from_bf16_s(s2[r]);
        }
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const auto* s = static_cast<const float*>(c.scale);
        if (col0 + 8u <= c.N && ((reinterpret_cast<uintptr_t>(s + col0) & 15u) == 0u)) {
            return block_load<float, 8>(s + col0, properties{alignment<16>});
        }
        simd<float, 8> out = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = s[r];
        }
        return out;
    }
    return simd<float, 8>(1.0f);
}

template<int B>
struct RawUnitVec8 {
    static constexpr int ND = 2 * B;
    static constexpr int CB = 16 * B;
    static constexpr int NW = (15 * B + 16 + 31) / 32;
    simd<uint32_t, 8> d[ND];
    simd<uint32_t, 8> p[4];
};

template<int B>
struct RawUnitNoP8 {
    static constexpr int kN4 = B / 2;
    simd<uint32_t, 32> g4[kN4];
    simd<uint32_t, 16> g2[1];
};

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_unit_nop8(const uint32_t* w_u32, uint32_t nkb, uint32_t rt, uint32_t kb,
                                                uint32_t vl0, RawUnitNoP8<B>& out) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kN4 = B / 2;
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        out.g4[g] = block_load<uint32_t, 32>(unit + static_cast<size_t>(g) * 128u + static_cast<size_t>(vl0) * 4u,
                                             properties{alignment<16>});
    }
    if constexpr ((B & 1) != 0) {
        out.g2[0] = block_load<uint32_t, 16>(unit + static_cast<size_t>(kN4) * 128u + static_cast<size_t>(vl0) * 2u,
                                             properties{alignment<16>});
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void extract_p_from_nop8(RawUnitNoP8<B>& raw, simd<uint32_t, 8> (&p)[4]) {
    if constexpr (B == 2) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(1);
        p[2] = raw.g4[0].template select<8, 4>(2);
        p[3] = raw.g4[0].template select<8, 4>(3);
    } else if constexpr (B == 3) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(1);
        p[2] = raw.g4[0].template select<8, 4>(3);
        p[3] = raw.g2[0].template select<8, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(2);
        p[2] = raw.g4[1].template select<8, 4>(0);
        p[3] = raw.g4[1].template select<8, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(2);
        p[2] = raw.g4[1].template select<8, 4>(1);
        p[3] = raw.g4[1].template select<8, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(3);
        p[2] = raw.g4[1].template select<8, 4>(2);
        p[3] = raw.g4[2].template select<8, 4>(1);
    } else {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(3);
        p[2] = raw.g4[1].template select<8, 4>(3);
        p[3] = raw.g4[2].template select<8, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_p_only8(const uint32_t* w_u32, uint32_t nkb, uint32_t rp, uint32_t kb,
                                              uint32_t vl0, simd<uint32_t, 8> (&p)[4]) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kP4 = (B <= 3) ? 1 : ((B <= 5) ? 2 : 3);
    const uint32_t* up =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
    simd<uint32_t, 32> p4[kP4];
#pragma unroll
    for (int i = 0; i < kP4; ++i) {
        p4[i] = block_load<uint32_t, 32>(up + static_cast<size_t>(i) * 128u + static_cast<size_t>(vl0) * 4u,
                                         properties{alignment<16>});
    }
    if constexpr (B == 2) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(1);
        p[2] = p4[0].template select<8, 4>(2);
        p[3] = p4[0].template select<8, 4>(3);
    } else if constexpr (B == 3) {
        simd<uint32_t, 16> p2 =
            block_load<uint32_t, 16>(up + 128u + static_cast<size_t>(vl0) * 2u, properties{alignment<16>});
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(1);
        p[2] = p4[0].template select<8, 4>(3);
        p[3] = p2.template select<8, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(2);
        p[2] = p4[1].template select<8, 4>(0);
        p[3] = p4[1].template select<8, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(2);
        p[2] = p4[1].template select<8, 4>(1);
        p[3] = p4[1].template select<8, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(3);
        p[2] = p4[1].template select<8, 4>(2);
        p[3] = p4[2].template select<8, 4>(1);
    } else {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(3);
        p[2] = p4[1].template select<8, 4>(3);
        p[3] = p4[2].template select<8, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void publish_p_to_slm8(RawUnitNoP8<B>& raw, uint32_t sp_my) {
    simd<uint32_t, 8> np[4];
    extract_p_from_nop8<B>(raw, np);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        slm_block_store<uint32_t, 8>(sp_my + static_cast<uint32_t>(e) * 32u, np[e]);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline RawUnitVec8<B> unpack_unit_nop8(RawUnitNoP8<B>& raw, bool p_from_slm, bool p_ext,
                                                           uint32_t sp_src, const simd<uint32_t, 8> (&ext_p)[4]) {
    RawUnitVec8<B> r{};
    constexpr int kN4 = B / 2;
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        r.d[4 * g + 0] = raw.g4[g].template select<8, 4>(0);
        r.d[4 * g + 1] = raw.g4[g].template select<8, 4>(1);
        r.d[4 * g + 2] = raw.g4[g].template select<8, 4>(2);
        r.d[4 * g + 3] = raw.g4[g].template select<8, 4>(3);
    }
    if constexpr ((B & 1) != 0) {
        r.d[4 * kN4 + 0] = raw.g2[0].template select<8, 2>(0);
        r.d[4 * kN4 + 1] = raw.g2[0].template select<8, 2>(1);
    }
    if (p_from_slm) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            r.p[e] = slm_block_load<uint32_t, 8>(sp_src + static_cast<uint32_t>(e) * 32u);
        }
    } else if (p_ext) {
#pragma unroll
        for (int e = 0; e < 4; ++e) r.p[e] = ext_p[e];
    } else {
        r.p[0] = r.d[0];
        r.p[1] = r.d[(16 * B) >> 5];
        r.p[2] = r.d[(32 * B) >> 5];
        r.p[3] = r.d[(48 * B) >> 5];
    }
    return r;
}

template<int ND, int BitOff, int Width>
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 8> extract_bits_vec8(const simd<uint32_t, 8> (&d)[ND]) {
    constexpr int q = BitOff >> 5;
    constexpr int s = BitOff & 31;
    constexpr uint32_t mask = (Width == 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(Width)) - 1u);
    if constexpr (s + Width <= 32) {
        if constexpr (s == 0) return d[q] & mask;
        else return (d[q] >> static_cast<uint32_t>(s)) & mask;
    } else {
        const simd<uint32_t, 8> lo = d[q] >> static_cast<uint32_t>(s);
        if constexpr (q + 1 < ND) {
            return (lo | (d[q + 1] << static_cast<uint32_t>(32 - s))) & mask;
        } else {
            return lo & mask;
        }
    }
}

template<int B, int E, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_col_e8(const RawUnitVec8<B>& r, uint32_t st_mask, uint32_t a24,
                                                      uint32_t mb, simd<uint32_t, 64>& w_lo,
                                                      simd<uint32_t, 64>& w_hi) {
    constexpr int CB = 16 * B;
    constexpr int ND = 2 * B;
    constexpr int NW = RawUnitVec8<B>::NW;
    constexpr int pbit = (E * CB) & 31;
    constexpr int oe = E * CB + CB;

    simd<uint32_t, 8> cw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        constexpr int a = E * CB + 32 * i;
        constexpr int q = a >> 5;
        constexpr int s = a & 31;
        if constexpr (a + 32 <= oe) {
            if constexpr (s == 0) cw[i] = r.d[q];
            else cw[i] = (r.d[q] >> static_cast<uint32_t>(s)) | (r.d[q + 1] << static_cast<uint32_t>(32 - s));
        } else if constexpr (a >= oe) {
            constexpr int sh = pbit + (a - oe);
            if constexpr (sh < 32) {
                if constexpr (sh == 0) cw[i] = r.p[E];
                else cw[i] = r.p[E] >> static_cast<uint32_t>(sh);
            } else {
                cw[i] = 0u;
            }
        } else {
            constexpr int n0 = oe - a;
            const simd<uint32_t, 8> lo = extract_bits_vec8<ND, a, n0>(r.d);
            const simd<uint32_t, 8> hi = (pbit == 0) ? r.p[E] : (r.p[E] >> static_cast<uint32_t>(pbit));
            cw[i] = lo | (hi << static_cast<uint32_t>(n0));
        }
    });
    simd<uint32_t, 8> mw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        if constexpr (i + 1 < NW) mw[i] = (cw[i] >> 16u) | (cw[i + 1] << 16u);
        else mw[i] = 0u;
    });

    unroll_n<4>([&](auto qb_tag) SYCL_ESIMD_FUNCTION {
        constexpr int q0 = decltype(qb_tag)::value * 4;
        simd<uint32_t, 8> st[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            constexpr int o = q * B;
            constexpr int wi = o >> 5;
            constexpr int ws = o & 31;
            simd<uint32_t, 8> raw_st;
            if constexpr (ws + 16 <= 32) {
                raw_st = (ws == 0 ? cw[wi] : (cw[wi] >> static_cast<uint32_t>(ws)));
            } else {
                raw_st = (ws == 16 ? mw[wi] : (mw[wi] >> static_cast<uint32_t>(ws - 16)));
            }
            if constexpr (SB16) st[j] = raw_st & 0xFFFFu;
            else st[j] = raw_st & st_mask;
        });
        simd<uint32_t, 8> h[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            const simd<uint32_t, 8> st16 = simd<uint16_t, 8>(st[j]);
            h[j] = (st16 * a24 + mb) & 0x3F3F3F3Fu;
        });
        const simd<int32_t, 8> c_m126(-126);
        const simd<int32_t, 8> c_ones(0x01010101);
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            const simd<int32_t, 8> hi32 = h[j].template bit_cast_view<int32_t>();
            const simd<int32_t, 8> v = dp4a<int32_t>(c_m126, hi32, c_ones);
            constexpr int n_loc = 15 - q;
            if constexpr (n_loc < 8) {
                w_lo.template bit_cast_view<int8_t>().template select<8, 4>(n_loc * 32 + E) = simd<int8_t, 8>(v);
            } else {
                w_hi.template bit_cast_view<int8_t>().template select<8, 4>((n_loc - 8) * 32 + E) = simd<int8_t, 8>(v);
            }
        });
    });
}

template<int B, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_vec8_to_sb_xe1(const RawUnitVec8<B>& r, uint32_t st_mask, uint32_t a24,
                                                              uint32_t mb, uint32_t sb_lo_off, uint32_t sb_hi_off) {
    simd<uint32_t, 64> w_lo;
    simd<uint32_t, 64> w_hi;
    decode_trellis_col_e8<B, 0, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e8<B, 1, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e8<B, 2, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e8<B, 3, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    const simd<uint32_t, 8> lane(0u, 1u);
    const simd<uint32_t, 8> off_lo = simd<uint32_t, 8>(sb_lo_off) + lane * 32u;
    const simd<uint32_t, 8> off_hi = simd<uint32_t, 8>(sb_hi_off) + lane * 32u;
    exp::lsc_slm_scatter<uint32_t, 8>(off_lo, w_lo);
    exp::lsc_slm_scatter<uint32_t, 8>(off_hi, w_hi);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void stage_i8_b_xe1(const uint32_t* w8_u32, uint32_t N, uint32_t K,
                                                                uint32_t r0, uint32_t kb, uint32_t half_k,
                                                                uint32_t sb_p0_off) {
    simd<uint32_t, 64> b0 = 0u;
    simd<uint32_t, 64> b1 = 0u;
    const size_t k_stride_dw = static_cast<size_t>(K >> 2);
    const size_t k_dw0 = static_cast<size_t>(kb) * 32u + static_cast<size_t>(half_k) * 16u;
    if (r0 + 8u <= N) {
        const uint32_t* base = w8_u32 + static_cast<size_t>(r0) * k_stride_dw + k_dw0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            simd<uint32_t, 16> v = block_load<uint32_t, 16>(base + static_cast<size_t>(i) * k_stride_dw,
                                                            properties{alignment<16>});
            b0.template select<8, 1>(i * 8) = v.template select<8, 1>(0);
            b1.template select<8, 1>(i * 8) = v.template select<8, 1>(8);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = r0 + static_cast<uint32_t>(i);
            if (rr < N) {
                simd<uint32_t, 16> v =
                    block_load<uint32_t, 16>(w8_u32 + static_cast<size_t>(rr) * k_stride_dw + k_dw0,
                                             properties{alignment<16>});
                b0.template select<8, 1>(i * 8) = v.template select<8, 1>(0);
                b1.template select<8, 1>(i * 8) = v.template select<8, 1>(8);
            }
        }
    }
    const simd<uint32_t, 8> lane(0u, 1u);
    const simd<uint32_t, 8> off0 = simd<uint32_t, 8>(sb_p0_off) + lane * 32u;
    exp::lsc_slm_scatter<uint32_t, 8>(off0, b0);
    exp::lsc_slm_scatter<uint32_t, 8>(off0 + 256u, b1);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row8_mma_xe1(float* y_f32, uint16_t* y_bf16, uint16_t* y_f16,
                                                                    int64_t ldy, uint32_t row, uint32_t col0,
                                                                    uint32_t N, bool aligned_y, bool add,
                                                                    const simd<float, 8>& v) {
    if (col0 >= N) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
    if (y_f16 != nullptr) {
        simd<uint16_t, 8> h = hf_sat_bits_8(v);
        if (aligned_y && col0 + 8u <= N) {
            block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(y_f16 + off),
                                     h.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            const int lim = static_cast<int>((col0 + 8u <= N) ? 8u : (N - col0));
#pragma nounroll
            for (int l = 0; l < lim; ++l) y_f16[off + static_cast<size_t>(l)] = h[l];
        }
    } else if (y_bf16 != nullptr) {
        simd<uint16_t, 8> h = bf16_from_f32_8(v);
        if (aligned_y && col0 + 8u <= N) {
            block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                     h.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            const int lim = static_cast<int>((col0 + 8u <= N) ? 8u : (N - col0));
#pragma nounroll
            for (int l = 0; l < lim; ++l) y_bf16[off + static_cast<size_t>(l)] = h[l];
        }
    } else if (add) {
        if (aligned_y && col0 + 8u <= N) {
            const simd<float, 8> prev = block_load<float, 8>(y_f32 + off, properties{alignment<16>});
            block_store<float, 8>(y_f32 + off, prev + v, properties{alignment<16>});
        } else {
            const int lim = static_cast<int>((col0 + 8u <= N) ? 8u : (N - col0));
#pragma nounroll
            for (int l = 0; l < lim; ++l) y_f32[off + static_cast<size_t>(l)] += v[l];
        }
    } else {
        if (aligned_y && col0 + 8u <= N) {
            block_store<float, 8>(y_f32 + off, v, properties{alignment<16>});
        } else {
            const int lim = static_cast<int>((col0 + 8u <= N) ? 8u : (N - col0));
#pragma nounroll
            for (int l = 0; l < lim; ++l) y_f32[off + static_cast<size_t>(l)] = v[l];
        }
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row16_pair_mma_xe1(float* y_f32, uint16_t* y_bf16,
                                                                          uint16_t* y_f16, int64_t ldy, uint32_t row,
                                                                          uint32_t col0, uint32_t N, bool aligned_y,
                                                                          bool add, const simd<float, 8>& v0,
                                                                          const simd<float, 8>& v1) {
    if (aligned_y && col0 + 16u <= N && (y_f16 != nullptr || y_bf16 != nullptr)) {
        simd<uint16_t, 16> h16;
        if (y_f16 != nullptr) {
            h16.template select<8, 1>(0) = hf_sat_bits_8(v0);
            h16.template select<8, 1>(8) = hf_sat_bits_8(v1);
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_f16 + off),
                                     h16.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            h16.template select<8, 1>(0) = bf16_from_f32_8(v0);
            h16.template select<8, 1>(8) = bf16_from_f32_8(v1);
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                     h16.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        }
        return;
    }
    store_row8_mma_xe1(y_f32, y_bf16, y_f16, ldy, row, col0, N, aligned_y, add, v0);
    store_row8_mma_xe1(y_f32, y_bf16, y_f16, ldy, row, col0 + 8u, N, aligned_y, add, v1);
}
}  // namespace mma_esimd
#endif

template<int B, int BM_, bool Paired = false, bool FAST = false>
struct IqrXmx128EsimdGemmKernel {
    static constexpr int BM = BM_;
    static constexpr int kMPass = BM / 64;
    static_assert(BM == 64 || BM == 128, "IqrXmx128EsimdGemmKernel supports BM=64 or BM=128");
    static_assert(!FAST || B < 8, "FAST specialization requires TrellisMad B<8");
    static constexpr int BN = 128;
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kThreads = 16;  // 4 M-threads x 4 N-threads
    static constexpr uint32_t kSaOff = 0u;
    static constexpr uint32_t kSaBytes = static_cast<uint32_t>(BM / 8) * 4u * 256u;   // 8192 / 16384 B
    static constexpr uint32_t kSbOff = kSaOff + kSaBytes;
    static constexpr uint32_t kSbBytes = (B == 8) ? 0u : (8u * 4u * 512u);            // 0 (B=8 2D) / 16384 B
    static constexpr uint32_t kSpOff = kSbOff + kSbBytes;
    static constexpr uint32_t kSpBytes = (B == 8) ? 0u : (static_cast<uint32_t>(kThreads) * 256u);  // 0 / 4096 B
    static constexpr uint32_t kLocal = kSpOff + kSpBytes;                             // <= 36864 B (<= 64 KiB)
    EsimdMmaArgs a;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MMA_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) pr;
#else
        using namespace mma_esimd;
        slm_init<kLocal>();

        DevCtx c = a.c;
        const int8_t* w8 = a.w8;
        float* y_f32 = a.y_f32;
        uint16_t* y_bf16 = a.y_bf16;
        uint16_t* y_f16 = a.y_f16;
        int64_t ldy = a.ldy;

        int n_tn = (static_cast<int>(c.N) + BN - 1) / BN;
        if constexpr (Paired) {
            n_tn = pr.n_tn0 + (static_cast<int>(pr.c1.N) + BN - 1) / BN;
        }
        const int n_tm = (a.M + BM - 1) / BM;
        const int gid = static_cast<int>(ndi.get_group(0));
        const int grp_sz = n_tm * kGrpN;
        const int g_idx = gid / grp_sz;
        const int rem = gid - g_idx * grp_sz;
        const int tn0 = g_idx * kGrpN;
        const int gn = (n_tn - tn0 < kGrpN) ? (n_tn - tn0) : kGrpN;
        const int tm = rem / gn;
        int tn_i = tn0 + (rem - tm * gn);
        if constexpr (Paired) {
            if (tn_i >= pr.n_tn0) {
                c = pr.c1;
                if (w8 != nullptr) w8 = pr.w8_1;
                y_f32 = pr.y1_f32;
                y_bf16 = pr.y1_bf16;
                y_f16 = pr.y1_f16;
                ldy = pr.ldy1;
                tn_i -= pr.n_tn0;
            }
        }
        const uint32_t tn = static_cast<uint32_t>(tn_i);
        const int t_base = tm * BM;
        if (t_base >= a.M || c.N == 0u) return;
        const uint32_t nrows =
            static_cast<uint32_t>((a.M - t_base < BM) ? (a.M - t_base) : BM);
        const int t = static_cast<int>(ndi.get_local_id(0));  // 0..15

        const int wm = t >> 2;  // 0..3 (16 rows per 64-row pass)
        const int wn = t & 3;   // 0..3 (32 cols each)
        const int row_base = wm * 16;
        const uint32_t my_r0 = static_cast<uint32_t>(t * 4);
        const uint32_t col0 = tn * 128u + static_cast<uint32_t>(wn * 32);
        const uint32_t col1 = col0 + 16u;
        const bool n0_live = FAST ? true : (col0 < c.N);
        [[maybe_unused]] const bool n1_live = FAST ? true : (col1 < c.N);
        const bool m0_live = static_cast<uint32_t>(row_base) < nrows;
        const bool m1_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base) < nrows);
        [[maybe_unused]] const bool my_a0_live = (my_r0 < nrows);
        [[maybe_unused]] const bool my_a1_live = (BM >= 128) && (64u + my_r0 < nrows);

        const uint32_t sa_mt0 = static_cast<uint32_t>(t >> 1);
        const uint32_t sa_hm = static_cast<uint32_t>(t & 1);
        const int u = t >> 1;      // 0..7 (8 units of 16 cols x 128 K)
        const int half_u = t & 1;  // 0: vl=0..15 (p=0,1), 1: vl=16..31 (p=2,3)
        const uint32_t vl0 = static_cast<uint32_t>(half_u * 16);
        const uint32_t rt_u = tn * 8u + static_cast<uint32_t>(u);
        const bool u_live = FAST ? true : (rt_u * 16u < c.N);
        const uint32_t sb_p0_off = kSbOff + static_cast<uint32_t>(u * 4 + half_u * 2) * 512u;
        const uint32_t sb_p1_off = sb_p0_off + 512u;
        [[maybe_unused]] const uint32_t sp_my = kSpOff + static_cast<uint32_t>(t) * 256u;
        [[maybe_unused]] const uint32_t sp_src = kSpOff + static_cast<uint32_t>(t >= 2 ? (t - 2) : 0) * 256u;
        [[maybe_unused]] const bool p_from_slm =
            (B < 8) && (c.run_tiles > 1u) && (u > 0) && ((rt_u % c.run_tiles) != 0u);
        [[maybe_unused]] const bool p_ext = (B < 8) && (c.run_tiles > 1u) && !p_from_slm;
        [[maybe_unused]] const uint32_t rp_u =
            (B < 8 && c.run_tiles > 1u) ? ((rt_u % c.run_tiles == 0u) ? (rt_u + c.run_tiles - 1u) : (rt_u - 1u)) : 0u;

        const uint32_t st_mask = FAST ? 0xFFFFu : ((1u << c.state_bits) - 1u);
        const uint32_t a24 = c.mad_a24;
        const uint32_t mb = c.mad_b;
        const bool g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool unit_ws = FAST ? true : ((c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr));

        simd<float, 128> acc[kMPass * 2][2];
#pragma unroll
        for (int mi = 0; mi < kMPass * 2; ++mi) {
            acc[mi][0] = 0.0f;
            acc[mi][1] = 0.0f;
        }
        [[maybe_unused]] simd<float, 16> ws0 = 1.0f;
        [[maybe_unused]] simd<float, 16> ws1 = 1.0f;
        simd<float, 16> xs0_cur = 0.0f;
        [[maybe_unused]] simd<float, 16> xs1_cur = 0.0f;

        const bool act_g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const simd<uint32_t, 16> lane16(0u, 1u);
        const simd<uint32_t, 16> m0_rows = simd<uint32_t, 16>(static_cast<uint32_t>(t_base + row_base)) + lane16;
        const simd_mask<16> m0_ok = m0_rows < static_cast<uint32_t>(a.M);
        const simd<uint32_t, 16> m0_xs_base = m0_rows * xs_ngrp;
        [[maybe_unused]] simd_mask<16> m1_ok = 0;
        [[maybe_unused]] simd<uint32_t, 16> m1_xs_base = 0u;
        if constexpr (BM >= 128) {
            const simd<uint32_t, 16> m1_rows =
                simd<uint32_t, 16>(static_cast<uint32_t>(t_base + 64 + row_base)) + lane16;
            m1_ok = m1_rows < static_cast<uint32_t>(a.M);
            m1_xs_base = m1_rows * xs_ngrp;
        }

        // Issue 4 distinct 128B global loads with zero branches so all loads fly in parallel and overlap decode ALU.
        auto issue_a4 = [&](uint32_t base_r, size_t k0, simd<int, 32> (&raw)[4]) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t tok = static_cast<uint32_t>(t_base) + base_r + static_cast<uint32_t>(j);
                const uint32_t safe_tok = (tok < static_cast<uint32_t>(a.M)) ? tok : static_cast<uint32_t>(a.M - 1);
                raw[j] = block_load<int, 32>(reinterpret_cast<const int*>(
                    a.xq + static_cast<size_t>(safe_tok) * static_cast<size_t>(c.K) + k0));
            }
        };
        auto store_a4_from_raw = [&](uint32_t mt, uint32_t base_r, simd<int, 32> (&raw)[4]) SYCL_ESIMD_FUNCTION {
            simd<int, 32> ap[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (base_r + static_cast<uint32_t>(j) >= nrows) raw[j] = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ap[p].template select<8, 1>(j * 8) = raw[j].template select<8, 1>(p * 8);
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                slm_block_store<int, 32>(kSaOff + (mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_hm * 128u, ap[p]);
            }
        };

        [[maybe_unused]] RawUnitNoP<(B < 8 ? B : 2)> raw_a{};
        [[maybe_unused]] RawUnitNoP<(B < 8 ? B : 2)> raw_b{};
        [[maybe_unused]] simd<uint32_t, 16> ext_p[4];
        [[maybe_unused]] simd<int, 32> cur_ra0[4];
        [[maybe_unused]] simd<int, 32> cur_ra1[4];
        [[maybe_unused]] const auto* w8_u32 =
            reinterpret_cast<const uint32_t*>(w8 != nullptr ? w8 : reinterpret_cast<const int8_t*>(c.w_u32));
        [[maybe_unused]] const unsigned w8_sw = c.K - 1u;
        [[maybe_unused]] const unsigned w8_sh = c.N - 1u;
        if constexpr (B < 8) {
            if (u_live && c.nkb > 0u) {
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt_u, 0u, vl0, raw_a);
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp_u, 0u, vl0, ext_p);
                publish_p_to_slm<B>(raw_a, sp_my);
            }
            barrier();
        } else if (c.nkb > 0u) {
            if (my_a0_live) issue_a4(my_r0, 0u, cur_ra0);
            if constexpr (BM >= 128) {
                if (my_a1_live) issue_a4(64u + my_r0, 0u, cur_ra1);
            }
            const int x_dw = wm * 8;
            if (n0_live) {
                exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                    w8_u32, w8_sw, w8_sh, w8_sw, x_dw, static_cast<int>(col0));
            }
            if (n1_live) {
                exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                    w8_u32, w8_sw, w8_sh, w8_sw, x_dw, static_cast<int>(col1));
            }
        }

        auto fold_acc64 = [&](const simd<float, 16>& xs16, simd<int, 128>& ci00, simd<int, 128>& ci01,
                              simd<int, 128>& ci10, simd<int, 128>& ci11, simd<float, 128>& a00,
                              simd<float, 128>& a01, simd<float, 128>& a10,
                              simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
            if constexpr (FAST) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const simd<float, 16> s0(xs16[i]);
                    const simd<float, 16> s1(xs16[8 + i]);
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), s0, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), s0, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), s1, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), s1, a11.template select<16, 1>(i * 16));
                }
            } else if (unit_ws) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const simd<float, 16> s0(xs16[i]);
                    const simd<float, 16> s1(xs16[8 + i]);
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), s0, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), s0, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), s1, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), s1, a11.template select<16, 1>(i * 16));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s0 = xs16[i];
                    const float s1 = xs16[8 + i];
                    const simd<float, 16> k00 = ws0 * s0;
                    const simd<float, 16> k01 = ws1 * s0;
                    const simd<float, 16> k10 = ws0 * s1;
                    const simd<float, 16> k11 = ws1 * s1;
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), k00, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), k01, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), k10, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), k11, a11.template select<16, 1>(i * 16));
                }
            }
        };

        auto load_sb_tile = [&](uint32_t nb, int p) SYCL_ESIMD_FUNCTION {
            return slm_block_load<int, 128>(kSbOff + (nb * 4u + static_cast<uint32_t>(p)) * 512u);
        };

        auto run_pass64_slm = [&](int pass_idx, const simd<float, 16>& xs16, simd<float, 128>& a00,
                                  simd<float, 128>& a01, simd<float, 128>& a10,
                                  simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
            simd<int, 128> ci00 = 0;
            simd<int, 128> ci01 = 0;
            simd<int, 128> ci10 = 0;
            simd<int, 128> ci11 = 0;
            const uint32_t mt0 = static_cast<uint32_t>(pass_idx * 8 + wm * 2);
            const uint32_t mt1 = mt0 + 1u;
            const uint32_t nb0 = static_cast<uint32_t>(wn * 2);
            const uint32_t nb1 = nb0 + 1u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const simd<int, 128> b0 = load_sb_tile(nb0, p);
                const simd<int, 128> b1 = load_sb_tile(nb1, p);
                const simd<int, 64> m0 = slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m1 = slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                ci00 = dpas8(ci00, b0, m0);
                ci01 = dpas8(ci01, b1, m0);
                ci10 = dpas8(ci10, b0, m1);
                ci11 = dpas8(ci11, b1, m1);
            }
            fold_acc64(xs16, ci00, ci01, ci10, ci11, a00, a01, a10, a11);
        };

        auto step_kb = [&](uint32_t kb, RawUnitNoP<(B < 8 ? B : 2)>& cur_r,
                           RawUnitNoP<(B < 8 ? B : 2)>& nxt_r) SYCL_ESIMD_FUNCTION {
            if constexpr (B < 8) {
                RawUnitVec16<B> rv{};
                if (u_live) {
                    rv = unpack_unit_nop<B>(cur_r, p_from_slm, p_ext, sp_src, ext_p);
                    if (kb + 1u < c.nkb) {
                        fetch_unit_nop<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, nxt_r);
                        if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp_u, kb + 1u, vl0, ext_p);
                    }
                }
                const size_t k0 = static_cast<size_t>(kb) * kBlockK;
                simd<int, 32> ra0[4];
                issue_a4(my_r0, k0, ra0);
                [[maybe_unused]] simd<int, 32> ra1[4];
                if constexpr (BM >= 128) {
                    issue_a4(64u + my_r0, k0, ra1);
                }
                if (u_live) {
                    decode_trellis_vec_to_sb<B, FAST>(rv, st_mask, a24, mb, sb_p0_off);
                } else {
                    const simd<uint32_t, 128> z = 0u;
                    slm_block_store<uint32_t, 128>(sb_p0_off, z);
                    slm_block_store<uint32_t, 128>(sb_p1_off, z);
                }
                store_a4_from_raw(sa_mt0, my_r0, ra0);
                if constexpr (BM >= 128) {
                    store_a4_from_raw(8u + sa_mt0, 64u + my_r0, ra1);
                }
            } else {
                if (my_a0_live) store_a4_from_raw(sa_mt0, my_r0, cur_ra0);
                if constexpr (BM >= 128) {
                    if (my_a1_live) store_a4_from_raw(8u + sa_mt0, 64u + my_r0, cur_ra1);
                }
            }
            barrier();

            if (FAST || !g256 || (kb & 1u) == 0u) {
                const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
                if (FAST || (m0_live && n0_live)) {
                    xs0_cur = gather<float, 16>(a.xs, (m0_xs_base + xs_g) * 4u, m0_ok, simd<float, 16>(0.0f));
                }
                if constexpr (BM >= 128) {
                    if (FAST || (m1_live && n0_live)) {
                        xs1_cur = gather<float, 16>(a.xs, (m1_xs_base + xs_g) * 4u, m1_ok, simd<float, 16>(0.0f));
                    }
                }
                if constexpr (!FAST) {
                    if (n0_live && !unit_ws) {
                        ws0 = eval_fold_scale_vec16(c, col0, kb, g256);
                        ws1 = eval_fold_scale_vec16(c, col1, kb, g256);
                    }
                }
            }
            if constexpr (B < 8) {
                if constexpr (BM >= 128 && B <= 5) {
                    if (FAST || (m0_live && n0_live)) {
                        if (m1_live) {
                            simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
                            simd<int, 128> ci20 = 0, ci21 = 0, ci30 = 0, ci31 = 0;
                            const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
                            const uint32_t mt1 = mt0 + 1u;
                            const uint32_t nb0 = static_cast<uint32_t>(wn * 2);
                            const uint32_t nb1 = nb0 + 1u;
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const simd<int, 128> b0 = load_sb_tile(nb0, p);
                                const simd<int, 128> b1 = load_sb_tile(nb1, p);
                                const simd<int, 64> m0 =
                                    slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                                const simd<int, 64> m1 =
                                    slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                                ci00 = dpas8(ci00, b0, m0);
                                ci01 = dpas8(ci01, b1, m0);
                                ci10 = dpas8(ci10, b0, m1);
                                ci11 = dpas8(ci11, b1, m1);
                                const simd<int, 64> m2 =
                                    slm_block_load<int, 64>(kSaOff + ((8u + mt0) * 4u + static_cast<uint32_t>(p)) * 256u);
                                const simd<int, 64> m3 =
                                    slm_block_load<int, 64>(kSaOff + ((8u + mt1) * 4u + static_cast<uint32_t>(p)) * 256u);
                                ci20 = dpas8(ci20, b0, m2);
                                ci21 = dpas8(ci21, b1, m2);
                                ci30 = dpas8(ci30, b0, m3);
                                ci31 = dpas8(ci31, b1, m3);
                            }
                            fold_acc64(xs0_cur, ci00, ci01, ci10, ci11, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                            fold_acc64(xs1_cur, ci20, ci21, ci30, ci31, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                        } else {
                            run_pass64_slm(0, xs0_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                        }
                    }
                } else {
                    if (FAST || (m0_live && n0_live)) {
                        run_pass64_slm(0, xs0_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                    }
                    if constexpr (BM >= 128) {
                        if (m1_live && n0_live) {
                            run_pass64_slm(1, xs1_cur, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                        }
                    }
                }
            } else {
                if (kb + 1u < c.nkb) {
                    const size_t k_nxt = static_cast<size_t>(kb + 1u) * kBlockK;
                    if (my_a0_live) issue_a4(my_r0, k_nxt, cur_ra0);
                    if constexpr (BM >= 128) {
                        if (my_a1_live) issue_a4(64u + my_r0, k_nxt, cur_ra1);
                    }
                    const int x_nxt = static_cast<int>((kb + 1u) * 32u + static_cast<uint32_t>(wm * 8));
                    if (n0_live) {
                        exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                            w8_u32, w8_sw, w8_sh, w8_sw, x_nxt, static_cast<int>(col0));
                    }
                    if (n1_live) {
                        exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                            w8_u32, w8_sw, w8_sh, w8_sw, x_nxt, static_cast<int>(col1));
                    }
                }
                if (m0_live && n0_live) {
                    simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
                    [[maybe_unused]] simd<int, 128> ci20 = 0, ci21 = 0, ci30 = 0, ci31 = 0;
                    const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
                    const uint32_t mt1 = mt0 + 1u;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int x_dw = static_cast<int>(kb * 32u + static_cast<uint32_t>(p * 8));
                        simd<uint32_t, 128> b0u =
                            exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                             exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw,
                                                                      static_cast<int>(col0));
                        simd<uint32_t, 128> b1u =
                            n1_live ? exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                                       exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw,
                                                                                static_cast<int>(col1))
                                    : simd<uint32_t, 128>(0u);
                        const simd<int, 128> b0 = b0u.template bit_cast_view<int>();
                        const simd<int, 128> b1 = b1u.template bit_cast_view<int>();
                        const simd<int, 64> m0 =
                            slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                        const simd<int, 64> m1 =
                            slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                        ci00 = dpas8(ci00, b0, m0);
                        ci01 = dpas8(ci01, b1, m0);
                        ci10 = dpas8(ci10, b0, m1);
                        ci11 = dpas8(ci11, b1, m1);
                        if constexpr (BM >= 128) {
                            if (m1_live) {
                                const simd<int, 64> m2 =
                                    slm_block_load<int, 64>(kSaOff + ((8u + mt0) * 4u + static_cast<uint32_t>(p)) * 256u);
                                const simd<int, 64> m3 =
                                    slm_block_load<int, 64>(kSaOff + ((8u + mt1) * 4u + static_cast<uint32_t>(p)) * 256u);
                                ci20 = dpas8(ci20, b0, m2);
                                ci21 = dpas8(ci21, b1, m2);
                                ci30 = dpas8(ci30, b0, m3);
                                ci31 = dpas8(ci31, b1, m3);
                            }
                        }
                    }
                    fold_acc64(xs0_cur, ci00, ci01, ci10, ci11, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                    if constexpr (BM >= 128) {
                        if (m1_live) {
                            fold_acc64(xs1_cur, ci20, ci21, ci30, ci31, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                        }
                    }
                }
            }
            if (kb + 1u < c.nkb) {
                if constexpr (B < 8) {
                    if (u_live) publish_p_to_slm<B>(nxt_r, sp_my);
                }
                barrier();
            }
        };

        if constexpr (B < 8) {
            for (uint32_t kb = 0u; kb < c.nkb; kb += 2u) {
                step_kb(kb, raw_a, raw_b);
                if (kb + 1u < c.nkb) step_kb(kb + 1u, raw_b, raw_a);
            }
        } else {
            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                step_kb(kb, raw_a, raw_b);
            }
        }

        if (m0_live && n0_live) {
            const simd<float, 16> rsc0 =
                FAST ? block_load<float, 16>(static_cast<const float*>(c.scale) + col0)
                     : eval_row_scale_vec16(c, col0, g256);
            const simd<float, 16> rsc1 =
                FAST ? block_load<float, 16>(static_cast<const float*>(c.scale) + col1)
                     : eval_row_scale_vec16(c, col1, g256);
            const bool aligned_y =
                FAST ? true
                     : (((ldy & 15) == 0) &&
                        (y_f16 != nullptr    ? ((reinterpret_cast<uintptr_t>(y_f16) & 15u) == 0u)
                         : y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u)
                                             : ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u)));
            const bool fast_bf16 =
                (FAST && y_bf16 != nullptr) || (!a.add && y_f16 == nullptr && y_bf16 != nullptr && aligned_y && col0 + 32u <= c.N);
            const bool fast_f32 =
                (FAST && y_bf16 == nullptr) || (!a.add && y_f16 == nullptr && y_bf16 == nullptr && aligned_y && col0 + 32u <= c.N);
            auto store_pass64 = [&](int pass_row0, simd<float, 128>& a00, simd<float, 128>& a01,
                                    simd<float, 128>& a10, simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
                if (fast_bf16) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + i);
                        if (rr0 < nrows) {
                            const size_t off =
                                static_cast<size_t>(static_cast<uint32_t>(t_base) + rr0) * static_cast<size_t>(ldy) + col0;
                            simd<uint16_t, 32> h32;
                            h32.template select<16, 1>(0) = bf16_from_f32_16(a00.template select<16, 1>(i * 16) * rsc0);
                            h32.template select<16, 1>(16) = bf16_from_f32_16(a01.template select<16, 1>(i * 16) * rsc1);
                            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                                      h32.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                        }
                        const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + 8 + i);
                        if (rr1 < nrows) {
                            const size_t off =
                                static_cast<size_t>(static_cast<uint32_t>(t_base) + rr1) * static_cast<size_t>(ldy) + col0;
                            simd<uint16_t, 32> h32;
                            h32.template select<16, 1>(0) = bf16_from_f32_16(a10.template select<16, 1>(i * 16) * rsc0);
                            h32.template select<16, 1>(16) = bf16_from_f32_16(a11.template select<16, 1>(i * 16) * rsc1);
                            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                                      h32.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                        }
                    }
                } else if (fast_f32) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + i);
                        if (rr0 < nrows) {
                            const size_t off =
                                static_cast<size_t>(static_cast<uint32_t>(t_base) + rr0) * static_cast<size_t>(ldy) + col0;
                            block_store<float, 16>(y_f32 + off, a00.template select<16, 1>(i * 16) * rsc0,
                                                   properties{alignment<16>});
                            block_store<float, 16>(y_f32 + off + 16u, a01.template select<16, 1>(i * 16) * rsc1,
                                                   properties{alignment<16>});
                        }
                        const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + 8 + i);
                        if (rr1 < nrows) {
                            const size_t off =
                                static_cast<size_t>(static_cast<uint32_t>(t_base) + rr1) * static_cast<size_t>(ldy) + col0;
                            block_store<float, 16>(y_f32 + off, a10.template select<16, 1>(i * 16) * rsc0,
                                                   properties{alignment<16>});
                            block_store<float, 16>(y_f32 + off + 16u, a11.template select<16, 1>(i * 16) * rsc1,
                                                   properties{alignment<16>});
                        }
                    }
                } else if constexpr (!FAST) {
#pragma nounroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + i);
                        if (rr0 < nrows) {
                            const uint32_t tok0 = static_cast<uint32_t>(t_base) + rr0;
                            const simd<float, 16> v0 = a00.template select<16, 1>(i * 16) * rsc0;
                            const simd<float, 16> v1 = a01.template select<16, 1>(i * 16) * rsc1;
                            store_row16_mma(y_f32, y_bf16, y_f16, ldy, tok0, col0, c.N, aligned_y, a.add, v0);
                            store_row16_mma(y_f32, y_bf16, y_f16, ldy, tok0, col0 + 16u, c.N, aligned_y, a.add, v1);
                        }
                        const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + 8 + i);
                        if (rr1 < nrows) {
                            const uint32_t tok1 = static_cast<uint32_t>(t_base) + rr1;
                            const simd<float, 16> v0 = a10.template select<16, 1>(i * 16) * rsc0;
                            const simd<float, 16> v1 = a11.template select<16, 1>(i * 16) * rsc1;
                            store_row16_mma(y_f32, y_bf16, y_f16, ldy, tok1, col0, c.N, aligned_y, a.add, v0);
                            store_row16_mma(y_f32, y_bf16, y_f16, ldy, tok1, col0 + 16u, c.N, aligned_y, a.add, v1);
                        }
                    }
                }
            };
            store_pass64(0, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (m1_live) store_pass64(64, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

template<int B> using Xmx128Esimd64 = IqrXmx128EsimdGemmKernel<B, 64, false, false>;
template<int B> using Xmx128Esimd128 = IqrXmx128EsimdGemmKernel<B, 128, false, false>;
template<int B> using Xmx128Esimd128Fast = IqrXmx128EsimdGemmKernel<B, 128, false, true>;
template<int B> using Xmx128Esimd64Pair = IqrXmx128EsimdGemmKernel<B, 64, true, false>;
template<int B> using Xmx128Esimd128Pair = IqrXmx128EsimdGemmKernel<B, 128, true, false>;
template<int B> using Xmx128Esimd128PairFast = IqrXmx128EsimdGemmKernel<B, 128, true, true>;

// Intel Xe2 ESIMD XMX dpas8 Small-M (M <= 8) Dense & Paired IQR GEMM (BM=8, BN=16, BK=128, 128-GRF).
// Eliminates per-K-block SLM weight staging barriers of SYCL joint_matrix: each thread owns a private 1 KiB
// scatter-transpose scratch (B < 8) or hardware-transposed lsc_load_2d (B == 8) with zero K-loop barriers,
// then reuses SLM from offset 0 for a single final KW reduction.
template<int B, int KW, bool HALF_SPLIT, bool Paired = false>
struct IqrXmx128EsimdSmall8Kernel {
    static constexpr int BM = 8;
    static constexpr int BN = 16;
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kThreads = HALF_SPLIT ? (KW * 2) : KW;
    static constexpr uint32_t kSlmT = (B == 8) ? 0u : (static_cast<uint32_t>(kThreads) * 1024u);
    static constexpr uint32_t kSlmRed = static_cast<uint32_t>(kThreads) * 512u;
    static constexpr uint32_t kLocal = (kSlmT > kSlmRed) ? kSlmT : kSlmRed;

    EsimdMmaArgs a;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MMA_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) pr;
#else
        using namespace mma_esimd;
        slm_init<kLocal>();

        DevCtx c = a.c;
        const int8_t* w8 = a.w8;
        float* y_f32 = a.y_f32;
        uint16_t* y_bf16 = a.y_bf16;
        uint16_t* y_f16 = a.y_f16;
        int64_t ldy = a.ldy;

        int rt_i = static_cast<int>(ndi.get_group(0));
        if constexpr (Paired) {
            if (rt_i >= pr.n_tn0) {
                c = pr.c1;
                if (w8 != nullptr) w8 = pr.w8_1;
                y_f32 = pr.y1_f32;
                y_bf16 = pr.y1_bf16;
                y_f16 = pr.y1_f16;
                ldy = pr.ldy1;
                rt_i -= pr.n_tn0;
            }
        }
        const uint32_t rt = static_cast<uint32_t>(rt_i);
        const uint32_t col0 = rt * 16u;
        if (a.M <= 0 || col0 >= c.N) return;

        const int tid = static_cast<int>(ndi.get_local_id(0));
        const int kw_id = HALF_SPLIT ? (tid >> 1) : tid;
        const int hu_fixed = HALF_SPLIT ? (tid & 1) : 0;

        [[maybe_unused]] const bool p_ext = (B < 8) && (c.run_tiles > 1u);
        [[maybe_unused]] const uint32_t rp =
            p_ext ? ((rt % c.run_tiles == 0u) ? (rt + c.run_tiles - 1u) : (rt - 1u)) : 0u;
        [[maybe_unused]] const uint32_t st_mask = (1u << c.state_bits) - 1u;
        [[maybe_unused]] const uint32_t slm_t_off = static_cast<uint32_t>(tid) * 1024u;
        [[maybe_unused]] const auto* w8_u32 =
            reinterpret_cast<const uint32_t*>(w8 != nullptr ? w8 : reinterpret_cast<const int8_t*>(c.w_u32));
        [[maybe_unused]] const unsigned w8_sw = c.K - 1u;
        [[maybe_unused]] const unsigned w8_sh = c.N - 1u;

        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool act_g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const bool unit_ws = (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr);

        simd<float, 128> acc = 0.0f;

        auto apply_b_pair = [&](uint32_t kb, int hu, const simd<int, 128>& b0, const simd<int, 128>& b1,
                                simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(hu) * 64u;
            if (a.M == 1) {
                simd<int, 16> v = block_load<int, 16>(reinterpret_cast<const int*>(a.xq + k_off));
                simd<int, 16> c1 = ci.template select<16, 1>(0);
                c1 = dpas1(c1, b0, v.template select<8, 1>(0));
                c1 = dpas1(c1, b1, v.template select<8, 1>(8));
                ci.template select<16, 1>(0) = c1;
            } else if (a.M == 2) {
                simd<int, 16> v0 = block_load<int, 16>(reinterpret_cast<const int*>(a.xq + k_off));
                simd<int, 16> v1 = block_load<int, 16>(reinterpret_cast<const int*>(a.xq + static_cast<size_t>(c.K) + k_off));
                simd<int, 16> a0;
                simd<int, 16> a1;
                a0.template select<8, 1>(0) = v0.template select<8, 1>(0);
                a0.template select<8, 1>(8) = v1.template select<8, 1>(0);
                a1.template select<8, 1>(0) = v0.template select<8, 1>(8);
                a1.template select<8, 1>(8) = v1.template select<8, 1>(8);
                simd<int, 32> c2 = ci.template select<32, 1>(0);
                c2 = dpas2(c2, b0, a0);
                c2 = dpas2(c2, b1, a1);
                ci.template select<32, 1>(0) = c2;
            } else {
                simd<int, 64> a0 = 0;
                simd<int, 64> a1 = 0;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < a.M) {
                        simd<int, 16> v =
                            block_load<int, 16>(reinterpret_cast<const int*>(a.xq + static_cast<size_t>(m) * c.K + k_off));
                        a0.template select<8, 1>(m * 8) = v.template select<8, 1>(0);
                        a1.template select<8, 1>(m * 8) = v.template select<8, 1>(8);
                    }
                }
                ci = dpas8(ci, b0, a0);
                ci = dpas8(ci, b1, a1);
            }
        };

        auto run_hu = [&](uint32_t kb, int hu, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            if constexpr (B < 8) {
                const uint32_t vl0 = static_cast<uint32_t>(hu * 16);
                RawUnitNoP<B> raw{};
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, vl0, raw);
                simd<uint32_t, 16> ext_p[4];
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, vl0, ext_p);
                const RawUnitVec16<B> rv = unpack_unit_nop<B>(raw, false, p_ext, 0u, ext_p);
                decode_trellis_vec_to_sb<B, false>(rv, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                apply_b_pair(kb, hu, slm_block_load<int, 128>(slm_t_off), slm_block_load<int, 128>(slm_t_off + 512u), ci);
            } else {
                const int x_dw0 = static_cast<int>(kb * 32u + static_cast<uint32_t>(hu * 16));
                simd<uint32_t, 128> b0u = exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                                           exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw0,
                                                                                    static_cast<int>(col0));
                simd<uint32_t, 128> b1u = exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                                           exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw,
                                                                                    x_dw0 + 8, static_cast<int>(col0));
                apply_b_pair(kb, hu, b0u.template bit_cast_view<int>(), b1u.template bit_cast_view<int>(), ci);
            }
        };

        auto fold_ci = [&](uint32_t kb, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
            if (unit_ws) {
                if (a.M == 1) {
                    const simd<float, 16> s(a.xs[xs_g]);
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s, acc.template select<16, 1>(0));
                } else if (a.M == 2) {
                    const simd<float, 16> s0(a.xs[xs_g]);
                    const simd<float, 16> s1(a.xs[xs_ngrp + xs_g]);
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s0, acc.template select<16, 1>(0));
                    acc.template select<16, 1>(16) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(16)), s1, acc.template select<16, 1>(16));
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < a.M) {
                            const simd<float, 16> s(a.xs[static_cast<size_t>(m) * xs_ngrp + xs_g]);
                            acc.template select<16, 1>(m * 16) = exp::fma<float, 16>(
                                simd<float, 16>(ci.template select<16, 1>(m * 16)), s, acc.template select<16, 1>(m * 16));
                        }
                    }
                }
            } else {
                const simd<float, 16> ws = eval_fold_scale_vec16(c, col0, kb, g256);
                if (a.M == 1) {
                    const simd<float, 16> k = ws * a.xs[xs_g];
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), k, acc.template select<16, 1>(0));
                } else if (a.M == 2) {
                    const simd<float, 16> k0 = ws * a.xs[xs_g];
                    const simd<float, 16> k1 = ws * a.xs[xs_ngrp + xs_g];
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), k0, acc.template select<16, 1>(0));
                    acc.template select<16, 1>(16) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(16)), k1, acc.template select<16, 1>(16));
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < a.M) {
                            const simd<float, 16> k = ws * a.xs[static_cast<size_t>(m) * xs_ngrp + xs_g];
                            acc.template select<16, 1>(m * 16) = exp::fma<float, 16>(
                                simd<float, 16>(ci.template select<16, 1>(m * 16)), k, acc.template select<16, 1>(m * 16));
                        }
                    }
                }
            }
        };

        for (uint32_t kb = static_cast<uint32_t>(kw_id); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            simd<int, 128> ci = 0;
            if constexpr (HALF_SPLIT) {
                run_hu(kb, hu_fixed, ci);
            } else if constexpr (B < 8) {
                RawUnitNoP<B> raw0{};
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, 0u, raw0);
                simd<uint32_t, 16> ext_p0[4];
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, 0u, ext_p0);
                const RawUnitVec16<B> rv0 = unpack_unit_nop<B>(raw0, false, p_ext, 0u, ext_p0);
                RawUnitNoP<B> raw1{};
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, 16u, raw1);
                simd<uint32_t, 16> ext_p1[4];
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, 16u, ext_p1);
                decode_trellis_vec_to_sb<B, false>(rv0, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                apply_b_pair(kb, 0, slm_block_load<int, 128>(slm_t_off), slm_block_load<int, 128>(slm_t_off + 512u), ci);
                const RawUnitVec16<B> rv1 = unpack_unit_nop<B>(raw1, false, p_ext, 0u, ext_p1);
                decode_trellis_vec_to_sb<B, false>(rv1, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                apply_b_pair(kb, 1, slm_block_load<int, 128>(slm_t_off), slm_block_load<int, 128>(slm_t_off + 512u), ci);
            } else {
                run_hu(kb, 0, ci);
                run_hu(kb, 1, ci);
            }
            fold_ci(kb, ci);
        }

        if constexpr (B < 8) barrier();
        uint32_t stride_b = 512u;
        if (a.M == 1) {
            stride_b = 64u;
            slm_block_store<float, 16>(static_cast<uint32_t>(tid) * 64u, acc.template select<16, 1>(0));
        } else if (a.M == 2) {
            stride_b = 128u;
            slm_block_store<float, 32>(static_cast<uint32_t>(tid) * 128u, acc.template select<32, 1>(0));
        } else if (a.M <= 4) {
            stride_b = 256u;
            slm_block_store<float, 64>(static_cast<uint32_t>(tid) * 256u, acc.template select<64, 1>(0));
        } else {
            slm_block_store<float, 128>(static_cast<uint32_t>(tid) * 512u, acc);
        }
        barrier();
        if (tid < a.M) {
            const simd<float, 16> rsc = eval_row_scale_vec16(c, col0, g256);
            const bool aligned_y =
                ((ldy & 15) == 0) && (y_f16 != nullptr    ? ((reinterpret_cast<uintptr_t>(y_f16) & 15u) == 0u)
                                      : y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u)
                                                          : ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u));
            for (int m = tid; m < a.M; m += kThreads) {
                const uint32_t m_off = static_cast<uint32_t>(m) * 64u;
                simd<float, 16> sum = slm_block_load<float, 16>(m_off);
#pragma unroll
                for (int t = 1; t < kThreads; ++t) {
                    sum += slm_block_load<float, 16>(static_cast<uint32_t>(t) * stride_b + m_off);
                }
                store_row16_mma(y_f32, y_bf16, y_f16, ldy, static_cast<uint32_t>(m), col0, c.N, aligned_y, a.add,
                                sum * rsc);
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template<int B> using Xmx128EsimdSmall8Kw4 = IqrXmx128EsimdSmall8Kernel<B, 4, false, false>;
template<int B> using Xmx128EsimdSmall8Kw8 = IqrXmx128EsimdSmall8Kernel<B, 8, false, false>;
template<int B> using Xmx128EsimdSmall8Kw4Hu = IqrXmx128EsimdSmall8Kernel<B, 4, true, false>;
template<int B> using Xmx128EsimdSmall8Kw8Pair = IqrXmx128EsimdSmall8Kernel<B, 8, false, true>;
template<int B> using Xmx128EsimdSmall8Kw4HuPair = IqrXmx128EsimdSmall8Kernel<B, 4, true, true>;
template<int B> using Xmx128EsimdSmall8Kw8HuPair = IqrXmx128EsimdSmall8Kernel<B, 8, true, true>;

// Intel Xe2 ESIMD XMX Small-M (M <= 8) Heterogeneous-Bitwidth Paired Dense IQR GEMM (b0, b1 in 2..8).
// Fuses mixed-precision MIX2 dense pairs (e.g. wqkv+wg, wk+wv, wsg+wsu) into ONE launch across M = 1..8
// with work-group-uniform bitwidth selection (`act_b = (rt_i < pr.n_tn0) ? b0 : b1`).
template<int KW, bool HALF_SPLIT>
struct IqrXmx128EsimdSmall8HetPairKernel {
    static constexpr int BM = 8;
    static constexpr int BN = 16;
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kThreads = HALF_SPLIT ? (KW * 2) : KW;
    static constexpr uint32_t kSlmT = static_cast<uint32_t>(kThreads) * 1024u;
    static constexpr uint32_t kSlmRed = static_cast<uint32_t>(kThreads) * 512u;
    static constexpr uint32_t kLocal = (kSlmT > kSlmRed) ? kSlmT : kSlmRed;

    EsimdMmaArgs a;
    PairSide pr{};
    int b0 = 4;
    int b1 = 4;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MMA_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) pr;
        (void) b0;
        (void) b1;
#else
        using namespace mma_esimd;
        slm_init<kLocal>();

        DevCtx c = a.c;
        const int8_t* w8 = a.w8;
        float* y_f32 = a.y_f32;
        uint16_t* y_bf16 = a.y_bf16;
        uint16_t* y_f16 = a.y_f16;
        int64_t ldy = a.ldy;
        int act_b = b0;

        int rt_i = static_cast<int>(ndi.get_group(0));
        if (rt_i >= pr.n_tn0) {
            c = pr.c1;
            if (w8 != nullptr) w8 = pr.w8_1;
            y_f32 = pr.y1_f32;
            y_bf16 = pr.y1_bf16;
            y_f16 = pr.y1_f16;
            ldy = pr.ldy1;
            rt_i -= pr.n_tn0;
            act_b = b1;
        }
        const uint32_t rt = static_cast<uint32_t>(rt_i);
        const uint32_t col0 = rt * 16u;
        if (a.M <= 0 || col0 >= c.N) return;

        const int tid = static_cast<int>(ndi.get_local_id(0));
        const int kw_id = HALF_SPLIT ? (tid >> 1) : tid;
        const int hu_fixed = HALF_SPLIT ? (tid & 1) : 0;
        const uint32_t slm_t_off = static_cast<uint32_t>(tid) * 1024u;

        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool act_g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const bool unit_ws = (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr);

        simd<float, 128> acc = 0.0f;

        auto apply_b_pair = [&](uint32_t kb, int hu, const simd<int, 128>& w0, const simd<int, 128>& w1,
                                simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(hu) * 64u;
            if (a.M == 1) {
                simd<int, 16> v = block_load<int, 16>(reinterpret_cast<const int*>(a.xq + k_off));
                simd<int, 16> c1 = ci.template select<16, 1>(0);
                c1 = dpas1(c1, w0, v.template select<8, 1>(0));
                c1 = dpas1(c1, w1, v.template select<8, 1>(8));
                ci.template select<16, 1>(0) = c1;
            } else if (a.M == 2) {
                simd<int, 16> v0 = block_load<int, 16>(reinterpret_cast<const int*>(a.xq + k_off));
                simd<int, 16> v1 =
                    block_load<int, 16>(reinterpret_cast<const int*>(a.xq + static_cast<size_t>(c.K) + k_off));
                simd<int, 16> a0;
                simd<int, 16> a1;
                a0.template select<8, 1>(0) = v0.template select<8, 1>(0);
                a0.template select<8, 1>(8) = v1.template select<8, 1>(0);
                a1.template select<8, 1>(0) = v0.template select<8, 1>(8);
                a1.template select<8, 1>(8) = v1.template select<8, 1>(8);
                simd<int, 32> c2 = ci.template select<32, 1>(0);
                c2 = dpas2(c2, w0, a0);
                c2 = dpas2(c2, w1, a1);
                ci.template select<32, 1>(0) = c2;
            } else {
                simd<int, 64> a0 = 0;
                simd<int, 64> a1 = 0;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < a.M) {
                        simd<int, 16> v =
                            block_load<int, 16>(reinterpret_cast<const int*>(a.xq + static_cast<size_t>(m) * c.K + k_off));
                        a0.template select<8, 1>(m * 8) = v.template select<8, 1>(0);
                        a1.template select<8, 1>(m * 8) = v.template select<8, 1>(8);
                    }
                }
                ci = dpas8(ci, w0, a0);
                ci = dpas8(ci, w1, a1);
            }
        };

        auto fold_ci = [&](uint32_t kb, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
            if (unit_ws) {
                if (a.M == 1) {
                    const simd<float, 16> s(a.xs[xs_g]);
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s, acc.template select<16, 1>(0));
                } else if (a.M == 2) {
                    const simd<float, 16> s0(a.xs[xs_g]);
                    const simd<float, 16> s1(a.xs[xs_ngrp + xs_g]);
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s0, acc.template select<16, 1>(0));
                    acc.template select<16, 1>(16) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(16)), s1, acc.template select<16, 1>(16));
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < a.M) {
                            const simd<float, 16> s(a.xs[static_cast<size_t>(m) * xs_ngrp + xs_g]);
                            acc.template select<16, 1>(m * 16) = exp::fma<float, 16>(
                                simd<float, 16>(ci.template select<16, 1>(m * 16)), s, acc.template select<16, 1>(m * 16));
                        }
                    }
                }
            } else {
                const simd<float, 16> ws = eval_fold_scale_vec16(c, col0, kb, g256);
                if (a.M == 1) {
                    const simd<float, 16> k = ws * a.xs[xs_g];
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), k, acc.template select<16, 1>(0));
                } else if (a.M == 2) {
                    const simd<float, 16> k0 = ws * a.xs[xs_g];
                    const simd<float, 16> k1 = ws * a.xs[xs_ngrp + xs_g];
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), k0, acc.template select<16, 1>(0));
                    acc.template select<16, 1>(16) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(16)), k1, acc.template select<16, 1>(16));
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < a.M) {
                            const simd<float, 16> k = ws * a.xs[static_cast<size_t>(m) * xs_ngrp + xs_g];
                            acc.template select<16, 1>(m * 16) = exp::fma<float, 16>(
                                simd<float, 16>(ci.template select<16, 1>(m * 16)), k, acc.template select<16, 1>(m * 16));
                        }
                    }
                }
            }
        };

        auto run_trellis = [&](auto b_tag) SYCL_ESIMD_FUNCTION {
            constexpr int B = decltype(b_tag)::value;
            const bool p_ext = (c.run_tiles > 1u);
            const uint32_t rp = p_ext ? ((rt % c.run_tiles == 0u) ? (rt + c.run_tiles - 1u) : (rt - 1u)) : 0u;
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            for (uint32_t kb = static_cast<uint32_t>(kw_id); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                simd<int, 128> ci = 0;
                if constexpr (HALF_SPLIT) {
                    const uint32_t vl0 = static_cast<uint32_t>(hu_fixed * 16);
                    RawUnitNoP<B> raw{};
                    fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, vl0, raw);
                    simd<uint32_t, 16> ext_p[4];
                    if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, vl0, ext_p);
                    const RawUnitVec16<B> rv = unpack_unit_nop<B>(raw, false, p_ext, 0u, ext_p);
                    decode_trellis_vec_to_sb<B, false>(rv, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                    apply_b_pair(kb, hu_fixed, slm_block_load<int, 128>(slm_t_off),
                                 slm_block_load<int, 128>(slm_t_off + 512u), ci);
                } else {
                    RawUnitNoP<B> raw0{};
                    fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, 0u, raw0);
                    simd<uint32_t, 16> ext_p0[4];
                    if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, 0u, ext_p0);
                    const RawUnitVec16<B> rv0 = unpack_unit_nop<B>(raw0, false, p_ext, 0u, ext_p0);
                    RawUnitNoP<B> raw1{};
                    fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, 16u, raw1);
                    simd<uint32_t, 16> ext_p1[4];
                    if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, 16u, ext_p1);
                    decode_trellis_vec_to_sb<B, false>(rv0, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                    apply_b_pair(kb, 0, slm_block_load<int, 128>(slm_t_off),
                                 slm_block_load<int, 128>(slm_t_off + 512u), ci);
                    const RawUnitVec16<B> rv1 = unpack_unit_nop<B>(raw1, false, p_ext, 0u, ext_p1);
                    decode_trellis_vec_to_sb<B, false>(rv1, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                    apply_b_pair(kb, 1, slm_block_load<int, 128>(slm_t_off),
                                 slm_block_load<int, 128>(slm_t_off + 512u), ci);
                }
                fold_ci(kb, ci);
            }
        };

        if (act_b == 8) {
            const auto* w8_u32 =
                reinterpret_cast<const uint32_t*>(w8 != nullptr ? w8 : reinterpret_cast<const int8_t*>(c.w_u32));
            const unsigned w8_sw = c.K - 1u;
            const unsigned w8_sh = c.N - 1u;
            auto run_hu_i8 = [&](uint32_t kb, int hu, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
                const int x_dw0 = static_cast<int>(kb * 32u + static_cast<uint32_t>(hu * 16));
                simd<uint32_t, 128> b0u = exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                                           exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw0,
                                                                                    static_cast<int>(col0));
                simd<uint32_t, 128> b1u = exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                                           exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw,
                                                                                    x_dw0 + 8, static_cast<int>(col0));
                apply_b_pair(kb, hu, b0u.template bit_cast_view<int>(), b1u.template bit_cast_view<int>(), ci);
            };
            for (uint32_t kb = static_cast<uint32_t>(kw_id); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                simd<int, 128> ci = 0;
                if constexpr (HALF_SPLIT) {
                    run_hu_i8(kb, hu_fixed, ci);
                } else {
                    run_hu_i8(kb, 0, ci);
                    run_hu_i8(kb, 1, ci);
                }
                fold_ci(kb, ci);
            }
        } else if (act_b == 2) {
            run_trellis(std::integral_constant<int, 2>{});
        } else if (act_b == 3) {
            run_trellis(std::integral_constant<int, 3>{});
        } else if (act_b == 4) {
            run_trellis(std::integral_constant<int, 4>{});
        } else if (act_b == 5) {
            run_trellis(std::integral_constant<int, 5>{});
        } else if (act_b == 6) {
            run_trellis(std::integral_constant<int, 6>{});
        } else if (act_b == 7) {
            run_trellis(std::integral_constant<int, 7>{});
        }

        if (act_b < 8) barrier();
        uint32_t stride_b = 512u;
        if (a.M == 1) {
            stride_b = 64u;
            slm_block_store<float, 16>(static_cast<uint32_t>(tid) * 64u, acc.template select<16, 1>(0));
        } else if (a.M == 2) {
            stride_b = 128u;
            slm_block_store<float, 32>(static_cast<uint32_t>(tid) * 128u, acc.template select<32, 1>(0));
        } else if (a.M <= 4) {
            stride_b = 256u;
            slm_block_store<float, 64>(static_cast<uint32_t>(tid) * 256u, acc.template select<64, 1>(0));
        } else {
            slm_block_store<float, 128>(static_cast<uint32_t>(tid) * 512u, acc);
        }
        barrier();
        if (tid < a.M) {
            const simd<float, 16> rsc = eval_row_scale_vec16(c, col0, g256);
            const bool aligned_y =
                ((ldy & 15) == 0) && (y_f16 != nullptr    ? ((reinterpret_cast<uintptr_t>(y_f16) & 15u) == 0u)
                                      : y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u)
                                                          : ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u));
            for (int m = tid; m < a.M; m += kThreads) {
                const uint32_t m_off = static_cast<uint32_t>(m) * 64u;
                simd<float, 16> sum = slm_block_load<float, 16>(m_off);
#pragma unroll
                for (int t = 1; t < kThreads; ++t) {
                    sum += slm_block_load<float, 16>(static_cast<uint32_t>(t) * stride_b + m_off);
                }
                store_row16_mma(y_f32, y_bf16, y_f16, ldy, static_cast<uint32_t>(m), col0, c.N, aligned_y, a.add,
                                sum * rsc);
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

using Xmx128EsimdSmall8HetKw4Hu = IqrXmx128EsimdSmall8HetPairKernel<4, true>;
using Xmx128EsimdSmall8HetKw8 = IqrXmx128EsimdSmall8HetPairKernel<8, false>;
using Xmx128EsimdSmall8HetKw8Hu = IqrXmx128EsimdSmall8HetPairKernel<8, true>;

// Intel Xe1 (SIMD8 XMX, 128-GRF, 1D LSC only) Dense & Paired GEMM ESIMD Kernel (BM=64, BN=128, BK=128, 32 threads,
// 28 KiB SLM for B<8 / 24 KiB SLM for B==8, 0 B GRF spill across B=2..8 single & paired).
template<int B, int BM_, bool Paired = false, bool FAST = false>
struct IqrXmx8EsimdGemmKernel {
    static constexpr int BM = BM_;
    static_assert(BM == 64, "IqrXmx8EsimdGemmKernel supports BM=64");
    static_assert(!FAST || B < 8, "FAST specialization requires TrellisMad B<8");
    static constexpr int BN = 128;
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kThreads = 32; // 4 M-threads x 8 N-threads (16 rows x 16 cols per thread)
    static constexpr uint32_t kSaOff = 0u;
    static constexpr uint32_t kSaBytes = static_cast<uint32_t>(BM / 8) * 4u * 256u;  // 8 KiB
    static constexpr uint32_t kSbOff = kSaOff + kSaBytes;
    static constexpr uint32_t kSbBytes = static_cast<uint32_t>(BN / 8) * 4u * 256u;  // 16 KiB
    static constexpr uint32_t kSpOff = kSbOff + kSbBytes;
    static constexpr uint32_t kSpBytes = (B == 8) ? 0u : (static_cast<uint32_t>(kThreads) * 128u);  // 0 / 4 KiB
    static constexpr uint32_t kXsOff = kSpOff + kSpBytes;
    static constexpr int kXsChunk = 8;
    static constexpr uint32_t kXsBytes = static_cast<uint32_t>(kXsChunk) * static_cast<uint32_t>(BM) * 4u;  // 2 KiB
    static constexpr uint32_t kWsOff = kXsOff + kXsBytes;
    static constexpr int kWsChunk = 8;
    static constexpr uint32_t kWsBytes =
        (B == 8) ? (static_cast<uint32_t>(kWsChunk) * static_cast<uint32_t>(BN) * 2u) : 0u;  // 2 KiB / 0
    static constexpr uint32_t kLocal = kWsOff + kWsBytes;  // 28 KiB (B==8) / 30 KiB (B<8) (< 32 KiB -> 2 WGs/Xe-core)
    EsimdMmaArgs a;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MMA_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) pr;
#else
        using namespace mma_esimd;
        slm_init<kLocal>();

        DevCtx c = a.c;
        const int8_t* w8 = a.w8;
        float* y_f32 = a.y_f32;
        uint16_t* y_bf16 = a.y_bf16;
        uint16_t* y_f16 = a.y_f16;
        int64_t ldy = a.ldy;

        int n_tn = (static_cast<int>(c.N) + BN - 1) / BN;
        if constexpr (Paired) {
            n_tn = pr.n_tn0 + (static_cast<int>(pr.c1.N) + BN - 1) / BN;
        }
        const int n_tm = (a.M + BM - 1) / BM;
        const int gid = static_cast<int>(ndi.get_group(0));
        const int grp_sz = n_tm * kGrpN;
        const int g_idx = gid / grp_sz;
        const int rem = gid - g_idx * grp_sz;
        const int tn0 = g_idx * kGrpN;
        const int gn = (n_tn - tn0 < kGrpN) ? (n_tn - tn0) : kGrpN;
        const int tm = rem / gn;
        int tn_i = tn0 + (rem - tm * gn);
        if constexpr (Paired) {
            if (tn_i >= pr.n_tn0) {
                c = pr.c1;
                if (w8 != nullptr) w8 = pr.w8_1;
                y_f32 = pr.y1_f32;
                y_bf16 = pr.y1_bf16;
                y_f16 = pr.y1_f16;
                ldy = pr.ldy1;
                tn_i -= pr.n_tn0;
            }
        }
        const uint32_t tn = static_cast<uint32_t>(tn_i);
        const int t_base = tm * BM;
        if (t_base >= a.M || c.N == 0u) return;
        const uint32_t nrows = static_cast<uint32_t>((a.M - t_base < BM) ? (a.M - t_base) : BM);
        const int t = static_cast<int>(ndi.get_local_id(0));  // 0..31

        const int wm = t >> 3;  // 0..3 (16 rows each)
        const int wn = t & 7;   // 0..7 (16 cols each)
        const int row_base = wm * 16;
        const uint32_t my_r0 = static_cast<uint32_t>(t * 2);
        const uint32_t col0 = tn * 128u + static_cast<uint32_t>(wn * 16);
        const uint32_t col1 = col0 + 8u;
        const bool n0_live = FAST ? true : (col0 < c.N);
        const bool m_live = static_cast<uint32_t>(row_base) < nrows;

        const uint32_t sa_mt = static_cast<uint32_t>(t >> 2);  // 0..7
        const uint32_t sa_sub = static_cast<uint32_t>(t & 3);  // 0..3
        const int u = t >> 2;          // 0..7 (8 units of 16 cols x 128 K)
        const int q_u = t & 3;         // 0..3 (quarter of 32 virtual lanes)
        [[maybe_unused]] const uint32_t vl0 = static_cast<uint32_t>(q_u * 8);
        [[maybe_unused]] const uint32_t rt_u = tn * 8u + static_cast<uint32_t>(u);
        [[maybe_unused]] const bool u_live = FAST ? true : (rt_u * 16u < c.N);
        [[maybe_unused]] const uint32_t sb_lo_off = kSbOff + static_cast<uint32_t>((u * 2) * 4 + q_u) * 256u;
        [[maybe_unused]] const uint32_t sb_hi_off = kSbOff + static_cast<uint32_t>((u * 2 + 1) * 4 + q_u) * 256u;
        [[maybe_unused]] const uint32_t sp_my = kSpOff + static_cast<uint32_t>(t) * 128u;
        [[maybe_unused]] const uint32_t sp_src = kSpOff + static_cast<uint32_t>(t >= 4 ? (t - 4) : 0) * 128u;
        [[maybe_unused]] const bool p_from_slm =
            (B < 8) && (c.run_tiles > 1u) && (u > 0) && ((rt_u % c.run_tiles) != 0u);
        [[maybe_unused]] const bool p_ext = (B < 8) && (c.run_tiles > 1u) && !p_from_slm;
        [[maybe_unused]] const uint32_t rp_u =
            (B < 8 && c.run_tiles > 1u) ? ((rt_u % c.run_tiles == 0u) ? (rt_u + c.run_tiles - 1u) : (rt_u - 1u)) : 0u;

        [[maybe_unused]] const uint32_t i8_nb = static_cast<uint32_t>(u * 2 + ((t >> 1) & 1));
        [[maybe_unused]] const uint32_t i8_half_k = static_cast<uint32_t>(t & 1);
        [[maybe_unused]] const uint32_t i8_r0 = tn * 128u + i8_nb * 8u;
        [[maybe_unused]] const uint32_t i8_sb_off = kSbOff + (i8_nb * 4u + i8_half_k * 2u) * 256u;
        [[maybe_unused]] const auto* w8_u32 =
            reinterpret_cast<const uint32_t*>(w8 != nullptr ? w8 : reinterpret_cast<const int8_t*>(c.w_u32));

        const uint32_t st_mask = FAST ? 0xFFFFu : ((1u << c.state_bits) - 1u);
        const uint32_t a24 = c.mad_a24;
        const uint32_t mb = c.mad_b;
        const bool g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool unit_ws =
            FAST ? true : ((c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr));

        simd<float, 64> acc00 = 0.0f;
        simd<float, 64> acc01 = 0.0f;
        simd<float, 64> acc10 = 0.0f;
        simd<float, 64> acc11 = 0.0f;
        [[maybe_unused]] simd<float, 8> ws0 = 1.0f;
        [[maybe_unused]] simd<float, 8> ws1 = 1.0f;
        simd<float, 16> xs_cur = 0.0f;

        const bool act_g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const size_t my_xs_base0 = static_cast<size_t>(static_cast<uint32_t>(t_base) + my_r0) * static_cast<size_t>(xs_ngrp);
        const size_t my_xs_base1 =
            static_cast<size_t>(static_cast<uint32_t>(t_base) + my_r0 + 1u) * static_cast<size_t>(xs_ngrp);
        const bool xs_blk_ok =
            ((xs_ngrp & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(a.xs) & 15u) == 0u);
        const simd<uint32_t, kXsChunk> xs_sc_off =
            simd<uint32_t, kXsChunk>(kXsOff + my_r0 * 4u) + simd<uint32_t, kXsChunk>(0u, 256u);

        [[maybe_unused]] const bool use_sws_bf16 =
            (B == 8) && !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
            (c.kind == static_cast<uint32_t>(Kind::SignedI8));
        [[maybe_unused]] const bool use_sws_g256 = (B == 8) && g256;
        [[maybe_unused]] const uint32_t ws_r0 = tn * 128u + static_cast<uint32_t>(t) * 4u;
        [[maybe_unused]] const bool ws_bf16_blk_ok =
            use_sws_bf16 && ((c.nkb & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(c.scale) & 15u) == 0u);
        [[maybe_unused]] const simd<uint32_t, kWsChunk> ws_sc_off =
            simd<uint32_t, kWsChunk>(kWsOff + static_cast<uint32_t>(t) * 8u) + simd<uint32_t, kWsChunk>(0u, 256u);

        [[maybe_unused]] RawUnitNoP8<(B < 8 ? B : 2)> cur_r{};
        if constexpr (B < 8) {
            if (u_live && c.nkb > 0u) {
                fetch_unit_nop8<B>(c.w_u32, c.nkb, rt_u, 0u, vl0, cur_r);
                publish_p_to_slm8<B>(cur_r, sp_my);
            }
            barrier();
        }

        const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
        const uint32_t nb0 = static_cast<uint32_t>(wn * 2);

        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            simd<int, 32> raw_a0 = 0;
            simd<int, 32> raw_a1 = 0;
            if (my_r0 < nrows) {
                raw_a0 = block_load<int, 32>(
                    reinterpret_cast<const int*>(
                        a.xq + static_cast<size_t>(static_cast<uint32_t>(t_base) + my_r0) * static_cast<size_t>(c.K) +
                        k0),
                    properties{alignment<16>});
            }
            if (my_r0 + 1u < nrows) {
                raw_a1 = block_load<int, 32>(
                    reinterpret_cast<const int*>(
                        a.xq +
                        static_cast<size_t>(static_cast<uint32_t>(t_base) + my_r0 + 1u) * static_cast<size_t>(c.K) + k0),
                    properties{alignment<16>});
            }

            const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
            const bool load_xs_chunk =
                (!act_g256 || (kb & 1u) == 0u) && ((xs_g & static_cast<uint32_t>(kXsChunk - 1)) == 0u);
            if (load_xs_chunk) {
                simd<float, 2 * kXsChunk> xpair = 0.0f;
                if (xs_blk_ok && xs_g + static_cast<uint32_t>(kXsChunk) <= xs_ngrp) {
                    if (my_r0 < nrows) {
                        xpair.template select<kXsChunk, 1>(0) =
                            block_load<float, kXsChunk>(a.xs + my_xs_base0 + xs_g, properties{alignment<16>});
                    }
                    if (my_r0 + 1u < nrows) {
                        xpair.template select<kXsChunk, 1>(kXsChunk) =
                            block_load<float, kXsChunk>(a.xs + my_xs_base1 + xs_g, properties{alignment<16>});
                    }
                } else {
                    const uint32_t rem_g = (xs_g < xs_ngrp) ? (xs_ngrp - xs_g) : 0u;
                    const int lim = static_cast<int>((rem_g < static_cast<uint32_t>(kXsChunk)) ? rem_g : static_cast<uint32_t>(kXsChunk));
                    if (my_r0 < nrows) {
                        for (int j = 0; j < lim; ++j) xpair[j] = a.xs[my_xs_base0 + xs_g + static_cast<size_t>(j)];
                    }
                    if (my_r0 + 1u < nrows) {
                        for (int j = 0; j < lim; ++j) xpair[kXsChunk + j] = a.xs[my_xs_base1 + xs_g + static_cast<size_t>(j)];
                    }
                }
                exp::lsc_slm_scatter<float, 2>(xs_sc_off, xpair);
            }

            if constexpr (B == 8) {
                if (use_sws_bf16 && ((kb & 7u) == 0u)) {
                    const auto* s16 = static_cast<const uint16_t*>(c.scale);
                    simd<uint16_t, 8> s[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) s[j] = 0u;
                    if (ws_bf16_blk_ok && kb + 8u <= c.nkb && ws_r0 + 4u <= c.N) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const size_t off = static_cast<size_t>(ws_r0 + static_cast<uint32_t>(j)) *
                                                   static_cast<size_t>(c.nkb) +
                                               static_cast<size_t>(kb);
                            simd<uint32_t, 4> u = block_load<uint32_t, 4>(
                                reinterpret_cast<const uint32_t*>(s16 + off), properties{alignment<16>});
                            s[j] = u.template bit_cast_view<uint16_t>();
                        }
                    } else {
                        const int lim = static_cast<int>((c.nkb - kb < 8u) ? (c.nkb - kb) : 8u);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t rr = ws_r0 + static_cast<uint32_t>(j);
                            if (rr < c.N) {
                                const size_t off = static_cast<size_t>(rr) * static_cast<size_t>(c.nkb) + kb;
                                for (int m = 0; m < lim; ++m) s[j][m] = s16[off + static_cast<size_t>(m)];
                            }
                        }
                    }
                    simd<uint32_t, 16> wp;
                    wp.template select<8, 1>(0) = simd<uint32_t, 8>(s[0]) | (simd<uint32_t, 8>(s[1]) << 16u);
                    wp.template select<8, 1>(8) = simd<uint32_t, 8>(s[2]) | (simd<uint32_t, 8>(s[3]) << 16u);
                    exp::lsc_slm_scatter<uint32_t, 2>(ws_sc_off, wp);
                } else if (use_sws_g256 && ((kb & 1u) == 0u) && (((kb >> 1) & 7u) == 0u)) {
                    const uint32_t nkb256 = c.nkb >> 1;
                    const uint32_t g0 = kb >> 1;
                    const auto* s8 = static_cast<const uint8_t*>(c.scale);
                    simd<uint16_t, 8> s[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) s[j] = 0u;
                    const int lim = static_cast<int>((nkb256 - g0 < 8u) ? (nkb256 - g0) : 8u);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t rr = ws_r0 + static_cast<uint32_t>(j);
                        if (rr < c.N) {
                            const size_t off = static_cast<size_t>(rr) * static_cast<size_t>(nkb256) + g0;
                            for (int m = 0; m < lim; ++m) s[j][m] = static_cast<uint16_t>(s8[off + static_cast<size_t>(m)]);
                        }
                    }
                    simd<uint32_t, 16> wp;
                    wp.template select<8, 1>(0) = simd<uint32_t, 8>(s[0]) | (simd<uint32_t, 8>(s[1]) << 16u);
                    wp.template select<8, 1>(8) = simd<uint32_t, 8>(s[2]) | (simd<uint32_t, 8>(s[3]) << 16u);
                    exp::lsc_slm_scatter<uint32_t, 2>(ws_sc_off, wp);
                }
            }

            if constexpr (B < 8) {
                if (u_live) {
                    simd<uint32_t, 8> ext_p[4];
                    if (p_ext) fetch_p_only8<B>(c.w_u32, c.nkb, rp_u, kb, vl0, ext_p);
                    RawUnitVec8<B> rv = unpack_unit_nop8<B>(cur_r, p_from_slm, p_ext, sp_src, ext_p);
                    if constexpr (B <= 5) {
                        if (kb + 1u < c.nkb) fetch_unit_nop8<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, cur_r);
                    }
                    decode_trellis_vec8_to_sb_xe1<B, FAST>(rv, st_mask, a24, mb, sb_lo_off, sb_hi_off);
                } else {
                    const simd<uint32_t, 64> z = 0u;
                    slm_block_store<uint32_t, 64>(sb_lo_off, z);
                    slm_block_store<uint32_t, 64>(sb_hi_off, z);
                }
            } else {
                stage_i8_b_xe1(w8_u32, c.N, c.K, i8_r0, kb, i8_half_k, i8_sb_off);
            }

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                simd<int, 16> ap;
                ap.template select<8, 1>(0) = raw_a0.template select<8, 1>(p * 8);
                ap.template select<8, 1>(8) = raw_a1.template select<8, 1>(p * 8);
                slm_block_store<int, 16>(kSaOff + (sa_mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_sub * 64u, ap);
            }
            barrier();

            if (FAST || (m_live && n0_live)) {
                simd<int, 64> ci00 = 0;
                simd<int, 64> ci01 = 0;
                simd<int, 64> ci10 = 0;
                simd<int, 64> ci11 = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const simd<int, 64> m0 =
                        slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                    const simd<int, 64> m1 =
                        slm_block_load<int, 64>(kSaOff + ((mt0 + 1u) * 4u + static_cast<uint32_t>(p)) * 256u);
                    const simd<int, 64> b0 =
                        slm_block_load<int, 64>(kSbOff + (nb0 * 4u + static_cast<uint32_t>(p)) * 256u);
                    ci00 = dpas8_xe1(ci00, b0, m0);
                    ci10 = dpas8_xe1(ci10, b0, m1);
                    const simd<int, 64> b1 =
                        slm_block_load<int, 64>(kSbOff + ((nb0 + 1u) * 4u + static_cast<uint32_t>(p)) * 256u);
                    ci01 = dpas8_xe1(ci01, b1, m0);
                    ci11 = dpas8_xe1(ci11, b1, m1);
                }

                if (FAST || !g256 || (kb & 1u) == 0u) {
                    const uint32_t xs_slot = xs_g & static_cast<uint32_t>(kXsChunk - 1);
                    xs_cur = slm_block_load<float, 16>(kXsOff + xs_slot * 256u + static_cast<uint32_t>(row_base) * 4u);
                }
                if constexpr (FAST) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s0 = xs_cur[i];
                        const float s1 = xs_cur[8 + i];
                        acc00.template select<8, 1>(i * 8) += simd<float, 8>(ci00.template select<8, 1>(i * 8)) * s0;
                        acc01.template select<8, 1>(i * 8) += simd<float, 8>(ci01.template select<8, 1>(i * 8)) * s0;
                        acc10.template select<8, 1>(i * 8) += simd<float, 8>(ci10.template select<8, 1>(i * 8)) * s1;
                        acc11.template select<8, 1>(i * 8) += simd<float, 8>(ci11.template select<8, 1>(i * 8)) * s1;
                    }
                } else if (unit_ws) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s0 = xs_cur[i];
                        const float s1 = xs_cur[8 + i];
                        acc00.template select<8, 1>(i * 8) += simd<float, 8>(ci00.template select<8, 1>(i * 8)) * s0;
                        acc01.template select<8, 1>(i * 8) += simd<float, 8>(ci01.template select<8, 1>(i * 8)) * s0;
                        acc10.template select<8, 1>(i * 8) += simd<float, 8>(ci10.template select<8, 1>(i * 8)) * s1;
                        acc11.template select<8, 1>(i * 8) += simd<float, 8>(ci11.template select<8, 1>(i * 8)) * s1;
                    }
                } else {
                    if constexpr (B == 8) {
                        if (use_sws_bf16) {
                            simd<uint32_t, 8> wpack = slm_block_load<uint32_t, 8>(
                                kWsOff + (kb & 7u) * 256u + static_cast<uint32_t>(wn) * 32u);
                            simd<uint32_t, 8> u0, u1;
                            u0.template select<4, 2>(0) = wpack.template select<4, 1>(0) << 16u;
                            u0.template select<4, 2>(1) = wpack.template select<4, 1>(0) & 0xFFFF0000u;
                            u1.template select<4, 2>(0) = wpack.template select<4, 1>(4) << 16u;
                            u1.template select<4, 2>(1) = wpack.template select<4, 1>(4) & 0xFFFF0000u;
                            ws0 = u0.template bit_cast_view<float>();
                            ws1 = u1.template bit_cast_view<float>();
                        } else if (use_sws_g256) {
                            if ((kb & 1u) == 0u) {
                                simd<uint32_t, 8> wpack = slm_block_load<uint32_t, 8>(
                                    kWsOff + ((kb >> 1) & 7u) * 256u + static_cast<uint32_t>(wn) * 32u);
                                auto w16 = wpack.template bit_cast_view<uint16_t>();
                                ws0 = simd<float, 8>(w16.template select<8, 1>(0));
                                ws1 = simd<float, 8>(w16.template select<8, 1>(8));
                            }
                        } else if (!g256 || (kb & 1u) == 0u) {
                            ws0 = eval_fold_scale_vec8(c, col0, kb, g256);
                            ws1 = eval_fold_scale_vec8(c, col1, kb, g256);
                        }
                    } else if (!g256 || (kb & 1u) == 0u) {
                        ws0 = eval_fold_scale_vec8(c, col0, kb, g256);
                        ws1 = eval_fold_scale_vec8(c, col1, kb, g256);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s0 = xs_cur[i];
                        const float s1 = xs_cur[8 + i];
                        acc00.template select<8, 1>(i * 8) +=
                            simd<float, 8>(ci00.template select<8, 1>(i * 8)) * (ws0 * s0);
                        acc01.template select<8, 1>(i * 8) +=
                            simd<float, 8>(ci01.template select<8, 1>(i * 8)) * (ws1 * s0);
                        acc10.template select<8, 1>(i * 8) +=
                            simd<float, 8>(ci10.template select<8, 1>(i * 8)) * (ws0 * s1);
                        acc11.template select<8, 1>(i * 8) +=
                            simd<float, 8>(ci11.template select<8, 1>(i * 8)) * (ws1 * s1);
                    }
                }
            }

            if (kb + 1u < c.nkb) {
                if constexpr (B < 8) {
                    if (u_live) {
                        if constexpr (B > 5) fetch_unit_nop8<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, cur_r);
                        publish_p_to_slm8<B>(cur_r, sp_my);
                    }
                }
                barrier();
            }
        }

        if (m_live && n0_live) {
            const simd<float, 8> rsc0 =
                FAST ? block_load<float, 8>(static_cast<const float*>(c.scale) + col0, properties{alignment<16>})
                     : eval_row_scale_vec8(c, col0, g256);
            const simd<float, 8> rsc1 =
                FAST ? block_load<float, 8>(static_cast<const float*>(c.scale) + col1, properties{alignment<16>})
                     : eval_row_scale_vec8(c, col1, g256);
            const bool aligned_y =
                FAST ? true
                     : (((ldy & 7) == 0) &&
                        (y_f16 != nullptr    ? ((reinterpret_cast<uintptr_t>(y_f16) & 15u) == 0u)
                         : y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u)
                                             : ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u)));
            const bool fast_bf16 =
                (FAST && y_bf16 != nullptr) ||
                (!a.add && y_f16 == nullptr && y_bf16 != nullptr && aligned_y && col0 + 16u <= c.N);
            const bool fast_f32 =
                (FAST && y_bf16 == nullptr) ||
                (!a.add && y_f16 == nullptr && y_bf16 == nullptr && aligned_y && col0 + 16u <= c.N);
            if (fast_bf16) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t rr0 = static_cast<uint32_t>(row_base + i);
                    if (rr0 < nrows) {
                        const size_t off =
                            static_cast<size_t>(static_cast<uint32_t>(t_base) + rr0) * static_cast<size_t>(ldy) + col0;
                        simd<uint16_t, 16> h16;
                        h16.template select<8, 1>(0) = bf16_from_f32_8(acc00.template select<8, 1>(i * 8) * rsc0);
                        h16.template select<8, 1>(8) = bf16_from_f32_8(acc01.template select<8, 1>(i * 8) * rsc1);
                        block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                                 h16.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                    }
                    const uint32_t rr1 = static_cast<uint32_t>(row_base + 8 + i);
                    if (rr1 < nrows) {
                        const size_t off =
                            static_cast<size_t>(static_cast<uint32_t>(t_base) + rr1) * static_cast<size_t>(ldy) + col0;
                        simd<uint16_t, 16> h16;
                        h16.template select<8, 1>(0) = bf16_from_f32_8(acc10.template select<8, 1>(i * 8) * rsc0);
                        h16.template select<8, 1>(8) = bf16_from_f32_8(acc11.template select<8, 1>(i * 8) * rsc1);
                        block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                                 h16.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                    }
                }
            } else if (fast_f32) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t rr0 = static_cast<uint32_t>(row_base + i);
                    if (rr0 < nrows) {
                        const size_t off =
                            static_cast<size_t>(static_cast<uint32_t>(t_base) + rr0) * static_cast<size_t>(ldy) + col0;
                        block_store<float, 8>(y_f32 + off, acc00.template select<8, 1>(i * 8) * rsc0,
                                              properties{alignment<16>});
                        block_store<float, 8>(y_f32 + off + 8u, acc01.template select<8, 1>(i * 8) * rsc1,
                                              properties{alignment<16>});
                    }
                    const uint32_t rr1 = static_cast<uint32_t>(row_base + 8 + i);
                    if (rr1 < nrows) {
                        const size_t off =
                            static_cast<size_t>(static_cast<uint32_t>(t_base) + rr1) * static_cast<size_t>(ldy) + col0;
                        block_store<float, 8>(y_f32 + off, acc10.template select<8, 1>(i * 8) * rsc0,
                                              properties{alignment<16>});
                        block_store<float, 8>(y_f32 + off + 8u, acc11.template select<8, 1>(i * 8) * rsc1,
                                              properties{alignment<16>});
                    }
                }
            } else if constexpr (!FAST) {
#pragma nounroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t rr0 = static_cast<uint32_t>(row_base + i);
                    if (rr0 < nrows) {
                        const uint32_t tok0 = static_cast<uint32_t>(t_base) + rr0;
                        store_row16_pair_mma_xe1(y_f32, y_bf16, y_f16, ldy, tok0, col0, c.N, aligned_y, a.add,
                                                 acc00.template select<8, 1>(i * 8) * rsc0,
                                                 acc01.template select<8, 1>(i * 8) * rsc1);
                    }
                    const uint32_t rr1 = static_cast<uint32_t>(row_base + 8 + i);
                    if (rr1 < nrows) {
                        const uint32_t tok1 = static_cast<uint32_t>(t_base) + rr1;
                        store_row16_pair_mma_xe1(y_f32, y_bf16, y_f16, ldy, tok1, col0, c.N, aligned_y, a.add,
                                                 acc10.template select<8, 1>(i * 8) * rsc0,
                                                 acc11.template select<8, 1>(i * 8) * rsc1);
                    }
                }
            }
        }
#endif
    }
};

template<int B> using Xmx8Esimd64 = IqrXmx8EsimdGemmKernel<B, 64, false, false>;
template<int B> using Xmx8Esimd64Fast = IqrXmx8EsimdGemmKernel<B, 64, false, true>;
template<int B> using Xmx8Esimd64Pair = IqrXmx8EsimdGemmKernel<B, 64, true, false>;
template<int B> using Xmx8Esimd64PairFast = IqrXmx8EsimdGemmKernel<B, 64, true, true>;

// ============================================================================
// 2. NVIDIA sm_80+ mma.sync.m16n8k32
// ============================================================================

/// Exact int32 -> float32 for |d| < 2^22 (holds for one K=128 int8 dot product: max 128*128*127 = 2,080,768 < 2^21).
/// Uses 2 full-rate ALU/FP32 instructions instead of NVIDIA Ada/Ampere's quarter-rate XU I2F pipe.
[[maybe_unused]] inline float nv_exact_float(int32_t d) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(d) + 0x4B400000u) - 12582912.0f;
}

struct IqrNvProbe {
    int* out;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_global_linear_id() == 0) {
#if STRATA_NV_MMA
            *out = 1;
#else
            *out = 0;
#endif
        }
    }
};

template<int B, bool TWO_NB, bool VHEAD, bool Paired = false>
struct IqrNvSmallKernel {
    static constexpr int KW = 4;
    static constexpr int kLanes = KW * 32;
    static constexpr int NB = TWO_NB ? 2 : 1;
    static constexpr int kTrLd = 36;
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kLocal = KW * kTrDwords * 4;
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        MmaArgs a = a_in;
        const uint32_t rt = unpack_tile_16<Paired>(a, pr, static_cast<uint32_t>(it.get_group(0)));
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gi = lane >> 2;
        const int tig = lane & 3;
        const uint32_t row0 = rt * 16u;
        const uint32_t r0 = row0 + static_cast<uint32_t>(gi);
        const uint32_t r1 = r0 + 8u;

        auto* base_u32 = reinterpret_cast<uint32_t*>(a.lm.template get_multi_ptr<sycl::access::decorated::no>().get());
        uint32_t* s_tr = base_u32 + static_cast<size_t>(sgid) * kTrDwords;

        constexpr int kMgG = is_madg_b(B) ? madg_g_of(B) : 4;
        constexpr int kMgK = is_madg_b(B) ? madg_k_of(B) : 5;
        float acc[NB][4] = {};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r{};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r{};
        [[maybe_unused]] MadgRawUnit<kMgG, kMgK> cur_m{};
        [[maybe_unused]] MadgRawUnit<kMgG, kMgK> nxt_m{};
        [[maybe_unused]] std::conditional_t<B == 8, u32x4, uint8_t> cur_i8[B == 8 ? 4 : 1];
        if constexpr (B < 8) {
            cur_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                        static_cast<uint32_t>(lane), static_cast<uint32_t>(sgid) < a.c.nkb);
        } else if constexpr (is_madg_b(B)) {
            cur_m = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                                static_cast<uint32_t>(lane), static_cast<uint32_t>(sgid) < a.c.nkb);
        } else if constexpr (B == 8) {
            const auto* w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
            const int dr = lane >> 3;
            const int c16 = lane & 7;
            const bool live0 = static_cast<uint32_t>(sgid) < a.c.nkb;
            const size_t k0 = static_cast<size_t>(sgid) * kBlockK + static_cast<size_t>(c16) * 16u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t rr = row0 + static_cast<uint32_t>(i * 4 + dr);
                cur_i8[i] = (live0 && rr < a.c.N)
                                ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(rr) * static_cast<size_t>(a.c.K) + k0)
                                : u32x4{0u, 0u, 0u, 0u};
            }
        }

        for (uint32_t kb = static_cast<uint32_t>(sgid); kb < a.c.nkb; kb += static_cast<uint32_t>(KW)) {
            if constexpr (B < 8) {
                if (kb + static_cast<uint32_t>(KW) < a.c.nkb) {
                    nxt_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                static_cast<uint32_t>(lane), true);
                }
                decode_raw_to_str32<B, kTrLd>(cur_r, a.c, lane, s_tr);
                cur_r = nxt_r;
            } else if constexpr (is_madg_b(B)) {
                if (kb + static_cast<uint32_t>(KW) < a.c.nkb) {
                    nxt_m = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt,
                                                        kb + static_cast<uint32_t>(KW), static_cast<uint32_t>(lane),
                                                        true);
                }
                decode_madg_raw_to_str32<kMgG, kMgK, kTrLd>(cur_m, a.c, lane, s_tr);
                cur_m = nxt_m;
            } else if constexpr (B == 8) {
                const auto* w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
                const int dr = lane >> 3;
                const int c16 = lane & 7;
                const bool has_nxt = (kb + static_cast<uint32_t>(KW)) < a.c.nkb;
                const size_t k_nxt =
                    static_cast<size_t>(kb + static_cast<uint32_t>(KW)) * kBlockK + static_cast<size_t>(c16) * 16u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r_loc = i * 4 + dr;
                    const uint32_t rr = row0 + static_cast<uint32_t>(r_loc);
                    const u32x4 nxt_v =
                        (has_nxt && rr < a.c.N)
                            ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(rr) * static_cast<size_t>(a.c.K) + k_nxt)
                            : u32x4{0u, 0u, 0u, 0u};
                    const u32x4 v = cur_i8[i];
                    uint32_t* dst =
                        s_tr + static_cast<size_t>(r_loc) * static_cast<size_t>(kTrLd) + static_cast<size_t>(c16) * 4u;
                    dst[0] = v[0];
                    dst[1] = v[1];
                    dst[2] = v[2];
                    dst[3] = v[3];
                    cur_i8[i] = nxt_v;
                }
            } else {
                decode_unit_to_str32<B, kTrLd>(a.c, rt, kb, lane, s_tr);
            }
            sycl::group_barrier(sg);

            int dh[NB][4] = {};
            int dl[VHEAD ? NB : 1][4] = {};
            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(4 * tig);

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t af[4];
                xe::nv::ldsm4(af, xe::nv::smem_addr(s_tr + static_cast<size_t>(lane & 15) * kTrLd +
                                                    static_cast<size_t>(2 * p + (lane >> 4)) * 4u));
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int tok = 8 * nb + gi;
                    uint32_t b0 = 0u;
                    uint32_t b1 = 0u;
                    if (tok < a.M) {
                        const int8_t* xp = a.xq + static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) + k0 +
                                           static_cast<size_t>(p * 32);
                        b0 = *reinterpret_cast<const uint32_t*>(xp);
                        b1 = *reinterpret_cast<const uint32_t*>(xp + 16);
                    }
                    xe::nv::mma_s8(dh[nb], af, b0, b1);
                    if constexpr (VHEAD) {
                        uint32_t bl0 = 0u;
                        uint32_t bl1 = 0u;
                        if (tok < a.M) {
                            const int8_t* xpl = a.xq_lo + static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) + k0 +
                                                static_cast<size_t>(p * 32);
                            bl0 = *reinterpret_cast<const uint32_t*>(xpl);
                            bl1 = *reinterpret_cast<const uint32_t*>(xpl + 16);
                        }
                        xe::nv::mma_s8(dl[nb], af, bl0, bl1);
                    }
                }
            }

            const float ws0 = (r0 < a.c.N) ? eval_fold_scale_dyn(a.c, r0, kb) : 0.0f;
            const float ws1 = (r1 < a.c.N) ? eval_fold_scale_dyn(a.c, r1, kb) : 0.0f;
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const int t0 = 8 * nb + 2 * tig;
                const int t1 = t0 + 1;
                if (t0 < a.M) {
                    const float as0 = eval_act_scale(a, t0, kb);
                    const float d0 =
                        VHEAD ? (128.0f * nv_exact_float(dh[nb][0]) + nv_exact_float(dl[nb][0]))
                              : nv_exact_float(dh[nb][0]);
                    const float d2 =
                        VHEAD ? (128.0f * nv_exact_float(dh[nb][2]) + nv_exact_float(dl[nb][2]))
                              : nv_exact_float(dh[nb][2]);
                    acc[nb][0] = sycl::fma(d0, ws0 * as0, acc[nb][0]);
                    acc[nb][2] = sycl::fma(d2, ws1 * as0, acc[nb][2]);
                }
                if (t1 < a.M) {
                    const float as1 = eval_act_scale(a, t1, kb);
                    const float d1 =
                        VHEAD ? (128.0f * nv_exact_float(dh[nb][1]) + nv_exact_float(dl[nb][1]))
                              : nv_exact_float(dh[nb][1]);
                    const float d3 =
                        VHEAD ? (128.0f * nv_exact_float(dh[nb][3]) + nv_exact_float(dl[nb][3]))
                              : nv_exact_float(dh[nb][3]);
                    acc[nb][1] = sycl::fma(d1, ws0 * as1, acc[nb][1]);
                    acc[nb][3] = sycl::fma(d3, ws1 * as1, acc[nb][3]);
                }
            }
        }

        sycl::group_barrier(grp);
        auto* s_red = reinterpret_cast<float*>(base_u32);
        constexpr int kMMax = NB * 8;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int t0 = 8 * nb + 2 * tig;
            const int t1 = t0 + 1;
            s_red[static_cast<size_t>((sgid * kMMax + t0) * 16 + gi)] = acc[nb][0];
            s_red[static_cast<size_t>((sgid * kMMax + t0) * 16 + gi + 8)] = acc[nb][2];
            s_red[static_cast<size_t>((sgid * kMMax + t1) * 16 + gi)] = acc[nb][1];
            s_red[static_cast<size_t>((sgid * kMMax + t1) * 16 + gi + 8)] = acc[nb][3];
        }
        sycl::group_barrier(grp);

        const int tid = static_cast<int>(it.get_local_id(0));
        for (int idx = tid; idx < kMMax * 16; idx += kLanes) {
            const int tok = idx >> 4;
            const int r_loc = idx & 15;
            if (tok < a.M) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KW; ++w) {
                    sum += s_red[static_cast<size_t>((w * kMMax + tok) * 16 + r_loc)];
                }
                store_out(a, tok, row0 + static_cast<uint32_t>(r_loc), sum);
            }
        }
#else
        (void) it;
#endif
    }
};

template<int B, int NB, bool VHEAD>
struct IqrNvPrefillKernel {
    static constexpr int kLanes = 128;
    static constexpr int BN = 64;
    static constexpr int BM = NB * 8;
    static constexpr int kTrLd = 36;
    static constexpr int kTrBytes = 4 * 16 * kTrLd * 4;
    static constexpr int kStageBytes = BM * kBlockK * (VHEAD ? 2 : 1);
    static constexpr int kLocal = kTrBytes + 2 * kStageBytes;
    MmaArgs a;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gi = lane >> 2;
        const int tig = lane & 3;

        const int n_tn = (static_cast<int>(a.c.N) + BN - 1) / BN;
        const int n_tm = (a.M + BM - 1) / BM;
        const int gid = static_cast<int>(it.get_group(0));
        const int grp_sz = n_tm * kGrpN;
        const int g_idx = gid / grp_sz;
        const int rem = gid - g_idx * grp_sz;
        const int tn0 = g_idx * kGrpN;
        const int gn = sycl::min(kGrpN, n_tn - tn0);
        const int tm = rem / gn;
        const int tn = tn0 + (rem - tm * gn);

        const int t_base = tm * BM;
        const uint32_t rt = static_cast<uint32_t>(tn * 4 + sgid);
        const uint32_t row0 = rt * 16u;
        const uint32_t r0 = row0 + static_cast<uint32_t>(gi);
        const uint32_t r1 = r0 + 8u;
        const bool sg_live = (row0 < a.c.N);

        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tr = reinterpret_cast<uint32_t*>(base_u8) + static_cast<size_t>(sgid) * (size_t{16} * static_cast<size_t>(kTrLd));
        int8_t* s_xq_base = reinterpret_cast<int8_t*>(base_u8 + kTrBytes);

        constexpr int kChunks = (BM * kBlockK) / 16;
        auto issue_xq = [&](uint32_t kb, int stage) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            int8_t* dst_hi = s_xq_base + static_cast<size_t>(stage) * kStageBytes;
            int8_t* dst_lo = dst_hi + (VHEAD ? (BM * kBlockK) : 0);
#pragma unroll
            for (int c = lid; c < kChunks; c += kLanes) {
                const int rr = c >> 3;
                const int c16 = c & 7;
                const int swz = c16 ^ (rr & 7);
                const int tok = t_base + rr;
                const bool ok = tok < a.M;
                const size_t off = ok ? (static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) + k0 +
                                         static_cast<size_t>(c16) * 16u)
                                      : 0u;
                xe::nv::cp_async_cg(dst_hi + static_cast<size_t>(rr * kBlockK + swz * 16), a.xq + off, ok);
                if constexpr (VHEAD) {
                    xe::nv::cp_async_cg(dst_lo + static_cast<size_t>(rr * kBlockK + swz * 16), a.xq_lo + off, ok);
                }
            }
            xe::nv::cp_async_commit();
        };

        float acc[NB][4] = {};
        issue_xq(0u, 0);
        xe::nv::cp_async_wait<0>();
        sycl::group_barrier(grp);

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            const int stage = static_cast<int>(kb & 1u);
            if (kb + 1u < a.c.nkb) issue_xq(kb + 1u, stage ^ 1);

            if (sg_live) {
                decode_unit_to_str32<B, kTrLd>(a.c, rt, kb, lane, s_tr);
                sycl::group_barrier(sg);

                const int8_t* s_hi = s_xq_base + static_cast<size_t>(stage) * kStageBytes;
                const int8_t* s_lo = s_hi + (VHEAD ? (BM * kBlockK) : 0);
                int dh[NB][4] = {};
                int dl[VHEAD ? NB : 1][4] = {};

                const int l_row = lane & 15;
                const int l_hi = lane >> 4;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t af[4];
                    xe::nv::ldsm4(af, xe::nv::smem_addr(s_tr + static_cast<size_t>(l_row) * kTrLd +
                                                        static_cast<size_t>(2 * p + l_hi) * 4u));
                    const int col_c = 2 * p + l_hi;
#pragma unroll
                    for (int np = 0; np < NB / 2; ++np) {
                        const int rr = np * 16 + l_row;
                        const int swz = col_c ^ (rr & 7);
                        uint32_t bf[4];
                        xe::nv::ldsm4(bf, xe::nv::smem_addr(s_hi + static_cast<size_t>(rr * kBlockK + swz * 16)));
                        xe::nv::mma_s8(dh[2 * np + 0], af, bf[0], bf[2]);
                        xe::nv::mma_s8(dh[2 * np + 1], af, bf[1], bf[3]);
                        if constexpr (VHEAD) {
                            uint32_t bfl[4];
                            xe::nv::ldsm4(bfl, xe::nv::smem_addr(s_lo + static_cast<size_t>(rr * kBlockK + swz * 16)));
                            xe::nv::mma_s8(dl[2 * np + 0], af, bfl[0], bfl[2]);
                            xe::nv::mma_s8(dl[2 * np + 1], af, bfl[1], bfl[3]);
                        }
                    }
                }

                const float ws0 = (r0 < a.c.N) ? eval_fold_scale_dyn(a.c, r0, kb) : 0.0f;
                const float ws1 = (r1 < a.c.N) ? eval_fold_scale_dyn(a.c, r1, kb) : 0.0f;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int t0 = t_base + 8 * nb + 2 * tig;
                    const int t1 = t0 + 1;
                    if (t0 < a.M) {
                        const float as0 = eval_act_scale(a, t0, kb);
                        const float d0 =
                            VHEAD ? (128.0f * nv_exact_float(dh[nb][0]) + nv_exact_float(dl[nb][0]))
                                  : nv_exact_float(dh[nb][0]);
                        const float d2 =
                            VHEAD ? (128.0f * nv_exact_float(dh[nb][2]) + nv_exact_float(dl[nb][2]))
                                  : nv_exact_float(dh[nb][2]);
                        acc[nb][0] = sycl::fma(d0, ws0 * as0, acc[nb][0]);
                        acc[nb][2] = sycl::fma(d2, ws1 * as0, acc[nb][2]);
                    }
                    if (t1 < a.M) {
                        const float as1 = eval_act_scale(a, t1, kb);
                        const float d1 =
                            VHEAD ? (128.0f * nv_exact_float(dh[nb][1]) + nv_exact_float(dl[nb][1]))
                                  : nv_exact_float(dh[nb][1]);
                        const float d3 =
                            VHEAD ? (128.0f * nv_exact_float(dh[nb][3]) + nv_exact_float(dl[nb][3]))
                                  : nv_exact_float(dh[nb][3]);
                        acc[nb][1] = sycl::fma(d1, ws0 * as1, acc[nb][1]);
                        acc[nb][3] = sycl::fma(d3, ws1 * as1, acc[nb][3]);
                    }
                }
            }
            if (kb + 1u < a.c.nkb) {
                xe::nv::cp_async_wait<0>();
                sycl::group_barrier(grp);
            }
        }

        if (sg_live) {
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const int t0 = t_base + 8 * nb + 2 * tig;
                const int t1 = t0 + 1;
                store_out(a, t0, r0, acc[nb][0]);
                store_out(a, t0, r1, acc[nb][2]);
                store_out(a, t1, r0, acc[nb][1]);
                store_out(a, t1, r1, acc[nb][3]);
            }
        }
#else
        (void) it;
#endif
    }
};

template<int BM, int BN>
[[maybe_unused]] inline float nv_load_one_scale(const MmaArgs& a, int lid, int t_base, int n_base, bool row_only_scale,
                                                bool g256, bool bf16_g128_i8, bool bf16_g128_tiled,
                                                uint32_t grp_k) noexcept {
    if (lid < BM) {
        const int ts = t_base + lid;
        const size_t xs_stride = static_cast<size_t>(g256 ? (a.c.nkb >> 1) : a.c.nkb);
        return (ts < a.M) ? a.xs[static_cast<size_t>(ts) * xs_stride + grp_k] : 0.0f;
    }
    if (!row_only_scale && lid < BM + BN) {
        const int nw = lid - BM;
        const uint32_t rw = static_cast<uint32_t>(n_base + nw);
        if (rw >= a.c.N) return 0.0f;
        if (g256) {
            return static_cast<float>(
                static_cast<const uint8_t*>(a.c.scale)[static_cast<size_t>(rw) * (a.c.nkb >> 1) + grp_k]);
        }
        if (bf16_g128_i8) {
            return dev_f32_from_bf16(
                static_cast<const uint16_t*>(a.c.scale)[static_cast<size_t>(rw) * a.c.nkb + grp_k]);
        }
        if (bf16_g128_tiled) {
            const size_t tb = (static_cast<size_t>(rw >> 4) * a.c.nkb + grp_k) * 16u;
            return dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale)[tb + (rw & 15u)]);
        }
        return eval_fold_scale_dyn(a.c, rw, grp_k);
    }
    return 0.0f;
}

template<int BM, int BN>
[[maybe_unused]] inline void nv_store_one_scale(int lid, bool row_only_scale, float val, float* s_xs_dst,
                                                float* s_ws_dst) noexcept {
    if (lid < BM) s_xs_dst[lid] = val;
    else if (!row_only_scale && lid < BM + BN) s_ws_dst[lid - BM] = val;
}

template<int BM, int BN>
[[maybe_unused]] inline void nv_stage_scales(const MmaArgs& a, int lid, int t_base, int n_base, bool row_only_scale,
                                             bool g256, bool bf16_g128_i8, bool bf16_g128_tiled, uint32_t grp_k,
                                             float* s_xs_dst, float* s_ws_dst) noexcept {
    const float v =
        nv_load_one_scale<BM, BN>(a, lid, t_base, n_base, row_only_scale, g256, bf16_g128_i8, bf16_g128_tiled, grp_k);
    nv_store_one_scale<BM, BN>(lid, row_only_scale, v, s_xs_dst, s_ws_dst);
}

template<int BM, int BN>
[[maybe_unused]] inline void nv_flush_acc_from_smem(const float* xs_c, const float* ws_c, int wm, int wn, int gi,
                                                    int tig, bool row_only_scale, int (&d)[2][4][4],
                                                    float (&acc)[2][4][4]) noexcept {
    float ws0[2], ws1[2];
    if (!row_only_scale) {
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const int c0 = wn * 32 + nr * 16 + gi;
            ws0[nr] = ws_c[c0];
            ws1[nr] = ws_c[c0 + 8];
        }
    }
#pragma unroll
    for (int mr = 0; mr < 4; ++mr) {
        const int r0 = wm * 32 + mr * 8 + 2 * tig;
        const float as0 = xs_c[r0];
        const float as1 = xs_c[r0 + 1];
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const float m0 = row_only_scale ? as0 : (ws0[nr] * as0);
            const float m1 = row_only_scale ? as1 : (ws0[nr] * as1);
            const float m2 = row_only_scale ? as0 : (ws1[nr] * as0);
            const float m3 = row_only_scale ? as1 : (ws1[nr] * as1);
            acc[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), m0, acc[nr][mr][0]);
            acc[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), m2, acc[nr][mr][2]);
            acc[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), m1, acc[nr][mr][1]);
            acc[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), m3, acc[nr][mr][3]);
            d[nr][mr][0] = d[nr][mr][1] = d[nr][mr][2] = d[nr][mr][3] = 0;
        }
    }
}

/// High-throughput NVIDIA sm_80+ tiled INT8 GEMM (BM=64, BN=128, BK=64, 8 warps = 256 threads, 3-stage cp.async +
/// double-buffered SMEM scales 38400 B -> 2 CTAs/SM, ldmatrix.x4 shared loads, exact_float) over pre-decoded or native
/// int8_t W[N, K].
template<bool Paired = false>
struct IqrNvI8GemmKernel {
    static constexpr int BM = 64;
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = 64;
    static constexpr int kStages = 3;
    static constexpr int kLanes = 256;       // 8 warps: 2 M-warps (32 tok) x 4 N-warps (32 rows)
    [[maybe_unused]] static constexpr int kSaBytes = BM * BK;  // 4096 B
    [[maybe_unused]] static constexpr int kSbBytes = BN * BK;  // 8192 B
    [[maybe_unused]] static constexpr int kStageBytes = kSaBytes + kSbBytes;  // 12288 B
    [[maybe_unused]] static constexpr int kScaleBytes = (2 * BM + 2 * BN) * 4;  // 1536 B
    static constexpr int kLocal = kStages * kStageBytes + kScaleBytes;          // 38400 B (2 WGs/SM on sm_89)
    static_assert(kLocal >= BM * 136 * 2, "26112 B SMEM fits 64x128 16-bit epilogue");
    static_assert(kLocal >= (BM / 2) * 132 * 4, "26112 B SMEM fits 2-pass 32x128 FP32 epilogue");
    MmaArgs a_in;
    const int8_t* w8_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        MmaArgs a = a_in;
        const int8_t* w8 = w8_in;
        const auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int warp = lid >> 5;
        const int lane = lid & 31;
        const int wm = warp >> 2;
        const int wn = warp & 3;
        const int gi = lane >> 2;
        const int tig = lane & 3;
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);
        if (a.c.nkb == 0u) return;

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kStages * kStageBytes);
        float* s_ws = s_xs + 2 * BM;

        const int ld_r = lid >> 2;
        const int ld_c16 = lid & 3;
        const int ld_swz = ld_c16 ^ ((ld_r >> 1) & 3);
        const int ld_tok = t_base + ld_r;
        const bool a_ok = ld_tok < a.M;
        const int ld_n0 = n_base + ld_r;
        const int ld_n1 = ld_n0 + 64;
        const bool b0_ok = ld_n0 < static_cast<int>(a.c.N);
        const bool b1_ok = ld_n1 < static_cast<int>(a.c.N);

        auto issue_stage = [&](uint32_t step, int stage) {
            const size_t k0 = static_cast<size_t>(step) * BK + static_cast<size_t>(ld_c16) * 16u;
            uint8_t* st = base_u8 + static_cast<size_t>(stage) * kStageBytes;
            uint8_t* sA = st;
            uint8_t* sB = st + kSaBytes;
            xe::nv::cp_async_cg(sA + static_cast<size_t>(ld_r * BK + ld_swz * 16),
                                a_ok ? (a.xq + static_cast<size_t>(ld_tok) * static_cast<size_t>(a.c.K) + k0) : a.xq,
                                a_ok);
            xe::nv::cp_async_cg(sB + static_cast<size_t>(ld_r * BK + ld_swz * 16),
                                b0_ok ? (w8 + static_cast<size_t>(ld_n0) * static_cast<size_t>(a.c.K) + k0) : w8, b0_ok);
            xe::nv::cp_async_cg(sB + static_cast<size_t>((ld_r + 64) * BK + ld_swz * 16),
                                b1_ok ? (w8 + static_cast<size_t>(ld_n1) * static_cast<size_t>(a.c.K) + k0) : w8, b1_ok);
            xe::nv::cp_async_commit();
        };

        float acc[2][4][4] = {};
        int d[2][4][4] = {};
        const uint32_t n_steps = a.c.nkb * 2u;
        const bool row_only_scale =
            (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && a.c.scale2 == nullptr);
        const bool g256 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((a.c.nkb & 1u) == 0u) && (a.c.scale2 != nullptr);
        const bool bf16_g128_i8 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                  (a.c.kind == static_cast<uint32_t>(Kind::SignedI8));
        const bool bf16_g128_tiled = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                     (a.c.kind != static_cast<uint32_t>(Kind::SignedI8));
        const uint32_t flush_mask = g256 ? 3u : 1u;
        const uint32_t flush_len = flush_mask + 1u;
        issue_stage(0u, 0);
        if (1u < n_steps) issue_stage(1u, 1);
        nv_stage_scales<BM, BN>(a, lid, t_base, n_base, row_only_scale, g256, bf16_g128_i8, bf16_g128_tiled, 0u, s_xs,
                                s_ws);

        for (uint32_t step = 0u; step < n_steps; ++step) {
            const int stage = static_cast<int>(step % kStages);
            if (step + 1u < n_steps) xe::nv::cp_async_wait<1>();
            else xe::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            if (step + 2u < n_steps) issue_stage(step + 2u, static_cast<int>((step + 2u) % kStages));
            if ((step & flush_mask) == 0u && (step + flush_len < n_steps)) {
                const uint32_t nxt_grp = g256 ? ((step >> 2) + 1u) : ((step >> 1) + 1u);
                const int nxt_sbuf = static_cast<int>(nxt_grp & 1u);
                nv_stage_scales<BM, BN>(a, lid, t_base, n_base, row_only_scale, g256, bf16_g128_i8, bf16_g128_tiled,
                                        nxt_grp, s_xs + static_cast<size_t>(nxt_sbuf) * BM,
                                        s_ws + static_cast<size_t>(nxt_sbuf) * BN);
            }

            const uint8_t* st = base_u8 + static_cast<size_t>(stage) * kStageBytes;
            const uint8_t* sA = st;
            const uint8_t* sB = st + kSaBytes;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const int br = wn * 32 + nr * 16 + l_row;
                    const int sw = col_c ^ ((br >> 1) & 3);
                    xe::nv::ldsm4(af[nr], xe::nv::smem_addr(sB + static_cast<size_t>(br * BK + sw * 16)));
                }
#pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    const int ar = wm * 32 + mp * 16 + l_row;
                    const int sw = col_c ^ ((ar >> 1) & 3);
                    uint32_t bf[4];
                    xe::nv::ldsm4(bf, xe::nv::smem_addr(sA + static_cast<size_t>(ar * BK + sw * 16)));
                    xe::nv::mma_s8(d[0][2 * mp + 0], af[0], bf[0], bf[2]);
                    xe::nv::mma_s8(d[1][2 * mp + 0], af[1], bf[0], bf[2]);
                    xe::nv::mma_s8(d[0][2 * mp + 1], af[0], bf[1], bf[3]);
                    xe::nv::mma_s8(d[1][2 * mp + 1], af[1], bf[1], bf[3]);
                }
            }

            if ((step & flush_mask) == flush_mask) {
                const uint32_t grp_k = g256 ? (step >> 2) : (step >> 1);
                const int sbuf = static_cast<int>(grp_k & 1u);
                nv_flush_acc_from_smem<BM, BN>(s_xs + static_cast<size_t>(sbuf) * BM,
                                               s_ws + static_cast<size_t>(sbuf) * BN, wm, wn, gi, tig, row_only_scale,
                                               d, acc);
            }
        }

        // ---- Coalesced 128-bit SMEM-transposed epilogue (reuses dead 36 KiB sA/sB SMEM) ----
        if (a.row_ids != nullptr) {
#pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + nr * 16 + gi);
                const uint32_t r1 = r0 + 8u;
                const float rsc0 =
                    (g256 && r0 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r0]) : 1.0f;
                const float rsc1 =
                    (g256 && r1 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r1]) : 1.0f;
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    store_out(a, t0, r0, acc[nr][mr][0] * rsc0);
                    store_out(a, t0, r1, acc[nr][mr][2] * rsc1);
                    store_out(a, t1, r0, acc[nr][mr][1] * rsc0);
                    store_out(a, t1, r1, acc[nr][mr][3] * rsc1);
                }
            }
            return;
        }

        sycl::group_barrier(grp);
        float rsc0[2], rsc1[2];
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + nr * 16 + gi);
            const uint32_t r1 = r0 + 8u;
            if (bf16_g128_i8 || bf16_g128_tiled) {
                rsc0[nr] = (r0 < a.c.N) ? 1.0f : 0.0f;
                rsc1[nr] = (r1 < a.c.N) ? 1.0f : 0.0f;
            } else if (g256) {
                rsc0[nr] = (r0 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r0]) : 0.0f;
                rsc1[nr] = (r1 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r1]) : 0.0f;
            } else {
                rsc0[nr] = (r0 < a.c.N) ? eval_row_scale_dyn(a.c, r0) : 0.0f;
                rsc1[nr] = (r1 < a.c.N) ? eval_row_scale_dyn(a.c, r1) : 0.0f;
            }
        }

        if (a.y_bf16 != nullptr || a.y_f16 != nullptr) {
            constexpr int kEpiLd = 136;  // 64 * 136 * 2 = 17408 B <= 26112 B, bank-conflict free
            const bool is_f16 = (a.y_f16 != nullptr);
            uint16_t* y_dst = is_f16 ? a.y_f16 : a.y_bf16;
            auto* s_out16 = reinterpret_cast<uint16_t*>(base_u8);
            auto cvt16 = [&](float v) noexcept -> uint16_t {
                return is_f16 ? dev_hf_sat_bits(v) : dev_bf16_from_f32(v);
            };
#pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                const int c0 = wn * 32 + nr * 16 + gi;
                const int c1 = c0 + 8;
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int rr0 = wm * 32 + mr * 8 + 2 * tig;
                    const int rr1 = rr0 + 1;
                    s_out16[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c0)] =
                        cvt16(acc[nr][mr][0] * rsc0[nr]);
                    s_out16[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c1)] =
                        cvt16(acc[nr][mr][2] * rsc1[nr]);
                    s_out16[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c0)] =
                        cvt16(acc[nr][mr][1] * rsc0[nr]);
                    s_out16[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c1)] =
                        cvt16(acc[nr][mr][3] * rsc1[nr]);
                }
            }
            sycl::group_barrier(grp);
            const bool fast_u4 = ((a.c.N & 7u) == 0u) && ((a.ldy & 7) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(y_dst) & 15u) == 0u) &&
                                 (n_base + BN <= static_cast<int>(a.c.N));
            if (fast_u4) {
#pragma unroll
                for (int it4 = 0; it4 < 4; ++it4) {
                    const int idx = lid + it4 * kLanes;  // 0..1023
                    const int rr = idx >> 4;             // 0..63
                    const int c8 = idx & 15;             // 0..15 (8 x 2B = 16 B)
                    const int tok = t_base + rr;
                    if (tok < a.M) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            s_out16 + static_cast<size_t>(rr) * kEpiLd + static_cast<size_t>(c8) * 8u);
                        *reinterpret_cast<u32x4*>(y_dst + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) +
                                                  static_cast<size_t>(n_base + (c8 << 3))) = v;
                    }
                }
            } else {
                for (int idx = lid; idx < BM * BN; idx += kLanes) {
                    const int rr = idx >> 7;
                    const int cc = idx & 127;
                    const int tok = t_base + rr;
                    const uint32_t col = static_cast<uint32_t>(n_base + cc);
                    if (tok < a.M && col < a.c.N) {
                        y_dst[static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + static_cast<size_t>(col)] =
                            s_out16[static_cast<size_t>(rr) * kEpiLd + static_cast<size_t>(cc)];
                    }
                }
            }
        } else {
            constexpr int kEpiLd = 132;  // 32 * 132 * 4 = 16896 B <= 26112 B, bank-conflict free
            auto* s_out32 = reinterpret_cast<float*>(base_u8);
            const bool fast_f4 = ((a.c.N & 3u) == 0u) && ((a.ldy & 3) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u) &&
                                 (n_base + BN <= static_cast<int>(a.c.N));
            for (int half_m = 0; half_m < 2; ++half_m) {
                if (wm == half_m) {
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        const int c0 = wn * 32 + nr * 16 + gi;
                        const int c1 = c0 + 8;
#pragma unroll
                        for (int mr = 0; mr < 4; ++mr) {
                            const int rr0 = mr * 8 + 2 * tig;
                            const int rr1 = rr0 + 1;
                            s_out32[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c0)] =
                                acc[nr][mr][0] * rsc0[nr];
                            s_out32[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c1)] =
                                acc[nr][mr][2] * rsc1[nr];
                            s_out32[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c0)] =
                                acc[nr][mr][1] * rsc0[nr];
                            s_out32[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c1)] =
                                acc[nr][mr][3] * rsc1[nr];
                        }
                    }
                }
                sycl::group_barrier(grp);
                if (fast_f4) {
#pragma unroll
                    for (int it4 = 0; it4 < 4; ++it4) {
                        const int idx = lid + it4 * kLanes;  // 0..1023
                        const int rr_h = idx >> 5;           // 0..31
                        const int c4 = idx & 31;             // 0..31 (4 floats = 16 B)
                        const int tok = t_base + half_m * 32 + rr_h;
                        if (tok < a.M) {
                            const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(
                                s_out32 + static_cast<size_t>(rr_h) * kEpiLd + static_cast<size_t>(c4) * 4u);
                            auto* dst = reinterpret_cast<sycl::float4*>(
                                a.y_f32 + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) +
                                static_cast<size_t>(n_base + (c4 << 2)));
                            *dst = a.add ? (*dst + v) : v;
                        }
                    }
                } else {
                    for (int idx = lid; idx < 32 * BN; idx += kLanes) {
                        const int rr_h = idx >> 7;
                        const int cc = idx & 127;
                        const int tok = t_base + half_m * 32 + rr_h;
                        const uint32_t col = static_cast<uint32_t>(n_base + cc);
                        if (tok < a.M && col < a.c.N) {
                            const size_t yoff =
                                static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + static_cast<size_t>(col);
                            const float v = s_out32[static_cast<size_t>(rr_h) * kEpiLd + static_cast<size_t>(cc)];
                            a.y_f32[yoff] = a.add ? (a.y_f32[yoff] + v) : v;
                        }
                    }
                }
                if (half_m == 0) sycl::group_barrier(grp);
            }
        }
#else
        (void) it;
#endif
    }
};

/// 16-warp NVIDIA sm_80+ tiled INT8 GEMM (BM=128, BN=128, BK=64, 512 threads = 4 M-warps x 4 N-warps, 2-stage
/// cp.async + double-buffered SMEM scales 34816 B, ldmatrix.x4 shared loads, zero-extra-SMEM XOR-swizzled 128-bit
/// coalesced epilogue). Halves weight traffic relative to BM=64 while keeping per-warp accumulator state at 32x32.
template<bool Paired = false>
struct IqrNvI8Gemm128Kernel {
    static constexpr int BM = 128;
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = 64;
    static constexpr int kStages = 2;
    static constexpr int kLanes = 512;       // 16 warps: 4 M-warps (32 tok) x 4 N-warps (32 rows)
    [[maybe_unused]] static constexpr int kSaBytes = BM * BK;  // 8192 B
    [[maybe_unused]] static constexpr int kSbBytes = BN * BK;  // 8192 B
    [[maybe_unused]] static constexpr int kStageBytes = kSaBytes + kSbBytes;  // 16384 B
    [[maybe_unused]] static constexpr int kScaleBytes = (2 * BM + 2 * BN) * 4;  // 2048 B
    static constexpr int kLocal = kStages * kStageBytes + kScaleBytes;          // 34816 B (2 WGs/SM <= 100 KiB Ada)
    static_assert(kLocal >= BM * BN * 2, "34816 B SMEM fits 1-pass 128x128 16-bit epilogue");
    static_assert(kLocal >= (BM / 2) * BN * 4, "34816 B SMEM fits 2-pass 64x128 FP32 epilogue");
    MmaArgs a_in;
    const int8_t* w8_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        MmaArgs a = a_in;
        const int8_t* w8 = w8_in;
        const auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int warp = lid >> 5;   // 0..15
        const int lane = lid & 31;   // 0..31
        const int wm = warp >> 2;    // 0..3 (32 tokens)
        const int wn = warp & 3;     // 0..3 (32 rows)
        const int gi = lane >> 2;    // 0..7
        const int tig = lane & 3;    // 0..3
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);
        if (a.c.nkb == 0u) return;

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kStages * kStageBytes);
        float* s_ws = s_xs + 2 * BM;

        // 512 threads load 128x64 sA (1 cp.async/thr) and 128x64 sB (1 cp.async/thr) into 2-stage pipeline.
        const int ld_r = lid >> 2;             // 0..127
        const int ld_c16 = lid & 3;            // 0..3
        const int ld_swz = ld_c16 ^ ((ld_r >> 1) & 3);
        const int ld_tok = t_base + ld_r;
        const bool a_ok = ld_tok < a.M;
        const int ld_n = n_base + ld_r;
        const bool b_ok = ld_n < static_cast<int>(a.c.N);

        auto issue_stage = [&](uint32_t step, int stage) {
            const size_t k0 = static_cast<size_t>(step) * BK + static_cast<size_t>(ld_c16) * 16u;
            uint8_t* st = base_u8 + static_cast<size_t>(stage) * kStageBytes;
            uint8_t* sA = st;
            uint8_t* sB = st + kSaBytes;
            xe::nv::cp_async_cg(sA + static_cast<size_t>(ld_r * BK + ld_swz * 16),
                                a_ok ? (a.xq + static_cast<size_t>(ld_tok) * static_cast<size_t>(a.c.K) + k0) : a.xq,
                                a_ok);
            xe::nv::cp_async_cg(sB + static_cast<size_t>(ld_r * BK + ld_swz * 16),
                                b_ok ? (w8 + static_cast<size_t>(ld_n) * static_cast<size_t>(a.c.K) + k0) : w8, b_ok);
            xe::nv::cp_async_commit();
        };

        float acc[2][4][4] = {};
        int d[2][4][4] = {};
        const uint32_t n_steps = a.c.nkb * 2u;
        const bool row_only_scale =
            (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && a.c.scale2 == nullptr);
        const bool g256 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((a.c.nkb & 1u) == 0u) && (a.c.scale2 != nullptr);
        const bool bf16_g128_i8 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                  (a.c.kind == static_cast<uint32_t>(Kind::SignedI8));
        const bool bf16_g128_tiled = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                     (a.c.kind != static_cast<uint32_t>(Kind::SignedI8));
        const uint32_t flush_mask = g256 ? 3u : 1u;
        const uint32_t flush_len = flush_mask + 1u;

        issue_stage(0u, 0);
        nv_stage_scales<BM, BN>(a, lid, t_base, n_base, row_only_scale, g256, bf16_g128_i8, bf16_g128_tiled, 0u, s_xs,
                                s_ws);
        for (uint32_t step = 0u; step < n_steps; ++step) {
            const int stage = static_cast<int>(step & 1u);
            xe::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            if (step + 1u < n_steps) issue_stage(step + 1u, stage ^ 1);
            const bool load_nxt_sc = ((step & flush_mask) == 0u) && (step + flush_len < n_steps);
            int nxt_sbuf = 0;
            float nxt_sc_val = 0.0f;
            if (load_nxt_sc) {
                const uint32_t nxt_grp = g256 ? ((step >> 2) + 1u) : ((step >> 1) + 1u);
                nxt_sbuf = static_cast<int>(nxt_grp & 1u);
                nxt_sc_val = nv_load_one_scale<BM, BN>(a, lid, t_base, n_base, row_only_scale, g256, bf16_g128_i8,
                                                       bf16_g128_tiled, nxt_grp);
            }

            const uint8_t* st = base_u8 + static_cast<size_t>(stage) * kStageBytes;
            const uint8_t* sA = st;
            const uint8_t* sB = st + kSaBytes;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
                uint32_t bf[2][4];
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const int br = wn * 32 + nr * 16 + l_row;
                    const int sw = col_c ^ ((br >> 1) & 3);
                    xe::nv::ldsm4(af[nr], xe::nv::smem_addr(sB + static_cast<size_t>(br * BK + sw * 16)));
                }
#pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    const int ar = wm * 32 + mp * 16 + l_row;
                    const int sw = col_c ^ ((ar >> 1) & 3);
                    xe::nv::ldsm4(bf[mp], xe::nv::smem_addr(sA + static_cast<size_t>(ar * BK + sw * 16)));
                }
#pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    xe::nv::mma_s8(d[0][2 * mp + 0], af[0], bf[mp][0], bf[mp][2]);
                    xe::nv::mma_s8(d[1][2 * mp + 0], af[1], bf[mp][0], bf[mp][2]);
                    xe::nv::mma_s8(d[0][2 * mp + 1], af[0], bf[mp][1], bf[mp][3]);
                    xe::nv::mma_s8(d[1][2 * mp + 1], af[1], bf[mp][1], bf[mp][3]);
                }
            }
            if (load_nxt_sc) {
                nv_store_one_scale<BM, BN>(lid, row_only_scale, nxt_sc_val,
                                           s_xs + static_cast<size_t>(nxt_sbuf) * BM,
                                           s_ws + static_cast<size_t>(nxt_sbuf) * BN);
            }

            if ((step & flush_mask) == flush_mask) {
                const uint32_t grp_k = g256 ? (step >> 2) : (step >> 1);
                const int sbuf = static_cast<int>(grp_k & 1u);
                nv_flush_acc_from_smem<BM, BN>(s_xs + static_cast<size_t>(sbuf) * BM,
                                               s_ws + static_cast<size_t>(sbuf) * BN, wm, wn, gi, tig, row_only_scale,
                                               d, acc);
            }
        }

        // ---- Coalesced 128-bit SMEM-transposed epilogue (reuses dead 48 KiB sA/sB SMEM) ----
        if (a.row_ids != nullptr) {
#pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + nr * 16 + gi);
                const uint32_t r1 = r0 + 8u;
                const float rsc0 =
                    (g256 && r0 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r0]) : 1.0f;
                const float rsc1 =
                    (g256 && r1 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r1]) : 1.0f;
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    store_out(a, t0, r0, acc[nr][mr][0] * rsc0);
                    store_out(a, t0, r1, acc[nr][mr][2] * rsc1);
                    store_out(a, t1, r0, acc[nr][mr][1] * rsc0);
                    store_out(a, t1, r1, acc[nr][mr][3] * rsc1);
                }
            }
            return;
        }

        sycl::group_barrier(grp);
        float rsc0[2], rsc1[2];
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + nr * 16 + gi);
            const uint32_t r1 = r0 + 8u;
            if (bf16_g128_i8 || bf16_g128_tiled) {
                rsc0[nr] = (r0 < a.c.N) ? 1.0f : 0.0f;
                rsc1[nr] = (r1 < a.c.N) ? 1.0f : 0.0f;
            } else if (g256) {
                rsc0[nr] = (r0 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r0]) : 0.0f;
                rsc1[nr] = (r1 < a.c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(a.c.scale2)[r1]) : 0.0f;
            } else {
                rsc0[nr] = (r0 < a.c.N) ? eval_row_scale_dyn(a.c, r0) : 0.0f;
                rsc1[nr] = (r1 < a.c.N) ? eval_row_scale_dyn(a.c, r1) : 0.0f;
            }
        }

        if (a.y_bf16 != nullptr || a.y_f16 != nullptr) {
            const bool is_f16 = (a.y_f16 != nullptr);
            uint16_t* y_dst = is_f16 ? a.y_f16 : a.y_bf16;
            auto* s_out16 = reinterpret_cast<uint16_t*>(base_u8);
            auto cvt16 = [&](float v) noexcept -> uint16_t {
                return is_f16 ? dev_hf_sat_bits(v) : dev_bf16_from_f32(v);
            };
            auto swz16_idx = [](int r, int c) noexcept -> size_t {
                const int swz_c8 = (c >> 3) ^ ((r >> 1) & 3);
                return static_cast<size_t>(r) * BN + static_cast<size_t>((swz_c8 << 3) + (c & 7));
            };
#pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                const int c0 = wn * 32 + nr * 16 + gi;
                const int c1 = c0 + 8;
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int rr0 = wm * 32 + mr * 8 + 2 * tig;
                    const int rr1 = rr0 + 1;
                    s_out16[swz16_idx(rr0, c0)] = cvt16(acc[nr][mr][0] * rsc0[nr]);
                    s_out16[swz16_idx(rr0, c1)] = cvt16(acc[nr][mr][2] * rsc1[nr]);
                    s_out16[swz16_idx(rr1, c0)] = cvt16(acc[nr][mr][1] * rsc0[nr]);
                    s_out16[swz16_idx(rr1, c1)] = cvt16(acc[nr][mr][3] * rsc1[nr]);
                }
            }
            sycl::group_barrier(grp);
            const bool fast_u4 = ((a.c.N & 7u) == 0u) && ((a.ldy & 7) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(y_dst) & 15u) == 0u) &&
                                 (n_base + BN <= static_cast<int>(a.c.N));
            if (fast_u4) {
#pragma unroll
                for (int it4 = 0; it4 < 4; ++it4) {
                    const int idx = lid + it4 * kLanes;  // 0..2047
                    const int rr = idx >> 4;             // 0..127
                    const int c8 = idx & 15;             // 0..15 (8 x 2B = 16 B)
                    const int tok = t_base + rr;
                    if (tok < a.M) {
                        const int swz_c8 = c8 ^ ((rr >> 1) & 3);
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            s_out16 + static_cast<size_t>(rr * BN + (swz_c8 << 3)));
                        *reinterpret_cast<u32x4*>(y_dst + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) +
                                                  static_cast<size_t>(n_base + (c8 << 3))) = v;
                    }
                }
            } else {
                for (int idx = lid; idx < BM * BN; idx += kLanes) {
                    const int rr = idx >> 7;
                    const int cc = idx & 127;
                    const int tok = t_base + rr;
                    const uint32_t col = static_cast<uint32_t>(n_base + cc);
                    if (tok < a.M && col < a.c.N) {
                        y_dst[static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + static_cast<size_t>(col)] =
                            s_out16[swz16_idx(rr, cc)];
                    }
                }
            }
        } else {
            auto* s_out32 = reinterpret_cast<float*>(base_u8);
            auto swz32_idx = [](int r, int c) noexcept -> size_t {
                const int swz_c4 = (c >> 2) ^ (((r >> 1) & 3) << 1);
                return static_cast<size_t>(r) * BN + static_cast<size_t>((swz_c4 << 2) + (c & 3));
            };
            const bool fast_f4 = ((a.c.N & 3u) == 0u) && ((a.ldy & 3) == 0) &&
                                 ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u) &&
                                 (n_base + BN <= static_cast<int>(a.c.N));
            for (int half_m = 0; half_m < 2; ++half_m) {
                if ((wm >> 1) == half_m) {
                    const int wm_loc = wm & 1;
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        const int c0 = wn * 32 + nr * 16 + gi;
                        const int c1 = c0 + 8;
#pragma unroll
                        for (int mr = 0; mr < 4; ++mr) {
                            const int rr0 = wm_loc * 32 + mr * 8 + 2 * tig;
                            const int rr1 = rr0 + 1;
                            s_out32[swz32_idx(rr0, c0)] = acc[nr][mr][0] * rsc0[nr];
                            s_out32[swz32_idx(rr0, c1)] = acc[nr][mr][2] * rsc1[nr];
                            s_out32[swz32_idx(rr1, c0)] = acc[nr][mr][1] * rsc0[nr];
                            s_out32[swz32_idx(rr1, c1)] = acc[nr][mr][3] * rsc1[nr];
                        }
                    }
                }
                sycl::group_barrier(grp);
                if (fast_f4) {
#pragma unroll
                    for (int it4 = 0; it4 < 4; ++it4) {
                        const int idx = lid + it4 * kLanes;  // 0..2047
                        const int rr_h = idx >> 5;           // 0..63
                        const int c4 = idx & 31;             // 0..31 (4 floats = 16 B)
                        const int tok = t_base + half_m * 64 + rr_h;
                        if (tok < a.M) {
                            const int swz_c4 = c4 ^ (((rr_h >> 1) & 3) << 1);
                            const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(
                                s_out32 + static_cast<size_t>(rr_h * BN + (swz_c4 << 2)));
                            auto* dst = reinterpret_cast<sycl::float4*>(
                                a.y_f32 + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) +
                                static_cast<size_t>(n_base + (c4 << 2)));
                            *dst = a.add ? (*dst + v) : v;
                        }
                    }
                } else {
                    for (int idx = lid; idx < 64 * BN; idx += kLanes) {
                        const int rr_h = idx >> 7;
                        const int cc = idx & 127;
                        const int tok = t_base + half_m * 64 + rr_h;
                        const uint32_t col = static_cast<uint32_t>(n_base + cc);
                        if (tok < a.M && col < a.c.N) {
                            const size_t yoff =
                                static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + static_cast<size_t>(col);
                            const float v = s_out32[swz32_idx(rr_h, cc)];
                            a.y_f32[yoff] = a.add ? (a.y_f32[yoff] + v) : v;
                        }
                    }
                }
                if (half_m == 0) sycl::group_barrier(grp);
            }
        }
#else
        (void) it;
#endif
    }
};
/// 32 KiB SMEM = 2-stage cp.async XOR-swizzled sA + XOR-swizzled sB, zero VRAM weight scratch).
/// Each warp decodes one 16x128 trellis unit directly into XOR-swizzled SMEM while prefetching the next K-block.
template<int B, bool Paired = false>
struct IqrNvFusedGemmKernel {
    static constexpr int BM = 64;
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = kBlockK;  // 128
    static constexpr int kLanes = 256;                   // 8 warps: 2 M-warps (32 tok) x 4 N-warps (32 rows)
    [[maybe_unused]] static constexpr int kSaBytes = BM * BK;    // 8192 B
    [[maybe_unused]] static constexpr int kSbBytes = BN * BK;    // 16384 B
    static constexpr int kLocal = 2 * kSaBytes + kSbBytes;       // 32768 B (fits 48 KiB default, 2 WGs/SM on Ada)
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        MmaArgs a = a_in;
        const int8_t* dummy_w8 = nullptr;
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int warp = lid >> 5;   // 0..7
        const int lane = lid & 31;   // 0..31
        const int wm = warp >> 2;    // 0..1 (32 tokens)
        const int wn = warp & 3;     // 0..3 (32 rows)
        const int gi = lane >> 2;    // 0..7
        const int tig = lane & 3;    // 0..3
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, dummy_w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint8_t* sA_base = base_u8;
        uint8_t* sB = base_u8 + ptrdiff_t{2} * kSaBytes;
        auto* sB_u32 = reinterpret_cast<uint32_t*>(sB);

        const int ld_r0 = lid >> 3;        // 0..31
        const int ld_r1 = ld_r0 + 32;      // 32..63
        const int ld_c16 = lid & 7;        // 0..7
        const int sw0 = ld_c16 ^ (ld_r0 & 7);
        const int sw1 = ld_c16 ^ (ld_r1 & 7);
        const int tok0 = t_base + ld_r0;
        const int tok1 = t_base + ld_r1;
        const bool ok0 = tok0 < a.M;
        const bool ok1 = tok1 < a.M;

        auto issue_sA = [&](uint32_t kb, int stage) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
            uint8_t* dst = sA_base + static_cast<size_t>(stage) * kSaBytes;
            xe::nv::cp_async_cg(dst + static_cast<size_t>(ld_r0 * BK + sw0 * 16),
                                ok0 ? (a.xq + static_cast<size_t>(tok0) * static_cast<size_t>(a.c.K) + k0) : a.xq, ok0);
            xe::nv::cp_async_cg(dst + static_cast<size_t>(ld_r1 * BK + sw1 * 16),
                                ok1 ? (a.xq + static_cast<size_t>(tok1) * static_cast<size_t>(a.c.K) + k0) : a.xq, ok1);
            xe::nv::cp_async_commit();
        };

        const uint32_t rt_w = static_cast<uint32_t>(tn * 8 + warp);
        const bool w_live = (rt_w * 16u < a.c.N);
        const int dec_c16 = lane >> 2;
        const int dec_sub = lane & 3;
        const uint32_t st_mask = (1u << a.c.state_bits) - 1u;
        const uint32_t a24 = a.c.mad_a24;
        const uint32_t mb = a.c.mad_b;
        const bool row_only_scale =
            (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && a.c.scale2 == nullptr);

        float acc[2][4][4] = {};
        issue_sA(0u, 0);
        RawUnit<B, true> cur_r =
            fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt_w, 0u, static_cast<uint32_t>(lane), w_live);
        RawUnit<B, true> nxt_r{};
        xe::nv::cp_async_wait<0>();

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            const int stage = static_cast<int>(kb & 1u);
            if (kb + 1u < a.c.nkb) {
                issue_sA(kb + 1u, stage ^ 1);
                nxt_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt_w, kb + 1u,
                                            static_cast<uint32_t>(lane), w_live);
            }

            if (w_live) {
                uint32_t cw[4][RawUnit<B, true>::NW];
                uint32_t mw[4][RawUnit<B, true>::NW];
                build_trellis_columns<B>(cur_r, cw);
                build_trellis_mids<B>(cw, mw);
                dispatch_mad24(a24, [&](auto m24_tag) {
                    constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        const int br = warp * 16 + (15 - q);
                        const int sw = dec_c16 ^ (br & 7);
                        sB_u32[static_cast<size_t>(br * 32 + sw * 4 + dec_sub)] = pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                });
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int br = warp * 16 + q;
                    const int sw = dec_c16 ^ (br & 7);
                    sB_u32[static_cast<size_t>(br * 32 + sw * 4 + dec_sub)] = 0u;
                }
            }
            cur_r = nxt_r;
            sycl::group_barrier(grp);

            const uint8_t* sA = sA_base + static_cast<size_t>(stage) * kSaBytes;
            int d[2][4][4] = {};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const int br = wn * 32 + nr * 16 + l_row;
                    const int sw = col_c ^ (br & 7);
                    xe::nv::ldsm4(af[nr], xe::nv::smem_addr(sB + static_cast<size_t>(br * BK + sw * 16)));
                }
#pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    const int ar = wm * 32 + mp * 16 + l_row;
                    const int sw = col_c ^ (ar & 7);
                    uint32_t bf[4];
                    xe::nv::ldsm4(bf, xe::nv::smem_addr(sA + static_cast<size_t>(ar * BK + sw * 16)));
                    xe::nv::mma_s8(d[0][2 * mp + 0], af[0], bf[0], bf[2]);
                    xe::nv::mma_s8(d[1][2 * mp + 0], af[1], bf[0], bf[2]);
                    xe::nv::mma_s8(d[0][2 * mp + 1], af[0], bf[1], bf[3]);
                    xe::nv::mma_s8(d[1][2 * mp + 1], af[1], bf[1], bf[3]);
                }
            }

            if (row_only_scale) {
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float as0 =
                        (t0 < a.M) ? a.xs[static_cast<size_t>(t0) * static_cast<size_t>(a.c.nkb) + kb] : 0.0f;
                    const float as1 =
                        (t1 < a.M) ? a.xs[static_cast<size_t>(t1) * static_cast<size_t>(a.c.nkb) + kb] : 0.0f;
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        acc[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), as0, acc[nr][mr][0]);
                        acc[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), as0, acc[nr][mr][2]);
                        acc[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), as1, acc[nr][mr][1]);
                        acc[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), as1, acc[nr][mr][3]);
                    }
                }
            } else {
                float ws0[2], ws1[2];
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + nr * 16 + gi);
                    const uint32_t r1 = r0 + 8u;
                    ws0[nr] = (r0 < a.c.N) ? eval_fold_scale_dyn(a.c, r0, kb) : 0.0f;
                    ws1[nr] = (r1 < a.c.N) ? eval_fold_scale_dyn(a.c, r1, kb) : 0.0f;
                }
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float as0 = (t0 < a.M) ? eval_act_scale(a, t0, kb) : 0.0f;
                    const float as1 = (t1 < a.M) ? eval_act_scale(a, t1, kb) : 0.0f;
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        acc[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), ws0[nr] * as0, acc[nr][mr][0]);
                        acc[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), ws1[nr] * as0, acc[nr][mr][2]);
                        acc[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), ws0[nr] * as1, acc[nr][mr][1]);
                        acc[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), ws1[nr] * as1, acc[nr][mr][3]);
                    }
                }
            }

            if (kb + 1u < a.c.nkb) {
                xe::nv::cp_async_wait<0>();
                sycl::group_barrier(grp);
            }
        }

#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + nr * 16 + gi);
            const uint32_t r1 = r0 + 8u;
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                const int t1 = t0 + 1;
                store_out(a, t0, r0, acc[nr][mr][0]);
                store_out(a, t0, r1, acc[nr][mr][2]);
                store_out(a, t1, r0, acc[nr][mr][1]);
                store_out(a, t1, r1, acc[nr][mr][3]);
            }
        }
#else
        (void) it;
#endif
    }
};

template<int B> using NvFused64 = IqrNvFusedGemmKernel<B, false>;
template<int B> using NvFused64Pair = IqrNvFusedGemmKernel<B, true>;
template<int B> using NvSmall8 = IqrNvSmallKernel<B, false, false>;
template<int B> using NvSmall16 = IqrNvSmallKernel<B, true, false>;
template<int B> using NvSmall8Pair = IqrNvSmallKernel<B, false, false, true>;
template<int B> using NvSmall16Pair = IqrNvSmallKernel<B, true, false, true>;
template<int B> using NvSmall8Vh = IqrNvSmallKernel<B, false, true>;
template<int B> using NvSmall16Vh = IqrNvSmallKernel<B, true, true>;
template<int B> using NvPref32 = IqrNvPrefillKernel<B, 4, false>;
template<int B> using NvPref16Vh = IqrNvPrefillKernel<B, 2, true>;

// ============================================================================
// 3. AMD RDNA3 / RDNA4 WMMA (16x16x16 int8)
// ============================================================================

template<int B, bool VHEAD, bool Paired = false>
struct IqrWmSmallKernel {
    static constexpr int KW = 4;
    static constexpr int kLanes = KW * 32;
#if defined(__GFX12__)
    static constexpr int kTrLd = 34;
#else
    static constexpr int kTrLd = 36;
#endif
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kLocal = KW * 16 * 36 * 4;
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_WMMA
        MmaArgs a = a_in;
        const uint32_t rt = unpack_tile_16<Paired>(a, pr, static_cast<uint32_t>(it.get_group(0)));
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int lo = lane & 15;
        const int hi = lane >> 4;
        const uint32_t row0 = rt * 16u;
        const uint32_t r = row0 + static_cast<uint32_t>(lo);

        auto* base_u32 = reinterpret_cast<uint32_t*>(a.lm.template get_multi_ptr<sycl::access::decorated::no>().get());
        uint32_t* s_tr = base_u32 + static_cast<size_t>(sgid) * kTrDwords;

        float acc[8] = {};
        using s8f = xe::wmma::s8f;

        constexpr int kMgG = is_madg_b(B) ? madg_g_of(B) : 4;
        constexpr int kMgK = is_madg_b(B) ? madg_k_of(B) : 5;
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r{};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r{};
        [[maybe_unused]] MadgRawUnit<kMgG, kMgK> cur_m{};
        [[maybe_unused]] MadgRawUnit<kMgG, kMgK> nxt_m{};
        [[maybe_unused]] std::conditional_t<B == 8, u32x4, uint8_t> cur_i8[B == 8 ? 4 : 1];
        if constexpr (B < 8) {
            cur_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                        static_cast<uint32_t>(lane), static_cast<uint32_t>(sgid) < a.c.nkb);
        } else if constexpr (is_madg_b(B)) {
            cur_m = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, static_cast<uint32_t>(sgid),
                                                static_cast<uint32_t>(lane), static_cast<uint32_t>(sgid) < a.c.nkb);
        } else if constexpr (B == 8) {
            const auto* w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
            const int dr = lane >> 3;
            const int c16 = lane & 7;
            const bool live0 = static_cast<uint32_t>(sgid) < a.c.nkb;
            const size_t k0 = static_cast<size_t>(sgid) * kBlockK + static_cast<size_t>(c16) * 16u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t rr = row0 + static_cast<uint32_t>(i * 4 + dr);
                cur_i8[i] = (live0 && rr < a.c.N)
                                ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(rr) * static_cast<size_t>(a.c.K) + k0)
                                : u32x4{0u, 0u, 0u, 0u};
            }
        }

        for (uint32_t kb = static_cast<uint32_t>(sgid); kb < a.c.nkb; kb += static_cast<uint32_t>(KW)) {
            if constexpr (B < 8) {
                if (kb + static_cast<uint32_t>(KW) < a.c.nkb) {
                    nxt_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                static_cast<uint32_t>(lane), true);
                }
                decode_raw_to_str32<B, kTrLd>(cur_r, a.c, lane, s_tr);
                cur_r = nxt_r;
            } else if constexpr (is_madg_b(B)) {
                if (kb + static_cast<uint32_t>(KW) < a.c.nkb) {
                    nxt_m = fetch_madg_unit<kMgG, kMgK>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt,
                                                        kb + static_cast<uint32_t>(KW), static_cast<uint32_t>(lane),
                                                        true);
                }
                decode_madg_raw_to_str32<kMgG, kMgK, kTrLd>(cur_m, a.c, lane, s_tr);
                cur_m = nxt_m;
            } else if constexpr (B == 8) {
                const auto* w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
                const int dr = lane >> 3;
                const int c16 = lane & 7;
                const bool has_nxt = (kb + static_cast<uint32_t>(KW)) < a.c.nkb;
                const size_t k_nxt =
                    static_cast<size_t>(kb + static_cast<uint32_t>(KW)) * kBlockK + static_cast<size_t>(c16) * 16u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r_loc = i * 4 + dr;
                    const uint32_t rr = row0 + static_cast<uint32_t>(r_loc);
                    const u32x4 nxt_v =
                        (has_nxt && rr < a.c.N)
                            ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(rr) * static_cast<size_t>(a.c.K) + k_nxt)
                            : u32x4{0u, 0u, 0u, 0u};
                    const u32x4 v = cur_i8[i];
                    uint32_t* dst =
                        s_tr + static_cast<size_t>(r_loc) * static_cast<size_t>(kTrLd) + static_cast<size_t>(c16) * 4u;
                    dst[0] = v[0];
                    dst[1] = v[1];
                    dst[2] = v[2];
                    dst[3] = v[3];
                    cur_i8[i] = nxt_v;
                }
            } else {
                decode_unit_to_str32<B, kTrLd>(a.c, rt, kb, lane, s_tr);
            }
            sycl::group_barrier(sg);

            xe::wmma::iv8 ch{0, 0, 0, 0, 0, 0, 0, 0};
            xe::wmma::iv8 cl{0, 0, 0, 0, 0, 0, 0, 0};
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;

#pragma unroll
            for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                const s8f bf = *reinterpret_cast<const s8f*>(s_tr + static_cast<size_t>(lo) * kTrLd +
                                                             static_cast<size_t>(4 * p + 2 * hi));
                const s8f af = (lo < a.M)
                                   ? *reinterpret_cast<const s8f*>(
                                         a.xq + static_cast<size_t>(lo) * static_cast<size_t>(a.c.K) + k0 +
                                         static_cast<size_t>(16 * p + 8 * hi))
                                   : s8f{0, 0};
                ch = xe::wmma::mad_s8(af, bf, ch);
                if constexpr (VHEAD) {
                    const s8f afl = (lo < a.M)
                                        ? *reinterpret_cast<const s8f*>(
                                              a.xq_lo + static_cast<size_t>(lo) * static_cast<size_t>(a.c.K) + k0 +
                                              static_cast<size_t>(16 * p + 8 * hi))
                                        : s8f{0, 0};
                    cl = xe::wmma::mad_s8(afl, bf, cl);
                }
#else
                const s8f bf =
                    *reinterpret_cast<const s8f*>(s_tr + static_cast<size_t>(lo) * kTrLd + static_cast<size_t>(4 * p));
                const s8f af = (lo < a.M)
                                   ? *reinterpret_cast<const s8f*>(
                                         a.xq + static_cast<size_t>(lo) * static_cast<size_t>(a.c.K) + k0 +
                                         static_cast<size_t>(16 * p))
                                   : s8f{0, 0, 0, 0};
                ch = xe::wmma::mad_s8(af, bf, ch);
                if constexpr (VHEAD) {
                    const s8f afl = (lo < a.M)
                                        ? *reinterpret_cast<const s8f*>(
                                              a.xq_lo + static_cast<size_t>(lo) * static_cast<size_t>(a.c.K) + k0 +
                                              static_cast<size_t>(16 * p))
                                        : s8f{0, 0, 0, 0};
                    cl = xe::wmma::mad_s8(afl, bf, cl);
                }
#endif
            }

            const float ws = (r < a.c.N) ? eval_fold_scale_dyn(a.c, r, kb) : 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = xe::wmma::row_of(hi, e);
                if (tok < a.M) {
                    const float as = eval_act_scale(a, tok, kb);
                    const float dv =
                        VHEAD ? (128.0f * static_cast<float>(ch[e]) + static_cast<float>(cl[e]))
                              : static_cast<float>(ch[e]);
                    acc[e] = sycl::fma(dv, ws * as, acc[e]);
                }
            }
        }

        sycl::group_barrier(grp);
        auto* s_red = reinterpret_cast<float*>(base_u32);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = xe::wmma::row_of(hi, e);
            s_red[static_cast<size_t>((sgid * 16 + tok) * 16 + lo)] = acc[e];
        }
        sycl::group_barrier(grp);

        const int tid = static_cast<int>(it.get_local_id(0));
        for (int idx = tid; idx < 16 * 16; idx += kLanes) {
            const int tok = idx >> 4;
            const int r_loc = idx & 15;
            if (tok < a.M) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KW; ++w) {
                    sum += s_red[static_cast<size_t>((w * 16 + tok) * 16 + r_loc)];
                }
                store_out(a, tok, row0 + static_cast<uint32_t>(r_loc), sum);
            }
        }
#else
        (void) it;
#endif
    }
};

template<int B, int NT, bool VHEAD>
struct IqrWmPrefillKernel {
    static constexpr int kLanes = 128;
    static constexpr int BN = 64;
    static constexpr int BM = NT * 16;
#if defined(__GFX12__)
    static constexpr int kTrLd = 34;
    static constexpr int kSaLd = 136;
#else
    static constexpr int kTrLd = 36;
    static constexpr int kSaLd = 144;
#endif
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kTrBytes = 4 * 16 * 36 * 4;
    static constexpr int kSaBytes = BM * 144 * (VHEAD ? 2 : 1);
    static constexpr int kLocal = kSaBytes + kTrBytes;
    MmaArgs a;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_WMMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int lo = lane & 15;
        const int hi = lane >> 4;

        const int n_tn = (static_cast<int>(a.c.N) + BN - 1) / BN;
        const int n_tm = (a.M + BM - 1) / BM;
        const int gid = static_cast<int>(it.get_group(0));
        const int grp_sz = n_tm * kGrpN;
        const int g_idx = gid / grp_sz;
        const int rem = gid - g_idx * grp_sz;
        const int tn0 = g_idx * kGrpN;
        const int gn = sycl::min(kGrpN, n_tn - tn0);
        const int tm = rem / gn;
        const int tn = tn0 + (rem - tm * gn);

        const int t_base = tm * BM;
        const uint32_t rt = static_cast<uint32_t>(tn * 4 + sgid);
        const uint32_t row0 = rt * 16u;
        const uint32_t r = row0 + static_cast<uint32_t>(lo);
        const bool sg_live = (row0 < a.c.N);

        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* sA_hi = reinterpret_cast<int8_t*>(base_u8);
        auto* sA_lo = sA_hi + (VHEAD ? (BM * kSaLd) : 0);
        auto* s_tr = reinterpret_cast<uint32_t*>(base_u8 + kSaBytes) + static_cast<size_t>(sgid) * kTrDwords;

        float acc[NT][8] = {};
        using s8f = xe::wmma::s8f;

        auto load_sA = [&](int8_t* dst, const int8_t* src_x, uint32_t kb) {
            constexpr int kChunks = (BM * kBlockK) / 16;
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
#pragma unroll
            for (int c = lid; c < kChunks; c += kLanes) {
                const int rr = c >> 3;
                const int c16 = c & 7;
                const int tok = t_base + rr;
                const u32x4 v =
                    (tok < a.M)
                        ? *reinterpret_cast<const u32x4*>(src_x + static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) +
                                                          k0 + static_cast<size_t>(c16) * 16u)
                        : u32x4{0u, 0u, 0u, 0u};
                auto* d2 = reinterpret_cast<u32x2*>(dst + static_cast<size_t>(rr * kSaLd + c16 * 16));
                d2[0] = u32x2{v[0], v[1]};
                d2[1] = u32x2{v[2], v[3]};
            }
        };

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            load_sA(sA_hi, a.xq, kb);
            if constexpr (VHEAD) load_sA(sA_lo, a.xq_lo, kb);
            if (sg_live) {
                decode_unit_to_str32<B, kTrLd>(a.c, rt, kb, lane, s_tr);
            }
            sycl::group_barrier(grp);

            if (sg_live) {
                xe::wmma::iv8 ch[NT];
                xe::wmma::iv8 cl[VHEAD ? NT : 1];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    ch[nt] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
                    if constexpr (VHEAD) cl[nt] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
                }

#pragma unroll
                for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                    const s8f bf = *reinterpret_cast<const s8f*>(s_tr + static_cast<size_t>(lo) * kTrLd +
                                                                 static_cast<size_t>(4 * p + 2 * hi));
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int rr = nt * 16 + lo;
                        const s8f af =
                            *reinterpret_cast<const s8f*>(sA_hi + static_cast<size_t>(rr * kSaLd + 16 * p + 8 * hi));
                        ch[nt] = xe::wmma::mad_s8(af, bf, ch[nt]);
                        if constexpr (VHEAD) {
                            const s8f afl = *reinterpret_cast<const s8f*>(
                                sA_lo + static_cast<size_t>(rr * kSaLd + 16 * p + 8 * hi));
                            cl[nt] = xe::wmma::mad_s8(afl, bf, cl[nt]);
                        }
                    }
#else
                    const s8f bf =
                        *reinterpret_cast<const s8f*>(s_tr + static_cast<size_t>(lo) * kTrLd + static_cast<size_t>(4 * p));
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int rr = nt * 16 + lo;
                        const s8f af = *reinterpret_cast<const s8f*>(sA_hi + static_cast<size_t>(rr * kSaLd + 16 * p));
                        ch[nt] = xe::wmma::mad_s8(af, bf, ch[nt]);
                        if constexpr (VHEAD) {
                            const s8f afl =
                                *reinterpret_cast<const s8f*>(sA_lo + static_cast<size_t>(rr * kSaLd + 16 * p));
                            cl[nt] = xe::wmma::mad_s8(afl, bf, cl[nt]);
                        }
                    }
#endif
                }

                const float ws = (r < a.c.N) ? eval_fold_scale_dyn(a.c, r, kb) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int tok = t_base + nt * 16 + xe::wmma::row_of(hi, e);
                        if (tok < a.M) {
                            const float as = eval_act_scale(a, tok, kb);
                            const float dv =
                                VHEAD ? (128.0f * static_cast<float>(ch[nt][e]) + static_cast<float>(cl[nt][e]))
                                      : static_cast<float>(ch[nt][e]);
                            acc[nt][e] = sycl::fma(dv, ws * as, acc[nt][e]);
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (sg_live) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    store_out(a, t_base + nt * 16 + xe::wmma::row_of(hi, e), r, acc[nt][e]);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

/// High-throughput AMD RDNA3/4 WMMA 2-stage double-buffered INT8 GEMM (BM=64 8-wave 2 WGs/CU or BM=128 16-wave 1 WG/CU,
/// BN=128, BK=64, 16 waves/CU full occupancy, bank-conflict-free padded LDS, dead-LDS 128-bit coalesced epilogue).
template<bool Paired = false, int BM_ = 64>
struct IqrWmI8GemmKernel {
    static constexpr int BM = BM_;
    static_assert(BM == 64 || BM == 128, "IqrWmI8GemmKernel supports BM=64 or BM=128");
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = 64;
    static constexpr int kLanes = (BM == 128) ? 512 : 256;  // (BM/32) M-waves x 4 N-waves
#if defined(__GFX12__)
    [[maybe_unused]] static constexpr int kBkLd = 72;  // 9 qwords -> 0 bank conflicts for ds_read_b64
#else
    [[maybe_unused]] static constexpr int kBkLd = 80;  // 5x128b -> 0 bank conflicts for ds_read_b128
#endif
    [[maybe_unused]] static constexpr int kSaBytes = BM * kBkLd;
    [[maybe_unused]] static constexpr int kSbBytes = BN * kBkLd;
    [[maybe_unused]] static constexpr int kStageBytes = kSaBytes + kSbBytes;
    [[maybe_unused]] static constexpr int kXsBytes = 2 * BM * 4;
    static constexpr int kLocal = 2 * (BM + BN) * 80 + kXsBytes;  // 31232 / 41984 B (host/device upper bound)
    MmaArgs a_in;
    const int8_t* w8_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_WMMA
        MmaArgs a = a_in;
        const int8_t* w8 = w8_in;
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int wave = lid >> 5;
        const int lane = lid & 31;
        const int wm = wave >> 2;
        const int wn = wave & 3;
        const int lo = lane & 15;
        const int hi = lane >> 4;

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + lo);
        const uint32_t r1 = r0 + 16u;

        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_xs = reinterpret_cast<float*>(base_u8 + 2 * kStageBytes);

        float acc[2][2][8] = {};
        xe::wmma::iv8 ci[2][2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) ci[mt][nt] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
        }
        using s8f = xe::wmma::s8f;

        const int ld_r = lid >> 2;
        const int ld_c16 = lid & 3;
        const int ld_tok = t_base + ld_r;
        const int ld_n0 = n_base + ld_r;
        const int ld_n1 = ld_n0 + 64;

        auto store16 = [](int8_t* dst, const u32x4& v) {
            auto* d2 = reinterpret_cast<u32x2*>(dst);
            d2[0] = u32x2{v[0], v[1]};
            d2[1] = u32x2{v[2], v[3]};
        };

        auto load_step_regs = [&](uint32_t step, u32x4& av, u32x4& bv0, u32x4& bv1) {
            const size_t k0 = static_cast<size_t>(step) * BK + static_cast<size_t>(ld_c16) * 16u;
            av = (ld_tok < a.M)
                     ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(ld_tok) * static_cast<size_t>(a.c.K) +
                                                       k0)
                     : u32x4{0u, 0u, 0u, 0u};
            bv0 = (ld_n0 < static_cast<int>(a.c.N))
                      ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(ld_n0) * static_cast<size_t>(a.c.K) +
                                                        k0)
                      : u32x4{0u, 0u, 0u, 0u};
            if constexpr (BM == 64) {
                bv1 = (ld_n1 < static_cast<int>(a.c.N))
                          ? *reinterpret_cast<const u32x4*>(
                                w8 + static_cast<size_t>(ld_n1) * static_cast<size_t>(a.c.K) + k0)
                          : u32x4{0u, 0u, 0u, 0u};
            }
        };

        auto store_step_lds = [&](int stage, const u32x4& av, const u32x4& bv0, const u32x4& bv1) {
            auto* sA = reinterpret_cast<int8_t*>(base_u8 + static_cast<size_t>(stage) * kStageBytes);
            auto* sB = sA + kSaBytes;
            store16(sA + static_cast<size_t>(ld_r * kBkLd + ld_c16 * 16), av);
            store16(sB + static_cast<size_t>(ld_r * kBkLd + ld_c16 * 16), bv0);
            if constexpr (BM == 64) {
                store16(sB + static_cast<size_t>((ld_r + 64) * kBkLd + ld_c16 * 16), bv1);
            }
        };

        const uint32_t n_steps = a.c.nkb * 2u;
        const bool row_only_scale =
            (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && a.c.scale2 == nullptr);
        const bool bf16_g128_i8 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                  (a.c.kind == static_cast<uint32_t>(Kind::SignedI8));
        const bool bf16_g128_tiled = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                     (a.c.kind != static_cast<uint32_t>(Kind::SignedI8));
        const auto* s_bf16 = static_cast<const uint16_t*>(a.c.scale);
        u32x4 av, bv0, bv1{};
        load_step_regs(0u, av, bv0, bv1);
        store_step_lds(0, av, bv0, bv1);
        if (lid < BM) {
            const int t_xs = t_base + lid;
            s_xs[lid] = (t_xs < a.M) ? eval_act_scale(a, t_xs, 0u) : 0.0f;
        }
        sycl::group_barrier(grp);

        for (uint32_t step = 0; step < n_steps; ++step) {
            const int cur = static_cast<int>(step & 1u);
            const int nxt = cur ^ 1;
            const bool has_next = (step + 1u < n_steps);
            if (has_next) {
                load_step_regs(step + 1u, av, bv0, bv1);
            }

            const auto* sA = reinterpret_cast<const int8_t*>(base_u8 + static_cast<size_t>(cur) * kStageBytes);
            const auto* sB = sA + kSaBytes;

#pragma unroll
            for (int p = 0; p < 4; ++p) {
#if defined(__GFX12__)
                const size_t koff = static_cast<size_t>(16 * p + 8 * hi);
#else
                const size_t koff = static_cast<size_t>(16 * p);
#endif
                const s8f a0 = *reinterpret_cast<const s8f*>(sA + static_cast<size_t>((wm * 32 + lo) * kBkLd) + koff);
                const s8f a1 = *reinterpret_cast<const s8f*>(sA + static_cast<size_t>((wm * 32 + 16 + lo) * kBkLd) + koff);
                const s8f b0 = *reinterpret_cast<const s8f*>(sB + static_cast<size_t>((wn * 32 + lo) * kBkLd) + koff);
                const s8f b1 = *reinterpret_cast<const s8f*>(sB + static_cast<size_t>((wn * 32 + 16 + lo) * kBkLd) + koff);
                ci[0][0] = xe::wmma::mad_s8(a0, b0, ci[0][0]);
                ci[0][1] = xe::wmma::mad_s8(a0, b1, ci[0][1]);
                ci[1][0] = xe::wmma::mad_s8(a1, b0, ci[1][0]);
                ci[1][1] = xe::wmma::mad_s8(a1, b1, ci[1][1]);
            }

            if ((step & 1u) == 1u) {
                const uint32_t kb = step >> 1;
                const float* xs_cur = s_xs + static_cast<size_t>(kb & 1u) * BM;
                if (row_only_scale) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r_loc = wm * 32 + mt * 16 + xe::wmma::row_of(hi, e);
                            const float as = xs_cur[r_loc];
                            acc[mt][0][e] = sycl::fma(static_cast<float>(ci[mt][0][e]), as, acc[mt][0][e]);
                            acc[mt][1][e] = sycl::fma(static_cast<float>(ci[mt][1][e]), as, acc[mt][1][e]);
                        }
                        if (has_next) {
                            ci[mt][0] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
                            ci[mt][1] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                } else {
                    float ws0, ws1;
                    if (bf16_g128_tiled) {
                        const size_t tb0 = (static_cast<size_t>(r0 >> 4) * a.c.nkb + kb) * 16u;
                        const size_t tb1 = (static_cast<size_t>(r1 >> 4) * a.c.nkb + kb) * 16u;
                        ws0 = (r0 < a.c.N) ? dev_f32_from_bf16(s_bf16[tb0 + (r0 & 15u)]) : 0.0f;
                        ws1 = (r1 < a.c.N) ? dev_f32_from_bf16(s_bf16[tb1 + (r1 & 15u)]) : 0.0f;
                    } else if (bf16_g128_i8) {
                        ws0 = (r0 < a.c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r0) * a.c.nkb + kb]) : 0.0f;
                        ws1 = (r1 < a.c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r1) * a.c.nkb + kb]) : 0.0f;
                    } else {
                        ws0 = (r0 < a.c.N) ? eval_fold_scale_dyn(a.c, r0, kb) : 0.0f;
                        ws1 = (r1 < a.c.N) ? eval_fold_scale_dyn(a.c, r1, kb) : 0.0f;
                    }
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r_loc = wm * 32 + mt * 16 + xe::wmma::row_of(hi, e);
                            const float as = xs_cur[r_loc];
                            acc[mt][0][e] = sycl::fma(static_cast<float>(ci[mt][0][e]), ws0 * as, acc[mt][0][e]);
                            acc[mt][1][e] = sycl::fma(static_cast<float>(ci[mt][1][e]), ws1 * as, acc[mt][1][e]);
                        }
                        if (has_next) {
                            ci[mt][0] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
                            ci[mt][1] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
                        }
                    }
                }
            }

            if (has_next) {
                store_step_lds(nxt, av, bv0, bv1);
                if ((step & 1u) == 1u && lid < BM) {
                    const uint32_t kb_nxt = (step + 1u) >> 1;
                    const int t_xs = t_base + lid;
                    s_xs[static_cast<size_t>(kb_nxt & 1u) * BM + lid] =
                        (t_xs < a.M) ? eval_act_scale(a, t_xs, kb_nxt) : 0.0f;
                }
                sycl::group_barrier(grp);
            }
        }

        const float rsc0 = (r0 < a.c.N) ? eval_row_scale_dyn(a.c, r0) : 0.0f;
        const float rsc1 = (r1 < a.c.N) ? eval_row_scale_dyn(a.c, r1) : 0.0f;
        const bool full_n = (a.row_ids == nullptr) && (n_base + BN <= static_cast<int>(a.c.N));
        const bool fast_16 =
            full_n && ((a.y_bf16 != nullptr) || (a.y_f16 != nullptr)) && ((a.ldy & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(a.y_f16 != nullptr ? a.y_f16 : a.y_bf16)) & 15u) == 0u);
        const bool fast_f32 = full_n && (a.y_f16 == nullptr) && (a.y_bf16 == nullptr) && (a.y_f32 != nullptr) &&
                              !a.add && ((a.ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u);
        if (fast_16) {
            static_assert(2 * kStageBytes >= BM * BN * 2, "dead LDS holds BMx128 16-bit coalesced epilogue tile");
            sycl::group_barrier(grp);
            auto* s_epi = reinterpret_cast<uint16_t*>(base_u8);
            const uint32_t col0 = static_cast<uint32_t>(wn * 32 + lo);
            const uint32_t col1 = col0 + 16u;
            const bool is_f16 = (a.y_f16 != nullptr);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t rr = static_cast<uint32_t>(wm * 32 + mt * 16 + xe::wmma::row_of(hi, e));
                    const float v0 = acc[mt][0][e] * rsc0;
                    const float v1 = acc[mt][1][e] * rsc1;
                    s_epi[static_cast<size_t>(rr) * BN + col0] = is_f16 ? dev_hf_sat_bits(v0) : dev_bf16_from_f32(v0);
                    s_epi[static_cast<size_t>(rr) * BN + col1] = is_f16 ? dev_hf_sat_bits(v1) : dev_bf16_from_f32(v1);
                }
            }
            sycl::group_barrier(grp);
            uint16_t* dst = is_f16 ? a.y_f16 : a.y_bf16;
            const size_t col_off = static_cast<size_t>(n_base);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t idx = static_cast<uint32_t>(i * kLanes + lid);
                const uint32_t rr = idx >> 4;
                const uint32_t c8 = idx & 15u;
                const int tok = t_base + static_cast<int>(rr);
                if (tok < a.M) {
                    const u32x4 v = *reinterpret_cast<const u32x4*>(s_epi + static_cast<size_t>(rr) * BN +
                                                                    static_cast<size_t>(c8) * 8u);
                    *reinterpret_cast<u32x4*>(dst + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + col_off +
                                              static_cast<size_t>(c8) * 8u) = v;
                }
            }
        } else if (fast_f32) {
            constexpr int kPassRows = BM / 2;
            static_assert(2 * kStageBytes >= kPassRows * BN * 4, "dead LDS holds half-BM x 128 FP32 epilogue tile");
            auto* s_epi = reinterpret_cast<float*>(base_u8);
            const uint32_t col0 = static_cast<uint32_t>(wn * 32 + lo);
            const uint32_t col1 = col0 + 16u;
            const size_t col_off = static_cast<size_t>(n_base);
            constexpr int kWmHalf = (BM == 128) ? 2 : 1;
#pragma unroll
            for (int hp = 0; hp < 2; ++hp) {
                sycl::group_barrier(grp);
                if ((wm >= hp * kWmHalf) && (wm < (hp + 1) * kWmHalf)) {
                    const int wm_loc = wm - hp * kWmHalf;
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const uint32_t rr = static_cast<uint32_t>(wm_loc * 32 + mt * 16 + xe::wmma::row_of(hi, e));
                            s_epi[static_cast<size_t>(rr) * BN + col0] = acc[mt][0][e] * rsc0;
                            s_epi[static_cast<size_t>(rr) * BN + col1] = acc[mt][1][e] * rsc1;
                        }
                    }
                }
                sycl::group_barrier(grp);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t idx = static_cast<uint32_t>(i * kLanes + lid);
                    const uint32_t rr = idx >> 5;
                    const uint32_t c4 = idx & 31u;
                    const int tok = t_base + hp * kPassRows + static_cast<int>(rr);
                    if (tok < a.M) {
                        const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(
                            s_epi + static_cast<size_t>(rr) * BN + static_cast<size_t>(c4) * 4u);
                        *reinterpret_cast<sycl::float4*>(a.y_f32 + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) +
                                                         col_off + static_cast<size_t>(c4) * 4u) = v;
                    }
                }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tok = t_base + wm * 32 + mt * 16 + xe::wmma::row_of(hi, e);
                    store_out(a, tok, r0, acc[mt][0][e]);
                    store_out(a, tok, r1, acc[mt][1][e]);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

/// Fused in-register dequant + AMD RDNA3/4 WMMA tiled INT8 GEMM (BM=64 or BM=128 2-pass weight sharing, BN=128, BK=128,
/// 8 waves = 256 threads, bank-conflict-free padded LDS, dead-LDS 128-bit coalesced epilogue, zero VRAM weight scratch).
template<int B, bool Paired = false, int BM_ = 64>
struct IqrWmFusedGemmKernel {
    static constexpr int BM = BM_;
    static constexpr int kMPass = BM / 64;
    static_assert(BM == 64 || BM == 128, "IqrWmFusedGemmKernel supports BM=64 or BM=128");
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = kBlockK;  // 128
    static constexpr int kLanes = 256;                   // 8 waves: 2 M-waves (32 tok/pass) x 4 N-waves (32 rows)
#if defined(__GFX12__)
    [[maybe_unused]] static constexpr int kBkLd = 136;   // 17 qwords -> 0 bank conflicts for ds_read_b64
#else
    [[maybe_unused]] static constexpr int kBkLd = 144;   // 9x128b -> 0 bank conflicts for ds_read_b128
#endif
    [[maybe_unused]] static constexpr int kBkLdU32 = kBkLd / 4;
    [[maybe_unused]] static constexpr int kSaBytes = BM * kBkLd;
    [[maybe_unused]] static constexpr int kSbBytes = BN * kBkLd;
    [[maybe_unused]] static constexpr int kXsBytes = BM * 4;
    static constexpr int kLocal = (BM + BN) * 144 + kXsBytes;  // 27904 / 37376 B upper bound
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_WMMA
        MmaArgs a = a_in;
        const int8_t* dummy_w8 = nullptr;
        if (a.c.nkb == 0u) return;
        const auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int wave = lid >> 5;   // 0..7
        const int lane = lid & 31;   // 0..31
        const int wm = wave >> 2;    // 0..1 (32 tokens per 64-row pass)
        const int wn = wave & 3;     // 0..3 (32 rows)
        const int lo = lane & 15;
        const int hi = lane >> 4;

        int tm = 0, tn = 0;
        unpack_tile_128<Paired>(a, dummy_w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const int n_base = tn * BN;
        const uint32_t r0 = static_cast<uint32_t>(n_base + wn * 32 + lo);
        const uint32_t r1 = r0 + 16u;

        auto* base_u8 = a.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* sA = reinterpret_cast<int8_t*>(base_u8);
        auto* sB = sA + kSaBytes;
        auto* sB_u32 = reinterpret_cast<uint32_t*>(sB);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kSaBytes + kSbBytes);

        float acc[kMPass * 2][2][8] = {};
        using s8f = xe::wmma::s8f;

        const int ld_r0 = lid >> 3;
        const int ld_c16 = lid & 7;

        auto store16 = [](int8_t* dst, const u32x4& v) {
            auto* d2 = reinterpret_cast<u32x2*>(dst);
            d2[0] = u32x2{v[0], v[1]};
            d2[1] = u32x2{v[2], v[3]};
        };

        const uint32_t rt_w = static_cast<uint32_t>(tn * 8 + wave);
        const bool w_live = (rt_w * 16u < a.c.N);
        const uint32_t st_mask = (1u << a.c.state_bits) - 1u;
        const uint32_t a24 = a.c.mad_a24;
        const uint32_t mb = a.c.mad_b;
        const bool row_only_scale =
            (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && a.c.scale2 == nullptr);

        RawUnit<B, true> cur_r =
            fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt_w, 0u, static_cast<uint32_t>(lane), w_live);
        RawUnit<B, true> nxt_r{};

        auto run_wm_pass64 = [&](int pass_row0, float ws0, float ws1, float (&a00)[8], float (&a01)[8],
                                 float (&a10)[8], float (&a11)[8]) {
            xe::wmma::iv8 ci[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) ci[mt][nt] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
            for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                const size_t koff = static_cast<size_t>(16 * p + 8 * hi);
#else
                const size_t koff = static_cast<size_t>(16 * p);
#endif
                const s8f a0 =
                    *reinterpret_cast<const s8f*>(sA + static_cast<size_t>((pass_row0 + wm * 32 + lo) * kBkLd) + koff);
                const s8f a1 = *reinterpret_cast<const s8f*>(
                    sA + static_cast<size_t>((pass_row0 + wm * 32 + 16 + lo) * kBkLd) + koff);
                const s8f b0 = *reinterpret_cast<const s8f*>(sB + static_cast<size_t>((wn * 32 + lo) * kBkLd) + koff);
                const s8f b1 =
                    *reinterpret_cast<const s8f*>(sB + static_cast<size_t>((wn * 32 + 16 + lo) * kBkLd) + koff);
                ci[0][0] = xe::wmma::mad_s8(a0, b0, ci[0][0]);
                ci[0][1] = xe::wmma::mad_s8(a0, b1, ci[0][1]);
                ci[1][0] = xe::wmma::mad_s8(a1, b0, ci[1][0]);
                ci[1][1] = xe::wmma::mad_s8(a1, b1, ci[1][1]);
            }
            if (row_only_scale) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rr0 = pass_row0 + wm * 32 + xe::wmma::row_of(hi, e);
                    const int rr1 = rr0 + 16;
                    const float as0 = s_xs[rr0];
                    const float as1 = s_xs[rr1];
                    a00[e] = sycl::fma(static_cast<float>(ci[0][0][e]), as0, a00[e]);
                    a01[e] = sycl::fma(static_cast<float>(ci[0][1][e]), as0, a01[e]);
                    a10[e] = sycl::fma(static_cast<float>(ci[1][0][e]), as1, a10[e]);
                    a11[e] = sycl::fma(static_cast<float>(ci[1][1][e]), as1, a11[e]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rr0 = pass_row0 + wm * 32 + xe::wmma::row_of(hi, e);
                    const int rr1 = rr0 + 16;
                    const float as0 = s_xs[rr0];
                    const float as1 = s_xs[rr1];
                    a00[e] = sycl::fma(static_cast<float>(ci[0][0][e]), ws0 * as0, a00[e]);
                    a01[e] = sycl::fma(static_cast<float>(ci[0][1][e]), ws1 * as0, a01[e]);
                    a10[e] = sycl::fma(static_cast<float>(ci[1][0][e]), ws0 * as1, a10[e]);
                    a11[e] = sycl::fma(static_cast<float>(ci[1][1][e]), ws1 * as1, a11[e]);
                }
            }
        };

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            if (kb + 1u < a.c.nkb) {
                nxt_r = fetch_unit<B, true>(a.c.w_u32, a.c.nkb, a.c.run_tiles, rt_w, kb + 1u,
                                            static_cast<uint32_t>(lane), w_live);
            }

            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
#pragma unroll
            for (int r_step = 0; r_step < BM; r_step += 32) {
                const int rr = r_step + ld_r0;
                const int tok = t_base + rr;
                const u32x4 av =
                    (tok < a.M)
                        ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) +
                                                          k0)
                        : u32x4{0u, 0u, 0u, 0u};
                store16(sA + static_cast<size_t>(rr * kBkLd + ld_c16 * 16), av);
            }
            if (lid < BM) {
                const int t_xs = t_base + lid;
                s_xs[lid] = (t_xs < a.M) ? eval_act_scale(a, t_xs, kb) : 0.0f;
            }

            if (w_live) {
                uint32_t cw[4][RawUnit<B, true>::NW];
                uint32_t mw[4][RawUnit<B, true>::NW];
                build_trellis_columns<B>(cur_r, cw);
                build_trellis_mids<B>(cw, mw);
                dispatch_mad24(a24, [&](auto m24_tag) {
                    constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        sB_u32[static_cast<size_t>(wave * 16 + (15 - q)) * kBkLdU32 + static_cast<size_t>(lane)] =
                            pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                });
            } else {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    sB_u32[static_cast<size_t>(wave * 16 + q) * kBkLdU32 + static_cast<size_t>(lane)] = 0u;
                }
            }
            cur_r = nxt_r;
            sycl::group_barrier(grp);

            const float ws0 = (!row_only_scale && r0 < a.c.N) ? eval_fold_scale_dyn(a.c, r0, kb) : 1.0f;
            const float ws1 = (!row_only_scale && r1 < a.c.N) ? eval_fold_scale_dyn(a.c, r1, kb) : 1.0f;
            run_wm_pass64(0, ws0, ws1, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (t_base + 64 < a.M) {
                    run_wm_pass64(64, ws0, ws1, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                }
            }
            sycl::group_barrier(grp);
        }

        const float rsc0 = (r0 < a.c.N) ? eval_row_scale_dyn(a.c, r0) : 0.0f;
        const float rsc1 = (r1 < a.c.N) ? eval_row_scale_dyn(a.c, r1) : 0.0f;
        const bool full_n = (a.row_ids == nullptr) && (n_base + BN <= static_cast<int>(a.c.N));
        const bool fast_16 =
            full_n && ((a.y_bf16 != nullptr) || (a.y_f16 != nullptr)) && ((a.ldy & 7) == 0) &&
            (((reinterpret_cast<uintptr_t>(a.y_f16 != nullptr ? a.y_f16 : a.y_bf16)) & 15u) == 0u);
        const bool fast_f32 = full_n && (a.y_f16 == nullptr) && (a.y_bf16 == nullptr) && (a.y_f32 != nullptr) &&
                              !a.add && ((a.ldy & 3) == 0) && ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u);
        if (fast_16) {
            static_assert(kSaBytes + kSbBytes >= 64 * BN * 2, "dead LDS holds 64x128 16-bit coalesced epilogue tile");
            auto* s_epi = reinterpret_cast<uint16_t*>(base_u8);
            const uint32_t col0 = static_cast<uint32_t>(wn * 32 + lo);
            const uint32_t col1 = col0 + 16u;
            const bool is_f16 = (a.y_f16 != nullptr);
            uint16_t* dst = is_f16 ? a.y_f16 : a.y_bf16;
            const size_t col_off = static_cast<size_t>(n_base);
            auto store_epi_16_pass64 = [&](int pass_row0, const float (&a00)[8], const float (&a01)[8],
                                           const float (&a10)[8], const float (&a11)[8]) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t rr0 = static_cast<uint32_t>(wm * 32 + xe::wmma::row_of(hi, e));
                    const uint32_t rr1 = rr0 + 16u;
                    const float v00 = a00[e] * rsc0;
                    const float v01 = a01[e] * rsc1;
                    const float v10 = a10[e] * rsc0;
                    const float v11 = a11[e] * rsc1;
                    s_epi[static_cast<size_t>(rr0) * BN + col0] = is_f16 ? dev_hf_sat_bits(v00) : dev_bf16_from_f32(v00);
                    s_epi[static_cast<size_t>(rr0) * BN + col1] = is_f16 ? dev_hf_sat_bits(v01) : dev_bf16_from_f32(v01);
                    s_epi[static_cast<size_t>(rr1) * BN + col0] = is_f16 ? dev_hf_sat_bits(v10) : dev_bf16_from_f32(v10);
                    s_epi[static_cast<size_t>(rr1) * BN + col1] = is_f16 ? dev_hf_sat_bits(v11) : dev_bf16_from_f32(v11);
                }
                sycl::group_barrier(grp);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t idx = static_cast<uint32_t>(i * kLanes + lid);
                    const uint32_t rr = idx >> 4;
                    const uint32_t c8 = idx & 15u;
                    const int tok = t_base + pass_row0 + static_cast<int>(rr);
                    if (tok < a.M) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(s_epi + static_cast<size_t>(rr) * BN +
                                                                        static_cast<size_t>(c8) * 8u);
                        *reinterpret_cast<u32x4*>(dst + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) +
                                                  col_off + static_cast<size_t>(c8) * 8u) = v;
                    }
                }
            };
            store_epi_16_pass64(0, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (t_base + 64 < a.M) {
                    sycl::group_barrier(grp);
                    store_epi_16_pass64(64, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                }
            }
        } else if (fast_f32) {
            static_assert(kSaBytes + kSbBytes >= 32 * BN * 4, "dead LDS holds 32x128 FP32 coalesced epilogue tile");
            auto* s_epi = reinterpret_cast<float*>(base_u8);
            const uint32_t col0 = static_cast<uint32_t>(wn * 32 + lo);
            const uint32_t col1 = col0 + 16u;
            const size_t col_off = static_cast<size_t>(n_base);
            auto store_epi_f32_pass64 = [&](int pass_row0, const float (&a00)[8], const float (&a01)[8],
                                            const float (&a10)[8], const float (&a11)[8]) {
#pragma unroll
                for (int hp = 0; hp < 2; ++hp) {
                    if (wm == hp) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const uint32_t rr0 = static_cast<uint32_t>(xe::wmma::row_of(hi, e));
                            const uint32_t rr1 = rr0 + 16u;
                            s_epi[static_cast<size_t>(rr0) * BN + col0] = a00[e] * rsc0;
                            s_epi[static_cast<size_t>(rr0) * BN + col1] = a01[e] * rsc1;
                            s_epi[static_cast<size_t>(rr1) * BN + col0] = a10[e] * rsc0;
                            s_epi[static_cast<size_t>(rr1) * BN + col1] = a11[e] * rsc1;
                        }
                    }
                    sycl::group_barrier(grp);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t idx = static_cast<uint32_t>(i * kLanes + lid);
                        const uint32_t rr = idx >> 5;
                        const uint32_t c4 = idx & 31u;
                        const int tok = t_base + pass_row0 + hp * 32 + static_cast<int>(rr);
                        if (tok < a.M) {
                            const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(
                                s_epi + static_cast<size_t>(rr) * BN + static_cast<size_t>(c4) * 4u);
                            *reinterpret_cast<sycl::float4*>(
                                a.y_f32 + static_cast<size_t>(tok) * static_cast<size_t>(a.ldy) + col_off +
                                static_cast<size_t>(c4) * 4u) = v;
                        }
                    }
                    if (hp == 0) sycl::group_barrier(grp);
                }
            };
            store_epi_f32_pass64(0, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (t_base + 64 < a.M) {
                    sycl::group_barrier(grp);
                    store_epi_f32_pass64(64, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                }
            }
        } else {
            auto store_fallback_pass64 = [&](int pass_row0, const float (&a00)[8], const float (&a01)[8],
                                             const float (&a10)[8], const float (&a11)[8]) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tok0 = t_base + pass_row0 + wm * 32 + xe::wmma::row_of(hi, e);
                    const int tok1 = tok0 + 16;
                    store_out(a, tok0, r0, a00[e]);
                    store_out(a, tok0, r1, a01[e]);
                    store_out(a, tok1, r0, a10[e]);
                    store_out(a, tok1, r1, a11[e]);
                }
            };
            store_fallback_pass64(0, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (t_base + 64 < a.M) {
                    store_fallback_pass64(64, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

template<int B> using WmFused64 = IqrWmFusedGemmKernel<B, false, 64>;
template<int B> using WmFused64Pair = IqrWmFusedGemmKernel<B, true, 64>;
using WmI8Gemm64 = IqrWmI8GemmKernel<false, 64>;
using WmI8Gemm64Pair = IqrWmI8GemmKernel<true, 64>;
using WmI8Gemm128 = IqrWmI8GemmKernel<false, 128>;
using WmI8Gemm128Pair = IqrWmI8GemmKernel<true, 128>;
template<int B> using WmSmall = IqrWmSmallKernel<B, false>;
template<int B> using WmSmallPair = IqrWmSmallKernel<B, false, true>;
template<int B> using WmSmallVh = IqrWmSmallKernel<B, true>;
template<int B> using WmPref32 = IqrWmPrefillKernel<B, 2, false>;
template<int B> using WmPref64 = IqrWmPrefillKernel<B, 4, false>;
template<int B> using WmPref16Vh = IqrWmPrefillKernel<B, 1, true>;

// ============================================================================
// 4. Portable joint_matrix 16x16x16 fallback (sm_72..75 / other 32-lane GPUs)
// ============================================================================

template<int B, bool VHEAD, bool Paired = false>
struct IqrJmPrefillKernel {
    static constexpr int kLanes = 128;
    static constexpr int BN = 64;
    static constexpr int NT = VHEAD ? 1 : 2;
    static constexpr int BM = NT * 16;
    static constexpr int kTrLd = 36;
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kSaBytes = BM * kBlockK * (VHEAD ? 2 : 1);
    static constexpr int kLocal = kSaBytes + 4 * kTrDwords * 4;
    MmaArgs a_in;
    std::conditional_t<Paired, PairSide, EmptyPair> pr{};

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MMA_JOINT
        MmaArgs a = a_in;
        const int8_t* dummy_w8 = nullptr;
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());

        int tm = 0, tn = 0;
        unpack_tile_128<Paired, BN>(a, dummy_w8, pr, static_cast<int>(it.get_group(0)), BM, tm, tn);

        const int t_base = tm * BM;
        const uint32_t rt = static_cast<uint32_t>(tn * 4 + sgid);
        const uint32_t row0 = rt * 16u;
        const bool sg_live = (row0 < a.c.N);

        const auto base = a.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto sA_hi = local_as<int8_t>(base);
        auto sA_lo = local_as<int8_t>(base + (VHEAD ? (BM * kBlockK) : 0));
        const auto tr_ptr = base + kSaBytes + static_cast<ptrdiff_t>(sgid) * ptrdiff_t{kTrDwords} * 4;
        auto* s_tr = reinterpret_cast<uint32_t*>(tr_ptr.get());
        auto s_tr_i8 = local_as<int8_t>(tr_ptr);
        auto cp_hi = local_as<int32_t>(tr_ptr);
        auto cp_lo = local_as<int32_t>(tr_ptr + 1024);

        float acc[NT][8] = {};

        auto load_sA = [&](auto dst, const int8_t* src_x, uint32_t kb) {
            constexpr int kChunks = (BM * kBlockK) / 16;
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
#pragma unroll
            for (int c = lid; c < kChunks; c += kLanes) {
                const int rr = c >> 3;
                const int c16 = c & 7;
                const int tok = t_base + rr;
                const u32x4 v =
                    (tok < a.M)
                        ? *reinterpret_cast<const u32x4*>(src_x + static_cast<size_t>(tok) * static_cast<size_t>(a.c.K) +
                                                          k0 + static_cast<size_t>(c16) * 16u)
                        : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(dst.get() + static_cast<size_t>(rr) * kBlockK + static_cast<size_t>(c16) * 16u) =
                    v;
            }
        };

        for (uint32_t kb = 0; kb < a.c.nkb; ++kb) {
            load_sA(sA_hi, a.xq, kb);
            if constexpr (VHEAD) load_sA(sA_lo, a.xq_lo, kb);
            if (sg_live) {
                decode_unit_to_str32<B, kTrLd>(a.c, rt, kb, lane, s_tr);
            }
            sycl::group_barrier(grp);

            if (sg_live) {
                mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 16, 16> ch0, ch1, cl0;
                mx::joint_matrix_fill(sg, ch0, 0);
                if constexpr (NT == 2) mx::joint_matrix_fill(sg, ch1, 0);
                if constexpr (VHEAD) mx::joint_matrix_fill(sg, cl0, 0);

#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 16, 16, mx::layout::col_major> bm;
                    mx::joint_matrix_load(sg, bm, s_tr_i8 + static_cast<ptrdiff_t>(p) * 16, size_t{kTrLd} * 4u);
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 16, 16, mx::layout::row_major> am;
                    mx::joint_matrix_load(sg, am, sA_hi + static_cast<ptrdiff_t>(p) * 16, kBlockK);
                    mx::joint_matrix_mad(sg, ch0, am, bm, ch0);
                    if constexpr (NT == 2) {
                        mx::joint_matrix_load(sg, am, sA_hi + ptrdiff_t{16} * kBlockK + static_cast<ptrdiff_t>(p) * 16,
                                              kBlockK);
                        mx::joint_matrix_mad(sg, ch1, am, bm, ch1);
                    }
                    if constexpr (VHEAD) {
                        mx::joint_matrix_load(sg, am, sA_lo + static_cast<ptrdiff_t>(p) * 16, kBlockK);
                        mx::joint_matrix_mad(sg, cl0, am, bm, cl0);
                    }
                }
                sycl::group_barrier(sg);

                auto fold_jm = [&](int nt) {
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int idx = lane + i * 32;
                        const int tok = t_base + nt * 16 + (idx >> 4);
                        const uint32_t r = row0 + static_cast<uint32_t>(idx & 15);
                        if (tok < a.M && r < a.c.N) {
                            const float ws = eval_fold_scale_dyn(a.c, r, kb);
                            const float as = eval_act_scale(a, tok, kb);
                            const float dv =
                                VHEAD ? (128.0f * static_cast<float>(cp_hi[idx]) + static_cast<float>(cp_lo[idx]))
                                      : static_cast<float>(cp_hi[idx]);
                            acc[nt][i] = sycl::fma(dv, ws * as, acc[nt][i]);
                        }
                    }
                    sycl::group_barrier(sg);
                };
                mx::joint_matrix_store(sg, ch0, cp_hi, 16, mx::layout::row_major);
                if constexpr (VHEAD) mx::joint_matrix_store(sg, cl0, cp_lo, 16, mx::layout::row_major);
                fold_jm(0);
                if constexpr (NT == 2) {
                    mx::joint_matrix_store(sg, ch1, cp_hi, 16, mx::layout::row_major);
                    fold_jm(1);
                }
            }
            sycl::group_barrier(grp);
        }

        if (sg_live) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int idx = lane + i * 32;
                    store_out(a, t_base + nt * 16 + (idx >> 4), row0 + static_cast<uint32_t>(idx & 15), acc[nt][i]);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

template<int B> using JmPref32 = IqrJmPrefillKernel<B, false>;
template<int B> using JmPref32Pair = IqrJmPrefillKernel<B, false, true>;
template<int B> using JmPref16Vh = IqrJmPrefillKernel<B, true>;

// ============================================================================
// W0-3 budgeted int8 dequant scratch (fallback when fused large-tile cannot run)
// ============================================================================

int8_t* acquire_i8_scratch(sycl::queue& q, void* stream, size_t bytes) {
    if (bytes == 0 || bytes > kMaxI8ScratchBytes) return nullptr;
    const size_t alloc_bytes = align256(bytes);
    const int ordinal = core::Runtime::of_queue(q).ordinal();
    const core::BudgetGrant grant = core::PrefillVramBudget::for_device(ordinal).acquire(
        core::BudgetSlot::AuxIqrScratch, alloc_bytes, alloc_bytes, 256u, stream);
    return grant.ok() ? static_cast<int8_t*>(grant.ptr) : nullptr;
}

// ============================================================================
// Capability probing & kernel launch dispatch
// ============================================================================

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

template<class KT>
bool builds(sycl::queue& q) {
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()},
                                                                       {sycl::get_kernel_id<KT>()});
        return true;
    } catch (const sycl::exception&) {
        return false;
    }
}

bool reported_i8(const std::vector<mx::combination>& combos, size_t m, size_t n, size_t k) {
    for (const auto& c : combos) {
        const bool mm = c.msize == m || (c.msize == 0 && c.max_msize >= m);
        const bool nn = c.nsize == n || (c.nsize == 0 && c.max_nsize >= n);
        const bool kk = c.ksize == k || (c.ksize == 0 && c.max_ksize >= k);
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
            c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && mm && nn && kk) {
            return true;
        }
    }
    return false;
}

bool nv_mma_built(sycl::queue& q) {
    sycl::queue probe(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    int* out = sycl::malloc_device<int>(1, probe);
    if (!out) return false;
    int res = 0;
    try {
        probe.parallel_for(sycl::nd_range<1>(1, 1), IqrNvProbe{out});
        probe.memcpy(&res, out, sizeof(int)).wait();
    } catch (const sycl::exception&) {
        res = 0;
    }
    sycl::free(out, probe);
    return res == 1;
}

int detect_backend(sycl::queue& q) {
    static core::PerDevice<int> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (no_xmx()) return 0;
        const sycl::device d = q.get_device();
        const size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
        const size_t wgm = d.get_info<sycl::info::device::max_work_group_size>();
        if (xe::amd_wmma(d)) {
            return (lmem >= static_cast<size_t>(WmPref64<3>::kLocal) && wgm >= 256u && builds<WmPref32<3>>(q)) ? 3 : 0;
        }
        const auto combos = matrix_combinations(d);
        const size_t xmx16_lmem = std::max<size_t>(
            static_cast<size_t>(Xmx16Pref32<3>::kLocal),
            std::max<size_t>(static_cast<size_t>(Xmx16Small16<3>::kLocal), static_cast<size_t>(Xmx16Small16Vh<3>::kLocal)));
        if (lmem >= xmx16_lmem && wgm >= 256u && xe::has_sub_group(d, 16) && reported_i8(combos, 8, 16, 32) &&
            builds<Xmx16Pref32<3>>(q)) {
            return 1;
        }
        if (lmem >= static_cast<size_t>(Xmx8Pref32<3>::kLocal) && wgm >= 64u && xe::has_sub_group(d, 8) &&
            reported_i8(combos, 8, 8, 32) && builds<Xmx8Pref32<3>>(q)) {
            return 2;
        }
        if (lmem >= static_cast<size_t>(NvPref32<3>::kLocal) && wgm >= 256u && xe::has_sub_group(d, 32) &&
            reported_i8(combos, 16, 16, 16) && nv_mma_built(q) && builds<NvPref32<3>>(q)) {
            return 4;
        }
        if (lmem >= static_cast<size_t>(JmPref32<3>::kLocal) && wgm >= 128u && xe::has_sub_group(d, 32) &&
            reported_i8(combos, 16, 16, 16) && builds<JmPref32<3>>(q)) {
            return 5;
        }
        return 0;
    });
}

template<class KT>
sycl::event launch_small(sycl::queue& q, const MmaArgs& a) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        MmaArgs ff = a;
        ff.lm = lm;
        const size_t groups = static_cast<size_t>((a.c.N + 15u) / 16u);
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{ff});
    });
}

template<class KT>
sycl::event launch_small_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        MmaArgs ff = a;
        ff.lm = lm;
        const size_t groups = static_cast<size_t>(pr.n_tn0) + static_cast<size_t>((pr.c1.N + 15u) / 16u);
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{ff, pr});
    });
}

template<class KT>
sycl::event launch_prefill(sycl::queue& q, const MmaArgs& a) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        MmaArgs ff = a;
        ff.lm = lm;
        const size_t n_tn = static_cast<size_t>((static_cast<int>(a.c.N) + KT::BN - 1) / KT::BN);
        const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
        const size_t groups = n_tn * n_tm;
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{ff});
    });
}

template<class KT>
sycl::event launch_prefill_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        MmaArgs ff = a;
        ff.lm = lm;
        const size_t n_tn =
            static_cast<size_t>(pr.n_tn0) + static_cast<size_t>((static_cast<int>(pr.c1.N) + KT::BN - 1) / KT::BN);
        const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
        const size_t groups = n_tn * n_tm;
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{ff, pr});
    });
}

template<class KT>
sycl::event launch_i8_gemm(sycl::queue& q, const MmaArgs& a, const int8_t* w8) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        MmaArgs ff = a;
        ff.lm = lm;
        const size_t n_tn = static_cast<size_t>((static_cast<int>(a.c.N) + KT::BN - 1) / KT::BN);
        const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
        const size_t groups = n_tn * n_tm;
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{ff, w8});
    });
}

template<class KT>
sycl::event launch_i8_gemm_pair(sycl::queue& q, const MmaArgs& a, const int8_t* w8, const PairSide& pr) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        MmaArgs ff = a;
        ff.lm = lm;
        const size_t n_tn =
            static_cast<size_t>(pr.n_tn0) + static_cast<size_t>((static_cast<int>(pr.c1.N) + KT::BN - 1) / KT::BN);
        const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
        const size_t groups = n_tn * n_tm;
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{ff, w8, pr});
    });
}

template<int B>
sycl::event launch_dequant_i8(sycl::queue& q, const DevCtx& c, int8_t* dst, float* ws_kn, uint32_t ws_ld = 0u) {
    using KT = IqrDequantToI8Kernel<B>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        const size_t total = static_cast<size_t>(c.N / 16u) * static_cast<size_t>(c.nkb);
        const size_t groups = (total + static_cast<size_t>(KT::kWaves) - 1u) / static_cast<size_t>(KT::kWaves);
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{c, dst, ws_kn, ws_ld, lm});
    });
}

template<int G, int KBITS>
sycl::event launch_dequant_madg_i8(sycl::queue& q, const DevCtx& c, int8_t* dst, float* ws_kn = nullptr,
                                   uint32_t ws_ld = 0u) {
    using K_t = IqrDequantMadgToI8Kernel<G, KBITS>;
    const size_t total = static_cast<size_t>(c.N / 16u) * static_cast<size_t>(c.nkb);
    const size_t groups = (total + static_cast<size_t>(K_t::kWaves) - 1u) / static_cast<size_t>(K_t::kWaves);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(K_t::kLocal)), h);
        h.parallel_for(sycl::nd_range<1>(groups * K_t::kLanes, K_t::kLanes), K_t{c, dst, ws_kn, ws_ld, lm});
    });
}

sycl::event dispatch_dequant_madg_i8(sycl::queue& q, const DevCtx& c, int8_t* dst, float* ws_kn = nullptr,
                                     uint32_t ws_ld = 0u) {
    if (c.g == 4u && c.bits == 5u) return launch_dequant_madg_i8<4, 5>(q, c, dst, ws_kn, ws_ld);
    if (c.g == 2u && c.bits == 3u) return launch_dequant_madg_i8<2, 3>(q, c, dst, ws_kn, ws_ld);
    if (c.g == 4u && c.bits == 7u) return launch_dequant_madg_i8<4, 7>(q, c, dst, ws_kn, ws_ld);
    if (c.g == 2u && c.bits == 5u) return launch_dequant_madg_i8<2, 5>(q, c, dst, ws_kn, ws_ld);
    throw core::DeviceError("iqr_mma: unsupported mix.madg (g, k) tuple");
}

inline int madg_b_code_mma(int g, int kbits) noexcept {
    if (g == 4 && kbits == 5) return 10;
    if (g == 2 && kbits == 3) return 11;
    if (g == 4 && kbits == 7) return 12;
    if (g == 2 && kbits == 5) return 13;
    return 0;
}

sycl::event dispatch_dequant_i8(sycl::queue& q, const DevCtx& c, int b, int8_t* dst, float* ws_kn,
                                uint32_t ws_ld = 0u) {
    if (b >= 10) return dispatch_dequant_madg_i8(q, c, dst, ws_kn, ws_ld);
    switch (b) {
        case 2: return launch_dequant_i8<2>(q, c, dst, ws_kn, ws_ld);
        case 3: return launch_dequant_i8<3>(q, c, dst, ws_kn, ws_ld);
        case 4: return launch_dequant_i8<4>(q, c, dst, ws_kn, ws_ld);
        case 5: return launch_dequant_i8<5>(q, c, dst, ws_kn, ws_ld);
        case 6: return launch_dequant_i8<6>(q, c, dst, ws_kn, ws_ld);
        default: return launch_dequant_i8<7>(q, c, dst, ws_kn, ws_ld);
    }
}

sycl::event launch_extract_scales(sycl::queue& q, const DevCtx& c, float* ws_kn) {
    const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
    const size_t n_grp = static_cast<size_t>(g256 ? (c.nkb >> 1) : c.nkb);
    const size_t total = n_grp * static_cast<size_t>(c.N);
    const size_t groups =
        (total + static_cast<size_t>(IqrExtractScalesKernel::kLanes) - 1u) / static_cast<size_t>(IqrExtractScalesKernel::kLanes);
    return q.parallel_for(
        sycl::nd_range<1>(groups * static_cast<size_t>(IqrExtractScalesKernel::kLanes),
                          static_cast<size_t>(IqrExtractScalesKernel::kLanes)),
        IqrExtractScalesKernel{c, ws_kn});
}

template<template<int> class KT, bool SMALL, bool Paired = false>
sycl::event dispatch_b_all(sycl::queue& q, const MmaArgs& a, int b,
                           const std::conditional_t<Paired, PairSide, EmptyPair>& pr = {}) {
    auto run = [&](auto tag) {
        constexpr int BV = decltype(tag)::value;
        if constexpr (Paired) {
            if constexpr (SMALL) return launch_small_pair<KT<BV>>(q, a, pr);
            else return launch_prefill_pair<KT<BV>>(q, a, pr);
        } else {
            if constexpr (SMALL) return launch_small<KT<BV>>(q, a);
            else return launch_prefill<KT<BV>>(q, a);
        }
    };
    switch (b) {
        case 2: return run(std::integral_constant<int, 2>{});
        case 3: return run(std::integral_constant<int, 3>{});
        case 4: return run(std::integral_constant<int, 4>{});
        case 5: return run(std::integral_constant<int, 5>{});
        case 6: return run(std::integral_constant<int, 6>{});
        case 7: return run(std::integral_constant<int, 7>{});
        case 10: return run(std::integral_constant<int, 10>{});
        case 11: return run(std::integral_constant<int, 11>{});
        case 12: return run(std::integral_constant<int, 12>{});
        case 13: return run(std::integral_constant<int, 13>{});
        default: return run(std::integral_constant<int, 8>{});
    }
}

template<template<int> class KT, bool SMALL>
sycl::event dispatch_b_mad(sycl::queue& q, const MmaArgs& a, int b) {
    auto run = [&](auto tag) {
        constexpr int BV = decltype(tag)::value;
        if constexpr (SMALL) return launch_small<KT<BV>>(q, a);
        else return launch_prefill<KT<BV>>(q, a);
    };
    switch (b) {
        case 2: return run(std::integral_constant<int, 2>{});
        case 3: return run(std::integral_constant<int, 3>{});
        case 4: return run(std::integral_constant<int, 4>{});
        case 5: return run(std::integral_constant<int, 5>{});
        case 6: return run(std::integral_constant<int, 6>{});
        default: return run(std::integral_constant<int, 7>{});
    }
}

template<template<int> class KT>
sycl::event dispatch_b_mad_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr, int b) {
    auto run = [&](auto tag) {
        constexpr int BV = decltype(tag)::value;
        return launch_prefill_pair<KT<BV>>(q, a, pr);
    };
    switch (b) {
        case 2: return run(std::integral_constant<int, 2>{});
        case 3: return run(std::integral_constant<int, 3>{});
        case 4: return run(std::integral_constant<int, 4>{});
        case 5: return run(std::integral_constant<int, 5>{});
        case 6: return run(std::integral_constant<int, 6>{});
        default: return run(std::integral_constant<int, 7>{});
    }
}

bool iqr_esimd_enabled() noexcept {
    static const bool on = strata::env_auto("IQR_ESIMD") != 0;
    return on;
}

bool mma_esimd_usable(const sycl::device& d) {
    static core::PerDevice<bool> per_device;
    return per_device.get(d, [&d] { return xe::int8_dpas16(d); });
}

bool mma_esimd8_usable(const sycl::device& d) {
    static core::PerDevice<bool> per_device;
    return per_device.get(d, [&d] { return xe::int8_dpas8(d); });
}

template<class KT>
bool mma_esimd_fits(const sycl::device& d) noexcept {
    return d.get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(KT::kLocal) &&
           d.get_info<sycl::info::device::max_work_group_size>() >= static_cast<size_t>(KT::kThreads);
}

bool mma_esimd_xq_ok(const int8_t* xq) noexcept {
    return xq != nullptr && (reinterpret_cast<uintptr_t>(xq) & 15u) == 0u;
}

bool mma_esimd_w8_ok(const void* ptr, const DevCtx& c) noexcept {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & 63u) == 0u && c.N > 0u && (c.K & 63u) == 0u;
}

bool mma_esimd8_w8_ok(const void* ptr, const DevCtx& c) noexcept {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u && c.N > 0u && (c.K & 127u) == 0u;
}

EsimdMmaArgs make_esimd_args(const MmaArgs& a, const int8_t* w8 = nullptr) noexcept {
    EsimdMmaArgs e{};
    e.c = a.c;
    e.w8 = w8;
    e.xq = a.xq;
    e.xs = a.xs;
    e.y_f32 = a.y_f32;
    e.y_bf16 = a.y_bf16;
    e.y_f16 = a.y_f16;
    e.ldy = a.ldy;
    e.M = a.M;
    e.add = a.add;
    return e;
}

template<class KT>
sycl::event launch_esimd_gemm(sycl::queue& q, const MmaArgs& a, const int8_t* w8 = nullptr) {
    const size_t n_tn = static_cast<size_t>((static_cast<int>(a.c.N) + KT::BN - 1) / KT::BN);
    const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
    const size_t groups = n_tn * n_tm;
    return q.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kThreads), static_cast<size_t>(KT::kThreads)),
                          KT{make_esimd_args(a, w8)});
}

template<class KT>
sycl::event launch_esimd_gemm_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr, const int8_t* w8 = nullptr) {
    const size_t n_tn =
        static_cast<size_t>(pr.n_tn0) + static_cast<size_t>((static_cast<int>(pr.c1.N) + KT::BN - 1) / KT::BN);
    const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
    const size_t groups = n_tn * n_tm;
    return q.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kThreads), static_cast<size_t>(KT::kThreads)),
                          KT{make_esimd_args(a, w8), pr});
}

template<template<int> class KT>
sycl::event dispatch_esimd_mad_b(sycl::queue& q, const MmaArgs& a, int b, const int8_t* w8 = nullptr) {
    switch (b) {
        case 2: return launch_esimd_gemm<KT<2>>(q, a, w8);
        case 3: return launch_esimd_gemm<KT<3>>(q, a, w8);
        case 4: return launch_esimd_gemm<KT<4>>(q, a, w8);
        case 5: return launch_esimd_gemm<KT<5>>(q, a, w8);
        case 6: return launch_esimd_gemm<KT<6>>(q, a, w8);
        default: return launch_esimd_gemm<KT<7>>(q, a, w8);
    }
}

template<template<int> class KT>
sycl::event dispatch_esimd_mad_b_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr, int b,
                                      const int8_t* w8 = nullptr) {
    switch (b) {
        case 2: return launch_esimd_gemm_pair<KT<2>>(q, a, pr, w8);
        case 3: return launch_esimd_gemm_pair<KT<3>>(q, a, pr, w8);
        case 4: return launch_esimd_gemm_pair<KT<4>>(q, a, pr, w8);
        case 5: return launch_esimd_gemm_pair<KT<5>>(q, a, pr, w8);
        case 6: return launch_esimd_gemm_pair<KT<6>>(q, a, pr, w8);
        default: return launch_esimd_gemm_pair<KT<7>>(q, a, pr, w8);
    }
}

inline bool esimd_fast_side_ok(const DevCtx& c, const float* y_f32, const uint16_t* y_bf16, const uint16_t* y_f16,
                               int64_t ldy, bool add, int b) noexcept {
    if (b < 2 || b > 7 || add || y_f16 != nullptr) return false;
    if (c.state_bits != 16u || c.scale_kind != static_cast<uint32_t>(ScaleKind::RowF32) || c.scale2 != nullptr) {
        return false;
    }
    if ((c.N & 127u) != 0u || (ldy & 15) != 0) return false;
    const uintptr_t p = y_bf16 != nullptr ? reinterpret_cast<uintptr_t>(y_bf16) : reinterpret_cast<uintptr_t>(y_f32);
    return (p & 15u) == 0u;
}

template<template<int> class KT>
sycl::event dispatch_esimd_b(sycl::queue& q, const MmaArgs& a, int b, const int8_t* w8 = nullptr) {
    switch (b) {
        case 2: return launch_esimd_gemm<KT<2>>(q, a, w8);
        case 3: return launch_esimd_gemm<KT<3>>(q, a, w8);
        case 4: return launch_esimd_gemm<KT<4>>(q, a, w8);
        case 5: return launch_esimd_gemm<KT<5>>(q, a, w8);
        case 6: return launch_esimd_gemm<KT<6>>(q, a, w8);
        case 7: return launch_esimd_gemm<KT<7>>(q, a, w8);
        default: return launch_esimd_gemm<KT<8>>(q, a, w8);
    }
}

template<class KT>
sycl::event launch_esimd_het_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr, int b0, int b1) {
    const size_t n_tn =
        static_cast<size_t>(pr.n_tn0) + static_cast<size_t>((static_cast<int>(pr.c1.N) + KT::BN - 1) / KT::BN);
    const size_t n_tm = static_cast<size_t>((a.M + KT::BM - 1) / KT::BM);
    const size_t groups = n_tn * n_tm;
    return q.parallel_for(
        sycl::nd_range<1>(groups * static_cast<size_t>(KT::kThreads), static_cast<size_t>(KT::kThreads)),
        KT{make_esimd_args(a, nullptr), pr, b0, b1});
}

template<template<int> class KT>
sycl::event dispatch_esimd_b_pair(sycl::queue& q, const MmaArgs& a, const PairSide& pr, int b,
                                  const int8_t* w8 = nullptr) {
    switch (b) {
        case 2: return launch_esimd_gemm_pair<KT<2>>(q, a, pr, w8);
        case 3: return launch_esimd_gemm_pair<KT<3>>(q, a, pr, w8);
        case 4: return launch_esimd_gemm_pair<KT<4>>(q, a, pr, w8);
        case 5: return launch_esimd_gemm_pair<KT<5>>(q, a, pr, w8);
        case 6: return launch_esimd_gemm_pair<KT<6>>(q, a, pr, w8);
        case 7: return launch_esimd_gemm_pair<KT<7>>(q, a, pr, w8);
        default: return launch_esimd_gemm_pair<KT<8>>(q, a, pr, w8);
    }
}

template<class KT>
bool i8_kernel_ok(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        return d.get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(KT::kLocal) &&
               d.get_info<sycl::info::device::max_work_group_size>() >= static_cast<size_t>(KT::kLanes) &&
               builds<KT>(q);
    });
}

template<template<int> class KT>
bool fused_large_ok(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        return d.get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(KT<3>::kLocal) &&
               d.get_info<sycl::info::device::max_work_group_size>() >= static_cast<size_t>(KT<3>::kLanes) &&
               builds<KT<3>>(q);
    });
}

int m_tune_bucket(int M) noexcept {
    if (M <= 64) return 64;
    if (M <= 128) return 128;
    if (M <= 256) return 256;
    if (M <= 512) return 512;
    if (M <= 1024) return 1024;
    if (M <= 2048) return 2048;
    if (M <= 4096) return 4096;
    return 8192;
}

struct MmaPickTable {
    std::mutex mu;
    std::map<std::tuple<int, int, int, int, int, int, int>, int> single;
    std::map<std::tuple<int, int, int, int, int, int, int, int, int, int>, int> pair;
};

MmaPickTable& mma_pick_table(sycl::queue& q) {
    static core::PerDevice<std::shared_ptr<MmaPickTable>> per_device;
    return *per_device.get(q.get_device(), [] { return std::make_shared<MmaPickTable>(); });
}

bool esimd_fused_single_ok(sycl::queue& q, int backend, const MmaArgs& a, int b) {
    if ((backend != 1 && backend != 2) || prefill::prefill_fp32_ref_enabled() || !iqr_esimd_enabled()) return false;
    const sycl::device d = q.get_device();
    if (!mma_esimd_xq_ok(a.xq)) return false;
    if (backend == 1) {
        if (!mma_esimd_usable(d)) return false;
        if (b >= 2 && b <= 7) return mma_esimd_fits<Xmx128Esimd64<4>>(d);
        if (b == 8) return mma_esimd_fits<Xmx128Esimd64<8>>(d) && mma_esimd_w8_ok(a.c.w_u32, a.c);
        return false;
    }
    if (!mma_esimd8_usable(d)) return false;
    if (b >= 2 && b <= 7) return mma_esimd_fits<Xmx8Esimd64<4>>(d);
    if (b == 8) return mma_esimd_fits<Xmx8Esimd64<8>>(d) && mma_esimd8_w8_ok(a.c.w_u32, a.c);
    return false;
}

bool esimd_fused_pair_ok(sycl::queue& q, int backend, const MmaArgs& a0, const PairSide& pr, int b) {
    if ((backend != 1 && backend != 2) || prefill::prefill_fp32_ref_enabled() || !iqr_esimd_enabled()) return false;
    const sycl::device d = q.get_device();
    if (!mma_esimd_xq_ok(a0.xq)) return false;
    if (backend == 1) {
        if (!mma_esimd_usable(d)) return false;
        if (b >= 2 && b <= 7) return mma_esimd_fits<Xmx128Esimd64Pair<4>>(d);
        if (b == 8) {
            return mma_esimd_fits<Xmx128Esimd64Pair<8>>(d) && mma_esimd_w8_ok(a0.c.w_u32, a0.c) &&
                   mma_esimd_w8_ok(pr.c1.w_u32, pr.c1);
        }
        return false;
    }
    if (!mma_esimd8_usable(d)) return false;
    if (b >= 2 && b <= 7) return mma_esimd_fits<Xmx8Esimd64Pair<4>>(d);
    if (b == 8) {
        return mma_esimd_fits<Xmx8Esimd64Pair<8>>(d) && mma_esimd8_w8_ok(a0.c.w_u32, a0.c) &&
               mma_esimd8_w8_ok(pr.c1.w_u32, pr.c1);
    }
    return false;
}

bool fused_large_supported(sycl::queue& q, int backend, const MmaArgs& a, int b) {
    if (prefill::prefill_fp32_ref_enabled()) return false;
    if (esimd_fused_single_ok(q, backend, a, b)) return true;
    if (b < 2 || b > 7) return false;
    if (backend == 1) return fused_large_ok<Xmx16Fused64>(q);
    if (backend == 3) return fused_large_ok<WmFused64>(q);
    if (backend == 4) return fused_large_ok<NvFused64>(q);
    return false;
}

bool fused_pair_supported(sycl::queue& q, int backend, const MmaArgs& a0, const PairSide& pr, int b) {
    if (prefill::prefill_fp32_ref_enabled()) return false;
    if (esimd_fused_pair_ok(q, backend, a0, pr, b)) return true;
    if (b < 2 || b > 7) return false;
    if (backend == 1) return fused_large_ok<Xmx16Fused64Pair>(q);
    if (backend == 3) return fused_large_ok<WmFused64Pair>(q);
    if (backend == 4) return fused_large_ok<NvFused64Pair>(q);
    return false;
}

template<bool Paired>
bool nv_i8_128_ok(sycl::queue& q) {
    using KT = IqrNvI8Gemm128Kernel<Paired>;
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        return i8_kernel_ok<KT>(q) && xe::kernel_work_group<KT>(q) >= static_cast<size_t>(KT::kLanes);
    });
}

bool own_i8_supported(sycl::queue& q, int backend, bool paired) {
    if (backend == 1) {
        if (iqr_esimd_enabled() && mma_esimd_usable(q.get_device())) {
            const sycl::device d = q.get_device();
            if (paired ? mma_esimd_fits<Xmx128Esimd64Pair<8>>(d) : mma_esimd_fits<Xmx128Esimd64<8>>(d)) return true;
        }
        return paired ? i8_kernel_ok<IqrXmx16I8GemmKernel<true>>(q) : i8_kernel_ok<IqrXmx16I8GemmKernel<false>>(q);
    }
    if (backend == 2) {
        if (iqr_esimd_enabled() && mma_esimd8_usable(q.get_device())) {
            const sycl::device d = q.get_device();
            if (paired ? mma_esimd_fits<Xmx8Esimd64Pair<8>>(d) : mma_esimd_fits<Xmx8Esimd64<8>>(d)) return true;
        }
        return false;
    }
    if (backend == 3) return true;
    if (backend == 4) {
        return q.get_device().get_info<sycl::info::device::local_mem_size>() >=
               static_cast<size_t>(IqrNvI8GemmKernel<false>::kLocal);
    }
    return false;
}

bool exec_single_mma_choice(sycl::queue& q, void* stream, int backend, const MmaArgs& a, int b, int choice,
                            sycl::event& ev) {
    if (choice == 0) {
        if (!fused_large_supported(q, backend, a, b)) return false;
        if (esimd_fused_single_ok(q, backend, a, b)) {
            const sycl::device d = q.get_device();
            if (backend == 2) {
                if (esimd_fast_side_ok(a.c, a.y_f32, a.y_bf16, a.y_f16, a.ldy, a.add, b)) {
                    ev = dispatch_esimd_mad_b<Xmx8Esimd64Fast>(q, a, b);
                } else {
                    ev = dispatch_esimd_b<Xmx8Esimd64>(q, a, b);
                }
                return true;
            }
            const bool use_m128 =
                (a.M >= 96) && (b == 8 ? mma_esimd_fits<Xmx128Esimd128<8>>(d) : mma_esimd_fits<Xmx128Esimd128<4>>(d));
            if (use_m128 && esimd_fast_side_ok(a.c, a.y_f32, a.y_bf16, a.y_f16, a.ldy, a.add, b)) {
                ev = dispatch_esimd_mad_b<Xmx128Esimd128Fast>(q, a, b);
            } else {
                ev = use_m128 ? dispatch_esimd_b<Xmx128Esimd128>(q, a, b) : dispatch_esimd_b<Xmx128Esimd64>(q, a, b);
            }
            return true;
        }
        if (backend == 1) ev = dispatch_b_mad<Xmx16Fused64, false>(q, a, b);
        else if (backend == 3) ev = dispatch_b_mad<WmFused64, false>(q, a, b);
        else ev = dispatch_b_mad<NvFused64, false>(q, a, b);
        return true;
    }
    const bool g256 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
    const int64_t group_k = g256 ? 256 : kBlockK;
    const size_t n_grp = static_cast<size_t>(g256 ? (a.c.nkb >> 1) : a.c.nkb);
    if (choice == 1) {
        if (!own_i8_supported(q, backend, false)) return false;
        const int8_t* w8 = nullptr;
        if (b == 8) {
            w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
        } else {
            if (b < 8 && a.M <= 64) return false;
            const size_t w_bytes = align256(static_cast<size_t>(a.c.N) * static_cast<size_t>(a.c.K));
            int8_t* scr = acquire_i8_scratch(q, stream, w_bytes);
            if (!scr) return false;
            (void) dispatch_dequant_i8(q, a.c, b, scr, nullptr);
            w8 = scr;
        }
        if (backend == 1) {
            const sycl::device d = q.get_device();
            if (iqr_esimd_enabled() && mma_esimd_usable(d) && mma_esimd_xq_ok(a.xq) && mma_esimd_w8_ok(w8, a.c) &&
                mma_esimd_fits<Xmx128Esimd64<8>>(d)) {
                const bool use_m128 = (a.M >= 96) && mma_esimd_fits<Xmx128Esimd128<8>>(d);
                ev = use_m128 ? launch_esimd_gemm<Xmx128Esimd128<8>>(q, a, w8)
                              : launch_esimd_gemm<Xmx128Esimd64<8>>(q, a, w8);
            } else {
                ev = launch_i8_gemm<IqrXmx16I8GemmKernel<false>>(q, a, w8);
            }
        } else if (backend == 2) {
            const sycl::device d = q.get_device();
            if (!iqr_esimd_enabled() || !mma_esimd8_usable(d) || !mma_esimd_xq_ok(a.xq) || !mma_esimd8_w8_ok(w8, a.c) ||
                !mma_esimd_fits<Xmx8Esimd64<8>>(d)) {
                return false;
            }
            ev = launch_esimd_gemm<Xmx8Esimd64<8>>(q, a, w8);
        } else if (backend == 3) {
            if (a.M >= 128 && i8_kernel_ok<WmI8Gemm128>(q)) ev = launch_i8_gemm<WmI8Gemm128>(q, a, w8);
            else ev = launch_i8_gemm<WmI8Gemm64>(q, a, w8);
        } else {
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(a.xq) | reinterpret_cast<uintptr_t>(w8)) & 15u) == 0u;
            const bool use_m128 = (a.M >= 96) && aligned16 && nv_i8_128_ok<false>(q);
            ev = use_m128 ? launch_i8_gemm<IqrNvI8Gemm128Kernel<false>>(q, a, w8)
                          : launch_i8_gemm<IqrNvI8GemmKernel<false>>(q, a, w8);
        }
        return true;
    }
    if (choice == 2) {
        const bool try_onednn = (backend == 1 || backend == 2) && a.row_ids == nullptr &&
                                !prefill::prefill_fp32_ref_enabled() && strata::kernels::onednn_dense_ok(stream);
        if (!try_onednn) return false;
        const size_t ws_bytes = align256(n_grp * static_cast<size_t>(a.c.N) * sizeof(float));
        const int8_t* w8 = nullptr;
        float* ws_kn = nullptr;
        if (b == 8) {
            int8_t* scr = acquire_i8_scratch(q, stream, ws_bytes);
            if (!scr) return false;
            ws_kn = reinterpret_cast<float*>(scr);
            (void) launch_extract_scales(q, a.c, ws_kn);
            w8 = reinterpret_cast<const int8_t*>(a.c.w_u32);
        } else {
            if (a.M <= 64) return false;
            const size_t w_bytes = align256(static_cast<size_t>(a.c.N) * static_cast<size_t>(a.c.K));
            int8_t* scr = acquire_i8_scratch(q, stream, w_bytes + ws_bytes);
            if (!scr) return false;
            ws_kn = reinterpret_cast<float*>(scr + w_bytes);
            (void) dispatch_dequant_i8(q, a.c, b, scr, ws_kn);
            w8 = scr;
        }
        void* y_ptr = a.y_f16 != nullptr    ? static_cast<void*>(a.y_f16)
                      : a.y_bf16 != nullptr ? static_cast<void*>(a.y_bf16)
                                            : static_cast<void*>(a.y_f32);
        const int out_kind = a.y_f16 != nullptr ? 2 : (a.y_bf16 != nullptr ? 1 : 0);
        if (!strata::kernels::onednn_i8_group_gemm(a.xq, a.xs, w8, ws_kn, y_ptr, out_kind, a.M, a.c.N, a.c.K, a.ldy,
                                                   group_k, a.add, stream)) {
            return false;
        }
        ev = sycl::event{};
        return true;
    }
    return false;
}

bool try_tuned_large_prefill(sycl::queue& q, void* stream, int backend, const MmaArgs& a, int b, sycl::event& ev) {
    if (a.row_ids != nullptr || prefill::prefill_fp32_ref_enabled()) return false;
    const bool esimd_on = iqr_esimd_enabled() && ((backend == 1 && mma_esimd_usable(q.get_device())) ||
                                                  (backend == 2 && mma_esimd8_usable(q.get_device())));
    const int tune_backend = esimd_on ? (backend == 1 ? 11 : 12) : backend;
    const char* cache_ns =
        esimd_on ? "iqr.mma_pick.v3"
                 : (backend == 4 ? "iqr.mma_pick.nv2" : (backend == 3 ? "iqr.mma_pick.wm2" : "iqr.mma_pick"));
    const int out_kind = a.y_f16 != nullptr ? 2 : (a.y_bf16 != nullptr ? 1 : 0);
    const int g256 = (a.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) ? 1 : 0;
    const int mb = m_tune_bucket(a.M);
    const auto mem_key =
        std::make_tuple(tune_backend, b, out_kind, mb, static_cast<int>(a.c.N), static_cast<int>(a.c.K), g256);

    auto run_with_fallback = [&](int primary) -> bool {
        if (exec_single_mma_choice(q, stream, backend, a, b, primary, ev)) return true;
        const int order[3] = {0, 1, 2};
        for (int c : order) {
            if (c != primary && exec_single_mma_choice(q, stream, backend, a, b, c, ev)) return true;
        }
        return false;
    };

    MmaPickTable& tbl = mma_pick_table(q);
    {
        std::lock_guard<std::mutex> lk(tbl.mu);
        const auto it = tbl.single.find(mem_key);
        if (it != tbl.single.end()) return run_with_fallback(it->second);
    }

    const bool onednn_ok = (backend == 1 || backend == 2) && strata::kernels::onednn_dense_ok(stream);
    const bool recording = (q.ext_oneapi_get_state() == syclex::queue_state::recording);

    const core::TuneCache cache(q);
    const auto disk_key = core::tune_fields({tune_backend, b, out_kind, mb, a.c.N, a.c.K, g256});
    int64_t saved[1] = {-1};
    if (const auto val = cache.get(cache_ns, disk_key);
        val && core::parse_tune_fields(*val, saved) && saved[0] >= 0 && saved[0] <= 2 &&
        (saved[0] != 2 || onednn_ok)) {
        const int pick = static_cast<int>(saved[0]);
        {
            std::lock_guard<std::mutex> lk(tbl.mu);
            tbl.single[mem_key] = pick;
        }
        return run_with_fallback(pick);
    }

    if (a.M < 128 || stream == nullptr || a.add || recording) {
        return run_with_fallback(b >= 10 ? 1 : (b == 8 ? (esimd_on ? 0 : 1) : 0));
    }

    int cands[3];
    int n_cands = 0;
    if (fused_large_supported(q, backend, a, b)) cands[n_cands++] = 0;
    if (!(esimd_on && b == 8) && own_i8_supported(q, backend, false)) cands[n_cands++] = 1;
    if ((backend == 1 || backend == 2) && strata::kernels::onednn_dense_ok(stream)) cands[n_cands++] = 2;
    if (n_cands == 0) return false;
    if (n_cands == 1) {
        {
            std::lock_guard<std::mutex> lk(tbl.mu);
            tbl.single[mem_key] = cands[0];
        }
        return exec_single_mma_choice(q, stream, backend, a, b, cands[0], ev);
    }

    if ((backend == 1 || backend == 2) && strata::kernels::onednn_dense_ok(stream)) {
        strata::kernels::onednn_dense_warm_wait();
    }
    q.wait();
    int best_c = -1;
    int last_c = -1;
    double best_ns = std::numeric_limits<double>::infinity();
    constexpr int kReps = 2;
    for (int i = 0; i < n_cands; ++i) {
        const int c = cands[i];
        sycl::event tmp_ev;
        if (!exec_single_mma_choice(q, stream, backend, a, b, c, tmp_ev)) continue;
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        for (int r = 0; r < kReps; ++r) {
            if (!exec_single_mma_choice(q, stream, backend, a, b, c, tmp_ev)) {
                ok = false;
                break;
            }
        }
        q.wait();
        if (!ok) continue;
        const double ns =
            std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        ev = tmp_ev;
        last_c = c;
        if (ns < best_ns) {
            best_ns = ns;
            best_c = c;
        }
    }
    if (best_c < 0) return false;
    {
        std::lock_guard<std::mutex> lk(tbl.mu);
        tbl.single[mem_key] = best_c;
    }
    cache.put(cache_ns, disk_key, core::tune_fields({best_c}));
    cache.flush();
    if (last_c != best_c) {
        (void) exec_single_mma_choice(q, stream, backend, a, b, best_c, ev);
    }
    return true;
}

bool exec_pair_mma_choice(sycl::queue& q, void* stream, int backend, const MmaArgs& a0, const PairSide& pr,
                          void* y0_raw, int out_kind0, void* y1_raw, int out_kind1, bool y_packed, int b, int choice,
                          sycl::event& ev) {
    if (choice == 0) {
        if (!fused_pair_supported(q, backend, a0, pr, b)) return false;
        if (esimd_fused_pair_ok(q, backend, a0, pr, b)) {
            const sycl::device d = q.get_device();
            if (backend == 2) {
                if (esimd_fast_side_ok(a0.c, a0.y_f32, a0.y_bf16, a0.y_f16, a0.ldy, a0.add, b) &&
                    esimd_fast_side_ok(pr.c1, pr.y1_f32, pr.y1_bf16, pr.y1_f16, pr.ldy1, a0.add, b)) {
                    ev = dispatch_esimd_mad_b_pair<Xmx8Esimd64PairFast>(q, a0, pr, b);
                } else {
                    ev = dispatch_esimd_b_pair<Xmx8Esimd64Pair>(q, a0, pr, b);
                }
                return true;
            }
            const bool use_m128 = (a0.M >= 96) && (b == 8 ? mma_esimd_fits<Xmx128Esimd128Pair<8>>(d)
                                                          : mma_esimd_fits<Xmx128Esimd128Pair<4>>(d));
            if (use_m128 && esimd_fast_side_ok(a0.c, a0.y_f32, a0.y_bf16, a0.y_f16, a0.ldy, a0.add, b) &&
                esimd_fast_side_ok(pr.c1, pr.y1_f32, pr.y1_bf16, pr.y1_f16, pr.ldy1, a0.add, b)) {
                ev = dispatch_esimd_mad_b_pair<Xmx128Esimd128PairFast>(q, a0, pr, b);
            } else {
                ev = use_m128 ? dispatch_esimd_b_pair<Xmx128Esimd128Pair>(q, a0, pr, b)
                              : dispatch_esimd_b_pair<Xmx128Esimd64Pair>(q, a0, pr, b);
            }
            return true;
        }
        if (backend == 1) ev = dispatch_b_mad_pair<Xmx16Fused64Pair>(q, a0, pr, b);
        else if (backend == 3) ev = dispatch_b_mad_pair<WmFused64Pair>(q, a0, pr, b);
        else ev = dispatch_b_mad_pair<NvFused64Pair>(q, a0, pr, b);
        return true;
    }
    const bool g256 = (a0.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
    const int64_t group_k = g256 ? 256 : kBlockK;
    const size_t n_grp = static_cast<size_t>(g256 ? (a0.c.nkb >> 1) : a0.c.nkb);
    if (choice == 1) {
        if (!own_i8_supported(q, backend, true)) return false;
        const int8_t* w8_0 = nullptr;
        PairSide pr_loc = pr;
        if (b == 8) {
            w8_0 = reinterpret_cast<const int8_t*>(a0.c.w_u32);
            pr_loc.w8_1 = reinterpret_cast<const int8_t*>(pr.c1.w_u32);
        } else {
            if (b < 8 && a0.M <= 64) return false;
            const size_t w0_b = align256(static_cast<size_t>(a0.c.N) * static_cast<size_t>(a0.c.K));
            const size_t w1_b = align256(static_cast<size_t>(pr.c1.N) * static_cast<size_t>(pr.c1.K));
            int8_t* scr = acquire_i8_scratch(q, stream, w0_b + w1_b);
            if (!scr) return false;
            (void) dispatch_dequant_i8(q, a0.c, b, scr, nullptr);
            (void) dispatch_dequant_i8(q, pr.c1, b, scr + w0_b, nullptr);
            w8_0 = scr;
            pr_loc.w8_1 = scr + w0_b;
        }
        if (backend == 1) {
            const sycl::device d = q.get_device();
            if (iqr_esimd_enabled() && mma_esimd_usable(d) && mma_esimd_xq_ok(a0.xq) &&
                mma_esimd_w8_ok(w8_0, a0.c) && mma_esimd_w8_ok(pr_loc.w8_1, pr_loc.c1) &&
                mma_esimd_fits<Xmx128Esimd64Pair<8>>(d)) {
                const bool use_m128 = (a0.M >= 96) && mma_esimd_fits<Xmx128Esimd128Pair<8>>(d);
                ev = use_m128 ? launch_esimd_gemm_pair<Xmx128Esimd128Pair<8>>(q, a0, pr_loc, w8_0)
                              : launch_esimd_gemm_pair<Xmx128Esimd64Pair<8>>(q, a0, pr_loc, w8_0);
            } else {
                ev = launch_i8_gemm_pair<IqrXmx16I8GemmKernel<true>>(q, a0, w8_0, pr_loc);
            }
        } else if (backend == 2) {
            const sycl::device d = q.get_device();
            if (!iqr_esimd_enabled() || !mma_esimd8_usable(d) || !mma_esimd_xq_ok(a0.xq) ||
                !mma_esimd8_w8_ok(w8_0, a0.c) || !mma_esimd8_w8_ok(pr_loc.w8_1, pr_loc.c1) ||
                !mma_esimd_fits<Xmx8Esimd64Pair<8>>(d)) {
                return false;
            }
            ev = launch_esimd_gemm_pair<Xmx8Esimd64Pair<8>>(q, a0, pr_loc, w8_0);
        } else if (backend == 3) {
            if (a0.M >= 128 && i8_kernel_ok<WmI8Gemm128Pair>(q)) ev = launch_i8_gemm_pair<WmI8Gemm128Pair>(q, a0, w8_0, pr_loc);
            else ev = launch_i8_gemm_pair<WmI8Gemm64Pair>(q, a0, w8_0, pr_loc);
        } else {
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(a0.xq) | reinterpret_cast<uintptr_t>(w8_0) |
                                     reinterpret_cast<uintptr_t>(pr_loc.w8_1)) &
                                    15u) == 0u;
            const bool use_m128 = (a0.M >= 96) && aligned16 && nv_i8_128_ok<true>(q);
            ev = use_m128 ? launch_i8_gemm_pair<IqrNvI8Gemm128Kernel<true>>(q, a0, w8_0, pr_loc)
                          : launch_i8_gemm_pair<IqrNvI8GemmKernel<true>>(q, a0, w8_0, pr_loc);
        }
        return true;
    }
    if (choice == 2) {
        const bool try_onednn = (backend == 1 || backend == 2) && !prefill::prefill_fp32_ref_enabled() &&
                                strata::kernels::onednn_dense_ok(stream);
        if (!try_onednn) return false;
        const uint32_t n_tot = a0.c.N + pr.c1.N;
        if (b != 8 && y_packed && a0.M > 64) {
            const size_t w0_raw = static_cast<size_t>(a0.c.N) * static_cast<size_t>(a0.c.K);
            const size_t w_tot_b = align256(static_cast<size_t>(n_tot) * static_cast<size_t>(a0.c.K));
            const size_t ws_tot_b = align256(n_grp * static_cast<size_t>(n_tot) * sizeof(float));
            int8_t* scr = acquire_i8_scratch(q, stream, w_tot_b + ws_tot_b);
            if (scr) {
                auto* ws_kn = reinterpret_cast<float*>(scr + w_tot_b);
                (void) dispatch_dequant_i8(q, a0.c, b, scr, ws_kn, n_tot);
                (void) dispatch_dequant_i8(q, pr.c1, b, scr + w0_raw, ws_kn + a0.c.N, n_tot);
                if (strata::kernels::onednn_i8_group_gemm(a0.xq, a0.xs, scr, ws_kn, y0_raw, out_kind0, a0.M, n_tot,
                                                          a0.c.K, a0.ldy, group_k, false, stream)) {
                    ev = sycl::event{};
                    return true;
                }
            }
        }
        MmaArgs a1 = a0;
        a1.c = pr.c1;
        a1.y_f32 = pr.y1_f32;
        a1.y_bf16 = pr.y1_bf16;
        a1.y_f16 = pr.y1_f16;
        a1.ldy = pr.ldy1;
        sycl::event ev0, ev1;
        if (!exec_single_mma_choice(q, stream, backend, a0, b, 2, ev0)) return false;
        if (!exec_single_mma_choice(q, stream, backend, a1, b, 2, ev1)) return false;
        (void) y1_raw;
        (void) out_kind1;
        ev = ev1;
        return true;
    }
    return false;
}

// Probe the direct-load kernel once per device and retain the staged path when the driver cannot build it.
template<template<int> class Kernel>
bool small_global_a_ok(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] { return builds<Kernel<3>>(q); });
}

int xmx_small_kw_env() noexcept {
    static const int kw = [] {
        const char* v = strata::env_get("IQR_XMX_SMALL_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    return kw;
}

bool xmx16_small_kw8_ok(const sycl::queue& q, uint32_t nkb, uint32_t n_rows) {
    const int kw_env = xmx_small_kw_env();
    if (kw_env == 4 || nkb < 8u) return false;
    // Very wide projections (e.g. lm_head 248k/106k) already saturate all Xe-cores with thousands of row-tiles;
    // projections up to qkv+z pairs (<= 16384) benefit from KW=8 on Xe2.
    if (kw_env != 8 && n_rows >= 32768u) return false;
    static core::PerDevice<bool> fits;
    return fits.get(q.get_device(), [&q] {
        const auto d = q.get_device();
        return d.get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(Xmx16Small8Kw8<3>::kLocal) &&
               d.get_info<sycl::info::device::max_work_group_size>() >= static_cast<size_t>(Xmx16Small8Kw8<3>::kLanes);
    });
}

template<int M, template<int> class Global, template<int> class Staged, bool VHEAD, bool Paired = false>
sycl::event dispatch_xmx16_small(sycl::queue& q, const MmaArgs& a, int b,
                                 const std::conditional_t<Paired, PairSide, EmptyPair>& pr = {}) {
    // Arc Pro B70: at M<=8, 128 GRFs and global A cut down-projection time by 36%; the two-row-tile path
    // needs 256 GRFs to avoid the wide-N slowdown at M=16. B still decodes to SLM before the matrix multiply.
    // Global A loads M rows directly; allow partial M < M_tile whenever the caller guarantees >= M_tile rows allocated.
    const bool direct = (a.M == M || a.a_rows_cap >= M) && small_global_a_ok<Global>(q);
    if constexpr (VHEAD) {
        return direct ? dispatch_b_mad<Global, true>(q, a, b) : dispatch_b_mad<Staged, true>(q, a, b);
    } else if constexpr (Paired) {
        return direct ? dispatch_b_all<Global, true, true>(q, a, b, pr)
                      : dispatch_b_all<Staged, true, true>(q, a, b, pr);
    } else {
        return direct ? dispatch_b_all<Global, true>(q, a, b) : dispatch_b_all<Staged, true>(q, a, b);
    }
}

bool iqr_het_pair_enabled() noexcept {
    static const bool on = strata::env_auto("IQR_HET_PAIR") != 0;
    return on;
}

bool esimd_small8_single_ok(sycl::queue& q, int backend, const MmaArgs& a, int b) {
    if (backend != 1 || prefill::prefill_fp32_ref_enabled() || !iqr_esimd_enabled()) return false;
    if (b < 2 || b > 8) return false;
    const sycl::device d = q.get_device();
    if (!mma_esimd_usable(d) || !mma_esimd_xq_ok(a.xq)) return false;
    if (b == 8) return mma_esimd_w8_ok(a.c.w_u32, a.c) && mma_esimd_fits<Xmx128EsimdSmall8Kw8<8>>(d);
    return mma_esimd_fits<Xmx128EsimdSmall8Kw8<4>>(d);
}

bool esimd_small8_pair_ok(sycl::queue& q, int backend, const MmaArgs& a0, const PairSide& pr, int b) {
    if (backend != 1 || prefill::prefill_fp32_ref_enabled() || !iqr_esimd_enabled()) return false;
    if (b < 2 || b > 8) return false;
    const sycl::device d = q.get_device();
    if (!mma_esimd_usable(d) || !mma_esimd_xq_ok(a0.xq)) return false;
    if (b == 8) {
        return mma_esimd_w8_ok(a0.c.w_u32, a0.c) && mma_esimd_w8_ok(pr.c1.w_u32, pr.c1) &&
               mma_esimd_fits<Xmx128EsimdSmall8Kw8HuPair<8>>(d);
    }
    return mma_esimd_fits<Xmx128EsimdSmall8Kw8HuPair<4>>(d);
}

bool esimd_small8_het_pair_ok(sycl::queue& q, int backend, const MmaArgs& a0, const PairSide& pr, int b0, int b1) {
    if (backend != 1 || prefill::prefill_fp32_ref_enabled() || !iqr_esimd_enabled() || !iqr_het_pair_enabled()) {
        return false;
    }
    if (b0 < 2 || b0 > 8 || b1 < 2 || b1 > 8) return false;
    const sycl::device d = q.get_device();
    if (!mma_esimd_usable(d) || !mma_esimd_xq_ok(a0.xq)) return false;
    if (b0 == 8 && !mma_esimd_w8_ok(a0.c.w_u32, a0.c)) return false;
    if (b1 == 8 && !mma_esimd_w8_ok(pr.c1.w_u32, pr.c1)) return false;
    return mma_esimd_fits<Xmx128EsimdSmall8HetKw8Hu>(d);
}

bool run_mma_pair_small(sycl::queue& q, int backend, const MmaArgs& a, const PairSide& pr, int b, sycl::event& ev) {
    switch (backend) {
        case 1:
            if (a.M <= 8) {
                if (esimd_small8_pair_ok(q, backend, a, pr, b)) {
                    const uint32_t tot_n = a.c.N + pr.c1.N;
                    if (a.c.nkb < 8u) {
                        ev = dispatch_esimd_b_pair<Xmx128EsimdSmall8Kw4HuPair>(q, a, pr, b);
                    } else if (tot_n >= 4096u) {
                        ev = dispatch_esimd_b_pair<Xmx128EsimdSmall8Kw8Pair>(q, a, pr, b);
                    } else {
                        ev = dispatch_esimd_b_pair<Xmx128EsimdSmall8Kw8HuPair>(q, a, pr, b);
                    }
                    return true;
                }
                if (a.M < 2) return false;
                const uint32_t tot_n = a.c.N + pr.c1.N;
                const bool kw8 = xmx16_small_kw8_ok(q, a.c.nkb, tot_n);
                const bool g256 = (b >= 5) && (tot_n >= 2048u);
                ev = kw8 ? (g256 ? dispatch_xmx16_small<8, Xmx16Small8Kw8G256GlobalPair, Xmx16Small8Kw8G256Pair, false,
                                                        true>(q, a, b, pr)
                                 : dispatch_xmx16_small<8, Xmx16Small8Kw8GlobalPair, Xmx16Small8Kw8Pair, false, true>(
                                       q, a, b, pr))
                         : dispatch_xmx16_small<8, Xmx16Small8GlobalPair, Xmx16Small8Pair, false, true>(q, a, b, pr);
            } else {
                ev = dispatch_xmx16_small<16, Xmx16Small16GlobalPair, Xmx16Small16Pair, false, true>(q, a, b, pr);
            }
            return true;
        case 2:
            ev = dispatch_b_all<Xmx8Small16Pair, false, true>(q, a, b, pr);
            return true;
        case 3:
            ev = dispatch_b_all<WmSmallPair, true, true>(q, a, b, pr);
            return true;
        case 4:
            ev = (a.M <= 8) ? dispatch_b_all<NvSmall8Pair, true, true>(q, a, b, pr)
                            : dispatch_b_all<NvSmall16Pair, true, true>(q, a, b, pr);
            return true;
        case 5:
            ev = dispatch_b_all<JmPref32Pair, false, true>(q, a, b, pr);
            return true;
        default: return false;
    }
}

bool run_mma_one(sycl::queue& q, void* stream, int backend, const MmaArgs& a, int b, bool vhead, sycl::event& ev) {
    const bool small = (a.M <= 16);
    if (!vhead) {
        if ((b == 8 && a.M > 16) || (b >= 10 && a.M >= 32) || (b < 8 && a.M > 32)) {
            if (try_tuned_large_prefill(q, stream, backend, a, b, ev)) return true;
        }
        switch (backend) {
            case 1:
                if (small) {
                    if (a.M <= 8) {
                        if (esimd_small8_single_ok(q, backend, a, b)) {
                            ev = (a.c.nkb < 8u)
                                     ? dispatch_esimd_b<Xmx128EsimdSmall8Kw4Hu>(q, a, b)
                                     : ((a.c.N >= 32768u) ? dispatch_esimd_b<Xmx128EsimdSmall8Kw4>(q, a, b)
                                                          : dispatch_esimd_b<Xmx128EsimdSmall8Kw8>(q, a, b));
                            return true;
                        }
                        if (a.M < 2) return false;
                        const bool kw8 = xmx16_small_kw8_ok(q, a.c.nkb, a.c.N);
                        const bool g256 = (b >= 5) && (a.c.N >= 2048u) && (a.c.nkb >= 16u || a.c.N >= 32768u);
                        ev = kw8 ? (g256 ? dispatch_xmx16_small<8, Xmx16Small8Kw8G256Global, Xmx16Small8Kw8G256, false>(
                                               q, a, b)
                                         : dispatch_xmx16_small<8, Xmx16Small8Kw8Global, Xmx16Small8Kw8, false>(q, a,
                                                                                                                b))
                                 : (g256 ? dispatch_xmx16_small<8, Xmx16Small8G256Global, Xmx16Small8G256, false>(q, a,
                                                                                                                 b)
                                         : dispatch_xmx16_small<8, Xmx16Small8Global, Xmx16Small8, false>(q, a, b));
                    } else {
                        ev = dispatch_xmx16_small<16, Xmx16Small16Global, Xmx16Small16, false>(q, a, b);
                    }
                } else {
                    ev = dispatch_b_all<Xmx16Pref32, false>(q, a, b);
                }
                return true;
            case 2:
                ev = dispatch_b_all<Xmx8Pref32, false>(q, a, b);
                return true;
            case 3:
                if (small) {
                    ev = dispatch_b_all<WmSmall, true>(q, a, b);
                } else if (a.M > 32) {
                    ev = dispatch_b_all<WmPref64, false>(q, a, b);
                } else {
                    ev = dispatch_b_all<WmPref32, false>(q, a, b);
                }
                return true;
            case 4:
                if (small) {
                    ev = (a.M <= 8) ? dispatch_b_all<NvSmall8, true>(q, a, b)
                                    : dispatch_b_all<NvSmall16, true>(q, a, b);
                } else {
                    // BM=32 (NB=4) keeps SMEM at 17 KiB and avoids the NB=8 register spills on Ada/Ampere.
                    ev = dispatch_b_all<NvPref32, false>(q, a, b);
                }
                return true;
            case 5:
                ev = dispatch_b_all<JmPref32, false>(q, a, b);
                return true;
            default: return false;
        }
    } else {
        switch (backend) {
            case 1:
                if (small) {
                    ev = (a.M <= 8) ? dispatch_xmx16_small<8, Xmx16Small8VhGlobal, Xmx16Small8Vh, true>(q, a, b)
                                    : dispatch_xmx16_small<16, Xmx16Small16VhGlobal, Xmx16Small16Vh, true>(q, a, b);
                } else {
                    ev = dispatch_b_mad<Xmx16Pref16Vh, false>(q, a, b);
                }
                return true;
            case 2:
                ev = dispatch_b_mad<Xmx8Pref16Vh, false>(q, a, b);
                return true;
            case 3:
                ev = small ? dispatch_b_mad<WmSmallVh, true>(q, a, b) : dispatch_b_mad<WmPref16Vh, false>(q, a, b);
                return true;
            case 4:
                if (small) {
                    ev = (a.M <= 8) ? dispatch_b_mad<NvSmall8Vh, true>(q, a, b)
                                    : dispatch_b_mad<NvSmall16Vh, true>(q, a, b);
                } else {
                    ev = dispatch_b_mad<NvPref16Vh, false>(q, a, b);
                }
                return true;
            case 5:
                ev = dispatch_b_mad<JmPref16Vh, false>(q, a, b);
                return true;
            default: return false;
        }
    }
}

}  // namespace

bool mma_usable(void* stream) { return detect_backend(queue_for(stream)) != 0; }

int mma_backend_kind(void* stream) { return detect_backend(queue_for(stream)); }

namespace xe_detail {

bool iqr_mma_gemm(sycl::queue& q, const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y,
                  uint16_t* y_bf16, uint16_t* y_f16, int64_t ldy, bool add, void* stream, sycl::event& ev,
                  int a_rows_cap) {
    if (M < 2) return false;
    const int backend = detect_backend(q);
    if (backend == 0) return false;

    int b = 0;
    if (w.form.kind == Kind::TrellisMadG) {
        if (!madg_recipe_valid(w.form.g, w.form.bits, w.form.state_bits, w.form.run_rows)) return false;
        b = madg_b_code_mma(w.form.g, w.form.bits);
        if (b == 0) return false;
    } else if (w.form.kind == Kind::TrellisMad) {
        if (w.form.bits < 2 || w.form.bits > 7) return false;
        b = w.form.bits;
    } else if (w.form.kind == Kind::SignedI8) {
        b = 8;
    } else {
        return false;
    }

    MmaArgs a{};
    a.c = make_dev_ctx(w);
    a.xq = xq;
    a.xs = xs;
    a.y_f32 = y;
    a.y_bf16 = y_bf16;
    a.y_f16 = y_f16;
    a.ldy = ldy;
    a.M = M;
    a.a_rows_cap = a_rows_cap;
    a.add = add;
    return run_mma_one(q, stream, backend, a, b, false, ev);
}

bool iqr_mma_gemm_pair(sycl::queue& q, const WeightDev& w0, const WeightDev& w1, const int8_t* xq, const float* xs,
                       int M, void* y0, int64_t ldy0, int out_kind0, void* y1, int64_t ldy1, int out_kind1,
                       void* stream, sycl::event& ev, int a_rows_cap) {
    if (M <= 0 || prefill::prefill_fp32_ref_enabled()) return false;
    if (w0.cols != w1.cols || w0.form.rotated != w1.form.rotated ||
        w0.form.has_256_group() != w1.form.has_256_group()) {
        return false;
    }
    auto b_code_of = [](const WeightDev& w) noexcept -> int {
        if (w.form.kind == Kind::TrellisMad) {
            return (w.form.bits >= 2 && w.form.bits <= 7) ? w.form.bits : 0;
        }
        if (w.form.kind == Kind::SignedI8) return 8;
        if (w.form.kind == Kind::TrellisMadG) {
            if (!madg_recipe_valid(w.form.g, w.form.bits, w.form.state_bits, w.form.run_rows)) return 0;
            return madg_b_code_mma(w.form.g, w.form.bits);
        }
        return 0;
    };
    const int b0 = b_code_of(w0);
    const int b1 = b_code_of(w1);
    if (b0 == 0 || b1 == 0) return false;
    const int backend = detect_backend(q);
    if (backend == 0) return false;

    const bool same_b = (w0.form.kind == w1.form.kind && b0 == b1 &&
                         (w0.form.kind != Kind::TrellisMadG ||
                          (w0.form.g == w1.form.g && w0.form.state_bits == w1.form.state_bits)));

    // Heterogeneous-bitwidth pair fusion (M >= 128 prefill): dequantize w0 (b0) and w1 (b1) into contiguous INT8
    // scratch and run ONE wide INT8 GEMM (oneDNN / ESIMD / WMMA / PTX), avoiding 2 separate GEMM launches on
    // mixed-precision MIX2 dense pairs (e.g. wqkv+wg, wk+wv, wsg+wsu).
    if (!same_b) {
        if (backend == 1 && M >= 2 && M <= 8 && (w0.rows % 16) == 0 && (w1.rows % 16) == 0) {
            MmaArgs a0{};
            a0.c = make_dev_ctx(w0);
            a0.xq = xq;
            a0.xs = xs;
            a0.y_f32 = (out_kind0 == 0) ? static_cast<float*>(y0) : nullptr;
            a0.y_bf16 = (out_kind0 == 1) ? static_cast<uint16_t*>(y0) : nullptr;
            a0.y_f16 = (out_kind0 == 2) ? static_cast<uint16_t*>(y0) : nullptr;
            a0.ldy = ldy0;
            a0.M = M;
            a0.a_rows_cap = a_rows_cap;
            a0.add = false;

            PairSide pr{};
            pr.c1 = make_dev_ctx(w1);
            pr.y1_f32 = (out_kind1 == 0) ? static_cast<float*>(y1) : nullptr;
            pr.y1_bf16 = (out_kind1 == 1) ? static_cast<uint16_t*>(y1) : nullptr;
            pr.y1_f16 = (out_kind1 == 2) ? static_cast<uint16_t*>(y1) : nullptr;
            pr.ldy1 = ldy1;
            pr.n_tn0 = static_cast<int>(w0.rows / 16);

            if (esimd_small8_het_pair_ok(q, backend, a0, pr, b0, b1)) {
                const uint32_t tot_n = a0.c.N + pr.c1.N;
                if (a0.c.nkb < 8u) {
                    ev = launch_esimd_het_pair<Xmx128EsimdSmall8HetKw4Hu>(q, a0, pr, b0, b1);
                } else if (tot_n >= 4096u) {
                    ev = launch_esimd_het_pair<Xmx128EsimdSmall8HetKw8>(q, a0, pr, b0, b1);
                } else {
                    ev = launch_esimd_het_pair<Xmx128EsimdSmall8HetKw8Hu>(q, a0, pr, b0, b1);
                }
                return true;
            }
        }
        if (M < 128 || (w0.rows % 128) != 0 || (w1.rows % 128) != 0 || backend < 1 || backend > 4) return false;
        if (q.ext_oneapi_get_state() == syclex::queue_state::recording) return false;
        MmaArgs a0{};
        a0.c = make_dev_ctx(w0);
        a0.xq = xq;
        a0.xs = xs;
        a0.y_f32 = (out_kind0 == 0) ? static_cast<float*>(y0) : nullptr;
        a0.y_bf16 = (out_kind0 == 1) ? static_cast<uint16_t*>(y0) : nullptr;
        a0.y_f16 = (out_kind0 == 2) ? static_cast<uint16_t*>(y0) : nullptr;
        a0.ldy = ldy0;
        a0.M = M;
        a0.a_rows_cap = a_rows_cap;
        a0.add = false;

        PairSide pr{};
        pr.c1 = make_dev_ctx(w1);
        pr.y1_f32 = (out_kind1 == 0) ? static_cast<float*>(y1) : nullptr;
        pr.y1_bf16 = (out_kind1 == 1) ? static_cast<uint16_t*>(y1) : nullptr;
        pr.y1_f16 = (out_kind1 == 2) ? static_cast<uint16_t*>(y1) : nullptr;
        pr.ldy1 = ldy1;
        pr.n_tn0 = static_cast<int>(w0.rows / 128);

        const size_t elem_b = (out_kind0 == 0) ? sizeof(float) : sizeof(uint16_t);
        const uint32_t n_tot = a0.c.N + pr.c1.N;
        const bool y_packed = (out_kind0 == out_kind1) && (ldy0 == static_cast<int64_t>(n_tot)) &&
                              (ldy1 == static_cast<int64_t>(n_tot)) &&
                              (static_cast<const uint8_t*>(y1) ==
                               static_cast<const uint8_t*>(y0) + static_cast<size_t>(w0.rows) * elem_b);
        const bool g256 = (a0.c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const int64_t group_k = g256 ? 256 : kBlockK;
        const size_t n_grp = static_cast<size_t>(g256 ? (a0.c.nkb >> 1) : a0.c.nkb);

        if ((backend == 1 || backend == 2) && b0 != 8 && b1 != 8 && y_packed &&
            strata::kernels::onednn_dense_ok(stream)) {
            const size_t w0_raw = static_cast<size_t>(a0.c.N) * static_cast<size_t>(a0.c.K);
            const size_t w_tot_b = align256(static_cast<size_t>(n_tot) * static_cast<size_t>(a0.c.K));
            const size_t ws_tot_b = align256(n_grp * static_cast<size_t>(n_tot) * sizeof(float));
            if (int8_t* scr = acquire_i8_scratch(q, stream, w_tot_b + ws_tot_b); scr != nullptr) {
                auto* ws_kn = reinterpret_cast<float*>(scr + w_tot_b);
                (void) dispatch_dequant_i8(q, a0.c, b0, scr, ws_kn, n_tot);
                (void) dispatch_dequant_i8(q, pr.c1, b1, scr + w0_raw, ws_kn + a0.c.N, n_tot);
                if (strata::kernels::onednn_i8_group_gemm(a0.xq, a0.xs, scr, ws_kn, y0, out_kind0, a0.M, n_tot, a0.c.K,
                                                          a0.ldy, group_k, false, stream)) {
                    ev = sycl::event{};
                    return true;
                }
            }
        }
        if (!own_i8_supported(q, backend, true)) return false;
        const size_t w0_b = (b0 == 8) ? 0u : align256(static_cast<size_t>(a0.c.N) * static_cast<size_t>(a0.c.K));
        const size_t w1_b = (b1 == 8) ? 0u : align256(static_cast<size_t>(pr.c1.N) * static_cast<size_t>(pr.c1.K));
        int8_t* scr = (w0_b + w1_b > 0u) ? acquire_i8_scratch(q, stream, w0_b + w1_b) : nullptr;
        if (w0_b + w1_b > 0u && !scr) return false;
        const int8_t* w8_0 = (b0 == 8) ? reinterpret_cast<const int8_t*>(a0.c.w_u32) : scr;
        if (b0 != 8) (void) dispatch_dequant_i8(q, a0.c, b0, scr, nullptr);
        pr.w8_1 = (b1 == 8) ? reinterpret_cast<const int8_t*>(pr.c1.w_u32) : (scr + w0_b);
        if (b1 != 8) (void) dispatch_dequant_i8(q, pr.c1, b1, scr + w0_b, nullptr);
        if (backend == 1) {
            const sycl::device d = q.get_device();
            if (iqr_esimd_enabled() && mma_esimd_usable(d) && mma_esimd_xq_ok(a0.xq) &&
                mma_esimd_w8_ok(w8_0, a0.c) && mma_esimd_w8_ok(pr.w8_1, pr.c1) &&
                mma_esimd_fits<Xmx128Esimd64Pair<8>>(d)) {
                const bool use_m128 = (a0.M >= 96) && mma_esimd_fits<Xmx128Esimd128Pair<8>>(d);
                ev = use_m128 ? launch_esimd_gemm_pair<Xmx128Esimd128Pair<8>>(q, a0, pr, w8_0)
                              : launch_esimd_gemm_pair<Xmx128Esimd64Pair<8>>(q, a0, pr, w8_0);
            } else {
                ev = launch_i8_gemm_pair<IqrXmx16I8GemmKernel<true>>(q, a0, w8_0, pr);
            }
        } else if (backend == 2) {
            const sycl::device d = q.get_device();
            if (!iqr_esimd_enabled() || !mma_esimd8_usable(d) || !mma_esimd_xq_ok(a0.xq) ||
                !mma_esimd8_w8_ok(w8_0, a0.c) || !mma_esimd8_w8_ok(pr.w8_1, pr.c1) ||
                !mma_esimd_fits<Xmx8Esimd64Pair<8>>(d)) {
                return false;
            }
            ev = launch_esimd_gemm_pair<Xmx8Esimd64Pair<8>>(q, a0, pr, w8_0);
        } else if (backend == 3) {
            if (a0.M >= 128 && i8_kernel_ok<WmI8Gemm128Pair>(q)) ev = launch_i8_gemm_pair<WmI8Gemm128Pair>(q, a0, w8_0, pr);
            else ev = launch_i8_gemm_pair<WmI8Gemm64Pair>(q, a0, w8_0, pr);
        } else {
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(a0.xq) | reinterpret_cast<uintptr_t>(w8_0) |
                                     reinterpret_cast<uintptr_t>(pr.w8_1)) &
                                    15u) == 0u;
            const bool use_m128 = (a0.M >= 96) && aligned16 && nv_i8_128_ok<true>(q);
            ev = use_m128 ? launch_i8_gemm_pair<IqrNvI8Gemm128Kernel<true>>(q, a0, w8_0, pr)
                          : launch_i8_gemm_pair<IqrNvI8GemmKernel<true>>(q, a0, w8_0, pr);
        }
        return true;
    }

    const int b = b0;

    const bool small = (M <= 16);
    const int64_t row_align = small ? ((backend == 2 || backend == 5) ? 64 : 16) : 128;
    if ((w0.rows % row_align) != 0) return false;
    if (small) {
        // Xe2 XMX (backend 1) and RDNA WMMA (backend 3) small-tile pairs win down to M=2 on trellis/MadG too;
        // other backends keep M >= 4 for TrellisMad / TrellisMadG and M >= 2 for SignedI8.
        const int min_m = (backend == 1 || backend == 3) ? 2 : ((b == 8) ? 2 : 4);
        if (M < min_m) return false;
    } else if ((b < 8 && M <= 32) || (b >= 10 && M < 32)) {
        return false;
    }

    MmaArgs a0{};
    a0.c = make_dev_ctx(w0);
    a0.xq = xq;
    a0.xs = xs;
    a0.y_f32 = (out_kind0 == 0) ? static_cast<float*>(y0) : nullptr;
    a0.y_bf16 = (out_kind0 == 1) ? static_cast<uint16_t*>(y0) : nullptr;
    a0.y_f16 = (out_kind0 == 2) ? static_cast<uint16_t*>(y0) : nullptr;
    a0.ldy = ldy0;
    a0.M = M;
    a0.a_rows_cap = a_rows_cap;
    a0.add = false;

    PairSide pr{};
    pr.c1 = make_dev_ctx(w1);
    pr.y1_f32 = (out_kind1 == 0) ? static_cast<float*>(y1) : nullptr;
    pr.y1_bf16 = (out_kind1 == 1) ? static_cast<uint16_t*>(y1) : nullptr;
    pr.y1_f16 = (out_kind1 == 2) ? static_cast<uint16_t*>(y1) : nullptr;
    pr.ldy1 = ldy1;
    pr.n_tn0 = static_cast<int>(w0.rows / row_align);

    if (small) {
        return run_mma_pair_small(q, backend, a0, pr, b, ev);
    }

    const size_t elem_b = (out_kind0 == 0) ? sizeof(float) : sizeof(uint16_t);
    const int64_t n_tot = static_cast<int64_t>(w0.rows) + static_cast<int64_t>(w1.rows);
    const bool y_packed = (out_kind0 == out_kind1) && (ldy0 == n_tot) && (ldy1 == n_tot) &&
                          (static_cast<const uint8_t*>(y1) ==
                           static_cast<const uint8_t*>(y0) + static_cast<size_t>(w0.rows) * elem_b);
    const bool esimd_on = iqr_esimd_enabled() && ((backend == 1 && mma_esimd_usable(q.get_device())) ||
                                                  (backend == 2 && mma_esimd8_usable(q.get_device())));
    const int tune_backend = esimd_on ? (backend == 1 ? 11 : 12) : backend;
    const char* cache_ns =
        esimd_on ? "iqr.mma_pair_pick.v3"
                 : (backend == 4 ? "iqr.mma_pair_pick.nv2"
                                 : (backend == 3 ? "iqr.mma_pair_pick.wm2" : "iqr.mma_pair_pick"));
    const int g256 = w0.form.has_256_group() ? 1 : 0;
    const int mb = m_tune_bucket(M);
    const auto mem_key = std::make_tuple(tune_backend, b, out_kind0, out_kind1, y_packed ? 1 : 0, mb, w0.rows, w1.rows,
                                         w0.cols, g256);

    auto run_with_fallback = [&](int primary) -> bool {
        if (exec_pair_mma_choice(q, stream, backend, a0, pr, y0, out_kind0, y1, out_kind1, y_packed, b, primary, ev)) {
            return true;
        }
        const int order[3] = {0, 1, 2};
        for (int c : order) {
            if (c != primary &&
                exec_pair_mma_choice(q, stream, backend, a0, pr, y0, out_kind0, y1, out_kind1, y_packed, b, c, ev)) {
                return true;
            }
        }
        return false;
    };

    MmaPickTable& tbl = mma_pick_table(q);
    {
        std::lock_guard<std::mutex> lk(tbl.mu);
        const auto it = tbl.pair.find(mem_key);
        if (it != tbl.pair.end()) return run_with_fallback(it->second);
    }

    const bool allow_onednn_pair = (backend == 1 || backend == 2) && strata::kernels::onednn_dense_ok(stream);
    const bool recording = (q.ext_oneapi_get_state() == syclex::queue_state::recording);
    const core::TuneCache cache(q);
    const auto disk_key = core::tune_fields(
        {tune_backend, b, out_kind0, out_kind1, y_packed ? 1 : 0, mb, w0.rows, w1.rows, w0.cols, g256});
    int64_t saved[1] = {-1};
    if (const auto val = cache.get(cache_ns, disk_key);
        val && core::parse_tune_fields(*val, saved) && saved[0] >= 0 && saved[0] <= 2 &&
        (saved[0] != 2 || allow_onednn_pair)) {
        const int pick = static_cast<int>(saved[0]);
        {
            std::lock_guard<std::mutex> lk(tbl.mu);
            tbl.pair[mem_key] = pick;
        }
        return run_with_fallback(pick);
    }

    if (M < 128 || stream == nullptr || recording) {
        return run_with_fallback(b >= 10 ? 1 : (b == 8 ? (esimd_on ? 0 : 1) : 0));
    }

    int cands[3];
    int n_cands = 0;
    if (fused_pair_supported(q, backend, a0, pr, b)) cands[n_cands++] = 0;
    if (!(esimd_on && b == 8) && own_i8_supported(q, backend, true)) cands[n_cands++] = 1;
    if (allow_onednn_pair) cands[n_cands++] = 2;
    if (n_cands == 0) return false;
    if (n_cands == 1) {
        {
            std::lock_guard<std::mutex> lk(tbl.mu);
            tbl.pair[mem_key] = cands[0];
        }
        return exec_pair_mma_choice(q, stream, backend, a0, pr, y0, out_kind0, y1, out_kind1, y_packed, b, cands[0],
                                    ev);
    }

    if ((backend == 1 || backend == 2) && strata::kernels::onednn_dense_ok(stream)) {
        strata::kernels::onednn_dense_warm_wait();
    }
    q.wait();
    int best_c = -1;
    int last_c = -1;
    double best_ns = std::numeric_limits<double>::infinity();
    constexpr int kReps = 2;
    for (int i = 0; i < n_cands; ++i) {
        const int c = cands[i];
        sycl::event tmp_ev;
        if (!exec_pair_mma_choice(q, stream, backend, a0, pr, y0, out_kind0, y1, out_kind1, y_packed, b, c, tmp_ev)) {
            continue;
        }
        q.wait();
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        for (int r = 0; r < kReps; ++r) {
            if (!exec_pair_mma_choice(q, stream, backend, a0, pr, y0, out_kind0, y1, out_kind1, y_packed, b, c,
                                      tmp_ev)) {
                ok = false;
                break;
            }
        }
        q.wait();
        if (!ok) continue;
        const double ns =
            std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        ev = tmp_ev;
        last_c = c;
        if (ns < best_ns) {
            best_ns = ns;
            best_c = c;
        }
    }
    if (best_c < 0) return false;
    {
        std::lock_guard<std::mutex> lk(tbl.mu);
        tbl.pair[mem_key] = best_c;
    }
    cache.put(cache_ns, disk_key, core::tune_fields({best_c}));
    cache.flush();
    if (last_c != best_c) {
        (void) exec_pair_mma_choice(q, stream, backend, a0, pr, y0, out_kind0, y1, out_kind1, y_packed, b, best_c, ev);
    }
    return true;
}

bool iqr_mma_logits_vocab(sycl::queue& q, const VheadDev& head, const int8_t* xh, const int8_t* xl, const float* xs,
                          int M, float* logits, int64_t ld_logits, sycl::event& ev) {
    if (M < 2) return false;
    const int backend = detect_backend(q);
    if (backend == 0) return false;
    for (int i = 0; i < head.n_classes; ++i) {
        const auto& cw = head.classes[i].weight;
        if (cw.form.kind != Kind::TrellisMad || cw.form.bits < 2 || cw.form.bits > 7 || !cw.codes || !cw.scale ||
            !head.classes[i].ids || cw.rows <= 0 || (cw.rows % kTileRows) != 0) {
            return false;
        }
    }
    int ord[kMaxVheadClasses];
    for (int i = 0; i < head.n_classes; ++i) ord[i] = i;
    std::sort(ord, ord + head.n_classes, [&](int lhs, int rhs) {
        return head.classes[lhs].weight.form.bits > head.classes[rhs].weight.form.bits;
    });
    for (int i = 0; i < head.n_classes; ++i) {
        const auto& cls = head.classes[ord[i]];
        MmaArgs a{};
        a.c = make_dev_ctx(cls.weight);
        a.xq = xh;
        a.xq_lo = xl;
        a.xs = xs;
        a.y_f32 = logits;
        a.row_ids = cls.ids;
        a.ldy = ld_logits;
        a.M = M;
        a.vocab_offset = head.vocab_offset;
        a.n_vocab = static_cast<uint32_t>(head.n_vocab);
        if (!run_mma_one(q, nullptr, backend, a, cls.weight.form.bits, true, ev)) return false;
    }
    return true;
}

}  // namespace xe_detail

}  // namespace strata::kernels::iqr
