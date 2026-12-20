// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's IQR decoding and scale evaluation for use by both SYCL kernel paths.
// src/kernels/xe/iqr_parts.hpp - shared SYCL device decoder, scale evaluator, and internal dispatch interface for
// IQR-V4 kernels (shared between src/kernels/xe/iqr.cpp and src/kernels/xe/iqr_mma.cpp).
#pragma once

#include "cuda_intrinsics.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/iqr.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::iqr::xe_detail {

using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

/// Compact device context passed by value into IQR kernels.
struct DevCtx {
    const uint32_t* w_u32 = nullptr;   ///< repacked codes (or int8 pointer cast for SignedI8)
    const void* scale = nullptr;       ///< RowF32: float[N]; Bf16Group128: uint16_t[tile_major]; E4m3: uint8_t
    const void* scale2 = nullptr;      ///< RowF32: optional float[nkb]; E4m3: float*; U8Group256: uint16_t[N]
    const int8_t* lut = nullptr;       ///< TrellisLut / ScalarTable table in global memory
    const uint8_t* zeros = nullptr;    ///< Zero plane [tile_major]
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t nkb = 0;                  ///< K / 128
    uint32_t run_tiles = 1;            ///< run_rows / 16
    uint32_t mad_a24 = kDefaultMadA;
    uint32_t mad_b = kDefaultMadB;
    uint32_t mad_a_g[4] = {kDefaultMadA, 0u, 0u, 0u};
    uint32_t mad_b_g[4] = {kDefaultMadB, 0u, 0u, 0u};
    uint32_t g = 1;
    uint32_t bits = 0;
    uint32_t state_bits = 16;          ///< L
    uint32_t scale_kind = 0;           ///< static_cast<uint32_t>(ScaleKind)
    uint32_t kind = 0;                 ///< static_cast<uint32_t>(Kind)

    /// Direct per-(output column `col`, group `g_idx`) weight scale (`g_idx` = 256-K group for U8Group256RowBf16,
    /// else 128-K group `kb`), including any per-row factor so no epilogue rescale is required.
    inline float row_scale(uint32_t col, uint32_t g_idx) const noexcept;
};

inline DevCtx make_dev_ctx(const WeightDev& w) noexcept {
    DevCtx c{};
    c.w_u32 = reinterpret_cast<const uint32_t*>(w.codes);
    c.scale = w.scale;
    c.scale2 = w.scale2;
    c.lut = w.lut;
    c.zeros = w.zeros;
    c.N = static_cast<uint32_t>(w.rows);
    c.K = static_cast<uint32_t>(w.cols);
    c.nkb = static_cast<uint32_t>(w.cols / kBlockK);
    c.run_tiles = is_trellis(w.form.kind) ? static_cast<uint32_t>(w.form.run_rows / kTileRows) : 1u;
    c.mad_a24 = w.form.mad_a;
    c.mad_b = w.form.mad_b;
    for (int j = 0; j < 4; ++j) {
        c.mad_a_g[j] = w.form.mad_a_g[j] & 0xFFFFFFu;
        c.mad_b_g[j] = w.form.mad_b_g[j];
    }
    c.g = static_cast<uint32_t>(w.form.g);
    c.bits = static_cast<uint32_t>(w.form.bits);
    c.state_bits = static_cast<uint32_t>(w.form.state_bits);
    c.scale_kind = static_cast<uint32_t>(w.form.scale);
    c.kind = static_cast<uint32_t>(w.form.kind);
    return c;
}

inline uint32_t funnel_shr(uint32_t hi, uint32_t lo, uint32_t shift) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
    return __builtin_amdgcn_alignbit(hi, lo, shift);
#else
    return (lo >> shift) | (hi << (32u - shift));
#endif
}

/// Fast 24-bit MAD hash for standard IQR-V4 trellis constants (a <= 0xFFFFFFu, st < 2^16).
/// Uses full-rate 1-cycle v_mad_u32_u24 on AMDGCN instead of quarter-rate 64-bit multiply, and narrows `st` to
/// uint16_t (valid since L <= 16) so Intel Xe emits single-instruction 16x32 `mad(uw, ud)`.
inline uint32_t mad_hash24(uint32_t st, uint32_t a, uint32_t b) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
    uint32_t r;
    asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(r) : "v"(st), "v"(a), "v"(b));
    return r & 0x3F3F3F3Fu;
#else
    return (static_cast<uint32_t>(static_cast<uint16_t>(st)) * a + b) & 0x3F3F3F3Fu;
#endif
}

/// Generic 32-bit MAD hash fallback when a > 0xFFFFFFu (st < 2^16 invariant still holds for L <= 16).
inline uint32_t mad_hash32(uint32_t st, uint32_t a, uint32_t b) noexcept {
    return (static_cast<uint32_t>(static_cast<uint16_t>(st)) * a + b) & 0x3F3F3F3Fu;
}

template<bool MAD24>
inline uint32_t mad_hash_t(uint32_t st, uint32_t a, uint32_t b) noexcept {
    if constexpr (MAD24) return mad_hash24(st, a, b);
    else return mad_hash32(st, a, b);
}

/// Dispatch mad24 vs mad32 only on AMDGCN (where 24-bit multiply is 4x faster than 32-bit); other targets share one
/// code path so unrolled decode loops are not duplicated in instruction cache.
template<class Fn>
inline void dispatch_mad24(uint32_t a, Fn&& fn) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
    if ((a >> 24) == 0u) fn(std::true_type{});
    else fn(std::false_type{});
#else
    (void) a;
    fn(std::true_type{});
#endif
}

inline uint32_t mad_hash(uint32_t st, uint32_t a, uint32_t b) noexcept {
    return ((a >> 24) == 0u) ? mad_hash24(st, a, b) : mad_hash32(st, a, b);
}

inline uint32_t splat_byte(uint32_t xv, uint32_t e) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
    return strata::kernels::xe::byte_perm(xv, 0u, e * 0x1111u);
#else
    return ((xv >> (8u * e)) & 0xFFu) * 0x01010101u;
#endif
}

inline uint32_t pack4_i8(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) noexcept {
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__AMDGCN__) || defined(__NVPTX__))
    const uint32_t p01 = strata::kernels::xe::byte_perm(v0, v1, 0x0040u);
    const uint32_t p23 = strata::kernels::xe::byte_perm(v2, v3, 0x0040u);
    return strata::kernels::xe::byte_perm(p01, p23, 0x5410u);
#else
    return (v0 & 0xFFu) | ((v1 & 0xFFu) << 8) | ((v2 & 0xFFu) << 16) | ((v3 & 0xFFu) << 24);
#endif
}

inline float dev_f32_from_bf16(uint16_t h) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

inline uint16_t dev_bf16_from_f32(float f) noexcept {
    const uint32_t i = sycl::bit_cast<uint32_t>(f);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16) | 64u);
    return static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
}

/// W0-2 saturated FP16 conversion (finite values clamped to +-65504, NaN preserved).
inline uint16_t dev_hf_sat_bits(float f) noexcept {
    const float s = sycl::isnan(f) ? f : sycl::fmin(sycl::fmax(f, -65504.0f), 65504.0f);
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(s));
}

inline float dev_f32_from_e4m3(uint8_t u) noexcept {
    const uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24;
    const uint32_t exp = (u >> 3) & 0x0Fu;
    const uint32_t man = u & 0x07u;
    uint32_t out = 0;
    if (exp == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            const uint32_t sh = (man >= 4u) ? 1u : ((man >= 2u) ? 2u : 3u);
            out = sign | ((121u - sh) << 23) | (((man << sh) & 0x07u) << 20);
        }
    } else if (exp == 15u && man == 7u) {
        out = sign | 0x7FC00000u;
    } else {
        out = sign | ((exp - 7u + 127u) << 23) | (man << 20);
    }
    return sycl::bit_cast<float>(out);
}

/// Fold scale applied per (row r, 128-K block kb) inside the K-loop.
/// For RowF32 this is the block's shared col_factor (1.0f if scale2 == nullptr); the row's f32 scale is applied once
/// in the epilogue via `eval_row_scale`.
template<int SC>
inline float eval_fold_scale(const DevCtx& c, uint32_t r, uint32_t kb) noexcept {
    if constexpr (SC == static_cast<int>(ScaleKind::RowF32)) {
        (void) r;
        return c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
    } else if constexpr (SC == static_cast<int>(ScaleKind::Bf16Group128)) {
        const size_t idx =
            (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                ? (static_cast<size_t>(r) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb))
                : ((static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                   static_cast<size_t>(r & 15u));
        return dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale)[idx]);
    } else if constexpr (SC == static_cast<int>(ScaleKind::E4m3Group128TensorF32) ||
                         SC == static_cast<int>(ScaleKind::E4m3Group128RowF32)) {
        const size_t idx = (static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                           static_cast<size_t>(r & 15u);
        const uint8_t e = static_cast<const uint8_t*>(c.scale)[idx];
        const float s2 = static_cast<const float*>(
            c.scale2)[SC == static_cast<int>(ScaleKind::E4m3Group128RowF32) ? r : 0u];
        return dev_f32_from_bf16(dev_bf16_from_f32(s2 * dev_f32_from_e4m3(e)));
    } else {
        const uint32_t nkb256 = c.nkb >> 1;
        const uint8_t s1 =
            static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(nkb256) + (kb >> 1)];
        const float s2 = dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]);
        return static_cast<float>(s1) * s2;
    }
}

template<int SC>
inline float eval_row_scale(const DevCtx& c, uint32_t r) noexcept {
    if constexpr (SC == static_cast<int>(ScaleKind::RowF32)) {
        return static_cast<const float*>(c.scale)[r];
    } else {
        (void) c;
        (void) r;
        return 1.0f;
    }
}

inline float DevCtx::row_scale(uint32_t col, uint32_t g_idx) const noexcept {
    switch (static_cast<ScaleKind>(scale_kind)) {
        case ScaleKind::RowF32: {
            const float rs = static_cast<const float*>(scale)[col];
            const float cf = scale2 != nullptr ? static_cast<const float*>(scale2)[g_idx] : 1.0f;
            return rs * cf;
        }
        case ScaleKind::Bf16Group128: {
            const size_t idx =
                (kind == static_cast<uint32_t>(Kind::SignedI8))
                    ? (static_cast<size_t>(col) * static_cast<size_t>(nkb) + static_cast<size_t>(g_idx))
                    : ((static_cast<size_t>(col >> 4) * static_cast<size_t>(nkb) + static_cast<size_t>(g_idx)) * 16u +
                       static_cast<size_t>(col & 15u));
            return dev_f32_from_bf16(static_cast<const uint16_t*>(scale)[idx]);
        }
        case ScaleKind::E4m3Group128TensorF32:
        case ScaleKind::E4m3Group128RowF32: {
            const size_t idx =
                (static_cast<size_t>(col >> 4) * static_cast<size_t>(nkb) + static_cast<size_t>(g_idx)) * 16u +
                static_cast<size_t>(col & 15u);
            const uint8_t e = static_cast<const uint8_t*>(scale)[idx];
            const float s2 = static_cast<const float*>(
                scale2)[scale_kind == static_cast<uint32_t>(ScaleKind::E4m3Group128RowF32) ? col : 0u];
            return dev_f32_from_bf16(dev_bf16_from_f32(s2 * dev_f32_from_e4m3(e)));
        }
        default: {
            const uint32_t nkb256 = nkb >> 1;
            const uint8_t s1 =
                static_cast<const uint8_t*>(scale)[static_cast<size_t>(col) * static_cast<size_t>(nkb256) +
                                                   static_cast<size_t>(g_idx)];
            const float s2 = dev_f32_from_bf16(static_cast<const uint16_t*>(scale2)[col]);
            return static_cast<float>(s1) * s2;
        }
    }
}

/// Coalesced load of one 16-row x 128-K unit for virtual lane `lane` (0..31).
/// Reads `B / 2` coalesced 16-byte u32x4 loads + `(B & 1)` coalesced 8-byte u32x2 load.
/// If `IS_TRELLIS`, also fetches the 4 continuation dwords `p[0..3]` from the unit above (`rp`).
template<int B, bool IS_TRELLIS>
struct RawUnit {
    static constexpr int ND = 2 * B;
    static constexpr int CB = 16 * B;
    static constexpr int NW = IS_TRELLIS ? ((15 * B + 16 + 31) / 32) : 1;
    uint32_t d[ND];
    uint32_t p[IS_TRELLIS ? 4 : 1];
};

template<int B, bool IS_TRELLIS>
inline RawUnit<B, IS_TRELLIS> fetch_unit(const uint32_t* w_u32, uint32_t nkb, uint32_t run_tiles, uint32_t rt,
                                         uint32_t kb, uint32_t lane, bool live) noexcept {
    RawUnit<B, IS_TRELLIS> r{};
    if (!live) return r;
    constexpr int kUdw = unit_dwords(B);
    constexpr int kN4 = B / 2;
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        const size_t off = (static_cast<size_t>(g) * 32u + static_cast<size_t>(lane)) * 4u;
        const u32x4 v = *reinterpret_cast<const u32x4*>(unit + off);
        r.d[4 * g + 0] = v[0];
        r.d[4 * g + 1] = v[1];
        r.d[4 * g + 2] = v[2];
        r.d[4 * g + 3] = v[3];
    }
    if constexpr ((B & 1) != 0) {
        const size_t off = static_cast<size_t>(kN4) * 128u + static_cast<size_t>(lane) * 2u;
        const u32x2 v = *reinterpret_cast<const u32x2*>(unit + off);
        r.d[4 * kN4 + 0] = v[0];
        r.d[4 * kN4 + 1] = v[1];
    }
    if constexpr (IS_TRELLIS) {
        if (run_tiles == 1u) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int pdw = (e * 16 * B) >> 5;
                r.p[e] = r.d[pdw];
            }
        } else {
            const uint32_t rp = (rt % run_tiles == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
            const uint32_t* up =
                w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                            static_cast<size_t>(kUdw);
            if constexpr (B == 2) {
                const u32x4 pv = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(lane) * 4u);
                r.p[0] = pv[0];
                r.p[1] = pv[1];
                r.p[2] = pv[2];
                r.p[3] = pv[3];
            } else if constexpr (B == 3) {
                const u32x4 pv = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(lane) * 4u);
                r.p[0] = pv[0];
                r.p[1] = pv[1];
                r.p[2] = pv[3];
                r.p[3] = up[128u + static_cast<size_t>(lane) * 2u];
            } else if constexpr (B == 4) {
                const u32x4 pv0 = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(lane) * 4u);
                const u32x4 pv1 = *reinterpret_cast<const u32x4*>(up + 128u + static_cast<size_t>(lane) * 4u);
                r.p[0] = pv0[0];
                r.p[1] = pv0[2];
                r.p[2] = pv1[0];
                r.p[3] = pv1[2];
            } else if constexpr (B == 5) {
                const u32x4 pv0 = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(lane) * 4u);
                const u32x4 pv1 = *reinterpret_cast<const u32x4*>(up + 128u + static_cast<size_t>(lane) * 4u);
                r.p[0] = pv0[0];
                r.p[1] = pv0[2];
                r.p[2] = pv1[1];
                r.p[3] = pv1[3];
            } else if constexpr (B == 6) {
                const u32x4 pv0 = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(lane) * 4u);
                const u32x4 pv1 = *reinterpret_cast<const u32x4*>(up + 128u + static_cast<size_t>(lane) * 4u);
                const u32x4 pv2 = *reinterpret_cast<const u32x4*>(up + 256u + static_cast<size_t>(lane) * 4u);
                r.p[0] = pv0[0];
                r.p[1] = pv0[3];
                r.p[2] = pv1[2];
                r.p[3] = pv2[1];
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int pdw = (e * 16 * B) >> 5;
                    r.p[e] = up[unit_dword_index(B, static_cast<int>(lane), pdw)];
                }
            }
        }
    }
    return r;
}

template<int ND>
inline uint32_t extract_bits(const uint32_t (&d)[ND], int bit_off, int width) noexcept {
    const int q = bit_off >> 5;
    const int s = bit_off & 31;
    const uint32_t mask = (width == 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(width)) - 1u);
    if (s + width <= 32) return (d[q] >> static_cast<unsigned>(s)) & mask;
    return funnel_shr(q + 1 < ND ? d[q + 1] : 0u, d[q], static_cast<unsigned>(s)) & mask;
}

/// Stitch column `e`'s 16*B code bits and its continuation into `NW` dwords `cw[e][0..NW-1]` so every row state is a
/// simple bit-field extraction.
template<int B>
inline void build_trellis_columns(const RawUnit<B, true>& r, uint32_t (&cw)[4][RawUnit<B, true>::NW]) noexcept {
    constexpr int CB = 16 * B;
    constexpr int ND = 2 * B;
    constexpr int NW = RawUnit<B, true>::NW;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int pbit = (e * CB) & 31;
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int a = e * CB + 32 * i;
            const int oe = e * CB + CB;
            const int q = a >> 5;
            const int s = a & 31;
            if (a + 32 <= oe) {
                cw[e][i] = (s == 0) ? r.d[q] : funnel_shr(r.d[q + 1], r.d[q], static_cast<unsigned>(s));
            } else if (a >= oe) {
                const int sh = pbit + (a - oe);
                cw[e][i] = sh < 32 ? (r.p[e] >> static_cast<unsigned>(sh)) : 0u;
            } else {
                const int n0 = oe - a;
                const uint32_t lo = extract_bits<ND>(r.d, a, n0);
                cw[e][i] = lo | ((r.p[e] >> static_cast<unsigned>(pbit)) << static_cast<unsigned>(n0));
            }
        }
    }
}

/// Precompute mid-words (bits 16..47 of cw[e][i+1]:cw[e][i]) once per unit so every crossing state (L <= 16)
/// extracts with a single shift+mask instead of a funnel shift per row.
template<int B>
inline void build_trellis_mids(const uint32_t (&cw)[4][RawUnit<B, true>::NW],
                               uint32_t (&mw)[4][RawUnit<B, true>::NW]) noexcept {
    constexpr int NW = RawUnit<B, true>::NW;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            mw[e][i] = (i + 1 < NW) ? funnel_shr(cw[e][i + 1], cw[e][i], 16u) : 0u;
        }
    }
}

/// Single-column trellis extraction (`e` in 0..3): builds `cw[0..NW-1]` and `mw[0..NW-1]` for one column at a time,
/// cutting live column/mid state by 4x (e.g. 32 -> 8 registers at B=5) when iterating `e` outer, `q` inner.
template<int B, int E>
inline void build_trellis_col_and_mids_1(const RawUnit<B, true>& r, uint32_t (&cw)[RawUnit<B, true>::NW],
                                         uint32_t (&mw)[RawUnit<B, true>::NW]) noexcept {
    constexpr int CB = 16 * B;
    constexpr int ND = 2 * B;
    constexpr int NW = RawUnit<B, true>::NW;
    constexpr int pbit = (E * CB) & 31;
    constexpr int oe = E * CB + CB;
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        const int a = E * CB + 32 * i;
        const int q = a >> 5;
        const int s = a & 31;
        if (a + 32 <= oe) {
            cw[i] = (s == 0) ? r.d[q] : funnel_shr(r.d[q + 1], r.d[q], static_cast<unsigned>(s));
        } else if (a >= oe) {
            const int sh = pbit + (a - oe);
            cw[i] = sh < 32 ? (r.p[E] >> static_cast<unsigned>(sh)) : 0u;
        } else {
            const int n0 = oe - a;
            const uint32_t lo = extract_bits<ND>(r.d, a, n0);
            cw[i] = lo | ((r.p[E] >> static_cast<unsigned>(pbit)) << static_cast<unsigned>(n0));
        }
    }
#pragma unroll
    for (int i = 0; i < NW; ++i) {
        mw[i] = (i + 1 < NW) ? funnel_shr(cw[i + 1], cw[i], 16u) : 0u;
    }
}

template<int B>
inline uint32_t trellis_state_fast_1(const uint32_t (&cw)[RawUnit<B, true>::NW],
                                     const uint32_t (&mw)[RawUnit<B, true>::NW], int q, uint32_t st_mask) noexcept {
    const int o = q * B;
    const int i = o >> 5;
    const int s = o & 31;
    if (s + 16 <= 32) return (cw[i] >> static_cast<unsigned>(s)) & st_mask;
    return (mw[i] >> static_cast<unsigned>(s - 16)) & st_mask;
}

/// Fast row `q` (0..15, bottom-up) state extraction using precomputed `mw` and precomputed `st_mask = (1u << L) - 1u`.
template<int B>
inline uint32_t trellis_state_fast(const uint32_t (&cw)[4][RawUnit<B, true>::NW],
                                   const uint32_t (&mw)[4][RawUnit<B, true>::NW], int q, int e,
                                   uint32_t st_mask) noexcept {
    const int o = q * B;
    const int i = o >> 5;
    const int s = o & 31;
    if (s + 16 <= 32) return (cw[e][i] >> static_cast<unsigned>(s)) & st_mask;
    return (mw[e][i] >> static_cast<unsigned>(s - 16)) & st_mask;
}

/// Extract row `q` (0..15, bottom-up: q=0 is tile row 15, q=15 is tile row 0) state of column `e` (0..3).
template<int B>
inline uint32_t trellis_state(const uint32_t (&cw)[4][RawUnit<B, true>::NW], int q, int e, uint32_t L) noexcept {
    constexpr int NW = RawUnit<B, true>::NW;
    const int o = q * B;
    const int i = o >> 5;
    const int s = o & 31;
    const uint32_t mask = (1u << L) - 1u;
    if (s + 16 <= 32) return (cw[e][i] >> static_cast<unsigned>(s)) & mask;
    return funnel_shr(i + 1 < NW ? cw[e][i + 1] : 0u, cw[e][i], static_cast<unsigned>(s)) & mask;
}

/// Decode all 16 rows x 4 columns (packed int8x4 in `w[0..15]`, top-down row order) for a trellis unit.
template<int B, bool IS_MAD>
inline void decode_trellis_unit_i8(const RawUnit<B, true>& r, const DevCtx& c, const int8_t* lut_slm,
                                   uint32_t (&w)[16]) noexcept {
    uint32_t cw[4][RawUnit<B, true>::NW];
    build_trellis_columns<B>(r, cw);
    const uint32_t L = c.state_bits;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        uint32_t v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t st = trellis_state<B>(cw, q, e, L);
            if constexpr (IS_MAD) {
                const uint32_t h = mad_hash(st, a24, mb);
                v[e] = static_cast<uint32_t>(strata::kernels::xe::dp4a(static_cast<int>(h), 0x01010101, -126));
            } else {
                v[e] = static_cast<uint32_t>(static_cast<uint8_t>(lut_slm[st]));
            }
        }
        w[15 - q] = pack4_i8(v[0], v[1], v[2], v[3]);
    }
}

/// Decode all 16 rows x 4 columns (packed int8x4 in `w[0..15]`, top-down row order) for a MIX2 v2 mix.madg unit.
/// Step-major tile layout (plan §3.1): each tile has `S = 16 / G` steps, each step is `16 * KBITS` bytes (`4 * KBITS`
/// uint32 words, exact 16B multiple). Virtual lane `lane` (0..31) reads 4 consecutive `KBITS`-bit codes (`4 * KBITS
/// <= 28` bits) strictly inside the step's aligned uint32 range without out-of-bounds reads, seeds its 12-bit state
/// shift register from the run-closed previous tile `rp`, and decodes `G` output rows per step using `(mad_a_g[j],
/// mad_b_g[j])`.
template<int KBITS>
inline uint32_t madg_read_lane4(const uint32_t* step_u32, uint32_t lane) noexcept {
    constexpr uint32_t kWidth = static_cast<uint32_t>(4 * KBITS);
    const uint32_t bit0 = lane * kWidth;
    const uint32_t qi = bit0 >> 5;
    const uint32_t sb = bit0 & 31u;
    const uint32_t lo = step_u32[qi];
    if (sb + kWidth > 32u) {
        return funnel_shr(step_u32[qi + 1u], lo, sb);
    }
    return lo >> sb;
}

template<int G, int KBITS>
struct MadgRawUnit {
    static constexpr int kS = 16 / G;
    static constexpr int kSpan = (12 + KBITS - 1) / KBITS;
    static constexpr int kPrev = kSpan - 1;  // 1 (k=7), 2 (k=5), 3 (k=3)
    uint32_t prev[kPrev];
    uint32_t cur[kS];
};

template<int G, int KBITS>
inline MadgRawUnit<G, KBITS> fetch_madg_unit(const uint32_t* w_u32, uint32_t nkb, uint32_t run_tiles, uint32_t rt,
                                             uint32_t kb, uint32_t lane, bool live) noexcept {
    MadgRawUnit<G, KBITS> r{};
    if (!live) return r;
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr int kStepU32 = 4 * KBITS;
    constexpr int kTileU32 = kS * kStepU32;
    const uint32_t rp = (rt % run_tiles == 0u) ? (rt + run_tiles - 1u) : (rt - 1u);
    const uint32_t* tile_cur =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kTileU32);
    const uint32_t* tile_prev =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kTileU32);
#pragma unroll
    for (int p = 0; p < kPrev; ++p) {
        r.prev[p] = madg_read_lane4<KBITS>(tile_prev + static_cast<size_t>(kS - kPrev + p) * kStepU32, lane);
    }
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        r.cur[s] = madg_read_lane4<KBITS>(tile_cur + static_cast<size_t>(s) * kStepU32, lane);
    }
    return r;
}

template<int G, int KBITS>
inline void decode_madg_raw_i8(const MadgRawUnit<G, KBITS>& raw, const DevCtx& c, uint32_t (&w)[16]) noexcept {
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
                v[e] = static_cast<uint32_t>(strata::kernels::xe::dp4a(static_cast<int>(h), 0x01010101, -126));
            }
            w[s * G + j] = pack4_i8(v[0], v[1], v[2], v[3]);
        }
    }
}

template<int G, int KBITS>
inline void decode_madg_unit_i8(const DevCtx& c, uint32_t rt, uint32_t kb, uint32_t lane,
                                uint32_t (&w)[16]) noexcept {
    const MadgRawUnit<G, KBITS> raw = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, lane, true);
    decode_madg_raw_i8<G, KBITS>(raw, c, w);
}

/// Decode all 16 rows x 4 columns for ScalarTable or Zero unit.
template<int B, bool IS_ZERO>
inline void decode_scalar_unit_i8(const RawUnit<B, false>& r, const DevCtx& c, const int8_t* lut_slm, uint32_t rt,
                                  uint32_t kb, uint32_t (&w)[16]) noexcept {
    constexpr int ND = 2 * B;
    const size_t zoff = (static_cast<size_t>(rt) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u;
#pragma unroll
    for (int q = 0; q < 16; ++q) {
        uint32_t v[4];
        int z = 0;
        if constexpr (IS_ZERO) {
            z = static_cast<int>(c.zeros[zoff + static_cast<size_t>(q)]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t code = extract_bits<ND>(r.d, (q * 4 + e) * B, B);
            if constexpr (IS_ZERO) {
                v[e] = static_cast<uint32_t>(static_cast<int>(code) - z);
            } else {
                v[e] = static_cast<uint32_t>(static_cast<uint8_t>(lut_slm[code]));
            }
        }
        w[q] = pack4_i8(v[0], v[1], v[2], v[3]);
    }
}

/// Internal bridge to 3-GPU int8 matrix engine kernels (src/kernels/xe/iqr_mma.cpp).
/// Returns true and fills `ev` if a matrix-engine kernel handled the call, false to fall back to DP4a.
bool iqr_mma_gemm(sycl::queue& q, const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y,
                  uint16_t* y_bf16, uint16_t* y_f16, int64_t ldy, bool add, void* stream, sycl::event& ev,
                  int a_rows_cap = 0);

bool iqr_mma_gemm_pair(sycl::queue& q, const WeightDev& w0, const WeightDev& w1, const int8_t* xq, const float* xs,
                       int M, void* y0, int64_t ldy0, int out_kind0, void* y1, int64_t ldy1, int out_kind1,
                       void* stream, sycl::event& ev, int a_rows_cap = 0);

bool iqr_mma_logits_vocab(sycl::queue& q, const VheadDev& head, const int8_t* xh, const int8_t* xl, const float* xs,
                          int M, float* logits, int64_t ld_logits, sycl::event& ev);

}  // namespace strata::kernels::iqr::xe_detail
