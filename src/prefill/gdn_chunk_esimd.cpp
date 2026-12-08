// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/gdn_chunk_esimd.cpp - Intel XMX ESIMD FP16 DPAS CK=32 chunked DeltaNet prep & scan.
//
// Prep uses 4 hardware threads per (chunk, key head) in 128-GRF mode: cooperative XMX DPAS Gram products
// (K.K^T hi/lo, Q.K^T) into 16 KiB SLM, followed by parallel per-value-head 16x16 block inversion of
// T = (I + A)^-1 (zero dynamic register indexing, zero spills).
// Scan keeps the 128 x 16 FP32 state slice per hardware thread in 16 x 8x16 accumulators (128 GRFs in 256-GRF mode),
// with scoped live ranges (peak <= 204 GRFs, zero spills) and butterfly-vectorized VNNI/transpose packing.
// On non-Intel device passes (__NVPTX__ / __AMDGCN__), compiles empty kernel bodies as qsa_prompt_attn_esimd.cpp does;
// gdn_chunk_esimd_available() checks MatrixForm::xmx_f16 and SLM size so it is never launched there.
#include "gdn_chunk_esimd.hpp"

#include "strata/kernels/gdn.hpp"
#include "strata/kernels/matrix_report.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define STRATA_GDN_ESIMD_BODY 0
#if defined(__AMDGCN__)
#define SYCL_ESIMD_KERNEL __attribute__((sycl_explicit_simd))
#define SYCL_ESIMD_FUNCTION __attribute__((sycl_explicit_simd))
#else
#include <sycl/ext/intel/esimd.hpp>
#endif
#else
#define STRATA_GDN_ESIMD_BODY 1
#include <sycl/ext/intel/esimd.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::prefill {
namespace {

constexpr int S = 128;
constexpr int CK = 32;

// SLM layout for Prep (4 threads/WG, 16 KiB total, reused between phases):
//   Phase 1: K_hi [4][8][8x16] half = 8192 B, K_lo [4][8][8x16] half = 8192 B
//   Phase 2: KK [32][32] float = 4096 B, QK [32][32] float = 4096 B
[[maybe_unused]] constexpr uint32_t O_P_KH = 0u;
[[maybe_unused]] constexpr uint32_t O_P_KL = 8192u;
[[maybe_unused]] constexpr uint32_t O_P_KK = 0u;
[[maybe_unused]] constexpr uint32_t O_P_QK = 4096u;
[[maybe_unused]] constexpr uint32_t PREP_SLM_BYTES = 16384u;

// SLM layout for Scan (CK=32, S=128):
//   K_hi [4][8][8x16] half = 8192 B
//   Q_hi [4][8][8x16] half = 8192 B
//   K_hi^T [16][2][8x16] half = 8192 B
//   K_lo^T [16][2][8x16] half = 8192 B
//   T_hi [4][2][8x16] half = 2048 B
//   T_lo [4][2][8x16] half = 2048 B
//   P    [4][2][8x16] half = 2048 B
//   e, f, beta [3][32] float = 384 B
//   O_SN [32][8] float = 1024 B (NORM only)
constexpr uint32_t O_SK = 0u;
constexpr uint32_t O_SQ = O_SK + 8192u;
constexpr uint32_t O_SKT = O_SQ + 8192u;
constexpr uint32_t O_SKTL = O_SKT + 8192u;
constexpr uint32_t O_ST = O_SKTL + 8192u;
constexpr uint32_t O_STL = O_ST + 2048u;
constexpr uint32_t O_SP = O_STL + 2048u;
constexpr uint32_t O_SE = O_SP + 2048u;
constexpr uint32_t O_SF = O_SE + 128u;
constexpr uint32_t O_SB = O_SF + 128u;
constexpr uint32_t O_SN = O_SB + 128u;
constexpr uint32_t SLM_MIN_BYTES = O_SN + 4096u;     // Form 2 minimum (43.4 KiB)
[[maybe_unused]] constexpr uint32_t O_SD = O_SK;     // reuses O_SK + O_SQ (16 KiB) after barrier (2)

#if STRATA_GDN_ESIMD_BODY
using namespace sycl::ext::intel::esimd;
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 128> dpas_f16(const simd<float, 128>& acc,
                                                                      const simd<sycl::half, 256>& b,
                                                                      const simd<sycl::half, 128>& a) {
    return xmx::dpas<8, 8, float, float, sycl::half, sycl::half, xmx::dpas_argument_type::fp16,
                     xmx::dpas_argument_type::fp16>(acc, b, a);
}

// Pack two 8x16 FP32 tiles (rows 0..7 and rows 8..15, 16 columns) into 16x16 VNNI FP16 hi and lo B operands.
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void pack_vnni_hi_lo(const simd<float, 128>& c0, const simd<float, 128>& c1,
                                                                 simd<sycl::half, 256>& bhi,
                                                                 simd<sycl::half, 256>& blo) {
    {
        simd<sycl::half, 128> h0 = c0;
        simd<sycl::half, 128> l0 = c0 - simd<float, 128>(h0);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>(s * 32 + 0) = h0.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>(s * 32 + 1) = h0.template select<16, 1>((2 * s + 1) * 16);
            blo.template select<16, 2>(s * 32 + 0) = l0.template select<16, 1>((2 * s) * 16);
            blo.template select<16, 2>(s * 32 + 1) = l0.template select<16, 1>((2 * s + 1) * 16);
        }
    }
    {
        simd<sycl::half, 128> h1 = c1;
        simd<sycl::half, 128> l1 = c1 - simd<float, 128>(h1);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>((4 + s) * 32 + 0) = h1.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>((4 + s) * 32 + 1) = h1.template select<16, 1>((2 * s + 1) * 16);
            blo.template select<16, 2>((4 + s) * 32 + 0) = l1.template select<16, 1>((2 * s) * 16);
            blo.template select<16, 2>((4 + s) * 32 + 1) = l1.template select<16, 1>((2 * s + 1) * 16);
        }
    }
}

// Pack two 8x16 FP32 tiles into a single 16x16 VNNI FP16 hi B operand.
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void pack_vnni_hi(const simd<float, 128>& c0, const simd<float, 128>& c1,
                                                              simd<sycl::half, 256>& bhi) {
    {
        simd<sycl::half, 128> h0 = c0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>(s * 32 + 0) = h0.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>(s * 32 + 1) = h0.template select<16, 1>((2 * s + 1) * 16);
        }
    }
    {
        simd<sycl::half, 128> h1 = c1;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            bhi.template select<16, 2>((4 + s) * 32 + 0) = h1.template select<16, 1>((2 * s) * 16);
            bhi.template select<16, 2>((4 + s) * 32 + 1) = h1.template select<16, 1>((2 * s + 1) * 16);
        }
    }
}

// Vectorized 4x4 transpose of uint64_t (max stride 2, no scalarized moves).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint64_t, 16> transpose_4x4_u64(simd<uint64_t, 16> x) {
    simd<uint64_t, 8> xe, xo;
    xe.template select<4, 1>(0) = x.template select<4, 1>(0);
    xe.template select<4, 1>(4) = x.template select<4, 1>(8);
    xo.template select<4, 1>(0) = x.template select<4, 1>(4);
    xo.template select<4, 1>(4) = x.template select<4, 1>(12);
    simd<uint64_t, 8> a, b;
    a.template select<4, 2>(0) = xe.template select<4, 2>(0);
    a.template select<4, 2>(1) = xo.template select<4, 2>(0);
    b.template select<4, 2>(0) = xe.template select<4, 2>(1);
    b.template select<4, 2>(1) = xo.template select<4, 2>(1);
    simd<uint64_t, 16> out;
    out.template select<2, 1>(0) = a.template select<2, 1>(0);
    out.template select<2, 1>(2) = a.template select<2, 1>(4);
    out.template select<2, 1>(4) = b.template select<2, 1>(0);
    out.template select<2, 1>(6) = b.template select<2, 1>(4);
    out.template select<2, 1>(8) = a.template select<2, 1>(2);
    out.template select<2, 1>(10) = a.template select<2, 1>(6);
    out.template select<2, 1>(12) = b.template select<2, 1>(2);
    out.template select<2, 1>(14) = b.template select<2, 1>(6);
    return out;
}

// Vectorized 8x8 transpose of uint32_t (max stride 2, zero scalarization on Xe2).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint32_t, 64> transpose_8x8_u32(simd<uint32_t, 64> u) {
    simd<uint32_t, 32> ev, od;
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
        ev.template select<8, 1>(rp * 8) = u.template select<8, 1>((2 * rp) * 8);
        od.template select<8, 1>(rp * 8) = u.template select<8, 1>((2 * rp + 1) * 8);
    }
    simd<uint32_t, 32> p0, p1;
    p0.template select<16, 2>(0) = ev.template select<16, 2>(0);
    p0.template select<16, 2>(1) = od.template select<16, 2>(0);
    p1.template select<16, 2>(0) = ev.template select<16, 2>(1);
    p1.template select<16, 2>(1) = od.template select<16, 2>(1);
    simd<uint64_t, 16> q0_64 = transpose_4x4_u64(p0.template bit_cast_view<uint64_t>());
    simd<uint64_t, 16> q1_64 = transpose_4x4_u64(p1.template bit_cast_view<uint64_t>());
    simd<uint32_t, 32> q0 = q0_64.template bit_cast_view<uint32_t>();
    simd<uint32_t, 32> q1 = q1_64.template bit_cast_view<uint32_t>();
    simd<uint32_t, 64> out;
#pragma unroll
    for (int cg = 0; cg < 4; ++cg) {
        out.template select<8, 1>((2 * cg) * 8) = q0.template select<8, 1>(cg * 8);
        out.template select<8, 1>((2 * cg + 1) * 8) = q1.template select<8, 1>(cg * 8);
    }
    return out;
}

// Transpose two 8x16 row-major FP16 tiles (rows 0..7 and 8..15, cols 0..15) into a 16x16 VNNI B operand of the
// transposed matrix (B[k][n] = src[n][k]).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<sycl::half, 256> pack_vnni_trans(simd<sycl::half, 128> m0,
                                                                                  simd<sycl::half, 128> m1) {
    simd<uint32_t, 64> t0 = transpose_8x8_u32(m0.template bit_cast_view<uint32_t>());
    simd<uint32_t, 64> t1 = transpose_8x8_u32(m1.template bit_cast_view<uint32_t>());
    simd<uint32_t, 128> bu;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        bu.template select<8, 1>(s * 16 + 0) = t0.template select<8, 1>(s * 8);
        bu.template select<8, 1>(s * 16 + 8) = t1.template select<8, 1>(s * 8);
    }
    return bu.template bit_cast_view<sycl::half>();
}

// Transpose two 8x16 row-major FP16 tiles (16x16) into two 8x16 row-major transposed tiles (keys 0..7 and 8..15).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void transpose_16x16_f16(simd<sycl::half, 128> m0, simd<sycl::half, 128> m1,
                                                                     simd<sycl::half, 128>& out_top,
                                                                     simd<sycl::half, 128>& out_bot) {
    simd<uint32_t, 64> t0 = transpose_8x8_u32(m0.template bit_cast_view<uint32_t>());
    simd<uint32_t, 64> t1 = transpose_8x8_u32(m1.template bit_cast_view<uint32_t>());
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        simd<uint32_t, 16> pu;
        pu.template select<8, 1>(0) = t0.template select<8, 1>(s * 8);
        pu.template select<8, 1>(8) = t1.template select<8, 1>(s * 8);
        simd<sycl::half, 32> ph = pu.template bit_cast_view<sycl::half>();
        out_top.template select<16, 1>((2 * s) * 16) = ph.template select<16, 2>(0);
        out_top.template select<16, 1>((2 * s + 1) * 16) = ph.template select<16, 2>(1);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        simd<uint32_t, 16> pu;
        pu.template select<8, 1>(0) = t0.template select<8, 1>((4 + s) * 8);
        pu.template select<8, 1>(8) = t1.template select<8, 1>((4 + s) * 8);
        simd<sycl::half, 32> ph = pu.template bit_cast_view<sycl::half>();
        out_bot.template select<16, 1>((2 * s) * 16) = ph.template select<16, 2>(0);
        out_bot.template select<16, 1>((2 * s + 1) * 16) = ph.template select<16, 2>(1);
    }
}

template<int N>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, N> sigm_vec(const simd<float, N>& x) {
    return simd<float, N>(1.0f) / (simd<float, N>(1.0f) + esimd::exp(-x));
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 16> unpack_bf16_u32x8(const simd<uint32_t, 8>& p) {
    simd<uint32_t, 16> zu;
    zu.template select<8, 2>(0) = p << 16u;
    zu.template select<8, 2>(1) = p & 0xFFFF0000u;
    return zu.template bit_cast_view<float>();
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 16> load_z16(const float* z, const uint16_t* z_bf16,
                                                                     size_t idx) {
    if (z_bf16 != nullptr) {
        const simd<uint32_t, 8> p =
            block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(z_bf16 + idx),
                                    esimd::properties{esimd::alignment<32>});
        return unpack_bf16_u32x8(p);
    }
    return block_load<float, 16>(z + idx, esimd::properties{esimd::alignment<64>});
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<sycl::half, 16> load_h16(const sycl::half* p) {
    simd<uint32_t, 8> u =
        block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(p), esimd::properties{esimd::alignment<32>});
    return u.template bit_cast_view<sycl::half>();
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_h16(sycl::half* p, simd<sycl::half, 16> v) {
    block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(p), v.template bit_cast_view<uint32_t>(),
                             esimd::properties{esimd::alignment<32>});
}
#endif

// ---------------------------------------------------------------------------
// Prep kernel: 4 hardware threads per (chunk, key head) in 128-GRF mode.
// Phase 1: each thread stages its 8 token rows of K_hi/K_lo into 16 KiB SLM, then
//          computes its 8-row strip of KK = K.K^T (hi/lo 3-product) and QK = Q.K^T via DPAS.
// Phase 2: threads 0..VPK-1 each handle one value head in parallel, inverting T = (I + A)^-1
//          via 16x16 block inversion (T00, M = A10*T00, T11, T10 = -T11*M) with zero spills.
// ---------------------------------------------------------------------------
template<int HK, int HV>
struct GdnChunkPrepEsimd {
    static constexpr int C = 2 * HK * S + HV * S;
    static constexpr int VPK = HV / HK;
    static constexpr int NW = 4;
    const float* h;
    const float* gate;
    const float* beta;
    sycl::half* tp;
    float* sc;
    int64_t t0;
    int64_t T;
    bool grouped;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    SYCL_ESIMD_KERNEL void operator()(sycl::nd_item<1> it) const {
#if STRATA_GDN_ESIMD_BODY
        slm_init<PREP_SLM_BYTES>();
        const int wg = (int) it.get_group(0);
        const int tid = (int) it.get_local_id(0);
        const int ch = wg / HK;
        const int qh = wg % HK;
        const int64_t tb = t0 + (int64_t) ch * CK;

        // Phase 1: stage K_hi, K_lo for this thread's 8 tokens across all 8 key blocks (branch-free batched loads)
        for (int kblk = 0; kblk < S / 16; ++kblk) {
            const int r0 = kblk * 16;
            simd<float, 16> vfk[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int64_t tok = tb + (int64_t) tid * 8 + u;
                const int64_t safe = tok < T ? tok : (T - 1);
                vfk[u] = block_load<float, 16>(h + safe * C + (int64_t) ((HK + qh) * S + r0),
                                               esimd::properties{esimd::alignment<64>});
            }
            simd<sycl::half, 128> kh, kl;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                simd<float, 16> z(0.0f);
                z.merge(vfk[u], simd_mask<16>(tb + (int64_t) tid * 8 + u < T ? 1 : 0));
                const simd<sycl::half, 16> hk = z;
                kh.template select<16, 1>(u * 16) = hk;
                kl.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z - simd<float, 16>(hk));
            }
            const uint32_t off = (uint32_t) (tid * 8 + kblk) * 256u;
            slm_block_store<sycl::half, 128>(O_P_KH + off, kh);
            slm_block_store<sycl::half, 128>(O_P_KL + off, kl);
        }
        barrier();

        // Accumulate this thread's 8-row strip of KK and QK
        simd<float, 128> kk0(0.0f), qk0(0.0f), kk1(0.0f), qk1(0.0f);
        for (int kblk = 0; kblk < S / 16; ++kblk) {
            const int r0 = kblk * 16;
            simd<float, 16> vfq[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int64_t tok = tb + (int64_t) tid * 8 + u;
                const int64_t safe = tok < T ? tok : (T - 1);
                vfq[u] = block_load<float, 16>(h + safe * C + (int64_t) (qh * S + r0),
                                               esimd::properties{esimd::alignment<64>});
            }
            simd<sycl::half, 128> qhf;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                simd<float, 16> z(0.0f);
                z.merge(vfq[u], simd_mask<16>(tb + (int64_t) tid * 8 + u < T ? 1 : 0));
                qhf.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z);
            }
            const simd<sycl::half, 128> kh_my = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t) (tid * 8 + kblk) * 256u);
            const simd<sycl::half, 128> kl_my = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t) (tid * 8 + kblk) * 256u);

            // Column block 0 (cols 0..15)
            {
                const simd<sycl::half, 128> kh0 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t) (0 * 8 + kblk) * 256u);
                const simd<sycl::half, 128> kh1 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t) (1 * 8 + kblk) * 256u);
                const simd<sycl::half, 256> bkh0 = pack_vnni_trans(kh0, kh1);
                kk0 = dpas_f16(kk0, bkh0, kh_my);
                kk0 = dpas_f16(kk0, bkh0, kl_my);
                qk0 = dpas_f16(qk0, bkh0, qhf);
            }
            {
                const simd<sycl::half, 128> kl0 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t) (0 * 8 + kblk) * 256u);
                const simd<sycl::half, 128> kl1 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t) (1 * 8 + kblk) * 256u);
                const simd<sycl::half, 256> bkl0 = pack_vnni_trans(kl0, kl1);
                kk0 = dpas_f16(kk0, bkl0, kh_my);
            }
            // Column block 1 (cols 16..31), rows 16..31 only
            if (tid >= 2) {
                {
                    const simd<sycl::half, 128> kh2 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t) (2 * 8 + kblk) * 256u);
                    const simd<sycl::half, 128> kh3 = slm_block_load<sycl::half, 128>(O_P_KH + (uint32_t) (3 * 8 + kblk) * 256u);
                    const simd<sycl::half, 256> bkh1 = pack_vnni_trans(kh2, kh3);
                    kk1 = dpas_f16(kk1, bkh1, kh_my);
                    kk1 = dpas_f16(kk1, bkh1, kl_my);
                    qk1 = dpas_f16(qk1, bkh1, qhf);
                }
                {
                    const simd<sycl::half, 128> kl2 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t) (2 * 8 + kblk) * 256u);
                    const simd<sycl::half, 128> kl3 = slm_block_load<sycl::half, 128>(O_P_KL + (uint32_t) (3 * 8 + kblk) * 256u);
                    const simd<sycl::half, 256> bkl1 = pack_vnni_trans(kl2, kl3);
                    kk1 = dpas_f16(kk1, bkl1, kh_my);
                }
            }
        }
        barrier();

        // Store lower-triangular KK and QK to SLM (reusing O_P_KH/O_P_KL)
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t row_off = (uint32_t) (tid * 8 + u) * 128u;
            slm_block_store<float, 16>(O_P_KK + row_off, kk0.template select<16, 1>(u * 16));
            slm_block_store<float, 16>(O_P_QK + row_off, qk0.template select<16, 1>(u * 16));
            if (tid >= 2) {
                slm_block_store<float, 16>(O_P_KK + row_off + 64u, kk1.template select<16, 1>(u * 16));
                slm_block_store<float, 16>(O_P_QK + row_off + 64u, qk1.template select<16, 1>(u * 16));
            }
        }
        barrier();

        // Phase 2: invert T = (I + A)^-1 per value head.
        // When VPK == 2 (NW == 4), pair two threads per value head using the unused 8 KiB upper half of the
        // 16 KiB Prep SLM: partner 0 computes T00 while partner 1 computes T11 in parallel, then both split
        // M10 = A10 * T00 and T10 = -T11 * M10 (bit-exact FP32, zero extra SLM, 2x Phase-2 throughput).
        if constexpr (VPK == 2) {
            const int vi = tid & 1;
            const int partner = tid >> 1;
            const int vh = grouped ? qh * VPK + vi : qh + vi * HK;
            const uint32_t s_base = 8192u + (uint32_t) vi * 4096u;
            const uint32_t s_t00 = s_base;
            const uint32_t s_t11 = s_base + 1024u;
            const uint32_t s_m10 = s_base + 2048u;

            simd<float, 32> gv(0.0f), bv(0.0f);
            float gm = 0.0f;
            for (int t = 0; t < CK; ++t) {
                const int64_t tok = tb + t;
                if (tok < T) {
                    gm += gate[tok * HV + vh];
                    bv[t] = beta[tok * HV + vh];
                }
                gv[t] = gm;
            }
            if (partner == 0) {
                const float gl = gv[CK - 1];
                const simd<float, 32> ev = esimd::exp(gv);
                const simd<float, 32> fv = esimd::exp(simd<float, 32>(gl) - gv);
                float* s_dst = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK);
                block_store<float, 32>(s_dst, ev, esimd::properties{esimd::alignment<64>});
                block_store<float, 32>(s_dst + CK, fv, esimd::properties{esimd::alignment<64>});
                block_store<float, 32>(s_dst + size_t{2} * CK, bv, esimd::properties{esimd::alignment<64>});
            }

            sycl::half* tv = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
            sycl::half* tlo_v = tv + (size_t) CK * CK;
            sycl::half* pv = tv + size_t{2} * CK * CK;

            const simd<float, 16> gv0 = gv.template select<16, 1>(0);
            const simd<float, 16> gv1 = gv.template select<16, 1>(16);
            const simd<int, 16> cidx(0, 1);
            const simd<sycl::half, 16> z16(0);

            if (partner == 0) {
                simd<float, 16> t00[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint32_t roff = (uint32_t) r * 128u;
                    const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                    const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                    const simd<float, 16> egt = esimd::exp(simd<float, 16>(gv0[r]) - gv0);
                    simd<float, 16> p_r = egt * qk_r;
                    p_r.merge(simd<float, 16>(0.0f), cidx > r);
                    store_h16(pv + (size_t) r * CK, simd<sycl::half, 16>(p_r));
                    store_h16(pv + (size_t) r * CK + 16, z16);

                    simd<float, 16> a_r = simd<float, 16>(bv[r]) * egt * kk_r;
                    a_r.merge(simd<float, 16>(0.0f), cidx >= r);
                    simd<float, 16> tr(0.0f);
                    tr[r] = 1.0f;
#pragma unroll
                    for (int k = 0; k < r; ++k) tr -= simd<float, 16>(a_r[k]) * t00[k];
                    t00[r] = tr;
                    slm_block_store<float, 16>(s_t00 + (uint32_t) r * 64u, tr);

                    const simd<sycl::half, 16> thi = tr;
                    const simd<sycl::half, 16> tlo = tr - simd<float, 16>(thi);
                    store_h16(tv + (size_t) r * CK, thi);
                    store_h16(tv + (size_t) r * CK + 16, z16);
                    store_h16(tlo_v + (size_t) r * CK, tlo);
                    store_h16(tlo_v + (size_t) r * CK + 16, z16);
                }
            } else {
                simd<float, 16> t11[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int t = 16 + r;
                    const uint32_t roff = (uint32_t) t * 128u + 64u;
                    const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                    const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                    const simd<float, 16> egt = esimd::exp(simd<float, 16>(gv1[r]) - gv1);
                    simd<float, 16> p_r = egt * qk_r;
                    p_r.merge(simd<float, 16>(0.0f), cidx > r);
                    store_h16(pv + (size_t) t * CK + 16, simd<sycl::half, 16>(p_r));

                    simd<float, 16> a_r = simd<float, 16>(bv[t]) * egt * kk_r;
                    a_r.merge(simd<float, 16>(0.0f), cidx >= r);
                    simd<float, 16> tr11(0.0f);
                    tr11[r] = 1.0f;
#pragma unroll
                    for (int k = 0; k < r; ++k) tr11 -= simd<float, 16>(a_r[k]) * t11[k];
                    t11[r] = tr11;
                    slm_block_store<float, 16>(s_t11 + (uint32_t) r * 64u, tr11);

                    const simd<sycl::half, 16> thi1 = tr11;
                    const simd<sycl::half, 16> tlo1 = tr11 - simd<float, 16>(thi1);
                    store_h16(tv + (size_t) t * CK + 16, thi1);
                    store_h16(tlo_v + (size_t) t * CK + 16, tlo1);
                }
            }
            barrier();

            // (2) M10 = A10 * T00 and P[16..31, 0..15] split 8 rows each between partners
            {
                simd<float, 16> t00[16];
#pragma unroll
                for (int k = 0; k < 16; ++k) t00[k] = slm_block_load<float, 16>(s_t00 + (uint32_t) k * 64u);
                const int r0 = partner * 8;
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = r0 + ri;
                    const int t = 16 + r;
                    const uint32_t roff = (uint32_t) t * 128u;
                    const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                    const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                    const simd<float, 16> egt = esimd::exp(simd<float, 16>(gv1[r]) - gv0);
                    store_h16(pv + (size_t) t * CK, simd<sycl::half, 16>(egt * qk_r));

                    const simd<float, 16> a10 = simd<float, 16>(bv[t]) * egt * kk_r;
                    simd<float, 16> mr(0.0f);
#pragma unroll
                    for (int k = 0; k < 16; ++k) mr += simd<float, 16>(a10[k]) * t00[k];
                    slm_block_store<float, 16>(s_m10 + (uint32_t) r * 64u, mr);
                }
            }
            barrier();

            // (3) T10 = -T11 * M10 split interleaved (even/odd rows) with compile-time indices (zero register spill)
            {
                simd<float, 16> m10[16];
#pragma unroll
                for (int k = 0; k < 16; ++k) m10[k] = slm_block_load<float, 16>(s_m10 + (uint32_t) k * 64u);
                if (partner == 0) {
#pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        const int r = ri * 2;
                        const int t = 16 + r;
                        const simd<float, 16> tr11 = slm_block_load<float, 16>(s_t11 + (uint32_t) r * 64u);
                        simd<float, 16> tr10 = -m10[r];
#pragma unroll
                        for (int k = 0; k < ri * 2; ++k) tr10 -= simd<float, 16>(tr11[k]) * m10[k];
                        const simd<sycl::half, 16> thi0 = tr10;
                        const simd<sycl::half, 16> tlo0 = tr10 - simd<float, 16>(thi0);
                        store_h16(tv + (size_t) t * CK, thi0);
                        store_h16(tlo_v + (size_t) t * CK, tlo0);
                    }
                } else {
#pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        const int r = ri * 2 + 1;
                        const int t = 16 + r;
                        const simd<float, 16> tr11 = slm_block_load<float, 16>(s_t11 + (uint32_t) r * 64u);
                        simd<float, 16> tr10 = -m10[r];
#pragma unroll
                        for (int k = 0; k < ri * 2 + 1; ++k) tr10 -= simd<float, 16>(tr11[k]) * m10[k];
                        const simd<sycl::half, 16> thi0 = tr10;
                        const simd<sycl::half, 16> tlo0 = tr10 - simd<float, 16>(thi0);
                        store_h16(tv + (size_t) t * CK, thi0);
                        store_h16(tlo_v + (size_t) t * CK, tlo0);
                    }
                }
            }
        } else if (tid < VPK) {
            const int vh = grouped ? qh * VPK + tid : qh + tid * HK;
            simd<float, 32> gv(0.0f), bv(0.0f);
            float gm = 0.0f;
            for (int t = 0; t < CK; ++t) {
                const int64_t tok = tb + t;
                if (tok < T) {
                    gm += gate[tok * HV + vh];
                    bv[t] = beta[tok * HV + vh];
                }
                gv[t] = gm;
            }
            const float gl = gv[CK - 1];
            const simd<float, 32> ev = esimd::exp(gv);
            const simd<float, 32> fv = esimd::exp(simd<float, 32>(gl) - gv);
            float* s_dst = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK);
            block_store<float, 32>(s_dst, ev, esimd::properties{esimd::alignment<64>});
            block_store<float, 32>(s_dst + CK, fv, esimd::properties{esimd::alignment<64>});
            block_store<float, 32>(s_dst + size_t{2} * CK, bv, esimd::properties{esimd::alignment<64>});

            sycl::half* tv = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
            sycl::half* tlo_v = tv + (size_t) CK * CK;
            sycl::half* pv = tv + size_t{2} * CK * CK;

            const simd<float, 16> gv0 = gv.template select<16, 1>(0);
            const simd<float, 16> gv1 = gv.template select<16, 1>(16);
            const simd<int, 16> cidx(0, 1);
            const simd<sycl::half, 16> z16(0);

            // (1) T00 = (I + A00)^-1 (16x16, fully unrolled -> zero dynamic indexing)
            simd<float, 16> m10[16];
            {
                simd<float, 16> t00[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint32_t roff = (uint32_t) r * 128u;
                    const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                    const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                    const simd<float, 16> egt = esimd::exp(simd<float, 16>(gv0[r]) - gv0);
                    simd<float, 16> p_r = egt * qk_r;
                    p_r.merge(simd<float, 16>(0.0f), cidx > r);
                    store_h16(pv + (size_t) r * CK, simd<sycl::half, 16>(p_r));
                    store_h16(pv + (size_t) r * CK + 16, z16);

                    simd<float, 16> a_r = simd<float, 16>(bv[r]) * egt * kk_r;
                    a_r.merge(simd<float, 16>(0.0f), cidx >= r);
                    simd<float, 16> tr(0.0f);
                    tr[r] = 1.0f;
#pragma unroll
                    for (int k = 0; k < r; ++k) tr -= simd<float, 16>(a_r[k]) * t00[k];
                    t00[r] = tr;

                    const simd<sycl::half, 16> thi = tr;
                    const simd<sycl::half, 16> tlo = tr - simd<float, 16>(thi);
                    store_h16(tv + (size_t) r * CK, thi);
                    store_h16(tv + (size_t) r * CK + 16, z16);
                    store_h16(tlo_v + (size_t) r * CK, tlo);
                    store_h16(tlo_v + (size_t) r * CK + 16, z16);
                }

                // (2) M10 = A10 * T00 and P[16..31, 0..15]
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const int t = 16 + r;
                    const uint32_t roff = (uint32_t) t * 128u;
                    const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                    const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                    const simd<float, 16> egt = esimd::exp(simd<float, 16>(gv1[r]) - gv0);
                    store_h16(pv + (size_t) t * CK, simd<sycl::half, 16>(egt * qk_r));

                    const simd<float, 16> a10 = simd<float, 16>(bv[t]) * egt * kk_r;
                    simd<float, 16> mr(0.0f);
#pragma unroll
                    for (int k = 0; k < 16; ++k) mr += simd<float, 16>(a10[k]) * t00[k];
                    m10[r] = mr;
                }
            }

            // (3) T11 = (I + A11)^-1 and T10 = -T11 * M10 (t00 is dead -> peak <= 32 GRFs)
            simd<float, 16> t11[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int t = 16 + r;
                const uint32_t roff = (uint32_t) t * 128u + 64u;
                const simd<float, 16> kk_r = slm_block_load<float, 16>(O_P_KK + roff);
                const simd<float, 16> qk_r = slm_block_load<float, 16>(O_P_QK + roff);
                const simd<float, 16> egt = esimd::exp(simd<float, 16>(gv1[r]) - gv1);
                simd<float, 16> p_r = egt * qk_r;
                p_r.merge(simd<float, 16>(0.0f), cidx > r);
                store_h16(pv + (size_t) t * CK + 16, simd<sycl::half, 16>(p_r));

                simd<float, 16> a_r = simd<float, 16>(bv[t]) * egt * kk_r;
                a_r.merge(simd<float, 16>(0.0f), cidx >= r);
                simd<float, 16> tr11(0.0f);
                tr11[r] = 1.0f;
#pragma unroll
                for (int k = 0; k < r; ++k) tr11 -= simd<float, 16>(a_r[k]) * t11[k];
                t11[r] = tr11;

                simd<float, 16> tr10 = -m10[r];
#pragma unroll
                for (int k = 0; k < r; ++k) tr10 -= simd<float, 16>(tr11[k]) * m10[k];

                const simd<sycl::half, 16> thi0 = tr10;
                const simd<sycl::half, 16> tlo0 = tr10 - simd<float, 16>(thi0);
                const simd<sycl::half, 16> thi1 = tr11;
                const simd<sycl::half, 16> tlo1 = tr11 - simd<float, 16>(thi1);
                store_h16(tv + (size_t) t * CK, thi0);
                store_h16(tv + (size_t) t * CK + 16, thi1);
                store_h16(tlo_v + (size_t) t * CK, tlo0);
                store_h16(tlo_v + (size_t) t * CK + 16, tlo1);
            }
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------------------
// Scan kernel: split-row 64 x 16 state per hardware thread (st[8] = 64 GRFs in 256-GRF mode,
// zero register spills, 2x thread occupancy: NW = 2 * NC = 16, 8, or 4 threads/WG).
// r_half=0 owns keys 0..63 (S_top) and computes Y, D = T Y; r_half=1 owns keys 64..127 (S_bot)
// and computes O = (e QS + P D)/sqrt(S) (+ optional fused norm); both update S_top/S_bot in parallel.
// ---------------------------------------------------------------------------
template<int HK, int HV, int NWI, bool NORM>
struct GdnChunkScanEsimd {
    static constexpr int TN = 16;
    static constexpr int NC = (S / TN) >> NWI;    // 8, 4, or 2 column tiles per WG
    static constexpr int NW = 2 * NC;             // 16, 8, or 4 threads per WG (2 row halves x NC cols)
    static constexpr int CPW = NC * TN;
    static constexpr int NG = S / CPW;            // 1, 2, or 4 WGs per value head
    static constexpr int C = 2 * HK * S + HV * S;
    static constexpr size_t RS = (size_t) HV * S;
    static constexpr uint32_t O_SX = NORM ? (O_SN + 1024u) : O_SN;
    static constexpr uint32_t SLM_BYTES = O_SX + (uint32_t) NC * 2048u;
    static_assert(!NORM || NWI == 0, "the norm over all columns");

    float* state;
    const float* h;
    const sycl::half* tp;
    const float* sc;
    float* y;
    uint16_t* y16;
    const float* z;
    const uint16_t* z_bf16;
    int64_t z_ld_elems;
    const float* gamma;
    float eps;
    bool silu;
    bool grouped;
    int64_t t0;
    int nch;
    int64_t T;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    SYCL_ESIMD_KERNEL void operator()(sycl::nd_item<1> it) const {
#if STRATA_GDN_ESIMD_BODY
        slm_init<SLM_BYTES>();
        const int tid = (int) it.get_local_id(0);
        const int wg = (int) it.get_group(0);
        const int vh = wg / NG;
        const int cg = wg % NG;
        const int qh = grouped ? vh / (HV / HK) : vh % HK;
        const int col_idx = tid % NC;
        const int r_half = tid / NC;   // 0: keys 0..63, 1: keys 64..127
        const int r8_base = r_half * 8;
        const int kk_base = r_half * 4;
        const int c0 = cg * CPW + col_idx * TN;
        const uint32_t col_off = (uint32_t) col_idx * 2048u;

        // Load 64 x 16 state half-slice into 8 x 8x16 FP32 accumulators (64 GRFs)
        float* scol = state + (size_t) vh * S + (size_t) c0;
        simd<float, 128> st[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int u = 0; u < 8; ++u)
                st[i].template select<16, 1>(u * 16) =
                    block_load<float, 16>(scol + (size_t) ((r8_base + i) * 8 + u) * RS,
                                          esimd::properties{esimd::alignment<64>});
        }

        const float osc = 0.08838834764831844f;   // 1 / sqrt(128)
        [[maybe_unused]] simd<float, 16> g_vec(0.0f);
        if constexpr (NORM) {
            g_vec = block_load<float, 16>(gamma + c0, esimd::properties{esimd::alignment<32>});
        }

        for (int ch = 0; ch < nch; ++ch) {
            const int64_t tb = t0 + (int64_t) ch * CK;
            const int64_t rem = T - tb;
            const int n = rem < (int64_t) CK ? (int) rem : CK;

            // Stage K_hi, Q_hi ([4][8][8x16]), K_hi^T, K_lo^T ([16][2][8x16]) cooperatively across NW threads.
            // Branch-free clamped loads issue all 8 row loads in flight together (no per-row basic-block barriers).
            for (int p = tid; p < 16; p += NW) {
                const int c = p >> 3;
                const int kk = p & 7;
                const int r_base = kk * 16;
                const uint32_t m0 = (uint32_t) (2 * c);
                {
                    simd<float, 16> vq0[8], vq1[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int64_t tok0 = tb + (int64_t) c * 16 + u;
                        const int64_t safe0 = tok0 < T ? tok0 : (T - 1);
                        vq0[u] = block_load<float, 16>(h + safe0 * C + (int64_t) (qh * S + r_base));
                        const int64_t tok1 = tb + (int64_t) c * 16 + 8 + u;
                        const int64_t safe1 = tok1 < T ? tok1 : (T - 1);
                        vq1[u] = block_load<float, 16>(h + safe1 * C + (int64_t) (qh * S + r_base));
                    }
                    simd<sycl::half, 128> qh0, qh1;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const simd_mask<16> m_ok0 = (tb + (int64_t) c * 16 + u < T) ? 1 : 0;
                        const simd_mask<16> m_ok1 = (tb + (int64_t) c * 16 + 8 + u < T) ? 1 : 0;
                        simd<float, 16> z0(0.0f), z1(0.0f);
                        z0.merge(vq0[u], m_ok0);
                        z1.merge(vq1[u], m_ok1);
                        qh0.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z0);
                        qh1.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z1);
                    }
                    slm_block_store<sycl::half, 128>(O_SQ + (m0 * 8u + (uint32_t) kk) * 256u, qh0);
                    slm_block_store<sycl::half, 128>(O_SQ + ((m0 + 1u) * 8u + (uint32_t) kk) * 256u, qh1);
                }
                {
                    simd<float, 16> vk0[8], vk1[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int64_t tok0 = tb + (int64_t) c * 16 + u;
                        const int64_t safe0 = tok0 < T ? tok0 : (T - 1);
                        vk0[u] = block_load<float, 16>(h + safe0 * C + (int64_t) ((HK + qh) * S + r_base));
                        const int64_t tok1 = tb + (int64_t) c * 16 + 8 + u;
                        const int64_t safe1 = tok1 < T ? tok1 : (T - 1);
                        vk1[u] = block_load<float, 16>(h + safe1 * C + (int64_t) ((HK + qh) * S + r_base));
                    }
                    simd<sycl::half, 128> kh0, kh1, kl0, kl1;
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const simd_mask<16> m_ok0 = (tb + (int64_t) c * 16 + u < T) ? 1 : 0;
                        const simd_mask<16> m_ok1 = (tb + (int64_t) c * 16 + 8 + u < T) ? 1 : 0;
                        simd<float, 16> z0(0.0f), z1(0.0f);
                        z0.merge(vk0[u], m_ok0);
                        z1.merge(vk1[u], m_ok1);
                        const simd<sycl::half, 16> hk0 = z0;
                        const simd<sycl::half, 16> hk1 = z1;
                        kh0.template select<16, 1>(u * 16) = hk0;
                        kl0.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z0 - simd<float, 16>(hk0));
                        kh1.template select<16, 1>(u * 16) = hk1;
                        kl1.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z1 - simd<float, 16>(hk1));
                    }
                    slm_block_store<sycl::half, 128>(O_SK + (m0 * 8u + (uint32_t) kk) * 256u, kh0);
                    slm_block_store<sycl::half, 128>(O_SK + ((m0 + 1u) * 8u + (uint32_t) kk) * 256u, kh1);
                    const uint32_t r8_0 = (uint32_t) (2 * kk);
                    simd<sycl::half, 128> kt_top, kt_bot;
                    transpose_16x16_f16(kh0, kh1, kt_top, kt_bot);
                    slm_block_store<sycl::half, 128>(O_SKT + (r8_0 * 2u + (uint32_t) c) * 256u, kt_top);
                    slm_block_store<sycl::half, 128>(O_SKT + ((r8_0 + 1u) * 2u + (uint32_t) c) * 256u, kt_bot);
                    transpose_16x16_f16(kl0, kl1, kt_top, kt_bot);
                    slm_block_store<sycl::half, 128>(O_SKTL + (r8_0 * 2u + (uint32_t) c) * 256u, kt_top);
                    slm_block_store<sycl::half, 128>(O_SKTL + ((r8_0 + 1u) * 2u + (uint32_t) c) * 256u, kt_bot);
                }
            }

            // Stage lower-triangular T_hi, T_lo, P tiles ([4][2][8x16]) — 18 tiles
            const sycl::half* tpc = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
            for (int idx = tid; idx < 18; idx += NW) {
                const int mat = idx / 6;
                const int ti = idx % 6;
                const int m = ti < 4 ? ti : (ti - 2);
                const int c = ti < 4 ? 0 : 1;
                const sycl::half* src_m = tpc + (size_t) mat * (size_t) (CK * CK);
                simd<sycl::half, 128> tile;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                    tile.template select<16, 1>(u * 16) =
                        block_load<sycl::half, 16>(src_m + (size_t) (m * 8 + u) * CK + (size_t) c * 16);
                const uint32_t dst_base = mat == 0 ? O_ST : mat == 1 ? O_STL : O_SP;
                slm_block_store<sycl::half, 128>(dst_base + (uint32_t) (m * 2 + c) * 256u, tile);
            }

            if (tid == 0) {
                const float* s_src = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK);
                slm_block_store<float, 32>(O_SE, block_load<float, 32>(s_src));
                slm_block_store<float, 32>(O_SF, block_load<float, 32>(s_src + CK));
                slm_block_store<float, 32>(O_SB, block_load<float, 32>(s_src + size_t{2} * CK));
            }
            barrier();   // (1) chunk staged in SLM

            simd<float, 32> ev = slm_block_load<float, 32>(O_SE);
            const simd<float, 32> fv = slm_block_load<float, 32>(O_SF);
            const simd<float, 32> bv = slm_block_load<float, 32>(O_SB);

            // (a) Partial X_half = K_half S_half and QS_half = Q_half S_half (4 kk iters per half)
            simd<float, 128> xv[4], qsv[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                xv[m] = 0.0f;
                qsv[m] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int kk = kk_base + k;
                simd<sycl::half, 256> bhi, blo;
                pack_vnni_hi_lo(st[(size_t) k * 2], st[(size_t) k * 2 + 1], bhi, blo);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const simd<sycl::half, 128> ak =
                        slm_block_load<sycl::half, 128>(O_SK + (uint32_t) (m * 8 + kk) * 256u);
                    const simd<sycl::half, 128> aq =
                        slm_block_load<sycl::half, 128>(O_SQ + (uint32_t) (m * 8 + kk) * 256u);
                    xv[m] = dpas_f16(xv[m], bhi, ak);
                    qsv[m] = dpas_f16(qsv[m], bhi, aq);
                    xv[m] = dpas_f16(xv[m], blo, ak);
                }
            }
            if (r_half == 1) {
#pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SX + col_off + (uint32_t) m * 512u, xv[m]);
            }
            barrier();   // (2) O_SK/O_SQ reads done, X_bot visible in O_SX

            const float el = ev[CK - 1];
            simd<float, 128> dv[4];
            if (r_half == 0) {
                // Combine X = X_top + X_bot, publish QS_top into O_SX, compute Y and D = T Y, publish D into O_SD
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    xv[m] += slm_block_load<float, 128>(O_SX + col_off + (uint32_t) m * 512u);
                    slm_block_store<float, 128>(O_SX + col_off + (uint32_t) m * 512u, qsv[m]);
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    simd<float, 16> vrow[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        const int64_t gtok = (tb + tok < T) ? (tb + tok) : (T - 1);
                        vrow[u] = block_load<float, 16>(h + (size_t) gtok * C + (size_t) (2 * HK * S + vh * S + c0),
                                                        esimd::properties{esimd::alignment<64>});
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        simd<float, 16> vv(0.0f);
                        vv.merge(vrow[u], simd_mask<16>(tok < n ? 1 : 0));
                        const simd<float, 16> xr = xv[m].template select<16, 1>(u * 16);
                        xv[m].template select<16, 1>(u * 16) =
                            simd<float, 16>(bv[tok]) * (vv - simd<float, 16>(ev[tok]) * xr);
                    }
                }
                simd<sycl::half, 256> yhi, ylo;
                pack_vnni_hi_lo(xv[0], xv[1], yhi, ylo);
                {
                    simd<sycl::half, 128> a[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        dv[m] = 0.0f;
                        a[m] = slm_block_load<sycl::half, 128>(O_ST + (uint32_t) (m * 2) * 256u);
                    }
#pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], yhi, a[m]);
#pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], ylo, a[m]);
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        a[m] = slm_block_load<sycl::half, 128>(O_STL + (uint32_t) (m * 2) * 256u);
#pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], yhi, a[m]);
                }
                pack_vnni_hi_lo(xv[2], xv[3], yhi, ylo);
                {
                    const simd<sycl::half, 128> a2 = slm_block_load<sycl::half, 128>(O_ST + 5u * 256u);
                    const simd<sycl::half, 128> a3 = slm_block_load<sycl::half, 128>(O_ST + 7u * 256u);
                    dv[2] = dpas_f16(dv[2], yhi, a2);
                    dv[3] = dpas_f16(dv[3], yhi, a3);
                    dv[2] = dpas_f16(dv[2], ylo, a2);
                    dv[3] = dpas_f16(dv[3], ylo, a3);
                    const simd<sycl::half, 128> l2 = slm_block_load<sycl::half, 128>(O_STL + 5u * 256u);
                    const simd<sycl::half, 128> l3 = slm_block_load<sycl::half, 128>(O_STL + 7u * 256u);
                    dv[2] = dpas_f16(dv[2], yhi, l2);
                    dv[3] = dpas_f16(dv[3], yhi, l3);
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SD + col_off + (uint32_t) m * 512u, dv[m]);
            } else {
                // Overlap S_bot decay scaling while r_half == 0 computes D = T Y.
#pragma unroll
                for (int i = 0; i < 8; ++i) st[i] *= el;
            }
            barrier();   // (3) D visible in O_SD, QS_top visible in O_SX

            if (r_half == 1) {
                // Combine QS = QS_top + QS_bot, load D from O_SD, compute O = (e QS + P D) / sqrt(S)
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    qsv[m] += slm_block_load<float, 128>(O_SX + col_off + (uint32_t) m * 512u);
                    dv[m] = slm_block_load<float, 128>(O_SD + col_off + (uint32_t) m * 512u);
                }
                simd<sycl::half, 256> bd;
                pack_vnni_hi(dv[0], dv[1], bd);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                        qsv[m].template select<16, 1>(u * 16) *= simd<float, 16>(ev[m * 8 + u]);
                    const simd<sycl::half, 128> ap0 =
                        slm_block_load<sycl::half, 128>(O_SP + (uint32_t) (m * 2) * 256u);
                    qsv[m] = dpas_f16(qsv[m], bd, ap0);
                }
                pack_vnni_hi(dv[2], dv[3], bd);
#pragma unroll
                for (int m = 2; m < 4; ++m) {
                    const simd<sycl::half, 128> ap1 =
                        slm_block_load<sycl::half, 128>(O_SP + (uint32_t) (m * 2 + 1) * 256u);
                    qsv[m] = dpas_f16(qsv[m], bd, ap1);
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) qsv[m] *= osc;

                if constexpr (NORM) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        slm_block_store<float, 128>(O_SX + col_off + (uint32_t) m * 512u, qsv[m]);
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const simd<float, 16> ov = qsv[m].template select<16, 1>(u * 16);
                            slm_scalar_store<float>(O_SN + (uint32_t) ((m * 8 + u) * NC + col_idx) * 4u,
                                                    reduce<float>(ov * ov, std::plus<>{}));
                        }
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
#pragma unroll
                        for (int u = 0; u < 8; ++u) {
                            const int tok = m * 8 + u;
                            if (tok < n)
                                block_store<float, 16>(y + (size_t) (tb + tok) * RS + (size_t) vh * S + (size_t) c0,
                                                       qsv[m].template select<16, 1>(u * 16));
                        }
                    }
                }
            }

            // (f)-(g) Both halves update S_top / S_bot in parallel: S = e_L S + K^T (f D) (8 rows/thread)
            {
                if (r_half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) st[i] *= el;
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                        dv[m].template select<16, 1>(u * 16) *= simd<float, 16>(fv[m * 8 + u]);
                }
                simd<sycl::half, 256> fdhi, fdlo;
                pack_vnni_hi_lo(dv[0], dv[1], fdhi, fdlo);
#pragma unroll
                for (int ib = 0; ib < 8; ib += 2) {
                    const uint32_t r0 = (uint32_t) (r8_base + ib);
                    const uint32_t r1 = r0 + 1u;
                    const simd<sycl::half, 128> ak0 = slm_block_load<sycl::half, 128>(O_SKT + (r0 * 2u) * 256u);
                    const simd<sycl::half, 128> ak1 = slm_block_load<sycl::half, 128>(O_SKT + (r1 * 2u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, ak1);
                    st[ib] = dpas_f16(st[ib], fdlo, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdlo, ak1);
                    const simd<sycl::half, 128> al0 = slm_block_load<sycl::half, 128>(O_SKTL + (r0 * 2u) * 256u);
                    const simd<sycl::half, 128> al1 = slm_block_load<sycl::half, 128>(O_SKTL + (r1 * 2u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, al0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, al1);
                }
                pack_vnni_hi_lo(dv[2], dv[3], fdhi, fdlo);
#pragma unroll
                for (int ib = 0; ib < 8; ib += 2) {
                    const uint32_t r0 = (uint32_t) (r8_base + ib);
                    const uint32_t r1 = r0 + 1u;
                    const simd<sycl::half, 128> ak0 = slm_block_load<sycl::half, 128>(O_SKT + (r0 * 2u + 1u) * 256u);
                    const simd<sycl::half, 128> ak1 = slm_block_load<sycl::half, 128>(O_SKT + (r1 * 2u + 1u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, ak1);
                    st[ib] = dpas_f16(st[ib], fdlo, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdlo, ak1);
                    const simd<sycl::half, 128> al0 = slm_block_load<sycl::half, 128>(O_SKTL + (r0 * 2u + 1u) * 256u);
                    const simd<sycl::half, 128> al1 = slm_block_load<sycl::half, 128>(O_SKTL + (r1 * 2u + 1u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, al0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, al1);
                }
            }

            barrier();   // (4) O_SN visible and SLM reads done before next chunk stages

            if constexpr (NORM) {
                // Split the fused RMSNorm + z-gate + BF16/FP16 store evenly across r_half == 0 and r_half == 1.
                const int half_n = ((n + 1) >> 1) & ~3;
                const int t_begin = (r_half == 0) ? 0 : half_n;
                const int t_end = (r_half == 0) ? half_n : n;
                const int n4_end = t_begin + ((t_end - t_begin) & ~3);
                for (int tok = t_begin; tok < n4_end; tok += 4) {
                    simd<float, 16> zv[4], ov[4];
                    float rs[4];
                    if (z_bf16 != nullptr) {
                        simd<uint32_t, 8> zp[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const size_t zrow =
                                (size_t) (tb + tok + u) * (size_t) z_ld_elems + (size_t) vh * S + (size_t) c0;
                            zp[u] = block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(z_bf16 + zrow),
                                                            esimd::properties{esimd::alignment<32>});
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            ov[u] = slm_block_load<float, 16>(O_SX + col_off + (uint32_t) (tok + u) * 64u);
                            const simd<float, 8> sn =
                                slm_block_load<float, 8>(O_SN + (uint32_t) ((tok + u) * NC) * 4u);
                            rs[u] = esimd::rsqrt(reduce<float>(sn, std::plus<>{}) * (1.0f / (float) S) + eps);
                            zv[u] = unpack_bf16_u32x8(zp[u]);
                        }
                    } else {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const size_t zrow =
                                (size_t) (tb + tok + u) * (size_t) z_ld_elems + (size_t) vh * S + (size_t) c0;
                            zv[u] = block_load<float, 16>(z + zrow, esimd::properties{esimd::alignment<64>});
                            ov[u] = slm_block_load<float, 16>(O_SX + col_off + (uint32_t) (tok + u) * 64u);
                            const simd<float, 8> sn =
                                slm_block_load<float, 8>(O_SN + (uint32_t) ((tok + u) * NC) * 4u);
                            rs[u] = esimd::rsqrt(reduce<float>(sn, std::plus<>{}) * (1.0f / (float) S) + eps);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const size_t yrow = (size_t) (tb + tok + u) * RS + (size_t) vh * S + (size_t) c0;
                        const simd<float, 16> zg = silu ? (zv[u] * sigm_vec(zv[u])) : sigm_vec(zv[u]);
                        simd<sycl::half, 16> out_h = ov[u] * (simd<float, 16>(rs[u]) * g_vec * zg);
                        block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y16 + yrow),
                                                 out_h.template bit_cast_view<uint32_t>(),
                                                 esimd::properties{esimd::alignment<32>});
                    }
                }
                for (int tok = n4_end; tok < t_end; ++tok) {
                    const simd<float, 8> sn = slm_block_load<float, 8>(O_SN + (uint32_t) (tok * NC) * 4u);
                    const float ss = reduce<float>(sn, std::plus<>{});
                    const float rs = esimd::rsqrt(ss * (1.0f / (float) S) + eps);
                    const size_t zrow = (size_t) (tb + tok) * (size_t) z_ld_elems + (size_t) vh * S + (size_t) c0;
                    const size_t yrow = (size_t) (tb + tok) * RS + (size_t) vh * S + (size_t) c0;
                    const simd<float, 16> zv = load_z16(z, z_bf16, zrow);
                    const simd<float, 16> zg = silu ? (zv * sigm_vec(zv)) : sigm_vec(zv);
                    const simd<float, 16> ov = slm_block_load<float, 16>(O_SX + col_off + (uint32_t) tok * 64u);
                    simd<sycl::half, 16> out_h = ov * (simd<float, 16>(rs) * g_vec * zg);
                    block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y16 + yrow),
                                             out_h.template bit_cast_view<uint32_t>(),
                                             esimd::properties{esimd::alignment<32>});
                }
            }
        }

        // Write final 64 x 16 state half-slice back to global memory
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int u = 0; u < 8; ++u)
                block_store<float, 16>(scol + (size_t) ((r8_base + i) * 8 + u) * RS,
                                       st[i].template select<16, 1>(u * 16), esimd::properties{esimd::alignment<64>});
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------------------
// 4-quarter Scan kernel (NWI=0): 32 x 16 state per hardware thread (st[4] = 32 GRFs, NW = 32 threads/WG).
// On 32-Xe-core GPUs with >= 90 KiB SLM, HV=32 value heads launch 32 WGs x 32 threads = 1,024 HW threads
// (100% occupancy in 256-GRF mode, zero spills), halving per-thread X/QS DPAS, S update, and NORM work while
// overlapping O (r_q=1,2) with S update (r_q=0,3).
// ---------------------------------------------------------------------------
template<int HK, int HV, bool NORM>
struct GdnChunkScan4Esimd {
    static constexpr int TN = 16;
    static constexpr int NC = S / TN;            // 8 column tiles per WG
    static constexpr int NW = 4 * NC;            // 32 threads per WG (4 row quarters x 8 cols)
    static constexpr int C = 2 * HK * S + HV * S;
    static constexpr size_t RS = (size_t) HV * S;
    static constexpr uint32_t O_SX0 = NORM ? (O_SN + 1024u) : O_SN;
    static constexpr uint32_t O_SX1 = O_SX0 + (uint32_t) NC * 2048u;
    static constexpr uint32_t O_SX2 = O_SX1 + (uint32_t) NC * 2048u;
    static constexpr uint32_t SLM_BYTES = O_SX2 + (uint32_t) NC * 2048u;

    float* state;
    const float* h;
    const sycl::half* tp;
    const float* sc;
    float* y;
    uint16_t* y16;
    const float* z;
    const uint16_t* z_bf16;
    int64_t z_ld_elems;
    const float* gamma;
    float eps;
    bool silu;
    bool grouped;
    int64_t t0;
    int nch;
    int64_t T;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }

    SYCL_ESIMD_KERNEL void operator()(sycl::nd_item<1> it) const {
#if STRATA_GDN_ESIMD_BODY
        slm_init<SLM_BYTES>();
        const int tid = (int) it.get_local_id(0);
        const int vh = (int) it.get_group(0);
        const int qh = grouped ? vh / (HV / HK) : vh % HK;
        const int col_idx = tid & 7;
        const int r_q = tid >> 3;   // 0..3 (32 key rows each)
        const int r8_base = r_q * 4;
        const int kk_base = r_q * 2;
        const int c0 = col_idx * TN;
        const uint32_t col_off = (uint32_t) col_idx * 2048u;

        float* scol = state + (size_t) vh * S + (size_t) c0;
        simd<float, 128> st[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int u = 0; u < 8; ++u)
                st[i].template select<16, 1>(u * 16) =
                    block_load<float, 16>(scol + (size_t) ((r8_base + i) * 8 + u) * RS,
                                          esimd::properties{esimd::alignment<64>});
        }

        const float osc = 0.08838834764831844f;   // 1 / sqrt(128)
        [[maybe_unused]] simd<float, 16> g_vec(0.0f);
        if constexpr (NORM) {
            g_vec = block_load<float, 16>(gamma + c0, esimd::properties{esimd::alignment<32>});
        }

        for (int ch = 0; ch < nch; ++ch) {
            const int64_t tb = t0 + (int64_t) ch * CK;
            const int64_t rem = T - tb;
            const int n = rem < (int64_t) CK ? (int) rem : CK;

            // Stage Q_hi + T_hi/T_lo/P + sc (tids 0..15) in parallel with K_hi/K_hi^T/K_lo^T (tids 16..31).
            // Keeping all T/P and sc loads on tids 0..15 balances the 2x transpose_16x16_f16 cost on tids 16..31.
            if (tid < 16) {
                const int c = tid >> 3;
                const int kk = tid & 7;
                const int r_base = kk * 16;
                const uint32_t m0 = (uint32_t) (2 * c);
                simd<float, 16> vq0[8], vq1[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int64_t tok0 = tb + (int64_t) c * 16 + u;
                    const int64_t safe0 = tok0 < T ? tok0 : (T - 1);
                    vq0[u] = block_load<float, 16>(h + safe0 * C + (int64_t) (qh * S + r_base),
                                                   esimd::properties{esimd::alignment<64>});
                    const int64_t tok1 = tb + (int64_t) c * 16 + 8 + u;
                    const int64_t safe1 = tok1 < T ? tok1 : (T - 1);
                    vq1[u] = block_load<float, 16>(h + safe1 * C + (int64_t) (qh * S + r_base),
                                                   esimd::properties{esimd::alignment<64>});
                }
                simd<sycl::half, 128> qh0, qh1;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const simd_mask<16> m_ok0 = (tb + (int64_t) c * 16 + u < T) ? 1 : 0;
                    const simd_mask<16> m_ok1 = (tb + (int64_t) c * 16 + 8 + u < T) ? 1 : 0;
                    simd<float, 16> z0(0.0f), z1(0.0f);
                    z0.merge(vq0[u], m_ok0);
                    z1.merge(vq1[u], m_ok1);
                    qh0.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z0);
                    qh1.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z1);
                }
                slm_block_store<sycl::half, 128>(O_SQ + (m0 * 8u + (uint32_t) kk) * 256u, qh0);
                slm_block_store<sycl::half, 128>(O_SQ + ((m0 + 1u) * 8u + (uint32_t) kk) * 256u, qh1);

                const sycl::half* tpc = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
                auto stage_tp_tile = [&](int idx) SYCL_ESIMD_FUNCTION {
                    const int mat = idx / 6;
                    const int ti = idx % 6;
                    const int m = ti < 4 ? ti : (ti - 2);
                    const int tc = ti < 4 ? 0 : 1;
                    const sycl::half* src_m = tpc + (size_t) mat * (size_t) (CK * CK);
                    simd<sycl::half, 128> tile;
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                        tile.template select<16, 1>(u * 16) =
                            load_h16(src_m + (size_t) (m * 8 + u) * CK + (size_t) tc * 16);
                    const uint32_t dst_base = mat == 0 ? O_ST : mat == 1 ? O_STL : O_SP;
                    slm_block_store<sycl::half, 128>(dst_base + (uint32_t) (m * 2 + tc) * 256u, tile);
                };
                stage_tp_tile(tid);
                if (tid < 2) stage_tp_tile(16 + tid);
                if (tid == 2) {
                    const float* s_src = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK);
                    slm_block_store<float, 32>(O_SE, block_load<float, 32>(s_src, esimd::properties{esimd::alignment<64>}));
                    slm_block_store<float, 32>(O_SF, block_load<float, 32>(s_src + CK, esimd::properties{esimd::alignment<64>}));
                    slm_block_store<float, 32>(
                        O_SB, block_load<float, 32>(s_src + size_t{2} * CK, esimd::properties{esimd::alignment<64>}));
                }
            } else {
                const int p = tid - 16;
                const int c = p >> 3;
                const int kk = p & 7;
                const int r_base = kk * 16;
                const uint32_t m0 = (uint32_t) (2 * c);
                simd<float, 16> vk0[8], vk1[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int64_t tok0 = tb + (int64_t) c * 16 + u;
                    const int64_t safe0 = tok0 < T ? tok0 : (T - 1);
                    vk0[u] = block_load<float, 16>(h + safe0 * C + (int64_t) ((HK + qh) * S + r_base),
                                                   esimd::properties{esimd::alignment<64>});
                    const int64_t tok1 = tb + (int64_t) c * 16 + 8 + u;
                    const int64_t safe1 = tok1 < T ? tok1 : (T - 1);
                    vk1[u] = block_load<float, 16>(h + safe1 * C + (int64_t) ((HK + qh) * S + r_base),
                                                   esimd::properties{esimd::alignment<64>});
                }
                simd<sycl::half, 128> kh0, kh1, kl0, kl1;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const simd_mask<16> m_ok0 = (tb + (int64_t) c * 16 + u < T) ? 1 : 0;
                    const simd_mask<16> m_ok1 = (tb + (int64_t) c * 16 + 8 + u < T) ? 1 : 0;
                    simd<float, 16> z0(0.0f), z1(0.0f);
                    z0.merge(vk0[u], m_ok0);
                    z1.merge(vk1[u], m_ok1);
                    const simd<sycl::half, 16> hk0 = z0;
                    const simd<sycl::half, 16> hk1 = z1;
                    kh0.template select<16, 1>(u * 16) = hk0;
                    kl0.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z0 - simd<float, 16>(hk0));
                    kh1.template select<16, 1>(u * 16) = hk1;
                    kl1.template select<16, 1>(u * 16) = simd<sycl::half, 16>(z1 - simd<float, 16>(hk1));
                }
                slm_block_store<sycl::half, 128>(O_SK + (m0 * 8u + (uint32_t) kk) * 256u, kh0);
                slm_block_store<sycl::half, 128>(O_SK + ((m0 + 1u) * 8u + (uint32_t) kk) * 256u, kh1);
                const uint32_t r8_0 = (uint32_t) (2 * kk);
                simd<sycl::half, 128> kt_top, kt_bot;
                transpose_16x16_f16(kh0, kh1, kt_top, kt_bot);
                slm_block_store<sycl::half, 128>(O_SKT + (r8_0 * 2u + (uint32_t) c) * 256u, kt_top);
                slm_block_store<sycl::half, 128>(O_SKT + ((r8_0 + 1u) * 2u + (uint32_t) c) * 256u, kt_bot);
                transpose_16x16_f16(kl0, kl1, kt_top, kt_bot);
                slm_block_store<sycl::half, 128>(O_SKTL + (r8_0 * 2u + (uint32_t) c) * 256u, kt_top);
                slm_block_store<sycl::half, 128>(O_SKTL + ((r8_0 + 1u) * 2u + (uint32_t) c) * 256u, kt_bot);
            }
            barrier();   // (1) chunk staged in SLM (and previous chunk's NORM reads of O_SX0/O_SN done)

            simd<float, 32> ev = slm_block_load<float, 32>(O_SE);
            const simd<float, 32> fv = slm_block_load<float, 32>(O_SF);
            const simd<float, 32> bv = slm_block_load<float, 32>(O_SB);

            // (a) Quarter-slice X and QS (only 2 kk iters per thread)
            simd<float, 128> xv[4], qsv[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                xv[m] = 0.0f;
                qsv[m] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int kk = kk_base + k;
                simd<sycl::half, 256> bhi, blo;
                pack_vnni_hi_lo(st[(size_t) k * 2], st[(size_t) k * 2 + 1], bhi, blo);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const simd<sycl::half, 128> ak =
                        slm_block_load<sycl::half, 128>(O_SK + (uint32_t) (m * 8 + kk) * 256u);
                    const simd<sycl::half, 128> aq =
                        slm_block_load<sycl::half, 128>(O_SQ + (uint32_t) (m * 8 + kk) * 256u);
                    xv[m] = dpas_f16(xv[m], bhi, ak);
                    qsv[m] = dpas_f16(qsv[m], bhi, aq);
                    xv[m] = dpas_f16(xv[m], blo, ak);
                }
            }
            // Publish X partials so r_q=0 reduces tokens 0..15 and r_q=3 reduces tokens 16..31 in parallel
            // with zero extra SLM (r_q=0 puts its m=2..3 into O_SX2[2..3], r_q=3 puts its m=0..1 into O_SX2[0..1]).
            if (r_q == 0) {
#pragma unroll
                for (int m = 2; m < 4; ++m) slm_block_store<float, 128>(O_SX2 + col_off + (uint32_t) m * 512u, xv[m]);
            } else if (r_q == 1) {
#pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SX0 + col_off + (uint32_t) m * 512u, xv[m]);
            } else if (r_q == 2) {
#pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SX1 + col_off + (uint32_t) m * 512u, xv[m]);
            } else {
#pragma unroll
                for (int m = 0; m < 2; ++m) slm_block_store<float, 128>(O_SX2 + col_off + (uint32_t) m * 512u, xv[m]);
            }
            barrier();   // (2) O_SK/O_SQ reads done -> O_SD free; X partials visible in O_SX0..2

            const float el = ev[CK - 1];
            simd<float, 128> dv[4];
            if (r_q == 0) {
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    xv[m] += slm_block_load<float, 128>(O_SX0 + col_off + (uint32_t) m * 512u) +
                             slm_block_load<float, 128>(O_SX1 + col_off + (uint32_t) m * 512u) +
                             slm_block_load<float, 128>(O_SX2 + col_off + (uint32_t) m * 512u);
                }
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    simd<float, 16> vrow[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        const int64_t gtok = (tb + tok < T) ? (tb + tok) : (T - 1);
                        vrow[u] = block_load<float, 16>(h + (size_t) gtok * C + (size_t) (2 * HK * S + vh * S + c0),
                                                        esimd::properties{esimd::alignment<64>});
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        simd<float, 16> vv(0.0f);
                        vv.merge(vrow[u], simd_mask<16>(tok < n ? 1 : 0));
                        const simd<float, 16> xr = xv[m].template select<16, 1>(u * 16);
                        xv[m].template select<16, 1>(u * 16) =
                            simd<float, 16>(bv[tok]) * (vv - simd<float, 16>(ev[tok]) * xr);
                    }
                }
                simd<sycl::half, 256> yhi, ylo;
                pack_vnni_hi_lo(xv[0], xv[1], yhi, ylo);
                {
                    simd<sycl::half, 128> a[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        dv[m] = 0.0f;
                        a[m] = slm_block_load<sycl::half, 128>(O_ST + (uint32_t) (m * 2) * 256u);
                    }
#pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], yhi, a[m]);
#pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], ylo, a[m]);
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        a[m] = slm_block_load<sycl::half, 128>(O_STL + (uint32_t) (m * 2) * 256u);
#pragma unroll
                    for (int m = 0; m < 4; ++m) dv[m] = dpas_f16(dv[m], yhi, a[m]);
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) slm_block_store<float, 128>(O_SD + col_off + (uint32_t) m * 512u, dv[m]);
            } else if (r_q == 3) {
#pragma unroll
                for (int m = 2; m < 4; ++m) {
                    xv[m] += slm_block_load<float, 128>(O_SX0 + col_off + (uint32_t) m * 512u) +
                             slm_block_load<float, 128>(O_SX1 + col_off + (uint32_t) m * 512u) +
                             slm_block_load<float, 128>(O_SX2 + col_off + (uint32_t) m * 512u);
                }
#pragma unroll
                for (int m = 2; m < 4; ++m) {
                    simd<float, 16> vrow[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        const int64_t gtok = (tb + tok < T) ? (tb + tok) : (T - 1);
                        vrow[u] = block_load<float, 16>(h + (size_t) gtok * C + (size_t) (2 * HK * S + vh * S + c0),
                                                        esimd::properties{esimd::alignment<64>});
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = m * 8 + u;
                        simd<float, 16> vv(0.0f);
                        vv.merge(vrow[u], simd_mask<16>(tok < n ? 1 : 0));
                        const simd<float, 16> xr = xv[m].template select<16, 1>(u * 16);
                        xv[m].template select<16, 1>(u * 16) =
                            simd<float, 16>(bv[tok]) * (vv - simd<float, 16>(ev[tok]) * xr);
                    }
                }
                simd<sycl::half, 256> yhi, ylo;
                pack_vnni_hi_lo(xv[2], xv[3], yhi, ylo);
                {
                    dv[2] = 0.0f;
                    dv[3] = 0.0f;
                    const simd<sycl::half, 128> a2 = slm_block_load<sycl::half, 128>(O_ST + 5u * 256u);
                    const simd<sycl::half, 128> a3 = slm_block_load<sycl::half, 128>(O_ST + 7u * 256u);
                    dv[2] = dpas_f16(dv[2], yhi, a2);
                    dv[3] = dpas_f16(dv[3], yhi, a3);
                    dv[2] = dpas_f16(dv[2], ylo, a2);
                    dv[3] = dpas_f16(dv[3], ylo, a3);
                    const simd<sycl::half, 128> l2 = slm_block_load<sycl::half, 128>(O_STL + 5u * 256u);
                    const simd<sycl::half, 128> l3 = slm_block_load<sycl::half, 128>(O_STL + 7u * 256u);
                    dv[2] = dpas_f16(dv[2], yhi, l2);
                    dv[3] = dpas_f16(dv[3], yhi, l3);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) st[i] *= el;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) st[i] *= el;
            }
            barrier();   // (3) D[0..1] final and D[2..3] left-half in O_SD, O_SX0..2 free

            // Publish QS partials (each quarter keeps its own m = r_q in registers and writes the other 3 tiles)
            // while r_q=3 completes D[2..3] = left-half + right-half in O_SD[2..3].
            simd<float, 128> ov_mine;
            if (r_q == 0) {
                ov_mine = qsv[0];
                slm_block_store<float, 128>(O_SX0 + col_off + 1u * 512u, qsv[1]);
                slm_block_store<float, 128>(O_SX0 + col_off + 2u * 512u, qsv[2]);
                slm_block_store<float, 128>(O_SX0 + col_off + 3u * 512u, qsv[3]);
#pragma unroll
                for (int i = 0; i < 4; ++i) st[i] *= el;
            } else if (r_q == 1) {
                ov_mine = qsv[1];
                slm_block_store<float, 128>(O_SX0 + col_off + 0u * 512u, qsv[0]);
                slm_block_store<float, 128>(O_SX1 + col_off + 2u * 512u, qsv[2]);
                slm_block_store<float, 128>(O_SX1 + col_off + 3u * 512u, qsv[3]);
            } else if (r_q == 2) {
                ov_mine = qsv[2];
                slm_block_store<float, 128>(O_SX1 + col_off + 0u * 512u, qsv[0]);
                slm_block_store<float, 128>(O_SX1 + col_off + 1u * 512u, qsv[1]);
                slm_block_store<float, 128>(O_SX2 + col_off + 3u * 512u, qsv[3]);
            } else {
                ov_mine = qsv[3];
                slm_block_store<float, 128>(O_SX2 + col_off + 0u * 512u, qsv[0]);
                slm_block_store<float, 128>(O_SX2 + col_off + 1u * 512u, qsv[1]);
                slm_block_store<float, 128>(O_SX2 + col_off + 2u * 512u, qsv[2]);
                dv[2] += slm_block_load<float, 128>(O_SD + col_off + 2u * 512u);
                dv[3] += slm_block_load<float, 128>(O_SD + col_off + 3u * 512u);
                slm_block_store<float, 128>(O_SD + col_off + 2u * 512u, dv[2]);
                slm_block_store<float, 128>(O_SD + col_off + 3u * 512u, dv[3]);
            }
            barrier();   // (4) QS partials visible in O_SX0..2 and full D[0..3] visible in O_SD

            // All 4 quarters compute their own 8-token output strip O[r_q] in parallel and keep ov_mine in registers
            // across the state update (eliminating 32 KiB/chunk of O_SX0 SLM traffic in NORM).
            {
                const uint32_t m_off = (uint32_t) r_q * 512u;
                ov_mine += slm_block_load<float, 128>(O_SX0 + col_off + m_off) +
                           slm_block_load<float, 128>(O_SX1 + col_off + m_off) +
                           slm_block_load<float, 128>(O_SX2 + col_off + m_off);
                if (r_q == 0) {
                    dv[2] = slm_block_load<float, 128>(O_SD + col_off + 2u * 512u);
                    dv[3] = slm_block_load<float, 128>(O_SD + col_off + 3u * 512u);
                } else if (r_q == 3) {
                    dv[0] = slm_block_load<float, 128>(O_SD + col_off + 0u * 512u);
                    dv[1] = slm_block_load<float, 128>(O_SD + col_off + 1u * 512u);
                } else {
#pragma unroll
                    for (int m = 0; m < 4; ++m)
                        dv[m] = slm_block_load<float, 128>(O_SD + col_off + (uint32_t) m * 512u);
                }

                simd<float, 8> ev_mine;
                if (r_q == 0) ev_mine = ev.template select<8, 1>(0);
                else if (r_q == 1) ev_mine = ev.template select<8, 1>(8);
                else if (r_q == 2) ev_mine = ev.template select<8, 1>(16);
                else ev_mine = ev.template select<8, 1>(24);
#pragma unroll
                for (int u = 0; u < 8; ++u) ov_mine.template select<16, 1>(u * 16) *= simd<float, 16>(ev_mine[u]);

                simd<sycl::half, 256> bd;
                pack_vnni_hi(dv[0], dv[1], bd);
                const simd<sycl::half, 128> ap0 =
                    slm_block_load<sycl::half, 128>(O_SP + (uint32_t) (r_q * 2) * 256u);
                ov_mine = dpas_f16(ov_mine, bd, ap0);
                if (r_q >= 2) {
                    pack_vnni_hi(dv[2], dv[3], bd);
                    const simd<sycl::half, 128> ap1 =
                        slm_block_load<sycl::half, 128>(O_SP + (uint32_t) (r_q * 2 + 1) * 256u);
                    ov_mine = dpas_f16(ov_mine, bd, ap1);
                }
                ov_mine *= osc;

                const int t_begin = r_q * 8;
                if constexpr (NORM) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const simd<float, 16> ov = ov_mine.template select<16, 1>(u * 16);
                        slm_scalar_store<float>(O_SN + (uint32_t) ((t_begin + u) * NC + col_idx) * 4u,
                                                reduce<float>(ov * ov, std::plus<>{}));
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = t_begin + u;
                        if (tok < n)
                            block_store<float, 16>(y + (size_t) (tb + tok) * RS + (size_t) vh * S + (size_t) c0,
                                                   ov_mine.template select<16, 1>(u * 16),
                                                   esimd::properties{esimd::alignment<64>});
                    }
                }
            }

            // (f)-(g) All 4 quarters update 4 state rows each in parallel: S = e_L S + K^T (f D)
            {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
#pragma unroll
                    for (int u = 0; u < 8; ++u)
                        dv[m].template select<16, 1>(u * 16) *= simd<float, 16>(fv[m * 8 + u]);
                }
                simd<sycl::half, 256> fdhi, fdlo;
                pack_vnni_hi_lo(dv[0], dv[1], fdhi, fdlo);
#pragma unroll
                for (int ib = 0; ib < 4; ib += 2) {
                    const uint32_t r0 = (uint32_t) (r8_base + ib);
                    const uint32_t r1 = r0 + 1u;
                    const simd<sycl::half, 128> ak0 = slm_block_load<sycl::half, 128>(O_SKT + (r0 * 2u) * 256u);
                    const simd<sycl::half, 128> ak1 = slm_block_load<sycl::half, 128>(O_SKT + (r1 * 2u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, ak1);
                    st[ib] = dpas_f16(st[ib], fdlo, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdlo, ak1);
                    const simd<sycl::half, 128> al0 = slm_block_load<sycl::half, 128>(O_SKTL + (r0 * 2u) * 256u);
                    const simd<sycl::half, 128> al1 = slm_block_load<sycl::half, 128>(O_SKTL + (r1 * 2u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, al0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, al1);
                }
                pack_vnni_hi_lo(dv[2], dv[3], fdhi, fdlo);
#pragma unroll
                for (int ib = 0; ib < 4; ib += 2) {
                    const uint32_t r0 = (uint32_t) (r8_base + ib);
                    const uint32_t r1 = r0 + 1u;
                    const simd<sycl::half, 128> ak0 = slm_block_load<sycl::half, 128>(O_SKT + (r0 * 2u + 1u) * 256u);
                    const simd<sycl::half, 128> ak1 = slm_block_load<sycl::half, 128>(O_SKT + (r1 * 2u + 1u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, ak1);
                    st[ib] = dpas_f16(st[ib], fdlo, ak0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdlo, ak1);
                    const simd<sycl::half, 128> al0 = slm_block_load<sycl::half, 128>(O_SKTL + (r0 * 2u + 1u) * 256u);
                    const simd<sycl::half, 128> al1 = slm_block_load<sycl::half, 128>(O_SKTL + (r1 * 2u + 1u) * 256u);
                    st[ib] = dpas_f16(st[ib], fdhi, al0);
                    st[ib + 1] = dpas_f16(st[ib + 1], fdhi, al1);
                }
            }

            barrier();   // (5) O_SN visible and SLM reads done before next chunk stages

            if constexpr (NORM) {
                const int t_begin = r_q * 8;
                if (t_begin + 8 <= n) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int tok = t_begin + half * 4;
                        simd<float, 16> zv[4];
                        float rs[4];
                        if (z_bf16 != nullptr) {
                            simd<uint32_t, 8> zp[4];
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const size_t zrow =
                                    (size_t) (tb + tok + u) * (size_t) z_ld_elems + (size_t) vh * S + (size_t) c0;
                                zp[u] = block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(z_bf16 + zrow),
                                                                esimd::properties{esimd::alignment<32>});
                            }
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const simd<float, 8> sn =
                                    slm_block_load<float, 8>(O_SN + (uint32_t) ((tok + u) * NC) * 4u);
                                rs[u] = esimd::rsqrt(reduce<float>(sn, std::plus<>{}) * (1.0f / (float) S) + eps);
                                zv[u] = unpack_bf16_u32x8(zp[u]);
                            }
                        } else {
#pragma unroll
                            for (int u = 0; u < 4; ++u) {
                                const size_t zrow =
                                    (size_t) (tb + tok + u) * (size_t) z_ld_elems + (size_t) vh * S + (size_t) c0;
                                zv[u] = block_load<float, 16>(z + zrow, esimd::properties{esimd::alignment<64>});
                                const simd<float, 8> sn =
                                    slm_block_load<float, 8>(O_SN + (uint32_t) ((tok + u) * NC) * 4u);
                                rs[u] = esimd::rsqrt(reduce<float>(sn, std::plus<>{}) * (1.0f / (float) S) + eps);
                            }
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const size_t yrow = (size_t) (tb + tok + u) * RS + (size_t) vh * S + (size_t) c0;
                            const simd<float, 16> zg = silu ? (zv[u] * sigm_vec(zv[u])) : sigm_vec(zv[u]);
                            const simd<float, 16> ov = ov_mine.template select<16, 1>((half * 4 + u) * 16);
                            simd<sycl::half, 16> out_h = ov * (simd<float, 16>(rs[u]) * g_vec * zg);
                            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y16 + yrow),
                                                     out_h.template bit_cast_view<uint32_t>(),
                                                     esimd::properties{esimd::alignment<32>});
                        }
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int tok = t_begin + u;
                        if (tok < n) {
                            const simd<float, 8> sn = slm_block_load<float, 8>(O_SN + (uint32_t) (tok * NC) * 4u);
                            const float ss = reduce<float>(sn, std::plus<>{});
                            const float rs = esimd::rsqrt(ss * (1.0f / (float) S) + eps);
                            const size_t zrow = (size_t) (tb + tok) * (size_t) z_ld_elems + (size_t) vh * S + (size_t) c0;
                            const size_t yrow = (size_t) (tb + tok) * RS + (size_t) vh * S + (size_t) c0;
                            const simd<float, 16> zv = load_z16(z, z_bf16, zrow);
                            const simd<float, 16> zg = silu ? (zv * sigm_vec(zv)) : sigm_vec(zv);
                            const simd<float, 16> ov = ov_mine.template select<16, 1>(u * 16);
                            simd<sycl::half, 16> out_h = ov * (simd<float, 16>(rs) * g_vec * zg);
                            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y16 + yrow),
                                                     out_h.template bit_cast_view<uint32_t>(),
                                                     esimd::properties{esimd::alignment<32>});
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int u = 0; u < 8; ++u)
                block_store<float, 16>(scol + (size_t) ((r8_base + i) * 8 + u) * RS,
                                       st[i].template select<16, 1>(u * 16), esimd::properties{esimd::alignment<64>});
        }
#else
        (void) it;
#endif
    }
};

template<typename K>
bool esimd_kernel_builds(sycl::queue& q, const char* label) {
    const sycl::device d = q.get_device();
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<K>()});
        return true;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the chunked DeltaNet ESIMD %s does not build on this GPU (%s)\n", label,
                     e.what());
        return false;
    }
}

template<int HK, int HV>
bool scan4_esimd_ok(sycl::queue& q, bool norm) {
    const sycl::device d = q.get_device();
    const size_t slm = d.get_info<sycl::info::device::local_mem_size>();
    if (norm) {
        return slm >= GdnChunkScan4Esimd<HK, HV, true>::SLM_BYTES &&
               esimd_kernel_builds<GdnChunkScan4Esimd<HK, HV, true>>(q, "scan4+norm");
    }
    return slm >= GdnChunkScan4Esimd<HK, HV, false>::SLM_BYTES &&
           esimd_kernel_builds<GdnChunkScan4Esimd<HK, HV, false>>(q, "scan4");
}

template<int HK, int HV>
void fit_esimd(sycl::queue& q, std::vector<int>& forms, bool& norm) {
    const sycl::device d = q.get_device();
    const size_t slm = d.get_info<sycl::info::device::local_mem_size>();
    if (slm < SLM_MIN_BYTES) return;
    if (!esimd_kernel_builds<GdnChunkPrepEsimd<HK, HV>>(q, "prep")) return;
    if (slm >= GdnChunkScanEsimd<HK, HV, 0, false>::SLM_BYTES &&
        esimd_kernel_builds<GdnChunkScanEsimd<HK, HV, 0, false>>(q, "scan form 0")) {
        forms.push_back(0);
        norm = slm >= GdnChunkScanEsimd<HK, HV, 0, true>::SLM_BYTES &&
               esimd_kernel_builds<GdnChunkScanEsimd<HK, HV, 0, true>>(q, "scan+norm form 0");
    }
    if (slm >= GdnChunkScanEsimd<HK, HV, 1, false>::SLM_BYTES &&
        esimd_kernel_builds<GdnChunkScanEsimd<HK, HV, 1, false>>(q, "scan form 1"))
        forms.push_back(1);
    if (slm >= GdnChunkScanEsimd<HK, HV, 2, false>::SLM_BYTES &&
        esimd_kernel_builds<GdnChunkScanEsimd<HK, HV, 2, false>>(q, "scan form 2"))
        forms.push_back(2);
}

template<int HK, int HV, int NWI, bool NORM>
void launch_scan_esimd(sycl::queue& q, sycl::half* tp, float* sc, float* state, const float* h, float* y,
                       const GdnChunkNorm* nm, int64_t t0, int nch, int64_t T, bool grouped) {
    using K = GdnChunkScanEsimd<HK, HV, NWI, NORM>;
    const int64_t z_ld = (nm != nullptr && nm->z_ld_elems > 0) ? nm->z_ld_elems : (int64_t) HV * S;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(
            sycl::nd_range<1>((size_t) HV * K::NG * K::NW, K::NW),
            K{state, h, tp, sc, y, nm ? nm->y16 : nullptr, nm ? nm->z : nullptr, nm ? nm->z_bf16 : nullptr, z_ld,
              nm ? nm->gamma : nullptr, nm ? nm->eps : 0.0f, nm ? nm->silu : false, grouped, t0, nch, T});
    });
}

template<int HK, int HV, bool NORM>
void launch_scan4_esimd(sycl::queue& q, sycl::half* tp, float* sc, float* state, const float* h, float* y,
                        const GdnChunkNorm* nm, int64_t t0, int nch, int64_t T, bool grouped) {
    using K = GdnChunkScan4Esimd<HK, HV, NORM>;
    const int64_t z_ld = (nm != nullptr && nm->z_ld_elems > 0) ? nm->z_ld_elems : (int64_t) HV * S;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(
            sycl::nd_range<1>((size_t) HV * K::NW, K::NW),
            K{state, h, tp, sc, y, nm ? nm->y16 : nullptr, nm ? nm->z : nullptr, nm ? nm->z_bf16 : nullptr, z_ld,
              nm ? nm->gamma : nullptr, nm ? nm->eps : 0.0f, nm ? nm->silu : false, grouped, t0, nch, T});
    });
}

template<int HK, int HV>
bool run_esimd(sycl::queue& q, int form, bool norm_fits, sycl::half* tp, float* sc, int nb, float* state,
               const float* h, const float* gate, const float* beta, float* y, const GdnChunkNorm* nm, int64_t T) {
    using Pr = GdnChunkPrepEsimd<HK, HV>;
    const bool fused = nm != nullptr && form == 0 && norm_fits;
    const bool use_scan4 = (form == 0) && scan4_esimd_ok<HK, HV>(q, fused);
    const bool grouped = kernels::gdn_grouped_heads();
    const int64_t span = (int64_t) nb * CK;
    for (int64_t t0 = 0; t0 < T; t0 += span) {
        const int nch = (int) ((std::min<int64_t>(span, T - t0) + CK - 1) / CK);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>((size_t) nch * HK * Pr::NW, Pr::NW),
                            Pr{h, gate, beta, tp, sc, t0, T, grouped});
        });
        if (fused) {
            if (use_scan4) launch_scan4_esimd<HK, HV, true>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
            else launch_scan_esimd<HK, HV, 0, true>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        } else if (form == 0) {
            if (use_scan4) launch_scan4_esimd<HK, HV, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
            else launch_scan_esimd<HK, HV, 0, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        } else if (form == 1) launch_scan_esimd<HK, HV, 1, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else launch_scan_esimd<HK, HV, 2, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
    }
    return fused;
}

}  // namespace

bool gdn_chunk_esimd_available(const sycl::device& d) {
    return gdn_chunk_tc_enabled() && kernels::has_form(d, kernels::MatrixForm::xmx_f16) &&
           d.get_info<sycl::info::device::local_mem_size>() >= SLM_MIN_BYTES;
}

void gdn_chunk_esimd_fit(sycl::queue& q, int64_t h_k, int64_t h_v, std::vector<int>& forms, bool& norm) {
    if (h_k == 16 && h_v == 48) fit_esimd<16, 48>(q, forms, norm);
    else if (h_k == 16 && h_v == 32) fit_esimd<16, 32>(q, forms, norm);
    else if (h_k == 16 && h_v == 16) fit_esimd<16, 16>(q, forms, norm);
}

bool gdn_chunk_esimd_run(sycl::queue& q, int form, bool norm_fits, int64_t h_k, int64_t h_v, sycl::half* tp, float* sc,
                         int nb, float* state, const float* h, const float* gate, const float* beta, float* y,
                         const GdnChunkNorm* nm, int64_t T) {
    if (h_k == 16 && h_v == 48)
        return run_esimd<16, 48>(q, form, norm_fits, tp, sc, nb, state, h, gate, beta, y, nm, T);
    if (h_k == 16 && h_v == 32)
        return run_esimd<16, 32>(q, form, norm_fits, tp, sc, nb, state, h, gate, beta, y, nm, T);
    return run_esimd<16, 16>(q, form, norm_fits, tp, sc, nb, state, h, gate, beta, y, nm, T);
}

}  // namespace strata::prefill
