// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qsa_prompt_attn_esimd.cpp - the QSA prompt attention on Xe2's int8 DPAS (ESIMD), INT8 K and V:
// upstream's engine/sycl/src/kernels/cuda/qsa_prompt_attn_esimd.dp.cpp (Battlemage's default there), its kernel as it
// is; flash_attn.cpp's selection form (sel::batch) calls it before its XMX FP16 kernel.
//
//  * One work-group of NTH = 4 hardware threads per (query, KV head).  Thread t owns the output dims [64 t, 64 t + 64),
//    which is also V's scale group t, and computes Q.K for 32 of every 128 selected cells (a "super-step").
//  * Q.K: A = 8 cells x 32 dims of K's int8 codes (a row of K is contiguous, so A is eight 32-byte slices), B = the
//    32 dims x 16 heads of Q (12 real heads, 4 zero lanes), D = 8 cells x 16 heads.  Q is quantized per head to QL
//    int8 levels (x ~ sq (o0 + o1 / 254 + o2 / 254^2)); K's per-64-dim scale is applied per cell row to each 64-dim
//    group's int32 sum.  The scores of the thread's 32 cells go to local memory; one barrier later every thread has
//    all 128.
//  * Softmax: every thread reads the 128 score rows (lane = head), takes the running max, rescales its output
//    accumulators and forms p = exp2(s - m).
//  * P.V: A = P (8 heads x 32 cells, PL int8 levels of p * v_scale[cell][group t], scaled to 127 by the step's largest
//    for each head), B = the thread's 64 dims of 32 V rows packed four cells to a dword (a 4x4 byte transpose), D = 8
//    heads x 16 dims into float accumulators held in registers (12 heads in two 8-row tiles x 4 dim tiles).
//  * Not bitwise the FP32 kernel: Q and P are QL / PL-level int8 numbers (three here by default, upstream two), the
//    sums are exact int32, the scales and the softmax are FP32.  qsa_prompt_attn_parity bounds the difference against
//    FP64.
// The other GPUs' device compiles take an empty body (their compilers have no ESIMD; AMD's cannot even read the
// headers), and the run-time check (int8_dpas16) never launches it there.
#include "qsa_prompt_attn_esimd.hpp"

#include "device_caps.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define STRATA_ESIMD_BODY 0
#if defined(__AMDGCN__)
#define SYCL_ESIMD_KERNEL __attribute__((sycl_explicit_simd))
#define SYCL_ESIMD_FUNCTION __attribute__((sycl_explicit_simd))
#else
#include <sycl/ext/intel/esimd.hpp>
#endif
#else
#define STRATA_ESIMD_BODY 1
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kernels::xe {
namespace {
#if STRATA_ESIMD_BODY
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace esimd_exp = sycl::ext::intel::experimental::esimd;
#endif

[[maybe_unused]] constexpr int HD = 256, G = 12, NTH = 4, SS = 128;
#if STRATA_ESIMD_BODY
constexpr uint32_t QT_OFF = 0;            // Q^T B tiles: [8 K steps][LV levels][128 dwords]

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas8(const simd<int, 128>& acc, const simd<int, 128>& b,
                                                                   const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas8_s8_u8(const simd<int, 128>& acc,
                                                                       const simd<int, 128>& b_s8,
                                                                       const simd<int, 64>& a_u8) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8>(acc, b_s8,
                                                                                                         a_u8);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas8_u8_s8(const simd<int, 128>& acc,
                                                                       const simd<int, 128>& b_u8,
                                                                       const simd<int, 64>& a_s8) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::u8, xmx::dpas_argument_type::s8>(acc, b_u8,
                                                                                                         a_s8);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas_s8_s4_attn(const simd<int, 128>& acc,
                                                                           const simd<int, 128>& b_s8,
                                                                           const simd<int, 32>& a_s4) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s4>(acc, b_s8,
                                                                                                         a_s4);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas_s4_u8_attn(const simd<int, 128>& acc,
                                                                           const simd<int, 64>& b_s4,
                                                                           const simd<int, 64>& a_u8) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8>(acc, b_s4,
                                                                                                         a_u8);
}

// row index of 32 selected cells (selection positions c_first ...), as the page table maps them; positions past n take `fallback`
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 32> cell_rows(const int32_t* idsb, const int32_t* pt, int c_first, int n, int kvh, int nkv,
                                                   int pshift, int pmask, int fallback) {
    simd<uint32_t, 32> lane(0, 1);
    simd<int, 32> pos = simd<int, 32>(c_first) + simd<int, 32>(lane);
    simd_mask<32> ok = pos < n;
    simd<int, 32> cell = gather<int, 32>(idsb, lane * 4u, ok, simd<int, 32>(0));
    simd<uint32_t, 32> poff = simd<uint32_t, 32>(cell >> pshift) * 4u;
    simd<int, 32> page = gather<int, 32>(pt, poff, ok, simd<int, 32>(0));
    simd<int, 32> rows = ((page * nkv + kvh) << pshift) + (cell & pmask);
    rows.merge(simd<int, 32>(fallback), !ok);
    return rows;
}

template <int LV>
SYCL_ESIMD_FUNCTION constexpr float level_coef(int l) { return LV == 2 ? (l == 0 ? 254.0f : 1.0f) : (l == 0 ? 64516.0f : (l == 1 ? 254.0f : 1.0f)); }

// x in [-127, 127] as LV int8 levels: x ~ o[0] + o[1] / 254 + o[2] / 254^2
template <int N, int LV>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void split_lv(const simd<float, N>& x, simd<int8_t, N>* o) {
    simd<float, N> r = x;
#pragma unroll
    for (int l = 0; l < LV; ++l) {
        simd<float, N> f = rnde<float>(r);   // |r| <= 127 at every level, so the rounded value fits an int8
        o[l] = f;
        r = (r - f) * 254.0f;
    }
}

constexpr unsigned SURF_H = (1u << 24) - 1u;   // 2D block loads: the surface height - 1 (no clamping)

// four consecutive pool rows starting at element i of a row-index vector
template <int N>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline bool contig4(const simd<int, N>& r, int i) {
    const int r0 = r[i];
    return r[i + 1] == r0 + 1 && r[i + 2] == r0 + 2 && r[i + 3] == r0 + 3;
}

struct Args {
    const float* q;
    const int8_t* kq;
    const uint16_t* ks;
    const int8_t* vq;
    const uint16_t* vs;
    const uint8_t* ki4;
    const uint8_t* vi4;
    const int32_t* pt;
    const int32_t* ids;
    const int32_t* steps;
    float* attn;
    int nkv, cap, pshift, pmask;
    float scale_log2;
    int dbg;
    const uint8_t* masks;   // the union kernel's (EsimdUnionAttn): ids, masks [group][cap] and ucnt [group]
    const int32_t* ucnt;
    int nq;
    const void* q_gate = nullptr;   // optional QSA output gate [nq, nkv*GH, 2, 256] (FP32 or BF16)
    uint16_t* out_f16 = nullptr;    // optional gated FP16 output [nq, nkv*GH*256]
    int8_t* out_xq = nullptr;       // optional gated (+FWHT128) INT8 output [nq, nkv*GH*256]
    float* out_xs = nullptr;        // optional group-128 scales [nq, nkv*GH*2]
    int epi_flags = 0;              // bit 0: gate_bf16, bit 1: rot128, bit 2: i4r_inv, bit 3: rot256, bit 4: zero_empty
    const uint16_t* kh = nullptr;   // optional FP16 K pool [rows][256]
    const uint16_t* vh = nullptr;   // optional FP16 V pool [rows][256]
    const float* xform_smooth_inv = nullptr;
    const uint8_t* xform_sign = nullptr;
    float act_scale = 1.0f;
};

// Exact in-register Sylvester FWHT128 (len = 1, 2, 4, 8, 16, 32, 64 order; bitwise equal to hadamard_sub_group_block).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void fwht128_inplace(simd<float, 128>& v) {
    {
        simd<float, 64> a = v.template select<64, 2>(0);
        simd<float, 64> b = v.template select<64, 2>(1);
        v.template select<64, 2>(0) = a + b;
        v.template select<64, 2>(1) = a - b;
    }
    {
        simd<float, 32> a0 = v.template select<32, 4>(0), b0 = v.template select<32, 4>(2);
        simd<float, 32> a1 = v.template select<32, 4>(1), b1 = v.template select<32, 4>(3);
        v.template select<32, 4>(0) = a0 + b0;
        v.template select<32, 4>(2) = a0 - b0;
        v.template select<32, 4>(1) = a1 + b1;
        v.template select<32, 4>(3) = a1 - b1;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        simd<float, 16> a = v.template select<16, 8>(c);
        simd<float, 16> b = v.template select<16, 8>(c + 4);
        v.template select<16, 8>(c) = a + b;
        v.template select<16, 8>(c + 4) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        simd<float, 8> a = v.template select<8, 1>(g * 16);
        simd<float, 8> b = v.template select<8, 1>(g * 16 + 8);
        v.template select<8, 1>(g * 16) = a + b;
        v.template select<8, 1>(g * 16 + 8) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        simd<float, 16> a = v.template select<16, 1>(g * 32);
        simd<float, 16> b = v.template select<16, 1>(g * 32 + 16);
        v.template select<16, 1>(g * 32) = a + b;
        v.template select<16, 1>(g * 32 + 16) = a - b;
    }
    {
        simd<float, 32> a0 = v.template select<32, 1>(0), b0 = v.template select<32, 1>(32);
        simd<float, 32> a1 = v.template select<32, 1>(64), b1 = v.template select<32, 1>(96);
        v.template select<32, 1>(0) = a0 + b0;
        v.template select<32, 1>(32) = a0 - b0;
        v.template select<32, 1>(64) = a1 + b1;
        v.template select<32, 1>(96) = a1 - b1;
    }
    {
        simd<float, 64> a = v.template select<64, 1>(0);
        simd<float, 64> b = v.template select<64, 1>(64);
        v.template select<64, 1>(0) = a + b;
        v.template select<64, 1>(64) = a - b;
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint32_t, 128> i4r_sign_xor128(int half) {
    const uint32_t w0 = (half == 0) ? kI4rSigns[0] : kI4rSigns[4];
    const uint32_t w1 = (half == 0) ? kI4rSigns[1] : kI4rSigns[5];
    const uint32_t w2 = (half == 0) ? kI4rSigns[2] : kI4rSigns[6];
    const uint32_t w3 = (half == 0) ? kI4rSigns[3] : kI4rSigns[7];
    const simd<uint32_t, 32> bit_pos(0u, 1u);
    simd<uint32_t, 128> mask;
    mask.template select<32, 1>(0) = ((simd<uint32_t, 32>(w0) >> bit_pos) & 1u) << 31u;
    mask.template select<32, 1>(32) = ((simd<uint32_t, 32>(w1) >> bit_pos) & 1u) << 31u;
    mask.template select<32, 1>(64) = ((simd<uint32_t, 32>(w2) >> bit_pos) & 1u) << 31u;
    mask.template select<32, 1>(96) = ((simd<uint32_t, 32>(w3) >> bit_pos) & 1u) << 31u;
    return mask;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 64> load_qsa_gate64(const void* q_gate, size_t head_idx, int t,
                                                                            bool gate_bf16) {
    const size_t off = head_idx * 512u + 256u + static_cast<size_t>(t) * 64u;
    if (gate_bf16) {
        const auto* gp = static_cast<const uint16_t*>(q_gate) + off;
        simd<uint32_t, 32> raw = block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(gp), properties{alignment<16>});
        simd<uint16_t, 64> g16 = raw.template bit_cast_view<uint16_t>();
        simd<uint32_t, 64> g32 = simd<uint32_t, 64>(g16) << 16u;
        return g32.template bit_cast_view<float>();
    }
    const auto* gp = static_cast<const float*>(q_gate) + off;
    return block_load<float, 64>(gp, properties{alignment<16>});
}

// Unpack 64 elements from pre-loaded low-nibble bytes `lb` (32 B) and (for BITS==6) high-2-bit bytes `hb` (16 B)
// into signed odd int8 codes q = 2 * c + 1 (exact in [-15..15] / [-63..63]; pair with row scale 0.5 * f16_scale).
template <int BITS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int8_t, 64> unpack_i4r_64_buf(const simd<uint8_t, 32>& lb_in,
                                                                               const simd<uint8_t, 16>& hb) {
    static_assert(BITS == 4 || BITS == 6);
    if constexpr (BITS == 4) {
        simd<uint8_t, 32> u0 = lb_in & (uint8_t) 15u;
        simd<uint8_t, 32> u1 = lb_in >> (uint8_t) 4u;
        simd<int8_t, 64> out;
        out.template select<32, 2>(0) = simd<int8_t, 32>((u0 ^ (uint8_t) 8u) << (uint8_t) 1u) - (int8_t) 15;
        out.template select<32, 2>(1) = simd<int8_t, 32>((u1 ^ (uint8_t) 8u) << (uint8_t) 1u) - (int8_t) 15;
        return out;
    } else {
        simd<uint8_t, 32> lb = lb_in;
        auto lb32 = lb.template bit_cast_view<uint32_t>();
        simd<uint32_t, 4> lo32 = lb32.template select<4, 2>(0);
        simd<uint32_t, 4> hi32 = lb32.template select<4, 2>(1);
        simd<uint8_t, 16> lb_lo = lo32.template bit_cast_view<uint8_t>();
        simd<uint8_t, 16> lb_hi = hi32.template bit_cast_view<uint8_t>();
        simd<uint8_t, 16> u0e = (lb_lo & (uint8_t) 15u) | ((hb & (uint8_t) 3u) << (uint8_t) 4u);
        simd<uint8_t, 16> u0o = (lb_lo >> (uint8_t) 4u) | (((hb >> (uint8_t) 2u) & (uint8_t) 3u) << (uint8_t) 4u);
        simd<uint8_t, 16> u1e = (lb_hi & (uint8_t) 15u) | (((hb >> (uint8_t) 4u) & (uint8_t) 3u) << (uint8_t) 4u);
        simd<uint8_t, 16> u1o = (lb_hi >> (uint8_t) 4u) | (((hb >> (uint8_t) 6u) & (uint8_t) 3u) << (uint8_t) 4u);
        simd<int8_t, 32> out_lo, out_hi;
        out_lo.template select<16, 2>(0) = simd<int8_t, 16>((u0e ^ (uint8_t) 32u) << (uint8_t) 1u) - (int8_t) 63;
        out_lo.template select<16, 2>(1) = simd<int8_t, 16>((u0o ^ (uint8_t) 32u) << (uint8_t) 1u) - (int8_t) 63;
        out_hi.template select<16, 2>(0) = simd<int8_t, 16>((u1e ^ (uint8_t) 32u) << (uint8_t) 1u) - (int8_t) 63;
        out_hi.template select<16, 2>(1) = simd<int8_t, 16>((u1o ^ (uint8_t) 32u) << (uint8_t) 1u) - (int8_t) 63;
        simd<int8_t, 64> out;
        auto out64 = out.template bit_cast_view<uint64_t>();
        out64.template select<4, 2>(0) = out_lo.template bit_cast_view<uint64_t>();
        out64.template select<4, 2>(1) = out_hi.template bit_cast_view<uint64_t>();
        return out;
    }
}

// Unpack 64 consecutive elements [d0, d0 + 64) (d0 = chunk4_start * 16) of an i4r/i6r row (HD=256) into signed odd
// int8 codes q = 2 * c + 1 (exact in [-15..15] / [-63..63]; pair with row scale 0.5 * f16_scale).
template <int BITS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int8_t, 64> unpack_i4r_64(const uint8_t* rp, int chunk4_start) {
    static_assert(BITS == 4 || BITS == 6);
    const int d0 = chunk4_start * 16;
    simd<uint8_t, 32> lb = block_load<uint8_t, 32>(rp + d0 / 2);
    simd<uint8_t, 16> hb = 0;
    if constexpr (BITS == 6) hb = block_load<uint8_t, 16>(rp + 128 + d0 / 4);
    return unpack_i4r_64_buf<BITS>(lb, hb);
}

// Load and unpack an entire 256-dim i4r/i6r row with wide block loads (128 B + optional 64 B) into 64 packed int32s.
template <int BITS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 64> unpack_i4r_256(const uint8_t* rp) {
    static_assert(BITS == 4 || BITS == 6);
    simd<uint8_t, 128> lb_all = block_load<uint8_t, 128>(rp);
    simd<uint8_t, 64> hb_all = 0;
    if constexpr (BITS == 6) hb_all = block_load<uint8_t, 64>(rp + 128);
    simd<int, 64> out;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        simd<uint8_t, 32> lb = lb_all.template select<32, 1>(32 * g);
        simd<uint8_t, 16> hb = 0;
        if constexpr (BITS == 6) hb = hb_all.template select<16, 1>(16 * g);
        simd<int8_t, 64> q64 = unpack_i4r_64_buf<BITS>(lb, hb);
        out.template select<16, 1>(16 * g) = q64.template bit_cast_view<int>();
    }
    return out;
}

// Q.K for one tile of 8 cells from i4r/i6r pools: single row scale across all 256 dims lets all 8 K steps accumulate
// in int32 DPAS before a single float conversion and scale multiply per cell row.
template <int I4R_BITS, int QL>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void qk_tile_i4r(const Args& a, const simd<int, 8>& rows, int pos0, int n,
                                                             const simd<float, 16>& cscale, uint32_t s_dst) {
    constexpr int RB = HD * I4R_BITS / 8 + 4;
    constexpr int SC_OFF = HD * I4R_BITS / 8;
    simd<int, 512> kall;
    float ksf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t* rp = a.ki4 + (size_t) rows[j] * (size_t) RB;
        const uint16_t sb = *reinterpret_cast<const uint16_t*>(rp + SC_OFF);
        ksf[j] = 0.5f * (float) sycl::bit_cast<sycl::half>(sb);
        kall.template select<64, 1>(64 * j) = unpack_i4r_256<I4R_BITS>(rp);
    }
    simd<int, 128> acc[QL];
#pragma unroll
    for (int l = 0; l < QL; ++l) acc[l] = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        simd<int, 64> A;
#pragma unroll
        for (int j = 0; j < 8; ++j) A.template select<8, 1>(8 * j) = kall.template select<8, 1>(64 * j + 8 * s);
#pragma unroll
        for (int l = 0; l < QL; ++l) {
            simd<int, 128> bq = slm_block_load<int, 128>(QT_OFF + (uint32_t) (s * QL + l) * 512u);
            acc[l] = dpas8(acc[l], bq, A);
        }
    }
    simd<float, 128> tf;
    if constexpr (QL == 2) {
        simd<int, 128> ti = acc[0] * 254 + acc[1];
        tf = ti;
    } else {
        tf = 0.0f;
#pragma unroll
        for (int l = 0; l < QL; ++l) {
            simd<float, 128> fl = acc[l];
            tf += fl * level_coef<QL>(l);
        }
    }
    simd<float, 128> sacc;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        simd<float, 16> row = tf.template select<16, 1>(16 * j) * (cscale * ksf[j]);
        const float madd = (pos0 + j >= n) ? -INFINITY : 0.0f;
        row += madd;
        sacc.template select<16, 1>(16 * j) = row;
    }
    slm_block_store<float, 128>(s_dst, sacc);
}

// ---- Q.K for one tile of 8 cells: S[cell][head] -> local memory (rows = cells, lanes = heads)
//      FAST: the 8 cells are two runs of four consecutive pool rows (the indexer selects blocks of four cells): 2D block loads
template <bool FAST, int QL>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void qk_tile(const Args& a, const simd<int, 8>& rows, int pos0, int n, const simd<float, 16>& cscale,
                                        uint32_t s_dst) {
    simd<float, 128> sacc = 0.0f;
    simd<int, 512> kall;
    simd<uint8_t, 256> dA[4], dB[4];
    if constexpr (FAST) {
        const int rA = rows[0], rB = rows[4];
#pragma unroll
        for (int pp = 0; pp < 4; ++pp) {
            dA[pp] = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint8_t, 32, 4, 2, false, false>(
                reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * pp, rA);
            dB[pp] = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint8_t, 32, 4, 2, false, false>(
                reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * pp, rB);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t r = (size_t) rows[j];
            kall.template select<64, 1>(64 * j) = block_load<int, 64>(reinterpret_cast<const int*>(a.kq) + r * 64);
        }
    }
    // K scales: 8 rows x 4 halves as 16 dwords
    simd<uint32_t, 16> so;
#pragma unroll
    for (int j = 0; j < 8; ++j) { so[2 * j] = (uint32_t) rows[j] * 8u; so[2 * j + 1] = (uint32_t) rows[j] * 8u + 4u; }
    simd<uint32_t, 16> sd = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(a.ks), so);
    simd<sycl::half, 32> ksh = sd.template bit_cast_view<sycl::half>();
    simd<float, 32> ksf = ksh;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        simd<int, 128> acc[QL];
#pragma unroll
        for (int l = 0; l < QL; ++l) acc[l] = 0;
#pragma unroll
        for (int ss = 0; ss < 2; ++ss) {
            const int s = 2 * g + ss;
            simd<int, 64> A;
            if constexpr (FAST) {
                simd<int, 64> da = dA[s >> 1].template bit_cast_view<int>(), db = dB[s >> 1].template bit_cast_view<int>();
                A.template select<32, 1>(0) = da.template select<32, 1>((s & 1) * 32);
                A.template select<32, 1>(32) = db.template select<32, 1>((s & 1) * 32);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) A.template select<8, 1>(8 * j) = kall.template select<8, 1>(64 * j + 8 * s);
            }
#pragma unroll
            for (int l = 0; l < QL; ++l) {
                simd<int, 128> bq = slm_block_load<int, 128>(QT_OFF + (uint32_t) (s * QL + l) * 512u);
                acc[l] = dpas8(acc[l], bq, A);
            }
        }
        simd<float, 128> tf;
        if constexpr (QL == 2) {
            simd<int, 128> ti = acc[0] * 254 + acc[1];
            tf = ti;
        } else {
            tf = 0.0f;
#pragma unroll
            for (int l = 0; l < QL; ++l) {
                simd<float, 128> fl = acc[l];
                tf += fl * level_coef<QL>(l);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ksc = ksf[4 * j + g];
            sacc.template select<16, 1>(16 * j) += tf.template select<16, 1>(16 * j) * ksc;
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        simd<float, 16> row = sacc.template select<16, 1>(16 * j) * cscale;
        const float madd = (pos0 + j >= n) ? -INFINITY : 0.0f;
        row += madd;
        sacc.template select<16, 1>(16 * j) = row;
    }
    slm_block_store<float, 128>(s_dst, sacc);
}

// V: 32 rows x thread t's 64 dims, four cells to a dword ([k4][64 dims]): pv_core's B operand
template <bool FAST, int I4R_BITS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void v_tile(const Args& a, const simd<int, 32>& rowsV, int t, simd<int, 512>& vt) {
#pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
        simd<int, 64> w;
        if constexpr (I4R_BITS > 0) {
            constexpr int RB = HD * I4R_BITS / 8 + 4;
            auto wb = w.template bit_cast_view<int8_t>();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* rp = a.vi4 + (size_t) rowsV[4 * k4 + j] * (size_t) RB;
                wb.template select<64, 4>(j) = unpack_i4r_64<I4R_BITS>(rp, 4 * t);
            }
        } else if constexpr (FAST) {
            simd<uint8_t, 256> v2 = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint8_t, 16, 4, 4, false, true>(
                reinterpret_cast<const uint8_t*>(a.vq), 255u, SURF_H, 255u, 64 * t, (int) rowsV[4 * k4]);
            w = v2.template bit_cast_view<int>();
        } else {
            if (contig4(rowsV, 4 * k4)) {
                simd<uint8_t, 256> v2 = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint8_t, 16, 4, 4, false, true>(
                    reinterpret_cast<const uint8_t*>(a.vq), 255u, SURF_H, 255u, 64 * t, (int) rowsV[4 * k4]);
                w = v2.template bit_cast_view<int>();
            } else {
                auto wb = w.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t r = (size_t) rowsV[4 * k4 + j];
                    wb.template select<64, 4>(j) =
                        block_load<uint8_t, 64>(reinterpret_cast<const uint8_t*>(a.vq) + r * HD + (ptrdiff_t) t * 64);
                }
            }
        }
        vt.template select<64, 1>(64 * k4) = w;
    }
}

// ---- P.V for one step of 32 cells: O += P' V (this thread's 64 dims); lsum += sum p (when !PRE_EXP).
//      fill_vt(vt) puts V's 32 rows x 64 dims, four cells to a dword ([k4][64 dims]), after p is formed.
template <int PL, bool PRE_EXP = false, typename FillV>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void pv_core(simd<float, 1024>& O, simd<float, 16>& lsum, const simd<float, 16>& m_new,
                                                         uint32_t s_row0, const simd<float, 32>& vsf, FillV&& fill_vt) {
    constexpr float COEF0P = PL == 2 ? 254.0f : 64516.0f;
    simd<float, 16> osv;
    simd<int, 64> aq[PL][2];
    {
        simd<float, 16> prow[32];
        simd<float, 16> pm = 0.0f;     // per head: the largest p * v_scale of these 32 cells
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            simd<float, 16> p = slm_block_load<float, 16>(s_row0 + (uint32_t) c * 64u);
            if constexpr (!PRE_EXP) {
                p = exp2(p - m_new);
                lsum += p;
            }
            const float vsc = vsf[c];
            prow[c] = p * vsc;
            pm = max(pm, prow[c]);
        }
        simd<float, 16> pinv = 127.0f / pm;
        pinv.merge(simd<float, 16>(0.0f), pm <= 0.0f);
        osv = pm * (1.0f / (127.0f * COEF0P));
#pragma unroll
        for (int c4 = 0; c4 < 8; ++c4) {
            simd<int8_t, 16> pb0[PL], pb1[PL], pb2[PL], pb3[PL];
            split_lv<16, PL>(prow[4 * c4 + 0] * pinv, pb0);
            split_lv<16, PL>(prow[4 * c4 + 1] * pinv, pb1);
            split_lv<16, PL>(prow[4 * c4 + 2] * pinv, pb2);
            split_lv<16, PL>(prow[4 * c4 + 3] * pinv, pb3);
#pragma unroll
            for (int l = 0; l < PL; ++l) {
                const simd<uint32_t, 16> u0 = simd<uint32_t, 16>(pb0[l].template bit_cast_view<uint8_t>());
                const simd<uint32_t, 16> u1 = simd<uint32_t, 16>(pb1[l].template bit_cast_view<uint8_t>());
                const simd<uint32_t, 16> u2 = simd<uint32_t, 16>(pb2[l].template bit_cast_view<uint8_t>());
                const simd<uint32_t, 16> u3 = simd<uint32_t, 16>(pb3[l].template bit_cast_view<uint8_t>());
                simd<uint32_t, 16> w = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
                auto wi = w.template bit_cast_view<int>();
                aq[l][0].template select<8, 8>(c4) = wi.template select<8, 1>(0);
                aq[l][1].template select<8, 8>(c4) = wi.template select<8, 1>(8);
            }
        }
    }
    simd<int, 512> vt;
    fill_vt(vt);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        simd<int, 128> B;
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) B.template select<16, 1>(16 * k4) = vt.template select<16, 1>(64 * k4 + 16 * nt);
        simd<int, 128> z = 0;
        simd<float, 128> f0, f1;
        if constexpr (PL == 2) {
            const simd<int, 128> d00 = dpas8(z, B, aq[0][0]), d10 = dpas8(z, B, aq[0][1]);
            const simd<int, 128> d01 = dpas8(z, B, aq[1][0]), d11 = dpas8(z, B, aq[1][1]);
            f0 = simd<int, 128>(d00 * 254 + d01);
            f1 = simd<int, 128>(d10 * 254 + d11);
        } else {
            f0 = 0.0f;
            f1 = 0.0f;
#pragma unroll
            for (int l = 0; l < PL; ++l) {
                simd<int, 128> d0 = dpas8(z, B, aq[l][0]), d1 = dpas8(z, B, aq[l][1]);
                simd<float, 128> e0 = d0, e1 = d1;
                f0 += e0 * level_coef<PL>(l);
                f1 += e1 * level_coef<PL>(l);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s0 = osv[i], s1 = osv[8 + i];
            O.template select<16, 1>((0 * 4 + nt) * 128 + 16 * i) += f0.template select<16, 1>(16 * i) * s0;
            O.template select<16, 1>((1 * 4 + nt) * 128 + 16 * i) += f1.template select<16, 1>(16 * i) * s1;
        }
    }
}

template <bool FAST, int PL, int I4R_BITS = 0, bool PRE_EXP = false>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void pv_step(const Args& a, simd<float, 1024>& O, simd<float, 16>& lsum, const simd<float, 16>& m_new,
                                        uint32_t s_row0, const simd<float, 32>& vsf, const simd<int, 32>& rowsV, int t) {
    if constexpr (FAST && I4R_BITS == 0) {
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            sycl::ext::intel::experimental::esimd::lsc_prefetch_2d<
                uint8_t, 16, 4, 4, sycl::ext::intel::experimental::esimd::cache_hint::cached,
                sycl::ext::intel::experimental::esimd::cache_hint::cached>(
                reinterpret_cast<const uint8_t*>(a.vq), 255u, SURF_H, 255u, 64 * t, (int) rowsV[4 * k4]);
        }
    }
    pv_core<PL, PRE_EXP>(O, lsum, m_new, s_row0, vsf, [&](simd<int, 512>& vt) { v_tile<FAST, I4R_BITS>(a, rowsV, t, vt); });
}

// Head-major 16-bit u8+u8 (2-byte-plane) P.V step: S_OFF holds [4 st][16 heads][32 cells] FP16 probabilities, so each
// head is quantized in one SIMD32 pass with contiguous 32-byte hi/lo extracts into DPAS A tiles (replacing split_lv).
template <bool FAST, int I4R_BITS, bool ONE_PLANE = false>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void pv_hmajor_u8_step(const Args& a, simd<float, 1024>& O,
                                                                   uint32_t s_st_off, const simd<float, 32>& vf,
                                                                   const simd<int, 32>& rowsV, int t) {
    if constexpr (FAST && I4R_BITS == 0) {
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            esimd_exp::lsc_prefetch_2d<uint8_t, 16, 4, 4, esimd_exp::cache_hint::cached,
                                       esimd_exp::cache_hint::cached>(
                reinterpret_cast<const uint8_t*>(a.vq), 255u, SURF_H, 255u, 64 * t, (int) rowsV[4 * k4]);
        }
    }
    simd<float, 16> osv;
    simd<uint8_t, 256> aq_hi[2];
    [[maybe_unused]] simd<uint8_t, 256> aq_lo[2];
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        const simd<float, 32> p32 = slm_block_load<sycl::half, 32>(s_st_off + (uint32_t) h * 64u);
        const simd<float, 32> ph = p32 * vf;
        const float pm = hmax<float>(ph);
        const int half = h >> 3;
        const int row = h & 7;
        if constexpr (ONE_PLANE) {
            const float pinv = pm > 0.0f ? (255.0f / pm) : 0.0f;
            osv[h] = pm * (1.0f / 255.0f);
            simd<uint32_t, 32> q32 = rnde<float>(ph * pinv);
            aq_hi[half].template select<32, 1>(row * 32) = simd<uint8_t, 32>(q32);
        } else {
            const float pinv = pm > 0.0f ? (65280.0f / pm) : 0.0f;
            osv[h] = pm * (1.0f / 65280.0f);
            simd<uint32_t, 32> q32 = rnde<float>(ph * pinv);
            simd<uint16_t, 32> q16 = q32;
            auto qb = q16.template bit_cast_view<uint8_t>();
            aq_hi[half].template select<32, 1>(row * 32) = qb.template select<32, 2>(1);
            aq_lo[half].template select<32, 1>(row * 32) = qb.template select<32, 2>(0);
        }
    }
    auto ahi0 = aq_hi[0].template bit_cast_view<int>();
    auto ahi1 = aq_hi[1].template bit_cast_view<int>();
    [[maybe_unused]] auto alo0 = aq_lo[0].template bit_cast_view<int>();
    [[maybe_unused]] auto alo1 = aq_lo[1].template bit_cast_view<int>();

    simd<int, 512> vt;
    v_tile<FAST, I4R_BITS>(a, rowsV, t, vt);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        simd<int, 128> B;
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4)
            B.template select<16, 1>(16 * k4) = vt.template select<16, 1>(64 * k4 + 16 * nt);
        simd<int, 128> z = 0;
        const simd<int, 128> d00 = dpas8_s8_u8(z, B, ahi0), d10 = dpas8_s8_u8(z, B, ahi1);
        simd<float, 128> f0, f1;
        if constexpr (ONE_PLANE) {
            f0 = d00;
            f1 = d10;
        } else {
            const simd<int, 128> d01 = dpas8_s8_u8(z, B, alo0), d11 = dpas8_s8_u8(z, B, alo1);
            f0 = simd<int, 128>((d00 << 8) + d01);
            f1 = simd<int, 128>((d10 << 8) + d11);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s0 = osv[i], s1 = osv[8 + i];
            O.template select<16, 1>((0 * 4 + nt) * 128 + 16 * i) += f0.template select<16, 1>(16 * i) * s0;
            O.template select<16, 1>((1 * 4 + nt) * 128 + 16 * i) += f1.template select<16, 1>(16 * i) * s1;
        }
    }
}

// Head-major 1-plane u8 x native s4 P.V step over pre-repacked 4-cell VNNI V blocks (a.vq = uint16_t[n_rows/4, 256],
// 4 s4 nibbles packed per uint16_t): halves V DRAM traffic and uses Xe2 native dpas<s4, u8> with exact +0.5*sum(p*vs)
// midrise offset so results match unpacked i4r INT8.
template <bool FAST>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void pv_hmajor_s4_u8_step(const Args& a, simd<float, 1024>& O,
                                                                      uint32_t s_st_off, const simd<float, 32>& vf,
                                                                      const simd<int, 32>& rowsV, int t) {
    const auto* v_b4 = reinterpret_cast<const uint16_t*>(a.vq);
    if constexpr (FAST) {
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
            const size_t off = static_cast<size_t>(rowsV[4 * k4] >> 2) * 256u + static_cast<size_t>(t) * 64u;
            esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                    esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(v_b4 + off));
        }
    }
    simd<float, 16> osv, pbias;
    simd<uint8_t, 256> aq_hi[2];
#pragma unroll
    for (int h = 0; h < 16; ++h) {
        const simd<float, 32> p32 = slm_block_load<sycl::half, 32>(s_st_off + (uint32_t) h * 64u);
        const simd<float, 32> ph = p32 * vf;
        const float pm = hmax<float>(ph);
        pbias[h] = 0.5f * reduce<float>(ph, std::plus<>{});
        const int half = h >> 3;
        const int row = h & 7;
        const float pinv = pm > 0.0f ? (255.0f / pm) : 0.0f;
        osv[h] = pm * (1.0f / 255.0f);
        simd<uint32_t, 32> q32 = rnde<float>(ph * pinv);
        aq_hi[half].template select<32, 1>(row * 32) = simd<uint8_t, 32>(q32);
    }
    simd<int, 64> ahi0 = aq_hi[0].template bit_cast_view<int>();
    simd<int, 64> ahi1 = aq_hi[1].template bit_cast_view<int>();

    simd<uint16_t, 512> vt16;
#pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
        if constexpr (FAST) {
            const size_t off = static_cast<size_t>(rowsV[4 * k4] >> 2) * 256u + static_cast<size_t>(t) * 64u;
            simd<uint32_t, 32> w32 =
                block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(v_b4 + off), properties{alignment<32>});
            vt16.template select<64, 1>(64 * k4) = w32.template bit_cast_view<uint16_t>();
        } else {
            const int r0 = rowsV[4 * k4];
            if ((r0 & 3) == 0 && contig4(rowsV, 4 * k4)) {
                const size_t off = static_cast<size_t>(r0 >> 2) * 256u + static_cast<size_t>(t) * 64u;
                simd<uint32_t, 32> w32 =
                    block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(v_b4 + off), properties{alignment<32>});
                vt16.template select<64, 1>(64 * k4) = w32.template bit_cast_view<uint16_t>();
            } else {
                simd<uint16_t, 64> w16 = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = rowsV[4 * k4 + j];
                    const size_t off = static_cast<size_t>(r >> 2) * 256u + static_cast<size_t>(t) * 64u;
                    simd<uint32_t, 32> b32 = block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(v_b4 + off),
                                                                      properties{alignment<32>});
                    simd<uint16_t, 64> blk = b32.template bit_cast_view<uint16_t>();
                    const uint16_t sh = static_cast<uint16_t>((r & 3) * 4);
                    w16 |= ((blk >> sh) & static_cast<uint16_t>(15u)) << static_cast<uint16_t>(j * 4);
                }
                vt16.template select<64, 1>(64 * k4) = w16;
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        simd<uint32_t, 64> B_u32;
#pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const simd<uint16_t, 16> lo = vt16.template select<16, 1>((2 * k8) * 64 + 16 * nt);
            const simd<uint16_t, 16> hi = vt16.template select<16, 1>((2 * k8 + 1) * 64 + 16 * nt);
            B_u32.template select<16, 1>(k8 * 16) =
                simd<uint32_t, 16>(lo) | (simd<uint32_t, 16>(hi) << 16u);
        }
        simd<int, 64> B = B_u32.template bit_cast_view<int>();
        const simd<int, 128> z = 0;
        simd<float, 128> f0 = dpas_s4_u8_attn(z, B, ahi0);
        simd<float, 128> f1 = dpas_s4_u8_attn(z, B, ahi1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s0 = osv[i], s1 = osv[8 + i];
            const float b0 = pbias[i], b1 = pbias[8 + i];
            O.template select<16, 1>((0 * 4 + nt) * 128 + 16 * i) += f0.template select<16, 1>(16 * i) * s0 + b0;
            O.template select<16, 1>((1 * 4 + nt) * 128 + 16 * i) += f1.template select<16, 1>(16 * i) * s1 + b1;
        }
    }
}

#else
struct Args {
    const float* q;
    const int8_t* kq;
    const uint16_t* ks;
    const int8_t* vq;
    const uint16_t* vs;
    const uint8_t* ki4;
    const uint8_t* vi4;
    const int32_t* pt;
    const int32_t* ids;
    const int32_t* steps;
    float* attn;
    int nkv, cap, pshift, pmask;
    float scale_log2;
    int dbg;
    const uint8_t* masks;   // the union kernel's (EsimdUnionAttn): ids, masks [group][cap] and ucnt [group]
    const int32_t* ucnt;
    int nq;
    const void* q_gate = nullptr;
    uint16_t* out_f16 = nullptr;
    int8_t* out_xq = nullptr;
    float* out_xs = nullptr;
    int epi_flags = 0;
    const uint16_t* kh = nullptr;
    const uint16_t* vh = nullptr;
    const float* xform_smooth_inv = nullptr;
    const uint8_t* xform_sign = nullptr;
    float act_scale = 1.0f;
};
#endif

// the kernel: a work-group of NTH threads a (query, KV head), in the large register file
template <int QL, int PL, int I4R_BITS = 0>
struct EsimdAttn {
    static constexpr uint32_t S_OFF = 8u * QL * 512u;   // the scores of one super-step: [128 cells][16 heads] floats
    static constexpr uint32_t SLM_BYTES = S_OFF + 8192u;
    static constexpr float COEF0Q = QL == 2 ? 254.0f : 64516.0f;
    Args a;

    void operator()(sycl::nd_item<3> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int kvh = (int) ndi.get_group(0), qi = (int) ndi.get_group(1), t = (int) ndi.get_local_id(2);
        const int n_head = a.nkv * G;
        const int n = a.steps[(size_t) qi * kStepCount + kStepWidth];
        const int32_t* idsb = a.ids + (size_t) qi * a.cap;
        float* outp = a.attn + ((size_t) qi * n_head + (size_t) kvh * G) * HD + (ptrdiff_t) t * 64;
        const float* qp = a.q + ((size_t) qi * n_head + (size_t) kvh * G) * HD;

        // ---- Q: per-head int8 levels, the B tiles of this thread's two K steps (2t, 2t + 1)
        const simd<uint32_t, 16> lane16(0, 1);
        simd<float, 16> sqv = 0.0f;   // lane h: the head's scale (largest |q| / 127)
        {
            constexpr int QL_ARR = QL < 2 ? 2 : QL;
            simd<int, 128> bq[QL_ARR][2];   // [level][step 2t, 2t + 1]
#pragma unroll
            for (int l = 0; l < QL; ++l) { bq[l][0] = 0; bq[l][1] = 0; }
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                const float* row = qp + (size_t) hh * HD;
                simd<float, 64> r0 = block_load<float, 64>(row, properties{alignment<64>});
                simd<float, 64> r1 = block_load<float, 64>(row + 64, properties{alignment<64>});
                simd<float, 64> r2 = block_load<float, 64>(row + 128, properties{alignment<64>});
                simd<float, 64> r3 = block_load<float, 64>(row + 192, properties{alignment<64>});
                simd<float, 64> mx = max(max(abs(r0), abs(r1)), max(abs(r2), abs(r3)));
                const float amax = hmax<float>(mx);
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                sqv.merge(simd<float, 16>(amax * (1.0f / 127.0f)), lane16 == (uint32_t) hh);
                simd<float, 64> mine = (t == 0) ? r0 : ((t == 1) ? r1 : ((t == 2) ? r2 : r3));
                simd<int8_t, 64> qb[QL];
                split_lv<64, QL>(mine * inv, qb);
#pragma unroll
                for (int l = 0; l < QL; ++l) {
                    simd<int, 16> qd = qb[l].template bit_cast_view<int>();
                    bq[l][0].template select<8, 16>(hh) = qd.template select<8, 1>(0);
                    bq[l][1].template select<8, 16>(hh) = qd.template select<8, 1>(8);
                }
            }
            const uint32_t s0 = QT_OFF + (uint32_t) (2 * t) * (uint32_t) QL * 512u;
#pragma unroll
            for (int l = 0; l < QL; ++l) {
                slm_block_store<int, 128>(s0 + (uint32_t) l * 512u, bq[l][0]);
                slm_block_store<int, 128>(s0 + (uint32_t) (QL + l) * 512u, bq[l][1]);
            }
        }
        barrier();
        // S[cell][head] = sum_g ks[cell][g] * (sum of the levels) * sq[head] * scale_log2
        const simd<float, 16> cscale = sqv * (a.scale_log2 / COEF0Q);

        // the selection's first cell stands in for positions past n (finite scales, weight 0)
        int fallback = 0;
        if (n > 0) {
            const int c = idsb[0];
            fallback = ((a.pt[c >> a.pshift] * a.nkv + kvh) << a.pshift) + (c & a.pmask);
        }

        simd<float, 1024> O = 0.0f;   // [rt][nt] tiles of (8 heads x 16 dims)
        simd<float, 16> m = -INFINITY, l = 0.0f;

        for (int c0 = 0; c0 < n; c0 += SS) {
            // ---- Q.K for this thread's 32 cells
            simd<int, 32> rowsK =
                cell_rows(idsb + c0 + (ptrdiff_t) t * 32, a.pt, c0 + 32 * t, n, kvh, a.nkv, a.pshift, a.pmask, fallback);
#pragma unroll
            for (int tl = 0; tl < 4; ++tl) {
                simd<int, 8> r8 = rowsK.template select<8, 1>(8 * tl);
                const uint32_t dst = S_OFF + (uint32_t) (32 * t + 8 * tl) * 64u;
                if (a.dbg & 2) continue;
                if constexpr (I4R_BITS > 0) {
                    qk_tile_i4r<I4R_BITS, QL>(a, r8, c0 + 32 * t + 8 * tl, n, cscale, dst);
                } else {
                    const bool fast = !(a.dbg & 16) && contig4(rowsK, 8 * tl) && contig4(rowsK, 8 * tl + 4);
                    if (fast) qk_tile<true, QL>(a, r8, c0 + 32 * t + 8 * tl, n, cscale, dst);
                    else qk_tile<false, QL>(a, r8, c0 + 32 * t + 8 * tl, n, cscale, dst);
                }
            }
            barrier();
            // ---- softmax over the 128 cells
            simd<float, 16> mx = -INFINITY;
#pragma unroll 1
            for (int b = 0; b < 16; ++b) {
                simd<float, 128> blk = slm_block_load<float, 128>(S_OFF + (uint32_t) b * 512u);
#pragma unroll
                for (int r = 0; r < 8; ++r) mx = max(mx, simd<float, 16>(blk.template select<16, 1>(16 * r)));
            }
            simd<float, 16> m_new = max(m, mx);
            if ((m_new > m).any()) {
                const simd<float, 16> alpha = exp2(m - m_new);
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) {
                    const float av = alpha[hh];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        auto tile = O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16);
                        tile *= av;
                    }
                }
                l *= alpha;
            }
            simd<float, 16> lsum = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                // V rows of the step's 32 cells, and their scales for this thread's group
                const simd<int, 32> rowsV = cell_rows(idsb + c0 + (ptrdiff_t) st * 32, a.pt, c0 + 32 * st, n, kvh, a.nkv,
                                                      a.pshift, a.pmask, fallback);
                simd<float, 32> vf;
                if constexpr (I4R_BITS > 0) {
                    constexpr uint32_t RB = (uint32_t) (HD * I4R_BITS / 8 + 4);
                    constexpr uint32_t SC_OFF = (uint32_t) (HD * I4R_BITS / 8);
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * RB + SC_OFF;
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vi4), vo);
                    simd<uint16_t, 32> v16 = (vd & 0xffffu);
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = simd<float, 32>(vh) * 0.5f;
                } else {
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * 8u + (uint32_t) ((t >> 1) * 4);
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vs), vo);
                    const uint32_t shv = (uint32_t) ((t & 1) * 16);
                    simd<uint16_t, 32> v16 = ((vd >> shv) & 0xffffu);
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = vh;
                }
                simd<uint32_t, 32> lane(0, 1);
                simd_mask<32> ok = (simd<int, 32>(c0 + 32 * st) + simd<int, 32>(lane)) < n;
                vf.merge(simd<float, 32>(0.0f), !ok);
                if constexpr (I4R_BITS > 0) {
                    pv_step<false, PL, I4R_BITS>(a, O, lsum, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vf, rowsV, t);
                } else {
                    bool fastv = !(a.dbg & 16);
#pragma unroll
                    for (int g4 = 0; g4 < 8; ++g4) fastv = fastv && contig4(rowsV, 4 * g4);
                    if (fastv) pv_step<true, PL, 0>(a, O, lsum, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vf, rowsV, t);
                    else pv_step<false, PL, 0>(a, O, lsum, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vf, rowsV, t);
                }
            }
            l += lsum;
            m = m_new;
            barrier();
        }
        // ---- out = O / l
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            const float lv = l[hh];
            const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                simd<float, 16> v = O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16) * il;
                block_store<float, 16>(outp + (size_t) hh * HD + (ptrdiff_t) nt * 16, v);
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


template <int QL, int PL, int I4R_BITS = 0>
sycl::event launch(sycl::queue& q, const Args& a, int64_t n_q) {
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) a.nkv, (size_t) n_q, (size_t) NTH), sycl::range<3>(1, 1, NTH)),
                       EsimdAttn<QL, PL, I4R_BITS>{a});
    });
}

// ---- The union form, i4r / i6r pools: T neighbouring queries a work-group over the union of their selections
//      (flash_attn.cpp's union_lists: the cells ascending in ids [group][cap], bit j of masks [group][cap] where query j
//      of the group selected the cell, the count in ucnt [group]).  Neighbouring queries share most of their cells (the
//      union of 4 held 1.9 selections' cells at a 32K prompt's end, Qwen3.8-Flash-Next), so the group's K and V rows
//      are read and unpacked once for its T queries: NT = 4 T threads, thread (j, t) = (tid / 4, tid % 4).
//  * A super-step takes SSU = 8 NT union cells.  Every thread unpacks one 8-cell K tile into local memory as the int8
//    A operands of its eight 32-dim steps (the odd values 2c + 1), with each row's scale.
//  * Q.K: thread (j, t) scores query j over T of those tiles with query j's B tiles, as EsimdAttn's qk_tile_i4r; a
//    cell query j did not select scores -inf.
//  * The K tiles' local memory then takes the V blocks: thread tid unpacks the 32 cells x 64 dims of step tid / 4 and
//    dims tid % 4 in pv_core's B layout, with their scales; a cell past the union or on a page the KV streaming left
//    out gets scale 0 and its scores -inf.  Thread (j, t) runs pv_core for query j and dims 64 t.
//  * The running maximum starts at -1e30, not -inf: a query that selected none of a super-step's cells has a maximum
//    of -inf there, and exp2(-inf - -inf) would be NaN in alpha and in p.  With a finite start every masked p is
//    exp2(-inf) = 0 exactly and every alpha finite, so a cell another query selected adds 0 * (finite V) = 0.  The
//    union holds only cells some query of the group selected, and the padding past it reads the union's first cell,
//    so no byte outside the written cells is read.
// INT8 pools stay on EsimdAttn: their rows need no unpacking, and the union's extra products (each query scores all of
// the union's cells) made a 32K prompt's attention 2,786 ms against 1,829 (B70); i6r's went 5,409 -> 4,437, a 4K
// prompt's 478 -> 311.
#if STRATA_ESIMD_BODY
template <int N>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, N> union_rows(const int32_t* idsb, const int32_t* pt, int c_first, int n,
                                                                     int kvh, int nkv, int pshift, int pmask, int fallback,
                                                                     simd_mask<N>& ok) {
    simd<uint32_t, N> lane(0, 1);
    ok = (simd<int, N>(c_first) + simd<int, N>(lane)) < n;
    simd<int, N> cell = gather<int, N>(idsb + c_first, lane * 4u, ok, simd<int, N>(0));
    simd<int, N> page = gather<int, N>(pt, simd<uint32_t, N>(cell >> pshift) * 4u, ok, simd<int, N>(0));
    ok = ok & (page >= 0);
    simd<int, N> rows = ((page * nkv + kvh) << pshift) + (cell & pmask);
    rows.merge(simd<int, N>(fallback), !ok);
    return rows;
}
#endif

template <int QL, int PL, int I4R_BITS, int T>
struct EsimdUnionAttn {
    static constexpr int NT = 4 * T, SSU = 8 * NT;
    static constexpr uint32_t QJ = 8u * QL * 512u;                  // one query's B tiles
    static constexpr uint32_t S_OFF = T * QJ;                       // scores: [query][SSU cells][16 heads] floats
    static constexpr uint32_t KV_OFF = S_OFF + T * SSU * 64u;       // K tiles [tile][step][256 B], then V blocks
    static constexpr uint32_t KS_OFF = KV_OFF + SSU * 256u;         // K scales [cell]
    static constexpr uint32_t VS_OFF = KS_OFF + SSU * 4u;           // V scales [block][32 cells]
    static constexpr uint32_t M_OFF = VS_OFF + SSU * 16u;           // masks [cell] (0 past the union)
    static constexpr uint32_t SLM_BYTES = M_OFF + SSU * 4u;
    static constexpr float COEF0Q = QL == 2 ? 254.0f : 64516.0f;
    static constexpr float M_FLOOR = -1.0e30f;
    Args a;

    void operator()(sycl::nd_item<3> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int kvh = (int) ndi.get_group(0), gq = (int) ndi.get_group(1), tid = (int) ndi.get_local_id(2);
        const int j = tid >> 2, t = tid & 3;
        const int n_head = a.nkv * G;
        const int qi = gq * T + j;
        const bool live = qi < a.nq;
        const int U = a.ucnt[gq];
        const int32_t* idsb = a.ids + (size_t) gq * a.cap;
        const uint8_t* mb = a.masks + (size_t) gq * a.cap;
        const uint32_t qj_off = (uint32_t) j * QJ, sj_off = S_OFF + (uint32_t) j * SSU * 64u;

        // ---- Q of query j: per-head int8 levels, the B tiles of this thread's two K steps (2t, 2t + 1).  A group's
        //      missing queries (past n_q) read the last one: their cells are all masked and their output not written
        const simd<uint32_t, 16> lane16(0, 1);
        simd<float, 16> sqv = 0.0f;
        {
            constexpr int QL_ARR = QL < 2 ? 2 : QL;
            simd<int, 128> bq[QL_ARR][2];
#pragma unroll
            for (int l = 0; l < QL; ++l) { bq[l][0] = 0; bq[l][1] = 0; }
            {
                const float* qp = a.q + ((size_t) (live ? qi : a.nq - 1) * n_head + (size_t) kvh * G) * HD;
#pragma unroll
                for (int hh = 0; hh < G; ++hh) {
                    const float* row = qp + (size_t) hh * HD;
                    simd<float, 64> r0 = block_load<float, 64>(row), r1 = block_load<float, 64>(row + 64);
                    simd<float, 64> r2 = block_load<float, 64>(row + 128), r3 = block_load<float, 64>(row + 192);
                    simd<float, 64> mx = max(max(abs(r0), abs(r1)), max(abs(r2), abs(r3)));
                    const float amax = hmax<float>(mx);
                    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                    sqv.merge(simd<float, 16>(amax * (1.0f / 127.0f)), lane16 == (uint32_t) hh);
                    simd<float, 64> mine = block_load<float, 64>(row + (ptrdiff_t) t * 64);
                    simd<int8_t, 64> qb[QL];
                    split_lv<64, QL>(mine * inv, qb);
#pragma unroll
                    for (int l = 0; l < QL; ++l) {
                        simd<int, 16> qd = qb[l].template bit_cast_view<int>();
                        bq[l][0].template select<8, 16>(hh) = qd.template select<8, 1>(0);
                        bq[l][1].template select<8, 16>(hh) = qd.template select<8, 1>(8);
                    }
                }
            }
            const uint32_t s0 = qj_off + (uint32_t) (2 * t) * (uint32_t) QL * 512u;
#pragma unroll
            for (int l = 0; l < QL; ++l) {
                slm_block_store<int, 128>(s0 + (uint32_t) l * 512u, bq[l][0]);
                slm_block_store<int, 128>(s0 + (uint32_t) (QL + l) * 512u, bq[l][1]);
            }
        }
        const simd<float, 16> cscale = sqv * (a.scale_log2 / COEF0Q);

        int fallback = 0;   // the union's first cell: a written row that stands in for padding and left-out pages
        if (U > 0) {
            const int c = idsb[0];
            const int page = a.pt[c >> a.pshift];
            if (page >= 0) fallback = ((page * a.nkv + kvh) << a.pshift) + (c & a.pmask);
        }

        simd<float, 1024> O = 0.0f;
        simd<float, 16> m = M_FLOOR, l = 0.0f;

        for (int c0 = 0; c0 < U; c0 += SSU) {
            // ---- stage K tile `tid` (cells c0 + 8 tid ...) and its cells' masks
            {
                const int cb = c0 + 8 * tid;
                simd_mask<8> ok;
                const simd<int, 8> r8 = union_rows<8>(idsb, a.pt, cb, U, kvh, a.nkv, a.pshift, a.pmask, fallback, ok);
                simd<int, 8> mki = 0;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj)
                    if (ok[jj]) mki[jj] = mb[cb + jj];
                slm_block_store<int, 8>(M_OFF + (uint32_t) (8 * tid) * 4u, mki);
                constexpr int RB = HD * I4R_BITS / 8 + 4, SC_OFF = HD * I4R_BITS / 8;
                simd<int, 512> kall;
                simd<float, 8> ksf;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const uint8_t* rp = a.ki4 + (size_t) r8[jj] * (size_t) RB;
                    const uint16_t sb = *reinterpret_cast<const uint16_t*>(rp + SC_OFF);
                    ksf[jj] = 0.5f * (float) sycl::bit_cast<sycl::half>(sb);
                    kall.template select<64, 1>(64 * jj) = unpack_i4r_256<I4R_BITS>(rp);
                }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    simd<int, 64> A;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) A.template select<8, 1>(8 * jj) = kall.template select<8, 1>(64 * jj + 8 * s);
                    slm_block_store<int, 64>(KV_OFF + (uint32_t) (tid * 8 + s) * 256u, A);
                }
                slm_block_store<float, 8>(KS_OFF + (uint32_t) tid * 32u, ksf);
            }
            barrier();
            // ---- Q.K of query j over tiles t T .. t T + T - 1, two at a time (each B tile read once for both); the
            //      row scale on the int32 sum of all 256 dims, as qk_tile_i4r
#pragma unroll
            for (int tp = 0; tp < T; tp += 2) {
                const int tile0 = t * T + tp;
                simd<int, 128> acc[2][QL];
#pragma unroll
                for (int u = 0; u < 2; ++u)
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) acc[u][lv] = 0;
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    simd<int, 64> A[2];
#pragma unroll
                    for (int u = 0; u < 2; ++u) A[u] = slm_block_load<int, 64>(KV_OFF + (uint32_t) ((tile0 + u) * 8 + s) * 256u);
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) {
                        simd<int, 128> bq = slm_block_load<int, 128>(qj_off + (uint32_t) (s * QL + lv) * 512u);
#pragma unroll
                        for (int u = 0; u < 2; ++u) acc[u][lv] = dpas8(acc[u][lv], bq, A[u]);
                    }
                }
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    simd<float, 128> tf = 0.0f;
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) {
                        simd<float, 128> fl = acc[u][lv];
                        tf += fl * level_coef<QL>(lv);
                    }
                    const simd<float, 8> ksf = slm_block_load<float, 8>(KS_OFF + (uint32_t) (tile0 + u) * 32u);
                    const simd<int, 8> mk = slm_block_load<int, 8>(M_OFF + (uint32_t) (8 * (tile0 + u)) * 4u);
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const float ksc = ksf[jj];
                        simd<float, 16> row = tf.template select<16, 1>(16 * jj) * (cscale * ksc);
                        // a mask of all 16 lanes: a scalar `if` around the store set only some lanes (B70, IGC 2.41)
                        row.merge(simd<float, 16>(-INFINITY), simd<int, 16>((mk[jj] >> j) & 1) == 0);
                        tf.template select<16, 1>(16 * jj) = row;
                    }
                    slm_block_store<float, 128>(sj_off + (uint32_t) (8 * (tile0 + u)) * 64u, tf);
                }
            }
            barrier();
            // ---- stage V block `tid` (step tid / 4, dims 64 (tid % 4)) over the K tiles; query j's maximum
            {
                const int st = tid >> 2, vq4 = tid & 3, cb = c0 + 32 * st;
                simd_mask<32> ok;
                const simd<int, 32> rowsV = union_rows<32>(idsb, a.pt, cb, U, kvh, a.nkv, a.pshift, a.pmask, fallback, ok);
                constexpr uint32_t RB = (uint32_t) (HD * I4R_BITS / 8 + 4), SC_OFF = (uint32_t) (HD * I4R_BITS / 8);
                simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * RB + SC_OFF;
                simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vi4), vo);
                simd<uint16_t, 32> v16 = (vd & 0xffffu);
                simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                simd<float, 32> vf = simd<float, 32>(vh) * 0.5f;
                vf.merge(simd<float, 32>(0.0f), !ok);
                simd<int, 512> vt;
                v_tile<false, I4R_BITS>(a, rowsV, vq4, vt);
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4)
                    slm_block_store<int, 64>(KV_OFF + (uint32_t) (tid * 8 + k4) * 256u, vt.template select<64, 1>(64 * k4));
                slm_block_store<float, 32>(VS_OFF + (uint32_t) tid * 128u, vf);
            }
            simd<float, 16> mx = -INFINITY;
#pragma unroll 1
            for (int b = 0; b < SSU / 8; ++b) {
                simd<float, 128> blk = slm_block_load<float, 128>(sj_off + (uint32_t) b * 512u);
#pragma unroll
                for (int r = 0; r < 8; ++r) mx = max(mx, simd<float, 16>(blk.template select<16, 1>(16 * r)));
            }
            simd<float, 16> m_new = max(m, mx);
            if ((m_new > m).any()) {
                const simd<float, 16> alpha = exp2(m - m_new);
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) {
                    const float av = alpha[hh];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        auto tile = O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16);
                        tile *= av;
                    }
                }
                l *= alpha;
            }
            barrier();
            // ---- P.V of query j, dims 64 t
            simd<float, 16> lsum = 0.0f;
#pragma unroll 1
            for (int st = 0; st < SSU / 32; ++st) {
                const int vb = st * 4 + t;
                const simd<float, 32> vf = slm_block_load<float, 32>(VS_OFF + (uint32_t) vb * 128u);
                pv_core<PL>(O, lsum, m_new, sj_off + (uint32_t) (32 * st) * 64u, vf, [&](simd<int, 512>& vt) {
#pragma unroll
                    for (int k4 = 0; k4 < 8; ++k4)
                        vt.template select<64, 1>(64 * k4) = slm_block_load<int, 64>(KV_OFF + (uint32_t) (vb * 8 + k4) * 256u);
                });
            }
            l += lsum;
            m = m_new;
            barrier();
        }
        if (!live) return;
        float* outp = a.attn + ((size_t) qi * n_head + (size_t) kvh * G) * HD + (ptrdiff_t) t * 64;
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            const float lv = l[hh];
            const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                simd<float, 16> v = O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16) * il;
                block_store<float, 16>(outp + (size_t) hh * HD + (ptrdiff_t) nt * 16, v);
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


template <int QL, int PL, int I4R_BITS, int T>
sycl::event launch_union(sycl::queue& q, const Args& a, int64_t groups) {
    using K = EsimdUnionAttn<QL, PL, I4R_BITS, T>;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) a.nkv, (size_t) groups, (size_t) K::NT),
                                         sycl::range<3>(1, 1, K::NT)),
                       K{a});
    });
}

// ---- GQA-4 / GQA-6 union form (GH query heads a KV head, QG neighbouring queries per group, GH * QG <= 16 rows in
//      one 16-lane DPAS tile: <4, 4> = 16 rows for SenseNova-Loop-9B QSA, <6, 2> = 12 rows for Qwen3.8-27B QSA):
//      4 hardware threads per (group, KV head), same 20 KiB SLM footprint as EsimdAttn, reading and unpacking each
//      union K/V cell once for all QG queries (i4r / i6r / INT8 pools).
template <int QL, int PL, int I4R_BITS, int GH, int QG, int EPI = 0>
struct EsimdGqaUnionAttn {
    static_assert(GH * QG <= 16, "packed query*head rows fit one 16-lane DPAS tile");
    static constexpr int ACTIVE = GH * QG;
    // Fast 1-plane (QL=1, PL=1, default for 4/6-bit rotated KV) and 2-plane (QL=2, PL=2) modes share the head-major
    // FP16 S_OFF + register sacc_reg layout; FAST_1P halves Q.K and P.V DPAS instructions while staying <= 2e-5 KL on i4r/i6r.
    static constexpr bool FAST_1P = (QL == 1 && PL == 1);
    static constexpr bool FAST_2P = (QL == 2 && PL == 2);
    static constexpr bool FAST_REG = (FAST_1P || FAST_2P);
    static constexpr bool S4_POOL = (I4R_BITS == 14);
    static constexpr uint32_t S_OFF = 8u * (uint32_t) QL * 512u;
    static constexpr uint32_t S_BYTES = FAST_REG ? ((uint32_t) SS * 32u) : ((uint32_t) SS * 64u);
    static constexpr uint32_t M_OFF = S_OFF + S_BYTES;
    static constexpr uint32_t L_OFF = M_OFF + (uint32_t) NTH * 64u;
    // Pack physical KV row index (bits 0..29), !okK (bit 31), and per-thread contig4 fastv flag (bit 30 of lane 0)
    // into R_OFF (SLM_BYTES = 9,216 B in FAST_1P, 13,312 B in FAST_2P, 21,504 B in 3-level fallback).
    static constexpr uint32_t R_OFF = L_OFF + (uint32_t) NTH * 64u;
    static constexpr uint32_t SLM_BYTES = R_OFF + (uint32_t) SS * 4u;
    static constexpr float COEF0Q = FAST_1P ? 1.0f : (FAST_2P ? 256.0f : (QL == 2 ? 254.0f : 64516.0f));
    static constexpr float M_FLOOR = -1.0e30f;
    Args a;

    void operator()(sycl::nd_item<3> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int kvh = (int) ndi.get_group(0), gq = (int) ndi.get_group(1), t = (int) ndi.get_local_id(2);
        const int n_head = a.nkv * GH;
        const int U = a.ucnt[gq];
        const int32_t* idsb = a.ids + (size_t) gq * a.cap;
        const uint8_t* mb = a.masks + (size_t) gq * a.cap;

        // ---- Q of all QG queries x GH heads packed into lanes 0..ACTIVE-1 (lane hh = q_off * GH + h_off)
        const simd<uint32_t, 16> lane16(0, 1);
        simd<uint32_t, 16> qshift;
#pragma unroll
        for (int hh = 0; hh < 16; ++hh) qshift[hh] = hh < ACTIVE ? (uint32_t) (hh / GH) : 31u;
        simd<float, 16> sqv = 0.0f;
        simd<float, 16> qsum_loc = 0.0f;
        {
            constexpr int QL_ARR = QL < 2 ? 2 : QL;
            simd<int, 128> bq[QL_ARR][2];
#pragma unroll
            for (int l = 0; l < QL; ++l) { bq[l][0] = 0; bq[l][1] = 0; }
#pragma unroll
            for (int hh = 0; hh < ACTIVE; ++hh) {
                const int q_off = hh / GH, h_off = hh % GH;
                const int qi = gq * QG + q_off;
                const int q_src = qi < a.nq ? qi : a.nq - 1;
                const float* row = a.q + ((size_t) q_src * n_head + (size_t) kvh * GH + (size_t) h_off) * HD;
                simd<float, 64> r0 = block_load<float, 64>(row, properties{alignment<64>});
                simd<float, 64> r1 = block_load<float, 64>(row + 64, properties{alignment<64>});
                simd<float, 64> r2 = block_load<float, 64>(row + 128, properties{alignment<64>});
                simd<float, 64> r3 = block_load<float, 64>(row + 192, properties{alignment<64>});
                simd<float, 64> mx = max(max(abs(r0), abs(r1)), max(abs(r2), abs(r3)));
                const float amax = hmax<float>(mx);
                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                sqv.merge(simd<float, 16>(amax * (1.0f / 127.0f)), lane16 == (uint32_t) hh);
                simd<float, 64> mine = (t == 0) ? r0 : ((t == 1) ? r1 : ((t == 2) ? r2 : r3));
                if constexpr (FAST_1P) {
                    simd<int32_t, 64> q32 = rnde<float>(mine * inv);
                    if constexpr (S4_POOL) {
                        const float ps = reduce<float>(simd<float, 64>(q32), std::plus<>{});
                        qsum_loc.merge(simd<float, 16>(ps), lane16 == (uint32_t) hh);
                    }
                    simd<int8_t, 64> q8 = q32;
                    simd<int, 16> qd = q8.template bit_cast_view<int>();
                    bq[0][0].template select<8, 16>(hh) = qd.template select<8, 1>(0);
                    bq[0][1].template select<8, 16>(hh) = qd.template select<8, 1>(8);
                } else if constexpr (FAST_2P) {
                    simd<int16_t, 64> q16 = rnde<float>(mine * (inv * 256.0f));
                    auto qb = q16.template bit_cast_view<uint8_t>();
                    simd<uint8_t, 64> lo = qb.template select<64, 2>(0);
                    simd<uint8_t, 64> hi = qb.template select<64, 2>(1);
                    simd<int, 16> d_hi = hi.template bit_cast_view<int>();
                    simd<int, 16> d_lo = lo.template bit_cast_view<int>();
                    bq[0][0].template select<8, 16>(hh) = d_hi.template select<8, 1>(0);
                    bq[0][1].template select<8, 16>(hh) = d_hi.template select<8, 1>(8);
                    bq[1][0].template select<8, 16>(hh) = d_lo.template select<8, 1>(0);
                    bq[1][1].template select<8, 16>(hh) = d_lo.template select<8, 1>(8);
                } else {
                    simd<int8_t, 64> qb[QL];
                    split_lv<64, QL>(mine * inv, qb);
#pragma unroll
                    for (int l = 0; l < QL; ++l) {
                        simd<int, 16> qd = qb[l].template bit_cast_view<int>();
                        bq[l][0].template select<8, 16>(hh) = qd.template select<8, 1>(0);
                        bq[l][1].template select<8, 16>(hh) = qd.template select<8, 1>(8);
                    }
                }
            }
            const uint32_t s0 = QT_OFF + (uint32_t) (2 * t) * (uint32_t) QL * 512u;
#pragma unroll
            for (int l = 0; l < QL; ++l) {
                slm_block_store<int, 128>(s0 + (uint32_t) l * 512u, bq[l][0]);
                slm_block_store<int, 128>(s0 + (uint32_t) (QL + l) * 512u, bq[l][1]);
            }
            if constexpr (S4_POOL) slm_block_store<float, 16>(M_OFF + (uint32_t) t * 64u, qsum_loc);
        }
        barrier();
        [[maybe_unused]] simd<int, 128> bq_reg[(FAST_1P && I4R_BITS == 0) ? 8 : 1];
        if constexpr (FAST_1P && I4R_BITS == 0) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                bq_reg[s] = slm_block_load<int, 128>(QT_OFF + static_cast<uint32_t>(s) * 512u);
            }
        }
        simd<float, 16> q_bias = 0.0f;
        if constexpr (S4_POOL) {
            q_bias = (slm_block_load<float, 16>(M_OFF + 0u) + slm_block_load<float, 16>(M_OFF + 64u) +
                      slm_block_load<float, 16>(M_OFF + 128u) + slm_block_load<float, 16>(M_OFF + 192u)) *
                     0.5f;
            barrier();
        }
        const simd<float, 16> cscale = sqv * (a.scale_log2 / COEF0Q);

        int fallback = 0;
        if (U > 0) {
            const int c = idsb[0];
            const int page = a.pt[c >> a.pshift];
            if (page >= 0) fallback = ((page * a.nkv + kvh) << a.pshift) + (c & a.pmask);
        }

        simd<float, 1024> O = 0.0f;
        simd<float, 16> m = M_FLOOR, l = 0.0f;

        for (int c0 = 0; c0 < U; c0 += SS) {
            // ---- Q.K for this thread's 32 union cells + local max reduction in registers
            // Cache resolved physical row indices, validity flags, and contig4 status in SLM so the PV phase
            // below skips 16 redundant global union_rows<32> gathers per super-step.
            simd_mask<32> okK;
            simd<int, 32> rowsK =
                union_rows<32>(idsb, a.pt, c0 + 32 * t, U, kvh, a.nkv, a.pshift, a.pmask, fallback, okK);

            simd<uint8_t, 32> mb_vec = 0;
            {
                const int mbase = c0 + 32 * t;
                if (mbase + 32 <= U && ((reinterpret_cast<uintptr_t>(mb + mbase) & 3u) == 0u)) {
                    simd<uint32_t, 8> m8 = block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(mb + mbase),
                                                                   properties{alignment<4>});
                    mb_vec = m8.template bit_cast_view<uint8_t>();
                } else {
                    for (int i = 0; i < 32; ++i)
                        if (mbase + i < U) mb_vec[i] = mb[mbase + i];
                }
                mb_vec.merge(uint8_t(0), !okK);
            }
            // Mark both out-of-range cells and mask==0 4-block padding cells invalid in R_OFF so the PV phase
            // forces vf=0.0f (preventing 0.0f * NaN/Inf on unwritten tail KV slots while preserving contig4 fastv).
            simd<uint32_t, 32> rpack = rowsK.template bit_cast_view<uint32_t>();
            rpack.merge(rpack | 0x80000000u, (!okK) | (mb_vec == uint8_t(0)));
            if constexpr (I4R_BITS == 0 || S4_POOL) {
                bool fv = true;
#pragma unroll
                for (int g4 = 0; g4 < 8; ++g4) {
                    fv = fv && contig4(rowsK, 4 * g4);
                    if constexpr (S4_POOL) fv = fv && ((rowsK[4 * g4] & 3) == 0);
                }
                if (fv) rpack[0] = rpack[0] | 0x40000000u;
            }
            slm_block_store<uint32_t, 32>(R_OFF + (uint32_t) t * 128u, rpack);

            simd<float, 16> mx_loc = -INFINITY;
            simd<float, 128> sacc_reg[FAST_REG ? 4 : 1];
#pragma unroll
            for (int tl = 0; tl < 4; ++tl) {
                const simd<int, 8> r8 = rowsK.template select<8, 1>(8 * tl);
                const uint32_t dst = S_OFF + (uint32_t) (32 * t + 8 * tl) * 64u;
                simd<float, 128> sacc = 0.0f;
                if constexpr (S4_POOL) {
                    const bool fastk = contig4(r8, 0) && contig4(r8, 4);
                    const int rA = r8[0], rB = r8[4];
                    const bool fastk8 = fastk && (rB == rA + 4);
                    simd<float, 8> ksf;
                    if (fastk8 && ((rA & 1) == 0)) {
                        simd<uint32_t, 4> sd = block_load<uint32_t, 4>(
                            reinterpret_cast<const uint32_t*>(a.ks + rA), properties{alignment<4>});
                        ksf = sd.template bit_cast_view<sycl::half>();
                    } else if (fastk && ((rA & 1) == 0) && ((rB & 1) == 0)) {
                        simd<uint32_t, 4> sd;
                        sd.template select<2, 1>(0) = block_load<uint32_t, 2>(
                            reinterpret_cast<const uint32_t*>(a.ks + rA), properties{alignment<4>});
                        sd.template select<2, 1>(2) = block_load<uint32_t, 2>(
                            reinterpret_cast<const uint32_t*>(a.ks + rB), properties{alignment<4>});
                        ksf = sd.template bit_cast_view<sycl::half>();
                    } else {
#pragma unroll
                        for (int jj = 0; jj < 8; ++jj) ksf[jj] = (float) sycl::bit_cast<sycl::half>(a.ks[r8[jj]]);
                    }
                    simd<int, 128> acc = 0;
                    if (fastk8) {
                        simd<uint8_t, 512> d0 = esimd_exp::lsc_load_2d<uint8_t, 16, 8, 4, false, false>(
                            reinterpret_cast<const uint8_t*>(a.kq), 127u, SURF_H, 127u, 0, rA);
                        simd<uint8_t, 512> d1 = esimd_exp::lsc_load_2d<uint8_t, 16, 8, 4, false, false>(
                            reinterpret_cast<const uint8_t*>(a.kq), 127u, SURF_H, 127u, 64, rA);
                        auto d0i = d0.template bit_cast_view<int>();
                        auto d1i = d1.template bit_cast_view<int>();
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const simd<int, 128> bq = slm_block_load<int, 128>(QT_OFF + (uint32_t) s * 512u);
                            simd<int, 32> A = d0i.template select<32, 1>(32 * s);
                            acc = dpas_s8_s4_attn(acc, bq, A);
                        }
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const simd<int, 128> bq = slm_block_load<int, 128>(QT_OFF + (uint32_t) (4 + s) * 512u);
                            simd<int, 32> A = d1i.template select<32, 1>(32 * s);
                            acc = dpas_s8_s4_attn(acc, bq, A);
                        }
                    } else if (fastk) {
#pragma unroll
                        for (int half_x = 0; half_x < 2; ++half_x) {
                            simd<uint8_t, 256> dA = esimd_exp::lsc_load_2d<uint8_t, 16, 4, 4, false, false>(
                                reinterpret_cast<const uint8_t*>(a.kq), 127u, SURF_H, 127u, half_x * 64, rA);
                            simd<uint8_t, 256> dB = esimd_exp::lsc_load_2d<uint8_t, 16, 4, 4, false, false>(
                                reinterpret_cast<const uint8_t*>(a.kq), 127u, SURF_H, 127u, half_x * 64, rB);
                            auto da = dA.template bit_cast_view<int>();
                            auto db = dB.template bit_cast_view<int>();
#pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                simd<int, 32> A;
                                A.template select<16, 1>(0) = da.template select<16, 1>(16 * s);
                                A.template select<16, 1>(16) = db.template select<16, 1>(16 * s);
                                const simd<int, 128> bq =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) (half_x * 4 + s) * 512u);
                                acc = dpas_s8_s4_attn(acc, bq, A);
                            }
                        }
                    } else {
                        simd<int, 256> kall;
#pragma unroll
                        for (int jj = 0; jj < 8; ++jj) {
                            kall.template select<32, 1>(32 * jj) = block_load<int, 32>(
                                reinterpret_cast<const int*>(a.kq) + (size_t) r8[jj] * 32u, properties{alignment<32>});
                        }
#pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            simd<int, 32> A;
#pragma unroll
                            for (int jj = 0; jj < 8; ++jj)
                                A.template select<4, 1>(4 * jj) = kall.template select<4, 1>(32 * jj + 4 * s);
                            const simd<int, 128> bq = slm_block_load<int, 128>(QT_OFF + (uint32_t) s * 512u);
                            acc = dpas_s8_s4_attn(acc, bq, A);
                        }
                    }
                    simd<float, 128> tf = acc;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const float ksc = ksf[jj];
                        simd<float, 16> row = (tf.template select<16, 1>(16 * jj) + q_bias) * (cscale * ksc);
                        const uint32_t mk = (uint32_t) mb_vec[8 * tl + jj];
                        const simd_mask<16> keep = ((simd<uint32_t, 16>(mk) >> qshift) & 1u) != 0u;
                        row.merge(simd<float, 16>(-INFINITY), !keep);
                        mx_loc = max(mx_loc, row);
                        sacc.template select<16, 1>(16 * jj) = row;
                    }
                } else if constexpr (I4R_BITS > 0) {
                    constexpr int RB = HD * I4R_BITS / 8 + 4, SC_OFF = HD * I4R_BITS / 8;
                    simd<int, 512> kall;
                    simd<float, 8> ksf;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const uint8_t* rp = a.ki4 + (size_t) r8[jj] * (size_t) RB;
                        const uint16_t sb = *reinterpret_cast<const uint16_t*>(rp + SC_OFF);
                        ksf[jj] = 0.5f * (float) sycl::bit_cast<sycl::half>(sb);
                        kall.template select<64, 1>(64 * jj) = unpack_i4r_256<I4R_BITS>(rp);
                    }
                    constexpr int QL_ARR = QL < 2 ? 2 : QL;
                    simd<int, 128> acc[QL_ARR];
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) acc[lv] = 0;
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        simd<int, 64> A;
#pragma unroll
                        for (int jj = 0; jj < 8; ++jj)
                            A.template select<8, 1>(8 * jj) = kall.template select<8, 1>(64 * jj + 8 * s);
                        if constexpr (FAST_1P) {
                            const simd<int, 128> bq0 = slm_block_load<int, 128>(QT_OFF + (uint32_t) s * 512u);
                            acc[0] = dpas8(acc[0], bq0, A);
                        } else if constexpr (FAST_2P) {
                            const simd<int, 128> bq0 = slm_block_load<int, 128>(QT_OFF + (uint32_t) (s * 2 + 0) * 512u);
                            const simd<int, 128> bq1 = slm_block_load<int, 128>(QT_OFF + (uint32_t) (s * 2 + 1) * 512u);
                            acc[0] = dpas8(acc[0], bq0, A);
                            acc[1] = dpas8_u8_s8(acc[1], bq1, A);
                        } else {
#pragma unroll
                            for (int lv = 0; lv < QL; ++lv) {
                                simd<int, 128> bq = slm_block_load<int, 128>(QT_OFF + (uint32_t) (s * QL + lv) * 512u);
                                acc[lv] = dpas8(acc[lv], bq, A);
                            }
                        }
                    }
                    simd<float, 128> tf;
                    if constexpr (FAST_1P) {
                        tf = acc[0];
                    } else if constexpr (FAST_2P) {
                        tf = simd<int, 128>((acc[0] << 8) + acc[1]);
                    } else if constexpr (QL == 2) {
                        simd<int, 128> ti = acc[0] * 254 + acc[1];
                        tf = ti;
                    } else {
                        tf = 0.0f;
#pragma unroll
                        for (int lv = 0; lv < QL; ++lv) {
                            simd<float, 128> fl = acc[lv];
                            tf += fl * level_coef<QL>(lv);
                        }
                    }
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const float ksc = ksf[jj];
                        simd<float, 16> row = tf.template select<16, 1>(16 * jj) * (cscale * ksc);
                        const uint32_t mk = (uint32_t) mb_vec[8 * tl + jj];
                        const simd_mask<16> keep = ((simd<uint32_t, 16>(mk) >> qshift) & 1u) != 0u;
                        row.merge(simd<float, 16>(-INFINITY), !keep);
                        mx_loc = max(mx_loc, row);
                        sacc.template select<16, 1>(16 * jj) = row;
                    }
                } else {
                    const bool fastk = contig4(r8, 0) && contig4(r8, 4);
                    const int rA = r8[0], rB = r8[4];
                    const bool fastk8 = fastk && (rB == rA + 4);
                    simd<float, 32> ksf;
                    if (fastk8) {
                        simd<uint32_t, 16> sd = block_load<uint32_t, 16>(
                            reinterpret_cast<const uint32_t*>(a.ks) + (size_t) rA * 2u, properties{alignment<8>});
                        ksf = sd.template bit_cast_view<sycl::half>();
                    } else if (fastk) {
                        simd<uint32_t, 16> sd;
                        sd.template select<8, 1>(0) = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(a.ks) + (size_t) rA * 2u, properties{alignment<8>});
                        sd.template select<8, 1>(8) = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(a.ks) + (size_t) rB * 2u, properties{alignment<8>});
                        ksf = sd.template bit_cast_view<sycl::half>();
                    } else {
                        simd<uint32_t, 16> so;
#pragma unroll
                        for (int jj = 0; jj < 8; ++jj) {
                            so[2 * jj] = (uint32_t) r8[jj] * 8u;
                            so[2 * jj + 1] = (uint32_t) r8[jj] * 8u + 4u;
                        }
                        simd<uint32_t, 16> sd = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(a.ks), so);
                        ksf = sd.template bit_cast_view<sycl::half>();
                    }
                    // Load one 64-byte K group per iteration instead of keeping all 256 bytes live across g = 0..3
                    // (cuts live K registers from 64 GRFs to 8 GRFs so 256-GRF mode stays spill-free).
                    if constexpr (FAST_1P && I4R_BITS == 0) {
                        const bool kv_unif = (a.epi_flags & 32) != 0;
                        simd<int, 128> acc_unif = 0;
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            simd<int, 64> A0, A1;
                            if (fastk8) {
                                simd<uint8_t, 512> dAll = esimd_exp::lsc_load_2d<uint8_t, 32, 8, 2, false, false>(
                                    reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * g, rA);
                                auto dall = dAll.template bit_cast_view<int>();
                                A0 = dall.template select<64, 1>(0);
                                A1 = dall.template select<64, 1>(64);
                            } else if (fastk) {
                                simd<uint8_t, 256> dAg = esimd_exp::lsc_load_2d<uint8_t, 32, 4, 2, false, false>(
                                    reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * g, rA);
                                simd<uint8_t, 256> dBg = esimd_exp::lsc_load_2d<uint8_t, 32, 4, 2, false, false>(
                                    reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * g, rB);
                                auto da = dAg.template bit_cast_view<int>();
                                auto db = dBg.template bit_cast_view<int>();
                                A0.template select<32, 1>(0) = da.template select<32, 1>(0);
                                A0.template select<32, 1>(32) = db.template select<32, 1>(0);
                                A1.template select<32, 1>(0) = da.template select<32, 1>(32);
                                A1.template select<32, 1>(32) = db.template select<32, 1>(32);
                            } else {
#pragma unroll
                                for (int jj = 0; jj < 8; ++jj) {
                                    const size_t r = (size_t) r8[jj];
                                    simd<int, 16> row16 = block_load<int, 16>(
                                        reinterpret_cast<const int*>(a.kq) + r * 64 + static_cast<size_t>(g) * 16u,
                                        properties{alignment<64>});
                                    A0.template select<8, 1>(8 * jj) = row16.template select<8, 1>(0);
                                    A1.template select<8, 1>(8 * jj) = row16.template select<8, 1>(8);
                                }
                            }
                            if (kv_unif) {
                                acc_unif = dpas8(dpas8(acc_unif, bq_reg[2 * g], A0), bq_reg[2 * g + 1], A1);
                            } else {
                                const simd<int, 128> z = 0;
                                simd<float, 128> tf = dpas8(dpas8(z, bq_reg[2 * g], A0), bq_reg[2 * g + 1], A1);
#pragma unroll
                                for (int jj = 0; jj < 8; ++jj) {
                                    const float ksc = ksf[4 * jj + g];
                                    sacc.template select<16, 1>(16 * jj) += tf.template select<16, 1>(16 * jj) * ksc;
                                }
                            }
                        }
                        if (kv_unif) {
                            simd<float, 128> tf = acc_unif;
#pragma unroll
                            for (int jj = 0; jj < 8; ++jj) {
                                const float ksc = ksf[4 * jj];
                                simd<float, 16> row = tf.template select<16, 1>(16 * jj) * (cscale * ksc);
                                const uint32_t mk = (uint32_t) mb_vec[8 * tl + jj];
                                const simd_mask<16> keep = ((simd<uint32_t, 16>(mk) >> qshift) & 1u) != 0u;
                                row.merge(simd<float, 16>(-INFINITY), !keep);
                                mx_loc = max(mx_loc, row);
                                sacc.template select<16, 1>(16 * jj) = row;
                            }
                        } else {
#pragma unroll
                            for (int jj = 0; jj < 8; ++jj) {
                                simd<float, 16> row = sacc.template select<16, 1>(16 * jj) * cscale;
                                const uint32_t mk = (uint32_t) mb_vec[8 * tl + jj];
                                const simd_mask<16> keep = ((simd<uint32_t, 16>(mk) >> qshift) & 1u) != 0u;
                                row.merge(simd<float, 16>(-INFINITY), !keep);
                                mx_loc = max(mx_loc, row);
                                sacc.template select<16, 1>(16 * jj) = row;
                            }
                        }
                    } else {
#pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            simd<int, 64> A0, A1;
                            if (fastk8) {
                                simd<uint8_t, 512> dAll = esimd_exp::lsc_load_2d<uint8_t, 32, 8, 2, false, false>(
                                    reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * g, rA);
                                auto dall = dAll.template bit_cast_view<int>();
                                A0 = dall.template select<64, 1>(0);
                                A1 = dall.template select<64, 1>(64);
                            } else if (fastk) {
                                simd<uint8_t, 256> dAg = esimd_exp::lsc_load_2d<uint8_t, 32, 4, 2, false, false>(
                                    reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * g, rA);
                                simd<uint8_t, 256> dBg = esimd_exp::lsc_load_2d<uint8_t, 32, 4, 2, false, false>(
                                    reinterpret_cast<const uint8_t*>(a.kq), 255u, SURF_H, 255u, 64 * g, rB);
                                auto da = dAg.template bit_cast_view<int>();
                                auto db = dBg.template bit_cast_view<int>();
                                A0.template select<32, 1>(0) = da.template select<32, 1>(0);
                                A0.template select<32, 1>(32) = db.template select<32, 1>(0);
                                A1.template select<32, 1>(0) = da.template select<32, 1>(32);
                                A1.template select<32, 1>(32) = db.template select<32, 1>(32);
                            } else {
#pragma unroll
                                for (int jj = 0; jj < 8; ++jj) {
                                    const size_t r = (size_t) r8[jj];
                                    simd<int, 16> row16 = block_load<int, 16>(
                                        reinterpret_cast<const int*>(a.kq) + r * 64 + static_cast<size_t>(g) * 16u,
                                        properties{alignment<64>});
                                    A0.template select<8, 1>(8 * jj) = row16.template select<8, 1>(0);
                                    A1.template select<8, 1>(8 * jj) = row16.template select<8, 1>(8);
                                }
                            }
                            const simd<int, 128> z = 0;
                            simd<float, 128> tf;
                            if constexpr (FAST_2P) {
                                const simd<int, 128> bq00 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 2 + 0) * 512u);
                                const simd<int, 128> bq10 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 2 + 0) * 512u);
                                const simd<int, 128> hi = dpas8(dpas8(z, bq00, A0), bq10, A1);
                                const simd<int, 128> bq01 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 2 + 1) * 512u);
                                const simd<int, 128> bq11 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 2 + 1) * 512u);
                                const simd<int, 128> lo = dpas8_u8_s8(dpas8_u8_s8(z, bq01, A0), bq11, A1);
                                tf = simd<int, 128>((hi << 8) + lo);
                            } else if constexpr (QL == 3) {
                                const simd<int, 128> bq00 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 3 + 0) * 512u);
                                const simd<int, 128> bq10 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 3 + 0) * 512u);
                                const simd<int, 128> a0 = dpas8(dpas8(z, bq00, A0), bq10, A1);
                                const simd<int, 128> bq01 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 3 + 1) * 512u);
                                const simd<int, 128> bq11 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 3 + 1) * 512u);
                                const simd<int, 128> a1 = dpas8(dpas8(z, bq01, A0), bq11, A1);
                                const simd<int, 128> bq02 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 3 + 2) * 512u);
                                const simd<int, 128> bq12 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 3 + 2) * 512u);
                                const simd<int, 128> a2 = dpas8(dpas8(z, bq02, A0), bq12, A1);
                                tf = simd<float, 128>(a0) * 64516.0f + simd<float, 128>(a1 * 254 + a2);
                            } else {
                                const simd<int, 128> bq00 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 2 + 0) * 512u);
                                const simd<int, 128> bq10 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 2 + 0) * 512u);
                                const simd<int, 128> a0 = dpas8(dpas8(z, bq00, A0), bq10, A1);
                                const simd<int, 128> bq01 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g) * 2 + 1) * 512u);
                                const simd<int, 128> bq11 =
                                    slm_block_load<int, 128>(QT_OFF + (uint32_t) ((2 * g + 1) * 2 + 1) * 512u);
                                const simd<int, 128> a1 = dpas8(dpas8(z, bq01, A0), bq11, A1);
                                tf = simd<int, 128>(a0 * 254 + a1);
                            }
#pragma unroll
                            for (int jj = 0; jj < 8; ++jj) {
                                const float ksc = ksf[4 * jj + g];
                                sacc.template select<16, 1>(16 * jj) += tf.template select<16, 1>(16 * jj) * ksc;
                            }
                        }
#pragma unroll
                        for (int jj = 0; jj < 8; ++jj) {
                            simd<float, 16> row = sacc.template select<16, 1>(16 * jj) * cscale;
                            const uint32_t mk = (uint32_t) mb_vec[8 * tl + jj];
                            const simd_mask<16> keep = ((simd<uint32_t, 16>(mk) >> qshift) & 1u) != 0u;
                            row.merge(simd<float, 16>(-INFINITY), !keep);
                            mx_loc = max(mx_loc, row);
                            sacc.template select<16, 1>(16 * jj) = row;
                        }
                    }
                }
                if constexpr (FAST_REG) sacc_reg[tl] = sacc;
                else slm_block_store<float, 128>(dst, sacc);
            }
            slm_block_store<float, 16>(M_OFF + (uint32_t) t * 64u, mx_loc);
            barrier();
            // ---- softmax over the 128 union cells (4-thread deduplicated max, exp2, and lsum)
            const simd<float, 16> mx0 = slm_block_load<float, 16>(M_OFF + 0u);
            const simd<float, 16> mx1 = slm_block_load<float, 16>(M_OFF + 64u);
            const simd<float, 16> mx2 = slm_block_load<float, 16>(M_OFF + 128u);
            const simd<float, 16> mx3 = slm_block_load<float, 16>(M_OFF + 192u);
            const simd<float, 16> mx = max(max(mx0, mx1), max(mx2, mx3));
            simd<float, 16> m_new = max(m, mx);
            if ((m_new > m).any()) {
                const simd<float, 16> alpha = exp2(m - m_new);
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) {
                    const float av = alpha[hh];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        auto tile = O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16);
                        tile *= av;
                    }
                }
                l *= alpha;
            }
            // Each thread converts its own 32 cells from scores to p = exp2(s - m_new) once (4x fewer exp2 ops).
            simd<float, 16> lsum_loc = 0.0f;
            if constexpr (FAST_REG) {
                simd<float, 128> m128;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) m128.template select<16, 1>(16 * jj) = m_new;
#pragma unroll
                for (int tl = 0; tl < 4; ++tl) {
                    sacc_reg[tl] = exp2(sacc_reg[tl] - m128);
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) lsum_loc += sacc_reg[tl].template select<16, 1>(16 * jj);
                }
                const uint32_t my_s = S_OFF + (uint32_t) t * 1024u;
#pragma unroll
                for (int h = 0; h < 16; ++h) {
                    simd<float, 32> hrow;
                    hrow.template select<8, 1>(0) = sacc_reg[0].template select<8, 16>(h);
                    hrow.template select<8, 1>(8) = sacc_reg[1].template select<8, 16>(h);
                    hrow.template select<8, 1>(16) = sacc_reg[2].template select<8, 16>(h);
                    hrow.template select<8, 1>(24) = sacc_reg[3].template select<8, 16>(h);
                    simd<sycl::half, 32> h16 = hrow;
                    slm_block_store<sycl::half, 32>(my_s + (uint32_t) h * 64u, h16);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    const uint32_t off = S_OFF + (uint32_t) (32 * t + c) * 64u;
                    const simd<float, 16> srow = slm_block_load<float, 16>(off);
                    const simd<float, 16> p = exp2(srow - m_new);
                    lsum_loc += p;
                    slm_block_store<float, 16>(off, p);
                }
            }
            slm_block_store<float, 16>(L_OFF + (uint32_t) t * 64u, lsum_loc);
            barrier();
            l += slm_block_load<float, 16>(L_OFF + 0u) + slm_block_load<float, 16>(L_OFF + 64u) +
                 slm_block_load<float, 16>(L_OFF + 128u) + slm_block_load<float, 16>(L_OFF + 192u);
            simd<float, 16> lsum_unused = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                simd<uint32_t, 32> rpack = slm_block_load<uint32_t, 32>(R_OFF + (uint32_t) st * 128u);
                simd<uint32_t, 32> rclean = rpack & 0x3FFFFFFFu;
                const simd<int, 32> rowsV = rclean.template bit_cast_view<int>();
                const simd_mask<32> okV = (rpack & 0x80000000u) == 0u;
                simd<float, 32> vf;
                if constexpr (S4_POOL) {
                    const bool fastv = (rpack[0] & 0x40000000u) != 0u;
                    if (fastv) {
                        simd<uint32_t, 16> sd;
#pragma unroll
                        for (int g4 = 0; g4 < 8; ++g4) {
                            sd.template select<2, 1>(2 * g4) = block_load<uint32_t, 2>(
                                reinterpret_cast<const uint32_t*>(a.vs + rowsV[4 * g4]), properties{alignment<4>});
                        }
                        vf = sd.template bit_cast_view<sycl::half>();
                    } else {
                        simd<uint32_t, 32> vo = (simd<uint32_t, 32>(rowsV) >> 1u) * 4u;
                        simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vs), vo);
                        simd<uint32_t, 32> shv = (simd<uint32_t, 32>(rowsV) & 1u) * 16u;
                        simd<uint16_t, 32> v16 = ((vd >> shv) & 0xffffu);
                        vf = v16.template bit_cast_view<sycl::half>();
                    }
                } else if constexpr (I4R_BITS > 0) {
                    constexpr uint32_t RB = (uint32_t) (HD * I4R_BITS / 8 + 4);
                    constexpr uint32_t SC_OFF = (uint32_t) (HD * I4R_BITS / 8);
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * RB + SC_OFF;
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vi4), vo);
                    simd<uint16_t, 32> v16 = (vd & 0xffffu);
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = simd<float, 32>(vh) * 0.5f;
                } else {
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * 8u + (uint32_t) ((t >> 1) * 4);
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vs), vo);
                    const uint32_t shv = (uint32_t) ((t & 1) * 16);
                    simd<uint16_t, 32> v16 = ((vd >> shv) & 0xffffu);
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = vh;
                }
                vf.merge(simd<float, 32>(0.0f), !okV);
                if constexpr (FAST_REG) {
                    const uint32_t s_st_off = S_OFF + (uint32_t) st * 1024u;
                    if constexpr (S4_POOL) {
                        const bool fastv = (rpack[0] & 0x40000000u) != 0u;
                        if (fastv) pv_hmajor_s4_u8_step<true>(a, O, s_st_off, vf, rowsV, t);
                        else pv_hmajor_s4_u8_step<false>(a, O, s_st_off, vf, rowsV, t);
                    } else if constexpr (I4R_BITS > 0) {
                        pv_hmajor_u8_step<false, I4R_BITS, FAST_1P>(a, O, s_st_off, vf, rowsV, t);
                    } else {
                        const bool fastv = (rpack[0] & 0x40000000u) != 0u;
                        if (fastv) pv_hmajor_u8_step<true, 0, FAST_1P>(a, O, s_st_off, vf, rowsV, t);
                        else pv_hmajor_u8_step<false, 0, FAST_1P>(a, O, s_st_off, vf, rowsV, t);
                    }
                } else if constexpr (I4R_BITS > 0) {
                    pv_step<false, PL, I4R_BITS, true>(a, O, lsum_unused, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vf, rowsV, t);
                } else {
                    const bool fastv = (rpack[0] & 0x40000000u) != 0u;
                    if (fastv) pv_step<true, PL, 0, true>(a, O, lsum_unused, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vf, rowsV, t);
                    else pv_step<false, PL, 0, true>(a, O, lsum_unused, m_new, S_OFF + (uint32_t) (32 * st) * 64u, vf, rowsV, t);
                }
            }
            m = m_new;
            barrier();
        }
        // ---- store outputs for live queries in this QG-query group
        if constexpr (EPI == 0) {
#pragma unroll
            for (int q_off = 0; q_off < QG; ++q_off) {
                const int qi = gq * QG + q_off;
                if (qi >= a.nq) break;
                float* outp = a.attn + ((size_t) qi * n_head + (size_t) kvh * GH) * HD + (ptrdiff_t) t * 64;
#pragma unroll
                for (int h_off = 0; h_off < GH; ++h_off) {
                    const int hh = q_off * GH + h_off;
                    const float lv = l[hh];
                    const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        simd<float, 16> v = O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16) * il;
                        esimd_exp::lsc_block_store<float, 16, esimd_exp::lsc_data_size::default_size,
                                                   esimd_exp::cache_hint::streaming, esimd_exp::cache_hint::uncached>(
                            outp + (size_t) h_off * HD + (ptrdiff_t) nt * 16, v);
                    }
                }
            }
        } else if constexpr (EPI == 1) {
            const bool g_bf16 = (a.epi_flags & 1) != 0;
            const bool i4r_inv = (a.epi_flags & 4) != 0;
            if (!i4r_inv) {
#pragma unroll
                for (int q_off = 0; q_off < QG; ++q_off) {
                    const int qi = gq * QG + q_off;
                    if (qi >= a.nq) break;
#pragma unroll
                    for (int h_off = 0; h_off < GH; ++h_off) {
                        const int hh = q_off * GH + h_off;
                        const float lv = l[hh];
                        const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                        const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                        simd<float, 64> v64;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            v64.template select<16, 1>(nt * 16) =
                                O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16) * il;
                        }
                        const simd<float, 64> g64 = load_qsa_gate64(a.q_gate, head_idx, t, g_bf16);
                        const simd<float, 64> gated = v64 / (1.0f + exp(-g64));
                        simd<sycl::half, 64> h64 = gated;
                        uint16_t* dst16 = a.out_f16 + head_idx * HD + (size_t) t * 64u;
                        block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst16),
                                                  h64.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                    }
                }
            } else {
                static_assert((GH & 1) == 0, "EPI==1 i4r_inv pairs adjacent query heads across 4 threads");
                const int my_p = t >> 1;
                const int my_half = t & 1;
                const simd<uint32_t, 128> i4r_s = i4r_sign_xor128(my_half);
#pragma unroll
                for (int q_off = 0; q_off < QG; ++q_off) {
                    const int qi = gq * QG + q_off;
                    if (qi >= a.nq) break;
#pragma unroll
                    for (int hp = 0; hp < GH; hp += 2) {
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int h_off = hp + p;
                            const int hh = q_off * GH + h_off;
                            const float lv = l[hh];
                            const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                            simd<float, 64> v64;
#pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                v64.template select<16, 1>(nt * 16) =
                                    O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16) * il;
                            }
                            slm_block_store<float, 64>(S_OFF + static_cast<uint32_t>(p * 256 + t * 64) * 4u, v64);
                        }
                        barrier();
                        simd<float, 128> blk = slm_block_load<float, 128>(S_OFF + static_cast<uint32_t>(t) * 512u);
                        fwht128_inplace(blk);
                        slm_block_store<float, 128>(S_OFF + static_cast<uint32_t>(t) * 512u, blk);
                        barrier();
                        const simd<float, 128> partner =
                            slm_block_load<float, 128>(S_OFF + static_cast<uint32_t>(t ^ 1) * 512u);
                        blk = ((my_half == 0) ? (blk + partner) : (partner - blk)) * 0.0625f;
                        {
                            simd<uint32_t, 128> bu = blk.template bit_cast_view<uint32_t>() ^ i4r_s;
                            blk = bu.template bit_cast_view<float>();
                        }
                        const int my_h = hp + my_p;
                        const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) my_h;
                        simd<float, 128> g128;
                        g128.template select<64, 1>(0) = load_qsa_gate64(a.q_gate, head_idx, my_half * 2, g_bf16);
                        g128.template select<64, 1>(64) = load_qsa_gate64(a.q_gate, head_idx, my_half * 2 + 1, g_bf16);
                        simd<sycl::half, 128> h128 = blk / (1.0f + exp(-g128));
                        uint16_t* dst16 = a.out_f16 + head_idx * HD + static_cast<size_t>(my_half) * 128u;
                        auto h32 = h128.template bit_cast_view<uint32_t>();
                        block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst16), h32.template select<32, 1>(0),
                                                  properties{alignment<16>});
                        block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst16) + 32,
                                                  h32.template select<32, 1>(32), properties{alignment<16>});
                        barrier();
                    }
                }
            }
        } else {
            static_assert((GH & 1) == 0, "EPI==2 pairs adjacent query heads across 4 threads");
            const bool g_bf16 = (a.epi_flags & 1) != 0;
            const bool rot128 = (a.epi_flags & 2) != 0;
            const bool i4r_inv = (a.epi_flags & 4) != 0;
            const bool rot256 = (a.epi_flags & 8) != 0;
            const bool zero_empty = (a.epi_flags & 16) != 0;
            const int my_p = t >> 1;
            const int my_half = t & 1;
            const simd<uint32_t, 128> i4r_s = i4r_inv ? i4r_sign_xor128(my_half) : simd<uint32_t, 128>(0u);
            // Reuse S_OFF (4 KiB in FAST_1P/FAST_2P) as a 2-head x 256-float (2 KiB) staging buffer so all 4 threads
            // transform and quantize one 128-element block each in parallel.
#pragma unroll
            for (int q_off = 0; q_off < QG; ++q_off) {
                const int qi = gq * QG + q_off;
                if (qi >= a.nq) break;
#pragma unroll
                for (int hp = 0; hp < GH; hp += 2) {
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int h_off = hp + p;
                        const int hh = q_off * GH + h_off;
                        const float lv = l[hh];
                        const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                        simd<float, 64> v64;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            v64.template select<16, 1>(nt * 16) =
                                O.template select<16, 1>(((hh >> 3) * 4 + nt) * 128 + (hh & 7) * 16) * il;
                        }
                        if (!i4r_inv) {
                            const size_t head_idx =
                                (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                            const simd<float, 64> g64 = load_qsa_gate64(a.q_gate, head_idx, t, g_bf16);
                            const simd<sycl::half, 64> h64 = v64 / (1.0f + exp(-g64));
                            v64 = h64;
                        }
                        slm_block_store<float, 64>(S_OFF + static_cast<uint32_t>(p * 256 + t * 64) * 4u, v64);
                    }
                    barrier();
                    simd<float, 128> blk = slm_block_load<float, 128>(S_OFF + static_cast<uint32_t>(t) * 512u);
                    const int my_h = hp + my_p;
                    const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) my_h;
                    if (i4r_inv) {
                        fwht128_inplace(blk);
                        slm_block_store<float, 128>(S_OFF + static_cast<uint32_t>(t) * 512u, blk);
                        barrier();
                        const simd<float, 128> partner =
                            slm_block_load<float, 128>(S_OFF + static_cast<uint32_t>(t ^ 1) * 512u);
                        blk = ((my_half == 0) ? (blk + partner) : (partner - blk)) * 0.0625f;
                        {
                            simd<uint32_t, 128> bu = blk.template bit_cast_view<uint32_t>() ^ i4r_s;
                            blk = bu.template bit_cast_view<float>();
                        }
                        simd<float, 128> g128;
                        g128.template select<64, 1>(0) = load_qsa_gate64(a.q_gate, head_idx, my_half * 2, g_bf16);
                        g128.template select<64, 1>(64) = load_qsa_gate64(a.q_gate, head_idx, my_half * 2 + 1, g_bf16);
                        const simd<sycl::half, 128> h128 = blk / (1.0f + exp(-g128));
                        blk = h128;
                    }
                    if (rot128 || rot256) {
                        const size_t col0 =
                            static_cast<size_t>(kvh * GH + my_h) * 256u + static_cast<size_t>(my_half) * 128u;
                        if (a.xform_smooth_inv != nullptr) {
                            simd<float, 128> sm128;
                            sm128.template select<64, 1>(0) =
                                block_load<float, 64>(a.xform_smooth_inv + col0, properties{alignment<16>});
                            sm128.template select<64, 1>(64) =
                                block_load<float, 64>(a.xform_smooth_inv + col0 + 64u, properties{alignment<16>});
                            blk = blk * sm128;
                        }
                        if (a.xform_sign != nullptr) {
                            const auto* sp32 = reinterpret_cast<const uint32_t*>(a.xform_sign + (col0 >> 3));
                            const simd<uint32_t, 32> bit_pos(0u, 1u);
                            simd<uint32_t, 128> s_xor;
#pragma unroll
                            for (int q32 = 0; q32 < 4; ++q32) {
                                s_xor.template select<32, 1>(q32 * 32) =
                                    ((simd<uint32_t, 32>(sp32[q32]) >> bit_pos) & 1u) << 31u;
                            }
                            simd<uint32_t, 128> bu = blk.template bit_cast_view<uint32_t>() ^ s_xor;
                            blk = bu.template bit_cast_view<float>();
                        }
                        fwht128_inplace(blk);
                        if (rot256) {
                            barrier();
                            slm_block_store<float, 128>(S_OFF + static_cast<uint32_t>(t) * 512u, blk);
                            barrier();
                            const simd<float, 128> p2 =
                                slm_block_load<float, 128>(S_OFF + static_cast<uint32_t>(t ^ 1) * 512u);
                            blk = (my_half == 0) ? (blk + p2) : (p2 - blk);
                        }
                        if (a.act_scale != 1.0f) blk = blk * a.act_scale;
                    }
                    const float amax = hmax<float>(abs(blk));
                    const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (zero_empty ? 0.0f : 1.0f);
                    const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                    simd<float, 128> qf = max(min(rnde<float>(blk * inv), simd<float, 128>(127.0f)),
                                              simd<float, 128>(-127.0f));
                    simd<int32_t, 128> qi32 = qf;
                    simd<int8_t, 128> q8 = qi32;
                    int8_t* dst_q = a.out_xq + head_idx * HD + static_cast<size_t>(my_half) * 128u;
                    block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst_q),
                                              q8.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                    a.out_xs[head_idx * 2u + static_cast<size_t>(my_half)] = sc;
                    barrier();
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


template <int QL, int PL, int I4R_BITS, int GH, int QG, int EPI = 0>
sycl::event launch_gqa_union(sycl::queue& q, const Args& a, int64_t groups) {
    using K = EsimdGqaUnionAttn<QL, PL, I4R_BITS, GH, QG, EPI>;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) a.nkv, (size_t) groups, (size_t) NTH),
                                         sycl::range<3>(1, 1, NTH)),
                       K{a});
    });
}

// ---- Intel Xe1 (SIMD8 8x8x32 INT8 / 8x8x16 FP16 DPAS, 128 GRF, 0 B spill, 1D LSC only, <= 32 KiB SLM) ----
// 1 WG = 16 threads = (h_half = 0..1: 8 heads) x (dim_t = 0..7: 32 output dims). Each thread keeps only
// 8 heads x 32 dims = 256 floats (32 GRFs) of output accumulator O so peak stays well below 128 GRFs (0 B spill).
#if STRATA_ESIMD_BODY
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 64> dpas8_xe1(const simd<int, 64>& acc, const simd<int, 64>& b,
                                                                    const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 64> dpas8_xe1_s8_u8(const simd<int, 64>& acc,
                                                                          const simd<int, 64>& b_s8,
                                                                          const simd<int, 64>& a_u8) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::u8>(acc, b_s8,
                                                                                                         a_u8);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 64> dpas8_xe1_u8_s8(const simd<int, 64>& acc,
                                                                          const simd<int, 64>& b_u8,
                                                                          const simd<int, 64>& a_s8) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::u8, xmx::dpas_argument_type::s8>(acc, b_u8,
                                                                                                         a_s8);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 64> dpas_f16_xe1(const simd<float, 64>& acc,
                                                                         const simd<sycl::half, 128>& b,
                                                                         const simd<sycl::half, 128>& a) {
    return xmx::dpas<8, 8, float, float, sycl::half, sycl::half, xmx::dpas_argument_type::fp16,
                     xmx::dpas_argument_type::fp16>(acc, b, a);
}

template <int N>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, N> f16_to_f32_exact_attn(simd<sycl::half, N> h) {
    const simd<uint16_t, N> h16 = h.template bit_cast_view<uint16_t>();
    const simd<uint32_t, N> hu = h16;
    const simd<uint32_t, N> sign = (hu & 0x8000u) << 16u;
    const simd<uint32_t, N> exp = (hu >> 10u) & 0x1Fu;
    const simd<uint32_t, N> mant = hu & 0x03FFu;
    const simd<uint32_t, N> f_norm = sign | ((exp + 112u) << 23u) | (mant << 13u);
    const simd<uint32_t, N> f_inf = sign | 0x7F800000u | (mant << 13u);
    simd<float, N> sub_f = simd<float, N>(mant) * 5.9604644775390625e-8f;
    const simd<uint32_t, N> f_sub = sign | sub_f.template bit_cast_view<uint32_t>();
    simd<uint32_t, N> out = f_norm;
    out.merge(f_inf, exp == 31u);
    out.merge(f_sub, exp == 0u);
    return out.template bit_cast_view<float>();
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 16> cell_rows16(const int32_t* idsb, const int32_t* pt,
                                                                      int c_first, int n, int kvh, int nkv, int pshift,
                                                                      int pmask, int fallback) {
    simd<uint32_t, 16> lane(0, 1);
    simd<int, 16> pos = simd<int, 16>(c_first) + simd<int, 16>(lane);
    simd_mask<16> ok = pos < n;
    simd<int, 16> cell = gather<int, 16>(idsb, lane * 4u, ok, simd<int, 16>(0));
    simd<uint32_t, 16> poff = simd<uint32_t, 16>(cell >> pshift) * 4u;
    simd<int, 16> page = gather<int, 16>(pt, poff, ok, simd<int, 16>(0));
    simd<int, 16> rows = ((page * nkv + kvh) << pshift) + (cell & pmask);
    rows.merge(simd<int, 16>(fallback), !ok);
    return rows;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 32> load_qsa_gate32(const void* q_gate, size_t head_idx,
                                                                            int dim_t, bool gate_bf16) {
    const size_t off = head_idx * 512u + 256u + static_cast<size_t>(dim_t) * 32u;
    if (gate_bf16) {
        const auto* gp = static_cast<const uint16_t*>(q_gate) + off;
        simd<uint32_t, 16> raw =
            block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(gp), properties{alignment<16>});
        simd<uint16_t, 32> g16 = raw.template bit_cast_view<uint16_t>();
        simd<uint32_t, 32> g32 = simd<uint32_t, 32>(g16) << 16u;
        return g32.template bit_cast_view<float>();
    }
    const auto* gp = static_cast<const float*>(q_gate) + off;
    return block_load<float, 32>(gp, properties{alignment<16>});
}

// 1D LSC unpack of 16 dims [d0, d0+16) of 32 V rows packed four cells to a dword ([k4=0..7][16 cols]).
template <int I4R_BITS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void v_tile16_xe1(const Args& a, const simd<int, 32>& rowsV, int d0,
                                                              simd<int, 128>& vt) {
#pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
        simd<int, 16> w;
        if constexpr (I4R_BITS > 0) {
            constexpr int RB = HD * I4R_BITS / 8 + 4;
            const int chunk4 = d0 / 16;
            auto wb = w.template bit_cast_view<int8_t>();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* rp = a.vi4 + (size_t) rowsV[4 * k4 + j] * (size_t) RB;
                simd<int8_t, 16> q16;
                if constexpr (I4R_BITS == 4) {
                    simd<uint8_t, 8> lb = block_load<uint8_t, 8>(rp + d0 / 2);
                    simd<uint8_t, 8> u0 = lb & (uint8_t) 15u;
                    simd<uint8_t, 8> u1 = lb >> (uint8_t) 4u;
                    q16.template select<8, 2>(0) = simd<int8_t, 8>((u0 ^ (uint8_t) 8u) << (uint8_t) 1u) - (int8_t) 15;
                    q16.template select<8, 2>(1) = simd<int8_t, 8>((u1 ^ (uint8_t) 8u) << (uint8_t) 1u) - (int8_t) 15;
                } else {
                    simd<int8_t, 64> q64 = unpack_i4r_64<6>(rp, (chunk4 & ~3));
                    q16 = q64.template select<16, 1>((chunk4 & 3) * 16);
                }
                wb.template select<16, 4>(j) = q16;
            }
        } else {
            auto wb = w.template bit_cast_view<uint8_t>();
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t r = (size_t) rowsV[4 * k4 + j];
                simd<uint32_t, 4> vw = block_load<uint32_t, 4>(
                    reinterpret_cast<const uint32_t*>(a.vq + r * HD + (ptrdiff_t) d0),
                    properties{alignment<16>});
                wb.template select<16, 4>(j) = vw.template bit_cast_view<uint8_t>();
            }
        }
        vt.template select<16, 1>(16 * k4) = w;
    }
}
#endif

// Xe1 128-GRF single-query selection attention (G=12, HD=256, INT8 / i4r / i6r pools, 1D LSC only).
// 16 threads/WG split the 256 output dims into 16 dims/thread (dim_t=0..15) while holding all 12 heads (2x8)
// in 32 GRFs (O[2][2]), so every K row and V tile is loaded ONCE per WG (2x K/V reuse in registers, 0 B spill).
template <int QL, int PL, int I4R_BITS = 0>
struct EsimdAttnXe1 {
    static constexpr int NTH_XE1 = 16;
    static constexpr uint32_t QT_OFF_XE1 = 0u;
    static constexpr uint32_t S_OFF_XE1 = 16u * (uint32_t) QL * 256u;
    static constexpr uint32_t M_OFF_XE1 = S_OFF_XE1 + 8192u;   // [16 dim_t][16 heads] float = 1024 B
    static constexpr uint32_t L_OFF_XE1 = M_OFF_XE1 + 1024u;   // [16 dim_t][16 heads] float = 1024 B
    static constexpr uint32_t R_OFF_XE1 = L_OFF_XE1 + 1024u;   // [128 cells] int = 512 B
    static constexpr uint32_t SLM_BYTES = R_OFF_XE1 + 512u;    // 23,040 B (QL=3), 18,944 B (QL=2)
    static constexpr float COEF0Q = QL == 2 ? 254.0f : 64516.0f;
    static constexpr float COEF0P = PL == 2 ? 254.0f : 64516.0f;
    Args a;

    void operator()(sycl::nd_item<3> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int kvh = (int) ndi.get_group(0), qi = (int) ndi.get_group(1), tid = (int) ndi.get_local_id(2);
        const int n_head = a.nkv * G;
        const int n = a.steps[(size_t) qi * kStepCount + kStepWidth];
        const int32_t* idsb = a.ids + (size_t) qi * a.cap;
        const float* qp = a.q + ((size_t) qi * n_head + (size_t) kvh * G) * HD;

        // Quantize Q into QT_OFF_XE1 ([2 h_half][8 k32][QL][64 int]): tid = h_half*8 + k32
        simd<float, 16> sqv = 0.0f;
        {
            const int q_hh = tid >> 3;
            const int q_k32 = tid & 7;
            simd<int, 64> bq[QL];
#pragma unroll
            for (int lv = 0; lv < QL; ++lv) bq[lv] = 0;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int hh = q_hh * 8 + h;
                if (hh < G) {
                    const float* row = qp + (size_t) hh * HD;
                    simd<float, 64> r0 = block_load<float, 64>(row, properties{alignment<64>});
                    simd<float, 64> r1 = block_load<float, 64>(row + 64, properties{alignment<64>});
                    simd<float, 64> r2 = block_load<float, 64>(row + 128, properties{alignment<64>});
                    simd<float, 64> r3 = block_load<float, 64>(row + 192, properties{alignment<64>});
                    const float amax = hmax<float>(max(max(abs(r0), abs(r1)), max(abs(r2), abs(r3))));
                    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                    if (q_k32 == 0) slm_scalar_store<float>(M_OFF_XE1 + (uint32_t) hh * 4u, amax * (1.0f / 127.0f));
                    simd<float, 32> mine = block_load<float, 32>(row + (size_t) q_k32 * 32u, properties{alignment<32>});
                    simd<int8_t, 32> qb[QL];
                    split_lv<32, QL>(mine * inv, qb);
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) {
                        simd<int, 8> qd = qb[lv].template bit_cast_view<int>();
                        bq[lv].template select<8, 8>(h) = qd;
                    }
                } else if (q_k32 == 0) {
                    slm_scalar_store<float>(M_OFF_XE1 + (uint32_t) hh * 4u, 0.0f);
                }
            }
            const uint32_t q_base = QT_OFF_XE1 + (uint32_t) tid * (uint32_t) QL * 256u;
#pragma unroll
            for (int lv = 0; lv < QL; ++lv) slm_block_store<int, 64>(q_base + (uint32_t) lv * 256u, bq[lv]);
        }
        barrier();
        sqv = slm_block_load<float, 16>(M_OFF_XE1);
        const simd<float, 8> cscale0 = sqv.template select<8, 1>(0) * (a.scale_log2 / COEF0Q);
        const simd<float, 8> cscale1 = sqv.template select<8, 1>(8) * (a.scale_log2 / COEF0Q);

        int fallback = 0;
        if (n > 0) {
            const int c = idsb[0];
            fallback = ((a.pt[c >> a.pshift] * a.nkv + kvh) << a.pshift) + (c & a.pmask);
        }

        // O[hh][sub]: 2 head-halves x 2 8-dim sub-tiles x (8 heads x 8 dims) = 256 floats = 32 GRFs
        simd<float, 256> O = 0.0f;
        simd<float, 16> m = -INFINITY, l = 0.0f;
        const uint32_t q_base0 = QT_OFF_XE1;
        const uint32_t q_base1 = QT_OFF_XE1 + 8u * (uint32_t) QL * 256u;

        for (int c0 = 0; c0 < n; c0 += SS) {
            const int pos0 = c0 + 8 * tid;
            simd<int, 8> r8;
            {
                simd<uint32_t, 8> lane(0, 1);
                simd<int, 8> pos = simd<int, 8>(pos0) + simd<int, 8>(lane);
                simd_mask<8> ok = pos < n;
                simd<int, 8> cell = gather<int, 8>(idsb + pos0, lane * 4u, ok, simd<int, 8>(0));
                simd<uint32_t, 8> poff = simd<uint32_t, 8>(cell >> a.pshift) * 4u;
                simd<int, 8> page = gather<int, 8>(a.pt, poff, ok, simd<int, 8>(0));
                r8 = ((page * a.nkv + kvh) << a.pshift) + (cell & a.pmask);
                r8.merge(simd<int, 8>(fallback), !ok);
            }
            slm_block_store<int, 8>(R_OFF_XE1 + (uint32_t) tid * 32u, r8);

            simd<float, 64> sacc0 = 0.0f, sacc1 = 0.0f;
            if constexpr (I4R_BITS > 0) {
                constexpr int RB = HD * I4R_BITS / 8 + 4, SC_OFF = HD * I4R_BITS / 8;
                simd<int, 64> acc0[QL], acc1[QL];
#pragma unroll
                for (int lv = 0; lv < QL; ++lv) { acc0[lv] = 0; acc1[lv] = 0; }
                float ksf[8];
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const uint8_t* rp = a.ki4 + (size_t) r8[jj] * (size_t) RB;
                    const uint16_t sb = *reinterpret_cast<const uint16_t*>(rp + SC_OFF);
                    ksf[jj] = 0.5f * (float) sycl::bit_cast<sycl::half>(sb);
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    simd<int, 64> A0, A1;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const uint8_t* rp = a.ki4 + (size_t) r8[jj] * (size_t) RB;
                        simd<int8_t, 64> q64 = unpack_i4r_64<I4R_BITS>(rp, g * 4);
                        auto q16 = q64.template bit_cast_view<int>();
                        A0.template select<8, 1>(8 * jj) = q16.template select<8, 1>(0);
                        A1.template select<8, 1>(8 * jj) = q16.template select<8, 1>(8);
                    }
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) {
                        const simd<int, 64> b00 = slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * QL + lv) * 256u);
                        const simd<int, 64> b10 = slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * QL + lv) * 256u);
                        acc0[lv] = dpas8_xe1(dpas8_xe1(acc0[lv], b00, A0), b10, A1);
                        const simd<int, 64> b01 = slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * QL + lv) * 256u);
                        const simd<int, 64> b11 = slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * QL + lv) * 256u);
                        acc1[lv] = dpas8_xe1(dpas8_xe1(acc1[lv], b01, A0), b11, A1);
                    }
                }
                simd<float, 64> tf0 = 0.0f, tf1 = 0.0f;
                if constexpr (QL == 2) {
                    tf0 = simd<int, 64>(acc0[0] * 254 + acc0[1]);
                    tf1 = simd<int, 64>(acc1[0] * 254 + acc1[1]);
                } else {
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) {
                        tf0 += simd<float, 64>(acc0[lv]) * level_coef<QL>(lv);
                        tf1 += simd<float, 64>(acc1[lv]) * level_coef<QL>(lv);
                    }
                }
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    sacc0.template select<8, 1>(8 * jj) = tf0.template select<8, 1>(8 * jj) * (cscale0 * ksf[jj]);
                    sacc1.template select<8, 1>(8 * jj) = tf1.template select<8, 1>(8 * jj) * (cscale1 * ksf[jj]);
                }
            } else {
                simd<uint32_t, 16> so;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    so[2 * jj] = (uint32_t) r8[jj] * 8u;
                    so[2 * jj + 1] = (uint32_t) r8[jj] * 8u + 4u;
                }
                simd<uint32_t, 16> sd = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(a.ks), so);
                simd<float, 32> ksf = sd.template bit_cast_view<sycl::half>();
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    simd<int, 64> A0, A1;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const size_t r = (size_t) r8[jj];
                        simd<int, 16> row16 = block_load<int, 16>(
                            reinterpret_cast<const int*>(a.kq) + r * 64 + (size_t) g * 16u,
                            properties{alignment<64>});
                        A0.template select<8, 1>(8 * jj) = row16.template select<8, 1>(0);
                        A1.template select<8, 1>(8 * jj) = row16.template select<8, 1>(8);
                    }
                    const simd<int, 64> z = 0;
                    simd<float, 64> tf0 = 0.0f, tf1 = 0.0f;
                    if constexpr (QL == 2) {
                        const simd<int, 64> a00 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        const simd<int, 64> a01 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        tf0 = simd<int, 64>(a00 * 254 + a01);
                        const simd<int, 64> a10 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        const simd<int, 64> a11 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        tf1 = simd<int, 64>(a10 * 254 + a11);
                    } else {
#pragma unroll
                        for (int lv = 0; lv < QL; ++lv) {
                            const simd<int, 64> b00 = slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * QL + lv) * 256u);
                            const simd<int, 64> b10 = slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * QL + lv) * 256u);
                            tf0 += simd<float, 64>(dpas8_xe1(dpas8_xe1(z, b00, A0), b10, A1)) * level_coef<QL>(lv);
                            const simd<int, 64> b01 = slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * QL + lv) * 256u);
                            const simd<int, 64> b11 = slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * QL + lv) * 256u);
                            tf1 += simd<float, 64>(dpas8_xe1(dpas8_xe1(z, b01, A0), b11, A1)) * level_coef<QL>(lv);
                        }
                    }
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const float ksc = ksf[4 * jj + g];
                        sacc0.template select<8, 1>(8 * jj) += tf0.template select<8, 1>(8 * jj) * ksc;
                        sacc1.template select<8, 1>(8 * jj) += tf1.template select<8, 1>(8 * jj) * ksc;
                    }
                }
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    sacc0.template select<8, 1>(8 * jj) *= cscale0;
                    sacc1.template select<8, 1>(8 * jj) *= cscale1;
                }
            }

            simd<float, 16> mx_loc = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                simd<float, 16> row;
                row.template select<8, 1>(0) = sacc0.template select<8, 1>(8 * jj);
                row.template select<8, 1>(8) = sacc1.template select<8, 1>(8 * jj);
                if (pos0 + jj >= n) row = -INFINITY;
                mx_loc = max(mx_loc, row);
                slm_block_store<float, 16>(S_OFF_XE1 + (uint32_t) (8 * tid + jj) * 64u, row);
            }
            slm_block_store<float, 16>(M_OFF_XE1 + (uint32_t) tid * 64u, mx_loc);
            barrier();

            simd<float, 16> mx = -INFINITY;
#pragma unroll
            for (int w = 0; w < 16; ++w) mx = max(mx, slm_block_load<float, 16>(M_OFF_XE1 + (uint32_t) w * 64u));
            simd<float, 16> m_new = max(m, mx);
            if ((m_new > m).any()) {
                const simd<float, 16> alpha = exp2(m - m_new);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const float av = alpha[hh * 8 + h];
                        O.template select<8, 1>((hh * 2 + 0) * 64 + h * 8) *= av;
                        O.template select<8, 1>((hh * 2 + 1) * 64 + h * 8) *= av;
                    }
                }
                l *= alpha;
            }
            simd<float, 16> lsum_loc = 0.0f;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const uint32_t off = S_OFF_XE1 + (uint32_t) (8 * tid + jj) * 64u;
                const simd<float, 16> p = exp2(slm_block_load<float, 16>(off) - m_new);
                lsum_loc += p;
                slm_block_store<float, 16>(off, p);
            }
            slm_block_store<float, 16>(L_OFF_XE1 + (uint32_t) tid * 64u, lsum_loc);
            barrier();
            simd<float, 16> lsum = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) lsum += slm_block_load<float, 16>(L_OFF_XE1 + (uint32_t) w * 64u);
            l += lsum;

            const int v_grp = tid >> 2;
            const uint32_t shv = (uint32_t) ((v_grp & 1) * 16);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const simd<int, 32> rowsV = slm_block_load<int, 32>(R_OFF_XE1 + (uint32_t) st * 128u);
                simd<float, 32> vf;
                if constexpr (I4R_BITS > 0) {
                    constexpr uint32_t RB = (uint32_t) (HD * I4R_BITS / 8 + 4);
                    constexpr uint32_t SC_OFF = (uint32_t) (HD * I4R_BITS / 8);
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * RB + SC_OFF;
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vi4), vo);
                    simd<uint16_t, 32> v16 = vd & 0xffffu;
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = simd<float, 32>(vh) * 0.5f;
                } else {
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * 8u + (uint32_t) ((v_grp >> 1) * 4);
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vs), vo);
                    simd<uint16_t, 32> v16 = (vd >> shv) & 0xffffu;
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = vh;
                }
                simd<uint32_t, 32> lane(0, 1);
                simd_mask<32> ok = (simd<int, 32>(c0 + 32 * st) + simd<int, 32>(lane)) < n;
                vf.merge(simd<float, 32>(0.0f), !ok);

                // Load V [32 cells x 16 dims] ONCE and reuse across both head halves (hh=0,1)
                simd<int, 128> vt;
                v_tile16_xe1<I4R_BITS>(a, rowsV, tid * 16, vt);
                simd<int, 64> B0, B1;
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    B0.template select<8, 1>(8 * k4) = vt.template select<8, 1>(16 * k4 + 0);
                    B1.template select<8, 1>(8 * k4) = vt.template select<8, 1>(16 * k4 + 8);
                }

#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    simd<float, 8> osv;
                    simd<int, 64> aq[PL];
                    {
                        simd<float, 8> prow[32];
                        simd<float, 8> pm = 0.0f;
                        const uint32_t s_row0 = S_OFF_XE1 + (uint32_t) (32 * st) * 64u + (uint32_t) hh * 32u;
#pragma unroll
                        for (int c = 0; c < 32; ++c) {
                            prow[c] = slm_block_load<float, 8>(s_row0 + (uint32_t) c * 64u) * (float) vf[c];
                            pm = max(pm, prow[c]);
                        }
                        simd<float, 8> pinv = 127.0f / pm;
                        pinv.merge(simd<float, 8>(0.0f), pm <= 0.0f);
                        osv = pm * (1.0f / (127.0f * COEF0P));
#pragma unroll
                        for (int c4 = 0; c4 < 8; ++c4) {
                            simd<int8_t, 8> pb0[PL], pb1[PL], pb2[PL], pb3[PL];
                            split_lv<8, PL>(prow[4 * c4 + 0] * pinv, pb0);
                            split_lv<8, PL>(prow[4 * c4 + 1] * pinv, pb1);
                            split_lv<8, PL>(prow[4 * c4 + 2] * pinv, pb2);
                            split_lv<8, PL>(prow[4 * c4 + 3] * pinv, pb3);
#pragma unroll
                            for (int lv = 0; lv < PL; ++lv) {
                                const simd<uint32_t, 8> u0 = simd<uint32_t, 8>(pb0[lv].template bit_cast_view<uint8_t>());
                                const simd<uint32_t, 8> u1 = simd<uint32_t, 8>(pb1[lv].template bit_cast_view<uint8_t>());
                                const simd<uint32_t, 8> u2 = simd<uint32_t, 8>(pb2[lv].template bit_cast_view<uint8_t>());
                                const simd<uint32_t, 8> u3 = simd<uint32_t, 8>(pb3[lv].template bit_cast_view<uint8_t>());
                                simd<uint32_t, 8> w = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
                                aq[lv].template select<8, 8>(c4) = w.template bit_cast_view<int>();
                            }
                        }
                    }
                    const simd<int, 64> z = 0;
                    simd<float, 64> f0 = 0.0f, f1 = 0.0f;
                    if constexpr (PL == 2) {
                        f0 = simd<int, 64>(dpas8_xe1(z, B0, aq[0]) * 254 + dpas8_xe1(z, B0, aq[1]));
                        f1 = simd<int, 64>(dpas8_xe1(z, B1, aq[0]) * 254 + dpas8_xe1(z, B1, aq[1]));
                    } else {
#pragma unroll
                        for (int lv = 0; lv < PL; ++lv) {
                            f0 += simd<float, 64>(dpas8_xe1(z, B0, aq[lv])) * level_coef<PL>(lv);
                            f1 += simd<float, 64>(dpas8_xe1(z, B1, aq[lv])) * level_coef<PL>(lv);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float s = osv[i];
                        O.template select<8, 1>((hh * 2 + 0) * 64 + 8 * i) += f0.template select<8, 1>(8 * i) * s;
                        O.template select<8, 1>((hh * 2 + 1) * 64 + 8 * i) += f1.template select<8, 1>(8 * i) * s;
                    }
                }
            }
            m = m_new;
            barrier();
        }

        float* outp = a.attn + ((size_t) qi * n_head + (size_t) kvh * G) * HD + (ptrdiff_t) tid * 16;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int hi = hh * 8 + h;
                if (hi >= G) break;
                const float lv = l[hi];
                const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                simd<float, 16> v;
                v.template select<8, 1>(0) = O.template select<8, 1>((hh * 2 + 0) * 64 + h * 8) * il;
                v.template select<8, 1>(8) = O.template select<8, 1>((hh * 2 + 1) * 64 + h * 8) * il;
                block_store<float, 16>(outp + (size_t) hi * HD, v, properties{alignment<64>});
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template <int QL, int PL, int I4R_BITS = 0>
sycl::event launch_xe1(sycl::queue& q, const Args& a, int64_t n_q) {
    using K = EsimdAttnXe1<QL, PL, I4R_BITS>;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) a.nkv, (size_t) n_q, (size_t) K::NTH_XE1),
                                         sycl::range<3>(1, 1, K::NTH_XE1)),
                       K{a});
    });
}

// Xe1 128-GRF GQA-4/6/8 union attention (FAST_2P 2-byte-plane s8+u8 Q.K & u8+u8 P.V + QsaAttnEpilogue fusion).
// 16 threads/WG split the 256 output dims into 16 dims/thread while holding all ACTIVE <= 16 heads (2x8) in 32 GRFs,
// eliminating duplicate K/V loads across head halves (2x K/V reuse in registers, 14.5 KiB SLM, 0 B spill).
template <int QL, int PL, int I4R_BITS, int GH, int QG, int EPI = 0>
struct EsimdGqaUnionAttnXe1 {
    static_assert(GH * QG <= 16 && ((GH * QG) & 1) == 0);
    static constexpr int NTH_XE1 = 16;
    static constexpr int ACTIVE = GH * QG;
    static constexpr bool FAST_2P = (QL == 2 && PL == 2);
    static constexpr uint32_t QT_OFF_XE1 = 0u;
    static constexpr uint32_t S_OFF_XE1 = 16u * (uint32_t) QL * 256u;
    static constexpr uint32_t S_BYTES_XE1 = FAST_2P ? 4096u : 8192u;
    static constexpr uint32_t M_OFF_XE1 = S_OFF_XE1 + S_BYTES_XE1;   // 1024 B
    static constexpr uint32_t L_OFF_XE1 = M_OFF_XE1 + 1024u;         // 1024 B
    static constexpr uint32_t R_OFF_XE1 = L_OFF_XE1 + 1024u;         // 512 B
    static constexpr uint32_t SLM_BYTES = R_OFF_XE1 + 512u;          // 14,848 B (FAST_2P), 23,040 B (3-level)
    static constexpr float COEF0Q = FAST_2P ? 256.0f : (QL == 2 ? 254.0f : 64516.0f);
    static constexpr float COEF0P = PL == 2 ? 254.0f : 64516.0f;
    static constexpr float M_FLOOR = -1.0e30f;
    Args a;

    void operator()(sycl::nd_item<3> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int kvh = (int) ndi.get_group(0), gq = (int) ndi.get_group(1), tid = (int) ndi.get_local_id(2);
        const int n_head = a.nkv * GH;
        const int U = a.ucnt[gq];
        const int32_t* idsb = a.ids + (size_t) gq * a.cap;
        const uint8_t* mb = a.masks + (size_t) gq * a.cap;

        simd<uint32_t, 16> qshift;
#pragma unroll
        for (int hh = 0; hh < 16; ++hh) qshift[hh] = hh < ACTIVE ? (uint32_t) (hh / GH) : 31u;

        // Quantize Q into QT_OFF_XE1 ([2 h_half][8 k32][QL][64 int]): tid = q_hh*8 + q_k32
        {
            const int q_hh = tid >> 3;
            const int q_k32 = tid & 7;
            simd<int, 64> bq[QL];
#pragma unroll
            for (int lv = 0; lv < QL; ++lv) bq[lv] = 0;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int hh = q_hh * 8 + h;
                if (hh < ACTIVE) {
                    const int q_off = hh / GH, h_off = hh % GH;
                    const int qi = gq * QG + q_off;
                    const int q_src = qi < a.nq ? qi : a.nq - 1;
                    const float* row = a.q + ((size_t) q_src * n_head + (size_t) kvh * GH + (size_t) h_off) * HD;
                    simd<float, 64> r0 = block_load<float, 64>(row, properties{alignment<64>});
                    simd<float, 64> r1 = block_load<float, 64>(row + 64, properties{alignment<64>});
                    simd<float, 64> r2 = block_load<float, 64>(row + 128, properties{alignment<64>});
                    simd<float, 64> r3 = block_load<float, 64>(row + 192, properties{alignment<64>});
                    const float amax = hmax<float>(max(max(abs(r0), abs(r1)), max(abs(r2), abs(r3))));
                    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                    if (q_k32 == 0) slm_scalar_store<float>(M_OFF_XE1 + (uint32_t) hh * 4u, amax * (1.0f / 127.0f));
                    simd<float, 32> mine = block_load<float, 32>(row + (size_t) q_k32 * 32u, properties{alignment<32>});
                    if constexpr (FAST_2P) {
                        simd<int16_t, 32> q16 = rnde<float>(mine * (inv * 256.0f));
                        auto qb = q16.template bit_cast_view<uint8_t>();
                        simd<uint8_t, 32> lo = qb.template select<32, 2>(0);
                        simd<uint8_t, 32> hi = qb.template select<32, 2>(1);
                        bq[0].template select<8, 8>(h) = hi.template bit_cast_view<int>();
                        bq[1].template select<8, 8>(h) = lo.template bit_cast_view<int>();
                    } else {
                        simd<int8_t, 32> qb[QL];
                        split_lv<32, QL>(mine * inv, qb);
#pragma unroll
                        for (int lv = 0; lv < QL; ++lv)
                            bq[lv].template select<8, 8>(h) = qb[lv].template bit_cast_view<int>();
                    }
                } else if (q_k32 == 0) {
                    slm_scalar_store<float>(M_OFF_XE1 + (uint32_t) hh * 4u, 0.0f);
                }
            }
            const uint32_t q_base = QT_OFF_XE1 + (uint32_t) tid * (uint32_t) QL * 256u;
#pragma unroll
            for (int lv = 0; lv < QL; ++lv) slm_block_store<int, 64>(q_base + (uint32_t) lv * 256u, bq[lv]);
        }
        barrier();
        simd<float, 16> sqv = slm_block_load<float, 16>(M_OFF_XE1);
        const simd<float, 8> cscale0 = sqv.template select<8, 1>(0) * (a.scale_log2 / COEF0Q);
        const simd<float, 8> cscale1 = sqv.template select<8, 1>(8) * (a.scale_log2 / COEF0Q);

        int fallback = 0;
        if (U > 0) {
            const int c = idsb[0];
            const int page = a.pt[c >> a.pshift];
            if (page >= 0) fallback = ((page * a.nkv + kvh) << a.pshift) + (c & a.pmask);
        }

        simd<float, 256> O = 0.0f;
        simd<float, 16> m = M_FLOOR, l = 0.0f;
        const uint32_t q_base0 = QT_OFF_XE1;
        const uint32_t q_base1 = QT_OFF_XE1 + 8u * (uint32_t) QL * 256u;

        for (int c0 = 0; c0 < U; c0 += SS) {
            simd_mask<8> okK;
            simd<int, 8> r8 =
                union_rows<8>(idsb, a.pt, c0 + 8 * tid, U, kvh, a.nkv, a.pshift, a.pmask, fallback, okK);
            simd<uint8_t, 8> mb_vec = 0;
            {
                const int mbase = c0 + 8 * tid;
                if (mbase + 8 <= U && ((reinterpret_cast<uintptr_t>(mb + mbase) & 3u) == 0u)) {
                    simd<uint32_t, 2> m2 = block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(mb + mbase),
                                                                   properties{alignment<4>});
                    mb_vec = m2.template bit_cast_view<uint8_t>();
                } else {
                    for (int i = 0; i < 8; ++i)
                        if (mbase + i < U) mb_vec[i] = mb[mbase + i];
                }
                mb_vec.merge(uint8_t(0), !okK);
            }
            {
                simd<uint32_t, 8> rpack = r8.template bit_cast_view<uint32_t>();
                rpack.merge(rpack | 0x80000000u, (!okK) | (mb_vec == uint8_t(0)));
                slm_block_store<uint32_t, 8>(R_OFF_XE1 + (uint32_t) tid * 32u, rpack);
            }

            simd<float, 64> sacc0 = 0.0f, sacc1 = 0.0f;
            if constexpr (I4R_BITS > 0) {
                constexpr int RB = HD * I4R_BITS / 8 + 4, SC_OFF = HD * I4R_BITS / 8;
                simd<int, 64> acc0[QL], acc1[QL];
#pragma unroll
                for (int lv = 0; lv < QL; ++lv) { acc0[lv] = 0; acc1[lv] = 0; }
                float ksf[8];
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const uint8_t* rp = a.ki4 + (size_t) r8[jj] * (size_t) RB;
                    const uint16_t sb = *reinterpret_cast<const uint16_t*>(rp + SC_OFF);
                    ksf[jj] = 0.5f * (float) sycl::bit_cast<sycl::half>(sb);
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    simd<int, 64> A0, A1;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const uint8_t* rp = a.ki4 + (size_t) r8[jj] * (size_t) RB;
                        simd<int8_t, 64> q64 = unpack_i4r_64<I4R_BITS>(rp, g * 4);
                        auto q16 = q64.template bit_cast_view<int>();
                        A0.template select<8, 1>(8 * jj) = q16.template select<8, 1>(0);
                        A1.template select<8, 1>(8 * jj) = q16.template select<8, 1>(8);
                    }
                    if constexpr (FAST_2P) {
                        acc0[0] = dpas8_xe1(
                            dpas8_xe1(acc0[0], slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        acc0[1] = dpas8_xe1_u8_s8(
                            dpas8_xe1_u8_s8(acc0[1], slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        acc1[0] = dpas8_xe1(
                            dpas8_xe1(acc1[0], slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        acc1[1] = dpas8_xe1_u8_s8(
                            dpas8_xe1_u8_s8(acc1[1], slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                    } else {
#pragma unroll
                        for (int lv = 0; lv < QL; ++lv) {
                            acc0[lv] = dpas8_xe1(
                                dpas8_xe1(acc0[lv], slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * QL + lv) * 256u), A0),
                                slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * QL + lv) * 256u), A1);
                            acc1[lv] = dpas8_xe1(
                                dpas8_xe1(acc1[lv], slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * QL + lv) * 256u), A0),
                                slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * QL + lv) * 256u), A1);
                        }
                    }
                }
                simd<float, 64> tf0 = 0.0f, tf1 = 0.0f;
                if constexpr (FAST_2P) {
                    tf0 = simd<int, 64>((acc0[0] << 8) + acc0[1]);
                    tf1 = simd<int, 64>((acc1[0] << 8) + acc1[1]);
                } else if constexpr (QL == 2) {
                    tf0 = simd<int, 64>(acc0[0] * 254 + acc0[1]);
                    tf1 = simd<int, 64>(acc1[0] * 254 + acc1[1]);
                } else {
#pragma unroll
                    for (int lv = 0; lv < QL; ++lv) {
                        tf0 += simd<float, 64>(acc0[lv]) * level_coef<QL>(lv);
                        tf1 += simd<float, 64>(acc1[lv]) * level_coef<QL>(lv);
                    }
                }
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    sacc0.template select<8, 1>(8 * jj) = tf0.template select<8, 1>(8 * jj) * (cscale0 * ksf[jj]);
                    sacc1.template select<8, 1>(8 * jj) = tf1.template select<8, 1>(8 * jj) * (cscale1 * ksf[jj]);
                }
            } else {
                const bool fastk = contig4(r8, 0) && contig4(r8, 4);
                const int rA = r8[0], rB = r8[4];
                const bool fastk8 = fastk && (rB == rA + 4);
                simd<float, 32> ksf;
                if (fastk8) {
                    simd<uint32_t, 16> sd = block_load<uint32_t, 16>(
                        reinterpret_cast<const uint32_t*>(a.ks) + (size_t) rA * 2u, properties{alignment<8>});
                    ksf = sd.template bit_cast_view<sycl::half>();
                } else if (fastk) {
                    simd<uint32_t, 16> sd;
                    sd.template select<8, 1>(0) = block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(a.ks) + (size_t) rA * 2u, properties{alignment<8>});
                    sd.template select<8, 1>(8) = block_load<uint32_t, 8>(
                        reinterpret_cast<const uint32_t*>(a.ks) + (size_t) rB * 2u, properties{alignment<8>});
                    ksf = sd.template bit_cast_view<sycl::half>();
                } else {
                    simd<uint32_t, 16> so;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        so[2 * jj] = (uint32_t) r8[jj] * 8u;
                        so[2 * jj + 1] = (uint32_t) r8[jj] * 8u + 4u;
                    }
                    simd<uint32_t, 16> sd = gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(a.ks), so);
                    ksf = sd.template bit_cast_view<sycl::half>();
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    simd<int, 64> A0, A1;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const size_t r = (size_t) r8[jj];
                        simd<int, 16> row16 = block_load<int, 16>(
                            reinterpret_cast<const int*>(a.kq) + r * 64 + (size_t) g * 16u,
                            properties{alignment<64>});
                        A0.template select<8, 1>(8 * jj) = row16.template select<8, 1>(0);
                        A1.template select<8, 1>(8 * jj) = row16.template select<8, 1>(8);
                    }
                    const simd<int, 64> z = 0;
                    simd<float, 64> tf0 = 0.0f, tf1 = 0.0f;
                    if constexpr (FAST_2P) {
                        const simd<int, 64> h0 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        const simd<int, 64> l0 = dpas8_xe1_u8_s8(
                            dpas8_xe1_u8_s8(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        tf0 = simd<int, 64>((h0 << 8) + l0);
                        const simd<int, 64> h1 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        const simd<int, 64> l1 = dpas8_xe1_u8_s8(
                            dpas8_xe1_u8_s8(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        tf1 = simd<int, 64>((h1 << 8) + l1);
                    } else if constexpr (QL == 3) {
                        const simd<int, 64> a00 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 3 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 3 + 0) * 256u), A1);
                        const simd<int, 64> a01 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 3 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 3 + 1) * 256u), A1);
                        const simd<int, 64> a02 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 3 + 2) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 3 + 2) * 256u), A1);
                        tf0 = simd<float, 64>(a00) * 64516.0f + simd<float, 64>(a01 * 254 + a02);
                        const simd<int, 64> a10 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 3 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 3 + 0) * 256u), A1);
                        const simd<int, 64> a11 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 3 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 3 + 1) * 256u), A1);
                        const simd<int, 64> a12 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 3 + 2) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 3 + 2) * 256u), A1);
                        tf1 = simd<float, 64>(a10) * 64516.0f + simd<float, 64>(a11 * 254 + a12);
                    } else {
                        const simd<int, 64> a00 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        const simd<int, 64> a01 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base0 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        tf0 = simd<int, 64>(a00 * 254 + a01);
                        const simd<int, 64> a10 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 0) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 0) * 256u), A1);
                        const simd<int, 64> a11 = dpas8_xe1(
                            dpas8_xe1(z, slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g) * 2 + 1) * 256u), A0),
                            slm_block_load<int, 64>(q_base1 + (uint32_t) ((2 * g + 1) * 2 + 1) * 256u), A1);
                        tf1 = simd<int, 64>(a10 * 254 + a11);
                    }
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const float ksc = ksf[4 * jj + g];
                        sacc0.template select<8, 1>(8 * jj) += tf0.template select<8, 1>(8 * jj) * ksc;
                        sacc1.template select<8, 1>(8 * jj) += tf1.template select<8, 1>(8 * jj) * ksc;
                    }
                }
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    sacc0.template select<8, 1>(8 * jj) *= cscale0;
                    sacc1.template select<8, 1>(8 * jj) *= cscale1;
                }
            }

            simd<float, 16> mx_loc = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const uint32_t mk = (uint32_t) mb_vec[jj];
                const simd_mask<16> keep = ((simd<uint32_t, 16>(mk) >> qshift) & 1u) != 0u;
                simd<float, 16> row;
                row.template select<8, 1>(0) = sacc0.template select<8, 1>(8 * jj);
                row.template select<8, 1>(8) = sacc1.template select<8, 1>(8 * jj);
                row.merge(simd<float, 16>(-INFINITY), !keep);
                mx_loc = max(mx_loc, row);
                if constexpr (FAST_2P) {
                    sacc0.template select<8, 1>(8 * jj) = row.template select<8, 1>(0);
                    sacc1.template select<8, 1>(8 * jj) = row.template select<8, 1>(8);
                } else {
                    slm_block_store<float, 16>(S_OFF_XE1 + (uint32_t) (8 * tid + jj) * 64u, row);
                }
            }
            slm_block_store<float, 16>(M_OFF_XE1 + (uint32_t) tid * 64u, mx_loc);
            barrier();

            simd<float, 16> mx = -INFINITY;
#pragma unroll
            for (int w = 0; w < 16; ++w) mx = max(mx, slm_block_load<float, 16>(M_OFF_XE1 + (uint32_t) w * 64u));
            simd<float, 16> m_new = max(m, mx);
            if ((m_new > m).any()) {
                const simd<float, 16> alpha = exp2(m - m_new);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        const float av = alpha[hh * 8 + h];
                        O.template select<8, 1>((hh * 2 + 0) * 64 + h * 8) *= av;
                        O.template select<8, 1>((hh * 2 + 1) * 64 + h * 8) *= av;
                    }
                }
                l *= alpha;
            }

            simd<float, 16> lsum_loc = 0.0f;
            if constexpr (FAST_2P) {
                const simd<float, 8> mn0 = m_new.template select<8, 1>(0);
                const simd<float, 8> mn1 = m_new.template select<8, 1>(8);
                simd<float, 64> m64_0, m64_1;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    m64_0.template select<8, 1>(8 * jj) = mn0;
                    m64_1.template select<8, 1>(8 * jj) = mn1;
                }
                sacc0 = exp2(sacc0 - m64_0);
                sacc1 = exp2(sacc1 - m64_1);
                simd<float, 8> ls0 = 0.0f, ls1 = 0.0f;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    ls0 += sacc0.template select<8, 1>(8 * jj);
                    ls1 += sacc1.template select<8, 1>(8 * jj);
                }
                lsum_loc.template select<8, 1>(0) = ls0;
                lsum_loc.template select<8, 1>(8) = ls1;
                // Head-major FP16 S_OFF_XE1: [4 st][16 heads][32 cells] half = 4096 B; tid writes 8 cells at sub8*16 B
                const int st_my = tid >> 2;
                const int sub8 = tid & 3;
                const uint32_t my_s = S_OFF_XE1 + (uint32_t) st_my * 1024u + (uint32_t) sub8 * 16u;
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    simd<sycl::half, 8> h0 = sacc0.template select<8, 8>(h);
                    simd<sycl::half, 8> h1 = sacc1.template select<8, 8>(h);
                    slm_block_store<sycl::half, 8>(my_s + (uint32_t) h * 64u, h0);
                    slm_block_store<sycl::half, 8>(my_s + (uint32_t) (h + 8) * 64u, h1);
                }
            } else {
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    const uint32_t off = S_OFF_XE1 + (uint32_t) (8 * tid + jj) * 64u;
                    const simd<float, 16> p = exp2(slm_block_load<float, 16>(off) - m_new);
                    lsum_loc += p;
                    slm_block_store<float, 16>(off, p);
                }
            }
            slm_block_store<float, 16>(L_OFF_XE1 + (uint32_t) tid * 64u, lsum_loc);
            barrier();

            simd<float, 16> lsum = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) lsum += slm_block_load<float, 16>(L_OFF_XE1 + (uint32_t) w * 64u);
            l += lsum;

            const int v_grp = tid >> 2;
            const uint32_t shv = (uint32_t) ((v_grp & 1) * 16);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                simd<uint32_t, 32> rpack = slm_block_load<uint32_t, 32>(R_OFF_XE1 + (uint32_t) st * 128u);
                simd<uint32_t, 32> rclean = rpack & 0x3FFFFFFFu;
                const simd<int, 32> rowsV = rclean.template bit_cast_view<int>();
                const simd_mask<32> okV = (rpack & 0x80000000u) == 0u;
                simd<float, 32> vf;
                if constexpr (I4R_BITS > 0) {
                    constexpr uint32_t RB = (uint32_t) (HD * I4R_BITS / 8 + 4);
                    constexpr uint32_t SC_OFF = (uint32_t) (HD * I4R_BITS / 8);
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * RB + SC_OFF;
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vi4), vo);
                    simd<uint16_t, 32> v16 = vd & 0xffffu;
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = simd<float, 32>(vh) * 0.5f;
                } else {
                    simd<uint32_t, 32> vo = simd<uint32_t, 32>(rowsV) * 8u + (uint32_t) ((v_grp >> 1) * 4);
                    simd<uint32_t, 32> vd = gather<uint32_t, 32>(reinterpret_cast<const uint32_t*>(a.vs), vo);
                    simd<uint16_t, 32> v16 = (vd >> shv) & 0xffffu;
                    simd<sycl::half, 32> vh = v16.template bit_cast_view<sycl::half>();
                    vf = vh;
                }
                vf.merge(simd<float, 32>(0.0f), !okV);

                // Load V [32 cells x 16 dims] ONCE and reuse across both head halves (hh=0,1)
                simd<int, 128> vt;
                v_tile16_xe1<I4R_BITS>(a, rowsV, tid * 16, vt);
                simd<int, 64> B0, B1;
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    B0.template select<8, 1>(8 * k4) = vt.template select<8, 1>(16 * k4 + 0);
                    B1.template select<8, 1>(8 * k4) = vt.template select<8, 1>(16 * k4 + 8);
                }

#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    if constexpr (FAST_2P) {
                        const uint32_t s_st_off = S_OFF_XE1 + (uint32_t) st * 1024u + (uint32_t) hh * 512u;
                        simd<float, 8> osv;
                        simd<uint8_t, 256> aq_hi, aq_lo;
#pragma unroll
                        for (int h = 0; h < 8; ++h) {
                            const simd<float, 32> p32 = slm_block_load<sycl::half, 32>(s_st_off + (uint32_t) h * 64u);
                            const simd<float, 32> ph = p32 * vf;
                            const float pm = hmax<float>(ph);
                            const float pinv = pm > 0.0f ? (65280.0f / pm) : 0.0f;
                            osv[h] = pm * (1.0f / 65280.0f);
                            simd<uint32_t, 32> q32 = rnde<float>(ph * pinv);
                            simd<uint16_t, 32> q16 = q32;
                            auto qb = q16.template bit_cast_view<uint8_t>();
                            aq_hi.template select<32, 1>(h * 32) = qb.template select<32, 2>(1);
                            aq_lo.template select<32, 1>(h * 32) = qb.template select<32, 2>(0);
                        }
                        const simd<int, 64> ap_hi = aq_hi.template bit_cast_view<int>();
                        const simd<int, 64> ap_lo = aq_lo.template bit_cast_view<int>();
                        const simd<int, 64> z = 0;
                        simd<float, 64> f0 = simd<int, 64>((dpas8_xe1_s8_u8(z, B0, ap_hi) << 8) + dpas8_xe1_s8_u8(z, B0, ap_lo));
                        simd<float, 64> f1 = simd<int, 64>((dpas8_xe1_s8_u8(z, B1, ap_hi) << 8) + dpas8_xe1_s8_u8(z, B1, ap_lo));
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s = osv[i];
                            O.template select<8, 1>((hh * 2 + 0) * 64 + 8 * i) += f0.template select<8, 1>(8 * i) * s;
                            O.template select<8, 1>((hh * 2 + 1) * 64 + 8 * i) += f1.template select<8, 1>(8 * i) * s;
                        }
                    } else {
                        simd<float, 8> osv;
                        simd<int, 64> aq[PL];
                        {
                            simd<float, 8> prow[32];
                            simd<float, 8> pm = 0.0f;
                            const uint32_t s_row0 = S_OFF_XE1 + (uint32_t) (32 * st) * 64u + (uint32_t) hh * 32u;
#pragma unroll
                            for (int c = 0; c < 32; ++c) {
                                prow[c] = slm_block_load<float, 8>(s_row0 + (uint32_t) c * 64u) * (float) vf[c];
                                pm = max(pm, prow[c]);
                            }
                            simd<float, 8> pinv = 127.0f / pm;
                            pinv.merge(simd<float, 8>(0.0f), pm <= 0.0f);
                            osv = pm * (1.0f / (127.0f * COEF0P));
#pragma unroll
                            for (int c4 = 0; c4 < 8; ++c4) {
                                simd<int8_t, 8> pb0[PL], pb1[PL], pb2[PL], pb3[PL];
                                split_lv<8, PL>(prow[4 * c4 + 0] * pinv, pb0);
                                split_lv<8, PL>(prow[4 * c4 + 1] * pinv, pb1);
                                split_lv<8, PL>(prow[4 * c4 + 2] * pinv, pb2);
                                split_lv<8, PL>(prow[4 * c4 + 3] * pinv, pb3);
#pragma unroll
                                for (int lv = 0; lv < PL; ++lv) {
                                    const simd<uint32_t, 8> u0 = simd<uint32_t, 8>(pb0[lv].template bit_cast_view<uint8_t>());
                                    const simd<uint32_t, 8> u1 = simd<uint32_t, 8>(pb1[lv].template bit_cast_view<uint8_t>());
                                    const simd<uint32_t, 8> u2 = simd<uint32_t, 8>(pb2[lv].template bit_cast_view<uint8_t>());
                                    const simd<uint32_t, 8> u3 = simd<uint32_t, 8>(pb3[lv].template bit_cast_view<uint8_t>());
                                    simd<uint32_t, 8> w = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
                                    aq[lv].template select<8, 8>(c4) = w.template bit_cast_view<int>();
                                }
                            }
                        }
                        const simd<int, 64> z = 0;
                        simd<float, 64> f0 = 0.0f, f1 = 0.0f;
                        if constexpr (PL == 2) {
                            f0 = simd<int, 64>(dpas8_xe1(z, B0, aq[0]) * 254 + dpas8_xe1(z, B0, aq[1]));
                            f1 = simd<int, 64>(dpas8_xe1(z, B1, aq[0]) * 254 + dpas8_xe1(z, B1, aq[1]));
                        } else {
#pragma unroll
                            for (int lv = 0; lv < PL; ++lv) {
                                f0 += simd<float, 64>(dpas8_xe1(z, B0, aq[lv])) * level_coef<PL>(lv);
                                f1 += simd<float, 64>(dpas8_xe1(z, B1, aq[lv])) * level_coef<PL>(lv);
                            }
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s = osv[i];
                            O.template select<8, 1>((hh * 2 + 0) * 64 + 8 * i) += f0.template select<8, 1>(8 * i) * s;
                            O.template select<8, 1>((hh * 2 + 1) * 64 + 8 * i) += f1.template select<8, 1>(8 * i) * s;
                        }
                    }
                }
            }
            m = m_new;
            barrier();
        }

        // ---- Epilogue & Store ----
        if constexpr (EPI == 0) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const int hi = hh * 8 + h;
                    if (hi >= ACTIVE) break;
                    const int q_off = hi / GH, h_off = hi % GH;
                    const int qi = gq * QG + q_off;
                    if (qi >= a.nq) break;
                    float* outp =
                        a.attn + ((size_t) qi * n_head + (size_t) kvh * GH + (size_t) h_off) * HD + (ptrdiff_t) tid * 16;
                    const float lv = l[hi];
                    const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                    simd<float, 16> v;
                    v.template select<8, 1>(0) = O.template select<8, 1>((hh * 2 + 0) * 64 + h * 8) * il;
                    v.template select<8, 1>(8) = O.template select<8, 1>((hh * 2 + 1) * 64 + h * 8) * il;
                    block_store<float, 16>(outp, v, properties{alignment<64>});
                }
            }
        } else if constexpr (EPI == 1) {
            const bool g_bf16 = (a.epi_flags & 1) != 0;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const int hi = hh * 8 + h;
                    if (hi >= ACTIVE) break;
                    const int q_off = hi / GH, h_off = hi % GH;
                    const int qi = gq * QG + q_off;
                    if (qi >= a.nq) break;
                    const float lv = l[hi];
                    const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                    const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                    simd<float, 16> v16;
                    v16.template select<8, 1>(0) = O.template select<8, 1>((hh * 2 + 0) * 64 + h * 8) * il;
                    v16.template select<8, 1>(8) = O.template select<8, 1>((hh * 2 + 1) * 64 + h * 8) * il;
                    const size_t goff = head_idx * 512u + 256u + static_cast<size_t>(tid) * 16u;
                    simd<float, 16> g16;
                    if (g_bf16) {
                        const auto* gp = static_cast<const uint16_t*>(a.q_gate) + goff;
                        simd<uint32_t, 8> raw =
                            block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(gp), properties{alignment<16>});
                        simd<uint16_t, 16> gb = raw.template bit_cast_view<uint16_t>();
                        simd<uint32_t, 16> gu = simd<uint32_t, 16>(gb) << 16u;
                        g16 = gu.template bit_cast_view<float>();
                    } else {
                        g16 = block_load<float, 16>(static_cast<const float*>(a.q_gate) + goff, properties{alignment<16>});
                    }
                    simd<sycl::half, 16> h16 = v16 / (1.0f + exp(-g16));
                    uint16_t* dst16 = a.out_f16 + head_idx * HD + (size_t) tid * 16u;
                    block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(dst16), h16.template bit_cast_view<uint32_t>(),
                                             properties{alignment<16>});
                }
            }
        } else {
            const bool g_bf16 = (a.epi_flags & 1) != 0;
            const bool rot = (a.epi_flags & 2) != 0;
            // Reuse S_OFF_XE1 (4 KiB): 4 heads x 256 floats = 4 KiB; 8 threads (tid < 8) quantize 4 heads x 2 blocks.
#pragma unroll
            for (int hbase = 0; hbase < 16; hbase += 4) {
                if (hbase >= ACTIVE) break;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int hi = hbase + p;
                    if (hi < ACTIVE) {
                        const int q_off = hi / GH, h_off = hi % GH;
                        const int qi = gq * QG + q_off;
                        if (qi < a.nq) {
                            const int hh = hi >> 3;
                            const int h = hi & 7;
                            const float lv = l[hi];
                            const float il = lv > 0.0f ? 1.0f / lv : 0.0f;
                            const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                            simd<float, 16> v16;
                            v16.template select<8, 1>(0) = O.template select<8, 1>((hh * 2 + 0) * 64 + h * 8) * il;
                            v16.template select<8, 1>(8) = O.template select<8, 1>((hh * 2 + 1) * 64 + h * 8) * il;
                            const size_t goff = head_idx * 512u + 256u + static_cast<size_t>(tid) * 16u;
                            simd<float, 16> g16;
                            if (g_bf16) {
                                const auto* gp = static_cast<const uint16_t*>(a.q_gate) + goff;
                                simd<uint32_t, 8> raw =
                                    block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(gp), properties{alignment<16>});
                                simd<uint16_t, 16> gb = raw.template bit_cast_view<uint16_t>();
                                simd<uint32_t, 16> gu = simd<uint32_t, 16>(gb) << 16u;
                                g16 = gu.template bit_cast_view<float>();
                            } else {
                                g16 = block_load<float, 16>(static_cast<const float*>(a.q_gate) + goff, properties{alignment<16>});
                            }
                            const simd<sycl::half, 16> h16 = v16 / (1.0f + exp(-g16));
                            const simd<float, 16> vf = h16;
                            slm_block_store<float, 16>(
                                S_OFF_XE1 + static_cast<uint32_t>(p * 256 + tid * 16) * 4u, vf);
                        }
                    }
                }
                barrier();
                if (tid < 8) {
                    const int p = tid >> 1;
                    const int my_blk = tid & 1;
                    const int hi = hbase + p;
                    if (hi < ACTIVE) {
                        const int q_off = hi / GH, h_off = hi % GH;
                        const int qi = gq * QG + q_off;
                        if (qi < a.nq) {
                            simd<float, 128> blk = slm_block_load<float, 128>(
                                S_OFF_XE1 + static_cast<uint32_t>(p * 2 + my_blk) * 512u);
                            if (rot) fwht128_inplace(blk);
                            const float amax = hmax<float>(abs(blk));
                            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                            const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                            simd<float, 128> qf = max(min(rnde<float>(blk * inv), simd<float, 128>(127.0f)),
                                                      simd<float, 128>(-127.0f));
                            simd<int32_t, 128> qi32 = qf;
                            simd<int8_t, 128> q8 = qi32;
                            const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t) kvh * GH + (size_t) h_off;
                            int8_t* dst_q = a.out_xq + head_idx * HD + static_cast<size_t>(my_blk) * 128u;
                            block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst_q),
                                                      q8.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                            a.out_xs[head_idx * 2u + static_cast<size_t>(my_blk)] = sc;
                        }
                    }
                }
                barrier();
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template <int QL, int PL, int I4R_BITS, int GH, int QG, int EPI = 0>
sycl::event launch_gqa_union_xe1(sycl::queue& q, const Args& a, int64_t groups) {
    using K = EsimdGqaUnionAttnXe1<QL, PL, I4R_BITS, GH, QG, EPI>;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) a.nkv, (size_t) groups, (size_t) K::NTH_XE1),
                                         sycl::range<3>(1, 1, K::NTH_XE1)),
                       K{a});
    });
}

// Xe1 128-GRF FP16 KV pool selection attention (G=12, HD=256, hi+lo FP16 Q/P for FP32-grade parity, 1D LSC only).
// SLM = 26,112 B (25.5 KiB) <= 32 KiB, peak <= 80 GRFs (0 B spill).
struct EsimdAttnFp16Xe1 {
    static constexpr int NTH_XE1 = 16;
    [[maybe_unused]] static constexpr uint32_t Q_HI_OFF = 0u;        // [2 h_half][16 k16][128 half = 256 B] = 8192 B
    [[maybe_unused]] static constexpr uint32_t Q_LO_OFF = 8192u;     // 8192 B
    [[maybe_unused]] static constexpr uint32_t S_OFF_F16 = 16384u;   // [2 h_half][128 cells][8 heads] float = 8192 B
    [[maybe_unused]] static constexpr uint32_t M_OFF_F16 = 24576u;   // 512 B
    [[maybe_unused]] static constexpr uint32_t L_OFF_F16 = 25088u;   // 512 B
    [[maybe_unused]] static constexpr uint32_t R_OFF_F16 = 25600u;   // 512 B
    static constexpr uint32_t SLM_BYTES = 26112u;
    Args a;

    void operator()(sycl::nd_item<3> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int kvh = (int) ndi.get_group(0), qi = (int) ndi.get_group(1), tid = (int) ndi.get_local_id(2);
        const int h_half = tid >> 3;
        const int dim_t = tid & 7;
        const int n_head = a.nkv * G;
        const int n = a.steps[(size_t) qi * kStepCount + kStepWidth];
        const int32_t* idsb = a.ids + (size_t) qi * a.cap;
        const float* qp = a.q + ((size_t) qi * n_head + (size_t) kvh * G) * HD;

        // Split Q into hi + lo*QLOSCALE so both planes stay normal FP16 and lo accumulates without swamping.
        constexpr float QLOSCALE = 2048.0f;
        constexpr float PSCALE = 64.0f;
        constexpr float PLOSCALE = 2048.0f;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k16 = dim_t * 2 + sub;
            simd<sycl::half, 128> qhi = 0, qlo = 0;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const int hh = h_half * 8 + h;
                if (hh < G) {
                    const simd<float, 16> qf =
                        block_load<float, 16>(qp + (size_t) hh * HD + (size_t) k16 * 16u, properties{alignment<64>});
                    simd<sycl::half, 16> hi = qf;
                    simd<sycl::half, 16> lo = (qf - f16_to_f32_exact_attn<16>(hi)) * QLOSCALE;
                    auto hi32 = hi.template bit_cast_view<uint32_t>();
                    auto lo32 = lo.template bit_cast_view<uint32_t>();
                    qhi.template bit_cast_view<uint32_t>().template select<8, 8>(h) = hi32;
                    qlo.template bit_cast_view<uint32_t>().template select<8, 8>(h) = lo32;
                }
            }
            const uint32_t off = (uint32_t) (h_half * 16 + k16) * 256u;
            slm_block_store<sycl::half, 128>(Q_HI_OFF + off, qhi);
            slm_block_store<sycl::half, 128>(Q_LO_OFF + off, qlo);
        }
        barrier();

        int fallback = 0;
        if (n > 0) {
            const int c = idsb[0];
            fallback = ((a.pt[c >> a.pshift] * a.nkv + kvh) << a.pshift) + (c & a.pmask);
        }

        simd<float, 256> O = 0.0f;
        simd<float, 8> m = -INFINITY, l = 0.0f;
        const uint32_t my_q_off = (uint32_t) (h_half * 16) * 256u;
        const uint32_t my_s_base = S_OFF_F16 + (uint32_t) (h_half * 128) * 32u;
        const float s_scale = a.scale_log2;

        for (int c0 = 0; c0 < n; c0 += SS) {
            simd<int, 16> rowsK =
                cell_rows16(idsb + c0 + (ptrdiff_t) dim_t * 16, a.pt, c0 + 16 * dim_t, n, kvh, a.nkv, a.pshift,
                            a.pmask, fallback);
            if (h_half == 0) slm_block_store<int, 16>(R_OFF_F16 + (uint32_t) dim_t * 64u, rowsK);

            simd<float, 8> mx_loc = -INFINITY;
#pragma unroll
            for (int tl = 0; tl < 2; ++tl) {
                simd<int, 8> r8 = rowsK.template select<8, 1>(8 * tl);
                const int pos0 = c0 + 16 * dim_t + 8 * tl;
                simd<float, 64> sacc_hi = 0.0f, sacc_lo = 0.0f;
                const simd<float, 64> z64 = 0.0f;
                for (int k16 = 0; k16 < 16; ++k16) {
                    simd<sycl::half, 128> ak;
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        const size_t r = (size_t) r8[jj];
                        simd<uint32_t, 8> kw = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(a.kh + r * HD + (size_t) k16 * 16u),
                            properties{alignment<32>});
                        ak.template select<16, 1>(jj * 16) = kw.template bit_cast_view<sycl::half>();
                    }
                    const simd<sycl::half, 128> bqh = slm_block_load<sycl::half, 128>(Q_HI_OFF + my_q_off + (uint32_t) k16 * 256u);
                    const simd<sycl::half, 128> bql = slm_block_load<sycl::half, 128>(Q_LO_OFF + my_q_off + (uint32_t) k16 * 256u);
                    // Accumulate DPAS tile outputs in IEEE-754 RNE FP32 instead of chaining through XMX RTZ.
                    sacc_hi += dpas_f16_xe1(z64, bqh, ak);
                    sacc_lo += dpas_f16_xe1(z64, bql, ak);
                }
                simd<float, 64> sacc = (sacc_hi + sacc_lo * (1.0f / QLOSCALE)) * s_scale;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    simd<float, 8> row = sacc.template select<8, 1>(8 * jj);
                    if (pos0 + jj >= n) row = -INFINITY;
                    mx_loc = max(mx_loc, row);
                    sacc.template select<8, 1>(8 * jj) = row;
                }
                slm_block_store<float, 64>(my_s_base + (uint32_t) (16 * dim_t + 8 * tl) * 32u, sacc);
            }
            slm_block_store<float, 8>(M_OFF_F16 + (uint32_t) (h_half * 8 + dim_t) * 32u, mx_loc);
            barrier();

            simd<float, 8> mx = -INFINITY;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                mx = max(mx, slm_block_load<float, 8>(M_OFF_F16 + (uint32_t) (h_half * 8 + w) * 32u));
            const simd<float, 8> m_new = max(m, mx);
            if ((m_new > m).any()) {
                const simd<float, 8> alpha = exp2(m - m_new);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float av = alpha[h];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) O.template select<8, 1>(nt * 64 + h * 8) *= av;
                }
                l *= alpha;
            }
            simd<float, 8> lsum_loc = 0.0f;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const uint32_t off = my_s_base + (uint32_t) (16 * dim_t + c) * 32u;
                const simd<float, 8> p = exp2(slm_block_load<float, 8>(off) - m_new);
                lsum_loc += p;
                slm_block_store<float, 8>(off, p);
            }
            slm_block_store<float, 8>(L_OFF_F16 + (uint32_t) (h_half * 8 + dim_t) * 32u, lsum_loc);
            barrier();
            simd<float, 8> lsum = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) lsum += slm_block_load<float, 8>(L_OFF_F16 + (uint32_t) (h_half * 8 + w) * 32u);
            l += lsum;

            // P.V in 8 steps of 16 cells (P scaled by PSCALE=1024 to avoid FP16 subnormal rounding on lo plane)
            for (int st16 = 0; st16 < 8; ++st16) {
                const int cell_base = c0 + st16 * 16;
                if (cell_base >= n) break;
                const simd<int, 16> rowsV = slm_block_load<int, 16>(R_OFF_F16 + (uint32_t) st16 * 64u);
                simd<sycl::half, 128> ap_hi, ap_lo;
                const uint32_t s_row0 = my_s_base + (uint32_t) (st16 * 16) * 32u;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    simd<float, 8> p =
                        (cell_base + c < n) ? (slm_block_load<float, 8>(s_row0 + (uint32_t) c * 32u) * PSCALE)
                                            : simd<float, 8>(0.0f);
                    simd<sycl::half, 8> hi = p;
                    simd<sycl::half, 8> lo = (p - f16_to_f32_exact_attn<8>(hi)) * PLOSCALE;
                    ap_hi.template select<8, 16>(c) = hi;
                    ap_lo.template select<8, 16>(c) = lo;
                }
#pragma unroll
                for (int hd = 0; hd < 2; ++hd) {
                    const int d0 = dim_t * 32 + hd * 16;
                    simd<sycl::half, 128> bv0, bv1;
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        const size_t r0 = (size_t) rowsV[2 * s + 0];
                        const size_t r1 = (size_t) rowsV[2 * s + 1];
                        simd<uint32_t, 8> w0 = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(a.vh + r0 * HD + (size_t) d0), properties{alignment<32>});
                        simd<uint32_t, 8> w1 = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(a.vh + r1 * HD + (size_t) d0), properties{alignment<32>});
                        simd<sycl::half, 16> v0 = w0.template bit_cast_view<sycl::half>();
                        simd<sycl::half, 16> v1 = w1.template bit_cast_view<sycl::half>();
                        bv0.template select<8, 2>(s * 16 + 0) = v0.template select<8, 1>(0);
                        bv0.template select<8, 2>(s * 16 + 1) = v1.template select<8, 1>(0);
                        bv1.template select<8, 2>(s * 16 + 0) = v0.template select<8, 1>(8);
                        bv1.template select<8, 2>(s * 16 + 1) = v1.template select<8, 1>(8);
                    }
                    const int nt0 = hd * 2;
                    const int nt1 = nt0 + 1;
                    const simd<float, 64> z64 = 0.0f;
                    simd<float, 64> o0 = O.template select<64, 1>(nt0 * 64);
                    simd<float, 64> o1 = O.template select<64, 1>(nt1 * 64);
                    o0 += dpas_f16_xe1(z64, bv0, ap_hi) + dpas_f16_xe1(z64, bv0, ap_lo) * (1.0f / PLOSCALE);
                    o1 += dpas_f16_xe1(z64, bv1, ap_hi) + dpas_f16_xe1(z64, bv1, ap_lo) * (1.0f / PLOSCALE);
                    O.template select<64, 1>(nt0 * 64) = o0;
                    O.template select<64, 1>(nt1 * 64) = o1;
                }
            }
            m = m_new;
            barrier();
        }

        float* outp = a.attn + ((size_t) qi * n_head + (size_t) kvh * G) * HD + (ptrdiff_t) dim_t * 32;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const int hh = h_half * 8 + h;
            if (hh >= G) break;
            const float lv = l[h];
            const float il = lv > 0.0f ? (1.0f / (PSCALE * lv)) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                simd<float, 8> v = O.template select<8, 1>(nt * 64 + h * 8) * il;
                block_store<float, 8>(outp + (size_t) hh * HD + (ptrdiff_t) nt * 8, v);
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

sycl::event launch_fp16_xe1(sycl::queue& q, const Args& a, int64_t n_q) {
    using K = EsimdAttnFp16Xe1;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) a.nkv, (size_t) n_q, (size_t) K::NTH_XE1),
                                         sycl::range<3>(1, 1, K::NTH_XE1)),
                       K{a});
    });
}

// ---- Clean-room Xe2 native s4 DPAS + 2-byte-plane (s8 hi + u8 lo) 16-bit activation kernels & named_barrier prototype
#if STRATA_ESIMD_BODY
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas_s4_s8(const simd<int, 128>& acc,
                                                                      const simd<int, 64>& b,
                                                                      const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8>(acc, b, a);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas_s4_u8(const simd<int, 128>& acc,
                                                                      const simd<int, 64>& b,
                                                                      const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::u8>(acc, b, a);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 128> dpas_bf16(const simd<float, 128>& acc,
                                                                       const simd<uint32_t, 128>& b,
                                                                       const simd<uint32_t, 64>& a) {
    return xmx::dpas<8, 8, float, float, uint32_t, uint32_t, xmx::dpas_argument_type::bf16,
                     xmx::dpas_argument_type::bf16>(acc, b, a);
}
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 16> bf16_rne16(simd<float, 16> v) {
    simd<uint32_t, 16> u = v.template bit_cast_view<uint32_t>();
    u += 0x7FFFu + ((u >> 16) & 1u);
    return simd<uint16_t, 16>(u >> 16);
}

// L2 work-group swizzle: walk PANEL_N output-column tiles per M-tile so concurrent work-groups share A rows in L2
// while keeping the active weight panel hot across M-tiles.
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void esimd_tile_coords(int64_t r, int64_t tiles_m, int64_t tiles_n,
                                                                   int64_t wm, int64_t wn, int64_t& m0, int64_t& n0) {
    constexpr int64_t kPanelN = 8;
    if (tiles_m <= 1 || tiles_n <= kPanelN) {
        m0 = (r % tiles_m) * wm;
        n0 = (r / tiles_m) * wn;
        return;
    }
    const int64_t panel_tiles = tiles_m * kPanelN;
    const int64_t panel = r / panel_tiles;
    const int64_t rem = r - panel * panel_tiles;
    const int64_t n_base = panel * kPanelN;
    const int64_t pn = tiles_n - n_base < kPanelN ? tiles_n - n_base : kPanelN;
    m0 = (rem / pn) * wm;
    n0 = (n_base + (rem % pn)) * wn;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> s4_pack_pair_lo(const simd<uint32_t, 16>& a,
                                                                               const simd<uint32_t, 16>& b) {
    const simd<uint32_t, 16> la = (a & 0x000F000Fu) | ((a >> 4) & 0x00F000F0u);
    const simd<uint32_t, 16> lb = (b & 0x000F000Fu) | ((b >> 4) & 0x00F000F0u);
    return ((la | (la >> 8)) & 0xFFFFu) | ((lb | (lb >> 8)) << 16);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> s4_pack_pair_hi(const simd<uint32_t, 16>& a,
                                                                               const simd<uint32_t, 16>& b) {
    const simd<uint32_t, 16> ha = ((a >> 4) & 0x000F000Fu) | ((a >> 8) & 0x00F000F0u);
    const simd<uint32_t, 16> hb = ((b >> 4) & 0x000F000Fu) | ((b >> 8) & 0x00F000F0u);
    return ((ha | (ha >> 8)) & 0xFFFFu) | ((hb | (hb >> 8)) << 16);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void prefetch_q4_0_tile_s4(const uint8_t* wx, size_t row_bytes, int64_t n0,
                                                                       int64_t n_out, int64_t b) {
    if ((row_bytes & 3u) != 0u || n0 >= n_out) return;
    const uint8_t* base = wx + (size_t) n0 * row_bytes + (size_t) b * 18u;
    const uintptr_t align_rem = reinterpret_cast<uintptr_t>(base) & 3u;
    if ((align_rem & 1u) != 0u) return;
    const simd<int64_t, 16> cols = simd<int64_t, 16>(n0) + simd<int64_t, 16>(0, 1);
    const simd_mask<16> live_c = cols < n_out;
    const simd<uint32_t, 16> off32 = simd<uint32_t, 16>(0u, 1u) * (uint32_t) row_bytes;
    esimd_exp::lsc_prefetch<uint32_t, 4, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::cached,
                            esimd_exp::cache_hint::cached>(
        reinterpret_cast<const uint32_t*>(base + align_rem), off32, live_c);
}

// Repack 16 raw Q4_0 blocks (one 32-value K-block across 16 output columns) into Xe2 s4 VNNI layout:
// B_u32[g * 16 + col] holds 8 signed 4-bit nibbles (code - 8 == code ^ 8) for k = 8*g .. 8*g + 7 (g = 0..3).
// Vectorized 16-wide SoA hardware LSC gathers + SWAR nibble packing (2 gathers per block when row_bytes % 4 == 0).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void load_q4_0_tile_s4(const uint8_t* wx, size_t row_bytes, int64_t n0,
                                                                   int64_t n_out, int64_t b, simd<int, 64>& b_s4,
                                                                   simd<float, 16>& ws) {
    auto b_u32 = b_s4.template bit_cast_view<uint32_t>();
    const simd<int64_t, 16> cols = simd<int64_t, 16>(n0) + simd<int64_t, 16>(0, 1);
    const simd_mask<16> live_c = cols < n_out;
    const uint8_t* base = n0 < n_out ? (wx + (size_t) n0 * row_bytes + (size_t) b * 18u) : wx;
    const simd<uint32_t, 16> off32 = simd<uint32_t, 16>(0u, 1u) * (uint32_t) row_bytes;
    simd<uint16_t, 16> sc16 = 0;
    simd<uint32_t, 16> q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    const uintptr_t align_rem = reinterpret_cast<uintptr_t>(base) & 3u;
    if ((row_bytes & 3u) == 0u && align_rem == 0u) {
        // Even 18-byte blocks: base is 4-byte aligned -> 16B [d, qs[0..13]] + 2B qs[14..15] in 2 LSC gathers.
        simd<uint32_t, 64> w4 = esimd_exp::lsc_gather<uint32_t, 4>(
            reinterpret_cast<const uint32_t*>(base), off32, live_c, simd<uint32_t, 64>(0u));
        simd<uint16_t, 16> tail16 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 16), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> w0 = w4.template select<16, 1>(0);
        const simd<uint32_t, 16> w1 = w4.template select<16, 1>(16);
        const simd<uint32_t, 16> w2 = w4.template select<16, 1>(32);
        const simd<uint32_t, 16> w3 = w4.template select<16, 1>(48);
        sc16 = w0;
        q0 = (w0 >> 16) | (w1 << 16);
        q1 = (w1 >> 16) | (w2 << 16);
        q2 = (w2 >> 16) | (w3 << 16);
        q3 = (w3 >> 16) | (simd<uint32_t, 16>(tail16) << 16);
    } else if ((row_bytes & 3u) == 0u && align_rem == 2u) {
        // Odd 18-byte blocks: d at base (2B aligned), qs[0..15] at base+2 (4B aligned) in 2 LSC gathers.
        sc16 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base), off32, live_c, simd<uint16_t, 16>(0u));
        simd<uint32_t, 64> w4 = esimd_exp::lsc_gather<uint32_t, 4>(
            reinterpret_cast<const uint32_t*>(base + 2), off32, live_c, simd<uint32_t, 64>(0u));
        q0 = w4.template select<16, 1>(0);
        q1 = w4.template select<16, 1>(16);
        q2 = w4.template select<16, 1>(32);
        q3 = w4.template select<16, 1>(48);
    } else {
        // Odd K/32 fallback (row_bytes % 4 == 2): 2-byte aligned 16-wide LSC gathers.
        sc16 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g0 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 2), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g1 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 4), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g2 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 6), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g3 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 8), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g4 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 10), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g5 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 12), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g6 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 14), off32, live_c, simd<uint16_t, 16>(0u));
        const simd<uint32_t, 16> g7 = esimd_exp::lsc_gather<uint16_t, 1>(
            reinterpret_cast<const uint16_t*>(base + 16), off32, live_c, simd<uint16_t, 16>(0u));
        q0 = g0 | (g1 << 16);
        q1 = g2 | (g3 << 16);
        q2 = g4 | (g5 << 16);
        q3 = g6 | (g7 << 16);
    }
    simd<uint32_t, 16> xmask(0x88888888u);
    xmask.merge(0u, !live_c);
    q0 ^= xmask;
    q1 ^= xmask;
    q2 ^= xmask;
    q3 ^= xmask;
    b_u32.template select<16, 1>(0) = s4_pack_pair_lo(q0, q1);
    b_u32.template select<16, 1>(16) = s4_pack_pair_lo(q2, q3);
    b_u32.template select<16, 1>(32) = s4_pack_pair_hi(q0, q1);
    b_u32.template select<16, 1>(48) = s4_pack_pair_hi(q2, q3);
    simd<sycl::half, 16> sch = sc16.template bit_cast_view<sycl::half>();
    ws = sch;
}
#endif

// 1-work-item runtime self-check for Xe2 native s4 x s8 and s4 x u8 DPAS packing and signed arithmetic.
struct S4DpasCheck {
    int* out;
    void operator()(sycl::id<1> id) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) id; (void) out;
#else
        (void) id;
        simd<int, 64> a_hi = 0, a_lo = 0, b_s4 = 0;
        auto ah_b = a_hi.template bit_cast_view<int8_t>();
        auto al_b = a_lo.template bit_cast_view<uint8_t>();
        auto b_u32 = b_s4.template bit_cast_view<uint32_t>();
        // Row m: A_hi(m, k) = (m - 3), A_lo(m, k) = (k == 0 ? 200 : 1); B_s4(k, n): s4 value ((n % 16) - 8)
        for (int m = 0; m < 8; ++m) {
            for (int k = 0; k < 32; ++k) {
                ah_b[m * 32 + k] = (int8_t) (m - 3);
                al_b[m * 32 + k] = (uint8_t) (k == 0 ? 200 : 1);
            }
        }
        for (int n = 0; n < 16; ++n) {
            const uint32_t nib = (uint32_t) ((n - 8) & 0xF);
            const uint32_t w8 = nib * 0x11111111u;
            for (int g = 0; g < 4; ++g) b_u32[g * 16 + n] = w8;
        }
        simd<int, 128> z = 0;
        simd<int, 128> r_hi = dpas_s4_s8(z, b_s4, a_hi);
        simd<int, 128> r_lo = dpas_s4_u8(z, b_s4, a_lo);
        int ok = 1;
        for (int m = 0; m < 8; ++m) {
            for (int n = 0; n < 16; ++n) {
                const int wv = n - 8;
                const int exp_hi = 32 * (m - 3) * wv;
                const int exp_lo = (200 + 31) * wv;
                if (r_hi[m * 16 + n] != exp_hi || r_lo[m * 16 + n] != exp_lo) ok = 0;
            }
        }
        *out = ok;
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


struct Q4S4GroupedArgs {
    const uint8_t* w;
    const uint8_t* const* wtab;
    size_t woff, expert_bytes, row_bytes;
    const int8_t* x8;
    const float* xs;
    const int32_t* bounds;
    const int32_t* ids;
    float* dst;
    int64_t K, n_out, ld_dst, tiles_m, tiles_n;
};

// Direct iq_mmq_grouped Q4_0 kernel on Xe2 native s4 x s8 DPAS: WG_T HW threads/WG (WN = WG_T * 16 outputs, WM rows),
// L2 PANEL_N swizzle, 2D block loads for quantized A (with block_load fallback), and PF=2 prefetch.
template <int WM, int WG_T>
struct Q4S4GroupedEsimd {
    static constexpr int WN = WG_T * 16, TPS = WM / 8;
    static constexpr int BLK_H = WM >= 32 ? 32 : WM, CHUNKS = WM / BLK_H, SUB_TPS = BLK_H / 8;
    Q4S4GroupedArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        const int64_t g = (int64_t) ndi.get_group(0);
        const int t = (int) ndi.get_local_id(0);
        const int64_t per = a.tiles_m * a.tiles_n, e = g / per, r = g % per;
        int64_t m0 = 0, n0_base = 0;
        esimd_tile_coords(r, a.tiles_m, a.tiles_n, WM, WN, m0, n0_base);
        const int64_t n0 = n0_base + (int64_t) t * 16;
        const int64_t row0 = a.bounds[e], rows = a.bounds[e + 1] - row0;
        if (m0 >= rows || n0 >= a.n_out) return;
        const uint8_t* wx = a.wtab != nullptr ? a.wtab[e] + a.woff : a.w + (size_t) e * a.expert_bytes;
        const int64_t live = rows - m0 < WM ? rows - m0 : WM;
        const int64_t nb = a.K / 32;
        const bool use_2d = (reinterpret_cast<uintptr_t>(a.x8) & 63u) == 0u && a.K >= 64 && a.K <= (1 << 24) &&
                            (row0 + rows) <= (1 << 24);
        const auto* x8_u8 = reinterpret_cast<const uint8_t*>(a.x8);
        const unsigned surf_w = (unsigned) (a.K - 1);
        const unsigned surf_h = (unsigned) (row0 + rows - 1);
        const unsigned surf_p = surf_w;
        const simd<uint32_t, BLK_H> xsoff = simd<uint32_t, BLK_H>(0u, 1u) * (uint32_t) (nb * sizeof(float));

        simd<float, 128> acc[TPS];
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) acc[tp] = 0.0f;

        for (int64_t b = 0; b < nb; ++b) {
            if (b + 2 < nb) {
                prefetch_q4_0_tile_s4(wx, a.row_bytes, n0, a.n_out, b + 2);
                if (use_2d) {
#pragma unroll
                    for (int ch = 0; ch < CHUNKS; ++ch) {
                        const int64_t ch_r = (int64_t) ch * BLK_H;
                        if (ch_r < live) {
                            esimd_exp::lsc_prefetch_2d<uint8_t, 32, BLK_H, 1, esimd_exp::cache_hint::cached,
                                                       esimd_exp::cache_hint::cached>(
                                x8_u8, surf_w, surf_h, surf_p, (int) ((b + 2) * 32), (int) (row0 + m0 + ch_r));
                        }
                    }
                }
            }
            simd<int, 64> b_s4;
            simd<float, 16> ws;
            load_q4_0_tile_s4(wx, a.row_bytes, n0, a.n_out, b, b_s4, ws);
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                const int64_t ch_r = (int64_t) ch * BLK_H;
                if (ch_r >= live) break;
                const simd<int64_t, BLK_H> rlane(0, 1);
                const simd_mask<BLK_H> rok = (simd<int64_t, BLK_H>(ch_r) + rlane) < live;
                const simd<float, BLK_H> xsc = esimd_exp::lsc_gather<float, 1>(
                    a.xs + (row0 + m0 + ch_r) * nb + b, xsoff, rok, simd<float, BLK_H>(0.0f));
                if (use_2d) {
                    simd<uint8_t, BLK_H * 32> ab =
                        esimd_exp::lsc_load_2d<uint8_t, 32, BLK_H, 1, false, false>(
                            x8_u8, surf_w, surf_h, surf_p, (int) (b * 32), (int) (row0 + m0 + ch_r));
                    auto ab_i = ab.template bit_cast_view<int>();
#pragma unroll
                    for (int q = 0; q < SUB_TPS; ++q) {
                        const int tp = ch * SUB_TPS + q;
                        if ((int64_t) tp * 8 >= live) break;
                        const simd<int, 64> a_s8 = ab_i.template select<64, 1>(q * 64);
                        simd<int, 128> z = 0;
                        simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_s8);
                        simd<float, 128> cf = ci;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[tp].template select<16, 1>(i * 16) +=
                                cf.template select<16, 1>(i * 16) * (ws * (float) xsc[q * 8 + i]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < SUB_TPS; ++q) {
                        const int tp = ch * SUB_TPS + q;
                        const int64_t base_r = (int64_t) tp * 8;
                        if (base_r >= live) break;
                        simd<int, 64> a_s8 = 0;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int64_t rr = base_r + i;
                            if (rr < live) {
                                a_s8.template select<8, 1>(i * 8) =
                                    block_load<int, 8>(reinterpret_cast<const int*>(a.x8 + (row0 + m0 + rr) * a.K + b * 32));
                            }
                        }
                        simd<int, 128> z = 0;
                        simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_s8);
                        simd<float, 128> cf = ci;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            acc[tp].template select<16, 1>(i * 16) +=
                                cf.template select<16, 1>(i * 16) * (ws * (float) xsc[q * 8 + i]);
                    }
                }
            }
        }
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) {
            for (int i = 0; i < 8; ++i) {
                const int64_t rr = (int64_t) tp * 8 + i;
                if (rr >= live) break;
                const int64_t dst_row = (int64_t) a.ids[row0 + m0 + rr];
                float* out = a.dst + dst_row * a.ld_dst + n0;
                simd<float, 16> v = acc[tp].template select<16, 1>(i * 16);
                if (n0 + 16 <= a.n_out) {
                    block_store<float, 16>(out, v);
                } else {
                    for (int c = 0; c < 16 && n0 + c < a.n_out; ++c) out[c] = v[c];
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


// Predicated-guard deadlock-free Small-M (M <= 32) SLM Split-K Q4_0 s4 DPAS kernel (KS=4, WG_N=2 -> WN=32, 128-GRF).
template <int WM>
struct Q4S4GroupedSlmSplitKEsimd {
    static constexpr int KS = 4, WG_N = 2, WG_T = KS * WG_N, WN = WG_N * 16, TPS = WM / 8;
    static constexpr int BLK_H = 16, CHUNKS = WM / BLK_H, SUB_TPS = BLK_H / 8;
    static constexpr uint32_t THREAD_SLM = (uint32_t) WM * 16u * 4u;
    static constexpr uint32_t SLM_BYTES = (uint32_t) (KS - 1) * (uint32_t) WG_N * THREAD_SLM;
    Q4S4GroupedArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int64_t g = (int64_t) ndi.get_group(0);
        const int t = (int) ndi.get_local_id(0);
        const int ks = t / WG_N, tn = t % WG_N;
        const int64_t per = a.tiles_m * a.tiles_n, e = g / per, r = g % per;
        const int64_t m0 = (r % a.tiles_m) * WM;
        const int64_t n0 = (r / a.tiles_m) * WN + (int64_t) tn * 16;
        const int64_t row0 = a.bounds[e], rows = a.bounds[e + 1] - row0;
        if (m0 >= rows) return;   // WG-uniform
        const bool active = n0 < a.n_out;
        const int64_t live = rows - m0 < WM ? rows - m0 : WM;
        const int64_t nb = a.K / 32;
        const int64_t b_per = nb >= int64_t{2} * KS ? (((nb + KS - 1) / KS + 1) & ~int64_t{1}) : ((nb + KS - 1) / KS);
        const int64_t b0 = (int64_t) ks * b_per;
        const int64_t b1 = b0 + b_per < nb ? b0 + b_per : nb;

        simd<float, 128> acc[TPS];
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) acc[tp] = 0.0f;

        if (active) {
            const uint8_t* wx = a.wtab != nullptr ? a.wtab[e] + a.woff : a.w + (size_t) e * a.expert_bytes;
            const bool use_2d = (reinterpret_cast<uintptr_t>(a.x8) & 63u) == 0u && a.K >= 64 && a.K <= (1 << 24) &&
                                (row0 + rows) <= (1 << 24);
            const auto* x8_u8 = reinterpret_cast<const uint8_t*>(a.x8);
            const unsigned surf_w = (unsigned) (a.K - 1);
            const unsigned surf_h = (unsigned) (row0 + rows - 1);
            const unsigned surf_p = surf_w;
            const simd<uint32_t, BLK_H> xsoff = simd<uint32_t, BLK_H>(0u, 1u) * (uint32_t) (nb * sizeof(float));

            for (int64_t b = b0; b < b1; ++b) {
                if (b + 2 < b1) {
                    prefetch_q4_0_tile_s4(wx, a.row_bytes, n0, a.n_out, b + 2);
                    if (use_2d) {
#pragma unroll
                        for (int ch = 0; ch < CHUNKS; ++ch) {
                            const int64_t ch_r = (int64_t) ch * BLK_H;
                            if (ch_r < live) {
                                esimd_exp::lsc_prefetch_2d<uint8_t, 32, BLK_H, 1, esimd_exp::cache_hint::cached,
                                                           esimd_exp::cache_hint::cached>(
                                    x8_u8, surf_w, surf_h, surf_p, (int) ((b + 2) * 32), (int) (row0 + m0 + ch_r));
                            }
                        }
                    }
                }
                simd<int, 64> b_s4;
                simd<float, 16> ws;
                load_q4_0_tile_s4(wx, a.row_bytes, n0, a.n_out, b, b_s4, ws);
#pragma unroll
                for (int ch = 0; ch < CHUNKS; ++ch) {
                    const int64_t ch_r = (int64_t) ch * BLK_H;
                    if (ch_r >= live) break;
                    const simd<int64_t, BLK_H> rlane(0, 1);
                    const simd_mask<BLK_H> rok = (simd<int64_t, BLK_H>(ch_r) + rlane) < live;
                    const simd<float, BLK_H> xsc = esimd_exp::lsc_gather<float, 1>(
                        a.xs + (row0 + m0 + ch_r) * nb + b, xsoff, rok, simd<float, BLK_H>(0.0f));
                    if (use_2d) {
                        simd<uint8_t, BLK_H * 32> ab =
                            esimd_exp::lsc_load_2d<uint8_t, 32, BLK_H, 1, false, false>(
                                x8_u8, surf_w, surf_h, surf_p, (int) (b * 32), (int) (row0 + m0 + ch_r));
                        auto ab_i = ab.template bit_cast_view<int>();
#pragma unroll
                        for (int q = 0; q < SUB_TPS; ++q) {
                            const int tp = ch * SUB_TPS + q;
                            if ((int64_t) tp * 8 >= live) break;
                            const simd<int, 64> a_s8 = ab_i.template select<64, 1>(q * 64);
                            simd<int, 128> z = 0;
                            simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_s8);
                            simd<float, 128> cf = ci;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                acc[tp].template select<16, 1>(i * 16) +=
                                    cf.template select<16, 1>(i * 16) * (ws * (float) xsc[q * 8 + i]);
                        }
                    } else {
#pragma unroll
                        for (int q = 0; q < SUB_TPS; ++q) {
                            const int tp = ch * SUB_TPS + q;
                            const int64_t base_r = (int64_t) tp * 8;
                            if (base_r >= live) break;
                            simd<int, 64> a_s8 = 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const int64_t rr = base_r + i;
                                if (rr < live) {
                                    a_s8.template select<8, 1>(i * 8) = block_load<int, 8>(
                                        reinterpret_cast<const int*>(a.x8 + (row0 + m0 + rr) * a.K + b * 32));
                                }
                            }
                            simd<int, 128> z = 0;
                            simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_s8);
                            simd<float, 128> cf = ci;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                acc[tp].template select<16, 1>(i * 16) +=
                                    cf.template select<16, 1>(i * 16) * (ws * (float) xsc[q * 8 + i]);
                        }
                    }
                }
            }
            if (ks > 0) {
                const uint32_t base_off = (uint32_t) ((ks - 1) * WG_N + tn) * THREAD_SLM;
#pragma unroll
                for (int tp = 0; tp < TPS; ++tp) {
                    slm_block_store<float, 64>(base_off + (uint32_t) tp * 512u, acc[tp].template select<64, 1>(0),
                                               properties{alignment<16>});
                    slm_block_store<float, 64>(base_off + (uint32_t) tp * 512u + 256u,
                                               acc[tp].template select<64, 1>(64), properties{alignment<16>});
                }
            }
        }
        barrier();
        if (ks == 0 && active) {
#pragma unroll
            for (int s = 1; s < KS; ++s) {
                const uint32_t base_off = (uint32_t) ((s - 1) * WG_N + tn) * THREAD_SLM;
#pragma unroll
                for (int tp = 0; tp < TPS; ++tp) {
                    acc[tp].template select<64, 1>(0) +=
                        slm_block_load<float, 64>(base_off + (uint32_t) tp * 512u, properties{alignment<16>});
                    acc[tp].template select<64, 1>(64) +=
                        slm_block_load<float, 64>(base_off + (uint32_t) tp * 512u + 256u, properties{alignment<16>});
                }
            }
#pragma unroll
            for (int tp = 0; tp < TPS; ++tp) {
                for (int i = 0; i < 8; ++i) {
                    const int64_t rr = (int64_t) tp * 8 + i;
                    if (rr >= live) break;
                    const int64_t dst_row = (int64_t) a.ids[row0 + m0 + rr];
                    float* out = a.dst + dst_row * a.ld_dst + n0;
                    simd<float, 16> v = acc[tp].template select<16, 1>(i * 16);
                    if (n0 + 16 <= a.n_out) {
                        block_store<float, 16>(out, v);
                    } else {
                        for (int c = 0; c < 16 && n0 + c < a.n_out; ++c) out[c] = v[c];
                    }
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

struct Q4S4RepackedArgs {
    const uint8_t* w_vnni;   // [N / 16][K / 32] tiles of 288 bytes (16 fp16 scales + 64 int32 s4 VNNI)
    const float* x;          // [M, K] FP32
    float* y;                // [M, N] FP32
    int64_t M, N, K;
    int64_t tiles_m, tiles_n;
};

// Load-time-repacked s4 DPAS + 2-byte-plane (x = 256*hi + lo, s8 hi + u8 lo) 16-bit activation kernel.
// TWO_PLANE=false runs 1-plane s8 on the same repacked s4 VNNI layout for clean A/B comparison.
// Cooperative double-buffered SLM quantization shares A across all WG_T threads with 1 barrier/K-block + PANEL_N swizzle.
template <int WM, bool TWO_PLANE, int WG_T>
struct Q4S4RepackedEsimd {
    static constexpr int WN = WG_T * 16, TPS = WM / 8, RPT = WM / WG_T;
    static constexpr uint32_t A_HI_BYTES = (uint32_t) WM * 32u;
    static constexpr uint32_t A_LO_BYTES = TWO_PLANE ? (uint32_t) WM * 32u : 0u;
    static constexpr uint32_t XSC_BYTES = (uint32_t) WM * 4u;
    static constexpr uint32_t SLOT_BYTES = A_HI_BYTES + A_LO_BYTES + XSC_BYTES;
    static constexpr uint32_t SLM_BYTES = 2u * SLOT_BYTES;
    Q4S4RepackedArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int64_t g = (int64_t) ndi.get_group(0);
        const int t = (int) ndi.get_local_id(0);
        int64_t m0 = 0, n0_base = 0;
        esimd_tile_coords(g, a.tiles_m, a.tiles_n, WM, WN, m0, n0_base);
        if (m0 >= a.M) return;   // WG-uniform
        const int64_t n0 = n0_base + (int64_t) t * 16;
        const bool active = n0 < a.N;
        const int64_t live = a.M - m0 < WM ? a.M - m0 : WM;
        const int64_t nb = a.K / 32;
        const uint8_t* tile_base = active ? a.w_vnni + (size_t) (n0 / 16) * (size_t) nb * 288u : a.w_vnni;

        simd<float, 128> acc[TPS];
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) acc[tp] = 0.0f;

        for (int64_t b = 0; b < nb; ++b) {
            const uint32_t slot_off = (uint32_t) (b & 1) * SLOT_BYTES;
            // Cooperative quantization: each thread quantizes its RPT rows into double-buffered SLM.
            simd<int, RPT * 8> qhi = 0;
            simd<int, RPT * 8> qlo = 0;
            simd<float, RPT> qsc = 0.0f;
#pragma unroll
            for (int j = 0; j < RPT; ++j) {
                const int64_t rr = (int64_t) t * RPT + j;
                if (rr < live) {
                    const simd<float, 32> xf = block_load<float, 32>(a.x + (m0 + rr) * a.K + b * 32);
                    const float amax = hmax<float>(abs(xf));
                    if constexpr (TWO_PLANE) {
                        qsc[j] = amax * (1.0f / 32767.0f);
                        const float inv = amax > 0.0f ? 32767.0f / amax : 0.0f;
                        simd<int, 32> qi = rnde<float>(xf * inv);
                        simd<int8_t, 32> hi = qi >> 8;
                        simd<uint8_t, 32> lo = qi & 0xFF;
                        qhi.template select<8, 1>(j * 8) = hi.template bit_cast_view<int>();
                        qlo.template select<8, 1>(j * 8) = lo.template bit_cast_view<int>();
                    } else {
                        qsc[j] = amax * (1.0f / 127.0f);
                        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                        simd<int8_t, 32> q8 = rnde<float>(xf * inv);
                        qhi.template select<8, 1>(j * 8) = q8.template bit_cast_view<int>();
                    }
                }
            }
            slm_block_store<int, RPT * 8>(slot_off + (uint32_t) (t * RPT) * 32u, qhi, properties{alignment<16>});
            if constexpr (TWO_PLANE) {
                slm_block_store<int, RPT * 8>(slot_off + A_HI_BYTES + (uint32_t) (t * RPT) * 32u, qlo,
                                              properties{alignment<16>});
            }
            slm_block_store<float, RPT>(slot_off + A_HI_BYTES + A_LO_BYTES + (uint32_t) (t * RPT) * 4u, qsc,
                                        properties{alignment<4>});

            // Overlap global weight load + PF=2 prefetch with SLM store and barrier latency.
            simd<float, 16> ws = 0.0f;
            simd<int, 64> b_s4 = 0;
            if (active) {
                const uint8_t* tp_ptr = tile_base + (size_t) b * 288u;
                if (b + 2 < nb) {
                    const uint8_t* pf_ptr = tile_base + (size_t) (b + 2) * 288u;
                    esimd_exp::lsc_prefetch<uint32_t, 8, esimd_exp::lsc_data_size::default_size,
                                            esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                        reinterpret_cast<const uint32_t*>(pf_ptr));
                    esimd_exp::lsc_prefetch<int, 64, esimd_exp::lsc_data_size::default_size,
                                            esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                        reinterpret_cast<const int*>(pf_ptr + 32));
                }
                simd<uint16_t, 16> sc16 = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tp_ptr));
                simd<sycl::half, 16> sch = sc16.template bit_cast_view<sycl::half>();
                ws = sch;
                b_s4 = block_load<int, 64>(reinterpret_cast<const int*>(tp_ptr + 32));
            }
            barrier();
            if (active) {
                const simd<float, WM> xsc =
                    slm_block_load<float, WM>(slot_off + A_HI_BYTES + A_LO_BYTES, properties{alignment<16>});
#pragma unroll
                for (int tp = 0; tp < TPS; ++tp) {
                    if ((int64_t) tp * 8 >= live) break;
                    const simd<int, 64> a_hi =
                        slm_block_load<int, 64>(slot_off + (uint32_t) tp * 256u, properties{alignment<16>});
                    simd<int, 128> z = 0;
                    simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_hi);
                    if constexpr (TWO_PLANE) {
                        const simd<int, 64> a_lo = slm_block_load<int, 64>(
                            slot_off + A_HI_BYTES + (uint32_t) tp * 256u, properties{alignment<16>});
                        simd<int, 128> cl = dpas_s4_u8(z, b_s4, a_lo);
                        ci = (ci << 8) + cl;
                    }
                    simd<float, 128> cf = ci;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[tp].template select<16, 1>(i * 16) +=
                            cf.template select<16, 1>(i * 16) * (ws * (float) xsc[tp * 8 + i]);
                }
            }
        }
        if (!active) return;
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) {
            for (int i = 0; i < 8; ++i) {
                const int64_t rr = (int64_t) tp * 8 + i;
                if (rr >= live) break;
                block_store<float, 16>(a.y + (m0 + rr) * a.N + n0, acc[tp].template select<16, 1>(i * 16));
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


// Predicated-guard deadlock-free Small-M (M <= 32) SLM Split-K repacked s4 DPAS kernel (KS=4, WG_N=2 -> WN=32, 128-GRF).
template <int WM, bool TWO_PLANE>
struct Q4S4RepackedSlmSplitKEsimd {
    static constexpr int KS = 4, WG_N = 2, WG_T = KS * WG_N, WN = WG_N * 16, TPS = WM / 8, RPT = WM / WG_N;
    static constexpr uint32_t A_HI_BYTES = (uint32_t) WM * 32u;
    static constexpr uint32_t A_LO_BYTES = TWO_PLANE ? (uint32_t) WM * 32u : 0u;
    static constexpr uint32_t XSC_BYTES = (uint32_t) WM * 4u;
    static constexpr uint32_t SLOT_BYTES = A_HI_BYTES + A_LO_BYTES + XSC_BYTES;
    static constexpr uint32_t STAGE_SLM = 2u * (uint32_t) KS * SLOT_BYTES;
    static constexpr uint32_t THREAD_SLM = (uint32_t) WM * 16u * 4u;
    static constexpr uint32_t RED_SLM = (uint32_t) (KS - 1) * (uint32_t) WG_N * THREAD_SLM;
    static constexpr uint32_t SLM_BYTES = STAGE_SLM > RED_SLM ? STAGE_SLM : RED_SLM;
    Q4S4RepackedArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int64_t g = (int64_t) ndi.get_group(0);
        const int t = (int) ndi.get_local_id(0);
        const int ks = t / WG_N, tn = t % WG_N;
        const int64_t m0 = (g % a.tiles_m) * WM;
        const int64_t n0 = (g / a.tiles_m) * WN + (int64_t) tn * 16;
        if (m0 >= a.M) return;   // WG-uniform
        const bool active = n0 < a.N;
        const int64_t live = a.M - m0 < WM ? a.M - m0 : WM;
        const int64_t nb = a.K / 32;
        const int64_t b_steps = (nb + KS - 1) / KS;
        const int64_t b0 = (int64_t) ks * b_steps;
        const uint8_t* tile_base = active ? a.w_vnni + (size_t) (n0 / 16) * (size_t) nb * 288u : a.w_vnni;

        simd<float, 128> acc[TPS];
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) acc[tp] = 0.0f;

        for (int64_t s = 0; s < b_steps; ++s) {
            const int64_t b = b0 + s;
            const bool in_k = b < nb;
            const uint32_t slot_off = ((uint32_t) (s & 1) * (uint32_t) KS + (uint32_t) ks) * SLOT_BYTES;
            if (in_k) {
                simd<float, RPT> qsc = 0.0f;
#pragma unroll
                for (int cg = 0; cg < RPT / 8; ++cg) {
                    simd<int, 64> qhi = 0;
                    simd<int, 64> qlo = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int row_i = cg * 8 + j;
                        const int64_t rr = (int64_t) tn * RPT + row_i;
                        if (rr < live) {
                            const simd<float, 32> xf = block_load<float, 32>(a.x + (m0 + rr) * a.K + b * 32);
                            const float amax = hmax<float>(abs(xf));
                            if constexpr (TWO_PLANE) {
                                qsc[row_i] = amax * (1.0f / 32767.0f);
                                const float inv = amax > 0.0f ? 32767.0f / amax : 0.0f;
                                simd<int, 32> qi = rnde<float>(xf * inv);
                                simd<int8_t, 32> hi = qi >> 8;
                                simd<uint8_t, 32> lo = qi & 0xFF;
                                qhi.template select<8, 1>(j * 8) = hi.template bit_cast_view<int>();
                                qlo.template select<8, 1>(j * 8) = lo.template bit_cast_view<int>();
                            } else {
                                qsc[row_i] = amax * (1.0f / 127.0f);
                                const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                                simd<int8_t, 32> q8 = rnde<float>(xf * inv);
                                qhi.template select<8, 1>(j * 8) = q8.template bit_cast_view<int>();
                            }
                        }
                    }
                    const uint32_t row_off = (uint32_t) (tn * RPT + cg * 8) * 32u;
                    slm_block_store<int, 64>(slot_off + row_off, qhi, properties{alignment<16>});
                    if constexpr (TWO_PLANE) {
                        slm_block_store<int, 64>(slot_off + A_HI_BYTES + row_off, qlo, properties{alignment<16>});
                    }
                }
                slm_block_store<float, RPT>(slot_off + A_HI_BYTES + A_LO_BYTES + (uint32_t) (tn * RPT) * 4u, qsc,
                                            properties{alignment<16>});
            }
            simd<float, 16> ws = 0.0f;
            simd<int, 64> b_s4 = 0;
            if (in_k && active) {
                const uint8_t* tp_ptr = tile_base + (size_t) b * 288u;
                if (s + 2 < b_steps && b + 2 < nb) {
                    const uint8_t* pf_ptr = tile_base + (size_t) (b + 2) * 288u;
                    esimd_exp::lsc_prefetch<int, 64, esimd_exp::lsc_data_size::default_size,
                                            esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                        reinterpret_cast<const int*>(pf_ptr + 32));
                }
                simd<uint16_t, 16> sc16 = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tp_ptr));
                simd<sycl::half, 16> sch = sc16.template bit_cast_view<sycl::half>();
                ws = sch;
                b_s4 = block_load<int, 64>(reinterpret_cast<const int*>(tp_ptr + 32));
            }
            barrier();
            if (in_k && active) {
                const simd<float, WM> xsc =
                    slm_block_load<float, WM>(slot_off + A_HI_BYTES + A_LO_BYTES, properties{alignment<16>});
#pragma unroll
                for (int tp = 0; tp < TPS; ++tp) {
                    if ((int64_t) tp * 8 >= live) break;
                    const simd<int, 64> a_hi =
                        slm_block_load<int, 64>(slot_off + (uint32_t) tp * 256u, properties{alignment<16>});
                    simd<int, 128> z = 0;
                    simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_hi);
                    if constexpr (TWO_PLANE) {
                        const simd<int, 64> a_lo = slm_block_load<int, 64>(
                            slot_off + A_HI_BYTES + (uint32_t) tp * 256u, properties{alignment<16>});
                        simd<int, 128> cl = dpas_s4_u8(z, b_s4, a_lo);
                        ci = (ci << 8) + cl;
                    }
                    simd<float, 128> cf = ci;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[tp].template select<16, 1>(i * 16) +=
                            cf.template select<16, 1>(i * 16) * (ws * (float) xsc[tp * 8 + i]);
                }
            }
        }
        barrier();   // Finish all SLM reads from A-staging before reusing SLM for Split-K reduction.
        if (ks > 0 && active) {
            const uint32_t base_off = (uint32_t) ((ks - 1) * WG_N + tn) * THREAD_SLM;
#pragma unroll
            for (int tp = 0; tp < TPS; ++tp) {
                slm_block_store<float, 64>(base_off + (uint32_t) tp * 512u, acc[tp].template select<64, 1>(0),
                                           properties{alignment<16>});
                slm_block_store<float, 64>(base_off + (uint32_t) tp * 512u + 256u, acc[tp].template select<64, 1>(64),
                                           properties{alignment<16>});
            }
        }
        barrier();
        if (ks == 0 && active) {
#pragma unroll
            for (int s = 1; s < KS; ++s) {
                const uint32_t base_off = (uint32_t) ((s - 1) * WG_N + tn) * THREAD_SLM;
#pragma unroll
                for (int tp = 0; tp < TPS; ++tp) {
                    acc[tp].template select<64, 1>(0) +=
                        slm_block_load<float, 64>(base_off + (uint32_t) tp * 512u, properties{alignment<16>});
                    acc[tp].template select<64, 1>(64) +=
                        slm_block_load<float, 64>(base_off + (uint32_t) tp * 512u + 256u, properties{alignment<16>});
                }
            }
#pragma unroll
            for (int tp = 0; tp < TPS; ++tp) {
                for (int i = 0; i < 8; ++i) {
                    const int64_t rr = (int64_t) tp * 8 + i;
                    if (rr >= live) break;
                    block_store<float, 16>(a.y + (m0 + rr) * a.N + n0, acc[tp].template select<16, 1>(i * 16));
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// Producer/consumer named_barrier GEMM prototype on Xe2 ESIMD (double-buffered SLM tiles, 4 producers + 4 consumers).
// Kept opt-in unless measured faster than Q4S4RepackedEsimd under intel/llvm on cold weights.
template <int WM, bool TWO_PLANE>
struct Q4S4NamedBarrierEsimd {
    static constexpr int PROD_T = 4, WN = PROD_T * 16, TPS = WM / 8;
    static constexpr uint32_t TILE_BYTES = 288u;   // 32 B scales + 256 B s4 VNNI
    static constexpr uint32_t STAGE_BYTES = (uint32_t) PROD_T * TILE_BYTES;
    static constexpr uint32_t SLM_BYTES = 2u * STAGE_BYTES;
    Q4S4RepackedArgs a;

    void operator()(sycl::nd_item<2> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        named_barrier_init<5>();
        const int64_t m0 = (int64_t) ndi.get_group(0) * WM;
        const int t = (int) ndi.get_local_id(1);
        const bool is_prod = t < PROD_T;
        const int lane_t = is_prod ? t : t - PROD_T;
        const int64_t n0 = (int64_t) ndi.get_group(1) * WN + (int64_t) lane_t * 16;
        const int64_t nb = a.K / 32;
        const bool live_col = m0 < a.M && n0 < a.N;
        const uint8_t* tile_base = live_col ? a.w_vnni + (size_t) (n0 / 16) * (size_t) nb * 288u : a.w_vnni;

        if (is_prod) {
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t st = (uint8_t) (b & 1);
                if (b >= 2) {
                    named_barrier_signal<false>((uint8_t) (3 + st), 2, PROD_T, PROD_T);
                    named_barrier_wait((uint8_t) (3 + st));
                }
                const uint32_t dst_off = st * STAGE_BYTES + (uint32_t) lane_t * TILE_BYTES;
                const uint8_t* tp_ptr = tile_base + (size_t) b * 288u;
                simd<uint16_t, 16> sc16 = block_load<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tp_ptr));
                simd<int, 64> b_s4 = block_load<int, 64>(reinterpret_cast<const int*>(tp_ptr + 32));
                slm_block_store<uint16_t, 16>(dst_off, sc16);
                slm_block_store<int, 64>(dst_off + 32u, b_s4);
                named_barrier_signal<true>((uint8_t) (1 + st), 1, PROD_T, PROD_T);
            }
            return;
        }

        const int64_t live = m0 < a.M ? (a.M - m0 < WM ? a.M - m0 : WM) : 0;
        simd<float, 128> acc[TPS];
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) acc[tp] = 0.0f;

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t st = (uint8_t) (b & 1);
            named_barrier_signal<false>((uint8_t) (1 + st), 2, PROD_T, PROD_T);
            named_barrier_wait((uint8_t) (1 + st));
            const uint32_t src_off = st * STAGE_BYTES + (uint32_t) lane_t * TILE_BYTES;
            simd<uint16_t, 16> sc16 = slm_block_load<uint16_t, 16>(src_off);
            simd<int, 64> b_s4 = slm_block_load<int, 64>(src_off + 32u);
            if (b + 2 < nb) named_barrier_signal<false>((uint8_t) (3 + st), 1, PROD_T, PROD_T);
            if (!live_col) continue;
            simd<sycl::half, 16> sch = sc16.template bit_cast_view<sycl::half>();
            simd<float, 16> ws = sch;
#pragma unroll
            for (int tp = 0; tp < TPS; ++tp) {
                const int64_t base_r = (int64_t) tp * 8;
                if (base_r >= live) break;
                simd<int, 64> a_hi = 0, a_lo = 0;
                float xsc[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t rr = base_r + i;
                    if (rr < live) {
                        simd<float, 32> xf = block_load<float, 32>(a.x + (m0 + rr) * a.K + b * 32);
                        const float amax = hmax<float>(abs(xf));
                        if constexpr (TWO_PLANE) {
                            xsc[i] = amax * (1.0f / 32767.0f);
                            const float inv = amax > 0.0f ? 32767.0f / amax : 0.0f;
                            simd<int, 32> qi = rnde<float>(xf * inv);
                            simd<int8_t, 32> hi = qi >> 8;
                            simd<uint8_t, 32> lo = qi & 0xFF;
                            a_hi.template select<8, 1>(i * 8) = hi.template bit_cast_view<int>();
                            a_lo.template select<8, 1>(i * 8) = lo.template bit_cast_view<int>();
                        } else {
                            xsc[i] = amax * (1.0f / 127.0f);
                            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                            simd<int8_t, 32> q8 = rnde<float>(xf * inv);
                            a_hi.template select<8, 1>(i * 8) = q8.template bit_cast_view<int>();
                        }
                    } else {
                        xsc[i] = 0.0f;
                    }
                }
                simd<int, 128> z = 0;
                simd<int, 128> ci = dpas_s4_s8(z, b_s4, a_hi);
                if constexpr (TWO_PLANE) {
                    simd<int, 128> cl = dpas_s4_u8(z, b_s4, a_lo);
                    ci = (ci << 8) + cl;
                }
                simd<float, 128> cf = ci;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    acc[tp].template select<16, 1>(i * 16) += cf.template select<16, 1>(i * 16) * (ws * xsc[i]);
            }
        }
        if (!live_col) return;
#pragma unroll
        for (int tp = 0; tp < TPS; ++tp) {
            for (int i = 0; i < 8; ++i) {
                const int64_t rr = (int64_t) tp * 8 + i;
                if (rr >= live) break;
                block_store<float, 16>(a.y + (m0 + rr) * a.N + n0, acc[tp].template select<16, 1>(i * 16));
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};


#if STRATA_ESIMD_BODY
template <int VL>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, VL> bf16_rne_v(simd<float, VL> v) {
    simd<uint32_t, VL> u = v.template bit_cast_view<uint32_t>();
    u += 0x7FFFu + ((u >> 16) & 1u);
    return simd<uint16_t, VL>(u >> 16);
}
template <int VL>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, VL> bf16_to_f32_v(const simd<uint16_t, VL>& v) {
    simd<uint32_t, VL> u = simd<uint32_t, VL>(v) << 16;
    return u.template bit_cast_view<float>();
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, COLS> hc_load_f32(const float* p) {
    simd<float, COLS> v;
    v.template select<64, 1>(0) = block_load<float, 64>(p, properties{alignment<32>});
    v.template select<64, 1>(64) = block_load<float, 64>(p + 64, properties{alignment<32>});
    if constexpr (COLS == 160) v.template select<32, 1>(128) = block_load<float, 32>(p + 128, properties{alignment<32>});
    return v;
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void hc_store_f32(float* p, simd<float, COLS> v) {
    block_store<float, 64>(p, v.template select<64, 1>(0), properties{alignment<32>});
    block_store<float, 64>(p + 64, v.template select<64, 1>(64), properties{alignment<32>});
    if constexpr (COLS == 160)
        block_store<float, 32>(p + 128, v.template select<32, 1>(128), properties{alignment<32>});
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, COLS> hc_load_u16(const uint16_t* p) {
    if constexpr (COLS == 128) {
        simd<uint32_t, 64> u =
            block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(p), properties{alignment<32>});
        return u.template bit_cast_view<uint16_t>();
    } else {
        static_assert(COLS == 160);
        simd<uint16_t, 160> v;
        simd<uint32_t, 64> u0 =
            block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(p), properties{alignment<32>});
        simd<uint32_t, 16> u1 =
            block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(p + 128), properties{alignment<32>});
        v.template select<128, 1>(0) = u0.template bit_cast_view<uint16_t>();
        v.template select<32, 1>(128) = u1.template bit_cast_view<uint16_t>();
        return v;
    }
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, COLS> hc_load_f32_str(const float* p) {
    simd<float, COLS> v;
    v.template select<64, 1>(0) = esimd_exp::lsc_block_load<float, 64, esimd_exp::lsc_data_size::default_size,
                                                            esimd_exp::cache_hint::streaming,
                                                            esimd_exp::cache_hint::uncached>(p);
    v.template select<64, 1>(64) = esimd_exp::lsc_block_load<float, 64, esimd_exp::lsc_data_size::default_size,
                                                             esimd_exp::cache_hint::streaming,
                                                             esimd_exp::cache_hint::uncached>(p + 64);
    if constexpr (COLS == 160)
        v.template select<32, 1>(128) = esimd_exp::lsc_block_load<float, 32, esimd_exp::lsc_data_size::default_size,
                                                                  esimd_exp::cache_hint::streaming,
                                                                  esimd_exp::cache_hint::uncached>(p + 128);
    return v;
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void hc_store_f32_str(float* p, simd<float, COLS> v) {
    esimd_exp::lsc_block_store<float, 64, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::streaming,
                               esimd_exp::cache_hint::uncached>(p, v.template select<64, 1>(0));
    esimd_exp::lsc_block_store<float, 64, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::streaming,
                               esimd_exp::cache_hint::uncached>(p + 64, v.template select<64, 1>(64));
    if constexpr (COLS == 160)
        esimd_exp::lsc_block_store<float, 32, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::streaming,
                                   esimd_exp::cache_hint::uncached>(p + 128, v.template select<32, 1>(128));
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, COLS> hc_load_u16_str(const uint16_t* p) {
    if constexpr (COLS == 128) {
        simd<uint32_t, 64> u = esimd_exp::lsc_block_load<uint32_t, 64, esimd_exp::lsc_data_size::default_size,
                                                         esimd_exp::cache_hint::streaming,
                                                         esimd_exp::cache_hint::uncached>(
            reinterpret_cast<const uint32_t*>(p));
        return u.template bit_cast_view<uint16_t>();
    } else {
        static_assert(COLS == 160);
        simd<uint16_t, 160> v;
        simd<uint32_t, 64> u0 = esimd_exp::lsc_block_load<uint32_t, 64, esimd_exp::lsc_data_size::default_size,
                                                          esimd_exp::cache_hint::streaming,
                                                          esimd_exp::cache_hint::uncached>(
            reinterpret_cast<const uint32_t*>(p));
        simd<uint32_t, 16> u1 = esimd_exp::lsc_block_load<uint32_t, 16, esimd_exp::lsc_data_size::default_size,
                                                          esimd_exp::cache_hint::streaming,
                                                          esimd_exp::cache_hint::uncached>(
            reinterpret_cast<const uint32_t*>(p + 128));
        v.template select<128, 1>(0) = u0.template bit_cast_view<uint16_t>();
        v.template select<32, 1>(128) = u1.template bit_cast_view<uint16_t>();
        return v;
    }
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void hc_store_u16_str(uint16_t* p, simd<uint16_t, COLS> v) {
    if constexpr (COLS == 128) {
        esimd_exp::lsc_block_store<uint32_t, 64, esimd_exp::lsc_data_size::default_size,
                                   esimd_exp::cache_hint::streaming, esimd_exp::cache_hint::uncached>(
            reinterpret_cast<uint32_t*>(p), v.template bit_cast_view<uint32_t>());
    } else {
        static_assert(COLS == 160);
        simd<uint16_t, 128> v0 = v.template select<128, 1>(0);
        simd<uint16_t, 32> v1 = v.template select<32, 1>(128);
        esimd_exp::lsc_block_store<uint32_t, 64, esimd_exp::lsc_data_size::default_size,
                                   esimd_exp::cache_hint::streaming, esimd_exp::cache_hint::uncached>(
            reinterpret_cast<uint32_t*>(p), v0.template bit_cast_view<uint32_t>());
        esimd_exp::lsc_block_store<uint32_t, 16, esimd_exp::lsc_data_size::default_size,
                                   esimd_exp::cache_hint::streaming, esimd_exp::cache_hint::uncached>(
            reinterpret_cast<uint32_t*>(p + 128), v1.template bit_cast_view<uint32_t>());
    }
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void hc_store_u16_wb(uint16_t* p, simd<uint16_t, COLS> v) {
    if constexpr (COLS == 128) {
        esimd_exp::lsc_block_store<uint32_t, 64, esimd_exp::lsc_data_size::default_size,
                                   esimd_exp::cache_hint::uncached, esimd_exp::cache_hint::write_back>(
            reinterpret_cast<uint32_t*>(p), v.template bit_cast_view<uint32_t>());
    } else {
        static_assert(COLS == 160);
        simd<uint16_t, 128> v0 = v.template select<128, 1>(0);
        simd<uint16_t, 32> v1 = v.template select<32, 1>(128);
        esimd_exp::lsc_block_store<uint32_t, 64, esimd_exp::lsc_data_size::default_size,
                                   esimd_exp::cache_hint::uncached, esimd_exp::cache_hint::write_back>(
            reinterpret_cast<uint32_t*>(p), v0.template bit_cast_view<uint32_t>());
        esimd_exp::lsc_block_store<uint32_t, 16, esimd_exp::lsc_data_size::default_size,
                                   esimd_exp::cache_hint::uncached, esimd_exp::cache_hint::write_back>(
            reinterpret_cast<uint32_t*>(p + 128), v1.template bit_cast_view<uint32_t>());
    }
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void hc_store_u16(uint16_t* p, simd<uint16_t, COLS> v) {
    if constexpr (COLS == 128) {
        block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(p), v.template bit_cast_view<uint32_t>(),
                                  properties{alignment<32>});
    } else {
        static_assert(COLS == 160);
        simd<uint16_t, 128> v0 = v.template select<128, 1>(0);
        simd<uint16_t, 32> v1 = v.template select<32, 1>(128);
        block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(p), v0.template bit_cast_view<uint32_t>(),
                                  properties{alignment<32>});
        block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(p + 128), v1.template bit_cast_view<uint32_t>(),
                                  properties{alignment<32>});
    }
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, COLS> hc_fma(const simd<float, COLS>& a, float b, const simd<float, COLS>& c) {
#pragma clang fp contract(fast)
    return a * b + c;
}
template <int COLS>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float hc_sum_sq(simd<float, COLS> v) {
#pragma clang fp contract(fast)
    if constexpr (COLS == 128) {
        simd<float, 64> s = v.template select<64, 1>(0) * v.template select<64, 1>(0) +
                            v.template select<64, 1>(64) * v.template select<64, 1>(64);
        return reduce<float>(s, std::plus<>{});
    } else {
        static_assert(COLS == 160);
        simd<float, 32> s = v.template select<32, 1>(0) * v.template select<32, 1>(0) +
                            v.template select<32, 1>(32) * v.template select<32, 1>(32) +
                            v.template select<32, 1>(64) * v.template select<32, 1>(64) +
                            v.template select<32, 1>(96) * v.template select<32, 1>(96) +
                            v.template select<32, 1>(128) * v.template select<32, 1>(128);
        return reduce<float>(s, std::plus<>{});
    }
}
#endif

struct HcDownSiluArgs {
    const uint16_t* xn16;
    const uint16_t* w_down;
    uint16_t* lo16;
    int64_t T, D, LR;
    float pre_scale;
};

// Zero-SLM, zero-barrier single-pass Xe2 ESIMD BF16 down-projection + SiLU.
// All WG_T threads share the same 32x16 BF16 xn16 tile in Xe-core L1, reading xn16 from DRAM once across all LR cols.
template <int CN, int WG_T>
struct HcDownSiluEsimd {
    static constexpr int BM = 32;
    HcDownSiluArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        const int64_t m0 = (int64_t) ndi.get_group(0) * BM;
        const int t = (int) ndi.get_local_id(0);
        if (m0 >= a.T) return;
        const auto* x_u8 = reinterpret_cast<const uint8_t*>(a.xn16);
        const auto* w_u32 = reinterpret_cast<const uint32_t*>(a.w_down);
        const unsigned surf_w = (unsigned) (a.D * 2 - 1);
        const unsigned surf_h_x = (unsigned) (a.T - 1);
        const unsigned surf_h_w = (unsigned) (a.LR - 1);

        simd<float, 128> acc[CN][4];
#pragma unroll
        for (int ci = 0; ci < CN; ++ci) {
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[ci][q] = 0.0f;
        }

        for (int64_t k0 = 0; k0 < a.D; k0 += 32) {
            if (k0 + 64 < a.D) {
                esimd_exp::lsc_prefetch_2d<uint8_t, 32, 32, 2, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                    x_u8, surf_w, surf_h_x, surf_w, (int) ((k0 + 64) * 2), (int) m0);
#pragma unroll
                for (int ci = 0; ci < CN; ++ci) {
                    const int n0 = (t * CN + ci) * 16;
                    esimd_exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, esimd_exp::cache_hint::cached,
                                               esimd_exp::cache_hint::cached>(
                        w_u32, surf_w, surf_h_w, surf_w, (int) ((k0 + 64) / 2), n0);
                }
            }
            simd<uint8_t, 2048> ax =
                esimd_exp::lsc_load_2d<uint8_t, 32, 32, 2, false, false, esimd_exp::cache_hint::cached,
                                       esimd_exp::cache_hint::cached>(
                    x_u8, surf_w, surf_h_x, surf_w, (int) (k0 * 2), (int) m0);
            auto ax32 = ax.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int w_x = (int) ((k0 + (int64_t) ks * 16) / 2);
#pragma unroll
                for (int ci = 0; ci < CN; ++ci) {
                    const int n0 = (t * CN + ci) * 16;
                    const simd<uint32_t, 128> bw =
                        esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esimd_exp::cache_hint::cached,
                                               esimd_exp::cache_hint::cached>(
                            w_u32, surf_w, surf_h_w, surf_w, w_x, n0);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        acc[ci][q] = dpas_bf16(acc[ci][q], bw, ax32.template select<64, 1>(ks * 256 + q * 64));
                    }
                }
            }
        }

#pragma unroll
        for (int ci = 0; ci < CN; ++ci) {
            const int64_t n0 = ((int64_t) t * CN + ci) * 16;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int64_t row = m0 + (int64_t) q * 8 + r;
                    if (row >= a.T) break;
                    const simd<float, 16> xv = acc[ci][q].template select<16, 1>(r * 16) * a.pre_scale;
                    const simd<float, 16> sv = xv / (1.0f + exp(-xv));
                    simd<uint16_t, 16> lo_h = bf16_rne16(sv);
                    esimd_exp::lsc_block_store<uint32_t, 8, esimd_exp::lsc_data_size::default_size,
                                               esimd_exp::cache_hint::uncached, esimd_exp::cache_hint::write_back>(
                        reinterpret_cast<uint32_t*>(a.lo16 + row * a.LR + n0),
                        lo_h.template bit_cast_view<uint32_t>());
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

// 2D-tiled Xe2 ESIMD BF16 HC down-projection + SiLU for LR=256 and T >= 256.
// CN=1 (BN=64, 16 cols/thr) doubles WG count to 128 WGs (100% 32-core occupancy) at T=2048 and 64 WGs at T=1024;
// CN=2 (BN=128, 32 cols/thr) maximizes xn16 register reuse once T >= 4096. Steps K by 32 BF16 (64-byte full cacheline)
// via NBlocks=2 2D loads, halving xn16 LSC load and prefetch messages.
template <int CN>
struct HcDownSilu2DEsimd {
    static constexpr int TM = 2;
    static constexpr int TN = 4;
    static constexpr int BM = TM * 32;            // 64
    static constexpr int BN = TN * CN * 16;       // 64 (CN=1) or 128 (CN=2)
    static constexpr int WG = TM * TN;            // 8
    HcDownSiluArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        const int64_t n_tiles = a.LR / BN;
        const int64_t g = (int64_t) ndi.get_group(0);
        const int64_t gm = g / n_tiles;
        const int64_t gn = g - gm * n_tiles;
        const int tid = (int) ndi.get_local_id(0);
        const int tm = tid / TN;
        const int tn = tid % TN;
        const int64_t m0 = gm * BM + (int64_t) tm * 32;
        const int64_t n0 = gn * BN + (int64_t) tn * ((int64_t) CN * 16);
        if (m0 >= a.T) return;

        const auto* x_u8 = reinterpret_cast<const uint8_t*>(a.xn16);
        const auto* w_u32 = reinterpret_cast<const uint32_t*>(a.w_down);
        const unsigned surf_w = (unsigned) (a.D * 2 - 1);
        const unsigned surf_h_x = (unsigned) (a.T - 1);
        const unsigned surf_h_w = (unsigned) (a.LR - 1);

        simd<float, 128> acc0[4];
        [[maybe_unused]] simd<float, 128> acc1[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc0[q] = 0.0f;
            if constexpr (CN == 2) acc1[q] = 0.0f;
        }

        for (int64_t k0 = 0; k0 < a.D; k0 += 32) {
            if (k0 + 64 < a.D) {
                esimd_exp::lsc_prefetch_2d<uint8_t, 32, 32, 2, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                    x_u8, surf_w, surf_h_x, surf_w, (int) ((k0 + 64) * 2), (int) m0);
                esimd_exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                    w_u32, surf_w, surf_h_w, surf_w, (int) ((k0 + 64) / 2), (int) n0);
                if constexpr (CN == 2) {
                    esimd_exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, esimd_exp::cache_hint::cached,
                                               esimd_exp::cache_hint::cached>(
                        w_u32, surf_w, surf_h_w, surf_w, (int) ((k0 + 64) / 2), (int) (n0 + 16));
                }
            }
            simd<uint8_t, 2048> ax =
                esimd_exp::lsc_load_2d<uint8_t, 32, 32, 2, false, false, esimd_exp::cache_hint::cached,
                                       esimd_exp::cache_hint::cached>(
                    x_u8, surf_w, surf_h_x, surf_w, (int) (k0 * 2), (int) m0);
            auto ax32 = ax.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int w_x = (int) ((k0 + (int64_t) ks * 16) / 2);
                const simd<uint32_t, 128> bw0 =
                    esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                        w_u32, surf_w, surf_h_w, surf_w, w_x, (int) n0);
                if constexpr (CN == 2) {
                    const simd<uint32_t, 128> bw1 =
                        esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esimd_exp::cache_hint::cached,
                                               esimd_exp::cache_hint::cached>(
                            w_u32, surf_w, surf_h_w, surf_w, w_x, (int) (n0 + 16));
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const simd<uint32_t, 64> aq = ax32.template select<64, 1>(ks * 256 + q * 64);
                        acc0[q] = dpas_bf16(acc0[q], bw0, aq);
                        acc1[q] = dpas_bf16(acc1[q], bw1, aq);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const simd<uint32_t, 64> aq = ax32.template select<64, 1>(ks * 256 + q * 64);
                        acc0[q] = dpas_bf16(acc0[q], bw0, aq);
                    }
                }
            }
        }

#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int64_t row = m0 + (int64_t) q * 8 + r;
                if (row >= a.T) break;
                const simd<float, 16> x0 = acc0[q].template select<16, 1>(r * 16) * a.pre_scale;
                if constexpr (CN == 2) {
                    const simd<float, 16> x1 = acc1[q].template select<16, 1>(r * 16) * a.pre_scale;
                    simd<uint16_t, 32> h32;
                    h32.template select<16, 1>(0) = bf16_rne16(x0 / (1.0f + exp(-x0)));
                    h32.template select<16, 1>(16) = bf16_rne16(x1 / (1.0f + exp(-x1)));
                    esimd_exp::lsc_block_store<uint32_t, 16, esimd_exp::lsc_data_size::default_size,
                                               esimd_exp::cache_hint::uncached, esimd_exp::cache_hint::write_back>(
                        reinterpret_cast<uint32_t*>(a.lo16 + row * a.LR + n0),
                        h32.template bit_cast_view<uint32_t>());
                } else {
                    simd<uint16_t, 16> h16 = bf16_rne16(x0 / (1.0f + exp(-x0)));
                    esimd_exp::lsc_block_store<uint32_t, 8, esimd_exp::lsc_data_size::default_size,
                                               esimd_exp::cache_hint::uncached, esimd_exp::cache_hint::write_back>(
                        reinterpret_cast<uint32_t*>(a.lo16 + row * a.LR + n0),
                        h16.template bit_cast_view<uint32_t>());
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

struct FusedGrUpMixArgs {
    const uint16_t* lo16;
    const uint16_t* w_up;
    const uint16_t* xn16;
    float* mixed;
    uint16_t* mixed16;
    uint16_t* mixed_h;
    uint16_t* mixed16_lo;
    int64_t T, N, LR, tiles_m, tiles_n;
};

// Zero-SLM, zero-barrier Xe2 ESIMD BF16 up-projection + sigmoid + HC stream mix.
// Processes one HC stream c=0..3 per outer pass so WM=32 fits in 128-GRF mode (2x occupancy) while lo16 stays
// L1-hot across streams and xn16 is fetched with coalesced 2D block loads (zero m.gated VRAM traffic).
template <int WM, int WG_T>
struct FusedGrUpMixEsimd {
    static constexpr int WN = WG_T * 16;
    static constexpr int TPS = WM / 8;
    static_assert(WM == 32 && TPS == 4);
    FusedGrUpMixArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        const int64_t g = (int64_t) ndi.get_group(0);
        const int t = (int) ndi.get_local_id(0);
        int64_t m0 = 0, n0_base = 0;
        esimd_tile_coords(g, a.tiles_m, a.tiles_n, WM, WN, m0, n0_base);
        const int64_t n0 = n0_base + (int64_t) t * 16;
        if (m0 >= a.T || n0 >= a.N) return;

        const auto* lo_u8 = reinterpret_cast<const uint8_t*>(a.lo16);
        const auto* w_u32 = reinterpret_cast<const uint32_t*>(a.w_up);
        const auto* xn_u16 = a.xn16;
        const unsigned surf_w = (unsigned) (a.LR * 2 - 1);
        const unsigned surf_h_lo = (unsigned) (a.T - 1);
        const unsigned surf_h_w = (unsigned) (4 * a.N - 1);
        const unsigned surf_w_xn = (unsigned) (4 * a.N * 2 - 1);

        simd<float, 128> mix[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) mix[q] = 0.0f;

        for (int c = 0; c < 4; ++c) {
            simd<float, 128> acc[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[q] = 0.0f;

            for (int64_t k0 = 0; k0 < a.LR; k0 += 16) {
                const simd<uint32_t, 128> bw = esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    w_u32, surf_w, surf_h_w, surf_w, (int) (k0 / 2), (int) (c * a.N + n0));
                simd<uint8_t, 512> ax0 = esimd_exp::lsc_load_2d<uint8_t, 32, 16, 1, false, false>(
                    lo_u8, surf_w, surf_h_lo, surf_w, (int) (k0 * 2), (int) m0);
                auto ax0_32 = ax0.template bit_cast_view<uint32_t>();
                acc[0] = dpas_bf16(acc[0], bw, ax0_32.template select<64, 1>(0));
                acc[1] = dpas_bf16(acc[1], bw, ax0_32.template select<64, 1>(64));
                simd<uint8_t, 512> ax1 = esimd_exp::lsc_load_2d<uint8_t, 32, 16, 1, false, false>(
                    lo_u8, surf_w, surf_h_lo, surf_w, (int) (k0 * 2), (int) (m0 + 16));
                auto ax1_32 = ax1.template bit_cast_view<uint32_t>();
                acc[2] = dpas_bf16(acc[2], bw, ax1_32.template select<64, 1>(0));
                acc[3] = dpas_bf16(acc[3], bw, ax1_32.template select<64, 1>(64));
            }

#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                simd<uint16_t, 256> xh = esimd_exp::lsc_load_2d<uint16_t, 16, 16, 1, false, false>(
                    xn_u16, surf_w_xn, surf_h_lo, surf_w_xn, (int) (c * a.N + n0),
                    (int) (m0 + static_cast<int64_t>(blk) * 16));
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int q = blk * 2 + sub;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const simd<uint16_t, 16> xrow = xh.template select<16, 1>((sub * 8 + r) * 16);
                        simd<uint32_t, 16> xu = simd<uint32_t, 16>(xrow) << 16;
                        const simd<float, 16> xf = xu.template bit_cast_view<float>();
                        const simd<float, 16> gv = acc[q].template select<16, 1>(r * 16);
                        mix[q].template select<16, 1>(r * 16) += xf / (1.0f + exp(-gv));
                    }
                }
            }
        }

#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int64_t row = m0 + (int64_t) q * 8 + r;
                if (row >= a.T) break;
                const simd<float, 16> mv = mix[q].template select<16, 1>(r * 16) * 0.25f;
                const int64_t out_off = row * a.N + n0;
                if (a.mixed != nullptr) block_store<float, 16>(a.mixed + out_off, mv, properties{alignment<64>});
                if (a.mixed16 != nullptr) {
                    simd<uint16_t, 16> hb = bf16_rne16(mv);
                    block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(a.mixed16 + out_off),
                                             hb.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                    if (a.mixed16_lo != nullptr) {
                        simd<uint32_t, 16> hu = simd<uint32_t, 16>(hb) << 16;
                        const simd<float, 16> rem = mv - hu.template bit_cast_view<float>();
                        simd<uint16_t, 16> hr = bf16_rne16(rem);
                        block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(a.mixed16_lo + out_off),
                                                 hr.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                    }
                }
                if (a.mixed_h != nullptr) {
                    simd<sycl::half, 16> hf = mv;
                    block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(a.mixed_h + out_off),
                                             hf.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// 2D-WG SLM-staged, 64-byte full-cacheline Xe2 ESIMD BF16 up-projection + sigmoid + HC stream mix.
// 2x8 threads cover WM=64 x WN=256: lo16 [64, LR_C] is cooperatively staged into SLM (32/40 KiB) once in DPAS A-tile
// layout (32x reuse, zero redundant global lo16 loads), both M-subgroups share w_up in Xe-core L1 (2x less L2 w_up
// traffic), and each thread owns 32 cols (CN=2) for 64-byte coalesced xn16 2D loads and mixed16/mixed_h 2D stores.
template <int LR_C>
struct FusedGrUpMixSlmEsimd {
    static constexpr int WG_M = 2;
    static constexpr int WG_N = 8;
    static constexpr int WG_T = WG_M * WG_N;
    static constexpr int WM = WG_M * 32;
    static constexpr int WN = 256;
    static constexpr int N_KS = LR_C / 16;
    static constexpr uint32_t SLM_BYTES = (uint32_t) (WM * LR_C * 2);
    FusedGrUpMixArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int64_t g = (int64_t) ndi.get_group(0);
        const int tid = (int) ndi.get_local_id(0);
        const int64_t n0_base = (g % a.tiles_n) * WN;
        const int64_t m_wg = (g / a.tiles_n) * WM;
        if (m_wg >= a.T) return;

        const int tm = tid / WG_N;
        const int tn = tid % WG_N;
        const int64_t m0 = m_wg + (int64_t) tm * 32;
        const int64_t n0 = n0_base + (int64_t) tn * 32;

        const auto* lo_u8 = reinterpret_cast<const uint8_t*>(a.lo16);
        const auto* w_u32 = reinterpret_cast<const uint32_t*>(a.w_up);
        const auto* xn_u16 = a.xn16;
        const unsigned surf_w = (unsigned) (LR_C * 2 - 1);
        const unsigned surf_h_lo = (unsigned) (a.T - 1);
        const unsigned surf_h_w = (unsigned) (4 * a.N - 1);
        const unsigned surf_w_xn = (unsigned) (4 * a.N * 2 - 1);
        const unsigned surf_w_out = (unsigned) (a.N * 2 - 1);

        const uint32_t my_m_slm = (uint32_t) tm * (uint32_t) (N_KS * 1024);
        if (m0 < a.T) {
            for (int ks = tn; ks < N_KS; ks += WG_N) {
                simd<uint8_t, 1024> ax = esimd_exp::lsc_load_2d<uint8_t, 32, 32, 1, false, false>(
                    lo_u8, surf_w, surf_h_lo, surf_w, ks * 32, (int) m0);
                auto ax32 = ax.template bit_cast_view<uint32_t>();
                const uint32_t off = my_m_slm + (uint32_t) ks * 1024u;
                slm_block_store<uint32_t, 128>(off, ax32.template select<128, 1>(0), properties{alignment<16>});
                slm_block_store<uint32_t, 128>(off + 512u, ax32.template select<128, 1>(128), properties{alignment<16>});
            }
        }
        barrier();

        if (m0 >= a.T || n0 >= a.N) return;

        simd<float, 128> mix0[4], mix1[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            mix0[q] = 0.0f;
            mix1[q] = 0.0f;
        }

        for (int c = 0; c < 4; ++c) {
            simd<float, 128> acc0[4], acc1[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc0[q] = 0.0f;
                acc1[q] = 0.0f;
            }
            for (int ks = 0; ks < N_KS; ++ks) {
                const simd<uint32_t, 128> bw0 =
                    esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                        w_u32, surf_w, surf_h_w, surf_w, ks * 8, (int) (c * a.N + n0));
                const simd<uint32_t, 128> bw1 =
                    esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                        w_u32, surf_w, surf_h_w, surf_w, ks * 8, (int) (c * a.N + n0 + 16));
                const uint32_t slm_off = my_m_slm + (uint32_t) ks * 1024u;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const simd<uint32_t, 64> a_tile =
                        slm_block_load<uint32_t, 64>(slm_off + (uint32_t) q * 256u, properties{alignment<16>});
                    acc0[q] = dpas_bf16(acc0[q], bw0, a_tile);
                    acc1[q] = dpas_bf16(acc1[q], bw1, a_tile);
                }
            }
            simd<uint16_t, 1024> xh = esimd_exp::lsc_load_2d<uint16_t, 32, 32, 1, false, false>(
                xn_u16, surf_w_xn, surf_h_lo, surf_w_xn, (int) (c * a.N + n0), (int) m0);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row_i = q * 8 + r;
                    const simd<float, 16> xf0 = bf16_to_f32_v<16>(xh.template select<16, 1>(row_i * 32));
                    const simd<float, 16> xf1 = bf16_to_f32_v<16>(xh.template select<16, 1>(row_i * 32 + 16));
                    const simd<float, 16> g0 = acc0[q].template select<16, 1>(r * 16);
                    const simd<float, 16> g1 = acc1[q].template select<16, 1>(r * 16);
                    mix0[q].template select<16, 1>(r * 16) += xf0 / (1.0f + exp(-g0));
                    mix1[q].template select<16, 1>(r * 16) += xf1 / (1.0f + exp(-g1));
                }
            }
        }

        const bool s2d_m16 = (a.mixed16 != nullptr && a.mixed16_lo == nullptr &&
                              (reinterpret_cast<uintptr_t>(a.mixed16) & 63u) == 0u);
        const bool s2d_mh = (a.mixed_h != nullptr && (reinterpret_cast<uintptr_t>(a.mixed_h) & 63u) == 0u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int64_t q_row0 = m0 + (int64_t) q * 8;
            if (q_row0 >= a.T) break;
            simd<uint16_t, 256> obf, ohf;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int64_t row = q_row0 + r;
                simd<float, 32> mv;
                mv.template select<16, 1>(0) = mix0[q].template select<16, 1>(r * 16) * 0.25f;
                mv.template select<16, 1>(16) = mix1[q].template select<16, 1>(r * 16) * 0.25f;
                const int64_t out_off = row * a.N + n0;
                if (a.mixed != nullptr && row < a.T) {
                    esimd_exp::lsc_block_store<float, 32, esimd_exp::lsc_data_size::default_size,
                                               esimd_exp::cache_hint::streaming, esimd_exp::cache_hint::write_back>(
                        a.mixed + out_off, mv);
                }
                if (a.mixed16 != nullptr) {
                    simd<uint16_t, 32> hb = bf16_rne_v<32>(mv);
                    if (s2d_m16) {
                        obf.template select<32, 1>(r * 32) = hb;
                    } else if (row < a.T) {
                        block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.mixed16 + out_off),
                                                  hb.template bit_cast_view<uint32_t>(), properties{alignment<64>});
                        if (a.mixed16_lo != nullptr) {
                            const simd<float, 32> rem = mv - bf16_to_f32_v<32>(hb);
                            simd<uint16_t, 32> hr = bf16_rne_v<32>(rem);
                            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.mixed16_lo + out_off),
                                                      hr.template bit_cast_view<uint32_t>(), properties{alignment<64>});
                        }
                    }
                }
                if (a.mixed_h != nullptr) {
                    simd<sycl::half, 32> hf = mv;
                    simd<uint16_t, 32> h16 = hf.template bit_cast_view<uint16_t>();
                    if (s2d_mh) ohf.template select<32, 1>(r * 32) = h16;
                    else if (row < a.T)
                        block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.mixed_h + out_off),
                                                  h16.template bit_cast_view<uint32_t>(), properties{alignment<64>});
                }
            }
            if (s2d_m16) {
                esimd_exp::lsc_store_2d<uint16_t, 32, 8, esimd_exp::cache_hint::streaming,
                                        esimd_exp::cache_hint::write_back>(
                    a.mixed16, surf_w_out, surf_h_lo, surf_w_out, (int) n0, (int) q_row0, obf);
            }
            if (s2d_mh) {
                esimd_exp::lsc_store_2d<uint16_t, 32, 8, esimd_exp::cache_hint::streaming,
                                        esimd_exp::cache_hint::write_back>(
                    a.mixed_h, surf_w_out, surf_h_lo, surf_w_out, (int) n0, (int) q_row0, ohf);
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

struct HcWriteEsimdArgs {
    const void* Dm;
    const int32_t* slot;
    const float* w_exp;
    const void* shared;
    const float* sg_ptr;
    int k;
    float* R;
    const float* bo;
    const float* inj_prev;
    int64_t inj_ld;
    const float* w_norm_next;
    const uint16_t* w_inj_next;
    float eps;
    float* rs_out;
    uint16_t* xn16;
    float* inj_next;
    int64_t T;
};

// Multi-token Xe2 ESIMD HC norm/write/MoE-combine + next-half RMSNorm + XMX BF16 DPAS injection.
// 1 WG = 16 threads x BM=8 tokens (Nt=2048 -> 128 cols/thr, Nt=2560 -> 160 cols/thr): contiguous 256/512B bursts for
// Dm/bo/R/xn16, 8x weight reuse on w_norm_next & w_inj_next, and hardware XMX dpas_bf16 for the 4-stream injection dot
// product (replacing scalar FMA loops). Independent per-stream SLM slices avoid inter-stream barriers; 0 B GRF spill.
// MODE: 0 = GrNormRsInj (read-only R), 1 = GrWriteNormRsInj (F32 bo), 2 = MoeCombine(F32 Dm, F32 sh),
//       3 = MoeCombine(BF16 Dm, F32 sh), 4 = MoeCombine(BF16 Dm, BF16 sh), 5 = GrWriteNormRsInj (BF16 bo).
template <int Nt, int MODE, bool R_F16 = false>
struct HcWriteEsimd {
    static constexpr int HC = 4;
    static constexpr int BM = 8;
    static constexpr int WG_T = 16;
    static constexpr int COLS = Nt / WG_T;
    static constexpr int Dt = Nt * HC;
    static constexpr int K_BLKS = COLS / 16;
    static_assert(Nt % WG_T == 0 && COLS % 16 == 0);
    // SLM: 4 streams x [16 threads x 8 floats] = 2048 B, plus s_inj [16 threads x 32 floats] = 2048 B -> 4096 B total.
    static constexpr uint32_t O_INJ = 2048u;
    static constexpr uint32_t SLM_BYTES = 4096u;
    HcWriteEsimdArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        slm_init<SLM_BYTES>();
        const int64_t t0 = (int64_t) ndi.get_group(0) * BM;
        const int tid = (int) ndi.get_local_id(0);
        if (t0 >= a.T) return;
        const int live = (a.T - t0 < BM) ? (int) (a.T - t0) : BM;
        const int d0 = tid * COLS;
        const bool do_inj = (a.w_inj_next != nullptr && a.inj_next != nullptr);

        // Read inj_prev before inj_next can be overwritten (callers may alias inj_prev == inj_next).
        float sc[BM][HC];
        if constexpr (MODE != 0) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const float* ip = a.inj_prev + (size_t) (t0 + m) * (size_t) a.inj_ld;
                    simd<float, 4> iv;
                    iv[0] = ip[0];
                    iv[1] = ip[1];
                    iv[2] = ip[2];
                    iv[3] = ip[3];
                    const simd<float, 4> sv = 2.0f / (1.0f + exp(iv * (-0.25f)));
#pragma unroll
                    for (int c = 0; c < HC; ++c) sc[m][c] = sv[c];
                } else {
#pragma unroll
                    for (int c = 0; c < HC; ++c) sc[m][c] = 0.0f;
                }
            }
        }

        simd<float, COLS> bo[BM];
        if constexpr (MODE == 1) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) bo[m] = hc_load_f32_str<COLS>(a.bo + (size_t) (t0 + m) * Nt + d0);
                else bo[m] = 0.0f;
            }
        } else if constexpr (MODE == 5) {
            const auto* bo16 = reinterpret_cast<const uint16_t*>(a.bo);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) bo[m] = bf16_to_f32_v<COLS>(hc_load_u16_str<COLS>(bo16 + (size_t) (t0 + m) * Nt + d0));
                else bo[m] = 0.0f;
            }
        } else if constexpr (MODE >= 2 && MODE <= 4) {
            constexpr bool BF16_DM = (MODE == 3 || MODE == 4);
            constexpr bool BF16_SH = (MODE == 4);
#pragma unroll
            for (int m = 0; m < BM; ++m) bo[m] = 0.0f;
            if (a.k == 8 && live == BM && a.slot != nullptr &&
                ((reinterpret_cast<uintptr_t>(a.w_exp) | reinterpret_cast<uintptr_t>(a.slot)) & 15u) == 0u) {
                const simd<float, 64> w_all =
                    block_load<float, 64>(a.w_exp + (size_t) t0 * 8u, properties{alignment<16>});
                const simd<int32_t, 64> s_all =
                    block_load<int32_t, 64>(a.slot + (size_t) t0 * 8u, properties{alignment<16>});
                for (int e = 0; e < 8; ++e) {
#pragma unroll
                    for (int mh = 0; mh < 2; ++mh) {
                        int64_t re4[4];
                        float we4[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int m = mh * 4 + j;
                            const float we = w_all[m * 8 + e];
                            const int64_t re = (int64_t) s_all[m * 8 + e];
                            const bool ok = (we != 0.0f && re >= 0);
                            we4[j] = ok ? we : 0.0f;
                            re4[j] = ok ? re : 0;
                        }
                        if constexpr (BF16_DM) {
                            const auto* dm16 = reinterpret_cast<const uint16_t*>(a.Dm);
                            const simd<uint16_t, COLS> u0 = hc_load_u16_str<COLS>(dm16 + (size_t) re4[0] * Nt + d0);
                            const simd<uint16_t, COLS> u1 = hc_load_u16_str<COLS>(dm16 + (size_t) re4[1] * Nt + d0);
                            const simd<uint16_t, COLS> u2 = hc_load_u16_str<COLS>(dm16 + (size_t) re4[2] * Nt + d0);
                            const simd<uint16_t, COLS> u3 = hc_load_u16_str<COLS>(dm16 + (size_t) re4[3] * Nt + d0);
                            if (we4[0] != 0.0f) bo[mh * 4 + 0] += bf16_to_f32_v<COLS>(u0) * we4[0];
                            if (we4[1] != 0.0f) bo[mh * 4 + 1] += bf16_to_f32_v<COLS>(u1) * we4[1];
                            if (we4[2] != 0.0f) bo[mh * 4 + 2] += bf16_to_f32_v<COLS>(u2) * we4[2];
                            if (we4[3] != 0.0f) bo[mh * 4 + 3] += bf16_to_f32_v<COLS>(u3) * we4[3];
                        } else {
                            const auto* dmf = reinterpret_cast<const float*>(a.Dm);
                            const simd<float, COLS> v0 = hc_load_f32_str<COLS>(dmf + (size_t) re4[0] * Nt + d0);
                            const simd<float, COLS> v1 = hc_load_f32_str<COLS>(dmf + (size_t) re4[1] * Nt + d0);
                            const simd<float, COLS> v2 = hc_load_f32_str<COLS>(dmf + (size_t) re4[2] * Nt + d0);
                            const simd<float, COLS> v3 = hc_load_f32_str<COLS>(dmf + (size_t) re4[3] * Nt + d0);
                            if (we4[0] != 0.0f) bo[mh * 4 + 0] += v0 * we4[0];
                            if (we4[1] != 0.0f) bo[mh * 4 + 1] += v1 * we4[1];
                            if (we4[2] != 0.0f) bo[mh * 4 + 2] += v2 * we4[2];
                            if (we4[3] != 0.0f) bo[mh * 4 + 3] += v3 * we4[3];
                        }
                    }
                }
            } else {
                for (int e = 0; e < a.k; ++e) {
#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m < live) {
                            const int64_t tok = t0 + m;
                            const float we = a.w_exp[(size_t) tok * (size_t) a.k + (size_t) e];
                            const int64_t re =
                                (we != 0.0f) ? (a.slot ? (int64_t) a.slot[(size_t) tok * (size_t) a.k + (size_t) e]
                                                       : (tok * a.k + e))
                                             : -1;
                            if (re >= 0) {
                                simd<float, COLS> ve;
                                if constexpr (BF16_DM) {
                                    const auto* dm16 = reinterpret_cast<const uint16_t*>(a.Dm);
                                    ve = bf16_to_f32_v<COLS>(hc_load_u16_str<COLS>(dm16 + (size_t) re * Nt + d0));
                                } else {
                                    const auto* dmf = reinterpret_cast<const float*>(a.Dm);
                                    ve = hc_load_f32_str<COLS>(dmf + (size_t) re * Nt + d0);
                                }
                                bo[m] += ve * we;
                            }
                        }
                    }
                }
            }
            if (a.shared != nullptr) {
                simd<float, BM> sg_vec = 1.0f;
                if (a.sg_ptr != nullptr) {
                    if (live == BM && (reinterpret_cast<uintptr_t>(a.sg_ptr + t0) & 15u) == 0u) {
                        sg_vec = 1.0f / (1.0f + exp(-block_load<float, BM>(a.sg_ptr + t0, properties{alignment<16>})));
                    } else {
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m < live) sg_vec[m] = 1.0f / (1.0f + exp(-a.sg_ptr[t0 + m]));
                        }
                    }
                }
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) {
                        const int64_t tok = t0 + m;
                        simd<float, COLS> sv;
                        if constexpr (BF16_SH) {
                            const auto* sh16 = reinterpret_cast<const uint16_t*>(a.shared);
                            sv = bf16_to_f32_v<COLS>(hc_load_u16_str<COLS>(sh16 + (size_t) tok * Nt + d0));
                        } else {
                            const auto* shf = reinterpret_cast<const float*>(a.shared);
                            sv = hc_load_f32_str<COLS>(shf + (size_t) tok * Nt + d0);
                        }
                        if (a.sg_ptr != nullptr) sv *= (float) sg_vec[m];
                        bo[m] += sv;
                    }
                }
            }
        }

        simd<float, 128> inj_acc = 0.0f;
        for (int c = 0; c < HC; ++c) {
            const simd<float, COLS> wn = hc_load_f32<COLS>(a.w_norm_next + (size_t) c * Nt + d0);
            simd<float, COLS> vx[BM];
            simd<float, BM> ss_vec = 0.0f;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const int64_t row = (t0 + m) * HC + c;
                    simd<float, COLS> rv;
                    if constexpr (R_F16) {
                        auto* rp16 = reinterpret_cast<uint16_t*>(a.R) + (size_t) row * Nt + d0;
                        simd<uint16_t, COLS> hu = hc_load_u16_str<COLS>(rp16);
                        rv = hu.template bit_cast_view<sycl::half>();
                    } else {
                        rv = hc_load_f32_str<COLS>(a.R + (size_t) row * Nt + d0);
                    }
                    simd<float, COLS> xv;
                    if constexpr (MODE == 0) {
                        xv = rv;
                    } else {
                        xv = hc_fma<COLS>(bo[m], sc[m][c], rv);
                        if constexpr (R_F16) {
                            auto* rp16 = reinterpret_cast<uint16_t*>(a.R) + (size_t) row * Nt + d0;
                            simd<float, COLS> xc = min(max(xv, simd<float, COLS>(-65504.0f)), simd<float, COLS>(65504.0f));
                            simd<sycl::half, COLS> hf = xc;
                            hc_store_u16_str<COLS>(rp16, hf.template bit_cast_view<uint16_t>());
                        } else {
                            hc_store_f32_str<COLS>(a.R + (size_t) row * Nt + d0, xv);
                        }
                    }
                    vx[m] = xv;
                    ss_vec[m] = hc_sum_sq<COLS>(xv);
                }
            }
            const uint32_t c_slm = (uint32_t) c * 512u;
            slm_block_store<float, BM>(c_slm + (uint32_t) tid * 32u, ss_vec);
            barrier();
            simd<float, BM> tot_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < WG_T; ++w) tot_ss += slm_block_load<float, BM>(c_slm + (uint32_t) w * 32u);
            const simd<float, BM> rs_vec = 1.0f / sqrt_ieee(tot_ss * (1.0f / (float) Nt) + a.eps);
            if (tid == 0 && a.rs_out != nullptr) {
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) a.rs_out[(t0 + m) * HC + c] = rs_vec[m];
                }
            }

            simd<uint16_t, COLS> hi[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    const int64_t row = (t0 + m) * HC + c;
                    hi[m] = bf16_rne_v<COLS>(vx[m] * ((float) rs_vec[m] * wn));
                    hc_store_u16_wb<COLS>(a.xn16 + (size_t) row * Nt + d0, hi[m]);
                } else {
                    hi[m] = 0;
                }
            }

            if (do_inj) {
                if constexpr (Nt == 2048) {
                    simd<uint16_t, COLS> wi[HC];
#pragma unroll
                    for (int co = 0; co < HC; ++co) {
                        wi[co] = hc_load_u16<COLS>(a.w_inj_next + (size_t) co * Dt + (size_t) c * Nt + d0);
                    }
#pragma unroll
                    for (int kb = 0; kb < K_BLKS; ++kb) {
                        simd<uint32_t, 128> bw = 0;
#pragma unroll
                        for (int co = 0; co < HC; ++co) {
                            simd<uint16_t, 16> wc16 = wi[co].template select<16, 1>(kb * 16);
                            bw.template select<8, 16>(co) = wc16.template bit_cast_view<uint32_t>();
                        }
                        simd<uint32_t, 64> ax;
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            simd<uint16_t, 16> hm16 = hi[m].template select<16, 1>(kb * 16);
                            ax.template select<8, 1>(m * 8) = hm16.template bit_cast_view<uint32_t>();
                        }
                        inj_acc = dpas_bf16(inj_acc, bw, ax);
                    }
                } else {
                    // Nt=2560 (COLS=160): load 16-bf16 slices per kb to keep peak GRF comfortably below 256 (0 B spill).
#pragma unroll
                    for (int kb = 0; kb < K_BLKS; ++kb) {
                        simd<uint32_t, 128> bw = 0;
#pragma unroll
                        for (int co = 0; co < HC; ++co) {
                            simd<uint16_t, 16> wc16 = block_load<uint16_t, 16>(
                                a.w_inj_next + (size_t) co * Dt + (size_t) c * Nt + d0 + static_cast<size_t>(kb) * 16u);
                            bw.template select<8, 16>(co) = wc16.template bit_cast_view<uint32_t>();
                        }
                        simd<uint32_t, 64> ax;
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            simd<uint16_t, 16> hm16 = hi[m].template select<16, 1>(kb * 16);
                            ax.template select<8, 1>(m * 8) = hm16.template bit_cast_view<uint32_t>();
                        }
                        inj_acc = dpas_bf16(inj_acc, bw, ax);
                    }
                }
            }
        }

        if (do_inj) {
            simd<float, BM * 4> packed;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                packed.template select<4, 1>(m * 4) = inj_acc.template select<4, 1>(m * 16);
            }
            slm_block_store<float, BM * 4>(O_INJ + (uint32_t) tid * 128u, packed);
            barrier();
            if (tid < live) {
                simd<float, 4> tot = 0.0f;
#pragma unroll
                for (int w = 0; w < WG_T; ++w) {
                    tot += slm_block_load<float, 4>(O_INJ + (uint32_t) w * 128u + (uint32_t) tid * 16u);
                }
                float* dst = a.inj_next + (size_t) (t0 + tid) * HC;
                dst[0] = tot[0];
                dst[1] = tot[1];
                dst[2] = tot[2];
                dst[3] = tot[3];
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};
#if STRATA_ESIMD_BODY
template <int N>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint32_t, N> gr_ld_u32(const uint8_t* p) {
    return esimd_exp::lsc_block_load<uint32_t, N>(reinterpret_cast<const uint32_t*>(p));
}

// Load BYTES contiguous bytes (4-byte aligned) into one byte vector (lsc block loads are at most 256 B each).
template <int BYTES>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint8_t, BYTES> gr_ld_bytes(const uint8_t* p) {
    if constexpr (BYTES == 32) {
        simd<uint32_t, 8> v = gr_ld_u32<8>(p);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 40) {
        simd<uint32_t, 10> v;
        v.template select<8, 1>(0) = gr_ld_u32<8>(p);
        v.template select<2, 1>(8) = gr_ld_u32<2>(p + 32);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 64) {
        simd<uint32_t, 16> v = gr_ld_u32<16>(p);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 80) {
        simd<uint32_t, 20> v;
        v.template select<16, 1>(0) = gr_ld_u32<16>(p);
        v.template select<4, 1>(16) = gr_ld_u32<4>(p + 64);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 128) {
        simd<uint32_t, 32> v = gr_ld_u32<32>(p);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 160) {
        simd<uint32_t, 40> v;
        v.template select<32, 1>(0) = gr_ld_u32<32>(p);
        v.template select<8, 1>(32) = gr_ld_u32<8>(p + 128);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 256) {
        simd<uint32_t, 64> v = gr_ld_u32<64>(p);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 320) {
        simd<uint32_t, 80> v;
        v.template select<64, 1>(0) = gr_ld_u32<64>(p);
        v.template select<16, 1>(64) = gr_ld_u32<16>(p + 256);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 512) {
        simd<uint32_t, 128> v;
        v.template select<64, 1>(0) = gr_ld_u32<64>(p);
        v.template select<64, 1>(64) = gr_ld_u32<64>(p + 256);
        return v.template bit_cast_view<uint8_t>();
    } else if constexpr (BYTES == 640) {
        simd<uint32_t, 160> v;
        v.template select<64, 1>(0) = gr_ld_u32<64>(p);
        v.template select<64, 1>(64) = gr_ld_u32<64>(p + 256);
        v.template select<32, 1>(128) = gr_ld_u32<32>(p + 512);
        return v.template bit_cast_view<uint8_t>();
    } else {
        static_assert(BYTES == -1, "gr_ld_bytes: unsupported size");
        return simd<uint8_t, BYTES>(0u);
    }
}

// NB fp16 scales (NB = 8, 10, 16 or 20) converted to FP32; padded to 16/32 lanes for constant-index reads.
template <int NB>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, (NB <= 16 ? 16 : 32)> gr_ld_scales(const uint8_t* p) {
    constexpr int PAD = NB <= 16 ? 16 : 32;
    simd<uint32_t, PAD / 2> raw = 0u;
    if constexpr (NB == 8) {
        raw.template select<4, 1>(0) = gr_ld_u32<4>(p);
    } else if constexpr (NB == 10) {
        raw.template select<4, 1>(0) = gr_ld_u32<4>(p);
        raw.template select<1, 1>(4) = gr_ld_u32<1>(p + 16);
    } else if constexpr (NB == 16) {
        raw = gr_ld_u32<8>(p);
    } else {
        static_assert(NB == 20);
        raw.template select<8, 1>(0) = gr_ld_u32<8>(p);
        raw.template select<2, 1>(8) = gr_ld_u32<2>(p + 32);
    }
    simd<uint16_t, PAD> h = raw.template bit_cast_view<uint16_t>();
    simd<sycl::half, PAD> hf = h.template bit_cast_view<sycl::half>();
    return hf;
}

template <int VL>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, VL> gr_fma(const simd<float, VL>& x,
                                                                   const simd<float, VL>& y,
                                                                   const simd<float, VL>& z) {
#pragma clang fp contract(fast)
    return x * y + z;
}

template <int VL>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, VL> gr_fma_s(const simd<float, VL>& x, float s,
                                                                     const simd<float, VL>& z) {
#pragma clang fp contract(fast)
    return x * s + z;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float gr_fma1(float x, float y, float z) {
#pragma clang fp contract(fast)
    return x * y + z;
}

// 32 Q6_0 values (16 B low nibbles interleaved even/odd, 8 B of 2-bit highs) times the block's FP32 scale.
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 32> gr_q6_block32(const simd<uint8_t, 16>& ql,
                                                                          const simd<uint8_t, 8>& qh,
                                                                          float sc) {
    const simd<uint8_t, 16> l0 = ql & (uint8_t) 15u;
    const simd<uint8_t, 16> l1 = ql >> (uint8_t) 4u;
    simd<uint8_t, 32> lo;
    lo.template select<16, 2>(0) = l0;
    lo.template select<16, 2>(1) = l1;
    const simd<uint8_t, 8> h0 = qh & (uint8_t) 3u;
    const simd<uint8_t, 8> h1 = (qh >> (uint8_t) 2u) & (uint8_t) 3u;
    const simd<uint8_t, 8> h2 = (qh >> (uint8_t) 4u) & (uint8_t) 3u;
    const simd<uint8_t, 8> h3 = (qh >> (uint8_t) 6u) & (uint8_t) 3u;
    simd<uint8_t, 32> hi;
    hi.template select<8, 4>(0) = h0;
    hi.template select<8, 4>(1) = h1;
    hi.template select<8, 4>(2) = h2;
    hi.template select<8, 4>(3) = h3;
    const simd<uint8_t, 32> u = simd<uint8_t, 32>(lo | (hi << (uint8_t) 4u));
    const simd<int, 32> qi = simd<int, 32>(u) - 32;
    return simd<float, 32>(qi) * sc;
}

// 32 Q5_0 values (16 B low nibbles interleaved, 4 B of 1-bit highs) times the block's FP32 scale.
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 32> gr_q5_block32(const simd<uint8_t, 16>& ql,
                                                                          const simd<uint8_t, 4>& qh,
                                                                          float sc) {
    const simd<uint8_t, 16> l0 = ql & (uint8_t) 15u;
    const simd<uint8_t, 16> l1 = ql >> (uint8_t) 4u;
    simd<uint8_t, 32> lo;
    lo.template select<16, 2>(0) = l0;
    lo.template select<16, 2>(1) = l1;
    const simd<uint8_t, 4> b0 = qh & (uint8_t) 1u;
    const simd<uint8_t, 4> b1 = (qh >> (uint8_t) 1u) & (uint8_t) 1u;
    const simd<uint8_t, 4> b2 = (qh >> (uint8_t) 2u) & (uint8_t) 1u;
    const simd<uint8_t, 4> b3 = (qh >> (uint8_t) 3u) & (uint8_t) 1u;
    const simd<uint8_t, 4> b4 = (qh >> (uint8_t) 4u) & (uint8_t) 1u;
    const simd<uint8_t, 4> b5 = (qh >> (uint8_t) 5u) & (uint8_t) 1u;
    const simd<uint8_t, 4> b6 = (qh >> (uint8_t) 6u) & (uint8_t) 1u;
    const simd<uint8_t, 4> b7 = (qh >> (uint8_t) 7u) & (uint8_t) 1u;
    simd<uint8_t, 32> hi;
    hi.template select<4, 8>(0) = b0;
    hi.template select<4, 8>(1) = b1;
    hi.template select<4, 8>(2) = b2;
    hi.template select<4, 8>(3) = b3;
    hi.template select<4, 8>(4) = b4;
    hi.template select<4, 8>(5) = b5;
    hi.template select<4, 8>(6) = b6;
    hi.template select<4, 8>(7) = b7;
    const simd<uint8_t, 32> u = simd<uint8_t, 32>(lo | (hi << (uint8_t) 4u));
    const simd<int, 32> qi = simd<int, 32>(u) - 16;
    return simd<float, 32>(qi) * sc;
}

// 32 Q8_0 int8 values times the block's FP32 scale.
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 32> gr_q8_block32(simd<uint8_t, 32> qb, float sc) {
    const simd<int8_t, 32> q8 = qb.template bit_cast_view<int8_t>();
    return simd<float, 32>(simd<int, 32>(q8)) * sc;
}

// One weight row's K-element chunk in Q6_0 / Q5_0 / Q8_0 layout; loaded once, then dotted against SLM activations.
template <int K>
struct GrRowRawQ6 {
    static constexpr int NB = K / 32;
    simd<uint8_t, K / 2> lo;
    simd<uint8_t, K / 4> hi;
    simd<float, (NB <= 16 ? 16 : 32)> sc;
    SYCL_ESIMD_FUNCTION void load(const uint8_t* p0, const uint8_t* p1, const uint8_t* psc) {
        lo = gr_ld_bytes<K / 2>(p0);
        hi = gr_ld_bytes<K / 4>(p1);
        sc = gr_ld_scales<NB>(psc);
    }
    SYCL_ESIMD_FUNCTION void dot2_slm(GrRowRawQ6<K>& o, uint32_t x_off, float& d0, float& d1) {
        simd<float, 32> a0 = 0.0f;
        simd<float, 32> a1 = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const simd<float, 32> xv = slm_block_load<float, 32>(x_off + (uint32_t) b * 128u);
            a0 = gr_fma(gr_q6_block32(lo.template select<16, 1>(16 * b), hi.template select<8, 1>(8 * b), sc[b]), xv,
                        a0);
            a1 = gr_fma(gr_q6_block32(o.lo.template select<16, 1>(16 * b), o.hi.template select<8, 1>(8 * b), o.sc[b]),
                        xv, a1);
        }
        d0 = reduce<float>(a0, std::plus<>{});
        d1 = reduce<float>(a1, std::plus<>{});
    }
};

template <int K>
struct GrRowRawQ5 {
    static constexpr int NB = K / 32;
    simd<uint8_t, K / 2> lo;
    simd<uint8_t, K / 8> hi;
    simd<float, (NB <= 16 ? 16 : 32)> sc;
    SYCL_ESIMD_FUNCTION void load(const uint8_t* p0, const uint8_t* p1, const uint8_t* psc) {
        lo = gr_ld_bytes<K / 2>(p0);
        hi = gr_ld_bytes<K / 8>(p1);
        sc = gr_ld_scales<NB>(psc);
    }
    SYCL_ESIMD_FUNCTION void dot2_slm(GrRowRawQ5<K>& o, uint32_t x_off, float& d0, float& d1) {
        simd<float, 32> a0 = 0.0f;
        simd<float, 32> a1 = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const simd<float, 32> xv = slm_block_load<float, 32>(x_off + (uint32_t) b * 128u);
            a0 = gr_fma(gr_q5_block32(lo.template select<16, 1>(16 * b), hi.template select<4, 1>(4 * b), sc[b]), xv,
                        a0);
            a1 = gr_fma(gr_q5_block32(o.lo.template select<16, 1>(16 * b), o.hi.template select<4, 1>(4 * b), o.sc[b]),
                        xv, a1);
        }
        d0 = reduce<float>(a0, std::plus<>{});
        d1 = reduce<float>(a1, std::plus<>{});
    }
};

template <int K>
struct GrRowRawQ8 {
    static constexpr int NB = K / 32;
    simd<uint8_t, K> data;
    simd<float, (NB <= 16 ? 16 : 32)> sc;
    SYCL_ESIMD_FUNCTION void load(const uint8_t* p0, const uint8_t* p1, const uint8_t* psc) {
        (void) p1;
        data = gr_ld_bytes<K>(p0);
        sc = gr_ld_scales<NB>(psc);
    }
    SYCL_ESIMD_FUNCTION void dot2_slm(GrRowRawQ8<K>& o, uint32_t x_off, float& d0, float& d1) {
        simd<float, 32> a0 = 0.0f;
        simd<float, 32> a1 = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const simd<float, 32> xv = slm_block_load<float, 32>(x_off + (uint32_t) b * 128u);
            a0 = gr_fma(gr_q8_block32(data.template select<32, 1>(32 * b), sc[b]), xv, a0);
            a1 = gr_fma(gr_q8_block32(o.data.template select<32, 1>(32 * b), o.sc[b]), xv, a1);
        }
        d0 = reduce<float>(a0, std::plus<>{});
        d1 = reduce<float>(a1, std::plus<>{});
    }
};

template <HcQuantFmt FMT, int K>
struct GrRowRawSel;
template <int K>
struct GrRowRawSel<HcQuantFmt::Q6_0, K> {
    using type = GrRowRawQ6<K>;
};
template <int K>
struct GrRowRawSel<HcQuantFmt::Q5_0, K> {
    using type = GrRowRawQ5<K>;
};
template <int K>
struct GrRowRawSel<HcQuantFmt::Q8_0, K> {
    using type = GrRowRawQ8<K>;
};

// One up-projection row of a Q8_0-layout matrix (LR int8 values, then LR/32 fp16 scales).
template <int LR>
struct GrUpRowQ8 {
    static constexpr int NB = LR / 32;
    simd<uint8_t, LR> data;
    simd<float, (NB <= 16 ? 16 : 32)> sc;
    SYCL_ESIMD_FUNCTION void load(const uint8_t* qrow) {
        if constexpr (LR == 256) {
            simd<uint32_t, 64> r = esimd_exp::lsc_block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(qrow));
            data = r.template bit_cast_view<uint8_t>();
        } else {
            static_assert(LR == 320);
            simd<uint32_t, 80> v;
            v.template select<64, 1>(0) =
                esimd_exp::lsc_block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(qrow));
            v.template select<16, 1>(64) =
                esimd_exp::lsc_block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(qrow + 256));
            data = v.template bit_cast_view<uint8_t>();
        }
        sc = gr_ld_scales<NB>(qrow + LR);
    }
};
#endif

// T=1 hyper-connection down projection from Q6_0 / Q5_0 / Q8_0 rows (fused_gr.cpp's STRATA_HC_Q8 path).
// One work-group of 16 work-items handles one of the 16 chunks (N/4 elements of one stream) and 32 of the hc_lr
// rows (two per lane): the chunk's normalized activations are staged in SLM once, both rows' packed weights are
// loaded before the barrier, each lane dots them against the staged chunk with SIMD-32 unpack + FP32 FMA, and
// row-groups 0..3 also compute the four BF16 injection rows.
template <int N, int LR, HcQuantFmt FMT>
struct GrReadQ8DownT1Esimd {
    static constexpr int HC = 4;
    static constexpr int D = N * HC;
    static constexpr int KC = N / 4;
    static constexpr int NB = KC / 32;
    static constexpr int PR = LR + HC;
    static constexpr int NRG = LR / 32;
    static constexpr size_t ROW_BYTES = (FMT == HcQuantFmt::Q6_0) ? (size_t) (D / 32) * 26u
                                    : (FMT == HcQuantFmt::Q5_0) ? (size_t) (D / 32) * 22u
                                                                : (size_t) (D / 32) * 34u;
    static constexpr uint32_t X_BYTES = (uint32_t) KC * 4u;
    static constexpr uint32_t SSG_OFF = X_BYTES;
    static constexpr uint32_t INJ_OFF = X_BYTES + 64u;
    static constexpr uint32_t SLM_BYTES = X_BYTES + 128u;

    struct Args {
        const float* R;
        const float* bo_prev;
        const float* inj_prev;
        const float* w_norm;
        const uint16_t* w_inject;
        const uint8_t* q8_down;
        float* part;
        bool apply;
    };
    Args a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi;
        (void) a;
#else
        using Raw = typename GrRowRawSel<FMT, KC>::type;
        slm_init<SLM_BYTES>();
        const int gid = (int) ndi.get_group(0);
        const int lid = (int) ndi.get_local_id(0);
        const int kc = gid / NRG;
        const int rg = gid - kc * NRG;
        const int c = kc >> 2;
        const size_t e0 = (size_t) kc * KC;
        const size_t lo_off = FMT == HcQuantFmt::Q8_0 ? e0 : e0 / 2;
        const size_t hi_off = FMT == HcQuantFmt::Q6_0 ? (size_t) (D / 2) + e0 / 4
                            : FMT == HcQuantFmt::Q5_0 ? (size_t) (D / 2) + e0 / 8 : 0u;
        const size_t sc_off = FMT == HcQuantFmt::Q8_0 ? (size_t) D + e0 / 16
                            : FMT == HcQuantFmt::Q6_0 ? (size_t) (D / 2 + D / 4) + e0 / 16
                                                      : (size_t) (D / 2 + D / 8) + e0 / 16;
        const int row0 = rg * 32 + lid;
        const uint8_t* qr0 = a.q8_down + (size_t) row0 * ROW_BYTES;
        const uint8_t* qr1 = qr0 + 16u * ROW_BYTES;
        Raw r0, r1;
        r0.load(qr0 + lo_off, qr0 + hi_off, qr0 + sc_off);
        r1.load(qr1 + lo_off, qr1 + hi_off, qr1 + sc_off);
        const float gw = a.apply ? 2.0f / (1.0f + exp(a.inj_prev[c] * (-0.25f))) : 0.0f;
        if (rg < HC && a.w_inject != nullptr) {
            const uint16_t* wp = a.w_inject + (size_t) rg * D + e0 + (size_t) lid * 32u;
            esimd_exp::lsc_prefetch<uint32_t, 16, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::cached,
                                     esimd_exp::cache_hint::cached>(reinterpret_cast<const uint32_t*>(wp));
        }
        if constexpr (KC == 512) {
            const size_t off = e0 + (size_t) lid * 32u;
            simd<float, 32> r = esimd_exp::lsc_block_load<float, 32>(a.R + off);
            const simd<float, 32> wn = esimd_exp::lsc_block_load<float, 32>(a.w_norm + off);
            if (a.apply) {
                const simd<float, 32> bo = esimd_exp::lsc_block_load<float, 32>(a.bo_prev + off - (size_t) c * N);
                r = gr_fma_s(bo, gw, r);
            }
            const simd<float, 32> x = r * wn;
            slm_block_store<float, 32>((uint32_t) lid * 128u, x);
            if (rg == 0) slm_scalar_store<float>(SSG_OFF + (uint32_t) lid * 4u, reduce<float>(r * r, std::plus<>{}));
        } else {
            static_assert(KC == 640);
            const size_t off = e0 + (size_t) lid * 40u;
            simd<float, 32> r0v = esimd_exp::lsc_block_load<float, 32>(a.R + off);
            simd<float, 8> r1v = esimd_exp::lsc_block_load<float, 8>(a.R + off + 32);
            const simd<float, 32> wn0 = esimd_exp::lsc_block_load<float, 32>(a.w_norm + off);
            const simd<float, 8> wn1 = esimd_exp::lsc_block_load<float, 8>(a.w_norm + off + 32);
            if (a.apply) {
                const size_t boff = off - (size_t) c * N;
                const simd<float, 32> bo0 = esimd_exp::lsc_block_load<float, 32>(a.bo_prev + boff);
                const simd<float, 8> bo1 = esimd_exp::lsc_block_load<float, 8>(a.bo_prev + boff + 32);
                r0v = gr_fma_s(bo0, gw, r0v);
                r1v = gr_fma_s(bo1, gw, r1v);
            }
            const simd<float, 32> x0 = r0v * wn0;
            const simd<float, 8> x1 = r1v * wn1;
            slm_block_store<float, 32>((uint32_t) lid * 160u, x0);
            slm_block_store<float, 8>((uint32_t) lid * 160u + 128u, x1);
            if (rg == 0)
                slm_scalar_store<float>(SSG_OFF + (uint32_t) lid * 4u,
                                        reduce<float>(r0v * r0v, std::plus<>{}) +
                                            reduce<float>(r1v * r1v, std::plus<>{}));
        }
        barrier();
        if (rg == 0 && lid == 0) {
            const simd<float, 16> parts = slm_block_load<float, 16>(SSG_OFF);
            a.part[(size_t) 16 * PR + (size_t) kc] = reduce<float>(parts, std::plus<>{});
        }
        float d0, d1;
        r0.dot2_slm(r1, 0u, d0, d1);
        const size_t prow = (size_t) kc * PR + (size_t) row0;
        a.part[prow] = d0;
        a.part[prow + 16] = d1;
        if (rg < HC && a.w_inject != nullptr) {
            float ip = 0.0f;
            for (int blk = lid; blk < NB; blk += 16) {
                const uint16_t* wp = a.w_inject + (size_t) rg * D + e0 + (size_t) blk * 32u;
                simd<uint32_t, 16> wr =
                    esimd_exp::lsc_block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(wp));
                const simd<float, 32> wf = bf16_to_f32_v<32>(wr.template bit_cast_view<uint16_t>());
                const simd<float, 32> xb = slm_block_load<float, 32>((uint32_t) blk * 128u);
                ip += reduce<float>(wf * xb, std::plus<>{});
            }
            slm_scalar_store<float>(INJ_OFF + (uint32_t) lid * 4u, ip);
            barrier();
            if (lid == 0) {
                const simd<float, 16> parts = slm_block_load<float, 16>(INJ_OFF);
                a.part[(size_t) kc * PR + (size_t) (LR + rg)] = reduce<float>(parts, std::plus<>{});
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// T=1 hyper-connection up projection + gate + stream mix from Q6_0 / Q5_0 / Q8_0 rows.
// One work-group of 16 work-items owns 16 columns d0..d0+15: it reduces the down partials to lo in SLM once, keeps
// lo in registers, and each lane dots the four streams' rows of its column with SIMD-32 unpack + FP32 FMA.
template <int N, int LR, HcQuantFmt FMT>
struct GrUpQ8T1Esimd {
    static constexpr int HC = 4;
    static constexpr int D = N * HC;
    static constexpr int NB = LR / 32;
    static constexpr int PR = LR + HC;
    static constexpr size_t ROW_BYTES = (FMT == HcQuantFmt::Q6_0) ? (size_t) (LR / 32) * 26u
                                    : (FMT == HcQuantFmt::Q5_0) ? (size_t) (LR / 32) * 22u
                                                                : (size_t) (LR / 32) * 34u;
    static constexpr size_t LO_B = (FMT == HcQuantFmt::Q8_0) ? (size_t) LR : (size_t) LR / 2;
    static constexpr size_t HI_B = (FMT == HcQuantFmt::Q6_0) ? (size_t) LR / 4
                                 : (FMT == HcQuantFmt::Q5_0) ? (size_t) LR / 8 : 0u;
    static constexpr size_t SC_OFF = (FMT == HcQuantFmt::Q8_0) ? (size_t) LR : (size_t) LR / 2 + HI_B;
    static constexpr uint32_t SLM_BYTES = (uint32_t) LR * 4u;

    struct Args {
        const uint8_t* q8_up;
        const float* part;
        const float* R;
        float* R_out;
        const float* bo_prev;
        const float* inj_prev;
        const float* w_norm;
        float eps;
        float* rs;
        float* inject_out;
        float* mixed;
        bool apply;
        bool has_inject;
    };
    Args a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi;
        (void) a;
#else
        slm_init<SLM_BYTES>();
        const int grp = (int) ndi.get_group(0);
        const int lid = (int) ndi.get_local_id(0);
        const int d = grp * 16 + lid;
        const simd<float, 16> sv = esimd_exp::lsc_block_load<float, 16>(a.part + (size_t) 16 * PR);
        float rs_l[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float ss = sv[c * 4];
            ss += sv[c * 4 + 1];
            ss += sv[c * 4 + 2];
            ss += sv[c * 4 + 3];
            rs_l[c] = 1.0f / sqrt_ieee(ss * (1.0f / (float) N) + a.eps);
        }
        if (grp == 0) {
            if (lid == 0) {
                a.rs[0] = rs_l[0];
                a.rs[1] = rs_l[1];
                a.rs[2] = rs_l[2];
                a.rs[3] = rs_l[3];
            }
            if (a.has_inject && lid < 4) {
                const int t = lid;
                float isum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float pp = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) pp += a.part[(size_t) (c * 4 + j) * PR + LR + t];
                    isum = gr_fma1(rs_l[c], pp, isum);
                }
                a.inject_out[t] = isum;
            }
        }
        if constexpr (LR == 256) {
            const int r0 = lid * 16;
            simd<float, 16> sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                simd<float, 16> pp = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    pp += esimd_exp::lsc_block_load<float, 16>(a.part + (size_t) (c * 4 + j) * PR + r0);
                sum = gr_fma_s(pp, rs_l[c], sum);
            }
            const simd<float, 16> x = sum * 0.25f;
            slm_block_store<float, 16>((uint32_t) r0 * 4u, x / (1.0f + exp(-x)));
        } else {
            static_assert(LR == 320);
            const int r0 = lid * 20;
            simd<float, 16> sum16 = 0.0f;
            simd<float, 4> sum4 = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                simd<float, 16> pp16 = 0.0f;
                simd<float, 4> pp4 = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float* pq = a.part + (size_t) (c * 4 + j) * PR + r0;
                    pp16 += esimd_exp::lsc_block_load<float, 16>(pq);
                    pp4 += esimd_exp::lsc_block_load<float, 4>(pq + 16);
                }
                sum16 = gr_fma_s(pp16, rs_l[c], sum16);
                sum4 = gr_fma_s(pp4, rs_l[c], sum4);
            }
            const simd<float, 16> x16 = sum16 * 0.25f;
            const simd<float, 4> x4 = sum4 * 0.25f;
            slm_block_store<float, 16>((uint32_t) r0 * 4u, x16 / (1.0f + exp(-x16)));
            slm_block_store<float, 4>((uint32_t) (r0 + 16) * 4u, x4 / (1.0f + exp(-x4)));
        }
        barrier();
        simd<float, 32> lb[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) lb[b] = slm_block_load<float, 32>((uint32_t) b * 128u);
        float mixed_sum = 0.0f;
#pragma unroll 1
        for (int c = 0; c < HC; ++c) {
            const size_t idx = (size_t) c * N + (size_t) d;
            if (c + 1 < HC) {
                const size_t nidx = (size_t) (c + 1) * N + (size_t) d;
                if (nidx + 1 < (size_t) D) {
                    const uint8_t* nq = a.q8_up + nidx * ROW_BYTES;
                    esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::cached,
                                             esimd_exp::cache_hint::cached>(reinterpret_cast<const uint32_t*>(nq));
                    esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::cached,
                                             esimd_exp::cache_hint::cached>(reinterpret_cast<const uint32_t*>(nq + 128));
                    if constexpr (ROW_BYTES > 256)
                        esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                                 esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                            reinterpret_cast<const uint32_t*>(nq + 256));
                }
            }
            const uint8_t* qrow = a.q8_up + idx * ROW_BYTES;
            simd<float, 32> acc = 0.0f;
            if constexpr (FMT == HcQuantFmt::Q6_0) {
                auto lo_raw = gr_ld_bytes<LO_B>(qrow);
                auto hi_raw = gr_ld_bytes<HI_B>(qrow + LO_B);
                auto sf = gr_ld_scales<NB>(qrow + SC_OFF);
#pragma unroll
                for (int b = 0; b < NB; ++b)
                    acc = gr_fma(gr_q6_block32(lo_raw.template select<16, 1>(16 * b),
                                               hi_raw.template select<8, 1>(8 * b), sf[b]),
                                 lb[b], acc);
            } else if constexpr (FMT == HcQuantFmt::Q5_0) {
                auto lo_raw = gr_ld_bytes<LO_B>(qrow);
                auto hi_raw = gr_ld_bytes<HI_B>(qrow + LO_B);
                auto sf = gr_ld_scales<NB>(qrow + SC_OFF);
#pragma unroll
                for (int b = 0; b < NB; ++b)
                    acc = gr_fma(gr_q5_block32(lo_raw.template select<16, 1>(16 * b),
                                               hi_raw.template select<4, 1>(4 * b), sf[b]),
                                 lb[b], acc);
            } else {
                auto data = gr_ld_bytes<LO_B>(qrow);
                auto sf = gr_ld_scales<NB>(qrow + SC_OFF);
#pragma unroll
                for (int b = 0; b < NB; ++b)
                    acc = gr_fma(gr_q8_block32(data.template select<32, 1>(32 * b), sf[b]), lb[b], acc);
            }
            const float dot = reduce<float>(acc, std::plus<>{});
            float rv = a.R[idx];
            if (a.apply) {
                const float gw = 2.0f / (1.0f + exp(a.inj_prev[c] * (-0.25f)));
                rv = gr_fma1(a.bo_prev[d], gw, rv);
                a.R_out[idx] = rv;
            }
            const float g = 1.0f / (1.0f + exp(-dot));
            mixed_sum = gr_fma1(rv * a.w_norm[idx] * rs_l[c], g, mixed_sum);
        }
        a.mixed[d] = mixed_sum * 0.25f;
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};


// T=1 hyper-connection read on weights in the Q8_0 row-split layout (int8 q, then one fp16 scale per 32 values):
// Q8_0 projections use it directly, Q6_0 / Q5_0 after a one-time exact repack (the 6/5-bit codes fit int8).
template <int N, int LR>
struct GrReadQ8DownT1Q8Kernel {
    static constexpr int HC = 4;
    static constexpr int D = N * HC;
    static constexpr int KC = N / 4;
    static constexpr int NB = KC / 32;
    static constexpr int PR = LR + HC;
    static constexpr int NRG = LR / 32;
    static constexpr size_t ROW_BYTES = (size_t) D + (size_t) (D / 16);
    static constexpr uint32_t X_BYTES = (uint32_t) KC * 4u;
    static constexpr uint32_t SSG_OFF = X_BYTES;
    static constexpr uint32_t INJ_OFF = X_BYTES + 64u;
    static constexpr uint32_t SLM_BYTES = X_BYTES + 128u;

    struct Args {
        const float* R;
        const float* bo_prev;
        const float* inj_prev;
        const float* w_norm;
        const uint16_t* w_inject;
        const uint8_t* q8;
        float* part;
        bool apply;
    };
    Args a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi;
        (void) a;
#else
        slm_init<SLM_BYTES>();
        const int gid = (int) ndi.get_group(0);
        const int lid = (int) ndi.get_local_id(0);
        const int kc = gid / NRG;
        const int rg = gid - kc * NRG;
        const int c = kc >> 2;
        const size_t e0 = (size_t) kc * KC;
        const int row0 = rg * 32 + lid;
        const uint8_t* qr0 = a.q8 + (size_t) row0 * ROW_BYTES + e0;
        const uint8_t* qr1 = qr0 + 16u * ROW_BYTES;
        simd<uint32_t, 64> d00 = esimd_exp::lsc_block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(qr0));
        simd<uint32_t, 64> d01 = esimd_exp::lsc_block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(qr0 + 256u));
        simd<uint32_t, 64> d10 = esimd_exp::lsc_block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(qr1));
        simd<uint32_t, 64> d11 = esimd_exp::lsc_block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(qr1 + 256u));
        [[maybe_unused]] simd<uint32_t, 32> d02 = 0u;
        [[maybe_unused]] simd<uint32_t, 32> d12 = 0u;
        if constexpr (KC == 640) {
            d02 = esimd_exp::lsc_block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qr0 + 512u));
            d12 = esimd_exp::lsc_block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qr1 + 512u));
        }
        auto sf0 = gr_ld_scales<NB>(a.q8 + (size_t) row0 * ROW_BYTES + D + e0 / 16u);
        auto sf1 = gr_ld_scales<NB>(a.q8 + (size_t) (row0 + 16) * ROW_BYTES + D + e0 / 16u);
        auto b00 = d00.template bit_cast_view<uint8_t>();
        auto b01 = d01.template bit_cast_view<uint8_t>();
        auto b10 = d10.template bit_cast_view<uint8_t>();
        auto b11 = d11.template bit_cast_view<uint8_t>();
        [[maybe_unused]] simd<uint8_t, 128> b02 = 0u;
        [[maybe_unused]] simd<uint8_t, 128> b12 = 0u;
        if constexpr (KC == 640) {
            b02 = d02.template bit_cast_view<uint8_t>();
            b12 = d12.template bit_cast_view<uint8_t>();
        }
        const float gw = a.apply ? 2.0f / (1.0f + exp(a.inj_prev[c] * (-0.25f))) : 0.0f;
        if (rg < HC && a.w_inject != nullptr) {
            const uint16_t* wp = a.w_inject + (size_t) rg * D + e0 + (size_t) lid * 32u;
            esimd_exp::lsc_prefetch<uint32_t, 16, esimd_exp::lsc_data_size::default_size, esimd_exp::cache_hint::cached,
                                     esimd_exp::cache_hint::cached>(reinterpret_cast<const uint32_t*>(wp));
        }
        if constexpr (KC == 512) {
            const size_t off = e0 + (size_t) lid * 32u;
            simd<float, 32> r = esimd_exp::lsc_block_load<float, 32>(a.R + off);
            const simd<float, 32> wn = esimd_exp::lsc_block_load<float, 32>(a.w_norm + off);
            if (a.apply) {
                const simd<float, 32> bo = esimd_exp::lsc_block_load<float, 32>(a.bo_prev + off - (size_t) c * N);
                r = gr_fma_s(bo, gw, r);
            }
            const simd<float, 32> x = r * wn;
            slm_block_store<float, 32>((uint32_t) lid * 128u, x);
            if (rg == 0) slm_scalar_store<float>(SSG_OFF + (uint32_t) lid * 4u, reduce<float>(r * r, std::plus<>{}));
        } else {
            static_assert(KC == 640);
            const size_t off = e0 + (size_t) lid * 40u;
            simd<float, 32> r0v = esimd_exp::lsc_block_load<float, 32>(a.R + off);
            simd<float, 8> r1v = esimd_exp::lsc_block_load<float, 8>(a.R + off + 32);
            const simd<float, 32> wn0 = esimd_exp::lsc_block_load<float, 32>(a.w_norm + off);
            const simd<float, 8> wn1 = esimd_exp::lsc_block_load<float, 8>(a.w_norm + off + 32);
            if (a.apply) {
                const size_t boff = off - (size_t) c * N;
                const simd<float, 32> bo0 = esimd_exp::lsc_block_load<float, 32>(a.bo_prev + boff);
                const simd<float, 8> bo1 = esimd_exp::lsc_block_load<float, 8>(a.bo_prev + boff + 32);
                r0v = gr_fma_s(bo0, gw, r0v);
                r1v = gr_fma_s(bo1, gw, r1v);
            }
            const simd<float, 32> x0 = r0v * wn0;
            const simd<float, 8> x1 = r1v * wn1;
            slm_block_store<float, 32>((uint32_t) lid * 160u, x0);
            slm_block_store<float, 8>((uint32_t) lid * 160u + 128u, x1);
            if (rg == 0)
                slm_scalar_store<float>(SSG_OFF + (uint32_t) lid * 4u,
                                        reduce<float>(r0v * r0v, std::plus<>{}) +
                                            reduce<float>(r1v * r1v, std::plus<>{}));
        }
        barrier();
        if (rg == 0 && lid == 0) {
            const simd<float, 16> parts = slm_block_load<float, 16>(SSG_OFF);
            a.part[(size_t) 16 * PR + (size_t) kc] = reduce<float>(parts, std::plus<>{});
        }
        simd<float, 32> acc0 = 0.0f;
        simd<float, 32> acc1 = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const simd<float, 32> xv = slm_block_load<float, 32>((uint32_t) b * 128u);
            simd<int8_t, 32> q0;
            simd<int8_t, 32> q1;
            if (b < 8) {
                q0 = b00.template select<32, 1>(32 * b).template bit_cast_view<int8_t>();
                q1 = b10.template select<32, 1>(32 * b).template bit_cast_view<int8_t>();
            } else if (b < 16) {
                q0 = b01.template select<32, 1>(32 * (b - 8)).template bit_cast_view<int8_t>();
                q1 = b11.template select<32, 1>(32 * (b - 8)).template bit_cast_view<int8_t>();
            } else if constexpr (KC == 640) {
                q0 = b02.template select<32, 1>(32 * (b - 16)).template bit_cast_view<int8_t>();
                q1 = b12.template select<32, 1>(32 * (b - 16)).template bit_cast_view<int8_t>();
            }
            const float s0 = sf0[b];
            const float s1 = sf1[b];
            acc0 = gr_fma(simd<float, 32>(simd<int, 32>(q0)) * s0, xv, acc0);
            acc1 = gr_fma(simd<float, 32>(simd<int, 32>(q1)) * s1, xv, acc1);
        }
        const size_t prow = (size_t) kc * PR + (size_t) row0;
        a.part[prow] = reduce<float>(acc0, std::plus<>{});
        a.part[prow + 16] = reduce<float>(acc1, std::plus<>{});
        if (rg < HC && a.w_inject != nullptr) {
            float ip = 0.0f;
            for (int blk = lid; blk < NB; blk += 16) {
                const uint16_t* wp = a.w_inject + (size_t) rg * D + e0 + (size_t) blk * 32u;
                simd<uint32_t, 16> wr =
                    esimd_exp::lsc_block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(wp));
                const simd<float, 32> wf = bf16_to_f32_v<32>(wr.template bit_cast_view<uint16_t>());
                const simd<float, 32> xb = slm_block_load<float, 32>((uint32_t) blk * 128u);
                ip += reduce<float>(wf * xb, std::plus<>{});
            }
            slm_scalar_store<float>(INJ_OFF + (uint32_t) lid * 4u, ip);
            barrier();
            if (lid == 0) {
                const simd<float, 16> parts = slm_block_load<float, 16>(INJ_OFF);
                a.part[(size_t) kc * PR + (size_t) (LR + rg)] = reduce<float>(parts, std::plus<>{});
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template <int N, int LR>
struct GrUpQ8T1Q8Kernel {
    static constexpr int HC = 4;
    static constexpr int D = N * HC;
    static constexpr int NB = LR / 32;
    static constexpr int PR = LR + HC;
    static constexpr size_t ROW_BYTES = (size_t) LR + (size_t) (LR / 16);
    static constexpr uint32_t SLM_BYTES = (uint32_t) LR * 4u;

    struct Args {
        const uint8_t* q8;
        const float* part;
        const float* R;
        float* R_out;
        const float* bo_prev;
        const float* inj_prev;
        const float* w_norm;
        float eps;
        float* rs;
        float* inject_out;
        float* mixed;
        bool apply;
        bool has_inject;
    };
    Args a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi;
        (void) a;
#else
        slm_init<SLM_BYTES>();
        const int grp = (int) ndi.get_group(0);
        const int lid = (int) ndi.get_local_id(0);
        const int d = grp * 16 + lid;
        using Row = GrUpRowQ8<LR>;
        Row pre0, pre1;
        pre0.load(a.q8 + (size_t) d * ROW_BYTES);
        pre1.load(a.q8 + ((size_t) N + (size_t) d) * ROW_BYTES);
        const simd<float, 16> sv = esimd_exp::lsc_block_load<float, 16>(a.part + (size_t) 16 * PR);
        float rs_l[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float ss = sv[c * 4];
            ss += sv[c * 4 + 1];
            ss += sv[c * 4 + 2];
            ss += sv[c * 4 + 3];
            rs_l[c] = 1.0f / sqrt_ieee(ss * (1.0f / (float) N) + a.eps);
        }
        if (grp == 0) {
            if (lid == 0) {
                a.rs[0] = rs_l[0];
                a.rs[1] = rs_l[1];
                a.rs[2] = rs_l[2];
                a.rs[3] = rs_l[3];
            }
            if (a.has_inject && lid < 4) {
                const int t = lid;
                float isum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float pp = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) pp += a.part[(size_t) (c * 4 + j) * PR + LR + t];
                    isum = gr_fma1(rs_l[c], pp, isum);
                }
                a.inject_out[t] = isum;
            }
        }
        if constexpr (LR == 256) {
            const int r0 = lid * 16;
            simd<float, 16> sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                simd<float, 16> pp = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    pp += esimd_exp::lsc_block_load<float, 16>(a.part + (size_t) (c * 4 + j) * PR + r0);
                sum = gr_fma_s(pp, rs_l[c], sum);
            }
            const simd<float, 16> x = sum * 0.25f;
            slm_block_store<float, 16>((uint32_t) r0 * 4u, x / (1.0f + exp(-x)));
        } else {
            static_assert(LR == 320);
            const int r0 = lid * 20;
            simd<float, 16> sum16 = 0.0f;
            simd<float, 4> sum4 = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                simd<float, 16> pp16 = 0.0f;
                simd<float, 4> pp4 = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float* pq = a.part + (size_t) (c * 4 + j) * PR + r0;
                    pp16 += esimd_exp::lsc_block_load<float, 16>(pq);
                    pp4 += esimd_exp::lsc_block_load<float, 4>(pq + 16);
                }
                sum16 = gr_fma_s(pp16, rs_l[c], sum16);
                sum4 = gr_fma_s(pp4, rs_l[c], sum4);
            }
            const simd<float, 16> x16 = sum16 * 0.25f;
            const simd<float, 4> x4 = sum4 * 0.25f;
            slm_block_store<float, 16>((uint32_t) r0 * 4u, x16 / (1.0f + exp(-x16)));
            slm_block_store<float, 4>((uint32_t) (r0 + 16) * 4u, x4 / (1.0f + exp(-x4)));
        }
        // Two stream rows at a time: both loads issue together and share each block of lo (2x ILP, as the down
        // kernel's two rows do).  The first pair is loaded before the lo reduction so its DRAM latency hides there.
        barrier();
        simd<float, 32> lb[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) lb[b] = slm_block_load<float, 32>((uint32_t) b * 128u);
        float mixed_sum = 0.0f;
        auto run_pair = [&](int c0, Row& r0, Row& r1) SYCL_ESIMD_FUNCTION {
            simd<float, 32> acc0 = 0.0f;
            simd<float, 32> acc1 = 0.0f;
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                simd<int8_t, 32> q0 = r0.data.template select<32, 1>(32 * b).template bit_cast_view<int8_t>();
                simd<int8_t, 32> q1 = r1.data.template select<32, 1>(32 * b).template bit_cast_view<int8_t>();
                const float s0 = r0.sc[b];
                const float s1 = r1.sc[b];
                acc0 = gr_fma(simd<float, 32>(simd<int, 32>(q0)) * s0, lb[b], acc0);
                acc1 = gr_fma(simd<float, 32>(simd<int, 32>(q1)) * s1, lb[b], acc1);
            }
            const float dot0 = reduce<float>(acc0, std::plus<>{});
            const float dot1 = reduce<float>(acc1, std::plus<>{});
            auto finish = [&](int c, float dot) SYCL_ESIMD_FUNCTION {
                const size_t idx = (size_t) c * N + (size_t) d;
                float rv = a.R[idx];
                if (a.apply) {
                    const float gw = 2.0f / (1.0f + exp(a.inj_prev[c] * (-0.25f)));
                    rv = gr_fma1(a.bo_prev[d], gw, rv);
                    a.R_out[idx] = rv;
                }
                const float g = 1.0f / (1.0f + exp(-dot));
                mixed_sum = gr_fma1(rv * a.w_norm[idx] * rs_l[c], g, mixed_sum);
            };
            finish(c0, dot0);
            finish(c0 + 1, dot1);
        };
        run_pair(0, pre0, pre1);
        if (d + 1 < N) {
            const uint8_t* nq2 = a.q8 + ((size_t) 2 * N + (size_t) d) * ROW_BYTES;
            const uint8_t* nq3 = a.q8 + ((size_t) 3 * N + (size_t) d) * ROW_BYTES;
            esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                     esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(nq2));
            esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                     esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(nq2 + 128));
            esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                     esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(nq3));
            esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                     esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(nq3 + 128));
            if constexpr (ROW_BYTES > 256) {
                esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                         esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                    reinterpret_cast<const uint32_t*>(nq2 + 256));
                esimd_exp::lsc_prefetch<uint32_t, 32, esimd_exp::lsc_data_size::default_size,
                                         esimd_exp::cache_hint::cached, esimd_exp::cache_hint::cached>(
                    reinterpret_cast<const uint32_t*>(nq3 + 256));
            }
        }
        Row r2, r3;
        r2.load(a.q8 + ((size_t) 2 * N + (size_t) d) * ROW_BYTES);
        r3.load(a.q8 + ((size_t) 3 * N + (size_t) d) * ROW_BYTES);
        run_pair(2, r2, r3);
        a.mixed[d] = mixed_sum * 0.25f;
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// One-time repack of a row-split Q6_0 / Q5_0 matrix [rows][cols] into the Q8_0 row-split layout (exact: the 6- and
// 5-bit codes are int8 values and the fp16 block scales are copied unchanged).
template <HcQuantFmt FMT>
struct GrRepackHcQ8Kernel {
    const uint8_t* src;
    uint8_t* dst;
    int64_t cols;
    size_t src_row_bytes;
    size_t dst_row_bytes;

    void operator()(sycl::id<2> id) const {
        const int64_t r = (int64_t) id[0], b = (int64_t) id[1];
        const uint8_t* s = src + (size_t) r * src_row_bytes;
        uint8_t* d = dst + (size_t) r * dst_row_bytes;
        const size_t e0 = (size_t) b * 32u;
        const size_t sc_off = FMT == HcQuantFmt::Q6_0 ? (size_t) (cols / 2 + cols / 4)
                                                       : (size_t) (cols / 2 + cols / 8);
        reinterpret_cast<uint16_t*>(d + cols)[(size_t) b] = reinterpret_cast<const uint16_t*>(s + sc_off)[(size_t) b];
        int8_t* out = reinterpret_cast<int8_t*>(d + e0);
        const int off = FMT == HcQuantFmt::Q6_0 ? 32 : 16;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const size_t e = e0 + (size_t) i;
            const uint32_t lo = (e & 1) ? ((uint32_t) s[e >> 1] >> 4u) : ((uint32_t) s[e >> 1] & 0xFu);
            uint32_t hi;
            if constexpr (FMT == HcQuantFmt::Q6_0)
                hi = ((uint32_t) s[(size_t) cols / 2 + (e >> 2)] >> (2u * (uint32_t) (e & 3u))) & 3u;
            else
                hi = ((uint32_t) s[(size_t) cols / 2 + (e >> 3)] >> ((uint32_t) e & 7u)) & 1u;
            out[i] = (int8_t) ((int) (lo | (hi << 4u)) - off);
        }
    }
};
}  // namespace

bool int8_dpas16(const sycl::device& d) {
    namespace mx = sycl::ext::oneapi::experimental::matrix;
    for (const auto& c : matrix_combinations(d))
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
            (c.nsize == 16 || (c.nsize == 0 && c.max_nsize >= 16)) && (c.ksize == 32 || (c.ksize == 0 && c.max_ksize >= 32)))
            return true;
    return false;
}

static bool has_sg_size(const sycl::device& d, size_t want) {
    for (size_t s : d.get_info<sycl::info::device::sub_group_sizes>()) {
        if (s == want) return true;
    }
    return false;
}

bool int8_dpas8(const sycl::device& d) {
    static core::PerDevice<bool> per_device;
    return per_device.get(d, [&d] {
        if (no_xmx()) return false;
        const auto bk = d.get_backend();
        if (bk != sycl::backend::ext_oneapi_level_zero && bk != sycl::backend::opencl) return false;
        if (!has_sg_size(d, 8u) || int8_dpas16(d)) return false;
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        for (const auto& c : matrix_combinations(d))
            if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
                (c.msize == 8 || (c.msize == 0 && c.max_msize >= 8)) &&
                (c.nsize == 8 || (c.nsize == 0 && c.max_nsize >= 8)) &&
                (c.ksize == 32 || (c.ksize == 0 && c.max_ksize >= 32)))
                return true;
        return false;
    });
}

bool fp16_dpas8(const sycl::device& d) {
    static core::PerDevice<bool> per_device;
    return per_device.get(d, [&d] {
        if (no_xmx()) return false;
        const auto bk = d.get_backend();
        if (bk != sycl::backend::ext_oneapi_level_zero && bk != sycl::backend::opencl) return false;
        if (!has_sg_size(d, 8u)) return false;
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        bool has8 = false;
        for (const auto& c : matrix_combinations(d)) {
            if (c.atype == mx::matrix_type::fp16 && c.btype == mx::matrix_type::fp16 &&
                c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 &&
                (c.msize == 8 || (c.msize == 0 && c.max_msize >= 8)) &&
                (c.ksize == 16 || (c.ksize == 0 && c.max_ksize >= 16))) {
                if (c.nsize == 16 || (c.nsize == 0 && c.max_nsize >= 16)) return false;
                if (c.nsize == 8 || (c.nsize == 0 && c.max_nsize >= 8)) has8 = true;
            }
        }
        return has8;
    });
}

bool s4_dpas16(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        if (no_xmx() || !int8_dpas16(d)) return false;
        const auto bk = d.get_backend();
        if (bk != sycl::backend::ext_oneapi_level_zero && bk != sycl::backend::opencl) return false;
        int* out = sycl::malloc_device<int>(1, q);
        if (out == nullptr) return false;
        int ok = 0;
        try {
            q.submit([&](sycl::handler& h) { h.parallel_for(sycl::range<1>(1), S4DpasCheck{out}); });
            q.memcpy(&ok, out, sizeof(int)).wait();
        } catch (const sycl::exception&) {
            ok = 0;
        }
        sycl::free(out, q);
        return ok == 1;
    });
}

static int64_t esimd_core_count(const sycl::device& d) {
    static core::PerDevice<int64_t> per_device;
    return per_device.get(d, [&d] {
        const int64_t cu = (int64_t) d.get_info<sycl::info::device::max_compute_units>();
        return cu > 8 ? cu / 8 : 1;
    });
}

bool iq_mmq_q4_0_esimd(sycl::queue& q, const uint8_t* w, const uint8_t* const* wtab, size_t woff, size_t expert_bytes,
                       int64_t w_rows, int64_t w_cols, int n, const int8_t* x8, const float* xs, int64_t total_rows,
                       const int32_t* bounds, int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst,
                       sycl::event& e) {
    (void) total_rows;
    if (n <= 0 || w_rows <= 0 || w_cols <= 0 || w_cols % 32 != 0 || max_rows <= 0 || !s4_dpas16(q)) return false;
    const size_t row_bytes = (size_t) (w_cols / 32) * 18u;
    const sycl::device d = q.get_device();
    const int64_t cores = esimd_core_count(d);
    const uint64_t lmem = d.get_info<sycl::info::device::local_mem_size>();

    const auto launch_slm_splitk = [&](auto wm_tag) -> bool {
        constexpr int WM = decltype(wm_tag)::value;
        using K = Q4S4GroupedSlmSplitKEsimd<WM>;
        if (lmem < (uint64_t) K::SLM_BYTES) return false;
        const int64_t tiles_m = (max_rows + WM - 1) / WM;
        const int64_t tiles_n = (w_rows + K::WN - 1) / K::WN;
        Q4S4GroupedArgs args{w, wtab, woff, expert_bytes, row_bytes, x8, xs, bounds, ids, dst, w_cols, w_rows, ld_dst,
                             tiles_m, tiles_n};
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) n * (size_t) (tiles_m * tiles_n) * (size_t) K::WG_T,
                                             (size_t) K::WG_T),
                           K{args});
        });
        return true;
    };
    const auto launch_wm = [&](auto wm_tag, auto wgt_tag) {
        constexpr int WM = decltype(wm_tag)::value;
        constexpr int WG_T = decltype(wgt_tag)::value;
        using K = Q4S4GroupedEsimd<WM, WG_T>;
        const int64_t tiles_m = (max_rows + WM - 1) / WM;
        const int64_t tiles_n = (w_rows + K::WN - 1) / K::WN;
        Q4S4GroupedArgs args{w, wtab, woff, expert_bytes, row_bytes, x8, xs, bounds, ids, dst, w_cols, w_rows, ld_dst,
                             tiles_m, tiles_n};
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) n * (size_t) (tiles_m * tiles_n) * (size_t) WG_T, (size_t) WG_T),
                           K{args});
        });
    };

    const int64_t wg_128 = (int64_t) n * ((w_rows + 127) / 128);
    if (max_rows <= 32 && w_cols >= 256 && wg_128 < 2 * cores) {
        if (max_rows <= 16 ? launch_slm_splitk(std::integral_constant<int, 16>{})
                           : launch_slm_splitk(std::integral_constant<int, 32>{}))
            return true;
    }
    if (max_rows >= 128 && (int64_t) n * ((max_rows + 63) / 64) * ((w_rows + 127) / 128) >= 2 * cores) {
        launch_wm(std::integral_constant<int, 64>{}, std::integral_constant<int, 8>{});
    } else if (max_rows > 16) {
        if ((int64_t) n * ((max_rows + 31) / 32) * ((w_rows + 127) / 128) >= 2 * cores)
            launch_wm(std::integral_constant<int, 32>{}, std::integral_constant<int, 8>{});
        else
            launch_wm(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{});
    } else {
        if (wg_128 >= 2 * cores)
            launch_wm(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
        else
            launch_wm(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{});
    }
    return true;
}

sycl::event repack_q4_0_s4_vnni(sycl::queue& q, const uint8_t* w_q4_0, uint8_t* w_vnni, int64_t N, int64_t K) {
    const int64_t nb = K / 32, ntiles = N / 16;
    const size_t row_bytes = (size_t) nb * 18u;
    return q.parallel_for(sycl::range<3>((size_t) ntiles, (size_t) nb, 16), [=](sycl::id<3> id) {
        const int64_t nt = (int64_t) id[0], b = (int64_t) id[1], c = (int64_t) id[2];
        const uint8_t* src = w_q4_0 + (size_t) (nt * 16 + c) * row_bytes + (size_t) b * 18u;
        uint8_t* dst = w_vnni + ((size_t) nt * (size_t) nb + (size_t) b) * 288u;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, 2);
        std::memcpy(dst + (size_t) c * 2u, &d_bits, 2);
        uint32_t* vnni_u32 = reinterpret_cast<uint32_t*>(dst + 32u);
        uint32_t lo16[4], hi16[4];
        for (int j = 0; j < 4; ++j) {
            uint32_t w = 0;
            std::memcpy(&w, src + 2u + (size_t) j * 4u, 4);
            const uint32_t s = w ^ 0x88888888u;
            const uint32_t lp = (s & 0x000F000Fu) | ((s >> 4) & 0x00F000F0u);
            lo16[j] = (lp & 0xFFu) | ((lp >> 8) & 0xFF00u);
            const uint32_t sh = s >> 4;
            const uint32_t hp = (sh & 0x000F000Fu) | ((sh >> 4) & 0x00F000F0u);
            hi16[j] = (hp & 0xFFu) | ((hp >> 8) & 0xFF00u);
        }
        vnni_u32[c] = lo16[0] | (lo16[1] << 16);
        vnni_u32[16 + c] = lo16[2] | (lo16[3] << 16);
        vnni_u32[32 + c] = hi16[0] | (hi16[1] << 16);
        vnni_u32[48 + c] = hi16[2] | (hi16[3] << 16);
    });
}

bool gemm_q4_0_s4_esimd(sycl::queue& q, const uint8_t* w_vnni, const float* x, float* y, int64_t M, int64_t N,
                        int64_t K, bool two_plane, bool named_barrier, sycl::event& e) {
    if (M <= 0 || N <= 0 || K <= 0 || N % 16 != 0 || K % 32 != 0 || !s4_dpas16(q)) return false;
    const sycl::device d = q.get_device();
    const int64_t cores = esimd_core_count(d);
    const uint64_t lmem = d.get_info<sycl::info::device::local_mem_size>();
    auto go_nb = [&](auto wm_tag, auto tp_tag) {
        constexpr int WM = decltype(wm_tag)::value;
        constexpr bool TP = decltype(tp_tag)::value;
        using Kern = Q4S4NamedBarrierEsimd<WM, TP>;
        const int64_t gm = (M + WM - 1) / WM;
        const int64_t gn = (N + Kern::WN - 1) / Kern::WN;
        Q4S4RepackedArgs args{w_vnni, x, y, M, N, K, gm, gn};
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>({(size_t) gm, (size_t) gn * (size_t) (2 * Kern::PROD_T)},
                                             {1, (size_t) (2 * Kern::PROD_T)}),
                           Kern{args});
        });
    };
    if (named_barrier) {
        if (M <= 16) {
            if (two_plane) go_nb(std::integral_constant<int, 16>{}, std::true_type{});
            else go_nb(std::integral_constant<int, 16>{}, std::false_type{});
        } else {
            if (two_plane) go_nb(std::integral_constant<int, 32>{}, std::true_type{});
            else go_nb(std::integral_constant<int, 32>{}, std::false_type{});
        }
        return true;
    }
    auto go_slm_splitk = [&](auto wm_tag, auto tp_tag) -> bool {
        constexpr int WM = decltype(wm_tag)::value;
        constexpr bool TP = decltype(tp_tag)::value;
        using Kern = Q4S4RepackedSlmSplitKEsimd<WM, TP>;
        if (lmem < (uint64_t) Kern::SLM_BYTES) return false;
        const int64_t gm = (M + WM - 1) / WM;
        const int64_t gn = (N + Kern::WN - 1) / Kern::WN;
        Q4S4RepackedArgs args{w_vnni, x, y, M, N, K, gm, gn};
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) (gm * gn) * (size_t) Kern::WG_T, (size_t) Kern::WG_T),
                           Kern{args});
        });
        return true;
    };
    auto go_repacked = [&](auto wm_tag, auto tp_tag, auto wgt_tag) {
        constexpr int WM = decltype(wm_tag)::value;
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr int WG_T = decltype(wgt_tag)::value;
        using Kern = Q4S4RepackedEsimd<WM, TP, WG_T>;
        const int64_t gm = (M + WM - 1) / WM;
        const int64_t gn = (N + Kern::WN - 1) / Kern::WN;
        Q4S4RepackedArgs args{w_vnni, x, y, M, N, K, gm, gn};
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) (gm * gn) * (size_t) WG_T, (size_t) WG_T), Kern{args});
        });
    };
    auto dispatch_tp = [&](auto tp_tag) {
        const int64_t wg_128 = (N + 127) / 128;
        if (M <= 32 && K >= 256 && wg_128 < 2 * cores) {
            if (M <= 16 ? go_slm_splitk(std::integral_constant<int, 16>{}, tp_tag)
                        : go_slm_splitk(std::integral_constant<int, 32>{}, tp_tag))
                return;
        }
        if (M >= 128 && ((M + 63) / 64) * wg_128 >= 2 * cores) {
            go_repacked(std::integral_constant<int, 64>{}, tp_tag, std::integral_constant<int, 8>{});
        } else if (M > 16) {
            if (((M + 31) / 32) * wg_128 >= 2 * cores)
                go_repacked(std::integral_constant<int, 32>{}, tp_tag, std::integral_constant<int, 8>{});
            else
                go_repacked(std::integral_constant<int, 32>{}, tp_tag, std::integral_constant<int, 4>{});
        } else {
            if (wg_128 >= 2 * cores)
                go_repacked(std::integral_constant<int, 16>{}, tp_tag, std::integral_constant<int, 8>{});
            else
                go_repacked(std::integral_constant<int, 16>{}, tp_tag, std::integral_constant<int, 4>{});
        }
    };
    if (two_plane) dispatch_tp(std::true_type{});
    else dispatch_tp(std::false_type{});
    return true;
}

bool prompt_attn_esimd(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* ids,
                       const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                       sycl::event& e) {
    // STRATA_ESIMD_LV: the levels of q and p.  3 by default, not upstream's 2: two levels (15 bits) were off FP64 by
    // 3.1e-4 of 3.6 in qsa_prompt_attn_parity (the FP32 kernel 2.2e-6; upstream's own build the same, B70), three
    // 3.3e-6, at 9.3 ms a 32K chunk against two's 6.6 and the XMX FP16 kernel's 19.1.  2, 32 or 23: q 2 / p 2,
    // q 3 / p 2, q 2 / p 3 (A/B)
    static const int lv = [] {
        const char* v = strata::env_get("ESIMD_LV");
        return v ? (int) std::strtol(v, nullptr, 10) : 3;
    }();
    if (n_q <= 0 || page_size <= 0 || (page_size & (page_size - 1)) != 0) return false;
    const int i4r_bits = pools.k_i4r != nullptr ? pools.i4r_bits : 0;
    if (i4r_bits != 0 && (pools.v_i4r == nullptr || (i4r_bits != 4 && i4r_bits != 6))) return false;
    const sycl::device dev = q.get_device();
    const bool use_xe1 = !int8_dpas16(dev) && int8_dpas8(dev);
    if (use_xe1) {
        const size_t need_slm = lv == 2 ? EsimdAttnXe1<2, 2, 0>::SLM_BYTES : EsimdAttnXe1<3, 3, 0>::SLM_BYTES;
        if (dev.get_info<sycl::info::device::local_mem_size>() < need_slm) return false;
    }
    int sh = 0;
    while ((1 << sh) < page_size) ++sh;
    const Args a{qv, pools.k_q, pools.k_scale, pools.v_q, pools.v_scale, pools.k_i4r, pools.v_i4r, pools.page_table,
                 ids, steps, attn, (int) n_kv, (int) cap, sh, (int) (page_size - 1),
                 1.4426950408889634f / std::sqrt((float) HD), 0, nullptr, nullptr, 0};
    auto go = [&](const Args& b, int64_t nb) {
        if (use_xe1) {
            if (i4r_bits == 6)
                return lv == 2 ? launch_xe1<2, 2, 6>(q, b, nb) : lv == 32 ? launch_xe1<3, 2, 6>(q, b, nb)
                     : lv == 23 ? launch_xe1<2, 3, 6>(q, b, nb) : launch_xe1<3, 3, 6>(q, b, nb);
            if (i4r_bits == 4)
                return lv == 2 ? launch_xe1<2, 2, 4>(q, b, nb) : lv == 32 ? launch_xe1<3, 2, 4>(q, b, nb)
                     : lv == 23 ? launch_xe1<2, 3, 4>(q, b, nb) : launch_xe1<3, 3, 4>(q, b, nb);
            return lv == 2 ? launch_xe1<2, 2, 0>(q, b, nb) : lv == 32 ? launch_xe1<3, 2, 0>(q, b, nb)
                 : lv == 23 ? launch_xe1<2, 3, 0>(q, b, nb) : launch_xe1<3, 3, 0>(q, b, nb);
        }
        if (i4r_bits == 6)
            return lv == 2 ? launch<2, 2, 6>(q, b, nb) : lv == 32 ? launch<3, 2, 6>(q, b, nb)
                 : lv == 23 ? launch<2, 3, 6>(q, b, nb) : launch<3, 3, 6>(q, b, nb);
        if (i4r_bits == 4)
            return lv == 2 ? launch<2, 2, 4>(q, b, nb) : lv == 32 ? launch<3, 2, 4>(q, b, nb)
                 : lv == 23 ? launch<2, 3, 4>(q, b, nb) : launch<3, 3, 4>(q, b, nb);
        return lv == 2 ? launch<2, 2, 0>(q, b, nb) : lv == 32 ? launch<3, 2, 0>(q, b, nb)
             : lv == 23 ? launch<2, 3, 0>(q, b, nb) : launch<3, 3, 0>(q, b, nb);
    };
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        Args b = a;
        b.q = qv + q0 * n_kv * G * HD;
        b.ids = ids + q0 * cap;
        b.steps = steps + q0 * kStepCount;
        b.attn = attn + q0 * n_kv * G * HD;
        e = go(b, nb);
    }
    return true;
}

bool prompt_attn_esimd_fp16(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* ids,
                            const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn,
                            int64_t n_q, sycl::event& e) {
    if (n_q <= 0 || page_size <= 0 || (page_size & (page_size - 1)) != 0 || pools.k_pool == nullptr ||
        pools.v_pool == nullptr)
        return false;
    const sycl::device dev = q.get_device();
    if (!fp16_dpas8(dev) || dev.get_info<sycl::info::device::local_mem_size>() < EsimdAttnFp16Xe1::SLM_BYTES)
        return false;
    int sh = 0;
    while ((1 << sh) < page_size) ++sh;
    Args a{qv, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, pools.page_table, ids, steps, attn, (int) n_kv,
           (int) cap, sh, (int) (page_size - 1), 1.4426950408889634f / std::sqrt((float) HD), 0, nullptr, nullptr, 0};
    a.kh = reinterpret_cast<const uint16_t*>(pools.k_pool);
    a.vh = reinterpret_cast<const uint16_t*>(pools.v_pool);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        Args b = a;
        b.q = qv + q0 * n_kv * G * HD;
        b.ids = ids + q0 * cap;
        b.steps = steps + q0 * kStepCount;
        b.attn = attn + q0 * n_kv * G * HD;
        e = launch_fp16_xe1(q, b, nb);
    }
    return true;
}

size_t prompt_attn_esimd_union_slm() { return EsimdUnionAttn<3, 3, 6, kUnionT>::SLM_BYTES; }

bool prompt_attn_esimd_union(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* uids,
                             const uint8_t* umasks, const int32_t* ucount, int64_t ucap, int64_t n_kv,
                             int64_t page_size, float* attn, int64_t n_q, sycl::event& e) {
    constexpr int T = kUnionT;
    if (n_q <= 0 || page_size <= 0 || (page_size & (page_size - 1)) != 0 || pools.k_i4r == nullptr ||
        pools.v_i4r == nullptr || (pools.i4r_bits != 4 && pools.i4r_bits != 6) ||
        q.get_device().get_info<sycl::info::device::local_mem_size>() < prompt_attn_esimd_union_slm())
        return false;
    int sh = 0;
    while ((1 << sh) < page_size) ++sh;
    const int64_t groups = (n_q + T - 1) / T;
    for (int64_t g0 = 0; g0 < groups; g0 += 65535) {
        const int64_t ng = groups - g0 < 65535 ? groups - g0 : 65535;
        const Args a{qv + g0 * T * n_kv * G * HD, nullptr, nullptr, nullptr, nullptr, pools.k_i4r, pools.v_i4r,
                     pools.page_table, uids + g0 * ucap, nullptr, attn + g0 * T * n_kv * G * HD, (int) n_kv, (int) ucap,
                     sh, (int) (page_size - 1), 1.4426950408889634f / std::sqrt((float) HD), 0, umasks + g0 * ucap,
                     ucount + g0, (int) (n_q - g0 * T)};
        e = pools.i4r_bits == 6 ? launch_union<3, 3, 6, T>(q, a, ng) : launch_union<3, 3, 4, T>(q, a, ng);
    }
    return true;
}

size_t prompt_attn_esimd_gqa_union_slm() { return EsimdGqaUnionAttn<2, 2, 0, 4, 4>::SLM_BYTES; }

bool prompt_attn_esimd_gqa_union(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* uids,
                                 const uint8_t* umasks, const int32_t* ucount, int64_t ucap, int64_t n_kv,
                                 int g_heads, int64_t page_size, float* attn, int64_t n_q, sycl::event& e,
                                 const QsaAttnEpilogue* epilogue) {
    if (epilogue != nullptr && epilogue->applied != nullptr) *epilogue->applied = false;
    static const int qsa_planes_env = [] {
        const char* v = strata::env_get("QSA_PLANES");
        if (v != nullptr) {
            const long p = std::strtol(v, nullptr, 10);
            if (p >= 1 && p <= 3) return (int) p;
        }
        return 0;
    }();
    static const int gqa_pl = [] {
        const char* v = strata::env_get("QSA_GQA_PL");
        return (v != nullptr && std::strtol(v, nullptr, 10) == 3) ? 3 : 2;
    }();
    static const int gqa_ql = [] {
        const char* v = strata::env_get("QSA_GQA_QL");
        return (v != nullptr && std::strtol(v, nullptr, 10) == 3) ? 3 : 2;
    }();
    const int i4r_bits = pools.k_i4r != nullptr ? pools.i4r_bits : 0;
    if (i4r_bits != 0) {
        if (pools.v_i4r == nullptr || (i4r_bits != 4 && i4r_bits != 6)) return false;
    } else if (pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
               pools.v_q4 != nullptr) {
        return false;
    }
    const sycl::device dev = q.get_device();
    const bool use_xe1 = !int8_dpas16(dev) && int8_dpas8(dev);
    const int eff_planes =
        qsa_planes_env > 0 ? qsa_planes_env : ((gqa_ql == 3 || gqa_pl == 3) ? 3 : ((i4r_bits > 0 || pools.kv_1plane) ? 1 : 2));
    const bool fast_1p = (!use_xe1 && eff_planes == 1);
    const bool fast_2p = (!fast_1p && (eff_planes == 2 || (use_xe1 && eff_planes == 1)) && gqa_ql == 2 && gqa_pl == 2);
    const bool use_s4_pool = pools.kv_s4;
    if (use_s4_pool && (use_xe1 || i4r_bits != 0 || !fast_1p || !s4_dpas16(q))) return false;
    const size_t need_slm =
        use_xe1 ? (fast_2p ? EsimdGqaUnionAttnXe1<2, 2, 0, 4, 4>::SLM_BYTES
                           : EsimdGqaUnionAttnXe1<3, 3, 6, 4, 4>::SLM_BYTES)
                : (fast_1p ? EsimdGqaUnionAttn<1, 1, 0, 4, 4>::SLM_BYTES
                           : (fast_2p ? EsimdGqaUnionAttn<2, 2, 0, 4, 4>::SLM_BYTES
                                      : EsimdGqaUnionAttn<3, 3, 6, 4, 4>::SLM_BYTES));
    if ((g_heads != 4 && g_heads != 6 && g_heads != 8) || n_q <= 0 || page_size <= 0 ||
        (page_size & (page_size - 1)) != 0 ||
        dev.get_info<sycl::info::device::local_mem_size>() < need_slm)
        return false;
    int epi_mode = 0;
    int epi_flags = (pools.kv_1plane && !use_s4_pool && i4r_bits == 0) ? 32 : 0;
    if (epilogue != nullptr && (fast_1p || fast_2p) && i4r_bits == 0 && epilogue->q_gate != nullptr &&
        ((reinterpret_cast<uintptr_t>(epilogue->q_gate) & 15u) == 0u)) {
        const bool ext_epi = epilogue->i4r_inv || epilogue->rot256 || epilogue->xform_smooth_inv != nullptr ||
                             epilogue->xform_sign != nullptr || epilogue->act_scale != 1.0f ||
                             epilogue->zero_empty_scale;
        const bool ext_align_ok =
            (epilogue->xform_smooth_inv == nullptr ||
             ((reinterpret_cast<uintptr_t>(epilogue->xform_smooth_inv) & 15u) == 0u)) &&
            (epilogue->xform_sign == nullptr || ((reinterpret_cast<uintptr_t>(epilogue->xform_sign) & 3u) == 0u));
        if (!ext_epi || (!use_xe1 && ext_align_ok)) {
            if (epilogue->out_xq != nullptr && epilogue->out_xs != nullptr &&
                ((reinterpret_cast<uintptr_t>(epilogue->out_xq) & 31u) == 0u)) {
                epi_mode = 2;
                epi_flags |= (epilogue->gate_bf16 ? 1 : 0) | (epilogue->rotated ? 2 : 0) |
                             (epilogue->i4r_inv ? 4 : 0) | (epilogue->rot256 ? 8 : 0) |
                             (epilogue->zero_empty_scale ? 16 : 0);
            } else if (epilogue->out_f16 != nullptr &&
                       ((reinterpret_cast<uintptr_t>(epilogue->out_f16) & 15u) == 0u)) {
                epi_mode = 1;
                epi_flags |= (epilogue->gate_bf16 ? 1 : 0) | (epilogue->i4r_inv ? 4 : 0);
            }
        }
    }
    int sh = 0;
    while ((1 << sh) < page_size) ++sh;
    auto dispatch = [&](auto gh_tag, auto qg_tag) {
        constexpr int GH = decltype(gh_tag)::value;
        constexpr int QG = decltype(qg_tag)::value;
        const int64_t groups = (n_q + QG - 1) / QG;
        for (int64_t g0 = 0; g0 < groups; g0 += 65535) {
            const int64_t ng = groups - g0 < 65535 ? groups - g0 : 65535;
            const int64_t q_off_tok = g0 * QG;
            const int64_t head_off = q_off_tok * n_kv * GH;
            const void* qg_ptr = nullptr;
            if (epi_mode != 0) {
                const size_t gate_elem_b = (epi_flags & 1) ? sizeof(uint16_t) : sizeof(float);
                qg_ptr = static_cast<const uint8_t*>(epilogue->q_gate) +
                         static_cast<size_t>(head_off) * 512u * gate_elem_b;
            }
            const Args a{qv + head_off * HD, pools.k_q, pools.k_scale, pools.v_q, pools.v_scale,
                         pools.k_i4r, pools.v_i4r, pools.page_table, uids + g0 * ucap, nullptr,
                         attn ? (attn + head_off * HD) : nullptr, (int) n_kv, (int) ucap, sh, (int) (page_size - 1),
                         1.4426950408889634f / std::sqrt((float) HD), 0, umasks + g0 * ucap, ucount + g0,
                         (int) (n_q - q_off_tok), qg_ptr,
                         epi_mode == 1 ? (epilogue->out_f16 + head_off * HD) : nullptr,
                         epi_mode == 2 ? (epilogue->out_xq + head_off * HD) : nullptr,
                         epi_mode == 2 ? (epilogue->out_xs + head_off * 2) : nullptr, epi_flags,
                         nullptr, nullptr,
                         epi_mode == 2 ? epilogue->xform_smooth_inv : nullptr,
                         epi_mode == 2 ? epilogue->xform_sign : nullptr,
                         epi_mode == 2 ? epilogue->act_scale : 1.0f};
            if (use_xe1) {
                if (fast_2p) {
                    if (epi_mode == 2) e = launch_gqa_union_xe1<2, 2, 0, GH, QG, 2>(q, a, ng);
                    else if (epi_mode == 1) e = launch_gqa_union_xe1<2, 2, 0, GH, QG, 1>(q, a, ng);
                    else e = i4r_bits == 6 ? launch_gqa_union_xe1<2, 2, 6, GH, QG, 0>(q, a, ng)
                           : i4r_bits == 4 ? launch_gqa_union_xe1<2, 2, 4, GH, QG, 0>(q, a, ng)
                                           : launch_gqa_union_xe1<2, 2, 0, GH, QG, 0>(q, a, ng);
                } else if (gqa_pl == 2) {
                    e = i4r_bits == 6 ? launch_gqa_union_xe1<3, 2, 6, GH, QG>(q, a, ng)
                      : i4r_bits == 4 ? launch_gqa_union_xe1<3, 2, 4, GH, QG>(q, a, ng)
                                      : launch_gqa_union_xe1<3, 2, 0, GH, QG>(q, a, ng);
                } else {
                    e = i4r_bits == 6 ? launch_gqa_union_xe1<3, 3, 6, GH, QG>(q, a, ng)
                      : i4r_bits == 4 ? launch_gqa_union_xe1<3, 3, 4, GH, QG>(q, a, ng)
                                      : launch_gqa_union_xe1<3, 3, 0, GH, QG>(q, a, ng);
                }
            } else if (fast_1p) {
                if (use_s4_pool) {
                    if (epi_mode == 2) e = launch_gqa_union<1, 1, 14, GH, QG, 2>(q, a, ng);
                    else if (epi_mode == 1) e = launch_gqa_union<1, 1, 14, GH, QG, 1>(q, a, ng);
                    else e = launch_gqa_union<1, 1, 14, GH, QG, 0>(q, a, ng);
                } else if (epi_mode == 2) e = launch_gqa_union<1, 1, 0, GH, QG, 2>(q, a, ng);
                else if (epi_mode == 1) e = launch_gqa_union<1, 1, 0, GH, QG, 1>(q, a, ng);
                else e = i4r_bits == 6 ? launch_gqa_union<1, 1, 6, GH, QG, 0>(q, a, ng)
                       : i4r_bits == 4 ? launch_gqa_union<1, 1, 4, GH, QG, 0>(q, a, ng)
                                       : launch_gqa_union<1, 1, 0, GH, QG, 0>(q, a, ng);
            } else if (fast_2p) {
                if (epi_mode == 2) e = launch_gqa_union<2, 2, 0, GH, QG, 2>(q, a, ng);
                else if (epi_mode == 1) e = launch_gqa_union<2, 2, 0, GH, QG, 1>(q, a, ng);
                else e = i4r_bits == 6 ? launch_gqa_union<2, 2, 6, GH, QG, 0>(q, a, ng)
                       : i4r_bits == 4 ? launch_gqa_union<2, 2, 4, GH, QG, 0>(q, a, ng)
                                       : launch_gqa_union<2, 2, 0, GH, QG, 0>(q, a, ng);
            } else if (gqa_pl == 2) {
                e = i4r_bits == 6 ? launch_gqa_union<3, 2, 6, GH, QG>(q, a, ng)
                  : i4r_bits == 4 ? launch_gqa_union<3, 2, 4, GH, QG>(q, a, ng)
                                  : launch_gqa_union<3, 2, 0, GH, QG>(q, a, ng);
            } else {
                e = i4r_bits == 6 ? launch_gqa_union<3, 3, 6, GH, QG>(q, a, ng)
                  : i4r_bits == 4 ? launch_gqa_union<3, 3, 4, GH, QG>(q, a, ng)
                                  : launch_gqa_union<3, 3, 0, GH, QG>(q, a, ng);
            }
        }
    };
    if (g_heads == 4) dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    else if (g_heads == 6) dispatch(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{});
    else dispatch(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
    if (epi_mode != 0 && epilogue->applied != nullptr) *epilogue->applied = true;
    return true;
}

bool bf16_dpas16(const sycl::device& d) {
    static core::PerDevice<bool> per_device;
    return per_device.get(d, [&d] {
        if (no_xmx() || strata::env_auto("NO_BF16_MMA") == 1) return false;
        const auto bk = d.get_backend();
        if (bk != sycl::backend::ext_oneapi_level_zero && bk != sycl::backend::opencl) return false;
        bool has_sg16 = false;
        for (size_t s : d.get_info<sycl::info::device::sub_group_sizes>()) {
            if (s == 16u) { has_sg16 = true; break; }
        }
        if (!has_sg16) return false;
        namespace mx = sycl::ext::oneapi::experimental::matrix;
        for (const auto& c : matrix_combinations(d)) {
            if (c.atype == mx::matrix_type::bf16 && c.btype == mx::matrix_type::bf16 &&
                c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 &&
                (c.msize == 8 || (c.msize == 0 && c.max_msize >= 8)) &&
                (c.nsize == 16 || (c.nsize == 0 && c.max_nsize >= 16)) &&
                (c.ksize == 16 || (c.ksize == 0 && c.max_ksize >= 16))) {
                return true;
            }
        }
        return false;
    });
}

// The weights in the Q8_0 row-split layout: Q8_0 as is, Q6_0 / Q5_0 repacked once into a cached device copy.
static const uint8_t* gr_q8_repacked(sycl::queue& q, const uint8_t* src, size_t rows, size_t cols, HcQuantFmt fmt) {
    if (fmt == HcQuantFmt::Q8_0) return src;
    if (fmt != HcQuantFmt::Q6_0 && fmt != HcQuantFmt::Q5_0) return nullptr;
    if (src == nullptr || rows == 0 || cols == 0 || (cols & 31u) != 0u) return nullptr;
    struct Entry {
        const uint8_t* src;
        size_t rows, cols;
        HcQuantFmt fmt;
        uint8_t* dst;
    };
    static std::mutex mu;
    static std::vector<Entry> cache;
    std::lock_guard<std::mutex> guard(mu);
    for (const Entry& e : cache)
        if (e.src == src && e.rows == rows && e.cols == cols && e.fmt == fmt) return e.dst;
    const size_t dst_row = cols + cols / 16;
    const size_t dst_bytes = rows * dst_row;
    size_t free_b = 0, total_b = 0;
    if (strata::gpu::mem_info(&free_b, &total_b) && free_b < dst_bytes + ((size_t) 512 << 20)) return nullptr;
    uint8_t* dst = static_cast<uint8_t*>(strata::gpu::alloc_device(dst_bytes));
    if (dst == nullptr) return nullptr;
    try {
        // a separate queue: during a window's graph recording the one-time repack must stay out of the graph
        static std::vector<std::pair<sycl::device, std::unique_ptr<sycl::queue>>> queues;
        const sycl::device dev = q.get_device();
        sycl::queue* rq = nullptr;
        for (auto& [d, pq] : queues)
            if (d == dev) {
                rq = pq.get();
                break;
            }
        if (rq == nullptr) {
            queues.emplace_back(dev, std::make_unique<sycl::queue>(q.get_context(), dev,
                                                                   sycl::property::queue::in_order{}));
            rq = queues.back().second.get();
        }
        const size_t src_row = (size_t) hc_quant_row_bytes((int64_t) cols, fmt);
        const sycl::range<2> rng(rows, cols / 32);
        if (fmt == HcQuantFmt::Q6_0)
            rq->parallel_for(rng, GrRepackHcQ8Kernel<HcQuantFmt::Q6_0>{src, dst, (int64_t) cols, src_row, dst_row});
        else
            rq->parallel_for(rng, GrRepackHcQ8Kernel<HcQuantFmt::Q5_0>{src, dst, (int64_t) cols, src_row, dst_row});
        rq->wait_and_throw();
    } catch (const std::exception&) {
        strata::gpu::free(dst);
        return nullptr;
    }
    cache.push_back({src, rows, cols, fmt, dst});
    return dst;
}

bool gr_read_q8_down_t1_esimd(sycl::queue& q, const float* R, const float* bo_prev, const float* inj_prev,
                              const float* w_norm, const uint16_t* w_inject, const uint8_t* q8_down, float* part,
                              bool apply, int n_embd, int hc_lr, HcQuantFmt hc_fmt, sycl::event& e) {
    if (n_embd != 2048 && n_embd != 2560) return false;
    if (hc_lr != (n_embd == 2048 ? 256 : 320)) return false;
    if (hc_fmt != HcQuantFmt::Q6_0 && hc_fmt != HcQuantFmt::Q5_0 && hc_fmt != HcQuantFmt::Q8_0) return false;
    if (!R || !w_norm || !q8_down || !part) return false;
    if (apply && (!bo_prev || !inj_prev)) return false;
    uintptr_t am = reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm) |
                   reinterpret_cast<uintptr_t>(q8_down) | reinterpret_cast<uintptr_t>(part);
    if (apply) am |= reinterpret_cast<uintptr_t>(bo_prev);
    if (w_inject != nullptr) am |= reinterpret_cast<uintptr_t>(w_inject);
    if ((am & 3u) != 0u) return false;
    if (!bf16_dpas16(q.get_device())) return false;
    const uint8_t* qp = gr_q8_repacked(q, q8_down, (size_t) hc_lr, (size_t) n_embd * 4u, hc_fmt);
    if (qp != nullptr) {
        auto go_q8 = [&]<int N, int LR>() {
            using K = GrReadQ8DownT1Q8Kernel<N, LR>;
            const typename K::Args args{R, bo_prev, inj_prev, w_norm, w_inject, qp, part, apply};
            const size_t ng = (size_t) 16 * K::NRG;
            e = q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), K{args}); });
            return true;
        };
        if (n_embd == 2048) return go_q8.template operator()<2048, 256>();
        return go_q8.template operator()<2560, 320>();
    }
    auto go = [&]<int N, int LR, HcQuantFmt F>() {
        using K = GrReadQ8DownT1Esimd<N, LR, F>;
        const typename K::Args args{R, bo_prev, inj_prev, w_norm, w_inject, q8_down, part, apply};
        const size_t ng = (size_t) 16 * K::NRG;
        e = q.submit([&](sycl::handler& h) { h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), K{args}); });
        return true;
    };
    if (n_embd == 2048) {
        if (hc_fmt == HcQuantFmt::Q6_0) return go.template operator()<2048, 256, HcQuantFmt::Q6_0>();
        if (hc_fmt == HcQuantFmt::Q5_0) return go.template operator()<2048, 256, HcQuantFmt::Q5_0>();
        return go.template operator()<2048, 256, HcQuantFmt::Q8_0>();
    }
    if (hc_fmt == HcQuantFmt::Q6_0) return go.template operator()<2560, 320, HcQuantFmt::Q6_0>();
    if (hc_fmt == HcQuantFmt::Q5_0) return go.template operator()<2560, 320, HcQuantFmt::Q5_0>();
    return go.template operator()<2560, 320, HcQuantFmt::Q8_0>();
}

bool gr_up_q8_t1_esimd(sycl::queue& q, const uint8_t* q8_up, const float* part, const float* R, float* R_out,
                       const float* bo_prev, const float* inj_prev, const float* w_norm, float eps, float* rs,
                       float* inject_out, float* mixed, bool apply, bool has_inject, int n_embd, int hc_lr,
                       HcQuantFmt hc_fmt, sycl::event& e) {
    if (n_embd != 2048 && n_embd != 2560) return false;
    if (hc_lr != (n_embd == 2048 ? 256 : 320)) return false;
    if (hc_fmt != HcQuantFmt::Q6_0 && hc_fmt != HcQuantFmt::Q5_0 && hc_fmt != HcQuantFmt::Q8_0) return false;
    if (!q8_up || !part || !R || !w_norm || !rs || !mixed) return false;
    if (apply && (!R_out || !bo_prev || !inj_prev)) return false;
    if (has_inject && !inject_out) return false;
    if (((reinterpret_cast<uintptr_t>(q8_up) | reinterpret_cast<uintptr_t>(part)) & 3u) != 0u) return false;
    if (!bf16_dpas16(q.get_device())) return false;
    const uint8_t* qp = gr_q8_repacked(q, q8_up, (size_t) n_embd * 4u, (size_t) hc_lr, hc_fmt);
    if (qp != nullptr) {
        auto go_q8 = [&]<int N, int LR>() {
            using K = GrUpQ8T1Q8Kernel<N, LR>;
            const typename K::Args args{qp, part, R, R_out, bo_prev, inj_prev, w_norm, eps, rs, inject_out, mixed,
                                        apply, has_inject};
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>((size_t) (N / 16) * 16u, 16u), K{args});
            });
            return true;
        };
        if (n_embd == 2048) return go_q8.template operator()<2048, 256>();
        return go_q8.template operator()<2560, 320>();
    }
    auto go = [&]<int N, int LR, HcQuantFmt F>() {
        using K = GrUpQ8T1Esimd<N, LR, F>;
        const typename K::Args args{q8_up, part, R, R_out, bo_prev, inj_prev, w_norm, eps, rs, inject_out, mixed,
                                    apply, has_inject};
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>((size_t) (N / 16) * 16u, 16u), K{args});
        });
        return true;
    };
    if (n_embd == 2048) {
        if (hc_fmt == HcQuantFmt::Q6_0) return go.template operator()<2048, 256, HcQuantFmt::Q6_0>();
        if (hc_fmt == HcQuantFmt::Q5_0) return go.template operator()<2048, 256, HcQuantFmt::Q5_0>();
        return go.template operator()<2048, 256, HcQuantFmt::Q8_0>();
    }
    if (hc_fmt == HcQuantFmt::Q6_0) return go.template operator()<2560, 320, HcQuantFmt::Q6_0>();
    if (hc_fmt == HcQuantFmt::Q5_0) return go.template operator()<2560, 320, HcQuantFmt::Q5_0>();
    return go.template operator()<2560, 320, HcQuantFmt::Q8_0>();
}

bool fused_gr_down_silu_esimd(sycl::queue& q, const uint16_t* xn16, const uint16_t* w_down, uint16_t* lo16,
                              int64_t T, int64_t D, int64_t LR, float pre_scale, sycl::event& e) {
    if (T <= 0 || D <= 0 || (D & 31) != 0 || D * 2 > (1 << 24) || T > (1 << 24)) return false;
    if ((LR != 256 && LR != 320) || !bf16_dpas16(q.get_device())) return false;
    if (((reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_down)) & 63u) != 0u) return false;
    const HcDownSiluArgs args{xn16, w_down, lo16, T, D, LR, pre_scale};
    const size_t gm = (size_t) ((T + 31) / 32);
    if (LR == 256) {
        if (T >= 4096 && ((reinterpret_cast<uintptr_t>(lo16) & 63u) == 0u)) {
            using K = HcDownSilu2DEsimd<2>;
            const size_t ng = (size_t) ((T + K::BM - 1) / K::BM) * (size_t) (LR / K::BN);
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * (size_t) K::WG, (size_t) K::WG), K{args});
            });
        } else if (T >= 256 && ((reinterpret_cast<uintptr_t>(lo16) & 31u) == 0u)) {
            using K = HcDownSilu2DEsimd<1>;
            const size_t ng = (size_t) ((T + K::BM - 1) / K::BM) * (size_t) (LR / K::BN);
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * (size_t) K::WG, (size_t) K::WG), K{args});
            });
        } else {
            using K = HcDownSiluEsimd<1, 16>;
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(gm * 16u, 16u), K{args});
            });
        }
    } else {
        using K = HcDownSiluEsimd<2, 10>;
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gm * 10u, 10u), K{args});
        });
    }
    return true;
}

bool fused_gr_up_mix_esimd(sycl::queue& q, const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16,
                           float* mixed, uint16_t* mixed16, uint16_t* mixed_h, uint16_t* mixed16_lo,
                           int64_t T, int64_t N, int64_t LR, sycl::event& e) {
    if (T <= 0 || N <= 0 || (N & 15) != 0 || LR <= 0 || (LR & 31) != 0 || LR * 2 > (1 << 24) || T > (1 << 24) ||
        4 * N * 2 > (1 << 24))
        return false;
    const sycl::device d = q.get_device();
    if (!bf16_dpas16(d)) return false;
    if (((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(w_up) | reinterpret_cast<uintptr_t>(xn16)) &
         63u) != 0u)
        return false;
    const uint64_t lmem = d.get_info<sycl::info::device::local_mem_size>();
    if (T >= 64 && (N & 31) == 0 && (LR == 256 || LR == 320)) {
        auto launch_slm = [&](auto lr_tag) -> bool {
            constexpr int LRC = decltype(lr_tag)::value;
            using K = FusedGrUpMixSlmEsimd<LRC>;
            if (lmem < K::SLM_BYTES) return false;
            const int64_t tiles_m = (T + K::WM - 1) / K::WM;
            const int64_t tiles_n = (N + K::WN - 1) / K::WN;
            const FusedGrUpMixArgs args{lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo,
                                        T, N, LR, tiles_m, tiles_n};
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>((size_t) (tiles_m * tiles_n) * (size_t) K::WG_T, (size_t) K::WG_T),
                               K{args});
            });
            return true;
        };
        if (LR == 256 ? launch_slm(std::integral_constant<int, 256>{})
                      : launch_slm(std::integral_constant<int, 320>{}))
            return true;
    }
    using K = FusedGrUpMixEsimd<32, 8>;
    const int64_t tiles_m = (T + 31) / 32;
    const int64_t tiles_n = (N + K::WN - 1) / K::WN;
    const FusedGrUpMixArgs args{lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo, T, N, LR, tiles_m, tiles_n};
    e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) (tiles_m * tiles_n) * 8u, 8u), K{args});
    });
    return true;
}

static bool hc_write_esimd_ok(const sycl::device& d, int64_t T, int n_embd, uintptr_t align_mask) {
    static const bool on = strata::env_auto("HC_ESIMD") != 0;
    if (!on || T < 16 || (n_embd != 2048 && n_embd != 2560)) return false;
    if ((align_mask & 15u) != 0u) return false;
    if (!bf16_dpas16(d)) return false;
    return d.get_info<sycl::info::device::local_mem_size>() >= HcWriteEsimd<2048, 1>::SLM_BYTES;
}

bool hc_norm_rs_inj_esimd(sycl::queue& q, const float* R, const float* w_norm, const uint16_t* w_inj, float eps,
                          float* rs_out, uint16_t* xn16, float* inj_out, int64_t T, int n_embd, sycl::event& e) {
    const uintptr_t am = reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm) |
                         reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_inj);
    if (!hc_write_esimd_ok(q.get_device(), T, n_embd, am)) return false;
    const HcWriteEsimdArgs args{nullptr, nullptr, nullptr, nullptr, nullptr, 0, const_cast<float*>(R), nullptr,
                                nullptr, 0, w_norm, w_inj, eps, rs_out, xn16, inj_out, T};
    const size_t ng = (size_t) ((T + 7) / 8);
    if (n_embd == 2048) {
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<2048, 0>{args});
        });
    } else {
        e = q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<2560, 0>{args});
        });
    }
    return true;
}

bool hc_write_norm_rs_inj_esimd(sycl::queue& q, float* R, const float* bo, const float* inj_prev, int64_t inj_ld,
                                const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out,
                                uint16_t* xn16, float* inj_next, int64_t T, int n_embd, sycl::event& e,
                                bool bo_bf16, bool r_f16) {
    const uintptr_t am = reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(bo) |
                         reinterpret_cast<uintptr_t>(w_norm_next) | reinterpret_cast<uintptr_t>(xn16) |
                         reinterpret_cast<uintptr_t>(w_inj_next);
    if (!hc_write_esimd_ok(q.get_device(), T, n_embd, am)) return false;
    const HcWriteEsimdArgs args{nullptr, nullptr, nullptr, nullptr, nullptr, 0, R, bo, inj_prev, inj_ld, w_norm_next,
                                w_inj_next, eps, rs_out, xn16, inj_next, T};
    const size_t ng = (size_t) ((T + 7) / 8);
    auto launch = [&]<int Nt, bool RB>() {
        if (bo_bf16) {
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<Nt, 5, RB>{args});
            });
        } else {
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<Nt, 1, RB>{args});
            });
        }
    };
    if (n_embd == 2048) {
        if (r_f16) launch.template operator()<2048, true>();
        else launch.template operator()<2048, false>();
    } else {
        if (r_f16) launch.template operator()<2560, true>();
        else launch.template operator()<2560, false>();
    }
    return true;
}

bool hc_moe_combine_write_norm_rs_inj_esimd(sycl::queue& q, const void* Dm, const int32_t* slot, const float* w_exp,
                                            const void* shared, const float* sg_ptr, int k, float* R,
                                            const float* inj_prev, int64_t inj_ld, const float* w_norm_next,
                                            const uint16_t* w_inj_next, float eps, float* rs_out, uint16_t* xn16,
                                            float* inj_next, int64_t T, int n_embd, bool dm_bf16, bool shared_bf16,
                                            sycl::event& e, bool r_f16) {
    if (k <= 0 || (!dm_bf16 && shared_bf16)) return false;
    const uintptr_t am = reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) |
                         reinterpret_cast<uintptr_t>(R) | reinterpret_cast<uintptr_t>(w_norm_next) |
                         reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_inj_next);
    if (!hc_write_esimd_ok(q.get_device(), T, n_embd, am)) return false;
    const HcWriteEsimdArgs args{Dm, slot, w_exp, shared, sg_ptr, k, R, nullptr, inj_prev, inj_ld, w_norm_next,
                                w_inj_next, eps, rs_out, xn16, inj_next, T};
    const size_t ng = (size_t) ((T + 7) / 8);
    auto dispatch_mode = [&]<int Nt, bool RB>() {
        if (!dm_bf16) {
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<Nt, 2, RB>{args});
            });
        } else if (!shared_bf16) {
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<Nt, 3, RB>{args});
            });
        } else {
            e = q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::nd_range<1>(ng * 16u, 16u), HcWriteEsimd<Nt, 4, RB>{args});
            });
        }
    };
    if (n_embd == 2048) {
        if (r_f16) dispatch_mode.template operator()<2048, true>();
        else dispatch_mode.template operator()<2048, false>();
    } else {
        if (r_f16) dispatch_mode.template operator()<2560, true>();
        else dispatch_mode.template operator()<2560, false>();
    }
    return true;
}

struct QsaBlockScoresEsimdArgs {
    const uint16_t* pooled_bf;
    const uint16_t* q_bf;
    const int32_t* steps;
    float* out;
    uint16_t* out_bf16;
    int64_t nq;
    int64_t max_blocks;
    int64_t reach;
    int step_count;
    int step_nbid;
};

// Zero-SLM, zero-barrier Xe2 ESIMD BF16 XMX QSA block scorer: each 256-GRF thread computes 32 M-rows (8 queries x 4
// indexer heads) x 64 pooled blocks (4 x 16) via hardware-transposed 2D loads + dpas_bf16, then folds ReLU+sum over
// the 4 heads in registers and emits coalesced 64B float16 (or 32B bf16x16) block stores. A 4x4 WG covers 32 queries
// x 256 blocks so concurrent threads reuse both q_bf and pooled_bf tiles in Xe-core L1/L2.
template <bool OUT_BF16>
struct QsaBlockScoresBf16Esimd {
    static constexpr int CN = 4;
    static constexpr int WG_M = 4;
    static constexpr int WG_N = 4;
    static constexpr int WG = WG_M * WG_N;
    static constexpr int Q_PER_T = 8;
    static constexpr int B_PER_T = CN * 16;   // 64
    static constexpr int Q_PER_WG = WG_M * Q_PER_T;   // 32
    static constexpr int B_PER_WG = WG_N * B_PER_T;   // 256
    QsaBlockScoresEsimdArgs a;

    void operator()(sycl::nd_item<2> ndi) const SYCL_ESIMD_KERNEL {
#if !STRATA_ESIMD_BODY
        (void) ndi; (void) a;
#else
        const int tid = (int) ndi.get_local_id(1);
        const int lm = tid >> 2;   // 0..3
        const int ln = tid & 3;    // 0..3
        const int64_t q0 = (int64_t) ndi.get_group(1) * Q_PER_WG + (int64_t) lm * Q_PER_T;
        const int64_t n_base = (int64_t) ndi.get_group(0) * B_PER_WG + (int64_t) ln * B_PER_T;
        if (q0 >= a.nq || n_base >= a.reach) return;

        const int64_t qlast = (q0 + Q_PER_T < a.nq ? q0 + Q_PER_T : a.nq) - 1;
        const int64_t last_block = a.steps[qlast * a.step_count + a.step_nbid];
        if (n_base >= last_block) return;

        const int64_t b_lim = a.reach < last_block ? a.reach : last_block;
        const auto* q_u8 = reinterpret_cast<const uint8_t*>(a.q_bf);
        const auto* p_u32 = reinterpret_cast<const uint32_t*>(a.pooled_bf);
        const unsigned surf_w = 128u * 2u - 1u;   // 256B row pitch (128 BF16)
        const unsigned surf_h_q = (unsigned) (a.nq * 4 - 1);
        const unsigned surf_h_p = (unsigned) (b_lim - 1);
        const int m0 = (int) (q0 * 4);

        simd<float, 128> acc[CN][4];
#pragma unroll
        for (int ci = 0; ci < CN; ++ci) {
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[ci][q] = 0.0f;
        }

        for (int k0 = 0; k0 < 128; k0 += 16) {
            if (k0 + 32 < 128) {
                esimd_exp::lsc_prefetch_2d<uint8_t, 32, 32, 1, esimd_exp::cache_hint::cached,
                                           esimd_exp::cache_hint::cached>(
                    q_u8, surf_w, surf_h_q, surf_w, (k0 + 32) * 2, m0);
#pragma unroll
                for (int ci = 0; ci < CN; ++ci) {
                    const int n0 = (int) (n_base + (int64_t) ci * 16);
                    esimd_exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, esimd_exp::cache_hint::cached,
                                               esimd_exp::cache_hint::cached>(
                        p_u32, surf_w, surf_h_p, surf_w, (k0 + 32) / 2, n0);
                }
            }
            simd<uint8_t, 1024> ax = esimd_exp::lsc_load_2d<uint8_t, 32, 32, 1, false, false>(
                q_u8, surf_w, surf_h_q, surf_w, k0 * 2, m0);
            auto ax32 = ax.template bit_cast_view<uint32_t>();
#pragma unroll
            for (int ci = 0; ci < CN; ++ci) {
                const int n0 = (int) (n_base + (int64_t) ci * 16);
                const simd<uint32_t, 128> bw = esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    p_u32, surf_w, surf_h_p, surf_w, k0 / 2, n0);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[ci][q] = dpas_bf16(acc[ci][q], bw, ax32.template select<64, 1>(q * 64));
                }
            }
        }

        int64_t nbid[Q_PER_T];
#pragma unroll
        for (int qi = 0; qi < Q_PER_T; ++qi) {
            const int64_t qq = q0 + qi;
            nbid[qi] = (qq < a.nq) ? (int64_t) a.steps[qq * a.step_count + a.step_nbid] : 0;
        }
        const simd<float, 16> z0(0.0f);
        auto emit_row_f32 = [&](int64_t qq, int64_t lim, int64_t n0, const simd<float, 16>& sv) SYCL_ESIMD_FUNCTION {
            float* dst = a.out + qq * a.max_blocks + n0;
            if (n0 + 16 <= lim) {
                block_store<float, 16>(dst, sv, properties{alignment<16>});
            } else {
                const int rem = (int) (lim - n0);
                for (int j = 0; j < rem; ++j) dst[j] = sv[j];
            }
        };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int64_t qq0 = q0 + (int64_t) q * 2;
            const int64_t qq1 = qq0 + 1;
            const int64_t lim0 = nbid[(size_t) q * 2] < a.max_blocks ? nbid[(size_t) q * 2] : a.max_blocks;
            const int64_t lim1 = nbid[(size_t) q * 2 + 1] < a.max_blocks ? nbid[(size_t) q * 2 + 1] : a.max_blocks;
            if constexpr (OUT_BF16) {
                if (qq0 < a.nq && n_base < lim0) {
                    simd<uint16_t, 64> hv64;
#pragma unroll
                    for (int ci = 0; ci < CN; ++ci) {
                        const simd<float, 16> s0 =
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(0)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(16)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(32)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(48)), z0);
                        hv64.template select<16, 1>(ci * 16) = bf16_rne16(s0);
                    }
                    uint16_t* dst0 = a.out_bf16 + qq0 * a.max_blocks + n_base;
                    if (n_base + 64 <= lim0) {
                        // Single 128B (2 full 64B cachelines) store eliminates 32B half-cacheline RFO in L2/DRAM.
                        block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst0),
                                                  hv64.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                    } else {
                        const int rem = (int) (lim0 - n_base);
                        for (int j = 0; j < rem; ++j) dst0[j] = hv64[j];
                    }
                }
                if (qq1 < a.nq && n_base < lim1) {
                    simd<uint16_t, 64> hv64;
#pragma unroll
                    for (int ci = 0; ci < CN; ++ci) {
                        const simd<float, 16> s1 =
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(64)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(80)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(96)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(112)), z0);
                        hv64.template select<16, 1>(ci * 16) = bf16_rne16(s1);
                    }
                    uint16_t* dst1 = a.out_bf16 + qq1 * a.max_blocks + n_base;
                    if (n_base + 64 <= lim1) {
                        block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(dst1),
                                                  hv64.template bit_cast_view<uint32_t>(), properties{alignment<16>});
                    } else {
                        const int rem = (int) (lim1 - n_base);
                        for (int j = 0; j < rem; ++j) dst1[j] = hv64[j];
                    }
                }
            } else {
#pragma unroll
                for (int ci = 0; ci < CN; ++ci) {
                    const int64_t n0 = n_base + (int64_t) ci * 16;
                    if (qq0 < a.nq && n0 < lim0) {
                        const simd<float, 16> s0 =
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(0)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(16)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(32)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(48)), z0);
                        emit_row_f32(qq0, lim0, n0, s0);
                    }
                    if (qq1 < a.nq && n0 < lim1) {
                        const simd<float, 16> s1 =
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(64)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(80)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(96)), z0) +
                            max<float>(simd<float, 16>(acc[ci][q].template select<16, 1>(112)), z0);
                        emit_row_f32(qq1, lim1, n0, s1);
                    }
                }
            }
        }
#endif
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

bool qsa_block_scores_bf16_esimd(sycl::queue& q, const uint16_t* pooled_bf, const uint16_t* q_bf, const int32_t* steps,
                                 int step_count, int step_nbid, int64_t nq, int64_t max_blocks, int64_t reach,
                                 float* out, uint16_t* out_bf16) {
    if (!bf16_dpas16(q.get_device())) return false;
    if (nq <= 0 || reach <= 0 || max_blocks <= 0 || (max_blocks & 3) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(pooled_bf) | reinterpret_cast<uintptr_t>(q_bf)) & 63u) != 0u) return false;
    const uintptr_t out_ptr = out_bf16 ? reinterpret_cast<uintptr_t>(out_bf16) : reinterpret_cast<uintptr_t>(out);
    if (out_ptr == 0u || (out_ptr & 15u) != 0u) return false;
    const QsaBlockScoresEsimdArgs args{pooled_bf, q_bf, steps, out, out_bf16, nq, max_blocks, reach, step_count, step_nbid};
    using K = QsaBlockScoresBf16Esimd<false>;
    const size_t gb = (size_t) ((reach + K::B_PER_WG - 1) / K::B_PER_WG);
    const size_t gq = (size_t) ((nq + K::Q_PER_WG - 1) / K::Q_PER_WG);
    q.submit([&](sycl::handler& h) {
        if (out_bf16 != nullptr) {
            h.parallel_for(sycl::nd_range<2>({gb, gq * (size_t) K::WG}, {1, (size_t) K::WG}),
                           QsaBlockScoresBf16Esimd<true>{args});
        } else {
            h.parallel_for(sycl::nd_range<2>({gb, gq * (size_t) K::WG}, {1, (size_t) K::WG}),
                           QsaBlockScoresBf16Esimd<false>{args});
        }
    });
    return true;
}

}  // namespace strata::kernels::xe
