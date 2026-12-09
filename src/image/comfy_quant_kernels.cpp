// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/comfy_quant_kernels.cpp - see include/strata/image/comfy_quant_kernels.hpp.
#include "strata/image/comfy_quant_kernels.hpp"

#include "strata/core/graph.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/rows_cols.hpp"
#include "strata/prefill/gemm.hpp"
#include "../kernels/xe/amd_wmma.hpp"
#include "../kernels/xe/cuda_intrinsics.hpp"
#include "../kernels/xe/device_caps.hpp"
#include "../kernels/xe/device_target.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace strata::image {

namespace comfy_quant_detail {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
namespace xe = strata::kernels::xe;

using strata::kernels::bf16_from_f32;
using strata::kernels::f16_from_f32;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (stream == nullptr) core::Runtime::get().wait(e, what);
}

// FP8 e4m3 byte as float: 4 exponent bits (bias 7), 3 mantissa bits, subnormal m/8 * 2^-6.
inline float e4m3(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
    const float v = e == 0u ? static_cast<float>(m) * 0.001953125f
                            : sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20));
    return s != 0u ? -v : v;
}

inline int8_t quant_i8(float v) { return static_cast<int8_t>(sycl::clamp(sycl::rint(v), -127.0f, 127.0f)); }

inline uint32_t pack4_i8(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return static_cast<uint32_t>(static_cast<uint8_t>(q0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

// Decode one group of 16 4-bit weights (8 packed bytes + 1 FP8 e4m3 scale) into 4 packed int8x4 words (16 bytes).
inline u32x4 decode_group16_i8(const uint8_t* src8, uint8_t srel_byte, const float* cb) {
    const float sg = e4m3(srel_byte);
    uint64_t raw = 0;
    std::memcpy(&raw, src8, 8);
    uint32_t w[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t pair = static_cast<uint32_t>(raw >> (16 * p));
        const int8_t q0 = quant_i8(cb[pair & 0xFu] * sg);
        const int8_t q1 = quant_i8(cb[(pair >> 4) & 0xFu] * sg);
        const int8_t q2 = quant_i8(cb[(pair >> 8) & 0xFu] * sg);
        const int8_t q3 = quant_i8(cb[(pair >> 12) & 0xFu] * sg);
        w[p] = pack4_i8(q0, q1, q2, q3);
    }
    return u32x4{w[0], w[1], w[2], w[3]};
}

// Write one scaled FP32 output element as FP32 or BF16.
inline void store_out(void* out, int64_t idx, float val, bool bf16_out) {
    if (bf16_out) static_cast<uint16_t*>(out)[idx] = bf16_from_f32(val);
    else static_cast<float*>(out)[idx] = val;
}

// 2D tile swizzle: walk SWZ consecutive M-tiles along the same N-tile so adjacent work-groups reuse packed weights in L2.
inline void swizzle_tile(int64_t linear_id, int64_t tiles_m, int64_t tiles_n, int64_t& tm, int64_t& tn) {
    constexpr int64_t kSwz = 8;
    const int64_t span = kSwz * tiles_n;
    const int64_t band = linear_id / span;
    const int64_t in = linear_id % span;
    const int64_t m_base = band * kSwz;
    const int64_t m_sz = sycl::min<int64_t>(kSwz, tiles_m - m_base);
    tn = in / m_sz;
    tm = m_base + (in % m_sz);
}

// ---- Intel XMX capability probe (same contract as iq_mmq.cpp: GRF256 bundle check; epilogue uses joint_matrix_store)

#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__) && !defined(__AMDGCN__)
#define STRATA_W4A8_INTEL 1
#else
#define STRATA_W4A8_INTEL 0
#endif

// Single-pass tile-fused W4A8 INT8 GEMM on Intel XMX (IS=1: Xe2 8x16x32 on SG16; IS=2: Alchemist 8x8x32 on SG8).
// Every K element accumulates directly in int32 across the entire K loop; sx[row] * s_channel[col] + bias[col]
// runs once in the SLM-staged epilogue with zero global INT8 weight materialization.
template<int IS, int WM_>
struct W4A8IntelKernel {
    static constexpr int IM = 8, IK = 32, IN = IS == 1 ? 16 : 8, ISG = IN;
    static constexpr int WM = WM_;
    static constexpr int WN = IS == 1 ? 128 : 64;
    static constexpr int KC = 128;
    static constexpr int NG = KC / 16;   // 8 groups of 16 per step (64-byte coalesced codes read per 8 lanes)
    static constexpr int NB = KC / IK;   // 4 XMX K-blocks of 32 per step
    static constexpr int CG = 4;         // column sub-group partitions
    static constexpr int NT = WN / (CG * IN);   // 2 col tiles per sub-group
    static constexpr int RG = (IS == 1 && WM == 128) ? 4 : (IS == 1 ? 2 : 4);
    static constexpr int MT = WM / (RG * IM);   // 4 row tiles (IS=1) or 2 (IS=2)
    static constexpr int NSG = RG * CG;
    static constexpr int LANES = NSG * ISG;
    static constexpr int A_BYTES = WM * KC;
    static constexpr int B_BYTES = WN * KC;   // VNNI [KC/4][WN] uint32_t
    static constexpr int EPI_BYTES = NSG * IM * IN * 4;
    static constexpr int LOCAL = (A_BYTES + B_BYTES > EPI_BYTES) ? (A_BYTES + B_BYTES) : EPI_BYTES;
    static_assert(WM % (RG * IM) == 0 && WN % (CG * IN) == 0 && NT == 2, "W4A8IntelKernel tile geometry");

    const int8_t* x8;
    const float* sx;
    const uint8_t* codes;
    const uint8_t* s_rel;
    const float* s_channel;
    const float* codebook;
    const float* bias;
    void* out;
    int64_t T, N, K, ldy, tiles_m, tiles_n;
    bool bf16_out;
    sycl::local_accessor<uint8_t, 1> lm;
    sycl::local_accessor<float, 1> cb_slm;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(ISG)>,
                                  sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const {
#if STRATA_W4A8_INTEL
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int lid = (int) it.get_local_id(0);
        int64_t tm = 0, tn = 0;
        swizzle_tile((int64_t) it.get_group(0), tiles_m, tiles_n, tm, tn);
        const int64_t m0 = tm * WM, n0 = tn * WN;
        const bool mtail = m0 + WM > T;
        const bool ntail = n0 + WN > N;
        const int rs = (sgid / CG) * MT * IM;
        const int cs = (sgid % CG) * NT * IN;

        if (lid < 16) cb_slm[lid] = codebook != nullptr ? codebook[lid] : static_cast<float>(lid) - 8.0f;
        const float* cb = cb_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        const auto ap = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<int8_t*>(base.get()));
        const auto bp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<int8_t*>(base.get() + A_BYTES));
        int8_t* al = ap.get();
        uint32_t* bw = reinterpret_cast<uint32_t*>(bp.get());

        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, IN> acc[MT][NT];
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NT; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);

        const int64_t k_half = K / 2;
        const int64_t k_grp = K / 16;
        constexpr int LDBV = WN * 4;

        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            sycl::group_barrier(it.get_group());
            const bool ktail = k0 + KC > K;
            // Load A tile [WM][KC] int8 (16 bytes per work-item iteration)
            for (int v = lid; v < WM * (KC / 16); v += LANES) {
                const int rr = v / (KC / 16), c = (v % (KC / 16)) * 16;
                const int64_t row = m0 + rr;
                u32x4 val = {0u, 0u, 0u, 0u};
                if ((!mtail || row < T) && (!ktail || k0 + c < K))
                    val = *reinterpret_cast<const u32x4*>(x8 + row * K + k0 + c);
                *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * KC + c) = val;
            }
            // Decode W tile [WN][KC] from packed 4-bit codes + FP8 e4m3 s_rel directly into VNNI SLM [KC/4][WN].
            // g is the fast index so 8 consecutive lanes read 64 contiguous bytes of codes and 8 bytes of s_rel.
            for (int v = lid; v < WN * NG; v += LANES) {
                const int nn = v / NG, g = v % NG;
                const int64_t wr = n0 + nn;
                u32x4 w4 = {0u, 0u, 0u, 0u};
                if ((!ntail || wr < N) && (!ktail || k0 + static_cast<int64_t>(g) * 16 < K)) {
                    const uint8_t* src8 = codes + wr * k_half + (k0 / 2) + static_cast<int64_t>(g) * 8;
                    const uint8_t sb = s_rel[wr * k_grp + (k0 / 16) + g];
                    w4 = decode_group16_i8(src8, sb, cb);
                }
                bw[(g * 4 + 0) * WN + nn] = w4[0];
                bw[(g * 4 + 1) * WN + nn] = w4[1];
                bw[(g * 4 + 2) * WN + nn] = w4[2];
                bw[(g * 4 + 3) * WN + nn] = w4[3];
            }
            sycl::group_barrier(it.get_group());

#pragma unroll
            for (int b = 0; b < NB; ++b) {
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, IN, mx::layout::ext_intel_packed> bm[NT];
#pragma unroll
                for (int j = 0; j < NT; ++j)
                    mx::joint_matrix_load(sg, bm[j], bp + static_cast<int>(b * 8 * LDBV + (cs + j * IN) * 4), LDBV);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> am;
                    mx::joint_matrix_load(sg, am, ap + static_cast<int>((rs + i * IM) * KC + b * IK), KC);
#pragma unroll
                    for (int j = 0; j < NT; ++j) mx::joint_matrix_mad(sg, acc[i][j], am, bm[j], acc[i][j]);
                }
            }
        }

        // Epilogue: stage each IM x IN accumulator through SLM via joint_matrix_store (layout-independent, no GRF spill)
        sycl::group_barrier(it.get_group());
        const auto sti = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
                             reinterpret_cast<int32_t*>(base.get())) +
                         static_cast<int>(sgid * IM * IN);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int64_t col = n0 + cs + (int64_t) j * IN + lane;
            const bool col_ok = col < N;
            const float sw = col_ok ? s_channel[col] : 0.0f;
            const float bi = (col_ok && bias != nullptr) ? bias[col] : 0.0f;
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                mx::joint_matrix_store(sg, acc[i][j], sti, IN, mx::layout::row_major);
                sycl::group_barrier(sg);
                if (col_ok) {
#pragma unroll
                    for (int r = 0; r < IM; ++r) {
                        const int64_t row = m0 + rs + (int64_t) i * IM + r;
                        if (row < T) {
                            const float y = sycl::fma(static_cast<float>(sti[r * IN + lane]), sx[row] * sw, bi);
                            store_out(out, row * ldy + col, y, bf16_out);
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        }
#else
        (void) it;
#endif
    }
};

// NVIDIA joint_matrix (16x16x16 INT8 on SG32) and AMD RDNA WMMA (16x16x16 INT8 on SG32) single-pass fused W4A8 kernel.
struct W4A8MatrixKernel {
    static constexpr int TM = 16, TN = 16, TK = 16, SG = 32;
    static constexpr int SGM = 2, SGN = 2, NSGM = 2, NSGN = 4, NSG = NSGM * NSGN;
    static constexpr int WM = NSGM * SGM * TM;   // 64
    static constexpr int WN = NSGN * SGN * TN;   // 128
    static constexpr int KC = 64, NG = KC / 16;
    static constexpr int LDA = KC + 16, LDB = KC + 16;
    static constexpr int LANES = NSG * SG;       // 256
    static constexpr int A_OFF = 0;
    static constexpr int B_OFF = (WM * LDA + 127) & ~127;
    static constexpr int ST_OFF = (B_OFF + WN * LDB + 127) & ~127;
    static constexpr int LOCAL = ST_OFF + NSG * TM * TN * 4;

    const int8_t* x8;
    const float* sx;
    const uint8_t* codes;
    const uint8_t* s_rel;
    const float* s_channel;
    const float* codebook;
    const float* bias;
    void* out;
    int64_t T, N, K, ldy, tiles_m, tiles_n;
    bool bf16_out;
    sycl::local_accessor<uint8_t, 1> lm;
    sycl::local_accessor<float, 1> cb_slm;

    [[sycl::reqd_work_group_size(LANES), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && (STRATA_NV_ARCH >= 720)
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();
        const int lid = (int) it.get_local_id(0);
        int64_t tm = 0, tn = 0;
        swizzle_tile((int64_t) it.get_group(0), tiles_m, tiles_n, tm, tn);
        const int64_t m0 = tm * WM, n0 = tn * WN;
        const bool mtail = m0 + WM > T, ntail = n0 + WN > N;
        const int ms = (sgid / NSGN) * SGM * TM, ns = (sgid % NSGN) * SGN * TN;

        if (lid < 16) cb_slm[lid] = codebook != nullptr ? codebook[lid] : static_cast<float>(lid) - 8.0f;
        const float* cb = cb_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        const auto ap = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<int8_t*>(base.get() + A_OFF));
        const auto bp = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<int8_t*>(base.get() + B_OFF));
        const auto sti = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(
            reinterpret_cast<int32_t*>(base.get() + ST_OFF)) + static_cast<int>(sgid * TM * TN);
        int8_t* al = ap.get();
        int8_t* bl = bp.get();

        mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, TM, TN> acc[SGM][SGN];
#pragma unroll
        for (int i = 0; i < SGM; ++i)
#pragma unroll
            for (int j = 0; j < SGN; ++j) mx::joint_matrix_fill(sg, acc[i][j], 0);

        const int64_t k_half = K / 2, k_grp = K / 16;
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            sycl::group_barrier(it.get_group());
            for (int v = lid; v < WM * (KC / 16); v += LANES) {
                const int rr = v / (KC / 16), c = (v % (KC / 16)) * 16;
                const int64_t row = m0 + rr;
                u32x4 val = {0u, 0u, 0u, 0u};
                if (!mtail || row < T) val = *reinterpret_cast<const u32x4*>(x8 + row * K + k0 + c);
                *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = val;
            }
            for (int v = lid; v < WN * NG; v += LANES) {
                const int nn = v / NG, g = v % NG;
                const int64_t wr = n0 + nn;
                u32x4 w4 = {0u, 0u, 0u, 0u};
                if (!ntail || wr < N) {
                    const uint8_t* src8 = codes + wr * k_half + (k0 / 2) + static_cast<int64_t>(g) * 8;
                    const uint8_t sb = s_rel[wr * k_grp + (k0 / 16) + g];
                    w4 = decode_group16_i8(src8, sb, cb);
                }
                *reinterpret_cast<u32x4*>(bl + static_cast<ptrdiff_t>(nn) * LDB + static_cast<ptrdiff_t>(g) * 16) = w4;
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int kk = 0; kk < KC; kk += TK) {
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, TM, TK, mx::layout::row_major> am[SGM];
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, TK, TN, mx::layout::col_major> bm[SGN];
#pragma unroll
                for (int i = 0; i < SGM; ++i)
                    mx::joint_matrix_load(sg, am[i], ap + static_cast<int>((ms + i * TM) * LDA + kk), LDA);
#pragma unroll
                for (int j = 0; j < SGN; ++j)
                    mx::joint_matrix_load(sg, bm[j], bp + static_cast<int>((ns + j * TN) * LDB + kk), LDB);
#pragma unroll
                for (int i = 0; i < SGM; ++i)
#pragma unroll
                    for (int j = 0; j < SGN; ++j) mx::joint_matrix_mad(sg, acc[i][j], am[i], bm[j], acc[i][j]);
            }
        }
#pragma unroll
        for (int i = 0; i < SGM; ++i)
#pragma unroll
            for (int j = 0; j < SGN; ++j) {
                mx::joint_matrix_store(sg, acc[i][j], sti, TN, mx::layout::row_major);
                sycl::group_barrier(sg);
                for (int q = lane; q < TM * TN; q += SG) {
                    const int64_t row = m0 + ms + (int64_t) i * TM + q / TN;
                    const int64_t col = n0 + ns + (int64_t) j * TN + q % TN;
                    if (row < T && col < N) {
                        const float bi = bias != nullptr ? bias[col] : 0.0f;
                        const float y = sycl::fma(static_cast<float>(sti[q]), sx[row] * s_channel[col], bi);
                        store_out(out, row * ldy + col, y, bf16_out);
                    }
                }
                sycl::group_barrier(sg);
            }
#elif STRATA_AMD_WMMA
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id(), lo = lane & 15, hi = lane >> 4;
        const int lid = (int) it.get_local_id(0);
        int64_t tm = 0, tn = 0;
        swizzle_tile((int64_t) it.get_group(0), tiles_m, tiles_n, tm, tn);
        const int64_t m0 = tm * WM, n0 = tn * WN;
        const bool mtail = m0 + WM > T, ntail = n0 + WN > N;
        const int ms = (sgid / NSGN) * SGM * TM, ns = (sgid % NSGN) * SGN * TN;

        if (lid < 16) cb_slm[lid] = codebook != nullptr ? codebook[lid] : static_cast<float>(lid) - 8.0f;
        const float* cb = cb_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        int8_t* al = reinterpret_cast<int8_t*>(base.get() + A_OFF);
        int8_t* bl = reinterpret_cast<int8_t*>(base.get() + B_OFF);
        using i8v = xe::wmma::iv8;
        using frag = xe::wmma::s8f;
        constexpr int KOFF = xe::wmma::KOFF;

        i8v acc[SGM][SGN];
        for (int i = 0; i < SGM; ++i)
            for (int j = 0; j < SGN; ++j) acc[i][j] = i8v{0, 0, 0, 0, 0, 0, 0, 0};

        const int64_t k_half = K / 2, k_grp = K / 16;
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            sycl::group_barrier(it.get_group());
            for (int v = lid; v < WM * (KC / 16); v += LANES) {
                const int rr = v / (KC / 16), c = (v % (KC / 16)) * 16;
                const int64_t row = m0 + rr;
                u32x4 val = {0u, 0u, 0u, 0u};
                if (!mtail || row < T) val = *reinterpret_cast<const u32x4*>(x8 + row * K + k0 + c);
                *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = val;
            }
            for (int v = lid; v < WN * NG; v += LANES) {
                const int nn = v / NG, g = v % NG;
                const int64_t wr = n0 + nn;
                u32x4 w4 = {0u, 0u, 0u, 0u};
                if (!ntail || wr < N) {
                    const uint8_t* src8 = codes + wr * k_half + (k0 / 2) + static_cast<int64_t>(g) * 8;
                    const uint8_t sb = s_rel[wr * k_grp + (k0 / 16) + g];
                    w4 = decode_group16_i8(src8, sb, cb);
                }
                *reinterpret_cast<u32x4*>(bl + static_cast<ptrdiff_t>(nn) * LDB + static_cast<ptrdiff_t>(g) * 16) = w4;
            }
            sycl::group_barrier(it.get_group());
            for (int kk = 0; kk < KC; kk += TK) {
                frag am[SGM], bm[SGN];
                for (int i = 0; i < SGM; ++i)
                    am[i] = *reinterpret_cast<const frag*>(al + (ms + i * TM + lo) * LDA + kk + hi * KOFF);
                for (int j = 0; j < SGN; ++j)
                    bm[j] = *reinterpret_cast<const frag*>(bl + (ns + j * TN + lo) * LDB + kk + hi * KOFF);
                for (int i = 0; i < SGM; ++i)
                    for (int j = 0; j < SGN; ++j) acc[i][j] = xe::wmma::mad_s8(am[i], bm[j], acc[i][j]);
            }
        }
        for (int j = 0; j < SGN; ++j) {
            const int64_t col = n0 + ns + (int64_t) j * TN + lo;
            if (col >= N) continue;
            const float sw = s_channel[col];
            const float bi = bias != nullptr ? bias[col] : 0.0f;
            for (int i = 0; i < SGM; ++i)
                for (int el = 0; el < 8; ++el) {
                    const int64_t row = m0 + ms + (int64_t) i * TM + xe::wmma::row_of(hi, el);
                    if (row < T) {
                        const float y = sycl::fma(static_cast<float>(acc[i][j][el]), sx[row] * sw, bi);
                        store_out(out, row * ldy + col, y, bf16_out);
                    }
                }
        }
#else
        (void) it;
#endif
    }
};

// Non-XMX / DP4a fallback fused W4A8 kernel (zero global weight scratch, works on any SYCL GPU).
struct W4A8Dp4aKernel {
    static constexpr int WM = 32, WN = 64, KC = 64, NG = KC / 16;
    static constexpr int LANES = 256;
    static constexpr int RSTEP = LANES / WN;   // 4
    static constexpr int RPT = WM / RSTEP;     // 8
    static constexpr int LDA = KC, LDB = KC;
    static constexpr int A_BYTES = WM * LDA;
    static constexpr int B_BYTES = WN * LDB;
    static constexpr int LOCAL = A_BYTES + B_BYTES;

    const int8_t* x8;
    const float* sx;
    const uint8_t* codes;
    const uint8_t* s_rel;
    const float* s_channel;
    const float* codebook;
    const float* bias;
    void* out;
    int64_t T, N, K, ldy, tiles_m, tiles_n;
    bool bf16_out;
    sycl::local_accessor<uint8_t, 1> lm;
    sycl::local_accessor<float, 1> cb_slm;

    [[sycl::reqd_work_group_size(LANES)]]
    void operator()(sycl::nd_item<1> it) const {
        const int lid = (int) it.get_local_id(0);
        const int n = lid % WN, rbase = lid / WN;
        int64_t tm = 0, tn = 0;
        swizzle_tile((int64_t) it.get_group(0), tiles_m, tiles_n, tm, tn);
        const int64_t m0 = tm * WM, n0 = tn * WN;
        const bool mtail = m0 + WM > T, ntail = n0 + WN > N;

        if (lid < 16) cb_slm[lid] = codebook != nullptr ? codebook[lid] : static_cast<float>(lid) - 8.0f;
        const float* cb = cb_slm.template get_multi_ptr<sycl::access::decorated::no>().get();

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        int8_t* al = reinterpret_cast<int8_t*>(base.get());
        int8_t* bl = reinterpret_cast<int8_t*>(base.get() + A_BYTES);

        int32_t acc[RPT];
        for (int i = 0; i < RPT; ++i) acc[i] = 0;

        const int64_t k_half = K / 2, k_grp = K / 16;
        for (int64_t k0 = 0; k0 < K; k0 += KC) {
            sycl::group_barrier(it.get_group());
            for (int v = lid; v < WM * (KC / 16); v += LANES) {
                const int rr = v / (KC / 16), c = (v % (KC / 16)) * 16;
                const int64_t row = m0 + rr;
                u32x4 val = {0u, 0u, 0u, 0u};
                if (!mtail || row < T) val = *reinterpret_cast<const u32x4*>(x8 + row * K + k0 + c);
                *reinterpret_cast<u32x4*>(al + static_cast<ptrdiff_t>(rr) * LDA + c) = val;
            }
            for (int v = lid; v < WN * NG; v += LANES) {
                const int nn = v / NG, g = v % NG;
                const int64_t wr = n0 + nn;
                u32x4 w4 = {0u, 0u, 0u, 0u};
                if (!ntail || wr < N) {
                    const uint8_t* src8 = codes + wr * k_half + (k0 / 2) + static_cast<int64_t>(g) * 8;
                    const uint8_t sb = s_rel[wr * k_grp + (k0 / 16) + g];
                    w4 = decode_group16_i8(src8, sb, cb);
                }
                *reinterpret_cast<u32x4*>(bl + static_cast<ptrdiff_t>(nn) * LDB + static_cast<ptrdiff_t>(g) * 16) = w4;
            }
            sycl::group_barrier(it.get_group());

            const int* wp = reinterpret_cast<const int*>(bl + static_cast<ptrdiff_t>(n) * LDB);
            int wv[KC / 4];
            for (int j = 0; j < KC / 4; ++j) wv[j] = wp[j];
            for (int i = 0; i < RPT; ++i) {
                const int rr = rbase + i * RSTEP;
                const int* ap = reinterpret_cast<const int*>(al + static_cast<ptrdiff_t>(rr) * LDA);
                int s = acc[i];
                for (int j = 0; j < KC / 4; ++j) s = xe::dp4a(ap[j], wv[j], s);
                acc[i] = s;
            }
        }

        const int64_t col = n0 + n;
        if (col >= N) return;
        const float sw = s_channel[col];
        const float bi = bias != nullptr ? bias[col] : 0.0f;
        for (int i = 0; i < RPT; ++i) {
            const int64_t row = m0 + rbase + static_cast<int64_t>(i) * RSTEP;
            if (row < T) {
                const float y = sycl::fma(static_cast<float>(acc[i]), sx[row] * sw, bi);
                store_out(out, row * ldy + col, y, bf16_out);
            }
        }
    }
};

template<int IS>
bool intel_fits(sycl::queue& q) {
    const sycl::device d = q.get_device();
    using Big = W4A8IntelKernel<IS, IS == 1 ? 128 : 64>;
    if (d.get_info<sycl::info::device::local_mem_size>() < (size_t) Big::LOCAL + 64u ||
        d.get_info<sycl::info::device::max_work_group_size>() < (size_t) Big::LANES)
        return false;
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<Big>()});
        return true;
    } catch (const sycl::exception&) {
        return false;
    }
}

// 0: none, 1: Intel Xe2 XMX (8x16x32), 2: Intel Alchemist XMX (8x8x32), 3: NVIDIA/AMD 16x16x16 matrix engine
int fused_matrix_kind(sycl::queue& q) {
    static core::PerDevice<int> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (kernels::no_xmx()) return 0;
        const sycl::device d = q.get_device();
        const auto combos = kernels::matrix_combinations(d);
        for (int is = 1; is <= 2; ++is) {
            const size_t n = is == 1 ? 16 : 8;
            if (!xe::has_sub_group(d, n)) continue;
            bool rep = false;
            for (const auto& c : combos) {
                const bool m = c.msize == 8 || (c.msize == 0 && c.max_msize >= 8);
                const bool nn = c.nsize == n || (c.nsize == 0 && c.max_nsize >= n);
                const bool k = c.ksize == 32 || (c.ksize == 0 && c.max_ksize >= 32);
                rep = rep || (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
                              c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && m && nn && k);
            }
            if (rep && (is == 1 ? intel_fits<1>(q) : intel_fits<2>(q))) return is;
        }
        const bool wmma = xe::amd_wmma(d);
        bool jm16 = false;
        if (!wmma && xe::has_sub_group(d, 32)) {
            for (const auto& c : combos) {
                const bool m = c.msize == 16 || (c.msize == 0 && c.max_msize >= 16);
                const bool nn = c.nsize == 16 || (c.nsize == 0 && c.max_nsize >= 16);
                const bool k = c.ksize == 16 || (c.ksize == 0 && c.max_ksize >= 16);
                jm16 = jm16 || (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
                                c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && m && nn && k);
            }
        }
        if ((wmma || jm16) && d.get_info<sycl::info::device::local_mem_size>() >= (size_t) W4A8MatrixKernel::LOCAL + 64u &&
            d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) W4A8MatrixKernel::LANES)
            return 3;
        return 0;
    });
}

bool dp4a_usable(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        const sycl::device d = q.get_device();
        return d.get_info<sycl::info::device::local_mem_size>() >= (size_t) W4A8Dp4aKernel::LOCAL + 64u &&
               d.get_info<sycl::info::device::max_work_group_size>() >= (size_t) W4A8Dp4aKernel::LANES;
    });
}

template<int IS, int WM>
void launch_intel(sycl::queue& q, const ComfyW4A8GemmArgs& a, int64_t ldy, void* stream) {
    using K = W4A8IntelKernel<IS, WM>;
    const int64_t tiles_m = (a.T + K::WM - 1) / K::WM;
    const int64_t tiles_n = (a.N + K::WN - 1) / K::WN;
    const auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) K::LOCAL), h);
        sycl::local_accessor<float, 1> cb_slm(sycl::range<1>(16), h);
        K k{a.x8,   a.sx, reinterpret_cast<const uint8_t*>(a.codes), a.s_rel, a.s_channel, a.codebook,
            a.bias, a.out, a.T, a.N, a.K, ldy, tiles_m, tiles_n, a.bf16_out, lm, cb_slm};
        h.parallel_for(sycl::nd_range<1>((size_t) (tiles_m * tiles_n) * (size_t) K::LANES, (size_t) K::LANES), k);
    });
    finish(stream, e, "comfy_w4a8_gemm (intel)");
}

void launch_matrix(sycl::queue& q, const ComfyW4A8GemmArgs& a, int64_t ldy, void* stream) {
    using K = W4A8MatrixKernel;
    const int64_t tiles_m = (a.T + K::WM - 1) / K::WM;
    const int64_t tiles_n = (a.N + K::WN - 1) / K::WN;
    const auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) K::LOCAL), h);
        sycl::local_accessor<float, 1> cb_slm(sycl::range<1>(16), h);
        K k{a.x8,   a.sx, reinterpret_cast<const uint8_t*>(a.codes), a.s_rel, a.s_channel, a.codebook,
            a.bias, a.out, a.T, a.N, a.K, ldy, tiles_m, tiles_n, a.bf16_out, lm, cb_slm};
        h.parallel_for(sycl::nd_range<1>((size_t) (tiles_m * tiles_n) * (size_t) K::LANES, (size_t) K::LANES), k);
    });
    finish(stream, e, "comfy_w4a8_gemm (matrix)");
}

void launch_dp4a(sycl::queue& q, const ComfyW4A8GemmArgs& a, int64_t ldy, void* stream) {
    using K = W4A8Dp4aKernel;
    const int64_t tiles_m = (a.T + K::WM - 1) / K::WM;
    const int64_t tiles_n = (a.N + K::WN - 1) / K::WN;
    const auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) K::LOCAL), h);
        sycl::local_accessor<float, 1> cb_slm(sycl::range<1>(16), h);
        K k{a.x8,   a.sx, reinterpret_cast<const uint8_t*>(a.codes), a.s_rel, a.s_channel, a.codebook,
            a.bias, a.out, a.T, a.N, a.K, ldy, tiles_m, tiles_n, a.bf16_out, lm, cb_slm};
        h.parallel_for(sycl::nd_range<1>((size_t) (tiles_m * tiles_n) * (size_t) K::LANES, (size_t) K::LANES), k);
    });
    finish(stream, e, "comfy_w4a8_gemm (dp4a)");
}

// Per-queue reusable device scratch for the striped w4a8 -> w8a8/f16 pipeline (freed with the queue).
struct W4A8Scratch {
    explicit W4A8Scratch(sycl::queue& q) : q(q) {}
    ~W4A8Scratch() {
        if (p != nullptr) {
            sycl::free(p, q);
            core::graph_epoch_bump();
        }
    }
    sycl::queue q;
    std::mutex mu;
    uint8_t* p = nullptr;
    size_t bytes = 0;
};

uint8_t* queue_scratch(sycl::queue& q, size_t need) {
    W4A8Scratch& s = core::Runtime::of_queue(q).queue_item<W4A8Scratch>(q);
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.bytes < need) {
        q.wait();
        if (s.p != nullptr) {
            sycl::free(s.p, q);
            core::graph_epoch_bump();
        }
        s.p = sycl::malloc_device<uint8_t>(need, q);
        s.bytes = s.p != nullptr ? need : 0;
    }
    return s.p;
}

void scale_i32_stripe(sycl::queue& q, const int32_t* s32, const float* sx, const float* sw, const float* bias,
                      void* out, int64_t T, int64_t sn, int64_t n0, int64_t ldy, bool bf16_out, void* stream) {
    const auto e = kernels::for_rows_cols(q, T, sn, [=](int64_t t, int64_t c) {
        const float bi = bias != nullptr ? bias[n0 + c] : 0.0f;
        const float y = sycl::fma(static_cast<float>(s32[t * sn + c]), sx[t] * sw[n0 + c], bi);
        store_out(out, t * ldy + n0 + c, y, bf16_out);
    });
    finish(stream, e, "comfy_w4a8_gemm (scale_i32)");
}

void add_bias_cast_stripe(sycl::queue& q, const float* f32, const float* bias, void* out, int64_t T, int64_t sn,
                          int64_t n0, int64_t ldy, bool bf16_out, void* stream) {
    const auto e = kernels::for_rows_cols(q, T, sn, [=](int64_t t, int64_t c) {
        const float y = f32[t * sn + c] + (bias != nullptr ? bias[n0 + c] : 0.0f);
        store_out(out, t * ldy + n0 + c, y, bf16_out);
    });
    finish(stream, e, "comfy_w4a8_gemm (bias_cast)");
}

int64_t rows_bucket(int64_t T) {
    int64_t b = 64;
    while (b < 4096 && b < T) b *= 2;
    return b;
}

}  // namespace comfy_quant_detail

void comfy_w4a8_dequant16(const int8_t* codes, const uint8_t* s_rel, const float* s_channel, const float* codebook,
                          int64_t r0, int64_t r1, int64_t N, int64_t K, int64_t group, uint16_t* out16, void* stream) {
    if (r1 <= r0) return;
    (void) N;
    const int64_t rows = r1 - r0;
    if (group <= 0 || K % group != 0 || group % 2 != 0)
        throw std::runtime_error("comfy_w4a8_dequant16: " + std::to_string(K) + " columns in groups of " +
                                 std::to_string(group));
    const int64_t groups = K / group;
    sycl::queue& q = comfy_quant_detail::queue_for(stream);
    if (group == 16 && codebook != nullptr && (reinterpret_cast<uintptr_t>(out16) & 15u) == 0u) {
        const int64_t total = rows * groups;
        constexpr size_t kWg = 256;
        const size_t global = ((size_t) total + kWg - 1) / kWg * kWg;
        const auto* ucodes = reinterpret_cast<const uint8_t*>(codes);
        const auto e = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> cb_slm(sycl::range<1>(16), h);
            h.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) {
                const int lid = (int) it.get_local_id(0);
                if (lid < 16) cb_slm[lid] = codebook[lid];
                sycl::group_barrier(it.get_group());
                const int64_t idx = (int64_t) it.get_global_id(0);
                if (idx >= total) return;
                const int64_t r = idx / groups, g = idx - r * groups;
                const float scale = comfy_quant_detail::e4m3(s_rel[idx]) * s_channel[r];
                const uint8_t* src = ucodes + r * (K / 2) + g * 8;
                uint16_t* dst = out16 + r * K + g * 16;
                uint16_t vals[16];
                for (ptrdiff_t c = 0; c < 8; ++c) {
                    const uint8_t byte = src[c];
                    vals[2 * c] = comfy_quant_detail::f16_from_f32(cb_slm[byte & 0xFu] * scale);
                    vals[2 * c + 1] = comfy_quant_detail::f16_from_f32(cb_slm[byte >> 4] * scale);
                }
                auto* dst4 = reinterpret_cast<comfy_quant_detail::u32x4*>(dst);
                const auto* src4 = reinterpret_cast<const comfy_quant_detail::u32x4*>(vals);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            });
        });
        comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant16");
        return;
    }
    const auto e = kernels::for_rows_cols(q, rows, groups, [=](int64_t r, int64_t g) {
        const float sg = comfy_quant_detail::e4m3(s_rel[r * groups + g]);
        const float sc = s_channel[r];
        const uint8_t* const src = reinterpret_cast<const uint8_t*>(codes) + r * (K / 2) + g * (group / 2);
        uint16_t* const dst = out16 + r * K + g * group;
        for (int64_t c = 0; c < group / 2; ++c) {
            const uint8_t byte = src[c];
            dst[2 * c] = comfy_quant_detail::f16_from_f32(codebook[byte & 0xFu] * sg * sc);
            dst[2 * c + 1] = comfy_quant_detail::f16_from_f32(codebook[byte >> 4] * sg * sc);
        }
    });
    comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant16");
}

namespace {

void comfy_w4a8_dequant_i8_impl(const int8_t* codes, const uint8_t* s_rel, const float* codebook, int64_t r0,
                                int64_t r1, int64_t N, int64_t K, int64_t group, int8_t* out8, bool pack_b256_k64,
                                void* stream) {
    if (r1 <= r0) return;
    (void) N;
    const int64_t rows = r1 - r0;
    if (group <= 0 || K % group != 0 || group % 2 != 0)
        throw std::runtime_error("comfy_w4a8_dequant_i8: " + std::to_string(K) + " columns in groups of " +
                                 std::to_string(group));
    const int64_t groups = K / group;
    sycl::queue& q = comfy_quant_detail::queue_for(stream);
    if (group == 16 && (reinterpret_cast<uintptr_t>(out8) & 15u) == 0u) {
        const int64_t total = rows * groups;
        constexpr size_t kWg = 256;
        const size_t global = ((size_t) total + kWg - 1) / kWg * kWg;
        const auto* ucodes = reinterpret_cast<const uint8_t*>(codes);
        if (pack_b256_k64 && (rows % 256) == 0 && (K % 64) == 0) {
            const int64_t k64 = K / 64;
            const auto e = q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> cb_slm(sycl::range<1>(16), h);
                h.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) {
                    const int lid = (int) it.get_local_id(0);
                    if (lid < 16) cb_slm[lid] = codebook != nullptr ? codebook[lid] : static_cast<float>(lid) - 8.0f;
                    sycl::group_barrier(it.get_group());
                    const int64_t idx = (int64_t) it.get_global_id(0);
                    if (idx >= total) return;
                    const int64_t r = idx / groups, g = idx - r * groups;
                    const uint8_t* src = ucodes + r * (K / 2) + g * 8;
                    const float* cb = cb_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                    const int64_t dst_off =
                        ((r / 256) * k64 + (g / 4)) * int64_t{16384} + (r % 256) * 64 + (g & 3) * 16;
                    *reinterpret_cast<comfy_quant_detail::u32x4*>(out8 + dst_off) =
                        comfy_quant_detail::decode_group16_i8(src, s_rel[idx], cb);
                });
            });
            comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant_i8 (packed)");
            return;
        }
        const auto e = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> cb_slm(sycl::range<1>(16), h);
            h.parallel_for(sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) {
                const int lid = (int) it.get_local_id(0);
                if (lid < 16) cb_slm[lid] = codebook != nullptr ? codebook[lid] : static_cast<float>(lid) - 8.0f;
                sycl::group_barrier(it.get_group());
                const int64_t idx = (int64_t) it.get_global_id(0);
                if (idx >= total) return;
                const int64_t r = idx / groups, g = idx - r * groups;
                const uint8_t* src = ucodes + r * (K / 2) + g * 8;
                const float* cb = cb_slm.template get_multi_ptr<sycl::access::decorated::no>().get();
                *reinterpret_cast<comfy_quant_detail::u32x4*>(out8 + r * K + g * 16) =
                    comfy_quant_detail::decode_group16_i8(src, s_rel[idx], cb);
            });
        });
        comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant_i8");
        return;
    }
    const auto e = kernels::for_rows_cols(q, rows, groups, [=](int64_t r, int64_t g) {
        const float sg = comfy_quant_detail::e4m3(s_rel[r * groups + g]);
        const uint8_t* const src = reinterpret_cast<const uint8_t*>(codes) + r * (K / 2) + g * (group / 2);
        int8_t* const dst = out8 + r * K + g * group;
        for (int64_t c = 0; c < group / 2; ++c) {
            const uint8_t byte = src[c];
            const uint32_t lo = byte & 0xFu;
            const uint32_t hi = byte >> 4;
            const float v0 = (codebook != nullptr ? codebook[lo] : static_cast<float>(lo) - 8.0f) * sg;
            const float v1 = (codebook != nullptr ? codebook[hi] : static_cast<float>(hi) - 8.0f) * sg;
            dst[2 * c] = comfy_quant_detail::quant_i8(v0);
            dst[2 * c + 1] = comfy_quant_detail::quant_i8(v1);
        }
    });
    comfy_quant_detail::finish(stream, e, "comfy_w4a8_dequant_i8");
}

}  // namespace

void comfy_w4a8_dequant_i8(const int8_t* codes, const uint8_t* s_rel, const float* codebook, int64_t r0, int64_t r1,
                           int64_t N, int64_t K, int64_t group, int8_t* out8, void* stream) {
    comfy_w4a8_dequant_i8_impl(codes, s_rel, codebook, r0, r1, N, K, group, out8, false, stream);
}

void comfy_int8_dequant16(const int8_t* w, const float* row_scale, int64_t r0, int64_t r1, int64_t N, int64_t K,
                          uint16_t* out16, void* stream) {
    if (r1 <= r0) return;
    (void) N;
    const int64_t rows = r1 - r0;
    const auto e = kernels::for_rows_cols(comfy_quant_detail::queue_for(stream), rows, K, [=](int64_t r, int64_t c) {
        out16[r * K + c] = comfy_quant_detail::f16_from_f32(static_cast<float>(w[r * K + c]) * row_scale[r]);
    });
    comfy_quant_detail::finish(stream, e, "comfy_int8_dequant16");
}

bool comfy_w4a8_fused_usable(void* stream) {
    return comfy_quant_detail::fused_matrix_kind(comfy_quant_detail::queue_for(stream)) != 0;
}

bool comfy_w4a8_gemm_fused(const ComfyW4A8GemmArgs& a, void* stream) {
    if (a.T <= 0 || a.N <= 0 || a.K <= 0) return true;
    if (a.x8 == nullptr || a.sx == nullptr || a.codes == nullptr || a.s_rel == nullptr || a.s_channel == nullptr ||
        a.out == nullptr)
        return false;
    if (a.group != 16 || a.K % 64 != 0) return false;
    sycl::queue& q = comfy_quant_detail::queue_for(stream);
    const int kind = comfy_quant_detail::fused_matrix_kind(q);
    if (kind == 0) return false;
    const int64_t ldy = a.ldy > 0 ? a.ldy : a.N;
    if (kind == 1) {
        if (a.T <= 64) comfy_quant_detail::launch_intel<1, 64>(q, a, ldy, stream);
        else comfy_quant_detail::launch_intel<1, 128>(q, a, ldy, stream);
        return true;
    }
    if (kind == 2) {
        comfy_quant_detail::launch_intel<2, 64>(q, a, ldy, stream);
        return true;
    }
    comfy_quant_detail::launch_matrix(q, a, ldy, stream);
    return true;
}

void comfy_w4a8_gemm_striped(const ComfyW4A8GemmArgs& a, void* stream) {
    if (a.T <= 0 || a.N <= 0 || a.K <= 0) return;
    const int64_t ldy = a.ldy > 0 ? a.ldy : a.N;
    sycl::queue& q = comfy_quant_detail::queue_for(stream);
    const kernels::I8GemmCaps i8_caps = kernels::i8_gemm_caps(stream);
    const bool w8_ok = a.x8 != nullptr && a.sx != nullptr && (prefill::Gemm::i8_usable(stream) || i8_caps.ok);
    if (w8_ok) {
        // Fill as many N-rows per pass as the caller's scratch allows (single-buffer: dequant and GEMM serialize
        // on the same in-order stream), avoiding small-N wave tail waste when larger scratch is provided.
        const int64_t align_n = (a.bf16_out && i8_caps.b_tile_n > 64) ? i8_caps.b_tile_n : 64;
        int64_t stripe = std::min<int64_t>(a.N, 4096);
        if (a.scratch != nullptr && a.bf16_out && a.scratch_bytes >= (size_t) a.K) {
            const int64_t fit = static_cast<int64_t>(a.scratch_bytes / static_cast<size_t>(a.K));
            if (fit > stripe) stripe = std::min<int64_t>(a.N, fit);
        }
        if (stripe < a.N) stripe = (stripe / align_n) * align_n;
        if (stripe <= 0) stripe = a.N;
        const size_t w_buf_bytes = (size_t) stripe * (size_t) a.K;
        const size_t aligned_w = (w_buf_bytes + 255u) & ~size_t(255u);
        const size_t s32_bytes = (size_t) a.T * (size_t) stripe * sizeof(int32_t);
        const size_t need = aligned_w + (a.bf16_out ? 0 : s32_bytes);
        uint8_t* base = nullptr;
        bool s32_in_base = false;
        if (a.scratch != nullptr && a.scratch_bytes >= need) {
            base = static_cast<uint8_t*>(a.scratch);
            s32_in_base = a.scratch_bytes >= aligned_w + s32_bytes;
        } else {
            // Also include s32 scratch when bf16_out=true in case w8a8 falls back to int32 sums.
            base = comfy_quant_detail::queue_scratch(q, aligned_w + s32_bytes);
            s32_in_base = true;
        }
        if (base == nullptr) throw std::runtime_error("comfy_w4a8_gemm_striped: no GPU scratch memory");
        auto* w8 = reinterpret_cast<int8_t*>(base);
        int32_t* s32 = s32_in_base ? reinterpret_cast<int32_t*>(base + aligned_w) : nullptr;
        bool x_prep = false;
        const int8_t* xp =
            a.bf16_out ? kernels::i8_gemm_prepare_x_scratch(a.x8, a.T, a.K, a.reuse_x, x_prep, stream) : a.x8;
        const int64_t k_half = a.K / 2, k_grp = a.K / a.group;
        for (int64_t n0 = 0; n0 < a.N; n0 += stripe) {
            const int64_t sn = std::min<int64_t>(stripe, a.N - n0);
            const bool pack_w = a.bf16_out && a.group == 16 && (reinterpret_cast<uintptr_t>(w8) & 15u) == 0u &&
                                i8_caps.b_tile_n == 256 && i8_caps.b_tile_k == 64 &&
                                kernels::i8_gemm_can_pack_w(sn, a.K, stream) &&
                                kernels::i8_gemm_takes(a.T, sn, a.K, ldy, stream);
            comfy_w4a8_dequant_i8_impl(a.codes + n0 * k_half, a.s_rel + n0 * k_grp, a.codebook, 0, sn, sn, a.K, a.group,
                                       w8, pack_w, stream);
            if (a.bf16_out) {
                auto* dst16 = static_cast<uint16_t*>(a.out) + n0;
                if (kernels::i8_gemm_bf16_ex(xp, a.sx, w8, a.s_channel + n0, a.bias != nullptr ? a.bias + n0 : nullptr,
                                             dst16, a.T, sn, a.K, ldy, x_prep, pack_w, stream))
                    continue;
                // Fused kernel declined: if `w8` was written in packed B layout, re-decode row-major before Gemm::i8.
                if (pack_w) {
                    comfy_w4a8_dequant_i8_impl(a.codes + n0 * k_half, a.s_rel + n0 * k_grp, a.codebook, 0, sn, sn, a.K,
                                               a.group, w8, false, stream);
                }
                if (s32 == nullptr) {
                    s32 = reinterpret_cast<int32_t*>(comfy_quant_detail::queue_scratch(q, s32_bytes));
                    if (s32 == nullptr) throw std::runtime_error("comfy_w4a8_gemm_striped: no GPU s32 scratch");
                }
                prefill::Gemm::i8(a.x8, w8, s32, a.T, sn, a.K, sn, stream);
                comfy_quant_detail::scale_i32_stripe(q, s32, a.sx, a.s_channel, a.bias, a.out, a.T, sn, n0, ldy, true,
                                                     stream);
            } else {
                prefill::Gemm::i8(a.x8, w8, s32, a.T, sn, a.K, sn, stream);
                comfy_quant_detail::scale_i32_stripe(q, s32, a.sx, a.s_channel, a.bias, a.out, a.T, sn, n0, ldy, false,
                                                     stream);
            }
        }
        return;
    }
    if (a.x16 != nullptr && a.gemm != nullptr) {
        // Non-W8A8 FP16 fallback via striped comfy_w4a8_dequant16 + Gemm::f16.
        const int64_t stripe = std::min<int64_t>(a.N, 2048);
        const size_t w16_bytes = ((size_t) stripe * (size_t) a.K * 2u + 255u) & ~size_t(255u);
        const size_t f32_bytes = (size_t) a.T * (size_t) stripe * sizeof(float);
        uint8_t* base = comfy_quant_detail::queue_scratch(q, w16_bytes + f32_bytes);
        if (base == nullptr) throw std::runtime_error("comfy_w4a8_gemm_striped (f16): no GPU scratch memory");
        auto* w16 = reinterpret_cast<uint16_t*>(base);
        auto* tmp = reinterpret_cast<float*>(base + w16_bytes);
        const int64_t k_half = a.K / 2, k_grp = a.K / a.group;
        for (int64_t n0 = 0; n0 < a.N; n0 += stripe) {
            const int64_t sn = std::min<int64_t>(stripe, a.N - n0);
            comfy_w4a8_dequant16(a.codes + n0 * k_half, a.s_rel + n0 * k_grp, a.s_channel + n0, a.codebook, 0, sn, sn,
                                 a.K, a.group, w16, stream);
            if (!a.bf16_out && a.bias == nullptr) {
                a.gemm->f16(a.x16, w16, static_cast<float*>(a.out) + n0, a.T, sn, a.K, ldy);
            } else {
                a.gemm->f16(a.x16, w16, tmp, a.T, sn, a.K, sn);
                comfy_quant_detail::add_bias_cast_stripe(q, tmp, a.bias, a.out, a.T, sn, n0, ldy, a.bf16_out, stream);
            }
        }
        return;
    }
    if (a.x8 != nullptr && a.sx != nullptr && a.group == 16 && a.K % 64 == 0 && comfy_quant_detail::dp4a_usable(q)) {
        comfy_quant_detail::launch_dp4a(q, a, ldy, stream);
        return;
    }
    throw std::runtime_error("comfy_w4a8_gemm: no usable W4A8 execution path for this device and arguments");
}

void comfy_w4a8_gemm(const ComfyW4A8GemmArgs& a, void* stream) {
    if (a.T <= 0 || a.N <= 0 || a.K <= 0) return;
    sycl::queue& q = comfy_quant_detail::queue_for(stream);
    const bool fused_ok = a.x8 != nullptr && a.sx != nullptr && a.group == 16 && a.K % 64 == 0 &&
                          comfy_quant_detail::fused_matrix_kind(q) != 0;
    const bool w8_ok = a.x8 != nullptr && a.sx != nullptr &&
                       (prefill::Gemm::i8_usable(stream) || kernels::i8_gemm_ok(stream));
    if (fused_ok && w8_ok) {
        namespace sx = sycl::ext::oneapi::experimental;
        using Key = std::tuple<int64_t, int64_t, int64_t, bool>;
        static core::TimedCache<sycl::device, Key, bool> choices;
        const sycl::device dev = q.get_device();
        const Key key{comfy_quant_detail::rows_bucket(a.T), a.N, a.K, a.bf16_out};
        const auto cached = choices.get(dev, key);
        if (cached) {
            if (*cached) comfy_w4a8_gemm_fused(a, stream);
            else comfy_w4a8_gemm_striped(a, stream);
            return;
        }
        if (q.ext_oneapi_get_state() == sx::queue_state::recording || core::timing_depth > 0) {
            comfy_w4a8_gemm_fused(a, stream);
            return;
        }
        const auto measured = core::timed_choice(
            {{[&] { return comfy_w4a8_gemm_fused(a, stream); }},
             {[&] {
                 comfy_w4a8_gemm_striped(a, stream);
                 return true;
             }}},
            [&] { q.wait_and_throw(); });
        const bool pick_fused = choices.put(dev, key, measured.pick == 0);
        if (pick_fused) comfy_w4a8_gemm_fused(a, stream);
        else comfy_w4a8_gemm_striped(a, stream);
        return;
    }
    if (fused_ok) {
        comfy_w4a8_gemm_fused(a, stream);
        return;
    }
    comfy_w4a8_gemm_striped(a, stream);
}

}  // namespace strata::image
