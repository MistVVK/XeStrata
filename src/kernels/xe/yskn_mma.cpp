// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the integer sums to matrix tiles with independent sub-groups.
// src/kernels/xe/yskn_mma.cpp - the decode's .yskn product on the int8 matrix units (yskn_mma.hpp,
// strata/kernels/yskn.hpp), written anew in SYCL from YASAKANI's lnord.cu and a8_prologue.cuh as the DP4a form
// (src/kernels/xe/yskn.cpp) is, on the matrix parts the engine already shares: RDNA3's and RDNA4's int8 WMMA
// (amd_wmma.hpp), Intel's XMX (the VNNI-packed B of iq_mmq's intel_reg_body), and joint_matrix's 16x16x16 int8 tiles
// (NVIDIA's tensor cores, shape from the device's report).  The same integer sums as the DP4a form, the same bits:
// each sub-group runs independently over its 512-groups with ZERO work-group barriers inside the K-loop (only one
// barrier after loading the 8 KiB int8 table and 64 B row factors into SLM):
// - AMD WMMA (8.1 KiB SLM): register-direct decode via two sub-group XOR shuffles, zero B/A/C SLM staging.
// - Intel XMX (12.1 KiB Xe2 / 16.1 KiB Xe-HPG): per-sub-group 32-col VNNI micro-tile, skips rows 8..15 when T <= 8.
// - joint_matrix 16x16x16 (14.1 KiB SLM): per-warp 16x48 padded micro-tiles with aliased C tile (bank-conflict free).
#include "yskn_mma.hpp"

#include "amd_wmma.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "nv_mma.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/trellis.hpp"
#include "strata/kernels/yskn_sum.hpp"
#include "strata/platform/env.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_yskn_mma
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

namespace strata::kernels {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
namespace ys = strata::kernels::yskn;
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));   // one 8-byte access (sycl::uint2 is split on NVPTX)
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));   // one 16-byte access (sycl::uint4 is split on NVPTX)

// AMD's device compile has joint_matrix on CDNA's matrix cores only: RDNA3 and RDNA4 take their int8 WMMA instead
// (STRATA_AMD_WMMA), the other devices joint_matrix (as iq_mmq's guards)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#define YSKN_MMA_JOINT 0
#define YSKN_MMA_WMMA STRATA_AMD_WMMA
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && (STRATA_NV_ARCH < 720)
#define YSKN_MMA_JOINT 0
#define YSKN_MMA_WMMA 0
#else
#define YSKN_MMA_JOINT 1
#define YSKN_MMA_WMMA 0
#endif
// Intel's XMX shapes (the VNNI-packed B): Intel's device compile and the host's, never NVIDIA's or AMD's
#define YSKN_MMA_INTEL (YSKN_MMA_JOINT && !STRATA_DEVICE_NOT_INTEL)

constexpr int kGroup = 512;
constexpr int kStates = 4096;
constexpr int WN = 64;             // output rows a work-group (the device order's rows are a multiple of 64)
constexpr int LANES_32 = 128;      // 4 sub-groups of 32 lanes (AMD WMMA, NVIDIA/joint_matrix 16x16x16)
constexpr int LANES_IS = 64;       // 64 / IN sub-groups of IN lanes (Intel XMX: 4x16 Xe2, 8x8 Xe-HPG)
constexpr int KH = 256;            // K a half: one unit
constexpr int up128(int b) { return (b + 127) / 128 * 128; }

// Shared SLM layout per work-group: int8 codebook (8 KiB), row factors (64 B), optional per-sub-group scratch.
constexpr int LUT_OFF = 0;
constexpr int FAC_OFF = up128(LUT_OFF + kStates * 2);
constexpr int SG_OFF = up128(FAC_OFF + kYsknMmaRows * 4);
constexpr int JM_LD = 48;                                // 48 B row stride (16 B pad avoids 4-way SLM bank conflicts)
constexpr int JM_SG_BYTES = 16 * JM_LD * 2;              // 1,536 B per warp: al (768 B) + bl (768 B), aliased by cp (1024 B)
constexpr int LOCAL_WM = SG_OFF;                         // 8,320 B (register-direct WMMA: zero B/A/C SLM)
constexpr int LOCAL_JM = SG_OFF + 4 * JM_SG_BYTES;       // 14,464 B (4 warps x 1.5 KiB bank-conflict-free micro-SLM)
template<int IN> constexpr int LOCAL_IS = SG_OFF + (WN / IN) * 1024;   // 12,416 B (Xe2) / 16,512 B (Xe-HPG)

template<typename T>
inline auto local_as(sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(
        static_cast<V>(p));
}

using strata::kernels::trellis::state_half_uniform;
using strata::kernels::trellis::state_of;

struct Fields {
    const uint32_t* words;
    const uint16_t* lut8;
    const int8_t* xq;
    const float* alpha;
    int64_t* part;
    int rows, cols, T, nw;
    sycl::local_accessor<uint8_t, 1> lm;
};

// Shared prologue: load the 8 KiB int8 table (16-byte coalesced) and compute the T fixed-point row factors once.
template<int LANES>
inline void load_lut_fac(sycl::nd_item<1> it, const Fields& f,
                         sycl::multi_ptr<uint16_t, sycl::access::address_space::local_space, sycl::access::decorated::no> lut,
                         sycl::multi_ptr<float, sycl::access::address_space::local_space, sycl::access::decorated::no> fac) {
    const int lid = (int) it.get_local_id(0);
    auto* lut_v4 = reinterpret_cast<u32x4*>(lut.get());
    const auto* src_v4 = reinterpret_cast<const u32x4*>(f.lut8);
    for (int i = lid; i < kStates / 8; i += LANES) lut_v4[i] = src_v4[i];
    const int G = f.cols / kGroup;
    if (lid < kYsknMmaRows) {
        float m = 0.f;
        if (lid < f.T)
            for (int g = 0; g < G; ++g) m = sycl::fmax(m, f.alpha[lid * G + g]);
        fac[lid] = ys::fixed_factor(m);
    }
    sycl::group_barrier(it.get_group());
}

// ---------------------------------------------------------------- NVIDIA sm_80+ register-direct m16n8k32 (8.1 KiB SLM)
// Each 32-lane sub-group computes 16 output rows x 8 (or 16 when TWO_NB) activation rows using nv::mma_s8 with zero
// A/B/C SLM staging and zero barriers inside the K-loop.  Because 32 * K bits = K exact uint32 words for every valid K,
// lane (gi, tig) owns quarter `tig` (64 contiguous cols = 32 steps) of rows r0 = r_sg + gi and r1 = r_sg + gi + 8,
// receives its carry word from (gi, tig - 1) via one sub-group shuffle per unit, and pairs A with the exact same
// 64-col quarter of B loaded directly from xq.  Integer sums over the 512-group are bit-exact with DP4a.
template<int K>
inline uint32_t state_quarter(const uint32_t* u, int j) {
    const int start = 20 + K * (j + 1);
    const int wd = start >> 5, sh = start & 31;
    uint32_t v = u[wd] >> sh;
    if (sh > 20) v |= u[wd + 1] << (32 - sh);
    return v & 0xFFFu;
}

template<int K>
inline void load_quarter(const uint32_t* words, int rows, int s, int r, int tig, uint32_t* dst) {
    auto c4 = [&](int c) -> u32x4 {
        return *reinterpret_cast<const u32x4*>(words + (((size_t) s * K + (size_t) c) * rows + r) * 4);
    };
    auto c2 = [&](int c, int half) -> u32x2 {
        return *reinterpret_cast<const u32x2*>(words + (((size_t) s * K + (size_t) c) * rows + r) * 4 + (size_t) half * 2);
    };
    if constexpr (K == 4) {
        const u32x4 v = c4(tig);
        dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
    } else if constexpr (K == 8) {
        const u32x4 v0 = c4(2 * tig);
        const u32x4 v1 = c4(2 * tig + 1);
        dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
        dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
    } else if constexpr (K == 6) {
        // Uniform coalesced 16B + 8B loads across all 32 lanes (zero warp divergence on memory ops).
        const int c_full = (tig >> 1) * 3 + (tig & 1) * 2;
        const int c_half = (tig >> 1) * 3 + 1;
        const u32x4 vf = c4(c_full);
        const u32x2 vh = c2(c_half, tig & 1);
        const bool lo = (tig & 1) == 0;
        dst[0] = lo ? vf[0] : vh[0];
        dst[1] = lo ? vf[1] : vh[1];
        dst[2] = lo ? vf[2] : vf[0];
        dst[3] = lo ? vf[3] : vf[1];
        dst[4] = lo ? vh[0] : vf[2];
        dst[5] = lo ? vh[1] : vf[3];
    } else if constexpr (K == 10) {
        const int c_f0 = (tig >> 1) * 5 + (tig & 1) * 3;
        const int c_half = (tig >> 1) * 5 + 2;
        const u32x4 v0 = c4(c_f0);
        const u32x4 v1 = c4(c_f0 + 1);
        const u32x2 vh = c2(c_half, tig & 1);
        const bool lo = (tig & 1) == 0;
        dst[0] = lo ? v0[0] : vh[0];
        dst[1] = lo ? v0[1] : vh[1];
        dst[2] = lo ? v0[2] : v0[0];
        dst[3] = lo ? v0[3] : v0[1];
        dst[4] = lo ? v1[0] : v0[2];
        dst[5] = lo ? v1[1] : v0[3];
        dst[6] = lo ? v1[2] : v1[0];
        dst[7] = lo ? v1[3] : v1[1];
        dst[8] = lo ? vh[0] : v1[2];
        dst[9] = lo ? vh[1] : v1[3];
    } else {
        const int w0 = tig * K;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int wi = w0 + k;
            dst[k] = words[(((size_t) s * K + (size_t) (wi >> 2)) * rows + r) * 4 + (size_t) (wi & 3)];
        }
    }
}

// Tile16-contiguous lane-order load: reads both r0 (gi) and r1 (gi + 8) for all 32 lanes of a warp in K/2 coalesced
// 512-byte warp transactions (zero 8B half-loads on K=6/10, 100% sequential streaming across s = 0..nblk-1).
template<int K, bool LNO>
inline void load_pair(const uint32_t* words, int rows, int nblk_total, int tile16, int s, int r0, int r1, int lane,
                      int tig, uint32_t* dst0, uint32_t* dst1) {
    if constexpr (LNO && (K % 2 == 0)) {
        constexpr int NU = K / 2;
        const u32x4* sp = reinterpret_cast<const u32x4*>(words) +
                          ((size_t) tile16 * (size_t) nblk_total + (size_t) s) * (size_t) NU * 32 + (size_t) lane;
        uint32_t w[2 * K];
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const u32x4 v = sp[(size_t) u * 32];
            w[4 * u + 0] = v[0];
            w[4 * u + 1] = v[1];
            w[4 * u + 2] = v[2];
            w[4 * u + 3] = v[3];
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
            dst0[k] = w[k];
            dst1[k] = w[K + k];
        }
    } else {
        (void) nblk_total;
        (void) tile16;
        (void) lane;
        load_quarter<K>(words, rows, s, r0, tig, dst0);
        load_quarter<K>(words, rows, s, r1, tig, dst1);
    }
}

struct NvMmaProbe {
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

template<int K, bool TWO_NB, bool LNO = false>
struct KernelNv {
    // 4 warps (128 threads) x 16 rows = 64 output rows/WG: halves 8 KiB LUT loads, doubles xq L1 reuse, and keeps
    // 1-step prefetch so register count stays <= 64 (max warp occupancy across CUs).
    static constexpr int kRows = WN;
    static constexpr int kLanes = LANES_32;
    static constexpr int kLocal = LOCAL_WM;
    static constexpr int NB = TWO_NB ? 2 : 1;
    Fields f;
    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int gi = lane >> 2, tig = lane & 3;
        const int tile16 = tile * 4 + sgid;
        const int r_sg = tile16 * 16;
        const int r0 = r_sg + gi, r1 = r_sg + gi + 8;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        load_lut_fac<kLanes>(it, f, lut, fac);

        const int G = f.cols / kGroup, g0 = (wk * G) / f.nw, g1 = ((wk + 1) * G) / f.nw;
        const int nblk_total = 2 * G;
        const int nblk = 2 * (g1 - g0);
        if (nblk <= 0) return;

        int64_t acc64[NB][4] = {};
        int d[NB][4] = {};
        uint32_t nx0[K], nx1[K];
        load_pair<K, LNO>(f.words, f.rows, nblk_total, tile16, 2 * g0, r0, r1, lane, tig, nx0, nx1);

        const uint32_t src_lane = (uint32_t) ((lane & ~3) | ((tig + 3) & 3));
        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };

        for (int bi = 0; bi < nblk; ++bi) {
            const int g = g0 + (bi >> 1), h = bi & 1;
            uint32_t u0[K + 1], u1[K + 1];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                u0[k + 1] = nx0[k];
                u1[k + 1] = nx1[k];
            }
            if (bi + 1 < nblk) {
                const int sn = 2 * g0 + (bi + 1);
                load_pair<K, LNO>(f.words, f.rows, nblk_total, tile16, sn, r0, r1, lane, tig, nx0, nx1);
            }
            const uint32_t c0 = sycl::select_from_group(sg, u0[K], src_lane);
            const uint32_t c1 = sycl::select_from_group(sg, u1[K], src_lane);
            u0[0] = tig != 0 ? c0 : 0u;
            u1[0] = tig != 0 ? c1 : 0u;

            const size_t kbase = (size_t) g * kGroup + (size_t) h * KH + (size_t) (64 * tig);
            const u32x4* xp[NB];
            u32x4 xb[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const int tok = 8 * nb + gi;
                xp[nb] = tok < f.T ? reinterpret_cast<const u32x4*>(f.xq + (size_t) tok * f.cols + kbase) : nullptr;
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                uint32_t a[4];
                a[0] = pair_w(state_quarter<K>(u0, 4 * m + 0), state_quarter<K>(u0, 4 * m + 1));
                a[2] = pair_w(state_quarter<K>(u0, 4 * m + 2), state_quarter<K>(u0, 4 * m + 3));
                a[1] = pair_w(state_quarter<K>(u1, 4 * m + 0), state_quarter<K>(u1, 4 * m + 1));
                a[3] = pair_w(state_quarter<K>(u1, 4 * m + 2), state_quarter<K>(u1, 4 * m + 3));
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if ((m & 1) == 0) xb[nb] = xp[nb] ? xp[nb][m >> 1] : u32x4{0u, 0u, 0u, 0u};
                    const uint32_t b0 = (m & 1) ? xb[nb][2] : xb[nb][0];
                    const uint32_t b1 = (m & 1) ? xb[nb][3] : xb[nb][1];
                    xe::nv::mma_s8(d[nb], a, b0, b1);
                }
            }
            if (h == 1) {
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int t0 = 8 * nb + 2 * tig, t1 = t0 + 1;
                    if (t0 < f.T) {
                        const int32_t s0 = ys::fixed_scale(f.alpha[t0 * G + g], fac[t0]);
                        acc64[nb][0] += ys::group_term(d[nb][0], s0);
                        acc64[nb][2] += ys::group_term(d[nb][2], s0);
                    }
                    if (t1 < f.T) {
                        const int32_t s1 = ys::fixed_scale(f.alpha[t1 * G + g], fac[t1]);
                        acc64[nb][1] += ys::group_term(d[nb][1], s1);
                        acc64[nb][3] += ys::group_term(d[nb][3], s1);
                    }
                    d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
                }
            }
        }
        // Coalesced epilogue via existing 8.3 KiB SLM (lut/fac are dead): transposes (gi, tig) into contiguous 64-row
        // x T stores (512B full cache-line writes instead of 4-way scattered 64B partial writes).
        sycl::group_barrier(it.get_group());
        auto* s_out = reinterpret_cast<int64_t*>(base.get());
        const int lr0 = sgid * 16 + gi;
        const int lr1 = lr0 + 8;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int t0 = 8 * nb + 2 * tig, t1 = t0 + 1;
            if (t0 < f.T) {
                s_out[(size_t) t0 * WN + lr0] = acc64[nb][0];
                s_out[(size_t) t0 * WN + lr1] = acc64[nb][2];
            }
            if (t1 < f.T) {
                s_out[(size_t) t1 * WN + lr0] = acc64[nb][1];
                s_out[(size_t) t1 * WN + lr1] = acc64[nb][3];
            }
        }
        sycl::group_barrier(it.get_group());
        const int lid = (int) it.get_local_id(0);
        const int half = lid >> 6, lr = lid & 63;
        const int row_out = tile * WN + lr;
        for (int t = half; t < f.T; t += 2) {
            f.part[((size_t) wk * f.T + t) * f.rows + row_out] = s_out[(size_t) t * WN + lr];
        }
#else
        (void) it;
#endif
    }
};

template<int K> using KernelNv8 = KernelNv<K, false, false>;
template<int K> using KernelNv16 = KernelNv<K, true, false>;
template<int K> using KernelNv8Lno = KernelNv<K, false, true>;
template<int K> using KernelNv16Lno = KernelNv<K, true, true>;

// Direct compressed .yskn INT8 tensor-core GEMM for prompt batches (T > 16): decodes each 16x32 weight micro-tile once
// per NB*8 tokens (64 or 128), accumulates int32 group dots directly into FP32 with alpha[t, g] and tau[r] (zero
// split-K partial buffer), and orders the grid row-tile-outer / token-block-inner for L2 weight reuse across large T.
struct GemmFields {
    const uint32_t* words;
    const uint16_t* lut8;
    const float* tau;
    const int8_t* xq;
    const float* alpha;
    float* y;
    const int32_t* perm_out;
    int rows, rows_used, cols, T;
    int64_t ldy;
    int n_tb;
    bool direct_out;
    sycl::local_accessor<uint8_t, 1> lm;
};

template<int K, int NB, bool LNO = false>
struct KernelNvGemm {
    static constexpr int kLanes = LANES_32;
    static constexpr int BM = NB * 8;
    static constexpr int kXqOff = up128(kStates * 2);
    static constexpr int kXqStage = BM * KH;
    static constexpr int kLocal = kXqOff + 2 * kXqStage;   // 8 KiB LUT + 2x BM*256B double-buffered XOR-swizzled xq (24 KiB for BM=32)
    GemmFields f;
    [[sycl::reqd_work_group_size(LANES_32), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.n_tb, tb = gid % f.n_tb;
        const int gi = lane >> 2, tig = lane & 3;
        const int tile16 = tile * 4 + sgid;
        const int r_sg = tile16 * 16;
        const int r0 = r_sg + gi, r1 = r_sg + gi + 8;
        const int t_base = tb * BM;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base);
        int8_t* const s_xq_base = reinterpret_cast<int8_t*>(base.get() + kXqOff);
        {
            auto* lut_v4 = reinterpret_cast<u32x4*>(lut.get());
            const auto* src_v4 = reinterpret_cast<const u32x4*>(f.lut8);
            for (int i = lid; i < kStates / 8; i += LANES_32) lut_v4[i] = src_v4[i];
        }

        constexpr int kXqChunks = BM * (KH / 16);
        auto issue_xq = [&](int bi, int stage) {
            const size_t k_unit = (size_t) (bi >> 1) * kGroup + (size_t) (bi & 1) * KH;
            int8_t* const dst = s_xq_base + (size_t) stage * kXqStage;
#pragma unroll
            for (int c = lid; c < kXqChunks; c += LANES_32) {
                const int r_loc = c >> 4;
                const int c16 = c & 15;
                const int swz = c16 ^ (r_loc & 7);
                const int tok = t_base + r_loc;
                const bool ok = tok < f.T;
                const void* src = ok ? static_cast<const void*>(f.xq + (size_t) tok * f.cols + k_unit + (size_t) c16 * 16)
                                     : static_cast<const void*>(f.xq);
                xe::nv::cp_async_cg(dst + (size_t) r_loc * KH + (size_t) swz * 16, src, ok);
            }
            xe::nv::cp_async_commit();
        };

        const int G = f.cols / kGroup;
        const int nblk = 2 * G;
        issue_xq(0, 0);
        float acc[NB][4] = {};
        int d[NB][4] = {};
        uint32_t nx0[K], nx1[K];
        load_pair<K, LNO>(f.words, f.rows, nblk, tile16, 0, r0, r1, lane, tig, nx0, nx1);

        const uint32_t src_lane = (uint32_t) ((lane & ~3) | ((tig + 3) & 3));
        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };

        xe::nv::cp_async_wait<0>();
        sycl::group_barrier(grp);

        for (int bi = 0; bi < nblk; ++bi) {
            const int g = bi >> 1, h = bi & 1;
            const int stage = bi & 1;
            if (bi + 1 < nblk) issue_xq(bi + 1, stage ^ 1);

            uint32_t u0[K + 1], u1[K + 1];
#pragma unroll
            for (int k = 0; k < K; ++k) {
                u0[k + 1] = nx0[k];
                u1[k + 1] = nx1[k];
            }
            if (bi + 1 < nblk) {
                load_pair<K, LNO>(f.words, f.rows, nblk, tile16, bi + 1, r0, r1, lane, tig, nx0, nx1);
            }
            const uint32_t c0 = sycl::select_from_group(sg, u0[K], src_lane);
            const uint32_t c1 = sycl::select_from_group(sg, u1[K], src_lane);
            u0[0] = tig != 0 ? c0 : 0u;
            u1[0] = tig != 0 ? c1 : 0u;

            const int8_t* const s_xq = s_xq_base + (size_t) stage * kXqStage;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                uint32_t a[4];
                a[0] = pair_w(state_quarter<K>(u0, 4 * m + 0), state_quarter<K>(u0, 4 * m + 1));
                a[2] = pair_w(state_quarter<K>(u0, 4 * m + 2), state_quarter<K>(u0, 4 * m + 3));
                a[1] = pair_w(state_quarter<K>(u1, 4 * m + 0), state_quarter<K>(u1, 4 * m + 1));
                a[3] = pair_w(state_quarter<K>(u1, 4 * m + 2), state_quarter<K>(u1, 4 * m + 3));
                const int c16_base = 4 * tig + (m >> 1);
                const size_t sub8 = (size_t) (m & 1) * 8;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int row = 8 * nb + gi;
                    const int swz = c16_base ^ (row & 7);
                    const u32x2 xb = *reinterpret_cast<const u32x2*>(s_xq + (size_t) row * KH + (size_t) swz * 16 + sub8);
                    xe::nv::mma_s8(d[nb], a, xb[0], xb[1]);
                }
            }
            if (h == 1) {
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const int t0 = t_base + 8 * nb + 2 * tig, t1 = t0 + 1;
                    if (t0 < f.T) {
                        const float s0 = f.alpha[(size_t) t0 * G + g];
                        acc[nb][0] = sycl::fma((float) d[nb][0], s0, acc[nb][0]);
                        acc[nb][2] = sycl::fma((float) d[nb][2], s0, acc[nb][2]);
                    }
                    if (t1 < f.T) {
                        const float s1 = f.alpha[(size_t) t1 * G + g];
                        acc[nb][1] = sycl::fma((float) d[nb][1], s1, acc[nb][1]);
                        acc[nb][3] = sycl::fma((float) d[nb][3], s1, acc[nb][3]);
                    }
                    d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
                }
            }
            if (bi + 1 < nblk) {
                xe::nv::cp_async_wait<0>();
                sycl::group_barrier(grp);
            }
        }
        const float tau0 = f.tau[r0], tau1 = f.tau[r1];
        const int out0 = f.direct_out ? (r0 < f.rows_used ? (f.perm_out ? f.perm_out[r0] : r0) : -1) : r0;
        const int out1 = f.direct_out ? (r1 < f.rows_used ? (f.perm_out ? f.perm_out[r1] : r1) : -1) : r1;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            const int t0 = t_base + 8 * nb + 2 * tig, t1 = t0 + 1;
            if (t0 < f.T) {
                if (out0 >= 0) f.y[(size_t) t0 * (size_t) f.ldy + out0] = acc[nb][0] * tau0;
                if (out1 >= 0) f.y[(size_t) t0 * (size_t) f.ldy + out1] = acc[nb][2] * tau1;
            }
            if (t1 < f.T) {
                if (out0 >= 0) f.y[(size_t) t1 * (size_t) f.ldy + out0] = acc[nb][1] * tau0;
                if (out1 >= 0) f.y[(size_t) t1 * (size_t) f.ldy + out1] = acc[nb][3] * tau1;
            }
        }
#else
        (void) it;
#endif
    }
};

template<int K> using KernelNvGemm32 = KernelNvGemm<K, 4, false>;
template<int K> using KernelNvGemm32Lno = KernelNvGemm<K, 4, true>;
template<int K> using KernelNvGemm64Lno = KernelNvGemm<K, 8, true>;

// Pre-decode compressed .yskn weights into m16n8k32-native INT8 tiles (`rows * cols` bytes):
// Layout: w8[((n_tile * n_k32) + k32) * 32 + lane] holds the exact u32x4 A fragment (a0, a1, a2, a3) for lane
// (gi=lane>>2, tig=lane&3) over 16 rows x 32 cols.  One 16B coalesced write/read per lane with zero ldmatrix needed.
struct DequantI8Fields {
    const uint32_t* words;
    const uint16_t* lut8;
    u32x4* w8;
    int rows, cols;
    sycl::local_accessor<uint8_t, 1> lm;
};

template<int K, bool LNO = false>
struct KernelNvDequantI8 {
    static constexpr int kWarps = 4;
    static constexpr int kLanes = kWarps * 32;
    static constexpr int kTileOff = up128(kStates * 2);
    static constexpr int kLocal = kTileOff + kWarps * 16 * 65 * 4;   // 8 KiB LUT + 16.6 KiB padded transpose SLM
    DequantI8Fields f;
    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gi = lane >> 2, tig = lane & 3;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base);
        {
            auto* lut_v4 = reinterpret_cast<u32x4*>(lut.get());
            const auto* src_v4 = reinterpret_cast<const u32x4*>(f.lut8);
            for (int i = lid; i < kStates / 8; i += kLanes) lut_v4[i] = src_v4[i];
        }
        sycl::group_barrier(it.get_group());

        const int n_tiles = f.rows >> 4;
        const int nblk = f.cols >> 8;
        const int wg = (int) it.get_group(0) * kWarps + sgid;
        if (wg >= n_tiles * nblk) return;
        const int tile = wg / nblk;
        const int bi = wg - tile * nblk;
        const int r0 = tile * 16 + gi;
        const int r1 = r0 + 8;

        uint32_t u0[K + 1], u1[K + 1];
        load_pair<K, LNO>(f.words, f.rows, nblk, tile, bi, r0, r1, lane, tig, u0 + 1, u1 + 1);
        const uint32_t src_lane = (uint32_t) ((lane & ~3) | ((tig + 3) & 3));
        const uint32_t c0 = sycl::select_from_group(sg, u0[K], src_lane);
        const uint32_t c1 = sycl::select_from_group(sg, u1[K], src_lane);
        u0[0] = tig != 0 ? c0 : 0u;
        u1[0] = tig != 0 ? c1 : 0u;

        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };
        uint32_t* st = reinterpret_cast<uint32_t*>(base.get() + kTileOff) + (size_t) sgid * 16 * 65;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            st[(size_t) gi * 65 + (size_t) (16 * tig + 2 * m)] =
                pair_w(state_quarter<K>(u0, 4 * m + 0), state_quarter<K>(u0, 4 * m + 1));
            st[(size_t) gi * 65 + (size_t) (16 * tig + 2 * m + 1)] =
                pair_w(state_quarter<K>(u0, 4 * m + 2), state_quarter<K>(u0, 4 * m + 3));
            st[(size_t) (gi + 8) * 65 + (size_t) (16 * tig + 2 * m)] =
                pair_w(state_quarter<K>(u1, 4 * m + 0), state_quarter<K>(u1, 4 * m + 1));
            st[(size_t) (gi + 8) * 65 + (size_t) (16 * tig + 2 * m + 1)] =
                pair_w(state_quarter<K>(u1, 4 * m + 2), state_quarter<K>(u1, 4 * m + 3));
        }
        sycl::group_barrier(sg);

        const size_t n_k32 = (size_t) (f.cols >> 5);
        u32x4* dst = f.w8 + ((size_t) tile * n_k32 + (size_t) bi * 8) * 32 + lane;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            dst[(size_t) m * 32] = u32x4{
                st[(size_t) gi * 65 + (size_t) (8 * m + tig)],
                st[(size_t) (gi + 8) * 65 + (size_t) (8 * m + tig)],
                st[(size_t) gi * 65 + (size_t) (8 * m + 4 + tig)],
                st[(size_t) (gi + 8) * 65 + (size_t) (8 * m + 4 + tig)],
            };
        }
#else
        (void) it;
#endif
    }
};

// High-throughput double-buffered cp.async INT8 tensor-core GEMM (BM=64, BN=128, BK=64, 24 KiB SLM -> 2 WGs/SM).
// Reads pre-decoded m16n8k32 INT8 weight tiles directly into A fragments and XOR-swizzled activation tiles into B.
struct I8GemmFields {
    const u32x4* w8;
    const float* tau;
    const int8_t* xq;
    const float* alpha;
    float* y;
    const int32_t* perm_out;
    int rows, rows_used, cols, T;
    int64_t ldy;
    bool direct_out;
    sycl::local_accessor<uint8_t, 1> lm;
};

struct KernelNvI8Gemm {
    static constexpr int BM = 64;
    static constexpr int BN = 128;
    static constexpr int BK = 64;
    static constexpr int STAGES = 3;
    static constexpr int kLanes = 256;    // 8 warps: 2 M-warps (32 tokens) x 4 N-warps (32 rows)
    static constexpr int SA_BYTES = BM * BK;                         // 4 KiB / stage
    static constexpr int SB_BYTES = (BN / 16) * (BK / 32) * 512;     // 8 KiB / stage
    static constexpr int kLocal = STAGES * (SA_BYTES + SB_BYTES);    // 36 KiB SLM -> 2 WGs/SM, 1 barrier/step
    I8GemmFields f;
    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const auto grp = it.get_group();
        const int tid = (int) it.get_local_id(0);
        const int warp = tid >> 5, lane = tid & 31;
        const int wm = warp >> 2, wn = warp & 3;
        const int gi = lane >> 2, tig = lane & 3;

        const int n_tn = (f.rows + BN - 1) / BN;
        const int n_tm = (f.T + BM - 1) / BM;
        const int gid = (int) it.get_group(0);
        constexpr int kGrpN = 8;
        const int grp_sz = n_tm * kGrpN;
        const int g_idx = gid / grp_sz;
        const int rem = gid - g_idx * grp_sz;
        const int tn0 = g_idx * kGrpN;
        const int gn = sycl::min(kGrpN, n_tn - tn0);
        const int tm = rem / gn;
        const int tn = tn0 + (rem - tm * gn);

        const int t_base = tm * BM;
        const int G = f.cols / kGroup;
        const int n_steps = f.cols >> 6;   // BK = 64; 8 steps per 512-group
        const size_t n_k32 = (size_t) (f.cols >> 5);

        uint8_t* const sA_base = f.lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        u32x4* const sB_base = reinterpret_cast<u32x4*>(sA_base + STAGES * SA_BYTES);

        const int ld_r = tid >> 2;         // 0..63
        const int ld_c16 = tid & 3;        // 0..3
        const int ld_swz = ld_c16 ^ (ld_r & 3);
        const int ld_tok = t_base + ld_r;
        const bool ld_a_ok = ld_tok < f.T;

        const int b_lt0 = tid >> 6;        // 0..3
        const int b_lt1 = b_lt0 + 4;       // 4..7
        const int b_kk = (tid >> 5) & 1;
        const int b_ln = tid & 31;
        const int b_nt0 = tn * 8 + b_lt0;
        const int b_nt1 = tn * 8 + b_lt1;
        const bool b_ok0 = (b_nt0 * 16) < f.rows;
        const bool b_ok1 = (b_nt1 * 16) < f.rows;

        auto load_stage = [&](int step, int stage) {
            uint8_t* const sA = sA_base + (size_t) stage * SA_BYTES;
            u32x4* const sB = sB_base + (size_t) stage * 512;
            const void* src_a =
                ld_a_ok ? static_cast<const void*>(f.xq + (size_t) ld_tok * f.cols + (size_t) step * 64 + ld_c16 * 16)
                        : static_cast<const void*>(f.xq);
            xe::nv::cp_async_cg(sA + (size_t) ld_r * 64 + (size_t) ld_swz * 16, src_a, ld_a_ok);
            const size_t k32 = (size_t) step * 2 + (size_t) b_kk;
            const void* src_b0 =
                b_ok0 ? static_cast<const void*>(f.w8 + ((size_t) b_nt0 * n_k32 + k32) * 32 + b_ln)
                      : static_cast<const void*>(f.w8);
            const void* src_b1 =
                b_ok1 ? static_cast<const void*>(f.w8 + ((size_t) b_nt1 * n_k32 + k32) * 32 + b_ln)
                      : static_cast<const void*>(f.w8);
            xe::nv::cp_async_cg(sB + tid, src_b0, b_ok0);
            xe::nv::cp_async_cg(sB + 256 + tid, src_b1, b_ok1);
        };

        float acc[2][4][4] = {};
        int d[2][4][4] = {};

        load_stage(0, 0);
        xe::nv::cp_async_commit();
        if (n_steps > 1) {
            load_stage(1, 1);
            xe::nv::cp_async_commit();
        }

        int stage = 0;
        int next_stage = 2;
        for (int step = 0; step < n_steps; ++step) {
            if (step + 1 < n_steps) xe::nv::cp_async_wait<1>();
            else xe::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
            if (step + 2 < n_steps) {
                load_stage(step + 2, next_stage);
                xe::nv::cp_async_commit();
            }

            const uint8_t* const sA = sA_base + (size_t) stage * SA_BYTES;
            const u32x4* const sB = sB_base + (size_t) stage * 512;

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const u32x4 w0 = sB[((wn * 2 + 0) * 2 + kk) * 32 + lane];
                const u32x4 w1 = sB[((wn * 2 + 1) * 2 + kk) * 32 + lane];
                const uint32_t a0[4] = {w0[0], w0[1], w0[2], w0[3]};
                const uint32_t a1[4] = {w1[0], w1[1], w1[2], w1[3]};
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int row = wm * 32 + mr * 8 + gi;
                    const int c16_0 = (kk * 2) ^ (row & 3);
                    const int c16_1 = (kk * 2 + 1) ^ (row & 3);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sA + (size_t) row * 64 + (size_t) c16_0 * 16 +
                                                                           (size_t) (4 * tig));
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sA + (size_t) row * 64 + (size_t) c16_1 * 16 +
                                                                           (size_t) (4 * tig));
                    xe::nv::mma_s8(d[0][mr], a0, b0, b1);
                    xe::nv::mma_s8(d[1][mr], a1, b0, b1);
                }
            }

            if ((step & 7) == 7) {
                const int g = step >> 3;
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    const float s0 = t0 < f.T ? f.alpha[(size_t) t0 * G + g] : 0.0f;
                    const float s1 = t1 < f.T ? f.alpha[(size_t) t1 * G + g] : 0.0f;
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        acc[nr][mr][0] = sycl::fma((float) d[nr][mr][0], s0, acc[nr][mr][0]);
                        acc[nr][mr][2] = sycl::fma((float) d[nr][mr][2], s0, acc[nr][mr][2]);
                        acc[nr][mr][1] = sycl::fma((float) d[nr][mr][1], s1, acc[nr][mr][1]);
                        acc[nr][mr][3] = sycl::fma((float) d[nr][mr][3], s1, acc[nr][mr][3]);
                        d[nr][mr][0] = d[nr][mr][1] = d[nr][mr][2] = d[nr][mr][3] = 0;
                    }
                }
            }
            stage = stage == 2 ? 0 : stage + 1;
            next_stage = next_stage == 2 ? 0 : next_stage + 1;
        }

#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const int nt = tn * 8 + wn * 2 + nr;
            const int r0 = nt * 16 + gi;
            const int r1 = r0 + 8;
            if (r0 >= f.rows) continue;
            const float tau0 = f.tau[r0], tau1 = f.tau[r1];
            const int out0 = f.direct_out ? (r0 < f.rows_used ? (f.perm_out ? f.perm_out[r0] : r0) : -1) : r0;
            const int out1 = f.direct_out ? (r1 < f.rows_used ? (f.perm_out ? f.perm_out[r1] : r1) : -1) : r1;
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const int t0 = t_base + wm * 32 + mr * 8 + 2 * tig;
                const int t1 = t0 + 1;
                if (t0 < f.T) {
                    if (out0 >= 0) f.y[(size_t) t0 * (size_t) f.ldy + out0] = acc[nr][mr][0] * tau0;
                    if (out1 >= 0) f.y[(size_t) t0 * (size_t) f.ldy + out1] = acc[nr][mr][2] * tau1;
                }
                if (t1 < f.T) {
                    if (out0 >= 0) f.y[(size_t) t1 * (size_t) f.ldy + out0] = acc[nr][mr][1] * tau0;
                    if (out1 >= 0) f.y[(size_t) t1 * (size_t) f.ldy + out1] = acc[nr][mr][3] * tau1;
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------- AMD RDNA3 / RDNA4 register-direct WMMA (8.1 KiB SLM)
template<int K>
struct KernelWm {
    static constexpr int kRows = WN;
    static constexpr int kLanes = LANES_32;
    static constexpr int kLocal = LOCAL_WM;
    Fields f;
    [[sycl::reqd_work_group_size(LANES_32), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if YSKN_MMA_WMMA
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int lo = lane & 15, hi = lane >> 4;
        const int r = tile * WN + sgid * 16 + lo;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        load_lut_fac<LANES_32>(it, f, lut, fac);

        const int G = f.cols / kGroup, g0 = (wk * G) / f.nw, g1 = ((wk + 1) * G) / f.nw;
        int64_t acc[8] = {};
        using s8f = xe::wmma::s8f;
        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };
        auto mma_step = [&](int kbase, int p, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, xe::wmma::iv8& ci) {
#if defined(__GFX12__)
            const uint32_t s0 = sycl::permute_group_by_xor(sg, hi == 0 ? w2 : w0, 16);
            const uint32_t s1 = sycl::permute_group_by_xor(sg, hi == 0 ? w3 : w1, 16);
            const s8f b0 = hi == 0 ? s8f{(int) w0, (int) w1} : s8f{(int) s0, (int) s1};
            const s8f b1 = hi == 0 ? s8f{(int) s0, (int) s1} : s8f{(int) w2, (int) w3};
            const s8f a0 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 16 * p + hi * 8)
                                    : s8f{0, 0};
            ci = xe::wmma::mad_s8(a0, b0, ci);
            const s8f a1 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 128 + 16 * p + hi * 8)
                                    : s8f{0, 0};
            ci = xe::wmma::mad_s8(a1, b1, ci);
#else
            const uint32_t w0_p = sycl::permute_group_by_xor(sg, w0, 16);
            const uint32_t w1_p = sycl::permute_group_by_xor(sg, w1, 16);
            const uint32_t w2_p = sycl::permute_group_by_xor(sg, w2, 16);
            const uint32_t w3_p = sycl::permute_group_by_xor(sg, w3, 16);
            const s8f b0 = hi == 0 ? s8f{(int) w0, (int) w1, (int) w2, (int) w3}
                                   : s8f{(int) w0_p, (int) w1_p, (int) w2_p, (int) w3_p};
            const s8f b1 = hi != 0 ? s8f{(int) w0, (int) w1, (int) w2, (int) w3}
                                   : s8f{(int) w0_p, (int) w1_p, (int) w2_p, (int) w3_p};
            const s8f a0 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 16 * p)
                                    : s8f{0, 0, 0, 0};
            ci = xe::wmma::mad_s8(a0, b0, ci);
            const s8f a1 = lo < f.T ? *reinterpret_cast<const s8f*>(f.xq + (size_t) lo * f.cols + kbase + 128 + 16 * p)
                                    : s8f{0, 0, 0, 0};
            ci = xe::wmma::mad_s8(a1, b1, ci);
#endif
        };

        for (int g = g0; g < g1; ++g) {
            xe::wmma::iv8 ci{0, 0, 0, 0, 0, 0, 0, 0};
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * g + h, kbase = g * kGroup + h * KH;
                if constexpr (K % 2 == 0) {
                    constexpr int CH = K / 2;
                    uint32_t u[2 * K + 1];
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + (size_t) (hi * CH + c)) * f.rows + r) * 4);
                        u[1 + 4 * c] = v[0];
                        u[1 + 4 * c + 1] = v[1];
                        u[1 + 4 * c + 2] = v[2];
                        u[1 + 4 * c + 3] = v[3];
                    }
                    const uint32_t carry = sycl::permute_group_by_xor(sg, u[2 * K], 16);
                    u[0] = hi != 0 ? carry : 0u;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t w0 = pair_w(state_half_uniform<K>(u, 8 * p + 0), state_half_uniform<K>(u, 8 * p + 1));
                        const uint32_t w1 = pair_w(state_half_uniform<K>(u, 8 * p + 2), state_half_uniform<K>(u, 8 * p + 3));
                        const uint32_t w2 = pair_w(state_half_uniform<K>(u, 8 * p + 4), state_half_uniform<K>(u, 8 * p + 5));
                        const uint32_t w3 = pair_w(state_half_uniform<K>(u, 8 * p + 6), state_half_uniform<K>(u, 8 * p + 7));
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                } else {
                    uint32_t u[4 * K];
#pragma unroll
                    for (int c = 0; c < K; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + c) * f.rows + r) * 4);
                        u[4 * c] = v[0];
                        u[4 * c + 1] = v[1];
                        u[4 * c + 2] = v[2];
                        u[4 * c + 3] = v[3];
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t w0, w1, w2, w3;
                        if (hi == 0) {
                            w0 = pair_w(state_of<K>(u, 8 * p + 0), state_of<K>(u, 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 8 * p + 2), state_of<K>(u, 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 8 * p + 4), state_of<K>(u, 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 8 * p + 6), state_of<K>(u, 8 * p + 7));
                        } else {
                            w0 = pair_w(state_of<K>(u, 64 + 8 * p + 0), state_of<K>(u, 64 + 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 64 + 8 * p + 2), state_of<K>(u, 64 + 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 64 + 8 * p + 4), state_of<K>(u, 64 + 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 64 + 8 * p + 6), state_of<K>(u, 64 + 8 * p + 7));
                        }
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = xe::wmma::row_of(hi, e);
                if (t < f.T) acc[e] += ys::group_term(ci[e], ys::fixed_scale(f.alpha[t * G + g], fac[t]));
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = xe::wmma::row_of(hi, e);
            if (t < f.T) f.part[((size_t) wk * f.T + t) * f.rows + r] = acc[e];
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------- joint_matrix 16x16x16 per-warp micro-SLM (12.1 KiB)
template<int K>
struct KernelJm {
    static constexpr int kRows = WN;
    static constexpr int kLanes = LANES_32;
    static constexpr int kLocal = LOCAL_JM;
    Fields f;
    [[sycl::reqd_work_group_size(LANES_32), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if YSKN_MMA_JOINT
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int lo = lane & 15, hi = lane >> 4;
        const int r_sg = tile * WN + sgid * 16, r = r_sg + lo;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        auto sg_mem = base + SG_OFF + (ptrdiff_t) sgid * JM_SG_BYTES;
        auto al = local_as<int8_t>(sg_mem);                         // 16 x 48 (768 B): two 16x16 tiles, 16 B row pad
        auto bl = local_as<int8_t>(sg_mem + (ptrdiff_t) 16 * JM_LD);  // 16 x 48 (768 B): two 16x16 col-major tiles, 16 B pad
        auto cp = local_as<int32_t>(sg_mem);                        // 16 x 16 (1024 B): aliases al + bl after both halves
        load_lut_fac<LANES_32>(it, f, lut, fac);

        const int G = f.cols / kGroup, g0 = (wk * G) / f.nw, g1 = ((wk + 1) * G) / f.nw;
        int64_t acc[8] = {};
        auto pair_w = [&](uint32_t s0, uint32_t s1) -> uint32_t {
            return (uint32_t) lut[s0] | ((uint32_t) lut[s1] << 16);
        };
        auto mma_step = [&](int kbase, int p, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 16, 16>& ci) {
            *reinterpret_cast<u32x4*>(bl.get() + (size_t) lo * JM_LD + (size_t) hi * 16) = u32x4{w0, w1, w2, w3};
            const u32x4 av = lo < f.T
                ? *reinterpret_cast<const u32x4*>(f.xq + (size_t) lo * f.cols + (size_t) kbase + (size_t) hi * 128 +
                                                  (size_t) 16 * p)
                : u32x4{0u, 0u, 0u, 0u};
            *reinterpret_cast<u32x4*>(al.get() + (size_t) lo * JM_LD + (size_t) hi * 16) = av;
            sycl::group_barrier(sg);
            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 16, 16, mx::layout::row_major> a;
            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 16, 16, mx::layout::col_major> b;
            mx::joint_matrix_load(sg, a, al, JM_LD);
            mx::joint_matrix_load(sg, b, bl, JM_LD);
            mx::joint_matrix_mad(sg, ci, a, b, ci);
            mx::joint_matrix_load(sg, a, al + 16, JM_LD);
            mx::joint_matrix_load(sg, b, bl + 16, JM_LD);
            mx::joint_matrix_mad(sg, ci, a, b, ci);
            sycl::group_barrier(sg);
        };

        for (int g = g0; g < g1; ++g) {
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 16, 16> ci;
            mx::joint_matrix_fill(sg, ci, 0);
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * g + h, kbase = g * kGroup + h * KH;
                if constexpr (K % 2 == 0) {
                    constexpr int CH = K / 2;
                    uint32_t u[2 * K + 1];
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + (size_t) (hi * CH + c)) * f.rows + r) * 4);
                        u[1 + 4 * c] = v[0];
                        u[1 + 4 * c + 1] = v[1];
                        u[1 + 4 * c + 2] = v[2];
                        u[1 + 4 * c + 3] = v[3];
                    }
                    const uint32_t carry = sycl::permute_group_by_xor(sg, u[2 * K], 16);
                    u[0] = hi != 0 ? carry : 0u;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t w0 = pair_w(state_half_uniform<K>(u, 8 * p + 0), state_half_uniform<K>(u, 8 * p + 1));
                        const uint32_t w1 = pair_w(state_half_uniform<K>(u, 8 * p + 2), state_half_uniform<K>(u, 8 * p + 3));
                        const uint32_t w2 = pair_w(state_half_uniform<K>(u, 8 * p + 4), state_half_uniform<K>(u, 8 * p + 5));
                        const uint32_t w3 = pair_w(state_half_uniform<K>(u, 8 * p + 6), state_half_uniform<K>(u, 8 * p + 7));
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                } else {
                    uint32_t u[4 * K];
#pragma unroll
                    for (int c = 0; c < K; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            f.words + (((size_t) s * K + c) * f.rows + r) * 4);
                        u[4 * c] = v[0];
                        u[4 * c + 1] = v[1];
                        u[4 * c + 2] = v[2];
                        u[4 * c + 3] = v[3];
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint32_t w0, w1, w2, w3;
                        if (hi == 0) {
                            w0 = pair_w(state_of<K>(u, 8 * p + 0), state_of<K>(u, 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 8 * p + 2), state_of<K>(u, 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 8 * p + 4), state_of<K>(u, 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 8 * p + 6), state_of<K>(u, 8 * p + 7));
                        } else {
                            w0 = pair_w(state_of<K>(u, 64 + 8 * p + 0), state_of<K>(u, 64 + 8 * p + 1));
                            w1 = pair_w(state_of<K>(u, 64 + 8 * p + 2), state_of<K>(u, 64 + 8 * p + 3));
                            w2 = pair_w(state_of<K>(u, 64 + 8 * p + 4), state_of<K>(u, 64 + 8 * p + 5));
                            w3 = pair_w(state_of<K>(u, 64 + 8 * p + 6), state_of<K>(u, 64 + 8 * p + 7));
                        }
                        mma_step(kbase, p, w0, w1, w2, w3, ci);
                    }
                }
            }
            mx::joint_matrix_store(sg, ci, cp, 16, mx::layout::row_major);
            sycl::group_barrier(sg);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = lane + i * 32, t = idx >> 4;
                if (t < f.T) acc[i] += ys::group_term(cp[idx], ys::fixed_scale(f.alpha[t * G + g], fac[t]));
            }
            sycl::group_barrier(sg);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32, t = idx >> 4, nn = idx & 15;
            if (t < f.T) f.part[((size_t) wk * f.T + t) * f.rows + r_sg + nn] = acc[i];
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------- Intel XMX per-sub-group VNNI micro-SLM (12.1 KiB)
template<int IN, int K>
struct KernelIs {
    static constexpr int kRows = WN;
    static constexpr int kLanes = LANES_IS;
    static constexpr int kLocal = LOCAL_IS<IN>;
    Fields f;
    void operator()(sycl::nd_item<1> it) const {
#if YSKN_MMA_INTEL
        constexpr int IM = 8, IK = 32;
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = (int) it.get_group(0), tile = gid / f.nw, wk = gid % f.nw;
        const int r = tile * WN + sgid * IN + lane;
        const auto base = f.lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto lut = local_as<uint16_t>(base + LUT_OFF);
        auto fac = local_as<float>(base + FAC_OFF);
        auto sg_mem = base + SG_OFF + (ptrdiff_t) sgid * 1024;
        auto bl = local_as<int8_t>(sg_mem);              // 32 x IN VNNI (512 B Xe2 / 256 B Xe-HPG)
        auto bw = local_as<uint32_t>(sg_mem);
        auto al0 = local_as<int8_t>(sg_mem + 512);       // 8 x 32 activations for rows 0..7 (256 B)
        auto al1 = local_as<int8_t>(sg_mem + 768);       // 8 x 32 activations for rows 8..15 (256 B)
        auto cp = local_as<int32_t>(sg_mem);             // 8 x IN accumulators (512 B Xe2 / 256 B Xe-HPG, aliases bl)
        load_lut_fac<LANES_IS>(it, f, lut, fac);

        const int G = f.cols / kGroup, g0 = (wk * G) / f.nw, g1 = ((wk + 1) * G) / f.nw;
        const bool two_rt = f.T > IM;
        int64_t acc0[IM] = {}, acc1[IM] = {};
        auto load_a = [&](auto dst, int t0, int kbase, int p) {
            constexpr int VECS = (IM * IK) / 16;   // 16 u32x4 vectors (256 B)
#pragma unroll
            for (int v = lane; v < VECS; v += IN) {
                const int rr = v >> 1, cc = (v & 1) * 16, tr = t0 + rr;
                const u32x4 val = tr < f.T
                    ? *reinterpret_cast<const u32x4*>(f.xq + (size_t) tr * f.cols + (size_t) kbase + (size_t) p * IK +
                                                      (size_t) cc)
                    : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(dst.get() + (size_t) rr * IK + (size_t) cc) = val;
            }
        };

        for (int g = g0; g < g1; ++g) {
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, IN> ci0, ci1;
            mx::joint_matrix_fill(sg, ci0, 0);
            if (two_rt) mx::joint_matrix_fill(sg, ci1, 0);
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * g + h, kbase = g * kGroup + h * KH;
                uint32_t u[4 * K];
#pragma unroll
                for (int c = 0; c < K; ++c) {
                    const u32x4 v = *reinterpret_cast<const u32x4*>(
                        f.words + (((size_t) s * K + c) * f.rows + r) * 4);
                    u[4 * c] = v[0];
                    u[4 * c + 1] = v[1];
                    u[4 * c + 2] = v[2];
                    u[4 * c + 3] = v[3];
                }
#pragma unroll
                for (int p = 0; p < 8; ++p) {
#pragma unroll
                    for (int dj = 0; dj < 8; ++dj) {
                        const int j = 8 * p + dj;
                        bw[(size_t) dj * IN + lane] = (uint32_t) lut[state_of<K>(u, 2 * j)] |
                                                      ((uint32_t) lut[state_of<K>(u, 2 * j + 1)] << 16);
                    }
                    load_a(al0, 0, kbase, p);
                    if (two_rt) load_a(al1, IM, kbase, p);
                    sycl::group_barrier(sg);
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> a;
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, IN, mx::layout::ext_intel_packed> b;
                    mx::joint_matrix_load(sg, b, bl, IN * 4);
                    mx::joint_matrix_load(sg, a, al0, IK);
                    mx::joint_matrix_mad(sg, ci0, a, b, ci0);
                    if (two_rt) {
                        mx::joint_matrix_load(sg, a, al1, IK);
                        mx::joint_matrix_mad(sg, ci1, a, b, ci1);
                    }
                    sycl::group_barrier(sg);
                }
            }
            mx::joint_matrix_store(sg, ci0, cp, IN, mx::layout::row_major);
            sycl::group_barrier(sg);
#pragma unroll
            for (int t = 0; t < IM; ++t)
                if (t < f.T) acc0[t] += ys::group_term(cp[(size_t) t * IN + lane], ys::fixed_scale(f.alpha[t * G + g], fac[t]));
            if (two_rt) {
                sycl::group_barrier(sg);
                mx::joint_matrix_store(sg, ci1, cp, IN, mx::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int t = 0; t < IM; ++t)
                    if (IM + t < f.T)
                        acc1[t] += ys::group_term(cp[(size_t) t * IN + lane],
                                                  ys::fixed_scale(f.alpha[(IM + t) * G + g], fac[IM + t]));
            }
            sycl::group_barrier(sg);
        }
#pragma unroll
        for (int t = 0; t < IM; ++t)
            if (t < f.T) f.part[((size_t) wk * f.T + t) * f.rows + r] = acc0[t];
        if (two_rt) {
#pragma unroll
            for (int t = 0; t < IM; ++t)
                if (IM + t < f.T) f.part[((size_t) wk * f.T + (IM + t)) * f.rows + r] = acc1[t];
        }
#else
        (void) it;
#endif
    }
    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(IN)>}; }
};

template<int K> using KernelIs16 = KernelIs<16, K>;
template<int K> using KernelIs8 = KernelIs<8, K>;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

template<class KT>
sycl::event launch(sycl::queue& q, const Fields& f) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) KT::kLocal), h);
        Fields ff = f;
        ff.lm = lm;
        const size_t groups = (size_t) (f.rows / KT::kRows) * f.nw;
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) KT::kLanes, (size_t) KT::kLanes), KT{ff});
    });
}

template<template<int> class KT>
sycl::event dispatch_k(sycl::queue& q, const Fields& f, int bits) {
    switch (bits) {
        case 4: return launch<KT<4>>(q, f);
        case 5: return launch<KT<5>>(q, f);
        case 6: return launch<KT<6>>(q, f);
        case 7: return launch<KT<7>>(q, f);
        case 10: return launch<KT<10>>(q, f);
        default: return launch<KT<8>>(q, f);
    }
}

// the form's kernel builds for this device (its registers, its sub-group size), asked once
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

// the device's int8 matrix combination (sint8 . sint8 into sint32) of m x n x k
bool reported(const std::vector<mx::combination>& combos, size_t m, size_t n, size_t k) {
    for (const auto& c : combos) {
        const bool mm = c.msize == m || (c.msize == 0 && c.max_msize >= m);
        const bool nn = c.nsize == n || (c.nsize == 0 && c.max_nsize >= n);
        const bool kk = c.ksize == k || (c.ksize == 0 && c.max_ksize >= k);
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
            c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && mm && nn && kk)
            return true;
    }
    return false;
}

// the choice kept for the device: the form (yskn_mma_shape) and the row boundary the load times
struct Choice {
    int shape = 0;
    int boundary = kYsknMmaRows + 1;   // the smallest window rows taking the matrix form (past the most: never)
    bool timed = false;
};
Choice& choice_of(sycl::queue& q) {
    static core::PerDevice<std::shared_ptr<Choice>> per_device;
    return *per_device.get(q.get_device(), [&q] {
        auto c = std::make_shared<Choice>();
        c->shape = xe::yskn_mma_shape(q);
        return c;
    });
}
int mma_env() {
    static const int v = [] {
        const char* e = strata::env_get("YSKN_MMA");
        return e == nullptr || e[0] == '\0' ? -1 : (int) (std::strtol(e, nullptr, 10) != 0);
    }();
    return v;
}

}  // namespace

namespace xe {

// Probe once per device whether the compiled device image includes the register-direct m16n8k32 path.
bool nv_mma_built(sycl::queue& q) {
    sycl::queue probe(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    int* out = sycl::malloc_device<int>(1, probe);
    if (!out) return false;
    int res = 0;
    try {
        probe.parallel_for(sycl::nd_range<1>(1, 1), NvMmaProbe{out});
        probe.memcpy(&res, out, sizeof(int)).wait();
    } catch (const sycl::exception&) {
        res = 0;
    }
    sycl::free(out, probe);
    return res == 1;
}

int yskn_mma_shape(sycl::queue& q) {
    static core::PerDevice<int> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (no_xmx()) return 0;
        const sycl::device d = q.get_device();
        const size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
        const size_t wgm = d.get_info<sycl::info::device::max_work_group_size>();
        if (xe::amd_wmma(d))
            return lmem >= (size_t) LOCAL_WM && wgm >= (size_t) LANES_32 && builds<KernelWm<6>>(q) ? 3 : 0;
        const auto combos = matrix_combinations(d);
        // Intel's XMX (the fast shapes there), then register-direct m16n8k32 (sm_80+), then joint_matrix 16x16x16
        if (lmem >= (size_t) LOCAL_IS<16> && wgm >= (size_t) LANES_IS && xe::has_sub_group(d, 16) &&
            reported(combos, 8, 16, 32) && builds<KernelIs16<6>>(q))
            return 1;
        if (lmem >= (size_t) LOCAL_IS<8> && wgm >= (size_t) LANES_IS && xe::has_sub_group(d, 8) &&
            reported(combos, 8, 8, 32) && builds<KernelIs8<6>>(q))
            return 2;
        if (lmem >= (size_t) LOCAL_WM && wgm >= (size_t) LANES_32 && xe::has_sub_group(d, 32) &&
            reported(combos, 16, 16, 16) && nv_mma_built(q) && builds<KernelNv8<6>>(q))
            return 4;
        if (lmem >= (size_t) LOCAL_JM && wgm >= (size_t) LANES_32 && xe::has_sub_group(d, 32) &&
            reported(combos, 16, 16, 16) && builds<KernelJm<6>>(q))
            return 3;
        return 0;
    });
}

template<template<int> class KT>
sycl::event dispatch_k_even(sycl::queue& q, const Fields& f, int bits) {
    switch (bits) {
        case 4: return launch<KT<4>>(q, f);
        case 6: return launch<KT<6>>(q, f);
        case 10: return launch<KT<10>>(q, f);
        default: return launch<KT<8>>(q, f);
    }
}

sycl::event yskn_mma_gemv(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part,
                          int shape) {
    const bool bits_ok = (w.bits >= 4 && w.bits <= 8) || w.bits == 10;
    if (!w.words || !w.lut8 || !xq || !alpha || !part || T <= 0 || T > kYsknMmaRows || w.rows <= 0 ||
        w.rows % WN != 0 || w.cols <= 0 || w.cols % kGroup != 0 || w.n_workers <= 0 ||
        w.n_workers > w.cols / kGroup || !bits_ok)
        throw core::DeviceError("yskn_mma_gemv: invalid .yskn matrix");
    Fields f{w.words, w.lut8, xq, alpha, part, w.rows, w.cols, T, w.n_workers, {}};
    switch (shape) {
        case 1: return dispatch_k<KernelIs16>(q, f, w.bits);
        case 2: return dispatch_k<KernelIs8>(q, f, w.bits);
        case 4:
            if (w.lno_packed && (w.bits % 2 == 0))
                return T <= 8 ? dispatch_k_even<KernelNv8Lno>(q, f, w.bits)
                              : dispatch_k_even<KernelNv16Lno>(q, f, w.bits);
            return T <= 8 ? dispatch_k<KernelNv8>(q, f, w.bits) : dispatch_k<KernelNv16>(q, f, w.bits);
        default:
            return xe::amd_wmma(q.get_device()) ? dispatch_k<KernelWm>(q, f, w.bits)
                                                : dispatch_k<KernelJm>(q, f, w.bits);
    }
}

template<class KT>
sycl::event launch_gemm(sycl::queue& q, const GemmFields& f) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) KT::kLocal), h);
        GemmFields ff = f;
        ff.lm = lm;
        const size_t groups = (size_t) (f.rows / WN) * (size_t) f.n_tb;
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) KT::kLanes, (size_t) KT::kLanes), KT{ff});
    });
}

template<template<int> class KT>
sycl::event dispatch_gemm_k(sycl::queue& q, const GemmFields& f, int bits) {
    switch (bits) {
        case 4: return launch_gemm<KT<4>>(q, f);
        case 5: return launch_gemm<KT<5>>(q, f);
        case 6: return launch_gemm<KT<6>>(q, f);
        case 7: return launch_gemm<KT<7>>(q, f);
        case 10: return launch_gemm<KT<10>>(q, f);
        default: return launch_gemm<KT<8>>(q, f);
    }
}

template<template<int> class KT>
sycl::event dispatch_gemm_k_even(sycl::queue& q, const GemmFields& f, int bits) {
    switch (bits) {
        case 4: return launch_gemm<KT<4>>(q, f);
        case 6: return launch_gemm<KT<6>>(q, f);
        case 10: return launch_gemm<KT<10>>(q, f);
        default: return launch_gemm<KT<8>>(q, f);
    }
}

sycl::event yskn_nv_gemm_direct(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T,
                                float* y, int64_t ldy, bool direct_out) {
    const bool bits_ok = (w.bits >= 4 && w.bits <= 8) || w.bits == 10;
    if (!w.words || !w.lut8 || !w.tau || !xq || !alpha || !y || T <= 0 || w.rows <= 0 || w.rows % WN != 0 ||
        w.cols <= 0 || w.cols % kGroup != 0 || !bits_ok)
        throw core::DeviceError("yskn_nv_gemm_direct: invalid .yskn matrix");
    // BM=64 halves weight reads for K>=6 and reduces tile waves for T>64; at K=4, T<=64, BM=32 keeps higher occupancy.
    const bool use64 = w.lno_packed && (w.bits % 2 == 0) && T > 32 && (w.bits >= 6 || T > 64);
    const int bm = use64 ? 64 : 32;
    const int n_tb = (T + bm - 1) / bm;
    GemmFields f{w.words, w.lut8, w.tau, xq, alpha, y, w.perm_out, w.rows, w.rows_used, w.cols, T, ldy, n_tb,
                 direct_out, {}};
    if (use64) return dispatch_gemm_k_even<KernelNvGemm64Lno>(q, f, w.bits);
    if (w.lno_packed && (w.bits % 2 == 0)) return dispatch_gemm_k_even<KernelNvGemm32Lno>(q, f, w.bits);
    return dispatch_gemm_k<KernelNvGemm32>(q, f, w.bits);
}

template<int K, bool LNO = false>
sycl::event launch_dequant_i8(sycl::queue& q, const DequantI8Fields& f) {
    using KT = KernelNvDequantI8<K, LNO>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) KT::kLocal), h);
        DequantI8Fields ff = f;
        ff.lm = lm;
        const size_t n_warps = (size_t) (f.rows / 16) * (size_t) (f.cols / 256);
        const size_t groups = (n_warps + KT::kWarps - 1) / KT::kWarps;
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) KT::kLanes, (size_t) KT::kLanes), KT{ff});
    });
}

sycl::event yskn_nv_dequant_i8(sycl::queue& q, const YsknDev& w, uint8_t* w8) {
    const bool bits_ok = (w.bits >= 4 && w.bits <= 8) || w.bits == 10;
    if (!w.words || !w.lut8 || !w8 || w.rows <= 0 || w.rows % WN != 0 || w.cols <= 0 || w.cols % kGroup != 0 || !bits_ok)
        throw core::DeviceError("yskn_nv_dequant_i8: invalid .yskn matrix");
    DequantI8Fields f{w.words, w.lut8, reinterpret_cast<u32x4*>(w8), w.rows, w.cols, {}};
    if (w.lno_packed && (w.bits % 2 == 0)) {
        switch (w.bits) {
            case 4: return launch_dequant_i8<4, true>(q, f);
            case 6: return launch_dequant_i8<6, true>(q, f);
            case 10: return launch_dequant_i8<10, true>(q, f);
            default: return launch_dequant_i8<8, true>(q, f);
        }
    }
    switch (w.bits) {
        case 4: return launch_dequant_i8<4>(q, f);
        case 5: return launch_dequant_i8<5>(q, f);
        case 6: return launch_dequant_i8<6>(q, f);
        case 7: return launch_dequant_i8<7>(q, f);
        case 10: return launch_dequant_i8<10>(q, f);
        default: return launch_dequant_i8<8>(q, f);
    }
}

sycl::event yskn_nv_i8_gemm(sycl::queue& q, const YsknDev& w, const uint8_t* w8, const int8_t* xq, const float* alpha,
                            int T, float* y, int64_t ldy, bool direct_out) {
    if (!w8 || !w.tau || !xq || !alpha || !y || T <= 0 || w.rows <= 0 || w.rows % WN != 0 || w.cols <= 0 ||
        w.cols % kGroup != 0)
        throw core::DeviceError("yskn_nv_i8_gemm: invalid arguments");
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>((size_t) KernelNvI8Gemm::kLocal), h);
        I8GemmFields f{reinterpret_cast<const u32x4*>(w8), w.tau, xq, alpha, y, w.perm_out, w.rows, w.rows_used,
                       w.cols, T, ldy, direct_out, lm};
        const size_t n_tn = (size_t) ((w.rows + KernelNvI8Gemm::BN - 1) / KernelNvI8Gemm::BN);
        const size_t n_tm = (size_t) ((T + KernelNvI8Gemm::BM - 1) / KernelNvI8Gemm::BM);
        const size_t groups = n_tn * n_tm;
        h.parallel_for(sycl::nd_range<1>(groups * (size_t) KernelNvI8Gemm::kLanes, (size_t) KernelNvI8Gemm::kLanes),
                       KernelNvI8Gemm{f});
    });
}

}  // namespace xe

bool yskn_pack_lno_if_preferred(uint32_t* words, size_t n_words, int rows, int cols, int bits, void* stream) {
    if (!words || rows <= 0 || (rows % 16) != 0 || cols <= 0 || (cols % kGroup) != 0) return false;
    if (bits != 4 && bits != 6 && bits != 8 && bits != 10) return false;
    const size_t nblk = (size_t) (cols / 256);
    if (n_words != (size_t) rows * nblk * (size_t) bits * 4) return false;
    if (mma_env() == 0) return false;
    if (xe::yskn_mma_shape(queue_for(stream)) != 4) return false;
    const size_t ntiles = (size_t) (rows / 16);
    const size_t nu = (size_t) (bits / 2);
    std::vector<uint32_t> lno(n_words);
    for (size_t tile16 = 0; tile16 < ntiles; ++tile16) {
        for (size_t s = 0; s < nblk; ++s) {
            uint32_t* dst_blk = lno.data() + ((tile16 * nblk + s) * nu) * 128;
            for (int lane = 0; lane < 32; ++lane) {
                const int gi = lane >> 2, tig = lane & 3;
                const size_t r0 = tile16 * 16 + (size_t) gi;
                const size_t r1 = r0 + 8;
                uint32_t w[20];
                for (int k = 0; k < bits; ++k) {
                    const int wi = tig * bits + k;
                    const size_t c = (size_t) (wi >> 2), comp = (size_t) (wi & 3);
                    const size_t base = (s * (size_t) bits + c) * (size_t) rows;
                    w[k] = words[(base + r0) * 4 + comp];
                    w[bits + k] = words[(base + r1) * 4 + comp];
                }
                for (size_t u = 0; u < nu; ++u) {
                    uint32_t* o = dst_blk + (u * 32 + (size_t) lane) * 4;
                    o[0] = w[4 * u + 0];
                    o[1] = w[4 * u + 1];
                    o[2] = w[4 * u + 2];
                    o[3] = w[4 * u + 3];
                }
            }
        }
    }
    std::copy(lno.begin(), lno.end(), words);
    return true;
}

bool yskn_mma_usable(void* stream) { return choice_of(queue_for(stream)).shape != 0; }

bool yskn_mma_take(int T, void* stream) {
    Choice& c = choice_of(queue_for(stream));
    if (c.shape == 0) return false;
    const int e = mma_env();
    if (e >= 0) return e == 1;
    return T >= c.boundary;
}

void yskn_mma_proj(const YsknDev& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, void* scratch,
                   void* stream) {
    if (T <= 0 || T > kYsknMmaRows) throw core::DeviceError("yskn_mma_proj: invalid row count");
    const YsknScratch s = yskn_scratch_parts(w, scratch);
    auto& q = queue_for(stream);
    yskn_act(w, x, ldx, T, s.xq, s.alpha, stream);
    const auto e = xe::yskn_mma_gemv(q, w, s.xq, s.alpha, T, s.part, choice_of(q).shape);
    if (!stream) core::Runtime::get().wait(e, "yskn_mma_gemv");
    yskn_finish(w, s.part, s.alpha, T, y, ldy, stream);
}

void yskn_gemv_auto(const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part, void* stream) {
    if (T <= 0 || T > kYsknMmaRows) throw core::DeviceError("yskn_gemv_auto: invalid row count");
    if (yskn_mma_take(T, stream)) {
        auto& q = queue_for(stream);
        const auto e = xe::yskn_mma_gemv(q, w, xq, alpha, T, part, choice_of(q).shape);
        if (!stream) core::Runtime::get().wait(e, "yskn_mma_gemv");
        return;
    }
    if (T <= kYsknMaxRows) {
        yskn_gemv(w, xq, alpha, T, part, stream);
        return;
    }
    throw core::DeviceError("yskn_gemv_auto: T > kYsknMaxRows without matrix form");
}

void yskn_mma_tune(const YsknDev& w, void* scratch, void* stream) {
    auto& q = queue_for(stream);
    Choice& c = choice_of(q);
    if (c.shape == 0 || c.timed) return;
    c.timed = true;
    if (mma_env() >= 0) return;   // forced: no boundary to time
    const YsknScratch s = yskn_scratch_parts(w, scratch);
    const size_t act_bytes = (size_t) kYsknMmaRows * w.cols + (size_t) kYsknMmaRows * (w.cols / kGroup) * 4;
    q.memset(s.xq, 0, act_bytes).wait();   // zero activations: zero sums, real times
    using Clock = std::chrono::steady_clock;
    const auto time = [&](const std::function<void()>& f) {
        f();
        q.wait_and_throw();   // the kernel's build
        const auto t0 = Clock::now();
        for (int i = 0; i < 3; ++i) f();
        q.wait_and_throw();
        return std::chrono::duration<double>(Clock::now() - t0).count() / 3;
    };
    try {
        for (int T : {1, 2, 4, 8, 16}) {
            // the DP4a form: a launch of up to 8 rows (16: two, the sums overwritten - timed, not read)
            const double dp = time([&] {
                if (T <= kYsknMaxRows) yskn_gemv(w, s.xq, s.alpha, T, s.part, stream);
                else {
                    yskn_gemv(w, s.xq, s.alpha, kYsknMaxRows, s.part, stream);
                    yskn_gemv(w, s.xq, s.alpha, T - kYsknMaxRows, s.part, stream);
                }
            });
            const double mm = time([&] { (void) xe::yskn_mma_gemv(q, w, s.xq, s.alpha, T, s.part, c.shape); });
            if (mm > 0 && dp > 0 && mm * 1.05 < dp) {
                c.boundary = T;
                break;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: timing the .yskn decode's forms: %s\n", e.what());
    }
    if (c.boundary <= kYsknMmaRows)
        std::fprintf(stderr, "xestrata plain: the .yskn decode takes the matrix form at %d rows and more (timed; "
                             "XESTRATA_YSKN_MMA=0 keeps DP4a)\n", c.boundary);
    else
        std::fprintf(stderr, "xestrata plain: the .yskn decode stays in DP4a (the matrix form timed no faster; "
                             "XESTRATA_YSKN_MMA=1 forces it)\n");
}

}  // namespace strata::kernels
