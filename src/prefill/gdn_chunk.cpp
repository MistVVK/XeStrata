// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/gdn_chunk.cpp - the prompt path's DeltaNet recurrence as a chunked scan on the matrix engines
// (gdn_chunk.hpp): upstream's scheme for RDNA's WMMA (src/prefill/gdn_wmma12.inc: chunks of 16 tokens, FP16 operands,
// the state kept in the accumulators, a work-group a value head, the output norm inside the scan), written on
// joint_matrix and RDNA's WMMA (attn_parts.hpp) for every GPU that reports FP16 matrix engines.
//
// A chunk of CK tokens of one value head, S0 its state (rows r: the key dimension, columns c: the value dimension) at
// the chunk's start, gamma_t the running sum of the gates in the chunk (log decay), e_t = exp(gamma_t),
// f_t = exp(gamma_L - gamma_t) (the WY form of the gated delta rule):
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P[t][i] = exp(gamma_t - gamma_i) q_t.k_i
//   (i <= t);  X = K S0,  Y_t = beta_t (v_t - e_t X_t),  D = T Y,  O_t = e_t (Q S0)_t + (P D)_t,
//   S = e_L S0 + K^T (f D),  y_t = O_t / sqrt(S)
// - the token-by-token recurrence (kernels.cpp) to rounding.  Past the end of the call gate and beta are 0 and k, q, v
// are 0: those rows of A, Y and so D are 0 and change nothing.
//
// Two kernels a super-block of chunks.  The prep (a work-group a chunk and key head, no matrix engines) works out the
// Gram products in FP32, then for each of the key head's value heads A, T by forward substitution (a work-item a
// column), P, and the tokens' e, f and beta, and writes T as an FP16 hi/lo pair and P in FP16 and the scalars in
// FP32.  The scan (a work-group a value head's 128 columns, or half or a quarter of them: the form) walks the
// super-block's chunks in order, each sub-group holding its TN columns of the state in its accumulators throughout.
// Per chunk the work-group puts k, q, k^T (hi and lo), T (hi and lo), P, v and the scalars in local memory once for
// all its sub-groups (read into registers while the chunk before computes), then each sub-group: its state as FP16
// hi/lo B tiles 16 rows at a time for X (the hi alone for Q S0); Y and f D as FP16 hi/lo B tiles, D as an FP16 B tile;
// O = e Q S0 + P D; S = e_L S + K^T (f D).  Form 0 then normalizes the outputs (one sub-group a token, all 128 columns)
// and writes y16; the others write y and kernels.cpp's norm kernel follows.
//
// The element-wise steps (Y, the row scales, the FP16 tiles) need where each of a lane's accumulator elements sits in
// the tile: a small kernel asks the device once (an accumulator loaded from row * TN + col, its elements written out
// in their order) and the scan reads its lane's row of that table.  The coordinate form of joint_matrix_apply asks
// each element and cost more than the products (flash_attn.cpp); a device whose table is not a permutation of the
// tile does not take the scan.
//
// Numerics: FP32 sums, the state and the running sums FP32 throughout.  The products that only feed the outputs
// (Q S0, O = e QS + P D) take single FP16 operands (q, the state's hi, P, D).  The products that reach the state take
// FP16 hi/lo pairs: X = K S0 with the state split (two products, K single: its error feeds the state through
// Y = beta (v - e X)), and three products each (hi.hi + hi.lo + lo.hi; lo.lo ~ 2^-22 dropped) for D = T Y with T and Y
// split and S = e_L S + K^T (f D) with K and f D split.  Single FP16 everywhere left the state ~ 5e-4 from the FP64
// recurrence, over GDN_CONTRACT.md's 1e-4 floor (CTest on the B70 and the RX 9060 XT); the pairs leave k's own
// rounding in X, of order 1e-5.  Not the bits of kernels.cpp's recurrence kernels.
#include "gdn_chunk.hpp"

#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/act_contract.hpp"
#include "../kernels/xe/attn_parts.hpp"
#include "../kernels/xe/nv_mma.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU prefill_gdn_chunk
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::prefill {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
namespace attn = kernels::xe::attn;
using attn::at;
using sycl::half;

constexpr int S = 128;          // a head's width
constexpr int CK = 16;          // tokens a chunk (generic / RDNA WMMA): T and P are one 16 x 16 tile each
constexpr int CK_TC = 32;       // larger chunk for XMX / NVIDIA Tensor Core paths: halves state reload & WG barriers
constexpr int CK_WY64 = 64;     // WY-promoted chunk for NVIDIA Tensor Core path (folded lower-triangular SLM)
constexpr int KP = S + 8;       // the k and q rows in local memory (halves)
constexpr int KTP = CK + 8;     // k^T's, T's and P's rows (halves)
constexpr int NB_MOST = 256;       // chunks a super-block at CK=16 (4096 tokens), scaled to budget
constexpr int NB_MOST_TC = 128;    // chunks a super-block at CK_TC=32 (4096 tokens), scaled to budget
constexpr int NB_MOST_WY64 = 64;   // chunks a super-block at CK_WY64=64 (4096 tokens), scaled to budget

// Runtime A/B switch for WY W/U parallel prep + folded lower-triangular SLM + CK=64/32 scan on NVIDIA PTX:
// XESTRATA_AB_GDN_WY64 takes precedence; when unset, falls back to XESTRATA_AB_ALL; default 1 (on).
// Setting 0 restores the legacy CK_TC=32 GdnChunkPrepNv / GdnChunkScanNv path bit-identically.
bool gdn_wy64_enabled() {
    static const bool on = [] {
        if (const char* v = strata::env_get("AB_GDN_WY64"); v != nullptr && v[0] != '\0')
            return std::strtol(v, nullptr, 10) != 0;
        if (const char* all = strata::env_get("AB_ALL"); all != nullptr && all[0] != '\0')
            return std::strtol(all, nullptr, 10) != 0;
        return true;
    }();
    return on;
}

[[maybe_unused]] constexpr int tri_blk(int tb_i, int ib_i) noexcept { return (tb_i * (tb_i + 1)) / 2 + ib_i; }
[[maybe_unused]] constexpr int kTriTb[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
[[maybe_unused]] constexpr int kTriIb[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};

template<typename T, typename U>
[[maybe_unused]] inline auto local_as(
    sycl::multi_ptr<U, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}

[[maybe_unused]] inline uint32_t pack_h2(half lo, half hi) {
    return sycl::bit_cast<uint32_t>(sycl::vec<half, 2>(lo, hi));
}

[[maybe_unused]] inline void split_pack_h2(float v0, float v1, uint32_t& hi, uint32_t* lo) {
    const half h0 = half(v0), h1 = half(v1);
    hi = pack_h2(h0, h1);
    if (lo != nullptr) *lo = pack_h2(half(v0 - (float) h0), half(v1 - (float) h1));
}

#if STRATA_NV_MMA
namespace nv = kernels::xe::nv;

// Four 8 x 8 tiles of 16-bit values loaded transposed out of shared memory (for K[CK][KP] -> B col-major of K^T)
inline void ldsm4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// Convert a 16 x 16 FP32 accumulator pair (c[0]: cols 0..7, c[1]: cols 8..15) directly into mma.sync A fragments
// (hi, optional lo) in registers: mma.sync's C (16 x 16) and A (16 x 16) share identical per-lane coordinates.
template<typename F>
inline void acc_to_nv_a(const float (&c)[2][4], uint32_t (&ahi)[4], uint32_t* a_lo, F&& f) {
    split_pack_h2(f(c[0][0], 0, 0), f(c[0][1], 0, 1), ahi[0], a_lo ? &a_lo[0] : nullptr);
    split_pack_h2(f(c[0][2], 0, 2), f(c[0][3], 0, 3), ahi[1], a_lo ? &a_lo[1] : nullptr);
    split_pack_h2(f(c[1][0], 1, 0), f(c[1][1], 1, 1), ahi[2], a_lo ? &a_lo[2] : nullptr);
    split_pack_h2(f(c[1][2], 1, 2), f(c[1][3], 1, 3), ahi[3], a_lo ? &a_lo[3] : nullptr);
}

// A (16 x 16) * B (16 x 16, passed as two 16 x 8 col-major B tiles in b[0..1] and b[2..3]) -> acc[2][4]
inline void nv_mma16(float (&acc)[2][4], const uint32_t (&a)[4], const uint32_t (&b)[4]) {
    nv::mma_f16<false>(acc[0], a, b[0], b[1]);
    nv::mma_f16<false>(acc[1], a, b[2], b[3]);
}
#endif

// a lane's elements of an accumulator tile, in their order, with their index in it (the coordinate table's column)
template<typename G, typename T, mx::use U, size_t M, size_t N, mx::layout L, typename F>
inline void each(G sg, mx::joint_matrix<G, T, U, M, N, L>& c, F&& f) {
    int i = 0;
    mx::joint_matrix_apply(sg, c, [&](T& x) {
        f(x, i);
        ++i;
    });
}
#if STRATA_AMD_WMMA
template<typename F>
inline void each(sycl::sub_group, kernels::xe::wmma::C& c, F&& f) {
    for (int e = 0; e < 8; ++e) {
        float x = c.v[e];
        f(x, e);
        c.v[e] = x;
    }
}
#endif

// GFX12's accumulator holds column lane % 16, rows 8 (lane / 16) + e, as its B operand holds column lane % 16, K rows
// 8 (lane / 16) + e (amd_wmma.hpp): an accumulator becomes a B tile in the lane's own registers.  The scan's RDNA4
// instance takes its state, Y, D and f D to the next products so, not through local memory (upstream's gdn_wmma12
// keeps the state in the accumulators as well); the same values, the same products
#if STRATA_AMD_WMMA && defined(__GFX12__)
#define STRATA_GDN_REG_B 1
template<typename F>
inline void to_b(const kernels::xe::wmma::C& c, kernels::xe::wmma::Br<sycl::half>& hi, kernels::xe::wmma::Br<sycl::half>* lo,
                 F&& f) {   // f(value, element) -> the value to split
    for (int e = 0; e < 8; ++e) {
        const float v = f(c.v[e], e);
        const _Float16 h = (_Float16) v;
        hi.v[e] = h;
        if (lo) lo->v[e] = (_Float16) (v - (float) h);
    }
}
// Wait for this wave's LDS accesses only (DScnt), then the work-group barrier, leaving global loads of the next chunk
// in flight across the barrier (upstream gdn_wmma12.inc's gw12_barrier).
inline void lds_barrier(const sycl::group<1>&) {
    __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __asm__ volatile("" ::: "memory");
}
// 16-byte LDS load of a GFX12 WMMA A fragment (8 contiguous halves per lane, ld and off multiples of 8 halves).
inline void load_a128(sycl::sub_group sg, kernels::xe::wmma::A<half>& f, const sycl::local_accessor<half, 1>& lh,
                      size_t off, size_t ld) {
    const int row = (int) (sg.get_local_linear_id() & 15), hi = (int) (sg.get_local_linear_id() >> 4);
    sycl::vec<half, 8> v;
    v.load(0, at(lh, off + (size_t) row * ld + (size_t) (hi * 8)));
    static_assert(sizeof(v) == sizeof(f.v), "16-byte GFX12 WMMA A fragment");
    f.v = sycl::bit_cast<kernels::xe::wmma::h16>(v);
}
#else
#define STRATA_GDN_REG_B 0
#endif

[[maybe_unused]] inline float sigm(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }   // the device pass only

// The coordinate probe: one sub-group loads an accumulator tile whose element (row, col) is row * TN + col and writes
// each lane's elements in their order as row << 8 | col
template<int P>
struct GdnChunkProbe {
    using Ops = typename attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, SG = Ops::SG, NE = TM * TN / SG;
    uint16_t* out;
    sycl::local_accessor<float, 1> lf;

    auto get(syclex::properties_tag) const { return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>}; }

    void operator()(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!attn::built(P)) {
            return;   // another GPU's instance: never launched on this target
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            for (int e = lane; e < TM * TN; e += SG) lf[e] = (float) e;
            sycl::group_barrier(sg);
            typename Ops::C c;
            Ops::load_acc(sg, c, at(lf, 0), TN);
            each(sg, c, [&](float& x, int i) {
                const int e = (int) x;
                out[lane * NE + i] = (uint16_t) ((e / TN) << 8 | (e % TN));
            });
        }
#else
        (void) it;
#endif
    }
};

// The prep, a work-group of NT work-items a (chunk, key head): the chunk's k and q rows (zeros past the call's end) in
// local memory, the Gram products k_t.k_i and q_t.k_i (i <= t) in FP32, then for each of the key head's VPK value
// heads the gates' running sum, P and A, T = (I + A)^-1 (a work-item a column), written as tp[chunk][value head]
// [T hi, T lo, P][CK][CK] (FP16; T lo = T - T hi, the state update's pair) and sc[chunk][value head][e, f, beta][CK]
// (FP32)
template<int HK, int HV>
struct GdnChunkPrep {
    static constexpr int C = 2 * HK * S + HV * S, VPK = HV / HK, NT = 256;
    static constexpr int KF = S + 1, GP = CK + 1;   // the FP32 rows in local memory
    static constexpr size_t O_K = 0, O_Q = (size_t) CK * KF, O_KK = 2 * (size_t) CK * KF, O_QK = O_KK + (size_t) CK * GP,
                            O_A = O_QK + (size_t) CK * GP, O_G = O_A + (size_t) VPK * CK * GP, O_B = O_G + (size_t) VPK * CK,
                            LOCAL = O_B + (size_t) VPK * CK;   // floats
    static_assert(CK * CK == NT && VPK * CK <= NT, "a work-item a Gram product; a work-item a column of T");
    const float* h;
    const float* gate;
    const float* beta;
    half* tp;
    float* sc;
    int64_t t0;
    int64_t T;
    bool grouped;
    sycl::local_accessor<float, 1> lm;

    void operator()(sycl::nd_item<1> it) const {
        const int ch = (int) it.get_group(0) / HK, qh = (int) it.get_group(0) % HK, tid = (int) it.get_local_id(0);
        const int64_t tb = t0 + (int64_t) ch * CK;
        for (int e = tid; e < CK * S; e += NT) {
            const int t = e / S, r = e % S;
            const int64_t tok = tb + t;
            const bool ok = tok < T;
            const float* ht = h + (ok ? tok : 0) * C + (int64_t) (qh * S + r);
            lm[O_K + (size_t) (t * KF + r)] = ok ? ht[(size_t) HK * S] : 0.0f;
            lm[O_Q + (size_t) (t * KF + r)] = ok ? ht[0] : 0.0f;
        }
        if (tid < VPK) {   // past the end: gate 0, beta 0
            const int vh = grouped ? qh * VPK + tid : qh + tid * HK;
            float gm = 0.0f;
            for (int t = 0; t < CK; ++t) {
                const int64_t tok = tb + t;
                const bool ok = tok < T;
                gm += ok ? gate[tok * HV + vh] : 0.0f;
                lm[O_G + (size_t) (tid * CK + t)] = gm;
                lm[O_B + (size_t) (tid * CK + t)] = ok ? beta[tok * HV + vh] : 0.0f;
            }
        }
        sycl::group_barrier(it.get_group());
        {
            const int t = tid / CK, i = tid % CK;
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f}, b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (i <= t)
                for (int r = 0; r < S; r += 4)
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float ki = lm[O_K + (size_t) (i * KF + r + u)];
                        a[u] = sycl::fma(lm[O_K + (size_t) (t * KF + r + u)], ki, a[u]);
                        b[u] = sycl::fma(lm[O_Q + (size_t) (t * KF + r + u)], ki, b[u]);
                    }
            lm[O_KK + (size_t) (t * GP + i)] = (a[0] + a[1]) + (a[2] + a[3]);
            lm[O_QK + (size_t) (t * GP + i)] = (b[0] + b[1]) + (b[2] + b[3]);
        }
        sycl::group_barrier(it.get_group());
        for (int e = tid; e < VPK * CK * CK; e += NT) {
            const int j = e / (CK * CK), t = (e / CK) % CK, i = e % CK;
            const int vh = grouped ? qh * VPK + j : qh + j * HK;
            const float gt = lm[O_G + (size_t) (j * CK + t)], gi = lm[O_G + (size_t) (j * CK + i)];
            const float egt = i <= t ? sycl::exp(gt - gi) : 0.0f;
            lm[O_A + (size_t) ((j * CK + t) * GP + i)] =
                i < t ? lm[O_B + (size_t) (j * CK + t)] * egt * lm[O_KK + (size_t) (t * GP + i)] : 0.0f;
            half* pv = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK) + size_t{2} * CK * CK;
            pv[t * CK + i] = half(i <= t ? egt * lm[O_QK + (size_t) (t * GP + i)] : 0.0f);
        }
        if (tid < VPK * CK) {
            const int j = tid / CK, t = tid % CK;
            const int vh = grouped ? qh * VPK + j : qh + j * HK;
            const float gt = lm[O_G + (size_t) (j * CK + t)], gl = lm[O_G + (size_t) (j * CK + CK - 1)];
            float* s = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK);
            s[t] = sycl::exp(gt);
            s[CK + t] = sycl::exp(gl - gt);
            s[2 * CK + t] = lm[O_B + (size_t) (j * CK + t)];
        }
        sycl::group_barrier(it.get_group());
        if (tid < VPK * CK) {   // column c of T: T[t][c] = [t == c] - sum_{m < t} A[t][m] T[m][c]
            const int j = tid / CK, c = tid % CK;
            const int vh = grouped ? qh * VPK + j : qh + j * HK;
            half* tv = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
            float tc[CK];
#pragma unroll
            for (int t = 0; t < CK; ++t) {
                float v = t == c ? 1.0f : 0.0f;
#pragma unroll
                for (int m = 0; m < t; ++m) v = sycl::fma(-lm[O_A + (size_t) ((j * CK + t) * GP + m)], tc[m], v);
                tc[t] = v;
                const half hi = half(v);
                tv[t * CK + c] = hi;
                tv[CK * CK + t * CK + c] = half(v - (float) hi);   // the lo of the state update's pair
            }
        }
    }
};

// RDNA4 WMMA prep: one 32-lane sub-group per value head of the key head (NT = 32 * VPK), no work-group barriers and
// no LDS staging of k/q.  k.k uses an FP16 hi/lo pair (hi.hi + hi.lo + lo.hi) to keep the state-feeding T matrix at
// ~22-bit precision (contract (b)); q.k only feeds output P and takes single FP16.
template<int HK, int HV>
struct GdnChunkPrepWmma {
    static constexpr int C = 2 * HK * S + HV * S, VPK = HV / HK, NT = 32 * VPK;
    static constexpr size_t O_A = 0, O_G = (size_t) VPK * CK * CK, O_B = O_G + (size_t) VPK * CK,
                            LOCAL = O_B + (size_t) VPK * CK;   // floats (3.4 KiB for VPK = 3)
    const float* h;
    const float* gate;
    const float* beta;
    half* tp;
    float* sc;
    int64_t t0;
    int64_t T;
    bool grouped;
    sycl::local_accessor<float, 1> lm;

    [[sycl::reqd_work_group_size(NT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_GDN_REG_B
        const int ch = (int) it.get_group(0) / HK, qh = (int) it.get_group(0) % HK;
        const sycl::sub_group sg = it.get_sub_group();
        const int w = (int) sg.get_group_linear_id(), l = (int) sg.get_local_linear_id();
        const int c = l & 15, hi = l >> 4, vh = grouped ? qh * VPK + w : qh + w * HK;
        const int64_t tb = t0 + (int64_t) ch * CK;
        kernels::xe::wmma::C kk, qk;
        kernels::xe::wmma::fill(sg, kk, 0.0f);
        kernels::xe::wmma::fill(sg, qk, 0.0f);
        {
            const bool ok = tb + c < T;
            const float* ht = h + (ok ? tb + c : 0) * C;
#pragma unroll
            for (int j = 0; j < S / 16; ++j) {
                kernels::xe::wmma::A<half> kah, kal, qah;
                kernels::xe::wmma::Bc<half> kbh, kbl;
                const int roff = 16 * j + 8 * hi;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const sycl::float4 k4 = ok ? *reinterpret_cast<const sycl::float4*>(ht + HK * S + qh * S + roff + 4 * i)
                                               : sycl::float4(0.0f);
                    const sycl::float4 q4 = ok ? *reinterpret_cast<const sycl::float4*>(ht + qh * S + roff + 4 * i)
                                               : sycl::float4(0.0f);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const _Float16 kh = (_Float16) k4[e];
                        const _Float16 kl = (_Float16) (k4[e] - (float) kh);
                        kah.v[4 * i + e] = kh;
                        kbh.v[4 * i + e] = kh;
                        kal.v[4 * i + e] = kl;
                        kbl.v[4 * i + e] = kl;
                        qah.v[4 * i + e] = (_Float16) q4[e];
                    }
                }
                kernels::xe::wmma::mad(sg, kk, kah, kbh, kk);
                kernels::xe::wmma::mad(sg, kk, kah, kbl, kk);
                kernels::xe::wmma::mad(sg, kk, kal, kbh, kk);
                kernels::xe::wmma::mad(sg, qk, qah, kbh, qk);
            }
        }
        {
            const bool ok = l < CK && tb + l < T;
            float g = ok ? gate[(tb + l) * HV + vh] : 0.0f;
#pragma unroll
            for (int o = 1; o < CK; o <<= 1) {
                const float u = sycl::shift_group_right(sg, g, (uint32_t) o);
                if (l >= o) g += u;
            }
            const float gl = sycl::select_from_group(sg, g, CK - 1);
            if (l < CK) {
                const float bv = ok ? beta[(tb + l) * HV + vh] : 0.0f;
                lm[O_G + (size_t) (w * CK + l)] = g;
                lm[O_B + (size_t) (w * CK + l)] = bv;
                float* s = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK);
                s[l] = sycl::exp(g);
                s[CK + l] = sycl::exp(gl - g);
                s[2 * CK + l] = bv;
            }
        }
        sycl::group_barrier(sg);
        half* tv = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
        half* pv = tv + size_t{2} * CK * CK;
        const float gc = lm[O_G + (size_t) (w * CK + c)];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 8 * hi + v;
            const float egt = c <= t ? sycl::exp(lm[O_G + (size_t) (w * CK + t)] - gc) : 0.0f;
            lm[O_A + (size_t) ((w * CK + t) * CK + c)] = c < t ? lm[O_B + (size_t) (w * CK + t)] * egt * kk.v[v] : 0.0f;
            pv[t * CK + c] = half(c <= t ? egt * qk.v[v] : 0.0f);
        }
        sycl::group_barrier(sg);
        if (l < CK) {
            float tc[CK];
#pragma unroll
            for (int t = 0; t < CK; ++t) {
                float v = t == c ? 1.0f : 0.0f;
#pragma unroll
                for (int m = 0; m < t; ++m) v = sycl::fma(-lm[O_A + (size_t) ((w * CK + t) * CK + m)], tc[m], v);
                tc[t] = v;
                const half hval = half(v);
                tv[t * CK + c] = hval;
                tv[CK * CK + t * CK + c] = half(v - (float) hval);
            }
        }
#else
        (void) it;
#endif
    }
};

// The scan, form NWI: a work-group of NW sub-groups takes CPW = NW TN of value head vh's columns, sub-group g columns
// c0 = cg CPW + g TN onwards, and walks the super-block's chunks.  NORM (form 0 only): the outputs normalized into y16.
// REG_B (RDNA4 WMMA): accumulator tiles convert to B operands in registers, eliminating per-sub-group LDS (H_SG) and
// the O_SO output buffer (replaced by a 512-byte partial-norm table O_SN) so total LDS stays below 32 KiB (2 WG/CU).
template<int HK, int HV, int P, int NWI, bool NORM, bool REG_B>
struct GdnChunkScan {
    using Ops = typename attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int NW = (S / TN) >> NWI, NT = NW * SG, CPW = NW * TN, NG = S / CPW;
    static constexpr int C = 2 * HK * S + HV * S, NE = TM * TN / SG, MT = CK / TM, RT = S / TM, KT = S / TK;
    static constexpr int SP = TN + 8, KTP_T = REG_B ? CK : KTP, VP = REG_B ? CPW : (CPW + 4), OP = S + 4;
    static constexpr size_t RS = (size_t) HV * S;
    // local memory, halves: k and q [CK][KP], k^T hi and lo [S][KTP], T hi, T lo and P [CK][KTP_T] (the work-group's);
    // then (when !REG_B) a sub-group's two FP16 tiles [CK][SP], aliased across step (a)'s state slices and steps
    // (b)-(g)'s Y/D/fD tiles (non-overlapping lifetimes; cuts per-warp SLM in half so P=2 form 0 fits in 48 KiB)
    static constexpr size_t O_SK = 0, O_SQ = O_SK + (size_t) CK * KP, O_SKT = O_SQ + (size_t) CK * KP,
                            O_SKTL = O_SKT + (size_t) S * KTP, O_ST = O_SKTL + (size_t) S * KTP,
                            O_STL = O_ST + (size_t) CK * KTP_T, O_SP = O_STL + (size_t) CK * KTP_T,
                            H_WG = O_SP + (size_t) CK * KTP_T,
                            H_SG = REG_B ? size_t{0} : (2 * (size_t) CK * SP),
                            H_ALL = H_WG + NW * H_SG;
    // floats: v [CK][VP], e, f, beta [CK]; NORM: partial sum-of-squares [CK][NW] (REG_B), or (!REG_B) outputs [CK][OP]
    // aliased onto O_SV (each sub-group reads its own columns of O_SV in step (b) and writes the same columns of O_SO
    // in step (e), before the work-group barrier prior to the norm loop)
    static constexpr size_t O_SV = 0, O_SE = (size_t) CK * VP, O_SF = O_SE + CK, O_SB = O_SF + CK, O_SO = O_SV,
                            O_SN = O_SB + CK,
                            F_ALL = REG_B ? (O_SN + (NORM ? (size_t) CK * NW : 0)) : (O_SB + CK);
    static constexpr size_t BYTES = H_ALL * sizeof(half) + F_ALL * sizeof(float);
    static_assert(!NORM || REG_B || VP == OP, "O_SO aliases O_SV with identical stride");
    // a work-item's share of a chunk's global reads: k and q (float4 each, k its lo too), v, T hi, T lo and P
    // (four halves each)
    static constexpr int K4 = CK * S / 4, V4 = CK * CPW / 4, TP4 = 3 * CK * CK / 4;
    static constexpr int NK = (K4 + NT - 1) / NT, NV = (V4 + NT - 1) / NT, NTP = (TP4 + NT - 1) / NT;
    // keep the next chunk prefetched in registers only on paths with register headroom (large GRF or register-B
    // tiles) and a small per-lane footprint (<= 44 regs); otherwise stage directly into local memory so the state
    // accumulators do not spill across the chunk loop
    static constexpr bool PREFETCH = (P == 0 || P == 1 || REG_B) && (3 * NK * 2 + NV * 4 + NTP * 2) <= 44;
    static_assert(S % TN == 0 && S % TM == 0 && CK % TM == 0 && CK == TK && TK % TM == 0 && NW >= 1, "the tiles");
    static_assert(!NORM || NWI == 0, "the norm over all columns");

    float* state;
    const float* h;
    const half* tp;
    const float* sc;
    float* y;
    uint16_t* y16;
    const float* z;
    int64_t z_ld_elems;
    const float* gamma;
    float eps;
    bool silu;
    bool grouped;
    const uint16_t* coord;
    int64_t t0;
    int nch;
    int64_t T;
    sycl::local_accessor<half, 1> lh;
    sycl::local_accessor<float, 1> lf;

    // Intel's instances take the large register file: the state's S / TM accumulator tiles stay in registers
    auto get(syclex::properties_tag) const requires(P != 3) {
        if constexpr (P == 0 || P == 1)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    struct Pre {
        sycl::vec<half, 4> q[PREFETCH ? NK : 1];
        sycl::vec<half, 4> k[PREFETCH ? NK : 1];
        sycl::vec<half, 4> klo[PREFETCH ? NK : 1];   // k - k hi (the state update's pair)
        sycl::float4 v[PREFETCH ? NV : 1];
        sycl::vec<half, 4> tpv[PREFETCH ? NTP : 1];
        float s[PREFETCH ? (3 * CK + NT - 1) / NT : 1];   // e, f and beta: a work-item one or more (NT can be under 3 CK)
    };

    // chunk `ch` of the super-block (its first token tb) into registers
    void fetch(Pre& pre, int tid, int vh, int cg, int64_t tb, int ch) const {
        if constexpr (!PREFETCH) {
            (void) pre; (void) tid; (void) vh; (void) cg; (void) tb; (void) ch;
            return;
        } else {
        const int qh = grouped ? vh / (HV / HK) : vh % HK;
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            const int p = tid + n * NT;
            if (p >= K4) break;
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int64_t tok = tb + t;
            sycl::float4 xq(0.0f), xk(0.0f);
            if (tok < T) {
                const float* ht = h + tok * C + (int64_t) (qh * S + r);
                xq = *reinterpret_cast<const sycl::float4*>(ht);
                xk = *reinterpret_cast<const sycl::float4*>(ht + (size_t) HK * S);
            }
            pre.q[n] = xq.template convert<half>();
            pre.k[n] = xk.template convert<half>();
            pre.klo[n] = (xk - pre.k[n].template convert<float>()).template convert<half>();
        }
#pragma unroll
        for (int n = 0; n < NV; ++n) {
            const int p = tid + n * NT;
            if (p >= V4) break;
            const int t = p / (CPW / 4), c = (p % (CPW / 4)) * 4;
            const int64_t tok = tb + t;
            sycl::float4 x(0.0f);
            if (tok < T)
                x = *reinterpret_cast<const sycl::float4*>(h + tok * C +
                                                            (int64_t) (2 * HK * S + vh * S + cg * CPW + c));
            pre.v[n] = x;
        }
        const half* tpc = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
#pragma unroll
        for (int n = 0; n < NTP; ++n) {
            const int p = tid + n * NT;
            if (p >= TP4) break;
            pre.tpv[n] = *reinterpret_cast<const sycl::vec<half, 4>*>(tpc + (size_t) p * 4);
        }
        for (int p = tid; p < 3 * CK; p += NT)
            pre.s[p / NT] = sc[((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK) + (size_t) p];
        }
    }

    // the registers into local memory
    void stage(const Pre& pre, int tid) const {
        if constexpr (!PREFETCH) {
            (void) pre; (void) tid;
            return;
        } else {
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            const int p = tid + n * NT;
            if (p >= K4) break;
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            pre.q[n].store(0, at(lh, O_SQ + (size_t) (t * KP + r)));
            pre.k[n].store(0, at(lh, O_SK + (size_t) (t * KP + r)));
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                lh[O_SKT + (size_t) ((r + e) * KTP + t)] = pre.k[n][e];
                lh[O_SKTL + (size_t) ((r + e) * KTP + t)] = pre.klo[n][e];
            }
        }
#pragma unroll
        for (int n = 0; n < NV; ++n) {
            const int p = tid + n * NT;
            if (p >= V4) break;
            const int t = p / (CPW / 4), c = (p % (CPW / 4)) * 4;
            pre.v[n].store(0, at(lf, O_SV + (size_t) (t * VP + c)));
        }
#pragma unroll
        for (int n = 0; n < NTP; ++n) {
            const int p = tid + n * NT;
            if (p >= TP4) break;
            const int m = p / (CK * CK / 4), w = p % (CK * CK / 4), t = w / (CK / 4), i = (w % (CK / 4)) * 4;
            pre.tpv[n].store(0, at(lh, (m == 0 ? O_ST : m == 1 ? O_STL : O_SP) + (size_t) (t * KTP_T + i)));
        }
        for (int p = tid; p < 3 * CK; p += NT)   // e, f and beta lie one after the other
            lf[O_SE + (size_t) p] = pre.s[p / NT];
        }
    }

    // direct global -> local staging when PREFETCH is false (keeps register footprint small for narrow work-groups)
    void stage_direct(int tid, int vh, int cg, int64_t tb, int ch) const {
        const int qh = grouped ? vh / (HV / HK) : vh % HK;
        for (int p = tid; p < K4; p += NT) {
            const int t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int64_t tok = tb + t;
            sycl::float4 xq(0.0f), xk(0.0f);
            if (tok < T) {
                const float* ht = h + tok * C + (int64_t) (qh * S + r);
                xq = *reinterpret_cast<const sycl::float4*>(ht);
                xk = *reinterpret_cast<const sycl::float4*>(ht + (size_t) HK * S);
            }
            const auto qh4 = xq.template convert<half>();
            const auto kh4 = xk.template convert<half>();
            const auto kl4 = (xk - kh4.template convert<float>()).template convert<half>();
            qh4.store(0, at(lh, O_SQ + (size_t) (t * KP + r)));
            kh4.store(0, at(lh, O_SK + (size_t) (t * KP + r)));
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                lh[O_SKT + (size_t) ((r + e) * KTP + t)] = kh4[e];
                lh[O_SKTL + (size_t) ((r + e) * KTP + t)] = kl4[e];
            }
        }
        for (int p = tid; p < V4; p += NT) {
            const int t = p / (CPW / 4), c = (p % (CPW / 4)) * 4;
            const int64_t tok = tb + t;
            sycl::float4 x(0.0f);
            if (tok < T)
                x = *reinterpret_cast<const sycl::float4*>(h + tok * C +
                                                            (int64_t) (2 * HK * S + vh * S + cg * CPW + c));
            x.store(0, at(lf, O_SV + (size_t) (t * VP + c)));
        }
        const half* tpc = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK * CK);
        for (int p = tid; p < TP4; p += NT) {
            const int m = p / (CK * CK / 4), w = p % (CK * CK / 4), t = w / (CK / 4), i = (w % (CK / 4)) * 4;
            const auto v4 = *reinterpret_cast<const sycl::vec<half, 4>*>(tpc + (size_t) p * 4);
            v4.store(0, at(lh, (m == 0 ? O_ST : m == 1 ? O_STL : O_SP) + (size_t) (t * KTP_T + i)));
        }
        for (int p = tid; p < 3 * CK; p += NT)
            lf[O_SE + (size_t) p] = sc[((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK) + (size_t) p];
    }

    void operator()(sycl::nd_item<1> it) const requires(P != 3) { body(it); }
    // RDNA's WMMA instance takes its work-group as an attribute (a kernel takes attributes or properties, not both):
    // without it the compiler sizes a wave's registers for 1,024 work-items, 192 VGPRs on gfx12, and the state spilled
    [[sycl::reqd_work_group_size(NT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const requires(P == 3) { body(it); }

    // inlined: as a call, the NVIDIA instances kept more on the stack (sm_89, form 0 with the norm: 176 -> 208 bytes)
    [[clang::always_inline]] void body(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!attn::built(P) || (REG_B && !STRATA_GDN_REG_B)) {
            return;   // another GPU's instance: never launched on this target
        } else if constexpr (REG_B) {
#if STRATA_GDN_REG_B
        static_assert(TK == TM && MT == 1, "GFX12 WMMA tiles are 16 x 16 x 16");
        const sycl::sub_group sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int tid = (int) it.get_local_id(0);
        const int vh = (int) it.get_group(0) / NG, cg = (int) it.get_group(0) % NG;
        const int c = lane & 15, hi = lane >> 4;
        const int c0 = cg * CPW + g * TN, col = c0 + c;   // this lane's fixed column of the value head
        float* scol = state + (size_t) vh * S + (size_t) col;
        typename Ops::C sacc[RT];
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) sacc[j].v[e] = scol[(size_t) (j * TM + 8 * hi + e) * RS];
        const float osc = sycl::rsqrt((float) S);
        const float g_col = NORM ? gamma[col] : 0.0f;
        Pre pre;
        if constexpr (PREFETCH) fetch(pre, tid, vh, cg, t0, 0);
        for (int ch = 0; ch < nch; ++ch) {
            const int64_t tb = t0 + (int64_t) ch * CK;
            const int n = (int) sycl::min((int64_t) CK, T - tb);
            if constexpr (PREFETCH) stage(pre, tid);
            else stage_direct(tid, vh, cg, tb, ch);
            lds_barrier(it.get_group());   // (1) the chunk staged
            if constexpr (PREFETCH)
                if (ch + 1 < nch) fetch(pre, tid, vh, cg, tb + CK, ch + 1);
            // Prefetch z for this chunk while the matrix products run (overlaps DRAM read latency with WMMA)
            float zv[8];
            if constexpr (NORM) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = 8 * hi + e;
                    zv[e] = t < n ? z[(size_t) (tb + t) * z_ld_elems + (size_t) vh * S + (size_t) col] : 0.0f;
                }
            }
            // (a) X = K S0 and Q S0, the state as FP16 hi/lo B tiles
            typename Ops::C x, qs;
            Ops::zero(sg, x);
            Ops::zero(sg, qs);
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                typename Ops::Br bhi, blo;
                to_b(sacc[kk], bhi, &blo, [](float v, int) { return v; });
                typename Ops::A a;
                load_a128(sg, a, lh, O_SK + (size_t) (kk * TK), KP);
                Ops::mad(sg, x, a, bhi);
                Ops::mad(sg, x, a, blo);
                load_a128(sg, a, lh, O_SQ + (size_t) (kk * TK), KP);
                Ops::mad(sg, qs, a, bhi);
            }
            // (b) Y = beta (V - e X) as an FP16 hi/lo pair, (c) D = T Y (three products)
            typename Ops::C d;
            {
                typename Ops::Br bhi, blo;
                to_b(x, bhi, &blo, [&](float v, int e) {
                    const int t = 8 * hi + e;
                    return lf[O_SB + (size_t) t] * (lf[O_SV + (size_t) (t * VP + g * TN + c)] - lf[O_SE + (size_t) t] * v);
                });
                Ops::zero(sg, d);
                typename Ops::A ahi, a_lo;
                load_a128(sg, ahi, lh, O_ST, KTP_T);
                load_a128(sg, a_lo, lh, O_STL, KTP_T);
                Ops::mad(sg, d, ahi, bhi);
                Ops::mad(sg, d, ahi, blo);
                Ops::mad(sg, d, a_lo, bhi);
            }
            // (d) e Q S0, (e) O = e Q S0 + P D
#pragma unroll
            for (int e = 0; e < 8; ++e) qs.v[e] *= lf[O_SE + (size_t) (8 * hi + e)];
            {
                typename Ops::Br b;
                to_b(d, b, nullptr, [](float v, int) { return v; });
                typename Ops::A a;
                load_a128(sg, a, lh, O_SP, KTP_T);
                Ops::mad(sg, qs, a, b);
            }
            // Reduce o^2 across each 16-lane row before the state update so barrier (2) delivers sn for NORM
            float ov[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float o = qs.v[e] * osc;
                ov[e] = o;
                if constexpr (NORM) {
                    float p = o * o;
#pragma unroll
                    for (int m = 1; m < 16; m <<= 1) p += sycl::permute_group_by_xor(sg, p, (uint32_t) m);
                    if (c == 0) lf[O_SN + (size_t) ((8 * hi + e) * NW + g)] = p;
                } else if (8 * hi + e < n) {
                    y[(size_t) (tb + 8 * hi + e) * RS + (size_t) vh * S + (size_t) col] = o;
                }
            }
            // (f) f D as an FP16 hi/lo pair, (g) S = e_L S + K^T (f D)
            {
                typename Ops::Br bhi, blo;
                to_b(d, bhi, &blo, [&](float v, int e) { return v * lf[O_SF + (size_t) (8 * hi + e)]; });
                const float el = lf[O_SE + CK - 1];
#pragma unroll
                for (int j = 0; j < RT; ++j) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) sacc[j].v[e] *= el;
                    typename Ops::A ahi, a_lo;
                    load_a128(sg, ahi, lh, O_SKT + (size_t) (j * TM * KTP), KTP);
                    load_a128(sg, a_lo, lh, O_SKTL + (size_t) (j * TM * KTP), KTP);
                    Ops::mad(sg, sacc[j], ahi, bhi);
                    Ops::mad(sg, sacc[j], ahi, blo);
                    Ops::mad(sg, sacc[j], a_lo, bhi);
                }
            }
            lds_barrier(it.get_group());   // (2) LDS reads done and sn written; next chunk's fetch stays in flight
            if constexpr (NORM) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = 8 * hi + e;
                    if (t >= n) break;
                    float ss = 0.0f;
#pragma unroll
                    for (int w = 0; w < NW; ++w) ss += lf[O_SN + (size_t) (t * NW + w)];
                    const float rs = sycl::rsqrt(ss * (1.0f / (float) S) + eps);
                    const float zg = silu ? zv[e] * sigm(zv[e]) : sigm(zv[e]);
                    y16[(size_t) (tb + t) * RS + (size_t) vh * S + (size_t) col] =
                        kernels::f16_gpu::f16_from_f32(ov[e] * rs * g_col * zg);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) scol[(size_t) (j * TM + 8 * hi + e) * RS] = sacc[j].v[e];
#endif
        } else {
        const sycl::sub_group sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int tid = (int) it.get_local_id(0);
        const int vh = (int) it.get_group(0) / NG, cg = (int) it.get_group(0) % NG;
        const int c0 = cg * CPW + g * TN;   // the sub-group's first column of the head
        // pack (row, col) into one byte per element (both < 16): 4 elements per uint32_t instead of 2*NE int regs
        uint32_t crcc[(NE + 3) / 4] = {};
#pragma unroll
        for (int i = 0; i < NE; ++i) {
            const uint16_t w = coord[lane * NE + i];
            const uint32_t b = (((uint32_t) (w >> 8) & 0xfu) << 4) | ((uint32_t) w & 0xfu);
            crcc[i >> 2] |= b << ((i & 3) * 8);
        }
        auto cr_of = [&](int i) -> int { return (int) ((crcc[i >> 2] >> ((i & 3) * 8 + 4)) & 0xfu); };
        auto cc_of = [&](int i) -> int { return (int) ((crcc[i >> 2] >> ((i & 3) * 8)) & 0xfu); };
        float* scol = state + (size_t) vh * S + (size_t) c0;   // state[r][vh][c0 + c] at scol[r * RS + c]
        typename Ops::C sacc[RT];
#pragma unroll
        for (int j = 0; j < RT; ++j) {
            Ops::zero(sg, sacc[j]);
            each(sg, sacc[j], [&](float& x, int i) { x = scol[(size_t) (j * TM + cr_of(i)) * RS + (size_t) cc_of(i)]; });
        }
        const size_t o_sg = H_WG + (size_t) g * H_SG, o_y0 = o_sg;
        const size_t o_y1 = o_y0 + (size_t) CK * SP;
        const float osc = sycl::rsqrt((float) S);
        Pre pre;
        if constexpr (PREFETCH) fetch(pre, tid, vh, cg, t0, 0);
        for (int ch = 0; ch < nch; ++ch) {
            const int64_t tb = t0 + (int64_t) ch * CK;
            const int n = (int) sycl::min((int64_t) CK, T - tb);
            if constexpr (PREFETCH) stage(pre, tid);
            else stage_direct(tid, vh, cg, tb, ch);
            sycl::group_barrier(it.get_group());   // (1) the chunk staged
            if constexpr (PREFETCH)
                if (ch + 1 < nch) fetch(pre, tid, vh, cg, tb + CK, ch + 1);
            // (a) X = K S0 and Q S0, the state as FP16 hi/lo B tiles TK rows at a time (X takes the pair: its error
            // feeds the state through Y; Q S0 only the outputs, the hi alone).  One slice a step: the load is done
            // before the next step writes it.
            typename Ops::C qs[MT];
            {
                typename Ops::C x[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    Ops::zero(sg, x[m]);
                    Ops::zero(sg, qs[m]);
                }
#pragma unroll
                for (int kk = 0; kk < KT; ++kk) {
                    typename Ops::Br bhi, blo;
                    const size_t o_s = o_sg;
#pragma unroll
                    for (int jj = 0; jj < TK / TM; ++jj)
                        each(sg, sacc[kk * (TK / TM) + jj], [&](float& v, int i) {
                            const half hi = half(v);
                            const int rr = jj * TM + cr_of(i), cc = cc_of(i);
                            lh[o_s + (size_t) (rr * SP + cc)] = hi;
                            lh[o_s + (size_t) (TK * SP) + (size_t) (rr * SP + cc)] = half(v - (float) hi);
                        });
                    sycl::group_barrier(sg);
                    Ops::load(sg, bhi, at(lh, o_s), SP);
                    Ops::load(sg, blo, at(lh, o_s + (size_t) (TK * SP)), SP);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        typename Ops::A a;
                        Ops::load(sg, a, at(lh, O_SK + (size_t) (m * TM * KP + kk * TK)), KP);
                        Ops::mad(sg, x[m], a, bhi);
                        Ops::mad(sg, x[m], a, blo);
                        Ops::load(sg, a, at(lh, O_SQ + (size_t) (m * TM * KP + kk * TK)), KP);
                        Ops::mad(sg, qs[m], a, bhi);
                    }
                    sycl::group_barrier(sg);   // o_s loads done before next kk slice or step (b)'s o_y0/o_y1 writes
                }
                // (b) Y = beta (V - e X) as an FP16 hi/lo pair (D feeds the state)
#pragma unroll
                for (int m = 0; m < MT; ++m)
                    each(sg, x[m], [&](float& v, int i) {
                        const int t = m * TM + cr_of(i), cc = cc_of(i);
                        const float yv = lf[O_SB + (size_t) t] *
                                         (lf[O_SV + (size_t) (t * VP + g * TN + cc)] - lf[O_SE + (size_t) t] * v);
                        const half hi = half(yv);
                        lh[o_y0 + (size_t) (t * SP + cc)] = hi;
                        lh[o_y1 + (size_t) (t * SP + cc)] = half(yv - (float) hi);
                    });
            }
            sycl::group_barrier(sg);
            // (c) D = T Y = T hi Y hi + T hi Y lo + T lo Y hi (lo.lo ~ 2^-22 dropped)
            typename Ops::C d[MT];
            {
                typename Ops::Br bhi, blo;
                Ops::load(sg, bhi, at(lh, o_y0), SP);
                Ops::load(sg, blo, at(lh, o_y1), SP);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    Ops::zero(sg, d[m]);
                    typename Ops::A ahi, a_lo;
                    Ops::load(sg, ahi, at(lh, O_ST + (size_t) (m * TM * KTP_T)), KTP_T);
                    Ops::load(sg, a_lo, at(lh, O_STL + (size_t) (m * TM * KTP_T)), KTP_T);
                    Ops::mad(sg, d[m], ahi, bhi);
                    Ops::mad(sg, d[m], ahi, blo);
                    Ops::mad(sg, d[m], a_lo, bhi);
                }
            }
            // (d) D as FP16 (the outputs' P D), e Q S0
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                each(sg, d[m], [&](float& v, int i) { lh[o_y0 + (size_t) ((m * TM + cr_of(i)) * SP + cc_of(i))] = half(v); });
                each(sg, qs[m], [&](float& v, int i) { v *= lf[O_SE + (size_t) (m * TM + cr_of(i))]; });
            }
            sycl::group_barrier(sg);   // D hi written; Y's loads done
            // (e) O = e Q S0 + P D, then write outputs immediately so qs dies before the state update
            {
                typename Ops::Br b;
                Ops::load(sg, b, at(lh, o_y0), SP);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    typename Ops::A a;
                    Ops::load(sg, a, at(lh, O_SP + (size_t) (m * TM * KTP_T)), KTP_T);
                    Ops::mad(sg, qs[m], a, b);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
                each(sg, qs[m], [&](float& v, int i) {
                    const int t = m * TM + cr_of(i), cc = cc_of(i);
                    if constexpr (NORM)
                        lf[O_SO + (size_t) (t * OP + g * TN + cc)] = v * osc;
                    else if (t < n)
                        y[(size_t) (tb + t) * RS + (size_t) vh * S + (size_t) (c0 + cc)] = v * osc;
                });
            // (f) f D as an FP16 hi/lo pair (the state update), from the FP32 D
#pragma unroll
            for (int m = 0; m < MT; ++m)
                each(sg, d[m], [&](float& v, int i) {
                    const int t = m * TM + cr_of(i), cc = cc_of(i);
                    const float fd = v * lf[O_SF + (size_t) t];
                    const half hi = half(fd);
                    lh[o_y0 + (size_t) (t * SP + cc)] = hi;
                    lh[o_y1 + (size_t) (t * SP + cc)] = half(fd - (float) hi);
                });
            sycl::group_barrier(sg);   // f D written; D hi's loads done
            // (g) S = e_L S + K^T (f D) = e_L S + K hi^T f D hi + K hi^T f D lo + K lo^T f D hi
            {
                const float el = lf[O_SE + CK - 1];
                typename Ops::Br bhi, blo;
                Ops::load(sg, bhi, at(lh, o_y0), SP);
                Ops::load(sg, blo, at(lh, o_y1), SP);
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                    each(sg, sacc[j], [&](float& v, int) { v *= el; });
                    typename Ops::A ahi, a_lo;
                    Ops::load(sg, ahi, at(lh, O_SKT + (size_t) (j * TM * KTP)), KTP);
                    Ops::load(sg, a_lo, at(lh, O_SKTL + (size_t) (j * TM * KTP)), KTP);
                    Ops::mad(sg, sacc[j], ahi, bhi);
                    Ops::mad(sg, sacc[j], ahi, blo);
                    Ops::mad(sg, sacc[j], a_lo, bhi);
                }
            }
            sycl::group_barrier(it.get_group());   // (2) the chunk's local memory read; the outputs written
            if constexpr (NORM) {
                // a sub-group a token: rmsnorm over its 128 outputs, gamma, the gate of z, FP16
                for (int t = g; t < n; t += NW) {
                    float o[S / SG], ss = 0.0f;
#pragma unroll
                    for (int k = 0; k < S / SG; ++k) {
                        o[k] = lf[O_SO + (size_t) (t * OP + lane + k * SG)];
                        ss = sycl::fma(o[k], o[k], ss);
                    }
                    ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                    const float rs = sycl::rsqrt(ss / (float) S + eps);
                    const size_t row = (size_t) (tb + t) * RS + (size_t) vh * S;
#pragma unroll
                    for (int k = 0; k < S / SG; ++k) {
                        const int col = lane + k * SG;
                        const float zv = z[(size_t) (tb + t) * z_ld_elems + (size_t) vh * S + col];
                        const float zg = silu ? zv * sigm(zv) : sigm(zv);
                        y16[row + (size_t) col] = kernels::f16_gpu::f16_from_f32(o[k] * rs * gamma[col] * zg);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < RT; ++j)
            each(sg, sacc[j], [&](float& x, int i) { scol[(size_t) (j * TM + cr_of(i)) * RS + (size_t) cc_of(i)] = x; });
        }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------------------
// Fast CK_TC=32 NVIDIA Tensor Core (sm_80+ PTX mma.sync) prep and scan
// ---------------------------------------------------------------------------
// One 32-lane warp per value head of the key head (NT = 32 * VPK), zero work-group barriers, zero LDS staging for K/Q:
// mma.sync's 16x16 A operand registers (a[0..3]) already match its two 16x8 col-major B operands ({a[0],a[2]} and
// {a[1],a[3]}), so K.K^T (FP16 hi/lo 3-product) and Q.K^T compute directly in registers across the lower-triangular
// 2x2 blocks of CK_TC=32, followed by a full-warp 32-lane prefix sum and 32-column forward substitution for T.
template<int HK, int HV>
struct GdnChunkPrepNv {
    static constexpr int C = 2 * HK * S + HV * S, VPK = HV / HK, NT = 32 * VPK;
    static constexpr size_t O_A = 0, O_G = (size_t) VPK * CK_TC * CK_TC, O_B = O_G + (size_t) VPK * CK_TC,
                            LOCAL = O_B + (size_t) VPK * CK_TC;   // floats (~13 KiB for VPK=3)
    const float* h;
    const float* gate;
    const float* beta;
    half* tp;
    float* sc;
    int64_t t0;
    int64_t T;
    bool grouped;
    sycl::local_accessor<float, 1> lm;

    [[sycl::reqd_work_group_size(NT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const int ch = (int) it.get_group(0) / HK, qh = (int) it.get_group(0) % HK;
        const sycl::sub_group sg = it.get_sub_group();
        const int w = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int gid = lane >> 2, tig = lane & 3;
        const int vh = grouped ? qh * VPK + w : qh + w * HK;
        const int64_t tb = t0 + (int64_t) ch * CK_TC;

        float kk00[2][4] = {}, kk10[2][4] = {}, kk11[2][4] = {};
        float qk00[2][4] = {}, qk10[2][4] = {}, qk11[2][4] = {};
        const bool ok00 = tb + gid < T, ok01 = tb + gid + 8 < T;
        const bool ok10 = tb + 16 + gid < T, ok11 = tb + 16 + gid + 8 < T;
        const float* h00 = h + (ok00 ? tb + gid : 0) * C + (int64_t) qh * S;
        const float* h01 = h + (ok01 ? tb + gid + 8 : 0) * C + (int64_t) qh * S;
        const float* h10 = h + (ok10 ? tb + 16 + gid : 0) * C + (int64_t) qh * S;
        const float* h11 = h + (ok11 ? tb + 16 + gid + 8 : 0) * C + (int64_t) qh * S;

        auto load_frag = [&](const float* p0, bool o0, const float* p1, bool o1, int r0, uint32_t (&kh)[4],
                             uint32_t (&kl)[4], uint32_t (&qh_f)[4]) {
            const int k0 = r0 + 2 * tig, k1 = k0 + 8;
            const sycl::float2 k00 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + (size_t) HK * S + k0)
                                        : sycl::float2(0.0f);
            const sycl::float2 k01 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + (size_t) HK * S + k0)
                                        : sycl::float2(0.0f);
            const sycl::float2 k10 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + (size_t) HK * S + k1)
                                        : sycl::float2(0.0f);
            const sycl::float2 k11 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + (size_t) HK * S + k1)
                                        : sycl::float2(0.0f);
            split_pack_h2(k00.x(), k00.y(), kh[0], &kl[0]);
            split_pack_h2(k01.x(), k01.y(), kh[1], &kl[1]);
            split_pack_h2(k10.x(), k10.y(), kh[2], &kl[2]);
            split_pack_h2(k11.x(), k11.y(), kh[3], &kl[3]);
            const sycl::float2 q00 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + k0) : sycl::float2(0.0f);
            const sycl::float2 q01 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + k0) : sycl::float2(0.0f);
            const sycl::float2 q10 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + k1) : sycl::float2(0.0f);
            const sycl::float2 q11 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + k1) : sycl::float2(0.0f);
            qh_f[0] = pack_h2(half(q00.x()), half(q00.y()));
            qh_f[1] = pack_h2(half(q01.x()), half(q01.y()));
            qh_f[2] = pack_h2(half(q10.x()), half(q10.y()));
            qh_f[3] = pack_h2(half(q11.x()), half(q11.y()));
        };
        auto mma_sym = [&](float (&acc)[2][4], const uint32_t (&a)[4], const uint32_t (&b_as_a)[4]) {
            nv::mma_f16<false>(acc[0], a, b_as_a[0], b_as_a[2]);
            nv::mma_f16<false>(acc[1], a, b_as_a[1], b_as_a[3]);
        };
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t kh0[4], kl0[4], qh0[4], kh1[4], kl1[4], qh1[4];
            load_frag(h00, ok00, h01, ok01, kk * 16, kh0, kl0, qh0);
            load_frag(h10, ok10, h11, ok11, kk * 16, kh1, kl1, qh1);
            mma_sym(kk00, kh0, kh0);
            mma_sym(kk00, kh0, kl0);
            mma_sym(kk00, kl0, kh0);
            mma_sym(kk10, kh1, kh0);
            mma_sym(kk10, kh1, kl0);
            mma_sym(kk10, kl1, kh0);
            mma_sym(kk11, kh1, kh1);
            mma_sym(kk11, kh1, kl1);
            mma_sym(kk11, kl1, kh1);
            mma_sym(qk00, qh0, kh0);
            mma_sym(qk10, qh1, kh0);
            mma_sym(qk11, qh1, kh1);
        }
        {
            const bool ok = tb + lane < T;
            float g = ok ? gate[(tb + lane) * HV + vh] : 0.0f;
#pragma unroll
            for (int o = 1; o < CK_TC; o <<= 1) {
                const float u = sycl::shift_group_right(sg, g, (uint32_t) o);
                if (lane >= o) g += u;
            }
            const float gl = sycl::select_from_group(sg, g, CK_TC - 1);
            const float bv = ok ? beta[(tb + lane) * HV + vh] : 0.0f;
            lm[O_G + (size_t) (w * CK_TC + lane)] = g;
            lm[O_B + (size_t) (w * CK_TC + lane)] = bv;
            float* s = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK_TC);
            s[lane] = sycl::exp(g);
            s[CK_TC + lane] = sycl::exp(gl - g);
            s[2 * CK_TC + lane] = bv;
        }
        sycl::group_barrier(sg);
        half* tv = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK_TC * CK_TC);
        half* pv = tv + size_t{2} * CK_TC * CK_TC;
        auto write_blk = [&](int t_off, int i_off, const float (&kk_b)[2][4], const float (&qk_b)[2][4]) {
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int t = t_off + gid + (e >> 1) * 8;
                    const int i = i_off + hn * 8 + 2 * tig + (e & 1);
                    const float egt =
                        i <= t ? sycl::exp(lm[O_G + (size_t) (w * CK_TC + t)] - lm[O_G + (size_t) (w * CK_TC + i)])
                               : 0.0f;
                    lm[O_A + (size_t) ((w * CK_TC + t) * CK_TC + i)] =
                        i < t ? lm[O_B + (size_t) (w * CK_TC + t)] * egt * kk_b[hn][e] : 0.0f;
                    pv[t * CK_TC + i] = half(i <= t ? egt * qk_b[hn][e] : 0.0f);
                }
            }
        };
        write_blk(0, 0, kk00, qk00);
        write_blk(16, 0, kk10, qk10);
        write_blk(16, 16, kk11, qk11);
        // Zero strict upper-right block (0, 16) in P and A
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = gid + (e >> 1) * 8;
                const int i = 16 + hn * 8 + 2 * tig + (e & 1);
                lm[O_A + (size_t) ((w * CK_TC + t) * CK_TC + i)] = 0.0f;
                pv[t * CK_TC + i] = half(0.0f);
            }
        }
        sycl::group_barrier(sg);
        // Full 32-lane parallel forward substitution: column c = lane of unit lower-triangular T = (I + A)^-1
        {
            const int c = lane;
            float tc[CK_TC];
            for (int t = 0; t < CK_TC; ++t) {
                if (t < c) {
                    tc[t] = 0.0f;
                    tv[t * CK_TC + c] = half(0.0f);
                    tv[CK_TC * CK_TC + t * CK_TC + c] = half(0.0f);
                } else if (t == c) {
                    tc[t] = 1.0f;
                    tv[t * CK_TC + c] = half(1.0f);
                    tv[CK_TC * CK_TC + t * CK_TC + c] = half(0.0f);
                } else {
                    float v = 0.0f;
                    for (int m = c; m < t; ++m)
                        v = sycl::fma(-lm[O_A + (size_t) ((w * CK_TC + t) * CK_TC + m)], tc[m], v);
                    tc[t] = v;
                    const half hval = half(v);
                    tv[t * CK_TC + c] = hval;
                    tv[CK_TC * CK_TC + t * CK_TC + c] = half(v - (float) hval);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// Fast CK_TC=32 NVIDIA Tensor Core (sm_80+ PTX) scan: holds transposed state S^T (16 cols x 128 keys) in FP32
// mma.sync accumulators so every intermediate (S^T, Y^T, D^T, (f D)^T) converts directly into mma.sync A fragments
// in registers (zero per-warp shared memory round-trips and zero sub-group barriers). K, Q, T, P load via ldmatrix
// (ldmatrix.trans for step (g) eliminates O_SKT/O_SKTL), V loads straight from global L1 (eliminates O_SV), and NORM
// uses a 1 KiB partial sum-of-squares table O_SN (eliminates O_SO). Total shared memory stays ~33 KiB (< 48 KiB).
template<int HK, int HV, int NWI, bool NORM>
struct GdnChunkScanNv {
    static constexpr int TN = 16, SG = 32;
    static constexpr int NW = (S / TN) >> NWI, NT = NW * SG, CPW = NW * TN, NG = S / CPW;
    static constexpr int C = 2 * HK * S + HV * S, KT = S / 16, RT = S / 16, MT = CK_TC / 16;
    static constexpr int KTP_T = CK_TC;
    static constexpr size_t RS = (size_t) HV * S;
    static constexpr size_t O_SK = 0, O_SKL = O_SK + (size_t) CK_TC * KP, O_SQ = O_SKL + (size_t) CK_TC * KP,
                            O_ST = O_SQ + (size_t) CK_TC * KP, O_STL = O_ST + (size_t) CK_TC * KTP_T,
                            O_SP = O_STL + (size_t) CK_TC * KTP_T, H_ALL = O_SP + (size_t) CK_TC * KTP_T;
    static constexpr size_t O_SE = 0, O_SF = O_SE + CK_TC, O_SB = O_SF + CK_TC, O_SN = O_SB + CK_TC,
                            F_ALL = O_SN + (NORM ? (size_t) CK_TC * NW : 0);
    static constexpr size_t BYTES = H_ALL * sizeof(half) + F_ALL * sizeof(float);
    static constexpr int K4 = CK_TC * S / 4, TP4 = 3 * CK_TC * CK_TC / 4;
    static_assert(!NORM || NWI == 0, "the norm over all columns");

    float* state;
    const float* h;
    const half* tp;
    const float* sc;
    float* y;
    uint16_t* y16;
    const float* z;
    int64_t z_ld_elems;
    const float* gamma;
    float eps;
    bool silu;
    bool grouped;
    int64_t t0;
    int nch;
    int64_t T;
    sycl::local_accessor<half, 1> lh;
    sycl::local_accessor<float, 1> lf;

    [[sycl::reqd_work_group_size(NT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const sycl::sub_group sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int tid = (int) it.get_local_id(0);
        const int vh = (int) it.get_group(0) / NG, cg = (int) it.get_group(0) % NG;
        const int qh = grouped ? vh / (HV / HK) : vh % HK;
        const int c0 = cg * CPW + g * TN;
        const int gid = lane >> 2, tig = lane & 3;
        const int col0 = c0 + gid, col1 = c0 + gid + 8;
        const int b_row = (lane >> 4) * 8 + (lane & 7), b_col = ((lane >> 3) & 1) * 8;
        const int tr_t = ((lane >> 3) & 1) * 8 + (lane & 7), tr_r = (lane >> 4) * 8;
        const half* lhp = at(lh, 0).get();

        // Load S^T: st[j][hn][e] = state[r = j*16 + hn*8 + 2*tig + (e&1)][vh][col = c0 + gid + (e>>1)*8]
        float* scol = state + (size_t) vh * S + (size_t) c0;
        float st[RT][2][4];
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = j * 16 + hn * 8 + 2 * tig + (e & 1);
                    const int cl = gid + (e >> 1) * 8;
                    st[j][hn][e] = scol[(size_t) r * RS + (size_t) cl];
                }

        const float osc = sycl::rsqrt((float) S);
        [[maybe_unused]] const float g_col0 = NORM ? gamma[col0] : 0.0f;
        [[maybe_unused]] const float g_col1 = NORM ? gamma[col1] : 0.0f;

        for (int ch = 0; ch < nch; ++ch) {
            const int64_t tb = t0 + (int64_t) ch * CK_TC;
            const int n = (int) sycl::min((int64_t) CK_TC, T - tb);

            // Stage K_hi, K_lo, Q_hi (row-major, zero scalar transpose), T_hi, T_lo, P, and scalars
            for (int p = tid; p < K4; p += NT) {
                const int t = p / (S / 4), r = (p % (S / 4)) * 4;
                const int64_t tok = tb + t;
                sycl::float4 xq(0.0f), xk(0.0f);
                if (tok < T) {
                    const float* ht = h + tok * C + (int64_t) (qh * S + r);
                    xq = *reinterpret_cast<const sycl::float4*>(ht);
                    xk = *reinterpret_cast<const sycl::float4*>(ht + (size_t) HK * S);
                }
                const auto qh4 = xq.template convert<half>();
                const auto kh4 = xk.template convert<half>();
                const auto kl4 = (xk - kh4.template convert<float>()).template convert<half>();
                qh4.store(0, at(lh, O_SQ + (size_t) (t * KP + r)));
                kh4.store(0, at(lh, O_SK + (size_t) (t * KP + r)));
                kl4.store(0, at(lh, O_SKL + (size_t) (t * KP + r)));
            }
            const half* tpc = tp + ((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK_TC * CK_TC);
            for (int p = tid; p < TP4; p += NT) {
                const int m = p / (CK_TC * CK_TC / 4), w = p % (CK_TC * CK_TC / 4);
                const int t = w / (CK_TC / 4), i = (w % (CK_TC / 4)) * 4;
                const auto v4 = *reinterpret_cast<const sycl::vec<half, 4>*>(tpc + (size_t) p * 4);
                v4.store(0, at(lh, (m == 0 ? O_ST : m == 1 ? O_STL : O_SP) + (size_t) (t * KTP_T + i)));
            }
            for (int p = tid; p < 3 * CK_TC; p += NT)
                lf[O_SE + (size_t) p] = sc[((size_t) ch * HV + (size_t) vh) * (size_t{3} * CK_TC) + (size_t) p];
            sycl::group_barrier(it.get_group());   // (1) chunk staged

            // (a) X^T = S0^T K^T and (Q S0)^T = S0^T Q^T
            float xt[MT][2][4] = {}, qst[MT][2][4] = {};
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                uint32_t ahi[4], a_lo[4];
                acc_to_nv_a(st[kk], ahi, a_lo, [](float v, int, int) { return v; });
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t bk[4], bq[4];
                    nv::ldsm4(bk, nv::smem_addr(lhp + O_SK + (size_t) ((mt * 16 + b_row) * KP + kk * 16 + b_col)));
                    nv_mma16(xt[mt], ahi, bk);
                    nv_mma16(xt[mt], a_lo, bk);
                    nv::ldsm4(bq, nv::smem_addr(lhp + O_SQ + (size_t) ((mt * 16 + b_row) * KP + kk * 16 + b_col)));
                    nv_mma16(qst[mt], ahi, bq);
                }
            }

            // (b) Y^T = (V^T - X^T diag(e)) diag(beta) directly into register A fragments (hi/lo)
            uint32_t yh[MT][4], yl[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                acc_to_nv_a(xt[mt], yh[mt], yl[mt], [&](float xv, int hn, int e) {
                    const int tok = mt * 16 + hn * 8 + 2 * tig + (e & 1);
                    const int col = (e & 2) ? col1 : col0;
                    const float vv =
                        tok < n ? h[(size_t) (tb + tok) * C + (size_t) (2 * HK * S + vh * S + col)] : 0.0f;
                    return lf[O_SB + (size_t) tok] * (vv - lf[O_SE + (size_t) tok] * xv);
                });
            }

            // (c) D^T = Y^T T^T (3-product hi/lo; lower-triangular T skips T_{01} = 0)
            float dt[MT][2][4] = {};
            {
                auto mul_t = [&](float (&dst)[2][4], const uint32_t (&y_hi)[4], const uint32_t (&y_lo)[4], int t_blk,
                                 int i_blk) {
                    uint32_t bhi[4], blo[4];
                    nv::ldsm4(bhi, nv::smem_addr(lhp + O_ST + (size_t) ((t_blk + b_row) * KTP_T + i_blk + b_col)));
                    nv::ldsm4(blo, nv::smem_addr(lhp + O_STL + (size_t) ((t_blk + b_row) * KTP_T + i_blk + b_col)));
                    nv_mma16(dst, y_hi, bhi);
                    nv_mma16(dst, y_hi, blo);
                    nv_mma16(dst, y_lo, bhi);
                };
                mul_t(dt[0], yh[0], yl[0], 0, 0);
                mul_t(dt[1], yh[0], yl[0], 16, 0);
                mul_t(dt[1], yh[1], yl[1], 16, 16);
            }

            // (d)-(e) O^T = (Q S0)^T diag(e) + D^T P^T (lower-triangular P skips P_{01} = 0)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        qst[mt][hn][e] *= lf[O_SE + (size_t) (mt * 16 + hn * 8 + 2 * tig + (e & 1))];
            {
                uint32_t ad[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    acc_to_nv_a(dt[mt], ad[mt], nullptr, [](float v, int, int) { return v; });
                uint32_t bp[4];
                nv::ldsm4(bp, nv::smem_addr(lhp + O_SP + (size_t) (b_row * KTP_T + b_col)));
                nv_mma16(qst[0], ad[0], bp);
                nv::ldsm4(bp, nv::smem_addr(lhp + O_SP + (size_t) ((16 + b_row) * KTP_T + b_col)));
                nv_mma16(qst[1], ad[0], bp);
                nv::ldsm4(bp, nv::smem_addr(lhp + O_SP + (size_t) ((16 + b_row) * KTP_T + 16 + b_col)));
                nv_mma16(qst[1], ad[1], bp);
            }

            // Scale outputs and either reduce per-warp o^2 into O_SN (NORM) or write raw y
            [[maybe_unused]] float ov[MT][2][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const float o0 = qst[mt][hn][0] * osc, o1 = qst[mt][hn][1] * osc;
                    const float o2 = qst[mt][hn][2] * osc, o3 = qst[mt][hn][3] * osc;
                    const int tok0 = mt * 16 + hn * 8 + 2 * tig;
                    const int tok1 = tok0 + 1;
                    if constexpr (NORM) {
                        ov[mt][hn][0] = o0;
                        ov[mt][hn][1] = o1;
                        ov[mt][hn][2] = o2;
                        ov[mt][hn][3] = o3;
                        float p0 = o0 * o0 + o2 * o2;
                        float p1 = o1 * o1 + o3 * o3;
#pragma unroll
                        for (int m = 4; m < 32; m <<= 1) {
                            p0 += sycl::permute_group_by_xor(sg, p0, (uint32_t) m);
                            p1 += sycl::permute_group_by_xor(sg, p1, (uint32_t) m);
                        }
                        if (gid == 0) {
                            lf[O_SN + (size_t) (tok0 * NW + g)] = p0;
                            lf[O_SN + (size_t) (tok1 * NW + g)] = p1;
                        }
                    } else {
                        if (tok0 < n) {
                            y[(size_t) (tb + tok0) * RS + (size_t) vh * S + (size_t) col0] = o0;
                            y[(size_t) (tb + tok0) * RS + (size_t) vh * S + (size_t) col1] = o2;
                        }
                        if (tok1 < n) {
                            y[(size_t) (tb + tok1) * RS + (size_t) vh * S + (size_t) col0] = o1;
                            y[(size_t) (tb + tok1) * RS + (size_t) vh * S + (size_t) col1] = o3;
                        }
                    }
                }
            }

            // (f)-(g) S^T = e_L S^T + (f D)^T K via transposed ldmatrix on O_SK / O_SKL (3-product hi/lo)
            {
                uint32_t fdh[MT][4], fdl[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc_to_nv_a(dt[mt], fdh[mt], fdl[mt], [&](float v, int hn, int e) {
                        const int tok = mt * 16 + hn * 8 + 2 * tig + (e & 1);
                        return v * lf[O_SF + (size_t) tok];
                    });
                }
                const float el = lf[O_SE + CK_TC - 1];
#pragma unroll
                for (int j = 0; j < RT; ++j) {
#pragma unroll
                    for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                        for (int e = 0; e < 4; ++e) st[j][hn][e] *= el;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        uint32_t kb_hi[4], kb_lo[4];
                        ldsm4_trans(kb_hi,
                                    nv::smem_addr(lhp + O_SK + (size_t) ((mt * 16 + tr_t) * KP + j * 16 + tr_r)));
                        ldsm4_trans(kb_lo,
                                    nv::smem_addr(lhp + O_SKL + (size_t) ((mt * 16 + tr_t) * KP + j * 16 + tr_r)));
                        nv_mma16(st[j], fdh[mt], kb_hi);
                        nv_mma16(st[j], fdh[mt], kb_lo);
                        nv_mma16(st[j], fdl[mt], kb_hi);
                    }
                }
            }
            sycl::group_barrier(it.get_group());   // (2) shared memory reads done and O_SN visible

            if constexpr (NORM) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int hn = 0; hn < 2; ++hn) {
                        const int tok0 = mt * 16 + hn * 8 + 2 * tig;
                        const int tok1 = tok0 + 1;
                        if (tok0 < n) {
                            float ss = 0.0f;
#pragma unroll
                            for (int w = 0; w < NW; ++w) ss += lf[O_SN + (size_t) (tok0 * NW + w)];
                            const float rs = sycl::rsqrt(ss * (1.0f / (float) S) + eps);
                            const size_t zrow = (size_t) (tb + tok0) * z_ld_elems + (size_t) vh * S;
                            const size_t yrow = (size_t) (tb + tok0) * RS + (size_t) vh * S;
                            const float z0 = z[zrow + (size_t) col0], z2 = z[zrow + (size_t) col1];
                            const float zg0 = silu ? z0 * sigm(z0) : sigm(z0);
                            const float zg2 = silu ? z2 * sigm(z2) : sigm(z2);
                            y16[yrow + (size_t) col0] = kernels::f16_gpu::f16_from_f32(ov[mt][hn][0] * rs * g_col0 * zg0);
                            y16[yrow + (size_t) col1] = kernels::f16_gpu::f16_from_f32(ov[mt][hn][2] * rs * g_col1 * zg2);
                        }
                        if (tok1 < n) {
                            float ss = 0.0f;
#pragma unroll
                            for (int w = 0; w < NW; ++w) ss += lf[O_SN + (size_t) (tok1 * NW + w)];
                            const float rs = sycl::rsqrt(ss * (1.0f / (float) S) + eps);
                            const size_t zrow = (size_t) (tb + tok1) * z_ld_elems + (size_t) vh * S;
                            const size_t yrow = (size_t) (tb + tok1) * RS + (size_t) vh * S;
                            const float z1 = z[zrow + (size_t) col0], z3 = z[zrow + (size_t) col1];
                            const float zg1 = silu ? z1 * sigm(z1) : sigm(z1);
                            const float zg3 = silu ? z3 * sigm(z3) : sigm(z3);
                            y16[yrow + (size_t) col0] = kernels::f16_gpu::f16_from_f32(ov[mt][hn][1] * rs * g_col0 * zg1);
                            y16[yrow + (size_t) col1] = kernels::f16_gpu::f16_from_f32(ov[mt][hn][3] * rs * g_col1 * zg3);
                        }
                    }
                }
            }
        }

        // Write back state S from transposed registers S^T
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = j * 16 + hn * 8 + 2 * tig + (e & 1);
                    const int cl = gid + (e >> 1) * 8;
                    scol[(size_t) r * RS + (size_t) cl] = st[j][hn][e];
                }
#else
        (void) it;
#endif
    }
};

// ---------------------------------------------------------------------------
// WY-promoted NVIDIA Tensor Core (sm_80+ PTX mma.sync) prep and scan (CK=64 / CK=32)
// ---------------------------------------------------------------------------
// Promotes D = T Y out of the serial scan by precomputing W = T (beta * e * K) and U = T (beta * V) in parallel per
// (chunk, value head), so the serial scan computes D = U - W S0 directly and eliminates T_hi/T_lo staging, Y hi/lo
// registers, and the lower-triangular T * Y 3-product MMA from the critical serial loop.
//
// Lower-triangular matrices A and T (CK_W x CK_W) are stored in a rectangular folded SLM layout:
//   row t < CK_W/2 occupies row t, cols 0..t; row t >= CK_W/2 occupies row (CK_W-1-t), cols (CK_W-t)..CK_W
//   -> (CK_W/2) x (CK_W+1) floats: 2,080 floats = 8,320 B (~8.13 KiB) at CK_W=64 (vs 16 KiB full),
//      528 floats = 2,112 B (~2.06 KiB) at CK_W=32 (vs 4 KiB full).
// Upper-triangular zero tiles are pruned in Gram (KK^T, QK^T), packed T_hi/T_lo & P_tri (NTRI = MT*(MT+1)/2 tiles:
// 10/16 at CK=64, 3/4 at CK=32), and both W/U prep and P*D scan MMAs.
//
// Precision contract (~22-bit state path): KK^T, W = T K_{beta,e}, and U = T V_beta use 3-product FP16 hi/lo MMAs
// (hi.hi + hi.lo + lo.hi), A and T forward substitution stay in FP32, W is stored as FP16 hi/lo, and U stays FP32.
template<int HK, int HV, int CK_W>
struct GdnChunkPrepWyNv {
    static_assert(CK_W == 32 || CK_W == 64, "WY PTX prep supports CK=32 or CK=64");
    static constexpr int C = 2 * HK * S + HV * S, VPK = HV / HK, NW_P = 4, SG = 32, NT = NW_P * SG;
    static constexpr int MT = CK_W / 16, NTRI = MT * (MT + 1) / 2;
    static constexpr int FOLD_ROWS = CK_W / 2, FOLD_COLS = CK_W + 1;
    static constexpr size_t FOLD_ELEMS = (size_t) FOLD_ROWS * FOLD_COLS;
    // float SLM: g, b, e [CK_W], folded A [FOLD_ELEMS], folded T [FOLD_ELEMS] (17.0 KiB at CK=64, 4.5 KiB at CK=32)
    static constexpr size_t O_G = 0, O_B = CK_W, O_E = 2 * CK_W, O_A = 3 * CK_W, O_T = O_A + FOLD_ELEMS,
                            F_LOCAL = O_T + FOLD_ELEMS;
    // half SLM: packed lower-triangular T_hi, T_lo [NTRI][256], plus per-warp 16x16 hi/lo staging (14.0 KiB at CK=64)
    static constexpr size_t O_THI = 0, O_TLO = (size_t) NTRI * 256, O_STAGE = O_TLO + (size_t) NTRI * 256,
                            H_LOCAL = O_STAGE + (size_t) NW_P * 512;
    static constexpr size_t BYTES = F_LOCAL * sizeof(float) + H_LOCAL * sizeof(half);

    const float* h;
    const float* gate;
    const float* beta;
    half* w_hi;
    half* w_lo;
    float* u_buf;
    half* p_tri;
    float* sc;
    int64_t t0;
    int64_t T;
    bool grouped;
    sycl::local_accessor<float, 1> lm;
    sycl::local_accessor<half, 1> lh;

    static inline size_t fold_idx(int t, int i) {
        return t < FOLD_ROWS ? (size_t) t * FOLD_COLS + (size_t) i
                             : (size_t) (CK_W - 1 - t) * FOLD_COLS + (size_t) (CK_W - i);
    }

    [[sycl::reqd_work_group_size(NT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const int ch = (int) it.get_group(0) / HV, vh = (int) it.get_group(0) % HV;
        const int qh = grouped ? vh / VPK : vh % HK;
        const sycl::sub_group sg = it.get_sub_group();
        const int w = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int tid = (int) it.get_local_id(0);
        const int gid = lane >> 2, tig = lane & 3;
        const int64_t tb = t0 + (int64_t) ch * CK_W;

        // 1. Prefix sum of gate -> g, e = exp(g), f = exp(g_L - g), beta
        if (w == 0) {
            const bool ok0 = tb + lane < T;
            float g0 = ok0 ? gate[(tb + lane) * HV + vh] : 0.0f;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = sycl::shift_group_right(sg, g0, (uint32_t) o);
                if (lane >= o) g0 += u;
            }
            const float g31 = sycl::select_from_group(sg, g0, 31);
            float gl = g31;
            float* s = sc + ((size_t) ch * HV + (size_t) vh) * (size_t{2} * CK_W);
            if constexpr (CK_W == 64) {
                const bool ok1 = tb + 32 + lane < T;
                float g1 = ok1 ? gate[(tb + 32 + lane) * HV + vh] : 0.0f;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const float u = sycl::shift_group_right(sg, g1, (uint32_t) o);
                    if (lane >= o) g1 += u;
                }
                g1 += g31;
                gl = sycl::select_from_group(sg, g1, 31);
                const float bv1 = ok1 ? beta[(tb + 32 + lane) * HV + vh] : 0.0f;
                const float e1 = sycl::exp(g1);
                lm[O_G + (size_t) (32 + lane)] = g1;
                lm[O_B + (size_t) (32 + lane)] = bv1;
                lm[O_E + (size_t) (32 + lane)] = e1;
                s[32 + lane] = e1;
                s[CK_W + 32 + lane] = sycl::exp(gl - g1);
            }
            const float bv0 = ok0 ? beta[(tb + lane) * HV + vh] : 0.0f;
            const float e0 = sycl::exp(g0);
            lm[O_G + (size_t) lane] = g0;
            lm[O_B + (size_t) lane] = bv0;
            lm[O_E + (size_t) lane] = e0;
            s[lane] = e0;
            s[CK_W + lane] = sycl::exp(gl - g0);
        }
        sycl::group_barrier(it.get_group());

        // 2. Lower-triangular Gram products K.K^T (3-product hi/lo) and Q.K^T (single hi) -> folded A and packed P
        auto load_k = [&](const float* p0, bool o0, const float* p1, bool o1, int r0, uint32_t (&kh)[4],
                          uint32_t (&kl)[4]) {
            const int k0 = r0 + 2 * tig, k1 = k0 + 8;
            const sycl::float2 k00 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + (size_t) HK * S + k0)
                                        : sycl::float2(0.0f);
            const sycl::float2 k01 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + (size_t) HK * S + k0)
                                        : sycl::float2(0.0f);
            const sycl::float2 k10 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + (size_t) HK * S + k1)
                                        : sycl::float2(0.0f);
            const sycl::float2 k11 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + (size_t) HK * S + k1)
                                        : sycl::float2(0.0f);
            split_pack_h2(k00.x(), k00.y(), kh[0], &kl[0]);
            split_pack_h2(k01.x(), k01.y(), kh[1], &kl[1]);
            split_pack_h2(k10.x(), k10.y(), kh[2], &kl[2]);
            split_pack_h2(k11.x(), k11.y(), kh[3], &kl[3]);
        };
        auto load_q = [&](const float* p0, bool o0, const float* p1, bool o1, int r0, uint32_t (&qh_f)[4]) {
            const int k0 = r0 + 2 * tig, k1 = k0 + 8;
            const sycl::float2 q00 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + k0) : sycl::float2(0.0f);
            const sycl::float2 q01 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + k0) : sycl::float2(0.0f);
            const sycl::float2 q10 = o0 ? *reinterpret_cast<const sycl::float2*>(p0 + k1) : sycl::float2(0.0f);
            const sycl::float2 q11 = o1 ? *reinterpret_cast<const sycl::float2*>(p1 + k1) : sycl::float2(0.0f);
            qh_f[0] = pack_h2(half(q00.x()), half(q00.y()));
            qh_f[1] = pack_h2(half(q01.x()), half(q01.y()));
            qh_f[2] = pack_h2(half(q10.x()), half(q10.y()));
            qh_f[3] = pack_h2(half(q11.x()), half(q11.y()));
        };
        auto mma_sym = [&](float (&acc)[2][4], const uint32_t (&a)[4], const uint32_t (&b_as_a)[4]) {
            nv::mma_f16<false>(acc[0], a, b_as_a[0], b_as_a[2]);
            nv::mma_f16<false>(acc[1], a, b_as_a[1], b_as_a[3]);
        };
        half* pv = p_tri + ((size_t) ch * HV + (size_t) vh) * ((size_t) NTRI * 256);
        for (int b = w; b < NTRI; b += NW_P) {
            const int tb_i = kTriTb[b], ib_i = kTriIb[b];
            const int t_off = tb_i * 16, i_off = ib_i * 16;
            const bool ot0 = tb + t_off + gid < T, ot1 = tb + t_off + gid + 8 < T;
            const float* ht0 = h + (ot0 ? tb + t_off + gid : 0) * C + (int64_t) qh * S;
            const float* ht1 = h + (ot1 ? tb + t_off + gid + 8 : 0) * C + (int64_t) qh * S;
            const bool oi0 = tb + i_off + gid < T, oi1 = tb + i_off + gid + 8 < T;
            const float* hi0 = h + (oi0 ? tb + i_off + gid : 0) * C + (int64_t) qh * S;
            const float* hi1 = h + (oi1 ? tb + i_off + gid + 8 : 0) * C + (int64_t) qh * S;
            float kk[2][4] = {}, qk[2][4] = {};
#pragma unroll
            for (int r0 = 0; r0 < S; r0 += 16) {
                uint32_t kht[4], klt[4], qht[4];
                load_k(ht0, ot0, ht1, ot1, r0, kht, klt);
                load_q(ht0, ot0, ht1, ot1, r0, qht);
                if (ib_i == tb_i) {
                    mma_sym(kk, kht, kht);
                    mma_sym(kk, kht, klt);
                    mma_sym(kk, klt, kht);
                    mma_sym(qk, qht, kht);
                } else {
                    uint32_t khi[4], kli[4];
                    load_k(hi0, oi0, hi1, oi1, r0, khi, kli);
                    mma_sym(kk, kht, khi);
                    mma_sym(kk, kht, kli);
                    mma_sym(kk, klt, khi);
                    mma_sym(qk, qht, khi);
                }
            }
            half* pb = pv + (size_t) b * 256;
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int rt = gid + (e >> 1) * 8;
                    const int ci = hn * 8 + 2 * tig + (e & 1);
                    const int t = t_off + rt, i = i_off + ci;
                    if (i <= t) {
                        const float egt = sycl::exp(lm[O_G + (size_t) t] - lm[O_G + (size_t) i]);
                        lm[O_A + fold_idx(t, i)] = i < t ? lm[O_B + (size_t) t] * egt * kk[hn][e] : 0.0f;
                        pb[(size_t) (rt * 16 + ci)] = half(egt * qk[hn][e]);
                    } else {
                        pb[(size_t) (rt * 16 + ci)] = half(0.0f);
                    }
                }
            }
        }
        sycl::group_barrier(it.get_group());

        // 3. Parallel forward substitution for unit lower-triangular T = (I + A)^-1 in folded SLM (zero tc[] regs)
        if (tid < CK_W) {
            const int c = tid;
            lm[O_T + fold_idx(c, c)] = 1.0f;
            for (int t = c + 1; t < CK_W; ++t) {
                float v = 0.0f;
                for (int m = c; m < t; ++m)
                    v = sycl::fma(-lm[O_A + fold_idx(t, m)], lm[O_T + fold_idx(m, c)], v);
                lm[O_T + fold_idx(t, c)] = v;
            }
        }
        sycl::group_barrier(it.get_group());

        // Pack lower-triangular T into NTRI 16x16 FP16 hi/lo blocks for ldmatrix (upper-triangular tiles pruned)
        for (int idx = tid; idx < NTRI * 256; idx += NT) {
            const int b = idx >> 8, rt = (idx >> 4) & 15, ci = idx & 15;
            const int t = kTriTb[b] * 16 + rt, i = kTriIb[b] * 16 + ci;
            const float v = i <= t ? lm[O_T + fold_idx(t, i)] : 0.0f;
            const half hi = half(v);
            lh[O_THI + (size_t) idx] = hi;
            lh[O_TLO + (size_t) idx] = half(v - (float) hi);
        }
        sycl::group_barrier(it.get_group());

        // 4. Compute W = T (beta * e * K) -> FP16 hi/lo and U = T (beta * V) -> FP32 via 3-product hi/lo MMA
        half* lhp = at(lh, 0).get();
        half* stg_hi = lhp + O_STAGE + (size_t) w * 512;
        half* stg_lo = stg_hi + 256;
        const int a_row = ((lane >> 3) & 1) * 8 + (lane & 7), a_col = (lane >> 4) * 8;
        const int tr_t = ((lane >> 3) & 1) * 8 + (lane & 7), tr_r = (lane >> 4) * 8;
        const int stg_r = lane >> 1, stg_c = (lane & 1) * 8;
        half* whi_c = w_hi + ((size_t) ch * HV + (size_t) vh) * ((size_t) CK_W * S);
        half* wlo_c = w_lo + ((size_t) ch * HV + (size_t) vh) * ((size_t) CK_W * S);
        float* uc = u_buf + ((size_t) ch * HV + (size_t) vh) * ((size_t) CK_W * S);

        auto compute_wu = [&](bool is_u) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col_base = w * 32 + j * 16;
                float acc[MT][2][4] = {};
#pragma unroll
                for (int ib = 0; ib < MT; ++ib) {
                    const int tok = ib * 16 + stg_r;
                    const bool ok = tb + tok < T;
                    const float sc_tok = is_u ? lm[O_B + (size_t) tok] : (lm[O_B + (size_t) tok] * lm[O_E + (size_t) tok]);
                    const size_t h_off = is_u ? (size_t) (2 * HK * S + vh * S + col_base + stg_c)
                                              : (size_t) (HK * S + qh * S + col_base + stg_c);
                    sycl::float4 x0(0.0f), x1(0.0f);
                    if (ok) {
                        const float* hp = h + (size_t) (tb + tok) * C + h_off;
                        x0 = *reinterpret_cast<const sycl::float4*>(hp) * sc_tok;
                        x1 = *reinterpret_cast<const sycl::float4*>(hp + 4) * sc_tok;
                    }
                    const auto h0 = x0.template convert<half>(), h1 = x1.template convert<half>();
                    const auto l0 = (x0 - h0.template convert<float>()).template convert<half>();
                    const auto l1 = (x1 - h1.template convert<float>()).template convert<half>();
                    const size_t soff = (size_t) (stg_r * 16 + stg_c);
                    h0.store(0, at(lh, O_STAGE + (size_t) w * 512 + soff));
                    h1.store(0, at(lh, O_STAGE + (size_t) w * 512 + soff + 4));
                    l0.store(0, at(lh, O_STAGE + (size_t) w * 512 + 256 + soff));
                    l1.store(0, at(lh, O_STAGE + (size_t) w * 512 + 256 + soff + 4));
                    sycl::group_barrier(sg);
                    uint32_t bhi[4], blo[4];
                    ldsm4_trans(bhi, nv::smem_addr(stg_hi + (size_t) (tr_t * 16 + tr_r)));
                    ldsm4_trans(blo, nv::smem_addr(stg_lo + (size_t) (tr_t * 16 + tr_r)));
#pragma unroll
                    for (int tb_i = ib; tb_i < MT; ++tb_i) {
                        const int b = tri_blk(tb_i, ib);
                        uint32_t ahi[4], a_lo[4];
                        nv::ldsm4(ahi, nv::smem_addr(lhp + O_THI + (size_t) b * 256 + (size_t) (a_row * 16 + a_col)));
                        nv::ldsm4(a_lo, nv::smem_addr(lhp + O_TLO + (size_t) b * 256 + (size_t) (a_row * 16 + a_col)));
                        nv_mma16(acc[tb_i], ahi, bhi);
                        nv_mma16(acc[tb_i], ahi, blo);
                        nv_mma16(acc[tb_i], a_lo, bhi);
                    }
                    sycl::group_barrier(sg);
                }
#pragma unroll
                for (int tb_i = 0; tb_i < MT; ++tb_i) {
#pragma unroll
                    for (int hn = 0; hn < 2; ++hn) {
                        const int r0 = tb_i * 16 + gid, r1 = r0 + 8;
                        const int col = col_base + hn * 8 + 2 * tig;
                        if (is_u) {
                            *reinterpret_cast<sycl::float2*>(uc + (size_t) r0 * S + (size_t) col) =
                                sycl::float2(acc[tb_i][hn][0], acc[tb_i][hn][1]);
                            *reinterpret_cast<sycl::float2*>(uc + (size_t) r1 * S + (size_t) col) =
                                sycl::float2(acc[tb_i][hn][2], acc[tb_i][hn][3]);
                        } else {
                            uint32_t h0, l0, h1, l1;
                            split_pack_h2(acc[tb_i][hn][0], acc[tb_i][hn][1], h0, &l0);
                            split_pack_h2(acc[tb_i][hn][2], acc[tb_i][hn][3], h1, &l1);
                            *reinterpret_cast<uint32_t*>(whi_c + (size_t) r0 * S + (size_t) col) = h0;
                            *reinterpret_cast<uint32_t*>(wlo_c + (size_t) r0 * S + (size_t) col) = l0;
                            *reinterpret_cast<uint32_t*>(whi_c + (size_t) r1 * S + (size_t) col) = h1;
                            *reinterpret_cast<uint32_t*>(wlo_c + (size_t) r1 * S + (size_t) col) = l1;
                        }
                    }
                }
            }
        };
        compute_wu(false);
        compute_wu(true);
#else
        (void) it;
#endif
    }
};

// WY-promoted NVIDIA Tensor Core (sm_80+ PTX) scan for CK_W = 64 or 32:
// Uses precomputed W (FP16 hi/lo), U (FP32), and lower-triangular packed P_tri to compute:
//   Stage 1: D^T = U^T - S0^T W^T (3-product hi/lo; replaces X, Y, and D = T Y)
//   Stage 2: O^T = (S0^T Q^T) diag(e) + D^T P^T (upper-triangular P tiles pruned), fused NORM immediately retires qst
//   Stage 3: S^T = e_L S^T + (f D)^T K (3-product hi/lo via ldmatrix.trans)
// Two aliased [CK_W][KP] half buffers keep total SLM at 41.5 KiB for CK_W=64 (19.75 KiB for CK_W=32), fitting in 48 KiB.
template<int HK, int HV, int CK_W, int NWI, bool NORM>
struct GdnChunkScanWyNv {
    static_assert(CK_W == 32 || CK_W == 64, "WY PTX scan supports CK=32 or CK=64");
    static constexpr int TN = 16, SG = 32;
    static constexpr int NW = (S / TN) >> NWI, NT = NW * SG, CPW = NW * TN, NG = S / CPW;
    static constexpr int C = 2 * HK * S + HV * S, KT = S / 16, RT = S / 16, MT = CK_W / 16;
    static constexpr int NTRI = MT * (MT + 1) / 2;
    static constexpr size_t RS = (size_t) HV * S;
    // Two aliased [CK_W][KP] buffers (W_hi/W_lo -> Q_hi -> K_hi/K_lo) + packed lower-triangular P_tri [NTRI][256]
    static constexpr size_t O_BUF0 = 0, O_BUF1 = (size_t) CK_W * KP, O_SP = O_BUF1 + (size_t) CK_W * KP,
                            H_ALL = O_SP + (size_t) NTRI * 256;
    static constexpr size_t O_SE = 0, O_SF = CK_W, O_SN = O_SF + CK_W,
                            F_ALL = O_SN + (NORM ? (size_t) CK_W * NW : 0);
    static constexpr size_t BYTES = H_ALL * sizeof(half) + F_ALL * sizeof(float);
    static constexpr int K4 = CK_W * S / 4, P4 = NTRI * 256 / 4;
    static_assert(!NORM || NWI == 0, "the norm over all columns");

    float* state;
    const float* h;
    const half* w_hi;
    const half* w_lo;
    const float* u_buf;
    const half* p_tri;
    const float* sc;
    float* y;
    uint16_t* y16;
    const float* z;
    int64_t z_ld_elems;
    const float* gamma;
    float eps;
    bool silu;
    bool grouped;
    int64_t t0;
    int nch;
    int64_t T;
    sycl::local_accessor<half, 1> lh;
    sycl::local_accessor<float, 1> lf;

    [[sycl::reqd_work_group_size(NT), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const sycl::sub_group sg = it.get_sub_group();
        const int g = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
        const int tid = (int) it.get_local_id(0);
        const int vh = (int) it.get_group(0) / NG, cg = (int) it.get_group(0) % NG;
        const int qh = grouped ? vh / (HV / HK) : vh % HK;
        const int c0 = cg * CPW + g * TN;
        const int gid = lane >> 2, tig = lane & 3;
        const int col0 = c0 + gid, col1 = c0 + gid + 8;
        const int b_row = (lane >> 4) * 8 + (lane & 7), b_col = ((lane >> 3) & 1) * 8;
        const int tr_t = ((lane >> 3) & 1) * 8 + (lane & 7), tr_r = (lane >> 4) * 8;
        const half* lhp = at(lh, 0).get();

        // Load S^T: st[j][hn][e] = state[r = j*16 + hn*8 + 2*tig + (e&1)][vh][col = c0 + gid + (e>>1)*8]
        float* scol = state + (size_t) vh * S + (size_t) c0;
        float st[RT][2][4];
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = j * 16 + hn * 8 + 2 * tig + (e & 1);
                    const int cl = gid + (e >> 1) * 8;
                    st[j][hn][e] = scol[(size_t) r * RS + (size_t) cl];
                }

        const float osc = sycl::rsqrt((float) S);
        [[maybe_unused]] const float g_col0 = NORM ? gamma[col0] : 0.0f;
        [[maybe_unused]] const float g_col1 = NORM ? gamma[col1] : 0.0f;

        for (int ch = 0; ch < nch; ++ch) {
            const int64_t tb = t0 + (int64_t) ch * CK_W;
            const int n = (int) sycl::min((int64_t) CK_W, T - tb);
            const size_t ch_vh = (size_t) ch * HV + (size_t) vh;

            // Stage 1: W_hi -> O_BUF0, W_lo -> O_BUF1, packed P_tri -> O_SP, scalars (e, f) -> O_SE/O_SF
            const half* whc = w_hi + ch_vh * ((size_t) CK_W * S);
            const half* wlc = w_lo + ch_vh * ((size_t) CK_W * S);
            for (int p = tid; p < K4; p += NT) {
                const int t = p / (S / 4), r = (p % (S / 4)) * 4;
                const auto vh4 = *reinterpret_cast<const sycl::vec<half, 4>*>(whc + (size_t) p * 4);
                const auto vl4 = *reinterpret_cast<const sycl::vec<half, 4>*>(wlc + (size_t) p * 4);
                vh4.store(0, at(lh, O_BUF0 + (size_t) (t * KP + r)));
                vl4.store(0, at(lh, O_BUF1 + (size_t) (t * KP + r)));
            }
            const half* pc = p_tri + ch_vh * ((size_t) NTRI * 256);
            for (int p = tid; p < P4; p += NT) {
                const auto v4 = *reinterpret_cast<const sycl::vec<half, 4>*>(pc + (size_t) p * 4);
                v4.store(0, at(lh, O_SP + (size_t) p * 4));
            }
            for (int p = tid; p < 2 * CK_W; p += NT)
                lf[O_SE + (size_t) p] = sc[ch_vh * (size_t{2} * CK_W) + (size_t) p];
            sycl::group_barrier(it.get_group());   // (1) W_hi, W_lo, P_tri, scalars staged

            // (a1)-(b) D^T = U^T - S0^T W^T (3-product hi/lo)
            float dt[MT][2][4] = {};
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                uint32_t ahi[4], a_lo[4];
                acc_to_nv_a(st[kk], ahi, a_lo, [](float v, int, int) { return v; });
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t bwhi[4], bwlo[4];
                    nv::ldsm4(bwhi, nv::smem_addr(lhp + O_BUF0 + (size_t) ((mt * 16 + b_row) * KP + kk * 16 + b_col)));
                    nv::ldsm4(bwlo, nv::smem_addr(lhp + O_BUF1 + (size_t) ((mt * 16 + b_row) * KP + kk * 16 + b_col)));
                    nv_mma16(dt[mt], ahi, bwhi);
                    nv_mma16(dt[mt], ahi, bwlo);
                    nv_mma16(dt[mt], a_lo, bwhi);
                }
            }
            const float* uc = u_buf + ch_vh * ((size_t) CK_W * S);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int tok = mt * 16 + hn * 8 + 2 * tig + (e & 1);
                        const int col = (e & 2) ? col1 : col0;
                        const float uv = tok < n ? uc[(size_t) tok * S + (size_t) col] : 0.0f;
                        dt[mt][hn][e] = uv - dt[mt][hn][e];
                    }
            sycl::group_barrier(it.get_group());   // (2) W reads done

            // Stage 2: Q_hi -> O_BUF0
            for (int p = tid; p < K4; p += NT) {
                const int t = p / (S / 4), r = (p % (S / 4)) * 4;
                const int64_t tok = tb + t;
                sycl::float4 xq(0.0f);
                if (tok < T)
                    xq = *reinterpret_cast<const sycl::float4*>(h + tok * C + (int64_t) (qh * S + r));
                xq.template convert<half>().store(0, at(lh, O_BUF0 + (size_t) (t * KP + r)));
            }
            sycl::group_barrier(it.get_group());   // (3) Q_hi staged

            // (a2) (Q S0)^T = S0^T Q^T, (d)-(e) O^T = (Q S0)^T diag(e) + D^T P^T (upper-triangular P tiles pruned)
            float qst[MT][2][4] = {};
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                uint32_t ahi[4];
                acc_to_nv_a(st[kk], ahi, nullptr, [](float v, int, int) { return v; });
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t bq[4];
                    nv::ldsm4(bq, nv::smem_addr(lhp + O_BUF0 + (size_t) ((mt * 16 + b_row) * KP + kk * 16 + b_col)));
                    nv_mma16(qst[mt], ahi, bq);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        qst[mt][hn][e] *= lf[O_SE + (size_t) (mt * 16 + hn * 8 + 2 * tig + (e & 1))];
            {
                uint32_t ad[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    acc_to_nv_a(dt[mt], ad[mt], nullptr, [](float v, int, int) { return v; });
#pragma unroll
                for (int tb_i = 0; tb_i < MT; ++tb_i) {
#pragma unroll
                    for (int ib_i = 0; ib_i <= tb_i; ++ib_i) {
                        const int b = tri_blk(tb_i, ib_i);
                        uint32_t bp[4];
                        nv::ldsm4(bp, nv::smem_addr(lhp + O_SP + (size_t) b * 256 + (size_t) (b_row * 16 + b_col)));
                        nv_mma16(qst[tb_i], ad[ib_i], bp);
                    }
                }
            }
            // Scale outputs in-place in qst; reduce per-warp o^2 into O_SN (NORM) or write raw y
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const float o0 = qst[mt][hn][0] * osc, o1 = qst[mt][hn][1] * osc;
                    const float o2 = qst[mt][hn][2] * osc, o3 = qst[mt][hn][3] * osc;
                    const int tok0 = mt * 16 + hn * 8 + 2 * tig;
                    const int tok1 = tok0 + 1;
                    if constexpr (NORM) {
                        qst[mt][hn][0] = o0;
                        qst[mt][hn][1] = o1;
                        qst[mt][hn][2] = o2;
                        qst[mt][hn][3] = o3;
                        float p0 = o0 * o0 + o2 * o2;
                        float p1 = o1 * o1 + o3 * o3;
#pragma unroll
                        for (int m = 4; m < 32; m <<= 1) {
                            p0 += sycl::permute_group_by_xor(sg, p0, (uint32_t) m);
                            p1 += sycl::permute_group_by_xor(sg, p1, (uint32_t) m);
                        }
                        if (gid == 0) {
                            lf[O_SN + (size_t) (tok0 * NW + g)] = p0;
                            lf[O_SN + (size_t) (tok1 * NW + g)] = p1;
                        }
                    } else {
                        if (tok0 < n) {
                            y[(size_t) (tb + tok0) * RS + (size_t) vh * S + (size_t) col0] = o0;
                            y[(size_t) (tb + tok0) * RS + (size_t) vh * S + (size_t) col1] = o2;
                        }
                        if (tok1 < n) {
                            y[(size_t) (tb + tok1) * RS + (size_t) vh * S + (size_t) col0] = o1;
                            y[(size_t) (tb + tok1) * RS + (size_t) vh * S + (size_t) col1] = o3;
                        }
                    }
                }
            }
            sycl::group_barrier(it.get_group());   // (4) Q/P reads done and O_SN visible

            // Retire qst immediately in NORM mode before Stage 3 so peak register pressure stays bounded
            if constexpr (NORM) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                    for (int hn = 0; hn < 2; ++hn) {
                        const int tok0 = mt * 16 + hn * 8 + 2 * tig;
                        const int tok1 = tok0 + 1;
                        if (tok0 < n) {
                            float ss = 0.0f;
#pragma unroll
                            for (int w = 0; w < NW; ++w) ss += lf[O_SN + (size_t) (tok0 * NW + w)];
                            const float rs = sycl::rsqrt(ss * (1.0f / (float) S) + eps);
                            const size_t zrow = (size_t) (tb + tok0) * z_ld_elems + (size_t) vh * S;
                            const size_t yrow = (size_t) (tb + tok0) * RS + (size_t) vh * S;
                            const float z0 = z[zrow + (size_t) col0], z2 = z[zrow + (size_t) col1];
                            const float zg0 = silu ? z0 * sigm(z0) : sigm(z0);
                            const float zg2 = silu ? z2 * sigm(z2) : sigm(z2);
                            y16[yrow + (size_t) col0] = kernels::f16_gpu::f16_from_f32(qst[mt][hn][0] * rs * g_col0 * zg0);
                            y16[yrow + (size_t) col1] = kernels::f16_gpu::f16_from_f32(qst[mt][hn][2] * rs * g_col1 * zg2);
                        }
                        if (tok1 < n) {
                            float ss = 0.0f;
#pragma unroll
                            for (int w = 0; w < NW; ++w) ss += lf[O_SN + (size_t) (tok1 * NW + w)];
                            const float rs = sycl::rsqrt(ss * (1.0f / (float) S) + eps);
                            const size_t zrow = (size_t) (tb + tok1) * z_ld_elems + (size_t) vh * S;
                            const size_t yrow = (size_t) (tb + tok1) * RS + (size_t) vh * S;
                            const float z1 = z[zrow + (size_t) col0], z3 = z[zrow + (size_t) col1];
                            const float zg1 = silu ? z1 * sigm(z1) : sigm(z1);
                            const float zg3 = silu ? z3 * sigm(z3) : sigm(z3);
                            y16[yrow + (size_t) col0] = kernels::f16_gpu::f16_from_f32(qst[mt][hn][1] * rs * g_col0 * zg1);
                            y16[yrow + (size_t) col1] = kernels::f16_gpu::f16_from_f32(qst[mt][hn][3] * rs * g_col1 * zg3);
                        }
                    }
                }
            }

            // Stage 3: K_hi -> O_BUF0, K_lo -> O_BUF1 (single global read of K per chunk)
            for (int p = tid; p < K4; p += NT) {
                const int t = p / (S / 4), r = (p % (S / 4)) * 4;
                const int64_t tok = tb + t;
                sycl::float4 xk(0.0f);
                if (tok < T)
                    xk = *reinterpret_cast<const sycl::float4*>(h + tok * C + (int64_t) (HK * S + qh * S + r));
                const auto kh4 = xk.template convert<half>();
                const auto kl4 = (xk - kh4.template convert<float>()).template convert<half>();
                kh4.store(0, at(lh, O_BUF0 + (size_t) (t * KP + r)));
                kl4.store(0, at(lh, O_BUF1 + (size_t) (t * KP + r)));
            }
            sycl::group_barrier(it.get_group());   // (5) K_hi, K_lo staged

            // (f)-(g) S^T = e_L S^T + (f D)^T K via transposed ldmatrix on O_BUF0/O_BUF1 (3-product hi/lo)
            {
                uint32_t fdh[MT][4], fdl[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc_to_nv_a(dt[mt], fdh[mt], fdl[mt], [&](float v, int hn, int e) {
                        const int tok = mt * 16 + hn * 8 + 2 * tig + (e & 1);
                        return v * lf[O_SF + (size_t) tok];
                    });
                }
                const float el = lf[O_SE + CK_W - 1];
#pragma unroll
                for (int j = 0; j < RT; ++j) {
#pragma unroll
                    for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                        for (int e = 0; e < 4; ++e) st[j][hn][e] *= el;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        uint32_t kb_hi[4], kb_lo[4];
                        ldsm4_trans(kb_hi,
                                    nv::smem_addr(lhp + O_BUF0 + (size_t) ((mt * 16 + tr_t) * KP + j * 16 + tr_r)));
                        ldsm4_trans(kb_lo,
                                    nv::smem_addr(lhp + O_BUF1 + (size_t) ((mt * 16 + tr_t) * KP + j * 16 + tr_r)));
                        nv_mma16(st[j], fdh[mt], kb_hi);
                        nv_mma16(st[j], fdh[mt], kb_lo);
                        nv_mma16(st[j], fdl[mt], kb_hi);
                    }
                }
            }
            if (ch + 1 < nch) sycl::group_barrier(it.get_group());   // (6) K reads done before next chunk's Stage 1
        }

        // Write back state S from transposed registers S^T
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = j * 16 + hn * 8 + 2 * tig + (e & 1);
                    const int cl = gid + (e >> 1) * 8;
                    scol[(size_t) r * RS + (size_t) cl] = st[j][hn][e];
                }
#else
        (void) it;
#endif
    }
};

// Intel XMX devices use the CK=16 GdnChunkScan (kernels.cpp times it against GdnRecLane), NVIDIA sm_80+ uses
// GdnChunkScanNv (CK_TC=32 PTX mma.sync) and AMD RDNA4 uses REG_B.  No CK_TC=32 XMX scan:
// - one holding the state in accumulators beside its other tiles (24 live joint_matrix and more, ext_intel_packed B)
//   crashed IGC 2.41.16's translation (IgcOclTranslationCtx::Translate) on the B70;
// - one with at most 8 live accumulators (the state in plain registers, written as B tiles through local memory)
//   builds and runs there, but failed all 36 cases of gdn_chunk_parity (2026-12-02, cause not found; IGC gave it
//   8,960 bytes of private memory a work-item);
// - and the B70 takes token by token anyway: 1,024 tokens of Qwen3.8-27B's recurrence, 1,253 us against the CK=16
//   scan's 2,517 us (2026-12-02), so a CK=32 scan would have to run twice as fast as CK=16 to be taken.

enum class FastKind : uint8_t {
    None = 0,
    Rdna4 = 1,
    NvidiaPtx = 3,
    NvidiaPtxWy = 4,
};

// what a device takes for one shape: the path (attn::path's numbering), its fast specialization, its coordinate table
// (for generic joint_matrix fallback), and the forms that fit and build. Super-block scratch (tp/sc or WY W/U/P/sc)
// lives in PrefillVramBudget (BudgetSlot::AuxGdnChunk) and is acquired per run so it tracks VRAM limits and
// reclaim_optional.
struct ChunkDev {
    int path = -1;
    FastKind fast = FastKind::None;
    int ck = CK;
    uint16_t* coord = nullptr;
    std::vector<int> forms;
    bool norm = false;        // form 0 with the output norm fits as well
    bool norm_wy32 = false;   // form 3 (CK=32 WY when CK=64 WY is also present) with the output norm fits
    bool has_wy64 = false;
    bool has_wy32 = false;
};

constexpr uint64_t align256(uint64_t v) noexcept { return (v + 255ull) & ~255ull; }

uint64_t chunk_scratch_bytes(int64_t hv, int ck, int nb) noexcept {
    const uint64_t tp_b = align256((uint64_t) nb * (uint64_t) hv * 3ull * (uint64_t) ck * (uint64_t) ck * sizeof(half));
    const uint64_t sc_b = align256((uint64_t) nb * (uint64_t) hv * 3ull * (uint64_t) ck * sizeof(float));
    return tp_b + sc_b;
}

int max_nb_for_bytes(int64_t hv, int ck, uint64_t bytes, int nb_cap) noexcept {
    if (bytes == 0 || hv <= 0 || ck <= 0 || nb_cap <= 0) return 0;
    int lo = 0, hi = nb_cap;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (chunk_scratch_bytes(hv, ck, mid) <= bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

bool acquire_chunk_scratch(sycl::queue& q, int64_t hv, int ck, int64_t T, half*& tp, float*& sc, int& nb) {
    tp = nullptr;
    sc = nullptr;
    nb = 0;
    const int nb_cap = (ck == CK_TC) ? NB_MOST_TC : NB_MOST;
    const int want_nb = (int) std::min<int64_t>(nb_cap, std::max<int64_t>(1, (T + ck - 1) / ck));
    const uint64_t want_b = chunk_scratch_bytes(hv, ck, want_nb);
    const uint64_t min_b = chunk_scratch_bytes(hv, ck, 1);
    const int ord = core::Runtime::of_queue(q).ordinal();
    auto& budget = core::PrefillVramBudget::for_device(ord);
    const core::BudgetGrant grant = budget.acquire(core::BudgetSlot::AuxGdnChunk, want_b, min_b, 256, nullptr);
    if (!grant.ok()) return false;
    nb = max_nb_for_bytes(hv, ck, grant.bytes, want_nb);
    if (nb <= 0) return false;
    const uint64_t tp_b = align256((uint64_t) nb * (uint64_t) hv * 3ull * (uint64_t) ck * (uint64_t) ck * sizeof(half));
    auto* base = static_cast<uint8_t*>(grant.ptr);
    tp = reinterpret_cast<half*>(base);
    sc = reinterpret_cast<float*>(base + tp_b);
    return true;
}

struct WyScratch {
    half* w_hi = nullptr;
    half* w_lo = nullptr;
    float* u_buf = nullptr;
    half* p_tri = nullptr;
    float* sc = nullptr;
    int nb = 0;
};

uint64_t chunk_scratch_wy_bytes(int64_t hv, int ck, int nb) noexcept {
    const uint64_t mt = (uint64_t) (ck / 16);
    const uint64_t ntri = mt * (mt + 1) / 2;
    const uint64_t wh_b = align256((uint64_t) nb * (uint64_t) hv * (uint64_t) ck * (uint64_t) S * sizeof(half));
    const uint64_t u_b = align256((uint64_t) nb * (uint64_t) hv * (uint64_t) ck * (uint64_t) S * sizeof(float));
    const uint64_t p_b = align256((uint64_t) nb * (uint64_t) hv * ntri * 256ull * sizeof(half));
    const uint64_t sc_b = align256((uint64_t) nb * (uint64_t) hv * 2ull * (uint64_t) ck * sizeof(float));
    return 2ull * wh_b + u_b + p_b + sc_b;
}

int max_nb_for_wy_bytes(int64_t hv, int ck, uint64_t bytes, int nb_cap) noexcept {
    if (bytes == 0 || hv <= 0 || ck <= 0 || nb_cap <= 0) return 0;
    int lo = 0, hi = nb_cap;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (chunk_scratch_wy_bytes(hv, ck, mid) <= bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

bool acquire_chunk_scratch_wy(sycl::queue& q, int64_t hv, int ck, int64_t T, WyScratch& out) {
    out = {};
    const int nb_cap = (ck == CK_WY64) ? NB_MOST_WY64 : NB_MOST_TC;
    const int want_nb = (int) std::min<int64_t>(nb_cap, std::max<int64_t>(1, (T + ck - 1) / ck));
    const uint64_t want_b = chunk_scratch_wy_bytes(hv, ck, want_nb);
    const uint64_t min_b = chunk_scratch_wy_bytes(hv, ck, 1);
    const int ord = core::Runtime::of_queue(q).ordinal();
    auto& budget = core::PrefillVramBudget::for_device(ord);
    const core::BudgetGrant grant = budget.acquire(core::BudgetSlot::AuxGdnChunk, want_b, min_b, 256, nullptr);
    if (!grant.ok()) return false;
    out.nb = max_nb_for_wy_bytes(hv, ck, grant.bytes, want_nb);
    if (out.nb <= 0) return false;
    const uint64_t mt = (uint64_t) (ck / 16);
    const uint64_t ntri = mt * (mt + 1) / 2;
    const uint64_t wh_b = align256((uint64_t) out.nb * (uint64_t) hv * (uint64_t) ck * (uint64_t) S * sizeof(half));
    const uint64_t u_b = align256((uint64_t) out.nb * (uint64_t) hv * (uint64_t) ck * (uint64_t) S * sizeof(float));
    const uint64_t p_b = align256((uint64_t) out.nb * (uint64_t) hv * ntri * 256ull * sizeof(half));
    auto* base = static_cast<uint8_t*>(grant.ptr);
    out.w_hi = reinterpret_cast<half*>(base);
    out.w_lo = reinterpret_cast<half*>(base + wh_b);
    out.u_buf = reinterpret_cast<float*>(base + 2ull * wh_b);
    out.p_tri = reinterpret_cast<half*>(base + 2ull * wh_b + u_b);
    out.sc = reinterpret_cast<float*>(base + 2ull * wh_b + u_b + p_b);
    return true;
}

template<typename K>
bool kernel_fits(sycl::queue& q, int label_form, const char* kind_name) {
    const sycl::device d = q.get_device();
    if (K::BYTES > d.get_info<sycl::info::device::local_mem_size>() ||
        (size_t) K::NT > d.get_info<sycl::info::device::max_work_group_size>())
        return false;
    try {   // the large register file and the shapes are compiled when first asked: a device that refuses says so here
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<K>()});
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the chunked DeltaNet %s (form %d) does not build on this GPU (%s)\n",
                     kind_name, label_form, e.what());
        return false;
    }
    return true;
}

template<typename Pr>
bool prep_fits(sycl::queue& q, size_t bytes, size_t nt, const char* kind_name) {
    const sycl::device d = q.get_device();
    if (bytes > d.get_info<sycl::info::device::local_mem_size>() ||
        nt > d.get_info<sycl::info::device::max_work_group_size>())
        return false;
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<Pr>()});
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the chunked DeltaNet %s prep does not build on this GPU (%s)\n", kind_name,
                     e.what());
        return false;
    }
    return true;
}

// the coordinate table of path P's accumulator tiles, or null when the probe does not give each element once; also
// reports whether each lane holds column `lane`, rows 0..TM-1 in order (Intel XMX fast-path invariant).
template<int P>
uint16_t* probe(sycl::queue& q, bool& col_linear) {
    col_linear = false;
    using K = GdnChunkProbe<P>;
    constexpr int n = K::SG * K::NE;
    const int ord = core::Runtime::of_queue(q).ordinal();
    uint16_t* dev = nullptr;
    {
        const core::OnDevice on(ord);
        dev = static_cast<uint16_t*>(gpu::alloc_device((size_t) n * sizeof(uint16_t)));
    }
    if (dev == nullptr) return nullptr;
    std::vector<uint16_t> host(n, 0xffff);
    try {
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>(K::SG, K::SG),
                            K{dev, sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::TM * K::TN), hd)});
        });
        q.copy(dev, host.data(), n).wait();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the chunked DeltaNet scan's tile probe failed (%s)\n", e.what());
        const core::OnDevice on(ord);
        gpu::free(dev);
        return nullptr;
    }
    std::vector<int> seen((size_t) K::TM * K::TN, 0);
    bool ok = true;
    for (uint16_t w : host) {
        const int r = w >> 8, c = w & 0xff;
        if (r >= K::TM || c >= K::TN || seen[(size_t) r * K::TN + (size_t) c]++ != 0) ok = false;
    }
    if (!ok) {
        const core::OnDevice on(ord);
        gpu::free(dev);
        return nullptr;
    }
    bool lin = (K::TM == 8 && K::TN == K::SG && K::NE == 8);
    for (int l = 0; l < K::SG && lin; ++l)
        for (int i = 0; i < K::NE && lin; ++i)
            if (host[(size_t) l * K::NE + (size_t) i] != (uint16_t) ((i << 8) | l)) lin = false;
    col_linear = lin;
    return dev;
}

template<int HK, int HV, int P, bool REG_B>
void fit_forms_generic(sycl::queue& q, ChunkDev& r) {
    if (kernel_fits<GdnChunkScan<HK, HV, P, 0, false, REG_B>>(q, 0, "scan")) {
        r.forms.push_back(0);
        r.norm = kernel_fits<GdnChunkScan<HK, HV, P, 0, true, REG_B>>(q, 0, "scan+norm");
    }
    if (kernel_fits<GdnChunkScan<HK, HV, P, 1, false, REG_B>>(q, 1, "scan")) r.forms.push_back(1);
    if (kernel_fits<GdnChunkScan<HK, HV, P, 2, false, REG_B>>(q, 2, "scan")) r.forms.push_back(2);
}

template<int HK, int HV>
void fit_forms_nv(sycl::queue& q, ChunkDev& r) {
    using Pr = GdnChunkPrepNv<HK, HV>;
    if (!prep_fits<Pr>(q, Pr::LOCAL * sizeof(float), (size_t) Pr::NT, "PTX")) return;
    if (kernel_fits<GdnChunkScanNv<HK, HV, 0, false>>(q, 0, "PTX scan")) {
        r.forms.push_back(0);
        r.norm = kernel_fits<GdnChunkScanNv<HK, HV, 0, true>>(q, 0, "PTX scan+norm");
    }
    if (kernel_fits<GdnChunkScanNv<HK, HV, 1, false>>(q, 1, "PTX scan")) r.forms.push_back(1);
    if (kernel_fits<GdnChunkScanNv<HK, HV, 2, false>>(q, 2, "PTX scan")) r.forms.push_back(2);
}

template<int HK, int HV>
void fit_forms_nv_wy(sycl::queue& q, ChunkDev& r) {
    using Pr64 = GdnChunkPrepWyNv<HK, HV, CK_WY64>;
    if (prep_fits<Pr64>(q, Pr64::BYTES, (size_t) Pr64::NT, "PTX WY64")) {
        if (kernel_fits<GdnChunkScanWyNv<HK, HV, CK_WY64, 0, false>>(q, 0, "PTX WY64 scan")) {
            r.has_wy64 = true;
            r.forms.push_back(0);
            r.norm = kernel_fits<GdnChunkScanWyNv<HK, HV, CK_WY64, 0, true>>(q, 0, "PTX WY64 scan+norm");
        }
        if (kernel_fits<GdnChunkScanWyNv<HK, HV, CK_WY64, 1, false>>(q, 1, "PTX WY64 scan")) {
            r.has_wy64 = true;
            r.forms.push_back(1);
        }
        if (kernel_fits<GdnChunkScanWyNv<HK, HV, CK_WY64, 2, false>>(q, 2, "PTX WY64 scan")) {
            r.has_wy64 = true;
            r.forms.push_back(2);
        }
    }
    using Pr32 = GdnChunkPrepWyNv<HK, HV, CK_TC>;
    if (prep_fits<Pr32>(q, Pr32::BYTES, (size_t) Pr32::NT, "PTX WY32")) {
        const int base = r.has_wy64 ? 3 : 0;
        if (kernel_fits<GdnChunkScanWyNv<HK, HV, CK_TC, 0, false>>(q, base, "PTX WY32 scan")) {
            r.has_wy32 = true;
            r.forms.push_back(base);
            const bool nrm = kernel_fits<GdnChunkScanWyNv<HK, HV, CK_TC, 0, true>>(q, base, "PTX WY32 scan+norm");
            if (r.has_wy64) r.norm_wy32 = nrm;
            else r.norm = nrm;
        }
        if (kernel_fits<GdnChunkScanWyNv<HK, HV, CK_TC, 1, false>>(q, base + 1, "PTX WY32 scan")) {
            r.has_wy32 = true;
            r.forms.push_back(base + 1);
        }
        if (kernel_fits<GdnChunkScanWyNv<HK, HV, CK_TC, 2, false>>(q, base + 2, "PTX WY32 scan")) {
            r.has_wy32 = true;
            r.forms.push_back(base + 2);
        }
    }
}

template<int HK, int HV>
const ChunkDev& chunk_dev(sycl::queue& q) {
    static core::PerDevice<ChunkDev> per_device;
    return per_device.get(q.get_device(), [&] {
        ChunkDev r;
        const sycl::device d = q.get_device();
        const int path = attn::path(d);
        const bool tc_on = gdn_chunk_tc_enabled();
        const bool gfx12 = path == 3 && kernels::xe::amd_wmma_gfx12(d);
        const bool nv_mma = tc_on && path == 2 && kernels::has_form(d, kernels::MatrixForm::mma_s8);
        std::string why = "no FP16 matrix engines this scan is written for, or XESTRATA_NO_XMX=1";

        // 1. Try specialized fast paths first (NVIDIA sm_80+ PTX WY CK=64/32 or legacy CK=32, RDNA4 WMMA REG_B)
        if (nv_mma) {
            if (gdn_wy64_enabled()) {
                fit_forms_nv_wy<HK, HV>(q, r);
                if (!r.forms.empty()) {
                    r.fast = FastKind::NvidiaPtxWy;
                    r.ck = r.has_wy64 ? CK_WY64 : CK_TC;
                }
            }
            if (r.forms.empty()) {
                fit_forms_nv<HK, HV>(q, r);
                if (!r.forms.empty()) {
                    r.fast = FastKind::NvidiaPtx;
                    r.ck = CK_TC;
                }
            }
        }
        bool col_linear = false;
        if (r.forms.empty() && path >= 0) {
            using Pr = GdnChunkPrep<HK, HV>;
            using PrW = GdnChunkPrepWmma<HK, HV>;
            const size_t pr_bytes = gfx12 ? PrW::LOCAL * sizeof(float) : Pr::LOCAL * sizeof(float);
            const size_t pr_nt = gfx12 ? (size_t) PrW::NT : (size_t) Pr::NT;
            why = "too little local memory or work-group size for the prep";
            if (pr_bytes <= d.get_info<sycl::info::device::local_mem_size>() &&
                pr_nt <= d.get_info<sycl::info::device::max_work_group_size>()) {
                r.coord = path == 0 ? probe<0>(q, col_linear)
                                    : path == 1 ? probe<1>(q, col_linear)
                                                : path == 2 ? probe<2>(q, col_linear)
                                                            : probe<3>(q, col_linear);
                why = "the matrix engines' accumulator tiles did not map one to one in the probe";
            }
        }
        if (r.forms.empty() && r.coord != nullptr) {
            (void) col_linear;
            if (r.forms.empty()) {
                r.ck = CK;
                switch (path) {
                case 0: fit_forms_generic<HK, HV, 0, false>(q, r); break;
                case 1: fit_forms_generic<HK, HV, 1, false>(q, r); break;
                case 2: fit_forms_generic<HK, HV, 2, false>(q, r); break;
                default:
                    if (gfx12) {
                        fit_forms_generic<HK, HV, 3, true>(q, r);
                        if (!r.forms.empty()) r.fast = FastKind::Rdna4;
                    } else {
                        fit_forms_generic<HK, HV, 3, false>(q, r);
                    }
                    break;
                }
            }
            if (r.forms.empty()) why = "too little local memory or work-group size, or the kernels did not build";
        }
        int probe_nb = 0;
        if (!r.forms.empty()) {
            const int64_t warm_tokens = (int64_t) r.ck * 16;
            bool ok_scratch = false;
            if (r.fast == FastKind::NvidiaPtxWy) {
                WyScratch ws;
                ok_scratch = acquire_chunk_scratch_wy(q, HV, r.ck, warm_tokens, ws);
                probe_nb = ws.nb;
            } else {
                half* tp = nullptr;
                float* sc = nullptr;
                ok_scratch = acquire_chunk_scratch(q, HV, r.ck, warm_tokens, tp, sc, probe_nb);
            }
            if (!ok_scratch) {
                r.forms.clear();
                why = "no room in PrefillVramBudget (AuxGdnChunk) for its scratch";
            }
        }
        if (!r.forms.empty()) {
            r.path = path;
            const char* mode_tag = r.fast == FastKind::NvidiaPtxWy
                                       ? (r.has_wy64 && r.has_wy32 ? "PTX WY, CK=64+32"
                                                                   : r.has_wy64 ? "PTX WY, CK=64" : "PTX WY, CK=32")
                                   : r.fast == FastKind::NvidiaPtx ? "PTX TC, CK=32"
                                   : r.fast == FastKind::Rdna4     ? "WMMA REG_B, CK=16"
                                                                   : "generic, CK=16";
            std::fprintf(stderr, "xestrata: the chunked DeltaNet scan can run here (%s, %d forms, >=%d-token blocks)\n",
                         mode_tag, (int) r.forms.size(), probe_nb * r.ck);
        } else {
            std::fprintf(stderr, "xestrata: the chunked DeltaNet scan is not on this GPU (%s)\n", why.c_str());
        }
        return r;
    });
}

template<int HK, int HV, int P, int NWI, bool NORM, bool REG_B>
void launch_scan_generic(sycl::queue& q, const ChunkDev& dv, half* tp, float* sc, float* state, const float* h,
                         float* y, const GdnChunkNorm* nm, int64_t t0, int nch, int64_t T, bool grouped) {
    using K = GdnChunkScan<HK, HV, P, NWI, NORM, REG_B>;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) HV * K::NG * K::NT, (size_t) K::NT),
                        K{state, h, tp, sc, y, NORM ? nm->y16 : nullptr, NORM ? nm->z : nullptr,
                          NORM && nm->z_ld_elems > 0 ? nm->z_ld_elems : 128ll * HV,
                          NORM ? nm->gamma : nullptr, NORM ? nm->eps : 0.0f, NORM && nm->silu, grouped, dv.coord, t0,
                          nch, T, sycl::local_accessor<half, 1>(sycl::range<1>(K::H_ALL), hd),
                          sycl::local_accessor<float, 1>(sycl::range<1>(K::F_ALL), hd)});
    });
}

template<int HK, int HV, int NWI, bool NORM>
void launch_scan_nv(sycl::queue& q, half* tp, float* sc, float* state, const float* h, float* y,
                    const GdnChunkNorm* nm, int64_t t0, int nch, int64_t T, bool grouped) {
    using K = GdnChunkScanNv<HK, HV, NWI, NORM>;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) HV * K::NG * K::NT, (size_t) K::NT),
                        K{state, h, tp, sc, y, NORM ? nm->y16 : nullptr, NORM ? nm->z : nullptr,
                          NORM && nm->z_ld_elems > 0 ? nm->z_ld_elems : 128ll * HV,
                          NORM ? nm->gamma : nullptr, NORM ? nm->eps : 0.0f, NORM && nm->silu, grouped, t0, nch, T,
                          sycl::local_accessor<half, 1>(sycl::range<1>(K::H_ALL), hd),
                          sycl::local_accessor<float, 1>(sycl::range<1>(K::F_ALL), hd)});
    });
}

template<int HK, int HV, int CK_W, int NWI, bool NORM>
void launch_scan_nv_wy(sycl::queue& q, const WyScratch& ws, float* state, const float* h, float* y,
                       const GdnChunkNorm* nm, int64_t t0, int nch, int64_t T, bool grouped) {
    using K = GdnChunkScanWyNv<HK, HV, CK_W, NWI, NORM>;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) HV * K::NG * K::NT, (size_t) K::NT),
                        K{state, h, ws.w_hi, ws.w_lo, ws.u_buf, ws.p_tri, ws.sc, y, NORM ? nm->y16 : nullptr,
                          NORM ? nm->z : nullptr, NORM && nm->z_ld_elems > 0 ? nm->z_ld_elems : 128ll * HV,
                          NORM ? nm->gamma : nullptr, NORM ? nm->eps : 0.0f, NORM && nm->silu, grouped, t0, nch, T,
                          sycl::local_accessor<half, 1>(sycl::range<1>(K::H_ALL), hd),
                          sycl::local_accessor<float, 1>(sycl::range<1>(K::F_ALL), hd)});
    });
}

template<int HK, int HV, int CK_W>
bool run_nv_wy_ck(sycl::queue& q, const WyScratch& ws, int nwi, bool fused, float* state, const float* h,
                  const float* gate, const float* beta, float* y, const GdnChunkNorm* nm, int64_t T) {
    using Pr = GdnChunkPrepWyNv<HK, HV, CK_W>;
    const bool grouped = kernels::gdn_grouped_heads();
    const int64_t span = (int64_t) ws.nb * CK_W;
    for (int64_t t0 = 0; t0 < T; t0 += span) {
        const int nch = (int) ((std::min<int64_t>(span, T - t0) + CK_W - 1) / CK_W);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>((size_t) nch * HV * Pr::NT, Pr::NT),
                            Pr{h, gate, beta, ws.w_hi, ws.w_lo, ws.u_buf, ws.p_tri, ws.sc, t0, T, grouped,
                               sycl::local_accessor<float, 1>(sycl::range<1>(Pr::F_LOCAL), hd),
                               sycl::local_accessor<half, 1>(sycl::range<1>(Pr::H_LOCAL), hd)});
        });
        if (fused) launch_scan_nv_wy<HK, HV, CK_W, 0, true>(q, ws, state, h, y, nm, t0, nch, T, grouped);
        else if (nwi == 0) launch_scan_nv_wy<HK, HV, CK_W, 0, false>(q, ws, state, h, y, nm, t0, nch, T, grouped);
        else if (nwi == 1) launch_scan_nv_wy<HK, HV, CK_W, 1, false>(q, ws, state, h, y, nm, t0, nch, T, grouped);
        else launch_scan_nv_wy<HK, HV, CK_W, 2, false>(q, ws, state, h, y, nm, t0, nch, T, grouped);
    }
    return fused;
}

template<int HK, int HV>
bool run_nv_wy(sycl::queue& q, const ChunkDev& dv, int form, float* state, const float* h, const float* gate,
               const float* beta, float* y, const GdnChunkNorm* nm, int64_t T) {
    const bool use64 = dv.has_wy64 && form < 3;
    const int ck = use64 ? CK_WY64 : CK_TC;
    const int nwi = (dv.has_wy64 && form >= 3) ? (form - 3) : form;
    const bool norm_ok = (dv.has_wy64 && form >= 3) ? dv.norm_wy32 : dv.norm;
    const bool fused = nm != nullptr && nwi == 0 && norm_ok;
    WyScratch ws;
    if (!acquire_chunk_scratch_wy(q, HV, ck, T, ws))
        throw core::DeviceError("gdn_chunk_run: PrefillVramBudget (AuxGdnChunk) WY allocation failed");
    if (use64) return run_nv_wy_ck<HK, HV, CK_WY64>(q, ws, nwi, fused, state, h, gate, beta, y, nm, T);
    return run_nv_wy_ck<HK, HV, CK_TC>(q, ws, nwi, fused, state, h, gate, beta, y, nm, T);
}

template<int HK, int HV, int P, bool REG_B>
bool run_generic(sycl::queue& q, const ChunkDev& dv, half* tp, float* sc, int nb, int form, float* state,
                 const float* h, const float* gate, const float* beta, float* y, const GdnChunkNorm* nm, int64_t T) {
    using Pr = std::conditional_t<REG_B, GdnChunkPrepWmma<HK, HV>, GdnChunkPrep<HK, HV>>;
    const bool fused = nm != nullptr && form == 0 && dv.norm;
    const bool grouped = kernels::gdn_grouped_heads();
    const int64_t span = (int64_t) nb * CK;
    for (int64_t t0 = 0; t0 < T; t0 += span) {   // the queue is in order: a super-block's prep waits for the last scan
        const int nch = (int) ((std::min<int64_t>(span, T - t0) + CK - 1) / CK);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>((size_t) nch * HK * Pr::NT, Pr::NT),
                            Pr{h, gate, beta, tp, sc, t0, T, grouped,
                               sycl::local_accessor<float, 1>(sycl::range<1>(Pr::LOCAL), hd)});
        });
        if (fused) launch_scan_generic<HK, HV, P, 0, true, REG_B>(q, dv, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else if (form == 0)
            launch_scan_generic<HK, HV, P, 0, false, REG_B>(q, dv, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else if (form == 1)
            launch_scan_generic<HK, HV, P, 1, false, REG_B>(q, dv, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else launch_scan_generic<HK, HV, P, 2, false, REG_B>(q, dv, tp, sc, state, h, y, nm, t0, nch, T, grouped);
    }
    return fused;
}

template<int HK, int HV>
bool run_nv(sycl::queue& q, const ChunkDev& dv, half* tp, float* sc, int nb, int form, float* state, const float* h,
            const float* gate, const float* beta, float* y, const GdnChunkNorm* nm, int64_t T) {
    using Pr = GdnChunkPrepNv<HK, HV>;
    const bool fused = nm != nullptr && form == 0 && dv.norm;
    const bool grouped = kernels::gdn_grouped_heads();
    const int64_t span = (int64_t) nb * CK_TC;
    for (int64_t t0 = 0; t0 < T; t0 += span) {
        const int nch = (int) ((std::min<int64_t>(span, T - t0) + CK_TC - 1) / CK_TC);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>((size_t) nch * HK * Pr::NT, Pr::NT),
                            Pr{h, gate, beta, tp, sc, t0, T, grouped,
                               sycl::local_accessor<float, 1>(sycl::range<1>(Pr::LOCAL), hd)});
        });
        if (fused) launch_scan_nv<HK, HV, 0, true>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else if (form == 0) launch_scan_nv<HK, HV, 0, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else if (form == 1) launch_scan_nv<HK, HV, 1, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
        else launch_scan_nv<HK, HV, 2, false>(q, tp, sc, state, h, y, nm, t0, nch, T, grouped);
    }
    return fused;
}

template<int HK, int HV>
bool run_shape(sycl::queue& q, int form, float* state, const float* h, const float* gate, const float* beta, float* y,
               const GdnChunkNorm* nm, int64_t T) {
    const ChunkDev& dv = chunk_dev<HK, HV>(q);
    if (dv.fast == FastKind::NvidiaPtxWy)
        return run_nv_wy<HK, HV>(q, dv, form, state, h, gate, beta, y, nm, T);
    half* tp = nullptr;
    float* sc = nullptr;
    int nb = 0;
    if (!acquire_chunk_scratch(q, HV, dv.ck, T, tp, sc, nb))
        throw core::DeviceError("gdn_chunk_run: PrefillVramBudget (AuxGdnChunk) allocation failed");
    if (dv.fast == FastKind::NvidiaPtx) return run_nv<HK, HV>(q, dv, tp, sc, nb, form, state, h, gate, beta, y, nm, T);
    switch (dv.path) {
    case 0: return run_generic<HK, HV, 0, false>(q, dv, tp, sc, nb, form, state, h, gate, beta, y, nm, T);
    case 1: return run_generic<HK, HV, 1, false>(q, dv, tp, sc, nb, form, state, h, gate, beta, y, nm, T);
    case 2: return run_generic<HK, HV, 2, false>(q, dv, tp, sc, nb, form, state, h, gate, beta, y, nm, T);
    default:
        return dv.fast == FastKind::Rdna4
                   ? run_generic<HK, HV, 3, true>(q, dv, tp, sc, nb, form, state, h, gate, beta, y, nm, T)
                   : run_generic<HK, HV, 3, false>(q, dv, tp, sc, nb, form, state, h, gate, beta, y, nm, T);
    }
}

const std::vector<int> kNone;

}  // namespace

bool gdn_chunk_tc_enabled() {
    if (prefill_fp32_ref_enabled()) return false;
    static const bool on = [] { return strata::env_auto("GDN_CHUNK_TC") != 0; }();
    return on;
}

bool gdn_chunk_fast_available(const sycl::device& d) {
    if (kernels::has_form(d, kernels::MatrixForm::wmma)) return true;
    if (!gdn_chunk_tc_enabled()) return false;
    // Only devices with a fast matrix-core chunk scan (AMD WMMA REG_B or NVIDIA CK=32 PTX MMA) justify first-call
    // timing; Intel GPUs keep the generic CK=16 scan which is ~2x slower than GdnRecLane<16> on B70 (2,517 vs 1,253 us
    // at 1024 tokens), so skipping mode-2 timing avoids ~350 ms cold TTFT overhead.
    return attn::path(d) == 2 && kernels::has_form(d, kernels::MatrixForm::mma_s8);
}

bool gdn_chunk_prepare(sycl::queue& q, int64_t h_k, int64_t h_v, int64_t T) {
    if (T <= 0) return false;
    const ChunkDev* dv = nullptr;
    if (h_k == 16 && h_v == 48) dv = &chunk_dev<16, 48>(q);
    else if (h_k == 16 && h_v == 32) dv = &chunk_dev<16, 32>(q);
    else if (h_k == 16 && h_v == 16) dv = &chunk_dev<16, 16>(q);
    else return false;
    if (dv->forms.empty()) return false;
    if (dv->fast == FastKind::NvidiaPtxWy) {
        WyScratch ws;
        return acquire_chunk_scratch_wy(q, h_v, dv->ck, T, ws);
    }
    half* tp = nullptr;
    float* sc = nullptr;
    int nb = 0;
    return acquire_chunk_scratch(q, h_v, dv->ck, T, tp, sc, nb);
}

const std::vector<int>& gdn_chunk_forms(sycl::queue& q, int64_t h_k, int64_t h_v) {
    if (h_k == 16 && h_v == 48) return chunk_dev<16, 48>(q).forms;
    if (h_k == 16 && h_v == 32) return chunk_dev<16, 32>(q).forms;
    if (h_k == 16 && h_v == 16) return chunk_dev<16, 16>(q).forms;
    return kNone;
}

bool gdn_chunk_run(sycl::queue& q, int form, int64_t h_k, int64_t h_v, float* state, const float* h,
                   const float* gate, const float* beta, float* y, const GdnChunkNorm* norm, int64_t T) {
    if (T <= 0) return false;
    if (h_k == 16 && h_v == 48) return run_shape<16, 48>(q, form, state, h, gate, beta, y, norm, T);
    if (h_k == 16 && h_v == 32) return run_shape<16, 32>(q, form, state, h, gate, beta, y, norm, T);
    return run_shape<16, 16>(q, form, state, h, gate, beta, y, norm, T);
}

}  // namespace strata::prefill
