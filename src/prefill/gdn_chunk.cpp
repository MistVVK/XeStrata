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

#include "strata/core/per_device.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/gdn.hpp"
#include "../kernels/xe/attn_parts.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU prefill_gdn_chunk
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdio>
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
constexpr int CK = 16;          // tokens a chunk: T and P are one 16 x 16 tile each
constexpr int KP = S + 8;       // the k and q rows in local memory (halves)
constexpr int KTP = CK + 8;     // k^T's, T's and P's rows (halves)
constexpr int NB_MOST = 256;    // chunks a super-block (4096 tokens), halved while there is no room for its scratch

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

// what a device takes for one shape: the path (attn::path's numbering), its coordinate table, the forms that fit and
// build, and the scratch of a super-block
struct ChunkDev {
    int path = -1;
    bool gfx12 = false;   // RDNA4 WMMA: register-B scan (sub-32 KiB LDS) + WMMA prep
    uint16_t* coord = nullptr;
    std::vector<int> forms;
    bool norm = false;   // form 0 with the output norm fits as well
    half* tp = nullptr;
    float* sc = nullptr;
    int nb = 0;
};

template<int HK, int HV, int P, int NWI, bool NORM, bool REG_B>
bool form_fits(sycl::queue& q) {
    using K = GdnChunkScan<HK, HV, P, NWI, NORM, REG_B>;
    const sycl::device d = q.get_device();
    if (K::BYTES > d.get_info<sycl::info::device::local_mem_size>() ||
        (size_t) K::NT > d.get_info<sycl::info::device::max_work_group_size>())
        return false;
    try {   // the large register file and the shapes are compiled when first asked: a device that refuses says so here
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {d},
                                                                       {sycl::get_kernel_id<K>()});
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the chunked DeltaNet scan (form %d) does not build on this GPU (%s)\n", NWI,
                     e.what());
        return false;
    }
    return true;
}

// the coordinate table of path P's accumulator tiles, or null when the probe does not give each element once
template<int P>
uint16_t* probe(sycl::queue& q) {
    using K = GdnChunkProbe<P>;
    constexpr int n = K::SG * K::NE;
    uint16_t* dev = sycl::malloc_device<uint16_t>(n, q);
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
        sycl::free(dev, q);
        return nullptr;
    }
    std::vector<int> seen((size_t) K::TM * K::TN, 0);
    bool ok = true;
    for (uint16_t w : host) {
        const int r = w >> 8, c = w & 0xff;
        if (r >= K::TM || c >= K::TN || seen[(size_t) r * K::TN + (size_t) c]++ != 0) ok = false;
    }
    if (!ok) {
        sycl::free(dev, q);
        return nullptr;
    }
    return dev;
}

template<int HK, int HV, int P, bool REG_B>
void fit_forms(sycl::queue& q, ChunkDev& r) {
    if (form_fits<HK, HV, P, 0, false, REG_B>(q)) {
        r.forms.push_back(0);
        r.norm = form_fits<HK, HV, P, 0, true, REG_B>(q);
    }
    if (form_fits<HK, HV, P, 1, false, REG_B>(q)) r.forms.push_back(1);
    if (form_fits<HK, HV, P, 2, false, REG_B>(q)) r.forms.push_back(2);
}

template<int HK, int HV>
const ChunkDev& chunk_dev(sycl::queue& q) {
    static core::PerDevice<ChunkDev> per_device;
    return per_device.get(q.get_device(), [&] {
        ChunkDev r;
        const sycl::device d = q.get_device();
        const int path = attn::path(d);
        const bool gfx12 = path == 3 && kernels::xe::amd_wmma_gfx12(d);
        std::string why = "no FP16 matrix engines this scan is written for, or XESTRATA_NO_XMX=1";
        using Pr = GdnChunkPrep<HK, HV>;
        using PrW = GdnChunkPrepWmma<HK, HV>;
        const size_t pr_bytes = gfx12 ? PrW::LOCAL * sizeof(float) : Pr::LOCAL * sizeof(float);
        const size_t pr_nt = gfx12 ? (size_t) PrW::NT : (size_t) Pr::NT;
        if (path >= 0) {
            why = "too little local memory or work-group size for the prep";
            if (pr_bytes <= d.get_info<sycl::info::device::local_mem_size>() &&
                pr_nt <= d.get_info<sycl::info::device::max_work_group_size>()) {
                r.coord = path == 0 ? probe<0>(q) : path == 1 ? probe<1>(q) : path == 2 ? probe<2>(q) : probe<3>(q);
                why = "the matrix engines' accumulator tiles did not map one to one in the probe";
            }
        }
        if (r.coord != nullptr) {
            switch (path) {
            case 0: fit_forms<HK, HV, 0, false>(q, r); break;
            case 1: fit_forms<HK, HV, 1, false>(q, r); break;
            case 2: fit_forms<HK, HV, 2, false>(q, r); break;
            default:
                if (gfx12) fit_forms<HK, HV, 3, true>(q, r);
                else fit_forms<HK, HV, 3, false>(q, r);
                break;
            }
            if (r.forms.empty()) why = "too little local memory or work-group size, or the kernels did not build";
        }
        if (!r.forms.empty()) {
            // the scratch of NB_MOST chunks a super-block, halved down to 16 while the device has no room
            const size_t most = d.get_info<sycl::info::device::max_mem_alloc_size>();
            for (int nb = NB_MOST; nb >= 16 && r.tp == nullptr; nb /= 2) {
                const size_t ntp = (size_t) nb * HV * 3 * CK * CK, nsc = (size_t) nb * HV * 3 * CK;
                if (ntp * sizeof(half) > most) continue;
                try {
                    r.tp = sycl::malloc_device<half>(ntp, q);
                    r.sc = r.tp != nullptr ? sycl::malloc_device<float>(nsc, q) : nullptr;
                } catch (const sycl::exception&) {
                    r.sc = nullptr;
                }
                if (r.sc == nullptr && r.tp != nullptr) {
                    sycl::free(r.tp, q);
                    r.tp = nullptr;
                }
                if (r.tp != nullptr) r.nb = nb;
            }
            if (r.tp == nullptr) {
                r.forms.clear();
                why = "no room for its scratch";
            }
        }
        if (!r.forms.empty()) {
            r.path = path;
            r.gfx12 = gfx12;
            std::fprintf(stderr, "xestrata: the chunked DeltaNet scan can run here (%d forms, %d-token super-blocks)\n",
                         (int) r.forms.size(), r.nb * CK);
        } else {
            std::fprintf(stderr, "xestrata: the chunked DeltaNet scan is not on this GPU (%s)\n", why.c_str());
        }
        return r;
    });
}

template<int HK, int HV, int P, int NWI, bool NORM, bool REG_B>
void launch_scan(sycl::queue& q, const ChunkDev& dv, float* state, const float* h, float* y, const GdnChunkNorm* nm,
                 int64_t t0, int nch, int64_t T, bool grouped) {
    using K = GdnChunkScan<HK, HV, P, NWI, NORM, REG_B>;
    q.submit([&](sycl::handler& hd) {
        hd.parallel_for(sycl::nd_range<1>((size_t) HV * K::NG * K::NT, (size_t) K::NT),
                        K{state, h, dv.tp, dv.sc, y, NORM ? nm->y16 : nullptr, NORM ? nm->z : nullptr,
                          NORM && nm->z_ld_elems > 0 ? nm->z_ld_elems : 128ll * HV,
                          NORM ? nm->gamma : nullptr, NORM ? nm->eps : 0.0f, NORM && nm->silu, grouped, dv.coord, t0, nch, T,
                          sycl::local_accessor<half, 1>(sycl::range<1>(K::H_ALL), hd),
                          sycl::local_accessor<float, 1>(sycl::range<1>(K::F_ALL), hd)});
    });
}

template<int HK, int HV, int P, bool REG_B>
bool run(sycl::queue& q, const ChunkDev& dv, int form, float* state, const float* h, const float* gate,
         const float* beta, float* y, const GdnChunkNorm* nm, int64_t T) {
    using Pr = std::conditional_t<REG_B, GdnChunkPrepWmma<HK, HV>, GdnChunkPrep<HK, HV>>;
    const bool fused = nm != nullptr && form == 0 && dv.norm;
    const bool grouped = kernels::gdn_grouped_heads();
    const int64_t span = (int64_t) dv.nb * CK;
    for (int64_t t0 = 0; t0 < T; t0 += span) {   // the queue is in order: a super-block's prep waits for the last scan
        const int nch = (int) ((std::min<int64_t>(span, T - t0) + CK - 1) / CK);
        q.submit([&](sycl::handler& hd) {
            hd.parallel_for(sycl::nd_range<1>((size_t) nch * HK * Pr::NT, Pr::NT),
                            Pr{h, gate, beta, dv.tp, dv.sc, t0, T, grouped,
                               sycl::local_accessor<float, 1>(sycl::range<1>(Pr::LOCAL), hd)});
        });
        if (fused) launch_scan<HK, HV, P, 0, true, REG_B>(q, dv, state, h, y, nm, t0, nch, T, grouped);
        else if (form == 0) launch_scan<HK, HV, P, 0, false, REG_B>(q, dv, state, h, y, nm, t0, nch, T, grouped);
        else if (form == 1) launch_scan<HK, HV, P, 1, false, REG_B>(q, dv, state, h, y, nm, t0, nch, T, grouped);
        else launch_scan<HK, HV, P, 2, false, REG_B>(q, dv, state, h, y, nm, t0, nch, T, grouped);
    }
    return fused;
}

template<int HK, int HV>
bool run_shape(sycl::queue& q, int form, float* state, const float* h, const float* gate, const float* beta, float* y,
               const GdnChunkNorm* nm, int64_t T) {
    const ChunkDev& dv = chunk_dev<HK, HV>(q);
    switch (dv.path) {
    case 0: return run<HK, HV, 0, false>(q, dv, form, state, h, gate, beta, y, nm, T);
    case 1: return run<HK, HV, 1, false>(q, dv, form, state, h, gate, beta, y, nm, T);
    case 2: return run<HK, HV, 2, false>(q, dv, form, state, h, gate, beta, y, nm, T);
    default:
        return dv.gfx12 ? run<HK, HV, 3, true>(q, dv, form, state, h, gate, beta, y, nm, T)
                        : run<HK, HV, 3, false>(q, dv, form, state, h, gate, beta, y, nm, T);
    }
}

const std::vector<int> kNone;

}  // namespace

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
