// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/verify_kernels.cpp - the Xe port of Strata's src/kernels/cuda/verify_kernels.cu (see verify_kernels.hpp):
// the verify window's multi-token GDN kernels, the resident-expert plan, the flag waits on host-mapped memory, and
// the small gathers, copies and selections around them.
//
// The per-token arithmetic of each kernel is its single-token original's (fused_gdn, elementwise) with the same
// operation order, so a verify window reproduces plain decode.  The flag waits use the reading measured in
// the 2026-09-30-xe-doorbell record: a volatile read followed by a system-scope acquire fence.  gpu_stamp writes
// device-clock ticks, not the nanoseconds of CUDA's %globaltimer.
#include "strata/kernels/verify_kernels.hpp"
#include "router_top10_token.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/resident_plan_mirror.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/probe_cache.hpp"
#include "device_caps.hpp"
#include "cuda_intrinsics.hpp"
#include "hadamard_device.hpp"
#include "strata/kernels/q8_act.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/timed_choice.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_verify_kernels
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

// sycl_ext_oneapi_clock is newer than some DPC++ releases (intel/llvm 6.2 lacks it): without it there is no stamp
#if __has_include(<sycl/ext/oneapi/experimental/clock.hpp>)
#include <sycl/ext/oneapi/experimental/clock.hpp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::kernels {

template <int WG> class TopProbKernel;   // asked for its work-group (work_group_upto_1024)

namespace {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;
constexpr int WARP = 32;

sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }
[[noreturn]] void fail(const std::string& what) { throw core::DeviceError(what); }
void done(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o > 0; o >>= 1) v += strata_shfl_xor(sg, v, o);
    return v;
}
// The q8_1 block of a sub-group's 32 values, lane l's value xi (quantize_q8_1's (Decode) quantizer, the same bytes)
inline void q8_1_store(const sycl::sub_group& sg, const float xi, uint8_t* block, const int lane) {
    q8act::q8_1_block(sg, xi, block, lane);
}
inline uint32_t read_host(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}

}  // namespace

namespace {
// The narrow form of a window's row copies: a window of up to kVerifyNarrowT rows passes the kernels the argument it
// always did (the wide form only past it)
using GdnRowCopiesNarrow = GdnRowCopiesN<kVerifyNarrowT>;
GdnRowCopiesNarrow narrow_copies(const GdnRowCopies& c) {
    GdnRowCopiesNarrow r;
    r.n = c.n;
    for (int t = 0; t < c.n && t < kVerifyNarrowT; ++t) r.p[t] = c.p[t];
    return r;
}

// COPIES: the rows' histories also to cp (the plain engine's drafts); its own instance, so the verify window's kernel
// is the one it was
template <bool COPIES, typename CP>
sycl::event gdn_conv_l2_launch(sycl::queue& q, const float* history, const float* qkv, const float* conv_w, float* h,
                               int C, int qk_heads, float eps, int n_tok, int t_begin, float* hist_out,
                               const CP cp) {
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(S / WARP), hd);
        hd.parallel_for(sycl::nd_range<2>({(size_t) n_tok, (size_t) C}, {1, S}),
                        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, S), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = t_begin + (int) it.get_group(0);
            const int tid = (int) it.get_local_id(1);
            const int c = (int) it.get_group(1) * S + tid;
            // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
            float win[3];
            for (int j = 0; j < 3; ++j) {
                const int src = t + j;   // index into [hist(3) | x...]
                win[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
            }
            const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
            const float sum = v0 * conv_w[(size_t) c * 4] + v1 * conv_w[c * 4 + 1] + v2 * conv_w[c * 4 + 2] + x * conv_w[c * 4 + 3];
            float y = sum / (1.0f + sycl::exp(-sum));
            if ((int) it.get_group(1) < qk_heads) {   // uniform over the work-group
                const float sq = warp_sum(sg, y * y);
                if ((tid & 31) == 0) part[tid >> 5] = sq;
                sycl::group_barrier(it.get_group());
                const float ss = part[0] + part[1] + part[2] + part[3];
                y *= sycl::rsqrt(ss + eps);
            }
            h[(size_t) t * C + c] = y;
            if (hist_out != nullptr) {   // the window keeps its one token: [h1, h2, x], gdn_conv_commit's n_keep 1
                float* ho = hist_out + (size_t) c * 3;
                ho[0] = v1;
                ho[1] = v2;
                ho[2] = x;
            }
            // the history after token t, beside the window's own; cp.n is the array's size at most (gdn_conv_l2_multi
            // checks it), so t < cp.n keeps to the array
            if constexpr (COPIES)
                if (t < cp.n && cp.p[t] != nullptr) {   // NOLINT(clang-analyzer-security.ArrayBound)
                    float* ho = cp.p[t] + (size_t) c * 3;
                    ho[0] = v1;
                    ho[1] = v2;
                    ho[2] = x;
                }
        });
    });
}
}  // namespace

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit,
                       const GdnRowCopies* copies) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0)) || (copies != nullptr && copies->n > kVerifyMaxT))
        fail("gdn_conv_l2_multi: invalid arguments");   // the kernel reads copies->p[t] for t < copies->n
    float* hist_out = commit ? const_cast<float*>(history) : nullptr;   // a work-item reads and writes its channel only
    auto& q = Q(stream);
    const auto e = copies != nullptr && copies->n > kVerifyNarrowT
                       ? gdn_conv_l2_launch<true>(q, history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin,
                                                  hist_out, *copies)
                   : copies != nullptr && copies->n > 0
                       ? gdn_conv_l2_launch<true>(q, history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin,
                                                  hist_out, narrow_copies(*copies))
                       : gdn_conv_l2_launch<false>(q, history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin,
                                                   hist_out, GdnRowCopiesNarrow{});
    done(stream, e, "gdn_conv_l2_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    const int C = channels;
    const auto e = Q(stream).parallel_for(sycl::range<1>((size_t) C), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        const int n = *n_keep;
        if (n <= 0) return;
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;   // the last three of [hist(3) | x_0..x_{n-1}]
            seq[j] = src < 3 ? history[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        history[(size_t) c * 3] = seq[0];
        history[c * 3 + 1] = seq[1];
        history[c * 3 + 2] = seq[2];
    });
    done(stream, e, "gdn_conv_commit");
}

namespace {
// gdn_conv_commit for `n_layers` layers in one launch (gdn_commit_layers)
void gdn_conv_commit_layers(float* hist0, int64_t hist_stride, const float* qkv0, int64_t qkv_stride, int channels,
                            int n_layers, const int32_t* n_keep, void* stream) {
    const int C = channels;
    const auto e = Q(stream).parallel_for(sycl::range<2>((size_t) n_layers, (size_t) C), [=](sycl::id<2> id) {
        const int c = (int) id[1];
        const int n = *n_keep;
        if (n <= 0) return;
        float* history = hist0 + (size_t) id[0] * (size_t) hist_stride;
        const float* qkv = qkv0 + (size_t) id[0] * (size_t) qkv_stride;
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;   // the last three of [hist(3) | x_0..x_{n-1}], as gdn_conv_commit
            seq[j] = src < 3 ? history[(size_t) c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        history[(size_t) c * 3] = seq[0];
        history[(size_t) c * 3 + 1] = seq[1];
        history[(size_t) c * 3 + 2] = seq[2];
    });
    done(stream, e, "gdn_conv_commit_layers");
}
}  // namespace

namespace {
// gdn_ab_multi for at most MAX_T tokens; EXACT: exactly MAX_T (the token loop fixed at compile time, upstream ae3b249f).
// A lane unpacks its eight BF16 weights once for all tokens; the FMA order is the same as before.
template <int MAX_T, bool EXACT, typename WT>
sycl::event gdn_ab_launch(sycl::queue& q, const float* x, const WT* w_alpha, const WT* w_beta,
                          const float* dt, const float* ssm_a, float* gate, float* beta, int n, int h_v, int T_arg) {
    // 4 sub-groups (128 lanes) per output row across 2 * h_v work-groups (384 warps for h_v=48 -> 6.6 warps/SM on
    // 58-SM GPUs) saturate DRAM bandwidth with 128-bit vector loads and deterministic 4-warp SLM reduction (bit-exact
    // between F32 and BF16 weights).
    constexpr int kWarps = 4;
    constexpr int kThreads = kWarps * WARP;
    const size_t groups = (size_t) h_v * 2;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>((size_t) kWarps * MAX_T), h);
        h.parallel_for(sycl::nd_range<1>(groups * kThreads, kThreads),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kThreads), sycl::reqd_sub_group_size(WARP)]] {
            const int T = EXACT ? MAX_T : T_arg;
            const sycl::sub_group sg = it.get_sub_group();
            const int row = (int) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int wid = lid / WARP;
            const int lane = (int) sg.get_local_linear_id();
            const bool is_beta = row >= h_v;
            const int r = is_beta ? row - h_v : row;
            const size_t q8_stride = std::is_same_v<WT, uint8_t> ? ((size_t) n + (size_t) (n / 32) * 2) : (size_t) n;
            const WT* wr = (is_beta ? w_beta : w_alpha) + (size_t) r * q8_stride;
            auto lo = [](uint32_t u) { return sycl::bit_cast<float>(u << 16); };
            auto hi = [](uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); };
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int j = lid; j < n / 8; j += kThreads) {
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if constexpr (std::is_same_v<WT, float>) {   // F32 weights (widened as the plain engine loads them)
                    const auto* wp = reinterpret_cast<const sycl::float4*>(wr + (size_t) j * 8);
                    const sycl::float4 a4 = wp[0], b4 = wp[1];
                    w0 = a4.x(); w1 = a4.y(); w2 = a4.z(); w3 = a4.w();
                    w4 = b4.x(); w5 = b4.y(); w6 = b4.z(); w7 = b4.w();
                } else if constexpr (std::is_same_v<WT, uint8_t>) {   // Q8_0 row-split weights
                    const sycl::uint2 q2 = *reinterpret_cast<const sycl::uint2*>(wr + (size_t) j * 8);
                    const uint16_t db = reinterpret_cast<const uint16_t*>(wr + n)[j / 4];
                    const float sc = (float) sycl::bit_cast<sycl::half>(db);
                    const uint32_t qx = q2.x(), qy = q2.y();
                    w0 = sc * (float) (int8_t) (qx & 255u);
                    w1 = sc * (float) (int8_t) ((qx >> 8u) & 255u);
                    w2 = sc * (float) (int8_t) ((qx >> 16u) & 255u);
                    w3 = sc * (float) (int8_t) (qx >> 24u);
                    w4 = sc * (float) (int8_t) (qy & 255u);
                    w5 = sc * (float) (int8_t) ((qy >> 8u) & 255u);
                    w6 = sc * (float) (int8_t) ((qy >> 16u) & 255u);
                    w7 = sc * (float) (int8_t) (qy >> 24u);
                } else {
                    const auto u = *reinterpret_cast<const sycl::uint4*>(reinterpret_cast<const uint32_t*>(wr) + (size_t) j * 4);
                    w0 = lo(u.x()); w1 = hi(u.x()); w2 = lo(u.y()); w3 = hi(u.y());
                    w4 = lo(u.z()); w5 = hi(u.z()); w6 = lo(u.w()); w7 = hi(u.w());
                }
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (!EXACT && t >= T) break;
                    const auto* xp = reinterpret_cast<const sycl::float4*>(x + (size_t) t * n + (size_t) j * 8);
                    const sycl::float4 xa0 = xp[0], xa1 = xp[1];
                    float a = acc[t];
                    a = sycl::fma(w0, xa0.x(), a); a = sycl::fma(w1, xa0.y(), a);
                    a = sycl::fma(w2, xa0.z(), a); a = sycl::fma(w3, xa0.w(), a);
                    a = sycl::fma(w4, xa1.x(), a); a = sycl::fma(w5, xa1.y(), a);
                    a = sycl::fma(w6, xa1.z(), a); a = sycl::fma(w7, xa1.w(), a);
                    acc[t] = a;
                }
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT && t >= T) break;
                const float s = warp_sum(sg, acc[t]);
                if (lane == 0) sh[(size_t) wid * MAX_T + t] = s;
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (!EXACT && t >= T) break;
                    const float a = (sh[t] + sh[MAX_T + t]) + (sh[2 * MAX_T + t] + sh[3 * MAX_T + t]);
                    if (is_beta) {
                        beta[(size_t) t * h_v + r] = 1.0f / (1.0f + sycl::exp(-a));
                    } else {
                        const float v = a + dt[r];
                        const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
                        gate[(size_t) t * h_v + r] = sp * ssm_a[r];
                    }
                }
            }
        });
    });
}
}  // namespace

namespace {
template <typename WT>
void gdn_ab_run(const float* x, const WT* w_alpha, const WT* w_beta, const float* dt, const float* ssm_a, float* gate,
                float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) fail("gdn_ab_multi: invalid arguments");
    auto& q = Q(stream);
    sycl::event e;
    switch (n_tok) {
        case 1: e = gdn_ab_launch<1, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2: e = gdn_ab_launch<2, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3: e = gdn_ab_launch<3, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4: e = gdn_ab_launch<4, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5: e = gdn_ab_launch<5, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6: e = gdn_ab_launch<6, true>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 7:
        case 8:
            e = gdn_ab_launch<kVerifyNarrowT, false>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
            break;
        default:   // a wide window: its first 8 rows and the rest, each by the 8-row instance (a 16-row instance's
                   // token loop is not unrolled, and each row's arithmetic is its own either way)
            gdn_ab_launch<kVerifyNarrowT, false>(q, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v,
                                                 kVerifyNarrowT);
            e = gdn_ab_launch<kVerifyNarrowT, false>(q, x + (size_t) kVerifyNarrowT * n_embd, w_alpha, w_beta, dt, ssm_a,
                                                     gate + (size_t) kVerifyNarrowT * h_v,
                                                     beta + (size_t) kVerifyNarrowT * h_v, n_embd, h_v,
                                                     n_tok - kVerifyNarrowT);
    }
    done(stream, e, "gdn_ab_multi");
}
}  // namespace

void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    gdn_ab_run(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, stream);
}

void gdn_ab_multi(const float* x, const float* w_alpha, const float* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    gdn_ab_run(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, stream);
}

void gdn_ab_multi(const float* x, const uint8_t* w_alpha, const uint8_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 32 != 0) fail("gdn_ab_multi(q8): n_embd must be a multiple of 32");
    gdn_ab_run(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, stream);
}

void gdn_conv_l2_and_ab_t1(float* history, const float* qkv, const float* conv_w, float* h, int channels,
                           int qk_heads, float eps, const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                           const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd, int h_v,
                           void* stream) {
    if (!history || !qkv || !conv_w || !h || !x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta ||
        channels % S != 0 || n_embd % 8 != 0 || h_v <= 0)
        fail("gdn_conv_l2_and_ab_t1: invalid arguments");
    constexpr int kWarps = 4;
    constexpr int kThreads = kWarps * WARP;   // == S == 128
    static_assert(kThreads == S);
    const int n_conv_wg = channels / S;
    const size_t total_wg = (size_t) n_conv_wg + (size_t) (2 * h_v);
    auto& q = Q(stream);
    const auto e = q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>(kWarps), hd);
        hd.parallel_for(sycl::nd_range<1>(total_wg * kThreads, kThreads),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kThreads), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int gid = (int) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int wid = lid >> 5;
            const int lane = (int) sg.get_local_linear_id();
            if (gid < n_conv_wg) {
                const int c = gid * S + lid;
                float* hc = history + (size_t) c * 3;
                const float v0 = hc[0], v1 = hc[1], v2 = hc[2], xv = qkv[c];
                const float sum = v0 * conv_w[(size_t) c * 4] + v1 * conv_w[(size_t) c * 4 + 1] +
                                  v2 * conv_w[(size_t) c * 4 + 2] + xv * conv_w[(size_t) c * 4 + 3];
                float y = sum / (1.0f + sycl::exp(-sum));
                if (gid < qk_heads) {
                    const float sq = warp_sum(sg, y * y);
                    if (lane == 0) sh[wid] = sq;
                    sycl::group_barrier(it.get_group());
                    const float ss = sh[0] + sh[1] + sh[2] + sh[3];
                    y *= sycl::rsqrt(ss + eps);
                }
                h[c] = y;
                hc[0] = v1;
                hc[1] = v2;
                hc[2] = xv;
                return;
            }
            const int row = gid - n_conv_wg;
            const bool is_beta = row >= h_v;
            const int r = is_beta ? row - h_v : row;
            const uint16_t* wr = (is_beta ? w_beta : w_alpha) + (size_t) r * n_embd;
            auto lo = [](uint32_t u) { return sycl::bit_cast<float>(u << 16); };
            auto hi = [](uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); };
            float acc = 0.0f;
            for (int j = lid; j < n_embd / 8; j += kThreads) {
                const auto u =
                    *reinterpret_cast<const sycl::uint4*>(reinterpret_cast<const uint32_t*>(wr) + (size_t) j * 4);
                const auto* xp = reinterpret_cast<const sycl::float4*>(x + (size_t) j * 8);
                const sycl::float4 xa0 = xp[0], xa1 = xp[1];
                acc = sycl::fma(lo(u.x()), xa0.x(), acc);
                acc = sycl::fma(hi(u.x()), xa0.y(), acc);
                acc = sycl::fma(lo(u.y()), xa0.z(), acc);
                acc = sycl::fma(hi(u.y()), xa0.w(), acc);
                acc = sycl::fma(lo(u.z()), xa1.x(), acc);
                acc = sycl::fma(hi(u.z()), xa1.y(), acc);
                acc = sycl::fma(lo(u.w()), xa1.z(), acc);
                acc = sycl::fma(hi(u.w()), xa1.w(), acc);
            }
            const float s = warp_sum(sg, acc);
            if (lane == 0) sh[wid] = s;
            sycl::group_barrier(it.get_group());
            if (lid == 0) {
                const float a = (sh[0] + sh[1]) + (sh[2] + sh[3]);
                if (is_beta) {
                    beta[r] = 1.0f / (1.0f + sycl::exp(-a));
                } else {
                    const float v = a + dt[r];
                    const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
                    gate[r] = sp * ssm_a[r];
                }
            }
        });
    });
    done(stream, e, "gdn_conv_l2_and_ab_t1");
}

namespace {
template <int MAX_T, bool EXACT, typename WT>
sycl::event gdn_conv_l2_and_ab_multi_launch(sycl::queue& q, const float* history, const float* qkv,
                                            const float* conv_w, float* h, int channels, int qk_heads, float eps,
                                            int n_tok_arg, int t_begin, const float* x, const WT* w_alpha,
                                            const WT* w_beta, const float* dt, const float* ssm_a, float* gate,
                                            float* beta, int n_embd, int h_v) {
    constexpr int kWarps = 4;
    constexpr int kThreads = kWarps * WARP;   // == S == 128
    static_assert(kThreads == S);
    const int n_ch_wg = channels / S;
    const int n_conv_wg = n_tok_arg * n_ch_wg;
    const size_t total_wg = (size_t) n_conv_wg + (size_t) (2 * h_v);
    return q.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sh(sycl::range<1>((size_t) kWarps * MAX_T), hd);
        hd.parallel_for(sycl::nd_range<1>(total_wg * kThreads, kThreads),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kThreads), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int gid = (int) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int wid = lid >> 5;
            const int lane = (int) sg.get_local_linear_id();
            if (gid < n_conv_wg) {
                const int dt_i = gid / n_ch_wg;
                const int ch_g = gid - dt_i * n_ch_wg;
                const int t = t_begin + dt_i;
                const int c = ch_g * S + lid;
                float win[3];
                for (int j = 0; j < 3; ++j) {
                    const int src = t + j;
                    win[j] = src < 3 ? history[(size_t) c * 3 + src] : qkv[(size_t) (src - 3) * channels + c];
                }
                const float xv = qkv[(size_t) t * channels + c];
                const float sum = win[0] * conv_w[(size_t) c * 4] + win[1] * conv_w[(size_t) c * 4 + 1] +
                                  win[2] * conv_w[(size_t) c * 4 + 2] + xv * conv_w[(size_t) c * 4 + 3];
                float y = sum / (1.0f + sycl::exp(-sum));
                if (ch_g < qk_heads) {
                    const float sq = warp_sum(sg, y * y);
                    if (lane == 0) sh[wid] = sq;
                    sycl::group_barrier(it.get_group());
                    const float ss = sh[0] + sh[1] + sh[2] + sh[3];
                    y *= sycl::rsqrt(ss + eps);
                }
                h[(size_t) t * channels + c] = y;
                return;
            }
            const int T = EXACT ? MAX_T : n_tok_arg;
            const int row = gid - n_conv_wg;
            const bool is_beta = row >= h_v;
            const int r = is_beta ? row - h_v : row;
            const size_t q8_stride =
                std::is_same_v<WT, uint8_t> ? ((size_t) n_embd + (size_t) (n_embd / 32) * 2) : (size_t) n_embd;
            const WT* wr = (is_beta ? w_beta : w_alpha) + (size_t) r * q8_stride;
            auto lo = [](uint32_t u) { return sycl::bit_cast<float>(u << 16); };
            auto hi = [](uint32_t u) { return sycl::bit_cast<float>(u & 0xffff0000u); };
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int j = lid; j < n_embd / 8; j += kThreads) {
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if constexpr (std::is_same_v<WT, uint8_t>) {
                    const sycl::uint2 q2 = *reinterpret_cast<const sycl::uint2*>(wr + (size_t) j * 8);
                    const uint16_t db = reinterpret_cast<const uint16_t*>(wr + n_embd)[j / 4];
                    const float sc = (float) sycl::bit_cast<sycl::half>(db);
                    const uint32_t qx = q2.x(), qy = q2.y();
                    w0 = sc * (float) (int8_t) (qx & 255u);
                    w1 = sc * (float) (int8_t) ((qx >> 8u) & 255u);
                    w2 = sc * (float) (int8_t) ((qx >> 16u) & 255u);
                    w3 = sc * (float) (int8_t) (qx >> 24u);
                    w4 = sc * (float) (int8_t) (qy & 255u);
                    w5 = sc * (float) (int8_t) ((qy >> 8u) & 255u);
                    w6 = sc * (float) (int8_t) ((qy >> 16u) & 255u);
                    w7 = sc * (float) (int8_t) (qy >> 24u);
                } else {
                    const auto u = *reinterpret_cast<const sycl::uint4*>(
                        reinterpret_cast<const uint32_t*>(wr) + (size_t) j * 4);
                    w0 = lo(u.x()); w1 = hi(u.x()); w2 = lo(u.y()); w3 = hi(u.y());
                    w4 = lo(u.z()); w5 = hi(u.z()); w6 = lo(u.w()); w7 = hi(u.w());
                }
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (!EXACT && t >= T) break;
                    const auto* xp =
                        reinterpret_cast<const sycl::float4*>(x + (size_t) t * n_embd + (size_t) j * 8);
                    const sycl::float4 xa0 = xp[0], xa1 = xp[1];
                    float a = acc[t];
                    a = sycl::fma(w0, xa0.x(), a); a = sycl::fma(w1, xa0.y(), a);
                    a = sycl::fma(w2, xa0.z(), a); a = sycl::fma(w3, xa0.w(), a);
                    a = sycl::fma(w4, xa1.x(), a); a = sycl::fma(w5, xa1.y(), a);
                    a = sycl::fma(w6, xa1.z(), a); a = sycl::fma(w7, xa1.w(), a);
                    acc[t] = a;
                }
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT && t >= T) break;
                const float s = warp_sum(sg, acc[t]);
                if (lane == 0) sh[(size_t) wid * MAX_T + t] = s;
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (!EXACT && t >= T) break;
                    const float a = (sh[t] + sh[MAX_T + t]) + (sh[2 * MAX_T + t] + sh[3 * MAX_T + t]);
                    if (is_beta) {
                        beta[(size_t) t * h_v + r] = 1.0f / (1.0f + sycl::exp(-a));
                    } else {
                        const float v = a + dt[r];
                        const float sp = v > 20.0f ? v : sycl::log1p(sycl::exp(v));
                        gate[(size_t) t * h_v + r] = sp * ssm_a[r];
                    }
                }
            }
        });
    });
}

template <typename WT>
void gdn_conv_l2_and_ab_multi_run(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                                  int qk_heads, float eps, int n_tok, int t_begin, const float* x, const WT* w_alpha,
                                  const WT* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta,
                                  int n_embd, int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || !x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta ||
        channels % S != 0 || n_embd % 8 != 0 || h_v <= 0 || n_tok < 1 || n_tok > kVerifyNarrowT)
        fail("gdn_conv_l2_and_ab_multi: invalid arguments");
    auto& q = Q(stream);
    sycl::event e;
    if (n_tok <= 4) {
        e = gdn_conv_l2_and_ab_multi_launch<4, false>(q, history, qkv, conv_w, h, channels, qk_heads, eps, n_tok,
                                                      t_begin, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v);
    } else {
        e = gdn_conv_l2_and_ab_multi_launch<kVerifyNarrowT, false>(q, history, qkv, conv_w, h, channels, qk_heads, eps,
                                                                   n_tok, t_begin, x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                   beta, n_embd, h_v);
    }
    done(stream, e, "gdn_conv_l2_and_ab_multi");
}
}  // namespace

void gdn_conv_l2_and_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                              int qk_heads, float eps, int n_tok, int t_begin, const float* x,
                              const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                              float* gate, float* beta, int n_embd, int h_v, void* stream) {
    gdn_conv_l2_and_ab_multi_run(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin, x, w_alpha, w_beta,
                                 dt, ssm_a, gate, beta, n_embd, h_v, stream);
}

void gdn_conv_l2_and_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                              int qk_heads, float eps, int n_tok, int t_begin, const float* x,
                              const uint8_t* w_alpha, const uint8_t* w_beta, const float* dt, const float* ssm_a,
                              float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (n_embd % 32 != 0) fail("gdn_conv_l2_and_ab_multi(q8): n_embd must be a multiple of 32");
    gdn_conv_l2_and_ab_multi_run(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, t_begin, x, w_alpha, w_beta,
                                 dt, ssm_a, gate, beta, n_embd, h_v, stream);
}

namespace {
// upstream e3c3d6ba: the recurrence with each head's 128 state columns over 4 work-groups of 32
// columns (128 work-items: the same (column, row group) work-items, each with the same 32 state rows), 4x the
// work-groups of the one-group-a-head kernel.  Every column's arithmetic is that kernel's; the output norm, which needs
// a head's 128 columns, follows in a second kernel: this one leaves the unnormalized output in y, and the norm sums
// the squares by the same sub-groups (columns 32w .. 32w+31, the same butterfly) in the same order.
constexpr int GS_COLS = 32;

inline float gdn_bf16_load(const uint16_t* p, size_t idx) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(p[idx]) << 16u);
}
inline void gdn_bf16_store(uint16_t* p, size_t idx, float v) noexcept {
    const uint32_t bits = sycl::bit_cast<uint32_t>(v);
    const uint32_t lsb = (bits >> 16u) & 1u;
    const uint32_t rounded = ((bits & 0x7fffffffu) > 0x7f800000u) ? (bits | 0x00400000u) : (bits + 0x7fffu + lsb);
    p[idx] = static_cast<uint16_t>(rounded >> 16u);
}

inline int8_t gdn_quant_i8(float x) noexcept {
    const float r = sycl::rint(x);
    const float c = sycl::fmin(sycl::fmax(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

inline float gdn_hq_pre(float val, int col_global, const GdnStepHadQuantV2& hq) noexcept {
    if (hq.fwht_block > 0) {
        if (hq.smooth_inv != nullptr) val *= hq.smooth_inv[col_global];
        if (hq.sign_u8 != nullptr) {
            const bool neg = ((hq.sign_u8[col_global >> 3] >> (col_global & 7)) & 1u) != 0u;
            if (neg) val = -val;
        }
    }
    return val;
}

template <int SG, class SlmBuf>
inline void gdn_hq_warp0_store_sg(const sycl::sub_group& sg, int lane, const SlmBuf& s_buf, int out_row, int head, int h_v,
                                  const GdnStepHadQuantV2& hq, float inv_sqrt_b) {
    constexpr int kNv = S / SG;
    constexpr float kInv127 = 1.0f / 127.0f;
    float v[kNv];
#pragma unroll
    for (int j = 0; j < kNv; ++j) v[j] = s_buf[j * SG + lane];
    if (hq.fwht_block == S) xe::hadamard_sub_group_block<S, SG>(sg, lane, v);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < kNv; ++j) {
        if (hq.fwht_block > 0) v[j] *= inv_sqrt_b;
        amax = sycl::fmax(amax, sycl::fabs(v[j]));
    }
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    const float sx = amax * kInv127;
    const float inv = (sx == 0.0f) ? 0.0f : (1.0f / sx);
    if (lane == 0) hq.xs[(size_t) out_row * (size_t) h_v + (size_t) head] = (sx == 0.0f) ? 0.0f : sx;
    int8_t* qr = hq.xq + ((size_t) out_row * (size_t) h_v + (size_t) head) * (size_t) S;
#pragma unroll
    for (int j = 0; j < kNv; ++j) {
        qr[j * SG + lane] = (sx == 0.0f) ? int8_t{0} : gdn_quant_i8(v[j] * inv);
    }
}

template <class SlmBuf>
inline void gdn_hq_warp0_store(const sycl::sub_group& sg, int lane, const SlmBuf& s_buf, int out_row, int head, int h_v,
                               const GdnStepHadQuantV2& hq, float inv_sqrt_b) {
    gdn_hq_warp0_store_sg<WARP>(sg, lane, s_buf, out_row, head, h_v, hq, inv_sqrt_b);
}

// High-occupancy T=1 SG=16 split-K GDN recurrence (RG=4, RPG=32, GS_COLS=32 -> 128 threads/WG = 8 SG-16 waves/WG):
// preserves exact RG=4 left-associative reduction order (bit-exact with T>1 split, form 0, and form 2) while cutting
// per-lane GRF footprint in half via SG=16 on Intel Xe2 without touching multi-token or CUDA/ROCm paths.
template <bool BF16_STATE>
struct GdnStepSplitT1Sg16Kernel {
    static constexpr int kRg = RG;         // 4
    static constexpr int kRpg = S / kRg;   // 32 rows/thread
    const float* state;
    float* state_wb;
    const float* hbuf;
    const float* gate;
    const float* beta;
    float* y;
    int h_k;
    int h_v;
    const int32_t* n_keep;
    int t_out_begin;
    bool grouped;
    sycl::local_accessor<sycl::float4, 1> sk;
    sycl::local_accessor<sycl::float4, 1> sq;
    sycl::local_accessor<float, 1> sv;
    sycl::local_accessor<float, 1> redk;
    sycl::local_accessor<float, 1> redo;

    [[sycl::reqd_work_group_size(GS_COLS * kRg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(16))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const int n = n_keep ? *n_keep : 1;
            if (n <= 0) return;
            const int grp = (int) it.get_group(0);
            const int head = grp / (S / GS_COLS), c0 = (grp % (S / GS_COLS)) * GS_COLS;
            const int tid = (int) it.get_local_id(0), lc = tid % GS_COLS, rg = tid / GS_COLS;
            const int col = c0 + lc;
            const int qh = grouped ? head / (h_v / h_k) : head % h_k;
            const int qk = S * h_k;
            float* const skf = reinterpret_cast<float*>(&sk[0]);
            float* const sqf = reinterpret_cast<float*>(&sq[0]);
            skf[tid] = hbuf[(size_t) (qk + qh * S + tid)];
            sqf[tid] = hbuf[(size_t) (qh * S + tid)];
            if (tid < GS_COLS) sv[tid] = hbuf[(size_t) (2 * qk + head * S + c0 + tid)];
            float s[kRpg];
            const size_t st_off =
                ((size_t) (rg * kRpg) * (size_t) h_v + (size_t) head) * (size_t) S + (size_t) col;
            const size_t row_stride = (size_t) h_v * (size_t) S;
            if constexpr (BF16_STATE) {
                const uint16_t* base16 = reinterpret_cast<const uint16_t*>(state) + st_off;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) s[r] = gdn_bf16_load(base16, (size_t) r * row_stride);
            } else {
                const float* base = state + st_off;
#pragma unroll
                for (int r = 0; r < kRpg; ++r) s[r] = base[(size_t) r * row_stride];
            }
            sycl::group_barrier(it.get_group());
            const float g = sycl::exp(gate[head]);
            const float bt = beta[head];
            const sycl::float4* kt = &sk[(size_t) (rg * kRpg) / 4];
            const sycl::float4* qt = &sq[(size_t) (rg * kRpg) / 4];
            sycl::float4 kk[kRpg / 4];
#pragma unroll
            for (int j = 0; j < kRpg / 4; ++j) kk[j] = kt[j];
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < kRpg; r += 4) {
                const sycl::float4 kr = kk[r / 4];
                kv = sycl::fma(s[r], kr.x(), kv);
                kv = sycl::fma(s[r + 1], kr.y(), kv);
                kv = sycl::fma(s[r + 2], kr.z(), kv);
                kv = sycl::fma(s[r + 3], kr.w(), kv);
            }
            redk[rg * GS_COLS + lc] = kv;
            sycl::group_barrier(it.get_group());
            const float kv_col = redk[lc] + redk[GS_COLS + lc] + redk[2 * GS_COLS + lc] + redk[3 * GS_COLS + lc];
            const float delta = (sv[lc] - g * kv_col) * bt;
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < kRpg; r += 4) {
                const sycl::float4 kr = kk[r / 4], qv = qt[r / 4];
                s[r] = sycl::fma(g, s[r], kr.x() * delta);
                o = sycl::fma(s[r], qv.x(), o);
                s[r + 1] = sycl::fma(g, s[r + 1], kr.y() * delta);
                o = sycl::fma(s[r + 1], qv.y(), o);
                s[r + 2] = sycl::fma(g, s[r + 2], kr.z() * delta);
                o = sycl::fma(s[r + 2], qv.z(), o);
                s[r + 3] = sycl::fma(g, s[r + 3], kr.w() * delta);
                o = sycl::fma(s[r + 3], qv.w(), o);
            }
            redo[rg * GS_COLS + lc] = o;
            sycl::group_barrier(it.get_group());
            if (rg == 0 && t_out_begin == 0) {
                const float o_col = redo[lc] + redo[GS_COLS + lc] + redo[2 * GS_COLS + lc] + redo[3 * GS_COLS + lc];
                y[(size_t) (head * S + col)] = o_col * sycl::rsqrt((float) S);
            }
            if (n_keep != nullptr) {
                if constexpr (BF16_STATE) {
                    uint16_t* wb16 = reinterpret_cast<uint16_t*>(state_wb) + st_off;
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) gdn_bf16_store(wb16, (size_t) r * row_stride, s[r]);
                } else {
                    float* wb = state_wb + st_off;
#pragma unroll
                    for (int r = 0; r < kRpg; ++r) wb[(size_t) r * row_stride] = s[r];
                }
            }
        }
    }
};

template <bool HQ>
struct GdnStepSplitNormSg16Kernel {
    float* y;
    const float* z;
    const float* gamma;
    float eps;
    int h_v;
    int T;
    const int32_t* n_keep;
    int t_out_begin;
    bool silu;
    GdnStepHadQuantV2 hq;
    float hq_inv_sqrt;
    sycl::local_accessor<float, 1> s_sq;
    sycl::local_accessor<float, 1> wsum;
    sycl::local_accessor<float, 1> s_hq;

    [[sycl::reqd_work_group_size(S), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(16))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int grp = (int) it.get_group(0), head = grp % h_v, t = grp / h_v + t_out_begin;
            const int col = (int) it.get_local_id(0);
            const int n = n_keep ? *n_keep : T;
            if (t >= n) return;
            const int value_dim = S * h_v;
            const int col_global = head * S + col;
            const size_t at = (size_t) t * value_dim + (size_t) col_global;
            const float oc = y[at];
            // Reproduce SG=32 warp_sum (o=16 then o=8,4,2,1) and left-associative wsum[0..3] bit-for-bit on SG=16.
            s_sq[col] = oc * oc;
            sycl::group_barrier(it.get_group());
            const int w32 = col >> 5;
            const int l32 = col & 31;
            if (l32 < 16) {
                float sq_part = s_sq[w32 * 32 + l32] + s_sq[w32 * 32 + l32 + 16];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) sq_part += strata_shfl_xor(sg, sq_part, o);
                if (l32 == 0) wsum[w32] = sq_part;
            }
            sycl::group_barrier(it.get_group());
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = sycl::rsqrt(ss / (float) S + eps);
            const float zz = z[at];
            const float gz = 1.0f / (1.0f + sycl::exp(-zz));
            const float out = oc * scale * gamma[col] * (silu ? zz * gz : gz);
            if (!HQ || hq.write_y) y[at] = out;
            if constexpr (HQ) {
                s_hq[col] = gdn_hq_pre(out, col_global, hq);
                sycl::group_barrier(it.get_group());
                if (col < 16)
                    gdn_hq_warp0_store_sg<16>(sg, col, s_hq, t - t_out_begin, head, h_v, hq, hq_inv_sqrt);
            }
        }
    }
};

template <bool BF16_STATE>
sycl::event gdn_step_split_t1_sg16(sycl::queue& q, float* state, const float* hbuf, int /*C*/, const float* gate,
                                   const float* beta, float* y, int h_k, int h_v, const int32_t* n_keep,
                                   int t_out_begin) {
    using K_t = GdnStepSplitT1Sg16Kernel<BF16_STATE>;
    float* const state_wb = state;
    return q.submit([&](sycl::handler& hd) {
        const bool grouped = gdn_grouped_heads();
        sycl::local_accessor<sycl::float4, 1> sk(sycl::range<1>(S / 4), hd), sq(sycl::range<1>(S / 4), hd);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(GS_COLS), hd),
            redk(sycl::range<1>((size_t) K_t::kRg * (size_t) GS_COLS), hd),
            redo(sycl::range<1>((size_t) K_t::kRg * (size_t) GS_COLS), hd);
        hd.parallel_for(
            sycl::nd_range<1>((size_t) h_v * (size_t) (S / GS_COLS) * (size_t) GS_COLS * (size_t) K_t::kRg,
                              (size_t) GS_COLS * (size_t) K_t::kRg),
            K_t{state, state_wb, hbuf, gate, beta, y, h_k, h_v, n_keep, t_out_begin, grouped, sk, sq, sv, redk, redo});
    });
}

// SNAP: the state after each of the first sn.n tokens also to sn.p[t] (the plain engine's drafts); its own instance, so
// the forms the verify window takes keep their registers (a copy in the prefetch form took the RTX 4070's 512
// work-items past the registers it has).
template <bool Q8, bool SNAP = false, typename CP = GdnRowCopiesNarrow, bool HQ = false, bool BF16_STATE = false>
sycl::event gdn_step_split(sycl::queue& q, float* state, const float* hbuf, int C, const float* gate, const float* beta,
                           const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
                           const int32_t* n_keep, int t_out_begin, uint8_t* y_q8_1,
                           const CP sn, GdnStepHadQuantV2 hq = {}, float hq_inv_sqrt = 1.0f,
                           const GdnPending* pend = nullptr) {
    // XeStrata-890M: every token's k, q, v (the group's columns), exp(gate) and beta staged in local memory before
    // the recurrence, with float4 k/q reads, one barrier per token (outputs reduced after the loop), and a separate
    // state_wb kernel argument so load addresses do not stay live across the recurrence; optional pending rows from
    // the previous deferred commit run on the state already in registers before this window's rows.
    const float *ph = pend ? pend->h : nullptr, *pg = pend ? pend->gate : nullptr, *pb = pend ? pend->beta : nullptr;
    const int32_t* pn = pend ? pend->n : nullptr;
    const int write_at = pend ? std::max(pend->write_at, 1) : 1;
    float* const state_wb = state;
    const bool use_sg16 = xe::has_sub_group(q.get_device(), 16);
    bool ran_t1_sg16 = false;
    if constexpr (!SNAP) {
        if (T == 1 && pend == nullptr && use_sg16) {
            gdn_step_split_t1_sg16<BF16_STATE>(q, state, hbuf, C, gate, beta, y, h_k, h_v, n_keep, t_out_begin);
            ran_t1_sg16 = true;
        }
    }
    if (!ran_t1_sg16) q.submit([&](sycl::handler& hd) {
        const bool grouped = gdn_grouped_heads();
        const size_t mt = (size_t) T;   // pending rows go through in chunks of T
        sycl::local_accessor<sycl::float4, 1> sk(sycl::range<1>(mt * (size_t) (S / 4)), hd),
            sq(sycl::range<1>(mt * (size_t) (S / 4)), hd);
        sycl::local_accessor<float, 1> sv(sycl::range<1>(mt * (size_t) GS_COLS), hd),
            sg(sycl::range<1>(2 * mt), hd),
            redk(sycl::range<1>(mt * (size_t) RG * (size_t) GS_COLS), hd),
            redo(sycl::range<1>(mt * (size_t) RG * (size_t) GS_COLS), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * (size_t) (S / GS_COLS) * (size_t) GS_COLS * (size_t) RG,
                                          (size_t) GS_COLS * (size_t) RG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(GS_COLS * RG)]] {
            const int grp = (int) it.get_group(0), head = grp / (S / GS_COLS), c0 = (grp % (S / GS_COLS)) * GS_COLS;
            const int tid = (int) it.get_local_id(0), lc = tid % GS_COLS, rg = tid / GS_COLS, col = c0 + lc;
            const int qh = grouped ? head / (h_v / h_k) : head % h_k;
            const int qk = S * h_k;
            const int value_dim = S * h_v;
            const int n = n_keep ? *n_keep : T;
            float s[RPG];
            const size_t st_off = ((size_t) (rg * RPG) * (size_t) h_v + (size_t) head) * (size_t) S + (size_t) col;
            const size_t row_stride = (size_t) h_v * (size_t) S;
            if constexpr (BF16_STATE) {
                const uint16_t* base16 = reinterpret_cast<const uint16_t*>(state) + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = gdn_bf16_load(base16, (size_t) r * row_stride);
            } else {
                float* base = state + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = base[(size_t) r * row_stride];
            }
            const int np = pn != nullptr ? *pn : 0;
            float* const skf = reinterpret_cast<float*>(&sk[0]);
            float* const sqf = reinterpret_cast<float*>(&sq[0]);
            for (int p0 = 0; p0 < np; p0 += (int) mt) {
                const int pc = sycl::min(np - p0, (int) mt);
                const float* pht = ph + (size_t) p0 * (size_t) C;
                for (int i = tid; i < pc * S; i += GS_COLS * RG)
                    skf[i] = pht[(size_t) (i / S) * (size_t) C + (size_t) (qk + qh * S + i % S)];
                for (int i = tid; i < pc * GS_COLS; i += GS_COLS * RG)
                    sv[i] = pht[(size_t) (i / GS_COLS) * (size_t) C + (size_t) (2 * qk + head * S + c0 + i % GS_COLS)];
                if (tid < pc) {
                    sg[(size_t) 2 * (size_t) tid] = sycl::exp(pg[(size_t) (p0 + tid) * (size_t) h_v + (size_t) head]);
                    sg[(size_t) 2 * (size_t) tid + 1u] = pb[(size_t) (p0 + tid) * (size_t) h_v + (size_t) head];
                }
                sycl::group_barrier(it.get_group());
                for (int t = 0; t < pc; ++t) {
                    const sycl::float4* kt = &sk[(size_t) (t * S + rg * RPG) / 4];
                    float* rk = &redk[(size_t) t * (size_t) RG * (size_t) GS_COLS];
                    const float g = sg[(size_t) 2 * (size_t) t];
                    sycl::float4 kk[RPG / 4];
                    #pragma unroll
                    for (int j = 0; j < RPG / 4; ++j) kk[j] = kt[j];
                    float kv = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < RPG; r += 4) {
                        const sycl::float4 kr = kk[r / 4];
                        kv = sycl::fma(s[r], kr.x(), kv); kv = sycl::fma(s[r + 1], kr.y(), kv);
                        kv = sycl::fma(s[r + 2], kr.z(), kv); kv = sycl::fma(s[r + 3], kr.w(), kv);
                    }
                    rk[rg * GS_COLS + lc] = kv;
                    sycl::group_barrier(it.get_group());
                    const float kv_col = rk[lc] + rk[GS_COLS + lc] + rk[2 * GS_COLS + lc] + rk[3 * GS_COLS + lc];
                    const float delta = (sv[t * GS_COLS + lc] - g * kv_col) * sg[2 * t + 1];
                    #pragma unroll
                    for (int r = 0; r < RPG; r += 4) {
                        const sycl::float4 kr = kk[r / 4];
                        s[r] = sycl::fma(g, s[r], kr.x() * delta);
                        s[r + 1] = sycl::fma(g, s[r + 1], kr.y() * delta);
                        s[r + 2] = sycl::fma(g, s[r + 2], kr.z() * delta);
                        s[r + 3] = sycl::fma(g, s[r + 3], kr.w() * delta);
                    }
                }
                sycl::group_barrier(it.get_group());   // next chunk or window staging reuses sk, sv, sg
            }
            if (np >= write_at && (n_keep == nullptr || n <= 0)) {
                if constexpr (BF16_STATE) {
                    uint16_t* wb16 = reinterpret_cast<uint16_t*>(state_wb) + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) gdn_bf16_store(wb16, (size_t) r * row_stride, s[r]);
                } else {
                    float* wb = state_wb + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) wb[(size_t) r * row_stride] = s[r];
                }
            }
            for (int i = tid; i < n * S; i += GS_COLS * RG) {
                const float* ht = hbuf + (size_t) (i / S) * (size_t) C;
                skf[i] = ht[(size_t) (qk + qh * S + i % S)];
                sqf[i] = ht[(size_t) (qh * S + i % S)];
            }
            for (int i = tid; i < n * GS_COLS; i += GS_COLS * RG)
                sv[i] = hbuf[(size_t) (i / GS_COLS) * (size_t) C + (size_t) (2 * qk + head * S + c0 + i % GS_COLS)];
            if (tid < n) {
                sg[(size_t) 2 * (size_t) tid] = sycl::exp(gate[(size_t) tid * (size_t) h_v + (size_t) head]);
                sg[(size_t) 2 * (size_t) tid + 1u] = beta[(size_t) tid * (size_t) h_v + (size_t) head];
            }
            sycl::group_barrier(it.get_group());
            for (int t = 0; t < n; ++t) {
                const sycl::float4* kt = &sk[(size_t) (t * S + rg * RPG) / 4];
                const sycl::float4* qt = &sq[(size_t) (t * S + rg * RPG) / 4];
                float* rk = &redk[(size_t) t * (size_t) RG * (size_t) GS_COLS];
                float* ro = &redo[(size_t) t * (size_t) RG * (size_t) GS_COLS];
                const float g = sg[(size_t) 2 * (size_t) t];
                sycl::float4 kk[RPG / 4];
                #pragma unroll
                for (int j = 0; j < RPG / 4; ++j) kk[j] = kt[j];
                float kv = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; r += 4) {
                    const sycl::float4 kr = kk[r / 4];
                    kv = sycl::fma(s[r], kr.x(), kv); kv = sycl::fma(s[r + 1], kr.y(), kv);
                    kv = sycl::fma(s[r + 2], kr.z(), kv); kv = sycl::fma(s[r + 3], kr.w(), kv);
                }
                rk[rg * GS_COLS + lc] = kv;
                sycl::group_barrier(it.get_group());
                const float kv_col = rk[lc] + rk[GS_COLS + lc] + rk[2 * GS_COLS + lc] + rk[3 * GS_COLS + lc];
                const float delta = (sv[t * GS_COLS + lc] - g * kv_col) * sg[2 * t + 1];
                float o = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; r += 4) {
                    const sycl::float4 kr = kk[r / 4], qv = qt[r / 4];
                    s[r] = sycl::fma(g, s[r], kr.x() * delta);
                    o = sycl::fma(s[r], qv.x(), o);
                    s[r + 1] = sycl::fma(g, s[r + 1], kr.y() * delta);
                    o = sycl::fma(s[r + 1], qv.y(), o);
                    s[r + 2] = sycl::fma(g, s[r + 2], kr.z() * delta);
                    o = sycl::fma(s[r + 2], qv.z(), o);
                    s[r + 3] = sycl::fma(g, s[r + 3], kr.w() * delta);
                    o = sycl::fma(s[r + 3], qv.w(), o);
                }
                if constexpr (SNAP)
                    if (t < sn.n && sn.p[t] != nullptr) {   // the state after token t, to go back to
                        if constexpr (BF16_STATE) {
                            uint16_t* d16 = reinterpret_cast<uint16_t*>(sn.p[t]) + st_off;
                            #pragma unroll
                            for (int r = 0; r < RPG; ++r) gdn_bf16_store(d16, (size_t) r * row_stride, s[r]);
                        } else {
                            float* d = sn.p[t] + st_off;
                            #pragma unroll
                            for (int r = 0; r < RPG; ++r) d[(size_t) r * row_stride] = s[r];
                        }
                    }
                ro[rg * GS_COLS + lc] = o;
            }
            // Outputs reduced after the loop behind one barrier: every row has its own slots in redo.
            sycl::group_barrier(it.get_group());
            if (rg == 0)
                for (int t = t_out_begin; t < n; ++t) {
                    const float* ro = &redo[(size_t) t * (size_t) RG * (size_t) GS_COLS];
                    y[(size_t) t * (size_t) value_dim + (size_t) (head * S + col)] =
                        (ro[lc] + ro[GS_COLS + lc] + ro[2 * GS_COLS + lc] + ro[3 * GS_COLS + lc]) * sycl::rsqrt((float) S);
                }
            if (n_keep != nullptr && n > 0) {
                if constexpr (BF16_STATE) {
                    uint16_t* wb16 = reinterpret_cast<uint16_t*>(state_wb) + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) gdn_bf16_store(wb16, (size_t) r * row_stride, s[r]);
                } else {
                    float* wb = state_wb + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) wb[(size_t) r * row_stride] = s[r];
                }
            }
        });
    });
    const int rows = T - t_out_begin;
    if (rows <= 0) return q.ext_oneapi_submit_barrier();
    if constexpr (!Q8) {
        if (use_sg16) {
            return q.submit([&](sycl::handler& hd) {
                const bool silu = gdn_silu_gate();
                sycl::local_accessor<float, 1> s_sq(sycl::range<1>(S), hd);
                sycl::local_accessor<float, 1> wsum(sycl::range<1>(S / WARP), hd);
                sycl::local_accessor<float, 1> s_hq(sycl::range<1>(HQ ? S : 1), hd);
                hd.parallel_for(
                    sycl::nd_range<1>((size_t) h_v * rows * S, S),
                    GdnStepSplitNormSg16Kernel<HQ>{y, z, gamma, eps, h_v, T, n_keep, t_out_begin, silu, hq, hq_inv_sqrt,
                                                   s_sq, wsum, s_hq});
            });
        }
    }
    // y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) a head and token, with the one-group kernel's sums
    return q.submit([&](sycl::handler& hd) {
        const bool silu = gdn_silu_gate();   // the closing norm's gate (gdn.hpp)
        sycl::local_accessor<float, 1> wsum(sycl::range<1>(S / WARP), hd);
        sycl::local_accessor<float, 1> s_hq(sycl::range<1>(HQ ? S : 1), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * rows * S, S),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(S), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int grp = (int) it.get_group(0), head = grp % h_v, t = grp / h_v + t_out_begin;
            const int col = (int) it.get_local_id(0);
            const int n = n_keep ? *n_keep : T;
            if (t >= n) return;   // the whole group
            const int value_dim = S * h_v;
            const int col_global = head * S + col;
            const size_t at = (size_t) t * value_dim + (size_t) col_global;
            const float oc = y[at];
            const float sq_part = warp_sum(sg, oc * oc);
            if ((col & 31) == 0) wsum[col >> 5] = sq_part;
            sycl::group_barrier(it.get_group());
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = sycl::rsqrt(ss / (float) S + eps);
            const float zz = z[at];
            const float gz = 1.0f / (1.0f + sycl::exp(-zz));
            const float out = oc * scale * gamma[col] * (silu ? zz * gz : gz);
            if (!HQ || hq.write_y) y[at] = out;
            if constexpr (Q8)
                q8_1_store(sg, out, y_q8_1 + ((size_t) (t - t_out_begin) * value_dim + (size_t) col_global) / 32 * 36,
                           col & 31);
            if constexpr (HQ) {
                s_hq[col] = gdn_hq_pre(out, col_global, hq);
                sycl::group_barrier(it.get_group());
                if (col < WARP) gdn_hq_warp0_store(sg, col, s_hq, t - t_out_begin, head, h_v, hq, hq_inv_sqrt);
            }
        });
    });
}
}  // namespace

namespace {
// upstream's gdn_step_commit_kernel: the commit's state only, without the outputs the window's forms also compute (the
// queries, the second reduction and its two barriers a token).  The split's work-items and the same state arithmetic in
// the same order, so the state is every form's bit for bit.
// `n_layers` layers in one launch (the commit's layers, upstream 6f3e3810): layer z's state at state + z * state_stride,
// its rows at hbuf + z * h_stride and gate|beta + z * gb_stride; each layer's work-groups as its own launch's.
template <bool BF16_STATE = false>
sycl::event gdn_state_commit(sycl::queue& q, float* state0, const float* hbuf0, int C, const float* gate0,
                             const float* beta0, int h_k, int h_v, const int32_t* n_keep, int n_layers = 1, int64_t state_stride = 0,
                             int64_t h_stride = 0, int64_t gb_stride = 0) {
    return q.submit([&](sycl::handler& hd) {
        const bool grouped = gdn_grouped_heads();
        sycl::local_accessor<float, 1> sk(sycl::range<1>(S), hd), red(sycl::range<1>((size_t) RG * GS_COLS), hd);
        const int per_layer = h_v * (S / GS_COLS);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_layers * per_layer * GS_COLS * RG, (size_t) GS_COLS * RG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(GS_COLS * RG)]] {
            const int n = *n_keep;
            if (n <= 0) return;   // the whole launch
            const int z = (int) it.get_group(0) / per_layer;
            float* state = state0 + (size_t) z * (size_t) state_stride;
            const float* hbuf = hbuf0 + (size_t) z * (size_t) h_stride;
            const float* gate = gate0 + (size_t) z * (size_t) gb_stride;
            const float* beta = beta0 + (size_t) z * (size_t) gb_stride;
            const int grp = (int) it.get_group(0) % per_layer, head = grp / (S / GS_COLS), c0 = (grp % (S / GS_COLS)) * GS_COLS;
            const int tid = (int) it.get_local_id(0), lc = tid % GS_COLS, rg = tid / GS_COLS, col = c0 + lc;
            const int qh = grouped ? head / (h_v / h_k) : head % h_k;
            const int qk = S * h_k;
            float s[RPG];
            const size_t st_off = ((size_t) (rg * RPG) * (size_t) h_v + (size_t) head) * (size_t) S + (size_t) col;
            const size_t row_stride = (size_t) h_v * (size_t) S;
            if constexpr (BF16_STATE) {
                const uint16_t* base16 = reinterpret_cast<const uint16_t*>(state) + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = gdn_bf16_load(base16, (size_t) r * row_stride);
            } else {
                float* base = state + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = base[(size_t) r * row_stride];
            }
            for (int t = 0; t < n; ++t) {
                const float* ht = hbuf + (size_t) t * C;
                const float* hk = ht + qk;   // k and v stepped from the row, not ht[qk + ...] beside ht[2 * qk + ...]
                const float* hv = hk + qk;   // (IGC's GEP simplification, as gdn_step_split)
                sycl::group_barrier(it.get_group());
                if (tid < S) sk[tid] = hk[qh * S + tid];
                sycl::group_barrier(it.get_group());
                const float g = sycl::exp(gate[(size_t) t * h_v + head]);
                float kv = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
                red[rg * GS_COLS + lc] = kv;
                sycl::group_barrier(it.get_group());
                const float kv_col = red[lc] + red[GS_COLS + lc] + red[2 * GS_COLS + lc] + red[3 * GS_COLS + lc];
                const float delta = (hv[head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
            }
            if constexpr (BF16_STATE) {
                uint16_t* base16 = reinterpret_cast<uint16_t*>(state) + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) gdn_bf16_store(base16, (size_t) r * row_stride, s[r]);
            } else {
                float* base = state + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) base[(size_t) r * row_stride] = s[r];
            }
        });
    });
}
}  // namespace

namespace {
// One work-group a head (512 work-items: (column, row group)).
template <bool Q8, bool HQ = false, bool BF16_STATE = false>
sycl::event gdn_step_plain(sycl::queue& q, float* state, const float* hbuf, int C, const float* gate, const float* beta,
                           const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
                           const int32_t* n_keep, int t_out_begin, uint8_t* y_q8_1,
                           GdnStepHadQuantV2 hq = {}, float hq_inv_sqrt = 1.0f) {
    return q.submit([&](sycl::handler& hd) {
        const bool silu = gdn_silu_gate();   // the closing norm's gate (gdn.hpp)
        const bool grouped = gdn_grouped_heads();
        sycl::local_accessor<float, 1> sk(sycl::range<1>(S), hd), sq(sycl::range<1>(S), hd),
            red(sycl::range<1>((size_t) RG * S), hd), wsum(sycl::range<1>(S * RG / WARP), hd);
        // one work-group per head; work-item tid = rg * 128 + col, as CUDA's (col, rg) block linearises
        // CUDA needs the work-group size bound on both instantiations: without it ptxas gives sm_75/sm_80
        // 168 registers, and 168 x 512 work-items > the 65,536 registers a block has (the launch fails)
        const auto body = [=](const sycl::nd_item<1>& it) {
            const sycl::sub_group sg = it.get_sub_group();
            const int head = (int) it.get_group(0), tid = (int) it.get_local_id(0), col = tid % S, rg = tid / S;
            const int qh = grouped ? head / (h_v / h_k) : head % h_k;
            const int qk = S * h_k;   // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
            const int value_dim = S * h_v;
            const int n = n_keep ? *n_keep : T;
            float s[RPG];
            const size_t st_off = ((size_t) (rg * RPG) * (size_t) h_v + (size_t) head) * (size_t) S + (size_t) col;
            const size_t row_stride = (size_t) h_v * (size_t) S;
            if constexpr (BF16_STATE) {
                const uint16_t* base16 = reinterpret_cast<const uint16_t*>(state) + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = gdn_bf16_load(base16, (size_t) r * row_stride);
            } else {
                float* base = state + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = base[(size_t) r * row_stride];
            }
            for (int t = 0; t < n; ++t) {
                const float* ht = hbuf + (size_t) t * C;
                const float* hk = ht + qk;   // k and v stepped from the row, not ht[qk + ...] beside ht[2 * qk + ...]
                const float* hv = hk + qk;   // (IGC's GEP simplification, as gdn_step_split)
                sycl::group_barrier(it.get_group());   // the previous token is done with sk/sq/red/wsum
                if (tid < S) { sk[tid] = hk[qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
                sycl::group_barrier(it.get_group());
                const float g = sycl::exp(gate[(size_t) t * h_v + head]);
                float kv = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[rg * RPG + r], kv);
                red[rg * S + col] = kv;
                sycl::group_barrier(it.get_group());
                const float kv_col = red[col] + red[S + col] + red[2 * S + col] + red[3 * S + col];
                const float delta = (hv[head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
                float o = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    s[r] = sycl::fma(g, s[r], sk[rg * RPG + r] * delta);
                    o = sycl::fma(s[r], sq[rg * RPG + r], o);
                }
                sycl::group_barrier(it.get_group());
                red[rg * S + col] = o;
                sycl::group_barrier(it.get_group());
                float oc = 0.0f, sq_part = 0.0f;
                if (rg == 0) {
                    oc = (red[col] + red[S + col] + red[2 * S + col] + red[3 * S + col]) * sycl::rsqrt((float) S);
                    sq_part = oc * oc;
                }
                if (t < t_out_begin) continue;   // a replayed token: its state update is needed, its output is not
                sq_part = warp_sum(sg, sq_part);
                if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
                sycl::group_barrier(it.get_group());
                if (rg == 0) {
                    const int col_global = head * S + col;
                    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                    const float scale = sycl::rsqrt(ss / (float) S + eps);
                    const float zz = z[(size_t) t * value_dim + (size_t) col_global];
                    const float gz = 1.0f / (1.0f + sycl::exp(-zz));
                    const float out = oc * scale * gamma[col] * (silu ? zz * gz : gz);
                    if (!HQ || hq.write_y) y[(size_t) t * value_dim + (size_t) col_global] = out;
                    if constexpr (Q8)
                        q8_1_store(sg, out, y_q8_1 + ((size_t) (t - t_out_begin) * value_dim + (size_t) col_global) / 32 * 36,
                                   tid & 31);
                    if constexpr (HQ) red[col] = gdn_hq_pre(out, col_global, hq);
                }
                if constexpr (HQ) {
                    sycl::group_barrier(it.get_group());
                    if (tid < WARP) gdn_hq_warp0_store(sg, tid, red, t - t_out_begin, head, h_v, hq, hq_inv_sqrt);
                }
            }
            if (n_keep != nullptr && n > 0) {
                if constexpr (BF16_STATE) {
                    uint16_t* base16 = reinterpret_cast<uint16_t*>(state) + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) gdn_bf16_store(base16, (size_t) r * row_stride, s[r]);
                } else {
                    float* base = state + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) base[(size_t) r * row_stride] = s[r];
                }
            }
        };
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * S * RG, (size_t) S * RG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP), sycl::reqd_work_group_size(S * RG)]] {
                            body(it);
                        });
    });
}

// upstream ae3b249f: the same arithmetic with the next token's q/k staged while the current one runs.
template <bool Q8, bool HQ = false, bool BF16_STATE = false>
sycl::event gdn_step_prefetch(sycl::queue& q, float* state, const float* hbuf, int C, const float* gate, const float* beta,
                           const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int T,
                           const int32_t* n_keep, int t_out_begin, uint8_t* y_q8_1,
                           GdnStepHadQuantV2 hq = {}, float hq_inv_sqrt = 1.0f) {
    return q.submit([&](sycl::handler& hd) {
        const bool silu = gdn_silu_gate();   // the closing norm's gate (gdn.hpp)
        const bool grouped = gdn_grouped_heads();
        // sk/sq: two buffers, the next token's staged while the current one runs; red_kv and red_o apart, so a token
        // needs four barriers instead of six
        constexpr size_t two_s = 2 * (size_t) S, rg_s = (size_t) RG * S;
        sycl::local_accessor<float, 1> sk(sycl::range<1>(two_s), hd), sq(sycl::range<1>(two_s), hd),
            red_kv(sycl::range<1>(rg_s), hd), red_o(sycl::range<1>(rg_s), hd), wsum(sycl::range<1>(S / WARP), hd);
        // CUDA needs the work-group size bound on both instantiations: without it ptxas gives sm_75/sm_80
        // 168 registers, and 168 x 512 work-items > the 65,536 registers a block has (the launch fails)
        const auto body = [=](const sycl::nd_item<1>& it) {
            const sycl::sub_group sg = it.get_sub_group();
            const int head = (int) it.get_group(0), tid = (int) it.get_local_id(0), col = tid % S, rg = tid / S;
            const int qh = grouped ? head / (h_v / h_k) : head % h_k;
            const int qk = S * h_k;   // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
            const int value_dim = S * h_v;
            const int n = n_keep ? *n_keep : T;
            if (n > 0) {
                const float* hk = hbuf + qk;   // k stepped from the row, not hbuf[qk + ...] beside hbuf[2 * qk + ...]
                if (rg == 0) sk[col] = hk[qh * S + col];   // (IGC's GEP simplification, as gdn_step_split)
                else if (rg == 1) sq[col] = hbuf[qh * S + col];
            }
            float s[RPG];
            const size_t st_off = ((size_t) (rg * RPG) * (size_t) h_v + (size_t) head) * (size_t) S + (size_t) col;
            const size_t row_stride = (size_t) h_v * (size_t) S;
            if constexpr (BF16_STATE) {
                const uint16_t* base16 = reinterpret_cast<const uint16_t*>(state) + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = gdn_bf16_load(base16, (size_t) r * row_stride);
            } else {
                float* base = state + st_off;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = base[(size_t) r * row_stride];
            }
            for (int t = 0; t < n; ++t) {
                const int cur = (t & 1) * S, nxt = ((t + 1) & 1) * S;
                const float* ht = hbuf + (size_t) t * C;
                const float* hk = ht + qk;   // k and v stepped from the row (IGC's GEP simplification)
                const float* hv = hk + qk;
                // every work-item is done with the previous token (and its buffer, now nxt); the current one is staged
                sycl::group_barrier(it.get_group());
                if (t + 1 < n) {
                    const float* hn = ht + C;
                    const float* hnk = hn + qk;
                    if (rg == 0) sk[nxt + col] = hnk[qh * S + col];
                    else if (rg == 1) sq[nxt + col] = hn[qh * S + col];
                }
                const float g = sycl::exp(gate[(size_t) t * h_v + head]);
                float kv = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) kv = sycl::fma(s[r], sk[cur + rg * RPG + r], kv);
                red_kv[rg * S + col] = kv;
                sycl::group_barrier(it.get_group());
                const float kv_col = red_kv[col] + red_kv[S + col] + red_kv[2 * S + col] + red_kv[3 * S + col];
                const float delta = (hv[head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
                float o = 0.0f;
                #pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    s[r] = sycl::fma(g, s[r], sk[cur + rg * RPG + r] * delta);
                    o = sycl::fma(s[r], sq[cur + rg * RPG + r], o);
                }
                if (t < t_out_begin) continue;   // a replayed token: its state update is needed, its output is not
                red_o[rg * S + col] = o;
                sycl::group_barrier(it.get_group());
                float oc = 0.0f;
                if (rg == 0) {
                    oc = (red_o[col] + red_o[S + col] + red_o[2 * S + col] + red_o[3 * S + col]) * sycl::rsqrt((float) S);
                    const float sq_part = warp_sum(sg, oc * oc);
                    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
                }
                sycl::group_barrier(it.get_group());
                if (rg == 0) {
                    const int col_global = head * S + col;
                    const size_t at = (size_t) t * value_dim + (size_t) col_global;
                    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                    const float scale = sycl::rsqrt(ss / (float) S + eps);
                    const float gz = 1.0f / (1.0f + sycl::exp(-z[at]));
                    const float out = oc * scale * gamma[col] * (silu ? z[at] * gz : gz);
                    if (!HQ || hq.write_y) y[at] = out;
                    if constexpr (Q8)
                        q8_1_store(sg, out, y_q8_1 + ((size_t) (t - t_out_begin) * value_dim + (size_t) col_global) / 32 * 36,
                                   tid & 31);
                    if constexpr (HQ) red_o[col] = gdn_hq_pre(out, col_global, hq);
                }
                if constexpr (HQ) {
                    sycl::group_barrier(it.get_group());
                    if (tid < WARP) gdn_hq_warp0_store(sg, tid, red_o, t - t_out_begin, head, h_v, hq, hq_inv_sqrt);
                }
            }
            if (n_keep != nullptr && n > 0) {
                if constexpr (BF16_STATE) {
                    uint16_t* base16 = reinterpret_cast<uint16_t*>(state) + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) gdn_bf16_store(base16, (size_t) r * row_stride, s[r]);
                } else {
                    float* base = state + st_off;
                    #pragma unroll
                    for (int r = 0; r < RPG; ++r) base[(size_t) r * row_stride] = s[r];
                }
            }
        };
        hd.parallel_for(sycl::nd_range<1>((size_t) h_v * rg_s, rg_s),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP), sycl::reqd_work_group_size(S * RG)]] {
                            body(it);
                        });
    });
}

// The three forms give the same bits; which is fastest depends on the device and the window (the split's 4x
// work-groups and the prefetch's fewer barriers paid on the RTX 4070, the prefetch cost the B70 half again).
// gdn_step_tune times them once per window size on the device; until then the one-group form runs.
enum GdnForm : int8_t { kGdnPlain = 0, kGdnSplit = 1, kGdnPrefetch = 2, kGdnForms = 3 };
struct GdnChoice { std::array<int8_t, kVerifyMaxT + 1> form{}; };
using GdnShape = std::tuple<int, int, int, int>;
core::TimedCache<sycl::device, GdnShape, GdnChoice>& gdn_choices() {
    static core::TimedCache<sycl::device, GdnShape, GdnChoice> choices;
    return choices;
}
std::atomic<int> g_gdn_form_override{-1};   // gdn_step_force_form
int gdn_forced() {   // XESTRATA_GDN_STEP=0|1|2: one form always (one group a head, split, prefetch)
    static const int forced = [] {
        const char* v = strata::env_get("GDN_STEP");
        const long f = v == nullptr ? -1 : std::strtol(v, nullptr, 10);
        return f >= 0 && f < kGdnForms ? (int) f : -1;
    }();
    const int over = g_gdn_form_override.load(std::memory_order_relaxed);
    return over >= 0 ? over : forced;
}
template <bool BF16_STATE>
sycl::event gdn_step_form_t(int form, sycl::queue& q, float* state, const float* hbuf, int C, const float* gate,
                            const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                            int h_v, int T, const int32_t* n_keep, int t_out_begin, uint8_t* y_q8_1,
                            const GdnRowCopiesNarrow sn, const GdnStepHadQuantV2* hq = nullptr) {
    const bool use_hq = hq != nullptr && hq->xq != nullptr && hq->xs != nullptr && y_q8_1 == nullptr && sn.n == 0 &&
                        (hq->fwht_block == 0 || hq->fwht_block == S);
    if (use_hq) {
        const float inv_sqrt_b = hq->fwht_block > 0 ? (1.0f / std::sqrt((float) hq->fwht_block)) : 1.0f;
        if (form == kGdnSplit)
            return gdn_step_split<false, false, GdnRowCopiesNarrow, true, BF16_STATE>(
                q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep, t_out_begin, nullptr, sn, *hq,
                inv_sqrt_b);
        if (form == kGdnPrefetch)
            return gdn_step_prefetch<false, true, BF16_STATE>(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v,
                                                              T, n_keep, t_out_begin, nullptr, *hq, inv_sqrt_b);
        return gdn_step_plain<false, true, BF16_STATE>(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
                                                       n_keep, t_out_begin, nullptr, *hq, inv_sqrt_b);
    }
    if (sn.n > 0) {   // the rows' copies: the split form's own instance
        if (hq != nullptr && hq->xq != nullptr && hq->xs != nullptr && y_q8_1 == nullptr &&
            (hq->fwht_block == 0 || hq->fwht_block == S)) {
            const float inv_sqrt_b = hq->fwht_block > 0 ? (1.0f / std::sqrt((float) hq->fwht_block)) : 1.0f;
            return gdn_step_split<false, true, GdnRowCopiesNarrow, true, BF16_STATE>(
                q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep, t_out_begin, nullptr, sn, *hq,
                inv_sqrt_b);
        }
        if (y_q8_1 != nullptr)
            return gdn_step_split<true, true, GdnRowCopiesNarrow, false, BF16_STATE>(
                q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep, t_out_begin, y_q8_1, sn);
        return gdn_step_split<false, true, GdnRowCopiesNarrow, false, BF16_STATE>(
            q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep, t_out_begin, nullptr, sn);
    }
    if (y_q8_1 != nullptr) {
        if (form == kGdnSplit)
            return gdn_step_split<true, false, GdnRowCopiesNarrow, false, BF16_STATE>(
                q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep, t_out_begin, y_q8_1, sn);
        if (form == kGdnPrefetch)
            return gdn_step_prefetch<true, false, BF16_STATE>(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v,
                                                              T, n_keep, t_out_begin, y_q8_1);
        return gdn_step_plain<true, false, BF16_STATE>(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
                                                       n_keep, t_out_begin, y_q8_1);
    }
    if (form == kGdnSplit)
        return gdn_step_split<false, false, GdnRowCopiesNarrow, false, BF16_STATE>(
            q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep, t_out_begin, nullptr, sn);
    if (form == kGdnPrefetch)
        return gdn_step_prefetch<false, false, BF16_STATE>(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
                                                           n_keep, t_out_begin, nullptr);
    return gdn_step_plain<false, false, BF16_STATE>(q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T,
                                                    n_keep, t_out_begin, nullptr);
}
sycl::event gdn_step_form(int form, sycl::queue& q, float* state, const float* hbuf, int C, const float* gate,
                          const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                          int T, const int32_t* n_keep, int t_out_begin, uint8_t* y_q8_1, const GdnRowCopiesNarrow sn,
                          const GdnStepHadQuantV2* hq = nullptr, bool state_bf16 = false) {
    if (state_bf16)
        return gdn_step_form_t<true>(form, q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep,
                                     t_out_begin, y_q8_1, sn, hq);
    return gdn_step_form_t<false>(form, q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, T, n_keep,
                                  t_out_begin, y_q8_1, sn, hq);
}
}  // namespace

bool gdn_state_bf16_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("GDN_STATE_BF16");
        return v == nullptr || *v == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

void gdn_state_bf16_to_f32(const void* src_bf16, float* dst_f32, uint64_t elems, void* stream) {
    if (elems == 0) return;
    if (!src_bf16 || !dst_f32) fail("gdn_state_bf16_to_f32: invalid arguments");
    auto& q = Q(stream);
    const auto* src = static_cast<const uint16_t*>(src_bf16);
    const size_t n = (size_t) elems;
    const size_t wg = 256;
    const auto e = q.parallel_for(sycl::nd_range<1>((n + wg - 1) / wg * wg, wg), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < n) dst_f32[i] = gdn_bf16_load(src, i);
    });
    done(stream, e, "gdn_state_bf16_to_f32");
}

void gdn_state_f32_to_bf16(const float* src_f32, void* dst_bf16, uint64_t elems, void* stream) {
    if (elems == 0) return;
    if (!src_f32 || !dst_bf16) fail("gdn_state_f32_to_bf16: invalid arguments");
    auto& q = Q(stream);
    auto* dst = static_cast<uint16_t*>(dst_bf16);
    const size_t n = (size_t) elems;
    const size_t wg = 256;
    const auto e = q.parallel_for(sycl::nd_range<1>((n + wg - 1) / wg * wg, wg), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i < n) gdn_bf16_store(dst, i, src_f32[i]);
    });
    done(stream, e, "gdn_state_f32_to_bf16");
}

void gdn_step_force_form(int form) {
    g_gdn_form_override.store(form >= 0 && form < kGdnForms ? form : -1, std::memory_order_relaxed);
}

void gdn_step_tune(int C, int h_k, int h_v, void* stream, bool state_bf16) {
    if (C <= 0 || h_k <= 0 || h_v <= 0 || h_v % h_k) fail("gdn_step_tune: invalid arguments");
    auto& q = Q(stream);
    const GdnShape shape{C, h_k, h_v, state_bf16 ? 1 : 0};
    if (gdn_forced() >= 0 || gdn_choices().get(q.get_device(), shape)) return;
    const auto choice = [&] {
        GdnChoice c;
        const auto key = core::tune_fields({C, h_k, h_v, kVerifyNarrowT, state_bf16 ? 1 : 0});
        std::array<int64_t, kVerifyNarrowT> persisted{};
        if (core::probe_load(q, "probe.gdn_step", key, persisted) &&
            std::all_of(persisted.begin(), persisted.end(), [](auto f) { return f >= 0 && f < kGdnForms; })) {
            for (int t = 1; t <= kVerifyMaxT; ++t)
                c.form[t] = (int8_t) persisted[(size_t) (std::min(t, kVerifyNarrowT) - 1)];
            return c;
        }
        // scratch inputs of the model's shape; small values keep the recurrence finite
        const size_t n_state = (size_t) gdn_recurrent_slots((uint64_t) S * S * h_v, state_bf16);
        const size_t n_h = (size_t) kVerifyNarrowT * C;
        const size_t n_g = (size_t) kVerifyNarrowT * h_v, n_y = (size_t) kVerifyNarrowT * S * h_v;
        float* buf = sycl::malloc_device<float>(n_state + n_h + 2 * n_g + 2 * n_y + S + n_y / 32 * 9, q);
        if (buf == nullptr) fail("gdn_step_tune: device allocation failed");
        struct BufGuard {
            float* p;
            sycl::queue& q;
            ~BufGuard() { if (p != nullptr) sycl::free(p, q); }
        } guard{buf, q};
        float *state = buf, *h = state + n_state, *gate = h + n_h, *beta = gate + n_g, *z = beta + n_g;
        float *y = z + n_y, *gamma = y + n_y;
        auto* yq = reinterpret_cast<uint8_t*>(gamma + S);   // the window's q8_1 image (36 bytes a 32-value block)
        q.fill(buf, 0.01f, n_state + n_h + 2 * n_g + 2 * n_y + S).wait();
        if (state_bf16) q.memset(state, 0, n_state * sizeof(float)).wait();
        // timed as the engine runs them: 32 launches of each form in a graph (submitted one by one, the host's launch
        // cost hid the kernels' on CUDA), the forms' graphs replayed in turns (a fresh process's B70 was still raising
        // its clock under the first ones), the first round a warm-up, each form's fastest round kept
        namespace sx = sycl::ext::oneapi::experimental;
        using Exec = sx::command_graph<sx::graph_state::executable>;
        for (int T = 1; T <= kVerifyNarrowT; ++T) {
            std::vector<Exec> exec;
            for (int form = 0; form < kGdnForms; ++form) {
                sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
                graph.begin_recording(q);
                for (int i = 0; i < 32; ++i)
                    gdn_step_form(form, q, state, h, C, gate, beta, z, gamma, 1e-6f, y, h_k, h_v, T, nullptr, 0, yq,
                                  GdnRowCopiesNarrow{}, nullptr, state_bf16);
                graph.end_recording(q);
                exec.push_back(graph.finalize());
            }
            double t_min[kGdnForms] = {};
            for (int round = 0; round < 6; ++round)
                for (int form = 0; form < kGdnForms; ++form) {
                    const auto t0 = std::chrono::steady_clock::now();
                    q.ext_oneapi_graph(exec[form]);
                    q.wait();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    if (round > 0 && (t_min[form] == 0.0 || us < t_min[form])) t_min[form] = us;
                }
            c.form[T] = kGdnPlain;
            for (int form = 1; form < kGdnForms; ++form)
                if (t_min[form] < t_min[c.form[T]]) c.form[T] = (int8_t) form;
        }
        // a wider window takes the eighth's form (untimed: the wide windows are a run's choice, the timing is not
        // worth its start-up time to every run)
        for (int T = kVerifyNarrowT + 1; T <= kVerifyMaxT; ++T) c.form[T] = c.form[kVerifyNarrowT];
        std::string value;
        for (int t = 1; t <= kVerifyNarrowT; ++t) {
            if (t > 1) value += ',';
            value += (char) ('0' + c.form[t]);
        }
        core::probe_save(q, "probe.gdn_step", key, value);
        char forms[kVerifyNarrowT + 1] = {};
        for (int T = 1; T <= kVerifyNarrowT; ++T) forms[T - 1] = (char) ('0' + c.form[T]);
        std::fprintf(stderr, "xestrata: GDN step forms for windows of 1..%d tokens: %s (0 one group a head, 1 split, "
                     "2 prefetch)\n", kVerifyNarrowT, forms);
        return c;
    }();
    gdn_choices().put(q.get_device(), shape, choice);
}

namespace {
// STRATA_DBG_GDN=1 (upstream dfc8f74d): the window count a commit-only launch reads from device memory is checked
// first by a one-work-item kernel, which hands the form 0 in place of a count past the window's rows (the commit
// skipped, where the fault would be a read past the window) and leaves the count in host memory: the next call
// reports it (no device printf, which CUDA's link warns about).  The default path is unchanged.
struct GdnDbg { int32_t* keep; int32_t* bad; };
const int32_t* gdn_dbg_keep(sycl::queue& q, const int32_t* n_keep, int n_max) {
    static const bool dbg = [] { const char* e = strata::env_get("DBG_GDN"); return e && e[0] == '1'; }();
    if (!dbg) return n_keep;
    static core::PerDevice<GdnDbg> per_device;
    const GdnDbg d = per_device.get(q.get_device(), [&q] {
        GdnDbg r{sycl::malloc_device<int32_t>(1, q.get_device(), q.get_context()),
                 sycl::malloc_host<int32_t>(2, q.get_context())};
        if (!r.keep || !r.bad) throw core::DeviceError("gdn_step_norm_multi: allocation failed");
        r.bad[0] = r.bad[1] = 0;
        return r;
    });
    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::system> seen(d.bad[0]);
    if (const int32_t n = seen.exchange(0); n != 0)
        std::fprintf(stderr, "xestrata DBG: gdn_step commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n",
                     n, d.bad[1]);
    int32_t *keep = d.keep, *bad = d.bad;
    q.single_task([=] {
        const int n = *n_keep;
        if (n > n_max) { bad[1] = n_max; bad[0] = n; }
        *keep = n > n_max ? 0 : n;
    });
    return keep;
}
}  // namespace

void gdn_step_norm_multi(float* state, const float* hbuf, int C, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* y_q8_1,
                         const GdnRowCopies* snaps, const GdnStepHadQuantV2* hq, bool state_bf16) {
    if (!state || !hbuf || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT ||
        (snaps != nullptr && ((snaps->n > 0 && t_out_begin >= n_tok) || snaps->n > kVerifyMaxT)))
        fail("gdn_step_norm_multi: invalid arguments");   // the kernels read snaps->p[t] for t < snaps->n
    auto& q = Q(stream);
    const int forced = gdn_forced();
    const auto picked =
        forced < 0 ? gdn_choices().get(q.get_device(), GdnShape{C, h_k, h_v, state_bf16 ? 1 : 0}) : std::nullopt;
    const int form = forced >= 0 ? forced : picked ? picked->form[n_tok] : kGdnPlain;
    if (y_q8_1 != nullptr && (S * h_v) % 32 != 0) fail("gdn_step_norm_multi: q8_1 blocks need 32 | value_dim");
    if (n_keep != nullptr && t_out_begin >= n_tok) n_keep = gdn_dbg_keep(q, n_keep, n_tok);
    static const bool commit_state = [] {   // STRATA_GDN_COMMIT_SPLIT=0: the commit runs the window's form
        const char* v = strata::env_get("GDN_COMMIT_SPLIT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    if (commit_state && n_keep != nullptr && t_out_begin >= n_tok) {   // the commit: no outputs
        const auto e = state_bf16 ? gdn_state_commit<true>(q, state, hbuf, C, gate, beta, h_k, h_v, n_keep)
                                  : gdn_state_commit<false>(q, state, hbuf, C, gate, beta, h_k, h_v, n_keep);
        done(stream, e, "gdn_step_norm_multi");
        return;
    }
    // more copies than the narrow form holds: the split's wide instance
    if (snaps != nullptr && snaps->n > kVerifyNarrowT) {
        uint8_t* yq = static_cast<uint8_t*>(y_q8_1);
        auto run_wide = [&]<bool BF16_ST>() {
            return yq != nullptr
                       ? gdn_step_split<true, true, GdnRowCopies, false, BF16_ST>(
                             q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, yq,
                             *snaps)
                       : gdn_step_split<false, true, GdnRowCopies, false, BF16_ST>(
                             q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                             nullptr, *snaps);
        };
        const auto e = state_bf16 ? run_wide.template operator()<true>() : run_wide.template operator()<false>();
        done(stream, e, "gdn_step_norm_multi");
        return;
    }
    const GdnRowCopiesNarrow sn = snaps != nullptr ? narrow_copies(*snaps) : GdnRowCopiesNarrow{};
    done(stream,
         gdn_step_form(form, q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                       static_cast<uint8_t*>(y_q8_1), sn, hq, state_bf16),
         "gdn_step_norm_multi");
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep,
                       void* stream, bool state_bf16) {
    // only the per-layer commit's state-only kernel is batched (gdn_step_norm_multi above): its other choices keep the loop
    static const bool per_layer = [] {
        const char* cs = strata::env_get("GDN_COMMIT_SPLIT");
        const char* dbg = strata::env_get("DBG_GDN");
        return (cs != nullptr && std::strtol(cs, nullptr, 10) == 0) || (dbg != nullptr && dbg[0] == '1');
    }();
    if (per_layer || n_layers <= 0 || n_max < 1 || n_max > kVerifyMaxT || n_keep == nullptr || h_v <= 0 || h_k <= 0 ||
        h_v % h_k != 0)
        return false;
    gdn_conv_commit_layers(state + conv_off, state_stride, qkv, qkv_stride, conv_channels, n_layers, n_keep, stream);
    const auto e = state_bf16
                       ? gdn_state_commit<true>(Q(stream), state, h, conv_channels, gate, beta, h_k, h_v, n_keep,
                                                n_layers, state_stride, h_stride, gb_stride)
                       : gdn_state_commit<false>(Q(stream), state, h, conv_channels, gate, beta, h_k, h_v, n_keep,
                                                 n_layers, state_stride, h_stride, gb_stride);
    done(stream, e, "gdn_commit_layers");
    return true;
}

void gdn_step_norm_pending(float* state, const float* hbuf, int C, const float* gate, const float* beta, const float* z,
                           const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok, const int32_t* n_keep,
                           void* stream, int t_out_begin, void* y_q8_1, const GdnPending& pend,
                           const GdnStepHadQuantV2* hq, bool state_bf16) {
    if (!state || !hbuf || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT || !pend.h || !pend.gate || !pend.beta || !pend.n)
        fail("gdn_step_norm_pending: invalid arguments");
    if (y_q8_1 != nullptr && (S * h_v) % 32 != 0) fail("gdn_step_norm_pending: q8_1 blocks need 32 | value_dim");
    auto& q = Q(stream);
    const GdnRowCopiesNarrow no_snap{};
    const bool use_hq = hq != nullptr && hq->xq != nullptr && hq->xs != nullptr && y_q8_1 == nullptr &&
                        (hq->fwht_block == 0 || hq->fwht_block == S);
    auto run = [&]<bool BF16_ST>() {
        if (use_hq) {
            const float inv_sqrt_b = hq->fwht_block > 0 ? (1.0f / std::sqrt((float) hq->fwht_block)) : 1.0f;
            return gdn_step_split<false, false, GdnRowCopiesNarrow, true, BF16_ST>(
                q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr, no_snap,
                *hq, inv_sqrt_b, &pend);
        }
        if (y_q8_1 != nullptr) {
            return gdn_step_split<true, false, GdnRowCopiesNarrow, false, BF16_ST>(
                q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin,
                static_cast<uint8_t*>(y_q8_1), no_snap, {}, 1.0f, &pend);
        }
        return gdn_step_split<false, false, GdnRowCopiesNarrow, false, BF16_ST>(
            q, state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr, no_snap, {},
            1.0f, &pend);
    };
    const auto e = state_bf16 ? run.template operator()<true>() : run.template operator()<false>();
    done(stream, e, "gdn_step_norm_pending");
}

void gdn_pending_stash(const float* h, const float* gate, const float* beta, int C, int h_k, int h_v, int max_t,
                       int n_layers, const int32_t* n_keep, float* ph, float* pg, float* pb, int32_t* pn, void* stream) {
    if (!h || !gate || !beta || !ph || !pg || !pb || !pn || !n_keep || n_layers <= 0 || max_t < 1 || max_t > kVerifyMaxT)
        fail("gdn_pending_stash: invalid arguments");
    auto& q = Q(stream);
    // the kept rows' k and v (columns [S*h_k, C) of each row; q is not read by the recurrence) in float4s, and their
    // gate and beta; then the count, which the next window's steps read
    const int qk = S * h_k, row4 = (C - qk) / 4, per_layer = max_t * (row4 + 2 * h_v);
    if ((C - qk) % 4 != 0 || qk % 4 != 0) fail("gdn_pending_stash: the k|v columns are not float4-aligned");
    const size_t total = (size_t) n_layers * (size_t) per_layer;
    q.parallel_for(sycl::nd_range<1>((total + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const int n = *n_keep;
        if (i == 0) *pn = n;
        const int z = (int) (i / (size_t) per_layer), r = (int) (i % (size_t) per_layer);
        if (r < max_t * row4) {
            const int t = r / row4, c = r % row4;
            if (t >= n) return;
            const size_t at = ((size_t) z * (size_t) max_t + (size_t) t) * (size_t) C + (size_t) qk;
            reinterpret_cast<sycl::float4*>(ph + at)[c] = reinterpret_cast<const sycl::float4*>(h + at)[c];
        } else {
            const int e = r - max_t * row4, which = e / (max_t * h_v), k = e % (max_t * h_v);
            if (k / h_v >= n) return;
            const size_t at = (size_t) z * (size_t) max_t * (size_t) h_v + (size_t) k;
            (which == 0 ? pg : pb)[at] = (which == 0 ? gate : beta)[at];
        }
    });
    done(stream, q.ext_oneapi_submit_barrier(), "gdn_pending_stash");
}

void gdn_commit_layers_deferred(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                                const float* h, const float* gate, const float* beta, int conv_channels, int h_k, int h_v,
                                int max_t, int n_layers, const int32_t* n_keep, float* ph, float* pg, float* pb, int32_t* pn,
                                void* stream) {
    if (!state || n_layers <= 0) fail("gdn_commit_layers_deferred: invalid arguments");
    gdn_conv_commit_layers(state + conv_off, state_stride, qkv, qkv_stride, conv_channels, n_layers, n_keep, stream);
    gdn_pending_stash(h, gate, beta, conv_channels, h_k, h_v, max_t, n_layers, n_keep, ph, pg, pb, pn, stream);
}

void gdn_pending_flush(float* state, int64_t state_stride, int C, int h_k, int h_v, int max_t, int n_layers,
                       const GdnPending& pend, void* stream, bool state_bf16) {
    if (!state || !pend.h || !pend.gate || !pend.beta || !pend.n || n_layers <= 0 || max_t < 1 || max_t > kVerifyMaxT)
        fail("gdn_pending_flush: invalid arguments");
    auto& q = Q(stream);
    if (state_bf16)
        gdn_state_commit<true>(q, state, pend.h, C, pend.gate, pend.beta, h_k, h_v, pend.n, n_layers, state_stride,
                               (int64_t) max_t * C, (int64_t) max_t * h_v);
    else
        gdn_state_commit<false>(q, state, pend.h, C, pend.gate, pend.beta, h_k, h_v, pend.n, n_layers, state_stride,
                                (int64_t) max_t * C, (int64_t) max_t * h_v);
    gdn_pending_clear(const_cast<int32_t*>(pend.n), stream);
}

void gdn_pending_clear(int32_t* pn, void* stream) {
    if (!pn) fail("gdn_pending_clear: invalid arguments");
    done(stream, Q(stream).single_task([=] { *pn = 0; }), "gdn_pending_clear");
}

bool graph_branch_pays(void* stream, void* side0, void* side1) {
    namespace sx = sycl::ext::oneapi::experimental;
    auto& q = Q(stream);
    sycl::queue* side[2] = {&Q(side0), &Q(side1)};
    float* buf = sycl::malloc_device<float>((size_t) 3 * 16 * 256, q);
    if (buf == nullptr) return false;
    // a kernel of a small projection's size (16 work-groups, a few microseconds)
    auto small = [](sycl::queue& on, float* p) {
        on.parallel_for(sycl::nd_range<1>((size_t) 16 * 256, 256),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(256)]] {
            float v = (float) it.get_global_id(0);
            for (int i = 0; i < 256; ++i) v = sycl::fma(v, 0.999f, 0.5f);
            p[it.get_global_id(0)] = v;
        });
    };
    std::vector<sx::command_graph<sx::graph_state::executable>> exec;
    for (int branched = 0; branched < 2; ++branched) {
        sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
        graph.begin_recording(q);
        if (branched) {
            graph.begin_recording(*side[0]);
            graph.begin_recording(*side[1]);
        }
        for (int r = 0; r < 16; ++r) {
            // the rest of a layer's launches, in a row in both graphs (a graph with branches may run all its nodes
            // differently)
            for (int i = 0; i < 8; ++i) small(q, buf);
            if (branched) {
                for (int i = 0; i < 2; ++i) {
                    const sycl::event e = q.ext_oneapi_submit_barrier();
                    side[i]->ext_oneapi_submit_barrier({e});
                    small(*side[i], buf + (size_t) (1 + i) * 16 * 256);
                }
                small(q, buf);
                for (int i = 0; i < 2; ++i) {
                    const sycl::event e = side[i]->ext_oneapi_submit_barrier();
                    q.ext_oneapi_submit_barrier({e});
                }
            } else {
                for (int i = 0; i < 3; ++i) small(q, buf + (size_t) i * 16 * 256);
            }
        }
        if (branched) {
            graph.end_recording(*side[0]);
            graph.end_recording(*side[1]);
        }
        graph.end_recording(q);
        exec.push_back(graph.finalize());
    }
    double t_min[2] = {};
    for (int round = 0; round < 6; ++round)
        for (int v = 0; v < 2; ++v) {
            const auto t0 = std::chrono::steady_clock::now();
            q.ext_oneapi_graph(exec[v]);
            q.wait();
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0 && (t_min[v] == 0.0 || us < t_min[v])) t_min[v] = us;
        }
    sycl::free(buf, q);
    std::fprintf(stderr, "xestrata: graph side branches: %.1f us in a row, %.1f us branched: %s\n", t_min[0], t_min[1],
                 t_min[1] <= 0.95 * t_min[0] ? "used" : "not used");
    return t_min[1] <= 0.95 * t_min[0];
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    Q(stream).single_task([=] {
        while (read_host(flag) < value) {
        }
    });
}

bool doorbell_visible(void* stream) {
    auto& q = Q(stream);
    auto* m = sycl::malloc_host<uint32_t>(4, q);
    if (m == nullptr) return false;
    volatile uint32_t* hm = m;
    hm[0] = 0;
    hm[1] = 0;
    hm[2] = 0;
    uint32_t* ring = m;
    uint32_t* flag = m + 1;
    uint32_t* seen = m + 2;
    // at most 2^21 reads (well under a second on the UHD 770, a few microseconds where the flag arrives)
    q.single_task([=] {   // the ring as doorbell_ring stores it: volatile, not atomic (elementwise.cpp says why)
        *reinterpret_cast<volatile uint32_t*>(ring) = 1u;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        for (uint32_t i = 0; i < (1u << 21); ++i)
            if (read_host(flag) == 1u) { *seen = 1u; break; }
    });
    const auto t0 = std::chrono::steady_clock::now();
    bool rang = false;
    while (!(rang = hm[0] == 1u) && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {}
    std::atomic_thread_fence(std::memory_order_seq_cst);
    hm[1] = 1u;
    q.wait();
    const bool ok = rang && hm[2] == 1u;
    sycl::free(m, q);
    return ok;
}

namespace {
const int32_t* g_mirror_res = nullptr;
const unsigned long long* g_mirror_table = nullptr;
int32_t* g_mirror_usage = nullptr;
long long g_mirror_entries = 0;

bool in_mirror_table(const int32_t* res_layer) {
    if (g_mirror_res == nullptr || res_layer < g_mirror_res) return false;
    return g_mirror_entries <= 0 || res_layer - g_mirror_res < g_mirror_entries;
}

struct ResidentPlanArgs {
    const int32_t* ids;
    int n, k;
    const int32_t* res;
    int n_expert;
    const uint8_t* cache_base;
    const unsigned long long* slot_off;
    long long blob;
    int32_t* pl;
    long long capx;
    uint32_t* skip;
    uint32_t ring;
    const unsigned long long* mir;
    int32_t* usage;
};

// One work-item per entry (one work-item alone grouped them in ~70 us a layer, upstream 882764d).  The plan is the host
// loop's exactly: groups in order of first occurrence, entries in a group in index order.  Entry i: L = its expert's
// first index; its group = the first occurrences before L; the group starts at the number of entries whose leader is
// before L; its place in it = the earlier entries with leader L.  WG: 128 for the narrow window's entries (8 rows of 10
// experts, as it always ran), 256 for a wider window's (upstream 9d3c8c366).
// XeStrata-890M: single pass over s_ids for leader/count/pos, and the scan total saved by the last work-item in
// s_excl[WG] so work-item 0 reads it without a second group reduction.
template <int WG>
inline void resident_plan_group(const sycl::nd_item<1>& it, const ResidentPlanArgs& a,
                                const sycl::local_accessor<int32_t, 1>& s_ids,
                                const sycl::local_accessor<int32_t, 1>& s_excl) {
    const int32_t* const ids = a.ids;
    const int n = a.n, k = a.k, n_expert = a.n_expert;
    const int32_t* const res = a.res;
    const uint8_t* const cache_base = a.cache_base;
    const unsigned long long* const slot_off = a.slot_off;
    const long long blob = a.blob, capx = a.capx;
    int32_t* const pl = a.pl;
    uint32_t* const skip = a.skip;
    const uint32_t ring = a.ring;
    const unsigned long long* const mir = a.mir;
    int32_t* const usage = a.usage;
    const auto grp = it.get_group();
    const int t = (int) it.get_local_id(0);
    bool bad = false;
    bool active = false;
    if (t < n) {
        const int32_t ex = ids[t];
        s_ids[t] = ex;
        if (ex == -1) {
            // CED-MoE deferred sentinel slot: skip cleanly (0 FLOPs, excluded from groups/entries).
        } else {
            active = true;
            const int32_t slot = ex >= 0 && ex < n_expert ? res[ex] : -1;
            const unsigned long long maddr =
                slot < 0 && ex >= 0 && ex < n_expert && mir != nullptr ? mir[ex] : 0ull;
            if (usage != nullptr && ex >= 0 && ex < n_expert)
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(usage[ex]).fetch_add(1);
            bad = ex < 0 || ex >= n_expert || (slot < 0 && maddr == 0ull);
        }
    }
    if (sycl::any_of_group(grp, bad)) {
        if (t == 0) *skip = 0;
        return;
    }
    // Single pass over s_ids yields leader L, count cnt (when L == t), and rank pos within the leader's group.
    int L = t, cnt = 0, pos = 0;
    if (active) {
        int first = t, all = 0;
        const int32_t my_id = s_ids[t];
        for (int j = 0; j < n; ++j) {
            const bool eq = s_ids[j] == my_id;
            all += eq ? 1 : 0;
            pos += eq && j < t ? 1 : 0;
            if (eq && j < first) first = j;
        }
        L = first;
        cnt = L == t ? all : 0;
    }
    const int pack = active && L == t ? (cnt << 16) | 1 : 0;
    const int excl = sycl::exclusive_scan_over_group(grp, pack, sycl::plus<int>());
    s_excl[t] = excl;
    if (t == WG - 1) s_excl[WG] = excl + pack;   // scan total for work-item 0 (no second reduction)
    sycl::group_barrier(grp);
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (active) {
        const int le = s_excl[L];
        const int g = le & 0xffff, gstart = le >> 16;
        dst[gstart + pos] = t;
        tok[gstart + pos] = t / k;
        if (L == t) {
            const int32_t slot = res[s_ids[t]];
            ptr[g] = slot >= 0
                ? (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob))
                : mir[s_ids[t]];
            start[g] = gstart;
        }
    }
    sycl::group_barrier(grp);
    if (t != 0) return;
    const int total = s_excl[WG];
    const int groups = total & 0xffff;
    const int active_entries = total >> 16;
    start[groups] = active_entries;
    start2[0] = active_entries;
    counts[0] = groups;
    counts[1] = active_entries;
    counts[2] = 0;
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
    *skip = ring;
}

template <int WG>
sycl::event resident_plan_launch(sycl::queue& q, const ResidentPlanArgs& a) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_ids(sycl::range<1>(WG), h);
        sycl::local_accessor<int32_t, 1> s_excl(sycl::range<1>(WG + 1), h);
        h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG)]] {
            resident_plan_group<WG>(it, a, s_ids, s_excl);
        });
    });
}

// XeStrata-890M: router top-10 for n_tok tokens (one sub-group per token via router_detail::top10_token) followed by
// resident_plan_group in WG 0.  When q_n8 > 0, extra work-groups g0 > 0 write the Canon<256> q8_1 expert input image
// alongside the plan launch (q8act::q8_1_canon256_item).
template <int WG, int NPL>
sycl::event launch_resident_plan_top10(sycl::queue& q, const float* logits, int32_t* ids, float* w, int n_tok,
                                       const ResidentPlanArgs& a, const float* q_x, int64_t q_n8, uint8_t* q_y) {
    const size_t q_groups = q_n8 > 0 ? (size_t) ((q_n8 + WG - 1) / WG) : 0u;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_ids(sycl::range<1>(WG), h);
        sycl::local_accessor<int32_t, 1> s_excl(sycl::range<1>(WG + 1), h);
        h.parallel_for(
            sycl::nd_range<1>((1u + q_groups) * (size_t) WG, (size_t) WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
                const int64_t g0 = (int64_t) it.get_group(0);
                if (g0 > 0) {
                    q8act::q8_1_canon256_item(it.get_sub_group(), (g0 - 1) * (int64_t) WG + (int64_t) it.get_local_id(0),
                                              q_n8, q_x, q_y);
                    return;
                }
                const sycl::sub_group sg = it.get_sub_group();
                const int tk = (int) sg.get_group_linear_id();
                if (tk < n_tok) {
                    router_detail::top10_token<NPL>(sg, logits + (size_t) tk * (size_t) NPL * 32u,
                                                    ids + (size_t) tk * 10u, w + (size_t) tk * 10u, nullptr, nullptr);
                }
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                sycl::group_barrier(it.get_group());
                sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                resident_plan_group<WG>(it, a, s_ids, s_excl);
            });
    });
}
}  // namespace

void resident_plan_set_mirror(const int32_t* d_res, const unsigned long long* mirror_table, int32_t* usage,
                              long long entries) {
    g_mirror_entries = entries;
    g_mirror_usage = usage;
    g_mirror_res = d_res;
    g_mirror_table = mirror_table;
}

bool refresh_verify_residency(int32_t* dst, const std::vector<int32_t>& res, std::vector<int32_t>& shadow,
                              std::string& err) {
    // 128 * 8 = 1024 B keeps the kernel argument block under Level Zero's 2048 B limit.
    constexpr size_t kMaxUpdates = 128;
    struct Update { uint32_t index; int32_t slot; };
    std::array<Update, kMaxUpdates> patch{};
    if (shadow.size() == res.size() && res.size() <= std::numeric_limits<uint32_t>::max()) {
        size_t n = 0;
        for (size_t i = 0; i < res.size(); ++i) {
            if (res[i] == shadow[i]) continue;
            if (n == kMaxUpdates) { ++n; break; }
            patch[n++] = {static_cast<uint32_t>(i), res[i]};
        }
        if (n == 0) return true;
        if (n <= kMaxUpdates) {
            // The unique index/value pairs travel as kernel arguments. No staging allocation, source lifetime or
            // per-slot dispatch. The same in-order queue and completion rule as the full upload publish both
            // evictions and admissions before any subsequent resident plan can use the table.
            try {
                done(nullptr, Q(nullptr).parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
                    dst[patch[i[0]].index] = patch[i[0]].slot;
                }), "verify residency scatter");
            } catch (const std::exception& e) {
                err = e.what();
                shadow.clear();
                return false;
            }
            for (size_t i = 0; i < n; ++i) shadow[patch[i].index] = patch[i].slot;
            return true;
        }
    }
    if (!gpu::copy(dst, res.data(), res.size() * sizeof(int32_t))) {
        err = gpu::last_error();
        shadow.clear();
        return false;
    }
    shadow = res;
    return true;
}

void resident_plan(const int32_t* ids, int n, int k, const int32_t* res, int n_expert, const uint8_t* cache_base,
                   const unsigned long long* slot_off, long long blob, int32_t* pl, long long capx, uint32_t* skip,
                   uint32_t ring, void* stream) {
    constexpr int kNarrow = 128;   // a narrow window's 8 rows of 10 experts
    if (n > 2 * kNarrow) throw std::invalid_argument("resident_plan: more entries than a work-group");
    const unsigned long long* mir =
        g_mirror_table != nullptr && in_mirror_table(res) ? g_mirror_table + (res - g_mirror_res) : nullptr;
    int32_t* use =
        g_mirror_usage != nullptr && in_mirror_table(res) ? g_mirror_usage + (res - g_mirror_res) : nullptr;
    const ResidentPlanArgs a{ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring, mir, use};
    auto& q = Q(stream);
    const auto e = n <= kNarrow ? resident_plan_launch<kNarrow>(q, a) : resident_plan_launch<2 * kNarrow>(q, a);
    done(stream, e, "resident_plan");
}

bool resident_plan_top10_takes(int n_tok, int n_expert, int k) {
    return n_tok >= 1 && n_tok <= 8 && k == 10 && (n_expert == 512 || n_expert == 256);
}

void resident_plan_top10(const float* logits, int32_t* ids, float* w, int n_tok, const int32_t* res, int n_expert,
                         const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* pl,
                         long long capx, uint32_t* skip, uint32_t ring, void* stream, const float* q_x, int64_t q_rows,
                         int64_t q_cols, void* q_y) {
    if (!resident_plan_top10_takes(n_tok, n_expert, 10) || logits == nullptr || ids == nullptr || w == nullptr)
        throw std::invalid_argument("resident_plan_top10: 1..8 tokens, 256 or 512 experts, top 10");
    const int64_t q_n8 = q_x != nullptr ? q_rows * q_cols / 8 : 0;
    if (q_n8 > 0 && (q_cols % 256 != 0 || q_y == nullptr))
        throw std::invalid_argument("resident_plan_top10: the q8_1 image takes rows of whole 256s");
    auto* const qy = static_cast<uint8_t*>(q_y);
    const unsigned long long* mir =
        g_mirror_table != nullptr && in_mirror_table(res) ? g_mirror_table + (res - g_mirror_res) : nullptr;
    int32_t* use =
        g_mirror_usage != nullptr && in_mirror_table(res) ? g_mirror_usage + (res - g_mirror_res) : nullptr;
    const ResidentPlanArgs a{ids, n_tok * 10, 10, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring, mir,
                             use};
    auto& q = Q(stream);
    const auto e = n_expert == 512
        ? (n_tok <= 4 ? launch_resident_plan_top10<128, 16>(q, logits, ids, w, n_tok, a, q_x, q_n8, qy)
                      : launch_resident_plan_top10<256, 16>(q, logits, ids, w, n_tok, a, q_x, q_n8, qy))
        : (n_tok <= 4 ? launch_resident_plan_top10<128, 8>(q, logits, ids, w, n_tok, a, q_x, q_n8, qy)
                      : launch_resident_plan_top10<256, 8>(q, logits, ids, w, n_tok, a, q_x, q_n8, qy));
    done(stream, e, "resident_plan_top10");
}

void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    Q(stream).single_task([=] {
        if (read_host(skip) == value) return;
        while (read_host(flag) < value) {
        }
    });
}

void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    const int ni = (int) n;
    Q(stream).parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(128)]] {
        if (*reinterpret_cast<const volatile uint32_t*>(skip) == value) return;
        for (int i = (int) it.get_local_id(0); i < ni; i += 128) dst[i] = reinterpret_cast<const volatile int32_t*>(src)[i];
    });
}

void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    // 16-byte reads, and `skip` read once a group: read by every item it crossed PCIe for each, and the RTX 4070
    // took 824 us for 10 rows of 2560 against 37
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const long long n4 = n / 4;   // the CUDA kernel moved whole float4s: n is a multiple of 4
    const size_t groups = (size_t) std::min<long long>((n4 + 255) / 256, 64);
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(256)]] {
        uint32_t flag = 0;
        if (it.get_local_id(0) == 0) flag = *reinterpret_cast<const volatile uint32_t*>(skip);
        const bool zero = sycl::group_broadcast(it.get_group(), flag) == value;
        const long long step = (long long) it.get_global_range(0);
        for (long long i = (long long) it.get_global_id(0); i < n4; i += step)
            reinterpret_cast<f32x4*>(dst)[i] = zero ? f32x4(0.0f) : reinterpret_cast<const volatile f32x4*>(src)[i];
    });
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    const auto e = Q(stream).parallel_for(sycl::range<2>((size_t) n_tok, (size_t) (n_embd * hc)), [=](sycl::id<2> id) {
        const int t = (int) id[0];
        const int64_t i = (int64_t) id[1];
        R[(size_t) t * n_embd * hc + i] = x[(size_t) t * n_embd + i % n_embd];
    });
    done(stream, e, "broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const auto e = Q(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int idx = *index;
        if (idx < 0) return;
        dst[id] = src[(size_t) idx * stride + id];
    });
    done(stream, e, "copy_indexed");
}

namespace {
// fetch_blobs' work-groups (of 256): the loads wait on the link, not the GPU, so a few work-groups keep enough of them
// in flight (the RTX 4070's PCIe 4.0 x4 is full at 6 of them, the B70's Gen5 x16 at 20), and the rest of the GPU is
// left to the VRAM hits that run beside this kernel (verify.cpp's fetch branch): with upstream's fixed 384 the hits
// took half again as long beside it (RTX 4070, IQ3_XXS 32K: the window 58.6 ms either way, 56.4 with 6).
// fetch_blobs_tune measures the device once; until then two a compute unit.  STRATA_FETCH_GROUPS=N fixes the count.
core::PerDevice<int>& fetch_groups() {
    static core::PerDevice<int> groups;
    return groups;
}
int fetch_groups_fixed() {
    static const int fixed = [] {
        const char* v = strata::env_get("FETCH_GROUPS");
        const long f = v == nullptr ? 0 : std::strtol(v, nullptr, 10);
        return f > 0 ? (int) std::min(f, 4096L) : 0;
    }();
    return fixed;
}
int fetch_groups_default(sycl::queue& q) {
    return std::max(16, 2 * (int) q.get_device().get_info<sycl::info::device::max_compute_units>());
}
sycl::event fetch_blobs_on(sycl::queue& q, const unsigned long long* src, const int32_t* n, uint8_t* dst, long long per,
                           int cap, size_t groups, const unsigned long long* dst_slots = nullptr) {
    // a 16-byte clang vector: through sycl::uint4, NVPTX moved each 16 bytes as two 8-byte loads, and these loads
    // cross PCIe (RTX 4070: 858 us a call against upstream's 801)
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    auto* d = reinterpret_cast<u32x4*>(dst);
    const size_t items = groups * 256;
    const long long limit = (long long) cap;
    return q.parallel_for(sycl::nd_range<1>(items, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(256)]] {
        const long long nb = (long long) *n < limit ? (long long) *n : limit;
        const long long total = nb * per;
        const long long stride = (long long) it.get_global_range(0);
        for (long long i = (long long) it.get_global_id(0); i < total; i += stride) {
            const long long k = i / per, off = i - k * per;
            if (k < 0 || k >= limit) break;
            const unsigned long long ad = dst_slots != nullptr ? dst_slots[k] : 0ull;
            u32x4* out_k = ad != 0ull ? reinterpret_cast<u32x4*>(ad) : (d + k * per);
            out_k[off] = reinterpret_cast<const u32x4*>(src[k])[off];
        }
    });
}
}  // namespace

void fetch_blobs_tune(void* stream) {
    auto& q = Q(stream);
    fetch_groups().get(q.get_device(), [&] {
        if (const int fixed = fetch_groups_fixed(); fixed > 0) return fixed;
        // two blobs of 2 MiB from host memory, as a layer's PCIe share; each count 8 launches in a row, the best of
        // 4 rounds after a warm-up; the smallest count within 2% of the fastest is kept
        constexpr long long blob = 2ll << 20, per = blob / 16;
        constexpr int nb = 2;
        const int most = fetch_groups_default(q);
        auto* host = static_cast<uint8_t*>(sycl::malloc_host((size_t) nb * blob, q.get_context()));
        auto* dst = sycl::malloc_device<uint8_t>((size_t) nb * blob, q);
        auto* src = sycl::malloc_device<unsigned long long>(nb, q);
        auto* n = sycl::malloc_device<int32_t>(1, q);
        struct FetchGuard {
            uint8_t *host, *dst;
            unsigned long long* src;
            int32_t* n;
            sycl::queue& q;
            ~FetchGuard() {
                if (host != nullptr) sycl::free(host, q);
                if (dst != nullptr) sycl::free(dst, q);
                if (src != nullptr) sycl::free(src, q);
                if (n != nullptr) sycl::free(n, q);
            }
        } guard{host, dst, src, n, q};
        if (host == nullptr || dst == nullptr || src == nullptr || n == nullptr) return most;
        std::memset(host, 1, (size_t) nb * blob);
        unsigned long long tab[nb];
        for (int k = 0; k < nb; ++k) tab[k] = (unsigned long long) (host + (size_t) k * blob);
        q.memcpy(src, tab, sizeof tab);
        q.memcpy(n, &nb, sizeof nb).wait();
        std::vector<int> counts;
        for (int g = 4; g < most; g = g < 8 ? g + 2 : g + g / 2) counts.push_back(g);
        counts.push_back(most);
        std::vector<double> t_min(counts.size(), 0.0);
        for (int round = 0; round < 5; ++round)
            for (size_t c = 0; c < counts.size(); ++c) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 8; ++i) fetch_blobs_on(q, src, n, dst, per, nb, (size_t) counts[c]);
                q.wait();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (round > 0 && (t_min[c] == 0.0 || us < t_min[c])) t_min[c] = us;
            }
        const double best = *std::min_element(t_min.begin(), t_min.end());
        size_t pick = counts.size() - 1;
        for (size_t c = 0; c < counts.size(); ++c)
            if (t_min[c] <= best * 1.02) { pick = c; break; }
        std::fprintf(stderr, "xestrata: the PCIe share's fetch runs %d work-groups (%.1f GB/s; %d: %.1f GB/s)\n", counts[pick],
                     (double) nb * blob * 8 / t_min[pick] / 1e3, most, (double) nb * blob * 8 / t_min.back() / 1e3);
        return counts[pick];
    });
}

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream,
                 const unsigned long long* dst_slots) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) fail("fetch_blobs: blob size must be a multiple of 16");
    auto& q = Q(stream);
    const int fixed = fetch_groups_fixed();
    const int groups = fixed > 0 ? fixed : fetch_groups().get(q.get_device(), [&] { return fetch_groups_default(q); });
    done(stream, fetch_blobs_on(q, src, n, dst, (long long) (blob_bytes / 16), cap, (size_t) groups, dst_slots),
         "fetch_blobs");
}

void fetch_r1q2_blobs(const unsigned long long* src, const int32_t* count, uint8_t* dst, int64_t stride, int cap,
                      const int32_t* starts, const int32_t* entries, const int32_t* route_ids, const uint8_t* k_pairs,
                      int n_embd, int n_ff, void* stream) {
    if (cap <= 0) return;
    if (stride <= 0 || stride % 16 || n_embd <= 0 || n_embd % 128 || n_ff <= 0 || n_ff % 128)
        fail("fetch_r1q2_blobs: invalid geometry");
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    auto& q = Q(stream);
    const int fixed = fetch_groups_fixed();
    const int groups = fixed > 0 ? fixed : fetch_groups().get(q.get_device(), [&] { return fetch_groups_default(q); });
    const size_t items = (size_t) groups * 256, per = (size_t) stride / 16;
    auto event = q.parallel_for(sycl::nd_range<1>(items, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(256)]] {
        // the groups this window fetches, not the staging's cap: a layer with no PCIe share (every expert in VRAM)
        // walked cap x stride / 16 items for nothing, 80 us a layer on the B70 (Sync-S, 2026-11-20)
        const size_t n = (size_t) sycl::clamp(*count, 0, cap);
        for (size_t i = it.get_global_linear_id(); i < n * per; i += items) {
            const size_t g = i / per, off = i % per;
            // The host-built plan supplies in-range entry, route and expert indices for each fetched group.
            const int expert = route_ids[entries[starts[g]]];  // NOLINT(clang-analyzer-security.ArrayBound)
            const size_t gk = k_pairs[(size_t) 2 * expert], dk = k_pairs[(size_t) 2 * expert + 1];
            const size_t gb = (size_t) n_embd / 128, db = (size_t) n_ff / 128;
            const size_t codes = 2 * (size_t) n_ff * gb * 4 * gk + (size_t) n_embd * db * 4 * dk;
            const size_t gu = (size_t) n_ff * 2 + gb * 2 + (size_t) n_ff * ((gb + 3) / 4);
            const size_t ds = (size_t) n_embd * 2 + db * 2 + (size_t) n_embd * ((db + 3) / 4);
            const size_t bytes = (((codes + 15) & ~(size_t) 15) + 2 * gu + ds + 255) & ~(size_t) 255;
            if (off < bytes / 16) reinterpret_cast<u32x4*>(dst)[i] = reinterpret_cast<const u32x4*>(src[g])[off];
        }
    });
    done(stream, event, "fetch_r1q2_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst_slots) {
    const unsigned long long b = (unsigned long long) base;
    const long long bytes = (long long) blob_bytes;
    const auto e = Q(stream).parallel_for(sycl::range<1>(128), [=](sycl::id<1> id) {
        const int k = (int) id[0];
        if (k < *n) {
            const unsigned long long ad = dst_slots != nullptr ? dst_slots[k] : 0ull;
            ptr[k] = ad != 0ull ? ad : b + (unsigned long long) k * (unsigned long long) bytes;
        }
    });
    done(stream, e, "rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* ex, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    const auto e = Q(stream).parallel_for(sycl::range<2>((size_t) n_tok, (size_t) (n_embd * hc)), [=](sycl::id<2> id) {
        const int t = (int) id[0];
        const int64_t i = (int64_t) id[1];
        R[(size_t) t * n_embd * hc + i] = h[(size_t) t * n_embd * hc + i] + ex[(size_t) t * n_embd + i % n_embd];
    });
    done(stream, e, "add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) fail("ident_hits: n out of range");
    const auto e = Q(stream).parallel_for(sycl::range<1>(1024), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        if (i < n) { slot[i] = ids[i]; dst[i] = i; }
        if (i == 0) *count = n;
    });
    done(stream, e, "ident_hits");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    const size_t items = (size_t) 16 * 256;
    const auto e = Q(stream).parallel_for(sycl::range<1>(items), [=](sycl::id<1> id) {
        const int row = *row_dev;
        for (int64_t i = (int64_t) id[0]; i < R_stride; i += (int64_t) items) R_dst[i] = R_src[(size_t) row * R_stride + i];
        if (id[0] == 0) {
            const int32_t tok = ids[row];
            *tok_dst = tok;
            // the token last: the drafter reads the probability once the token is there (MtpDrafter::draft)
            if (probs != nullptr && out_p != nullptr) reinterpret_cast<volatile float*>(out_p)[j] = probs[row];
            sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
            if (out != nullptr) reinterpret_cast<volatile int32_t*>(out)[j] = tok;
        }
    });
    done(stream, e, "mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    const auto e = Q(stream).single_task([=] {
        const int32_t f = reinterpret_cast<const volatile int32_t*>(force)[j];
        if (f >= 0) *tok = f;
    });
    done(stream, e, "force_token");
}

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    const size_t items = (size_t) 16 * 256;
    const auto e = Q(stream).parallel_for(sycl::range<1>(items), [=](sycl::id<1> id) {
        const int64_t row = *row_dev;
        if (row == 0) return;   // already there
        for (int64_t i = (int64_t) id[0]; i < a_n + b_n + c_n; i += (int64_t) items) {
            if (i < a_n) a[i] = a[row * a_n + i];
            else if (i < a_n + b_n) b[i - a_n] = b[row * b_n + (i - a_n)];
            else c[i - a_n - b_n] = c[row * c_n + (i - a_n - b_n)];
        }
    });
    done(stream, e, "copy_row_to_first");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream,
                 const int32_t* id_map) {
    // the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
    auto launch = [&](auto elem) {
        using E = decltype(elem);
        const long long row_e = (long long) row_bytes / (long long) sizeof(E);
        const E* s = reinterpret_cast<const E*>(src);
        E* d = reinterpret_cast<E*>(dst);
        const long long total = (long long) n * row_e;
        return Q(stream).parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> id) {
            const long long i = (long long) id[0], r = i / row_e, o = i - r * row_e;
            const long long raw = ids[r];   // -1: no row (topk's mark for a slot it could not fill), zeros
            const long long at = raw >= 0 ? (id_map != nullptr ? (long long) id_map[raw] : raw) : -1;
            d[i] = at >= 0 ? s[at * row_e + o] : E{};
        });
    };
    if (n <= 0) return;
    sycl::event e;
    if (row_bytes % 16 == 0) e = launch(sycl::uint4{});
    else if (row_bytes % 4 == 0) e = launch(uint32_t{});
    else e = launch(uint8_t{});
    done(stream, e, "gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    const auto e = Q(stream).parallel_for(sycl::range<1>(64), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        if (i < n) ids[i] = table[ids[i]];
    });
    done(stream, e, "map_ids");
}

namespace {
template <int WG>
sycl::event row_top_prob_launch(sycl::queue& q, const float* logits, int n_rows, int n_vocab, const int32_t* ids,
                                float* probs) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(sycl::range<1>(WG / 32), h);
        h.parallel_for<TopProbKernel<WG>>(sycl::nd_range<1>((size_t) n_rows * WG, WG),
                                          [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* l = logits + (size_t) t * n_vocab;
            const float m = l[ids[t]];
            float s = 0.0f;
            for (int i = tid; i < n_vocab; i += WG) s += sycl::exp(l[i] - m);
            s = warp_sum(sg, s);
            if ((tid & 31) == 0) part[tid >> 5] = s;
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < WG / 32; ++w) tot += part[w];
                probs[t] = 1.0f / tot;
            }
        });
    });
}
}  // namespace

namespace {
// row_top_prob over SPLIT work-groups a row (upstream 3e4aa1d6: one group a row left most of the GPU idle on the draft
// head's 40,525 tokens).  Group b holds the one-group kernel's work-items [b * WG / SPLIT, (b + 1) * WG / SPLIT) with
// their stride WG, so each sub-group's sum is the one-group kernel's; they go to the row's slots in a device scratch,
// and the row's last group (a counter it resets) adds the WG / 32 sums in the same order: the same bits.
constexpr int TOP_SPLIT = 8;
struct TopScratch { float* part; uint32_t* count; };
TopScratch top_scratch(sycl::queue& q) {
    static core::PerDevice<TopScratch> per_device;
    return per_device.get(q.get_device(), [&q] {
        const size_t rows = kVerifyMaxT;
        TopScratch t{};
        t.part = sycl::malloc_device<float>(rows * 32, q.get_device(), q.get_context());
        t.count = sycl::malloc_device<uint32_t>(rows, q.get_device(), q.get_context());
        if (!t.part || !t.count) throw core::DeviceError("row_top_prob: device allocation failed");
        sycl::queue init(q.get_context(), q.get_device());   // not the caller's queue: it may be recording a graph
        init.memset(t.count, 0, rows * sizeof(uint32_t)).wait();
        return t;
    });
}
template <int WG>
sycl::event row_top_prob_split(sycl::queue& q, const float* logits, int n_rows, int n_vocab, const int32_t* ids,
                               float* probs, TopScratch sc) {
    constexpr int LW = WG / TOP_SPLIT;
    static_assert(LW % 32 == 0, "whole sub-groups a group");
    return q.parallel_for(sycl::nd_range<1>((size_t) n_rows * TOP_SPLIT * LW, LW),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(LW), sycl::reqd_sub_group_size(WARP)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int grp = (int) it.get_group(0), t = grp / TOP_SPLIT, b = grp % TOP_SPLIT;
        const int tid = b * LW + (int) it.get_local_id(0);   // the one-group kernel's work-item
        const float* l = logits + (size_t) t * n_vocab;
        const float m = l[ids[t]];
        float s = 0.0f;
        for (int i = tid; i < n_vocab; i += WG) s += sycl::exp(l[i] - m);
        s = warp_sum(sg, s);
        if ((tid & 31) == 0) sc.part[t * 32 + (tid >> 5)] = s;
        // the last of the row's groups to finish adds the sums
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        sycl::group_barrier(it.get_group());
        if (it.get_local_id(0) != 0) return;
        // relaxed, ordered by the release fence above and the acquire fence below: intel/llvm v7.2.0's NVPTX backend
        // refuses an acquire or release atomic for sm_60 and older (Pascal, the cuda12.4 package's link stopped there)
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> cnt(sc.count[t]);
        if (cnt.fetch_add(1u) != TOP_SPLIT - 1) return;
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
        float tot = 0.0f;
        for (int w = 0; w < WG / 32; ++w) tot += sc.part[t * 32 + w];
        probs[t] = 1.0f / tot;
        cnt.store(0u);
    });
}
}  // namespace

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    auto& q = Q(stream);
    const int wg = xe::work_group_upto_1024(q);   // the draft probabilities sum in another order below 1024
    static const bool split = [] {   // STRATA_TOP_PROB_SPLIT=0: one work-group a row
        const char* v = strata::env_get("TOP_PROB_SPLIT");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    // the split for the main model's head (248,320 tokens: RTX 4070 15.1 -> 10.2 us a row, B70 38.95 -> 38.79), not
    // for a draft head's subset (40,525: the RTX 4070 3.98 -> 3.52 us, the B70 7.60 -> 7.85)
    constexpr int kSplitMinVocab = 65536;
    if (split && n_rows <= kVerifyMaxT && n_vocab >= kSplitMinVocab) {
        const TopScratch sc = top_scratch(q);
        const auto e = wg == 1024 ? row_top_prob_split<1024>(q, logits, n_rows, n_vocab, ids, probs, sc)
                       : wg == 512 ? row_top_prob_split<512>(q, logits, n_rows, n_vocab, ids, probs, sc)
                                   : row_top_prob_split<256>(q, logits, n_rows, n_vocab, ids, probs, sc);
        done(stream, e, "row_top_prob");
        return;
    }
    // one work-group a row: also as many work-items as the kernel itself takes (its groups are WG; the split's are
    // WG / TOP_SPLIT)
    const int one = xe::work_group_upto_1024<TopProbKernel>(q);
    const auto e = one == 1024 ? row_top_prob_launch<1024>(q, logits, n_rows, n_vocab, ids, probs)
                   : one == 512 ? row_top_prob_launch<512>(q, logits, n_rows, n_vocab, ids, probs)
                                : row_top_prob_launch<256>(q, logits, n_rows, n_vocab, ids, probs);
    done(stream, e, "row_top_prob");
}

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream, bool sticky) {
    if (n_rows <= 0 || n <= 0) return;
    constexpr int WG = 256;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    // work-group (b, row) scans [b * per_block, +per_block) of its row and writes its own word.  The test is on the
    // bits (exponent all ones), so a fast-math build cannot fold it away.
    const auto e = Q(stream).parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_rows, (size_t) kNonfiniteBlocks * WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, WG)]] {
            const int row = (int) it.get_group(0), b = (int) it.get_group(1);
            const float* l = logits + (size_t) row * (size_t) n;
            const int lo = b * per_block, hi = sycl::min(n, lo + per_block);
            bool bad = false;
            for (int v = lo + (int) it.get_local_id(1); v < hi; v += WG)
                bad |= (sycl::bit_cast<uint32_t>(l[v]) & 0x7f800000u) == 0x7f800000u;
            bad = sycl::any_of_group(it.get_group(), bad);
            if (it.get_local_id(1) != 0) return;
            if (sticky) {
                if (bad) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                          sycl::access::address_space::global_space>(*flags).store(1);
            } else {
                flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
            }
        });
    done(stream, e, "logits_nonfinite_rows");
}

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    const long long stride = (long long) ids_stride;
    const auto e = Q(stream).parallel_for(
        sycl::nd_range<2>({(size_t) n, (size_t) 8 * 256}, {1, 256}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 256)]] {
        const int q = (int) it.get_group(0);
        int32_t* st = steps + (size_t) q * 4;
        const int n_kv = st[1];
        const int start = n_kv > window ? n_kv - window : 0;
        const int width = n_kv - start;
        for (int jj = (int) it.get_global_id(1); jj < width; jj += (int) it.get_global_range(1))
            ids[q * stride + jj] = start + jj;
        sycl::group_barrier(it.get_group());
        if (it.get_group(1) == 0 && it.get_local_id(1) == 0) st[3] = width;
    });
    done(stream, e, "window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    const auto e = Q(stream).parallel_for(sycl::range<1>(64), [=](sycl::id<1> id) {
        const int i = (int) id[0];
        if (i >= n) return;
        const int c = cells[i];
        steps[i * 4 + 0] = c;
        steps[i * 4 + 1] = c + 1;
        steps[i * 4 + 2] = (c + 1) / 4;
        steps[i * 4 + 3] = c + 1;
    });
    done(stream, e, "dense_steps");
}

void head_sketch_pack_bf16(const uint16_t* bf16_rows, uint32_t* bits, float* scale, int64_t row0, int64_t n_chunk,
                           int n_in, void* stream) {
    if (!bf16_rows || !bits || !scale || n_chunk <= 0 || n_in <= 0 || n_in % 32 != 0)
        fail("head_sketch_pack_bf16: invalid arguments");
    const int W = n_in / 32;
    constexpr int WARPS_WG = 8;
    constexpr int WG = WARPS_WG * WARP;
    const size_t n_wg = (size_t) ((n_chunk + WARPS_WG - 1) / WARPS_WG);
    const auto e = Q(stream).submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int wid = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int64_t r = (int64_t) it.get_group(0) * WARPS_WG + wid;
            if (r >= n_chunk) return;
            const int64_t row = row0 + r;
            const int64_t g = row / 32;
            const int rl = (int) (row % 32);
            const uint16_t* src = bf16_rows + (size_t) r * (size_t) n_in;
            float abs_sum = 0.0f;
            for (int w = lane; w < W; w += WARP) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(src + (size_t) w * 32);
                uint32_t m = 0u;
#pragma unroll
                for (unsigned j = 0; j < 16u; ++j) {
                    const uint32_t u = p[j];
                    const float v0 = sycl::bit_cast<float>(u << 16u);
                    const float v1 = sycl::bit_cast<float>(u & 0xffff0000u);
                    abs_sum += sycl::fabs(v0) + sycl::fabs(v1);
                    if (v0 >= 0.0f) m |= (1u << (2u * j));
                    if (v1 >= 0.0f) m |= (1u << (2u * j + 1u));
                }
                bits[((size_t) g * (size_t) W + (size_t) w) * 32 + (size_t) rl] = m;
            }
            abs_sum = warp_sum(sg, abs_sum);
            if (lane == 0) scale[row] = abs_sum / (float) n_in;
        });
    });
    done(stream, e, "head_sketch_pack_bf16");
}

namespace {
template <int NT>
sycl::event launch_head_sketch_multi(sycl::queue& q, const HeadSketch& sk, const void* x_q8_1, float* approx_logits,
                                     int32_t* cand, int max_cand, uint32_t* scratch) {
    constexpr int WG = 256;
    constexpr int WARPS_WG = WG / WARP;
    const int W = sk.n_in / 32;
    const int64_t n_rows = sk.n_rows;
    const int64_t n_wg = (n_rows + WG - 1) / WG;
    const uint32_t* bits = sk.bits;
    const float* scale = sk.scale;
    const uint8_t* xq = static_cast<const uint8_t*>(x_q8_1);
    const size_t x_tok_bytes = (size_t) W * 36;
    float* wg_max = reinterpret_cast<float*>(scratch);
    float* gmax = wg_max + (size_t) 8 * (size_t) n_wg;
    uint32_t* hist = reinterpret_cast<uint32_t*>(gmax + 8);
    uint32_t* meta = hist + 256;

    // 1. Score all rows in a single pass over the 1-bit sketch, write approx_logits, and record per-WG max.
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::int4, 1> lq(sycl::range<1>((size_t) NT * (size_t) W * 2), h);
        sycl::local_accessor<float, 1> ld(sycl::range<1>((size_t) NT * (size_t) W), h);
        sycl::local_accessor<float, 1> lall(sycl::range<1>(NT), h);
        sycl::local_accessor<float, 1> wmax(sycl::range<1>((size_t) NT * WARPS_WG), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const int wid = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int total_i4 = NT * W * 2;
            for (int i = tid; i < total_i4; i += WG) {
                const int t = i / (W * 2);
                const int rem = i - t * (W * 2);
                const uint8_t* b = xq + (size_t) t * x_tok_bytes + (size_t) (rem / 2) * 36 + 4 + (size_t) (rem % 2) * 16;
                const auto* p = reinterpret_cast<const int32_t*>(b);
                lq[i] = sycl::int4(p[0], p[1], p[2], p[3]);
            }
            if (wid < NT) {
                const int t = wid;
                float all = 0.0f;
                for (int w = lane; w < W; w += WARP) {
                    const sycl::half2 ds =
                        *reinterpret_cast<const sycl::half2*>(xq + (size_t) t * x_tok_bytes + (size_t) w * 36);
                    ld[t * W + w] = (float) ds[0];
                    all += (float) ds[1];
                }
                all = warp_sum(sg, all);
                if (lane == 0) lall[t] = all;
            }
            sycl::group_barrier(it.get_group());
            const int64_t row = (int64_t) it.get_group(0) * WG + tid;
            const int64_t g = row / 32;
            const int rl = (int) (row % 32);
            float acc[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
            if (row < sk.n_pad) {
                for (int w = 0; w < W; ++w) {
                    const uint32_t m = bits[((size_t) g * (size_t) W + (size_t) w) * 32 + (size_t) rl];
                    const int m0 = (int) (((m & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m1 = (int) ((((m >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m2 = (int) ((((m >> 8u) & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m3 = (int) ((((m >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m4 = (int) ((((m >> 16u) & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m5 = (int) ((((m >> 20u) & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m6 = (int) ((((m >> 24u) & 0xFu) * 0x00204081u) & 0x01010101u);
                    const int m7 = (int) (((m >> 28u) * 0x00204081u) & 0x01010101u);
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int base_i = (t * W + w) * 2;
                        const sycl::int4 x0 = lq[base_i];
                        const sycl::int4 x1 = lq[base_i + 1];
                        int set = 0;
                        set = xe::dp4a(m0, x0.x(), set);
                        set = xe::dp4a(m1, x0.y(), set);
                        set = xe::dp4a(m2, x0.z(), set);
                        set = xe::dp4a(m3, x0.w(), set);
                        set = xe::dp4a(m4, x1.x(), set);
                        set = xe::dp4a(m5, x1.y(), set);
                        set = xe::dp4a(m6, x1.z(), set);
                        set = xe::dp4a(m7, x1.w(), set);
                        acc[t] = sycl::fma(ld[t * W + w], (float) set, acc[t]);
                    }
                }
            }
            const float rsc = row < n_rows ? scale[row] : 0.0f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float s = row < n_rows ? rsc * (2.0f * acc[t] - lall[t]) : -INFINITY;
                if (row < n_rows) approx_logits[(size_t) t * (size_t) n_rows + (size_t) row] = s;
                float wm = s;
                for (unsigned o = 16u; o > 0u; o >>= 1u) wm = sycl::fmax(wm, strata_shfl_xor(sg, wm, (int) o));
                if (lane == 0) wmax[t * WARPS_WG + wid] = wm;
            }
            sycl::group_barrier(it.get_group());
            if (tid < NT) {
                float gm = wmax[(size_t) tid * WARPS_WG];
#pragma unroll
                for (int w2 = 1; w2 < WARPS_WG; ++w2) gm = sycl::fmax(gm, wmax[(size_t) tid * WARPS_WG + w2]);
                wg_max[(size_t) tid * (size_t) n_wg + it.get_group(0)] = gm;
            }
        });
    });

    // 2. Reduce global max per token, clear 256-bin histogram, and pre-fill cand with -1.
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const int wid = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            hist[tid] = 0u;
            if (tid < 4) meta[tid] = 0u;
            for (int i = tid; i < max_cand; i += WG) cand[i] = -1;
            if (wid < NT) {
                float gm = -INFINITY;
                const float* wm = wg_max + (size_t) wid * (size_t) n_wg;
                for (int64_t g2 = lane; g2 < n_wg; g2 += WARP) gm = sycl::fmax(gm, wm[g2]);
                for (unsigned o = 16u; o > 0u; o >>= 1u) gm = sycl::fmax(gm, strata_shfl_xor(sg, gm, (int) o));
                if (lane == 0) gmax[wid] = gm;
            }
        });
    });

    // 3. Build 256-bin global histogram of union score max_t(approx_logits[t, row] - gmax[t]) in [-31.875, 0] (0.125/bin).
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> lhist(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const int tid = (int) it.get_local_id(0);
            lhist[tid] = 0u;
            sycl::group_barrier(it.get_group());
            const int64_t row = (int64_t) it.get_group(0) * WG + tid;
            if (row < n_rows) {
                float us = approx_logits[(size_t) row] - gmax[0];
#pragma unroll
                for (int t = 1; t < NT; ++t)
                    us = sycl::fmax(us, approx_logits[(size_t) t * (size_t) n_rows + (size_t) row] - gmax[t]);
                const float d = -us;
                const int b = d <= 0.0f ? 0 : (d >= 31.875f ? 255 : (int) (d * 8.0f));
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(lhist[b])
                    .fetch_add(1u);
            }
            sycl::group_barrier(it.get_group());
            const uint32_t c = lhist[tid];
            if (c != 0u) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(hist[tid])
                    .fetch_add(c);
            }
        });
    });

    // 4. Find threshold bin: all rows with bin < thr fit unconditionally in [0, acc); bin == thr fills [acc, max_cand).
    q.submit([&](sycl::handler& h) {
        h.single_task([=]() {
            uint32_t acc = 0u;
            uint32_t thr = 256u;
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint32_t c = hist[b];
                if (acc + c > (uint32_t) max_cand) { thr = b; break; }
                acc += c;
            }
            meta[0] = thr;
            meta[1] = 0u;
            meta[2] = acc;
        });
    });

    // 5. Emit globally selected candidate row IDs into cand[0..max_cand).
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const int64_t row = (int64_t) it.get_group(0) * WG + (int64_t) it.get_local_id(0);
            if (row >= n_rows) return;
            const uint32_t thr = meta[0];
            float us = approx_logits[(size_t) row] - gmax[0];
#pragma unroll
            for (int t = 1; t < NT; ++t)
                us = sycl::fmax(us, approx_logits[(size_t) t * (size_t) n_rows + (size_t) row] - gmax[t]);
            const float d = -us;
            const uint32_t b = (uint32_t) (d <= 0.0f ? 0 : (d >= 31.875f ? 255 : (int) (d * 8.0f)));
            if (b < thr) {
                const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                      sycl::access::address_space::global_space>(meta[1])
                                         .fetch_add(1u);
                if (pos < (uint32_t) max_cand) cand[pos] = (int32_t) row;
            } else if (b == thr) {
                const uint32_t pos = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                      sycl::access::address_space::global_space>(meta[2])
                                         .fetch_add(1u);
                if (pos < (uint32_t) max_cand) cand[pos] = (int32_t) row;
            }
        });
    });
}
}  // namespace

void head_sketch_candidates_multi(const HeadSketch& sk, const void* x_q8_1, int n_tok, float* approx_logits,
                                  int32_t* cand, int max_cand, uint32_t* scratch, void* stream) {
    if (!sk.bits || !sk.scale || !x_q8_1 || !approx_logits || !cand || !scratch || sk.n_in % 32 != 0 ||
        sk.n_rows <= 0 || sk.n_pad % 256 != 0 || n_tok < 1 || n_tok > 8 || max_cand < 1)
        fail("head_sketch_candidates_multi: invalid arguments");
    auto& q = Q(stream);
    sycl::event e;
    switch (n_tok) {
        case 1: e = launch_head_sketch_multi<1>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        case 2: e = launch_head_sketch_multi<2>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        case 3: e = launch_head_sketch_multi<3>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        case 4: e = launch_head_sketch_multi<4>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        case 5: e = launch_head_sketch_multi<5>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        case 6: e = launch_head_sketch_multi<6>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        case 7: e = launch_head_sketch_multi<7>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
        default: e = launch_head_sketch_multi<8>(q, sk, x_q8_1, approx_logits, cand, max_cand, scratch); break;
    }
    done(stream, e, "head_sketch_candidates_multi");
}

void scatter_indexed_rows(const float* src, const int32_t* cand, int n_cand, int n_tok, float* dst, int n_vocab,
                          void* stream) {
    if (!src || !cand || !dst || n_cand <= 0 || n_tok <= 0 || n_vocab <= 0)
        fail("scatter_indexed_rows: invalid arguments");
    const size_t total = (size_t) n_cand * (size_t) n_tok;
    const size_t wg = 256;
    const size_t n_wg = (total + wg - 1) / wg;
    const auto e = Q(stream).submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * wg, wg), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const int t = (int) (idx / (size_t) n_cand);
            const int i = (int) (idx - (size_t) t * (size_t) n_cand);
            const int32_t row = cand[i];
            if (row >= 0 && row < n_vocab)
                dst[(size_t) t * (size_t) n_vocab + (size_t) row] = src[idx];
        });
    });
    done(stream, e, "scatter_indexed_rows");
}

// The stage stamps: %globaltimer (nanoseconds) where the kernel is compiled for NVPTX, whose devices report no
// device-scope clock; elsewhere the device-scope clock, which counts device ticks (stamps are compared with one
// another, and converting them to time needs the tick rate, which is not established here).
namespace {
struct StampKernel {
    unsigned long long* buf;
    int i;
    void operator()() const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        buf[i] = t;
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
        // the HIP adapter reports no device-scope clock aspect; the GPU's constant-rate REALTIME counter (100 MHz on
        // RDNA, HIP's wall_clock64) is read by the kernel, so the stage profile works on AMD too
        buf[i] = (unsigned long long) __builtin_readsteadycounter();
#elif defined(__SYCL_DEVICE_ONLY__) && !defined(__AMDGCN__)
        // the clock's SPIR-V itself, not sycl_ext_oneapi_clock's clock<>(): that one marks the kernel as needing the
        // clock aspect, which the runtime checks before the build, and Level Zero does not list it on a GPU whose
        // compiler runs the op (the B70, IGC 2.28); the scope is the extension's device scope
        buf[i] = (unsigned long long) __spirv_ReadClockKHR(
            static_cast<int>(sycl::ext::oneapi::experimental::clock_scope::device));
#else
        buf[i] = 0;
#endif
    }
};
}  // namespace

void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (!gpu_stamp_available()) fail("gpu_stamp: the device has no clock a kernel reads");
    Q(stream).single_task(StampKernel{buf, i});
}

// A Level Zero device may not list the clock aspect yet run the clock's SPIR-V (the B70 with IGC 2.28: a 550 MHz
// device clock, 2026-10-24), so where the aspect is missing the stamp kernel is built once for the device, and the
// clock is there when the build goes through.  The HIP backend's clock reads 0 (the extension's own stub): no stamps.
bool gpu_stamp_available() {
    static core::PerDevice<bool> per_device;
    const sycl::device d = core::Runtime::get().compute().get_device();
    if (d.get_backend() == sycl::backend::ext_oneapi_cuda) return true;   // %globaltimer
    if (d.get_backend() == sycl::backend::ext_oneapi_hip) return true;    // __builtin_readsteadycounter
#ifdef SYCL_EXT_ONEAPI_CLOCK
    return per_device.get(d, [&d] {
        if (d.has(sycl::aspect::ext_oneapi_clock_device)) return true;
        try {
            const auto ctx = core::Runtime::get().compute().get_context();
            (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctx, {d}, {sycl::get_kernel_id<StampKernel>()});
            return true;
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "xestrata verify: the stamp kernel does not build on this device (%s)\n", e.what());
            return false;
        }
    });
#else
    return false;
#endif
}

namespace {
inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (u & 0x007fffffu) ? (uint16_t) ((u >> 16) | 0x0040u) : (uint16_t) (u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}
inline float bf16_to_f32_exact(uint16_t h) {
    return sycl::bit_cast<float>((uint32_t) h << 16);
}
}  // namespace

void decode_handoff_pack(void* dst_wire, int row0, int T, size_t row_stride, bool bf16, const float* R,
                         const float* bo, const float* inj2, int64_t n_embd, int hc, void* stream) {
    if (T <= 0 || n_embd <= 0 || hc <= 0) return;
    const size_t r_elems = (size_t) hc * (size_t) n_embd;
    const size_t bo_elems = (size_t) n_embd;
    const size_t inj_elems = (size_t) hc;
    const size_t bf16_bytes = ((r_elems + bo_elems) * 2u + 15u) & ~size_t(15u);
    const size_t total_u32_per_row = row_stride / 4u;
    const size_t total = (size_t) T * total_u32_per_row;
    auto* base = static_cast<uint8_t*>(dst_wire) + (size_t) row0 * row_stride;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const size_t t = idx / total_u32_per_row;
            const size_t w = idx % total_u32_per_row;
            uint32_t* row_u32 = reinterpret_cast<uint32_t*>(base + t * row_stride);
            if (!bf16) {
                if (w < r_elems) {
                    row_u32[w] = sycl::bit_cast<uint32_t>(R[t * r_elems + w]);
                } else if (w < r_elems + bo_elems) {
                    row_u32[w] = sycl::bit_cast<uint32_t>(bo[t * bo_elems + (w - r_elems)]);
                } else if (w < r_elems + bo_elems + inj_elems) {
                    row_u32[w] = sycl::bit_cast<uint32_t>(inj2[t * inj_elems + (w - r_elems - bo_elems)]);
                } else {
                    row_u32[w] = 0u;
                }
            } else {
                const size_t byte_off = w * 4u;
                if (byte_off < bf16_bytes) {
                    const size_t e0 = w * 2u;
                    const size_t e1 = e0 + 1u;
                    auto fetch = [&](size_t eidx) -> uint16_t {
                        if (eidx < r_elems) return f32_to_bf16_rne(R[t * r_elems + eidx]);
                        if (eidx < r_elems + bo_elems) return f32_to_bf16_rne(bo[t * bo_elems + (eidx - r_elems)]);
                        return 0u;
                    };
                    const uint32_t lo = (uint32_t) fetch(e0);
                    const uint32_t hi = (uint32_t) fetch(e1);
                    row_u32[w] = lo | (hi << 16);
                } else {
                    const size_t inj_i = (byte_off - bf16_bytes) / 4u;
                    if (inj_i < inj_elems) {
                        row_u32[w] = sycl::bit_cast<uint32_t>(inj2[t * inj_elems + inj_i]);
                    } else {
                        row_u32[w] = 0u;
                    }
                }
            }
        });
    });
    done(stream, e, "decode_handoff_pack");
}

void decode_handoff_unpack(const void* src_wire, int row0, int T, size_t row_stride, bool bf16, float* R,
                           float* bo, float* inj2, int64_t n_embd, int hc, void* stream) {
    if (T <= 0 || n_embd <= 0 || hc <= 0) return;
    const size_t r_elems = (size_t) hc * (size_t) n_embd;
    const size_t bo_elems = (size_t) n_embd;
    const size_t inj_elems = (size_t) hc;
    const size_t bf16_bytes = ((r_elems + bo_elems) * 2u + 15u) & ~size_t(15u);
    const size_t elems_per_row = r_elems + bo_elems + inj_elems;
    const size_t total = (size_t) T * elems_per_row;
    const auto* base = static_cast<const uint8_t*>(src_wire) + (size_t) row0 * row_stride;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const size_t t = idx / elems_per_row;
            const size_t j = idx % elems_per_row;
            const uint8_t* row_ptr = base + t * row_stride;
            if (!bf16) {
                const float* row_f = reinterpret_cast<const float*>(row_ptr);
                const float v = row_f[j];
                if (j < r_elems) R[t * r_elems + j] = v;
                else if (j < r_elems + bo_elems) bo[t * bo_elems + (j - r_elems)] = v;
                else inj2[t * inj_elems + (j - r_elems - bo_elems)] = v;
            } else {
                if (j < r_elems) {
                    const uint16_t* row_h = reinterpret_cast<const uint16_t*>(row_ptr);
                    R[t * r_elems + j] = bf16_to_f32_exact(row_h[j]);
                } else if (j < r_elems + bo_elems) {
                    const uint16_t* row_h = reinterpret_cast<const uint16_t*>(row_ptr);
                    bo[t * bo_elems + (j - r_elems)] = bf16_to_f32_exact(row_h[j]);
                } else {
                    const float* inj_f = reinterpret_cast<const float*>(row_ptr + bf16_bytes);
                    inj2[t * inj_elems + (j - r_elems - bo_elems)] = inj_f[j - r_elems - bo_elems];
                }
            }
        });
    });
    done(stream, e, "decode_handoff_unpack");
}

void fp32_to_bf16_rows(const float* src, uint16_t* dst, size_t count, void* stream) {
    if (count == 0) return;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            const size_t i = id[0];
            dst[i] = f32_to_bf16_rne(src[i]);
        });
    });
    done(stream, e, "fp32_to_bf16_rows");
}

void bf16_to_fp32_rows(const uint16_t* src, float* dst, size_t count, void* stream) {
    if (count == 0) return;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
            const size_t i = id[0];
            dst[i] = bf16_to_f32_exact(src[i]);
        });
    });
    done(stream, e, "bf16_to_fp32_rows");
}

void helper_tok_add_guarded(float* dst, const float* src, int64_t n_elems, const uint32_t* abort_flag,
                            const uint32_t* ready_flag, void* stream) {
    if (n_elems <= 0) return;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>((size_t) n_elems), [=](sycl::id<1> id) {
            if (abort_flag != nullptr && read_host(abort_flag) != 0u) return;
            if (ready_flag != nullptr && read_host(ready_flag) >= 0x80000000u) return;
            const size_t i = id[0];
            dst[i] += src[i];
        });
    });
    done(stream, e, "helper_tok_add_guarded");
}

void init_moe_base(float* out, const float* shared, const float* shared_gate, int64_t T, int64_t n_embd,
                   bool add_to_out, void* stream) {
    if (T <= 0 || n_embd <= 0) return;
    const size_t total = (size_t) T * (size_t) n_embd;
    const size_t cols = (size_t) n_embd;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const size_t t = i / cols;
            float acc = add_to_out ? out[i] : 0.0f;
            if (shared != nullptr) {
                const float g = shared_gate != nullptr ? (1.0f / (1.0f + sycl::exp(-shared_gate[t]))) : 1.0f;
                acc = sycl::fma(shared[i], g, acc);
            }
            out[i] = acc;
        });
    });
    done(stream, e, "init_moe_base");
}

void remote_weighted_token_reduce(const float* parts, const int32_t* tok, const float* weights, int n_entries,
                                  int n_tok, int64_t n_embd, float* out, void* stream) {
    if (n_tok <= 0 || n_embd <= 0) return;
    const size_t total = (size_t) n_tok * (size_t) n_embd;
    const size_t cols = (size_t) n_embd;
    auto& q = Q(stream);
    const sycl::event e = q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(total), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const int t = (int) (idx / cols);
            const size_t col = idx % cols;
            float sum = 0.0f;
            for (int j = 0; j < n_entries; ++j) {
                if (tok[j] == t) {
                    sum += weights[j] * parts[(size_t) j * cols + col];
                }
            }
            out[idx] = sum;
        });
    });
    done(stream, e, "remote_weighted_token_reduce");
}

}  // namespace strata::kernels
