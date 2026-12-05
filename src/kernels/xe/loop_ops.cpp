// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/loop_ops.cpp - shared parameterized device-side kernels (Stage 3c: B1, B3, B4, B6, B7, B12, B14).
// Uses explicit sycl::fma and 16-lane butterfly/SLM reductions (works cleanly on both 16- and 32-wide sub-groups)
// because strata_kernels builds with -fno-fast-math -ffp-contract=off.
#include "strata/kernels/loop_ops.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_loop_ops
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define LOOP_OPS_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define LOOP_OPS_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

namespace strata::kernels {
namespace {

constexpr int kMaxAttnResSources = 16;
constexpr int kMaxAttnResQueries = 8;
constexpr int kMaxCtrlRank = 256;
constexpr int kMaxRouterExperts = 512;
constexpr int kMaxRouterTopK = 16;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

inline float lane16_sum(const sycl::sub_group& sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

template <int kWg, int kDim, class Sh>
inline float wg_sum16(const sycl::nd_item<kDim>& it, float v, Sh& sh) {
    static_assert(kWg == 128 || kWg == 256);
    constexpr int n_sg = kWg / 16;
    const auto sg = it.get_sub_group();
    const int tid = (int) it.get_local_linear_id();
    const int w = tid >> 4;
    const int l = tid & 15;
    v = lane16_sum(sg, v);
    sycl::group_barrier(it.get_group());
    if (l == 0) sh[w] = v;
    sycl::group_barrier(it.get_group());
    float r = (l < n_sg) ? (float) sh[l] : 0.0f;
    return lane16_sum(sg, r);
}

}  // namespace

void embed_norm_rows(const float* raw_emb, const float* norm_w, const uint8_t* is_img, const float* img_emb, float* out,
                     int M, int D, float eps, void* stream) {
    if (M <= 0 || D <= 0) return;
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    const bool vec4 = (D & 3) == 0 && ((reinterpret_cast<uintptr_t>(raw_emb) | reinterpret_cast<uintptr_t>(norm_w) |
                                        reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
    if (vec4 && is_img == nullptr) {
        const int D4 = D >> 2;
        const auto* src4 = reinterpret_cast<const sycl::vec<float, 4>*>(raw_emb);
        const auto* nw4 = reinterpret_cast<const sycl::vec<float, 4>*>(norm_w);
        auto* dst4 = reinterpret_cast<sycl::vec<float, 4>*>(out);
        const auto ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(16, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                               const int m = (int) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               const auto* sp = src4 + (size_t) m * (size_t) D4;
                               auto* dp = dst4 + (size_t) m * (size_t) D4;
                               float ss = 0.0f;
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto v = sp[d];
                                   ss = sycl::fma(v[0], v[0], sycl::fma(v[1], v[1], sycl::fma(v[2], v[2], sycl::fma(v[3], v[3], ss))));
                               }
                               const float inv = sycl::native::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) D + eps);
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto v = sp[d];
                                   const auto w = nw4[d];
                                   dp[d] = sycl::vec<float, 4>(v[0] * inv * w[0], v[1] * inv * w[1],
                                                               v[2] * inv * w[2], v[3] * inv * w[3]);
                               }
                           });
        });
        finish(stream, ev, "embed_norm_rows");
        return;
    }
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           float* dst = out + (size_t) m * (size_t) D;
                           if (is_img != nullptr && is_img[m] != 0) {
                               const float* src = img_emb + (size_t) m * (size_t) D;
                               for (int d = tid; d < D; d += kWg) dst[d] = src[d];
                               return;
                           }
                           const float* src = raw_emb + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) ss = sycl::fma(src[d], src[d], ss);
                           const float tot = wg_sum16<kWg>(it, ss, sh);
                           const float inv = sycl::native::rsqrt(tot / (float) D + eps);
                           for (int d = tid; d < D; d += kWg) dst[d] = src[d] * inv * norm_w[d];
                       });
    });
    finish(stream, ev, "embed_norm_rows");
}

void attn_res_mix(const float* blocks_buf, const float* cur_buf, const float* queries, float* out_buf, int n_blocks,
                  int block_stride, int M, int D, int n_queries, float eps, void* stream) {
    if (M <= 0 || D <= 0 || n_queries <= 0) return;
    const int S = n_blocks + 1;
    if (n_blocks < 0 || S > kMaxAttnResSources || n_queries > kMaxAttnResQueries)
        throw core::DeviceError("attn_res_mix: unsupported n_blocks or n_queries");
    constexpr int kWg = 256;
    const size_t m_stride = (size_t) M * (size_t) D;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) D);
    auto& q = queue_for(stream);
    const bool fast_vec4 = S <= 8 && n_queries <= 4 && (D & 3) == 0 && (block_stride & 3) == 0 &&
                           ((reinterpret_cast<uintptr_t>(blocks_buf) | reinterpret_cast<uintptr_t>(cur_buf) |
                             reinterpret_cast<uintptr_t>(queries) | reinterpret_cast<uintptr_t>(out_buf)) & 15u) == 0;
    if (fast_vec4 && (D >> 2) <= 1024) {
        // Single-pass register-resident mix: each of 512 threads caches up to 2 float4s per source (eliminates 2nd HBM pass).
        constexpr int kWg1 = 512;
        constexpr int kNsg1 = kWg1 / 16;
        const int D4 = D >> 2;
        const int bs4 = block_stride >> 2;
        const size_t ms4 = m_stride >> 2;
        const int n_red = S + n_queries * S;
        const auto ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh((size_t) n_red * (size_t) kNsg1, h);
            sycl::local_accessor<float, 1> probs((size_t) n_queries * (size_t) S, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg1), sycl::range<1>(kWg1)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg1)]] LOOP_OPS_REQD_SG {
                               const int m = (int) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               const auto sg = it.get_sub_group();
                               const auto grp = it.get_group();
                               const int w = tid >> 4;
                               const int l = tid & 15;
                               const auto* blk4 = reinterpret_cast<const sycl::vec<float, 4>*>(blocks_buf);
                               const auto* cur4 =
                                   reinterpret_cast<const sycl::vec<float, 4>*>(cur_buf) + (size_t) m * (size_t) D4;
                               const auto* q4 = reinterpret_cast<const sycl::vec<float, 4>*>(queries);
                               auto* out4 = reinterpret_cast<sycl::vec<float, 4>*>(out_buf);

                               const bool has0 = tid < D4;
                               const bool has1 = (tid + kWg1) < D4;
                               sycl::vec<float, 4> c0[8], c1[8];
                               for (int s = 0; s < S; ++s) {
                                   const auto* sp = (s < n_blocks)
                                                        ? (blk4 + (size_t) s * (size_t) bs4 + (size_t) m * (size_t) D4)
                                                        : cur4;
                                   const sycl::vec<float, 4> v0 = has0 ? sp[tid] : sycl::vec<float, 4>(0.0f);
                                   const sycl::vec<float, 4> v1 = has1 ? sp[tid + kWg1] : sycl::vec<float, 4>(0.0f);
                                   c0[s] = v0;
                                   c1[s] = v1;
                                   float lss = sycl::fma(v0[0], v0[0], sycl::fma(v0[1], v0[1], sycl::fma(v0[2], v0[2], v0[3] * v0[3])));
                                   if (has1) lss = sycl::fma(v1[0], v1[0], sycl::fma(v1[1], v1[1], sycl::fma(v1[2], v1[2], sycl::fma(v1[3], v1[3], lss))));
                                   const float ss_s = lane16_sum(sg, lss);
                                   if (l == 0) sh[(size_t) s * (size_t) kNsg1 + (size_t) w] = ss_s;
                                   for (int qi = 0; qi < n_queries; ++qi) {
                                       const auto* qp = q4 + (size_t) qi * (size_t) D4;
                                       float ldt = 0.0f;
                                       if (has0) {
                                           const auto qv0 = qp[tid];
                                           ldt = sycl::fma(v0[0], qv0[0], sycl::fma(v0[1], qv0[1], sycl::fma(v0[2], qv0[2], v0[3] * qv0[3])));
                                       }
                                       if (has1) {
                                           const auto qv1 = qp[tid + kWg1];
                                           ldt = sycl::fma(v1[0], qv1[0], sycl::fma(v1[1], qv1[1], sycl::fma(v1[2], qv1[2], sycl::fma(v1[3], qv1[3], ldt))));
                                       }
                                       const float dt_s = lane16_sum(sg, ldt);
                                       if (l == 0) sh[(size_t) (S + qi * S + s) * (size_t) kNsg1 + (size_t) w] = dt_s;
                                   }
                               }
                               sycl::group_barrier(grp);
                               if (tid == 0) {
                                   float inv_s[8];
                                   for (int s = 0; s < S; ++s) {
                                       float tot = 0.0f;
#pragma unroll
                                       for (int i = 0; i < kNsg1; ++i) tot += sh[(size_t) s * (size_t) kNsg1 + (size_t) i];
                                       inv_s[s] = sycl::native::rsqrt(tot / (float) D + eps);
                                   }
                                   for (int qi = 0; qi < n_queries; ++qi) {
                                       float mx = -1e30f;
                                       float sc[8];
                                       for (int s = 0; s < S; ++s) {
                                           float tot = 0.0f;
#pragma unroll
                                           for (int i = 0; i < kNsg1; ++i)
                                               tot += sh[(size_t) (S + qi * S + s) * (size_t) kNsg1 + (size_t) i];
                                           sc[s] = tot * inv_s[s] * inv_sqrt_d;
                                           mx = sycl::fmax(mx, sc[s]);
                                       }
                                       float sum = 0.0f;
                                       for (int s = 0; s < S; ++s) { sc[s] = sycl::native::exp(sc[s] - mx); sum += sc[s]; }
                                       const float isum = 1.0f / sum;
                                       for (int s = 0; s < S; ++s) probs[(size_t) qi * (size_t) S + (size_t) s] = sc[s] * isum * inv_s[s];
                                   }
                               }
                               sycl::group_barrier(grp);
                               for (int qi = 0; qi < n_queries; ++qi) {
                                   sycl::vec<float, 4> a0(0.0f), a1(0.0f);
                                   for (int s = 0; s < S; ++s) {
                                       const float p = probs[(size_t) qi * (size_t) S + (size_t) s];
                                       a0[0] = sycl::fma(p, c0[s][0], a0[0]);
                                       a0[1] = sycl::fma(p, c0[s][1], a0[1]);
                                       a0[2] = sycl::fma(p, c0[s][2], a0[2]);
                                       a0[3] = sycl::fma(p, c0[s][3], a0[3]);
                                       if (has1) {
                                           a1[0] = sycl::fma(p, c1[s][0], a1[0]);
                                           a1[1] = sycl::fma(p, c1[s][1], a1[1]);
                                           a1[2] = sycl::fma(p, c1[s][2], a1[2]);
                                           a1[3] = sycl::fma(p, c1[s][3], a1[3]);
                                       }
                                   }
                                   auto* dp = out4 + (size_t) qi * ms4 + (size_t) m * (size_t) D4;
                                   if (has0) dp[tid] = a0;
                                   if (has1) dp[tid + kWg1] = a1;
                               }
                           });
        });
        finish(stream, ev, "attn_res_mix");
        return;
    }
    if (fast_vec4) {
        const int D4 = D >> 2;
        const int bs4 = block_stride >> 2;
        const size_t ms4 = m_stride >> 2;
        const int n_red = S + n_queries * S;
        const auto ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh((size_t) n_red * 16u, h);
            sycl::local_accessor<float, 1> inv_s((size_t) S, h);
            sycl::local_accessor<float, 1> probs((size_t) n_queries * (size_t) S, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                               const int m = (int) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               const auto sg = it.get_sub_group();
                               const auto grp = it.get_group();
                               const int w = tid >> 4;
                               const int l = tid & 15;
                               const auto* blk4 = reinterpret_cast<const sycl::vec<float, 4>*>(blocks_buf);
                               const auto* cur4 = reinterpret_cast<const sycl::vec<float, 4>*>(cur_buf) + (size_t) m * (size_t) D4;
                               const auto* q4 = reinterpret_cast<const sycl::vec<float, 4>*>(queries);
                               auto* out4 = reinterpret_cast<sycl::vec<float, 4>*>(out_buf);

                               float ss[8];
                               float dt[4 * 8];
                               for (int s = 0; s < S; ++s) {
                                   ss[s] = 0.0f;
                                   for (int qi = 0; qi < n_queries; ++qi) dt[qi * 8 + s] = 0.0f;
                               }
                               // Single vectorized pass computes all norms and query dot products.
                               for (int s = 0; s < S; ++s) {
                                   const auto* sp = (s < n_blocks)
                                                        ? (blk4 + (size_t) s * (size_t) bs4 + (size_t) m * (size_t) D4)
                                                        : cur4;
                                   float lss = 0.0f;
                                   float ldt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                   for (int d = tid; d < D4; d += kWg) {
                                       const auto sv = sp[d];
                                       lss = sycl::fma(sv[0], sv[0], sycl::fma(sv[1], sv[1], sycl::fma(sv[2], sv[2], sycl::fma(sv[3], sv[3], lss))));
                                       for (int qi = 0; qi < n_queries; ++qi) {
                                           const auto qv = q4[(size_t) qi * (size_t) D4 + (size_t) d];
                                           ldt[qi] = sycl::fma(sv[0], qv[0], sycl::fma(sv[1], qv[1], sycl::fma(sv[2], qv[2], sycl::fma(sv[3], qv[3], ldt[qi]))));
                                       }
                                   }
                                   ss[s] = lane16_sum(sg, lss);
                                   for (int qi = 0; qi < n_queries; ++qi) dt[qi * 8 + s] = lane16_sum(sg, ldt[qi]);
                               }
                               if (l == 0) {
                                   for (int s = 0; s < S; ++s) sh[(size_t) s * 16u + (size_t) w] = ss[s];
                                   for (int qi = 0; qi < n_queries; ++qi) {
                                       for (int s = 0; s < S; ++s) {
                                           sh[(size_t) (S + qi * S + s) * 16u + (size_t) w] = dt[qi * 8 + s];
                                       }
                                   }
                               }
                               sycl::group_barrier(grp);
                               if (tid == 0) {
                                   for (int s = 0; s < S; ++s) {
                                       float tot = 0.0f;
#pragma unroll
                                       for (int i = 0; i < 16; ++i) tot += sh[(size_t) s * 16u + (size_t) i];
                                       inv_s[s] = sycl::native::rsqrt(tot / (float) D + eps);
                                   }
                                   for (int qi = 0; qi < n_queries; ++qi) {
                                       float mx = -1e30f;
                                       float sc[8];
                                       for (int s = 0; s < S; ++s) {
                                           float tot = 0.0f;
#pragma unroll
                                           for (int i = 0; i < 16; ++i)
                                               tot += sh[(size_t) (S + qi * S + s) * 16u + (size_t) i];
                                           sc[s] = tot * inv_s[s] * inv_sqrt_d;
                                           mx = sycl::fmax(mx, sc[s]);
                                       }
                                       float sum = 0.0f;
                                       for (int s = 0; s < S; ++s) {
                                           sc[s] = sycl::native::exp(sc[s] - mx);
                                           sum += sc[s];
                                       }
                                       const float isum = 1.0f / sum;
                                       for (int s = 0; s < S; ++s) probs[(size_t) qi * (size_t) S + (size_t) s] = sc[s] * isum * inv_s[s];
                                   }
                               }
                               sycl::group_barrier(grp);
                               for (int d = tid; d < D4; d += kWg) {
                                   sycl::vec<float, 4> acc[4];
                                   for (int qi = 0; qi < n_queries; ++qi) acc[qi] = sycl::vec<float, 4>(0.0f);
                                   for (int s = 0; s < S; ++s) {
                                       const auto* sp = (s < n_blocks)
                                                            ? (blk4 + (size_t) s * (size_t) bs4 + (size_t) m * (size_t) D4)
                                                            : cur4;
                                       const auto sv = sp[d];
                                       for (int qi = 0; qi < n_queries; ++qi) {
                                           const float p = probs[(size_t) qi * (size_t) S + (size_t) s];
                                           acc[qi][0] = sycl::fma(p, sv[0], acc[qi][0]);
                                           acc[qi][1] = sycl::fma(p, sv[1], acc[qi][1]);
                                           acc[qi][2] = sycl::fma(p, sv[2], acc[qi][2]);
                                           acc[qi][3] = sycl::fma(p, sv[3], acc[qi][3]);
                                       }
                                   }
                                   for (int qi = 0; qi < n_queries; ++qi) {
                                       out4[(size_t) qi * ms4 + (size_t) m * (size_t) D4 + (size_t) d] = acc[qi];
                                   }
                               }
                           });
        });
        finish(stream, ev, "attn_res_mix");
        return;
    }
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        sycl::local_accessor<float, 1> inv_s((size_t) S, h);
        sycl::local_accessor<float, 1> probs((size_t) n_queries * (size_t) S, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const auto grp = it.get_group();
                           for (int s = 0; s < S; ++s) {
                               const float* sp = (s < n_blocks)
                                                     ? (blocks_buf + (size_t) s * (size_t) block_stride +
                                                        (size_t) m * (size_t) D)
                                                     : (cur_buf + (size_t) m * (size_t) D);
                               float ss = 0.0f;
                               for (int d = tid; d < D; d += kWg) ss = sycl::fma(sp[d], sp[d], ss);
                               const float tot = wg_sum16<kWg>(it, ss, sh);
                               if (tid == 0) inv_s[s] = sycl::native::rsqrt(tot / (float) D + eps);
                           }
                           sycl::group_barrier(grp);
                           for (int qi = 0; qi < n_queries; ++qi) {
                               const float* qv = queries + (size_t) qi * (size_t) D;
                               for (int s = 0; s < S; ++s) {
                                   const float* sp = (s < n_blocks)
                                                         ? (blocks_buf + (size_t) s * (size_t) block_stride +
                                                            (size_t) m * (size_t) D)
                                                         : (cur_buf + (size_t) m * (size_t) D);
                                   float dt = 0.0f;
                                   for (int d = tid; d < D; d += kWg) dt = sycl::fma(sp[d], qv[d], dt);
                                   const float sc = wg_sum16<kWg>(it, dt, sh) * inv_s[s] * inv_sqrt_d;
                                   if (tid == 0) probs[(size_t) qi * (size_t) S + (size_t) s] = sc;
                               }
                               sycl::group_barrier(grp);
                               if (tid == 0) {
                                   float mx = -1e30f;
                                   for (int s = 0; s < S; ++s)
                                       mx = sycl::fmax(mx, probs[(size_t) qi * (size_t) S + (size_t) s]);
                                   float sum = 0.0f;
                                   for (int s = 0; s < S; ++s) {
                                       const float p =
                                           sycl::native::exp(probs[(size_t) qi * (size_t) S + (size_t) s] - mx);
                                       probs[(size_t) qi * (size_t) S + (size_t) s] = p;
                                       sum += p;
                                   }
                                   const float isum = 1.0f / sum;
                                   for (int s = 0; s < S; ++s)
                                       probs[(size_t) qi * (size_t) S + (size_t) s] *= isum * inv_s[s];
                               }
                               sycl::group_barrier(grp);
                               float* dst = out_buf + (size_t) qi * m_stride + (size_t) m * (size_t) D;
                               for (int d = tid; d < D; d += kWg) {
                                   float acc = 0.0f;
                                   for (int s = 0; s < S; ++s) {
                                       const float* sp = (s < n_blocks)
                                                             ? (blocks_buf + (size_t) s * (size_t) block_stride +
                                                                (size_t) m * (size_t) D)
                                                             : (cur_buf + (size_t) m * (size_t) D);
                                       acc = sycl::fma(probs[(size_t) qi * (size_t) S + (size_t) s], sp[d], acc);
                                   }
                                   dst[d] = acc;
                               }
                           }
                       });
    });
    finish(stream, ev, "attn_res_mix");
}

void attn_res_mix_norm(const float* blocks_buf, const float* cur_buf, const float* query, const float* norm_w,
                       float* out_buf, int n_blocks, int block_stride, int M, int D, float eps, void* stream) {
    if (M <= 0 || D <= 0) return;
    const int S = n_blocks + 1;
    if (n_blocks < 0 || S > 8 || (D & 3) != 0 || (block_stride & 3) != 0 ||
        ((reinterpret_cast<uintptr_t>(blocks_buf) | reinterpret_cast<uintptr_t>(cur_buf) |
          reinterpret_cast<uintptr_t>(query) | reinterpret_cast<uintptr_t>(norm_w) |
          reinterpret_cast<uintptr_t>(out_buf)) & 15u) != 0) {
        attn_res_mix(blocks_buf, cur_buf, query, out_buf, n_blocks, block_stride, M, D, 1, eps, stream);
        embed_norm_rows(out_buf, norm_w, nullptr, nullptr, out_buf, M, D, eps, stream);
        return;
    }
    const int D4 = D >> 2;
    const int bs4 = block_stride >> 2;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) D);
    auto& q = queue_for(stream);
    if (D4 <= 1024) {
        // Single-pass register-resident mix + RMSNorm (reads each block once, writes out_buf once).
        constexpr int kWg1 = 512;
        constexpr int kNsg1 = kWg1 / 16;
        const auto ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh((size_t) (2 * S) * (size_t) kNsg1, h);
            sycl::local_accessor<float, 1> sh_o((size_t) kNsg1, h);
            sycl::local_accessor<float, 1> probs((size_t) S, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg1), sycl::range<1>(kWg1)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg1)]] LOOP_OPS_REQD_SG {
                               const int m = (int) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               const auto sg = it.get_sub_group();
                               const auto grp = it.get_group();
                               const int w = tid >> 4;
                               const int l = tid & 15;
                               const auto* blk4 = reinterpret_cast<const sycl::vec<float, 4>*>(blocks_buf);
                               const auto* cur4 =
                                   reinterpret_cast<const sycl::vec<float, 4>*>(cur_buf) + (size_t) m * (size_t) D4;
                               const auto* q4 = reinterpret_cast<const sycl::vec<float, 4>*>(query);
                               const auto* nw4 = reinterpret_cast<const sycl::vec<float, 4>*>(norm_w);
                               auto* dst4 = reinterpret_cast<sycl::vec<float, 4>*>(out_buf) + (size_t) m * (size_t) D4;

                               const bool has0 = tid < D4;
                               const bool has1 = (tid + kWg1) < D4;
                               const sycl::vec<float, 4> qv0 = has0 ? q4[tid] : sycl::vec<float, 4>(0.0f);
                               const sycl::vec<float, 4> qv1 = has1 ? q4[tid + kWg1] : sycl::vec<float, 4>(0.0f);
                               sycl::vec<float, 4> c0[8], c1[8];
                               for (int s = 0; s < S; ++s) {
                                   const auto* sp = (s < n_blocks)
                                                        ? (blk4 + (size_t) s * (size_t) bs4 + (size_t) m * (size_t) D4)
                                                        : cur4;
                                   const sycl::vec<float, 4> v0 = has0 ? sp[tid] : sycl::vec<float, 4>(0.0f);
                                   const sycl::vec<float, 4> v1 = has1 ? sp[tid + kWg1] : sycl::vec<float, 4>(0.0f);
                                   c0[s] = v0;
                                   c1[s] = v1;
                                   float lss = sycl::fma(v0[0], v0[0], sycl::fma(v0[1], v0[1], sycl::fma(v0[2], v0[2], v0[3] * v0[3])));
                                   float ldt = sycl::fma(v0[0], qv0[0], sycl::fma(v0[1], qv0[1], sycl::fma(v0[2], qv0[2], v0[3] * qv0[3])));
                                   if (has1) {
                                       lss = sycl::fma(v1[0], v1[0], sycl::fma(v1[1], v1[1], sycl::fma(v1[2], v1[2], sycl::fma(v1[3], v1[3], lss))));
                                       ldt = sycl::fma(v1[0], qv1[0], sycl::fma(v1[1], qv1[1], sycl::fma(v1[2], qv1[2], sycl::fma(v1[3], qv1[3], ldt))));
                                   }
                                   const float ss_s = lane16_sum(sg, lss);
                                   const float dt_s = lane16_sum(sg, ldt);
                                   if (l == 0) {
                                       sh[(size_t) s * (size_t) kNsg1 + (size_t) w] = ss_s;
                                       sh[(size_t) (S + s) * (size_t) kNsg1 + (size_t) w] = dt_s;
                                   }
                               }
                               sycl::group_barrier(grp);
                               if (tid == 0) {
                                   float inv_s[8], sc[8];
                                   float mx = -1e30f;
                                   for (int s = 0; s < S; ++s) {
                                       float ts = 0.0f, td = 0.0f;
#pragma unroll
                                       for (int i = 0; i < kNsg1; ++i) {
                                           ts += sh[(size_t) s * (size_t) kNsg1 + (size_t) i];
                                           td += sh[(size_t) (S + s) * (size_t) kNsg1 + (size_t) i];
                                       }
                                       inv_s[s] = sycl::native::rsqrt(ts / (float) D + eps);
                                       sc[s] = td * inv_s[s] * inv_sqrt_d;
                                       mx = sycl::fmax(mx, sc[s]);
                                   }
                                   float sum = 0.0f;
                                   for (int s = 0; s < S; ++s) { sc[s] = sycl::native::exp(sc[s] - mx); sum += sc[s]; }
                                   const float isum = 1.0f / sum;
                                   for (int s = 0; s < S; ++s) probs[s] = sc[s] * isum * inv_s[s];
                               }
                               sycl::group_barrier(grp);
                               sycl::vec<float, 4> a0(0.0f), a1(0.0f);
                               for (int s = 0; s < S; ++s) {
                                   const float p = probs[s];
                                   a0[0] = sycl::fma(p, c0[s][0], a0[0]);
                                   a0[1] = sycl::fma(p, c0[s][1], a0[1]);
                                   a0[2] = sycl::fma(p, c0[s][2], a0[2]);
                                   a0[3] = sycl::fma(p, c0[s][3], a0[3]);
                                   if (has1) {
                                       a1[0] = sycl::fma(p, c1[s][0], a1[0]);
                                       a1[1] = sycl::fma(p, c1[s][1], a1[1]);
                                       a1[2] = sycl::fma(p, c1[s][2], a1[2]);
                                       a1[3] = sycl::fma(p, c1[s][3], a1[3]);
                                   }
                               }
                               float oss = sycl::fma(a0[0], a0[0], sycl::fma(a0[1], a0[1], sycl::fma(a0[2], a0[2], a0[3] * a0[3])));
                               if (has1) oss = sycl::fma(a1[0], a1[0], sycl::fma(a1[1], a1[1], sycl::fma(a1[2], a1[2], sycl::fma(a1[3], a1[3], oss))));
                               const float oss_sg = lane16_sum(sg, oss);
                               if (l == 0) sh_o[w] = oss_sg;
                               sycl::group_barrier(grp);
                               if (tid == 0) {
                                   float tot = 0.0f;
#pragma unroll
                                   for (int i = 0; i < kNsg1; ++i) tot += sh_o[i];
                                   sh_o[0] = sycl::native::rsqrt(tot / (float) D + eps);
                               }
                               sycl::group_barrier(grp);
                               const float oinv = sh_o[0];
                               if (has0) {
                                   const auto nw0 = nw4[tid];
                                   dst4[tid] = sycl::vec<float, 4>(a0[0] * oinv * nw0[0], a0[1] * oinv * nw0[1],
                                                                   a0[2] * oinv * nw0[2], a0[3] * oinv * nw0[3]);
                               }
                               if (has1) {
                                   const auto nw1 = nw4[tid + kWg1];
                                   dst4[tid + kWg1] = sycl::vec<float, 4>(a1[0] * oinv * nw1[0], a1[1] * oinv * nw1[1],
                                                                          a1[2] * oinv * nw1[2], a1[3] * oinv * nw1[3]);
                               }
                           });
        });
        finish(stream, ev, "attn_res_mix_norm");
        return;
    }
    constexpr int kWg = 256;
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh((size_t) (2 * S) * 16u, h);
        sycl::local_accessor<float, 1> sh_o(16, h);
        sycl::local_accessor<float, 1> probs((size_t) S, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const auto sg = it.get_sub_group();
                           const auto grp = it.get_group();
                           const int w = tid >> 4;
                           const int l = tid & 15;
                           const auto* blk4 = reinterpret_cast<const sycl::vec<float, 4>*>(blocks_buf);
                           const auto* cur4 = reinterpret_cast<const sycl::vec<float, 4>*>(cur_buf) + (size_t) m * (size_t) D4;
                           const auto* q4 = reinterpret_cast<const sycl::vec<float, 4>*>(query);
                           const auto* nw4 = reinterpret_cast<const sycl::vec<float, 4>*>(norm_w);
                           auto* dst4 = reinterpret_cast<sycl::vec<float, 4>*>(out_buf) + (size_t) m * (size_t) D4;

                           float ss[8], dt[8];
                           for (int s = 0; s < S; ++s) {
                               const auto* sp = (s < n_blocks)
                                                    ? (blk4 + (size_t) s * (size_t) bs4 + (size_t) m * (size_t) D4)
                                                    : cur4;
                               float lss = 0.0f, ldt = 0.0f;
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto sv = sp[d];
                                   const auto qv = q4[d];
                                   lss = sycl::fma(sv[0], sv[0], sycl::fma(sv[1], sv[1], sycl::fma(sv[2], sv[2], sycl::fma(sv[3], sv[3], lss))));
                                   ldt = sycl::fma(sv[0], qv[0], sycl::fma(sv[1], qv[1], sycl::fma(sv[2], qv[2], sycl::fma(sv[3], qv[3], ldt))));
                               }
                               ss[s] = lane16_sum(sg, lss);
                               dt[s] = lane16_sum(sg, ldt);
                           }
                           if (l == 0) {
                               for (int s = 0; s < S; ++s) {
                                   sh[(size_t) s * 16u + (size_t) w] = ss[s];
                                   sh[(size_t) (S + s) * 16u + (size_t) w] = dt[s];
                               }
                           }
                           sycl::group_barrier(grp);
                           if (tid == 0) {
                               float inv_s[8], sc[8];
                               float mx = -1e30f;
                               for (int s = 0; s < S; ++s) {
                                   float ts = 0.0f, td = 0.0f;
#pragma unroll
                                   for (int i = 0; i < 16; ++i) {
                                       ts += sh[(size_t) s * 16u + (size_t) i];
                                       td += sh[(size_t) (S + s) * 16u + (size_t) i];
                                   }
                                   inv_s[s] = sycl::native::rsqrt(ts / (float) D + eps);
                                   sc[s] = td * inv_s[s] * inv_sqrt_d;
                                   mx = sycl::fmax(mx, sc[s]);
                               }
                               float sum = 0.0f;
                               for (int s = 0; s < S; ++s) { sc[s] = sycl::native::exp(sc[s] - mx); sum += sc[s]; }
                               const float isum = 1.0f / sum;
                               for (int s = 0; s < S; ++s) probs[s] = sc[s] * isum * inv_s[s];
                           }
                           sycl::group_barrier(grp);
                           float oss = 0.0f;
                           for (int d = tid; d < D4; d += kWg) {
                               sycl::vec<float, 4> acc(0.0f);
                               for (int s = 0; s < S; ++s) {
                                   const auto* sp = (s < n_blocks)
                                                        ? (blk4 + (size_t) s * (size_t) bs4 + (size_t) m * (size_t) D4)
                                                        : cur4;
                                   const auto sv = sp[d];
                                   const float p = probs[s];
                                   acc[0] = sycl::fma(p, sv[0], acc[0]);
                                   acc[1] = sycl::fma(p, sv[1], acc[1]);
                                   acc[2] = sycl::fma(p, sv[2], acc[2]);
                                   acc[3] = sycl::fma(p, sv[3], acc[3]);
                               }
                               dst4[d] = acc;
                               oss = sycl::fma(acc[0], acc[0], sycl::fma(acc[1], acc[1], sycl::fma(acc[2], acc[2], sycl::fma(acc[3], acc[3], oss))));
                           }
                           const float oinv = sycl::native::rsqrt(wg_sum16<kWg>(it, oss, sh_o) / (float) D + eps);
                           for (int d = tid; d < D4; d += kWg) {
                               const auto v = dst4[d];
                               const auto nw = nw4[d];
                               dst4[d] = sycl::vec<float, 4>(v[0] * oinv * nw[0], v[1] * oinv * nw[1],
                                                             v[2] * oinv * nw[2], v[3] * oinv * nw[3]);
                           }
                       });
    });
    finish(stream, ev, "attn_res_mix_norm");
}

void loop_ctrl_cat_rms(const float* cur_buf, const float* msg_buf, float* cat_out, int M, int D, float eps,
                       void* stream) {
    if (M <= 0 || D <= 0) return;
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    const bool vec4 = (D & 3) == 0 && ((reinterpret_cast<uintptr_t>(cur_buf) | reinterpret_cast<uintptr_t>(msg_buf) |
                                        reinterpret_cast<uintptr_t>(cat_out)) & 15u) == 0;
    if (vec4) {
        const int D4 = D >> 2;
        const auto ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(32, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                               const int m = (int) it.get_group(0);
                               const int tid = (int) it.get_local_id(0);
                               const auto sg = it.get_sub_group();
                               const int w = tid >> 4, l = tid & 15;
                               const auto* cp = reinterpret_cast<const sycl::vec<float, 4>*>(cur_buf) + (size_t) m * (size_t) D4;
                               const auto* mp = reinterpret_cast<const sycl::vec<float, 4>*>(msg_buf) + (size_t) m * (size_t) D4;
                               float ssc = 0.0f, ssm = 0.0f;
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto cv = cp[d], mv = mp[d];
                                   ssc = sycl::fma(cv[0], cv[0], sycl::fma(cv[1], cv[1], sycl::fma(cv[2], cv[2], sycl::fma(cv[3], cv[3], ssc))));
                                   ssm = sycl::fma(mv[0], mv[0], sycl::fma(mv[1], mv[1], sycl::fma(mv[2], mv[2], sycl::fma(mv[3], mv[3], ssm))));
                               }
                               ssc = lane16_sum(sg, ssc);
                               ssm = lane16_sum(sg, ssm);
                               if (l == 0) { sh[w] = ssc; sh[16 + w] = ssm; }
                               sycl::group_barrier(it.get_group());
                               const float tc = lane16_sum(sg, sh[l]);
                               const float tm = lane16_sum(sg, sh[16 + l]);
                               const float invc = sycl::native::rsqrt(tc / (float) D + eps);
                               const float invm = sycl::native::rsqrt(tm / (float) D + eps);
                               auto* dst = reinterpret_cast<sycl::vec<float, 4>*>(cat_out) + (size_t) m * (size_t) (2 * D4);
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto cv = cp[d], mv = mp[d];
                                   dst[d] = sycl::vec<float, 4>(cv[0] * invc, cv[1] * invc, cv[2] * invc, cv[3] * invc);
                                   dst[D4 + d] = sycl::vec<float, 4>(mv[0] * invm, mv[1] * invm, mv[2] * invm, mv[3] * invm);
                               }
                           });
        });
        finish(stream, ev, "loop_ctrl_cat_rms");
        return;
    }
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const float* cp = cur_buf + (size_t) m * (size_t) D;
                           const float* mp = msg_buf + (size_t) m * (size_t) D;
                           float ssc = 0.0f, ssm = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               ssc = sycl::fma(cp[d], cp[d], ssc);
                               ssm = sycl::fma(mp[d], mp[d], ssm);
                           }
                           const float invc = sycl::native::rsqrt(wg_sum16<kWg>(it, ssc, sh) / (float) D + eps);
                           const float invm = sycl::native::rsqrt(wg_sum16<kWg>(it, ssm, sh) / (float) D + eps);
                           float* dst = cat_out + (size_t) m * (size_t) (2 * D);
                           for (int d = tid; d < D; d += kWg) {
                               dst[d] = cp[d] * invc;
                               dst[D + d] = mp[d] * invm;
                           }
                       });
    });
    finish(stream, ev, "loop_ctrl_cat_rms");
}

namespace {

template<size_t Count>
void rms_norm_inplace_vec4(sycl::queue& q, std::array<LoopCtrlApply, Count> ctrl, int M, int D, float eps) {
    constexpr int kWg = 256;
    bool vec4 = (D & 3) == 0;
    for (const auto& c : ctrl)
        vec4 = vec4 && ((reinterpret_cast<uintptr_t>(c.out) | reinterpret_cast<uintptr_t>(c.norm)) & 15u) == 0;
    if (vec4) {
        const int D4 = D >> 2;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh(16, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * Count * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                               const int row = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                               const int m = Count == 1 ? row : row % M;
                               const auto& c = ctrl[Count == 1 ? 0 : row / M];
                               auto* p = reinterpret_cast<sycl::vec<float, 4>*>(c.out) + (size_t) m * (size_t) D4;
                               const auto* nw4 = reinterpret_cast<const sycl::vec<float, 4>*>(c.norm);
                               float ss = 0.0f;
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto v = p[d];
                                   ss = sycl::fma(v[0], v[0], sycl::fma(v[1], v[1], sycl::fma(v[2], v[2], sycl::fma(v[3], v[3], ss))));
                               }
                               const float inv = sycl::native::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) D + eps);
                               for (int d = tid; d < D4; d += kWg) {
                                   const auto v = p[d];
                                   const auto w = nw4[d];
                                   p[d] = sycl::vec<float, 4>(v[0] * inv * w[0], v[1] * inv * w[1],
                                                              v[2] * inv * w[2], v[3] * inv * w[3]);
                               }
                           });
        });
        return;
    }
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * Count * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int row = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                           const int m = Count == 1 ? row : row % M;
                           const auto& c = ctrl[Count == 1 ? 0 : row / M];
                           float* p = c.out + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) ss = sycl::fma(p[d], p[d], ss);
                           const float inv = sycl::native::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) D + eps);
                           for (int d = tid; d < D; d += kWg) p[d] = p[d] * inv * c.norm[d];
                       });
    });
}

// Coalesced multi-WG loop controller apply: 16 lanes per output row `d`, reading float4 across `rank`.
// Tiles up to 4 tokens per WG so w_gain / w_forget are loaded once per 4 tokens on prefill.
sycl::event launch_loop_ctrl_apply_coalesced(sycl::queue& q, const float* cur_buf, const float* msg_buf,
                                             const float* gate_buf, const float* w_gain, const float* w_forget,
                                             float* out_buf, int M, int D, int rank) {
    constexpr int kWg = 256;
    constexpr int kRowsPerWg = kWg / 16;
    constexpr int kBm = 4;
    const int r4 = rank >> 2;
    const auto* wg4 = reinterpret_cast<const sycl::vec<float, 4>*>(w_gain);
    const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(w_forget);
    const auto* g4_in = reinterpret_cast<const sycl::vec<float, 4>*>(gate_buf);
    const size_t d_groups = (size_t) ((D + kRowsPerWg - 1) / kRowsPerWg);
    const size_t m_groups = (size_t) ((M + kBm - 1) / kBm);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_sh((size_t) kBm * (size_t) rank, h);
        h.parallel_for(sycl::nd_range<2>({m_groups, d_groups * kWg}, {1, kWg}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
                           const int m0 = (int) it.get_group(0) * kBm;
                           const int mm = sycl::min(kBm, M - m0);
                           const int lid = (int) it.get_local_id(1);
                           const int d_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
                           const int lane = lid & 15;
                           const bool live = d_any < D;
                           const int d = live ? d_any : (D - 1);
                           for (int idx = lid; idx < mm * rank; idx += kWg) {
                               const int mi = idx / rank;
                               const int r = idx - mi * rank;
                               g_sh[idx] = gate_buf[(size_t) (m0 + mi) * (size_t) rank + (size_t) r];
                           }
                           sycl::group_barrier(it.get_group());
                           const auto* wp_g = wg4 + (size_t) d * (size_t) r4;
                           const auto* wp_f = wf4 + (size_t) d * (size_t) r4;
                           float sg_acc[kBm] = {0.0f, 0.0f, 0.0f, 0.0f};
                           float sf_acc[kBm] = {0.0f, 0.0f, 0.0f, 0.0f};
                           if (mm == 1 && (reinterpret_cast<uintptr_t>(gate_buf) & 15u) == 0) {
                               for (int i = lane; i < r4; i += 16) {
                                   const auto gv = wp_g[i];
                                   const auto fv = wp_f[i];
                                   const auto x4 = g4_in[(size_t) m0 * (size_t) r4 + (size_t) i];
                                   sg_acc[0] = sycl::fma(gv[0], x4[0], sycl::fma(gv[1], x4[1], sycl::fma(gv[2], x4[2], sycl::fma(gv[3], x4[3], sg_acc[0]))));
                                   sf_acc[0] = sycl::fma(fv[0], x4[0], sycl::fma(fv[1], x4[1], sycl::fma(fv[2], x4[2], sycl::fma(fv[3], x4[3], sf_acc[0]))));
                               }
                           } else {
                               for (int i = lane; i < r4; i += 16) {
                                   const auto gv = wp_g[i];
                                   const auto fv = wp_f[i];
                                   const int r0 = i * 4;
                                   for (int mi = 0; mi < mm; ++mi) {
                                       const int go = mi * rank + r0;
                                       sg_acc[mi] = sycl::fma(gv[0], g_sh[go + 0], sycl::fma(gv[1], g_sh[go + 1], sycl::fma(gv[2], g_sh[go + 2], sycl::fma(gv[3], g_sh[go + 3], sg_acc[mi]))));
                                       sf_acc[mi] = sycl::fma(fv[0], g_sh[go + 0], sycl::fma(fv[1], g_sh[go + 1], sycl::fma(fv[2], g_sh[go + 2], sycl::fma(fv[3], g_sh[go + 3], sf_acc[mi]))));
                                   }
                               }
                           }
                           const auto sg = it.get_sub_group();
                           for (int mi = 0; mi < mm; ++mi) {
                               const float tg = lane16_sum(sg, sg_acc[mi]);
                               const float tf = lane16_sum(sg, sf_acc[mi]);
                               if (lane == 0 && live) {
                                   const size_t off = (size_t) (m0 + mi) * (size_t) D + (size_t) d;
                                   out_buf[off] = (1.0f - sycl::tanh(sycl::clamp(tf, -15.0f, 15.0f))) * cur_buf[off] +
                                                  sycl::tanh(sycl::clamp(tg, -15.0f, 15.0f)) * msg_buf[off];
                               }
                           }
                       });
    });
}

template <bool Vec4>
sycl::event launch_loop_ctrl_apply(sycl::queue& q, const float* cur_buf, const float* msg_buf, const float* gate_buf,
                                   const float* w_gain, const float* w_forget, const float* norm_w, float* out_buf,
                                   int M, int D, int rank, float eps, bool do_norm) {
    constexpr int kWg = 256;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_sh((size_t) rank, h);
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           if (tid < rank) g_sh[tid] = gate_buf[(size_t) m * (size_t) rank + (size_t) tid];
                           sycl::group_barrier(it.get_group());
                           const float* cp = cur_buf + (size_t) m * (size_t) D;
                           const float* mp = msg_buf + (size_t) m * (size_t) D;
                           float* dst = out_buf + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               const float* wg = w_gain + (size_t) d * (size_t) rank;
                               const float* wf = w_forget + (size_t) d * (size_t) rank;
                               float sg = 0.0f, sf = 0.0f;
                               if constexpr (Vec4) {
                                   const int r4 = rank >> 2;
                                   const auto* wg4 = reinterpret_cast<const sycl::vec<float, 4>*>(wg);
                                   const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(wf);
                                   for (int i = 0; i < r4; ++i) {
                                       const auto gv4 = wg4[i];
                                       const auto fv4 = wf4[i];
                                       const int r0 = i * 4;
                                       sg = sycl::fma(gv4[0], g_sh[r0 + 0], sg);
                                       sg = sycl::fma(gv4[1], g_sh[r0 + 1], sg);
                                       sg = sycl::fma(gv4[2], g_sh[r0 + 2], sg);
                                       sg = sycl::fma(gv4[3], g_sh[r0 + 3], sg);
                                       sf = sycl::fma(fv4[0], g_sh[r0 + 0], sf);
                                       sf = sycl::fma(fv4[1], g_sh[r0 + 1], sf);
                                       sf = sycl::fma(fv4[2], g_sh[r0 + 2], sf);
                                       sf = sycl::fma(fv4[3], g_sh[r0 + 3], sf);
                                   }
                               } else {
                                   for (int r = 0; r < rank; ++r) {
                                       sg = sycl::fma(wg[r], g_sh[r], sg);
                                       sf = sycl::fma(wf[r], g_sh[r], sf);
                                   }
                               }
                               const float v = (1.0f - sycl::tanh(sycl::clamp(sf, -15.0f, 15.0f))) * cp[d] +
                                               sycl::tanh(sycl::clamp(sg, -15.0f, 15.0f)) * mp[d];
                               dst[d] = v;
                               ss = sycl::fma(v, v, ss);
                           }
                           if (do_norm) {
                               const float inv = sycl::native::rsqrt(wg_sum16<kWg>(it, ss, sh) / (float) D + eps);
                               for (int d = tid; d < D; d += kWg) dst[d] = dst[d] * inv * norm_w[d];
                           }
                       });
    });
}

template<size_t Count>
sycl::event launch_loop_ctrl_apply_tiled(sycl::queue& q, std::array<LoopCtrlApply, Count> ctrl,
                                         int M, int D, int rank) {
    constexpr int kTm = 32;
    constexpr int kTd = 32;
    constexpr int kTr = 32;
    constexpr int kStr = kTr + 1;
    const int r4 = rank >> 2;
    const size_t gm = (size_t) ((M + kTm - 1) / kTm);
    const size_t gd = (size_t) ((D + kTd - 1) / kTd);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sg_s((size_t) kTm * kStr, h);
        sycl::local_accessor<float, 1> swg((size_t) kTd * kStr, h);
        sycl::local_accessor<float, 1> swf((size_t) kTd * kStr, h);
        h.parallel_for(sycl::nd_range<2>({gm * Count, gd * 256u}, {1, 256u}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, 256)]] LOOP_OPS_REQD_SG {
                           const size_t group_m = it.get_group(0);
                           const int m0 = (int) (Count == 1 ? group_m : group_m % gm) * kTm;
                           const auto& c = ctrl[Count == 1 ? 0 : group_m / gm];
                           const auto* g4 = reinterpret_cast<const sycl::vec<float, 4>*>(c.gate);
                           const auto* wg4 = reinterpret_cast<const sycl::vec<float, 4>*>(c.gain);
                           const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(c.forget);
                           const int d0 = (int) it.get_group(1) * kTd;
                           const int lid = (int) it.get_local_id(1);
                           const int lr = lid >> 3;
                           const int lc4 = lid & 7;
                           const int tx = lid & 15;
                           const int ty = lid >> 4;
                           float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
                           float f00 = 0.0f, f01 = 0.0f, f10 = 0.0f, f11 = 0.0f;
                           const auto grp = it.get_group();
                           for (int r0 = 0; r0 < rank; r0 += kTr) {
                               const int k4 = (r0 >> 2) + lc4;
                               sycl::vec<float, 4> gv(0.0f), wgv(0.0f), wfv(0.0f);
                               if (k4 < r4) {
                                   if (m0 + lr < M) gv = g4[(size_t) (m0 + lr) * (size_t) r4 + (size_t) k4];
                                   if (d0 + lr < D) {
                                       wgv = wg4[(size_t) (d0 + lr) * (size_t) r4 + (size_t) k4];
                                       wfv = wf4[(size_t) (d0 + lr) * (size_t) r4 + (size_t) k4];
                                   }
                               }
                               const int sb = lr * kStr + lc4 * 4;
                               sg_s[sb + 0] = gv[0]; sg_s[sb + 1] = gv[1]; sg_s[sb + 2] = gv[2]; sg_s[sb + 3] = gv[3];
                               swg[sb + 0] = wgv[0]; swg[sb + 1] = wgv[1]; swg[sb + 2] = wgv[2]; swg[sb + 3] = wgv[3];
                               swf[sb + 0] = wfv[0]; swf[sb + 1] = wfv[1]; swf[sb + 2] = wfv[2]; swf[sb + 3] = wfv[3];
                               sycl::group_barrier(grp);
                               const int mr0 = (ty * 2 + 0) * kStr;
                               const int mr1 = (ty * 2 + 1) * kStr;
                               const int dr0 = (tx * 2 + 0) * kStr;
                               const int dr1 = (tx * 2 + 1) * kStr;
#pragma unroll 8
                               for (int kk = 0; kk < kTr; ++kk) {
                                   const float x0 = sg_s[mr0 + kk];
                                   const float x1 = sg_s[mr1 + kk];
                                   const float wg0 = swg[dr0 + kk];
                                   const float wg1 = swg[dr1 + kk];
                                   const float wf0 = swf[dr0 + kk];
                                   const float wf1 = swf[dr1 + kk];
                                   g00 = sycl::fma(x0, wg0, g00); g01 = sycl::fma(x0, wg1, g01);
                                   g10 = sycl::fma(x1, wg0, g10); g11 = sycl::fma(x1, wg1, g11);
                                   f00 = sycl::fma(x0, wf0, f00); f01 = sycl::fma(x0, wf1, f01);
                                   f10 = sycl::fma(x1, wf0, f10); f11 = sycl::fma(x1, wf1, f11);
                               }
                               sycl::group_barrier(grp);
                           }
                           auto write_elem = [&](int mi, int dj, float gv, float fv) {
                               if (mi < M && dj < D) {
                                   const size_t off = (size_t) mi * (size_t) D + (size_t) dj;
                                   c.out[off] = (1.0f - sycl::tanh(sycl::clamp(fv, -15.0f, 15.0f))) * c.cur[off] +
                                                  sycl::tanh(sycl::clamp(gv, -15.0f, 15.0f)) * c.msg[off];
                               }
                           };
                           write_elem(m0 + ty * 2 + 0, d0 + tx * 2 + 0, g00, f00);
                           write_elem(m0 + ty * 2 + 0, d0 + tx * 2 + 1, g01, f01);
                           write_elem(m0 + ty * 2 + 1, d0 + tx * 2 + 0, g10, f10);
                           write_elem(m0 + ty * 2 + 1, d0 + tx * 2 + 1, g11, f11);
                       });
    });
}

}  // namespace

void loop_ctrl_apply_norm(const float* cur_buf, const float* msg_buf, const float* gate_buf, const float* w_gain,
                          const float* w_forget, const float* norm_w, float* out_buf, int M, int D, int rank, float eps,
                          bool do_norm, void* stream) {
    if (M <= 0 || D <= 0) return;
    if (rank <= 0 || rank > kMaxCtrlRank)
        throw core::DeviceError("loop_ctrl_apply_norm: unsupported rank " + std::to_string(rank));
    auto& q = queue_for(stream);
    const bool vec4 = (rank & 3) == 0 && (reinterpret_cast<uintptr_t>(w_gain) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(w_forget) & 15u) == 0;
    const std::array<LoopCtrlApply, 1> ctrl{{{cur_buf, msg_buf, gate_buf, w_gain, w_forget, norm_w, out_buf}}};
    if (vec4 && M >= 16 && D >= 64 && (reinterpret_cast<uintptr_t>(gate_buf) & 15u) == 0) {
        const auto ev = launch_loop_ctrl_apply_tiled(q, ctrl, M, D, rank);
        if (do_norm) {
            rms_norm_inplace_vec4(q, ctrl, M, D, eps);
            if (!stream) core::Runtime::get().finish(q);
        } else {
            finish(stream, ev, "loop_ctrl_apply_norm");
        }
        return;
    }
    if (vec4 && D >= 64) {
        const auto ev = launch_loop_ctrl_apply_coalesced(q, cur_buf, msg_buf, gate_buf, w_gain, w_forget, out_buf, M, D, rank);
        if (do_norm) {
            rms_norm_inplace_vec4(q, ctrl, M, D, eps);
            if (!stream) core::Runtime::get().finish(q);
        } else {
            finish(stream, ev, "loop_ctrl_apply_norm");
        }
        return;
    }
    const auto ev = vec4
        ? launch_loop_ctrl_apply<true>(q, cur_buf, msg_buf, gate_buf, w_gain, w_forget, norm_w, out_buf, M, D, rank, eps, do_norm)
        : launch_loop_ctrl_apply<false>(q, cur_buf, msg_buf, gate_buf, w_gain, w_forget, norm_w, out_buf, M, D, rank, eps, do_norm);
    finish(stream, ev, "loop_ctrl_apply_norm");
}

bool loop_ctrl_apply_norm3(const LoopCtrlApply (&ctrl)[3], int M, int D, int rank, float eps, void* stream) {
    if (M < 16 || D < 64 || rank <= 0 || rank > kMaxCtrlRank || (rank & 3) != 0) return false;
    for (const auto& c : ctrl) {
        if ((reinterpret_cast<uintptr_t>(c.gain) | reinterpret_cast<uintptr_t>(c.forget) |
             reinterpret_cast<uintptr_t>(c.gate)) & 15u) return false;
    }
    auto& q = queue_for(stream);
    const std::array<LoopCtrlApply, 3> batch{ctrl[0], ctrl[1], ctrl[2]};
    launch_loop_ctrl_apply_tiled(q, batch, M, D, rank);
    rms_norm_inplace_vec4(q, batch, M, D, eps);
    if (!stream) core::Runtime::get().finish(q);
    return true;
}

void post_qkv_fused_m1(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const float* k_raw,
                       const float* v_raw, const float* static_w_k, const float* static_w_v, const float* dyn_taps_k,
                       const float* dyn_taps_v, float* hist_k, float* hist_v, uint16_t* k_cache, uint16_t* v_cache,
                       const int32_t* slot_ids, const int32_t* pos_buf, int n_head, int n_head_kv, int head_dim,
                       int d_rel, float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha, float eps,
                       bool is_swa, int swa_win, int kv_stride, void* stream) {
    if (n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const bool use_tau = !is_swa && log_scale_floor > 0 && log_scale_alpha != 0.0f;
    const float inv_floor = use_tau ? (1.0f / (float) log_scale_floor) : 0.0f;
    const bool has_r = r_buf != nullptr && d_rel > 0;
    const bool small_r = has_r && d_rel <= 16;
    const bool has_dyn = dyn_taps_k != nullptr && dyn_taps_v != nullptr;
    const float sc_scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    (void) swa_win;
    const int ring = is_swa ? kv_stride : 0;
    const bool pow2 = is_swa && ring > 0 && (ring & (ring - 1)) == 0;
    const int ring_mask = ring - 1;
    const int kv_dim = n_head_kv * head_dim;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n_head + n_head_kv) * kWg, kWg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int grp_id = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const int pos = pos_buf[0];
                           if (grp_id < n_head) {
                               const int h_idx = grp_id;
                               const float tau = use_tau
                                                     ? (1.0f + log_scale_alpha *
                                                                   sycl::log(sycl::fmax(1.0f, (float) (pos + 1) * inv_floor)))
                                                     : 1.0f;
                               float* qp = q_buf + (size_t) h_idx * (size_t) head_dim;
                               const float* qs = q_scale != nullptr ? (q_scale + (size_t) h_idx * (size_t) head_dim) : nullptr;
                               float qss = 0.0f;
                               for (int d = tid; d < head_dim; d += kWg) {
                                   const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                                   qss = sycl::fma(v, v, qss);
                               }
                               const float qtot = wg_sum16<kWg>(it, qss, sh);
                               const float qfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(qtot) + 1e-6f)) * tau;
                               for (int d = tid; d < head_dim; d += kWg) {
                                   const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                                   qp[d] = v * qfac;
                               }
                               if (small_r) {
                                   const int sgi = tid >> 4;
                                   const int lane = tid & 15;
                                   const bool rl = (sgi == 0) && (lane < d_rel);
                                   float* rp = r_buf + (size_t) h_idx * (size_t) d_rel;
                                   const float* rs = r_scale != nullptr ? (r_scale + (size_t) h_idx * (size_t) d_rel) : nullptr;
                                   const float rv = rl ? (rs != nullptr ? (rp[lane] * rs[lane]) : rp[lane]) : 0.0f;
                                   const float rtot = lane16_sum(it.get_sub_group(), rv * rv);
                                   const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                                   if (rl) rp[lane] = rv * rfac;
                               } else if (has_r) {
                                   float* rp = r_buf + (size_t) h_idx * (size_t) d_rel;
                                   const float* rs = r_scale != nullptr ? (r_scale + (size_t) h_idx * (size_t) d_rel) : nullptr;
                                   float rss = 0.0f;
                                   for (int d = tid; d < d_rel; d += kWg) {
                                       const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                       rss = sycl::fma(v, v, rss);
                                   }
                                   const float rtot = wg_sum16<kWg>(it, rss, sh);
                                   const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                                   for (int d = tid; d < d_rel; d += kWg) {
                                       const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                       rp[d] = v * rfac;
                                   }
                               }
                               return;
                           }
                           // KV head: ShortConv4 (in registers) -> K L2 clip + V RMSNorm -> FP16 KV store.
                           const int kh = grp_id - n_head;
                           const int slot = slot_ids[0];
                           const int kpos = is_swa ? (pow2 ? (pos & ring_mask) : (pos % ring)) : pos;
                           float* hk = hist_k + (size_t) slot * 3u * (size_t) kv_dim;
                           float* hv = hist_v + (size_t) slot * 3u * (size_t) kv_dim;
                           const float* dtk = has_dyn ? (dyn_taps_k + (size_t) kh * 4u) : nullptr;
                           const float* dtv = has_dyn ? (dyn_taps_v + (size_t) kh * 4u) : nullptr;
                           const size_t dst_base =
                               (((size_t) slot * (size_t) kv_stride + (size_t) kpos) * (size_t) n_head_kv + (size_t) kh) *
                               (size_t) head_dim;
                           // Support head_dim == 128 (1 elem/thread in regs) and general head_dim <= 256 (up to 2 elems).
                           float ky0 = 0.0f, vy0 = 0.0f, ky1 = 0.0f, vy1 = 0.0f;
                           float kss = 0.0f, vss = 0.0f;
                           for (int pass = 0; pass * kWg + tid < head_dim; ++pass) {
                               const int d = pass * kWg + tid;
                               const int c = kh * head_dim + d;
                               const float ck = k_raw[c], cv = v_raw[c];
                               const float kh0 = hk[c], kh1 = hk[(size_t) kv_dim + c], kh2 = hk[2u * (size_t) kv_dim + c];
                               const float vh0 = hv[c], vh1 = hv[(size_t) kv_dim + c], vh2 = hv[2u * (size_t) kv_dim + c];
                               const float* swk = static_w_k + (size_t) c * 4u;
                               const float* swv = static_w_v + (size_t) c * 4u;
                               float ak = sycl::fma(kh0, swk[0], sycl::fma(kh1, swk[1], sycl::fma(kh2, swk[2], ck * swk[3])));
                               float av = sycl::fma(vh0, swv[0], sycl::fma(vh1, swv[1], sycl::fma(vh2, swv[2], cv * swv[3])));
                               if (has_dyn) {
                                   ak = sycl::fma(ck, dtk[0], sycl::fma(kh2, dtk[1], sycl::fma(kh1, dtk[2], sycl::fma(kh0, dtk[3], ak))));
                                   av = sycl::fma(cv, dtv[0], sycl::fma(vh2, dtv[1], sycl::fma(vh1, dtv[2], sycl::fma(vh0, dtv[3], av))));
                               }
                               const float yk = (ck + ak) * sc_scale;
                               const float yv = (cv + av) * sc_scale;
                               hk[c] = kh1; hk[(size_t) kv_dim + c] = kh2; hk[2u * (size_t) kv_dim + c] = ck;
                               hv[c] = vh1; hv[(size_t) kv_dim + c] = vh2; hv[2u * (size_t) kv_dim + c] = cv;
                               kss = sycl::fma(yk, yk, kss);
                               vss = sycl::fma(yv, yv, vss);
                               if (pass == 0) { ky0 = yk; vy0 = yv; }
                               else { ky1 = yk; vy1 = yv; }
                           }
                           const auto sg = it.get_sub_group();
                           const int w = tid >> 4, l = tid & 15;
                           kss = lane16_sum(sg, kss);
                           vss = lane16_sum(sg, vss);
                           if (l == 0) { sh[w] = kss; sh[8 + w] = vss; }
                           sycl::group_barrier(it.get_group());
                           const float ktot = lane16_sum(sg, l < 8 ? sh[l] : 0.0f);
                           const float vtot = lane16_sum(sg, l < 8 ? sh[8 + l] : 0.0f);
                           const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                           const float vfac = sycl::native::rsqrt(vtot / (float) head_dim + eps);
                           if (tid < head_dim) {
                               kc[dst_base + tid] = (sycl::half) (ky0 * kfac);
                               vc[dst_base + tid] = (sycl::half) (vy0 * vfac);
                           }
                           if (kWg + tid < head_dim) {
                               kc[dst_base + kWg + tid] = (sycl::half) (ky1 * kfac);
                               vc[dst_base + kWg + tid] = (sycl::half) (vy1 * vfac);
                           }
                       });
    });
    finish(stream, ev, "post_qkv_fused_m1");
}

void sconv4_m1_res_or_block(const float* x_in, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                            float* cur_buf, float* block_dst, int D, bool is_block_boundary, void* stream) {
    if (D <= 0) return;
    constexpr int kWg = 256;
    constexpr float kScale = 0.4472135954999579f;
    const size_t groups = (size_t) ((D + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int d = (int) it.get_global_id(0);
            if (d >= D) return;
            const int slot = slot_ids[0];
            float* h = hist_pool + (size_t) slot * 3u * (size_t) D;
            const float h0 = h[d], h1 = h[(size_t) D + d], h2 = h[2u * (size_t) D + d];
            const float cur = x_in[d];
            const float* sw = static_w + (size_t) d * 4u;
            const float acc = sycl::fma(h0, sw[0], sycl::fma(h1, sw[1], sycl::fma(h2, sw[2], cur * sw[3])));
            const float y = (cur + acc) * kScale;
            h[d] = h1;
            h[(size_t) D + d] = h2;
            h[2u * (size_t) D + d] = cur;
            if (is_block_boundary) {
                block_dst[d] = cur_buf[d];
                cur_buf[d] = y;
            } else {
                cur_buf[d] += y;
            }
        });
    finish(stream, ev, "sconv4_m1_res_or_block");
}

void moe_reduce_sconv4_add_m1(const float* y_pairs, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                              float* cur_buf, int D, int top_k, void* stream, const int32_t* topk_idx) {
    if (D <= 0 || top_k <= 0) return;
    constexpr int kWg = 256;
    constexpr float kScale = 0.4472135954999579f;
    const size_t groups = (size_t) ((D + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int d = (int) it.get_global_id(0);
            if (d >= D) return;
            float cur = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                if (topk_idx != nullptr && topk_idx[k] < 0) continue;
                cur += y_pairs[(size_t) k * (size_t) D + (size_t) d];
            }
            const int slot = slot_ids[0];
            float* h = hist_pool + (size_t) slot * 3u * (size_t) D;
            const float h0 = h[d], h1 = h[(size_t) D + d], h2 = h[2u * (size_t) D + d];
            const float* sw = static_w + (size_t) d * 4u;
            const float acc = sycl::fma(h0, sw[0], sycl::fma(h1, sw[1], sycl::fma(h2, sw[2], cur * sw[3])));
            const float y = (cur + acc) * kScale;
            h[d] = h1;
            h[(size_t) D + d] = h2;
            h[2u * (size_t) D + d] = cur;
            cur_buf[d] += y;
        });
    finish(stream, ev, "moe_reduce_sconv4_add_m1");
}

void post_qkv_fused_multi(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const float* k_raw,
                          const float* v_raw, const float* static_w_k, const float* static_w_v, const float* dyn_taps_k,
                          const float* dyn_taps_v, float* hist_k, float* hist_v, uint16_t* k_cache, uint16_t* v_cache,
                          const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head, int n_head_kv,
                          int head_dim, int d_rel, float qk_clip, float rel_clip, int log_scale_floor,
                          float log_scale_alpha, float eps, bool is_swa, int swa_win, int kv_stride, void* stream,
                          bool tile_kv) {
    if (M <= 0 || n_head <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const bool use_tau = !is_swa && log_scale_floor > 0 && log_scale_alpha != 0.0f;
    const float inv_floor = use_tau ? (1.0f / (float) log_scale_floor) : 0.0f;
    const bool has_r = r_buf != nullptr && d_rel > 0;
    const bool small_r = has_r && d_rel <= 16;
    const bool has_dyn = dyn_taps_k != nullptr && dyn_taps_v != nullptr;
    const float sc_scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    (void) swa_win;
    const int ring = is_swa ? kv_stride : 0;
    const bool pow2 = is_swa && ring > 0 && (ring & (ring - 1)) == 0;
    const int ring_mask = ring - 1;
    const int kv_dim = n_head_kv * head_dim;
    const int n_q_grps = M * n_head;
    const int tile_rows = tile_kv ? 8 : M;
    const int kv_groups = ((M + tile_rows - 1) / tile_rows) * n_head_kv;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n_q_grps + kv_groups) * kWg, kWg),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int grp_id = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const auto sg = it.get_sub_group();
                           if (grp_id < n_q_grps) {
                               const int m = grp_id / n_head;
                               const int h_idx = grp_id - m * n_head;
                               const int pos = pos_buf[m];
                               const float tau = use_tau
                                                     ? (1.0f + log_scale_alpha *
                                                                   sycl::log(sycl::fmax(1.0f, (float) (pos + 1) * inv_floor)))
                                                     : 1.0f;
                               float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) h_idx) * (size_t) head_dim;
                               const float* qs = q_scale != nullptr ? (q_scale + (size_t) h_idx * (size_t) head_dim) : nullptr;
                               float qss = 0.0f;
                               for (int d = tid; d < head_dim; d += kWg) {
                                   const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                                   qss = sycl::fma(v, v, qss);
                               }
                               const float qtot = wg_sum16<kWg>(it, qss, sh);
                               const float qfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(qtot) + 1e-6f)) * tau;
                               for (int d = tid; d < head_dim; d += kWg) {
                                   const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                                   qp[d] = v * qfac;
                               }
                               if (small_r) {
                                   const int sgi = tid >> 4;
                                   const int lane = tid & 15;
                                   const bool rl = (sgi == 0) && (lane < d_rel);
                                   float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) h_idx) * (size_t) d_rel;
                                   const float* rs = r_scale != nullptr ? (r_scale + (size_t) h_idx * (size_t) d_rel) : nullptr;
                                   const float rv = rl ? (rs != nullptr ? (rp[lane] * rs[lane]) : rp[lane]) : 0.0f;
                                   const float rtot = lane16_sum(sg, rv * rv);
                                   const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                                   if (rl) rp[lane] = rv * rfac;
                               } else if (has_r) {
                                   float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) h_idx) * (size_t) d_rel;
                                   const float* rs = r_scale != nullptr ? (r_scale + (size_t) h_idx * (size_t) d_rel) : nullptr;
                                   float rss = 0.0f;
                                   for (int d = tid; d < d_rel; d += kWg) {
                                       const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                       rss = sycl::fma(v, v, rss);
                                   }
                                   const float rtot = wg_sum16<kWg>(it, rss, sh);
                                   const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                                   for (int d = tid; d < d_rel; d += kWg) {
                                       const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                       rp[d] = v * rfac;
                                   }
                               }
                               return;
                           }
                           // Each tile reads the same pre-chunk histories and immutable raw rows. Only the
                           // second launch commits history, after every tile has consumed it.
                           const int kg = grp_id - n_q_grps;
                           const int kh = kg % n_head_kv;
                           const int m0 = (kg / n_head_kv) * tile_rows;
                           const int m_end = sycl::min(M, m0 + tile_rows);
                           const int slot = slot_ids[0];
                           float* hk = hist_k + (size_t) slot * 3u * (size_t) kv_dim;
                           float* hv = hist_v + (size_t) slot * 3u * (size_t) kv_dim;
                           const int w = tid >> 4, l = tid & 15;
                           const int c0 = kh * head_dim + tid;
                           const int c1 = kh * head_dim + kWg + tid;
                           const bool has0 = tid < head_dim;
                           const bool has1 = (kWg + tid) < head_dim;
                           auto prior = [&](const float* raw, const float* hist, int k, int c, bool valid) {
                               if (!valid) return 0.0f;
                               const int m = m0 + k - 3;
                               return m < 0 ? hist[(size_t) k * kv_dim + c] : raw[(size_t) m * kv_dim + c];
                           };
                           float kh0_0 = prior(k_raw, hk, 0, c0, has0), kh1_0 = prior(k_raw, hk, 1, c0, has0),
                                 kh2_0 = prior(k_raw, hk, 2, c0, has0);
                           float vh0_0 = prior(v_raw, hv, 0, c0, has0), vh1_0 = prior(v_raw, hv, 1, c0, has0),
                                 vh2_0 = prior(v_raw, hv, 2, c0, has0);
                           float kh0_1 = prior(k_raw, hk, 0, c1, has1), kh1_1 = prior(k_raw, hk, 1, c1, has1),
                                 kh2_1 = prior(k_raw, hk, 2, c1, has1);
                           float vh0_1 = prior(v_raw, hv, 0, c1, has1), vh1_1 = prior(v_raw, hv, 1, c1, has1),
                                 vh2_1 = prior(v_raw, hv, 2, c1, has1);
                           const float* swk0 = has0 ? (static_w_k + (size_t) c0 * 4u) : static_w_k;
                           const float* swv0 = has0 ? (static_w_v + (size_t) c0 * 4u) : static_w_v;
                           const float* swk1 = has1 ? (static_w_k + (size_t) c1 * 4u) : static_w_k;
                           const float* swv1 = has1 ? (static_w_v + (size_t) c1 * 4u) : static_w_v;
                           const float wk0_0 = swk0[0], wk0_1 = swk0[1], wk0_2 = swk0[2], wk0_3 = swk0[3];
                           const float wv0_0 = swv0[0], wv0_1 = swv0[1], wv0_2 = swv0[2], wv0_3 = swv0[3];
                           const float wk1_0 = swk1[0], wk1_1 = swk1[1], wk1_2 = swk1[2], wk1_3 = swk1[3];
                           const float wv1_0 = swv1[0], wv1_1 = swv1[1], wv1_2 = swv1[2], wv1_3 = swv1[3];

                           for (int m = m0; m < m_end; ++m) {
                               const int pos = pos_buf[m];
                               const int kpos = is_swa ? (pow2 ? (pos & ring_mask) : (pos % ring)) : pos;
                               const float* dtk = has_dyn ? (dyn_taps_k + ((size_t) m * (size_t) n_head_kv + (size_t) kh) * 4u) : nullptr;
                               const float* dtv = has_dyn ? (dyn_taps_v + ((size_t) m * (size_t) n_head_kv + (size_t) kh) * 4u) : nullptr;
                               float ky0 = 0.0f, vy0 = 0.0f, ky1 = 0.0f, vy1 = 0.0f;
                               float kss = 0.0f, vss = 0.0f;
                               if (has0) {
                                   const float ck = k_raw[(size_t) m * (size_t) kv_dim + (size_t) c0];
                                   const float cv = v_raw[(size_t) m * (size_t) kv_dim + (size_t) c0];
                                   float ak = sycl::fma(kh0_0, wk0_0, sycl::fma(kh1_0, wk0_1, sycl::fma(kh2_0, wk0_2, ck * wk0_3)));
                                   float av = sycl::fma(vh0_0, wv0_0, sycl::fma(vh1_0, wv0_1, sycl::fma(vh2_0, wv0_2, cv * wv0_3)));
                                   if (has_dyn) {
                                       ak = sycl::fma(ck, dtk[0], sycl::fma(kh2_0, dtk[1], sycl::fma(kh1_0, dtk[2], sycl::fma(kh0_0, dtk[3], ak))));
                                       av = sycl::fma(cv, dtv[0], sycl::fma(vh2_0, dtv[1], sycl::fma(vh1_0, dtv[2], sycl::fma(vh0_0, dtv[3], av))));
                                   }
                                   ky0 = (ck + ak) * sc_scale;
                                   vy0 = (cv + av) * sc_scale;
                                   kh0_0 = kh1_0; kh1_0 = kh2_0; kh2_0 = ck;
                                   vh0_0 = vh1_0; vh1_0 = vh2_0; vh2_0 = cv;
                                   kss = sycl::fma(ky0, ky0, kss);
                                   vss = sycl::fma(vy0, vy0, vss);
                               }
                               if (has1) {
                                   const float ck = k_raw[(size_t) m * (size_t) kv_dim + (size_t) c1];
                                   const float cv = v_raw[(size_t) m * (size_t) kv_dim + (size_t) c1];
                                   float ak = sycl::fma(kh0_1, wk1_0, sycl::fma(kh1_1, wk1_1, sycl::fma(kh2_1, wk1_2, ck * wk1_3)));
                                   float av = sycl::fma(vh0_1, wv1_0, sycl::fma(vh1_1, wv1_1, sycl::fma(vh2_1, wv1_2, cv * wv1_3)));
                                   if (has_dyn) {
                                       ak = sycl::fma(ck, dtk[0], sycl::fma(kh2_1, dtk[1], sycl::fma(kh1_1, dtk[2], sycl::fma(kh0_1, dtk[3], ak))));
                                       av = sycl::fma(cv, dtv[0], sycl::fma(vh2_1, dtv[1], sycl::fma(vh1_1, dtv[2], sycl::fma(vh0_1, dtv[3], av))));
                                   }
                                   ky1 = (ck + ak) * sc_scale;
                                   vy1 = (cv + av) * sc_scale;
                                   kh0_1 = kh1_1; kh1_1 = kh2_1; kh2_1 = ck;
                                   vh0_1 = vh1_1; vh1_1 = vh2_1; vh2_1 = cv;
                                   kss = sycl::fma(ky1, ky1, kss);
                                   vss = sycl::fma(vy1, vy1, vss);
                               }
                               kss = lane16_sum(sg, kss);
                               vss = lane16_sum(sg, vss);
                               if (m > m0) sycl::group_barrier(it.get_group());
                               if (l == 0) { sh[w] = kss; sh[8 + w] = vss; }
                               sycl::group_barrier(it.get_group());
                               const float ktot = lane16_sum(sg, l < 8 ? sh[l] : 0.0f);
                               const float vtot = lane16_sum(sg, l < 8 ? sh[8 + l] : 0.0f);
                               const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                               const float vfac = sycl::native::rsqrt(vtot / (float) head_dim + eps);
                               const size_t dst_base =
                                   (((size_t) slot * (size_t) kv_stride + (size_t) kpos) * (size_t) n_head_kv + (size_t) kh) *
                                   (size_t) head_dim;
                               if (has0) {
                                   kc[dst_base + (size_t) tid] = (sycl::half) (ky0 * kfac);
                                   vc[dst_base + (size_t) tid] = (sycl::half) (vy0 * vfac);
                               }
                               if (has1) {
                                   kc[dst_base + (size_t) (kWg + tid)] = (sycl::half) (ky1 * kfac);
                                   vc[dst_base + (size_t) (kWg + tid)] = (sycl::half) (vy1 * vfac);
                               }
                           }
                           if (!tile_kv && has0) {
                               hk[c0] = kh0_0; hk[(size_t) kv_dim + c0] = kh1_0; hk[2u * (size_t) kv_dim + c0] = kh2_0;
                               hv[c0] = vh0_0; hv[(size_t) kv_dim + c0] = vh1_0; hv[2u * (size_t) kv_dim + c0] = vh2_0;
                           }
                           if (!tile_kv && has1) {
                               hk[c1] = kh0_1; hk[(size_t) kv_dim + c1] = kh1_1; hk[2u * (size_t) kv_dim + c1] = kh2_1;
                               hv[c1] = vh0_1; hv[(size_t) kv_dim + c1] = vh1_1; hv[2u * (size_t) kv_dim + c1] = vh2_1;
                           }
                       });
    });
    if (tile_kv) {
        const auto history = q.parallel_for(sycl::range<1>((size_t) 3 * kv_dim), [=](sycl::id<1> i) {
            const size_t row = (size_t) slot_ids[0] * 3 * kv_dim + i[0];
            const size_t src = (size_t) (M - 3) * kv_dim + i[0];
            hist_k[row] = k_raw[src];
            hist_v[row] = v_raw[src];
        });
        finish(stream, history, "post_qkv_fused_multi history");
    } else {
        finish(stream, ev, "post_qkv_fused_multi");
    }
}

void sconv4_res_or_block_multi(const float* x_in, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                               float* cur_buf, float* block_dst, int M, int D, bool is_block_boundary, void* stream) {
    if (M <= 0 || D <= 0) return;
    constexpr int kWg = 256;
    constexpr float kScale = 0.4472135954999579f;
    const size_t groups = (size_t) ((D + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int d = (int) it.get_global_id(0);
            if (d >= D) return;
            const int slot = slot_ids[0];
            float* h = hist_pool + (size_t) slot * 3u * (size_t) D;
            float h0 = h[d], h1 = h[(size_t) D + d], h2 = h[2u * (size_t) D + d];
            const float* sw = static_w + (size_t) d * 4u;
            const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
            for (int m = 0; m < M; ++m) {
                const size_t off = (size_t) m * (size_t) D + (size_t) d;
                const float cur = x_in[off];
                const float acc = sycl::fma(h0, sw0, sycl::fma(h1, sw1, sycl::fma(h2, sw2, cur * sw3)));
                const float y = (cur + acc) * kScale;
                h0 = h1; h1 = h2; h2 = cur;
                if (is_block_boundary) {
                    block_dst[off] = cur_buf[off];
                    cur_buf[off] = y;
                } else {
                    cur_buf[off] += y;
                }
            }
            h[d] = h0;
            h[(size_t) D + d] = h1;
            h[2u * (size_t) D + d] = h2;
        });
    finish(stream, ev, "sconv4_res_or_block_multi");
}

void moe_reduce_sconv4_add_multi(const float* y_pairs, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                                 float* cur_buf, int M, int D, int top_k, void* stream, const int32_t* topk_idx) {
    if (M <= 0 || D <= 0 || top_k <= 0) return;
    constexpr int kWg = 256;
    constexpr float kScale = 0.4472135954999579f;
    const size_t groups = (size_t) ((D + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(
        sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int d = (int) it.get_global_id(0);
            if (d >= D) return;
            const int slot = slot_ids[0];
            float* h = hist_pool + (size_t) slot * 3u * (size_t) D;
            float h0 = h[d], h1 = h[(size_t) D + d], h2 = h[2u * (size_t) D + d];
            const float* sw = static_w + (size_t) d * 4u;
            const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
            for (int m = 0; m < M; ++m) {
                float cur = 0.0f;
                const size_t pbase = (size_t) m * (size_t) top_k;
                for (int k = 0; k < top_k; ++k) {
                    if (topk_idx != nullptr && topk_idx[pbase + (size_t) k] < 0) continue;
                    cur += y_pairs[(pbase + (size_t) k) * (size_t) D + (size_t) d];
                }
                const float acc = sycl::fma(h0, sw0, sycl::fma(h1, sw1, sycl::fma(h2, sw2, cur * sw3)));
                const float y = (cur + acc) * kScale;
                h0 = h1; h1 = h2; h2 = cur;
                cur_buf[(size_t) m * (size_t) D + (size_t) d] += y;
            }
            h[d] = h0;
            h[(size_t) D + d] = h1;
            h[2u * (size_t) D + d] = h2;
        });
    finish(stream, ev, "moe_reduce_sconv4_add_multi");
}

void shortconv4_multi(const float* x_in, const float* static_w, const float* dyn_taps, float* hist_pool,
                      const int32_t* active_slots, const int32_t* slot_tok_off, const int32_t* slot_tok_cnt,
                      const int32_t* slot_tok_idx, float* y_out, int n_active_slots, int C, int n_dyn_heads,
                      int head_dim, void* stream, float* ring_out, int ring_cap, int total_M,
                      ShortConvResidual residual) {
    if (n_active_slots <= 0 || C <= 0) return;
    const bool has_dyn = dyn_taps != nullptr && n_dyn_heads > 0 && head_dim > 0;
    const float scale = has_dyn ? (1.0f / 3.0f) : 0.4472135954999579f;
    const bool save_ring = ring_out != nullptr && ring_cap > 0;
    constexpr int kWg = 256;
    const size_t c_blocks = (size_t) ((C + kWg - 1) / kWg);
    auto& q = queue_for(stream);
    auto store = [=](size_t i, float y) {
        if (residual.block) {
            residual.block[i] = residual.cur[i];
            residual.cur[i] = y;
        } else if (residual.cur) {
            residual.cur[i] += y;
        } else {
            y_out[i] = y;
        }
    };
    // 2D-parallel fast path for single-slot prefill batches (no recurrence across tokens in a 4-tap causal conv).
    if (n_active_slots == 1 && total_M >= 32 && !save_ring && x_in != y_out) {
        constexpr int kTokPerThr = 4;
        const size_t m_blocks = (size_t) ((total_M + kTokPerThr - 1) / kTokPerThr);
        q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(m_blocks, c_blocks * kWg), sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
                const int k0 = (int) it.get_group(0) * kTokPerThr;
                const int c = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
                if (c >= C) return;
                const int slot = active_slots[0], off = slot_tok_off[0], cnt = slot_tok_cnt[0];
                if (k0 >= cnt) return;
                const float* h = hist_pool + (size_t) slot * 3u * (size_t) C;
                auto tap_in = [&](int idx) -> float {
                    if (idx < 0) return h[(size_t) (idx + 3) * (size_t) C + (size_t) c];
                    const int m = slot_tok_idx[off + idx];
                    return x_in[(size_t) m * (size_t) C + (size_t) c];
                };
                float h0 = tap_in(k0 - 3);
                float h1 = tap_in(k0 - 2);
                float h2 = tap_in(k0 - 1);
                const float* sw = static_w + (size_t) c * 4u;
                const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
                const int hd_idx = has_dyn ? (c / head_dim) : 0;
                const int k_end = sycl::min(cnt, k0 + kTokPerThr);
                for (int k = k0; k < k_end; ++k) {
                    const int m = slot_tok_idx[off + k];
                    const float cur = x_in[(size_t) m * (size_t) C + (size_t) c];
                    float acc = sycl::fma(h0, sw0, sycl::fma(h1, sw1, sycl::fma(h2, sw2, cur * sw3)));
                    if (has_dyn) {
                        const float* dt = dyn_taps + ((size_t) m * (size_t) n_dyn_heads + (size_t) hd_idx) * 4u;
                        acc = sycl::fma(cur, dt[0], sycl::fma(h2, dt[1], sycl::fma(h1, dt[2], sycl::fma(h0, dt[3], acc))));
                    }
                    store((size_t) m * (size_t) C + (size_t) c, (cur + acc) * scale);
                    h0 = h1;
                    h1 = h2;
                    h2 = cur;
                }
            });
        const auto ev = q.parallel_for(
            sycl::nd_range<1>(c_blocks * kWg, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                const int c = (int) it.get_global_id(0);
                if (c >= C) return;
                const int slot = active_slots[0], off = slot_tok_off[0], cnt = slot_tok_cnt[0];
                if (cnt <= 0) return;
                float* h = hist_pool + (size_t) slot * 3u * (size_t) C;
                const float old1 = h[(size_t) C + (size_t) c];
                const float old2 = h[2u * (size_t) C + (size_t) c];
                auto x_at = [&](int idx) -> float {
                    return x_in[(size_t) slot_tok_idx[off + idx] * (size_t) C + (size_t) c];
                };
                if (cnt >= 3) {
                    h[c] = x_at(cnt - 3);
                    h[(size_t) C + (size_t) c] = x_at(cnt - 2);
                    h[2u * (size_t) C + (size_t) c] = x_at(cnt - 1);
                } else if (cnt == 2) {
                    h[c] = old2;
                    h[(size_t) C + (size_t) c] = x_at(0);
                    h[2u * (size_t) C + (size_t) c] = x_at(1);
                } else {
                    h[c] = old1;
                    h[(size_t) C + (size_t) c] = old2;
                    h[2u * (size_t) C + (size_t) c] = x_at(0);
                }
            });
        finish(stream, ev, "shortconv4_multi");
        return;
    }
    const auto ev = q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_active_slots, c_blocks * kWg), sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
            const int si = (int) it.get_group(0);
            const int c = (int) it.get_group(1) * kWg + (int) it.get_local_id(1);
            if (c >= C) return;
            const int slot = active_slots[si], off = slot_tok_off[si], cnt = slot_tok_cnt[si];
            float* h = hist_pool + (size_t) slot * 3 * (size_t) C;
            float h0 = h[c], h1 = h[(size_t) C + c], h2 = h[(size_t) 2 * (size_t) C + c];
            const float* sw = static_w + (size_t) c * 4;
            const float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];
            const int hd_idx = has_dyn ? (c / head_dim) : 0;
            for (int k = 0; k < cnt; ++k) {
                const int m = slot_tok_idx[off + k];
                const float cur = x_in[(size_t) m * (size_t) C + c];
                float acc = sycl::fma(h0, sw0, sycl::fma(h1, sw1, sycl::fma(h2, sw2, cur * sw3)));
                if (has_dyn) {
                    const float* dt = dyn_taps + ((size_t) m * (size_t) n_dyn_heads + (size_t) hd_idx) * 4;
                    acc = sycl::fma(cur, dt[0], sycl::fma(h2, dt[1], sycl::fma(h1, dt[2], sycl::fma(h0, dt[3], acc))));
                }
                store((size_t) m * (size_t) C + c, (cur + acc) * scale);
                h0 = h1;
                h1 = h2;
                h2 = cur;
                if (save_ring && si == 0 && k < ring_cap) {
                    float* rdst = ring_out + (size_t) k * 3 * (size_t) C;
                    rdst[c] = h0;
                    rdst[(size_t) C + c] = h1;
                    rdst[(size_t) 2 * (size_t) C + c] = h2;
                }
            }
            h[c] = h0;
            h[(size_t) C + c] = h1;
            h[(size_t) 2 * (size_t) C + c] = h2;
        });
    finish(stream, ev, "shortconv4_multi");
}

void qr_l2_clip_tau(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const int32_t* pos_buf,
                    int M, int n_head, int head_dim, int d_rel, float qk_clip, float rel_clip, int log_scale_floor,
                    float log_scale_alpha, bool is_swa, void* stream) {
    if (M <= 0 || n_head <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const bool use_tau = !is_swa && log_scale_floor > 0 && log_scale_alpha != 0.0f;
    const float inv_floor = use_tau ? (1.0f / (float) log_scale_floor) : 0.0f;
    const bool has_r = r_buf != nullptr && d_rel > 0;
    const bool small_r = has_r && d_rel <= 16;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), h = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const float tau = use_tau
                                                 ? (1.0f + log_scale_alpha *
                                                               sycl::log(sycl::fmax(1.0f, (float) (pos_buf[m] + 1) * inv_floor)))
                                                 : 1.0f;

                           float* qp = q_buf + ((size_t) m * (size_t) n_head + (size_t) h) * (size_t) head_dim;
                           const float* qs = q_scale != nullptr ? (q_scale + (size_t) h * (size_t) head_dim) : nullptr;
                           float qss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                               qss = sycl::fma(v, v, qss);
                           }
                           const float qtot = wg_sum16<kWg>(it, qss, sh);
                           const float qfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(qtot) + 1e-6f)) * tau;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float v = qs != nullptr ? (qp[d] * qs[d]) : qp[d];
                               qp[d] = v * qfac;
                           }

                           if (small_r) {
                               const int sgi = tid >> 4;
                               const int lane = tid & 15;
                               const bool rl = (sgi == 0) && (lane < d_rel);
                               float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) h) * (size_t) d_rel;
                               const float* rs = r_scale != nullptr ? (r_scale + (size_t) h * (size_t) d_rel) : nullptr;
                               const float rv = rl ? (rs != nullptr ? (rp[lane] * rs[lane]) : rp[lane]) : 0.0f;
                               const float rtot = lane16_sum(it.get_sub_group(), rv * rv);
                               const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                               if (rl) rp[lane] = rv * rfac;
                           } else if (has_r) {
                               float* rp = r_buf + ((size_t) m * (size_t) n_head + (size_t) h) * (size_t) d_rel;
                               const float* rs = r_scale != nullptr ? (r_scale + (size_t) h * (size_t) d_rel) : nullptr;
                               float rss = 0.0f;
                               for (int d = tid; d < d_rel; d += kWg) {
                                   const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                   rss = sycl::fma(v, v, rss);
                               }
                               const float rtot = wg_sum16<kWg>(it, rss, sh);
                               const float rfac = sycl::fmin(1.0f, rel_clip / (sycl::sqrt(rtot) + 1e-6f)) * tau;
                               for (int d = tid; d < d_rel; d += kWg) {
                                   const float v = rs != nullptr ? (rp[d] * rs[d]) : rp[d];
                                   rp[d] = v * rfac;
                               }
                           }
                       });
    });
    finish(stream, ev, "qr_l2_clip_tau");
}

void kv_clip_rms_store_f16(const float* k_in, const float* v_in, uint16_t* k_cache, uint16_t* v_cache,
                           const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv, int head_dim,
                           float qk_clip, float eps, bool is_swa, int swa_win, int kv_stride, void* stream) {
    if (M <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    (void) swa_win;
    const int ring = is_swa ? kv_stride : 0;
    const bool pow2 = is_swa && ring > 0 && (ring & (ring - 1)) == 0;
    const int ring_mask = ring - 1;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head_kv * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), kh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const int slot = slot_ids[m], pos = pos_buf[m];
                           if (slot < 0 || pos < 0) return;   // uniform across WG: never write KV for pad rows
                           const int kpos = is_swa ? (pow2 ? (pos & ring_mask) : (pos % ring)) : pos;
                           const size_t in_base = ((size_t) m * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
                           const size_t dst_base =
                               (((size_t) slot * (size_t) kv_stride + (size_t) kpos) * (size_t) n_head_kv +
                                (size_t) kh) *
                               (size_t) head_dim;

                           float kss = 0.0f, vss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float kv = k_in[in_base + d];
                               const float vv = v_in[in_base + d];
                               kss = sycl::fma(kv, kv, kss);
                               vss = sycl::fma(vv, vv, vss);
                           }
                           const float ktot = wg_sum16<kWg>(it, kss, sh);
                           const float vtot = wg_sum16<kWg>(it, vss, sh);
                           const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                           const float vfac = sycl::native::rsqrt(vtot / (float) head_dim + eps);
                           for (int d = tid; d < head_dim; d += kWg) {
                               kc[dst_base + d] = (sycl::half) (k_in[in_base + d] * kfac);
                               vc[dst_base + d] = (sycl::half) (v_in[in_base + d] * vfac);
                           }
                       });
    });
    finish(stream, ev, "kv_clip_rms_store_f16");
}

void kv_clip_rms_store_f16_range(const float* k_in, const float* v_in, uint16_t* k_cache, uint16_t* v_cache,
                                 const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv, int head_dim,
                                 float qk_clip, float eps, int range_start, int range_len, void* stream) {
    if (M <= 0 || n_head_kv <= 0 || head_dim <= 0 || range_len <= 0) return;
    constexpr int kWg = 128;
    const int range_end = range_start + range_len;
    auto* kc = reinterpret_cast<sycl::half*>(k_cache);
    auto* vc = reinterpret_cast<sycl::half*>(v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head_kv * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), kh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const int pos = pos_buf[m];
                           if (pos < range_start || pos >= range_end) return;
                           const int slot = slot_ids[m];
                           const int kpos = pos - range_start;
                           const size_t in_base = ((size_t) m * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
                           const size_t dst_base =
                               (((size_t) slot * (size_t) range_len + (size_t) kpos) * (size_t) n_head_kv +
                                (size_t) kh) *
                               (size_t) head_dim;

                           float kss = 0.0f, vss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float kv = k_in[in_base + d];
                               const float vv = v_in[in_base + d];
                               kss = sycl::fma(kv, kv, kss);
                               vss = sycl::fma(vv, vv, vss);
                           }
                           const float ktot = wg_sum16<kWg>(it, kss, sh);
                           const float vtot = wg_sum16<kWg>(it, vss, sh);
                           const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                           const float vfac = sycl::native::rsqrt(vtot / (float) head_dim + eps);
                           for (int d = tid; d < head_dim; d += kWg) {
                               kc[dst_base + d] = (sycl::half) (k_in[in_base + d] * kfac);
                               vc[dst_base + d] = (sycl::half) (v_in[in_base + d] * vfac);
                           }
                       });
    });
    finish(stream, ev, "kv_clip_rms_store_f16_range");
}

void situ_f32(const float* gate, const float* up, float* out, int64_t n, float beta, float linear_beta, void* stream) {
    if (n <= 0) return;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> i) {
        out[i] = situ(gate[i], up[i], beta, linear_beta);
    });
    finish(stream, ev, "situ_f32");
}

void logit_softcap(float* logits, int64_t total, float cap, void* stream) {
    if (total <= 0 || cap <= 0.0f) return;
    const float inv = 1.0f / cap;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> i) {
        logits[i] = cap * sycl::tanh(sycl::clamp(logits[i] * inv, -15.0f, 15.0f));
    });
    finish(stream, ev, "logit_softcap");
}

void router_sigmoid_bias_topk(const float* r_logits, const float* r_bias, int32_t* topk_idx, float* topk_w, int M,
                              int n_experts, int k_used, float route_scale, void* stream, int ced_native_k,
                              float ced_theta, uint32_t* ced_active_acc) {
    if (M <= 0) return;
    const int k_sel = (ced_native_k > k_used) ? ced_native_k : k_used;
    const bool ced_dyn = (ced_theta > 0.0f && ced_theta < 0.99f);
    if (n_experts <= 0 || n_experts > kMaxRouterExperts || k_used <= 0 || k_sel > kMaxRouterTopK || k_sel > n_experts)
        throw core::DeviceError("router_sigmoid_bias_topk: unsupported n_experts or k_used");
    constexpr int kWg = 128;
    auto& q = queue_for(stream);
    if (n_experts <= kWg) {
        const auto ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sh_bv(8, h);
            sycl::local_accessor<int32_t, 1> sh_bi(8, h);
            sycl::local_accessor<float, 1> sh_bp(8, h);
            sycl::local_accessor<int32_t, 1> sh_win(1, h);
            h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                               const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                               const auto sg = it.get_sub_group();
                               const int w = tid >> 4, l = tid & 15;
                               const float* row = r_logits + (size_t) m * (size_t) n_experts;
                               const bool live = tid < n_experts;
                               const float my_p = live ? (1.0f / (1.0f + sycl::native::exp(-row[tid]))) : 0.0f;
                               float my_s = live ? (r_bias != nullptr ? (my_p + r_bias[tid]) : my_p) : -1e30f;

                               int32_t sel[kMaxRouterTopK] = {};
                               float pw[kMaxRouterTopK] = {};
                               float sum = 0.0f;
                               for (int k = 0; k < k_sel; ++k) {
                                   float bv = my_s;
                                   int32_t bi = tid;
                                   float bp = my_p;
#pragma unroll
                                   for (int off = 8; off >= 1; off >>= 1) {
                                       const float ov = sycl::permute_group_by_xor(sg, bv, (uint32_t) off);
                                       const int32_t oi = sycl::permute_group_by_xor(sg, bi, (uint32_t) off);
                                       const float op = sycl::permute_group_by_xor(sg, bp, (uint32_t) off);
                                       if (ov > bv || (ov == bv && oi < bi)) {
                                           bv = ov;
                                           bi = oi;
                                           bp = op;
                                       }
                                   }
                                   if (l == 0) {
                                       sh_bv[w] = bv;
                                       sh_bi[w] = bi;
                                       sh_bp[w] = bp;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   if (tid == 0) {
                                       float gv = sh_bv[0];
                                       int32_t gi = sh_bi[0];
                                       float gp = sh_bp[0];
#pragma unroll
                                       for (int s = 1; s < 8; ++s) {
                                           const float ov = sh_bv[s];
                                           const int32_t oi = sh_bi[s];
                                           if (ov > gv || (ov == gv && oi < gi)) {
                                               gv = ov;
                                               gi = oi;
                                               gp = sh_bp[s];
                                           }
                                       }
                                       sh_win[0] = gi;
                                       sel[k] = gi;
                                       pw[k] = gp;
                                       sum += gp;
                                   }
                                   sycl::group_barrier(it.get_group());
                                   if (tid == sh_win[0]) my_s = -1e30f;
                               }
                               if (tid == 0) {
                                   const float inv = route_scale / (sum + 1e-20f);
                                   if (ced_dyn) {
                                       float p_cum = 0.0f;
                                       bool keep = true;
                                       uint32_t n_kept = 0;
                                       for (int k = 0; k < k_used; ++k) {
                                           p_cum += pw[k];
                                           const float s = pw[k] / (p_cum + 1e-9f);
                                           if (k > 0 && s < ced_theta) keep = false;
                                           topk_idx[(size_t) m * (size_t) k_used + (size_t) k] = keep ? sel[k] : -1;
                                           topk_w[(size_t) m * (size_t) k_used + (size_t) k] = keep ? (pw[k] * inv) : 0.0f;
                                           if (keep) ++n_kept;
                                       }
                                       if (ced_active_acc != nullptr) {
                                           sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                            sycl::memory_scope::device,
                                                            sycl::access::address_space::global_space>(*ced_active_acc)
                                               .fetch_add(n_kept);
                                       }
                                   } else {
                                       for (int k = 0; k < k_used; ++k) {
                                           topk_idx[(size_t) m * (size_t) k_used + (size_t) k] = sel[k];
                                           topk_w[(size_t) m * (size_t) k_used + (size_t) k] = pw[k] * inv;
                                       }
                                       if (ced_active_acc != nullptr) {
                                           sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                            sycl::memory_scope::device,
                                                            sycl::access::address_space::global_space>(*ced_active_acc)
                                               .fetch_add((uint32_t) k_used);
                                       }
                                   }
                               }
                           });
        });
        finish(stream, ev, "router_sigmoid_bias_topk");
        return;
    }
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_p((size_t) n_experts, h);
        sycl::local_accessor<float, 1> sh_s((size_t) n_experts, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                           const float* row = r_logits + (size_t) m * (size_t) n_experts;
                           for (int e = tid; e < n_experts; e += kWg) {
                               const float p = 1.0f / (1.0f + sycl::native::exp(-row[e]));
                               sh_p[e] = p;
                               sh_s[e] = r_bias != nullptr ? (p + r_bias[e]) : p;
                           }
                           sycl::group_barrier(it.get_group());
                           if (tid == 0) {
                               int32_t sel[kMaxRouterTopK] = {};
                               float pw[kMaxRouterTopK] = {};
                               float sum = 0.0f;
                               for (int k = 0; k < k_sel; ++k) {
                                   int bi = 0;
                                   float bs = sh_s[0];
                                   for (int e = 1; e < n_experts; ++e) {
                                       if (sh_s[e] > bs) {
                                           bs = sh_s[e];
                                           bi = e;
                                       }
                                   }
                                   sel[k] = bi;
                                   pw[k] = sh_p[bi];
                                   sum += pw[k];
                                   sh_s[bi] = -1e30f;
                               }
                               const float inv = route_scale / (sum + 1e-20f);
                               if (ced_dyn) {
                                   float p_cum = 0.0f;
                                   bool keep = true;
                                   uint32_t n_kept = 0;
                                   for (int k = 0; k < k_used; ++k) {
                                       p_cum += pw[k];
                                       const float s = pw[k] / (p_cum + 1e-9f);
                                       if (k > 0 && s < ced_theta) keep = false;
                                       topk_idx[(size_t) m * (size_t) k_used + (size_t) k] = keep ? sel[k] : -1;
                                       topk_w[(size_t) m * (size_t) k_used + (size_t) k] = keep ? (pw[k] * inv) : 0.0f;
                                       if (keep) ++n_kept;
                                   }
                                   if (ced_active_acc != nullptr) {
                                       sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                        sycl::memory_scope::device,
                                                        sycl::access::address_space::global_space>(*ced_active_acc)
                                           .fetch_add(n_kept);
                                   }
                               } else {
                                   for (int k = 0; k < k_used; ++k) {
                                       topk_idx[(size_t) m * (size_t) k_used + (size_t) k] = sel[k];
                                       topk_w[(size_t) m * (size_t) k_used + (size_t) k] = pw[k] * inv;
                                   }
                                   if (ced_active_acc != nullptr) {
                                       sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                                        sycl::memory_scope::device,
                                                        sycl::access::address_space::global_space>(*ced_active_acc)
                                           .fetch_add((uint32_t) k_used);
                                   }
                               }
                           }
                       });
    });
    finish(stream, ev, "router_sigmoid_bias_topk");
}

namespace {

void matmul_f32(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
                int M, void* stream) {
    const uintptr_t ax = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w);
    const bool mmvf_ok = M >= 1 && M <= 16 && (n_in & 1) == 0 && (ldx & 1) == 0 && (ax & 7u) == 0 &&
                         (reinterpret_cast<uintptr_t>(y) & 3u) == 0;
    if (mmvf_ok) f32_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, M, stream);
    else f32_gemm_rows(x, ldx, w, y, ldy, n_in, n_out, M, stream);
}

}  // namespace

void loop_workspace_entry(const float* anchor, const float* s_prev, const float* norm_a, const float* norm_s,
                          const float* gs_eff, const float* gm_eff, const float* entry_a, const float* entry_b,
                          float* out, float* cat_scratch, float* rank_scratch, float* delta_scratch, int M, int D,
                          int rank, float eps_norm, float eps_match, void* stream) {
    if (M <= 0 || D <= 0 || rank <= 0) return;
    if (!anchor || !s_prev || !norm_a || !norm_s || !gs_eff || !gm_eff || !entry_a || !entry_b || !out ||
        !cat_scratch || !rank_scratch || !delta_scratch)
        throw core::DeviceError("loop_workspace_entry: null pointer");
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    // Step 1: norm_s(s_prev), norm_a(anchor) -> cat_scratch [M, 2*D], and out = anchor + gs_eff * (rms_match(ns, anchor) - anchor)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const float* ap = anchor + (size_t) m * (size_t) D;
                           const float* sp = s_prev + (size_t) m * (size_t) D;
                           float* cat = cat_scratch + (size_t) m * (2 * (size_t) D);
                           float* op = out + (size_t) m * (size_t) D;
                           float ss_a = 0.0f, ss_s = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               const float av = ap[d], sv = sp[d];
                               ss_a = sycl::fma(av, av, ss_a);
                               ss_s = sycl::fma(sv, sv, ss_s);
                           }
                           const float tot_a = wg_sum16<kWg>(it, ss_a, sh);
                           sycl::group_barrier(it.get_group());
                           const float tot_s = wg_sum16<kWg>(it, ss_s, sh);
                           const float inv_a = sycl::native::rsqrt(tot_a / (float) D + eps_norm);
                           const float inv_s = sycl::native::rsqrt(tot_s / (float) D + eps_norm);
                           const float rms_a = sycl::sqrt(tot_a / (float) D + eps_match);
                           float ss_ns = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               const float ns_d = sp[d] * inv_s * norm_s[d];
                               const float na_d = ap[d] * inv_a * norm_a[d];
                               cat[d] = ns_d;
                               cat[D + d] = na_d;
                               ss_ns = sycl::fma(ns_d, ns_d, ss_ns);
                           }
                           sycl::group_barrier(it.get_group());
                           const float tot_ns = wg_sum16<kWg>(it, ss_ns, sh);
                           const float match_scale = rms_a * sycl::native::rsqrt(tot_ns / (float) D + eps_match);
                           for (int d = tid; d < D; d += kWg) {
                               const float s_hat = cat[d] * match_scale;
                               const float av = ap[d];
                               op[d] = av + gs_eff[d] * (s_hat - av);
                           }
                       });
    });
    // Step 2: delta = (cat([ns, na]) @ entry_a^T) @ entry_b^T
    matmul_f32(cat_scratch, 2 * (int64_t) D, entry_a, rank_scratch, rank, 2 * (int64_t) D, rank, M, &q);
    matmul_f32(rank_scratch, rank, entry_b, delta_scratch, D, rank, D, M, &q);
    // Step 3: out += gm_eff * delta
    const int64_t total = (int64_t) M * (int64_t) D;
    const auto ev = q.parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> idx) {
        const int64_t i = (int64_t) idx[0];
        const int d = (int) (i % (int64_t) D);
        out[i] += gm_eff[d] * delta_scratch[i];
    });
    finish(stream, ev, "loop_workspace_entry");
}

void loop_cross_pass_mix(const float* m_prev, const float* norm_w, const float* mix_a, const float* mix_b,
                         const float* g_eff, const float* dk_eff, float* x, float* u_scratch, float* rank_scratch,
                         float* delta_scratch, int M, int D, int rank, float eps_norm, void* stream) {
    if (M <= 0 || D <= 0 || rank <= 0) return;
    if (!m_prev || !norm_w || !mix_a || !mix_b || !g_eff || !dk_eff || !x || !u_scratch || !rank_scratch ||
        !delta_scratch)
        throw core::DeviceError("loop_cross_pass_mix: null pointer");
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const float* mp = m_prev + (size_t) m * (size_t) D;
                           float* up = u_scratch + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) ss = sycl::fma(mp[d], mp[d], ss);
                           const float tot = wg_sum16<kWg>(it, ss, sh);
                           const float inv = sycl::native::rsqrt(tot / (float) D + eps_norm);
                           for (int d = tid; d < D; d += kWg) up[d] = mp[d] * inv * norm_w[d];
                       });
    });
    matmul_f32(u_scratch, D, mix_a, rank_scratch, rank, D, rank, M, &q);
    matmul_f32(rank_scratch, rank, mix_b, delta_scratch, D, rank, D, M, &q);
    const int64_t total = (int64_t) M * (int64_t) D;
    const auto ev = q.parallel_for(sycl::range<1>((size_t) total), [=](sycl::id<1> idx) {
        const int64_t i = (int64_t) idx[0];
        const int d = (int) (i % (int64_t) D);
        const float xf = x[i];
        x[i] = (xf + dk_eff[d] * xf) + g_eff[d] * delta_scratch[i];
    });
    finish(stream, ev, "loop_cross_pass_mix");
}

void loop_lora_proj_a(const float* x, int64_t ldx, const float* lora_a, float* rank_scratch, int M, int n_in, int rank,
                      void* stream) {
    if (M <= 0 || n_in <= 0 || rank <= 0) return;
    if (!x || !lora_a || !rank_scratch) throw core::DeviceError("loop_lora_proj_a: null pointer");
    auto& q = queue_for(stream);
    matmul_f32(x, ldx, lora_a, rank_scratch, rank, n_in, rank, M, &q);
    if (!stream) core::Runtime::get().finish(q);
}

namespace {

inline float bf16_vec8_fma_lo(const sycl::uint4& wv, const sycl::float4& x0, const sycl::float4& x1, float acc) {
    const uint32_t u0 = wv.x(), u1 = wv.y(), u2 = wv.z(), u3 = wv.w();
    acc = sycl::fma(sycl::bit_cast<float>(u0 << 16), x0.x(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u0 & 0xffff0000u), x0.y(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u1 << 16), x0.z(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u1 & 0xffff0000u), x0.w(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u2 << 16), x1.x(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u2 & 0xffff0000u), x1.y(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u3 << 16), x1.z(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u3 & 0xffff0000u), x1.w(), acc);
    return acc;
}

inline float bf16_vec4_fma_lo(const sycl::uint2& wv, const sycl::float4& x0, float acc) {
    const uint32_t u0 = wv.x(), u1 = wv.y();
    acc = sycl::fma(sycl::bit_cast<float>(u0 << 16), x0.x(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u0 & 0xffff0000u), x0.y(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u1 << 16), x0.z(), acc);
    acc = sycl::fma(sycl::bit_cast<float>(u1 & 0xffff0000u), x0.w(), acc);
    return acc;
}

inline uint16_t f32_to_bf16_dev(float x) {
    uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float apply_rank_epilogue(float v, int m, int r, bool apply_silu, const float* row_flag, float row_flag_cd,
                                 const float* rank_scale, float scalar_scale) {
    if (apply_silu) v = v / (1.0f + sycl::exp(-v));
    if (row_flag != nullptr && row_flag[m] > 0.5f) v *= row_flag_cd;
    v *= (rank_scale != nullptr) ? rank_scale[r] : scalar_scale;
    return v;
}

template <int NT>
sycl::event launch_lora_b_add_f32_decode(sycl::queue& q, const float* rank_scratch, const float* lora_b_eff, float* y,
                                         int64_t ldy, int n_tok, int n_out, int rank) {
    constexpr int kWg = 128;
    constexpr int kRowsPerWg = kWg / 16;
    const size_t n_wg = (size_t) ((n_out + kRowsPerWg - 1) / kRowsPerWg);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_wg * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int tid = (int) it.get_local_id(0);
            const int sg_id = tid >> 4;
            const int lane = tid & 15;
            const int j = (int) it.get_group(0) * kRowsPerWg + sg_id;
            const bool active = j < n_out;
            float acc[NT];
#pragma unroll
            for (int m = 0; m < NT; ++m) acc[m] = 0.0f;
            if (active) {
                const float* bw = lora_b_eff + (size_t) j * (size_t) rank;
                for (int r = lane; r < rank; r += 16) {
                    const float bv = bw[r];
#pragma unroll
                    for (int m = 0; m < NT; ++m) {
                        if (m < n_tok) acc[m] = sycl::fma(rank_scratch[(size_t) m * (size_t) rank + r], bv, acc[m]);
                    }
                }
            }
            const auto sg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float s = lane16_sum(sg, acc[m]);
                if (active && lane == 0 && m < n_tok) y[(size_t) m * (size_t) ldy + j] += s;
            }
        });
    });
}

template <int kWg, int NT, bool kVec8>
sycl::event launch_lora_a_bf16_decode(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* lora_a_bf16,
                                      float* rank_scratch, int n_tok, int n_in, int rank, bool apply_silu,
                                      const float* row_flag, float row_flag_cd, const float* rank_scale,
                                      float scalar_scale) {
    constexpr int kNsg = kWg / 16;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh((size_t) NT * (size_t) kNsg, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) rank * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int r = (int) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const int w = tid >> 4;
            const int l = tid & 15;
            float acc[NT];
#pragma unroll
            for (int m = 0; m < NT; ++m) acc[m] = 0.0f;
            if constexpr (kVec8) {
                const int n_vec = n_in >> 3;
                const int64_t ldx4 = ldx >> 2;
                const auto* wr = reinterpret_cast<const sycl::uint4*>(lora_a_bf16 + (size_t) r * (size_t) n_in);
                const auto* xv = reinterpret_cast<const sycl::float4*>(x);
                for (int v = tid; v < n_vec; v += kWg) {
                    const sycl::uint4 wv = wr[v];
#pragma unroll
                    for (int m = 0; m < NT; ++m) {
                        if (m < n_tok) {
                            const size_t xb = (size_t) m * (size_t) ldx4 + (size_t) (2 * v);
                            acc[m] = bf16_vec8_fma_lo(wv, xv[xb], xv[xb + 1], acc[m]);
                        }
                    }
                }
            } else {
                const uint16_t* wr = lora_a_bf16 + (size_t) r * (size_t) n_in;
                for (int c = tid; c < n_in; c += kWg) {
                    const float wv = sycl::bit_cast<float>(static_cast<uint32_t>(wr[c]) << 16);
#pragma unroll
                    for (int m = 0; m < NT; ++m) {
                        if (m < n_tok) acc[m] = sycl::fma(wv, x[(size_t) m * (size_t) ldx + c], acc[m]);
                    }
                }
            }
            const auto sg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float s = lane16_sum(sg, acc[m]);
                if (l == 0) sh[(size_t) m * (size_t) kNsg + (size_t) w] = s;
            }
            sycl::group_barrier(it.get_group());
            if (w == 0) {
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    const float p = (l < kNsg) ? sh[(size_t) m * (size_t) kNsg + (size_t) l] : 0.0f;
                    const float tot = lane16_sum(sg, p);
                    if (l == 0 && m < n_tok) {
                        rank_scratch[(size_t) m * (size_t) rank + (size_t) r] = apply_rank_epilogue(
                            tot, m, r, apply_silu, row_flag, row_flag_cd, rank_scale, scalar_scale);
                    }
                }
            }
        });
    });
}

template <int NT, int kVec>
sycl::event launch_lora_b_add_bf16_decode(sycl::queue& q, const float* rank_scratch, const uint16_t* lora_b_bf16,
                                          float* y, int64_t ldy, int n_tok, int n_out, int rank,
                                          const float* col_scale) {
    constexpr int kWg = 128;
    constexpr int kRowsPerWg = kWg / 16;
    const size_t n_wg = (size_t) ((n_out + kRowsPerWg - 1) / kRowsPerWg);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_wg * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
            const int tid = (int) it.get_local_id(0);
            const int sg_id = tid >> 4;
            const int lane = tid & 15;
            const int j = (int) it.get_group(0) * kRowsPerWg + sg_id;
            const bool active = j < n_out;
            float acc[NT];
#pragma unroll
            for (int m = 0; m < NT; ++m) acc[m] = 0.0f;
            if (active) {
                if constexpr (kVec == 8) {
                    const int n_vec = rank >> 3;
                    const int r4 = rank >> 2;
                    const auto* bw = reinterpret_cast<const sycl::uint4*>(lora_b_bf16 + (size_t) j * (size_t) rank);
                    const auto* xv = reinterpret_cast<const sycl::float4*>(rank_scratch);
                    for (int b = lane; b < n_vec; b += 16) {
                        const sycl::uint4 wv = bw[b];
#pragma unroll
                        for (int m = 0; m < NT; ++m) {
                            if (m < n_tok) {
                                const size_t xb = (size_t) m * (size_t) r4 + (size_t) (2 * b);
                                acc[m] = bf16_vec8_fma_lo(wv, xv[xb], xv[xb + 1], acc[m]);
                            }
                        }
                    }
                } else if constexpr (kVec == 4) {
                    const int n_vec = rank >> 2;
                    const auto* bw = reinterpret_cast<const sycl::uint2*>(lora_b_bf16 + (size_t) j * (size_t) rank);
                    const auto* xv = reinterpret_cast<const sycl::float4*>(rank_scratch);
                    for (int b = lane; b < n_vec; b += 16) {
                        const sycl::uint2 wv = bw[b];
#pragma unroll
                        for (int m = 0; m < NT; ++m) {
                            if (m < n_tok) {
                                acc[m] = bf16_vec4_fma_lo(wv, xv[(size_t) m * (size_t) n_vec + (size_t) b], acc[m]);
                            }
                        }
                    }
                } else {
                    const uint16_t* bw = lora_b_bf16 + (size_t) j * (size_t) rank;
                    for (int r = lane; r < rank; r += 16) {
                        const float bv = sycl::bit_cast<float>(static_cast<uint32_t>(bw[r]) << 16);
#pragma unroll
                        for (int m = 0; m < NT; ++m) {
                            if (m < n_tok) acc[m] = sycl::fma(rank_scratch[(size_t) m * (size_t) rank + r], bv, acc[m]);
                        }
                    }
                }
            }
            const float cs = (active && col_scale != nullptr) ? col_scale[j] : 1.0f;
            const auto sg = it.get_sub_group();
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                const float s = lane16_sum(sg, acc[m]);
                if (active && lane == 0 && m < n_tok) y[(size_t) m * (size_t) ldy + j] += s * cs;
            }
        });
    });
}

void cast_f32_to_bf16_rows(sycl::queue& q, const float* x, int64_t ldx, uint16_t* dst, int M, int n_in) {
    const bool vec4 = (n_in & 3) == 0 && (ldx & 3) == 0 &&
                      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0;
    constexpr int kWg = 256;
    if (vec4) {
        const int n4 = n_in >> 2;
        const int64_t ldx4 = ldx >> 2;
        const size_t total = (size_t) M * (size_t) n4;
        const size_t g = ((total + kWg - 1) / kWg) * kWg;
        const auto* src4 = reinterpret_cast<const sycl::float4*>(x);
        auto* dst2 = reinterpret_cast<sycl::uint2*>(dst);
        q.parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const int m = (int) (idx / (size_t) n4);
            const int c = (int) (idx - (size_t) m * (size_t) n4);
            const sycl::float4 v = src4[(size_t) m * (size_t) ldx4 + (size_t) c];
            const uint32_t p0 = (uint32_t) f32_to_bf16_dev(v.x()) | ((uint32_t) f32_to_bf16_dev(v.y()) << 16);
            const uint32_t p1 = (uint32_t) f32_to_bf16_dev(v.z()) | ((uint32_t) f32_to_bf16_dev(v.w()) << 16);
            dst2[idx] = sycl::uint2(p0, p1);
        });
        return;
    }
    const size_t total = (size_t) M * (size_t) n_in;
    const size_t g = ((total + kWg - 1) / kWg) * kWg;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int m = (int) (idx / (size_t) n_in);
        const int c = (int) (idx - (size_t) m * (size_t) n_in);
        dst[idx] = f32_to_bf16_dev(x[(size_t) m * (size_t) ldx + (size_t) c]);
    });
}

void rank_epilogue_and_cast(sycl::queue& q, float* rank_scratch, uint16_t* rank_bf16_out, int M, int rank,
                            bool apply_silu, const float* row_flag, float row_flag_cd, const float* rank_scale,
                            float scalar_scale) {
    constexpr int kWg = 256;
    const size_t total = (size_t) M * (size_t) rank;
    const size_t g = ((total + kWg - 1) / kWg) * kWg;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int m = (int) (idx / (size_t) rank);
        const int r = (int) (idx - (size_t) m * (size_t) rank);
        const float v = apply_rank_epilogue(rank_scratch[idx], m, r, apply_silu, row_flag, row_flag_cd, rank_scale,
                                            scalar_scale);
        if (rank_bf16_out != nullptr) rank_bf16_out[idx] = f32_to_bf16_dev(v);
        else rank_scratch[idx] = v;
    });
}

sycl::event add_col_scaled_rows(sycl::queue& q, float* y, int64_t ldy, const float* delta, const float* col_scale,
                                int M, int n_out) {
    constexpr int kWg = 256;
    const bool vec4 = (n_out & 3) == 0 && (ldy & 3) == 0 &&
                      ((reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(delta) |
                        reinterpret_cast<uintptr_t>(col_scale)) & 15u) == 0;
    if (vec4) {
        const int n4 = n_out >> 2;
        const int64_t ldy4 = ldy >> 2;
        const size_t total = (size_t) M * (size_t) n4;
        const size_t g = ((total + kWg - 1) / kWg) * kWg;
        auto* y4 = reinterpret_cast<sycl::float4*>(y);
        const auto* d4 = reinterpret_cast<const sycl::float4*>(delta);
        const auto* c4 = reinterpret_cast<const sycl::float4*>(col_scale);
        return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const int m = (int) (idx / (size_t) n4);
            const int c = (int) (idx - (size_t) m * (size_t) n4);
            const size_t yo = (size_t) m * (size_t) ldy4 + (size_t) c;
            const sycl::float4 yv = y4[yo];
            const sycl::float4 dv = d4[idx];
            const sycl::float4 cv = c4[c];
            y4[yo] = sycl::float4(sycl::fma(dv.x(), cv.x(), yv.x()), sycl::fma(dv.y(), cv.y(), yv.y()),
                                  sycl::fma(dv.z(), cv.z(), yv.z()), sycl::fma(dv.w(), cv.w(), yv.w()));
        });
    }
    const size_t total = (size_t) M * (size_t) n_out;
    const size_t g = ((total + kWg - 1) / kWg) * kWg;
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(kWg)),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int m = (int) (idx / (size_t) n_out);
        const int j = (int) (idx - (size_t) m * (size_t) n_out);
        y[(size_t) m * (size_t) ldy + (size_t) j] =
            sycl::fma(delta[idx], col_scale[j], y[(size_t) m * (size_t) ldy + (size_t) j]);
    });
}

}  // namespace

void loop_lora_proj_b_add(const float* rank_scratch, const float* lora_b_eff, float* y, int64_t ldy, int M, int n_out,
                          int rank, void* stream) {
    if (M <= 0 || n_out <= 0 || rank <= 0) return;
    if (!rank_scratch || !lora_b_eff || !y) throw core::DeviceError("loop_lora_proj_b_add: null pointer");
    auto& q = queue_for(stream);
    sycl::event ev;
    if (M <= 16) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int nm = std::min(8, M - m0);
            const float* rs = rank_scratch + (size_t) m0 * (size_t) rank;
            float* ys = y + (size_t) m0 * (size_t) ldy;
            switch (nm) {
                case 1: ev = launch_lora_b_add_f32_decode<1>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
                case 2: ev = launch_lora_b_add_f32_decode<2>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
                case 3: ev = launch_lora_b_add_f32_decode<3>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
                case 4: ev = launch_lora_b_add_f32_decode<4>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
                case 5: ev = launch_lora_b_add_f32_decode<5>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
                case 6: ev = launch_lora_b_add_f32_decode<6>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
                default: ev = launch_lora_b_add_f32_decode<8>(q, rs, lora_b_eff, ys, ldy, nm, n_out, rank); break;
            }
        }
    } else {
        // 64x64 output tile with 4x4 register blocking per thread (16x16 threads/WG) and coalesced output writes.
        constexpr int BM = 64, BN = 64, BK = 16, TY = 16, TX = 16;
        const size_t gm = (size_t) ((M + BM - 1) / BM) * TY;
        const size_t gn = (size_t) ((n_out + BN - 1) / BN) * TX;
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 2> xs(sycl::range<2>(BM, BK + 1), h);
            sycl::local_accessor<float, 2> ws(sycl::range<2>(BN, BK + 1), h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(TY, TX)),
                           [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(TY, TX)]] {
                const int li = (int) it.get_local_id(0), lj = (int) it.get_local_id(1);
                const int m0 = (int) it.get_group(0) * BM;
                const int n0 = (int) it.get_group(1) * BN;
                float acc[4][4] = {};
                for (int k0 = 0; k0 < rank; k0 += BK) {
                    const int k = k0 + lj;
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int rm = u * TY + li;
                        const int t = m0 + rm;
                        xs[rm][lj] = (t < M && k < rank) ? rank_scratch[(size_t) t * (size_t) rank + k] : 0.0f;
                        const int rn = u * TY + li;
                        const int ro = n0 + rn;
                        ws[rn][lj] = (ro < n_out && k < rank) ? lora_b_eff[(size_t) ro * (size_t) rank + k] : 0.0f;
                    }
                    sycl::group_barrier(it.get_group());
                    for (int kk = 0; kk < BK; ++kk) {
                        float xv[4], wv[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            xv[u] = xs[u * TY + li][kk];
                            wv[u] = ws[u * TX + lj][kk];
                        }
#pragma unroll
                        for (int um = 0; um < 4; ++um)
#pragma unroll
                            for (int un = 0; un < 4; ++un) acc[um][un] = sycl::fma(xv[um], wv[un], acc[um][un]);
                    }
                    sycl::group_barrier(it.get_group());
                }
#pragma unroll
                for (int um = 0; um < 4; ++um) {
                    const int t = m0 + um * TY + li;
                    if (t >= M) continue;
#pragma unroll
                    for (int un = 0; un < 4; ++un) {
                        const int o = n0 + un * TX + lj;
                        if (o < n_out) y[(size_t) t * (size_t) ldy + o] += acc[um][un];
                    }
                }
            });
        });
    }
    finish(stream, ev, "loop_lora_proj_b_add");
}

void loop_lora_add(const float* x, int64_t ldx, const float* lora_a, const float* lora_b_eff, float* y, int64_t ldy,
                   float* rank_scratch, int M, int n_in, int n_out, int rank, void* stream) {
    if (M <= 0 || n_in <= 0 || n_out <= 0 || rank <= 0) return;
    if (!x || !lora_a || !lora_b_eff || !y || !rank_scratch)
        throw core::DeviceError("loop_lora_add: null pointer");
    auto& q = queue_for(stream);
    loop_lora_proj_a(x, ldx, lora_a, rank_scratch, M, n_in, rank, &q);
    loop_lora_proj_b_add(rank_scratch, lora_b_eff, y, ldy, M, n_out, rank, &q);
    if (!stream) core::Runtime::get().finish(q);
}

void loop_lora_proj_a_bf16(const float* x, int64_t ldx, const uint16_t* lora_a_bf16, float* rank_scratch, int M,
                           int n_in, int rank, void* stream, uint16_t* x_bf16_scratch, bool apply_silu,
                           const float* row_flag, float row_flag_cd, const float* rank_scale, float scalar_scale,
                           uint16_t* rank_bf16_out) {
    if (M <= 0 || n_in <= 0 || rank <= 0) return;
    if (!x || !lora_a_bf16 || !rank_scratch) throw core::DeviceError("loop_lora_proj_a_bf16: null pointer");
    auto& q = queue_for(stream);
    if (M <= 16) {
        const bool vec8 = (n_in & 7) == 0 && (ldx & 3) == 0 &&
                          ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(lora_a_bf16)) & 15u) == 0;
        const bool wide_in = n_in >= 4096;
        sycl::event ev;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int nm = std::min(8, M - m0);
            const float* xm = x + (size_t) m0 * (size_t) ldx;
            float* rm = rank_scratch + (size_t) m0 * (size_t) rank;
            const float* fm = row_flag != nullptr ? (row_flag + m0) : nullptr;
            auto go = [&]<int NT>() {
                if (vec8 && wide_in) {
                    ev = launch_lora_a_bf16_decode<256, NT, true>(q, xm, ldx, lora_a_bf16, rm, nm, n_in, rank,
                                                                  apply_silu, fm, row_flag_cd, rank_scale,
                                                                  scalar_scale);
                } else if (vec8) {
                    ev = launch_lora_a_bf16_decode<128, NT, true>(q, xm, ldx, lora_a_bf16, rm, nm, n_in, rank,
                                                                  apply_silu, fm, row_flag_cd, rank_scale,
                                                                  scalar_scale);
                } else {
                    ev = launch_lora_a_bf16_decode<128, NT, false>(q, xm, ldx, lora_a_bf16, rm, nm, n_in, rank,
                                                                   apply_silu, fm, row_flag_cd, rank_scale,
                                                                   scalar_scale);
                }
            };
            switch (nm) {
                case 1: go.template operator()<1>(); break;
                case 2: go.template operator()<2>(); break;
                case 3: go.template operator()<3>(); break;
                case 4: go.template operator()<4>(); break;
                case 5: go.template operator()<5>(); break;
                case 6: go.template operator()<6>(); break;
                default: go.template operator()<8>(); break;
            }
        }
        finish(stream, ev, "loop_lora_proj_a_bf16");
        return;
    }
    // Prefill path: use shared matrix-engine GEMM (XMX / Tensor Cores / WMMA) when shapes and alignment allow.
    const bool need_epilogue =
        apply_silu || row_flag != nullptr || rank_scale != nullptr || scalar_scale != 1.0f || rank_bf16_out != nullptr;
    if (x_bf16_scratch != nullptr && xmx_gemm_ok(x_bf16_scratch, lora_a_bf16, rank_scratch, rank, n_in, rank)) {
        cast_f32_to_bf16_rows(q, x, ldx, x_bf16_scratch, M, n_in);
        xmx_gemm(XmxType::bf16, x_bf16_scratch, lora_a_bf16, rank_scratch, M, rank, n_in, rank, &q, false);
        if (need_epilogue) {
            rank_epilogue_and_cast(q, rank_scratch, rank_bf16_out, M, rank, apply_silu, row_flag, row_flag_cd,
                                   rank_scale, scalar_scale);
        }
        if (!stream) core::Runtime::get().finish(q);
        return;
    }
    // Fallback tiled BF16 GEMM (16x16 tiles keep high WG count on small-rank prefill chunks).
    constexpr int TS = 16;
    const size_t gm = (size_t) ((M + TS - 1) / TS) * TS;
    const size_t gn = (size_t) ((rank + TS - 1) / TS) * TS;
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> xs(sycl::range<2>(TS, TS + 1), h);
        sycl::local_accessor<float, 2> ws(sycl::range<2>(TS, TS + 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(TS, TS)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(TS, TS)]] {
            const int li = (int) it.get_local_id(0), lj = (int) it.get_local_id(1);
            const int t = (int) it.get_group(0) * TS + li;
            const int ro = (int) it.get_group(1) * TS + li;
            const int o = (int) it.get_group(1) * TS + lj;
            float acc = 0.0f;
            for (int k0 = 0; k0 < n_in; k0 += TS) {
                const int k = k0 + lj;
                xs[li][lj] = (t < M && k < n_in) ? x[(size_t) t * (size_t) ldx + k] : 0.0f;
                ws[li][lj] = (ro < rank && k < n_in)
                                 ? sycl::bit_cast<float>(static_cast<uint32_t>(lora_a_bf16[(size_t) ro * (size_t) n_in + k]) << 16)
                                 : 0.0f;
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < TS; ++kk) acc = sycl::fma(xs[li][kk], ws[lj][kk], acc);
                sycl::group_barrier(it.get_group());
            }
            if (t < M && o < rank) {
                const float v = apply_rank_epilogue(acc, t, o, apply_silu, row_flag, row_flag_cd, rank_scale,
                                                    scalar_scale);
                rank_scratch[(size_t) t * (size_t) rank + o] = v;
                if (rank_bf16_out != nullptr) rank_bf16_out[(size_t) t * (size_t) rank + o] = f32_to_bf16_dev(v);
            }
        });
    });
    finish(stream, ev, "loop_lora_proj_a_bf16");
}

void loop_lora_proj_b_add_bf16(const float* rank_scratch, const uint16_t* lora_b_bf16, float* y, int64_t ldy, int M,
                               int n_out, int rank, void* stream, const float* col_scale, const uint16_t* rank_bf16,
                               float* delta_scratch) {
    if (M <= 0 || n_out <= 0 || rank <= 0) return;
    if (!rank_scratch || !lora_b_bf16 || !y) throw core::DeviceError("loop_lora_proj_b_add_bf16: null pointer");
    auto& q = queue_for(stream);
    if (M <= 16) {
        const bool vec8 = rank >= 128 && (rank & 7) == 0 &&
                          ((reinterpret_cast<uintptr_t>(lora_b_bf16) | reinterpret_cast<uintptr_t>(rank_scratch)) & 15u) == 0;
        const bool vec4 = !vec8 && (rank & 3) == 0 && (reinterpret_cast<uintptr_t>(lora_b_bf16) & 7u) == 0 &&
                          (reinterpret_cast<uintptr_t>(rank_scratch) & 15u) == 0;
        sycl::event ev;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int nm = std::min(8, M - m0);
            const float* rs = rank_scratch + (size_t) m0 * (size_t) rank;
            float* ys = y + (size_t) m0 * (size_t) ldy;
            auto go = [&]<int NT>() {
                if (vec8) {
                    ev = launch_lora_b_add_bf16_decode<NT, 8>(q, rs, lora_b_bf16, ys, ldy, nm, n_out, rank, col_scale);
                } else if (vec4) {
                    ev = launch_lora_b_add_bf16_decode<NT, 4>(q, rs, lora_b_bf16, ys, ldy, nm, n_out, rank, col_scale);
                } else {
                    ev = launch_lora_b_add_bf16_decode<NT, 1>(q, rs, lora_b_bf16, ys, ldy, nm, n_out, rank, col_scale);
                }
            };
            switch (nm) {
                case 1: go.template operator()<1>(); break;
                case 2: go.template operator()<2>(); break;
                case 3: go.template operator()<3>(); break;
                case 4: go.template operator()<4>(); break;
                case 5: go.template operator()<5>(); break;
                case 6: go.template operator()<6>(); break;
                default: go.template operator()<8>(); break;
            }
        }
        finish(stream, ev, "loop_lora_proj_b_add_bf16");
        return;
    }
    // Prefill path: use shared matrix-engine GEMM (XMX / Tensor Cores / WMMA).
    if (rank_bf16 != nullptr && col_scale == nullptr && xmx_gemm_ok(rank_bf16, lora_b_bf16, y, n_out, rank, ldy)) {
        xmx_gemm(XmxType::bf16, rank_bf16, lora_b_bf16, y, M, n_out, rank, ldy, &q, /*accumulate=*/true);
        if (!stream) core::Runtime::get().finish(q);
        return;
    }
    if (rank_bf16 != nullptr && col_scale != nullptr && delta_scratch != nullptr &&
        xmx_gemm_ok(rank_bf16, lora_b_bf16, delta_scratch, n_out, rank, n_out)) {
        xmx_gemm(XmxType::bf16, rank_bf16, lora_b_bf16, delta_scratch, M, n_out, rank, n_out, &q, /*accumulate=*/false);
        const auto ev = add_col_scaled_rows(q, y, ldy, delta_scratch, col_scale, M, n_out);
        finish(stream, ev, "loop_lora_proj_b_add_bf16");
        return;
    }
    // Fallback tiled BF16 GEMM (16x16 tiles, coalesced output writes).
    constexpr int TS = 16;
    const size_t gm = (size_t) ((M + TS - 1) / TS) * TS;
    const size_t gn = (size_t) ((n_out + TS - 1) / TS) * TS;
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> xs(sycl::range<2>(TS, TS + 1), h);
        sycl::local_accessor<float, 2> ws(sycl::range<2>(TS, TS + 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gm, gn), sycl::range<2>(TS, TS)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(TS, TS)]] {
            const int li = (int) it.get_local_id(0), lj = (int) it.get_local_id(1);
            const int t = (int) it.get_group(0) * TS + li;
            const int ro = (int) it.get_group(1) * TS + li;
            const int o = (int) it.get_group(1) * TS + lj;
            float acc = 0.0f;
            for (int k0 = 0; k0 < rank; k0 += TS) {
                const int k = k0 + lj;
                xs[li][lj] = (t < M && k < rank) ? rank_scratch[(size_t) t * (size_t) rank + k] : 0.0f;
                ws[li][lj] = (ro < n_out && k < rank)
                                 ? sycl::bit_cast<float>(static_cast<uint32_t>(lora_b_bf16[(size_t) ro * (size_t) rank + k]) << 16)
                                 : 0.0f;
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < TS; ++kk) acc = sycl::fma(xs[li][kk], ws[lj][kk], acc);
                sycl::group_barrier(it.get_group());
            }
            if (t < M && o < n_out) {
                const float cs = (col_scale != nullptr) ? col_scale[o] : 1.0f;
                y[(size_t) t * (size_t) ldy + o] += acc * cs;
            }
        });
    });
    finish(stream, ev, "loop_lora_proj_b_add_bf16");
}

void loop_cd_hidden(float* m_prev, const float* m_ref, float omega, bool rms_match_enabled, float outlier_rms_thresh,
                    float eps, int M, int D, void* stream) {
    if (M <= 0 || D <= 0 || omega == 0.0f) return;
    if (!m_prev || !m_ref) throw core::DeviceError("loop_cd_hidden: null pointer");
    constexpr int kWg = 256;
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           float* mp = m_prev + (size_t) m * (size_t) D;
                           const float* rp = m_ref + (size_t) m * (size_t) D;
                           float ss_ref = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               const float v = mp[d];
                               ss_ref = sycl::fma(v, v, ss_ref);
                           }
                           const float tot_ref = wg_sum16<kWg>(it, ss_ref, sh);
                           const float cutoff =
                               outlier_rms_thresh > 0.0f ? outlier_rms_thresh * sycl::sqrt(tot_ref / (float) D + eps) : 0.0f;
                           float ss_kept_src = 0.0f, ss_kept_ref = 0.0f, keep_cnt = 0.0f;
                           for (int d = tid; d < D; d += kWg) {
                               const float mv = mp[d];
                               const bool keep = outlier_rms_thresh <= 0.0f || sycl::fabs(mv) <= cutoff;
                               const float h_cd = keep ? mv + omega * (mv - rp[d]) : mv;
                               if (keep) {
                                   ss_kept_src = sycl::fma(h_cd, h_cd, ss_kept_src);
                                   ss_kept_ref = sycl::fma(mv, mv, ss_kept_ref);
                                   keep_cnt += 1.0f;
                               }
                           }
                           float scale = 1.0f;
                           if (rms_match_enabled) {
                               sycl::group_barrier(it.get_group());
                               const float tot_kept_src = wg_sum16<kWg>(it, ss_kept_src, sh);
                               sycl::group_barrier(it.get_group());
                               const float tot_kept_ref = wg_sum16<kWg>(it, ss_kept_ref, sh);
                               sycl::group_barrier(it.get_group());
                               const float tot_cnt = wg_sum16<kWg>(it, keep_cnt, sh);
                               if (tot_cnt > 0.0f) {
                                   const float denom = tot_cnt < 1.0f ? 1.0f : tot_cnt;
                                   scale = sycl::sqrt(tot_kept_ref / denom + eps) *
                                           sycl::native::rsqrt(tot_kept_src / denom + eps);
                               }
                           }
                           for (int d = tid; d < D; d += kWg) {
                               const float mv = mp[d];
                               const bool keep = outlier_rms_thresh <= 0.0f || sycl::fabs(mv) <= cutoff;
                               if (keep) {
                                   const float h_cd = mv + omega * (mv - rp[d]);
                                   mp[d] = rms_match_enabled ? h_cd * scale : h_cd;
                               }
                           }
                       });
    });
    finish(stream, ev, "loop_cd_hidden");
}

void loop_gdn_ab_gates(const float* alpha_raw, const float* beta_raw, const float* dt, const float* ssm_a,
                       float* gate_out, float* beta_out, int M, int HV, void* stream) {
    if (M <= 0 || HV <= 0) return;
    if (!alpha_raw || !beta_raw || !dt || !ssm_a || !gate_out || !beta_out)
        throw core::DeviceError("loop_gdn_ab_gates: null pointer");
    auto& q = queue_for(stream);
    const size_t total = (size_t) M * (size_t) HV;
    const auto ev = q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const int h = (int) (i % (size_t) HV);
        const float v = alpha_raw[i] + dt[h];
        const float sp = v > 20.0f ? v : sycl::log1p(sycl::native::exp(v));
        gate_out[i] = sp * ssm_a[h];
        beta_out[i] = 1.0f / (1.0f + sycl::native::exp(-beta_raw[i]));
    });
    finish(stream, ev, "loop_gdn_ab_gates");
}

void loop_f16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!src || !dst) throw core::DeviceError("loop_f16_to_f32: null pointer");
    auto& q = queue_for(stream);
    const auto* hs = reinterpret_cast<const sycl::half*>(src);
    const auto ev = q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
        dst[idx[0]] = static_cast<float>(hs[idx[0]]);
    });
    finish(stream, ev, "loop_f16_to_f32");
}

void llkv_rms_norm_f16(const float* cur, uint16_t* out_f16, int M, int D, float eps, void* stream) {
    if (M <= 0 || D <= 0) return;
    if (!cur || !out_f16) throw core::DeviceError("llkv_rms_norm_f16: null pointer");
    constexpr int kWg = 256;
    auto* dst = reinterpret_cast<sycl::half*>(out_f16);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(16, h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) M * kWg), sycl::range<1>(kWg)),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0);
                           const int tid = (int) it.get_local_id(0);
                           const float* x = cur + (size_t) m * (size_t) D;
                           sycl::half* y = dst + (size_t) m * (size_t) D;
                           float ss = 0.0f;
                           for (int d = tid; d < D; d += kWg) ss = sycl::fma(x[d], x[d], ss);
                           const float tot = wg_sum16<kWg>(it, ss, sh);
                           const float inv = sycl::native::rsqrt(tot / (float) D + eps);
                           for (int d = tid; d < D; d += kWg) y[d] = (sycl::half) (x[d] * inv);
                       });
    });
    finish(stream, ev, "llkv_rms_norm_f16");
}

void llkv_bias_silu_f16(const float* in, const float* bias, uint16_t* out_f16, int M, int H, void* stream) {
    if (M <= 0 || H <= 0) return;
    if (!in || !bias || !out_f16) throw core::DeviceError("llkv_bias_silu_f16: null pointer");
    auto* dst = reinterpret_cast<sycl::half*>(out_f16);
    auto& q = queue_for(stream);
    const size_t total = (size_t) M * (size_t) H;
    const auto ev = q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
        const size_t i = idx[0];
        const float v = in[i] + bias[i % (size_t) H];
        dst[i] = (sycl::half) (v / (1.0f + sycl::native::exp(-v)));
    });
    finish(stream, ev, "llkv_bias_silu_f16");
}

void llkv_residual_kv_clip_rms_store_f16(const uint16_t* src_k_cache, const uint16_t* src_v_cache, const float* dk,
                                         const float* bk, const float* dv, const float* bv, uint16_t* dst_k_cache,
                                         uint16_t* dst_v_cache, const int32_t* slot_ids, const int32_t* pos_buf, int M,
                                         int n_head_kv, int head_dim, float qk_clip, float eps, int kv_stride,
                                         void* stream) {
    if (M <= 0 || n_head_kv <= 0 || head_dim <= 0) return;
    constexpr int kWg = 128;
    const auto* skc = reinterpret_cast<const sycl::half*>(src_k_cache);
    const auto* svc = reinterpret_cast<const sycl::half*>(src_v_cache);
    auto* dkc = reinterpret_cast<sycl::half*>(dst_k_cache);
    auto* dvc = reinterpret_cast<sycl::half*>(dst_v_cache);
    auto& q = queue_for(stream);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh(8, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) M, (size_t) n_head_kv * kWg), sycl::range<2>(1, kWg)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_work_group_size(1, kWg)]] LOOP_OPS_REQD_SG {
                           const int m = (int) it.get_group(0), kh = (int) it.get_group(1), tid = (int) it.get_local_id(1);
                           const int slot = slot_ids[m], pos = pos_buf[m];
                           const size_t in_base = ((size_t) m * (size_t) n_head_kv + (size_t) kh) * (size_t) head_dim;
                           const size_t b_base = (size_t) kh * (size_t) head_dim;
                           const size_t kv_base =
                               (((size_t) slot * (size_t) kv_stride + (size_t) pos) * (size_t) n_head_kv +
                                (size_t) kh) *
                               (size_t) head_dim;

                           float kss = 0.0f, vss = 0.0f;
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float khv = (float) skc[kv_base + d] + dk[in_base + d] + bk[b_base + d];
                               const float vhv = (float) svc[kv_base + d] + dv[in_base + d] + bv[b_base + d];
                               kss = sycl::fma(khv, khv, kss);
                               vss = sycl::fma(vhv, vhv, vss);
                           }
                           const float ktot = wg_sum16<kWg>(it, kss, sh);
                           const float vtot = wg_sum16<kWg>(it, vss, sh);
                           const float kfac = sycl::fmin(1.0f, qk_clip / (sycl::sqrt(ktot) + 1e-6f));
                           const float vfac = sycl::native::rsqrt(vtot / (float) head_dim + eps);
                           for (int d = tid; d < head_dim; d += kWg) {
                               const float khv = (float) skc[kv_base + d] + dk[in_base + d] + bk[b_base + d];
                               const float vhv = (float) svc[kv_base + d] + dv[in_base + d] + bv[b_base + d];
                               dkc[kv_base + d] = (sycl::half) (khv * kfac);
                               dvc[kv_base + d] = (sycl::half) (vhv * vfac);
                           }
                       });
    });
    finish(stream, ev, "llkv_residual_kv_clip_rms_store_f16");
}

void llkv_copy_swa_kv_f16(const uint16_t* src_k, const uint16_t* src_v, uint16_t* dst_k, uint16_t* dst_v,
                          const int32_t* slot_ids, const int32_t* pos_buf, int M, int kv_dim, int kv_stride,
                          void* stream) {
    if (M <= 0 || kv_dim <= 0 || kv_stride <= 0) return;
    const bool pow2 = (kv_stride & (kv_stride - 1)) == 0;
    const int ring_mask = kv_stride - 1;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<2>((size_t) M, (size_t) kv_dim), [=](sycl::id<2> id) {
        const int m = (int) id[0], c = (int) id[1];
        const int slot = slot_ids[m], pos = pos_buf[m];
        const int kpos = pow2 ? (pos & ring_mask) : (pos % kv_stride);
        const size_t off = ((size_t) slot * (size_t) kv_stride + (size_t) kpos) * (size_t) kv_dim + (size_t) c;
        dst_k[off] = src_k[off];
        dst_v[off] = src_v[off];
    });
    finish(stream, ev, "llkv_copy_swa_kv_f16");
}

void llkv_pool4_f16(const uint16_t* h_p_f16, uint16_t* h_mean_f16, int n_blocks, int H, void* stream) {
    if (n_blocks <= 0 || H <= 0) return;
    const auto* src = reinterpret_cast<const sycl::half*>(h_p_f16);
    auto* dst = reinterpret_cast<sycl::half*>(h_mean_f16);
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<2>((size_t) n_blocks, (size_t) H), [=](sycl::id<2> id) {
        const size_t b = id[0], h = id[1];
        const size_t r0 = (b * 4u) * (size_t) H + h;
        const float sum = (float) src[r0] + (float) src[r0 + (size_t) H] + (float) src[r0 + 2u * (size_t) H] +
                          (float) src[r0 + 3u * (size_t) H];
        dst[b * (size_t) H + h] = (sycl::half) (sum * 0.25f);
    });
    finish(stream, ev, "llkv_pool4_f16");
}

void llkv_add_bias_inplace(float* y, const float* bias, int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    auto& q = queue_for(stream);
    const auto ev = q.parallel_for(sycl::range<2>((size_t) rows, (size_t) cols), [=](sycl::id<2> id) {
        y[id[0] * (size_t) cols + id[1]] += bias[id[1]];
    });
    finish(stream, ev, "llkv_add_bias_inplace");
}

}  // namespace strata::kernels
