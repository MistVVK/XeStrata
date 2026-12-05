// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/glm5.cpp - see include/strata/kernels/glm5.hpp.
//
// Transcribed from llama.cpp f9a95ae (src/models/glm5-next.cpp; ggml/src/ggml-cpu/ops.cpp's dsv4_hc_comb,
// gated_delta_net and swiglu_clamp); MIT License, Copyright (c) 2023-2026 The ggml authors, see
// third_party/main/ggml/LICENSE.  The KDA step keeps the layout and the sub-group shape of native_gdn.cpp.
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/q8_act.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "attn_parts.hpp"
#include "nv_mma.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_glm5
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/kernels/rows_cols.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HC = 4;                  // the mHC streams (model_spec refuses another count)
constexpr int MIX = (2 + HC) * HC;     // pre, post and the HC x HC comb
constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event, const char* what) {
    if (!stream) core::Runtime::get().wait(event, what);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

}  // namespace

void glm5_hc_pre(const float* x, const float* mixes, const float* scale, const float* base, float rms_eps, float hc_eps,
                 int iters, float* y, float* post, float* comb, int64_t n_embd, int64_t n_tokens, void* stream,
                 int streams, float pre_scale, HcRms rms) {
    if (n_tokens <= 0) return;
    if (streams != 2 && streams != 4) throw core::DeviceError("glm5_hc_pre: unsupported stream count");
    if (n_embd <= 0 || iters < 1) throw core::DeviceError("glm5_hc_pre: n_embd " + std::to_string(n_embd) + ", iters " +
                                                          std::to_string(iters));
    constexpr int WG = 256;
    const int64_t N = n_embd;
    if (streams == 2) {   // SenseNova-Loop: pre/post/bias and row-major log-domain Sinkhorn
        const auto event = queue_for(stream).submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> pre(sycl::range<1>(2), h);
            h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
                const int64_t t = (int64_t) it.get_group(0);
                const int lid = (int) it.get_local_id(0);
                const float* xt = x + t * 2 * N;
                float ss = 0.0f;
                for (int64_t i = lid; i < 2 * N; i += WG) ss += xt[i] * xt[i];
                ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
                if (lid == 0) {
                    const float inv = sycl::rsqrt(ss / (float) (2 * N) + rms_eps);
                    float m[8];
                    for (int i = 0; i < 8; ++i) m[i] = mixes[t * 8 + i] * inv + base[i];
                    for (int i = 0; i < 2; ++i) {
                        pre[i] = pre_scale * sigmoid(m[i]);
                        post[t * 2 + i] = 2.0f * sigmoid(m[2 + i]);
                    }
                    auto normalize = [](float& a, float& b) {
                        const float delta = a - b;
                        const float z = sycl::log1p(sycl::exp(-sycl::fabs(delta)));
                        a = sycl::fmin(delta, 0.0f) - z;
                        b = sycl::fmin(-delta, 0.0f) - z;
                    };
                    for (int i = 0; i < iters; ++i) {
                        normalize(m[4], m[5]); normalize(m[6], m[7]);
                        normalize(m[4], m[6]); normalize(m[5], m[7]);
                    }
                    for (int i = 0; i < 4; ++i) comb[t * 4 + i] = sycl::exp(m[4 + i]);
                }
                sycl::group_barrier(it.get_group());
                for (int64_t n = lid; n < N; n += WG) y[t * N + n] = xt[n] * pre[0] + xt[N + n] * pre[1];
            });
        });
        sync_if_needed(stream, event, "glm5_hc_pre");
        return;
    }
    const bool outside = rms == HcRms::eps_outside_sqrt;
    const auto event = queue_for(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> pre_l(sycl::range<1>(HC), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xt = x + t * HC * N;
            // the RMS of the token's 4N stream values
            float ss = 0.0f;
            for (int64_t i = lid; i < HC * N; i += WG) ss += xt[i] * xt[i];
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            if (lid == 0) {
                const float inv = outside ? 1.0f / (sycl::sqrt(ss / (float) (HC * N)) + rms_eps)
                                          : 1.0f / sycl::sqrt(ss / (float) (HC * N) + rms_eps);
                float m[MIX];
                for (int i = 0; i < MIX; ++i) m[i] = mixes[t * MIX + i] * inv;
                for (int s = 0; s < HC; ++s) {
                    pre_l[s] = sigmoid(m[s] * scale[0] + base[s]) + hc_eps;
                    post[t * HC + s] = 2.0f * sigmoid(m[HC + s] * scale[1] + base[HC + s]);
                }
                // ggml_dsv4_hc_comb: softmax over dst for each src, + eps, then the Sinkhorn rounds
                float c[HC * HC];
                for (int src = 0; src < HC; ++src) {
                    float mx = -INFINITY;
                    for (int dst = 0; dst < HC; ++dst) {
                        const int idx = dst + HC * src;
                        c[idx] = m[2 * HC + idx] * scale[2] + base[2 * HC + idx];
                        mx = sycl::fmax(mx, c[idx]);
                    }
                    float sum = 0.0f;
                    for (int dst = 0; dst < HC; ++dst) {
                        const int idx = dst + HC * src;
                        c[idx] = sycl::exp(c[idx] - mx);
                        sum += c[idx];
                    }
                    const float inv_sum = 1.0f / sum;
                    for (int dst = 0; dst < HC; ++dst) c[dst + HC * src] = c[dst + HC * src] * inv_sum + hc_eps;
                }
                auto norm_cols = [&]() {
                    for (int dst = 0; dst < HC; ++dst) {
                        float sum = hc_eps;
                        for (int src = 0; src < HC; ++src) sum += c[dst + HC * src];
                        const float inv_sum = 1.0f / sum;
                        for (int src = 0; src < HC; ++src) c[dst + HC * src] *= inv_sum;
                    }
                };
                auto norm_rows = [&]() {
                    for (int src = 0; src < HC; ++src) {
                        float sum = hc_eps;
                        for (int dst = 0; dst < HC; ++dst) sum += c[dst + HC * src];
                        const float inv_sum = 1.0f / sum;
                        for (int dst = 0; dst < HC; ++dst) c[dst + HC * src] *= inv_sum;
                    }
                };
                norm_cols();
                for (int i = 1; i < iters; ++i) {
                    norm_rows();
                    norm_cols();
                }
                for (int i = 0; i < HC * HC; ++i) comb[t * HC * HC + i] = c[i];
            }
            sycl::group_barrier(it.get_group());
            const float p0 = pre_l[0], p1 = pre_l[1], p2 = pre_l[2], p3 = pre_l[3];
            for (int64_t n = lid; n < N; n += WG)   // ggml: x0 p0, then + x1 p1, + x2 p2, + x3 p3
                y[t * N + n] = ((xt[n] * p0 + xt[N + n] * p1) + xt[2 * N + n] * p2) + xt[3 * N + n] * p3;
        });
    });
    sync_if_needed(stream, event, "glm5_hc_pre");
}

void glm5_hc_init(const float* x, float* hs, int64_t n_embd, int64_t n_tokens, void* stream, int streams) {
    if (streams != 2 && streams != 4) throw core::DeviceError("glm5_hc_init: unsupported stream count");
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int64_t N = n_embd;
    sycl::event event;
    if ((N & 3) == 0) {
        const int64_t N4 = N >> 2;
        constexpr size_t WG = 256;
        const size_t gx = ((size_t) N4 + WG - 1) / WG * WG;
        event = queue_for(stream).parallel_for(
            sycl::nd_range<2>({(size_t) n_tokens, gx}, {1, WG}), [=](sycl::nd_item<2> it) {
                const int64_t t = (int64_t) it.get_group(0);
                const int64_t c = (int64_t) it.get_global_id(1);
                if (c >= N4) return;
                const sycl::float4 v = reinterpret_cast<const sycl::float4*>(x + t * N)[c];
                auto* dst = reinterpret_cast<sycl::float4*>(hs + t * streams * N);
                dst[c] = v;
                dst += N4;
                dst[c] = v;
                if (streams == 4) {
                    dst += N4;
                    dst[c] = v;
                    dst += N4;
                    dst[c] = v;
                }
            });
    } else {
        event = queue_for(stream).parallel_for(
            sycl::range<1>((size_t) (n_tokens * streams * N)), [=](sycl::id<1> id) {
                const int64_t i = (int64_t) id[0], t = i / (streams * N), n = i % N;
                hs[i] = x[t * N + n];
            });
    }
    sync_if_needed(stream, event, "glm5_hc_init");
}

void glm5_transpose_abd(const float* src, float* dst, int64_t a, int64_t b, int64_t d, void* stream) {
    if (a <= 0 || b <= 0 || d <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (a * b * d)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], ia = i / (b * d), ib = (i / d) % b, k = i % d;
        dst[(ib * a + ia) * d + k] = src[i];
    });
    sync_if_needed(stream, event, "glm5_transpose_abd");
}

void glm5_hc_post(const float* f, const float* residual, const float* post, const float* comb, float* out,
                  int64_t n_embd, int64_t n_tokens, void* stream, int streams) {
    if (streams != 2 && streams != 4) throw core::DeviceError("glm5_hc_post: unsupported stream count");
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int64_t N = n_embd;
    sycl::event event;
    if ((N & 3) == 0) {
        const int64_t N4 = N >> 2;
        constexpr size_t WG = 256;
        const size_t gx = ((size_t) N4 + WG - 1) / WG * WG;
        if (streams == 2) {
            event = queue_for(stream).parallel_for(
                sycl::nd_range<2>({(size_t) n_tokens, gx}, {1, WG}), [=](sycl::nd_item<2> it) {
                    const int64_t t = (int64_t) it.get_group(0);
                    const int64_t c = (int64_t) it.get_global_id(1);
                    if (c >= N4) return;
                    const auto* r0 = reinterpret_cast<const sycl::float4*>(residual + t * 2 * N);
                    const auto* r1 = r0 + N4;
                    const sycl::float4 a = r0[c], b = r1[c];
                    const sycl::float4 fv = reinterpret_cast<const sycl::float4*>(f + t * N)[c];
                    const float c00 = comb[t * 4], c01 = comb[t * 4 + 1];
                    const float c10 = comb[t * 4 + 2], c11 = comb[t * 4 + 3];
                    const float p0 = post[t * 2], p1 = post[t * 2 + 1];
                    auto* o0 = reinterpret_cast<sycl::float4*>(out + t * 2 * N);
                    auto* o1 = o0 + N4;
                    o0[c] = a * c00 + b * c01 + fv * p0;
                    o1[c] = a * c10 + b * c11 + fv * p1;
                });
        } else {
            event = queue_for(stream).parallel_for(
                sycl::nd_range<2>({(size_t) n_tokens, gx}, {1, WG}), [=](sycl::nd_item<2> it) {
                    const int64_t t = (int64_t) it.get_group(0);
                    const int64_t c = (int64_t) it.get_global_id(1);
                    if (c >= N4) return;
                    const auto* r0 = reinterpret_cast<const sycl::float4*>(residual + t * HC * N);
                    const auto* r1 = r0 + N4;
                    const auto* r2 = r1 + N4;
                    const auto* r3 = r2 + N4;
                    const sycl::float4 s0 = r0[c], s1 = r1[c], s2 = r2[c], s3 = r3[c];
                    const sycl::float4 fv = reinterpret_cast<const sycl::float4*>(f + t * N)[c];
                    const float* pt = post + t * HC;
                    const float* ct = comb + t * HC * HC;
                    auto* o0 = reinterpret_cast<sycl::float4*>(out + t * HC * N);
                    auto* o1 = o0 + N4;
                    auto* o2 = o1 + N4;
                    auto* o3 = o2 + N4;
                    o0[c] = fv * pt[0] + s0 * ct[0] + s1 * ct[4] + s2 * ct[8] + s3 * ct[12];
                    o1[c] = fv * pt[1] + s0 * ct[1] + s1 * ct[5] + s2 * ct[9] + s3 * ct[13];
                    o2[c] = fv * pt[2] + s0 * ct[2] + s1 * ct[6] + s2 * ct[10] + s3 * ct[14];
                    o3[c] = fv * pt[3] + s0 * ct[3] + s1 * ct[7] + s2 * ct[11] + s3 * ct[15];
                });
        }
    } else {
        event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * N)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], t = i / N, n = i % N;
            if (streams == 2) {
                const float* r0 = residual + t * 2 * N + n;
                const float* r1 = r0 + N;
                float* o0 = out + t * 2 * N + n;
                float* o1 = o0 + N;
                const float a = *r0, b = *r1;
                *o0 = a * comb[t * 4] + b * comb[t * 4 + 1] + f[i] * post[t * 2];
                *o1 = a * comb[t * 4 + 2] + b * comb[t * 4 + 3] + f[i] * post[t * 2 + 1];
                return;
            }
            const float fv = f[i];
            float r[HC];
            const float* rp = residual + t * HC * N + n;
            for (int s = 0; s < HC; ++s, rp += N) r[s] = *rp;
            float* op = out + t * HC * N + n;
            for (int d = 0; d < HC; ++d, op += N) {
                float v = fv * post[t * HC + d];
                for (int s = 0; s < HC; ++s) v += r[s] * comb[(t * HC + s) * HC + d];
                *op = v;
            }
        });
    }
    sync_if_needed(stream, event, "glm5_hc_post");
}

void glm5_hc_mean(const float* x, float* y, int64_t n_embd, int64_t n_tokens, void* stream, int streams) {
    if (streams != 2 && streams != 4) throw core::DeviceError("glm5_hc_mean: unsupported stream count");
    if (n_tokens <= 0 || n_embd <= 0) return;
    const int64_t N = n_embd;
    sycl::event event;
    if ((N & 3) == 0) {
        const int64_t N4 = N >> 2;
        constexpr size_t WG = 256;
        const size_t gx = ((size_t) N4 + WG - 1) / WG * WG;
        event = queue_for(stream).parallel_for(
            sycl::nd_range<2>({(size_t) n_tokens, gx}, {1, WG}), [=](sycl::nd_item<2> it) {
                const int64_t t = (int64_t) it.get_group(0);
                const int64_t c = (int64_t) it.get_global_id(1);
                if (c >= N4) return;
                const auto* x0 = reinterpret_cast<const sycl::float4*>(x + t * streams * N);
                const auto* x1 = x0 + N4;
                auto* dst = reinterpret_cast<sycl::float4*>(y + t * N);
                if (streams == 2) { dst[c] = (x0[c] + x1[c]) * 0.5f; return; }
                const auto* x2 = x1 + N4;
                const auto* x3 = x2 + N4;
                dst[c] = (((x0[c] + x1[c]) + x2[c]) + x3[c]) * (1.0f / HC);
            });
    } else {
        event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * N)), [=](sycl::id<1> id) {
            const int64_t i = (int64_t) id[0], t = i / N, n = i % N;
            // each stream's pointer one step of N from the last: written as xt[N], xt[2 * N], xt[3 * N], IGC 2.27 to 2.30
            // read xt[N], xt[8 * N], xt[9 * N] on Xe2 GPUs, a fault past the buffer (AGENTS.md, "Intel Graphics Compiler";
            // the runtime turns the pass off, this form compiles right either way)
            const float* x0 = x + t * streams * N + n;
            const float* x1 = x0 + N;
            if (streams == 2) { y[i] = (*x0 + *x1) * 0.5f; return; }
            const float* x2 = x1 + N;
            const float* x3 = x2 + N;
            y[i] = (((*x0 + *x1) + *x2) + *x3) * (1.0f / HC);
        });
    }
    sync_if_needed(stream, event, "glm5_hc_mean");
}

namespace {

template <bool Post, bool HasQ8>
sycl::event launch_hc2_fused(sycl::queue& q, const float* f, float* hs, const float* fn, const float* bias,
                             float rms_eps, int iters, float pre_scale, const float* norm_w, float norm_eps,
                             float* post, float* comb, float* hn, uint16_t* x16, void* xq, int64_t N,
                             int64_t n_tokens) {
    constexpr int WG = 256;
    constexpr int MAX_K = 16;   // up to N = 4096 cached in registers (32 floats/thread)
    constexpr int MAX_SG = 32;  // WG / min_sg_size(8)
    const bool cached = N <= (int64_t) WG * MAX_K;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(static_cast<size_t>(MAX_SG) * 9u), h);
        sycl::local_accessor<float, 1> s_pre(sycl::range<1>(2), h);
        auto body = [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_linear_id();
            const int sglane = (int) sg.get_local_linear_id();
            const int n_sg = (int) sg.get_group_range()[0];
            float* hs0 = hs + t * 2 * N;
            float* hs1 = hs0 + N;
            const float* ft = Post ? (f + t * N) : nullptr;
            const float p0 = Post ? post[t * 2] : 0.0f;
            const float p1 = Post ? post[t * 2 + 1] : 0.0f;
            const float c00 = Post ? comb[t * 4] : 0.0f;
            const float c01 = Post ? comb[t * 4 + 1] : 0.0f;
            const float c10 = Post ? comb[t * 4 + 2] : 0.0f;
            const float c11 = Post ? comb[t * 4 + 3] : 0.0f;

            float r0[MAX_K], r1[MAX_K];
            float ss = 0.0f;
            float dot[8] = {};
            if (cached) {
                int k = 0;
                for (int64_t col = lid; col < N; col += WG, ++k) {
                    float v0 = hs0[col];
                    float v1 = hs1[col];
                    if constexpr (Post) {
                        const float fv = ft[col];
                        const float n0 = v0 * c00 + v1 * c01 + fv * p0;
                        const float n1 = v0 * c10 + v1 * c11 + fv * p1;
                        hs0[col] = n0;
                        hs1[col] = n1;
                        v0 = n0;
                        v1 = n1;
                    }
                    r0[k] = v0;
                    r1[k] = v1;
                    ss = sycl::fma(v0, v0, sycl::fma(v1, v1, ss));
                    const float* f0 = fn + col;
                    const float* f1 = f0 + N;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        dot[m] = sycl::fma(v0, *f0, sycl::fma(v1, *f1, dot[m]));
                        f0 += 2 * N;
                        f1 += 2 * N;
                    }
                }
            } else {
                for (int64_t col = lid; col < N; col += WG) {
                    float v0 = hs0[col];
                    float v1 = hs1[col];
                    if constexpr (Post) {
                        const float fv = ft[col];
                        const float n0 = v0 * c00 + v1 * c01 + fv * p0;
                        const float n1 = v0 * c10 + v1 * c11 + fv * p1;
                        hs0[col] = n0;
                        hs1[col] = n1;
                        v0 = n0;
                        v1 = n1;
                    }
                    ss = sycl::fma(v0, v0, sycl::fma(v1, v1, ss));
                    const float* f0 = fn + col;
                    const float* f1 = f0 + N;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        dot[m] = sycl::fma(v0, *f0, sycl::fma(v1, *f1, dot[m]));
                        f0 += 2 * N;
                        f1 += 2 * N;
                    }
                }
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
#pragma unroll
            for (int m = 0; m < 8; ++m) dot[m] = sycl::reduce_over_group(sg, dot[m], sycl::plus<float>());
            if (sglane == 0) {
                s_red[sgid * 9 + 0] = ss;
#pragma unroll
                for (int m = 0; m < 8; ++m) s_red[sgid * 9 + 1 + m] = dot[m];
            }
            sycl::group_barrier(grp);
            if (lid == 0) {
                float ss_tot = 0.0f;
                float m_tot[8] = {};
                for (int g = 0; g < n_sg; ++g) {
                    ss_tot += s_red[g * 9 + 0];
#pragma unroll
                    for (int m = 0; m < 8; ++m) m_tot[m] += s_red[g * 9 + 1 + m];
                }
                const float inv = sycl::rsqrt(ss_tot / (float) (2 * N) + rms_eps);
                float mv[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) mv[m] = m_tot[m] * inv + bias[m];
                s_pre[0] = pre_scale * sigmoid(mv[0]);
                s_pre[1] = pre_scale * sigmoid(mv[1]);
                post[t * 2 + 0] = 2.0f * sigmoid(mv[2]);
                post[t * 2 + 1] = 2.0f * sigmoid(mv[3]);
                auto normalize = [](float& a, float& b) {
                    const float delta = a - b;
                    const float z = sycl::log1p(sycl::exp(-sycl::fabs(delta)));
                    a = sycl::fmin(delta, 0.0f) - z;
                    b = sycl::fmin(-delta, 0.0f) - z;
                };
                for (int i = 0; i < iters; ++i) {
                    normalize(mv[4], mv[5]);
                    normalize(mv[6], mv[7]);
                    normalize(mv[4], mv[6]);
                    normalize(mv[5], mv[7]);
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) comb[t * 4 + m] = sycl::exp(mv[4 + m]);
            }
            sycl::group_barrier(grp);
            const float pr0 = s_pre[0], pr1 = s_pre[1];
            float ysq = 0.0f;
            if (cached) {
                int k = 0;
                for (int64_t col = lid; col < N; col += WG, ++k) {
                    const float yv = r0[k] * pr0 + r1[k] * pr1;
                    r0[k] = yv;
                    ysq = sycl::fma(yv, yv, ysq);
                }
            } else {
                for (int64_t col = lid; col < N; col += WG) {
                    const float yv = hs0[col] * pr0 + hs1[col] * pr1;
                    ysq = sycl::fma(yv, yv, ysq);
                }
            }
            ysq = sycl::reduce_over_group(grp, ysq, sycl::plus<float>());
            const float ynorm = sycl::rsqrt(ysq / (float) N + norm_eps);
            float* hn_t = hn ? (hn + t * N) : nullptr;
            uint16_t* x16_t = x16 ? (x16 + t * N) : nullptr;
            auto* q8_t = HasQ8 ? (static_cast<uint8_t*>(xq) + (size_t) t * (size_t) (N / 32) * 36u) : nullptr;
            if (cached) {
                int k = 0;
                for (int64_t col = lid; col < N; col += WG, ++k) {
                    const float v = r0[k] * ynorm * norm_w[col];
                    if (hn_t != nullptr) hn_t[col] = v;
                    if (x16_t != nullptr) x16_t[col] = f16_gpu::f16_from_f32(v);
                    if constexpr (HasQ8) q8act::q8_1_block(sg, v, q8_t + (size_t) (col / 32) * 36u, (int) (col & 31));
                }
            } else {
                for (int64_t col = lid; col < N; col += WG) {
                    const float v = (hs0[col] * pr0 + hs1[col] * pr1) * ynorm * norm_w[col];
                    if (hn_t != nullptr) hn_t[col] = v;
                    if (x16_t != nullptr) x16_t[col] = f16_gpu::f16_from_f32(v);
                    if constexpr (HasQ8) q8act::q8_1_block(sg, v, q8_t + (size_t) (col / 32) * 36u, (int) (col & 31));
                }
            }
        };
        if constexpr (HasQ8) {
            h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(32)]] {
                               body(it);
                           });
        } else {
            h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG)]] { body(it); });
        }
    });
}

template <bool HasQ8>
sycl::event launch_hc4_fused(sycl::queue& q, const float* hs, const float* fn, const float* scale, const float* base,
                             float rms_eps, float hc_eps, int iters, const float* norm_w, float norm_eps, float* post,
                             float* comb, float* y_out, float* hn, void* xq, int64_t N, int64_t n_tokens, HcRms rms) {
    constexpr int WG = 256;
    constexpr int MAX_K = 16;
    constexpr int MAX_SG = 32;
    const bool cached = N <= (int64_t) WG * MAX_K;
    const bool outside = rms == HcRms::eps_outside_sqrt;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(static_cast<size_t>(MAX_SG) * (MIX + 1)), h);
        sycl::local_accessor<float, 1> s_pre(sycl::range<1>(HC), h);
        auto body = [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_linear_id();
            const int sglane = (int) sg.get_local_linear_id();
            const int n_sg = (int) sg.get_group_range()[0];
            const float* hs0 = hs + t * HC * N;
            const float* hs1 = hs0 + N;
            const float* hs2 = hs1 + N;
            const float* hs3 = hs2 + N;
            float ss = 0.0f;
            float dot[MIX] = {};
            for (int64_t col = lid; col < N; col += WG) {
                const float v0 = hs0[col], v1 = hs1[col], v2 = hs2[col], v3 = hs3[col];
                ss = sycl::fma(v0, v0, sycl::fma(v1, v1, sycl::fma(v2, v2, sycl::fma(v3, v3, ss))));
                const float* f0 = fn + col;
                const float* f1 = f0 + N;
                const float* f2 = f1 + N;
                const float* f3 = f2 + N;
                for (int m = 0; m < MIX; ++m) {
                    dot[m] = sycl::fma(v0, *f0, sycl::fma(v1, *f1, sycl::fma(v2, *f2, sycl::fma(v3, *f3, dot[m]))));
                    f0 += HC * N;
                    f1 += HC * N;
                    f2 += HC * N;
                    f3 += HC * N;
                }
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            for (int m = 0; m < MIX; ++m) dot[m] = sycl::reduce_over_group(sg, dot[m], sycl::plus<float>());
            if (sglane == 0) {
                s_red[sgid * (MIX + 1) + 0] = ss;
                for (int m = 0; m < MIX; ++m) s_red[sgid * (MIX + 1) + 1 + m] = dot[m];
            }
            sycl::group_barrier(grp);
            if (lid == 0) {
                float ss_tot = 0.0f;
                float mv[MIX] = {};
                for (int g = 0; g < n_sg; ++g) {
                    ss_tot += s_red[g * (MIX + 1) + 0];
                    for (int m = 0; m < MIX; ++m) mv[m] += s_red[g * (MIX + 1) + 1 + m];
                }
                const float inv = outside ? 1.0f / (sycl::sqrt(ss_tot / (float) (HC * N)) + rms_eps)
                                          : 1.0f / sycl::sqrt(ss_tot / (float) (HC * N) + rms_eps);
                for (int m = 0; m < MIX; ++m) mv[m] *= inv;
                for (int s = 0; s < HC; ++s) {
                    s_pre[s] = sigmoid(mv[s] * scale[0] + base[s]) + hc_eps;
                    post[t * HC + s] = 2.0f * sigmoid(mv[HC + s] * scale[1] + base[HC + s]);
                }
                float c[HC * HC];
                for (int src = 0; src < HC; ++src) {
                    float mx = -INFINITY;
                    for (int dst = 0; dst < HC; ++dst) {
                        const int idx = dst + HC * src;
                        c[idx] = mv[2 * HC + idx] * scale[2] + base[2 * HC + idx];
                        mx = sycl::fmax(mx, c[idx]);
                    }
                    float sum = 0.0f;
                    for (int dst = 0; dst < HC; ++dst) {
                        const int idx = dst + HC * src;
                        c[idx] = sycl::exp(c[idx] - mx);
                        sum += c[idx];
                    }
                    const float inv_sum = 1.0f / sum;
                    for (int dst = 0; dst < HC; ++dst) c[dst + HC * src] = c[dst + HC * src] * inv_sum + hc_eps;
                }
                auto norm_cols = [&]() {
                    for (int dst = 0; dst < HC; ++dst) {
                        float sum = hc_eps;
                        for (int src = 0; src < HC; ++src) sum += c[dst + HC * src];
                        const float inv_sum = 1.0f / sum;
                        for (int src = 0; src < HC; ++src) c[dst + HC * src] *= inv_sum;
                    }
                };
                auto norm_rows = [&]() {
                    for (int src = 0; src < HC; ++src) {
                        float sum = hc_eps;
                        for (int dst = 0; dst < HC; ++dst) sum += c[dst + HC * src];
                        const float inv_sum = 1.0f / sum;
                        for (int dst = 0; dst < HC; ++dst) c[dst + HC * src] *= inv_sum;
                    }
                };
                norm_cols();
                for (int i = 1; i < iters; ++i) {
                    norm_rows();
                    norm_cols();
                }
                for (int i = 0; i < HC * HC; ++i) comb[t * HC * HC + i] = c[i];
            }
            sycl::group_barrier(grp);
            const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
            float ybuf[MAX_K];
            float ysq = 0.0f;
            float* yt = y_out ? (y_out + t * N) : nullptr;
            if (cached) {
                int k = 0;
                for (int64_t col = lid; col < N; col += WG, ++k) {
                    const float yv = ((hs0[col] * p0 + hs1[col] * p1) + hs2[col] * p2) + hs3[col] * p3;
                    ybuf[k] = yv;
                    if (yt != nullptr) yt[col] = yv;
                    ysq = sycl::fma(yv, yv, ysq);
                }
            } else {
                for (int64_t col = lid; col < N; col += WG) {
                    const float yv = ((hs0[col] * p0 + hs1[col] * p1) + hs2[col] * p2) + hs3[col] * p3;
                    if (yt != nullptr) yt[col] = yv;
                    ysq = sycl::fma(yv, yv, ysq);
                }
            }
            ysq = sycl::reduce_over_group(grp, ysq, sycl::plus<float>());
            const float ynorm = sycl::rsqrt(ysq / (float) N + norm_eps);
            float* hn_t = hn ? (hn + t * N) : nullptr;
            auto* q8_t = HasQ8 ? (static_cast<uint8_t*>(xq) + (size_t) t * (size_t) (N / 32) * 36u) : nullptr;
            if (cached) {
                int k = 0;
                for (int64_t col = lid; col < N; col += WG, ++k) {
                    const float v = ybuf[k] * ynorm * norm_w[col];
                    if (hn_t != nullptr) hn_t[col] = v;
                    if constexpr (HasQ8) q8act::q8_1_block(sg, v, q8_t + (size_t) (col / 32) * 36u, (int) (col & 31));
                }
            } else {
                for (int64_t col = lid; col < N; col += WG) {
                    const float yv = ((hs0[col] * p0 + hs1[col] * p1) + hs2[col] * p2) + hs3[col] * p3;
                    const float v = yv * ynorm * norm_w[col];
                    if (hn_t != nullptr) hn_t[col] = v;
                    if constexpr (HasQ8) q8act::q8_1_block(sg, v, q8_t + (size_t) (col / 32) * 36u, (int) (col & 31));
                }
            }
        };
        if constexpr (HasQ8) {
            h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(32)]] {
                               body(it);
                           });
        } else {
            h.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG)]] { body(it); });
        }
    });
}

inline float dot4(const sycl::float4& a, const sycl::float4& b) {
    return sycl::fma(a.x(), b.x(), sycl::fma(a.y(), b.y(), sycl::fma(a.z(), b.z(), a.w() * b.w())));
}

// Multi-token float4-vectorized 2-stream mHC fusion for prefill: BT=4 tokens share each `fn` load (4x less L2
// traffic on the 256 KiB routing weights) and run their Sinkhorn solves in parallel across 4 work-items.
template <bool Post>
sycl::event launch_hc2_fused_vec(sycl::queue& q, const float* f, float* hs, const float* fn, const float* bias,
                                 float rms_eps, int iters, float pre_scale, const float* norm_w, float norm_eps,
                                 float* post, float* comb, float* hn, uint16_t* x16, int64_t N, int64_t n_tokens) {
    constexpr int WG = 256;
    constexpr int BT = 4;
    constexpr int MAX_SG = 32;
    const int64_t N4 = N >> 2;
    const size_t groups = (size_t) ((n_tokens + BT - 1) / BT);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(static_cast<size_t>(MAX_SG) * BT * 9u), h);
        sycl::local_accessor<float, 1> s_pre(sycl::range<1>(static_cast<size_t>(BT) * 2u), h);
        sycl::local_accessor<float, 1> s_ynorm(sycl::range<1>(BT), h);
        h.parallel_for(sycl::nd_range<1>(groups * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int64_t t0 = (int64_t) it.get_group(0) * BT;
            const int bt = (int) (n_tokens - t0 < BT ? n_tokens - t0 : BT);
            const int lid = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_linear_id();
            const int sglane = (int) sg.get_local_linear_id();
            const int n_sg = (int) sg.get_group_range()[0];

            float p0[BT], p1[BT], c00[BT], c01[BT], c10[BT], c11[BT];
            if constexpr (Post) {
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    const int64_t t = t0 + (b < bt ? b : 0);
                    p0[b] = post[t * 2];
                    p1[b] = post[t * 2 + 1];
                    c00[b] = comb[t * 4];
                    c01[b] = comb[t * 4 + 1];
                    c10[b] = comb[t * 4 + 2];
                    c11[b] = comb[t * 4 + 3];
                }
            }

            float ss[BT] = {};
            float dot[BT][8] = {};
            const auto* fn4 = reinterpret_cast<const sycl::float4*>(fn);
            for (int64_t c = lid; c < N4; c += WG) {
                sycl::float4 v0[BT], v1[BT];
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    if (b < bt) {
                        const int64_t t = t0 + b;
                        auto* hs0 = reinterpret_cast<sycl::float4*>(hs + t * 2 * N);
                        auto* hs1 = hs0 + N4;
                        sycl::float4 a = hs0[c];
                        sycl::float4 d = hs1[c];
                        if constexpr (Post) {
                            const sycl::float4 fv = reinterpret_cast<const sycl::float4*>(f + t * N)[c];
                            const sycl::float4 n0 = a * c00[b] + d * c01[b] + fv * p0[b];
                            const sycl::float4 n1 = a * c10[b] + d * c11[b] + fv * p1[b];
                            hs0[c] = n0;
                            hs1[c] = n1;
                            a = n0;
                            d = n1;
                        }
                        v0[b] = a;
                        v1[b] = d;
                        ss[b] += dot4(a, a) + dot4(d, d);
                    } else {
                        v0[b] = sycl::float4(0.0f);
                        v1[b] = sycl::float4(0.0f);
                    }
                }
                const sycl::float4* f0 = fn4 + c;
                const sycl::float4* f1 = f0 + N4;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const sycl::float4 w0 = *f0;
                    const sycl::float4 w1 = *f1;
                    f0 += 2 * N4;
                    f1 += 2 * N4;
#pragma unroll
                    for (int b = 0; b < BT; ++b) {
                        if (b < bt) dot[b][m] += dot4(v0[b], w0) + dot4(v1[b], w1);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < BT; ++b) {
                ss[b] = sycl::reduce_over_group(sg, ss[b], sycl::plus<float>());
#pragma unroll
                for (int m = 0; m < 8; ++m) dot[b][m] = sycl::reduce_over_group(sg, dot[b][m], sycl::plus<float>());
            }
            if (sglane == 0) {
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    const int base = (sgid * BT + b) * 9;
                    s_red[base + 0] = ss[b];
#pragma unroll
                    for (int m = 0; m < 8; ++m) s_red[base + 1 + m] = dot[b][m];
                }
            }
            sycl::group_barrier(grp);
            if (lid < bt) {
                const int b = lid;
                const int64_t t = t0 + b;
                float ss_tot = 0.0f;
                float m_tot[8] = {};
                for (int g = 0; g < n_sg; ++g) {
                    const int base = (g * BT + b) * 9;
                    ss_tot += s_red[base + 0];
#pragma unroll
                    for (int m = 0; m < 8; ++m) m_tot[m] += s_red[base + 1 + m];
                }
                const float inv = sycl::rsqrt(ss_tot / (float) (2 * N) + rms_eps);
                float mv[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) mv[m] = m_tot[m] * inv + bias[m];
                s_pre[b * 2 + 0] = pre_scale * sigmoid(mv[0]);
                s_pre[b * 2 + 1] = pre_scale * sigmoid(mv[1]);
                post[t * 2 + 0] = 2.0f * sigmoid(mv[2]);
                post[t * 2 + 1] = 2.0f * sigmoid(mv[3]);
                auto normalize = [](float& a, float& d) {
                    const float delta = a - d;
                    const float z = sycl::log1p(sycl::exp(-sycl::fabs(delta)));
                    a = sycl::fmin(delta, 0.0f) - z;
                    d = sycl::fmin(-delta, 0.0f) - z;
                };
                for (int i = 0; i < iters; ++i) {
                    normalize(mv[4], mv[5]);
                    normalize(mv[6], mv[7]);
                    normalize(mv[4], mv[6]);
                    normalize(mv[5], mv[7]);
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) comb[t * 4 + m] = sycl::exp(mv[4 + m]);
            }
            sycl::group_barrier(grp);
            float pr0[BT], pr1[BT];
#pragma unroll
            for (int b = 0; b < BT; ++b) {
                pr0[b] = s_pre[b * 2 + 0];
                pr1[b] = s_pre[b * 2 + 1];
            }
            float ysq[BT] = {};
            for (int64_t c = lid; c < N4; c += WG) {
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    if (b < bt) {
                        const int64_t t = t0 + b;
                        const auto* hs0 = reinterpret_cast<const sycl::float4*>(hs + t * 2 * N);
                        const auto* hs1 = hs0 + N4;
                        const sycl::float4 yv = hs0[c] * pr0[b] + hs1[c] * pr1[b];
                        ysq[b] += dot4(yv, yv);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < BT; ++b) ysq[b] = sycl::reduce_over_group(sg, ysq[b], sycl::plus<float>());
            if (sglane == 0) {
#pragma unroll
                for (int b = 0; b < BT; ++b) s_red[sgid * BT + b] = ysq[b];
            }
            sycl::group_barrier(grp);
            if (lid < bt) {
                float y_tot = 0.0f;
                for (int g = 0; g < n_sg; ++g) y_tot += s_red[g * BT + lid];
                s_ynorm[lid] = sycl::rsqrt(y_tot / (float) N + norm_eps);
            }
            sycl::group_barrier(grp);
            float yn[BT];
#pragma unroll
            for (int b = 0; b < BT; ++b) yn[b] = s_ynorm[b];
            const auto* nw4 = reinterpret_cast<const sycl::float4*>(norm_w);
            for (int64_t c = lid; c < N4; c += WG) {
                const sycl::float4 wv = nw4[c];
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    if (b < bt) {
                        const int64_t t = t0 + b;
                        const auto* hs0 = reinterpret_cast<const sycl::float4*>(hs + t * 2 * N);
                        const auto* hs1 = hs0 + N4;
                        const sycl::float4 v = (hs0[c] * pr0[b] + hs1[c] * pr1[b]) * yn[b] * wv;
                        if (hn != nullptr) reinterpret_cast<sycl::float4*>(hn + t * N)[c] = v;
                        if (x16 != nullptr) {
                            reinterpret_cast<sycl::ushort4*>(x16 + t * N)[c] = sycl::ushort4{
                                f16_gpu::f16_from_f32(v.x()), f16_gpu::f16_from_f32(v.y()),
                                f16_gpu::f16_from_f32(v.z()), f16_gpu::f16_from_f32(v.w())};
                        }
                    }
                }
            }
        });
    });
}

// Multi-token float4-vectorized 4-stream mHC fusion for prefill (GLM-5.3-Flash, GigaChat 4, ERNIE 5.5):
// BT=2 tokens share each 1.5 MiB `fn` load (2x less L2 traffic) with float4 vectorized loads.
sycl::event launch_hc4_fused_vec(sycl::queue& q, const float* hs, const float* fn, const float* scale,
                                 const float* base, float rms_eps, float hc_eps, int iters, const float* norm_w,
                                 float norm_eps, float* post, float* comb, float* y_out, float* hn, int64_t N,
                                 int64_t n_tokens, HcRms rms) {
    constexpr int WG = 256;
    constexpr int BT = 2;
    constexpr int MAX_SG = 32;
    const int64_t N4 = N >> 2;
    const bool outside = rms == HcRms::eps_outside_sqrt;
    const size_t groups = (size_t) ((n_tokens + BT - 1) / BT);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(static_cast<size_t>(MAX_SG) * BT * (MIX + 1)), h);
        sycl::local_accessor<float, 1> s_pre(sycl::range<1>(static_cast<size_t>(BT) * HC), h);
        sycl::local_accessor<float, 1> s_ynorm(sycl::range<1>(BT), h);
        h.parallel_for(sycl::nd_range<1>(groups * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int64_t t0 = (int64_t) it.get_group(0) * BT;
            const int bt = (int) (n_tokens - t0 < BT ? n_tokens - t0 : BT);
            const int lid = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_linear_id();
            const int sglane = (int) sg.get_local_linear_id();
            const int n_sg = (int) sg.get_group_range()[0];
            float ss[BT] = {};
            float dot[BT][MIX] = {};
            const auto* fn4 = reinterpret_cast<const sycl::float4*>(fn);
            for (int64_t c = lid; c < N4; c += WG) {
                sycl::float4 v0[BT], v1[BT], v2[BT], v3[BT];
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    if (b < bt) {
                        const int64_t t = t0 + b;
                        const auto* hs0 = reinterpret_cast<const sycl::float4*>(hs + t * HC * N);
                        const auto* hs1 = hs0 + N4;
                        const auto* hs2 = hs1 + N4;
                        const auto* hs3 = hs2 + N4;
                        v0[b] = hs0[c];
                        v1[b] = hs1[c];
                        v2[b] = hs2[c];
                        v3[b] = hs3[c];
                        ss[b] += dot4(v0[b], v0[b]) + dot4(v1[b], v1[b]) + dot4(v2[b], v2[b]) + dot4(v3[b], v3[b]);
                    } else {
                        v0[b] = v1[b] = v2[b] = v3[b] = sycl::float4(0.0f);
                    }
                }
                const sycl::float4* f0 = fn4 + c;
                const sycl::float4* f1 = f0 + N4;
                const sycl::float4* f2 = f1 + N4;
                const sycl::float4* f3 = f2 + N4;
                for (int m = 0; m < MIX; ++m) {
                    const sycl::float4 w0 = *f0, w1 = *f1, w2 = *f2, w3 = *f3;
                    f0 += HC * N4;
                    f1 += HC * N4;
                    f2 += HC * N4;
                    f3 += HC * N4;
#pragma unroll
                    for (int b = 0; b < BT; ++b) {
                        if (b < bt)
                            dot[b][m] += dot4(v0[b], w0) + dot4(v1[b], w1) + dot4(v2[b], w2) + dot4(v3[b], w3);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < BT; ++b) {
                ss[b] = sycl::reduce_over_group(sg, ss[b], sycl::plus<float>());
                for (int m = 0; m < MIX; ++m) dot[b][m] = sycl::reduce_over_group(sg, dot[b][m], sycl::plus<float>());
            }
            if (sglane == 0) {
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    const int off = (sgid * BT + b) * (MIX + 1);
                    s_red[off + 0] = ss[b];
                    for (int m = 0; m < MIX; ++m) s_red[off + 1 + m] = dot[b][m];
                }
            }
            sycl::group_barrier(grp);
            if (lid < bt) {
                const int b = lid;
                const int64_t t = t0 + b;
                float ss_tot = 0.0f;
                float mv[MIX] = {};
                for (int g = 0; g < n_sg; ++g) {
                    const int off = (g * BT + b) * (MIX + 1);
                    ss_tot += s_red[off + 0];
                    for (int m = 0; m < MIX; ++m) mv[m] += s_red[off + 1 + m];
                }
                const float inv = outside ? 1.0f / (sycl::sqrt(ss_tot / (float) (HC * N)) + rms_eps)
                                          : 1.0f / sycl::sqrt(ss_tot / (float) (HC * N) + rms_eps);
                for (int m = 0; m < MIX; ++m) mv[m] *= inv;
                for (int s = 0; s < HC; ++s) {
                    s_pre[b * HC + s] = sigmoid(mv[s] * scale[0] + base[s]) + hc_eps;
                    post[t * HC + s] = 2.0f * sigmoid(mv[HC + s] * scale[1] + base[HC + s]);
                }
                float cmat[HC * HC];
                for (int src = 0; src < HC; ++src) {
                    float mx = -INFINITY;
                    for (int dst = 0; dst < HC; ++dst) {
                        const int idx = dst + HC * src;
                        cmat[idx] = mv[2 * HC + idx] * scale[2] + base[2 * HC + idx];
                        mx = sycl::fmax(mx, cmat[idx]);
                    }
                    float sum = 0.0f;
                    for (int dst = 0; dst < HC; ++dst) {
                        const int idx = dst + HC * src;
                        cmat[idx] = sycl::exp(cmat[idx] - mx);
                        sum += cmat[idx];
                    }
                    const float inv_sum = 1.0f / sum;
                    for (int dst = 0; dst < HC; ++dst) cmat[dst + HC * src] = cmat[dst + HC * src] * inv_sum + hc_eps;
                }
                auto norm_cols = [&]() {
                    for (int dst = 0; dst < HC; ++dst) {
                        float sum = hc_eps;
                        for (int src = 0; src < HC; ++src) sum += cmat[dst + HC * src];
                        const float inv_sum = 1.0f / sum;
                        for (int src = 0; src < HC; ++src) cmat[dst + HC * src] *= inv_sum;
                    }
                };
                auto norm_rows = [&]() {
                    for (int src = 0; src < HC; ++src) {
                        float sum = hc_eps;
                        for (int dst = 0; dst < HC; ++dst) sum += cmat[dst + HC * src];
                        const float inv_sum = 1.0f / sum;
                        for (int dst = 0; dst < HC; ++dst) cmat[dst + HC * src] *= inv_sum;
                    }
                };
                norm_cols();
                for (int i = 1; i < iters; ++i) {
                    norm_rows();
                    norm_cols();
                }
                for (int i = 0; i < HC * HC; ++i) comb[t * HC * HC + i] = cmat[i];
            }
            sycl::group_barrier(grp);
            float p[BT][HC];
#pragma unroll
            for (int b = 0; b < BT; ++b)
                for (int s = 0; s < HC; ++s) p[b][s] = s_pre[b * HC + s];
            float ysq[BT] = {};
            for (int64_t c = lid; c < N4; c += WG) {
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    if (b < bt) {
                        const int64_t t = t0 + b;
                        const auto* hs0 = reinterpret_cast<const sycl::float4*>(hs + t * HC * N);
                        const auto* hs1 = hs0 + N4;
                        const auto* hs2 = hs1 + N4;
                        const auto* hs3 = hs2 + N4;
                        const sycl::float4 yv =
                            ((hs0[c] * p[b][0] + hs1[c] * p[b][1]) + hs2[c] * p[b][2]) + hs3[c] * p[b][3];
                        if (y_out != nullptr) reinterpret_cast<sycl::float4*>(y_out + t * N)[c] = yv;
                        ysq[b] += dot4(yv, yv);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < BT; ++b) ysq[b] = sycl::reduce_over_group(sg, ysq[b], sycl::plus<float>());
            if (sglane == 0) {
#pragma unroll
                for (int b = 0; b < BT; ++b) s_red[sgid * BT + b] = ysq[b];
            }
            sycl::group_barrier(grp);
            if (lid < bt) {
                float y_tot = 0.0f;
                for (int g = 0; g < n_sg; ++g) y_tot += s_red[g * BT + lid];
                s_ynorm[lid] = sycl::rsqrt(y_tot / (float) N + norm_eps);
            }
            sycl::group_barrier(grp);
            float yn[BT];
#pragma unroll
            for (int b = 0; b < BT; ++b) yn[b] = s_ynorm[b];
            const auto* nw4 = reinterpret_cast<const sycl::float4*>(norm_w);
            for (int64_t c = lid; c < N4; c += WG) {
                const sycl::float4 wv = nw4[c];
#pragma unroll
                for (int b = 0; b < BT; ++b) {
                    if (b < bt && hn != nullptr) {
                        const int64_t t = t0 + b;
                        const auto* hs0 = reinterpret_cast<const sycl::float4*>(hs + t * HC * N);
                        const auto* hs1 = hs0 + N4;
                        const auto* hs2 = hs1 + N4;
                        const auto* hs3 = hs2 + N4;
                        const sycl::float4 yv =
                            ((hs0[c] * p[b][0] + hs1[c] * p[b][1]) + hs2[c] * p[b][2]) + hs3[c] * p[b][3];
                        reinterpret_cast<sycl::float4*>(hn + t * N)[c] = yv * yn[b] * wv;
                    }
                }
            }
        });
    });
}

}  // namespace

void glm5_hc2_route_pre_norm(const float* hs, const float* fn, const float* bias, float rms_eps, int iters,
                             float pre_scale, const float* norm_w, float norm_eps, float* post, float* comb,
                             float* hn, uint16_t* x16, void* xq, int64_t n_embd, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || iters < 1 || (xq != nullptr && (n_embd & 31) != 0))
        throw core::DeviceError("glm5_hc2_route_pre_norm: invalid geometry");
    auto& q = queue_for(stream);
    const auto e =
        xq != nullptr
            ? launch_hc2_fused<false, true>(q, nullptr, const_cast<float*>(hs), fn, bias, rms_eps, iters, pre_scale,
                                            norm_w, norm_eps, post, comb, hn, x16, xq, n_embd, n_tokens)
            : ((n_embd & 3) == 0 && n_tokens >= 4)
                  ? launch_hc2_fused_vec<false>(q, nullptr, const_cast<float*>(hs), fn, bias, rms_eps, iters, pre_scale,
                                                norm_w, norm_eps, post, comb, hn, x16, n_embd, n_tokens)
                  : launch_hc2_fused<false, false>(q, nullptr, const_cast<float*>(hs), fn, bias, rms_eps, iters,
                                                   pre_scale, norm_w, norm_eps, post, comb, hn, x16, nullptr, n_embd,
                                                   n_tokens);
    sync_if_needed(stream, e, "glm5_hc2_route_pre_norm");
}

void glm5_hc2_post_route_pre_norm(const float* f, float* hs, float* post, float* comb, const float* fn,
                                  const float* bias, float rms_eps, int iters, float pre_scale, const float* norm_w,
                                  float norm_eps, float* hn, uint16_t* x16, void* xq, int64_t n_embd, int64_t n_tokens,
                                  void* stream) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || iters < 1 || (xq != nullptr && (n_embd & 31) != 0))
        throw core::DeviceError("glm5_hc2_post_route_pre_norm: invalid geometry");
    auto& q = queue_for(stream);
    const auto e =
        xq != nullptr
            ? launch_hc2_fused<true, true>(q, f, hs, fn, bias, rms_eps, iters, pre_scale, norm_w, norm_eps, post, comb,
                                           hn, x16, xq, n_embd, n_tokens)
            : ((n_embd & 3) == 0 && n_tokens >= 4)
                  ? launch_hc2_fused_vec<true>(q, f, hs, fn, bias, rms_eps, iters, pre_scale, norm_w, norm_eps, post,
                                               comb, hn, x16, n_embd, n_tokens)
                  : launch_hc2_fused<true, false>(q, f, hs, fn, bias, rms_eps, iters, pre_scale, norm_w, norm_eps, post,
                                                  comb, hn, x16, nullptr, n_embd, n_tokens);
    sync_if_needed(stream, e, "glm5_hc2_post_route_pre_norm");
}

void glm5_hc4_route_pre_norm(const float* hs, const float* fn, const float* scale, const float* base, float rms_eps,
                             float hc_eps, int iters, const float* norm_w, float norm_eps, float* post, float* comb,
                             float* y_out, float* hn, void* xq, int64_t n_embd, int64_t n_tokens, void* stream,
                             HcRms rms) {
    if (n_tokens <= 0) return;
    if (n_embd <= 0 || iters < 1 || (xq != nullptr && (n_embd & 31) != 0))
        throw core::DeviceError("glm5_hc4_route_pre_norm: invalid geometry");
    auto& q = queue_for(stream);
    const auto e =
        xq != nullptr
            ? launch_hc4_fused<true>(q, hs, fn, scale, base, rms_eps, hc_eps, iters, norm_w, norm_eps, post, comb,
                                     y_out, hn, xq, n_embd, n_tokens, rms)
            : ((n_embd & 3) == 0 && n_tokens >= 2)
                  ? launch_hc4_fused_vec(q, hs, fn, scale, base, rms_eps, hc_eps, iters, norm_w, norm_eps, post, comb,
                                         y_out, hn, n_embd, n_tokens, rms)
                  : launch_hc4_fused<false>(q, hs, fn, scale, base, rms_eps, hc_eps, iters, norm_w, norm_eps, post,
                                            comb, y_out, hn, nullptr, n_embd, n_tokens, rms);
    sync_if_needed(stream, e, "glm5_hc4_route_pre_norm");
}

void glm5_router_sigmoid(const float* logits, const float* bias, int n_tokens, int n_expert, int k, bool norm,
                         float scale, int32_t* ids, float* weights, void* stream, int ced_native_k, float ced_theta) {
    if (n_tokens <= 0) return;
    const int k_sel = (ced_native_k > k) ? ced_native_k : k;
    const bool ced_dyn = (ced_theta > 0.0f && ced_theta < 0.99f);
    if (n_expert <= 0 || k <= 0 || k_sel > WARP || k_sel > n_expert)
        throw core::DeviceError("glm5_router_sigmoid: " + std::to_string(k_sel) + " of " + std::to_string(n_expert) +
                                " experts (at most 32 picks)");
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WARP, WARP), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_group(0), lane = (int) sg.get_local_linear_id();
            const float* l = logits + (size_t) t * n_expert;
            // pass i: the best below pass i - 1's pick in the order (larger biased score, then lower index)
            float pv = INFINITY, mine = 0.0f;
            int pi = -1, my_id = -1;
            for (int i = 0; i < k_sel; ++i) {
                float bv = -INFINITY;
                int bi = n_expert;
                for (int e = lane; e < n_expert; e += WARP) {
                    const float v = sigmoid(l[e]) + (bias ? bias[e] : 0.0f);
                    if ((v < pv || (v == pv && e > pi)) && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
                }
                for (int off = WARP / 2; off > 0; off >>= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, bv, off);
                    const int oi = sycl::permute_group_by_xor(sg, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == i) {
                    mine = sigmoid(l[bi]);
                    my_id = bi;
                }
                pv = bv;
                pi = bi;
            }
            float div = 1.0f;
            if (norm) {
                const float sum = sycl::reduce_over_group(sg, lane < k_sel ? mine : 0.0f, sycl::plus<float>());
                div = sycl::fmax(sum, 6.103515625e-05f);   // 2**-14, as llama.cpp
            }
            if (ced_dyn) {
                const float p_cum = sycl::inclusive_scan_over_group(sg, lane < k_sel ? mine : 0.0f, sycl::plus<float>());
                const float s_score = mine / (p_cum + 1e-9f);
                const int fail = (lane > 0 && lane < k && s_score < ced_theta) ? 1 : 0;
                const int cum_fail = sycl::inclusive_scan_over_group(sg, fail, sycl::plus<int>());
                const bool keep = (cum_fail == 0);
                if (lane < k) {
                    ids[(size_t) t * k + lane] = keep ? my_id : -1;
                    weights[(size_t) t * k + lane] = keep ? (mine / div * scale) : 0.0f;
                }
            } else if (lane < k) {
                ids[(size_t) t * k + lane] = my_id;
                weights[(size_t) t * k + lane] = mine / div * scale;
            }
        });
    sync_if_needed(stream, event, "glm5_router_sigmoid");
}

void glm5_kda_gate(const float* f, const float* dt_bias, const float* ssm_a, float lb, float* g, int64_t n_heads,
                   int64_t head_dim, int64_t n_tokens, void* stream) {
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || head_dim <= 0 || !(lb < 0.0f) || !std::isfinite(lb))
        throw core::DeviceError("glm5_kda_gate: a finite negative lower bound and positive head shapes");
    const int64_t C = n_heads * head_dim;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * C)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], c = i % C, h = c / head_dim;
        const float x = (f[i] + dt_bias[c]) * ssm_a[h];
        g[i] = lb * sigmoid(-x);
    });
    sync_if_needed(stream, event, "glm5_kda_gate");
}

void glm5_kda_conv(const float* x, float* state, const float* w, float* y, int64_t n_channels, int64_t n_tokens,
                   bool update, void* stream) {
    constexpr int K = 4;
    if (n_tokens <= 0 || n_channels <= 0) return;
    const int64_t C = n_channels, T = n_tokens;
    // a work-item a channel, the tokens in order (the window is short: one, or the drafts)
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) C), [=](sycl::id<1> id) {
        const int64_t c = (int64_t) id[0];
        float win[K];
        for (int j = 0; j < K - 1; ++j) win[j] = state[c * (K - 1) + j];
        const float* wc = w + c * K;
        for (int64_t t = 0; t < T; ++t) {
            win[K - 1] = x[t * C + c];
            float sum = 0.0f;
            for (int j = 0; j < K; ++j) sum += win[j] * wc[j];
            y[t * C + c] = sum / (1.0f + sycl::exp(-sum));
            for (int j = 0; j < K - 1; ++j) win[j] = win[j + 1];
        }
        if (update)
            for (int j = 0; j < K - 1; ++j) state[c * (K - 1) + j] = win[j];
    });
    sync_if_needed(stream, event, "glm5_kda_conv");
}

void glm5_l2_heads(float* x, int64_t n_heads, float eps, int64_t n_tokens, void* stream) {
    constexpr int S = 128;
    if (n_tokens <= 0 || n_heads <= 0) return;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (n_tokens * n_heads) * S, S), [=](sycl::nd_item<1> it) {
            float* v = x + (int64_t) it.get_group(0) * S;
            const int i = (int) it.get_local_id(0);
            const float xi = v[i];
            const float sum = sycl::reduce_over_group(it.get_group(), xi * xi, sycl::plus<float>());
            v[i] = xi * (1.0f / sycl::fmax(sycl::sqrt(sum), eps));
        });
    sync_if_needed(stream, event, "glm5_l2_heads");
}

void glm5_kda_out(const float* o, const float* g2, const float* w, float eps, float* y, int64_t n_heads,
                  int64_t n_tokens, void* stream) {
    constexpr int S = 128;
    if (n_tokens <= 0 || n_heads <= 0) return;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) (n_tokens * n_heads) * S, S), [=](sycl::nd_item<1> it) {
            const int64_t base = (int64_t) it.get_group(0) * S;
            const int i = (int) it.get_local_id(0);
            const float oi = o[base + i];
            const float ss = sycl::reduce_over_group(it.get_group(), oi * oi, sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(ss / (float) S + eps);
            y[base + i] = oi * inv * w[i] * sigmoid(g2[base + i]);
        });
    sync_if_needed(stream, event, "glm5_kda_out");
}

void glm5_kda_step(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
                   float* out, int64_t n_heads, void* stream) {
    constexpr int S = 128;
    constexpr int COLS = 4;   // columns (sub-groups) a work-group
    if (n_heads <= 0 || n_heads > 65535) throw core::DeviceError("glm5_kda_step: " + std::to_string(n_heads) + " heads");
    const int H = (int) n_heads;
    const float scale = 1.0f / sycl::sqrt((float) S);
    // one sub-group a (head, column): its four state rows a lane in registers, as native_gdn_step
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<2>({(size_t) H, (size_t) S * WARP}, {1, (size_t) COLS * WARP}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int head = (int) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const int col = (int) it.get_group(1) * COLS + (int) sg.get_group_linear_id();
            float s[4], kr[4], qr[4], dr[4];
            float kv = 0.0f;
            for (int r = 0; r < 4; ++r) {
                const int i = r * WARP + lane;
                dr[r] = sycl::exp(g[head * S + i]);
                s[r] = dr[r] * state[((size_t) i * H + head) * S + col];   // the decay first, as ggml
                kr[r] = k[head * S + i];
                qr[r] = q[head * S + i];
                kv += s[r] * kr[r];
            }
            kv = sycl::reduce_over_group(sg, kv, sycl::plus<float>());
            const float delta = (v[head * S + col] - kv) * beta[head];
            float o = 0.0f;
            for (int r = 0; r < 4; ++r) {
                s[r] += kr[r] * delta;
                o += s[r] * qr[r];
            }
            o = sycl::reduce_over_group(sg, o, sycl::plus<float>());
            if (lane == 0) out[head * S + col] = o * scale;
            for (int r = 0; r < 4; ++r) state[((size_t) (r * WARP + lane) * H + head) * S + col] = s[r];
        });
    sync_if_needed(stream, event, "glm5_kda_step");
}

void glm5_kda_scan(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
                   float* out, int64_t n_heads, int64_t n_tokens, void* stream, float* const* snaps, int n_snaps) {
    constexpr int S = 128;
    constexpr int COLS = 4;   // columns (sub-groups) a work-group
    if (n_heads <= 0 || n_heads > 65535) throw core::DeviceError("glm5_kda_scan: " + std::to_string(n_heads) + " heads");
    if (n_snaps < 0 || n_snaps > kGlm5MaxSnaps) throw core::DeviceError("glm5_kda_scan: too many snapshots");
    if (n_tokens <= 0) return;
    const int NS = (int) std::min<int64_t>(n_snaps, n_tokens);
    const int H = (int) n_heads;
    const int64_t T = n_tokens, TS = (int64_t) H * S;
    const float scale = 1.0f / sycl::sqrt((float) S);
    // CAP: the snapshots' argument, 8 for a window of up to 8 rows (the kernel it always ran), else the wide window's
    const auto launch = [&]<int CAP>() {
    struct Snaps { float* p[CAP]; } sn{};
    for (int i = 0; i < n_snaps; ++i) sn.p[i] = snaps[i];
    // one sub-group a (head, column): its four state rows a lane in registers, as native_gdn_step
    return queue_for(stream).parallel_for(
        sycl::nd_range<2>({(size_t) H, (size_t) S * WARP}, {1, (size_t) COLS * WARP}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int head = (int) it.get_group(0);
            const int lane = (int) sg.get_local_linear_id();
            const int col = (int) it.get_group(1) * COLS + (int) sg.get_group_linear_id();
            float s[4];
            for (int r = 0; r < 4; ++r) s[r] = state[((size_t) (r * WARP + lane) * H + head) * S + col];
            const int64_t hs = (int64_t) head * S;
            for (int64_t t = 0; t < T; ++t) {   // glm5_kda_step's body a token, the column's state kept in registers
                const float* gt = g + t * TS + hs;
                const float* kt = k + t * TS + hs;
                const float* qt = q + t * TS + hs;
                float kr[4], qr[4];
                float kv = 0.0f;
                for (int r = 0; r < 4; ++r) {
                    const int i = r * WARP + lane;
                    s[r] = sycl::exp(gt[i]) * s[r];   // the decay first, as ggml
                    kr[r] = kt[i];
                    qr[r] = qt[i];
                    kv += s[r] * kr[r];
                }
                kv = sycl::reduce_over_group(sg, kv, sycl::plus<float>());
                const float delta = (v[t * TS + hs + col] - kv) * beta[t * H + head];
                float o = 0.0f;
                for (int r = 0; r < 4; ++r) {
                    s[r] += kr[r] * delta;
                    o += s[r] * qr[r];
                }
                o = sycl::reduce_over_group(sg, o, sycl::plus<float>());
                if (lane == 0) out[t * TS + hs + col] = o * scale;
                if (t < NS)   // the state after this row, to go back to (a speculative window's rows but its last)
                    for (int r = 0; r < 4; ++r) sn.p[t][((size_t) (r * WARP + lane) * H + head) * S + col] = s[r];
            }
            for (int r = 0; r < 4; ++r) state[((size_t) (r * WARP + lane) * H + head) * S + col] = s[r];
        });
    };
    const auto event = n_snaps <= kVerifyNarrowT ? launch.template operator()<kVerifyNarrowT>()
                                                 : launch.template operator()<kGlm5MaxSnaps>();
    sync_if_needed(stream, event, "glm5_kda_scan");
}

static void glm5_make_steps(const int32_t* steps_in, int64_t pos0, int64_t n_tokens, int kpool, int top_k,
                             int32_t* steps_out, int32_t* bounds, void* stream) {
    if (n_tokens <= 0) return;
    if (kpool < 1 || top_k <= 0) throw core::DeviceError("glm5_idx_steps: kpool >= 1 and a positive top_k");
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n_tokens), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0];
        const int32_t pos = steps_in ? steps_in[t * kStepCount + kStepPos] : static_cast<int32_t>(pos0 + t);
        const int32_t nb = pos >= 0 ? (pos + 1) / kpool : 0;
        int32_t* o = steps_out + t * kStepCount;
        o[kStepPos] = pos;
        o[kStepNBid] = nb;
        o[kStepNKv] = nb * kpool;
        o[kStepWidth] = nb * kpool < top_k ? nb * kpool : top_k;
        if (bounds && t == 0) {
            bounds[0] = 0;
            bounds[1] = static_cast<int32_t>(n_tokens);
        }
    });
    sync_if_needed(stream, event, "glm5_idx_steps");
}

void glm5_idx_steps(const int32_t* steps_in, int64_t n_tokens, int kpool, int top_k, int32_t* steps_out, void* stream) {
    glm5_make_steps(steps_in, 0, n_tokens, kpool, top_k, steps_out, nullptr, stream);
}

void glm5_prompt_steps(int32_t* steps, int32_t* bounds, int64_t pos0, int64_t rows, int kpool, int top_k,
                        void* stream) {
    glm5_make_steps(nullptr, pos0, rows, kpool, top_k, steps, bounds, stream);
}

void glm5_idx_append(const float* k_raw, const float* g_raw, const float* ln_w, const float* ln_b, float ln_eps,
                     const int32_t* steps, int64_t n_tokens, float* cache, void* stream) {
    constexpr int D = 128;
    if (n_tokens <= 0) return;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * D, D), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int c = (int) it.get_local_id(0);
            const int32_t pos = steps[t * kStepCount + kStepPos];
            const float x = k_raw[t * D + c];
            // ggml_norm: the mean, then the variance of the centred values
            const float mean = sycl::reduce_over_group(it.get_group(), x, sycl::plus<float>()) / (float) D;
            const float xc = x - mean;
            const float var = sycl::reduce_over_group(it.get_group(), xc * xc, sycl::plus<float>()) / (float) D;
            if (pos < 0) return;
            float* row = cache + (int64_t) pos * 2 * D;
            row[c] = xc * (1.0f / sycl::sqrt(var + ln_eps)) * ln_w[c] + ln_b[c];
            row[D + c] = g_raw[t * D + c];
        });
    sync_if_needed(stream, event, "glm5_idx_append");
}

void glm5_idx_pool(const float* cache, const float* ape, int kpool, const int32_t* steps, int64_t n_tokens,
                   float* pooled, void* stream) {
    constexpr int D = 128, KMAX = 8;
    if (n_tokens <= 0) return;
    if (kpool <= 1 || kpool > KMAX) throw core::DeviceError("glm5_idx_pool: kpool " + std::to_string(kpool));
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n_tokens * D), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0] / D;
        const int c = (int) ((int64_t) id[0] % D);
        const int32_t pos = steps[t * kStepCount + kStepPos];
        if (pos < 0 || (pos + 1) % kpool != 0) return;   // no pool completes at this token
        const int64_t m = (pos + 1) / kpool - 1;
        float l[KMAX], mx = -INFINITY;
        for (int j = 0; j < kpool; ++j) {
            l[j] = cache[(m * kpool + j) * 2 * D + D + c] + ape[j * D + c];
            mx = sycl::fmax(mx, l[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < kpool; ++j) {
            l[j] = sycl::exp(l[j] - mx);
            sum += l[j];
        }
        const float inv = 1.0f / sum;
        float acc = 0.0f;
        for (int j = 0; j < kpool; ++j) acc += l[j] * inv * cache[(m * kpool + j) * 2 * D + c];
        pooled[m * D + c] = acc;
    });
    sync_if_needed(stream, event, "glm5_idx_pool");
}

namespace {
namespace syclex = sycl::ext::oneapi::experimental;

#if STRATA_NV_MMA
inline void ldsm4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
#endif

// Shared matrix-engine indexer scorer (GLM-5.3-Flash H=32 and GigaChat 4 H=64, D=128) for Intel Xe2 (P=0), NVIDIA
// Tensor Cores (P=2; ldmatrix + mma.sync on sm_80+, joint_matrix fallback on sm_70/75) and AMD RDNA3/4 WMMA (P=3):
// WG=256 computes a 128 x 128 tile of Q . K^T with 2x4 register-blocked matrix tiles per sub-group (BK=32, 22.5 KiB
// total SLM -> 2 WGs/SM on 48 KiB SMs) and fused ReLU + weighted head reduction before global store.
template <int P>
struct IdxScoresMma {
    using Ops = typename xe::attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int D = 128, BM = 128, BN = 128, BK = 32;
    static constexpr int RM_T = 2, RN_T = 4;
    static constexpr int MG = BM / (RM_T * TM);   // 4 on AMD/NV, 8 on Xe2
    static constexpr int NG = BN / (RN_T * TN);   // 2 on Xe2/AMD/NV
    static constexpr int NSG = MG * NG;
    static constexpr int WG = NSG * SG;           // 256 on Xe2/AMD/NV
    static constexpr int LD = BK + 8;             // 40 halves (16-byte aligned rows, bank-conflict-free)
    static_assert(TN == 16 && TK == 16 && WG == 256, "IdxScoresMma tile invariants");
    static_assert((size_t) BM * (size_t) LD * sizeof(sycl::half) >=
                      (size_t) NSG * (size_t) TM * (size_t) TN * sizeof(float),
                  "s_q aliases s_c in epilogue");

    const float* pooled;
    const float* q;
    const float* w;
    const int32_t* steps;
    float* scores;
    int64_t t0;
    int64_t n_tokens;
    int64_t max_blocks;
    int64_t reach;
    int H;
    sycl::local_accessor<sycl::half, 1> s_q;
    sycl::local_accessor<sycl::half, 1> s_k;
    sycl::local_accessor<float, 1> s_acc;
    sycl::local_accessor<float, 1> s_w;

    auto get(syclex::properties_tag) const {
        if constexpr (P == 0)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    void operator()(sycl::nd_item<2> it) const {
        if constexpr (xe::attn::built(P)) {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(1);
            const int sg_id = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int ms = sg_id / NG;
            const int ns = sg_id % NG;
            const int64_t total_rows = n_tokens * H;
            const int64_t r0 = (int64_t) it.get_group(0) * BM;
            const int64_t b0 = (int64_t) it.get_group(1) * BN;
            const int64_t tok_lo = r0 / H;
            const int64_t tok_hi = sycl::min<int64_t>(n_tokens - 1, (r0 + BM - 1) / H);
            int64_t max_nbid = -1;
            for (int64_t tt = tok_lo; tt <= tok_hi; ++tt) {
                const int64_t nb = steps[(t0 + tt) * kStepCount + kStepNBid];
                if (nb > max_nbid) max_nbid = nb;
            }
            if (b0 > max_nbid || b0 >= reach) return;

            auto* sq_raw = s_q.template get_multi_ptr<sycl::access::decorated::no>().get();
            auto* sk_raw = s_k.template get_multi_ptr<sycl::access::decorated::no>().get();
            constexpr int VEC = BM * (BK / 4);   // 128 * 8 = 1024 float4s -> 4 loads per work-item

#if STRATA_NV_MMA
            if constexpr (P == 2) {
                float acc[RM_T][RN_T * 2][4] = {};
                for (int k0 = 0; k0 < D; k0 += BK) {
#pragma unroll
                    for (int pass = 0; pass < VEC / WG; ++pass) {
                        const int idx = lid + pass * WG;
                        const int r = idx >> 3;
                        const int k4 = idx & 7;
                        auto* dst2 = reinterpret_cast<sycl::half2*>(sq_raw + (size_t) r * LD + (size_t) k4 * 4);
                        if (r0 + r < total_rows) {
                            const sycl::float4 v =
                                *reinterpret_cast<const sycl::float4*>(q + (t0 * H + r0 + r) * D + k0 + k4 * 4);
                            dst2[0] = sycl::half2(v.x(), v.y());
                            dst2[1] = sycl::half2(v.z(), v.w());
                        } else {
                            dst2[0] = sycl::half2(0.0f, 0.0f);
                            dst2[1] = sycl::half2(0.0f, 0.0f);
                        }
                        auto* kdst2 = reinterpret_cast<sycl::half2*>(sk_raw + (size_t) r * LD + (size_t) k4 * 4);
                        if (b0 + r < reach) {
                            const sycl::float4 v =
                                *reinterpret_cast<const sycl::float4*>(pooled + (b0 + r) * D + k0 + k4 * 4);
                            kdst2[0] = sycl::half2(v.x(), v.y());
                            kdst2[1] = sycl::half2(v.z(), v.w());
                        } else {
                            kdst2[0] = sycl::half2(0.0f, 0.0f);
                            kdst2[1] = sycl::half2(0.0f, 0.0f);
                        }
                    }
                    sycl::group_barrier(grp);
#pragma unroll
                    for (int kk = 0; kk < BK; kk += 16) {
                        uint32_t af[RM_T][4], bf[RN_T][4];
#pragma unroll
                        for (int m = 0; m < RM_T; ++m)
                            xe::nv::ldsm4(af[m], xe::nv::smem_addr(
                                                     sq_raw + (size_t) ((ms * RM_T + m) * 16 + (lane & 15)) * LD +
                                                     (size_t) (kk + (lane >> 4) * 8)));
#pragma unroll
                        for (int n = 0; n < RN_T; ++n)
                            xe::nv::ldsm4(bf[n],
                                          xe::nv::smem_addr(
                                              sk_raw +
                                              (size_t) ((ns * RN_T + n) * 16 + (lane >> 4) * 8 + (lane & 7)) * LD +
                                              (size_t) (kk + ((lane >> 3) & 1) * 8)));
#pragma unroll
                        for (int m = 0; m < RM_T; ++m)
#pragma unroll
                            for (int n = 0; n < RN_T; ++n) {
                                xe::nv::mma_f16<false>(acc[m][2 * n], af[m], bf[n][0], bf[n][1]);
                                xe::nv::mma_f16<false>(acc[m][2 * n + 1], af[m], bf[n][2], bf[n][3]);
                            }
                    }
                    sycl::group_barrier(grp);
                }
                const int gid = lane >> 2, tig = lane & 3;
                float w_lo[RM_T], w_hi[RM_T];
#pragma unroll
                for (int m = 0; m < RM_T; ++m) {
                    const int64_t r_lo = r0 + (int64_t) ((ms * RM_T + m) * 16 + gid);
                    const int64_t r_hi = r_lo + 8;
                    w_lo[m] = r_lo < total_rows ? w[t0 * H + r_lo] : 0.0f;
                    w_hi[m] = r_hi < total_rows ? w[t0 * H + r_hi] : 0.0f;
                }
#pragma unroll
                for (int j = 0; j < RN_T * 2; ++j) {
                    float ps0 = 0.0f, ps1 = 0.0f;
#pragma unroll
                    for (int m = 0; m < RM_T; ++m) {
                        const float v0 = acc[m][j][0], v1 = acc[m][j][1], v2 = acc[m][j][2], v3 = acc[m][j][3];
                        ps0 = sycl::fma(v0 > 0.0f ? v0 : 0.0f, w_lo[m], ps0);
                        ps0 = sycl::fma(v2 > 0.0f ? v2 : 0.0f, w_hi[m], ps0);
                        ps1 = sycl::fma(v1 > 0.0f ? v1 : 0.0f, w_lo[m], ps1);
                        ps1 = sycl::fma(v3 > 0.0f ? v3 : 0.0f, w_hi[m], ps1);
                    }
                    ps0 += sycl::permute_group_by_xor(sg, ps0, 4);
                    ps0 += sycl::permute_group_by_xor(sg, ps0, 8);
                    ps0 += sycl::permute_group_by_xor(sg, ps0, 16);
                    ps1 += sycl::permute_group_by_xor(sg, ps1, 4);
                    ps1 += sycl::permute_group_by_xor(sg, ps1, 8);
                    ps1 += sycl::permute_group_by_xor(sg, ps1, 16);
                    if (gid == 0) {
                        const int col = (ns * RN_T * 2 + j) * 8 + 2 * tig;
                        s_acc[(size_t) ms * BN + (size_t) col] = ps0;
                        s_acc[(size_t) ms * BN + (size_t) col + 1] = ps1;
                    }
                }
                sycl::group_barrier(grp);
                const int toks_in_wg = BM / H;
                const int mg_per_tok = MG / toks_in_wg;
                for (int idx = lid; idx < toks_in_wg * BN; idx += WG) {
                    const int lt = idx >> 7;
                    const int c = idx & 127;
                    const int64_t tt = tok_lo + lt;
                    const int64_t b = b0 + c;
                    if (tt < n_tokens && b < reach) {
                        const int64_t n_bid = steps[(t0 + tt) * kStepCount + kStepNBid];
                        if (b < n_bid) {
                            float tot = 0.0f;
                            for (int s = 0; s < mg_per_tok; ++s)
                                tot += s_acc[(size_t) (lt * mg_per_tok + s) * BN + (size_t) c];
                            scores[(t0 + tt) * max_blocks + b] = tot;
                        } else if (b == n_bid) {
                            scores[(t0 + tt) * max_blocks + b] = 0.0f;
                        }
                    }
                }
                return;
            }
#endif

            typename Ops::C cf[RM_T][RN_T];
#pragma unroll
            for (int m = 0; m < RM_T; ++m)
#pragma unroll
                for (int n = 0; n < RN_T; ++n) Ops::zero(sg, cf[m][n]);

            for (int k0 = 0; k0 < D; k0 += BK) {
#pragma unroll
                for (int pass = 0; pass < VEC / WG; ++pass) {
                    const int idx = lid + pass * WG;
                    const int r = idx >> 3;
                    const int k4 = idx & 7;
                    auto* dst2 = reinterpret_cast<sycl::half2*>(sq_raw + (size_t) r * LD + (size_t) k4 * 4);
                    if (r0 + r < total_rows) {
                        const sycl::float4 v =
                            *reinterpret_cast<const sycl::float4*>(q + (t0 * H + r0 + r) * D + k0 + (int64_t) k4 * 4);
                        dst2[0] = sycl::half2(v.x(), v.y());
                        dst2[1] = sycl::half2(v.z(), v.w());
                    } else {
                        dst2[0] = sycl::half2(0.0f, 0.0f);
                        dst2[1] = sycl::half2(0.0f, 0.0f);
                    }
                    auto* kdst2 = reinterpret_cast<sycl::half2*>(sk_raw + (size_t) r * LD + (size_t) k4 * 4);
                    if (b0 + r < reach) {
                        const sycl::float4 v =
                            *reinterpret_cast<const sycl::float4*>(pooled + (b0 + r) * D + k0 + (int64_t) k4 * 4);
                        kdst2[0] = sycl::half2(v.x(), v.y());
                        kdst2[1] = sycl::half2(v.z(), v.w());
                    } else {
                        kdst2[0] = sycl::half2(0.0f, 0.0f);
                        kdst2[1] = sycl::half2(0.0f, 0.0f);
                    }
                }
                sycl::group_barrier(grp);
#pragma unroll
                for (int kk = 0; kk < BK; kk += TK) {
                    typename Ops::A af[RM_T];
                    typename Ops::Bc bf[RN_T];
#pragma unroll
                    for (int m = 0; m < RM_T; ++m)
                        Ops::load(sg, af[m], xe::attn::at(s_q, (size_t) ((ms * RM_T + m) * TM) * LD + (size_t) kk), LD);
#pragma unroll
                    for (int n = 0; n < RN_T; ++n)
                        Ops::load(sg, bf[n], xe::attn::at(s_k, (size_t) ((ns * RN_T + n) * TN) * LD + (size_t) kk), LD);
#pragma unroll
                    for (int m = 0; m < RM_T; ++m)
#pragma unroll
                        for (int n = 0; n < RN_T; ++n) Ops::mad(sg, cf[m][n], af[m], bf[n]);
                }
                sycl::group_barrier(grp);
            }

            if constexpr (P == 3) {
#if STRATA_AMD_WMMA
                const int lo = xe::wmma::lane16(sg), hi = xe::wmma::half_of(sg);
                float wv[RM_T][8];
#pragma unroll
                for (int m = 0; m < RM_T; ++m)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int64_t rr = r0 + (int64_t) ((ms * RM_T + m) * TM + xe::wmma::row_of(hi, e));
                        wv[m][e] = rr < total_rows ? w[t0 * H + rr] : 0.0f;
                    }
#pragma unroll
                for (int n = 0; n < RN_T; ++n) {
                    float ps = 0.0f;
#pragma unroll
                    for (int m = 0; m < RM_T; ++m)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float v = cf[m][n].v[e];
                            ps = sycl::fma(v > 0.0f ? v : 0.0f, wv[m][e], ps);
                        }
                    ps += sycl::permute_group_by_xor(sg, ps, 16);
                    if (hi == 0) s_acc[(size_t) ms * BN + (size_t) ((ns * RN_T + n) * TN + lo)] = ps;
                }
#endif
            } else {
                if (lid < BM) {
                    const int64_t rr = r0 + lid;
                    s_w[lid] = rr < total_rows ? w[t0 * H + rr] : 0.0f;
                }
                sycl::group_barrier(grp);
                auto sc_ptr = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                       sycl::access::decorated::no>(reinterpret_cast<float*>(sq_raw));
                const size_t c_base = (size_t) sg_id * (size_t) (TM * TN);
                for (int n = 0; n < RN_T; ++n) {
                    float ps = 0.0f;
                    for (int m = 0; m < RM_T; ++m) {
                        Ops::store(sg, cf[m][n], sc_ptr + c_base, TN);
                        sycl::group_barrier(sg);
                        const int r_base = (ms * RM_T + m) * TM;
                        if (lane < TN) {
                            for (int i = 0; i < TM; ++i) {
                                const float v = sc_ptr[c_base + (size_t) i * TN + (size_t) lane];
                                ps = sycl::fma(v > 0.0f ? v : 0.0f, s_w[r_base + i], ps);
                            }
                        }
                        sycl::group_barrier(sg);
                    }
                    if (lane < TN) s_acc[(size_t) ms * BN + (size_t) ((ns * RN_T + n) * TN + lane)] = ps;
                }
            }
            sycl::group_barrier(grp);

            const int toks_in_wg = BM / H;
            const int mg_per_tok = MG / toks_in_wg;
            for (int idx = lid; idx < toks_in_wg * BN; idx += WG) {
                const int lt = idx >> 7;
                const int c = idx & 127;
                const int64_t tt = tok_lo + lt;
                const int64_t b = b0 + c;
                if (tt < n_tokens && b < reach) {
                    const int64_t n_bid = steps[(t0 + tt) * kStepCount + kStepNBid];
                    if (b < n_bid) {
                        float tot = 0.0f;
                        for (int s = 0; s < mg_per_tok; ++s)
                            tot += s_acc[(size_t) (lt * mg_per_tok + s) * BN + (size_t) c];
                        scores[(t0 + tt) * max_blocks + b] = tot;
                    } else if (b == n_bid) {
                        scores[(t0 + tt) * max_blocks + b] = 0.0f;
                    }
                }
            }
        }
    }
};

template <int P>
void launch_idx_scores_mma(sycl::queue& q_dev, const float* pooled, const float* q, const float* w, int H,
                           const int32_t* steps, int64_t n_tokens, int64_t max_blocks, int64_t reach, float* scores,
                           void* stream) {
    using K = IdxScoresMma<P>;
    const int64_t g_blk = (reach + K::BN - 1) / K::BN;
    const int64_t row_wi = g_blk * K::WG;
    const int64_t max_row_groups = std::max<int64_t>(1, (int64_t) std::numeric_limits<int32_t>::max() / row_wi);
    const int64_t toks_per_grp = K::BM / H;
    const int64_t slice = std::max<int64_t>(toks_per_grp, max_row_groups * toks_per_grp);
    const size_t sw_elems = P == 3 ? 1 : (size_t) K::BM;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += slice) {
        const int64_t nt = std::min<int64_t>(slice, n_tokens - t0);
        const int64_t g_row = (nt * H + K::BM - 1) / K::BM;
        const auto event = q_dev.submit([&](sycl::handler& hd) {
            K kern{pooled,
                   q,
                   w,
                   steps,
                   scores,
                   t0,
                   nt,
                   max_blocks,
                   reach,
                   H,
                   sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::BM * K::LD), hd),
                   sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::BN * K::LD), hd),
                   sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::MG * K::BN), hd),
                   sycl::local_accessor<float, 1>(sycl::range<1>(sw_elems), hd)};
            hd.parallel_for(sycl::nd_range<2>({(size_t) g_row, (size_t) row_wi}, {1, (size_t) K::WG}), kern);
        });
        sync_if_needed(stream, event, "glm5_idx_scores (mma)");
    }
}

// Exact FP32 tiled SIMT indexer scorer: 16x16 threads computing a BM x BN tile of Q . K^T through SLM (decode windows
// and devices without FP16 matrix engines).  Requires H divisible by RM = BM/16 and either H | BM or BM | H.
template <int BM, int BN, int BK>
void launch_idx_scores_simt(sycl::queue& q_dev, const float* pooled, const float* q, const float* w, int H,
                            const int32_t* steps, int64_t n_tokens, int64_t max_blocks, int64_t reach, float* scores,
                            void* stream) {
    constexpr int D = 128, WG = 256, RM = BM / 16, RN = BN / 16;
    constexpr int Q_LD = BM + 4, K_LD = BN + 4;
    const int64_t g_blk = (reach + BN - 1) / BN;
    const int64_t row_wi = g_blk * WG;
    const int64_t max_row_groups = std::max<int64_t>(1, (int64_t) std::numeric_limits<int32_t>::max() / row_wi);
    const int64_t toks_per_grp = BM >= H ? BM / H : 1;
    const int64_t slice = std::max<int64_t>(toks_per_grp, max_row_groups * toks_per_grp);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += slice) {
        const int64_t nt = std::min<int64_t>(slice, n_tokens - t0);
        const int64_t total_rows = nt * H;
        const int64_t g_row = (total_rows + BM - 1) / BM;
        const auto event = q_dev.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> qs(sycl::range<1>((size_t) BK * Q_LD), hd);
            sycl::local_accessor<float, 1> ks(sycl::range<1>((size_t) BK * K_LD), hd);
            hd.parallel_for(sycl::nd_range<2>({(size_t) g_row, (size_t) row_wi}, {1, (size_t) WG}),
                            [=](sycl::nd_item<2> it) {
                const auto grp = it.get_group();
                const int64_t r0 = (int64_t) it.get_group(0) * BM;
                const int64_t b0 = (int64_t) it.get_group(1) * BN;
                const int64_t tok_lo = r0 / H;
                const int64_t tok_hi = sycl::min<int64_t>(nt - 1, (r0 + BM - 1) / H);
                int64_t max_nbid = -1;
                for (int64_t tt = tok_lo; tt <= tok_hi; ++tt) {
                    const int64_t nb = steps[(t0 + tt) * kStepCount + kStepNBid];
                    if (nb > max_nbid) max_nbid = nb;
                }
                if (b0 > max_nbid || b0 >= reach) return;
                const int lid = (int) it.get_local_id(1);
                const int ty = lid >> 4, tx = lid & 15;
                float acc[RM][RN] = {};
                constexpr int Q_VEC = BM * (BK / 4);
                constexpr int K_VEC = BN * (BK / 4);
                for (int kc = 0; kc < D; kc += BK) {
                    for (int idx = lid; idx < Q_VEC; idx += WG) {
                        const int r = idx / (BK / 4), k4 = idx % (BK / 4);
                        sycl::float4 v(0.0f);
                        if (r0 + r < total_rows)
                            v = *reinterpret_cast<const sycl::float4*>(q + (t0 * H + r0 + r) * D + kc +
                                                                       (int64_t) k4 * 4);
                        qs[(size_t) (k4 * 4 + 0) * Q_LD + r] = v.x();
                        qs[(size_t) (k4 * 4 + 1) * Q_LD + r] = v.y();
                        qs[(size_t) (k4 * 4 + 2) * Q_LD + r] = v.z();
                        qs[(size_t) (k4 * 4 + 3) * Q_LD + r] = v.w();
                    }
                    for (int idx = lid; idx < K_VEC; idx += WG) {
                        const int c = idx / (BK / 4), k4 = idx % (BK / 4);
                        sycl::float4 v(0.0f);
                        if (b0 + c < reach)
                            v = *reinterpret_cast<const sycl::float4*>(pooled + (b0 + c) * D + kc + (int64_t) k4 * 4);
                        ks[(size_t) (k4 * 4 + 0) * K_LD + c] = v.x();
                        ks[(size_t) (k4 * 4 + 1) * K_LD + c] = v.y();
                        ks[(size_t) (k4 * 4 + 2) * K_LD + c] = v.z();
                        ks[(size_t) (k4 * 4 + 3) * K_LD + c] = v.w();
                    }
                    sycl::group_barrier(grp);
                    for (int k = 0; k < BK; ++k) {
                        float qr[RM], kr[RN];
                        for (int i = 0; i < RM; ++i) qr[i] = qs[(size_t) k * Q_LD + (size_t) ty * RM + (size_t) i];
                        for (int j = 0; j < RN; ++j) kr[j] = ks[(size_t) k * K_LD + (size_t) tx * RN + (size_t) j];
                        for (int i = 0; i < RM; ++i)
                            for (int j = 0; j < RN; ++j) acc[i][j] = sycl::fma(qr[i], kr[j], acc[i][j]);
                    }
                    sycl::group_barrier(grp);
                }
                float part[RN] = {};
                for (int i = 0; i < RM; ++i) {
                    const int64_t rr = r0 + (int64_t) ty * RM + i;
                    const float wt = rr < total_rows ? w[t0 * H + rr] : 0.0f;
                    for (int j = 0; j < RN; ++j) part[j] = sycl::fma(acc[i][j] > 0.0f ? acc[i][j] : 0.0f, wt, part[j]);
                }
                // Reuse qs as [16][BN] reduction scratch (16 * BN <= BK * Q_LD for both (64,64,32) and (128,128,16)).
                for (int j = 0; j < RN; ++j) qs[(size_t) ty * BN + (size_t) tx * RN + (size_t) j] = part[j];
                sycl::group_barrier(grp);
                const int toks_in_wg = BM / H;
                const int rows_per_tok = 16 / toks_in_wg;
                for (int idx = lid; idx < toks_in_wg * BN; idx += WG) {
                    const int lt = idx / BN;
                    const int c = idx % BN;
                    const int64_t tt = tok_lo + lt;
                    const int64_t b = b0 + c;
                    if (tt < nt && b < reach) {
                        const int64_t n_bid = steps[(t0 + tt) * kStepCount + kStepNBid];
                        if (b < n_bid) {
                            float tot = 0.0f;
                            for (int ry = 0; ry < rows_per_tok; ++ry)
                                tot += qs[(size_t) (lt * rows_per_tok + ry) * BN + c];
                            scores[(t0 + tt) * max_blocks + b] = tot;
                        } else if (b == n_bid) {
                            scores[(t0 + tt) * max_blocks + b] = 0.0f;
                        }
                    }
                }
            });
        });
        sync_if_needed(stream, event, "glm5_idx_scores (simt)");
    }
}
}  // namespace

void glm5_idx_scores(const float* pooled, const float* q, const float* w, int n_heads, const int32_t* steps,
                     int64_t n_tokens, int64_t max_blocks, float* scores, void* stream, int64_t active_blocks) {
    constexpr int D = 128, PER = D / WARP, SG = 8;   // fallback sub-groups (blocks) a work-group
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || max_blocks <= 0 || n_tokens > 65535)
        throw core::DeviceError("glm5_idx_scores: " + std::to_string(n_heads) + " heads, " + std::to_string(max_blocks) +
                                " blocks, " + std::to_string(n_tokens) + " tokens");
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int H = n_heads;
    auto& q_dev = queue_for(stream);
    if (H == 32 || H == 64) {
        // Matrix-engine 128x128 tile (XMX/PTX/WMMA) fills a full 128-row tile whenever n_tokens * H >= 128
        // (e.g., T >= 2 for H=64 GigaChat 4 / T >= 4 for H=32 GLM-5 speculative verify windows at 32K+).
        if (n_tokens * H >= 128 && reach >= 64) {
            const int path = xe::attn::path(q_dev.get_device());
            if (path == 0) {
                launch_idx_scores_mma<0>(q_dev, pooled, q, w, H, steps, n_tokens, max_blocks, reach, scores, stream);
                return;
            }
            if (path == 2) {
                launch_idx_scores_mma<2>(q_dev, pooled, q, w, H, steps, n_tokens, max_blocks, reach, scores, stream);
                return;
            }
            if (path == 3) {
                launch_idx_scores_mma<3>(q_dev, pooled, q, w, H, steps, n_tokens, max_blocks, reach, scores, stream);
                return;
            }
            launch_idx_scores_simt<128, 128, 16>(q_dev, pooled, q, w, H, steps, n_tokens, max_blocks, reach, scores,
                                                 stream);
            return;
        }
        launch_idx_scores_simt<64, 64, 32>(q_dev, pooled, q, w, H, steps, n_tokens, max_blocks, reach, scores, stream);
        return;
    }
    const size_t gx = (size_t) ((reach + SG - 1) / SG);
    const int64_t row = (int64_t) (gx * SG * WARP);
    const int64_t slice = std::max<int64_t>(1, (int64_t) std::numeric_limits<int32_t>::max() / row);
    for (int64_t t0 = 0; t0 < n_tokens; t0 += slice) {
        const int64_t nt = std::min<int64_t>(slice, n_tokens - t0);
        const auto event = q_dev.parallel_for(
            sycl::nd_range<2>({(size_t) nt, (size_t) row}, {1, (size_t) SG * WARP}),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t t = t0 + (int64_t) it.get_group(0);
                const int64_t b = (int64_t) it.get_group(1) * SG + (int64_t) sg.get_group_linear_id();
                const int64_t n_bid = steps[t * kStepCount + kStepNBid];
                if (b > n_bid || b >= reach) return;   // uniform over the sub-group
                const int lane = (int) sg.get_local_linear_id();
                float score = 0.0f;
                if (b < n_bid) {
                    float k[PER];
                    for (int i = 0; i < PER; ++i) k[i] = pooled[b * D + (int64_t) lane * PER + i];
                    for (int h = 0; h < H; ++h) {
                        const float* qh = q + (t * H + h) * D + (int64_t) lane * PER;
                        float d = 0.0f;
                        for (int i = 0; i < PER; ++i) d += qh[i] * k[i];
                        d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                        score += (d > 0.0f ? d : 0.0f) * w[t * H + h];
                    }
                }
                if (lane == 0) scores[t * max_blocks + b] = score;
            });
        sync_if_needed(stream, event, "glm5_idx_scores");
    }
}

void glm5_latent_store(const float* kv, const int32_t* steps, int64_t n_tokens, int64_t rank, uint16_t* latent,
                       void* stream, const float* k_pe, int64_t rope_dim) {
    if (n_tokens <= 0 || rank <= 0) return;
    if (rope_dim < 0 || (rope_dim > 0 && k_pe == nullptr))
        throw core::DeviceError("glm5_latent_store: invalid rope_dim");
    const int64_t row_dim = rank + rope_dim;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) (n_tokens * row_dim)), [=](sycl::id<1> id) {
        const int64_t t = (int64_t) id[0] / row_dim, l = (int64_t) id[0] % row_dim;
        const int32_t pos = steps[t * kStepCount + kStepPos];
        if (pos < 0) return;
        const float v = l < rank ? kv[t * rank + l] : k_pe[t * rope_dim + (l - rank)];
        latent[(int64_t) pos * row_dim + l] = f16_from_f32(v);
    });
    sync_if_needed(stream, event, "glm5_latent_store");
}

namespace {
// Fixed per-device Split-KV scratch for glm5_mla_attn decode windows (allocated once, never reallocated so captured
// SYCL graphs always hold valid pointers): up to kMlaMaxSplitRows = 1024 (t, h, split) partials (~2.01 MiB).
constexpr int64_t kMlaMaxSplitRows = 1024;
constexpr int kMlaMaxSplits = 32;
struct MlaSplitScratch {
    float* o = nullptr;    // [kMlaMaxSplitRows][512]
    float* ml = nullptr;   // [kMlaMaxSplitRows][2]
};

MlaSplitScratch mla_split_scratch(const sycl::queue& q_dev) {
    static core::PerDevice<MlaSplitScratch> per_device;
    const sycl::device dev = q_dev.get_device();
    return per_device.get(dev, [&q_dev] {
        MlaSplitScratch s;
        const sycl::context ctx = q_dev.get_context();
        const sycl::device d = q_dev.get_device();
        s.o = sycl::malloc_device<float>((size_t) kMlaMaxSplitRows * 512, d, ctx);
        s.ml = sycl::malloc_device<float>((size_t) kMlaMaxSplitRows * 2, d, ctx);
        if (s.o == nullptr || s.ml == nullptr) {
            if (s.o != nullptr) sycl::free(s.o, ctx);
            if (s.ml != nullptr) sycl::free(s.ml, ctx);
            s.o = nullptr;
            s.ml = nullptr;
        }
        return s;
    });
}

sycl::event launch_mla_merge(sycl::queue& q_dev, const float* split_o, const float* split_ml, int64_t n_th,
                             int n_splits, float* out) {
    constexpr int L = 512, WG = 256;
    return q_dev.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> s_w(sycl::range<1>((size_t) n_splits), hd);
        sycl::local_accessor<float, 1> s_inv(sycl::range<1>(1), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_th * WG, WG), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int64_t th = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* ml = split_ml + th * n_splits * 2;
            if (lid == 0) {
                float mx = -INFINITY;
                for (int sp = 0; sp < n_splits; ++sp) {
                    if (ml[(size_t) sp * 2 + 1] > 0.0f) mx = sycl::fmax(mx, ml[(size_t) sp * 2]);
                }
                float sum = 0.0f;
                for (int sp = 0; sp < n_splits; ++sp) {
                    const float l = ml[(size_t) sp * 2 + 1];
                    const float w = (l > 0.0f && mx > -INFINITY) ? sycl::exp(ml[(size_t) sp * 2] - mx) : 0.0f;
                    s_w[sp] = w;
                    sum += l * w;
                }
                s_inv[0] = sum > 0.0f ? 1.0f / sum : 0.0f;
            }
            sycl::group_barrier(grp);
            const float inv = s_inv[0];
            float* oh = out + th * L;
            if (inv == 0.0f) {
                for (int d = lid; d < L; d += WG) oh[d] = 0.0f;
                return;
            }
            const float* base_o = split_o + th * n_splits * L;
            for (int d = lid; d < L; d += WG) {
                float acc = 0.0f;
                for (int sp = 0; sp < n_splits; ++sp) {
                    const float w = s_w[sp];
                    if (w != 0.0f) acc = sycl::fma(base_o[(size_t) sp * L + d], w, acc);
                }
                oh[d] = acc * inv;
            }
        });
    });
}

// Matrix-core online-softmax Flash-MLA (Intel Xe2 P=0, NVIDIA P=2, AMD RDNA WMMA P=3): 32 heads of one token hold
// their FP16 Q fragments in registers (zero s_q SLM reads during the loop) and share one BK=32 staging of FP16 latent
// cells in SLM (47.5 KiB total SLM < 48 KiB), cutting global latent reads, barriers and softmax passes in half.
template <int P, int ROPE, bool SPLIT>
struct MlaMmaKernel {
    using Ops = typename xe::attn::Path<P>::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int L = 512, ROW = L + ROPE, LD = ROW + 8, BK = 32, BH = 32;
    static constexpr int MR = BH / TM, KS = 4, NSG = MR * KS, WG = NSG * SG;
    static constexpr int PLD = 40, PART_LD = 16;
    static constexpr int K_PER = (ROW / TK) / KS;   // 8 for ROW=512, 9 for ROW=576
    static constexpr int N_PER = (L / KS) / TN;     // 128 / 16 = 8 output tiles per sub-group
    static_assert(TN == 16 && TK == 16 && WG == 256 && (ROW % (TK * KS) == 0), "MLA MMA tile invariants");

    const float* q;
    const float* q_pe;
    const uint16_t* latent;
    const int32_t* ids;
    const int32_t* steps;
    float* out;
    float* split_o;
    float* split_ml;
    int64_t cap;
    int64_t compact;
    int H;
    int KP;
    int n_splits;
    float scale;
    sycl::local_accessor<sycl::half, 1> s_kv;
    sycl::local_accessor<float, 1> s_part;
    sycl::local_accessor<sycl::half, 1> s_p;
    sycl::local_accessor<float, 1> s_state;   // [0..31] m, [32..63] l, [64..95] alpha, [96..127] eff_scale

    auto get(syclex::properties_tag) const {
        if constexpr (P == 0)
            return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                      syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
        else
            return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }

    void operator()(sycl::nd_item<1> it) const {
        if constexpr (xe::attn::built(P)) {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int sg_id = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int mr = sg_id / KS, ks = sg_id % KS;
            const int n_hg = H / BH;
            const int64_t wg_id = (int64_t) it.get_group(0);
            const int sp = SPLIT ? (int) (wg_id % n_splits) : 0;
            const int64_t thg = SPLIT ? wg_id / n_splits : wg_id;
            const int64_t t = thg / n_hg;
            const int h0 = (int) (thg % n_hg) * BH;

            const int32_t pos = steps[t * kStepCount + kStepPos];
            const int64_t chosen = ids == nullptr ? sycl::min<int64_t>(pos >= 0 ? (int64_t) pos + 1 : 0, cap)
                                                  : sycl::min<int64_t>(steps[t * kStepCount + kStepWidth], cap);
            const int64_t tail0 = KP > 0 && pos >= 0 ? (int64_t) ((pos + 1) / KP) * KP : 0;
            const int64_t width = chosen + (KP > 0 && pos >= 0 ? (int64_t) pos + 1 - tail0 : 0);

            int64_t j_begin = 0, j_end = width;
            if constexpr (SPLIT) {
                const int64_t chunk = ((width + n_splits - 1) / n_splits + 31) & ~int64_t{31};
                j_begin = (int64_t) sp * chunk;
                j_end = sycl::min<int64_t>(width, j_begin + chunk);
                if (width <= 0 || j_begin >= j_end) {
                    if (lid < BH) {
                        const int64_t idx = ((t * H + h0 + lid) * n_splits + sp) * 2;
                        split_ml[idx] = -INFINITY;
                        split_ml[idx + 1] = 0.0f;
                    }
                    return;
                }
            } else if (width <= 0) {
                for (int idx = lid; idx < BH * L; idx += WG)
                    out[(t * H + h0 + (idx / L)) * L + (idx % L)] = 0.0f;
                return;
            }

            // Stage Q (+ Q_pe) for the 32 heads into s_kv temporarily with per-head dynamic max normalization, then
            // keep each sub-group's K_PER fragments permanently in registers so s_kv holds BK=32 latent cells.
            const int r_row = lid >> 3;
            const int lane8 = lid & 7;
            const float* qh = q + (t * H + h0 + r_row) * L;
            const float* qph = ROPE > 0 ? q_pe + (t * H + h0 + r_row) * ROPE : nullptr;
            float qm = 0.0f;
            for (int d = lane8; d < L; d += 8) qm = sycl::fmax(qm, sycl::fabs(qh[d]));
            if constexpr (ROPE > 0)
                for (int d = lane8; d < ROPE; d += 8) qm = sycl::fmax(qm, sycl::fabs(qph[d]));
            for (int o = 4; o > 0; o >>= 1) qm = sycl::fmax(qm, sycl::permute_group_by_xor(sg, qm, o));
            const float inv_q = qm > 0.0f ? 1.0f / qm : 0.0f;
            if (lane8 == 0) {
                s_state[r_row] = -INFINITY;
                s_state[32 + r_row] = 0.0f;
                s_state[64 + r_row] = 1.0f;
                s_state[96 + r_row] = scale * qm;
            }
            for (int d = lane8; d < L; d += 8) s_kv[(size_t) r_row * LD + d] = sycl::half(qh[d] * inv_q);
            if constexpr (ROPE > 0)
                for (int d = lane8; d < ROPE; d += 8) s_kv[(size_t) r_row * LD + L + d] = sycl::half(qph[d] * inv_q);
            sycl::group_barrier(grp);

            const int32_t* sel = ids != nullptr ? ids + t * cap : nullptr;
            auto cell = [&](int64_t j) -> int64_t {
                if (compact > 0) return t * compact + j;
                if (sel == nullptr) return j;
                return j < chosen ? (int64_t) sel[j] : tail0 + (j - chosen);
            };

            constexpr int Q4 = ROW / 8;
            auto* s_kv_raw = s_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
            const size_t part_base = (size_t) sg_id * TM * PART_LD;
            const int c0 = lane8 * 2, c1 = c0 + 1;
            const int mr_r = r_row / TM, ri_r = r_row % TM;
            const float esc = s_state[96 + r_row];
            const int k_start = ks * (K_PER * TK);

#if STRATA_NV_MMA
            if constexpr (P == 2) {
                uint32_t q_ptx[K_PER][4];
#pragma unroll
                for (int kk = 0; kk < K_PER; ++kk)
                    xe::nv::ldsm4(q_ptx[kk],
                                  xe::nv::smem_addr(s_kv_raw + (size_t) (mr * 16 + (lane & 15)) * LD +
                                                    (size_t) (k_start + kk * 16 + (lane >> 4) * 8)));
                sycl::group_barrier(grp);

                float o_ptx[N_PER * 2][4] = {};
                const int gid = lane >> 2, tig = lane & 3;
                auto* s_p_raw = s_p.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int64_t j0 = j_begin; j0 < j_end; j0 += BK) {
                    const int cnt = (int) sycl::min<int64_t>(BK, j_end - j0);
                    for (int idx = lid; idx < BK * Q4; idx += WG) {
                        const int k = idx / Q4, q4 = idx % Q4;
                        auto* dst4 = reinterpret_cast<xe::attn::u32x4*>(s_kv_raw + (size_t) k * LD);
                        if (k < cnt) {
                            const auto* src4 = reinterpret_cast<const xe::attn::u32x4*>(latent + cell(j0 + k) * ROW);
                            dst4[q4] = src4[q4];
                        } else {
                            dst4[q4] = xe::attn::u32x4{0u, 0u, 0u, 0u};
                        }
                    }
                    sycl::group_barrier(grp);

                    float qk0[4] = {}, qk1[4] = {}, qk2[4] = {}, qk3[4] = {};
#pragma unroll
                    for (int kk = 0; kk < K_PER; ++kk) {
                        uint32_t bf0[4], bf1[4];
                        const int k_col = k_start + kk * 16 + ((lane >> 3) & 1) * 8;
                        const int k_row = (lane >> 4) * 8 + (lane & 7);
                        xe::nv::ldsm4(bf0, xe::nv::smem_addr(s_kv_raw + (size_t) k_row * LD + (size_t) k_col));
                        xe::nv::ldsm4(bf1, xe::nv::smem_addr(s_kv_raw + (size_t) (16 + k_row) * LD + (size_t) k_col));
                        xe::nv::mma_f16<false>(qk0, q_ptx[kk], bf0[0], bf0[1]);
                        xe::nv::mma_f16<false>(qk1, q_ptx[kk], bf0[2], bf0[3]);
                        xe::nv::mma_f16<false>(qk2, q_ptx[kk], bf1[0], bf1[1]);
                        xe::nv::mma_f16<false>(qk3, q_ptx[kk], bf1[2], bf1[3]);
                    }

                    s_part[part_base + (size_t) gid * PART_LD + 2 * tig] = qk0[0];
                    s_part[part_base + (size_t) gid * PART_LD + 2 * tig + 1] = qk0[1];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 2 * tig] = qk0[2];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 2 * tig + 1] = qk0[3];
                    s_part[part_base + (size_t) gid * PART_LD + 8 + 2 * tig] = qk1[0];
                    s_part[part_base + (size_t) gid * PART_LD + 8 + 2 * tig + 1] = qk1[1];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 8 + 2 * tig] = qk1[2];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 8 + 2 * tig + 1] = qk1[3];
                    sycl::group_barrier(grp);
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int s = 0; s < KS; ++s) {
                        const size_t off = (size_t) (mr_r * KS + s) * TM * PART_LD + (size_t) ri_r * PART_LD;
                        s0 += s_part[off + c0];
                        s1 += s_part[off + c1];
                    }
                    sycl::group_barrier(grp);
                    s_part[part_base + (size_t) gid * PART_LD + 2 * tig] = qk2[0];
                    s_part[part_base + (size_t) gid * PART_LD + 2 * tig + 1] = qk2[1];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 2 * tig] = qk2[2];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 2 * tig + 1] = qk2[3];
                    s_part[part_base + (size_t) gid * PART_LD + 8 + 2 * tig] = qk3[0];
                    s_part[part_base + (size_t) gid * PART_LD + 8 + 2 * tig + 1] = qk3[1];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 8 + 2 * tig] = qk3[2];
                    s_part[part_base + (size_t) (gid + 8) * PART_LD + 8 + 2 * tig + 1] = qk3[3];
                    sycl::group_barrier(grp);
                    float s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                    for (int s = 0; s < KS; ++s) {
                        const size_t off = (size_t) (mr_r * KS + s) * TM * PART_LD + (size_t) ri_r * PART_LD;
                        s2 += s_part[off + c0];
                        s3 += s_part[off + c1];
                    }

                    s0 = c0 < cnt ? s0 * esc : -INFINITY;
                    s1 = c1 < cnt ? s1 * esc : -INFINITY;
                    s2 = (16 + c0) < cnt ? s2 * esc : -INFINITY;
                    s3 = (16 + c1) < cnt ? s3 * esc : -INFINITY;
                    float mb = sycl::fmax(sycl::fmax(s0, s1), sycl::fmax(s2, s3));
                    for (int o = 4; o > 0; o >>= 1) mb = sycl::fmax(mb, sycl::permute_group_by_xor(sg, mb, o));
                    const float m_old = s_state[r_row];
                    const float m_new = sycl::fmax(m_old, mb);
                    const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? sycl::exp(m_old - m_new) : 0.0f;
                    const float p0 = (c0 < cnt && m_new > -INFINITY) ? sycl::exp(s0 - m_new) : 0.0f;
                    const float p1 = (c1 < cnt && m_new > -INFINITY) ? sycl::exp(s1 - m_new) : 0.0f;
                    const float p2 = ((16 + c0) < cnt && m_new > -INFINITY) ? sycl::exp(s2 - m_new) : 0.0f;
                    const float p3 = ((16 + c1) < cnt && m_new > -INFINITY) ? sycl::exp(s3 - m_new) : 0.0f;
                    float lb = (p0 + p1) + (p2 + p3);
                    for (int o = 4; o > 0; o >>= 1) lb += sycl::permute_group_by_xor(sg, lb, o);
                    s_p[(size_t) r_row * PLD + c0] = sycl::half(p0);
                    s_p[(size_t) r_row * PLD + c1] = sycl::half(p1);
                    s_p[(size_t) r_row * PLD + 16 + c0] = sycl::half(p2);
                    s_p[(size_t) r_row * PLD + 16 + c1] = sycl::half(p3);
                    if (lane8 == 0) {
                        s_state[r_row] = m_new;
                        s_state[32 + r_row] = s_state[32 + r_row] * alpha + lb;
                        s_state[64 + r_row] = alpha;
                    }
                    sycl::group_barrier(grp);

                    if (j0 > j_begin) {
                        const float a_lo = s_state[64 + mr * 16 + gid];
                        const float a_hi = s_state[64 + mr * 16 + gid + 8];
                        if (a_lo != 1.0f) {
#pragma unroll
                            for (int j = 0; j < N_PER * 2; ++j) {
                                o_ptx[j][0] *= a_lo;
                                o_ptx[j][1] *= a_lo;
                            }
                        }
                        if (a_hi != 1.0f) {
#pragma unroll
                            for (int j = 0; j < N_PER * 2; ++j) {
                                o_ptx[j][2] *= a_hi;
                                o_ptx[j][3] *= a_hi;
                            }
                        }
                    }

                    uint32_t pf0[4], pf1[4];
                    xe::nv::ldsm4(pf0,
                                  xe::nv::smem_addr(s_p_raw + (size_t) (mr * 16 + (lane & 15)) * PLD + (lane >> 4) * 8));
                    xe::nv::ldsm4(pf1, xe::nv::smem_addr(s_p_raw + (size_t) (mr * 16 + (lane & 15)) * PLD + 16 +
                                                         (lane >> 4) * 8));
                    const int col0 = ks * 128;
#pragma unroll
                    for (int n = 0; n < N_PER; ++n) {
                        uint32_t vf0[4], vf1[4];
                        const int vcol = col0 + n * 16 + (lane >> 4) * 8;
                        ldsm4_trans(vf0, xe::nv::smem_addr(s_kv_raw + (size_t) (lane & 15) * LD + (size_t) vcol));
                        ldsm4_trans(vf1, xe::nv::smem_addr(s_kv_raw + (size_t) (16 + (lane & 15)) * LD + (size_t) vcol));
                        xe::nv::mma_f16<false>(o_ptx[2 * n], pf0, vf0[0], vf0[1]);
                        xe::nv::mma_f16<false>(o_ptx[2 * n + 1], pf0, vf0[2], vf0[3]);
                        xe::nv::mma_f16<false>(o_ptx[2 * n], pf1, vf1[0], vf1[1]);
                        xe::nv::mma_f16<false>(o_ptx[2 * n + 1], pf1, vf1[2], vf1[3]);
                    }
                    sycl::group_barrier(grp);
                }

                const int col0 = ks * 128;
                const int r_lo = mr * 16 + gid;
                const int r_hi = r_lo + 8;
                const float inv_lo = s_state[32 + r_lo] > 0.0f ? 1.0f / s_state[32 + r_lo] : 0.0f;
                const float inv_hi = s_state[32 + r_hi] > 0.0f ? 1.0f / s_state[32 + r_hi] : 0.0f;
#pragma unroll
                for (int j = 0; j < N_PER * 2; ++j) {
                    const int d = col0 + j * 8 + 2 * tig;
                    if constexpr (SPLIT) {
                        split_o[((t * H + h0 + r_lo) * n_splits + sp) * L + d] = o_ptx[j][0];
                        split_o[((t * H + h0 + r_lo) * n_splits + sp) * L + d + 1] = o_ptx[j][1];
                        split_o[((t * H + h0 + r_hi) * n_splits + sp) * L + d] = o_ptx[j][2];
                        split_o[((t * H + h0 + r_hi) * n_splits + sp) * L + d + 1] = o_ptx[j][3];
                    } else {
                        out[(t * H + h0 + r_lo) * L + d] = o_ptx[j][0] * inv_lo;
                        out[(t * H + h0 + r_lo) * L + d + 1] = o_ptx[j][1] * inv_lo;
                        out[(t * H + h0 + r_hi) * L + d] = o_ptx[j][2] * inv_hi;
                        out[(t * H + h0 + r_hi) * L + d + 1] = o_ptx[j][3] * inv_hi;
                    }
                }
                if constexpr (SPLIT) {
                    if (ks == 0 && lane < 16) {
                        const int r = mr * 16 + lane;
                        const int64_t idx = ((t * H + h0 + r) * n_splits + sp) * 2;
                        split_ml[idx] = s_state[r];
                        split_ml[idx + 1] = s_state[32 + r];
                    }
                }
                return;
            }
#endif

            typename Ops::A q_frag[K_PER];
#pragma unroll
            for (int kk = 0; kk < K_PER; ++kk)
                Ops::load(sg, q_frag[kk], xe::attn::at(s_kv, (size_t) (mr * TM) * LD + (size_t) (k_start + kk * TK)),
                          LD);
            sycl::group_barrier(grp);

            typename Ops::C o_acc[N_PER];
#pragma unroll
            for (int n = 0; n < N_PER; ++n) Ops::zero(sg, o_acc[n]);

            for (int64_t j0 = j_begin; j0 < j_end; j0 += BK) {
                const int cnt = (int) sycl::min<int64_t>(BK, j_end - j0);
                for (int idx = lid; idx < BK * Q4; idx += WG) {
                    const int k = idx / Q4, q4 = idx % Q4;
                    auto* dst4 = reinterpret_cast<xe::attn::u32x4*>(s_kv_raw + (size_t) k * LD);
                    if (k < cnt) {
                        const auto* src4 = reinterpret_cast<const xe::attn::u32x4*>(latent + cell(j0 + k) * ROW);
                        dst4[q4] = src4[q4];
                    } else {
                        dst4[q4] = xe::attn::u32x4{0u, 0u, 0u, 0u};
                    }
                }
                sycl::group_barrier(grp);

                // QK^T for BK=32 (two 16-cell halves) reusing register-resident q_frag across both halves.
                typename Ops::C qk_c0, qk_c1;
                Ops::zero(sg, qk_c0);
                Ops::zero(sg, qk_c1);
#pragma unroll
                for (int kk = 0; kk < K_PER; ++kk) {
                    typename Ops::Bc bf0, bf1;
                    Ops::load(sg, bf0, xe::attn::at(s_kv, (size_t) k_start + (size_t) kk * TK), LD);
                    Ops::load(sg, bf1, xe::attn::at(s_kv, (size_t) 16 * LD + (size_t) k_start + (size_t) kk * TK), LD);
                    Ops::mad(sg, qk_c0, q_frag[kk], bf0);
                    Ops::mad(sg, qk_c1, q_frag[kk], bf1);
                }

                // Sum KS=4 split-K partials for cols 0..15, then cols 16..31 through the 8 KiB s_part buffer.
                Ops::store(sg, qk_c0, xe::attn::at(s_part, part_base), PART_LD);
                sycl::group_barrier(grp);
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int s = 0; s < KS; ++s) {
                    const size_t off = (size_t) (mr_r * KS + s) * TM * PART_LD + (size_t) ri_r * PART_LD;
                    s0 += s_part[off + c0];
                    s1 += s_part[off + c1];
                }
                sycl::group_barrier(grp);
                Ops::store(sg, qk_c1, xe::attn::at(s_part, part_base), PART_LD);
                sycl::group_barrier(grp);
                float s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                for (int s = 0; s < KS; ++s) {
                    const size_t off = (size_t) (mr_r * KS + s) * TM * PART_LD + (size_t) ri_r * PART_LD;
                    s2 += s_part[off + c0];
                    s3 += s_part[off + c1];
                }

                // Online softmax over 32 cells: 8 lanes per head row (all within one sub-group for SG >= 16).
                s0 = c0 < cnt ? s0 * esc : -INFINITY;
                s1 = c1 < cnt ? s1 * esc : -INFINITY;
                s2 = (16 + c0) < cnt ? s2 * esc : -INFINITY;
                s3 = (16 + c1) < cnt ? s3 * esc : -INFINITY;
                float mb = sycl::fmax(sycl::fmax(s0, s1), sycl::fmax(s2, s3));
                for (int o = 4; o > 0; o >>= 1) mb = sycl::fmax(mb, sycl::permute_group_by_xor(sg, mb, o));
                const float m_old = s_state[r_row];
                const float m_new = sycl::fmax(m_old, mb);
                const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? sycl::exp(m_old - m_new) : 0.0f;
                const float p0 = (c0 < cnt && m_new > -INFINITY) ? sycl::exp(s0 - m_new) : 0.0f;
                const float p1 = (c1 < cnt && m_new > -INFINITY) ? sycl::exp(s1 - m_new) : 0.0f;
                const float p2 = ((16 + c0) < cnt && m_new > -INFINITY) ? sycl::exp(s2 - m_new) : 0.0f;
                const float p3 = ((16 + c1) < cnt && m_new > -INFINITY) ? sycl::exp(s3 - m_new) : 0.0f;
                float lb = (p0 + p1) + (p2 + p3);
                for (int o = 4; o > 0; o >>= 1) lb += sycl::permute_group_by_xor(sg, lb, o);
                s_p[(size_t) r_row * PLD + c0] = sycl::half(p0);
                s_p[(size_t) r_row * PLD + c1] = sycl::half(p1);
                s_p[(size_t) r_row * PLD + 16 + c0] = sycl::half(p2);
                s_p[(size_t) r_row * PLD + 16 + c1] = sycl::half(p3);
                if (lane8 == 0) {
                    s_state[r_row] = m_new;
                    s_state[32 + r_row] = s_state[32 + r_row] * alpha + lb;
                    s_state[64 + r_row] = alpha;
                }
                sycl::group_barrier(grp);

                // Rescale previous O accumulators when running max rose.
                if (j0 > j_begin) {
                    if constexpr (P == 3) {
#if STRATA_AMD_WMMA
                        const int hi = xe::wmma::half_of(sg);
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float a = s_state[64 + mr * TM + xe::wmma::row_of(hi, e)];
                            if (a != 1.0f)
#pragma unroll
                                for (int n = 0; n < N_PER; ++n) o_acc[n].v[e] *= a;
                        }
#endif
                    } else {
                        bool need = false;
                        for (int i = 0; i < TM; ++i) need = need || (s_state[64 + mr * TM + i] != 1.0f);
                        if (need) {
                            for (int n = 0; n < N_PER; ++n) {
                                Ops::store(sg, o_acc[n], xe::attn::at(s_part, part_base), PART_LD);
                                sycl::group_barrier(sg);
                                for (int idx = lane; idx < TM * TN; idx += SG) {
                                    const int ri = idx >> 4, ci = idx & 15;
                                    s_part[part_base + (size_t) ri * PART_LD + ci] *= s_state[64 + mr * TM + ri];
                                }
                                sycl::group_barrier(sg);
                                Ops::load_acc(sg, o_acc[n], xe::attn::at(s_part, part_base), PART_LD);
                                sycl::group_barrier(sg);
                            }
                        }
                    }
                }

                // P @ V over BK=32 (two 16-cell halves back-to-back) split along N=512 across KS=4 sub-groups.
                typename Ops::A pf0, pf1;
                Ops::load(sg, pf0, xe::attn::at(s_p, (size_t) (mr * TM) * PLD), PLD);
                Ops::load(sg, pf1, xe::attn::at(s_p, (size_t) (mr * TM) * PLD + 16), PLD);
                const int col0 = ks * 128;
#pragma unroll
                for (int n = 0; n < N_PER; ++n) {
                    typename Ops::Br vf0, vf1;
                    Ops::load(sg, vf0, xe::attn::at(s_kv, (size_t) col0 + (size_t) n * TN), LD);
                    Ops::load(sg, vf1, xe::attn::at(s_kv, (size_t) 16 * LD + (size_t) col0 + (size_t) n * TN), LD);
                    Ops::mad(sg, o_acc[n], pf0, vf0);
                    Ops::mad(sg, o_acc[n], pf1, vf1);
                }
                sycl::group_barrier(grp);
            }

            // Write normalized output (or split partials + (m, l)).
            const int col0 = ks * 128;
            for (int n = 0; n < N_PER; ++n) {
                Ops::store(sg, o_acc[n], xe::attn::at(s_part, part_base), PART_LD);
                sycl::group_barrier(sg);
                for (int idx = lane; idx < TM * TN; idx += SG) {
                    const int ri = idx >> 4, ci = idx & 15;
                    const int r = mr * TM + ri;
                    const int d = col0 + n * TN + ci;
                    const float v = s_part[part_base + (size_t) ri * PART_LD + ci];
                    if constexpr (SPLIT) {
                        split_o[((t * H + h0 + r) * n_splits + sp) * L + d] = v;
                    } else {
                        const float l_val = s_state[32 + r];
                        out[(t * H + h0 + r) * L + d] = l_val > 0.0f ? v / l_val : 0.0f;
                    }
                }
                sycl::group_barrier(sg);
            }
            if constexpr (SPLIT) {
                if (ks == 0 && lane < TM) {
                    const int r = mr * TM + lane;
                    const int64_t idx = ((t * H + h0 + r) * n_splits + sp) * 2;
                    split_ml[idx] = s_state[r];
                    split_ml[idx + 1] = s_state[32 + r];
                }
            }
        }
    }
};

template <int P, int ROPE, bool SPLIT>
sycl::event launch_mla_mma(sycl::queue& q_dev, const float* q, const uint16_t* latent, const int32_t* ids, int64_t cap,
                           const int32_t* steps, int H, float scale, int64_t n_tokens, float* out, int KP,
                           int64_t compact, const float* q_pe, int n_splits, MlaSplitScratch scr) {
    using K = MlaMmaKernel<P, ROPE, SPLIT>;
    const int64_t n_wgs = n_tokens * (H / K::BH) * n_splits;
    return q_dev.submit([&](sycl::handler& hd) {
        K kern{q,
               q_pe,
               latent,
               ids,
               steps,
               out,
               scr.o,
               scr.ml,
               cap,
               compact,
               H,
               KP,
               n_splits,
               scale,
               sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::BK * K::LD), hd),
               sycl::local_accessor<float, 1>(sycl::range<1>((size_t) K::NSG * K::TM * K::PART_LD), hd),
               sycl::local_accessor<sycl::half, 1>(sycl::range<1>((size_t) K::BH * K::PLD), hd),
               sycl::local_accessor<float, 1>(sycl::range<1>(128), hd)};
        hd.parallel_for(sycl::nd_range<1>((size_t) n_wgs * K::WG, K::WG), kern);
    });
}

// Shared-KV online-softmax multi-head SIMT Flash-MLA: up to 8 heads share one single-pass SLM staging of BK=16 FP16
// cells (zero SLM bank conflicts via half2), exact FP32 Q, works on every device and arbitrary H (including H=4).
template <int ROPE, bool SPLIT>
sycl::event launch_mla_simt(sycl::queue& q_dev, const float* q, const uint16_t* latent, const int32_t* ids, int64_t cap,
                            const int32_t* steps, int H, float scale, int64_t n_tokens, float* out, int KP,
                            int64_t compact, const float* q_pe, int n_splits, MlaSplitScratch scr) {
    constexpr int L = 512, ROW = L + ROPE, WG = 256, NSG = WG / WARP, BK = 16;
    constexpr int Q4 = ROW / 8;
    const int n_hg = (H + NSG - 1) / NSG;
    const int64_t n_wgs = n_tokens * n_hg * n_splits;
    return q_dev.submit([&](sycl::handler& hd) {
        sycl::local_accessor<sycl::half, 1> s_kv(sycl::range<1>((size_t) BK * ROW), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_wgs * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const auto grp = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const int64_t wg_id = (int64_t) it.get_group(0);
            const int sp = SPLIT ? (int) (wg_id % n_splits) : 0;
            const int64_t thg = SPLIT ? wg_id / n_splits : wg_id;
            const int64_t t = thg / n_hg;
            const int h0 = (int) (thg % n_hg) * NSG;
            const int h = h0 + warp;
            const bool active_h = h < H;
            const int64_t th = t * H + h;

            const int32_t pos = steps[t * kStepCount + kStepPos];
            const int64_t chosen = ids == nullptr ? sycl::min<int64_t>(pos >= 0 ? (int64_t) pos + 1 : 0, cap)
                                                  : sycl::min<int64_t>(steps[t * kStepCount + kStepWidth], cap);
            const int64_t tail0 = KP > 0 && pos >= 0 ? (int64_t) ((pos + 1) / KP) * KP : 0;
            const int64_t width = chosen + (KP > 0 && pos >= 0 ? (int64_t) pos + 1 - tail0 : 0);

            int64_t j_begin = 0, j_end = width;
            if constexpr (SPLIT) {
                const int64_t chunk = ((width + n_splits - 1) / n_splits + 15) & ~int64_t{15};
                j_begin = (int64_t) sp * chunk;
                j_end = sycl::min<int64_t>(width, j_begin + chunk);
                if (width <= 0 || j_begin >= j_end) {
                    if (active_h && lane == 0) {
                        const int64_t idx = (th * n_splits + sp) * 2;
                        scr.ml[idx] = -INFINITY;
                        scr.ml[idx + 1] = 0.0f;
                    }
                    return;
                }
            } else if (width <= 0) {
                if (active_h) {
                    float* oh = out + th * L;
                    for (int i = 0; i < 8; ++i) {
                        oh[64 * i + 2 * lane] = 0.0f;
                        oh[64 * i + 2 * lane + 1] = 0.0f;
                    }
                }
                return;
            }

            float qr[16] = {};
            float qpr[2] = {};
            float acc[16] = {};
            if (active_h) {
                const float* qh = q + th * L;
                for (int i = 0; i < 8; ++i) {
                    qr[(size_t) i * 2] = qh[(size_t) i * 64 + (size_t) lane * 2];
                    qr[(size_t) i * 2 + 1] = qh[(size_t) i * 64 + (size_t) lane * 2 + 1];
                }
                if constexpr (ROPE > 0) {
                    const float* qph = q_pe + th * ROPE;
                    qpr[0] = qph[(size_t) lane * 2];
                    qpr[1] = qph[(size_t) lane * 2 + 1];
                }
            }

            const int32_t* sel = ids != nullptr ? ids + t * cap : nullptr;
            auto cell = [&](int64_t j) -> int64_t {
                if (compact > 0) return t * compact + j;
                if (sel == nullptr) return j;
                return j < chosen ? (int64_t) sel[j] : tail0 + (j - chosen);
            };

            float m = -INFINITY, l_sum = 0.0f;
            auto* s_kv_raw = s_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
            for (int64_t j0 = j_begin; j0 < j_end; j0 += BK) {
                const int cnt = (int) sycl::min<int64_t>(BK, j_end - j0);
                for (int idx = lid; idx < cnt * Q4; idx += WG) {
                    const int k = idx / Q4, q4 = idx % Q4;
                    const auto* src4 = reinterpret_cast<const xe::attn::u32x4*>(latent + cell(j0 + k) * ROW);
                    auto* dst4 = reinterpret_cast<xe::attn::u32x4*>(s_kv_raw + (size_t) k * ROW);
                    dst4[q4] = src4[q4];
                }
                sycl::group_barrier(grp);
                if (active_h) {
                    float sc[BK];
                    float mb = -INFINITY;
                    for (int k = 0; k < cnt; ++k) {
                        const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(s_kv_raw + (size_t) k * ROW);
                        float d = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const sycl::half2 h2 = kv_h2[(size_t) i * 32 + lane];
                            d = sycl::fma(qr[(size_t) i * 2], (float) h2.x(),
                                          sycl::fma(qr[(size_t) i * 2 + 1], (float) h2.y(), d));
                        }
                        if constexpr (ROPE > 0) {
                            const sycl::half2 r2 = kv_h2[256 + lane];
                            d = sycl::fma(qpr[0], (float) r2.x(), sycl::fma(qpr[1], (float) r2.y(), d));
                        }
                        const float s = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                        sc[k] = s;
                        mb = sycl::fmax(mb, s);
                    }
                    const float m_new = sycl::fmax(m, mb);
                    const float alpha = (m > -INFINITY && m_new > -INFINITY) ? sycl::exp(m - m_new) : 0.0f;
                    if (m_new > m && l_sum > 0.0f) {
#pragma unroll
                        for (int i = 0; i < 16; ++i) acc[i] *= alpha;
                    }
                    float lb = 0.0f;
                    for (int k = 0; k < cnt; ++k) {
                        const float p = m_new > -INFINITY ? sycl::exp(sc[k] - m_new) : 0.0f;
                        lb += p;
                        const auto* kv_h2 = reinterpret_cast<const sycl::half2*>(s_kv_raw + (size_t) k * ROW);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const sycl::half2 h2 = kv_h2[(size_t) i * 32 + lane];
                            acc[(size_t) i * 2] = sycl::fma(p, (float) h2.x(), acc[(size_t) i * 2]);
                            acc[(size_t) i * 2 + 1] = sycl::fma(p, (float) h2.y(), acc[(size_t) i * 2 + 1]);
                        }
                    }
                    l_sum = l_sum * alpha + lb;
                    m = m_new;
                }
                sycl::group_barrier(grp);
            }
            if (!active_h) return;
            if constexpr (SPLIT) {
                float* dst = scr.o + (th * n_splits + sp) * L;
                for (int i = 0; i < 8; ++i) {
                    dst[(size_t) i * 64 + (size_t) lane * 2] = acc[(size_t) i * 2];
                    dst[(size_t) i * 64 + (size_t) lane * 2 + 1] = acc[(size_t) i * 2 + 1];
                }
                if (lane == 0) {
                    const int64_t idx = (th * n_splits + sp) * 2;
                    scr.ml[idx] = m;
                    scr.ml[idx + 1] = l_sum;
                }
            } else {
                const float inv = l_sum > 0.0f ? 1.0f / l_sum : 0.0f;
                float* oh = out + th * L;
                for (int i = 0; i < 8; ++i) {
                    oh[(size_t) i * 64 + (size_t) lane * 2] = acc[(size_t) i * 2] * inv;
                    oh[(size_t) i * 64 + (size_t) lane * 2 + 1] = acc[(size_t) i * 2 + 1] * inv;
                }
            }
        });
    });
}

template <int ROPE>
sycl::event dispatch_mla_attn(sycl::queue& q_dev, const float* q, const uint16_t* latent, const int32_t* ids,
                              int64_t cap, const int32_t* steps, int H, float scale, int64_t n_tokens, float* out,
                              int KP, int64_t compact, const float* q_pe) {
    const sycl::device dev = q_dev.get_device();
    const int path = xe::attn::path(dev);
    const bool use_mma = (path == 0 || path == 2 || path == 3) && (H % 32 == 0) &&
                         dev.get_info<sycl::info::device::local_mem_size>() >= 49152;
    const int64_t n_hg = use_mma ? (H / 32) : ((H + 7) / 8);
    int n_splits = 1;
    MlaSplitScratch scr;
    if (cap >= 64 && n_tokens * n_hg < 64 && n_tokens * H * 2 <= kMlaMaxSplitRows) {
        scr = mla_split_scratch(q_dev);
        if (scr.o != nullptr && scr.ml != nullptr) {
            const int64_t max_sp_mem = kMlaMaxSplitRows / (n_tokens * H);
            const int64_t want = (64 + n_tokens * n_hg - 1) / (n_tokens * n_hg);
            int sp = 1;
            while ((int64_t) sp * 2 <= kMlaMaxSplits && (int64_t) sp * 2 <= max_sp_mem && sp < want) sp *= 2;
            n_splits = sp;
        }
    }
    if (use_mma) {
        if (n_splits > 1) {
            if (path == 0)
                launch_mla_mma<0, ROPE, true>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP, compact,
                                              q_pe, n_splits, scr);
            else if (path == 2)
                launch_mla_mma<2, ROPE, true>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP, compact,
                                              q_pe, n_splits, scr);
            else
                launch_mla_mma<3, ROPE, true>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP, compact,
                                              q_pe, n_splits, scr);
            return launch_mla_merge(q_dev, scr.o, scr.ml, n_tokens * H, n_splits, out);
        }
        if (path == 0)
            return launch_mla_mma<0, ROPE, false>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP,
                                                  compact, q_pe, 1, scr);
        if (path == 2)
            return launch_mla_mma<2, ROPE, false>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP,
                                                  compact, q_pe, 1, scr);
        return launch_mla_mma<3, ROPE, false>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP, compact,
                                              q_pe, 1, scr);
    }
    if (n_splits > 1) {
        launch_mla_simt<ROPE, true>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP, compact, q_pe,
                                    n_splits, scr);
        return launch_mla_merge(q_dev, scr.o, scr.ml, n_tokens * H, n_splits, out);
    }
    return launch_mla_simt<ROPE, false>(q_dev, q, latent, ids, cap, steps, H, scale, n_tokens, out, KP, compact, q_pe,
                                        1, scr);
}
}  // namespace

void glm5_mla_attn(const float* q, const uint16_t* latent, const int32_t* ids, int64_t cap, const int32_t* steps,
                   int n_heads, float scale, int64_t n_tokens, float* out, void* stream, int tail_kpool,
                   int64_t compact, const float* q_pe, int rope_dim) {
    if (n_tokens <= 0) return;
    if (n_heads <= 0 || cap <= 0 || n_tokens * n_heads > 0x7fffffff || tail_kpool < 0 || tail_kpool == 1 ||
        (rope_dim != 0 && rope_dim != 64) || (rope_dim > 0 && q_pe == nullptr))
        throw core::DeviceError("glm5_mla_attn: " + std::to_string(n_heads) + " heads, cap " + std::to_string(cap) +
                                ", tail pool " + std::to_string(tail_kpool) + ", rope " + std::to_string(rope_dim));
    auto& q_dev = queue_for(stream);
    const auto event = rope_dim == 64
                           ? dispatch_mla_attn<64>(q_dev, q, latent, ids, cap, steps, n_heads, scale, n_tokens, out,
                                                   tail_kpool, compact, q_pe)
                           : dispatch_mla_attn<0>(q_dev, q, latent, ids, cap, steps, n_heads, scale, n_tokens, out,
                                                  tail_kpool, compact, nullptr);
    sync_if_needed(stream, event, "glm5_mla_attn");
}

void glm5_latent_gather(const uint16_t* latent, const int32_t* ids, int64_t cap, const int32_t* steps,
                        int64_t n_tokens, int tail_kpool, int64_t stride, uint16_t* out, void* stream, int rope_dim) {
    constexpr int L = 512;
    if (n_tokens <= 0) return;
    const int64_t row_dim = L + rope_dim;
    if (cap <= 0 || stride < cap + (tail_kpool > 1 ? tail_kpool - 1 : 0) || tail_kpool < 0 || tail_kpool == 1 ||
        rope_dim < 0 || row_dim % 8 != 0)
        throw core::DeviceError("glm5_latent_gather: cap " + std::to_string(cap) + ", stride " + std::to_string(stride) +
                                ", rope " + std::to_string(rope_dim));
    const int KP = tail_kpool;
    const int64_t W = row_dim / 8;   // a work-item a 16-byte quarter-row (8 FP16 values)
    const auto event = for_rows_cols(queue_for(stream),
        n_tokens * stride, W, [=](int64_t row, int64_t q) {
            const int64_t t = row / stride, j = row % stride;
            const int32_t pos = steps[t * kStepCount + kStepPos];
            const int64_t chosen = ids == nullptr ? sycl::min<int64_t>(pos >= 0 ? (int64_t) pos + 1 : 0, cap)
                                                  : sycl::min<int64_t>(steps[t * kStepCount + kStepWidth], cap);
            const int64_t tail0 = KP > 0 && pos >= 0 ? (int64_t) ((pos + 1) / KP) * KP : 0;
            const int64_t width = chosen + (KP > 0 && pos >= 0 ? (int64_t) pos + 1 - tail0 : 0);
            if (j >= width) return;
            const int64_t c = ids == nullptr ? j : j < chosen ? (int64_t) ids[t * cap + j] : tail0 + (j - chosen);
            const auto* src = reinterpret_cast<const sycl::uint4*>(latent + c * row_dim);
            auto* dst = reinterpret_cast<sycl::uint4*>(out + (t * stride + j) * row_dim);
            dst[q] = src[q];
        });
    sync_if_needed(stream, event, "glm5_latent_gather");
}

void glm5_swiglu_clamp(const float* gate, const float* up, float* out, int64_t n, float limit, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const float gv = limit > 0.0f ? sycl::fmin(gate[i], limit) : gate[i];
        const float uv = limit > 0.0f ? sycl::clamp(up[i], -limit, limit) : up[i];
        out[i] = gv / (1.0f + sycl::exp(-gv)) * uv;
    });
    sync_if_needed(stream, event, "glm5_swiglu_clamp");
}

void glm5_rms_norm_strided(const float* x, const float* w, float* out, int64_t dim, int64_t in_stride,
                           int64_t n_tokens, float eps, void* stream) {
    if (n_tokens <= 0 || dim <= 0) return;
    const int64_t stride = in_stride > 0 ? in_stride : dim;
    constexpr int WG = 256;
    const auto event = queue_for(stream).parallel_for(
        sycl::nd_range<1>((size_t) n_tokens * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xt = x + t * stride;
            float* out_t = out + t * dim;
            float ss = 0.0f;
            for (int64_t d = lid; d < dim; d += WG) ss = sycl::fma(xt[d], xt[d], ss);
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss / (float) dim + eps);
            for (int64_t d = lid; d < dim; d += WG) out_t[d] = xt[d] * inv * w[d];
        });
    sync_if_needed(stream, event, "glm5_rms_norm_strided");
}

void glm5_gated_rms_norm(const float* x, const float* w, const float* gate_up, const float* gate_down, float* out,
                         int64_t dim, int64_t rank, int64_t in_stride, int64_t n_tokens, float eps, float scale,
                         bool add_to_out, void* stream) {
    if (n_tokens <= 0 || dim <= 0) return;
    if (rank <= 0 || rank > 64 || dim > 8192)
        throw core::DeviceError("glm5_gated_rms_norm: dim " + std::to_string(dim) + ", rank " + std::to_string(rank));
    const int64_t stride = in_stride > 0 ? in_stride : dim;
    constexpr int WG = 256, NSG = WG / WARP;
    const int R = (int) rank;
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> s_cur(sycl::range<1>((size_t) dim), hd);
        sycl::local_accessor<float, 1> s_h(sycl::range<1>((size_t) rank), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_tokens * WG, WG),
                        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const sycl::sub_group sg = it.get_sub_group();
            const int warp = (int) sg.get_group_linear_id(), lane = (int) sg.get_local_linear_id();
            const float* xt = x + t * stride;
            float ss = 0.0f;
            for (int64_t d = lid; d < dim; d += WG) ss = sycl::fma(xt[d], xt[d], ss);
            ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss / (float) dim + eps);
            for (int64_t d = lid; d < dim; d += WG) s_cur[d] = xt[d] * inv * w[d];
            sycl::group_barrier(it.get_group());
            for (int r = warp; r < R; r += NSG) {
                const float* gu = gate_up + (int64_t) r * dim;
                float acc = 0.0f;
                for (int64_t d = lane; d < dim; d += WARP) acc = sycl::fma(gu[d], s_cur[d], acc);
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) s_h[r] = acc * sigmoid(acc);
            }
            sycl::group_barrier(it.get_group());
            float* out_t = out + t * dim;
            for (int64_t d = lid; d < dim; d += WG) {
                const float* gd = gate_down + d * R;
                float acc = 0.0f;
                for (int r = 0; r < R; ++r) acc = sycl::fma(gd[r], s_h[r], acc);
                const float v = s_cur[d] * sigmoid(acc) * scale;
                if (add_to_out) out_t[d] += v;
                else out_t[d] = v;
            }
        });
    });
    sync_if_needed(stream, event, "glm5_gated_rms_norm");
}

void glm5_silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const float v = x[i];
        x[i] = v * sigmoid(v);
    });
    sync_if_needed(stream, event, "glm5_silu_inplace");
}

void glm5_sigmoid_gate_mul(const float* x, const float* gate, float* out, int64_t n, float scale, bool add_to_out,
                           void* stream) {
    if (n <= 0) return;
    const auto event = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const float v = x[i] * sigmoid(gate[i]) * scale;
        if (add_to_out) out[i] += v;
        else out[i] = v;
    });
    sync_if_needed(stream, event, "glm5_sigmoid_gate_mul");
}

void glm5_mla_split_rope_q(const float* q, const int32_t* steps, int64_t n_tokens, int64_t n_heads, int64_t qk_nope,
                           int64_t qk_rope, const RopeScaling& rope, float* q_nope_T, float* q_pe, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    if (qk_nope <= 0 || qk_rope <= 0 || (qk_rope & 1) != 0)
        throw core::DeviceError("glm5_mla_split_rope_q: invalid qk_nope/qk_rope");
    const int64_t qk_tot = qk_nope + qk_rope;
    const int64_t half = qk_rope / 2;
    const bool scaled = rope.type != RopeScalingType::None;
    const RopeKernelArgs rargs = rope.kernel_args((int) qk_rope);
    const float base = (float) rope.freq_base;
    const float inv_r = -2.0f / (float) qk_rope;
    const auto event = for_rows_cols(queue_for(stream), n_tokens * n_heads, qk_nope + half,
        [=](int64_t row, int64_t col) {
            const int64_t t = row / n_heads, h = row % n_heads;
            const float* src = q + row * qk_tot;
            if (col < qk_nope) {
                q_nope_T[(h * n_tokens + t) * qk_nope + col] = src[col];
                return;
            }
            const int p = (int) (col - qk_nope);
            const int32_t pos = steps[t * kStepCount + kStepPos];
            const float theta = (pos > 0 ? (float) pos : 0.0f) * sycl::pow(base, inv_r * (float) p);
            float c = 1.0f, s = 0.0f;
            rope_cos_sin(theta, scaled, rargs, p, c, s);
            const float x0 = src[qk_nope + (int64_t) p * 2], x1 = src[qk_nope + (int64_t) p * 2 + 1];
            float* dst = q_pe + row * qk_rope;
            dst[(size_t) p * 2] = x0 * c - x1 * s;
            dst[(size_t) p * 2 + 1] = x0 * s + x1 * c;
        });
    sync_if_needed(stream, event, "glm5_mla_split_rope_q");
}

void glm5_mla_rope_k_pe(const float* kv_raw, const int32_t* steps, int64_t n_tokens, int64_t kv_rank, int64_t qk_rope,
                        const RopeScaling& rope, float* k_pe, void* stream) {
    if (n_tokens <= 0) return;
    if (kv_rank <= 0 || qk_rope <= 0 || (qk_rope & 1) != 0)
        throw core::DeviceError("glm5_mla_rope_k_pe: invalid kv_rank/qk_rope");
    const int64_t stride = kv_rank + qk_rope;
    const int64_t half = qk_rope / 2;
    const bool scaled = rope.type != RopeScalingType::None;
    const RopeKernelArgs rargs = rope.kernel_args((int) qk_rope);
    const float base = (float) rope.freq_base;
    const float inv_r = -2.0f / (float) qk_rope;
    const auto event = for_rows_cols(queue_for(stream), n_tokens, half,
        [=](int64_t t, int64_t p) {
            const int32_t pos = steps[t * kStepCount + kStepPos];
            const float theta = (pos > 0 ? (float) pos : 0.0f) * sycl::pow(base, inv_r * (float) p);
            float c = 1.0f, s = 0.0f;
            rope_cos_sin(theta, scaled, rargs, (int) p, c, s);
            const float* src = kv_raw + t * stride + kv_rank;
            const float x0 = src[2 * p], x1 = src[2 * p + 1];
            float* dst = k_pe + t * qk_rope;
            dst[2 * p] = x0 * c - x1 * s;
            dst[2 * p + 1] = x0 * s + x1 * c;
        });
    sync_if_needed(stream, event, "glm5_mla_rope_k_pe");
}

void glm5_idx_append_rms_rope(const float* k_raw, const float* k_norm, float eps, const int32_t* steps,
                              int64_t n_tokens, int64_t rope_dim, const RopeScaling& rope, float* pooled,
                              void* stream) {
    constexpr int D = 128;
    if (n_tokens <= 0) return;
    if (rope_dim < 0 || rope_dim > D || (rope_dim & 1) != 0)
        throw core::DeviceError("glm5_idx_append_rms_rope: invalid rope_dim");
    const int half = (int) (rope_dim / 2);
    const bool scaled = rope.type != RopeScalingType::None;
    const RopeKernelArgs rargs = rope_dim > 0 ? rope.kernel_args((int) rope_dim) : RopeKernelArgs{};
    const float base = (float) rope.freq_base;
    const float inv_r = rope_dim > 0 ? -2.0f / (float) rope_dim : 0.0f;
    const auto event = queue_for(stream).submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> sm(sycl::range<1>(D), hd);
        hd.parallel_for(sycl::nd_range<1>((size_t) n_tokens * D, D), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int c = (int) it.get_local_id(0);
            const float x = k_raw[t * D + c];
            const float ss = sycl::reduce_over_group(it.get_group(), x * x, sycl::plus<float>());
            sm[c] = x * sycl::rsqrt(ss / (float) D + eps) * k_norm[c];
            sycl::group_barrier(it.get_group());
            const int32_t pos = steps[t * kStepCount + kStepPos];
            if (pos < 0) return;
            float* dst = pooled + (int64_t) pos * D;
            if (c < half) {
                const float theta = (float) pos * sycl::pow(base, inv_r * (float) c);
                float cs = 1.0f, sn = 0.0f;
                rope_cos_sin(theta, scaled, rargs, c, cs, sn);
                const float x0 = sm[c], x1 = sm[c + half];
                dst[c] = x0 * cs - x1 * sn;
                dst[c + half] = x0 * sn + x1 * cs;
            } else if (c >= (int) rope_dim) {
                dst[c] = sm[c];
            }
        });
    });
    sync_if_needed(stream, event, "glm5_idx_append_rms_rope");
}

void glm5_idx_rope_q(float* iq, const int32_t* steps, int64_t n_tokens, int64_t n_heads, int64_t head_dim,
                     int64_t rope_dim, const RopeScaling& rope, void* stream) {
    if (n_tokens <= 0 || n_heads <= 0 || rope_dim <= 0) return;
    if (rope_dim > head_dim || (rope_dim & 1) != 0)
        throw core::DeviceError("glm5_idx_rope_q: invalid rope_dim");
    const int64_t half = rope_dim / 2;
    const bool scaled = rope.type != RopeScalingType::None;
    const RopeKernelArgs rargs = rope.kernel_args((int) rope_dim);
    const float base = (float) rope.freq_base;
    const float inv_r = -2.0f / (float) rope_dim;
    const auto event = for_rows_cols(queue_for(stream), n_tokens * n_heads, half,
        [=](int64_t row, int64_t p) {
            const int64_t t = row / n_heads;
            const int32_t pos = steps[t * kStepCount + kStepPos];
            const float theta = (pos > 0 ? (float) pos : 0.0f) * sycl::pow(base, inv_r * (float) p);
            float cs = 1.0f, sn = 0.0f;
            rope_cos_sin(theta, scaled, rargs, (int) p, cs, sn);
            float* ptr = iq + row * head_dim;
            const float x0 = ptr[p], x1 = ptr[p + half];
            ptr[p] = x0 * cs - x1 * sn;
            ptr[p + half] = x0 * sn + x1 * cs;
        });
    sync_if_needed(stream, event, "glm5_idx_rope_q");
}

}  // namespace strata::kernels
