// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/mamba2_chunk.hpp - SYCL implementation of Mamba-2 (causal conv1d + SiLU, FP32 sequential scan,
// chunk-128 SSD with optional matrix Gram products, and norm_before_gate=false SiLU(z)-gated grouped RMSNorm).
#pragma once

#include "strata/kernels/mamba2.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/core/runtime.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>

namespace strata::prefill::mamba2 {

inline constexpr int kWarp = 32;
inline constexpr int kSsdChunk = kernels::kMamba2GramRows;

inline size_t ssd_scratch_bytes(const kernels::Mamba2Params& p) noexcept {
    const size_t cb = (size_t) p.n_groups * (size_t) kSsdChunk * (size_t) kSsdChunk;
    const size_t hl = (size_t) p.n_heads * (size_t) kSsdChunk;
    return (cb + 2 * hl) * sizeof(float);
}

inline sycl::event launch_conv_silu(sycl::queue& q, const kernels::Mamba2Params& p, const float* proj,
                                    const float* conv_w, const float* conv_bias, float* conv_state, float* xbc_out,
                                    int64_t T) {
    const int64_t d_inner = p.d_inner;
    const int64_t c_conv = p.conv_channels();
    const int64_t d_proj = p.proj_dim();
    const int64_t k_conv = p.d_conv;
    const int64_t hist = k_conv - 1;

    if (T == 1) {
        return q.parallel_for(sycl::range<1>((size_t) c_conv), [=](sycl::id<1> id) {
            const int64_t c = (int64_t) id[0];
            float acc = conv_bias ? conv_bias[c] : 0.0f;
            float vals[16];
            for (int64_t k = 0; k < hist; ++k) {
                const float v = conv_state[k * c_conv + c];
                vals[k] = v;
                acc += v * conv_w[c * k_conv + k];
            }
            const float cur = proj[d_inner + c];
            vals[hist] = cur;
            acc += cur * conv_w[c * k_conv + hist];
            xbc_out[c] = acc / (1.0f + sycl::exp(-acc));
            for (int64_t k = 0; k < hist; ++k) conv_state[k * c_conv + c] = vals[k + 1];
        });
    }

    q.parallel_for(sycl::range<2>((size_t) T, (size_t) c_conv), [=](sycl::id<2> id) {
        const int64_t t = (int64_t) id[0];
        const int64_t c = (int64_t) id[1];
        float acc = conv_bias ? conv_bias[c] : 0.0f;
        for (int64_t k = 0; k < k_conv; ++k) {
            const int64_t pos = t - (hist - k);
            const float v = (pos < 0) ? conv_state[(pos + hist) * c_conv + c] : proj[pos * d_proj + d_inner + c];
            acc += v * conv_w[c * k_conv + k];
        }
        xbc_out[t * c_conv + c] = acc / (1.0f + sycl::exp(-acc));
    });

    return q.parallel_for(sycl::range<1>((size_t) c_conv), [=](sycl::id<1> id) {
        const int64_t c = (int64_t) id[0];
        float next[16];
        for (int64_t j = 0; j < hist; ++j) {
            const int64_t pos = T - hist + j;
            next[j] = (pos < 0) ? conv_state[(pos + hist) * c_conv + c] : proj[pos * d_proj + d_inner + c];
        }
        for (int64_t j = 0; j < hist; ++j) conv_state[j * c_conv + c] = next[j];
    });
}

inline sycl::event launch_scan_seq(sycl::queue& q, const kernels::Mamba2Params& p, const float* proj,
                                   const float* xbc, const float* dt_bias, const float* ssm_a, const float* ssm_d,
                                   float* ssm_state, float* y_ssm, int64_t T) {
    const int64_t d_inner = p.d_inner;
    const int64_t H = p.n_heads;
    const int64_t P = p.head_dim;
    const int64_t S = p.d_state;
    const int64_t G = p.n_groups;
    const int64_t c_conv = p.conv_channels();
    const int64_t d_proj = p.proj_dim();
    const int64_t hpg = H / G;
    const int64_t total_hp = H * P;
    constexpr int kSgsPerWg = 8;
    const size_t n_wg = (size_t) ((total_hp + kSgsPerWg - 1) / kSgsPerWg);

    return q.parallel_for(sycl::nd_range<1>(n_wg * kSgsPerWg * kWarp, (size_t) kSgsPerWg * kWarp),
                          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int64_t hp = (int64_t) it.get_group(0) * kSgsPerWg + (int64_t) sg.get_group_linear_id();
        if (hp >= total_hp) return;
        const int lane = (int) sg.get_local_linear_id();
        const int64_t h = hp / P;
        const int64_t g = h / hpg;
        const float a_val = ssm_a[h];
        const float d_val = ssm_d[h];
        const float dt_b = dt_bias ? dt_bias[h] : 0.0f;
        float* st_ptr = ssm_state + hp * S;
        const int n_regs = (int) (S / kWarp);
        float st[8];
        for (int k = 0; k < n_regs; ++k) st[k] = st_ptr[lane + k * kWarp];

        for (int64_t t = 0; t < T; ++t) {
            const float dt_in = proj[t * d_proj + d_inner + c_conv + h] + dt_b;
            const float dt = dt_in > 20.0f ? dt_in : sycl::log1p(sycl::exp(dt_in));
            const float dA = sycl::exp(dt * a_val);
            const float* xbc_t = xbc + t * c_conv;
            const float x_val = xbc_t[hp];
            const float dx = dt * x_val;
            const float* Bt = xbc_t + d_inner + g * S;
            const float* Ct = xbc_t + d_inner + G * S + g * S;
            float acc = 0.0f;
            for (int k = 0; k < n_regs; ++k) {
                const int s = lane + k * kWarp;
                st[k] = dA * st[k] + dx * Bt[s];
                acc += st[k] * Ct[s];
            }
            const float y_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) y_ssm[t * d_inner + hp] = y_sum + d_val * x_val;
        }
        for (int k = 0; k < n_regs; ++k) st_ptr[lane + k * kWarp] = st[k];
    });
}

inline sycl::event launch_scan_ssd(sycl::queue& q, const kernels::Mamba2Params& p, const float* proj,
                                   const float* xbc, const float* dt_bias, const float* ssm_a, const float* ssm_d,
                                   float* ssm_state, float* y_ssm, float* ssd_scratch, int64_t T,
                                   const kernels::Mamba2Prefill* matrix = nullptr) {
    const int64_t d_inner = p.d_inner;
    const int64_t H = p.n_heads;
    const int64_t P = p.head_dim;
    const int64_t S = p.d_state;
    const int64_t G = p.n_groups;
    const int64_t c_conv = p.conv_channels();
    const int64_t d_proj = p.proj_dim();
    const int64_t hpg = H / G;
    const int64_t total_hp = H * P;

    float* cb = ssd_scratch;
    float* l_cum = cb + G * kSsdChunk * kSsdChunk;
    float* dt_c = l_cum + H * kSsdChunk;
    sycl::event last_ev;

    for (int64_t t0 = 0; t0 < T; t0 += kSsdChunk) {
        const int64_t len = std::min<int64_t>(kSsdChunk, T - t0);

        // 1. Per-head cumulative log-decay L_cum[h, i] and softplus(dt)[h, i] over the chunk.
        q.parallel_for(sycl::range<1>((size_t) H), [=](sycl::id<1> id) {
            const int64_t h = (int64_t) id[0];
            const float a_val = ssm_a[h];
            const float dt_b = dt_bias ? dt_bias[h] : 0.0f;
            float run = 0.0f;
            for (int64_t i = 0; i < len; ++i) {
                const float dt_in = proj[(t0 + i) * d_proj + d_inner + c_conv + h] + dt_b;
                const float dt = dt_in > 20.0f ? dt_in : sycl::log1p(sycl::exp(dt_in));
                dt_c[h * kSsdChunk + i] = dt;
                run += dt * a_val;
                l_cum[h * kSsdChunk + i] = run;
            }
        });

        // 2. Group-shared lower-triangular Gram matrix CB[g, i, j] = dot(C[t0+i, g], B[t0+j, g]), 0 <= j <= i < len.
        if (matrix && len >= kernels::kMamba2MinGramRows) {
            // Only the stateless C B^T term uses FP16 operands. The dots, inter-chunk terms and state stay FP32.
            // The final strip may be ragged; pad only this product, not the recurrence or state update.
            const int64_t rows = (len + 31) & ~int64_t{31};
            uint16_t* c = matrix->pack;
            auto* b = c + kSsdChunk * S;
            for (int64_t g = 0; g < G; ++g) {
                q.parallel_for(sycl::range<1>((size_t) (rows * S)), [=](sycl::id<1> id) {
                    const int64_t i = (int64_t) id[0];
                    if (i >= len * S) {
                        b[i] = c[i] = 0;
                        return;
                    }
                    const float* bj = xbc + (t0 + i / S) * c_conv + d_inner + g * S;
                    b[i] = kernels::f16_gpu::hf_sat(bj[i % S]);
                    c[i] = kernels::f16_gpu::hf_sat(bj[G * S + i % S]);
                });
                matrix->gram(matrix->context, matrix->pack, matrix->pack + kSsdChunk * S,
                             cb + g * kSsdChunk * kSsdChunk, rows, S, kSsdChunk);
            }
        } else {
            constexpr int kCbSgs = 8;
            const int64_t total_pairs = G * len * len;
            const size_t cb_wg = (size_t) ((total_pairs + kCbSgs - 1) / kCbSgs);
            q.parallel_for(sycl::nd_range<1>(cb_wg * kCbSgs * kWarp, (size_t) kCbSgs * kWarp),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int64_t idx = (int64_t) it.get_group(0) * kCbSgs + (int64_t) sg.get_group_linear_id();
                if (idx >= total_pairs) return;
                const int64_t g = idx / (len * len);
                const int64_t rem = idx % (len * len);
                const int64_t i = rem / len;
                const int64_t j = rem % len;
                if (j > i) return;
                const int lane = (int) sg.get_local_linear_id();
                const float* Ci = xbc + (t0 + i) * c_conv + d_inner + G * S + g * S;
                const float* Bj = xbc + (t0 + j) * c_conv + d_inner + g * S;
                float acc = 0.0f;
                for (int64_t s = lane; s < S; s += kWarp) acc += Ci[s] * Bj[s];
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) cb[(g * kSsdChunk + i) * kSsdChunk + j] = sum;
            });
        }

        // 3. Intra-chunk + inter-chunk outputs and chunk-end state update for every (h, p).
        constexpr int kSgsPerWg = 8;
        const size_t n_wg = (size_t) ((total_hp + kSgsPerWg - 1) / kSgsPerWg);
        last_ev = q.submit([&](sycl::handler& hnd) {
            sycl::local_accessor<float, 2> dx_slm(sycl::range<2>(kSgsPerWg, kSsdChunk), hnd);
            sycl::local_accessor<float, 2> lc_slm(sycl::range<2>(kSgsPerWg, kSsdChunk), hnd);
            hnd.parallel_for(sycl::nd_range<1>(n_wg * kSgsPerWg * kWarp, (size_t) kSgsPerWg * kWarp),
                             [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(kWarp)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int sg_id = (int) sg.get_group_linear_id();
                const int lane = (int) sg.get_local_linear_id();
                const int64_t hp = (int64_t) it.get_group(0) * kSgsPerWg + sg_id;
                if (hp >= total_hp) return;
                const int64_t h = hp / P;
                const int64_t g = h / hpg;
                const float d_val = ssm_d[h];

                for (int64_t j = lane; j < len; j += kWarp) {
                    const float x_j = xbc[(t0 + j) * c_conv + hp];
                    dx_slm[sg_id][j] = dt_c[h * kSsdChunk + j] * x_j;
                    lc_slm[sg_id][j] = l_cum[h * kSsdChunk + j];
                }
                sycl::group_barrier(sg);

                float* st_ptr = ssm_state + hp * S;
                const int n_regs = (int) (S / kWarp);
                float st[8];
                for (int k = 0; k < n_regs; ++k) st[k] = st_ptr[lane + k * kWarp];

                for (int64_t i = 0; i < len; ++i) {
                    const float li = lc_slm[sg_id][i];
                    const float* Ci = xbc + (t0 + i) * c_conv + d_inner + G * S + g * S;
                    float inter_acc = 0.0f;
                    for (int k = 0; k < n_regs; ++k) inter_acc += st[k] * Ci[lane + k * kWarp];
                    const float y_inter = sycl::exp(li) * sycl::reduce_over_group(sg, inter_acc, sycl::plus<float>());

                    const float* cb_row = cb + (g * kSsdChunk + i) * kSsdChunk;
                    float intra_acc = 0.0f;
                    for (int64_t j = lane; j <= i; j += kWarp) {
                        const float decay = sycl::exp(li - lc_slm[sg_id][j]);
                        intra_acc += decay * cb_row[j] * dx_slm[sg_id][j];
                    }
                    const float y_intra = sycl::reduce_over_group(sg, intra_acc, sycl::plus<float>());
                    if (lane == 0) {
                        const float x_i = xbc[(t0 + i) * c_conv + hp];
                        y_ssm[(t0 + i) * d_inner + hp] = y_inter + y_intra + d_val * x_i;
                    }
                }

                // Propagate state from start of chunk to end of chunk.
                const float l_end = lc_slm[sg_id][len - 1];
                const float decay_end = sycl::exp(l_end);
                for (int k = 0; k < n_regs; ++k) st[k] *= decay_end;
                for (int64_t j = 0; j < len; ++j) {
                    const float w = sycl::exp(l_end - lc_slm[sg_id][j]) * dx_slm[sg_id][j];
                    const float* Bj = xbc + (t0 + j) * c_conv + d_inner + g * S;
                    for (int k = 0; k < n_regs; ++k) st[k] += w * Bj[lane + k * kWarp];
                }
                for (int k = 0; k < n_regs; ++k) st_ptr[lane + k * kWarp] = st[k];
            });
        });
    }
    return last_ev;
}

inline sycl::event launch_gated_group_rmsnorm(sycl::queue& q, const kernels::Mamba2Params& p, const float* proj,
                                              const float* y_ssm, const float* ssm_norm, float* y_out,
                                              uint16_t* y16_out, int64_t T) {
    const int64_t d_inner = p.d_inner;
    const int64_t G = p.n_groups;
    const int64_t group_size = d_inner / G;
    const int64_t d_proj = p.proj_dim();
    const float eps = p.rms_eps;
    constexpr int kThreads = 256;
    constexpr int kSgs = kThreads / kWarp;
    auto* y16 = reinterpret_cast<sycl::half*>(y16_out);

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(kSgs), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) T, (size_t) G * kThreads}, {1, (size_t) kThreads}),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(kWarp)]] {
            const int64_t t = (int64_t) it.get_group(0);
            const int64_t g = (int64_t) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const sycl::sub_group sg = it.get_sub_group();
            const int sg_id = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            const int64_t base = g * group_size;

            // norm_before_gate = false: apply SiLU(z) gate FIRST, then per-group RMSNorm.
            float gval[4];
            float sq = 0.0f;
            int idx = 0;
            for (int64_t c = tid; c < group_size; c += kThreads) {
                const int64_t ch = base + c;
                const float z = proj[t * d_proj + ch];
                const float gv = y_ssm[t * d_inner + ch] * (z / (1.0f + sycl::exp(-z)));
                if (idx < 4) gval[idx] = gv;
                ++idx;
                sq += gv * gv;
            }
            sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
            if (lane == 0) smem[sg_id] = sq;
            sycl::group_barrier(it.get_group());
            float total = lane < kSgs ? smem[lane] : 0.0f;
            total = sycl::reduce_over_group(sg, total, sycl::plus<float>());
            const float rms = sycl::rsqrt(total / (float) group_size + eps);

            idx = 0;
            for (int64_t c = tid; c < group_size; c += kThreads) {
                const int64_t ch = base + c;
                float gv;
                if (idx < 4) {
                    gv = gval[idx];
                } else {
                    const float z = proj[t * d_proj + ch];
                    gv = y_ssm[t * d_inner + ch] * (z / (1.0f + sycl::exp(-z)));
                }
                ++idx;
                const float out = gv * rms * ssm_norm[ch];
                if (y_out) y_out[t * d_inner + ch] = out;
                if (y16) y16[t * d_inner + ch] = (sycl::half) out;
            }
        });
    });
}

}  // namespace strata::prefill::mamba2
