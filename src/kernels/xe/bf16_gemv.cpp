// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/bf16_gemv.cpp - the Xe ports of the FP32 x BF16 matrix-vector kernels of Strata's
// src/kernels/cuda/native_bf16.cu (ggml-cuda's mmvf at llama.cpp 3cf03257; MIT License, Copyright (c) 2023-2026 The
// ggml authors, see third_party/main/ggml/LICENSE).
//
// Warp sums are xor butterflies.  Lane 0 of a butterfly adds the same partial sums in the same order as CUDA's
// shuffle-down tree.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/probe_cache.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_bf16_gemv
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) {
    auto& queue = core::Runtime::get().stream(stream);
    return queue;
}

inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int off = 16; off > 0; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
    return v;
}

// ggml-cuda mmvf: work-group size chosen for the fewest pair iterations, two ordered FMAs per pair, a warp sum, and
// for more than one warp a second warp sum over 32 partials (zero beyond the warp count).  EXACT: n_tok is NT (the
// rows' loop fixed at compile time; upstream 104a8485), else the first n_tok of NT rows.
// Aux: one more work-group, after the n_out rows, computes the 1-row product of the same x with w_aux into
// y_aux[k * ldy_aux] (upstream b08cf3e1's router + shared gate launch).
struct MmvfAux {
    const uint16_t* w = nullptr;
    float* y = nullptr;
    int64_t ldy = 0;
};

// W: uint16_t for BF16 weights, float for F32 ones (ggml-cuda's mmvf over a float2 pair, the same FMAs and sums).
template<int BLOCK_SIZE, int NT, bool EXACT = false, class W = uint16_t>
sycl::event launch_mmvf(sycl::queue& q, const float* x, int64_t ldx, const W* w, float* y, int64_t ldy,
                        int n_in, int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    const int n_tok = EXACT ? NT : n_tok_arg;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>(NT * 32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (n_out + (aux.w ? 1 : 0)) * BLOCK_SIZE, BLOCK_SIZE),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(BLOCK_SIZE), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0);
            const size_t rowi = it.get_group(0);
            const bool is_aux = (int64_t) rowi == n_out;
            const W* row = w + rowi * n_in;
            if constexpr (std::is_same_v<W, uint16_t>)
                if (is_aux && aux.w != nullptr) row = aux.w;   // the extra row exists only with aux.w
            if constexpr (BLOCK_SIZE > 32) {
                if (t < 32)
                    for (int k = 0; k < NT; ++k) partials[k * 32 + t] = 0.0f;
                sycl::group_barrier(it.get_group());
            }
            float acc[NT];
            #pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                float w0, w1;
                if constexpr (std::is_same_v<W, uint16_t>) {
                    const uint32_t weight = reinterpret_cast<const uint32_t*>(row)[pair];
                    w0 = f32_from_bf16((uint16_t) weight);
                    w1 = f32_from_bf16((uint16_t) (weight >> 16));
                } else {
                    const sycl::float2 weight = reinterpret_cast<const sycl::float2*>(row)[pair];
                    w0 = weight.x();
                    w1 = weight.y();
                }
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const float* xin = x + (size_t) k * ldx + 2 * (size_t) pair;
                        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
                        acc[k] = sycl::fma(w0, xin[0], acc[k]);
                        acc[k] = sycl::fma(w1, xin[1], acc[k]);
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = warp_sum(sg, acc[k]);
            if constexpr (BLOCK_SIZE > 32) {
                // All lanes have the same reduced value; one store avoids a same-value local-memory race.
                if ((t & 31) == 0) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) partials[k * 32 + t / 32] = acc[k];
                }
                sycl::group_barrier(it.get_group());
                if (t < 32) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) acc[k] = warp_sum(sg, partials[k * 32 + t]);
                }
            }
            if (t == 0) {
                #pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) {
                        if (is_aux) aux.y[(size_t) k * aux.ldy] = acc[k];
                        else y[(size_t) k * ldy + rowi] = acc[k];
                    }
            }
        });
    });
}

// upstream c637ed5a: RPB output rows a work-group, the activations read once for them; per output, work-item t walks
// pairs t, t + BLOCK_SIZE, ... with launch_mmvf's two ordered FMAs and its sub-group and work-group sums.
template<int BLOCK_SIZE, int NT, int RPB, bool EXACT = false>
sycl::event launch_mmvf_rows(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                             int n_in, int64_t n_out, int n_tok_arg) {
    const int n_tok = EXACT ? NT : n_tok_arg;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>((size_t) RPB * NT * 32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) ((n_out + RPB - 1) / RPB) * BLOCK_SIZE, BLOCK_SIZE),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(BLOCK_SIZE), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0);
            const int64_t o0 = (int64_t) it.get_group(0) * RPB;
            if constexpr (BLOCK_SIZE > 32) {
                if (t < 32)
                    for (int r = 0; r < RPB; ++r)
                        for (int k = 0; k < NT; ++k) partials[(r * NT + k) * 32 + t] = 0.0f;
                sycl::group_barrier(it.get_group());
            }
            float acc[RPB][NT];
            #pragma unroll
            for (int r = 0; r < RPB; ++r)
                #pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                float in[NT][2];
                #pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) {
                        const float* xin = x + (size_t) k * ldx + 2 * (size_t) pair;
                        in[k][0] = xin[0];
                        in[k][1] = xin[1];
                    }
                #pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    if (o0 + r >= n_out) break;
                    const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in)[pair];
                    const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
                    #pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) {
                            acc[r][k] = sycl::fma(w0, in[k][0], acc[r][k]);
                            acc[r][k] = sycl::fma(w1, in[k][1], acc[r][k]);
                        }
                }
            }
            #pragma unroll
            for (int r = 0; r < RPB; ++r)
                #pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = warp_sum(sg, acc[r][k]);
            if constexpr (BLOCK_SIZE > 32) {
                if ((t & 31) == 0) {
                    #pragma unroll
                    for (int r = 0; r < RPB; ++r)
                        #pragma unroll
                        for (int k = 0; k < NT; ++k) partials[(r * NT + k) * 32 + t / 32] = acc[r][k];
                }
                sycl::group_barrier(it.get_group());
                if (t < 32) {
                    #pragma unroll
                    for (int r = 0; r < RPB; ++r)
                        #pragma unroll
                        for (int k = 0; k < NT; ++k) acc[r][k] = warp_sum(sg, partials[(r * NT + k) * 32 + t]);
                }
            }
            if (t == 0) {
                #pragma unroll
                for (int r = 0; r < RPB; ++r)
                    if (o0 + r < n_out) {
                        #pragma unroll
                        for (int k = 0; k < NT; ++k)
                            if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
                    }
            }
        });
    });
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + (int64_t) 2 * candidate - 1) / ((int64_t) 2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

inline float bf16_vec8_fma(const sycl::uint4& wv, const sycl::float4& x0, const sycl::float4& x1, float acc) {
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

// Single-token vectorized sub-group BF16 GEMV: R output rows per 32-lane sub-group, 8 (R==1) or 4 sub-groups per
// work-group, 128-bit weight loads (8 BF16s = uint4) and 128-bit FP32 activation loads (2 x float4), 2x K-unroll with
// two independent accumulators per row, zero local memory and zero work-group barriers.
template<int R>
sycl::event launch_mmvf_t1_vec(sycl::queue& q, const float* x, const uint16_t* w, float* y, int n_in, int64_t n_out) {
    constexpr int kSgPerWg = (R == 1) ? 8 : 4;
    const int64_t n_sg = (n_out + R - 1) / R;
    const size_t n_wg = (size_t) ((n_sg + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = (size_t) kSgPerWg * (size_t) WARP;
    const int64_t n_vec = n_in >> 3;
    return q.parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kSgPerWg * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            const int64_t row0 = sg_id * R;
            if (row0 >= n_out) return;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const sycl::uint4* wr[R];
            for (int r = 0; r < R; ++r) {
                const int64_t rr = row0 + r < n_out ? row0 + r : row0;
                wr[r] = reinterpret_cast<const sycl::uint4*>(w + (size_t) rr * (size_t) n_in);
            }
            float acc0[R], acc1[R];
            for (int r = 0; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
            int64_t v = lane;
            for (; v + WARP < n_vec; v += (int64_t) WARP * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + WARP)], xb1 = xv[2 * (v + WARP) + 1];
                for (int r = 0; r < R; ++r) {
                    const sycl::uint4 wa = wr[r][v];
                    const sycl::uint4 wb = wr[r][v + WARP];
                    acc0[r] = bf16_vec8_fma(wa, xa0, xa1, acc0[r]);
                    acc1[r] = bf16_vec8_fma(wb, xb0, xb1, acc1[r]);
                }
            }
            if (v < n_vec) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) acc0[r] = bf16_vec8_fma(wr[r][v], xa0, xa1, acc0[r]);
            }
            for (int r = 0; r < R; ++r) acc0[r] = warp_sum(sg, acc0[r] + acc1[r]);
            if (lane == 0) {
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) y[row0 + r] = acc0[r];
                }
            }
        });
}

// Multi-token vectorized sub-group BF16 GEMV (NT in 2..8): 1 output row per 32-lane sub-group (8 sub-groups/WG),
// 128-bit weight loads (8 BF16s) reused across all NT tokens, 2x K-unroll matching launch_mmvf_t1_vec (bitwise
// identical across all NT splits and T=1), zero local memory and zero work-group barriers. Supports optional aux row.
template<int NT>
sycl::event launch_mmvf_multi_vec(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                  int n_in, int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    constexpr int kSgPerWg = 8;
    const int64_t rows_all = n_out + (aux.w != nullptr ? 1 : 0);
    const size_t n_wg = (size_t) ((rows_all + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = (size_t) kSgPerWg * (size_t) WARP;
    const int64_t n_vec = n_in >> 3;
    const int64_t ldx4 = ldx >> 2;
    const int n_tok = n_tok_arg;
    return q.parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kSgPerWg * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t rowi = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            if (rowi >= rows_all) return;
            const bool is_aux = rowi == n_out;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const auto* wr = reinterpret_cast<const sycl::uint4*>(
                is_aux && aux.w != nullptr ? aux.w : (w + (size_t) rowi * (size_t) n_in));
            float acc0[NT], acc1[NT];
            #pragma unroll
            for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
            int64_t v = lane;
            for (; v + WARP < n_vec; v += (int64_t) WARP * 2) {
                const sycl::uint4 wa = wr[v];
                const sycl::uint4 wb = wr[v + WARP];
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const sycl::float4* xk = xv + (size_t) k * (size_t) ldx4;
                        acc0[k] = bf16_vec8_fma(wa, xk[2 * v], xk[2 * v + 1], acc0[k]);
                        acc1[k] = bf16_vec8_fma(wb, xk[2 * (v + WARP)], xk[2 * (v + WARP) + 1], acc1[k]);
                    }
                }
            }
            if (v < n_vec) {
                const sycl::uint4 wa = wr[v];
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const sycl::float4* xk = xv + (size_t) k * (size_t) ldx4;
                        acc0[k] = bf16_vec8_fma(wa, xk[2 * v], xk[2 * v + 1], acc0[k]);
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < NT; ++k) acc0[k] = warp_sum(sg, acc0[k] + acc1[k]);
            if (lane == 0) {
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        if (is_aux) aux.y[(size_t) k * (size_t) aux.ldy] = acc0[k];
                        else y[(size_t) k * (size_t) ldy + rowi] = acc0[k];
                    }
                }
            }
        });
}

bool ab_slm_router_enabled() noexcept {
    static const bool on = [] {
        if (const char* v = strata::env_get("AB_SLM_ROUTER"); v != nullptr && v[0] != '\0') {
            return !(v[0] == '0' && v[1] == '\0');
        }
        if (const char* all = strata::env_get("AB_ALL"); all != nullptr && all[0] == '0' && all[1] == '\0') {
            return false;
        }
        return true;
    }();
    return on;
}

// Multi-token vectorized sub-group BF16 GEMV (NT in 2..8) with SLM activation caching: all 8 sub-groups in a
// work-group cooperatively stage each K-tile of `x` (4 * WARP float4s per token = 512 floats) into local memory once
// instead of re-reading `x` 8 times from global/L1. Bitwise identical FMA order to launch_mmvf_multi_vec.
template<int NT>
sycl::event launch_mmvf_multi_vec_slm(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y,
                                      int64_t ldy, int n_in, int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    constexpr int kSgPerWg = 8;
    constexpr int kTileF4 = 4 * WARP;   // 128 float4s = 512 floats = 2 * WARP vec8s
    const int64_t rows_all = n_out + (aux.w != nullptr ? 1 : 0);
    const size_t n_wg = (size_t) ((rows_all + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = (size_t) kSgPerWg * (size_t) WARP;
    const int64_t n_vec = n_in >> 3;
    const int64_t ldx4 = ldx >> 2;
    const int n_tok = n_tok_arg;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> x_slm(sycl::range<1>((size_t) NT * (size_t) kTileF4), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kSgPerWg * WARP), sycl::reqd_sub_group_size(WARP)]] {
                const sycl::sub_group sg = it.get_sub_group();
                const int tid = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int64_t rowi = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
                const bool active = rowi < rows_all;
                const bool is_aux = rowi == n_out;
                const auto* xv = reinterpret_cast<const sycl::float4*>(x);
                const auto* wr = active ? reinterpret_cast<const sycl::uint4*>(
                                              is_aux && aux.w != nullptr ? aux.w : (w + (size_t) rowi * (size_t) n_in))
                                        : nullptr;
                float acc0[NT], acc1[NT];
                #pragma unroll
                for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

                for (int64_t v0 = 0; v0 < n_vec; v0 += (int64_t) WARP * 2) {
                    const int rem_f4 = (int) sycl::min<int64_t>((int64_t) kTileF4, (n_vec - v0) * 2);
                    const int total_f4 = n_tok * rem_f4;
                    for (int idx = tid; idx < total_f4; idx += (int) wg_threads) {
                        const int k = idx / rem_f4;
                        const int j = idx - k * rem_f4;
                        x_slm[(size_t) k * (size_t) kTileF4 + (size_t) j] =
                            xv[(size_t) k * (size_t) ldx4 + (size_t) (2 * v0 + j)];
                    }
                    sycl::group_barrier(it.get_group());

                    if (active) {
                        const int64_t v = v0 + lane;
                        if (v + WARP < n_vec) {
                            const sycl::uint4 wa = wr[v];
                            const sycl::uint4 wb = wr[v + WARP];
                            #pragma unroll
                            for (int k = 0; k < NT; ++k) {
                                if (k < n_tok) {
                                    const size_t base = (size_t) k * (size_t) kTileF4;
                                    acc0[k] = bf16_vec8_fma(wa, x_slm[base + (size_t) (2 * lane)],
                                                            x_slm[base + (size_t) (2 * lane + 1)], acc0[k]);
                                    acc1[k] = bf16_vec8_fma(wb, x_slm[base + (size_t) (2 * (lane + WARP))],
                                                            x_slm[base + (size_t) (2 * (lane + WARP) + 1)], acc1[k]);
                                }
                            }
                        } else if (v < n_vec) {
                            const sycl::uint4 wa = wr[v];
                            #pragma unroll
                            for (int k = 0; k < NT; ++k) {
                                if (k < n_tok) {
                                    const size_t base = (size_t) k * (size_t) kTileF4;
                                    acc0[k] = bf16_vec8_fma(wa, x_slm[base + (size_t) (2 * lane)],
                                                            x_slm[base + (size_t) (2 * lane + 1)], acc0[k]);
                                }
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (active) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) acc0[k] = warp_sum(sg, acc0[k] + acc1[k]);
                    if (lane == 0) {
                        #pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            if (k < n_tok) {
                                if (is_aux) aux.y[(size_t) k * (size_t) aux.ldy] = acc0[k];
                                else y[(size_t) k * (size_t) ldy + rowi] = acc0[k];
                            }
                        }
                    }
                }
            });
    });
}

bool multi_vec_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("MMVF_MULTI_VEC");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
bool multi_vec_ok(const float* x, int64_t ldx, const uint16_t* w, int64_t n_in, int64_t n_out, const MmvfAux& aux) {
    const int64_t min_out = ab_slm_router_enabled() ? 32 : 128;
    return multi_vec_enabled() && n_out >= min_out && (n_in & 7) == 0 && (ldx & 3) == 0 &&
           (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0 &&
           (aux.w == nullptr || (reinterpret_cast<uintptr_t>(aux.w) & 15u) == 0);
}

// Single-token fused 3-matrix BF16 GEMV sharing input x (e.g. Q, K, V): R output rows per sub-group, each sub-group
// staying within one matrix so there is zero branch divergence inside the K loop.
template<int R>
sycl::event launch_mmvf_t1_triple(sycl::queue& q, const float* x,
                                  const uint16_t* w0, float* y0, int64_t n_out0,
                                  const uint16_t* w1, float* y1, int64_t n_out1,
                                  const uint16_t* w2, float* y2, int64_t n_out2, int n_in) {
    constexpr int kSgPerWg = (R == 1) ? 8 : 4;
    const int64_t sg0 = (n_out0 + R - 1) / R;
    const int64_t sg1 = (n_out1 + R - 1) / R;
    const int64_t sg2 = (n_out2 + R - 1) / R;
    const int64_t total_sg = sg0 + sg1 + sg2;
    const size_t n_wg = (size_t) ((total_sg + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = (size_t) kSgPerWg * (size_t) WARP;
    const int64_t n_vec = n_in >> 3;
    return q.parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kSgPerWg * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            if (sg_id >= total_sg) return;
            const uint16_t* wm;
            float* ym;
            int64_t n_out;
            int64_t row0;
            if (sg_id < sg0) {
                wm = w0; ym = y0; n_out = n_out0; row0 = sg_id * R;
            } else if (sg_id < sg0 + sg1) {
                wm = w1; ym = y1; n_out = n_out1; row0 = (sg_id - sg0) * R;
            } else {
                wm = w2; ym = y2; n_out = n_out2; row0 = (sg_id - sg0 - sg1) * R;
            }
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const sycl::uint4* wr[R];
            for (int r = 0; r < R; ++r) {
                const int64_t rr = row0 + r < n_out ? row0 + r : row0;
                wr[r] = reinterpret_cast<const sycl::uint4*>(wm + (size_t) rr * (size_t) n_in);
            }
            float acc0[R], acc1[R];
            for (int r = 0; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
            int64_t v = lane;
            for (; v + WARP < n_vec; v += (int64_t) WARP * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + WARP)], xb1 = xv[2 * (v + WARP) + 1];
                for (int r = 0; r < R; ++r) {
                    const sycl::uint4 wa = wr[r][v];
                    const sycl::uint4 wb = wr[r][v + WARP];
                    acc0[r] = bf16_vec8_fma(wa, xa0, xa1, acc0[r]);
                    acc1[r] = bf16_vec8_fma(wb, xb0, xb1, acc1[r]);
                }
            }
            if (v < n_vec) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) acc0[r] = bf16_vec8_fma(wr[r][v], xa0, xa1, acc0[r]);
            }
            for (int r = 0; r < R; ++r) acc0[r] = warp_sum(sg, acc0[r] + acc1[r]);
            if (lane == 0) {
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) ym[row0 + r] = acc0[r];
                }
            }
        });
}

// Single-token fused gate + up + SwiGLU BF16 GEMV: R output pairs (2*R weight rows) per sub-group, sharing x once
// and computing silu(gate) * up in registers.
template<int R>
sycl::event launch_mmvf_t1_swiglu(sycl::queue& q, const float* x, const uint16_t* w_gate, const uint16_t* w_up,
                                  float* y, int n_in, int64_t n_out) {
    constexpr int kSgPerWg = (R == 1) ? 8 : 4;
    const int64_t n_sg = (n_out + R - 1) / R;
    const size_t n_wg = (size_t) ((n_sg + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = (size_t) kSgPerWg * (size_t) WARP;
    const int64_t n_vec = n_in >> 3;
    return q.parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(kSgPerWg * WARP), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            const int64_t row0 = sg_id * R;
            if (row0 >= n_out) return;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const sycl::uint4* wg[R];
            const sycl::uint4* wu[R];
            for (int r = 0; r < R; ++r) {
                const int64_t rr = row0 + r < n_out ? row0 + r : row0;
                wg[r] = reinterpret_cast<const sycl::uint4*>(w_gate + (size_t) rr * (size_t) n_in);
                wu[r] = reinterpret_cast<const sycl::uint4*>(w_up + (size_t) rr * (size_t) n_in);
            }
            float ag0[R], ag1[R], au0[R], au1[R];
            for (int r = 0; r < R; ++r) { ag0[r] = ag1[r] = au0[r] = au1[r] = 0.0f; }
            int64_t v = lane;
            for (; v + WARP < n_vec; v += (int64_t) WARP * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + WARP)], xb1 = xv[2 * (v + WARP) + 1];
                for (int r = 0; r < R; ++r) {
                    const sycl::uint4 ga = wg[r][v], gb = wg[r][v + WARP];
                    const sycl::uint4 ua = wu[r][v], ub = wu[r][v + WARP];
                    ag0[r] = bf16_vec8_fma(ga, xa0, xa1, ag0[r]);
                    ag1[r] = bf16_vec8_fma(gb, xb0, xb1, ag1[r]);
                    au0[r] = bf16_vec8_fma(ua, xa0, xa1, au0[r]);
                    au1[r] = bf16_vec8_fma(ub, xb0, xb1, au1[r]);
                }
            }
            if (v < n_vec) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) {
                    ag0[r] = bf16_vec8_fma(wg[r][v], xa0, xa1, ag0[r]);
                    au0[r] = bf16_vec8_fma(wu[r][v], xa0, xa1, au0[r]);
                }
            }
            for (int r = 0; r < R; ++r) {
                ag0[r] = warp_sum(sg, ag0[r] + ag1[r]);
                au0[r] = warp_sum(sg, au0[r] + au1[r]);
            }
            if (lane == 0) {
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) {
                        const float g = ag0[r];
                        y[row0 + r] = (g / (1.0f + sycl::exp(-g))) * au0[r];
                    }
                }
            }
        });
}

// Which of the two forms (a row a work-group, 4 rows a work-group: the same bits) is faster depends on the device, the
// shape and the row count (the 4-rows form was faster on the RTX 4070 for 2-3 rows and much slower from 5, and slower
// on the B70): bf16_gemv_fp32_mmvf_multi_tune times both and records the row counts that take the 4-rows form, per
// device and shape, as well as the fastest T=1 form (0: multi-warp legacy, 1/2/3: vectorized 1/2/4 rows per
// sub-group).  XESTRATA_MMVF_ROWS=0|1 fixes the multi-row form; XESTRATA_MMVF_T1=0|1|2|3 fixes the T=1 form.
struct RowsTable {
    std::mutex mutex;
    std::map<std::pair<int64_t, int64_t>, uint32_t> rows_mask;   // (n_in, n_out) -> bit T: 4 rows a work-group
    std::map<std::pair<int64_t, int64_t>, int> t1_form;          // (n_in, n_out) -> 0:wg, 1:vec1, 2:vec2, 3:vec4
};
RowsTable& rows_table(sycl::queue& q) {
    static core::PerDevice<std::shared_ptr<RowsTable>> tables;
    return *tables.get(q.get_device(), [] { return std::make_shared<RowsTable>(); });
}
int rows_forced() {
    static const int forced = [] {
        const char* v = strata::env_get("MMVF_ROWS");
        return v == nullptr ? -1 : (std::strtol(v, nullptr, 10) != 0 ? 1 : 0);
    }();
    return forced;
}
int t1_forced() {
    static const int forced = [] {
        const char* v = strata::env_get("MMVF_T1");
        if (v == nullptr) return -1;
        const long x = std::strtol(v, nullptr, 10);
        return (x >= 0 && x <= 3) ? (int) x : -1;
    }();
    return forced;
}
bool rows_form(sycl::queue& q, int64_t n_in, int64_t n_out, int n_tok) {
    const int forced = rows_forced();
    if (forced >= 0) return forced == 1;
    auto& table = rows_table(q);
    std::lock_guard<std::mutex> lock(table.mutex);
    const auto it = table.rows_mask.find({n_in, n_out});
    return it != table.rows_mask.end() && ((it->second >> n_tok) & 1u) != 0;
}
int t1_form_of(sycl::queue& q, int64_t n_in, int64_t n_out) {
    const int forced = t1_forced();
    if (forced >= 0) return forced;
    auto& table = rows_table(q);
    std::lock_guard<std::mutex> lock(table.mutex);
    const auto it = table.t1_form.find({n_in, n_out});
    if (it != table.t1_form.end()) return it->second;
    return n_out >= 256 ? 2 : 0;   // default untuned: 2 rows/sub-group for large outputs, legacy WG for tiny outputs
}
bool t1_vec_ok(const float* x, const uint16_t* w, int64_t n_in) {
    return (n_in & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
           (reinterpret_cast<uintptr_t>(w) & 15u) == 0;
}

template<int NT, bool EXACT = false>
void dispatch_mmvf(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                   int64_t n_in, int64_t n_out, int n_tok, bool rows = false, MmvfAux aux = {}) {
    if (NT > 1 && rows) {
        switch (mmvf_block_size(n_in)) {
            case 32: launch_mmvf_rows<32, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            case 64: launch_mmvf_rows<64, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            case 96: launch_mmvf_rows<96, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            case 128: launch_mmvf_rows<128, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            case 160: launch_mmvf_rows<160, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            case 192: launch_mmvf_rows<192, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            case 224: launch_mmvf_rows<224, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
            default: launch_mmvf_rows<256, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok); break;
        }
        return;
    }
    switch (mmvf_block_size(n_in)) {
        case 32: launch_mmvf<32, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 64: launch_mmvf<64, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 96: launch_mmvf<96, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 128: launch_mmvf<128, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 160: launch_mmvf<160, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 192: launch_mmvf<192, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 224: launch_mmvf<224, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        case 256: launch_mmvf<256, NT, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
        default: break;   // mmvf_block_size gives only the eight sizes above
    }
}

// the multi-row call's kernels: the window's usual row counts with their loop fixed at compile time (upstream
// 104a8485); rows: 4 rows a work-group
void multi_dispatch(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                    int64_t n_in, int64_t n_out, int n_tok, bool rows, const MmvfAux& aux = {}) {
    if (rows_forced() != 1 && n_tok >= 2 && n_tok <= 8 && multi_vec_ok(x, ldx, w, n_in, n_out, aux)) {
        const size_t lmem = q.get_device().get_info<sycl::info::device::local_mem_size>();
        auto go_multi = [&]<int NT>() {
            const size_t need = (size_t) NT * (size_t) (4 * WARP) * sizeof(sycl::float4);
            if (ab_slm_router_enabled() && lmem >= need) {
                launch_mmvf_multi_vec_slm<NT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux);
            } else {
                launch_mmvf_multi_vec<NT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux);
            }
        };
        switch (n_tok) {
            case 2: go_multi.template operator()<2>(); return;
            case 3: go_multi.template operator()<3>(); return;
            case 4: go_multi.template operator()<4>(); return;
            case 5: go_multi.template operator()<5>(); return;
            case 6: go_multi.template operator()<6>(); return;
            default: go_multi.template operator()<8>(); return;
        }
    }
    switch (n_tok) {
        case 2: dispatch_mmvf<2, true>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux); break;
        case 3: dispatch_mmvf<3, true>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux); break;
        case 4: dispatch_mmvf<4, true>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux); break;
        case 5: dispatch_mmvf<5, true>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux); break;
        case 6: dispatch_mmvf<6, true>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux); break;
        default:
            if (n_tok <= 4) dispatch_mmvf<4>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux);
            else dispatch_mmvf<8>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, rows, aux);
    }
}

}  // namespace

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) {   // a wide window: its first 8 rows and the rest (wide
        // instances took VRAM from every run's start; each row's sums are its own either way)
        bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, kVerifyNarrowT, stream);
        bf16_gemv_fp32_mmvf_multi(x + kVerifyNarrowT * ldx, ldx, w, y + kVerifyNarrowT * ldy, ldy, n_in, n_out,
                                  n_tok - kVerifyNarrowT, stream);
        return;
    }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    auto& q = queue_for(stream);
    multi_dispatch(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, n_out >= 64 && rows_form(q, n_in, n_out, n_tok));
    if (!stream) core::Runtime::get().finish(q);
}

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) return false;   // a wide window: the two products apart
    if (n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out < 1 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_aux: 2..8 rows, even n_in/ldx, aligned pointers");
    auto& q = queue_for(stream);
    MmvfAux aux;
    aux.w = w_aux;
    aux.y = y_aux;
    aux.ldy = ldy_aux;
    if (rows_forced() == 1 || (!multi_vec_ok(x, ldx, w, n_in, n_out, aux) && n_out >= 64 && rows_form(q, n_in, n_out, n_tok)))
        return false;   // the 4-rows form: two launches
    multi_dispatch(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, false, aux);
    return true;
}

void bf16_gemv_fp32_mmvf_multi_tune(int64_t n_in, int64_t n_out, void* stream,
                                    const uint16_t* w_dev, int max_t) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_out < 64 || n_in > std::numeric_limits<int>::max()) return;
    const int mt = std::clamp(max_t, 1, 8);
    auto& q = queue_for(stream);
    auto& table = rows_table(q);
    bool need_t1 = false;
    bool need_multi = false;
    {
        std::lock_guard<std::mutex> lock(table.mutex);
        need_t1 = (n_in & 7) == 0 && table.t1_form.count({n_in, n_out}) == 0;
        need_multi = mt >= 2 && table.rows_mask.count({n_in, n_out}) == 0;
    }
    if (!need_t1 && !need_multi) return;
    const auto shape = std::make_pair(n_in, n_out);
    const auto key = core::tune_fields({n_in, n_out, mt});
    if (need_t1) {
        int64_t val[1]{};
        if (core::probe_load(q, "probe.bf16_gemv_t1", key, val) && val[0] >= 0 && val[0] <= 3) {
            std::lock_guard<std::mutex> lock(table.mutex);
            table.t1_form[shape] = (int) val[0];
            need_t1 = false;
        }
    }
    if (need_multi) {
        if (const auto val = core::TuneCache(q).get("probe.bf16_gemv", key)) {
            uint32_t mask = 0;
            const auto [end, ec] = std::from_chars(val->data(), val->data() + val->size(), mask, 16);
            if (ec == std::errc{} && end == val->data() + val->size() && (mask & ~((2u << mt) - 4u)) == 0) {
                std::lock_guard<std::mutex> lock(table.mutex);
                table.rows_mask[shape] = mask;
                need_multi = false;
            }
        }
    }
    if (!need_t1 && !need_multi) return;
    const size_t x_rows = (size_t) (need_multi ? mt : 1);
    float* x = sycl::malloc_device<float>(x_rows * (size_t) n_in, q);
    uint16_t* w_own = w_dev == nullptr ? sycl::malloc_device<uint16_t>((size_t) n_out * (size_t) n_in, q) : nullptr;
    const uint16_t* w = w_dev != nullptr ? w_dev : w_own;
    float* y = sycl::malloc_device<float>(x_rows * (size_t) n_out, q);
    if (!x || !w || !y) {
        sycl::free(x, q); sycl::free(w_own, q); sycl::free(y, q);
        throw core::DeviceError("bf16_gemv_fp32_mmvf_multi_tune: device allocation failed");
    }
    q.fill(x, 0.5f, x_rows * (size_t) n_in);
    if (w_own != nullptr) q.fill(w_own, (uint16_t) 0x3c00, (size_t) n_out * (size_t) n_in);
    q.wait();
    namespace sx = sycl::ext::oneapi::experimental;
    const int64_t elems = n_in * n_out;
    const int reps = elems >= (32ll << 20) ? 4 : elems >= (8ll << 20) ? 12 : 32;
    const int rounds = elems >= (32ll << 20) ? 4 : 6;
    if (need_t1 && t1_vec_ok(x, w, n_in)) {
        auto run_t1 = [&](int form) {
            switch (form) {
                case 1: launch_mmvf_t1_vec<1>(q, x, w, y, (int) n_in, n_out); break;
                case 2: launch_mmvf_t1_vec<2>(q, x, w, y, (int) n_in, n_out); break;
                case 3: launch_mmvf_t1_vec<4>(q, x, w, y, (int) n_in, n_out); break;
                default: dispatch_mmvf<1>(q, x, n_in, w, y, n_out, n_in, n_out, 1); break;
            }
        };
        std::vector<sx::command_graph<sx::graph_state::executable>> exec;
        exec.reserve(4);
        for (int form = 0; form < 4; ++form) {
            sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
            graph.begin_recording(q);
            for (int i = 0; i < reps; ++i) run_t1(form);
            graph.end_recording(q);
            exec.push_back(graph.finalize());
        }
        double t_min[4] = {};
        for (int round = 0; round < rounds; ++round) {
            for (int form = 0; form < 4; ++form) {
                const auto t0 = std::chrono::steady_clock::now();
                q.ext_oneapi_graph(exec[(size_t) form]);
                q.wait();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (round > 0 && (t_min[form] == 0.0 || us < t_min[form])) t_min[form] = us;
            }
        }
        int best = 0;
        for (int form = 1; form < 4; ++form)
            if (t_min[form] > 0.0 && (t_min[best] <= 0.0 || t_min[form] < t_min[best])) best = form;
        static const char* const kNames[4] = {"wg", "vec1", "vec2", "vec4"};
        std::fprintf(stderr,
                     "xestrata: the %lld x %lld BF16 GEMV (T=1) takes %s (wg %.1f / vec1 %.1f / vec2 %.1f / vec4 %.1f us)\n",
                     (long long) n_in, (long long) n_out, kNames[best],
                     t_min[0] / reps, t_min[1] / reps, t_min[2] / reps, t_min[3] / reps);
        std::lock_guard<std::mutex> lock(table.mutex);
        table.t1_form[shape] = best;
        core::probe_save(q, "probe.bf16_gemv_t1", key, std::to_string(best));
    }
    if (need_multi) {
        // timed as the engine runs them: launches of each form in a graph, the two graphs replayed in turns (the first
        // round a warm-up), each form's fastest round kept
        uint32_t mask = 0;
        for (int T = 2; T <= mt; ++T) {
            std::vector<sx::command_graph<sx::graph_state::executable>> exec;
            for (int rows = 0; rows < 2; ++rows) {
                sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
                graph.begin_recording(q);
                for (int i = 0; i < reps; ++i) multi_dispatch(q, x, n_in, w, y, n_out, n_in, n_out, T, rows == 1);
                graph.end_recording(q);
                exec.push_back(graph.finalize());
            }
            double t_min[2] = {};
            for (int round = 0; round < rounds; ++round)
                for (int rows = 0; rows < 2; ++rows) {
                    const auto t0 = std::chrono::steady_clock::now();
                    q.ext_oneapi_graph(exec[(size_t) rows]);
                    q.wait();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    if (round > 0 && (t_min[rows] == 0.0 || us < t_min[rows])) t_min[rows] = us;
                }
            if (t_min[1] < t_min[0]) mask |= 1u << T;
        }
        if (mask != 0) {
            std::string counts;
            for (int T = 2; T <= mt; ++T)
                if ((mask >> T) & 1u) counts += (counts.empty() ? "" : ",") + std::to_string(T);
            std::fprintf(stderr, "xestrata: the %lld x %lld BF16 GEMV takes 4 rows a work-group for %s rows\n",
                         (long long) n_in, (long long) n_out, counts.c_str());
        }
        std::lock_guard<std::mutex> lock(table.mutex);
        table.rows_mask[shape] = mask;
        char hex[8];
        const auto result = std::to_chars(hex, hex + sizeof(hex), mask, 16);
        if (result.ec == std::errc{}) core::probe_save(q, "probe.bf16_gemv", key, std::string(hex, result.ptr));
    }
    sycl::free(x, q); sycl::free(w_own, q); sycl::free(y, q);
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    auto& q = queue_for(stream);
    if (t1_vec_ok(x, w, n_in)) {
        switch (t1_form_of(q, n_in, n_out)) {
            case 1: launch_mmvf_t1_vec<1>(q, x, w, y, (int) n_in, n_out); break;
            case 2: launch_mmvf_t1_vec<2>(q, x, w, y, (int) n_in, n_out); break;
            case 3: launch_mmvf_t1_vec<4>(q, x, w, y, (int) n_in, n_out); break;
            default: dispatch_mmvf<1>(q, x, n_in, w, y, n_out, n_in, n_out, 1); break;
        }
    } else {
        dispatch_mmvf<1>(q, x, n_in, w, y, n_out, n_in, n_out, 1);
    }
    if (!stream) core::Runtime::get().finish(q);
}

bool bf16_gemv_fp32_triple(const float* x, const uint16_t* w0, float* y0, int64_t n_out0,
                           const uint16_t* w1, float* y1, int64_t n_out1,
                           const uint16_t* w2, float* y2, int64_t n_out2, int64_t n_in, void* stream) {
    if (n_in <= 0 || (n_in & 7) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out0 <= 0 || n_out1 <= 0 || n_out2 <= 0 ||
        x == nullptr || w0 == nullptr || y0 == nullptr || w1 == nullptr || y1 == nullptr ||
        w2 == nullptr || y2 == nullptr ||
        !t1_vec_ok(x, w0, n_in) || !t1_vec_ok(x, w1, n_in) || !t1_vec_ok(x, w2, n_in))
        return false;
    auto& q = queue_for(stream);
    const int form = t1_form_of(q, n_in, n_out0);
    if (form == 0) return false;
    if (form == 1) launch_mmvf_t1_triple<1>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
    else if (form == 3) launch_mmvf_t1_triple<4>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
    else launch_mmvf_t1_triple<2>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
    if (!stream) core::Runtime::get().finish(q);
    return true;
}

bool bf16_gemv_fp32_swiglu(const float* x, const uint16_t* w_gate, const uint16_t* w_up, float* y,
                           int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 7) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 ||
        x == nullptr || w_gate == nullptr || w_up == nullptr || y == nullptr ||
        !t1_vec_ok(x, w_gate, n_in) || !t1_vec_ok(x, w_up, n_in))
        return false;
    auto& q = queue_for(stream);
    const int form = t1_form_of(q, n_in, n_out);
    if (form == 0) return false;
    if (form == 1) launch_mmvf_t1_swiglu<1>(q, x, w_gate, w_up, y, (int) n_in, n_out);
    else launch_mmvf_t1_swiglu<2>(q, x, w_gate, w_up, y, (int) n_in, n_out);
    if (!stream) core::Runtime::get().finish(q);
    return true;
}

void f32_gemv_fp32_mmvf(const float* x, const float* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("f32_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("f32_gemv_fp32_mmvf: null or misaligned pointer");
    auto& q = queue_for(stream);
    const int ni = (int) n_in;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_mmvf<32, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        case 64: launch_mmvf<64, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        case 96: launch_mmvf<96, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        case 128: launch_mmvf<128, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        case 160: launch_mmvf<160, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        case 192: launch_mmvf<192, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        case 224: launch_mmvf<224, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
        default: launch_mmvf<256, 1>(q, x, n_in, w, y, n_out, ni, n_out, 1); break;
    }
    if (!stream) core::Runtime::get().finish(q);
}

// f32_gemm_rows' kernel: 16 RT x 16 RO outputs a work-group of 16 x 16, K 16 a step through local memory.  Work-item
// (i, j) loads the step's values of token rows i + 16 r and output rows i + 16 r, then sums tokens i + 16 a against
// outputs j + 16 b in registers (rows padded by one against bank conflicts).  Every output sums its K in order, one FMA
// a step, whatever the tile: the same bits as the 16 x 16 kernel before it, fewer loads an FMA
template<int RT, int RO>
static void launch_gemm_rows(sycl::queue& q, const float* x, int64_t ldx, const float* w, float* y, int64_t ldy,
                             int64_t n_in, int64_t n_out, int64_t n_tok) {
    constexpr int TS = 16;
    const size_t gt = (size_t) ((n_tok + (int64_t) TS * RT - 1) / ((int64_t) TS * RT)) * TS;
    const size_t go = (size_t) ((n_out + (int64_t) TS * RO - 1) / ((int64_t) TS * RO)) * TS;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> xs(sycl::range<2>((size_t) TS * RT, TS + 1), h), ws(sycl::range<2>((size_t) TS * RO, TS + 1), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gt, go), sycl::range<2>(TS, TS)), [=](sycl::nd_item<2> it) {
            const int li = (int) it.get_local_id(0), lj = (int) it.get_local_id(1);
            const int64_t t0 = (int64_t) it.get_group(0) * TS * RT, o0 = (int64_t) it.get_group(1) * TS * RO;
            float acc[RT][RO] = {};
            for (int64_t k0 = 0; k0 < n_in; k0 += TS) {
                const int64_t k = k0 + lj;
                for (int r = 0; r < RT; ++r) {
                    const int64_t t = t0 + li + (int64_t) TS * r;
                    xs[li + TS * r][lj] = t < n_tok && k < n_in ? x[t * ldx + k] : 0.0f;
                }
                for (int r = 0; r < RO; ++r) {
                    const int64_t o = o0 + li + (int64_t) TS * r;
                    ws[li + TS * r][lj] = o < n_out && k < n_in ? w[o * n_in + k] : 0.0f;
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < TS; ++kk) {
                    float xv[RT], wv[RO];
                    for (int r = 0; r < RT; ++r) xv[r] = xs[li + TS * r][kk];
                    for (int r = 0; r < RO; ++r) wv[r] = ws[lj + TS * r][kk];
                    for (int a = 0; a < RT; ++a)
                        for (int c = 0; c < RO; ++c) acc[a][c] = sycl::fma(xv[a], wv[c], acc[a][c]);
                }
                sycl::group_barrier(it.get_group());
            }
            for (int a = 0; a < RT; ++a)
                for (int c = 0; c < RO; ++c) {
                    const int64_t t = t0 + li + (int64_t) TS * a, o = o0 + lj + (int64_t) TS * c;
                    if (t < n_tok && o < n_out) y[t * ldy + o] = acc[a][c];
                }
        });
    });
}

void f32_gemm_rows(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
                   int64_t n_tok, void* stream) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;
    if (x == nullptr || w == nullptr || y == nullptr)
        throw std::invalid_argument("f32_gemm_rows: null pointer");
    auto& q = queue_for(stream);
    // Conservative shared regions: K=512 and 4096 on B70, RTX 4070 and RX 9060 XT.  At K=4096, 192 tokens x 512
    // outputs took 654/556/565 -> 428/302/413 us; 4096 x 128 took 2696/2428/2724 -> 783/703/2291 us (1x1 -> 4x4).
    // The 64-output case stays 1x1: at 2048 tokens the RX took 730 -> 2468 us, though B70 and RTX prefer 4x4 there.
    const bool wide = (n_out >= 384 && n_tok >= 192) || (n_out >= 192 && n_tok >= 2048) ||
                      (n_out >= 128 && n_tok >= 4096);
    if (wide) launch_gemm_rows<4, 4>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
    else launch_gemm_rows<1, 1>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok);
    if (!stream) core::Runtime::get().finish(q);
}

void f32_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in,
                              int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { f32_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) {   // a wide window: its first 8 rows and the rest
        f32_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, kVerifyNarrowT, stream);
        f32_gemv_fp32_mmvf_multi(x + kVerifyNarrowT * ldx, ldx, w, y + kVerifyNarrowT * ldy, ldy, n_in, n_out,
                                 n_tok - kVerifyNarrowT, stream);
        return;
    }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max() || (ldx & 1) != 0 || x == nullptr || w == nullptr ||
        y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("f32_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    auto& q = queue_for(stream);
    const int ni = (int) n_in;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_mmvf<32, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        case 64: launch_mmvf<64, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        case 96: launch_mmvf<96, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        case 128: launch_mmvf<128, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        case 160: launch_mmvf<160, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        case 192: launch_mmvf<192, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        case 224: launch_mmvf<224, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
        default: launch_mmvf<256, 8>(q, x, ldx, w, y, ldy, ni, n_out, n_tok); break;
    }
    if (!stream) core::Runtime::get().finish(q);
}

}  // namespace strata::kernels
