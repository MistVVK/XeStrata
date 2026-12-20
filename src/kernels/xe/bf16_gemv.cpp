// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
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
#include "xe_shuffle.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/probe_cache.hpp"
#include "amd_wmma.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "hadamard_device.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_bf16_gemv
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define MMVF_ESIMD_BODY 0
#if defined(__AMDGCN__)
#define SYCL_ESIMD_KERNEL __attribute__((sycl_explicit_simd))
#define SYCL_ESIMD_FUNCTION __attribute__((sycl_explicit_simd))
#else
#include <sycl/ext/intel/esimd.hpp>
#endif
#else
#define MMVF_ESIMD_BODY 1
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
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

template<int SG>
inline float sg_sum(const sycl::sub_group& sg, float v) {
#pragma unroll
    for (int off = SG / 2; off > 0; off >>= 1) v += strata_shfl_xor(sg, v, off);
    return v;
}

inline float warp_sum(const sycl::sub_group& sg, float v) {
    return sg_sum<32>(sg, v);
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
    // bf16_gemv_fp32_mmvf_multi's skip_a / skip_b: the launch does nothing while *skip_a <= *skip_b
    const int32_t* skip_a = nullptr;
    const int32_t* skip_b = nullptr;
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
            if (aux.skip_a != nullptr && *aux.skip_a <= *aux.skip_b) return;   // the whole launch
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
                             int n_in, int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    const int n_tok = EXACT ? NT : n_tok_arg;
    const int64_t n_main_wgs = (n_out + RPB - 1) / RPB;
    const int64_t n_wgs = n_main_wgs + (aux.w != nullptr ? 1 : 0);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>((size_t) RPB * NT * 32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_wgs * BLOCK_SIZE, BLOCK_SIZE),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(BLOCK_SIZE), sycl::reqd_sub_group_size(WARP)]] {
            if (aux.skip_a != nullptr && *aux.skip_a <= *aux.skip_b) return;   // the whole launch
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0);
            const int64_t g_id = (int64_t) it.get_group(0);
            const bool is_aux = (g_id == n_main_wgs);
            const int64_t o0 = g_id * RPB;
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
                if (is_aux) {
                    const uint32_t weight = reinterpret_cast<const uint32_t*>(aux.w)[pair];
                    const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
                    #pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) {
                            acc[0][k] = sycl::fma(w0, in[k][0], acc[0][k]);
                            acc[0][k] = sycl::fma(w1, in[k][1], acc[0][k]);
                        }
                } else {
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
                if (is_aux) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) aux.y[(size_t) k * (size_t) aux.ldy] = acc[0][k];
                } else {
                    #pragma unroll
                    for (int r = 0; r < RPB; ++r)
                        if (o0 + r < n_out) {
                            #pragma unroll
                            for (int k = 0; k < NT; ++k)
                                if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
                        }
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

[[maybe_unused]] inline float bf16_vec8_fma(const sycl::uint4& wv, const sycl::float4& x0, const sycl::float4& x1,
                                            float acc) {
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

// Single-token vectorized sub-group BF16 GEMV: R output rows per SG-lane sub-group (SG=16 on Intel Xe/Xe2, SG=32 on
// NVIDIA/AMD), 128-bit weight loads (8 BF16s = uint4) and 128-bit FP32 activation loads (2 x float4), 2x K-unroll with
// two independent accumulators per row, zero local memory and zero work-group barriers.
template<int R, int SG>
struct MmvfT1VecKernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static constexpr int kSgPerWg = (R == 1) ? (256 / SG) : (128 / SG);
    const float* x;
    const uint16_t* w;
    float* y;
    int n_in;
    int64_t n_out;
    int64_t n_vec;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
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
            for (; v + SG < n_vec; v += (int64_t) SG * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + SG)], xb1 = xv[2 * (v + SG) + 1];
                for (int r = 0; r < R; ++r) {
                    const sycl::uint4 wa = wr[r][v];
                    const sycl::uint4 wb = wr[r][v + SG];
                    acc0[r] = bf16_vec8_fma(wa, xa0, xa1, acc0[r]);
                    acc1[r] = bf16_vec8_fma(wb, xb0, xb1, acc1[r]);
                }
            }
            if (v < n_vec) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) acc0[r] = bf16_vec8_fma(wr[r][v], xa0, xa1, acc0[r]);
            }
            for (int r = 0; r < R; ++r) acc0[r] = sg_sum<SG>(sg, acc0[r] + acc1[r]);
            if (lane == 0) {
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) y[row0 + r] = acc0[r];
                }
            }
            }
    }
};

template<int SG>
struct MmvfT1VecAuxKernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static constexpr int kSgPerWg = 256 / SG;
    const float* x;
    const uint16_t* w;
    float* y;
    const uint16_t* w_aux;
    float* y_aux;
    int n_in;
    int64_t n_out;
    int64_t n_tot;
    int64_t n_vec;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t row = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            if (row >= n_tot) return;
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            const bool is_aux = row >= n_out;
            const int64_t rr = is_aux ? (row - n_out) : row;
            const sycl::uint4* wr =
                reinterpret_cast<const sycl::uint4*>((is_aux ? w_aux : w) + (size_t) rr * (size_t) n_in);
            float acc0 = 0.0f, acc1 = 0.0f;
            int64_t v = lane;
            for (; v + SG < n_vec; v += (int64_t) SG * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + SG)], xb1 = xv[2 * (v + SG) + 1];
                acc0 = bf16_vec8_fma(wr[v], xa0, xa1, acc0);
                acc1 = bf16_vec8_fma(wr[v + SG], xb0, xb1, acc1);
            }
            if (v < n_vec) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                acc0 = bf16_vec8_fma(wr[v], xa0, xa1, acc0);
            }
            const float sum = sg_sum<SG>(sg, acc0 + acc1);
            if (lane == 0) {
                if (is_aux) y_aux[rr] = sum;
                else y[rr] = sum;
            }
        }
    }
};

template<int SG = WARP>
sycl::event launch_mmvf_t1_vec_aux(sycl::queue& q, const float* x, const uint16_t* w, float* y, const uint16_t* w_aux,
                                   float* y_aux, int n_in, int64_t n_out, int64_t n_aux) {
    using K = MmvfT1VecAuxKernel<SG>;
    const int64_t n_tot = n_out + n_aux;
    const size_t n_wg = (size_t) ((n_tot + K::kSgPerWg - 1) / K::kSgPerWg);
    const size_t wg_threads = (size_t) K::kSgPerWg * (size_t) SG;
    return q.parallel_for(sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
                          K{x, w, y, w_aux, y_aux, n_in, n_out, n_tot, n_in >> 3});
}

[[maybe_unused]] inline int8_t mmvf_quant_i8(float x) noexcept {
    const float r = sycl::rint(x);
    const float c = sycl::fmin(sycl::fmax(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

template<int SG, int B>
struct MmvfT1VecAuxHadQuantV2Kernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static_assert(B == 0 || B == 128 || B == 256, "fwht block width");
    static constexpr int kSgPerWg = 256 / SG;
    static constexpr int kBlockK = 128;
    static constexpr int kBlk = (B == 0) ? kBlockK : B;
    static constexpr int kNvTot = kBlk / SG;
    static constexpr int kNvGrp = kBlockK / SG;
    static constexpr int kGrps = kBlk / kBlockK;
    const float* x;
    const uint16_t* w;
    float* y;
    const uint16_t* w_aux;
    float* y_aux;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* xq_out;
    float* xs_out;
    int n_in;
    int64_t n_out;
    int64_t n_tot;
    int64_t n_vec;
    int64_t n_gemv_wg;
    float inv_sqrt_b;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int64_t wg_id = (int64_t) it.get_group(0);
            if (wg_id < n_gemv_wg) {
                const int64_t row = wg_id * kSgPerWg + (int64_t) sg.get_group_linear_id();
                if (row >= n_tot) return;
                const auto* xv = reinterpret_cast<const sycl::float4*>(x);
                const bool is_aux = row >= n_out;
                const int64_t rr = is_aux ? (row - n_out) : row;
                const sycl::uint4* wr =
                    reinterpret_cast<const sycl::uint4*>((is_aux ? w_aux : w) + (size_t) rr * (size_t) n_in);
                float acc0 = 0.0f, acc1 = 0.0f;
                int64_t v = lane;
                for (; v + SG < n_vec; v += (int64_t) SG * 2) {
                    const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                    const sycl::float4 xb0 = xv[2 * (v + SG)], xb1 = xv[2 * (v + SG) + 1];
                    acc0 = bf16_vec8_fma(wr[v], xa0, xa1, acc0);
                    acc1 = bf16_vec8_fma(wr[v + SG], xb0, xb1, acc1);
                }
                if (v < n_vec) {
                    const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                    acc0 = bf16_vec8_fma(wr[v], xa0, xa1, acc0);
                }
                const float sum = sg_sum<SG>(sg, acc0 + acc1);
                if (lane == 0) {
                    if (is_aux) y_aux[rr] = sum;
                    else y[rr] = sum;
                }
                return;
            }
            constexpr float kInv127 = 1.0f / 127.0f;
            const int blk = (int) ((wg_id - n_gemv_wg) * kSgPerWg + (int64_t) sg.get_group_linear_id());
            const int nblk = n_in / kBlk;
            if (blk >= nblk) return;
            const int bbase = blk * kBlk;
            float v[kNvTot];
#pragma unroll
            for (int j = 0; j < kNvTot; ++j) {
                const int col = bbase + j * SG + lane;
                float val = x[col];
                if constexpr (B > 0) {
                    if (smooth_inv != nullptr) val = val * smooth_inv[col];
                    if (sign_u8 != nullptr) {
                        const bool neg = ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u;
                        if (neg) val = -val;
                    }
                }
                v[j] = val;
            }
            if constexpr (B > 0) {
                xe::hadamard_sub_group_block<kBlk, SG>(sg, lane, v);
            }
#pragma unroll
            for (int sg_i = 0; sg_i < kGrps; ++sg_i) {
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    float val = v[sg_i * kNvGrp + j];
                    if constexpr (B > 0) val *= inv_sqrt_b;
                    v[sg_i * kNvGrp + j] = val;
                    amax = sycl::fmax(amax, sycl::fabs(val));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sx = amax * kInv127;
                const float inv = (sx == 0.0f) ? 0.0f : (1.0f / sx);
                const int g = blk * kGrps + sg_i;
                if (lane == 0) xs_out[g] = (sx == 0.0f) ? 0.0f : sx;
                int8_t* qr = xq_out + bbase + static_cast<ptrdiff_t>(sg_i) * kBlockK;
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    qr[j * SG + lane] = (sx == 0.0f) ? int8_t{0} : mmvf_quant_i8(v[sg_i * kNvGrp + j] * inv);
                }
            }
        }
    }
};

template<int SG, int B>
sycl::event launch_mmvf_t1_vec_aux_hq(sycl::queue& q, const float* x, const uint16_t* w, float* y,
                                      const uint16_t* w_aux, float* y_aux, int n_in, int64_t n_out, int64_t n_aux,
                                      const float* smooth_inv, const uint8_t* sign_u8, int8_t* xq_out, float* xs_out,
                                      float inv_sqrt_b) {
    using K = MmvfT1VecAuxHadQuantV2Kernel<SG, B>;
    const int64_t n_tot = n_out + n_aux;
    const int64_t n_gemv_wg = (n_tot + K::kSgPerWg - 1) / K::kSgPerWg;
    const int64_t n_blk = n_in / K::kBlk;
    const int64_t n_hq_wg = (n_blk + K::kSgPerWg - 1) / K::kSgPerWg;
    const size_t n_wg = (size_t) (n_gemv_wg + n_hq_wg);
    const size_t wg_threads = (size_t) K::kSgPerWg * (size_t) SG;
    return q.parallel_for(sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
                          K{x, w, y, w_aux, y_aux, smooth_inv, sign_u8, xq_out, xs_out, n_in, n_out, n_tot,
                            n_in >> 3, n_gemv_wg, inv_sqrt_b});
}

template<int R, int SG = WARP>
sycl::event launch_mmvf_t1_vec(sycl::queue& q, const float* x, const uint16_t* w, float* y, int n_in, int64_t n_out) {
    using K = MmvfT1VecKernel<R, SG>;
    const int64_t n_sg = (n_out + R - 1) / R;
    const size_t n_wg = (size_t) ((n_sg + K::kSgPerWg - 1) / K::kSgPerWg);
    const size_t wg_threads = (size_t) K::kSgPerWg * (size_t) SG;
    return q.parallel_for(sycl::nd_range<1>(n_wg * wg_threads, wg_threads), K{x, w, y, n_in, n_out, n_in >> 3});
}

// Multi-token vectorized sub-group BF16 GEMV (NT in 2..8): R output rows per SG-lane sub-group, adaptive kSgPerWg
// (fewer SGs/WG for small n_out so WG count fills all CUs/SMs/Xe-cores), zero local memory and zero barriers.
template<int NT, int SG, int R, int kSgPerWg>
struct MmvfMultiVecKernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static_assert(R == 1 || R == 2, "mmvf multi rows per sub-group");
    const float* x;
    const uint16_t* w;
    float* y;
    int64_t ldy;
    int n_in;
    int64_t n_out;
    int64_t rows_all;
    int64_t n_vec;
    int64_t ldx4;
    int n_tok;
    MmvfAux aux;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
            if (aux.skip_a != nullptr && *aux.skip_a <= *aux.skip_b) return;
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t sg_id = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            const int64_t row0 = sg_id * R;
            if (row0 >= rows_all) return;
            const bool is_aux = (R == 1) && (row0 == n_out);
            const int lane = (int) sg.get_local_linear_id();
            const auto* xv = reinterpret_cast<const sycl::float4*>(x);
            if constexpr (R == 1) {
                const auto* wr = reinterpret_cast<const sycl::uint4*>(
                    is_aux && aux.w != nullptr ? aux.w : (w + (size_t) row0 * (size_t) n_in));
                float acc0[NT], acc1[NT];
                #pragma unroll
                for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
                int64_t v = lane;
                for (; v + SG < n_vec; v += (int64_t) SG * 2) {
                    const sycl::uint4 wa = wr[v];
                    const sycl::uint4 wb = wr[v + SG];
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (k < n_tok) {
                            const sycl::float4* xk = xv + (size_t) k * (size_t) ldx4;
                            acc0[k] = bf16_vec8_fma(wa, xk[2 * v], xk[2 * v + 1], acc0[k]);
                            acc1[k] = bf16_vec8_fma(wb, xk[2 * (v + SG)], xk[2 * (v + SG) + 1], acc1[k]);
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
                for (int k = 0; k < NT; ++k) acc0[k] = sg_sum<SG>(sg, acc0[k] + acc1[k]);
                if (lane == 0) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (k < n_tok) {
                            if (is_aux) aux.y[(size_t) k * (size_t) aux.ldy] = acc0[k];
                            else y[(size_t) k * (size_t) ldy + row0] = acc0[k];
                        }
                    }
                }
            } else {
                const bool has1 = (row0 + 1) < n_out;
                const auto* wr0 = reinterpret_cast<const sycl::uint4*>(w + (size_t) row0 * (size_t) n_in);
                const auto* wr1 = reinterpret_cast<const sycl::uint4*>(
                    w + (size_t) (has1 ? row0 + 1 : row0) * (size_t) n_in);
                float acc0[NT], acc1[NT];
                #pragma unroll
                for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }
                for (int64_t v = lane; v < n_vec; v += SG) {
                    const sycl::uint4 w0 = wr0[v];
                    const sycl::uint4 w1 = wr1[v];
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (k < n_tok) {
                            const sycl::float4* xk = xv + (size_t) k * (size_t) ldx4;
                            const sycl::float4 x0 = xk[2 * v], x1 = xk[2 * v + 1];
                            acc0[k] = bf16_vec8_fma(w0, x0, x1, acc0[k]);
                            acc1[k] = bf16_vec8_fma(w1, x0, x1, acc1[k]);
                        }
                    }
                }
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc0[k] = sg_sum<SG>(sg, acc0[k]);
                    acc1[k] = sg_sum<SG>(sg, acc1[k]);
                }
                if (lane == 0) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (k < n_tok) {
                            y[(size_t) k * (size_t) ldy + row0] = acc0[k];
                            if (has1) y[(size_t) k * (size_t) ldy + row0 + 1] = acc1[k];
                        }
                    }
                }
            }
            }
    }
};

template<int NT, int SG, int R, int kSgPerWg>
sycl::event launch_mmvf_multi_vec(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                  int n_in, int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    const int64_t rows_all = n_out + (R == 1 && aux.w != nullptr ? 1 : 0);
    const int64_t n_sg = (rows_all + R - 1) / R;
    const size_t n_wg = (size_t) ((n_sg + kSgPerWg - 1) / kSgPerWg);
    const size_t wg_threads = (size_t) kSgPerWg * (size_t) SG;
    return q.parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        MmvfMultiVecKernel<NT, SG, R, kSgPerWg>{x, w, y, ldy, n_in, n_out, rows_all, n_in >> 3, ldx >> 2, n_tok_arg, aux});
}

// Multi-token vectorized sub-group BF16 GEMV (NT in 2..8) with SLM activation caching: all kSgPerWg sub-groups
// cooperatively stage each K-tile of `x` (4 * SG float4s per token) into local memory once and reuse it across
// kSgPerWg * R output rows. Supports SG=16 (Intel) and SG=32 (NVIDIA/AMD), adaptive kSgPerWg, and R=1 or R=2.
template<int NT, int SG, int R, int kSgPerWg>
struct MmvfMultiVecSlmKernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static_assert(R == 1 || R == 2, "mmvf multi rows per sub-group");
    static constexpr int kTileF4 = 4 * SG;   // 64 float4s (SG=16) or 128 float4s (SG=32) = 2 * SG vec8s
    static constexpr size_t wg_threads = (size_t) kSgPerWg * (size_t) SG;
    const float* x;
    const uint16_t* w;
    float* y;
    int64_t ldy;
    int n_in;
    int64_t n_out;
    int64_t rows_all;
    int64_t n_vec;
    int64_t ldx4;
    int n_tok;
    MmvfAux aux;
    sycl::local_accessor<sycl::float4, 1> x_slm;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
                if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                    (void) it;
                    return;
                } else {
                if (aux.skip_a != nullptr && *aux.skip_a <= *aux.skip_b) return;
                const sycl::sub_group sg = it.get_sub_group();
                const int tid = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int64_t sg_id = (int64_t) it.get_group(0) * kSgPerWg + (int64_t) sg.get_group_linear_id();
                const int64_t row0 = sg_id * R;
                const bool active = row0 < rows_all;
                const bool is_aux = (R == 1) && (row0 == n_out);
                const auto* xv = reinterpret_cast<const sycl::float4*>(x);
                if constexpr (R == 1) {
                    const auto* wr = active ? reinterpret_cast<const sycl::uint4*>(
                                                  is_aux && aux.w != nullptr ? aux.w : (w + (size_t) row0 * (size_t) n_in))
                                            : nullptr;
                    float acc0[NT], acc1[NT];
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

                    for (int64_t v0 = 0; v0 < n_vec; v0 += (int64_t) SG * 2) {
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
                            if (v + SG < n_vec) {
                                const sycl::uint4 wa = wr[v];
                                const sycl::uint4 wb = wr[v + SG];
                                #pragma unroll
                                for (int k = 0; k < NT; ++k) {
                                    if (k < n_tok) {
                                        const size_t base = (size_t) k * (size_t) kTileF4;
                                        acc0[k] = bf16_vec8_fma(wa, x_slm[base + (size_t) (2 * lane)],
                                                                x_slm[base + (size_t) (2 * lane + 1)], acc0[k]);
                                        acc1[k] = bf16_vec8_fma(wb, x_slm[base + (size_t) (2 * (lane + SG))],
                                                                x_slm[base + (size_t) (2 * (lane + SG) + 1)], acc1[k]);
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
                        for (int k = 0; k < NT; ++k) acc0[k] = sg_sum<SG>(sg, acc0[k] + acc1[k]);
                        if (lane == 0) {
                            #pragma unroll
                            for (int k = 0; k < NT; ++k) {
                                if (k < n_tok) {
                                    if (is_aux) aux.y[(size_t) k * (size_t) aux.ldy] = acc0[k];
                                    else y[(size_t) k * (size_t) ldy + row0] = acc0[k];
                                }
                            }
                        }
                    }
                } else {
                    const bool is_aux0 = active && aux.w != nullptr && row0 == n_out;
                    const bool is_aux1 = active && aux.w != nullptr && (row0 + 1) == n_out;
                    const bool has1 = active && ((row0 + 1) < n_out || is_aux1);
                    const auto* wr0 = active
                                          ? reinterpret_cast<const sycl::uint4*>(
                                                is_aux0 ? aux.w : (w + (size_t) row0 * (size_t) n_in))
                                          : nullptr;
                    const auto* wr1 = active
                                          ? reinterpret_cast<const sycl::uint4*>(
                                                is_aux1 ? aux.w : (w + (size_t) (has1 ? row0 + 1 : (is_aux0 ? 0 : row0)) * (size_t) n_in))
                                          : nullptr;
                    float acc0[NT], acc1[NT];
                    #pragma unroll
                    for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

                    for (int64_t v0 = 0; v0 < n_vec; v0 += (int64_t) SG * 2) {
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
                            const int64_t va = v0 + lane;
                            if (va < n_vec) {
                                const sycl::uint4 wa0 = wr0[va];
                                const sycl::uint4 wa1 = wr1[va];
                                #pragma unroll
                                for (int k = 0; k < NT; ++k) {
                                    if (k < n_tok) {
                                        const size_t base = (size_t) k * (size_t) kTileF4;
                                        const sycl::float4 x0 = x_slm[base + (size_t) (2 * lane)];
                                        const sycl::float4 x1 = x_slm[base + (size_t) (2 * lane + 1)];
                                        acc0[k] = bf16_vec8_fma(wa0, x0, x1, acc0[k]);
                                        acc1[k] = bf16_vec8_fma(wa1, x0, x1, acc1[k]);
                                    }
                                }
                            }
                            const int64_t vb = va + SG;
                            if (vb < n_vec) {
                                const sycl::uint4 wb0 = wr0[vb];
                                const sycl::uint4 wb1 = wr1[vb];
                                #pragma unroll
                                for (int k = 0; k < NT; ++k) {
                                    if (k < n_tok) {
                                        const size_t base = (size_t) k * (size_t) kTileF4;
                                        const sycl::float4 x0 = x_slm[base + (size_t) (2 * (lane + SG))];
                                        const sycl::float4 x1 = x_slm[base + (size_t) (2 * (lane + SG) + 1)];
                                        acc0[k] = bf16_vec8_fma(wb0, x0, x1, acc0[k]);
                                        acc1[k] = bf16_vec8_fma(wb1, x0, x1, acc1[k]);
                                    }
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }

                    if (active) {
                        #pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            acc0[k] = sg_sum<SG>(sg, acc0[k]);
                            acc1[k] = sg_sum<SG>(sg, acc1[k]);
                        }
                        if (lane == 0) {
                            #pragma unroll
                            for (int k = 0; k < NT; ++k) {
                                if (k < n_tok) {
                                    if (is_aux0) aux.y[(size_t) k * (size_t) aux.ldy] = acc0[k];
                                    else y[(size_t) k * (size_t) ldy + row0] = acc0[k];
                                    if (has1) {
                                        if (is_aux1) aux.y[(size_t) k * (size_t) aux.ldy] = acc1[k];
                                        else y[(size_t) k * (size_t) ldy + row0 + 1] = acc1[k];
                                    }
                                }
                            }
                        }
                    }
                }
                }
    }
};

template<int NT, int SG, int R, int kSgPerWg>
sycl::event launch_mmvf_multi_vec_slm(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y,
                                      int64_t ldy, int n_in, int64_t n_out, int n_tok_arg, MmvfAux aux = {}) {
    using K = MmvfMultiVecSlmKernel<NT, SG, R, kSgPerWg>;
    const int64_t rows_all = n_out + (aux.w != nullptr ? 1 : 0);
    const int64_t n_sg = (rows_all + R - 1) / R;
    const size_t n_wg = (size_t) ((n_sg + kSgPerWg - 1) / kSgPerWg);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> x_slm(sycl::range<1>((size_t) NT * (size_t) K::kTileF4), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * K::wg_threads, K::wg_threads),
            K{x, w, y, ldy, n_in, n_out, rows_all, n_in >> 3, ldx >> 2, n_tok_arg, aux, x_slm});
    });
}

// Multi-token (NT in 2..8) fused SLM BF16 GEMV (+ optional auxiliary BF16 GEMV) and MIX2 v2 Group128 Hadamard
// activation quantization of `x` into `(xq_out, xs_out)` in one launch. GEMV work-groups (< n_gemv_wg) execute the
// SLM-cached BF16 dot products; trailing work-groups (>= n_gemv_wg) quantize `(t, blk)` blocks in registers with no
// barriers, keeping work-group control flow uniform across barriers.
template<int NT, int SG, int B, int kSgPerWg>
struct MmvfMultiVecSlmHadQuantV2Kernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static_assert(B == 0 || B == 128 || B == 256, "fwht block width");
    static constexpr int kTileF4 = 4 * SG;
    static constexpr size_t wg_threads = (size_t) kSgPerWg * (size_t) SG;
    static constexpr int kBlockK = 128;
    static constexpr int kBlk = (B == 0) ? kBlockK : B;
    static constexpr int kNvTot = kBlk / SG;
    static constexpr int kNvGrp = kBlockK / SG;
    static constexpr int kGrps = kBlk / kBlockK;
    const float* x;
    const uint16_t* w;
    float* y;
    int64_t ldy;
    const uint16_t* w_aux;
    float* y_aux;
    int64_t ldy_aux;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* xq_out;
    float* xs_out;
    int n_in;
    int64_t n_out;
    int64_t rows_all;
    int64_t n_vec;
    int64_t ldx4;
    int64_t ldx;
    int n_tok;
    int64_t n_gemv_wg;
    float inv_sqrt_b;
    sycl::local_accessor<sycl::float4, 1> x_slm;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int tid = (int) it.get_local_id(0);
            const int lane = (int) sg.get_local_linear_id();
            const int64_t wg_id = (int64_t) it.get_group(0);
            if (wg_id < n_gemv_wg) {
                const int64_t row = wg_id * kSgPerWg + (int64_t) sg.get_group_linear_id();
                const bool active = row < rows_all;
                const bool is_aux = active && row >= n_out;
                const int64_t rr = is_aux ? (row - n_out) : row;
                const auto* xv = reinterpret_cast<const sycl::float4*>(x);
                const auto* wr = active ? reinterpret_cast<const sycl::uint4*>(
                                              (is_aux ? w_aux : w) + (size_t) rr * (size_t) n_in)
                                        : nullptr;
                float acc0[NT], acc1[NT];
#pragma unroll
                for (int k = 0; k < NT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

                for (int64_t v0 = 0; v0 < n_vec; v0 += (int64_t) SG * 2) {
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
                        if (v + SG < n_vec) {
                            const sycl::uint4 wa = wr[v];
                            const sycl::uint4 wb = wr[v + SG];
#pragma unroll
                            for (int k = 0; k < NT; ++k) {
                                if (k < n_tok) {
                                    const size_t base = (size_t) k * (size_t) kTileF4;
                                    acc0[k] = bf16_vec8_fma(wa, x_slm[base + (size_t) (2 * lane)],
                                                            x_slm[base + (size_t) (2 * lane + 1)], acc0[k]);
                                    acc1[k] = bf16_vec8_fma(wb, x_slm[base + (size_t) (2 * (lane + SG))],
                                                            x_slm[base + (size_t) (2 * (lane + SG) + 1)], acc1[k]);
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
                    for (int k = 0; k < NT; ++k) acc0[k] = sg_sum<SG>(sg, acc0[k] + acc1[k]);
                    if (lane == 0) {
#pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            if (k < n_tok) {
                                if (is_aux) y_aux[(size_t) k * (size_t) ldy_aux + rr] = acc0[k];
                                else y[(size_t) k * (size_t) ldy + rr] = acc0[k];
                            }
                        }
                    }
                }
                return;
            }
            constexpr float kInv127 = 1.0f / 127.0f;
            const int64_t hq_sg = (wg_id - n_gemv_wg) * kSgPerWg + (int64_t) sg.get_group_linear_id();
            const int nblk = n_in / kBlk;
            const int64_t total_hq = (int64_t) n_tok * (int64_t) nblk;
            if (hq_sg >= total_hq) return;
            const int t = (int) (hq_sg / nblk);
            const int blk = (int) (hq_sg - (int64_t) t * nblk);
            const int bbase = blk * kBlk;
            const float* xt = x + (size_t) t * (size_t) ldx;
            float v[kNvTot];
#pragma unroll
            for (int j = 0; j < kNvTot; ++j) {
                const int col = bbase + j * SG + lane;
                float val = xt[col];
                if constexpr (B > 0) {
                    if (smooth_inv != nullptr) val = val * smooth_inv[col];
                    if (sign_u8 != nullptr) {
                        const bool neg = ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u;
                        if (neg) val = -val;
                    }
                }
                v[j] = val;
            }
            if constexpr (B > 0) {
                xe::hadamard_sub_group_block<kBlk, SG>(sg, lane, v);
            }
            int8_t* xqt = xq_out + (size_t) t * (size_t) n_in;
            float* xst = xs_out + (size_t) t * (size_t) (n_in / kBlockK);
#pragma unroll
            for (int sg_i = 0; sg_i < kGrps; ++sg_i) {
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    float val = v[sg_i * kNvGrp + j];
                    if constexpr (B > 0) val *= inv_sqrt_b;
                    v[sg_i * kNvGrp + j] = val;
                    amax = sycl::fmax(amax, sycl::fabs(val));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sx = amax * kInv127;
                const float inv = (sx == 0.0f) ? 0.0f : (1.0f / sx);
                const int g = blk * kGrps + sg_i;
                if (lane == 0) xst[g] = (sx == 0.0f) ? 0.0f : sx;
                int8_t* qr = xqt + bbase + static_cast<ptrdiff_t>(sg_i) * kBlockK;
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    qr[j * SG + lane] = (sx == 0.0f) ? int8_t{0} : mmvf_quant_i8(v[sg_i * kNvGrp + j] * inv);
                }
            }
        }
    }
};

#if MMVF_ESIMD_BODY
namespace mmvf_esimd {
using namespace sycl::ext::intel::esimd;
namespace esimd_exp = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 128> dpas_bf16(const simd<float, 128>& acc,
                                                                       const simd<uint32_t, 128>& b,
                                                                       const simd<uint32_t, 64>& a) {
    return xmx::dpas<8, 8, float, float, uint32_t, uint32_t, xmx::dpas_argument_type::bf16,
                     xmx::dpas_argument_type::bf16>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 16> bf16_rne_16(simd<float, 16> f) {
    const simd<uint32_t, 16> i = f.template bit_cast_view<uint32_t>();
    const simd_mask<16> is_nan = (i & 0x7FFFFFFFu) > 0x7F800000u;
    simd<uint32_t, 16> r = (i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u;
    r.merge((i >> 16u) | 64u, is_nan);
    return simd<uint16_t, 16>(r);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void fwht128_reg(simd<float, 128>& v) {
    {
        const simd<float, 64> a = v.template select<64, 2>(0);
        const simd<float, 64> b = v.template select<64, 2>(1);
        v.template select<64, 2>(0) = a + b;
        v.template select<64, 2>(1) = a - b;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const simd<float, 32> a = v.template select<32, 4>(i);
        const simd<float, 32> b = v.template select<32, 4>(i + 2);
        v.template select<32, 4>(i) = a + b;
        v.template select<32, 4>(i + 2) = a - b;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const simd<float, 16> a = v.template select<16, 8>(i);
        const simd<float, 16> b = v.template select<16, 8>(i + 4);
        v.template select<16, 8>(i) = a + b;
        v.template select<16, 8>(i + 4) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const simd<float, 8> a = v.template select<8, 1>(g * 16);
        const simd<float, 8> b = v.template select<8, 1>(g * 16 + 8);
        v.template select<8, 1>(g * 16) = a + b;
        v.template select<8, 1>(g * 16 + 8) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const simd<float, 16> a = v.template select<16, 1>(g * 32);
        const simd<float, 16> b = v.template select<16, 1>(g * 32 + 16);
        v.template select<16, 1>(g * 32) = a + b;
        v.template select<16, 1>(g * 32 + 16) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const simd<float, 32> a = v.template select<32, 1>(g * 64);
        const simd<float, 32> b = v.template select<32, 1>(g * 64 + 32);
        v.template select<32, 1>(g * 64) = a + b;
        v.template select<32, 1>(g * 64 + 32) = a - b;
    }
    {
        const simd<float, 64> a = v.template select<64, 1>(0);
        const simd<float, 64> b = v.template select<64, 1>(64);
        v.template select<64, 1>(0) = a + b;
        v.template select<64, 1>(64) = a - b;
    }
}
}  // namespace mmvf_esimd
#endif

// Intel Xe2 ESIMD split-BF16 XMX dpas + fused FWHT-128 INT8 quantization (T = 2..8):
// Replaces scalar SLM-staged BF16 GEMV + sub-group FWHT with hardware-transposed lsc_load_2d + split-BF16 XMX dpas
// (preserving ~1e-5 FP32 accuracy from a single weight read) and register-only 7-stage FWHT-128.
struct MmvfMultiXmxHadQuantV2EsimdKernel {
    static constexpr int kThreads = 8;
    [[maybe_unused]] static constexpr uint32_t kLocal = static_cast<uint32_t>(kThreads) * 512u;

    const float* x;
    const uint16_t* w;
    float* y;
    int64_t ldy;
    const uint16_t* w_aux;
    float* y_aux;
    int64_t ldy_aux;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* xq_out;
    float* xs_out;
    int n_in;
    int64_t n_out;
    int64_t n_aux;
    int64_t ldx;
    int n_tok;
    int64_t n_gemv_wg;
    int64_t n_aux_wg;
    float inv_sqrt_b;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !MMVF_ESIMD_BODY
        (void) ndi;
#else
        using namespace mmvf_esimd;
        slm_init<kLocal>();
        const int64_t wg = static_cast<int64_t>(ndi.get_group(0));
        const int tid = static_cast<int>(ndi.get_local_id(0));

        if (wg < n_gemv_wg) {
            const int64_t row0 = wg * 16;
            const auto* w_u32 = reinterpret_cast<const uint32_t*>(w);
            const bool aligned_2d =
                ((reinterpret_cast<uintptr_t>(w) & 63u) == 0u) && ((n_in & 31) == 0);
            const uint32_t slm_t_off = static_cast<uint32_t>(tid) * 512u;
            const simd<uint32_t, 8> k_lane(0u, 1u);
            const simd<uint32_t, 8> off_lo = simd<uint32_t, 8>(slm_t_off) + k_lane * 64u;
            const unsigned sw_b = static_cast<unsigned>(n_in * 2 - 1);
            const unsigned sh = static_cast<unsigned>(n_out - 1);

            simd<float, 128> acc = 0.0f;
            for (int k0 = tid * 16; k0 < n_in; k0 += kThreads * 16) {
                simd<uint32_t, 64> a_hi = 0u;
                simd<uint32_t, 64> a_lo = 0u;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const simd<float, 16> xf =
                            block_load<float, 16>(x + static_cast<size_t>(k) * static_cast<size_t>(ldx) + k0);
                        simd<uint16_t, 16> h16 = bf16_rne_16(xf);
                        simd<uint32_t, 16> hf_bits = simd<uint32_t, 16>(h16) << 16u;
                        const simd<float, 16> lo_f = xf - hf_bits.template bit_cast_view<float>();
                        simd<uint16_t, 16> l16 = bf16_rne_16(lo_f);
                        a_hi.template select<8, 1>(k * 8) = h16.template bit_cast_view<uint32_t>();
                        a_lo.template select<8, 1>(k * 8) = l16.template bit_cast_view<uint32_t>();
                    }
                }
                simd<uint32_t, 128> b_mat;
                if (aligned_2d) {
                    b_mat = esimd_exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, esimd_exp::cache_hint::cached,
                                                   esimd_exp::cache_hint::cached>(
                        w_u32, sw_b, sh, sw_b, k0 >> 1, static_cast<int>(row0));
                } else {
                    simd<uint32_t, 64> w_lo, w_hi;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        w_lo.template select<8, 1>(r * 8) = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(row0 + r) * n_in + k0));
                        w_hi.template select<8, 1>(r * 8) = block_load<uint32_t, 8>(
                            reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(row0 + 8 + r) * n_in + k0));
                    }
                    esimd_exp::lsc_slm_scatter<uint32_t, 8>(off_lo, w_lo);
                    esimd_exp::lsc_slm_scatter<uint32_t, 8>(off_lo + 32u, w_hi);
                    b_mat = slm_block_load<uint32_t, 128>(slm_t_off);
                }
                acc = dpas_bf16(acc, b_mat, a_hi);
                acc = dpas_bf16(acc, b_mat, a_lo);
            }

            if (!aligned_2d) barrier();
            const uint32_t stride_b = (n_tok <= 4) ? 256u : 512u;
            if (n_tok <= 4) {
                slm_block_store<float, 64>(static_cast<uint32_t>(tid) * 256u, acc.template select<64, 1>(0));
            } else {
                slm_block_store<float, 128>(static_cast<uint32_t>(tid) * 512u, acc);
            }
            barrier();
            if (tid < n_tok) {
                const uint32_t k_off = static_cast<uint32_t>(tid) * 64u;
                simd<float, 16> sum = slm_block_load<float, 16>(k_off);
#pragma unroll
                for (int t = 1; t < kThreads; ++t) {
                    sum += slm_block_load<float, 16>(static_cast<uint32_t>(t) * stride_b + k_off);
                }
                block_store<float, 16>(y + static_cast<size_t>(tid) * static_cast<size_t>(ldy) + row0, sum);
            }
            return;
        }

        if (wg < n_gemv_wg + n_aux_wg) {
            const int64_t ar = wg - n_gemv_wg;
            simd<float, 8> acc = 0.0f;
            for (int k0 = tid * 32; k0 < n_in; k0 += kThreads * 32) {
                const simd<uint16_t, 32> raw = block_load<uint16_t, 32>(w_aux + static_cast<size_t>(ar) * n_in + k0);
                simd<uint32_t, 32> wb = simd<uint32_t, 32>(raw) << 16u;
                const simd<float, 32> wf = wb.template bit_cast_view<float>();
                for (int k = 0; k < n_tok; ++k) {
                    const simd<float, 32> xf =
                        block_load<float, 32>(x + static_cast<size_t>(k) * static_cast<size_t>(ldx) + k0);
                    acc[k] += reduce<float>(wf * xf, std::plus<>{});
                }
            }
            slm_block_store<float, 8>(static_cast<uint32_t>(tid) * 32u, acc);
            barrier();
            if (tid < n_tok) {
                float s = 0.0f;
#pragma unroll
                for (int t = 0; t < kThreads; ++t) {
                    s += slm_block_load<float, 8>(static_cast<uint32_t>(t) * 32u)[tid];
                }
                y_aux[static_cast<size_t>(tid) * static_cast<size_t>(ldy_aux) + ar] = s;
            }
            return;
        }

        const int nblk = n_in / 128;
        const int64_t total_hq = static_cast<int64_t>(n_tok) * nblk;
        const int64_t hq_id = (wg - n_gemv_wg - n_aux_wg) * kThreads + tid;
        if (hq_id >= total_hq) return;
        const int t = static_cast<int>(hq_id / nblk);
        const int blk = static_cast<int>(hq_id - static_cast<int64_t>(t) * nblk);
        const int bbase = blk * 128;
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(ldx) + bbase;

        simd<float, 128> v;
        v.template select<32, 1>(0) = block_load<float, 32>(xt + 0);
        v.template select<32, 1>(32) = block_load<float, 32>(xt + 32);
        v.template select<32, 1>(64) = block_load<float, 32>(xt + 64);
        v.template select<32, 1>(96) = block_load<float, 32>(xt + 96);

        if (smooth_inv != nullptr) {
            const float* sp = smooth_inv + bbase;
            v.template select<32, 1>(0) *= block_load<float, 32>(sp + 0);
            v.template select<32, 1>(32) *= block_load<float, 32>(sp + 32);
            v.template select<32, 1>(64) *= block_load<float, 32>(sp + 64);
            v.template select<32, 1>(96) *= block_load<float, 32>(sp + 96);
        }
        if (sign_u8 != nullptr) {
            const simd<uint8_t, 16> sb = block_load<uint8_t, 16>(sign_u8 + (bbase >> 3));
            const simd<uint32_t, 8> bit_sh(0u, 1u);
            simd<uint32_t, 128> bits;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const uint32_t byte_v = sb[b];
                bits.template select<8, 1>(b * 8) = (byte_v >> bit_sh) & 1u;
            }
            simd<uint32_t, 128> vu = v.template bit_cast_view<uint32_t>();
            vu ^= (bits << 31u);
            v = vu.template bit_cast_view<float>();
        }

        fwht128_reg(v);
        v *= inv_sqrt_b;
        const float amax = hmax<float>(abs(v));
        const float sx = amax * (1.0f / 127.0f);
        xs_out[static_cast<size_t>(t) * static_cast<size_t>(nblk) + blk] = sx;
        int8_t* dst = xq_out + static_cast<size_t>(t) * static_cast<size_t>(n_in) + bbase;
        if (sx == 0.0f) {
            const simd<int8_t, 32> z(0);
            block_store<int8_t, 32>(dst + 0, z);
            block_store<int8_t, 32>(dst + 32, z);
            block_store<int8_t, 32>(dst + 64, z);
            block_store<int8_t, 32>(dst + 96, z);
        } else {
            const float inv = 1.0f / sx;
            simd<float, 128> qf = rnde<float>(v * inv);
            qf = max(min(qf, simd<float, 128>(127.0f)), simd<float, 128>(-127.0f));
            simd<int32_t, 128> q32(qf);
            simd<int8_t, 128> qi(q32);
            block_store<int8_t, 32>(dst + 0, qi.template select<32, 1>(0));
            block_store<int8_t, 32>(dst + 32, qi.template select<32, 1>(32));
            block_store<int8_t, 32>(dst + 64, qi.template select<32, 1>(64));
            block_store<int8_t, 32>(dst + 96, qi.template select<32, 1>(96));
        }
#endif
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

bool mmvf_esimd_hq_enabled(const sycl::device& d) {
    static const int mode = strata::env_auto("MMVF_ESIMD_HQ");
    if (mode == 0) return false;
    static core::PerDevice<bool> usable;
    return usable.get(d, [&d] {
        return xe::int8_dpas16(d) && d.get_info<sycl::info::device::local_mem_size>() >= 8192u;
    });
}

template<int NT, int SG, int B>
sycl::event launch_mmvf_multi_vec_slm_hq(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y,
                                         int64_t ldy, int n_in, int64_t n_out, int n_tok_arg, const uint16_t* w_aux,
                                         float* y_aux, int64_t ldy_aux, int64_t n_aux, const float* smooth_inv,
                                         const uint8_t* sign_u8, int8_t* xq_out, float* xs_out, float inv_sqrt_b) {
    constexpr int kSgPerWg = 64 / SG;
    using K = MmvfMultiVecSlmHadQuantV2Kernel<NT, SG, B, kSgPerWg>;
    const int64_t rows_all = n_out + n_aux;
    const int64_t n_gemv_wg = (rows_all + kSgPerWg - 1) / kSgPerWg;
    const int64_t total_hq = (int64_t) n_tok_arg * (int64_t) (n_in / K::kBlk);
    const int64_t n_hq_wg = (total_hq + kSgPerWg - 1) / kSgPerWg;
    const size_t n_wg = (size_t) (n_gemv_wg + n_hq_wg);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> x_slm(sycl::range<1>((size_t) NT * (size_t) K::kTileF4), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wg * K::wg_threads, K::wg_threads),
            K{x, w, y, ldy, w_aux, y_aux, ldy_aux, smooth_inv, sign_u8, xq_out, xs_out, n_in, n_out, rows_all,
              n_in >> 3, ldx >> 2, ldx, n_tok_arg, n_gemv_wg, inv_sqrt_b, x_slm});
    });
}

// ---------------------------------------------------------------- 4-vendor split-BF16 small-batch MMA (T=4..8)
// Preserves FP32 activation accuracy (~1e-5 relative error) by splitting each FP32 input into x_hi + x_lo BF16
// halves and accumulating both against a single DRAM load of BF16 weights W.
// P=0: Intel Xe2 XMX16 (8x16x16 / SG=16, 256 GRF), P=1: Intel Alchemist XMX8 (8x8x16 / SG=8),
// P=2: NVIDIA sm_80+ TC (16x16x16 / SG=32), P=3: AMD RDNA3/4 WMMA (16x16x16 / SG=32).
namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using bf16_t = sycl::ext::oneapi::bfloat16;

template<typename T, typename U>
inline auto mmvf_local_as(
    sycl::multi_ptr<U, sycl::access::address_space::local_space, sycl::access::decorated::no> p) {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(V(p));
}

template<int TM_, int TN_, int TK_, int SG_, bool PACKED_>
struct MmvfBf16JmOps {
    static constexpr int TM = TM_, TN = TN_, TK = TK_, SG = SG_;
    static constexpr bool PACKED = PACKED_;
    static constexpr auto kBLayout = PACKED ? mx::layout::ext_intel_packed : mx::layout::col_major;
    using LocalU16 = sycl::multi_ptr<uint16_t, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    using LocalF32 = sycl::multi_ptr<float, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    using A = mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::a, TM, TK, mx::layout::row_major>;
    using Bc = mx::joint_matrix<sycl::sub_group, bf16_t, mx::use::b, TK, TN, kBLayout>;
    using C = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN>;
    static void zero(sycl::sub_group sg, C& c) { mx::joint_matrix_fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A& a, LocalU16 local_p, size_t ld) {
        mx::joint_matrix_load(sg, a, mmvf_local_as<bf16_t>(local_p), ld);
    }
    static void load_b(sycl::sub_group sg, Bc& b, LocalU16 local_p, size_t ld) {
        mx::joint_matrix_load(sg, b, mmvf_local_as<bf16_t>(local_p), ld);
    }
    static void mad(sycl::sub_group sg, C& c, A& a, Bc& b) { mx::joint_matrix_mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C& c, LocalF32 local_p, size_t ld) {
        mx::joint_matrix_store(sg, c, local_p, ld, mx::layout::row_major);
    }
};

#if STRATA_AMD_WMMA
struct MmvfBf16WmOps {
    static constexpr int TM = 16, TN = 16, TK = 16, SG = 32;
    static constexpr bool PACKED = false;
    using LocalU16 = sycl::multi_ptr<uint16_t, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    using LocalF32 = sycl::multi_ptr<float, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    using A = xe::wmma::A<uint16_t>;
    using Bc = xe::wmma::Bc<uint16_t>;
    using C = xe::wmma::C;
    static void zero(sycl::sub_group sg, C& c) { xe::wmma::fill(sg, c, 0.0f); }
    static void load_a(sycl::sub_group sg, A& a, LocalU16 local_p, size_t ld) {
        xe::wmma::load<uint16_t>(sg, a, local_p, ld);
    }
    static void load_b(sycl::sub_group sg, Bc& b, LocalU16 local_p, size_t ld) {
        xe::wmma::load<uint16_t>(sg, b, local_p, ld);
    }
    static void mad(sycl::sub_group sg, C& c, A& a, Bc& b) { xe::wmma::mad(sg, c, a, b, c); }
    static void store(sycl::sub_group sg, C& c, LocalF32 local_p, size_t ld) { xe::wmma::store(sg, c, local_p, ld); }
};
#else
using MmvfBf16WmOps = MmvfBf16JmOps<16, 16, 16, 32, false>;
#endif

template<int P> struct MmvfBf16Path;
template<> struct MmvfBf16Path<0> { using Ops = MmvfBf16JmOps<8, 16, 16, 16, true>;  static constexpr int WGN = 2; };
template<> struct MmvfBf16Path<1> { using Ops = MmvfBf16JmOps<8, 8, 16, 8, true>;    static constexpr int WGN = 4; };
template<> struct MmvfBf16Path<2> { using Ops = MmvfBf16JmOps<16, 16, 16, 32, false>; static constexpr int WGN = 2; };
template<> struct MmvfBf16Path<3> { using Ops = MmvfBf16WmOps;                        static constexpr int WGN = 2; };

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
[[maybe_unused]] constexpr bool built_mmvf_bf16_path(int p) {
    return p == 2 && (STRATA_NV_ARCH == 0 || STRATA_NV_ARCH >= 800);
}
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
[[maybe_unused]] constexpr bool built_mmvf_bf16_path(int p) { return p == 3 && STRATA_AMD_WMMA; }
#else
[[maybe_unused]] constexpr bool built_mmvf_bf16_path(int p) { return p == 0 || p == 1; }
#endif

int detect_mmvf_bf16_path(const sycl::device& d) {
    static core::PerDevice<int> cache;
    return cache.get(d, [&d] {
        if (no_xmx() || no_bf16_mma()) return -1;
        if (has_form(d, MatrixForm::wmma)) return 3;
        struct S { int m, n, k, sg; };
        const S shapes[] = {{8, 16, 16, 16}, {8, 8, 16, 8}, {16, 16, 16, 32}};
        for (int i = 0; i < 3; ++i) {
            const S& s = shapes[i];
            if (!xe::has_sub_group(d, (size_t) s.sg)) continue;
            for (const auto& c : matrix_combinations(d)) {
                const bool m = c.msize == (size_t) s.m || (c.msize == 0 && c.max_msize >= (size_t) s.m);
                const bool n = c.nsize == (size_t) s.n || (c.nsize == 0 && c.max_nsize >= (size_t) s.n);
                const bool k = c.ksize == (size_t) s.k || (c.ksize == 0 && c.max_ksize >= (size_t) s.k);
                if (c.atype == mx::matrix_type::bf16 && c.btype == mx::matrix_type::bf16 &&
                    c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 && m && n && k)
                    return i;
            }
        }
        return -1;
    });
}

template<int P>
struct MmvfSmallMmaKernel {
    using Path = MmvfBf16Path<P>;
    using Ops = typename Path::Ops;
    static constexpr int TM = Ops::TM, TN = Ops::TN, TK = Ops::TK, SG = Ops::SG;
    static constexpr int WGN = Path::WGN;
    static constexpr int WG = WGN * SG;
    static constexpr int BN = WGN * TN;   // 32 output rows per WG
    static constexpr int BK = 32;
    static constexpr int LD = BK + 8;     // 40 (16B-aligned, bank-conflict padded)
    static constexpr size_t kABBytes = (size_t) (2 * TM + BN) * (size_t) LD * 2u;
    static constexpr size_t kOutBytes = (size_t) WGN * (size_t) (TM * TN) * 4u;
    static constexpr size_t kSmemBytes = kABBytes > kOutBytes ? kABBytes : kOutBytes;
    static constexpr size_t kSmemV4 = (kSmemBytes + 15u) / 16u;

    const float* x;
    int64_t ldx;
    const uint16_t* w;
    float* y;
    int64_t ldy;
    int n_in;
    int64_t n_out;
    int n_tok;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;

    void body(sycl::nd_item<1> it) const {
#if defined(__SYCL_DEVICE_ONLY__)
        if constexpr (!built_mmvf_bf16_path(P)) {
            (void) it;
            return;
        } else {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int64_t n0 = (int64_t) it.get_group(0) * BN;
        const int tid = (int) it.get_local_id(0);
        const int sg_n = (int) sg.get_group_linear_id();
        const int lane = (int) sg.get_local_linear_id();

        const auto sm_base = smem.template get_multi_ptr<sycl::access::decorated::no>();
        const auto s_a_hi = mmvf_local_as<uint16_t>(sm_base);
        const auto s_a_lo = s_a_hi + (ptrdiff_t) TM * LD;
        const auto s_b = s_a_lo + (ptrdiff_t) TM * LD;

        typename Ops::C acc;
        Ops::zero(sg, acc);

        constexpr int kBk4 = BK / 4;   // 8 float4s per row
        constexpr int kBk8 = BK / 8;   // 4 uint16x8s per row
        const auto* xv = reinterpret_cast<const sycl::float4*>(x);
        const int64_t ldx4 = ldx >> 2;

        for (int k0 = 0; k0 < n_in; k0 += BK) {
            for (int idx = tid; idx < TM * kBk4; idx += WG) {
                const int r = idx / kBk4;
                const int c4 = idx - r * kBk4;
                const ptrdiff_t off = (ptrdiff_t) r * LD + (ptrdiff_t) c4 * 4;
                if (r < n_tok) {
                    const sycl::float4 f = xv[(size_t) r * (size_t) ldx4 + (size_t) (k0 / 4 + c4)];
                    const float vals[4] = {f.x(), f.y(), f.z(), f.w()};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint16_t hi = bf16_from_f32(vals[e]);
                        const uint16_t lo = bf16_from_f32(vals[e] - f32_from_bf16(hi));
                        s_a_hi[off + (ptrdiff_t) e] = hi;
                        s_a_lo[off + (ptrdiff_t) e] = lo;
                    }
                } else {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        s_a_hi[off + (ptrdiff_t) e] = 0u;
                        s_a_lo[off + (ptrdiff_t) e] = 0u;
                    }
                }
            }
            for (int idx = tid; idx < BN * kBk8; idx += WG) {
                const int r = idx / kBk8;
                const int c8 = idx - r * kBk8;
                const int64_t row = n0 + r;
                const sycl::vec<uint16_t, 8> v =
                    row < n_out ? *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
                                      w + (size_t) row * (size_t) n_in + (size_t) (k0 + c8 * 8))
                                : sycl::vec<uint16_t, 8>((uint16_t) 0u);
                if constexpr (Ops::PACKED) {
                    const auto s_b32 = mmvf_local_as<uint32_t>(s_b);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int kp = c8 * 4 + p;
                        s_b32[(ptrdiff_t) kp * BN + (ptrdiff_t) r] =
                            (uint32_t) v[2 * p] | ((uint32_t) v[2 * p + 1] << 16);
                    }
                } else {
                    *mmvf_local_as<sycl::vec<uint16_t, 8>>(s_b + (ptrdiff_t) r * LD + (ptrdiff_t) c8 * 8) = v;
                }
            }
            sycl::group_barrier(grp);

            #pragma unroll
            for (int kk = 0; kk < BK / TK; ++kk) {
                typename Ops::A a_hi, a_lo;
                typename Ops::Bc bf;
                Ops::load_a(sg, a_hi, s_a_hi + (ptrdiff_t) kk * TK, LD);
                Ops::load_a(sg, a_lo, s_a_lo + (ptrdiff_t) kk * TK, LD);
                if constexpr (Ops::PACKED) {
                    Ops::load_b(sg, bf, s_b + ((ptrdiff_t) kk * TK / 2) * (ptrdiff_t) (2 * BN) +
                                            (ptrdiff_t) sg_n * TN * 2,
                                2 * BN);
                } else {
                    Ops::load_b(sg, bf, s_b + (ptrdiff_t) sg_n * TN * LD + (ptrdiff_t) kk * TK, LD);
                }
                Ops::mad(sg, acc, a_hi, bf);
                Ops::mad(sg, acc, a_lo, bf);
            }
            sycl::group_barrier(grp);
        }

        constexpr int kSgElems = TM * TN;
        const auto s_out = mmvf_local_as<float>(sm_base) + (ptrdiff_t) sg_n * kSgElems;
        Ops::store(sg, acc, s_out, TN);
        sycl::group_barrier(grp);
        const int64_t col_base = n0 + (int64_t) (sg_n * TN);
        for (int idx = lane; idx < kSgElems; idx += SG) {
            const int r = idx / TN;
            const int c = idx - r * TN;
            if (r < n_tok && col_base + c < n_out) {
                y[(size_t) r * (size_t) ldy + (size_t) (col_base + c)] = s_out[idx];
            }
        }
        }
#else
        (void) it;
#endif
    }

    [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const requires(P != 0) { body(it); }
    void operator()(sycl::nd_item<1> it) const requires(P == 0) { body(it); }
    auto get(syclex::properties_tag) const requires(P == 0) {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                  syclex::sub_group_size<STRATA_SUB_GROUP(SG)>};
    }
};

template<int P>
sycl::event launch_mmvf_small_mma_p(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y,
                                    int64_t ldy, int n_in, int64_t n_out, int n_tok) {
    using K = MmvfSmallMmaKernel<P>;
    const size_t groups = (size_t) ((n_out + K::BN - 1) / K::BN);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(K::kSmemV4), h);
        h.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{x, ldx, w, y, ldy, n_in, n_out, n_tok, smem});
    });
}

bool mmvf_mma_dispatch(sycl::queue& q, int path, const float* x, int64_t ldx, const uint16_t* w, float* y,
                       int64_t ldy, int n_in, int64_t n_out, int n_tok) {
    switch (path) {
        case 0: launch_mmvf_small_mma_p<0>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok); return true;
        case 1: launch_mmvf_small_mma_p<1>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok); return true;
        case 2: launch_mmvf_small_mma_p<2>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok); return true;
        case 3: launch_mmvf_small_mma_p<3>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok); return true;
        default: return false;
    }
}

bool mmvf_mma_eligible(const sycl::device& d, const float* x, int64_t ldx, const uint16_t* w, int64_t n_in,
                       int64_t n_out, int n_tok, const MmvfAux& aux) {
    static const int mode = strata::env_auto("MMVF_MMA");
    if (mode == 0) return false;
    // Exclude small / router shapes (n_out < 512 or fused aux row) to keep strict FP32 x precision on routing.
    if (aux.w != nullptr || aux.skip_a != nullptr || n_tok < 4 || n_tok > 8 || n_out < 512 || (n_in & 31) != 0 ||
        (ldx & 3) != 0)
        return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0) return false;
    const int p = detect_mmvf_bf16_path(d);
    if (p < 0) return false;
    const size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
    const size_t need = (p == 0 || p == 1) ? MmvfSmallMmaKernel<0>::kSmemBytes : MmvfSmallMmaKernel<2>::kSmemBytes;
    return lmem >= need;
}

bool multi_vec_enabled() {
    static const bool on = [] {
        const char* v = strata::env_get("MMVF_MULTI_VEC");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
bool multi_vec_ok(const float* x, int64_t ldx, const uint16_t* w, int64_t n_in, int64_t n_out, const MmvfAux& aux) {
    const int64_t min_out = 32;
    return multi_vec_enabled() && n_out >= min_out && (n_in & 7) == 0 && (ldx & 3) == 0 &&
           (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0 &&
           (aux.w == nullptr || (reinterpret_cast<uintptr_t>(aux.w) & 15u) == 0);
}

// Single-token fused 3-matrix BF16 GEMV sharing input x (e.g. Q, K, V): R output rows per SG-lane sub-group, each
// sub-group staying within one matrix so there is zero branch divergence inside the K loop.
template<int R, int SG>
struct MmvfT1TripleKernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static constexpr int kSgPerWg = (R == 1) ? (256 / SG) : (128 / SG);
    const float* x;
    const uint16_t* w0;
    float* y0;
    int64_t n_out0;
    const uint16_t* w1;
    float* y1;
    int64_t n_out1;
    const uint16_t* w2;
    float* y2;
    int64_t n_out2;
    int n_in;
    int64_t sg0;
    int64_t sg1;
    int64_t total_sg;
    int64_t n_vec;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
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
            for (; v + SG < n_vec; v += (int64_t) SG * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + SG)], xb1 = xv[2 * (v + SG) + 1];
                for (int r = 0; r < R; ++r) {
                    const sycl::uint4 wa = wr[r][v];
                    const sycl::uint4 wb = wr[r][v + SG];
                    acc0[r] = bf16_vec8_fma(wa, xa0, xa1, acc0[r]);
                    acc1[r] = bf16_vec8_fma(wb, xb0, xb1, acc1[r]);
                }
            }
            if (v < n_vec) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                for (int r = 0; r < R; ++r) acc0[r] = bf16_vec8_fma(wr[r][v], xa0, xa1, acc0[r]);
            }
            for (int r = 0; r < R; ++r) acc0[r] = sg_sum<SG>(sg, acc0[r] + acc1[r]);
            if (lane == 0) {
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) ym[row0 + r] = acc0[r];
                }
            }
            }
    }
};

template<int R, int SG = WARP>
sycl::event launch_mmvf_t1_triple(sycl::queue& q, const float* x,
                                  const uint16_t* w0, float* y0, int64_t n_out0,
                                  const uint16_t* w1, float* y1, int64_t n_out1,
                                  const uint16_t* w2, float* y2, int64_t n_out2, int n_in) {
    using K = MmvfT1TripleKernel<R, SG>;
    const int64_t sg0 = (n_out0 + R - 1) / R;
    const int64_t sg1 = (n_out1 + R - 1) / R;
    const int64_t sg2 = (n_out2 + R - 1) / R;
    const int64_t total_sg = sg0 + sg1 + sg2;
    const size_t n_wg = (size_t) ((total_sg + K::kSgPerWg - 1) / K::kSgPerWg);
    const size_t wg_threads = (size_t) K::kSgPerWg * (size_t) SG;
    return q.parallel_for(
        sycl::nd_range<1>(n_wg * wg_threads, wg_threads),
        K{x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, n_in, sg0, sg1, total_sg, n_in >> 3});
}

// Single-token fused gate + up + SwiGLU BF16 GEMV: R output pairs (2*R weight rows) per SG-lane sub-group, sharing x
// once and computing silu(gate) * up in registers.
template<int R, int SG>
struct MmvfT1SwigluKernel {
    static_assert(SG == 16 || SG == 32, "mmvf sub-group width");
    static constexpr int kSgPerWg = (R == 1) ? (256 / SG) : (128 / SG);
    const float* x;
    const uint16_t* w_gate;
    const uint16_t* w_up;
    float* y;
    int n_in;
    int64_t n_out;
    int64_t n_vec;

    [[sycl::reqd_work_group_size(kSgPerWg * SG), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
            if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
                (void) it;
                return;
            } else {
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
            for (; v + SG < n_vec; v += (int64_t) SG * 2) {
                const sycl::float4 xa0 = xv[2 * v], xa1 = xv[2 * v + 1];
                const sycl::float4 xb0 = xv[2 * (v + SG)], xb1 = xv[2 * (v + SG) + 1];
                for (int r = 0; r < R; ++r) {
                    const sycl::uint4 ga = wg[r][v], gb = wg[r][v + SG];
                    const sycl::uint4 ua = wu[r][v], ub = wu[r][v + SG];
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
                ag0[r] = sg_sum<SG>(sg, ag0[r] + ag1[r]);
                au0[r] = sg_sum<SG>(sg, au0[r] + au1[r]);
            }
            if (lane == 0) {
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) {
                        const float g = ag0[r];
                        y[row0 + r] = (g / (1.0f + sycl::exp(-g))) * au0[r];
                    }
                }
            }
            }
    }
};

template<int R, int SG = WARP>
sycl::event launch_mmvf_t1_swiglu(sycl::queue& q, const float* x, const uint16_t* w_gate, const uint16_t* w_up,
                                  float* y, int n_in, int64_t n_out) {
    using K = MmvfT1SwigluKernel<R, SG>;
    const int64_t n_sg = (n_out + R - 1) / R;
    const size_t n_wg = (size_t) ((n_sg + K::kSgPerWg - 1) / K::kSgPerWg);
    const size_t wg_threads = (size_t) K::kSgPerWg * (size_t) SG;
    return q.parallel_for(sycl::nd_range<1>(n_wg * wg_threads, wg_threads), K{x, w_gate, w_up, y, n_in, n_out, n_in >> 3});
}

// Multi-token form indices for bf16_gemv_fp32_mmvf_multi:
//   0: adaptive-WG vectorized SLM (R=1 row/SG, native SG=16/32)
//   1: legacy 4-rows-per-WG (dispatch_mmvf rows=true)
//   2: vectorized SLM (R=2 rows/SG, native SG=16/32, n_out >= 512)
//   3: 4-vendor split-BF16 small-batch MMA (MmvfSmallMmaKernel, T in 4..8, n_out >= 512, no aux)
// bf16_gemv_fp32_mmvf_multi_tune times all eligible forms per device/shape/T and caches the fastest form.
// XESTRATA_MMVF_ROWS=0|1 fixes form 0 vs 1; XESTRATA_MMVF_MMA=0|1 disables/forces form 3;
// XESTRATA_MMVF_T1=0|1|2|3 fixes the T=1 form.
constexpr uint8_t kMultiVecSlmR1 = 0;
constexpr uint8_t kMultiRows4 = 1;
constexpr uint8_t kMultiVecSlmR2 = 2;
constexpr uint8_t kMultiSmallMma = 3;

struct RowsTable {
    std::mutex mutex;
    std::map<std::pair<int64_t, int64_t>, std::array<uint8_t, 9>> multi_form;  // (n_in, n_out) -> [T] -> form 0..3
    std::map<std::pair<int64_t, int64_t>, int> t1_form;                        // (n_in, n_out) -> 0:wg, 1:vec1, 2:vec2, 3:vec4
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
int mmvf_mma_forced() {
    static const int forced = strata::env_auto("MMVF_MMA");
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
uint8_t multi_form_of(sycl::queue& q, int64_t n_in, int64_t n_out, int n_tok) {
    const int forced = rows_forced();
    if (forced >= 0) return forced == 1 ? kMultiRows4 : kMultiVecSlmR1;
    const int mma = mmvf_mma_forced();
    if (mma == 1) return kMultiSmallMma;
    auto& table = rows_table(q);
    std::lock_guard<std::mutex> lock(table.mutex);
    const auto it = table.multi_form.find({n_in, n_out});
    if (it == table.multi_form.end() || n_tok < 2 || n_tok > 8) return kMultiVecSlmR1;
    const uint8_t f = it->second[(size_t) n_tok];
    if (f == kMultiSmallMma && mma == 0) return kMultiVecSlmR1;
    return f;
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
            case 32: launch_mmvf_rows<32, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            case 64: launch_mmvf_rows<64, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            case 96: launch_mmvf_rows<96, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            case 128: launch_mmvf_rows<128, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            case 160: launch_mmvf_rows<160, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            case 192: launch_mmvf_rows<192, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            case 224: launch_mmvf_rows<224, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
            default: launch_mmvf_rows<256, NT, 4, EXACT>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, aux); break;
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

void dispatch_t1_vec(sycl::queue& q, int form, const float* x, const uint16_t* w, float* y, int64_t n_in,
                     int64_t n_out) {
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    if (sg_w == 16) {
        switch (form) {
            case 1: launch_mmvf_t1_vec<1, 16>(q, x, w, y, (int) n_in, n_out); return;
            case 2: launch_mmvf_t1_vec<2, 16>(q, x, w, y, (int) n_in, n_out); return;
            case 3: launch_mmvf_t1_vec<4, 16>(q, x, w, y, (int) n_in, n_out); return;
            default: dispatch_mmvf<1>(q, x, n_in, w, y, n_out, n_in, n_out, 1); return;
        }
    }
    switch (form) {
        case 1: launch_mmvf_t1_vec<1, 32>(q, x, w, y, (int) n_in, n_out); return;
        case 2: launch_mmvf_t1_vec<2, 32>(q, x, w, y, (int) n_in, n_out); return;
        case 3: launch_mmvf_t1_vec<4, 32>(q, x, w, y, (int) n_in, n_out); return;
        default: dispatch_mmvf<1>(q, x, n_in, w, y, n_out, n_in, n_out, 1); return;
    }
}

// Launch one vectorized multi-token BF16 GEMV variant for native SG (16 or 32) and R (1 or 2).
// For R=1, scales work-group size (64 / 128 / 256 threads) from n_out and max_compute_units so small outputs
// (128, 256: routers, small projections) still populate all compute units with >= 2 WGs/CU.
template<int NT, int SG>
void launch_mmvf_multi_vec_sg(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                              int n_in, int64_t n_out, int n_tok, bool use_r2, const MmvfAux& aux) {
    const auto d = q.get_device();
    const size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
    const size_t need = (size_t) NT * (size_t) (4 * SG) * sizeof(sycl::float4);
    if (lmem < need) {
        launch_mmvf_multi_vec<NT, SG, 1, 256 / SG>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, aux);
        return;
    }
    if (use_r2 && n_out >= 512) {
        launch_mmvf_multi_vec_slm<NT, SG, 2, 128 / SG>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, aux);
        return;
    }
    const int64_t cu = (int64_t) std::max<uint32_t>(1u, d.get_info<sycl::info::device::max_compute_units>());
    const int64_t target_wgs = std::min<int64_t>(2 * cu, 128);
    if (n_out >= target_wgs * (256 / SG)) {
        launch_mmvf_multi_vec_slm<NT, SG, 1, 256 / SG>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, aux);
    } else if (n_out >= target_wgs * (128 / SG)) {
        launch_mmvf_multi_vec_slm<NT, SG, 1, 128 / SG>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, aux);
    } else {
        launch_mmvf_multi_vec_slm<NT, SG, 1, 64 / SG>(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, aux);
    }
}

void multi_dispatch_form(sycl::queue& q, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                         int64_t n_in, int64_t n_out, int n_tok, uint8_t form, const MmvfAux& aux = {}) {
    if (form == kMultiSmallMma && mmvf_mma_eligible(q.get_device(), x, ldx, w, n_in, n_out, n_tok, aux)) {
        if (mmvf_mma_dispatch(q, detect_mmvf_bf16_path(q.get_device()), x, ldx, w, y, ldy, (int) n_in, n_out, n_tok))
            return;
    }
    if (form != kMultiRows4 && n_tok >= 2 && n_tok <= 8 && multi_vec_ok(x, ldx, w, n_in, n_out, aux)) {
        const bool use_r2 = (form == kMultiVecSlmR2);
        const int sg_w = xe::native_sg_16_or_32(q.get_device());
        auto go_multi = [&]<int NT>() {
            if (sg_w == 16) {
                launch_mmvf_multi_vec_sg<NT, 16>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, use_r2, aux);
            } else {
                launch_mmvf_multi_vec_sg<NT, 32>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, use_r2, aux);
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
    const bool rows = (form == kMultiRows4 && n_out >= 64);
    switch (n_tok) {
        case 1: dispatch_mmvf<1, true>(q, x, ldx, w, y, ldy, n_in, n_out, 1, false, aux); break;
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
                               int64_t n_in, int64_t n_out, int n_tok, void* stream, const int32_t* skip_a,
                               const int32_t* skip_b) {
    const bool skip = skip_a != nullptr && skip_b != nullptr;
    if (n_tok == 1 && ldy >= n_out && !skip) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) {   // a wide window: its first 8 rows and the rest (wide
        // instances took VRAM from every run's start; each row's sums are its own either way)
        bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, kVerifyNarrowT, stream, skip_a, skip_b);
        bf16_gemv_fp32_mmvf_multi(x + kVerifyNarrowT * ldx, ldx, w, y + kVerifyNarrowT * ldy, ldy, n_in, n_out,
                                  n_tok - kVerifyNarrowT, stream, skip_a, skip_b);
        return;
    }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    auto& q = queue_for(stream);
    MmvfAux aux;
    if (skip) { aux.skip_a = skip_a; aux.skip_b = skip_b; }
    const uint8_t form = n_tok >= 2 ? multi_form_of(q, n_in, n_out, n_tok) : uint8_t{0};
    multi_dispatch_form(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, form, aux);
    if (!stream) core::Runtime::get().finish(q);
}

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream, int64_t n_out_aux) {
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) return false;   // a wide window: the two products apart
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out < 1 || n_out_aux < 1 || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi_aux: 1..8 rows, even n_in/ldx, aligned pointers");
    auto& q = queue_for(stream);
    if (n_tok == 1) {
        if ((n_in & 7) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
            (reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w_aux) & 15u) != 0)
            return false;
        const int sg_w = xe::native_sg_16_or_32(q.get_device());
        if (sg_w == 16) launch_mmvf_t1_vec_aux<16>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_out_aux);
        else launch_mmvf_t1_vec_aux<32>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_out_aux);
        if (!stream) core::Runtime::get().finish(q);
        return true;
    }
    if (n_out_aux != 1) return false;
    MmvfAux aux;
    aux.w = w_aux;
    aux.y = y_aux;
    aux.ldy = ldy_aux;
    const uint8_t form = multi_form_of(q, n_in, n_out, n_tok);
    if (form == kMultiSmallMma &&
        mmvf_mma_eligible(q.get_device(), x, ldx, w, n_in, n_out, n_tok, MmvfAux{}))
        return false;   // small-batch MMA beats scalar GEMV: run MMA + 1-row aux separately
    multi_dispatch_form(q, x, ldx, w, y, ldy, n_in, n_out, n_tok, form, aux);
    return true;
}

bool bf16_gemv_fp32_mmvf_t1_hadquant_v2(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                                        const uint16_t* w_aux, float* y_aux, int64_t n_out_aux, int fwht_block,
                                        const float* smooth_inv, const uint8_t* sign_u8, int8_t* xq_out,
                                        float* xs_out, void* stream) {
    const bool has_aux = w_aux != nullptr && y_aux != nullptr && n_out_aux > 0;
    if (!has_aux && (w_aux != nullptr || n_out_aux != 0)) return false;
    if (n_in <= 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 || x == nullptr || w == nullptr ||
        y == nullptr || xq_out == nullptr || xs_out == nullptr)
        return false;
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256) return false;
    const int blk = fwht_block == 0 ? 128 : fwht_block;
    if ((n_in % blk) != 0 || (n_in % 128) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0 ||
        (has_aux && (reinterpret_cast<uintptr_t>(w_aux) & 15u) != 0))
        return false;
    auto& q = queue_for(stream);
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    const float inv_sqrt_b = fwht_block > 0 ? (1.0f / std::sqrt((float) fwht_block)) : 1.0f;
    const int64_t n_aux = has_aux ? n_out_aux : 0;
    if (sg_w == 16) {
        if (fwht_block == 128)
            launch_mmvf_t1_vec_aux_hq<16, 128>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_aux, smooth_inv, sign_u8,
                                               xq_out, xs_out, inv_sqrt_b);
        else if (fwht_block == 256)
            launch_mmvf_t1_vec_aux_hq<16, 256>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_aux, smooth_inv, sign_u8,
                                               xq_out, xs_out, inv_sqrt_b);
        else
            launch_mmvf_t1_vec_aux_hq<16, 0>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_aux, smooth_inv, sign_u8,
                                             xq_out, xs_out, inv_sqrt_b);
    } else {
        if (fwht_block == 128)
            launch_mmvf_t1_vec_aux_hq<32, 128>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_aux, smooth_inv, sign_u8,
                                               xq_out, xs_out, inv_sqrt_b);
        else if (fwht_block == 256)
            launch_mmvf_t1_vec_aux_hq<32, 256>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_aux, smooth_inv, sign_u8,
                                               xq_out, xs_out, inv_sqrt_b);
        else
            launch_mmvf_t1_vec_aux_hq<32, 0>(q, x, w, y, w_aux, y_aux, (int) n_in, n_out, n_aux, smooth_inv, sign_u8,
                                             xq_out, xs_out, inv_sqrt_b);
    }
    if (!stream) core::Runtime::get().finish(q);
    return true;
}

bool bf16_gemv_fp32_mmvf_multi_hadquant_v2(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                           int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                           int64_t ldy_aux, int64_t n_out_aux, int fwht_block, const float* smooth_inv,
                                           const uint8_t* sign_u8, int8_t* xq_out, float* xs_out, void* stream) {
    if (n_tok == 1 && ldx == n_in && ldy >= n_out) {
        return bf16_gemv_fp32_mmvf_t1_hadquant_v2(x, w, y, n_in, n_out, w_aux, y_aux, n_out_aux, fwht_block,
                                                  smooth_inv, sign_u8, xq_out, xs_out, stream);
    }
    const bool has_aux = w_aux != nullptr && y_aux != nullptr && n_out_aux > 0;
    if (!has_aux && (w_aux != nullptr || n_out_aux != 0)) return false;
    if (n_tok < 2 || n_tok > 8 || n_in <= 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 || x == nullptr ||
        w == nullptr || y == nullptr || xq_out == nullptr || xs_out == nullptr)
        return false;
    if (fwht_block != 128) return false;
    if ((n_in % 128) != 0 || (ldx & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0 ||
        (has_aux && (reinterpret_cast<uintptr_t>(w_aux) & 15u) != 0))
        return false;
    auto& q = queue_for(stream);
    if ((n_out % 16) == 0 && mmvf_esimd_hq_enabled(q.get_device())) {
        using EK = MmvfMultiXmxHadQuantV2EsimdKernel;
        const int64_t n_gemv_wg = n_out / 16;
        const int64_t n_aux_wg = has_aux ? n_out_aux : 0;
        const int64_t total_hq = static_cast<int64_t>(n_tok) * (n_in / 128);
        const int64_t n_hq_wg = (total_hq + EK::kThreads - 1) / EK::kThreads;
        const size_t n_wg = static_cast<size_t>(n_gemv_wg + n_aux_wg + n_hq_wg);
        const float inv_sqrt_b = 1.0f / std::sqrt(128.0f);
        q.parallel_for(
            sycl::nd_range<1>(n_wg * EK::kThreads, EK::kThreads),
            EK{x, w, y, ldy, w_aux, y_aux, ldy_aux, smooth_inv, sign_u8, xq_out, xs_out, static_cast<int>(n_in), n_out,
               n_aux_wg, ldx, n_tok, n_gemv_wg, n_aux_wg, inv_sqrt_b});
        if (!stream) core::Runtime::get().finish(q);
        return true;
    }
    if (!multi_vec_enabled()) return false;
    const uint8_t form = multi_form_of(q, n_in, n_out, n_tok);
    if (form == kMultiSmallMma &&
        mmvf_mma_eligible(q.get_device(), x, ldx, w, n_in, n_out, n_tok, MmvfAux{}))
        return false;
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    const int nt_cap = n_tok <= 4 ? 4 : 8;
    const size_t lmem = q.get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t need = (size_t) nt_cap * (size_t) (4 * sg_w) * sizeof(sycl::float4);
    if (lmem < need) return false;
    const float inv_sqrt_b = 1.0f / std::sqrt(128.0f);
    const int64_t n_aux = has_aux ? n_out_aux : 0;
    auto go_sg = [&]<int NT>() {
        if (sg_w == 16)
            launch_mmvf_multi_vec_slm_hq<NT, 16, 128>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, w_aux, y_aux,
                                                      ldy_aux, n_aux, smooth_inv, sign_u8, xq_out, xs_out, inv_sqrt_b);
        else
            launch_mmvf_multi_vec_slm_hq<NT, 32, 128>(q, x, ldx, w, y, ldy, (int) n_in, n_out, n_tok, w_aux, y_aux,
                                                      ldy_aux, n_aux, smooth_inv, sign_u8, xq_out, xs_out, inv_sqrt_b);
    };
    if (n_tok <= 4) go_sg.template operator()<4>();
    else go_sg.template operator()<8>();
    if (!stream) core::Runtime::get().finish(q);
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
        need_multi = mt >= 2 && table.multi_form.count({n_in, n_out}) == 0;
    }
    if (!need_t1 && !need_multi) return;
    const auto shape = std::make_pair(n_in, n_out);
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    const int mma_p = detect_mmvf_bf16_path(q.get_device());
    const auto t1_key = core::tune_fields({n_in, n_out, sg_w});
    const auto multi_key = core::tune_fields({n_in, n_out, mt, sg_w, mma_p});
    if (need_t1) {
        int64_t val[1]{};
        if (core::probe_load(q, "probe.bf16_gemv_t1_v2", t1_key, val) && val[0] >= 0 && val[0] <= 3) {
            std::lock_guard<std::mutex> lock(table.mutex);
            table.t1_form[shape] = (int) val[0];
            need_t1 = false;
        }
    }
    if (need_multi) {
        if (const auto val = core::TuneCache(q).get("probe.bf16_gemv_v2", multi_key)) {
            if ((int) val->size() == mt - 1) {
                std::array<uint8_t, 9> forms{};
                bool ok = true;
                for (int T = 2; T <= mt; ++T) {
                    const char ch = (*val)[(size_t) (T - 2)];
                    if (ch < '0' || ch > '3') { ok = false; break; }
                    forms[(size_t) T] = (uint8_t) (ch - '0');
                }
                if (ok) {
                    std::lock_guard<std::mutex> lock(table.mutex);
                    table.multi_form[shape] = forms;
                    need_multi = false;
                }
            }
        }
    }
    if (!need_t1 && !need_multi) return;
    const size_t x_rows = (size_t) (need_multi ? mt : 1);
    float* x = sycl::malloc_device<float>(x_rows * (size_t) n_in, q);
    uint16_t* w_own = w_dev == nullptr ? sycl::malloc_device<uint16_t>((size_t) n_out * (size_t) n_in, q) : nullptr;
    const uint16_t* w = w_dev != nullptr ? w_dev : w_own;
    float* y = sycl::malloc_device<float>(x_rows * (size_t) n_out, q);
    struct TuneGuard {
        float* x;
        uint16_t* w_own;
        float* y;
        sycl::queue& q;
        ~TuneGuard() {
            if (x != nullptr) sycl::free(x, q);
            if (w_own != nullptr) sycl::free(w_own, q);
            if (y != nullptr) sycl::free(y, q);
        }
    } guard{x, w_own, y, q};
    if (!x || !w || !y) {
        throw core::DeviceError("bf16_gemv_fp32_mmvf_multi_tune: device allocation failed");
    }
    q.fill(x, 0.5f, x_rows * (size_t) n_in);
    if (w_own != nullptr) {
        q.fill(reinterpret_cast<uint32_t*>(w_own), uint32_t{0x3c003c00u}, ((size_t) n_out * (size_t) n_in) / 2);
    }
    q.wait();
    namespace sx = sycl::ext::oneapi::experimental;
    const int64_t elems = n_in * n_out;
    const int reps = elems >= (32ll << 20) ? 4 : elems >= (8ll << 20) ? 12 : 32;
    const int rounds = elems >= (32ll << 20) ? 4 : 6;
    if (need_t1 && t1_vec_ok(x, w, n_in)) {
        std::vector<sx::command_graph<sx::graph_state::executable>> exec;
        exec.reserve(4);
        for (int form = 0; form < 4; ++form) {
            sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
            graph.begin_recording(q);
            for (int i = 0; i < reps; ++i) dispatch_t1_vec(q, form, x, w, y, n_in, n_out);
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
                     "xestrata: the %lld x %lld BF16 GEMV (T=1, sg%d) takes %s (wg %.1f / vec1 %.1f / vec2 %.1f / vec4 %.1f us)\n",
                     (long long) n_in, (long long) n_out, sg_w, kNames[best],
                     t_min[0] / reps, t_min[1] / reps, t_min[2] / reps, t_min[3] / reps);
        std::lock_guard<std::mutex> lock(table.mutex);
        table.t1_form[shape] = best;
        core::probe_save(q, "probe.bf16_gemv_t1_v2", t1_key, std::to_string(best));
    }
    if (need_multi) {
        // timed as the engine runs them: launches of each eligible form in a graph, graphs replayed in turns
        // (round 0 warm-up), each form's fastest round kept
        std::array<uint8_t, 9> forms{};
        std::string encoded;
        encoded.reserve((size_t) (mt - 1));
        const bool vec_ok = multi_vec_ok(x, n_in, w, n_in, n_out, MmvfAux{});
        for (int T = 2; T <= mt; ++T) {
            uint8_t cands[4];
            int n_cand = 0;
            cands[n_cand++] = kMultiVecSlmR1;
            cands[n_cand++] = kMultiRows4;
            if (vec_ok && n_out >= 512) cands[n_cand++] = kMultiVecSlmR2;
            if (mmvf_mma_eligible(q.get_device(), x, n_in, w, n_in, n_out, T, MmvfAux{}))
                cands[n_cand++] = kMultiSmallMma;

            std::vector<sx::command_graph<sx::graph_state::executable>> exec;
            exec.reserve((size_t) n_cand);
            for (int c = 0; c < n_cand; ++c) {
                sx::command_graph<sx::graph_state::modifiable> graph(q.get_context(), q.get_device());
                graph.begin_recording(q);
                for (int i = 0; i < reps; ++i)
                    multi_dispatch_form(q, x, n_in, w, y, n_out, n_in, n_out, T, cands[c]);
                graph.end_recording(q);
                exec.push_back(graph.finalize());
            }
            double t_min[4] = {};
            for (int round = 0; round < rounds; ++round) {
                for (int c = 0; c < n_cand; ++c) {
                    const auto t0 = std::chrono::steady_clock::now();
                    q.ext_oneapi_graph(exec[(size_t) c]);
                    q.wait();
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                    if (round > 0 && (t_min[c] == 0.0 || us < t_min[c])) t_min[c] = us;
                }
            }
            int best_c = 0;
            for (int c = 1; c < n_cand; ++c)
                if (t_min[c] > 0.0 && (t_min[best_c] <= 0.0 || t_min[c] < t_min[best_c])) best_c = c;
            forms[(size_t) T] = cands[best_c];
            encoded.push_back((char) ('0' + cands[best_c]));
        }
        static const char* const kMultiNames[4] = {"vec1", "rows4", "vec2", "mma"};
        std::string summary;
        for (int T = 2; T <= mt; ++T) {
            if (!summary.empty()) summary += ", ";
            summary += "T" + std::to_string(T) + "=" + kMultiNames[forms[(size_t) T]];
        }
        std::fprintf(stderr, "xestrata: the %lld x %lld BF16 GEMV (sg%d) forms: %s\n",
                     (long long) n_in, (long long) n_out, sg_w, summary.c_str());
        std::lock_guard<std::mutex> lock(table.mutex);
        table.multi_form[shape] = forms;
        core::probe_save(q, "probe.bf16_gemv_v2", multi_key, encoded);
    }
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
        dispatch_t1_vec(q, t1_form_of(q, n_in, n_out), x, w, y, n_in, n_out);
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
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    if (sg_w == 16) {
        if (form == 1) launch_mmvf_t1_triple<1, 16>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
        else if (form == 3) launch_mmvf_t1_triple<4, 16>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
        else launch_mmvf_t1_triple<2, 16>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
    } else {
        if (form == 1) launch_mmvf_t1_triple<1, 32>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
        else if (form == 3) launch_mmvf_t1_triple<4, 32>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
        else launch_mmvf_t1_triple<2, 32>(q, x, w0, y0, n_out0, w1, y1, n_out1, w2, y2, n_out2, (int) n_in);
    }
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
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    if (sg_w == 16) {
        if (form == 1) launch_mmvf_t1_swiglu<1, 16>(q, x, w_gate, w_up, y, (int) n_in, n_out);
        else launch_mmvf_t1_swiglu<2, 16>(q, x, w_gate, w_up, y, (int) n_in, n_out);
    } else {
        if (form == 1) launch_mmvf_t1_swiglu<1, 32>(q, x, w_gate, w_up, y, (int) n_in, n_out);
        else launch_mmvf_t1_swiglu<2, 32>(q, x, w_gate, w_up, y, (int) n_in, n_out);
    }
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

namespace {

template <int NT, int RPW, bool HAS_AUX>
sycl::event launch_q8_rows_gemv(sycl::queue& q, const float* x, int64_t ldx, const uint8_t* w_q8, float* y,
                                int64_t ldy, int n_in, int64_t n_out, const uint16_t* w_aux, float* y_aux,
                                int64_t ldy_aux, const int32_t* skip_a, const int32_t* skip_b) {
    constexpr int WG = 128;
    constexpr int WARPS = WG / WARP;
    constexpr int RPG = WARPS * RPW;
    const size_t row_bytes = (size_t) n_in + (size_t) (n_in / 32) * 2;
    const size_t n_main_wg = (size_t) ((n_out + RPG - 1) / RPG);
    const size_t n_wg = n_main_wg + (HAS_AUX ? 1u : 0u);
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            if (skip_a != nullptr && *skip_a <= *skip_b) return;
            const sycl::sub_group sg = it.get_sub_group();
            const int wg = (int) it.get_group(0);
            const int wid = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            if constexpr (HAS_AUX) {
                if ((size_t) wg == n_main_wg) {
                    if (wid != 0) return;
                    float acc[NT];
#pragma unroll
                    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
                    for (int k0 = 0; k0 < n_in; k0 += 128) {
                        const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_aux + k0);
                        const uint32_t u0 = wp[(size_t) lane * 2], u1 = wp[(size_t) lane * 2 + 1];
                        const float w0 = sycl::bit_cast<float>(u0 << 16u);
                        const float w1 = sycl::bit_cast<float>(u0 & 0xffff0000u);
                        const float w2 = sycl::bit_cast<float>(u1 << 16u);
                        const float w3 = sycl::bit_cast<float>(u1 & 0xffff0000u);
#pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(
                                x + (size_t) k * (size_t) ldx + (size_t) k0 + (size_t) lane * 4);
                            float a = acc[k];
                            a = sycl::fma(w0, xv.x(), a);
                            a = sycl::fma(w1, xv.y(), a);
                            a = sycl::fma(w2, xv.z(), a);
                            a = sycl::fma(w3, xv.w(), a);
                            acc[k] = a;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        const float s = warp_sum(sg, acc[k]);
                        if (lane == 0) y_aux[(size_t) k * (size_t) ldy_aux] = s;
                    }
                    return;
                }
            }
            const int64_t r0 = (int64_t) wg * RPG + (int64_t) wid * RPW;
            if (r0 >= n_out) return;
            float acc[RPW][NT];
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
            for (int k0 = 0; k0 < n_in; k0 += 128) {
                sycl::float4 xv[NT];
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    xv[k] = *reinterpret_cast<const sycl::float4*>(
                        x + (size_t) k * (size_t) ldx + (size_t) k0 + (size_t) lane * 4);
                const int blk = (k0 / 32) + (lane / 8);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const int64_t row = r0 + r;
                    if (row >= n_out) break;
                    const uint8_t* rp = w_q8 + (size_t) row * row_bytes;
                    const uint32_t qv = reinterpret_cast<const uint32_t*>(rp + k0)[lane];
                    const uint16_t db = reinterpret_cast<const uint16_t*>(rp + n_in)[blk];
                    const float sc = (float) sycl::bit_cast<sycl::half>(db);
                    const float w0 = (float) (int8_t) (qv & 255u);
                    const float w1 = (float) (int8_t) ((qv >> 8u) & 255u);
                    const float w2 = (float) (int8_t) ((qv >> 16u) & 255u);
                    const float w3 = (float) (int8_t) (qv >> 24u);
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        float d4 = w0 * xv[k].x();
                        d4 = sycl::fma(w1, xv[k].y(), d4);
                        d4 = sycl::fma(w2, xv[k].z(), d4);
                        d4 = sycl::fma(w3, xv[k].w(), d4);
                        acc[r][k] = sycl::fma(sc, d4, acc[r][k]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int64_t row = r0 + r;
                if (row >= n_out) break;
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = warp_sum(sg, acc[r][k]);
                    if (lane == 0) y[(size_t) k * (size_t) ldy + (size_t) row] = s;
                }
            }
        });
    });
}

template <bool HAS_AUX>
void dispatch_q8_rows_gemv(sycl::queue& q, const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy,
                           int n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                           const int32_t* skip_a, const int32_t* skip_b) {
    const bool use_rpw2 = n_out >= 256;
    auto go = [&]<int NT>() {
        if (use_rpw2)
            launch_q8_rows_gemv<NT, 2, HAS_AUX>(q, x, ldx, w_q8, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, skip_a,
                                                skip_b);
        else
            launch_q8_rows_gemv<NT, 1, HAS_AUX>(q, x, ldx, w_q8, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux, skip_a,
                                                skip_b);
    };
    switch (n_tok) {
        case 1: go.template operator()<1>(); break;
        case 2: go.template operator()<2>(); break;
        case 3: go.template operator()<3>(); break;
        case 4: go.template operator()<4>(); break;
        case 5: go.template operator()<5>(); break;
        case 6: go.template operator()<6>(); break;
        case 7: go.template operator()<7>(); break;
        default: go.template operator()<8>(); break;
    }
}

}  // namespace

void q8_rows_gemv_fp32_multi(const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy, int64_t n_in,
                             int64_t n_out, int n_tok, void* stream, const int32_t* skip_a, const int32_t* skip_b) {
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) {
        q8_rows_gemv_fp32_multi(x, ldx, w_q8, y, ldy, n_in, n_out, kVerifyNarrowT, stream, skip_a, skip_b);
        q8_rows_gemv_fp32_multi(x + (size_t) kVerifyNarrowT * (size_t) ldx, ldx, w_q8,
                                y + (size_t) kVerifyNarrowT * (size_t) ldy, ldy, n_in, n_out, n_tok - kVerifyNarrowT,
                                stream, skip_a, skip_b);
        return;
    }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in % 128) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max() || (ldx % 4) != 0 || x == nullptr || w_q8 == nullptr ||
        y == nullptr || (skip_a == nullptr) != (skip_b == nullptr))
        throw std::invalid_argument("q8_rows_gemv_fp32_multi: invalid arguments");
    auto& q = queue_for(stream);
    dispatch_q8_rows_gemv<false>(q, x, ldx, w_q8, y, ldy, (int) n_in, n_out, n_tok, nullptr, nullptr, 0, skip_a,
                                 skip_b);
    if (!stream) core::Runtime::get().finish(q);
}

void q8_rows_gemv_fp32_multi_aux(const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy, int64_t n_in,
                                 int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                                 void* stream) {
    if (n_tok > kVerifyNarrowT && n_tok <= kWindowMaxT) {
        q8_rows_gemv_fp32_multi_aux(x, ldx, w_q8, y, ldy, n_in, n_out, kVerifyNarrowT, w_aux, y_aux, ldy_aux, stream);
        q8_rows_gemv_fp32_multi_aux(x + (size_t) kVerifyNarrowT * (size_t) ldx, ldx, w_q8,
                                    y + (size_t) kVerifyNarrowT * (size_t) ldy, ldy, n_in, n_out,
                                    n_tok - kVerifyNarrowT, w_aux, y_aux + (size_t) kVerifyNarrowT * (size_t) ldy_aux,
                                    ldy_aux, stream);
        return;
    }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in % 128) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max() || (ldx % 4) != 0 || x == nullptr || w_q8 == nullptr ||
        y == nullptr || w_aux == nullptr || y_aux == nullptr)
        throw std::invalid_argument("q8_rows_gemv_fp32_multi_aux: invalid arguments");
    auto& q = queue_for(stream);
    dispatch_q8_rows_gemv<true>(q, x, ldx, w_q8, y, ldy, (int) n_in, n_out, n_tok, w_aux, y_aux, ldy_aux, nullptr,
                                nullptr);
    if (!stream) core::Runtime::get().finish(q);
}

namespace {

template <int NT, int RPW, bool HAS_AUX, int B>
sycl::event launch_q8_rows_gemv_hq(sycl::queue& q, const float* x, int64_t ldx, const uint8_t* w_q8, float* y,
                                   int64_t ldy, int n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, const float* smooth_inv, const uint8_t* sign_u8, int8_t* xq_out,
                                   float* xs_out, float inv_sqrt_b) {
    static_assert(B == 128, "fwht block width");
    constexpr int WG = 128;
    constexpr int WARPS = WG / WARP;
    constexpr int RPG = WARPS * RPW;
    constexpr int kBlockK = 128;
    constexpr int kBlk = B;
    constexpr int kNvTot = kBlk / WARP;
    constexpr int kNvGrp = kBlockK / WARP;
    constexpr int kGrps = kBlk / kBlockK;
    const size_t row_bytes = (size_t) n_in + (size_t) (n_in / 32) * 2;
    const size_t n_main_wg = (size_t) ((n_out + RPG - 1) / RPG);
    const size_t n_gemv_wg = n_main_wg + (HAS_AUX ? 1u : 0u);
    const int nblk = n_in / kBlk;
    const size_t total_hq = (size_t) n_tok * (size_t) nblk;
    const size_t n_hq_wg = (total_hq + WARPS - 1u) / WARPS;
    const size_t n_wg = n_gemv_wg + n_hq_wg;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(WG), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const size_t wg = it.get_group(0);
            const int wid = (int) sg.get_group_linear_id();
            const int lane = (int) sg.get_local_linear_id();
            if (wg >= n_gemv_wg) {
                constexpr float kInv127 = 1.0f / 127.0f;
                const size_t hq_sg = (wg - n_gemv_wg) * (size_t) WARPS + (size_t) wid;
                if (hq_sg >= total_hq) return;
                const int t = (int) (hq_sg / (size_t) nblk);
                const int blk = (int) (hq_sg - (size_t) t * (size_t) nblk);
                const int bbase = blk * kBlk;
                const float* xt = x + (size_t) t * (size_t) ldx;
                float v[kNvTot];
#pragma unroll
                for (int j = 0; j < kNvTot; ++j) {
                    const int col = bbase + j * WARP + lane;
                    float val = xt[col];
                    if (smooth_inv != nullptr) val = val * smooth_inv[col];
                    if (sign_u8 != nullptr) {
                        const bool neg = ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u;
                        if (neg) val = -val;
                    }
                    v[j] = val;
                }
                xe::hadamard_sub_group_block<kBlk, WARP>(sg, lane, v);
                int8_t* xqt = xq_out + (size_t) t * (size_t) n_in;
                float* xst = xs_out + (size_t) t * (size_t) (n_in / kBlockK);
#pragma unroll
                for (int sg_i = 0; sg_i < kGrps; ++sg_i) {
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < kNvGrp; ++j) {
                        float val = v[sg_i * kNvGrp + j] * inv_sqrt_b;
                        v[sg_i * kNvGrp + j] = val;
                        amax = sycl::fmax(amax, sycl::fabs(val));
                    }
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float sx = amax * kInv127;
                    const float inv = (sx == 0.0f) ? 0.0f : (1.0f / sx);
                    const int g = blk * kGrps + sg_i;
                    if (lane == 0) xst[g] = (sx == 0.0f) ? 0.0f : sx;
                    int8_t* qr = xqt + bbase + static_cast<ptrdiff_t>(sg_i) * kBlockK;
#pragma unroll
                    for (int j = 0; j < kNvGrp; ++j) {
                        qr[j * WARP + lane] = (sx == 0.0f) ? int8_t{0} : mmvf_quant_i8(v[sg_i * kNvGrp + j] * inv);
                    }
                }
                return;
            }
            if constexpr (HAS_AUX) {
                if (wg == n_main_wg) {
                    if (wid != 0) return;
                    float acc[NT];
#pragma unroll
                    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
                    for (int k0 = 0; k0 < n_in; k0 += 128) {
                        const uint32_t* wp = reinterpret_cast<const uint32_t*>(w_aux + k0);
                        const uint32_t u0 = wp[(size_t) lane * 2], u1 = wp[(size_t) lane * 2 + 1];
                        const float w0 = sycl::bit_cast<float>(u0 << 16u);
                        const float w1 = sycl::bit_cast<float>(u0 & 0xffff0000u);
                        const float w2 = sycl::bit_cast<float>(u1 << 16u);
                        const float w3 = sycl::bit_cast<float>(u1 & 0xffff0000u);
#pragma unroll
                        for (int k = 0; k < NT; ++k) {
                            if (k < n_tok) {
                                const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(
                                    x + (size_t) k * (size_t) ldx + (size_t) k0 + (size_t) lane * 4);
                                float a = acc[k];
                                a = sycl::fma(w0, xv.x(), a);
                                a = sycl::fma(w1, xv.y(), a);
                                a = sycl::fma(w2, xv.z(), a);
                                a = sycl::fma(w3, xv.w(), a);
                                acc[k] = a;
                            }
                        }
                    }
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (k < n_tok) {
                            const float s = warp_sum(sg, acc[k]);
                            if (lane == 0) y_aux[(size_t) k * (size_t) ldy_aux] = s;
                        }
                    }
                    return;
                }
            }
            const int64_t r0 = (int64_t) wg * RPG + (int64_t) wid * RPW;
            if (r0 >= n_out) return;
            float acc[RPW][NT];
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
            for (int k0 = 0; k0 < n_in; k0 += 128) {
                sycl::float4 xv[NT];
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        xv[k] = *reinterpret_cast<const sycl::float4*>(
                            x + (size_t) k * (size_t) ldx + (size_t) k0 + (size_t) lane * 4);
                    }
                }
                const int blk = (k0 / 32) + (lane / 8);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const int64_t row = r0 + r;
                    if (row >= n_out) break;
                    const uint8_t* rp = w_q8 + (size_t) row * row_bytes;
                    const uint32_t qv = reinterpret_cast<const uint32_t*>(rp + k0)[lane];
                    const uint16_t db = reinterpret_cast<const uint16_t*>(rp + n_in)[blk];
                    const float sc = (float) sycl::bit_cast<sycl::half>(db);
                    const float w0 = (float) (int8_t) (qv & 255u);
                    const float w1 = (float) (int8_t) ((qv >> 8u) & 255u);
                    const float w2 = (float) (int8_t) ((qv >> 16u) & 255u);
                    const float w3 = (float) (int8_t) (qv >> 24u);
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        if (k < n_tok) {
                            float d4 = w0 * xv[k].x();
                            d4 = sycl::fma(w1, xv[k].y(), d4);
                            d4 = sycl::fma(w2, xv[k].z(), d4);
                            d4 = sycl::fma(w3, xv[k].w(), d4);
                            acc[r][k] = sycl::fma(sc, d4, acc[r][k]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const int64_t row = r0 + r;
                if (row >= n_out) break;
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    if (k < n_tok) {
                        const float s = warp_sum(sg, acc[r][k]);
                        if (lane == 0) y[(size_t) k * (size_t) ldy + (size_t) row] = s;
                    }
                }
            }
        });
    });
}

template <bool HAS_AUX>
void dispatch_q8_rows_gemv_hq(sycl::queue& q, const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy,
                              int n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                              const float* smooth_inv, const uint8_t* sign_u8, int8_t* xq_out, float* xs_out,
                              float inv_sqrt_b) {
    const bool use_rpw2 = n_out >= 256;
    auto go = [&]<int NT>() {
        if (use_rpw2)
            launch_q8_rows_gemv_hq<NT, 2, HAS_AUX, 128>(q, x, ldx, w_q8, y, ldy, n_in, n_out, n_tok, w_aux, y_aux,
                                                        ldy_aux, smooth_inv, sign_u8, xq_out, xs_out, inv_sqrt_b);
        else
            launch_q8_rows_gemv_hq<NT, 1, HAS_AUX, 128>(q, x, ldx, w_q8, y, ldy, n_in, n_out, n_tok, w_aux, y_aux,
                                                        ldy_aux, smooth_inv, sign_u8, xq_out, xs_out, inv_sqrt_b);
    };
    if (n_tok <= 4) go.template operator()<4>();
    else go.template operator()<8>();
}

}  // namespace

bool q8_rows_gemv_fp32_multi_hadquant_v2(const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy,
                                         int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                         int64_t ldy_aux, int fwht_block, const float* smooth_inv,
                                         const uint8_t* sign_u8, int8_t* xq_out, float* xs_out, void* stream) {
    const bool has_aux = w_aux != nullptr && y_aux != nullptr;
    if (!has_aux && (w_aux != nullptr || y_aux != nullptr)) return false;
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in % 128) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max() || (ldx % 4) != 0 || x == nullptr || w_q8 == nullptr ||
        y == nullptr || xq_out == nullptr || xs_out == nullptr || fwht_block != 128)
        return false;
    auto& q = queue_for(stream);
    const float inv_sqrt_b = 1.0f / std::sqrt(128.0f);
    if (has_aux)
        dispatch_q8_rows_gemv_hq<true>(q, x, ldx, w_q8, y, ldy, (int) n_in, n_out, n_tok, w_aux, y_aux, ldy_aux,
                                       smooth_inv, sign_u8, xq_out, xs_out, inv_sqrt_b);
    else
        dispatch_q8_rows_gemv_hq<false>(q, x, ldx, w_q8, y, ldy, (int) n_in, n_out, n_tok, w_aux, y_aux, ldy_aux,
                                        smooth_inv, sign_u8, xq_out, xs_out, inv_sqrt_b);
    if (!stream) core::Runtime::get().finish(q);
    return true;
}

namespace {

template <int BLOCK_SIZE, int NT, class W>
sycl::event launch_mmvf_indexed(sycl::queue& q, const float* x, int64_t ldx, const W* w, const int32_t* ids,
                                int64_t n_ids, float* y, int64_t ldy, int n_in, int64_t n_vocab, int n_tok) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(sycl::range<1>(NT * 32), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_ids * BLOCK_SIZE, BLOCK_SIZE),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(BLOCK_SIZE), sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int t = (int) it.get_local_id(0);
            const size_t rowi = it.get_group(0);
            const int32_t id = ids[rowi];
            if (id < 0 || (int64_t) id >= n_vocab) {
                if (t == 0) {
                    #pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) y[(size_t) k * (size_t) ldy + rowi] = -1e30f;
                }
                return;
            }
            const W* row = w + (size_t) id * (size_t) n_in;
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
                        const float* xin = x + (size_t) k * (size_t) ldx + 2 * (size_t) pair;
                        acc[k] = sycl::fma(w0, xin[0], acc[k]);
                        acc[k] = sycl::fma(w1, xin[1], acc[k]);
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = warp_sum(sg, acc[k]);
            if constexpr (BLOCK_SIZE > 32) {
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
                    if (k < n_tok) y[(size_t) k * (size_t) ldy + rowi] = acc[k];
            }
        });
    });
}

template <class W>
void dispatch_mmvf_indexed(const float* x, int64_t ldx, const W* w, const int32_t* ids, int64_t n_ids,
                           float* y, int64_t ldy, int64_t n_in, int64_t n_vocab, int n_tok, void* stream) {
    if (n_ids <= 0 || n_tok <= 0) return;
    if (n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_vocab <= 0 ||
        x == nullptr || w == nullptr || ids == nullptr || y == nullptr)
        throw std::invalid_argument("mmvf_indexed: invalid geometry or null pointer");
    auto& q = queue_for(stream);
    const int ni = (int) n_in;
    auto go_nt = [&]<int NT>() -> sycl::event {
        if (ni >= 512) return launch_mmvf_indexed<256, NT, W>(q, x, ldx, w, ids, n_ids, y, ldy, ni, n_vocab, n_tok);
        if (ni >= 256) return launch_mmvf_indexed<128, NT, W>(q, x, ldx, w, ids, n_ids, y, ldy, ni, n_vocab, n_tok);
        return launch_mmvf_indexed<64, NT, W>(q, x, ldx, w, ids, n_ids, y, ldy, ni, n_vocab, n_tok);
    };
    sycl::event ev;
    if (n_tok == 1) ev = go_nt.template operator()<1>();
    else if (n_tok == 2) ev = go_nt.template operator()<2>();
    else if (n_tok <= 4) ev = go_nt.template operator()<4>();
    else ev = go_nt.template operator()<8>();
    if (!stream) core::Runtime::get().wait(ev, "mmvf_indexed");
}

}  // namespace

void bf16_gemv_fp32_indexed(const float* x, int64_t ldx, const uint16_t* w, const int32_t* ids, int64_t n_ids,
                            float* y, int64_t ldy, int64_t n_in, int64_t n_vocab, int n_tok, void* stream) {
    dispatch_mmvf_indexed<uint16_t>(x, ldx, w, ids, n_ids, y, ldy, n_in, n_vocab, n_tok, stream);
}

void f32_gemv_fp32_indexed(const float* x, int64_t ldx, const float* w, const int32_t* ids, int64_t n_ids,
                           float* y, int64_t ldy, int64_t n_in, int64_t n_vocab, int n_tok, void* stream) {
    dispatch_mmvf_indexed<float>(x, ldx, w, ids, n_ids, y, ldy, n_in, n_vocab, n_tok, stream);
}

}  // namespace strata::kernels
