// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's IQR operations to a separate SYCL path without matrix instructions.
// src/kernels/xe/iqr.cpp - IQR-V4 non-matrix SYCL kernels and public dispatchers (fused fwht128 activation quantizers,
// 0-LUT Split-K DP4a GEMV for decode and fallback, single-launch vhead decode, unrotated i8 logits, and quantized
// embedding lookup). Kept separate from src/kernels/xe/iqr_mma.cpp so this device image requires no matrix hardware.

#include "strata/kernels/iqr.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/xe/streaming_load.hpp"

#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "hadamard_device.hpp"
#include "iqr_parts.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_iqr
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels::iqr {
namespace {

using namespace xe_detail;
namespace xe = strata::kernels::xe;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish_launch(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

[[maybe_unused]] inline int8_t dev_quant_i8(float x) noexcept {
    const float r = sycl::rint(x);
    const float c = sycl::fmin(sycl::fmax(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

// ============================================================================
// 1. Fused fwht128 + int8 activation quantization kernels
// ============================================================================

template<int SG, int IN_FMT, int B>
struct HadQuantV2SgKernel {
    static constexpr int kWg = 64;
    static constexpr int kBlk = (B == 0) ? kBlockK : B;
    static constexpr int kNvTot = kBlk / SG;
    static constexpr int kNvGrp = kBlockK / SG;
    static constexpr int kGrps = kBlk / kBlockK;
    const void* x;
    int64_t ldx;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* q;
    float* s;
    int M, K;
    float inv_sqrt_b;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            constexpr float kInv127 = 1.0f / 127.0f;
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) +
                                static_cast<int64_t>(sg.get_group_linear_id());
            const int nblk = K / kBlk;
            const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(nblk);
            if (gid >= total) return;
            const int m = static_cast<int>(gid / nblk);
            const int blk = static_cast<int>(gid - static_cast<int64_t>(m) * nblk);
            const int bbase = blk * kBlk;

            auto load_el = [&](int col) -> float {
                const size_t off = static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(col);
                if constexpr (IN_FMT == 1) {
                    return dev_f32_from_bf16(static_cast<const uint16_t*>(x)[off]);
                } else if constexpr (IN_FMT == 2) {
                    return static_cast<float>(reinterpret_cast<const sycl::half*>(x)[off]);
                } else {
                    return static_cast<const float*>(x)[off];
                }
            };

            float v[kNvTot];
#pragma unroll
            for (int j = 0; j < kNvTot; ++j) {
                const int col = bbase + j * SG + lane;
                float val = load_el(col);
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
            const int ngrp = K / kBlockK;
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(bbase);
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
                if (lane == 0) {
                    s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] =
                        (sx == 0.0f) ? 0.0f : sx;
                }
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    qr[sg_i * kBlockK + j * SG + lane] =
                        (sx == 0.0f) ? int8_t{0} : dev_quant_i8(v[sg_i * kNvGrp + j] * inv);
                }
            }
        }
    }
};

template<int SG, int B>
struct GatedHadQuantV2SgKernel {
    static constexpr int kWg = 64;
    static constexpr int kBlk = (B == 0) ? kBlockK : B;
    static constexpr int kNvTot = kBlk / SG;
    static constexpr int kNvGrp = kBlockK / SG;
    static constexpr int kGrps = kBlk / kBlockK;
    const float* gate_up;
    const float* up_opt;
    float* out_gated;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* q;
    float* s;
    int M, K;
    int act_mode;
    float inv_sqrt_b;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            constexpr float kInv127 = 1.0f / 127.0f;
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) +
                                static_cast<int64_t>(sg.get_group_linear_id());
            const int nblk = K / kBlk;
            const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(nblk);
            if (gid >= total) return;
            const int m = static_cast<int>(gid / nblk);
            const int blk = static_cast<int>(gid - static_cast<int64_t>(m) * nblk);
            const int bbase = blk * kBlk;
            const size_t g_stride = static_cast<size_t>(up_opt != nullptr ? K : 2 * K);
            const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K);
            const float* gp = gate_up + static_cast<size_t>(m) * g_stride;
            const float* up = up_opt != nullptr ? (up_opt + row_off) : (gp + K);

            float v[kNvTot];
#pragma unroll
            for (int j = 0; j < kNvTot; ++j) {
                const int col = bbase + j * SG + lane;
                const float gv = gp[col];
                const float uv = up[col];
                // Match native_swiglu's exact expression: g / (1 + exp(-g)) * u
                float val = (act_mode == static_cast<int>(ActMode::SiLU))
                                ? (gv / (1.0f + sycl::exp(-gv)) * uv)
                                : (1.0f / (1.0f + sycl::exp(-gv)) * uv);
                if (out_gated != nullptr) out_gated[row_off + static_cast<size_t>(col)] = val;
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
            const int ngrp = K / kBlockK;
            int8_t* qr = q + row_off + static_cast<size_t>(bbase);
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
                if (lane == 0) {
                    s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] =
                        (sx == 0.0f) ? 0.0f : sx;
                }
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    qr[sg_i * kBlockK + j * SG + lane] =
                        (sx == 0.0f) ? int8_t{0} : dev_quant_i8(v[sg_i * kNvGrp + j] * inv);
                }
            }
        }
    }
};

template<int SG, int IN_FMT, bool G256>
struct HadQuantGroupKernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const void* x;
    int64_t ldx;
    int8_t* q;
    float* s;
    int M, K;
    bool rotated;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) +
                                static_cast<int64_t>(sg.get_group_linear_id());
            const int grp = G256 ? 256 : kBlockK;
            const int ngrp = K / grp;
            const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(ngrp);
            if (gid >= total) return;
            const int m = static_cast<int>(gid / ngrp);
            const int g = static_cast<int>(gid - static_cast<int64_t>(m) * ngrp);
            const int base = g * grp;

            auto load_el = [&](int idx) -> float {
                const size_t off = static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(idx);
                if constexpr (IN_FMT == 1) {
                    return dev_f32_from_bf16(static_cast<const uint16_t*>(x)[off]);
                } else if constexpr (IN_FMT == 2) {
                    return static_cast<float>(reinterpret_cast<const sycl::half*>(x)[off]);
                } else {
                    return static_cast<const float*>(x)[off];
                }
            };

            if constexpr (!G256) {
                float v[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = load_el(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                if (lane == 0) s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] = sc;
                int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(base);
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[j * SG + lane] = dev_quant_i8(v[j] * inv);
            } else {
                float v0[kNv], v1[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    v0[j] = load_el(base + j * SG + lane);
                    v1[j] = load_el(base + kBlockK + j * SG + lane);
                }
                if (rotated) {
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v0);
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v1);
                }
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    amax = sycl::fmax(amax, sycl::fabs(v0[j]));
                    amax = sycl::fmax(amax, sycl::fabs(v1[j]));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                if (lane == 0) s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] = sc;
                int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(base);
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    qr[j * SG + lane] = dev_quant_i8(v0[j] * inv);
                    qr[kBlockK + j * SG + lane] = dev_quant_i8(v1[j] * inv);
                }
            }
        }
    }
};

template<int SG, int IN_FMT>
struct HadQuantPerRowKernel {
    static constexpr int kWg = 256;
    static constexpr int kNv = kBlockK / SG;
    static constexpr int kNw = kWg / SG;
    const void* x;
    int64_t ldx;
    int8_t* q;
    float* s;
    int K;
    bool rotated;
    sycl::local_accessor<float, 1> smax;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int m = static_cast<int>(it.get_group(0));
            const int nblk = K / kBlockK;

            auto load_el = [&](int idx) -> float {
                const size_t off = static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(idx);
                if constexpr (IN_FMT == 1) {
                    return dev_f32_from_bf16(static_cast<const uint16_t*>(x)[off]);
                } else if constexpr (IN_FMT == 2) {
                    return static_cast<float>(reinterpret_cast<const sycl::half*>(x)[off]);
                } else {
                    return static_cast<const float*>(x)[off];
                }
            };

            float amax = 0.0f;
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = load_el(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            if (lane == 0) smax[static_cast<size_t>(sgid)] = amax;
            sycl::group_barrier(it.get_group());

            float row_max = 0.0f;
#pragma unroll
            for (int w = 0; w < kNw; ++w) row_max = sycl::fmax(row_max, smax[static_cast<size_t>(w)]);
            row_max = sycl::fmax(row_max, 1e-8f);
            const float inv = 127.0f / row_max;
            if (it.get_local_id(0) == 0) {
                s[m] = rotated ? (row_max / (127.0f * sycl::sqrt(static_cast<float>(kBlockK)))) : (row_max / 127.0f);
            }

            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = load_el(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[base + j * SG + lane] = dev_quant_i8(v[j] * inv);
            }
        }
    }
};

template<int SG, bool BF16>
struct RmsNormHadQuantKernel {
    static constexpr int kWg = 256;
    static constexpr int kNv = kBlockK / SG;
    static constexpr int kNw = kWg / SG;
    const void* x;
    void* residual;
    const void* norm_w;
    void* out_norm;
    int8_t* q;
    float* s;
    int K;
    float eps, wadd;
    int mode;
    sycl::local_accessor<float, 1> sred;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lid = static_cast<int>(it.get_local_id(0));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int m = static_cast<int>(it.get_group(0));
            const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K);

            float ss = 0.0f;
            for (int i = lid; i < K; i += kWg) {
                float v = 0.0f;
                if constexpr (BF16) {
                    const float xv = dev_f32_from_bf16(static_cast<const uint16_t*>(x)[row_off + static_cast<size_t>(i)]);
                    if (residual != nullptr) {
                        auto* rr = static_cast<uint16_t*>(residual) + row_off;
                        const uint16_t sum_h = dev_bf16_from_f32(xv + dev_f32_from_bf16(rr[i]));
                        rr[i] = sum_h;
                        v = dev_f32_from_bf16(sum_h);
                    } else {
                        v = xv;
                    }
                } else {
                    const float xv = static_cast<const float*>(x)[row_off + static_cast<size_t>(i)];
                    if (residual != nullptr) {
                        auto* rr = static_cast<float*>(residual) + row_off;
                        v = xv + rr[i];
                        rr[i] = v;
                    } else {
                        v = xv;
                    }
                }
                ss = sycl::fma(v, v, ss);
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (lane == 0) sred[static_cast<size_t>(sgid)] = ss;
            sycl::group_barrier(it.get_group());

            float total_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < kNw; ++w) total_ss += sred[static_cast<size_t>(w)];
            const float inv_rms = sycl::rsqrt(total_ss / static_cast<float>(K) + eps);

            auto load_normed = [&](int idx) -> float {
                if constexpr (BF16) {
                    const uint16_t raw = residual != nullptr
                                             ? static_cast<const uint16_t*>(residual)[row_off + static_cast<size_t>(idx)]
                                             : static_cast<const uint16_t*>(x)[row_off + static_cast<size_t>(idx)];
                    const float src = dev_f32_from_bf16(raw);
                    const float gw = dev_f32_from_bf16(static_cast<const uint16_t*>(norm_w)[idx]) + wadd;
                    const uint16_t h = dev_bf16_from_f32(src * inv_rms * gw);
                    if (out_norm != nullptr) static_cast<uint16_t*>(out_norm)[row_off + static_cast<size_t>(idx)] = h;
                    return dev_f32_from_bf16(h);
                } else {
                    const float src = residual != nullptr
                                          ? static_cast<const float*>(residual)[row_off + static_cast<size_t>(idx)]
                                          : static_cast<const float*>(x)[row_off + static_cast<size_t>(idx)];
                    const float gw = static_cast<const float*>(norm_w)[idx] + wadd;
                    const float nv = src * inv_rms * gw;
                    if (out_norm != nullptr) static_cast<float*>(out_norm)[row_off + static_cast<size_t>(idx)] = nv;
                    return nv;
                }
            };

            int8_t* qr = q + row_off;
            if (mode == static_cast<int>(ActScaleMode::Group128)) {
                const int nblk = K / kBlockK;
                float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(nblk);
                for (int blk = sgid; blk < nblk; blk += kNw) {
                    const int base = blk * kBlockK;
                    float v[kNv];
#pragma unroll
                    for (int j = 0; j < kNv; ++j) v[j] = load_normed(base + j * SG + lane);
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                    const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                    if (lane == 0) sr[blk] = sc;
#pragma unroll
                    for (int j = 0; j < kNv; ++j) qr[base + j * SG + lane] = dev_quant_i8(v[j] * inv);
                }
            } else if (mode == static_cast<int>(ActScaleMode::Group256)) {
                const int ngrp = K / 256;
                float* sr = s + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
                for (int g = sgid; g < ngrp; g += kNw) {
                    const int base = g * 256;
                    float v0[kNv], v1[kNv];
#pragma unroll
                    for (int j = 0; j < kNv; ++j) {
                        v0[j] = load_normed(base + j * SG + lane);
                        v1[j] = load_normed(base + kBlockK + j * SG + lane);
                    }
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v0);
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v1);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < kNv; ++j) {
                        amax = sycl::fmax(amax, sycl::fabs(v0[j]));
                        amax = sycl::fmax(amax, sycl::fabs(v1[j]));
                    }
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                    const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                    if (lane == 0) sr[g] = sc;
#pragma unroll
                    for (int j = 0; j < kNv; ++j) {
                        qr[base + j * SG + lane] = dev_quant_i8(v0[j] * inv);
                        qr[base + kBlockK + j * SG + lane] = dev_quant_i8(v1[j] * inv);
                    }
                }
            } else {
                const int nblk = K / kBlockK;
                float amax = 0.0f;
                for (int blk = sgid; blk < nblk; blk += kNw) {
                    const int base = blk * kBlockK;
                    float v[kNv];
#pragma unroll
                    for (int j = 0; j < kNv; ++j) v[j] = load_normed(base + j * SG + lane);
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                    for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                if (lane == 0) sred[static_cast<size_t>(sgid)] = amax;
                sycl::group_barrier(it.get_group());
                float row_max = 0.0f;
#pragma unroll
                for (int w = 0; w < kNw; ++w) row_max = sycl::fmax(row_max, sred[static_cast<size_t>(w)]);
                row_max = sycl::fmax(row_max, 1e-8f);
                const float inv = 127.0f / row_max;
                if (lid == 0) s[m] = row_max / (127.0f * sycl::sqrt(static_cast<float>(kBlockK)));
                for (int blk = sgid; blk < nblk; blk += kNw) {
                    const int base = blk * kBlockK;
                    float v[kNv];
#pragma unroll
                    for (int j = 0; j < kNv; ++j) {
                        if constexpr (BF16) {
                            const uint16_t raw =
                                residual != nullptr
                                    ? static_cast<const uint16_t*>(residual)[row_off + static_cast<size_t>(base + j * SG + lane)]
                                    : static_cast<const uint16_t*>(x)[row_off + static_cast<size_t>(base + j * SG + lane)];
                            const float gw =
                                dev_f32_from_bf16(static_cast<const uint16_t*>(norm_w)[base + j * SG + lane]) + wadd;
                            v[j] = dev_f32_from_bf16(dev_bf16_from_f32(dev_f32_from_bf16(raw) * inv_rms * gw));
                        } else {
                            const float src =
                                residual != nullptr
                                    ? static_cast<const float*>(residual)[row_off + static_cast<size_t>(base + j * SG + lane)]
                                    : static_cast<const float*>(x)[row_off + static_cast<size_t>(base + j * SG + lane)];
                            const float gw = static_cast<const float*>(norm_w)[base + j * SG + lane] + wadd;
                            v[j] = src * inv_rms * gw;
                        }
                    }
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                    for (int j = 0; j < kNv; ++j) qr[base + j * SG + lane] = dev_quant_i8(v[j] * inv);
                }
            }
        }
    }
};

template<int SG, bool BF16, bool G256>
struct GatedHadQuantGroupKernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const void* gate_up;
    const void* up_opt;
    void* out_gated;
    int8_t* q;
    float* s;
    int M, K;
    int act_mode;
    bool rotated;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) +
                                static_cast<int64_t>(sg.get_group_linear_id());
            const int grp = G256 ? 256 : kBlockK;
            const int ngrp = K / grp;
            const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(ngrp);
            if (gid >= total) return;
            const int m = static_cast<int>(gid / ngrp);
            const int g = static_cast<int>(gid - static_cast<int64_t>(m) * ngrp);
            const int base = g * grp;
            const size_t g_stride = static_cast<size_t>(up_opt != nullptr ? K : 2 * K);
            const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K);

            auto eval_gated = [&](int idx) -> float {
                float gv = 0.0f, uv = 0.0f;
                if constexpr (BF16) {
                    const auto* gp = static_cast<const uint16_t*>(gate_up) + static_cast<size_t>(m) * g_stride;
                    const auto* up = up_opt != nullptr ? (static_cast<const uint16_t*>(up_opt) + row_off) : (gp + K);
                    gv = dev_f32_from_bf16(gp[idx]);
                    uv = dev_f32_from_bf16(up[idx]);
                } else {
                    const auto* gp = static_cast<const float*>(gate_up) + static_cast<size_t>(m) * g_stride;
                    const auto* up = up_opt != nullptr ? (static_cast<const float*>(up_opt) + row_off) : (gp + K);
                    gv = gp[idx];
                    uv = up[idx];
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gv));
                const float val = (act_mode == static_cast<int>(ActMode::SiLU) ? gv * sig : sig) * uv;
                if constexpr (BF16) {
                    const uint16_t h = dev_bf16_from_f32(val);
                    if (out_gated != nullptr) static_cast<uint16_t*>(out_gated)[row_off + static_cast<size_t>(idx)] = h;
                    return dev_f32_from_bf16(h);
                } else {
                    if (out_gated != nullptr) static_cast<float*>(out_gated)[row_off + static_cast<size_t>(idx)] = val;
                    return val;
                }
            };

            int8_t* qr = q + row_off + static_cast<size_t>(base);
            if constexpr (!G256) {
                float v[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = eval_gated(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                if (lane == 0) s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] = sc;
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[j * SG + lane] = dev_quant_i8(v[j] * inv);
            } else {
                float v0[kNv], v1[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    v0[j] = eval_gated(base + j * SG + lane);
                    v1[j] = eval_gated(base + kBlockK + j * SG + lane);
                }
                if (rotated) {
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v0);
                    xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v1);
                }
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    amax = sycl::fmax(amax, sycl::fabs(v0[j]));
                    amax = sycl::fmax(amax, sycl::fabs(v1[j]));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                if (lane == 0) s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] = sc;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    qr[j * SG + lane] = dev_quant_i8(v0[j] * inv);
                    qr[kBlockK + j * SG + lane] = dev_quant_i8(v1[j] * inv);
                }
            }
        }
    }
};

template<int SG, bool BF16>
struct GatedHadQuantPerRowKernel {
    static constexpr int kWg = 256;
    static constexpr int kNv = kBlockK / SG;
    static constexpr int kNw = kWg / SG;
    const void* gate_up;
    const void* up_opt;
    void* out_gated;
    int8_t* q;
    float* s;
    int K;
    int act_mode;
    bool rotated;
    sycl::local_accessor<float, 1> smax;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int m = static_cast<int>(it.get_group(0));
            const int nblk = K / kBlockK;
            const size_t g_stride = static_cast<size_t>(up_opt != nullptr ? K : 2 * K);
            const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(K);

            auto eval_gated = [&](int idx, bool write_out) -> float {
                float gv = 0.0f, uv = 0.0f;
                if constexpr (BF16) {
                    const auto* gp = static_cast<const uint16_t*>(gate_up) + static_cast<size_t>(m) * g_stride;
                    const auto* up = up_opt != nullptr ? (static_cast<const uint16_t*>(up_opt) + row_off) : (gp + K);
                    gv = dev_f32_from_bf16(gp[idx]);
                    uv = dev_f32_from_bf16(up[idx]);
                } else {
                    const auto* gp = static_cast<const float*>(gate_up) + static_cast<size_t>(m) * g_stride;
                    const auto* up = up_opt != nullptr ? (static_cast<const float*>(up_opt) + row_off) : (gp + K);
                    gv = gp[idx];
                    uv = up[idx];
                }
                const float sig = 1.0f / (1.0f + sycl::exp(-gv));
                const float val = (act_mode == static_cast<int>(ActMode::SiLU) ? gv * sig : sig) * uv;
                if constexpr (BF16) {
                    const uint16_t h = dev_bf16_from_f32(val);
                    if (write_out && out_gated != nullptr)
                        static_cast<uint16_t*>(out_gated)[row_off + static_cast<size_t>(idx)] = h;
                    return dev_f32_from_bf16(h);
                } else {
                    if (write_out && out_gated != nullptr)
                        static_cast<float*>(out_gated)[row_off + static_cast<size_t>(idx)] = val;
                    return val;
                }
            };

            float amax = 0.0f;
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = eval_gated(base + j * SG + lane, true);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            if (lane == 0) smax[static_cast<size_t>(sgid)] = amax;
            sycl::group_barrier(it.get_group());
            float row_max = 0.0f;
#pragma unroll
            for (int w = 0; w < kNw; ++w) row_max = sycl::fmax(row_max, smax[static_cast<size_t>(w)]);
            row_max = sycl::fmax(row_max, 1e-8f);
            const float inv = 127.0f / row_max;
            if (it.get_local_id(0) == 0) {
                s[m] = rotated ? (row_max / (127.0f * sycl::sqrt(static_cast<float>(kBlockK)))) : (row_max / 127.0f);
            }

            int8_t* qr = q + row_off;
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = eval_gated(base + j * SG + lane, false);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[base + j * SG + lane] = dev_quant_i8(v[j] * inv);
            }
        }
    }
};

template<int SG, bool BF16>
struct VocabQuant16Kernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const void* x;
    int64_t ldx;
    int8_t* xh;
    int8_t* xl;
    float* xs;
    int M, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) +
                                static_cast<int64_t>(sg.get_group_linear_id());
            const int nkb = K / kBlockK;
            if (gid >= static_cast<int64_t>(M) * static_cast<int64_t>(nkb)) return;
            const int m = static_cast<int>(gid / nkb);
            const int kb = static_cast<int>(gid - static_cast<int64_t>(m) * nkb);
            const int base = kb * kBlockK;

            float v[kNv];
#pragma unroll
            for (int j = 0; j < kNv; ++j) {
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                                   static_cast<size_t>(base + j * SG + lane);
                if constexpr (BF16) v[j] = dev_f32_from_bf16(static_cast<const uint16_t*>(x)[idx]);
                else v[j] = static_cast<const float*>(x)[idx];
            }
            xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float inv = amax > 0.0f ? kVocabQMax / amax : 0.0f;
            if (lane == 0) xs[static_cast<size_t>(m) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)] = amax / kVocabQMax;

            const size_t obase = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(base);
#pragma unroll
            for (int j = 0; j < kNv; ++j) {
                const float cl = sycl::fmin(sycl::fmax(sycl::rint(v[j] * inv), -kVocabQMax), kVocabQMax);
                const int qv = static_cast<int>(cl);
                const int hi = (qv + 64) >> 7;
                const int lo = qv - (hi << 7);
                const size_t off = obase + static_cast<size_t>(j * SG + lane);
                xh[off] = static_cast<int8_t>(hi);
                xl[off] = static_cast<int8_t>(lo);
            }
        }
    }
};

// ============================================================================
// 2. Butterfly 16-row sub-group reduction (15-16 shuffles for all 16 rows)
// ============================================================================

template<int SG>
inline float reduce16_rows(const sycl::sub_group& sg, int lane, const float (&a)[16]) noexcept {
    if constexpr (SG == 32) {
        const bool h4 = (lane & 16) != 0;
        float b[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float keep = h4 ? a[q + 8] : a[q];
            const float send = h4 ? a[q] : a[q + 8];
            b[q] = keep + strata_shfl_xor(sg, send, 16u);
        }
        const bool h3 = (lane & 8) != 0;
        float c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float keep = h3 ? b[q + 4] : b[q];
            const float send = h3 ? b[q] : b[q + 4];
            c[q] = keep + strata_shfl_xor(sg, send, 8u);
        }
        const bool h2 = (lane & 4) != 0;
        float d[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float keep = h2 ? c[q + 2] : c[q];
            const float send = h2 ? c[q] : c[q + 2];
            d[q] = keep + strata_shfl_xor(sg, send, 4u);
        }
        const bool h1 = (lane & 2) != 0;
        const float keep = h1 ? d[1] : d[0];
        const float send = h1 ? d[0] : d[1];
        float e = keep + strata_shfl_xor(sg, send, 2u);
        e += strata_shfl_xor(sg, e, 1u);
        return e;   // lane 2*r (and 2*r+1) holds sum of row r (0..15)
    } else {
        // SG == 16: lane r (0..15) ends up holding sum of row r.
        const bool h3 = (lane & 8) != 0;
        float b[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float keep = h3 ? a[q + 8] : a[q];
            const float send = h3 ? a[q] : a[q + 8];
            b[q] = keep + strata_shfl_xor(sg, send, 8u);
        }
        const bool h2 = (lane & 4) != 0;
        float c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float keep = h2 ? b[q + 4] : b[q];
            const float send = h2 ? b[q] : b[q + 4];
            c[q] = keep + strata_shfl_xor(sg, send, 4u);
        }
        const bool h1 = (lane & 2) != 0;
        float d[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const float keep = h1 ? c[q + 2] : c[q];
            const float send = h1 ? c[q] : c[q + 2];
            d[q] = keep + strata_shfl_xor(sg, send, 2u);
        }
        const bool h0 = (lane & 1) != 0;
        const float keep = h0 ? d[1] : d[0];
        const float send = h0 ? d[0] : d[1];
        return keep + strata_shfl_xor(sg, send, 1u);
    }
}

// ============================================================================
// 3. Split-K 0-LUT DP4a GEMV for TrellisMad (M = 1 and small MT = 1..4)
// ============================================================================

struct EmptyGemvPair {};

struct PairGemvSide {
    DevCtx c1{};
    float* y1_f32 = nullptr;
    uint16_t* y1_bf16 = nullptr;
    int64_t ldy1 = 0;
    uint32_t n_rt0 = 0;
};

template<int B, int SC, int MT, int KW, int SG, bool BF16_OUT, bool M24, bool Paired = false>
struct IqrGemvMadKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;   // 1 for SG32, 2 for SG16
    using LocalRed = std::conditional_t<(KW > 1), sycl::local_accessor<float, 1>, EmptyGemvPair>;
    using PairArg = std::conditional_t<Paired, PairGemvSide, EmptyGemvPair>;
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    int m0, m_cnt;
    bool add;
    LocalRed s_red;
    PairArg pr;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            uint32_t rt = static_cast<uint32_t>(it.get_group(0));
            DevCtx c_use = c;
            float* y_f32_use = y_f32;
            uint16_t* y_bf16_use = y_bf16;
            int64_t ldy_use = ldy;
            if constexpr (Paired) {
                if (rt >= pr.n_rt0) {
                    c_use = pr.c1;
                    y_f32_use = pr.y1_f32;
                    y_bf16_use = pr.y1_bf16;
                    ldy_use = pr.ldy1;
                    rt -= pr.n_rt0;
                }
            }
            const uint32_t row0 = rt * 16u;
            const uint32_t st_mask = (1u << c_use.state_bits) - 1u;
            const uint32_t a24 = c_use.mad_a24;
            const uint32_t mb = c_use.mad_b;

            float acc[16][MT];
#pragma unroll
            for (int q = 0; q < 16; ++q) {
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[q][m] = 0.0f;
            }

            constexpr bool kSingleBuf = (SG == 16 || B >= 5);
            [[maybe_unused]] RawUnit<B, true> cur[kVlanesPerLane];
            [[maybe_unused]] RawUnit<B, true> nxt[kVlanesPerLane];
            if constexpr (!kSingleBuf) {
#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    cur[vl] = fetch_unit<B, true>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt,
                                                  static_cast<uint32_t>(wave), vlane,
                                                  static_cast<uint32_t>(wave) < c_use.nkb);
                }
            }

            for (uint32_t kb = static_cast<uint32_t>(wave); kb < c_use.nkb; kb += static_cast<uint32_t>(KW)) {
                if constexpr (kSingleBuf && !(SG == 16 && MT == 1)) {
                    // Single-buffered for 128-GRF SG=16 and wider B>=5 units (saves 11-15 regs -> drops B=5 below 64
                    // regs for 2x SM occupancy on SM80+/89 and eliminates 40-GRF spills on Intel Xe).
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        cur[vl] = fetch_unit<B, true>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt, kb, vlane, true);
                    }
                } else if constexpr (!kSingleBuf) {
                    if (kb + static_cast<uint32_t>(KW) < c_use.nkb) {
#pragma unroll
                        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                            nxt[vl] = fetch_unit<B, true>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt,
                                                          kb + static_cast<uint32_t>(KW), vlane, true);
                        }
                    }
                }

                float as[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        as[m] =
                            xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(c_use.nkb) + static_cast<size_t>(kb)];
                    } else {
                        as[m] = 0.0f;
                    }
                }

                float cf_val = 1.0f;
                float ws_lane = 1.0f;
                if constexpr (SC == static_cast<int>(ScaleKind::RowF32)) {
                    cf_val = eval_fold_scale<SC>(c_use, row0, kb);
                } else {
                    ws_lane = eval_fold_scale<SC>(c_use, row0 + static_cast<uint32_t>(lane & 15), kb);
                    if constexpr (MT == 1) ws_lane *= as[0];
                }
                float sc_m[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) sc_m[m] = cf_val * as[m];

                if constexpr (SG == 16 && MT == 1) {
                    // Fetch one vlane at a time and decode one column e at a time (e outer, q inner) into d_acc[16]:
                    // cuts live registers by ~42 (cur[2]->cur_vl + cw[4][NW]/mw[4][NW]->cw_e/mw_e) to eliminate
                    // 128-GRF spills on Intel Xe2 while halving select_from_group + FMA per kb.
                    int d_acc[16];
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        const RawUnit<B, true> cur_vl =
                            fetch_unit<B, true>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt, kb, vlane, true);

                        const size_t xoff = static_cast<size_t>(m0) * static_cast<size_t>(c_use.K) +
                                            static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                        const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
#pragma unroll
                        for (int r = 0; r < 16; ++r) d_acc[r] = (vl == 0) ? -xsum : (d_acc[r] - xsum);

                        auto run_col = [&](auto e_tag) {
                            constexpr int E = decltype(e_tag)::value;
                            uint32_t cw_e[RawUnit<B, true>::NW];
                            uint32_t mw_e[RawUnit<B, true>::NW];
                            build_trellis_col_and_mids_1<B, E>(cur_vl, cw_e, mw_e);
                            const int xr = static_cast<int>(splat_byte(xv, static_cast<uint32_t>(E)));
#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                const int r_loc = 15 - q;
                                const uint32_t h =
                                    mad_hash_t<M24>(trellis_state_fast_1<B>(cw_e, mw_e, q, st_mask), a24, mb);
                                d_acc[r_loc] = xe::dp4a(static_cast<int>(h), xr, d_acc[r_loc]);
                            }
                        };
                        run_col(std::integral_constant<int, 0>{});
                        run_col(std::integral_constant<int, 1>{});
                        run_col(std::integral_constant<int, 2>{});
                        run_col(std::integral_constant<int, 3>{});
                    }
#pragma unroll
                    for (int r_loc = 0; r_loc < 16; ++r_loc) {
                        const float scale_q =
                            (SC == static_cast<int>(ScaleKind::RowF32))
                                ? sc_m[0]
                                : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                        acc[r_loc][0] = sycl::fma(static_cast<float>(d_acc[r_loc]), scale_q, acc[r_loc][0]);
                    }
                } else {
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        uint32_t cw[4][RawUnit<B, true>::NW];
                        uint32_t mw[4][RawUnit<B, true>::NW];
                        build_trellis_columns<B>(cur[vl], cw);
                        build_trellis_mids<B>(cw, mw);

                        uint32_t xs_rep[MT][4];
                        int xsum[MT];
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            uint32_t xv = 0u;
                            if (MT == 1 || m < m_cnt) {
                                const size_t xoff = static_cast<size_t>(m0 + m) * static_cast<size_t>(c_use.K) +
                                                    static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                                xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                            }
                            xsum[m] = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
#pragma unroll
                            for (int e = 0; e < 4; ++e) xs_rep[m][e] = splat_byte(xv, static_cast<uint32_t>(e));
                        }

#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            const int r_loc = 15 - q;
                            uint32_t h[4];
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                h[e] = mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                            }
                            const float ws = (SC == static_cast<int>(ScaleKind::RowF32))
                                                 ? 1.0f
                                                 : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
#pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                if (MT == 1 || m < m_cnt) {
                                    int d = -xsum[m];
#pragma unroll
                                    for (int e = 0; e < 4; ++e) {
                                        d = xe::dp4a(static_cast<int>(h[e]), static_cast<int>(xs_rep[m][e]), d);
                                    }
                                    const float scale_q = (SC == static_cast<int>(ScaleKind::RowF32))
                                                              ? sc_m[m]
                                                              : ((MT == 1) ? ws : (ws * as[m]));
                                    acc[r_loc][m] = sycl::fma(static_cast<float>(d), scale_q, acc[r_loc][m]);
                                }
                            }
                        }
                        if constexpr (!kSingleBuf) cur[vl] = nxt[vl];
                    }
                }
            }

            // Reduce 16 rows across sub-group lanes (15-16 shuffles); bypass SLM + barrier when KW == 1
            if constexpr (KW == 1) {
                (void) tid;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        float a16[16];
#pragma unroll
                        for (int q = 0; q < 16; ++q) a16[q] = acc[q][m];
                        const float rv = reduce16_rows<SG>(sg, lane, a16);
                        if constexpr (SG == 32) {
                            if ((lane & 1) == 0) {
                                const int r_loc = lane >> 1;
                                const float sum = rv * eval_row_scale<SC>(c_use, row0 + static_cast<uint32_t>(r_loc));
                                const size_t yoff = static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy_use) +
                                                    static_cast<size_t>(row0 + static_cast<uint32_t>(r_loc));
                                if constexpr (BF16_OUT) {
                                    y_bf16_use[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                                } else {
                                    y_f32_use[yoff] = add ? (y_f32_use[yoff] + sum) : sum;
                                }
                            }
                        } else {
                            const int r_loc = lane;
                            const float sum = rv * eval_row_scale<SC>(c_use, row0 + static_cast<uint32_t>(r_loc));
                            const size_t yoff = static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy_use) +
                                                static_cast<size_t>(row0 + static_cast<uint32_t>(r_loc));
                            if constexpr (BF16_OUT) {
                                y_bf16_use[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                            } else {
                                y_f32_use[yoff] = add ? (y_f32_use[yoff] + sum) : sum;
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        float a16[16];
#pragma unroll
                        for (int q = 0; q < 16; ++q) a16[q] = acc[q][m];
                        const float rv = reduce16_rows<SG>(sg, lane, a16);
                        if constexpr (SG == 32) {
                            if ((lane & 1) == 0) {
                                const int r_loc = lane >> 1;
                                const size_t roff = (static_cast<size_t>(wave) * 16u + static_cast<size_t>(r_loc)) *
                                                        static_cast<size_t>(MT) +
                                                    static_cast<size_t>(m);
                                s_red[roff] = rv;
                            }
                        } else {
                            const size_t roff =
                                (static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)) * static_cast<size_t>(MT) +
                                static_cast<size_t>(m);
                            s_red[roff] = rv;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());

                for (int idx = tid; idx < 16 * MT; idx += kWg) {
                    const int r_loc = idx / MT;
                    const int m = idx % MT;
                    if (MT == 1 || m < m_cnt) {
                        float sum = 0.0f;
#pragma unroll
                        for (int w = 0; w < KW; ++w) {
                            const size_t roff =
                                (static_cast<size_t>(w) * 16u + static_cast<size_t>(r_loc)) * static_cast<size_t>(MT) +
                                static_cast<size_t>(m);
                            sum += s_red[roff];
                        }
                        sum *= eval_row_scale<SC>(c_use, row0 + static_cast<uint32_t>(r_loc));
                        const size_t yoff = static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy_use) +
                                            static_cast<size_t>(row0 + static_cast<uint32_t>(r_loc));
                        if constexpr (BF16_OUT) {
                            y_bf16_use[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                        } else {
                            y_f32_use[yoff] = add ? (y_f32_use[yoff] + sum) : sum;
                        }
                    }
                }
            }
        }
    }
};

// Fused GatedHadQuantV2 (M=1, SiLU, fwht_block=128) + TrellisMad GEMM: computes FWHT128+INT8 per k-block inside each
// sub-group, transposes strided lanes into contiguous bytes via per-wave SLM, and runs the 1-vlane TrellisMad dot.
template<int B, int SC, int KW, int SG, bool M24>
struct IqrGemvMadFromGatedV2Kernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    static constexpr int kNv = kBlockK / SG;
    using LocalRed = std::conditional_t<(KW > 1), sycl::local_accessor<float, 1>, EmptyGemvPair>;
    DevCtx c;
    const float* gate;
    const float* up;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    float* y;
    int64_t ldy;
    float inv_sqrt_128;
    sycl::local_accessor<uint32_t, 1> s_xq;
    LocalRed s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            constexpr float kInv127 = 1.0f / 127.0f;
            const auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t rt = static_cast<uint32_t>(it.get_group(0));
            const uint32_t row0 = rt * 16u;
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;
            uint32_t* wave_u32 =
                s_xq.template get_multi_ptr<sycl::access::decorated::no>().get() + static_cast<size_t>(wave) * 32u;
            int8_t* wave_i8 = reinterpret_cast<int8_t*>(wave_u32);
            (void) ldy;

            float acc[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) acc[q] = 0.0f;

            for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                const int bbase = static_cast<int>(kb * kBlockK);
                float v[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    const int col = bbase + j * SG + lane;
                    const float gv = gate[col];
                    const float uv = up[col];
                    float val = gv / (1.0f + sycl::exp(-gv)) * uv;
                    if (smooth_inv != nullptr) val = val * smooth_inv[col];
                    if (sign_u8 != nullptr) {
                        const bool neg = ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u;
                        if (neg) val = -val;
                    }
                    v[j] = val;
                }
                xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    const float val = v[j] * inv_sqrt_128;
                    v[j] = val;
                    amax = sycl::fmax(amax, sycl::fabs(val));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sx = amax * kInv127;
                const float inv = (sx == 0.0f) ? 0.0f : (1.0f / sx);
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    wave_i8[j * SG + lane] = (sx == 0.0f) ? int8_t{0} : dev_quant_i8(v[j] * inv);
                }
                sycl::group_barrier(sg);

                const float cf_val =
                    (SC == static_cast<int>(ScaleKind::RowF32)) ? eval_fold_scale<SC>(c, row0, kb) : 1.0f;
                const float sc_uniform = cf_val * sx;
                const float ws_lane =
                    (SC == static_cast<int>(ScaleKind::RowF32))
                        ? sc_uniform
                        : (eval_fold_scale<SC>(c, row0 + static_cast<uint32_t>(lane & 15), kb) * sx);

                int d_acc[16];
#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    const auto cur_vl = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                    const uint32_t xv = wave_u32[vlane];
                    const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
#pragma unroll
                    for (int r = 0; r < 16; ++r) d_acc[r] = (vl == 0) ? -xsum : (d_acc[r] - xsum);
                    auto run_col = [&](auto e_tag) {
                        constexpr int E = decltype(e_tag)::value;
                        uint32_t cw_e[RawUnit<B, true>::NW];
                        uint32_t mw_e[RawUnit<B, true>::NW];
                        build_trellis_col_and_mids_1<B, E>(cur_vl, cw_e, mw_e);
                        const int xr = static_cast<int>(splat_byte(xv, static_cast<uint32_t>(E)));
#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            const int r_loc = 15 - q;
                            const uint32_t h =
                                mad_hash_t<M24>(trellis_state_fast_1<B>(cw_e, mw_e, q, st_mask), a24, mb);
                            d_acc[r_loc] = xe::dp4a(static_cast<int>(h), xr, d_acc[r_loc]);
                        }
                    };
                    run_col(std::integral_constant<int, 0>{});
                    run_col(std::integral_constant<int, 1>{});
                    run_col(std::integral_constant<int, 2>{});
                    run_col(std::integral_constant<int, 3>{});
                }
#pragma unroll
                for (int r_loc = 0; r_loc < 16; ++r_loc) {
                    const float scale_q =
                        (SC == static_cast<int>(ScaleKind::RowF32))
                            ? sc_uniform
                            : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                    acc[r_loc] = sycl::fma(static_cast<float>(d_acc[r_loc]), scale_q, acc[r_loc]);
                }
            }

            const float rv = reduce16_rows<SG>(sg, lane, acc);
            if constexpr (KW == 1) {
                (void) tid;
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const int r_loc = lane >> 1;
                        y[row0 + static_cast<uint32_t>(r_loc)] =
                            rv * eval_row_scale<SC>(c, row0 + static_cast<uint32_t>(r_loc));
                    }
                } else {
                    const int r_loc = lane;
                    y[row0 + static_cast<uint32_t>(r_loc)] =
                        rv * eval_row_scale<SC>(c, row0 + static_cast<uint32_t>(r_loc));
                }
            } else {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const int r_loc = lane >> 1;
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(r_loc)] = rv;
                    }
                } else {
                    s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                }
                sycl::group_barrier(it.get_group());
                if (tid < 16) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < KW; ++w) {
                        sum += s_red[static_cast<size_t>(w) * 16u + static_cast<size_t>(tid)];
                    }
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    y[r] = sum * eval_row_scale<SC>(c, r);
                }
            }
        }
    }
};

// ============================================================================
// 4. Split-K DP4a GEMV for TrellisLut / ScalarTable / Zero
// ============================================================================

template<int B, int KIND_V, int SC, int KW, bool BF16_OUT>
struct IqrGemvLutKernel {
    static constexpr int kWg = KW * 32;
    static constexpr bool IS_TR = (KIND_V == static_cast<int>(Kind::TrellisLut));
    static constexpr bool IS_ZERO = (KIND_V == static_cast<int>(Kind::Zero));
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    int M;
    bool add;
    sycl::local_accessor<int8_t, 1> s_lut;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wave = static_cast<int>(sg.get_group_linear_id());
        const uint32_t rt = static_cast<uint32_t>(it.get_group(0));
        const uint32_t row0 = rt * 16u;

        if constexpr (!IS_ZERO) {
            const uint32_t ntab = IS_TR ? (1u << c.state_bits) : 256u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < ntab; i += static_cast<uint32_t>(kWg)) {
                s_lut[i] = c.lut[i];
            }
            sycl::group_barrier(it.get_group());
        }

        const int8_t* lut_ptr = IS_ZERO ? nullptr : &s_lut[0];
        for (int m = 0; m < M; ++m) {
            float acc[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) acc[q] = 0.0f;

            for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                const auto raw =
                    fetch_unit<B, IS_TR>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
                uint32_t w[16];
                if constexpr (IS_TR) {
                    decode_trellis_unit_i8<B, false>(raw, c, lut_ptr, w);
                } else {
                    decode_scalar_unit_i8<B, IS_ZERO>(raw, c, lut_ptr, rt, kb, w);
                }
                const size_t xoff = static_cast<size_t>(m) * static_cast<size_t>(c.K) +
                                    static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                const int xv = *reinterpret_cast<const int*>(xq + xoff);
                const float as = xs[static_cast<size_t>(m) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)];
                const float ws_lane = eval_fold_scale<SC>(c, row0 + static_cast<uint32_t>(lane & 15), kb) * as;
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int d = xe::dp4a(static_cast<int>(w[q]), xv, 0);
                    const float ws_as = sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(q));
                    acc[q] = sycl::fma(static_cast<float>(d), ws_as, acc[q]);
                }
            }
            const float rv = reduce16_rows<32>(sg, lane, acc);
            if ((lane & 1) == 0) s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
            sycl::group_barrier(it.get_group());
            if (tid < 16) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < KW; ++w) sum += s_red[static_cast<size_t>(w) * 16u + static_cast<size_t>(tid)];
                sum *= eval_row_scale<SC>(c, row0 + static_cast<uint32_t>(tid));
                const size_t yoff =
                    static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(row0 + static_cast<uint32_t>(tid));
                if constexpr (BF16_OUT) {
                    y_bf16[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                } else {
                    y_f32[yoff] = add ? (y_f32[yoff] + sum) : sum;
                }
            }
            sycl::group_barrier(it.get_group());
        }
    }
};

// ============================================================================
// 4b. Split-K DP4a GEMV for MIX2 v2 mix.madg (G in {2, 4}, KBITS in {3, 5, 7})
// ============================================================================

template<int G, int KBITS, int SC, int MT, int KW, int SG, bool BF16_OUT, bool Paired = false>
struct IqrGemvMadgKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    int m0;
    int m_cnt;
    uint32_t n_rt_tot;
    bool add;
    std::conditional_t<KW == 1, EmptyGemvPair, sycl::local_accessor<float, 1>> s_red;
    std::conditional_t<Paired, PairGemvSide, EmptyGemvPair> pr;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(0));
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t grp = static_cast<uint32_t>(it.get_group(0));
            const int m_blk = (MT == 4 && m_cnt > 4) ? static_cast<int>(grp / n_rt_tot) : 0;
            uint32_t rt = (MT == 4 && m_cnt > 4) ? (grp % n_rt_tot) : grp;
            const int m0_use = m0 + m_blk * MT;
            const int mc_use = (m_cnt - m_blk * MT < MT) ? (m_cnt - m_blk * MT) : MT;
            DevCtx c_use = c;
            float* y_f32_use = y_f32;
            uint16_t* y_bf16_use = y_bf16;
            int64_t ldy_use = ldy;
            if constexpr (Paired) {
                if (rt >= pr.n_rt0) {
                    c_use = pr.c1;
                    y_f32_use = pr.y1_f32;
                    y_bf16_use = pr.y1_bf16;
                    ldy_use = pr.ldy1;
                    rt -= pr.n_rt0;
                }
            }
            const uint32_t row0 = rt * 16u;

            constexpr int kS = MadgRawUnit<G, KBITS>::kS;
            constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
            constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
            constexpr uint32_t kStMask = 0xFFFu;

            float acc[16][MT];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;
            }

            MadgRawUnit<G, KBITS> cur[kVlanesPerLane];
            [[maybe_unused]] MadgRawUnit<G, KBITS> nxt[kVlanesPerLane];
            if constexpr (SG != 16) {
#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    cur[vl] = fetch_madg_unit<G, KBITS>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt,
                                                        static_cast<uint32_t>(wave), vlane,
                                                        static_cast<uint32_t>(wave) < c_use.nkb);
                }
            }

            for (uint32_t kb = static_cast<uint32_t>(wave); kb < c_use.nkb; kb += static_cast<uint32_t>(KW)) {
                if constexpr (SG == 16) {
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        cur[vl] =
                            fetch_madg_unit<G, KBITS>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt, kb, vlane, true);
                    }
                } else if (kb + static_cast<uint32_t>(KW) < c_use.nkb) {
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        nxt[vl] = fetch_madg_unit<G, KBITS>(c_use.w_u32, c_use.nkb, c_use.run_tiles, rt,
                                                            kb + static_cast<uint32_t>(KW), vlane, true);
                    }
                }

                float as[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    as[m] = (MT == 1 || m < mc_use) ? xs[static_cast<size_t>(m0_use + m) *
                                                             static_cast<size_t>(c_use.nkb) +
                                                         static_cast<size_t>(kb)]
                                                    : 0.0f;
                }
                float cf_val = 1.0f;
                float ws_lane = 1.0f;
                if constexpr (SC == static_cast<int>(ScaleKind::RowF32)) {
                    cf_val = eval_fold_scale<SC>(c_use, row0, kb);
                } else {
                    ws_lane = eval_fold_scale<SC>(c_use, row0 + static_cast<uint32_t>(lane & 15), kb);
                    if constexpr (MT == 1) ws_lane *= as[0];
                }
                float sc_m[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) sc_m[m] = cf_val * as[m];

#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    uint32_t xs_rep[MT][4];
                    int xsum[MT];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        uint32_t xv = 0u;
                        if (MT == 1 || m < mc_use) {
                            const size_t xoff = static_cast<size_t>(m0_use + m) * static_cast<size_t>(c_use.K) +
                                                static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                            xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                        }
                        xsum[m] = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
#pragma unroll
                        for (int e = 0; e < 4; ++e) xs_rep[m][e] = splat_byte(xv, static_cast<uint32_t>(e));
                    }

                    uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (int p = 0; p < kPrev; ++p) {
                        const uint32_t pk = cur[vl].prev[p];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
                            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                        }
                    }
#pragma unroll
                    for (int s = 0; s < kS; ++s) {
                        const uint32_t pk = cur[vl].cur[s];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
                            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                        }
#pragma unroll
                        for (int j = 0; j < G; ++j) {
                            const int r_loc = s * G + j;
                            const uint32_t aj = c_use.mad_a_g[j];
                            const uint32_t bj = c_use.mad_b_g[j];
                            uint32_t h[4];
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                h[e] = mad_hash24(st[e], aj, bj);
                            }
                            const float ws = (SC == static_cast<int>(ScaleKind::RowF32))
                                                 ? 1.0f
                                                 : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
#pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                if (MT == 1 || m < mc_use) {
                                    int d = -xsum[m];
#pragma unroll
                                    for (int e = 0; e < 4; ++e) {
                                        d = xe::dp4a(static_cast<int>(h[e]), static_cast<int>(xs_rep[m][e]), d);
                                    }
                                    const float scale_q = (SC == static_cast<int>(ScaleKind::RowF32))
                                                              ? sc_m[m]
                                                              : ((MT == 1) ? ws : (ws * as[m]));
                                    acc[r_loc][m] = sycl::fma(static_cast<float>(d), scale_q, acc[r_loc][m]);
                                }
                            }
                        }
                    }
                    if constexpr (SG != 16) cur[vl] = nxt[vl];
                }
            }

            if constexpr (KW == 1) {
                (void) tid;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < mc_use) {
                        float a16[16];
#pragma unroll
                        for (int r = 0; r < 16; ++r) a16[r] = acc[r][m];
                        const float rv = reduce16_rows<SG>(sg, lane, a16);
                        if constexpr (SG == 32) {
                            if ((lane & 1) == 0) {
                                const int r_loc = lane >> 1;
                                const float sum = rv * eval_row_scale<SC>(c_use, row0 + static_cast<uint32_t>(r_loc));
                                const size_t yoff = static_cast<size_t>(m0_use + m) * static_cast<size_t>(ldy_use) +
                                                    static_cast<size_t>(row0 + static_cast<uint32_t>(r_loc));
                                if constexpr (BF16_OUT) {
                                    y_bf16_use[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                                } else {
                                    y_f32_use[yoff] = add ? (y_f32_use[yoff] + sum) : sum;
                                }
                            }
                        } else {
                            const float sum = rv * eval_row_scale<SC>(c_use, row0 + static_cast<uint32_t>(lane));
                            const size_t yoff = static_cast<size_t>(m0_use + m) * static_cast<size_t>(ldy_use) +
                                                static_cast<size_t>(row0 + static_cast<uint32_t>(lane));
                            if constexpr (BF16_OUT) {
                                y_bf16_use[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                            } else {
                                y_f32_use[yoff] = add ? (y_f32_use[yoff] + sum) : sum;
                            }
                        }
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < mc_use) {
                        float a16[16];
#pragma unroll
                        for (int r = 0; r < 16; ++r) a16[r] = acc[r][m];
                        const float rv = reduce16_rows<SG>(sg, lane, a16);
                        if constexpr (SG == 32) {
                            if ((lane & 1) == 0) {
                                const int r_loc = lane >> 1;
                                const size_t roff =
                                    (static_cast<size_t>(wave) * 16u + static_cast<size_t>(r_loc)) *
                                        static_cast<size_t>(MT) +
                                    static_cast<size_t>(m);
                                s_red[roff] = rv;
                            }
                        } else {
                            const size_t roff =
                                (static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)) *
                                    static_cast<size_t>(MT) +
                                static_cast<size_t>(m);
                            s_red[roff] = rv;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int idx = tid; idx < 16 * MT; idx += kWg) {
                    const int r_loc = idx / MT;
                    const int m = idx % MT;
                    if (MT == 1 || m < mc_use) {
                        float sum = 0.0f;
#pragma unroll
                        for (int wv = 0; wv < KW; ++wv) {
                            const size_t roff =
                                (static_cast<size_t>(wv) * 16u + static_cast<size_t>(r_loc)) *
                                    static_cast<size_t>(MT) +
                                static_cast<size_t>(m);
                            sum += s_red[roff];
                        }
                        sum *= eval_row_scale<SC>(c_use, row0 + static_cast<uint32_t>(r_loc));
                        const size_t yoff = static_cast<size_t>(m0_use + m) * static_cast<size_t>(ldy_use) +
                                            static_cast<size_t>(row0 + static_cast<uint32_t>(r_loc));
                        if constexpr (BF16_OUT) {
                            y_bf16_use[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                        } else {
                            y_f32_use[yoff] = add ? (y_f32_use[yoff] + sum) : sum;
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// 5. Split-K DP4a GEMV for SignedI8 (group=128 bf16 or group=256 u8*bf16)
// ============================================================================

template<int SC, bool BF16_OUT, int SG = 32>
struct IqrGemvI8Kernel {
    static_assert(SG == 16 || SG == 32, "IqrGemvI8Kernel supports SG=16 or SG=32");
    static constexpr int kWg = 128;   // 8 rows/WG (SG=16) or 4 rows/WG (SG=32)
    static constexpr int kRowsPerWg = kWg / SG;
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    int M;
    bool add;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
            return;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const uint32_t r =
                static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kRowsPerWg) + static_cast<uint32_t>(sgid);
            if (r >= c.N) return;
            const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r) * static_cast<size_t>(c.K);
            constexpr bool kG256 = (SC == static_cast<int>(ScaleKind::U8Group256RowBf16));
            const uint32_t ngrp = kG256 ? (c.K / 256u) : (c.K / 128u);
            const float r_s2 = kG256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]) : 1.0f;

            for (int m = 0; m < M; ++m) {
                const int8_t* xr = xq + static_cast<size_t>(m) * static_cast<size_t>(c.K);
                const float* xsr = xs + static_cast<size_t>(m) * static_cast<size_t>(ngrp);
                float acc = 0.0f;
                if constexpr (!kG256) {
                    const auto* sr =
                        static_cast<const uint16_t*>(c.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
                    for (uint32_t g = 0; g < ngrp; ++g) {
                        if constexpr (SG == 16) {
                            const size_t off = static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 8u;
                            const u32x2 wv = *reinterpret_cast<const u32x2*>(w8 + off);
                            const u32x2 xv = *reinterpret_cast<const u32x2*>(xr + off);
                            int d = xe::dp4a(static_cast<int>(wv[0]), static_cast<int>(xv[0]), 0);
                            d = xe::dp4a(static_cast<int>(wv[1]), static_cast<int>(xv[1]), d);
                            acc = sycl::fma(static_cast<float>(d), dev_f32_from_bf16(sr[g]) * xsr[g], acc);
                        } else {
                            const size_t off = static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
                            const int wv = *reinterpret_cast<const int*>(w8 + off);
                            const int xv = *reinterpret_cast<const int*>(xr + off);
                            const int d = xe::dp4a(wv, xv, 0);
                            acc = sycl::fma(static_cast<float>(d), dev_f32_from_bf16(sr[g]) * xsr[g], acc);
                        }
                    }
                } else {
                    const auto* sr =
                        static_cast<const uint8_t*>(c.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
                    for (uint32_t g = 0; g < ngrp; ++g) {
                        if constexpr (SG == 16) {
                            const size_t off = static_cast<size_t>(g) * 256u + static_cast<size_t>(lane) * 16u;
                            const u32x4 wv = *reinterpret_cast<const u32x4*>(w8 + off);
                            const u32x4 xv = *reinterpret_cast<const u32x4*>(xr + off);
                            int d = xe::dp4a(static_cast<int>(wv[0]), static_cast<int>(xv[0]), 0);
                            d = xe::dp4a(static_cast<int>(wv[1]), static_cast<int>(xv[1]), d);
                            d = xe::dp4a(static_cast<int>(wv[2]), static_cast<int>(xv[2]), d);
                            d = xe::dp4a(static_cast<int>(wv[3]), static_cast<int>(xv[3]), d);
                            const float ws = static_cast<float>(sr[g]) * r_s2;
                            acc = sycl::fma(static_cast<float>(d), ws * xsr[g], acc);
                        } else {
                            const size_t off = static_cast<size_t>(g) * 256u + static_cast<size_t>(lane) * 8u;
                            const u32x2 wv = *reinterpret_cast<const u32x2*>(w8 + off);
                            const u32x2 xv = *reinterpret_cast<const u32x2*>(xr + off);
                            int d = xe::dp4a(static_cast<int>(wv[0]), static_cast<int>(xv[0]), 0);
                            d = xe::dp4a(static_cast<int>(wv[1]), static_cast<int>(xv[1]), d);
                            const float ws = static_cast<float>(sr[g]) * r_s2;
                            acc = sycl::fma(static_cast<float>(d), ws * xsr[g], acc);
                        }
                    }
                }
                const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    const size_t yoff = static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r);
                    if constexpr (BF16_OUT) {
                        y_bf16[yoff] = add ? dev_hf_sat_bits(sum) : dev_bf16_from_f32(sum);
                    } else {
                        y_f32[yoff] = add ? (y_f32[yoff] + sum) : sum;
                    }
                }
            }
        }
    }
};

// ============================================================================
// 5b. Tiled DP4a GEMM (BM=32, BN=64, BK=128) for non-MMA prefill / batch M >= 2..4
// ============================================================================

namespace dp4a_dense {
constexpr int kWg = 128;
constexpr int kBStride = 65;  // +1 pad eliminates SLM bank conflicts on both transpose-write and unit-stride read
constexpr uint32_t kGrpN = 8u;
constexpr size_t kOffA = 0u;             // uint32_t[32 * 32] = 4,096 B
constexpr size_t kOffB = kOffA + 4096u;  // uint32_t[32 * 65] = 8,320 B
constexpr size_t kOffAs = kOffB + 8320u; // float[32] = 128 B
constexpr size_t kOffWs = kOffAs + 128u; // float[64] = 256 B
constexpr size_t kLocal = kOffWs + 256u; // 12,800 B (12.5 KiB <= 32 KiB)

template<int SG>
constexpr uint32_t kBm = (SG == 32) ? 16u : 32u;
template<int SG>
constexpr int kRm = (SG == 32) ? 2 : 4;

template<typename T>
inline auto local_as(
    sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) noexcept {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(
        static_cast<V>(p));
}

template<uint32_t BM>
[[maybe_unused]] inline void swizzle_tile(uint32_t gid, uint32_t M, uint32_t N, uint32_t& tm_blk,
                                          uint32_t& tn_blk) noexcept {
    const uint32_t n_tm = (M + BM - 1u) / BM;
    const uint32_t n_tn = (N + 63u) / 64u;
    const uint32_t grp_sz = n_tm * kGrpN;
    const uint32_t g_idx = gid / grp_sz;
    const uint32_t rem = gid - g_idx * grp_sz;
    const uint32_t tn0 = g_idx * kGrpN;
    const uint32_t gn = (n_tn - tn0 < kGrpN) ? (n_tn - tn0) : kGrpN;
    tm_blk = rem / gn;
    tn_blk = tn0 + (rem - tm_blk * gn);
}

template<uint32_t BM>
[[maybe_unused]] inline void load_tile_a(const int8_t* xq, uint32_t K, uint32_t m0, uint32_t m_cnt, uint32_t kb,
                                         uint32_t tid, uint32_t* s_A) noexcept {
    const uint32_t a_row0 = tid >> 5;  // 0..3
    const uint32_t a_k4 = tid & 31u;   // 0..31 (coalesced 128 B cache line across 32 threads)
    const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(a_k4) * 4u;
    if constexpr (BM == 16u) {
#pragma clang loop unroll(disable)
        for (uint32_t mr = 0u; mr < BM; mr += 4u) {
            const uint32_t m = mr + a_row0;
            uint32_t xv = 0u;
            if (m < m_cnt) {
                xv = *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(K) +
                                                        k_off);
            }
            s_A[static_cast<size_t>(m) * 32u + static_cast<size_t>(a_k4)] = xv;
        }
    } else {
#pragma unroll
        for (uint32_t mr = 0u; mr < BM; mr += 4u) {
            const uint32_t m = mr + a_row0;
            uint32_t xv = 0u;
            if (m < m_cnt) {
                xv = *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(K) +
                                                        k_off);
            }
            s_A[static_cast<size_t>(m) * 32u + static_cast<size_t>(a_k4)] = xv;
        }
    }
}

template<bool UNIFORM_W_SCALE, int RM>
[[maybe_unused]] inline void dp4a_tile_mma(const uint32_t* s_A, const uint32_t* s_B, const float* s_as,
                                           const float* s_ws, uint32_t tm, uint32_t tn,
                                           float (&acc_f)[RM][4]) noexcept {
    int32_t acc_i[RM][4];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
#pragma unroll
        for (int rn = 0; rn < 4; ++rn) acc_i[rm][rn] = 0;
    }
    const uint32_t m0_loc = tm * static_cast<uint32_t>(RM);
    if constexpr (RM == 2) {
        const uint32_t* a0 = s_A + static_cast<size_t>(m0_loc + 0u) * 32u;
        const uint32_t* a1 = s_A + static_cast<size_t>(m0_loc + 1u) * 32u;
#pragma clang loop unroll(disable)
        for (uint32_t k4 = 0u; k4 < 32u; ++k4) {
            const int av0 = static_cast<int>(a0[k4]);
            const int av1 = static_cast<int>(a1[k4]);
            const uint32_t* bp = s_B + static_cast<size_t>(k4) * kBStride + static_cast<size_t>(tn);
            const int bv0 = static_cast<int>(bp[0]);
            const int bv1 = static_cast<int>(bp[16]);
            const int bv2 = static_cast<int>(bp[32]);
            const int bv3 = static_cast<int>(bp[48]);
            acc_i[0][0] = xe::dp4a(av0, bv0, acc_i[0][0]);
            acc_i[0][1] = xe::dp4a(av0, bv1, acc_i[0][1]);
            acc_i[0][2] = xe::dp4a(av0, bv2, acc_i[0][2]);
            acc_i[0][3] = xe::dp4a(av0, bv3, acc_i[0][3]);
            acc_i[1][0] = xe::dp4a(av1, bv0, acc_i[1][0]);
            acc_i[1][1] = xe::dp4a(av1, bv1, acc_i[1][1]);
            acc_i[1][2] = xe::dp4a(av1, bv2, acc_i[1][2]);
            acc_i[1][3] = xe::dp4a(av1, bv3, acc_i[1][3]);
        }
    } else {
        const uint32_t* a0 = s_A + static_cast<size_t>(m0_loc + 0u) * 32u;
        const uint32_t* a1 = s_A + static_cast<size_t>(m0_loc + 1u) * 32u;
        const uint32_t* a2 = s_A + static_cast<size_t>(m0_loc + 2u) * 32u;
        const uint32_t* a3 = s_A + static_cast<size_t>(m0_loc + 3u) * 32u;
#pragma unroll 4
        for (uint32_t k4 = 0u; k4 < 32u; ++k4) {
            const int av0 = static_cast<int>(a0[k4]);
            const int av1 = static_cast<int>(a1[k4]);
            const int av2 = static_cast<int>(a2[k4]);
            const int av3 = static_cast<int>(a3[k4]);
            const uint32_t* bp = s_B + static_cast<size_t>(k4) * kBStride + static_cast<size_t>(tn);
            const int bv0 = static_cast<int>(bp[0]);
            const int bv1 = static_cast<int>(bp[16]);
            const int bv2 = static_cast<int>(bp[32]);
            const int bv3 = static_cast<int>(bp[48]);
            acc_i[0][0] = xe::dp4a(av0, bv0, acc_i[0][0]);
            acc_i[0][1] = xe::dp4a(av0, bv1, acc_i[0][1]);
            acc_i[0][2] = xe::dp4a(av0, bv2, acc_i[0][2]);
            acc_i[0][3] = xe::dp4a(av0, bv3, acc_i[0][3]);
            acc_i[1][0] = xe::dp4a(av1, bv0, acc_i[1][0]);
            acc_i[1][1] = xe::dp4a(av1, bv1, acc_i[1][1]);
            acc_i[1][2] = xe::dp4a(av1, bv2, acc_i[1][2]);
            acc_i[1][3] = xe::dp4a(av1, bv3, acc_i[1][3]);
            acc_i[2][0] = xe::dp4a(av2, bv0, acc_i[2][0]);
            acc_i[2][1] = xe::dp4a(av2, bv1, acc_i[2][1]);
            acc_i[2][2] = xe::dp4a(av2, bv2, acc_i[2][2]);
            acc_i[2][3] = xe::dp4a(av2, bv3, acc_i[2][3]);
            acc_i[3][0] = xe::dp4a(av3, bv0, acc_i[3][0]);
            acc_i[3][1] = xe::dp4a(av3, bv1, acc_i[3][1]);
            acc_i[3][2] = xe::dp4a(av3, bv2, acc_i[3][2]);
            acc_i[3][3] = xe::dp4a(av3, bv3, acc_i[3][3]);
        }
    }
    float ws0 = 1.0f, ws1 = 1.0f, ws2 = 1.0f, ws3 = 1.0f;
    if constexpr (!UNIFORM_W_SCALE) {
        ws0 = s_ws[tn + 0u];
        ws1 = s_ws[tn + 16u];
        ws2 = s_ws[tn + 32u];
        ws3 = s_ws[tn + 48u];
    }
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const float as_v = s_as[m0_loc + static_cast<uint32_t>(rm)];
        if constexpr (UNIFORM_W_SCALE) {
            acc_f[rm][0] = sycl::fma(static_cast<float>(acc_i[rm][0]), as_v, acc_f[rm][0]);
            acc_f[rm][1] = sycl::fma(static_cast<float>(acc_i[rm][1]), as_v, acc_f[rm][1]);
            acc_f[rm][2] = sycl::fma(static_cast<float>(acc_i[rm][2]), as_v, acc_f[rm][2]);
            acc_f[rm][3] = sycl::fma(static_cast<float>(acc_i[rm][3]), as_v, acc_f[rm][3]);
        } else {
            acc_f[rm][0] = sycl::fma(static_cast<float>(acc_i[rm][0]), as_v * ws0, acc_f[rm][0]);
            acc_f[rm][1] = sycl::fma(static_cast<float>(acc_i[rm][1]), as_v * ws1, acc_f[rm][1]);
            acc_f[rm][2] = sycl::fma(static_cast<float>(acc_i[rm][2]), as_v * ws2, acc_f[rm][2]);
            acc_f[rm][3] = sycl::fma(static_cast<float>(acc_i[rm][3]), as_v * ws3, acc_f[rm][3]);
        }
    }
}

template<bool OUT16>
[[maybe_unused]] inline void store_dense(float* y_f32, uint16_t* y_16, int64_t ldy, uint32_t row, uint32_t col,
                                         float val, bool flag) noexcept {
    const size_t yoff = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col);
    if constexpr (OUT16) {
        y_16[yoff] = flag ? dev_hf_sat_bits(val) : dev_bf16_from_f32(val);
    } else {
        y_f32[yoff] = flag ? (y_f32[yoff] + val) : val;
    }
}
}  // namespace dp4a_dense

template<int B, int SC, int SG, bool OUT16>
struct IqrDp4aGemmMadKernel {
    static constexpr int kWg = dp4a_dense::kWg;
    static constexpr uint32_t kBm = dp4a_dense::kBm<SG>;
    static constexpr int kRm = dp4a_dense::kRm<SG>;
    static constexpr size_t kLocal = dp4a_dense::kLocal;
    static constexpr bool kRowF32 = (SC == static_cast<int>(ScaleKind::RowF32));
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_16;
    int64_t ldy;
    uint32_t M;
    bool flag;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            uint32_t tm_blk = 0u, tn_blk = 0u;
            dp4a_dense::swizzle_tile<kBm>(static_cast<uint32_t>(it.get_group(0)), M, c.N, tm_blk, tn_blk);
            const uint32_t m0 = tm_blk * kBm;
            const uint32_t n0 = tn_blk * 64u;
            if (m0 >= M || n0 >= c.N) return;
            const uint32_t m_cnt = (M - m0 < kBm) ? (M - m0) : kBm;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* s_A = dp4a_dense::local_as<uint32_t>(base_p + dp4a_dense::kOffA).get();
            uint32_t* s_B = dp4a_dense::local_as<uint32_t>(base_p + dp4a_dense::kOffB).get();
            float* s_as = dp4a_dense::local_as<float>(base_p + dp4a_dense::kOffAs).get();
            float* s_ws = dp4a_dense::local_as<float>(base_p + dp4a_dense::kOffWs).get();

            const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));
            const uint32_t rt_loc = tid >> 5;
            const uint32_t vlane = tid & 31u;
            const uint32_t rt = tn_blk * 4u + rt_loc;
            const bool rt_ok = (rt * 16u < c.N);
            const uint32_t tm = tid >> 4;
            const uint32_t tn = tid & 15u;
            const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;

            float acc_f[kRm][4];
#pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
            }

            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                dp4a_dense::load_tile_a<kBm>(xq, c.K, m0, m_cnt, kb, tid, s_A);
                if (tid < kBm) {
                    const float cf = kRowF32 ? eval_fold_scale<SC>(c, n0, kb) : 1.0f;
                    s_as[tid] = (tid < m_cnt)
                                    ? (xs[static_cast<size_t>(m0 + tid) * static_cast<size_t>(c.nkb) +
                                          static_cast<size_t>(kb)] *
                                       cf)
                                    : 0.0f;
                }
                if constexpr (!kRowF32) {
                    if (tid < 64u) {
                        const uint32_t r = n0 + tid;
                        s_ws[tid] = (r < c.N) ? eval_fold_scale<SC>(c, r, kb) : 0.0f;
                    }
                }
                if (rt_ok) {
                    const auto raw = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(raw, cw);
                    build_trellis_mids<B>(cw, mw);
                    uint32_t* b_col = s_B + static_cast<size_t>(vlane) * dp4a_dense::kBStride +
                                      static_cast<size_t>(rt_loc) * 16u;
                    dispatch_mad24(a24, [&](auto mad24_tag) {
                        constexpr bool kM24 = decltype(mad24_tag)::value;
                        if constexpr (SG == 32) {
#pragma clang loop unroll(disable)
                            for (int q = 0; q < 16; ++q) {
                                uint32_t v[4];
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const uint32_t h =
                                        mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                                    v[e4] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                                }
                                b_col[15 - q] = pack4_i8(v[0], v[1], v[2], v[3]);
                            }
                        } else {
#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                uint32_t v[4];
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const uint32_t h =
                                        mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                                    v[e4] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                                }
                                b_col[15 - q] = pack4_i8(v[0], v[1], v[2], v[3]);
                            }
                        }
                    });
                }
                sycl::group_barrier(it.get_group());

                if (active_m) {
                    dp4a_dense::dp4a_tile_mma<kRowF32, kRm>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
                }
                sycl::group_barrier(it.get_group());
            }

            if (active_m) {
                float rsc[4];
#pragma unroll
                for (int rn = 0; rn < 4; ++rn) {
                    const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                    rsc[rn] = (kRowF32 && r < c.N) ? eval_row_scale<SC>(c, r) : 1.0f;
                }
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
                    const uint32_t m = tm * static_cast<uint32_t>(kRm) + static_cast<uint32_t>(rm);
                    if (m < m_cnt) {
#pragma unroll
                        for (int rn = 0; rn < 4; ++rn) {
                            const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                            if (r < c.N) {
                                dp4a_dense::store_dense<OUT16>(y_f32, y_16, ldy, m0 + m, r, acc_f[rm][rn] * rsc[rn],
                                                               flag);
                            }
                        }
                    }
                }
            }
        }
    }
};

template<bool G256, int SG, bool OUT16>
struct IqrDp4aGemmI8Kernel {
    static constexpr int kWg = dp4a_dense::kWg;
    static constexpr uint32_t kBm = dp4a_dense::kBm<SG>;
    static constexpr int kRm = dp4a_dense::kRm<SG>;
    static constexpr size_t kLocal = dp4a_dense::kLocal;
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_16;
    int64_t ldy;
    uint32_t M;
    bool flag;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            uint32_t tm_blk = 0u, tn_blk = 0u;
            dp4a_dense::swizzle_tile<kBm>(static_cast<uint32_t>(it.get_group(0)), M, c.N, tm_blk, tn_blk);
            const uint32_t m0 = tm_blk * kBm;
            const uint32_t n0 = tn_blk * 64u;
            if (m0 >= M || n0 >= c.N) return;
            const uint32_t m_cnt = (M - m0 < kBm) ? (M - m0) : kBm;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* s_A = dp4a_dense::local_as<uint32_t>(base_p + dp4a_dense::kOffA).get();
            uint32_t* s_B = dp4a_dense::local_as<uint32_t>(base_p + dp4a_dense::kOffB).get();
            float* s_as = dp4a_dense::local_as<float>(base_p + dp4a_dense::kOffAs).get();
            float* s_ws = dp4a_dense::local_as<float>(base_p + dp4a_dense::kOffWs).get();

            const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));
            const uint32_t r_sub = tid >> 5;
            const uint32_t c_k4 = tid & 31u;
            const uint32_t tm = tid >> 4;
            const uint32_t tn = tid & 15u;
            const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);
            const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
            const uint32_t ngrp = G256 ? (c.nkb >> 1) : c.nkb;

            float acc_f[kRm][4];
#pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
            }

            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                dp4a_dense::load_tile_a<kBm>(xq, c.K, m0, m_cnt, kb, tid, s_A);
                const uint32_t g = G256 ? (kb >> 1) : kb;
                if (tid < kBm) {
                    s_as[tid] = (tid < m_cnt) ? xs[static_cast<size_t>(m0 + tid) * static_cast<size_t>(ngrp) +
                                                   static_cast<size_t>(g)]
                                              : 0.0f;
                }
                if (tid < 64u) {
                    const uint32_t r = n0 + tid;
                    if (r < c.N) {
                        if constexpr (!G256) {
                            s_ws[tid] = dev_f32_from_bf16(
                                static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) +
                                                                      static_cast<size_t>(g)]);
                        } else {
                            s_ws[tid] = static_cast<float>(
                                static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) +
                                                                     static_cast<size_t>(g)]);
                        }
                    } else {
                        s_ws[tid] = 0.0f;
                    }
                }
                const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(c_k4) * 4u;
                if constexpr (SG == 32) {
#pragma clang loop unroll(disable)
                    for (uint32_t rr = 0u; rr < 64u; rr += 4u) {
                        const uint32_t n_loc = rr + r_sub;
                        const uint32_t r = n0 + n_loc;
                        uint32_t wv = 0u;
                        if (r < c.N) {
                            wv = *reinterpret_cast<const uint32_t*>(
                                w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_off);
                        }
                        s_B[static_cast<size_t>(c_k4) * dp4a_dense::kBStride + static_cast<size_t>(n_loc)] = wv;
                    }
                } else {
#pragma unroll
                    for (uint32_t rr = 0u; rr < 64u; rr += 4u) {
                        const uint32_t n_loc = rr + r_sub;
                        const uint32_t r = n0 + n_loc;
                        uint32_t wv = 0u;
                        if (r < c.N) {
                            wv = *reinterpret_cast<const uint32_t*>(
                                w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_off);
                        }
                        s_B[static_cast<size_t>(c_k4) * dp4a_dense::kBStride + static_cast<size_t>(n_loc)] = wv;
                    }
                }
                sycl::group_barrier(it.get_group());

                if (active_m) {
                    dp4a_dense::dp4a_tile_mma<false, kRm>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
                }
                sycl::group_barrier(it.get_group());
            }

            if (active_m) {
                float rsc[4];
#pragma unroll
                for (int rn = 0; rn < 4; ++rn) {
                    const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                    if constexpr (G256) {
                        rsc[rn] = (r < c.N) ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]) : 0.0f;
                    } else {
                        rsc[rn] = 1.0f;
                    }
                }
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
                    const uint32_t m = tm * static_cast<uint32_t>(kRm) + static_cast<uint32_t>(rm);
                    if (m < m_cnt) {
#pragma unroll
                        for (int rn = 0; rn < 4; ++rn) {
                            const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                            if (r < c.N) {
                                dp4a_dense::store_dense<OUT16>(y_f32, y_16, ldy, m0 + m, r, acc_f[rm][rn] * rsc[rn],
                                                               flag);
                            }
                        }
                    }
                }
            }
        }
    }
};

template<int B, int KIND_V, int SC, int SG, bool OUT16>
struct IqrDp4aGemmLutKernel {
    static constexpr int kWg = dp4a_dense::kWg;
    static constexpr uint32_t kBm = dp4a_dense::kBm<SG>;
    static constexpr int kRm = dp4a_dense::kRm<SG>;
    static constexpr bool IS_TR = (KIND_V == static_cast<int>(Kind::TrellisLut));
    static constexpr bool IS_ZERO = (KIND_V == static_cast<int>(Kind::Zero));
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    float* y_f32;
    uint16_t* y_16;
    int64_t ldy;
    uint32_t M;
    bool flag;
    bool slm_lut;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            uint32_t tm_blk = 0u, tn_blk = 0u;
            dp4a_dense::swizzle_tile<kBm>(static_cast<uint32_t>(it.get_group(0)), M, c.N, tm_blk, tn_blk);
            const uint32_t m0 = tm_blk * kBm;
            const uint32_t n0 = tn_blk * 64u;
            if (m0 >= M || n0 >= c.N) return;
            const uint32_t m_cnt = (M - m0 < kBm) ? (M - m0) : kBm;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            uint32_t* s_A = dp4a_dense::local_as<uint32_t>(base_p + dp4a_dense::kOffA).get();
            uint32_t* s_B = dp4a_dense::local_as<uint32_t>(base_p + dp4a_dense::kOffB).get();
            float* s_as = dp4a_dense::local_as<float>(base_p + dp4a_dense::kOffAs).get();
            float* s_ws = dp4a_dense::local_as<float>(base_p + dp4a_dense::kOffWs).get();
            int8_t* s_lut = dp4a_dense::local_as<int8_t>(base_p + dp4a_dense::kLocal).get();

            const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));
            const int8_t* lut_ptr = nullptr;
            if constexpr (!IS_ZERO) {
                if (slm_lut) {
                    const uint32_t ntab = IS_TR ? (1u << c.state_bits) : 256u;
                    for (uint32_t i = tid; i < ntab; i += static_cast<uint32_t>(kWg)) s_lut[i] = c.lut[i];
                    sycl::group_barrier(it.get_group());
                    lut_ptr = s_lut;
                } else {
                    lut_ptr = c.lut;
                }
            }

            const uint32_t rt_loc = tid >> 5;
            const uint32_t vlane = tid & 31u;
            const uint32_t rt = tn_blk * 4u + rt_loc;
            const bool rt_ok = (rt * 16u < c.N);
            const uint32_t tm = tid >> 4;
            const uint32_t tn = tid & 15u;
            const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);

            float acc_f[kRm][4];
#pragma unroll
            for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
            }

            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                dp4a_dense::load_tile_a<kBm>(xq, c.K, m0, m_cnt, kb, tid, s_A);
                if (tid < kBm) {
                    s_as[tid] = (tid < m_cnt) ? xs[static_cast<size_t>(m0 + tid) * static_cast<size_t>(c.nkb) +
                                                   static_cast<size_t>(kb)]
                                              : 0.0f;
                }
                if (tid < 64u) {
                    const uint32_t r = n0 + tid;
                    s_ws[tid] = (r < c.N) ? eval_fold_scale<SC>(c, r, kb) : 0.0f;
                }
                if (rt_ok) {
                    const auto raw = fetch_unit<B, IS_TR>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                    uint32_t wt[16];
                    if constexpr (IS_TR) decode_trellis_unit_i8<B, false>(raw, c, lut_ptr, wt);
                    else decode_scalar_unit_i8<B, IS_ZERO>(raw, c, lut_ptr, rt, kb, wt);
                    uint32_t* b_col = s_B + static_cast<size_t>(vlane) * dp4a_dense::kBStride +
                                      static_cast<size_t>(rt_loc) * 16u;
#pragma unroll
                    for (int q = 0; q < 16; ++q) b_col[q] = wt[q];
                }
                sycl::group_barrier(it.get_group());

                if (active_m) {
                    dp4a_dense::dp4a_tile_mma<false, kRm>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
                }
                sycl::group_barrier(it.get_group());
            }

            if (active_m) {
                float rsc[4];
#pragma unroll
                for (int rn = 0; rn < 4; ++rn) {
                    const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                    rsc[rn] = (r < c.N) ? eval_row_scale<SC>(c, r) : 1.0f;
                }
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
                    const uint32_t m = tm * static_cast<uint32_t>(kRm) + static_cast<uint32_t>(rm);
                    if (m < m_cnt) {
#pragma unroll
                        for (int rn = 0; rn < 4; ++rn) {
                            const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                            if (r < c.N) {
                                dp4a_dense::store_dense<OUT16>(y_f32, y_16, ldy, m0 + m, r, acc_f[rm][rn] * rsc[rn],
                                                               flag);
                            }
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// 6. Single-launch multi-class vhead DP4a kernel (M = 1 hot path + fallback)
// ============================================================================

struct VheadClassArg {
    DevCtx c{};
    const int32_t* ids = nullptr;
    uint32_t bits = 3;
    uint32_t blk0 = 0;
};

struct VheadArg {
    VheadClassArg cls[kMaxVheadClasses]{};
    uint32_t n_classes = 0;
    int32_t vocab_offset = 0;
    uint32_t n_vocab = 0;
    uint32_t K = 0;
    uint32_t nkb = 0;
};

template<int B, int KW, int SG>
inline void vhead_dp4a_class(const sycl::nd_item<1>& it, const VheadArg& h, const VheadClassArg& cl, uint32_t rt,
                             const int8_t* xh, const int8_t* xl, const float* xs, int M, float* logits,
                             int64_t ld_logits, float* s_red) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const auto sg = it.get_sub_group();
    const int tid = static_cast<int>(it.get_local_id(0));
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int wave = static_cast<int>(sg.get_group_linear_id());
    const uint32_t row0 = rt * 16u;
    const uint32_t st_mask = (1u << cl.c.state_bits) - 1u;
    const uint32_t a24 = cl.c.mad_a24;
    const uint32_t mb = cl.c.mad_b;

    for (int m = 0; m < M; ++m) {
        float acc[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) acc[q] = 0.0f;

        if constexpr (SG == 16) {
            // Single-vlane column-at-a-time decode on Intel Xe2 (SG=16) eliminates cur[2]+nxt[2]+cw[4]+mw[4] 128-GRF spills.
            for (uint32_t kb = static_cast<uint32_t>(wave); kb < cl.c.nkb; kb += static_cast<uint32_t>(KW)) {
                const float cf = eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(cl.c, row0, kb);
                const float as = xs[static_cast<size_t>(m) * static_cast<size_t>(h.nkb) + static_cast<size_t>(kb)];
                const float s_comb = cf * as;
                dispatch_mad24(a24, [&](auto mad24_tag) {
                    constexpr bool kM24 = decltype(mad24_tag)::value;
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        const RawUnit<B, true> cur_vl =
                            fetch_unit<B, true>(cl.c.w_u32, cl.c.nkb, cl.c.run_tiles, rt, kb, vlane, true);
                        const size_t xoff = static_cast<size_t>(m) * static_cast<size_t>(h.K) +
                                            static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xhv = *reinterpret_cast<const uint32_t*>(xh + xoff);
                        const uint32_t xlv = *reinterpret_cast<const uint32_t*>(xl + xoff);
                        const int xsum = (xe::dp4a(static_cast<int>(xhv), 0x7E7E7E7E, 0) << 7) +
                                         xe::dp4a(static_cast<int>(xlv), 0x7E7E7E7E, 0);
                        int d_acc[16];
#pragma unroll
                        for (int r = 0; r < 16; ++r) d_acc[r] = -xsum;
                        auto run_col = [&](auto e_tag) {
                            constexpr int E = decltype(e_tag)::value;
                            uint32_t cw_e[RawUnit<B, true>::NW];
                            uint32_t mw_e[RawUnit<B, true>::NW];
                            build_trellis_col_and_mids_1<B, E>(cur_vl, cw_e, mw_e);
                            const int xh_r = static_cast<int>(splat_byte(xhv, static_cast<uint32_t>(E)));
                            const int xl_r = static_cast<int>(splat_byte(xlv, static_cast<uint32_t>(E)));
#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                const int r_loc = 15 - q;
                                const uint32_t hv =
                                    mad_hash_t<kM24>(trellis_state_fast_1<B>(cw_e, mw_e, q, st_mask), a24, mb);
                                const int dhi_e = xe::dp4a(static_cast<int>(hv), xh_r, 0);
                                d_acc[r_loc] = xe::dp4a(static_cast<int>(hv), xl_r, d_acc[r_loc] + (dhi_e << 7));
                            }
                        };
                        run_col(std::integral_constant<int, 0>{});
                        run_col(std::integral_constant<int, 1>{});
                        run_col(std::integral_constant<int, 2>{});
                        run_col(std::integral_constant<int, 3>{});
#pragma unroll
                        for (int r_loc = 0; r_loc < 16; ++r_loc) {
                            acc[r_loc] = sycl::fma(static_cast<float>(d_acc[r_loc]), s_comb, acc[r_loc]);
                        }
                    }
                });
            }
        } else {
            RawUnit<B, true> cur[kVlanesPerLane];
            RawUnit<B, true> nxt[kVlanesPerLane];
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                cur[vl] = fetch_unit<B, true>(cl.c.w_u32, cl.c.nkb, cl.c.run_tiles, rt, static_cast<uint32_t>(wave),
                                              vlane, static_cast<uint32_t>(wave) < cl.c.nkb);
            }

            for (uint32_t kb = static_cast<uint32_t>(wave); kb < cl.c.nkb; kb += static_cast<uint32_t>(KW)) {
                if (kb + static_cast<uint32_t>(KW) < cl.c.nkb) {
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        nxt[vl] = fetch_unit<B, true>(cl.c.w_u32, cl.c.nkb, cl.c.run_tiles, rt,
                                                      kb + static_cast<uint32_t>(KW), vlane, true);
                    }
                }
                const float cf = eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(cl.c, row0, kb);
                const float as = xs[static_cast<size_t>(m) * static_cast<size_t>(h.nkb) + static_cast<size_t>(kb)];
                const float s_comb = cf * as;

#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(cur[vl], cw);
                    build_trellis_mids<B>(cw, mw);

                    const size_t xoff = static_cast<size_t>(m) * static_cast<size_t>(h.K) +
                                        static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                    const uint32_t xhv = *reinterpret_cast<const uint32_t*>(xh + xoff);
                    const uint32_t xlv = *reinterpret_cast<const uint32_t*>(xl + xoff);
                    const int xh_sum = xe::dp4a(static_cast<int>(xhv), 0x7E7E7E7E, 0);
                    const int xl_sum = xe::dp4a(static_cast<int>(xlv), 0x7E7E7E7E, 0);
                    uint32_t xh_rep[4], xl_rep[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        xh_rep[e] = splat_byte(xhv, static_cast<uint32_t>(e));
                        xl_rep[e] = splat_byte(xlv, static_cast<uint32_t>(e));
                    }

                    dispatch_mad24(a24, [&](auto mad24_tag) {
                        constexpr bool kM24 = decltype(mad24_tag)::value;
#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            const int r_loc = 15 - q;
                            int dhi = -xh_sum;
                            int dlo = -xl_sum;
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const uint32_t hv =
                                    mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                                dhi = xe::dp4a(static_cast<int>(hv), static_cast<int>(xh_rep[e]), dhi);
                                dlo = xe::dp4a(static_cast<int>(hv), static_cast<int>(xl_rep[e]), dlo);
                            }
                            const int d = (dhi << 7) + dlo;
                            acc[r_loc] = sycl::fma(static_cast<float>(d), s_comb, acc[r_loc]);
                        }
                    });
                    cur[vl] = nxt[vl];
                }
            }
        }

        const float rv = reduce16_rows<SG>(sg, lane, acc);
        if constexpr (SG == 32) {
            if ((lane & 1) == 0) s_red[wave * 16 + (lane >> 1)] = rv;
        } else {
            s_red[wave * 16 + lane] = rv;
        }
        sycl::group_barrier(it.get_group());

        if (tid < 16) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < KW; ++w) sum += s_red[w * 16 + tid];
            const uint32_t r = row0 + static_cast<uint32_t>(tid);
            const float val = sum * static_cast<const float*>(cl.c.scale)[r];
            const int32_t vid = cl.ids[r] - h.vocab_offset;
            if (vid >= 0 && static_cast<uint32_t>(vid) < h.n_vocab) {
                logits[static_cast<size_t>(m) * static_cast<size_t>(ld_logits) + static_cast<size_t>(vid)] = val;
            }
        }
        if (M > 1) sycl::group_barrier(it.get_group());
    }
}

template<int KW, int SG>
struct VheadDp4aKernel {
    static constexpr int kWg = KW * SG;
    VheadArg h;
    const int8_t* xh;
    const int8_t* xl;
    const float* xs;
    int M;
    float* logits;
    int64_t ld_logits;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t gx = static_cast<uint32_t>(it.get_group(0));
            VheadClassArg cl = h.cls[0];
#pragma unroll
            for (uint32_t i = 1; i < static_cast<uint32_t>(kMaxVheadClasses); ++i) {
                if (i < h.n_classes && gx >= h.cls[i].blk0) cl = h.cls[i];
            }
            const uint32_t rt = gx - cl.blk0;
            float* red = &s_red[0];
            switch (cl.bits) {
                case 2u: vhead_dp4a_class<2, KW, SG>(it, h, cl, rt, xh, xl, xs, M, logits, ld_logits, red); break;
                case 3u: vhead_dp4a_class<3, KW, SG>(it, h, cl, rt, xh, xl, xs, M, logits, ld_logits, red); break;
                case 4u: vhead_dp4a_class<4, KW, SG>(it, h, cl, rt, xh, xl, xs, M, logits, ld_logits, red); break;
                case 5u: vhead_dp4a_class<5, KW, SG>(it, h, cl, rt, xh, xl, xs, M, logits, ld_logits, red); break;
                case 6u: vhead_dp4a_class<6, KW, SG>(it, h, cl, rt, xh, xl, xs, M, logits, ld_logits, red); break;
                case 7u: vhead_dp4a_class<7, KW, SG>(it, h, cl, rt, xh, xl, xs, M, logits, ld_logits, red); break;
                default: break;
            }
        }
    }
};

// ============================================================================
// 7. Unrotated i8 lm_head and Embedding lookup kernels
// ============================================================================

[[maybe_unused]] inline uint64_t dev_load_w64_stream(const int8_t* p, bool aligned8) noexcept {
    if (aligned8) return xe::load_weight<true>(reinterpret_cast<const uint64_t*>(p));
    const uint32_t lo = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(p));
    const uint32_t hi = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(p + 4));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

[[maybe_unused]] inline sycl::float4 dev_load_f4(const float* p, bool aligned16) noexcept {
    if (aligned16) return *reinterpret_cast<const sycl::float4*>(p);
    return sycl::float4(p[0], p[1], p[2], p[3]);
}

[[maybe_unused]] inline float dev_i8x4_fma(float fw0, float fw1, float fw2, float fw3, sycl::float4 xv,
                                           float acc) noexcept {
    return sycl::fma(xv.x(), fw0, sycl::fma(xv.y(), fw1, sycl::fma(xv.z(), fw2, sycl::fma(xv.w(), fw3, acc))));
}

// Unrotated i8 lm_head kernel. Uses native SG=16 (Intel) or SG=32 (NVIDIA/AMD), 64-bit streaming weight loads
// (256 B/SG on SG32 covering two Group128 or one Group256 block; 128 B/SG on SG16), and exact FP32xI8 FMA.
// For MT>=2, each subgroup tiles kNr consecutive vocabulary rows in registers (4 rows for MT<=4, 2 rows for MT=8),
// cutting L0/L1 activation vector loads by 4x/2x without SLM barriers that would drain in-flight weight streams.
template<int SC, int MT, int SG>
struct LogitsI8Kernel {
    static_assert(SG == 16 || SG == 32, "logits_i8 sub-group width");
    static constexpr int kNr = (MT == 1) ? 1 : ((MT <= 4) ? 4 : 2);
    static constexpr int kWg = (MT == 1) ? 256 : 128;
    static constexpr int kSgPerWg = kWg / SG;
    static constexpr int kRowsPerWg = kSgPerWg * kNr;
    DevCtx c;
    const float* x;
    int64_t ldx;
    int m0;
    int m_cnt;
    float* logits;
    int64_t ld_logits;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const uint32_t r_base = (static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kSgPerWg) +
                                 static_cast<uint32_t>(sgid)) *
                                static_cast<uint32_t>(kNr);
        if (r_base >= c.N) return;
        const bool full_rows = (r_base + static_cast<uint32_t>(kNr)) <= c.N;
        const auto* w8_base =
            reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r_base) * static_cast<size_t>(c.K);
        constexpr bool kG256 = (SC == static_cast<int>(ScaleKind::U8Group256RowBf16));
        constexpr uint32_t kGrp = kG256 ? 256u : 128u;
        const uint32_t ngrp = c.K / kGrp;
        float r_s2[kNr];
#pragma unroll
        for (int nr = 0; nr < kNr; ++nr) {
            const uint32_t r = r_base + static_cast<uint32_t>(nr);
            r_s2[nr] = (kG256 && (kNr == 1 || full_rows || r < c.N))
                           ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r])
                           : 1.0f;
        }
        const bool w_a8 = (reinterpret_cast<uintptr_t>(c.w_u32) & 7u) == 0;
        const bool x_a16 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

        float acc[kNr][MT];
#pragma unroll
        for (int nr = 0; nr < kNr; ++nr) {
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[nr][m] = 0.0f;
        }

        uint32_t k0 = 0;
        for (; k0 + 256u <= c.K; k0 += 256u) {
            if constexpr (SG == 32) {
                const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 8u;
                sycl::float4 xa[MT];
                sycl::float4 xb[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                        xa[m] = dev_load_f4(xm, x_a16);
                        xb[m] = dev_load_f4(xm + 4u, x_a16);
                    } else {
                        xa[m] = sycl::float4(0.0f);
                        xb[m] = sycl::float4(0.0f);
                    }
                }
#pragma unroll
                for (int nr = 0; nr < kNr; ++nr) {
                    const uint32_t r = r_base + static_cast<uint32_t>(nr);
                    if (kNr == 1 || full_rows || r < c.N) {
                        const uint64_t w64 =
                            dev_load_w64_stream(w8_base + static_cast<size_t>(nr) * static_cast<size_t>(c.K) + k_off,
                                                w_a8);
                        const uint32_t w0 = static_cast<uint32_t>(w64);
                        const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                        float ws = 1.0f;
                        if constexpr (!kG256) {
                            const uint32_t g = (k0 >> 7) + (static_cast<uint32_t>(lane) >> 4);
                            ws = dev_f32_from_bf16(static_cast<const uint16_t*>(
                                c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                        } else {
                            const uint32_t g = k0 >> 8;
                            ws = static_cast<float>(static_cast<const uint8_t*>(
                                     c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]) *
                                 r_s2[nr];
                        }
                        const float fa0 = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
                        const float fa1 = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
                        const float fa2 = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
                        const float fa3 = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
                        const float fb0 = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
                        const float fb1 = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
                        const float fb2 = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
                        const float fb3 = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (MT == 1 || m < m_cnt) {
                                float sub = dev_i8x4_fma(fa0, fa1, fa2, fa3, xa[m], 0.0f);
                                sub = dev_i8x4_fma(fb0, fb1, fb2, fb3, xb[m], sub);
                                acc[nr][m] = sycl::fma(sub, ws, acc[nr][m]);
                            }
                        }
                    }
                }
            } else {
                // Load weights/scales once per 128-element chunk and stream one token's activations at a time so
                // MT=4..8 stay within 128 GRFs on Intel SG=16 hardware without spilling.
                float ws_g256[kNr];
                if constexpr (kG256) {
                    const uint32_t g = k0 >> 8;
#pragma unroll
                    for (int nr = 0; nr < kNr; ++nr) {
                        const uint32_t r = r_base + static_cast<uint32_t>(nr);
                        ws_g256[nr] = (kNr == 1 || full_rows || r < c.N)
                                          ? static_cast<float>(static_cast<const uint8_t*>(
                                                c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]) *
                                                r_s2[nr]
                                          : 0.0f;
                    }
                }
#pragma unroll
                for (uint32_t ch = 0; ch < 2u; ++ch) {
                    const uint32_t k_off = k0 + ch * 128u + static_cast<uint32_t>(lane) * 8u;
                    uint64_t w64[kNr];
                    float ws[kNr];
#pragma unroll
                    for (int nr = 0; nr < kNr; ++nr) {
                        const uint32_t r = r_base + static_cast<uint32_t>(nr);
                        if (kNr == 1 || full_rows || r < c.N) {
                            w64[nr] = dev_load_w64_stream(
                                w8_base + static_cast<size_t>(nr) * static_cast<size_t>(c.K) + k_off, w_a8);
                            if constexpr (!kG256) {
                                const uint32_t g = (k0 >> 7) + ch;
                                ws[nr] = dev_f32_from_bf16(static_cast<const uint16_t*>(
                                    c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                            } else {
                                ws[nr] = ws_g256[nr];
                            }
                        } else {
                            w64[nr] = 0u;
                            ws[nr] = 0.0f;
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) {
                            const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                            const sycl::float4 xa = dev_load_f4(xm, x_a16);
                            const sycl::float4 xb = dev_load_f4(xm + 4u, x_a16);
#pragma unroll
                            for (int nr = 0; nr < kNr; ++nr) {
                                const uint32_t r = r_base + static_cast<uint32_t>(nr);
                                if (kNr == 1 || full_rows || r < c.N) {
                                    const uint32_t w0 = static_cast<uint32_t>(w64[nr]);
                                    const uint32_t w1 = static_cast<uint32_t>(w64[nr] >> 32);
                                    float sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
                                                             static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
                                                             static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
                                                             static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)),
                                                             xa, 0.0f);
                                    sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
                                                       static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
                                                       static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
                                                       static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)),
                                                       xb, sub);
                                    acc[nr][m] = sycl::fma(sub, ws[nr], acc[nr][m]);
                                }
                            }
                        }
                    }
                }
            }
        }

        if constexpr (!kG256) {
            if (k0 < c.K) {
                const uint32_t g = k0 >> 7;
                if constexpr (SG == 32) {
                    const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 4u;
                    sycl::float4 xa[MT];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) {
                            const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                            xa[m] = dev_load_f4(xm, x_a16);
                        } else {
                            xa[m] = sycl::float4(0.0f);
                        }
                    }
#pragma unroll
                    for (int nr = 0; nr < kNr; ++nr) {
                        const uint32_t r = r_base + static_cast<uint32_t>(nr);
                        if (kNr == 1 || full_rows || r < c.N) {
                            const float ws = dev_f32_from_bf16(static_cast<const uint16_t*>(
                                c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                            const uint32_t w4 = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(
                                w8_base + static_cast<size_t>(nr) * static_cast<size_t>(c.K) + k_off));
                            const float fw0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu));
                            const float fw1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
                            const float fw2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
                            const float fw3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu));
#pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                if (MT == 1 || m < m_cnt) {
                                    const float sub = dev_i8x4_fma(fw0, fw1, fw2, fw3, xa[m], 0.0f);
                                    acc[nr][m] = sycl::fma(sub, ws, acc[nr][m]);
                                }
                            }
                        }
                    }
                } else {
                    const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 8u;
                    uint64_t w64[kNr];
                    float ws[kNr];
#pragma unroll
                    for (int nr = 0; nr < kNr; ++nr) {
                        const uint32_t r = r_base + static_cast<uint32_t>(nr);
                        if (kNr == 1 || full_rows || r < c.N) {
                            ws[nr] = dev_f32_from_bf16(static_cast<const uint16_t*>(
                                c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                            w64[nr] = dev_load_w64_stream(
                                w8_base + static_cast<size_t>(nr) * static_cast<size_t>(c.K) + k_off, w_a8);
                        } else {
                            ws[nr] = 0.0f;
                            w64[nr] = 0u;
                        }
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) {
                            const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                            const sycl::float4 xa = dev_load_f4(xm, x_a16);
                            const sycl::float4 xb = dev_load_f4(xm + 4u, x_a16);
#pragma unroll
                            for (int nr = 0; nr < kNr; ++nr) {
                                const uint32_t r = r_base + static_cast<uint32_t>(nr);
                                if (kNr == 1 || full_rows || r < c.N) {
                                    const uint32_t w0 = static_cast<uint32_t>(w64[nr]);
                                    const uint32_t w1 = static_cast<uint32_t>(w64[nr] >> 32);
                                    float sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
                                                             static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
                                                             static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
                                                             static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)),
                                                             xa, 0.0f);
                                    sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
                                                       static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
                                                       static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
                                                       static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)),
                                                       xb, sub);
                                    acc[nr][m] = sycl::fma(sub, ws[nr], acc[nr][m]);
                                }
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int nr = 0; nr < kNr; ++nr) {
            const uint32_t r = r_base + static_cast<uint32_t>(nr);
            if (kNr == 1 || full_rows || r < c.N) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        const float sum = sycl::reduce_over_group(sg, acc[nr][m], sycl::plus<float>());
                        if (lane == 0) {
                            logits[static_cast<size_t>(m0 + m) * static_cast<size_t>(ld_logits) +
                                   static_cast<size_t>(r)] = sum;
                        }
                    }
                }
            }
        }
        }
    }
};

template<int SC, int SG>
struct LogitsI8IndexedKernel {
    static_assert(SG == 16 || SG == 32, "logits_i8_indexed sub-group width");
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    DevCtx c;
    const float* x;
    const int32_t* cand;
    const int32_t* vocab_map;
    uint32_t n_cand;
    float* out;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const uint32_t ci = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kRowsPerWg) +
                            static_cast<uint32_t>(sgid);
        if (ci >= n_cand) return;
        const int32_t raw_idx = cand[ci];
        const int32_t mapped = (vocab_map != nullptr && raw_idx >= 0) ? vocab_map[raw_idx] : raw_idx;
        if (mapped < 0 || static_cast<uint32_t>(mapped) >= c.N) {
            if (lane == 0) out[ci] = -1e30f;
            return;
        }
        const uint32_t r = static_cast<uint32_t>(mapped);
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r) * static_cast<size_t>(c.K);
        constexpr bool kG256 = (SC == static_cast<int>(ScaleKind::U8Group256RowBf16));
        constexpr uint32_t kGrp = kG256 ? 256u : 128u;
        const uint32_t ngrp = c.K / kGrp;
        const float r_s2 = kG256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]) : 1.0f;
        const bool w_a8 = (reinterpret_cast<uintptr_t>(c.w_u32) & 7u) == 0;
        const bool x_a16 = (reinterpret_cast<uintptr_t>(x) & 15u) == 0;

        float acc = 0.0f;
        uint32_t k0 = 0;
        for (; k0 + 256u <= c.K; k0 += 256u) {
            if constexpr (SG == 32) {
                const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 8u;
                const uint64_t w64 = dev_load_w64_stream(w8 + k_off, w_a8);
                const uint32_t w0 = static_cast<uint32_t>(w64);
                const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                float sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
                                         static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
                                         static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
                                         static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)),
                                         dev_load_f4(x + k_off, x_a16), 0.0f);
                sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
                                   static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
                                   static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
                                   static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)),
                                   dev_load_f4(x + k_off + 4u, x_a16), sub);
                float ws = 1.0f;
                if constexpr (!kG256) {
                    const uint32_t g = (k0 >> 7) + (static_cast<uint32_t>(lane) >> 4);
                    ws = dev_f32_from_bf16(
                        static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                } else {
                    const uint32_t g = k0 >> 8;
                    ws = static_cast<float>(
                             static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) +
                                                                  g]) *
                         r_s2;
                }
                acc = sycl::fma(sub, ws, acc);
            } else {
                float sub_g256 = 0.0f;
#pragma unroll
                for (uint32_t ch = 0; ch < 2u; ++ch) {
                    const uint32_t k_off = k0 + ch * 128u + static_cast<uint32_t>(lane) * 8u;
                    const uint64_t w64 = dev_load_w64_stream(w8 + k_off, w_a8);
                    const uint32_t w0 = static_cast<uint32_t>(w64);
                    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                    float sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
                                             static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
                                             static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
                                             static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)),
                                             dev_load_f4(x + k_off, x_a16), 0.0f);
                    sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
                                       static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
                                       static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
                                       static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)),
                                       dev_load_f4(x + k_off + 4u, x_a16), sub);
                    if constexpr (!kG256) {
                        const uint32_t g = (k0 >> 7) + ch;
                        const float ws = dev_f32_from_bf16(
                            static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) +
                                                                  g]);
                        acc = sycl::fma(sub, ws, acc);
                    } else {
                        sub_g256 += sub;
                    }
                }
                if constexpr (kG256) {
                    const uint32_t g = k0 >> 8;
                    const float ws =
                        static_cast<float>(
                            static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) +
                                                                 g]) *
                        r_s2;
                    acc = sycl::fma(sub_g256, ws, acc);
                }
            }
        }
        if constexpr (!kG256) {
            if (k0 < c.K) {
                const uint32_t g = k0 >> 7;
                const float ws = dev_f32_from_bf16(
                    static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                if constexpr (SG == 32) {
                    const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 4u;
                    const uint32_t w4 = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(w8 + k_off));
                    const float sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)),
                                                   static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)),
                                                   static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)),
                                                   static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)),
                                                   dev_load_f4(x + k_off, x_a16), 0.0f);
                    acc = sycl::fma(sub, ws, acc);
                } else {
                    const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 8u;
                    const uint64_t w64 = dev_load_w64_stream(w8 + k_off, w_a8);
                    const uint32_t w0 = static_cast<uint32_t>(w64);
                    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                    float sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
                                             static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
                                             static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
                                             static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)),
                                             dev_load_f4(x + k_off, x_a16), 0.0f);
                    sub = dev_i8x4_fma(static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
                                       static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
                                       static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
                                       static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)),
                                       dev_load_f4(x + k_off + 4u, x_a16), sub);
                    acc = sycl::fma(sub, ws, acc);
                }
            }
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) out[ci] = sum;
        }
    }
};

template<int SC, int MT, int SG>
struct LogitsI8IndexedMultiKernel {
    static_assert(SG == 16 || SG == 32, "logits_i8_indexed_multi sub-group width");
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    DevCtx c;
    const float* x;
    int64_t ldx;
    int m0;
    int m_cnt;
    const int32_t* ids;
    uint32_t n_ids;
    float* out;
    int64_t ldy;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const uint32_t ci = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kRowsPerWg) +
                            static_cast<uint32_t>(sgid);
        if (ci >= n_ids) return;
        const int32_t mapped = ids[ci];
        if (mapped < 0 || static_cast<uint32_t>(mapped) >= c.N) {
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) out[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + ci] = -1e30f;
                }
            }
            return;
        }
        const uint32_t r = static_cast<uint32_t>(mapped);
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r) * static_cast<size_t>(c.K);
        constexpr bool kG256 = (SC == static_cast<int>(ScaleKind::U8Group256RowBf16));
        constexpr uint32_t kGrp = kG256 ? 256u : 128u;
        const uint32_t ngrp = c.K / kGrp;
        const float r_s2 = kG256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]) : 1.0f;
        const bool w_a8 = (reinterpret_cast<uintptr_t>(c.w_u32) & 7u) == 0;
        const bool x_a16 = ((ldx & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15u) == 0);

        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        uint32_t k0 = 0;
        for (; k0 + 256u <= c.K; k0 += 256u) {
            if constexpr (SG == 32) {
                const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 8u;
                const uint64_t w64 = dev_load_w64_stream(w8 + k_off, w_a8);
                const uint32_t w0 = static_cast<uint32_t>(w64);
                const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                const float fa0 = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
                const float fa1 = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
                const float fa2 = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
                const float fa3 = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
                const float fb0 = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
                const float fb1 = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
                const float fb2 = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
                const float fb3 = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
                float ws = 1.0f;
                if constexpr (!kG256) {
                    const uint32_t g = (k0 >> 7) + (static_cast<uint32_t>(lane) >> 4);
                    ws = dev_f32_from_bf16(
                        static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                } else {
                    const uint32_t g = k0 >> 8;
                    ws = static_cast<float>(
                             static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]) *
                         r_s2;
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                        float sub = dev_i8x4_fma(fa0, fa1, fa2, fa3, dev_load_f4(xm, x_a16), 0.0f);
                        sub = dev_i8x4_fma(fb0, fb1, fb2, fb3, dev_load_f4(xm + 4u, x_a16), sub);
                        acc[m] = sycl::fma(sub, ws, acc[m]);
                    }
                }
            } else {
                float sub_g256[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) sub_g256[m] = 0.0f;
#pragma unroll
                for (uint32_t ch = 0; ch < 2u; ++ch) {
                    const uint32_t k_off = k0 + ch * 128u + static_cast<uint32_t>(lane) * 8u;
                    const uint64_t w64 = dev_load_w64_stream(w8 + k_off, w_a8);
                    const uint32_t w0 = static_cast<uint32_t>(w64);
                    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                    const float fa0 = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
                    const float fa1 = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
                    const float fa2 = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
                    const float fa3 = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
                    const float fb0 = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
                    const float fb1 = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
                    const float fb2 = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
                    const float fb3 = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
                    float ws = 1.0f;
                    if constexpr (!kG256) {
                        const uint32_t g = (k0 >> 7) + ch;
                        ws = dev_f32_from_bf16(
                            static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) {
                            const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                            float sub = dev_i8x4_fma(fa0, fa1, fa2, fa3, dev_load_f4(xm, x_a16), 0.0f);
                            sub = dev_i8x4_fma(fb0, fb1, fb2, fb3, dev_load_f4(xm + 4u, x_a16), sub);
                            if constexpr (!kG256) acc[m] = sycl::fma(sub, ws, acc[m]);
                            else sub_g256[m] += sub;
                        }
                    }
                }
                if constexpr (kG256) {
                    const uint32_t g = k0 >> 8;
                    const float ws =
                        static_cast<float>(
                            static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]) *
                        r_s2;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) acc[m] = sycl::fma(sub_g256[m], ws, acc[m]);
                    }
                }
            }
        }
        if constexpr (!kG256) {
            if (k0 < c.K) {
                const uint32_t g = k0 >> 7;
                const float ws = dev_f32_from_bf16(
                    static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
                if constexpr (SG == 32) {
                    const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 4u;
                    const uint32_t w4 = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(w8 + k_off));
                    const float fa0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu));
                    const float fa1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
                    const float fa2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
                    const float fa3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu));
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) {
                            const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                            const float sub = dev_i8x4_fma(fa0, fa1, fa2, fa3, dev_load_f4(xm, x_a16), 0.0f);
                            acc[m] = sycl::fma(sub, ws, acc[m]);
                        }
                    }
                } else {
                    const uint32_t k_off = k0 + static_cast<uint32_t>(lane) * 8u;
                    const uint64_t w64 = dev_load_w64_stream(w8 + k_off, w_a8);
                    const uint32_t w0 = static_cast<uint32_t>(w64);
                    const uint32_t w1 = static_cast<uint32_t>(w64 >> 32);
                    const float fa0 = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
                    const float fa1 = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
                    const float fa2 = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
                    const float fa3 = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu));
                    const float fb0 = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
                    const float fb1 = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
                    const float fb2 = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
                    const float fb3 = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu));
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (MT == 1 || m < m_cnt) {
                            const float* xm = x + static_cast<size_t>(m0 + m) * static_cast<size_t>(ldx) + k_off;
                            float sub = dev_i8x4_fma(fa0, fa1, fa2, fa3, dev_load_f4(xm, x_a16), 0.0f);
                            sub = dev_i8x4_fma(fb0, fb1, fb2, fb3, dev_load_f4(xm + 4u, x_a16), sub);
                            acc[m] = sycl::fma(sub, ws, acc[m]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || m < m_cnt) {
                const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) out[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + ci] = sum;
            }
        }
        }
    }
};

template<int MT, int SG>
struct LogitsI8IndexedV2Kernel {
    static_assert(SG == 16 || SG == 32, "logits_i8_indexed_v2 sub-group width");
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    DevCtx c;
    const int8_t* xq;
    const float* xs;
    int m0;
    int m_cnt;
    const int32_t* ids;
    uint32_t n_ids;
    float* out;
    int64_t ldy;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG != 32 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
            return;
        } else {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const uint32_t ci = static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kRowsPerWg) +
                            static_cast<uint32_t>(sgid);
        if (ci >= n_ids) return;
        const int32_t mapped = ids[ci];
        if (mapped < 0 || static_cast<uint32_t>(mapped) >= c.N) {
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) out[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + ci] = -1e30f;
                }
            }
            return;
        }
        const uint32_t r = static_cast<uint32_t>(mapped);
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r) * static_cast<size_t>(c.K);
        const uint32_t ngrp = c.K / 128u;
        float acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        for (uint32_t g = 0; g < ngrp; ++g) {
            const float ws = dev_f32_from_bf16(
                static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + g]);
            if constexpr (SG == 32) {
                const uint32_t k_off = g * 128u + static_cast<uint32_t>(lane) * 4u;
                const uint32_t w4 = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(w8 + k_off));
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        const uint32_t x4 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(c.K) + k_off);
                        const int32_t dot = xe::dp4a(static_cast<int>(w4), static_cast<int>(x4), 0);
                        const float as = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + g];
                        acc[m] = sycl::fma(static_cast<float>(dot), ws * as, acc[m]);
                    }
                }
            } else {
                const uint32_t k_off = g * 128u + static_cast<uint32_t>(lane) * 8u;
                const uint32_t w0 = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(w8 + k_off));
                const uint32_t w1 = xe::load_weight<true>(reinterpret_cast<const uint32_t*>(w8 + k_off + 4u));
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT == 1 || m < m_cnt) {
                        const int8_t* xp = xq + static_cast<size_t>(m0 + m) * static_cast<size_t>(c.K) + k_off;
                        const uint32_t x0 = *reinterpret_cast<const uint32_t*>(xp);
                        const uint32_t x1 = *reinterpret_cast<const uint32_t*>(xp + 4u);
                        int32_t dot = xe::dp4a(static_cast<int>(w0), static_cast<int>(x0), 0);
                        dot = xe::dp4a(static_cast<int>(w1), static_cast<int>(x1), dot);
                        const float as = xs[static_cast<size_t>(m0 + m) * static_cast<size_t>(ngrp) + g];
                        acc[m] = sycl::fma(static_cast<float>(dot), ws * as, acc[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (MT == 1 || m < m_cnt) {
                const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) out[static_cast<size_t>(m0 + m) * static_cast<size_t>(ldy) + ci] = sum;
            }
        }
        }
    }
};

[[maybe_unused]] inline uint32_t dev_get_bits_row(const uint8_t* row, int64_t bit_off, int width) noexcept {
    const uint8_t* b = row + (bit_off >> 3);
    const int sh = static_cast<int>(bit_off & 7);
    const int nbytes = (sh + width + 7) >> 3;
    uint32_t w = 0u;
    for (int i = 0; i < nbytes; ++i) w |= static_cast<uint32_t>(b[i]) << static_cast<unsigned>(8 * i);
    return (w >> static_cast<unsigned>(sh)) & ((1u << static_cast<unsigned>(width)) - 1u);
}

template<int SG, bool BF16_OUT>
struct EmbedLookupKernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    WeightDev em;
    const int32_t* token_ids;
    int M;
    void* out;
    int64_t ld_out;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) +
                                static_cast<int64_t>(sg.get_group_linear_id());
            const int K = em.cols;
            const int nkb = K / kBlockK;
            if (gid >= static_cast<int64_t>(M) * static_cast<int64_t>(nkb)) return;
            const int m = static_cast<int>(gid / nkb);
            const int kb = static_cast<int>(gid - static_cast<int64_t>(m) * nkb);
            const int id = token_ids[m];
            const int k0 = kb * kBlockK;

            float v[kNv];
            if (id < 0 || id >= em.rows) {
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = 0.0f;
            } else {
                float sc = 1.0f;
                if (em.form.scale == ScaleKind::RowF32) {
                    const float rs = static_cast<const float*>(em.scale)[id];
                    const float cf = em.scale2 != nullptr ? static_cast<const float*>(em.scale2)[kb] : 1.0f;
                    sc = rs * cf;
                } else if (em.form.scale == ScaleKind::Bf16Group128) {
                    sc = dev_f32_from_bf16(
                        static_cast<const uint16_t*>(em.scale)[static_cast<size_t>(id) * static_cast<size_t>(nkb) +
                                                               static_cast<size_t>(kb)]);
                } else if (em.form.scale == ScaleKind::E4m3Group128TensorF32 ||
                           em.form.scale == ScaleKind::E4m3Group128RowF32) {
                    const uint8_t e = static_cast<const uint8_t*>(
                        em.scale)[static_cast<size_t>(id) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                    const float s2 =
                        static_cast<const float*>(em.scale2)[em.form.scale == ScaleKind::E4m3Group128RowF32 ? id : 0];
                    sc = dev_f32_from_bf16(dev_bf16_from_f32(s2 * dev_f32_from_e4m3(e)));
                } else {
                    const int nkb256 = K / 256;
                    const uint8_t s1 = static_cast<const uint8_t*>(
                        em.scale)[static_cast<size_t>(id) * static_cast<size_t>(nkb256) + static_cast<size_t>(kb / 2)];
                    const float s2 = dev_f32_from_bf16(static_cast<const uint16_t*>(em.scale2)[id]);
                    sc = static_cast<float>(s1) * s2;
                }

                const int B = em.form.bits;
                const int64_t crow_bytes =
                    em.form.kind == Kind::SignedI8 ? static_cast<int64_t>(K) : (static_cast<int64_t>(K) * B + 7) / 8;
                const int run_rows = em.form.run_rows > 0 ? em.form.run_rows : 256;
                const int run0 = (id / run_rows) * run_rows;
                const int r_in_run = id - run0;
                const int span = trellis_span(em.form.state_bits, B);
                const uint32_t st_mask = (1u << static_cast<unsigned>(em.form.state_bits)) - 1u;
                const uint32_t a24 = em.form.mad_a & 0xFFFFFFu;
                const uint32_t mb = em.form.mad_b;

#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    const int k = k0 + j * SG + lane;
                    int8_t qv = 0;
                    if (em.form.kind == Kind::SignedI8) {
                        qv = reinterpret_cast<const int8_t*>(em.codes)[static_cast<size_t>(id) * static_cast<size_t>(K) +
                                                                       static_cast<size_t>(k)];
                    } else if (is_trellis(em.form.kind)) {
                        uint32_t st = 0u;
                        for (int s = 0; s < span; ++s) {
                            const int rp = run0 + ((r_in_run - s + run_rows) % run_rows);
                            const uint32_t code = dev_get_bits_row(
                                em.codes + static_cast<size_t>(rp) * static_cast<size_t>(crow_bytes),
                                static_cast<int64_t>(k) * B, B);
                            st |= code << static_cast<unsigned>(s * B);
                        }
                        st &= st_mask;
                        if (em.form.kind == Kind::TrellisMad) {
                            const uint32_t hv = mad_hash(st, a24, mb);
                            qv = static_cast<int8_t>(xe::dp4a(static_cast<int>(hv), 0x01010101, -126));
                        } else {
                            qv = em.lut[st];
                        }
                    } else if (em.form.kind == Kind::ScalarTable) {
                        const uint32_t code = dev_get_bits_row(
                            em.codes + static_cast<size_t>(id) * static_cast<size_t>(crow_bytes),
                            static_cast<int64_t>(k) * B, B);
                        qv = em.lut[code];
                    } else {
                        const uint32_t code = dev_get_bits_row(
                            em.codes + static_cast<size_t>(id) * static_cast<size_t>(crow_bytes),
                            static_cast<int64_t>(k) * B, B);
                        const int z = em.zeros[static_cast<size_t>(id) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)];
                        qv = static_cast<int8_t>(static_cast<int>(code) - z);
                    }
                    v[j] = static_cast<float>(qv) * sc;
                }
                if (em.form.rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
            }

#pragma unroll
            for (int j = 0; j < kNv; ++j) {
                const size_t oidx = static_cast<size_t>(m) * static_cast<size_t>(ld_out) +
                                    static_cast<size_t>(k0 + j * SG + lane);
                if constexpr (BF16_OUT) static_cast<uint16_t*>(out)[oidx] = dev_bf16_from_f32(v[j]);
                else static_cast<float*>(out)[oidx] = v[j];
            }
        }
    }
};

// ============================================================================
// Launch helpers
// ============================================================================

int pick_fwht_sg(const sycl::device& d) {
    if (xe::has_sub_group(d, 16)) return 16;
    if (xe::has_sub_group(d, 32)) return 32;
    if (xe::has_sub_group(d, 64)) return 64;
    return 32;
}

int pick_gemv_sg(const sycl::device& d) {
    // Prefer SG16 where the device reports it (Intel Xe2: 15-30% faster than SG32 due to native SIMD16 and lower
    // GRF pressure), else SG32 (NVIDIA / AMD RDNA3/4).
    if (xe::has_sub_group(d, 16)) return 16;
    return 32;
}

template<int IN_FMT>
void launch_had_quant_v2(const void* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                         const uint8_t* sign_u8, int8_t* q, float* s, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || !x || !q || !s) {
        throw core::DeviceError("iqr::had_quant_act_v2_i8: invalid arguments");
    }
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw core::DeviceError("iqr::had_quant_act_v2_i8: unsupported fwht_block");
    }
    if (fwht_block > 0 && (K % fwht_block) != 0) {
        throw core::DeviceError("iqr::had_quant_act_v2_i8: K not divisible by fwht_block");
    }
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    const float inv_sqrt_b = (fwht_block > 0) ? (1.0f / std::sqrt(static_cast<float>(fwht_block))) : 1.0f;
    auto go_sg = [&](auto sg_tag, auto b_tag) {
        constexpr int S = decltype(sg_tag)::value;
        constexpr int kB = decltype(b_tag)::value;
        using K_t = HadQuantV2SgKernel<S, IN_FMT, kB>;
        const int64_t nblk = static_cast<int64_t>(M) * static_cast<int64_t>(K / K_t::kBlk);
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((nblk + per_wg - 1) / per_wg);
        return queue.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{x, ldx, smooth_inv, sign_u8, q, s, M, K, inv_sqrt_b});
    };
    auto go = [&](auto b_tag) {
        if (sg == 16) return go_sg(std::integral_constant<int, 16>{}, b_tag);
        if (sg == 64) return go_sg(std::integral_constant<int, 64>{}, b_tag);
        return go_sg(std::integral_constant<int, 32>{}, b_tag);
    };
    sycl::event ev;
    if (fwht_block == 0) ev = go(std::integral_constant<int, 0>{});
    else if (fwht_block == 128) ev = go(std::integral_constant<int, 128>{});
    else if (fwht_block == 256) ev = go(std::integral_constant<int, 256>{});
    else ev = go(std::integral_constant<int, 512>{});
    finish_launch(stream, ev, "iqr_had_quant_act_v2_i8");
}

void launch_gated_had_quant_v2(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int fwht_block,
                               const float* smooth_inv, const uint8_t* sign_u8, int8_t* q, float* s,
                               float* out_gated_opt, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || !gate_up || !q || !s) {
        throw core::DeviceError("iqr::gated_had_quant_v2_i8: invalid arguments");
    }
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw core::DeviceError("iqr::gated_had_quant_v2_i8: unsupported fwht_block");
    }
    if (fwht_block > 0 && (K % fwht_block) != 0) {
        throw core::DeviceError("iqr::gated_had_quant_v2_i8: K not divisible by fwht_block");
    }
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    const float inv_sqrt_b = (fwht_block > 0) ? (1.0f / std::sqrt(static_cast<float>(fwht_block))) : 1.0f;
    const int act_i = static_cast<int>(act);
    auto go_sg = [&](auto sg_tag, auto b_tag) {
        constexpr int S = decltype(sg_tag)::value;
        constexpr int kB = decltype(b_tag)::value;
        using K_t = GatedHadQuantV2SgKernel<S, kB>;
        const int64_t nblk = static_cast<int64_t>(M) * static_cast<int64_t>(K / K_t::kBlk);
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((nblk + per_wg - 1) / per_wg);
        return queue.parallel_for(
            sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
            K_t{gate_up, up_opt, out_gated_opt, smooth_inv, sign_u8, q, s, M, K, act_i, inv_sqrt_b});
    };
    auto go = [&](auto b_tag) {
        if (sg == 16) return go_sg(std::integral_constant<int, 16>{}, b_tag);
        if (sg == 64) return go_sg(std::integral_constant<int, 64>{}, b_tag);
        return go_sg(std::integral_constant<int, 32>{}, b_tag);
    };
    sycl::event ev;
    if (fwht_block == 0) ev = go(std::integral_constant<int, 0>{});
    else if (fwht_block == 128) ev = go(std::integral_constant<int, 128>{});
    else if (fwht_block == 256) ev = go(std::integral_constant<int, 256>{});
    else ev = go(std::integral_constant<int, 512>{});
    finish_launch(stream, ev, "iqr_gated_had_quant_v2_i8");
}

template<int IN_FMT>
void launch_had_quant(const void* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode, void* stream,
                      bool rotated = true) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0) throw core::DeviceError("iqr::had_quant_act_i8: invalid shape");
    if (mode == ActScaleMode::Group256 && (K % 256) != 0) {
        throw core::DeviceError("iqr::had_quant_act_i8: Group256 requires K % 256 == 0");
    }
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    sycl::event ev;
    if (mode == ActScaleMode::PerRow) {
        auto go = [&](auto sg_tag) {
            constexpr int S = decltype(sg_tag)::value;
            using K_t = HadQuantPerRowKernel<S, IN_FMT>;
            return queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(sycl::range<1>(K_t::kNw), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * K_t::kWg, K_t::kWg),
                               K_t{x, ldx, q, s, K, rotated, smax});
            });
        };
        if (sg == 16) ev = go(std::integral_constant<int, 16>{});
        else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
        else ev = go(std::integral_constant<int, 32>{});
    } else {
        const bool g256 = (mode == ActScaleMode::Group256);
        const int64_t ngrp = static_cast<int64_t>(M) * (K / (g256 ? 256 : kBlockK));
        auto go = [&](auto sg_tag, auto g256_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr bool G2 = decltype(g256_tag)::value;
            using K_t = HadQuantGroupKernel<S, IN_FMT, G2>;
            constexpr int64_t per_wg = K_t::kWg / S;
            const size_t groups = static_cast<size_t>((ngrp + per_wg - 1) / per_wg);
            return queue.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                      K_t{x, ldx, q, s, M, K, rotated});
        };
        if (sg == 16) {
            ev = g256 ? go(std::integral_constant<int, 16>{}, std::true_type{})
                      : go(std::integral_constant<int, 16>{}, std::false_type{});
        } else if (sg == 64) {
            ev = g256 ? go(std::integral_constant<int, 64>{}, std::true_type{})
                      : go(std::integral_constant<int, 64>{}, std::false_type{});
        } else {
            ev = g256 ? go(std::integral_constant<int, 32>{}, std::true_type{})
                      : go(std::integral_constant<int, 32>{}, std::false_type{});
        }
    }
    finish_launch(stream, ev, "iqr_had_quant_act_i8");
}

template<bool BF16>
void launch_rmsnorm_had_quant(const void* x, void* residual, const void* norm_w, int M, int K, float eps, float wadd,
                              int8_t* q, float* s, void* out_norm, ActScaleMode mode, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0) throw core::DeviceError("iqr::rmsnorm_had_quant_i8: invalid shape");
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = RmsNormHadQuantKernel<S, BF16>;
        return queue.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sred(sycl::range<1>(K_t::kNw), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * K_t::kWg, K_t::kWg),
                           K_t{x, residual, norm_w, out_norm, q, s, K, eps, wadd, static_cast<int>(mode), sred});
        });
    };
    sycl::event ev;
    if (sg == 16) ev = go(std::integral_constant<int, 16>{});
    else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
    else ev = go(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "iqr_rmsnorm_had_quant_i8");
}

template<bool BF16>
void launch_gated_had_quant(const void* gate_up, const void* up_opt, int M, int K, ActMode act, int8_t* q, float* s,
                            void* out_gated, ActScaleMode mode, void* stream, bool rotated = true) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0) throw core::DeviceError("iqr::gated_had_quant_i8: invalid shape");
    if (mode == ActScaleMode::Group256 && (K % 256) != 0) {
        throw core::DeviceError("iqr::gated_had_quant_i8: Group256 requires K % 256 == 0");
    }
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    sycl::event ev;
    if (mode == ActScaleMode::PerRow) {
        auto go = [&](auto sg_tag) {
            constexpr int S = decltype(sg_tag)::value;
            using K_t = GatedHadQuantPerRowKernel<S, BF16>;
            return queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(sycl::range<1>(K_t::kNw), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * K_t::kWg, K_t::kWg),
                               K_t{gate_up, up_opt, out_gated, q, s, K, static_cast<int>(act), rotated, smax});
            });
        };
        if (sg == 16) ev = go(std::integral_constant<int, 16>{});
        else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
        else ev = go(std::integral_constant<int, 32>{});
    } else {
        const bool g256 = (mode == ActScaleMode::Group256);
        const int64_t ngrp = static_cast<int64_t>(M) * (K / (g256 ? 256 : kBlockK));
        auto go = [&](auto sg_tag, auto g256_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr bool G2 = decltype(g256_tag)::value;
            using K_t = GatedHadQuantGroupKernel<S, BF16, G2>;
            constexpr int64_t per_wg = K_t::kWg / S;
            const size_t groups = static_cast<size_t>((ngrp + per_wg - 1) / per_wg);
            return queue.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                      K_t{gate_up, up_opt, out_gated, q, s, M, K, static_cast<int>(act), rotated});
        };
        if (sg == 16) {
            ev = g256 ? go(std::integral_constant<int, 16>{}, std::true_type{})
                      : go(std::integral_constant<int, 16>{}, std::false_type{});
        } else if (sg == 64) {
            ev = g256 ? go(std::integral_constant<int, 64>{}, std::true_type{})
                      : go(std::integral_constant<int, 64>{}, std::false_type{});
        } else {
            ev = g256 ? go(std::integral_constant<int, 32>{}, std::true_type{})
                      : go(std::integral_constant<int, 32>{}, std::false_type{});
        }
    }
    finish_launch(stream, ev, "iqr_gated_had_quant_i8");
}

template<int B, int SC, int MT, int KW, int SG, bool BF16_OUT, bool M24, bool Paired = false>
sycl::event submit_gemv_mad(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, float* y_f32,
                            uint16_t* y_bf16, int64_t ldy, int m0, int m_cnt, bool add,
                            const std::conditional_t<Paired, PairGemvSide, EmptyGemvPair>& pr) {
    using K_t = IqrGemvMadKernel<B, SC, MT, KW, SG, BF16_OUT, M24, Paired>;
    size_t groups = static_cast<size_t>(c.N / 16u);
    if constexpr (Paired) {
        groups = static_cast<size_t>(pr.n_rt0) + static_cast<size_t>(pr.c1.N / 16u);
    }
    if constexpr (KW > 1) {
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(
                sycl::range<1>(static_cast<size_t>(KW) * 16u * static_cast<size_t>(MT)), h);
            h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                           K_t{c, xq, xs, y_f32, y_bf16, ldy, m0, m_cnt, add, s_red, pr});
        });
    } else {
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                              K_t{c, xq, xs, y_f32, y_bf16, ldy, m0, m_cnt, add, EmptyGemvPair{}, pr});
    }
}

template<int B, int SC, bool BF16_OUT, bool Paired = false>
sycl::event dispatch_gemv_mad_kw(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, int M,
                                 float* y_f32, uint16_t* y_bf16, int64_t ldy, bool add,
                                 const std::conditional_t<Paired, PairGemvSide, EmptyGemvPair>& pr = {}) {
    const int sg = pick_gemv_sg(q.get_device());
    uint32_t n_tot = c.N;
    if constexpr (Paired) {
        n_tot += pr.c1.N;
    }
    static const int kw_override = [] {
        const char* v = strata::env_get("IQR_GEMV_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    const bool is_hip = (q.get_device().get_backend() == sycl::backend::ext_oneapi_hip);
    // Principled Split-K wave selection:
    // - Wide grids (>= 8192 rows, 512+ WGs): KW=2 saturates SM89 / Xe with minimal SLM reduction, whereas HIP/RDNA
    //   caps occupancy at 16 WGs/WGP (32 waves/WGP = 50% at 2 waves/WG) so KW=4 (128 threads/WG = 64 waves/WGP) wins.
    // - SG=16 (Intel Xe, 16 lanes/SG): needs 8 SGs/WG (128 threads/WG) for n_tot < 4096 to keep XVEs saturated.
    // - SG=32 (AMD/NVIDIA, 32 lanes/SG): KW=4 (128 threads/WG) beats KW=8 on n_tot >= 1024 (cuts B=5 register pressure
    //   from 74->56 regs on SM89 for +25% SM occupancy and doubles kb iterations/wave on RDNA4); narrow <1024 uses KW=8.
    // - Shallow K (nkb <= 4, e.g. shared_down) stays on KW=4 so 128 WGs x 4 waves = 512 waves hides DRAM latency.
    const bool use_kw16 =
        (sg == 16 && M == 1 && c.nkb >= 16u) &&
        ((kw_override == 16) || (kw_override == 0 && n_tot <= 1024u));
    const bool use_kw2 = (kw_override == 2 && n_tot >= 1024u && c.nkb >= 4u) ||
                         (kw_override == 0 && !is_hip && n_tot >= 8192u);
    const bool use_kw8 =
        (kw_override == 8 && c.nkb >= 8u) ||
        (kw_override == 0 && (n_tot < (sg == 16 ? 4096u : 1024u)) && (c.nkb >= 8u));

    auto launch_mt = [&](auto mt_tag, int m_cnt) -> sycl::event {
        constexpr int kMt = decltype(mt_tag)::value;
        auto pick_kw = [&](auto sg_tag, auto m24_tag) -> sycl::event {
            constexpr int kSg = decltype(sg_tag)::value;
            constexpr bool kM24 = decltype(m24_tag)::value;
            if constexpr (kM24) {
                if constexpr (!BF16_OUT && kSg == 16 && kMt == 1 && (B == 4 || B == 5 || B == 6) &&
                              SC == static_cast<int>(ScaleKind::Bf16Group128)) {
                    if (use_kw16) {
                        return submit_gemv_mad<B, SC, kMt, 16, kSg, BF16_OUT, true, Paired>(
                            q, c, xq, xs, y_f32, y_bf16, ldy, 0, m_cnt, add, pr);
                    }
                }
                if (use_kw2) {
                    return submit_gemv_mad<B, SC, kMt, 2, kSg, BF16_OUT, true, Paired>(
                        q, c, xq, xs, y_f32, y_bf16, ldy, 0, m_cnt, add, pr);
                }
                if (use_kw8) {
                    return submit_gemv_mad<B, SC, kMt, 8, kSg, BF16_OUT, true, Paired>(
                        q, c, xq, xs, y_f32, y_bf16, ldy, 0, m_cnt, add, pr);
                }
                return submit_gemv_mad<B, SC, kMt, 4, kSg, BF16_OUT, true, Paired>(
                    q, c, xq, xs, y_f32, y_bf16, ldy, 0, m_cnt, add, pr);
            } else {
                return submit_gemv_mad<B, SC, kMt, 4, kSg, BF16_OUT, false, Paired>(
                    q, c, xq, xs, y_f32, y_bf16, ldy, 0, m_cnt, add, pr);
            }
        };
        if (sg == 16) {
            return pick_kw(std::integral_constant<int, 16>{}, std::true_type{});
        }
        if constexpr (Paired) {
            return pick_kw(std::integral_constant<int, 32>{}, std::true_type{});
        } else {
            if ((c.mad_a24 >> 24) == 0u) return pick_kw(std::integral_constant<int, 32>{}, std::true_type{});
            return pick_kw(std::integral_constant<int, 32>{}, std::false_type{});
        }
    };

    if (M == 1) return launch_mt(std::integral_constant<int, 1>{}, 1);
    if (M == 2) return launch_mt(std::integral_constant<int, 2>{}, 2);
    if (M == 3) return launch_mt(std::integral_constant<int, 4>{}, 3);
    if constexpr (Paired) {
        throw core::DeviceError("iqr::gemm_pair_ex: unsupported M for paired DP4a GEMV");
    } else {
        const size_t n_tn = static_cast<size_t>((c.N + 63u) / 64u);
        auto launch_tiled = [&](auto sg_tag) {
            constexpr int S = decltype(sg_tag)::value;
            using K_t = IqrDp4aGemmMadKernel<B, SC, S, BF16_OUT>;
            const size_t n_tm = static_cast<size_t>((static_cast<uint32_t>(M) + K_t::kBm - 1u) / K_t::kBm);
            const size_t groups = n_tm * n_tn;
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(K_t::kLocal), h);
                h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                               K_t{c, xq, xs, y_f32, y_bf16, ldy, static_cast<uint32_t>(M), add, lm});
            });
        };
        if (sg == 16) return launch_tiled(std::integral_constant<int, 16>{});
        return launch_tiled(std::integral_constant<int, 32>{});
    }
}

template<int B, bool BF16_OUT, bool Paired = false>
sycl::event dispatch_gemv_mad_sc(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, int M,
                                 float* y_f32, uint16_t* y_bf16, int64_t ldy, bool add,
                                 const std::conditional_t<Paired, PairGemvSide, EmptyGemvPair>& pr = {}) {
    switch (static_cast<ScaleKind>(c.scale_kind)) {
        case ScaleKind::RowF32:
            return dispatch_gemv_mad_kw<B, static_cast<int>(ScaleKind::RowF32), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        case ScaleKind::Bf16Group128:
            return dispatch_gemv_mad_kw<B, static_cast<int>(ScaleKind::Bf16Group128), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        case ScaleKind::E4m3Group128TensorF32:
            return dispatch_gemv_mad_kw<B, static_cast<int>(ScaleKind::E4m3Group128TensorF32), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        case ScaleKind::E4m3Group128RowF32:
            return dispatch_gemv_mad_kw<B, static_cast<int>(ScaleKind::E4m3Group128RowF32), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        default: throw core::DeviceError("iqr::gemm: unsupported TrellisMad scale kind");
    }
}

template<int B, int KIND_V, int SC, bool BF16_OUT>
sycl::event submit_gemv_lut(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, int M, float* y_f32,
                            uint16_t* y_bf16, int64_t ldy, bool add) {
    if (M >= 2) {
        const int sg = pick_gemv_sg(q.get_device());
        const size_t lut_n = (KIND_V == static_cast<int>(Kind::TrellisLut))
                                 ? (size_t{1} << c.state_bits)
                                 : (KIND_V == static_cast<int>(Kind::ScalarTable) ? 256u : 0u);
        const bool slm_lut = (lut_n > 0u) && (lut_n <= 16384u);
        const size_t local_b = dp4a_dense::kLocal + (slm_lut ? lut_n : 0u);
        const size_t n_tn = static_cast<size_t>((c.N + 63u) / 64u);
        auto launch_tiled = [&](auto sg_tag) {
            constexpr int S = decltype(sg_tag)::value;
            using K_t = IqrDp4aGemmLutKernel<B, KIND_V, SC, S, BF16_OUT>;
            const size_t groups = static_cast<size_t>((static_cast<uint32_t>(M) + K_t::kBm - 1u) / K_t::kBm) * n_tn;
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(local_b), h);
                h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                               K_t{c, xq, xs, y_f32, y_bf16, ldy, static_cast<uint32_t>(M), add, slm_lut, lm});
            });
        };
        if (sg == 16) return launch_tiled(std::integral_constant<int, 16>{});
        return launch_tiled(std::integral_constant<int, 32>{});
    }
    using K_t = IqrGemvLutKernel<B, KIND_V, SC, 4, BF16_OUT>;
    const size_t lut_n = (KIND_V == static_cast<int>(Kind::TrellisLut))
                             ? (size_t{1} << c.state_bits)
                             : (KIND_V == static_cast<int>(Kind::ScalarTable) ? 256u : 4u);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> s_lut(sycl::range<1>(lut_n), h);
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(64u), h);
        const size_t groups = static_cast<size_t>(c.N / 16u);
        h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                       K_t{c, xq, xs, y_f32, y_bf16, ldy, M, add, s_lut, s_red});
    });
}

template<int B, bool BF16_OUT>
sycl::event dispatch_gemv_lut(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, int M, float* y_f32,
                              uint16_t* y_bf16, int64_t ldy, bool add) {
    if (c.kind == static_cast<uint32_t>(Kind::TrellisLut)) {
        switch (static_cast<ScaleKind>(c.scale_kind)) {
            case ScaleKind::E4m3Group128TensorF32:
                return submit_gemv_lut<B, static_cast<int>(Kind::TrellisLut),
                                       static_cast<int>(ScaleKind::E4m3Group128TensorF32), BF16_OUT>(
                    q, c, xq, xs, M, y_f32, y_bf16, ldy, add);
            case ScaleKind::Bf16Group128:
                return submit_gemv_lut<B, static_cast<int>(Kind::TrellisLut),
                                       static_cast<int>(ScaleKind::Bf16Group128), BF16_OUT>(q, c, xq, xs, M, y_f32,
                                                                                            y_bf16, ldy, add);
            case ScaleKind::RowF32:
                return submit_gemv_lut<B, static_cast<int>(Kind::TrellisLut), static_cast<int>(ScaleKind::RowF32),
                                       BF16_OUT>(q, c, xq, xs, M, y_f32, y_bf16, ldy, add);
            default:
                return submit_gemv_lut<B, static_cast<int>(Kind::TrellisLut),
                                       static_cast<int>(ScaleKind::E4m3Group128RowF32), BF16_OUT>(
                    q, c, xq, xs, M, y_f32, y_bf16, ldy, add);
        }
    }
    if (c.kind == static_cast<uint32_t>(Kind::ScalarTable)) {
        return submit_gemv_lut<B, static_cast<int>(Kind::ScalarTable), static_cast<int>(ScaleKind::Bf16Group128),
                               BF16_OUT>(q, c, xq, xs, M, y_f32, y_bf16, ldy, add);
    }
    return submit_gemv_lut<B, static_cast<int>(Kind::Zero), static_cast<int>(ScaleKind::Bf16Group128), BF16_OUT>(
        q, c, xq, xs, M, y_f32, y_bf16, ldy, add);
}

template<int G, int KBITS, int SC, bool BF16_OUT, bool Paired = false>
sycl::event submit_gemv_madg_sc(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, int M,
                                float* y_f32, uint16_t* y_bf16, int64_t ldy, bool add,
                                const std::conditional_t<Paired, PairGemvSide, EmptyGemvPair>& pr = {}) {
    const int sg = pick_gemv_sg(q.get_device());
    uint32_t n_rt_tot = c.N / 16u;
    uint32_t n_tot = c.N;
    if constexpr (Paired) {
        n_rt_tot = pr.n_rt0 + (pr.c1.N / 16u);
        n_tot = c.N + pr.c1.N;
    }
    auto run_mt = [&](auto sg_tag, auto kw_tag, auto mt_tag, int m0, int mc) -> sycl::event {
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kMt = decltype(mt_tag)::value;
        using K_t = IqrGemvMadgKernel<G, KBITS, SC, kMt, kKw, kSg, BF16_OUT, Paired>;
        const size_t n_m_blks = (kMt == 4 && mc > 4) ? static_cast<size_t>((mc + 3) / 4) : 1u;
        const size_t groups = n_m_blks * static_cast<size_t>(n_rt_tot);
        if constexpr (kKw > 1) {
            const size_t red_n = static_cast<size_t>(kKw) * 16u * static_cast<size_t>(kMt);
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
                h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                               K_t{c, xq, xs, y_f32, y_bf16, ldy, m0, mc, n_rt_tot, add, s_red, pr});
            });
        } else {
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c, xq, xs, y_f32, y_bf16, ldy, m0, mc, n_rt_tot, add, EmptyGemvPair{}, pr});
        }
    };
    const bool is_hip = (q.get_device().get_backend() == sycl::backend::ext_oneapi_hip);
    auto go = [&](auto sg_tag) -> sycl::event {
        constexpr int kSg = decltype(sg_tag)::value;
        const bool use_kw2 = !is_hip && (n_tot >= 8192u);
        const bool use_kw8 = (n_tot < (kSg == 16 ? 4096u : 1024u)) && (c.nkb >= 8u);
        auto launch_batch = [&](auto kw_tag) -> sycl::event {
            if (M == 1) return run_mt(sg_tag, kw_tag, std::integral_constant<int, 1>{}, 0, 1);
            if (M == 2) return run_mt(sg_tag, kw_tag, std::integral_constant<int, 2>{}, 0, 2);
            return run_mt(sg_tag, kw_tag, std::integral_constant<int, 4>{}, 0, M);
        };
        if (use_kw2) return launch_batch(std::integral_constant<int, 2>{});
        if (use_kw8) return launch_batch(std::integral_constant<int, 8>{});
        return launch_batch(std::integral_constant<int, 4>{});
    };
    if (sg == 16) return go(std::integral_constant<int, 16>{});
    return go(std::integral_constant<int, 32>{});
}

template<int G, int KBITS, bool BF16_OUT, bool Paired = false>
sycl::event dispatch_gemv_madg_sc(sycl::queue& q, const DevCtx& c, const int8_t* xq, const float* xs, int M,
                                  float* y_f32, uint16_t* y_bf16, int64_t ldy, bool add,
                                  const std::conditional_t<Paired, PairGemvSide, EmptyGemvPair>& pr = {}) {
    switch (static_cast<ScaleKind>(c.scale_kind)) {
        case ScaleKind::RowF32:
            return submit_gemv_madg_sc<G, KBITS, static_cast<int>(ScaleKind::RowF32), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        case ScaleKind::Bf16Group128:
            return submit_gemv_madg_sc<G, KBITS, static_cast<int>(ScaleKind::Bf16Group128), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        case ScaleKind::E4m3Group128RowF32:
            return submit_gemv_madg_sc<G, KBITS, static_cast<int>(ScaleKind::E4m3Group128RowF32), BF16_OUT, Paired>(
                q, c, xq, xs, M, y_f32, y_bf16, ldy, add, pr);
        default: throw core::DeviceError("iqr::gemm: unsupported scale kind for mix.madg");
    }
}

template<bool OUT16>
void launch_gemm_impl(const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y_f32, uint16_t* y_16,
                      bool out_f16, int64_t ldy, void* stream, bool add, int a_rows_cap = 0) {
    if (!w.codes || !w.scale || !xq || !xs || (OUT16 ? !y_16 : !y_f32) || M <= 0 || w.rows <= 0 || w.cols <= 0 ||
        (w.cols % kBlockK) != 0) {
        throw core::DeviceError("iqr::gemm: invalid arguments");
    }
    if (w.form.kind != Kind::SignedI8 && (w.rows % kTileRows) != 0) {
        throw core::DeviceError("iqr::gemm: rows must be a multiple of 16");
    }
    auto& q = queue_for(stream);

    // Prefer 3-GPU matrix engine path when M amortizes SLM staging + MMA tile padding:
    // Xe2 XMX (backend 1) and RDNA4 WMMA (backend 3) enter from M >= 2 (matching iqr_mma_gemm_pair);
    // other backends keep M >= 4 for TrellisMad / TrellisMadG and M >= 2 for SignedI8.
    const int mma_be = mma_backend_kind(stream);
    const int min_mma_m = (w.form.kind == Kind::SignedI8 || mma_be == 1 || mma_be == 3) ? 2 : 4;
    if (M >= min_mma_m) {
        sycl::event ev;
        uint16_t* y_bf16 = (OUT16 && !out_f16) ? y_16 : nullptr;
        uint16_t* y_f16 = (OUT16 && out_f16) ? y_16 : nullptr;
        if (iqr_mma_gemm(q, w, xq, xs, M, y_f32, y_bf16, y_f16, ldy, add, stream, ev, a_rows_cap)) {
            finish_launch(stream, ev, "iqr_mma_gemm");
            return;
        }
    }

    // For OUT16 DP4a fallback kernels, `flag` selects FP16 (hf_sat) vs BF16; for FP32 it selects residual add.
    const bool flag = OUT16 ? out_f16 : add;
    const DevCtx c = make_dev_ctx(w);
    sycl::event ev;
    if (w.form.kind == Kind::SignedI8) {
        if (M >= 2) {
            const int sg = pick_gemv_sg(q.get_device());
            const bool g256 = (w.form.scale == ScaleKind::U8Group256RowBf16);
            const size_t n_tn = static_cast<size_t>((c.N + 63u) / 64u);
            auto launch_i8 = [&](auto g256_tag, auto sg_tag) {
                constexpr bool G2 = decltype(g256_tag)::value;
                constexpr int S = decltype(sg_tag)::value;
                using K_t = IqrDp4aGemmI8Kernel<G2, S, OUT16>;
                const size_t groups = static_cast<size_t>((static_cast<uint32_t>(M) + K_t::kBm - 1u) / K_t::kBm) * n_tn;
                return q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(K_t::kLocal), h);
                    h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                   K_t{c, xq, xs, y_f32, y_16, ldy, static_cast<uint32_t>(M), flag, lm});
                });
            };
            if (sg == 16) {
                ev = g256 ? launch_i8(std::true_type{}, std::integral_constant<int, 16>{})
                          : launch_i8(std::false_type{}, std::integral_constant<int, 16>{});
            } else {
                ev = g256 ? launch_i8(std::true_type{}, std::integral_constant<int, 32>{})
                          : launch_i8(std::false_type{}, std::integral_constant<int, 32>{});
            }
        } else {
            const int sg = pick_gemv_sg(q.get_device());
            auto launch_i8_v = [&](auto sc_tag, auto sg_tag) {
                constexpr int kSc = decltype(sc_tag)::value;
                constexpr int kSg = decltype(sg_tag)::value;
                using K_t = IqrGemvI8Kernel<kSc, OUT16, kSg>;
                const size_t groups = static_cast<size_t>((w.rows + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
                return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                      K_t{c, xq, xs, y_f32, y_16, ldy, M, flag});
            };
            if (w.form.scale == ScaleKind::U8Group256RowBf16) {
                ev = (sg == 16)
                         ? launch_i8_v(std::integral_constant<int, static_cast<int>(ScaleKind::U8Group256RowBf16)>{},
                                       std::integral_constant<int, 16>{})
                         : launch_i8_v(std::integral_constant<int, static_cast<int>(ScaleKind::U8Group256RowBf16)>{},
                                       std::integral_constant<int, 32>{});
            } else {
                ev = (sg == 16)
                         ? launch_i8_v(std::integral_constant<int, static_cast<int>(ScaleKind::Bf16Group128)>{},
                                       std::integral_constant<int, 16>{})
                         : launch_i8_v(std::integral_constant<int, static_cast<int>(ScaleKind::Bf16Group128)>{},
                                       std::integral_constant<int, 32>{});
            }
        }
    } else if (w.form.kind == Kind::TrellisMadG) {
        if (w.form.g == 4 && w.form.bits == 5) {
            ev = dispatch_gemv_madg_sc<4, 5, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag);
        } else if (w.form.g == 2 && w.form.bits == 3) {
            ev = dispatch_gemv_madg_sc<2, 3, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag);
        } else if (w.form.g == 4 && w.form.bits == 7) {
            ev = dispatch_gemv_madg_sc<4, 7, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag);
        } else if (w.form.g == 2 && w.form.bits == 5) {
            ev = dispatch_gemv_madg_sc<2, 5, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag);
        } else {
            throw core::DeviceError("iqr::gemm: unsupported mix.madg (g, k) tuple");
        }
    } else if (w.form.kind == Kind::TrellisMad) {
        switch (w.form.bits) {
            case 2: ev = dispatch_gemv_mad_sc<2, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 3: ev = dispatch_gemv_mad_sc<3, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 4: ev = dispatch_gemv_mad_sc<4, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 5: ev = dispatch_gemv_mad_sc<5, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 6: ev = dispatch_gemv_mad_sc<6, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 7: ev = dispatch_gemv_mad_sc<7, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            default: throw core::DeviceError("iqr::gemm: unsupported TrellisMad bit width");
        }
    } else {
        switch (w.form.bits) {
            case 2: ev = dispatch_gemv_lut<2, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 3: ev = dispatch_gemv_lut<3, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 4: ev = dispatch_gemv_lut<4, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 5: ev = dispatch_gemv_lut<5, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 6: ev = dispatch_gemv_lut<6, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            case 7: ev = dispatch_gemv_lut<7, OUT16>(q, c, xq, xs, M, y_f32, y_16, ldy, flag); break;
            default: throw core::DeviceError("iqr::gemm: unsupported bit width");
        }
    }
    finish_launch(stream, ev, "iqr_gemm");
}

template<bool BF16_IN>
void launch_logits_vocab_impl(const VheadDev& head, const void* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
                              void* scratch, void* stream) {
    if (head.n_classes <= 0 || head.n_classes > kMaxVheadClasses || head.n_vocab <= 0 || head.cols <= 0 ||
        (head.cols % kBlockK) != 0 || M <= 0 || !x || !logits || !scratch) {
        throw core::DeviceError("iqr::logits_vocab: invalid arguments");
    }
    auto& q = queue_for(stream);
    const size_t x_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(head.cols));
    auto* xh = static_cast<int8_t*>(scratch);
    auto* xl = xh + x_bytes;
    auto* xs = reinterpret_cast<float*>(xl + x_bytes);

    // Step 1: 16-bit split int8 rotated activation quantization
    const int sg_q = pick_fwht_sg(q.get_device());
    const int64_t nblk = static_cast<int64_t>(M) * static_cast<int64_t>(head.cols / kBlockK);
    auto launch_q = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = VocabQuant16Kernel<S, BF16_IN>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((nblk + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                              K_t{x, ldx, xh, xl, xs, M, head.cols});
    };
    if (sg_q == 16) (void) launch_q(std::integral_constant<int, 16>{});
    else if (sg_q == 64) (void) launch_q(std::integral_constant<int, 64>{});
    else (void) launch_q(std::integral_constant<int, 32>{});

    // Step 2: For M >= 2 try 3-GPU MMA vhead kernel first
    if (M >= 2) {
        sycl::event ev;
        if (iqr_mma_logits_vocab(q, head, xh, xl, xs, M, logits, ld_logits, ev)) {
            finish_launch(stream, ev, "iqr_mma_logits_vocab");
            return;
        }
    }

    // Sort classes widest bit-width first so cheap narrow classes fill the GPU tail
    int ord[kMaxVheadClasses];
    for (int i = 0; i < head.n_classes; ++i) ord[i] = i;
    std::sort(ord, ord + head.n_classes, [&](int a, int b) {
        return head.classes[a].weight.form.bits > head.classes[b].weight.form.bits;
    });

    VheadArg arg{};
    arg.n_classes = static_cast<uint32_t>(head.n_classes);
    arg.vocab_offset = head.vocab_offset;
    arg.n_vocab = static_cast<uint32_t>(head.n_vocab);
    arg.K = static_cast<uint32_t>(head.cols);
    arg.nkb = static_cast<uint32_t>(head.cols / kBlockK);
    uint32_t total_blocks = 0;
    for (int i = 0; i < head.n_classes; ++i) {
        const VheadClassDev& src = head.classes[ord[i]];
        if (!src.weight.codes || !src.weight.scale || !src.ids || src.weight.rows <= 0 || (src.weight.rows % 16) != 0) {
            throw core::DeviceError("iqr::logits_vocab: invalid class");
        }
        VheadClassArg& dst = arg.cls[i];
        dst.c = make_dev_ctx(src.weight);
        dst.ids = src.ids;
        dst.bits = static_cast<uint32_t>(src.weight.form.bits);
        dst.blk0 = total_blocks;
        total_blocks += static_cast<uint32_t>(src.weight.rows / 16);
    }

    const int sg = pick_gemv_sg(q.get_device());
    sycl::event ev;
    if (sg == 16) {
        using K_t = VheadDp4aKernel<4, 16>;
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(64u), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_blocks) * K_t::kWg, K_t::kWg),
                           K_t{arg, xh, xl, xs, M, logits, ld_logits, s_red});
        });
    } else {
        using K_t = VheadDp4aKernel<4, 32>;
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(64u), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_blocks) * K_t::kWg, K_t::kWg),
                           K_t{arg, xh, xl, xs, M, logits, ld_logits, s_red});
        });
    }
    finish_launch(stream, ev, "iqr_logits_vocab");
}

template<bool BF16_OUT>
void launch_embed_impl(const WeightDev& em, const int32_t* token_ids, int M, void* out, int64_t ld_out, void* stream) {
    if (!em.codes || !em.scale || !token_ids || !out || M <= 0 || em.rows <= 0 || em.cols <= 0 ||
        (em.cols % kBlockK) != 0) {
        throw core::DeviceError("iqr::embed_lookup: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int sg = pick_fwht_sg(q.get_device());
    const int64_t nblk = static_cast<int64_t>(M) * static_cast<int64_t>(em.cols / kBlockK);
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = EmbedLookupKernel<S, BF16_OUT>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((nblk + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{em, token_ids, M, out, ld_out});
    };
    sycl::event ev;
    if (sg == 16) ev = go(std::integral_constant<int, 16>{});
    else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
    else ev = go(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "iqr_embed_lookup");
}

}  // namespace

void had_quant_act_i8(const float* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode, void* stream) {
    launch_had_quant<0>(x, ldx, M, K, q, s, mode, stream, true);
}

void had_quant_act_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode,
                           void* stream) {
    launch_had_quant<1>(x, ldx, M, K, q, s, mode, stream, true);
}

void had_quant_act_i8_f16(const uint16_t* x, int64_t ldx, int M, int K, int8_t* q, float* s, ActScaleMode mode,
                          void* stream, bool rotated) {
    launch_had_quant<2>(x, ldx, M, K, q, s, mode, stream, rotated);
}

void had_quant_act_v2_i8(const float* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                         const uint8_t* sign_u8, int8_t* q, float* s, void* stream) {
    launch_had_quant_v2<0>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s, stream);
}

void had_quant_act_v2_i8_bf16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                              const uint8_t* sign_u8, int8_t* q, float* s, void* stream) {
    launch_had_quant_v2<1>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s, stream);
}

void had_quant_act_v2_i8_f16(const uint16_t* x, int64_t ldx, int M, int K, int fwht_block, const float* smooth_inv,
                             const uint8_t* sign_u8, int8_t* q, float* s, void* stream) {
    launch_had_quant_v2<2>(x, ldx, M, K, fwht_block, smooth_inv, sign_u8, q, s, stream);
}

void rmsnorm_had_quant_i8(const float* x, float* residual_inout, const float* norm_w, int M, int K, float eps,
                          float wadd, int8_t* q, float* s, float* out_norm_opt, ActScaleMode mode, void* stream) {
    launch_rmsnorm_had_quant<false>(x, residual_inout, norm_w, M, K, eps, wadd, q, s, out_norm_opt, mode, stream);
}

void rmsnorm_had_quant_i8_bf16(const uint16_t* x, uint16_t* residual_inout, const uint16_t* norm_w, int M, int K,
                               float eps, float wadd, int8_t* q, float* s, uint16_t* out_norm_opt, ActScaleMode mode,
                               void* stream) {
    launch_rmsnorm_had_quant<true>(x, residual_inout, norm_w, M, K, eps, wadd, q, s, out_norm_opt, mode, stream);
}

void gated_had_quant_i8(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int8_t* q, float* s,
                        float* out_gated_opt, ActScaleMode mode, void* stream, bool rotated) {
    launch_gated_had_quant<false>(gate_up, up_opt, M, K, act, q, s, out_gated_opt, mode, stream, rotated);
}

void gated_had_quant_i8_bf16(const uint16_t* gate_up, const uint16_t* up_opt, int M, int K, ActMode act, int8_t* q,
                             float* s, uint16_t* out_gated_opt, ActScaleMode mode, void* stream, bool rotated) {
    launch_gated_had_quant<true>(gate_up, up_opt, M, K, act, q, s, out_gated_opt, mode, stream, rotated);
}

void gated_had_quant_v2_i8(const float* gate_up, const float* up_opt, int M, int K, ActMode act, int fwht_block,
                           const float* smooth_inv, const uint8_t* sign_u8, int8_t* q, float* s,
                           float* out_gated_opt, void* stream) {
    launch_gated_had_quant_v2(gate_up, up_opt, M, K, act, fwht_block, smooth_inv, sign_u8, q, s, out_gated_opt, stream);
}

bool gemm_from_gated_had_quant_v2(const WeightDev& w, const float* gate, const float* up, int M, ActMode act,
                                   int fwht_block, const float* smooth_inv, const uint8_t* sign_u8, float* y,
                                   int64_t ldy, void* stream) {
    if (!gate || !up || !y || !w.codes || !w.scale) return false;
    if (M != 1 || act != ActMode::SiLU || fwht_block != kBlockK) return false;
    if (w.form.kind != Kind::TrellisMad || w.form.bits < 2 || w.form.bits > 7) return false;
    if (w.form.scale != ScaleKind::Bf16Group128 && w.form.scale != ScaleKind::RowF32) return false;
    if (w.rows <= 0 || w.cols <= 0 || (w.rows % 16) != 0 || (w.cols % kBlockK) != 0) return false;
    const DevCtx c = make_dev_ctx(w);
    auto& q = queue_for(stream);
    const int sg = pick_gemv_sg(q.get_device());
    if (sg != 16 && sg != 32) return false;
    if (sg == 32 && (c.mad_a24 >> 24) != 0u) return false;

    const float inv_sqrt_128 = 1.0f / std::sqrt(static_cast<float>(kBlockK));
    const int64_t eff_ldy = ldy > 0 ? ldy : w.rows;
    const size_t groups = static_cast<size_t>(c.N / 16u);
    const int kw = (c.nkb >= 4u && (c.N / 16u) <= 128u) ? 4 : ((c.nkb >= 8u) ? 8 : ((c.nkb >= 4u) ? 4 : 1));

    auto submit_k = [&](auto b_tag, auto sc_tag, auto kw_tag, auto sg_tag) -> sycl::event {
        constexpr int kB = decltype(b_tag)::value;
        constexpr int kSc = decltype(sc_tag)::value;
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        using K_t = IqrGemvMadFromGatedV2Kernel<kB, kSc, kKw, kSg, true>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> s_xq(sycl::range<1>(static_cast<size_t>(kKw) * 32u), h);
            if constexpr (kKw > 1) {
                sycl::local_accessor<float, 1> s_red(sycl::range<1>(static_cast<size_t>(kKw) * 16u), h);
                h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                               K_t{c, gate, up, smooth_inv, sign_u8, y, eff_ldy, inv_sqrt_128, s_xq, s_red});
            } else {
                h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                               K_t{c, gate, up, smooth_inv, sign_u8, y, eff_ldy, inv_sqrt_128, s_xq, EmptyGemvPair{}});
            }
        });
    };
    auto pick_sg = [&](auto b_tag, auto sc_tag, auto kw_tag) -> sycl::event {
        if (sg == 16) return submit_k(b_tag, sc_tag, kw_tag, std::integral_constant<int, 16>{});
        return submit_k(b_tag, sc_tag, kw_tag, std::integral_constant<int, 32>{});
    };
    auto pick_kw = [&](auto b_tag, auto sc_tag) -> sycl::event {
        if (kw == 8) return pick_sg(b_tag, sc_tag, std::integral_constant<int, 8>{});
        if (kw == 4) return pick_sg(b_tag, sc_tag, std::integral_constant<int, 4>{});
        return pick_sg(b_tag, sc_tag, std::integral_constant<int, 1>{});
    };
    auto pick_sc = [&](auto b_tag) -> sycl::event {
        if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
            return pick_kw(b_tag, std::integral_constant<int, static_cast<int>(ScaleKind::RowF32)>{});
        }
        return pick_kw(b_tag, std::integral_constant<int, static_cast<int>(ScaleKind::Bf16Group128)>{});
    };
    sycl::event ev;
    switch (w.form.bits) {
        case 2: ev = pick_sc(std::integral_constant<int, 2>{}); break;
        case 3: ev = pick_sc(std::integral_constant<int, 3>{}); break;
        case 4: ev = pick_sc(std::integral_constant<int, 4>{}); break;
        case 5: ev = pick_sc(std::integral_constant<int, 5>{}); break;
        case 6: ev = pick_sc(std::integral_constant<int, 6>{}); break;
        default: ev = pick_sc(std::integral_constant<int, 7>{}); break;
    }
    finish_launch(stream, ev, "iqr_gemv_mad_from_gated_v2");
    return true;
}

void gemm(const WeightDev& w, const int8_t* xq, const float* xs, int M, float* y, int64_t ldy, void* stream, bool add,
          int a_rows_cap) {
    launch_gemm_impl<false>(w, xq, xs, M, y, nullptr, false, ldy, stream, add, a_rows_cap);
}

void gemm_bf16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y, int64_t ldy, void* stream) {
    launch_gemm_impl<true>(w, xq, xs, M, nullptr, y, false, ldy, stream, false);
}

void gemm_f16(const WeightDev& w, const int8_t* xq, const float* xs, int M, uint16_t* y_f16, int64_t ldy, void* stream) {
    launch_gemm_impl<true>(w, xq, xs, M, nullptr, y_f16, true, ldy, stream, false);
}

void gemm_pair_ex(const WeightDev& w0, const WeightDev& w1, const int8_t* xq, const float* xs, int M,
                  void* y0, int64_t ldy0, int out_kind0, void* y1, int64_t ldy1, int out_kind1, void* stream,
                  int a_rows_cap) {
    if (!w0.codes || !w0.scale || !w1.codes || !w1.scale || !xq || !xs || !y0 || !y1 || M <= 0 || w0.rows <= 0 ||
        w1.rows <= 0 || w0.cols <= 0 || w1.cols <= 0 || (w0.cols % kBlockK) != 0 || (w1.cols % kBlockK) != 0 ||
        out_kind0 < 0 || out_kind0 > 2 || out_kind1 < 0 || out_kind1 > 2) {
        throw core::DeviceError("iqr::gemm_pair_ex: invalid arguments");
    }
    const int64_t ld0 = ldy0 > 0 ? ldy0 : w0.rows;
    const int64_t ld1 = ldy1 > 0 ? ldy1 : w1.rows;
    const bool compat = (w0.cols == w1.cols) && w0.form.same_act_contract(w1.form) && ((w0.rows % 16) == 0);
    if (compat) {
        auto& q = queue_for(stream);
        sycl::event ev;
        if (iqr_mma_gemm_pair(q, w0, w1, xq, xs, M, y0, ld0, out_kind0, y1, ld1, out_kind1, stream, ev, a_rows_cap)) {
            finish_launch(stream, ev, "iqr_mma_gemm_pair");
            return;
        }
        // Fused Split-K 0-LUT DP4a GEMV pair for M=1..3 TrellisMad (all GPUs at M=1, non-RDNA-WMMA at M=2..3,
        // non-MMA GPUs like UHD 770 at M=1..3).
        if (M >= 1 && M <= 3 && w0.form.kind == Kind::TrellisMad && w1.form.kind == Kind::TrellisMad &&
            w0.form.bits == w1.form.bits && w0.form.bits >= 2 && w0.form.bits <= 7 &&
            w0.form.scale == w1.form.scale && out_kind0 == out_kind1 && ((w1.rows % 16) == 0)) {
            const DevCtx c0 = make_dev_ctx(w0);
            const DevCtx c1 = make_dev_ctx(w1);
            const int sg = pick_gemv_sg(q.get_device());
            const bool m24_host = (((c0.mad_a24 | c1.mad_a24) >> 24) == 0u) || (sg == 16);
            if (m24_host) {
                PairGemvSide pr{};
                pr.c1 = c1;
                pr.y1_f32 = (out_kind1 == 0) ? static_cast<float*>(y1) : nullptr;
                pr.y1_bf16 = (out_kind1 != 0) ? static_cast<uint16_t*>(y1) : nullptr;
                pr.ldy1 = ld1;
                pr.n_rt0 = static_cast<uint32_t>(w0.rows / 16);
                float* y0_f32 = (out_kind0 == 0) ? static_cast<float*>(y0) : nullptr;
                uint16_t* y0_bf16 = (out_kind0 != 0) ? static_cast<uint16_t*>(y0) : nullptr;
                auto launch_pair = [&](auto out16_tag) -> sycl::event {
                    constexpr bool kOut16 = decltype(out16_tag)::value;
                    const bool flag = kOut16 ? (out_kind0 == 2) : false;
                    switch (w0.form.bits) {
                        case 2:
                            return dispatch_gemv_mad_sc<2, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag,
                                                                         pr);
                        case 3:
                            return dispatch_gemv_mad_sc<3, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag,
                                                                         pr);
                        case 4:
                            return dispatch_gemv_mad_sc<4, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag,
                                                                         pr);
                        case 5:
                            return dispatch_gemv_mad_sc<5, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag,
                                                                         pr);
                        case 6:
                            return dispatch_gemv_mad_sc<6, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag,
                                                                         pr);
                        case 7:
                            return dispatch_gemv_mad_sc<7, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag,
                                                                         pr);
                        default: throw core::DeviceError("iqr::gemm_pair_ex: unsupported TrellisMad bit width");
                    }
                };
                ev = (out_kind0 != 0) ? launch_pair(std::true_type{}) : launch_pair(std::false_type{});
                finish_launch(stream, ev, "iqr_gemv_mad_pair");
                return;
            }
        }
        // Fused Split-K 0-LUT DP4a GEMV pair for M=1..16 homogeneous TrellisMadG projections (e.g. attn_k + attn_v,
        // attn_qkv + attn_gate, shared gate + up).
        if (M >= 1 && M <= 16 && w0.form.kind == Kind::TrellisMadG && w1.form.kind == Kind::TrellisMadG &&
            w0.form.g == w1.form.g && w0.form.bits == w1.form.bits && w0.form.scale == w1.form.scale &&
            out_kind0 == out_kind1 && ((w1.rows % 16) == 0)) {
            const DevCtx c0 = make_dev_ctx(w0);
            const DevCtx c1 = make_dev_ctx(w1);
            PairGemvSide pr{};
            pr.c1 = c1;
            pr.y1_f32 = (out_kind1 == 0) ? static_cast<float*>(y1) : nullptr;
            pr.y1_bf16 = (out_kind1 != 0) ? static_cast<uint16_t*>(y1) : nullptr;
            pr.ldy1 = ld1;
            pr.n_rt0 = static_cast<uint32_t>(w0.rows / 16);
            float* y0_f32 = (out_kind0 == 0) ? static_cast<float*>(y0) : nullptr;
            uint16_t* y0_bf16 = (out_kind0 != 0) ? static_cast<uint16_t*>(y0) : nullptr;
            auto launch_pair_madg = [&](auto out16_tag) -> sycl::event {
                constexpr bool kOut16 = decltype(out16_tag)::value;
                const bool flag = kOut16 ? (out_kind0 == 2) : false;
                if (w0.form.g == 4 && w0.form.bits == 5) {
                    return dispatch_gemv_madg_sc<4, 5, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag, pr);
                }
                if (w0.form.g == 2 && w0.form.bits == 3) {
                    return dispatch_gemv_madg_sc<2, 3, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag, pr);
                }
                if (w0.form.g == 4 && w0.form.bits == 7) {
                    return dispatch_gemv_madg_sc<4, 7, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag, pr);
                }
                if (w0.form.g == 2 && w0.form.bits == 5) {
                    return dispatch_gemv_madg_sc<2, 5, kOut16, true>(q, c0, xq, xs, M, y0_f32, y0_bf16, ld0, flag, pr);
                }
                throw core::DeviceError("iqr::gemm_pair_ex: unsupported mix.madg (g, k) tuple");
            };
            if ((w0.form.g == 4 && (w0.form.bits == 5 || w0.form.bits == 7)) ||
                (w0.form.g == 2 && (w0.form.bits == 3 || w0.form.bits == 5))) {
                ev = (out_kind0 != 0) ? launch_pair_madg(std::true_type{}) : launch_pair_madg(std::false_type{});
                finish_launch(stream, ev, "iqr_gemv_madg_pair");
                return;
            }
        }
    }
    auto run_one = [&](const WeightDev& w, void* y, int64_t ld, int out_kind) {
        if (out_kind == 2) gemm_f16(w, xq, xs, M, static_cast<uint16_t*>(y), ld, stream);
        else if (out_kind == 1) gemm_bf16(w, xq, xs, M, static_cast<uint16_t*>(y), ld, stream);
        else gemm(w, xq, xs, M, static_cast<float*>(y), ld, stream, false, a_rows_cap);
    };
    run_one(w0, y0, ld0, out_kind0);
    run_one(w1, y1, ld1, out_kind1);
}

void logits_vocab(const VheadDev& head, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
                  void* scratch, void* stream) {
    launch_logits_vocab_impl<false>(head, x, ldx, M, logits, ld_logits, scratch, stream);
}

void logits_vocab_bf16(const VheadDev& head, const uint16_t* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
                       void* scratch, void* stream) {
    launch_logits_vocab_impl<true>(head, x, ldx, M, logits, ld_logits, scratch, stream);
}

void logits_i8(const WeightDev& head_i8, const float* x, int64_t ldx, int M, float* logits, int64_t ld_logits,
               void* stream) {
    if (head_i8.form.kind != Kind::SignedI8 || !head_i8.codes || !head_i8.scale || !x || !logits || M <= 0 ||
        head_i8.rows <= 0 || head_i8.cols <= 0 || (head_i8.cols % kBlockK) != 0) {
        throw core::DeviceError("iqr::logits_i8: invalid arguments");
    }
    auto& q = queue_for(stream);
    const DevCtx c = make_dev_ctx(head_i8);
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    auto launch_sc_sg = [&](auto sc_tag, auto sg_tag) -> sycl::event {
        constexpr int SC_V = decltype(sc_tag)::value;
        constexpr int SG_V = decltype(sg_tag)::value;
        auto submit_mt = [&](auto mt_tag, int m0, int mc) -> sycl::event {
            constexpr int MT_V = decltype(mt_tag)::value;
            using K_t = LogitsI8Kernel<SC_V, MT_V, SG_V>;
            const size_t groups = static_cast<size_t>((head_i8.rows + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c, x, ldx, m0, mc, logits, ld_logits});
        };
        if (M == 1) return submit_mt(std::integral_constant<int, 1>{}, 0, 1);
        if (M == 2) return submit_mt(std::integral_constant<int, 2>{}, 0, 2);
        if (M <= 4) return submit_mt(std::integral_constant<int, 4>{}, 0, M);
        sycl::event last;
        for (int m0 = 0; m0 < M; m0 += 8) {
            last = submit_mt(std::integral_constant<int, 8>{}, m0, std::min(8, M - m0));
        }
        return last;
    };
    auto launch_sc = [&](auto sc_tag) -> sycl::event {
        if (sg_w == 16) return launch_sc_sg(sc_tag, std::integral_constant<int, 16>{});
        return launch_sc_sg(sc_tag, std::integral_constant<int, 32>{});
    };
    const sycl::event ev =
        (head_i8.form.scale == ScaleKind::U8Group256RowBf16)
            ? launch_sc(std::integral_constant<int, static_cast<int>(ScaleKind::U8Group256RowBf16)>{})
            : launch_sc(std::integral_constant<int, static_cast<int>(ScaleKind::Bf16Group128)>{});
    finish_launch(stream, ev, "iqr_logits_i8");
}

void logits_i8_indexed(const WeightDev& head_i8, const float* x, const int32_t* cand, const int32_t* vocab_map,
                       int n_cand, float* out, void* stream) {
    if (head_i8.form.kind != Kind::SignedI8 || !head_i8.codes || !head_i8.scale || !x || !cand || !out ||
        n_cand <= 0 || head_i8.rows <= 0 || head_i8.cols <= 0 || (head_i8.cols % kBlockK) != 0) {
        throw core::DeviceError("iqr::logits_i8_indexed: invalid arguments");
    }
    auto& q = queue_for(stream);
    const DevCtx c = make_dev_ctx(head_i8);
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    auto launch_sc_sg = [&](auto sc_tag, auto sg_tag) -> sycl::event {
        constexpr int SC_V = decltype(sc_tag)::value;
        constexpr int SG_V = decltype(sg_tag)::value;
        using K_t = LogitsI8IndexedKernel<SC_V, SG_V>;
        const size_t groups = static_cast<size_t>((n_cand + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                              K_t{c, x, cand, vocab_map, static_cast<uint32_t>(n_cand), out});
    };
    auto launch_sc = [&](auto sc_tag) -> sycl::event {
        if (sg_w == 16) return launch_sc_sg(sc_tag, std::integral_constant<int, 16>{});
        return launch_sc_sg(sc_tag, std::integral_constant<int, 32>{});
    };
    const sycl::event ev =
        (head_i8.form.scale == ScaleKind::U8Group256RowBf16)
            ? launch_sc(std::integral_constant<int, static_cast<int>(ScaleKind::U8Group256RowBf16)>{})
            : launch_sc(std::integral_constant<int, static_cast<int>(ScaleKind::Bf16Group128)>{});
    finish_launch(stream, ev, "iqr_logits_i8_indexed");
}

void logits_i8_indexed_multi(const WeightDev& head_i8, const float* x, int64_t ldx, int M, const int32_t* ids,
                             int n_ids, float* y, int64_t ldy, void* stream, void* act_scratch) {
    if (head_i8.form.kind != Kind::SignedI8 || !head_i8.codes || !head_i8.scale || !x || !ids || !y || M <= 0 ||
        n_ids <= 0 || head_i8.rows <= 0 || head_i8.cols <= 0 || (head_i8.cols % kBlockK) != 0) {
        throw core::DeviceError("iqr::logits_i8_indexed_multi: invalid arguments");
    }
    auto& q = queue_for(stream);
    const DevCtx c = make_dev_ctx(head_i8);
    const int sg_w = xe::native_sg_16_or_32(q.get_device());
    if (head_i8.form.is_mix_v2()) {
        if (!act_scratch || head_i8.form.scale != ScaleKind::Bf16Group128) {
            throw core::DeviceError("iqr::logits_i8_indexed_multi: MIX2 v2 requires act_scratch and Bf16Group128");
        }
        auto* scratch_b = static_cast<uint8_t*>(act_scratch);
        int8_t* xq = reinterpret_cast<int8_t*>(scratch_b);
        const size_t xq_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(head_i8.cols));
        float* xs = reinterpret_cast<float*>(scratch_b + xq_bytes);
        had_quant_act_v2_i8(x, ldx, M, head_i8.cols, head_i8.form.fwht_block, head_i8.xform_smooth_inv,
                            head_i8.xform_sign, xq, xs, stream);
        auto launch_v2 = [&](auto sg_tag) -> sycl::event {
            constexpr int SG_V = decltype(sg_tag)::value;
            auto submit_mt = [&](auto mt_tag, int m0, int mc) -> sycl::event {
                constexpr int MT_V = decltype(mt_tag)::value;
                using K_t = LogitsI8IndexedV2Kernel<MT_V, SG_V>;
                const size_t groups = static_cast<size_t>((n_ids + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
                return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                      K_t{c, xq, xs, m0, mc, ids, static_cast<uint32_t>(n_ids), y, ldy});
            };
            if (M == 1) return submit_mt(std::integral_constant<int, 1>{}, 0, 1);
            if (M == 2) return submit_mt(std::integral_constant<int, 2>{}, 0, 2);
            if (M <= 4) return submit_mt(std::integral_constant<int, 4>{}, 0, M);
            sycl::event last;
            for (int m0 = 0; m0 < M; m0 += 8) {
                last = submit_mt(std::integral_constant<int, 8>{}, m0, std::min(8, M - m0));
            }
            return last;
        };
        const sycl::event ev = (sg_w == 16) ? launch_v2(std::integral_constant<int, 16>{})
                                            : launch_v2(std::integral_constant<int, 32>{});
        finish_launch(stream, ev, "iqr_logits_i8_indexed_v2");
        return;
    }
    auto launch_sc_sg = [&](auto sc_tag, auto sg_tag) -> sycl::event {
        constexpr int SC_V = decltype(sc_tag)::value;
        constexpr int SG_V = decltype(sg_tag)::value;
        auto submit_mt = [&](auto mt_tag, int m0, int mc) -> sycl::event {
            constexpr int MT_V = decltype(mt_tag)::value;
            using K_t = LogitsI8IndexedMultiKernel<SC_V, MT_V, SG_V>;
            const size_t groups = static_cast<size_t>((n_ids + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c, x, ldx, m0, mc, ids, static_cast<uint32_t>(n_ids), y, ldy});
        };
        if (M == 1) return submit_mt(std::integral_constant<int, 1>{}, 0, 1);
        if (M == 2) return submit_mt(std::integral_constant<int, 2>{}, 0, 2);
        if (M <= 4) return submit_mt(std::integral_constant<int, 4>{}, 0, M);
        sycl::event last;
        for (int m0 = 0; m0 < M; m0 += 8) {
            last = submit_mt(std::integral_constant<int, 8>{}, m0, std::min(8, M - m0));
        }
        return last;
    };
    auto launch_sc = [&](auto sc_tag) -> sycl::event {
        if (sg_w == 16) return launch_sc_sg(sc_tag, std::integral_constant<int, 16>{});
        return launch_sc_sg(sc_tag, std::integral_constant<int, 32>{});
    };
    const sycl::event ev =
        (head_i8.form.scale == ScaleKind::U8Group256RowBf16)
            ? launch_sc(std::integral_constant<int, static_cast<int>(ScaleKind::U8Group256RowBf16)>{})
            : launch_sc(std::integral_constant<int, static_cast<int>(ScaleKind::Bf16Group128)>{});
    finish_launch(stream, ev, "iqr_logits_i8_indexed_multi");
}

void embed_lookup(const WeightDev& embed_canonical, const int32_t* token_ids, int M, float* out, int64_t ld_out,
                  void* stream) {
    launch_embed_impl<false>(embed_canonical, token_ids, M, out, ld_out, stream);
}

void embed_lookup_bf16(const WeightDev& embed_canonical, const int32_t* token_ids, int M, uint16_t* out,
                       int64_t ld_out, void* stream) {
    launch_embed_impl<true>(embed_canonical, token_ids, M, out, ld_out, stream);
}

}  // namespace strata::kernels::iqr
