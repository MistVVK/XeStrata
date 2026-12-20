// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted radiance's model operations for GPU prefill and draft candidate scoring.
// src/kernels/xe/rad_ops.cpp - shared GPU helper kernels for .rad v2 models and .rad-embedded DFlash2 drafters.

#include "strata/kernels/rad_ops.hpp"

#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "hadamard_device.hpp"
#include "iqr_parts.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_rad_ops
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels::rad_ops {
namespace {

using namespace strata::kernels::iqr;
using namespace strata::kernels::iqr::xe_detail;
namespace xe = strata::kernels::xe;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish_launch(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

inline int pick_fwht_sg(const sycl::device& dev) {
    const auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
    auto has = [&](size_t s) { return std::find(sgs.begin(), sgs.end(), s) != sgs.end(); };
    if (has(16)) return 16;
    if (has(32)) return 32;
    return 64;
}

inline bool device_prefers_sg16(const sycl::device& dev) {
    const auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
    return std::find(sgs.begin(), sgs.end(), size_t{16}) != sgs.end();
}

constexpr float kSqrt128 = 11.313708498984761f;
constexpr float kInvSqrt128 = 0.08838834764831844f;

[[maybe_unused]] inline float eval_fold_scale_dyn(const DevCtx& c, uint32_t r, uint32_t kb) noexcept {
    switch (static_cast<ScaleKind>(c.scale_kind)) {
        case ScaleKind::RowF32: return eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, r, kb);
        case ScaleKind::Bf16Group128: return eval_fold_scale<static_cast<int>(ScaleKind::Bf16Group128)>(c, r, kb);
        case ScaleKind::E4m3Group128TensorF32:
            return eval_fold_scale<static_cast<int>(ScaleKind::E4m3Group128TensorF32)>(c, r, kb);
        case ScaleKind::E4m3Group128RowF32:
            return eval_fold_scale<static_cast<int>(ScaleKind::E4m3Group128RowF32)>(c, r, kb);
        default: return eval_fold_scale<static_cast<int>(ScaleKind::U8Group256RowBf16)>(c, r, kb);
    }
}

[[maybe_unused]] inline float eval_row_scale_dyn(const DevCtx& c, uint32_t r) noexcept {
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        return eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r);
    }
    return 1.0f;
}

[[maybe_unused]] inline int8_t dev_quant_i8(float x) noexcept {
    const float r = sycl::rint(x);
    const float c = sycl::fmin(sycl::fmax(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

inline float dev_e8m0(uint8_t e) noexcept {
    if (e == 0u) return 5.8774717541114375e-39f;   // 2^-127
    if (e == 255u) return 0.0f;
    return sycl::bit_cast<float>(static_cast<uint32_t>(e) << 23);
}

inline float dev_e2m1(uint32_t nib) noexcept {
    constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 15u];
}

// ============================================================================
// 1. Split rows [M, na + nb] -> a [M, na], b [M, nb]
// ============================================================================

struct SplitRowsF32Kernel {
    static constexpr int kWg = 256;
    const float* src;
    float* a;
    float* b;
    int M;
    int64_t na;
    int64_t nb;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t idx = static_cast<int64_t>(it.get_global_linear_id());
        const int64_t stride = na + nb;
        const int64_t total = static_cast<int64_t>(M) * stride;
        if (idx >= total) return;
        const int64_t m = idx / stride;
        const int64_t c = idx - m * stride;
        const float v = src[idx];
        if (c < na) a[m * na + c] = v;
        else b[m * nb + (c - na)] = v;
    }
};

// ============================================================================
// 2. FP16 -> fwht128 + int8 activation quantization
// ============================================================================

template<int SG, bool G256>
struct HadQuantF16GroupKernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const sycl::half* x;
    int64_t ldx;
    int8_t* q;
    float* s;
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
            const int grp = G256 ? 256 : kBlockK;
            const int ngrp = K / grp;
            const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(ngrp);
            if (gid >= total) return;
            const int m = static_cast<int>(gid / ngrp);
            const int g = static_cast<int>(gid - static_cast<int64_t>(m) * ngrp);
            const int base = g * grp;
            const sycl::half* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(base);

            if constexpr (!G256) {
                float v[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = static_cast<float>(xr[base + j * SG + lane]);
                xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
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
                    v0[j] = static_cast<float>(xr[base + j * SG + lane]);
                    v1[j] = static_cast<float>(xr[base + kBlockK + j * SG + lane]);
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

template<int SG>
struct HadQuantF16PerRowKernel {
    static constexpr int kWg = 256;
    static constexpr int kNv = kBlockK / SG;
    static constexpr int kNw = kWg / SG;
    const sycl::half* x;
    int64_t ldx;
    int8_t* q;
    float* s;
    int K;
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
            const sycl::half* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
            float amax = 0.0f;
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = static_cast<float>(xr[base + j * SG + lane]);
                xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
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
            if (it.get_local_id(0) == 0) s[m] = row_max / (127.0f * sycl::sqrt(static_cast<float>(kBlockK)));
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K);
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = static_cast<float>(xr[base + j * SG + lane]);
                xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[base + j * SG + lane] = dev_quant_i8(v[j] * inv);
            }
        }
    }
};

// ============================================================================
// 2b. IQR-V4 -> FP16 dequant + orthonormal FWHT128 -> FP16 (shared prefill)
// ============================================================================

template<int SG, int B>
struct IqrDequantToF16Kernel {
    static constexpr int kWg = 128;
    static constexpr int kWaves = kWg / SG;
    static constexpr int kVPerLane = 32 / SG;
    DevCtx c;
    uint32_t rt0;
    uint32_t n_tiles;
    sycl::half* out;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const uint32_t total = n_tiles * c.nkb;
            const uint32_t uid =
                static_cast<uint32_t>(it.get_group(0)) * static_cast<uint32_t>(kWaves) + static_cast<uint32_t>(sgid);
            if (uid >= total) return;
            const uint32_t local_rt = uid / c.nkb;
            const uint32_t kb = uid - local_rt * c.nkb;
            const uint32_t rt = rt0 + local_rt;
            const uint32_t row_base = rt * 16u;

            float my_sc = 0.0f;
            if (lane < 16) {
                const uint32_t rr = row_base + static_cast<uint32_t>(lane);
                my_sc = kSqrt128 * eval_fold_scale_dyn(c, rr, kb) * eval_row_scale_dyn(c, rr);
            }

            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;
            const size_t k_off = static_cast<size_t>(kb) * kBlockK;

            dispatch_mad24(a24, [&](auto m24_tag) {
                constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
                for (int vi = 0; vi < kVPerLane; ++vi) {
                    const uint32_t vl = static_cast<uint32_t>(lane + vi * SG);
                    const auto raw = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl, true);
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(raw, cw);
                    build_trellis_mids<B>(cw, mw);
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const uint32_t r_loc = static_cast<uint32_t>(15 - q);
                        const float sc = sycl::select_from_group(sg, my_sc, r_loc);
                        sycl::half4 h4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                            const int wv = xe::dp4a(static_cast<int>(h), 0x01010101, -126);
                            h4[e] = static_cast<sycl::half>(static_cast<float>(wv) * sc);
                        }
                        const size_t dst_row = static_cast<size_t>(local_rt) * 16u + static_cast<size_t>(r_loc);
                        *reinterpret_cast<sycl::half4*>(out + dst_row * static_cast<size_t>(c.K) + k_off +
                                                        static_cast<size_t>(vl) * 4u) = h4;
                    }
                }
            });
        }
    }
};

struct IqrDequantI8ToF16Kernel {
    static constexpr int kWg = 256;
    DevCtx c;
    uint32_t row0;
    uint32_t n_rows;
    sycl::half* out;
    float rotation_scale;

    void operator()(sycl::nd_item<1> it) const {
        const uint32_t k4 = c.K >> 2;
        const size_t idx = it.get_global_linear_id();
        const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k4);
        if (idx >= total) return;
        const uint32_t local_r = static_cast<uint32_t>(idx / k4);
        const uint32_t c4 = static_cast<uint32_t>(idx - static_cast<size_t>(local_r) * k4);
        const uint32_t r = row0 + local_r;
        const uint32_t kb = c4 >> 5;
        const float sc = rotation_scale * eval_fold_scale_dyn(c, r, kb) * eval_row_scale_dyn(c, r);
        const uint32_t packed = c.w_u32[static_cast<size_t>(r) * static_cast<size_t>(k4) + static_cast<size_t>(c4)];
        const int8_t b0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t b1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t b2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t b3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
        auto narrow = [&](int8_t code) {
            const float v = static_cast<float>(code) * sc;
            return rotation_scale == 1.0f ? sycl::bit_cast<sycl::half>(f16_gpu::hf_sat(v)) : static_cast<sycl::half>(v);
        };
        const sycl::half4 h4{narrow(b0), narrow(b1), narrow(b2), narrow(b3)};
        *reinterpret_cast<sycl::half4*>(out + idx * 4u) = h4;
    }
};

// Contiguous values per lane give naturally aligned vector loads/stores. Do the low-index butterfly stages
// in registers first, then the high-index stages across lanes, in the same order as the strided implementation.
template<class T, int V>
inline sycl::vec<T, V> load_vec(const T* p) {
    sycl::vec<T, V> v;
    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
    return v;
}

template<class T, int V>
inline void store_vec(T* p, sycl::vec<T, V> v) {
    v.store(0, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p));
}

template<int SG>
inline void store_fwht(const sycl::sub_group& sg, int lane, sycl::vec<float, kBlockK / SG> v, uint16_t* out) {
    constexpr int V = kBlockK / SG;
    float f[V];
#pragma unroll
    for (int j = 0; j < V; ++j) f[j] = v[j];
    xe::hadamard_regs<V>(f);
    xe::hadamard_lanes<SG, V>(sg, lane, f);
    sycl::vec<uint16_t, V> result;
#pragma unroll
    for (int j = 0; j < V; ++j) result[j] = f16_gpu::hf_sat(f[j] * kInvSqrt128);
    store_vec(out, result);
}

template<int SG, class Delta = void>
struct RmsNormFwhtF16Kernel {
    static constexpr int kWg = 256;
    static constexpr int V = kBlockK / SG;
    static constexpr int kNw = kWg / SG;
    static constexpr bool kAdd = !std::is_void_v<Delta>;
    static constexpr int kReg = kAddRmsnormMaxCols / (kWg * V);
    const float* x;
    float* residual;
    const Delta* delta;
    const float* norm_w;
    uint16_t* out;
    float* norm_out;
    int K;
    float eps;
    sycl::local_accessor<float, 1> sred;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const size_t row = it.get_group(0) * static_cast<size_t>(K);
            const int start = sgid * kBlockK + lane * V;
            constexpr int stride = kNw * kBlockK;
            sycl::vec<float, V> rows[kAdd ? kReg : 1];
            float ss = 0.0f;
            auto sum = [&](sycl::vec<float, V> v) {
#pragma unroll
                for (int j = 0; j < V; ++j) ss = sycl::fma(v[j], v[j], ss);
            };
            if constexpr (kAdd) {
#pragma unroll
                for (int r = 0; r < kReg; ++r) {
                    const int i = start + r * stride;
                    if (i < K) {
                        const auto d = load_vec<Delta, V>(delta + row + i);
                        auto v = load_vec<float, V>(x + row + i);
#pragma unroll
                        for (int j = 0; j < V; ++j) {
                            if constexpr (std::is_same_v<Delta, uint16_t>) v[j] += f16_gpu::f32_from_f16(d[j]);
                            else v[j] += d[j];
                        }
                        store_vec(residual + row + i, v);
                        rows[r] = v;
                        sum(v);
                    }
                }
            } else {
                for (int i = start; i < K; i += stride) sum(load_vec<float, V>(x + row + i));
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (lane == 0) sred[static_cast<size_t>(sgid)] = ss;
            sycl::group_barrier(it.get_group());
            float total_ss = 0.0f;
#pragma unroll
            for (int w = 0; w < kNw; ++w) total_ss += sred[static_cast<size_t>(w)];
            const float inv_rms = sycl::rsqrt(total_ss / static_cast<float>(K) + eps);
            auto apply = [&](int i, sycl::vec<float, V> v) {
                v = (v * inv_rms) * load_vec<float, V>(norm_w + i);
                if (norm_out != nullptr) store_vec(norm_out + row + i, v);
                store_fwht<SG>(sg, lane, v, out + row + i);
            };
            if constexpr (kAdd) {
#pragma unroll
                for (int r = 0; r < kReg; ++r) {
                    const int i = start + r * stride;
                    if (i < K) apply(i, rows[r]);
                }
            } else {
                for (int i = start; i < K; i += stride) apply(i, load_vec<float, V>(x + row + i));
            }
        }
    }
};

template<int SG>
struct GatedFwhtF16Kernel {
    static constexpr int kWg = 64;
    static constexpr int V = kBlockK / SG;
    const float* gate;
    const float* up;
    uint16_t* out;
    float* act_out;
    int M, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) + sg.get_group_linear_id();
            if (gid >= static_cast<int64_t>(M) * (K / kBlockK)) return;
            const size_t m = static_cast<size_t>(gid / (K / kBlockK));
            const size_t i = static_cast<size_t>(gid % (K / kBlockK)) * kBlockK + static_cast<size_t>(lane) * V;
            const float* gr = gate + m * (up == nullptr ? 2 * K : K);
            const float* ur = up == nullptr ? gr + K : up + m * K;
            auto g = load_vec<float, V>(gr + i);
            g = (g / (1.0f + sycl::exp(-g))) * load_vec<float, V>(ur + i);
            if (act_out != nullptr) store_vec(act_out + m * K + i, g);
            store_fwht<SG>(sg, lane, g, out + m * K + i);
        }
    }
};

template<int SG, bool SRC_BF16>
struct GatedFwhtF16From16Kernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const uint16_t* gate;
    const uint16_t* up;
    sycl::half* out_f16;
    float* act_out;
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
            const int nblk = K / kBlockK;
            if (gid >= static_cast<int64_t>(M) * static_cast<int64_t>(nblk)) return;
            const int m = static_cast<int>(gid / nblk);
            const int blk = static_cast<int>(gid - static_cast<int64_t>(m) * nblk);
            const int base = blk * kBlockK;
            const uint16_t* gr = gate + static_cast<size_t>(m) * static_cast<size_t>(up == nullptr ? 2 * K : K);
            const uint16_t* ur = up == nullptr ? (gr + static_cast<size_t>(K))
                                               : (up + static_cast<size_t>(m) * static_cast<size_t>(K));
            float* arow = act_out != nullptr ? (act_out + static_cast<size_t>(m) * static_cast<size_t>(K)) : nullptr;
            sycl::half* orow = out_f16 + static_cast<size_t>(m) * static_cast<size_t>(K);
            float v[kNv];
#pragma unroll
            for (int j = 0; j < kNv; ++j) {
                const int idx = base + j * SG + lane;
                const float g = SRC_BF16 ? f32_from_bf16(gr[idx]) : f32_from_f16(gr[idx]);
                const float u = SRC_BF16 ? f32_from_bf16(ur[idx]) : f32_from_f16(ur[idx]);
                const float y = (g / (1.0f + sycl::exp(-g))) * u;
                if (arow != nullptr) arow[idx] = y;
                v[j] = y;
            }
            xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
            for (int j = 0; j < kNv; ++j) {
                const float s = v[j] * kInvSqrt128;
                const float sat = sycl::isnan(s) ? s : sycl::fmin(sycl::fmax(s, -65504.0f), 65504.0f);
                orow[base + j * SG + lane] = static_cast<sycl::half>(sat);
            }
        }
    }
};

template<int SG, bool SRC_F16>
struct FwhtToF16Kernel {
    static constexpr int kWg = 64;
    static constexpr int V = kBlockK / SG;
    const void* x;
    int64_t ldx;
    uint16_t* out;
    int M, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int64_t gid = static_cast<int64_t>(it.get_group(0)) * (kWg / SG) + sg.get_group_linear_id();
            if (gid >= static_cast<int64_t>(M) * (K / kBlockK)) return;
            const size_t m = static_cast<size_t>(gid / (K / kBlockK));
            const size_t i = static_cast<size_t>(gid % (K / kBlockK)) * kBlockK + static_cast<size_t>(lane) * V;
            sycl::vec<float, V> v;
            if constexpr (SRC_F16) {
                const auto h = load_vec<uint16_t, V>(static_cast<const uint16_t*>(x) + m * ldx + i);
#pragma unroll
                for (int j = 0; j < V; ++j) v[j] = f16_gpu::f32_from_f16(h[j]);
            } else {
                v = load_vec<float, V>(static_cast<const float*>(x) + m * ldx + i);
            }
            store_fwht<SG>(sg, lane, v, out + m * K + i);
        }
    }
};

// ============================================================================
// 3. OCP-MXFP4 GEMV, fused SwiGLU GEMV, and FP16 dequant (for .rad DFlash2)
// ============================================================================

[[maybe_unused]] inline uint32_t mxfp4_unpack4_i8x4(uint32_t w16) noexcept {
    constexpr uint8_t kLut[16] = {
        0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u,
        0u, 0xFFu, 0xFEu, 0xFDu, 0xFCu, 0xFAu, 0xF8u, 0xF4u,
    };
    return static_cast<uint32_t>(kLut[w16 & 15u]) |
           (static_cast<uint32_t>(kLut[(w16 >> 4) & 15u]) << 8) |
           (static_cast<uint32_t>(kLut[(w16 >> 8) & 15u]) << 16) |
           (static_cast<uint32_t>(kLut[(w16 >> 12) & 15u]) << 24);
}

[[maybe_unused]] inline uint32_t u2_byte_to_i8x4(uint32_t b) noexcept {
    return (b & 3u) | (((b >> 2) & 3u) << 8) | (((b >> 4) & 3u) << 16) | (((b >> 6) & 3u) << 24);
}

template<int SG>
struct QuantRowsQ8_32Kernel {
    static constexpr int kWg = 128;
    static constexpr int kBlksPerWg = kWg / SG;
    static constexpr int kElemsPerLane = 32 / SG;
    const float* x;
    int64_t ldx;
    int8_t* xq;
    float* xs;
    float* xsum;
    int M, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int nblk = K / 32;
            const int bid = static_cast<int>(it.get_group(0)) * kBlksPerWg + sgid;
            if (bid >= M * nblk) return;
            const int m = bid / nblk;
            const int b = bid - m * nblk;
            const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(b) * 32u;
            int8_t* qr = xq + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u;

            float v[kElemsPerLane];
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < kElemsPerLane; ++j) {
                v[j] = xr[j * SG + lane];
                amax = sycl::fmax(amax, sycl::fabs(v[j]));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            if (lane == 0) xs[static_cast<size_t>(bid)] = sc;

            int lsum = 0;
#pragma unroll
            for (int j = 0; j < kElemsPerLane; ++j) {
                const int8_t qv = dev_quant_i8(v[j] * inv);
                qr[j * SG + lane] = qv;
                lsum += static_cast<int>(qv);
            }
            if (xsum != nullptr) {
                const int bsum = sycl::reduce_over_group(sg, lsum, sycl::plus<int>());
                if (lane == 0) xsum[static_cast<size_t>(bid)] = static_cast<float>(bsum);
            }
        }
    }
};

template<int SG, int MT, bool ADD>
struct Mxfp4GemvQ8Kernel {
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    static constexpr int kBlksPerStep = SG / 4;
    const uint32_t* codes;
    const uint8_t* scales;
    const int8_t* xq;
    const float* xs;
    float* y;
    int64_t ldy;
    int M, N, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int r = static_cast<int>(it.get_group(0)) * kRowsPerWg + sgid;
            if (r >= N) return;
            const int nblk = K / 32;
            const uint32_t* cr = codes + static_cast<size_t>(r) * static_cast<size_t>(K / 8);
            const uint8_t* sr = scales + static_cast<size_t>(r) * static_cast<size_t>(nblk);
            float acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

            const int b_lane = lane >> 2;
            const int q_lane = lane & 3;
            for (int b0 = 0; b0 < nblk; b0 += kBlksPerStep) {
                const int b = b0 + b_lane;
                if (b < nblk) {
                    const float sc_half = 0.5f * dev_e8m0(sr[b]);
                    const uint32_t w4 = cr[static_cast<size_t>(b) * 4u + static_cast<size_t>(q_lane)];
                    const int w_lo = static_cast<int>(mxfp4_unpack4_i8x4(w4 & 0xFFFFu));
                    const int w_hi = static_cast<int>(mxfp4_unpack4_i8x4(w4 >> 16));
                    const size_t k_off = static_cast<size_t>(b) * 32u + static_cast<size_t>(q_lane) * 8u;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const u32x2 xv = *reinterpret_cast<const u32x2*>(
                                xq + static_cast<size_t>(m) * static_cast<size_t>(K) + k_off);
                            const int d = xe::dp4a(w_lo, static_cast<int>(xv[0]),
                                                   xe::dp4a(w_hi, static_cast<int>(xv[1]), 0));
                            const float sx = xs[static_cast<size_t>(m) * static_cast<size_t>(nblk) + static_cast<size_t>(b)];
                            acc[m] = sycl::fma(static_cast<float>(d), sc_half * sx, acc[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) {
                        float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
                        if constexpr (ADD) dst += sum;
                        else dst = sum;
                    }
                }
            }
        }
    }
};

template<int SG, int MT>
struct Mxfp4SwigluGemvQ8Kernel {
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    static constexpr int kBlksPerStep = SG / 4;
    const uint32_t* codes;
    const uint8_t* scales;
    const int8_t* xq;
    const float* xs;
    float* out;
    int64_t ld_out;
    int M, N, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int r = static_cast<int>(it.get_group(0)) * kRowsPerWg + sgid;
            if (r >= N) return;
            const int nblk = K / 32;
            const size_t row_u32 = static_cast<size_t>(K / 8);
            const uint32_t* cg = codes + static_cast<size_t>(r) * row_u32;
            const uint32_t* cu = codes + static_cast<size_t>(r + N) * row_u32;
            const uint8_t* sg_p = scales + static_cast<size_t>(r) * static_cast<size_t>(nblk);
            const uint8_t* su_p = scales + static_cast<size_t>(r + N) * static_cast<size_t>(nblk);
            float ag[MT], au[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                ag[m] = 0.0f;
                au[m] = 0.0f;
            }
            const int b_lane = lane >> 2;
            const int q_lane = lane & 3;
            for (int b0 = 0; b0 < nblk; b0 += kBlksPerStep) {
                const int b = b0 + b_lane;
                if (b < nblk) {
                    const float scg = 0.5f * dev_e8m0(sg_p[b]);
                    const float scu = 0.5f * dev_e8m0(su_p[b]);
                    const size_t coff = static_cast<size_t>(b) * 4u + static_cast<size_t>(q_lane);
                    const uint32_t wg = cg[coff];
                    const uint32_t wu = cu[coff];
                    const int wg_lo = static_cast<int>(mxfp4_unpack4_i8x4(wg & 0xFFFFu));
                    const int wg_hi = static_cast<int>(mxfp4_unpack4_i8x4(wg >> 16));
                    const int wu_lo = static_cast<int>(mxfp4_unpack4_i8x4(wu & 0xFFFFu));
                    const int wu_hi = static_cast<int>(mxfp4_unpack4_i8x4(wu >> 16));
                    const size_t k_off = static_cast<size_t>(b) * 32u + static_cast<size_t>(q_lane) * 8u;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const u32x2 xv = *reinterpret_cast<const u32x2*>(
                                xq + static_cast<size_t>(m) * static_cast<size_t>(K) + k_off);
                            const int dg = xe::dp4a(wg_lo, static_cast<int>(xv[0]),
                                                    xe::dp4a(wg_hi, static_cast<int>(xv[1]), 0));
                            const int du = xe::dp4a(wu_lo, static_cast<int>(xv[0]),
                                                    xe::dp4a(wu_hi, static_cast<int>(xv[1]), 0));
                            const float sx = xs[static_cast<size_t>(m) * static_cast<size_t>(nblk) + static_cast<size_t>(b)];
                            ag[m] = sycl::fma(static_cast<float>(dg), scg * sx, ag[m]);
                            au[m] = sycl::fma(static_cast<float>(du), scu * sx, au[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float g = sycl::reduce_over_group(sg, ag[m], sycl::plus<float>());
                    const float u = sycl::reduce_over_group(sg, au[m], sycl::plus<float>());
                    if (lane == 0) {
                        const float silu = g / (1.0f + sycl::exp(-g));
                        out[static_cast<size_t>(m) * static_cast<size_t>(ld_out) + static_cast<size_t>(r)] = silu * u;
                    }
                }
            }
        }
    }
};

template<int SG, int MT>
struct U2AffineGemvQ8Kernel {
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    static constexpr int kGrpsPerStep = SG / 16;
    const uint8_t* codes;
    const sycl::half* scale_f16;
    const uint8_t* zero_u8;
    const int8_t* xq;
    const float* xs;
    const float* xsum;
    float* logits;
    int64_t ld_logits;
    int M, N, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int r = static_cast<int>(it.get_group(0)) * kRowsPerWg + sgid;
            if (r >= N) return;
            const int ngrp = K / 128;
            const int nsb = K / 32;
            const auto* cr16 = reinterpret_cast<const uint16_t*>(codes + static_cast<size_t>(r) * static_cast<size_t>(K / 4));
            const sycl::half* sr = scale_f16 + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
            const uint8_t* zr = zero_u8 + static_cast<size_t>(r) * static_cast<size_t>(ngrp);

            float acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

            const int g_lane = lane >> 4;
            const int in_g = lane & 15;
            const int sub = in_g >> 2;
            const int q = in_g & 3;
            const bool is_sub0 = (q == 0);
            for (int g0 = 0; g0 < ngrp; g0 += kGrpsPerStep) {
                const int g = g0 + g_lane;
                if (g < ngrp) {
                    const float sc = static_cast<float>(sr[g]);
                    const float zp = static_cast<float>(zr[g]);
                    const uint32_t w16 = cr16[static_cast<size_t>(g) * 16u + static_cast<size_t>(in_g)];
                    const int u_lo = static_cast<int>(u2_byte_to_i8x4(w16 & 0xFFu));
                    const int u_hi = static_cast<int>(u2_byte_to_i8x4(w16 >> 8));
                    const int sb = g * 4 + sub;
                    const size_t k_off = static_cast<size_t>(sb) * 32u + static_cast<size_t>(q) * 8u;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const u32x2 xv = *reinterpret_cast<const u32x2*>(
                                xq + static_cast<size_t>(m) * static_cast<size_t>(K) + k_off);
                            const int d = xe::dp4a(u_lo, static_cast<int>(xv[0]),
                                                   xe::dp4a(u_hi, static_cast<int>(xv[1]), 0));
                            const size_t s_off = static_cast<size_t>(m) * static_cast<size_t>(nsb) + static_cast<size_t>(sb);
                            const float d_adj = is_sub0 ? (static_cast<float>(d) - zp * xsum[s_off]) : static_cast<float>(d);
                            acc[m] = sycl::fma(d_adj, sc * xs[s_off], acc[m]);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) {
                        logits[static_cast<size_t>(m) * static_cast<size_t>(ld_logits) + static_cast<size_t>(r)] = sum;
                    }
                }
            }
        }
    }
};

[[maybe_unused]] inline void mxfp4_unpack8_scaled(uint32_t w4, float sc, float (&wf)[8]) noexcept {
    wf[0] = dev_e2m1(w4 & 15u) * sc;
    wf[1] = dev_e2m1((w4 >> 4) & 15u) * sc;
    wf[2] = dev_e2m1((w4 >> 8) & 15u) * sc;
    wf[3] = dev_e2m1((w4 >> 12) & 15u) * sc;
    wf[4] = dev_e2m1((w4 >> 16) & 15u) * sc;
    wf[5] = dev_e2m1((w4 >> 20) & 15u) * sc;
    wf[6] = dev_e2m1((w4 >> 24) & 15u) * sc;
    wf[7] = dev_e2m1((w4 >> 28) & 15u) * sc;
}

[[maybe_unused]] inline float dot8_f4(const float (&wf)[8], const float* xp) noexcept {
    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp);
    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
    float s = wf[0] * x0[0];
    s = sycl::fma(wf[1], x0[1], s);
    s = sycl::fma(wf[2], x0[2], s);
    s = sycl::fma(wf[3], x0[3], s);
    s = sycl::fma(wf[4], x1[0], s);
    s = sycl::fma(wf[5], x1[1], s);
    s = sycl::fma(wf[6], x1[2], s);
    s = sycl::fma(wf[7], x1[3], s);
    return s;
}

template<int SG, int MT, bool ADD>
struct Mxfp4GemvKernel {
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    static constexpr int kBlksPerStep = SG / 4;
    const uint32_t* codes;
    const uint8_t* scales;
    const float* x;
    int64_t ldx;
    float* y;
    int64_t ldy;
    int M, N, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int r = static_cast<int>(it.get_group(0)) * kRowsPerWg + sgid;
            if (r >= N) return;
            const int nblk = K / 32;
            const uint32_t* cr = codes + static_cast<size_t>(r) * static_cast<size_t>(K / 8);
            const uint8_t* sr = scales + static_cast<size_t>(r) * static_cast<size_t>(nblk);
            float acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

            const int b_lane = lane >> 2;
            const int q_lane = lane & 3;
            for (int b0 = 0; b0 < nblk; b0 += kBlksPerStep) {
                const int b = b0 + b_lane;
                if (b < nblk) {
                    const float sc = dev_e8m0(sr[b]);
                    const uint32_t w4 = cr[static_cast<size_t>(b) * 4u + static_cast<size_t>(q_lane)];
                    float wf[8];
                    mxfp4_unpack8_scaled(w4, sc, wf);
                    const int k0 = b * 32 + q_lane * 8;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const float* xp = x + static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(k0);
                            acc[m] += dot8_f4(wf, xp);
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) {
                        float& dst = y[static_cast<size_t>(m) * static_cast<size_t>(ldy) + static_cast<size_t>(r)];
                        if constexpr (ADD) dst += sum;
                        else dst = sum;
                    }
                }
            }
        }
    }
};

template<int SG, int MT>
struct Mxfp4SwigluGemvKernel {
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    static constexpr int kBlksPerStep = SG / 4;
    const uint32_t* codes;
    const uint8_t* scales;
    const float* x;
    int64_t ldx;
    float* out;
    int64_t ld_out;
    int M, N, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int r = static_cast<int>(it.get_group(0)) * kRowsPerWg + sgid;
            if (r >= N) return;
            const int nblk = K / 32;
            const size_t row_u32 = static_cast<size_t>(K / 8);
            const uint32_t* cg = codes + static_cast<size_t>(r) * row_u32;
            const uint32_t* cu = codes + static_cast<size_t>(r + N) * row_u32;
            const uint8_t* sg_p = scales + static_cast<size_t>(r) * static_cast<size_t>(nblk);
            const uint8_t* su_p = scales + static_cast<size_t>(r + N) * static_cast<size_t>(nblk);
            float ag[MT], au[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                ag[m] = 0.0f;
                au[m] = 0.0f;
            }
            const int b_lane = lane >> 2;
            const int q_lane = lane & 3;
            for (int b0 = 0; b0 < nblk; b0 += kBlksPerStep) {
                const int b = b0 + b_lane;
                if (b < nblk) {
                    const float scg = dev_e8m0(sg_p[b]);
                    const float scu = dev_e8m0(su_p[b]);
                    const size_t coff = static_cast<size_t>(b) * 4u + static_cast<size_t>(q_lane);
                    float wgf[8], wuf[8];
                    mxfp4_unpack8_scaled(cg[coff], scg, wgf);
                    mxfp4_unpack8_scaled(cu[coff], scu, wuf);
                    const int k0 = b * 32 + q_lane * 8;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const float* xp = x + static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(k0);
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp);
                            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                            float sgv = wgf[0] * x0[0];
                            sgv = sycl::fma(wgf[1], x0[1], sgv);
                            sgv = sycl::fma(wgf[2], x0[2], sgv);
                            sgv = sycl::fma(wgf[3], x0[3], sgv);
                            sgv = sycl::fma(wgf[4], x1[0], sgv);
                            sgv = sycl::fma(wgf[5], x1[1], sgv);
                            sgv = sycl::fma(wgf[6], x1[2], sgv);
                            sgv = sycl::fma(wgf[7], x1[3], sgv);
                            ag[m] += sgv;
                            float suv = wuf[0] * x0[0];
                            suv = sycl::fma(wuf[1], x0[1], suv);
                            suv = sycl::fma(wuf[2], x0[2], suv);
                            suv = sycl::fma(wuf[3], x0[3], suv);
                            suv = sycl::fma(wuf[4], x1[0], suv);
                            suv = sycl::fma(wuf[5], x1[1], suv);
                            suv = sycl::fma(wuf[6], x1[2], suv);
                            suv = sycl::fma(wuf[7], x1[3], suv);
                            au[m] += suv;
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float g = sycl::reduce_over_group(sg, ag[m], sycl::plus<float>());
                    const float u = sycl::reduce_over_group(sg, au[m], sycl::plus<float>());
                    if (lane == 0) {
                        const float silu = g / (1.0f + sycl::exp(-g));
                        out[static_cast<size_t>(m) * static_cast<size_t>(ld_out) + static_cast<size_t>(r)] = silu * u;
                    }
                }
            }
        }
    }
};

struct Mxfp4DequantF16Kernel {
    static constexpr int kWg = 256;
    const uint8_t* codes;
    const uint8_t* scales;
    sycl::half* out;
    int64_t total_pairs;
    int64_t K;
    int64_t col0;
    int64_t K_total;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t p = static_cast<int64_t>(it.get_global_linear_id());
        if (p >= total_pairs) return;
        const int64_t half_k = K >> 1;
        const int64_t r = p / half_k;
        const int64_t c2 = p - r * half_k;
        const int64_t src_c2 = (col0 >> 1) + c2;
        const int64_t b = src_c2 >> 4;   // 16 byte-pairs = 32 elements per E8M0 scale
        const float sc = dev_e8m0(scales[r * (K_total >> 5) + b]);
        const uint8_t byte = codes[r * (K_total >> 1) + src_c2];
        out[p * 2] = static_cast<sycl::half>(dev_e2m1(byte & 15u) * sc);
        out[p * 2 + 1] = static_cast<sycl::half>(dev_e2m1(byte >> 4) * sc);
    }
};

struct F32ToF16SliceKernel {
    static constexpr int kWg = 256;
    const float* src;
    int64_t lds;
    int64_t col0;
    int64_t cols;
    int64_t total;
    sycl::half* dst;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = static_cast<int64_t>(it.get_global_linear_id());
        if (i >= total) return;
        const int64_t r = i / cols;
        const int64_t c = i - r * cols;
        dst[i] = static_cast<sycl::half>(src[r * lds + col0 + c]);
    }
};

struct QuantRowsI8_512Kernel {
    static constexpr int kWg = 128;   // 1 work-group per 512-element block (4 values per lane)
    const float* x;
    int8_t* q;
    float* scales;
    int n_blocks_per_row;
    int cols;

    void operator()(sycl::nd_item<1> it) const {
        const int blk = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = blk / n_blocks_per_row;
        const int b = blk - row * n_blocks_per_row;
        const int base = row * cols + b * 512 + tid * 4;
        const float v0 = x[base];
        const float v1 = x[base + 1];
        const float v2 = x[base + 2];
        const float v3 = x[base + 3];
        float amax = sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                sycl::fmax(sycl::fabs(v2), sycl::fabs(v3)));
        amax = sycl::reduce_over_group(it.get_group(), amax, sycl::maximum<float>());
        const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        if (tid == 0) scales[blk] = sc;
        auto qbyte = [&](float v) -> int8_t {
            const float r = sycl::round(v * inv);
            return static_cast<int8_t>(sycl::clamp(r, -127.0f, 127.0f));
        };
        q[base] = qbyte(v0);
        q[base + 1] = qbyte(v1);
        q[base + 2] = qbyte(v2);
        q[base + 3] = qbyte(v3);
    }
};

struct DequantRowsI8_512Kernel {
    static constexpr int kWg = 256;
    const int8_t* q;
    const float* scales;
    float* x;
    int64_t total;

    void operator()(sycl::nd_item<1> it) const {
        const int64_t i = static_cast<int64_t>(it.get_global_linear_id());
        if (i >= total) return;
        x[i] = static_cast<float>(q[i]) * scales[i >> 9];
    }
};

// ============================================================================
// 4. 2-bit asymmetric affine GEMV (dflash.draft_head.weight, group=128)
// ============================================================================

[[maybe_unused]] inline void u2_unpack8_affine(uint32_t w16, float zp, float sc, float (&wf)[8]) noexcept {
    wf[0] = (static_cast<float>(w16 & 3u) - zp) * sc;
    wf[1] = (static_cast<float>((w16 >> 2) & 3u) - zp) * sc;
    wf[2] = (static_cast<float>((w16 >> 4) & 3u) - zp) * sc;
    wf[3] = (static_cast<float>((w16 >> 6) & 3u) - zp) * sc;
    wf[4] = (static_cast<float>((w16 >> 8) & 3u) - zp) * sc;
    wf[5] = (static_cast<float>((w16 >> 10) & 3u) - zp) * sc;
    wf[6] = (static_cast<float>((w16 >> 12) & 3u) - zp) * sc;
    wf[7] = (static_cast<float>((w16 >> 14) & 3u) - zp) * sc;
}

template<int SG, int MT>
struct U2AffineGemvKernel {
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    const uint8_t* codes;
    const sycl::half* scale_f16;
    const uint8_t* zero_u8;
    const float* x;
    int64_t ldx;
    float* logits;
    int64_t ld_logits;
    int M, N, K;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (SG == 16 && STRATA_DEVICE_NOT_INTEL) {
            (void) it;
        } else {
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int r = static_cast<int>(it.get_group(0)) * kRowsPerWg + sgid;
            if (r >= N) return;
            const int ngrp = K / 128;
            const uint8_t* cr = codes + static_cast<size_t>(r) * static_cast<size_t>(K / 4);
            const sycl::half* sr = scale_f16 + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
            const uint8_t* zr = zero_u8 + static_cast<size_t>(r) * static_cast<size_t>(ngrp);

            float acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

            if constexpr (SG == 16) {
                // 16 lanes x 2 bytes (uint16_t = 8 packed u2 codes) = 128 weights = 1 exact group per step.
                const auto* cr16 = reinterpret_cast<const uint16_t*>(cr);
                for (int g = 0; g < ngrp; ++g) {
                    const float sc = static_cast<float>(sr[g]);
                    const float zp = static_cast<float>(zr[g]);
                    const uint32_t w16 = cr16[static_cast<size_t>(g) * 16u + static_cast<size_t>(lane)];
                    float wf[8];
                    u2_unpack8_affine(w16, zp, sc, wf);
                    const int k0 = g * 128 + lane * 8;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < M) {
                            const float* xp = x + static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(k0);
                            acc[m] += dot8_f4(wf, xp);
                        }
                    }
                }
            } else {
                // 32 lanes x 4 bytes (uint32_t = 16 packed u2 codes) = 512 weights = 4 groups per step, coalesced 128B.
                const auto* cr32 = reinterpret_cast<const uint32_t*>(cr);
                const int g_sub = lane >> 3;
                const int q_sub = lane & 7;
                for (int g0 = 0; g0 < ngrp; g0 += 4) {
                    const int g = g0 + g_sub;
                    if (g < ngrp) {
                        const float sc = static_cast<float>(sr[g]);
                        const float zp = static_cast<float>(zr[g]);
                        const uint32_t w32 = cr32[static_cast<size_t>(g) * 8u + static_cast<size_t>(q_sub)];
                        float wf_lo[8], wf_hi[8];
                        u2_unpack8_affine(w32 & 0xFFFFu, zp, sc, wf_lo);
                        u2_unpack8_affine(w32 >> 16, zp, sc, wf_hi);
                        const int k0 = g * 128 + q_sub * 16;
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < M) {
                                const float* xp =
                                    x + static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(k0);
                                acc[m] += dot8_f4(wf_lo, xp) + dot8_f4(wf_hi, xp + 8);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) {
                        logits[static_cast<size_t>(m) * static_cast<size_t>(ld_logits) + static_cast<size_t>(r)] = sum;
                    }
                }
            }
        }
    }
};

// ============================================================================
// 5. Top-32 selection (2-pass block reduction matching df2_topk semantics)
// ============================================================================

inline void insert_top32(float (&v)[32], int32_t (&id)[32], float cand_v, int32_t cand_id) noexcept {
    if (cand_v < v[31] || (cand_v == v[31] && cand_id >= id[31])) return;
    int pos = 31;
    while (pos > 0 && (cand_v > v[pos - 1] || (cand_v == v[pos - 1] && cand_id < id[pos - 1]))) {
        v[pos] = v[pos - 1];
        id[pos] = id[pos - 1];
        --pos;
    }
    v[pos] = cand_v;
    id[pos] = cand_id;
}

struct Topk32Pass1Kernel {
    static constexpr int kWg = 128;
    const float* logits;
    int n;
    int blocks;
    uint32_t* scratch;
    sycl::local_accessor<float, 1> sv;
    sycl::local_accessor<int32_t, 1> si;

    void operator()(sycl::nd_item<2> it) const {
        const int row = static_cast<int>(it.get_group(0));
        const int blk = static_cast<int>(it.get_group(1));
        const int tid = static_cast<int>(it.get_local_id(1));
        const int chunk = (n + blocks - 1) / blocks;
        const int lo = blk * chunk;
        const int hi = lo + chunk < n ? lo + chunk : n;
        const float* lr = logits + static_cast<size_t>(row) * static_cast<size_t>(n);

        // Each thread keeps local top-2 (256 candidates per block > 32, fast iterative selection in SLM).
        float bv0 = -INFINITY, bv1 = -INFINITY;
        int32_t bi0 = std::numeric_limits<int32_t>::max(), bi1 = std::numeric_limits<int32_t>::max();
        for (int i = lo + tid; i < hi; i += kWg) {
            const float x = lr[i];
            if (x > bv0 || (x == bv0 && i < bi0)) {
                bv1 = bv0;
                bi1 = bi0;
                bv0 = x;
                bi0 = i;
            } else if (x > bv1 || (x == bv1 && i < bi1)) {
                bv1 = x;
                bi1 = i;
            }
        }
        sv[static_cast<size_t>(tid)] = bv0;
        si[static_cast<size_t>(tid)] = bi0;
        sv[static_cast<size_t>(tid) + static_cast<size_t>(kWg)] = bv1;
        si[static_cast<size_t>(tid) + static_cast<size_t>(kWg)] = bi1;
        sycl::group_barrier(it.get_group());

        if (tid == 0) {
            float top_v[32];
            int32_t top_i[32];
            for (int k = 0; k < 32; ++k) {
                top_v[k] = -INFINITY;
                top_i[k] = std::numeric_limits<int32_t>::max();
            }
            for (int j = 0; j < 2 * kWg; ++j) insert_top32(top_v, top_i, sv[static_cast<size_t>(j)], si[static_cast<size_t>(j)]);
            uint32_t* dst = scratch + (static_cast<size_t>(row) * static_cast<size_t>(blocks) + static_cast<size_t>(blk)) * 64u;
            for (int k = 0; k < 32; ++k) {
                dst[2 * k + 0] = sycl::bit_cast<uint32_t>(top_v[k]);
                dst[2 * k + 1] = static_cast<uint32_t>(top_i[k]);
            }
        }
    }
};

struct Topk32Pass2Kernel {
    const uint32_t* scratch;
    int blocks;
    float* val32;
    int32_t* tok32;

    void operator()(sycl::nd_item<1> it) const {
        const int row = static_cast<int>(it.get_group(0));
        if (it.get_local_id(0) != 0) return;
        float top_v[32];
        int32_t top_i[32];
        for (int k = 0; k < 32; ++k) {
            top_v[k] = -INFINITY;
            top_i[k] = std::numeric_limits<int32_t>::max();
        }
        const uint32_t* src = scratch + static_cast<size_t>(row) * static_cast<size_t>(blocks) * 64u;
        for (int b = 0; b < blocks; ++b) {
            for (int k = 0; k < 32; ++k) {
                const float v = sycl::bit_cast<float>(src[(static_cast<size_t>(b) * 32u + static_cast<size_t>(k)) * 2u]);
                const int32_t id = static_cast<int32_t>(src[(static_cast<size_t>(b) * 32u + static_cast<size_t>(k)) * 2u + 1u]);
                insert_top32(top_v, top_i, v, id);
            }
        }
        for (int k = 0; k < 32; ++k) {
            val32[static_cast<size_t>(row) * 32u + static_cast<size_t>(k)] = top_v[k];
            tok32[static_cast<size_t>(row) * 32u + static_cast<size_t>(k)] = top_i[k];
        }
    }
};

// ============================================================================
// 6. Exact target-head rescore of top-32 candidates -> sorted top-16
// ============================================================================

template<int SG>
struct VocabQuant16RadKernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const float* x;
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
                v[j] = x[static_cast<size_t>(m) * static_cast<size_t>(ldx) + static_cast<size_t>(base + j * SG + lane)];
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

struct VheadRescoreClass {
    DevCtx c{};
    uint32_t bits = 0;
};

struct VheadRescoreArg {
    VheadRescoreClass cls[kMaxVheadClasses]{};
    uint32_t n_classes = 0;
    uint32_t n_vocab = 0;
    uint32_t K = 0;
    uint32_t nkb = 0;
};

template<int B>
inline float eval_vhead_single_row(const sycl::sub_group& sg, int lane, const DevCtx& c, uint32_t row,
                                   const int8_t* xh_row, const int8_t* xl_row, const float* xs_row,
                                   uint32_t nkb) noexcept {
    const uint32_t rt = row >> 4;
    const int q = 15 - static_cast<int>(row & 15u);
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    float acc = 0.0f;
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const RawUnit<B, true> u = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
        uint32_t cw[4][RawUnit<B, true>::NW];
        uint32_t mw[4][RawUnit<B, true>::NW];
        build_trellis_columns<B>(u, cw);
        build_trellis_mids<B>(cw, mw);
        const size_t xoff = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
        const uint32_t xhv = *reinterpret_cast<const uint32_t*>(xh_row + xoff);
        const uint32_t xlv = *reinterpret_cast<const uint32_t*>(xl_row + xoff);
        const int xh_sum = xe::dp4a(static_cast<int>(xhv), 0x7E7E7E7E, 0);
        const int xl_sum = xe::dp4a(static_cast<int>(xlv), 0x7E7E7E7E, 0);
        int dhi = -xh_sum;
        int dlo = -xl_sum;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t hv = mad_hash(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
            dhi = xe::dp4a(static_cast<int>(hv), static_cast<int>(splat_byte(xhv, static_cast<uint32_t>(e))), dhi);
            dlo = xe::dp4a(static_cast<int>(hv), static_cast<int>(splat_byte(xlv, static_cast<uint32_t>(e))), dlo);
        }
        const int d = (dhi << 7) + dlo;
        const float cf = eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row, kb);
        acc = sycl::fma(static_cast<float>(d), cf * xs_row[kb], acc);
    }
    const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    return sum * static_cast<const float*>(c.scale)[row];
}

// Parallel rescore: 1 sub-group of 32 per (row m, candidate ci) = M * 32 concurrent sub-groups (M * 8 WGs of 128).
struct VheadRescoreEvalKernel {
    static constexpr int kWg = 128;
    VheadRescoreArg h;
    const int32_t* vrow;
    const int8_t* xh;
    const int8_t* xl;
    const float* xs;
    const int32_t* cand32;
    float* cand_scores;
    int M;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int task = static_cast<int>(it.get_group(0)) * 4 + sgid;
        if (task >= M * kRadDraftTopCands) return;
        const int m = task / kRadDraftTopCands;
        const int ci = task - m * kRadDraftTopCands;
        const int32_t tok = cand32[static_cast<size_t>(m) * kRadDraftTopCands + static_cast<size_t>(ci)];
        float score = -INFINITY;
        if (tok >= 0 && static_cast<uint32_t>(tok) < h.n_vocab) {
            const uint32_t vr = static_cast<uint32_t>(vrow[tok]);
            const uint32_t bits = (vr >> 28) & 0xFu;
            const uint32_t row = vr & 0x0FFFFFFFu;
            int found = -1;
            for (uint32_t k = 0; k < h.n_classes; ++k) {
                if (h.cls[k].bits == bits) {
                    found = static_cast<int>(k);
                    break;
                }
            }
            if (found >= 0 && row < h.cls[found].c.N) {
                const DevCtx& c = h.cls[found].c;
                const int8_t* xh_row = xh + static_cast<size_t>(m) * static_cast<size_t>(h.K);
                const int8_t* xl_row = xl + static_cast<size_t>(m) * static_cast<size_t>(h.K);
                const float* xs_row = xs + static_cast<size_t>(m) * static_cast<size_t>(h.nkb);
                switch (bits) {
                    case 2u: score = eval_vhead_single_row<2>(sg, lane, c, row, xh_row, xl_row, xs_row, h.nkb); break;
                    case 3u: score = eval_vhead_single_row<3>(sg, lane, c, row, xh_row, xl_row, xs_row, h.nkb); break;
                    case 4u: score = eval_vhead_single_row<4>(sg, lane, c, row, xh_row, xl_row, xs_row, h.nkb); break;
                    case 5u: score = eval_vhead_single_row<5>(sg, lane, c, row, xh_row, xl_row, xs_row, h.nkb); break;
                    case 6u: score = eval_vhead_single_row<6>(sg, lane, c, row, xh_row, xl_row, xs_row, h.nkb); break;
                    case 7u: score = eval_vhead_single_row<7>(sg, lane, c, row, xh_row, xl_row, xs_row, h.nkb); break;
                    default: break;
                }
            }
        }
        if (lane == 0) cand_scores[static_cast<size_t>(task)] = score;
    }
};

template<int SC>
struct I8HeadRescoreEvalKernel {
    static constexpr int kWg = 128;
    DevCtx c;
    const float* x;
    int64_t ldx;
    const int32_t* cand32;
    float* cand_scores;
    int M;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int task = static_cast<int>(it.get_group(0)) * 4 + sgid;
        if (task >= M * kRadDraftTopCands) return;
        const int m = task / kRadDraftTopCands;
        const int ci = task - m * kRadDraftTopCands;
        const float* xr = x + static_cast<size_t>(m) * static_cast<size_t>(ldx);
        const int32_t tok = cand32[static_cast<size_t>(m) * kRadDraftTopCands + static_cast<size_t>(ci)];
        constexpr bool kG256 = (SC == static_cast<int>(ScaleKind::U8Group256RowBf16));
        const uint32_t grp = kG256 ? 256u : 128u;
        const uint32_t ngrp = c.K / grp;
        float score = -INFINITY;
        if (tok >= 0 && static_cast<uint32_t>(tok) < c.N) {
            const uint32_t r = static_cast<uint32_t>(tok);
            const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r) * static_cast<size_t>(c.K);
            const float r_s2 = kG256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]) : 1.0f;
            float acc = 0.0f;
            for (uint32_t g = 0; g < ngrp; ++g) {
                float sub = 0.0f;
                const uint32_t k0 = g * grp;
                for (uint32_t i = static_cast<uint32_t>(lane); i < grp; i += 32u) {
                    sub = sycl::fma(xr[k0 + i], static_cast<float>(w8[k0 + i]), sub);
                }
                const float ws =
                    kG256
                        ? (static_cast<float>(static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * ngrp + g]) *
                           r_s2)
                        : dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * ngrp + g]);
                acc = sycl::fma(sub, ws, acc);
            }
            score = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        }
        if (lane == 0) cand_scores[static_cast<size_t>(task)] = score;
    }
};

struct RescoreSortTop16Kernel {
    const float* cand_scores;
    const int32_t* cand32;
    float* val16;
    int32_t* tok16;

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (it.get_local_id(0) != 0) return;
        const float* sm = cand_scores + static_cast<size_t>(m) * kRadDraftTopCands;
        const int32_t* cm = cand32 + static_cast<size_t>(m) * kRadDraftTopCands;
        float bv[16];
        int32_t bt[16];
        for (int k = 0; k < 16; ++k) {
            bv[k] = -INFINITY;
            bt[k] = std::numeric_limits<int32_t>::max();
        }
        for (int ci = 0; ci < kRadDraftTopCands; ++ci) {
            const float v = sm[ci];
            const int32_t t = cm[ci];
            if (v < bv[15] || (v == bv[15] && t >= bt[15])) continue;
            int pos = 15;
            while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && t < bt[pos - 1]))) {
                bv[pos] = bv[pos - 1];
                bt[pos] = bt[pos - 1];
                --pos;
            }
            bv[pos] = v;
            bt[pos] = t;
        }
        for (int k = 0; k < 16; ++k) {
            val16[static_cast<size_t>(m) * 16u + static_cast<size_t>(k)] = bv[k];
            tok16[static_cast<size_t>(m) * 16u + static_cast<size_t>(k)] = bt[k];
        }
    }
};

}  // namespace

void split_rows_f32(const float* src, float* a, float* b, int M, int64_t na, int64_t nb, void* stream) {
    if (M <= 0 || na <= 0 || nb <= 0 || !src || !a || !b) return;
    auto& q = queue_for(stream);
    const int64_t total = static_cast<int64_t>(M) * (na + nb);
    const size_t groups = static_cast<size_t>((total + SplitRowsF32Kernel::kWg - 1) / SplitRowsF32Kernel::kWg);
    auto ev = q.parallel_for(sycl::nd_range<1>(groups * SplitRowsF32Kernel::kWg, SplitRowsF32Kernel::kWg),
                             SplitRowsF32Kernel{src, a, b, M, na, nb});
    finish_launch(stream, ev, "rad_split_rows_f32");
}

void had_quant_act_i8_f16(const uint16_t* x_f16, int64_t ldx, int M, int K, int8_t* q_out, float* s_out,
                          iqr::ActScaleMode mode, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || !x_f16 || !q_out || !s_out) {
        throw core::DeviceError("rad_ops::had_quant_act_i8_f16: invalid arguments");
    }
    if (mode == ActScaleMode::Group256 && (K % 256) != 0) {
        throw core::DeviceError("rad_ops::had_quant_act_i8_f16: Group256 requires K % 256 == 0");
    }
    auto& q = queue_for(stream);
    const auto* xh = reinterpret_cast<const sycl::half*>(x_f16);
    const int sg = pick_fwht_sg(q.get_device());
    sycl::event ev;
    if (mode == ActScaleMode::PerRow) {
        auto go = [&](auto sg_tag) {
            constexpr int S = decltype(sg_tag)::value;
            using K_t = HadQuantF16PerRowKernel<S>;
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(sycl::range<1>(K_t::kNw), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * K_t::kWg, K_t::kWg),
                               K_t{xh, ldx, q_out, s_out, K, smax});
            });
        };
        if (sg == 16) ev = go(std::integral_constant<int, 16>{});
        else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
        else ev = go(std::integral_constant<int, 32>{});
    } else {
        const bool g256 = (mode == ActScaleMode::Group256);
        const int64_t ngrp = K / (g256 ? 256 : kBlockK);
        const int64_t total = static_cast<int64_t>(M) * ngrp;
        auto go = [&](auto sg_tag, auto g256_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr bool G = decltype(g256_tag)::value;
            using K_t = HadQuantF16GroupKernel<S, G>;
            constexpr int64_t per_wg = K_t::kWg / S;
            const size_t groups = static_cast<size_t>((total + per_wg - 1) / per_wg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{xh, ldx, q_out, s_out, M, K});
        };
        if (!g256) {
            if (sg == 16) ev = go(std::integral_constant<int, 16>{}, std::false_type{});
            else if (sg == 64) ev = go(std::integral_constant<int, 64>{}, std::false_type{});
            else ev = go(std::integral_constant<int, 32>{}, std::false_type{});
        } else {
            if (sg == 16) ev = go(std::integral_constant<int, 16>{}, std::true_type{});
            else if (sg == 64) ev = go(std::integral_constant<int, 64>{}, std::true_type{});
            else ev = go(std::integral_constant<int, 32>{}, std::true_type{});
        }
    }
    finish_launch(stream, ev, "rad_had_quant_act_i8_f16");
}

void iqr_dequant_f16(const iqr::WeightDev& w, int64_t row0, int64_t n_rows, uint16_t* out_f16, void* stream,
                     bool unrotated) {
    if ((unrotated && (w.form.kind != Kind::SignedI8 || w.form.rotated)) || row0 < 0 || n_rows <= 0 || row0 + n_rows > w.rows || w.cols <= 0 || (w.cols % kBlockK) != 0 || !w.codes ||
        !out_f16) {
        throw core::DeviceError("rad_ops::iqr_dequant_f16: invalid arguments");
    }
    auto& q = queue_for(stream);
    const DevCtx c = make_dev_ctx(w);
    auto* oh = reinterpret_cast<sycl::half*>(out_f16);
    sycl::event ev;
    if (w.form.kind == Kind::SignedI8) {
        const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(w.cols >> 2);
        const size_t groups = (total + IqrDequantI8ToF16Kernel::kWg - 1u) / IqrDequantI8ToF16Kernel::kWg;
        ev = q.parallel_for(sycl::nd_range<1>(groups * IqrDequantI8ToF16Kernel::kWg, IqrDequantI8ToF16Kernel::kWg),
                            IqrDequantI8ToF16Kernel{c, static_cast<uint32_t>(row0), static_cast<uint32_t>(n_rows),
                                                 oh, unrotated ? 1.0f : kSqrt128});
        finish_launch(stream, ev, "rad_iqr_dequant_f16");
        return;
    }
    if (w.form.kind != Kind::TrellisMad || w.form.bits < 2 || w.form.bits > 7 || (row0 % 16) != 0 ||
        (n_rows % 16) != 0) {
        throw core::DeviceError("rad_ops::iqr_dequant_f16: unsupported encoding or unaligned slice");
    }
    const uint32_t rt0 = static_cast<uint32_t>(row0 / 16);
    const uint32_t n_tiles = static_cast<uint32_t>(n_rows / 16);
    const size_t total = static_cast<size_t>(n_tiles) * static_cast<size_t>(c.nkb);
    const bool sg16 = device_prefers_sg16(q.get_device());
    auto launch = [&](auto sg_tag, auto b_tag) {
        constexpr int S = decltype(sg_tag)::value;
        constexpr int B = decltype(b_tag)::value;
        using K_t = IqrDequantToF16Kernel<S, B>;
        const size_t groups = (total + static_cast<size_t>(K_t::kWaves) - 1u) / static_cast<size_t>(K_t::kWaves);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{c, rt0, n_tiles, oh});
    };
    auto dispatch_b = [&](auto sg_tag) {
        switch (w.form.bits) {
            case 2: return launch(sg_tag, std::integral_constant<int, 2>{});
            case 3: return launch(sg_tag, std::integral_constant<int, 3>{});
            case 4: return launch(sg_tag, std::integral_constant<int, 4>{});
            case 5: return launch(sg_tag, std::integral_constant<int, 5>{});
            case 6: return launch(sg_tag, std::integral_constant<int, 6>{});
            default: return launch(sg_tag, std::integral_constant<int, 7>{});
        }
    };
    ev = sg16 ? dispatch_b(std::integral_constant<int, 16>{}) : dispatch_b(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "rad_iqr_dequant_f16");
}

namespace {
template<class Delta>
void norm_fwht(const float* x, float* residual, const Delta* delta, const float* norm_w, int M, int K, float eps,
               uint16_t* out, float* norm_out, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || !x || !norm_w || !out)
        throw core::DeviceError("rad_ops: invalid RMSNorm/FWHT arguments");
    auto& q = queue_for(stream);
    const int sg = pick_fwht_sg(q.get_device());
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = RmsNormFwhtF16Kernel<S, Delta>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sred(sycl::range<1>(K_t::kNw), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * K_t::kWg, K_t::kWg),
                           K_t{x, residual, delta, norm_w, out, norm_out, K, eps, sred});
        });
    };
    sycl::event ev;
    if (sg == 16) ev = go(std::integral_constant<int, 16>{});
    else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
    else ev = go(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "rad_rmsnorm_fwht_f16");
}
}  // namespace

void rmsnorm_fwht_f16(const float* x, const float* norm_w, int M, int K, float eps, uint16_t* out_f16, float* norm_out,
                      void* stream) {
    norm_fwht<void>(x, nullptr, nullptr, norm_w, M, K, eps, out_f16, norm_out, stream);
}

void add_rmsnorm_fwht_f16(prefill::ActView residual, prefill::ActView delta, const float* norm_w, float eps,
                          prefill::ActView out, float* norm_out, void* stream) {
    using namespace prefill;
    out.require_rot(RotState::RadFwht128Orthonormal, kBlockK);
    if (residual.cols > kAddRmsnormMaxCols || residual.ld_elems != residual.cols ||
        delta.ld_elems != residual.cols || out.ld_elems != residual.cols || residual.rows != delta.rows ||
        residual.rows != out.rows || residual.cols != delta.cols || residual.cols != out.cols ||
        !residual.valid() || !delta.valid() || !out.valid())
        throw core::DeviceError("rad_ops::add_rmsnorm_fwht_f16: incompatible views");
    auto* x = residual.as_f32();
    const int m = static_cast<int>(residual.rows), k = static_cast<int>(residual.cols);
    if (delta.dtype == ActDtype::FP16) norm_fwht(x, x, delta.as_f16(), norm_w, m, k, eps, out.as_f16(), norm_out, stream);
    else norm_fwht(x, x, delta.as_f32(), norm_w, m, k, eps, out.as_f16(), norm_out, stream);
}

void gated_fwht_f16(const float* gate, const float* up, int M, int K, uint16_t* out_f16, float* act_out, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || !gate || !out_f16) {
        throw core::DeviceError("rad_ops::gated_fwht_f16: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int sg = pick_fwht_sg(q.get_device());
    const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(K / kBlockK);
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = GatedFwhtF16Kernel<S>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((total + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{gate, up, out_f16, act_out, M, K});
    };
    sycl::event ev;
    if (sg == 16) ev = go(std::integral_constant<int, 16>{});
    else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
    else ev = go(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "rad_gated_fwht_f16");
}

void gated_fwht_f16_from_16(const uint16_t* gate, const uint16_t* up, bool bf16, int M, int K, uint16_t* out_f16,
                            float* act_out, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || !gate || !out_f16) {
        throw core::DeviceError("rad_ops::gated_fwht_f16_from_16: invalid arguments");
    }
    auto& q = queue_for(stream);
    auto* oh = reinterpret_cast<sycl::half*>(out_f16);
    const int sg = pick_fwht_sg(q.get_device());
    const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(K / kBlockK);
    auto go = [&](auto sg_tag, auto bf_tag) {
        constexpr int S = decltype(sg_tag)::value;
        constexpr bool BF = decltype(bf_tag)::value;
        using K_t = GatedFwhtF16From16Kernel<S, BF>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((total + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{gate, up, oh, act_out, M, K});
    };
    sycl::event ev;
    if (bf16) {
        if (sg == 16) ev = go(std::integral_constant<int, 16>{}, std::true_type{});
        else if (sg == 64) ev = go(std::integral_constant<int, 64>{}, std::true_type{});
        else ev = go(std::integral_constant<int, 32>{}, std::true_type{});
    } else {
        if (sg == 16) ev = go(std::integral_constant<int, 16>{}, std::false_type{});
        else if (sg == 64) ev = go(std::integral_constant<int, 64>{}, std::false_type{});
        else ev = go(std::integral_constant<int, 32>{}, std::false_type{});
    }
    finish_launch(stream, ev, "rad_gated_fwht_f16_from_16");
}

void fwht_f16_from_f32(const float* x, int64_t ldx, int M, int K, uint16_t* out_f16, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || ldx < K || !x || !out_f16) {
        throw core::DeviceError("rad_ops::fwht_f16_from_f32: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int sg = pick_fwht_sg(q.get_device());
    const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(K / kBlockK);
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = FwhtToF16Kernel<S, false>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((total + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{x, ldx, out_f16, M, K});
    };
    sycl::event ev;
    if (sg == 16) ev = go(std::integral_constant<int, 16>{});
    else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
    else ev = go(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "rad_fwht_f16_from_f32");
}

void fwht_f16_from_f16(const uint16_t* x_f16, int64_t ldx, int M, int K, uint16_t* out_f16, void* stream) {
    if (M <= 0 || K <= 0 || (K % kBlockK) != 0 || ldx < K || !x_f16 || !out_f16) {
        throw core::DeviceError("rad_ops::fwht_f16_from_f16: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int sg = pick_fwht_sg(q.get_device());
    const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(K / kBlockK);
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = FwhtToF16Kernel<S, true>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((total + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{x_f16, ldx, out_f16, M, K});
    };
    sycl::event ev;
    if (sg == 16) ev = go(std::integral_constant<int, 16>{});
    else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
    else ev = go(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "rad_fwht_f16_from_f16");
}

void quant_rows_q8_32(const float* x, int64_t ldx, int M, int K, int8_t* xq, float* xs, float* xsum, void* stream) {
    if (M <= 0 || K <= 0 || (K % 32) != 0 || ldx < K || !x || !xq || !xs) {
        throw core::DeviceError("rad_ops::quant_rows_q8_32: invalid arguments");
    }
    auto& q = queue_for(stream);
    const size_t total_blk = static_cast<size_t>(M) * static_cast<size_t>(K / 32);
    const bool sg16 = device_prefers_sg16(q.get_device());
    auto launch = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = QuantRowsQ8_32Kernel<S>;
        const size_t groups = (total_blk + static_cast<size_t>(K_t::kBlksPerWg) - 1u) / static_cast<size_t>(K_t::kBlksPerWg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{x, ldx, xq, xs, xsum, M, K});
    };
    auto ev = sg16 ? launch(std::integral_constant<int, 16>{}) : launch(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "rad_quant_rows_q8_32");
}

void mxfp4_gemv_q8(const uint8_t* codes, const uint8_t* scales, const int8_t* xq, const float* xs, float* y,
                   int64_t ldy, int M, int N, int K, void* stream, bool add) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || !codes || !scales || !xq || !xs || !y) {
        throw core::DeviceError("rad_ops::mxfp4_gemv_q8: invalid arguments");
    }
    auto& q = queue_for(stream);
    const auto* c32 = reinterpret_cast<const uint32_t*>(codes);
    const bool sg16 = device_prefers_sg16(q.get_device());
    const int nblk = K / 32;
    auto run_chunk = [&](int m0, int nm) {
        const int8_t* xqm = xq + static_cast<size_t>(m0) * static_cast<size_t>(K);
        const float* xsm = xs + static_cast<size_t>(m0) * static_cast<size_t>(nblk);
        float* ym = y + static_cast<size_t>(m0) * static_cast<size_t>(ldy);
        auto launch = [&](auto sg_tag, auto mt_tag, auto add_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            constexpr bool ADD = decltype(add_tag)::value;
            using K_t = Mxfp4GemvQ8Kernel<S, MT, ADD>;
            const size_t groups = static_cast<size_t>((N + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c32, scales, xqm, xsm, ym, ldy, nm, N, K});
        };
        auto dispatch_mt = [&](auto sg_tag, auto add_tag) {
            if (nm == 1) return launch(sg_tag, std::integral_constant<int, 1>{}, add_tag);
            if (nm == 2) return launch(sg_tag, std::integral_constant<int, 2>{}, add_tag);
            if (nm <= 4) return launch(sg_tag, std::integral_constant<int, 4>{}, add_tag);
            return launch(sg_tag, std::integral_constant<int, 8>{}, add_tag);
        };
        if (sg16) {
            return add ? dispatch_mt(std::integral_constant<int, 16>{}, std::true_type{})
                       : dispatch_mt(std::integral_constant<int, 16>{}, std::false_type{});
        }
        return add ? dispatch_mt(std::integral_constant<int, 32>{}, std::true_type{})
                   : dispatch_mt(std::integral_constant<int, 32>{}, std::false_type{});
    };
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += 8) ev = run_chunk(m0, std::min(8, M - m0));
    finish_launch(stream, ev, "rad_mxfp4_gemv_q8");
}

void mxfp4_swiglu_gemv_q8(const uint8_t* codes, const uint8_t* scales, const int8_t* xq, const float* xs, float* out,
                          int64_t ld_out, int M, int N, int K, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || !codes || !scales || !xq || !xs || !out) {
        throw core::DeviceError("rad_ops::mxfp4_swiglu_gemv_q8: invalid arguments");
    }
    auto& q = queue_for(stream);
    const auto* c32 = reinterpret_cast<const uint32_t*>(codes);
    const bool sg16 = device_prefers_sg16(q.get_device());
    const int nblk = K / 32;
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int nm = std::min(8, M - m0);
        const int8_t* xqm = xq + static_cast<size_t>(m0) * static_cast<size_t>(K);
        const float* xsm = xs + static_cast<size_t>(m0) * static_cast<size_t>(nblk);
        float* om = out + static_cast<size_t>(m0) * static_cast<size_t>(ld_out);
        auto launch = [&](auto sg_tag, auto mt_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            using K_t = Mxfp4SwigluGemvQ8Kernel<S, MT>;
            const size_t groups = static_cast<size_t>((N + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c32, scales, xqm, xsm, om, ld_out, nm, N, K});
        };
        auto dispatch_mt = [&](auto sg_tag) {
            if (nm == 1) return launch(sg_tag, std::integral_constant<int, 1>{});
            if (nm <= 4) return launch(sg_tag, std::integral_constant<int, 4>{});
            return launch(sg_tag, std::integral_constant<int, 8>{});
        };
        ev = sg16 ? dispatch_mt(std::integral_constant<int, 16>{}) : dispatch_mt(std::integral_constant<int, 32>{});
    }
    finish_launch(stream, ev, "rad_mxfp4_swiglu_gemv_q8");
}

void u2_affine_gemv_q8(const uint8_t* codes, const uint16_t* scale_f16, const uint8_t* zero_u8, const int8_t* xq,
                       const float* xs, const float* xsum, float* logits, int64_t ld_logits, int M, int N, int K,
                       void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 || !codes || !scale_f16 || !zero_u8 || !xq || !xs || !xsum ||
        !logits) {
        throw core::DeviceError("rad_ops::u2_affine_gemv_q8: invalid arguments");
    }
    auto& q = queue_for(stream);
    const auto* sh = reinterpret_cast<const sycl::half*>(scale_f16);
    const bool sg16 = device_prefers_sg16(q.get_device());
    const int nsb = K / 32;
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int nm = std::min(8, M - m0);
        const int8_t* xqm = xq + static_cast<size_t>(m0) * static_cast<size_t>(K);
        const float* xsm = xs + static_cast<size_t>(m0) * static_cast<size_t>(nsb);
        const float* xumm = xsum + static_cast<size_t>(m0) * static_cast<size_t>(nsb);
        float* lm = logits + static_cast<size_t>(m0) * static_cast<size_t>(ld_logits);
        auto launch = [&](auto sg_tag, auto mt_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            using K_t = U2AffineGemvQ8Kernel<S, MT>;
            const size_t groups = static_cast<size_t>((N + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{codes, sh, zero_u8, xqm, xsm, xumm, lm, ld_logits, nm, N, K});
        };
        auto dispatch_mt = [&](auto sg_tag) {
            if (nm == 1) return launch(sg_tag, std::integral_constant<int, 1>{});
            if (nm <= 4) return launch(sg_tag, std::integral_constant<int, 4>{});
            if (nm == 7) return launch(sg_tag, std::integral_constant<int, 7>{});
            return launch(sg_tag, std::integral_constant<int, 8>{});
        };
        ev = sg16 ? dispatch_mt(std::integral_constant<int, 16>{}) : dispatch_mt(std::integral_constant<int, 32>{});
    }
    finish_launch(stream, ev, "rad_u2_affine_gemv_q8");
}

void mxfp4_gemv(const uint8_t* codes, const uint8_t* scales, const float* x, int64_t ldx, float* y, int64_t ldy,
                int M, int N, int K, void* stream, bool add) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || !codes || !scales || !x || !y) {
        throw core::DeviceError("rad_ops::mxfp4_gemv: invalid arguments");
    }
    auto& q = queue_for(stream);
    const auto* c32 = reinterpret_cast<const uint32_t*>(codes);
    const bool sg16 = device_prefers_sg16(q.get_device());
    auto run_chunk = [&](int m0, int nm) {
        const float* xm = x + static_cast<size_t>(m0) * static_cast<size_t>(ldx);
        float* ym = y + static_cast<size_t>(m0) * static_cast<size_t>(ldy);
        auto launch = [&](auto sg_tag, auto mt_tag, auto add_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            constexpr bool ADD = decltype(add_tag)::value;
            using K_t = Mxfp4GemvKernel<S, MT, ADD>;
            const size_t groups = static_cast<size_t>((N + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c32, scales, xm, ldx, ym, ldy, nm, N, K});
        };
        auto dispatch_mt = [&](auto sg_tag, auto add_tag) {
            if (nm == 1) return launch(sg_tag, std::integral_constant<int, 1>{}, add_tag);
            if (nm == 2) return launch(sg_tag, std::integral_constant<int, 2>{}, add_tag);
            if (nm <= 4) return launch(sg_tag, std::integral_constant<int, 4>{}, add_tag);
            return launch(sg_tag, std::integral_constant<int, 8>{}, add_tag);
        };
        if (sg16) {
            return add ? dispatch_mt(std::integral_constant<int, 16>{}, std::true_type{})
                       : dispatch_mt(std::integral_constant<int, 16>{}, std::false_type{});
        }
        return add ? dispatch_mt(std::integral_constant<int, 32>{}, std::true_type{})
                   : dispatch_mt(std::integral_constant<int, 32>{}, std::false_type{});
    };
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += 8) ev = run_chunk(m0, std::min(8, M - m0));
    finish_launch(stream, ev, "rad_mxfp4_gemv");
}

void mxfp4_swiglu_gemv(const uint8_t* codes, const uint8_t* scales, const float* x, int64_t ldx, float* out,
                       int64_t ld_out, int M, int N, int K, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || !codes || !scales || !x || !out) {
        throw core::DeviceError("rad_ops::mxfp4_swiglu_gemv: invalid arguments");
    }
    auto& q = queue_for(stream);
    const auto* c32 = reinterpret_cast<const uint32_t*>(codes);
    const bool sg16 = device_prefers_sg16(q.get_device());
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int nm = std::min(8, M - m0);
        const float* xm = x + static_cast<size_t>(m0) * static_cast<size_t>(ldx);
        float* om = out + static_cast<size_t>(m0) * static_cast<size_t>(ld_out);
        auto launch = [&](auto sg_tag, auto mt_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            using K_t = Mxfp4SwigluGemvKernel<S, MT>;
            const size_t groups = static_cast<size_t>((N + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{c32, scales, xm, ldx, om, ld_out, nm, N, K});
        };
        auto dispatch_mt = [&](auto sg_tag) {
            if (nm == 1) return launch(sg_tag, std::integral_constant<int, 1>{});
            if (nm <= 4) return launch(sg_tag, std::integral_constant<int, 4>{});
            return launch(sg_tag, std::integral_constant<int, 8>{});
        };
        ev = sg16 ? dispatch_mt(std::integral_constant<int, 16>{}) : dispatch_mt(std::integral_constant<int, 32>{});
    }
    finish_launch(stream, ev, "rad_mxfp4_swiglu_gemv");
}

void mxfp4_dequant_f16(const uint8_t* codes, const uint8_t* scales, int64_t N, int64_t K, uint16_t* out_f16,
                       void* stream, int64_t col0, int64_t K_total) {
    if (K_total <= 0) K_total = K;
    if (N <= 0 || K <= 0 || (K % 32) != 0 || col0 < 0 || (col0 % 32) != 0 || (K_total % 32) != 0 ||
        col0 + K > K_total || !codes || !scales || !out_f16) {
        throw core::DeviceError("rad_ops::mxfp4_dequant_f16: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int64_t total_pairs = N * (K >> 1);
    const size_t groups = static_cast<size_t>((total_pairs + Mxfp4DequantF16Kernel::kWg - 1) / Mxfp4DequantF16Kernel::kWg);
    auto ev = q.parallel_for(
        sycl::nd_range<1>(groups * Mxfp4DequantF16Kernel::kWg, Mxfp4DequantF16Kernel::kWg),
        Mxfp4DequantF16Kernel{codes, scales, reinterpret_cast<sycl::half*>(out_f16), total_pairs, K, col0, K_total});
    finish_launch(stream, ev, "rad_mxfp4_dequant_f16");
}

void f32_to_f16_slice(const float* src, int64_t lds, int64_t col0, int rows, int64_t cols, uint16_t* dst,
                      void* stream) {
    if (rows <= 0 || cols <= 0 || col0 < 0 || col0 + cols > lds || !src || !dst) {
        throw core::DeviceError("rad_ops::f32_to_f16_slice: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int64_t total = static_cast<int64_t>(rows) * cols;
    const size_t groups = static_cast<size_t>((total + F32ToF16SliceKernel::kWg - 1) / F32ToF16SliceKernel::kWg);
    auto ev = q.parallel_for(sycl::nd_range<1>(groups * F32ToF16SliceKernel::kWg, F32ToF16SliceKernel::kWg),
                             F32ToF16SliceKernel{src, lds, col0, cols, total, reinterpret_cast<sycl::half*>(dst)});
    finish_launch(stream, ev, "rad_f32_to_f16_slice");
}

void quant_rows_i8_512(const float* x, int rows, int cols, int8_t* q_out, float* scales, void* stream) {
    if (rows <= 0 || cols <= 0 || (cols % 512) != 0 || !x || !q_out || !scales) {
        throw core::DeviceError("rad_ops::quant_rows_i8_512: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int nb = cols / 512;
    const size_t total_blk = static_cast<size_t>(rows) * static_cast<size_t>(nb);
    auto ev = q.parallel_for(sycl::nd_range<1>(total_blk * QuantRowsI8_512Kernel::kWg, QuantRowsI8_512Kernel::kWg),
                             QuantRowsI8_512Kernel{x, q_out, scales, nb, cols});
    finish_launch(stream, ev, "rad_quant_rows_i8_512");
}

void dequant_rows_i8_512(const int8_t* q_in, const float* scales, int rows, int cols, float* x, void* stream) {
    if (rows <= 0 || cols <= 0 || (cols % 512) != 0 || !q_in || !scales || !x) {
        throw core::DeviceError("rad_ops::dequant_rows_i8_512: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    const size_t groups =
        static_cast<size_t>((total + DequantRowsI8_512Kernel::kWg - 1) / DequantRowsI8_512Kernel::kWg);
    auto ev = q.parallel_for(sycl::nd_range<1>(groups * DequantRowsI8_512Kernel::kWg, DequantRowsI8_512Kernel::kWg),
                             DequantRowsI8_512Kernel{q_in, scales, x, total});
    finish_launch(stream, ev, "rad_dequant_rows_i8_512");
}

void u2_affine_gemv(const uint8_t* codes, const uint16_t* scale_f16, const uint8_t* zero_u8, const float* x,
                    int64_t ldx, float* logits, int64_t ld_logits, int M, int N, int K, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 || !codes || !scale_f16 || !zero_u8 || !x || !logits) {
        throw core::DeviceError("rad_ops::u2_affine_gemv: invalid arguments");
    }
    auto& q = queue_for(stream);
    const auto* sh = reinterpret_cast<const sycl::half*>(scale_f16);
    const bool sg16 = device_prefers_sg16(q.get_device());
    sycl::event ev;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int nm = std::min(8, M - m0);
        const float* xm = x + static_cast<size_t>(m0) * static_cast<size_t>(ldx);
        float* lm = logits + static_cast<size_t>(m0) * static_cast<size_t>(ld_logits);
        auto launch = [&](auto sg_tag, auto mt_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr int MT = decltype(mt_tag)::value;
            using K_t = U2AffineGemvKernel<S, MT>;
            const size_t groups = static_cast<size_t>((N + K_t::kRowsPerWg - 1) / K_t::kRowsPerWg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                                  K_t{codes, sh, zero_u8, xm, ldx, lm, ld_logits, nm, N, K});
        };
        auto dispatch_mt = [&](auto sg_tag) {
            if (nm == 1) return launch(sg_tag, std::integral_constant<int, 1>{});
            if (nm <= 4) return launch(sg_tag, std::integral_constant<int, 4>{});
            if (nm == 7) return launch(sg_tag, std::integral_constant<int, 7>{});
            return launch(sg_tag, std::integral_constant<int, 8>{});
        };
        ev = sg16 ? dispatch_mt(std::integral_constant<int, 16>{}) : dispatch_mt(std::integral_constant<int, 32>{});
    }
    finish_launch(stream, ev, "rad_u2_affine_gemv");
}

void topk32(const float* logits, int n, int rows, uint32_t* scratch, float* val32, int32_t* tok32, void* stream) {
    if (rows <= 0 || n <= 0 || !logits || !scratch || !val32 || !tok32) {
        throw core::DeviceError("rad_ops::topk32: invalid arguments");
    }
    auto& q = queue_for(stream);
    const int blocks = std::min(kRadDraftTopBlocks, std::max(1, (n + 4095) / 4096));
    (void) q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(size_t{2} * static_cast<size_t>(Topk32Pass1Kernel::kWg)), h);
        sycl::local_accessor<int32_t, 1> si(sycl::range<1>(size_t{2} * static_cast<size_t>(Topk32Pass1Kernel::kWg)), h);
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(blocks) * Topk32Pass1Kernel::kWg},
                                         {1u, static_cast<size_t>(Topk32Pass1Kernel::kWg)}),
                       Topk32Pass1Kernel{logits, n, blocks, scratch, sv, si});
    });
    auto ev = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 32u, 32u),
                             Topk32Pass2Kernel{scratch, blocks, val32, tok32});
    finish_launch(stream, ev, "rad_topk32");
}

void vhead_rescore_top16(const iqr::VheadDev& head, const int32_t* vrow, const float* x, int64_t ldx,
                         const int32_t* cand32, int M, float* val16, int32_t* tok16, float* cand_scores, void* scratch,
                         void* stream) {
    if (M <= 0 || head.n_classes <= 0 || head.n_classes > kMaxVheadClasses || head.cols <= 0 ||
        (head.cols % kBlockK) != 0 || !vrow || !x || !cand32 || !val16 || !tok16 || !cand_scores || !scratch) {
        throw core::DeviceError("rad_ops::vhead_rescore_top16: invalid arguments");
    }
    auto& q = queue_for(stream);
    const size_t x_bytes = align256(static_cast<size_t>(M) * static_cast<size_t>(head.cols));
    auto* xh = static_cast<int8_t*>(scratch);
    auto* xl = xh + x_bytes;
    auto* xs = reinterpret_cast<float*>(xl + x_bytes);

    const int sg_q = pick_fwht_sg(q.get_device());
    const int64_t nblk = static_cast<int64_t>(M) * static_cast<int64_t>(head.cols / kBlockK);
    auto launch_q = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = VocabQuant16RadKernel<S>;
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((nblk + per_wg - 1) / per_wg);
        return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{x, ldx, xh, xl, xs, M, head.cols});
    };
    if (sg_q == 16) (void) launch_q(std::integral_constant<int, 16>{});
    else if (sg_q == 64) (void) launch_q(std::integral_constant<int, 64>{});
    else (void) launch_q(std::integral_constant<int, 32>{});

    VheadRescoreArg arg{};
    arg.n_classes = static_cast<uint32_t>(head.n_classes);
    arg.n_vocab = static_cast<uint32_t>(head.n_vocab);
    arg.K = static_cast<uint32_t>(head.cols);
    arg.nkb = static_cast<uint32_t>(head.cols / kBlockK);
    for (int i = 0; i < head.n_classes; ++i) {
        arg.cls[i].c = make_dev_ctx(head.classes[i].weight);
        arg.cls[i].bits = static_cast<uint32_t>(head.classes[i].weight.form.bits);
    }

    const size_t total_tasks = static_cast<size_t>(M) * kRadDraftTopCands;
    const size_t eval_groups = (total_tasks + 3u) / 4u;
    (void) q.parallel_for(sycl::nd_range<1>(eval_groups * VheadRescoreEvalKernel::kWg, VheadRescoreEvalKernel::kWg),
                          VheadRescoreEvalKernel{arg, vrow, xh, xl, xs, cand32, cand_scores, M});
    auto ev = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 32u, 32u),
                             RescoreSortTop16Kernel{cand_scores, cand32, val16, tok16});
    finish_launch(stream, ev, "rad_vhead_rescore_top16");
}

void i8_head_rescore_top16(const iqr::WeightDev& head_i8, const float* x, int64_t ldx, const int32_t* cand32, int M,
                           float* val16, int32_t* tok16, float* cand_scores, void* stream) {
    if (M <= 0 || head_i8.form.kind != Kind::SignedI8 || !head_i8.codes || !head_i8.scale || !x || !cand32 || !val16 ||
        !tok16 || !cand_scores) {
        throw core::DeviceError("rad_ops::i8_head_rescore_top16: invalid arguments");
    }
    auto& q = queue_for(stream);
    const DevCtx c = make_dev_ctx(head_i8);
    const size_t total_tasks = static_cast<size_t>(M) * kRadDraftTopCands;
    const size_t eval_groups = (total_tasks + 3u) / 4u;
    if (head_i8.form.scale == ScaleKind::U8Group256RowBf16) {
        using K_t = I8HeadRescoreEvalKernel<static_cast<int>(ScaleKind::U8Group256RowBf16)>;
        (void) q.parallel_for(sycl::nd_range<1>(eval_groups * K_t::kWg, K_t::kWg),
                              K_t{c, x, ldx, cand32, cand_scores, M});
    } else {
        using K_t = I8HeadRescoreEvalKernel<static_cast<int>(ScaleKind::Bf16Group128)>;
        (void) q.parallel_for(sycl::nd_range<1>(eval_groups * K_t::kWg, K_t::kWg),
                              K_t{c, x, ldx, cand32, cand_scores, M});
    }
    auto ev = q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 32u, 32u),
                             RescoreSortTop16Kernel{cand_scores, cand32, val16, tok16});
    finish_launch(stream, ev, "rad_i8_head_rescore_top16");
}

}  // namespace strata::kernels::rad_ops
