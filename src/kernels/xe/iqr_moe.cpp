// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// XeStrata adapted radiance's grouped expert products to SYCL for both decode and prefill.
// src/kernels/xe/iqr_moe.cpp - model-agnostic grouped MoE SYCL kernels over IQR-V4 weights (written after radiance's
// libr4d/r4d_moe_iqr.hip and libref/ref_moe.cpp; small-batch routing/pack/CSR fusion after kusuriya-labs/shelf commit
// 0a70273cc1c2a86bfe54079f9fde51d755da6916, MIT License, Copyright (c) 2026 kusuriya-labs):
//   - On-device CSR scatter and two-bucket run-map builder (zero host sync, arbitrary n_expert / top_k)
//   - Direct Split-K 0-LUT DP4a MoE GEMV for decode (T = 1..16) and small-run zero-SLM wave-per-tile DP4a dot_run
//   - 3-GPU int8 matrix-engine grouped MoE prefill (Intel XMX16/XMX8, AMD RDNA3/4 WMMA, NVIDIA sm_80+ mma_s8, portable
//     joint_matrix 16x16x16, and DP4a grouped fallback for XESTRATA_NO_XMX=1 / non-matrix devices / LUT forms)
//   - Fused MoE intermediate activation (SwiGLU / SiTU / ReLU2 / SigmoidMul) + fwht128 + int8 quantization
//   - Deterministic router-weighted combine with residency-aware skip/fallback support

#include "strata/kernels/iqr_moe.hpp"
#include "router_top10_token.hpp"
#include "xe_shuffle.hpp"

#include "amd_wmma.hpp"
#include "cuda_intrinsics.hpp"
#include "device_caps.hpp"
#include "device_target.hpp"
#include "hadamard_device.hpp"
#include "iqr_parts.hpp"
#include "nv_mma.hpp"
#include "qsa_prompt_attn_esimd.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/platform/env.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_iqr_moe
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define IQR_MOE_ESIMD_BODY 0
#if defined(__AMDGCN__)
#define SYCL_ESIMD_KERNEL __attribute__((sycl_explicit_simd))
#define SYCL_ESIMD_FUNCTION __attribute__((sycl_explicit_simd))
#else
#include <sycl/ext/intel/esimd.hpp>
#endif
#else
#define IQR_MOE_ESIMD_BODY 1
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels::iqr {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
namespace xe = strata::kernels::xe;
using namespace xe_detail;

uint32_t device_compute_units(const sycl::device& d) {
    static core::PerDevice<uint32_t> cache;
    return cache.get(d, [&d] { return std::max<uint32_t>(1u, d.get_info<sycl::info::device::max_compute_units>()); });
}

#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
#define IQR_MOE_JOINT 0
#define IQR_MOE_WMMA STRATA_AMD_WMMA
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && (STRATA_NV_ARCH < 720)
#define IQR_MOE_JOINT 0
#define IQR_MOE_WMMA 0
#else
#define IQR_MOE_JOINT 1
#define IQR_MOE_WMMA 0
#endif
#define IQR_MOE_INTEL (IQR_MOE_JOINT && !STRATA_DEVICE_NOT_INTEL)

constexpr uint32_t kTailExpert = 0xFFFFFFFFu;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish_launch(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

int pick_fwht_sg(const sycl::device& d) {
    if (xe::has_sub_group(d, 16)) return 16;
    if (xe::has_sub_group(d, 32)) return 32;
    if (xe::has_sub_group(d, 64)) return 64;
    return 32;
}

int pick_gemv_sg(const sycl::device& d) {
    if (xe::has_sub_group(d, 16)) return 16;
    return 32;
}

inline ActScaleMode act_scale_mode_for(const Form& f) noexcept {
    if (f.scale == ScaleKind::U8Group256RowBf16) return ActScaleMode::Group256;
    return ActScaleMode::Group128;
}

inline int scale_groups_host(int K, ActScaleMode mode) noexcept {
    if (mode == ActScaleMode::PerRow) return 1;
    return K / (mode == ActScaleMode::Group256 ? 256 : kBlockK);
}

template<typename T>
inline auto local_as(
    sycl::multi_ptr<uint8_t, sycl::access::address_space::local_space, sycl::access::decorated::no> p) noexcept {
    using V = sycl::multi_ptr<void, sycl::access::address_space::local_space, sycl::access::decorated::no>;
    return static_cast<sycl::multi_ptr<T, sycl::access::address_space::local_space, sycl::access::decorated::no>>(
        static_cast<V>(p));
}

[[maybe_unused]] inline int8_t dev_quant_i8(float x) noexcept {
    const float r = sycl::rint(x);
    const float c = sycl::fmin(sycl::fmax(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

[[maybe_unused]] inline float nv_exact_float(int32_t d) noexcept {
    return sycl::bit_cast<float>(static_cast<uint32_t>(d) + 0x4B400000u) - 12582912.0f;
}

// ============================================================================
// Device weight table and helper decoders
// ============================================================================

struct MoeWeightsDev {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t nkb = 0;
    uint32_t run_tiles = 1;
    uint32_t mad_a24 = kDefaultMadA;
    uint32_t mad_b = kDefaultMadB;
    uint32_t mad_a_g[4] = {kDefaultMadA, 0u, 0u, 0u};
    uint32_t mad_b_g[4] = {kDefaultMadB, 0u, 0u, 0u};
    uint32_t g = 1;
    uint32_t bits = 0;
    uint32_t state_bits = 16;
    uint32_t scale_kind = 0;
    uint32_t kind = 0;
    uint32_t n_expert = 0;
    size_t codes_off = 0;
    size_t scale_off = 0;
    size_t scale2_off = 0;
    size_t aux_off = 0;
    bool has_scale2 = false;
    bool has_aux = false;
    const uint8_t* blob_base = nullptr;
    size_t blob_stride = 0;
    size_t mat_off = 0;
    const int32_t* res_slot = nullptr;
    const uint64_t* slot_offsets = nullptr;
    const uint64_t* fallback_blobs = nullptr;
    const uint64_t* codes_ptrs = nullptr;
    const uint64_t* scale_ptrs = nullptr;
    const uint64_t* scale2_ptrs = nullptr;
    const uint64_t* aux_ptrs = nullptr;
    const int8_t* w8_base = nullptr;
    size_t w8_stride = 0;
};

MoeWeightsDev make_weights_dev(const MoeExpertWeights& w) noexcept {
    MoeWeightsDev d{};
    d.N = static_cast<uint32_t>(w.mat.rows);
    d.K = static_cast<uint32_t>(w.mat.cols);
    d.nkb = static_cast<uint32_t>(w.mat.cols / kBlockK);
    d.run_tiles = is_trellis(w.mat.form.kind) ? static_cast<uint32_t>(w.mat.form.run_rows / kTileRows) : 1u;
    d.mad_a24 = w.mat.form.mad_a;
    d.mad_b = w.mat.form.mad_b;
    for (int j = 0; j < 4; ++j) {
        d.mad_a_g[j] = w.mat.form.mad_a_g[j] & 0xFFFFFFu;
        d.mad_b_g[j] = w.mat.form.mad_b_g[j];
    }
    d.g = static_cast<uint32_t>(w.mat.form.g);
    d.bits = static_cast<uint32_t>(w.mat.form.bits);
    d.state_bits = static_cast<uint32_t>(w.mat.form.state_bits);
    d.scale_kind = static_cast<uint32_t>(w.mat.form.scale);
    d.kind = static_cast<uint32_t>(w.mat.form.kind);
    d.n_expert = static_cast<uint32_t>(w.n_expert);
    d.codes_off = w.mat.codes_off;
    d.scale_off = w.mat.scale_off;
    d.scale2_off = w.mat.scale2_off;
    d.aux_off = w.mat.aux_off;
    d.has_scale2 = w.mat.has_scale2;
    d.has_aux = w.mat.has_aux;
    d.blob_base = w.blob_base;
    d.blob_stride = w.blob_stride;
    d.mat_off = w.mat_off;
    d.res_slot = w.res_slot;
    d.slot_offsets = w.slot_offsets;
    d.fallback_blobs = w.fallback_blobs;
    d.codes_ptrs = w.codes_ptrs;
    d.scale_ptrs = w.scale_ptrs;
    d.scale2_ptrs = w.scale2_ptrs;
    d.aux_ptrs = w.aux_ptrs;
    return d;
}

[[maybe_unused]] inline bool expert_is_live_dev(const MoeWeightsDev& w, int32_t e) noexcept {
    if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) return false;
    if (w.blob_base != nullptr) {
        if (w.res_slot == nullptr) return true;
        if (w.res_slot[e] >= 0) return true;
        return w.fallback_blobs != nullptr && w.fallback_blobs[e] != 0u;
    }
    return w.codes_ptrs != nullptr && w.scale_ptrs != nullptr && w.codes_ptrs[e] != 0u && w.scale_ptrs[e] != 0u;
}

[[maybe_unused]] inline bool resolve_expert_dev(const MoeWeightsDev& w, int32_t e, DevCtx& c) noexcept {
    if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) return false;
    c = DevCtx{};
    c.N = w.N;
    c.K = w.K;
    c.nkb = w.nkb;
    c.run_tiles = w.run_tiles;
    c.mad_a24 = w.mad_a24;
    c.mad_b = w.mad_b;
    for (int j = 0; j < 4; ++j) {
        c.mad_a_g[j] = w.mad_a_g[j];
        c.mad_b_g[j] = w.mad_b_g[j];
    }
    c.g = w.g;
    c.bits = w.bits;
    c.state_bits = w.state_bits;
    c.scale_kind = w.scale_kind;
    c.kind = w.kind;

    if (w.blob_base != nullptr) {
        const uint8_t* blob = nullptr;
        int32_t w8_slot = -1;
        if (w.res_slot == nullptr) {
            blob = w.blob_base + static_cast<size_t>(e) * w.blob_stride;
            w8_slot = e;
        } else {
            const int32_t sl = w.res_slot[e];
            if (sl >= 0) {
                const size_t off = w.slot_offsets != nullptr ? static_cast<size_t>(w.slot_offsets[sl])
                                                             : static_cast<size_t>(sl) * w.blob_stride;
                blob = w.blob_base + off;
                w8_slot = sl;
            } else if (w.fallback_blobs != nullptr && w.fallback_blobs[e] != 0u) {
                blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.fallback_blobs[e]));
            } else {
                return false;
            }
        }
        const uint8_t* base = blob + w.mat_off;
        c.w_u32 = (w.w8_base != nullptr && w8_slot >= 0)
                      ? reinterpret_cast<const uint32_t*>(w.w8_base + static_cast<size_t>(w8_slot) * w.w8_stride)
                      : reinterpret_cast<const uint32_t*>(base + w.codes_off);
        c.scale = base + w.scale_off;
        c.scale2 = w.has_scale2 ? (base + w.scale2_off) : nullptr;
        if (w.has_aux) {
            if (w.kind == static_cast<uint32_t>(Kind::Zero)) c.zeros = base + w.aux_off;
            else c.lut = reinterpret_cast<const int8_t*>(base + w.aux_off);
        }
        return true;
    }

    if (!w.codes_ptrs || !w.scale_ptrs) return false;
    const uint64_t cp = w.codes_ptrs[e];
    const uint64_t sp = w.scale_ptrs[e];
    if (cp == 0u || sp == 0u) return false;
    c.w_u32 = (w.w8_base != nullptr)
                  ? reinterpret_cast<const uint32_t*>(w.w8_base + static_cast<size_t>(e) * w.w8_stride)
                  : reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cp));
    c.scale = reinterpret_cast<const void*>(static_cast<uintptr_t>(sp));
    if (w.scale2_ptrs != nullptr && w.scale2_ptrs[e] != 0u) {
        c.scale2 = reinterpret_cast<const void*>(static_cast<uintptr_t>(w.scale2_ptrs[e]));
    }
    if (w.aux_ptrs != nullptr && w.aux_ptrs[e] != 0u) {
        if (w.kind == static_cast<uint32_t>(Kind::Zero)) {
            c.zeros = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.aux_ptrs[e]));
        } else {
            c.lut = reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(w.aux_ptrs[e]));
        }
    }
    return true;
}

[[maybe_unused]] inline bool expert_flag_live_dev(int32_t e, int n_expert, const int32_t* res_slot,
                                                  const uint64_t* fallback_blobs) noexcept {
    if (e < 0 || e >= n_expert) return false;
    if (res_slot == nullptr) return true;
    if (res_slot[e] >= 0) return true;
    return fallback_blobs != nullptr && fallback_blobs[e] != 0u;
}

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

[[maybe_unused]] inline float eval_act_scale(const DevCtx& c, const float* xs, int tok, uint32_t kb) noexcept {
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) {
        return xs[static_cast<size_t>(tok) * static_cast<size_t>(c.nkb >> 1) + static_cast<size_t>(kb >> 1)];
    }
    return xs[static_cast<size_t>(tok) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)];
}

[[maybe_unused]] inline void store_val(float* y_f32, uint16_t* y_bf16, int64_t ldy, uint32_t row, uint32_t col,
                                       float val) noexcept {
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col);
    if (y_bf16 != nullptr) y_bf16[off] = dev_bf16_from_f32(val);
    else y_f32[off] = val;
}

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
        return e;
    } else {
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

// Sentinel B codes for Kind::TrellisMadG (plan §3.1 allowlist) inside MMA templates:
//   10 = (g=4, k=5) 1.25b, 11 = (g=2, k=3) 1.50b, 12 = (g=4, k=7) 1.75b, 13 = (g=2, k=5) 2.50b.
[[maybe_unused]] constexpr bool is_madg_b(int B) noexcept { return B >= 10 && B <= 13; }
[[maybe_unused]] constexpr int madg_g_of(int B) noexcept { return (B == 10 || B == 12) ? 4 : 2; }
[[maybe_unused]] constexpr int madg_k_of(int B) noexcept { return (B == 11) ? 3 : ((B == 12) ? 7 : 5); }
inline int madg_b_code(int g, int kbits) noexcept {
    if (g == 4 && kbits == 5) return 10;
    if (g == 2 && kbits == 3) return 11;
    if (g == 4 && kbits == 7) return 12;
    if (g == 2 && kbits == 5) return 13;
    return 0;
}

template<int B, int TR_LD, int NSGM = 1>
inline void decode_raw_to_str32(const RawUnit<B, true>& raw, const DevCtx& c, int lane, uint32_t* s_tr,
                                int m_sg = 0) noexcept {
    uint32_t cw[4][RawUnit<B, true>::NW];
    uint32_t mw[4][RawUnit<B, true>::NW];
    build_trellis_columns<B>(raw, cw);
    build_trellis_mids<B>(cw, mw);
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    constexpr int kQStep = 16 / NSGM;
    const int q0 = (NSGM > 1) ? (m_sg * kQStep) : 0;
    dispatch_mad24(a24, [&](auto m24_tag) {
        constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
        for (int qi = 0; qi < kQStep; ++qi) {
            const int q = q0 + qi;
            uint32_t v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
            }
            s_tr[static_cast<size_t>(15 - q) * static_cast<size_t>(TR_LD) + static_cast<size_t>(lane)] =
                pack4_i8(v[0], v[1], v[2], v[3]);
        }
    });
}

template<int B, int TR_LD, int NSGM = 1>
inline void decode_unit_to_str32(const DevCtx& c, uint32_t rt, uint32_t kb, int lane, uint32_t* s_tr,
                                 int m_sg = 0) noexcept {
    if constexpr (B == 8) {
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
        const uint32_t row0 = rt * 16u;
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        const int dr = lane >> 3;
        const int c16 = lane & 7;
#pragma unroll
        for (int rr = m_sg * 4; rr < 16; rr += NSGM * 4) {
            const uint32_t r = row0 + static_cast<uint32_t>(rr + dr);
            u32x4 v{0u, 0u, 0u, 0u};
            if (r < c.N) {
                v = *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                                    static_cast<size_t>(c16) * 16u);
            }
            uint32_t* dst =
                s_tr + static_cast<size_t>(rr + dr) * static_cast<size_t>(TR_LD) + static_cast<size_t>(c16) * 4u;
            dst[0] = v[0];
            dst[1] = v[1];
            dst[2] = v[2];
            dst[3] = v[3];
        }
    } else if constexpr (is_madg_b(B)) {
        if (m_sg == 0) {
            uint32_t wt[16];
            decode_madg_unit_i8<madg_g_of(B), madg_k_of(B)>(c, rt, kb, static_cast<uint32_t>(lane), wt);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                s_tr[static_cast<size_t>(r) * static_cast<size_t>(TR_LD) + static_cast<size_t>(lane)] = wt[r];
            }
        }
    } else {
        const auto raw = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
        decode_raw_to_str32<B, TR_LD, NSGM>(raw, c, lane, s_tr, m_sg);
    }
}

template<int JN>
constexpr int kVnniLd = (JN == 16) ? 20 : 12;

template<int JN, int B, int NSGM = 1>
inline void decode_raw_to_vnni(const RawUnit<B, true> (&raws)[((32 / JN) + NSGM - 1) / NSGM], const DevCtx& c,
                               int lane, int r_half, uint32_t* bw_sg, int m_sg = 0) noexcept {
    constexpr int kVTotal = 32 / JN;
    constexpr int kVPerSg = (kVTotal >= NSGM) ? (kVTotal / NSGM) : 1;
    constexpr int kQSplit = (NSGM > kVTotal) ? (NSGM / kVTotal) : 1;
    constexpr int kQStep = (JN == 16 ? 16 : 8) / kQSplit;
    constexpr size_t kLd = static_cast<size_t>(kVnniLd<JN>);
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    const int v_base = (kVTotal >= NSGM) ? (m_sg * kVPerSg) : (m_sg / kQSplit);
    const int q_sub = (kQSplit > 1) ? (m_sg % kQSplit) : 0;
    dispatch_mad24(a24, [&](auto m24_tag) {
        constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
        for (int vi = 0; vi < kVPerSg; ++vi) {
            const uint32_t vl = static_cast<uint32_t>(lane + (v_base + vi) * JN);
            uint32_t cw[4][RawUnit<B, true>::NW];
            uint32_t mw[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(raws[vi], cw);
            build_trellis_mids<B>(cw, mw);
            if constexpr (JN == 16) {
                const int q0 = q_sub * kQStep;
#pragma unroll
                for (int qi = 0; qi < kQStep; ++qi) {
                    const int q = q0 + qi;
                    uint32_t v[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                        v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                    }
                    bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(15 - q)] =
                        pack4_i8(v[0], v[1], v[2], v[3]);
                }
            } else {
                const int q0 = ((r_half == 0) ? 8 : 0) + q_sub * kQStep;
#pragma unroll
                for (int qi = 0; qi < kQStep; ++qi) {
                    const int q = q0 + qi;
                    uint32_t v[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                        v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                    }
                    bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(7 - (q_sub * kQStep + qi))] =
                        pack4_i8(v[0], v[1], v[2], v[3]);
                }
            }
        }
    });
}

template<int JN, int B, int NSGM = 1>
inline void decode_unit_to_vnni(const DevCtx& c, uint32_t rt, uint32_t kb, int lane, int r_half,
                                uint32_t* bw_sg, int m_sg = 0) noexcept {
    constexpr size_t kLd = static_cast<size_t>(kVnniLd<JN>);
    if constexpr (B == 8) {
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
        const uint32_t row0 = rt * 16u + static_cast<uint32_t>(r_half * 8);
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        if constexpr (JN == 16) {
            const int dr = lane >> 3;
            const int c16 = lane & 7;
#pragma unroll
            for (int rr = m_sg * 2; rr < 16; rr += NSGM * 2) {
                const uint32_t r = row0 + static_cast<uint32_t>(rr + dr);
                u32x4 v{0u, 0u, 0u, 0u};
                if (r < c.N) {
                    v = *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                                        static_cast<size_t>(c16) * 16u);
                }
                const int r_loc = rr + dr;
                bw_sg[static_cast<size_t>(c16 * 4 + 0) * kLd + static_cast<size_t>(r_loc)] = v[0];
                bw_sg[static_cast<size_t>(c16 * 4 + 1) * kLd + static_cast<size_t>(r_loc)] = v[1];
                bw_sg[static_cast<size_t>(c16 * 4 + 2) * kLd + static_cast<size_t>(r_loc)] = v[2];
                bw_sg[static_cast<size_t>(c16 * 4 + 3) * kLd + static_cast<size_t>(r_loc)] = v[3];
            }
        } else {
#pragma unroll
            for (int rr = m_sg; rr < 8; rr += NSGM) {
                const uint32_t r = row0 + static_cast<uint32_t>(rr);
                u32x4 v{0u, 0u, 0u, 0u};
                if (r < c.N) {
                    v = *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                                        static_cast<size_t>(lane) * 16u);
                }
                bw_sg[static_cast<size_t>(lane * 4 + 0) * kLd + static_cast<size_t>(rr)] = v[0];
                bw_sg[static_cast<size_t>(lane * 4 + 1) * kLd + static_cast<size_t>(rr)] = v[1];
                bw_sg[static_cast<size_t>(lane * 4 + 2) * kLd + static_cast<size_t>(rr)] = v[2];
                bw_sg[static_cast<size_t>(lane * 4 + 3) * kLd + static_cast<size_t>(rr)] = v[3];
            }
        }
    } else if constexpr (is_madg_b(B)) {
        constexpr int kVTotal = 32 / JN;
        constexpr int kVPerSg = (kVTotal >= NSGM) ? (kVTotal / NSGM) : 1;
        constexpr int kQSplit = (NSGM > kVTotal) ? (NSGM / kVTotal) : 1;
        if (kQSplit == 1 || (m_sg % kQSplit) == 0) {
            const int v_base = (kVTotal >= NSGM) ? (m_sg * kVPerSg) : (m_sg / kQSplit);
#pragma unroll
            for (int vi = 0; vi < kVPerSg; ++vi) {
                const uint32_t vl = static_cast<uint32_t>(lane + (v_base + vi) * JN);
                uint32_t wt[16];
                decode_madg_unit_i8<madg_g_of(B), madg_k_of(B)>(c, rt, kb, vl, wt);
                if constexpr (JN == 16) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(r)] = wt[r];
                    }
                } else {
                    const int r0 = r_half * 8;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        bw_sg[static_cast<size_t>(vl) * kLd + static_cast<size_t>(r)] = wt[r0 + r];
                    }
                }
            }
        }
    } else {
        constexpr int kVTotal = 32 / JN;
        constexpr int kVPerSg = (kVTotal >= NSGM) ? (kVTotal / NSGM) : 1;
        constexpr int kQSplit = (NSGM > kVTotal) ? (NSGM / kVTotal) : 1;
        const int v_base = (kVTotal >= NSGM) ? (m_sg * kVPerSg) : (m_sg / kQSplit);
        RawUnit<B, true> raws[kVPerSg];
#pragma unroll
        for (int vi = 0; vi < kVPerSg; ++vi) {
            raws[vi] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb,
                                           static_cast<uint32_t>(lane + (v_base + vi) * JN), true);
        }
        decode_raw_to_vnni<JN, B, NSGM>(raws, c, lane, r_half, bw_sg, m_sg);
    }
}

// ============================================================================
// 1. On-device CSR routing + two-bucket run-map builder (arbitrary E)
// ============================================================================

struct RunEntry {
    uint32_t expert;
    uint32_t rs;
    uint32_t nrows;
    uint32_t pad;
};
static_assert(sizeof(RunEntry) == 16, "RunEntry alignment");

struct MoeCsrZeroKernel {
    int32_t* expert_off;
    int32_t* cursor;
    int n_expert;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i <= n_expert) expert_off[i] = 0;
        if (i < n_expert) cursor[i] = 0;
    }
};

struct MoeCsrCountSlmKernel {
    static constexpr int kWg = 256;
    static constexpr int kStep = 4;
    const int32_t* expert_ids;
    int32_t* expert_off;
    int n_slots;
    int n_expert;
    sycl::local_accessor<int32_t, 1> s_cnt;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        for (int e = tid; e < n_expert; e += kWg) s_cnt[e] = 0;
        sycl::group_barrier(grp);
        const int base = static_cast<int>(it.get_group(0)) * (kWg * kStep);
#pragma unroll
        for (int k = 0; k < kStep; ++k) {
            const int i = base + k * kWg + tid;
            if (i < n_slots) {
                const int32_t e = expert_ids[i];
                if (e >= 0 && e < n_expert) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        lref(s_cnt[e]);
                    lref.fetch_add(1);
                }
            }
        }
        sycl::group_barrier(grp);
        for (int e = tid; e < n_expert; e += kWg) {
            const int32_t c = s_cnt[e];
            if (c > 0) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    gref(expert_off[e + 1]);
                gref.fetch_add(c);
            }
        }
    }
};

struct MoeCsrScatterSlmKernel {
    static constexpr int kWg = 256;
    static constexpr int kStep = 4;
    const int32_t* expert_ids;
    const int32_t* expert_off;
    int32_t* cursor;
    int32_t* sorted_slots;
    int32_t* slot_map;
    int32_t* row_expert;
    int n_slots;
    int n_expert;
    sycl::local_accessor<int32_t, 1> s_cnt;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        for (int e = tid; e < n_expert; e += kWg) s_cnt[e] = 0;
        sycl::group_barrier(grp);
        const int base = static_cast<int>(it.get_group(0)) * (kWg * kStep);
        int32_t loc_e[kStep];
        int32_t loc_r[kStep];
#pragma unroll
        for (int k = 0; k < kStep; ++k) {
            const int s = base + k * kWg + tid;
            int32_t e = -1;
            int32_t rk = 0;
            if (s < n_slots) {
                e = expert_ids[s];
                if (e >= 0 && e < n_expert) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        lref(s_cnt[e]);
                    rk = lref.fetch_add(1);
                } else {
                    e = -1;
                }
            }
            loc_e[k] = e;
            loc_r[k] = rk;
        }
        sycl::group_barrier(grp);
        for (int e = tid; e < n_expert; e += kWg) {
            const int32_t c = s_cnt[e];
            if (c > 0) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    gref(cursor[e]);
                s_cnt[e] = gref.fetch_add(c);
            }
        }
        sycl::group_barrier(grp);
        const int32_t live = expert_off[n_expert];
#pragma unroll
        for (int k = 0; k < kStep; ++k) {
            const int s = base + k * kWg + tid;
            if (s < n_slots) {
                const int32_t e = loc_e[k];
                if (e >= 0) {
                    const int32_t pos = s_cnt[e] + loc_r[k];
                    sorted_slots[pos] = s;
                    slot_map[s] = pos;
                    row_expert[pos] = e;
                } else {
                    slot_map[s] = -1;
                }
                if (s >= live) {
                    sorted_slots[s] = -1;
                    row_expert[s] = -1;
                }
            }
        }
    }
};

struct MoeCsrCountKernel {
    const int32_t* expert_ids;
    int32_t* expert_off;
    int n_slots;
    int n_expert;

    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_linear_id());
        if (i >= n_slots) return;
        const int32_t e = expert_ids[i];
        if (e >= 0 && e < n_expert) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                ref(expert_off[e + 1]);
            ref.fetch_add(1);
        }
    }
};

struct MoeCsrScanKernel {
    static constexpr int kWg = 256;
    int32_t* expert_off;
    int32_t* cursor;
    int n_expert;
    sycl::local_accessor<int32_t, 1> s_buf;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        int32_t carry = 0;
        for (int base = 0; base <= n_expert; base += kWg) {
            const int idx = base + tid;
            const int32_t v = (idx <= n_expert) ? expert_off[idx] : 0;
            const int32_t inc = sycl::inclusive_scan_over_group(grp, v, sycl::plus<int32_t>());
            const int32_t total = carry + inc;
            if (idx <= n_expert) expert_off[idx] = total;
            if (idx < n_expert) cursor[idx] = total;
            if (tid == kWg - 1) s_buf[0] = total;
            sycl::group_barrier(grp);
            carry = s_buf[0];
            sycl::group_barrier(grp);
        }
    }
};

struct MoeCsrScatterKernel {
    const int32_t* expert_ids;
    const int32_t* expert_off;
    int32_t* cursor;
    int32_t* sorted_slots;
    int32_t* slot_map;
    int32_t* row_expert;
    int n_slots;
    int n_expert;

    void operator()(sycl::nd_item<1> it) const {
        const int s = static_cast<int>(it.get_global_linear_id());
        if (s >= n_slots) return;
        const int32_t e = expert_ids[s];
        if (e >= 0 && e < n_expert) {
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                ref(cursor[e]);
            const int32_t pos = ref.fetch_add(1);
            sorted_slots[pos] = s;
            slot_map[s] = pos;
            row_expert[pos] = e;
        } else {
            slot_map[s] = -1;
        }
        const int32_t live = expert_off[n_expert];
        if (s >= live) {
            sorted_slots[s] = -1;
            row_expert[s] = -1;
        }
    }
};

// 1-dispatch small-batch CSR builder (n_expert <= 512, n_slots <= 256): accumulates slot bitmasks in SLM, then
// popcount-scans expert counts and scatters ascending slots per expert via ctz without global atomics or 4 barriers.
template<int N_WORDS>
struct MoeSmallBatchCsrKernel {
    static constexpr int kWg = 256;
    const int32_t* expert_ids;
    int32_t* expert_off;
    int32_t* sorted_slots;
    int32_t* slot_map;
    int32_t* row_expert;
    int n_slots;
    int n_expert;
    sycl::local_accessor<uint32_t, 1> s_bm;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int total_words = n_expert * N_WORDS;
        for (int i = tid; i < total_words; i += kWg) s_bm[i] = 0u;
        sycl::group_barrier(grp);

        if (tid < n_slots) {
            const int32_t e = expert_ids[tid];
            if (e >= 0 && e < n_expert) {
                const uint32_t utid = static_cast<uint32_t>(tid);
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>
                    lref(s_bm[e * N_WORDS + static_cast<int>(utid >> 5u)]);
                lref.fetch_or(1u << (utid & 31u));
            } else {
                slot_map[tid] = -1;
            }
        }
        sycl::group_barrier(grp);

        int32_t carry = 0;
        for (int base = 0; base < n_expert; base += kWg) {
            const int e = base + tid;
            uint32_t m[N_WORDS]{};
            int32_t cnt = 0;
            if (e < n_expert) {
                const int bm_base = e * N_WORDS;
#pragma unroll
                for (int w = 0; w < N_WORDS; ++w) {
                    const uint32_t v = s_bm[bm_base + w];
                    m[w] = v;
                    cnt += static_cast<int32_t>(sycl::popcount(v));
                }
            }
            const int32_t inc = sycl::inclusive_scan_over_group(grp, cnt, sycl::plus<int32_t>());
            const int32_t end_off = carry + inc;
            const int32_t start_off = end_off - cnt;
            if (base == 0 && tid == 0) expert_off[0] = 0;
            if (e < n_expert) {
                expert_off[e + 1] = end_off;
                if (cnt > 0) {
                    int32_t pos = start_off;
#pragma unroll
                    for (int w = 0; w < N_WORDS; ++w) {
                        uint32_t bits = m[w];
                        while (bits != 0u) {
                            const int bit = static_cast<int>(sycl::ctz(bits));
                            bits &= (bits - 1u);
                            const int32_t s = (w << 5) + bit;
                            sorted_slots[pos] = s;
                            slot_map[s] = pos;
                            row_expert[pos] = e;
                            ++pos;
                        }
                    }
                }
            }
            carry = sycl::group_broadcast(grp, end_off, static_cast<size_t>(kWg - 1));
        }
        if (tid < n_slots && tid >= carry) {
            sorted_slots[tid] = -1;
            row_expert[tid] = -1;
        }
    }
};

struct MoeRunMapKernel {
    static constexpr int kWg = 256;
    MoeWeightsDev w;
    const int32_t* expert_off;
    uint32_t* counts;
    RunEntry* small_map;
    RunEntry* mma_map;
    uint32_t n_slots;
    uint32_t small_max;
    uint32_t mid_max;
    uint32_t bm;
    uint32_t cap_small;
    uint32_t cap_mma;
    bool zero_missing;
    sycl::local_accessor<uint32_t, 1> s_carry;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        uint32_t carry_s = 0u;
        uint32_t carry_m = 0u;

        const uint32_t ne = w.n_expert;
        // Two-pass LPT ordering on mma_map: emit multi-tile (hot) experts before single-tile (cold) experts.
        // small_map has at most 1 entry per expert and is emitted in pass 0.
        for (int pass = 0; pass < 2; ++pass) {
            for (uint32_t base = 0u; base < ne; base += static_cast<uint32_t>(kWg)) {
                const uint32_t e = base + static_cast<uint32_t>(tid);
                uint32_t rs = 0u;
                uint32_t cnt = 0u;
                bool live = false;
                uint32_t ns = 0u;
                uint32_t nm = 0u;
                uint32_t rem_small = 0u;
                uint32_t main_rows = 0u;

                if (e < ne) {
                    const int32_t a_raw = expert_off[e];
                    const int32_t b_raw = expert_off[e + 1u];
                    const uint32_t a = a_raw < 0 ? 0u : (static_cast<uint32_t>(a_raw) < n_slots ? static_cast<uint32_t>(a_raw) : n_slots);
                    const uint32_t b = b_raw < 0 ? 0u : (static_cast<uint32_t>(b_raw) < n_slots ? static_cast<uint32_t>(b_raw) : n_slots);
                    rs = a;
                    cnt = (b > a) ? (b - a) : 0u;
                    if (cnt > 0u) {
                        live = expert_is_live_dev(w, static_cast<int32_t>(e));
                        if (live) {
                            if (small_max > 0u && cnt <= mid_max) {
                                // Whole run fits the small/mid map: 1..2 rows -> DP4a dot_run, 3..16 -> M_VAL=16 MMA.
                                ns = 1u;
                                rem_small = cnt;
                            } else {
                                const uint32_t rem = cnt % bm;
                                if (small_max > 0u && rem >= 1u && rem <= mid_max) {
                                    rem_small = rem;
                                    main_rows = cnt - rem;
                                    ns = 1u;
                                } else {
                                    main_rows = cnt;
                                }
                                nm = (main_rows + bm - 1u) / bm;
                            }
                        } else if (zero_missing) {
                            main_rows = cnt;
                            nm = (cnt + bm - 1u) / bm;
                        }
                    }
                }

                const uint32_t nm_p = (nm > 0u && ((pass == 0) ? (nm > 1u) : (nm == 1u))) ? nm : 0u;
                const uint32_t ns_p = (pass == 0) ? ns : 0u;

                const uint32_t inc_s = sycl::inclusive_scan_over_group(grp, ns_p, sycl::plus<uint32_t>());
                const uint32_t inc_m = sycl::inclusive_scan_over_group(grp, nm_p, sycl::plus<uint32_t>());
                const uint32_t off_s = carry_s + inc_s - ns_p;
                const uint32_t off_m = carry_m + inc_m - nm_p;

                if (e < ne && cnt > 0u) {
                    if (nm_p > 0u) {
                        const uint32_t tag_e = live ? e : kTailExpert;
                        uint32_t om = off_m;
                        for (uint32_t r = 0u; r < main_rows; r += bm, ++om) {
                            if (om < cap_mma) {
                                const uint32_t len = (main_rows - r < bm) ? (main_rows - r) : bm;
                                mma_map[om] = RunEntry{tag_e, rs + r, len, 0u};
                            }
                        }
                    }
                    if (ns_p > 0u && rem_small > 0u && off_s < cap_small) {
                        small_map[off_s] = RunEntry{e, rs + main_rows, rem_small, 0u};
                    }
                }

                if (tid == kWg - 1) {
                    s_carry[0] = carry_s + inc_s;
                    s_carry[1] = carry_m + inc_m;
                }
                sycl::group_barrier(grp);
                carry_s = s_carry[0];
                carry_m = s_carry[1];
                sycl::group_barrier(grp);
            }
        }

        if (tid == 0) {
            const int32_t live_raw = expert_off[ne];
            const uint32_t live_end =
                live_raw < 0 ? 0u : (static_cast<uint32_t>(live_raw) < n_slots ? static_cast<uint32_t>(live_raw) : n_slots);
            uint32_t om = carry_m;
            for (uint32_t r = live_end; r < n_slots; r += bm, ++om) {
                if (om < cap_mma) {
                    const uint32_t len = (n_slots - r < bm) ? (n_slots - r) : bm;
                    mma_map[om] = RunEntry{kTailExpert, r, len, 0u};
                }
            }
            counts[0] = carry_s < cap_small ? carry_s : cap_small;
            counts[1] = om < cap_mma ? om : cap_mma;
            counts[2] = 0u;
            counts[3] = 0u;
        }
    }
};

struct MoeGatherActKernel {
    static constexpr int kWg = 256;
    const int8_t* xq_in;
    const float* xs_in;
    const int32_t* sorted_slots;
    int8_t* xq_out;
    float* xs_out;
    uint32_t hidden;
    uint32_t x_ngrp;
    uint32_t top_k;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t sr = static_cast<uint32_t>(it.get_group(0));
        const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));
        const int32_t sl = sorted_slots[sr];
        const bool valid = sl >= 0;
        const uint32_t tok = valid ? (static_cast<uint32_t>(sl) / top_k) : 0u;

        const uint32_t vec_n = hidden >> 4;
        auto* dst_q = reinterpret_cast<sycl::uint4*>(xq_out + static_cast<size_t>(sr) * hidden);
        const auto* src_q = reinterpret_cast<const sycl::uint4*>(xq_in + static_cast<size_t>(tok) * hidden);
        for (uint32_t i = tid; i < vec_n; i += static_cast<uint32_t>(kWg)) {
            dst_q[i] = valid ? src_q[i] : sycl::uint4(0u);
        }

        float* dst_s = xs_out + static_cast<size_t>(sr) * x_ngrp;
        const float* src_s = xs_in + static_cast<size_t>(tok) * x_ngrp;
        for (uint32_t i = tid; i < x_ngrp; i += static_cast<uint32_t>(kWg)) {
            dst_s[i] = valid ? src_s[i] : 0.0f;
        }
    }
};

// ============================================================================
// 2. Direct Decode Split-K 0-LUT DP4a MoE GEMV (T = 1..16)
// ============================================================================

template<int B, bool ROW_F32, int KW, int SG, bool M24>
struct IqrMoeDirectMadKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t n_slots;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = w.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t slot = gid / n_rt;
            if (slot >= n_slots) return;
            const uint32_t rt = gid - slot * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));

            const int32_t e = expert_ids[slot];
            if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) {
                if (tid < 16) store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(w, e, c)) {
                if (zero_missing && tid < 16) {
                    store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
                }
                return;
            }

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t tok = a_sorted ? slot : (slot / top_k);
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;

            float acc[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) acc[q] = 0.0f;

            RawUnit<B, true> cur[kVlanesPerLane];
            RawUnit<B, true> nxt[kVlanesPerLane];
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vlane,
                                              static_cast<uint32_t>(wave) < c.nkb);
            }

            for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                if (kb + static_cast<uint32_t>(KW) < c.nkb) {
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        nxt[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                      vlane, true);
                    }
                }
                const float as = eval_act_scale(c, xs, static_cast<int>(tok), kb);
                const float cf_as = ROW_F32 ? (eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) * as)
                                            : as;
                float ws_lane = cf_as;
                if constexpr (!ROW_F32) {
                    const uint32_t lr = static_cast<uint32_t>(lane & 15);
                    ws_lane = eval_fold_scale_dyn(c, row0 + lr, kb) * as;
                }

#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(cur[vl], cw);
                    build_trellis_mids<B>(cw, mw);

                    const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                        static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                    const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                    const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
                    uint32_t xs_rep[4];
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int r_loc = 15 - q;
                        int d = -xsum;
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            const uint32_t h = mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                            d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                        }
                        const float sc =
                            ROW_F32 ? cf_as : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                        acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                    }
                    cur[vl] = nxt[vl];
                }
            }

            const float rv = reduce16_rows<SG>(sg, lane, acc);
            if constexpr (KW == 1) {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                        store_val(y_f32, y_bf16, ldy, slot, r, rv * rs);
                    }
                } else {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                    store_val(y_f32, y_bf16, ldy, slot, r, rv * rs);
                }
            } else {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                    }
                } else {
                    s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                }
                sycl::group_barrier(it.get_group());

                if (tid < 16) {
                    float sum = 0.0f;
#pragma unroll
                    for (int wv = 0; wv < KW; ++wv) {
                        sum += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                    }
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    if constexpr (ROW_F32) sum *= eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r);
                    store_val(y_f32, y_bf16, ldy, slot, r, sum);
                }
            }
        }
    }
};

struct alignas(16) MoeDedupEntry {
    int32_t expert_id;
    uint32_t cnt;
    uint32_t slots_packed;
    uint32_t slots_packed_hi;
};

struct MoeBucketLiveDev {
    const uint8_t* blob_base = nullptr;
    const int32_t* res_slot = nullptr;
    const uint64_t* fallback_blobs = nullptr;
    const uint64_t* codes_ptrs = nullptr;
    const uint64_t* scale_ptrs = nullptr;
    uint32_t n_expert = 0;
    bool take_invalid = false;
};

inline MoeBucketLiveDev make_bucket_live_dev(const MoeExpertWeights& w, bool take_invalid) noexcept {
    MoeBucketLiveDev b{};
    b.blob_base = w.blob_base;
    b.res_slot = w.res_slot;
    b.fallback_blobs = w.fallback_blobs;
    b.codes_ptrs = w.codes_ptrs;
    b.scale_ptrs = w.scale_ptrs;
    b.n_expert = static_cast<uint32_t>(w.n_expert);
    b.take_invalid = take_invalid;
    return b;
}

[[maybe_unused]] inline bool bucket_live_dev(const MoeBucketLiveDev& b, int32_t e) noexcept {
    if (e < 0 || static_cast<uint32_t>(e) >= b.n_expert) return b.take_invalid;
    if (b.blob_base != nullptr) {
        if (b.res_slot == nullptr) return true;
        if (b.res_slot[e] >= 0) return true;
        return b.fallback_blobs != nullptr && b.fallback_blobs[e] != 0u;
    }
    return b.codes_ptrs != nullptr && b.scale_ptrs != nullptr && b.codes_ptrs[e] != 0u && b.scale_ptrs[e] != 0u;
}

template<int K_CAP, int WG>
struct MoeDirectPackUniqueKernel {
    static constexpr int kWg = WG;
    const int32_t* expert_ids;
    uint32_t* d_n_entries;
    MoeDedupEntry* entries;
    uint32_t n_slots;
    uint32_t n_expert;
    sycl::local_accessor<int32_t, 1> s_eid;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));

        int32_t my_e = -1;
        if (tid < n_slots) {
            const int32_t raw = expert_ids[tid];
            my_e = (raw >= 0 && static_cast<uint32_t>(raw) < n_expert) ? raw : -1;
            s_eid[tid] = my_e;
        }
        sycl::group_barrier(grp);

        uint32_t is_head = 0u;
        uint32_t my_cnt = 0u;
        uint32_t my_packed = 0u;
        uint32_t my_packed_hi = 0u;
        if (tid < n_slots) {
            uint32_t prev = 0u;
            for (uint32_t j = 0u; j < tid; ++j) {
                if (s_eid[j] == my_e) ++prev;
            }
            if ((prev % static_cast<uint32_t>(K_CAP)) == 0u) {
                is_head = 1u;
                my_packed = tid & 0xFFu;
                my_cnt = 1u;
                for (uint32_t j = tid + 1u; j < n_slots && my_cnt < static_cast<uint32_t>(K_CAP); ++j) {
                    if (s_eid[j] == my_e) {
                        if (my_cnt < 4u) {
                            my_packed |= ((j & 0xFFu) << (my_cnt * 8u));
                        } else {
                            my_packed_hi |= ((j & 0xFFu) << ((my_cnt - 4u) * 8u));
                        }
                        ++my_cnt;
                    }
                }
            }
        }

        const uint32_t hi = (is_head != 0u && my_cnt >= 2u) ? 1u : 0u;
        const uint32_t lo = (is_head != 0u && my_cnt == 1u) ? 1u : 0u;
        const uint32_t hl = (hi << 16u) | lo;
        const uint32_t inc = sycl::inclusive_scan_over_group(grp, hl, sycl::plus<uint32_t>());
        const uint32_t tot = sycl::group_broadcast(grp, inc, static_cast<size_t>(kWg - 1));
        const uint32_t tot_hi = tot >> 16u;
        const uint32_t tot_lo = tot & 0xFFFFu;
        if (hi != 0u) {
            entries[(inc >> 16u) - 1u] = MoeDedupEntry{my_e, my_cnt, my_packed, my_packed_hi};
        } else if (lo != 0u) {
            entries[tot_hi + (inc & 0xFFFFu) - 1u] = MoeDedupEntry{my_e, my_cnt, my_packed, my_packed_hi};
        }
        if (tid == 0u) {
            *d_n_entries = tot_hi + tot_lo;
        }
    }
};

// Shared O(n_slots) bitmask+popcount+scan+ctz emitter used by both standalone MoeDirectPackUniqueBitmaskKernel and
// fused MoeRouteAndPackDedupKernel once s_bm[0..(n_expert+1)*N_WORDS) holds slot bitmasks per expert (+1 invalid bin).
template<int K_CAP, int N_WORDS, int WG>
inline void bitmask_pack_unique_from_slm(const sycl::group<1>& grp, uint32_t tid, uint32_t n_expert,
                                         uint32_t* d_n_entries, MoeDedupEntry* entries,
                                         const sycl::local_accessor<uint32_t, 1>& s_bm) {
    const uint32_t n_buckets = n_expert + 1u;
    constexpr int kPasses = 3;   // WG = 256 covers n_expert <= 512 (n_buckets <= 513)
    uint32_t m[kPasses][N_WORDS]{};
    uint32_t cnt_p[kPasses]{};
    uint32_t my_hi = 0u;
    uint32_t my_lo = 0u;
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const uint32_t b = tid + static_cast<uint32_t>(p) * static_cast<uint32_t>(WG);
        if (b < n_buckets) {
            uint32_t c = 0u;
            const uint32_t base = b * static_cast<uint32_t>(N_WORDS);
#pragma unroll
            for (int w = 0; w < N_WORDS; ++w) {
                const uint32_t v = s_bm[base + static_cast<uint32_t>(w)];
                m[p][w] = v;
                c += static_cast<uint32_t>(sycl::popcount(v));
            }
            cnt_p[p] = c;
            if (c > 0u) {
                const uint32_t full = c / static_cast<uint32_t>(K_CAP);
                const uint32_t rem = c % static_cast<uint32_t>(K_CAP);
                my_hi += full + (rem >= 2u ? 1u : 0u);
                my_lo += (rem == 1u ? 1u : 0u);
            }
        }
    }
    const uint32_t hl = (my_hi << 16u) | my_lo;
    const uint32_t inc = sycl::inclusive_scan_over_group(grp, hl, sycl::plus<uint32_t>());
    const uint32_t tot = sycl::group_broadcast(grp, inc, static_cast<size_t>(WG - 1));
    const uint32_t tot_hi = tot >> 16u;
    const uint32_t tot_lo = tot & 0xFFFFu;
    uint32_t out_hi = (inc >> 16u) - my_hi;
    uint32_t out_lo = tot_hi + (inc & 0xFFFFu) - my_lo;
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        if (cnt_p[p] > 0u) {
            const uint32_t b = tid + static_cast<uint32_t>(p) * static_cast<uint32_t>(WG);
            const int32_t eid = (b < n_expert) ? static_cast<int32_t>(b) : -1;
            uint32_t chunk_cnt = 0u;
            uint32_t packed = 0u;
            uint32_t packed_hi = 0u;
#pragma unroll
            for (int w = 0; w < N_WORDS; ++w) {
                uint32_t bits = m[p][w];
                while (bits != 0u) {
                    const uint32_t bit = static_cast<uint32_t>(sycl::ctz(bits));
                    bits &= (bits - 1u);
                    const uint32_t slot = (static_cast<uint32_t>(w) << 5u) + bit;
                    if (chunk_cnt < 4u) {
                        packed |= (slot & 0xFFu) << (chunk_cnt * 8u);
                    } else {
                        packed_hi |= (slot & 0xFFu) << ((chunk_cnt - 4u) * 8u);
                    }
                    ++chunk_cnt;
                    if (chunk_cnt == static_cast<uint32_t>(K_CAP)) {
                        const uint32_t idx = (K_CAP >= 2) ? out_hi++ : out_lo++;
                        entries[idx] = MoeDedupEntry{eid, chunk_cnt, packed, packed_hi};
                        chunk_cnt = 0u;
                        packed = 0u;
                        packed_hi = 0u;
                    }
                }
            }
            if (chunk_cnt > 0u) {
                const uint32_t idx = (chunk_cnt >= 2u) ? out_hi++ : out_lo++;
                entries[idx] = MoeDedupEntry{eid, chunk_cnt, packed, packed_hi};
            }
        }
    }
    if (tid == 0u) {
        *d_n_entries = tot_hi + tot_lo;
    }
}

template<int K_CAP, int N_WORDS>
struct MoeDirectPackUniqueBitmaskKernel {
    static constexpr int kWg = 256;
    const int32_t* expert_ids;
    uint32_t* d_n_entries;
    MoeDedupEntry* entries;
    uint32_t n_slots;
    uint32_t n_expert;
    sycl::local_accessor<uint32_t, 1> s_bm;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));
        const uint32_t total_words = (n_expert + 1u) * static_cast<uint32_t>(N_WORDS);
        for (uint32_t i = tid; i < total_words; i += static_cast<uint32_t>(kWg)) s_bm[i] = 0u;
        sycl::group_barrier(grp);

        if (tid < n_slots) {
            const int32_t raw = expert_ids[tid];
            const uint32_t b =
                (raw >= 0 && static_cast<uint32_t>(raw) < n_expert) ? static_cast<uint32_t>(raw) : n_expert;
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                lref(s_bm[b * static_cast<uint32_t>(N_WORDS) + (tid >> 5u)]);
            lref.fetch_or(1u << (tid & 31u));
        }
        sycl::group_barrier(grp);

        bitmask_pack_unique_from_slm<K_CAP, N_WORDS, kWg>(grp, tid, n_expert, d_n_entries, entries, s_bm);
    }
};

// 1-dispatch fused small-batch router top-k + bitmask/popcount dedup packing for T = 2..8, T * top_k <= 128,
// n_expert <= 512. Runs top10_token across sub-groups 0..T-1, writes SLM bitmasks directly from winning expert IDs in
// registers, and emits compacted MoeDedupEntry[] in one work-group without global round-trip.
template<int NPL, int SG, int K_CAP, int N_WORDS>
struct MoeRouteAndPackDedupKernel {
    static constexpr int kWg = 256;
    const float* logits;
    int32_t* ids;
    float* weights;
    uint32_t* d_n_entries;
    MoeDedupEntry* entries;
    int T;
    int n_expert;
    int top_k;
    bool norm;
    float scale;
    int ced_native_k;
    float ced_theta;
    sycl::local_accessor<uint32_t, 1> s_bm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const auto grp = it.get_group();
            const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));
            const uint32_t ne = static_cast<uint32_t>(n_expert);
            const uint32_t total_words = (ne + 1u) * static_cast<uint32_t>(N_WORDS);
            for (uint32_t i = tid; i < total_words; i += static_cast<uint32_t>(kWg)) s_bm[i] = 0u;
            sycl::group_barrier(grp);

            const sycl::sub_group sg = it.get_sub_group();
            const int tok = static_cast<int>(sg.get_group_linear_id());
            const int lane = static_cast<int>(sg.get_local_linear_id());
            if (tok < T) {
                int32_t picked_id = -1;
                router_detail::top10_token<NPL, SG>(
                    sg, logits + static_cast<size_t>(tok) * static_cast<size_t>(n_expert),
                    ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k),
                    weights + static_cast<size_t>(tok) * static_cast<size_t>(top_k), nullptr, nullptr, n_expert,
                    top_k, norm, scale, ced_native_k, ced_theta, &picked_id);
                if (lane < top_k) {
                    const uint32_t slot = static_cast<uint32_t>(tok * top_k + lane);
                    const uint32_t b =
                        (picked_id >= 0 && static_cast<uint32_t>(picked_id) < ne) ? static_cast<uint32_t>(picked_id)
                                                                                  : ne;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>
                        lref(s_bm[b * static_cast<uint32_t>(N_WORDS) + (slot >> 5u)]);
                    lref.fetch_or(1u << (slot & 31u));
                }
            }
            sycl::group_barrier(grp);

            bitmask_pack_unique_from_slm<K_CAP, N_WORDS, kWg>(grp, tid, ne, d_n_entries, entries, s_bm);
        }
    }
};

static constexpr int kMaxPackBuckets = 12;

template<int K_CAP, int WG>
struct MoeDirectPackBucketsKernel {
    static constexpr int kWg = WG;
    static constexpr int32_t kSkipExpert = -2;
    const int32_t* expert_ids;
    uint32_t* d_n_entries;
    MoeDedupEntry* entries;
    uint32_t n_slots;
    uint32_t n_expert;
    uint32_t stride_ent;
    MoeBucketLiveDev b0;
    MoeBucketLiveDev b1;
    MoeBucketLiveDev b2;
    MoeBucketLiveDev b3;
    MoeBucketLiveDev b4;
    MoeBucketLiveDev b5;
    MoeBucketLiveDev b6;
    MoeBucketLiveDev b7;
    MoeBucketLiveDev b8;
    MoeBucketLiveDev b9;
    MoeBucketLiveDev b10;
    MoeBucketLiveDev b11;
    sycl::local_accessor<int32_t, 1> s_eid;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const auto grp = it.get_group();
        const uint32_t bi = static_cast<uint32_t>(it.get_group(0));
        const uint32_t tid = static_cast<uint32_t>(it.get_local_id(0));

        MoeBucketLiveDev b{};
        if (bi == 0u) b = b0;
        else if (bi == 1u) b = b1;
        else if (bi == 2u) b = b2;
        else if (bi == 3u) b = b3;
        else if (bi == 4u) b = b4;
        else if (bi == 5u) b = b5;
        else if (bi == 6u) b = b6;
        else if (bi == 7u) b = b7;
        else if (bi == 8u) b = b8;
        else if (bi == 9u) b = b9;
        else if (bi == 10u) b = b10;
        else b = b11;

        int32_t my_e = kSkipExpert;
        if (tid < n_slots) {
            const int32_t raw = expert_ids[tid];
            const int32_t norm = (raw >= 0 && static_cast<uint32_t>(raw) < n_expert) ? raw : -1;
            my_e = bucket_live_dev(b, norm) ? norm : kSkipExpert;
            s_eid[tid] = my_e;
        }
        sycl::group_barrier(grp);

        uint32_t is_head = 0u;
        uint32_t my_cnt = 0u;
        uint32_t my_packed = 0u;
        uint32_t my_packed_hi = 0u;
        if (tid < n_slots && my_e != kSkipExpert) {
            uint32_t prev = 0u;
            for (uint32_t j = 0u; j < tid; ++j) {
                if (s_eid[j] == my_e) ++prev;
            }
            if ((prev % static_cast<uint32_t>(K_CAP)) == 0u) {
                is_head = 1u;
                my_packed = tid & 0xFFu;
                my_cnt = 1u;
                for (uint32_t j = tid + 1u; j < n_slots && my_cnt < static_cast<uint32_t>(K_CAP); ++j) {
                    if (s_eid[j] == my_e) {
                        if (my_cnt < 4u) {
                            my_packed |= ((j & 0xFFu) << (my_cnt * 8u));
                        } else {
                            my_packed_hi |= ((j & 0xFFu) << ((my_cnt - 4u) * 8u));
                        }
                        ++my_cnt;
                    }
                }
            }
        }

        const uint32_t hi = (is_head != 0u && my_cnt >= 2u) ? 1u : 0u;
        const uint32_t lo = (is_head != 0u && my_cnt == 1u) ? 1u : 0u;
        const uint32_t hl = (hi << 16u) | lo;
        const uint32_t inc = sycl::inclusive_scan_over_group(grp, hl, sycl::plus<uint32_t>());
        const uint32_t tot = sycl::group_broadcast(grp, inc, static_cast<size_t>(kWg - 1));
        const uint32_t tot_hi = tot >> 16u;
        const uint32_t tot_lo = tot & 0xFFFFu;
        const size_t base = static_cast<size_t>(bi) * static_cast<size_t>(stride_ent);
        if (hi != 0u) {
            entries[base + static_cast<size_t>((inc >> 16u) - 1u)] =
                MoeDedupEntry{my_e, my_cnt, my_packed, my_packed_hi};
        } else if (lo != 0u) {
            entries[base + static_cast<size_t>(tot_hi + (inc & 0xFFFFu) - 1u)] =
                MoeDedupEntry{my_e, my_cnt, my_packed, my_packed_hi};
        }
        if (tid == 0u) {
            d_n_entries[bi] = tot_hi + tot_lo;
        }
    }
};

template<int B, bool ROW_F32, int KW, int SG, bool M24, int K_CAP>
struct IqrMoeDirectMadDedupKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const uint32_t* d_n_entries;
    const MoeDedupEntry* entries;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = w.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t u = gid / n_rt;
            if (u >= *d_n_entries) return;
            const uint32_t rt = gid - u * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));

            const int32_t e = entries[u].expert_id;
            const uint32_t cnt = entries[u].cnt;
            const uint32_t sp = entries[u].slots_packed;
            if (cnt == 0u) return;
            if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) {
                if (tid < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    for (uint32_t m = 0u; m < cnt && m < static_cast<uint32_t>(K_CAP); ++m) {
                        store_val(y_f32, y_bf16, ldy, (sp >> (m * 8u)) & 0xFFu, r, 0.0f);
                    }
                }
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(w, e, c)) {
                if (zero_missing && tid < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    for (uint32_t m = 0u; m < cnt && m < static_cast<uint32_t>(K_CAP); ++m) {
                        store_val(y_f32, y_bf16, ldy, (sp >> (m * 8u)) & 0xFFu, r, 0.0f);
                    }
                }
                return;
            }

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;

            auto emit_slot = [&](uint32_t slot_m, const float (&a)[16], bool need_post_barrier) {
                const float rv = reduce16_rows<SG>(sg, lane, a);
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            const float rs =
                                ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                            store_val(y_f32, y_bf16, ldy, slot_m, r, rv * rs);
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                        store_val(y_f32, y_bf16, ldy, slot_m, r, rv * rs);
                    }
                } else {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                        }
                    } else {
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        float sum = 0.0f;
#pragma unroll
                        for (int wv = 0; wv < KW; ++wv) {
                            sum += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                        }
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        if constexpr (ROW_F32) sum *= eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r);
                        store_val(y_f32, y_bf16, ldy, slot_m, r, sum);
                    }
                    if (need_post_barrier) sycl::group_barrier(it.get_group());
                }
            };

            if (cnt == 1u) {
                const uint32_t sl0 = sp & 0xFFu;
                const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
                float acc0[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) acc0[q] = 0.0f;

                RawUnit<B, true> cur[kVlanesPerLane];
                RawUnit<B, true> nxt[kVlanesPerLane];
#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vlane,
                                                  static_cast<uint32_t>(wave) < c.nkb);
                }

                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    if (kb + static_cast<uint32_t>(KW) < c.nkb) {
#pragma unroll
                        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                            nxt[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt,
                                                          kb + static_cast<uint32_t>(KW), vlane, true);
                        }
                    }
                    const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                    const float cf_as0 =
                        ROW_F32 ? (eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) * as0) : as0;
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        uint32_t cw[4][RawUnit<B, true>::NW];
                        uint32_t mw[4][RawUnit<B, true>::NW];
                        build_trellis_columns<B>(cur[vl], cw);
                        build_trellis_mids<B>(cw, mw);

                        const size_t xoff0 = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) +
                                             static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(xq + xoff0);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        uint32_t xs_rep0[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));

#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            const int r_loc = 15 - q;
                            int d0 = -xsum0;
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t h =
                                    mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                                d0 = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep0[e4]), d0);
                            }
                            const float sc0 =
                                ROW_F32 ? cf_as0
                                        : (eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb) * as0);
                            acc0[r_loc] = sycl::fma(static_cast<float>(d0), sc0, acc0[r_loc]);
                        }
                        cur[vl] = nxt[vl];
                    }
                }
                emit_slot(sl0, acc0, false);
                return;
            }

            if (K_CAP == 2 || cnt == 2u) {
                const uint32_t sl0 = sp & 0xFFu;
                const uint32_t sl1 = (sp >> 8u) & 0xFFu;
                const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                float acc0[16];
                float acc1[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                }

                if constexpr (SG == 16 || B >= 4) {
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
#pragma unroll
                        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                            const RawUnit<B, true> raw =
                                fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                            uint32_t cw[4][RawUnit<B, true>::NW];
                            uint32_t mw[4][RawUnit<B, true>::NW];
                            build_trellis_columns<B>(raw, cw);
                            build_trellis_mids<B>(cw, mw);

                            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                            const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(
                                xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                            const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                                xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                            const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                            const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                            uint32_t xs_rep0[4];
                            uint32_t xs_rep1[4];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                                xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                            }

#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                const int r_loc = 15 - q;
                                int d0 = -xsum0;
                                int d1 = -xsum1;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const int h = static_cast<int>(
                                        mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                                    d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                                    d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                                }
                                const float fold_r =
                                    ROW_F32 ? 1.0f : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                                acc0[r_loc] =
                                    sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                                acc1[r_loc] =
                                    sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                            }
                        }
                    }
                } else {
                    RawUnit<B, true> cur[kVlanesPerLane];
                    RawUnit<B, true> nxt[kVlanesPerLane];
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave),
                                                      vlane, static_cast<uint32_t>(wave) < c.nkb);
                    }

                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        if (kb + static_cast<uint32_t>(KW) < c.nkb) {
#pragma unroll
                            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                                nxt[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt,
                                                              kb + static_cast<uint32_t>(KW), vlane, true);
                            }
                        }
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
#pragma unroll
                        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                            uint32_t cw[4][RawUnit<B, true>::NW];
                            uint32_t mw[4][RawUnit<B, true>::NW];
                            build_trellis_columns<B>(cur[vl], cw);
                            build_trellis_mids<B>(cw, mw);

                            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                            const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(
                                xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                            const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                                xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                            const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                            const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                            uint32_t xs_rep0[4];
                            uint32_t xs_rep1[4];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                                xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                            }

#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                const int r_loc = 15 - q;
                                int d0 = -xsum0;
                                int d1 = -xsum1;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const int h = static_cast<int>(
                                        mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                                    d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                                    d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                                }
                                const float fold_r =
                                    ROW_F32 ? 1.0f : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                                acc0[r_loc] =
                                    sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                                acc1[r_loc] =
                                    sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                            }
                            cur[vl] = nxt[vl];
                        }
                    }
                }
                emit_slot(sl0, acc0, true);
                emit_slot(sl1, acc1, false);
                return;
            }

            if constexpr (K_CAP == 4) {
                const uint32_t sl0 = sp & 0xFFu;
                const uint32_t sl1 = (sp >> 8u) & 0xFFu;
                const uint32_t sl2 = (sp >> 16u) & 0xFFu;
                const uint32_t sl3 = (sp >> 24u) & 0xFFu;
                const bool has3 = (cnt >= 4u);
                const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                const uint32_t tok2 = a_sorted ? sl2 : (sl2 / top_k);
                const uint32_t tok3 = has3 ? (a_sorted ? sl3 : (sl3 / top_k)) : 0u;
                float acc0[16];
                float acc1[16];
                float acc2[16];
                float acc3[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                    acc2[q] = 0.0f;
                    acc3[q] = 0.0f;
                }

                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    const float fold_kb =
                        ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                    const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                    const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                    const float as2 = eval_act_scale(c, xs, static_cast<int>(tok2), kb);
                    const float as3 = has3 ? eval_act_scale(c, xs, static_cast<int>(tok3), kb) : 0.0f;
                    const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                    const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
                    const float cf_as2 = ROW_F32 ? (fold_kb * as2) : as2;
                    const float cf_as3 = ROW_F32 ? (fold_kb * as3) : as3;
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        const RawUnit<B, true> raw =
                            fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                        uint32_t cw[4][RawUnit<B, true>::NW];
                        uint32_t mw[4][RawUnit<B, true>::NW];
                        build_trellis_columns<B>(raw, cw);
                        build_trellis_mids<B>(cw, mw);

                        const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv2 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok2) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv3 = has3 ? *reinterpret_cast<const uint32_t*>(
                                                        xq + static_cast<size_t>(tok3) * static_cast<size_t>(c.K) +
                                                        base_k)
                                                  : 0u;
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                        const int xsum2 = xe::dp4a(static_cast<int>(xv2), 0x7E7E7E7E, 0);
                        const int xsum3 = has3 ? xe::dp4a(static_cast<int>(xv3), 0x7E7E7E7E, 0) : 0;

#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            const int r_loc = 15 - q;
                            int d0 = -xsum0;
                            int d1 = -xsum1;
                            int d2 = -xsum2;
                            int d3 = -xsum3;
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const int h = static_cast<int>(
                                    mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                                d0 = xe::dp4a(h, static_cast<int>(splat_byte(xv0, static_cast<uint32_t>(e4))), d0);
                                d1 = xe::dp4a(h, static_cast<int>(splat_byte(xv1, static_cast<uint32_t>(e4))), d1);
                                d2 = xe::dp4a(h, static_cast<int>(splat_byte(xv2, static_cast<uint32_t>(e4))), d2);
                                d3 = xe::dp4a(h, static_cast<int>(splat_byte(xv3, static_cast<uint32_t>(e4))), d3);
                            }
                            const float fold_r =
                                ROW_F32 ? 1.0f : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                            acc0[r_loc] =
                                sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                            acc1[r_loc] =
                                sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                            acc2[r_loc] =
                                sycl::fma(static_cast<float>(d2), ROW_F32 ? cf_as2 : (fold_r * as2), acc2[r_loc]);
                            if (has3) {
                                acc3[r_loc] =
                                    sycl::fma(static_cast<float>(d3), ROW_F32 ? cf_as3 : (fold_r * as3), acc3[r_loc]);
                            }
                        }
                    }
                }
                emit_slot(sl0, acc0, true);
                emit_slot(sl1, acc1, true);
                emit_slot(sl2, acc2, has3);
                if (has3) emit_slot(sl3, acc3, false);
            }
        }
    }
};

// Fused W2 Down + Router-weighted Combine + optional Shared/Residual epilogue for decode when the output grid
// `T * (N / 16)` saturates the device's compute units on its own. Keeps a single 16-float accumulator array per lane
// (matching IqrMoeDirectMadKernel's register footprint) and applies ROW_F32 row scales on the 16 reduced outputs only.
template<int B, bool ROW_F32, int KW, int SG, bool M24>
struct IqrMoeDirectMadFusedCombineKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    const float* router_w;
    const float* shared_f32;
    const uint16_t* shared_bf16;
    const float* shared_gate;
    float* out_f32;
    uint16_t* out_bf16;
    int64_t ld_out;
    uint32_t T;
    uint32_t top_k;
    bool add_out;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = w.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t t = gid / n_rt;
            if (t >= T) return;
            const uint32_t rt = gid - t * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());

            float acc[16];
            if constexpr (!ROW_F32) {
#pragma unroll
                for (int q = 0; q < 16; ++q) acc[q] = 0.0f;
            }
            float sum_tot = 0.0f;

            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t s = t * top_k + k;
                const int32_t e = expert_ids[s];
                DevCtx c{};
                if (!resolve_expert_dev(w, e, c)) continue;

                const float rw_k = router_w[s];
                const uint32_t st_mask = (1u << c.state_bits) - 1u;
                const uint32_t a24 = c.mad_a24;
                const uint32_t mb = c.mad_b;

                if constexpr (ROW_F32) {
#pragma unroll
                    for (int q = 0; q < 16; ++q) acc[q] = 0.0f;
                }

                RawUnit<B, true> cur[kVlanesPerLane];
                RawUnit<B, true> nxt[kVlanesPerLane];
#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vlane,
                                                  static_cast<uint32_t>(wave) < c.nkb);
                }

                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    if (kb + static_cast<uint32_t>(KW) < c.nkb) {
#pragma unroll
                        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                            nxt[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt,
                                                          kb + static_cast<uint32_t>(KW), vlane, true);
                        }
                    }
                    const float as = eval_act_scale(c, xs, static_cast<int>(s), kb);
                    const float cf_as =
                        ROW_F32 ? (eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) * as) : (as * rw_k);
                    float ws_lane = cf_as;
                    if constexpr (!ROW_F32) {
                        const uint32_t lr = static_cast<uint32_t>(lane & 15);
                        ws_lane = eval_fold_scale_dyn(c, row0 + lr, kb) * cf_as;
                    }

#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        uint32_t cw[4][RawUnit<B, true>::NW];
                        uint32_t mw[4][RawUnit<B, true>::NW];
                        build_trellis_columns<B>(cur[vl], cw);
                        build_trellis_mids<B>(cw, mw);

                        const size_t xoff = static_cast<size_t>(s) * static_cast<size_t>(c.K) +
                                            static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                        const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
                        uint32_t xs_rep[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            const int r_loc = 15 - q;
                            int d = -xsum;
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t h =
                                    mad_hash_t<M24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                                d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                            }
                            const float sc =
                                ROW_F32 ? cf_as : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                            acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                        }
                        cur[vl] = nxt[vl];
                    }
                }

                if constexpr (ROW_F32) {
                    const float rv = reduce16_rows<SG>(sg, lane, acc);
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                        }
                    } else {
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        float sum_k = 0.0f;
#pragma unroll
                        for (int wv = 0; wv < KW; ++wv) {
                            sum_k += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                        }
                        const float rsc =
                            rw_k *
                            eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0 + static_cast<uint32_t>(tid));
                        sum_tot = sycl::fma(sum_k, rsc, sum_tot);
                    }
                    sycl::group_barrier(it.get_group());
                }
            }

            if constexpr (!ROW_F32) {
                const float rv = reduce16_rows<SG>(sg, lane, acc);
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                } else {
                    s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                }
                sycl::group_barrier(it.get_group());
                if (tid < 16) {
#pragma unroll
                    for (int wv = 0; wv < KW; ++wv) {
                        sum_tot += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                    }
                }
            }

            if (tid < 16) {
                float sum = sum_tot;
                const uint32_t r = row0 + static_cast<uint32_t>(tid);
                const size_t ooff = static_cast<size_t>(t) * static_cast<size_t>(ld_out) + static_cast<size_t>(r);
                if (add_out) {
                    if (out_bf16 != nullptr) sum += dev_f32_from_bf16(out_bf16[ooff]);
                    else sum += out_f32[ooff];
                }
                if (shared_f32 != nullptr || shared_bf16 != nullptr) {
                    const float sh_scale =
                        shared_gate != nullptr ? (1.0f / (1.0f + sycl::exp(-shared_gate[t]))) : 1.0f;
                    const size_t soff = static_cast<size_t>(t) * static_cast<size_t>(w.N) + static_cast<size_t>(r);
                    const float sv =
                        shared_bf16 != nullptr ? dev_f32_from_bf16(shared_bf16[soff]) : shared_f32[soff];
                    sum = sycl::fma(sv, sh_scale, sum);
                }
                if (out_bf16 != nullptr) out_bf16[ooff] = dev_bf16_from_f32(sum);
                else out_f32[ooff] = sum;
            }
        }
    }
};

struct IqrMoeDirectI8Kernel {
    static constexpr int kWg = 128;  // 4 rows/WG x 32 lanes
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t n_slots;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const uint32_t n_rg = (w.N + 3u) / 4u;
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t slot = gid / n_rg;
        if (slot >= n_slots) return;
        const uint32_t rg = gid - slot * n_rg;
        const uint32_t r = rg * 4u + static_cast<uint32_t>(sgid);
        if (r >= w.N) return;

        const int32_t e = expert_ids[slot];
        if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) {
            if (lane == 0) store_val(y_f32, y_bf16, ldy, slot, r, 0.0f);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(w, e, c)) {
            if (zero_missing && lane == 0) store_val(y_f32, y_bf16, ldy, slot, r, 0.0f);
            return;
        }
        const uint32_t tok = a_sorted ? slot : (slot / top_k);
        const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32) + static_cast<size_t>(r) * static_cast<size_t>(c.K);
        const int8_t* xr = xq + static_cast<size_t>(tok) * static_cast<size_t>(c.K);
        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        float acc = 0.0f;
        if (!g256) {
            const uint32_t ngrp = c.nkb;
            const auto* sr = static_cast<const uint16_t*>(c.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
            const float* xsr = xs + static_cast<size_t>(tok) * static_cast<size_t>(ngrp);
            for (uint32_t g = 0u; g < ngrp; ++g) {
                const size_t off = static_cast<size_t>(g) * 128u + static_cast<size_t>(lane) * 4u;
                const int wv = *reinterpret_cast<const int*>(w8 + off);
                const int xv = *reinterpret_cast<const int*>(xr + off);
                const int d = xe::dp4a(wv, xv, 0);
                acc = sycl::fma(static_cast<float>(d), dev_f32_from_bf16(sr[g]) * xsr[g], acc);
            }
        } else {
            const uint32_t ngrp = c.nkb >> 1;
            const auto* sr = static_cast<const uint8_t*>(c.scale) + static_cast<size_t>(r) * static_cast<size_t>(ngrp);
            const float r_s2 = dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r]);
            const float* xsr = xs + static_cast<size_t>(tok) * static_cast<size_t>(ngrp);
            for (uint32_t g = 0u; g < ngrp; ++g) {
                const size_t off = static_cast<size_t>(g) * 256u + static_cast<size_t>(lane) * 8u;
                const u32x2 wv = *reinterpret_cast<const u32x2*>(w8 + off);
                const u32x2 xv = *reinterpret_cast<const u32x2*>(xr + off);
                int d = xe::dp4a(static_cast<int>(wv[0]), static_cast<int>(xv[0]), 0);
                d = xe::dp4a(static_cast<int>(wv[1]), static_cast<int>(xv[1]), d);
                acc = sycl::fma(static_cast<float>(d), static_cast<float>(sr[g]) * r_s2 * xsr[g], acc);
            }
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) store_val(y_f32, y_bf16, ldy, slot, r, sum);
    }
};

template<int B, int KIND_V>
struct IqrMoeDirectLutKernel {
    static constexpr int KW = 4;
    static constexpr int kWg = KW * 32;
    static constexpr bool IS_TR = (KIND_V == static_cast<int>(Kind::TrellisLut));
    static constexpr bool IS_ZERO = (KIND_V == static_cast<int>(Kind::Zero));
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t n_slots;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<int8_t, 1> s_lut;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t n_rt = w.N / 16u;
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t slot = gid / n_rt;
        if (slot >= n_slots) return;
        const uint32_t rt = gid - slot * n_rt;
        const uint32_t row0 = rt * 16u;
        const int tid = static_cast<int>(it.get_local_id(0));

        const int32_t e = expert_ids[slot];
        if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) {
            if (tid < 16) store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(w, e, c)) {
            if (zero_missing && tid < 16) store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
            return;
        }

        if constexpr (!IS_ZERO) {
            const uint32_t ntab = IS_TR ? (1u << c.state_bits) : 256u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < ntab; i += static_cast<uint32_t>(kWg)) {
                s_lut[i] = c.lut[i];
            }
            sycl::group_barrier(it.get_group());
        }

        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wave = static_cast<int>(sg.get_group_linear_id());
        const uint32_t tok = a_sorted ? slot : (slot / top_k);
        const int8_t* lut_ptr = IS_ZERO ? nullptr : &s_lut[0];

        float acc[16];
#pragma unroll
        for (int q = 0; q < 16; ++q) acc[q] = 0.0f;

        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            const auto raw =
                fetch_unit<B, IS_TR>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
            uint32_t wt[16];
            if constexpr (IS_TR) decode_trellis_unit_i8<B, false>(raw, c, lut_ptr, wt);
            else decode_scalar_unit_i8<B, IS_ZERO>(raw, c, lut_ptr, rt, kb, wt);
            const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const int xv = *reinterpret_cast<const int*>(xq + xoff);
            const float as = eval_act_scale(c, xs, static_cast<int>(tok), kb);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int d = xe::dp4a(static_cast<int>(wt[q]), xv, 0);
                const float ws = eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(q), kb);
                acc[q] = sycl::fma(static_cast<float>(d), ws * as, acc[q]);
            }
        }

        const float rv = reduce16_rows<32>(sg, lane, acc);
        if ((lane & 1) == 0) s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
        sycl::group_barrier(it.get_group());
        if (tid < 16) {
            float sum = 0.0f;
#pragma unroll
            for (int wv = 0; wv < KW; ++wv) sum += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
            const uint32_t r = row0 + static_cast<uint32_t>(tid);
            sum *= eval_row_scale_dyn(c, r);
            store_val(y_f32, y_bf16, ldy, slot, r, sum);
        }
    }
};

template<int G, int KBITS, bool ROW_F32, int KW, int SG>
struct IqrMoeDirectMadgKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    static constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    static constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    static constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    static constexpr uint32_t kStMask = 0xFFFu;
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t n_slots;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = w.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t slot = gid / n_rt;
            if (slot >= n_slots) return;
            const uint32_t rt = gid - slot * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));

            const int32_t e = expert_ids[slot];
            if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) {
                if (tid < 16) store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(w, e, c)) {
                if (zero_missing && tid < 16) {
                    store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
                }
                return;
            }

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t tok = a_sorted ? slot : (slot / top_k);

            float acc[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            if constexpr (SG == 16) {
                // Fuse both virtual lanes (lane and lane+16) per kb on SG=16: issues both MadG fetches concurrently
                // and accumulates into one integer dot per output row before halving select_from_group + FMA work.
                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    const float fold_kb =
                        ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                    const float as = eval_act_scale(c, xs, static_cast<int>(tok), kb);
                    const float cf_as = ROW_F32 ? (fold_kb * as) : as;
                    float ws_lane = cf_as;
                    if constexpr (!ROW_F32) {
                        const uint32_t lr = static_cast<uint32_t>(lane & 15);
                        ws_lane = eval_fold_scale_dyn(c, row0 + lr, kb) * as;
                    }
                    const uint32_t vl0 = static_cast<uint32_t>(lane);
                    const uint32_t vl1 = static_cast<uint32_t>(lane + 16);
                    const MadgRawUnit<G, KBITS> raw0 =
                        fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl0, true);
                    const MadgRawUnit<G, KBITS> raw1 =
                        fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl1, true);
                    const size_t xbase =
                        static_cast<size_t>(tok) * static_cast<size_t>(c.K) + static_cast<size_t>(kb) * kBlockK;
                    const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(xq + xbase + static_cast<size_t>(vl0) * 4u);
                    const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(xq + xbase + static_cast<size_t>(vl1) * 4u);
                    const int xsum = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0) +
                                     xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                    uint32_t xr0[4], xr1[4];
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        xr0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                        xr1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                    }
                    uint32_t st0[4] = {0u, 0u, 0u, 0u};
                    uint32_t st1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (int p = 0; p < kPrev; ++p) {
                        const uint32_t pk0 = raw0.prev[p];
                        const uint32_t pk1 = raw1.prev[p];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                                       ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                      kStMask;
                            st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                                       ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                      kStMask;
                        }
                    }
#pragma unroll
                    for (int s = 0; s < kS; ++s) {
                        const uint32_t pk0 = raw0.cur[s];
                        const uint32_t pk1 = raw1.cur[s];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                                       ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                      kStMask;
                            st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                                       ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                      kStMask;
                        }
#pragma unroll
                        for (int j = 0; j < G; ++j) {
                            const int r_loc = s * G + j;
                            const uint32_t aj = c.mad_a_g[j];
                            const uint32_t bj = c.mad_b_g[j];
                            int d = -xsum;
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                d = xe::dp4a(static_cast<int>(mad_hash24(st0[e4], aj, bj)), static_cast<int>(xr0[e4]), d);
                                d = xe::dp4a(static_cast<int>(mad_hash24(st1[e4], aj, bj)), static_cast<int>(xr1[e4]), d);
                            }
                            const float sc =
                                ROW_F32 ? cf_as : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                            acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                        }
                    }
                }
            } else if constexpr (G == 2) {
                // Single-buffered for wide G==2 units on SG=32 (avoids pushing SM89 regs 64->80 / RDNA4 VGPRs > 128).
                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    const float fold_kb =
                        ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                    const float as = eval_act_scale(c, xs, static_cast<int>(tok), kb);
                    const float cf_as = ROW_F32 ? (fold_kb * as) : as;
                    float ws_lane = cf_as;
                    if constexpr (!ROW_F32) {
                        const uint32_t lr = static_cast<uint32_t>(lane & 15);
                        ws_lane = eval_fold_scale_dyn(c, row0 + lr, kb) * as;
                    }
                    const MadgRawUnit<G, KBITS> raw =
                        fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane), true);
                    const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                        static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                    const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                    const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
                    uint32_t xs_rep[4];
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

                    uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (int p = 0; p < kPrev; ++p) {
                        const uint32_t pk = raw.prev[p];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                            st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                        }
                    }
#pragma unroll
                    for (int s = 0; s < kS; ++s) {
                        const uint32_t pk = raw.cur[s];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                            st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                        }
#pragma unroll
                        for (int j = 0; j < G; ++j) {
                            const int r_loc = s * G + j;
                            const uint32_t aj = c.mad_a_g[j];
                            const uint32_t bj = c.mad_b_g[j];
                            int d = -xsum;
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t h = mad_hash24(st[e4], aj, bj);
                                d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                            }
                            const float sc =
                                ROW_F32 ? cf_as : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                            acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                        }
                    }
                }
            } else {
                MadgRawUnit<G, KBITS> cur = fetch_madg_unit<G, KBITS>(
                    c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane),
                    static_cast<uint32_t>(wave) < c.nkb);
                MadgRawUnit<G, KBITS> nxt{};
                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                        nxt = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt,
                                                        kb + static_cast<uint32_t>(KW), static_cast<uint32_t>(lane),
                                                        true);
                    }
                    const float fold_kb =
                        ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                    const float as = eval_act_scale(c, xs, static_cast<int>(tok), kb);
                    const float cf_as = ROW_F32 ? (fold_kb * as) : as;
                    float ws_lane = cf_as;
                    if constexpr (!ROW_F32) {
                        const uint32_t lr = static_cast<uint32_t>(lane & 15);
                        ws_lane = eval_fold_scale_dyn(c, row0 + lr, kb) * as;
                    }
                    const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                        static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                    const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                    const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
                    uint32_t xs_rep[4];
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

                    uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                    for (int p = 0; p < kPrev; ++p) {
                        const uint32_t pk = cur.prev[p];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                            st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                        }
                    }
#pragma unroll
                    for (int s = 0; s < kS; ++s) {
                        const uint32_t pk = cur.cur[s];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                            st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                        }
#pragma unroll
                        for (int j = 0; j < G; ++j) {
                            const int r_loc = s * G + j;
                            const uint32_t aj = c.mad_a_g[j];
                            const uint32_t bj = c.mad_b_g[j];
                            int d = -xsum;
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t h = mad_hash24(st[e4], aj, bj);
                                d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                            }
                            const float sc =
                                ROW_F32 ? cf_as : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                            acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                        }
                    }
                    cur = nxt;
                }
            }

            const float rv = reduce16_rows<SG>(sg, lane, acc);
            if constexpr (KW == 1) {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                        store_val(y_f32, y_bf16, ldy, slot, r, rv * eval_row_scale_dyn(c, r));
                    }
                } else {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    store_val(y_f32, y_bf16, ldy, slot, r, rv * eval_row_scale_dyn(c, r));
                }
            } else {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                    }
                } else {
                    s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                }
                sycl::group_barrier(it.get_group());
                if (tid < 16) {
                    float sum = 0.0f;
#pragma unroll
                    for (int wv = 0; wv < KW; ++wv) {
                        sum += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                    }
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    sum *= eval_row_scale_dyn(c, r);
                    store_val(y_f32, y_bf16, ldy, slot, r, sum);
                }
            }
        }
    }
};

template<int G, int KBITS, bool ROW_F32, int KW, int SG, int K_CAP>
struct IqrMoeDirectMadgDedupKernel {
    static constexpr int kWg = KW * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    static constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    static constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    static constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    static constexpr uint32_t kStMask = 0xFFFu;
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const uint32_t* d_n_entries;
    const MoeDedupEntry* entries;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = w.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t u = gid / n_rt;
            if (u >= *d_n_entries) return;
            const uint32_t rt = gid - u * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));

            const int32_t e = entries[u].expert_id;
            const uint32_t cnt = entries[u].cnt;
            const uint32_t sp = entries[u].slots_packed;
            if (cnt == 0u) return;
            if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) {
                if (tid < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    for (uint32_t m = 0u; m < cnt && m < static_cast<uint32_t>(K_CAP); ++m) {
                        store_val(y_f32, y_bf16, ldy, (sp >> (m * 8u)) & 0xFFu, r, 0.0f);
                    }
                }
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(w, e, c)) {
                if (zero_missing && tid < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    for (uint32_t m = 0u; m < cnt && m < static_cast<uint32_t>(K_CAP); ++m) {
                        store_val(y_f32, y_bf16, ldy, (sp >> (m * 8u)) & 0xFFu, r, 0.0f);
                    }
                }
                return;
            }

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t lr = static_cast<uint32_t>(lane & 15);

            auto stage_slot = [&](int idx, const float (&a)[16], float& rv_out) {
                rv_out = reduce16_rows<SG>(sg, lane, a);
                if constexpr (KW > 1) {
                    const size_t base = static_cast<size_t>(idx * KW + wave) * 16u;
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) s_red[base + static_cast<size_t>(lane >> 1)] = rv_out;
                    } else {
                        s_red[base + static_cast<size_t>(lane)] = rv_out;
                    }
                }
            };
            auto reduce_staged = [&](int idx) -> float {
                float sum = 0.0f;
                const size_t base = static_cast<size_t>(idx * KW) * 16u + static_cast<size_t>(tid);
#pragma unroll
                for (int wv = 0; wv < KW; ++wv) sum += s_red[base + static_cast<size_t>(wv) * 16u];
                return sum;
            };

            if (cnt == 1u) {
                const uint32_t sl0 = sp & 0xFFu;
                const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
                float acc0[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) acc0[q] = 0.0f;

                if constexpr (SG == 16) {
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        float ws0 = cf_as0;
                        if constexpr (!ROW_F32) ws0 = eval_fold_scale_dyn(c, row0 + lr, kb) * as0;
                        const uint32_t vl0 = static_cast<uint32_t>(lane);
                        const uint32_t vl1 = static_cast<uint32_t>(lane + 16);
                        const MadgRawUnit<G, KBITS> raw0 =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl0, true);
                        const MadgRawUnit<G, KBITS> raw1 =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl1, true);
                        const size_t xbase =
                            static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + static_cast<size_t>(kb) * kBlockK;
                        const uint32_t xv0a =
                            *reinterpret_cast<const uint32_t*>(xq + xbase + static_cast<size_t>(vl0) * 4u);
                        const uint32_t xv0b =
                            *reinterpret_cast<const uint32_t*>(xq + xbase + static_cast<size_t>(vl1) * 4u);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0a), 0x7E7E7E7E, 0) +
                                          xe::dp4a(static_cast<int>(xv0b), 0x7E7E7E7E, 0);
                        uint32_t xr0a[4], xr0b[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            xr0a[e4] = splat_byte(xv0a, static_cast<uint32_t>(e4));
                            xr0b[e4] = splat_byte(xv0b, static_cast<uint32_t>(e4));
                        }
                        uint32_t st0[4] = {0u, 0u, 0u, 0u};
                        uint32_t st1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk0 = raw0.prev[p];
                            const uint32_t pk1 = raw1.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                                st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk0 = raw0.cur[s];
                            const uint32_t pk1 = raw1.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                                st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    d0 = xe::dp4a(static_cast<int>(mad_hash24(st0[e4], aj, bj)),
                                                  static_cast<int>(xr0a[e4]), d0);
                                    d0 = xe::dp4a(static_cast<int>(mad_hash24(st1[e4], aj, bj)),
                                                  static_cast<int>(xr0b[e4]), d0);
                                }
                                const float sc0 =
                                    ROW_F32 ? cf_as0 : sycl::select_from_group(sg, ws0, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] = sycl::fma(static_cast<float>(d0), sc0, acc0[r_loc]);
                            }
                        }
                    }
                } else if constexpr (G == 2) {
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        float ws0 = cf_as0;
                        if constexpr (!ROW_F32) ws0 = eval_fold_scale_dyn(c, row0 + lr, kb) * as0;
                        const MadgRawUnit<G, KBITS> raw =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane),
                                                      true);
                        const size_t xoff0 = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) +
                                             static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(xq + xoff0);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        uint32_t xs_rep0[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                        uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk = raw.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk = raw.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const uint32_t h = mad_hash24(st[e4], aj, bj);
                                    d0 = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep0[e4]), d0);
                                }
                                const float sc0 =
                                    ROW_F32 ? cf_as0 : sycl::select_from_group(sg, ws0, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] = sycl::fma(static_cast<float>(d0), sc0, acc0[r_loc]);
                            }
                        }
                    }
                } else {
                    MadgRawUnit<G, KBITS> cur = fetch_madg_unit<G, KBITS>(
                        c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane),
                        static_cast<uint32_t>(wave) < c.nkb);
                    MadgRawUnit<G, KBITS> nxt{};
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                            nxt = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt,
                                                            kb + static_cast<uint32_t>(KW),
                                                            static_cast<uint32_t>(lane), true);
                        }
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        float ws0 = cf_as0;
                        if constexpr (!ROW_F32) ws0 = eval_fold_scale_dyn(c, row0 + lr, kb) * as0;
                        const size_t xoff0 = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) +
                                             static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(xq + xoff0);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        uint32_t xs_rep0[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                        uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk = cur.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk = cur.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const uint32_t h = mad_hash24(st[e4], aj, bj);
                                    d0 = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep0[e4]), d0);
                                }
                                const float sc0 =
                                    ROW_F32 ? cf_as0 : sycl::select_from_group(sg, ws0, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] = sycl::fma(static_cast<float>(d0), sc0, acc0[r_loc]);
                            }
                        }
                        cur = nxt;
                    }
                }
                float rv0 = 0.0f;
                stage_slot(0, acc0, rv0);
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * eval_row_scale_dyn(c, r));
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * eval_row_scale_dyn(c, r));
                    }
                } else {
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        store_val(y_f32, y_bf16, ldy, sl0, r, reduce_staged(0) * eval_row_scale_dyn(c, r));
                    }
                }
                return;
            }

            if (K_CAP == 2 || cnt == 2u) {
                const uint32_t sl0 = sp & 0xFFu;
                const uint32_t sl1 = (sp >> 8u) & 0xFFu;
                const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                float acc0[16];
                float acc1[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                }
                if constexpr (SG == 16) {
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
                        float fold_lane = 1.0f;
                        if constexpr (!ROW_F32) fold_lane = eval_fold_scale_dyn(c, row0 + lr, kb);
                        const uint32_t vl0 = static_cast<uint32_t>(lane);
                        const uint32_t vl1 = static_cast<uint32_t>(lane + 16);
                        const MadgRawUnit<G, KBITS> raw0 =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl0, true);
                        const MadgRawUnit<G, KBITS> raw1 =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl1, true);
                        const size_t kb_off = static_cast<size_t>(kb) * kBlockK;
                        const size_t x0b = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + kb_off;
                        const size_t x1b = static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + kb_off;
                        const uint32_t xv0a = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(vl0) * 4u);
                        const uint32_t xv0b = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(vl1) * 4u);
                        const uint32_t xv1a = *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(vl0) * 4u);
                        const uint32_t xv1b = *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(vl1) * 4u);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0a), 0x7E7E7E7E, 0) +
                                          xe::dp4a(static_cast<int>(xv0b), 0x7E7E7E7E, 0);
                        const int xsum1 = xe::dp4a(static_cast<int>(xv1a), 0x7E7E7E7E, 0) +
                                          xe::dp4a(static_cast<int>(xv1b), 0x7E7E7E7E, 0);
                        uint32_t xr0a[4], xr0b[4], xr1a[4], xr1b[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            xr0a[e4] = splat_byte(xv0a, static_cast<uint32_t>(e4));
                            xr0b[e4] = splat_byte(xv0b, static_cast<uint32_t>(e4));
                            xr1a[e4] = splat_byte(xv1a, static_cast<uint32_t>(e4));
                            xr1b[e4] = splat_byte(xv1b, static_cast<uint32_t>(e4));
                        }
                        uint32_t st0[4] = {0u, 0u, 0u, 0u};
                        uint32_t st1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk0 = raw0.prev[p];
                            const uint32_t pk1 = raw1.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                                st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk0 = raw0.cur[s];
                            const uint32_t pk1 = raw1.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                                st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                                           ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                                          kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
                                int d1 = -xsum1;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const int h0 = static_cast<int>(mad_hash24(st0[e4], aj, bj));
                                    const int h1 = static_cast<int>(mad_hash24(st1[e4], aj, bj));
                                    d0 = xe::dp4a(h0, static_cast<int>(xr0a[e4]), d0);
                                    d1 = xe::dp4a(h0, static_cast<int>(xr1a[e4]), d1);
                                    d0 = xe::dp4a(h1, static_cast<int>(xr0b[e4]), d0);
                                    d1 = xe::dp4a(h1, static_cast<int>(xr1b[e4]), d1);
                                }
                                const float fold_r =
                                    ROW_F32 ? 1.0f
                                            : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] =
                                    sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                                acc1[r_loc] =
                                    sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                            }
                        }
                    }
                } else if constexpr (G == 4) {
                    MadgRawUnit<G, KBITS> cur = fetch_madg_unit<G, KBITS>(
                        c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane),
                        static_cast<uint32_t>(wave) < c.nkb);
                    MadgRawUnit<G, KBITS> nxt{};
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                            nxt = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt,
                                                            kb + static_cast<uint32_t>(KW),
                                                            static_cast<uint32_t>(lane), true);
                        }
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
                        float fold_lane = 1.0f;
                        if constexpr (!ROW_F32) fold_lane = eval_fold_scale_dyn(c, row0 + lr, kb);
                        const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                        uint32_t xs_rep0[4];
                        uint32_t xs_rep1[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                            xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                        }
                        uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk = cur.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk = cur.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
                                int d1 = -xsum1;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const int h = static_cast<int>(mad_hash24(st[e4], aj, bj));
                                    d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                                    d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                                }
                                const float fold_r =
                                    ROW_F32 ? 1.0f
                                            : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] =
                                    sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                                acc1[r_loc] =
                                    sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                            }
                        }
                        cur = nxt;
                    }
                } else {
                    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                        const float fold_kb =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                        const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                        const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
                        float fold_lane = 1.0f;
                        if constexpr (!ROW_F32) fold_lane = eval_fold_scale_dyn(c, row0 + lr, kb);
                        const MadgRawUnit<G, KBITS> raw =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, static_cast<uint32_t>(lane),
                                                      true);
                        const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                        uint32_t xs_rep0[4];
                        uint32_t xs_rep1[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                            xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                        }
                        uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk = raw.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk = raw.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
                                int d1 = -xsum1;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const int h = static_cast<int>(mad_hash24(st[e4], aj, bj));
                                    d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                                    d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                                }
                                const float fold_r =
                                    ROW_F32 ? 1.0f
                                            : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] =
                                    sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                                acc1[r_loc] =
                                    sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                            }
                        }
                    }
                }
                float rv0 = 0.0f, rv1 = 0.0f;
                stage_slot(0, acc0, rv0);
                stage_slot(1, acc1, rv1);
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            const float rs = eval_row_scale_dyn(c, r);
                            store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                            store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        const float rs = eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                    }
                } else {
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        const float rs = eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, reduce_staged(0) * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, reduce_staged(1) * rs);
                    }
                }
                return;
            }

            if constexpr (K_CAP == 4) {
                const uint32_t sl0 = sp & 0xFFu;
                const uint32_t sl1 = (sp >> 8u) & 0xFFu;
                const uint32_t sl2 = (sp >> 16u) & 0xFFu;
                const uint32_t sl3 = (sp >> 24u) & 0xFFu;
                const bool has3 = (cnt >= 4u);
                const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                const uint32_t tok2 = a_sorted ? sl2 : (sl2 / top_k);
                const uint32_t tok3 = has3 ? (a_sorted ? sl3 : (sl3 / top_k)) : 0u;
                float acc0[16];
                float acc1[16];
                float acc2[16];
                float acc3[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                    acc2[q] = 0.0f;
                    acc3[q] = 0.0f;
                }
                for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    const float fold_kb =
                        ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                    const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
                    const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
                    const float as2 = eval_act_scale(c, xs, static_cast<int>(tok2), kb);
                    const float as3 = has3 ? eval_act_scale(c, xs, static_cast<int>(tok3), kb) : 0.0f;
                    const float cf_as0 = ROW_F32 ? (fold_kb * as0) : as0;
                    const float cf_as1 = ROW_F32 ? (fold_kb * as1) : as1;
                    const float cf_as2 = ROW_F32 ? (fold_kb * as2) : as2;
                    const float cf_as3 = ROW_F32 ? (fold_kb * as3) : as3;
                    float fold_lane = 1.0f;
                    if constexpr (!ROW_F32) fold_lane = eval_fold_scale_dyn(c, row0 + lr, kb);
#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        const MadgRawUnit<G, KBITS> raw =
                            fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                        const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv2 = *reinterpret_cast<const uint32_t*>(
                            xq + static_cast<size_t>(tok2) * static_cast<size_t>(c.K) + base_k);
                        const uint32_t xv3 = has3 ? *reinterpret_cast<const uint32_t*>(
                                                        xq + static_cast<size_t>(tok3) * static_cast<size_t>(c.K) + base_k)
                                                  : 0u;
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                        const int xsum2 = xe::dp4a(static_cast<int>(xv2), 0x7E7E7E7E, 0);
                        const int xsum3 = xe::dp4a(static_cast<int>(xv3), 0x7E7E7E7E, 0);
                        uint32_t xs_rep0[4];
                        uint32_t xs_rep1[4];
                        uint32_t xs_rep2[4];
                        uint32_t xs_rep3[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                            xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                            xs_rep2[e4] = splat_byte(xv2, static_cast<uint32_t>(e4));
                            xs_rep3[e4] = splat_byte(xv3, static_cast<uint32_t>(e4));
                        }
                        uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
                        for (int p = 0; p < kPrev; ++p) {
                            const uint32_t pk = raw.prev[p];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
                        }
#pragma unroll
                        for (int s = 0; s < kS; ++s) {
                            const uint32_t pk = raw.cur[s];
#pragma unroll
                            for (int e4 = 0; e4 < 4; ++e4) {
                                const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                                st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                            }
#pragma unroll
                            for (int j = 0; j < G; ++j) {
                                const int r_loc = s * G + j;
                                const uint32_t aj = c.mad_a_g[j];
                                const uint32_t bj = c.mad_b_g[j];
                                int d0 = -xsum0;
                                int d1 = -xsum1;
                                int d2 = -xsum2;
                                int d3 = -xsum3;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const int h = static_cast<int>(mad_hash24(st[e4], aj, bj));
                                    d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                                    d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                                    d2 = xe::dp4a(h, static_cast<int>(xs_rep2[e4]), d2);
                                    d3 = xe::dp4a(h, static_cast<int>(xs_rep3[e4]), d3);
                                }
                                const float fold_r =
                                    ROW_F32 ? 1.0f
                                            : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] =
                                    sycl::fma(static_cast<float>(d0), ROW_F32 ? cf_as0 : (fold_r * as0), acc0[r_loc]);
                                acc1[r_loc] =
                                    sycl::fma(static_cast<float>(d1), ROW_F32 ? cf_as1 : (fold_r * as1), acc1[r_loc]);
                                acc2[r_loc] =
                                    sycl::fma(static_cast<float>(d2), ROW_F32 ? cf_as2 : (fold_r * as2), acc2[r_loc]);
                                acc3[r_loc] =
                                    sycl::fma(static_cast<float>(d3), ROW_F32 ? cf_as3 : (fold_r * as3), acc3[r_loc]);
                            }
                        }
                    }
                }
                float rv0 = 0.0f, rv1 = 0.0f, rv2 = 0.0f, rv3 = 0.0f;
                stage_slot(0, acc0, rv0);
                stage_slot(1, acc1, rv1);
                stage_slot(2, acc2, rv2);
                if (has3) stage_slot(3, acc3, rv3);
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            const float rs = eval_row_scale_dyn(c, r);
                            store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                            store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                            store_val(y_f32, y_bf16, ldy, sl2, r, rv2 * rs);
                            if (has3) store_val(y_f32, y_bf16, ldy, sl3, r, rv3 * rs);
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        const float rs = eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                        store_val(y_f32, y_bf16, ldy, sl2, r, rv2 * rs);
                        if (has3) store_val(y_f32, y_bf16, ldy, sl3, r, rv3 * rs);
                    }
                } else {
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        const float rs = eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, reduce_staged(0) * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, reduce_staged(1) * rs);
                        store_val(y_f32, y_bf16, ldy, sl2, r, reduce_staged(2) * rs);
                        if (has3) store_val(y_f32, y_bf16, ldy, sl3, r, reduce_staged(3) * rs);
                    }
                }
            }
        }
    }
};

// Multi-bucket direct MoE decode kernels (T <= 8): collapse N heterogeneous precision buckets (TrellisMad 2..7,
// TrellisMadG 1.25/1.5/1.75/2.5, SignedI8) into a single launch with 100% WG occupancy and zero empty-WG overhead.
static constexpr int kMaxDirectMultiBuckets = 6;

struct MoeDirectBucketDev {
    uint32_t run_tiles = 1;
    uint32_t mad_a24 = kDefaultMadA;
    uint32_t mad_b = kDefaultMadB;
    uint32_t mad_a_g[4] = {kDefaultMadA, 0u, 0u, 0u};
    uint32_t mad_b_g[4] = {kDefaultMadB, 0u, 0u, 0u};
    uint32_t g = 1;
    uint32_t bits = 0;
    uint32_t state_bits = 16;
    uint32_t scale_kind = 0;
    uint32_t kind = 0;
    uint32_t has_scale2 = 0;
    size_t codes_off = 0;
    size_t scale_off = 0;
    size_t scale2_off = 0;
    size_t blob_stride = 0;
    size_t mat_off = 0;
    const uint8_t* blob_base = nullptr;
    const int32_t* res_slot = nullptr;
    const uint64_t* slot_offsets = nullptr;
    const uint64_t* fallback_blobs = nullptr;
    const uint64_t* codes_ptrs = nullptr;
    const uint64_t* scale_ptrs = nullptr;
    const uint64_t* scale2_ptrs = nullptr;
};

struct MoeDirectMultiTable {
    MoeDirectBucketDev b[kMaxDirectMultiBuckets]{};
    uint32_t n_buckets = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t nkb = 0;
    uint32_t n_expert = 0;
};

MoeDirectMultiTable make_direct_multi_table(const MoeExpertWeights* buckets, int n_b) noexcept {
    MoeDirectMultiTable tbl{};
    tbl.n_buckets = static_cast<uint32_t>(n_b);
    tbl.N = static_cast<uint32_t>(buckets[0].mat.rows);
    tbl.K = static_cast<uint32_t>(buckets[0].mat.cols);
    tbl.nkb = static_cast<uint32_t>(buckets[0].mat.cols / kBlockK);
    tbl.n_expert = static_cast<uint32_t>(buckets[0].n_expert);
    for (int i = 0; i < n_b; ++i) {
        const MoeExpertWeights& w = buckets[i];
        MoeDirectBucketDev& d = tbl.b[i];
        d.run_tiles = is_trellis(w.mat.form.kind) ? static_cast<uint32_t>(w.mat.form.run_rows / kTileRows) : 1u;
        d.mad_a24 = w.mat.form.mad_a;
        d.mad_b = w.mat.form.mad_b;
        for (int j = 0; j < 4; ++j) {
            d.mad_a_g[j] = w.mat.form.mad_a_g[j] & 0xFFFFFFu;
            d.mad_b_g[j] = w.mat.form.mad_b_g[j];
        }
        d.g = static_cast<uint32_t>(w.mat.form.g);
        d.bits = static_cast<uint32_t>(w.mat.form.bits);
        d.state_bits = static_cast<uint32_t>(w.mat.form.state_bits);
        d.scale_kind = static_cast<uint32_t>(w.mat.form.scale);
        d.kind = static_cast<uint32_t>(w.mat.form.kind);
        d.has_scale2 = w.mat.has_scale2 ? 1u : 0u;
        d.codes_off = w.mat.codes_off;
        d.scale_off = w.mat.scale_off;
        d.scale2_off = w.mat.scale2_off;
        d.blob_stride = w.blob_stride;
        d.mat_off = w.mat_off;
        d.blob_base = w.blob_base;
        d.res_slot = w.res_slot;
        d.slot_offsets = w.slot_offsets;
        d.fallback_blobs = w.fallback_blobs;
        d.codes_ptrs = w.codes_ptrs;
        d.scale_ptrs = w.scale_ptrs;
        d.scale2_ptrs = w.scale2_ptrs;
    }
    return tbl;
}

template<int BI>
[[maybe_unused]] inline bool resolve_direct_multi_at(const MoeDirectMultiTable& tbl, int32_t e, DevCtx& c) noexcept {
    if (static_cast<uint32_t>(BI) >= tbl.n_buckets) return false;
    const MoeDirectBucketDev& bk = tbl.b[BI];
    if (bk.blob_base != nullptr) {
        const uint8_t* blob = nullptr;
        if (bk.res_slot == nullptr) {
            blob = bk.blob_base + static_cast<size_t>(e) * bk.blob_stride;
        } else {
            const int32_t sl = bk.res_slot[e];
            if (sl >= 0) {
                const size_t off = bk.slot_offsets != nullptr ? static_cast<size_t>(bk.slot_offsets[sl])
                                                              : static_cast<size_t>(sl) * bk.blob_stride;
                blob = bk.blob_base + off;
            } else if (bk.fallback_blobs != nullptr && bk.fallback_blobs[e] != 0u) {
                blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(bk.fallback_blobs[e]));
            } else {
                return false;
            }
        }
        const uint8_t* base = blob + bk.mat_off;
        c = DevCtx{};
        c.N = tbl.N;
        c.K = tbl.K;
        c.nkb = tbl.nkb;
        c.run_tiles = bk.run_tiles;
        c.mad_a24 = bk.mad_a24;
        c.mad_b = bk.mad_b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c.mad_a_g[j] = bk.mad_a_g[j];
            c.mad_b_g[j] = bk.mad_b_g[j];
        }
        c.g = bk.g;
        c.bits = bk.bits;
        c.state_bits = bk.state_bits;
        c.scale_kind = bk.scale_kind;
        c.kind = bk.kind;
        c.w_u32 = reinterpret_cast<const uint32_t*>(base + bk.codes_off);
        c.scale = base + bk.scale_off;
        c.scale2 = (bk.has_scale2 != 0u) ? (base + bk.scale2_off) : nullptr;
        return true;
    }
    if (bk.codes_ptrs && bk.scale_ptrs) {
        const uint64_t cp = bk.codes_ptrs[e];
        const uint64_t sp = bk.scale_ptrs[e];
        if (cp == 0u || sp == 0u) return false;
        c = DevCtx{};
        c.N = tbl.N;
        c.K = tbl.K;
        c.nkb = tbl.nkb;
        c.run_tiles = bk.run_tiles;
        c.mad_a24 = bk.mad_a24;
        c.mad_b = bk.mad_b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c.mad_a_g[j] = bk.mad_a_g[j];
            c.mad_b_g[j] = bk.mad_b_g[j];
        }
        c.g = bk.g;
        c.bits = bk.bits;
        c.state_bits = bk.state_bits;
        c.scale_kind = bk.scale_kind;
        c.kind = bk.kind;
        c.w_u32 = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cp));
        c.scale = reinterpret_cast<const void*>(static_cast<uintptr_t>(sp));
        c.scale2 = (bk.has_scale2 != 0u && bk.scale2_ptrs != nullptr && bk.scale2_ptrs[e] != 0u)
                       ? reinterpret_cast<const void*>(static_cast<uintptr_t>(bk.scale2_ptrs[e]))
                       : nullptr;
        return true;
    }
    return false;
}

[[maybe_unused]] inline bool resolve_direct_multi_dev(const MoeDirectMultiTable& tbl, int32_t e, DevCtx& c) noexcept {
    if (e < 0 || static_cast<uint32_t>(e) >= tbl.n_expert) return false;
    // Compile-time bucket indices prevent AMDGCN/NVPTX from spilling the 1.1 KiB kernel-arg table into per-thread scratch.
    return resolve_direct_multi_at<0>(tbl, e, c) || resolve_direct_multi_at<1>(tbl, e, c) ||
           resolve_direct_multi_at<2>(tbl, e, c) || resolve_direct_multi_at<3>(tbl, e, c) ||
           resolve_direct_multi_at<4>(tbl, e, c) || resolve_direct_multi_at<5>(tbl, e, c);
}

template<int B, int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_mad(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                    uint32_t tok, uint32_t rt, uint32_t row0, int wave, int lane, float rw_scale,
                                    bool apply_row_scale, float (&acc)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    const float rs_lane = (!ROW_F32 && apply_row_scale && !bf16_g128) ? eval_row_scale_dyn(c, row0 + lr) : 1.0f;
    if constexpr (SG == 16) {
        // On Intel Xe (SG=16, 128-GRF): single-buffered per-vlane decode one column e at a time into integer
        // d_acc[16] to halve select_from_group + FMA and stay within 128-GRF without double-buffer spills.
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            const float as_rw = eval_act_scale(c, xs, static_cast<int>(tok), kb) * rw_scale;
            float ws_lane = as_rw;
            if constexpr (ROW_F32) {
                ws_lane *= eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb);
            } else {
                const float fold_s =
                    bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                              : eval_fold_scale_dyn(c, row0 + lr, kb);
                ws_lane = fold_s * as_rw * rs_lane;
            }
            RawUnit<B, true> cur[kVlanesPerLane];
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
            }
            int d_acc[16];
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                const RawUnit<B, true>& cur_vl = cur[vl];
                const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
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
                        const uint32_t h = mad_hash24(trellis_state_fast_1<B>(cw_e, mw_e, q, st_mask), a24, mb);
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
                const float sc =
                    ROW_F32 ? ws_lane : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                acc[r_loc] = sycl::fma(static_cast<float>(d_acc[r_loc]), sc, acc[r_loc]);
            }
        }
    } else if constexpr (B >= 4) {
        // Single-buffered for wider B>=4 units on SG=32 (saves 16-24 VGPRs -> keeps multi-format
        // DirectMulti / FusedCombine occupancy high on RDNA4 and SM80+).
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            const float as_rw = eval_act_scale(c, xs, static_cast<int>(tok), kb) * rw_scale;
            float ws_lane = as_rw;
            if constexpr (ROW_F32) {
                ws_lane *= eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb);
            } else {
                const float fold_s =
                    bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                              : eval_fold_scale_dyn(c, row0 + lr, kb);
                ws_lane = fold_s * as_rw * rs_lane;
            }
            RawUnit<B, true> cur[kVlanesPerLane];
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
            }
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                uint32_t cw[4][RawUnit<B, true>::NW];
                uint32_t mw[4][RawUnit<B, true>::NW];
                build_trellis_columns<B>(cur[vl], cw);
                build_trellis_mids<B>(cw, mw);

                const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                    static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
                const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
                uint32_t xs_rep[4];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int r_loc = 15 - q;
                    int d = -xsum;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const uint32_t h = mad_hash24(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                        d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                    }
                    const float sc =
                        ROW_F32 ? ws_lane : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                    acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                }
            }
        }
    } else {
        // Double-buffered on SG=32 (AMD/NVIDIA) to hide DRAM latency across multi-kb iterations.
        RawUnit<B, true> cur = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave),
                                                   static_cast<uint32_t>(lane), static_cast<uint32_t>(wave) < c.nkb);
        RawUnit<B, true> nxt{};
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                nxt = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                          static_cast<uint32_t>(lane), true);
            }
            const float as_rw = eval_act_scale(c, xs, static_cast<int>(tok), kb) * rw_scale;
            float ws_lane = as_rw;
            if constexpr (ROW_F32) {
                ws_lane *= eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb);
            } else {
                const float fold_s =
                    bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                              : eval_fold_scale_dyn(c, row0 + lr, kb);
                ws_lane = fold_s * as_rw * rs_lane;
            }
            uint32_t cw[4][RawUnit<B, true>::NW];
            uint32_t mw[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(cur, cw);
            build_trellis_mids<B>(cw, mw);

            const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
            const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
            uint32_t xs_rep[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r_loc = 15 - q;
                int d = -xsum;
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t h = mad_hash24(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                    d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                }
                const float sc =
                    ROW_F32 ? ws_lane : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
            }
            cur = nxt;
        }
    }
}

template<int G, int KBITS, int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_madg(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                     uint32_t tok, uint32_t rt, uint32_t row0, int wave, int lane, float rw_scale,
                                     bool apply_row_scale, float (&acc)[16]) noexcept {
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    const float rs_lane = (!ROW_F32 && apply_row_scale && !bf16_g128) ? eval_row_scale_dyn(c, row0 + lr) : 1.0f;
    if constexpr (SG == 16) {
        const uint32_t vl0 = static_cast<uint32_t>(lane);
        const uint32_t vl1 = static_cast<uint32_t>(lane + 16);
        MadgRawUnit<G, KBITS> cur0{};
        MadgRawUnit<G, KBITS> cur1{};
        MadgRawUnit<G, KBITS> nxt0{};
        MadgRawUnit<G, KBITS> nxt1{};
        if constexpr (G == 4) {
            const bool has0 = static_cast<uint32_t>(wave) < c.nkb;
            cur0 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vl0, has0);
            cur1 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vl1, has0);
        }
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            if constexpr (G == 4) {
                if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                    nxt0 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                     vl0, true);
                    nxt1 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                     vl1, true);
                }
            } else {
                cur0 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl0, true);
                cur1 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl1, true);
            }
            const float as_rw = eval_act_scale(c, xs, static_cast<int>(tok), kb) * rw_scale;
            float ws_lane = as_rw;
            if constexpr (ROW_F32) {
                ws_lane *= eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb);
            } else {
                const float fold_s =
                    bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                              : eval_fold_scale_dyn(c, row0 + lr, kb);
                ws_lane = fold_s * as_rw * rs_lane;
            }
            const size_t xbase =
                static_cast<size_t>(tok) * static_cast<size_t>(c.K) + static_cast<size_t>(kb) * kBlockK;
            const uint32_t xv0 = *reinterpret_cast<const uint32_t*>(xq + xbase + static_cast<size_t>(vl0) * 4u);
            const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(xq + xbase + static_cast<size_t>(vl1) * 4u);
            const int xsum = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0) +
                             xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
            uint32_t xr0[4], xr1[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                xr0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                xr1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
            }
            uint32_t st0[4] = {0u, 0u, 0u, 0u};
            uint32_t st1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk0 = cur0.prev[p];
                const uint32_t pk1 = cur1.prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                    st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk0 = cur0.cur[s];
                const uint32_t pk1 = cur1.cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                    st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    int d = -xsum;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        d = xe::dp4a(static_cast<int>(mad_hash24(st0[e4], aj, bj)), static_cast<int>(xr0[e4]), d);
                        d = xe::dp4a(static_cast<int>(mad_hash24(st1[e4], aj, bj)), static_cast<int>(xr1[e4]), d);
                    }
                    const float sc =
                        ROW_F32 ? ws_lane : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                    acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                }
            }
            if constexpr (G == 4) {
                cur0 = nxt0;
                cur1 = nxt1;
            }
        }
    } else {
        MadgRawUnit<G, KBITS> cur = fetch_madg_unit<G, KBITS>(
            c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane),
            static_cast<uint32_t>(wave) < c.nkb);
        MadgRawUnit<G, KBITS> nxt{};
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                nxt = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                static_cast<uint32_t>(lane), true);
            }
            const float as_rw = eval_act_scale(c, xs, static_cast<int>(tok), kb) * rw_scale;
            float ws_lane = as_rw;
            if constexpr (ROW_F32) {
                ws_lane *= eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb);
            } else {
                const float fold_s =
                    bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                              : eval_fold_scale_dyn(c, row0 + lr, kb);
                ws_lane = fold_s * as_rw * rs_lane;
            }
            const size_t xoff = static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const uint32_t xv = *reinterpret_cast<const uint32_t*>(xq + xoff);
            const int xsum = xe::dp4a(static_cast<int>(xv), 0x7E7E7E7E, 0);
            uint32_t xs_rep[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) xs_rep[e4] = splat_byte(xv, static_cast<uint32_t>(e4));

            uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk = cur.prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk = cur.cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    int d = -xsum;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const uint32_t h = mad_hash24(st[e4], aj, bj);
                        d = xe::dp4a(static_cast<int>(h), static_cast<int>(xs_rep[e4]), d);
                    }
                    const float sc =
                        ROW_F32 ? ws_lane : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                    acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
                }
            }
            cur = nxt;
        }
    }
}

template<int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_i8(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                   uint32_t tok, uint32_t row0, int wave, int lane, float rw_scale,
                                   bool apply_row_scale, float (&acc)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    const float rs_lane =
        apply_row_scale
            ? (ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0 + lr)
                       : (!bf16_g128 ? eval_row_scale_dyn(c, row0 + lr) : 1.0f))
            : 1.0f;
    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
        const float as_rw = eval_act_scale(c, xs, static_cast<int>(tok), kb) * rw_scale;
        const float fold_kb = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
        const float fold_s =
            ROW_F32 ? fold_kb
                    : (bf16_g128 ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(row0 + lr) * c.nkb + kb])
                                 : eval_fold_scale_dyn(c, row0 + lr, kb));
        const float ws_uniform = fold_kb * as_rw;
        const float ws_lane = fold_s * as_rw * rs_lane;
#pragma unroll
        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
            const int xv = *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok) * static_cast<size_t>(c.K) + k_off);
#pragma unroll
            for (int r_loc = 0; r_loc < 16; ++r_loc) {
                const uint32_t r = row0 + static_cast<uint32_t>(r_loc);
                const int wv = *reinterpret_cast<const int*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_off);
                const int d = xe::dp4a(wv, xv, 0);
                const float sc =
                    (ROW_F32 && !apply_row_scale) ? ws_uniform
                                                  : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                acc[r_loc] = sycl::fma(static_cast<float>(d), sc, acc[r_loc]);
            }
        }
    }
}

// FMT_MODE: 0 = TrellisMad B=2..5, 1 = TrellisMad B=2..7, 2 = TrellisMad B=2..5 + TrellisMadG,
//           3 = All, 4 = TrellisMadG only, 5 = SignedI8 only, 6 = TrellisMad B=2..4 + TrellisMadG (no B=5 NW=3),
//           7 = Compact low-bit (TrellisMad B=2,3 + TrellisMadG(2,5) — no B=4 NW=4 or G=4),
//           8 = Ultra-low-bit (TrellisMad B=2 + TrellisMadG — no B=3..5),
//           9 = Compact high-bit (TrellisMad B=5,6 + SignedI8 — mix-xl).
template<int KW, int SG, int FMT_MODE, bool ROW_F32 = false>
inline void accum_direct_expert_dispatch(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                         uint32_t tok, uint32_t rt, uint32_t row0, int wave, int lane, float rw_scale,
                                         bool apply_row_scale, float (&acc)[16]) noexcept {
    if constexpr (FMT_MODE == 4) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG)) {
            if (c.g == 4u && c.bits == 5u) {
                accum_direct_expert_madg<4, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.g == 2u && c.bits == 3u) {
                accum_direct_expert_madg<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.g == 4u && c.bits == 7u) {
                accum_direct_expert_madg<4, 7, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.g == 2u && c.bits == 5u) {
                accum_direct_expert_madg<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        }
        return;
    } else if constexpr (FMT_MODE == 5) {
        if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            accum_direct_expert_i8<KW, SG, ROW_F32>(sg, c, xq, xs, tok, row0, wave, lane, rw_scale, apply_row_scale, acc);
        }
        return;
    } else if constexpr (FMT_MODE == 9) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 5u) {
                accum_direct_expert_mad<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.bits == 6u) {
                accum_direct_expert_mad<6, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            accum_direct_expert_i8<KW, SG, ROW_F32>(sg, c, xq, xs, tok, row0, wave, lane, rw_scale, apply_row_scale, acc);
        }
        return;
    } else if constexpr (FMT_MODE == 10) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 3u) {
                accum_direct_expert_mad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.bits == 4u) {
                accum_direct_expert_mad<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
            accum_direct_expert_madg<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
        }
        return;
    } else if constexpr (FMT_MODE == 11) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 3u) {
                accum_direct_expert_mad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.bits == 4u) {
                accum_direct_expert_mad<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.bits == 5u) {
                accum_direct_expert_mad<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        }
        return;
    } else if constexpr (FMT_MODE == 7) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 2u) {
                accum_direct_expert_mad<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.bits == 3u) {
                accum_direct_expert_mad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
            accum_direct_expert_madg<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
        }
        return;
    } else if constexpr (FMT_MODE == 8) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 2u) {
                accum_direct_expert_mad<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u) {
            if (c.bits == 3u) {
                accum_direct_expert_madg<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.bits == 5u) {
                accum_direct_expert_madg<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        }
        return;
    }
    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
        switch (c.bits) {
            case 2: accum_direct_expert_mad<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc); break;
            case 3: accum_direct_expert_mad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc); break;
            case 4: accum_direct_expert_mad<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc); break;
            case 5:
                if constexpr (FMT_MODE != 6) {
                    accum_direct_expert_mad<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
                }
                break;
            case 6:
                if constexpr (FMT_MODE == 1 || FMT_MODE == 3) {
                    accum_direct_expert_mad<6, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
                }
                break;
            case 7:
                if constexpr (FMT_MODE == 1 || FMT_MODE == 3) {
                    accum_direct_expert_mad<7, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
                }
                break;
            default: break;
        }
    } else if constexpr (FMT_MODE == 2 || FMT_MODE == 3 || FMT_MODE == 6) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG)) {
            if (c.g == 4u && c.bits == 5u) {
                accum_direct_expert_madg<4, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.g == 2u && c.bits == 3u) {
                accum_direct_expert_madg<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.g == 4u && c.bits == 7u) {
                accum_direct_expert_madg<4, 7, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            } else if (c.g == 2u && c.bits == 5u) {
                accum_direct_expert_madg<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        } else if constexpr (FMT_MODE == 3) {
            if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
                accum_direct_expert_i8<KW, SG>(sg, c, xq, xs, tok, row0, wave, lane, rw_scale, apply_row_scale, acc);
            }
        }
    }
}

template<int KW, int SG, int FMT_MODE, bool ROW_F32 = false>
struct IqrMoeDirectMultiKernel {
    static constexpr int kWg = KW * SG;
    MoeDirectMultiTable tbl;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t n_slots;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = tbl.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t slot = gid / n_rt;
            if (slot >= n_slots) return;
            const uint32_t rt = gid - slot * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));

            const int32_t e = expert_ids[slot];
            if (e < 0 || static_cast<uint32_t>(e) >= tbl.n_expert) {
                if (tid < 16) store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
                return;
            }
            DevCtx c{};
            if (!resolve_direct_multi_dev(tbl, e, c)) {
                if (zero_missing && tid < 16) {
                    store_val(y_f32, y_bf16, ldy, slot, row0 + static_cast<uint32_t>(tid), 0.0f);
                }
                return;
            }

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t tok = a_sorted ? slot : (slot / top_k);

            float acc[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            accum_direct_expert_dispatch<KW, SG, FMT_MODE, ROW_F32>(sg, c, xq, xs, tok, rt, row0, wave, lane, 1.0f,
                                                                    false, acc);

            const float rv = reduce16_rows<SG>(sg, lane, acc);
            if constexpr (KW == 1) {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, slot, r, rv * rs);
                    }
                } else {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                             : eval_row_scale_dyn(c, r);
                    store_val(y_f32, y_bf16, ldy, slot, r, rv * rs);
                }
            } else {
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                    }
                } else {
                    s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
                }
                sycl::group_barrier(it.get_group());
                if (tid < 16) {
                    float sum = 0.0f;
#pragma unroll
                    for (int wv = 0; wv < KW; ++wv) {
                        sum += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                    }
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                             : eval_row_scale_dyn(c, r);
                    sum *= rs;
                    store_val(y_f32, y_bf16, ldy, slot, r, sum);
                }
            }
        }
    }

    };

template<int B, int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_mad_pair(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                         uint32_t tok0, uint32_t tok1, uint32_t rt, uint32_t row0, int wave, int lane,
                                         float (&acc0)[16], float (&acc1)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    if constexpr (SG == 16 || B > 5) {
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            const float fold_kb =
                ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
            const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
            const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
            const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
            const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
            float fold_lane = 1.0f;
            if constexpr (!ROW_F32) {
                fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                                      : eval_fold_scale_dyn(c, row0 + lr, kb);
            }
            RawUnit<B, true> cur[kVlanesPerLane];
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
            }
#pragma unroll
            for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                uint32_t cw[4][RawUnit<B, true>::NW];
                uint32_t mw[4][RawUnit<B, true>::NW];
                build_trellis_columns<B>(cur[vl], cw);
                build_trellis_mids<B>(cw, mw);

                const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                const uint32_t xv0 =
                    *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
                const uint32_t xv1 =
                    *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
                uint32_t xs_rep0[4];
                uint32_t xs_rep1[4];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                    xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
                }
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    const int r_loc = 15 - q;
                    int d0 = -xsum0;
                    int d1 = -xsum1;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const int h = static_cast<int>(mad_hash24(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                        d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                        d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                    }
                    const float fold_r =
                        ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                    acc1[r_loc] = sycl::fma(static_cast<float>(d1), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
                }
            }
        }
    } else {
        RawUnit<B, true> cur = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave),
                                                   static_cast<uint32_t>(lane), static_cast<uint32_t>(wave) < c.nkb);
        RawUnit<B, true> nxt{};
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                nxt = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                          static_cast<uint32_t>(lane), true);
            }
            const float fold_kb =
                ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
            const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
            const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
            const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
            const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
            float fold_lane = 1.0f;
            if constexpr (!ROW_F32) {
                fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                                      : eval_fold_scale_dyn(c, row0 + lr, kb);
            }
            uint32_t cw[4][RawUnit<B, true>::NW];
            uint32_t mw[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(cur, cw);
            build_trellis_mids<B>(cw, mw);

            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const uint32_t xv0 =
                *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
            const uint32_t xv1 =
                *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
            const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
            uint32_t xs_rep0[4];
            uint32_t xs_rep1[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
            }
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r_loc = 15 - q;
                int d0 = -xsum0;
                int d1 = -xsum1;
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const int h = static_cast<int>(mad_hash24(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                    d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                    d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                }
                const float fold_r =
                    ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                acc1[r_loc] = sycl::fma(static_cast<float>(d1), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
            }
            cur = nxt;
        }
    }
}

template<int G, int KBITS, int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_madg_pair(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq,
                                          const float* xs, uint32_t tok0, uint32_t tok1, uint32_t rt, uint32_t row0,
                                          int wave, int lane, float (&acc0)[16], float (&acc1)[16]) noexcept {
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    if constexpr (SG == 16) {
        const uint32_t vl0 = static_cast<uint32_t>(lane);
        const uint32_t vl1 = static_cast<uint32_t>(lane + 16);
        MadgRawUnit<G, KBITS> cur0{};
        MadgRawUnit<G, KBITS> cur1{};
        MadgRawUnit<G, KBITS> nxt0{};
        MadgRawUnit<G, KBITS> nxt1{};
        if constexpr (G == 4) {
            const bool has0 = static_cast<uint32_t>(wave) < c.nkb;
            cur0 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vl0, has0);
            cur1 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), vl1, has0);
        }
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            if constexpr (G == 4) {
                if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                    nxt0 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                     vl0, true);
                    nxt1 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                     vl1, true);
                }
            } else {
                cur0 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl0, true);
                cur1 = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vl1, true);
            }
            const float fold_kb =
                ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
            const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
            const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
            const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
            const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
            float fold_lane = 1.0f;
            if constexpr (!ROW_F32) {
                fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                                      : eval_fold_scale_dyn(c, row0 + lr, kb);
            }
            const size_t kb_off = static_cast<size_t>(kb) * kBlockK;
            const size_t x0b = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + kb_off;
            const size_t x1b = static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + kb_off;
            const uint32_t xv0a = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(vl0) * 4u);
            const uint32_t xv0b = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(vl1) * 4u);
            const uint32_t xv1a = *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(vl0) * 4u);
            const uint32_t xv1b = *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(vl1) * 4u);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0a), 0x7E7E7E7E, 0) +
                              xe::dp4a(static_cast<int>(xv0b), 0x7E7E7E7E, 0);
            const int xsum1 = xe::dp4a(static_cast<int>(xv1a), 0x7E7E7E7E, 0) +
                              xe::dp4a(static_cast<int>(xv1b), 0x7E7E7E7E, 0);
            uint32_t xr0a[4], xr0b[4], xr1a[4], xr1b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                xr0a[e4] = splat_byte(xv0a, static_cast<uint32_t>(e4));
                xr0b[e4] = splat_byte(xv0b, static_cast<uint32_t>(e4));
                xr1a[e4] = splat_byte(xv1a, static_cast<uint32_t>(e4));
                xr1b[e4] = splat_byte(xv1b, static_cast<uint32_t>(e4));
            }
            uint32_t st0[4] = {0u, 0u, 0u, 0u};
            uint32_t st1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk0 = cur0.prev[p];
                const uint32_t pk1 = cur1.prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                    st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk0 = cur0.cur[s];
                const uint32_t pk1 = cur1.cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                    st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    int d0 = -xsum0;
                    int d1 = -xsum1;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const int h0 = static_cast<int>(mad_hash24(st0[e4], aj, bj));
                        const int h1 = static_cast<int>(mad_hash24(st1[e4], aj, bj));
                        d0 = xe::dp4a(h0, static_cast<int>(xr0a[e4]), d0);
                        d1 = xe::dp4a(h0, static_cast<int>(xr1a[e4]), d1);
                        d0 = xe::dp4a(h1, static_cast<int>(xr0b[e4]), d0);
                        d1 = xe::dp4a(h1, static_cast<int>(xr1b[e4]), d1);
                    }
                    const float fold_r =
                        ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                    acc1[r_loc] = sycl::fma(static_cast<float>(d1), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
                }
            }
            if constexpr (G == 4) {
                cur0 = nxt0;
                cur1 = nxt1;
            }
        }
    } else {
        MadgRawUnit<G, KBITS> cur = fetch_madg_unit<G, KBITS>(
            c.w_u32, c.nkb, c.run_tiles, rt, static_cast<uint32_t>(wave), static_cast<uint32_t>(lane),
            static_cast<uint32_t>(wave) < c.nkb);
        MadgRawUnit<G, KBITS> nxt{};
        for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
            if (kb + static_cast<uint32_t>(KW) < c.nkb) {
                nxt = fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb + static_cast<uint32_t>(KW),
                                                static_cast<uint32_t>(lane), true);
            }
            const float fold_kb =
                ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
            const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
            const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
            const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
            const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
            float fold_lane = 1.0f;
            if constexpr (!ROW_F32) {
                fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                                      : eval_fold_scale_dyn(c, row0 + lr, kb);
            }
            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const uint32_t xv0 =
                *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
            const uint32_t xv1 =
                *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
            const int xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
            uint32_t xs_rep0[4];
            uint32_t xs_rep1[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                xs_rep0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                xs_rep1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
            }
            uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk = cur.prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk = cur.cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    int d0 = -xsum0;
                    int d1 = -xsum1;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const int h = static_cast<int>(mad_hash24(st[e4], aj, bj));
                        d0 = xe::dp4a(h, static_cast<int>(xs_rep0[e4]), d0);
                        d1 = xe::dp4a(h, static_cast<int>(xs_rep1[e4]), d1);
                    }
                    const float fold_r =
                        ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                    acc1[r_loc] = sycl::fma(static_cast<float>(d1), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
                }
            }
            cur = nxt;
        }
    }
}

template<int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_i8_pair(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                        uint32_t tok0, uint32_t tok1, uint32_t row0, int wave, int lane,
                                        float (&acc0)[16], float (&acc1)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
        const float fold_kb = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
        const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
        const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
        float fold_lane = 1.0f;
        if constexpr (!ROW_F32) {
            fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(row0 + lr) * c.nkb + kb])
                                  : eval_fold_scale_dyn(c, row0 + lr, kb);
        }
#pragma unroll
        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
            const int xv0 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + k_off);
            const int xv1 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + k_off);
#pragma unroll
            for (int r_loc = 0; r_loc < 16; ++r_loc) {
                const uint32_t r = row0 + static_cast<uint32_t>(r_loc);
                const int wv = *reinterpret_cast<const int*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_off);
                const float fold_r =
                    ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                acc0[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv0, 0)), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                acc1[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv1, 0)), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
            }
        }
    }
}

template<int KW, int SG, int FMT_MODE, bool ROW_F32 = false>
inline void accum_direct_expert_pair_dispatch(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq,
                                              const float* xs, uint32_t tok0, uint32_t tok1, uint32_t rt,
                                              uint32_t row0, int wave, int lane, float (&acc0)[16],
                                              float (&acc1)[16]) noexcept {
    if constexpr (FMT_MODE == 4) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG)) {
            if (c.g == 4u && c.bits == 5u) {
                accum_direct_expert_madg_pair<4, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.g == 2u && c.bits == 3u) {
                accum_direct_expert_madg_pair<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.g == 4u && c.bits == 7u) {
                accum_direct_expert_madg_pair<4, 7, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.g == 2u && c.bits == 5u) {
                accum_direct_expert_madg_pair<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        }
        return;
    } else if constexpr (FMT_MODE == 5) {
        if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            accum_direct_expert_i8_pair<KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, row0, wave, lane, acc0, acc1);
        }
        return;
    } else if constexpr (FMT_MODE == 9) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 5u) {
                accum_direct_expert_mad_pair<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.bits == 6u) {
                accum_direct_expert_mad_pair<6, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            accum_direct_expert_i8_pair<KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, row0, wave, lane, acc0, acc1);
        }
        return;
    } else if constexpr (FMT_MODE == 10) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 3u) {
                accum_direct_expert_mad_pair<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.bits == 4u) {
                accum_direct_expert_mad_pair<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
            accum_direct_expert_madg_pair<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
        }
        return;
    } else if constexpr (FMT_MODE == 11) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 3u) {
                accum_direct_expert_mad_pair<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.bits == 4u) {
                accum_direct_expert_mad_pair<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.bits == 5u) {
                accum_direct_expert_mad_pair<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        }
        return;
    } else if constexpr (FMT_MODE == 7) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 2u) {
                accum_direct_expert_mad_pair<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.bits == 3u) {
                accum_direct_expert_mad_pair<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
            accum_direct_expert_madg_pair<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
        }
        return;
    } else if constexpr (FMT_MODE == 8) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 2u) {
                accum_direct_expert_mad_pair<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u) {
            if (c.bits == 3u) {
                accum_direct_expert_madg_pair<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.bits == 5u) {
                accum_direct_expert_madg_pair<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        }
        return;
    }
    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
        switch (c.bits) {
            case 2: accum_direct_expert_mad_pair<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1); break;
            case 3: accum_direct_expert_mad_pair<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1); break;
            case 4: accum_direct_expert_mad_pair<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1); break;
            case 5:
                if constexpr (FMT_MODE != 6) {
                    accum_direct_expert_mad_pair<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
                }
                break;
            case 6:
                if constexpr (FMT_MODE == 1 || FMT_MODE == 3) {
                    accum_direct_expert_mad_pair<6, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
                }
                break;
            case 7:
                if constexpr (FMT_MODE == 1 || FMT_MODE == 3) {
                    accum_direct_expert_mad_pair<7, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
                }
                break;
            default: break;
        }
    } else if constexpr (FMT_MODE == 2 || FMT_MODE == 3 || FMT_MODE == 6) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG)) {
            if (c.g == 4u && c.bits == 5u) {
                accum_direct_expert_madg_pair<4, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.g == 2u && c.bits == 3u) {
                accum_direct_expert_madg_pair<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.g == 4u && c.bits == 7u) {
                accum_direct_expert_madg_pair<4, 7, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            } else if (c.g == 2u && c.bits == 5u) {
                accum_direct_expert_madg_pair<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave, lane, acc0, acc1);
            }
        } else if constexpr (FMT_MODE == 3) {
            if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
                accum_direct_expert_i8_pair<KW, SG>(sg, c, xq, xs, tok0, tok1, row0, wave, lane, acc0, acc1);
            }
        }
    }
}

template<int B, int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_mad_quad(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                         uint32_t tok0, uint32_t tok1, uint32_t tok2, uint32_t tok3, bool has3,
                                         uint32_t rt, uint32_t row0, int wave, int lane, float (&acc0)[16],
                                         float (&acc1)[16], float (&acc2)[16], float (&acc3)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
        const float fold_kb =
            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
        const float as2 = eval_act_scale(c, xs, static_cast<int>(tok2), kb);
        const float as3 = has3 ? eval_act_scale(c, xs, static_cast<int>(tok3), kb) : 0.0f;
        const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
        const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
        const float ws2 = ROW_F32 ? (fold_kb * as2) : as2;
        const float ws3 = ROW_F32 ? (fold_kb * as3) : as3;
        float fold_lane = 1.0f;
        if constexpr (!ROW_F32) {
            fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                                  : eval_fold_scale_dyn(c, row0 + lr, kb);
        }
        RawUnit<B, true> cur[kVlanesPerLane];
#pragma unroll
        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
        }
#pragma unroll
        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            uint32_t cw[4][RawUnit<B, true>::NW];
            uint32_t mw[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(cur[vl], cw);
            build_trellis_mids<B>(cw, mw);

            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
            const int xv0 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
            const int xv1 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
            const int xv2 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok2) * static_cast<size_t>(c.K) + base_k);
            const int xv3 =
                has3 ? *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok3) * static_cast<size_t>(c.K) + base_k)
                     : 0;
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r_loc = 15 - q;
                uint32_t w[4];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const int h = static_cast<int>(mad_hash24(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                    w[e4] = static_cast<uint32_t>(xe::dp4a(h, 0x01010101, -126));
                }
                const int w4 = static_cast<int>(pack4_i8(w[0], w[1], w[2], w[3]));
                const int d0 = xe::dp4a(w4, xv0, 0);
                const int d1 = xe::dp4a(w4, xv1, 0);
                const int d2 = xe::dp4a(w4, xv2, 0);
                const int d3 = has3 ? xe::dp4a(w4, xv3, 0) : 0;
                const float fold_r =
                    ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                acc1[r_loc] = sycl::fma(static_cast<float>(d1), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
                acc2[r_loc] = sycl::fma(static_cast<float>(d2), ROW_F32 ? ws2 : (fold_r * as2), acc2[r_loc]);
                if (has3) acc3[r_loc] = sycl::fma(static_cast<float>(d3), ROW_F32 ? ws3 : (fold_r * as3), acc3[r_loc]);
            }
        }
    }
}

template<int G, int KBITS, int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_madg_quad(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq,
                                          const float* xs, uint32_t tok0, uint32_t tok1, uint32_t tok2, uint32_t tok3,
                                          bool has3, uint32_t rt, uint32_t row0, int wave, int lane, float (&acc0)[16],
                                          float (&acc1)[16], float (&acc2)[16], float (&acc3)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
        const float fold_kb =
            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
        const float as2 = eval_act_scale(c, xs, static_cast<int>(tok2), kb);
        const float as3 = has3 ? eval_act_scale(c, xs, static_cast<int>(tok3), kb) : 0.0f;
        const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
        const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
        const float ws2 = ROW_F32 ? (fold_kb * as2) : as2;
        const float ws3 = ROW_F32 ? (fold_kb * as3) : as3;
        float fold_lane = 1.0f;
        if constexpr (!ROW_F32) {
            fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[(static_cast<size_t>(rt) * c.nkb + kb) * 16u + lr])
                                  : eval_fold_scale_dyn(c, row0 + lr, kb);
        }
#pragma unroll
        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            const MadgRawUnit<G, KBITS> raw =
                fetch_madg_unit<G, KBITS>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
            const int xv0 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
            const int xv1 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
            const int xv2 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok2) * static_cast<size_t>(c.K) + base_k);
            const int xv3 =
                has3 ? *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok3) * static_cast<size_t>(c.K) + base_k)
                     : 0;
            uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk = raw.prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk = raw.cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const uint32_t code = (pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask;
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) | code) & kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    uint32_t w[4];
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const int h = static_cast<int>(mad_hash24(st[e4], aj, bj));
                        w[e4] = static_cast<uint32_t>(xe::dp4a(h, 0x01010101, -126));
                    }
                    const int w4 = static_cast<int>(pack4_i8(w[0], w[1], w[2], w[3]));
                    const int d0 = xe::dp4a(w4, xv0, 0);
                    const int d1 = xe::dp4a(w4, xv1, 0);
                    const int d2 = xe::dp4a(w4, xv2, 0);
                    const int d3 = has3 ? xe::dp4a(w4, xv3, 0) : 0;
                    const float fold_r =
                        ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                    acc1[r_loc] = sycl::fma(static_cast<float>(d1), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
                    acc2[r_loc] = sycl::fma(static_cast<float>(d2), ROW_F32 ? ws2 : (fold_r * as2), acc2[r_loc]);
                    if (has3) {
                        acc3[r_loc] = sycl::fma(static_cast<float>(d3), ROW_F32 ? ws3 : (fold_r * as3), acc3[r_loc]);
                    }
                }
            }
        }
    }
}

template<int KW, int SG, bool ROW_F32 = false>
inline void accum_direct_expert_i8_quad(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq, const float* xs,
                                        uint32_t tok0, uint32_t tok1, uint32_t tok2, uint32_t tok3, bool has3,
                                        uint32_t row0, int wave, int lane, float (&acc0)[16], float (&acc1)[16],
                                        float (&acc2)[16], float (&acc3)[16]) noexcept {
    constexpr int kVlanesPerLane = 32 / SG;
    const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
    const uint32_t lr = static_cast<uint32_t>(lane & 15);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const auto* s_bf16 = ROW_F32 ? nullptr : static_cast<const uint16_t*>(c.scale);
    for (uint32_t kb = static_cast<uint32_t>(wave); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
        const float fold_kb = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = eval_act_scale(c, xs, static_cast<int>(tok1), kb);
        const float as2 = eval_act_scale(c, xs, static_cast<int>(tok2), kb);
        const float as3 = has3 ? eval_act_scale(c, xs, static_cast<int>(tok3), kb) : 0.0f;
        const float ws0 = ROW_F32 ? (fold_kb * as0) : as0;
        const float ws1 = ROW_F32 ? (fold_kb * as1) : as1;
        const float ws2 = ROW_F32 ? (fold_kb * as2) : as2;
        const float ws3 = ROW_F32 ? (fold_kb * as3) : as3;
        float fold_lane = 1.0f;
        if constexpr (!ROW_F32) {
            fold_lane = bf16_g128 ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(row0 + lr) * c.nkb + kb])
                                  : eval_fold_scale_dyn(c, row0 + lr, kb);
        }
#pragma unroll
        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
            const int xv0 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + k_off);
            const int xv1 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + k_off);
            const int xv2 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok2) * static_cast<size_t>(c.K) + k_off);
            const int xv3 =
                has3 ? *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok3) * static_cast<size_t>(c.K) + k_off)
                     : 0;
#pragma unroll
            for (int r_loc = 0; r_loc < 16; ++r_loc) {
                const uint32_t r = row0 + static_cast<uint32_t>(r_loc);
                const int wv = *reinterpret_cast<const int*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_off);
                const float fold_r =
                    ROW_F32 ? 1.0f : sycl::select_from_group(sg, fold_lane, static_cast<uint32_t>(r_loc));
                acc0[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv0, 0)), ROW_F32 ? ws0 : (fold_r * as0), acc0[r_loc]);
                acc1[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv1, 0)), ROW_F32 ? ws1 : (fold_r * as1), acc1[r_loc]);
                acc2[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv2, 0)), ROW_F32 ? ws2 : (fold_r * as2), acc2[r_loc]);
                if (has3) {
                    acc3[r_loc] =
                        sycl::fma(static_cast<float>(xe::dp4a(wv, xv3, 0)), ROW_F32 ? ws3 : (fold_r * as3), acc3[r_loc]);
                }
            }
        }
    }
}

template<int KW, int SG, int FMT_MODE, bool ROW_F32 = false>
inline void accum_direct_expert_quad_dispatch(const sycl::sub_group& sg, const DevCtx& c, const int8_t* xq,
                                              const float* xs, uint32_t tok0, uint32_t tok1, uint32_t tok2,
                                              uint32_t tok3, bool has3, uint32_t rt, uint32_t row0, int wave, int lane,
                                              float (&acc0)[16], float (&acc1)[16], float (&acc2)[16],
                                              float (&acc3)[16]) noexcept {
    if constexpr (FMT_MODE == 4) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG)) {
            if (c.g == 4u && c.bits == 5u) {
                accum_direct_expert_madg_quad<4, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.g == 2u && c.bits == 3u) {
                accum_direct_expert_madg_quad<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.g == 4u && c.bits == 7u) {
                accum_direct_expert_madg_quad<4, 7, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.g == 2u && c.bits == 5u) {
                accum_direct_expert_madg_quad<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            }
        }
        return;
    } else if constexpr (FMT_MODE == 5) {
        if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            accum_direct_expert_i8_quad<KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, row0, wave, lane,
                                                         acc0, acc1, acc2, acc3);
        }
        return;
    } else if constexpr (FMT_MODE == 9) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 5u) {
                accum_direct_expert_mad_quad<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.bits == 6u) {
                accum_direct_expert_mad_quad<6, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            accum_direct_expert_i8_quad<KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, row0, wave, lane,
                                                         acc0, acc1, acc2, acc3);
        }
        return;
    } else if constexpr (FMT_MODE == 10) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 3u) {
                accum_direct_expert_mad_quad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.bits == 4u) {
                accum_direct_expert_mad_quad<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
            accum_direct_expert_madg_quad<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
        }
        return;
    } else if constexpr (FMT_MODE == 11) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 3u) {
                accum_direct_expert_mad_quad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.bits == 4u) {
                accum_direct_expert_mad_quad<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.bits == 5u) {
                accum_direct_expert_mad_quad<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            }
        }
        return;
    } else if constexpr (FMT_MODE == 7) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 2u) {
                accum_direct_expert_mad_quad<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.bits == 3u) {
                accum_direct_expert_mad_quad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
            accum_direct_expert_madg_quad<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
        }
        return;
    } else if constexpr (FMT_MODE == 8) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
            if (c.bits == 2u) {
                accum_direct_expert_mad_quad<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
            }
        } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u) {
            if (c.bits == 3u) {
                accum_direct_expert_madg_quad<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.bits == 5u) {
                accum_direct_expert_madg_quad<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            }
        }
        return;
    }
    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
        switch (c.bits) {
            case 2:
                accum_direct_expert_mad_quad<2, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
                break;
            case 3:
                accum_direct_expert_mad_quad<3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
                break;
            case 4:
                accum_direct_expert_mad_quad<4, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0,
                                                                 wave, lane, acc0, acc1, acc2, acc3);
                break;
            case 5:
                if constexpr (FMT_MODE != 6) {
                    accum_direct_expert_mad_quad<5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
                }
                break;
            case 6:
                if constexpr (FMT_MODE == 1 || FMT_MODE == 3) {
                    accum_direct_expert_mad_quad<6, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
                }
                break;
            case 7:
                if constexpr (FMT_MODE == 1 || FMT_MODE == 3) {
                    accum_direct_expert_mad_quad<7, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
                }
                break;
            default: break;
        }
    } else if constexpr (FMT_MODE == 2 || FMT_MODE == 3 || FMT_MODE == 6) {
        if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG)) {
            if (c.g == 4u && c.bits == 5u) {
                accum_direct_expert_madg_quad<4, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.g == 2u && c.bits == 3u) {
                accum_direct_expert_madg_quad<2, 3, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.g == 4u && c.bits == 7u) {
                accum_direct_expert_madg_quad<4, 7, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            } else if (c.g == 2u && c.bits == 5u) {
                accum_direct_expert_madg_quad<2, 5, KW, SG, ROW_F32>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt,
                                                                     row0, wave, lane, acc0, acc1, acc2, acc3);
            }
        } else if constexpr (FMT_MODE == 3) {
            if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
                accum_direct_expert_i8_quad<KW, SG>(sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, row0, wave, lane, acc0,
                                                    acc1, acc2, acc3);
            }
        }
    }
}

template<int KW, int SG, int FMT_MODE, bool ROW_F32 = false, int K_CAP = 2>
struct IqrMoeDirectMultiDedupKernel {
    static constexpr int kWg = KW * SG;
    MoeDirectMultiTable tbl;
    const int8_t* xq;
    const float* xs;
    const uint32_t* d_n_entries;
    const MoeDedupEntry* entries;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = tbl.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t u = gid / n_rt;
            if (u >= *d_n_entries) return;
            const uint32_t rt = gid - u * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));

            const int32_t e = entries[u].expert_id;
            const uint32_t cnt = entries[u].cnt;
            const uint32_t sp = entries[u].slots_packed;
            if (cnt == 0u) return;
            if (e < 0 || static_cast<uint32_t>(e) >= tbl.n_expert) {
                if (tid < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    for (uint32_t m = 0u; m < cnt && m < static_cast<uint32_t>(K_CAP); ++m) {
                        store_val(y_f32, y_bf16, ldy, (sp >> (m * 8u)) & 0xFFu, r, 0.0f);
                    }
                }
                return;
            }
            DevCtx c{};
            if (!resolve_direct_multi_dev(tbl, e, c)) {
                if (zero_missing && tid < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(tid);
                    for (uint32_t m = 0u; m < cnt && m < static_cast<uint32_t>(K_CAP); ++m) {
                        store_val(y_f32, y_bf16, ldy, (sp >> (m * 8u)) & 0xFFu, r, 0.0f);
                    }
                }
                return;
            }

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());
            const uint32_t sl0 = sp & 0xFFu;
            const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);

            if (cnt == 1u) {
                float acc0[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) acc0[q] = 0.0f;
                accum_direct_expert_dispatch<KW, SG, FMT_MODE, ROW_F32>(sg, c, xq, xs, tok0, rt, row0, wave, lane, 1.0f,
                                                                        false, acc0);
                const float rv0 = reduce16_rows<SG>(sg, lane, acc0);
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                     : eval_row_scale_dyn(c, r);
                            store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                    }
                } else {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv0;
                    } else {
                        s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv0;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        float sum0 = 0.0f;
#pragma unroll
                        for (int wv = 0; wv < KW; ++wv) {
                            sum0 += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                        }
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, sum0 * rs);
                    }
                }
                return;
            }

            if (K_CAP == 2 || cnt == 2u) {
                const uint32_t sl1 = (sp >> 8u) & 0xFFu;
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                float acc0[16];
                float acc1[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                }
                accum_direct_expert_pair_dispatch<KW, SG, FMT_MODE, ROW_F32>(sg, c, xq, xs, tok0, tok1, rt, row0, wave,
                                                                             lane, acc0, acc1);
                const float rv0 = reduce16_rows<SG>(sg, lane, acc0);
                const float rv1 = reduce16_rows<SG>(sg, lane, acc1);
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                     : eval_row_scale_dyn(c, r);
                            store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                            store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                    }
                } else {
                    const size_t base0 = static_cast<size_t>(wave) * 16u;
                    const size_t base1 = static_cast<size_t>(KW + wave) * 16u;
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const size_t rl = static_cast<size_t>(lane >> 1);
                            s_red[base0 + rl] = rv0;
                            s_red[base1 + rl] = rv1;
                        }
                    } else {
                        const size_t rl = static_cast<size_t>(lane);
                        s_red[base0 + rl] = rv0;
                        s_red[base1 + rl] = rv1;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        float sum0 = 0.0f;
                        float sum1 = 0.0f;
#pragma unroll
                        for (int wv = 0; wv < KW; ++wv) {
                            sum0 += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                            sum1 += s_red[static_cast<size_t>(KW + wv) * 16u + static_cast<size_t>(tid)];
                        }
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, sum0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, sum1 * rs);
                    }
                }
                return;
            }

            if constexpr (K_CAP == 4) {
                const uint32_t sl1 = (sp >> 8u) & 0xFFu;
                const uint32_t sl2 = (sp >> 16u) & 0xFFu;
                const uint32_t sl3 = (sp >> 24u) & 0xFFu;
                const bool has3 = (cnt >= 4u);
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                const uint32_t tok2 = a_sorted ? sl2 : (sl2 / top_k);
                const uint32_t tok3 = has3 ? (a_sorted ? sl3 : (sl3 / top_k)) : 0u;
                float acc0[16];
                float acc1[16];
                float acc2[16];
                float acc3[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                    acc2[q] = 0.0f;
                    acc3[q] = 0.0f;
                }
                accum_direct_expert_quad_dispatch<KW, SG, FMT_MODE, ROW_F32>(
                    sg, c, xq, xs, tok0, tok1, tok2, tok3, has3, rt, row0, wave, lane, acc0, acc1, acc2, acc3);
                const float rv0 = reduce16_rows<SG>(sg, lane, acc0);
                const float rv1 = reduce16_rows<SG>(sg, lane, acc1);
                const float rv2 = reduce16_rows<SG>(sg, lane, acc2);
                const float rv3 = has3 ? reduce16_rows<SG>(sg, lane, acc3) : 0.0f;
                if constexpr (KW == 1) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                            const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                     : eval_row_scale_dyn(c, r);
                            store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                            store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                            store_val(y_f32, y_bf16, ldy, sl2, r, rv2 * rs);
                            if (has3) store_val(y_f32, y_bf16, ldy, sl3, r, rv3 * rs);
                        }
                    } else {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                        store_val(y_f32, y_bf16, ldy, sl2, r, rv2 * rs);
                        if (has3) store_val(y_f32, y_bf16, ldy, sl3, r, rv3 * rs);
                    }
                } else {
                    const size_t base0 = static_cast<size_t>(wave) * 16u;
                    const size_t base1 = static_cast<size_t>(KW + wave) * 16u;
                    const size_t base2 = static_cast<size_t>(2 * KW + wave) * 16u;
                    const size_t base3 = static_cast<size_t>(3 * KW + wave) * 16u;
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) {
                            const size_t rl = static_cast<size_t>(lane >> 1);
                            s_red[base0 + rl] = rv0;
                            s_red[base1 + rl] = rv1;
                            s_red[base2 + rl] = rv2;
                            if (has3) s_red[base3 + rl] = rv3;
                        }
                    } else {
                        const size_t rl = static_cast<size_t>(lane);
                        s_red[base0 + rl] = rv0;
                        s_red[base1 + rl] = rv1;
                        s_red[base2 + rl] = rv2;
                        if (has3) s_red[base3 + rl] = rv3;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < 16) {
                        float sum0 = 0.0f;
                        float sum1 = 0.0f;
                        float sum2 = 0.0f;
                        float sum3 = 0.0f;
#pragma unroll
                        for (int wv = 0; wv < KW; ++wv) {
                            sum0 += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                            sum1 += s_red[static_cast<size_t>(KW + wv) * 16u + static_cast<size_t>(tid)];
                            sum2 += s_red[static_cast<size_t>(2 * KW + wv) * 16u + static_cast<size_t>(tid)];
                            if (has3) sum3 += s_red[static_cast<size_t>(3 * KW + wv) * 16u + static_cast<size_t>(tid)];
                        }
                        const uint32_t r = row0 + static_cast<uint32_t>(tid);
                        const float rs = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r)
                                                 : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, sum0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, sum1 * rs);
                        store_val(y_f32, y_bf16, ldy, sl2, r, sum2 * rs);
                        if (has3) store_val(y_f32, y_bf16, ldy, sl3, r, sum3 * rs);
                    }
                }
            }
        }
    }
};

// ---- Portable SYCL SLM P-Share Direct-Multi Kernel (NW contiguous rt-tiles per WG, KW=1, RowF32) ----
// Shares trellis continuation words (p[0..3] for TrellisMad, prev[0..kPrev-1] for TrellisMadG) across NW
// contiguous 16-row N-tiles in one work-group via a ping-pong SLM ring (2 * NW * 32 * 4 u32 = 4-8 KiB).
// Cuts B=2 TrellisMad DRAM reads from 2.0x to (1 + 1/NW)x (-37.5% at NW=4, -43.75% at NW=8) and eliminates
// (1 - 1/NW) of TrellisMadG prev-tile DRAM loads while staying 128-GRF portable across SG=16 and SG=32 GPUs.
template<int B>
inline void fetch_unit_cur_pshare(const uint32_t* w_u32, uint32_t nkb, uint32_t rt, uint32_t kb, uint32_t vlane,
                                  RawUnit<B, true>& r, uint32_t (&my_p)[4]) noexcept {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kN4 = B / 2;
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        const size_t off = (static_cast<size_t>(g) * 32u + static_cast<size_t>(vlane)) * 4u;
        const u32x4 v = *reinterpret_cast<const u32x4*>(unit + off);
        r.d[4 * g + 0] = v[0];
        r.d[4 * g + 1] = v[1];
        r.d[4 * g + 2] = v[2];
        r.d[4 * g + 3] = v[3];
    }
    if constexpr ((B & 1) != 0) {
        const size_t off = static_cast<size_t>(kN4) * 128u + static_cast<size_t>(vlane) * 2u;
        const u32x2 v = *reinterpret_cast<const u32x2*>(unit + off);
        r.d[4 * kN4 + 0] = v[0];
        r.d[4 * kN4 + 1] = v[1];
    }
    if constexpr (B == 2) {
        my_p[0] = r.d[0];
        my_p[1] = r.d[1];
        my_p[2] = r.d[2];
        my_p[3] = r.d[3];
    } else if constexpr (B == 3) {
        my_p[0] = r.d[0];
        my_p[1] = r.d[1];
        my_p[2] = r.d[3];
        my_p[3] = r.d[4];
    } else if constexpr (B == 4) {
        my_p[0] = r.d[0];
        my_p[1] = r.d[2];
        my_p[2] = r.d[4];
        my_p[3] = r.d[6];
    } else if constexpr (B == 5) {
        my_p[0] = r.d[0];
        my_p[1] = r.d[2];
        my_p[2] = r.d[5];
        my_p[3] = r.d[7];
    } else if constexpr (B == 6) {
        my_p[0] = r.d[0];
        my_p[1] = r.d[3];
        my_p[2] = r.d[6];
        my_p[3] = r.d[9];
    }
}

template<int B>
inline void fetch_unit_p_ext_pshare(const uint32_t* w_u32, uint32_t nkb, uint32_t rp, uint32_t kb, uint32_t vlane,
                                    uint32_t (&ext_p)[4]) noexcept {
    constexpr int kUdw = unit_dwords(B);
    const uint32_t* up =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
    if constexpr (B == 2) {
        const u32x4 pv = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(vlane) * 4u);
        ext_p[0] = pv[0];
        ext_p[1] = pv[1];
        ext_p[2] = pv[2];
        ext_p[3] = pv[3];
    } else if constexpr (B == 3) {
        const u32x4 pv = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(vlane) * 4u);
        ext_p[0] = pv[0];
        ext_p[1] = pv[1];
        ext_p[2] = pv[3];
        ext_p[3] = up[128u + static_cast<size_t>(vlane) * 2u];
    } else if constexpr (B == 4) {
        const u32x4 p0 = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(vlane) * 4u);
        const u32x4 p1 = *reinterpret_cast<const u32x4*>(up + 128u + static_cast<size_t>(vlane) * 4u);
        ext_p[0] = p0[0];
        ext_p[1] = p0[2];
        ext_p[2] = p1[0];
        ext_p[3] = p1[2];
    } else if constexpr (B == 5) {
        const u32x4 p0 = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(vlane) * 4u);
        const u32x4 p1 = *reinterpret_cast<const u32x4*>(up + 128u + static_cast<size_t>(vlane) * 4u);
        ext_p[0] = p0[0];
        ext_p[1] = p0[2];
        ext_p[2] = p1[1];
        ext_p[3] = p1[3];
    } else if constexpr (B == 6) {
        const u32x4 p0 = *reinterpret_cast<const u32x4*>(up + static_cast<size_t>(vlane) * 4u);
        const u32x4 p1 = *reinterpret_cast<const u32x4*>(up + 128u + static_cast<size_t>(vlane) * 4u);
        const u32x4 p2 = *reinterpret_cast<const u32x4*>(up + 256u + static_cast<size_t>(vlane) * 4u);
        ext_p[0] = p0[0];
        ext_p[1] = p0[3];
        ext_p[2] = p1[2];
        ext_p[3] = p2[1];
    }
}

template<int B, int NW, int SG, bool PAIR, bool ROW_F32 = true>
inline void accum_pshare_mad(const sycl::group<1>& grp, const DevCtx& c, const int8_t* xq, const float* xs,
                             uint32_t tok0, uint32_t tok1, uint32_t rt, int w, int lane,
                             const sycl::local_accessor<uint32_t, 1>& s_p, float (&acc0)[16],
                             float (&acc1)[16]) noexcept {
    constexpr int kVl = 32 / SG;
    const uint32_t st_mask = (1u << c.state_bits) - 1u;
    const uint32_t a24 = c.mad_a24;
    const uint32_t mb = c.mad_b;
    const uint32_t row0 = rt * 16u;
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const bool has_run = (c.run_tiles > 1u);
    const bool p_from_slm = has_run && (w > 0) && ((rt % c.run_tiles) != 0u);
    const bool p_ext = has_run && !p_from_slm;
    const uint32_t rp = has_run ? ((rt % c.run_tiles == 0u) ? (rt + c.run_tiles - 1u) : (rt - 1u)) : 0u;
    auto sp_idx = [](uint32_t buf, int ww, uint32_t vl, int e) noexcept -> size_t {
        return (((static_cast<size_t>(buf) * static_cast<size_t>(NW) + static_cast<size_t>(ww)) * 32u +
                 static_cast<size_t>(vl)) *
                    4u +
                static_cast<size_t>(e));
    };

    if (c.nkb == 0u) return;
    for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
        const uint32_t buf = kb & 1u;
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = PAIR ? eval_act_scale(c, xs, static_cast<int>(tok1), kb) : 0.0f;
        const float fold_kb = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, 0u, kb) : 1.0f;
        const float ws0 = as0 * fold_kb;
        const float ws1 = as1 * fold_kb;
        const uint16_t* s_bf16_tile =
            bf16_g128 ? (static_cast<const uint16_t*>(c.scale) +
                         (static_cast<size_t>(rt) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u)
                      : nullptr;

        RawUnit<B, true> u[kVl];
        uint32_t my_p[kVl][4] = {};
#pragma unroll
        for (int vl = 0; vl < kVl; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            fetch_unit_cur_pshare<B>(c.w_u32, c.nkb, rt, kb, vlane, u[vl], my_p[vl]);
            if (has_run && (w + 1 < NW)) {
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) s_p[sp_idx(buf, w, vlane, e4)] = my_p[vl][e4];
            }
            if (p_ext) {
                fetch_unit_p_ext_pshare<B>(c.w_u32, c.nkb, rp, kb, vlane, u[vl].p);
            } else if (!has_run) {
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) u[vl].p[e4] = my_p[vl][e4];
            }
        }
        if (has_run) {
            sycl::group_barrier(grp);
            if (p_from_slm) {
#pragma unroll
                for (int vl = 0; vl < kVl; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) u[vl].p[e4] = s_p[sp_idx(buf, w - 1, vlane, e4)];
                }
            }
        }

        if constexpr (SG == 16) {
            const size_t kb_off = static_cast<size_t>(kb) * kBlockK;
            const size_t x0b = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + kb_off;
            const uint32_t xv0a = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(lane) * 4u);
            const uint32_t xv0b = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(lane + 16) * 4u);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0a), 0x7E7E7E7E, 0) +
                              xe::dp4a(static_cast<int>(xv0b), 0x7E7E7E7E, 0);
            uint32_t xr0a[4], xr0b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                xr0a[e4] = splat_byte(xv0a, static_cast<uint32_t>(e4));
                xr0b[e4] = splat_byte(xv0b, static_cast<uint32_t>(e4));
            }
            int xsum1 = 0;
            uint32_t xr1a[4]{}, xr1b[4]{};
            if constexpr (PAIR) {
                const size_t x1b = static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + kb_off;
                const uint32_t xv1a = *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(lane) * 4u);
                const uint32_t xv1b =
                    *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(lane + 16) * 4u);
                xsum1 = xe::dp4a(static_cast<int>(xv1a), 0x7E7E7E7E, 0) +
                        xe::dp4a(static_cast<int>(xv1b), 0x7E7E7E7E, 0);
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    xr1a[e4] = splat_byte(xv1a, static_cast<uint32_t>(e4));
                    xr1b[e4] = splat_byte(xv1b, static_cast<uint32_t>(e4));
                }
            }
            uint32_t cw0[4][RawUnit<B, true>::NW], mw0[4][RawUnit<B, true>::NW];
            uint32_t cw1[4][RawUnit<B, true>::NW], mw1[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(u[0], cw0);
            build_trellis_mids<B>(cw0, mw0);
            build_trellis_columns<B>(u[1], cw1);
            build_trellis_mids<B>(cw1, mw1);
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r_loc = 15 - q;
                int d0 = -xsum0;
                int d1 = -xsum1;
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const int h0 = static_cast<int>(mad_hash24(trellis_state_fast<B>(cw0, mw0, q, e4, st_mask), a24, mb));
                    const int h1 = static_cast<int>(mad_hash24(trellis_state_fast<B>(cw1, mw1, q, e4, st_mask), a24, mb));
                    d0 = xe::dp4a(h0, static_cast<int>(xr0a[e4]), d0);
                    d0 = xe::dp4a(h1, static_cast<int>(xr0b[e4]), d0);
                    if constexpr (PAIR) {
                        d1 = xe::dp4a(h0, static_cast<int>(xr1a[e4]), d1);
                        d1 = xe::dp4a(h1, static_cast<int>(xr1b[e4]), d1);
                    }
                }
                if constexpr (ROW_F32) {
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), ws0, acc0[r_loc]);
                    if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), ws1, acc1[r_loc]);
                } else {
                    const float sf = bf16_g128 ? dev_f32_from_bf16(s_bf16_tile[r_loc])
                                               : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), as0 * sf, acc0[r_loc]);
                    if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), as1 * sf, acc1[r_loc]);
                }
            }
        } else {
            uint32_t cw[4][RawUnit<B, true>::NW], mw[4][RawUnit<B, true>::NW];
            build_trellis_columns<B>(u[0], cw);
            build_trellis_mids<B>(cw, mw);
            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const uint32_t xv0 =
                *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
            uint32_t xr0[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) xr0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
            int xsum1 = 0;
            uint32_t xr1[4]{};
            if constexpr (PAIR) {
                const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                    xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) xr1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
            }
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r_loc = 15 - q;
                int d0 = -xsum0;
                int d1 = -xsum1;
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    const int h = static_cast<int>(mad_hash24(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb));
                    d0 = xe::dp4a(h, static_cast<int>(xr0[e4]), d0);
                    if constexpr (PAIR) d1 = xe::dp4a(h, static_cast<int>(xr1[e4]), d1);
                }
                if constexpr (ROW_F32) {
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), ws0, acc0[r_loc]);
                    if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), ws1, acc1[r_loc]);
                } else {
                    const float sf = bf16_g128 ? dev_f32_from_bf16(s_bf16_tile[r_loc])
                                               : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                    acc0[r_loc] = sycl::fma(static_cast<float>(d0), as0 * sf, acc0[r_loc]);
                    if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), as1 * sf, acc1[r_loc]);
                }
            }
        }
    }
}

template<int G, int KBITS, int NW, int SG, bool PAIR, bool ROW_F32 = true>
inline void accum_pshare_madg(const sycl::group<1>& grp, const DevCtx& c, const int8_t* xq, const float* xs,
                              uint32_t tok0, uint32_t tok1, uint32_t rt, int w, int lane,
                              const sycl::local_accessor<uint32_t, 1>& s_p, float (&acc0)[16],
                              float (&acc1)[16]) noexcept {
    constexpr int kVl = 32 / SG;
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr int kStepU32 = 4 * KBITS;
    constexpr int kTileU32 = kS * kStepU32;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    const uint32_t row0 = rt * 16u;
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    const bool has_run = (c.run_tiles > 1u);
    const bool p_from_slm = has_run && (w > 0) && ((rt % c.run_tiles) != 0u);
    const bool p_ext = has_run && !p_from_slm;
    const uint32_t rp = has_run ? ((rt % c.run_tiles == 0u) ? (rt + c.run_tiles - 1u) : (rt - 1u)) : 0u;
    auto sp_idx = [](uint32_t buf, int ww, uint32_t vl, int p) noexcept -> size_t {
        return (((static_cast<size_t>(buf) * static_cast<size_t>(NW) + static_cast<size_t>(ww)) * 32u +
                 static_cast<size_t>(vl)) *
                    4u +
                static_cast<size_t>(p));
    };

    for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
        const uint32_t buf = kb & 1u;
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = PAIR ? eval_act_scale(c, xs, static_cast<int>(tok1), kb) : 0.0f;
        const float fold_kb = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, 0u, kb) : 1.0f;
        const float ws0 = as0 * fold_kb;
        const float ws1 = as1 * fold_kb;
        const uint16_t* s_bf16_tile =
            bf16_g128 ? (static_cast<const uint16_t*>(c.scale) +
                         (static_cast<size_t>(rt) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u)
                      : nullptr;

        const uint32_t* tile_cur =
            c.w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) *
                          static_cast<size_t>(kTileU32);
        const uint32_t* tile_prev =
            p_ext ? (c.w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) *
                                   static_cast<size_t>(kTileU32))
                  : nullptr;

        MadgRawUnit<G, KBITS> cur[kVl];
        uint32_t ext_p[kVl][kPrev];
#pragma unroll
        for (int vl = 0; vl < kVl; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                cur[vl].cur[s] = madg_read_lane4<KBITS>(tile_cur + static_cast<size_t>(s) * kStepU32, vlane);
            }
            if (has_run && (w + 1 < NW)) {
#pragma unroll
                for (int p = 0; p < kPrev; ++p) {
                    s_p[sp_idx(buf, w, vlane, p)] = cur[vl].cur[kS - kPrev + p];
                }
            }
            if (p_ext) {
#pragma unroll
                for (int p = 0; p < kPrev; ++p) {
                    ext_p[vl][p] =
                        madg_read_lane4<KBITS>(tile_prev + static_cast<size_t>(kS - kPrev + p) * kStepU32, vlane);
                }
            }
        }
        if (has_run) sycl::group_barrier(grp);

#pragma unroll
        for (int vl = 0; vl < kVl; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            if (p_from_slm) {
#pragma unroll
                for (int p = 0; p < kPrev; ++p) cur[vl].prev[p] = s_p[sp_idx(buf, w - 1, vlane, p)];
            } else if (p_ext) {
#pragma unroll
                for (int p = 0; p < kPrev; ++p) cur[vl].prev[p] = ext_p[vl][p];
            } else {
#pragma unroll
                for (int p = 0; p < kPrev; ++p) cur[vl].prev[p] = cur[vl].cur[kS - kPrev + p];
            }
        }

        if constexpr (SG == 16) {
            const size_t kb_off = static_cast<size_t>(kb) * kBlockK;
            const size_t x0b = static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + kb_off;
            const uint32_t xv0a = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(lane) * 4u);
            const uint32_t xv0b = *reinterpret_cast<const uint32_t*>(xq + x0b + static_cast<size_t>(lane + 16) * 4u);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0a), 0x7E7E7E7E, 0) +
                              xe::dp4a(static_cast<int>(xv0b), 0x7E7E7E7E, 0);
            uint32_t xr0a[4], xr0b[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                xr0a[e4] = splat_byte(xv0a, static_cast<uint32_t>(e4));
                xr0b[e4] = splat_byte(xv0b, static_cast<uint32_t>(e4));
            }
            int xsum1 = 0;
            uint32_t xr1a[4]{}, xr1b[4]{};
            if constexpr (PAIR) {
                const size_t x1b = static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + kb_off;
                const uint32_t xv1a = *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(lane) * 4u);
                const uint32_t xv1b =
                    *reinterpret_cast<const uint32_t*>(xq + x1b + static_cast<size_t>(lane + 16) * 4u);
                xsum1 = xe::dp4a(static_cast<int>(xv1a), 0x7E7E7E7E, 0) +
                        xe::dp4a(static_cast<int>(xv1b), 0x7E7E7E7E, 0);
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    xr1a[e4] = splat_byte(xv1a, static_cast<uint32_t>(e4));
                    xr1b[e4] = splat_byte(xv1b, static_cast<uint32_t>(e4));
                }
            }
            uint32_t st0[4] = {0u, 0u, 0u, 0u};
            uint32_t st1[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk0 = cur[0].prev[p];
                const uint32_t pk1 = cur[1].prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                    st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk0 = cur[0].cur[s];
                const uint32_t pk1 = cur[1].cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st0[e4] = ((st0[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk0 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                    st1[e4] = ((st1[e4] << static_cast<unsigned>(KBITS)) |
                               ((pk1 >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                              kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    int d0 = -xsum0;
                    int d1 = -xsum1;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const int h0 = static_cast<int>(mad_hash24(st0[e4], aj, bj));
                        const int h1 = static_cast<int>(mad_hash24(st1[e4], aj, bj));
                        d0 = xe::dp4a(h0, static_cast<int>(xr0a[e4]), d0);
                        d0 = xe::dp4a(h1, static_cast<int>(xr0b[e4]), d0);
                        if constexpr (PAIR) {
                            d1 = xe::dp4a(h0, static_cast<int>(xr1a[e4]), d1);
                            d1 = xe::dp4a(h1, static_cast<int>(xr1b[e4]), d1);
                        }
                    }
                    if constexpr (ROW_F32) {
                        acc0[r_loc] = sycl::fma(static_cast<float>(d0), ws0, acc0[r_loc]);
                        if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), ws1, acc1[r_loc]);
                    } else {
                        const float sf = bf16_g128 ? dev_f32_from_bf16(s_bf16_tile[r_loc])
                                                   : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                        acc0[r_loc] = sycl::fma(static_cast<float>(d0), as0 * sf, acc0[r_loc]);
                        if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), as1 * sf, acc1[r_loc]);
                    }
                }
            }
        } else {
            const size_t base_k = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(lane) * 4u;
            const uint32_t xv0 =
                *reinterpret_cast<const uint32_t*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + base_k);
            const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
            uint32_t xr0[4];
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) xr0[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
            int xsum1 = 0;
            uint32_t xr1[4]{};
            if constexpr (PAIR) {
                const uint32_t xv1 = *reinterpret_cast<const uint32_t*>(
                    xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + base_k);
                xsum1 = xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0);
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) xr1[e4] = splat_byte(xv1, static_cast<uint32_t>(e4));
            }
            uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int p = 0; p < kPrev; ++p) {
                const uint32_t pk = cur[0].prev[p];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) |
                              ((pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                             kStMask;
                }
            }
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const uint32_t pk = cur[0].cur[s];
#pragma unroll
                for (int e4 = 0; e4 < 4; ++e4) {
                    st[e4] = ((st[e4] << static_cast<unsigned>(KBITS)) |
                              ((pk >> static_cast<unsigned>(e4 * KBITS)) & kCodeMask)) &
                             kStMask;
                }
#pragma unroll
                for (int j = 0; j < G; ++j) {
                    const int r_loc = s * G + j;
                    const uint32_t aj = c.mad_a_g[j];
                    const uint32_t bj = c.mad_b_g[j];
                    int d0 = -xsum0;
                    int d1 = -xsum1;
#pragma unroll
                    for (int e4 = 0; e4 < 4; ++e4) {
                        const int h = static_cast<int>(mad_hash24(st[e4], aj, bj));
                        d0 = xe::dp4a(h, static_cast<int>(xr0[e4]), d0);
                        if constexpr (PAIR) d1 = xe::dp4a(h, static_cast<int>(xr1[e4]), d1);
                    }
                    if constexpr (ROW_F32) {
                        acc0[r_loc] = sycl::fma(static_cast<float>(d0), ws0, acc0[r_loc]);
                        if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), ws1, acc1[r_loc]);
                    } else {
                        const float sf = bf16_g128 ? dev_f32_from_bf16(s_bf16_tile[r_loc])
                                                   : eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(r_loc), kb);
                        acc0[r_loc] = sycl::fma(static_cast<float>(d0), as0 * sf, acc0[r_loc]);
                        if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(d1), as1 * sf, acc1[r_loc]);
                    }
                }
            }
        }
    }
}

template<int SG, bool PAIR, bool ROW_F32 = true>
inline void accum_pshare_i8(const DevCtx& c, const int8_t* xq, const float* xs, uint32_t tok0, uint32_t tok1,
                            uint32_t row0, int lane, float (&acc0)[16], float (&acc1)[16]) noexcept {
    constexpr int kVl = 32 / SG;
    const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
    const bool bf16_g128 = !ROW_F32 && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));
    for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
        const float as0 = eval_act_scale(c, xs, static_cast<int>(tok0), kb);
        const float as1 = PAIR ? eval_act_scale(c, xs, static_cast<int>(tok1), kb) : 0.0f;
        const float fold_kb = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
        const float ws0 = as0 * fold_kb;
        const float ws1 = as1 * fold_kb;
#pragma unroll
        for (int vl = 0; vl < kVl; ++vl) {
            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
            const int xv0 =
                *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + k_off);
            const int xv1 =
                PAIR ? *reinterpret_cast<const int*>(xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + k_off)
                     : 0;
#pragma unroll
            for (int r_loc = 0; r_loc < 16; ++r_loc) {
                const uint32_t r = row0 + static_cast<uint32_t>(r_loc);
                const int wv =
                    *reinterpret_cast<const int*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_off);
                if constexpr (ROW_F32) {
                    acc0[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv0, 0)), ws0, acc0[r_loc]);
                    if constexpr (PAIR) acc1[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv1, 0)), ws1, acc1[r_loc]);
                } else {
                    const float sf =
                        bf16_g128
                            ? dev_f32_from_bf16(
                                  static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) * c.nkb + kb])
                            : eval_fold_scale_dyn(c, r, kb);
                    acc0[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv0, 0)), as0 * sf, acc0[r_loc]);
                    if constexpr (PAIR) {
                        acc1[r_loc] = sycl::fma(static_cast<float>(xe::dp4a(wv, xv1, 0)), as1 * sf, acc1[r_loc]);
                    }
                }
            }
        }
    }
}

template<int NW, int SG, int FMT_MODE, bool DEDUP, bool ROW_F32 = true>
struct IqrMoeDirectMultiPShareKernel {
    static constexpr int kWg = NW * SG;
    static constexpr size_t kSlmU32 = static_cast<size_t>(2 * NW) * 32u * 4u;
    MoeDirectMultiTable tbl;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    const uint32_t* d_n_entries;
    const MoeDedupEntry* entries;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t n_slots;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;
    sycl::local_accessor<uint32_t, 1> s_p;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_wg_rt = (tbl.N / 16u) / static_cast<uint32_t>(NW);
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t u = gid / n_wg_rt;
            const uint32_t wg_rt = gid - u * n_wg_rt;
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int w = static_cast<int>(sg.get_group_linear_id());
            const uint32_t rt = wg_rt * static_cast<uint32_t>(NW) + static_cast<uint32_t>(w);
            const uint32_t row0 = rt * 16u;

            int32_t e = -1;
            uint32_t cnt = 1u;
            uint32_t sl0 = 0u;
            uint32_t sl1 = 0u;
            if constexpr (DEDUP) {
                if (u >= *d_n_entries) return;
                const MoeDedupEntry ent = entries[u];
                e = ent.expert_id;
                cnt = ent.cnt;
                if (cnt == 0u) return;
                sl0 = ent.slots_packed & 0xFFu;
                sl1 = (ent.slots_packed >> 8u) & 0xFFu;
            } else {
                if (u >= n_slots) return;
                e = expert_ids[u];
                sl0 = u;
            }

            if (e < 0 || static_cast<uint32_t>(e) >= tbl.n_expert) {
                if (lane < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    store_val(y_f32, y_bf16, ldy, sl0, r, 0.0f);
                    if constexpr (DEDUP) {
                        if (cnt >= 2u) store_val(y_f32, y_bf16, ldy, sl1, r, 0.0f);
                    }
                }
                return;
            }
            DevCtx c{};
            if (!resolve_direct_multi_dev(tbl, e, c)) {
                if (zero_missing && lane < 16) {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    store_val(y_f32, y_bf16, ldy, sl0, r, 0.0f);
                    if constexpr (DEDUP) {
                        if (cnt >= 2u) store_val(y_f32, y_bf16, ldy, sl1, r, 0.0f);
                    }
                }
                return;
            }

            const uint32_t tok0 = a_sorted ? sl0 : (sl0 / top_k);
            auto dispatch_fmt = [&](auto pair_tag, uint32_t t1, float (&a0)[16], float (&a1)[16]) {
                constexpr bool kPair = decltype(pair_tag)::value;
                if constexpr (FMT_MODE == 7) {
                    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                        if (c.bits == 2u) accum_pshare_mad<2, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                        else if (c.bits == 3u) accum_pshare_mad<3, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
                        accum_pshare_madg<2, 5, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    }
                } else if constexpr (FMT_MODE == 8) {
                    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad) && c.bits == 2u) {
                        accum_pshare_mad<2, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u) {
                        if (c.bits == 3u) accum_pshare_madg<2, 3, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                        else if (c.bits == 5u) accum_pshare_madg<2, 5, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    }
                } else if constexpr (FMT_MODE == 9) {
                    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                        if (c.bits == 5u) accum_pshare_mad<5, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                        else if (c.bits == 6u) accum_pshare_mad<6, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    } else if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
                        accum_pshare_i8<SG, kPair, ROW_F32>(c, xq, xs, tok0, t1, row0, lane, a0, a1);
                    }
                } else if constexpr (FMT_MODE == 10) {
                    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                        if (c.bits == 3u) accum_pshare_mad<3, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                        else if (c.bits == 4u) accum_pshare_mad<4, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
                        accum_pshare_madg<2, 5, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    }
                } else if constexpr (FMT_MODE == 11) {
                    if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                        if (c.bits == 3u) accum_pshare_mad<3, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                        else if (c.bits == 4u) accum_pshare_mad<4, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                        else if (c.bits == 5u) accum_pshare_mad<5, NW, SG, kPair, ROW_F32>(grp, c, xq, xs, tok0, t1, rt, w, lane, s_p, a0, a1);
                    }
                }
            };

            if (!DEDUP || cnt == 1u) {
                float acc0[16];
                float dummy[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) acc0[q] = 0.0f;
                dispatch_fmt(std::false_type{}, 0u, acc0, dummy);
                const float rv0 = reduce16_rows<SG>(sg, lane, acc0);
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                        const float rs =
                            ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                    }
                } else {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    const float rs =
                        ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : eval_row_scale_dyn(c, r);
                    store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                }
            } else {
                const uint32_t tok1 = a_sorted ? sl1 : (sl1 / top_k);
                float acc0[16];
                float acc1[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                }
                dispatch_fmt(std::true_type{}, tok1, acc0, acc1);
                const float rv0 = reduce16_rows<SG>(sg, lane, acc0);
                const float rv1 = reduce16_rows<SG>(sg, lane, acc1);
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                        const float rs =
                            ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : eval_row_scale_dyn(c, r);
                        store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                        store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                    }
                } else {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    const float rs =
                        ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : eval_row_scale_dyn(c, r);
                    store_val(y_f32, y_bf16, ldy, sl0, r, rv0 * rs);
                    store_val(y_f32, y_bf16, ldy, sl1, r, rv1 * rs);
                }
            }
        }
    }
};

template<int KW, int SG, int FMT_MODE, bool SPLIT_EXPERT = false, bool ROW_F32 = false>
struct IqrMoeDirectMultiFusedCombineKernel {
    static constexpr int kWg = KW * SG;
    MoeDirectMultiTable tbl;
    const int8_t* xq;
    const float* xs;
    const int32_t* expert_ids;
    const float* router_w;
    const float* shared_f32;
    const uint16_t* shared_bf16;
    const float* shared_gate;
    float* out_f32;
    uint16_t* out_bf16;
    int64_t ld_out;
    uint32_t T;
    uint32_t top_k;
    bool add_out;
    sycl::local_accessor<float, 1> s_red;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_rt = tbl.N / 16u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t t = gid / n_rt;
            if (t >= T) return;
            const uint32_t rt = gid - t * n_rt;
            const uint32_t row0 = rt * 16u;
            const int tid = static_cast<int>(it.get_local_id(0));
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int wave = static_cast<int>(sg.get_group_linear_id());

            float acc[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) acc[r] = 0.0f;

            const float* split_rs_ptr = nullptr;
            if constexpr (SPLIT_EXPERT) {
                // Host guarantees top_k * kWaysPerExp <= KW: each expert is processed by 1 sub-group (KW <= 8) or split
                // across 2 sub-groups along K (KW == 16, doubling XVE occupancy on SG=16 and halving serial K depth on
                // both SG=16 and SG=32), while letting `tbl` die immediately before the inner decoder loop.
                constexpr int kWaysPerExp = (KW >= 16) ? 2 : 1;
                const int exp_k = wave / kWaysPerExp;
                const int sub_w = (kWaysPerExp > 1) ? (wave % kWaysPerExp) : 0;
                if (static_cast<uint32_t>(exp_k) < top_k) {
                    const uint32_t s = t * top_k + static_cast<uint32_t>(exp_k);
                    const int32_t e = expert_ids[s];
                    DevCtx c{};
                    if (resolve_direct_multi_dev(tbl, e, c)) {
                        if constexpr (ROW_F32) split_rs_ptr = static_cast<const float*>(c.scale);
                        const float rw_k = router_w[s];
                        accum_direct_expert_dispatch<kWaysPerExp, SG, FMT_MODE, ROW_F32>(
                            sg, c, xq, xs, s, rt, row0, sub_w, lane, rw_k, !ROW_F32, acc);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t s = t * top_k + k;
                    const int32_t e = expert_ids[s];
                    DevCtx c{};
                    if (!resolve_direct_multi_dev(tbl, e, c)) continue;
                    const float rw_k = router_w[s];
                    accum_direct_expert_dispatch<KW, SG, FMT_MODE, false>(sg, c, xq, xs, s, rt, row0, wave, lane, rw_k,
                                                                          true, acc);
                }
            }

            float rv = reduce16_rows<SG>(sg, lane, acc);
            if constexpr (SPLIT_EXPERT && ROW_F32) {
                if (split_rs_ptr != nullptr) {
                    if constexpr (SG == 32) {
                        if ((lane & 1) == 0) rv *= split_rs_ptr[row0 + static_cast<uint32_t>(lane >> 1)];
                    } else {
                        rv *= split_rs_ptr[row0 + static_cast<uint32_t>(lane)];
                    }
                }
            }
            if constexpr (SG == 32) {
                if ((lane & 1) == 0) {
                    s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane >> 1)] = rv;
                }
            } else {
                s_red[static_cast<size_t>(wave) * 16u + static_cast<size_t>(lane)] = rv;
            }
            sycl::group_barrier(it.get_group());
            if (tid < 16) {
                float sum = 0.0f;
                if constexpr (SPLIT_EXPERT && KW == 16) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sum += s_red[static_cast<size_t>(2 * k) * 16u + static_cast<size_t>(tid)] +
                               s_red[static_cast<size_t>(2 * k + 1) * 16u + static_cast<size_t>(tid)];
                    }
                } else {
#pragma unroll
                    for (int wv = 0; wv < KW; ++wv) {
                        sum += s_red[static_cast<size_t>(wv) * 16u + static_cast<size_t>(tid)];
                    }
                }
                const uint32_t r = row0 + static_cast<uint32_t>(tid);
                const size_t ooff = static_cast<size_t>(t) * static_cast<size_t>(ld_out) + static_cast<size_t>(r);
                if (add_out) {
                    if (out_bf16 != nullptr) sum += dev_f32_from_bf16(out_bf16[ooff]);
                    else sum += out_f32[ooff];
                }
                if (shared_f32 != nullptr || shared_bf16 != nullptr) {
                    const float sh_scale =
                        shared_gate != nullptr ? (1.0f / (1.0f + sycl::exp(-shared_gate[t]))) : 1.0f;
                    const size_t soff = static_cast<size_t>(t) * static_cast<size_t>(tbl.N) + static_cast<size_t>(r);
                    const float sv =
                        shared_bf16 != nullptr ? dev_f32_from_bf16(shared_bf16[soff]) : shared_f32[soff];
                    sum = sycl::fma(sv, sh_scale, sum);
                }
                if (out_bf16 != nullptr) out_bf16[ooff] = dev_bf16_from_f32(sum);
                else out_f32[ooff] = sum;
            }
        }
    }
};

// ============================================================================
// 3. Sorted Small-Run Zero-SLM Wave-per-Tile DP4a dot_run (1..2 rows/run)
// ============================================================================

template<int B, bool ROW_F32, int SG>
struct IqrMoeSmallRunMadKernel {
    static constexpr int RTB = 4;  // 4 tiles (64 output rows) per WG, 0 SLM, 0 barrier
    static constexpr int kWg = RTB * SG;
    static constexpr int kVlanesPerLane = 32 / SG;
    MoeWeightsDev w;
    const int8_t* xq;
    const float* xs;
    const int32_t* sorted_slots;
    const uint32_t* counts;
    const RunEntry* small_map;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t tok_div;
    bool a_sorted;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_runs = counts[0];
            const uint32_t n_tn = (w.N + 63u) / 64u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t run_idx = gid / n_tn;
            if (run_idx >= n_runs) return;
            const uint32_t tn = gid - run_idx * n_tn;

            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const uint32_t rt = tn * 4u + static_cast<uint32_t>(sgid);
            const uint32_t row0 = rt * 16u;
            if (row0 >= w.N) return;

            const RunEntry re = small_map[run_idx];
            if (re.nrows > 2u) return;  // 3..16-row tiles in this map belong to the M_VAL=16 MMA class
            DevCtx c{};
            if (!resolve_expert_dev(w, static_cast<int32_t>(re.expert), c)) return;

            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;

            for (uint32_t m0 = 0u; m0 < re.nrows; m0 += 2u) {
                const bool two = (m0 + 1u < re.nrows);
                const uint32_t r0_s = re.rs + m0;
                const uint32_t r1_s = two ? (r0_s + 1u) : r0_s;
                const int32_t sl0 = a_sorted ? static_cast<int32_t>(r0_s) : sorted_slots[r0_s];
                const int32_t sl1 = two ? (a_sorted ? static_cast<int32_t>(r1_s) : sorted_slots[r1_s]) : -1;
                const bool ok0 = sl0 >= 0;
                const bool ok1 = two && (sl1 >= 0);
                const uint32_t tok0 = ok0 ? (a_sorted ? r0_s : (static_cast<uint32_t>(sl0) / tok_div)) : 0u;
                const uint32_t tok1 = ok1 ? (a_sorted ? r1_s : (static_cast<uint32_t>(sl1) / tok_div)) : 0u;

                float acc0[16];
                float acc1[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                    acc0[q] = 0.0f;
                    acc1[q] = 0.0f;
                }

                RawUnit<B, true> cur[kVlanesPerLane];
                RawUnit<B, true> nxt[kVlanesPerLane];
#pragma unroll
                for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                    const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                    cur[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, 0u, vlane, c.nkb > 0u);
                }

                for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                    if (kb + 1u < c.nkb) {
#pragma unroll
                        for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                            const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                            nxt[vl] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb + 1u, vlane, true);
                        }
                    }
                    const float as0 = ok0 ? eval_act_scale(c, xs, static_cast<int>(tok0), kb) : 0.0f;
                    const float as1 = ok1 ? eval_act_scale(c, xs, static_cast<int>(tok1), kb) : 0.0f;
                    const float cf = ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, row0, kb) : 1.0f;
                    const float sc0_rf = cf * as0;
                    const float sc1_rf = cf * as1;
                    float ws_lane = 1.0f;
                    if constexpr (!ROW_F32) {
                        ws_lane = eval_fold_scale_dyn(c, row0 + static_cast<uint32_t>(lane & 15), kb);
                    }

#pragma unroll
                    for (int vl = 0; vl < kVlanesPerLane; ++vl) {
                        const uint32_t vlane = static_cast<uint32_t>(lane + vl * SG);
                        uint32_t cw[4][RawUnit<B, true>::NW];
                        uint32_t mw[4][RawUnit<B, true>::NW];
                        build_trellis_columns<B>(cur[vl], cw);
                        build_trellis_mids<B>(cw, mw);

                        const size_t koff = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(vlane) * 4u;
                        const uint32_t xv0 = ok0 ? *reinterpret_cast<const uint32_t*>(
                                                       xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + koff)
                                                 : 0u;
                        const uint32_t xv1 = ok1 ? *reinterpret_cast<const uint32_t*>(
                                                       xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + koff)
                                                 : 0u;
                        const int xsum0 = xe::dp4a(static_cast<int>(xv0), 0x7E7E7E7E, 0);
                        const int xsum1 = ok1 ? xe::dp4a(static_cast<int>(xv1), 0x7E7E7E7E, 0) : 0;
                        uint32_t r0_rep[4], r1_rep[4];
#pragma unroll
                        for (int e4 = 0; e4 < 4; ++e4) {
                            r0_rep[e4] = splat_byte(xv0, static_cast<uint32_t>(e4));
                            r1_rep[e4] = ok1 ? splat_byte(xv1, static_cast<uint32_t>(e4)) : 0u;
                        }

                        dispatch_mad24(a24, [&](auto mad24_tag) {
                            constexpr bool kM24 = decltype(mad24_tag)::value;
#pragma unroll
                            for (int q = 0; q < 16; ++q) {
                                const int r_loc = 15 - q;
                                int d0 = -xsum0;
                                int d1 = -xsum1;
#pragma unroll
                                for (int e4 = 0; e4 < 4; ++e4) {
                                    const uint32_t h =
                                        mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e4, st_mask), a24, mb);
                                    d0 = xe::dp4a(static_cast<int>(h), static_cast<int>(r0_rep[e4]), d0);
                                    if (ok1) d1 = xe::dp4a(static_cast<int>(h), static_cast<int>(r1_rep[e4]), d1);
                                }
                                const float ws =
                                    ROW_F32 ? 1.0f : sycl::select_from_group(sg, ws_lane, static_cast<uint32_t>(r_loc));
                                acc0[r_loc] = sycl::fma(static_cast<float>(d0), ROW_F32 ? sc0_rf : (ws * as0), acc0[r_loc]);
                                if (ok1) {
                                    acc1[r_loc] =
                                        sycl::fma(static_cast<float>(d1), ROW_F32 ? sc1_rf : (ws * as1), acc1[r_loc]);
                                }
                            }
                        });
                        cur[vl] = nxt[vl];
                    }
                }

                const float v0 = reduce16_rows<SG>(sg, lane, acc0);
                const float v1 = two ? reduce16_rows<SG>(sg, lane, acc1) : 0.0f;
                if constexpr (SG == 32) {
                    if ((lane & 1) == 0) {
                        const uint32_t r = row0 + static_cast<uint32_t>(lane >> 1);
                        const float rs_w = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                        store_val(y_f32, y_bf16, ldy, r0_s, r, ok0 ? (v0 * rs_w) : 0.0f);
                        if (two) store_val(y_f32, y_bf16, ldy, r1_s, r, ok1 ? (v1 * rs_w) : 0.0f);
                    }
                } else {
                    const uint32_t r = row0 + static_cast<uint32_t>(lane);
                    const float rs_w = ROW_F32 ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                    store_val(y_f32, y_bf16, ldy, r0_s, r, ok0 ? (v0 * rs_w) : 0.0f);
                    if (two) store_val(y_f32, y_bf16, ldy, r1_s, r, ok1 ? (v1 * rs_w) : 0.0f);
                }
            }
        }
    }
};

// ============================================================================
// 4. 3-GPU Grouped MoE Int8 MMA Prefill Kernels + DP4a Grouped Fallback
// ============================================================================

struct MoeMmaArgs {
    MoeWeightsDev w;
    const int8_t* xq = nullptr;
    const float* xs = nullptr;
    const int32_t* sorted_slots = nullptr;
    const uint32_t* counts = nullptr;
    const RunEntry* mma_map = nullptr;
    float* y_f32 = nullptr;
    uint16_t* y_bf16 = nullptr;
    int64_t ldy = 0;
    uint32_t tok_div = 1;
    bool a_sorted = false;
    uint32_t count_idx = 1;   ///< which counts[] entry bounds this launch (1 = big-run map, 0 = small/mid map)
    bool mid_only = false;    ///< true: process only the 3..16-row tiles of the small/mid map (M_VAL=16 class)
};

struct MoeGuActMmaArgs {
    MoeWeightsDev w;
    const int8_t* xq = nullptr;
    const float* xs = nullptr;
    const int32_t* sorted_slots = nullptr;
    const uint32_t* counts = nullptr;
    const RunEntry* mma_map = nullptr;
    int8_t* h_q = nullptr;
    float* h_s = nullptr;
    uint32_t inter = 0;
    uint32_t tok_div = 1;
    bool a_sorted = false;
    bool act_rotated = true;
    const float* xform_smooth_inv = nullptr;
    const uint8_t* xform_sign = nullptr;
    float act_scale = 1.0f;
    bool zero_empty_scale = false;
    uint16_t* act_out_bf16 = nullptr;
};

template<int BM, int BN, int kLanes>
inline void zero_tail_tile(const MoeMmaArgs& a, const RunEntry& re, uint32_t tn, int lid) noexcept {
    const uint32_t col0 = tn * static_cast<uint32_t>(BN);
    const uint32_t cols = (col0 + static_cast<uint32_t>(BN) <= a.w.N) ? static_cast<uint32_t>(BN) : (a.w.N - col0);
    const uint32_t tot = re.nrows * cols;
    for (uint32_t idx = static_cast<uint32_t>(lid); idx < tot; idx += static_cast<uint32_t>(kLanes)) {
        const uint32_t rr = idx / cols;
        const uint32_t cc = idx - rr * cols;
        store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, col0 + cc, 0.0f);
    }
}

template<int BM, int kLanes>
inline void load_run_tokens(const MoeMmaArgs& a, const RunEntry& re, int lid, int32_t* s_tok) noexcept {
    for (int r = lid; r < BM; r += kLanes) {
        if (static_cast<uint32_t>(r) < re.nrows) {
            const uint32_t sr = re.rs + static_cast<uint32_t>(r);
            if (a.a_sorted) {
                s_tok[r] = static_cast<int32_t>(sr);
            } else {
                const int32_t sl = a.sorted_slots[sr];
                s_tok[r] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
            }
        } else {
            s_tok[r] = -1;
        }
    }
}

// ---- 4a. Intel XMX16 (Xe2) and XMX8 (Xe-HPG) Grouped MoE Kernel ----

template<int JN, int B, int BM_SG = 32, int NSGM = 1>
struct IqrMoeXmxKernel {
    static constexpr int IM = 8;
    static constexpr int IK = 32;
    static constexpr int BN = 64;
    static constexpr int BM = BM_SG * NSGM;
    static constexpr int MT = BM_SG / IM;
    static constexpr int kSgsN = BN / JN;
    static constexpr int kSgs = NSGM * kSgsN;
    static constexpr int kLanes = kSgs * JN;
    static constexpr int kBwLd = kVnniLd<JN>;
    static constexpr int kTokBytes = BM * 4;
    static constexpr int kXsBytes = BM * 4;
    static constexpr int kSaBytes = BM * kBlockK;
    static constexpr int kBwSgBytes = 32 * kBwLd * 4;
    // All NSGM M-subgroups share the kSgsN decoded B panels in SLM (NSGM x cooperative B decode + reuse).
    static constexpr int kLocal = kTokBytes + kXsBytes + kSaBytes + kSgsN * kBwSgBytes;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    void operator()(sycl::nd_item<1> it) const {
#if IQR_MOE_INTEL
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m_sg = sgid / kSgsN;
        const int n_sg = sgid % kSgsN;
        const int row_base = m_sg * BM_SG;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto* s_tok = reinterpret_cast<int32_t*>(base.get());
        auto* s_xs = reinterpret_cast<float*>(base.get() + kTokBytes);
        auto sA = local_as<int8_t>(base + kTokBytes + kXsBytes);
        auto bl = local_as<int8_t>(base + kTokBytes + kXsBytes + kSaBytes + static_cast<ptrdiff_t>(n_sg) * kBwSgBytes);
        auto* bw_sg = reinterpret_cast<uint32_t*>(bl.get());

        load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
        sycl::group_barrier(grp);

        const uint32_t rt =
            (JN == 16) ? static_cast<uint32_t>(tn * 4u + static_cast<uint32_t>(n_sg))
                       : static_cast<uint32_t>(tn * 4u + static_cast<uint32_t>(n_sg >> 1));
        const int r_half = (JN == 16) ? 0 : (n_sg & 1);
        const uint32_t row0 = rt * 16u;
        const uint32_t r_out = row0 + static_cast<uint32_t>(r_half * 8 + lane);
        const bool sg_live = (row0 < c.N);
        const bool m_live = static_cast<uint32_t>(row_base) < re.nrows;

        float acc[MT][IM] = {};

        constexpr int kVTotal = 32 / JN;
        constexpr int kVPerSg = (kVTotal >= NSGM) ? (kVTotal / NSGM) : 1;
        constexpr int kQSplit = (NSGM > kVTotal) ? (NSGM / kVTotal) : 1;
        const int v_base = (kVTotal >= NSGM) ? (m_sg * kVPerSg) : (m_sg / kQSplit);
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r[kVPerSg];
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r[kVPerSg];
        if constexpr (B < 8) {
            if (sg_live && c.nkb > 0u) {
#pragma unroll
                for (int vi = 0; vi < kVPerSg; ++vi) {
                    cur_r[vi] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, 0u,
                                                    static_cast<uint32_t>(lane + (v_base + vi) * JN), true);
                }
            }
        }

        constexpr uint32_t kChunks = static_cast<uint32_t>((BM * kBlockK) / 16);
        const uint32_t live_rows_pad = ((re.nrows + static_cast<uint32_t>(IM) - 1u) / static_cast<uint32_t>(IM)) *
                                       static_cast<uint32_t>(IM);
        const uint32_t live_chunks = (live_rows_pad * 8u < kChunks) ? (live_rows_pad * 8u) : kChunks;
        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            for (int r = lid; r < BM; r += kLanes) {
                const int32_t tok = s_tok[r];
                s_xs[r] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
            }
            for (uint32_t ch = static_cast<uint32_t>(lid); ch < live_chunks; ch += static_cast<uint32_t>(kLanes)) {
                const uint32_t rr = ch >> 3;
                const uint32_t c16 = ch & 7u;
                const int32_t tok = s_tok[rr];
                const u32x4 v =
                    (tok >= 0) ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                                                 k0 + static_cast<size_t>(c16) * 16u)
                               : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(rr * kBlockK + c16 * 16u)) = v;
            }
            if (sg_live) {
                if constexpr (B < 8) {
                    if (kb + 1u < c.nkb) {
#pragma unroll
                        for (int vi = 0; vi < kVPerSg; ++vi) {
                            nxt_r[vi] = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb + 1u,
                                                            static_cast<uint32_t>(lane + (v_base + vi) * JN), true);
                        }
                    }
                    decode_raw_to_vnni<JN, B, NSGM>(cur_r, c, lane, r_half, bw_sg, m_sg);
#pragma unroll
                    for (int vi = 0; vi < kVPerSg; ++vi) cur_r[vi] = nxt_r[vi];
                } else {
                    decode_unit_to_vnni<JN, B, NSGM>(c, rt, kb, lane, r_half, bw_sg, m_sg);
                }
            }
            sycl::group_barrier(grp);

            if (sg_live && m_live) {
                mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> ci[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) mx::joint_matrix_fill(sg, ci[mt], 0);

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, JN, mx::layout::ext_intel_packed> bm;
                    mx::joint_matrix_load(sg, bm, bl + static_cast<ptrdiff_t>(p) * 8 * kBwLd * 4, size_t{kBwLd} * 4u);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int r_local = row_base + mt * IM;
                        if (static_cast<uint32_t>(r_local) < re.nrows) {
                            mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> am;
                            mx::joint_matrix_load(
                                sg, am, sA + static_cast<ptrdiff_t>(r_local) * kBlockK + static_cast<ptrdiff_t>(p) * IK,
                                kBlockK);
                            mx::joint_matrix_mad(sg, ci[mt], am, bm, ci[mt]);
                        }
                    }
                }

                const float ws = (r_out < c.N) ? eval_fold_scale_dyn(c, r_out, kb) : 0.0f;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r_local = row_base + mt * IM;
                    if (static_cast<uint32_t>(r_local) < re.nrows) {
                        int idx = 0;
                        mx::joint_matrix_apply(sg, ci[mt], [&](int32_t& v) {
                            const int rr = r_local + idx;
                            acc[mt][idx] = sycl::fma(static_cast<float>(v), ws * s_xs[rr], acc[mt][idx]);
                            ++idx;
                        });
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (sg_live && m_live && r_out < c.N) {
            const float rsc = eval_row_scale_dyn(c, r_out);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int i = 0; i < IM; ++i) {
                    const uint32_t rr = static_cast<uint32_t>(row_base + mt * IM + i);
                    if (rr < re.nrows) {
                        const float out_v = (s_tok[rr] >= 0) ? (acc[mt][i] * rsc) : 0.0f;
                        store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, r_out, out_v);
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<STRATA_SUB_GROUP(JN)>};
    }
};

// Wide-N Intel Xe2 XMX16 Grouped MoE Kernel (BM=64, 128, or 256, BN=128, BK=128, 16 SGs = 256 threads, 256 GRF,
// 26.0 / 35.5 / 36.5 KiB SLM -> 2 WGs/Xe-core). Each pair of SGs (32 threads) decodes 1 unique 16x128 trellis unit
// directly into bank-padded VNNI SLM (zero duplicate loads). BM=128 and BM=256 execute sequential 64-row XMX passes
// over the decoded sB_u32 while reusing the same 4 `ci` joint_matrix tiles (zero register spill, no joint_matrix live
// across barriers), cutting Trellis weight loads/decodes by 2x-4x at large prefill batches. For U8Group256RowBf16,
// hoists row scale2 to the epilogue and caches s1_u8 across each 256-K pair of kb blocks.
template<int B, int BM_ = 64>
struct IqrMoeXmx128Kernel {
    [[maybe_unused]] static constexpr int IM = 8;
    [[maybe_unused]] static constexpr int JN = 16;
    [[maybe_unused]] static constexpr int IK = 32;
    static constexpr int BM = BM_;
    static constexpr int kMPass = BM / 64;
    static constexpr int kSaRows = (BM <= 128) ? BM : 128;
    static_assert(BM == 64 || BM == 128, "IqrMoeXmx128Kernel supports BM=64 or BM=128");
    static constexpr int BN = 128;
    [[maybe_unused]] static constexpr int BK = kBlockK;                       // 128
    [[maybe_unused]] static constexpr int kSaLd = BK + 16;                    // 144 B (16B aligned, bank-padded)
    [[maybe_unused]] static constexpr int kSbLd = BN + 4;                     // 132 dwords = 528 B (16B aligned, gcd(33,32)=1: 0 bank conflicts for u32x4)
    static constexpr int kLanes = 256;                                        // 16 SGs: 4 M-SGs x 4 N-SGs
    static constexpr int kTokBytes = BM * 4;                                  // 256 / 512 / 1024 B
    static constexpr int kXsBytes = BM * 4;                                   // 256 / 512 / 1024 B
    [[maybe_unused]] static constexpr int kSaBytes = kSaRows * kSaLd;         // 9216 / 18432 B
    [[maybe_unused]] static constexpr int kSbBytes = (BK / 4) * kSbLd * 4;    // 16896 B
    static constexpr int kLocal = kTokBytes + kXsBytes + kSaBytes + kSbBytes;  // <= 37376 B <= 64 KiB
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    void operator()(sycl::nd_item<1> it) const {
#if IQR_MOE_INTEL
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wm = sgid >> 2;  // 0..3 (16 rows per 64-row pass)
        const int wn = sgid & 3;   // 0..3 (32 cols each)
        const int row_base = wm * 16;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto* s_tok = reinterpret_cast<int32_t*>(base.get());
        auto* s_xs = reinterpret_cast<float*>(base.get() + kTokBytes);
        auto sA = local_as<int8_t>(base + kTokBytes + kXsBytes);
        auto sB_i8 = local_as<int8_t>(base + kTokBytes + kXsBytes + kSaBytes);
        auto* sB_u32 = reinterpret_cast<uint32_t*>(sB_i8.get());

        load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
        sycl::group_barrier(grp);

        const uint32_t col_base = tn * 128u + static_cast<uint32_t>(wn * 32);
        const uint32_t r0 = col_base + static_cast<uint32_t>(lane);
        const uint32_t r1 = r0 + 16u;
        const bool n0_live = (col_base < c.N);
        const bool m0_live = static_cast<uint32_t>(row_base) < re.nrows;
        const bool m1_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base) < re.nrows);
        const bool hi1_live = (BM >= 128) && (re.nrows > 64u);

        const int u = sgid >> 1;
        const uint32_t vl = static_cast<uint32_t>(((sgid & 1) << 4) | lane);
        const uint32_t rt_u = tn * 8u + static_cast<uint32_t>(u);
        const bool u_live = (rt_u * 16u < c.N);

        const int ld_r0 = lid >> 3;
        const int ld_r1 = ld_r0 + 32;
        const int ld_c16 = lid & 7;
        const int32_t tok0 = s_tok[ld_r0];
        const int32_t tok1 = s_tok[ld_r1];
        [[maybe_unused]] int32_t tok2 = -1, tok3 = -1;
        if constexpr (BM >= 128) {
            tok2 = s_tok[ld_r0 + 64];
            tok3 = s_tok[ld_r0 + 96];
        }

        const uint32_t st_mask = (1u << c.state_bits) - 1u;
        const uint32_t a24 = c.mad_a24;
        const uint32_t mb = c.mad_b;
        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);

        float acc[kMPass * 2][2][IM] = {};
        float ws0 = 0.0f;
        float ws1 = 0.0f;

        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r{};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r{};
        [[maybe_unused]] u32x4 cur_bv[4]{};
        [[maybe_unused]] u32x4 nxt_bv[4]{};
        if constexpr (B < 8) {
            if (u_live && c.nkb > 0u) {
                cur_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_u, 0u, vl, true);
            }
        } else if constexpr (B == 8) {
            if (c.nkb > 0u) {
                const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
                const size_t k0 = static_cast<size_t>(ld_c16) * 16u;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint32_t r = tn * 128u + static_cast<uint32_t>(ri * 32 + ld_r0);
                    cur_bv[ri] =
                        (r < c.N)
                            ? *reinterpret_cast<const u32x4*>(w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0)
                            : u32x4{0u, 0u, 0u, 0u};
                }
            }
        }

        auto run_pass64 = [&](int sa_row0, int xs_row0, float (&a00)[IM], float (&a01)[IM], float (&a10)[IM],
                              float (&a11)[IM]) {
            mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, IM, JN> ci00, ci01, ci10, ci11;
            mx::joint_matrix_fill(sg, ci00, 0);
            mx::joint_matrix_fill(sg, ci01, 0);
            mx::joint_matrix_fill(sg, ci10, 0);
            mx::joint_matrix_fill(sg, ci11, 0);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, IK, JN, mx::layout::ext_intel_packed> b0, b1;
                mx::joint_matrix_load(
                    sg, b0, sB_i8 + (static_cast<ptrdiff_t>(p) * 8 * kSbLd + static_cast<ptrdiff_t>(wn) * 32) * 4,
                    size_t{kSbLd} * 4u);
                mx::joint_matrix_load(
                    sg, b1,
                    sB_i8 + (static_cast<ptrdiff_t>(p) * 8 * kSbLd + static_cast<ptrdiff_t>(wn) * 32 + 16) * 4,
                    size_t{kSbLd} * 4u);
                mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, IM, IK, mx::layout::row_major> m0, m1;
                mx::joint_matrix_load(
                    sg, m0, sA + static_cast<ptrdiff_t>(sa_row0 + row_base) * kSaLd + static_cast<ptrdiff_t>(p) * IK,
                    kSaLd);
                mx::joint_matrix_load(
                    sg, m1, sA + static_cast<ptrdiff_t>(sa_row0 + row_base + 8) * kSaLd + static_cast<ptrdiff_t>(p) * IK,
                    kSaLd);
                mx::joint_matrix_mad(sg, ci00, m0, b0, ci00);
                mx::joint_matrix_mad(sg, ci01, m0, b1, ci01);
                mx::joint_matrix_mad(sg, ci10, m1, b0, ci10);
                mx::joint_matrix_mad(sg, ci11, m1, b1, ci11);
            }
            const float* as0 = s_xs + xs_row0 + row_base;
            const float* as1 = as0 + IM;
            float s0[IM], s1[IM];
#pragma unroll
            for (int i = 0; i < IM; ++i) {
                s0[i] = as0[i];
                s1[i] = as1[i];
            }
            int idx = 0;
            mx::joint_matrix_apply(sg, ci00, [&](int32_t& v) {
                a00[idx] = sycl::fma(static_cast<float>(v), ws0 * s0[idx], a00[idx]);
                ++idx;
            });
            idx = 0;
            mx::joint_matrix_apply(sg, ci01, [&](int32_t& v) {
                a01[idx] = sycl::fma(static_cast<float>(v), ws1 * s0[idx], a01[idx]);
                ++idx;
            });
            idx = 0;
            mx::joint_matrix_apply(sg, ci10, [&](int32_t& v) {
                a10[idx] = sycl::fma(static_cast<float>(v), ws0 * s1[idx], a10[idx]);
                ++idx;
            });
            idx = 0;
            mx::joint_matrix_apply(sg, ci11, [&](int32_t& v) {
                a11[idx] = sycl::fma(static_cast<float>(v), ws1 * s1[idx], a11[idx]);
                ++idx;
            });
        };

        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            if constexpr (B < 8) {
                if (u_live && kb + 1u < c.nkb) {
                    nxt_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_u, kb + 1u, vl, true);
                }
            } else if constexpr (B == 8) {
                if (kb + 1u < c.nkb) {
                    const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
                    const size_t k_nxt = static_cast<size_t>(kb + 1u) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
#pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const uint32_t r = tn * 128u + static_cast<uint32_t>(ri * 32 + ld_r0);
                        nxt_bv[ri] =
                            (r < c.N) ? *reinterpret_cast<const u32x4*>(
                                            w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k_nxt)
                                      : u32x4{0u, 0u, 0u, 0u};
                    }
                }
            }

            if (lid < BM && (!g256 || (kb & 1u) == 0u)) {
                const int32_t tok = s_tok[lid];
                s_xs[lid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
            }
            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
            const u32x4 av0 =
                (tok0 >= 0) ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + k0)
                            : u32x4{0u, 0u, 0u, 0u};
            const u32x4 av1 =
                (tok1 >= 0) ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + k0)
                            : u32x4{0u, 0u, 0u, 0u};
            [[maybe_unused]] u32x4 av2{0u, 0u, 0u, 0u};
            [[maybe_unused]] u32x4 av3{0u, 0u, 0u, 0u};
            if constexpr (BM >= 128) {
                if (hi1_live) {
                    av2 = (tok2 >= 0)
                              ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok2) * static_cast<size_t>(c.K) + k0)
                              : u32x4{0u, 0u, 0u, 0u};
                    av3 = (tok3 >= 0)
                              ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok3) * static_cast<size_t>(c.K) + k0)
                              : u32x4{0u, 0u, 0u, 0u};
                }
            }

            if constexpr (B < 8) {
                if (u_live) {
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(cur_r, cw);
                    build_trellis_mids<B>(cw, mw);
                    dispatch_mad24(a24, [&](auto m24_tag) {
                        constexpr bool kM24 = decltype(m24_tag)::value;
                        uint32_t* sb_row = sB_u32 + static_cast<size_t>(vl) * kSbLd + static_cast<size_t>(u * 16);
#pragma unroll
                        for (int g4 = 0; g4 < 4; ++g4) {
                            u32x4 pv{};
#pragma unroll
                            for (int qi = 0; qi < 4; ++qi) {
                                const int q = 15 - (g4 * 4 + qi);
                                uint32_t v[4];
#pragma unroll
                                for (int e = 0; e < 4; ++e) {
                                    const uint32_t h = mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                                    v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                                }
                                pv[qi] = pack4_i8(v[0], v[1], v[2], v[3]);
                            }
                            *reinterpret_cast<u32x4*>(sb_row + static_cast<size_t>(g4 * 4)) = pv;
                        }
                    });
                } else {
                    uint32_t* sb_row = sB_u32 + static_cast<size_t>(vl) * kSbLd + static_cast<size_t>(u * 16);
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        *reinterpret_cast<u32x4*>(sb_row + static_cast<size_t>(g4 * 4)) = u32x4{0u, 0u, 0u, 0u};
                    }
                }
                cur_r = nxt_r;
            } else if constexpr (is_madg_b(B)) {
                uint32_t* sb_row = sB_u32 + static_cast<size_t>(vl) * kSbLd + static_cast<size_t>(u * 16);
                if (u_live) {
                    uint32_t wt[16];
                    decode_madg_unit_i8<madg_g_of(B), madg_k_of(B)>(c, rt_u, kb, vl, wt);
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        *reinterpret_cast<u32x4*>(sb_row + static_cast<size_t>(g4 * 4)) =
                            u32x4{wt[g4 * 4 + 0], wt[g4 * 4 + 1], wt[g4 * 4 + 2], wt[g4 * 4 + 3]};
                    }
                } else {
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        *reinterpret_cast<u32x4*>(sb_row + static_cast<size_t>(g4 * 4)) = u32x4{0u, 0u, 0u, 0u};
                    }
                }
            } else {
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int rr = ri * 32;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sB_u32[static_cast<size_t>(ld_c16 * 4 + j) * kSbLd + static_cast<size_t>(rr + ld_r0)] =
                            cur_bv[ri][j];
                    }
                    cur_bv[ri] = nxt_bv[ri];
                }
            }
            // Write sA after TrellisMad decode so global a.xq fetch latency overlaps decode ALU.
            *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(ld_r0 * kSaLd + ld_c16 * 16)) = av0;
            *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(ld_r1 * kSaLd + ld_c16 * 16)) = av1;
            if constexpr (BM >= 128) {
                if (hi1_live) {
                    *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>((ld_r0 + 64) * kSaLd + ld_c16 * 16)) = av2;
                    *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>((ld_r0 + 96) * kSaLd + ld_c16 * 16)) = av3;
                }
            }
            sycl::group_barrier(grp);

            if (n0_live && (!g256 || (kb & 1u) == 0u)) {
                ws0 = (r0 < c.N)
                          ? (g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r0) * nkb256 + (kb >> 1)])
                                  : eval_fold_scale_dyn(c, r0, kb))
                          : 0.0f;
                ws1 = (r1 < c.N)
                          ? (g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r1) * nkb256 + (kb >> 1)])
                                  : eval_fold_scale_dyn(c, r1, kb))
                          : 0.0f;
            }
            if (m0_live && n0_live) {
                run_pass64(0, 0, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            }
            if constexpr (BM >= 128) {
                if (m1_live && n0_live) {
                    run_pass64(64, 64, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                }
            }
            sycl::group_barrier(grp);
        }

        if (m0_live && n0_live) {
            const float rsc0 =
                (r0 < c.N)
                    ? (g256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r0]) : eval_row_scale_dyn(c, r0))
                    : 0.0f;
            const float rsc1 =
                (r1 < c.N)
                    ? (g256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r1]) : eval_row_scale_dyn(c, r1))
                    : 0.0f;
            auto store_pass64 = [&](int pass_row0, const float (&a00)[IM], const float (&a01)[IM],
                                    const float (&a10)[IM], const float (&a11)[IM]) {
#pragma unroll
                for (int i = 0; i < IM; ++i) {
                    const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + i);
                    if (rr0 < re.nrows) {
                        const bool valid = (s_tok[rr0] >= 0);
                        if (r0 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, r0, valid ? (a00[i] * rsc0) : 0.0f);
                        if (r1 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, r1, valid ? (a01[i] * rsc1) : 0.0f);
                    }
                    const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + IM + i);
                    if (rr1 < re.nrows) {
                        const bool valid = (s_tok[rr1] >= 0);
                        if (r0 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, r0, valid ? (a10[i] * rsc0) : 0.0f);
                        if (r1 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, r1, valid ? (a11[i] * rsc1) : 0.0f);
                    }
                }
            };
            store_pass64(0, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (m1_live) store_pass64(64, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
            }
        }
#else
        (void) it;
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>,
                                  syclex::sub_group_size<STRATA_SUB_GROUP(JN)>};
    }
};

// ---- 4a-esimd. Intel Xe2 ESIMD XMX dpas8 Tile-Packed SLM Grouped MoE Kernel (BM=64/128, BN=128, BK=128) ----
// 1 WG = 16 ESIMD HW threads (4 M-threads x 4 N-threads), 256 GRF, 24 / 32 KiB SLM (B=2..7) or 8 / 16 KiB SLM (B=8).
// sA ([BM/8][4][256 B]) and sB ([8][4][512 B]) use contiguous DPAS tile-packed SLM layouts for single-instruction
// slm_block_load (256 B for A, 512 B for B). TrellisMad (B=2..7) decodes 16 virtual lanes per thread with 4-way ILP
// dp4a and scatters directly into sB via lsc_slm_scatter; SignedI8 (B=8) bypasses sB using hardware-transposed
// lsc_load_2d and shares B loads across both 64-row passes at BM=128 (0 B GRF spill across all B=2..8, BM=64/128).
#if IQR_MOE_ESIMD_BODY
namespace moe_esimd {
using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace exp = sycl::ext::intel::experimental::esimd;

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 16> dpas1(const simd<int, 16>& acc, const simd<int, 128>& b,
                                                                const simd<int, 8>& a) {
    return xmx::dpas<8, 1, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 32> dpas2(const simd<int, 32>& acc, const simd<int, 128>& b,
                                                                const simd<int, 16>& a) {
    return xmx::dpas<8, 2, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 128> dpas8(const simd<int, 128>& acc, const simd<int, 128>& b,
                                                const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 16> bf16_from_f32_16(simd<float, 16> f) {
    simd<uint32_t, 16> i = f.template bit_cast_view<uint32_t>();
    const simd_mask<16> is_nan = (i & 0x7FFFFFFFu) > 0x7F800000u;
    simd<uint32_t, 16> r = (i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u;
    r.merge((i >> 16u) | 64u, is_nan);
    return simd<uint16_t, 16>(r);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline uint16_t bf16_from_f32_s(float f) {
    const uint32_t i = sycl::bit_cast<uint32_t>(f);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((i >> 16u) | 64u);
    return static_cast<uint16_t>((i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float f32_from_bf16_s(uint16_t h) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(h) << 16u);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float f32_from_e4m3_s(uint8_t u) {
    const uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24u;
    const uint32_t exp_v = (u >> 3u) & 0x0Fu;
    const uint32_t man = u & 0x07u;
    uint32_t out = 0u;
    if (exp_v == 0u) {
        if (man == 0u) {
            out = sign;
        } else {
            uint32_t m = man;
            int e = -6;
            while ((m & 0x08u) == 0u) {
                m <<= 1u;
                --e;
            }
            out = sign | (static_cast<uint32_t>(e + 127) << 23u) | ((m & 0x07u) << 20u);
        }
    } else if (exp_v == 15u && man == 7u) {
        out = sign | 0x7FC00000u;
    } else {
        out = sign | ((exp_v - 7u + 127u) << 23u) | (man << 20u);
    }
    return sycl::bit_cast<float>(out);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline bool resolve_expert_esimd(const MoeWeightsDev& w, int32_t e, DevCtx& c) {
    if (e < 0 || static_cast<uint32_t>(e) >= w.n_expert) return false;
    c = DevCtx{};
    c.N = w.N;
    c.K = w.K;
    c.nkb = w.nkb;
    c.run_tiles = w.run_tiles;
    c.mad_a24 = w.mad_a24;
    c.mad_b = w.mad_b;
    for (int j = 0; j < 4; ++j) {
        c.mad_a_g[j] = w.mad_a_g[j];
        c.mad_b_g[j] = w.mad_b_g[j];
    }
    c.g = w.g;
    c.bits = w.bits;
    c.state_bits = w.state_bits;
    c.scale_kind = w.scale_kind;
    c.kind = w.kind;

    if (w.blob_base != nullptr) {
        const uint8_t* blob = nullptr;
        int32_t w8_slot = -1;
        if (w.res_slot == nullptr) {
            blob = w.blob_base + static_cast<size_t>(e) * w.blob_stride;
            w8_slot = e;
        } else {
            const int32_t sl = w.res_slot[e];
            if (sl >= 0) {
                const size_t off = w.slot_offsets != nullptr ? static_cast<size_t>(w.slot_offsets[sl])
                                                             : static_cast<size_t>(sl) * w.blob_stride;
                blob = w.blob_base + off;
                w8_slot = sl;
            } else if (w.fallback_blobs != nullptr && w.fallback_blobs[e] != 0u) {
                blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.fallback_blobs[e]));
            } else {
                return false;
            }
        }
        const uint8_t* base = blob + w.mat_off;
        c.w_u32 = (w.w8_base != nullptr && w8_slot >= 0)
                      ? reinterpret_cast<const uint32_t*>(w.w8_base + static_cast<size_t>(w8_slot) * w.w8_stride)
                      : reinterpret_cast<const uint32_t*>(base + w.codes_off);
        c.scale = base + w.scale_off;
        c.scale2 = w.has_scale2 ? (base + w.scale2_off) : nullptr;
        if (w.has_aux) {
            if (w.kind == static_cast<uint32_t>(Kind::Zero)) c.zeros = base + w.aux_off;
            else c.lut = reinterpret_cast<const int8_t*>(base + w.aux_off);
        }
        return true;
    }
    if (!w.codes_ptrs || !w.scale_ptrs) return false;
    const uint64_t cp = w.codes_ptrs[e];
    const uint64_t sp = w.scale_ptrs[e];
    if (cp == 0u || sp == 0u) return false;
    c.w_u32 = (w.w8_base != nullptr)
                  ? reinterpret_cast<const uint32_t*>(w.w8_base + static_cast<size_t>(e) * w.w8_stride)
                  : reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cp));
    c.scale = reinterpret_cast<const void*>(static_cast<uintptr_t>(sp));
    if (w.scale2_ptrs != nullptr && w.scale2_ptrs[e] != 0u) {
        c.scale2 = reinterpret_cast<const void*>(static_cast<uintptr_t>(w.scale2_ptrs[e]));
    }
    if (w.aux_ptrs != nullptr && w.aux_ptrs[e] != 0u) {
        if (w.kind == static_cast<uint32_t>(Kind::Zero)) {
            c.zeros = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(w.aux_ptrs[e]));
        } else {
            c.lut = reinterpret_cast<const int8_t*>(static_cast<uintptr_t>(w.aux_ptrs[e]));
        }
    }
    return true;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline float eval_fold_scale_s(const DevCtx& c, uint32_t r, uint32_t kb) {
    switch (static_cast<ScaleKind>(c.scale_kind)) {
        case ScaleKind::RowF32:
            return c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
        case ScaleKind::Bf16Group128: {
            const size_t idx =
                (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                    ? (static_cast<size_t>(r) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb))
                    : ((static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                       static_cast<size_t>(r & 15u));
            return f32_from_bf16_s(static_cast<const uint16_t*>(c.scale)[idx]);
        }
        case ScaleKind::E4m3Group128TensorF32:
        case ScaleKind::E4m3Group128RowF32: {
            const size_t idx =
                (static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                static_cast<size_t>(r & 15u);
            const uint8_t e = static_cast<const uint8_t*>(c.scale)[idx];
            const float s2 = static_cast<const float*>(
                c.scale2)[c.scale_kind == static_cast<uint32_t>(ScaleKind::E4m3Group128RowF32) ? r : 0u];
            return f32_from_bf16_s(bf16_from_f32_s(s2 * f32_from_e4m3_s(e)));
        }
        default: {
            const uint32_t nkb256 = c.nkb >> 1;
            const uint8_t s1 =
                static_cast<const uint8_t*>(c.scale)[static_cast<size_t>(r) * static_cast<size_t>(nkb256) + (kb >> 1)];
            const float s2 = f32_from_bf16_s(static_cast<const uint16_t*>(c.scale2)[r]);
            return static_cast<float>(s1) * s2;
        }
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 16> eval_fold_scale_vec16(const DevCtx& c, uint32_t col0, uint32_t kb,
                                                                 bool g256) {
    if (col0 >= c.N) return simd<float, 16>(0.0f);
    if (g256) {
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);
        const uint32_t g = kb >> 1;
        const simd<uint32_t, 16> lane(0u, 1u);
        const simd<uint32_t, 16> rows = simd<uint32_t, 16>(col0) + lane;
        const simd_mask<16> ok = rows < c.N;
        const simd<uint32_t, 16> off = rows * nkb256 + g;
        const simd<uint8_t, 16> sv = gather<uint8_t, 16>(s1_u8, off, ok, simd<uint8_t, 16>(0u));
        return simd<float, 16>(sv);
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) {
        if (c.kind != static_cast<uint32_t>(Kind::SignedI8) && col0 + 16u <= c.N) {
            const size_t base =
                (static_cast<size_t>(col0 >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u;
            const simd<uint32_t, 8> p = block_load<uint32_t, 8>(
                reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(c.scale) + base),
                properties{alignment<16>});
            simd<uint32_t, 16> u;
            u.template select<8, 2>(0) = p << 16u;
            u.template select<8, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
            const simd<uint32_t, 16> lane(0u, 1u);
            const simd<uint32_t, 16> rows = simd<uint32_t, 16>(col0) + lane;
            const simd_mask<16> ok = rows < c.N;
            const simd<uint32_t, 16> off = (rows * c.nkb + kb) * 2u;
            const simd<uint16_t, 16> h =
                gather<uint16_t, 16>(static_cast<const uint16_t*>(c.scale), off, ok, simd<uint16_t, 16>(0u));
            simd<uint32_t, 16> u = simd<uint32_t, 16>(h) << 16u;
            return u.template bit_cast_view<float>();
        }
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const float cf = c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
        simd<float, 16> out = cf;
        if (col0 + 16u > c.N) {
            const simd<uint32_t, 16> lane(0u, 1u);
            out.merge(simd<float, 16>(0.0f), (simd<uint32_t, 16>(col0) + lane) >= c.N);
        }
        return out;
    }
    simd<float, 16> out = 0.0f;
#pragma nounroll
    for (int l = 0; l < 16; ++l) {
        const uint32_t r = col0 + static_cast<uint32_t>(l);
        if (r < c.N) out[l] = eval_fold_scale_s(c, r, kb);
    }
    return out;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 16> eval_row_scale_vec16(const DevCtx& c, uint32_t col0, bool g256) {
    if (col0 >= c.N) return simd<float, 16>(0.0f);
    if (g256) {
        const auto* s2 = static_cast<const uint16_t*>(c.scale2);
        if (col0 + 16u <= c.N) {
            const simd<uint16_t, 16> h = block_load<uint16_t, 16>(s2 + col0);
            simd<uint32_t, 16> u = simd<uint32_t, 16>(h) << 16u;
            return u.template bit_cast_view<float>();
        }
        simd<float, 16> out = 0.0f;
#pragma nounroll
        for (int l = 0; l < 16; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = f32_from_bf16_s(s2[r]);
        }
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const auto* s = static_cast<const float*>(c.scale);
        if (col0 + 16u <= c.N) return block_load<float, 16>(s + col0);
        simd<float, 16> out = 0.0f;
#pragma nounroll
        for (int l = 0; l < 16; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = s[r];
        }
        return out;
    }
    return simd<float, 16>(1.0f);
}

template<int B>
struct RawUnitVec16 {
    static constexpr int ND = 2 * B;
    static constexpr int CB = 16 * B;
    static constexpr int NW = (15 * B + 16 + 31) / 32;
    simd<uint32_t, 16> d[ND];
    simd<uint32_t, 16> p[4];
};

// Raw block_load buffers kept untouched until the next K iteration so prefetch loads issue with zero stall.
// Neighbor-tile trellis carry words p[0..3] are shared across the 8 contiguous N-tiles in a work-group via a
// 4 KiB SLM ring (SLM P-share), eliminating 87.5% of redundant previous-tile weight loads and ~12 GRFs of p4/p2.
template<int B>
struct RawUnitNoP {
    static constexpr int kN4 = B / 2;
    static constexpr int kOdd = B & 1;
    simd<uint32_t, 64> g4[kN4];
    simd<uint32_t, 32> g2[1];
};

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_unit_nop(const uint32_t* w_u32, uint32_t nkb, uint32_t rt, uint32_t kb,
                                               uint32_t vl0, RawUnitNoP<B>& out) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kN4 = B / 2;
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        out.g4[g] = block_load<uint32_t, 64>(unit + static_cast<size_t>(g) * 128u + static_cast<size_t>(vl0) * 4u);
    }
    if constexpr ((B & 1) != 0) {
        out.g2[0] = block_load<uint32_t, 32>(unit + static_cast<size_t>(kN4) * 128u + static_cast<size_t>(vl0) * 2u);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void extract_p_from_nop(RawUnitNoP<B>& raw, simd<uint32_t, 16> (&p)[4]) {
    if constexpr (B == 2) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(1);
        p[2] = raw.g4[0].template select<16, 4>(2);
        p[3] = raw.g4[0].template select<16, 4>(3);
    } else if constexpr (B == 3) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(1);
        p[2] = raw.g4[0].template select<16, 4>(3);
        p[3] = raw.g2[0].template select<16, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(2);
        p[2] = raw.g4[1].template select<16, 4>(0);
        p[3] = raw.g4[1].template select<16, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(2);
        p[2] = raw.g4[1].template select<16, 4>(1);
        p[3] = raw.g4[1].template select<16, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(3);
        p[2] = raw.g4[1].template select<16, 4>(2);
        p[3] = raw.g4[2].template select<16, 4>(1);
    } else {
        p[0] = raw.g4[0].template select<16, 4>(0);
        p[1] = raw.g4[0].template select<16, 4>(3);
        p[2] = raw.g4[1].template select<16, 4>(3);
        p[3] = raw.g4[2].template select<16, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_p_only(const uint32_t* w_u32, uint32_t nkb, uint32_t rp, uint32_t kb,
                                             uint32_t vl0, simd<uint32_t, 16> (&p)[4]) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kP4 = (B <= 3) ? 1 : ((B <= 5) ? 2 : 3);
    const uint32_t* up =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
    simd<uint32_t, 64> p4[kP4];
#pragma unroll
    for (int i = 0; i < kP4; ++i) {
        p4[i] = block_load<uint32_t, 64>(up + static_cast<size_t>(i) * 128u + static_cast<size_t>(vl0) * 4u);
    }
    if constexpr (B == 2) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(1);
        p[2] = p4[0].template select<16, 4>(2);
        p[3] = p4[0].template select<16, 4>(3);
    } else if constexpr (B == 3) {
        simd<uint32_t, 32> p2 = block_load<uint32_t, 32>(up + 128u + static_cast<size_t>(vl0) * 2u);
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(1);
        p[2] = p4[0].template select<16, 4>(3);
        p[3] = p2.template select<16, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(2);
        p[2] = p4[1].template select<16, 4>(0);
        p[3] = p4[1].template select<16, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(2);
        p[2] = p4[1].template select<16, 4>(1);
        p[3] = p4[1].template select<16, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(3);
        p[2] = p4[1].template select<16, 4>(2);
        p[3] = p4[2].template select<16, 4>(1);
    } else {
        p[0] = p4[0].template select<16, 4>(0);
        p[1] = p4[0].template select<16, 4>(3);
        p[2] = p4[1].template select<16, 4>(3);
        p[3] = p4[2].template select<16, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void publish_p_to_slm(RawUnitNoP<B>& raw, uint32_t sp_my) {
    simd<uint32_t, 16> np[4];
    extract_p_from_nop<B>(raw, np);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        slm_block_store<uint32_t, 16>(sp_my + static_cast<uint32_t>(e) * 64u, np[e]);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline RawUnitVec16<B> unpack_unit_nop(RawUnitNoP<B>& raw, bool p_from_slm, bool p_ext,
                                                           uint32_t sp_src, const simd<uint32_t, 16> (&ext_p)[4]) {
    RawUnitVec16<B> r{};
    constexpr int kN4 = B / 2;
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        r.d[4 * g + 0] = raw.g4[g].template select<16, 4>(0);
        r.d[4 * g + 1] = raw.g4[g].template select<16, 4>(1);
        r.d[4 * g + 2] = raw.g4[g].template select<16, 4>(2);
        r.d[4 * g + 3] = raw.g4[g].template select<16, 4>(3);
    }
    if constexpr ((B & 1) != 0) {
        r.d[4 * kN4 + 0] = raw.g2[0].template select<16, 2>(0);
        r.d[4 * kN4 + 1] = raw.g2[0].template select<16, 2>(1);
    }
    if (p_from_slm) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            r.p[e] = slm_block_load<uint32_t, 16>(sp_src + static_cast<uint32_t>(e) * 64u);
        }
    } else if (p_ext) {
#pragma unroll
        for (int e = 0; e < 4; ++e) r.p[e] = ext_p[e];
    } else {
        r.p[0] = r.d[0];
        r.p[1] = r.d[(16 * B) >> 5];
        r.p[2] = r.d[(32 * B) >> 5];
        r.p[3] = r.d[(48 * B) >> 5];
    }
    return r;
}

template<int ND, int BitOff, int Width>
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> extract_bits_vec16(const simd<uint32_t, 16> (&d)[ND]) {
    constexpr int q = BitOff >> 5;
    constexpr int s = BitOff & 31;
    constexpr uint32_t mask = (Width == 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(Width)) - 1u);
    if constexpr (s + Width <= 32) {
        if constexpr (s == 0) return d[q] & mask;
        else return (d[q] >> static_cast<uint32_t>(s)) & mask;
    } else {
        const simd<uint32_t, 16> lo = d[q] >> static_cast<uint32_t>(s);
        if constexpr (q + 1 < ND) {
            return (lo | (d[q + 1] << static_cast<uint32_t>(32 - s))) & mask;
        } else {
            return lo & mask;
        }
    }
}

template<int... Is, class Fn>
SYCL_ESIMD_FUNCTION inline void unroll_seq(std::integer_sequence<int, Is...>, Fn&& fn) {
    (fn(std::integral_constant<int, Is>{}), ...);
}

template<int N, class Fn>
SYCL_ESIMD_FUNCTION inline void unroll_n(Fn&& fn) {
    unroll_seq(std::make_integer_sequence<int, N>{}, fn);
}

template<int B, int E, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_col_e(const RawUnitVec16<B>& r, uint32_t st_mask, uint32_t a24,
                                                     uint32_t mb, simd<uint32_t, 128>& w_lo,
                                                     simd<uint32_t, 128>& w_hi) {
    constexpr int CB = 16 * B;
    constexpr int ND = 2 * B;
    constexpr int NW = RawUnitVec16<B>::NW;
    constexpr int pbit = (E * CB) & 31;
    constexpr int oe = E * CB + CB;

    simd<uint32_t, 16> cw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        constexpr int a = E * CB + 32 * i;
        constexpr int q = a >> 5;
        constexpr int s = a & 31;
        if constexpr (a + 32 <= oe) {
            if constexpr (s == 0) cw[i] = r.d[q];
            else cw[i] = (r.d[q] >> static_cast<uint32_t>(s)) | (r.d[q + 1] << static_cast<uint32_t>(32 - s));
        } else if constexpr (a >= oe) {
            constexpr int sh = pbit + (a - oe);
            if constexpr (sh < 32) {
                if constexpr (sh == 0) cw[i] = r.p[E];
                else cw[i] = r.p[E] >> static_cast<uint32_t>(sh);
            } else {
                cw[i] = 0u;
            }
        } else {
            constexpr int n0 = oe - a;
            const simd<uint32_t, 16> lo = extract_bits_vec16<ND, a, n0>(r.d);
            const simd<uint32_t, 16> hi = (pbit == 0) ? r.p[E] : (r.p[E] >> static_cast<uint32_t>(pbit));
            cw[i] = lo | (hi << static_cast<uint32_t>(n0));
        }
    });
    simd<uint32_t, 16> mw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        if constexpr (i + 1 < NW) mw[i] = (cw[i] >> 16u) | (cw[i + 1] << 16u);
        else mw[i] = 0u;
    });

    // Process 4 rows at a time (4-way ILP) to hide Xe2 integer ALU / dp4a latency.
    unroll_n<4>([&](auto qb_tag) SYCL_ESIMD_FUNCTION {
        constexpr int q0 = decltype(qb_tag)::value * 4;
        simd<uint32_t, 16> st[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            constexpr int o = q * B;
            constexpr int wi = o >> 5;
            constexpr int ws = o & 31;
            simd<uint32_t, 16> raw_st;
            if constexpr (ws + 16 <= 32) {
                raw_st = (ws == 0 ? cw[wi] : (cw[wi] >> static_cast<uint32_t>(ws)));
            } else {
                raw_st = (ws == 16 ? mw[wi] : (mw[wi] >> static_cast<uint32_t>(ws - 16)));
            }
            if constexpr (SB16) st[j] = raw_st & 0xFFFFu;
            else st[j] = raw_st & st_mask;
        });
        simd<uint32_t, 16> h[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            h[j] = (st[j] * a24 + mb) & 0x3F3F3F3Fu;
        });
        const simd<int32_t, 16> c_m126(-126);
        const simd<int32_t, 16> c_ones(0x01010101);
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            const simd<int32_t, 16> hi32 = h[j].template bit_cast_view<int32_t>();
            const simd<int32_t, 16> v = dp4a<int32_t>(c_m126, hi32, c_ones);
            constexpr int n_loc = 15 - q;
            if constexpr (n_loc < 8) {
                w_lo.template bit_cast_view<int8_t>().template select<16, 4>(n_loc * 64 + E) = simd<int8_t, 16>(v);
            } else {
                w_hi.template bit_cast_view<int8_t>().template select<16, 4>((n_loc - 8) * 64 + E) = simd<int8_t, 16>(v);
            }
        });
    });
}

template<int B, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_vec_to_sb(const RawUnitVec16<B>& r, uint32_t st_mask, uint32_t a24,
                                                         uint32_t mb, uint32_t sb_p0_off) {
    simd<uint32_t, 128> w_lo;
    simd<uint32_t, 128> w_hi;
    decode_trellis_col_e<B, 0, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e<B, 1, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e<B, 2, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e<B, 3, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    const simd<uint32_t, 16> lane(0u, 1u);
    const simd<uint32_t, 16> off0 = simd<uint32_t, 16>(sb_p0_off) + lane * 64u;
    exp::lsc_slm_scatter<uint32_t, 8>(off0, w_lo);
    exp::lsc_slm_scatter<uint32_t, 8>(off0 + 32u, w_hi);
}

template<int G, int KBITS>
struct MadgRawVec16 {
    static constexpr int kS = 16 / G;
    static constexpr int kSpan = (12 + KBITS - 1) / KBITS;
    static constexpr int kPrev = kSpan - 1;
    simd<uint32_t, 16> prev[kPrev];
    simd<uint32_t, 16> cur[kS];
};

template<int KBITS>
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 16> fetch_madg_step16(const uint32_t* p) {
    if constexpr (KBITS == 3) {
        const simd<uint32_t, 4> b0 = block_load<uint32_t, 4>(p);
        const simd<uint32_t, 2> b1 = block_load<uint32_t, 2>(p + 4);
        const uint32_t u0 = b0[0], u1 = b0[1], u2 = b0[2], u3 = b0[3], u4 = b1[0], u5 = b1[1];
        const simd<uint32_t, 16> lo({u0, u0, u0, u1, u1, u1, u2, u2, u3, u3, u3, u4, u4, u4, u5, u5});
        const simd<uint32_t, 16> hi({0u, 0u, u1, 0u, 0u, u2, 0u, 0u, 0u, 0u, u4, 0u, 0u, u5, 0u, 0u});
        const simd<uint32_t, 16> sb({0u, 12u, 24u, 4u, 16u, 28u, 8u, 20u, 0u, 12u, 24u, 4u, 16u, 28u, 8u, 20u});
        const simd<uint32_t, 16> rsb({0u, 0u, 8u, 0u, 0u, 4u, 0u, 0u, 0u, 0u, 8u, 0u, 0u, 4u, 0u, 0u});
        return (lo >> sb) | (hi << rsb);
    } else if constexpr (KBITS == 5) {
        const simd<uint32_t, 8> b0 = block_load<uint32_t, 8>(p);
        const simd<uint32_t, 2> b1 = block_load<uint32_t, 2>(p + 8);
        const uint32_t u0 = b0[0], u1 = b0[1], u2 = b0[2], u3 = b0[3], u4 = b0[4], u5 = b0[5], u6 = b0[6], u7 = b0[7],
                       u8 = b1[0], u9 = b1[1];
        const simd<uint32_t, 16> lo({u0, u0, u1, u1, u2, u3, u3, u4, u5, u5, u6, u6, u7, u8, u8, u9});
        const simd<uint32_t, 16> hi({0u, u1, 0u, u2, u3, 0u, u4, 0u, 0u, u6, 0u, u7, u8, 0u, u9, 0u});
        const simd<uint32_t, 16> sb({0u, 20u, 8u, 28u, 16u, 4u, 24u, 12u, 0u, 20u, 8u, 28u, 16u, 4u, 24u, 12u});
        const simd<uint32_t, 16> rsb({0u, 12u, 0u, 4u, 16u, 0u, 8u, 0u, 0u, 12u, 0u, 4u, 16u, 0u, 8u, 0u});
        return (lo >> sb) | (hi << rsb);
    } else {
        const simd<uint32_t, 8> b0 = block_load<uint32_t, 8>(p);
        const simd<uint32_t, 4> b1 = block_load<uint32_t, 4>(p + 8);
        const simd<uint32_t, 2> b2 = block_load<uint32_t, 2>(p + 12);
        const uint32_t u0 = b0[0], u1 = b0[1], u2 = b0[2], u3 = b0[3], u4 = b0[4], u5 = b0[5], u6 = b0[6], u7 = b0[7],
                       u8 = b1[0], u9 = b1[1], u10 = b1[2], u11 = b1[3], u12 = b2[0], u13 = b2[1];
        const simd<uint32_t, 16> lo({u0, u0, u1, u2, u3, u4, u5, u6, u7, u7, u8, u9, u10, u11, u12, u13});
        const simd<uint32_t, 16> hi({0u, u1, u2, u3, u4, u5, u6, 0u, 0u, u8, u9, u10, u11, u12, u13, 0u});
        const simd<uint32_t, 16> sb({0u, 28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u, 28u, 24u, 20u, 16u, 12u, 8u, 4u});
        const simd<uint32_t, 16> rsb({0u, 4u, 8u, 12u, 16u, 20u, 24u, 0u, 0u, 4u, 8u, 12u, 16u, 20u, 24u, 0u});
        return (lo >> sb) | (hi << rsb);
    }
}

template<int G, int KBITS>
SYCL_ESIMD_FUNCTION inline void fetch_madg_vec16(const uint32_t* w_u32, uint32_t nkb, uint32_t rt, uint32_t rp,
                                                 uint32_t kb, int half_u, MadgRawVec16<G, KBITS>& out) {
    constexpr int kS = MadgRawVec16<G, KBITS>::kS;
    constexpr int kPrev = MadgRawVec16<G, KBITS>::kPrev;
    constexpr int kStepU32 = 4 * KBITS;
    constexpr int kTileU32 = kS * kStepU32;
    const size_t half_off = static_cast<size_t>(half_u) * static_cast<size_t>(2 * KBITS);
    const uint32_t* tile_cur =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kTileU32);
    const uint32_t* tile_prev =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kTileU32);
    unroll_n<kPrev>([&](auto p_tag) SYCL_ESIMD_FUNCTION {
        constexpr int p = decltype(p_tag)::value;
        out.prev[p] =
            fetch_madg_step16<KBITS>(tile_prev + static_cast<size_t>(kS - kPrev + p) * kStepU32 + half_off);
    });
    unroll_n<kS>([&](auto s_tag) SYCL_ESIMD_FUNCTION {
        constexpr int s = decltype(s_tag)::value;
        out.cur[s] = fetch_madg_step16<KBITS>(tile_cur + static_cast<size_t>(s) * kStepU32 + half_off);
    });
}

template<int G, int KBITS>
SYCL_ESIMD_FUNCTION inline void decode_madg_vec_to_sb(const MadgRawVec16<G, KBITS>& r, const DevCtx& c,
                                                      uint32_t sb_p0_off) {
    constexpr int kS = MadgRawVec16<G, KBITS>::kS;
    constexpr int kPrev = MadgRawVec16<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    simd<uint32_t, 128> w_lo;
    simd<uint32_t, 128> w_hi;
    simd<uint32_t, 16> st[4];
    unroll_n<4>([&](auto e_tag) SYCL_ESIMD_FUNCTION { st[decltype(e_tag)::value] = 0u; });
    unroll_n<kPrev>([&](auto p_tag) SYCL_ESIMD_FUNCTION {
        constexpr int p = decltype(p_tag)::value;
        const simd<uint32_t, 16>& pk = r.prev[p];
        unroll_n<4>([&](auto e_tag) SYCL_ESIMD_FUNCTION {
            constexpr int e = decltype(e_tag)::value;
            const simd<uint32_t, 16> code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
        });
    });
    const simd<int32_t, 16> c_m126(-126);
    const simd<int32_t, 16> c_ones(0x01010101);
    unroll_n<kS>([&](auto s_tag) SYCL_ESIMD_FUNCTION {
        constexpr int s = decltype(s_tag)::value;
        const simd<uint32_t, 16>& pk = r.cur[s];
        unroll_n<4>([&](auto e_tag) SYCL_ESIMD_FUNCTION {
            constexpr int e = decltype(e_tag)::value;
            const simd<uint32_t, 16> code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
        });
        unroll_n<G>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int n_loc = s * G + j;
            const uint32_t aj = c.mad_a_g[j];
            const uint32_t bj = c.mad_b_g[j];
            unroll_n<4>([&](auto e_tag) SYCL_ESIMD_FUNCTION {
                constexpr int e = decltype(e_tag)::value;
                simd<uint32_t, 16> h = (st[e] * aj + bj) & 0x3F3F3F3Fu;
                const simd<int32_t, 16> hi32 = h.template bit_cast_view<int32_t>();
                const simd<int32_t, 16> v = dp4a<int32_t>(c_m126, hi32, c_ones);
                if constexpr (n_loc < 8) {
                    w_lo.template bit_cast_view<int8_t>().template select<16, 4>(n_loc * 64 + e) = simd<int8_t, 16>(v);
                } else {
                    w_hi.template bit_cast_view<int8_t>().template select<16, 4>((n_loc - 8) * 64 + e) =
                        simd<int8_t, 16>(v);
                }
            });
        });
    });
    const simd<uint32_t, 16> lane(0u, 1u);
    const simd<uint32_t, 16> off0 = simd<uint32_t, 16>(sb_p0_off) + lane * 64u;
    exp::lsc_slm_scatter<uint32_t, 8>(off0, w_lo);
    exp::lsc_slm_scatter<uint32_t, 8>(off0 + 32u, w_hi);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row16(float* y_f32, uint16_t* y_bf16, int64_t ldy, uint32_t row, uint32_t col0,
                                            uint32_t N, bool aligned_y, const simd<float, 16>& v) {
    if (col0 >= N) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
    if (y_bf16 != nullptr) {
        simd<uint16_t, 16> h = bf16_from_f32_16(v);
        if (aligned_y && col0 + 16u <= N) {
            block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                     h.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            const uint32_t lim = (col0 + 16u <= N) ? 16u : (N - col0);
#pragma nounroll
            for (uint32_t l = 0u; l < lim; ++l) y_bf16[off + l] = h[static_cast<int>(l)];
        }
    } else {
        if (aligned_y && col0 + 16u <= N) {
            block_store<float, 16>(y_f32 + off, v, properties{alignment<16>});
        } else {
            const uint32_t lim = (col0 + 16u <= N) ? 16u : (N - col0);
#pragma nounroll
            for (uint32_t l = 0u; l < lim; ++l) y_f32[off + l] = v[static_cast<int>(l)];
        }
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row32_pair(float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                                                  uint32_t row, uint32_t col0, uint32_t N,
                                                                  bool aligned_y, const simd<float, 16>& v0,
                                                                  const simd<float, 16>& v1) {
    if (y_bf16 != nullptr && aligned_y && col0 + 32u <= N) {
        simd<uint16_t, 32> h32;
        h32.template select<16, 1>(0) = bf16_from_f32_16(v0);
        h32.template select<16, 1>(16) = bf16_from_f32_16(v1);
        const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
        block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                  h32.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        return;
    }
    store_row16(y_f32, y_bf16, ldy, row, col0, N, aligned_y, v0);
    store_row16(y_f32, y_bf16, ldy, row, col0 + 16u, N, aligned_y, v1);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void fwht128_esimd(simd<float, 128>& v) {
    {
        simd<float, 64> a = v.template select<64, 2>(0);
        simd<float, 64> b = v.template select<64, 2>(1);
        v.template select<64, 2>(0) = a + b;
        v.template select<64, 2>(1) = a - b;
    }
    {
        simd<float, 32> a0 = v.template select<32, 4>(0), b0 = v.template select<32, 4>(2);
        simd<float, 32> a1 = v.template select<32, 4>(1), b1 = v.template select<32, 4>(3);
        v.template select<32, 4>(0) = a0 + b0;
        v.template select<32, 4>(2) = a0 - b0;
        v.template select<32, 4>(1) = a1 + b1;
        v.template select<32, 4>(3) = a1 - b1;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        simd<float, 16> a = v.template select<16, 8>(c);
        simd<float, 16> b = v.template select<16, 8>(c + 4);
        v.template select<16, 8>(c) = a + b;
        v.template select<16, 8>(c + 4) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        simd<float, 8> a = v.template select<8, 1>(g * 16);
        simd<float, 8> b = v.template select<8, 1>(g * 16 + 8);
        v.template select<8, 1>(g * 16) = a + b;
        v.template select<8, 1>(g * 16 + 8) = a - b;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        simd<float, 16> a = v.template select<16, 1>(g * 32);
        simd<float, 16> b = v.template select<16, 1>(g * 32 + 16);
        v.template select<16, 1>(g * 32) = a + b;
        v.template select<16, 1>(g * 32 + 16) = a - b;
    }
    {
        simd<float, 32> a0 = v.template select<32, 1>(0), b0 = v.template select<32, 1>(32);
        simd<float, 32> a1 = v.template select<32, 1>(64), b1 = v.template select<32, 1>(96);
        v.template select<32, 1>(0) = a0 + b0;
        v.template select<32, 1>(32) = a0 - b0;
        v.template select<32, 1>(64) = a1 + b1;
        v.template select<32, 1>(96) = a1 - b1;
    }
    {
        simd<float, 64> a = v.template select<64, 1>(0);
        simd<float, 64> b = v.template select<64, 1>(64);
        v.template select<64, 1>(0) = a + b;
        v.template select<64, 1>(64) = a - b;
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void zero_tail_tile_esimd(const MoeMmaArgs& a, const RunEntry& re,
                                                                      uint32_t tn, int t, uint32_t bn,
                                                                      uint32_t n_threads) {
    const uint32_t col0 = tn * bn;
    const uint32_t cols = (col0 + bn <= a.w.N) ? bn : (a.w.N - col0);
    const bool aligned_y = ((a.ldy & 15) == 0) &&
                           (a.y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(a.y_bf16) & 15u) == 0u)
                                                : ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u));
    const simd<float, 16> zf = 0.0f;
    for (uint32_t rr = static_cast<uint32_t>(t); rr < re.nrows; rr += n_threads) {
        for (uint32_t cc = 0u; cc < cols; cc += 16u) {
            store_row16(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, col0 + cc, a.w.N, aligned_y, zf);
        }
    }
}

// ---- Xe1 (SIMD8 XMX, 128-GRF, 1D LSC only) ESIMD helpers ----

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<int, 64> dpas8_xe1(const simd<int, 64>& acc, const simd<int, 64>& b,
                                                                    const simd<int, 64>& a) {
    return xmx::dpas<8, 8, int, int, int, int, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, b, a);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<uint16_t, 8> bf16_from_f32_8(simd<float, 8> f) {
    simd<uint32_t, 8> i = f.template bit_cast_view<uint32_t>();
    const simd_mask<8> is_nan = (i & 0x7FFFFFFFu) > 0x7F800000u;
    simd<uint32_t, 8> r = (i + ((i >> 16u) & 1u) + 0x7FFFu) >> 16u;
    r.merge((i >> 16u) | 64u, is_nan);
    return simd<uint16_t, 8>(r);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 8> eval_fold_scale_vec8(const DevCtx& c, uint32_t col0,
                                                                                uint32_t kb, bool g256) {
    if (col0 >= c.N) return simd<float, 8>(0.0f);
    if (g256) {
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);
        const uint32_t g = kb >> 1;
        uint8_t raw[8] = {};
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) raw[l] = s1_u8[static_cast<size_t>(r) * static_cast<size_t>(nkb256) + g];
        }
        simd<float, 8> out;
#pragma unroll
        for (int l = 0; l < 8; ++l) out[l] = static_cast<float>(raw[l]);
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) {
        if (c.kind != static_cast<uint32_t>(Kind::SignedI8) && col0 + 8u <= c.N && ((col0 & 7u) == 0u)) {
            const size_t base =
                (static_cast<size_t>(col0 >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                static_cast<size_t>(col0 & 8u);
            const simd<uint32_t, 4> p = block_load<uint32_t, 4>(
                reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(c.scale) + base),
                properties{alignment<16>});
            simd<uint32_t, 8> u;
            u.template select<4, 2>(0) = p << 16u;
            u.template select<4, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        const auto* s16 = static_cast<const uint16_t*>(c.scale);
        uint16_t raw[8] = {};
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) {
                const size_t idx =
                    (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                        ? (static_cast<size_t>(r) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb))
                        : ((static_cast<size_t>(r >> 4) * static_cast<size_t>(c.nkb) + static_cast<size_t>(kb)) * 16u +
                           static_cast<size_t>(r & 15u));
                raw[l] = s16[idx];
            }
        }
        simd<float, 8> out;
#pragma unroll
        for (int l = 0; l < 8; ++l) out[l] = f32_from_bf16_s(raw[l]);
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const float cf = c.scale2 != nullptr ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
        simd<float, 8> out = cf;
        if (col0 + 8u > c.N) {
            const simd<uint32_t, 8> lane(0u, 1u);
            out.merge(simd<float, 8>(0.0f), (simd<uint32_t, 8>(col0) + lane) >= c.N);
        }
        return out;
    }
    simd<float, 8> out = 0.0f;
#pragma nounroll
    for (int l = 0; l < 8; ++l) {
        const uint32_t r = col0 + static_cast<uint32_t>(l);
        if (r < c.N) out[l] = eval_fold_scale_s(c, r, kb);
    }
    return out;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline simd<float, 8> eval_row_scale_vec8(const DevCtx& c, uint32_t col0,
                                                                               bool g256) {
    if (col0 >= c.N) return simd<float, 8>(0.0f);
    if (g256) {
        const auto* s2 = static_cast<const uint16_t*>(c.scale2);
        if (col0 + 8u <= c.N && ((reinterpret_cast<uintptr_t>(s2 + col0) & 15u) == 0u)) {
            const simd<uint32_t, 4> p =
                block_load<uint32_t, 4>(reinterpret_cast<const uint32_t*>(s2 + col0), properties{alignment<16>});
            simd<uint32_t, 8> u;
            u.template select<4, 2>(0) = p << 16u;
            u.template select<4, 2>(1) = p & 0xFFFF0000u;
            return u.template bit_cast_view<float>();
        }
        simd<float, 8> out = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = f32_from_bf16_s(s2[r]);
        }
        return out;
    }
    if (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) {
        const auto* s = static_cast<const float*>(c.scale);
        if (col0 + 8u <= c.N && ((reinterpret_cast<uintptr_t>(s + col0) & 15u) == 0u)) {
            return block_load<float, 8>(s + col0, properties{alignment<16>});
        }
        simd<float, 8> out = 0.0f;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const uint32_t r = col0 + static_cast<uint32_t>(l);
            if (r < c.N) out[l] = s[r];
        }
        return out;
    }
    return simd<float, 8>(1.0f);
}

template<int B>
struct RawUnitVec8 {
    static constexpr int ND = 2 * B;
    static constexpr int CB = 16 * B;
    static constexpr int NW = (15 * B + 16 + 31) / 32;
    simd<uint32_t, 8> d[ND];
    simd<uint32_t, 8> p[4];
};

template<int B>
struct RawUnitNoP8 {
    static constexpr int kN4 = B / 2;
    simd<uint32_t, 32> g4[kN4];
    simd<uint32_t, 16> g2[1];
};

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_unit_nop8(const uint32_t* w_u32, uint32_t nkb, uint32_t rt, uint32_t kb,
                                                uint32_t vl0, RawUnitNoP8<B>& out) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kN4 = B / 2;
    const uint32_t* unit =
        w_u32 + (static_cast<size_t>(rt) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        out.g4[g] = block_load<uint32_t, 32>(unit + static_cast<size_t>(g) * 128u + static_cast<size_t>(vl0) * 4u,
                                             properties{alignment<16>});
    }
    if constexpr ((B & 1) != 0) {
        out.g2[0] = block_load<uint32_t, 16>(unit + static_cast<size_t>(kN4) * 128u + static_cast<size_t>(vl0) * 2u,
                                             properties{alignment<16>});
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void extract_p_from_nop8(RawUnitNoP8<B>& raw, simd<uint32_t, 8> (&p)[4]) {
    if constexpr (B == 2) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(1);
        p[2] = raw.g4[0].template select<8, 4>(2);
        p[3] = raw.g4[0].template select<8, 4>(3);
    } else if constexpr (B == 3) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(1);
        p[2] = raw.g4[0].template select<8, 4>(3);
        p[3] = raw.g2[0].template select<8, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(2);
        p[2] = raw.g4[1].template select<8, 4>(0);
        p[3] = raw.g4[1].template select<8, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(2);
        p[2] = raw.g4[1].template select<8, 4>(1);
        p[3] = raw.g4[1].template select<8, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(3);
        p[2] = raw.g4[1].template select<8, 4>(2);
        p[3] = raw.g4[2].template select<8, 4>(1);
    } else {
        p[0] = raw.g4[0].template select<8, 4>(0);
        p[1] = raw.g4[0].template select<8, 4>(3);
        p[2] = raw.g4[1].template select<8, 4>(3);
        p[3] = raw.g4[2].template select<8, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void fetch_p_only8(const uint32_t* w_u32, uint32_t nkb, uint32_t rp, uint32_t kb,
                                              uint32_t vl0, simd<uint32_t, 8> (&p)[4]) {
    constexpr int kUdw = unit_dwords(B);
    constexpr int kP4 = (B <= 3) ? 1 : ((B <= 5) ? 2 : 3);
    const uint32_t* up =
        w_u32 + (static_cast<size_t>(rp) * static_cast<size_t>(nkb) + static_cast<size_t>(kb)) *
                    static_cast<size_t>(kUdw);
    simd<uint32_t, 32> p4[kP4];
#pragma unroll
    for (int i = 0; i < kP4; ++i) {
        p4[i] = block_load<uint32_t, 32>(up + static_cast<size_t>(i) * 128u + static_cast<size_t>(vl0) * 4u,
                                         properties{alignment<16>});
    }
    if constexpr (B == 2) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(1);
        p[2] = p4[0].template select<8, 4>(2);
        p[3] = p4[0].template select<8, 4>(3);
    } else if constexpr (B == 3) {
        simd<uint32_t, 16> p2 =
            block_load<uint32_t, 16>(up + 128u + static_cast<size_t>(vl0) * 2u, properties{alignment<16>});
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(1);
        p[2] = p4[0].template select<8, 4>(3);
        p[3] = p2.template select<8, 2>(0);
    } else if constexpr (B == 4) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(2);
        p[2] = p4[1].template select<8, 4>(0);
        p[3] = p4[1].template select<8, 4>(2);
    } else if constexpr (B == 5) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(2);
        p[2] = p4[1].template select<8, 4>(1);
        p[3] = p4[1].template select<8, 4>(3);
    } else if constexpr (B == 6) {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(3);
        p[2] = p4[1].template select<8, 4>(2);
        p[3] = p4[2].template select<8, 4>(1);
    } else {
        p[0] = p4[0].template select<8, 4>(0);
        p[1] = p4[0].template select<8, 4>(3);
        p[2] = p4[1].template select<8, 4>(3);
        p[3] = p4[2].template select<8, 4>(2);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline void publish_p_to_slm8(RawUnitNoP8<B>& raw, uint32_t sp_my) {
    simd<uint32_t, 8> np[4];
    extract_p_from_nop8<B>(raw, np);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        slm_block_store<uint32_t, 8>(sp_my + static_cast<uint32_t>(e) * 32u, np[e]);
    }
}

template<int B>
SYCL_ESIMD_FUNCTION inline RawUnitVec8<B> unpack_unit_nop8(RawUnitNoP8<B>& raw, bool p_from_slm, bool p_ext,
                                                           uint32_t sp_src, const simd<uint32_t, 8> (&ext_p)[4]) {
    RawUnitVec8<B> r{};
    constexpr int kN4 = B / 2;
#pragma unroll
    for (int g = 0; g < kN4; ++g) {
        r.d[4 * g + 0] = raw.g4[g].template select<8, 4>(0);
        r.d[4 * g + 1] = raw.g4[g].template select<8, 4>(1);
        r.d[4 * g + 2] = raw.g4[g].template select<8, 4>(2);
        r.d[4 * g + 3] = raw.g4[g].template select<8, 4>(3);
    }
    if constexpr ((B & 1) != 0) {
        r.d[4 * kN4 + 0] = raw.g2[0].template select<8, 2>(0);
        r.d[4 * kN4 + 1] = raw.g2[0].template select<8, 2>(1);
    }
    if (p_from_slm) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            r.p[e] = slm_block_load<uint32_t, 8>(sp_src + static_cast<uint32_t>(e) * 32u);
        }
    } else if (p_ext) {
#pragma unroll
        for (int e = 0; e < 4; ++e) r.p[e] = ext_p[e];
    } else {
        r.p[0] = r.d[0];
        r.p[1] = r.d[(16 * B) >> 5];
        r.p[2] = r.d[(32 * B) >> 5];
        r.p[3] = r.d[(48 * B) >> 5];
    }
    return r;
}

template<int ND, int BitOff, int Width>
SYCL_ESIMD_FUNCTION inline simd<uint32_t, 8> extract_bits_vec8(const simd<uint32_t, 8> (&d)[ND]) {
    constexpr int q = BitOff >> 5;
    constexpr int s = BitOff & 31;
    constexpr uint32_t mask = (Width == 32) ? 0xFFFFFFFFu : ((1u << static_cast<unsigned>(Width)) - 1u);
    if constexpr (s + Width <= 32) {
        if constexpr (s == 0) return d[q] & mask;
        else return (d[q] >> static_cast<uint32_t>(s)) & mask;
    } else {
        const simd<uint32_t, 8> lo = d[q] >> static_cast<uint32_t>(s);
        if constexpr (q + 1 < ND) {
            return (lo | (d[q + 1] << static_cast<uint32_t>(32 - s))) & mask;
        } else {
            return lo & mask;
        }
    }
}

template<int B, int E, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_col_e8(const RawUnitVec8<B>& r, uint32_t st_mask, uint32_t a24,
                                                      uint32_t mb, simd<uint32_t, 64>& w_lo,
                                                      simd<uint32_t, 64>& w_hi) {
    constexpr int CB = 16 * B;
    constexpr int ND = 2 * B;
    constexpr int NW = RawUnitVec8<B>::NW;
    constexpr int pbit = (E * CB) & 31;
    constexpr int oe = E * CB + CB;

    simd<uint32_t, 8> cw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        constexpr int a = E * CB + 32 * i;
        constexpr int q = a >> 5;
        constexpr int s = a & 31;
        if constexpr (a + 32 <= oe) {
            if constexpr (s == 0) cw[i] = r.d[q];
            else cw[i] = (r.d[q] >> static_cast<uint32_t>(s)) | (r.d[q + 1] << static_cast<uint32_t>(32 - s));
        } else if constexpr (a >= oe) {
            constexpr int sh = pbit + (a - oe);
            if constexpr (sh < 32) {
                if constexpr (sh == 0) cw[i] = r.p[E];
                else cw[i] = r.p[E] >> static_cast<uint32_t>(sh);
            } else {
                cw[i] = 0u;
            }
        } else {
            constexpr int n0 = oe - a;
            const simd<uint32_t, 8> lo = extract_bits_vec8<ND, a, n0>(r.d);
            const simd<uint32_t, 8> hi = (pbit == 0) ? r.p[E] : (r.p[E] >> static_cast<uint32_t>(pbit));
            cw[i] = lo | (hi << static_cast<uint32_t>(n0));
        }
    });
    simd<uint32_t, 8> mw[NW];
    unroll_n<NW>([&](auto i_tag) SYCL_ESIMD_FUNCTION {
        constexpr int i = decltype(i_tag)::value;
        if constexpr (i + 1 < NW) mw[i] = (cw[i] >> 16u) | (cw[i + 1] << 16u);
        else mw[i] = 0u;
    });

    unroll_n<4>([&](auto qb_tag) SYCL_ESIMD_FUNCTION {
        constexpr int q0 = decltype(qb_tag)::value * 4;
        simd<uint32_t, 8> st[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            constexpr int o = q * B;
            constexpr int wi = o >> 5;
            constexpr int ws = o & 31;
            simd<uint32_t, 8> raw_st;
            if constexpr (ws + 16 <= 32) {
                raw_st = (ws == 0 ? cw[wi] : (cw[wi] >> static_cast<uint32_t>(ws)));
            } else {
                raw_st = (ws == 16 ? mw[wi] : (mw[wi] >> static_cast<uint32_t>(ws - 16)));
            }
            if constexpr (SB16) st[j] = raw_st & 0xFFFFu;
            else st[j] = raw_st & st_mask;
        });
        simd<uint32_t, 8> h[4];
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            const simd<uint32_t, 8> st16 = simd<uint16_t, 8>(st[j]);
            h[j] = (st16 * a24 + mb) & 0x3F3F3F3Fu;
        });
        const simd<int32_t, 8> c_m126(-126);
        const simd<int32_t, 8> c_ones(0x01010101);
        unroll_n<4>([&](auto j_tag) SYCL_ESIMD_FUNCTION {
            constexpr int j = decltype(j_tag)::value;
            constexpr int q = q0 + j;
            const simd<int32_t, 8> hi32 = h[j].template bit_cast_view<int32_t>();
            const simd<int32_t, 8> v = dp4a<int32_t>(c_m126, hi32, c_ones);
            constexpr int n_loc = 15 - q;
            if constexpr (n_loc < 8) {
                w_lo.template bit_cast_view<int8_t>().template select<8, 4>(n_loc * 32 + E) = simd<int8_t, 8>(v);
            } else {
                w_hi.template bit_cast_view<int8_t>().template select<8, 4>((n_loc - 8) * 32 + E) = simd<int8_t, 8>(v);
            }
        });
    });
}

template<int B, bool SB16 = false>
SYCL_ESIMD_FUNCTION inline void decode_trellis_vec8_to_sb_xe1(const RawUnitVec8<B>& r, uint32_t st_mask, uint32_t a24,
                                                              uint32_t mb, uint32_t sb_lo_off, uint32_t sb_hi_off) {
    simd<uint32_t, 64> w_lo;
    simd<uint32_t, 64> w_hi;
    decode_trellis_col_e8<B, 0, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e8<B, 1, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e8<B, 2, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    decode_trellis_col_e8<B, 3, SB16>(r, st_mask, a24, mb, w_lo, w_hi);
    const simd<uint32_t, 8> lane(0u, 1u);
    const simd<uint32_t, 8> off_lo = simd<uint32_t, 8>(sb_lo_off) + lane * 32u;
    const simd<uint32_t, 8> off_hi = simd<uint32_t, 8>(sb_hi_off) + lane * 32u;
    exp::lsc_slm_scatter<uint32_t, 8>(off_lo, w_lo);
    exp::lsc_slm_scatter<uint32_t, 8>(off_hi, w_hi);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void stage_i8_b_xe1(const uint32_t* w8_u32, uint32_t N, uint32_t K,
                                                                uint32_t r0, uint32_t kb, uint32_t half_k,
                                                                uint32_t sb_p0_off) {
    simd<uint32_t, 64> b0 = 0u;
    simd<uint32_t, 64> b1 = 0u;
    const size_t k_stride_dw = static_cast<size_t>(K >> 2);
    const size_t k_dw0 = static_cast<size_t>(kb) * 32u + static_cast<size_t>(half_k) * 16u;
    if (r0 + 8u <= N) {
        const uint32_t* base = w8_u32 + static_cast<size_t>(r0) * k_stride_dw + k_dw0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            simd<uint32_t, 16> v = block_load<uint32_t, 16>(base + static_cast<size_t>(i) * k_stride_dw,
                                                            properties{alignment<16>});
            b0.template select<8, 1>(i * 8) = v.template select<8, 1>(0);
            b1.template select<8, 1>(i * 8) = v.template select<8, 1>(8);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t rr = r0 + static_cast<uint32_t>(i);
            if (rr < N) {
                simd<uint32_t, 16> v = block_load<uint32_t, 16>(
                    w8_u32 + static_cast<size_t>(rr) * k_stride_dw + k_dw0, properties{alignment<16>});
                b0.template select<8, 1>(i * 8) = v.template select<8, 1>(0);
                b1.template select<8, 1>(i * 8) = v.template select<8, 1>(8);
            }
        }
    }
    const simd<uint32_t, 8> lane(0u, 1u);
    const simd<uint32_t, 8> off0 = simd<uint32_t, 8>(sb_p0_off) + lane * 32u;
    exp::lsc_slm_scatter<uint32_t, 8>(off0, b0);
    exp::lsc_slm_scatter<uint32_t, 8>(off0 + 256u, b1);
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row8_xe1(float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                                                uint32_t row, uint32_t col0, uint32_t N, bool aligned_y,
                                                                const simd<float, 8>& v) {
    if (col0 >= N) return;
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
    if (y_bf16 != nullptr) {
        simd<uint16_t, 8> h = bf16_from_f32_8(v);
        if (aligned_y && col0 + 8u <= N) {
            block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                     h.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        } else {
            const int lim = static_cast<int>((col0 + 8u <= N) ? 8u : (N - col0));
#pragma nounroll
            for (int l = 0; l < lim; ++l) y_bf16[off + static_cast<size_t>(l)] = h[l];
        }
    } else {
        if (aligned_y && col0 + 8u <= N) {
            block_store<float, 8>(y_f32 + off, v, properties{alignment<16>});
        } else {
            const int lim = static_cast<int>((col0 + 8u <= N) ? 8u : (N - col0));
#pragma nounroll
            for (int l = 0; l < lim; ++l) y_f32[off + static_cast<size_t>(l)] = v[l];
        }
    }
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline void store_row16_xe1_pair(float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                                                      uint32_t row, uint32_t col0, uint32_t N,
                                                                      bool aligned_y, const simd<float, 8>& v0,
                                                                      const simd<float, 8>& v1) {
    if (y_bf16 != nullptr && aligned_y && col0 + 16u <= N) {
        simd<uint16_t, 16> h16;
        h16.template select<8, 1>(0) = bf16_from_f32_8(v0);
        h16.template select<8, 1>(8) = bf16_from_f32_8(v1);
        const size_t off = static_cast<size_t>(row) * static_cast<size_t>(ldy) + static_cast<size_t>(col0);
        block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(y_bf16 + off),
                                 h16.template bit_cast_view<uint32_t>(), properties{alignment<16>});
        return;
    }
    store_row8_xe1(y_f32, y_bf16, ldy, row, col0, N, aligned_y, v0);
    store_row8_xe1(y_f32, y_bf16, ldy, row, col0 + 8u, N, aligned_y, v1);
}
template<int BI>
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline bool resolve_direct_multi_at_esimd(const MoeDirectMultiTable& tbl,
                                                                               int32_t e, DevCtx& c) {
    if (static_cast<uint32_t>(BI) >= tbl.n_buckets) return false;
    const MoeDirectBucketDev& bk = tbl.b[BI];
    if (bk.blob_base != nullptr) {
        const uint8_t* blob = nullptr;
        if (bk.res_slot == nullptr) {
            blob = bk.blob_base + static_cast<size_t>(e) * bk.blob_stride;
        } else {
            const int32_t sl = bk.res_slot[e];
            if (sl >= 0) {
                const size_t off = bk.slot_offsets != nullptr ? static_cast<size_t>(bk.slot_offsets[sl])
                                                              : static_cast<size_t>(sl) * bk.blob_stride;
                blob = bk.blob_base + off;
            } else if (bk.fallback_blobs != nullptr && bk.fallback_blobs[e] != 0u) {
                blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(bk.fallback_blobs[e]));
            } else {
                return false;
            }
        }
        const uint8_t* base = blob + bk.mat_off;
        c = DevCtx{};
        c.N = tbl.N;
        c.K = tbl.K;
        c.nkb = tbl.nkb;
        c.run_tiles = bk.run_tiles;
        c.mad_a24 = bk.mad_a24;
        c.mad_b = bk.mad_b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c.mad_a_g[j] = bk.mad_a_g[j];
            c.mad_b_g[j] = bk.mad_b_g[j];
        }
        c.g = bk.g;
        c.bits = bk.bits;
        c.state_bits = bk.state_bits;
        c.scale_kind = bk.scale_kind;
        c.kind = bk.kind;
        c.w_u32 = reinterpret_cast<const uint32_t*>(base + bk.codes_off);
        c.scale = base + bk.scale_off;
        c.scale2 = (bk.has_scale2 != 0u) ? (base + bk.scale2_off) : nullptr;
        return true;
    }
    if (bk.codes_ptrs && bk.scale_ptrs) {
        const uint64_t cp = bk.codes_ptrs[e];
        const uint64_t sp = bk.scale_ptrs[e];
        if (cp == 0u || sp == 0u) return false;
        c = DevCtx{};
        c.N = tbl.N;
        c.K = tbl.K;
        c.nkb = tbl.nkb;
        c.run_tiles = bk.run_tiles;
        c.mad_a24 = bk.mad_a24;
        c.mad_b = bk.mad_b;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c.mad_a_g[j] = bk.mad_a_g[j];
            c.mad_b_g[j] = bk.mad_b_g[j];
        }
        c.g = bk.g;
        c.bits = bk.bits;
        c.state_bits = bk.state_bits;
        c.scale_kind = bk.scale_kind;
        c.kind = bk.kind;
        c.w_u32 = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(cp));
        c.scale = reinterpret_cast<const void*>(static_cast<uintptr_t>(sp));
        c.scale2 = (bk.has_scale2 != 0u && bk.scale2_ptrs != nullptr && bk.scale2_ptrs[e] != 0u)
                       ? reinterpret_cast<const void*>(static_cast<uintptr_t>(bk.scale2_ptrs[e]))
                       : nullptr;
        return true;
    }
    return false;
}

[[maybe_unused]] SYCL_ESIMD_FUNCTION inline bool resolve_direct_multi_esimd(const MoeDirectMultiTable& tbl, int32_t e,
                                                                            DevCtx& c) {
    if (e < 0 || static_cast<uint32_t>(e) >= tbl.n_expert) return false;
    return resolve_direct_multi_at_esimd<0>(tbl, e, c) || resolve_direct_multi_at_esimd<1>(tbl, e, c) ||
           resolve_direct_multi_at_esimd<2>(tbl, e, c) || resolve_direct_multi_at_esimd<3>(tbl, e, c) ||
           resolve_direct_multi_at_esimd<4>(tbl, e, c) || resolve_direct_multi_at_esimd<5>(tbl, e, c);
}
}  // namespace moe_esimd
#endif

// Intel Xe2 ESIMD XMX dpas8 Dedup K_CAP=8 MoE kernel (BM=8, BN=16, BK=128, 128-GRF).
// Packs all 1..8 token slots hitting the same expert into one entry (zero expert weight reloads across T<=8
// speculative verify windows), holds all 8x16 accumulators in 8 GRFs with zero K-loop barriers, and supports
// compact multi-format MoE tiers (FMT_MODE=7: mix-s, 8: mix-xs, 9: mix-xl, 10: mix-m, 11: mix-l).
template<int KW, int FMT_MODE, bool ROW_F32 = true>
struct IqrMoeEsimdDedup8Kernel {
    static_assert(KW == 1 || KW == 4, "IqrMoeEsimdDedup8Kernel supports KW=1 or 4");
    static_assert(FMT_MODE == 7 || FMT_MODE == 8 || FMT_MODE == 9 || FMT_MODE == 10 || FMT_MODE == 11,
                  "IqrMoeEsimdDedup8Kernel supports FMT_MODE=7, 8, 9, 10, or 11");
    static constexpr int kThreads = KW;
    static constexpr uint32_t kSlmT = static_cast<uint32_t>(kThreads) * 1024u;
    static constexpr uint32_t kSlmRed = (kThreads > 1) ? (static_cast<uint32_t>(kThreads) * 512u) : 0u;
    static constexpr uint32_t kLocal = kSlmT + kSlmRed;

    MoeDirectMultiTable tbl;
    const int8_t* xq;
    const float* xs;
    const uint32_t* d_n_entries;
    const MoeDedupEntry* entries;
    float* y_f32;
    uint16_t* y_bf16;
    int64_t ldy;
    uint32_t top_k;
    bool a_sorted;
    bool zero_missing;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MOE_ESIMD_BODY
        (void) ndi;
#else
        using namespace moe_esimd;
        slm_init<kLocal>();

        const uint32_t n_rt = tbl.N / 16u;
        const uint32_t gid = static_cast<uint32_t>(ndi.get_group(0));
        const uint32_t u = gid / n_rt;
        if (u >= *d_n_entries) return;
        const uint32_t rt = gid - u * n_rt;
        const uint32_t col0 = rt * 16u;
        const int tid = static_cast<int>(ndi.get_local_id(0));
        const int kw_id = tid;

        const MoeDedupEntry ent = entries[u];
        const int32_t e = ent.expert_id;
        const uint32_t cnt = (ent.cnt <= 8u) ? ent.cnt : 8u;
        if (cnt == 0u) return;

        uint32_t sl[8];
        uint32_t tok[8];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            sl[m] = (ent.slots_packed >> static_cast<uint32_t>(m * 8)) & 0xFFu;
            tok[m] = a_sorted ? sl[m] : (sl[m] / top_k);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            sl[4 + m] = (ent.slots_packed_hi >> static_cast<uint32_t>(m * 8)) & 0xFFu;
            tok[4 + m] = a_sorted ? sl[4 + m] : (sl[4 + m] / top_k);
        }

        const bool aligned_y =
            ((ldy & 15) == 0) && (y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u)
                                                    : ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u));

        auto zero_out = [&]() SYCL_ESIMD_FUNCTION {
            if (tid == 0) {
                const simd<float, 16> zf = 0.0f;
                for (uint32_t m = 0u; m < cnt; ++m) {
                    store_row16(y_f32, y_bf16, ldy, sl[m], col0, tbl.N, aligned_y, zf);
                }
            }
        };

        if (e < 0 || static_cast<uint32_t>(e) >= tbl.n_expert) {
            zero_out();
            return;
        }
        DevCtx c{};
        if (!resolve_direct_multi_esimd(tbl, e, c)) {
            if (zero_missing) zero_out();
            return;
        }

        const uint32_t slm_t_off = static_cast<uint32_t>(tid) * 1024u;
        simd<float, 128> acc = 0.0f;

        auto apply_b_pair = [&](uint32_t kb, int hu, const simd<int, 128>& b0, const simd<int, 128>& b1,
                                simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(hu) * 64u;
            if (cnt == 1u) {
                simd<int, 16> v = block_load<int, 16>(
                    reinterpret_cast<const int*>(xq + static_cast<size_t>(tok[0]) * c.K + k_off));
                simd<int, 16> c1 = ci.template select<16, 1>(0);
                c1 = dpas1(c1, b0, v.template select<8, 1>(0));
                c1 = dpas1(c1, b1, v.template select<8, 1>(8));
                ci.template select<16, 1>(0) = c1;
            } else if (cnt == 2u) {
                simd<int, 16> v0 = block_load<int, 16>(
                    reinterpret_cast<const int*>(xq + static_cast<size_t>(tok[0]) * c.K + k_off));
                simd<int, 16> v1 = block_load<int, 16>(
                    reinterpret_cast<const int*>(xq + static_cast<size_t>(tok[1]) * c.K + k_off));
                simd<int, 16> a0;
                simd<int, 16> a1;
                a0.template select<8, 1>(0) = v0.template select<8, 1>(0);
                a0.template select<8, 1>(8) = v1.template select<8, 1>(0);
                a1.template select<8, 1>(0) = v0.template select<8, 1>(8);
                a1.template select<8, 1>(8) = v1.template select<8, 1>(8);
                simd<int, 32> c2 = ci.template select<32, 1>(0);
                c2 = dpas2(c2, b0, a0);
                c2 = dpas2(c2, b1, a1);
                ci.template select<32, 1>(0) = c2;
            } else {
                simd<int, 64> a0 = 0;
                simd<int, 64> a1 = 0;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (static_cast<uint32_t>(m) < cnt) {
                        simd<int, 16> v = block_load<int, 16>(
                            reinterpret_cast<const int*>(xq + static_cast<size_t>(tok[m]) * c.K + k_off));
                        a0.template select<8, 1>(m * 8) = v.template select<8, 1>(0);
                        a1.template select<8, 1>(m * 8) = v.template select<8, 1>(8);
                    }
                }
                ci = dpas8(ci, b0, a0);
                ci = dpas8(ci, b1, a1);
            }
        };

        auto fold_ci = [&](uint32_t kb, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
            if constexpr (ROW_F32) {
                const float cf = (c.scale2 != nullptr) ? static_cast<const float*>(c.scale2)[kb] : 1.0f;
                if (cnt == 1u) {
                    const simd<float, 16> s(xs[static_cast<size_t>(tok[0]) * c.nkb + kb] * cf);
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s, acc.template select<16, 1>(0));
                } else if (cnt == 2u) {
                    const simd<float, 16> s0(xs[static_cast<size_t>(tok[0]) * c.nkb + kb] * cf);
                    const simd<float, 16> s1(xs[static_cast<size_t>(tok[1]) * c.nkb + kb] * cf);
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s0, acc.template select<16, 1>(0));
                    acc.template select<16, 1>(16) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(16)), s1, acc.template select<16, 1>(16));
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (static_cast<uint32_t>(m) < cnt) {
                            const simd<float, 16> s(xs[static_cast<size_t>(tok[m]) * c.nkb + kb] * cf);
                            acc.template select<16, 1>(m * 16) = exp::fma<float, 16>(
                                simd<float, 16>(ci.template select<16, 1>(m * 16)), s, acc.template select<16, 1>(m * 16));
                        }
                    }
                }
            } else {
                const simd<float, 16> ws = eval_fold_scale_vec16(c, col0, kb, false);
                if (cnt == 1u) {
                    const simd<float, 16> s = ws * xs[static_cast<size_t>(tok[0]) * c.nkb + kb];
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s, acc.template select<16, 1>(0));
                } else if (cnt == 2u) {
                    const simd<float, 16> s0 = ws * xs[static_cast<size_t>(tok[0]) * c.nkb + kb];
                    const simd<float, 16> s1 = ws * xs[static_cast<size_t>(tok[1]) * c.nkb + kb];
                    acc.template select<16, 1>(0) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(0)), s0, acc.template select<16, 1>(0));
                    acc.template select<16, 1>(16) = exp::fma<float, 16>(
                        simd<float, 16>(ci.template select<16, 1>(16)), s1, acc.template select<16, 1>(16));
                } else {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (static_cast<uint32_t>(m) < cnt) {
                            const simd<float, 16> s = ws * xs[static_cast<size_t>(tok[m]) * c.nkb + kb];
                            acc.template select<16, 1>(m * 16) = exp::fma<float, 16>(
                                simd<float, 16>(ci.template select<16, 1>(m * 16)), s, acc.template select<16, 1>(m * 16));
                        }
                    }
                }
            }
        };

        auto run_trellis = [&](auto b_tag) SYCL_ESIMD_FUNCTION {
            constexpr int B = decltype(b_tag)::value;
            const bool p_ext = (c.run_tiles > 1u);
            const uint32_t rp = p_ext ? ((rt % c.run_tiles == 0u) ? (rt + c.run_tiles - 1u) : (rt - 1u)) : 0u;
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            auto run_hu = [&](uint32_t kb, int hu, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
                const uint32_t vl0 = static_cast<uint32_t>(hu * 16);
                RawUnitNoP<B> raw{};
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt, kb, vl0, raw);
                simd<uint32_t, 16> ext_p[4];
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp, kb, vl0, ext_p);
                const RawUnitVec16<B> rv = unpack_unit_nop<B>(raw, false, p_ext, 0u, ext_p);
                decode_trellis_vec_to_sb<B, false>(rv, st_mask, c.mad_a24, c.mad_b, slm_t_off);
                apply_b_pair(kb, hu, slm_block_load<int, 128>(slm_t_off), slm_block_load<int, 128>(slm_t_off + 512u),
                             ci);
            };
            for (uint32_t kb = static_cast<uint32_t>(kw_id); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                simd<int, 128> ci = 0;
                run_hu(kb, 0, ci);
                run_hu(kb, 1, ci);
                fold_ci(kb, ci);
            }
        };

        [[maybe_unused]] auto run_madg = [&](auto g_tag, auto k_tag) SYCL_ESIMD_FUNCTION {
            constexpr int G = decltype(g_tag)::value;
            constexpr int KBITS = decltype(k_tag)::value;
            const uint32_t rp = (rt % c.run_tiles == 0u) ? (rt + c.run_tiles - 1u) : (rt - 1u);
            auto run_hu = [&](uint32_t kb, int hu, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
                MadgRawVec16<G, KBITS> mg{};
                fetch_madg_vec16<G, KBITS>(c.w_u32, c.nkb, rt, rp, kb, hu, mg);
                decode_madg_vec_to_sb<G, KBITS>(mg, c, slm_t_off);
                apply_b_pair(kb, hu, slm_block_load<int, 128>(slm_t_off), slm_block_load<int, 128>(slm_t_off + 512u),
                             ci);
            };
            for (uint32_t kb = static_cast<uint32_t>(kw_id); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                simd<int, 128> ci = 0;
                run_hu(kb, 0, ci);
                run_hu(kb, 1, ci);
                fold_ci(kb, ci);
            }
        };

        if constexpr (FMT_MODE == 7) {
            if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                if (c.bits == 2u) run_trellis(std::integral_constant<int, 2>{});
                else if (c.bits == 3u) run_trellis(std::integral_constant<int, 3>{});
            } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
                run_madg(std::integral_constant<int, 2>{}, std::integral_constant<int, 5>{});
            }
        } else if constexpr (FMT_MODE == 8) {
            if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                if (c.bits == 2u) run_trellis(std::integral_constant<int, 2>{});
            } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u) {
                if (c.bits == 3u) run_madg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{});
                else if (c.bits == 5u) run_madg(std::integral_constant<int, 2>{}, std::integral_constant<int, 5>{});
            }
        } else if constexpr (FMT_MODE == 9) {
            if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                if (c.bits == 5u) run_trellis(std::integral_constant<int, 5>{});
                else if (c.bits == 6u) run_trellis(std::integral_constant<int, 6>{});
            } else if (c.kind == static_cast<uint32_t>(Kind::SignedI8)) {
                const uint32_t* w8_u32 = c.w_u32;
                const bool aligned_2d = ((reinterpret_cast<uintptr_t>(w8_u32) & 63u) == 0u) && ((c.K & 63u) == 0u);
                const unsigned w8_sw = c.K - 1u;
                const unsigned w8_sh = c.N - 1u;
                const simd<uint32_t, 16> lane(0u, 1u);
                const simd<uint32_t, 16> off0 = simd<uint32_t, 16>(slm_t_off) + lane * 64u;
                auto run_hu_i8 = [&](uint32_t kb, int hu, simd<int, 128>& ci) SYCL_ESIMD_FUNCTION {
                    const int x_dw0 = static_cast<int>(kb * 32u + static_cast<uint32_t>(hu * 16));
                    if (aligned_2d) {
                        simd<uint32_t, 128> b0u =
                            exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                             exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw0,
                                                                      static_cast<int>(col0));
                        simd<uint32_t, 128> b1u =
                            exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                             exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw0 + 8,
                                                                      static_cast<int>(col0));
                        apply_b_pair(kb, hu, b0u.template bit_cast_view<int>(), b1u.template bit_cast_view<int>(), ci);
                    } else {
                        simd<uint32_t, 128> w_lo;
                        simd<uint32_t, 128> w_hi;
                        const size_t k_dw = static_cast<size_t>(c.K >> 2);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            w_lo.template select<16, 1>(r * 16) = block_load<uint32_t, 16>(
                                w8_u32 + static_cast<size_t>(col0 + static_cast<uint32_t>(r)) * k_dw +
                                static_cast<size_t>(x_dw0));
                            w_hi.template select<16, 1>(r * 16) = block_load<uint32_t, 16>(
                                w8_u32 + static_cast<size_t>(col0 + static_cast<uint32_t>(8 + r)) * k_dw +
                                static_cast<size_t>(x_dw0));
                        }
                        exp::lsc_slm_scatter<uint32_t, 8>(off0, w_lo);
                        exp::lsc_slm_scatter<uint32_t, 8>(off0 + 32u, w_hi);
                        apply_b_pair(kb, hu, slm_block_load<int, 128>(slm_t_off),
                                     slm_block_load<int, 128>(slm_t_off + 512u), ci);
                    }
                };
                for (uint32_t kb = static_cast<uint32_t>(kw_id); kb < c.nkb; kb += static_cast<uint32_t>(KW)) {
                    simd<int, 128> ci = 0;
                    run_hu_i8(kb, 0, ci);
                    run_hu_i8(kb, 1, ci);
                    fold_ci(kb, ci);
                }
            }
        } else if constexpr (FMT_MODE == 10) {
            if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                if (c.bits == 3u) run_trellis(std::integral_constant<int, 3>{});
                else if (c.bits == 4u) run_trellis(std::integral_constant<int, 4>{});
            } else if (c.kind == static_cast<uint32_t>(Kind::TrellisMadG) && c.g == 2u && c.bits == 5u) {
                run_madg(std::integral_constant<int, 2>{}, std::integral_constant<int, 5>{});
            }
        } else if constexpr (FMT_MODE == 11) {
            if (c.kind == static_cast<uint32_t>(Kind::TrellisMad)) {
                if (c.bits == 3u) run_trellis(std::integral_constant<int, 3>{});
                else if (c.bits == 4u) run_trellis(std::integral_constant<int, 4>{});
                else if (c.bits == 5u) run_trellis(std::integral_constant<int, 5>{});
            }
        }

        if constexpr (kThreads == 1) {
            const simd<float, 16> rsc =
                ROW_F32 ? block_load<float, 16>(static_cast<const float*>(c.scale) + col0)
                        : eval_row_scale_vec16(c, col0, false);
            for (uint32_t m = 0u; m < cnt; ++m) {
                const simd<float, 16> v = acc.template select<16, 1>(static_cast<int>(m) * 16) * rsc;
                store_row16(y_f32, y_bf16, ldy, sl[m], col0, c.N, aligned_y, v);
            }
        } else {
            uint32_t stride_b = 512u;
            if (cnt == 1u) {
                stride_b = 64u;
                slm_block_store<float, 16>(kSlmT + static_cast<uint32_t>(tid) * 64u, acc.template select<16, 1>(0));
            } else if (cnt == 2u) {
                stride_b = 128u;
                slm_block_store<float, 32>(kSlmT + static_cast<uint32_t>(tid) * 128u, acc.template select<32, 1>(0));
            } else if (cnt <= 4u) {
                stride_b = 256u;
                slm_block_store<float, 64>(kSlmT + static_cast<uint32_t>(tid) * 256u, acc.template select<64, 1>(0));
            } else {
                slm_block_store<float, 128>(kSlmT + static_cast<uint32_t>(tid) * 512u, acc);
            }
            barrier();
            if (static_cast<uint32_t>(tid) < cnt) {
                const simd<float, 16> rsc =
                    ROW_F32 ? block_load<float, 16>(static_cast<const float*>(c.scale) + col0)
                            : eval_row_scale_vec16(c, col0, false);
                for (uint32_t m = static_cast<uint32_t>(tid); m < cnt; m += static_cast<uint32_t>(kThreads)) {
                    const uint32_t m_off = kSlmT + m * 64u;
                    simd<float, 16> sum = slm_block_load<float, 16>(m_off);
#pragma unroll
                    for (int t = 1; t < kThreads; ++t) {
                        sum += slm_block_load<float, 16>(m_off + static_cast<uint32_t>(t) * stride_b);
                    }
                    store_row16(y_f32, y_bf16, ldy, sl[m], col0, c.N, aligned_y, sum * rsc);
                }
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

template<int B, int BM_ = 64, int BN_ = 128, bool FAST = false>
struct IqrMoeXmx128EsimdKernel {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static constexpr int kMPass = BM / 64;
    static_assert(BM == 64 || BM == 128, "IqrMoeXmx128EsimdKernel supports BM=64 or BM=128");
    static_assert(BN == 128 || BN == 256, "IqrMoeXmx128EsimdKernel supports BN=128 or BN=256");
    static_assert(!FAST || (B < 8 && BN == 128), "FAST specialization requires TrellisMad B<8 and BN=128");
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kNThreads = BN / 32;            // 4 (BN=128) or 8 (BN=256)
    static constexpr int kThreads = 4 * kNThreads;       // 16 (BN=128) or 32 (BN=256)
    static constexpr int kNShift = (BN == 256) ? 3 : 2;
    static constexpr int kNMask = kNThreads - 1;
    static constexpr uint32_t kSaOff = 0u;
    static constexpr uint32_t kSaBufBytes = static_cast<uint32_t>(BM / 8) * 4u * 256u;   // 8 / 16 KiB
    static constexpr uint32_t kSaBytes = (B == 8) ? (2u * kSaBufBytes) : kSaBufBytes;    // double-buffered Sa for B=8
    static constexpr uint32_t kSbOff = kSaOff + kSaBytes;
    static constexpr uint32_t kSbBytes = (B == 8) ? 0u : (static_cast<uint32_t>(BN / 16) * 4u * 512u);  // 0 / 16 / 32 KiB
    static constexpr uint32_t kSpOff = kSbOff + kSbBytes;
    static constexpr uint32_t kSpBytes = (B < 8) ? (static_cast<uint32_t>(kThreads) * 256u) : 0u;  // 4 KiB (TrellisMad) / 0
    static constexpr uint32_t kLocal = kSpOff + kSpBytes;                               // <= 36 KiB (BN=128)
    MoeMmaArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MOE_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) kSaOff;
        (void) kLocal;
#else
        using namespace moe_esimd;
        slm_init<kLocal>();

        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(ndi.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;
        const int t = static_cast<int>(ndi.get_local_id(0));  // 0..kThreads-1

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            if constexpr (FAST) {
                const uint32_t col0 = tn * static_cast<uint32_t>(BN);
                const simd<uint32_t, 16> z = 0u;
                for (uint32_t rr = static_cast<uint32_t>(t); rr < re.nrows; rr += static_cast<uint32_t>(kThreads)) {
                    const size_t row_off = static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + col0;
#pragma unroll
                    for (uint32_t cc = 0u; cc < static_cast<uint32_t>(BN); cc += 32u) {
                        block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.y_bf16 + row_off + cc), z,
                                                  properties{alignment<16>});
                    }
                }
            } else {
                zero_tail_tile_esimd(a, re, tn, t, static_cast<uint32_t>(BN), static_cast<uint32_t>(kThreads));
            }
            return;
        }
        DevCtx c{};
        if (!resolve_expert_esimd(a.w, static_cast<int32_t>(re.expert), c)) return;

        const int wm = t >> kNShift;  // 0..3 (16 rows per 64-row pass)
        const int wn = t & kNMask;    // 0..kNThreads-1 (32 cols each)
        const int row_base = wm * 16;
        const uint32_t col0 = tn * static_cast<uint32_t>(BN) + static_cast<uint32_t>(wn * 32);
        const uint32_t col1 = col0 + 16u;
        const bool n0_live = FAST ? true : (col0 < c.N);
        [[maybe_unused]] const bool n1_live = FAST ? true : (col1 < c.N);
        const bool m0_live = static_cast<uint32_t>(row_base) < re.nrows;
        const bool m1_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base) < re.nrows);

        constexpr bool kA2Row = (BN == 256 && BM == 64);
        constexpr int kAPasses = (BN == 256) ? 1 : kMPass;  // 1 (BM=64 or BN=256), 2 (BM=128,BN=128)
        const uint32_t my_r0 = static_cast<uint32_t>(t * (kA2Row ? 2 : 4));
        const bool my_a0_live = (my_r0 < re.nrows);
        const bool my_a1_live = (kAPasses >= 2) && (64u + my_r0 < re.nrows);

        auto load_tok4 = [&](uint32_t base_r) SYCL_ESIMD_FUNCTION {
            simd<int32_t, 4> tv = -1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t rr = base_r + static_cast<uint32_t>(j);
                if (rr < re.nrows) {
                    const uint32_t sr = re.rs + rr;
                    if (a.a_sorted) {
                        tv[j] = static_cast<int32_t>(sr);
                    } else {
                        const int32_t sl = a.sorted_slots[sr];
                        tv[j] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                    }
                }
            }
            return tv;
        };
        auto load_tok2 = [&](uint32_t base_r) SYCL_ESIMD_FUNCTION {
            simd<int32_t, 2> tv = -1;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t rr = base_r + static_cast<uint32_t>(j);
                if (rr < re.nrows) {
                    const uint32_t sr = re.rs + rr;
                    if (a.a_sorted) {
                        tv[j] = static_cast<int32_t>(sr);
                    } else {
                        const int32_t sl = a.sorted_slots[sr];
                        tv[j] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                    }
                }
            }
            return tv;
        };
        auto load_tok16 = [&](uint32_t base_r) SYCL_ESIMD_FUNCTION {
            const simd<uint32_t, 16> lane(0u, 1u);
            const simd<uint32_t, 16> rr = simd<uint32_t, 16>(base_r) + lane;
            const simd_mask<16> ok = rr < re.nrows;
            const simd<uint32_t, 16> sr = simd<uint32_t, 16>(re.rs) + rr;
            if (a.a_sorted) {
                simd<int32_t, 16> tv = -1;
                tv.merge(simd<int32_t, 16>(sr), ok);
                return tv;
            }
            const simd<int32_t, 16> sl = gather<int32_t, 16>(a.sorted_slots, sr * 4u, ok, simd<int32_t, 16>(-1));
            const simd_mask<16> valid = ok & (sl >= 0);
            simd<int32_t, 16> tv = -1;
            const simd<uint32_t, 16> q = simd<uint32_t, 16>(sl) / a.tok_div;
            tv.merge(simd<int32_t, 16>(q), valid);
            return tv;
        };
        [[maybe_unused]] simd<int32_t, 4> my_tok0 = -1;
        [[maybe_unused]] simd<int32_t, 2> my_tok2 = -1;
        if constexpr (kA2Row) {
            if (my_a0_live) my_tok2 = load_tok2(my_r0);
        } else {
            if (my_a0_live) my_tok0 = load_tok4(my_r0);
        }
        [[maybe_unused]] simd<int32_t, 4> my_tok1 = -1;
        if constexpr (kAPasses >= 2) {
            if (my_a1_live) my_tok1 = load_tok4(64u + my_r0);
        }
        const simd<int32_t, 16> m0_tok = m0_live ? load_tok16(static_cast<uint32_t>(row_base)) : simd<int32_t, 16>(-1);
        [[maybe_unused]] simd<int32_t, 16> m1_tok = -1;
        if constexpr (BM >= 128) {
            if (m1_live) m1_tok = load_tok16(static_cast<uint32_t>(64 + row_base));
        }

        const uint32_t sa_mt0 = static_cast<uint32_t>(kA2Row ? (t >> 2) : (t >> 1));
        const uint32_t sa_sub = static_cast<uint32_t>(kA2Row ? (t & 3) : (t & 1));
        const int u = t >> 1;          // 0..7 (BN=128) or 0..15 (BN=256)
        const int half_u = t & 1;      // 0: vl=0..15 (p=0,1), 1: vl=16..31 (p=2,3)
        const uint32_t vl0 = static_cast<uint32_t>(half_u * 16);
        const uint32_t rt_u = tn * static_cast<uint32_t>(BN / 16) + static_cast<uint32_t>(u);
        const bool u_live = FAST ? true : (rt_u * 16u < c.N);
        const uint32_t sb_p0_off = kSbOff + static_cast<uint32_t>(u * 4 + half_u * 2) * 512u;
        const uint32_t sb_p1_off = sb_p0_off + 512u;
        [[maybe_unused]] const uint32_t sp_my = kSpOff + static_cast<uint32_t>(t) * 256u;
        [[maybe_unused]] const uint32_t sp_src = kSpOff + static_cast<uint32_t>(t >= 2 ? (t - 2) : 0) * 256u;
        [[maybe_unused]] const bool p_from_slm =
            (B < 8) && (c.run_tiles > 1u) && (u > 0) && ((rt_u % c.run_tiles) != 0u);
        [[maybe_unused]] const bool p_ext = (B < 8) && (c.run_tiles > 1u) && !p_from_slm;
        [[maybe_unused]] const uint32_t rp_u =
            ((B < 8 && c.run_tiles > 1u) || is_madg_b(B))
                ? ((rt_u % c.run_tiles == 0u) ? (rt_u + c.run_tiles - 1u) : (rt_u - 1u))
                : 0u;

        const uint32_t st_mask = FAST ? 0xFFFFu : ((1u << c.state_bits) - 1u);
        const uint32_t a24 = c.mad_a24;
        const uint32_t mb = c.mad_b;
        const bool g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool unit_ws = FAST ? true : ((c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr));

        simd<float, 128> acc[kMPass * 2][2];
#pragma unroll
        for (int mi = 0; mi < kMPass * 2; ++mi) {
            acc[mi][0] = 0.0f;
            acc[mi][1] = 0.0f;
        }
        [[maybe_unused]] simd<float, 16> ws0 = 1.0f;
        [[maybe_unused]] simd<float, 16> ws1 = 1.0f;
        simd<float, 16> xs0_cur = 0.0f;
        [[maybe_unused]] simd<float, 16> xs1_cur = 0.0f;

        const bool act_g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const simd_mask<16> m0_ok = m0_tok >= 0;
        const simd<uint32_t, 16> m0_xs_base = simd<uint32_t, 16>(m0_tok) * xs_ngrp;
        [[maybe_unused]] simd_mask<16> m1_ok = 0;
        [[maybe_unused]] simd<uint32_t, 16> m1_xs_base = 0u;
        if constexpr (BM >= 128) {
            m1_ok = m1_tok >= 0;
            m1_xs_base = simd<uint32_t, 16>(m1_tok) * xs_ngrp;
        }

        auto issue_a4 = [&](const simd<int32_t, 4>& tv, size_t k0, simd<int, 32> (&raw)[4]) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t tok = tv[j];
                const uint32_t safe_tok = (tok >= 0) ? static_cast<uint32_t>(tok) : 0u;
                raw[j] = block_load<int, 32>(reinterpret_cast<const int*>(
                    a.xq + static_cast<size_t>(safe_tok) * static_cast<size_t>(c.K) + k0));
            }
        };
        auto issue_a2 = [&](const simd<int32_t, 2>& tv, size_t k0, simd<int, 32> (&raw)[2]) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int32_t tok = tv[j];
                const uint32_t safe_tok = (tok >= 0) ? static_cast<uint32_t>(tok) : 0u;
                raw[j] = block_load<int, 32>(reinterpret_cast<const int*>(
                    a.xq + static_cast<size_t>(safe_tok) * static_cast<size_t>(c.K) + k0));
            }
        };
        auto store_a4_from_raw = [&](uint32_t sa_base, uint32_t mt, const simd<int32_t, 4>& tv,
                                     simd<int, 32> (&raw)[4]) SYCL_ESIMD_FUNCTION {
            simd<int, 32> ap[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (tv[j] < 0) raw[j] = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ap[p].template select<8, 1>(j * 8) = raw[j].template select<8, 1>(p * 8);
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                slm_block_store<int, 32>(kSaOff + sa_base + (mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_sub * 128u,
                                         ap[p]);
            }
        };
        auto store_a2_from_raw = [&](uint32_t sa_base, uint32_t mt, const simd<int32_t, 2>& tv,
                                     simd<int, 32> (&raw)[2]) SYCL_ESIMD_FUNCTION {
            simd<int, 16> ap[4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (tv[j] < 0) raw[j] = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ap[p].template select<8, 1>(j * 8) = raw[j].template select<8, 1>(p * 8);
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                slm_block_store<int, 16>(kSaOff + sa_base + (mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_sub * 64u,
                                         ap[p]);
            }
        };

        [[maybe_unused]] RawUnitNoP<(B < 8 ? B : 2)> raw_a{};
        [[maybe_unused]] RawUnitNoP<(B < 8 ? B : 2)> raw_b{};
        [[maybe_unused]] MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> mg_a{};
        [[maybe_unused]] MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> mg_b{};
        [[maybe_unused]] simd<uint32_t, 16> ext_p[4];
        [[maybe_unused]] simd<int, 32> cur_ra0[kA2Row ? 2 : 4];
        [[maybe_unused]] simd<int, 32> cur_ra1[(kAPasses >= 2 && B == 8) ? 4 : 1];
        [[maybe_unused]] const auto* w8_u32 = reinterpret_cast<const uint32_t*>(c.w_u32);
        [[maybe_unused]] const unsigned w8_sw = c.K - 1u;
        [[maybe_unused]] const unsigned w8_sh = c.N - 1u;
        [[maybe_unused]] const bool direct_a_2d =
            (B == 8) && a.a_sorted && ((c.K & 63u) == 0u) && ((reinterpret_cast<uintptr_t>(a.xq) & 63u) == 0u);
        [[maybe_unused]] const auto* xq_run =
            reinterpret_cast<const uint32_t*>(a.xq + static_cast<size_t>(re.rs) * static_cast<size_t>(c.K));
        [[maybe_unused]] const unsigned xq_sw = c.K - 1u;
        [[maybe_unused]] const unsigned xq_sh = re.nrows - 1u;
        if constexpr (B < 8) {
            if (u_live && c.nkb > 0u) {
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt_u, 0u, vl0, raw_a);
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp_u, 0u, vl0, ext_p);
                publish_p_to_slm<B>(raw_a, sp_my);
            }
            barrier();
        } else if constexpr (is_madg_b(B)) {
            if (u_live && c.nkb > 0u) {
                fetch_madg_vec16<madg_g_of(B), madg_k_of(B)>(c.w_u32, c.nkb, rt_u, rp_u, 0u, half_u, mg_a);
            }
        } else if constexpr (B == 8) {
            if (c.nkb > 0u) {
                if (!direct_a_2d) {
                    if (my_a0_live) {
                        if constexpr (kA2Row) issue_a2(my_tok2, 0u, cur_ra0);
                        else issue_a4(my_tok0, 0u, cur_ra0);
                    }
                    if constexpr (kAPasses >= 2) {
                        if (my_a1_live) issue_a4(my_tok1, 0u, cur_ra1);
                    }
                }
                const int x_dw = wm * 8;
                if (n0_live) {
                    exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                        w8_u32, w8_sw, w8_sh, w8_sw, x_dw, static_cast<int>(col0));
                }
                if (n1_live) {
                    exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                        w8_u32, w8_sw, w8_sh, w8_sw, x_dw, static_cast<int>(col1));
                }
            }
        }

        auto fold_acc64 = [&](const simd<float, 16>& xs16, simd<int, 128>& ci00, simd<int, 128>& ci01,
                              simd<int, 128>& ci10, simd<int, 128>& ci11, simd<float, 128>& a00,
                              simd<float, 128>& a01, simd<float, 128>& a10,
                              simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
            if constexpr (FAST) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const simd<float, 16> s0(xs16[i]);
                    const simd<float, 16> s1(xs16[8 + i]);
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), s0, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), s0, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), s1, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), s1, a11.template select<16, 1>(i * 16));
                }
            } else if (unit_ws) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const simd<float, 16> s0(xs16[i]);
                    const simd<float, 16> s1(xs16[8 + i]);
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), s0, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), s0, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), s1, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), s1, a11.template select<16, 1>(i * 16));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s0 = xs16[i];
                    const float s1 = xs16[8 + i];
                    const simd<float, 16> k00 = ws0 * s0;
                    const simd<float, 16> k01 = ws1 * s0;
                    const simd<float, 16> k10 = ws0 * s1;
                    const simd<float, 16> k11 = ws1 * s1;
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), k00, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), k01, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), k10, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), k11, a11.template select<16, 1>(i * 16));
                }
            }
        };

        auto load_sb_tile = [&](uint32_t nb, int p) SYCL_ESIMD_FUNCTION {
            return slm_block_load<int, 128>(kSbOff + (nb * 4u + static_cast<uint32_t>(p)) * 512u);
        };

        auto run_pass64_slm = [&](int pass_idx, const simd<float, 16>& xs16, simd<float, 128>& a00,
                                  simd<float, 128>& a01, simd<float, 128>& a10,
                                  simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
            simd<int, 128> ci00 = 0;
            simd<int, 128> ci01 = 0;
            simd<int, 128> ci10 = 0;
            simd<int, 128> ci11 = 0;
            const uint32_t mt0 = static_cast<uint32_t>(pass_idx * 8 + wm * 2);
            const uint32_t mt1 = mt0 + 1u;
            const uint32_t nb0 = static_cast<uint32_t>(wn * 2);
            const uint32_t nb1 = nb0 + 1u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const simd<int, 128> b0 = load_sb_tile(nb0, p);
                const simd<int, 128> b1 = load_sb_tile(nb1, p);
                const simd<int, 64> m0 = slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m1 = slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                ci00 = dpas8(ci00, b0, m0);
                ci01 = dpas8(ci01, b1, m0);
                ci10 = dpas8(ci10, b0, m1);
                ci11 = dpas8(ci11, b1, m1);
            }
            fold_acc64(xs16, ci00, ci01, ci10, ci11, a00, a01, a10, a11);
        };

        auto run_pass128_slm = [&](const simd<float, 16>& xs_lo, const simd<float, 16>& xs_hi,
                                   simd<float, 128>& a00, simd<float, 128>& a01, simd<float, 128>& a10,
                                   simd<float, 128>& a11, simd<float, 128>& a20, simd<float, 128>& a21,
                                   simd<float, 128>& a30, simd<float, 128>& a31) SYCL_ESIMD_FUNCTION {
            simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
            simd<int, 128> ci20 = 0, ci21 = 0, ci30 = 0, ci31 = 0;
            const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
            const uint32_t mt1 = mt0 + 1u;
            const uint32_t nb0 = static_cast<uint32_t>(wn * 2);
            const uint32_t nb1 = nb0 + 1u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const simd<int, 128> b0 = load_sb_tile(nb0, p);
                const simd<int, 128> b1 = load_sb_tile(nb1, p);
                const simd<int, 64> m0 = slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m1 = slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                ci00 = dpas8(ci00, b0, m0);
                ci01 = dpas8(ci01, b1, m0);
                ci10 = dpas8(ci10, b0, m1);
                ci11 = dpas8(ci11, b1, m1);
                const simd<int, 64> m2 =
                    slm_block_load<int, 64>(kSaOff + ((8u + mt0) * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m3 =
                    slm_block_load<int, 64>(kSaOff + ((8u + mt1) * 4u + static_cast<uint32_t>(p)) * 256u);
                ci20 = dpas8(ci20, b0, m2);
                ci21 = dpas8(ci21, b1, m2);
                ci30 = dpas8(ci30, b0, m3);
                ci31 = dpas8(ci31, b1, m3);
            }
            fold_acc64(xs_lo, ci00, ci01, ci10, ci11, a00, a01, a10, a11);
            fold_acc64(xs_hi, ci20, ci21, ci30, ci31, a20, a21, a30, a31);
        };

        auto step_kb = [&](uint32_t kb, RawUnitNoP<(B < 8 ? B : 2)>& cur_r, RawUnitNoP<(B < 8 ? B : 2)>& nxt_r,
                           MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)>& cur_mg,
                           MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)>& nxt_mg)
                           SYCL_ESIMD_FUNCTION {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            if constexpr (B < 8) {
                RawUnitVec16<B> rv{};
                if (u_live) {
                    rv = unpack_unit_nop<B>(cur_r, p_from_slm, p_ext, sp_src, ext_p);
                    if (kb + 1u < c.nkb) {
                        fetch_unit_nop<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, nxt_r);
                        if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp_u, kb + 1u, vl0, ext_p);
                    }
                }
                simd<int, 32> ra0[kA2Row ? 2 : 4];
                if constexpr (kA2Row) issue_a2(my_tok2, k0, ra0);
                else issue_a4(my_tok0, k0, ra0);
                [[maybe_unused]] simd<int, 32> ra1[(kAPasses >= 2) ? 4 : 1];
                if constexpr (kAPasses >= 2) {
                    issue_a4(my_tok1, k0, ra1);
                }
                if (u_live) {
                    decode_trellis_vec_to_sb<B, FAST>(rv, st_mask, a24, mb, sb_p0_off);
                } else {
                    const simd<uint32_t, 128> z = 0u;
                    slm_block_store<uint32_t, 128>(sb_p0_off, z);
                    slm_block_store<uint32_t, 128>(sb_p1_off, z);
                }
                if constexpr (kA2Row) store_a2_from_raw(0u, sa_mt0, my_tok2, ra0);
                else store_a4_from_raw(0u, sa_mt0, my_tok0, ra0);
                if constexpr (kAPasses >= 2) {
                    store_a4_from_raw(0u, 8u + sa_mt0, my_tok1, ra1);
                }
            } else if constexpr (is_madg_b(B)) {
                if (u_live && kb + 1u < c.nkb) {
                    fetch_madg_vec16<madg_g_of(B), madg_k_of(B)>(c.w_u32, c.nkb, rt_u, rp_u, kb + 1u, half_u, nxt_mg);
                }
                simd<int, 32> ra0[kA2Row ? 2 : 4];
                if constexpr (kA2Row) issue_a2(my_tok2, k0, ra0);
                else issue_a4(my_tok0, k0, ra0);
                [[maybe_unused]] simd<int, 32> ra1[(kAPasses >= 2) ? 4 : 1];
                if constexpr (kAPasses >= 2) {
                    issue_a4(my_tok1, k0, ra1);
                }
                if (u_live) {
                    decode_madg_vec_to_sb<madg_g_of(B), madg_k_of(B)>(cur_mg, c, sb_p0_off);
                } else {
                    const simd<uint32_t, 128> z = 0u;
                    slm_block_store<uint32_t, 128>(sb_p0_off, z);
                    slm_block_store<uint32_t, 128>(sb_p1_off, z);
                }
                if constexpr (kA2Row) store_a2_from_raw(0u, sa_mt0, my_tok2, ra0);
                else store_a4_from_raw(0u, sa_mt0, my_tok0, ra0);
                if constexpr (kAPasses >= 2) {
                    store_a4_from_raw(0u, 8u + sa_mt0, my_tok1, ra1);
                }
            } else {
                if (!direct_a_2d) {
                    const uint32_t sa_base = (kb & 1u) * kSaBufBytes;
                    if (my_a0_live) {
                        if constexpr (kA2Row) store_a2_from_raw(sa_base, sa_mt0, my_tok2, cur_ra0);
                        else store_a4_from_raw(sa_base, sa_mt0, my_tok0, cur_ra0);
                    }
                    if constexpr (kAPasses >= 2) {
                        if (my_a1_live) store_a4_from_raw(sa_base, 8u + sa_mt0, my_tok1, cur_ra1);
                    }
                }
            }
            if (B != 8 || !direct_a_2d) {
                barrier();
            }

            if (FAST || !g256 || (kb & 1u) == 0u) {
                const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
                if (FAST || (m0_live && n0_live)) {
                    xs0_cur = gather<float, 16>(a.xs, (m0_xs_base + xs_g) * 4u, m0_ok, simd<float, 16>(0.0f));
                }
                if constexpr (BM >= 128) {
                    if (FAST || (m1_live && n0_live)) {
                        xs1_cur = gather<float, 16>(a.xs, (m1_xs_base + xs_g) * 4u, m1_ok, simd<float, 16>(0.0f));
                    }
                }
                if constexpr (!FAST) {
                    if (n0_live && !unit_ws) {
                        ws0 = eval_fold_scale_vec16(c, col0, kb, g256);
                        ws1 = eval_fold_scale_vec16(c, col1, kb, g256);
                    }
                }
            }
            if constexpr (B != 8) {
                if constexpr (BM == 128 && B <= 5) {
                    if (FAST || (m0_live && n0_live)) {
                        if (m1_live) {
                            run_pass128_slm(xs0_cur, xs1_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1],
                                            acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                        } else {
                            run_pass64_slm(0, xs0_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                        }
                    }
                } else {
                    if (FAST || (m0_live && n0_live)) {
                        run_pass64_slm(0, xs0_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                    }
                    if constexpr (BM >= 128) {
                        if (m1_live && n0_live) {
                            run_pass64_slm(1, xs1_cur, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                        }
                    }
                }
            } else {
                if (kb + 1u < c.nkb) {
                    if (!direct_a_2d) {
                        const size_t k_nxt = static_cast<size_t>(kb + 1u) * kBlockK;
                        if (my_a0_live) {
                            if constexpr (kA2Row) issue_a2(my_tok2, k_nxt, cur_ra0);
                            else issue_a4(my_tok0, k_nxt, cur_ra0);
                        }
                        if constexpr (kAPasses >= 2) {
                            if (my_a1_live) issue_a4(my_tok1, k_nxt, cur_ra1);
                        }
                    } else {
                        const int xa_nxt = static_cast<int>((kb + 1u) * 32u + static_cast<uint32_t>((wn & 3) * 8));
                        if (m0_live && wn < 4) {
                            exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                                xq_run, xq_sw, xq_sh, xq_sw, xa_nxt, row_base);
                        }
                        if constexpr (BM >= 128) {
                            if (m1_live && wn < 4) {
                                exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached,
                                                     exp::cache_hint::cached>(xq_run, xq_sw, xq_sh, xq_sw, xa_nxt,
                                                                              64 + row_base);
                            }
                        }
                    }
                    const int x_nxt = static_cast<int>((kb + 1u) * 32u + static_cast<uint32_t>(wm * 8));
                    if (n0_live) {
                        exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                            w8_u32, w8_sw, w8_sh, w8_sw, x_nxt, static_cast<int>(col0));
                    }
                    if (n1_live) {
                        exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                            w8_u32, w8_sw, w8_sh, w8_sw, x_nxt, static_cast<int>(col1));
                    }
                }
                if (m0_live && n0_live) {
                    const uint32_t sa_base = (kb & 1u) * kSaBufBytes;
                    simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
                    [[maybe_unused]] simd<int, 128> ci20 = 0, ci21 = 0, ci30 = 0, ci31 = 0;
                    const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
                    const uint32_t mt1 = mt0 + 1u;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int x_dw = static_cast<int>(kb * 32u + static_cast<uint32_t>(p * 8));
                        simd<uint32_t, 128> b0u =
                            exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                             exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw,
                                                                      static_cast<int>(col0));
                        simd<uint32_t, 128> b1u =
                            n1_live ? exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                                       exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw,
                                                                                static_cast<int>(col1))
                                    : simd<uint32_t, 128>(0u);
                        const simd<int, 128> b0 = b0u.template bit_cast_view<int>();
                        const simd<int, 128> b1 = b1u.template bit_cast_view<int>();
                        simd<int, 64> m0, m1;
                        if (direct_a_2d) {
                            simd<uint32_t, 64> m0u =
                                exp::lsc_load_2d<uint32_t, 8, 8, 1, false, false, exp::cache_hint::cached,
                                                 exp::cache_hint::cached>(xq_run, xq_sw, xq_sh, xq_sw, x_dw, row_base);
                            simd<uint32_t, 64> m1u =
                                exp::lsc_load_2d<uint32_t, 8, 8, 1, false, false, exp::cache_hint::cached,
                                                 exp::cache_hint::cached>(xq_run, xq_sw, xq_sh, xq_sw, x_dw,
                                                                          row_base + 8);
                            m0 = m0u.template bit_cast_view<int>();
                            m1 = m1u.template bit_cast_view<int>();
                        } else {
                            m0 = slm_block_load<int, 64>(kSaOff + sa_base + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                            m1 = slm_block_load<int, 64>(kSaOff + sa_base + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                        }
                        ci00 = dpas8(ci00, b0, m0);
                        ci01 = dpas8(ci01, b1, m0);
                        ci10 = dpas8(ci10, b0, m1);
                        ci11 = dpas8(ci11, b1, m1);
                        if constexpr (BM >= 128) {
                            if (m1_live) {
                                simd<int, 64> m2, m3;
                                if (direct_a_2d) {
                                    simd<uint32_t, 64> m2u =
                                        exp::lsc_load_2d<uint32_t, 8, 8, 1, false, false, exp::cache_hint::cached,
                                                         exp::cache_hint::cached>(xq_run, xq_sw, xq_sh, xq_sw, x_dw,
                                                                                  64 + row_base);
                                    simd<uint32_t, 64> m3u =
                                        exp::lsc_load_2d<uint32_t, 8, 8, 1, false, false, exp::cache_hint::cached,
                                                         exp::cache_hint::cached>(xq_run, xq_sw, xq_sh, xq_sw, x_dw,
                                                                                  64 + row_base + 8);
                                    m2 = m2u.template bit_cast_view<int>();
                                    m3 = m3u.template bit_cast_view<int>();
                                } else {
                                    m2 = slm_block_load<int, 64>(
                                        kSaOff + sa_base + ((8u + mt0) * 4u + static_cast<uint32_t>(p)) * 256u);
                                    m3 = slm_block_load<int, 64>(
                                        kSaOff + sa_base + ((8u + mt1) * 4u + static_cast<uint32_t>(p)) * 256u);
                                }
                                ci20 = dpas8(ci20, b0, m2);
                                ci21 = dpas8(ci21, b1, m2);
                                ci30 = dpas8(ci30, b0, m3);
                                ci31 = dpas8(ci31, b1, m3);
                            }
                        }
                    }
                    fold_acc64(xs0_cur, ci00, ci01, ci10, ci11, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                    if constexpr (BM >= 128) {
                        if (m1_live) {
                            fold_acc64(xs1_cur, ci20, ci21, ci30, ci31, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                        }
                    }
                }
            }
            if constexpr (B != 8) {
                if (kb + 1u < c.nkb) {
                    if constexpr (B < 8) {
                        if (u_live) publish_p_to_slm<B>(nxt_r, sp_my);
                    }
                    barrier();
                }
            }
        };

        // 2-step ping-pong over raw_a / raw_b eliminates copy_unit_raw with zero dynamic register indexing.
        if constexpr (B < 8 || is_madg_b(B)) {
            for (uint32_t kb = 0u; kb < c.nkb; kb += 2u) {
                step_kb(kb, raw_a, raw_b, mg_a, mg_b);
                if (kb + 1u < c.nkb) step_kb(kb + 1u, raw_b, raw_a, mg_b, mg_a);
            }
        } else {
            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                step_kb(kb, raw_a, raw_b, mg_a, mg_b);
            }
        }

        if (m0_live && n0_live) {
            const simd<float, 16> rsc0 =
                FAST ? block_load<float, 16>(static_cast<const float*>(c.scale) + col0)
                     : eval_row_scale_vec16(c, col0, g256);
            const simd<float, 16> rsc1 =
                FAST ? block_load<float, 16>(static_cast<const float*>(c.scale) + col1)
                     : eval_row_scale_vec16(c, col1, g256);
            const bool aligned_y =
                FAST ? true
                     : (((a.ldy & 15) == 0) &&
                        (a.y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(a.y_bf16) & 15u) == 0u)
                                             : ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u)));
            const bool fast_bf16 = FAST || (a.y_bf16 != nullptr && aligned_y && col0 + 32u <= c.N);
            const bool s2d_bf16 = fast_bf16 && ((reinterpret_cast<uintptr_t>(a.y_bf16) & 63u) == 0u) &&
                                  ((a.ldy & 31) == 0) && (a.ldy >= 32) && (re.nrows > 0u);
            auto store_pass64 = [&](int pass_row0, const simd<int32_t, 16>& tok16, simd<float, 128>& a00,
                                    simd<float, 128>& a01, simd<float, 128>& a10,
                                    simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
                if (s2d_bf16) {
                    uint16_t* const y_run = a.y_bf16 + static_cast<size_t>(re.rs) * static_cast<size_t>(a.ldy);
                    const unsigned surf_w = static_cast<unsigned>(a.ldy * 2 - 1);
                    const unsigned surf_h = re.nrows - 1u;
                    const int rr_base0 = pass_row0 + row_base;
                    if (static_cast<uint32_t>(rr_base0) < re.nrows) {
                        simd<uint16_t, 256> out8;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const bool valid0 = (tok16[i] >= 0);
                            const simd<float, 16> v0 =
                                valid0 ? (a00.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                            const simd<float, 16> v1 =
                                valid0 ? (a01.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                            out8.template select<16, 1>(i * 32) = bf16_from_f32_16(v0);
                            out8.template select<16, 1>(i * 32 + 16) = bf16_from_f32_16(v1);
                        }
                        exp::lsc_store_2d<uint16_t, 32, 8, exp::cache_hint::streaming, exp::cache_hint::write_back>(
                            y_run, surf_w, surf_h, surf_w, static_cast<int>(col0), rr_base0, out8);
                    }
                    const int rr_base1 = rr_base0 + 8;
                    if (static_cast<uint32_t>(rr_base1) < re.nrows) {
                        simd<uint16_t, 256> out8;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const bool valid1 = (tok16[8 + i] >= 0);
                            const simd<float, 16> v0 =
                                valid1 ? (a10.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                            const simd<float, 16> v1 =
                                valid1 ? (a11.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                            out8.template select<16, 1>(i * 32) = bf16_from_f32_16(v0);
                            out8.template select<16, 1>(i * 32 + 16) = bf16_from_f32_16(v1);
                        }
                        exp::lsc_store_2d<uint16_t, 32, 8, exp::cache_hint::streaming, exp::cache_hint::write_back>(
                            y_run, surf_w, surf_h, surf_w, static_cast<int>(col0), rr_base1, out8);
                    }
                } else if (fast_bf16) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + i);
                        if (rr0 < re.nrows) {
                            const bool valid0 = (tok16[i] >= 0);
                            const simd<float, 16> v0 =
                                valid0 ? (a00.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                            const simd<float, 16> v1 =
                                valid0 ? (a01.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                            simd<uint16_t, 32> h32;
                            h32.template select<16, 1>(0) = bf16_from_f32_16(v0);
                            h32.template select<16, 1>(16) = bf16_from_f32_16(v1);
                            const size_t off =
                                static_cast<size_t>(re.rs + rr0) * static_cast<size_t>(a.ldy) + col0;
                            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.y_bf16 + off),
                                                      h32.template bit_cast_view<uint32_t>(),
                                                      properties{alignment<16>});
                        }
                        const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + 8 + i);
                        if (rr1 < re.nrows) {
                            const bool valid1 = (tok16[8 + i] >= 0);
                            const simd<float, 16> v0 =
                                valid1 ? (a10.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                            const simd<float, 16> v1 =
                                valid1 ? (a11.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                            simd<uint16_t, 32> h32;
                            h32.template select<16, 1>(0) = bf16_from_f32_16(v0);
                            h32.template select<16, 1>(16) = bf16_from_f32_16(v1);
                            const size_t off =
                                static_cast<size_t>(re.rs + rr1) * static_cast<size_t>(a.ldy) + col0;
                            block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.y_bf16 + off),
                                                      h32.template bit_cast_view<uint32_t>(),
                                                      properties{alignment<16>});
                        }
                    }
                } else if constexpr (!FAST) {
#pragma nounroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + i);
                        if (rr0 < re.nrows) {
                            const bool valid0 = (tok16[i] >= 0);
                            const simd<float, 16> v0 =
                                valid0 ? (a00.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                            const simd<float, 16> v1 =
                                valid0 ? (a01.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                            store_row16(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, col0, c.N, aligned_y, v0);
                            store_row16(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, col0 + 16u, c.N, aligned_y, v1);
                        }
                        const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + 8 + i);
                        if (rr1 < re.nrows) {
                            const bool valid1 = (tok16[8 + i] >= 0);
                            const simd<float, 16> v0 =
                                valid1 ? (a10.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                            const simd<float, 16> v1 =
                                valid1 ? (a11.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                            store_row16(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, col0, c.N, aligned_y, v0);
                            store_row16(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, col0 + 16u, c.N, aligned_y, v1);
                        }
                    }
                }
            };
            store_pass64(0, m0_tok, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (m1_live) store_pass64(64, m1_tok, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
            }
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

// ---- 4a-esimd-fused. Fused GU + SwiGLU + FWHT128 + INT8 Grouped MoE ESIMD Kernel (BM=128, pair BN=128) ----
// 1 WG = 32 ESIMD HW threads (4 M-threads x 8 N-threads: wn=0..3 compute gate[tn*128..+127], wn=4..7 compute
// up[inter+tn*128..+127]), 256 GRF, 56 KiB SLM for TrellisMad B=2..7 or 32 KiB SLM for SignedI8 B=8 (<= 64 KiB).
// Shares Sa (16 KiB) across both gate and up (halving A global loads and keeping kAPasses=1 / 4 rows per thread);
// SignedI8 (B=8) bypasses sB/sP using hardware-transposed 2D lsc_load_2d, then all B reuse SLM (32 KiB per 64-row
// half) in the epilogue to compute SwiGLU (BF16-rounded parity) + in-register FWHT128 + group-128 INT8 quantization
// directly into (h_q, h_s), eliminating the intermediate BF16 gu_out DRAM round-trip and MoeActHadQuantGroupKernel.
template<int B, bool FAST = false>
struct IqrMoeXmx128GuActEsimdKernel {
    static_assert((B >= 2 && B <= 8) || is_madg_b(B),
                  "IqrMoeXmx128GuActEsimdKernel supports TrellisMad B=2..7, SignedI8 B=8, and TrellisMadG B=10..13");
    static_assert(!FAST || B < 8, "FAST specialization requires TrellisMad B<8");
    static constexpr int BM = 128;
    static constexpr int BN_OUT = 128;  // 128 gate cols + 128 up cols -> 128 output cols (= kBlockK)
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kNThreads = 8; // 0..3 gate, 4..7 up
    static constexpr int kThreads = 32; // 4 M x 8 N
    static constexpr uint32_t kPassRows = 64u;
    static constexpr uint32_t kPassTiles8 = 8u;
    static constexpr uint32_t kSaOff = 0u;
    static constexpr uint32_t kSaBufBytes = static_cast<uint32_t>(BM / 8) * 4u * 256u;  // 16 KiB
    static constexpr uint32_t kSaBytes = (B == 8) ? (2u * kSaBufBytes) : kSaBufBytes;   // double-buffered Sa for B=8
    static constexpr uint32_t kSbOff = kSaOff + kSaBytes;
    static constexpr uint32_t kSbBytes = (B == 8) ? 0u : (16u * 4u * 512u);          // 0 or 32 KiB (gate 16 + up 16)
    static constexpr uint32_t kSpOff = kSbOff + kSbBytes;
    static constexpr uint32_t kSpBytes = (B < 8) ? (static_cast<uint32_t>(kThreads) * 256u) : 0u;  // 8 KiB (TrellisMad) / 0
    static constexpr uint32_t kEpiGateOff = 0u;       // 64 rows x 128 BF16 = 16 KiB (reuses Sa/Sb after K loop)
    static constexpr uint32_t kEpiUpOff = 16384u;     // 64 rows x 128 BF16 = 16 KiB
    static constexpr uint32_t kEpiBytes = 32768u;
    static constexpr uint32_t kLocal = (kSpOff + kSpBytes > kEpiBytes) ? (kSpOff + kSpBytes) : kEpiBytes;  // 56 / 32 KiB
    MoeGuActMmaArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MOE_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) kSaOff;
        (void) kLocal;
#else
        using namespace moe_esimd;
        slm_init<kLocal>();

        const uint32_t n_runs = a.counts[1];
        const uint32_t n_tn = a.inter / static_cast<uint32_t>(BN_OUT);
        const uint32_t gid = static_cast<uint32_t>(ndi.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;
        const int t = static_cast<int>(ndi.get_local_id(0));  // 0..31

        const RunEntry re = a.mma_map[run_idx];
        const uint32_t ngrp_h = a.inter / static_cast<uint32_t>(kBlockK);
        if (re.expert == kTailExpert) {
            const simd<uint32_t, 32> z = 0u;
            for (uint32_t rr = static_cast<uint32_t>(t); rr < re.nrows; rr += static_cast<uint32_t>(kThreads)) {
                const size_t row_abs = static_cast<size_t>(re.rs) + static_cast<size_t>(rr);
                if (a.act_out_bf16 != nullptr) {
                    auto* dst = reinterpret_cast<uint32_t*>(a.act_out_bf16 + row_abs * static_cast<size_t>(a.inter) +
                                                            static_cast<size_t>(tn) * 128u);
                    block_store<uint32_t, 32>(dst, z, properties{alignment<32>});
                    block_store<uint32_t, 32>(dst + 32u, z, properties{alignment<32>});
                } else {
                    block_store<uint32_t, 32>(
                        reinterpret_cast<uint32_t*>(a.h_q + row_abs * static_cast<size_t>(a.inter) +
                                                    static_cast<size_t>(tn) * 128u),
                        z, properties{alignment<32>});
                    a.h_s[row_abs * static_cast<size_t>(ngrp_h) + static_cast<size_t>(tn)] =
                        a.zero_empty_scale ? 0.0f : 1.0f;
                }
            }
            return;
        }
        DevCtx c{};
        if (!resolve_expert_esimd(a.w, static_cast<int32_t>(re.expert), c)) return;

        const int wm = t >> 3;          // 0..3 (16 rows per 64-row pass)
        const int wn = t & 7;           // 0..3 gate, 4..7 up
        const int row_base = wm * 16;
        const uint32_t col0 =
            (wn < 4 ? 0u : a.inter) + tn * static_cast<uint32_t>(BN_OUT) + static_cast<uint32_t>((wn & 3) * 32);
        const uint32_t col1 = col0 + 16u;
        const bool has_p1 = (re.nrows > kPassRows);  // WG-uniform
        const bool m0_live = static_cast<uint32_t>(row_base) < re.nrows;
        const bool m1_live = has_p1 && (kPassRows + static_cast<uint32_t>(row_base) < re.nrows);

        const uint32_t my_r0 = static_cast<uint32_t>(t * 4);
        const bool my_a0_live = (my_r0 < re.nrows);

        auto load_tok4 = [&](uint32_t base_r) SYCL_ESIMD_FUNCTION {
            simd<int32_t, 4> tv = -1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t rr = base_r + static_cast<uint32_t>(j);
                if (rr < re.nrows) {
                    const uint32_t sr = re.rs + rr;
                    if (a.a_sorted) {
                        tv[j] = static_cast<int32_t>(sr);
                    } else {
                        const int32_t sl = a.sorted_slots[sr];
                        tv[j] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                    }
                }
            }
            return tv;
        };
        auto load_tok16 = [&](uint32_t base_r) SYCL_ESIMD_FUNCTION {
            const simd<uint32_t, 16> lane(0u, 1u);
            const simd<uint32_t, 16> rr = simd<uint32_t, 16>(base_r) + lane;
            const simd_mask<16> ok = rr < re.nrows;
            const simd<uint32_t, 16> sr = simd<uint32_t, 16>(re.rs) + rr;
            if (a.a_sorted) {
                simd<int32_t, 16> tv = -1;
                tv.merge(simd<int32_t, 16>(sr), ok);
                return tv;
            }
            const simd<int32_t, 16> sl = gather<int32_t, 16>(a.sorted_slots, sr * 4u, ok, simd<int32_t, 16>(-1));
            const simd_mask<16> valid = ok & (sl >= 0);
            simd<int32_t, 16> tv = -1;
            const simd<uint32_t, 16> q = simd<uint32_t, 16>(sl) / a.tok_div;
            tv.merge(simd<int32_t, 16>(q), valid);
            return tv;
        };
        simd<int32_t, 4> my_tok0 = -1;
        if (my_a0_live) my_tok0 = load_tok4(my_r0);
        const simd<int32_t, 16> m0_tok = m0_live ? load_tok16(static_cast<uint32_t>(row_base)) : simd<int32_t, 16>(-1);
        simd<int32_t, 16> m1_tok = -1;
        if (m1_live) m1_tok = load_tok16(kPassRows + static_cast<uint32_t>(row_base));

        const uint32_t sa_mt0 = static_cast<uint32_t>(t >> 1);  // 0..15 (16 x 8-row tiles)
        const uint32_t sa_sub = static_cast<uint32_t>(t & 1);
        [[maybe_unused]] const int u = t >> 1;             // 0..7 gate, 8..15 up
        [[maybe_unused]] const int u_local = u & 7;        // 0..7 within gate or up
        [[maybe_unused]] const int half_u = t & 1;
        [[maybe_unused]] const uint32_t vl0 = static_cast<uint32_t>(half_u * 16);
        [[maybe_unused]] const uint32_t rt_u = (u >= 8 ? (a.inter / 16u) : 0u) + tn * 8u + static_cast<uint32_t>(u_local);
        [[maybe_unused]] const uint32_t sb_p0_off = kSbOff + static_cast<uint32_t>(u * 4 + half_u * 2) * 512u;
        [[maybe_unused]] const uint32_t sp_my = kSpOff + static_cast<uint32_t>(t) * 256u;
        [[maybe_unused]] const uint32_t sp_src = kSpOff + static_cast<uint32_t>(t >= 2 ? (t - 2) : 0) * 256u;
        // Guard u_local > 0 so u==8 (first up tile) never reads gate u==7's published p from SLM.
        [[maybe_unused]] const bool p_from_slm =
            (B < 8) && (c.run_tiles > 1u) && (u_local > 0) && ((rt_u % c.run_tiles) != 0u);
        [[maybe_unused]] const bool p_ext = (B < 8) && (c.run_tiles > 1u) && !p_from_slm;
        [[maybe_unused]] const uint32_t rp_u =
            ((B < 8 && c.run_tiles > 1u) || is_madg_b(B))
                ? ((rt_u % c.run_tiles == 0u) ? (rt_u + c.run_tiles - 1u) : (rt_u - 1u))
                : 0u;

        [[maybe_unused]] const uint32_t st_mask = FAST ? 0xFFFFu : ((1u << c.state_bits) - 1u);
        [[maybe_unused]] const uint32_t a24 = c.mad_a24;
        [[maybe_unused]] const uint32_t mb = c.mad_b;
        const bool g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool unit_ws =
            FAST ? true : ((c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr));

        simd<float, 128> acc[4][2];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            acc[mi][0] = 0.0f;
            acc[mi][1] = 0.0f;
        }
        [[maybe_unused]] simd<float, 16> ws0 = 1.0f;
        [[maybe_unused]] simd<float, 16> ws1 = 1.0f;
        simd<float, 16> xs0_cur = 0.0f;
        simd<float, 16> xs1_cur = 0.0f;

        const bool act_g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const simd_mask<16> m0_ok = m0_tok >= 0;
        const simd<uint32_t, 16> m0_xs_base = simd<uint32_t, 16>(m0_tok) * xs_ngrp;
        const simd_mask<16> m1_ok = m1_tok >= 0;
        const simd<uint32_t, 16> m1_xs_base = simd<uint32_t, 16>(m1_tok) * xs_ngrp;

        auto issue_a4 = [&](const simd<int32_t, 4>& tv, size_t k0, simd<int, 32> (&raw)[4]) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t tok = tv[j];
                const uint32_t safe_tok = (tok >= 0) ? static_cast<uint32_t>(tok) : 0u;
                raw[j] = block_load<int, 32>(reinterpret_cast<const int*>(
                    a.xq + static_cast<size_t>(safe_tok) * static_cast<size_t>(c.K) + k0));
            }
        };
        auto store_a4_from_raw = [&](uint32_t sa_base, uint32_t mt, const simd<int32_t, 4>& tv,
                                     simd<int, 32> (&raw)[4]) SYCL_ESIMD_FUNCTION {
            simd<int, 32> ap[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (tv[j] < 0) raw[j] = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    ap[p].template select<8, 1>(j * 8) = raw[j].template select<8, 1>(p * 8);
                }
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                slm_block_store<int, 32>(kSaOff + sa_base + (mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_sub * 128u,
                                         ap[p]);
            }
        };

        [[maybe_unused]] RawUnitNoP<(B < 8 ? B : 2)> raw_a{};
        [[maybe_unused]] RawUnitNoP<(B < 8 ? B : 2)> raw_b{};
        [[maybe_unused]] MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> mg_a{};
        [[maybe_unused]] MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> mg_b{};
        [[maybe_unused]] simd<uint32_t, 16> ext_p[4];
        [[maybe_unused]] simd<int, 32> cur_ra0[(B == 8) ? 4 : 1];
        [[maybe_unused]] const auto* w8_u32 = reinterpret_cast<const uint32_t*>(c.w_u32);
        [[maybe_unused]] const unsigned w8_sw = c.K - 1u;
        [[maybe_unused]] const unsigned w8_sh = c.N - 1u;
        if constexpr (B < 8) {
            if (c.nkb > 0u) {
                fetch_unit_nop<B>(c.w_u32, c.nkb, rt_u, 0u, vl0, raw_a);
                if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp_u, 0u, vl0, ext_p);
                publish_p_to_slm<B>(raw_a, sp_my);
            }
            barrier();
        } else if constexpr (is_madg_b(B)) {
            if (c.nkb > 0u) {
                fetch_madg_vec16<madg_g_of(B), madg_k_of(B)>(c.w_u32, c.nkb, rt_u, rp_u, 0u, half_u, mg_a);
            }
        } else if constexpr (B == 8) {
            if (c.nkb > 0u) {
                if (my_a0_live) issue_a4(my_tok0, 0u, cur_ra0);
                const int x_dw = wm * 8;
                exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                    w8_u32, w8_sw, w8_sh, w8_sw, x_dw, static_cast<int>(col0));
                exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                    w8_u32, w8_sw, w8_sh, w8_sw, x_dw, static_cast<int>(col1));
            }
        }

        auto fold_acc64 = [&](const simd<float, 16>& xs16, simd<int, 128>& ci00, simd<int, 128>& ci01,
                              simd<int, 128>& ci10, simd<int, 128>& ci11, simd<float, 128>& a00,
                              simd<float, 128>& a01, simd<float, 128>& a10,
                              simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
            if constexpr (FAST) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const simd<float, 16> s0(xs16[i]);
                    const simd<float, 16> s1(xs16[8 + i]);
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), s0, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), s0, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), s1, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), s1, a11.template select<16, 1>(i * 16));
                }
            } else if (unit_ws) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const simd<float, 16> s0(xs16[i]);
                    const simd<float, 16> s1(xs16[8 + i]);
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), s0, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), s0, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), s1, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), s1, a11.template select<16, 1>(i * 16));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s0 = xs16[i];
                    const float s1 = xs16[8 + i];
                    const simd<float, 16> k00 = ws0 * s0;
                    const simd<float, 16> k01 = ws1 * s0;
                    const simd<float, 16> k10 = ws0 * s1;
                    const simd<float, 16> k11 = ws1 * s1;
                    a00.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci00.template select<16, 1>(i * 16)), k00, a00.template select<16, 1>(i * 16));
                    a01.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci01.template select<16, 1>(i * 16)), k01, a01.template select<16, 1>(i * 16));
                    a10.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci10.template select<16, 1>(i * 16)), k10, a10.template select<16, 1>(i * 16));
                    a11.template select<16, 1>(i * 16) = exp::fma<float, 16>(
                        simd<float, 16>(ci11.template select<16, 1>(i * 16)), k11, a11.template select<16, 1>(i * 16));
                }
            }
        };

        [[maybe_unused]] auto load_sb_tile = [&](uint32_t nb, int p) SYCL_ESIMD_FUNCTION {
            return slm_block_load<int, 128>(kSbOff + (nb * 4u + static_cast<uint32_t>(p)) * 512u);
        };
        [[maybe_unused]] auto run_pass64_slm = [&](int pass_idx, const simd<float, 16>& xs16, simd<float, 128>& a00,
                                  simd<float, 128>& a01, simd<float, 128>& a10,
                                  simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
            simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
            const uint32_t mt0 = static_cast<uint32_t>(pass_idx * 8 + wm * 2);
            const uint32_t mt1 = mt0 + 1u;
            const uint32_t nb0 = static_cast<uint32_t>(wn * 2);
            const uint32_t nb1 = nb0 + 1u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const simd<int, 128> b0 = load_sb_tile(nb0, p);
                const simd<int, 128> b1 = load_sb_tile(nb1, p);
                const simd<int, 64> m0 = slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m1 = slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                ci00 = dpas8(ci00, b0, m0);
                ci01 = dpas8(ci01, b1, m0);
                ci10 = dpas8(ci10, b0, m1);
                ci11 = dpas8(ci11, b1, m1);
            }
            fold_acc64(xs16, ci00, ci01, ci10, ci11, a00, a01, a10, a11);
        };
        [[maybe_unused]] auto run_pass128_slm = [&](const simd<float, 16>& xs_lo, const simd<float, 16>& xs_hi,
                                   simd<float, 128>& a00, simd<float, 128>& a01, simd<float, 128>& a10,
                                   simd<float, 128>& a11, simd<float, 128>& a20, simd<float, 128>& a21,
                                   simd<float, 128>& a30, simd<float, 128>& a31) SYCL_ESIMD_FUNCTION {
            simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
            simd<int, 128> ci20 = 0, ci21 = 0, ci30 = 0, ci31 = 0;
            const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
            const uint32_t mt1 = mt0 + 1u;
            const uint32_t nb0 = static_cast<uint32_t>(wn * 2);
            const uint32_t nb1 = nb0 + 1u;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const simd<int, 128> b0 = load_sb_tile(nb0, p);
                const simd<int, 128> b1 = load_sb_tile(nb1, p);
                const simd<int, 64> m0 = slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m1 = slm_block_load<int, 64>(kSaOff + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                ci00 = dpas8(ci00, b0, m0);
                ci01 = dpas8(ci01, b1, m0);
                ci10 = dpas8(ci10, b0, m1);
                ci11 = dpas8(ci11, b1, m1);
                const simd<int, 64> m2 =
                    slm_block_load<int, 64>(kSaOff + ((8u + mt0) * 4u + static_cast<uint32_t>(p)) * 256u);
                const simd<int, 64> m3 =
                    slm_block_load<int, 64>(kSaOff + ((8u + mt1) * 4u + static_cast<uint32_t>(p)) * 256u);
                ci20 = dpas8(ci20, b0, m2);
                ci21 = dpas8(ci21, b1, m2);
                ci30 = dpas8(ci30, b0, m3);
                ci31 = dpas8(ci31, b1, m3);
            }
            fold_acc64(xs_lo, ci00, ci01, ci10, ci11, a00, a01, a10, a11);
            fold_acc64(xs_hi, ci20, ci21, ci30, ci31, a20, a21, a30, a31);
        };

        auto step_kb = [&](uint32_t kb, RawUnitNoP<(B < 8 ? B : 2)>& cur_r, RawUnitNoP<(B < 8 ? B : 2)>& nxt_r,
                           MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)>& cur_mg,
                           MadgRawVec16<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)>& nxt_mg)
                           SYCL_ESIMD_FUNCTION {
            [[maybe_unused]] const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            if constexpr (B < 8) {
                RawUnitVec16<B> rv = unpack_unit_nop<B>(cur_r, p_from_slm, p_ext, sp_src, ext_p);
                if (kb + 1u < c.nkb) {
                    fetch_unit_nop<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, nxt_r);
                    if (p_ext) fetch_p_only<B>(c.w_u32, c.nkb, rp_u, kb + 1u, vl0, ext_p);
                }
                simd<int, 32> ra0[4];
                issue_a4(my_tok0, k0, ra0);
                decode_trellis_vec_to_sb<B, FAST>(rv, st_mask, a24, mb, sb_p0_off);
                store_a4_from_raw(0u, sa_mt0, my_tok0, ra0);
            } else if constexpr (is_madg_b(B)) {
                if (kb + 1u < c.nkb) {
                    fetch_madg_vec16<madg_g_of(B), madg_k_of(B)>(c.w_u32, c.nkb, rt_u, rp_u, kb + 1u, half_u, nxt_mg);
                }
                simd<int, 32> ra0[4];
                issue_a4(my_tok0, k0, ra0);
                decode_madg_vec_to_sb<madg_g_of(B), madg_k_of(B)>(cur_mg, c, sb_p0_off);
                store_a4_from_raw(0u, sa_mt0, my_tok0, ra0);
            } else {
                const uint32_t sa_base = (kb & 1u) * kSaBufBytes;
                if (my_a0_live) store_a4_from_raw(sa_base, sa_mt0, my_tok0, cur_ra0);
            }
            barrier();

            if (FAST || !g256 || (kb & 1u) == 0u) {
                const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
                if (FAST || m0_live) {
                    xs0_cur = gather<float, 16>(a.xs, (m0_xs_base + xs_g) * 4u, m0_ok, simd<float, 16>(0.0f));
                }
                if (has_p1 && (FAST || m1_live)) {
                    xs1_cur = gather<float, 16>(a.xs, (m1_xs_base + xs_g) * 4u, m1_ok, simd<float, 16>(0.0f));
                }
                if constexpr (!FAST) {
                    if (!unit_ws) {
                        ws0 = eval_fold_scale_vec16(c, col0, kb, g256);
                        ws1 = eval_fold_scale_vec16(c, col1, kb, g256);
                    }
                }
            }
            if constexpr (B != 8) {
                if constexpr (B <= 5) {
                    if (FAST || m0_live) {
                        if (m1_live) {
                            run_pass128_slm(xs0_cur, xs1_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1], acc[2][0],
                                            acc[2][1], acc[3][0], acc[3][1]);
                        } else {
                            run_pass64_slm(0, xs0_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                        }
                    }
                } else {
                    if (FAST || m0_live) {
                        run_pass64_slm(0, xs0_cur, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                    }
                    if (m1_live) {
                        run_pass64_slm(1, xs1_cur, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                    }
                }
            } else {
                if (kb + 1u < c.nkb) {
                    const size_t k_nxt = static_cast<size_t>(kb + 1u) * kBlockK;
                    if (my_a0_live) issue_a4(my_tok0, k_nxt, cur_ra0);
                    const int x_nxt = static_cast<int>((kb + 1u) * 32u + static_cast<uint32_t>(wm * 8));
                    exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                        w8_u32, w8_sw, w8_sh, w8_sw, x_nxt, static_cast<int>(col0));
                    exp::lsc_prefetch_2d<uint32_t, 8, 16, 1, exp::cache_hint::cached, exp::cache_hint::cached>(
                        w8_u32, w8_sw, w8_sh, w8_sw, x_nxt, static_cast<int>(col1));
                }
                if (m0_live) {
                    const uint32_t sa_base = (kb & 1u) * kSaBufBytes;
                    simd<int, 128> ci00 = 0, ci01 = 0, ci10 = 0, ci11 = 0;
                    simd<int, 128> ci20 = 0, ci21 = 0, ci30 = 0, ci31 = 0;
                    const uint32_t mt0 = static_cast<uint32_t>(wm * 2);
                    const uint32_t mt1 = mt0 + 1u;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int x_dw = static_cast<int>(kb * 32u + static_cast<uint32_t>(p * 8));
                        simd<uint32_t, 128> b0u =
                            exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                             exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw,
                                                                      static_cast<int>(col0));
                        simd<uint32_t, 128> b1u =
                            exp::lsc_load_2d<uint32_t, 8, 16, 1, true, false, exp::cache_hint::cached,
                                             exp::cache_hint::cached>(w8_u32, w8_sw, w8_sh, w8_sw, x_dw,
                                                                      static_cast<int>(col1));
                        const simd<int, 128> b0 = b0u.template bit_cast_view<int>();
                        const simd<int, 128> b1 = b1u.template bit_cast_view<int>();
                        const simd<int, 64> m0 =
                            slm_block_load<int, 64>(kSaOff + sa_base + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                        const simd<int, 64> m1 =
                            slm_block_load<int, 64>(kSaOff + sa_base + (mt1 * 4u + static_cast<uint32_t>(p)) * 256u);
                        ci00 = dpas8(ci00, b0, m0);
                        ci01 = dpas8(ci01, b1, m0);
                        ci10 = dpas8(ci10, b0, m1);
                        ci11 = dpas8(ci11, b1, m1);
                        if (m1_live) {
                            const simd<int, 64> m2 = slm_block_load<int, 64>(
                                kSaOff + sa_base + ((kPassTiles8 + mt0) * 4u + static_cast<uint32_t>(p)) * 256u);
                            const simd<int, 64> m3 = slm_block_load<int, 64>(
                                kSaOff + sa_base + ((kPassTiles8 + mt1) * 4u + static_cast<uint32_t>(p)) * 256u);
                            ci20 = dpas8(ci20, b0, m2);
                            ci21 = dpas8(ci21, b1, m2);
                            ci30 = dpas8(ci30, b0, m3);
                            ci31 = dpas8(ci31, b1, m3);
                        }
                    }
                    fold_acc64(xs0_cur, ci00, ci01, ci10, ci11, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
                    if (m1_live) {
                        fold_acc64(xs1_cur, ci20, ci21, ci30, ci31, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                    }
                }
            }
            if constexpr (B != 8) {
                if (kb + 1u < c.nkb) {
                    if constexpr (B < 8) publish_p_to_slm<B>(nxt_r, sp_my);
                    barrier();
                }
            }
        };

        if constexpr (B < 8 || is_madg_b(B)) {
            for (uint32_t kb = 0u; kb < c.nkb; kb += 2u) {
                step_kb(kb, raw_a, raw_b, mg_a, mg_b);
                if (kb + 1u < c.nkb) step_kb(kb + 1u, raw_b, raw_a, mg_b, mg_a);
            }
        } else {
            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                step_kb(kb, raw_a, raw_b, mg_a, mg_b);
            }
        }

        // ---- Fused epilogue: rescale -> BF16 round -> SLM exchange -> SwiGLU -> BF16 round -> FWHT128 -> INT8 ----
        // Barrier before reusing Sa/Sb as epilogue staging so every thread finished its final K-step SLM reads.
        barrier();
        const simd<float, 16> rsc0 =
            FAST ? block_load<float, 16>(static_cast<const float*>(c.scale) + col0)
                 : eval_row_scale_vec16(c, col0, g256);
        const simd<float, 16> rsc1 =
            FAST ? block_load<float, 16>(static_cast<const float*>(c.scale) + col1)
                 : eval_row_scale_vec16(c, col1, g256);
        const uint32_t epi_base = (wn < 4) ? kEpiGateOff : kEpiUpOff;
        const uint32_t epi_col_off = static_cast<uint32_t>(wn & 3) * 64u;

        auto run_epi_pass64 = [&](uint32_t pass_row0, const simd<int32_t, 16>& tok16, simd<float, 128>& a00,
                                  simd<float, 128>& a01, simd<float, 128>& a10,
                                  simd<float, 128>& a11) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r0_loc = static_cast<uint32_t>(row_base + i);
                if (pass_row0 + r0_loc < re.nrows) {
                    const bool valid0 = (tok16[i] >= 0);
                    const simd<float, 16> v0 =
                        valid0 ? (a00.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                    const simd<float, 16> v1 =
                        valid0 ? (a01.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                    simd<uint16_t, 32> h32;
                    h32.template select<16, 1>(0) = bf16_from_f32_16(v0);
                    h32.template select<16, 1>(16) = bf16_from_f32_16(v1);
                    slm_block_store<uint32_t, 16>(epi_base + r0_loc * 256u + epi_col_off,
                                                  h32.template bit_cast_view<uint32_t>());
                }
                const uint32_t r1_loc = static_cast<uint32_t>(row_base + 8 + i);
                if (pass_row0 + r1_loc < re.nrows) {
                    const bool valid1 = (tok16[8 + i] >= 0);
                    const simd<float, 16> v0 =
                        valid1 ? (a10.template select<16, 1>(i * 16) * rsc0) : simd<float, 16>(0.0f);
                    const simd<float, 16> v1 =
                        valid1 ? (a11.template select<16, 1>(i * 16) * rsc1) : simd<float, 16>(0.0f);
                    simd<uint16_t, 32> h32;
                    h32.template select<16, 1>(0) = bf16_from_f32_16(v0);
                    h32.template select<16, 1>(16) = bf16_from_f32_16(v1);
                    slm_block_store<uint32_t, 16>(epi_base + r1_loc * 256u + epi_col_off,
                                                  h32.template bit_cast_view<uint32_t>());
                }
            }
            barrier();
            // All 32 threads transform 2 rows each (64 rows total), 128 cols in registers with zero extra barriers.
            const bool swiglu_bf16_only = (a.act_out_bf16 != nullptr);
            simd<float, 128> sm_v(1.0f);
            if (!swiglu_bf16_only && a.act_rotated && a.xform_smooth_inv != nullptr) {
                sm_v.template select<64, 1>(0) =
                    block_load<float, 64>(a.xform_smooth_inv + static_cast<size_t>(tn) * 128u);
                sm_v.template select<64, 1>(64) =
                    block_load<float, 64>(a.xform_smooth_inv + static_cast<size_t>(tn) * 128u + 64u);
            }
            simd<uint32_t, 128> sign_xor(0u);
            if (!swiglu_bf16_only && a.act_rotated && a.xform_sign != nullptr) {
                const auto* sp32 = reinterpret_cast<const uint32_t*>(a.xform_sign + static_cast<size_t>(tn) * 16u);
                const simd<uint32_t, 32> bit_pos(0u, 1u);
#pragma unroll
                for (int q32 = 0; q32 < 4; ++q32) {
                    const uint32_t w32 = sp32[q32];
                    const simd<uint32_t, 32> bits = (simd<uint32_t, 32>(w32) >> bit_pos) & 1u;
                    sign_xor.template select<32, 1>(q32 * 32) = bits << 31u;
                }
            }
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const uint32_t r_loc = static_cast<uint32_t>(t * 2 + ri);
                const uint32_t rr = pass_row0 + r_loc;
                if (rr < re.nrows) {
                    const size_t row_abs = static_cast<size_t>(re.rs) + static_cast<size_t>(rr);
                    if (swiglu_bf16_only) {
                        auto* dst = reinterpret_cast<uint32_t*>(a.act_out_bf16 + row_abs * static_cast<size_t>(a.inter) +
                                                                static_cast<size_t>(tn) * 128u);
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const uint32_t off = r_loc * 256u + static_cast<uint32_t>(half) * 128u;
                            simd<uint32_t, 32> g32 = slm_block_load<uint32_t, 32>(kEpiGateOff + off);
                            simd<uint32_t, 32> u32 = slm_block_load<uint32_t, 32>(kEpiUpOff + off);
                            simd<uint16_t, 64> g16 = g32.template bit_cast_view<uint16_t>();
                            simd<uint16_t, 64> u16 = u32.template bit_cast_view<uint16_t>();
                            simd<uint32_t, 64> gf_u = simd<uint32_t, 64>(g16) << 16u;
                            simd<uint32_t, 64> uf_u = simd<uint32_t, 64>(u16) << 16u;
                            simd<float, 64> gv = gf_u.template bit_cast_view<float>();
                            simd<float, 64> uv = uf_u.template bit_cast_view<float>();
                            simd<float, 64> sw = (gv / (1.0f + sycl::ext::intel::esimd::exp(-gv))) * uv;
                            simd<uint32_t, 64> su = sw.template bit_cast_view<uint32_t>();
                            const simd_mask<64> is_nan = (su & 0x7FFFFFFFu) > 0x7F800000u;
                            simd<uint32_t, 64> sr = (su + ((su >> 16u) & 1u) + 0x7FFFu) >> 16u;
                            sr.merge((su >> 16u) | 64u, is_nan);
                            simd<uint16_t, 64> hb = sr;
                            block_store<uint32_t, 32>(dst + static_cast<size_t>(half) * 32u,
                                                      hb.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                        }
                    } else {
                        simd<float, 128> v;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const uint32_t off = r_loc * 256u + static_cast<uint32_t>(half) * 128u;
                            simd<uint32_t, 32> g32 = slm_block_load<uint32_t, 32>(kEpiGateOff + off);
                            simd<uint32_t, 32> u32 = slm_block_load<uint32_t, 32>(kEpiUpOff + off);
                            simd<uint16_t, 64> g16 = g32.template bit_cast_view<uint16_t>();
                            simd<uint16_t, 64> u16 = u32.template bit_cast_view<uint16_t>();
                            simd<uint32_t, 64> gf_u = simd<uint32_t, 64>(g16) << 16u;
                            simd<uint32_t, 64> uf_u = simd<uint32_t, 64>(u16) << 16u;
                            simd<float, 64> gv = gf_u.template bit_cast_view<float>();
                            simd<float, 64> uv = uf_u.template bit_cast_view<float>();
                            simd<float, 64> sw =
                                (gv / (1.0f + sycl::ext::intel::esimd::exp(-gv))) * uv;
                            // Match MoeActHadQuantGroupKernel<BF16_IN=true> BF16 intermediate rounding
                            simd<uint32_t, 64> su = sw.template bit_cast_view<uint32_t>();
                            const simd_mask<64> is_nan = (su & 0x7FFFFFFFu) > 0x7F800000u;
                            simd<uint32_t, 64> sr = (su + ((su >> 16u) & 1u) + 0x7FFFu) & 0xFFFF0000u;
                            sr.merge(su | 0x00400000u, is_nan);
                            v.template select<64, 1>(half * 64) = sr.template bit_cast_view<float>();
                        }
                        if (a.act_rotated) {
                            if (a.xform_smooth_inv != nullptr) v = v * sm_v;
                            if (a.xform_sign != nullptr) {
                                simd<uint32_t, 128> vu = v.template bit_cast_view<uint32_t>() ^ sign_xor;
                                v = vu.template bit_cast_view<float>();
                            }
                            fwht128_esimd(v);
                            if (a.act_scale != 1.0f) v = v * a.act_scale;
                        }
                        const float amax = hmax<float>(abs(v));
                        const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (a.zero_empty_scale ? 0.0f : 1.0f);
                        const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                        simd<float, 128> qf = max(min(rnde<float>(v * inv), simd<float, 128>(127.0f)),
                                                  simd<float, 128>(-127.0f));
                        simd<int32_t, 128> qi32 = qf;
                        simd<int8_t, 128> q8 = qi32;
                        block_store<uint32_t, 32>(
                            reinterpret_cast<uint32_t*>(a.h_q + row_abs * static_cast<size_t>(a.inter) +
                                                        static_cast<size_t>(tn) * 128u),
                            q8.template bit_cast_view<uint32_t>(), properties{alignment<32>});
                        a.h_s[row_abs * static_cast<size_t>(ngrp_h) + static_cast<size_t>(tn)] = sc;
                    }
                }
            }
        };

        run_epi_pass64(0u, m0_tok, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
        if (has_p1) {
            barrier();
            run_epi_pass64(kPassRows, m1_tok, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
        }
#endif
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
};

// ---- 4a-xe1-esimd. Intel Xe1 (SIMD8 XMX, 128-GRF, 1D LSC only) Grouped MoE ESIMD Kernels ----
// Uses 8-lane Trellis decoding (4 quarters per 16-col unit) and 64B-aligned 1D LSC SignedI8 staging with direct
// 8x32 VNNI SLM scatter, single RawUnitNoP8 buffer (dead during dpas), and 0 B GRF spill across B=2..8.
template<int B, int BM_, int BN_, bool FAST = false>
struct IqrMoeXmx8EsimdKernel {
    static constexpr int BM = BM_;
    static constexpr int BN = BN_;
    static_assert((BM == 16 && BN == 64) || (BM == 32 && BN == 64) || (BM == 64 && BN == 128),
                  "IqrMoeXmx8EsimdKernel supports (16,64), (32,64), or (64,128)");
    static_assert(!FAST || B < 8, "FAST specialization requires TrellisMad B<8");
    static constexpr int BK = kBlockK;  // 128
    static constexpr int kNUnits = BN / 16;             // 4 (BN=64) or 8 (BN=128)
    static constexpr int kThreads = kNUnits * 4;        // 16 (BN=64) or 32 (BN=128)
    static constexpr int kNThreads = 8;                 // 8 N-threads (8 cols each at BN=64, 16 cols each at BN=128)
    static constexpr int kMThreads = kThreads / 8;      // 2 (BM=16/32) or 4 (BM=64)
    static constexpr int MT = (BM / kMThreads) / 8;     // 1 (BM=16) or 2 (BM=32/64)
    static constexpr int NT = (BN / kNThreads) / 8;     // 1 (BN=64) or 2 (BN=128)
    static constexpr int kARows = BM / kThreads;        // 1 (BM=16) or 2 (BM=32/64)
    static constexpr uint32_t kSaOff = 0u;
    static constexpr uint32_t kSaBytes = static_cast<uint32_t>(BM / 8) * 4u * 256u;  // 2 / 4 / 8 KiB
    static constexpr uint32_t kSbOff = kSaOff + kSaBytes;
    static constexpr uint32_t kSbBytes = static_cast<uint32_t>(BN / 8) * 4u * 256u;  // 8 / 16 KiB
    static constexpr uint32_t kSpOff = kSbOff + kSbBytes;
    static constexpr uint32_t kSpBytes = (B == 8) ? 0u : (static_cast<uint32_t>(kThreads) * 128u);  // 0 / 2 / 4 KiB
    static constexpr uint32_t kXsOff = kSpOff + kSpBytes;
    static constexpr int kXsChunk = 8;
    static constexpr uint32_t kXsRowBytes = static_cast<uint32_t>(BM) * 4u;  // 64 / 128 / 256 B
    static constexpr uint32_t kXsBytes = static_cast<uint32_t>(kXsChunk) * kXsRowBytes;
    static constexpr uint32_t kWsOff = kXsOff + kXsBytes;
    static constexpr int kWsChunk = 8;
    static constexpr uint32_t kWsRowBytes = static_cast<uint32_t>(BN) * 2u;  // 128 / 256 B
    static constexpr uint32_t kWsBytes = (B == 8) ? (static_cast<uint32_t>(kWsChunk) * kWsRowBytes) : 0u;
    static constexpr uint32_t kLocal = kWsOff + kWsBytes;  // <= 30 KiB (< 32 KiB -> 2..4 WGs/Xe-core)
    MoeMmaArgs a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
#if !IQR_MOE_ESIMD_BODY
        (void) ndi;
        (void) a;
        (void) kSaOff;
        (void) kLocal;
#else
        using namespace moe_esimd;
        slm_init<kLocal>();

        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(ndi.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;
        const int t = static_cast<int>(ndi.get_local_id(0));  // 0..kThreads-1

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            if constexpr (FAST) {
                const uint32_t col0 = tn * static_cast<uint32_t>(BN);
                const simd<uint32_t, 8> z = 0u;
                for (uint32_t rr = static_cast<uint32_t>(t); rr < re.nrows; rr += static_cast<uint32_t>(kThreads)) {
                    const size_t row_off = static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + col0;
#pragma unroll
                    for (uint32_t cc = 0u; cc < static_cast<uint32_t>(BN); cc += 16u) {
                        block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(a.y_bf16 + row_off + cc), z,
                                                 properties{alignment<16>});
                    }
                }
            } else {
                const uint32_t col0 = tn * static_cast<uint32_t>(BN);
                const uint32_t cols = (col0 + static_cast<uint32_t>(BN) <= a.w.N) ? static_cast<uint32_t>(BN) : (a.w.N - col0);
                const bool aligned_y = ((a.ldy & 7) == 0) &&
                                       (a.y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(a.y_bf16) & 15u) == 0u)
                                                            : ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u));
                const simd<float, 8> zf = 0.0f;
                for (uint32_t rr = static_cast<uint32_t>(t); rr < re.nrows; rr += static_cast<uint32_t>(kThreads)) {
                    for (uint32_t cc = 0u; cc < cols; cc += 8u) {
                        store_row8_xe1(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, col0 + cc, a.w.N, aligned_y, zf);
                    }
                }
            }
            return;
        }
        DevCtx c{};
        if (!resolve_expert_esimd(a.w, static_cast<int32_t>(re.expert), c)) return;

        const int wm = t >> 3;  // 0..kMThreads-1
        const int wn = t & 7;   // 0..7
        const int row_base = wm * (MT * 8);
        const uint32_t col0 = tn * static_cast<uint32_t>(BN) + static_cast<uint32_t>(wn * NT * 8);
        [[maybe_unused]] const uint32_t col1 = col0 + 8u;
        const bool n0_live = FAST ? true : (col0 < c.N);
        const bool m_live = static_cast<uint32_t>(row_base) < re.nrows;

        auto load_tok_one = [&](uint32_t rr) SYCL_ESIMD_FUNCTION -> int32_t {
            if (rr >= re.nrows) return -1;
            const uint32_t sr = re.rs + rr;
            if (a.a_sorted) return static_cast<int32_t>(sr);
            const int32_t sl = a.sorted_slots[sr];
            return (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
        };

        [[maybe_unused]] int32_t my_tok_s = -1;
        [[maybe_unused]] simd<int32_t, 2> my_tok2 = -1;
        if constexpr (kARows == 1) {
            my_tok_s = load_tok_one(static_cast<uint32_t>(t));
        } else {
            my_tok2[0] = load_tok_one(static_cast<uint32_t>(t * 2));
            my_tok2[1] = load_tok_one(static_cast<uint32_t>(t * 2 + 1));
        }

        constexpr int kMVec = MT * 8;
        simd<int32_t, kMVec> m_tok = -1;
        if (m_live) {
            const simd<uint32_t, kMVec> lane(0u, 1u);
            const simd<uint32_t, kMVec> rr = simd<uint32_t, kMVec>(static_cast<uint32_t>(row_base)) + lane;
            const simd_mask<kMVec> ok = rr < re.nrows;
            const simd<uint32_t, kMVec> sr = simd<uint32_t, kMVec>(re.rs) + rr;
            if (a.a_sorted) {
                m_tok.merge(simd<int32_t, kMVec>(sr), ok);
            } else {
                const simd<int32_t, kMVec> sl =
                    gather<int32_t, kMVec>(a.sorted_slots, sr * 4u, ok, simd<int32_t, kMVec>(-1));
                const simd_mask<kMVec> valid = ok & (sl >= 0);
                const simd<uint32_t, kMVec> q = simd<uint32_t, kMVec>(sl) / a.tok_div;
                m_tok.merge(simd<int32_t, kMVec>(q), valid);
            }
        }

        const uint32_t sa_mt = static_cast<uint32_t>(kARows == 1 ? (t >> 3) : (t >> 2));
        const uint32_t sa_sub = static_cast<uint32_t>(kARows == 1 ? (t & 7) : (t & 3));
        const int u = t >> 2;          // 0..kNUnits-1
        const int q_u = t & 3;         // 0..3 (quarter of 32 virtual lanes = 1 p-subblock)
        [[maybe_unused]] const uint32_t vl0 = static_cast<uint32_t>(q_u * 8);
        [[maybe_unused]] const uint32_t rt_u = tn * static_cast<uint32_t>(kNUnits) + static_cast<uint32_t>(u);
        [[maybe_unused]] const bool u_live = FAST ? true : (rt_u * 16u < c.N);
        [[maybe_unused]] const uint32_t sb_lo_off = kSbOff + static_cast<uint32_t>((u * 2) * 4 + q_u) * 256u;
        [[maybe_unused]] const uint32_t sb_hi_off = kSbOff + static_cast<uint32_t>((u * 2 + 1) * 4 + q_u) * 256u;
        [[maybe_unused]] const uint32_t sp_my = kSpOff + static_cast<uint32_t>(t) * 128u;
        [[maybe_unused]] const uint32_t sp_src = kSpOff + static_cast<uint32_t>(t >= 4 ? (t - 4) : 0) * 128u;
        [[maybe_unused]] const bool p_from_slm =
            (B < 8) && (c.run_tiles > 1u) && (u > 0) && ((rt_u % c.run_tiles) != 0u);
        [[maybe_unused]] const bool p_ext = (B < 8) && (c.run_tiles > 1u) && !p_from_slm;
        [[maybe_unused]] const uint32_t rp_u =
            ((B < 8 && c.run_tiles > 1u) || is_madg_b(B))
                ? ((rt_u % c.run_tiles == 0u) ? (rt_u + c.run_tiles - 1u) : (rt_u - 1u))
                : 0u;

        // SignedI8 B-load mapping: u = 16-col unit, half_n = 8-col half, half_k = p={0,1} or {2,3}
        [[maybe_unused]] const uint32_t i8_nb = static_cast<uint32_t>(u * 2 + ((t >> 1) & 1));
        [[maybe_unused]] const uint32_t i8_half_k = static_cast<uint32_t>(t & 1);
        [[maybe_unused]] const uint32_t i8_r0 = tn * static_cast<uint32_t>(BN) + i8_nb * 8u;
        [[maybe_unused]] const uint32_t i8_sb_off = kSbOff + (i8_nb * 4u + i8_half_k * 2u) * 256u;
        [[maybe_unused]] const auto* w8_u32 = reinterpret_cast<const uint32_t*>(c.w_u32);

        const uint32_t st_mask = FAST ? 0xFFFFu : ((1u << c.state_bits) - 1u);
        const uint32_t a24 = c.mad_a24;
        const uint32_t mb = c.mad_b;
        const bool g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool unit_ws =
            FAST ? true : ((c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr));

        simd<float, 64> acc[MT][NT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) acc[mi][ni] = 0.0f;
        }
        [[maybe_unused]] simd<float, 8> ws0 = 1.0f;
        [[maybe_unused]] simd<float, 8> ws1 = 1.0f;
        simd<float, kMVec> xs_cur = 0.0f;

        const bool act_g256 = !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
        const uint32_t xs_ngrp = act_g256 ? (c.nkb >> 1) : c.nkb;
        const bool xs_blk_ok =
            ((xs_ngrp & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(a.xs) & 15u) == 0u);
        const simd<uint32_t, kXsChunk> xs_sc_off =
            simd<uint32_t, kXsChunk>(kXsOff + static_cast<uint32_t>(t * kARows) * 4u) +
            simd<uint32_t, kXsChunk>(0u, kXsRowBytes);

        [[maybe_unused]] const bool use_sws_bf16 =
            (B == 8) && !FAST && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
            (c.kind == static_cast<uint32_t>(Kind::SignedI8));
        [[maybe_unused]] const bool use_sws_g256 = (B == 8) && g256;
        [[maybe_unused]] const uint32_t ws_r0 = tn * static_cast<uint32_t>(BN) + static_cast<uint32_t>(t) * 4u;
        [[maybe_unused]] const bool ws_bf16_blk_ok =
            use_sws_bf16 && ((c.nkb & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(c.scale) & 15u) == 0u);
        [[maybe_unused]] const simd<uint32_t, kWsChunk> ws_sc_off =
            simd<uint32_t, kWsChunk>(kWsOff + static_cast<uint32_t>(t) * 8u) +
            simd<uint32_t, kWsChunk>(0u, kWsRowBytes);

        [[maybe_unused]] RawUnitNoP8<(B < 8 ? B : 2)> cur_r{};
        if constexpr (B < 8) {
            if (u_live && c.nkb > 0u) {
                fetch_unit_nop8<B>(c.w_u32, c.nkb, rt_u, 0u, vl0, cur_r);
                publish_p_to_slm8<B>(cur_r, sp_my);
            }
            barrier();
        }

        const uint32_t mt0 = static_cast<uint32_t>(wm * MT);
        const uint32_t nb0 = static_cast<uint32_t>(wn * NT);

        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            // Issue A global loads first so they overlap B decode / load latency.
            [[maybe_unused]] simd<int, 32> raw_a0 = 0;
            [[maybe_unused]] simd<int, 32> raw_a1 = 0;
            if constexpr (kARows == 1) {
                if (my_tok_s >= 0) {
                    raw_a0 = block_load<int, 32>(
                        reinterpret_cast<const int*>(
                            a.xq + static_cast<size_t>(my_tok_s) * static_cast<size_t>(c.K) + k0),
                        properties{alignment<16>});
                }
            } else {
                if (my_tok2[0] >= 0) {
                    raw_a0 = block_load<int, 32>(
                        reinterpret_cast<const int*>(
                            a.xq + static_cast<size_t>(my_tok2[0]) * static_cast<size_t>(c.K) + k0),
                        properties{alignment<16>});
                }
                if (my_tok2[1] >= 0) {
                    raw_a1 = block_load<int, 32>(
                        reinterpret_cast<const int*>(
                            a.xq + static_cast<size_t>(my_tok2[1]) * static_cast<size_t>(c.K) + k0),
                        properties{alignment<16>});
                }
            }

            const uint32_t xs_g = act_g256 ? (kb >> 1) : kb;
            const bool load_xs_chunk =
                (!act_g256 || (kb & 1u) == 0u) && ((xs_g & static_cast<uint32_t>(kXsChunk - 1)) == 0u);
            if (load_xs_chunk) {
                if constexpr (kARows == 1) {
                    simd<float, kXsChunk> xv = 0.0f;
                    if (my_tok_s >= 0) {
                        const size_t base = static_cast<size_t>(my_tok_s) * static_cast<size_t>(xs_ngrp) + xs_g;
                        if (xs_blk_ok && xs_g + static_cast<uint32_t>(kXsChunk) <= xs_ngrp) {
                            xv = block_load<float, kXsChunk>(a.xs + base, properties{alignment<16>});
                        } else {
                            const uint32_t rem_g = (xs_g < xs_ngrp) ? (xs_ngrp - xs_g) : 0u;
                            const int lim = static_cast<int>(
                                (rem_g < static_cast<uint32_t>(kXsChunk)) ? rem_g : static_cast<uint32_t>(kXsChunk));
                            for (int j = 0; j < lim; ++j) xv[j] = a.xs[base + static_cast<size_t>(j)];
                        }
                    }
                    exp::lsc_slm_scatter<float, 1>(xs_sc_off, xv);
                } else {
                    simd<float, 2 * kXsChunk> xpair = 0.0f;
                    const bool full_blk = xs_blk_ok && (xs_g + static_cast<uint32_t>(kXsChunk) <= xs_ngrp);
                    const uint32_t rem_g = (xs_g < xs_ngrp) ? (xs_ngrp - xs_g) : 0u;
                    const int lim = static_cast<int>(
                        (rem_g < static_cast<uint32_t>(kXsChunk)) ? rem_g : static_cast<uint32_t>(kXsChunk));
                    if (my_tok2[0] >= 0) {
                        const size_t b0 = static_cast<size_t>(my_tok2[0]) * static_cast<size_t>(xs_ngrp) + xs_g;
                        if (full_blk) {
                            xpair.template select<kXsChunk, 1>(0) =
                                block_load<float, kXsChunk>(a.xs + b0, properties{alignment<16>});
                        } else {
                            for (int j = 0; j < lim; ++j) xpair[j] = a.xs[b0 + static_cast<size_t>(j)];
                        }
                    }
                    if (my_tok2[1] >= 0) {
                        const size_t b1 = static_cast<size_t>(my_tok2[1]) * static_cast<size_t>(xs_ngrp) + xs_g;
                        if (full_blk) {
                            xpair.template select<kXsChunk, 1>(kXsChunk) =
                                block_load<float, kXsChunk>(a.xs + b1, properties{alignment<16>});
                        } else {
                            for (int j = 0; j < lim; ++j) xpair[kXsChunk + j] = a.xs[b1 + static_cast<size_t>(j)];
                        }
                    }
                    exp::lsc_slm_scatter<float, 2>(xs_sc_off, xpair);
                }
            }

            if constexpr (B == 8) {
                if (use_sws_bf16 && ((kb & 7u) == 0u)) {
                    const auto* s16 = static_cast<const uint16_t*>(c.scale);
                    simd<uint16_t, 8> s[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) s[j] = 0u;
                    if (ws_bf16_blk_ok && kb + 8u <= c.nkb && ws_r0 + 4u <= c.N) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const size_t off = static_cast<size_t>(ws_r0 + static_cast<uint32_t>(j)) *
                                                   static_cast<size_t>(c.nkb) +
                                               static_cast<size_t>(kb);
                            simd<uint32_t, 4> u = block_load<uint32_t, 4>(
                                reinterpret_cast<const uint32_t*>(s16 + off), properties{alignment<16>});
                            s[j] = u.template bit_cast_view<uint16_t>();
                        }
                    } else {
                        const int lim = static_cast<int>((c.nkb - kb < 8u) ? (c.nkb - kb) : 8u);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t rr = ws_r0 + static_cast<uint32_t>(j);
                            if (rr < c.N) {
                                const size_t off = static_cast<size_t>(rr) * static_cast<size_t>(c.nkb) + kb;
                                for (int m = 0; m < lim; ++m) s[j][m] = s16[off + static_cast<size_t>(m)];
                            }
                        }
                    }
                    simd<uint32_t, 16> wp;
                    wp.template select<8, 1>(0) = simd<uint32_t, 8>(s[0]) | (simd<uint32_t, 8>(s[1]) << 16u);
                    wp.template select<8, 1>(8) = simd<uint32_t, 8>(s[2]) | (simd<uint32_t, 8>(s[3]) << 16u);
                    exp::lsc_slm_scatter<uint32_t, 2>(ws_sc_off, wp);
                } else if (use_sws_g256 && ((kb & 1u) == 0u) && (((kb >> 1) & 7u) == 0u)) {
                    const uint32_t nkb256 = c.nkb >> 1;
                    const uint32_t g0 = kb >> 1;
                    const auto* s8 = static_cast<const uint8_t*>(c.scale);
                    simd<uint16_t, 8> s[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) s[j] = 0u;
                    const int lim = static_cast<int>((nkb256 - g0 < 8u) ? (nkb256 - g0) : 8u);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t rr = ws_r0 + static_cast<uint32_t>(j);
                        if (rr < c.N) {
                            const size_t off = static_cast<size_t>(rr) * static_cast<size_t>(nkb256) + g0;
                            for (int m = 0; m < lim; ++m) s[j][m] = static_cast<uint16_t>(s8[off + static_cast<size_t>(m)]);
                        }
                    }
                    simd<uint32_t, 16> wp;
                    wp.template select<8, 1>(0) = simd<uint32_t, 8>(s[0]) | (simd<uint32_t, 8>(s[1]) << 16u);
                    wp.template select<8, 1>(8) = simd<uint32_t, 8>(s[2]) | (simd<uint32_t, 8>(s[3]) << 16u);
                    exp::lsc_slm_scatter<uint32_t, 2>(ws_sc_off, wp);
                }
            }

            // Decode / stage B into SLM (direct 256 B Xe1 8x32 VNNI tiles)
            if constexpr (B < 8) {
                if (u_live) {
                    simd<uint32_t, 8> ext_p[4];
                    if (p_ext) fetch_p_only8<B>(c.w_u32, c.nkb, rp_u, kb, vl0, ext_p);
                    RawUnitVec8<B> rv = unpack_unit_nop8<B>(cur_r, p_from_slm, p_ext, sp_src, ext_p);
                    if constexpr (BM < 64 || B <= 5) {
                        if (kb + 1u < c.nkb) fetch_unit_nop8<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, cur_r);
                    }
                    decode_trellis_vec8_to_sb_xe1<B, FAST>(rv, st_mask, a24, mb, sb_lo_off, sb_hi_off);
                } else {
                    const simd<uint32_t, 64> z = 0u;
                    slm_block_store<uint32_t, 64>(sb_lo_off, z);
                    slm_block_store<uint32_t, 64>(sb_hi_off, z);
                }
            } else {
                stage_i8_b_xe1(w8_u32, c.N, c.K, i8_r0, kb, i8_half_k, i8_sb_off);
            }

            // Store prefetched A rows into SLM
            if constexpr (kARows == 1) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    slm_block_store<int, 8>(kSaOff + (sa_mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_sub * 32u,
                                            raw_a0.template select<8, 1>(p * 8));
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    simd<int, 16> ap;
                    ap.template select<8, 1>(0) = raw_a0.template select<8, 1>(p * 8);
                    ap.template select<8, 1>(8) = raw_a1.template select<8, 1>(p * 8);
                    slm_block_store<int, 16>(kSaOff + (sa_mt * 4u + static_cast<uint32_t>(p)) * 256u + sa_sub * 64u,
                                             ap);
                }
            }
            barrier();

            if (FAST || (m_live && n0_live)) {
                simd<int, 64> ci[MT][NT];
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) ci[mi][ni] = 0;
                }
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const simd<int, 64> m0 =
                        slm_block_load<int, 64>(kSaOff + (mt0 * 4u + static_cast<uint32_t>(p)) * 256u);
                    const simd<int, 64> b0 =
                        slm_block_load<int, 64>(kSbOff + (nb0 * 4u + static_cast<uint32_t>(p)) * 256u);
                    ci[0][0] = dpas8_xe1(ci[0][0], b0, m0);
                    if constexpr (MT == 2) {
                        const simd<int, 64> m1 =
                            slm_block_load<int, 64>(kSaOff + ((mt0 + 1u) * 4u + static_cast<uint32_t>(p)) * 256u);
                        ci[1][0] = dpas8_xe1(ci[1][0], b0, m1);
                        if constexpr (NT == 2) {
                            const simd<int, 64> b1 = slm_block_load<int, 64>(
                                kSbOff + ((nb0 + 1u) * 4u + static_cast<uint32_t>(p)) * 256u);
                            ci[0][1] = dpas8_xe1(ci[0][1], b1, m0);
                            ci[1][1] = dpas8_xe1(ci[1][1], b1, m1);
                        }
                    } else if constexpr (NT == 2) {
                        const simd<int, 64> b1 =
                            slm_block_load<int, 64>(kSbOff + ((nb0 + 1u) * 4u + static_cast<uint32_t>(p)) * 256u);
                        ci[0][1] = dpas8_xe1(ci[0][1], b1, m0);
                    }
                }

                if (FAST || !g256 || (kb & 1u) == 0u) {
                    const uint32_t xs_slot = xs_g & static_cast<uint32_t>(kXsChunk - 1);
                    xs_cur = slm_block_load<float, kMVec>(kXsOff + xs_slot * kXsRowBytes +
                                                          static_cast<uint32_t>(row_base) * 4u);
                }
                if constexpr (FAST) {
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s = xs_cur[mi * 8 + i];
#pragma unroll
                            for (int ni = 0; ni < NT; ++ni) {
                                acc[mi][ni].template select<8, 1>(i * 8) +=
                                    simd<float, 8>(ci[mi][ni].template select<8, 1>(i * 8)) * s;
                            }
                        }
                    }
                } else if (unit_ws) {
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s = xs_cur[mi * 8 + i];
#pragma unroll
                            for (int ni = 0; ni < NT; ++ni) {
                                acc[mi][ni].template select<8, 1>(i * 8) +=
                                    simd<float, 8>(ci[mi][ni].template select<8, 1>(i * 8)) * s;
                            }
                        }
                    }
                } else {
                    if constexpr (B == 8) {
                        if (use_sws_bf16) {
                            const uint32_t ws_off = kWsOff + (kb & 7u) * kWsRowBytes +
                                                    static_cast<uint32_t>(wn * NT) * 16u;
                            if constexpr (NT == 2) {
                                simd<uint32_t, 8> wpack = slm_block_load<uint32_t, 8>(ws_off);
                                simd<uint32_t, 8> u0, u1;
                                u0.template select<4, 2>(0) = wpack.template select<4, 1>(0) << 16u;
                                u0.template select<4, 2>(1) = wpack.template select<4, 1>(0) & 0xFFFF0000u;
                                u1.template select<4, 2>(0) = wpack.template select<4, 1>(4) << 16u;
                                u1.template select<4, 2>(1) = wpack.template select<4, 1>(4) & 0xFFFF0000u;
                                ws0 = u0.template bit_cast_view<float>();
                                ws1 = u1.template bit_cast_view<float>();
                            } else {
                                simd<uint32_t, 4> wpack = slm_block_load<uint32_t, 4>(ws_off);
                                simd<uint32_t, 8> u0;
                                u0.template select<4, 2>(0) = wpack << 16u;
                                u0.template select<4, 2>(1) = wpack & 0xFFFF0000u;
                                ws0 = u0.template bit_cast_view<float>();
                            }
                        } else if (use_sws_g256) {
                            if ((kb & 1u) == 0u) {
                                const uint32_t ws_off = kWsOff + ((kb >> 1) & 7u) * kWsRowBytes +
                                                        static_cast<uint32_t>(wn * NT) * 16u;
                                if constexpr (NT == 2) {
                                    simd<uint32_t, 8> wpack = slm_block_load<uint32_t, 8>(ws_off);
                                    auto w16 = wpack.template bit_cast_view<uint16_t>();
                                    ws0 = simd<float, 8>(w16.template select<8, 1>(0));
                                    ws1 = simd<float, 8>(w16.template select<8, 1>(8));
                                } else {
                                    simd<uint32_t, 4> wpack = slm_block_load<uint32_t, 4>(ws_off);
                                    ws0 = simd<float, 8>(wpack.template bit_cast_view<uint16_t>());
                                }
                            }
                        } else if (!g256 || (kb & 1u) == 0u) {
                            ws0 = eval_fold_scale_vec8(c, col0, kb, g256);
                            if constexpr (NT == 2) ws1 = eval_fold_scale_vec8(c, col1, kb, g256);
                        }
                    } else if (!g256 || (kb & 1u) == 0u) {
                        ws0 = eval_fold_scale_vec8(c, col0, kb, g256);
                        if constexpr (NT == 2) ws1 = eval_fold_scale_vec8(c, col1, kb, g256);
                    }
#pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float s = xs_cur[mi * 8 + i];
                            acc[mi][0].template select<8, 1>(i * 8) +=
                                simd<float, 8>(ci[mi][0].template select<8, 1>(i * 8)) * (ws0 * s);
                            if constexpr (NT == 2) {
                                acc[mi][1].template select<8, 1>(i * 8) +=
                                    simd<float, 8>(ci[mi][1].template select<8, 1>(i * 8)) * (ws1 * s);
                            }
                        }
                    }
                }
            }

            if (kb + 1u < c.nkb) {
                if constexpr (B < 8) {
                    if (u_live) {
                        if constexpr (!(BM < 64 || B <= 5)) {
                            fetch_unit_nop8<B>(c.w_u32, c.nkb, rt_u, kb + 1u, vl0, cur_r);
                        }
                        publish_p_to_slm8<B>(cur_r, sp_my);
                    }
                }
                barrier();
            }
        }

        if (m_live && n0_live) {
            const simd<float, 8> rsc0 =
                FAST ? block_load<float, 8>(static_cast<const float*>(c.scale) + col0, properties{alignment<16>})
                     : eval_row_scale_vec8(c, col0, g256);
            [[maybe_unused]] const simd<float, 8> rsc1 =
                (NT == 2)
                    ? (FAST ? block_load<float, 8>(static_cast<const float*>(c.scale) + col1, properties{alignment<16>})
                            : eval_row_scale_vec8(c, col1, g256))
                    : simd<float, 8>(0.0f);
            const bool aligned_y =
                FAST ? true
                     : (((a.ldy & 7) == 0) &&
                        (a.y_bf16 != nullptr ? ((reinterpret_cast<uintptr_t>(a.y_bf16) & 15u) == 0u)
                                             : ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u)));
            const bool fast_bf16 = FAST || (a.y_bf16 != nullptr && aligned_y && col0 + static_cast<uint32_t>(NT * 8) <= c.N);
            if (fast_bf16) {
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr = static_cast<uint32_t>(row_base + mi * 8 + i);
                        if (rr < re.nrows) {
                            const bool valid = (m_tok[mi * 8 + i] >= 0);
                            const size_t off =
                                static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + col0;
                            const simd<float, 8> v0 =
                                valid ? (acc[mi][0].template select<8, 1>(i * 8) * rsc0) : simd<float, 8>(0.0f);
                            if constexpr (NT == 2) {
                                const simd<float, 8> v1 =
                                    valid ? (acc[mi][1].template select<8, 1>(i * 8) * rsc1) : simd<float, 8>(0.0f);
                                simd<uint16_t, 16> h16;
                                h16.template select<8, 1>(0) = bf16_from_f32_8(v0);
                                h16.template select<8, 1>(8) = bf16_from_f32_8(v1);
                                block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(a.y_bf16 + off),
                                                         h16.template bit_cast_view<uint32_t>(),
                                                         properties{alignment<16>});
                            } else {
                                simd<uint16_t, 8> h8 = bf16_from_f32_8(v0);
                                block_store<uint32_t, 4>(reinterpret_cast<uint32_t*>(a.y_bf16 + off),
                                                         h8.template bit_cast_view<uint32_t>(),
                                                         properties{alignment<16>});
                            }
                        }
                    }
                }
            } else if constexpr (!FAST) {
#pragma nounroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma nounroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t rr = static_cast<uint32_t>(row_base + mi * 8 + i);
                        if (rr < re.nrows) {
                            const bool valid = (m_tok[mi * 8 + i] >= 0);
                            const simd<float, 8> v0 =
                                valid ? (acc[mi][0].template select<8, 1>(i * 8) * rsc0) : simd<float, 8>(0.0f);
                            if constexpr (NT == 2) {
                                const simd<float, 8> v1 =
                                    valid ? (acc[mi][1].template select<8, 1>(i * 8) * rsc1) : simd<float, 8>(0.0f);
                                store_row16_xe1_pair(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, col0, c.N, aligned_y, v0,
                                                     v1);
                            } else {
                                store_row8_xe1(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, col0, c.N, aligned_y, v0);
                            }
                        }
                    }
                }
            }
        }
#endif
    }
};

// ---- 4b. AMD RDNA3 / RDNA4 WMMA (16x16x16 int8, BM = 16 * NT * NSGM, BN = 64) ----

template<int B, int NT = 4, int NSGM = 1>
struct IqrMoeWmKernel {
    static constexpr int kLanes = NSGM * 128;  // 4 * NSGM waves of 32 lanes
    static constexpr int BN = 64;
    static constexpr int BM_SG = NT * 16;
    static constexpr int BM = BM_SG * NSGM;  // 16 * NT * NSGM rows sharing decoded B
#if defined(__GFX12__)
    static constexpr int kSaLd = 136;  // 17 qwords -> 0 bank conflicts for ds_read_b64
    static constexpr int kTrLd = 34;
#else
    static constexpr int kSaLd = 144;  // 9x128b -> 0 bank conflicts for ds_read_b128
    static constexpr int kTrLd = 36;
#endif
    static constexpr int kTokBytes = BM * 4;
    static constexpr int kXsBytes = BM * 4;
    static constexpr int kSaBytes = BM * 144;  // host/device upper bound
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kTrBytes = 4 * 16 * 36 * 4;  // 9216 B upper bound (shared across NSGM)
    static constexpr int kLocal = kTokBytes + kXsBytes + kSaBytes + kTrBytes;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MOE_WMMA
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m_sg = sgid >> 2;
        const int n_sg = sgid & 3;
        const int row_base = m_sg * BM_SG;
        const int lo = lane & 15;
        const int hi = lane >> 4;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        auto* base_u8 = lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tok = reinterpret_cast<int32_t*>(base_u8);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kTokBytes);
        auto* sA = reinterpret_cast<int8_t*>(base_u8 + kTokBytes + kXsBytes);
        auto* s_tr = reinterpret_cast<uint32_t*>(base_u8 + kTokBytes + kXsBytes + kSaBytes) + static_cast<size_t>(n_sg) * kTrDwords;

        load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
        sycl::group_barrier(grp);

        const uint32_t rt = tn * 4u + static_cast<uint32_t>(n_sg);
        const uint32_t row0 = rt * 16u;
        const uint32_t r_out = row0 + static_cast<uint32_t>(lo);
        const bool sg_live = (row0 < c.N);
        const bool m_live = static_cast<uint32_t>(row_base) < re.nrows;

        float acc[NT][8] = {};
        using s8f = xe::wmma::s8f;

        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r{};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r{};
        if constexpr (B < 8) {
            if (sg_live && c.nkb > 0u) {
                cur_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, 0u, static_cast<uint32_t>(lane), true);
            }
        }

        constexpr uint32_t kMaxChunks = static_cast<uint32_t>((BM * kBlockK) / 16);
        const uint32_t raw_chunks = ((re.nrows + 15u) / 16u) * 16u * 8u;  // 8 u32x4 chunks per row
        const uint32_t live_chunks = (raw_chunks < kMaxChunks) ? raw_chunks : kMaxChunks;
        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            for (int r = lid; r < BM; r += kLanes) {
                const int32_t tok = s_tok[r];
                s_xs[r] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
            }
            for (uint32_t ch = static_cast<uint32_t>(lid); ch < live_chunks; ch += static_cast<uint32_t>(kLanes)) {
                const uint32_t rr = ch >> 3;
                const uint32_t c16 = ch & 7u;
                const int32_t tok = s_tok[rr];
                const u32x4 v = (tok >= 0)
                                    ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok) *
                                                                                 static_cast<size_t>(c.K) +
                                                                         k0 + static_cast<size_t>(c16) * 16u)
                                    : u32x4{0u, 0u, 0u, 0u};
                auto* dst2 = reinterpret_cast<u32x2*>(sA + static_cast<size_t>(rr) * kSaLd + static_cast<size_t>(c16) * 16u);
                dst2[0] = u32x2{v[0], v[1]};
                dst2[1] = u32x2{v[2], v[3]};
            }
            if (sg_live) {
                if constexpr (B < 8) {
                    if (kb + 1u < c.nkb) {
                        nxt_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb + 1u,
                                                    static_cast<uint32_t>(lane), true);
                    }
                    decode_raw_to_str32<B, kTrLd, NSGM>(cur_r, c, lane, s_tr, m_sg);
                    cur_r = nxt_r;
                } else {
                    decode_unit_to_str32<B, kTrLd, NSGM>(c, rt, kb, lane, s_tr, m_sg);
                }
            }
            sycl::group_barrier(grp);

            if (sg_live && m_live) {
                xe::wmma::iv8 ch_acc[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) ch_acc[nt] = xe::wmma::iv8{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
                for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                    const s8f bf = *reinterpret_cast<const s8f*>(s_tr + static_cast<size_t>(lo) * kTrLd +
                                                                 static_cast<size_t>(4 * p + 2 * hi));
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int r_local = row_base + nt * 16;
                        if (static_cast<uint32_t>(r_local) < re.nrows) {
                            const int rr = r_local + lo;
                            const s8f af =
                                *reinterpret_cast<const s8f*>(sA + static_cast<size_t>(rr) * kSaLd + static_cast<size_t>(16 * p + 8 * hi));
                            ch_acc[nt] = xe::wmma::mad_s8(af, bf, ch_acc[nt]);
                        }
                    }
#else
                    const s8f bf =
                        *reinterpret_cast<const s8f*>(s_tr + static_cast<size_t>(lo) * kTrLd + static_cast<size_t>(4 * p));
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int r_local = row_base + nt * 16;
                        if (static_cast<uint32_t>(r_local) < re.nrows) {
                            const int rr = r_local + lo;
                            const s8f af =
                                *reinterpret_cast<const s8f*>(sA + static_cast<size_t>(rr) * kSaLd + static_cast<size_t>(16 * p));
                            ch_acc[nt] = xe::wmma::mad_s8(af, bf, ch_acc[nt]);
                        }
                    }
#endif
                }

                const float ws = (r_out < c.N) ? eval_fold_scale_dyn(c, r_out, kb) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int r_local = row_base + nt * 16;
                    if (static_cast<uint32_t>(r_local) < re.nrows) {
#pragma unroll
                        for (int e8 = 0; e8 < 8; ++e8) {
                            const int rr = r_local + xe::wmma::row_of(hi, e8);
                            acc[nt][e8] = sycl::fma(static_cast<float>(ch_acc[nt][e8]), ws * s_xs[rr], acc[nt][e8]);
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
        }

        if (sg_live && m_live && r_out < c.N) {
            const float rsc = eval_row_scale_dyn(c, r_out);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
                for (int e8 = 0; e8 < 8; ++e8) {
                    const uint32_t rr = static_cast<uint32_t>(row_base + nt * 16 + xe::wmma::row_of(hi, e8));
                    if (rr < re.nrows) {
                        const float out_v = (s_tok[rr] >= 0) ? (acc[nt][e8] * rsc) : 0.0f;
                        store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, r_out, out_v);
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// Wide-N AMD RDNA3/4 WMMA Grouped MoE Kernel (BM=64/128, BN=128, 8 waves = 256 threads, ~27.5 KiB LDS = 2 WGs/CU).
// Each of the 8 waves decodes 1 unique 16x128 trellis unit (zero duplicate loads) and computes 2x2 WMMA tiles
// per 64-row M-pass (BM=64 or BM=128, BN=128), with bank-conflict-free padded sA and s_tr.
template<int B, int BM_ = 64>
struct IqrMoeWm128Kernel {
    static constexpr int kLanes = 256;  // 8 waves: 2 M-waves (32 rows/pass) x 4 N-waves (32 cols)
    static constexpr int BM = BM_;
    static constexpr int kMPass = BM / 64;
    static_assert(BM == 64 || BM == 128, "IqrMoeWm128Kernel supports BM=64 or BM=128");
    static constexpr int BN = 128;
#if defined(__GFX12__)
    static constexpr int kSaLd = 136;  // 17 qwords -> 0 bank conflicts for ds_read_b64
    static constexpr int kTrLd = 34;
#else
    static constexpr int kSaLd = 144;  // 9x128b -> 0 bank conflicts for ds_read_b128
    static constexpr int kTrLd = 36;
#endif
    static constexpr int kTokBytes = BM * 4;
    static constexpr int kXsBytes = BM * 4;
    static constexpr int kSaBytes = BM * 144;  // host/device upper bound
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kTrBytes = 8 * 16 * 36 * 4;  // 18432 B upper bound
    static constexpr int kLocal = kTokBytes + kXsBytes + kSaBytes + kTrBytes;  // 28160 / 37888 B <= 64 KiB
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MOE_WMMA
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wm = sgid >> 2;  // 0..1 (32 rows per 64-row pass)
        const int wn = sgid & 3;   // 0..3 (32 cols each)
        const int row_base = wm * 32;
        const int lo = lane & 15;
        const int hi = lane >> 4;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        auto* base_u8 = lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tok = reinterpret_cast<int32_t*>(base_u8);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kTokBytes);
        auto* sA = reinterpret_cast<int8_t*>(base_u8 + kTokBytes + kXsBytes);
        auto* s_tr_base = reinterpret_cast<uint32_t*>(base_u8 + kTokBytes + kXsBytes + kSaBytes);
        auto* s_tr_dec = s_tr_base + static_cast<size_t>(sgid) * kTrDwords;
        auto* s_tr_b0 = s_tr_base + static_cast<size_t>(wn * 2) * kTrDwords;
        auto* s_tr_b1 = s_tr_base + static_cast<size_t>(wn * 2 + 1) * kTrDwords;

        load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
        sycl::group_barrier(grp);

        const uint32_t dec_rt = tn * 8u + static_cast<uint32_t>(sgid);
        const bool dec_live = (dec_rt * 16u < c.N);
        const uint32_t col_base = tn * 128u + static_cast<uint32_t>(wn * 32);
        const uint32_t r0 = col_base + static_cast<uint32_t>(lo);
        const uint32_t r1 = r0 + 16u;
        const bool n0_live = (col_base < c.N);
        const bool n1_live = (col_base + 16u < c.N);
        const bool m0_live = static_cast<uint32_t>(row_base) < re.nrows;
        const bool m0b_live = static_cast<uint32_t>(row_base + 16) < re.nrows;
        const bool m1_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base) < re.nrows);
        const bool m1b_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base + 16) < re.nrows);

        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool bf16_g128_tiled = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                     (c.kind != static_cast<uint32_t>(Kind::SignedI8));
        const bool bf16_g128_i8 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                  (c.kind == static_cast<uint32_t>(Kind::SignedI8));
        const bool unit_ws = (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr);
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);
        const auto* s_bf16 = static_cast<const uint16_t*>(c.scale);

        float acc[kMPass * 2][2][8] = {};
        float ws0 = 1.0f;
        float ws1 = 1.0f;
        using s8f = xe::wmma::s8f;

        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r{};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r{};
        if constexpr (B < 8) {
            if (dec_live && c.nkb > 0u) {
                cur_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, dec_rt, 0u, static_cast<uint32_t>(lane), true);
            }
        }

        auto run_wm_pass64 = [&](int pass_row0, bool p_m1_live, float (&a00)[8], float (&a01)[8], float (&a10)[8],
                                 float (&a11)[8]) {
            xe::wmma::iv8 ch00{0, 0, 0, 0, 0, 0, 0, 0};
            xe::wmma::iv8 ch01{0, 0, 0, 0, 0, 0, 0, 0};
            xe::wmma::iv8 ch10{0, 0, 0, 0, 0, 0, 0, 0};
            xe::wmma::iv8 ch11{0, 0, 0, 0, 0, 0, 0, 0};

            const size_t a0_row = static_cast<size_t>(pass_row0 + row_base + lo) * kSaLd;
            const size_t a1_row = static_cast<size_t>(pass_row0 + row_base + 16 + lo) * kSaLd;
            const size_t b_row = static_cast<size_t>(lo) * kTrLd;
            if (n1_live && p_m1_live) {
#pragma unroll
                for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                    const size_t b_off = b_row + static_cast<size_t>(4 * p + 2 * hi);
                    const size_t a_k = static_cast<size_t>(16 * p + 8 * hi);
#else
                    const size_t b_off = b_row + static_cast<size_t>(4 * p);
                    const size_t a_k = static_cast<size_t>(16 * p);
#endif
                    const s8f a0 = *reinterpret_cast<const s8f*>(sA + a0_row + a_k);
                    const s8f a1 = *reinterpret_cast<const s8f*>(sA + a1_row + a_k);
                    const s8f b0 = *reinterpret_cast<const s8f*>(s_tr_b0 + b_off);
                    const s8f b1 = *reinterpret_cast<const s8f*>(s_tr_b1 + b_off);
                    ch00 = xe::wmma::mad_s8(a0, b0, ch00);
                    ch01 = xe::wmma::mad_s8(a0, b1, ch01);
                    ch10 = xe::wmma::mad_s8(a1, b0, ch10);
                    ch11 = xe::wmma::mad_s8(a1, b1, ch11);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                    const size_t b_off = b_row + static_cast<size_t>(4 * p + 2 * hi);
                    const size_t a_k = static_cast<size_t>(16 * p + 8 * hi);
#else
                    const size_t b_off = b_row + static_cast<size_t>(4 * p);
                    const size_t a_k = static_cast<size_t>(16 * p);
#endif
                    const s8f a0 = *reinterpret_cast<const s8f*>(sA + a0_row + a_k);
                    const s8f b0 = *reinterpret_cast<const s8f*>(s_tr_b0 + b_off);
                    ch00 = xe::wmma::mad_s8(a0, b0, ch00);
                    if (n1_live) {
                        const s8f b1 = *reinterpret_cast<const s8f*>(s_tr_b1 + b_off);
                        ch01 = xe::wmma::mad_s8(a0, b1, ch01);
                    }
                    if (p_m1_live) {
                        const s8f a1 = *reinterpret_cast<const s8f*>(sA + a1_row + a_k);
                        ch10 = xe::wmma::mad_s8(a1, b0, ch10);
                    }
                }
            }
            if (unit_ws) {
#pragma unroll
                for (int e8 = 0; e8 < 8; ++e8) {
                    const int rr0 = pass_row0 + row_base + xe::wmma::row_of(hi, e8);
                    const float as0 = s_xs[rr0];
                    a00[e8] = sycl::fma(static_cast<float>(ch00[e8]), as0, a00[e8]);
                    if (n1_live) a01[e8] = sycl::fma(static_cast<float>(ch01[e8]), as0, a01[e8]);
                    if (p_m1_live) {
                        const int rr1 = pass_row0 + row_base + 16 + xe::wmma::row_of(hi, e8);
                        const float as1 = s_xs[rr1];
                        a10[e8] = sycl::fma(static_cast<float>(ch10[e8]), as1, a10[e8]);
                        if (n1_live) a11[e8] = sycl::fma(static_cast<float>(ch11[e8]), as1, a11[e8]);
                    }
                }
            } else {
#pragma unroll
                for (int e8 = 0; e8 < 8; ++e8) {
                    const int rr0 = pass_row0 + row_base + xe::wmma::row_of(hi, e8);
                    const float as0 = s_xs[rr0];
                    a00[e8] = sycl::fma(static_cast<float>(ch00[e8]), ws0 * as0, a00[e8]);
                    if (n1_live) a01[e8] = sycl::fma(static_cast<float>(ch01[e8]), ws1 * as0, a01[e8]);
                    if (p_m1_live) {
                        const int rr1 = pass_row0 + row_base + 16 + xe::wmma::row_of(hi, e8);
                        const float as1 = s_xs[rr1];
                        a10[e8] = sycl::fma(static_cast<float>(ch10[e8]), ws0 * as1, a10[e8]);
                        if (n1_live) a11[e8] = sycl::fma(static_cast<float>(ch11[e8]), ws1 * as1, a11[e8]);
                    }
                }
            }
        };

        constexpr uint32_t kMaxChunks = static_cast<uint32_t>((BM * kBlockK) / 16);
        const uint32_t raw_chunks = ((re.nrows + 15u) / 16u) * 16u * 8u;
        const uint32_t live_chunks = (raw_chunks < kMaxChunks) ? raw_chunks : kMaxChunks;
        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            if (lid < BM && (!g256 || (kb & 1u) == 0u)) {
                const int32_t tok = s_tok[lid];
                s_xs[lid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
            }
            for (uint32_t ch = static_cast<uint32_t>(lid); ch < live_chunks; ch += static_cast<uint32_t>(kLanes)) {
                const uint32_t rr = ch >> 3;
                const uint32_t c16 = ch & 7u;
                const int32_t tok = s_tok[rr];
                const u32x4 v = (tok >= 0)
                                    ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok) *
                                                                                 static_cast<size_t>(c.K) +
                                                                         k0 + static_cast<size_t>(c16) * 16u)
                                    : u32x4{0u, 0u, 0u, 0u};
                auto* dst2 = reinterpret_cast<u32x2*>(sA + static_cast<size_t>(rr) * kSaLd + static_cast<size_t>(c16) * 16u);
                dst2[0] = u32x2{v[0], v[1]};
                dst2[1] = u32x2{v[2], v[3]};
            }
            if (dec_live) {
                if constexpr (B < 8) {
                    if (kb + 1u < c.nkb) {
                        nxt_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, dec_rt, kb + 1u,
                                                    static_cast<uint32_t>(lane), true);
                    }
                    decode_raw_to_str32<B, kTrLd, 1>(cur_r, c, lane, s_tr_dec, 0);
                    cur_r = nxt_r;
                } else {
                    decode_unit_to_str32<B, kTrLd, 1>(c, dec_rt, kb, lane, s_tr_dec, 0);
                }
            }
            sycl::group_barrier(grp);

            if (!unit_ws && n0_live && (!g256 || (kb & 1u) == 0u)) {
                if (bf16_g128_tiled) {
                    const size_t tb0 = (static_cast<size_t>(r0 >> 4) * c.nkb + kb) * 16u;
                    const size_t tb1 = (static_cast<size_t>(r1 >> 4) * c.nkb + kb) * 16u;
                    ws0 = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[tb0 + (r0 & 15u)]) : 0.0f;
                    ws1 = (n1_live && r1 < c.N) ? dev_f32_from_bf16(s_bf16[tb1 + (r1 & 15u)]) : 0.0f;
                } else if (bf16_g128_i8) {
                    ws0 = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r0) * c.nkb + kb]) : 0.0f;
                    ws1 = (n1_live && r1 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r1) * c.nkb + kb]) : 0.0f;
                } else {
                    ws0 = (r0 < c.N)
                              ? (g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r0) * nkb256 + (kb >> 1)])
                                      : eval_fold_scale_dyn(c, r0, kb))
                              : 0.0f;
                    ws1 = (n1_live && r1 < c.N)
                              ? (g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r1) * nkb256 + (kb >> 1)])
                                      : eval_fold_scale_dyn(c, r1, kb))
                              : 0.0f;
                }
            }
            if (m0_live && n0_live) {
                run_wm_pass64(0, m0b_live, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            }
            if constexpr (BM >= 128) {
                if (m1_live && n0_live) {
                    run_wm_pass64(64, m1b_live, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
                }
            }
            sycl::group_barrier(grp);
        }

        const float rsc0 =
            (n0_live && r0 < c.N)
                ? ((bf16_g128_tiled || bf16_g128_i8)
                       ? 1.0f
                       : (g256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r0])
                               : eval_row_scale_dyn(c, r0)))
                : 0.0f;
        const float rsc1 =
            (n1_live && r1 < c.N)
                ? ((bf16_g128_tiled || bf16_g128_i8)
                       ? 1.0f
                       : (g256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r1])
                               : eval_row_scale_dyn(c, r1)))
                : 0.0f;
        // Dead-LDS 128-bit coalesced BF16 epilogue for BM=64 (BM=128 stays on direct stores to avoid VGPR spills).
        if constexpr (BM == 64) {
            const bool fast_bf16 = (a.y_bf16 != nullptr) && ((a.ldy & 7) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(a.y_bf16) & 15u) == 0u) &&
                                   (tn * 128u + 128u <= c.N);
            if (fast_bf16) {
                static_assert(kXsBytes + kSaBytes + kTrBytes >= BM * BN * 2,
                              "dead LDS holds 64x128 BF16 coalesced epilogue tile");
                auto* s_epi = reinterpret_cast<uint16_t*>(base_u8 + kTokBytes);
                const uint32_t col0_loc = static_cast<uint32_t>(wn * 32 + lo);
                const uint32_t col1_loc = col0_loc + 16u;
                const size_t col_off = static_cast<size_t>(tn) * 128u;
                if (m0_live) {
#pragma unroll
                    for (int e8 = 0; e8 < 8; ++e8) {
                        const uint32_t rr0 = static_cast<uint32_t>(row_base + xe::wmma::row_of(hi, e8));
                        if (rr0 < re.nrows) {
                            const bool valid0 = (s_tok[rr0] >= 0);
                            s_epi[static_cast<size_t>(rr0) * BN + col0_loc] =
                                valid0 ? dev_bf16_from_f32(acc[0][0][e8] * rsc0) : static_cast<uint16_t>(0u);
                            s_epi[static_cast<size_t>(rr0) * BN + col1_loc] =
                                valid0 ? dev_bf16_from_f32(acc[0][1][e8] * rsc1) : static_cast<uint16_t>(0u);
                        }
                        if (m0b_live) {
                            const uint32_t rr1 = static_cast<uint32_t>(row_base + 16 + xe::wmma::row_of(hi, e8));
                            if (rr1 < re.nrows) {
                                const bool valid1 = (s_tok[rr1] >= 0);
                                s_epi[static_cast<size_t>(rr1) * BN + col0_loc] =
                                    valid1 ? dev_bf16_from_f32(acc[1][0][e8] * rsc0) : static_cast<uint16_t>(0u);
                                s_epi[static_cast<size_t>(rr1) * BN + col1_loc] =
                                    valid1 ? dev_bf16_from_f32(acc[1][1][e8] * rsc1) : static_cast<uint16_t>(0u);
                            }
                        }
                    }
                }
                sycl::group_barrier(grp);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t idx = static_cast<uint32_t>(i * kLanes + lid);
                    const uint32_t rr = idx >> 4;
                    const uint32_t c8 = idx & 15u;
                    if (rr < re.nrows) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            s_epi + static_cast<size_t>(rr) * BN + static_cast<size_t>(c8) * 8u);
                        *reinterpret_cast<u32x4*>(
                            a.y_bf16 + static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + col_off +
                            static_cast<size_t>(c8) * 8u) = v;
                    }
                }
                return;
            }
        }
        if (m0_live && n0_live) {
            auto store_wm_pass64 = [&](int pass_row0, bool p_m1_live, const float (&a00)[8], const float (&a01)[8],
                                       const float (&a10)[8], const float (&a11)[8]) {
#pragma unroll
                for (int e8 = 0; e8 < 8; ++e8) {
                    const uint32_t rr0 = static_cast<uint32_t>(pass_row0 + row_base + xe::wmma::row_of(hi, e8));
                    if (rr0 < re.nrows) {
                        const bool valid0 = (s_tok[rr0] >= 0);
                        if (r0 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, r0, valid0 ? (a00[e8] * rsc0) : 0.0f);
                        if (n1_live && r1 < c.N) {
                            store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, r1, valid0 ? (a01[e8] * rsc1) : 0.0f);
                        }
                    }
                    if (p_m1_live) {
                        const uint32_t rr1 = static_cast<uint32_t>(pass_row0 + row_base + 16 + xe::wmma::row_of(hi, e8));
                        if (rr1 < re.nrows) {
                            const bool valid1 = (s_tok[rr1] >= 0);
                            if (r0 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, r0, valid1 ? (a10[e8] * rsc0) : 0.0f);
                            if (n1_live && r1 < c.N) {
                                store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, r1, valid1 ? (a11[e8] * rsc1) : 0.0f);
                            }
                        }
                    }
                }
            };
            store_wm_pass64(0, m0b_live, acc[0][0], acc[0][1], acc[1][0], acc[1][1]);
            if constexpr (BM >= 128) {
                if (m1_live) store_wm_pass64(64, m1b_live, acc[2][0], acc[2][1], acc[3][0], acc[3][1]);
            }
        }
#else
        (void) it;
#endif
    }
};

// Fused GU + SwiGLU + FWHT128 + INT8 Grouped MoE Kernel for AMD RDNA3/4 WMMA (BM=64, pair BN=128, 16 waves = 512
// threads, 45.5 KiB LDS = 16 waves/CU full occupancy). Waves split across 2 M-halves x (4 gate + 4 up) N-tiles so each
// wave holds only one 2x2 accumulator set (32 VGPRs, zero spill within the 128-VGPR 16-wave/CU ceiling) and runs
// 1-phase trellis decode (2 barriers/kb) while sharing sA (1x 128-bit load per thread). Epilogue reuses LDS as dual
// 64x128 BF16 tiles (32 KiB, 1 barrier) so all 16 waves run SwiGLU + FWHT128 + INT8 quant directly into (h_q, h_s).
template<int B, int BM_ = 64>
struct IqrMoeWm128GuActKernel {
    static constexpr int kLanes = 512;  // 16 waves: 2 M-waves (32 rows/pass) x 8 N-waves (4 gate + 4 up, 32 cols each)
    static constexpr int BM = BM_;
    static constexpr int kMPass = BM / 64;
    static_assert(BM == 64 || BM == 128, "IqrMoeWm128GuActKernel supports BM=64 or BM=128");
    static constexpr int BN_OUT = 128;
#if defined(__GFX12__)
    static constexpr int kSaLd = 136;
    static constexpr int kTrLd = 34;
#else
    static constexpr int kSaLd = 144;
    static constexpr int kTrLd = 36;
#endif
    static constexpr int kTokBytes = BM * 4;            // 256 / 512 B
    static constexpr int kXsBytes = BM * 4;             // 256 / 512 B
    static constexpr int kSaBytes = BM * 144;           // 9216 / 18432 B
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kTrBytes = 16 * 16 * 36 * 4;   // 36864 B (8 gate + 8 up trellis units)
    static constexpr int kLocal = kTokBytes + kXsBytes + kSaBytes + kTrBytes;  // 45.5 / 55.0 KiB <= 64 KiB
    static_assert(kXsBytes + kSaBytes + kTrBytes >= 2 * 64 * BN_OUT * 2,
                  "LDS dual epilogue BF16 tiles (32 KiB/pass) fit in s_xs+sA+s_tr");
    MoeGuActMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MOE_WMMA
        const uint32_t n_runs = a.counts[1];
        const uint32_t n_tn = a.inter / static_cast<uint32_t>(BN_OUT);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());  // 0..15
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int wm = sgid >> 3;        // 0..1 (32 rows each)
        const int wn = sgid & 7;         // 0..3 gate, 4..7 up
        const bool is_up = (wn >= 4);
        const int wn_loc = wn & 3;
        const int row_base = wm * 32;
        const int lo = lane & 15;
        const int hi = lane >> 4;

        const RunEntry re = a.mma_map[run_idx];
        const uint32_t ngrp_h = a.inter / static_cast<uint32_t>(kBlockK);
        if (re.expert == kTailExpert) {
            const uint32_t tot_u32 = re.nrows * 32u;
            if (a.act_out_bf16 != nullptr) {
                for (uint32_t idx = static_cast<uint32_t>(lid); idx < tot_u32; idx += static_cast<uint32_t>(kLanes)) {
                    const uint32_t rr = idx >> 5;
                    const uint32_t c4 = idx & 31u;
                    const size_t row_abs = static_cast<size_t>(re.rs + rr);
                    *reinterpret_cast<u32x2*>(a.act_out_bf16 + row_abs * static_cast<size_t>(a.inter) +
                                              static_cast<size_t>(tn) * 128u + static_cast<size_t>(c4) * 4u) =
                        u32x2{0u, 0u};
                }
                return;
            }
            for (uint32_t idx = static_cast<uint32_t>(lid); idx < tot_u32; idx += static_cast<uint32_t>(kLanes)) {
                const uint32_t rr = idx >> 5;
                const uint32_t c4 = idx & 31u;
                const size_t row_abs = static_cast<size_t>(re.rs + rr);
                *reinterpret_cast<uint32_t*>(a.h_q + row_abs * static_cast<size_t>(a.inter) +
                                             static_cast<size_t>(tn) * 128u + static_cast<size_t>(c4) * 4u) = 0u;
                if (c4 == 0u) {
                    a.h_s[row_abs * static_cast<size_t>(ngrp_h) + static_cast<size_t>(tn)] =
                        a.zero_empty_scale ? 0.0f : 1.0f;
                }
            }
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        auto* base_u8 = lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tok = reinterpret_cast<int32_t*>(base_u8);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kTokBytes);
        auto* sA = reinterpret_cast<int8_t*>(base_u8 + kTokBytes + kXsBytes);
        auto* s_tr_base = reinterpret_cast<uint32_t*>(base_u8 + kTokBytes + kXsBytes + kSaBytes);
        auto* s_tr_dec = s_tr_base + static_cast<size_t>(sgid) * kTrDwords;
        auto* s_tr_b0 = s_tr_base + static_cast<size_t>(wn * 2) * kTrDwords;
        auto* s_tr_b1 = s_tr_base + static_cast<size_t>(wn * 2 + 1) * kTrDwords;

        if (lid < BM) {
            int32_t tok = -1;
            if (static_cast<uint32_t>(lid) < re.nrows) {
                const uint32_t sr = re.rs + static_cast<uint32_t>(lid);
                if (a.a_sorted) {
                    tok = static_cast<int32_t>(sr);
                } else {
                    const int32_t sl = a.sorted_slots[sr];
                    tok = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                }
            }
            s_tok[lid] = tok;
        }
        sycl::group_barrier(grp);

        const uint32_t inter_tiles = a.inter >> 4;
        const uint32_t dec_rt = (sgid >= 8 ? inter_tiles : 0u) + tn * 8u + static_cast<uint32_t>(sgid & 7);
        const uint32_t col_loc0 = static_cast<uint32_t>(wn_loc * 32 + lo);
        const uint32_t col_loc1 = col_loc0 + 16u;
        const uint32_t r0 = (is_up ? a.inter : 0u) + tn * 128u + col_loc0;
        const uint32_t r1 = r0 + 16u;
        const bool m0_live = static_cast<uint32_t>(row_base) < re.nrows;
        const bool m0b_live = static_cast<uint32_t>(row_base + 16) < re.nrows;
        const bool m1_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base) < re.nrows);
        const bool m1b_live = (BM >= 128) && (static_cast<uint32_t>(64 + row_base + 16) < re.nrows);

        const bool g256 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16)) &&
                          ((c.nkb & 1u) == 0u) && (c.scale2 != nullptr);
        const bool bf16_g128_tiled = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                     (c.kind != static_cast<uint32_t>(Kind::SignedI8));
        const bool bf16_g128_i8 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                  (c.kind == static_cast<uint32_t>(Kind::SignedI8));
        const bool unit_ws = (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32)) && (c.scale2 == nullptr);
        const uint32_t nkb256 = c.nkb >> 1;
        const auto* s1_u8 = static_cast<const uint8_t*>(c.scale);
        const auto* s_bf16 = static_cast<const uint16_t*>(c.scale);

        float acc[kMPass * 2][2][8] = {};
        float ws0 = 1.0f;
        float ws1 = 1.0f;
        using s8f = xe::wmma::s8f;

        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> cur_r{};
        [[maybe_unused]] RawUnit<(B < 8 ? B : 2), true> nxt_r{};
        if constexpr (B < 8) {
            if (c.nkb > 0u) {
                cur_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, dec_rt, 0u, static_cast<uint32_t>(lane), true);
            }
        }

        const size_t a0_row = static_cast<size_t>(row_base + lo) * kSaLd;
        const size_t a1_row = static_cast<size_t>(row_base + 16 + lo) * kSaLd;
        const size_t b_row = static_cast<size_t>(lo) * kTrLd;
        const uint32_t a_rr = static_cast<uint32_t>(lid >> 3);
        const uint32_t a_c16 = static_cast<uint32_t>(lid & 7);
        const uint32_t nrows_pad = ((re.nrows + 15u) / 16u) * 16u;
        const int32_t a_tok0 = s_tok[a_rr];
        const bool a_live0 = (a_rr < nrows_pad);
        const int32_t a_tok1 = (BM >= 128) ? s_tok[a_rr + 64u] : -1;
        const bool a_live1 = (BM >= 128) && ((a_rr + 64u) < nrows_pad);

        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            if (lid < BM && (!g256 || (kb & 1u) == 0u)) {
                const int32_t tok = s_tok[lid];
                s_xs[lid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
            }
            if (a_live0) {
                const u32x4 v =
                    (a_tok0 >= 0)
                        ? *reinterpret_cast<const u32x4*>(
                              a.xq + static_cast<size_t>(a_tok0) * static_cast<size_t>(c.K) + k0 +
                              static_cast<size_t>(a_c16) * 16u)
                        : u32x4{0u, 0u, 0u, 0u};
                auto* dst2 =
                    reinterpret_cast<u32x2*>(sA + static_cast<size_t>(a_rr) * kSaLd + static_cast<size_t>(a_c16) * 16u);
                dst2[0] = u32x2{v[0], v[1]};
                dst2[1] = u32x2{v[2], v[3]};
            }
            if constexpr (BM >= 128) {
                if (a_live1) {
                    const u32x4 v =
                        (a_tok1 >= 0)
                            ? *reinterpret_cast<const u32x4*>(
                                  a.xq + static_cast<size_t>(a_tok1) * static_cast<size_t>(c.K) + k0 +
                                  static_cast<size_t>(a_c16) * 16u)
                            : u32x4{0u, 0u, 0u, 0u};
                    auto* dst2 = reinterpret_cast<u32x2*>(sA + static_cast<size_t>(a_rr + 64u) * kSaLd +
                                                          static_cast<size_t>(a_c16) * 16u);
                    dst2[0] = u32x2{v[0], v[1]};
                    dst2[1] = u32x2{v[2], v[3]};
                }
            }
            if constexpr (B < 8) {
                if (kb + 1u < c.nkb) {
                    nxt_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, dec_rt, kb + 1u,
                                                static_cast<uint32_t>(lane), true);
                }
                decode_raw_to_str32<B, kTrLd, 1>(cur_r, c, lane, s_tr_dec, 0);
                cur_r = nxt_r;
            } else {
                decode_unit_to_str32<B, kTrLd, 1>(c, dec_rt, kb, lane, s_tr_dec, 0);
            }
            sycl::group_barrier(grp);

            if (!unit_ws && (!g256 || (kb & 1u) == 0u)) {
                if (bf16_g128_tiled) {
                    const size_t tb0 = (static_cast<size_t>(r0 >> 4) * c.nkb + kb) * 16u;
                    const size_t tb1 = (static_cast<size_t>(r1 >> 4) * c.nkb + kb) * 16u;
                    ws0 = dev_f32_from_bf16(s_bf16[tb0 + (r0 & 15u)]);
                    ws1 = dev_f32_from_bf16(s_bf16[tb1 + (r1 & 15u)]);
                } else if (bf16_g128_i8) {
                    ws0 = dev_f32_from_bf16(s_bf16[static_cast<size_t>(r0) * c.nkb + kb]);
                    ws1 = dev_f32_from_bf16(s_bf16[static_cast<size_t>(r1) * c.nkb + kb]);
                } else {
                    ws0 = g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r0) * nkb256 + (kb >> 1)])
                               : eval_fold_scale_dyn(c, r0, kb);
                    ws1 = g256 ? static_cast<float>(s1_u8[static_cast<size_t>(r1) * nkb256 + (kb >> 1)])
                               : eval_fold_scale_dyn(c, r1, kb);
                }
            }
            auto run_mp = [&](auto mp_tag, bool live_a, bool live_b) {
                constexpr int MP = decltype(mp_tag)::value;
                if (!live_a) return;
                const size_t mp_off = static_cast<size_t>(MP * 64) * kSaLd;
                xe::wmma::iv8 ch00{0, 0, 0, 0, 0, 0, 0, 0};
                xe::wmma::iv8 ch01{0, 0, 0, 0, 0, 0, 0, 0};
                xe::wmma::iv8 ch10{0, 0, 0, 0, 0, 0, 0, 0};
                xe::wmma::iv8 ch11{0, 0, 0, 0, 0, 0, 0, 0};
                if (live_b) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                        const size_t b_off = b_row + static_cast<size_t>(4 * p + 2 * hi);
                        const size_t a_k = static_cast<size_t>(16 * p + 8 * hi);
#else
                        const size_t b_off = b_row + static_cast<size_t>(4 * p);
                        const size_t a_k = static_cast<size_t>(16 * p);
#endif
                        const s8f a0 = *reinterpret_cast<const s8f*>(sA + mp_off + a0_row + a_k);
                        const s8f a1 = *reinterpret_cast<const s8f*>(sA + mp_off + a1_row + a_k);
                        const s8f b0 = *reinterpret_cast<const s8f*>(s_tr_b0 + b_off);
                        const s8f b1 = *reinterpret_cast<const s8f*>(s_tr_b1 + b_off);
                        ch00 = xe::wmma::mad_s8(a0, b0, ch00);
                        ch01 = xe::wmma::mad_s8(a0, b1, ch01);
                        ch10 = xe::wmma::mad_s8(a1, b0, ch10);
                        ch11 = xe::wmma::mad_s8(a1, b1, ch11);
                    }
                } else {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
#if defined(__GFX12__)
                        const size_t b_off = b_row + static_cast<size_t>(4 * p + 2 * hi);
                        const size_t a_k = static_cast<size_t>(16 * p + 8 * hi);
#else
                        const size_t b_off = b_row + static_cast<size_t>(4 * p);
                        const size_t a_k = static_cast<size_t>(16 * p);
#endif
                        const s8f a0 = *reinterpret_cast<const s8f*>(sA + mp_off + a0_row + a_k);
                        const s8f b0 = *reinterpret_cast<const s8f*>(s_tr_b0 + b_off);
                        const s8f b1 = *reinterpret_cast<const s8f*>(s_tr_b1 + b_off);
                        ch00 = xe::wmma::mad_s8(a0, b0, ch00);
                        ch01 = xe::wmma::mad_s8(a0, b1, ch01);
                    }
                }
                const int mbase = MP * 64 + row_base;
                if (unit_ws) {
#pragma unroll
                    for (int e8 = 0; e8 < 8; ++e8) {
                        const int rr0 = mbase + xe::wmma::row_of(hi, e8);
                        const float as0 = s_xs[rr0];
                        acc[MP * 2 + 0][0][e8] = sycl::fma(static_cast<float>(ch00[e8]), as0, acc[MP * 2 + 0][0][e8]);
                        acc[MP * 2 + 0][1][e8] = sycl::fma(static_cast<float>(ch01[e8]), as0, acc[MP * 2 + 0][1][e8]);
                        if (live_b) {
                            const int rr1 = mbase + 16 + xe::wmma::row_of(hi, e8);
                            const float as1 = s_xs[rr1];
                            acc[MP * 2 + 1][0][e8] =
                                sycl::fma(static_cast<float>(ch10[e8]), as1, acc[MP * 2 + 1][0][e8]);
                            acc[MP * 2 + 1][1][e8] =
                                sycl::fma(static_cast<float>(ch11[e8]), as1, acc[MP * 2 + 1][1][e8]);
                        }
                    }
                } else {
#pragma unroll
                    for (int e8 = 0; e8 < 8; ++e8) {
                        const int rr0 = mbase + xe::wmma::row_of(hi, e8);
                        const float as0 = s_xs[rr0];
                        acc[MP * 2 + 0][0][e8] =
                            sycl::fma(static_cast<float>(ch00[e8]), ws0 * as0, acc[MP * 2 + 0][0][e8]);
                        acc[MP * 2 + 0][1][e8] =
                            sycl::fma(static_cast<float>(ch01[e8]), ws1 * as0, acc[MP * 2 + 0][1][e8]);
                        if (live_b) {
                            const int rr1 = mbase + 16 + xe::wmma::row_of(hi, e8);
                            const float as1 = s_xs[rr1];
                            acc[MP * 2 + 1][0][e8] =
                                sycl::fma(static_cast<float>(ch10[e8]), ws0 * as1, acc[MP * 2 + 1][0][e8]);
                            acc[MP * 2 + 1][1][e8] =
                                sycl::fma(static_cast<float>(ch11[e8]), ws1 * as1, acc[MP * 2 + 1][1][e8]);
                        }
                    }
                }
            };
            run_mp(std::integral_constant<int, 0>{}, m0_live, m0b_live);
            if constexpr (kMPass > 1) {
                run_mp(std::integral_constant<int, 1>{}, m1_live, m1b_live);
            }
            sycl::group_barrier(grp);
        }

        // Epilogue: 64 rows per pass into dual 16 KiB LDS tiles (32 KiB total, reusing s_xs+sA+s_tr).
        auto* s_epi_g = reinterpret_cast<uint16_t*>(base_u8 + kTokBytes);
        auto* s_epi_u = s_epi_g + static_cast<size_t>(64) * BN_OUT;
        auto* s_epi_my = is_up ? s_epi_u : s_epi_g;
        const float rsc0 = (bf16_g128_tiled || bf16_g128_i8)
                               ? 1.0f
                               : (g256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r0])
                                       : eval_row_scale_dyn(c, r0));
        const float rsc1 = (bf16_g128_tiled || bf16_g128_i8)
                               ? 1.0f
                               : (g256 ? dev_f32_from_bf16(static_cast<const uint16_t*>(c.scale2)[r1])
                                       : eval_row_scale_dyn(c, r1));
        const uint32_t col0 = tn * 128u + static_cast<uint32_t>(lane) * 4u;
        float sm0 = 1.0f, sm1 = 1.0f, sm2 = 1.0f, sm3 = 1.0f;
        if (a.act_rotated && a.xform_smooth_inv != nullptr) {
            sm0 = a.xform_smooth_inv[col0 + 0u];
            sm1 = a.xform_smooth_inv[col0 + 1u];
            sm2 = a.xform_smooth_inv[col0 + 2u];
            sm3 = a.xform_smooth_inv[col0 + 3u];
        }
        uint32_t sn_bits = 0u;
        if (a.act_rotated && a.xform_sign != nullptr) {
            sn_bits = (static_cast<uint32_t>(a.xform_sign[col0 >> 3]) >> (col0 & 7u)) & 0xFu;
        }
        auto run_epi_pass = [&](auto mp_tag, bool live_a, bool live_b) {
            constexpr int MP = decltype(mp_tag)::value;
            const uint32_t r_off = static_cast<uint32_t>(MP * 64);
            if (r_off >= re.nrows) return;
            if (live_a) {
#pragma unroll
                for (int e8 = 0; e8 < 8; ++e8) {
                    const uint32_t rl0 = static_cast<uint32_t>(row_base + xe::wmma::row_of(hi, e8));
                    const uint32_t rr0 = r_off + rl0;
                    if (rr0 < re.nrows) {
                        const bool valid0 = (s_tok[rr0] >= 0);
                        s_epi_my[static_cast<size_t>(rl0) * BN_OUT + col_loc0] =
                            valid0 ? dev_bf16_from_f32(acc[MP * 2 + 0][0][e8] * rsc0) : static_cast<uint16_t>(0u);
                        s_epi_my[static_cast<size_t>(rl0) * BN_OUT + col_loc1] =
                            valid0 ? dev_bf16_from_f32(acc[MP * 2 + 0][1][e8] * rsc1) : static_cast<uint16_t>(0u);
                    }
                    if (live_b) {
                        const uint32_t rl1 = static_cast<uint32_t>(row_base + 16 + xe::wmma::row_of(hi, e8));
                        const uint32_t rr1 = r_off + rl1;
                        if (rr1 < re.nrows) {
                            const bool valid1 = (s_tok[rr1] >= 0);
                            s_epi_my[static_cast<size_t>(rl1) * BN_OUT + col_loc0] =
                                valid1 ? dev_bf16_from_f32(acc[MP * 2 + 1][0][e8] * rsc0) : static_cast<uint16_t>(0u);
                            s_epi_my[static_cast<size_t>(rl1) * BN_OUT + col_loc1] =
                                valid1 ? dev_bf16_from_f32(acc[MP * 2 + 1][1][e8] * rsc1) : static_cast<uint16_t>(0u);
                        }
                    }
                }
            }
            sycl::group_barrier(grp);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint32_t rl = static_cast<uint32_t>(sgid * 4 + ri);
                const uint32_t rr = r_off + rl;
                if (rr < re.nrows) {
                    const size_t row_off = static_cast<size_t>(rl) * BN_OUT + static_cast<size_t>(lane) * 4u;
                    const u32x2 g2 = *reinterpret_cast<const u32x2*>(s_epi_g + row_off);
                    const u32x2 u2 = *reinterpret_cast<const u32x2*>(s_epi_u + row_off);
                    auto swiglu_bf_u16 = [](uint16_t gh, uint16_t uh) noexcept -> uint16_t {
                        const float gv = dev_f32_from_bf16(gh);
                        const float uv = dev_f32_from_bf16(uh);
                        return dev_bf16_from_f32((gv / (1.0f + sycl::exp(-gv))) * uv);
                    };
                    const uint16_t h0 =
                        swiglu_bf_u16(static_cast<uint16_t>(g2[0] & 0xFFFFu), static_cast<uint16_t>(u2[0] & 0xFFFFu));
                    const uint16_t h1 =
                        swiglu_bf_u16(static_cast<uint16_t>(g2[0] >> 16), static_cast<uint16_t>(u2[0] >> 16));
                    const uint16_t h2 =
                        swiglu_bf_u16(static_cast<uint16_t>(g2[1] & 0xFFFFu), static_cast<uint16_t>(u2[1] & 0xFFFFu));
                    const uint16_t h3 =
                        swiglu_bf_u16(static_cast<uint16_t>(g2[1] >> 16), static_cast<uint16_t>(u2[1] >> 16));
                    if (a.act_out_bf16 != nullptr) {
                        const size_t row_abs = static_cast<size_t>(re.rs + rr);
                        *reinterpret_cast<u32x2*>(a.act_out_bf16 + row_abs * static_cast<size_t>(a.inter) +
                                                  static_cast<size_t>(tn) * 128u + static_cast<size_t>(lane) * 4u) =
                            u32x2{static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                                  static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16)};
                        continue;
                    }
                    float v[4] = {dev_f32_from_bf16(h0), dev_f32_from_bf16(h1), dev_f32_from_bf16(h2),
                                  dev_f32_from_bf16(h3)};
                    if (a.act_rotated) {
                        if (a.xform_smooth_inv != nullptr) {
                            v[0] *= sm0;
                            v[1] *= sm1;
                            v[2] *= sm2;
                            v[3] *= sm3;
                        }
                        if (sn_bits != 0u) {
                            if (sn_bits & 1u) v[0] = -v[0];
                            if (sn_bits & 2u) v[1] = -v[1];
                            if (sn_bits & 4u) v[2] = -v[2];
                            if (sn_bits & 8u) v[3] = -v[3];
                        }
                        xe::hadamard_sub_group_block_vec4<kBlockK, 32>(sg, lane, v);
                        if (a.act_scale != 1.0f) {
                            v[0] *= a.act_scale;
                            v[1] *= a.act_scale;
                            v[2] *= a.act_scale;
                            v[3] *= a.act_scale;
                        }
                    }
                    float amax = sycl::fmax(sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])),
                                            sycl::fmax(sycl::fabs(v[2]), sycl::fabs(v[3])));
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (a.zero_empty_scale ? 0.0f : 1.0f);
                    const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                    const uint32_t b0 = static_cast<uint8_t>(dev_quant_i8(v[0] * inv));
                    const uint32_t b1 = static_cast<uint8_t>(dev_quant_i8(v[1] * inv));
                    const uint32_t b2 = static_cast<uint8_t>(dev_quant_i8(v[2] * inv));
                    const uint32_t b3 = static_cast<uint8_t>(dev_quant_i8(v[3] * inv));
                    const size_t row_abs = static_cast<size_t>(re.rs + rr);
                    *reinterpret_cast<uint32_t*>(a.h_q + row_abs * static_cast<size_t>(a.inter) +
                                                 static_cast<size_t>(tn) * 128u + static_cast<size_t>(lane) * 4u) =
                        pack4_i8(b0, b1, b2, b3);
                    if (lane == 0) a.h_s[row_abs * static_cast<size_t>(ngrp_h) + static_cast<size_t>(tn)] = sc;
                }
            }
            if constexpr (MP + 1 < kMPass) sycl::group_barrier(grp);
        };
        run_epi_pass(std::integral_constant<int, 0>{}, m0_live, m0b_live);
        if constexpr (kMPass > 1) {
            run_epi_pass(std::integral_constant<int, 1>{}, m1_live, m1b_live);
        }
#else
        (void) it;
#endif
    }
};

// ---- 4c. NVIDIA sm_80+ mma.sync.m16n8k32 (BM = 8 * NB * NSGM, BN = 64, 2-stage cp.async) ----

template<int B, int NB = 4, int NSGM = 1>
struct IqrMoeNvKernel {
    static constexpr int kLanes = NSGM * 128;  // 4 * NSGM warps
    static constexpr int BN = 64;
    static constexpr int BM_SG = NB * 8;
    static constexpr int BM = BM_SG * NSGM;
    static constexpr int kTokBytes = BM * 4;
    static constexpr int kXsBytes = BM * 4;
    static constexpr int kTrLd = 36;
    static constexpr int kTrStages = (B == 8 && BM <= 64) ? 2 : 1;
    static constexpr int kTrStageBytes = 4 * 16 * kTrLd * 4;  // 9216 B (shared across NSGM)
    static constexpr int kTrBytes = kTrStages * kTrStageBytes;
    static constexpr int kStageBytes = BM * kBlockK;
    static constexpr int kLocal = kTokBytes + kXsBytes + kTrBytes + 2 * kStageBytes;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m_sg = sgid >> 2;
        const int n_sg = sgid & 3;
        const int row_base = m_sg * BM_SG;
        const int gi = lane >> 2;
        const int tig = lane & 3;
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        auto* base_u8 = lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tok = reinterpret_cast<int32_t*>(base_u8);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kTokBytes);
        auto* s_tr_base = base_u8 + kTokBytes + kXsBytes;
        auto* s_xq_base = reinterpret_cast<int8_t*>(s_tr_base + kTrBytes);

        load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
        sycl::group_barrier(grp);

        const uint32_t rt = tn * 4u + static_cast<uint32_t>(n_sg);
        const uint32_t row0 = rt * 16u;
        const uint32_t r0 = row0 + static_cast<uint32_t>(gi);
        const uint32_t r1 = r0 + 8u;
        const bool sg_live = (row0 < c.N);
        const bool m_live = static_cast<uint32_t>(row_base) < re.nrows;
        const bool row_only_scale =
            (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && c.scale2 == nullptr);
        [[maybe_unused]] const bool bf16_g128_i8 =
            (B == 8) && (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128));

        constexpr int kChunks = (BM * kBlockK) / 16;
        const int raw_chunks = static_cast<int>(((re.nrows + 15u) / 16u) * 16u * 8u);
        const int live_chunks = (raw_chunks < kChunks) ? raw_chunks : kChunks;
        auto issue_xq = [&](uint32_t kb, int stage) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            int8_t* dst = s_xq_base + static_cast<size_t>(stage) * kStageBytes;
            for (int ch = lid; ch < live_chunks; ch += kLanes) {
                const int rr = ch >> 3;
                const int c16 = ch & 7;
                const int swz = c16 ^ (rr & 7);
                const int32_t tok = s_tok[rr];
                const bool ok = tok >= 0;
                const size_t off = ok ? (static_cast<size_t>(tok) * static_cast<size_t>(c.K) + k0 +
                                         static_cast<size_t>(c16) * 16u)
                                      : 0u;
                xe::nv::cp_async_cg(dst + static_cast<size_t>(rr * kBlockK + swz * 16), a.xq + off, ok);
            }
            if constexpr (B == 8 && kTrStages == 2) {
                if (sg_live) {
                    const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
                    auto* s_tr_dst = reinterpret_cast<uint32_t*>(s_tr_base + static_cast<size_t>(stage) * kTrStageBytes) +
                                     static_cast<size_t>(n_sg) * (size_t{16} * static_cast<size_t>(kTrLd));
                    const int dr = lane >> 3;
                    const int c16 = lane & 7;
#pragma unroll
                    for (int rr = m_sg * 4; rr < 16; rr += NSGM * 4) {
                        const uint32_t r = row0 + static_cast<uint32_t>(rr + dr);
                        const bool ok = (r < c.N);
                        uint32_t* wdst =
                            s_tr_dst + static_cast<size_t>(rr + dr) * kTrLd + static_cast<size_t>(c16) * 4u;
                        xe::nv::cp_async_cg(
                            wdst,
                            ok ? (w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                  static_cast<size_t>(c16) * 16u)
                               : w8,
                            ok);
                    }
                }
            }
            xe::nv::cp_async_commit();
        };

        float acc[NB][4] = {};
        if (c.nkb > 0u) {
            issue_xq(0u, 0);
            xe::nv::cp_async_wait<0>();
            sycl::group_barrier(grp);
        }

        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const int stage = static_cast<int>(kb & 1u);
            if (kb + 1u < c.nkb) issue_xq(kb + 1u, stage ^ 1);
            for (int r = lid; r < BM; r += kLanes) {
                const int32_t tok = s_tok[r];
                s_xs[r] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
            }
            auto* s_tr = reinterpret_cast<uint32_t*>(
                             s_tr_base + static_cast<size_t>(kTrStages == 2 ? stage : 0) * kTrStageBytes) +
                         static_cast<size_t>(n_sg) * (size_t{16} * static_cast<size_t>(kTrLd));
            if constexpr (!(B == 8 && kTrStages == 2)) {
                if (sg_live) decode_unit_to_str32<B, kTrLd, NSGM>(c, rt, kb, lane, s_tr, m_sg);
            }
            sycl::group_barrier(grp);

            if (sg_live && m_live) {
                const int8_t* s_cur = s_xq_base + static_cast<size_t>(stage) * kStageBytes;
                int dh[NB][4] = {};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t af[4];
                    xe::nv::ldsm4(af, xe::nv::smem_addr(s_tr + static_cast<size_t>(l_row) * kTrLd +
                                                        static_cast<size_t>(2 * p + l_hi) * 4u));
                    const int col_c = 2 * p + l_hi;
#pragma unroll
                    for (int np = 0; np < NB / 2; ++np) {
                        const int r_local = row_base + np * 16;
                        if (static_cast<uint32_t>(r_local) < re.nrows) {
                            const int rr = r_local + l_row;
                            const int swz = col_c ^ (rr & 7);
                            uint32_t bf[4];
                            xe::nv::ldsm4(bf, xe::nv::smem_addr(s_cur + static_cast<size_t>(rr * kBlockK + swz * 16)));
                            xe::nv::mma_s8(dh[2 * np + 0], af, bf[0], bf[2]);
                            xe::nv::mma_s8(dh[2 * np + 1], af, bf[1], bf[3]);
                        }
                    }
                }

                if (row_only_scale) {
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        const int rr0 = row_base + 8 * nb + 2 * tig;
                        const float as0 = s_xs[rr0];
                        const float as1 = s_xs[rr0 + 1];
                        acc[nb][0] = sycl::fma(nv_exact_float(dh[nb][0]), as0, acc[nb][0]);
                        acc[nb][2] = sycl::fma(nv_exact_float(dh[nb][2]), as0, acc[nb][2]);
                        acc[nb][1] = sycl::fma(nv_exact_float(dh[nb][1]), as1, acc[nb][1]);
                        acc[nb][3] = sycl::fma(nv_exact_float(dh[nb][3]), as1, acc[nb][3]);
                    }
                } else {
                    float ws0, ws1;
                    if constexpr (B == 8) {
                        if (bf16_g128_i8) {
                            const auto* s_bf16 = static_cast<const uint16_t*>(c.scale);
                            ws0 = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r0) * c.nkb + kb]) : 0.0f;
                            ws1 = (r1 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r1) * c.nkb + kb]) : 0.0f;
                        } else {
                            ws0 = (r0 < c.N) ? eval_fold_scale_dyn(c, r0, kb) : 0.0f;
                            ws1 = (r1 < c.N) ? eval_fold_scale_dyn(c, r1, kb) : 0.0f;
                        }
                    } else {
                        ws0 = (r0 < c.N) ? eval_fold_scale_dyn(c, r0, kb) : 0.0f;
                        ws1 = (r1 < c.N) ? eval_fold_scale_dyn(c, r1, kb) : 0.0f;
                    }
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        const int rr0 = row_base + 8 * nb + 2 * tig;
                        const float as0 = s_xs[rr0];
                        const float as1 = s_xs[rr0 + 1];
                        acc[nb][0] = sycl::fma(nv_exact_float(dh[nb][0]), ws0 * as0, acc[nb][0]);
                        acc[nb][2] = sycl::fma(nv_exact_float(dh[nb][2]), ws1 * as0, acc[nb][2]);
                        acc[nb][1] = sycl::fma(nv_exact_float(dh[nb][1]), ws0 * as1, acc[nb][1]);
                        acc[nb][3] = sycl::fma(nv_exact_float(dh[nb][3]), ws1 * as1, acc[nb][3]);
                    }
                }
            }
            if (kb + 1u < c.nkb) {
                xe::nv::cp_async_wait<0>();
                sycl::group_barrier(grp);
            }
        }

        if (sg_live && m_live) {
            const float rsc0 = (r0 < c.N) ? eval_row_scale_dyn(c, r0) : 0.0f;
            const float rsc1 = (r1 < c.N) ? eval_row_scale_dyn(c, r1) : 0.0f;
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                const uint32_t rr0 = static_cast<uint32_t>(row_base + 8 * nb + 2 * tig);
                const uint32_t rr1 = rr0 + 1u;
                if (rr0 < re.nrows) {
                    const bool ok0 = s_tok[rr0] >= 0;
                    if (r0 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, r0, ok0 ? (acc[nb][0] * rsc0) : 0.0f);
                    if (r1 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr0, r1, ok0 ? (acc[nb][2] * rsc1) : 0.0f);
                }
                if (rr1 < re.nrows) {
                    const bool ok1 = s_tok[rr1] >= 0;
                    if (r0 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, r0, ok1 ? (acc[nb][1] * rsc0) : 0.0f);
                    if (r1 < c.N) store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr1, r1, ok1 ? (acc[nb][3] * rsc1) : 0.0f);
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// High-throughput NVIDIA sm_80+ grouped MoE kernel (BM = 64 or 128, BN = 128, BK = 128, 8 warps = 256 threads):
// - All 8 warps cooperatively prefetch and decode 8 x 16 = 128 weight rows into XOR-swizzled sB (16 KiB).
// - 2-stage cp.async XOR-swizzled sA (2 x 64 x 128 = 16 KiB) overlaps global activation loads with weight decode;
//   for BM = 128, stages 0 and 1 hold the lower/upper 64-row passes reusing the single decoded sB panel (33 KiB SMEM).
// - Epilogue transposes C[N, M] -> Y[M, N] through SMEM for 100% coalesced 128-bit BF16 / FP32 global stores.
template<int G, int KBITS>
inline void decode_madg_raw_to_sb_nv(const MadgRawUnit<G, KBITS>& raw, const DevCtx& c, int warp, int dec_c16,
                                     int dec_sub, uint32_t* sB_u32) noexcept {
    constexpr int kS = MadgRawUnit<G, KBITS>::kS;
    constexpr int kPrev = MadgRawUnit<G, KBITS>::kPrev;
    constexpr uint32_t kCodeMask = (1u << static_cast<unsigned>(KBITS)) - 1u;
    constexpr uint32_t kStMask = 0xFFFu;
    uint32_t st[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int p = 0; p < kPrev; ++p) {
        const uint32_t pk = raw.prev[p];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
        }
    }
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        const uint32_t pk = raw.cur[s];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t code = (pk >> static_cast<unsigned>(e * KBITS)) & kCodeMask;
            st[e] = ((st[e] << static_cast<unsigned>(KBITS)) | code) & kStMask;
        }
#pragma unroll
        for (int j = 0; j < G; ++j) {
            const uint32_t aj = c.mad_a_g[j];
            const uint32_t bj = c.mad_b_g[j];
            uint32_t v[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint32_t h = mad_hash24(st[e], aj, bj);
                v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
            }
            const int br = warp * 16 + s * G + j;
            const int sw = dec_c16 ^ (br & 7);
            sB_u32[static_cast<size_t>(br * 32 + sw * 4 + dec_sub)] = pack4_i8(v[0], v[1], v[2], v[3]);
        }
    }
}

template<int B, int BM_ = 64>
struct IqrMoeNv128Kernel {
    static_assert(BM_ == 64 || BM_ == 128, "IqrMoeNv128Kernel supports BM = 64 or 128");
    static constexpr int kLanes = 256;       // 8 warps: 2 M-warps (32 tok/pass) x 4 N-warps (32 cols)
    static constexpr int BN = 128;
    static constexpr int BM = BM_;
    static constexpr int kPasses = BM / 64;  // 1 or 2
    static constexpr int kTokBytes = BM * 4;
    static constexpr int kXsBytes = BM * 4;
    static constexpr int kCtxBytes = (kPasses == 1) ? 256 : 0;
    static_assert(kCtxBytes == 0 || sizeof(DevCtx) + sizeof(int32_t) <= static_cast<size_t>(kCtxBytes),
                  "DevCtx fits in SMEM slice");
    static constexpr int kSaPassBytes = 64 * kBlockK;   // 8192 B
    static constexpr int kSaBytes = (kPasses == 1) ? kSaPassBytes : (2 * kSaPassBytes);
    static constexpr int kSbBytes = BN * kBlockK;       // 16384 B
    static constexpr int kLocal = kTokBytes + kXsBytes + kCtxBytes + kSaBytes + kSbBytes;  // 25344 B / 33792 B
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const { body(it); }

    [[clang::always_inline]] void body(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int warp = lid >> 5;   // 0..7
        const int lane = lid & 31;   // 0..31
        const int wm = warp >> 2;    // 0..1 (32 tokens)
        const int wn = warp & 3;     // 0..3 (32 cols)
        const int gi = lane >> 2;    // 0..7
        const int tig = lane & 3;    // 0..3
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }

        auto* base_u8 = lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tok = reinterpret_cast<int32_t*>(base_u8);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kTokBytes);
        [[maybe_unused]] auto* s_c = reinterpret_cast<DevCtx*>(base_u8 + kTokBytes + kXsBytes);
        auto* sA_base = base_u8 + kTokBytes + kXsBytes + kCtxBytes;
        auto* sB = sA_base + kSaBytes;
        [[maybe_unused]] auto* sB_u32 = reinterpret_cast<uint32_t*>(sB);

        DevCtx c_reg{};
        if constexpr (kPasses == 1) {
            if (lid == 0) {
                DevCtx tmp{};
                const bool ok = resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), tmp);
                *s_c = tmp;
                *reinterpret_cast<int32_t*>(s_c + 1) = ok ? 1 : 0;
            }
            load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
            sycl::group_barrier(grp);
            if (*reinterpret_cast<const int32_t*>(s_c + 1) == 0) return;
        } else {
            if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c_reg)) return;
            load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
            sycl::group_barrier(grp);
        }
        auto ctx = [&]() noexcept -> const DevCtx& {
            if constexpr (kPasses == 1) return *s_c;
            else return c_reg;
        };

        const uint32_t n_base = tn * static_cast<uint32_t>(BN);
        [[maybe_unused]] const uint32_t rt_w = tn * 8u + static_cast<uint32_t>(warp);
        [[maybe_unused]] const int dec_c16 = lane >> 2;
        [[maybe_unused]] const int dec_sub = lane & 3;
        [[maybe_unused]] const bool has_p1 = (kPasses == 2) && (re.nrows > 64u);

        const int ld_r0 = lid >> 3;        // 0..31
        const int ld_r1 = ld_r0 + 32;      // 32..63
        const int ld_c16 = lid & 7;        // 0..7
        const int sw0 = ld_c16 ^ (ld_r0 & 7);
        const int sw1 = ld_c16 ^ (ld_r1 & 7);

        auto issue_sA_pass = [&](uint32_t kb, int pass_row0, int stage) {
            const DevCtx& c = ctx();
            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
            uint8_t* dst = sA_base + static_cast<size_t>(stage) * kSaPassBytes;
            const int32_t tok0 = s_tok[pass_row0 + ld_r0];
            const int32_t tok1 = s_tok[pass_row0 + ld_r1];
            const bool ok0 = tok0 >= 0;
            const bool ok1 = tok1 >= 0;
            xe::nv::cp_async_cg(dst + static_cast<size_t>(ld_r0 * kBlockK + sw0 * 16),
                                ok0 ? (a.xq + static_cast<size_t>(tok0) * static_cast<size_t>(c.K) + k0) : a.xq, ok0);
            xe::nv::cp_async_cg(dst + static_cast<size_t>(ld_r1 * kBlockK + sw1 * 16),
                                ok1 ? (a.xq + static_cast<size_t>(tok1) * static_cast<size_t>(c.K) + k0) : a.xq, ok1);
            xe::nv::cp_async_commit();
        };

        auto decode_w_to_sB = [&](uint32_t kb, const auto& cur_r, const auto& cur_mg) {
            const DevCtx& c = ctx();
            const bool w_live = (rt_w * 16u < c.N);
            if constexpr (B == 8) {
                (void) cur_r;
                (void) cur_mg;
                const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
                const size_t k0 = static_cast<size_t>(kb) * kBlockK;
#pragma unroll
                for (int it4 = 0; it4 < 4; ++it4) {
                    const int idx = lid + it4 * kLanes;
                    const int br = idx >> 3;
                    const int c16 = idx & 7;
                    const int sw = c16 ^ (br & 7);
                    const uint32_t r = n_base + static_cast<uint32_t>(br);
                    const bool ok = r < c.N;
                    xe::nv::cp_async_cg(
                        sB + static_cast<size_t>(br * kBlockK + sw * 16),
                        ok ? (w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                              static_cast<size_t>(c16) * 16u)
                           : w8,
                        ok);
                }
                xe::nv::cp_async_commit();
            } else if constexpr (is_madg_b(B)) {
                (void) kb;
                (void) cur_r;
                if (w_live) {
                    decode_madg_raw_to_sb_nv<madg_g_of(B), madg_k_of(B)>(cur_mg, c, warp, dec_c16, dec_sub, sB_u32);
                } else {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int br = warp * 16 + r;
                        const int sw = dec_c16 ^ (br & 7);
                        sB_u32[static_cast<size_t>(br * 32 + sw * 4 + dec_sub)] = 0u;
                    }
                }
            } else {
                (void) kb;
                (void) cur_mg;
                if (w_live) {
                    const uint32_t st_mask = (1u << c.state_bits) - 1u;
                    const uint32_t a24 = c.mad_a24;
                    const uint32_t mb = c.mad_b;
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(cur_r, cw);
                    build_trellis_mids<B>(cw, mw);
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        uint32_t v[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t h = mad_hash32(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                            v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                        }
                        const int br = warp * 16 + (15 - q);
                        const int sw = dec_c16 ^ (br & 7);
                        sB_u32[static_cast<size_t>(br * 32 + sw * 4 + dec_sub)] = pack4_i8(v[0], v[1], v[2], v[3]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 16; ++q) {
                        const int br = warp * 16 + q;
                        const int sw = dec_c16 ^ (br & 7);
                        sB_u32[static_cast<size_t>(br * 32 + sw * 4 + dec_sub)] = 0u;
                    }
                }
            }
        };

        auto run_mma_pass = [&](const uint8_t* sA, int pass_row0, uint32_t kb, float (&acc_p)[2][4][4]) {
            const DevCtx& c = ctx();
            int d[2][4][4] = {};
#pragma unroll 1
            for (int kk = 0; kk < 4; ++kk) {
                const int col_c = kk * 2 + l_hi;
                uint32_t af[2][4];
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const int br = wn * 32 + nr * 16 + l_row;
                    const int sw = col_c ^ (br & 7);
                    xe::nv::ldsm4(af[nr], xe::nv::smem_addr(sB + static_cast<size_t>(br * kBlockK + sw * 16)));
                }
#pragma unroll
                for (int mp = 0; mp < 2; ++mp) {
                    const int ar = wm * 32 + mp * 16 + l_row;
                    const int sw = col_c ^ (ar & 7);
                    uint32_t bf[4];
                    xe::nv::ldsm4(bf, xe::nv::smem_addr(sA + static_cast<size_t>(ar * kBlockK + sw * 16)));
                    xe::nv::mma_s8(d[0][2 * mp + 0], af[0], bf[0], bf[2]);
                    xe::nv::mma_s8(d[1][2 * mp + 0], af[1], bf[0], bf[2]);
                    xe::nv::mma_s8(d[0][2 * mp + 1], af[0], bf[1], bf[3]);
                    xe::nv::mma_s8(d[1][2 * mp + 1], af[1], bf[1], bf[3]);
                }
            }

            const bool row_only_scale =
                (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && c.scale2 == nullptr);
            if (row_only_scale) {
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int rr0 = pass_row0 + wm * 32 + mr * 8 + 2 * tig;
                    const float as0 = s_xs[rr0];
                    const float as1 = s_xs[rr0 + 1];
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        acc_p[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), as0, acc_p[nr][mr][0]);
                        acc_p[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), as0, acc_p[nr][mr][2]);
                        acc_p[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), as1, acc_p[nr][mr][1]);
                        acc_p[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), as1, acc_p[nr][mr][3]);
                    }
                }
            } else {
                const bool bf16_g128_tiled = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                             (c.kind != static_cast<uint32_t>(Kind::SignedI8));
                const bool bf16_g128_i8 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                          (c.kind == static_cast<uint32_t>(Kind::SignedI8));
                const auto* s_bf16 = static_cast<const uint16_t*>(c.scale);
                float ws0[2], ws1[2];
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const uint32_t r0 = n_base + static_cast<uint32_t>(wn * 32 + nr * 16 + gi);
                    const uint32_t r1 = r0 + 8u;
                    if (bf16_g128_tiled) {
                        const size_t tb0 = (static_cast<size_t>(r0 >> 4) * c.nkb + kb) * 16u;
                        ws0[nr] = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[tb0 + (r0 & 15u)]) : 0.0f;
                        ws1[nr] = (r1 < c.N) ? dev_f32_from_bf16(s_bf16[tb0 + (r1 & 15u)]) : 0.0f;
                    } else if (bf16_g128_i8) {
                        ws0[nr] = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r0) * c.nkb + kb]) : 0.0f;
                        ws1[nr] = (r1 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r1) * c.nkb + kb]) : 0.0f;
                    } else {
                        ws0[nr] = (r0 < c.N) ? eval_fold_scale_dyn(c, r0, kb) : 0.0f;
                        ws1[nr] = (r1 < c.N) ? eval_fold_scale_dyn(c, r1, kb) : 0.0f;
                    }
                }
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int rr0 = pass_row0 + wm * 32 + mr * 8 + 2 * tig;
                    const float as0 = s_xs[rr0];
                    const float as1 = s_xs[rr0 + 1];
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        acc_p[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), ws0[nr] * as0, acc_p[nr][mr][0]);
                        acc_p[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), ws1[nr] * as0, acc_p[nr][mr][2]);
                        acc_p[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), ws0[nr] * as1, acc_p[nr][mr][1]);
                        acc_p[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), ws1[nr] * as1, acc_p[nr][mr][3]);
                    }
                }
            }
        };

        float acc[kPasses][2][4][4] = {};
        const uint32_t nkb = ctx().nkb;
        if (nkb > 0u) {
            if constexpr (kPasses == 1) {
                for (uint32_t kb = 0u; kb < nkb; ++kb) {
                    const DevCtx& c = ctx();
                    const bool w_live = (rt_w * 16u < c.N);
                    issue_sA_pass(kb, 0, 0);
                    if (lid < 64) {
                        const int32_t tok = s_tok[lid];
                        s_xs[lid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
                    }
                    if constexpr (B == 8) {
                        RawUnit<2, true> dummy_r{};
                        MadgRawUnit<4, 5> dummy_mg{};
                        decode_w_to_sB(kb, dummy_r, dummy_mg);
                    } else if constexpr (is_madg_b(B)) {
                        RawUnit<2, true> dummy_r{};
                        const auto kb_mg = fetch_madg_unit<madg_g_of(B), madg_k_of(B)>(
                            c.w_u32, c.nkb, c.run_tiles, rt_w, kb, static_cast<uint32_t>(lane), w_live);
                        decode_w_to_sB(kb, dummy_r, kb_mg);
                    } else {
                        MadgRawUnit<4, 5> dummy_mg{};
                        const auto kb_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_w, kb,
                                                              static_cast<uint32_t>(lane), w_live);
                        decode_w_to_sB(kb, kb_r, dummy_mg);
                    }
                    xe::nv::cp_async_wait<0>();
                    sycl::group_barrier(grp);
                    run_mma_pass(sA_base, 0, kb, acc[0]);
                    if (kb + 1u < nkb) sycl::group_barrier(grp);
                }
            } else {
                const DevCtx& c = ctx();
                const bool w_live = (rt_w * 16u < c.N);
                issue_sA_pass(0u, 0, 0);
                if (has_p1) issue_sA_pass(0u, 64, 1);
                RawUnit<(B < 8 ? B : 2), true> cur_r{};
                RawUnit<(B < 8 ? B : 2), true> nxt_r{};
                MadgRawUnit<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> cur_mg{};
                MadgRawUnit<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> nxt_mg{};
                if constexpr (B < 8) {
                    cur_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_w, 0u, static_cast<uint32_t>(lane),
                                                w_live);
                } else if constexpr (is_madg_b(B)) {
                    cur_mg = fetch_madg_unit<madg_g_of(B), madg_k_of(B)>(c.w_u32, c.nkb, c.run_tiles, rt_w, 0u,
                                                                         static_cast<uint32_t>(lane), w_live);
                }
                xe::nv::cp_async_wait<0>();

                for (uint32_t kb = 0u; kb < nkb; ++kb) {
                    if (kb + 1u < nkb) {
                        if constexpr (B < 8) {
                            nxt_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_w, kb + 1u,
                                                        static_cast<uint32_t>(lane), w_live);
                        } else if constexpr (is_madg_b(B)) {
                            nxt_mg = fetch_madg_unit<madg_g_of(B), madg_k_of(B)>(c.w_u32, c.nkb, c.run_tiles, rt_w,
                                                                                 kb + 1u, static_cast<uint32_t>(lane),
                                                                                 w_live);
                        }
                    }
                    if (lid < 128) {
                        const int32_t tok = s_tok[lid];
                        s_xs[lid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
                    }
                    decode_w_to_sB(kb, cur_r, cur_mg);
                    if constexpr (B == 8) xe::nv::cp_async_wait<0>();
                    else if constexpr (B < 8) cur_r = nxt_r;
                    else if constexpr (is_madg_b(B)) cur_mg = nxt_mg;
                    sycl::group_barrier(grp);
                    run_mma_pass(sA_base, 0, kb, acc[0]);
                    if (has_p1) run_mma_pass(sA_base + kSaPassBytes, 64, kb, acc[1]);
                    if (kb + 1u < nkb) {
                        sycl::group_barrier(grp);
                        issue_sA_pass(kb + 1u, 0, 0);
                        if (has_p1) issue_sA_pass(kb + 1u, 64, 1);
                        xe::nv::cp_async_wait<0>();
                    }
                }
            }
        }

        // ---- Coalesced SMEM-transposed epilogue (reuses >= 24 KiB sA + sB) ----
        sycl::group_barrier(grp);
        const DevCtx& c = ctx();
        float rsc0[2], rsc1[2];
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const uint32_t r0 = n_base + static_cast<uint32_t>(wn * 32 + nr * 16 + gi);
            const uint32_t r1 = r0 + 8u;
            rsc0[nr] = (r0 < c.N) ? eval_row_scale_dyn(c, r0) : 0.0f;
            rsc1[nr] = (r1 < c.N) ? eval_row_scale_dyn(c, r1) : 0.0f;
        }

        auto store_pass64 = [&](int pass_row0, const float (&acc_p)[2][4][4]) {
            if (a.y_bf16 != nullptr) {
                constexpr int kEpiLd = 136;  // 64 * 136 * 2 = 17408 B <= 32768 B, bank-conflict free
                auto* s_out16 = reinterpret_cast<uint16_t*>(sA_base);
#pragma unroll
                for (int nr = 0; nr < 2; ++nr) {
                    const int c0 = wn * 32 + nr * 16 + gi;
                    const int c1 = c0 + 8;
#pragma unroll
                    for (int mr = 0; mr < 4; ++mr) {
                        const int rr0 = wm * 32 + mr * 8 + 2 * tig;
                        const int rr1 = rr0 + 1;
                        const bool ok0 = (static_cast<uint32_t>(pass_row0 + rr0) < re.nrows) && (s_tok[pass_row0 + rr0] >= 0);
                        const bool ok1 = (static_cast<uint32_t>(pass_row0 + rr1) < re.nrows) && (s_tok[pass_row0 + rr1] >= 0);
                        s_out16[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c0)] =
                            ok0 ? dev_bf16_from_f32(acc_p[nr][mr][0] * rsc0[nr]) : 0u;
                        s_out16[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c1)] =
                            ok0 ? dev_bf16_from_f32(acc_p[nr][mr][2] * rsc1[nr]) : 0u;
                        s_out16[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c0)] =
                            ok1 ? dev_bf16_from_f32(acc_p[nr][mr][1] * rsc0[nr]) : 0u;
                        s_out16[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c1)] =
                            ok1 ? dev_bf16_from_f32(acc_p[nr][mr][3] * rsc1[nr]) : 0u;
                    }
                }
                sycl::group_barrier(grp);
                const bool fast_u4 = ((c.N & 7u) == 0u) && ((a.ldy & 7) == 0) &&
                                     ((reinterpret_cast<uintptr_t>(a.y_bf16) & 15u) == 0u) &&
                                     (n_base + static_cast<uint32_t>(BN) <= c.N);
                if (fast_u4) {
#pragma unroll
                    for (int it4 = 0; it4 < 4; ++it4) {
                        const int idx = lid + it4 * kLanes;  // 0..1023
                        const int rr_loc = idx >> 4;         // 0..63
                        const int c8 = idx & 15;             // 0..15 (8 BF16 = 16 B)
                        const uint32_t rr = static_cast<uint32_t>(pass_row0 + rr_loc);
                        if (rr < re.nrows) {
                            const u32x4 v = *reinterpret_cast<const u32x4*>(
                                s_out16 + static_cast<size_t>(rr_loc) * kEpiLd + static_cast<size_t>(c8) * 8u);
                            *reinterpret_cast<u32x4*>(
                                a.y_bf16 + static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + n_base +
                                static_cast<size_t>(c8) * 8u) = v;
                        }
                    }
                } else {
                    for (int idx = lid; idx < 64 * BN; idx += kLanes) {
                        const int rr_loc = idx >> 7;
                        const int cc = idx & 127;
                        const uint32_t rr = static_cast<uint32_t>(pass_row0 + rr_loc);
                        const uint32_t col = n_base + static_cast<uint32_t>(cc);
                        if (rr < re.nrows && col < c.N) {
                            a.y_bf16[static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + col] =
                                s_out16[static_cast<size_t>(rr_loc) * kEpiLd + static_cast<size_t>(cc)];
                        }
                    }
                }
            } else {
                constexpr int kEpiLd = 132;  // 32 * 132 * 4 = 16896 B <= 32768 B
                auto* s_out32 = reinterpret_cast<float*>(sA_base);
                const bool fast_f4 = ((c.N & 3u) == 0u) && ((a.ldy & 3) == 0) &&
                                     ((reinterpret_cast<uintptr_t>(a.y_f32) & 15u) == 0u) &&
                                     (n_base + static_cast<uint32_t>(BN) <= c.N);
                for (int half_m = 0; half_m < 2; ++half_m) {
                    if (wm == half_m) {
#pragma unroll
                        for (int nr = 0; nr < 2; ++nr) {
                            const int c0 = wn * 32 + nr * 16 + gi;
                            const int c1 = c0 + 8;
#pragma unroll
                            for (int mr = 0; mr < 4; ++mr) {
                                const int rr0_h = mr * 8 + 2 * tig;
                                const int rr1_h = rr0_h + 1;
                                const int rr0 = half_m * 32 + rr0_h;
                                const int rr1 = rr0 + 1;
                                const bool ok0 =
                                    (static_cast<uint32_t>(pass_row0 + rr0) < re.nrows) && (s_tok[pass_row0 + rr0] >= 0);
                                const bool ok1 =
                                    (static_cast<uint32_t>(pass_row0 + rr1) < re.nrows) && (s_tok[pass_row0 + rr1] >= 0);
                                s_out32[static_cast<size_t>(rr0_h) * kEpiLd + static_cast<size_t>(c0)] =
                                    ok0 ? (acc_p[nr][mr][0] * rsc0[nr]) : 0.0f;
                                s_out32[static_cast<size_t>(rr0_h) * kEpiLd + static_cast<size_t>(c1)] =
                                    ok0 ? (acc_p[nr][mr][2] * rsc1[nr]) : 0.0f;
                                s_out32[static_cast<size_t>(rr1_h) * kEpiLd + static_cast<size_t>(c0)] =
                                    ok1 ? (acc_p[nr][mr][1] * rsc0[nr]) : 0.0f;
                                s_out32[static_cast<size_t>(rr1_h) * kEpiLd + static_cast<size_t>(c1)] =
                                    ok1 ? (acc_p[nr][mr][3] * rsc1[nr]) : 0.0f;
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                    if (fast_f4) {
#pragma unroll
                        for (int it4 = 0; it4 < 4; ++it4) {
                            const int idx = lid + it4 * kLanes;  // 0..1023
                            const int rr_h = idx >> 5;           // 0..31
                            const int c4 = idx & 31;             // 0..31 (4 floats = 16 B)
                            const uint32_t rr = static_cast<uint32_t>(pass_row0 + half_m * 32 + rr_h);
                            if (rr < re.nrows) {
                                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(
                                    s_out32 + static_cast<size_t>(rr_h) * kEpiLd + static_cast<size_t>(c4) * 4u);
                                *reinterpret_cast<sycl::float4*>(
                                    a.y_f32 + static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + n_base +
                                    static_cast<size_t>(c4) * 4u) = v;
                            }
                        }
                    } else {
                        for (int idx = lid; idx < 32 * BN; idx += kLanes) {
                            const int rr_h = idx >> 7;
                            const int cc = idx & 127;
                            const uint32_t rr = static_cast<uint32_t>(pass_row0 + half_m * 32 + rr_h);
                            const uint32_t col = n_base + static_cast<uint32_t>(cc);
                            if (rr < re.nrows && col < c.N) {
                                a.y_f32[static_cast<size_t>(re.rs + rr) * static_cast<size_t>(a.ldy) + col] =
                                    s_out32[static_cast<size_t>(rr_h) * kEpiLd + static_cast<size_t>(cc)];
                            }
                        }
                    }
                    if (half_m == 0) sycl::group_barrier(grp);
                }
            }
        };

        store_pass64(0, acc[0]);
        if constexpr (kPasses == 2) {
            if (has_p1) {
                sycl::group_barrier(grp);
                store_pass64(64, acc[1]);
            }
        }
#else
        (void) it;
#endif
    }
};

// Fused Gate+Up + SwiGLU + FWHT128 + INT8 Grouped MoE Kernel for NVIDIA sm_80+ (BM = 64, pair BN = 128, 16 warps = 512
// threads, 40.5 KiB SMEM <= 48 KiB default static ceiling).
// - Shares single-stage cp.async XOR-swizzled sA (8 KiB, 1x 16 B load per thread) across both Gate (16 KiB) and Up
//   (16 KiB) XOR-swizzled sB panels, cutting activation loads in half and decoding 16 weight units in parallel (1 unit
//   per warp, 32 accumulator regs/thread, 0 B local-memory spill across TrellisMad, TrellisMadG, and SignedI8).
// - Epilogue reuses SMEM as dual 64x136 BF16 tiles (34 KiB, bank-conflict free) so all 16 warps execute SwiGLU +
//   BF16 parity rounding + warp-shuffle FWHT128 + group-128 INT8 quantization directly into (h_q, h_s), eliminating the
//   intermediate gu_out DRAM round-trip and separate MoeActHadQuant kernel launch.
template<int B>
struct IqrMoeNv128GuActKernel {
    static constexpr int kLanes = 512;  // 16 warps: 2 M-warps (32 tok) x 8 N-warps (4 gate + 4 up, 32 cols each)
    static constexpr int BM = 64;
    static constexpr int BN_OUT = 128;
    static constexpr int kTokBytes = BM * 4;              // 256 B
    static constexpr int kXsBytes = BM * 4;               // 256 B
    static constexpr int kSaBytes = BM * kBlockK;         // 8192 B
    static constexpr int kSbHalfBytes = BN_OUT * kBlockK; // 16384 B
    static constexpr int kSbBytes = 2 * kSbHalfBytes;     // 32768 B (gate + up)
    static constexpr int kEpiLd = 136;                    // bank-conflict free BF16 stride
    static constexpr int kLocal = kTokBytes + kXsBytes + kSaBytes + kSbBytes;  // 41472 B (40.5 KiB <= 48 KiB)
    static_assert(kXsBytes + kSaBytes + kSbBytes >= 2 * BM * kEpiLd * 2,
                  "SMEM dual epilogue BF16 tiles fit in s_xs + sA + sB");
    MoeGuActMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_NV_MMA
        const uint32_t n_runs = a.counts[1];
        const uint32_t n_tn = a.inter / static_cast<uint32_t>(BN_OUT);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int warp = lid >> 5;       // 0..15
        const int lane = lid & 31;       // 0..31
        const int wm = warp >> 3;        // 0..1 (32 tokens)
        const int wn = warp & 7;         // 0..3 gate, 4..7 up
        const bool is_up = (wn >= 4);
        const int wn_loc = wn & 3;       // 0..3 (32 cols within gate or up)
        const int gi = lane >> 2;        // 0..7
        const int tig = lane & 3;        // 0..3
        const int l_row = lane & 15;
        const int l_hi = lane >> 4;

        const RunEntry re = a.mma_map[run_idx];
        const uint32_t ngrp_h = a.inter / static_cast<uint32_t>(kBlockK);
        if (re.expert == kTailExpert) {
            const uint32_t tot_u32 = re.nrows * 32u;
            if (a.act_out_bf16 != nullptr) {
                for (uint32_t idx = static_cast<uint32_t>(lid); idx < tot_u32; idx += static_cast<uint32_t>(kLanes)) {
                    const uint32_t rr = idx >> 5;
                    const uint32_t c4 = idx & 31u;
                    const size_t row_abs = static_cast<size_t>(re.rs + rr);
                    *reinterpret_cast<u32x2*>(a.act_out_bf16 + row_abs * static_cast<size_t>(a.inter) +
                                              static_cast<size_t>(tn) * 128u + static_cast<size_t>(c4) * 4u) =
                        u32x2{0u, 0u};
                }
                return;
            }
            for (uint32_t idx = static_cast<uint32_t>(lid); idx < tot_u32; idx += static_cast<uint32_t>(kLanes)) {
                const uint32_t rr = idx >> 5;
                const uint32_t c4 = idx & 31u;
                const size_t row_abs = static_cast<size_t>(re.rs + rr);
                *reinterpret_cast<uint32_t*>(a.h_q + row_abs * static_cast<size_t>(a.inter) +
                                             static_cast<size_t>(tn) * 128u + static_cast<size_t>(c4) * 4u) = 0u;
                if (c4 == 0u) {
                    a.h_s[row_abs * static_cast<size_t>(ngrp_h) + static_cast<size_t>(tn)] =
                        a.zero_empty_scale ? 0.0f : 1.0f;
                }
            }
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        auto* base_u8 = lm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto* s_tok = reinterpret_cast<int32_t*>(base_u8);
        auto* s_xs = reinterpret_cast<float*>(base_u8 + kTokBytes);
        auto* sA = base_u8 + kTokBytes + kXsBytes;
        auto* sB = sA + kSaBytes;
        [[maybe_unused]] auto* sB_u32 = reinterpret_cast<uint32_t*>(sB);

        if (lid < BM) {
            int32_t tok = -1;
            if (static_cast<uint32_t>(lid) < re.nrows) {
                const uint32_t sr = re.rs + static_cast<uint32_t>(lid);
                if (a.a_sorted) {
                    tok = static_cast<int32_t>(sr);
                } else {
                    const int32_t sl = a.sorted_slots[sr];
                    tok = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                }
            }
            s_tok[lid] = tok;
        }
        sycl::group_barrier(grp);

        const uint32_t inter_tiles = a.inter >> 4;
        [[maybe_unused]] const uint32_t rt_w =
            (warp >= 8 ? inter_tiles : 0u) + tn * 8u + static_cast<uint32_t>(warp & 7);
        [[maybe_unused]] const bool w_live = (rt_w * 16u < c.N);
        [[maybe_unused]] const int dec_c16 = lane >> 2;
        [[maybe_unused]] const int dec_sub = lane & 3;
        [[maybe_unused]] const uint32_t st_mask = (1u << c.state_bits) - 1u;
        [[maybe_unused]] const uint32_t a24 = c.mad_a24;
        [[maybe_unused]] const uint32_t mb = c.mad_b;
        const bool row_only_scale =
            (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32) && c.scale2 == nullptr);
        const uint32_t n_base_my = (is_up ? a.inter : 0u) + tn * 128u;
        const uint8_t* my_sB = sB + (is_up ? kSbHalfBytes : 0);

        const int ld_r = lid >> 3;     // 0..63 (1x 16 B cp.async per thread covers full 64x128 sA)
        const int ld_c16 = lid & 7;    // 0..7
        const int sw_a = ld_c16 ^ (ld_r & 7);
        const int32_t tok_a = s_tok[ld_r];
        const bool ok_a = tok_a >= 0;

        auto issue_sA = [&](uint32_t kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(ld_c16) * 16u;
            xe::nv::cp_async_cg(sA + static_cast<size_t>(ld_r * kBlockK + sw_a * 16),
                                ok_a ? (a.xq + static_cast<size_t>(tok_a) * static_cast<size_t>(c.K) + k0) : a.xq,
                                ok_a);
            xe::nv::cp_async_commit();
        };

        auto decode_w_to_sB = [&](uint32_t kb, const auto& cur_r, const auto& cur_mg) {
            if constexpr (B == 8) {
                (void) cur_r;
                (void) cur_mg;
                const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
                const size_t k0 = static_cast<size_t>(kb) * kBlockK;
#pragma unroll
                for (int it4 = 0; it4 < 4; ++it4) {
                    const int idx = lid + it4 * kLanes;  // 0..2047 (256 rows x 8 x 16 B)
                    const int br256 = idx >> 3;          // 0..127 gate, 128..255 up
                    const int c16 = idx & 7;
                    const int sw = c16 ^ (br256 & 7);
                    const uint32_t r =
                        ((br256 >= 128) ? a.inter : 0u) + tn * 128u + static_cast<uint32_t>(br256 & 127);
                    const bool ok = r < c.N;
                    xe::nv::cp_async_cg(sB + static_cast<size_t>(br256 * kBlockK + sw * 16),
                                        ok ? (w8 + static_cast<size_t>(r) * static_cast<size_t>(c.K) + k0 +
                                              static_cast<size_t>(c16) * 16u)
                                           : w8,
                                        ok);
                }
                xe::nv::cp_async_commit();
            } else if constexpr (is_madg_b(B)) {
                (void) kb;
                (void) cur_r;
                if (w_live) {
                    uint32_t wt[16];
                    decode_madg_raw_i8<madg_g_of(B), madg_k_of(B)>(cur_mg, c, wt);
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int br256 = warp * 16 + r;
                        const int sw = dec_c16 ^ (r & 7);
                        sB_u32[static_cast<size_t>(br256 * 32 + sw * 4 + dec_sub)] = wt[r];
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int br256 = warp * 16 + r;
                        const int sw = dec_c16 ^ (r & 7);
                        sB_u32[static_cast<size_t>(br256 * 32 + sw * 4 + dec_sub)] = 0u;
                    }
                }
            } else {
                (void) kb;
                (void) cur_mg;
                if (w_live) {
                    uint32_t cw[4][RawUnit<B, true>::NW];
                    uint32_t mw[4][RawUnit<B, true>::NW];
                    build_trellis_columns<B>(cur_r, cw);
                    build_trellis_mids<B>(cw, mw);
                    dispatch_mad24(a24, [&](auto m24_tag) {
                        constexpr bool kM24 = decltype(m24_tag)::value;
#pragma unroll
                        for (int q = 0; q < 16; ++q) {
                            uint32_t v[4];
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const uint32_t h =
                                    mad_hash_t<kM24>(trellis_state_fast<B>(cw, mw, q, e, st_mask), a24, mb);
                                v[e] = static_cast<uint32_t>(xe::dp4a(static_cast<int>(h), 0x01010101, -126));
                            }
                            const int r = 15 - q;
                            const int br256 = warp * 16 + r;
                            const int sw = dec_c16 ^ (r & 7);
                            sB_u32[static_cast<size_t>(br256 * 32 + sw * 4 + dec_sub)] =
                                pack4_i8(v[0], v[1], v[2], v[3]);
                        }
                    });
                } else {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int br256 = warp * 16 + r;
                        const int sw = dec_c16 ^ (r & 7);
                        sB_u32[static_cast<size_t>(br256 * 32 + sw * 4 + dec_sub)] = 0u;
                    }
                }
            }
        };

        float acc[2][4][4] = {};
        if (c.nkb > 0u) {
            issue_sA(0u);
            RawUnit<(B < 8 ? B : 2), true> cur_r{};
            RawUnit<(B < 8 ? B : 2), true> nxt_r{};
            MadgRawUnit<(is_madg_b(B) ? madg_g_of(B) : 4), (is_madg_b(B) ? madg_k_of(B) : 5)> dummy_mg{};
            if constexpr (B < 8) {
                cur_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_w, 0u, static_cast<uint32_t>(lane), w_live);
            }

            for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                if (lid < BM) {
                    const int32_t tok = s_tok[lid];
                    s_xs[lid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
                }
                if constexpr (B == 8) {
                    decode_w_to_sB(kb, cur_r, dummy_mg);
                    xe::nv::cp_async_wait<0>();
                } else if constexpr (is_madg_b(B)) {
                    const auto kb_mg = fetch_madg_unit<madg_g_of(B), madg_k_of(B)>(
                        c.w_u32, c.nkb, c.run_tiles, rt_w, kb, static_cast<uint32_t>(lane), w_live);
                    decode_w_to_sB(kb, cur_r, kb_mg);
                    xe::nv::cp_async_wait<0>();
                } else {
                    if (kb + 1u < c.nkb) {
                        nxt_r = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt_w, kb + 1u,
                                                    static_cast<uint32_t>(lane), w_live);
                    }
                    decode_w_to_sB(kb, cur_r, dummy_mg);
                    cur_r = nxt_r;
                    xe::nv::cp_async_wait<0>();
                }
                sycl::group_barrier(grp);

                int d[2][4][4] = {};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int col_c = kk * 2 + l_hi;
                    uint32_t af[2][4];
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        const int br = wn_loc * 32 + nr * 16 + l_row;
                        const int sw = col_c ^ (br & 7);
                        xe::nv::ldsm4(af[nr], xe::nv::smem_addr(my_sB + static_cast<size_t>(br * kBlockK + sw * 16)));
                    }
#pragma unroll
                    for (int mp = 0; mp < 2; ++mp) {
                        const int ar = wm * 32 + mp * 16 + l_row;
                        const int sw = col_c ^ (ar & 7);
                        uint32_t bf[4];
                        xe::nv::ldsm4(bf, xe::nv::smem_addr(sA + static_cast<size_t>(ar * kBlockK + sw * 16)));
                        xe::nv::mma_s8(d[0][2 * mp + 0], af[0], bf[0], bf[2]);
                        xe::nv::mma_s8(d[1][2 * mp + 0], af[1], bf[0], bf[2]);
                        xe::nv::mma_s8(d[0][2 * mp + 1], af[0], bf[1], bf[3]);
                        xe::nv::mma_s8(d[1][2 * mp + 1], af[1], bf[1], bf[3]);
                    }
                }

                if (row_only_scale) {
#pragma unroll
                    for (int mr = 0; mr < 4; ++mr) {
                        const int rr0 = wm * 32 + mr * 8 + 2 * tig;
                        const float as0 = s_xs[rr0];
                        const float as1 = s_xs[rr0 + 1];
#pragma unroll
                        for (int nr = 0; nr < 2; ++nr) {
                            acc[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), as0, acc[nr][mr][0]);
                            acc[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), as0, acc[nr][mr][2]);
                            acc[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), as1, acc[nr][mr][1]);
                            acc[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), as1, acc[nr][mr][3]);
                        }
                    }
                } else {
                    const bool bf16_g128_tiled = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                                 (c.kind != static_cast<uint32_t>(Kind::SignedI8));
                    const bool bf16_g128_i8 = (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) &&
                                              (c.kind == static_cast<uint32_t>(Kind::SignedI8));
                    const auto* s_bf16 = static_cast<const uint16_t*>(c.scale);
                    float ws0[2], ws1[2];
#pragma unroll
                    for (int nr = 0; nr < 2; ++nr) {
                        const uint32_t r0 = n_base_my + static_cast<uint32_t>(wn_loc * 32 + nr * 16 + gi);
                        const uint32_t r1 = r0 + 8u;
                        if (bf16_g128_tiled) {
                            const size_t tb0 = (static_cast<size_t>(r0 >> 4) * c.nkb + kb) * 16u;
                            ws0[nr] = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[tb0 + (r0 & 15u)]) : 0.0f;
                            ws1[nr] = (r1 < c.N) ? dev_f32_from_bf16(s_bf16[tb0 + (r1 & 15u)]) : 0.0f;
                        } else if (bf16_g128_i8) {
                            ws0[nr] = (r0 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r0) * c.nkb + kb]) : 0.0f;
                            ws1[nr] = (r1 < c.N) ? dev_f32_from_bf16(s_bf16[static_cast<size_t>(r1) * c.nkb + kb]) : 0.0f;
                        } else {
                            ws0[nr] = (r0 < c.N) ? eval_fold_scale_dyn(c, r0, kb) : 0.0f;
                            ws1[nr] = (r1 < c.N) ? eval_fold_scale_dyn(c, r1, kb) : 0.0f;
                        }
                    }
#pragma unroll
                    for (int mr = 0; mr < 4; ++mr) {
                        const int rr0 = wm * 32 + mr * 8 + 2 * tig;
                        const float as0 = s_xs[rr0];
                        const float as1 = s_xs[rr0 + 1];
#pragma unroll
                        for (int nr = 0; nr < 2; ++nr) {
                            acc[nr][mr][0] = sycl::fma(nv_exact_float(d[nr][mr][0]), ws0[nr] * as0, acc[nr][mr][0]);
                            acc[nr][mr][2] = sycl::fma(nv_exact_float(d[nr][mr][2]), ws1[nr] * as0, acc[nr][mr][2]);
                            acc[nr][mr][1] = sycl::fma(nv_exact_float(d[nr][mr][1]), ws0[nr] * as1, acc[nr][mr][1]);
                            acc[nr][mr][3] = sycl::fma(nv_exact_float(d[nr][mr][3]), ws1[nr] * as1, acc[nr][mr][3]);
                        }
                    }
                }
                if (kb + 1u < c.nkb) {
                    sycl::group_barrier(grp);
                    issue_sA(kb + 1u);
                }
            }
        }

        // ---- Fused SMEM epilogue: BF16 gate/up transpose -> SwiGLU -> BF16 round -> FWHT128 -> INT8 ----
        sycl::group_barrier(grp);
        float rsc0[2], rsc1[2];
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const uint32_t r0 = n_base_my + static_cast<uint32_t>(wn_loc * 32 + nr * 16 + gi);
            const uint32_t r1 = r0 + 8u;
            rsc0[nr] = (r0 < c.N) ? eval_row_scale_dyn(c, r0) : 0.0f;
            rsc1[nr] = (r1 < c.N) ? eval_row_scale_dyn(c, r1) : 0.0f;
        }
        auto* s_epi_g = reinterpret_cast<uint16_t*>(base_u8 + kTokBytes);
        auto* s_epi_u = s_epi_g + static_cast<size_t>(BM) * kEpiLd;
        auto* s_epi_my = is_up ? s_epi_u : s_epi_g;
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const int c0 = wn_loc * 32 + nr * 16 + gi;
            const int c1 = c0 + 8;
#pragma unroll
            for (int mr = 0; mr < 4; ++mr) {
                const int rr0 = wm * 32 + mr * 8 + 2 * tig;
                const int rr1 = rr0 + 1;
                const bool ok0 = (static_cast<uint32_t>(rr0) < re.nrows) && (s_tok[rr0] >= 0);
                const bool ok1 = (static_cast<uint32_t>(rr1) < re.nrows) && (s_tok[rr1] >= 0);
                s_epi_my[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c0)] =
                    ok0 ? dev_bf16_from_f32(acc[nr][mr][0] * rsc0[nr]) : 0u;
                s_epi_my[static_cast<size_t>(rr0) * kEpiLd + static_cast<size_t>(c1)] =
                    ok0 ? dev_bf16_from_f32(acc[nr][mr][2] * rsc1[nr]) : 0u;
                s_epi_my[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c0)] =
                    ok1 ? dev_bf16_from_f32(acc[nr][mr][1] * rsc0[nr]) : 0u;
                s_epi_my[static_cast<size_t>(rr1) * kEpiLd + static_cast<size_t>(c1)] =
                    ok1 ? dev_bf16_from_f32(acc[nr][mr][3] * rsc1[nr]) : 0u;
            }
        }
        sycl::group_barrier(grp);

        const uint32_t col0 = tn * 128u + static_cast<uint32_t>(lane) * 4u;
        float sm0 = 1.0f, sm1 = 1.0f, sm2 = 1.0f, sm3 = 1.0f;
        if (a.act_out_bf16 == nullptr && a.act_rotated && a.xform_smooth_inv != nullptr) {
            sm0 = a.xform_smooth_inv[col0 + 0u];
            sm1 = a.xform_smooth_inv[col0 + 1u];
            sm2 = a.xform_smooth_inv[col0 + 2u];
            sm3 = a.xform_smooth_inv[col0 + 3u];
        }
        uint32_t sn_bits = 0u;
        if (a.act_out_bf16 == nullptr && a.act_rotated && a.xform_sign != nullptr) {
            sn_bits = (static_cast<uint32_t>(a.xform_sign[col0 >> 3]) >> (col0 & 7u)) & 0xFu;
        }
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint32_t rl = static_cast<uint32_t>(warp * 4 + ri);
            if (rl < re.nrows) {
                const size_t row_off = static_cast<size_t>(rl) * kEpiLd + static_cast<size_t>(lane) * 4u;
                const u32x2 g2 = *reinterpret_cast<const u32x2*>(s_epi_g + row_off);
                const u32x2 u2 = *reinterpret_cast<const u32x2*>(s_epi_u + row_off);
                auto swiglu_bf_u16 = [](uint16_t gh, uint16_t uh) noexcept -> uint16_t {
                    const float gv = dev_f32_from_bf16(gh);
                    const float uv = dev_f32_from_bf16(uh);
                    return dev_bf16_from_f32((gv / (1.0f + sycl::exp(-gv))) * uv);
                };
                const uint16_t h0 =
                    swiglu_bf_u16(static_cast<uint16_t>(g2[0] & 0xFFFFu), static_cast<uint16_t>(u2[0] & 0xFFFFu));
                const uint16_t h1 =
                    swiglu_bf_u16(static_cast<uint16_t>(g2[0] >> 16), static_cast<uint16_t>(u2[0] >> 16));
                const uint16_t h2 =
                    swiglu_bf_u16(static_cast<uint16_t>(g2[1] & 0xFFFFu), static_cast<uint16_t>(u2[1] & 0xFFFFu));
                const uint16_t h3 =
                    swiglu_bf_u16(static_cast<uint16_t>(g2[1] >> 16), static_cast<uint16_t>(u2[1] >> 16));
                const size_t row_abs = static_cast<size_t>(re.rs + rl);
                if (a.act_out_bf16 != nullptr) {
                    *reinterpret_cast<u32x2*>(a.act_out_bf16 + row_abs * static_cast<size_t>(a.inter) +
                                              static_cast<size_t>(tn) * 128u + static_cast<size_t>(lane) * 4u) =
                        u32x2{static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
                              static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16)};
                    continue;
                }
                float v[4] = {dev_f32_from_bf16(h0), dev_f32_from_bf16(h1), dev_f32_from_bf16(h2),
                              dev_f32_from_bf16(h3)};
                if (a.act_rotated) {
                    if (a.xform_smooth_inv != nullptr) {
                        v[0] *= sm0;
                        v[1] *= sm1;
                        v[2] *= sm2;
                        v[3] *= sm3;
                    }
                    if (sn_bits != 0u) {
                        if (sn_bits & 1u) v[0] = -v[0];
                        if (sn_bits & 2u) v[1] = -v[1];
                        if (sn_bits & 4u) v[2] = -v[2];
                        if (sn_bits & 8u) v[3] = -v[3];
                    }
                    xe::hadamard_sub_group_block_vec4<kBlockK, 32>(sg, lane, v);
                    if (a.act_scale != 1.0f) {
                        v[0] *= a.act_scale;
                        v[1] *= a.act_scale;
                        v[2] *= a.act_scale;
                        v[3] *= a.act_scale;
                    }
                }
                float amax = sycl::fmax(sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])),
                                        sycl::fmax(sycl::fabs(v[2]), sycl::fabs(v[3])));
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : (a.zero_empty_scale ? 0.0f : 1.0f);
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                const uint32_t b0 = static_cast<uint8_t>(dev_quant_i8(v[0] * inv));
                const uint32_t b1 = static_cast<uint8_t>(dev_quant_i8(v[1] * inv));
                const uint32_t b2 = static_cast<uint8_t>(dev_quant_i8(v[2] * inv));
                const uint32_t b3 = static_cast<uint8_t>(dev_quant_i8(v[3] * inv));
                *reinterpret_cast<uint32_t*>(a.h_q + row_abs * static_cast<size_t>(a.inter) +
                                             static_cast<size_t>(tn) * 128u + static_cast<size_t>(lane) * 4u) =
                    pack4_i8(b0, b1, b2, b3);
                if (lane == 0) a.h_s[row_abs * static_cast<size_t>(ngrp_h) + static_cast<size_t>(tn)] = sc;
            }
        }
#else
        (void) it;
#endif
    }
};

// ---- 4d. Portable joint_matrix 16x16x16 Grouped MoE Kernel ----

template<int B, int NT = 2, int NSGM = 1>
struct IqrMoeJmKernel {
    static constexpr int kLanes = NSGM * 128;
    static constexpr int BN = 64;
    static constexpr int BM_SG = NT * 16;
    static constexpr int BM = BM_SG * NSGM;
    static constexpr int kTokBytes = BM * 4;
    static constexpr int kTrLd = 36;
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kSaBytes = BM * kBlockK;
    static constexpr int kOutBytes = (NSGM > 1) ? (NSGM * 4 * 16 * 16 * 4) : 0;
    static constexpr int kLocal = kTokBytes + kSaBytes + 4 * kTrDwords * 4 + kOutBytes;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
#if IQR_MOE_JOINT
        const uint32_t n_runs = a.counts[a.count_idx];
        const uint32_t n_tn = (a.w.N + static_cast<uint32_t>(BN) - 1u) / static_cast<uint32_t>(BN);
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t run_idx = gid / n_tn;
        if (run_idx >= n_runs) return;
        const uint32_t tn = gid - run_idx * n_tn;

        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m_sg = sgid >> 2;
        const int n_sg = sgid & 3;
        const int row_base = m_sg * BM_SG;

        const RunEntry re = a.mma_map[run_idx];
        if (re.nrows == 0u) return;
        if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
        if (re.expert == kTailExpert) {
            zero_tail_tile<BM, BN, kLanes>(a, re, tn, lid);
            return;
        }
        DevCtx c{};
        if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

        const auto base = lm.template get_multi_ptr<sycl::access::decorated::no>();
        auto* s_tok = reinterpret_cast<int32_t*>(base.get());
        auto sA = local_as<int8_t>(base + kTokBytes);
        auto* s_tr = reinterpret_cast<uint32_t*>(base.get() + kTokBytes + kSaBytes) + static_cast<size_t>(n_sg) * kTrDwords;
        auto s_out = (NSGM > 1)
                         ? local_as<int32_t>(base + kTokBytes + kSaBytes + ptrdiff_t{16} * kTrDwords +
                                             static_cast<ptrdiff_t>(sgid) * 256 * 4)
                         : local_as<int32_t>(base + kTokBytes + kSaBytes +
                                             static_cast<ptrdiff_t>(n_sg) * static_cast<ptrdiff_t>(kTrDwords) * 4);

        load_run_tokens<BM, kLanes>(a, re, lid, s_tok);
        sycl::group_barrier(grp);

        const uint32_t rt = tn * 4u + static_cast<uint32_t>(n_sg);
        const uint32_t row0 = rt * 16u;
        const bool sg_live = (row0 < c.N);
        const bool decode_sg = (m_sg == 0) && sg_live;
        const bool m_live = static_cast<uint32_t>(row_base) < re.nrows;

        float acc[BM_SG / 2][16] = {};
        const int r_lo = lane & 15;
        const int r_hi = lane >> 4;

        constexpr int kChunks = (BM * kBlockK) / 16;
        const int raw_chunks = static_cast<int>(((re.nrows + 15u) / 16u) * 16u * 8u);
        const int live_chunks = (raw_chunks < kChunks) ? raw_chunks : kChunks;
        for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
            const size_t k0 = static_cast<size_t>(kb) * kBlockK;
            for (int ch = lid; ch < live_chunks; ch += kLanes) {
                const int rr = ch >> 3;
                const int c16 = ch & 7;
                const int32_t tok = s_tok[rr];
                const u32x4 v =
                    (tok >= 0) ? *reinterpret_cast<const u32x4*>(a.xq + static_cast<size_t>(tok) * static_cast<size_t>(c.K) +
                                                                 k0 + static_cast<size_t>(c16) * 16u)
                               : u32x4{0u, 0u, 0u, 0u};
                *reinterpret_cast<u32x4*>(sA.get() + static_cast<size_t>(rr * kBlockK + c16 * 16)) = v;
            }
            if (decode_sg) decode_unit_to_str32<B, kTrLd>(c, rt, kb, lane, s_tr);
            sycl::group_barrier(grp);

            if (sg_live && m_live) {
                auto s_tr_i8 = local_as<int8_t>(base + kTokBytes + kSaBytes +
                                                static_cast<ptrdiff_t>(n_sg) * static_cast<ptrdiff_t>(kTrDwords) * 4);
                mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 16, 16> ci[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) mx::joint_matrix_fill(sg, ci[nt], 0);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 16, 16, mx::layout::col_major> bm;
                    mx::joint_matrix_load(sg, bm, s_tr_i8 + static_cast<ptrdiff_t>(p) * 16, size_t{kTrLd} * 4u);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 16, 16, mx::layout::row_major> am;
                        mx::joint_matrix_load(
                            sg, am,
                            sA + static_cast<ptrdiff_t>(row_base + nt * 16) * kBlockK + static_cast<ptrdiff_t>(p) * 16,
                            kBlockK);
                        mx::joint_matrix_mad(sg, ci[nt], am, bm, ci[nt]);
                    }
                }
                sycl::group_barrier(sg);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    mx::joint_matrix_store(sg, ci[nt], s_out, 16, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    const int rr = row_base + nt * 16 + r_lo;
                    const int32_t tok = s_tok[rr];
                    if (tok >= 0) {
                        const float as = eval_act_scale(c, a.xs, tok, kb);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int cc = r_hi * 8 + j;
                            const uint32_t r = row0 + static_cast<uint32_t>(cc);
                            const float ws = (r < c.N) ? eval_fold_scale_dyn(c, r, kb) : 0.0f;
                            const int32_t dv = s_out.get()[r_lo * 16 + cc];
                            acc[nt * 8 + j][r_lo] = sycl::fma(static_cast<float>(dv), ws * as, acc[nt * 8 + j][r_lo]);
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
            sycl::group_barrier(grp);
        }

        if (sg_live && m_live) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint32_t rr = static_cast<uint32_t>(row_base + nt * 16 + r_lo);
                if (rr < re.nrows) {
                    const bool ok = s_tok[rr] >= 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t r = row0 + static_cast<uint32_t>(r_hi * 8 + j);
                        if (r < c.N) {
                            const float rsc = eval_row_scale_dyn(c, r);
                            store_val(a.y_f32, a.y_bf16, a.ldy, re.rs + rr, r, ok ? (acc[nt * 8 + j][r_lo] * rsc) : 0.0f);
                        }
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }
};

// ---- 4e. Grouped DP4a Fallback (XESTRATA_NO_XMX=1 / non-matrix GPUs / LUT / Zero / SignedI8) ----

namespace dp4a_moe {
constexpr int kWg = 128;
constexpr int kBStride = 65;  // +1 pad eliminates SLM bank conflicts on both transpose-write and unit-stride read
constexpr size_t kOffTok = 0u;
constexpr size_t kOffA = 128u;             // int32_t[32]
constexpr size_t kOffB = kOffA + 4096u;    // uint32_t[32 * 32]
constexpr size_t kOffAs = kOffB + 8320u;   // uint32_t[32 * 65]
constexpr size_t kOffWs = kOffAs + 128u;   // float[32]
constexpr size_t kLocal = kOffWs + 256u;   // float[64] -> 12,928 B (12.6 KiB <= 32 KiB)

template<int SG>
constexpr uint32_t kBm = (SG == 32) ? 16u : 32u;
template<int SG>
constexpr int kRm = (SG == 32) ? 2 : 4;

template<uint32_t BM>
[[maybe_unused]] inline void load_tile_a(const MoeMmaArgs& a, const DevCtx& c, const int32_t* s_tok, uint32_t m_cnt,
                                         uint32_t kb, uint32_t tid, uint32_t* s_A) noexcept {
    const uint32_t a_row0 = tid >> 5;  // 0..3
    const uint32_t a_k4 = tid & 31u;   // 0..31 (coalesced 128 B cache line across 32 threads)
    const size_t k_off = static_cast<size_t>(kb) * kBlockK + static_cast<size_t>(a_k4) * 4u;
    if constexpr (BM == 16u) {
#pragma clang loop unroll(disable)
        for (uint32_t mr = 0u; mr < BM; mr += 4u) {
            const uint32_t m = mr + a_row0;
            uint32_t xv = 0u;
            if (m < m_cnt) {
                const int32_t tok = s_tok[m];
                if (tok >= 0) {
                    xv = *reinterpret_cast<const uint32_t*>(
                        a.xq + static_cast<size_t>(tok) * static_cast<size_t>(c.K) + k_off);
                }
            }
            s_A[static_cast<size_t>(m) * 32u + static_cast<size_t>(a_k4)] = xv;
        }
    } else {
#pragma unroll
        for (uint32_t mr = 0u; mr < BM; mr += 4u) {
            const uint32_t m = mr + a_row0;
            uint32_t xv = 0u;
            if (m < m_cnt) {
                const int32_t tok = s_tok[m];
                if (tok >= 0) {
                    xv = *reinterpret_cast<const uint32_t*>(
                        a.xq + static_cast<size_t>(tok) * static_cast<size_t>(c.K) + k_off);
                }
            }
            s_A[static_cast<size_t>(m) * 32u + static_cast<size_t>(a_k4)] = xv;
        }
    }
}

template<bool UNIFORM_W_SCALE, int RM, int UNROLL_K = 4>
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
        auto body = [&](uint32_t k4) {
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
        };
        if constexpr (UNROLL_K == 1) {
#pragma clang loop unroll(disable)
            for (uint32_t k4 = 0u; k4 < 32u; ++k4) body(k4);
        } else if constexpr (UNROLL_K == 2) {
#pragma unroll 2
            for (uint32_t k4 = 0u; k4 < 32u; ++k4) body(k4);
        } else {
#pragma unroll 4
            for (uint32_t k4 = 0u; k4 < 32u; ++k4) body(k4);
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
}  // namespace dp4a_moe

template<int B, bool ROW_F32, int SG>
struct IqrMoeDp4aGroupedMadKernel {
    static constexpr int kWg = dp4a_moe::kWg;
    static constexpr uint32_t kBm = dp4a_moe::kBm<SG>;
    static constexpr int kRm = dp4a_moe::kRm<SG>;
    static constexpr size_t kLocal = dp4a_moe::kLocal;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_runs = a.counts[a.count_idx];
            const uint32_t n_tn = (a.w.N + 63u) / 64u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t run_idx = gid / n_tn;
            if (run_idx >= n_runs) return;
            const uint32_t tn_blk = gid - run_idx * n_tn;

            const int lid = static_cast<int>(it.get_local_id(0));
            const uint32_t tid = static_cast<uint32_t>(lid);
            const RunEntry re = a.mma_map[run_idx];
            if (re.nrows == 0u) return;
            if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
            if (re.expert == kTailExpert) {
                zero_tail_tile<32, 64, kWg>(a, re, tn_blk, lid);
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            int32_t* s_tok = local_as<int32_t>(base_p + dp4a_moe::kOffTok).get();
            uint32_t* s_A = local_as<uint32_t>(base_p + dp4a_moe::kOffA).get();
            uint32_t* s_B = local_as<uint32_t>(base_p + dp4a_moe::kOffB).get();
            float* s_as = local_as<float>(base_p + dp4a_moe::kOffAs).get();
            float* s_ws = local_as<float>(base_p + dp4a_moe::kOffWs).get();

            const uint32_t n0 = tn_blk * 64u;
            const uint32_t rt_loc = tid >> 5;  // 0..3 (4 row-tiles of 16 rows = 64 rows)
            const uint32_t vlane = tid & 31u;  // 0..31 (32 virtual lanes x 4 bytes = 128 K)
            const uint32_t rt = tn_blk * 4u + rt_loc;
            const bool rt_ok = (rt * 16u < c.N);
            const uint32_t tm = tid >> 4;      // 0..7 (each owns kRm tokens)
            const uint32_t tn = tid & 15u;     // 0..15 (each owns 4 output cols: tn + {0,16,32,48})
            const uint32_t st_mask = (1u << c.state_bits) - 1u;
            const uint32_t a24 = c.mad_a24;
            const uint32_t mb = c.mad_b;

            for (uint32_t m0 = 0u; m0 < re.nrows; m0 += kBm) {
                const uint32_t m_cnt = (re.nrows - m0 < kBm) ? (re.nrows - m0) : kBm;
                if (tid < kBm) {
                    if (tid < m_cnt) {
                        const uint32_t sr = re.rs + m0 + tid;
                        if (a.a_sorted) {
                            s_tok[tid] = static_cast<int32_t>(sr);
                        } else {
                            const int32_t sl = a.sorted_slots[sr];
                            s_tok[tid] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                        }
                    } else {
                        s_tok[tid] = -1;
                    }
                }
                sycl::group_barrier(it.get_group());

                const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);
                float acc_f[kRm][4];
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
                }

                for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                    dp4a_moe::load_tile_a<kBm>(a, c, s_tok, m_cnt, kb, tid, s_A);
                    if (tid < kBm) {
                        const int32_t tok = s_tok[tid];
                        const float cf =
                            ROW_F32 ? eval_fold_scale<static_cast<int>(ScaleKind::RowF32)>(c, n0, kb) : 1.0f;
                        s_as[tid] = (tok >= 0) ? (eval_act_scale(c, a.xs, tok, kb) * cf) : 0.0f;
                    }
                    if constexpr (!ROW_F32) {
                        if (tid < 64u) {
                            const uint32_t r = n0 + tid;
                            s_ws[tid] = (r < c.N) ? eval_fold_scale_dyn(c, r, kb) : 0.0f;
                        }
                    }

                    if (rt_ok) {
                        const auto raw = fetch_unit<B, true>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                        uint32_t cw[4][RawUnit<B, true>::NW];
                        uint32_t mw[4][RawUnit<B, true>::NW];
                        build_trellis_columns<B>(raw, cw);
                        build_trellis_mids<B>(cw, mw);
                        uint32_t* b_col = s_B + static_cast<size_t>(vlane) * dp4a_moe::kBStride +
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
                        dp4a_moe::dp4a_tile_mma<ROW_F32, kRm, ROW_F32 ? 4 : 1>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (active_m) {
                    float rsc[4];
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) {
                        const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                        rsc[rn] =
                            (ROW_F32 && r < c.N) ? eval_row_scale<static_cast<int>(ScaleKind::RowF32)>(c, r) : 1.0f;
                    }
#pragma unroll
                    for (int rm = 0; rm < kRm; ++rm) {
                        const uint32_t m = tm * static_cast<uint32_t>(kRm) + static_cast<uint32_t>(rm);
                        if (m < m_cnt) {
                            const uint32_t sr = re.rs + m0 + m;
                            const bool ok_tok = (s_tok[m] >= 0);
#pragma unroll
                            for (int rn = 0; rn < 4; ++rn) {
                                const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                                if (r < c.N) {
                                    store_val(a.y_f32, a.y_bf16, a.ldy, sr, r, ok_tok ? (acc_f[rm][rn] * rsc[rn]) : 0.0f);
                                }
                            }
                        }
                    }
                }
                if (m0 + kBm < re.nrows) sycl::group_barrier(it.get_group());
            }
        }
    }
};

template<bool G256, int SG>
struct IqrMoeDp4aGroupedI8Kernel {
    static constexpr int kWg = dp4a_moe::kWg;
    static constexpr uint32_t kBm = dp4a_moe::kBm<SG>;
    static constexpr int kRm = dp4a_moe::kRm<SG>;
    static constexpr size_t kLocal = dp4a_moe::kLocal;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_runs = a.counts[a.count_idx];
            const uint32_t n_tn = (a.w.N + 63u) / 64u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t run_idx = gid / n_tn;
            if (run_idx >= n_runs) return;
            const uint32_t tn_blk = gid - run_idx * n_tn;

            const int lid = static_cast<int>(it.get_local_id(0));
            const uint32_t tid = static_cast<uint32_t>(lid);
            const RunEntry re = a.mma_map[run_idx];
            if (re.nrows == 0u) return;
            if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
            if (re.expert == kTailExpert) {
                zero_tail_tile<32, 64, kWg>(a, re, tn_blk, lid);
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            int32_t* s_tok = local_as<int32_t>(base_p + dp4a_moe::kOffTok).get();
            uint32_t* s_A = local_as<uint32_t>(base_p + dp4a_moe::kOffA).get();
            uint32_t* s_B = local_as<uint32_t>(base_p + dp4a_moe::kOffB).get();
            float* s_as = local_as<float>(base_p + dp4a_moe::kOffAs).get();
            float* s_ws = local_as<float>(base_p + dp4a_moe::kOffWs).get();

            const uint32_t n0 = tn_blk * 64u;
            const uint32_t r_sub = tid >> 5;   // 0..3
            const uint32_t c_k4 = tid & 31u;   // 0..31
            const uint32_t tm = tid >> 4;      // 0..7
            const uint32_t tn = tid & 15u;     // 0..15
            const auto* w8 = reinterpret_cast<const int8_t*>(c.w_u32);
            const uint32_t ngrp = G256 ? (c.nkb >> 1) : c.nkb;

            for (uint32_t m0 = 0u; m0 < re.nrows; m0 += kBm) {
                const uint32_t m_cnt = (re.nrows - m0 < kBm) ? (re.nrows - m0) : kBm;
                if (tid < kBm) {
                    if (tid < m_cnt) {
                        const uint32_t sr = re.rs + m0 + tid;
                        if (a.a_sorted) {
                            s_tok[tid] = static_cast<int32_t>(sr);
                        } else {
                            const int32_t sl = a.sorted_slots[sr];
                            s_tok[tid] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                        }
                    } else {
                        s_tok[tid] = -1;
                    }
                }
                sycl::group_barrier(it.get_group());

                const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);
                float acc_f[kRm][4];
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
                }

                for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                    dp4a_moe::load_tile_a<kBm>(a, c, s_tok, m_cnt, kb, tid, s_A);
                    const uint32_t g = G256 ? (kb >> 1) : kb;
                    if (tid < kBm) {
                        const int32_t tok = s_tok[tid];
                        s_as[tid] =
                            (tok >= 0) ? a.xs[static_cast<size_t>(tok) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)]
                                       : 0.0f;
                    }
                    if (tid < 64u) {
                        const uint32_t r = n0 + tid;
                        if (r < c.N) {
                            if constexpr (!G256) {
                                s_ws[tid] =
                                    (c.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32))
                                        ? static_cast<const float*>(c.scale)[r]
                                        : dev_f32_from_bf16(
                                              static_cast<const uint16_t*>(c.scale)[static_cast<size_t>(r) *
                                                                                        static_cast<size_t>(ngrp) +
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
                            s_B[static_cast<size_t>(c_k4) * dp4a_moe::kBStride + static_cast<size_t>(n_loc)] = wv;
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
                            s_B[static_cast<size_t>(c_k4) * dp4a_moe::kBStride + static_cast<size_t>(n_loc)] = wv;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    if (active_m) {
                        dp4a_moe::dp4a_tile_mma<false, kRm, G256 ? 2 : 4>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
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
                            const uint32_t sr = re.rs + m0 + m;
                            const bool ok_tok = (s_tok[m] >= 0);
#pragma unroll
                            for (int rn = 0; rn < 4; ++rn) {
                                const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                                if (r < c.N) {
                                    store_val(a.y_f32, a.y_bf16, a.ldy, sr, r, ok_tok ? (acc_f[rm][rn] * rsc[rn]) : 0.0f);
                                }
                            }
                        }
                    }
                }
                if (m0 + kBm < re.nrows) sycl::group_barrier(it.get_group());
            }
        }
    }
};

template<int B, int KIND_V, int SG>
struct IqrMoeDp4aGroupedLutKernel {
    static constexpr int kWg = dp4a_moe::kWg;
    static constexpr uint32_t kBm = dp4a_moe::kBm<SG>;
    static constexpr int kRm = dp4a_moe::kRm<SG>;
    static constexpr bool IS_TR = (KIND_V == static_cast<int>(Kind::TrellisLut));
    static constexpr bool IS_ZERO = (KIND_V == static_cast<int>(Kind::Zero));
    MoeMmaArgs a;
    bool slm_lut;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_runs = a.counts[a.count_idx];
            const uint32_t n_tn = (a.w.N + 63u) / 64u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t run_idx = gid / n_tn;
            if (run_idx >= n_runs) return;
            const uint32_t tn_blk = gid - run_idx * n_tn;

            const int lid = static_cast<int>(it.get_local_id(0));
            const uint32_t tid = static_cast<uint32_t>(lid);
            const RunEntry re = a.mma_map[run_idx];
            if (re.nrows == 0u) return;
            if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
            if (re.expert == kTailExpert) {
                zero_tail_tile<32, 64, kWg>(a, re, tn_blk, lid);
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            int32_t* s_tok = local_as<int32_t>(base_p + dp4a_moe::kOffTok).get();
            uint32_t* s_A = local_as<uint32_t>(base_p + dp4a_moe::kOffA).get();
            uint32_t* s_B = local_as<uint32_t>(base_p + dp4a_moe::kOffB).get();
            float* s_as = local_as<float>(base_p + dp4a_moe::kOffAs).get();
            float* s_ws = local_as<float>(base_p + dp4a_moe::kOffWs).get();
            int8_t* s_lut = local_as<int8_t>(base_p + dp4a_moe::kLocal).get();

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

            const uint32_t n0 = tn_blk * 64u;
            const uint32_t rt_loc = tid >> 5;
            const uint32_t vlane = tid & 31u;
            const uint32_t rt = tn_blk * 4u + rt_loc;
            const bool rt_ok = (rt * 16u < c.N);
            const uint32_t tm = tid >> 4;
            const uint32_t tn = tid & 15u;

            for (uint32_t m0 = 0u; m0 < re.nrows; m0 += kBm) {
                const uint32_t m_cnt = (re.nrows - m0 < kBm) ? (re.nrows - m0) : kBm;
                if (tid < kBm) {
                    if (tid < m_cnt) {
                        const uint32_t sr = re.rs + m0 + tid;
                        if (a.a_sorted) {
                            s_tok[tid] = static_cast<int32_t>(sr);
                        } else {
                            const int32_t sl = a.sorted_slots[sr];
                            s_tok[tid] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                        }
                    } else {
                        s_tok[tid] = -1;
                    }
                }
                sycl::group_barrier(it.get_group());

                const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);
                float acc_f[kRm][4];
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
                }

                for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                    dp4a_moe::load_tile_a<kBm>(a, c, s_tok, m_cnt, kb, tid, s_A);
                    if (tid < kBm) {
                        const int32_t tok = s_tok[tid];
                        s_as[tid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
                    }
                    if (tid < 64u) {
                        const uint32_t r = n0 + tid;
                        s_ws[tid] = (r < c.N) ? eval_fold_scale_dyn(c, r, kb) : 0.0f;
                    }
                    if (rt_ok) {
                        const auto raw = fetch_unit<B, IS_TR>(c.w_u32, c.nkb, c.run_tiles, rt, kb, vlane, true);
                        uint32_t wt[16];
                        if constexpr (IS_TR) decode_trellis_unit_i8<B, false>(raw, c, lut_ptr, wt);
                        else decode_scalar_unit_i8<B, IS_ZERO>(raw, c, lut_ptr, rt, kb, wt);
                        uint32_t* b_col = s_B + static_cast<size_t>(vlane) * dp4a_moe::kBStride +
                                          static_cast<size_t>(rt_loc) * 16u;
#pragma unroll
                        for (int q = 0; q < 16; ++q) b_col[q] = wt[q];
                    }
                    sycl::group_barrier(it.get_group());

                    if (active_m) {
                        dp4a_moe::dp4a_tile_mma<false, kRm, 1>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (active_m) {
                    float rsc[4];
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) {
                        const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                        rsc[rn] = (r < c.N) ? eval_row_scale_dyn(c, r) : 1.0f;
                    }
#pragma unroll
                    for (int rm = 0; rm < kRm; ++rm) {
                        const uint32_t m = tm * static_cast<uint32_t>(kRm) + static_cast<uint32_t>(rm);
                        if (m < m_cnt) {
                            const uint32_t sr = re.rs + m0 + m;
                            const bool ok_tok = (s_tok[m] >= 0);
#pragma unroll
                            for (int rn = 0; rn < 4; ++rn) {
                                const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                                if (r < c.N) {
                                    store_val(a.y_f32, a.y_bf16, a.ldy, sr, r, ok_tok ? (acc_f[rm][rn] * rsc[rn]) : 0.0f);
                                }
                            }
                        }
                    }
                }
                if (m0 + kBm < re.nrows) sycl::group_barrier(it.get_group());
            }
        }
    }
};

template<int G, int KBITS, int SG>
struct IqrMoeDp4aGroupedMadgKernel {
    static constexpr int kWg = dp4a_moe::kWg;
    static constexpr uint32_t kBm = dp4a_moe::kBm<SG>;
    static constexpr int kRm = dp4a_moe::kRm<SG>;
    MoeMmaArgs a;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const uint32_t n_runs = a.counts[a.count_idx];
            const uint32_t n_tn = (a.w.N + 63u) / 64u;
            const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
            const uint32_t run_idx = gid / n_tn;
            if (run_idx >= n_runs) return;
            const uint32_t tn_blk = gid - run_idx * n_tn;

            const int lid = static_cast<int>(it.get_local_id(0));
            const uint32_t tid = static_cast<uint32_t>(lid);
            const RunEntry re = a.mma_map[run_idx];
            if (re.nrows == 0u) return;
            if (a.mid_only && (re.nrows < 3u || re.nrows > 16u)) return;
            if (re.expert == kTailExpert) {
                zero_tail_tile<32, 64, kWg>(a, re, tn_blk, lid);
                return;
            }
            DevCtx c{};
            if (!resolve_expert_dev(a.w, static_cast<int32_t>(re.expert), c)) return;

            const auto base_p = lm.template get_multi_ptr<sycl::access::decorated::no>();
            int32_t* s_tok = local_as<int32_t>(base_p + dp4a_moe::kOffTok).get();
            uint32_t* s_A = local_as<uint32_t>(base_p + dp4a_moe::kOffA).get();
            uint32_t* s_B = local_as<uint32_t>(base_p + dp4a_moe::kOffB).get();
            float* s_as = local_as<float>(base_p + dp4a_moe::kOffAs).get();
            float* s_ws = local_as<float>(base_p + dp4a_moe::kOffWs).get();

            const uint32_t n0 = tn_blk * 64u;
            const uint32_t rt_loc = tid >> 5;
            const uint32_t vlane = tid & 31u;
            const uint32_t rt = tn_blk * 4u + rt_loc;
            const bool rt_ok = (rt * 16u < c.N);
            const uint32_t tm = tid >> 4;
            const uint32_t tn = tid & 15u;

            for (uint32_t m0 = 0u; m0 < re.nrows; m0 += kBm) {
                const uint32_t m_cnt = (re.nrows - m0 < kBm) ? (re.nrows - m0) : kBm;
                if (tid < kBm) {
                    if (tid < m_cnt) {
                        const uint32_t sr = re.rs + m0 + tid;
                        if (a.a_sorted) {
                            s_tok[tid] = static_cast<int32_t>(sr);
                        } else {
                            const int32_t sl = a.sorted_slots[sr];
                            s_tok[tid] = (sl >= 0) ? static_cast<int32_t>(static_cast<uint32_t>(sl) / a.tok_div) : -1;
                        }
                    } else {
                        s_tok[tid] = -1;
                    }
                }
                sycl::group_barrier(it.get_group());

                const bool active_m = (tm * static_cast<uint32_t>(kRm) < m_cnt);
                float acc_f[kRm][4];
#pragma unroll
                for (int rm = 0; rm < kRm; ++rm) {
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) acc_f[rm][rn] = 0.0f;
                }

                for (uint32_t kb = 0u; kb < c.nkb; ++kb) {
                    dp4a_moe::load_tile_a<kBm>(a, c, s_tok, m_cnt, kb, tid, s_A);
                    if (tid < kBm) {
                        const int32_t tok = s_tok[tid];
                        s_as[tid] = (tok >= 0) ? eval_act_scale(c, a.xs, tok, kb) : 0.0f;
                    }
                    if (tid < 64u) {
                        const uint32_t r = n0 + tid;
                        s_ws[tid] = (r < c.N) ? eval_fold_scale_dyn(c, r, kb) : 0.0f;
                    }
                    if (rt_ok) {
                        uint32_t wt[16];
                        decode_madg_unit_i8<G, KBITS>(c, rt, kb, vlane, wt);
                        uint32_t* b_col = s_B + static_cast<size_t>(vlane) * dp4a_moe::kBStride +
                                          static_cast<size_t>(rt_loc) * 16u;
#pragma unroll
                        for (int q = 0; q < 16; ++q) b_col[q] = wt[q];
                    }
                    sycl::group_barrier(it.get_group());

                    if (active_m) {
                        dp4a_moe::dp4a_tile_mma<false, kRm, 1>(s_A, s_B, s_as, s_ws, tm, tn, acc_f);
                    }
                    sycl::group_barrier(it.get_group());
                }

                if (active_m) {
                    float rsc[4];
#pragma unroll
                    for (int rn = 0; rn < 4; ++rn) {
                        const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                        rsc[rn] = (r < c.N) ? eval_row_scale_dyn(c, r) : 1.0f;
                    }
#pragma unroll
                    for (int rm = 0; rm < kRm; ++rm) {
                        const uint32_t m = tm * static_cast<uint32_t>(kRm) + static_cast<uint32_t>(rm);
                        if (m < m_cnt) {
                            const uint32_t sr = re.rs + m0 + m;
                            const bool ok_tok = (s_tok[m] >= 0);
#pragma unroll
                            for (int rn = 0; rn < 4; ++rn) {
                                const uint32_t r = n0 + static_cast<uint32_t>(rn) * 16u + tn;
                                if (r < c.N) {
                                    store_val(a.y_f32, a.y_bf16, a.ldy, sr, r, ok_tok ? (acc_f[rm][rn] * rsc[rn]) : 0.0f);
                                }
                            }
                        }
                    }
                }
                if (m0 + kBm < re.nrows) sycl::group_barrier(it.get_group());
            }
        }
    }
};

// ============================================================================
// 5. Fused MoE Activation + Optional fwht128 + int8 Quantization
// ============================================================================

[[maybe_unused]] inline float dev_eval_moe_act(float g, float u, int kind, bool has_gate, float beta,
                                               float linear_beta) noexcept {
    if (kind == static_cast<int>(MoeActKind::SwiGLU)) {
        const float sig = 1.0f / (1.0f + sycl::exp(-g));
        return (g * sig) * u;
    }
    if (kind == static_cast<int>(MoeActKind::SiTU)) {
        const float sig = 1.0f / (1.0f + sycl::exp(-g));
        const float ga = beta * sycl::tanh(sycl::clamp(g / beta, -15.0f, 15.0f)) * sig;
        const float ua = linear_beta * sycl::tanh(sycl::clamp(u / linear_beta, -15.0f, 15.0f));
        return ga * ua;
    }
    if (kind == static_cast<int>(MoeActKind::ReLU2)) {
        if (!has_gate) {
            const float v = u > 0.0f ? u : 0.0f;
            return v * v;
        }
        const float v = g > 0.0f ? g : 0.0f;
        return (v * v) * u;
    }
    const float sig = 1.0f / (1.0f + sycl::exp(-g));
    return sig * u;
}

template<int SG, bool BF16_IN, int B>
struct MoeActHadQuantV2SgKernel {
    static constexpr int kWg = 64;
    static constexpr int kBlk = (B == 0) ? kBlockK : B;
    static constexpr int kNvTot = kBlk / SG;
    static constexpr int kNvGrp = kBlockK / SG;
    static constexpr int kGrps = kBlk / kBlockK;
    const void* gate_up;
    int64_t ld_gu;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* q;
    float* s;
    const int32_t* row_expert;
    const int32_t* res_slot;
    const uint64_t* fallback_blobs;
    int n_rows;
    int inter;
    int n_expert;
    int act_kind;
    bool has_gate;
    float beta;
    float linear_beta;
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
            const int nblk = inter / kBlk;
            const int64_t total = static_cast<int64_t>(n_rows) * static_cast<int64_t>(nblk);
            if (gid >= total) return;
            const int r = static_cast<int>(gid / nblk);
            const int blk = static_cast<int>(gid - static_cast<int64_t>(r) * nblk);
            if (row_expert != nullptr && n_expert > 0) {
                if (!expert_flag_live_dev(row_expert[r], n_expert, res_slot, fallback_blobs)) return;
            }
            const int bbase = blk * kBlk;

            auto eval_el = [&](int idx) -> float {
                const size_t gu_off = static_cast<size_t>(r) * static_cast<size_t>(ld_gu);
                float gv = 0.0f;
                float uv = 0.0f;
                if constexpr (BF16_IN) {
                    const auto* gp = static_cast<const uint16_t*>(gate_up) + gu_off;
                    if (has_gate) {
                        gv = dev_f32_from_bf16(gp[idx]);
                        uv = dev_f32_from_bf16(gp[inter + idx]);
                    } else {
                        uv = dev_f32_from_bf16(gp[idx]);
                    }
                    const float val = dev_eval_moe_act(gv, uv, act_kind, has_gate, beta, linear_beta);
                    return dev_f32_from_bf16(dev_bf16_from_f32(val));
                } else {
                    const auto* gp = static_cast<const float*>(gate_up) + gu_off;
                    if (has_gate) {
                        gv = gp[idx];
                        uv = gp[inter + idx];
                    } else {
                        uv = gp[idx];
                    }
                    return dev_eval_moe_act(gv, uv, act_kind, has_gate, beta, linear_beta);
                }
            };

            float v[kNvTot];
#pragma unroll
            for (int j = 0; j < kNvTot; ++j) {
                const int col = bbase + j * SG + lane;
                float val = eval_el(col);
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
            const int ngrp = inter / kBlockK;
            int8_t* qr = q + static_cast<size_t>(r) * static_cast<size_t>(inter) + static_cast<size_t>(bbase);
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
                const int g_idx = blk * kGrps + sg_i;
                if (lane == 0) {
                    s[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + static_cast<size_t>(g_idx)] =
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

template<int SG, bool BF16_IN, bool G256>
struct MoeActHadQuantGroupKernel {
    static constexpr int kWg = 128;
    static constexpr int kNv = kBlockK / SG;
    static constexpr bool kVec4 = (kNv >= 4);
    static constexpr int kNg = kVec4 ? (kNv / 4) : 1;
    const void* gate_up;
    int64_t ld_gu;
    int8_t* q;
    float* s;
    const int32_t* row_expert;
    const int32_t* res_slot;
    const uint64_t* fallback_blobs;
    int n_rows;
    int inter;
    int n_expert;
    int act_kind;
    bool has_gate;
    bool rotated;
    float beta;
    float linear_beta;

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
            const int ngrp = inter / grp;
            const int64_t total = static_cast<int64_t>(n_rows) * static_cast<int64_t>(ngrp);
            if (gid >= total) return;
            const int r = static_cast<int>(gid / ngrp);
            const int g_idx = static_cast<int>(gid - static_cast<int64_t>(r) * ngrp);

            if (row_expert != nullptr && n_expert > 0) {
                if (!expert_flag_live_dev(row_expert[r], n_expert, res_slot, fallback_blobs)) return;
            }

            const int base = g_idx * grp;
            const size_t gu_off = static_cast<size_t>(r) * static_cast<size_t>(ld_gu);
            const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(inter);

            auto eval_el = [&](int idx) -> float {
                float gv = 0.0f;
                float uv = 0.0f;
                if constexpr (BF16_IN) {
                    const auto* gp = static_cast<const uint16_t*>(gate_up) + gu_off;
                    if (has_gate) {
                        gv = dev_f32_from_bf16(gp[idx]);
                        uv = dev_f32_from_bf16(gp[inter + idx]);
                    } else {
                        uv = dev_f32_from_bf16(gp[idx]);
                    }
                    const float val = dev_eval_moe_act(gv, uv, act_kind, has_gate, beta, linear_beta);
                    return dev_f32_from_bf16(dev_bf16_from_f32(val));
                } else {
                    const auto* gp = static_cast<const float*>(gate_up) + gu_off;
                    if (has_gate) {
                        gv = gp[idx];
                        uv = gp[inter + idx];
                    } else {
                        uv = gp[idx];
                    }
                    return dev_eval_moe_act(gv, uv, act_kind, has_gate, beta, linear_beta);
                }
            };

            // Coalesced 4-element load + activation + BF16 rounding (64-bit loads for BF16, 128-bit loads for FP32).
            auto load_eval_vec4 = [&](int idx4, float* dst4) {
                if constexpr (BF16_IN) {
                    const auto* gp = static_cast<const uint16_t*>(gate_up) + gu_off;
                    if (has_gate) {
                        const u32x2 g2 = *reinterpret_cast<const u32x2*>(gp + idx4);
                        const u32x2 u2 = *reinterpret_cast<const u32x2*>(gp + inter + idx4);
                        const uint16_t g0 = static_cast<uint16_t>(g2[0] & 0xFFFFu);
                        const uint16_t g1 = static_cast<uint16_t>(g2[0] >> 16);
                        const uint16_t g2h = static_cast<uint16_t>(g2[1] & 0xFFFFu);
                        const uint16_t g3 = static_cast<uint16_t>(g2[1] >> 16);
                        const uint16_t u0 = static_cast<uint16_t>(u2[0] & 0xFFFFu);
                        const uint16_t u1 = static_cast<uint16_t>(u2[0] >> 16);
                        const uint16_t u2h = static_cast<uint16_t>(u2[1] & 0xFFFFu);
                        const uint16_t u3 = static_cast<uint16_t>(u2[1] >> 16);
                        dst4[0] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(dev_f32_from_bf16(g0), dev_f32_from_bf16(u0), act_kind, true, beta, linear_beta)));
                        dst4[1] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(dev_f32_from_bf16(g1), dev_f32_from_bf16(u1), act_kind, true, beta, linear_beta)));
                        dst4[2] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(dev_f32_from_bf16(g2h), dev_f32_from_bf16(u2h), act_kind, true, beta, linear_beta)));
                        dst4[3] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(dev_f32_from_bf16(g3), dev_f32_from_bf16(u3), act_kind, true, beta, linear_beta)));
                    } else {
                        const u32x2 u2 = *reinterpret_cast<const u32x2*>(gp + idx4);
                        const uint16_t u0 = static_cast<uint16_t>(u2[0] & 0xFFFFu);
                        const uint16_t u1 = static_cast<uint16_t>(u2[0] >> 16);
                        const uint16_t u2h = static_cast<uint16_t>(u2[1] & 0xFFFFu);
                        const uint16_t u3 = static_cast<uint16_t>(u2[1] >> 16);
                        dst4[0] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(0.0f, dev_f32_from_bf16(u0), act_kind, false, beta, linear_beta)));
                        dst4[1] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(0.0f, dev_f32_from_bf16(u1), act_kind, false, beta, linear_beta)));
                        dst4[2] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(0.0f, dev_f32_from_bf16(u2h), act_kind, false, beta, linear_beta)));
                        dst4[3] = dev_f32_from_bf16(dev_bf16_from_f32(
                            dev_eval_moe_act(0.0f, dev_f32_from_bf16(u3), act_kind, false, beta, linear_beta)));
                    }
                } else {
                    const auto* gp = static_cast<const float*>(gate_up) + gu_off;
                    if (has_gate) {
                        const sycl::float4 gv = *reinterpret_cast<const sycl::float4*>(gp + idx4);
                        const sycl::float4 uv = *reinterpret_cast<const sycl::float4*>(gp + inter + idx4);
                        dst4[0] = dev_eval_moe_act(gv[0], uv[0], act_kind, true, beta, linear_beta);
                        dst4[1] = dev_eval_moe_act(gv[1], uv[1], act_kind, true, beta, linear_beta);
                        dst4[2] = dev_eval_moe_act(gv[2], uv[2], act_kind, true, beta, linear_beta);
                        dst4[3] = dev_eval_moe_act(gv[3], uv[3], act_kind, true, beta, linear_beta);
                    } else {
                        const sycl::float4 uv = *reinterpret_cast<const sycl::float4*>(gp + idx4);
                        dst4[0] = dev_eval_moe_act(0.0f, uv[0], act_kind, false, beta, linear_beta);
                        dst4[1] = dev_eval_moe_act(0.0f, uv[1], act_kind, false, beta, linear_beta);
                        dst4[2] = dev_eval_moe_act(0.0f, uv[2], act_kind, false, beta, linear_beta);
                        dst4[3] = dev_eval_moe_act(0.0f, uv[3], act_kind, false, beta, linear_beta);
                    }
                }
            };

            auto store_i8_vec4 = [](int8_t* dst, const float* src4, float inv) {
                const uint32_t b0 = static_cast<uint8_t>(dev_quant_i8(src4[0] * inv));
                const uint32_t b1 = static_cast<uint8_t>(dev_quant_i8(src4[1] * inv));
                const uint32_t b2 = static_cast<uint8_t>(dev_quant_i8(src4[2] * inv));
                const uint32_t b3 = static_cast<uint8_t>(dev_quant_i8(src4[3] * inv));
                *reinterpret_cast<uint32_t*>(dst) = pack4_i8(b0, b1, b2, b3);
            };

            int8_t* qr = q + row_off + static_cast<size_t>(base);
            if constexpr (kVec4) {
                if constexpr (!G256) {
                    float v[kNv];
#pragma unroll
                    for (int g = 0; g < kNg; ++g) load_eval_vec4(base + (g * SG + lane) * 4, &v[g * 4]);
                    if (rotated) xe::hadamard_sub_group_block_vec4<kBlockK, SG>(sg, lane, v);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                    const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                    if (lane == 0) s[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + static_cast<size_t>(g_idx)] = sc;
#pragma unroll
                    for (int g = 0; g < kNg; ++g)
                        store_i8_vec4(qr + static_cast<ptrdiff_t>(g * SG + lane) * 4, &v[g * 4], inv);
                } else {
                    float v0[kNv], v1[kNv];
#pragma unroll
                    for (int g = 0; g < kNg; ++g) {
                        load_eval_vec4(base + (g * SG + lane) * 4, &v0[g * 4]);
                        load_eval_vec4(base + kBlockK + (g * SG + lane) * 4, &v1[g * 4]);
                    }
                    if (rotated) {
                        xe::hadamard_sub_group_block_vec4<kBlockK, SG>(sg, lane, v0);
                        xe::hadamard_sub_group_block_vec4<kBlockK, SG>(sg, lane, v1);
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
                    if (lane == 0) s[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + static_cast<size_t>(g_idx)] = sc;
#pragma unroll
                    for (int g = 0; g < kNg; ++g) {
                        const ptrdiff_t off4 = static_cast<ptrdiff_t>(g * SG + lane) * 4;
                        store_i8_vec4(qr + off4, &v0[g * 4], inv);
                        store_i8_vec4(qr + kBlockK + off4, &v1[g * 4], inv);
                    }
                }
            } else if constexpr (!G256) {
                float v[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = eval_el(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                if (lane == 0) s[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + static_cast<size_t>(g_idx)] = sc;
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[j * SG + lane] = dev_quant_i8(v[j] * inv);
            } else {
                float v0[kNv], v1[kNv];
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    v0[j] = eval_el(base + j * SG + lane);
                    v1[j] = eval_el(base + kBlockK + j * SG + lane);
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
                if (lane == 0) s[static_cast<size_t>(r) * static_cast<size_t>(ngrp) + static_cast<size_t>(g_idx)] = sc;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    qr[j * SG + lane] = dev_quant_i8(v0[j] * inv);
                    qr[kBlockK + j * SG + lane] = dev_quant_i8(v1[j] * inv);
                }
            }
        }
    }
};

template<int SG, bool BF16_IN>
struct MoeActHadQuantPerRowKernel {
    static constexpr int kWg = 256;
    static constexpr int kNv = kBlockK / SG;
    static constexpr int kNw = kWg / SG;
    const void* gate_up;
    int64_t ld_gu;
    int8_t* q;
    float* s;
    const int32_t* row_expert;
    const int32_t* res_slot;
    const uint64_t* fallback_blobs;
    int inter;
    int n_expert;
    int act_kind;
    bool has_gate;
    bool rotated;
    float beta;
    float linear_beta;
    sycl::local_accessor<float, 1> smax;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const int r = static_cast<int>(it.get_group(0));
            if (row_expert != nullptr && n_expert > 0) {
                if (!expert_flag_live_dev(row_expert[r], n_expert, res_slot, fallback_blobs)) return;
            }
            const auto sg = it.get_sub_group();
            const int lane = static_cast<int>(sg.get_local_linear_id());
            const int sgid = static_cast<int>(sg.get_group_linear_id());
            const int nblk = inter / kBlockK;
            const size_t gu_off = static_cast<size_t>(r) * static_cast<size_t>(ld_gu);

            auto eval_el = [&](int idx) -> float {
                float gv = 0.0f;
                float uv = 0.0f;
                if constexpr (BF16_IN) {
                    const auto* gp = static_cast<const uint16_t*>(gate_up) + gu_off;
                    if (has_gate) {
                        gv = dev_f32_from_bf16(gp[idx]);
                        uv = dev_f32_from_bf16(gp[inter + idx]);
                    } else {
                        uv = dev_f32_from_bf16(gp[idx]);
                    }
                    const float val = dev_eval_moe_act(gv, uv, act_kind, has_gate, beta, linear_beta);
                    return dev_f32_from_bf16(dev_bf16_from_f32(val));
                } else {
                    const auto* gp = static_cast<const float*>(gate_up) + gu_off;
                    if (has_gate) {
                        gv = gp[idx];
                        uv = gp[inter + idx];
                    } else {
                        uv = gp[idx];
                    }
                    return dev_eval_moe_act(gv, uv, act_kind, has_gate, beta, linear_beta);
                }
            };

            float amax = 0.0f;
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = eval_el(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) amax = sycl::fmax(amax, sycl::fabs(v[j]));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            if (lane == 0) smax[static_cast<size_t>(sgid)] = amax;
            sycl::group_barrier(it.get_group());

            float row_max = 0.0f;
#pragma unroll
            for (int wv = 0; wv < kNw; ++wv) row_max = sycl::fmax(row_max, smax[static_cast<size_t>(wv)]);
            row_max = sycl::fmax(row_max, 1e-8f);
            const float inv = 127.0f / row_max;
            if (it.get_local_id(0) == 0) {
                s[r] = rotated ? (row_max / (127.0f * sycl::sqrt(static_cast<float>(kBlockK)))) : (row_max / 127.0f);
            }

            int8_t* qr = q + static_cast<size_t>(r) * static_cast<size_t>(inter);
            for (int blk = sgid; blk < nblk; blk += kNw) {
                float v[kNv];
                const int base = blk * kBlockK;
#pragma unroll
                for (int j = 0; j < kNv; ++j) v[j] = eval_el(base + j * SG + lane);
                if (rotated) xe::hadamard_sub_group_block<kBlockK, SG>(sg, lane, v);
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[base + j * SG + lane] = dev_quant_i8(v[j] * inv);
            }
        }
    }
};

// Unrotated plain group activation quantizer (for moe_ffn when gu.form.rotated == false)
template<int SG, bool BF16_IN, bool G256>
struct PlainQuantGroupKernel {
    static constexpr int kWg = 64;
    static constexpr int kNv = kBlockK / SG;
    const void* x;
    int64_t ldx;
    int8_t* q;
    float* s;
    int M;
    int K;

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
                if constexpr (BF16_IN) {
                    return dev_f32_from_bf16(
                        static_cast<const uint16_t*>(x)[static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                                                        static_cast<size_t>(idx)]);
                } else {
                    return static_cast<const float*>(x)[static_cast<size_t>(m) * static_cast<size_t>(ldx) +
                                                        static_cast<size_t>(idx)];
                }
            };
            int8_t* qr = q + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(base);
            if constexpr (!G256) {
                float v[kNv];
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    v[j] = load_el(base + j * SG + lane);
                    amax = sycl::fmax(amax, sycl::fabs(v[j]));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = amax > 0.0f ? 1.0f / sc : 0.0f;
                if (lane == 0) s[static_cast<size_t>(m) * static_cast<size_t>(ngrp) + static_cast<size_t>(g)] = sc;
#pragma unroll
                for (int j = 0; j < kNv; ++j) qr[j * SG + lane] = dev_quant_i8(v[j] * inv);
            } else {
                float v0[kNv], v1[kNv];
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNv; ++j) {
                    v0[j] = load_el(base + j * SG + lane);
                    v1[j] = load_el(base + kBlockK + j * SG + lane);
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

// ============================================================================
// 6. Deterministic Router-Weighted Combine Kernel
// ============================================================================

template<bool BF16_DOWN, bool BF16_IO>
struct MoeCombineVec4Kernel {
    static constexpr int kWg = 32;
    const void* down_out;
    int64_t ld_down;
    const int32_t* expert_ids;
    const float* router_w;
    const int32_t* slot_map;
    const void* shared;
    const float* shared_gate;
    const int32_t* res_slot;
    const uint64_t* fallback_blobs;
    void* out;
    int64_t ld_out;
    int T;
    int top_k;
    int hidden;
    int n_expert;
    bool add_out;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const int64_t gid = static_cast<int64_t>(it.get_global_linear_id());
        const int h4_n = hidden >> 2;
        const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(h4_n);
        if (gid >= total) return;
        const int t = static_cast<int>(gid / h4_n);
        const int h = static_cast<int>(gid - static_cast<int64_t>(t) * h4_n) << 2;
        const size_t ooff = static_cast<size_t>(t) * static_cast<size_t>(ld_out) + static_cast<size_t>(h);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (add_out) {
            if constexpr (BF16_IO) {
                const auto v = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(static_cast<const uint16_t*>(out) + ooff);
                a0 = dev_f32_from_bf16(v[0]);
                a1 = dev_f32_from_bf16(v[1]);
                a2 = dev_f32_from_bf16(v[2]);
                a3 = dev_f32_from_bf16(v[3]);
            } else {
                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(static_cast<const float*>(out) + ooff);
                a0 = v[0];
                a1 = v[1];
                a2 = v[2];
                a3 = v[3];
            }
        }
        for (int k = 0; k < top_k; ++k) {
            const int s = t * top_k + k;
            if (expert_ids != nullptr && n_expert > 0) {
                if (!expert_flag_live_dev(expert_ids[s], n_expert, res_slot, fallback_blobs)) continue;
            }
            const int row = slot_map != nullptr ? slot_map[s] : s;
            if (row < 0) continue;
            const float rw = router_w[s];
            const size_t doff = static_cast<size_t>(row) * static_cast<size_t>(ld_down) + static_cast<size_t>(h);
            if constexpr (BF16_DOWN) {
                const auto v = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(static_cast<const uint16_t*>(down_out) + doff);
                a0 = sycl::fma(dev_f32_from_bf16(v[0]), rw, a0);
                a1 = sycl::fma(dev_f32_from_bf16(v[1]), rw, a1);
                a2 = sycl::fma(dev_f32_from_bf16(v[2]), rw, a2);
                a3 = sycl::fma(dev_f32_from_bf16(v[3]), rw, a3);
            } else {
                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(static_cast<const float*>(down_out) + doff);
                a0 = sycl::fma(v[0], rw, a0);
                a1 = sycl::fma(v[1], rw, a1);
                a2 = sycl::fma(v[2], rw, a2);
                a3 = sycl::fma(v[3], rw, a3);
            }
        }
        if (shared != nullptr) {
            const float sh_scale =
                shared_gate != nullptr ? (1.0f / (1.0f + sycl::exp(-shared_gate[t]))) : 1.0f;
            const size_t soff = static_cast<size_t>(t) * static_cast<size_t>(hidden) + static_cast<size_t>(h);
            if constexpr (BF16_IO) {
                const auto v = *reinterpret_cast<const sycl::vec<uint16_t, 4>*>(static_cast<const uint16_t*>(shared) + soff);
                a0 = sycl::fma(dev_f32_from_bf16(v[0]), sh_scale, a0);
                a1 = sycl::fma(dev_f32_from_bf16(v[1]), sh_scale, a1);
                a2 = sycl::fma(dev_f32_from_bf16(v[2]), sh_scale, a2);
                a3 = sycl::fma(dev_f32_from_bf16(v[3]), sh_scale, a3);
            } else {
                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(static_cast<const float*>(shared) + soff);
                a0 = sycl::fma(v[0], sh_scale, a0);
                a1 = sycl::fma(v[1], sh_scale, a1);
                a2 = sycl::fma(v[2], sh_scale, a2);
                a3 = sycl::fma(v[3], sh_scale, a3);
            }
        }
        if constexpr (BF16_IO) {
            *reinterpret_cast<sycl::vec<uint16_t, 4>*>(static_cast<uint16_t*>(out) + ooff) = {
                dev_bf16_from_f32(a0), dev_bf16_from_f32(a1), dev_bf16_from_f32(a2), dev_bf16_from_f32(a3)};
        } else {
            *reinterpret_cast<sycl::vec<float, 4>*>(static_cast<float*>(out) + ooff) = {a0, a1, a2, a3};
        }
    }
};

template<bool BF16_DOWN, bool BF16_IO>
struct MoeCombineKernel {
    static constexpr int kWg = 256;
    const void* down_out;
    int64_t ld_down;
    const int32_t* expert_ids;
    const float* router_w;
    const int32_t* slot_map;
    const void* shared;
    const float* shared_gate;
    const int32_t* res_slot;
    const uint64_t* fallback_blobs;
    void* out;
    int64_t ld_out;
    int T;
    int top_k;
    int hidden;
    int n_expert;
    bool add_out;

    [[sycl::reqd_work_group_size(kWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const int64_t gid = static_cast<int64_t>(it.get_global_linear_id());
        const int64_t total = static_cast<int64_t>(T) * static_cast<int64_t>(hidden);
        if (gid >= total) return;
        const int t = static_cast<int>(gid / hidden);
        const int h = static_cast<int>(gid - static_cast<int64_t>(t) * hidden);
        const size_t ooff = static_cast<size_t>(t) * static_cast<size_t>(ld_out) + static_cast<size_t>(h);

        float acc = 0.0f;
        if (add_out) {
            if constexpr (BF16_IO) acc = dev_f32_from_bf16(static_cast<const uint16_t*>(out)[ooff]);
            else acc = static_cast<const float*>(out)[ooff];
        }
        for (int k = 0; k < top_k; ++k) {
            const int s = t * top_k + k;
            if (expert_ids != nullptr && n_expert > 0) {
                if (!expert_flag_live_dev(expert_ids[s], n_expert, res_slot, fallback_blobs)) continue;
            }
            const int row = slot_map != nullptr ? slot_map[s] : s;
            if (row < 0) continue;
            const size_t doff = static_cast<size_t>(row) * static_cast<size_t>(ld_down) + static_cast<size_t>(h);
            const float dv = BF16_DOWN ? dev_f32_from_bf16(static_cast<const uint16_t*>(down_out)[doff])
                                       : static_cast<const float*>(down_out)[doff];
            acc = sycl::fma(dv, router_w[s], acc);
        }
        if (shared != nullptr) {
            const float sh_scale =
                shared_gate != nullptr ? (1.0f / (1.0f + sycl::exp(-shared_gate[t]))) : 1.0f;
            const size_t soff = static_cast<size_t>(t) * static_cast<size_t>(hidden) + static_cast<size_t>(h);
            const float sv = BF16_IO ? dev_f32_from_bf16(static_cast<const uint16_t*>(shared)[soff])
                                     : static_cast<const float*>(shared)[soff];
            acc = sycl::fma(sv, sh_scale, acc);
        }
        if constexpr (BF16_IO) static_cast<uint16_t*>(out)[ooff] = dev_bf16_from_f32(acc);
        else static_cast<float*>(out)[ooff] = acc;
    }
};

// ============================================================================
// 7. Capability probing & dispatchers
// ============================================================================

struct MoeNvProbe {
    int* out;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_global_linear_id() == 0) {
#if STRATA_NV_MMA
            *out = 1;
#else
            *out = 0;
#endif
        }
    }
};

template<class KT>
bool builds(sycl::queue& q) {
    try {
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()},
                                                                       {sycl::get_kernel_id<KT>()});
        return true;
    } catch (const sycl::exception&) {
        return false;
    }
}

bool reported_i8(const std::vector<mx::combination>& combos, size_t m, size_t n, size_t k) {
    for (const auto& c : combos) {
        const bool mm = c.msize == m || (c.msize == 0 && c.max_msize >= m);
        const bool nn = c.nsize == n || (c.nsize == 0 && c.max_nsize >= n);
        const bool kk = c.ksize == k || (c.ksize == 0 && c.max_ksize >= k);
        if (c.atype == mx::matrix_type::sint8 && c.btype == mx::matrix_type::sint8 &&
            c.ctype == mx::matrix_type::sint32 && c.dtype == mx::matrix_type::sint32 && mm && nn && kk) {
            return true;
        }
    }
    return false;
}

bool nv_mma_built(sycl::queue& q) {
    sycl::queue probe(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    int* out = sycl::malloc_device<int>(1, probe);
    if (!out) return false;
    int res = 0;
    try {
        probe.parallel_for(sycl::nd_range<1>(1, 1), MoeNvProbe{out});
        probe.memcpy(&res, out, sizeof(int)).wait();
    } catch (const sycl::exception&) {
        res = 0;
    }
    sycl::free(out, probe);
    return res == 1;
}

int detect_moe_mma_backend(sycl::queue& q) {
    static core::PerDevice<int> per_device;
    return per_device.get(q.get_device(), [&q] {
        if (no_xmx()) return 0;
        const sycl::device d = q.get_device();
        const size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
        const size_t wgm = d.get_info<sycl::info::device::max_work_group_size>();
        if (xe::amd_wmma(d)) {
            return (lmem >= static_cast<size_t>(IqrMoeWmKernel<4>::kLocal) && wgm >= 128u &&
                    builds<IqrMoeWmKernel<4>>(q))
                       ? 3
                       : 0;
        }
        const auto combos = matrix_combinations(d);
        if (lmem >= static_cast<size_t>(IqrMoeXmxKernel<16, 4>::kLocal) && wgm >= 64u && xe::has_sub_group(d, 16) &&
            reported_i8(combos, 8, 16, 32) && builds<IqrMoeXmxKernel<16, 4>>(q)) {
            return 1;
        }
        if (lmem >= static_cast<size_t>(IqrMoeXmxKernel<8, 4>::kLocal) && wgm >= 64u && xe::has_sub_group(d, 8) &&
            reported_i8(combos, 8, 8, 32) && builds<IqrMoeXmxKernel<8, 4>>(q)) {
            return 2;
        }
        if (lmem >= static_cast<size_t>(IqrMoeNvKernel<4>::kLocal) && wgm >= 128u && xe::has_sub_group(d, 32) &&
            reported_i8(combos, 16, 16, 16) && nv_mma_built(q) && builds<IqrMoeNvKernel<4>>(q)) {
            return 4;
        }
        if (lmem >= static_cast<size_t>(IqrMoeJmKernel<4>::kLocal) && wgm >= 128u && xe::has_sub_group(d, 32) &&
            reported_i8(combos, 16, 16, 16) && builds<IqrMoeJmKernel<4>>(q)) {
            return 5;
        }
        return 0;
    });
}

void validate_weights(const MoeExpertWeights& w, const char* what) {
    if (w.n_expert <= 0 || w.mat.rows <= 0 || w.mat.cols <= 0 || (w.mat.cols % kBlockK) != 0) {
        throw core::DeviceError(std::string(what) + ": invalid expert matrix shape");
    }
    if (w.mat.form.kind != Kind::SignedI8 && (w.mat.rows % kTileRows) != 0) {
        throw core::DeviceError(std::string(what) + ": rows must be a multiple of 16");
    }
    if (w.mat.form.scale == ScaleKind::U8Group256RowBf16 && (w.mat.cols % 256) != 0) {
        throw core::DeviceError(std::string(what) + ": U8Group256RowBf16 requires cols % 256 == 0");
    }
    if (!w.blob_base && (!w.codes_ptrs || !w.scale_ptrs)) {
        throw core::DeviceError(std::string(what) + ": missing weight buffers or pointer tables");
    }
}

template<int B, bool ROW_F32, int KW, int SG, bool M24>
sycl::event submit_direct_mad(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                              const int32_t* expert_ids, float* y_f32, uint16_t* y_bf16, int64_t ldy, uint32_t n_slots,
                              uint32_t top_k, bool a_sorted, bool zero_missing) {
    using K_t = IqrMoeDirectMadKernel<B, ROW_F32, KW, SG, M24>;
    return q.submit([&](sycl::handler& h) {
        const size_t red_n = (KW > 1) ? (static_cast<size_t>(KW) * 16u) : 1u;
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
        const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
        h.parallel_for(
            sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
            K_t{w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing, s_red});
    });
}

template<int B>
sycl::event dispatch_direct_mad(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                const int32_t* expert_ids, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                uint32_t n_slots, uint32_t top_k, bool a_sorted, bool zero_missing,
                                uint32_t eff_n_active = 0u) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const bool m24_host = ((w.mad_a24 >> 24) == 0u) || (sg == 16);
    const size_t total_tiles = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
    const bool multi_bucket = (eff_n_active > 0u && eff_n_active < w.n_expert);
    const size_t eff_tiles =
        multi_bucket
            ? ((total_tiles * static_cast<size_t>(eff_n_active) + static_cast<size_t>(w.n_expert) - 1u) /
               static_cast<size_t>(std::max<uint32_t>(1u, w.n_expert)))
            : total_tiles;
    auto pick_kw = [&](auto rf32_tag, auto sg_tag, auto m24_tag) -> sycl::event {
        constexpr bool kRf = decltype(rf32_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr bool kM24 = decltype(m24_tag)::value;
        // Scale Split-K by expected active tiles in this bucket (avoiding 32-thread KW=1 wave starvation and SM89
        // 24-CTA/SM occupancy caps on multi-bucket layers where empty slots exit immediately).
        if constexpr (kSg == 32 && kM24) {
            if ((!multi_bucket && w.nkb <= 4u && eff_tiles >= 512u) || eff_tiles >= 1024u) {
                return submit_direct_mad<B, kRf, 1, kSg, kM24>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots,
                                                               top_k, a_sorted, zero_missing);
            }
            if (eff_tiles >= 512u) {
                return submit_direct_mad<B, kRf, 2, kSg, kM24>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots,
                                                               top_k, a_sorted, zero_missing);
            }
        }
        return submit_direct_mad<B, kRf, 4, kSg, kM24>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                                       a_sorted, zero_missing);
    };
    auto pick_m24 = [&](auto rf32_tag, auto sg_tag) -> sycl::event {
        constexpr bool kRf = decltype(rf32_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        if (m24_host || kSg == 16) return pick_kw(rf32_tag, sg_tag, std::true_type{});
        return submit_direct_mad<B, kRf, 4, kSg, false>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                                        a_sorted, zero_missing);
    };
    if (sg == 16) {
        return rf32 ? pick_m24(std::true_type{}, std::integral_constant<int, 16>{})
                    : pick_m24(std::false_type{}, std::integral_constant<int, 16>{});
    }
    return rf32 ? pick_m24(std::true_type{}, std::integral_constant<int, 32>{})
                : pick_m24(std::false_type{}, std::integral_constant<int, 32>{});
}

template<int K_CAP>
sycl::event submit_direct_pack_unique(sycl::queue& q, const int32_t* expert_ids, uint32_t* d_n_entries,
                                      MoeDedupEntry* entries, uint32_t n_slots, uint32_t n_expert) {
    if (n_expert <= 512u && n_slots <= 128u) {
        if (n_slots <= 64u) {
            using K_t = MoeDirectPackUniqueBitmaskKernel<K_CAP, 2>;
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> s_bm(sycl::range<1>(static_cast<size_t>(n_expert + 1u) * 2u), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_t::kWg), static_cast<size_t>(K_t::kWg)),
                               K_t{expert_ids, d_n_entries, entries, n_slots, n_expert, s_bm});
            });
        }
        using K_t = MoeDirectPackUniqueBitmaskKernel<K_CAP, 4>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> s_bm(sycl::range<1>(static_cast<size_t>(n_expert + 1u) * 4u), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_t::kWg), static_cast<size_t>(K_t::kWg)),
                           K_t{expert_ids, d_n_entries, entries, n_slots, n_expert, s_bm});
        });
    }
    if (n_slots <= 64u) {
        using K_t = MoeDirectPackUniqueKernel<K_CAP, 64>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> s_eid(sycl::range<1>(static_cast<size_t>(K_t::kWg)), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_t::kWg), static_cast<size_t>(K_t::kWg)),
                           K_t{expert_ids, d_n_entries, entries, n_slots, n_expert, s_eid});
        });
    }
    using K_t = MoeDirectPackUniqueKernel<K_CAP, 128>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_eid(sycl::range<1>(static_cast<size_t>(K_t::kWg)), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_t::kWg), static_cast<size_t>(K_t::kWg)),
                       K_t{expert_ids, d_n_entries, entries, n_slots, n_expert, s_eid});
    });
}

template<int K_CAP>
sycl::event submit_direct_pack_buckets(sycl::queue& q, const int32_t* expert_ids, uint32_t* d_n_entries,
                                       MoeDedupEntry* entries, uint32_t n_slots, uint32_t n_expert, uint32_t n_buckets,
                                       uint32_t stride_ent, const MoeBucketLiveDev (&buckets)[kMaxPackBuckets]) {
    if (n_slots <= 64u) {
        using K_t = MoeDirectPackBucketsKernel<K_CAP, 64>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> s_eid(sycl::range<1>(static_cast<size_t>(K_t::kWg)), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(n_buckets) * static_cast<size_t>(K_t::kWg),
                                  static_cast<size_t>(K_t::kWg)),
                K_t{expert_ids, d_n_entries, entries, n_slots, n_expert, stride_ent, buckets[0], buckets[1],
                    buckets[2], buckets[3], buckets[4], buckets[5], buckets[6], buckets[7], buckets[8], buckets[9],
                    buckets[10], buckets[11], s_eid});
        });
    }
    using K_t = MoeDirectPackBucketsKernel<K_CAP, 128>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> s_eid(sycl::range<1>(static_cast<size_t>(K_t::kWg)), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_buckets) * static_cast<size_t>(K_t::kWg),
                              static_cast<size_t>(K_t::kWg)),
            K_t{expert_ids, d_n_entries, entries, n_slots, n_expert, stride_ent, buckets[0], buckets[1], buckets[2],
                buckets[3], buckets[4], buckets[5], buckets[6], buckets[7], buckets[8], buckets[9], buckets[10],
                buckets[11], s_eid});
    });
}

template<int B, bool ROW_F32, int KW, int SG, bool M24, int K_CAP>
sycl::event submit_direct_mad_dedup(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                    const uint32_t* d_n_entries, const MoeDedupEntry* entries, float* y_f32,
                                    uint16_t* y_bf16, int64_t ldy, uint32_t n_slots, uint32_t top_k, bool a_sorted,
                                    bool zero_missing) {
    using K_t = IqrMoeDirectMadDedupKernel<B, ROW_F32, KW, SG, M24, K_CAP>;
    return q.submit([&](sycl::handler& h) {
        const size_t red_n = (KW > 1) ? (static_cast<size_t>(KW) * 16u) : 1u;
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
        const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
        h.parallel_for(
            sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
            K_t{w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, top_k, a_sorted, zero_missing, s_red});
    });
}

template<int B, int K_CAP>
sycl::event dispatch_direct_mad_dedup(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                      const uint32_t* d_n_entries, const MoeDedupEntry* entries, float* y_f32,
                                      uint16_t* y_bf16, int64_t ldy, uint32_t n_slots, uint32_t top_k, bool a_sorted,
                                      bool zero_missing, uint32_t eff_n_active = 0u) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const bool m24_host = ((w.mad_a24 >> 24) == 0u) || (sg == 16);
    const size_t total_tiles = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
    const bool multi_bucket = (eff_n_active > 0u && eff_n_active < w.n_expert);
    const size_t eff_tiles =
        multi_bucket
            ? ((total_tiles * static_cast<size_t>(eff_n_active) + static_cast<size_t>(w.n_expert) - 1u) /
               static_cast<size_t>(std::max<uint32_t>(1u, w.n_expert)))
            : total_tiles;
    auto pick_kw = [&](auto rf32_tag, auto sg_tag, auto m24_tag) -> sycl::event {
        constexpr bool kRf = decltype(rf32_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr bool kM24 = decltype(m24_tag)::value;
        if constexpr (kSg == 32 && kM24) {
            // In Dedup, ~25-35% of trailing slot groups exit immediately (plus non-bucket slots on multi-bucket
            // layers); prefer KW=2 (2 warps/CTA = 48 warps/SM on SM89) for large buckets and KW=4 for small buckets.
            if (!multi_bucket && w.nkb <= 4u && eff_tiles >= 2048u) {
                return submit_direct_mad_dedup<B, kRf, 1, kSg, kM24, K_CAP>(
                    q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
            }
            if (eff_tiles >= 512u) {
                return submit_direct_mad_dedup<B, kRf, 2, kSg, kM24, K_CAP>(
                    q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
            }
        }
        return submit_direct_mad_dedup<B, kRf, 4, kSg, kM24, K_CAP>(
            q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
    };
    auto pick_m24 = [&](auto rf32_tag, auto sg_tag) -> sycl::event {
        constexpr bool kRf = decltype(rf32_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        if (m24_host || kSg == 16) return pick_kw(rf32_tag, sg_tag, std::true_type{});
        return submit_direct_mad_dedup<B, kRf, 4, kSg, false, K_CAP>(
            q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
    };
    if (sg == 16) {
        return rf32 ? pick_m24(std::true_type{}, std::integral_constant<int, 16>{})
                    : pick_m24(std::false_type{}, std::integral_constant<int, 16>{});
    }
    return rf32 ? pick_m24(std::true_type{}, std::integral_constant<int, 32>{})
                : pick_m24(std::false_type{}, std::integral_constant<int, 32>{});
}

template<int K_CAP>
void launch_moe_direct_mad_dedup_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs,
                                      const MoeDirectRoute& route, const uint32_t* d_n_entries,
                                      const MoeDedupEntry* entries, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                      void* stream) {
    auto& q = queue_for(stream);
    const MoeWeightsDev wd = make_weights_dev(w);
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const uint32_t top_k = static_cast<uint32_t>(route.top_k);
    const uint32_t eff_act = (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active) : 0u;
    sycl::event ev;
    switch (w.mat.form.bits) {
        case 2:
            ev = dispatch_direct_mad_dedup<2, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
            break;
        case 3:
            ev = dispatch_direct_mad_dedup<3, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
            break;
        case 4:
            ev = dispatch_direct_mad_dedup<4, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
            break;
        case 5:
            ev = dispatch_direct_mad_dedup<5, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
            break;
        case 6:
            ev = dispatch_direct_mad_dedup<6, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
            break;
        case 7:
            ev = dispatch_direct_mad_dedup<7, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
            break;
        default: throw core::DeviceError("iqr::moe_gemm_direct_dedup: unsupported TrellisMad bit width");
    }
    finish_launch(stream, ev, "iqr_moe_gemm_direct_dedup");
}

template<int G, int KBITS, bool ROW_F32, int KW, int SG, int K_CAP>
sycl::event submit_direct_madg_dedup(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                     const uint32_t* d_n_entries, const MoeDedupEntry* entries, float* y_f32,
                                     uint16_t* y_bf16, int64_t ldy, uint32_t n_slots, uint32_t top_k, bool a_sorted,
                                     bool zero_missing) {
    using K_t = IqrMoeDirectMadgDedupKernel<G, KBITS, ROW_F32, KW, SG, K_CAP>;
    return q.submit([&](sycl::handler& h) {
        const size_t red_n = (KW > 1) ? (static_cast<size_t>(K_CAP * KW) * 16u) : 1u;
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
        const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
        h.parallel_for(
            sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
            K_t{w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, top_k, a_sorted, zero_missing, s_red});
    });
}

template<int G, int KBITS, int K_CAP>
sycl::event dispatch_direct_madg_dedup(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                       const uint32_t* d_n_entries, const MoeDedupEntry* entries, float* y_f32,
                                       uint16_t* y_bf16, int64_t ldy, uint32_t n_slots, uint32_t top_k, bool a_sorted,
                                       bool zero_missing, uint32_t eff_n_active = 0u) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const size_t total_tiles = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
    const bool multi_bucket = (eff_n_active > 0u && eff_n_active < w.n_expert);
    const size_t eff_tiles =
        multi_bucket
            ? ((total_tiles * static_cast<size_t>(eff_n_active) + static_cast<size_t>(w.n_expert) - 1u) /
               static_cast<size_t>(std::max<uint32_t>(1u, w.n_expert)))
            : total_tiles;
    auto pick_kw = [&](auto rf32_tag, auto sg_tag) -> sycl::event {
        constexpr bool kRf = decltype(rf32_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        if constexpr (kSg == 32) {
            if (!multi_bucket && w.nkb <= 4u && eff_tiles >= 2048u) {
                return submit_direct_madg_dedup<G, KBITS, kRf, 1, kSg, K_CAP>(
                    q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
            }
            if (eff_tiles >= 512u) {
                return submit_direct_madg_dedup<G, KBITS, kRf, 2, kSg, K_CAP>(
                    q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
            }
        }
        return submit_direct_madg_dedup<G, KBITS, kRf, 4, kSg, K_CAP>(
            q, w, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing);
    };
    if (sg == 16) {
        return rf32 ? pick_kw(std::true_type{}, std::integral_constant<int, 16>{})
                    : pick_kw(std::false_type{}, std::integral_constant<int, 16>{});
    }
    return rf32 ? pick_kw(std::true_type{}, std::integral_constant<int, 32>{})
                : pick_kw(std::false_type{}, std::integral_constant<int, 32>{});
}

template<int K_CAP>
void launch_moe_direct_madg_dedup_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs,
                                       const MoeDirectRoute& route, const uint32_t* d_n_entries,
                                       const MoeDedupEntry* entries, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                       void* stream) {
    auto& q = queue_for(stream);
    const MoeWeightsDev wd = make_weights_dev(w);
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const uint32_t top_k = static_cast<uint32_t>(route.top_k);
    const uint32_t eff_act = (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active) : 0u;
    sycl::event ev;
    if (w.mat.form.g == 4 && w.mat.form.bits == 5) {
        ev = dispatch_direct_madg_dedup<4, 5, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
    } else if (w.mat.form.g == 2 && w.mat.form.bits == 3) {
        ev = dispatch_direct_madg_dedup<2, 3, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
    } else if (w.mat.form.g == 4 && w.mat.form.bits == 7) {
        ev = dispatch_direct_madg_dedup<4, 7, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
    } else if (w.mat.form.g == 2 && w.mat.form.bits == 5) {
        ev = dispatch_direct_madg_dedup<2, 5, K_CAP>(q, wd, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                                                     top_k, route.a_sorted, route.zero_missing, eff_act);
    } else {
        throw core::DeviceError("iqr::moe_gemm_direct_madg_dedup: unsupported mix.madg (g, k) tuple");
    }
    finish_launch(stream, ev, "iqr_moe_gemm_direct_madg_dedup");
}

template<int B, int KIND_V>
sycl::event submit_direct_lut(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                              const int32_t* expert_ids, float* y_f32, uint16_t* y_bf16, int64_t ldy, uint32_t n_slots,
                              uint32_t top_k, bool a_sorted, bool zero_missing) {
    using K_t = IqrMoeDirectLutKernel<B, KIND_V>;
    const size_t lut_n = (KIND_V == static_cast<int>(Kind::TrellisLut))
                             ? (size_t{1} << w.state_bits)
                             : (KIND_V == static_cast<int>(Kind::ScalarTable) ? 256u : 4u);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int8_t, 1> s_lut(sycl::range<1>(lut_n), h);
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(64u), h);
        const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
        h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                       K_t{w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing, s_lut,
                           s_red});
    });
}

template<int B>
sycl::event dispatch_direct_lut(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                const int32_t* expert_ids, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                uint32_t n_slots, uint32_t top_k, bool a_sorted, bool zero_missing) {
    if (w.kind == static_cast<uint32_t>(Kind::TrellisLut)) {
        return submit_direct_lut<B, static_cast<int>(Kind::TrellisLut)>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy,
                                                                        n_slots, top_k, a_sorted, zero_missing);
    }
    if (w.kind == static_cast<uint32_t>(Kind::ScalarTable)) {
        return submit_direct_lut<B, static_cast<int>(Kind::ScalarTable)>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy,
                                                                         n_slots, top_k, a_sorted, zero_missing);
    }
    return submit_direct_lut<B, static_cast<int>(Kind::Zero)>(q, w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots,
                                                              top_k, a_sorted, zero_missing);
}

template<int G, int KBITS>
sycl::event dispatch_direct_madg(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                 const int32_t* expert_ids, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                 uint32_t n_slots, uint32_t top_k, bool a_sorted, bool zero_missing,
                                 uint32_t eff_n_active = 0u) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(w.N / 16u);
    const bool multi_bucket = (eff_n_active > 0u && eff_n_active < w.n_expert);
    const size_t eff_tiles =
        multi_bucket
            ? ((groups * static_cast<size_t>(eff_n_active) + static_cast<size_t>(w.n_expert) - 1u) /
               static_cast<size_t>(std::max<uint32_t>(1u, w.n_expert)))
            : groups;
    auto submit = [&](auto rf32_tag, auto kw_tag, auto sg_tag) -> sycl::event {
        constexpr bool kRf = decltype(rf32_tag)::value;
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        using K_t = IqrMoeDirectMadgKernel<G, KBITS, kRf, kKw, kSg>;
        const size_t red_n = (kKw > 1) ? (static_cast<size_t>(kKw) * 16u) : 1u;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
            h.parallel_for(
                sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                K_t{w, xq, xs, expert_ids, y_f32, y_bf16, ldy, n_slots, top_k, a_sorted, zero_missing, s_red});
        });
    };
    auto pick_kw = [&](auto rf32_tag) -> sycl::event {
        if (sg == 16) return submit(rf32_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{});
        if ((!multi_bucket && w.nkb <= 4u && eff_tiles >= 512u) || eff_tiles >= 1024u) {
            return submit(rf32_tag, std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        }
        if (eff_tiles >= 512u) {
            return submit(rf32_tag, std::integral_constant<int, 2>{}, std::integral_constant<int, 32>{});
        }
        return submit(rf32_tag, std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{});
    };
    if (rf32) return pick_kw(std::true_type{});
    return pick_kw(std::false_type{});
}

void launch_moe_direct_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                            float* y_f32, uint16_t* y_bf16, int64_t ldy, void* stream) {
    validate_weights(w, "iqr::moe_gemm_direct");
    if (!route.expert_ids || !xq || !xs || (!y_f32 && !y_bf16) || route.T <= 0 || route.top_k <= 0) {
        throw core::DeviceError("iqr::moe_gemm_direct: invalid arguments");
    }
    auto& q = queue_for(stream);
    const MoeWeightsDev wd = make_weights_dev(w);
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const uint32_t top_k = static_cast<uint32_t>(route.top_k);
    const uint32_t eff_act =
        (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active) : 0u;
    sycl::event ev;
    if (w.mat.form.kind == Kind::SignedI8) {
        using K_t = IqrMoeDirectI8Kernel;
        const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>((wd.N + 3u) / 4u);
        ev = q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                            K_t{wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k, route.a_sorted,
                                route.zero_missing});
    } else if (w.mat.form.kind == Kind::TrellisMadG) {
        if (w.mat.form.g == 4 && w.mat.form.bits == 5) {
            ev = dispatch_direct_madg<4, 5>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
        } else if (w.mat.form.g == 2 && w.mat.form.bits == 3) {
            ev = dispatch_direct_madg<2, 3>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
        } else if (w.mat.form.g == 4 && w.mat.form.bits == 7) {
            ev = dispatch_direct_madg<4, 7>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
        } else if (w.mat.form.g == 2 && w.mat.form.bits == 5) {
            ev = dispatch_direct_madg<2, 5>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
        } else {
            throw core::DeviceError("iqr::moe_gemm_direct: unsupported mix.madg (g, k) tuple");
        }
    } else if (w.mat.form.kind == Kind::TrellisMad) {
        switch (w.mat.form.bits) {
            case 2:
                ev = dispatch_direct_mad<2>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
                break;
            case 3:
                ev = dispatch_direct_mad<3>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
                break;
            case 4:
                ev = dispatch_direct_mad<4>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
                break;
            case 5:
                ev = dispatch_direct_mad<5>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
                break;
            case 6:
                ev = dispatch_direct_mad<6>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
                break;
            case 7:
                ev = dispatch_direct_mad<7>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing, eff_act);
                break;
            default: throw core::DeviceError("iqr::moe_gemm_direct: unsupported TrellisMad bit width");
        }
    } else {
        switch (w.mat.form.bits) {
            case 2:
                ev = dispatch_direct_lut<2>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing);
                break;
            case 3:
                ev = dispatch_direct_lut<3>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing);
                break;
            case 4:
                ev = dispatch_direct_lut<4>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing);
                break;
            case 5:
                ev = dispatch_direct_lut<5>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing);
                break;
            case 6:
                ev = dispatch_direct_lut<6>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing);
                break;
            case 7:
                ev = dispatch_direct_lut<7>(q, wd, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, top_k,
                                            route.a_sorted, route.zero_missing);
                break;
            default: throw core::DeviceError("iqr::moe_gemm_direct: unsupported bit width");
        }
    }
    finish_launch(stream, ev, "iqr_moe_gemm_direct");
}

template<int B, bool ROW_F32, int SG, bool M24>
sycl::event submit_direct_mad_fused_combine(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                            const int32_t* expert_ids, const float* router_w, const float* shared_f32,
                                            const uint16_t* shared_bf16, const float* shared_gate, float* out_f32,
                                            uint16_t* out_bf16, int64_t ld_out, uint32_t T, uint32_t top_k,
                                            bool add_out) {
    using K_t = IqrMoeDirectMadFusedCombineKernel<B, ROW_F32, 4, SG, M24>;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_red(sycl::range<1>(size_t{4} * size_t{16}), h);
        const size_t groups = static_cast<size_t>(T) * static_cast<size_t>(w.N / 16u);
        h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                       K_t{w, xq, xs, expert_ids, router_w, shared_f32, shared_bf16, shared_gate, out_f32, out_bf16,
                           ld_out, T, top_k, add_out, s_red});
    });
}

template<int B>
sycl::event dispatch_direct_mad_fused_combine(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                              const int32_t* expert_ids, const float* router_w, const float* shared_f32,
                                              const uint16_t* shared_bf16, const float* shared_gate, float* out_f32,
                                              uint16_t* out_bf16, int64_t ld_out, uint32_t T, uint32_t top_k,
                                              bool add_out) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const bool m24_host = ((w.mad_a24 >> 24) == 0u) || (sg == 16);
    if (sg == 16) {
        return rf32 ? submit_direct_mad_fused_combine<B, true, 16, true>(q, w, xq, xs, expert_ids, router_w, shared_f32,
                                                                         shared_bf16, shared_gate, out_f32, out_bf16,
                                                                         ld_out, T, top_k, add_out)
                    : submit_direct_mad_fused_combine<B, false, 16, true>(q, w, xq, xs, expert_ids, router_w,
                                                                          shared_f32, shared_bf16, shared_gate, out_f32,
                                                                          out_bf16, ld_out, T, top_k, add_out);
    }
    if (m24_host) {
        return rf32 ? submit_direct_mad_fused_combine<B, true, 32, true>(q, w, xq, xs, expert_ids, router_w, shared_f32,
                                                                         shared_bf16, shared_gate, out_f32, out_bf16,
                                                                         ld_out, T, top_k, add_out)
                    : submit_direct_mad_fused_combine<B, false, 32, true>(q, w, xq, xs, expert_ids, router_w,
                                                                          shared_f32, shared_bf16, shared_gate, out_f32,
                                                                          out_bf16, ld_out, T, top_k, add_out);
    }
    return rf32 ? submit_direct_mad_fused_combine<B, true, 32, false>(q, w, xq, xs, expert_ids, router_w, shared_f32,
                                                                      shared_bf16, shared_gate, out_f32, out_bf16,
                                                                      ld_out, T, top_k, add_out)
                : submit_direct_mad_fused_combine<B, false, 32, false>(q, w, xq, xs, expert_ids, router_w, shared_f32,
                                                                       shared_bf16, shared_gate, out_f32, out_bf16,
                                                                       ld_out, T, top_k, add_out);
}

template<bool BF16_OUT>
void launch_moe_direct_fused_combine_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs,
                                          const int32_t* expert_ids, const float* router_w, int T, int top_k,
                                          const void* shared, const float* shared_gate, void* out, int64_t ld_out,
                                          bool add_out, void* stream) {
    auto& q = queue_for(stream);
    const MoeWeightsDev wd = make_weights_dev(w);
    const float* shared_f32 = BF16_OUT ? nullptr : static_cast<const float*>(shared);
    const uint16_t* shared_bf16 = BF16_OUT ? static_cast<const uint16_t*>(shared) : nullptr;
    float* out_f32 = BF16_OUT ? nullptr : static_cast<float*>(out);
    uint16_t* out_bf16 = BF16_OUT ? static_cast<uint16_t*>(out) : nullptr;
    sycl::event ev;
    switch (w.mat.form.bits) {
        case 2:
            ev = dispatch_direct_mad_fused_combine<2>(q, wd, xq, xs, expert_ids, router_w, shared_f32, shared_bf16,
                                                      shared_gate, out_f32, out_bf16, ld_out, static_cast<uint32_t>(T),
                                                      static_cast<uint32_t>(top_k), add_out);
            break;
        case 3:
            ev = dispatch_direct_mad_fused_combine<3>(q, wd, xq, xs, expert_ids, router_w, shared_f32, shared_bf16,
                                                      shared_gate, out_f32, out_bf16, ld_out, static_cast<uint32_t>(T),
                                                      static_cast<uint32_t>(top_k), add_out);
            break;
        case 4:
            ev = dispatch_direct_mad_fused_combine<4>(q, wd, xq, xs, expert_ids, router_w, shared_f32, shared_bf16,
                                                      shared_gate, out_f32, out_bf16, ld_out, static_cast<uint32_t>(T),
                                                      static_cast<uint32_t>(top_k), add_out);
            break;
        case 5:
            ev = dispatch_direct_mad_fused_combine<5>(q, wd, xq, xs, expert_ids, router_w, shared_f32, shared_bf16,
                                                      shared_gate, out_f32, out_bf16, ld_out, static_cast<uint32_t>(T),
                                                      static_cast<uint32_t>(top_k), add_out);
            break;
        case 6:
            ev = dispatch_direct_mad_fused_combine<6>(q, wd, xq, xs, expert_ids, router_w, shared_f32, shared_bf16,
                                                      shared_gate, out_f32, out_bf16, ld_out, static_cast<uint32_t>(T),
                                                      static_cast<uint32_t>(top_k), add_out);
            break;
        case 7:
            ev = dispatch_direct_mad_fused_combine<7>(q, wd, xq, xs, expert_ids, router_w, shared_f32, shared_bf16,
                                                      shared_gate, out_f32, out_bf16, ld_out, static_cast<uint32_t>(T),
                                                      static_cast<uint32_t>(top_k), add_out);
            break;
        default: throw core::DeviceError("iqr::moe_gemm_direct_fused: unsupported TrellisMad bit width");
    }
    finish_launch(stream, ev, "iqr_moe_direct_fused_combine");
}

template<class KT>
sycl::event launch_moe_mma_k(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        const size_t n_tn = static_cast<size_t>((a.w.N + static_cast<uint32_t>(KT::BN) - 1u) / static_cast<uint32_t>(KT::BN));
        const size_t groups = static_cast<size_t>(max_runs) * n_tn;
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{a, lm});
    });
}

template<class KT>
sycl::event launch_moe_esimd_k(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    const size_t n_tn = static_cast<size_t>((a.w.N + static_cast<uint32_t>(KT::BN) - 1u) / static_cast<uint32_t>(KT::BN));
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kThreads), static_cast<size_t>(KT::kThreads)),
                       KT{a});
    });
}

template<template<int> class KT>
sycl::event dispatch_moe_esimd_mad_b(sycl::queue& q, const MoeMmaArgs& a, int b, uint32_t max_runs) {
    switch (b) {
        case 2: return launch_moe_esimd_k<KT<2>>(q, a, max_runs);
        case 3: return launch_moe_esimd_k<KT<3>>(q, a, max_runs);
        case 4: return launch_moe_esimd_k<KT<4>>(q, a, max_runs);
        case 5: return launch_moe_esimd_k<KT<5>>(q, a, max_runs);
        case 6: return launch_moe_esimd_k<KT<6>>(q, a, max_runs);
        default: return launch_moe_esimd_k<KT<7>>(q, a, max_runs);
    }
}

template<template<int> class KT>
sycl::event dispatch_moe_esimd_b(sycl::queue& q, const MoeMmaArgs& a, int b, uint32_t max_runs) {
    switch (b) {
        case 2: return launch_moe_esimd_k<KT<2>>(q, a, max_runs);
        case 3: return launch_moe_esimd_k<KT<3>>(q, a, max_runs);
        case 4: return launch_moe_esimd_k<KT<4>>(q, a, max_runs);
        case 5: return launch_moe_esimd_k<KT<5>>(q, a, max_runs);
        case 6: return launch_moe_esimd_k<KT<6>>(q, a, max_runs);
        case 7: return launch_moe_esimd_k<KT<7>>(q, a, max_runs);
        default: return launch_moe_esimd_k<KT<8>>(q, a, max_runs);
    }
}

template<template<int> class KT>
sycl::event dispatch_moe_mma_b(sycl::queue& q, const MoeMmaArgs& a, int b, uint32_t max_runs) {
    switch (b) {
        case 2: return launch_moe_mma_k<KT<2>>(q, a, max_runs);
        case 3: return launch_moe_mma_k<KT<3>>(q, a, max_runs);
        case 4: return launch_moe_mma_k<KT<4>>(q, a, max_runs);
        case 5: return launch_moe_mma_k<KT<5>>(q, a, max_runs);
        case 6: return launch_moe_mma_k<KT<6>>(q, a, max_runs);
        case 7: return launch_moe_mma_k<KT<7>>(q, a, max_runs);
        case 10: return launch_moe_mma_k<KT<10>>(q, a, max_runs);
        case 11: return launch_moe_mma_k<KT<11>>(q, a, max_runs);
        case 12: return launch_moe_mma_k<KT<12>>(q, a, max_runs);
        case 13: return launch_moe_mma_k<KT<13>>(q, a, max_runs);
        default: return launch_moe_mma_k<KT<8>>(q, a, max_runs);
    }
}

template<int B> using MoeXmx16 = IqrMoeXmxKernel<16, B>;
template<int B> using MoeXmx8 = IqrMoeXmxKernel<8, B>;
template<int B> using MoeWm = IqrMoeWmKernel<B>;
template<int B> using MoeNv = IqrMoeNvKernel<B>;
template<int B> using MoeJm = IqrMoeJmKernel<B>;

// Large-M tiles (E2): NSGM M-subgroups share one decoded B weight panel in SLM with zero extra per-lane
// accumulator registers (2x-4x fewer weight fetches and TrellisMad decodes per token on large prefill batches).
template<int B> using MoeXmx16Lg64 = IqrMoeXmxKernel<16, B, 32, 2>;
template<int B> using MoeXmx16Lg128 = IqrMoeXmxKernel<16, B, 32, 4>;
template<int B> using MoeXmx128 = IqrMoeXmx128Kernel<B, 64>;
template<int B> using MoeXmx128M128 = IqrMoeXmx128Kernel<B, 128>;
template<int B> using MoeXmx128Esimd = IqrMoeXmx128EsimdKernel<B, 64, 128, false>;
template<int B> using MoeXmx128EsimdFast = IqrMoeXmx128EsimdKernel<B, 64, 128, true>;
template<int B> using MoeXmx128EsimdM128 = IqrMoeXmx128EsimdKernel<B, 128, 128, false>;
template<int B> using MoeXmx128EsimdM128Fast = IqrMoeXmx128EsimdKernel<B, 128, 128, true>;
template<int B> using MoeXmx256EsimdM128 = IqrMoeXmx128EsimdKernel<B, 128, 256, false>;
template<int B> using MoeXmx128GuActEsimd = IqrMoeXmx128GuActEsimdKernel<B, false>;
template<int B> using MoeXmx128GuActEsimdFast = IqrMoeXmx128GuActEsimdKernel<B, true>;
template<int B> using MoeXmx8Esimd16 = IqrMoeXmx8EsimdKernel<B, 16, 64, false>;
template<int B> using MoeXmx8Esimd16Fast = IqrMoeXmx8EsimdKernel<B, 16, 64, true>;
template<int B> using MoeXmx8Esimd32 = IqrMoeXmx8EsimdKernel<B, 32, 64, false>;
template<int B> using MoeXmx8Esimd32Fast = IqrMoeXmx8EsimdKernel<B, 32, 64, true>;
template<int B> using MoeXmx8Esimd64 = IqrMoeXmx8EsimdKernel<B, 64, 128, false>;
template<int B> using MoeXmx8Esimd64Fast = IqrMoeXmx8EsimdKernel<B, 64, 128, true>;
template<int B> using MoeXmx8Lg64 = IqrMoeXmxKernel<8, B, 32, 2>;
template<int B> using MoeWmLg128 = IqrMoeWmKernel<B, 4, 2>;
template<int B> using MoeWm128 = IqrMoeWm128Kernel<B, 64>;
template<int B> using MoeWm128M128 = IqrMoeWm128Kernel<B, 128>;
template<int B> using MoeWm128GuAct = IqrMoeWm128GuActKernel<B, 64>;
template<int B> using MoeWm128GuAct128 = IqrMoeWm128GuActKernel<B, 128>;
template<int B> using MoeNvLg64 = IqrMoeNvKernel<B, 4, 2>;
template<int B> using MoeNvLg128 = IqrMoeNvKernel<B, 4, 4>;
template<int B> using MoeNv128 = IqrMoeNv128Kernel<B, 64>;
template<int B> using MoeNv128M128 = IqrMoeNv128Kernel<B, 128>;
template<int B> using MoeNv128GuAct = IqrMoeNv128GuActKernel<B>;
template<int B> using MoeJmLg64 = IqrMoeJmKernel<B, 2, 2>;

// Batched MoE dequantizer: unpacks all live experts in a bucket with >=1 routed tokens into contiguous int8 scratch
// (`w8_base + slot * w8_stride`) once per prefill chunk, unlocking pure-INT8 (B=8) wide-tile MoE GEMM across all 3 GPUs.
template<int B>
struct IqrMoeDequantToI8Kernel {
    static constexpr int kWaves = 4;
    static constexpr int kLanes = kWaves * 32;  // 128 threads
    static constexpr int kTrLd = 33;
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kLocal = kWaves * kTrDwords * 4;  // 8448 B
    MoeWeightsDev w;
    const int32_t* expert_off;
    int8_t* w8_base;
    size_t w8_stride;
    size_t scale_off;     // > 0: unified multi-bucket mode (slot = e)
    uint32_t scale_mode;  // 0: single-bucket w8 only, 1: RowF32 [N], 2: Bf16Group128 [N, nkb]
    uint32_t wgs_per_exp;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(32))]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t e = gid / wgs_per_exp;
        if (e >= w.n_expert) return;
        if (expert_off[e + 1u] <= expert_off[e]) return;
        const int32_t sl =
            (scale_mode > 0u) ? static_cast<int32_t>(e)
                              : ((w.blob_base != nullptr && w.res_slot != nullptr) ? w.res_slot[e]
                                                                                   : static_cast<int32_t>(e));
        if (sl < 0) return;
        DevCtx c{};
        if (!resolve_expert_dev(w, static_cast<int32_t>(e), c)) return;

        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t wg_in_e = gid - e * wgs_per_exp;
        const uint32_t n_tiles = c.N / 16u;
        const uint32_t total = n_tiles * c.nkb;
        const uint32_t uid = wg_in_e * static_cast<uint32_t>(kWaves) + static_cast<uint32_t>(sgid);
        if (uid >= total) return;
        const uint32_t rt = uid / c.nkb;
        const uint32_t kb = uid - rt * c.nkb;

        auto* s_tr = reinterpret_cast<uint32_t*>(lm.template get_multi_ptr<sycl::access::decorated::no>().get()) +
                     static_cast<size_t>(sgid) * kTrDwords;
        decode_unit_to_str32<B, kTrLd, 1>(c, rt, kb, lane, s_tr, 0);
        sycl::group_barrier(sg);

        int8_t* dst = w8_base + static_cast<size_t>(sl) * w8_stride;
        const uint32_t row0 = rt * 16u;
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        const int dr = lane >> 3;
        const int c16 = lane & 7;
#pragma unroll
        for (int rr = 0; rr < 16; rr += 4) {
            const uint32_t* src = s_tr + static_cast<size_t>(rr + dr) * kTrLd + static_cast<size_t>(c16) * 4u;
            const u32x4 v{src[0], src[1], src[2], src[3]};
            *reinterpret_cast<u32x4*>(dst + static_cast<size_t>(row0 + static_cast<uint32_t>(rr + dr)) *
                                                static_cast<size_t>(c.K) +
                                      k0 + static_cast<size_t>(c16) * 16u) = v;
        }
        if (scale_mode == 1u && kb == 0u && lane < 16) {
            reinterpret_cast<float*>(dst + scale_off)[row0 + static_cast<uint32_t>(lane)] =
                static_cast<const float*>(c.scale)[row0 + static_cast<uint32_t>(lane)];
        } else if (scale_mode == 2u && lane < 16) {
            const uint32_t r = row0 + static_cast<uint32_t>(lane);
            uint16_t sh = 0u;
            if (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) {
                const size_t sidx =
                    (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                        ? (static_cast<size_t>(r) * c.nkb + kb)
                        : ((static_cast<size_t>(r >> 4) * c.nkb + kb) * 16u + static_cast<size_t>(r & 15u));
                sh = static_cast<const uint16_t*>(c.scale)[sidx];
            } else {
                sh = dev_bf16_from_f32(eval_row_scale_dyn(c, r) * eval_fold_scale_dyn(c, r, kb));
            }
            reinterpret_cast<uint16_t*>(dst + scale_off)[static_cast<size_t>(r) * c.nkb + kb] = sh;
        }
    }
};

// Native SG=16 MoE dequantizer for 16-wide GPUs (avoids SIMD32 emulation on Xe2 while keeping coalesced 128B stores).
template<int B>
struct IqrMoeDequantToI8Sg16Kernel {
    static constexpr int kWaves = 8;
    static constexpr int kLanes = kWaves * 16;  // 128 threads
    static constexpr int kTrLd = 33;
    static constexpr int kTrDwords = 16 * kTrLd;
    static constexpr int kLocal = kWaves * kTrDwords * 4;  // 16896 B
    MoeWeightsDev w;
    const int32_t* expert_off;
    int8_t* w8_base;
    size_t w8_stride;
    size_t scale_off;
    uint32_t scale_mode;
    uint32_t wgs_per_exp;
    sycl::local_accessor<uint8_t, 1> lm;

    [[sycl::reqd_work_group_size(kLanes), sycl::reqd_sub_group_size(STRATA_SUB_GROUP(16))]]
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t gid = static_cast<uint32_t>(it.get_group(0));
        const uint32_t e = gid / wgs_per_exp;
        if (e >= w.n_expert) return;
        if (expert_off[e + 1u] <= expert_off[e]) return;
        const int32_t sl =
            (scale_mode > 0u) ? static_cast<int32_t>(e)
                              : ((w.blob_base != nullptr && w.res_slot != nullptr) ? w.res_slot[e]
                                                                                   : static_cast<int32_t>(e));
        if (sl < 0) return;
        DevCtx c{};
        if (!resolve_expert_dev(w, static_cast<int32_t>(e), c)) return;

        const auto sg = it.get_sub_group();
        const int sgid = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint32_t wg_in_e = gid - e * wgs_per_exp;
        const uint32_t n_tiles = c.N / 16u;
        const uint32_t total = n_tiles * c.nkb;
        const uint32_t uid = wg_in_e * static_cast<uint32_t>(kWaves) + static_cast<uint32_t>(sgid);
        if (uid >= total) return;
        const uint32_t rt = uid / c.nkb;
        const uint32_t kb = uid - rt * c.nkb;

        auto* s_tr = reinterpret_cast<uint32_t*>(lm.template get_multi_ptr<sycl::access::decorated::no>().get()) +
                     static_cast<size_t>(sgid) * kTrDwords;
        decode_unit_to_str32<B, kTrLd, 1>(c, rt, kb, lane, s_tr, 0);
        decode_unit_to_str32<B, kTrLd, 1>(c, rt, kb, lane + 16, s_tr, 0);
        sycl::group_barrier(sg);

        int8_t* dst = w8_base + static_cast<size_t>(sl) * w8_stride;
        const uint32_t row0 = rt * 16u;
        const size_t k0 = static_cast<size_t>(kb) * kBlockK;
        const int dr = lane >> 3;   // 0..1
        const int c16 = lane & 7;   // 0..7 (8 * 16B = 128B coalesced line)
#pragma unroll
        for (int rr = 0; rr < 16; rr += 2) {
            const uint32_t* src = s_tr + static_cast<size_t>(rr + dr) * kTrLd + static_cast<size_t>(c16) * 4u;
            const u32x4 v{src[0], src[1], src[2], src[3]};
            *reinterpret_cast<u32x4*>(dst + static_cast<size_t>(row0 + static_cast<uint32_t>(rr + dr)) *
                                                static_cast<size_t>(c.K) +
                                      k0 + static_cast<size_t>(c16) * 16u) = v;
        }
        if (scale_mode == 1u && kb == 0u) {
            reinterpret_cast<float*>(dst + scale_off)[row0 + static_cast<uint32_t>(lane)] =
                static_cast<const float*>(c.scale)[row0 + static_cast<uint32_t>(lane)];
        } else if (scale_mode == 2u) {
            const uint32_t r = row0 + static_cast<uint32_t>(lane);
            uint16_t sh = 0u;
            if (c.scale_kind == static_cast<uint32_t>(ScaleKind::Bf16Group128)) {
                const size_t sidx =
                    (c.kind == static_cast<uint32_t>(Kind::SignedI8))
                        ? (static_cast<size_t>(r) * c.nkb + kb)
                        : ((static_cast<size_t>(r >> 4) * c.nkb + kb) * 16u + static_cast<size_t>(r & 15u));
                sh = static_cast<const uint16_t*>(c.scale)[sidx];
            } else {
                sh = dev_bf16_from_f32(eval_row_scale_dyn(c, r) * eval_fold_scale_dyn(c, r, kb));
            }
            reinterpret_cast<uint16_t*>(dst + scale_off)[static_cast<size_t>(r) * c.nkb + kb] = sh;
        }
    }
};

template<int B, template<int> class KT>
sycl::event launch_moe_dequant_i8_kt(sycl::queue& q, const MoeWeightsDev& w, const int32_t* expert_off,
                                     int8_t* w8_base, size_t w8_stride, size_t scale_off, uint32_t scale_mode) {
    using K_t = KT<B>;
    const uint32_t units_per_exp = (w.N / 16u) * w.nkb;
    const uint32_t wgs_per_exp = (units_per_exp + static_cast<uint32_t>(K_t::kWaves) - 1u) /
                                 static_cast<uint32_t>(K_t::kWaves);
    const size_t groups = static_cast<size_t>(w.n_expert) * static_cast<size_t>(wgs_per_exp);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(K_t::kLocal)), h);
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(K_t::kLanes), static_cast<size_t>(K_t::kLanes)),
                       K_t{w, expert_off, w8_base, w8_stride, scale_off, scale_mode, wgs_per_exp, lm});
    });
}

sycl::event dispatch_moe_dequant_i8(sycl::queue& q, const MoeWeightsDev& w, const int32_t* expert_off, int b_code,
                                    int8_t* w8_base, size_t w8_stride, size_t scale_off = 0u,
                                    uint32_t scale_mode = 0u) {
    const bool use_sg16 = (pick_gemv_sg(q.get_device()) == 16);
    auto go = [&](auto b_tag) {
        constexpr int kB = decltype(b_tag)::value;
        return use_sg16 ? launch_moe_dequant_i8_kt<kB, IqrMoeDequantToI8Sg16Kernel>(q, w, expert_off, w8_base,
                                                                                    w8_stride, scale_off, scale_mode)
                        : launch_moe_dequant_i8_kt<kB, IqrMoeDequantToI8Kernel>(q, w, expert_off, w8_base, w8_stride,
                                                                                scale_off, scale_mode);
    };
    switch (b_code) {
        case 2: return go(std::integral_constant<int, 2>{});
        case 3: return go(std::integral_constant<int, 3>{});
        case 4: return go(std::integral_constant<int, 4>{});
        case 5: return go(std::integral_constant<int, 5>{});
        case 6: return go(std::integral_constant<int, 6>{});
        case 7: return go(std::integral_constant<int, 7>{});
        case 8: return go(std::integral_constant<int, 8>{});
        case 10: return go(std::integral_constant<int, 10>{});
        case 11: return go(std::integral_constant<int, 11>{});
        case 12: return go(std::integral_constant<int, 12>{});
        default: return go(std::integral_constant<int, 13>{});
    }
}

int8_t* acquire_moe_i8_scratch(sycl::queue& q, void* stream, size_t bytes) {
    constexpr size_t kMaxMoeI8ScratchBytes = size_t{1024} << 20;
    if (bytes == 0 || bytes > kMaxMoeI8ScratchBytes) return nullptr;
    const size_t alloc_bytes = align256(bytes);
    const int ordinal = core::Runtime::of_queue(q).ordinal();
    const core::BudgetGrant grant = core::PrefillVramBudget::for_device(ordinal).acquire(
        core::BudgetSlot::AuxW8Fp8Scratch, alloc_bytes, alloc_bytes, 256u, stream);
    return (grant.ok() && grant.bytes >= alloc_bytes) ? static_cast<int8_t*>(grant.ptr) : nullptr;
}

template<class KT>
bool moe_mma_fits(const sycl::device& d) noexcept {
    return d.get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(KT::kLocal) &&
           d.get_info<sycl::info::device::max_work_group_size>() >= static_cast<size_t>(KT::kLanes);
}

template<class KT>
bool moe_esimd_fits(const sycl::device& d) noexcept {
    return d.get_info<sycl::info::device::local_mem_size>() >= static_cast<size_t>(KT::kLocal) &&
           d.get_info<sycl::info::device::max_work_group_size>() >= static_cast<size_t>(KT::kThreads);
}

bool iqr_moe_esimd_enabled() noexcept {
    static const bool on = strata::env_auto("MOE_ESIMD") != 0;
    return on;
}

bool moe_esimd_usable(const sycl::device& d) {
    static core::PerDevice<bool> cache;
    return cache.get(d, [&d] { return xe::int8_dpas16(d); });
}

bool moe_esimd8_usable(const sycl::device& d) {
    static core::PerDevice<bool> cache;
    return cache.get(d, [&d] { return xe::int8_dpas8(d); });
}

bool iqr_moe_large_m_enabled() noexcept {
    static const bool on = strata::env_auto("MOE_LARGE_M") != 0;
    return on;
}

bool iqr_moe_gu_fuse_enabled() noexcept {
    static const bool on = strata::env_auto("MOE_GU_FUSE") != 0;
    return on;
}

int iqr_moe_direct_multi_mode() noexcept {
    static const int mode = [] {
        const char* v = strata::env_get("MOE_DIRECT_MULTI");
        if (v == nullptr || v[0] == '\0') return -1;   // auto
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    return mode;
}

int iqr_moe_dedup_mode() noexcept {
    static const int mode = [] {
        const char* v = strata::env_get("MOE_DEDUP");
        if (v == nullptr || v[0] == '\0') return -1;   // auto
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    return mode;
}

int iqr_moe_direct_kw() noexcept {
    static const int kw = [] {
        const char* v = strata::env_get("MOE_DIRECT_KW");
        if (v == nullptr || v[0] == '\0') return 0;   // auto
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    return kw;
}

int iqr_moe_dedup_kcap() noexcept {
    static const int kcap = [] {
        const char* v = strata::env_get("MOE_DEDUP_KCAP");
        if (v == nullptr || v[0] == '\0') return 0;   // auto
        const int parsed = static_cast<int>(std::strtol(v, nullptr, 10));
        return (parsed == 2 || parsed == 4 || parsed == 8) ? parsed : 0;
    }();
    return kcap;
}

bool iqr_moe_esimd_dedup_enabled(const sycl::device& d) {
    static const bool env_on = strata::env_auto("MOE_ESIMD_DEDUP") != 0;
    return env_on && iqr_moe_esimd_enabled() && moe_esimd_usable(d);
}

int direct_multi_fmt_mode(const MoeExpertWeights* buckets, int n_b) noexcept {
    bool has_mad_2 = false, has_mad_3 = false, has_mad_4 = false, has_mad_5 = false;
    bool has_mad_6 = false, has_mad_7 = false;
    bool has_madg_23 = false, has_madg_25 = false, has_madg_other = false, has_i8 = false;
    for (int i = 0; i < n_b; ++i) {
        const auto& f = buckets[i].mat.form;
        if (f.kind == Kind::TrellisMad) {
            if (f.bits >= 7) has_mad_7 = true;
            else if (f.bits == 6) has_mad_6 = true;
            else if (f.bits == 5) has_mad_5 = true;
            else if (f.bits == 4) has_mad_4 = true;
            else if (f.bits == 3) has_mad_3 = true;
            else has_mad_2 = true;
        } else if (f.kind == Kind::TrellisMadG) {
            if (f.g == 2 && f.bits == 5) has_madg_25 = true;
            else if (f.g == 2 && f.bits == 3) has_madg_23 = true;
            else has_madg_other = true;
        } else if (f.kind == Kind::SignedI8) {
            has_i8 = true;
        }
    }
    const bool has_mad_hi = has_mad_6 || has_mad_7;
    const bool has_madg_g2 = has_madg_23 || has_madg_25;
    const bool has_madg = has_madg_g2 || has_madg_other;
    const bool has_mad_lo = has_mad_2 || has_mad_3 || has_mad_4 || has_mad_5;
    if (has_madg && !has_mad_lo && !has_mad_hi && !has_i8) return 4;
    if (has_i8 && !has_mad_lo && !has_mad_hi && !has_madg) return 5;
    if (!has_madg && !has_mad_2 && !has_mad_3 && !has_mad_4 && !has_mad_7 &&
        (has_mad_5 || has_mad_6) && (has_mad_6 || has_i8))
        return 9;
    if (has_i8 || (has_madg && has_mad_hi)) return 3;
    if (has_madg_25 && !has_madg_23 && !has_madg_other && !has_mad_4 && !has_mad_5 && !has_mad_hi &&
        (has_mad_2 || has_mad_3))
        return 7;
    if (has_madg_25 && !has_madg_23 && !has_madg_other && !has_mad_2 && !has_mad_5 && !has_mad_hi &&
        (has_mad_3 || has_mad_4))
        return 10;
    if (!has_madg && !has_mad_2 && !has_mad_hi && !has_i8 && (has_mad_3 || has_mad_4 || has_mad_5)) return 11;
    if (has_madg_g2 && !has_madg_other && has_mad_2 && !has_mad_3 && !has_mad_4 && !has_mad_5 && !has_mad_hi) return 8;
    if (has_madg && !has_mad_5) return 6;
    if (has_madg) return 2;
    if (has_mad_hi) return 1;
    return 0;
}

bool direct_multi_all_row_f32(const MoeExpertWeights* buckets, int n_b) noexcept {
    if (n_b <= 0) return false;
    for (int i = 0; i < n_b; ++i) {
        if (buckets[i].mat.form.scale != ScaleKind::RowF32) return false;
    }
    return true;
}

bool direct_multi_fast_scale_ok(const MoeExpertWeights* buckets, int n_b) noexcept {
    if (n_b <= 0) return false;
    for (int i = 0; i < n_b; ++i) {
        const auto sc = buckets[i].mat.form.scale;
        if ((sc != ScaleKind::RowF32 && sc != ScaleKind::Bf16Group128) || buckets[i].mat.has_scale2) return false;
    }
    return true;
}

bool can_direct_multi_buckets(const MoeExpertWeights* buckets, int n_b, bool is_hip = false,
                              bool is_intel = false, bool force_on = false, int T = 1) noexcept {
    const int mode = force_on ? 1 : iqr_moe_direct_multi_mode();
    if (mode == 0) return false;
    if (n_b <= 0 || n_b > kMaxDirectMultiBuckets) return false;
    const int fm = direct_multi_fmt_mode(buckets, n_b);
    // On graph-captured backends with sub-microsecond node transitions (CUDA Graphs), per-bucket specialized
    // double-buffered 48-reg IqrMoeDirectMadgKernel / IqrMoeDirectMadgDedupKernel<..., 4> beats the 96-reg
    // multi-format kernel across T = 1..8 while sharing expert weights across up to 4 slots. On Level-Zero and HIP,
    // single-launch DirectMulti / DirectMultiDedup collapses heterogeneous buckets into one launch.
    const bool graph_low_launch_cost = (!is_hip && !is_intel);
    (void) T;
    if (mode < 0) {
        if (graph_low_launch_cost &&
            (fm == 2 || fm == 3 || fm == 4 || fm == 6 || fm == 7 || fm == 8 || fm == 9 || fm == 10))
            return false;
        if (!is_hip && T < 2 && fm == 3) return false;
    }
    const int64_t rows0 = buckets[0].mat.rows;
    const int64_t cols0 = buckets[0].mat.cols;
    const int n_exp0 = buckets[0].n_expert;
    if (rows0 <= 0 || (rows0 % 16) != 0 || cols0 <= 0 || (cols0 % kBlockK) != 0 || n_exp0 <= 0) return false;
    for (int i = 0; i < n_b; ++i) {
        const auto& w = buckets[i];
        if (w.mat.rows != rows0 || w.mat.cols != cols0 || w.n_expert != n_exp0) return false;
        const auto& f = w.mat.form;
        const bool ok_mad =
            (f.kind == Kind::TrellisMad && f.bits >= 2 && f.bits <= 7 && (f.mad_a & ~0xFFFFFFu) == 0u);
        const bool ok_madg = (f.kind == Kind::TrellisMadG && madg_recipe_valid(f.g, f.bits, f.state_bits, f.run_rows));
        const bool ok_i8 = (f.kind == Kind::SignedI8);
        if (!ok_mad && !ok_madg && !ok_i8) return false;
    }
    return true;
}

int iqr_moe_pshare_nw() noexcept {
    static const int nw = [] {
        const char* v = strata::env_get("MOE_PSHARE");
        if (v == nullptr || v[0] == '\0') return -1;  // auto
        const int p = static_cast<int>(std::strtol(v, nullptr, 10));
        return (p == 0 || p == 8) ? p : -1;
    }();
    return nw;
}

bool try_launch_moe_direct_multi_pshare_dedup(sycl::queue& q, const MoeDirectMultiTable& tbl, int fmt_mode,
                                              bool all_row_f32, bool fast_scale_ok, int sg, const int8_t* xq,
                                              const float* xs, const MoeDirectRoute& route, const uint32_t* d_n_entries,
                                              const MoeDedupEntry* entries, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                              void* stream) {
    // On HIP (SG=32 / gfx1200), 4-wave Split-K double-buffered IqrMoeDirectMultiDedupKernel outperforms the 8-wave
    // KW=1 PShare loop and avoids a gfx1200 hang on the multi-branch group_barrier paths (FMT_MODE=10/11).
    if (q.get_device().get_backend() == sycl::backend::ext_oneapi_hip) return false;
    const int env = iqr_moe_pshare_nw();
    if (env == 0) return false;
    if (!fast_scale_ok || (fmt_mode != 7 && fmt_mode != 8 && fmt_mode != 9 && fmt_mode != 10 && fmt_mode != 11))
        return false;
    constexpr int kNw = 8;
    if ((tbl.N % static_cast<uint32_t>(16 * kNw)) != 0u) return false;
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const size_t n_wg_rt = static_cast<size_t>(tbl.N / static_cast<uint32_t>(16 * kNw));
    const size_t groups = static_cast<size_t>(n_slots) * n_wg_rt;
    auto submit_ps = [&](auto sg_tag, auto fm_tag, auto rf_tag) -> sycl::event {
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr int kFm = decltype(fm_tag)::value;
        constexpr bool kRf = decltype(rf_tag)::value;
        using K_t = IqrMoeDirectMultiPShareKernel<kNw, kSg, kFm, true, kRf>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> s_p(sycl::range<1>(K_t::kSlmU32), h);
            h.parallel_for(
                sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                K_t{tbl, xq, xs, route.expert_ids, d_n_entries, entries, y_f32, y_bf16, ldy, n_slots,
                    static_cast<uint32_t>(route.top_k), route.a_sorted, route.zero_missing, s_p});
        });
    };
    auto dispatch_fm = [&](auto sg_tag, auto rf_tag) -> sycl::event {
        if (fmt_mode == 7) return submit_ps(sg_tag, std::integral_constant<int, 7>{}, rf_tag);
        if (fmt_mode == 8) return submit_ps(sg_tag, std::integral_constant<int, 8>{}, rf_tag);
        if (fmt_mode == 9) return submit_ps(sg_tag, std::integral_constant<int, 9>{}, rf_tag);
        if (fmt_mode == 10) return submit_ps(sg_tag, std::integral_constant<int, 10>{}, rf_tag);
        return submit_ps(sg_tag, std::integral_constant<int, 11>{}, rf_tag);
    };
    auto dispatch_rf = [&](auto sg_tag) -> sycl::event {
        return all_row_f32 ? dispatch_fm(sg_tag, std::true_type{}) : dispatch_fm(sg_tag, std::false_type{});
    };
    const sycl::event ev = (sg == 16) ? dispatch_rf(std::integral_constant<int, 16>{})
                                      : dispatch_rf(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "iqr_moe_direct_multi_pshare_dedup");
    return true;
}

void launch_moe_direct_multi_impl(const MoeExpertWeights* buckets, int n_b, const int8_t* xq, const float* xs,
                                  const MoeDirectRoute& route, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                  void* stream) {
    auto& q = queue_for(stream);
    const MoeDirectMultiTable tbl = make_direct_multi_table(buckets, n_b);
    const int fmt_mode = direct_multi_fmt_mode(buckets, n_b);
    const bool all_row_f32 = direct_multi_all_row_f32(buckets, n_b);
    const int sg = pick_gemv_sg(q.get_device());
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(tbl.N / 16u);
    const bool use_kw4 = (tbl.nkb >= 4u);
    auto submit_k = [&](auto kw_tag, auto sg_tag, auto fm_tag, auto rf_tag) {
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr int kFm = decltype(fm_tag)::value;
        constexpr bool kRf = decltype(rf_tag)::value;
        using K_t = IqrMoeDirectMultiKernel<kKw, kSg, kFm, kRf>;
        const size_t red_n = (kKw > 1) ? (static_cast<size_t>(kKw) * 16u) : 1u;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
            h.parallel_for(
                sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                K_t{tbl, xq, xs, route.expert_ids, y_f32, y_bf16, ldy, n_slots, static_cast<uint32_t>(route.top_k),
                    route.a_sorted, route.zero_missing, s_red});
        });
    };
    auto dispatch_fm = [&](auto kw_tag, auto sg_tag) {
        if (all_row_f32) {
            if (fmt_mode == 0) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 0>{}, std::true_type{});
            if (fmt_mode == 1) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 1>{}, std::true_type{});
            if (fmt_mode == 4) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 4>{}, std::true_type{});
            if (fmt_mode == 6) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 6>{}, std::true_type{});
            if (fmt_mode == 7) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 7>{}, std::true_type{});
            if (fmt_mode == 8) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 8>{}, std::true_type{});
            if (fmt_mode == 9) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 9>{}, std::true_type{});
            if (fmt_mode == 10) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 10>{}, std::true_type{});
            if (fmt_mode == 11) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 11>{}, std::true_type{});
        }
        if (fmt_mode == 0) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 0>{}, std::false_type{});
        if (fmt_mode == 1) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 1>{}, std::false_type{});
        if (fmt_mode == 2) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 2>{}, std::false_type{});
        if (fmt_mode == 4) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 4>{}, std::false_type{});
        if (fmt_mode == 5) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 5>{}, std::false_type{});
        if (fmt_mode == 6) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 6>{}, std::false_type{});
        if (fmt_mode == 7) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 7>{}, std::false_type{});
        if (fmt_mode == 8) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 8>{}, std::false_type{});
        if (fmt_mode == 9) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 9>{}, std::false_type{});
        if (fmt_mode == 10) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 10>{}, std::false_type{});
        if (fmt_mode == 11) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 11>{}, std::false_type{});
        return submit_k(kw_tag, sg_tag, std::integral_constant<int, 3>{}, std::false_type{});
    };
    const bool is_hip = (q.get_device().get_backend() == sycl::backend::ext_oneapi_hip);
    const int kw_env = iqr_moe_direct_kw();
    static const int w2_kw_env = [] {
        const char* v = strata::env_get("MOE_W2_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    auto dispatch_kw = [&](auto sg_tag) {
        if (tbl.nkb <= 4u && w2_kw_env == 1) return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        if (kw_env == 1) return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        if (kw_env == 2 && tbl.nkb >= 2u) return dispatch_fm(std::integral_constant<int, 2>{}, sg_tag);
        if (kw_env == 4 && use_kw4) return dispatch_fm(std::integral_constant<int, 4>{}, sg_tag);
        if constexpr (decltype(sg_tag)::value == 16) {
            if (tbl.nkb <= 4u && groups >= 512u && w2_kw_env != 2) {
                return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
            }
            if (use_kw4 && tbl.nkb >= 8u) {
                return dispatch_fm(std::integral_constant<int, 4>{}, sg_tag);
            }
            if (groups >= 512u && tbl.nkb >= 4u) {
                return dispatch_fm(std::integral_constant<int, 2>{}, sg_tag);
            }
            return use_kw4 ? dispatch_fm(std::integral_constant<int, 4>{}, sg_tag)
                           : dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        } else {
            if (!is_hip && ((tbl.nkb <= 4u && groups >= 512u) || groups >= 1024u)) {
                return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
            }
            if (groups >= 512u && tbl.nkb >= 4u) {
                return dispatch_fm(std::integral_constant<int, 2>{}, sg_tag);
            }
            return use_kw4 ? dispatch_fm(std::integral_constant<int, 4>{}, sg_tag)
                           : dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        }
    };
    const sycl::event ev = (sg == 16) ? dispatch_kw(std::integral_constant<int, 16>{})
                                      : dispatch_kw(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "iqr_moe_direct_multi");
}

void launch_moe_esimd_dedup8_impl(const MoeExpertWeights* buckets, int n_b, const int8_t* xq, const float* xs,
                                  const MoeDirectRoute& route, const uint32_t* d_n_entries,
                                  const MoeDedupEntry* entries, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                  void* stream) {
    auto& q = queue_for(stream);
    const MoeDirectMultiTable tbl = make_direct_multi_table(buckets, n_b);
    const int fmt_mode = direct_multi_fmt_mode(buckets, n_b);
    const bool all_row_f32 = direct_multi_all_row_f32(buckets, n_b);
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(tbl.N / 16u);
    static const int esimd_kw_env = [] {
        const char* v = strata::env_get("MOE_ESIMD_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    static const int esimd_w2_kw_env = [] {
        const char* v = strata::env_get("MOE_ESIMD_W2_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    int mode = (tbl.nkb <= 4u) ? (esimd_w2_kw_env > 0 ? esimd_w2_kw_env : 1)
                               : (esimd_kw_env > 0 ? esimd_kw_env : 4);
    if (mode != 1 && mode != 4) mode = (tbl.nkb <= 4u) ? 1 : 4;
    if (mode == 4 && tbl.nkb < 4u) mode = 1;

    auto submit_e = [&](auto kw_tag, auto fm_tag, auto rf_tag) -> sycl::event {
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kFm = decltype(fm_tag)::value;
        constexpr bool kRf = decltype(rf_tag)::value;
        using K_t = IqrMoeEsimdDedup8Kernel<kKw, kFm, kRf>;
        return q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(K_t::kThreads),
                                             static_cast<size_t>(K_t::kThreads)),
                           K_t{tbl, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy,
                               static_cast<uint32_t>(route.top_k), route.a_sorted, route.zero_missing});
        });
    };
    auto dispatch_fm = [&](auto kw_tag, auto rf_tag) -> sycl::event {
        if (fmt_mode == 7) return submit_e(kw_tag, std::integral_constant<int, 7>{}, rf_tag);
        if (fmt_mode == 8) return submit_e(kw_tag, std::integral_constant<int, 8>{}, rf_tag);
        if (fmt_mode == 9) return submit_e(kw_tag, std::integral_constant<int, 9>{}, rf_tag);
        if (fmt_mode == 10) return submit_e(kw_tag, std::integral_constant<int, 10>{}, rf_tag);
        return submit_e(kw_tag, std::integral_constant<int, 11>{}, rf_tag);
    };
    auto dispatch_rf = [&](auto kw_tag) -> sycl::event {
        return all_row_f32 ? dispatch_fm(kw_tag, std::true_type{}) : dispatch_fm(kw_tag, std::false_type{});
    };
    const sycl::event ev = (mode == 1) ? dispatch_rf(std::integral_constant<int, 1>{})
                                       : dispatch_rf(std::integral_constant<int, 4>{});
    finish_launch(stream, ev, "iqr_moe_esimd_dedup8");
}

template<int K_CAP>
void launch_moe_direct_multi_dedup_impl(const MoeExpertWeights* buckets, int n_b, const int8_t* xq, const float* xs,
                                        const MoeDirectRoute& route, const uint32_t* d_n_entries,
                                        const MoeDedupEntry* entries, float* y_f32, uint16_t* y_bf16, int64_t ldy,
                                        void* stream) {
    auto& q = queue_for(stream);
    const MoeDirectMultiTable tbl = make_direct_multi_table(buckets, n_b);
    const int fmt_mode = direct_multi_fmt_mode(buckets, n_b);
    const bool all_row_f32 = direct_multi_all_row_f32(buckets, n_b);
    const bool fast_scale_ok = direct_multi_fast_scale_ok(buckets, n_b);
    const int sg = pick_gemv_sg(q.get_device());
    if constexpr (K_CAP == 2) {
        if (try_launch_moe_direct_multi_pshare_dedup(q, tbl, fmt_mode, all_row_f32, fast_scale_ok, sg, xq, xs, route,
                                                     d_n_entries, entries, y_f32, y_bf16, ldy, stream)) {
            return;
        }
    }
    const uint32_t n_slots = static_cast<uint32_t>(route.T) * static_cast<uint32_t>(route.top_k);
    const size_t groups = static_cast<size_t>(n_slots) * static_cast<size_t>(tbl.N / 16u);
    const bool use_kw4 = (tbl.nkb >= 4u);
    auto submit_k = [&](auto kw_tag, auto sg_tag, auto fm_tag, auto rf_tag) {
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr int kFm = decltype(fm_tag)::value;
        constexpr bool kRf = decltype(rf_tag)::value;
        using K_t = IqrMoeDirectMultiDedupKernel<kKw, kSg, kFm, kRf, K_CAP>;
        const size_t red_n = (kKw > 1) ? (static_cast<size_t>(K_CAP * kKw) * 16u) : 1u;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(red_n), h);
            h.parallel_for(
                sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                K_t{tbl, xq, xs, d_n_entries, entries, y_f32, y_bf16, ldy, static_cast<uint32_t>(route.top_k),
                    route.a_sorted, route.zero_missing, s_red});
        });
    };
    auto dispatch_fm = [&](auto kw_tag, auto sg_tag) {
        if (all_row_f32) {
            if (fmt_mode == 0) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 0>{}, std::true_type{});
            if (fmt_mode == 1) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 1>{}, std::true_type{});
            if (fmt_mode == 4) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 4>{}, std::true_type{});
            if (fmt_mode == 6) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 6>{}, std::true_type{});
            if (fmt_mode == 7) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 7>{}, std::true_type{});
            if (fmt_mode == 8) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 8>{}, std::true_type{});
            if (fmt_mode == 9) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 9>{}, std::true_type{});
            if (fmt_mode == 10) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 10>{}, std::true_type{});
            if (fmt_mode == 11) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 11>{}, std::true_type{});
        }
        if (fmt_mode == 0) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 0>{}, std::false_type{});
        if (fmt_mode == 1) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 1>{}, std::false_type{});
        if (fmt_mode == 2) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 2>{}, std::false_type{});
        if (fmt_mode == 4) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 4>{}, std::false_type{});
        if (fmt_mode == 5) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 5>{}, std::false_type{});
        if (fmt_mode == 6) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 6>{}, std::false_type{});
        if (fmt_mode == 7) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 7>{}, std::false_type{});
        if (fmt_mode == 8) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 8>{}, std::false_type{});
        if (fmt_mode == 9) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 9>{}, std::false_type{});
        if (fmt_mode == 10) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 10>{}, std::false_type{});
        if (fmt_mode == 11) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 11>{}, std::false_type{});
        return submit_k(kw_tag, sg_tag, std::integral_constant<int, 3>{}, std::false_type{});
    };
    const bool is_hip = (q.get_device().get_backend() == sycl::backend::ext_oneapi_hip);
    const int kw_env = iqr_moe_direct_kw();
    static const int w2_kw_env = [] {
        const char* v = strata::env_get("MOE_W2_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    auto dispatch_kw = [&](auto sg_tag) {
        if (tbl.nkb <= 4u && w2_kw_env == 1) return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        if (kw_env == 1) return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        if (kw_env == 2 && tbl.nkb >= 2u) return dispatch_fm(std::integral_constant<int, 2>{}, sg_tag);
        if (kw_env == 4 && use_kw4) return dispatch_fm(std::integral_constant<int, 4>{}, sg_tag);
        if constexpr (decltype(sg_tag)::value == 16) {
            if constexpr (K_CAP <= 2) {
                if (tbl.nkb <= 4u && groups >= 512u && w2_kw_env != 2) {
                    return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
                }
            }
            if (groups >= 512u && tbl.nkb >= 4u) {
                return dispatch_fm(std::integral_constant<int, 2>{}, sg_tag);
            }
            return use_kw4 ? dispatch_fm(std::integral_constant<int, 4>{}, sg_tag)
                           : dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        } else {
            if (!is_hip && ((tbl.nkb <= 4u && groups >= 512u) || groups >= 1024u)) {
                return dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
            }
            if (groups >= 512u && tbl.nkb >= 4u) {
                return dispatch_fm(std::integral_constant<int, 2>{}, sg_tag);
            }
            return use_kw4 ? dispatch_fm(std::integral_constant<int, 4>{}, sg_tag)
                           : dispatch_fm(std::integral_constant<int, 1>{}, sg_tag);
        }
    };
    const sycl::event ev = (sg == 16) ? dispatch_kw(std::integral_constant<int, 16>{})
                                      : dispatch_kw(std::integral_constant<int, 32>{});
    finish_launch(stream, ev, "iqr_moe_direct_multi_dedup");
}

template<bool BF16_OUT>
void launch_moe_direct_multi_fused_combine_impl(const MoeExpertWeights* buckets, int n_b, const int8_t* xq,
                                                const float* xs, const int32_t* expert_ids, const float* router_w,
                                                int T, int top_k, const void* shared, const float* shared_gate,
                                                void* out, int64_t ld_out, bool add_out, void* stream) {
    auto& q = queue_for(stream);
    const MoeDirectMultiTable tbl = make_direct_multi_table(buckets, n_b);
    const int fmt_mode = direct_multi_fmt_mode(buckets, n_b);
    const bool all_row_f32 = direct_multi_all_row_f32(buckets, n_b);
    const int sg = pick_gemv_sg(q.get_device());
    const float* shared_f32 = BF16_OUT ? nullptr : static_cast<const float*>(shared);
    const uint16_t* shared_bf16 = BF16_OUT ? static_cast<const uint16_t*>(shared) : nullptr;
    float* out_f32 = BF16_OUT ? nullptr : static_cast<float*>(out);
    uint16_t* out_bf16 = BF16_OUT ? static_cast<uint16_t*>(out) : nullptr;
    const size_t groups = static_cast<size_t>(T) * static_cast<size_t>(tbl.N / 16u);
    const bool use_kw4 = (tbl.nkb >= 4u);
    const bool split_expert = (top_k >= 4 && top_k <= 8 && tbl.nkb <= 8u);
    auto submit_k = [&](auto kw_tag, auto sg_tag, auto fm_tag, auto se_tag, auto rf_tag) {
        constexpr int kKw = decltype(kw_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr int kFm = decltype(fm_tag)::value;
        constexpr bool kSe = decltype(se_tag)::value;
        constexpr bool kRf = decltype(rf_tag)::value;
        using K_t = IqrMoeDirectMultiFusedCombineKernel<kKw, kSg, kFm, kSe, kRf>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_red(sycl::range<1>(static_cast<size_t>(kKw) * 16u), h);
            h.parallel_for(
                sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                K_t{tbl, xq, xs, expert_ids, router_w, shared_f32, shared_bf16, shared_gate, out_f32, out_bf16, ld_out,
                    static_cast<uint32_t>(T), static_cast<uint32_t>(top_k), add_out, s_red});
        });
    };
    auto dispatch_fm = [&](auto kw_tag, auto sg_tag, auto se_tag) {
        constexpr bool kSe = decltype(se_tag)::value;
        if constexpr (kSe) {
            if (all_row_f32) {
                if (fmt_mode == 0) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 0>{}, se_tag, std::true_type{});
                if (fmt_mode == 1) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 1>{}, se_tag, std::true_type{});
                if (fmt_mode == 4) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 4>{}, se_tag, std::true_type{});
                if (fmt_mode == 6) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 6>{}, se_tag, std::true_type{});
                if (fmt_mode == 7) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 7>{}, se_tag, std::true_type{});
                if (fmt_mode == 8) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 8>{}, se_tag, std::true_type{});
                if (fmt_mode == 9) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 9>{}, se_tag, std::true_type{});
                if (fmt_mode == 10) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 10>{}, se_tag, std::true_type{});
                if (fmt_mode == 11) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 11>{}, se_tag, std::true_type{});
            }
        }
        if (fmt_mode == 0) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 0>{}, se_tag, std::false_type{});
        if (fmt_mode == 1) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 1>{}, se_tag, std::false_type{});
        if (fmt_mode == 2) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 2>{}, se_tag, std::false_type{});
        if (fmt_mode == 4) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 4>{}, se_tag, std::false_type{});
        if (fmt_mode == 5) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 5>{}, se_tag, std::false_type{});
        if (fmt_mode == 6) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 6>{}, se_tag, std::false_type{});
        if (fmt_mode == 7) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 7>{}, se_tag, std::false_type{});
        if (fmt_mode == 8) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 8>{}, se_tag, std::false_type{});
        if (fmt_mode == 9) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 9>{}, se_tag, std::false_type{});
        if (fmt_mode == 10) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 10>{}, se_tag, std::false_type{});
        if (fmt_mode == 11) return submit_k(kw_tag, sg_tag, std::integral_constant<int, 11>{}, se_tag, std::false_type{});
        return submit_k(kw_tag, sg_tag, std::integral_constant<int, 3>{}, se_tag, std::false_type{});
    };
    static const int w2_kw_env = [] {
        const char* v = strata::env_get("MOE_W2_KW");
        return v ? static_cast<int>(std::strtol(v, nullptr, 10)) : 0;
    }();
    sycl::event ev;
    if (split_expert) {
        const bool can_kw16 =
            (sg == 16 && top_k == 8 && tbl.nkb >= 4u &&
             q.get_device().get_info<sycl::info::device::max_work_group_size>() >= 16u * static_cast<size_t>(sg));
        const bool use_kw16 = can_kw16 && (w2_kw_env == 16 || (w2_kw_env != 8 && groups <= 256u));
        if (sg == 16) {
            ev = use_kw16
                     ? dispatch_fm(std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{}, std::true_type{})
                     : (top_k > 4)
                           ? dispatch_fm(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::true_type{})
                           : dispatch_fm(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{}, std::true_type{});
        } else {
            ev = use_kw16
                     ? dispatch_fm(std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{}, std::true_type{})
                     : (top_k > 4)
                           ? dispatch_fm(std::integral_constant<int, 8>{}, std::integral_constant<int, 32>{}, std::true_type{})
                           : dispatch_fm(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{}, std::true_type{});
        }
    } else if (sg == 16) {
        ev = use_kw4
                 ? dispatch_fm(std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{}, std::false_type{})
                 : dispatch_fm(std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{}, std::false_type{});
    } else {
        ev = use_kw4
                 ? dispatch_fm(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{}, std::false_type{})
                 : dispatch_fm(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{}, std::false_type{});
    }
    finish_launch(stream, ev, "iqr_moe_direct_multi_fused_combine");
}

template<class KT>
sycl::event launch_moe_gu_act_esimd_k(sycl::queue& q, const MoeGuActMmaArgs& a, uint32_t max_runs) {
    const size_t n_tn = static_cast<size_t>(a.inter / static_cast<uint32_t>(KT::BN_OUT));
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kThreads), static_cast<size_t>(KT::kThreads)),
                       KT{a});
    });
}

template<template<int> class KT>
sycl::event dispatch_moe_gu_act_esimd_b(sycl::queue& q, const MoeGuActMmaArgs& a, int b, uint32_t max_runs) {
    switch (b) {
        case 2: return launch_moe_gu_act_esimd_k<KT<2>>(q, a, max_runs);
        case 3: return launch_moe_gu_act_esimd_k<KT<3>>(q, a, max_runs);
        case 4: return launch_moe_gu_act_esimd_k<KT<4>>(q, a, max_runs);
        case 5: return launch_moe_gu_act_esimd_k<KT<5>>(q, a, max_runs);
        case 6: return launch_moe_gu_act_esimd_k<KT<6>>(q, a, max_runs);
        default: return launch_moe_gu_act_esimd_k<KT<7>>(q, a, max_runs);
    }
}

bool can_fuse_moe_gu_act_esimd(sycl::queue& q, const MoeExpertWeights* gu_buckets, int n_gu, int n_slots, int inter,
                               const MoeActParams& act, ActScaleMode h_sm, const int8_t* h_q) {
    if (n_gu <= 0 || !iqr_moe_gu_fuse_enabled() || !iqr_moe_large_m_enabled() || !iqr_moe_esimd_enabled()) return false;
    if (!act.has_gate || act.kind != MoeActKind::SwiGLU || h_sm != ActScaleMode::Group128) return false;
    if (inter < kBlockK || (inter & (kBlockK - 1)) != 0 || ((reinterpret_cast<uintptr_t>(h_q) & 31u) != 0u)) {
        return false;
    }
    const sycl::device dev = q.get_device();
    // Xe1 (backend == 2, 64 KiB SLM): unfused 28 KiB IqrMoeXmx8EsimdKernel<B,64,128> runs 2 WGs/Xe-core and
    // measured 1.6x faster than the 48 KiB fused GuAct kernel (19.5 ms vs 31.4 ms at T=2048 on A380).
    if (!moe_esimd_usable(dev) || detect_moe_mma_backend(q) != 1) return false;
    const uint32_t mean_rows = static_cast<uint32_t>(n_slots) / static_cast<uint32_t>(std::max(1, gu_buckets[0].n_expert));
    if (mean_rows < 48u) return false;
    size_t need_local = 0u;
    for (int b = 0; b < n_gu; ++b) {
        const auto& w = gu_buckets[b];
        if (w.mat.rows != 2 * inter) return false;
        const bool ok_mad = (w.mat.form.kind == Kind::TrellisMad && w.mat.form.bits >= 2 && w.mat.form.bits <= 7 &&
                             !w.mat.form.is_mix_v2());
        const bool ok_i8 = (w.mat.form.kind == Kind::SignedI8);
        if (!ok_mad && !ok_i8) return false;
        need_local = std::max<size_t>(
            need_local,
            ok_i8 ? static_cast<size_t>(MoeXmx128GuActEsimd<8>::kLocal)
                  : static_cast<size_t>(MoeXmx128GuActEsimd<2>::kLocal));
    }
    if (dev.get_info<sycl::info::device::local_mem_size>() < need_local ||
        dev.get_info<sycl::info::device::max_work_group_size>() < static_cast<size_t>(MoeXmx128GuActEsimd<8>::kThreads)) {
        return false;
    }
    return true;
}

bool can_fuse_moe_gu_act_esimd_2stage(sycl::queue& q, const MoeExpertWeights* gu_buckets, int n_gu, int n_slots,
                                      int inter, const MoeActParams& act, ActScaleMode h_sm, const int8_t* h_q,
                                      size_t& max_w8_bytes_out) {
    max_w8_bytes_out = 0u;
    if (n_gu <= 0 || !iqr_moe_gu_fuse_enabled() || !iqr_moe_large_m_enabled() || !iqr_moe_esimd_enabled()) return false;
    if (strata::env_auto("MOE_2STAGE_I8") == 0) return false;
    if (!act.has_gate || act.kind != MoeActKind::SwiGLU || h_sm != ActScaleMode::Group128) return false;
    if (inter < kBlockK || (inter & (kBlockK - 1)) != 0 || ((reinterpret_cast<uintptr_t>(h_q) & 31u) != 0u)) {
        return false;
    }
    if (q.ext_oneapi_get_state() == syclex::queue_state::recording) return false;
    const sycl::device dev = q.get_device();
    if (!moe_esimd_usable(dev) || detect_moe_mma_backend(q) != 1) return false;
    const uint32_t mean_rows =
        static_cast<uint32_t>(n_slots) / static_cast<uint32_t>(std::max(1, gu_buckets[0].n_expert));
    if (mean_rows < 48u) return false;
    if (dev.get_info<sycl::info::device::local_mem_size>() < static_cast<size_t>(MoeXmx128GuActEsimd<8>::kLocal) ||
        dev.get_info<sycl::info::device::max_work_group_size>() < static_cast<size_t>(MoeXmx128GuActEsimd<8>::kThreads)) {
        return false;
    }
    for (int b = 0; b < n_gu; ++b) {
        const auto& w = gu_buckets[b];
        if (w.mat.rows != 2 * inter || (w.mat.rows % 16) != 0 || (w.mat.cols % kBlockK) != 0) return false;
        const bool is_mad = (w.mat.form.kind == Kind::TrellisMad && w.mat.form.bits >= 2 && w.mat.form.bits <= 7);
        const bool is_madg = (w.mat.form.kind == Kind::TrellisMadG &&
                              madg_recipe_valid(w.mat.form.g, w.mat.form.bits, w.mat.form.state_bits, w.mat.form.run_rows));
        const bool is_i8 = (w.mat.form.kind == Kind::SignedI8);
        if (!is_mad && !is_madg && !is_i8) return false;
        if (!is_i8) {
            const bool mode12_ok = (w.blob_base != nullptr && w.fallback_blobs == nullptr);
            const bool mode3_ok = (w.blob_base == nullptr && w.codes_ptrs != nullptr && w.scale_ptrs != nullptr);
            if (!mode12_ok && !mode3_ok) return false;
            const uint32_t n_slots_w8 =
                (mode12_ok && w.res_slot != nullptr)
                    ? static_cast<uint32_t>((w.n_active > 0 && w.n_active <= w.n_expert) ? w.n_active : w.n_expert)
                    : static_cast<uint32_t>(w.n_expert);
            const size_t w8_stride = align256(static_cast<size_t>(w.mat.rows) * static_cast<size_t>(w.mat.cols));
            max_w8_bytes_out = std::max(max_w8_bytes_out, static_cast<size_t>(n_slots_w8) * w8_stride);
        }
    }
    return max_w8_bytes_out > 0u;
}

void launch_moe_gu_act_esimd_bucket(sycl::queue& q, const MoeExpertWeights& w, const int8_t* xq, const float* xs,
                                    const MoeSortedRoute& route, int inter, bool act_rotated, int8_t* h_q, float* h_s,
                                    void* scratch, const float* xform_smooth_inv = nullptr,
                                    const uint8_t* xform_sign = nullptr, float act_scale = 1.0f,
                                    bool zero_empty_scale = false, int8_t* w8_scratch = nullptr,
                                    uint16_t* act_out_bf16 = nullptr) {
    const MoeWeightsDev wd = make_weights_dev(w);
    MoeWeightsDev wd_run = wd;
    bool eff_i8 = (w.mat.form.kind == Kind::SignedI8);
    if (!eff_i8 && w8_scratch != nullptr) {
        const bool is_madg = (w.mat.form.kind == Kind::TrellisMadG);
        const int orig_b = is_madg ? madg_b_code(w.mat.form.g, w.mat.form.bits) : w.mat.form.bits;
        const size_t w8_stride = align256(static_cast<size_t>(wd.N) * static_cast<size_t>(wd.K));
        (void) dispatch_moe_dequant_i8(q, wd, route.expert_off, orig_b, w8_scratch, w8_stride);
        wd_run.w8_base = w8_scratch;
        wd_run.w8_stride = w8_stride;
        eff_i8 = true;
    }
    const uint32_t n_slots = static_cast<uint32_t>(route.n_slots);
    const uint32_t tok_div = static_cast<uint32_t>(route.tok_div > 0 ? route.tok_div : std::max(1, route.top_k));
    const uint32_t bm = 128u;
    const uint32_t bucket_exp = (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active)
                                                                            : static_cast<uint32_t>(w.n_expert);
    const uint32_t active = std::min(n_slots, bucket_exp);
    const uint32_t cap_small = active + 4u;
    const uint32_t cap_mma = active + n_slots / bm + 4u;
    auto* scr = static_cast<uint8_t*>(scratch);
    auto* counts = reinterpret_cast<uint32_t*>(scr);
    auto* small_map = reinterpret_cast<RunEntry*>(scr + align256(16u));
    auto* mma_map = reinterpret_cast<RunEntry*>(scr + align256(16u) + align256(static_cast<size_t>(cap_small) * 16u));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_carry(sycl::range<1>(2u), h);
        h.parallel_for(sycl::nd_range<1>(MoeRunMapKernel::kWg, MoeRunMapKernel::kWg),
                       MoeRunMapKernel{wd_run, route.expert_off, counts, small_map, mma_map, n_slots, 0u, 0u, bm,
                                       cap_small, cap_mma, route.zero_missing, s_carry});
    });

    MoeGuActMmaArgs args{};
    args.w = wd_run;
    args.xq = xq;
    args.xs = xs;
    args.sorted_slots = route.sorted_slots;
    args.counts = counts;
    args.mma_map = mma_map;
    args.h_q = h_q;
    args.h_s = h_s;
    args.inter = static_cast<uint32_t>(inter);
    args.tok_div = tok_div;
    args.a_sorted = route.a_sorted;
    args.act_rotated = act_rotated;
    args.xform_smooth_inv = xform_smooth_inv;
    args.xform_sign = xform_sign;
    args.act_scale = act_scale;
    args.zero_empty_scale = zero_empty_scale;
    args.act_out_bf16 = act_out_bf16;

    if (eff_i8) {
        launch_moe_gu_act_esimd_k<MoeXmx128GuActEsimd<8>>(q, args, cap_mma);
    } else {
        const bool is_fast = (w.mat.form.state_bits == 16) && (w.mat.form.scale == ScaleKind::RowF32) && !w.mat.has_scale2;
        if (is_fast) dispatch_moe_gu_act_esimd_b<MoeXmx128GuActEsimdFast>(q, args, w.mat.form.bits, cap_mma);
        else dispatch_moe_gu_act_esimd_b<MoeXmx128GuActEsimd>(q, args, w.mat.form.bits, cap_mma);
    }
}

// Unify multiple RowF32 MoE buckets (e.g. mixed B=2/B=3/MadG in MIX1) into a single contiguous SignedI8
// MoeExpertWeights backed by AuxW8Fp8Scratch so prefill launches ONE RunMap + ONE wide-tile GEMM instead of
// N_buckets separate launches with tail wave imbalance and redundant empty WGs.
bool try_unify_moe_buckets_i8(sycl::queue& q, void* stream, const MoeExpertWeights* buckets, int n_b,
                              const int32_t* expert_off, int n_slots, bool is_gu, MoeExpertWeights& unified_out) {
    if (n_b < 2 || !buckets || !expert_off) return false;
    static const int moe_2stage_mode = strata::env_auto("MOE_2STAGE_I8");
    if (moe_2stage_mode == 0) return false;
    if (q.ext_oneapi_get_state() == syclex::queue_state::recording) return false;
    const int n_expert = buckets[0].n_expert;
    const int N = buckets[0].mat.rows;
    const int K = buckets[0].mat.cols;
    if (n_expert <= 0 || N <= 0 || K <= 0 || (N % 16) != 0 || (K % kBlockK) != 0) return false;
    (void) is_gu;
    const uint32_t mean_rows = static_cast<uint32_t>(n_slots) / static_cast<uint32_t>(n_expert);
    const uint32_t min_rows = (moe_2stage_mode == 1) ? 32u : 64u;
    if (mean_rows < min_rows) return false;

    int sum_active = 0;
    bool all_row_f32 = true;
    for (int b = 0; b < n_b; ++b) {
        const auto& w = buckets[b];
        if (w.n_expert != n_expert || w.mat.rows != N || w.mat.cols != K || w.fallback_blobs != nullptr) return false;
        const auto sc = w.mat.form.scale;
        if ((sc != ScaleKind::RowF32 && sc != ScaleKind::Bf16Group128) || w.mat.has_scale2) return false;
        if (sc != ScaleKind::RowF32) all_row_f32 = false;
        const bool is_mad = (w.mat.form.kind == Kind::TrellisMad && w.mat.form.bits >= 2 && w.mat.form.bits <= 7);
        const bool is_madg = (w.mat.form.kind == Kind::TrellisMadG &&
                              madg_recipe_valid(w.mat.form.g, w.mat.form.bits, w.mat.form.state_bits, w.mat.form.run_rows));
        const bool is_i8 = (w.mat.form.kind == Kind::SignedI8);
        if (!is_mad && !is_madg && !is_i8) return false;
        const bool mode12_ok = (w.blob_base != nullptr && w.fallback_blobs == nullptr);
        const bool mode3_ok = (w.blob_base == nullptr && w.codes_ptrs != nullptr && w.scale_ptrs != nullptr);
        if (!mode12_ok && !mode3_ok) return false;
        if (w.n_active <= 0) return false;
        sum_active += w.n_active;
    }
    if (sum_active != n_expert) return false;

    const uint32_t nkb = static_cast<uint32_t>(K / kBlockK);
    const uint32_t scale_mode = all_row_f32 ? 1u : 2u;
    const size_t w8_bytes = align256(static_cast<size_t>(N) * static_cast<size_t>(K));
    const size_t sc_bytes = all_row_f32 ? align256(static_cast<size_t>(N) * sizeof(float))
                                        : align256(static_cast<size_t>(N) * static_cast<size_t>(nkb) * sizeof(uint16_t));
    const size_t slot_stride = w8_bytes + sc_bytes;
    const size_t total_bytes = static_cast<size_t>(n_expert) * slot_stride;
    int8_t* w8_buf = acquire_moe_i8_scratch(q, stream, total_bytes);
    if (w8_buf == nullptr) return false;

    for (int b = 0; b < n_b; ++b) {
        const auto& w = buckets[b];
        const MoeWeightsDev wd = make_weights_dev(w);
        const int orig_b = (w.mat.form.kind == Kind::SignedI8)
                               ? 8
                               : ((w.mat.form.kind == Kind::TrellisMadG)
                                      ? madg_b_code(w.mat.form.g, w.mat.form.bits)
                                      : w.mat.form.bits);
        (void) dispatch_moe_dequant_i8(q, wd, expert_off, orig_b, w8_buf, slot_stride, w8_bytes, scale_mode);
    }

    unified_out = buckets[0];
    unified_out.mat.form.kind = Kind::SignedI8;
    unified_out.mat.form.bits = 8;
    unified_out.mat.form.scale = all_row_f32 ? ScaleKind::RowF32 : ScaleKind::Bf16Group128;
    unified_out.mat.codes_off = 0u;
    unified_out.mat.scale_off = w8_bytes;
    unified_out.mat.has_scale2 = false;
    unified_out.mat.has_aux = false;
    unified_out.n_active = n_expert;
    unified_out.blob_base = reinterpret_cast<const uint8_t*>(w8_buf);
    unified_out.blob_stride = slot_stride;
    unified_out.mat_off = 0u;
    unified_out.res_slot = nullptr;
    unified_out.slot_offsets = nullptr;
    unified_out.fallback_blobs = nullptr;
    unified_out.codes_ptrs = nullptr;
    unified_out.scale_ptrs = nullptr;
    unified_out.scale2_ptrs = nullptr;
    unified_out.aux_ptrs = nullptr;
    return true;
}

template<class KT>
sycl::event launch_moe_gu_act_wmma_k(sycl::queue& q, const MoeGuActMmaArgs& a, uint32_t max_runs) {
    const size_t n_tn = static_cast<size_t>(a.inter / static_cast<uint32_t>(KT::BN_OUT));
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(static_cast<size_t>(KT::kLocal)), h);
        h.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(KT::kLanes), static_cast<size_t>(KT::kLanes)),
                       KT{a, lm});
    });
}

template<template<int> class KT>
sycl::event dispatch_moe_gu_act_wmma_b(sycl::queue& q, const MoeGuActMmaArgs& a, int b, uint32_t max_runs) {
    switch (b) {
        case 2: return launch_moe_gu_act_wmma_k<KT<2>>(q, a, max_runs);
        case 3: return launch_moe_gu_act_wmma_k<KT<3>>(q, a, max_runs);
        case 4: return launch_moe_gu_act_wmma_k<KT<4>>(q, a, max_runs);
        case 5: return launch_moe_gu_act_wmma_k<KT<5>>(q, a, max_runs);
        case 6: return launch_moe_gu_act_wmma_k<KT<6>>(q, a, max_runs);
        case 7: return launch_moe_gu_act_wmma_k<KT<7>>(q, a, max_runs);
        case 10: return launch_moe_gu_act_wmma_k<KT<10>>(q, a, max_runs);
        case 11: return launch_moe_gu_act_wmma_k<KT<11>>(q, a, max_runs);
        case 12: return launch_moe_gu_act_wmma_k<KT<12>>(q, a, max_runs);
        case 13: return launch_moe_gu_act_wmma_k<KT<13>>(q, a, max_runs);
        default: return launch_moe_gu_act_wmma_k<KT<8>>(q, a, max_runs);
    }
}

bool can_fuse_moe_gu_act_wmma(sycl::queue& q, const MoeExpertWeights* gu_buckets, int n_gu, int n_slots, int inter,
                              const MoeActParams& act, ActScaleMode h_sm, const int8_t* h_q) {
    if (strata::env_auto("MOE_GU_FUSE") != 1 || !iqr_moe_large_m_enabled()) return false;
    if (!act.has_gate || act.kind != MoeActKind::SwiGLU || h_sm != ActScaleMode::Group128) return false;
    if (inter < kBlockK || (inter & (kBlockK - 1)) != 0 || ((reinterpret_cast<uintptr_t>(h_q) & 3u) != 0u)) {
        return false;
    }
    const sycl::device dev = q.get_device();
    if (detect_moe_mma_backend(q) != 3 || !moe_mma_fits<MoeWm128GuAct<4>>(dev)) return false;
    const uint32_t mean_rows = static_cast<uint32_t>(n_slots) / static_cast<uint32_t>(std::max(1, gu_buckets[0].n_expert));
    if (mean_rows < 24u) return false;
    for (int b = 0; b < n_gu; ++b) {
        const auto& w = gu_buckets[b];
        if (w.mat.rows != 2 * inter) return false;
        const bool ok_mad = (w.mat.form.kind == Kind::TrellisMad && w.mat.form.bits >= 2 && w.mat.form.bits <= 7);
        const bool ok_madg = (w.mat.form.kind == Kind::TrellisMadG &&
                              madg_recipe_valid(w.mat.form.g, w.mat.form.bits, w.mat.form.state_bits, w.mat.form.run_rows));
        const bool ok_i8 = (w.mat.form.kind == Kind::SignedI8);
        if (!ok_mad && !ok_madg && !ok_i8) return false;
    }
    return true;
}

int maybe_prepare_moe_2stage_i8(sycl::queue& q, void* stream, const MoeExpertWeights& w, const int32_t* expert_off,
                                uint32_t mean_rows, int backend, bool is_mad, bool is_madg, bool is_i8,
                                MoeWeightsDev& wd_run) {
    const int orig_b_code = is_i8 ? 8 : (is_madg ? madg_b_code(w.mat.form.g, w.mat.form.bits) : w.mat.form.bits);
    // 2-stage batched MoE dequant -> pure INT8 (B=8) wide-tile GEMM gated by arithmetic intensity across all GPU
    // backends: dequantizing all active experts to w8 pays off once chunk batching amortizes the w8 DRAM round-trip
    // over >= 384 rows/expert (e.g. chunk=16384 on B70/R9700/24-32GB NVIDIA; XESTRATA_MOE_2STAGE_I8=1 lowers to >= 48,
    // =0 disables).
    static const int moe_2stage_mode = strata::env_auto("MOE_2STAGE_I8");
    const uint32_t min_2stage_rows = (moe_2stage_mode == 1) ? 48u : 64u;
    const bool moe_2stage_on = (moe_2stage_mode != 0);
    const bool mode12_ok = (w.blob_base != nullptr && w.fallback_blobs == nullptr);
    const bool mode3_ok = (w.blob_base == nullptr && w.codes_ptrs != nullptr && w.scale_ptrs != nullptr);
    if (moe_2stage_on && !is_i8 && (is_mad || is_madg) && backend >= 1 && backend <= 4 &&
        mean_rows >= min_2stage_rows && (mode12_ok || mode3_ok) && (wd_run.N % 16u) == 0u &&
        (wd_run.K % kBlockK) == 0u && q.ext_oneapi_get_state() != syclex::queue_state::recording) {
        const uint32_t n_slots_w8 =
            (mode12_ok && w.res_slot != nullptr)
                ? static_cast<uint32_t>((w.n_active > 0 && w.n_active <= w.n_expert) ? w.n_active : w.n_expert)
                : static_cast<uint32_t>(w.n_expert);
        const size_t w8_stride = align256(static_cast<size_t>(wd_run.N) * static_cast<size_t>(wd_run.K));
        const size_t total_w8 = static_cast<size_t>(n_slots_w8) * w8_stride;
        if (int8_t* w8_buf = acquire_moe_i8_scratch(q, stream, total_w8); w8_buf != nullptr) {
            (void) dispatch_moe_dequant_i8(q, wd_run, expert_off, orig_b_code, w8_buf, w8_stride);
            wd_run.w8_base = w8_buf;
            wd_run.w8_stride = w8_stride;
            return 8;
        }
    }
    return orig_b_code;
}

void launch_moe_gu_act_wmma_bucket(sycl::queue& q, const MoeExpertWeights& w, const int8_t* xq, const float* xs,
                                   const MoeSortedRoute& route, int inter, bool act_rotated, int8_t* h_q, float* h_s,
                                   void* scratch, const float* xform_smooth_inv = nullptr,
                                   const uint8_t* xform_sign = nullptr, float act_scale = 1.0f,
                                   bool zero_empty_scale = false, uint16_t* act_out_bf16 = nullptr) {
    const MoeWeightsDev wd = make_weights_dev(w);
    const uint32_t n_slots = static_cast<uint32_t>(route.n_slots);
    const uint32_t tok_div = static_cast<uint32_t>(route.tok_div > 0 ? route.tok_div : std::max(1, route.top_k));
    const uint32_t mean_rows = static_cast<uint32_t>(n_slots) / static_cast<uint32_t>(std::max(1, w.n_expert));
    static const bool bm128_on = strata::env_auto("MOE_WM_GU_BM128") == 1;
    const bool use_bm128 = bm128_on && (mean_rows >= 48u) && moe_mma_fits<MoeWm128GuAct128<4>>(q.get_device());
    const uint32_t bm = use_bm128 ? 128u : 64u;
    const uint32_t bucket_exp = (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active)
                                                                            : static_cast<uint32_t>(w.n_expert);
    const uint32_t active = std::min(n_slots, bucket_exp);
    const uint32_t cap_small = active + 4u;
    const uint32_t cap_mma = active + n_slots / bm + 4u;
    auto* scr = static_cast<uint8_t*>(scratch);
    auto* counts = reinterpret_cast<uint32_t*>(scr);
    auto* small_map = reinterpret_cast<RunEntry*>(scr + align256(16u));
    auto* mma_map = reinterpret_cast<RunEntry*>(scr + align256(16u) + align256(static_cast<size_t>(cap_small) * 16u));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_carry(sycl::range<1>(2u), h);
        h.parallel_for(sycl::nd_range<1>(MoeRunMapKernel::kWg, MoeRunMapKernel::kWg),
                       MoeRunMapKernel{wd, route.expert_off, counts, small_map, mma_map, n_slots, 0u, 0u, bm, cap_small,
                                       cap_mma, route.zero_missing, s_carry});
    });

    MoeGuActMmaArgs args{};
    args.w = wd;
    args.xq = xq;
    args.xs = xs;
    args.sorted_slots = route.sorted_slots;
    args.counts = counts;
    args.mma_map = mma_map;
    args.h_q = h_q;
    args.h_s = h_s;
    args.inter = static_cast<uint32_t>(inter);
    args.tok_div = tok_div;
    args.a_sorted = route.a_sorted;
    args.act_rotated = act_rotated;
    args.xform_smooth_inv = xform_smooth_inv;
    args.xform_sign = xform_sign;
    args.act_scale = act_scale;
    args.zero_empty_scale = zero_empty_scale;
    args.act_out_bf16 = act_out_bf16;

    const int b_code = (w.mat.form.kind == Kind::SignedI8)
                           ? 8
                           : ((w.mat.form.kind == Kind::TrellisMadG) ? madg_b_code(w.mat.form.g, w.mat.form.bits)
                                                                     : w.mat.form.bits);
    if (use_bm128) dispatch_moe_gu_act_wmma_b<MoeWm128GuAct128>(q, args, b_code, cap_mma);
    else dispatch_moe_gu_act_wmma_b<MoeWm128GuAct>(q, args, b_code, cap_mma);
}

bool can_fuse_moe_gu_act_nv(sycl::queue& q, const MoeExpertWeights* gu_buckets, int n_gu, int n_slots, int inter,
                            const MoeActParams& act, ActScaleMode h_sm, const int8_t* h_q) {
    if (strata::env_auto("MOE_GU_FUSE") != 1 || !iqr_moe_large_m_enabled()) return false;
    if (!act.has_gate || act.kind != MoeActKind::SwiGLU || h_sm != ActScaleMode::Group128) return false;
    if (inter < kBlockK || (inter & (kBlockK - 1)) != 0 || ((reinterpret_cast<uintptr_t>(h_q) & 3u) != 0u)) {
        return false;
    }
    const sycl::device dev = q.get_device();
    if (detect_moe_mma_backend(q) != 4 || !moe_mma_fits<MoeNv128GuAct<4>>(dev)) return false;
    const uint32_t mean_rows =
        static_cast<uint32_t>(n_slots) / static_cast<uint32_t>(std::max(1, gu_buckets[0].n_expert));
    if (mean_rows < 32u) return false;
    for (int b = 0; b < n_gu; ++b) {
        const auto& w = gu_buckets[b];
        if (w.mat.rows != 2 * inter || (w.mat.cols % kBlockK) != 0) return false;
        const bool ok_mad = (w.mat.form.kind == Kind::TrellisMad && w.mat.form.bits >= 2 && w.mat.form.bits <= 7);
        const bool ok_madg = (w.mat.form.kind == Kind::TrellisMadG &&
                              madg_recipe_valid(w.mat.form.g, w.mat.form.bits, w.mat.form.state_bits, w.mat.form.run_rows));
        const bool ok_i8 = (w.mat.form.kind == Kind::SignedI8);
        if (!ok_mad && !ok_madg && !ok_i8) return false;
    }
    return true;
}

void launch_moe_gu_act_nv_bucket(sycl::queue& q, const MoeExpertWeights& w, const int8_t* xq, const float* xs,
                                 const MoeSortedRoute& route, int inter, bool act_rotated, int8_t* h_q, float* h_s,
                                 void* scratch, const float* xform_smooth_inv = nullptr,
                                 const uint8_t* xform_sign = nullptr, float act_scale = 1.0f,
                                 bool zero_empty_scale = false, uint16_t* act_out_bf16 = nullptr) {
    const MoeWeightsDev wd = make_weights_dev(w);
    const uint32_t n_slots = static_cast<uint32_t>(route.n_slots);
    const uint32_t tok_div = static_cast<uint32_t>(route.tok_div > 0 ? route.tok_div : std::max(1, route.top_k));
    constexpr uint32_t bm = 64u;
    const uint32_t bucket_exp = (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active)
                                                                            : static_cast<uint32_t>(w.n_expert);
    const uint32_t active = std::min(n_slots, bucket_exp);
    const uint32_t cap_small = active + 4u;
    const uint32_t cap_mma = active + n_slots / bm + 4u;
    auto* scr = static_cast<uint8_t*>(scratch);
    auto* counts = reinterpret_cast<uint32_t*>(scr);
    auto* small_map = reinterpret_cast<RunEntry*>(scr + align256(16u));
    auto* mma_map = reinterpret_cast<RunEntry*>(scr + align256(16u) + align256(static_cast<size_t>(cap_small) * 16u));

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_carry(sycl::range<1>(2u), h);
        h.parallel_for(sycl::nd_range<1>(MoeRunMapKernel::kWg, MoeRunMapKernel::kWg),
                       MoeRunMapKernel{wd, route.expert_off, counts, small_map, mma_map, n_slots, 0u, 0u, bm, cap_small,
                                       cap_mma, route.zero_missing, s_carry});
    });

    MoeGuActMmaArgs args{};
    args.w = wd;
    args.xq = xq;
    args.xs = xs;
    args.sorted_slots = route.sorted_slots;
    args.counts = counts;
    args.mma_map = mma_map;
    args.h_q = h_q;
    args.h_s = h_s;
    args.inter = static_cast<uint32_t>(inter);
    args.tok_div = tok_div;
    args.a_sorted = route.a_sorted;
    args.act_rotated = act_rotated;
    args.xform_smooth_inv = xform_smooth_inv;
    args.xform_sign = xform_sign;
    args.act_scale = act_scale;
    args.zero_empty_scale = zero_empty_scale;
    args.act_out_bf16 = act_out_bf16;

    const int b_code = (w.mat.form.kind == Kind::SignedI8)
                           ? 8
                           : ((w.mat.form.kind == Kind::TrellisMadG) ? madg_b_code(w.mat.form.g, w.mat.form.bits)
                                                                     : w.mat.form.bits);
    dispatch_moe_gu_act_wmma_b<MoeNv128GuAct>(q, args, b_code, cap_mma);
}

// M_VAL=16 row class: the same kernels with a 16-row M tile (fewer accumulator registers, token rows and SLM).
template<int B> using MoeXmx16Mid = IqrMoeXmxKernel<16, B, 16>;
template<int B> using MoeXmx8Mid = IqrMoeXmxKernel<8, B, 16>;
template<int B> using MoeWmMid = IqrMoeWmKernel<B, 1>;
template<int B> using MoeNvMid = IqrMoeNvKernel<B, 2>;
template<int B> using MoeJmMid = IqrMoeJmKernel<B, 1>;

template<int B>
sycl::event dispatch_small_run_mad(sycl::queue& q, const MoeWeightsDev& w, const int8_t* xq, const float* xs,
                                   const int32_t* sorted_slots, const uint32_t* counts, const RunEntry* small_map,
                                   float* y_f32, uint16_t* y_bf16, int64_t ldy, uint32_t tok_div, bool a_sorted,
                                   uint32_t cap_small) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const size_t n_tn = static_cast<size_t>((w.N + 63u) / 64u);
    const size_t groups = static_cast<size_t>(cap_small) * n_tn;
    auto go = [&](auto rf_tag, auto sg_tag) {
        constexpr bool RF = decltype(rf_tag)::value;
        constexpr int S = decltype(sg_tag)::value;
        using K_t = IqrMoeSmallRunMadKernel<B, RF, S>;
        return q.parallel_for(
            sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
            K_t{w, xq, xs, sorted_slots, counts, small_map, y_f32, y_bf16, ldy, tok_div, a_sorted});
    };
    if (sg == 16) {
        return rf32 ? go(std::true_type{}, std::integral_constant<int, 16>{})
                    : go(std::false_type{}, std::integral_constant<int, 16>{});
    }
    return rf32 ? go(std::true_type{}, std::integral_constant<int, 32>{})
                : go(std::false_type{}, std::integral_constant<int, 32>{});
}

template<int B>
sycl::event dispatch_dp4a_grouped_mad(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool rf32 = (a.w.scale_kind == static_cast<uint32_t>(ScaleKind::RowF32));
    const size_t n_tn = static_cast<size_t>((a.w.N + 63u) / 64u);
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    auto go = [&](auto rf_tag, auto sg_tag) {
        constexpr bool RF = decltype(rf_tag)::value;
        constexpr int S = decltype(sg_tag)::value;
        using K_t = IqrMoeDp4aGroupedMadKernel<B, RF, S>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(K_t::kLocal), h);
            h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{a, lm});
        });
    };
    if (sg == 16) {
        return rf32 ? go(std::true_type{}, std::integral_constant<int, 16>{})
                    : go(std::false_type{}, std::integral_constant<int, 16>{});
    }
    return rf32 ? go(std::true_type{}, std::integral_constant<int, 32>{})
                : go(std::false_type{}, std::integral_constant<int, 32>{});
}

sycl::event dispatch_dp4a_grouped_i8(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    const int sg = pick_gemv_sg(q.get_device());
    const bool g256 = (a.w.scale_kind == static_cast<uint32_t>(ScaleKind::U8Group256RowBf16));
    const size_t n_tn = static_cast<size_t>((a.w.N + 63u) / 64u);
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    auto go = [&](auto g256_tag, auto sg_tag) {
        constexpr bool G2 = decltype(g256_tag)::value;
        constexpr int S = decltype(sg_tag)::value;
        using K_t = IqrMoeDp4aGroupedI8Kernel<G2, S>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(K_t::kLocal), h);
            h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{a, lm});
        });
    };
    if (sg == 16) {
        return g256 ? go(std::true_type{}, std::integral_constant<int, 16>{})
                    : go(std::false_type{}, std::integral_constant<int, 16>{});
    }
    return g256 ? go(std::true_type{}, std::integral_constant<int, 32>{})
                : go(std::false_type{}, std::integral_constant<int, 32>{});
}

template<int B, int KIND_V>
sycl::event submit_dp4a_grouped_lut(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    const int sg = pick_gemv_sg(q.get_device());
    const size_t lut_n = (KIND_V == static_cast<int>(Kind::TrellisLut))
                             ? (size_t{1} << a.w.state_bits)
                             : (KIND_V == static_cast<int>(Kind::ScalarTable) ? 256u : 0u);
    // Keep total SLM <= 32 KiB for integrated GPUs; spill large LUTs (> 16 KiB) to L1/L2 cache.
    const bool slm_lut = (lut_n > 0u) && (lut_n <= 16384u);
    const size_t local_b = dp4a_moe::kLocal + (slm_lut ? lut_n : 0u);
    const size_t n_tn = static_cast<size_t>((a.w.N + 63u) / 64u);
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = IqrMoeDp4aGroupedLutKernel<B, KIND_V, S>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(local_b), h);
            h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{a, slm_lut, lm});
        });
    };
    if (sg == 16) return go(std::integral_constant<int, 16>{});
    return go(std::integral_constant<int, 32>{});
}

template<int B>
sycl::event dispatch_dp4a_grouped_lut(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    if (a.w.kind == static_cast<uint32_t>(Kind::TrellisLut)) {
        return submit_dp4a_grouped_lut<B, static_cast<int>(Kind::TrellisLut)>(q, a, max_runs);
    }
    if (a.w.kind == static_cast<uint32_t>(Kind::ScalarTable)) {
        return submit_dp4a_grouped_lut<B, static_cast<int>(Kind::ScalarTable)>(q, a, max_runs);
    }
    return submit_dp4a_grouped_lut<B, static_cast<int>(Kind::Zero)>(q, a, max_runs);
}

template<int G, int KBITS>
sycl::event dispatch_dp4a_grouped_madg(sycl::queue& q, const MoeMmaArgs& a, uint32_t max_runs) {
    const int sg = pick_gemv_sg(q.get_device());
    const size_t n_tn = static_cast<size_t>((a.w.N + 63u) / 64u);
    const size_t groups = static_cast<size_t>(max_runs) * n_tn;
    auto go = [&](auto sg_tag) {
        constexpr int S = decltype(sg_tag)::value;
        using K_t = IqrMoeDp4aGroupedMadgKernel<G, KBITS, S>;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(dp4a_moe::kLocal), h);
            h.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{a, lm});
        });
    };
    if (sg == 16) return go(std::integral_constant<int, 16>{});
    return go(std::integral_constant<int, 32>{});
}

void launch_moe_sorted_impl(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                            float* y_f32, uint16_t* y_bf16, int64_t ldy, void* scratch, void* stream) {
    validate_weights(w, "iqr::moe_gemm_sorted");
    if (!route.sorted_slots || !route.expert_off || !xq || !xs || (!y_f32 && !y_bf16) || !scratch ||
        route.n_slots <= 0) {
        throw core::DeviceError("iqr::moe_gemm_sorted: invalid arguments");
    }
    auto& q = queue_for(stream);
    const MoeWeightsDev wd = make_weights_dev(w);
    const uint32_t n_slots = static_cast<uint32_t>(route.n_slots);
    const uint32_t tok_div = static_cast<uint32_t>(route.tok_div > 0 ? route.tok_div : std::max(1, route.top_k));

    const bool is_mad = (w.mat.form.kind == Kind::TrellisMad && w.mat.form.bits >= 2 && w.mat.form.bits <= 7);
    const bool is_madg = (w.mat.form.kind == Kind::TrellisMadG &&
                          madg_recipe_valid(w.mat.form.g, w.mat.form.bits, w.mat.form.state_bits, w.mat.form.run_rows));
    const bool is_i8 = (w.mat.form.kind == Kind::SignedI8);
    const int backend = (is_mad || is_madg || is_i8) ? detect_moe_mma_backend(q) : 0;
    const uint32_t mean_rows = n_slots / static_cast<uint32_t>(std::max(1, w.n_expert));
    const sycl::device dev = q.get_device();

    MoeWeightsDev wd_run = wd;
    const int b_code =
        maybe_prepare_moe_2stage_i8(q, stream, w, route.expert_off, mean_rows, backend, is_mad, is_madg, is_i8, wd_run);
    const bool use_2stage_i8 = (wd_run.w8_base != nullptr);
    const bool eff_is_i8 = is_i8 || use_2stage_i8;

    // E2 capability- and row-count-gated large-M tile selection (XESTRATA_MOE_LARGE_M=0 reverts to legacy BM=32/64).
    // Small batches (mean_rows < 48) keep BM=32/64 so short-prompt latency does not regress.
    int lg_tier = 0;   // 0 = legacy BM=32/64, 1 = BM=64, 2 = BM=128
    uint32_t bm = (backend == 3) ? 64u : 32u;
    if (iqr_moe_large_m_enabled() && backend >= 1) {
        if (backend == 1) {
            // Standard SYCL IqrMoeXmx128M128 decodes group-scaled MIX2 v2 weights (TrellisMadG and non-RowF32
            // TrellisMad) across 256 work-items and measured 17-27% faster than 16-thread generic ESIMD on Arc Pro B70
            // 32k prefill (5,815 vs 4,945 / 4,584 tok/s). Keep ESIMD for MIX1 RowF32 TrellisMad fast-path and SignedI8
            // (including 2-stage dequanted INT8 weights). Prefer 16-thread BM=128 BN=128 (2 WGs/Xe2-core at 256 GRF)
            // over 32-thread BN=256 (1 WG/core) so K-loop barriers overlap across WGs (+25-42% on B70).
            const bool use_esimd =
                (eff_is_i8 || (!is_madg && !w.mat.form.is_mix_v2())) && iqr_moe_esimd_enabled() && moe_esimd_usable(dev);
            if (use_esimd && mean_rows >= 48u && moe_esimd_fits<MoeXmx128EsimdM128<4>>(dev)) {
                lg_tier = 6;
                bm = 128u;
            } else if (use_esimd && mean_rows >= 24u && moe_esimd_fits<MoeXmx128Esimd<4>>(dev)) {
                lg_tier = 5;
                bm = 64u;
            } else if (mean_rows >= 48u && moe_mma_fits<MoeXmx128M128<4>>(dev)) {
                lg_tier = 4;
                bm = 128u;
            } else if (mean_rows >= 24u && moe_mma_fits<MoeXmx128<4>>(dev)) {
                lg_tier = 3;
                bm = 64u;
            } else if (mean_rows >= 96u && moe_mma_fits<MoeXmx16Lg128<4>>(dev)) {
                lg_tier = 2;
                bm = 128u;
            } else if (mean_rows >= 40u && moe_mma_fits<MoeXmx16Lg64<4>>(dev)) {
                lg_tier = 1;
                bm = 64u;
            }
        } else if (backend == 2) {
            const bool use_esimd8 = (eff_is_i8 || !is_madg) && iqr_moe_esimd_enabled() && moe_esimd8_usable(dev) &&
                                    ((reinterpret_cast<uintptr_t>(xq) & 15u) == 0u);
            if (use_esimd8 && mean_rows >= 32u && moe_esimd_fits<MoeXmx8Esimd64<4>>(dev)) {
                lg_tier = 12;
                bm = 64u;
            } else if (use_esimd8 && eff_is_i8 && mean_rows <= 16u && moe_esimd_fits<MoeXmx8Esimd16<8>>(dev)) {
                lg_tier = 10;
                bm = 16u;
            } else if (use_esimd8 && moe_esimd_fits<MoeXmx8Esimd32<4>>(dev)) {
                lg_tier = 11;
                bm = 32u;
            } else if (mean_rows >= 48u && moe_mma_fits<MoeXmx8Lg64<4>>(dev)) {
                lg_tier = 1;
                bm = 64u;
            }
        } else if (backend == 3) {
            if (mean_rows >= 96u && moe_mma_fits<MoeWm128M128<4>>(dev)) {
                lg_tier = 4;
                bm = 128u;
            } else if (mean_rows >= 24u && moe_mma_fits<MoeWm128<4>>(dev)) {
                lg_tier = 3;
                bm = 64u;
            } else if (mean_rows >= 96u && moe_mma_fits<MoeWmLg128<4>>(dev)) {
                lg_tier = 2;
                bm = 128u;
            }
        } else if (backend == 4) {
            // Keep BM=64 (MoeNv128<B>) across both INT8 and native Trellis/MadG buckets: MoeNv128M128<8> spills
            // 1112 B at 80 regs/768 threads, whereas MoeNv128<2..13> runs with 0 B register spill.
            if (mean_rows >= 48u && moe_mma_fits<MoeNv128<4>>(dev)) {
                lg_tier = 3;
                bm = 64u;
            }
        } else if (backend == 5) {
            if (mean_rows >= 48u && moe_mma_fits<MoeJmLg64<4>>(dev)) {
                lg_tier = 1;
                bm = 64u;
            }
        }
    }
    // At very large prefill batches (mean_rows >= 48), skip the small/mid auxiliary launches so each bucket runs a
    // single large-M MMA launch; at moderate batches realistic non-uniform routing still has many 1..16-row cold
    // experts that run much faster in the small/mid tiles.
    const bool large_single_launch = (backend >= 1 && mean_rows >= (eff_is_i8 ? 48u : 32u));
    const uint32_t small_max = (!eff_is_i8 && is_mad && !large_single_launch) ? 2u : 0u;
    const bool mid_always = (backend == 1 || backend == 2);
    const uint32_t mid_max =
        (!eff_is_i8 && !large_single_launch && (is_mad || is_madg) && backend >= 1 &&
         (mid_always || n_slots >= static_cast<uint32_t>(w.n_expert) * 2u))
            ? 16u
            : small_max;

    const uint32_t bucket_exp = (w.n_active > 0 && w.n_active < w.n_expert) ? static_cast<uint32_t>(w.n_active)
                                                                            : static_cast<uint32_t>(w.n_expert);
    const uint32_t active = std::min(n_slots, bucket_exp);
    const uint32_t cap_small = active + 4u;
    const uint32_t cap_mma = active + n_slots / bm + 4u;

    auto* scr = static_cast<uint8_t*>(scratch);
    auto* counts = reinterpret_cast<uint32_t*>(scr);
    auto* small_map = reinterpret_cast<RunEntry*>(scr + align256(16u));
    auto* mma_map = reinterpret_cast<RunEntry*>(scr + align256(16u) + align256(static_cast<size_t>(cap_small) * 16u));

    const bool is_fast_esimd =
        !eff_is_i8 && is_mad && (w.mat.form.state_bits == 16) && (w.mat.form.scale == ScaleKind::RowF32) &&
        !w.mat.has_scale2 && (y_bf16 != nullptr) && ((ldy & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u) && ((wd.N & 127u) == 0u);
    const bool is_fast_esimd8_64 =
        !eff_is_i8 && is_mad && (w.mat.form.state_bits == 16) && (w.mat.form.scale == ScaleKind::RowF32) &&
        !w.mat.has_scale2 && (y_bf16 != nullptr) && ((ldy & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(y_bf16) & 15u) == 0u) && ((wd.N & 63u) == 0u);
    const bool is_fast_esimd8_128 = is_fast_esimd8_64 && ((wd.N & 127u) == 0u);
    const bool use_esimd8_mid = !is_madg && (backend == 2) && iqr_moe_esimd_enabled() && moe_esimd8_usable(dev) &&
                                ((reinterpret_cast<uintptr_t>(xq) & 15u) == 0u) &&
                                moe_esimd_fits<MoeXmx8Esimd16<4>>(dev);

    auto dispatch_main_mma = [&](const MoeMmaArgs& m_args, int bc, uint32_t max_r) -> sycl::event {
        if (backend == 1) {
            if (lg_tier == 8) return launch_moe_esimd_k<MoeXmx256EsimdM128<8>>(q, m_args, max_r);
            if (lg_tier == 6) {
                if (is_fast_esimd) return dispatch_moe_esimd_mad_b<MoeXmx128EsimdM128Fast>(q, m_args, bc, max_r);
                return dispatch_moe_esimd_b<MoeXmx128EsimdM128>(q, m_args, bc, max_r);
            }
            if (lg_tier == 5) {
                if (is_fast_esimd) return dispatch_moe_esimd_mad_b<MoeXmx128EsimdFast>(q, m_args, bc, max_r);
                return dispatch_moe_esimd_b<MoeXmx128Esimd>(q, m_args, bc, max_r);
            }
            if (lg_tier == 4) return dispatch_moe_mma_b<MoeXmx128M128>(q, m_args, bc, max_r);
            if (lg_tier == 3) return dispatch_moe_mma_b<MoeXmx128>(q, m_args, bc, max_r);
            if (lg_tier == 2) return dispatch_moe_mma_b<MoeXmx16Lg128>(q, m_args, bc, max_r);
            if (lg_tier == 1) return dispatch_moe_mma_b<MoeXmx16Lg64>(q, m_args, bc, max_r);
            return dispatch_moe_mma_b<MoeXmx16>(q, m_args, bc, max_r);
        }
        if (backend == 2) {
            if (lg_tier == 12) {
                if (is_fast_esimd8_128) return dispatch_moe_esimd_mad_b<MoeXmx8Esimd64Fast>(q, m_args, bc, max_r);
                return dispatch_moe_esimd_b<MoeXmx8Esimd64>(q, m_args, bc, max_r);
            }
            if (lg_tier == 11) {
                if (is_fast_esimd8_64) return dispatch_moe_esimd_mad_b<MoeXmx8Esimd32Fast>(q, m_args, bc, max_r);
                return dispatch_moe_esimd_b<MoeXmx8Esimd32>(q, m_args, bc, max_r);
            }
            if (lg_tier == 10) {
                if (is_fast_esimd8_64) return dispatch_moe_esimd_mad_b<MoeXmx8Esimd16Fast>(q, m_args, bc, max_r);
                return dispatch_moe_esimd_b<MoeXmx8Esimd16>(q, m_args, bc, max_r);
            }
            if (lg_tier == 1) return dispatch_moe_mma_b<MoeXmx8Lg64>(q, m_args, bc, max_r);
            return dispatch_moe_mma_b<MoeXmx8>(q, m_args, bc, max_r);
        }
        if (backend == 3) {
            if (lg_tier == 4) return dispatch_moe_mma_b<MoeWm128M128>(q, m_args, bc, max_r);
            if (lg_tier == 3) return dispatch_moe_mma_b<MoeWm128>(q, m_args, bc, max_r);
            if (lg_tier == 2) return dispatch_moe_mma_b<MoeWmLg128>(q, m_args, bc, max_r);
            return dispatch_moe_mma_b<MoeWm>(q, m_args, bc, max_r);
        }
        if (backend == 4) {
            if (lg_tier == 4) return launch_moe_mma_k<MoeNv128M128<8>>(q, m_args, max_r);
            if (lg_tier == 3) return dispatch_moe_mma_b<MoeNv128>(q, m_args, bc, max_r);
            if (lg_tier == 2) return dispatch_moe_mma_b<MoeNvLg128>(q, m_args, bc, max_r);
            if (lg_tier == 1) return dispatch_moe_mma_b<MoeNvLg64>(q, m_args, bc, max_r);
            return dispatch_moe_mma_b<MoeNv>(q, m_args, bc, max_r);
        }
        if (lg_tier == 1) return dispatch_moe_mma_b<MoeJmLg64>(q, m_args, bc, max_r);
        return dispatch_moe_mma_b<MoeJm>(q, m_args, bc, max_r);
    };

    // Step 1: Build two-bucket run-map on device (1 WG, zero host sync)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_carry(sycl::range<1>(2u), h);
        h.parallel_for(sycl::nd_range<1>(MoeRunMapKernel::kWg, MoeRunMapKernel::kWg),
                       MoeRunMapKernel{wd, route.expert_off, counts, small_map, mma_map, n_slots, small_max, mid_max,
                                       bm, cap_small, cap_mma, route.zero_missing, s_carry});
    });

    sycl::event ev;
    // Step 2: Tiny runs (1..2 rows) for TrellisMad via zero-SLM wave-per-tile DP4a dot_run
    if (small_max > 0u) {
        switch (w.mat.form.bits) {
            case 2:
                ev = dispatch_small_run_mad<2>(q, wd, xq, xs, route.sorted_slots, counts, small_map, y_f32, y_bf16, ldy,
                                               tok_div, route.a_sorted, cap_small);
                break;
            case 3:
                ev = dispatch_small_run_mad<3>(q, wd, xq, xs, route.sorted_slots, counts, small_map, y_f32, y_bf16, ldy,
                                               tok_div, route.a_sorted, cap_small);
                break;
            case 4:
                ev = dispatch_small_run_mad<4>(q, wd, xq, xs, route.sorted_slots, counts, small_map, y_f32, y_bf16, ldy,
                                               tok_div, route.a_sorted, cap_small);
                break;
            case 5:
                ev = dispatch_small_run_mad<5>(q, wd, xq, xs, route.sorted_slots, counts, small_map, y_f32, y_bf16, ldy,
                                               tok_div, route.a_sorted, cap_small);
                break;
            case 6:
                ev = dispatch_small_run_mad<6>(q, wd, xq, xs, route.sorted_slots, counts, small_map, y_f32, y_bf16, ldy,
                                               tok_div, route.a_sorted, cap_small);
                break;
            case 7:
                ev = dispatch_small_run_mad<7>(q, wd, xq, xs, route.sorted_slots, counts, small_map, y_f32, y_bf16, ldy,
                                               tok_div, route.a_sorted, cap_small);
                break;
            default: break;
        }
    }

    // Step 3: Larger runs (>= 3 rows, plus tail zeroing) via 3-GPU MMA or DP4a grouped fallback
    MoeMmaArgs mma{};
    mma.w = wd_run;
    mma.xq = xq;
    mma.xs = xs;
    mma.sorted_slots = route.sorted_slots;
    mma.counts = counts;
    mma.mma_map = mma_map;
    mma.y_f32 = y_f32;
    mma.y_bf16 = y_bf16;
    mma.ldy = ldy;
    mma.tok_div = tok_div;
    mma.a_sorted = route.a_sorted;

    // Step 3a: medium runs (3..16 rows) through the right-sized M_VAL=16 tile, reading the shared small/mid map.
    if (mid_max > small_max) {
        MoeMmaArgs mid = mma;
        mid.mma_map = small_map;
        mid.count_idx = 0;
        mid.mid_only = true;
        if (backend == 1) {
            ev = dispatch_moe_mma_b<MoeXmx16Mid>(q, mid, b_code, cap_small);
        } else if (backend == 2) {
            if (use_esimd8_mid) {
                if (is_fast_esimd8_64) ev = dispatch_moe_esimd_mad_b<MoeXmx8Esimd16Fast>(q, mid, b_code, cap_small);
                else ev = dispatch_moe_esimd_b<MoeXmx8Esimd16>(q, mid, b_code, cap_small);
            } else {
                ev = dispatch_moe_mma_b<MoeXmx8Mid>(q, mid, b_code, cap_small);
            }
        } else if (backend == 3) {
            ev = dispatch_moe_mma_b<MoeWmMid>(q, mid, b_code, cap_small);
        } else if (backend == 4) {
            ev = dispatch_moe_mma_b<MoeNvMid>(q, mid, b_code, cap_small);
        } else if (backend == 5) {
            ev = dispatch_moe_mma_b<MoeJmMid>(q, mid, b_code, cap_small);
        }
    }
    // Step 3b: remaining runs and tail zeroing through the selected BM=32/64/128 tile.
    if (backend >= 1) {
        ev = dispatch_main_mma(mma, b_code, cap_mma);
    } else if (is_mad) {
        switch (w.mat.form.bits) {
            case 2: ev = dispatch_dp4a_grouped_mad<2>(q, mma, cap_mma); break;
            case 3: ev = dispatch_dp4a_grouped_mad<3>(q, mma, cap_mma); break;
            case 4: ev = dispatch_dp4a_grouped_mad<4>(q, mma, cap_mma); break;
            case 5: ev = dispatch_dp4a_grouped_mad<5>(q, mma, cap_mma); break;
            case 6: ev = dispatch_dp4a_grouped_mad<6>(q, mma, cap_mma); break;
            case 7: ev = dispatch_dp4a_grouped_mad<7>(q, mma, cap_mma); break;
            default: throw core::DeviceError("iqr::moe_gemm_sorted: unsupported TrellisMad bit width");
        }
    } else if (w.mat.form.kind == Kind::TrellisMadG) {
        if (w.mat.form.g == 4 && w.mat.form.bits == 5) ev = dispatch_dp4a_grouped_madg<4, 5>(q, mma, cap_mma);
        else if (w.mat.form.g == 2 && w.mat.form.bits == 3) ev = dispatch_dp4a_grouped_madg<2, 3>(q, mma, cap_mma);
        else if (w.mat.form.g == 4 && w.mat.form.bits == 7) ev = dispatch_dp4a_grouped_madg<4, 7>(q, mma, cap_mma);
        else if (w.mat.form.g == 2 && w.mat.form.bits == 5) ev = dispatch_dp4a_grouped_madg<2, 5>(q, mma, cap_mma);
        else throw core::DeviceError("iqr::moe_gemm_sorted: unsupported mix.madg (g, k) tuple");
    } else if (is_i8) {
        ev = dispatch_dp4a_grouped_i8(q, mma, cap_mma);
    } else {
        switch (w.mat.form.bits) {
            case 2: ev = dispatch_dp4a_grouped_lut<2>(q, mma, cap_mma); break;
            case 3: ev = dispatch_dp4a_grouped_lut<3>(q, mma, cap_mma); break;
            case 4: ev = dispatch_dp4a_grouped_lut<4>(q, mma, cap_mma); break;
            case 5: ev = dispatch_dp4a_grouped_lut<5>(q, mma, cap_mma); break;
            case 6: ev = dispatch_dp4a_grouped_lut<6>(q, mma, cap_mma); break;
            case 7: ev = dispatch_dp4a_grouped_lut<7>(q, mma, cap_mma); break;
            default: throw core::DeviceError("iqr::moe_gemm_sorted: unsupported bit width");
        }
    }

    finish_launch(stream, ev, "iqr_moe_gemm_sorted");
}



template<bool BF16_IN>
void launch_moe_act_had_quant_v2_impl(const void* gate_up, int64_t ld_gu, int n_rows, int inter,
                                      const MoeActParams& act, int fwht_block, const float* smooth_inv,
                                      const uint8_t* sign_u8, int8_t* q_out, float* s_out, void* stream,
                                      const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                                      const uint64_t* fallback_blobs) {
    if (!gate_up || !q_out || !s_out || n_rows <= 0 || inter <= 0 || (inter % kBlockK) != 0) {
        throw core::DeviceError("iqr::moe_gated_had_quant_v2_i8: invalid arguments");
    }
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256 && fwht_block != 512) {
        throw core::DeviceError("iqr::moe_gated_had_quant_v2_i8: unsupported fwht_block");
    }
    if (fwht_block > 0 && (inter % fwht_block) != 0) {
        throw core::DeviceError("iqr::moe_gated_had_quant_v2_i8: inter not divisible by fwht_block");
    }
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    const float inv_sqrt_b = (fwht_block > 0) ? (1.0f / std::sqrt(static_cast<float>(fwht_block))) : 1.0f;
    auto go_sg = [&](auto sg_tag, auto b_tag) {
        constexpr int S = decltype(sg_tag)::value;
        constexpr int kB = decltype(b_tag)::value;
        using K_t = MoeActHadQuantV2SgKernel<S, BF16_IN, kB>;
        const int64_t nblk = static_cast<int64_t>(n_rows) * static_cast<int64_t>(inter / K_t::kBlk);
        constexpr int64_t per_wg = K_t::kWg / S;
        const size_t groups = static_cast<size_t>((nblk + per_wg - 1) / per_wg);
        return queue.parallel_for(
            sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
            K_t{gate_up, ld_gu, smooth_inv, sign_u8, q_out, s_out, row_expert, res_slot, fallback_blobs, n_rows, inter,
                n_expert, static_cast<int>(act.kind), act.has_gate, act.beta, act.linear_beta, inv_sqrt_b});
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
    finish_launch(stream, ev, "iqr_moe_gated_had_quant_v2_i8");
}

template<bool BF16_IN>
void launch_moe_act_had_quant_impl(const void* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                                   bool rotated, ActScaleMode scale_mode, int8_t* q_out, float* s_out, void* stream,
                                   const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                                   const uint64_t* fallback_blobs) {
    if (!gate_up || !q_out || !s_out || n_rows <= 0 || inter <= 0 || (inter % kBlockK) != 0) {
        throw core::DeviceError("iqr::moe_gated_had_quant_i8: invalid arguments");
    }
    if (scale_mode == ActScaleMode::Group256 && (inter % 256) != 0) {
        throw core::DeviceError("iqr::moe_gated_had_quant_i8: Group256 requires inter % 256 == 0");
    }
    auto& queue = queue_for(stream);
    const int sg = pick_fwht_sg(queue.get_device());
    sycl::event ev;
    if (scale_mode == ActScaleMode::PerRow) {
        auto go = [&](auto sg_tag) {
            constexpr int S = decltype(sg_tag)::value;
            using K_t = MoeActHadQuantPerRowKernel<S, BF16_IN>;
            return queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(sycl::range<1>(K_t::kNw), h);
                h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_rows) * K_t::kWg, K_t::kWg),
                               K_t{gate_up, ld_gu, q_out, s_out, row_expert, res_slot, fallback_blobs, inter, n_expert,
                                   static_cast<int>(act.kind), act.has_gate, rotated, act.beta, act.linear_beta, smax});
            });
        };
        if (sg == 16) ev = go(std::integral_constant<int, 16>{});
        else if (sg == 64) ev = go(std::integral_constant<int, 64>{});
        else ev = go(std::integral_constant<int, 32>{});
    } else {
        const bool g256 = (scale_mode == ActScaleMode::Group256);
        const int64_t ngrp = static_cast<int64_t>(n_rows) * (inter / (g256 ? 256 : kBlockK));
        auto go = [&](auto sg_tag, auto g256_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr bool G2 = decltype(g256_tag)::value;
            using K_t = MoeActHadQuantGroupKernel<S, BF16_IN, G2>;
            constexpr int64_t per_wg = K_t::kWg / S;
            const size_t groups = static_cast<size_t>((ngrp + per_wg - 1) / per_wg);
            return queue.parallel_for(
                sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                K_t{gate_up, ld_gu, q_out, s_out, row_expert, res_slot, fallback_blobs, n_rows, inter, n_expert,
                    static_cast<int>(act.kind), act.has_gate, rotated, act.beta, act.linear_beta});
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
    finish_launch(stream, ev, "iqr_moe_gated_had_quant_i8");
}

template<bool BF16_DOWN, bool BF16_IO>
void launch_moe_combine_impl(const void* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w,
                             int T, int top_k, int hidden, void* out, int64_t ld_out, void* stream,
                             const int32_t* slot_map, const void* shared, const float* shared_gate, bool add_out,
                             int n_expert, const int32_t* res_slot, const uint64_t* fallback_blobs) {
    if (!down_out || !router_w || !out || T <= 0 || top_k <= 0 || hidden <= 0) {
        throw core::DeviceError("iqr::moe_combine: invalid arguments");
    }
    auto& q = queue_for(stream);
    sycl::event ev;
    if ((hidden & 3) == 0 && (ld_down & 3) == 0 && (ld_out & 3) == 0) {
        using Kv_t = MoeCombineVec4Kernel<BF16_DOWN, BF16_IO>;
        const size_t total4 = static_cast<size_t>(T) * static_cast<size_t>(hidden >> 2);
        const size_t groups4 = (total4 + Kv_t::kWg - 1u) / Kv_t::kWg;
        ev = q.parallel_for(sycl::nd_range<1>(groups4 * Kv_t::kWg, Kv_t::kWg),
                            Kv_t{down_out, ld_down, expert_ids, router_w, slot_map, shared, shared_gate, res_slot,
                                 fallback_blobs, out, ld_out, T, top_k, hidden, n_expert, add_out});
    } else {
        using K_t = MoeCombineKernel<BF16_DOWN, BF16_IO>;
        const size_t total = static_cast<size_t>(T) * static_cast<size_t>(hidden);
        const size_t groups = (total + K_t::kWg - 1u) / K_t::kWg;
        ev = q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg),
                            K_t{down_out, ld_down, expert_ids, router_w, slot_map, shared, shared_gate, res_slot,
                                fallback_blobs, out, ld_out, T, top_k, hidden, n_expert, add_out});
    }
    finish_launch(stream, ev, "iqr_moe_combine");
}

struct DirectGroupSplit {
    MoeExpertWeights g[3][kMaxDirectMultiBuckets]{};
    int cnt[3]{0, 0, 0};
    int n_groups = 0;
};

inline bool is_dedup_mad(const MoeExpertWeights& bw) noexcept {
    return bw.mat.form.kind == Kind::TrellisMad && bw.mat.form.bits >= 2 && bw.mat.form.bits <= 7;
}

inline bool is_dedup_madg(const MoeExpertWeights& bw) noexcept {
    const auto& f = bw.mat.form;
    return f.kind == Kind::TrellisMadG && madg_recipe_valid(f.g, f.bits, f.state_bits, f.run_rows);
}

inline bool is_dedup_bucket(const MoeExpertWeights& bw) noexcept {
    return is_dedup_mad(bw) || is_dedup_madg(bw);
}

inline bool can_esimd_dedup_side(const MoeExpertWeights* bks, int nb) noexcept {
    if (!direct_multi_fast_scale_ok(bks, nb)) return false;
    const int fm = direct_multi_fmt_mode(bks, nb);
    return fm == 7 || fm == 8 || fm == 9 || fm == 10 || fm == 11;
}

inline bool build_direct_group_split(const MoeExpertWeights* buckets, int n_b, int multi_mode, bool is_hip,
                                     bool is_intel, DirectGroupSplit& out_sp) noexcept {
    out_sp = DirectGroupSplit{};
    if (multi_mode == 0 || n_b <= 0) return false;
    const int64_t rows0 = buckets[0].mat.rows;
    const int64_t cols0 = buckets[0].mat.cols;
    const int n_exp0 = buckets[0].n_expert;
    if (rows0 <= 0 || (rows0 % 16) != 0 || cols0 <= 0 || (cols0 % kBlockK) != 0 || n_exp0 <= 0) return false;
    MoeExpertWeights raw_g[3][kMaxDirectMultiBuckets]{};
    int raw_c[3]{0, 0, 0};
    for (int i = 0; i < n_b; ++i) {
        const auto& w = buckets[i];
        if (w.mat.rows != rows0 || w.mat.cols != cols0 || w.n_expert != n_exp0) return false;
        const auto& f = w.mat.form;
        int fam = -1;
        if (f.kind == Kind::TrellisMad && f.bits >= 2 && f.bits <= 7 && (f.mad_a & ~0xFFFFFFu) == 0u) fam = 0;
        else if (f.kind == Kind::TrellisMadG && madg_recipe_valid(f.g, f.bits, f.state_bits, f.run_rows)) fam = 1;
        else if (f.kind == Kind::SignedI8) fam = 2;
        if (fam < 0 || raw_c[fam] >= kMaxDirectMultiBuckets) return false;
        raw_g[fam][raw_c[fam]++] = w;
    }
    if (multi_mode < 0 && !is_hip && !is_intel && raw_c[1] > 0) return false;
    for (int fam = 0; fam < 3; ++fam) {
        if (raw_c[fam] > 0) {
            const int gi = out_sp.n_groups++;
            out_sp.cnt[gi] = raw_c[fam];
            for (int k = 0; k < raw_c[fam]; ++k) out_sp.g[gi][k] = raw_g[fam][k];
        }
    }
    return out_sp.n_groups >= 2;
}

struct DirectMultiDispatchPlan {
    bool is_hip = false;
    bool is_intel = false;
    int multi_mode = -1;
    int dedup_mode = -1;
    int dedup_kcap_env = 0;
    bool dedup_allowed = false;
    bool gu_can_multi = false;
    bool dn_multi_single = false;
    bool dn_multi_split = false;
    DirectGroupSplit dn_split{};
    bool any_gu_dedup = false;
    bool any_dn_dedup = false;
    bool want_multi_dedup = false;
    bool want_per_bucket_dedup = false;
    bool fuse_w2_single = false;
    bool fuse_w2_multi = false;
    bool fuse_w2 = false;
    bool want_multi_dedup_gu = false;
    bool want_multi_dedup_dn = false;
    int multi_dedup_kcap = 2;
    int bucket_dedup_kcap = 2;
};

inline DirectMultiDispatchPlan compute_direct_multi_dispatch_plan(const sycl::device& dev,
                                                                  const MoeExpertWeights* gu_buckets, int n_gu,
                                                                  const MoeExpertWeights* dn_buckets, int n_dn,
                                                                  int T, int top_k, bool has_live_res_slot) {
    DirectMultiDispatchPlan p{};
    const MoeExpertWeights& dn = dn_buckets[0];
    const int hidden = dn.mat.rows;
    const int inter = dn.mat.cols;
    const int n_slots = T * top_k;
    const uint32_t cu = device_compute_units(dev);
    const int gemv_sg = pick_gemv_sg(dev);
    // Devices reporting per-EU/XVE counts (SG=16, e.g. 320 XVEs = 40 Xe-cores) pack 8 sub-group engines per core;
    // normalize to core-equivalent units so fused W2 triggers consistently when T*N/16 saturates the GPU.
    const uint32_t cu_eff = (gemv_sg == 16 && cu >= 128u) ? (cu / 8u) : cu;
    const uint32_t fused_groups = static_cast<uint32_t>(T) * static_cast<uint32_t>(hidden / 16);
    p.is_hip = (dev.get_backend() == sycl::backend::ext_oneapi_hip);
    p.is_intel =
        (dev.get_backend() == sycl::backend::ext_oneapi_level_zero || dev.get_backend() == sycl::backend::opencl);
    p.multi_mode = iqr_moe_direct_multi_mode();
    static const int fuse_w2_env = strata::env_auto("MOE_FUSE_W2");
    p.dedup_mode = iqr_moe_dedup_mode();
    p.dedup_allowed = (p.dedup_mode != 0) && (T >= 2) && (n_slots <= 128);
    p.gu_can_multi =
        (n_gu >= 2) && can_direct_multi_buckets(gu_buckets, n_gu, p.is_hip, p.is_intel, p.dedup_mode == 3, T);
    p.dn_multi_single = can_direct_multi_buckets(
        dn_buckets, n_dn, p.is_hip, p.is_intel, fuse_w2_env == 1 || p.dedup_mode == 3, T);
    p.dn_multi_split = !p.dn_multi_single &&
                       build_direct_group_split(dn_buckets, n_dn, p.multi_mode, p.is_hip, p.is_intel, p.dn_split);
    for (int b = 0; b < n_gu; ++b) p.any_gu_dedup = p.any_gu_dedup || is_dedup_bucket(gu_buckets[b]);
    for (int b = 0; b < n_dn; ++b) p.any_dn_dedup = p.any_dn_dedup || is_dedup_bucket(dn_buckets[b]);

    p.want_multi_dedup =
        p.dedup_allowed &&
        (p.dedup_mode == 3 || ((p.dedup_mode < 0 || p.dedup_mode == 1) && (p.is_hip || p.is_intel) && p.gu_can_multi));
    p.want_per_bucket_dedup =
        p.dedup_allowed && !p.want_multi_dedup &&
        (p.dedup_mode == 2 || (p.dedup_mode < 0 && !p.is_hip && !p.is_intel && T >= 3)) &&
        (p.any_gu_dedup || p.any_dn_dedup);

    // At T >= 3 on MultiDedup (Intel/HIP) or T >= 2 on CUDA 4-way per-bucket Dedup, unfusing W2 so down_proj
    // shares expert weights across duplicate token slots saves 25-50% of W2 DRAM reads (outweighing dn_out write).
    const bool suppress_fuse_w2_for_dedup =
        (fuse_w2_env != 1) &&
        ((p.want_per_bucket_dedup && p.any_dn_dedup && T >= 2) ||
         (p.want_multi_dedup && (n_dn >= 2) && p.dn_multi_single && T >= 3));

    const bool split_exp_w2 = (top_k >= 4 && top_k <= 8 && inter <= 8 * kBlockK);
    const bool fuse_w2_occ =
        !suppress_fuse_w2_for_dedup &&
        ((fuse_w2_env == 1) ||
         (fuse_w2_env != 0 && (top_k == 1 || fused_groups >= 8u * cu_eff ||
                               (split_exp_w2 && fused_groups >= 2u * cu_eff))));
    p.fuse_w2_single = n_dn == 1 && !has_live_res_slot && dn.mat.form.kind == Kind::TrellisMad &&
                       dn.mat.form.bits >= 2 && dn.mat.form.bits <= 7 && fuse_w2_occ;
    p.fuse_w2_multi = !p.fuse_w2_single && !has_live_res_slot && (fuse_w2_env == 1 || p.multi_mode != 1) &&
                      (p.dn_multi_single || p.dn_multi_split) && fuse_w2_occ;
    p.fuse_w2 = p.fuse_w2_single || p.fuse_w2_multi;

    p.want_multi_dedup_gu = p.want_multi_dedup && p.gu_can_multi;
    p.want_multi_dedup_dn = p.want_multi_dedup && !p.fuse_w2 && (n_dn >= 2) && p.dn_multi_single;
    const bool want_multi_any = p.want_multi_dedup_gu || p.want_multi_dedup_dn;

    p.dedup_kcap_env = iqr_moe_dedup_kcap();
    const bool use_esimd_dedup8 =
        want_multi_any && iqr_moe_esimd_dedup_enabled(dev) && (p.dedup_kcap_env == 0 || p.dedup_kcap_env == 8) &&
        (!p.want_multi_dedup_gu || can_esimd_dedup_side(gu_buckets, n_gu)) &&
        (!p.want_multi_dedup_dn || can_esimd_dedup_side(dn_buckets, n_dn));
    const bool prefer_pshare_kcap2 =
        !use_esimd_dedup8 && (p.dedup_kcap_env == 0) && p.is_intel && want_multi_any &&
        ((p.want_multi_dedup_gu && direct_multi_fmt_mode(gu_buckets, n_gu) == 9 &&
          direct_multi_all_row_f32(gu_buckets, n_gu)) ||
         (p.want_multi_dedup_dn && direct_multi_fmt_mode(dn_buckets, n_dn) == 9 &&
          direct_multi_all_row_f32(dn_buckets, n_dn)));
    p.multi_dedup_kcap =
        use_esimd_dedup8
            ? 8
            : ((p.dedup_kcap_env > 0 && p.dedup_kcap_env <= 4)
                   ? p.dedup_kcap_env
                   : (prefer_pshare_kcap2 ? 2 : ((p.is_intel && T >= 4) ? 4 : 2)));
    p.bucket_dedup_kcap = (p.dedup_kcap_env == 2 || p.dedup_kcap_env == 4) ? p.dedup_kcap_env : 2;
    return p;
}

template<bool BF16_IO>
void launch_moe_ffn_from_i8_multi_impl(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets,
                                       int n_dn, const int8_t* xq, const float* xs, const int32_t* expert_ids,
                                       const float* router_w, int T, int top_k, const MoeActParams& act, void* out,
                                       int64_t ld_out, void* scratch, void* stream, const void* shared,
                                       const float* shared_gate, bool add_out, const int32_t* live_res_slot,
                                       const uint64_t* live_fallback, MoeDeferredCombine* deferred_out = nullptr,
                                       void* shared_join_stream = nullptr, const uint32_t* pre_dedup_n = nullptr,
                                       const void* pre_dedup_entries = nullptr, int pre_dedup_kcap = 0) {
    if (deferred_out != nullptr) *deferred_out = {};
    auto join_shared = [&] {
        if (shared_join_stream != nullptr) {
            void* s = shared_join_stream;
            shared_join_stream = nullptr;
            if (!strata::gpu::stream_join(stream, s)) {
                throw core::DeviceError(std::string("iqr::moe_ffn shared branch join: ") +
                                        strata::gpu::last_error());
            }
        }
    };
    if (!gu_buckets || !dn_buckets || n_gu <= 0 || n_dn <= 0) {
        throw core::DeviceError("iqr::moe_ffn_from_i8: missing weight buckets");
    }
    const MoeExpertWeights& gu = gu_buckets[0];
    const MoeExpertWeights& dn = dn_buckets[0];
    validate_weights(gu, "iqr::moe_ffn(gu)");
    validate_weights(dn, "iqr::moe_ffn(dn)");
    const ActScaleMode x_sm = act_scale_mode_for(gu.mat.form);
    const ActScaleMode h_sm = act_scale_mode_for(dn.mat.form);
    for (int b = 1; b < n_gu; ++b) {
        validate_weights(gu_buckets[b], "iqr::moe_ffn(gu_bucket)");
        if (gu_buckets[b].n_expert != gu.n_expert || gu_buckets[b].mat.rows != gu.mat.rows ||
            gu_buckets[b].mat.cols != gu.mat.cols || !gu_buckets[b].mat.form.same_act_contract(gu.mat.form) ||
            act_scale_mode_for(gu_buckets[b].mat.form) != x_sm) {
            throw core::DeviceError("iqr::moe_ffn_multi: incompatible GU bucket contract");
        }
    }
    for (int b = 1; b < n_dn; ++b) {
        validate_weights(dn_buckets[b], "iqr::moe_ffn(dn_bucket)");
        if (dn_buckets[b].n_expert != dn.n_expert || dn_buckets[b].mat.rows != dn.mat.rows ||
            dn_buckets[b].mat.cols != dn.mat.cols || !dn_buckets[b].mat.form.same_act_contract(dn.mat.form) ||
            act_scale_mode_for(dn_buckets[b].mat.form) != h_sm) {
            throw core::DeviceError("iqr::moe_ffn_multi: incompatible DN bucket contract");
        }
    }
    if (!xq || !xs || !expert_ids || !router_w || !out || !scratch || T <= 0 || top_k <= 0) {
        throw core::DeviceError("iqr::moe_ffn_from_i8: invalid arguments");
    }
    const int n_expert = gu.n_expert;
    const int hidden = dn.mat.rows;
    const int inter = dn.mat.cols;
    const int gu_rows = gu.mat.rows;
    const int n_slots = T * top_k;
    const size_t x_ngrp = static_cast<size_t>(scale_groups_host(hidden, x_sm));
    const size_t h_ngrp = static_cast<size_t>(scale_groups_host(inter, h_sm));
    // Prefill (T > 8) always stores gu_out and dn_out in BF16 (matching moe_ffn_scratch_bytes).
    const size_t elem_b = (BF16_IO || T > 8) ? sizeof(uint16_t) : sizeof(float);
    const int32_t* gu_live = live_res_slot ? live_res_slot : (n_gu == 1 ? gu.res_slot : nullptr);
    const uint64_t* gu_fb = live_res_slot ? live_fallback : (n_gu == 1 ? gu.fallback_blobs : nullptr);
    const int32_t* dn_live = live_res_slot ? live_res_slot : (n_dn == 1 ? dn.res_slot : nullptr);
    const uint64_t* dn_fb = live_res_slot ? live_fallback : (n_dn == 1 ? dn.fallback_blobs : nullptr);

    auto* p = static_cast<uint8_t*>(scratch);
    // Reserve x_q / x_s slots at the front so moe_ffn can place quantized input there cleanly.
    p += align256(static_cast<size_t>(T) * static_cast<size_t>(hidden));
    p += align256(static_cast<size_t>(T) * x_ngrp * sizeof(float));
    auto* csr_base = p;
    auto* sorted_slots = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(n_slots) * sizeof(int32_t));
    auto* expert_off = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(n_expert + 1) * sizeof(int32_t));
    auto* cursor = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(n_expert) * sizeof(int32_t));
    auto* slot_map = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(n_slots) * sizeof(int32_t));
    auto* row_expert = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(n_slots) * sizeof(int32_t));
    void* run_map_scr = p;
    p += moe_gemm_scratch_bytes(n_slots, n_expert);
    const size_t dedup_pack_bytes =
        (T <= 16) ? (align256(static_cast<size_t>(kMaxPackBuckets) * sizeof(uint32_t)) +
                     align256(static_cast<size_t>(kMaxPackBuckets) * static_cast<size_t>(n_slots) * 16u))
                  : 0u;
    if (static_cast<size_t>(p - csr_base) < dedup_pack_bytes) {
        p = csr_base + dedup_pack_bytes;
    }
    const size_t gu_out_b = align256(static_cast<size_t>(n_slots) * static_cast<size_t>(gu_rows) * elem_b);
    const size_t dn_out_b = align256(static_cast<size_t>(n_slots) * static_cast<size_t>(hidden) * elem_b);
    const size_t xq_sorted_b = align256(static_cast<size_t>(n_slots) * static_cast<size_t>(hidden));
    const size_t xs_sorted_b = align256(static_cast<size_t>(n_slots) * x_ngrp * sizeof(float));
    const size_t xq_raw_b = static_cast<size_t>(T) * static_cast<size_t>(hidden);
    const size_t pre_gather_b = (T > 8 && xq_raw_b > (size_t{24} << 20)) ? (xq_sorted_b + xs_sorted_b) : 0u;
    const size_t union_b = std::max(dn_out_b, gu_out_b + pre_gather_b);
    void* gu_out = p;
    void* dn_out = p;
    p += union_b;
    auto* h_q = reinterpret_cast<int8_t*>(p);
    p += align256(static_cast<size_t>(n_slots) * static_cast<size_t>(inter));
    auto* h_s = reinterpret_cast<float*>(p);
    p += align256(static_cast<size_t>(n_slots) * h_ngrp * sizeof(float));

    // For small decode / speculative verify windows (T <= 8), average hits per expert on high-expert-count MoE
    // are < 1, so direct Split-K GEMV avoids the 4-kernel CSR build + per-bucket run-map overhead.
    const bool use_direct = (T <= 8);
    if (use_direct) {
        MoeDirectRoute r_gu{expert_ids, T, top_k, false, false};
        MoeDirectRoute r_dn{expert_ids, T, top_k, true, false};
        auto& dq = queue_for(stream);
        const sycl::device& dev = dq.get_device();
        const DirectMultiDispatchPlan plan = compute_direct_multi_dispatch_plan(
            dev, gu_buckets, n_gu, dn_buckets, n_dn, T, top_k, live_res_slot != nullptr);
        const bool is_hip = plan.is_hip;
        const bool is_intel = plan.is_intel;
        const int multi_mode = plan.multi_mode;
        const int dedup_mode = plan.dedup_mode;
        const bool dedup_allowed = plan.dedup_allowed;
        const bool gu_can_multi = plan.gu_can_multi;
        const bool dn_multi_single = plan.dn_multi_single;
        const DirectGroupSplit& dn_split = plan.dn_split;
        const bool dn_multi_split = plan.dn_multi_split;
        const bool want_per_bucket_dedup = plan.want_per_bucket_dedup;
        const bool fuse_w2_single = plan.fuse_w2_single;
        const bool fuse_w2_multi = plan.fuse_w2_multi;
        const bool fuse_w2 = plan.fuse_w2;

        MoeBucketLiveDev pack_buckets[kMaxPackBuckets]{};
        int gu_pack_idx[kMaxPackBuckets];
        int dn_pack_idx[kMaxPackBuckets];
        for (int i = 0; i < kMaxPackBuckets; ++i) {
            gu_pack_idx[i] = -1;
            dn_pack_idx[i] = -1;
        }
        int n_pack_buckets = 0;
        bool any_dedup_bucket = false;
        bool all_dedup_packed = true;
        bool gu_took_invalid = false;
        for (int b = 0; b < n_gu; ++b) {
            if (is_dedup_bucket(gu_buckets[b])) {
                any_dedup_bucket = true;
                if (n_pack_buckets < kMaxPackBuckets && b < kMaxPackBuckets) {
                    pack_buckets[n_pack_buckets] = make_bucket_live_dev(gu_buckets[b], !gu_took_invalid);
                    gu_pack_idx[b] = n_pack_buckets++;
                    gu_took_invalid = true;
                } else {
                    all_dedup_packed = false;
                }
            }
        }
        bool dn_took_invalid = false;
        if (!fuse_w2) {
            for (int b = 0; b < n_dn; ++b) {
                if (is_dedup_bucket(dn_buckets[b])) {
                    any_dedup_bucket = true;
                    if (n_pack_buckets < kMaxPackBuckets && b < kMaxPackBuckets) {
                        pack_buckets[n_pack_buckets] = make_bucket_live_dev(dn_buckets[b], !dn_took_invalid);
                        dn_pack_idx[b] = n_pack_buckets++;
                        dn_took_invalid = true;
                    } else {
                        all_dedup_packed = false;
                    }
                }
            }
        }
        auto* dedup_scr = reinterpret_cast<uint8_t*>(sorted_slots);
        const size_t dedup_avail = static_cast<size_t>(static_cast<uint8_t*>(gu_out) - dedup_scr);
        const size_t dedup_hdr = align256(static_cast<size_t>(kMaxPackBuckets) * sizeof(uint32_t));
        const size_t dedup_need_1 = dedup_hdr + align256(static_cast<size_t>(n_slots) * sizeof(MoeDedupEntry));
        const size_t dedup_need_b =
            dedup_hdr +
            align256(static_cast<size_t>(n_pack_buckets) * static_cast<size_t>(n_slots) * sizeof(MoeDedupEntry));

        const int multi_dedup_kcap = plan.multi_dedup_kcap;
        const bool has_pre_dedup =
            (pre_dedup_n != nullptr && pre_dedup_entries != nullptr && pre_dedup_kcap == multi_dedup_kcap);
        const bool use_multi_dedup_gu = plan.want_multi_dedup_gu && (has_pre_dedup || dedup_need_1 <= dedup_avail);
        const bool use_multi_dedup_dn = plan.want_multi_dedup_dn && (has_pre_dedup || dedup_need_1 <= dedup_avail);
        const bool use_multi_dedup = use_multi_dedup_gu || use_multi_dedup_dn;

        const bool all_gu_dedup = [&] {
            for (int b = 0; b < n_gu; ++b) {
                if (!is_dedup_bucket(gu_buckets[b])) return false;
            }
            return true;
        }();
        const bool prefer_multi_over_partial_dedup = !all_gu_dedup && gu_can_multi && (dedup_mode < 0);
        const bool use_dedup =
            !use_multi_dedup &&
            (want_per_bucket_dedup ||
             (dedup_allowed && is_hip && any_dedup_bucket && !prefer_multi_over_partial_dedup)) &&
            any_dedup_bucket && (dedup_need_1 <= dedup_avail);
        const bool use_bucket_pack =
            use_dedup && all_dedup_packed && (n_gu > 1 || (!fuse_w2 && n_dn > 1)) && (n_pack_buckets > 0) &&
            (dedup_need_b <= dedup_avail);
        auto* d_n_entries = reinterpret_cast<uint32_t*>(dedup_scr);
        auto* dedup_entries = reinterpret_cast<MoeDedupEntry*>(dedup_scr + dedup_hdr);
        const int bucket_dedup_kcap = plan.bucket_dedup_kcap;
        const uint32_t* multi_d_n_entries = (use_multi_dedup && has_pre_dedup) ? pre_dedup_n : d_n_entries;
        const MoeDedupEntry* multi_dedup_entries =
            (use_multi_dedup && has_pre_dedup) ? reinterpret_cast<const MoeDedupEntry*>(pre_dedup_entries)
                                               : dedup_entries;
        if (use_multi_dedup && !has_pre_dedup) {
            const sycl::event pev =
                (multi_dedup_kcap == 8)
                    ? submit_direct_pack_unique<8>(dq, expert_ids, d_n_entries, dedup_entries,
                                                   static_cast<uint32_t>(n_slots), static_cast<uint32_t>(n_expert))
                    : ((multi_dedup_kcap == 4)
                           ? submit_direct_pack_unique<4>(dq, expert_ids, d_n_entries, dedup_entries,
                                                          static_cast<uint32_t>(n_slots),
                                                          static_cast<uint32_t>(n_expert))
                           : submit_direct_pack_unique<2>(dq, expert_ids, d_n_entries, dedup_entries,
                                                          static_cast<uint32_t>(n_slots),
                                                          static_cast<uint32_t>(n_expert)));
            finish_launch(stream, pev, "iqr_moe_direct_pack_unique");
        } else if (use_dedup) {
            sycl::event pev;
            if (use_bucket_pack) {
                pev = (bucket_dedup_kcap == 4)
                          ? submit_direct_pack_buckets<4>(
                                dq, expert_ids, d_n_entries, dedup_entries, static_cast<uint32_t>(n_slots),
                                static_cast<uint32_t>(n_expert), static_cast<uint32_t>(n_pack_buckets),
                                static_cast<uint32_t>(n_slots), pack_buckets)
                          : submit_direct_pack_buckets<2>(
                                dq, expert_ids, d_n_entries, dedup_entries, static_cast<uint32_t>(n_slots),
                                static_cast<uint32_t>(n_expert), static_cast<uint32_t>(n_pack_buckets),
                                static_cast<uint32_t>(n_slots), pack_buckets);
            } else {
                pev = (bucket_dedup_kcap == 4)
                          ? submit_direct_pack_unique<4>(dq, expert_ids, d_n_entries, dedup_entries,
                                                         static_cast<uint32_t>(n_slots),
                                                         static_cast<uint32_t>(n_expert))
                          : submit_direct_pack_unique<2>(dq, expert_ids, d_n_entries, dedup_entries,
                                                         static_cast<uint32_t>(n_slots),
                                                         static_cast<uint32_t>(n_expert));
            }
            finish_launch(stream, pev, "iqr_moe_direct_pack_unique");
        }
        auto run_direct_bucket = [&](const MoeExpertWeights& bw, int pack_slot, const int8_t* bxq, const float* bxs,
                                     const MoeDirectRoute& rt_cfg, float* yf, uint16_t* yb, int64_t ldy) {
            if (use_dedup && is_dedup_mad(bw)) {
                const uint32_t* cnt_ptr = (use_bucket_pack && pack_slot >= 0) ? (d_n_entries + pack_slot) : d_n_entries;
                const MoeDedupEntry* ent_ptr =
                    (use_bucket_pack && pack_slot >= 0)
                        ? (dedup_entries + static_cast<size_t>(pack_slot) * static_cast<size_t>(n_slots))
                        : dedup_entries;
                if (bucket_dedup_kcap == 4) {
                    launch_moe_direct_mad_dedup_impl<4>(bw, bxq, bxs, rt_cfg, cnt_ptr, ent_ptr, yf, yb, ldy, stream);
                } else {
                    launch_moe_direct_mad_dedup_impl<2>(bw, bxq, bxs, rt_cfg, cnt_ptr, ent_ptr, yf, yb, ldy, stream);
                }
            } else if (use_dedup && is_dedup_madg(bw)) {
                const uint32_t* cnt_ptr = (use_bucket_pack && pack_slot >= 0) ? (d_n_entries + pack_slot) : d_n_entries;
                const MoeDedupEntry* ent_ptr =
                    (use_bucket_pack && pack_slot >= 0)
                        ? (dedup_entries + static_cast<size_t>(pack_slot) * static_cast<size_t>(n_slots))
                        : dedup_entries;
                if (bucket_dedup_kcap == 4) {
                    launch_moe_direct_madg_dedup_impl<4>(bw, bxq, bxs, rt_cfg, cnt_ptr, ent_ptr, yf, yb, ldy, stream);
                } else {
                    launch_moe_direct_madg_dedup_impl<2>(bw, bxq, bxs, rt_cfg, cnt_ptr, ent_ptr, yf, yb, ldy, stream);
                }
            } else {
                launch_moe_direct_impl(bw, bxq, bxs, rt_cfg, yf, yb, ldy, stream);
            }
        };
        auto run_multi_dedup = [&](const MoeExpertWeights* bks, int nb, const int8_t* bxq, const float* bxs,
                                   const MoeDirectRoute& rt_cfg, float* yf, uint16_t* yb, int64_t ldy) {
            if (multi_dedup_kcap == 8) {
                launch_moe_esimd_dedup8_impl(bks, nb, bxq, bxs, rt_cfg, multi_d_n_entries, multi_dedup_entries, yf, yb,
                                             ldy, stream);
            } else if (multi_dedup_kcap == 4) {
                launch_moe_direct_multi_dedup_impl<4>(bks, nb, bxq, bxs, rt_cfg, multi_d_n_entries,
                                                      multi_dedup_entries, yf, yb, ldy, stream);
            } else {
                launch_moe_direct_multi_dedup_impl<2>(bks, nb, bxq, bxs, rt_cfg, multi_d_n_entries,
                                                      multi_dedup_entries, yf, yb, ldy, stream);
            }
        };

        const bool use_direct_multi_gu = !use_multi_dedup_gu && !use_dedup && gu_can_multi;
        DirectGroupSplit gu_split{};
        const bool use_direct_split_gu =
            !use_multi_dedup_gu && !use_dedup && !use_direct_multi_gu &&
            build_direct_group_split(gu_buckets, n_gu, multi_mode, is_hip, is_intel, gu_split);
        const bool use_direct_multi_dn =
            !use_multi_dedup_dn && !use_dedup && !fuse_w2 && (n_dn >= 2) && dn_multi_single;
        const bool use_direct_split_dn =
            !use_multi_dedup_dn && !use_dedup && !fuse_w2 && !use_direct_multi_dn && dn_multi_split;

        auto launch_direct_split_groups = [&](const DirectGroupSplit& sp, const int8_t* bxq, const float* bxs,
                                              const MoeDirectRoute& rt_cfg, float* yf, uint16_t* yb, int64_t ldy) {
            for (int gi = 0; gi < sp.n_groups; ++gi) {
                if (sp.cnt[gi] >= 2) {
                    launch_moe_direct_multi_impl(sp.g[gi], sp.cnt[gi], bxq, bxs, rt_cfg, yf, yb, ldy, stream);
                } else {
                    launch_moe_direct_impl(sp.g[gi][0], bxq, bxs, rt_cfg, yf, yb, ldy, stream);
                }
            }
        };
        auto launch_fuse_w2_groups = [&](auto bf16_tag) {
            constexpr bool kBf16 = decltype(bf16_tag)::value;
            if (!dn_multi_split) {
                launch_moe_direct_multi_fused_combine_impl<kBf16>(dn_buckets, n_dn, h_q, h_s, expert_ids, router_w, T,
                                                                  top_k, shared, shared_gate, out, ld_out, add_out,
                                                                  stream);
                return;
            }
            for (int gi = 0; gi < dn_split.n_groups; ++gi) {
                const bool first = (gi == 0);
                const void* sh_p = first ? shared : nullptr;
                const float* sg_p = first ? shared_gate : nullptr;
                const bool add_g = first ? add_out : true;
                if (dn_split.cnt[gi] == 1 && dn_split.g[gi][0].mat.form.kind == Kind::TrellisMad &&
                    dn_split.g[gi][0].mat.form.bits >= 2 && dn_split.g[gi][0].mat.form.bits <= 7) {
                    launch_moe_direct_fused_combine_impl<kBf16>(dn_split.g[gi][0], h_q, h_s, expert_ids, router_w, T,
                                                                top_k, sh_p, sg_p, out, ld_out, add_g, stream);
                } else {
                    launch_moe_direct_multi_fused_combine_impl<kBf16>(dn_split.g[gi], dn_split.cnt[gi], h_q, h_s,
                                                                      expert_ids, router_w, T, top_k, sh_p, sg_p, out,
                                                                      ld_out, add_g, stream);
                }
            }
        };

        if constexpr (BF16_IO) {
            if (use_multi_dedup_gu) {
                run_multi_dedup(gu_buckets, n_gu, xq, xs, r_gu, nullptr, static_cast<uint16_t*>(gu_out), gu_rows);
            } else if (use_direct_multi_gu) {
                launch_moe_direct_multi_impl(gu_buckets, n_gu, xq, xs, r_gu, nullptr, static_cast<uint16_t*>(gu_out),
                                             gu_rows, stream);
            } else if (use_direct_split_gu) {
                launch_direct_split_groups(gu_split, xq, xs, r_gu, nullptr, static_cast<uint16_t*>(gu_out), gu_rows);
            } else {
                for (int b = 0; b < n_gu; ++b) {
                    const int ps = (b < kMaxPackBuckets) ? gu_pack_idx[b] : -1;
                    run_direct_bucket(gu_buckets[b], ps, xq, xs, r_gu, nullptr, static_cast<uint16_t*>(gu_out),
                                      gu_rows);
                }
            }
            if (dn.mat.form.is_mix_v2()) {
                launch_moe_act_had_quant_v2_impl<true>(gu_out, gu_rows, n_slots, inter, act, dn.mat.form.fwht_block,
                                                       dn.xform_smooth_inv, dn.xform_sign, h_q, h_s, stream, expert_ids,
                                                       n_expert, gu_live, gu_fb);
            } else {
                launch_moe_act_had_quant_impl<true>(gu_out, gu_rows, n_slots, inter, act, dn.mat.form.rotated, h_sm,
                                                    h_q, h_s, stream, expert_ids, n_expert, gu_live, gu_fb);
            }
            if (fuse_w2_single) {
                join_shared();
                launch_moe_direct_fused_combine_impl<true>(dn, h_q, h_s, expert_ids, router_w, T, top_k, shared,
                                                           shared_gate, out, ld_out, add_out, stream);
            } else if (fuse_w2_multi) {
                join_shared();
                launch_fuse_w2_groups(std::true_type{});
            } else {
                if (use_multi_dedup_dn) {
                    run_multi_dedup(dn_buckets, n_dn, h_q, h_s, r_dn, nullptr, static_cast<uint16_t*>(dn_out), hidden);
                } else if (use_direct_multi_dn) {
                    launch_moe_direct_multi_impl(dn_buckets, n_dn, h_q, h_s, r_dn, nullptr,
                                                 static_cast<uint16_t*>(dn_out), hidden, stream);
                } else if (use_direct_split_dn) {
                    launch_direct_split_groups(dn_split, h_q, h_s, r_dn, nullptr, static_cast<uint16_t*>(dn_out),
                                               hidden);
                } else {
                    for (int b = 0; b < n_dn; ++b) {
                        const int ps = (b < kMaxPackBuckets) ? dn_pack_idx[b] : -1;
                        run_direct_bucket(dn_buckets[b], ps, h_q, h_s, r_dn, nullptr, static_cast<uint16_t*>(dn_out),
                                          hidden);
                    }
                }
                join_shared();
                launch_moe_combine_impl<true, true>(dn_out, hidden, expert_ids, router_w, T, top_k, hidden, out, ld_out,
                                                    stream, nullptr, shared, shared_gate, add_out, n_expert, dn_live,
                                                    dn_fb);
            }
        } else {
            if (use_multi_dedup_gu) {
                run_multi_dedup(gu_buckets, n_gu, xq, xs, r_gu, static_cast<float*>(gu_out), nullptr, gu_rows);
            } else if (use_direct_multi_gu) {
                launch_moe_direct_multi_impl(gu_buckets, n_gu, xq, xs, r_gu, static_cast<float*>(gu_out), nullptr,
                                             gu_rows, stream);
            } else if (use_direct_split_gu) {
                launch_direct_split_groups(gu_split, xq, xs, r_gu, static_cast<float*>(gu_out), nullptr, gu_rows);
            } else {
                for (int b = 0; b < n_gu; ++b) {
                    const int ps = (b < kMaxPackBuckets) ? gu_pack_idx[b] : -1;
                    run_direct_bucket(gu_buckets[b], ps, xq, xs, r_gu, static_cast<float*>(gu_out), nullptr, gu_rows);
                }
            }
            if (dn.mat.form.is_mix_v2()) {
                launch_moe_act_had_quant_v2_impl<false>(gu_out, gu_rows, n_slots, inter, act, dn.mat.form.fwht_block,
                                                        dn.xform_smooth_inv, dn.xform_sign, h_q, h_s, stream,
                                                        expert_ids, n_expert, gu_live, gu_fb);
            } else {
                launch_moe_act_had_quant_impl<false>(gu_out, gu_rows, n_slots, inter, act, dn.mat.form.rotated, h_sm,
                                                     h_q, h_s, stream, expert_ids, n_expert, gu_live, gu_fb);
            }
            if (fuse_w2_single) {
                join_shared();
                launch_moe_direct_fused_combine_impl<false>(dn, h_q, h_s, expert_ids, router_w, T, top_k, shared,
                                                            shared_gate, out, ld_out, add_out, stream);
            } else if (fuse_w2_multi) {
                join_shared();
                launch_fuse_w2_groups(std::false_type{});
            } else {
                if (use_multi_dedup_dn) {
                    run_multi_dedup(dn_buckets, n_dn, h_q, h_s, r_dn, static_cast<float*>(dn_out), nullptr, hidden);
                } else if (use_direct_multi_dn) {
                    launch_moe_direct_multi_impl(dn_buckets, n_dn, h_q, h_s, r_dn, static_cast<float*>(dn_out), nullptr,
                                                 hidden, stream);
                } else if (use_direct_split_dn) {
                    launch_direct_split_groups(dn_split, h_q, h_s, r_dn, static_cast<float*>(dn_out), nullptr, hidden);
                } else {
                    for (int b = 0; b < n_dn; ++b) {
                        const int ps = (b < kMaxPackBuckets) ? dn_pack_idx[b] : -1;
                        run_direct_bucket(dn_buckets[b], ps, h_q, h_s, r_dn, static_cast<float*>(dn_out), nullptr,
                                          hidden);
                    }
                }
                join_shared();
                launch_moe_combine_impl<false, false>(dn_out, hidden, expert_ids, router_w, T, top_k, hidden, out,
                                                      ld_out, stream, nullptr, shared, shared_gate, add_out, n_expert,
                                                      dn_live, dn_fb);
            }
        }
        return;
    }

    auto& q = queue_for(stream);
    {
        const bool use_small_csr = (n_expert > 0 && n_expert <= 512 && n_slots > 0 && n_slots <= 256);
        if (use_small_csr) {
            auto launch_small_csr = [&](auto nw_tag) {
                constexpr int kNw = decltype(nw_tag)::value;
                using K_t = MoeSmallBatchCsrKernel<kNw>;
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<uint32_t, 1> s_bm(
                        sycl::range<1>(static_cast<size_t>(n_expert) * static_cast<size_t>(kNw)), h);
                    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_t::kWg), static_cast<size_t>(K_t::kWg)),
                                   K_t{expert_ids, expert_off, sorted_slots, slot_map, row_expert, n_slots, n_expert,
                                       s_bm});
                });
            };
            if (n_slots <= 128) launch_small_csr(std::integral_constant<int, 4>{});
            else launch_small_csr(std::integral_constant<int, 8>{});
        } else {
            const size_t z_g = (static_cast<size_t>(n_expert + 1) + 255u) / 256u;
            q.parallel_for(sycl::nd_range<1>(z_g * 256u, 256u), MoeCsrZeroKernel{expert_off, cursor, n_expert});
            const bool use_slm_csr = (n_expert > 0 && n_expert <= 1024 && n_slots >= 2048);
            if (use_slm_csr) {
                constexpr size_t kBlk =
                    static_cast<size_t>(MoeCsrCountSlmKernel::kWg) * static_cast<size_t>(MoeCsrCountSlmKernel::kStep);
                const size_t n_wg = (static_cast<size_t>(n_slots) + kBlk - 1u) / kBlk;
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<int32_t, 1> s_cnt(sycl::range<1>(static_cast<size_t>(n_expert)), h);
                    h.parallel_for(sycl::nd_range<1>(n_wg * MoeCsrCountSlmKernel::kWg, MoeCsrCountSlmKernel::kWg),
                                   MoeCsrCountSlmKernel{expert_ids, expert_off, n_slots, n_expert, s_cnt});
                });
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<int32_t, 1> s_buf(sycl::range<1>(1u), h);
                    h.parallel_for(sycl::nd_range<1>(MoeCsrScanKernel::kWg, MoeCsrScanKernel::kWg),
                                   MoeCsrScanKernel{expert_off, cursor, n_expert, s_buf});
                });
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<int32_t, 1> s_cnt(sycl::range<1>(static_cast<size_t>(n_expert)), h);
                    h.parallel_for(sycl::nd_range<1>(n_wg * MoeCsrScatterSlmKernel::kWg, MoeCsrScatterSlmKernel::kWg),
                                   MoeCsrScatterSlmKernel{expert_ids, expert_off, cursor, sorted_slots, slot_map,
                                                          row_expert, n_slots, n_expert, s_cnt});
                });
            } else {
                const size_t c_g = (static_cast<size_t>(n_slots) + 255u) / 256u;
                q.parallel_for(sycl::nd_range<1>(c_g * 256u, 256u),
                               MoeCsrCountKernel{expert_ids, expert_off, n_slots, n_expert});
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<int32_t, 1> s_buf(sycl::range<1>(1u), h);
                    h.parallel_for(sycl::nd_range<1>(MoeCsrScanKernel::kWg, MoeCsrScanKernel::kWg),
                                   MoeCsrScanKernel{expert_off, cursor, n_expert, s_buf});
                });
                q.parallel_for(sycl::nd_range<1>(c_g * 256u, 256u),
                               MoeCsrScatterKernel{expert_ids, expert_off, cursor, sorted_slots, slot_map, row_expert,
                                                   n_slots, n_expert});
            }
        }
    }

    // Prefill intermediates (gu_out and dn_out) always store BF16 to halve VRAM write/read bandwidth regardless of
    // whether external x/out/shared are FP32 or BF16. When all GU buckets qualify for the fused ESIMD SwiGLU+FWHT128
    // epilogue kernel, skip gu_out and MoeActHadQuantGroupKernel entirely and emit (h_q, h_s) directly.
    const bool dn_is_v2 = dn.mat.form.is_mix_v2();
    const bool allow_gu_fuse =
        !dn_is_v2 || (dn.mat.form.fwht_block == 0 || dn.mat.form.fwht_block == kBlockK);
    const bool allow_gu_swiglu_only =
        dn_is_v2 && (dn.mat.form.fwht_block == 256 || dn.mat.form.fwht_block == 512) &&
        (gu_live == nullptr && gu_fb == nullptr);
    const bool fuse_act_rot = dn_is_v2 ? (dn.mat.form.fwht_block == kBlockK) : dn.mat.form.rotated;
    const float* fuse_sm = (dn_is_v2 && fuse_act_rot) ? dn.xform_smooth_inv : nullptr;
    const uint8_t* fuse_sg = (dn_is_v2 && fuse_act_rot) ? dn.xform_sign : nullptr;
    const float fuse_sc = (dn_is_v2 && fuse_act_rot) ? (1.0f / std::sqrt(static_cast<float>(kBlockK))) : 1.0f;
    size_t gu_w8_bytes = 0u;
    int8_t* gu_w8_buf = nullptr;
    const bool use_gu_esimd_1stage =
        allow_gu_fuse && can_fuse_moe_gu_act_esimd(q, gu_buckets, n_gu, n_slots, inter, act, h_sm, h_q);
    if (!use_gu_esimd_1stage && (allow_gu_fuse || allow_gu_swiglu_only) &&
        can_fuse_moe_gu_act_esimd_2stage(q, gu_buckets, n_gu, n_slots, inter, act, h_sm, h_q, gu_w8_bytes)) {
        gu_w8_buf = acquire_moe_i8_scratch(q, stream, gu_w8_bytes);
    }
    const bool gu_uses_esimd = use_gu_esimd_1stage || (gu_w8_buf != nullptr);
    // Avoid pre-gathering activations when the ungathered [T, hidden] table fits in L2 (<= 24 MiB) or when GU runs on
    // the ESIMD XMX kernel, which already issues contiguous 128B row block_loads per token directly from xq. Pre-gathering
    // expands [T, hidden] top_k-fold (e.g. 64 MiB -> 512 MiB at T=32768, K=8), paying an extra gather pass AND thrashing
    // L2 across all N-tiles of gate/up.
    const bool pre_gather_gu = (T > 8) && !gu_uses_esimd && (xq_raw_b > (size_t{24} << 20)) &&
                               (gu_out_b + xq_sorted_b + xs_sorted_b <= union_b) &&
                               ((reinterpret_cast<uintptr_t>(xq) & 15u) == 0u) && ((hidden & 15) == 0);
    const int8_t* gu_xq = xq;
    const float* gu_xs = xs;
    if (pre_gather_gu) {
        auto* pre_base = static_cast<uint8_t*>(dn_out) + gu_out_b;
        auto* xq_sorted = reinterpret_cast<int8_t*>(pre_base);
        auto* xs_sorted = reinterpret_cast<float*>(pre_base + xq_sorted_b);
        q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_slots) * MoeGatherActKernel::kWg, MoeGatherActKernel::kWg),
            MoeGatherActKernel{xq, xs, sorted_slots, xq_sorted, xs_sorted, static_cast<uint32_t>(hidden),
                               static_cast<uint32_t>(x_ngrp), static_cast<uint32_t>(top_k)});
        gu_xq = xq_sorted;
        gu_xs = xs_sorted;
    }

    MoeSortedRoute r_gu{sorted_slots, expert_off, n_slots, top_k, top_k, pre_gather_gu, false};
    MoeSortedRoute r_dn{sorted_slots, expert_off, n_slots, top_k, top_k, true, false};
    if (use_gu_esimd_1stage) {
        for (int b = 0; b < n_gu; ++b) {
            launch_moe_gu_act_esimd_bucket(q, gu_buckets[b], gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s,
                                           run_map_scr, fuse_sm, fuse_sg, fuse_sc, dn_is_v2);
        }
    } else if (gu_w8_buf != nullptr) {
        uint16_t* const act_bf16 = allow_gu_fuse ? nullptr : static_cast<uint16_t*>(gu_out);
        MoeExpertWeights unified_gu{};
        if (try_unify_moe_buckets_i8(q, stream, gu_buckets, n_gu, expert_off, n_slots, true, unified_gu)) {
            launch_moe_gu_act_esimd_bucket(q, unified_gu, gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s,
                                           run_map_scr, fuse_sm, fuse_sg, fuse_sc, dn_is_v2, nullptr, act_bf16);
        } else {
            for (int b = 0; b < n_gu; ++b) {
                launch_moe_gu_act_esimd_bucket(q, gu_buckets[b], gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s,
                                               run_map_scr, fuse_sm, fuse_sg, fuse_sc, dn_is_v2, gu_w8_buf, act_bf16);
            }
        }
        if (act_bf16 != nullptr) {
            had_quant_act_v2_i8_bf16(act_bf16, inter, n_slots, inter, dn.mat.form.fwht_block, dn.xform_smooth_inv,
                                     dn.xform_sign, h_q, h_s, stream);
        }
    } else if ((allow_gu_fuse || allow_gu_swiglu_only) &&
               can_fuse_moe_gu_act_wmma(q, gu_buckets, n_gu, n_slots, inter, act, h_sm, h_q)) {
        uint16_t* const act_bf16 = allow_gu_fuse ? nullptr : static_cast<uint16_t*>(gu_out);
        MoeExpertWeights unified_gu{};
        if (try_unify_moe_buckets_i8(q, stream, gu_buckets, n_gu, expert_off, n_slots, true, unified_gu)) {
            launch_moe_gu_act_wmma_bucket(q, unified_gu, gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s,
                                          run_map_scr, fuse_sm, fuse_sg, fuse_sc, dn_is_v2, act_bf16);
        } else {
            for (int b = 0; b < n_gu; ++b) {
                launch_moe_gu_act_wmma_bucket(q, gu_buckets[b], gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s,
                                              run_map_scr, fuse_sm, fuse_sg, fuse_sc, dn_is_v2, act_bf16);
            }
        }
        if (act_bf16 != nullptr) {
            had_quant_act_v2_i8_bf16(act_bf16, inter, n_slots, inter, dn.mat.form.fwht_block, dn.xform_smooth_inv,
                                     dn.xform_sign, h_q, h_s, stream);
        }
    } else if ((allow_gu_fuse || allow_gu_swiglu_only) &&
               can_fuse_moe_gu_act_nv(q, gu_buckets, n_gu, n_slots, inter, act, h_sm, h_q) &&
               ((reinterpret_cast<uintptr_t>(gu_xq) & 15u) == 0u)) {
        uint16_t* const act_bf16 = allow_gu_fuse ? nullptr : static_cast<uint16_t*>(gu_out);
        MoeExpertWeights unified_gu{};
        if (try_unify_moe_buckets_i8(q, stream, gu_buckets, n_gu, expert_off, n_slots, true, unified_gu)) {
            launch_moe_gu_act_nv_bucket(q, unified_gu, gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s, run_map_scr,
                                        fuse_sm, fuse_sg, fuse_sc, dn_is_v2, act_bf16);
        } else {
            for (int b = 0; b < n_gu; ++b) {
                launch_moe_gu_act_nv_bucket(q, gu_buckets[b], gu_xq, gu_xs, r_gu, inter, fuse_act_rot, h_q, h_s,
                                            run_map_scr, fuse_sm, fuse_sg, fuse_sc, dn_is_v2, act_bf16);
            }
        }
        if (act_bf16 != nullptr) {
            had_quant_act_v2_i8_bf16(act_bf16, inter, n_slots, inter, dn.mat.form.fwht_block, dn.xform_smooth_inv,
                                     dn.xform_sign, h_q, h_s, stream);
        }
    } else {
        MoeExpertWeights unified_gu{};
        if (try_unify_moe_buckets_i8(q, stream, gu_buckets, n_gu, expert_off, n_slots, true, unified_gu)) {
            launch_moe_sorted_impl(unified_gu, gu_xq, gu_xs, r_gu, nullptr, static_cast<uint16_t*>(gu_out), gu_rows,
                                   run_map_scr, stream);
        } else {
            for (int b = 0; b < n_gu; ++b) {
                launch_moe_sorted_impl(gu_buckets[b], gu_xq, gu_xs, r_gu, nullptr, static_cast<uint16_t*>(gu_out),
                                       gu_rows, run_map_scr, stream);
            }
        }
        if (dn.mat.form.is_mix_v2()) {
            launch_moe_act_had_quant_v2_impl<true>(gu_out, gu_rows, n_slots, inter, act, dn.mat.form.fwht_block,
                                                   dn.xform_smooth_inv, dn.xform_sign, h_q, h_s, stream, row_expert,
                                                   n_expert, gu_live, gu_fb);
        } else {
            launch_moe_act_had_quant_impl<true>(gu_out, gu_rows, n_slots, inter, act, dn.mat.form.rotated, h_sm, h_q,
                                                h_s, stream, row_expert, n_expert, gu_live, gu_fb);
        }
    }
    MoeExpertWeights unified_dn{};
    if (try_unify_moe_buckets_i8(q, stream, dn_buckets, n_dn, expert_off, n_slots, false, unified_dn)) {
        launch_moe_sorted_impl(unified_dn, h_q, h_s, r_dn, nullptr, static_cast<uint16_t*>(dn_out), hidden,
                               run_map_scr, stream);
    } else {
        for (int b = 0; b < n_dn; ++b) {
            launch_moe_sorted_impl(dn_buckets[b], h_q, h_s, r_dn, nullptr, static_cast<uint16_t*>(dn_out), hidden,
                                   run_map_scr, stream);
        }
    }
    join_shared();
    if (deferred_out != nullptr && !add_out && dn_live == nullptr) {
        deferred_out->dm_bf16 = static_cast<const uint16_t*>(dn_out);
        deferred_out->slot_map = slot_map;
        return;
    }
    launch_moe_combine_impl<true, BF16_IO>(dn_out, hidden, expert_ids, router_w, T, top_k, hidden, out, ld_out, stream,
                                           slot_map, shared, shared_gate, add_out, n_expert, dn_live, dn_fb);
}

template<bool BF16_IO>
void launch_moe_ffn_from_i8_impl(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq,
                                 const float* xs, const int32_t* expert_ids, const float* router_w, int T, int top_k,
                                 const MoeActParams& act, void* out, int64_t ld_out, void* scratch, void* stream,
                                 const void* shared, const float* shared_gate, bool add_out) {
    launch_moe_ffn_from_i8_multi_impl<BF16_IO>(&gu, 1, &dn, 1, xq, xs, expert_ids, router_w, T, top_k, act, out, ld_out,
                                               scratch, stream, shared, shared_gate, add_out, nullptr, nullptr);
}

template<bool BF16_IO>
void launch_moe_ffn_multi_impl(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets,
                               int n_dn, const void* x, int64_t ldx, const int32_t* expert_ids, const float* router_w,
                               int T, int top_k, const MoeActParams& act, void* out, int64_t ld_out, void* scratch,
                               void* stream, const void* shared, const float* shared_gate, bool add_out,
                               const int32_t* live_res_slot, const uint64_t* live_fallback,
                               MoeDeferredCombine* deferred_out = nullptr, void* shared_join_stream = nullptr,
                               const uint32_t* pre_dedup_n = nullptr, const void* pre_dedup_entries = nullptr,
                               int pre_dedup_kcap = 0) {
    if (!gu_buckets || n_gu <= 0) throw core::DeviceError("iqr::moe_ffn: missing GU buckets");
    const MoeExpertWeights& gu = gu_buckets[0];
    validate_weights(gu, "iqr::moe_ffn(gu)");
    if (!x || !scratch || T <= 0) throw core::DeviceError("iqr::moe_ffn: invalid arguments");
    const int hidden = gu.mat.cols;
    const ActScaleMode sm = act_scale_mode_for(gu.mat.form);
    auto* x_q = static_cast<int8_t*>(scratch);
    auto* x_s = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) +
                                         align256(static_cast<size_t>(T) * static_cast<size_t>(hidden)));
    if (gu.mat.form.is_mix_v2()) {
        if constexpr (BF16_IO) {
            had_quant_act_v2_i8_bf16(static_cast<const uint16_t*>(x), ldx, T, hidden, gu.mat.form.fwht_block,
                                     gu.xform_smooth_inv, gu.xform_sign, x_q, x_s, stream);
        } else {
            had_quant_act_v2_i8(static_cast<const float*>(x), ldx, T, hidden, gu.mat.form.fwht_block,
                                gu.xform_smooth_inv, gu.xform_sign, x_q, x_s, stream);
        }
    } else if (gu.mat.form.rotated) {
        if constexpr (BF16_IO) had_quant_act_i8_bf16(static_cast<const uint16_t*>(x), ldx, T, hidden, x_q, x_s, sm, stream);
        else had_quant_act_i8(static_cast<const float*>(x), ldx, T, hidden, x_q, x_s, sm, stream);
    } else {
        auto& q = queue_for(stream);
        const int sg = pick_fwht_sg(q.get_device());
        const bool g256 = (sm == ActScaleMode::Group256);
        const int64_t ngrp = static_cast<int64_t>(T) * (hidden / (g256 ? 256 : kBlockK));
        auto go = [&](auto sg_tag, auto g256_tag) {
            constexpr int S = decltype(sg_tag)::value;
            constexpr bool G2 = decltype(g256_tag)::value;
            using K_t = PlainQuantGroupKernel<S, BF16_IO, G2>;
            constexpr int64_t per_wg = K_t::kWg / S;
            const size_t groups = static_cast<size_t>((ngrp + per_wg - 1) / per_wg);
            return q.parallel_for(sycl::nd_range<1>(groups * K_t::kWg, K_t::kWg), K_t{x, ldx, x_q, x_s, T, hidden});
        };
        if (sg == 16) {
            (void) (g256 ? go(std::integral_constant<int, 16>{}, std::true_type{})
                         : go(std::integral_constant<int, 16>{}, std::false_type{}));
        } else if (sg == 64) {
            (void) (g256 ? go(std::integral_constant<int, 64>{}, std::true_type{})
                         : go(std::integral_constant<int, 64>{}, std::false_type{}));
        } else {
            (void) (g256 ? go(std::integral_constant<int, 32>{}, std::true_type{})
                         : go(std::integral_constant<int, 32>{}, std::false_type{}));
        }
    }
    launch_moe_ffn_from_i8_multi_impl<BF16_IO>(gu_buckets, n_gu, dn_buckets, n_dn, x_q, x_s, expert_ids, router_w, T,
                                               top_k, act, out, ld_out, scratch, stream, shared, shared_gate, add_out,
                                               live_res_slot, live_fallback, deferred_out, shared_join_stream,
                                               pre_dedup_n, pre_dedup_entries, pre_dedup_kcap);
}

template<bool BF16_IO>
void launch_moe_ffn_impl(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const void* x, int64_t ldx,
                         const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                         void* out, int64_t ld_out, void* scratch, void* stream, const void* shared,
                         const float* shared_gate, bool add_out) {
    launch_moe_ffn_multi_impl<BF16_IO>(&gu, 1, &dn, 1, x, ldx, expert_ids, router_w, T, top_k, act, out, ld_out,
                                       scratch, stream, shared, shared_gate, add_out, nullptr, nullptr);
}

}  // namespace

// ---- Public GPU entry points ----

void moe_gemm_direct(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                     float* y, int64_t ldy, void* stream) {
    launch_moe_direct_impl(w, xq, xs, route, y, nullptr, ldy, stream);
}

void moe_gemm_direct_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                          uint16_t* y, int64_t ldy, void* stream) {
    launch_moe_direct_impl(w, xq, xs, route, nullptr, y, ldy, stream);
}

void moe_gemm_sorted(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                     float* y, int64_t ldy, void* scratch, void* stream) {
    launch_moe_sorted_impl(w, xq, xs, route, y, nullptr, ldy, scratch, stream);
}

void moe_gemm_sorted_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                          uint16_t* y, int64_t ldy, void* scratch, void* stream) {
    launch_moe_sorted_impl(w, xq, xs, route, nullptr, y, ldy, scratch, stream);
}

void moe_gated_had_quant_i8(const float* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                            bool rotated, ActScaleMode scale_mode, int8_t* q, float* s, void* stream,
                            const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                            const uint64_t* fallback_blobs) {
    launch_moe_act_had_quant_impl<false>(gate_up, ld_gu, n_rows, inter, act, rotated, scale_mode, q, s, stream,
                                         row_expert, n_expert, res_slot, fallback_blobs);
}

void moe_gated_had_quant_i8_bf16(const uint16_t* gate_up, int64_t ld_gu, int n_rows, int inter,
                                 const MoeActParams& act, bool rotated, ActScaleMode scale_mode, int8_t* q, float* s,
                                 void* stream, const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                                 const uint64_t* fallback_blobs) {
    launch_moe_act_had_quant_impl<true>(gate_up, ld_gu, n_rows, inter, act, rotated, scale_mode, q, s, stream,
                                        row_expert, n_expert, res_slot, fallback_blobs);
}

void moe_gated_had_quant_v2_i8(const float* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                               int fwht_block, const float* smooth_inv, const uint8_t* sign_u8, int8_t* q, float* s,
                               void* stream, const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                               const uint64_t* fallback_blobs) {
    launch_moe_act_had_quant_v2_impl<false>(gate_up, ld_gu, n_rows, inter, act, fwht_block, smooth_inv, sign_u8, q, s,
                                            stream, row_expert, n_expert, res_slot, fallback_blobs);
}

void moe_gated_had_quant_v2_i8_bf16(const uint16_t* gate_up, int64_t ld_gu, int n_rows, int inter,
                                    const MoeActParams& act, int fwht_block, const float* smooth_inv,
                                    const uint8_t* sign_u8, int8_t* q, float* s, void* stream,
                                    const int32_t* row_expert, int n_expert, const int32_t* res_slot,
                                    const uint64_t* fallback_blobs) {
    launch_moe_act_had_quant_v2_impl<true>(gate_up, ld_gu, n_rows, inter, act, fwht_block, smooth_inv, sign_u8, q, s,
                                           stream, row_expert, n_expert, res_slot, fallback_blobs);
}

void moe_combine(const float* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w, int T,
                 int top_k, int hidden, float* out, int64_t ld_out, void* stream, const int32_t* slot_map,
                 const float* shared, const float* shared_gate, bool add_out, int n_expert, const int32_t* res_slot,
                 const uint64_t* fallback_blobs) {
    launch_moe_combine_impl<false, false>(down_out, ld_down, expert_ids, router_w, T, top_k, hidden, out, ld_out, stream,
                                   slot_map, shared, shared_gate, add_out, n_expert, res_slot, fallback_blobs);
}

void moe_combine_bf16(const uint16_t* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w,
                      int T, int top_k, int hidden, uint16_t* out, int64_t ld_out, void* stream,
                      const int32_t* slot_map, const uint16_t* shared, const float* shared_gate, bool add_out,
                      int n_expert, const int32_t* res_slot, const uint64_t* fallback_blobs) {
    launch_moe_combine_impl<true, true>(down_out, ld_down, expert_ids, router_w, T, top_k, hidden, out, ld_out, stream,
                                  slot_map, shared, shared_gate, add_out, n_expert, res_slot, fallback_blobs);
}

void moe_ffn_from_i8(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                     const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                     float* out, int64_t ld_out, void* scratch, void* stream, const float* shared,
                     const float* shared_gate, bool add_out) {
    launch_moe_ffn_from_i8_impl<false>(gu, dn, xq, xs, expert_ids, router_w, T, top_k, act, out, ld_out, scratch,
                                       stream, shared, shared_gate, add_out);
}

void moe_ffn_from_i8_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                          const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                          uint16_t* out, int64_t ld_out, void* scratch, void* stream, const uint16_t* shared,
                          const float* shared_gate, bool add_out) {
    launch_moe_ffn_from_i8_impl<true>(gu, dn, xq, xs, expert_ids, router_w, T, top_k, act, out, ld_out, scratch, stream,
                                      shared, shared_gate, add_out);
}

void moe_ffn(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const float* x, int64_t ldx,
             const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act, float* out,
             int64_t ld_out, void* scratch, void* stream, const float* shared, const float* shared_gate, bool add_out) {
    launch_moe_ffn_impl<false>(gu, dn, x, ldx, expert_ids, router_w, T, top_k, act, out, ld_out, scratch, stream,
                               shared, shared_gate, add_out);
}

void moe_ffn_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const uint16_t* x, int64_t ldx,
                  const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                  uint16_t* out, int64_t ld_out, void* scratch, void* stream, const uint16_t* shared,
                  const float* shared_gate, bool add_out) {
    launch_moe_ffn_impl<true>(gu, dn, x, ldx, expert_ids, router_w, T, top_k, act, out, ld_out, scratch, stream, shared,
                              shared_gate, add_out);
}

void moe_ffn_from_i8_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                           const int8_t* xq, const float* xs, const int32_t* expert_ids, const float* router_w, int T,
                           int top_k, const MoeActParams& act, float* out, int64_t ld_out, void* scratch, void* stream,
                           const float* shared, const float* shared_gate, bool add_out, const int32_t* live_res_slot,
                           const uint64_t* live_fallback, MoeDeferredCombine* deferred_out,
                           void* shared_join_stream, const uint32_t* pre_dedup_n, const void* pre_dedup_entries,
                           int pre_dedup_kcap) {
    launch_moe_ffn_from_i8_multi_impl<false>(gu_buckets, n_gu, dn_buckets, n_dn, xq, xs, expert_ids, router_w, T, top_k,
                                             act, out, ld_out, scratch, stream, shared, shared_gate, add_out,
                                             live_res_slot, live_fallback, deferred_out, shared_join_stream,
                                             pre_dedup_n, pre_dedup_entries, pre_dedup_kcap);
}

void moe_ffn_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                   const float* x, int64_t ldx, const int32_t* expert_ids, const float* router_w, int T, int top_k,
                   const MoeActParams& act, float* out, int64_t ld_out, void* scratch, void* stream,
                   const float* shared, const float* shared_gate, bool add_out, const int32_t* live_res_slot,
                   const uint64_t* live_fallback, MoeDeferredCombine* deferred_out, void* shared_join_stream,
                   const uint32_t* pre_dedup_n, const void* pre_dedup_entries, int pre_dedup_kcap) {
    launch_moe_ffn_multi_impl<false>(gu_buckets, n_gu, dn_buckets, n_dn, x, ldx, expert_ids, router_w, T, top_k, act,
                                     out, ld_out, scratch, stream, shared, shared_gate, add_out, live_res_slot,
                                     live_fallback, deferred_out, shared_join_stream, pre_dedup_n, pre_dedup_entries,
                                     pre_dedup_kcap);
}

int moe_small_batch_dedup_kcap(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets,
                               int n_dn, int T, int top_k, void* stream, const int32_t* live_res_slot) noexcept {
    if (!gu_buckets || !dn_buckets || n_gu <= 0 || n_dn <= 0 || T < 2 || T > 8 || top_k <= 0) return 0;
    const int n_expert = gu_buckets[0].n_expert;
    const int n_slots = T * top_k;
    if (n_expert <= top_k || n_expert > 512 || n_slots > 128) return 0;
    try {
        auto& dq = queue_for(stream);
        const sycl::device& dev = dq.get_device();
        const int sg = xe::native_sg_16_or_32(dev);
        if ((sg != 16 && sg != 32) || top_k > sg) return 0;
        const DirectMultiDispatchPlan plan = compute_direct_multi_dispatch_plan(
            dev, gu_buckets, n_gu, dn_buckets, n_dn, T, top_k, live_res_slot != nullptr);
        return (plan.want_multi_dedup_gu || plan.want_multi_dedup_dn) ? plan.multi_dedup_kcap : 0;
    } catch (...) {
        return 0;
    }
}

bool moe_route_and_pack_dedup(const float* logits, int32_t* ids, float* weights, uint32_t* d_n_entries,
                              void* dedup_entries, int T, int n_expert, int top_k, int k_cap, void* stream, bool norm,
                              float scale, int ced_native_k, float ced_theta) {
    if (!logits || !ids || !weights || !d_n_entries || !dedup_entries) return false;
    if (T < 2 || top_k < 1 || n_expert <= 0 || n_expert > 512) return false;
    const int n_slots = T * top_k;
    if (n_slots > 128 || (k_cap != 2 && k_cap != 4 && k_cap != 8)) return false;
    const int k_sel = (ced_native_k > top_k) ? ced_native_k : top_k;
    if (k_sel >= n_expert) return false;

    auto& q = queue_for(stream);
    const int sg = xe::native_sg_16_or_32(q.get_device());
    if (sg != 16 && sg != 32) return false;
    if (k_sel > sg || T > (256 / sg)) return false;

    auto* out_entries = reinterpret_cast<MoeDedupEntry*>(dedup_entries);
    auto launch_k = [&](auto npl_tag, auto sg_tag, auto kcap_tag, auto nw_tag) {
        constexpr int kNpl = decltype(npl_tag)::value;
        constexpr int kSg = decltype(sg_tag)::value;
        constexpr int kCap = decltype(kcap_tag)::value;
        constexpr int kNw = decltype(nw_tag)::value;
        using K_t = MoeRouteAndPackDedupKernel<kNpl, kSg, kCap, kNw>;
        const sycl::event ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> s_bm(
                sycl::range<1>(static_cast<size_t>(n_expert + 1) * static_cast<size_t>(kNw)), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K_t::kWg), static_cast<size_t>(K_t::kWg)),
                           K_t{logits, ids, weights, d_n_entries, out_entries, T, n_expert, top_k, norm, scale,
                               ced_native_k, ced_theta, s_bm});
        });
        finish_launch(stream, ev, "iqr_moe_route_and_pack_dedup");
    };
    auto dispatch_kcap_nw = [&](auto npl_tag, auto sg_tag) {
        auto with_nw = [&](auto kcap_tag) {
            if (n_slots <= 64) launch_k(npl_tag, sg_tag, kcap_tag, std::integral_constant<int, 2>{});
            else launch_k(npl_tag, sg_tag, kcap_tag, std::integral_constant<int, 4>{});
        };
        if (k_cap == 8) with_nw(std::integral_constant<int, 8>{});
        else if (k_cap == 4) with_nw(std::integral_constant<int, 4>{});
        else with_nw(std::integral_constant<int, 2>{});
    };

    if (sg == 16) {
        auto sg16 = std::integral_constant<int, 16>{};
        if (n_expert <= 16) dispatch_kcap_nw(std::integral_constant<int, 1>{}, sg16);
        else if (n_expert <= 32) dispatch_kcap_nw(std::integral_constant<int, 2>{}, sg16);
        else if (n_expert <= 64) dispatch_kcap_nw(std::integral_constant<int, 4>{}, sg16);
        else if (n_expert <= 128) dispatch_kcap_nw(std::integral_constant<int, 8>{}, sg16);
        else if (n_expert <= 256) dispatch_kcap_nw(std::integral_constant<int, 16>{}, sg16);
        else dispatch_kcap_nw(std::integral_constant<int, 32>{}, sg16);
    } else {
        auto sg32 = std::integral_constant<int, 32>{};
        if (n_expert <= 32) dispatch_kcap_nw(std::integral_constant<int, 1>{}, sg32);
        else if (n_expert <= 64) dispatch_kcap_nw(std::integral_constant<int, 2>{}, sg32);
        else if (n_expert <= 128) dispatch_kcap_nw(std::integral_constant<int, 4>{}, sg32);
        else if (n_expert <= 256) dispatch_kcap_nw(std::integral_constant<int, 8>{}, sg32);
        else dispatch_kcap_nw(std::integral_constant<int, 16>{}, sg32);
    }
    return true;
}

}  // namespace strata::kernels::iqr
