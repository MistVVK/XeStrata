// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// XeStrata adapted the i4r and i6r rotations for several sub-group sizes and a local memory fallback.
// src/kernels/xe/kv_i4r.cpp - SYCL kernels for the rotated low-bit K/V cache (--kv i4r, i6r), after radiance's
// abi/rad_kv_i4r.h, with configurable Sink-16 support from kusuriya-labs/shelf
// (0a70273cc1c2a86bfe54079f9fde51d755da6916, MIT).
//
// - fwht_i4r: register-resident sub-group signed Sylvester Hadamard transform (adapts to SG16 / SG32 / SG64 from
//   device sub_group_sizes, with an SLM fallback) for head_dim 64, 128 and 256.
// - kv_append_i4r: one 32-lane sub-group per (token, plane, kv_head) row, holding HD/32 contiguous elements per lane,
//   evaluating all 16 clipping scale candidates in f32 with explicit FMAs and xor-butterfly lane reduction, then
//   packing low 4-bit nibbles, high 2-bit pairs (i6r, aligned 32-bit dword per 16-element chunk) and f16 scale (+ 2 B
//   zero padding) into VRAM, host copy and staging pools with zero SLM and zero work-group barriers.
// - kv_gather_i4r_step: dequantizes selected cells into FP16 scratch for the fallback qsa_attend_step path.
#include "strata/kernels/kv_i4r.hpp"
#include "xe_shuffle.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_gpu.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qk_norm_rope.hpp"
#include "hadamard_device.hpp"
#include "kv_i4r_parts.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_kv_i4r
#include "strata/kernels/device_arch_tag.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace strata::kernels {
namespace {

constexpr int WARP = 32;

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }

void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

// ---- Signed Sylvester Hadamard rotation (R = H D / sqrt(HD), R^T = D H / sqrt(HD))

template<int HD, int SG>
struct FwhtI4rSgKernel {
    static constexpr int WG_ITEMS = 128;
    static constexpr int rows_per_group = WG_ITEMS / SG;
    static_assert(WG_ITEMS % SG == 0);
    static_assert(HD >= SG && (HD % SG) == 0);
    float* data;
    float* data1;
    int64_t n_rows;
    float norm;
    bool inverse;

    [[sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
            return;
        } else {
            constexpr int EL = HD / SG;
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0) * rows_per_group + (int64_t) sg.get_group_linear_id();
            const int64_t total_rows = data1 ? n_rows * 2 : n_rows;
            if (r >= total_rows) return;   // uniform across the row's sub-group
            float* row = (r < n_rows) ? (data + r * HD) : (data1 + (r - n_rows) * HD);
            const int lane = (int) sg.get_local_linear_id();
            float reg[EL];
            if (!inverse) {
#pragma unroll
                for (int i = 0; i < EL; ++i) {
                    const int d = i * SG + lane;
                    const float x = row[d];
                    reg[i] = i4r::flip(d) ? -x : x;
                }
            } else {
#pragma unroll
                for (int i = 0; i < EL; ++i) reg[i] = row[i * SG + lane];
            }
            xe::hadamard_sub_group_block<HD, SG>(sg, lane, reg);
            if (!inverse) {
#pragma unroll
                for (int i = 0; i < EL; ++i) row[i * SG + lane] = reg[i] * norm;
            } else {
#pragma unroll
                for (int i = 0; i < EL; ++i) {
                    const int d = i * SG + lane;
                    const float y = reg[i] * norm;
                    row[d] = i4r::flip(d) ? -y : y;
                }
            }
        }
    }
};

template<int HD, int SG>
sycl::event launch_fwht_sg(sycl::queue& q, float* data, float* data1, int64_t n_rows, float norm, bool inverse) {
    using K = FwhtI4rSgKernel<HD, SG>;
    const int64_t total_rows = data1 ? n_rows * 2 : n_rows;
    const size_t groups = (size_t) ((total_rows + K::rows_per_group - 1) / K::rows_per_group);
    return q.parallel_for(sycl::nd_range<1>(groups * (size_t) K::WG_ITEMS, (size_t) K::WG_ITEMS),
                          K{data, data1, n_rows, norm, inverse});
}

template<int HD>
sycl::event launch_fwht_slm(sycl::queue& q, float* data, float* data1, int64_t n_rows, float norm, bool inverse) {
    constexpr int WG = HD < 128 ? HD : 128;
    const int64_t total_rows = data1 ? n_rows * 2 : n_rows;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>(HD), h);
        h.parallel_for(sycl::nd_range<1>((size_t) total_rows * WG, WG), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            const int64_t r = (int64_t) it.get_group(0);
            float* row = (r < n_rows) ? (data + r * HD) : (data1 + (r - n_rows) * HD);
            for (int d = lid; d < HD; d += WG) {
                const float x = row[d];
                buf[d] = (!inverse && i4r::flip(d)) ? -x : x;
            }
            xe::hadamard_block(&buf[0], HD, lid, WG, it.get_group());
            sycl::group_barrier(it.get_group());
            for (int d = lid; d < HD; d += WG) {
                const float y = buf[d] * norm;
                row[d] = (inverse && i4r::flip(d)) ? -y : y;
            }
        });
    });
}

template<int HD>
sycl::event dispatch_fwht(sycl::queue& q, float* data, float* data1, int64_t n_rows, bool inverse) {
    const float norm = 1.0f / std::sqrt((float) HD);
    const int sg = xe::hadamard_sub_group_width(q.get_device(), HD);
    if (sg == 16) return launch_fwht_sg<HD, 16>(q, data, data1, n_rows, norm, inverse);
    if (sg == 32) return launch_fwht_sg<HD, 32>(q, data, data1, n_rows, norm, inverse);
    if (sg == 64) return launch_fwht_sg<HD, 64>(q, data, data1, n_rows, norm, inverse);
    return launch_fwht_slm<HD>(q, data, data1, n_rows, norm, inverse);
}

// ---- Midrise quantization with 16-candidate clipping MSE optimal scale search

template<int HD, int BITS>
inline void quantize_store_i4r_row(const sycl::sub_group& sg, int lane, const float (&y)[HD / WARP],
                                   long long page, long long row, long long row_id, bool is_v,
                                   uint8_t* k_i4r, uint8_t* v_i4r, const KvHostPools& host,
                                   const KvHostPools& stage) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    static_assert(BITS == 4 || BITS == 6);
    constexpr int VPL = HD / WARP;                 // 2, 4 or 8 contiguous elements per lane
    constexpr int L_PER_CHUNK = 16 / VPL;          // 8, 4 or 2 lanes per 16-element high-bit chunk
    constexpr int ROW_BYTES = HD * BITS / 8 + 4;   // 4-byte aligned
    constexpr int CMIN = -(1 << (BITS - 1));
    constexpr int CMAX = (1 << (BITS - 1)) - 1;
    constexpr float SMAX = BITS == 6 ? 2048.0f : 8192.0f;

    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < VPL; ++k) am = sycl::fmax(am, sycl::fabs(y[k]));
    for (int m = 1; m < WARP; m <<= 1) am = sycl::fmax(am, strata_shfl_xor(sg, am, (size_t) m));

    uint16_t best = 0;
    float berr = 0.0f;
    for (int cj = 0; cj < kI4rCands; ++cj) {
        const float s0 = sycl::fmin(am * i4r::cand(BITS, cj), SMAX);
        const uint16_t sh = f16_gpu::f16_from_f32(s0);
        const float s = f16_gpu::f32_from_f16(sh);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        float e = 0.0f;
#pragma unroll
        for (int k = 0; k < VPL; ++k) {
            const float x = y[k];
            float d = -x;
            if (s > 0.0f) {
                float cf = sycl::floor(x * inv);
                cf = sycl::fmin(sycl::fmax(cf, (float) CMIN), (float) CMAX);
                d = sycl::fma(cf + 0.5f, s, -x);
            }
            e = sycl::fma(d, d, e);
        }
        for (int m = 1; m < WARP; m <<= 1) e += strata_shfl_xor(sg, e, (size_t) m);
        if (cj == 0 || e < berr) {
            berr = e;
            best = sh;
        }
    }

    const float s = f16_gpu::f32_from_f16(best);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    int code[VPL];
#pragma unroll
    for (int k = 0; k < VPL; ++k) {
        if (s > 0.0f) {
            float cf = sycl::floor(y[k] * inv);
            cf = sycl::fmin(sycl::fmax(cf, (float) CMIN), (float) CMAX);
            code[k] = (int) cf;
        } else {
            code[k] = 0;
        }
    }

    // Pack low 4-bit nibbles (VPL / 2 bytes per lane: 4 B at HD=256, 2 B at HD=128, 1 B at HD=64).
    uint32_t lo_pack = 0u;
#pragma unroll
    for (int k = 0; k < VPL; ++k) lo_pack |= ((uint32_t) code[k] & 15u) << (4 * k);

    // Pack high 2-bit pairs (i6r only): 16 elements per aligned dword across L_PER_CHUNK lanes.
    uint32_t hi_word = 0u;
    if constexpr (BITS == 6) {
#pragma unroll
        for (int k = 0; k < VPL; ++k) {
            const int d = lane * VPL + k;
            const uint32_t u = ((uint32_t) code[k] >> 4) & 3u;
            const int byte_in_dw = (d & 7) >> 1;
            const int bit_in_byte = 4 * ((d >> 3) & 1) + 2 * (d & 1);
            hi_word |= u << (byte_in_dw * 8 + bit_in_byte);
        }
#pragma unroll
        for (int o = 1; o < L_PER_CHUNK; o <<= 1)
            hi_word |= strata_shfl_xor(sg, hi_word, (size_t) o);
    }

    const auto store_row = [&](uint8_t* pool, long long dst_row) {
        uint8_t* dst = pool + dst_row * (long long) ROW_BYTES;
        if constexpr (VPL == 8) {
            reinterpret_cast<uint32_t*>(dst)[lane] = lo_pack;
        } else if constexpr (VPL == 4) {
            reinterpret_cast<uint16_t*>(dst)[lane] = (uint16_t) lo_pack;
        } else {
            dst[lane] = (uint8_t) lo_pack;
        }
        if constexpr (BITS == 6) {
            if ((lane & (L_PER_CHUNK - 1)) == 0)
                reinterpret_cast<uint32_t*>(dst + HD / 2)[lane / L_PER_CHUNK] = hi_word;
        }
        if (lane == 0) *reinterpret_cast<uint32_t*>(dst + HD * BITS / 8) = (uint32_t) best;
    };

    if (page >= 0 && (is_v ? v_i4r : k_i4r) != nullptr) store_row(is_v ? v_i4r : k_i4r, row);
    if (host.k_i4r != nullptr) store_row(is_v ? host.v_i4r : host.k_i4r, row_id);
    if (stage.k_i4r != nullptr) store_row(is_v ? stage.v_i4r : stage.k_i4r, row_id);
}


// ---- k5v4 asymmetric 4.75-bit row quantizer (K 5-bit, V 4-bit), g=32 6-bit hierarchical scale, Adaptive 2-Mode
// (MidRise / Gauss) codebook chosen by exact MSE over 4 clipping candidates per mode (kusuriya-labs/shelf section 3.1).

template<int HD, bool IS_V>
inline void quantize_store_k5v4_plane(const sycl::sub_group& sg, int lane, const float (&y)[HD / WARP],
                                      long long page, long long row, long long row_id, uint8_t* k_i4r,
                                      uint8_t* v_i4r, const KvHostPools& host, const KvHostPools& stage) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    constexpr int VPL = HD / WARP;        // 2, 4 or 8 elements per lane
    constexpr int LPG = WARP / VPL;       // lanes per 32-element subgroup: 4, 8 or 16
    constexpr int NGRP = HD / 32;         // 8, 4 or 2 subgroups
    constexpr int CBITS = IS_V ? 4 : 5;   // V uses the 4-bit codebook, K the 5-bit one
    constexpr int ROW_BYTES = (int) kv_i4r_plane_bytes_per_head(HD, 5, IS_V);
    constexpr int HDR_OFF = kv_i4r_k5v4_hdr_offset(HD, IS_V);

    float am_local = 0.0f;
#pragma unroll
    for (int k = 0; k < VPL; ++k) am_local = sycl::fmax(am_local, sycl::fabs(y[k]));
    float am_g = am_local;
#pragma unroll
    for (int o = 1; o < LPG; o <<= 1) am_g = sycl::fmax(am_g, strata_shfl_xor(sg, am_g, (size_t) o));
    float am_vec = am_g;
#pragma unroll
    for (int o = LPG; o < WARP; o <<= 1) am_vec = sycl::fmax(am_vec, strata_shfl_xor(sg, am_vec, (size_t) o));

    uint8_t* const vram_row = IS_V ? v_i4r : k_i4r;
    const auto zero_row = [&](uint8_t* pool, long long dst_row) {
        uint8_t* dst = pool + dst_row * (long long) ROW_BYTES;
        for (int i = lane; i < ROW_BYTES; i += WARP) dst[i] = 0;
    };
    if (am_vec <= 0.0f) {
        if (page >= 0 && vram_row != nullptr) zero_row(vram_row, row);
        if (host.k_i4r != nullptr) zero_row(IS_V ? host.v_i4r : host.k_i4r, row_id);
        if (stage.k_i4r != nullptr) zero_row(IS_V ? stage.v_i4r : stage.k_i4r, row_id);
        return;
    }
    const int r_g = am_g <= 0.0f
                        ? 0
                        : (int) sycl::fmin(63.0f, sycl::fmax(1.0f, sycl::rint(63.0f * am_g / am_vec)));

    const auto nearest_code = [&](int mode, float z) -> int {
        if (mode == 0) {
            const float kk = CBITS == 5 ? 15.5f : 7.5f;
            const float off = CBITS == 5 ? 16.0f : 8.0f;
            const float hi = CBITS == 5 ? 31.0f : 15.0f;
            return (int) sycl::floor(sycl::fmin(sycl::fmax(z * kk + off, 0.0f), hi));
        }
        const float a = sycl::fabs(z);
        int lo = 0;
        if constexpr (CBITS == 5) {
#pragma unroll
            for (int st = 8; st >= 1; st >>= 1)
                if (kK5v4Gauss5[lo + st] < a) lo += st;
            int idx = lo;
            if (lo + 1 < 16 && sycl::fabs(a - kK5v4Gauss5[lo + 1]) < sycl::fabs(a - kK5v4Gauss5[lo])) idx = lo + 1;
            return z < 0.0f ? (15 - idx) : (16 + idx);
        } else {
#pragma unroll
            for (int st = 4; st >= 1; st >>= 1)
                if (kK5v4Gauss4[lo + st] < a) lo += st;
            int idx = lo;
            if (lo + 1 < 8 && sycl::fabs(a - kK5v4Gauss4[lo + 1]) < sycl::fabs(a - kK5v4Gauss4[lo])) idx = lo + 1;
            return z < 0.0f ? (7 - idx) : (8 + idx);
        }
    };

    int best_mode = 0;
    uint16_t best_sh = 0;
    float best_err = 0.0f;
    for (int mode = 0; mode < 2; ++mode) {
#pragma unroll
        for (int cj = 0; cj < 4; ++cj) {
            const float c = mode == 0 ? (cj == 0 ? 1.0f : cj == 1 ? 0.96f : cj == 2 ? 0.92f : 0.88f)
                                      : (cj == 0 ? 1.0f : cj == 1 ? 0.95f : cj == 2 ? 0.90f : 0.85f);
            const uint16_t sh = f16_gpu::f16_from_f32(sycl::fmin(am_vec * c, 65504.0f)) & 0x7FFFu;
            const float s_vec = f16_gpu::f32_from_f16(sh);
            const float s_g = s_vec * ((float) r_g * (1.0f / 63.0f));
            const float inv = s_g > 0.0f ? 1.0f / s_g : 0.0f;
            float e = 0.0f;
#pragma unroll
            for (int k = 0; k < VPL; ++k) {
                const float z = y[k] * inv;
                const float q = k5v4_level(CBITS, mode, nearest_code(mode, z));
                const float d = sycl::fma(q, s_g, -y[k]);
                e = sycl::fma(d, d, e);
            }
            for (int o = 1; o < WARP; o <<= 1) e += strata_shfl_xor(sg, e, (size_t) o);
            if ((mode == 0 && cj == 0) || e < best_err) {
                best_err = e;
                best_mode = mode;
                best_sh = sh;
            }
        }
    }

    const float s_vec = f16_gpu::f32_from_f16(best_sh);
    const float s_g = s_vec * ((float) r_g * (1.0f / 63.0f));
    const float inv = s_g > 0.0f ? 1.0f / s_g : 0.0f;
    int code[VPL];
#pragma unroll
    for (int k = 0; k < VPL; ++k) code[k] = nearest_code(best_mode, y[k] * inv);

    uint32_t lo_pack = 0u;
#pragma unroll
    for (int k = 0; k < VPL; ++k) lo_pack |= ((uint32_t) code[k] & 15u) << (4 * k);
    constexpr int LPB = 8 / VPL;   // lanes sharing one MSB byte (K plane)
    uint32_t msb_byte = 0u;
    if constexpr (!IS_V) {
#pragma unroll
        for (int k = 0; k < VPL; ++k) msb_byte |= (((uint32_t) code[k] >> 4) & 1u) << k;
        msb_byte <<= (lane & (LPB - 1)) * VPL;
#pragma unroll
        for (int o = 1; o < LPB; o <<= 1) msb_byte |= strata_shfl_xor(sg, msb_byte, (size_t) o);
    }
    uint64_t hdr = (uint64_t) (best_sh & 0x7FFFu) | ((uint64_t) best_mode << 15);
#pragma unroll
    for (int gg = 0; gg < NGRP; ++gg) {
        const int rg_g = sycl::select_from_group(sg, r_g, (size_t) (gg * LPG));
        hdr |= (uint64_t) (rg_g & 63) << (16 + 6 * gg);
    }

    const auto store_row = [&](uint8_t* pool, long long dst_row) {
        uint8_t* dst = pool + dst_row * (long long) ROW_BYTES;
        if constexpr (VPL == 8) reinterpret_cast<uint32_t*>(dst)[lane] = lo_pack;
        else if constexpr (VPL == 4) reinterpret_cast<uint16_t*>(dst)[lane] = (uint16_t) lo_pack;
        else dst[lane] = (uint8_t) lo_pack;
        if constexpr (!IS_V) {
            if ((lane & (LPB - 1)) == 0) dst[HD / 2 + (lane * VPL) / 8] = (uint8_t) msb_byte;
        }
        if (lane == 0) *reinterpret_cast<uint64_t*>(dst + HDR_OFF) = hdr;
    };
    if (page >= 0 && vram_row != nullptr) store_row(vram_row, row);
    if (host.k_i4r != nullptr) store_row(IS_V ? host.v_i4r : host.k_i4r, row_id);
    if (stage.k_i4r != nullptr) store_row(IS_V ? stage.v_i4r : stage.k_i4r, row_id);
}

template<int HD>
inline void quantize_store_k5v4_row(const sycl::sub_group& sg, int lane, const float (&y)[HD / WARP], bool is_v,
                                    long long page, long long row, long long row_id, uint8_t* k_i4r, uint8_t* v_i4r,
                                    const KvHostPools& host, const KvHostPools& stage) {
    if (is_v)
        quantize_store_k5v4_plane<HD, true>(sg, lane, y, page, row, row_id, k_i4r, v_i4r, host, stage);
    else
        quantize_store_k5v4_plane<HD, false>(sg, lane, y, page, row, row_id, k_i4r, v_i4r, host, stage);
}

template<int HD, int BITS>
sycl::event launch_append(sycl::queue& q, const KvAppend& p, int kv_heads, int page_size, int planes,
                          int64_t cur_stride, int n_sink, const KvHostPools& host, const KvHostPools& stage) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    static_assert(BITS == 4 || BITS == 5 || BITS == 6);
    constexpr int VPL = HD / WARP;
    constexpr int rows_per_group = 4;
    const int64_t total_rows = p.n_tok * (int64_t) planes * (int64_t) kv_heads;
    const size_t groups = (size_t) ((total_rows + rows_per_group - 1) / rows_per_group);
    return q.parallel_for(
        sycl::nd_range<1>(groups * rows_per_group * WARP, (size_t) rows_per_group * WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0) * rows_per_group + (int64_t) sg.get_group_linear_id();
            if (r >= total_rows) return;   // uniform across the row's sub-group
            const int lane = (int) sg.get_local_linear_id();
            const int h = (int) (r % kv_heads);
            const int64_t jp = r / kv_heads;
            const bool is_v = (jp % planes) == 1;
            const int64_t j = jp / planes;
            const long long pos = p.step ? (long long) p.step[j * p.step_stride + kStepPos]
                                         : (long long) (p.pos0 + j);
            if (pos < 0) return;   // uniform across sub-group: skip pad rows in bucketed short-prefill graphs
            const long long page = (long long) p.page_table[pos / page_size];
            const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
            const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);

            const float* src = (is_v ? p.v : p.k) + j * cur_stride + (int64_t) h * HD + (int64_t) lane * VPL;
            float y[VPL];
#pragma unroll
            for (int k = 0; k < VPL; ++k) y[k] = src[k];
            if (kv_is_sink_pos((int64_t) pos, n_sink)) {
                uint16_t* sink_dst = is_v ? p.v_sink : p.k_sink;
                if (sink_dst != nullptr) {
                    const int64_t soff = kv_sink_row_offset((int64_t) pos, h, kv_heads, HD) + (int64_t) lane * VPL;
#pragma unroll
                    for (int k = 0; k < VPL; ++k) sink_dst[soff + k] = bf16_from_f32(y[k]);
                }
            }
            if constexpr (BITS == 5)
                quantize_store_k5v4_row<HD>(sg, lane, y, is_v, page, row, row_id, p.k_i4r, p.v_i4r, host, stage);
            else
                quantize_store_i4r_row<HD, BITS>(sg, lane, y, page, row, row_id, is_v, p.k_i4r, p.v_i4r, host, stage);
        });
}

inline float load_act_f32(const void* base, int64_t idx, uint8_t dt) {
    if (dt == 2) return f16_gpu::f32_from_f16(static_cast<const uint16_t*>(base)[idx]);
    if (dt == 3) return f32_from_bf16(static_cast<const uint16_t*>(base)[idx]);
    return static_cast<const float*>(base)[idx];
}

inline void store_act_f32(void* base, int64_t idx, float v, uint8_t dt) {
    if (dt == 2) {
        const float sat = sycl::isnan(v) ? v : sycl::fmin(sycl::fmax(v, -65504.0f), 65504.0f);
        static_cast<uint16_t*>(base)[idx] = f16_gpu::f16_from_f32(sat);
    } else if (dt == 3) {
        static_cast<uint16_t*>(base)[idx] = bf16_from_f32(v);
    } else {
        static_cast<float*>(base)[idx] = v;
    }
}

template<int HD, int BITS, int N_ROT>
sycl::event launch_fused_qk_kv(sycl::queue& q, const QkNormRopeFwhtKvI4r& a, int n_head, int kv_heads, int page_size,
                               int n_sink, const KvHostPools& host, const KvHostPools& stage, MRope mtab, RopeTab tab,
                               float theta_scale, bool scaled, RopeKernelArgs ka) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    static_assert(BITS == 4 || BITS == 5 || BITS == 6);
    static_assert(N_ROT == 0 || N_ROT == 64 || N_ROT == HD);
    constexpr int VPL = HD / WARP;
    constexpr int rows_per_group = 4;
    const float norm = 1.0f / std::sqrt((float) HD);
    const int64_t q_rows = a.q_in != nullptr ? a.n_tok * (int64_t) n_head : 0;
    const int64_t kv_rows = a.n_tok * (int64_t) kv_heads;
    const int64_t total_rows = q_rows + 2 * kv_rows;
    const int64_t q_stride = a.q_in_head_stride > 0 ? a.q_in_head_stride : (int64_t) HD;
    const size_t groups = (size_t) ((total_rows + rows_per_group - 1) / rows_per_group);
    return q.parallel_for(
        sycl::nd_range<1>(groups * rows_per_group * WARP, (size_t) rows_per_group * WARP),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(0) * rows_per_group + (int64_t) sg.get_group_linear_id();
            if (r >= total_rows) return;   // uniform across the row's sub-group
            const int lane = (int) sg.get_local_linear_id();
            const bool is_q = r < q_rows;
            const bool is_v = !is_q && (r >= q_rows + kv_rows);
            int64_t j = 0;
            int h = 0;
            const void* src_base = nullptr;
            int64_t src_row_off = 0;
            uint8_t in_dt = a.kv_in_dtype;
            const float* gamma = nullptr;
            if (is_q) {
                j = r / n_head;
                h = (int) (r - j * n_head);
                src_base = a.q_in;
                src_row_off = r * q_stride;
                in_dt = a.q_in_dtype;
                gamma = a.q_norm;
            } else if (!is_v) {
                const int64_t kr = r - q_rows;
                j = kr / kv_heads;
                h = (int) (kr - j * kv_heads);
                src_base = a.k_in;
                src_row_off = kr * HD;
                gamma = a.k_norm;
            } else {
                const int64_t vr = r - q_rows - kv_rows;
                j = vr / kv_heads;
                h = (int) (vr - j * kv_heads);
                src_base = a.v_in;
                src_row_off = vr * HD;
            }

            // 1. Load and immediately promote to FP32 (W0-2 contract: no intermediate narrowing).
            float y[VPL];
#pragma unroll
            for (int k = 0; k < VPL; ++k) y[k] = load_act_f32(src_base, src_row_off + (int64_t) lane * VPL + k, in_dt);

            const long long pos = a.step ? (long long) a.step[j * a.step_stride + kStepPos]
                                         : (long long) (a.pos0 + j);
            if (!is_q && pos < 0) return;   // uniform across sub-group: never write KV for pad rows

            // 2. Head RMSNorm (FP32) + NeoX RoPE (FP32) for Q and K.
            if (!is_v) {
                if (gamma != nullptr) {
                    float ss = 0.0f;
#pragma unroll
                    for (int k = 0; k < VPL; ++k) ss = sycl::fma(y[k], y[k], ss);
                    for (int m = 1; m < WARP; m <<= 1) ss += strata_shfl_xor(sg, ss, (size_t) m);
                    const float inv_rms = sycl::rsqrt(ss / (float) HD + a.eps);
#pragma unroll
                    for (int k = 0; k < VPL; ++k) y[k] = y[k] * inv_rms * gamma[lane * VPL + k];
                }
                if constexpr (N_ROT > 0) {
                    const int pt = pos >= 0 ? (int) pos : 0;
                    auto rot = [=](int p, float& c, float& s) {
                        const int mp = mrope_pos(mtab, pt, p);
                        if (!rope_tab_cs(tab, mp, p, c, s))
                            rope_cos_sin((float) mp * sycl::pow(theta_scale, (float) p), scaled, ka, p, c, s);
                    };
                    qk::rope_sub_group_neox<HD, VPL, N_ROT / 2>(sg, lane, y, rot);
                }
            }

            // 3. Signed Sylvester FWHT in FP32 registers (bit-exact canonical order len = 1..HD/2).
#pragma unroll
            for (int k = 0; k < VPL; ++k) {
                const int d = lane * VPL + k;
                if (i4r::flip(d)) y[k] = -y[k];
            }
            xe::hadamard_regs<VPL>(y);
            xe::hadamard_lanes<WARP, VPL>(sg, lane, y);
#pragma unroll
            for (int k = 0; k < VPL; ++k) y[k] *= norm;

            // 4. Q: final store once (with optional narrowing); K/V: 16-candidate MSE quantize + store.
            if (is_q) {
                const int64_t dst_off = r * HD + (int64_t) lane * VPL;
#pragma unroll
                for (int k = 0; k < VPL; ++k) store_act_f32(a.q_out, dst_off + k, y[k], a.q_out_dtype);
            } else {
                const long long page = (long long) a.page_table[pos / page_size];
                const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
                const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
                if (kv_is_sink_pos((int64_t) pos, n_sink)) {
                    uint16_t* sink_dst = is_v ? a.v_sink : a.k_sink;
                    if (sink_dst != nullptr) {
                        const int64_t soff = kv_sink_row_offset((int64_t) pos, h, kv_heads, HD) + (int64_t) lane * VPL;
#pragma unroll
                        for (int k = 0; k < VPL; ++k) sink_dst[soff + k] = bf16_from_f32(y[k]);
                    }
                }
                if constexpr (BITS == 5)
                    quantize_store_k5v4_row<HD>(sg, lane, y, is_v, page, row, row_id, a.k_i4r, a.v_i4r, host, stage);
                else
                    quantize_store_i4r_row<HD, BITS>(sg, lane, y, page, row, row_id, is_v, a.k_i4r, a.v_i4r, host,
                                                     stage);
            }
        });
}

template<int HD, int BITS>
sycl::event dispatch_fused_rot(sycl::queue& q, const QkNormRopeFwhtKvI4r& a, int n_head, int kv_heads, int page_size,
                               int n_sink, const KvHostPools& host, const KvHostPools& stage) {
    const int n_rot = a.n_rot;
    const MRope mtab = n_rot > 0 ? mrope_for(n_rot) : MRope{};
    const RopeTab tab = n_rot == 64 ? rope_table_for(a.rope) : RopeTab{};
    const float theta_scale = n_rot > 0 ? std::pow((float) a.rope.freq_base, -2.0f / (float) n_rot) : 1.0f;
    const bool scaled = n_rot > 0 && a.rope.type != RopeScalingType::None;
    const RopeKernelArgs ka = n_rot > 0 ? a.rope.kernel_args(n_rot) : RopeKernelArgs{};
    if (n_rot == 0)
        return launch_fused_qk_kv<HD, BITS, 0>(q, a, n_head, kv_heads, page_size, n_sink, host, stage, mtab, tab,
                                               theta_scale, scaled, ka);
    if (n_rot == 64)
        return launch_fused_qk_kv<HD, BITS, 64>(q, a, n_head, kv_heads, page_size, n_sink, host, stage, mtab, tab,
                                                theta_scale, scaled, ka);
    return launch_fused_qk_kv<HD, BITS, HD>(q, a, n_head, kv_heads, page_size, n_sink, host, stage, mtab, tab,
                                            theta_scale, scaled, ka);
}

template<int HD>
sycl::event dispatch_fused(sycl::queue& q, const QkNormRopeFwhtKvI4r& a, int n_head, int kv_heads, int page_size,
                           int n_sink, const KvHostPools& host, const KvHostPools& stage) {
    if (a.i4r_bits == 6) return dispatch_fused_rot<HD, 6>(q, a, n_head, kv_heads, page_size, n_sink, host, stage);
    if (a.i4r_bits == 5) return dispatch_fused_rot<HD, 5>(q, a, n_head, kv_heads, page_size, n_sink, host, stage);
    return dispatch_fused_rot<HD, 4>(q, a, n_head, kv_heads, page_size, n_sink, host, stage);
}

template<int HD>
sycl::event dispatch_append(sycl::queue& q, const KvAppend& p, int kv_heads, int page_size, int planes,
                            int64_t cur_stride, int n_sink, const KvHostPools& host, const KvHostPools& stage) {
    if (p.i4r_bits == 6) return launch_append<HD, 6>(q, p, kv_heads, page_size, planes, cur_stride, n_sink, host, stage);
    if (p.i4r_bits == 5) return launch_append<HD, 5>(q, p, kv_heads, page_size, planes, cur_stride, n_sink, host, stage);
    return launch_append<HD, 4>(q, p, kv_heads, page_size, planes, cur_stride, n_sink, host, stage);
}

}  // namespace

void fwht_i4r(float* data, int64_t n_rows, int head_dim, bool inverse, void* stream) {
    if (n_rows <= 0) return;
    if (!kv_i4r_hd_ok(head_dim))
        throw core::DeviceError("fwht_i4r: head_dim " + std::to_string(head_dim) + " must be 64, 128 or 256");
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_fwht<256>(q, data, nullptr, n_rows, inverse);
    else if (head_dim == 128) e = dispatch_fwht<128>(q, data, nullptr, n_rows, inverse);
    else e = dispatch_fwht<64>(q, data, nullptr, n_rows, inverse);
    finish(stream, e, "fwht_i4r");
}

void fwht_i4r_pair(float* data0, float* data1, int64_t n_rows, int head_dim, bool inverse, void* stream) {
    if (n_rows <= 0) return;
    if (data1 == nullptr) {
        fwht_i4r(data0, n_rows, head_dim, inverse, stream);
        return;
    }
    if (!kv_i4r_hd_ok(head_dim))
        throw core::DeviceError("fwht_i4r_pair: head_dim " + std::to_string(head_dim) + " must be 64, 128 or 256");
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_fwht<256>(q, data0, data1, n_rows, inverse);
    else if (head_dim == 128) e = dispatch_fwht<128>(q, data0, data1, n_rows, inverse);
    else e = dispatch_fwht<64>(q, data0, data1, n_rows, inverse);
    finish(stream, e, "fwht_i4r_pair");
}

void kv_append_i4r(const KvAppend& a, const QsaShapes& s, void* stream) {
    if (!kv_i4r_hd_ok(s.head_dim) || s.n_head_kv <= 0 || s.page_size <= 0)
        throw core::DeviceError("kv_append_i4r: head_dim " + std::to_string(s.head_dim) +
                                " must be 64, 128 or 256 with positive n_head_kv and page_size");
    if (!kv_i4r_bits_ok(a.i4r_bits))
        throw core::DeviceError("kv_append_i4r: i4r_bits must be 4 (i4r), 5 (k5v4) or 6 (i6r)");
    if (a.k_i4r == nullptr || a.v_i4r == nullptr)
        throw core::DeviceError("kv_append_i4r: missing i4r/i6r pools");
    if (a.n_tok < 1) return;
    const int kv_heads = (int) s.n_head_kv;
    const int head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    const int planes = a.k_i4r == a.v_i4r && a.k == a.v ? 1 : 2;
    const int64_t cur_stride = a.cur_stride > 0 ? a.cur_stride : (int64_t) kv_heads * head_dim;
    const KvHostPools host = a.host ? *a.host : KvHostPools{};
    const KvHostPools stage = a.stage ? *a.stage : KvHostPools{};
    const int n_sink = (a.k_sink != nullptr || a.v_sink != nullptr)
                           ? (kv_sink_tokens() > 0 ? kv_sink_tokens() : kKvSinkTokens)
                           : 0;
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_append<256>(q, a, kv_heads, page_size, planes, cur_stride, n_sink, host, stage);
    else if (head_dim == 128)
        e = dispatch_append<128>(q, a, kv_heads, page_size, planes, cur_stride, n_sink, host, stage);
    else e = dispatch_append<64>(q, a, kv_heads, page_size, planes, cur_stride, n_sink, host, stage);
    finish(stream, e, "kv_append_i4r");
}

void kv_append_i4r_steps(uint8_t* k_i4r, uint8_t* v_i4r, int bits, const int32_t* page_table, const int32_t* step,
                         int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                         void* stream, const KvHostPools* host, uint16_t* k_sink, uint16_t* v_sink) {
    KvAppend a;
    a.step = step;
    a.step_stride = step_stride;
    a.k = kcur;
    a.v = vcur;
    a.n_tok = n_steps;
    a.k_i4r = k_i4r;
    a.v_i4r = v_i4r;
    a.i4r_bits = bits;
    a.k_sink = k_sink;
    a.v_sink = v_sink;
    a.page_table = page_table;
    a.host = host;
    kv_append_i4r(a, s, stream);
}

void kv_append_i4r_step(uint8_t* k_i4r, uint8_t* v_i4r, int bits, const int32_t* page_table, const int32_t* step,
                        const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                        const KvHostPools* host, uint16_t* k_sink, uint16_t* v_sink) {
    kv_append_i4r_steps(k_i4r, v_i4r, bits, page_table, step, 0, 1, kcur, vcur, s, stream, host, k_sink, v_sink);
}

void kv_append_i4r_prompt(uint8_t* k_i4r, uint8_t* v_i4r, int bits, const int32_t* page_table, int64_t pos0, int64_t T,
                          const float* K, const float* V, const QsaShapes& s, void* stream, const KvHostPools* host,
                          const KvHostPools* stage, uint16_t* k_sink, uint16_t* v_sink) {
    KvAppend a;
    a.pos0 = pos0;
    a.k = K;
    a.v = V;
    a.n_tok = T;
    a.k_i4r = k_i4r;
    a.v_i4r = v_i4r;
    a.i4r_bits = bits;
    a.k_sink = k_sink;
    a.v_sink = v_sink;
    a.page_table = page_table;
    a.host = host;
    a.stage = stage;
    kv_append_i4r(a, s, stream);
}

void kv_gather_i4r_step(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, const int32_t* page_table,
                        const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                        uint16_t* k_scratch, uint16_t* v_scratch, void* stream,
                        const uint16_t* k_sink, const uint16_t* v_sink) {
    if (!kv_i4r_hd_ok(s.head_dim) || !kv_i4r_bits_ok(bits))
        throw core::DeviceError("kv_gather_i4r_step: unsupported head_dim or bits");
    if (max_ids <= 0) return;
    const int kv_heads = (int) s.n_head_kv;
    const int head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    const int row_k = i4r::row_bytes(head_dim, bits, false);
    const int row_v = i4r::row_bytes(head_dim, bits, true);
    const int n_sink = (k_sink != nullptr || v_sink != nullptr)
                           ? (kv_sink_tokens() > 0 ? kv_sink_tokens() : kKvSinkTokens)
                           : 0;
    const int64_t cap = max_ids * (int64_t) kv_heads * (int64_t) head_dim;
    constexpr int WG = 256;
    const size_t global = (size_t) ((cap + WG - 1) / WG) * WG;
    const auto e = queue_for(stream).parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
        const long long n_ids = (long long) step[kStepWidth];
        const long long total = n_ids * kv_heads * head_dim;
        const long long i = (long long) it.get_global_id(0);
        if (i >= total) return;
        const int d = (int) (i % head_dim);
        const long long ih = i / head_dim;
        const int h = (int) (ih % kv_heads);
        const long long id = ih / kv_heads;
        const int cell = ids[id];
        float kv = 0.0f;
        float vv = 0.0f;
        if (kv_is_sink_pos(cell, n_sink) && k_sink != nullptr && v_sink != nullptr) {
            const int64_t soff = kv_sink_row_offset(cell, h, kv_heads, head_dim) + d;
            kv = f32_from_bf16(k_sink[soff]);
            vv = f32_from_bf16(v_sink[soff]);
        } else {
            const long long page = (long long) page_table[cell / page_size];
            const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
            kv = i4r::value(k_i4r + row * (long long) row_k, head_dim, bits, d, false);
            vv = i4r::value(v_i4r + row * (long long) row_v, head_dim, bits, d, true);
        }
        k_scratch[i] = f16_gpu::f16_from_f32(kv);
        v_scratch[i] = f16_gpu::f16_from_f32(vv);
    });
    finish(stream, e, "kv_gather_i4r_step");
}

void kv_i4r_refresh_sink(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, const int32_t* page_table,
                         int64_t upto, const QsaShapes& s, uint16_t* k_sink, uint16_t* v_sink, void* stream) {
    if (!k_sink || !v_sink || !k_i4r || !v_i4r || upto <= 0) return;
    if (!kv_i4r_hd_ok(s.head_dim) || !kv_i4r_bits_ok(bits) || s.n_head_kv <= 0 || s.page_size <= 0)
        throw core::DeviceError("kv_i4r_refresh_sink: unsupported geometry or bits");
    const int n_sink = kv_sink_tokens() > 0 ? kv_sink_tokens() : kKvSinkTokens;
    const int64_t n_pos = std::min<int64_t>(upto, n_sink);
    const int kv_heads = (int) s.n_head_kv;
    const int head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    const int row_k = i4r::row_bytes(head_dim, bits, false);
    const int row_v = i4r::row_bytes(head_dim, bits, true);
    const int64_t total = n_pos * (int64_t) kv_heads * (int64_t) head_dim;
    constexpr int WG = 256;
    const size_t global = (size_t) ((total + WG - 1) / WG) * WG;
    const auto e = queue_for(stream).parallel_for(sycl::nd_range<1>(global, WG), [=](sycl::nd_item<1> it) {
        const int64_t i = (int64_t) it.get_global_id(0);
        if (i >= total) return;
        const int d = (int) (i % head_dim);
        const int64_t ih = i / head_dim;
        const int h = (int) (ih % kv_heads);
        const int64_t pos = ih / kv_heads;
        const int64_t page = page_table != nullptr ? (int64_t) page_table[pos / page_size] : (pos / page_size);
        const int64_t soff = kv_sink_row_offset(pos, h, kv_heads, head_dim) + d;
        if (page < 0) {
            k_sink[soff] = 0;
            v_sink[soff] = 0;
            return;
        }
        const int64_t row = (page * kv_heads + h) * page_size + (pos % page_size);
        k_sink[soff] = bf16_from_f32(i4r::value(k_i4r + row * (int64_t) row_k, head_dim, bits, d, false));
        v_sink[soff] = bf16_from_f32(i4r::value(v_i4r + row * (int64_t) row_v, head_dim, bits, d, true));
    });
    finish(stream, e, "kv_i4r_refresh_sink");
}

template<int BITS>
sycl::event launch_unpack_i4r_int8_256(sycl::queue& q, const uint8_t* k_i4r, const uint8_t* v_i4r, int64_t n_rows,
                                       int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale) {
    constexpr int HD = 256;
    constexpr int RB = HD * BITS / 8 + 4;
    constexpr int WG = 256;
    // 32 lanes per row (8 elements/lane), 8 rows/WG across both K (plane 0) and V (plane 1).
    const int64_t total_rows = n_rows * 2;
    const size_t n_groups = static_cast<size_t>((total_rows + 7) / 8);
    return q.parallel_for(sycl::nd_range<1>(n_groups * WG, WG), [=](sycl::nd_item<1> it) {
        const int lid = static_cast<int>(it.get_local_id(0));
        const int row_in_wg = lid >> 5;
        const int lane = lid & 31;
        const int64_t g_row = static_cast<int64_t>(it.get_group(0)) * 8 + row_in_wg;
        if (g_row >= total_rows) return;
        const bool is_v = g_row >= n_rows;
        const int64_t row = is_v ? (g_row - n_rows) : g_row;
        const uint8_t* src = (is_v ? v_i4r : k_i4r) + static_cast<size_t>(row) * static_cast<size_t>(RB);
        int8_t* dst_q = (is_v ? v_q : k_q) + static_cast<size_t>(row) * HD;
        uint32_t w0 = 0u, w1 = 0u;
        i4r::unpack_s8_8<HD, BITS>(src, lane * 8, w0, w1);
        *reinterpret_cast<sycl::uint2*>(dst_q + static_cast<size_t>(lane) * 8u) = sycl::uint2(w0, w1);
        if (lane == 0) {
            const uint16_t hs = f16_gpu::f16_from_f32(i4r::row_half_scale<HD, BITS>(src));
            uint16_t* dst_s = (is_v ? v_scale : k_scale) + static_cast<size_t>(row) * 4u;
            *reinterpret_cast<sycl::ushort4*>(dst_s) = sycl::ushort4(hs, hs, hs, hs);
        }
    });
}

// k5v4 rows (K 168 B 5-bit, V 136 B 4-bit, per-subgroup scales and codebooks) unpacked into 4 groups of 64 dims:
// each group is decoded to FP32, takes its own amax and is requantized to int8 codes with scale = f16(amax / 127).
sycl::event launch_unpack_k5v4_int8_256(sycl::queue& q, const uint8_t* k_i4r, const uint8_t* v_i4r, int64_t n_rows,
                                        int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale) {
    constexpr int HD = 256;
    constexpr int RBK = (int) kv_i4r_plane_bytes_per_head(HD, 5, false);
    constexpr int RBV = (int) kv_i4r_plane_bytes_per_head(HD, 5, true);
    constexpr int WG = 256;
    const int64_t total_rows = n_rows * 2;
    const size_t n_groups = static_cast<size_t>((total_rows + 7) / 8);
    return q.parallel_for(sycl::nd_range<1>(n_groups * WG, WG), [=](sycl::nd_item<1> it) {
        const sycl::sub_group sg = it.get_sub_group();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int row_in_wg = lid >> 5;
        const int lane = lid & 31;
        const int64_t g_row = static_cast<int64_t>(it.get_group(0)) * 8 + row_in_wg;
        if (g_row >= total_rows) return;
        const bool is_v = g_row >= n_rows;
        const int64_t row = is_v ? (g_row - n_rows) : g_row;
        const uint8_t* src = (is_v ? v_i4r : k_i4r) + static_cast<size_t>(row) * static_cast<size_t>(is_v ? RBV : RBK);
        float vals[8];
        i4r::values<8>(src, HD, 5, lane * 8, vals, is_v);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = sycl::fmax(amax, sycl::fabs(vals[i]));
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) amax = sycl::fmax(amax, strata_shfl_xor(sg, amax, (size_t) o));
        const uint16_t sh = f16_gpu::f16_from_f32(amax / 127.0f);
        const float sc = f16_gpu::f32_from_f16(sh);
        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float q0 = sycl::fmin(sycl::fmax(sycl::rint(vals[i] * inv), -127.0f), 127.0f);
            const float q1 = sycl::fmin(sycl::fmax(sycl::rint(vals[i + 4] * inv), -127.0f), 127.0f);
            w0 |= (uint32_t) (uint8_t) (int8_t) (int) q0 << (8 * i);
            w1 |= (uint32_t) (uint8_t) (int8_t) (int) q1 << (8 * i);
        }
        int8_t* dst_q = (is_v ? v_q : k_q) + static_cast<size_t>(row) * HD;
        *reinterpret_cast<sycl::uint2*>(dst_q + static_cast<size_t>(lane) * 8u) = sycl::uint2(w0, w1);
        if ((lane & 7) == 0) {
            uint16_t* dst_s = (is_v ? v_scale : k_scale) + static_cast<size_t>(row) * 4u +
                              static_cast<size_t>(lane >> 3);
            *dst_s = sh;
        }
    });
}

void kv_i4r_unpack_int8(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, int64_t n_rows, int head_dim,
                        int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream) {
    if (n_rows <= 0) return;
    if (head_dim != 256 || !kv_i4r_bits_ok(bits) || !k_i4r || !v_i4r || !k_q || !v_q || !k_scale || !v_scale)
        throw core::DeviceError("kv_i4r_unpack_int8: invalid arguments");
    sycl::queue& q = queue_for(stream);
    const sycl::event e = bits == 6   ? launch_unpack_i4r_int8_256<6>(q, k_i4r, v_i4r, n_rows, k_q, v_q, k_scale, v_scale)
                          : bits == 5 ? launch_unpack_k5v4_int8_256(q, k_i4r, v_i4r, n_rows, k_q, v_q, k_scale, v_scale)
                                      : launch_unpack_i4r_int8_256<4>(q, k_i4r, v_i4r, n_rows, k_q, v_q, k_scale, v_scale);
    finish(stream, e, "kv_i4r_unpack_int8");
}

void kv_i4r_repack_s4(const uint8_t* k_i4r, const uint8_t* v_i4r, int64_t n_rows, int head_dim, uint8_t* k_s4,
                      uint16_t* v_s4_blk4, uint16_t* k_scale, uint16_t* v_scale, void* stream) {
    if (n_rows <= 0) return;
    if (head_dim != 256 || (n_rows & 3) != 0 || !k_i4r || !v_i4r || !k_s4 || !v_s4_blk4 || !k_scale || !v_scale)
        throw core::DeviceError("kv_i4r_repack_s4: invalid arguments");
    constexpr int RB = 132;  // 128 B codes + 4 B scale (FP16 in bytes 128..129)
    constexpr int WG = 128;  // 1 thread per byte (2 dims) of a 4-row block
    const int64_t n_blk4 = n_rows / 4;
    sycl::queue& q = queue_for(stream);
    const sycl::event e = q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(n_blk4) * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t b = static_cast<int64_t>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));  // 0..127 (dims 2*lane, 2*lane+1)
            const int64_t r0 = b * 4;
            // K: copy raw s4 code bytes verbatim into 128-byte-aligned rows (raw i4r nibbles are exact two's-complement s4)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* ks = k_i4r + static_cast<size_t>(r0 + j) * RB;
                k_s4[static_cast<size_t>(r0 + j) * 128u + static_cast<size_t>(lane)] = ks[lane];
            }
            // V: transpose 4 rows' s4 nibbles into 4-cell VNNI uint16 per dim: n0 | (n1<<4) | (n2<<8) | (n3<<12)
            const uint32_t vb0 = v_i4r[static_cast<size_t>(r0 + 0) * RB + static_cast<size_t>(lane)];
            const uint32_t vb1 = v_i4r[static_cast<size_t>(r0 + 1) * RB + static_cast<size_t>(lane)];
            const uint32_t vb2 = v_i4r[static_cast<size_t>(r0 + 2) * RB + static_cast<size_t>(lane)];
            const uint32_t vb3 = v_i4r[static_cast<size_t>(r0 + 3) * RB + static_cast<size_t>(lane)];
            const uint16_t lo_d = static_cast<uint16_t>((vb0 & 15u) | ((vb1 & 15u) << 4u) | ((vb2 & 15u) << 8u) |
                                                        ((vb3 & 15u) << 12u));
            const uint16_t hi_d = static_cast<uint16_t>(((vb0 >> 4u) & 15u) | (((vb1 >> 4u) & 15u) << 4u) |
                                                        (((vb2 >> 4u) & 15u) << 8u) | (((vb3 >> 4u) & 15u) << 12u));
            uint16_t* vdst = v_s4_blk4 + static_cast<size_t>(b) * 256u + static_cast<size_t>(lane) * 2u;
            *reinterpret_cast<uint32_t*>(vdst) = static_cast<uint32_t>(lo_d) | (static_cast<uint32_t>(hi_d) << 16u);
            if (lane < 4) {
                const int64_t r = r0 + lane;
                k_scale[r] = *reinterpret_cast<const uint16_t*>(k_i4r + static_cast<size_t>(r) * RB + 128u);
                v_scale[r] = *reinterpret_cast<const uint16_t*>(v_i4r + static_cast<size_t>(r) * RB + 128u);
            }
        });
    finish(stream, e, "kv_i4r_repack_s4");
}

void qk_norm_rope_fwht_kv_i4r(const QkNormRopeFwhtKvI4r& a, const QsaShapes& s, void* stream) {
    if (a.n_tok < 1) return;
    if (!kv_i4r_hd_ok(s.head_dim) || s.n_head_kv <= 0 || s.page_size <= 0)
        throw core::DeviceError("qk_norm_rope_fwht_kv_i4r: head_dim must be 64, 128 or 256 with positive n_head_kv and page_size");
    if (!kv_i4r_bits_ok(a.i4r_bits))
        throw core::DeviceError("qk_norm_rope_fwht_kv_i4r: i4r_bits must be 4 (i4r), 5 (k5v4) or 6 (i6r)");
    if (a.n_rot != 0 && a.n_rot != 64 && a.n_rot != (int) s.head_dim)
        throw core::DeviceError("qk_norm_rope_fwht_kv_i4r: n_rot must be 0, 64 or head_dim");
    const KvHostPools host = a.host ? *a.host : KvHostPools{};
    const KvHostPools stage = a.stage ? *a.stage : KvHostPools{};
    const bool has_dst = (a.k_i4r != nullptr && a.v_i4r != nullptr) ||
                         (host.k_i4r != nullptr && host.v_i4r != nullptr) ||
                         (stage.k_i4r != nullptr && stage.v_i4r != nullptr);
    if (a.k_in == nullptr || a.v_in == nullptr || !has_dst || a.page_table == nullptr ||
        (a.q_in != nullptr && (a.q_out == nullptr || s.n_head <= 0)))
        throw core::DeviceError("qk_norm_rope_fwht_kv_i4r: missing required buffers");
    const int n_head = (int) s.n_head;
    const int kv_heads = (int) s.n_head_kv;
    const int head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    const int n_sink = (a.k_sink != nullptr || a.v_sink != nullptr)
                           ? (kv_sink_tokens() > 0 ? kv_sink_tokens() : kKvSinkTokens)
                           : 0;
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_fused<256>(q, a, n_head, kv_heads, page_size, n_sink, host, stage);
    else if (head_dim == 128) e = dispatch_fused<128>(q, a, n_head, kv_heads, page_size, n_sink, host, stage);
    else e = dispatch_fused<64>(q, a, n_head, kv_heads, page_size, n_sink, host, stage);
    finish(stream, e, "qk_norm_rope_fwht_kv_i4r");
}

namespace {

[[maybe_unused]] inline int8_t i4r_act_quant_i8(float x) noexcept {
    const float r = sycl::rint(x);
    const float c = sycl::fmin(sycl::fmax(r, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(c));
}

template <int BITS>
sycl::event launch_qsa_kv_prep_append_256(sycl::queue& q, const float* kcur, const float* vcur, const float* k_gamma,
                                          float eps, MRope mtab, RopeTab tab, float theta_scale, bool scaled,
                                          RopeKernelArgs ka, int n_rot, const int32_t* pos_k, uint8_t* k_i4r,
                                          uint8_t* v_i4r, const int32_t* page_table, const int32_t* step,
                                          int step_stride, int n_tok, int kv_heads, int page_size, KvHostPools host,
                                          float* tail_dst, const float* tail_src, int64_t tail_n) {
    constexpr int HD = 256;
    constexpr int BlockSize = 256;
    constexpr int VPL = HD / WARP;   // 8
    constexpr float kNorm256 = 0.0625f;
    const int64_t kv_rows = (int64_t) n_tok * (int64_t) kv_heads;
    const int64_t v_wgs = (kv_rows + 7) / 8;   // 8 warps per 256-thread WG -> 8 V rows per WG
    const int64_t tail_wgs = (tail_dst != nullptr && tail_src != nullptr && tail_n > 0) ? 1 : 0;
    const size_t total_wgs = (size_t) (kv_rows + v_wgs + tail_wgs);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(8), h);
        sycl::local_accessor<float, 1> s_buf(sycl::range<1>(HD), h);
        h.parallel_for(
            sycl::nd_range<1>(total_wgs * BlockSize, BlockSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(BlockSize), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const int tid = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int warp = (int) sg.get_group_linear_id();
                const int64_t wg = (int64_t) it.get_group(0);

                if (wg < kv_rows) {
                    // Exact 256-item RMSNorm + NeoX RoPE (bitwise native_qsa_rms_norm_rope) -> FWHT -> i4r/i6r store.
                    const int64_t kr = wg;
                    const int64_t j = kr / kv_heads;
                    const int kh = (int) (kr - j * kv_heads);
                    const long long pos = (long long) step[j * step_stride + kStepPos];
                    if (pos < 0) return;
                    const float* in = kcur + kr * HD;
                    const float x_tid = in[tid];
                    float partial = x_tid * x_tid;
                    const int half = n_rot / 2;
                    const float x_hi = tid < half ? in[tid + half] : 0.0f;
                    for (int offset = 16; offset; offset >>= 1)
                        partial += strata_shfl_xor(sg, partial, offset);
                    if (lane == 0) sums[warp] = partial;
                    sycl::group_barrier(grp);
                    partial = lane < 8 ? sums[lane] : 0.0f;
                    for (int offset = 16; offset; offset >>= 1)
                        partial += strata_shfl_xor(sg, partial, offset);
                    const float scale = sycl::rsqrt(partial * (1.0f / (float) HD) + eps);
                    if (tid >= n_rot) {
                        s_buf[tid] = scale * x_tid * k_gamma[tid];
                    } else if (tid < half) {
                        const float a = scale * x_tid * k_gamma[tid];
                        const float b = scale * x_hi * k_gamma[tid + half];
                        const int p = mrope_pos(mtab, pos_k[kr], tid);
                        float c, s_ang;
                        if (!rope_tab_cs(tab, p, tid, c, s_ang)) {
                            rope_cos_sin((float) p * sycl::pow(theta_scale, (float) tid), scaled, ka, tid, c, s_ang);
                        }
                        s_buf[tid] = a * c - b * s_ang;
                        s_buf[tid + half] = a * s_ang + b * c;
                    }
                    sycl::group_barrier(grp);
                    if (warp == 0) {
                        float y[VPL];
#pragma unroll
                        for (int k = 0; k < VPL; ++k) {
                            const int d = lane * VPL + k;
                            const float v = s_buf[d];
                            y[k] = i4r::flip(d) ? -v : v;
                        }
                        xe::hadamard_regs<VPL>(y);
                        xe::hadamard_lanes<WARP, VPL>(sg, lane, y);
#pragma unroll
                        for (int k = 0; k < VPL; ++k) y[k] *= kNorm256;
                        const long long page = (long long) page_table[pos / page_size];
                        const long long row = (page * kv_heads + kh) * page_size + (pos % page_size);
                        const long long row_id = ((pos / page_size) * kv_heads + kh) * page_size + (pos % page_size);
                        if constexpr (BITS == 5)
                            quantize_store_k5v4_row<HD>(sg, lane, y, false, page, row, row_id, k_i4r, v_i4r, host,
                                                        KvHostPools{});
                        else
                            quantize_store_i4r_row<HD, BITS>(sg, lane, y, page, row, row_id, false, k_i4r, v_i4r, host,
                                                             KvHostPools{});
                    }
                    return;
                }

                if (wg < kv_rows + v_wgs) {
                    const int64_t vr = (wg - kv_rows) * 8 + warp;
                    if (vr >= kv_rows) return;
                    const int64_t j = vr / kv_heads;
                    const int vh = (int) (vr - j * kv_heads);
                    const long long pos = (long long) step[j * step_stride + kStepPos];
                    if (pos < 0) return;
                    const float* in = vcur + vr * HD + (int64_t) lane * VPL;
                    float y[VPL];
#pragma unroll
                    for (int k = 0; k < VPL; ++k) {
                        const int d = lane * VPL + k;
                        const float v = in[k];
                        y[k] = i4r::flip(d) ? -v : v;
                    }
                    xe::hadamard_regs<VPL>(y);
                    xe::hadamard_lanes<WARP, VPL>(sg, lane, y);
#pragma unroll
                    for (int k = 0; k < VPL; ++k) y[k] *= kNorm256;
                    const long long page = (long long) page_table[pos / page_size];
                    const long long row = (page * kv_heads + vh) * page_size + (pos % page_size);
                    const long long row_id = ((pos / page_size) * kv_heads + vh) * page_size + (pos % page_size);
                    if constexpr (BITS == 5)
                        quantize_store_k5v4_row<HD>(sg, lane, y, true, page, row, row_id, k_i4r, v_i4r, host,
                                                    KvHostPools{});
                    else
                        quantize_store_i4r_row<HD, BITS>(sg, lane, y, page, row, row_id, true, k_i4r, v_i4r, host,
                                                         KvHostPools{});
                    return;
                }

                for (int64_t i = tid; i < tail_n; i += BlockSize) {
                    tail_dst[i] = reinterpret_cast<const volatile float*>(tail_src)[i];
                }
            });
    });
}

template <int SG, int B>
struct FwhtI4rInvGateHadQuantV2Kernel {
    static_assert(SG == 16 || SG == 32);
    static_assert(B == 0 || B == 128 || B == 256);
    static constexpr int HD = 256;
    static constexpr int kWg = 128;
    static constexpr int kRowsPerWg = kWg / SG;
    static constexpr int kEl = HD / SG;
    static constexpr int kBlockK = 128;
    static constexpr int kNvGrp = kBlockK / SG;
    const float* attn;
    const float* qfull;
    float* out_gated_opt;
    const float* smooth_inv;
    const uint8_t* sign_u8;
    int8_t* xq_out;
    float* xs_out;
    int n_head;
    int64_t total_rows;
    float inv_sqrt_b;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            constexpr float kNorm256 = 0.0625f;
            constexpr float kInv127 = 1.0f / 127.0f;
            const sycl::sub_group sg = it.get_sub_group();
            const int lane = (int) sg.get_local_linear_id();
            const int64_t gid = (int64_t) it.get_group(0) * kRowsPerWg + (int64_t) sg.get_group_linear_id();
            if (gid >= total_rows) return;
            const int tok = (int) (gid / n_head);
            const int h = (int) (gid - (int64_t) tok * n_head);
            const int bbase = h * HD;
            const float* attn_row = attn + gid * HD;
            const float* gate_row = qfull + gid * (int64_t) (2 * HD) + HD;

            float reg[kEl];
#pragma unroll
            for (int i = 0; i < kEl; ++i) reg[i] = attn_row[i * SG + lane];
            xe::hadamard_sub_group_block<HD, SG>(sg, lane, reg);

#pragma unroll
            for (int i = 0; i < kEl; ++i) {
                const int d = i * SG + lane;
                const int col = bbase + d;
                float y = reg[i] * kNorm256;
                if (i4r::flip(d)) y = -y;
                const float raw = gate_row[d];
                const float sig = 1.0f / (1.0f + sycl::exp(-raw));
                float val = y * sig;
                if (out_gated_opt != nullptr) out_gated_opt[gid * HD + d] = val;
                if constexpr (B > 0) {
                    if (smooth_inv != nullptr) val *= smooth_inv[col];
                    if (sign_u8 != nullptr) {
                        const bool neg = ((sign_u8[col >> 3] >> (col & 7)) & 1u) != 0u;
                        if (neg) val = -val;
                    }
                }
                reg[i] = val;
            }

            if constexpr (B == 256) {
                xe::hadamard_sub_group_block<256, SG>(sg, lane, reg);
            } else if constexpr (B == 128) {
                float v0[kNvGrp], v1[kNvGrp];
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    v0[j] = reg[j];
                    v1[j] = reg[kNvGrp + j];
                }
                xe::hadamard_sub_group_block<128, SG>(sg, lane, v0);
                xe::hadamard_sub_group_block<128, SG>(sg, lane, v1);
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    reg[j] = v0[j];
                    reg[kNvGrp + j] = v1[j];
                }
            }

            const int ngrp = n_head * 2;
            int8_t* qr = xq_out + gid * HD;
#pragma unroll
            for (int sg_i = 0; sg_i < 2; ++sg_i) {
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    float val = reg[sg_i * kNvGrp + j];
                    if constexpr (B > 0) val *= inv_sqrt_b;
                    reg[sg_i * kNvGrp + j] = val;
                    amax = sycl::fmax(amax, sycl::fabs(val));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sx = amax * kInv127;
                const float inv = (sx == 0.0f) ? 0.0f : (1.0f / sx);
                if (lane == 0) {
                    xs_out[(size_t) tok * (size_t) ngrp + (size_t) (h * 2 + sg_i)] = (sx == 0.0f) ? 0.0f : sx;
                }
#pragma unroll
                for (int j = 0; j < kNvGrp; ++j) {
                    qr[sg_i * kBlockK + j * SG + lane] =
                        (sx == 0.0f) ? int8_t{0} : i4r_act_quant_i8(reg[sg_i * kNvGrp + j] * inv);
                }
            }
        }
    }
};

template <int SG, int B>
sycl::event launch_inv_gate_hq(sycl::queue& q, const float* attn, const float* qfull, float* out_gated_opt, int n_tok,
                               int n_head, const float* smooth_inv, const uint8_t* sign_u8, int8_t* xq_out,
                               float* xs_out, float inv_sqrt_b) {
    using K = FwhtI4rInvGateHadQuantV2Kernel<SG, B>;
    const int64_t total_rows = (int64_t) n_tok * (int64_t) n_head;
    const size_t n_wg = (size_t) ((total_rows + K::kRowsPerWg - 1) / K::kRowsPerWg);
    return q.parallel_for(sycl::nd_range<1>(n_wg * K::kWg, K::kWg),
                          K{attn, qfull, out_gated_opt, smooth_inv, sign_u8, xq_out, xs_out, n_head, total_rows,
                            inv_sqrt_b});
}

}  // namespace

bool qsa_kv_prep_append_i4r(const float* kcur, const float* vcur, const float* k_gamma, float eps,
                            const RopeScaling& rope, const int32_t* pos_k, uint8_t* k_i4r, uint8_t* v_i4r, int bits,
                            const int32_t* page_table, const int32_t* step, int step_stride, int n_tok,
                            const QsaShapes& s, const KvHostPools* host, float* tail_dst, const float* tail_src,
                            int64_t tail_n, void* stream) {
    if (n_tok < 1 || s.head_dim != 256 || s.n_head_kv <= 0 || s.page_size <= 0 || !kv_i4r_bits_ok(bits) ||
        (s.n_rot != 64 && s.n_rot != 256) || !kcur || !vcur || !k_gamma || !pos_k || !page_table || !step || !stream)
        return false;
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    if ((k_i4r == nullptr || v_i4r == nullptr) && (h.k_i4r == nullptr || h.v_i4r == nullptr)) return false;
    const int n_rot = (int) s.n_rot;
    const MRope mtab = mrope_for(n_rot);
    const RopeTab tab = n_rot == 64 ? rope_table_for(rope) : RopeTab{};
    const float theta_scale = std::pow((float) rope.freq_base, -2.0f / (float) n_rot);
    const bool scaled = rope.type != RopeScalingType::None;
    const RopeKernelArgs ka = rope.kernel_args(n_rot);
    sycl::queue& q = queue_for(stream);
    if (bits == 6) {
        launch_qsa_kv_prep_append_256<6>(q, kcur, vcur, k_gamma, eps, mtab, tab, theta_scale, scaled, ka, n_rot, pos_k,
                                         k_i4r, v_i4r, page_table, step, step_stride, n_tok, (int) s.n_head_kv,
                                         (int) s.page_size, h, tail_dst, tail_src, tail_n);
    } else if (bits == 5) {
        launch_qsa_kv_prep_append_256<5>(q, kcur, vcur, k_gamma, eps, mtab, tab, theta_scale, scaled, ka, n_rot, pos_k,
                                         k_i4r, v_i4r, page_table, step, step_stride, n_tok, (int) s.n_head_kv,
                                         (int) s.page_size, h, tail_dst, tail_src, tail_n);
    } else {
        launch_qsa_kv_prep_append_256<4>(q, kcur, vcur, k_gamma, eps, mtab, tab, theta_scale, scaled, ka, n_rot, pos_k,
                                         k_i4r, v_i4r, page_table, step, step_stride, n_tok, (int) s.n_head_kv,
                                         (int) s.page_size, h, tail_dst, tail_src, tail_n);
    }
    return true;
}

bool qsa_q_prep_i4r(const float* qfull, const float* q_gamma, float* qcur, const int32_t* pos_q, int n_q_rows,
                    float* qidx, const float* qi_gamma, const int32_t* pos_qi, int n_qi_rows, int head_dim,
                    int idx_dim, int n_rot, float eps, const RopeScaling& rope, void* stream) {
    if (n_q_rows < 1 || head_dim != 256 || (n_rot != 64 && n_rot != 128 && n_rot != 256) || !qfull || !q_gamma ||
        !qcur || !pos_q || !stream)
        return false;
    const bool has_qi = qidx != nullptr && qi_gamma != nullptr && pos_qi != nullptr && n_qi_rows > 0;
    if (!has_qi && n_qi_rows != 0) return false;
    if (has_qi && (idx_dim != 128 || n_rot > idx_dim)) return false;
    constexpr int BlockSize = 256;
    constexpr int HD = 256;
    constexpr int ID = 128;
    constexpr int VPL = HD / WARP;
    constexpr float kNorm256 = 0.0625f;
    const MRope mtab = mrope_for(n_rot);
    const RopeTab tab = n_rot == 64 ? rope_table_for(rope) : RopeTab{};
    const float theta_scale = std::pow((float) rope.freq_base, -2.0f / (float) n_rot);
    const bool scaled = rope.type != RopeScalingType::None;
    const RopeKernelArgs ka = rope.kernel_args(n_rot);
    const int total_wgs = n_q_rows + (has_qi ? n_qi_rows : 0);
    sycl::queue& q = queue_for(stream);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(sycl::range<1>(8), h);
        sycl::local_accessor<float, 1> s_buf(sycl::range<1>(HD), h);
        h.parallel_for(
            sycl::nd_range<1>((size_t) total_wgs * BlockSize, BlockSize),
            [=](sycl::nd_item<1> it) [[sycl::reqd_work_group_size(BlockSize), sycl::reqd_sub_group_size(WARP)]] {
                const auto grp = it.get_group();
                const sycl::sub_group sg = it.get_sub_group();
                const int tid = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int warp = (int) sg.get_group_linear_id();
                const int wg = (int) it.get_group(0);
                const int half = n_rot / 2;

                if (wg < n_q_rows) {
                    const float* in = qfull + (size_t) wg * (size_t) (2 * HD);
                    float* o = qcur + (size_t) wg * HD;
                    const float x_tid = in[tid];
                    float partial = x_tid * x_tid;
                    const float x_hi = tid < half ? in[tid + half] : 0.0f;
                    for (int offset = 16; offset; offset >>= 1)
                        partial += strata_shfl_xor(sg, partial, offset);
                    if (lane == 0) sums[warp] = partial;
                    sycl::group_barrier(grp);
                    partial = lane < 8 ? sums[lane] : 0.0f;
                    for (int offset = 16; offset; offset >>= 1)
                        partial += strata_shfl_xor(sg, partial, offset);
                    const float scale = sycl::rsqrt(partial * (1.0f / (float) HD) + eps);
                    if (tid >= n_rot) {
                        s_buf[tid] = scale * x_tid * q_gamma[tid];
                    } else if (tid < half) {
                        const float a = scale * x_tid * q_gamma[tid];
                        const float b = scale * x_hi * q_gamma[tid + half];
                        const int p = mrope_pos(mtab, pos_q[wg], tid);
                        float c, s_ang;
                        if (!rope_tab_cs(tab, p, tid, c, s_ang)) {
                            rope_cos_sin((float) p * sycl::pow(theta_scale, (float) tid), scaled, ka, tid, c, s_ang);
                        }
                        s_buf[tid] = a * c - b * s_ang;
                        s_buf[tid + half] = a * s_ang + b * c;
                    }
                    sycl::group_barrier(grp);
                    if (warp == 0) {
                        float reg[VPL];
#pragma unroll
                        for (int i = 0; i < VPL; ++i) {
                            const int d = i * WARP + lane;
                            const float v = s_buf[d];
                            reg[i] = i4r::flip(d) ? -v : v;
                        }
                        xe::hadamard_sub_group_block<HD, WARP>(sg, lane, reg);
#pragma unroll
                        for (int i = 0; i < VPL; ++i) o[i * WARP + lane] = reg[i] * kNorm256;
                    }
                    return;
                }

                const int row = wg - n_q_rows;
                float* io = qidx + (size_t) row * ID;
                const float x_tid = tid < ID ? io[tid] : 0.0f;
                float partial = tid < ID ? (x_tid * x_tid) : 0.0f;
                const float x_hi = tid < half ? io[tid + half] : 0.0f;
                for (int offset = 16; offset; offset >>= 1)
                    partial += strata_shfl_xor(sg, partial, offset);
                if (lane == 0) sums[warp] = partial;
                sycl::group_barrier(grp);
                partial = lane < 8 ? sums[lane] : 0.0f;
                for (int offset = 16; offset; offset >>= 1)
                    partial += strata_shfl_xor(sg, partial, offset);
                const float scale = sycl::rsqrt(partial * (1.0f / (float) ID) + eps);
                if (tid >= n_rot && tid < ID) {
                    io[tid] = scale * x_tid * qi_gamma[tid];
                } else if (tid < half) {
                    const float a = scale * x_tid * qi_gamma[tid];
                    const float b = scale * x_hi * qi_gamma[tid + half];
                    const int p = mrope_pos(mtab, pos_qi[row], tid);
                    float c, s_ang;
                    if (!rope_tab_cs(tab, p, tid, c, s_ang)) {
                        rope_cos_sin((float) p * sycl::pow(theta_scale, (float) tid), scaled, ka, tid, c, s_ang);
                    }
                    io[tid] = a * c - b * s_ang;
                    io[tid + half] = a * s_ang + b * c;
                }
            });
    });
    return true;
}

bool fwht_i4r_inv_gate_hadquant_v2(const float* attn, const float* qfull, float* out_gated_opt, int n_tok, int n_head,
                                   int head_dim, int fwht_block, const float* smooth_inv, const uint8_t* sign_u8,
                                   int8_t* xq_out, float* xs_out, void* stream) {
    if (n_tok < 1 || n_head < 1 || head_dim != 256 || !attn || !qfull || !xq_out || !xs_out || !stream) return false;
    if (fwht_block != 0 && fwht_block != 128 && fwht_block != 256) return false;
    sycl::queue& q = queue_for(stream);
    const int sg = xe::hadamard_sub_group_width(q.get_device(), 256);
    if (sg != 16 && sg != 32) return false;
    const float inv_sqrt_b = fwht_block > 0 ? (1.0f / std::sqrt((float) fwht_block)) : 1.0f;
    if (sg == 16) {
        if (fwht_block == 128)
            launch_inv_gate_hq<16, 128>(q, attn, qfull, out_gated_opt, n_tok, n_head, smooth_inv, sign_u8, xq_out,
                                        xs_out, inv_sqrt_b);
        else if (fwht_block == 256)
            launch_inv_gate_hq<16, 256>(q, attn, qfull, out_gated_opt, n_tok, n_head, smooth_inv, sign_u8, xq_out,
                                        xs_out, inv_sqrt_b);
        else
            launch_inv_gate_hq<16, 0>(q, attn, qfull, out_gated_opt, n_tok, n_head, smooth_inv, sign_u8, xq_out,
                                      xs_out, inv_sqrt_b);
    } else {
        if (fwht_block == 128)
            launch_inv_gate_hq<32, 128>(q, attn, qfull, out_gated_opt, n_tok, n_head, smooth_inv, sign_u8, xq_out,
                                        xs_out, inv_sqrt_b);
        else if (fwht_block == 256)
            launch_inv_gate_hq<32, 256>(q, attn, qfull, out_gated_opt, n_tok, n_head, smooth_inv, sign_u8, xq_out,
                                        xs_out, inv_sqrt_b);
        else
            launch_inv_gate_hq<32, 0>(q, attn, qfull, out_gated_opt, n_tok, n_head, smooth_inv, sign_u8, xq_out,
                                      xs_out, inv_sqrt_b);
    }
    return true;
}

}  // namespace strata::kernels
