// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/xe/kv_i4r.cpp - SYCL kernels for the rotated low-bit K/V cache (--kv i4r, i6r), after radiance's
// abi/rad_kv_i4r.h.
//
// - fwht_i4r: register-resident sub-group signed Sylvester Hadamard transform (adapts to SG16 / SG32 / SG64 from
//   device sub_group_sizes, with an SLM fallback) for head_dim 64, 128 and 256.
// - kv_append_i4r: one 32-lane sub-group per (token, plane, kv_head) row, holding HD/32 contiguous elements per lane,
//   evaluating all 16 clipping scale candidates in f32 with explicit FMAs and xor-butterfly lane reduction, then
//   packing low 4-bit nibbles, high 2-bit pairs (i6r, aligned 32-bit dword per 16-element chunk) and f16 scale (+ 2 B
//   zero padding) into VRAM, host copy and staging pools with zero SLM and zero work-group barriers.
// - kv_gather_i4r_step: dequantizes selected cells into FP16 scratch for the fallback qsa_attend_step path.
#include "strata/kernels/kv_i4r.hpp"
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
            if (r >= n_rows) return;   // uniform across the row's sub-group
            float* row = data + r * HD;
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
sycl::event launch_fwht_sg(sycl::queue& q, float* data, int64_t n_rows, float norm, bool inverse) {
    using K = FwhtI4rSgKernel<HD, SG>;
    const size_t groups = (size_t) ((n_rows + K::rows_per_group - 1) / K::rows_per_group);
    return q.parallel_for(sycl::nd_range<1>(groups * (size_t) K::WG_ITEMS, (size_t) K::WG_ITEMS),
                          K{data, n_rows, norm, inverse});
}

template<int HD>
sycl::event launch_fwht_slm(sycl::queue& q, float* data, int64_t n_rows, float norm, bool inverse) {
    constexpr int WG = HD < 128 ? HD : 128;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>(HD), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_rows * WG, WG), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            const int64_t r = (int64_t) it.get_group(0);
            float* row = data + r * HD;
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
sycl::event dispatch_fwht(sycl::queue& q, float* data, int64_t n_rows, bool inverse) {
    const float norm = 1.0f / std::sqrt((float) HD);
    const int sg = xe::hadamard_sub_group_width(q.get_device(), HD);
    if (sg == 16) return launch_fwht_sg<HD, 16>(q, data, n_rows, norm, inverse);
    if (sg == 32) return launch_fwht_sg<HD, 32>(q, data, n_rows, norm, inverse);
    if (sg == 64) return launch_fwht_sg<HD, 64>(q, data, n_rows, norm, inverse);
    return launch_fwht_slm<HD>(q, data, n_rows, norm, inverse);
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
    for (int m = 1; m < WARP; m <<= 1) am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, (size_t) m));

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
        for (int m = 1; m < WARP; m <<= 1) e += sycl::permute_group_by_xor(sg, e, (size_t) m);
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
            hi_word |= sycl::permute_group_by_xor(sg, hi_word, (size_t) o);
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

template<int HD, int BITS>
sycl::event launch_append(sycl::queue& q, const KvAppend& p, int kv_heads, int page_size, int planes,
                          int64_t cur_stride, const KvHostPools& host, const KvHostPools& stage) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    static_assert(BITS == 4 || BITS == 6);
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
            if (kv_is_sink_pos((int64_t) pos)) {
                uint16_t* sink_dst = is_v ? p.v_sink : p.k_sink;
                if (sink_dst != nullptr) {
                    const int64_t soff = kv_sink_row_offset((int64_t) pos, h, kv_heads, HD) + (int64_t) lane * VPL;
#pragma unroll
                    for (int k = 0; k < VPL; ++k) sink_dst[soff + k] = bf16_from_f32(y[k]);
                }
            }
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
                               const KvHostPools& host, const KvHostPools& stage, MRope mtab, RopeTab tab,
                               float theta_scale, bool scaled, RopeKernelArgs ka) {
    static_assert(HD == 64 || HD == 128 || HD == 256);
    static_assert(BITS == 4 || BITS == 6);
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
                    for (int m = 1; m < WARP; m <<= 1) ss += sycl::permute_group_by_xor(sg, ss, (size_t) m);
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
                if (kv_is_sink_pos((int64_t) pos)) {
                    uint16_t* sink_dst = is_v ? a.v_sink : a.k_sink;
                    if (sink_dst != nullptr) {
                        const int64_t soff = kv_sink_row_offset((int64_t) pos, h, kv_heads, HD) + (int64_t) lane * VPL;
#pragma unroll
                        for (int k = 0; k < VPL; ++k) sink_dst[soff + k] = bf16_from_f32(y[k]);
                    }
                }
                quantize_store_i4r_row<HD, BITS>(sg, lane, y, page, row, row_id, is_v, a.k_i4r, a.v_i4r, host, stage);
            }
        });
}

template<int HD, int BITS>
sycl::event dispatch_fused_rot(sycl::queue& q, const QkNormRopeFwhtKvI4r& a, int n_head, int kv_heads, int page_size,
                               const KvHostPools& host, const KvHostPools& stage) {
    const int n_rot = a.n_rot;
    const MRope mtab = n_rot > 0 ? mrope_for(n_rot) : MRope{};
    const RopeTab tab = n_rot == 64 ? rope_table_for(a.rope) : RopeTab{};
    const float theta_scale = n_rot > 0 ? std::pow((float) a.rope.freq_base, -2.0f / (float) n_rot) : 1.0f;
    const bool scaled = n_rot > 0 && a.rope.type != RopeScalingType::None;
    const RopeKernelArgs ka = n_rot > 0 ? a.rope.kernel_args(n_rot) : RopeKernelArgs{};
    if (n_rot == 0)
        return launch_fused_qk_kv<HD, BITS, 0>(q, a, n_head, kv_heads, page_size, host, stage, mtab, tab, theta_scale,
                                               scaled, ka);
    if (n_rot == 64)
        return launch_fused_qk_kv<HD, BITS, 64>(q, a, n_head, kv_heads, page_size, host, stage, mtab, tab, theta_scale,
                                                scaled, ka);
    return launch_fused_qk_kv<HD, BITS, HD>(q, a, n_head, kv_heads, page_size, host, stage, mtab, tab, theta_scale,
                                            scaled, ka);
}

template<int HD>
sycl::event dispatch_fused(sycl::queue& q, const QkNormRopeFwhtKvI4r& a, int n_head, int kv_heads, int page_size,
                           const KvHostPools& host, const KvHostPools& stage) {
    if (a.i4r_bits == 6) return dispatch_fused_rot<HD, 6>(q, a, n_head, kv_heads, page_size, host, stage);
    return dispatch_fused_rot<HD, 4>(q, a, n_head, kv_heads, page_size, host, stage);
}

template<int HD>
sycl::event dispatch_append(sycl::queue& q, const KvAppend& p, int kv_heads, int page_size, int planes,
                            int64_t cur_stride, const KvHostPools& host, const KvHostPools& stage) {
    if (p.i4r_bits == 6) return launch_append<HD, 6>(q, p, kv_heads, page_size, planes, cur_stride, host, stage);
    return launch_append<HD, 4>(q, p, kv_heads, page_size, planes, cur_stride, host, stage);
}

}  // namespace

void fwht_i4r(float* data, int64_t n_rows, int head_dim, bool inverse, void* stream) {
    if (n_rows <= 0) return;
    if (!kv_i4r_hd_ok(head_dim))
        throw core::DeviceError("fwht_i4r: head_dim " + std::to_string(head_dim) + " must be 64, 128 or 256");
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_fwht<256>(q, data, n_rows, inverse);
    else if (head_dim == 128) e = dispatch_fwht<128>(q, data, n_rows, inverse);
    else e = dispatch_fwht<64>(q, data, n_rows, inverse);
    finish(stream, e, "fwht_i4r");
}

void kv_append_i4r(const KvAppend& a, const QsaShapes& s, void* stream) {
    if (!kv_i4r_hd_ok(s.head_dim) || s.n_head_kv <= 0 || s.page_size <= 0)
        throw core::DeviceError("kv_append_i4r: head_dim " + std::to_string(s.head_dim) +
                                " must be 64, 128 or 256 with positive n_head_kv and page_size");
    if (!kv_i4r_bits_ok(a.i4r_bits))
        throw core::DeviceError("kv_append_i4r: i4r_bits must be 4 (i4r) or 6 (i6r)");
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
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_append<256>(q, a, kv_heads, page_size, planes, cur_stride, host, stage);
    else if (head_dim == 128) e = dispatch_append<128>(q, a, kv_heads, page_size, planes, cur_stride, host, stage);
    else e = dispatch_append<64>(q, a, kv_heads, page_size, planes, cur_stride, host, stage);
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
    const int row_b = i4r::row_bytes(head_dim, bits);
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
        if (kv_is_sink_pos(cell) && k_sink != nullptr && v_sink != nullptr) {
            const int64_t soff = kv_sink_row_offset(cell, h, kv_heads, head_dim) + d;
            kv = f32_from_bf16(k_sink[soff]);
            vv = f32_from_bf16(v_sink[soff]);
        } else {
            const long long page = (long long) page_table[cell / page_size];
            const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
            kv = i4r::value(k_i4r + row * (long long) row_b, head_dim, bits, d);
            vv = i4r::value(v_i4r + row * (long long) row_b, head_dim, bits, d);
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
    const int64_t n_pos = upto < kKvSinkTokens ? upto : kKvSinkTokens;
    const int kv_heads = (int) s.n_head_kv;
    const int head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    const int row_b = i4r::row_bytes(head_dim, bits);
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
        k_sink[soff] = bf16_from_f32(i4r::value(k_i4r + row * (int64_t) row_b, head_dim, bits, d));
        v_sink[soff] = bf16_from_f32(i4r::value(v_i4r + row * (int64_t) row_b, head_dim, bits, d));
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

void kv_i4r_unpack_int8(const uint8_t* k_i4r, const uint8_t* v_i4r, int bits, int64_t n_rows, int head_dim,
                        int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream) {
    if (n_rows <= 0) return;
    if (head_dim != 256 || !kv_i4r_bits_ok(bits) || !k_i4r || !v_i4r || !k_q || !v_q || !k_scale || !v_scale)
        throw core::DeviceError("kv_i4r_unpack_int8: invalid arguments");
    sycl::queue& q = queue_for(stream);
    const sycl::event e = bits == 6 ? launch_unpack_i4r_int8_256<6>(q, k_i4r, v_i4r, n_rows, k_q, v_q, k_scale, v_scale)
                                    : launch_unpack_i4r_int8_256<4>(q, k_i4r, v_i4r, n_rows, k_q, v_q, k_scale, v_scale);
    finish(stream, e, "kv_i4r_unpack_int8");
}

void qk_norm_rope_fwht_kv_i4r(const QkNormRopeFwhtKvI4r& a, const QsaShapes& s, void* stream) {
    if (a.n_tok < 1) return;
    if (!kv_i4r_hd_ok(s.head_dim) || s.n_head_kv <= 0 || s.page_size <= 0)
        throw core::DeviceError("qk_norm_rope_fwht_kv_i4r: head_dim must be 64, 128 or 256 with positive n_head_kv and page_size");
    if (!kv_i4r_bits_ok(a.i4r_bits))
        throw core::DeviceError("qk_norm_rope_fwht_kv_i4r: i4r_bits must be 4 (i4r) or 6 (i6r)");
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
    sycl::queue& q = queue_for(stream);
    sycl::event e;
    if (head_dim == 256) e = dispatch_fused<256>(q, a, n_head, kv_heads, page_size, host, stage);
    else if (head_dim == 128) e = dispatch_fused<128>(q, a, n_head, kv_heads, page_size, host, stage);
    else e = dispatch_fused<64>(q, a, n_head, kv_heads, page_size, host, stage);
    finish(stream, e, "qk_norm_rope_fwht_kv_i4r");
}

}  // namespace strata::kernels
