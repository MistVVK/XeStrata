// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the rotations to match the CPU reference and used DP4a for decode.
// src/kernels/xe/yskn.cpp - the products of a .yskn matrix (strata/kernels/yskn.hpp), written anew in SYCL from
// YASAKANI's a8_prologue.cuh (the activations' rotation and int8), lnord.cu (the codes through the int8 table, the
// integer sums) and q35_kernels.cu (the output's rotation).  The Hadamard butterflies pair the same elements in the
// same order as the CPU reference (artifact/yskn.cpp), so the rotations give the same floats.
#include "strata/kernels/yskn.hpp"
#include "yskn_mma.hpp"

#include "cuda_intrinsics.hpp"
#include "hadamard_device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/trellis.hpp"
#include "strata/kernels/yskn_sum.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_yskn
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

namespace ys = strata::kernels::yskn;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));   // one 16-byte access (sycl::uint4 is split on NVPTX)

constexpr int kGroup = 512;
constexpr int kStates = 4096;
constexpr float kInvSqrt512 = 0.044194173824159216f;
constexpr int kRowsWg = 64;   // a gemv / dequant work-group's rows: the device order's rows are a multiple of 64

sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void finish_launch(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

void check(const YsknDev& w, const char* what) {
    const bool bits_ok = (w.bits >= 4 && w.bits <= 8) || w.bits == 10;
    if (!w.words || !w.lut8 || !w.tau || !w.sign_in || w.rows <= 0 || w.rows % kRowsWg != 0 || w.cols <= 0 ||
        w.cols % kGroup != 0 || w.rows_used <= 0 || w.rows_used > w.rows || !bits_ok ||
        w.n_workers <= 0 || w.n_workers > w.cols / kGroup || (w.sign_out && w.rows % kGroup != 0))
        throw core::DeviceError(std::string(what) + ": invalid .yskn matrix");
}

// Orthonormal Sylvester 512-point FWHT over 64 work-items with strided-64 coalesced layout (element idx = lid + 64 * k):
// uses shared hadamard_lanes / hadamard_regs from hadamard_device.hpp for intra-sub-group and register stages and
// bank-conflict-free SLM for the remaining 1 (SG32) or 2 (SG16) cross-sub-group stages.  Two 512-float slots ping-pong
// across back-to-back calls (for SG16/SG32, each call's internal barrier drains the other slot, avoiding inter-WHT
// barriers in fused SwiGLU kernels).  Bit-exact with the CPU reference and hadamard_sub_group_block.
inline void fwht512_reg8(float (&r)[8], float* buf, int lid, int& ping, const sycl::nd_item<1>& it) {
    const auto sg = it.get_sub_group();
    const int sgs = (int) sg.get_local_linear_range();
    const auto grp = it.get_group();
    auto shfl_stage = [&](int d) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float peer = sycl::permute_group_by_xor(sg, r[k], (uint32_t) d);
            r[k] = (lid & d) == 0 ? (r[k] + peer) : (peer - r[k]);
        }
    };
    auto slm_stage = [&](int d, int slot_idx) {
        float* slot = buf + (size_t) slot_idx * kGroup;
#pragma unroll
        for (int k = 0; k < 8; ++k) slot[lid + 64 * k] = r[k];
        sycl::group_barrier(grp);
        const int peer_lid = lid ^ d;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float peer = slot[peer_lid + 64 * k];
            r[k] = (lid & d) == 0 ? (r[k] + peer) : (peer - r[k]);
        }
    };
    if (sgs == 32) {
        xe::hadamard_lanes<32, 8>(sg, lid & 31, r);
        slm_stage(32, ping);
        ping ^= 1;
    } else if (sgs == 16) {
        xe::hadamard_lanes<16, 8>(sg, lid & 15, r);
        slm_stage(16, 0);
        slm_stage(32, 1);
    } else {
        int p = 0;
        for (int d = 1; d < 64; d <<= 1) {
            if (d < sgs) {
                shfl_stage(d);
            } else {
                slm_stage(d, p);
                p ^= 1;
            }
        }
    }
    xe::hadamard_regs<8>(r);
}

inline int64_t device_compute_units(const sycl::device& d) {
    static core::PerDevice<int64_t> per_device;
    return per_device.get(d, [&d] { return (int64_t) d.get_info<sycl::info::device::max_compute_units>(); });
}

// The 512-point rotation in three forms; a kernel's body is written once over `R`:
// - Rot512Sg<SG>: one sub-group per block, element lane + SG * k in register k (hadamard_sub_group_block: 0 B local
//   memory, 0 work-group barriers); a 64-work-item work-group takes 64 / SG blocks.  Always used when SG == 64 (NV == 8),
//   and for single-array kernels once n_blocks saturates the device's compute units (>= 16 * max_compute_units; measured on
//   Arc Pro B70 [256 CU] and RTX 4070 [46 CU]: below saturation 64 threads/block with NV == 8 cuts serial latency 1.4-3.3x,
//   above saturation eliminating SLM + WG barriers speeds up yskn_act / yskn_rotate_out up to 1.25x on B70 and 1.09x on 4070).
// - Rot512Wg32<MultiWht>: 64 work-items = 2 x SG32 (NV == 8), hadamard_lanes<32, 8> + one SLM barrier + hadamard_regs<8>,
//   used for single-WHT kernels below SG saturation when SG32 is supported (2 KiB SLM) and for multi-WHT fused SwiGLU
//   kernels on SG32-only devices (4 KiB ping-pong SLM, 0 inter-WHT barriers).
// - Rot512Wg: 64 work-items at the device's natural sub-group width (NV == 8, 4 KiB ping-pong SLM, 0 inter-WHT barriers
//   for SG16/SG32), used for multi-WHT fused SwiGLU kernels on devices with narrow SG16 (avoids SIMD32 GRF doubling) and
//   as fallback for devices without SG32/SG64.
// All three run stages d = 1, 2, ..., 256 in Sylvester order, so the rotated values are bit-exact with the CPU reference.
template<int SG>
struct Rot512Sg {
    static constexpr int kNv = kGroup / SG, kStride = SG;
    sycl::sub_group sg;
    int lane;
    void wht(float (&v)[kNv]) const { xe::hadamard_sub_group_block<kGroup, SG>(sg, lane, v); }
    float max(float x) const { return sycl::reduce_over_group(sg, x, sycl::maximum<float>()); }
    void reuse() const {}
};

template<bool MultiWht>
struct Rot512Wg32 {
    static constexpr int kNv = 8, kStride = 64;
    sycl::nd_item<1> it;
    sycl::sub_group sg;
    float* buf;
    int lane;
    mutable int ping = 0;
    void wht(float (&v)[kNv]) const {
        xe::hadamard_lanes<32, kNv>(sg, lane & 31, v);
        float* slot = buf + (MultiWht ? (size_t) ping * kGroup : (size_t) 0);
#pragma unroll
        for (int k = 0; k < kNv; ++k) slot[lane + kStride * k] = v[k];
        sycl::group_barrier(it.get_group());
        const int peer = lane ^ 32;
        const bool hi = (lane & 32) != 0;
#pragma unroll
        for (int k = 0; k < kNv; ++k) {
            const float p = slot[peer + kStride * k];
            v[k] = hi ? (p - v[k]) : (v[k] + p);
        }
        xe::hadamard_regs<kNv>(v);
        if constexpr (MultiWht) ping ^= 1;
    }
    float max(float x) const { return sycl::reduce_over_group(it.get_group(), x, sycl::maximum<float>()); }
    void reuse() const {}   // MultiWht alternates two slots; each wht's barrier drains the previous slot
};

struct Rot512Wg {
    static constexpr int kNv = 8, kStride = 64;
    sycl::nd_item<1> it;
    float* buf;
    int lane;
    mutable int ping = 0;
    void wht(float (&v)[kNv]) const { fwht512_reg8(v, buf, lane, ping, it); }
    float max(float x) const { return sycl::reduce_over_group(it.get_group(), x, sycl::maximum<float>()); }
    void reuse() const {
        if ((int) it.get_sub_group().get_local_linear_range() < 16) sycl::group_barrier(it.get_group());
    }
};

// Named kernels rather than lambdas: the body of a width the device target does not compile is empty, and a
// lambda's captures would then differ between host and device.
template<int SG, class Body>
struct Rot512SgKernel {
    static constexpr int kWg = 64;
    Body body;
    int64_t n_blocks;

    [[sycl::reqd_sub_group_size(xe::kHadamardReqSg<SG>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<SG>()) {
            (void) it;
        } else {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t blk = (int64_t) it.get_group(0) * (kWg / SG) + (int64_t) sg.get_group_linear_id();
            if (blk < n_blocks) body(Rot512Sg<SG>{sg, (int) sg.get_local_linear_id()}, blk);   // uniform in sg
        }
    }
};

template<bool MultiWht, class Body>
struct Rot512Wg32Kernel {
    static constexpr int kWg = 64;
    Body body;
    sycl::local_accessor<float, 1> buf;

    [[sycl::reqd_sub_group_size(xe::kHadamardReqSg<32>)]]
    void operator()(sycl::nd_item<1> it) const {
        if constexpr (!xe::hadamard_sg_enabled<32>()) {
            (void) it;
        } else {
            body(Rot512Wg32<MultiWht>{it, it.get_sub_group(), &buf[0], (int) it.get_local_id(0)},
                 (int64_t) it.get_group(0));
        }
    }
};

template<int SG, class Body>
sycl::event rot512_sg_launch(sycl::queue& q, int64_t n_blocks, const Body& body) {
    using K = Rot512SgKernel<SG, Body>;
    constexpr int64_t per_wg = K::kWg / SG;
    const size_t groups = (size_t) ((n_blocks + per_wg - 1) / per_wg);
    return q.parallel_for(sycl::nd_range<1>(groups * K::kWg, K::kWg), K{body, n_blocks});
}

template<bool MultiWht, class Body>
sycl::event rot512_wg32_launch(sycl::queue& q, int64_t n_blocks, const Body& body) {
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>((size_t) (MultiWht ? 2 : 1) * kGroup), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_blocks * 64, 64), Rot512Wg32Kernel<MultiWht, Body>{body, buf});
    });
}

// body(R, blk) for each of n_blocks 512-element blocks.
// MultiWht=true denotes fused multi-WHT kernels (yskn_finish_*_swiglu_act) holding >= 2 live blocks per work-item.
template<bool MultiWht = false, class Body>
sycl::event rot512_launch(sycl::queue& q, int64_t n_blocks, const Body& body) {
    const auto d = q.get_device();
    if (xe::has_sub_group(d, 64)) return rot512_sg_launch<64>(q, n_blocks, body);
    if constexpr (!MultiWht) {
        if (n_blocks >= 16 * device_compute_units(d)) {
            const int sg = xe::hadamard_sub_group_width(d, kGroup);
            if (sg == 16) return rot512_sg_launch<16>(q, n_blocks, body);
            if (sg == 32) return rot512_sg_launch<32>(q, n_blocks, body);
        }
        if (xe::has_sub_group(d, 32)) return rot512_wg32_launch<false>(q, n_blocks, body);
    } else if (xe::has_sub_group(d, 32) && !xe::has_sub_group(d, 16)) {
        // On SG32-only devices (no narrow SG16 mode), static SG32 avoids dead SG16/generic branches and register spill.
        return rot512_wg32_launch<true>(q, n_blocks, body);
    }
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>((size_t) 2 * kGroup), h);
        h.parallel_for(sycl::nd_range<1>((size_t) n_blocks * 64, 64), [=](sycl::nd_item<1> it) {
            body(Rot512Wg{it, &buf[0], (int) it.get_local_id(0)}, (int64_t) it.get_group(0));
        });
    });
}

using strata::kernels::trellis::state_half_uniform;
using strata::kernels::trellis::state_of;

// DP4a decode: NT=1 specialization keeps T=1 register usage minimal (no spill even at K=10); NT=kYsknMaxRows handles
// multi-row windows up to 8 rows when matrix units are unavailable or slower.  dim 1 is rows so consecutive lanes in a
// sub-group read coalesced consecutive rows from device_order even when lw > 1; all K 16-byte chunks of a unit are
// issued upfront to hide DRAM latency (streaming one chunk at a time regressed T=1 decode 7-15% on RX 9060 XT).
inline uint32_t lno_word_at(const uint32_t* words, int nblk, int K, int s, int r, int wi) {
    const int tile16 = r >> 4, rr = (r >> 3) & 1, gi = r & 7;
    const int tig = wi / K, k = wi - tig * K;
    const int lane = (gi << 2) | tig;
    const int idx = rr * K + k;
    return words[((((size_t) tile16 * (size_t) nblk + (size_t) s) * (size_t) (K / 2) + (size_t) (idx >> 2)) * 32 +
                  (size_t) lane) *
                     4 +
                 (size_t) (idx & 3)];
}

template<int K, int NT>
sycl::event gemv_launch(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part) {
    const int rows = w.rows, cols = w.cols, G = cols / kGroup, nw = w.n_workers, nblk = cols / 256;
    const bool lno_packed = w.lno_packed && (K % 2 == 0);
    const int lw = nw % 4 == 0 ? 4 : nw % 2 == 0 ? 2 : 1;   // workers a work-group: one table load for more lanes
    const uint32_t* words = w.words;
    const uint16_t* lut8 = w.lut8;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> lut(sycl::range<1>(kStates), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) nw, (size_t) rows), sycl::range<2>((size_t) lw, kRowsWg)),
                       [=](sycl::nd_item<2> it) {
            const int lid = (int) (it.get_local_id(0) * kRowsWg + it.get_local_id(1));
            for (int i = lid; i < kStates; i += kRowsWg * lw) lut[i] = lut8[i];
            sycl::group_barrier(it.get_group());
            const int wk = (int) it.get_global_id(0), r = (int) it.get_global_id(1);
            const int g0 = (wk * G) / nw, g1 = ((wk + 1) * G) / nw;
            float fac[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float m = 0.f;
                if (NT == 1 || t < T)
                    for (int g = 0; g < G; ++g) m = sycl::fmax(m, alpha[t * G + g]);
                fac[t] = ys::fixed_factor(m);
            }
            int64_t acc[NT] = {};
            for (int g = g0; g < g1; ++g) {
                int dot[NT] = {};
                for (int s = 2 * g; s < 2 * g + 2; ++s) {
                    uint32_t u[4 * K];
                    if (lno_packed) {
#pragma unroll
                        for (int wi = 0; wi < 4 * K; ++wi) u[wi] = lno_word_at(words, nblk, K, s, r, wi);
                    } else {
#pragma unroll
                        for (int c = 0; c < K; ++c) {
                            const u32x4 v =
                                *reinterpret_cast<const u32x4*>(words + (((size_t) s * K + c) * rows + r) * 4);
                            u[4 * c] = v[0];
                            u[4 * c + 1] = v[1];
                            u[4 * c + 2] = v[2];
                            u[4 * c + 3] = v[3];
                        }
                    }
                    const int* xs = reinterpret_cast<const int*>(xq + (size_t) s * 256);
#pragma unroll
                    for (int m = 0; m < 64; ++m) {
                        const int wv = (int) ((uint32_t) lut[state_of<K>(u, 2 * m)] |
                                              ((uint32_t) lut[state_of<K>(u, 2 * m + 1)] << 16));
#pragma unroll
                        for (int t = 0; t < NT; ++t)
                            if (NT == 1 || t < T) dot[t] = xe::dp4a(wv, xs[(size_t) t * (cols / 4) + m], dot[t]);
                    }
                }
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (NT == 1 || t < T) acc[t] += ys::group_term(dot[t], ys::fixed_scale(alpha[t * G + g], fac[t]));
            }
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (NT == 1 || t < T) part[((size_t) wk * T + t) * rows + r] = acc[t];
        });
    });
}

template<int K>
sycl::event gemv_by_t(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part) {
    return T == 1 ? gemv_launch<K, 1>(q, w, xq, alpha, T, part) : gemv_launch<K, kYsknMaxRows>(q, w, xq, alpha, T, part);
}

// High-bandwidth SLM-LUT + coalesced-tile FP16 dequantization for prefill::Gemm:
// 128 lanes (half=0..1, n=0..63) per (64-row tile, unit s).  lut16 (16 KiB, L2-resident) is loaded into SLM as 4096
// uint32 pairs; each lane reads its unit words once with coalesced 16-byte loads from device_order (half the chunks
// for even K via state_half + 64-word carry in SLM), decodes 4 compact passes of 16 steps into a bank-conflict-free
// 64x33 SLM tile (8.45 KiB), and writes coalesced 16-byte u32x4 stores along cols.  Total SLM: 25,088 B (< 25 KiB).
constexpr size_t kDequantSlmBytes = kStates * 4 + kRowsWg * 33 * 4 + kRowsWg * 4;

template<int K>
sycl::event dequant_f16_slm(sycl::queue& q, const YsknDev& w, uint16_t* out, int s0, int S) {
    const int rows = w.rows, out_cols = S * 256, ntiles = rows / kRowsWg, nblk = w.cols / 256;
    const bool lno_packed = w.lno_packed && (K % 2 == 0);
    const uint32_t* words = w.words;
    const uint32_t* lut32_g = reinterpret_cast<const uint32_t*>(w.lut16);
    const uint16_t* sc16 = w.scale16;
    auto* out_u4 = reinterpret_cast<u32x4*>(out);
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> lut32(sycl::range<1>(kStates), h);
        sycl::local_accessor<uint32_t, 1> tile(sycl::range<1>((size_t) kRowsWg * 33), h);
        sycl::local_accessor<uint32_t, 1> prev(sycl::range<1>(kRowsWg), h);
        h.parallel_for(sycl::nd_range<1>((size_t) ntiles * (size_t) S * 128, 128), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0);
            const int gid = (int) it.get_group(0), rt = gid / S, sl = gid % S, s = s0 + sl, r0 = rt * kRowsWg;
            for (int i = lid; i < kStates; i += 128) lut32[i] = lut32_g[i];
            const int half = lid / kRowsWg, n = lid % kRowsWg, r = r0 + n;
            const float sc = f32_from_f16(sc16[r]);
            auto pack = [&](uint32_t st) -> uint32_t {
                const uint32_t p = lut32[st];
                const uint16_t h0 = f16_from_f32(f32_from_f16((uint16_t) (p & 0xFFFFu)) * sc);
                const uint16_t h1 = f16_from_f32(f32_from_f16((uint16_t) (p >> 16)) * sc);
                return (uint32_t) h0 | ((uint32_t) h1 << 16);
            };
            const int tbase = n * 33 + half * 16;
            if constexpr (K % 2 == 0) {
                constexpr int CH = K / 2;
                uint32_t u[2 * K + 1];
                if (lno_packed) {
                    const int wi0 = half * 2 * K;
#pragma unroll
                    for (int wi = 0; wi < 2 * K; ++wi) u[1 + wi] = lno_word_at(words, nblk, K, s, r, wi0 + wi);
                } else {
#pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(
                            words + (((size_t) s * K + (size_t) (half * CH + c)) * rows + r) * 4);
                        u[1 + 4 * c] = v[0];
                        u[1 + 4 * c + 1] = v[1];
                        u[1 + 4 * c + 2] = v[2];
                        u[1 + 4 * c + 3] = v[3];
                    }
                }
                if (half == 0) prev[n] = u[2 * K];
                sycl::group_barrier(it.get_group());
                u[0] = half != 0 ? prev[n] : 0u;
                for (int pass = 0; pass < 4; ++pass) {
                    const int j0 = pass * 16;
#pragma unroll
                    for (int jj = 0; jj < 16; ++jj)
                        tile[tbase + jj] = pack(state_half_uniform<K>(u, j0 + jj));
                    sycl::group_barrier(it.get_group());
                    for (int i = 0; i < 2; ++i) {
                        const int idx = lid + i * 128, rr = idx >> 2, cc = idx & 3;
                        const size_t base = ((size_t) (r0 + rr) * out_cols + (size_t) sl * 256) / 8 +
                                            (size_t) pass * 4 + (size_t) cc;
                        const int o0 = rr * 33 + cc * 4;
                        out_u4[base] = u32x4{tile[o0], tile[o0 + 1], tile[o0 + 2], tile[o0 + 3]};
                        const int o1 = o0 + 16;
                        out_u4[base + 16] = u32x4{tile[o1], tile[o1 + 1], tile[o1 + 2], tile[o1 + 3]};
                    }
                    sycl::group_barrier(it.get_group());
                }
            } else {
                uint32_t u[4 * K];
#pragma unroll
                for (int c = 0; c < K; ++c) {
                    const u32x4 v = *reinterpret_cast<const u32x4*>(words + (((size_t) s * K + c) * rows + r) * 4);
                    u[4 * c] = v[0];
                    u[4 * c + 1] = v[1];
                    u[4 * c + 2] = v[2];
                    u[4 * c + 3] = v[3];
                }
                sycl::group_barrier(it.get_group());
                for (int pass = 0; pass < 4; ++pass) {
                    const int jbase = half * 64 + pass * 16;
#pragma unroll
                    for (int jj = 0; jj < 16; ++jj) tile[tbase + jj] = pack(state_of<K>(u, jbase + jj));
                    sycl::group_barrier(it.get_group());
                    for (int i = 0; i < 2; ++i) {
                        const int idx = lid + i * 128, rr = idx >> 2, cc = idx & 3;
                        const size_t base = ((size_t) (r0 + rr) * out_cols + (size_t) sl * 256) / 8 +
                                            (size_t) pass * 4 + (size_t) cc;
                        const int o0 = rr * 33 + cc * 4;
                        out_u4[base] = u32x4{tile[o0], tile[o0 + 1], tile[o0 + 2], tile[o0 + 3]};
                        const int o1 = o0 + 16;
                        out_u4[base + 16] = u32x4{tile[o1], tile[o1 + 1], tile[o1 + 2], tile[o1 + 3]};
                    }
                    sycl::group_barrier(it.get_group());
                }
            }
        });
    });
}

// the output's rotation of T rows of `rows` values: prep(t) once per thread, value(t, r, ctx) in the rotated basis,
// then H over each 512 rows, the signs, the engine's rows (perm_out); without signs, the values as they are
template<class Prep, class Value>
sycl::event rotate_out_launch(sycl::queue& q, const YsknDev& w, int T, float* y, int64_t ldy, Prep prep, Value value,
                              bool add = false) {
    const int rows = w.rows, used = w.rows_used;
    const int8_t* so = w.sign_out;
    const int32_t* perm = w.perm_out;
    if (!so) {
        constexpr size_t kWg = 256;
        const size_t r_pad = ((size_t) rows + kWg - 1) / kWg * kWg;
        return q.submit([&](sycl::handler& h) {
            sycl::local_accessor<decltype(prep(0)), 1> s_ctx(sycl::range<1>(1), h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) T, r_pad), sycl::range<2>(1, kWg)),
                           [=](sycl::nd_item<2> it) {
                const int t = (int) it.get_global_id(0);
                const int r = (int) it.get_global_id(1);
                if (it.get_local_id(1) == 0) s_ctx[0] = prep(t);
                sycl::group_barrier(it.get_group());
                if (r < used) {
                    float& dst = y[(size_t) t * ldy + (perm ? perm[r] : r)];
                    const float v = value(t, r, s_ctx[0]);
                    dst = add ? (dst + v) : v;
                }
            });
        });
    }
    const int nb = rows / kGroup;
    return rot512_launch(q, (int64_t) T * nb, [=](const auto& R, int64_t blk) {
        using Rot = std::decay_t<decltype(R)>;
        const int t = (int) (blk / nb), b = (int) (blk % nb);
        const auto ctx = prep(t);
        float r[Rot::kNv];
        const int rbase = b * kGroup + R.lane;
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) r[k] = value(t, rbase + Rot::kStride * k, ctx);
        R.wht(r);
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) {
            const int rr = rbase + Rot::kStride * k;
            if (rr < used) {
                float& dst = y[(size_t) t * ldy + (perm ? perm[rr] : rr)];
                const float v = (r[k] * kInvSqrt512) * (float) so[rr];
                dst = add ? (dst + v) : v;
            }
        }
    });
}

template<typename InT>
void yskn_act_impl(const YsknDev& w, const InT* x, int64_t ldx, int T, int8_t* xq, float* alpha, void* stream,
                   const char* what) {
    check(w, what);
    if (!x || !xq || !alpha || T <= 0) throw core::DeviceError(std::string(what) + ": invalid arguments");
    auto& q = queue_for(stream);
    const int cols = w.cols, G = cols / kGroup;
    const int8_t* si = w.sign_in;
    const int32_t* perm = w.perm_in;
    const auto e = rot512_launch(q, (int64_t) T * G, [=](const auto& R, int64_t blk) {
        using Rot = std::decay_t<decltype(R)>;
        const int t = (int) (blk / G), g = (int) (blk % G);
        const int cbase = g * kGroup + R.lane;
        float r[Rot::kNv];
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) {
            const int c = cbase + Rot::kStride * k;
            const InT raw = x[(size_t) t * ldx + (perm ? perm[c] : c)];
            const float v = std::is_same_v<InT, float> ? (float) raw : f32_from_f16((uint16_t) raw);
            r[k] = v * (float) si[c];
        }
        R.wht(r);
        float lmax = 0.f;
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) {
            r[k] = f32_from_f16(f16_from_f32(r[k] * kInvSqrt512));
            lmax = sycl::fmax(lmax, sycl::fabs(r[k]));
        }
        const float a = R.max(lmax) / 127.f;
        if (R.lane == 0) alpha[t * G + g] = a;
        int8_t* xq_dst = xq + (size_t) t * cols + (size_t) g * kGroup + R.lane;
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) {
            const int qi = a > 0.f ? (int) sycl::rint(r[k] / a) : 0;
            xq_dst[(size_t) k * Rot::kStride] = (int8_t) sycl::clamp(qi, -127, 127);
        }
    });
    finish_launch(stream, e, what);
}

}  // namespace

void yskn_act(const YsknDev& w, const float* x, int64_t ldx, int T, int8_t* xq, float* alpha, void* stream) {
    yskn_act_impl(w, x, ldx, T, xq, alpha, stream, "yskn_act");
}

void yskn_act_f16(const YsknDev& w, const uint16_t* x16, int64_t ldx, int T, int8_t* xq, float* alpha, void* stream) {
    yskn_act_impl(w, x16, ldx, T, xq, alpha, stream, "yskn_act_f16");
}

void yskn_gemv(const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part, void* stream) {
    check(w, "yskn_gemv");
    if (!xq || !alpha || !part || T <= 0 || T > kYsknMaxRows) throw core::DeviceError("yskn_gemv: invalid arguments");
    auto& q = queue_for(stream);
    sycl::event e;
    switch (w.bits) {
        case 4: e = gemv_by_t<4>(q, w, xq, alpha, T, part); break;
        case 5: e = gemv_by_t<5>(q, w, xq, alpha, T, part); break;
        case 6: e = gemv_by_t<6>(q, w, xq, alpha, T, part); break;
        case 7: e = gemv_by_t<7>(q, w, xq, alpha, T, part); break;
        case 10: e = gemv_by_t<10>(q, w, xq, alpha, T, part); break;
        default: e = gemv_by_t<8>(q, w, xq, alpha, T, part); break;
    }
    finish_launch(stream, e, "yskn_gemv");
}

void yskn_finish(const YsknDev& w, const int64_t* part, const float* alpha, int T, float* y, int64_t ldy, void* stream,
                 bool add) {
    check(w, "yskn_finish");
    if (!part || !alpha || !y || T <= 0 || T > kWindowMaxT) throw core::DeviceError("yskn_finish: invalid arguments");
    auto& q = queue_for(stream);
    const int rows = w.rows, G = w.cols / kGroup, nw = w.n_workers;
    const float* tau = w.tau;
    const auto prep_m = [=](int t) {
        float m = 0.f;
        for (int g = 0; g < G; ++g) m = sycl::fmax(m, alpha[t * G + g]);
        return m;
    };
    const auto e =
        nw == 1
            ? rotate_out_launch(
                  q, w, T, y, ldy, prep_m,
                  [=](int t, int r, float m) { return ys::finish(part[(size_t) t * rows + r], m, tau[r]); }, add)
            : rotate_out_launch(
                  q, w, T, y, ldy, prep_m,
                  [=](int t, int r, float m) {
                      int64_t acc = 0;
                      for (int k = 0; k < nw; ++k) acc += part[((size_t) k * T + t) * rows + r];
                      return ys::finish(acc, m, tau[r]);
                  },
                  add);
    finish_launch(stream, e, "yskn_finish");
}

void yskn_finish_gate_up_swiglu_act(const YsknDev& gate_w, const int64_t* part_gate, const YsknDev& up_w,
                                    const int64_t* part_up, const float* alpha_in, const YsknDev& down_w, int T,
                                    int8_t* xq_down, float* alpha_down, void* stream) {
    check(gate_w, "yskn_finish_gate_up_swiglu_act(gate)");
    check(up_w, "yskn_finish_gate_up_swiglu_act(up)");
    check(down_w, "yskn_finish_gate_up_swiglu_act(down)");
    if (!part_gate || !part_up || !alpha_in || !xq_down || !alpha_down || T <= 0 || T > kWindowMaxT ||
        gate_w.perm_out != nullptr || up_w.perm_out != nullptr || down_w.perm_in != nullptr ||
        gate_w.rows != gate_w.rows_used || up_w.rows != up_w.rows_used || gate_w.rows != up_w.rows ||
        up_w.rows != down_w.cols || gate_w.cols != up_w.cols)
        throw core::DeviceError("yskn_finish_gate_up_swiglu_act: invalid arguments");
    auto& q = queue_for(stream);
    const int rows = up_w.rows, G_in = up_w.cols / kGroup;
    const int nw_g = gate_w.n_workers, nw_u = up_w.n_workers;
    const int cols_d = down_w.cols, G_d = cols_d / kGroup;
    const float* gate_tau = gate_w.tau;
    const float* up_tau = up_w.tau;
    const int8_t* gate_so = gate_w.sign_out;
    const int8_t* up_so = up_w.sign_out;
    const int8_t* down_si = down_w.sign_in;
    const auto e = rot512_launch<true>(q, (int64_t) T * G_d, [=](const auto& R, int64_t blk) {
#pragma clang fp contract(off)
        using Rot = std::decay_t<decltype(R)>;
        constexpr int NV = Rot::kNv, S = Rot::kStride;
        const int t = (int) (blk / G_d), g = (int) (blk % G_d);
        const int cbase = g * kGroup + R.lane;
        float m_in = 0.f;
        for (int gi = 0; gi < G_in; ++gi) m_in = sycl::fmax(m_in, alpha_in[t * G_in + gi]);
        float gv[NV], uv[NV];
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int rr = cbase + S * k;
            int64_t ag = 0, au = 0;
            if (nw_g == 1) ag = part_gate[(size_t) t * rows + rr];
            else
                for (int wk = 0; wk < nw_g; ++wk) ag += part_gate[((size_t) wk * T + t) * rows + rr];
            if (nw_u == 1) au = part_up[(size_t) t * rows + rr];
            else
                for (int wk = 0; wk < nw_u; ++wk) au += part_up[((size_t) wk * T + t) * rows + rr];
            gv[k] = ys::finish(ag, m_in, gate_tau[rr]);
            uv[k] = ys::finish(au, m_in, up_tau[rr]);
        }
        if (gate_so != nullptr) {
            R.wht(gv);
#pragma unroll
            for (int k = 0; k < NV; ++k) gv[k] = (gv[k] * kInvSqrt512) * (float) gate_so[cbase + S * k];
            R.reuse();
        }
        if (up_so != nullptr) {
            R.wht(uv);
#pragma unroll
            for (int k = 0; k < NV; ++k) uv[k] = (uv[k] * kInvSqrt512) * (float) up_so[cbase + S * k];
            R.reuse();
        }
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int c = cbase + S * k;
            const float glu = gv[k] / (1.0f + sycl::exp(-gv[k])) * uv[k];
            gv[k] = glu * (float) down_si[c];
        }
        R.wht(gv);
        float lmax = 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            gv[k] = f32_from_f16(f16_from_f32(gv[k] * kInvSqrt512));
            lmax = sycl::fmax(lmax, sycl::fabs(gv[k]));
        }
        const float a = R.max(lmax) / 127.f;
        if (R.lane == 0) alpha_down[t * G_d + g] = a;
        int8_t* xq_dst = xq_down + (size_t) t * cols_d + (size_t) g * kGroup + R.lane;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int qi = a > 0.f ? (int) sycl::rint(gv[k] / a) : 0;
            xq_dst[(size_t) k * S] = (int8_t) sycl::clamp(qi, -127, 127);
        }
    });
    finish_launch(stream, e, "yskn_finish_gate_up_swiglu_act");
}

void yskn_finish_swiglu_act(const YsknDev& up, const int64_t* part_up, const float* alpha_in, const float* gate,
                            int64_t ld_gate, const YsknDev& down, int T, int8_t* xq_down, float* alpha_down,
                            void* stream) {
    check(up, "yskn_finish_swiglu_act(up)");
    check(down, "yskn_finish_swiglu_act(down)");
    if (!part_up || !alpha_in || !gate || !xq_down || !alpha_down || T <= 0 || T > kWindowMaxT ||
        up.perm_out != nullptr || down.perm_in != nullptr || up.rows != up.rows_used || up.rows != down.cols)
        throw core::DeviceError("yskn_finish_swiglu_act: invalid arguments");
    auto& q = queue_for(stream);
    const int rows = up.rows, G_in = up.cols / kGroup, nw_up = up.n_workers;
    const int cols_d = down.cols, G_d = cols_d / kGroup;
    const float* up_tau = up.tau;
    const int8_t* up_so = up.sign_out;
    const int8_t* down_si = down.sign_in;
    const auto e = rot512_launch<true>(q, (int64_t) T * G_d, [=](const auto& R, int64_t blk) {
#pragma clang fp contract(off)
        using Rot = std::decay_t<decltype(R)>;
        constexpr int NV = Rot::kNv, S = Rot::kStride;
        const int t = (int) (blk / G_d), g = (int) (blk % G_d);
        const int cbase = g * kGroup + R.lane;
        float m_in = 0.f;
        for (int gi = 0; gi < G_in; ++gi) m_in = sycl::fmax(m_in, alpha_in[t * G_in + gi]);
        float u[NV];
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int rr = cbase + S * k;
            int64_t acc = 0;
            for (int wk = 0; wk < nw_up; ++wk) acc += part_up[((size_t) wk * T + t) * rows + rr];
            u[k] = ys::finish(acc, m_in, up_tau[rr]);
        }
        if (up_so != nullptr) {
            R.wht(u);
#pragma unroll
            for (int k = 0; k < NV; ++k) u[k] = (u[k] * kInvSqrt512) * (float) up_so[cbase + S * k];
            R.reuse();
        }
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int c = cbase + S * k;
            const float gv = gate[(size_t) t * ld_gate + c];
            const float glu = gv / (1.0f + sycl::exp(-gv)) * u[k];
            u[k] = glu * (float) down_si[c];
        }
        R.wht(u);
        float lmax = 0.f;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            u[k] = f32_from_f16(f16_from_f32(u[k] * kInvSqrt512));
            lmax = sycl::fmax(lmax, sycl::fabs(u[k]));
        }
        const float a = R.max(lmax) / 127.f;
        if (R.lane == 0) alpha_down[t * G_d + g] = a;
        int8_t* xq_dst = xq_down + (size_t) t * cols_d + (size_t) g * kGroup + R.lane;
#pragma unroll
        for (int k = 0; k < NV; ++k) {
            const int qi = a > 0.f ? (int) sycl::rint(u[k] / a) : 0;
            xq_dst[(size_t) k * S] = (int8_t) sycl::clamp(qi, -127, 127);
        }
    });
    finish_launch(stream, e, "yskn_finish_swiglu_act");
}

size_t yskn_scratch_bytes(const YsknDev& w, int T) {
    (void) T;   // sized for the widest window (kYsknMmaRows rows), or 512-row direct-GEMM activations
    const size_t rows = (size_t) kYsknMmaRows;
    const size_t q = (rows * (size_t) w.cols + 255) / 256 * 256;
    const size_t a = (rows * (size_t) (w.cols / kGroup) * 4 + 255) / 256 * 256;
    const size_t base = q + a + (size_t) w.n_workers * rows * (size_t) w.rows * 8;
    const size_t gemm_q = ((size_t) 512 * (size_t) w.cols + 255) / 256 * 256;
    const size_t gemm_a = ((size_t) 512 * (size_t) (w.cols / kGroup) * 4 + 255) / 256 * 256;
    return std::max(base, gemm_q + gemm_a);
}

namespace {
struct NvI8PromptBuf {
    std::mutex mu;
    sycl::context ctx;
    bool has_ctx = false;
    uint8_t* w8 = nullptr;
    size_t w8_cap = 0;
    uint8_t* xq = nullptr;
    size_t xq_cap = 0;
    float* yrot = nullptr;
    size_t yrot_cap = 0;
    ~NvI8PromptBuf() {
        if (!has_ctx) return;
        if (w8) sycl::free(w8, ctx);
        if (xq) sycl::free(xq, ctx);
        if (yrot) sycl::free(yrot, ctx);
    }
    uint8_t* ensure(sycl::queue& q, uint8_t*& ptr, size_t& cap, size_t need) {
        std::lock_guard<std::mutex> lock(mu);
        if (cap >= need) return ptr;
        size_t fb = 0, tb = 0;
        if (gpu::mem_info(&fb, &tb) && fb + cap < need + (256ull << 20)) return nullptr;
        q.wait_and_throw();
        if (ptr) {
            sycl::free(ptr, ctx);
            ptr = nullptr;
            cap = 0;
        }
        uint8_t* p = static_cast<uint8_t*>(sycl::malloc_device(need, q));
        if (!p) return nullptr;
        ctx = q.get_context();
        has_ctx = true;
        ptr = p;
        cap = need;
        return ptr;
    }
    uint8_t* ensure_w8(sycl::queue& q, size_t need) { return ensure(q, w8, w8_cap, need); }
    uint8_t* ensure_xq(sycl::queue& q, size_t need) { return ensure(q, xq, xq_cap, need); }
    float* ensure_yrot(sycl::queue& q, size_t need_bytes) {
        std::lock_guard<std::mutex> lock(mu);
        if (yrot_cap >= need_bytes) return yrot;
        size_t fb = 0, tb = 0;
        if (gpu::mem_info(&fb, &tb) && fb + yrot_cap < need_bytes + (256ull << 20)) return nullptr;
        q.wait_and_throw();
        if (yrot) {
            sycl::free(yrot, ctx);
            yrot = nullptr;
            yrot_cap = 0;
        }
        float* p = static_cast<float*>(sycl::malloc_device(need_bytes, q));
        if (!p) return nullptr;
        ctx = q.get_context();
        has_ctx = true;
        yrot = p;
        yrot_cap = need_bytes;
        return yrot;
    }
};

NvI8PromptBuf& nv_i8_buf(sycl::queue& q) {
    static core::PerDevice<std::shared_ptr<NvI8PromptBuf>> per;
    return *per.get(q.get_device(), [] { return std::make_shared<NvI8PromptBuf>(); });
}

template<typename InT>
bool try_direct_nv_gemm(const YsknDev& w, const InT* x, int64_t ldx, int T, float* y, int64_t ldy, void* scratch,
                        void* stream) {
    if (T <= kYsknMmaRows) return false;
    auto& q = queue_for(stream);
    if (xe::yskn_mma_shape(q) != 4 || !yskn_mma_take(kYsknMmaRows, stream)) return false;
    const size_t avail = yskn_scratch_bytes(w, T);
    const size_t per_row = (size_t) w.cols + (size_t) (w.cols / kGroup) * 4;
    int chunk = (int) std::min<size_t>((size_t) T, std::min<size_t>(512, (avail > 512 ? avail - 512 : 0) / per_row));
    if (chunk >= 64) chunk = (chunk / 64) * 64;
    if (chunk <= kYsknMmaRows) return false;

    const bool need_rot = w.sign_out != nullptr;
    const bool inplace_rot = need_rot && w.perm_out == nullptr && w.rows_used == w.rows && ldy == w.rows;

    // For large prompt batches (T > 128), pre-decode weights once into m16n8k32 INT8 tiles (1 byte/weight) and run
    // the double-buffered cp.async INT8 tensor-core GEMM over as many rows as fit (up to 4096 rows/launch so L2
    // swizzling reads w8 from DRAM only once).
    uint8_t* w8 = (T > 128) ? nv_i8_buf(q).ensure_w8(q, (size_t) w.rows * (size_t) w.cols) : nullptr;
    uint8_t* act_base = static_cast<uint8_t*>(scratch);
    if (w8 != nullptr && T > chunk) {
        const int want = std::min(T, (need_rot && !inplace_rot) ? 1024 : 4096);
        const size_t qb_big = ((size_t) want * (size_t) w.cols + 255) / 256 * 256;
        const size_t ab_big = ((size_t) want * (size_t) (w.cols / kGroup) * 4 + 255) / 256 * 256;
        if (uint8_t* big = nv_i8_buf(q).ensure_xq(q, qb_big + ab_big)) {
            act_base = big;
            chunk = want;
        }
    }

    float* yrot_buf = nullptr;
    if (need_rot && !inplace_rot) {
        yrot_buf = nv_i8_buf(q).ensure_yrot(q, (size_t) chunk * (size_t) w.rows * sizeof(float));
        if (!yrot_buf) return false;
    }

    const size_t qb = ((size_t) chunk * (size_t) w.cols + 255) / 256 * 256;
    auto* xq = reinterpret_cast<int8_t*>(act_base);
    auto* alpha = reinterpret_cast<float*>(act_base + qb);

    if (w8 != nullptr) {
        const auto ed = xe::yskn_nv_dequant_i8(q, w, w8);
        finish_launch(stream, ed, "yskn_nv_dequant_i8");
    }

    for (int t0 = 0; t0 < T; t0 += chunk) {
        const int n = std::min(chunk, T - t0);
        yskn_act_impl(w, x + (size_t) t0 * ldx, ldx, n, xq, alpha, stream, "yskn_proj_direct");
        float* yt = y + (size_t) t0 * ldy;
        float* dst = (need_rot && !inplace_rot) ? yrot_buf : yt;
        const int64_t dst_ld = (need_rot && !inplace_rot) ? (int64_t) w.rows : ldy;
        const auto e = (w8 != nullptr)
                           ? xe::yskn_nv_i8_gemm(q, w, w8, xq, alpha, n, dst, dst_ld, !need_rot)
                           : xe::yskn_nv_gemm_direct(q, w, xq, alpha, n, dst, dst_ld, !need_rot);
        finish_launch(stream, e, w8 != nullptr ? "yskn_nv_i8_gemm" : "yskn_nv_gemm_direct");
        if (need_rot) yskn_rotate_out(w, dst, n, yt, ldy, stream);
    }
    return true;
}
}  // namespace

void yskn_proj(const YsknDev& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, void* scratch, void* stream) {
    if (T <= 0 || !scratch) throw core::DeviceError("yskn_proj: invalid arguments");
    if (try_direct_nv_gemm(w, x, ldx, T, y, ldy, scratch, stream)) return;
    const YsknScratch s = yskn_scratch_parts(w, scratch);
    for (int t0 = 0; t0 < T;) {
        const int rem = T - t0;
        const int n = yskn_mma_take(std::min(rem, kYsknMmaRows), stream) ? std::min(rem, kYsknMmaRows)
                                                                        : std::min(rem, kYsknMaxRows);
        yskn_act(w, x + (size_t) t0 * ldx, ldx, n, s.xq, s.alpha, stream);
        yskn_gemv_auto(w, s.xq, s.alpha, n, s.part, stream);
        yskn_finish(w, s.part, s.alpha, n, y + (size_t) t0 * ldy, ldy, stream);
        t0 += n;
    }
}

void yskn_proj_f16(const YsknDev& w, const uint16_t* x16, int64_t ldx, int T, float* y, int64_t ldy, void* scratch,
                   void* stream) {
    if (T <= 0 || !scratch) throw core::DeviceError("yskn_proj_f16: invalid arguments");
    if (try_direct_nv_gemm(w, x16, ldx, T, y, ldy, scratch, stream)) return;
    const YsknScratch s = yskn_scratch_parts(w, scratch);
    for (int t0 = 0; t0 < T;) {
        const int rem = T - t0;
        const int n = yskn_mma_take(std::min(rem, kYsknMmaRows), stream) ? std::min(rem, kYsknMmaRows)
                                                                        : std::min(rem, kYsknMaxRows);
        yskn_act_f16(w, x16 + (size_t) t0 * ldx, ldx, n, s.xq, s.alpha, stream);
        yskn_gemv_auto(w, s.xq, s.alpha, n, s.part, stream);
        yskn_finish(w, s.part, s.alpha, n, y + (size_t) t0 * ldy, ldy, stream);
        t0 += n;
    }
}

void yskn_dequant_f16_slice(const YsknDev& w, int col0, int col_count, uint16_t* out, void* stream) {
    check(w, "yskn_dequant_f16_slice");
    if (!w.lut16 || !w.scale16 || !out || col0 < 0 || col_count <= 0 || col0 % 256 != 0 || col_count % 256 != 0 ||
        col0 + col_count > w.cols)
        throw core::DeviceError("yskn_dequant_f16_slice: invalid arguments");
    auto& q = queue_for(stream);
    const auto d = q.get_device();
    const int s0 = col0 / 256, S = col_count / 256;
    if (d.get_info<sycl::info::device::local_mem_size>() >= kDequantSlmBytes &&
        d.get_info<sycl::info::device::max_work_group_size>() >= 128) {
        sycl::event e;
        switch (w.bits) {
            case 4: e = dequant_f16_slm<4>(q, w, out, s0, S); break;
            case 5: e = dequant_f16_slm<5>(q, w, out, s0, S); break;
            case 6: e = dequant_f16_slm<6>(q, w, out, s0, S); break;
            case 7: e = dequant_f16_slm<7>(q, w, out, s0, S); break;
            case 10: e = dequant_f16_slm<10>(q, w, out, s0, S); break;
            default: e = dequant_f16_slm<8>(q, w, out, s0, S); break;
        }
        finish_launch(stream, e, "yskn_dequant_f16_slice");
        return;
    }
    const int rows = w.rows, K = w.bits, nblk = w.cols / 256;
    const bool lno_packed = w.lno_packed && (K % 2 == 0);
    const uint32_t* words = w.words;
    const uint16_t* lut16 = w.lut16;
    const uint16_t* sc16 = w.scale16;
    const auto e = q.parallel_for(sycl::range<1>((size_t) rows * S * 128), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const int j = (int) (i % 128), sl = (int) (i / 128 % S), s = s0 + sl, r = (int) (i / 128 / S);
        auto word = [&](int k) {
            return lno_packed ? lno_word_at(words, nblk, K, s, r, k)
                              : words[(((size_t) s * K + (size_t) (k >> 2)) * rows + r) * 4 + (size_t) (k & 3)];
        };
        const int en = K * (j + 1);
        uint32_t st;
        if (en < 12) {
            st = (word(0) & ((1u << en) - 1u)) << (12 - en);
        } else {
            const int start = en - 12, wd = start >> 5, sh = start & 31;
            uint32_t v = word(wd) >> sh;
            if (sh + 12 > 32) v |= word(wd + 1) << (32 - sh);
            st = v & 0xFFFu;
        }
        const float sc = f32_from_f16(sc16[r]);
        const size_t st2 = (size_t) st * 2;
        const uint16_t h0 = f16_from_f32(f32_from_f16(lut16[st2]) * sc);
        const uint16_t h1 = f16_from_f32(f32_from_f16(lut16[st2 + 1]) * sc);
        reinterpret_cast<uint32_t*>(out)[((size_t) r * col_count + (size_t) sl * 256) / 2 + (size_t) j] =
            (uint32_t) h0 | ((uint32_t) h1 << 16);
    });
    finish_launch(stream, e, "yskn_dequant_f16_slice");
}

void yskn_dequant_f16(const YsknDev& w, uint16_t* out, void* stream) {
    yskn_dequant_f16_slice(w, 0, w.cols, out, stream);
}

namespace {
template<typename InT>
void yskn_rotate_in_impl(const YsknDev& w, const InT* x, int64_t ldx, int col0, int col_count, int T, uint16_t* out,
                         void* stream, const char* what) {
    check(w, what);
    if (!x || !out || T <= 0 || col0 < 0 || col_count <= 0 || col0 % kGroup != 0 || col_count % kGroup != 0 ||
        col0 + col_count > w.cols)
        throw core::DeviceError(std::string(what) + ": invalid arguments");
    auto& q = queue_for(stream);
    const int G = col_count / kGroup;
    const int8_t* si = w.sign_in;
    const int32_t* perm = w.perm_in;
    const auto e = rot512_launch(q, (int64_t) T * G, [=](const auto& R, int64_t blk) {
        using Rot = std::decay_t<decltype(R)>;
        const int t = (int) (blk / G), g = (int) (blk % G);
        const int cbase = col0 + g * kGroup + R.lane;
        float r[Rot::kNv];
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) {
            const int c = cbase + Rot::kStride * k;
            const InT raw = x[(size_t) t * ldx + (perm ? perm[c] : c)];
            const float v = std::is_same_v<InT, float> ? (float) raw : f32_from_f16((uint16_t) raw);
            r[k] = v * (float) si[c];
        }
        R.wht(r);
        uint16_t* dst = out + (size_t) t * col_count + (size_t) g * kGroup + R.lane;
#pragma unroll
        for (int k = 0; k < Rot::kNv; ++k) dst[(size_t) k * Rot::kStride] = f16_from_f32(r[k] * kInvSqrt512);
    });
    finish_launch(stream, e, what);
}
}  // namespace

void yskn_rotate_in_f16(const YsknDev& w, const uint16_t* x16, int64_t ldx, int T, uint16_t* out, void* stream) {
    yskn_rotate_in_impl(w, x16, ldx, 0, w.cols, T, out, stream, "yskn_rotate_in_f16");
}

void yskn_rotate_in_f32_to_f16(const YsknDev& w, const float* x, int64_t ldx, int col0, int col_count, int T,
                               uint16_t* out, void* stream) {
    yskn_rotate_in_impl(w, x, ldx, col0, col_count, T, out, stream, "yskn_rotate_in_f32_to_f16");
}

void yskn_rotate_out(const YsknDev& w, const float* y_rot, int T, float* y, int64_t ldy, void* stream) {
    check(w, "yskn_rotate_out");
    if (!y_rot || !y || T <= 0) throw core::DeviceError("yskn_rotate_out: invalid arguments");
    auto& q = queue_for(stream);
    const int rows = w.rows;
    const auto e = rotate_out_launch(
        q, w, T, y, ldy, [](int) { return 0; }, [=](int t, int r, int) { return y_rot[(size_t) t * rows + r]; });
    finish_launch(stream, e, "yskn_rotate_out");
}

}  // namespace strata::kernels
