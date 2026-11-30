// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// src/kernels/xe/yskn.cpp - the products of a .yskn matrix (strata/kernels/yskn.hpp), written anew in SYCL from
// YASAKANI's a8_prologue.cuh (the activations' rotation and int8), lnord.cu (the codes through the int8 table, the
// integer sums) and q35_kernels.cu (the output's rotation).  The Hadamard butterflies pair the same elements in the
// same order as the CPU reference (artifact/yskn.cpp), so the rotations give the same floats.
#include "strata/kernels/yskn.hpp"

#include "cuda_intrinsics.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/trellis.hpp"
#include "strata/kernels/yskn_sum.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_yskn
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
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

// Orthonormal Sylvester 512-point FWHT over 64 work-items (8 contiguous elements per work-item): stages 0..2 run
// purely in registers; stages 3..8 use sub-group XOR shuffles while d < sg_size and double-buffered SLM only for
// cross-sub-group stages (0 WG barriers on sg=64, 1 on sg=32, 2 on sg=16, 3 on sg=8; bit-exact butterfly order).
inline void fwht512_reg8(float (&r)[8], float* buf, int lid, const sycl::nd_item<1>& it) {
    auto bf = [](float& a, float& b) {
        const float x = a, y = b;
        a = x + y;
        b = x - y;
    };
    bf(r[0], r[1]); bf(r[2], r[3]); bf(r[4], r[5]); bf(r[6], r[7]);
    bf(r[0], r[2]); bf(r[1], r[3]); bf(r[4], r[6]); bf(r[5], r[7]);
    bf(r[0], r[4]); bf(r[1], r[5]); bf(r[2], r[6]); bf(r[3], r[7]);
    const auto sg = it.get_sub_group();
    const int sgs = (int) sg.get_local_linear_range();
    const auto grp = it.get_group();
    int ping = 0;
    for (int d = 1; d < 64; d <<= 1) {
        if (d < sgs) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float peer = sycl::permute_group_by_xor(sg, r[k], (uint32_t) d);
                r[k] = (lid & d) == 0 ? (r[k] + peer) : (peer - r[k]);
            }
        } else {
            float* slot = buf + (size_t) ping * kGroup;
#pragma unroll
            for (int k = 0; k < 8; ++k) slot[lid * 8 + k] = r[k];
            sycl::group_barrier(grp);
            const int pbase = (lid ^ d) * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float peer = slot[pbase + k];
                r[k] = (lid & d) == 0 ? (r[k] + peer) : (peer - r[k]);
            }
            ping ^= 1;
        }
    }
}

using strata::kernels::trellis::state_half_uniform;
using strata::kernels::trellis::state_of;

// DP4a decode: NT=1 specialization keeps T=1 register usage minimal (no spill even at K=10); NT=kYsknMaxRows handles
// multi-row windows up to 8 rows when matrix units are unavailable or slower.  dim 1 is rows so consecutive lanes in a
// sub-group read coalesced consecutive rows from device_order even when lw > 1; all K 16-byte chunks of a unit are
// issued upfront to hide DRAM latency (streaming one chunk at a time regressed T=1 decode 7-15% on RX 9060 XT).
template<int K, int NT>
sycl::event gemv_launch(sycl::queue& q, const YsknDev& w, const int8_t* xq, const float* alpha, int T, int64_t* part) {
    const int rows = w.rows, cols = w.cols, G = cols / kGroup, nw = w.n_workers;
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
#pragma unroll
                    for (int c = 0; c < K; ++c) {
                        const u32x4 v = *reinterpret_cast<const u32x4*>(words + (((size_t) s * K + c) * rows + r) * 4);
                        u[4 * c] = v[0];
                        u[4 * c + 1] = v[1];
                        u[4 * c + 2] = v[2];
                        u[4 * c + 3] = v[3];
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
sycl::event dequant_f16_slm(sycl::queue& q, const YsknDev& w, uint16_t* out) {
    const int rows = w.rows, cols = w.cols, S = cols / 256, ntiles = rows / kRowsWg;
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
            const int gid = (int) it.get_group(0), rt = gid / S, s = gid % S, r0 = rt * kRowsWg;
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
#pragma unroll
                for (int c = 0; c < CH; ++c) {
                    const u32x4 v = *reinterpret_cast<const u32x4*>(
                        words + (((size_t) s * K + (size_t) (half * CH + c)) * rows + r) * 4);
                    u[1 + 4 * c] = v[0];
                    u[1 + 4 * c + 1] = v[1];
                    u[1 + 4 * c + 2] = v[2];
                    u[1 + 4 * c + 3] = v[3];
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
                        const size_t base = ((size_t) (r0 + rr) * cols + (size_t) s * 256) / 8 +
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
                        const size_t base = ((size_t) (r0 + rr) * cols + (size_t) s * 256) / 8 +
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
sycl::event rotate_out_launch(sycl::queue& q, const YsknDev& w, int T, float* y, int64_t ldy, Prep prep, Value value) {
    const int rows = w.rows, used = w.rows_used;
    const int8_t* so = w.sign_out;
    const int32_t* perm = w.perm_out;
    if (!so)
        return q.parallel_for(sycl::nd_range<1>((size_t) T * rows, kRowsWg), [=](sycl::nd_item<1> it) {
            const int i = (int) it.get_global_id(0), t = i / rows, r = i % rows;
            if (r < used) y[(size_t) t * ldy + (perm ? perm[r] : r)] = value(t, r, prep(t));
        });
    const int nb = rows / kGroup;
    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>((size_t) 2 * kGroup), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * nb * 64, 64), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0), blk = (int) it.get_group(0), t = blk / nb, b = blk % nb;
            const auto ctx = prep(t);
            float r[8];
            const int rbase = b * kGroup + lid * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) r[k] = value(t, rbase + k, ctx);
            fwht512_reg8(r, &buf[0], lid, it);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int rr = rbase + k;
                if (rr < used) y[(size_t) t * ldy + (perm ? perm[rr] : rr)] = (r[k] * kInvSqrt512) * (float) so[rr];
            }
        });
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
    const auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>((size_t) 2 * kGroup), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * G * 64, 64), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0), blk = (int) it.get_group(0), t = blk / G, g = blk % G;
            const int cbase = g * kGroup + lid * 8;
            float r[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = cbase + k;
                const InT raw = x[(size_t) t * ldx + (perm ? perm[c] : c)];
                const float v = std::is_same_v<InT, float> ? (float) raw : f32_from_f16((uint16_t) raw);
                r[k] = v * (float) si[c];
            }
            fwht512_reg8(r, &buf[0], lid, it);
            float lmax = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                r[k] = f32_from_f16(f16_from_f32(r[k] * kInvSqrt512));
                lmax = sycl::fmax(lmax, sycl::fabs(r[k]));
            }
            const float amax = sycl::reduce_over_group(it.get_group(), lmax, sycl::maximum<float>());
            const float a = amax / 127.f;
            if (lid == 0) alpha[t * G + g] = a;
            uint64_t pack = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int qi = a > 0.f ? (int) sycl::rint(r[k] / a) : 0;
                const int8_t qb = (int8_t) sycl::clamp(qi, -127, 127);
                pack |= (uint64_t) (uint8_t) qb << (8 * k);
            }
            reinterpret_cast<uint64_t*>(xq + (size_t) t * cols + (size_t) g * kGroup)[lid] = pack;
        });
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

void yskn_finish(const YsknDev& w, const int64_t* part, const float* alpha, int T, float* y, int64_t ldy, void* stream) {
    check(w, "yskn_finish");
    if (!part || !alpha || !y || T <= 0 || T > kWindowMaxT) throw core::DeviceError("yskn_finish: invalid arguments");
    auto& q = queue_for(stream);
    const int rows = w.rows, G = w.cols / kGroup, nw = w.n_workers;
    const float* tau = w.tau;
    const auto e = rotate_out_launch(
        q, w, T, y, ldy,
        [=](int t) {
            float m = 0.f;
            for (int g = 0; g < G; ++g) m = sycl::fmax(m, alpha[t * G + g]);
            return m;
        },
        [=](int t, int r, float m) {
            int64_t acc = 0;
            for (int k = 0; k < nw; ++k) acc += part[((size_t) k * T + t) * rows + r];
            return ys::finish(acc, m, tau[r]);
        });
    finish_launch(stream, e, "yskn_finish");
}

size_t yskn_scratch_bytes(const YsknDev& w, int T) {
    (void) T;   // sized for the widest window (kYsknMmaRows rows), either form reads it
    const size_t rows = (size_t) kYsknMmaRows;
    const size_t q = (rows * (size_t) w.cols + 255) / 256 * 256;
    const size_t a = (rows * (size_t) (w.cols / kGroup) * 4 + 255) / 256 * 256;
    return q + a + (size_t) w.n_workers * rows * (size_t) w.rows * 8;
}

void yskn_proj(const YsknDev& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy, void* scratch, void* stream) {
    if (T <= 0 || !scratch) throw core::DeviceError("yskn_proj: invalid arguments");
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

void yskn_dequant_f16(const YsknDev& w, uint16_t* out, void* stream) {
    check(w, "yskn_dequant_f16");
    if (!w.lut16 || !w.scale16 || !out) throw core::DeviceError("yskn_dequant_f16: invalid arguments");
    auto& q = queue_for(stream);
    const auto d = q.get_device();
    if (d.get_info<sycl::info::device::local_mem_size>() >= kDequantSlmBytes &&
        d.get_info<sycl::info::device::max_work_group_size>() >= 128) {
        sycl::event e;
        switch (w.bits) {
            case 4: e = dequant_f16_slm<4>(q, w, out); break;
            case 5: e = dequant_f16_slm<5>(q, w, out); break;
            case 6: e = dequant_f16_slm<6>(q, w, out); break;
            case 7: e = dequant_f16_slm<7>(q, w, out); break;
            case 10: e = dequant_f16_slm<10>(q, w, out); break;
            default: e = dequant_f16_slm<8>(q, w, out); break;
        }
        finish_launch(stream, e, "yskn_dequant_f16");
        return;
    }
    const int rows = w.rows, cols = w.cols, K = w.bits, S = cols / 256;
    const uint32_t* words = w.words;
    const uint16_t* lut16 = w.lut16;
    const uint16_t* sc16 = w.scale16;
    const auto e = q.parallel_for(sycl::range<1>((size_t) rows * S * 128), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const int j = (int) (i % 128), s = (int) (i / 128 % S), r = (int) (i / 128 / S);
        auto word = [&](int k) { return words[(((size_t) s * K + (size_t) (k >> 2)) * rows + r) * 4 + (size_t) (k & 3)]; };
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
        reinterpret_cast<uint32_t*>(out)[((size_t) r * cols + (size_t) s * 256) / 2 + (size_t) j] = (uint32_t) h0 | ((uint32_t) h1 << 16);
    });
    finish_launch(stream, e, "yskn_dequant_f16");
}

void yskn_rotate_in_f16(const YsknDev& w, const uint16_t* x16, int64_t ldx, int T, uint16_t* out, void* stream) {
    check(w, "yskn_rotate_in_f16");
    if (!x16 || !out || T <= 0) throw core::DeviceError("yskn_rotate_in_f16: invalid arguments");
    auto& q = queue_for(stream);
    const int cols = w.cols, G = cols / kGroup;
    const int8_t* si = w.sign_in;
    const int32_t* perm = w.perm_in;
    const auto e = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> buf(sycl::range<1>((size_t) 2 * kGroup), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * G * 64, 64), [=](sycl::nd_item<1> it) {
            const int lid = (int) it.get_local_id(0), blk = (int) it.get_group(0), t = blk / G, g = blk % G;
            const int cbase = g * kGroup + lid * 8;
            float r[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int c = cbase + k;
                r[k] = f32_from_f16(x16[(size_t) t * ldx + (perm ? perm[c] : c)]) * (float) si[c];
            }
            fwht512_reg8(r, &buf[0], lid, it);
            u32x4 pack;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const size_t k2 = (size_t) k * 2;
                const uint16_t h0 = f16_from_f32(r[k2] * kInvSqrt512);
                const uint16_t h1 = f16_from_f32(r[k2 + 1] * kInvSqrt512);
                pack[k] = (uint32_t) h0 | ((uint32_t) h1 << 16);
            }
            reinterpret_cast<u32x4*>(out + (size_t) t * cols + (size_t) g * kGroup)[lid] = pack;
        });
    });
    finish_launch(stream, e, "yskn_rotate_in_f16");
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
