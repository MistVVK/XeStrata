// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/strata_experts.cpp - unified parameterized GPU kernels for .strata v1.1 container codecs (U6(b)).
#include "strata/kernels/strata_experts.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/nvfp4.hpp"
#include "cuda_intrinsics.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU kernels_strata_experts
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

inline sycl::queue& Q(void* stream) { return core::Runtime::get().stream(stream); }

inline float bf16_to_f32(uint16_t b) { return sycl::bit_cast<float>((uint32_t) b << 16); }

inline uint16_t ld16(const uint8_t* p) { return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8)); }

inline float h2f_bits(uint16_t b) { return (float) sycl::bit_cast<sycl::half>(b); }

constexpr float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float e2m1_lut(uint32_t nib) { return kE2m1Lut[nib & 15u]; }

// Doubled E2M1 codes to pair with nvfp4::ue4m3_half (same exact arithmetic as native NVFP4).
constexpr float kNvfp4DoubledLut[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

inline float nvfp4_lut(uint32_t nib) { return kNvfp4DoubledLut[nib & 15u]; }

inline float u32_s8_to_f32(uint32_t w, int shift) {
    const uint32_t b = (w >> shift) & 0xFFu;
    return (float) (b < 128u ? (int32_t) b : (int32_t) b - 256);
}

inline uint32_t ld32_bytes(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

inline float e4m3_to_f32(uint32_t c) {
    const uint32_t mag = c & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t exp = mag >> 3;
    const uint32_t man = mag & 7u;
    const float v = (exp == 0u) ? (float) man * (1.0f / 512.0f)
                                : sycl::bit_cast<float>(((exp + 120u) << 23) | (man << 20));
    return (c & 0x80u) ? -v : v;
}

inline float ue8m0_to_f32(uint32_t e) {
    if (e == 0u) return 5.877471754111438e-39f;
    if (e == 255u) return 0.0f;
    return sycl::bit_cast<float>(e << 23);
}

constexpr int sk_sb_bytes(int f) {
    return f == kStrataFmtS2 ? 70
         : f == kStrataFmtS3 ? 102
         : f == kStrataFmtS4 ? 134
         : f == kStrataFmtS5 ? 166
         : f == kStrataFmtS6 ? 198
         : f == kStrataFmtS8 ? 262
                             : 0;
}

constexpr float sk_half(int f) {
    return f == kStrataFmtS2 ? 1.5f
         : f == kStrataFmtS3 ? 3.5f
         : f == kStrataFmtS4 ? 7.5f
         : f == kStrataFmtS5 ? 15.5f
         : f == kStrataFmtS6 ? 31.5f
                             : 0.0f;
}

template <int F>
inline void sk_q8(const uint8_t* pl, int j, int* q) {
    if constexpr (F == kStrataFmtS2) {
        const uint8_t b0 = pl[j >> 2], b1 = pl[(j >> 2) + 1];
        q[0] = b0 & 3; q[1] = (b0 >> 2) & 3; q[2] = (b0 >> 4) & 3; q[3] = (b0 >> 6) & 3;
        q[4] = b1 & 3; q[5] = (b1 >> 2) & 3; q[6] = (b1 >> 4) & 3; q[7] = (b1 >> 6) & 3;
    } else if constexpr (F == kStrataFmtS3) {
        const uint8_t b0 = pl[j >> 2], b1 = pl[(j >> 2) + 1], h = pl[64 + (j >> 3)];
        q[0] = (b0 & 3) | (((h >> 0) & 1) << 2); q[1] = ((b0 >> 2) & 3) | (((h >> 1) & 1) << 2);
        q[2] = ((b0 >> 4) & 3) | (((h >> 2) & 1) << 2); q[3] = ((b0 >> 6) & 3) | (((h >> 3) & 1) << 2);
        q[4] = (b1 & 3) | (((h >> 4) & 1) << 2); q[5] = ((b1 >> 2) & 3) | (((h >> 5) & 1) << 2);
        q[6] = ((b1 >> 4) & 3) | (((h >> 6) & 1) << 2); q[7] = ((b1 >> 6) & 3) | (((h >> 7) & 1) << 2);
    } else if constexpr (F == kStrataFmtS4) {
        const uint8_t b0 = pl[(j >> 1) + 0], b1 = pl[(j >> 1) + 1];
        const uint8_t b2 = pl[(j >> 1) + 2], b3 = pl[(j >> 1) + 3];
        q[0] = b0 & 15; q[1] = b0 >> 4; q[2] = b1 & 15; q[3] = b1 >> 4;
        q[4] = b2 & 15; q[5] = b2 >> 4; q[6] = b3 & 15; q[7] = b3 >> 4;
    } else if constexpr (F == kStrataFmtS5) {
        const uint8_t b0 = pl[(j >> 1) + 0], b1 = pl[(j >> 1) + 1];
        const uint8_t b2 = pl[(j >> 1) + 2], b3 = pl[(j >> 1) + 3];
        const uint8_t h = pl[128 + (j >> 3)];
        q[0] = (b0 & 15) | (((h >> 0) & 1) << 4); q[1] = (b0 >> 4) | (((h >> 1) & 1) << 4);
        q[2] = (b1 & 15) | (((h >> 2) & 1) << 4); q[3] = (b1 >> 4) | (((h >> 3) & 1) << 4);
        q[4] = (b2 & 15) | (((h >> 4) & 1) << 4); q[5] = (b2 >> 4) | (((h >> 5) & 1) << 4);
        q[6] = (b3 & 15) | (((h >> 6) & 1) << 4); q[7] = (b3 >> 4) | (((h >> 7) & 1) << 4);
    } else if constexpr (F == kStrataFmtS6) {
        const uint8_t b0 = pl[(j >> 1) + 0], b1 = pl[(j >> 1) + 1];
        const uint8_t b2 = pl[(j >> 1) + 2], b3 = pl[(j >> 1) + 3];
        const uint8_t h0 = pl[128 + (j >> 2)], h1 = pl[128 + (j >> 2) + 1];
        q[0] = (b0 & 15) | (((h0 >> 0) & 3) << 4); q[1] = (b0 >> 4) | (((h0 >> 2) & 3) << 4);
        q[2] = (b1 & 15) | (((h0 >> 4) & 3) << 4); q[3] = (b1 >> 4) | (((h0 >> 6) & 3) << 4);
        q[4] = (b2 & 15) | (((h1 >> 0) & 3) << 4); q[5] = (b2 >> 4) | (((h1 >> 2) & 3) << 4);
        q[6] = (b3 & 15) | (((h1 >> 4) & 3) << 4); q[7] = (b3 >> 4) | (((h1 >> 6) & 3) << 4);
    } else {
        for (int i = 0; i < 8; ++i) {
            const int v = (int) pl[j + i];
            q[i] = v >= 128 ? v - 256 : v;
        }
    }
}

#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
#define STRATA_EX_REQD_SG [[sycl::reqd_sub_group_size(32)]]
#else
#define STRATA_EX_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#endif

// 16 logical lanes on both 16-wide (Intel) and 32-wide (NVIDIA/AMD) hardware sub-groups: host and device agree on
// kRowsPerWg == 16, and butterfly/Hillis-Steele exchanges never cross a 16-lane half.
constexpr int kLane = 16;
constexpr int kWg = 256;
constexpr int kRowsPerWg = kWg / kLane;

template <typename T>
inline T lane16_sum(const sycl::sub_group& sg, T v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

inline float lane16_max(const sycl::sub_group& sg, float v) {
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 8));
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 4));
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 2));
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 1));
    return v;
}

// 16-lane subgroup reduction followed by small-SLM cross-subgroup combine (barriers before & after reuse).
template <int WG, typename Acc>
inline float wg_sum16(const sycl::nd_item<1>& it, const Acc& slm, float v) {
    constexpr int NSG = WG / 16;
    auto sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0);
    const float s = lane16_sum(sg, v);
    if constexpr (NSG == 1) return s;
    sycl::group_barrier(it.get_group());
    if ((tid & 15) == 0) slm[tid >> 4] = s;
    sycl::group_barrier(it.get_group());
    if (tid == 0) {
        float tot = slm[0];
#pragma unroll
        for (int i = 1; i < NSG; ++i) tot += slm[i];
        slm[0] = tot;
    }
    sycl::group_barrier(it.get_group());
    return slm[0];
}

template <int WG, typename Acc>
inline float wg_max16(const sycl::nd_item<1>& it, const Acc& slm, float v) {
    constexpr int NSG = WG / 16;
    auto sg = it.get_sub_group();
    const int tid = (int) it.get_local_id(0);
    const float m = lane16_max(sg, v);
    if constexpr (NSG == 1) return m;
    sycl::group_barrier(it.get_group());
    if ((tid & 15) == 0) slm[tid >> 4] = m;
    sycl::group_barrier(it.get_group());
    if (tid == 0) {
        float tot = slm[0];
#pragma unroll
        for (int i = 1; i < NSG; ++i) tot = sycl::fmax(tot, slm[i]);
        slm[0] = tot;
    }
    sycl::group_barrier(it.get_group());
    return slm[0];
}

inline int lane16_exclusive_sum(const sycl::sub_group& sg, int lane, int v) {
    int inc = v;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        const int o = sycl::shift_group_right(sg, inc, d);
        if (lane >= d) inc += o;
    }
    return inc - v;
}

template <int F>
void launch_linear_sk(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int nsb = K >> 8;
    const size_t rowb = (size_t) nsb * (size_t) SB;
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    if (M == 1) {
        q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = row_any < N;
            const int row = live ? row_any : N - 1;
            const uint8_t* rp = W + (size_t) row * rowb;
            float acc = 0.0f;
            for (int unit = lane; unit < nsb * 32; unit += kLane) {
                const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                const uint8_t* blk = rp + (size_t) sbi * (size_t) SB;
                const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
                int qv[8];
                sk_q8<F>(blk + 6, j, qv);
                const float* xp = X + (size_t) sbi * 256u + (size_t) j;
                const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
                const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
                float s = 0.0f;
                s = sycl::fma((float) qv[0] - H, x0[0], s);
                s = sycl::fma((float) qv[1] - H, x0[1], s);
                s = sycl::fma((float) qv[2] - H, x0[2], s);
                s = sycl::fma((float) qv[3] - H, x0[3], s);
                s = sycl::fma((float) qv[4] - H, x1[0], s);
                s = sycl::fma((float) qv[5] - H, x1[1], s);
                s = sycl::fma((float) qv[6] - H, x1[2], s);
                s = sycl::fma((float) qv[7] - H, x1[3], s);
                acc = sycl::fma(s, eff, acc);
            }
            const float v = lane16_sum(sg, acc);
            if (lane == 0 && live) Y[(size_t) row] = v;
        });
        return;
    }
    q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
        const int lane = lid & 15;
        const bool live = row_any < N;
        const int row = live ? row_any : N - 1;
        const uint8_t* rp = W + (size_t) row * rowb;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int unit = lane; unit < nsb * 32; unit += kLane) {
                const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
                const uint8_t* blk = rp + (size_t) sbi * (size_t) SB;
                const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
                int qv[8];
                sk_q8<F>(blk + 6, j, qv);
                float w[8];
                for (int t = 0; t < 8; ++t) w[t] = (float) qv[t] - H;
                for (int i = 0; i < mm; ++i) {
                    const float* xp = X + (size_t) (m0 + i) * (size_t) K + (size_t) sbi * 256u + (size_t) j;
                    const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
                    const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
                    float s = sycl::fma(w[0], x0[0], sycl::fma(w[1], x0[1], sycl::fma(w[2], x0[2], w[3] * x0[3])));
                    s = sycl::fma(w[4], x1[0], sycl::fma(w[5], x1[1], sycl::fma(w[6], x1[2], sycl::fma(w[7], x1[3], s))));
                    acc[i] = sycl::fma(s, eff, acc[i]);
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = lane16_sum(sg, acc[i]);
                if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v;
            }
        }
    });
}

template <int F>
void launch_dequant_sk_f16(sycl::queue& q, const uint8_t* W, int n0, int nc, int K, sycl::half* dst) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int nsb = K >> 8;
    const size_t total_sb = (size_t) nc * (size_t) nsb;
    const uint8_t* W0 = W + (size_t) n0 * (size_t) nsb * (size_t) SB;
    const size_t groups = (total_sb + 15u) / 16u;
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) {
        const size_t sb_idx = (size_t) it.get_group(0) * 16u + ((size_t) it.get_local_id(0) >> 4);
        if (sb_idx >= total_sb) return;
        const int lane = (int) it.get_local_id(0) & 15;
        const size_t r = sb_idx / (size_t) nsb;
        const size_t sbi = sb_idx % (size_t) nsb;
        const int g = lane >> 2;
        const int j0 = (g << 6) + ((lane & 3) << 4);
        const uint8_t* blk = W0 + sb_idx * (size_t) SB;
        const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
        const float bias = -H * eff;
        int q0[8], q1[8];
        sk_q8<F>(blk + 6, j0, q0);
        sk_q8<F>(blk + 6, j0 + 8, q1);
        sycl::vec<sycl::half, 8> v0, v1;
        for (int t = 0; t < 8; ++t) {
            v0[t] = (sycl::half) sycl::fma((float) q0[t], eff, bias);
            v1[t] = (sycl::half) sycl::fma((float) q1[t], eff, bias);
        }
        sycl::half* out = dst + r * (size_t) K + sbi * 256u + (size_t) j0;
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(out) = v0;
        *reinterpret_cast<sycl::vec<sycl::half, 8>*>(out + 8) = v1;
    });
}

}  // namespace

void strata_quantize_x_q8(const float* X, int M, int K, int8_t* xq, float* xsc, void* stream) {
    if (M <= 0 || K <= 0) return;
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(kWg / kLane), h);
        h.parallel_for(sycl::nd_range<1>((size_t) M * kWg, kWg),
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
            const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* xp = X + (size_t) m * (size_t) K;
            float amax = 0.0f;
            for (int k = tid; k < K; k += kWg) amax = sycl::fmax(amax, sycl::fabs(xp[k]));
            const float gmax = wg_max16<kWg>(it, slm, amax);
            const float d = gmax * (1.0f / 127.0f);
            const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
            if (tid == 0) xsc[m] = d;
            int8_t* dst = xq + (size_t) m * (size_t) K;
            for (int k = tid; k < K; k += kWg) {
                dst[k] = (int8_t) sycl::clamp((int) sycl::rint(xp[k] * inv), -127, 127);
            }
        });
    });
}

void strata_linear_q8row_prequant(const uint8_t* W, int N, int N_total, int K, const int8_t* xq, const float* xsc,
                                  float* Y, int M, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    sycl::queue& q = Q(stream);
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    const int n_scales = N_total > 0 ? N_total : N;
    const auto* scales = reinterpret_cast<const float*>(W);
    const auto* qw4 = reinterpret_cast<const int32_t*>(W + (size_t) n_scales * 4u);
    const auto* xq4 = reinterpret_cast<const int32_t*>(xq);
    const int K4 = K >> 2;
    if (M == 1 && (K4 & 1) == 0) {
        const auto* qw8 = reinterpret_cast<const sycl::vec<int32_t, 2>*>(qw4);
        const auto* xq8 = reinterpret_cast<const sycl::vec<int32_t, 2>*>(xq4);
        const int K8 = K4 >> 1;
        q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = row_any < N;
            const int row = live ? row_any : N - 1;
            const float wsc = scales[row];
            const auto* wp = qw8 + (size_t) row * (size_t) K8;
            int32_t acc = 0;
            for (int k = lane; k < K8; k += kLane) {
                const auto wv = wp[k];
                const auto xv = xq8[k];
                acc = xe::dp4a(wv[0], xv[0], acc);
                acc = xe::dp4a(wv[1], xv[1], acc);
            }
            const int32_t s = lane16_sum(sg, acc);
            if (lane == 0 && live) Y[(size_t) row] = (float) s * (wsc * xsc[0]);
        });
        return;
    }
    q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
        const int lane = lid & 15;
        const bool live = row_any < N;
        const int row = live ? row_any : N - 1;
        const float wsc = scales[row];
        const int32_t* wp = qw4 + (size_t) row * (size_t) K4;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            int32_t acc[4] = {0, 0, 0, 0};
            for (int k = lane; k < K4; k += kLane) {
                const int32_t wv = wp[k];
                for (int i = 0; i < mm; ++i) {
                    acc[i] = xe::dp4a(wv, xq4[(size_t) (m0 + i) * (size_t) K4 + (size_t) k], acc[i]);
                }
            }
            for (int i = 0; i < mm; ++i) {
                const int32_t s = lane16_sum(sg, acc[i]);
                if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = (float) s * (wsc * xsc[m0 + i]);
            }
        }
    });
}

void strata_linear_decode(int32_t fmt, const uint8_t* W, int N, int N_total, int K, const float* X, float* Y, int M,
                          int8_t* xq_scratch, float* xsc_scratch, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    sycl::queue& q = Q(stream);
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    if (fmt == kStrataFmtQ8Row) {
        strata_quantize_x_q8(X, M, K, xq_scratch, xsc_scratch, stream);
        strata_linear_q8row_prequant(W, N, N_total, K, xq_scratch, xsc_scratch, Y, M, stream);
        return;
    }
    if (fmt == kStrataFmtBf16) {
        const auto* wb = reinterpret_cast<const uint16_t*>(W);
        if (M == 1 && (K & 3) == 0 && (reinterpret_cast<uintptr_t>(X) & 15u) == 0) {
            q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
                auto sg = it.get_sub_group();
                const int lid = (int) it.get_local_id(0);
                const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
                const int lane = lid & 15;
                const bool live = row_any < N;
                const int row = live ? row_any : N - 1;
                const uint16_t* wp = wb + (size_t) row * (size_t) K;
                float acc = 0.0f;
                for (int k = lane * 4; k < K; k += kLane * 4) {
                    const float w0 = bf16_to_f32(wp[k + 0]), w1 = bf16_to_f32(wp[k + 1]);
                    const float w2 = bf16_to_f32(wp[k + 2]), w3 = bf16_to_f32(wp[k + 3]);
                    const auto xv = *reinterpret_cast<const sycl::vec<float, 4>*>(X + (size_t) k);
                    acc = sycl::fma(w0, xv[0], sycl::fma(w1, xv[1], sycl::fma(w2, xv[2], sycl::fma(w3, xv[3], acc))));
                }
                const float v = lane16_sum(sg, acc);
                if (lane == 0 && live) Y[(size_t) row] = v;
            });
            return;
        }
        q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = row_any < N;
            const int row = live ? row_any : N - 1;
            const uint16_t* wp = wb + (size_t) row * (size_t) K;
            for (int m0 = 0; m0 < M; m0 += 4) {
                const int mm = sycl::min(4, M - m0);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = lane * 4; k < K; k += kLane * 4) {
                    const float w0 = bf16_to_f32(wp[k + 0]), w1 = bf16_to_f32(wp[k + 1]);
                    const float w2 = bf16_to_f32(wp[k + 2]), w3 = bf16_to_f32(wp[k + 3]);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = X + (size_t) (m0 + i) * (size_t) K + (size_t) k;
                        acc[i] = sycl::fma(w0, xp[0], sycl::fma(w1, xp[1], sycl::fma(w2, xp[2], sycl::fma(w3, xp[3], acc[i]))));
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float v = lane16_sum(sg, acc[i]);
                    if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v;
                }
            }
        });
        return;
    }
    if (fmt == kStrataFmtF32) {
        const auto* wf = reinterpret_cast<const float*>(W);
        // Tile M across work-groups (16 tokens per group) while preserving the stride-16 lane reduction order.
        constexpr int kBm = 16;
        const size_t n_m_tiles = (size_t) ((M + kBm - 1) / kBm);
        q.parallel_for(sycl::nd_range<2>({groups * kWg, n_m_tiles}, {kWg, 1}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = row_any < N;
            const int row = live ? row_any : N - 1;
            const int m_beg = (int) it.get_group(1) * kBm;
            const int m_end = sycl::min(M, m_beg + kBm);
            const float* wp = wf + (size_t) row * (size_t) K;
            for (int m0 = m_beg; m0 < m_end; m0 += 4) {
                const int mm = sycl::min(4, m_end - m0);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = lane; k < K; k += kLane) {
                    const float w = wp[k];
                    for (int i = 0; i < mm; ++i) acc[i] = sycl::fma(w, X[(size_t) (m0 + i) * (size_t) K + (size_t) k], acc[i]);
                }
                for (int i = 0; i < mm; ++i) {
                    const float v = lane16_sum(sg, acc[i]);
                    if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v;
                }
            }
        });
        return;
    }
    switch (fmt) {
        case kStrataFmtS2: launch_linear_sk<kStrataFmtS2>(q, W, N, K, X, Y, M); return;
        case kStrataFmtS3: launch_linear_sk<kStrataFmtS3>(q, W, N, K, X, Y, M); return;
        case kStrataFmtS4: launch_linear_sk<kStrataFmtS4>(q, W, N, K, X, Y, M); return;
        case kStrataFmtS5: launch_linear_sk<kStrataFmtS5>(q, W, N, K, X, Y, M); return;
        case kStrataFmtS6: launch_linear_sk<kStrataFmtS6>(q, W, N, K, X, Y, M); return;
        case kStrataFmtS8: launch_linear_sk<kStrataFmtS8>(q, W, N, K, X, Y, M); return;
        default: throw std::runtime_error("linear_decode: unsupported format " + std::to_string(fmt));
    }
}

void strata_dequant_dense_f16(int32_t fmt, const uint8_t* W, int n0, int nc, int K, int N_total, uint16_t* dst_u16,
                              void* stream) {
    if (nc <= 0 || K <= 0) return;
    sycl::queue& q = Q(stream);
    auto* dst = reinterpret_cast<sycl::half*>(dst_u16);
    const size_t tot = (size_t) nc * (size_t) K;
    const size_t groups = (tot + 255u) / 256u;
    if (fmt == kStrataFmtBf16) {
        const auto* wb = reinterpret_cast<const uint16_t*>(W) + (size_t) n0 * (size_t) K;
        if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
            const int K8 = K >> 3;
            const size_t gx = (size_t) ((K8 + 255) / 256);
            q.parallel_for(sycl::nd_range<2>({(size_t) nc, gx * 256u}, {1, 256u}), [=](sycl::nd_item<2> it) {
                const int r = (int) it.get_group(0);
                const int c8 = (int) it.get_group(1) * 256 + (int) it.get_local_id(1);
                if (c8 >= K8) return;
                const uint16_t* sp = wb + (size_t) r * (size_t) K + (size_t) c8 * 8u;
                sycl::vec<sycl::half, 8> v;
                for (int t = 0; t < 8; ++t) v[t] = (sycl::half) bf16_to_f32(sp[t]);
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(dst + (size_t) r * (size_t) K + (size_t) c8 * 8u) = v;
            });
            return;
        }
        q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            if (i < tot) dst[i] = (sycl::half) bf16_to_f32(wb[i]);
        });
        return;
    }
    if (fmt == kStrataFmtF32) {
        const auto* src = reinterpret_cast<const float*>(W) + (size_t) n0 * (size_t) K;
        q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            if (i < tot) dst[i] = (sycl::half) src[i];
        });
        return;
    }
    if (fmt == kStrataFmtQ8Row) {
        const int n_scales = N_total > 0 ? N_total : (n0 + nc);
        const auto* scales = reinterpret_cast<const float*>(W) + (size_t) n0;
        const auto* qw = reinterpret_cast<const uint8_t*>(W + (size_t) n_scales * 4u) + (size_t) n0 * (size_t) K;
        if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
            const int K8 = K >> 3;
            const size_t gx = (size_t) ((K8 + 255) / 256);
            q.parallel_for(sycl::nd_range<2>({(size_t) nc, gx * 256u}, {1, 256u}), [=](sycl::nd_item<2> it) {
                const int r = (int) it.get_group(0);
                const int c8 = (int) it.get_group(1) * 256 + (int) it.get_local_id(1);
                if (c8 >= K8) return;
                const float sc = scales[r];
                const uint8_t* qp = qw + (size_t) r * (size_t) K + (size_t) c8 * 8u;
                const uint32_t w0 = ld32_bytes(qp);
                const uint32_t w1 = ld32_bytes(qp + 4);
                sycl::vec<sycl::half, 8> v;
                v[0] = (sycl::half) (u32_s8_to_f32(w0, 0) * sc);
                v[1] = (sycl::half) (u32_s8_to_f32(w0, 8) * sc);
                v[2] = (sycl::half) (u32_s8_to_f32(w0, 16) * sc);
                v[3] = (sycl::half) (u32_s8_to_f32(w0, 24) * sc);
                v[4] = (sycl::half) (u32_s8_to_f32(w1, 0) * sc);
                v[5] = (sycl::half) (u32_s8_to_f32(w1, 8) * sc);
                v[6] = (sycl::half) (u32_s8_to_f32(w1, 16) * sc);
                v[7] = (sycl::half) (u32_s8_to_f32(w1, 24) * sc);
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(dst + (size_t) r * (size_t) K + (size_t) c8 * 8u) = v;
            });
            return;
        }
        q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            if (i < tot) {
                const int qv = (int) qw[i];
                dst[i] = (sycl::half) ((float) (qv >= 128 ? qv - 256 : qv) * scales[i / (size_t) K]);
            }
        });
        return;
    }
    switch (fmt) {
        case kStrataFmtS2: launch_dequant_sk_f16<kStrataFmtS2>(q, W, n0, nc, K, dst); return;
        case kStrataFmtS3: launch_dequant_sk_f16<kStrataFmtS3>(q, W, n0, nc, K, dst); return;
        case kStrataFmtS4: launch_dequant_sk_f16<kStrataFmtS4>(q, W, n0, nc, K, dst); return;
        case kStrataFmtS5: launch_dequant_sk_f16<kStrataFmtS5>(q, W, n0, nc, K, dst); return;
        case kStrataFmtS6: launch_dequant_sk_f16<kStrataFmtS6>(q, W, n0, nc, K, dst); return;
        case kStrataFmtS8: launch_dequant_sk_f16<kStrataFmtS8>(q, W, n0, nc, K, dst); return;
        default: throw std::runtime_error("dequant_dense_f16: unsupported format " + std::to_string(fmt));
    }
}

void strata_moe_plan(const int32_t* topk_idx, int P, int n_experts, int32_t* uexp, int32_t* uoff, int32_t* ucnt,
                     int32_t* pair_list, int32_t* n_uniq_dev, void* stream) {
    if (P <= 0 || n_experts <= 0) return;
    // Multiple of 32 so 32-wide sub-groups (NVIDIA/AMD) and 16-wide (Intel) are both valid.
    const size_t wg = (size_t) std::min(512, std::max(32, ((n_experts + 31) / 32) * 32));
    if (n_experts <= (int) wg) {
        const size_t n_sg = wg / (size_t) kLane;
        Q(stream).submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> sg_u(sycl::range<1>(n_sg), h);
            sycl::local_accessor<int32_t, 1> sg_p(sycl::range<1>(n_sg), h);
            h.parallel_for(sycl::nd_range<1>(wg, wg),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
                auto sg = it.get_sub_group();
                const int e = (int) it.get_local_id(0);
                const int sgi = e >> 4;
                const int lane = e & 15;
                int c = 0;
                if (e < n_experts) {
                    for (int i = 0; i < P; ++i)
                        if (topk_idx[i] == e) ++c;
                }
                const int has = c > 0 ? 1 : 0;
                const int ex_u = lane16_exclusive_sum(sg, lane, has);
                const int ex_p = lane16_exclusive_sum(sg, lane, c);
                if (lane == kLane - 1) {
                    sg_u[sgi] = ex_u + has;
                    sg_p[sgi] = ex_p + c;
                }
                sycl::group_barrier(it.get_group());
                int bu = 0, bp = 0;
                for (int w = 0; w < sgi; ++w) {
                    bu += sg_u[w];
                    bp += sg_p[w];
                }
                const int pu = bu + ex_u;
                const int pp = bp + ex_p;
                if (has) {
                    uexp[pu] = e;
                    uoff[pu] = pp;
                    ucnt[pu] = c;
                    int k = 0;
                    for (int i = 0; i < P; ++i)
                        if (topk_idx[i] == e) pair_list[pp + k++] = i;
                }
                if (e == n_experts - 1) n_uniq_dev[0] = pu + has;
            });
        });
        return;
    }
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> cnts(sycl::range<1>((size_t) n_experts), h);
        sycl::local_accessor<int32_t, 1> offs(sycl::range<1>((size_t) n_experts), h);
        sycl::local_accessor<int32_t, 1> uids(sycl::range<1>((size_t) n_experts), h);
        h.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
            const int tid = (int) it.get_local_id(0);
            for (int e = tid; e < n_experts; e += (int) wg) {
                int c = 0;
                for (int i = 0; i < P; ++i)
                    if (topk_idx[i] == e) ++c;
                cnts[e] = c;
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int nu = 0, off = 0;
                for (int e = 0; e < n_experts; ++e) {
                    const int c = cnts[e];
                    if (c > 0) {
                        uids[e] = nu;
                        offs[e] = off;
                        uexp[nu] = e;
                        uoff[nu] = off;
                        ucnt[nu] = c;
                        ++nu;
                        off += c;
                    } else {
                        uids[e] = -1;
                        offs[e] = 0;
                    }
                }
                n_uniq_dev[0] = nu;
            }
            sycl::group_barrier(it.get_group());
            for (int e = tid; e < n_experts; e += (int) wg) {
                if (cnts[e] <= 0) continue;
                int k = 0;
                const int pp = offs[e];
                for (int i = 0; i < P; ++i)
                    if (topk_idx[i] == e) pair_list[pp + k++] = i;
            }
        });
    });
}

template <int F>
inline void sk_gu_dot_m1(const uint8_t* rg, const uint8_t* ru, const float* x_row, int nsb, float& ag, float& au,
                         int lane) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    for (int unit = lane; unit < nsb * 32; unit += kLane) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* bg = rg + (size_t) sbi * (size_t) SB;
        const uint8_t* bu = ru + (size_t) sbi * (size_t) SB;
        const float effg = h2f_bits(ld16(bg)) * ((float) bg[2 + g] * (1.0f / 255.0f));
        const float effu = h2f_bits(ld16(bu)) * ((float) bu[2 + g] * (1.0f / 255.0f));
        int qg[8], qu[8];
        sk_q8<F>(bg + 6, j, qg);
        sk_q8<F>(bu + 6, j, qu);
        const float* xp = x_row + (size_t) sbi * 256u + (size_t) j;
        const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
        const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
        float dg = 0.0f, du = 0.0f;
        for (int t = 0; t < 4; ++t) {
            dg = sycl::fma((float) qg[t] - H, x0[t], dg);
            du = sycl::fma((float) qu[t] - H, x0[t], du);
        }
        for (int t = 0; t < 4; ++t) {
            dg = sycl::fma((float) qg[4 + t] - H, x1[t], dg);
            du = sycl::fma((float) qu[4 + t] - H, x1[t], du);
        }
        ag = sycl::fma(dg, effg, ag);
        au = sycl::fma(du, effu, au);
    }
}

template <int F>
inline void sk_gu_dot_mn(const uint8_t* rg, const uint8_t* ru, const float* x_in, const int* tk, int mm, int hidden,
                         int nsb, float* ag, float* au, int lane) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    for (int unit = lane; unit < nsb * 32; unit += kLane) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* bg = rg + (size_t) sbi * (size_t) SB;
        const uint8_t* bu = ru + (size_t) sbi * (size_t) SB;
        const float effg = h2f_bits(ld16(bg)) * ((float) bg[2 + g] * (1.0f / 255.0f));
        const float effu = h2f_bits(ld16(bu)) * ((float) bu[2 + g] * (1.0f / 255.0f));
        int qg[8], qu[8];
        sk_q8<F>(bg + 6, j, qg);
        sk_q8<F>(bu + 6, j, qu);
        for (int i = 0; i < mm; ++i) {
            const float* xp = x_in + (size_t) tk[i] * (size_t) hidden + (size_t) sbi * 256u + (size_t) j;
            const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
            const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
            float dg = 0.0f, du = 0.0f;
            for (int t = 0; t < 4; ++t) {
                dg = sycl::fma((float) qg[t] - H, x0[t], dg);
                du = sycl::fma((float) qu[t] - H, x0[t], du);
            }
            for (int t = 0; t < 4; ++t) {
                dg = sycl::fma((float) qg[4 + t] - H, x1[t], dg);
                du = sycl::fma((float) qu[4 + t] - H, x1[t], du);
            }
            ag[i] = sycl::fma(dg, effg, ag[i]);
            au[i] = sycl::fma(du, effu, au[i]);
        }
    }
}

template <int F>
inline void sk_dn_dot_m1(const uint8_t* pr, const float* h_row, int inter, float& a0, float& a1, int lane) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int pair_sb = (2 * inter) >> 8;
    const int half_units = inter >> 3;
    for (int unit = lane; unit < pair_sb * 32; unit += kLane) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* blk = pr + (size_t) sbi * (size_t) SB;
        const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
        int qv[8];
        sk_q8<F>(blk + 6, j, qv);
        const bool is_r1 = (unit >= half_units);
        const int col = (is_r1 ? (unit - half_units) : unit) << 3;
        const float* xp = h_row + (size_t) col;
        const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
        const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
        float s = 0.0f;
        for (int t = 0; t < 4; ++t) s = sycl::fma((float) qv[t] - H, x0[t], s);
        for (int t = 0; t < 4; ++t) s = sycl::fma((float) qv[4 + t] - H, x1[t], s);
        if (is_r1) a1 = sycl::fma(s, eff, a1);
        else a0 = sycl::fma(s, eff, a0);
    }
}

template <int F>
inline void sk_dn_dot_mn(const uint8_t* pr, const float* h_act, const int* pid, int mm, int inter, float* a0,
                         float* a1, int lane) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int pair_sb = (2 * inter) >> 8;
    const int half_units = inter >> 3;
    for (int unit = lane; unit < pair_sb * 32; unit += kLane) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3, j = (g << 6) + ((u & 7) << 3);
        const uint8_t* blk = pr + (size_t) sbi * (size_t) SB;
        const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
        int qv[8];
        sk_q8<F>(blk + 6, j, qv);
        const bool is_r1 = (unit >= half_units);
        const int col = (is_r1 ? (unit - half_units) : unit) << 3;
        for (int i = 0; i < mm; ++i) {
            const float* xp = h_act + (size_t) pid[i] * (size_t) inter + (size_t) col;
            const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
            const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
            float s = 0.0f;
            for (int t = 0; t < 4; ++t) s = sycl::fma((float) qv[t] - H, x0[t], s);
            for (int t = 0; t < 4; ++t) s = sycl::fma((float) qv[4 + t] - H, x1[t], s);
            if (is_r1) a1[i] = sycl::fma(s, eff, a1[i]);
            else a0[i] = sycl::fma(s, eff, a0[i]);
        }
    }
}

void strata_moe_gu_situ(const StrataExpertDev* ex_layer, const float* x_in, const int32_t* uexp, const int32_t* uoff,
                        const int32_t* ucnt, const int32_t* pair_list, const int32_t* n_uniq_dev, int max_uniq,
                        int hidden, int inter, int top_k, float situ_beta, float situ_linear_beta, float* h_act,
                        void* stream, bool single_tok) {
    if (max_uniq <= 0 || hidden <= 0 || inter <= 0) return;
    const size_t gx = (size_t) ((inter + kRowsPerWg - 1) / kRowsPerWg);
    if (single_tok) {
        Q(stream).parallel_for(
            sycl::nd_range<2>({(size_t) max_uniq, gx * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
                const int y = (int) it.get_group(0);
                if (y >= n_uniq_dev[0]) return;
                auto sg = it.get_sub_group();
                const int lid = (int) it.get_local_id(1);
                const int r_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
                const int lane = lid & 15;
                const bool live = r_any < inter;
                const int r = live ? r_any : inter - 1;
                const int e = uexp[y], off = uoff[y], n = ucnt[y];
                const StrataExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                const bool is_sk_dn = (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8);
                const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + (size_t) 2 * (size_t) r))) : 1.0f;
                for (int ti = 0; ti < n; ++ti) {
                    const int pid0 = pair_list[off + ti];
                    const int tk0 = (top_k == 8) ? (pid0 >> 3) : (pid0 / top_k);
                    const float* x_row = x_in + (size_t) tk0 * (size_t) hidden;
                    float ag = 0.0f, au = 0.0f;
                    if (ed.gu_code == kStrataFmtSf4) {
                        const auto* hdr = reinterpret_cast<const float*>(body);
                        const float outer = hdr[0] / hdr[1];
                        const int nb16 = hidden >> 4;
                        const size_t row_p = (size_t) (hidden >> 1);
                        const uint8_t* pb = body + 16;
                        const uint8_t* sb = pb + (size_t) (2 * inter) * row_p;
                        const uint8_t* pg = pb + (size_t) (2 * r) * row_p;
                        const uint8_t* sg_p = sb + (size_t) (2 * r) * (size_t) nb16;
                        const uint8_t* pu = pb + (size_t) (2 * r + 1) * row_p;
                        const uint8_t* su_p = sb + (size_t) (2 * r + 1) * (size_t) nb16;
                        for (int b = lane; b < nb16; b += kLane) {
                            const float scg = e4m3_to_f32(sg_p[b]) * outer;
                            const float scu = e4m3_to_f32(su_p[b]) * outer;
                            const uint8_t* bg = pg + (size_t) b * 8u;
                            const uint8_t* bu = pu + (size_t) b * 8u;
                            const float* xp = x_row + (size_t) b * 16u;
                            float dg = 0.0f, du = 0.0f;
                            for (size_t j = 0; j < 8; ++j) {
                                const float x0 = xp[2 * j], x1 = xp[2 * j + 1];
                                dg = sycl::fma(e2m1_lut(bg[j] & 15u), x0, dg);
                                dg = sycl::fma(e2m1_lut(bg[j] >> 4), x1, dg);
                                du = sycl::fma(e2m1_lut(bu[j] & 15u), x0, du);
                                du = sycl::fma(e2m1_lut(bu[j] >> 4), x1, du);
                            }
                            ag = sycl::fma(dg, scg, ag);
                            au = sycl::fma(du, scu, au);
                        }
                    } else if (ed.gu_code == kStrataFmtMx8) {
                        const int nb32 = hidden >> 5;
                        const uint8_t* wb = body;
                        const uint8_t* sb = body + (size_t) (2 * inter) * (size_t) hidden;
                        const uint8_t* wg = wb + (size_t) (2 * r) * (size_t) hidden;
                        const uint8_t* sg_p = sb + (size_t) (2 * r) * (size_t) nb32;
                        const uint8_t* wu = wb + (size_t) (2 * r + 1) * (size_t) hidden;
                        const uint8_t* su_p = sb + (size_t) (2 * r + 1) * (size_t) nb32;
                        for (int b = lane; b < nb32; b += kLane) {
                            const float scg = ue8m0_to_f32(sg_p[b]);
                            const float scu = ue8m0_to_f32(su_p[b]);
                            const uint8_t* bg = wg + (size_t) b * 32u;
                            const uint8_t* bu = wu + (size_t) b * 32u;
                            const float* xp = x_row + (size_t) b * 32u;
                            float dg = 0.0f, du = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                dg = sycl::fma(e4m3_to_f32(bg[j]), xp[j], dg);
                                du = sycl::fma(e4m3_to_f32(bu[j]), xp[j], du);
                            }
                            ag = sycl::fma(dg, scg, ag);
                            au = sycl::fma(du, scu, au);
                        }
                    } else {
                        const int F = ed.gu_code;
                        const int nsb = hidden >> 8;
                        const size_t rowb = (size_t) nsb * (size_t) sk_sb_bytes(F);
                        const uint8_t* gu = body + (size_t) inter * 2u;
                        const uint8_t* rg = gu + (size_t) (2 * r) * rowb;
                        const uint8_t* ru = gu + (size_t) (2 * r + 1) * rowb;
                        if (F == kStrataFmtS2) sk_gu_dot_m1<kStrataFmtS2>(rg, ru, x_row, nsb, ag, au, lane);
                        else if (F == kStrataFmtS3) sk_gu_dot_m1<kStrataFmtS3>(rg, ru, x_row, nsb, ag, au, lane);
                        else if (F == kStrataFmtS4) sk_gu_dot_m1<kStrataFmtS4>(rg, ru, x_row, nsb, ag, au, lane);
                        else if (F == kStrataFmtS5) sk_gu_dot_m1<kStrataFmtS5>(rg, ru, x_row, nsb, ag, au, lane);
                        else if (F == kStrataFmtS6) sk_gu_dot_m1<kStrataFmtS6>(rg, ru, x_row, nsb, ag, au, lane);
                        else sk_gu_dot_m1<kStrataFmtS8>(rg, ru, x_row, nsb, ag, au, lane);
                    }
                    const float g = lane16_sum(sg, ag);
                    const float u = lane16_sum(sg, au);
                    if (lane == 0 && live) {
                        h_act[(size_t) pid0 * (size_t) inter + (size_t) r] =
                            situ(g, u, situ_beta, situ_linear_beta) * inv_sq;
                    }
                }
            });
        return;
    }

    Q(stream).parallel_for(
        sycl::nd_range<2>({(size_t) max_uniq, gx * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
            const int y = (int) it.get_group(0);
            if (y >= n_uniq_dev[0]) return;
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(1);
            const int r_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = r_any < inter;
            const int r = live ? r_any : inter - 1;
            const int e = uexp[y], off = uoff[y], n = ucnt[y];
            const StrataExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const bool is_sk_dn = (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8);
            const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + (size_t) 2 * (size_t) r))) : 1.0f;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4], tk[4];
                for (int i = 0; i < mm; ++i) {
                    pid[i] = pair_list[off + t0 + i];
                    tk[i] = (top_k == 8) ? (pid[i] >> 3) : (pid[i] / top_k);
                }
                float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (ed.gu_code == kStrataFmtSf4) {
                    const auto* hdr = reinterpret_cast<const float*>(body);
                    const float outer = hdr[0] / hdr[1];
                    const int nb16 = hidden >> 4;
                    const size_t row_p = (size_t) (hidden >> 1);
                    const uint8_t* pb = body + 16;
                    const uint8_t* sb = pb + (size_t) (2 * inter) * row_p;
                    const uint8_t* pg = pb + (size_t) (2 * r) * row_p;
                    const uint8_t* sg_p = sb + (size_t) (2 * r) * (size_t) nb16;
                    const uint8_t* pu = pb + (size_t) (2 * r + 1) * row_p;
                    const uint8_t* su_p = sb + (size_t) (2 * r + 1) * (size_t) nb16;
                    for (int b = lane; b < nb16; b += kLane) {
                        const float scg = e4m3_to_f32(sg_p[b]) * outer;
                        const float scu = e4m3_to_f32(su_p[b]) * outer;
                        const uint8_t* bg = pg + (size_t) b * 8u;
                        const uint8_t* bu = pu + (size_t) b * 8u;
                        float wg[16], wu[16];
                        for (size_t j = 0; j < 8; ++j) {
                            wg[2 * j] = e2m1_lut(bg[j] & 15u);
                            wg[2 * j + 1] = e2m1_lut(bg[j] >> 4);
                            wu[2 * j] = e2m1_lut(bu[j] & 15u);
                            wu[2 * j + 1] = e2m1_lut(bu[j] >> 4);
                        }
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = x_in + (size_t) tk[i] * (size_t) hidden + (size_t) b * 16u;
                            float dg = 0.0f, du = 0.0f;
                            for (int j = 0; j < 16; ++j) {
                                dg = sycl::fma(wg[j], xp[j], dg);
                                du = sycl::fma(wu[j], xp[j], du);
                            }
                            ag[i] = sycl::fma(dg, scg, ag[i]);
                            au[i] = sycl::fma(du, scu, au[i]);
                        }
                    }
                } else if (ed.gu_code == kStrataFmtMx8) {
                    const int nb32 = hidden >> 5;
                    const uint8_t* wb = body;
                    const uint8_t* sb = body + (size_t) (2 * inter) * (size_t) hidden;
                    const uint8_t* wg = wb + (size_t) (2 * r) * (size_t) hidden;
                    const uint8_t* sg_p = sb + (size_t) (2 * r) * (size_t) nb32;
                    const uint8_t* wu = wb + (size_t) (2 * r + 1) * (size_t) hidden;
                    const uint8_t* su_p = sb + (size_t) (2 * r + 1) * (size_t) nb32;
                    for (int b = lane; b < nb32; b += kLane) {
                        const float scg = ue8m0_to_f32(sg_p[b]);
                        const float scu = ue8m0_to_f32(su_p[b]);
                        const uint8_t* bg = wg + (size_t) b * 32u;
                        const uint8_t* bu = wu + (size_t) b * 32u;
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = x_in + (size_t) tk[i] * (size_t) hidden + (size_t) b * 32u;
                            float dg = 0.0f, du = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                dg = sycl::fma(e4m3_to_f32(bg[j]), xp[j], dg);
                                du = sycl::fma(e4m3_to_f32(bu[j]), xp[j], du);
                            }
                            ag[i] = sycl::fma(dg, scg, ag[i]);
                            au[i] = sycl::fma(du, scu, au[i]);
                        }
                    }
                } else {
                    const int F = ed.gu_code;
                    const int nsb = hidden >> 8;
                    const size_t rowb = (size_t) nsb * (size_t) sk_sb_bytes(F);
                    const uint8_t* gu = body + (size_t) inter * 2u;
                    const uint8_t* rg = gu + (size_t) (2 * r) * rowb;
                    const uint8_t* ru = gu + (size_t) (2 * r + 1) * rowb;
                    if (F == kStrataFmtS2) sk_gu_dot_mn<kStrataFmtS2>(rg, ru, x_in, tk, mm, hidden, nsb, ag, au, lane);
                    else if (F == kStrataFmtS3) sk_gu_dot_mn<kStrataFmtS3>(rg, ru, x_in, tk, mm, hidden, nsb, ag, au, lane);
                    else if (F == kStrataFmtS4) sk_gu_dot_mn<kStrataFmtS4>(rg, ru, x_in, tk, mm, hidden, nsb, ag, au, lane);
                    else if (F == kStrataFmtS5) sk_gu_dot_mn<kStrataFmtS5>(rg, ru, x_in, tk, mm, hidden, nsb, ag, au, lane);
                    else if (F == kStrataFmtS6) sk_gu_dot_mn<kStrataFmtS6>(rg, ru, x_in, tk, mm, hidden, nsb, ag, au, lane);
                    else sk_gu_dot_mn<kStrataFmtS8>(rg, ru, x_in, tk, mm, hidden, nsb, ag, au, lane);
                }
                for (int i = 0; i < mm; ++i) {
                    const float g = lane16_sum(sg, ag[i]);
                    const float u = lane16_sum(sg, au[i]);
                    if (lane == 0 && live) {
                        h_act[(size_t) pid[i] * (size_t) inter + (size_t) r] =
                            situ(g, u, situ_beta, situ_linear_beta) * inv_sq;
                    }
                }
            }
        });
}

void strata_moe_down(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* uexp, const int32_t* uoff,
                     const int32_t* ucnt, const int32_t* pair_list, const int32_t* n_uniq_dev, int max_uniq,
                     int hidden, int inter, const float* h_act, float* y_pairs, void* stream, bool single_tok) {
    if (max_uniq <= 0 || hidden <= 0 || inter <= 0) return;
    const int n_pairs = hidden >> 1;
    const size_t gx = (size_t) ((n_pairs + kRowsPerWg - 1) / kRowsPerWg);
    if (single_tok) {
        Q(stream).parallel_for(
            sycl::nd_range<2>({(size_t) max_uniq, gx * kWg}, {1, kWg}),
            [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
                const int yy = (int) it.get_group(0);
                if (yy >= n_uniq_dev[0]) return;
                auto sg = it.get_sub_group();
                const int lid = (int) it.get_local_id(1);
                const int rp_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
                const int lane = lid & 15;
                const bool live = rp_any < n_pairs;
                const int rp = live ? rp_any : n_pairs - 1;
                const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
                const StrataExpertDev ed = ex_layer[e];
                const uint8_t* body = ed.body_ptr;
                for (int ti = 0; ti < n; ++ti) {
                    const int pid0 = pair_list[off + ti];
                    const float* h_row = h_act + (size_t) pid0 * (size_t) inter;
                    float a0 = 0.0f, a1 = 0.0f;
                    if (ed.dn_code == kStrataFmtSf4) {
                        const auto* hdr = reinterpret_cast<const float*>(body);
                        const float outer = hdr[2] / hdr[3];
                        const int nb16 = inter >> 4;
                        const size_t row_p = (size_t) (inter >> 1);
                        const uint8_t* pb = body + ed.dn_off;
                        const uint8_t* sb = pb + (size_t) hidden * row_p;
                        const uint8_t* p0 = pb + (size_t) (2 * rp) * row_p;
                        const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb16;
                        const uint8_t* p1 = pb + (size_t) (2 * rp + 1) * row_p;
                        const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb16;
                        for (int b = lane; b < nb16; b += kLane) {
                            const float sc0 = e4m3_to_f32(s0[b]) * outer;
                            const float sc1 = e4m3_to_f32(s1[b]) * outer;
                            const uint8_t* b0 = p0 + (size_t) b * 8u;
                            const uint8_t* b1 = p1 + (size_t) b * 8u;
                            const float* xp = h_row + (size_t) b * 16u;
                            float d0 = 0.0f, d1 = 0.0f;
                            for (size_t j = 0; j < 8; ++j) {
                                const float x0 = xp[2 * j], x1 = xp[2 * j + 1];
                                d0 = sycl::fma(e2m1_lut(b0[j] & 15u), x0, d0);
                                d0 = sycl::fma(e2m1_lut(b0[j] >> 4), x1, d0);
                                d1 = sycl::fma(e2m1_lut(b1[j] & 15u), x0, d1);
                                d1 = sycl::fma(e2m1_lut(b1[j] >> 4), x1, d1);
                            }
                            a0 = sycl::fma(d0, sc0, a0);
                            a1 = sycl::fma(d1, sc1, a1);
                        }
                    } else if (ed.dn_code == kStrataFmtMx8) {
                        const int nb32 = inter >> 5;
                        const uint8_t* wb = body + ed.dn_off;
                        const uint8_t* sb = wb + (size_t) hidden * (size_t) inter;
                        const uint8_t* w0 = wb + (size_t) (2 * rp) * (size_t) inter;
                        const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb32;
                        const uint8_t* w1 = wb + (size_t) (2 * rp + 1) * (size_t) inter;
                        const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb32;
                        for (int b = lane; b < nb32; b += kLane) {
                            const float sc0 = ue8m0_to_f32(s0[b]);
                            const float sc1 = ue8m0_to_f32(s1[b]);
                            const uint8_t* b0 = w0 + (size_t) b * 32u;
                            const uint8_t* b1 = w1 + (size_t) b * 32u;
                            const float* xp = h_row + (size_t) b * 32u;
                            float d0 = 0.0f, d1 = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                d0 = sycl::fma(e4m3_to_f32(b0[j]), xp[j], d0);
                                d1 = sycl::fma(e4m3_to_f32(b1[j]), xp[j], d1);
                            }
                            a0 = sycl::fma(d0, sc0, a0);
                            a1 = sycl::fma(d1, sc1, a1);
                        }
                    } else {
                        const int F = ed.dn_code;
                        const int pair_sb = (2 * inter) >> 8;
                        const uint8_t* pr = body + ed.dn_off + (size_t) rp * (size_t) pair_sb * (size_t) sk_sb_bytes(F);
                        if (F == kStrataFmtS2) sk_dn_dot_m1<kStrataFmtS2>(pr, h_row, inter, a0, a1, lane);
                        else if (F == kStrataFmtS3) sk_dn_dot_m1<kStrataFmtS3>(pr, h_row, inter, a0, a1, lane);
                        else if (F == kStrataFmtS4) sk_dn_dot_m1<kStrataFmtS4>(pr, h_row, inter, a0, a1, lane);
                        else if (F == kStrataFmtS5) sk_dn_dot_m1<kStrataFmtS5>(pr, h_row, inter, a0, a1, lane);
                        else if (F == kStrataFmtS6) sk_dn_dot_m1<kStrataFmtS6>(pr, h_row, inter, a0, a1, lane);
                        else sk_dn_dot_m1<kStrataFmtS8>(pr, h_row, inter, a0, a1, lane);
                    }
                    const float v0 = lane16_sum(sg, a0);
                    const float v1 = lane16_sum(sg, a1);
                    if (lane == 0 && live) {
                        const float rw = topk_w[pid0];
                        y_pairs[(size_t) pid0 * (size_t) hidden + (size_t) (2 * rp)] = v0 * rw;
                        y_pairs[(size_t) pid0 * (size_t) hidden + (size_t) (2 * rp + 1)] = v1 * rw;
                    }
                }
            });
        return;
    }

    Q(stream).parallel_for(
        sycl::nd_range<2>({(size_t) max_uniq, gx * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
            const int yy = (int) it.get_group(0);
            if (yy >= n_uniq_dev[0]) return;
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(1);
            const int rp_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = rp_any < n_pairs;
            const int rp = live ? rp_any : n_pairs - 1;
            const int e = uexp[yy], off = uoff[yy], n = ucnt[yy];
            const StrataExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;

            for (int t0 = 0; t0 < n; t0 += 4) {
                const int mm = sycl::min(4, n - t0);
                int pid[4];
                for (int i = 0; i < mm; ++i) pid[i] = pair_list[off + t0 + i];
                float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (ed.dn_code == kStrataFmtSf4) {
                    const auto* hdr = reinterpret_cast<const float*>(body);
                    const float outer = hdr[2] / hdr[3];
                    const int nb16 = inter >> 4;
                    const size_t row_p = (size_t) (inter >> 1);
                    const uint8_t* pb = body + ed.dn_off;
                    const uint8_t* sb = pb + (size_t) hidden * row_p;
                    const uint8_t* p0 = pb + (size_t) (2 * rp) * row_p;
                    const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb16;
                    const uint8_t* p1 = pb + (size_t) (2 * rp + 1) * row_p;
                    const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb16;
                    for (int b = lane; b < nb16; b += kLane) {
                        const float sc0 = e4m3_to_f32(s0[b]) * outer;
                        const float sc1 = e4m3_to_f32(s1[b]) * outer;
                        const uint8_t* b0 = p0 + (size_t) b * 8u;
                        const uint8_t* b1 = p1 + (size_t) b * 8u;
                        float w0[16], w1[16];
                        for (size_t j = 0; j < 8; ++j) {
                            w0[2 * j] = e2m1_lut(b0[j] & 15u);
                            w0[2 * j + 1] = e2m1_lut(b0[j] >> 4);
                            w1[2 * j] = e2m1_lut(b1[j] & 15u);
                            w1[2 * j + 1] = e2m1_lut(b1[j] >> 4);
                        }
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = h_act + (size_t) pid[i] * (size_t) inter + (size_t) b * 16u;
                            float d0 = 0.0f, d1 = 0.0f;
                            for (int j = 0; j < 16; ++j) {
                                d0 = sycl::fma(w0[j], xp[j], d0);
                                d1 = sycl::fma(w1[j], xp[j], d1);
                            }
                            a0[i] = sycl::fma(d0, sc0, a0[i]);
                            a1[i] = sycl::fma(d1, sc1, a1[i]);
                        }
                    }
                } else if (ed.dn_code == kStrataFmtMx8) {
                    const int nb32 = inter >> 5;
                    const uint8_t* wb = body + ed.dn_off;
                    const uint8_t* sb = wb + (size_t) hidden * (size_t) inter;
                    const uint8_t* w0 = wb + (size_t) (2 * rp) * (size_t) inter;
                    const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb32;
                    const uint8_t* w1 = wb + (size_t) (2 * rp + 1) * (size_t) inter;
                    const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb32;
                    for (int b = lane; b < nb32; b += kLane) {
                        const float sc0 = ue8m0_to_f32(s0[b]);
                        const float sc1 = ue8m0_to_f32(s1[b]);
                        const uint8_t* b0 = w0 + (size_t) b * 32u;
                        const uint8_t* b1 = w1 + (size_t) b * 32u;
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = h_act + (size_t) pid[i] * (size_t) inter + (size_t) b * 32u;
                            float d0 = 0.0f, d1 = 0.0f;
                            for (int j = 0; j < 32; ++j) {
                                d0 = sycl::fma(e4m3_to_f32(b0[j]), xp[j], d0);
                                d1 = sycl::fma(e4m3_to_f32(b1[j]), xp[j], d1);
                            }
                            a0[i] = sycl::fma(d0, sc0, a0[i]);
                            a1[i] = sycl::fma(d1, sc1, a1[i]);
                        }
                    }
                } else {
                    const int F = ed.dn_code;
                    const int pair_sb = (2 * inter) >> 8;
                    const uint8_t* pr = body + ed.dn_off + (size_t) rp * (size_t) pair_sb * (size_t) sk_sb_bytes(F);
                    if (F == kStrataFmtS2) sk_dn_dot_mn<kStrataFmtS2>(pr, h_act, pid, mm, inter, a0, a1, lane);
                    else if (F == kStrataFmtS3) sk_dn_dot_mn<kStrataFmtS3>(pr, h_act, pid, mm, inter, a0, a1, lane);
                    else if (F == kStrataFmtS4) sk_dn_dot_mn<kStrataFmtS4>(pr, h_act, pid, mm, inter, a0, a1, lane);
                    else if (F == kStrataFmtS5) sk_dn_dot_mn<kStrataFmtS5>(pr, h_act, pid, mm, inter, a0, a1, lane);
                    else if (F == kStrataFmtS6) sk_dn_dot_mn<kStrataFmtS6>(pr, h_act, pid, mm, inter, a0, a1, lane);
                    else sk_dn_dot_mn<kStrataFmtS8>(pr, h_act, pid, mm, inter, a0, a1, lane);
                }
                for (int i = 0; i < mm; ++i) {
                    const float v0 = lane16_sum(sg, a0[i]);
                    const float v1 = lane16_sum(sg, a1[i]);
                    if (lane == 0 && live) {
                        const float rw = topk_w[pid[i]];
                        y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp)] = v0 * rw;
                        y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp + 1)] = v1 * rw;
                    }
                }
            }
        });
}

void strata_moe_reduce(const float* y_pairs, float* moe_out, int M, int hidden, int top_k, void* stream) {
    if (M <= 0 || hidden <= 0 || top_k <= 0) return;
    const size_t gx = (size_t) ((hidden + 255) / 256);
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) M, gx * 256u}, {1, 256u}), [=](sycl::nd_item<2> it) {
        const int m = (int) it.get_group(0);
        const int d = (int) it.get_group(1) * 256 + (int) it.get_local_id(1);
        if (d >= hidden) return;
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += y_pairs[((size_t) m * (size_t) top_k + (size_t) k) * (size_t) hidden + (size_t) d];
        moe_out[(size_t) m * (size_t) hidden + (size_t) d] = s;
    });
}

namespace {

template <int F>
void launch_dequant_expert_gu_sk(sycl::queue& q, const uint8_t* body, int hidden, int inter, sycl::half* w_f16) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int n_rows = 2 * inter;
    const int nsb = hidden >> 8;
    const size_t groups = (size_t) ((n_rows + 15) / 16);
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        const int sg = (int) it.get_local_id(0) >> 4;
        const int lane = (int) it.get_local_id(0) & 15;
        const int row = (int) it.get_group(0) * 16 + sg;
        if (row >= n_rows) return;
        sycl::half* dst = w_f16 + (size_t) row * (size_t) hidden;
        const uint8_t* rr = body + (size_t) inter * 2u + (size_t) row * (size_t) nsb * (size_t) SB;
        const int g = lane >> 2;
        const int j0 = (g << 6) + ((lane & 3) << 4);
        for (int sbi = 0; sbi < nsb; ++sbi) {
            const uint8_t* blk = rr + (size_t) sbi * (size_t) SB;
            const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
            const float bias = -H * eff;
            int q0[8], q1[8];
            sk_q8<F>(blk + 6, j0, q0);
            sk_q8<F>(blk + 6, j0 + 8, q1);
            sycl::vec<sycl::half, 8> v0, v1;
            for (int t = 0; t < 8; ++t) {
                v0[t] = (sycl::half) sycl::fma((float) q0[t], eff, bias);
                v1[t] = (sycl::half) sycl::fma((float) q1[t], eff, bias);
            }
            sycl::half* o = dst + (size_t) sbi * 256u + (size_t) j0;
            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o) = v0;
            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o + 8) = v1;
        }
    });
}

template <int F>
void launch_dequant_expert_dn_sk(sycl::queue& q, const uint8_t* body, uint64_t dn_off, int hidden, int inter,
                                 sycl::half* w_f16) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    const int n_pairs = hidden >> 1;
    const int pair_sb = (2 * inter) >> 8;
    const size_t groups = (size_t) ((n_pairs + 15) / 16);
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        const int sg = (int) it.get_local_id(0) >> 4;
        const int lane = (int) it.get_local_id(0) & 15;
        const int rp = (int) it.get_group(0) * 16 + sg;
        if (rp >= n_pairs) return;
        sycl::half* d0 = w_f16 + (size_t) (2 * rp) * (size_t) inter;
        sycl::half* d1 = w_f16 + (size_t) (2 * rp + 1) * (size_t) inter;
        const uint8_t* pr = body + dn_off + (size_t) rp * (size_t) pair_sb * (size_t) SB;
        const int g = lane >> 2;
        const int j0 = (g << 6) + ((lane & 3) << 4);
        for (int sbi = 0; sbi < pair_sb; ++sbi) {
            const uint8_t* blk = pr + (size_t) sbi * (size_t) SB;
            const float eff = h2f_bits(ld16(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
            const float bias = -H * eff;
            int q0[8], q1[8];
            sk_q8<F>(blk + 6, j0, q0);
            sk_q8<F>(blk + 6, j0 + 8, q1);
            sycl::vec<sycl::half, 8> v0, v1;
            for (int t = 0; t < 8; ++t) {
                v0[t] = (sycl::half) sycl::fma((float) q0[t], eff, bias);
                v1[t] = (sycl::half) sycl::fma((float) q1[t], eff, bias);
            }
            const int flat0 = sbi * 256 + j0;
            sycl::half* o = (flat0 < inter) ? (d0 + flat0) : (d1 + (flat0 - inter));
            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o) = v0;
            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o + 8) = v1;
        }
    });
}

}  // namespace

void strata_dequant_expert_gu_f16(StrataExpertDev ed, int hidden, int inter, uint16_t* dst_u16, void* stream) {
    auto* w_f16 = reinterpret_cast<sycl::half*>(dst_u16);
    if (ed.gu_code != kStrataFmtSf4 && ed.gu_code != kStrataFmtMx8) {
        sycl::queue& q = Q(stream);
        switch (ed.gu_code) {
            case kStrataFmtS2: launch_dequant_expert_gu_sk<kStrataFmtS2>(q, ed.body_ptr, hidden, inter, w_f16); return;
            case kStrataFmtS3: launch_dequant_expert_gu_sk<kStrataFmtS3>(q, ed.body_ptr, hidden, inter, w_f16); return;
            case kStrataFmtS4: launch_dequant_expert_gu_sk<kStrataFmtS4>(q, ed.body_ptr, hidden, inter, w_f16); return;
            case kStrataFmtS5: launch_dequant_expert_gu_sk<kStrataFmtS5>(q, ed.body_ptr, hidden, inter, w_f16); return;
            case kStrataFmtS6: launch_dequant_expert_gu_sk<kStrataFmtS6>(q, ed.body_ptr, hidden, inter, w_f16); return;
            default: launch_dequant_expert_gu_sk<kStrataFmtS8>(q, ed.body_ptr, hidden, inter, w_f16); return;
        }
    }
    const int n_rows = 2 * inter;
    const size_t groups = (size_t) ((n_rows + 15) / 16);
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        const int sg = (int) it.get_local_id(0) >> 4;
        const int lane = (int) it.get_local_id(0) & 15;
        const int row = (int) it.get_group(0) * 16 + sg;
        if (row >= n_rows) return;
        const uint8_t* body = ed.body_ptr;
        sycl::half* dst = w_f16 + (size_t) row * (size_t) hidden;
        if (ed.gu_code == kStrataFmtSf4) {
            const auto* hdr = reinterpret_cast<const float*>(body);
            const float outer = hdr[0] / hdr[1];
            const int nb16 = hidden >> 4;
            const size_t row_p = (size_t) (hidden >> 1);
            const uint8_t* pb = body + 16;
            const uint8_t* sb = pb + (size_t) n_rows * row_p;
            const uint8_t* pr = pb + (size_t) row * row_p;
            const uint8_t* sr = sb + (size_t) row * (size_t) nb16;
            for (int b = lane; b < nb16; b += 16) {
                const float sc = e4m3_to_f32(sr[b]) * outer;
                const uint8_t* bp = pr + (size_t) b * 8u;
                sycl::vec<sycl::half, 8> v0, v1;
                for (int j = 0; j < 4; ++j) {
                    v0[2 * j] = (sycl::half) (e2m1_lut(bp[j] & 15u) * sc);
                    v0[2 * j + 1] = (sycl::half) (e2m1_lut(bp[j] >> 4) * sc);
                    v1[2 * j] = (sycl::half) (e2m1_lut(bp[4 + j] & 15u) * sc);
                    v1[2 * j + 1] = (sycl::half) (e2m1_lut(bp[4 + j] >> 4) * sc);
                }
                sycl::half* o = dst + (size_t) b * 16u;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o) = v0;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o + 8) = v1;
            }
        } else {
            const int nb32 = hidden >> 5;
            const uint8_t* wb = body;
            const uint8_t* sb = body + (size_t) n_rows * (size_t) hidden;
            const uint8_t* wr = wb + (size_t) row * (size_t) hidden;
            const uint8_t* sr = sb + (size_t) row * (size_t) nb32;
            for (int b = lane; b < nb32; b += 16) {
                const float sc = ue8m0_to_f32(sr[b]);
                const uint8_t* bp = wr + (size_t) b * 32u;
                sycl::half* o = dst + (size_t) b * 32u;
                for (int c = 0; c < 4; ++c) {
                    sycl::vec<sycl::half, 8> v;
                    for (int j = 0; j < 8; ++j) v[j] = (sycl::half) (e4m3_to_f32(bp[c * 8 + j]) * sc);
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o + (size_t) c * 8u) = v;
                }
            }
        }
    });
}

void strata_dequant_expert_dn_f16(StrataExpertDev ed, int hidden, int inter, uint16_t* dst_u16, void* stream) {
    auto* w_f16 = reinterpret_cast<sycl::half*>(dst_u16);
    if (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8) {
        sycl::queue& q = Q(stream);
        switch (ed.dn_code) {
            case kStrataFmtS2:
                launch_dequant_expert_dn_sk<kStrataFmtS2>(q, ed.body_ptr, ed.dn_off, hidden, inter, w_f16);
                return;
            case kStrataFmtS3:
                launch_dequant_expert_dn_sk<kStrataFmtS3>(q, ed.body_ptr, ed.dn_off, hidden, inter, w_f16);
                return;
            case kStrataFmtS4:
                launch_dequant_expert_dn_sk<kStrataFmtS4>(q, ed.body_ptr, ed.dn_off, hidden, inter, w_f16);
                return;
            case kStrataFmtS5:
                launch_dequant_expert_dn_sk<kStrataFmtS5>(q, ed.body_ptr, ed.dn_off, hidden, inter, w_f16);
                return;
            case kStrataFmtS6:
                launch_dequant_expert_dn_sk<kStrataFmtS6>(q, ed.body_ptr, ed.dn_off, hidden, inter, w_f16);
                return;
            default: launch_dequant_expert_dn_sk<kStrataFmtS8>(q, ed.body_ptr, ed.dn_off, hidden, inter, w_f16); return;
        }
    }
    const int n_pairs = hidden >> 1;
    const size_t groups = (size_t) ((n_pairs + 15) / 16);
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        const int sg = (int) it.get_local_id(0) >> 4;
        const int lane = (int) it.get_local_id(0) & 15;
        const int rp = (int) it.get_group(0) * 16 + sg;
        if (rp >= n_pairs) return;
        const uint8_t* body = ed.body_ptr;
        sycl::half* d0 = w_f16 + (size_t) (2 * rp) * (size_t) inter;
        sycl::half* d1 = w_f16 + (size_t) (2 * rp + 1) * (size_t) inter;
        if (ed.dn_code == kStrataFmtSf4) {
            const auto* hdr = reinterpret_cast<const float*>(body);
            const float outer = hdr[2] / hdr[3];
            const int nb16 = inter >> 4;
            const size_t row_p = (size_t) (inter >> 1);
            const uint8_t* pb = body + ed.dn_off;
            const uint8_t* sb = pb + (size_t) hidden * row_p;
            const uint8_t* p0 = pb + (size_t) (2 * rp) * row_p;
            const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb16;
            const uint8_t* p1 = pb + (size_t) (2 * rp + 1) * row_p;
            const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb16;
            for (int b = lane; b < nb16; b += 16) {
                const float sc0 = e4m3_to_f32(s0[b]) * outer;
                const float sc1 = e4m3_to_f32(s1[b]) * outer;
                const uint8_t* b0 = p0 + (size_t) b * 8u;
                const uint8_t* b1 = p1 + (size_t) b * 8u;
                sycl::vec<sycl::half, 8> u0, u1, w0, w1;
                for (int j = 0; j < 4; ++j) {
                    u0[2 * j] = (sycl::half) (e2m1_lut(b0[j] & 15u) * sc0);
                    u0[2 * j + 1] = (sycl::half) (e2m1_lut(b0[j] >> 4) * sc0);
                    u1[2 * j] = (sycl::half) (e2m1_lut(b0[4 + j] & 15u) * sc0);
                    u1[2 * j + 1] = (sycl::half) (e2m1_lut(b0[4 + j] >> 4) * sc0);
                    w0[2 * j] = (sycl::half) (e2m1_lut(b1[j] & 15u) * sc1);
                    w0[2 * j + 1] = (sycl::half) (e2m1_lut(b1[j] >> 4) * sc1);
                    w1[2 * j] = (sycl::half) (e2m1_lut(b1[4 + j] & 15u) * sc1);
                    w1[2 * j + 1] = (sycl::half) (e2m1_lut(b1[4 + j] >> 4) * sc1);
                }
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(d0 + (size_t) b * 16u) = u0;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(d0 + (size_t) b * 16u + 8) = u1;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(d1 + (size_t) b * 16u) = w0;
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(d1 + (size_t) b * 16u + 8) = w1;
            }
        } else {
            const int nb32 = inter >> 5;
            const uint8_t* wb = body + ed.dn_off;
            const uint8_t* sb = wb + (size_t) hidden * (size_t) inter;
            const uint8_t* w0 = wb + (size_t) (2 * rp) * (size_t) inter;
            const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb32;
            const uint8_t* w1 = wb + (size_t) (2 * rp + 1) * (size_t) inter;
            const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb32;
            for (int b = lane; b < nb32; b += 16) {
                const float sc0 = ue8m0_to_f32(s0[b]);
                const float sc1 = ue8m0_to_f32(s1[b]);
                const uint8_t* b0 = w0 + (size_t) b * 32u;
                const uint8_t* b1 = w1 + (size_t) b * 32u;
                for (int c = 0; c < 4; ++c) {
                    sycl::vec<sycl::half, 8> u, v;
                    for (int j = 0; j < 8; ++j) {
                        u[j] = (sycl::half) (e4m3_to_f32(b0[c * 8 + j]) * sc0);
                        v[j] = (sycl::half) (e4m3_to_f32(b1[c * 8 + j]) * sc1);
                    }
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(d0 + (size_t) b * 32u + (size_t) c * 8u) = u;
                    *reinterpret_cast<sycl::vec<sycl::half, 8>*>(d1 + (size_t) b * 32u + (size_t) c * 8u) = v;
                }
            }
        }
    });
}

void strata_moe_gather_f16(const float* x_in, const int32_t* pair_list, int off, int n, int hidden, int top_k,
                           uint16_t* x_f16_u16, void* stream) {
    if (n <= 0 || hidden <= 0) return;
    auto* x_f16 = reinterpret_cast<sycl::half*>(x_f16_u16);
    if ((hidden & 3) == 0 && ((reinterpret_cast<uintptr_t>(x_in) | reinterpret_cast<uintptr_t>(x_f16)) & 7u) == 0) {
        const int hidden4 = hidden >> 2;
        Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * 256u, 256u), [=](sycl::nd_item<1> it) {
            const int i = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const int pid = pair_list[off + i];
            const int tk = (top_k == 8) ? (pid >> 3) : (pid / top_k);
            const float* src = x_in + (size_t) tk * (size_t) hidden;
            sycl::half* dst = x_f16 + (size_t) i * (size_t) hidden;
            for (int d = tid; d < hidden4; d += 256) {
                const auto fv = *reinterpret_cast<const sycl::vec<float, 4>*>(src + (size_t) d * 4u);
                sycl::vec<sycl::half, 4> hv;
                for (int t = 0; t < 4; ++t) hv[t] = (sycl::half) fv[t];
                *reinterpret_cast<sycl::vec<sycl::half, 4>*>(dst + (size_t) d * 4u) = hv;
            }
        });
        return;
    }
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * 256u, 256u), [=](sycl::nd_item<1> it) {
        const int i = (int) it.get_group(0), tid = (int) it.get_local_id(0);
        const int pid = pair_list[off + i];
        const int tk = (top_k == 8) ? (pid >> 3) : (pid / top_k);
        const float* src = x_in + (size_t) tk * (size_t) hidden;
        sycl::half* dst = x_f16 + (size_t) i * (size_t) hidden;
        for (int d = tid; d < hidden; d += 256) dst[d] = (sycl::half) src[d];
    });
}

void strata_moe_situ_invsq_f16(StrataExpertDev ed, const float* y_gu, int n, int inter, float situ_beta,
                               float situ_linear_beta, uint16_t* h_f16_u16, void* stream) {
    if (n <= 0 || inter <= 0) return;
    auto* h_f16 = reinterpret_cast<sycl::half*>(h_f16_u16);
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * 256u, 256u), [=](sycl::nd_item<1> it) {
        const int i = (int) it.get_group(0), tid = (int) it.get_local_id(0);
        const uint8_t* body = ed.body_ptr;
        const bool is_sk_dn = (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8);
        const float* src = y_gu + (size_t) i * (size_t) (2 * inter);
        sycl::half* dst = h_f16 + (size_t) i * (size_t) inter;
        for (int r = tid; r < inter; r += 256) {
            const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16(body + (size_t) 2 * (size_t) r))) : 1.0f;
            dst[r] = (sycl::half) (situ(src[(size_t) r * 2u], src[(size_t) r * 2u + 1u], situ_beta, situ_linear_beta) * inv_sq);
        }
    });
}

void strata_moe_scatter_w(const float* y_dn, const float* topk_w, const int32_t* pair_list, int off, int n, int hidden,
                          float* y_pairs, void* stream) {
    if (n <= 0 || hidden <= 0) return;
    if ((hidden & 3) == 0 && ((reinterpret_cast<uintptr_t>(y_dn) | reinterpret_cast<uintptr_t>(y_pairs)) & 15u) == 0) {
        const int hidden4 = hidden >> 2;
        Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * 256u, 256u), [=](sycl::nd_item<1> it) {
            const int i = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const int pid = pair_list[off + i];
            const auto* src4 = reinterpret_cast<const sycl::vec<float, 4>*>(y_dn + (size_t) i * (size_t) hidden);
            auto* dst4 = reinterpret_cast<sycl::vec<float, 4>*>(y_pairs + (size_t) pid * (size_t) hidden);
            if (topk_w != nullptr) {
                const float rw = topk_w[pid];
                for (int d = tid; d < hidden4; d += 256) dst4[d] = src4[d] * rw;
            } else {
                for (int d = tid; d < hidden4; d += 256) dst4[d] = src4[d];
            }
        });
        return;
    }
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) n * 256u, 256u), [=](sycl::nd_item<1> it) {
        const int i = (int) it.get_group(0), tid = (int) it.get_local_id(0);
        const int pid = pair_list[off + i];
        const float* src = y_dn + (size_t) i * (size_t) hidden;
        float* dst = y_pairs + (size_t) pid * (size_t) hidden;
        if (topk_w != nullptr) {
            const float rw = topk_w[pid];
            for (int d = tid; d < hidden; d += 256) dst[d] = src[d] * rw;
        } else {
            for (int d = tid; d < hidden; d += 256) dst[d] = src[d];
        }
    });
}

void strata_embed_lookup(int32_t fmt, const uint8_t* W, int vocab_padded, int D, const int32_t* tok_ids, float* out,
                         int M, void* stream) {
    if (M <= 0 || D <= 0) return;
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) M * 256u, 256u), [=](sycl::nd_item<1> it) {
        const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
        int id = tok_ids[m];
        if (id < 0 || id >= vocab_padded) id = 0;
        float* dst = out + (size_t) m * (size_t) D;
        if (fmt == kStrataFmtBf16) {
            const auto* wb = reinterpret_cast<const uint16_t*>(W) + (size_t) id * (size_t) D;
            for (int d = tid; d < D; d += 256) dst[d] = bf16_to_f32(wb[d]);
        } else if (fmt == kStrataFmtQ8Row) {
            const float sc = reinterpret_cast<const float*>(W)[id];
            const auto* q = reinterpret_cast<const int8_t*>(W + (size_t) vocab_padded * 4u) + (size_t) id * (size_t) D;
            for (int d = tid; d < D; d += 256) dst[d] = (float) q[d] * sc;
        } else {
            const auto* wf = reinterpret_cast<const float*>(W) + (size_t) id * (size_t) D;
            for (int d = tid; d < D; d += 256) dst[d] = wf[d];
        }
    });
}

void strata_moe_scatter_cpu(const float* y_cpu, const int32_t* pair_ids, float* y_pairs, int n_pairs, int hidden,
                            void* stream) {
    if (n_pairs <= 0 || hidden <= 0) return;
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) n_pairs * 256u, 256u), [=](sycl::nd_item<1> it) {
        const int j = (int) it.get_group(0), tid = (int) it.get_local_id(0);
        const int pid = pair_ids[j];
        const float* src = y_cpu + (size_t) j * (size_t) hidden;
        float* dst = y_pairs + (size_t) pid * (size_t) hidden;
        for (int d = tid; d < hidden; d += 256) dst[d] = src[d];
    });
}

namespace {

inline void q8_row_dot_f32(const uint8_t* rp, const float* x, int bpr, int lane, float& acc) {
    for (int b = lane; b < bpr; b += kLane) {
        const uint8_t* blk = rp + (size_t) b * 34u;
        const float d = h2f_bits(ld16(blk));
        const uint8_t* qp = blk + 2;
        const float* xp = x + (size_t) b * 32u;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint32_t w = ld32_bytes(qp + (size_t) c * 4u);
            const auto xv = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + (size_t) c * 4u);
            s += u32_s8_to_f32(w, 0) * xv[0] + u32_s8_to_f32(w, 8) * xv[1] +
                 u32_s8_to_f32(w, 16) * xv[2] + u32_s8_to_f32(w, 24) * xv[3];
        }
        acc += s * d;
    }
}

template <int T>
inline void gguf_row_dot_m1(const uint8_t* rp, const float* x, int n_in, int lane, float& acc) {
    if constexpr (T == 40) {
        const int nb16 = n_in >> 4;
        for (int sf = lane; sf < nb16; sf += kLane) {
            const int b = sf >> 2, sb = sf & 3;
            const uint8_t* blk = rp + (size_t) b * 36u;
            const float d = nvfp4::ue4m3_half(blk[sb]);
            const uint8_t* qp = blk + 4u + (size_t) sb * 8u;
            const float* xp = x + (size_t) sf * 16u;
            const auto x0 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
            const auto x1 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 4);
            const auto x2 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 8);
            const auto x3 = *reinterpret_cast<const sycl::vec<float, 4>*>(xp + 12);
            float s = 0.0f;
            for (int j = 0; j < 4; ++j) s += nvfp4_lut(qp[j] & 15u) * x0[j];
            for (int j = 0; j < 4; ++j) s += nvfp4_lut(qp[4 + j] & 15u) * x1[j];
            for (int j = 0; j < 4; ++j) s += nvfp4_lut(qp[j] >> 4) * x2[j];
            for (int j = 0; j < 4; ++j) s += nvfp4_lut(qp[4 + j] >> 4) * x3[j];
            acc += s * d;
        }
    } else {
        q8_row_dot_f32(rp, x, n_in >> 5, lane, acc);
    }
}

template <int GT, int UT, bool Single>
void launch_gguf_moe_gu_f32(sycl::queue& q, uint64_t up_off, uint64_t tail_off, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, int max_groups,
                            int hidden, int inter, float situ_beta, float situ_linear_beta, const float* x_in,
                            float* h_act) {
    constexpr size_t kGBlk = (GT == 40) ? 36u : 34u;
    constexpr int kGQ = (GT == 40) ? 64 : 32;
    constexpr size_t kUBlk = (UT == 40) ? 36u : 34u;
    constexpr int kUQ = (UT == 40) ? 64 : 32;
    const size_t g_rowb = (size_t) (hidden / kGQ) * kGBlk;
    const size_t u_rowb = (size_t) (hidden / kUQ) * kUBlk;
    const size_t gx = (size_t) ((inter + kRowsPerWg - 1) / kRowsPerWg);
    q.parallel_for(
        sycl::nd_range<2>({(size_t) max_groups, gx * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
            const int g = (int) it.get_group(0);
            if (g >= n_groups[0]) return;
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(1);
            const int r_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = r_any < inter;
            const int r = live ? r_any : inter - 1;
            const auto* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            const float sg_tail = (GT == 40) ? nvfp4::tail_scale(blob, tail_off, 0) : 1.0f;
            const float su_tail = (UT == 40) ? nvfp4::tail_scale(blob, tail_off, 1) : 1.0f;
            const uint8_t* pg = blob + (size_t) r * g_rowb;
            const uint8_t* pu = blob + up_off + (size_t) r * u_rowb;
            if constexpr (Single) {
                for (int ent = e0; ent < e1; ++ent) {
                    const float* x_row = x_in + (size_t) ent_tok[ent] * (size_t) hidden;
                    float ag = 0.0f, au = 0.0f;
                    gguf_row_dot_m1<GT>(pg, x_row, hidden, lane, ag);
                    gguf_row_dot_m1<UT>(pu, x_row, hidden, lane, au);
                    const float gv = lane16_sum(sg, ag) * sg_tail;
                    const float uv = lane16_sum(sg, au) * su_tail;
                    if (lane == 0 && live) {
                        h_act[(size_t) ent * (size_t) inter + (size_t) r] = situ(gv, uv, situ_beta, situ_linear_beta);
                    }
                }
            } else {
                for (int c0 = e0; c0 < e1; c0 += 4) {
                    const int mm = sycl::min(4, e1 - c0);
                    int tk[4];
                    for (int i = 0; i < mm; ++i) tk[i] = ent_tok[c0 + i];
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (GT == UT && GT == 40) {
                        const int nb16 = hidden >> 4;
                        for (int sf = lane; sf < nb16; sf += kLane) {
                            const int b = sf >> 2, sb = sf & 3;
                            const uint8_t* bg = pg + (size_t) b * 36u;
                            const uint8_t* bu = pu + (size_t) b * 36u;
                            const float scg = nvfp4::ue4m3_half(bg[sb]);
                            const float scu = nvfp4::ue4m3_half(bu[sb]);
                            const uint8_t* qg = bg + 4u + (size_t) sb * 8u;
                            const uint8_t* qu = bu + 4u + (size_t) sb * 8u;
                            float wg[16], wu[16];
                            for (int j = 0; j < 8; ++j) {
                                wg[j] = nvfp4_lut(qg[j] & 15u);
                                wg[8 + j] = nvfp4_lut(qg[j] >> 4);
                                wu[j] = nvfp4_lut(qu[j] & 15u);
                                wu[8 + j] = nvfp4_lut(qu[j] >> 4);
                            }
                            for (int i = 0; i < mm; ++i) {
                                const float* xp = x_in + (size_t) tk[i] * (size_t) hidden + (size_t) sf * 16u;
                                float dg = 0.0f, du = 0.0f;
                                for (int j = 0; j < 16; ++j) {
                                    dg += wg[j] * xp[j];
                                    du += wu[j] * xp[j];
                                }
                                ag[i] += dg * scg;
                                au[i] += du * scu;
                            }
                        }
                    } else {
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = x_in + (size_t) tk[i] * (size_t) hidden;
                            gguf_row_dot_m1<GT>(pg, xp, hidden, lane, ag[i]);
                            gguf_row_dot_m1<UT>(pu, xp, hidden, lane, au[i]);
                        }
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float gv = lane16_sum(sg, ag[i]) * sg_tail;
                        const float uv = lane16_sum(sg, au[i]) * su_tail;
                        if (lane == 0 && live) {
                            h_act[(size_t) (c0 + i) * (size_t) inter + (size_t) r] =
                                situ(gv, uv, situ_beta, situ_linear_beta);
                        }
                    }
                }
            }
        });
}

template <int DT, bool Single>
void launch_gguf_moe_down_f32(sycl::queue& q, uint64_t down_off, uint64_t tail_off, const unsigned long long* grp_ptr,
                              const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, int max_groups,
                              int hidden, int inter, const float* h_act, float* exp_parts) {
    constexpr size_t kBlk = (DT == 40) ? 36u : 34u;
    constexpr int kQ = (DT == 40) ? 64 : 32;
    const size_t rowb = (size_t) (inter / kQ) * kBlk;
    const int n_pairs = hidden >> 1;
    const size_t gx = (size_t) ((n_pairs + kRowsPerWg - 1) / kRowsPerWg);
    q.parallel_for(
        sycl::nd_range<2>({(size_t) max_groups, gx * kWg}, {1, kWg}),
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
            const int g = (int) it.get_group(0);
            if (g >= n_groups[0]) return;
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(1);
            const int rp_any = (int) it.get_group(1) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = rp_any < n_pairs;
            const int rp = live ? rp_any : n_pairs - 1;
            const auto* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            const int e0 = grp_start[g], e1 = grp_start[g + 1];
            const float sd_tail = (DT == 40) ? nvfp4::tail_scale(blob, tail_off, 2) : 1.0f;
            const uint8_t* p0 = blob + down_off + (size_t) (2 * rp) * rowb;
            const uint8_t* p1 = blob + down_off + (size_t) (2 * rp + 1) * rowb;
            if constexpr (Single) {
                for (int ent = e0; ent < e1; ++ent) {
                    const float* h_row = h_act + (size_t) ent * (size_t) inter;
                    float a0 = 0.0f, a1 = 0.0f;
                    gguf_row_dot_m1<DT>(p0, h_row, inter, lane, a0);
                    gguf_row_dot_m1<DT>(p1, h_row, inter, lane, a1);
                    const float v0 = lane16_sum(sg, a0) * sd_tail;
                    const float v1 = lane16_sum(sg, a1) * sd_tail;
                    if (lane == 0 && live) {
                        const int pid = ent_dst[ent];
                        exp_parts[(size_t) pid * (size_t) hidden + (size_t) (2 * rp)] = v0;
                        exp_parts[(size_t) pid * (size_t) hidden + (size_t) (2 * rp + 1)] = v1;
                    }
                }
            } else {
                for (int c0 = e0; c0 < e1; c0 += 4) {
                    const int mm = sycl::min(4, e1 - c0);
                    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (DT == 40) {
                        const int nb16 = inter >> 4;
                        for (int sf = lane; sf < nb16; sf += kLane) {
                            const int b = sf >> 2, sb = sf & 3;
                            const uint8_t* b0 = p0 + (size_t) b * 36u;
                            const uint8_t* b1 = p1 + (size_t) b * 36u;
                            const float sc0 = nvfp4::ue4m3_half(b0[sb]);
                            const float sc1 = nvfp4::ue4m3_half(b1[sb]);
                            const uint8_t* q0 = b0 + 4u + (size_t) sb * 8u;
                            const uint8_t* q1 = b1 + 4u + (size_t) sb * 8u;
                            float w0[16], w1[16];
                            for (int j = 0; j < 8; ++j) {
                                w0[j] = nvfp4_lut(q0[j] & 15u);
                                w0[8 + j] = nvfp4_lut(q0[j] >> 4);
                                w1[j] = nvfp4_lut(q1[j] & 15u);
                                w1[8 + j] = nvfp4_lut(q1[j] >> 4);
                            }
                            for (int i = 0; i < mm; ++i) {
                                const float* xp = h_act + (size_t) (c0 + i) * (size_t) inter + (size_t) sf * 16u;
                                float d0 = 0.0f, d1 = 0.0f;
                                for (int j = 0; j < 16; ++j) {
                                    d0 += w0[j] * xp[j];
                                    d1 += w1[j] * xp[j];
                                }
                                a0[i] += d0 * sc0;
                                a1[i] += d1 * sc1;
                            }
                        }
                    } else {
                        for (int i = 0; i < mm; ++i) {
                            const float* xp = h_act + (size_t) (c0 + i) * (size_t) inter;
                            gguf_row_dot_m1<DT>(p0, xp, inter, lane, a0[i]);
                            gguf_row_dot_m1<DT>(p1, xp, inter, lane, a1[i]);
                        }
                    }
                    for (int i = 0; i < mm; ++i) {
                        const float v0 = lane16_sum(sg, a0[i]) * sd_tail;
                        const float v1 = lane16_sum(sg, a1[i]) * sd_tail;
                        if (lane == 0 && live) {
                            const int pid = ent_dst[c0 + i];
                            exp_parts[(size_t) pid * (size_t) hidden + (size_t) (2 * rp)] = v0;
                            exp_parts[(size_t) pid * (size_t) hidden + (size_t) (2 * rp + 1)] = v1;
                        }
                    }
                }
            }
        });
}

template <int T>
inline void gguf_dequant_row_f16(const uint8_t* src, int cols, int lane, float tail_s, sycl::half* dst) {
    if constexpr (T == 40) {
        const int nb16 = cols >> 4;
        for (int sf = lane; sf < nb16; sf += kLane) {
            const int b = sf >> 2, sb = sf & 3;
            const uint8_t* blk = src + (size_t) b * 36u;
            const float sc = nvfp4::ue4m3_half(blk[sb]) * tail_s;
            const uint8_t* qp = blk + 4u + (size_t) sb * 8u;
            sycl::vec<sycl::half, 8> v0, v1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v0[j] = (sycl::half) (nvfp4_lut(qp[j] & 15u) * sc);
                v1[j] = (sycl::half) (nvfp4_lut(qp[j] >> 4) * sc);
            }
            sycl::half* o = dst + (size_t) sf * 16u;
            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o) = v0;
            *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o + 8) = v1;
        }
    } else {
        const int nb32 = cols >> 5;
        for (int b = lane; b < nb32; b += kLane) {
            const uint8_t* blk = src + (size_t) b * 34u;
            const float d = h2f_bits(ld16(blk)) * tail_s;
            const uint8_t* qp = blk + 2u;
            sycl::half* o = dst + (size_t) b * 32u;
            for (int c = 0; c < 4; ++c) {
                const uint32_t w0 = ld32_bytes(qp + (size_t) c * 8u);
                const uint32_t w1 = ld32_bytes(qp + (size_t) c * 8u + 4u);
                sycl::vec<sycl::half, 8> v;
                v[0] = (sycl::half) (u32_s8_to_f32(w0, 0) * d);
                v[1] = (sycl::half) (u32_s8_to_f32(w0, 8) * d);
                v[2] = (sycl::half) (u32_s8_to_f32(w0, 16) * d);
                v[3] = (sycl::half) (u32_s8_to_f32(w0, 24) * d);
                v[4] = (sycl::half) (u32_s8_to_f32(w1, 0) * d);
                v[5] = (sycl::half) (u32_s8_to_f32(w1, 8) * d);
                v[6] = (sycl::half) (u32_s8_to_f32(w1, 16) * d);
                v[7] = (sycl::half) (u32_s8_to_f32(w1, 24) * d);
                *reinterpret_cast<sycl::vec<sycl::half, 8>*>(o + (size_t) c * 8u) = v;
            }
        }
    }
}

template <int GT, int UT>
void launch_gguf_dequant_gu_f16(sycl::queue& q, const uint8_t* blob, uint64_t up_off, uint64_t tail_off, int hidden,
                                int inter, sycl::half* w_f16) {
    constexpr size_t kGBlk = (GT == 40) ? 36u : 34u;
    constexpr int kGQ = (GT == 40) ? 64 : 32;
    constexpr size_t kUBlk = (UT == 40) ? 36u : 34u;
    constexpr int kUQ = (UT == 40) ? 64 : 32;
    const size_t g_rowb = (size_t) (hidden / kGQ) * kGBlk;
    const size_t u_rowb = (size_t) (hidden / kUQ) * kUBlk;
    const size_t groups = (size_t) ((inter + 15) / 16);
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        const int sg = (int) it.get_local_id(0) >> 4;
        const int lane = (int) it.get_local_id(0) & 15;
        const int r = (int) it.get_group(0) * 16 + sg;
        if (r >= inter) return;
        const float sg_tail = (GT == 40) ? nvfp4::tail_scale(blob, tail_off, 0) : 1.0f;
        const float su_tail = (UT == 40) ? nvfp4::tail_scale(blob, tail_off, 1) : 1.0f;
        gguf_dequant_row_f16<GT>(blob + (size_t) r * g_rowb, hidden, lane, sg_tail,
                                 w_f16 + (size_t) (2 * r) * (size_t) hidden);
        gguf_dequant_row_f16<UT>(blob + up_off + (size_t) r * u_rowb, hidden, lane, su_tail,
                                 w_f16 + (size_t) (2 * r + 1) * (size_t) hidden);
    });
}

template <int DT>
void launch_gguf_dequant_dn_f16(sycl::queue& q, const uint8_t* blob, uint64_t down_off, uint64_t tail_off, int hidden,
                                int inter, sycl::half* w_f16) {
    constexpr size_t kBlk = (DT == 40) ? 36u : 34u;
    constexpr int kQ = (DT == 40) ? 64 : 32;
    const size_t rowb = (size_t) (inter / kQ) * kBlk;
    const size_t groups = (size_t) ((hidden + 15) / 16);
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        const int sg = (int) it.get_local_id(0) >> 4;
        const int lane = (int) it.get_local_id(0) & 15;
        const int r = (int) it.get_group(0) * 16 + sg;
        if (r >= hidden) return;
        const float sd_tail = (DT == 40) ? nvfp4::tail_scale(blob, tail_off, 2) : 1.0f;
        gguf_dequant_row_f16<DT>(blob + down_off + (size_t) r * rowb, inter, lane, sd_tail,
                                 w_f16 + (size_t) r * (size_t) inter);
    });
}

}  // namespace

void gguf_dequant_expert_gu_f16(int32_t gu_type, int32_t up_type, const uint8_t* blob, uint64_t up_off,
                                uint64_t tail_off, int hidden, int inter, uint16_t* dst_u16, void* stream) {
    if (inter <= 0 || hidden <= 0) return;
    const int eff_up = up_type >= 0 ? up_type : gu_type;
    const int align = (gu_type == 40 || eff_up == 40) ? 63 : 31;
    if ((hidden & align) != 0) throw std::invalid_argument("gguf dequant gu f16: unaligned hidden size");
    sycl::queue& q = Q(stream);
    auto* w_f16 = reinterpret_cast<sycl::half*>(dst_u16);
    if (gu_type == 40 && eff_up == 40) {
        launch_gguf_dequant_gu_f16<40, 40>(q, blob, up_off, tail_off, hidden, inter, w_f16);
    } else if (gu_type == 40 && eff_up == 8) {
        launch_gguf_dequant_gu_f16<40, 8>(q, blob, up_off, tail_off, hidden, inter, w_f16);
    } else if (gu_type == 8 && eff_up == 40) {
        launch_gguf_dequant_gu_f16<8, 40>(q, blob, up_off, tail_off, hidden, inter, w_f16);
    } else if (gu_type == 8 && eff_up == 8) {
        launch_gguf_dequant_gu_f16<8, 8>(q, blob, up_off, tail_off, hidden, inter, w_f16);
    } else {
        throw std::invalid_argument("gguf dequant gu f16: unsupported type");
    }
}

void gguf_dequant_expert_dn_f16(int32_t d_type, const uint8_t* blob, uint64_t down_off, uint64_t tail_off, int hidden,
                                int inter, uint16_t* dst_u16, void* stream) {
    if (hidden <= 0 || inter <= 0) return;
    if ((inter & (d_type == 40 ? 63 : 31)) != 0) throw std::invalid_argument("gguf dequant dn f16: unaligned inter");
    sycl::queue& q = Q(stream);
    auto* w_f16 = reinterpret_cast<sycl::half*>(dst_u16);
    if (d_type == 40) {
        launch_gguf_dequant_dn_f16<40>(q, blob, down_off, tail_off, hidden, inter, w_f16);
    } else if (d_type == 8) {
        launch_gguf_dequant_dn_f16<8>(q, blob, down_off, tail_off, hidden, inter, w_f16);
    } else {
        throw std::invalid_argument("gguf dequant dn f16: unsupported type");
    }
}

void gguf_linear_q8_0_f32(int32_t w_type, const void* W_blocks, int N, int K, const float* X, float* Y, int M,
                          void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 31) != 0) throw std::invalid_argument("linear q8_0 f32: K must be a multiple of 32");
    sycl::queue& q = Q(stream);
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    const int bpr = K >> 5;
    const size_t rowb = (size_t) bpr * 34u;
    const auto* wb = static_cast<const uint8_t*>(W_blocks);
    if (w_type == kNativeQ8Rows) {
        const int K4 = K >> 2;
        if (M == 1) {
            q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
                auto sg = it.get_sub_group();
                const int lid = (int) it.get_local_id(0);
                const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
                const int lane = lid & 15;
                const bool live = row_any < N;
                const int row = live ? row_any : N - 1;
                const uint8_t* rp = wb + (size_t) row * rowb;
                const auto* qw = reinterpret_cast<const uint32_t*>(rp);
                const auto* ds = reinterpret_cast<const uint16_t*>(rp + (size_t) bpr * 32u);
                float acc = 0.0f;
                for (int k4 = lane; k4 < K4; k4 += kLane) {
                    const uint32_t v = qw[k4];
                    const float d = h2f_bits(ds[k4 >> 3]);
                    const float w0 = u32_s8_to_f32(v, 0) * d;
                    const float w1 = u32_s8_to_f32(v, 8) * d;
                    const float w2 = u32_s8_to_f32(v, 16) * d;
                    const float w3 = u32_s8_to_f32(v, 24) * d;
                    const auto xv = *reinterpret_cast<const sycl::vec<float, 4>*>(X + (size_t) k4 * 4u);
                    acc += w0 * xv[0] + w1 * xv[1] + w2 * xv[2] + w3 * xv[3];
                }
                const float v = lane16_sum(sg, acc);
                if (lane == 0 && live) Y[(size_t) row] = v;
            });
            return;
        }
        q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
            auto sg = it.get_sub_group();
            const int lid = (int) it.get_local_id(0);
            const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
            const int lane = lid & 15;
            const bool live = row_any < N;
            const int row = live ? row_any : N - 1;
            const uint8_t* rp = wb + (size_t) row * rowb;
            const auto* qw = reinterpret_cast<const uint32_t*>(rp);
            const auto* ds = reinterpret_cast<const uint16_t*>(rp + (size_t) bpr * 32u);
            for (int m0 = 0; m0 < M; m0 += 4) {
                const int mm = sycl::min(4, M - m0);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k4 = lane; k4 < K4; k4 += kLane) {
                    const uint32_t v = qw[k4];
                    const float d = h2f_bits(ds[k4 >> 3]);
                    const float w0 = u32_s8_to_f32(v, 0) * d;
                    const float w1 = u32_s8_to_f32(v, 8) * d;
                    const float w2 = u32_s8_to_f32(v, 16) * d;
                    const float w3 = u32_s8_to_f32(v, 24) * d;
                    for (int i = 0; i < mm; ++i) {
                        const auto xv =
                            *reinterpret_cast<const sycl::vec<float, 4>*>(X + (size_t) (m0 + i) * (size_t) K + (size_t) k4 * 4u);
                        acc[i] += w0 * xv[0] + w1 * xv[1] + w2 * xv[2] + w3 * xv[3];
                    }
                }
                for (int i = 0; i < mm; ++i) {
                    const float v = lane16_sum(sg, acc[i]);
                    if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v;
                }
            }
        });
        return;
    }
    if (w_type != 8) throw std::invalid_argument("linear q8_0 f32: unsupported weight type " + std::to_string(w_type));
    q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
        const int lane = lid & 15;
        const bool live = row_any < N;
        const int row = live ? row_any : N - 1;
        const uint8_t* rp = wb + (size_t) row * rowb;
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < mm; ++i) {
                q8_row_dot_f32(rp, X + (size_t) (m0 + i) * (size_t) K, bpr, lane, acc[i]);
            }
            for (int i = 0; i < mm; ++i) {
                const float v = lane16_sum(sg, acc[i]);
                if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v;
            }
        }
    });
}

void gguf_moe_gu_situ_f32(int32_t gu_type, int32_t up_type, uint64_t up_off, uint64_t tail_off,
                          const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                          const int32_t* ent_tok, int max_groups, int hidden, int inter, float situ_beta,
                          float situ_linear_beta, const float* x_in, float* h_act, bool single_tok, void* stream) {
    if (max_groups <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    const int eff_up = up_type >= 0 ? up_type : gu_type;
    const int code = (gu_type == 40 ? 0 : 2) + (eff_up == 40 ? 0 : 1) + (single_tok ? 0 : 4);
    switch (code) {
        case 0:
            launch_gguf_moe_gu_f32<40, 40, true>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                 max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        case 1:
            launch_gguf_moe_gu_f32<40, 8, true>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        case 2:
            launch_gguf_moe_gu_f32<8, 40, true>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        case 3:
            launch_gguf_moe_gu_f32<8, 8, true>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                               max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        case 4:
            launch_gguf_moe_gu_f32<40, 40, false>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                  max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        case 5:
            launch_gguf_moe_gu_f32<40, 8, false>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                 max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        case 6:
            launch_gguf_moe_gu_f32<8, 40, false>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                 max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
        default:
            launch_gguf_moe_gu_f32<8, 8, false>(q, up_off, tail_off, grp_ptr, grp_start, n_groups, ent_tok,
                                                max_groups, hidden, inter, situ_beta, situ_linear_beta, x_in, h_act);
            return;
    }
}

void gguf_moe_down_f32(int32_t d_type, uint64_t down_off, uint64_t tail_off, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, int max_groups,
                       int hidden, int inter, const float* h_act, float* exp_parts, bool single_tok, void* stream) {
    if (max_groups <= 0 || hidden <= 0 || inter <= 0) return;
    if ((hidden & 1) != 0) throw std::invalid_argument("gguf moe down f32: hidden must be even");
    sycl::queue& q = Q(stream);
    if (d_type == 40) {
        if (single_tok) {
            launch_gguf_moe_down_f32<40, true>(q, down_off, tail_off, grp_ptr, grp_start, n_groups, ent_dst,
                                               max_groups, hidden, inter, h_act, exp_parts);
        } else {
            launch_gguf_moe_down_f32<40, false>(q, down_off, tail_off, grp_ptr, grp_start, n_groups, ent_dst,
                                                max_groups, hidden, inter, h_act, exp_parts);
        }
        return;
    }
    if (d_type == 8) {
        if (single_tok) {
            launch_gguf_moe_down_f32<8, true>(q, down_off, tail_off, grp_ptr, grp_start, n_groups, ent_dst,
                                              max_groups, hidden, inter, h_act, exp_parts);
        } else {
            launch_gguf_moe_down_f32<8, false>(q, down_off, tail_off, grp_ptr, grp_start, n_groups, ent_dst,
                                               max_groups, hidden, inter, h_act, exp_parts);
        }
        return;
    }
    throw std::invalid_argument("gguf moe down f32: unsupported weight type " + std::to_string(d_type));
}

}  // namespace strata::kernels
