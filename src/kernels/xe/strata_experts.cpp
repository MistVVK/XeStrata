// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/strata_experts.cpp - unified parameterized GPU kernels for .strata v1.1 container codecs (U6(b)).
#include "strata/kernels/strata_experts.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/nvfp4.hpp"
#include "amd_wmma.hpp"
#include "cuda_intrinsics.hpp"
#include "nv_mma.hpp"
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

// Fast 2-byte-aligned loads for S_K superblocks (SB is always even and payloads start at blk + 6).
inline uint16_t ld16_u(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }

inline uint32_t ld32_u16(const uint8_t* p) {
    const auto* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}

inline bool device_has_sg16(const sycl::queue& q) {
    const auto sizes = q.get_device().get_info<sycl::info::device::sub_group_sizes>();
    for (size_t s : sizes) {
        if (s == 16) return true;
    }
    return false;
}

inline float h2f_bits(uint16_t b) { return (float) sycl::bit_cast<sycl::half>(b); }

inline float u32_s8_to_f32(uint32_t w, int shift) {
    const uint32_t b = (w >> shift) & 0xFFu;
    return (float) (b < 128u ? (int32_t) b : (int32_t) b - 256);
}

inline uint32_t ld32_bytes(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// 4-element SWAR unpack for doubled NVFP4 E2M1 codes (0,1,2,3,4,6,8,12 and negatives as signed int8).
inline uint32_t nvfp4_swar4(uint32_t nib4) {
    const uint32_t x = nib4 & 0x07070707u;
    const uint32_t b2 = (x >> 2) & 0x01010101u;
    const uint32_t b1 = (x >> 1) & 0x01010101u;
    const uint32_t b0 = x & 0x01010101u;
    const uint32_t b21 = b2 & b1;
    const uint32_t mag = x + (b2 & b0) + ((b21 + (b21 & b0)) << 1);
    const uint32_t neg = (nib4 >> 3) & (b2 | b1 | b0);
    return (mag ^ (neg * 0xFFu)) + neg;
}

// Unpack 8 bytes (16 interleaved SF4 E2M1 nibbles: even in low, odd in high) to 16 doubled FP32 values (pair with 0.5f * scale).
inline void sf4_unpack16_f32(const uint8_t* p, float (&dst)[16]) {
    const uint32_t w0 = ld32_bytes(p);
    const uint32_t w1 = ld32_bytes(p + 4u);
    const uint32_t lo0 = nvfp4_swar4(w0);
    const uint32_t hi0 = nvfp4_swar4(w0 >> 4);
    const uint32_t lo1 = nvfp4_swar4(w1);
    const uint32_t hi1 = nvfp4_swar4(w1 >> 4);
#pragma unroll
    for (size_t j = 0; j < 4u; ++j) {
        const int sh = (int) (j * 8u);
        dst[2u * j] = u32_s8_to_f32(lo0, sh);
        dst[2u * j + 1u] = u32_s8_to_f32(hi0, sh);
        dst[8u + 2u * j] = u32_s8_to_f32(lo1, sh);
        dst[8u + 2u * j + 1u] = u32_s8_to_f32(hi1, sh);
    }
}

// Dot 8 bytes of interleaved SF4 E2M1 nibbles (doubled) against 16 floats (pair with 0.5f * scale).
inline float sf4_dot16_f32(const uint8_t* p, const float* xp) {
    const uint32_t w0 = ld32_bytes(p);
    const uint32_t w1 = ld32_bytes(p + 4u);
    const uint32_t lo0 = nvfp4_swar4(w0);
    const uint32_t hi0 = nvfp4_swar4(w0 >> 4);
    const uint32_t lo1 = nvfp4_swar4(w1);
    const uint32_t hi1 = nvfp4_swar4(w1 >> 4);
    float d = 0.0f;
#pragma unroll
    for (size_t j = 0; j < 4u; ++j) {
        const int sh = (int) (j * 8u);
        d = sycl::fma(u32_s8_to_f32(lo0, sh), xp[2u * j], d);
        d = sycl::fma(u32_s8_to_f32(hi0, sh), xp[2u * j + 1u], d);
        d = sycl::fma(u32_s8_to_f32(lo1, sh), xp[8u + 2u * j], d);
        d = sycl::fma(u32_s8_to_f32(hi1, sh), xp[8u + 2u * j + 1u], d);
    }
    return d;
}

// Unpack 8 bytes of split-half GGUF NVFP4 nibbles (0..7 low, 8..15 high) to 16 doubled FP32 values (pair with nvfp4::ue4m3_half).
inline void nvfp4_split16_f32(const uint8_t* p, float (&dst)[16]) {
    const uint32_t w0 = ld32_bytes(p);
    const uint32_t w1 = ld32_bytes(p + 4u);
    const uint32_t v0 = nvfp4_swar4(w0);
    const uint32_t v1 = nvfp4_swar4(w1);
    const uint32_t v2 = nvfp4_swar4(w0 >> 4);
    const uint32_t v3 = nvfp4_swar4(w1 >> 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = u32_s8_to_f32(v0, j * 8);
        dst[4 + j] = u32_s8_to_f32(v1, j * 8);
        dst[8 + j] = u32_s8_to_f32(v2, j * 8);
        dst[12 + j] = u32_s8_to_f32(v3, j * 8);
    }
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
#define STRATA_EX_REQD_WG1(X) [[sycl::reqd_work_group_size(X), sycl::reqd_sub_group_size(32)]]
#define STRATA_EX_REQD_WG2(X, Y) [[sycl::reqd_work_group_size(X, Y), sycl::reqd_sub_group_size(32)]]
#else
#define STRATA_EX_REQD_SG [[sycl::reqd_sub_group_size(16)]]
#define STRATA_EX_REQD_WG1(X) [[sycl::reqd_work_group_size(X), sycl::reqd_sub_group_size(16)]]
#define STRATA_EX_REQD_WG2(X, Y) [[sycl::reqd_work_group_size(X, Y), sycl::reqd_sub_group_size(16)]]
#endif

// 16 logical lanes on both 16-wide (Intel) and 32-wide (NVIDIA/AMD) hardware sub-groups: host and device agree on
// kRowsPerWg == 16, and butterfly/Hillis-Steele exchanges never cross a 16-lane half.
constexpr int kLane = 16;
constexpr int kWg = 256;
constexpr int kRowsPerWg = kWg / kLane;

template <typename T>
inline T lane4_sum(const sycl::sub_group& sg, T v) {
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

template <typename T>
inline T lane16_sum(const sycl::sub_group& sg, T v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

template <int L, typename T>
inline T lane_sum_n(const sycl::sub_group& sg, T v) {
    if constexpr (L >= 32) v += sycl::permute_group_by_xor(sg, v, 16);
    if constexpr (L >= 16) v += sycl::permute_group_by_xor(sg, v, 8);
    if constexpr (L >= 8) v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

inline uint32_t sk_unpack_s2_byte(uint32_t b) {
    const uint32_t t = (b & 0x0Fu) | ((b & 0xF0u) << 12);
    return (t + (t << 6)) & 0x03030303u;
}

inline uint32_t sk_unpack_s3_h4(uint32_t h4) {
    return ((h4 & 0x0Fu) * 0x00810204u) & 0x04040404u;
}

inline uint32_t sk_unpack_s4_u16(uint32_t u16) {
    const uint32_t t = (u16 & 0x00FFu) | ((u16 & 0xFF00u) << 8);
    return (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4);
}

inline uint32_t sk_unpack_s5_h4(uint32_t h4) {
    return ((h4 & 0x0Fu) * 0x02040810u) & 0x10101010u;
}

inline uint32_t sk_unpack_s6_hbyte(uint32_t hb) {
    return sk_unpack_s2_byte(hb) << 4;
}

// Compute 64-weight S_K group `g` dot product against `TM` pre-quantized StrataQ8_1_G64 blocks in SLM
// (`s_xq_u32` has stride 80 uint32_t per token = 4 groups * 20 uint32_t per group).
template <int F, int TM, typename SlmAcc>
inline void sk_g64_dp4a_slm(const uint8_t* blk, int g, const SlmAcc& s_xq_u32, float* acc) {
    constexpr float H = sk_half(F);
    const float eff = h2f_bits(ld16_u(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
    const uint8_t* pl = blk + 6;
    const int g_off = g * 20;
    int32_t isum[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) isum[i] = 0;

    if constexpr (F == kStrataFmtS2) {
        const uint8_t* lp = pl + (size_t) g * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t raw = ld32_u16(lp + (size_t) k * 4u);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int32_t w = (int32_t) sk_unpack_s2_byte((raw >> (c * 8)) & 0xFFu);
                const int widx = k * 4 + c;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    isum[i] = xe::dp4a(w, (int32_t) s_xq_u32[i * 80 + g_off + widx], isum[i]);
                }
            }
        }
    } else if constexpr (F == kStrataFmtS3) {
        const uint8_t* lp = pl + (size_t) g * 16u;
        const uint32_t hi0 = ld32_u16(pl + 64u + (size_t) g * 8u);
        const uint32_t hi1 = ld32_u16(pl + 64u + (size_t) g * 8u + 4u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t raw = ld32_u16(lp + (size_t) k * 4u);
            const uint32_t h16 = (k < 2) ? (hi0 >> (k * 16)) : (hi1 >> ((k - 2) * 16));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w_lo = sk_unpack_s2_byte((raw >> (c * 8)) & 0xFFu);
                const uint32_t w_hi = sk_unpack_s3_h4(h16 >> (c * 4));
                const int32_t w = (int32_t) (w_lo | w_hi);
                const int widx = k * 4 + c;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    isum[i] = xe::dp4a(w, (int32_t) s_xq_u32[i * 80 + g_off + widx], isum[i]);
                }
            }
        }
    } else if constexpr (F == kStrataFmtS4) {
        const uint8_t* lp = pl + (size_t) g * 32u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = ld32_u16(lp + (size_t) k * 4u);
            const int32_t w0 = (int32_t) sk_unpack_s4_u16(raw & 0xFFFFu);
            const int32_t w1 = (int32_t) sk_unpack_s4_u16(raw >> 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                isum[i] = xe::dp4a(w0, (int32_t) s_xq_u32[i * 80 + g_off + k * 2], isum[i]);
                isum[i] = xe::dp4a(w1, (int32_t) s_xq_u32[i * 80 + g_off + k * 2 + 1], isum[i]);
            }
        }
    } else if constexpr (F == kStrataFmtS5) {
        const uint8_t* lp = pl + (size_t) g * 32u;
        const uint32_t hi0 = ld32_u16(pl + 128u + (size_t) g * 8u);
        const uint32_t hi1 = ld32_u16(pl + 128u + (size_t) g * 8u + 4u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t raw = ld32_u16(lp + (size_t) k * 4u);
            const uint32_t h8 = (k < 4) ? (hi0 >> (k * 8)) : (hi1 >> ((k - 4) * 8));
            const int32_t w0 = (int32_t) (sk_unpack_s4_u16(raw & 0xFFFFu) | sk_unpack_s5_h4(h8));
            const int32_t w1 = (int32_t) (sk_unpack_s4_u16(raw >> 16) | sk_unpack_s5_h4(h8 >> 4));
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                isum[i] = xe::dp4a(w0, (int32_t) s_xq_u32[i * 80 + g_off + k * 2], isum[i]);
                isum[i] = xe::dp4a(w1, (int32_t) s_xq_u32[i * 80 + g_off + k * 2 + 1], isum[i]);
            }
        }
    } else if constexpr (F == kStrataFmtS6) {
        const uint8_t* lp = pl + (size_t) g * 32u;
        const uint8_t* hp = pl + 128u + (size_t) g * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t hraw = ld32_u16(hp + (size_t) k * 4u);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t lraw = ld32_u16(lp + (size_t) (k * 2 + c) * 4u);
                const int widx = k * 4 + c * 2;
                const int32_t w0 = (int32_t) (sk_unpack_s4_u16(lraw & 0xFFFFu) |
                                              sk_unpack_s6_hbyte((hraw >> (c * 16)) & 0xFFu));
                const int32_t w1 = (int32_t) (sk_unpack_s4_u16(lraw >> 16) |
                                              sk_unpack_s6_hbyte((hraw >> (c * 16 + 8)) & 0xFFu));
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    isum[i] = xe::dp4a(w0, (int32_t) s_xq_u32[i * 80 + g_off + widx], isum[i]);
                    isum[i] = xe::dp4a(w1, (int32_t) s_xq_u32[i * 80 + g_off + widx + 1], isum[i]);
                }
            }
        }
    } else {
        const uint8_t* lp = pl + (size_t) g * 64u;
#pragma unroll
        for (int widx = 0; widx < 16; ++widx) {
            const int32_t w = (int32_t) ld32_u16(lp + (size_t) widx * 4u);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                isum[i] = xe::dp4a(w, (int32_t) s_xq_u32[i * 80 + g_off + widx], isum[i]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float xd = sycl::bit_cast<float>(s_xq_u32[i * 80 + g_off + 16]);
        if constexpr (F == kStrataFmtS8) {
            acc[i] = sycl::fma(eff * xd, (float) isum[i], acc[i]);
        } else {
            const float xs = sycl::bit_cast<float>(s_xq_u32[i * 80 + g_off + 17]);
            acc[i] = sycl::fma(eff, sycl::fma((float) isum[i], xd, -H * xs), acc[i]);
        }
    }
}

template <int F>
inline void sk_unpack_g64_u32(const uint8_t* pl, int g, uint32_t (&w)[16]) {
    if constexpr (F == kStrataFmtS2) {
        const uint8_t* lp = pl + (size_t) g * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t r = ld32_u16(lp + (size_t) k * 4u);
            w[k * 4 + 0] = sk_unpack_s2_byte(r & 0xFFu);
            w[k * 4 + 1] = sk_unpack_s2_byte((r >> 8) & 0xFFu);
            w[k * 4 + 2] = sk_unpack_s2_byte((r >> 16) & 0xFFu);
            w[k * 4 + 3] = sk_unpack_s2_byte(r >> 24);
        }
    } else if constexpr (F == kStrataFmtS3) {
        const uint8_t* lp = pl + (size_t) g * 16u;
        const uint32_t h0 = ld32_u16(pl + 64u + (size_t) g * 8u);
        const uint32_t h1 = ld32_u16(pl + 64u + (size_t) g * 8u + 4u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t r = ld32_u16(lp + (size_t) k * 4u);
            const uint32_t h16 = (k < 2) ? (h0 >> (k * 16)) : (h1 >> ((k - 2) * 16));
            w[k * 4 + 0] = sk_unpack_s2_byte(r & 0xFFu) | sk_unpack_s3_h4(h16);
            w[k * 4 + 1] = sk_unpack_s2_byte((r >> 8) & 0xFFu) | sk_unpack_s3_h4(h16 >> 4);
            w[k * 4 + 2] = sk_unpack_s2_byte((r >> 16) & 0xFFu) | sk_unpack_s3_h4(h16 >> 8);
            w[k * 4 + 3] = sk_unpack_s2_byte(r >> 24) | sk_unpack_s3_h4(h16 >> 12);
        }
    } else if constexpr (F == kStrataFmtS4) {
        const uint8_t* lp = pl + (size_t) g * 32u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t r = ld32_u16(lp + (size_t) k * 4u);
            w[k * 2 + 0] = sk_unpack_s4_u16(r & 0xFFFFu);
            w[k * 2 + 1] = sk_unpack_s4_u16(r >> 16);
        }
    } else if constexpr (F == kStrataFmtS5) {
        const uint8_t* lp = pl + (size_t) g * 32u;
        const uint32_t h0 = ld32_u16(pl + 128u + (size_t) g * 8u);
        const uint32_t h1 = ld32_u16(pl + 128u + (size_t) g * 8u + 4u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t r = ld32_u16(lp + (size_t) k * 4u);
            const uint32_t h8 = (k < 4) ? (h0 >> (k * 8)) : (h1 >> ((k - 4) * 8));
            w[k * 2 + 0] = sk_unpack_s4_u16(r & 0xFFFFu) | sk_unpack_s5_h4(h8);
            w[k * 2 + 1] = sk_unpack_s4_u16(r >> 16) | sk_unpack_s5_h4(h8 >> 4);
        }
    } else if constexpr (F == kStrataFmtS6) {
        const uint8_t* lp = pl + (size_t) g * 32u;
        const uint8_t* hp = pl + 128u + (size_t) g * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t hr = ld32_u16(hp + (size_t) k * 4u);
            const uint32_t r0 = ld32_u16(lp + (size_t) k * 8u);
            const uint32_t r1 = ld32_u16(lp + (size_t) k * 8u + 4u);
            w[k * 4 + 0] = sk_unpack_s4_u16(r0 & 0xFFFFu) | sk_unpack_s6_hbyte(hr & 0xFFu);
            w[k * 4 + 1] = sk_unpack_s4_u16(r0 >> 16) | sk_unpack_s6_hbyte((hr >> 8) & 0xFFu);
            w[k * 4 + 2] = sk_unpack_s4_u16(r1 & 0xFFFFu) | sk_unpack_s6_hbyte((hr >> 16) & 0xFFu);
            w[k * 4 + 3] = sk_unpack_s4_u16(r1 >> 16) | sk_unpack_s6_hbyte(hr >> 24);
        }
    } else {
        const uint8_t* lp = pl + (size_t) g * 64u;
#pragma unroll
        for (int k = 0; k < 16; ++k) w[k] = ld32_u16(lp + (size_t) k * 4u);
    }
}

template <int F, int TM>
inline void sk_g64_dp4a_l1(const uint8_t* blk, int g, const StrataQ8_1_G64* x_g64, const int* idx, int nb_row,
                           int blk_col, float* acc) {
    constexpr float H = sk_half(F);
    const float eff = h2f_bits(ld16_u(blk)) * ((float) blk[2 + g] * (1.0f / 255.0f));
    uint32_t w[16];
    sk_unpack_g64_u32<F>(blk + 6, g, w);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const StrataQ8_1_G64& xb = x_g64[(size_t) idx[i] * (size_t) nb_row + (size_t) blk_col];
        const auto* xv = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(xb.qs);
        const auto v0 = xv[0];
        const auto v1 = xv[1];
        const auto v2 = xv[2];
        const auto v3 = xv[3];
        int32_t s0 = xe::dp4a((int32_t) w[0], (int32_t) v0[0], 0);
        int32_t s1 = xe::dp4a((int32_t) w[1], (int32_t) v0[1], 0);
        s0 = xe::dp4a((int32_t) w[2], (int32_t) v0[2], s0);
        s1 = xe::dp4a((int32_t) w[3], (int32_t) v0[3], s1);
        s0 = xe::dp4a((int32_t) w[4], (int32_t) v1[0], s0);
        s1 = xe::dp4a((int32_t) w[5], (int32_t) v1[1], s1);
        s0 = xe::dp4a((int32_t) w[6], (int32_t) v1[2], s0);
        s1 = xe::dp4a((int32_t) w[7], (int32_t) v1[3], s1);
        s0 = xe::dp4a((int32_t) w[8], (int32_t) v2[0], s0);
        s1 = xe::dp4a((int32_t) w[9], (int32_t) v2[1], s1);
        s0 = xe::dp4a((int32_t) w[10], (int32_t) v2[2], s0);
        s1 = xe::dp4a((int32_t) w[11], (int32_t) v2[3], s1);
        s0 = xe::dp4a((int32_t) w[12], (int32_t) v3[0], s0);
        s1 = xe::dp4a((int32_t) w[13], (int32_t) v3[1], s1);
        s0 = xe::dp4a((int32_t) w[14], (int32_t) v3[2], s0);
        s1 = xe::dp4a((int32_t) w[15], (int32_t) v3[3], s1);
        const int32_t isum = s0 + s1;
        if constexpr (F == kStrataFmtS8) {
            acc[i] = sycl::fma(eff * xb.d, (float) isum, acc[i]);
        } else {
            acc[i] = sycl::fma(eff, sycl::fma((float) isum, xb.d, -H * xb.s), acc[i]);
        }
    }
}

template <int F, int TM>
inline void sk_gu_g64_dp4a_l1(const uint8_t* bg, const uint8_t* bu, int g, const StrataQ8_1_G64* x_g64, const int* tk,
                              int nb_in, int blk_col, float* ag, float* au) {
    constexpr float H = sk_half(F);
    const float effg = h2f_bits(ld16_u(bg)) * ((float) bg[2 + g] * (1.0f / 255.0f));
    const float effu = h2f_bits(ld16_u(bu)) * ((float) bu[2 + g] * (1.0f / 255.0f));
    uint32_t wg[16], wu[16];
    sk_unpack_g64_u32<F>(bg + 6, g, wg);
    sk_unpack_g64_u32<F>(bu + 6, g, wu);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const StrataQ8_1_G64& xb = x_g64[(size_t) tk[i] * (size_t) nb_in + (size_t) blk_col];
        const auto* xv = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(xb.qs);
        const auto v0 = xv[0];
        const auto v1 = xv[1];
        const auto v2 = xv[2];
        const auto v3 = xv[3];
        int32_t sg0 = xe::dp4a((int32_t) wg[0], (int32_t) v0[0], 0);
        int32_t su0 = xe::dp4a((int32_t) wu[0], (int32_t) v0[0], 0);
        sg0 = xe::dp4a((int32_t) wg[1], (int32_t) v0[1], sg0);
        su0 = xe::dp4a((int32_t) wu[1], (int32_t) v0[1], su0);
        sg0 = xe::dp4a((int32_t) wg[2], (int32_t) v0[2], sg0);
        su0 = xe::dp4a((int32_t) wu[2], (int32_t) v0[2], su0);
        sg0 = xe::dp4a((int32_t) wg[3], (int32_t) v0[3], sg0);
        su0 = xe::dp4a((int32_t) wu[3], (int32_t) v0[3], su0);
        sg0 = xe::dp4a((int32_t) wg[4], (int32_t) v1[0], sg0);
        su0 = xe::dp4a((int32_t) wu[4], (int32_t) v1[0], su0);
        sg0 = xe::dp4a((int32_t) wg[5], (int32_t) v1[1], sg0);
        su0 = xe::dp4a((int32_t) wu[5], (int32_t) v1[1], su0);
        sg0 = xe::dp4a((int32_t) wg[6], (int32_t) v1[2], sg0);
        su0 = xe::dp4a((int32_t) wu[6], (int32_t) v1[2], su0);
        sg0 = xe::dp4a((int32_t) wg[7], (int32_t) v1[3], sg0);
        su0 = xe::dp4a((int32_t) wu[7], (int32_t) v1[3], su0);
        sg0 = xe::dp4a((int32_t) wg[8], (int32_t) v2[0], sg0);
        su0 = xe::dp4a((int32_t) wu[8], (int32_t) v2[0], su0);
        sg0 = xe::dp4a((int32_t) wg[9], (int32_t) v2[1], sg0);
        su0 = xe::dp4a((int32_t) wu[9], (int32_t) v2[1], su0);
        sg0 = xe::dp4a((int32_t) wg[10], (int32_t) v2[2], sg0);
        su0 = xe::dp4a((int32_t) wu[10], (int32_t) v2[2], su0);
        sg0 = xe::dp4a((int32_t) wg[11], (int32_t) v2[3], sg0);
        su0 = xe::dp4a((int32_t) wu[11], (int32_t) v2[3], su0);
        sg0 = xe::dp4a((int32_t) wg[12], (int32_t) v3[0], sg0);
        su0 = xe::dp4a((int32_t) wu[12], (int32_t) v3[0], su0);
        sg0 = xe::dp4a((int32_t) wg[13], (int32_t) v3[1], sg0);
        su0 = xe::dp4a((int32_t) wu[13], (int32_t) v3[1], su0);
        sg0 = xe::dp4a((int32_t) wg[14], (int32_t) v3[2], sg0);
        su0 = xe::dp4a((int32_t) wu[14], (int32_t) v3[2], su0);
        sg0 = xe::dp4a((int32_t) wg[15], (int32_t) v3[3], sg0);
        su0 = xe::dp4a((int32_t) wu[15], (int32_t) v3[3], su0);
        if constexpr (F == kStrataFmtS8) {
            ag[i] = sycl::fma(effg * xb.d, (float) sg0, ag[i]);
            au[i] = sycl::fma(effu * xb.d, (float) su0, au[i]);
        } else {
            ag[i] = sycl::fma(effg, sycl::fma((float) sg0, xb.d, -H * xb.s), ag[i]);
            au[i] = sycl::fma(effu, sycl::fma((float) su0, xb.d, -H * xb.s), au[i]);
        }
    }
}

template <int F>
inline void sk_unpack8_lane8(const uint8_t* pl, int sg, int lg, uint32_t& w0, uint32_t& w1) {
    if constexpr (F == kStrataFmtS2) {
        const uint32_t b = ld16_u(pl + (size_t) sg * 16u + (size_t) lg * 2u);
        w0 = sk_unpack_s2_byte(b & 0xFFu);
        w1 = sk_unpack_s2_byte(b >> 8);
    } else if constexpr (F == kStrataFmtS3) {
        const uint32_t b = ld16_u(pl + (size_t) sg * 16u + (size_t) lg * 2u);
        const uint32_t hb = pl[64u + (size_t) sg * 8u + (size_t) lg];
        w0 = sk_unpack_s2_byte(b & 0xFFu) | sk_unpack_s3_h4(hb);
        w1 = sk_unpack_s2_byte(b >> 8) | sk_unpack_s3_h4(hb >> 4);
    } else if constexpr (F == kStrataFmtS4) {
        const uint32_t r = ld32_u16(pl + (size_t) sg * 32u + (size_t) lg * 4u);
        w0 = sk_unpack_s4_u16(r & 0xFFFFu);
        w1 = sk_unpack_s4_u16(r >> 16);
    } else if constexpr (F == kStrataFmtS5) {
        const uint32_t r = ld32_u16(pl + (size_t) sg * 32u + (size_t) lg * 4u);
        const uint32_t hb = pl[128u + (size_t) sg * 8u + (size_t) lg];
        w0 = sk_unpack_s4_u16(r & 0xFFFFu) | sk_unpack_s5_h4(hb);
        w1 = sk_unpack_s4_u16(r >> 16) | sk_unpack_s5_h4(hb >> 4);
    } else if constexpr (F == kStrataFmtS6) {
        const uint32_t r = ld32_u16(pl + (size_t) sg * 32u + (size_t) lg * 4u);
        const uint32_t h = ld16_u(pl + 128u + (size_t) sg * 16u + (size_t) lg * 2u);
        w0 = sk_unpack_s4_u16(r & 0xFFFFu) | sk_unpack_s6_hbyte(h & 0xFFu);
        w1 = sk_unpack_s4_u16(r >> 16) | sk_unpack_s6_hbyte(h >> 8);
    } else {
        w0 = ld32_u16(pl + (size_t) sg * 64u + (size_t) lg * 8u);
        w1 = ld32_u16(pl + (size_t) sg * 64u + (size_t) lg * 8u + 4u);
    }
}

// Paired gate+up S_K group `g` DP4a sharing each SLM activation word load between gate and up.
template <int F, int TM, typename SlmAcc>
inline void sk_gu_g64_dp4a_slm(const uint8_t* bg, const uint8_t* bu, int g, const SlmAcc& s_xq_u32, float* ag,
                               float* au) {
    constexpr float H = sk_half(F);
    const float effg = h2f_bits(ld16_u(bg)) * ((float) bg[2 + g] * (1.0f / 255.0f));
    const float effu = h2f_bits(ld16_u(bu)) * ((float) bu[2 + g] * (1.0f / 255.0f));
    const uint8_t* plg = bg + 6;
    const uint8_t* plu = bu + 6;
    const int g_off = g * 20;
    int32_t isg[TM], isu[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) { isg[i] = 0; isu[i] = 0; }

    if constexpr (F == kStrataFmtS2) {
        const uint8_t* lg = plg + (size_t) g * 16u;
        const uint8_t* lu = plu + (size_t) g * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t rg = ld32_u16(lg + (size_t) k * 4u);
            const uint32_t ru = ld32_u16(lu + (size_t) k * 4u);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int32_t wg = (int32_t) sk_unpack_s2_byte((rg >> (c * 8)) & 0xFFu);
                const int32_t wu = (int32_t) sk_unpack_s2_byte((ru >> (c * 8)) & 0xFFu);
                const int widx = k * 4 + c;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int32_t xq = (int32_t) s_xq_u32[i * 80 + g_off + widx];
                    isg[i] = xe::dp4a(wg, xq, isg[i]);
                    isu[i] = xe::dp4a(wu, xq, isu[i]);
                }
            }
        }
    } else if constexpr (F == kStrataFmtS3) {
        const uint8_t* lg = plg + (size_t) g * 16u;
        const uint8_t* lu = plu + (size_t) g * 16u;
        const uint32_t hg0 = ld32_u16(plg + 64u + (size_t) g * 8u);
        const uint32_t hg1 = ld32_u16(plg + 64u + (size_t) g * 8u + 4u);
        const uint32_t hu0 = ld32_u16(plu + 64u + (size_t) g * 8u);
        const uint32_t hu1 = ld32_u16(plu + 64u + (size_t) g * 8u + 4u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t rg = ld32_u16(lg + (size_t) k * 4u);
            const uint32_t ru = ld32_u16(lu + (size_t) k * 4u);
            const uint32_t h16g = (k < 2) ? (hg0 >> (k * 16)) : (hg1 >> ((k - 2) * 16));
            const uint32_t h16u = (k < 2) ? (hu0 >> (k * 16)) : (hu1 >> ((k - 2) * 16));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int32_t wg = (int32_t) (sk_unpack_s2_byte((rg >> (c * 8)) & 0xFFu) | sk_unpack_s3_h4(h16g >> (c * 4)));
                const int32_t wu = (int32_t) (sk_unpack_s2_byte((ru >> (c * 8)) & 0xFFu) | sk_unpack_s3_h4(h16u >> (c * 4)));
                const int widx = k * 4 + c;
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int32_t xq = (int32_t) s_xq_u32[i * 80 + g_off + widx];
                    isg[i] = xe::dp4a(wg, xq, isg[i]);
                    isu[i] = xe::dp4a(wu, xq, isu[i]);
                }
            }
        }
    } else if constexpr (F == kStrataFmtS4) {
        const uint8_t* lg = plg + (size_t) g * 32u;
        const uint8_t* lu = plu + (size_t) g * 32u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t rg = ld32_u16(lg + (size_t) k * 4u);
            const uint32_t ru = ld32_u16(lu + (size_t) k * 4u);
            const int32_t wg0 = (int32_t) sk_unpack_s4_u16(rg & 0xFFFFu);
            const int32_t wg1 = (int32_t) sk_unpack_s4_u16(rg >> 16);
            const int32_t wu0 = (int32_t) sk_unpack_s4_u16(ru & 0xFFFFu);
            const int32_t wu1 = (int32_t) sk_unpack_s4_u16(ru >> 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int32_t x0 = (int32_t) s_xq_u32[i * 80 + g_off + k * 2];
                const int32_t x1 = (int32_t) s_xq_u32[i * 80 + g_off + k * 2 + 1];
                isg[i] = xe::dp4a(wg0, x0, isg[i]);
                isg[i] = xe::dp4a(wg1, x1, isg[i]);
                isu[i] = xe::dp4a(wu0, x0, isu[i]);
                isu[i] = xe::dp4a(wu1, x1, isu[i]);
            }
        }
    } else if constexpr (F == kStrataFmtS5) {
        const uint8_t* lg = plg + (size_t) g * 32u;
        const uint8_t* lu = plu + (size_t) g * 32u;
        const uint32_t hg0 = ld32_u16(plg + 128u + (size_t) g * 8u);
        const uint32_t hg1 = ld32_u16(plg + 128u + (size_t) g * 8u + 4u);
        const uint32_t hu0 = ld32_u16(plu + 128u + (size_t) g * 8u);
        const uint32_t hu1 = ld32_u16(plu + 128u + (size_t) g * 8u + 4u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t rg = ld32_u16(lg + (size_t) k * 4u);
            const uint32_t ru = ld32_u16(lu + (size_t) k * 4u);
            const uint32_t h8g = (k < 4) ? (hg0 >> (k * 8)) : (hg1 >> ((k - 4) * 8));
            const uint32_t h8u = (k < 4) ? (hu0 >> (k * 8)) : (hu1 >> ((k - 4) * 8));
            const int32_t wg0 = (int32_t) (sk_unpack_s4_u16(rg & 0xFFFFu) | sk_unpack_s5_h4(h8g));
            const int32_t wg1 = (int32_t) (sk_unpack_s4_u16(rg >> 16) | sk_unpack_s5_h4(h8g >> 4));
            const int32_t wu0 = (int32_t) (sk_unpack_s4_u16(ru & 0xFFFFu) | sk_unpack_s5_h4(h8u));
            const int32_t wu1 = (int32_t) (sk_unpack_s4_u16(ru >> 16) | sk_unpack_s5_h4(h8u >> 4));
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int32_t x0 = (int32_t) s_xq_u32[i * 80 + g_off + k * 2];
                const int32_t x1 = (int32_t) s_xq_u32[i * 80 + g_off + k * 2 + 1];
                isg[i] = xe::dp4a(wg0, x0, isg[i]);
                isg[i] = xe::dp4a(wg1, x1, isg[i]);
                isu[i] = xe::dp4a(wu0, x0, isu[i]);
                isu[i] = xe::dp4a(wu1, x1, isu[i]);
            }
        }
    } else if constexpr (F == kStrataFmtS6) {
        const uint8_t* lg = plg + (size_t) g * 32u;
        const uint8_t* lu = plu + (size_t) g * 32u;
        const uint8_t* hgp = plg + 128u + (size_t) g * 16u;
        const uint8_t* hup = plu + 128u + (size_t) g * 16u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t hrg = ld32_u16(hgp + (size_t) k * 4u);
            const uint32_t hru = ld32_u16(hup + (size_t) k * 4u);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint32_t lrg = ld32_u16(lg + (size_t) (k * 2 + c) * 4u);
                const uint32_t lru = ld32_u16(lu + (size_t) (k * 2 + c) * 4u);
                const int widx = k * 4 + c * 2;
                const int32_t wg0 = (int32_t) (sk_unpack_s4_u16(lrg & 0xFFFFu) | sk_unpack_s6_hbyte((hrg >> (c * 16)) & 0xFFu));
                const int32_t wg1 = (int32_t) (sk_unpack_s4_u16(lrg >> 16) | sk_unpack_s6_hbyte((hrg >> (c * 16 + 8)) & 0xFFu));
                const int32_t wu0 = (int32_t) (sk_unpack_s4_u16(lru & 0xFFFFu) | sk_unpack_s6_hbyte((hru >> (c * 16)) & 0xFFu));
                const int32_t wu1 = (int32_t) (sk_unpack_s4_u16(lru >> 16) | sk_unpack_s6_hbyte((hru >> (c * 16 + 8)) & 0xFFu));
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int32_t x0 = (int32_t) s_xq_u32[i * 80 + g_off + widx];
                    const int32_t x1 = (int32_t) s_xq_u32[i * 80 + g_off + widx + 1];
                    isg[i] = xe::dp4a(wg0, x0, isg[i]);
                    isg[i] = xe::dp4a(wg1, x1, isg[i]);
                    isu[i] = xe::dp4a(wu0, x0, isu[i]);
                    isu[i] = xe::dp4a(wu1, x1, isu[i]);
                }
            }
        }
    } else {
        const uint8_t* lg = plg + (size_t) g * 64u;
        const uint8_t* lu = plu + (size_t) g * 64u;
#pragma unroll
        for (int widx = 0; widx < 16; ++widx) {
            const int32_t wg = (int32_t) ld32_u16(lg + (size_t) widx * 4u);
            const int32_t wu = (int32_t) ld32_u16(lu + (size_t) widx * 4u);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int32_t xq = (int32_t) s_xq_u32[i * 80 + g_off + widx];
                isg[i] = xe::dp4a(wg, xq, isg[i]);
                isu[i] = xe::dp4a(wu, xq, isu[i]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const float xd = sycl::bit_cast<float>(s_xq_u32[i * 80 + g_off + 16]);
        if constexpr (F == kStrataFmtS8) {
            ag[i] = sycl::fma(effg * xd, (float) isg[i], ag[i]);
            au[i] = sycl::fma(effu * xd, (float) isu[i], au[i]);
        } else {
            const float xs = sycl::bit_cast<float>(s_xq_u32[i * 80 + g_off + 17]);
            ag[i] = sycl::fma(effg, sycl::fma((float) isg[i], xd, -H * xs), ag[i]);
            au[i] = sycl::fma(effu, sycl::fma((float) isu[i], xd, -H * xs), au[i]);
        }
    }
}

template <int F, int TM>
void launch_linear_sk_q8_tm(sycl::queue& q, const uint8_t* W, int N, int K, const StrataQ8_1_G64* x_g64, float* Y,
                            int M) {
    constexpr int SB = sk_sb_bytes(F);
    constexpr int kRows = 64;  // 256 threads / 4 lanes per row
    const int nsb = K >> 8;
    const int nb = K >> 6;
    const size_t rowb = (size_t) nsb * (size_t) SB;
    const size_t groups = (size_t) ((N + kRows - 1) / kRows);
    const size_t m_tiles = (size_t) ((M + TM - 1) / TM);
    const auto* x_u32 = reinterpret_cast<const uint32_t*>(x_g64);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_xq(sycl::range<1>((size_t) TM * 80u), h);
        h.parallel_for(sycl::nd_range<2>({m_tiles, groups * 256u}, {1, 256u}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 256) {
            const int m0 = (int) it.get_group(0) * TM;
            const int mm = sycl::min(TM, M - m0);
            const int lid = (int) it.get_local_id(1);
            const int row_any = (int) it.get_group(1) * kRows + (lid >> 2);
            const int g = lid & 3;
            const bool live = row_any < N;
            const int row = live ? row_any : N - 1;
            const uint8_t* rp = W + (size_t) row * rowb;
            float acc[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) acc[i] = 0.0f;

            for (int sbi = 0; sbi < nsb; ++sbi) {
                for (int u = lid; u < TM * 80; u += 256) {
                    const int ti = u / 80;
                    const int off = u - ti * 80;
                    const int mi = m0 + (ti < mm ? ti : 0);
                    s_xq[u] = x_u32[((size_t) mi * (size_t) nb + (size_t) sbi * 4u) * 20u + (size_t) off];
                }
                sycl::group_barrier(it.get_group());
                sk_g64_dp4a_slm<F, TM>(rp + (size_t) sbi * (size_t) SB, g, s_xq, acc);
                sycl::group_barrier(it.get_group());
            }
            auto sg = it.get_sub_group();
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float v = lane4_sum(sg, acc[i]);
                if (g == 0 && live && i < mm) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v;
            }
        });
    });
}

template <int F>
void launch_linear_sk_q8(sycl::queue& q, const uint8_t* W, int N, int K, const StrataQ8_1_G64* x_g64, float* Y, int M) {
    if (M == 1) launch_linear_sk_q8_tm<F, 1>(q, W, N, K, x_g64, Y, M);
    else if (M <= 4) launch_linear_sk_q8_tm<F, 4>(q, W, N, K, x_g64, Y, M);
    else launch_linear_sk_q8_tm<F, 8>(q, W, N, K, x_g64, Y, M);
}

template <int LANE>
void launch_q8row_vec4_m1(sycl::queue& q, const float* scales, const sycl::vec<int32_t, 4>* qw16,
                          const sycl::vec<int32_t, 4>* xq16, const float* xsc, float* Y, int N, int K16) {
    constexpr int kWgLocal = 128;
    constexpr int kRows = kWgLocal / LANE;
    const size_t groups = (size_t) ((N + kRows - 1) / kRows);
    q.parallel_for(sycl::nd_range<1>(groups * kWgLocal, kWgLocal),
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int row_any = (int) it.get_group(0) * kRows + (lid / LANE);
        const int lane = lid & (LANE - 1);
        const bool live = row_any < N;
        const int row = live ? row_any : N - 1;
        const float wsc = scales[row];
        const auto* wp = qw16 + (size_t) row * (size_t) K16;
        int32_t acc0 = 0, acc1 = 0;
        for (int k = lane; k < K16; k += LANE) {
            const auto wv = wp[k];
            const auto xv = xq16[k];
            acc0 = xe::dp4a(wv[0], xv[0], acc0);
            acc1 = xe::dp4a(wv[1], xv[1], acc1);
            acc0 = xe::dp4a(wv[2], xv[2], acc0);
            acc1 = xe::dp4a(wv[3], xv[3], acc1);
        }
        const int32_t s = lane_sum_n<LANE>(sg, acc0 + acc1);
        if (lane == 0 && live) Y[(size_t) row] = (float) s * (wsc * xsc[0]);
    });
}

template <int LANE, int TM>
void launch_q8row_vec4_mn_tm(sycl::queue& q, const float* scales, const sycl::vec<int32_t, 4>* qw16,
                             const sycl::vec<int32_t, 4>* xq16, const float* xsc, float* Y, int N, int K16, int M) {
    constexpr int kWgLocal = 128;
    constexpr int kRows = kWgLocal / LANE;
    const size_t groups = (size_t) ((N + kRows - 1) / kRows);
    const size_t n_mt = (size_t) ((M + TM - 1) / TM);
    q.parallel_for(sycl::nd_range<2>({groups, n_mt * kWgLocal}, {1, kWgLocal}),
                   [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(1);
        const int row_any = (int) it.get_group(0) * kRows + (lid / LANE);
        const int m0 = (int) it.get_group(1) * TM;
        const int mm = sycl::min(TM, M - m0);
        const int lane = lid & (LANE - 1);
        const bool live = row_any < N;
        const int row = live ? row_any : N - 1;
        const float wsc = scales[row];
        const auto* wp = qw16 + (size_t) row * (size_t) K16;
        int32_t acc[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) acc[i] = 0;
        for (int k = lane; k < K16; k += LANE) {
            const auto wv = wp[k];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (i < mm) {
                    const auto xv = xq16[(size_t) (m0 + i) * (size_t) K16 + (size_t) k];
                    int32_t a = acc[i];
                    a = xe::dp4a(wv[0], xv[0], a);
                    a = xe::dp4a(wv[1], xv[1], a);
                    a = xe::dp4a(wv[2], xv[2], a);
                    a = xe::dp4a(wv[3], xv[3], a);
                    acc[i] = a;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < mm) {
                const int32_t s = lane_sum_n<LANE>(sg, acc[i]);
                if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = (float) s * (wsc * xsc[m0 + i]);
            }
        }
    });
}

template <int LANE, int TM>
void launch_q8row_vec4_mn_4r(sycl::queue& q, const float* scales, const sycl::vec<int32_t, 4>* qw16,
                             const sycl::vec<int32_t, 4>* xq16, const float* xsc, float* Y, int N, int K16, int M) {
    constexpr int kWgLocal = 128;
    constexpr int kWarps = kWgLocal / LANE;
    constexpr int kRows = kWarps * 4;
    const size_t groups = (size_t) ((N + kRows - 1) / kRows);
    const size_t n_mt = (size_t) ((M + TM - 1) / TM);
    q.parallel_for(sycl::nd_range<2>({groups, n_mt * kWgLocal}, {1, kWgLocal}),
                   [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(1);
        const int rbase = (int) it.get_group(0) * kRows + (lid / LANE) * 4;
        const int m0 = (int) it.get_group(1) * TM;
        const int mm = sycl::min(TM, M - m0);
        const int lane = lid & (LANE - 1);
        const int r0 = (rbase + 0 < N) ? (rbase + 0) : (N - 1);
        const int r1 = (rbase + 1 < N) ? (rbase + 1) : (N - 1);
        const int r2 = (rbase + 2 < N) ? (rbase + 2) : (N - 1);
        const int r3 = (rbase + 3 < N) ? (rbase + 3) : (N - 1);
        const auto* wp0 = qw16 + (size_t) r0 * (size_t) K16;
        const auto* wp1 = qw16 + (size_t) r1 * (size_t) K16;
        const auto* wp2 = qw16 + (size_t) r2 * (size_t) K16;
        const auto* wp3 = qw16 + (size_t) r3 * (size_t) K16;
        int32_t a0[TM], a1[TM], a2[TM], a3[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) { a0[i] = 0; a1[i] = 0; a2[i] = 0; a3[i] = 0; }
        for (int k = lane; k < K16; k += LANE) {
            const auto w0 = wp0[k];
            const auto w1 = wp1[k];
            const auto w2 = wp2[k];
            const auto w3 = wp3[k];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (i < mm) {
                    const auto xv = xq16[(size_t) (m0 + i) * (size_t) K16 + (size_t) k];
                    a0[i] = xe::dp4a(w0[3], xv[3], xe::dp4a(w0[2], xv[2], xe::dp4a(w0[1], xv[1], xe::dp4a(w0[0], xv[0], a0[i]))));
                    a1[i] = xe::dp4a(w1[3], xv[3], xe::dp4a(w1[2], xv[2], xe::dp4a(w1[1], xv[1], xe::dp4a(w1[0], xv[0], a1[i]))));
                    a2[i] = xe::dp4a(w2[3], xv[3], xe::dp4a(w2[2], xv[2], xe::dp4a(w2[1], xv[1], xe::dp4a(w2[0], xv[0], a2[i]))));
                    a3[i] = xe::dp4a(w3[3], xv[3], xe::dp4a(w3[2], xv[2], xe::dp4a(w3[1], xv[1], xe::dp4a(w3[0], xv[0], a3[i]))));
                }
            }
        }
        const float wsc0 = scales[r0], wsc1 = scales[r1], wsc2 = scales[r2], wsc3 = scales[r3];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < mm) {
                const int32_t s0 = lane_sum_n<LANE>(sg, a0[i]);
                const int32_t s1 = lane_sum_n<LANE>(sg, a1[i]);
                const int32_t s2 = lane_sum_n<LANE>(sg, a2[i]);
                const int32_t s3 = lane_sum_n<LANE>(sg, a3[i]);
                if (lane == 0) {
                    const float xs = xsc[m0 + i];
                    const size_t ybase = (size_t) (m0 + i) * (size_t) N;
                    if (rbase + 0 < N) Y[ybase + (size_t) (rbase + 0)] = (float) s0 * (wsc0 * xs);
                    if (rbase + 1 < N) Y[ybase + (size_t) (rbase + 1)] = (float) s1 * (wsc1 * xs);
                    if (rbase + 2 < N) Y[ybase + (size_t) (rbase + 2)] = (float) s2 * (wsc2 * xs);
                    if (rbase + 3 < N) Y[ybase + (size_t) (rbase + 3)] = (float) s3 * (wsc3 * xs);
                }
            }
        }
    });
}

template <int LANE>
void launch_q8row_vec4_mn(sycl::queue& q, const float* scales, const sycl::vec<int32_t, 4>* qw16,
                          const sycl::vec<int32_t, 4>* xq16, const float* xsc, float* Y, int N, int K16, int M) {
    if (M <= 8) launch_q8row_vec4_mn_tm<LANE, 8>(q, scales, qw16, xq16, xsc, Y, N, K16, M);
    else launch_q8row_vec4_mn_4r<LANE, 8>(q, scales, qw16, xq16, xsc, Y, N, K16, M);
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
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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

void strata_quantize_q8_1_g64(const float* X, int M, int K, StrataQ8_1_G64* out, void* stream) {
    if (M <= 0 || K <= 0) return;
    const int nb = K >> 6;
    const size_t total_blk = (size_t) M * (size_t) nb;
    const size_t groups = (total_blk + 15u) / 16u;
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256u, 256u),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const size_t bidx = (size_t) it.get_group(0) * 16u + (size_t) (lid >> 4);
        const int lane = lid & 15;
        const bool live = bidx < total_blk;
        const size_t safe_b = live ? bidx : (total_blk - 1u);
        const float* xp = X + safe_b * 64u + (size_t) lane * 4u;
        const auto xv = *reinterpret_cast<const sycl::vec<float, 4>*>(xp);
        const float amax = sycl::fmax(sycl::fmax(sycl::fabs(xv[0]), sycl::fabs(xv[1])),
                                      sycl::fmax(sycl::fabs(xv[2]), sycl::fabs(xv[3])));
        const float gmax = lane16_max(sg, amax);
        const float d = gmax * (1.0f / 127.0f);
        const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
        const int q0 = sycl::clamp((int) sycl::rint(xv[0] * inv), -127, 127);
        const int q1 = sycl::clamp((int) sycl::rint(xv[1] * inv), -127, 127);
        const int q2 = sycl::clamp((int) sycl::rint(xv[2] * inv), -127, 127);
        const int q3 = sycl::clamp((int) sycl::rint(xv[3] * inv), -127, 127);
        const int32_t qsum = lane16_sum(sg, (int32_t) (q0 + q1 + q2 + q3));
        if (live) {
            const uint32_t packed = ((uint32_t) (q0 & 0xFF)) | ((uint32_t) (q1 & 0xFF) << 8) |
                                    ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
            StrataQ8_1_G64* dst = out + bidx;
            reinterpret_cast<uint32_t*>(dst->qs)[lane] = packed;
            if (lane == 0) {
                dst->d = d;
                dst->s = d * (float) qsum;
            }
        }
    });
}

void strata_linear_sk_q8(int32_t fmt, const uint8_t* W, int N, int K, const StrataQ8_1_G64* x_g64, float* Y, int M,
                         void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    sycl::queue& q = Q(stream);
    switch (fmt) {
        case kStrataFmtS2: launch_linear_sk_q8<kStrataFmtS2>(q, W, N, K, x_g64, Y, M); return;
        case kStrataFmtS3: launch_linear_sk_q8<kStrataFmtS3>(q, W, N, K, x_g64, Y, M); return;
        case kStrataFmtS4: launch_linear_sk_q8<kStrataFmtS4>(q, W, N, K, x_g64, Y, M); return;
        case kStrataFmtS5: launch_linear_sk_q8<kStrataFmtS5>(q, W, N, K, x_g64, Y, M); return;
        case kStrataFmtS6: launch_linear_sk_q8<kStrataFmtS6>(q, W, N, K, x_g64, Y, M); return;
        case kStrataFmtS8: launch_linear_sk_q8<kStrataFmtS8>(q, W, N, K, x_g64, Y, M); return;
        default: throw std::runtime_error("linear_sk_q8: unsupported format " + std::to_string(fmt));
    }
}

void strata_quantize_x_q8(const float* X, int M, int K, int8_t* xq, float* xsc, void* stream) {
    if (M <= 0 || K <= 0) return;
    const bool vec4 = (K & 3) == 0 && (reinterpret_cast<uintptr_t>(X) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(xq) & 3u) == 0;
    if (vec4) {
        const int K4 = K >> 2;
        Q(stream).submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(kWg / kLane), h);
            h.parallel_for(sycl::nd_range<1>((size_t) M * kWg, kWg),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
                const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
                const auto* xp4 = reinterpret_cast<const sycl::vec<float, 4>*>(X + (size_t) m * (size_t) K);
                float amax = 0.0f;
                for (int k = tid; k < K4; k += kWg) {
                    const auto v = xp4[k];
                    amax = sycl::fmax(amax, sycl::fmax(sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])),
                                                       sycl::fmax(sycl::fabs(v[2]), sycl::fabs(v[3]))));
                }
                const float gmax = wg_max16<kWg>(it, slm, amax);
                const float d = gmax * (1.0f / 127.0f);
                const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
                if (tid == 0) xsc[m] = d;
                auto* dst4 = reinterpret_cast<uint32_t*>(xq + (size_t) m * (size_t) K);
                for (int k = tid; k < K4; k += kWg) {
                    const auto v = xp4[k];
                    const uint32_t q0 = (uint32_t) (sycl::clamp((int) sycl::rint(v[0] * inv), -127, 127) & 0xFF);
                    const uint32_t q1 = (uint32_t) (sycl::clamp((int) sycl::rint(v[1] * inv), -127, 127) & 0xFF);
                    const uint32_t q2 = (uint32_t) (sycl::clamp((int) sycl::rint(v[2] * inv), -127, 127) & 0xFF);
                    const uint32_t q3 = (uint32_t) (sycl::clamp((int) sycl::rint(v[3] * inv), -127, 127) & 0xFF);
                    dst4[k] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
            });
        });
        return;
    }
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(kWg / kLane), h);
        h.parallel_for(sycl::nd_range<1>((size_t) M * kWg, kWg),
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
    const int n_scales = N_total > 0 ? N_total : N;
    const auto* scales = reinterpret_cast<const float*>(W);
    const uint8_t* qw_ptr = W + (size_t) n_scales * 4u;
    const bool vec16 = (K & 15) == 0 && ((reinterpret_cast<uintptr_t>(qw_ptr) | reinterpret_cast<uintptr_t>(xq)) & 15u) == 0;
    if (vec16) {
        const auto* qw16 = reinterpret_cast<const sycl::vec<int32_t, 4>*>(qw_ptr);
        const auto* xq16 = reinterpret_cast<const sycl::vec<int32_t, 4>*>(xq);
        const int K16 = K >> 4;
        const bool sg16 = device_has_sg16(q);
        if (M == 1) {
            if (sg16) launch_q8row_vec4_m1<16>(q, scales, qw16, xq16, xsc, Y, N, K16);
            else launch_q8row_vec4_m1<32>(q, scales, qw16, xq16, xsc, Y, N, K16);
        } else {
            if (sg16) launch_q8row_vec4_mn<16>(q, scales, qw16, xq16, xsc, Y, N, K16, M);
            else launch_q8row_vec4_mn<32>(q, scales, qw16, xq16, xsc, Y, N, K16, M);
        }
        return;
    }
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    const auto* qw4 = reinterpret_cast<const int32_t*>(qw_ptr);
    const auto* xq4 = reinterpret_cast<const int32_t*>(xq);
    const int K4 = K >> 2;
    q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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

namespace {

// The 16 codes of one 16-column sub-block of a dense SF4 / MX8 row, as FP32 (SF4: E2M1 nibbles, low nibble the even
// column; MX8: E4M3 bytes), and the sub-block's scale: SF4's E4M3 per 16 columns, MX8's UE8M0 per 32.  The rows'
// starts are 8-byte (SF4) / 16-byte (MX8) aligned because K is a multiple of 32 and the payloads 64-byte aligned.
template <bool SF4>
inline float fp4fp8_codes(const uint8_t* wr, const uint8_t* sr, int b, float (&w)[16]) {
    if constexpr (SF4) {
        sf4_unpack16_f32(wr + (size_t) b * 8u, w);
        return e4m3_to_f32(sr[b]) * 0.5f;
    } else {
        const auto p = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wr + (size_t) b * 16u);
#pragma unroll
        for (int j = 0; j < 16; ++j) w[j] = e4m3_to_f32((p[j >> 2] >> ((j & 3) * 8)) & 0xFFu);
        return ue8m0_to_f32(sr[b >> 1]);
    }
}

// Row r's codes and scales of a dense SF4 matrix (a 16-byte header {amax, denominator, 0, 0}, then E2M1 [Nt][K/2],
// then E4M3 [Nt][K/16]) or MX8 matrix (E4M3 [Nt][K], then UE8M0 [Nt][K/32]); `outer` SF4's amax / denominator.
template <bool SF4>
inline void fp4fp8_row(const uint8_t* W, int Nt, int K, int r, const uint8_t*& wr, const uint8_t*& sr, float& outer) {
    if constexpr (SF4) {
        const auto* hdr = reinterpret_cast<const float*>(W);
        outer = hdr[0] / hdr[1];
        wr = W + 16 + (size_t) r * (size_t) (K >> 1);
        sr = W + 16 + (size_t) Nt * (size_t) (K >> 1) + (size_t) r * (size_t) (K >> 4);
    } else {
        outer = 1.0f;
        wr = W + (size_t) r * (size_t) K;
        sr = W + (size_t) Nt * (size_t) K + (size_t) r * (size_t) (K >> 5);
    }
}

// Dense SF4 / MX8 rows against FP32 activations, exactly as the codes decode: a row a 16-lane group, each lane summing
// code x activation over its 16-column sub-blocks in FP32 and multiplying by the sub-block's scale, SF4's per-tensor
// amax / denominator last; up to 4 tokens a pass over the row.
template <bool SF4>
void launch_linear_fp4fp8(sycl::queue& q, const uint8_t* W, int N, int Nt, int K, const float* X, float* Y, int M) {
    const int nb = K >> 4;
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const int row_any = (int) it.get_group(0) * kRowsPerWg + (lid >> 4);
        const int lane = lid & 15;
        const bool live = row_any < N;
        const int row = live ? row_any : N - 1;
        const uint8_t *wr = nullptr, *sr = nullptr;
        float outer = 1.0f;
        fp4fp8_row<SF4>(W, Nt, K, row, wr, sr, outer);
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = sycl::min(4, M - m0);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = lane; b < nb; b += kLane) {
                float w[16];
                const float sc = fp4fp8_codes<SF4>(wr, sr, b, w);
                for (int i = 0; i < mm; ++i) {
                    const auto* xp =
                        reinterpret_cast<const sycl::vec<float, 4>*>(X + (size_t) (m0 + i) * (size_t) K + (size_t) b * 16u);
                    float d = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const auto xv = xp[c];
                        d = sycl::fma(w[4 * c + 0], xv[0], d);
                        d = sycl::fma(w[4 * c + 1], xv[1], d);
                        d = sycl::fma(w[4 * c + 2], xv[2], d);
                        d = sycl::fma(w[4 * c + 3], xv[3], d);
                    }
                    acc[i] = sycl::fma(d, sc, acc[i]);
                }
            }
            for (int i = 0; i < mm; ++i) {
                const float v = lane16_sum(sg, acc[i]);
                if (lane == 0 && live) Y[(size_t) (m0 + i) * (size_t) N + (size_t) row] = v * outer;
            }
        }
    });
}

// Rows [n0, n0 + nc) of a dense SF4 / MX8 matrix as FP16 [nc][K], each value (code x scale) x SF4's outer factor in
// FP32 before the one rounding to FP16.
template <bool SF4>
void launch_dequant_fp4fp8_f16(sycl::queue& q, const uint8_t* W, int n0, int nc, int Nt, int K, sycl::half* dst) {
    const int nb = K >> 4;
    const size_t gx = (size_t) ((nb + 255) / 256);
    q.parallel_for(sycl::nd_range<2>({(size_t) nc, gx * 256u}, {1, 256u}), [=](sycl::nd_item<2> it) {
        const int r = (int) it.get_group(0);
        const int b = (int) it.get_group(1) * 256 + (int) it.get_local_id(1);
        if (b >= nb) return;
        const uint8_t *wr = nullptr, *sr = nullptr;
        float outer = 1.0f;
        fp4fp8_row<SF4>(W, Nt, K, n0 + r, wr, sr, outer);
        float w[16];
        const float sc = fp4fp8_codes<SF4>(wr, sr, b, w) * outer;
        sycl::vec<sycl::half, 8> lo, hi;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            lo[j] = (sycl::half) (w[j] * sc);
            hi[j] = (sycl::half) (w[8 + j] * sc);
        }
        auto* dp = reinterpret_cast<sycl::vec<sycl::half, 8>*>(dst + (size_t) r * (size_t) K + (size_t) b * 16u);
        dp[0] = lo;
        dp[1] = hi;
    });
}

}  // namespace

void strata_linear_decode(int32_t fmt, const uint8_t* W, int N, int N_total, int K, const float* X, float* Y, int M,
                          int8_t* xq_scratch, float* xsc_scratch, void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    sycl::queue& q = Q(stream);
    const size_t groups = (size_t) ((N + kRowsPerWg - 1) / kRowsPerWg);
    if (fmt == kStrataFmtSf4 || fmt == kStrataFmtMx8) {
        if ((K & 31) != 0) throw std::runtime_error("linear_decode: SF4/MX8 rows need K a multiple of 32");
        const int Nt = N_total > 0 ? N_total : N;
        if (fmt == kStrataFmtSf4) launch_linear_fp4fp8<true>(q, W, N, Nt, K, X, Y, M);
        else launch_linear_fp4fp8<false>(q, W, N, Nt, K, X, Y, M);
        return;
    }
    if (fmt == kStrataFmtQ8Row) {
        strata_quantize_x_q8(X, M, K, xq_scratch, xsc_scratch, stream);
        strata_linear_q8row_prequant(W, N, N_total, K, xq_scratch, xsc_scratch, Y, M, stream);
        return;
    }
    if (fmt == kStrataFmtBf16) {
        const auto* wb = reinterpret_cast<const uint16_t*>(W);
        if (M == 1 && (K & 3) == 0 && (reinterpret_cast<uintptr_t>(X) & 15u) == 0) {
            q.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
        const bool vec4 = (K & 3) == 0 && ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(X)) & 15u) == 0;
        if (vec4 && M <= 32 && N <= 512) {
            const int K4 = K >> 2;
            const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(wf);
            const auto* xf4 = reinterpret_cast<const sycl::vec<float, 4>*>(X);
            if (M == 1) {
                q.submit([&](sycl::handler& h) {
                    sycl::local_accessor<float, 1> slm(sycl::range<1>(kWg / kLane), h);
                    h.parallel_for(sycl::nd_range<1>((size_t) N * kWg, kWg),
                                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
                        const int row = (int) it.get_group(0);
                        const int tid = (int) it.get_local_id(0);
                        const auto* wp = wf4 + (size_t) row * (size_t) K4;
                        float acc = 0.0f;
                        for (int k = tid; k < K4; k += kWg) {
                            const auto wv = wp[k];
                            const auto xv = xf4[k];
                            acc = sycl::fma(wv[0], xv[0], sycl::fma(wv[1], xv[1], sycl::fma(wv[2], xv[2], sycl::fma(wv[3], xv[3], acc))));
                        }
                        const float tot = wg_sum16<kWg>(it, slm, acc);
                        if (tid == 0) Y[(size_t) row] = tot;
                    });
                });
                return;
            }
            constexpr int kMt = 4;
            constexpr int kNsg = kWg / kLane;
            const size_t n_mt = (size_t) ((M + kMt - 1) / kMt);
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> slm(sycl::range<1>((size_t) kNsg * kMt), h);
                h.parallel_for(sycl::nd_range<2>({n_mt, (size_t) N * kWg}, {1, kWg}),
                               [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
                    const int m0 = (int) it.get_group(0) * kMt;
                    const int mm = sycl::min(kMt, M - m0);
                    const int row = (int) it.get_group(1);
                    const int tid = (int) it.get_local_id(1);
                    const auto* wp = wf4 + (size_t) row * (size_t) K4;
                    float acc[kMt] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int k = tid; k < K4; k += kWg) {
                        const auto wv = wp[k];
                        for (int i = 0; i < mm; ++i) {
                            const auto xv = xf4[(size_t) (m0 + i) * (size_t) K4 + (size_t) k];
                            acc[i] = sycl::fma(wv[0], xv[0], sycl::fma(wv[1], xv[1], sycl::fma(wv[2], xv[2], sycl::fma(wv[3], xv[3], acc[i]))));
                        }
                    }
                    auto sg = it.get_sub_group();
                    const int sg_id = tid >> 4;
                    const bool is_head = (tid & 15) == 0;
                    for (int i = 0; i < mm; ++i) {
                        const float s = lane16_sum(sg, acc[i]);
                        if (is_head) slm[sg_id * kMt + i] = s;
                    }
                    sycl::group_barrier(it.get_group());
                    if (tid < mm) {
                        float tot = slm[tid];
#pragma unroll
                        for (int j = 1; j < kNsg; ++j) tot += slm[j * kMt + tid];
                        Y[(size_t) (m0 + tid) * (size_t) N + (size_t) row] = tot;
                    }
                });
            });
            return;
        }
        if (vec4 && M >= 64 && N >= 64) {
            constexpr int kTm = 32;
            constexpr int kTn = 32;
            constexpr int kTk = 32;
            constexpr int kStr = kTk + 1;  // +1 padding avoids 32-way SLM bank conflicts
            const int K4 = K >> 2;
            const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(wf);
            const auto* xf4 = reinterpret_cast<const sycl::vec<float, 4>*>(X);
            const size_t gn = (size_t) ((N + kTn - 1) / kTn);
            const size_t gm = (size_t) ((M + kTm - 1) / kTm);
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sx(sycl::range<1>((size_t) kTm * kStr), h);
                sycl::local_accessor<float, 1> sw(sycl::range<1>((size_t) kTn * kStr), h);
                h.parallel_for(sycl::nd_range<2>({gn * 256u, gm}, {256u, 1}),
                               [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(256, 1) {
                    const int lid = (int) it.get_local_id(0);
                    const int n0 = (int) it.get_group(0) * kTn;
                    const int m0 = (int) it.get_group(1) * kTm;
                    const int lr = lid >> 3;
                    const int lc4 = lid & 7;
                    const int tx = lid & 15;
                    const int ty = lid >> 4;
                    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
                    const auto grp = it.get_group();
                    for (int k0 = 0; k0 < K; k0 += kTk) {
                        const int k4 = (k0 >> 2) + lc4;
                        sycl::vec<float, 4> xv(0.0f), wv(0.0f);
                        if (k4 < K4) {
                            if (m0 + lr < M) xv = xf4[(size_t) (m0 + lr) * (size_t) K4 + (size_t) k4];
                            if (n0 + lr < N) wv = wf4[(size_t) (n0 + lr) * (size_t) K4 + (size_t) k4];
                        }
                        const int sbase = lr * kStr + lc4 * 4;
                        sx[sbase + 0] = xv[0]; sx[sbase + 1] = xv[1]; sx[sbase + 2] = xv[2]; sx[sbase + 3] = xv[3];
                        sw[sbase + 0] = wv[0]; sw[sbase + 1] = wv[1]; sw[sbase + 2] = wv[2]; sw[sbase + 3] = wv[3];
                        sycl::group_barrier(grp);
                        const int x_r0 = (ty * 2 + 0) * kStr;
                        const int x_r1 = (ty * 2 + 1) * kStr;
                        const int w_r0 = (tx * 2 + 0) * kStr;
                        const int w_r1 = (tx * 2 + 1) * kStr;
#pragma unroll 8
                        for (int kk = 0; kk < kTk; ++kk) {
                            const float x0 = sx[x_r0 + kk];
                            const float x1 = sx[x_r1 + kk];
                            const float w0 = sw[w_r0 + kk];
                            const float w1 = sw[w_r1 + kk];
                            c00 = sycl::fma(x0, w0, c00);
                            c01 = sycl::fma(x0, w1, c01);
                            c10 = sycl::fma(x1, w0, c10);
                            c11 = sycl::fma(x1, w1, c11);
                        }
                        sycl::group_barrier(grp);
                    }
                    const int mr0 = m0 + ty * 2;
                    const int nr0 = n0 + tx * 2;
                    if (mr0 < M) {
                        if (nr0 < N) Y[(size_t) mr0 * (size_t) N + (size_t) nr0] = c00;
                        if (nr0 + 1 < N) Y[(size_t) mr0 * (size_t) N + (size_t) (nr0 + 1)] = c01;
                    }
                    if (mr0 + 1 < M) {
                        if (nr0 < N) Y[(size_t) (mr0 + 1) * (size_t) N + (size_t) nr0] = c10;
                        if (nr0 + 1 < N) Y[(size_t) (mr0 + 1) * (size_t) N + (size_t) (nr0 + 1)] = c11;
                    }
                });
            });
            return;
        }
        if (vec4) {
            constexpr int kBm = 16;
            constexpr int kWgF = 128;
            constexpr int kRowsF = kWgF / kLane;
            const int K4 = K >> 2;
            const auto* wf4 = reinterpret_cast<const sycl::vec<float, 4>*>(wf);
            const auto* xf4 = reinterpret_cast<const sycl::vec<float, 4>*>(X);
            const size_t g_n = (size_t) ((N + kRowsF - 1) / kRowsF);
            const size_t n_m_tiles = (size_t) ((M + kBm - 1) / kBm);
            q.parallel_for(sycl::nd_range<2>({g_n * kWgF, n_m_tiles}, {kWgF, 1}),
                           [=](sycl::nd_item<2> it) STRATA_EX_REQD_SG {
                auto sg = it.get_sub_group();
                const int lid = (int) it.get_local_id(0);
                const int row_any = (int) it.get_group(0) * kRowsF + (lid >> 4);
                const int lane = lid & 15;
                const bool live = row_any < N;
                const int row = live ? row_any : N - 1;
                const int m_beg = (int) it.get_group(1) * kBm;
                const int m_end = sycl::min(M, m_beg + kBm);
                const auto* wp = wf4 + (size_t) row * (size_t) K4;
                for (int m0 = m_beg; m0 < m_end; m0 += 4) {
                    const int mm = sycl::min(4, m_end - m0);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int k = lane; k < K4; k += kLane) {
                        const auto wv = wp[k];
                        for (int i = 0; i < mm; ++i) {
                            const auto xv = xf4[(size_t) (m0 + i) * (size_t) K4 + (size_t) k];
                            acc[i] = sycl::fma(wv[0], xv[0], sycl::fma(wv[1], xv[1], sycl::fma(wv[2], xv[2], sycl::fma(wv[3], xv[3], acc[i]))));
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
        // Tile M across work-groups (16 tokens per group) while preserving the stride-16 lane reduction order.
        constexpr int kBm = 16;
        const size_t n_m_tiles = (size_t) ((M + kBm - 1) / kBm);
        q.parallel_for(sycl::nd_range<2>({groups * kWg, n_m_tiles}, {kWg, 1}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(kWg, 1) {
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
    if (fmt == kStrataFmtSf4 || fmt == kStrataFmtMx8) {
        if ((K & 31) != 0 || (reinterpret_cast<uintptr_t>(dst) & 15u) != 0)
            throw std::runtime_error("dequant_dense_f16: SF4/MX8 rows need K a multiple of 32 and an aligned output");
        const int Nt = N_total > 0 ? N_total : (n0 + nc);
        if (fmt == kStrataFmtSf4) launch_dequant_fp4fp8_f16<true>(q, W, n0, nc, Nt, K, dst);
        else launch_dequant_fp4fp8_f16<false>(q, W, n0, nc, Nt, K, dst);
        return;
    }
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
        if ((tot & 3u) == 0 && ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0) {
            const size_t tot4 = tot >> 2;
            const size_t g4 = (tot4 + 255u) / 256u;
            const auto* s4 = reinterpret_cast<const sycl::vec<float, 4>*>(src);
            auto* d4 = reinterpret_cast<sycl::vec<sycl::half, 4>*>(dst);
            q.parallel_for(sycl::nd_range<1>(g4 * 256u, 256u), [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_linear_id();
                if (i < tot4) {
                    const auto v = s4[i];
                    d4[i] = sycl::vec<sycl::half, 4>((sycl::half) v[0], (sycl::half) v[1], (sycl::half) v[2],
                                                     (sycl::half) v[3]);
                }
            });
            return;
        }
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

void strata_moe_plan_tiles(const int32_t* topk_idx, int P, int n_experts, int tile_m, int32_t* tile_exp,
                           int32_t* tile_off, int32_t* tile_cnt, int32_t* pair_list, int32_t* n_tiles_dev,
                           void* stream) {
    if (P <= 0 || n_experts <= 0) return;
    const int tm = std::max(1, tile_m);
    constexpr int kPlanWg = 256;
    if (n_experts <= kPlanWg) {
        Q(stream).submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> sh_cnt(sycl::range<1>((size_t) kPlanWg), h);
            sycl::local_accessor<int32_t, 1> sh_cur(sycl::range<1>((size_t) kPlanWg), h);
            sycl::local_accessor<int32_t, 1> sg_p(sycl::range<1>(kPlanWg / kLane), h);
            sycl::local_accessor<int32_t, 1> sg_t(sycl::range<1>(kPlanWg / kLane), h);
            h.parallel_for(sycl::nd_range<1>(kPlanWg, kPlanWg),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_SG {
                const int tid = (int) it.get_local_id(0);
                sh_cnt[tid] = 0;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < P; i += kPlanWg) {
                    const int e = topk_idx[i];
                    if (e >= 0 && e < n_experts) {
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(sh_cnt[e])
                            .fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());
                auto sg = it.get_sub_group();
                const int sgi = tid >> 4;
                const int lane = tid & 15;
                const int c = (tid < n_experts) ? sh_cnt[tid] : 0;
                const int nt = (c > 0) ? ((c + tm - 1) / tm) : 0;
                const int ex_p = lane16_exclusive_sum(sg, lane, c);
                const int ex_t = lane16_exclusive_sum(sg, lane, nt);
                if (lane == kLane - 1) {
                    sg_p[sgi] = ex_p + c;
                    sg_t[sgi] = ex_t + nt;
                }
                sycl::group_barrier(it.get_group());
                int bp = 0, bt = 0;
                for (int w = 0; w < sgi; ++w) {
                    bp += sg_p[w];
                    bt += sg_t[w];
                }
                const int pp = bp + ex_p;
                const int pt = bt + ex_t;
                sh_cur[tid] = pp;
                if (tid < n_experts && c > 0) {
                    for (int t = 0; t < nt; ++t) {
                        tile_exp[pt + t] = tid;
                        tile_off[pt + t] = pp + t * tm;
                        tile_cnt[pt + t] = sycl::min(tm, c - t * tm);
                    }
                }
                if (tid == n_experts - 1) n_tiles_dev[0] = pt + nt;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < P; i += kPlanWg) {
                    const int e = topk_idx[i];
                    if (e >= 0 && e < n_experts) {
                        const int pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                         sycl::memory_scope::work_group,
                                                         sycl::access::address_space::local_space>(sh_cur[e])
                                            .fetch_add(1);
                        pair_list[pos] = i;
                    }
                }
            });
        });
        return;
    }
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> sh_cnt(sycl::range<1>((size_t) n_experts), h);
        sycl::local_accessor<int32_t, 1> sh_cur(sycl::range<1>((size_t) n_experts), h);
        h.parallel_for(sycl::nd_range<1>(kPlanWg, kPlanWg), [=](sycl::nd_item<1> it) {
            const int tid = (int) it.get_local_id(0);
            for (int e = tid; e < n_experts; e += kPlanWg) sh_cnt[e] = 0;
            sycl::group_barrier(it.get_group());
            for (int i = tid; i < P; i += kPlanWg) {
                const int e = topk_idx[i];
                if (e >= 0 && e < n_experts) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sh_cnt[e])
                        .fetch_add(1);
                }
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int pp = 0, pt = 0;
                for (int e = 0; e < n_experts; ++e) {
                    const int c = sh_cnt[e];
                    sh_cur[e] = pp;
                    if (c > 0) {
                        const int nt = (c + tm - 1) / tm;
                        for (int t = 0; t < nt; ++t) {
                            tile_exp[pt + t] = e;
                            tile_off[pt + t] = pp + t * tm;
                            tile_cnt[pt + t] = sycl::min(tm, c - t * tm);
                        }
                        pt += nt;
                        pp += c;
                    }
                }
                n_tiles_dev[0] = pt;
            }
            sycl::group_barrier(it.get_group());
            for (int i = tid; i < P; i += kPlanWg) {
                const int e = topk_idx[i];
                if (e >= 0 && e < n_experts) {
                    const int pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                     sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>(sh_cur[e])
                                        .fetch_add(1);
                    pair_list[pos] = i;
                }
            }
        });
    });
}

namespace {

template <int TM>
void launch_moe_gu_situ_q8(sycl::queue& q, const StrataExpertDev* ex_layer, const float* x_in,
                           const StrataQ8_1_G64* x_g64, const int32_t* tile_exp, const int32_t* tile_off,
                           const int32_t* tile_cnt, const int32_t* pair_list, const int32_t* n_tiles_dev,
                           int max_tiles, int hidden, int inter, int top_k, float situ_beta, float situ_linear_beta,
                           float* h_f32, StrataQ8_1_G64* h_g64) {
    constexpr int kFeatPerWg = 64;  // 256 threads / 4 lanes = 64 features = 1 exact StrataQ8_1_G64 block
    const size_t gx = (size_t) ((inter + kFeatPerWg - 1) / kFeatPerWg);
    const int nsb = hidden >> 8;
    const int nb_in = hidden >> 6;
    const int nb_inter = inter >> 6;
    const auto* x_u32 = reinterpret_cast<const uint32_t*>(x_g64);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_xq(sycl::range<1>((size_t) TM * 80u), h);
        sycl::local_accessor<float, 1> sh_h(sycl::range<1>((size_t) TM * 64u), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) max_tiles, gx * 256u}, {1, 256u}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 256) {
            const int t_idx = (int) it.get_group(0);
            if (t_idx >= n_tiles_dev[0]) return;
            const int blk_idx = (int) it.get_group(1);
            const int lid = (int) it.get_local_id(1);
            const int f = lid >> 2;
            const int g = lid & 3;
            const int r_any = blk_idx * kFeatPerWg + f;
            const bool live = r_any < inter;
            const int r = live ? r_any : (inter - 1);
            const int e = tile_exp[t_idx];
            const int off = tile_off[t_idx];
            const int mm = tile_cnt[t_idx];
            int pid[TM], tk[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int p = pair_list[off + (i < mm ? i : 0)];
                pid[i] = p;
                tk[i] = (top_k == 8) ? (p >> 3) : (p / top_k);
            }
            const StrataExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;
            const bool is_sk_dn = (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8);
            const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16_u(body + (size_t) 2 * (size_t) r))) : 1.0f;

            float ag[TM], au[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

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
                for (int b = g; b < nb16; b += 4) {
                    const float scg = e4m3_to_f32(sg_p[b]) * outer * 0.5f;
                    const float scu = e4m3_to_f32(su_p[b]) * outer * 0.5f;
                    const uint8_t* bg = pg + (size_t) b * 8u;
                    const uint8_t* bu = pu + (size_t) b * 8u;
                    float wg[16], wu[16];
                    sf4_unpack16_f32(bg, wg);
                    sf4_unpack16_f32(bu, wu);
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
                for (int b = g; b < nb32; b += 4) {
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
                const size_t sb_b = (size_t) sk_sb_bytes(F);
                const size_t rowb = (size_t) nsb * sb_b;
                const uint8_t* gu = body + (size_t) inter * 2u;
                const uint8_t* rg = gu + (size_t) (2 * r) * rowb;
                const uint8_t* ru = gu + (size_t) (2 * r + 1) * rowb;
                const int b_loc = lid >> 3;
                const int sub = lid & 7;
                const int l_ti = b_loc >> 2;
                const int l_gg = b_loc & 3;
                for (int sbi = 0; sbi < nsb; ++sbi) {
                    if (l_ti < TM) {
                        const size_t src_base = ((size_t) tk[l_ti] * (size_t) nb_in + (size_t) sbi * 4u + (size_t) l_gg) * 20u;
                        const int dst_base = (l_ti * 4 + l_gg) * 20;
                        s_xq[dst_base + sub] = x_u32[src_base + (size_t) sub];
                        s_xq[dst_base + sub + 8] = x_u32[src_base + (size_t) (sub + 8)];
                        if (sub < 4) s_xq[dst_base + sub + 16] = x_u32[src_base + (size_t) (sub + 16)];
                    }
                    sycl::group_barrier(it.get_group());
                    const uint8_t* bg = rg + (size_t) sbi * sb_b;
                    const uint8_t* bu = ru + (size_t) sbi * sb_b;
                    if (F == kStrataFmtS2) sk_gu_g64_dp4a_slm<kStrataFmtS2, TM>(bg, bu, g, s_xq, ag, au);
                    else if (F == kStrataFmtS3) sk_gu_g64_dp4a_slm<kStrataFmtS3, TM>(bg, bu, g, s_xq, ag, au);
                    else if (F == kStrataFmtS4) sk_gu_g64_dp4a_slm<kStrataFmtS4, TM>(bg, bu, g, s_xq, ag, au);
                    else if (F == kStrataFmtS5) sk_gu_g64_dp4a_slm<kStrataFmtS5, TM>(bg, bu, g, s_xq, ag, au);
                    else if (F == kStrataFmtS6) sk_gu_g64_dp4a_slm<kStrataFmtS6, TM>(bg, bu, g, s_xq, ag, au);
                    else sk_gu_g64_dp4a_slm<kStrataFmtS8, TM>(bg, bu, g, s_xq, ag, au);
                    sycl::group_barrier(it.get_group());
                }
            }

            auto sg = it.get_sub_group();
            if (is_sk_dn) {
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float gv = lane4_sum(sg, ag[i]);
                    const float uv = lane4_sum(sg, au[i]);
                    if (g == 0) {
                        sh_h[i * 64 + f] = live ? (situ(gv, uv, situ_beta, situ_linear_beta) * inv_sq) : 0.0f;
                    }
                }
                sycl::group_barrier(it.get_group());
                // Quantize all mm tokens' 64-feature blocks in parallel (16 lanes/token, uniform across 32-wide SGs).
                const int qi = lid >> 4;
                const int ql = lid & 15;
                const int safe_qi = qi < mm ? qi : 0;
                const float v0 = sh_h[safe_qi * 64 + ql * 4 + 0];
                const float v1 = sh_h[safe_qi * 64 + ql * 4 + 1];
                const float v2 = sh_h[safe_qi * 64 + ql * 4 + 2];
                const float v3 = sh_h[safe_qi * 64 + ql * 4 + 3];
                const float amax = sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                              sycl::fmax(sycl::fabs(v2), sycl::fabs(v3)));
                const float gmax = lane16_max(sg, amax);
                const float d = gmax * (1.0f / 127.0f);
                const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
                const int q0 = sycl::clamp((int) sycl::rint(v0 * inv), -127, 127);
                const int q1 = sycl::clamp((int) sycl::rint(v1 * inv), -127, 127);
                const int q2 = sycl::clamp((int) sycl::rint(v2 * inv), -127, 127);
                const int q3 = sycl::clamp((int) sycl::rint(v3 * inv), -127, 127);
                const int32_t qsum = lane16_sum(sg, (int32_t) (q0 + q1 + q2 + q3));
                if (qi < mm && blk_idx < nb_inter) {
                    StrataQ8_1_G64* dst = h_g64 + (size_t) pid[qi] * (size_t) nb_inter + (size_t) blk_idx;
                    const uint32_t packed = ((uint32_t) (q0 & 0xFF)) | ((uint32_t) (q1 & 0xFF) << 8) |
                                            ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
                    reinterpret_cast<uint32_t*>(dst->qs)[ql] = packed;
                    if (ql == 0) {
                        dst->d = d;
                        dst->s = d * (float) qsum;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const float gv = lane4_sum(sg, ag[i]);
                    const float uv = lane4_sum(sg, au[i]);
                    if (g == 0 && live && i < mm) {
                        h_f32[(size_t) pid[i] * (size_t) inter + (size_t) r] =
                            situ(gv, uv, situ_beta, situ_linear_beta);
                    }
                }
            }
        });
    });
}

template <int TM>
void launch_moe_down_q8(sycl::queue& q, const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* tile_exp,
                        const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                        const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter, const float* h_f32,
                        const StrataQ8_1_G64* h_g64, float* y_pairs) {
    constexpr int kPairsPerWg = 32;  // 128 threads / 4 lanes = 32 row-pairs = 64 output elements
    const int n_pairs = hidden >> 1;
    const size_t gx = (size_t) ((n_pairs + kPairsPerWg - 1) / kPairsPerWg);
    const int pair_sb = (2 * inter) >> 8;
    const int nb_inter = inter >> 6;
    const auto* h_u32 = reinterpret_cast<const uint32_t*>(h_g64);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_hq(sycl::range<1>((size_t) TM * 80u), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) max_tiles, gx * 128u}, {1, 128u}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 128) {
            const int t_idx = (int) it.get_group(0);
            if (t_idx >= n_tiles_dev[0]) return;
            const int lid = (int) it.get_local_id(1);
            const int rp_any = (int) it.get_group(1) * kPairsPerWg + (lid >> 2);
            const int g = lid & 3;
            const bool live = rp_any < n_pairs;
            const int rp = live ? rp_any : (n_pairs - 1);
            const int e = tile_exp[t_idx];
            const int off = tile_off[t_idx];
            const int mm = tile_cnt[t_idx];
            int pid[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) pid[i] = pair_list[off + (i < mm ? i : 0)];
            const StrataExpertDev ed = ex_layer[e];
            const uint8_t* body = ed.body_ptr;

            float a0[TM], a1[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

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
                for (int b = g; b < nb16; b += 4) {
                    const float sc0 = e4m3_to_f32(s0[b]) * outer * 0.5f;
                    const float sc1 = e4m3_to_f32(s1[b]) * outer * 0.5f;
                    const uint8_t* b0 = p0 + (size_t) b * 8u;
                    const uint8_t* b1 = p1 + (size_t) b * 8u;
                    float w0[16], w1[16];
                    sf4_unpack16_f32(b0, w0);
                    sf4_unpack16_f32(b1, w1);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_f32 + (size_t) pid[i] * (size_t) inter + (size_t) b * 16u;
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
                for (int b = g; b < nb32; b += 4) {
                    const float sc0 = ue8m0_to_f32(s0[b]);
                    const float sc1 = ue8m0_to_f32(s1[b]);
                    const uint8_t* b0 = w0 + (size_t) b * 32u;
                    const uint8_t* b1 = w1 + (size_t) b * 32u;
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_f32 + (size_t) pid[i] * (size_t) inter + (size_t) b * 32u;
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
                const size_t sb_b = (size_t) sk_sb_bytes(F);
                const uint8_t* pr = body + ed.dn_off + (size_t) rp * (size_t) pair_sb * sb_b;
                const int b_loc = lid >> 2;
                const int sub = lid & 3;
                const int l_ti = b_loc >> 2;
                const int l_gg = b_loc & 3;
                for (int sbi = 0; sbi < pair_sb; ++sbi) {
                    if (l_ti < TM) {
                        const int fg = (sbi << 2) + l_gg;
                        const int h_blk = fg >= nb_inter ? (fg - nb_inter) : fg;
                        const size_t src_base = ((size_t) pid[l_ti] * (size_t) nb_inter + (size_t) h_blk) * 20u;
                        const int dst_base = (l_ti * 4 + l_gg) * 20;
#pragma unroll
                        for (int w = 0; w < 20; w += 4) s_hq[dst_base + w + sub] = h_u32[src_base + (size_t) (w + sub)];
                    }
                    sycl::group_barrier(it.get_group());
                    const uint8_t* blk = pr + (size_t) sbi * sb_b;
                    float tmp[TM];
#pragma unroll
                    for (int i = 0; i < TM; ++i) tmp[i] = 0.0f;
                    if (F == kStrataFmtS2) sk_g64_dp4a_slm<kStrataFmtS2, TM>(blk, g, s_hq, tmp);
                    else if (F == kStrataFmtS3) sk_g64_dp4a_slm<kStrataFmtS3, TM>(blk, g, s_hq, tmp);
                    else if (F == kStrataFmtS4) sk_g64_dp4a_slm<kStrataFmtS4, TM>(blk, g, s_hq, tmp);
                    else if (F == kStrataFmtS5) sk_g64_dp4a_slm<kStrataFmtS5, TM>(blk, g, s_hq, tmp);
                    else if (F == kStrataFmtS6) sk_g64_dp4a_slm<kStrataFmtS6, TM>(blk, g, s_hq, tmp);
                    else sk_g64_dp4a_slm<kStrataFmtS8, TM>(blk, g, s_hq, tmp);
                    const bool is_r1 = ((sbi << 2) + g) >= nb_inter;
#pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        a0[i] += is_r1 ? 0.0f : tmp[i];
                        a1[i] += is_r1 ? tmp[i] : 0.0f;
                    }
                    sycl::group_barrier(it.get_group());
                }
            }

            auto sg = it.get_sub_group();
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const float v0 = lane4_sum(sg, a0[i]);
                const float v1 = lane4_sum(sg, a1[i]);
                if (g == 0 && live && i < mm) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp)] = v0 * rw;
                    y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp + 1)] = v1 * rw;
                }
            }
        });
    });
}

template <int F>
inline void sk_gu_l1_m1_loop(const uint8_t* rg, const uint8_t* ru, int nsb, int g, const StrataQ8_1_G64* x_g64, int tk0,
                             int nb_in, float (&ag)[1], float (&au)[1]) {
    constexpr size_t sb_b = (size_t) sk_sb_bytes(F);
    const int tk_arr[1] = {tk0};
    for (int sbi = 0; sbi < nsb; ++sbi) {
        const uint8_t* bg = rg + (size_t) sbi * sb_b;
        const uint8_t* bu = ru + (size_t) sbi * sb_b;
        const int bcol = (sbi << 2) + g;
        sk_gu_g64_dp4a_l1<F, 1>(bg, bu, g, x_g64, tk_arr, nb_in, bcol, ag, au);
    }
}

template <int F, int TM, typename Grp, typename SlmAcc>
inline void sk_gu_slm_loop(const Grp& grp, const uint8_t* rg, const uint8_t* ru, int nsb, int g, int lid,
                           const uint32_t* x_u32, const int (&tk)[TM], int mm, int nb_in, SlmAcc& s_xq, float (&ag)[TM],
                           float (&au)[TM]) {
    constexpr size_t sb_b = (size_t) sk_sb_bytes(F);
    const int b_loc = lid >> 3;
    const int sub = lid & 7;
    const int l_ti = b_loc >> 2;
    const int l_gg = b_loc & 3;
    for (int sbi = 0; sbi < nsb; ++sbi) {
        if (l_ti < TM) {
            const int dst_base = (l_ti * 4 + l_gg) * 20;
            if (l_ti < mm) {
                const size_t src_base = ((size_t) tk[l_ti] * (size_t) nb_in + (size_t) sbi * 4u + (size_t) l_gg) * 20u;
                s_xq[dst_base + sub] = x_u32[src_base + (size_t) sub];
                s_xq[dst_base + sub + 8] = x_u32[src_base + (size_t) (sub + 8)];
                if (sub < 4) s_xq[dst_base + sub + 16] = x_u32[src_base + (size_t) (sub + 16)];
            } else {
                s_xq[dst_base + sub] = 0u;
                s_xq[dst_base + sub + 8] = 0u;
                if (sub < 4) s_xq[dst_base + sub + 16] = 0u;
            }
        }
        sycl::group_barrier(grp);
        const uint8_t* bg = rg + (size_t) sbi * sb_b;
        const uint8_t* bu = ru + (size_t) sbi * sb_b;
        sk_gu_g64_dp4a_slm<F, TM>(bg, bu, g, s_xq, ag, au);
        if (sbi + 1 < nsb) sycl::group_barrier(grp);
    }
}

template <int TM>
void launch_moe_gu_situ_q8_sk(sycl::queue& q, const StrataExpertDev* ex_layer, const StrataQ8_1_G64* x_g64,
                              const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                              const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int hidden,
                              int inter, int top_k, float situ_beta, float situ_linear_beta, StrataQ8_1_G64* h_g64) {
    constexpr int kFeatPerWg = 64;
    const size_t gx = (size_t) ((inter + kFeatPerWg - 1) / kFeatPerWg);
    const int nsb = hidden >> 8;
    const int nb_in = hidden >> 6;
    const int nb_inter = inter >> 6;
    const auto* x_u32 = reinterpret_cast<const uint32_t*>(x_g64);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_xq(sycl::range<1>(TM > 1 ? ((size_t) TM * 80u) : 1u), h);
        sycl::local_accessor<float, 1> sh_h(sycl::range<1>((size_t) TM * 64u), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) max_tiles, gx * 256u}, {1, 256u}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 256) {
            const int t_idx = (int) it.get_group(0);
            if (t_idx >= n_tiles_dev[0]) return;
            const int e = tile_exp[t_idx];
            const StrataExpertDev ed = ex_layer[e];
            const int F = ed.gu_code;
            if (F == kStrataFmtSf4 || F == kStrataFmtMx8) return;
            const int blk_idx = (int) it.get_group(1);
            const int lid = (int) it.get_local_id(1);
            const int f = lid >> 2;
            const int g = lid & 3;
            const int r_any = blk_idx * kFeatPerWg + f;
            const bool live = r_any < inter;
            const int r = live ? r_any : (inter - 1);
            const int off = tile_off[t_idx];
            const int mm = tile_cnt[t_idx];
            int pid[TM], tk[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int p = pair_list[off + (i < mm ? i : 0)];
                pid[i] = p;
                tk[i] = (top_k == 8) ? (p >> 3) : (p / top_k);
            }
            const uint8_t* body = ed.body_ptr;
            const float inv_sq = 1.0f / h2f_bits(ld16_u(body + (size_t) 2 * (size_t) r));
            const size_t sb_b = (size_t) sk_sb_bytes(F);
            const size_t rowb = (size_t) nsb * sb_b;
            const uint8_t* gu = body + (size_t) inter * 2u;
            const uint8_t* rg = gu + (size_t) (2 * r) * rowb;
            const uint8_t* ru = gu + (size_t) (2 * r + 1) * rowb;

            float ag[TM], au[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

            if constexpr (TM == 1) {
                switch (F) {
                    case kStrataFmtS2: sk_gu_l1_m1_loop<kStrataFmtS2>(rg, ru, nsb, g, x_g64, tk[0], nb_in, ag, au); break;
                    case kStrataFmtS3: sk_gu_l1_m1_loop<kStrataFmtS3>(rg, ru, nsb, g, x_g64, tk[0], nb_in, ag, au); break;
                    case kStrataFmtS4: sk_gu_l1_m1_loop<kStrataFmtS4>(rg, ru, nsb, g, x_g64, tk[0], nb_in, ag, au); break;
                    case kStrataFmtS5: sk_gu_l1_m1_loop<kStrataFmtS5>(rg, ru, nsb, g, x_g64, tk[0], nb_in, ag, au); break;
                    case kStrataFmtS6: sk_gu_l1_m1_loop<kStrataFmtS6>(rg, ru, nsb, g, x_g64, tk[0], nb_in, ag, au); break;
                    default: sk_gu_l1_m1_loop<kStrataFmtS8>(rg, ru, nsb, g, x_g64, tk[0], nb_in, ag, au); break;
                }
            } else {
                const auto grp = it.get_group();
                switch (F) {
                    case kStrataFmtS2: sk_gu_slm_loop<kStrataFmtS2, TM>(grp, rg, ru, nsb, g, lid, x_u32, tk, mm, nb_in, s_xq, ag, au); break;
                    case kStrataFmtS3: sk_gu_slm_loop<kStrataFmtS3, TM>(grp, rg, ru, nsb, g, lid, x_u32, tk, mm, nb_in, s_xq, ag, au); break;
                    case kStrataFmtS4: sk_gu_slm_loop<kStrataFmtS4, TM>(grp, rg, ru, nsb, g, lid, x_u32, tk, mm, nb_in, s_xq, ag, au); break;
                    case kStrataFmtS5: sk_gu_slm_loop<kStrataFmtS5, TM>(grp, rg, ru, nsb, g, lid, x_u32, tk, mm, nb_in, s_xq, ag, au); break;
                    case kStrataFmtS6: sk_gu_slm_loop<kStrataFmtS6, TM>(grp, rg, ru, nsb, g, lid, x_u32, tk, mm, nb_in, s_xq, ag, au); break;
                    default: sk_gu_slm_loop<kStrataFmtS8, TM>(grp, rg, ru, nsb, g, lid, x_u32, tk, mm, nb_in, s_xq, ag, au); break;
                }
            }

            auto sg = it.get_sub_group();
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (i >= mm) break;
                const float gv = lane4_sum(sg, ag[i]);
                const float uv = lane4_sum(sg, au[i]);
                if (g == 0) {
                    sh_h[i * 64 + f] = live ? (situ(gv, uv, situ_beta, situ_linear_beta) * inv_sq) : 0.0f;
                }
            }
            sycl::group_barrier(it.get_group());
            const int qi = lid >> 4;
            const int ql = lid & 15;
            const int safe_qi = qi < mm ? qi : 0;
            const float v0 = sh_h[safe_qi * 64 + ql * 4 + 0];
            const float v1 = sh_h[safe_qi * 64 + ql * 4 + 1];
            const float v2 = sh_h[safe_qi * 64 + ql * 4 + 2];
            const float v3 = sh_h[safe_qi * 64 + ql * 4 + 3];
            const float amax = sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                          sycl::fmax(sycl::fabs(v2), sycl::fabs(v3)));
            const float gmax = lane16_max(sg, amax);
            const float d = gmax * (1.0f / 127.0f);
            const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
            const int q0 = sycl::clamp((int) sycl::rint(v0 * inv), -127, 127);
            const int q1 = sycl::clamp((int) sycl::rint(v1 * inv), -127, 127);
            const int q2 = sycl::clamp((int) sycl::rint(v2 * inv), -127, 127);
            const int q3 = sycl::clamp((int) sycl::rint(v3 * inv), -127, 127);
            const int32_t qsum = lane16_sum(sg, (int32_t) (q0 + q1 + q2 + q3));
            if (qi < mm && blk_idx < nb_inter) {
                StrataQ8_1_G64* dst = h_g64 + (size_t) pid[qi] * (size_t) nb_inter + (size_t) blk_idx;
                const uint32_t packed = ((uint32_t) (q0 & 0xFF)) | ((uint32_t) (q1 & 0xFF) << 8) |
                                        ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
                reinterpret_cast<uint32_t*>(dst->qs)[ql] = packed;
                if (ql == 0) {
                    dst->d = d;
                    dst->s = d * (float) qsum;
                }
            }
        });
    });
}

template <int F>
inline void sk_dn_l1_m1_loop(const uint8_t* pr, int pair_sb, int nb_inter, int g, const StrataQ8_1_G64* h_g64, int pid0,
                             float (&a0)[1], float (&a1)[1]) {
    constexpr size_t sb_b = (size_t) sk_sb_bytes(F);
    const int pid_arr[1] = {pid0};
    for (int sbi = 0; sbi < pair_sb; ++sbi) {
        const uint8_t* blk = pr + (size_t) sbi * sb_b;
        const int fg = (sbi << 2) + g;
        const bool is_r1 = fg >= nb_inter;
        const int h_blk = is_r1 ? (fg - nb_inter) : fg;
        float* dst_a = is_r1 ? a1 : a0;
        sk_g64_dp4a_l1<F, 1>(blk, g, h_g64, pid_arr, nb_inter, h_blk, dst_a);
    }
}

template <int F, int TM, typename Grp, typename SlmAcc>
inline void sk_dn_slm_loop(const Grp& grp, const uint8_t* pr, int pair_sb, int nb_inter, int g, int lid,
                           const uint32_t* h_u32, const int (&pid)[TM], int mm, SlmAcc& s_hq, float (&a0)[TM],
                           float (&a1)[TM]) {
    constexpr size_t sb_b = (size_t) sk_sb_bytes(F);
    for (int sbi = 0; sbi < pair_sb; ++sbi) {
        for (int b_loc = lid >> 3; b_loc < TM * 4; b_loc += 16) {
            const int l_ti = b_loc >> 2;
            const int l_gg = b_loc & 3;
            const int sub = lid & 7;
            const int dst_base = (l_ti * 4 + l_gg) * 20;
            if (l_ti < mm) {
                const int fg = (sbi << 2) + l_gg;
                const int h_blk = (fg >= nb_inter) ? (fg - nb_inter) : fg;
                const size_t src_base = ((size_t) pid[l_ti] * (size_t) nb_inter + (size_t) h_blk) * 20u;
                s_hq[dst_base + sub] = h_u32[src_base + (size_t) sub];
                s_hq[dst_base + sub + 8] = h_u32[src_base + (size_t) (sub + 8)];
                if (sub < 4) s_hq[dst_base + sub + 16] = h_u32[src_base + (size_t) (sub + 16)];
            } else {
                s_hq[dst_base + sub] = 0u;
                s_hq[dst_base + sub + 8] = 0u;
                if (sub < 4) s_hq[dst_base + sub + 16] = 0u;
            }
        }
        sycl::group_barrier(grp);
        const uint8_t* blk = pr + (size_t) sbi * sb_b;
        const int fg = (sbi << 2) + g;
        float* dst_a = (fg >= nb_inter) ? a1 : a0;
        sk_g64_dp4a_slm<F, TM>(blk, g, s_hq, dst_a);
        if (sbi + 1 < pair_sb) sycl::group_barrier(grp);
    }
}

template <int TM>
void launch_moe_down_q8_sk(sycl::queue& q, const StrataExpertDev* ex_layer, const float* topk_w,
                           const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                           const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter,
                           const StrataQ8_1_G64* h_g64, float* y_pairs) {
    constexpr int kPairsPerWg = 32;
    const int n_pairs = hidden >> 1;
    const size_t gx = (size_t) ((n_pairs + kPairsPerWg - 1) / kPairsPerWg);
    const int pair_sb = (2 * inter) >> 8;
    const int nb_inter = inter >> 6;
    const auto* h_u32 = reinterpret_cast<const uint32_t*>(h_g64);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> s_hq(sycl::range<1>(TM > 1 ? ((size_t) TM * 80u) : 1u), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) max_tiles, gx * 128u}, {1, 128u}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 128) {
            const int t_idx = (int) it.get_group(0);
            if (t_idx >= n_tiles_dev[0]) return;
            const int e = tile_exp[t_idx];
            const StrataExpertDev ed = ex_layer[e];
            const int F = ed.dn_code;
            if (F == kStrataFmtSf4 || F == kStrataFmtMx8) return;
            const int lid = (int) it.get_local_id(1);
            const int rp_any = (int) it.get_group(1) * kPairsPerWg + (lid >> 2);
            const int g = lid & 3;
            const bool live = rp_any < n_pairs;
            const int rp = live ? rp_any : (n_pairs - 1);
            const int off = tile_off[t_idx];
            const int mm = tile_cnt[t_idx];
            int pid[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) pid[i] = pair_list[off + (i < mm ? i : 0)];
            const size_t sb_b = (size_t) sk_sb_bytes(F);
            const uint8_t* pr = ed.body_ptr + ed.dn_off + (size_t) rp * (size_t) pair_sb * sb_b;

            float a0[TM], a1[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

            if constexpr (TM == 1) {
                switch (F) {
                    case kStrataFmtS2: sk_dn_l1_m1_loop<kStrataFmtS2>(pr, pair_sb, nb_inter, g, h_g64, pid[0], a0, a1); break;
                    case kStrataFmtS3: sk_dn_l1_m1_loop<kStrataFmtS3>(pr, pair_sb, nb_inter, g, h_g64, pid[0], a0, a1); break;
                    case kStrataFmtS4: sk_dn_l1_m1_loop<kStrataFmtS4>(pr, pair_sb, nb_inter, g, h_g64, pid[0], a0, a1); break;
                    case kStrataFmtS5: sk_dn_l1_m1_loop<kStrataFmtS5>(pr, pair_sb, nb_inter, g, h_g64, pid[0], a0, a1); break;
                    case kStrataFmtS6: sk_dn_l1_m1_loop<kStrataFmtS6>(pr, pair_sb, nb_inter, g, h_g64, pid[0], a0, a1); break;
                    default: sk_dn_l1_m1_loop<kStrataFmtS8>(pr, pair_sb, nb_inter, g, h_g64, pid[0], a0, a1); break;
                }
            } else {
                const auto grp = it.get_group();
                switch (F) {
                    case kStrataFmtS2: sk_dn_slm_loop<kStrataFmtS2, TM>(grp, pr, pair_sb, nb_inter, g, lid, h_u32, pid, mm, s_hq, a0, a1); break;
                    case kStrataFmtS3: sk_dn_slm_loop<kStrataFmtS3, TM>(grp, pr, pair_sb, nb_inter, g, lid, h_u32, pid, mm, s_hq, a0, a1); break;
                    case kStrataFmtS4: sk_dn_slm_loop<kStrataFmtS4, TM>(grp, pr, pair_sb, nb_inter, g, lid, h_u32, pid, mm, s_hq, a0, a1); break;
                    case kStrataFmtS5: sk_dn_slm_loop<kStrataFmtS5, TM>(grp, pr, pair_sb, nb_inter, g, lid, h_u32, pid, mm, s_hq, a0, a1); break;
                    case kStrataFmtS6: sk_dn_slm_loop<kStrataFmtS6, TM>(grp, pr, pair_sb, nb_inter, g, lid, h_u32, pid, mm, s_hq, a0, a1); break;
                    default: sk_dn_slm_loop<kStrataFmtS8, TM>(grp, pr, pair_sb, nb_inter, g, lid, h_u32, pid, mm, s_hq, a0, a1); break;
                }
            }

            auto sg = it.get_sub_group();
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (i >= mm) break;
                const float v0 = lane4_sum(sg, a0[i]);
                const float v1 = lane4_sum(sg, a1[i]);
                if (g == 0 && live) {
                    const float rw = topk_w[pid[i]];
                    y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp)] = v0 * rw;
                    y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp + 1)] = v1 * rw;
                }
            }
        });
    });
}

#if STRATA_NV_MMA || STRATA_AMD_WMMA
template <bool GU, int TR, int F, typename Grp>
inline void strata_moe_sk_tc_kloop(const Grp& grp, const uint8_t* body, uint32_t dn_off, int fb, int nrows,
                                   int hidden, int inter, int tid, int wf, int nb0, int lane, bool on0,
                                   [[maybe_unused]] bool on1, const StrataQ8_1_G64* act_g64, const int32_t* s_row,
                                   int8_t* s_wq, int8_t* s_aq, float* s_wsc, float* s_ad, float* s_as,
#if STRATA_NV_MMA
                                   float (&acc)[(128 / (8 / (TR / 16))) / 16][2][4]
#else
                                   float (&acc)[(128 / (8 / (TR / 16))) / 16][8]
#endif
) {
    constexpr int kWR = 128;
    constexpr int N_WN = TR / 16;
    constexpr int N_WF = 8 / N_WN;
    constexpr int W_PER_WF = kWR / N_WF;
    constexpr int NI = W_PER_WF / 16;
    constexpr int SB = sk_sb_bytes(F);
    constexpr float H = sk_half(F);
    constexpr bool HAS_HALF = (F != kStrataFmtS8);

    const int ng = (GU ? hidden : inter) >> 6;
    const uint8_t* gu_base = body + (size_t) inter * 2u;
    const size_t gu_row_b = (size_t) (hidden >> 8) * (size_t) SB;
    const size_t dn_pair_b = (size_t) ((2 * inter) >> 8) * (size_t) SB;
    const int dn_half_g = inter >> 6;
    const int r_in_w = tid >> 3;
    const int lg = tid & 7;
    (void) on1;

    for (int xg = 0; xg < ng; ++xg) {
        if (xg > 0) sycl::group_barrier(grp);
#pragma unroll
        for (int wave = 0; wave < 4; ++wave) {
            const int row_s = wave * 32 + r_in_w;
            int phys_row;
            if constexpr (GU) {
#if STRATA_AMD_WMMA && !defined(__GFX12__)
                phys_row = fb * kWR + row_s;
#else
                phys_row = 2 * (fb * 64 + 8 * (row_s >> 4) + (row_s & 7)) + ((row_s >> 3) & 1);
#endif
            } else {
                phys_row = fb * kWR + row_s;
            }
            const uint8_t* blk;
            int sg_idx;
            if constexpr (GU) {
                blk = gu_base + (size_t) phys_row * gu_row_b + (size_t) (xg >> 2) * (size_t) SB;
                sg_idx = xg & 3;
            } else {
                const int pair_r = phys_row >> 1;
                const int sub_glob = xg + (phys_row & 1) * dn_half_g;
                blk = body + dn_off + (size_t) pair_r * dn_pair_b + (size_t) (sub_glob >> 2) * (size_t) SB;
                sg_idx = sub_glob & 3;
            }
            uint32_t w0, w1;
            sk_unpack8_lane8<F>(blk + 6, sg_idx, lg, w0, w1);
            auto* d4 = reinterpret_cast<uint32_t*>(s_wq + row_s * 80);
            d4[2 * lg + 0] = w0;
            d4[2 * lg + 1] = w1;
            if (lg == 0) s_wsc[row_s] = h2f_bits(ld16_u(blk)) * ((float) blk[2 + sg_idx] * (1.0f / 255.0f));
        }
        if (tid < nrows * 2) {
            const int r = tid >> 1;
            const int h = tid & 1;
            const StrataQ8_1_G64& xb = act_g64[(size_t) s_row[r] * (size_t) ng + (size_t) xg];
            const auto* src = reinterpret_cast<const sycl::vec<uint32_t, 4>*>(xb.qs + h * 32);
            auto* dst = reinterpret_cast<sycl::vec<uint32_t, 4>*>(s_aq + r * 80 + h * 32);
            dst[0] = src[0];
            dst[1] = src[1];
            if (h == 0) {
                s_ad[r] = xb.d;
                s_as[r] = xb.s;
            }
        }
        sycl::group_barrier(grp);

        if (on0) {
#if STRATA_NV_MMA
            const int g = lane >> 2;
            const int tig = lane & 3;
            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + g) * 80 + 4 * tig);
            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + g) * 80 + 16 + 4 * tig);
            const uint32_t b0_2 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + g) * 80 + 32 + 4 * tig);
            const uint32_t b0_3 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + g) * 80 + 48 + 4 * tig);
            uint32_t b1_0 = 0u, b1_1 = 0u, b1_2 = 0u, b1_3 = 0u;
            if (on1) {
                b1_0 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + 8 + g) * 80 + 4 * tig);
                b1_1 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + 8 + g) * 80 + 16 + 4 * tig);
                b1_2 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + 8 + g) * 80 + 32 + 4 * tig);
                b1_3 = *reinterpret_cast<const uint32_t*>(s_aq + (nb0 + 8 + g) * 80 + 48 + 4 * tig);
            }
            const float xd00 = s_ad[nb0 + 2 * tig + 0], xs00 = s_as[nb0 + 2 * tig + 0];
            const float xd01 = s_ad[nb0 + 2 * tig + 1], xs01 = s_as[nb0 + 2 * tig + 1];
            const float xd10 = on1 ? s_ad[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xs10 = on1 ? s_as[nb0 + 8 + 2 * tig + 0] : 0.0f;
            const float xd11 = on1 ? s_ad[nb0 + 8 + 2 * tig + 1] : 0.0f;
            const float xs11 = on1 ? s_as[nb0 + 8 + 2 * tig + 1] : 0.0f;

#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int wr0 = W_PER_WF * wf + 16 * i + g;
                const int wr1 = wr0 + 8;
                const float eff0 = s_wsc[wr0];
                const float eff1 = s_wsc[wr1];
                uint32_t a_lo[4] = {
                    *reinterpret_cast<const uint32_t*>(s_wq + wr0 * 80 + 4 * tig),
                    *reinterpret_cast<const uint32_t*>(s_wq + wr1 * 80 + 4 * tig),
                    *reinterpret_cast<const uint32_t*>(s_wq + wr0 * 80 + 16 + 4 * tig),
                    *reinterpret_cast<const uint32_t*>(s_wq + wr1 * 80 + 16 + 4 * tig),
                };
                uint32_t a_hi[4] = {
                    *reinterpret_cast<const uint32_t*>(s_wq + wr0 * 80 + 32 + 4 * tig),
                    *reinterpret_cast<const uint32_t*>(s_wq + wr1 * 80 + 32 + 4 * tig),
                    *reinterpret_cast<const uint32_t*>(s_wq + wr0 * 80 + 48 + 4 * tig),
                    *reinterpret_cast<const uint32_t*>(s_wq + wr1 * 80 + 48 + 4 * tig),
                };
                int cv0[4] = {0, 0, 0, 0};
                xe::nv::mma_s8(cv0, a_lo, b0_0, b0_1);
                xe::nv::mma_s8(cv0, a_hi, b0_2, b0_3);
                if constexpr (HAS_HALF) {
                    acc[i][0][0] = sycl::fma(eff0, sycl::fma((float) cv0[0], xd00, -H * xs00), acc[i][0][0]);
                    acc[i][0][1] = sycl::fma(eff0, sycl::fma((float) cv0[1], xd01, -H * xs01), acc[i][0][1]);
                    acc[i][0][2] = sycl::fma(eff1, sycl::fma((float) cv0[2], xd00, -H * xs00), acc[i][0][2]);
                    acc[i][0][3] = sycl::fma(eff1, sycl::fma((float) cv0[3], xd01, -H * xs01), acc[i][0][3]);
                } else {
                    acc[i][0][0] = sycl::fma(eff0 * xd00, (float) cv0[0], acc[i][0][0]);
                    acc[i][0][1] = sycl::fma(eff0 * xd01, (float) cv0[1], acc[i][0][1]);
                    acc[i][0][2] = sycl::fma(eff1 * xd00, (float) cv0[2], acc[i][0][2]);
                    acc[i][0][3] = sycl::fma(eff1 * xd01, (float) cv0[3], acc[i][0][3]);
                }
                if (on1) {
                    int cv1[4] = {0, 0, 0, 0};
                    xe::nv::mma_s8(cv1, a_lo, b1_0, b1_1);
                    xe::nv::mma_s8(cv1, a_hi, b1_2, b1_3);
                    if constexpr (HAS_HALF) {
                        acc[i][1][0] = sycl::fma(eff0, sycl::fma((float) cv1[0], xd10, -H * xs10), acc[i][1][0]);
                        acc[i][1][1] = sycl::fma(eff0, sycl::fma((float) cv1[1], xd11, -H * xs11), acc[i][1][1]);
                        acc[i][1][2] = sycl::fma(eff1, sycl::fma((float) cv1[2], xd10, -H * xs10), acc[i][1][2]);
                        acc[i][1][3] = sycl::fma(eff1, sycl::fma((float) cv1[3], xd11, -H * xs11), acc[i][1][3]);
                    } else {
                        acc[i][1][0] = sycl::fma(eff0 * xd10, (float) cv1[0], acc[i][1][0]);
                        acc[i][1][1] = sycl::fma(eff0 * xd11, (float) cv1[1], acc[i][1][1]);
                        acc[i][1][2] = sycl::fma(eff1 * xd10, (float) cv1[2], acc[i][1][2]);
                        acc[i][1][3] = sycl::fma(eff1 * xd11, (float) cv1[3], acc[i][1][3]);
                    }
                }
            }
#elif STRATA_AMD_WMMA
            const int lo = lane & 15;
            const int hi = lane >> 4;
            constexpr int KOFF = xe::wmma::KOFF;
            const int8_t* aq_row = s_aq + (nb0 + lo) * 80 + hi * KOFF;
            const xe::wmma::s8f bf0 = *reinterpret_cast<const xe::wmma::s8f*>(aq_row + 0);
            const xe::wmma::s8f bf1 = *reinterpret_cast<const xe::wmma::s8f*>(aq_row + 16);
            const xe::wmma::s8f bf2 = *reinterpret_cast<const xe::wmma::s8f*>(aq_row + 32);
            const xe::wmma::s8f bf3 = *reinterpret_cast<const xe::wmma::s8f*>(aq_row + 48);
            const float xd = s_ad[nb0 + lo];
            const float xs = s_as[nb0 + lo];
#pragma unroll
            for (int i = 0; i < NI; ++i) {
                const int wr_base = W_PER_WF * wf + 16 * i;
                const int8_t* wq_row = s_wq + (wr_base + lo) * 80 + hi * KOFF;
                xe::wmma::iv8 cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = xe::wmma::mad_s8(*reinterpret_cast<const xe::wmma::s8f*>(wq_row + 0), bf0, cv);
                cv = xe::wmma::mad_s8(*reinterpret_cast<const xe::wmma::s8f*>(wq_row + 16), bf1, cv);
                cv = xe::wmma::mad_s8(*reinterpret_cast<const xe::wmma::s8f*>(wq_row + 32), bf2, cv);
                cv = xe::wmma::mad_s8(*reinterpret_cast<const xe::wmma::s8f*>(wq_row + 48), bf3, cv);
#pragma unroll
                for (int el = 0; el < 8; ++el) {
                    const float eff = s_wsc[wr_base + xe::wmma::row_of(hi, el)];
                    if constexpr (HAS_HALF) {
                        acc[i][el] = sycl::fma(eff, sycl::fma((float) cv[el], xd, -H * xs), acc[i][el]);
                    } else {
                        acc[i][el] = sycl::fma(eff * xd, (float) cv[el], acc[i][el]);
                    }
                }
            }
#endif
        }
    }
}
#endif

template <bool GU, int TR>
struct MoeSkTcKernel {
    static constexpr int kWR = 128;
    static constexpr int N_WN = TR / 16;
    static constexpr int N_WF = 8 / N_WN;
    static constexpr int W_PER_WF = kWR / N_WF;
    static constexpr int NI = W_PER_WF / 16;

    const StrataExpertDev* ex_layer;
    const float* topk_w;
    const StrataQ8_1_G64* act_g64;
    const int32_t* tile_exp;
    const int32_t* tile_off;
    const int32_t* tile_cnt;
    const int32_t* pair_list;
    const int32_t* n_tiles_dev;
    int hidden;
    int inter;
    int top_k;
    int nb_inter;
    float situ_beta;
    float situ_linear_beta;
    StrataQ8_1_G64* h_g64;
    float* y_pairs;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;
    sycl::local_accessor<float, 1> s_wsc_acc;
    sycl::local_accessor<float, 1> s_ad_acc;
    sycl::local_accessor<float, 1> s_as_acc;
    sycl::local_accessor<int32_t, 1> s_row_acc;
    sycl::local_accessor<int32_t, 1> s_pid_acc;
    sycl::local_accessor<float, 1> s_rw_acc;

    [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<2> it) const {
#if STRATA_NV_MMA || STRATA_AMD_WMMA
        const int t_idx = (int) it.get_group(0);
        if (t_idx >= n_tiles_dev[0]) return;
        const int fb = (int) it.get_group(1);
        const int tid = (int) it.get_local_id(1);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wn = warp % N_WN;
        const int wf = warp / N_WN;
        const int nb0 = wn * 16;
        const int e = tile_exp[t_idx];
        const int off = tile_off[t_idx];
        const int nrows = tile_cnt[t_idx];
        const StrataExpertDev ed = ex_layer[e];
        const uint8_t* body = ed.body_ptr;
        const int fmt = GU ? (int) ed.gu_code : (int) ed.dn_code;
        if (fmt == kStrataFmtSf4 || fmt == kStrataFmtMx8) return;

        auto* sm_base = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());
        int8_t* s_wq = reinterpret_cast<int8_t*>(sm_base);
        int8_t* s_aq = reinterpret_cast<int8_t*>(sm_base + (size_t) kWR * 80u);
        float* s_wsc = s_wsc_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_ad = s_ad_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_as = s_as_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        int32_t* s_row = s_row_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        int32_t* s_pid = s_pid_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_rw = s_rw_acc.template get_multi_ptr<sycl::access::decorated::no>().get();

        if (tid < TR) {
            if (tid < nrows) {
                const int p = pair_list[off + tid];
                s_pid[tid] = p;
                s_row[tid] = GU ? ((top_k == 8) ? (p >> 3) : (p / top_k)) : p;
                if constexpr (!GU) s_rw[tid] = topk_w[p];
            } else {
                s_pid[tid] = 0;
                s_row[tid] = 0;
                s_ad[tid] = 0.0f;
                s_as[tid] = 0.0f;
                if constexpr (!GU) s_rw[tid] = 0.0f;
            }
        }
        for (int r = nrows; r < TR; ++r) {
            if (tid < 16) reinterpret_cast<uint32_t*>(s_aq + r * 80)[tid] = 0u;
        }
        auto grp = it.get_group();
        sycl::group_barrier(grp);

        const bool on0 = nb0 < nrows;
        [[maybe_unused]] const bool on1 = (nb0 + 8) < nrows;
#if STRATA_NV_MMA
        float acc[NI][2][4];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            acc[i][0][0] = acc[i][0][1] = acc[i][0][2] = acc[i][0][3] = 0.0f;
            acc[i][1][0] = acc[i][1][1] = acc[i][1][2] = acc[i][1][3] = 0.0f;
        }
#else
        float acc[NI][8];
#pragma unroll
        for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int el = 0; el < 8; ++el) acc[i][el] = 0.0f;
#endif
        if (fmt == kStrataFmtS2)
            strata_moe_sk_tc_kloop<GU, TR, kStrataFmtS2>(grp, body, ed.dn_off, fb, nrows, hidden, inter, tid, wf, nb0,
                                                         lane, on0, on1, act_g64, s_row, s_wq, s_aq, s_wsc, s_ad, s_as,
                                                         acc);
        else if (fmt == kStrataFmtS3)
            strata_moe_sk_tc_kloop<GU, TR, kStrataFmtS3>(grp, body, ed.dn_off, fb, nrows, hidden, inter, tid, wf, nb0,
                                                         lane, on0, on1, act_g64, s_row, s_wq, s_aq, s_wsc, s_ad, s_as,
                                                         acc);
        else if (fmt == kStrataFmtS4)
            strata_moe_sk_tc_kloop<GU, TR, kStrataFmtS4>(grp, body, ed.dn_off, fb, nrows, hidden, inter, tid, wf, nb0,
                                                         lane, on0, on1, act_g64, s_row, s_wq, s_aq, s_wsc, s_ad, s_as,
                                                         acc);
        else if (fmt == kStrataFmtS5)
            strata_moe_sk_tc_kloop<GU, TR, kStrataFmtS5>(grp, body, ed.dn_off, fb, nrows, hidden, inter, tid, wf, nb0,
                                                         lane, on0, on1, act_g64, s_row, s_wq, s_aq, s_wsc, s_ad, s_as,
                                                         acc);
        else if (fmt == kStrataFmtS6)
            strata_moe_sk_tc_kloop<GU, TR, kStrataFmtS6>(grp, body, ed.dn_off, fb, nrows, hidden, inter, tid, wf, nb0,
                                                         lane, on0, on1, act_g64, s_row, s_wq, s_aq, s_wsc, s_ad, s_as,
                                                         acc);
        else
            strata_moe_sk_tc_kloop<GU, TR, kStrataFmtS8>(grp, body, ed.dn_off, fb, nrows, hidden, inter, tid, wf, nb0,
                                                         lane, on0, on1, act_g64, s_row, s_wq, s_aq, s_wsc, s_ad, s_as,
                                                         acc);

        auto sg = it.get_sub_group();
        if constexpr (GU) {
            sycl::group_barrier(grp);
            float* s_h = reinterpret_cast<float*>(sm_base);
            if (on0) {
#if STRATA_NV_MMA
                const int g = lane >> 2;
                const int tig = lane & 3;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int f_local = 8 * ((W_PER_WF / 16) * wf + i) + g;
                    const float inv_sq = 1.0f / h2f_bits(ld16_u(body + (size_t) 2 * (size_t) (fb * 64 + f_local)));
                    const int t0 = nb0 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (t0 < nrows)
                        s_h[t0 * 64 + f_local] = situ(acc[i][0][0], acc[i][0][2], situ_beta, situ_linear_beta) * inv_sq;
                    if (t1 < nrows)
                        s_h[t1 * 64 + f_local] = situ(acc[i][0][1], acc[i][0][3], situ_beta, situ_linear_beta) * inv_sq;
                    if (on1) {
                        const int t2 = nb0 + 8 + 2 * tig;
                        const int t3 = t2 + 1;
                        if (t2 < nrows)
                            s_h[t2 * 64 + f_local] =
                                situ(acc[i][1][0], acc[i][1][2], situ_beta, situ_linear_beta) * inv_sq;
                        if (t3 < nrows)
                            s_h[t3 * 64 + f_local] =
                                situ(acc[i][1][1], acc[i][1][3], situ_beta, situ_linear_beta) * inv_sq;
                    }
                }
#elif STRATA_AMD_WMMA
                const int lo = lane & 15;
                const int hi = lane >> 4;
                const int tok_r = nb0 + lo;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
#pragma unroll
                    for (int el = 0; el < 8; ++el) {
                        const float peer = sycl::permute_group_by_xor(sg, acc[i][el], 16);
                        if (hi == 0 && tok_r < nrows) {
                            const int f_local = 8 * ((W_PER_WF / 16) * wf + i) + el;
                            const float inv_sq =
                                1.0f / h2f_bits(ld16_u(body + (size_t) 2 * (size_t) (fb * 64 + f_local)));
                            s_h[tok_r * 64 + f_local] =
                                situ(acc[i][el], peer, situ_beta, situ_linear_beta) * inv_sq;
                        }
                    }
                }
#endif
            }
            sycl::group_barrier(grp);
            const int qi = tid >> 4;
            const int ql = tid & 15;
            for (int r0 = 0; r0 < nrows; r0 += 16) {
                const int r = r0 + qi;
                const int safe_r = (r < nrows) ? r : 0;
                const float v0 = s_h[safe_r * 64 + ql * 4 + 0];
                const float v1 = s_h[safe_r * 64 + ql * 4 + 1];
                const float v2 = s_h[safe_r * 64 + ql * 4 + 2];
                const float v3 = s_h[safe_r * 64 + ql * 4 + 3];
                const float amax = sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                              sycl::fmax(sycl::fabs(v2), sycl::fabs(v3)));
                const float gmax = lane16_max(sg, amax);
                const float d = gmax * (1.0f / 127.0f);
                const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
                const int q0 = sycl::clamp((int) sycl::rint(v0 * inv), -127, 127);
                const int q1 = sycl::clamp((int) sycl::rint(v1 * inv), -127, 127);
                const int q2 = sycl::clamp((int) sycl::rint(v2 * inv), -127, 127);
                const int q3 = sycl::clamp((int) sycl::rint(v3 * inv), -127, 127);
                const int32_t qsum = lane16_sum(sg, (int32_t) (q0 + q1 + q2 + q3));
                if (r < nrows) {
                    StrataQ8_1_G64* dst = h_g64 + (size_t) s_pid[r] * (size_t) nb_inter + (size_t) fb;
                    const uint32_t packed = ((uint32_t) (q0 & 0xFF)) | ((uint32_t) (q1 & 0xFF) << 8) |
                                            ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
                    reinterpret_cast<uint32_t*>(dst->qs)[ql] = packed;
                    if (ql == 0) {
                        dst->d = d;
                        dst->s = d * (float) qsum;
                    }
                }
            }
        } else {
            if (on0) {
#if STRATA_NV_MMA
                const int g = lane >> 2;
                const int tig = lane & 3;
                const int t0 = nb0 + 2 * tig;
                const int t1 = t0 + 1;
                const int t2 = nb0 + 8 + 2 * tig;
                const int t3 = t2 + 1;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int wr0 = fb * kWR + W_PER_WF * wf + 16 * i + g;
                    const int wr1 = wr0 + 8;
                    if (t0 < nrows) {
                        const float rw = s_rw[t0];
                        const size_t base = (size_t) s_pid[t0] * (size_t) hidden;
                        y_pairs[base + (size_t) wr0] = acc[i][0][0] * rw;
                        y_pairs[base + (size_t) wr1] = acc[i][0][2] * rw;
                    }
                    if (t1 < nrows) {
                        const float rw = s_rw[t1];
                        const size_t base = (size_t) s_pid[t1] * (size_t) hidden;
                        y_pairs[base + (size_t) wr0] = acc[i][0][1] * rw;
                        y_pairs[base + (size_t) wr1] = acc[i][0][3] * rw;
                    }
                    if (on1) {
                        if (t2 < nrows) {
                            const float rw = s_rw[t2];
                            const size_t base = (size_t) s_pid[t2] * (size_t) hidden;
                            y_pairs[base + (size_t) wr0] = acc[i][1][0] * rw;
                            y_pairs[base + (size_t) wr1] = acc[i][1][2] * rw;
                        }
                        if (t3 < nrows) {
                            const float rw = s_rw[t3];
                            const size_t base = (size_t) s_pid[t3] * (size_t) hidden;
                            y_pairs[base + (size_t) wr0] = acc[i][1][1] * rw;
                            y_pairs[base + (size_t) wr1] = acc[i][1][3] * rw;
                        }
                    }
                }
#elif STRATA_AMD_WMMA
                const int lo = lane & 15;
                const int hi = lane >> 4;
                const int tok_r = nb0 + lo;
                if (tok_r < nrows) {
                    const float rw = s_rw[tok_r];
                    const size_t base = (size_t) s_pid[tok_r] * (size_t) hidden;
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr_base = fb * kWR + W_PER_WF * wf + 16 * i;
#pragma unroll
                        for (int el = 0; el < 8; ++el) {
                            y_pairs[base + (size_t) (wr_base + xe::wmma::row_of(hi, el))] = acc[i][el] * rw;
                        }
                    }
                }
#endif
            }
        }
#else
        (void) it;
#endif
    }
};

template <bool GU, int TR>
void launch_moe_sk_tc(sycl::queue& q, const StrataExpertDev* ex_layer, const float* topk_w,
                      const StrataQ8_1_G64* act_g64, const int32_t* tile_exp, const int32_t* tile_off,
                      const int32_t* tile_cnt, const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles,
                      int hidden, int inter, int top_k, float situ_beta, float situ_linear_beta,
                      StrataQ8_1_G64* h_g64, float* y_pairs) {
    constexpr int kWR = 128;
    constexpr size_t kLoopBytes = (size_t) kWR * 80u + (size_t) TR * 80u;
    constexpr size_t kEpiBytes = GU ? ((size_t) TR * 64u * sizeof(float)) : 0u;
    constexpr size_t kSmemV4 = ((kLoopBytes > kEpiBytes ? kLoopBytes : kEpiBytes) + 15u) / 16u;
    const int n_fb = (GU ? (2 * inter) : hidden) >> 7;
    const int nb_inter = inter >> 6;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(kSmemV4), h);
        sycl::local_accessor<float, 1> s_wsc_acc(sycl::range<1>(kWR), h);
        sycl::local_accessor<float, 1> s_ad_acc(sycl::range<1>(TR), h);
        sycl::local_accessor<float, 1> s_as_acc(sycl::range<1>(TR), h);
        sycl::local_accessor<int32_t, 1> s_row_acc(sycl::range<1>(TR), h);
        sycl::local_accessor<int32_t, 1> s_pid_acc(sycl::range<1>(TR), h);
        sycl::local_accessor<float, 1> s_rw_acc(sycl::range<1>(TR), h);
        h.parallel_for(
            sycl::nd_range<2>({(size_t) max_tiles, (size_t) n_fb * 256u}, {1, 256u}),
            MoeSkTcKernel<GU, TR>{ex_layer, topk_w, act_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                  hidden, inter, top_k, nb_inter, situ_beta, situ_linear_beta, h_g64, y_pairs, smem,
                                  s_wsc_acc, s_ad_acc, s_as_acc, s_row_acc, s_pid_acc, s_rw_acc});
    });
}

template <bool GU, int TR>
struct MoeSf4Mx8TcKernel {
    static constexpr int kWR = 128;
    static constexpr int kStr = 40;  // 40 halves = 80 B (16-byte aligned rows)
    static constexpr int N_WN = TR / 16;
    static constexpr int N_WF = 8 / N_WN;
    static constexpr int W_PER_WF = kWR / N_WF;
    static constexpr int NI = W_PER_WF / 16;

    const StrataExpertDev* ex_layer;
    const float* act_f32;
    const float* topk_w;
    const int32_t* tile_exp;
    const int32_t* tile_off;
    const int32_t* tile_cnt;
    const int32_t* pair_list;
    const int32_t* n_tiles_dev;
    int hidden;
    int inter;
    int top_k;
    float situ_beta;
    float situ_linear_beta;
    bool apply_topk_w;
    float* out_buf;
    sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem;
    sycl::local_accessor<float, 1> s_wsc_acc;
    sycl::local_accessor<int32_t, 1> s_row_acc;
    sycl::local_accessor<int32_t, 1> s_pid_acc;
    sycl::local_accessor<float, 1> s_rw_acc;

    [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<2> it) const {
#if STRATA_NV_MMA || STRATA_AMD_WMMA
        const int t_idx = (int) it.get_group(0);
        if (t_idx >= n_tiles_dev[0]) return;
        const int e = tile_exp[t_idx];
        const StrataExpertDev ed = ex_layer[e];
        const int fmt = GU ? (int) ed.gu_code : (int) ed.dn_code;
        if (fmt != kStrataFmtSf4 && fmt != kStrataFmtMx8) return;
        if constexpr (GU) {
            if (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8) return;
        }
        const int fb = (int) it.get_group(1);
        const int tid = (int) it.get_local_id(1);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wn = warp % N_WN;
        const int wf = warp / N_WN;
        const int nb0 = wn * 16;
        const int off = tile_off[t_idx];
        const int nrows = sycl::min(TR, tile_cnt[t_idx]);
        if (nrows <= 0) return;

        const uint8_t* body = ed.body_ptr;
        const int K = GU ? hidden : inter;
        const int rows_n = GU ? (2 * inter) : hidden;
        const int n32 = K >> 5;

        auto* sm_base = reinterpret_cast<uint8_t*>(
            smem.template get_multi_ptr<sycl::access::decorated::no>().get());
        auto* s_w = reinterpret_cast<sycl::half*>(sm_base);
        auto* s_a = reinterpret_cast<sycl::half*>(sm_base + (size_t) kWR * kStr * 2u);
        float* s_wsc = s_wsc_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        int32_t* s_row = s_row_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        int32_t* s_pid = s_pid_acc.template get_multi_ptr<sycl::access::decorated::no>().get();
        float* s_rw = s_rw_acc.template get_multi_ptr<sycl::access::decorated::no>().get();

        if (tid < TR) {
            if (tid < nrows) {
                const int p = pair_list[off + tid];
                s_pid[tid] = p;
                s_row[tid] = GU ? ((top_k == 8) ? (p >> 3) : (p / top_k)) : p;
                if constexpr (!GU) s_rw[tid] = (apply_topk_w && topk_w != nullptr) ? topk_w[p] : 1.0f;
            } else {
                s_pid[tid] = 0;
                s_row[tid] = 0;
                if constexpr (!GU) s_rw[tid] = 0.0f;
            }
        }
        for (int r = nrows; r < TR; ++r) {
            if (tid < 16) reinterpret_cast<uint32_t*>(s_a + (size_t) r * kStr)[tid] = 0u;
        }
        const auto grp = it.get_group();
        [[maybe_unused]] const auto sg = it.get_sub_group();
        sycl::group_barrier(grp);

        const bool on0 = nb0 < nrows;
        [[maybe_unused]] const bool on1 = (nb0 + 8) < nrows;
#if STRATA_NV_MMA
        const int g = lane >> 2;
        const int tig = lane & 3;
        float acc[NI][2][4];
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            acc[i][0][0] = acc[i][0][1] = acc[i][0][2] = acc[i][0][3] = 0.0f;
            acc[i][1][0] = acc[i][1][1] = acc[i][1][2] = acc[i][1][3] = 0.0f;
        }
#elif STRATA_AMD_WMMA
        const int lo = lane & 15;
        const int hi = lane >> 4;
        float acc[NI][8];
#pragma unroll
        for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int el = 0; el < 8; ++el) acc[i][el] = 0.0f;
#endif
        auto phys_row_fn = [&](int r) -> int {
            if constexpr (GU) {
#if STRATA_AMD_WMMA && !defined(__GFX12__)
                return fb * kWR + r;
#else
                return 2 * (fb * 64 + 8 * (r >> 4) + (r & 7)) + ((r >> 3) & 1);
#endif
            } else {
                return fb * kWR + r;
            }
        };

        float sf4_outer = 1.0f;
        const uint8_t* w_pb = nullptr;
        const uint8_t* w_sb = nullptr;
        if (fmt == kStrataFmtSf4) {
            const auto* hdr = reinterpret_cast<const float*>(body);
            sf4_outer = GU ? (hdr[0] / hdr[1]) : (hdr[2] / hdr[3]);
            w_pb = GU ? (body + 16) : (body + ed.dn_off);
            w_sb = w_pb + (size_t) rows_n * (size_t) (K >> 1);
        } else {
            w_pb = GU ? body : (body + ed.dn_off);
            w_sb = w_pb + (size_t) rows_n * (size_t) K;
        }
        const int pr_sf4 = (tid < kWR) ? phys_row_fn(tid) : 0;
        const int r_mx = tid >> 1;
        const int h_mx = tid & 1;
        const int pr_mx = phys_row_fn(r_mx);

        for (int k32 = 0; k32 < n32; ++k32) {
            if (k32 > 0) sycl::group_barrier(grp);
            if (fmt == kStrataFmtSf4) {
                if (tid < kWR) {
                    const uint8_t* rp = w_pb + (size_t) pr_sf4 * (size_t) (K >> 1) + (size_t) k32 * 16u;
                    const uint8_t* rs = w_sb + (size_t) pr_sf4 * (size_t) (K >> 4) + (size_t) k32 * 2u;
                    s_wsc[tid * 2 + 0] = e4m3_to_f32(rs[0]) * sf4_outer * 0.5f;
                    s_wsc[tid * 2 + 1] = e4m3_to_f32(rs[1]) * sf4_outer * 0.5f;
                    sycl::half* dst = s_w + (size_t) tid * kStr;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t w = ld32_bytes(rp + (size_t) c * 4u);
                        const uint32_t lo = nvfp4_swar4(w);
                        const uint32_t hi = nvfp4_swar4(w >> 4);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            dst[c * 8 + 2 * j + 0] = (sycl::half) u32_s8_to_f32(lo, j * 8);
                            dst[c * 8 + 2 * j + 1] = (sycl::half) u32_s8_to_f32(hi, j * 8);
                        }
                    }
                }
            } else {
                const uint8_t* rp = w_pb + (size_t) pr_mx * (size_t) K + (size_t) k32 * 32u + (size_t) h_mx * 16u;
                sycl::half* dst = s_w + (size_t) r_mx * kStr + (size_t) h_mx * 16u;
#pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = (sycl::half) e4m3_to_f32(rp[j]);
                if (h_mx == 0) {
                    const float sc = ue8m0_to_f32(w_sb[(size_t) pr_mx * (size_t) n32 + (size_t) k32]);
                    s_wsc[r_mx * 2 + 0] = sc;
                    s_wsc[r_mx * 2 + 1] = sc;
                }
            }
            for (int t = tid; t < nrows * 8; t += 256) {
                const int r = t >> 3;
                const int j = t & 7;
                const auto fv = *reinterpret_cast<const sycl::vec<float, 4>*>(
                    act_f32 + (size_t) s_row[r] * (size_t) K + (size_t) k32 * 32u + (size_t) j * 4u);
                sycl::half* da = s_a + (size_t) r * kStr + (size_t) j * 4u;
                da[0] = (sycl::half) sycl::clamp(fv[0], -65504.0f, 65504.0f);
                da[1] = (sycl::half) sycl::clamp(fv[1], -65504.0f, 65504.0f);
                da[2] = (sycl::half) sycl::clamp(fv[2], -65504.0f, 65504.0f);
                da[3] = (sycl::half) sycl::clamp(fv[3], -65504.0f, 65504.0f);
            }
            sycl::group_barrier(grp);

            if (on0) {
#if STRATA_NV_MMA
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(s_a + (size_t) (nb0 + g) * kStr + ko + 2 * tig);
                    const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(s_a + (size_t) (nb0 + g) * kStr + ko + 8 + 2 * tig);
                    uint32_t b1_0 = 0u, b1_1 = 0u;
                    if (on1) {
                        b1_0 = *reinterpret_cast<const uint32_t*>(s_a + (size_t) (nb0 + 8 + g) * kStr + ko + 2 * tig);
                        b1_1 = *reinterpret_cast<const uint32_t*>(s_a + (size_t) (nb0 + 8 + g) * kStr + ko + 8 + 2 * tig);
                    }
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr0 = W_PER_WF * wf + 16 * i + g;
                        const int wr1 = wr0 + 8;
                        const float sc0 = s_wsc[wr0 * 2 + sub];
                        const float sc1 = s_wsc[wr1 * 2 + sub];
                        uint32_t a[4] = {
                            *reinterpret_cast<const uint32_t*>(s_w + (size_t) wr0 * kStr + ko + 2 * tig),
                            *reinterpret_cast<const uint32_t*>(s_w + (size_t) wr1 * kStr + ko + 2 * tig),
                            *reinterpret_cast<const uint32_t*>(s_w + (size_t) wr0 * kStr + ko + 8 + 2 * tig),
                            *reinterpret_cast<const uint32_t*>(s_w + (size_t) wr1 * kStr + ko + 8 + 2 * tig),
                        };
                        float cv0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        xe::nv::mma_f16<false>(cv0, a, b0_0, b0_1);
                        acc[i][0][0] = sycl::fma(sc0, cv0[0], acc[i][0][0]);
                        acc[i][0][1] = sycl::fma(sc0, cv0[1], acc[i][0][1]);
                        acc[i][0][2] = sycl::fma(sc1, cv0[2], acc[i][0][2]);
                        acc[i][0][3] = sycl::fma(sc1, cv0[3], acc[i][0][3]);
                        if (on1) {
                            float cv1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            xe::nv::mma_f16<false>(cv1, a, b1_0, b1_1);
                            acc[i][1][0] = sycl::fma(sc0, cv1[0], acc[i][1][0]);
                            acc[i][1][1] = sycl::fma(sc0, cv1[1], acc[i][1][1]);
                            acc[i][1][2] = sycl::fma(sc1, cv1[2], acc[i][1][2]);
                            acc[i][1][3] = sycl::fma(sc1, cv1[3], acc[i][1][3]);
                        }
                    }
                }
#elif STRATA_AMD_WMMA
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 16;
                    xe::wmma::Bc<sycl::half> bf;
                    xe::wmma::load(sg, bf, s_a + (size_t) nb0 * kStr + (size_t) ko, kStr);
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr_base = W_PER_WF * wf + 16 * i;
                        xe::wmma::A<sycl::half> af;
                        xe::wmma::load(sg, af, s_w + (size_t) wr_base * kStr + (size_t) ko, kStr);
                        xe::wmma::C cv;
                        xe::wmma::fill(sg, cv, 0.0f);
                        xe::wmma::mad(sg, cv, af, bf, cv);
#pragma unroll
                        for (int el = 0; el < 8; ++el) {
                            const float sc = s_wsc[(wr_base + xe::wmma::row_of(hi, el)) * 2 + sub];
                            acc[i][el] = sycl::fma(sc, cv.v[el], acc[i][el]);
                        }
                    }
                }
#endif
            }
        }

        if (on0) {
            if constexpr (GU) {
#if STRATA_NV_MMA
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int feat = fb * 64 + 8 * ((W_PER_WF / 16) * wf + i) + g;
                    const int t0 = nb0 + 2 * tig;
                    const int t1 = t0 + 1;
                    if (t0 < nrows)
                        out_buf[(size_t) s_pid[t0] * (size_t) inter + (size_t) feat] =
                            situ(acc[i][0][0], acc[i][0][2], situ_beta, situ_linear_beta);
                    if (t1 < nrows)
                        out_buf[(size_t) s_pid[t1] * (size_t) inter + (size_t) feat] =
                            situ(acc[i][0][1], acc[i][0][3], situ_beta, situ_linear_beta);
                    if (on1) {
                        const int t2 = nb0 + 8 + 2 * tig;
                        const int t3 = t2 + 1;
                        if (t2 < nrows)
                            out_buf[(size_t) s_pid[t2] * (size_t) inter + (size_t) feat] =
                                situ(acc[i][1][0], acc[i][1][2], situ_beta, situ_linear_beta);
                        if (t3 < nrows)
                            out_buf[(size_t) s_pid[t3] * (size_t) inter + (size_t) feat] =
                                situ(acc[i][1][1], acc[i][1][3], situ_beta, situ_linear_beta);
                    }
                }
#elif STRATA_AMD_WMMA
                const int tok_r = nb0 + lo;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
#pragma unroll
                    for (int el = 0; el < 8; ++el) {
                        const float peer = sycl::permute_group_by_xor(sg, acc[i][el], 16);
                        if (hi == 0 && tok_r < nrows) {
                            const int feat = fb * 64 + 8 * ((W_PER_WF / 16) * wf + i) + el;
                            out_buf[(size_t) s_pid[tok_r] * (size_t) inter + (size_t) feat] =
                                situ(acc[i][el], peer, situ_beta, situ_linear_beta);
                        }
                    }
                }
#endif
            } else {
#if STRATA_NV_MMA
                const int t0 = nb0 + 2 * tig;
                const int t1 = t0 + 1;
                const int t2 = nb0 + 8 + 2 * tig;
                const int t3 = t2 + 1;
#pragma unroll
                for (int i = 0; i < NI; ++i) {
                    const int wr0 = fb * kWR + W_PER_WF * wf + 16 * i + g;
                    const int wr1 = wr0 + 8;
                    if (t0 < nrows) {
                        const float rw = s_rw[t0];
                        const size_t base = (size_t) s_pid[t0] * (size_t) hidden;
                        out_buf[base + (size_t) wr0] = acc[i][0][0] * rw;
                        out_buf[base + (size_t) wr1] = acc[i][0][2] * rw;
                    }
                    if (t1 < nrows) {
                        const float rw = s_rw[t1];
                        const size_t base = (size_t) s_pid[t1] * (size_t) hidden;
                        out_buf[base + (size_t) wr0] = acc[i][0][1] * rw;
                        out_buf[base + (size_t) wr1] = acc[i][0][3] * rw;
                    }
                    if (on1) {
                        if (t2 < nrows) {
                            const float rw = s_rw[t2];
                            const size_t base = (size_t) s_pid[t2] * (size_t) hidden;
                            out_buf[base + (size_t) wr0] = acc[i][1][0] * rw;
                            out_buf[base + (size_t) wr1] = acc[i][1][2] * rw;
                        }
                        if (t3 < nrows) {
                            const float rw = s_rw[t3];
                            const size_t base = (size_t) s_pid[t3] * (size_t) hidden;
                            out_buf[base + (size_t) wr0] = acc[i][1][1] * rw;
                            out_buf[base + (size_t) wr1] = acc[i][1][3] * rw;
                        }
                    }
                }
#elif STRATA_AMD_WMMA
                const int tok_r = nb0 + lo;
                if (tok_r < nrows) {
                    const float rw = s_rw[tok_r];
                    const size_t base = (size_t) s_pid[tok_r] * (size_t) hidden;
#pragma unroll
                    for (int i = 0; i < NI; ++i) {
                        const int wr_base = fb * kWR + W_PER_WF * wf + 16 * i;
#pragma unroll
                        for (int el = 0; el < 8; ++el) {
                            out_buf[base + (size_t) (wr_base + xe::wmma::row_of(hi, el))] = acc[i][el] * rw;
                        }
                    }
                }
#endif
            }
        }
#else
        (void) it;
#endif
    }
};

template <bool GU, int TR>
void launch_moe_sf4_mx8_tc(sycl::queue& q, const StrataExpertDev* ex_layer, const float* act_f32, const float* topk_w,
                           const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                           const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter,
                           int top_k, float situ_beta, float situ_linear_beta, bool apply_topk_w, float* out_buf) {
    constexpr int kWR = 128;
    constexpr int kStr = 40;
    constexpr size_t kSmemV4 = (((size_t) (kWR + TR) * kStr * 2u) + 15u) / 16u;
    const int n_fb = (GU ? (2 * inter) : hidden) >> 7;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::vec<uint32_t, 4>, 1> smem(sycl::range<1>(kSmemV4), h);
        sycl::local_accessor<float, 1> s_wsc(sycl::range<1>((size_t) kWR * 2u), h);
        sycl::local_accessor<int32_t, 1> s_row(sycl::range<1>(TR), h);
        sycl::local_accessor<int32_t, 1> s_pid(sycl::range<1>(TR), h);
        sycl::local_accessor<float, 1> s_rw(sycl::range<1>(TR), h);
        h.parallel_for(
            sycl::nd_range<2>({(size_t) max_tiles, (size_t) n_fb * 256u}, {1, 256u}),
            MoeSf4Mx8TcKernel<GU, TR>{ex_layer, act_f32, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                      hidden, inter, top_k, situ_beta, situ_linear_beta, apply_topk_w, out_buf, smem,
                                      s_wsc, s_row, s_pid, s_rw});
    });
}

}  // namespace

bool strata_moe_sk_tc_usable(void* stream) {
    auto& q = Q(stream);
    const auto& d = q.get_device();
    return (has_form(d, MatrixForm::mma_s8) || has_form(d, MatrixForm::wmma)) && iq_mmq_usable(q);
}

void strata_moe_sk_tc_gu(const StrataExpertDev* ex_layer, const StrataQ8_1_G64* x_g64, const int32_t* tile_exp,
                         const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                         const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden, int inter, int top_k,
                         float situ_beta, float situ_linear_beta, StrataQ8_1_G64* h_g64, void* stream) {
    if (max_tiles <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    if (tile_m <= 16) {
        launch_moe_sk_tc<true, 16>(q, ex_layer, nullptr, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                   max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64, nullptr);
    } else if (tile_m <= 32) {
        launch_moe_sk_tc<true, 32>(q, ex_layer, nullptr, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                   max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64, nullptr);
    } else {
        launch_moe_sk_tc<true, 64>(q, ex_layer, nullptr, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                   max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64, nullptr);
    }
}

void strata_moe_sk_tc_dn(const StrataExpertDev* ex_layer, const float* topk_w, const StrataQ8_1_G64* h_g64,
                         const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                         const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden,
                         int inter, float* y_pairs, void* stream) {
    if (max_tiles <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    if (tile_m <= 16) {
        launch_moe_sk_tc<false, 16>(q, ex_layer, topk_w, h_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                    max_tiles, hidden, inter, 0, 0.0f, 0.0f, nullptr, y_pairs);
    } else if (tile_m <= 32) {
        launch_moe_sk_tc<false, 32>(q, ex_layer, topk_w, h_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                    max_tiles, hidden, inter, 0, 0.0f, 0.0f, nullptr, y_pairs);
    } else {
        launch_moe_sk_tc<false, 64>(q, ex_layer, topk_w, h_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                    max_tiles, hidden, inter, 0, 0.0f, 0.0f, nullptr, y_pairs);
    }
}

void strata_moe_sf4_mx8_gu(const StrataExpertDev* ex_layer, const float* x_in, const int32_t* tile_exp,
                           const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                           const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter, int top_k,
                           float situ_beta, float situ_linear_beta, float* h_f32, StrataQ8_1_G64* h_g64, void* stream,
                           int tile_m) {
    if (max_tiles <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    const auto& dev = q.get_device();
    if (tile_m >= 16 && (hidden & 31) == 0 && ((2 * inter) & 127) == 0 &&
        (has_form(dev, MatrixForm::mma_s8) || has_form(dev, MatrixForm::wmma))) {
        if (tile_m <= 16) {
            launch_moe_sf4_mx8_tc<true, 16>(q, ex_layer, x_in, nullptr, tile_exp, tile_off, tile_cnt, pair_list,
                                            n_tiles_dev, max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta,
                                            false, h_f32);
        } else if (tile_m <= 32) {
            launch_moe_sf4_mx8_tc<true, 32>(q, ex_layer, x_in, nullptr, tile_exp, tile_off, tile_cnt, pair_list,
                                            n_tiles_dev, max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta,
                                            false, h_f32);
        } else {
            launch_moe_sf4_mx8_tc<true, 64>(q, ex_layer, x_in, nullptr, tile_exp, tile_off, tile_cnt, pair_list,
                                            n_tiles_dev, max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta,
                                            false, h_f32);
        }
        return;
    }
    constexpr int kFeatPerWg = 64;
    const size_t gx = (size_t) ((inter + kFeatPerWg - 1) / kFeatPerWg);
    const int nb_inter = inter >> 6;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sh_h(sycl::range<1>(256u), h);
        h.parallel_for(sycl::nd_range<2>({(size_t) max_tiles, gx * 256u}, {1, 256u}),
                       [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 256) {
            const int t_idx = (int) it.get_group(0);
            if (t_idx >= n_tiles_dev[0]) return;
            const int e = tile_exp[t_idx];
            const StrataExpertDev ed = ex_layer[e];
            if (ed.gu_code != kStrataFmtSf4 && ed.gu_code != kStrataFmtMx8) return;
            const int blk_idx = (int) it.get_group(1);
            const int lid = (int) it.get_local_id(1);
            const int f = lid >> 2;
            const int g = lid & 3;
            const int r_any = blk_idx * kFeatPerWg + f;
            const bool live = r_any < inter;
            const int r = live ? r_any : (inter - 1);
            const int off = tile_off[t_idx];
            const int total_m = tile_cnt[t_idx];
            const uint8_t* body = ed.body_ptr;
            const bool is_sk_dn = (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8) && (h_g64 != nullptr);
            const float inv_sq = is_sk_dn ? (1.0f / h2f_bits(ld16_u(body + (size_t) 2 * (size_t) r))) : 1.0f;
            auto sg = it.get_sub_group();

            for (int i0 = 0; i0 < total_m; i0 += 4) {
                const int mm = sycl::min(4, total_m - i0);
                int pid[4], tk[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int p = pair_list[off + i0 + (i < mm ? i : 0)];
                    pid[i] = p;
                    tk[i] = (top_k == 8) ? (p >> 3) : (p / top_k);
                }
                float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
                    for (int b = g; b < nb16; b += 4) {
                        const float scg = e4m3_to_f32(sg_p[b]) * outer * 0.5f;
                        const float scu = e4m3_to_f32(su_p[b]) * outer * 0.5f;
                        const uint8_t* bg = pg + (size_t) b * 8u;
                        const uint8_t* bu = pu + (size_t) b * 8u;
                        float wg[16], wu[16];
                        sf4_unpack16_f32(bg, wg);
                        sf4_unpack16_f32(bu, wu);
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
                } else {
                    const int nb32 = hidden >> 5;
                    const uint8_t* wb = body;
                    const uint8_t* sb = body + (size_t) (2 * inter) * (size_t) hidden;
                    const uint8_t* wg = wb + (size_t) (2 * r) * (size_t) hidden;
                    const uint8_t* sg_p = sb + (size_t) (2 * r) * (size_t) nb32;
                    const uint8_t* wu = wb + (size_t) (2 * r + 1) * (size_t) hidden;
                    const uint8_t* su_p = sb + (size_t) (2 * r + 1) * (size_t) nb32;
                    for (int b = g; b < nb32; b += 4) {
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
                }
                if (is_sk_dn) {
                    if (i0 > 0) sycl::group_barrier(it.get_group());
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gv = lane4_sum(sg, ag[i]);
                        const float uv = lane4_sum(sg, au[i]);
                        if (g == 0) sh_h[i * 64 + f] = live ? (situ(gv, uv, situ_beta, situ_linear_beta) * inv_sq) : 0.0f;
                    }
                    sycl::group_barrier(it.get_group());
                    const int qi = lid >> 4;
                    const int ql = lid & 15;
                    const int safe_qi = qi < mm ? qi : 0;
                    const float v0 = sh_h[safe_qi * 64 + ql * 4 + 0];
                    const float v1 = sh_h[safe_qi * 64 + ql * 4 + 1];
                    const float v2 = sh_h[safe_qi * 64 + ql * 4 + 2];
                    const float v3 = sh_h[safe_qi * 64 + ql * 4 + 3];
                    const float amax = sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                                  sycl::fmax(sycl::fabs(v2), sycl::fabs(v3)));
                    const float gmax = lane16_max(sg, amax);
                    const float d = gmax * (1.0f / 127.0f);
                    const float inv = gmax > 0.0f ? (127.0f / gmax) : 0.0f;
                    const int q0 = sycl::clamp((int) sycl::rint(v0 * inv), -127, 127);
                    const int q1 = sycl::clamp((int) sycl::rint(v1 * inv), -127, 127);
                    const int q2 = sycl::clamp((int) sycl::rint(v2 * inv), -127, 127);
                    const int q3 = sycl::clamp((int) sycl::rint(v3 * inv), -127, 127);
                    const int32_t qsum = lane16_sum(sg, (int32_t) (q0 + q1 + q2 + q3));
                    if (qi < mm && blk_idx < nb_inter) {
                        StrataQ8_1_G64* dst = h_g64 + (size_t) pid[qi] * (size_t) nb_inter + (size_t) blk_idx;
                        const uint32_t packed = ((uint32_t) (q0 & 0xFF)) | ((uint32_t) (q1 & 0xFF) << 8) |
                                                ((uint32_t) (q2 & 0xFF) << 16) | ((uint32_t) (q3 & 0xFF) << 24);
                        reinterpret_cast<uint32_t*>(dst->qs)[ql] = packed;
                        if (ql == 0) {
                            dst->d = d;
                            dst->s = d * (float) qsum;
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gv = lane4_sum(sg, ag[i]);
                        const float uv = lane4_sum(sg, au[i]);
                        if (g == 0 && live && i < mm) {
                            h_f32[(size_t) pid[i] * (size_t) inter + (size_t) r] =
                                situ(gv, uv, situ_beta, situ_linear_beta);
                        }
                    }
                }
            }
        });
    });
}

void strata_moe_sf4_mx8_dn(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* tile_exp,
                           const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                           const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter, const float* h_f32,
                           float* y_pairs, bool apply_topk_w, void* stream, int tile_m) {
    if (max_tiles <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    const auto& dev = q.get_device();
    if (tile_m >= 16 && (inter & 31) == 0 && (hidden & 127) == 0 &&
        (has_form(dev, MatrixForm::mma_s8) || has_form(dev, MatrixForm::wmma))) {
        if (tile_m <= 16) {
            launch_moe_sf4_mx8_tc<false, 16>(q, ex_layer, h_f32, topk_w, tile_exp, tile_off, tile_cnt, pair_list,
                                             n_tiles_dev, max_tiles, hidden, inter, 0, 0.0f, 0.0f, apply_topk_w,
                                             y_pairs);
        } else if (tile_m <= 32) {
            launch_moe_sf4_mx8_tc<false, 32>(q, ex_layer, h_f32, topk_w, tile_exp, tile_off, tile_cnt, pair_list,
                                             n_tiles_dev, max_tiles, hidden, inter, 0, 0.0f, 0.0f, apply_topk_w,
                                             y_pairs);
        } else {
            launch_moe_sf4_mx8_tc<false, 64>(q, ex_layer, h_f32, topk_w, tile_exp, tile_off, tile_cnt, pair_list,
                                             n_tiles_dev, max_tiles, hidden, inter, 0, 0.0f, 0.0f, apply_topk_w,
                                             y_pairs);
        }
        return;
    }
    constexpr int kPairsPerWg = 32;
    const int n_pairs = hidden >> 1;
    const size_t gx = (size_t) ((n_pairs + kPairsPerWg - 1) / kPairsPerWg);
    q.parallel_for(sycl::nd_range<2>({(size_t) max_tiles, gx * 128u}, {1, 128u}),
                           [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, 128) {
        const int t_idx = (int) it.get_group(0);
        if (t_idx >= n_tiles_dev[0]) return;
        const int e = tile_exp[t_idx];
        const StrataExpertDev ed = ex_layer[e];
        if (ed.dn_code != kStrataFmtSf4 && ed.dn_code != kStrataFmtMx8) return;
        const int lid = (int) it.get_local_id(1);
        const int rp_any = (int) it.get_group(1) * kPairsPerWg + (lid >> 2);
        const int g = lid & 3;
        const bool live = rp_any < n_pairs;
        const int rp = live ? rp_any : (n_pairs - 1);
        const int off = tile_off[t_idx];
        const int total_m = tile_cnt[t_idx];
        const uint8_t* body = ed.body_ptr;
        auto sg = it.get_sub_group();

        for (int i0 = 0; i0 < total_m; i0 += 4) {
            const int mm = sycl::min(4, total_m - i0);
            int pid[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) pid[i] = pair_list[off + i0 + (i < mm ? i : 0)];
            float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
                for (int b = g; b < nb16; b += 4) {
                    const float sc0 = e4m3_to_f32(s0[b]) * outer * 0.5f;
                    const float sc1 = e4m3_to_f32(s1[b]) * outer * 0.5f;
                    const uint8_t* b0 = p0 + (size_t) b * 8u;
                    const uint8_t* b1 = p1 + (size_t) b * 8u;
                    float w0[16], w1[16];
                    sf4_unpack16_f32(b0, w0);
                    sf4_unpack16_f32(b1, w1);
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_f32 + (size_t) pid[i] * (size_t) inter + (size_t) b * 16u;
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int j = 0; j < 16; ++j) {
                            d0 = sycl::fma(w0[j], xp[j], d0);
                            d1 = sycl::fma(w1[j], xp[j], d1);
                        }
                        a0[i] = sycl::fma(d0, sc0, a0[i]);
                        a1[i] = sycl::fma(d1, sc1, a1[i]);
                    }
                }
            } else {
                const int nb32 = inter >> 5;
                const uint8_t* wb = body + ed.dn_off;
                const uint8_t* sb = wb + (size_t) hidden * (size_t) inter;
                const uint8_t* w0 = wb + (size_t) (2 * rp) * (size_t) inter;
                const uint8_t* s0 = sb + (size_t) (2 * rp) * (size_t) nb32;
                const uint8_t* w1 = wb + (size_t) (2 * rp + 1) * (size_t) inter;
                const uint8_t* s1 = sb + (size_t) (2 * rp + 1) * (size_t) nb32;
                for (int b = g; b < nb32; b += 4) {
                    const float sc0 = ue8m0_to_f32(s0[b]);
                    const float sc1 = ue8m0_to_f32(s1[b]);
                    const uint8_t* b0 = w0 + (size_t) b * 32u;
                    const uint8_t* b1 = w1 + (size_t) b * 32u;
                    for (int i = 0; i < mm; ++i) {
                        const float* xp = h_f32 + (size_t) pid[i] * (size_t) inter + (size_t) b * 32u;
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            d0 = sycl::fma(e4m3_to_f32(b0[j]), xp[j], d0);
                            d1 = sycl::fma(e4m3_to_f32(b1[j]), xp[j], d1);
                        }
                        a0[i] = sycl::fma(d0, sc0, a0[i]);
                        a1[i] = sycl::fma(d1, sc1, a1[i]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v0 = lane4_sum(sg, a0[i]);
                const float v1 = lane4_sum(sg, a1[i]);
                if (g == 0 && live && i < mm) {
                    const float rw = (apply_topk_w && topk_w != nullptr) ? topk_w[pid[i]] : 1.0f;
                    y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp)] = v0 * rw;
                    y_pairs[(size_t) pid[i] * (size_t) hidden + (size_t) (2 * rp + 1)] = v1 * rw;
                }
            }
        }
    });
}

void strata_moe_gu_situ_q8(const StrataExpertDev* ex_layer, const float* x_in, const StrataQ8_1_G64* x_g64,
                           const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                           const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden,
                           int inter, int top_k, float situ_beta, float situ_linear_beta, float* h_f32,
                           StrataQ8_1_G64* h_g64, void* stream, bool all_sk) {
    if (max_tiles <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    if (all_sk) {
        if (tile_m <= 1) {
            launch_moe_gu_situ_q8_sk<1>(q, ex_layer, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                        max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64);
        } else if (tile_m <= 2) {
            launch_moe_gu_situ_q8_sk<2>(q, ex_layer, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                        max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64);
        } else if (tile_m <= 4) {
            launch_moe_gu_situ_q8_sk<4>(q, ex_layer, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                        max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64);
        } else {
            launch_moe_gu_situ_q8_sk<8>(q, ex_layer, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                        max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_g64);
        }
        return;
    }
    if (tile_m <= 1) {
        launch_moe_gu_situ_q8<1>(q, ex_layer, x_in, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                 max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_f32, h_g64);
    } else if (tile_m <= 2) {
        launch_moe_gu_situ_q8<2>(q, ex_layer, x_in, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                 max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_f32, h_g64);
    } else if (tile_m <= 4) {
        launch_moe_gu_situ_q8<4>(q, ex_layer, x_in, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                 max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_f32, h_g64);
    } else {
        launch_moe_gu_situ_q8<8>(q, ex_layer, x_in, x_g64, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                 max_tiles, hidden, inter, top_k, situ_beta, situ_linear_beta, h_f32, h_g64);
    }
}

void strata_moe_down_q8(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* tile_exp,
                        const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                        const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden, int inter,
                        const float* h_f32, const StrataQ8_1_G64* h_g64, float* y_pairs, void* stream, bool all_sk) {
    if (max_tiles <= 0 || hidden <= 0 || inter <= 0) return;
    sycl::queue& q = Q(stream);
    if (all_sk) {
        if (tile_m <= 1) {
            launch_moe_down_q8_sk<1>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                     max_tiles, hidden, inter, h_g64, y_pairs);
        } else if (tile_m <= 2) {
            launch_moe_down_q8_sk<2>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                     max_tiles, hidden, inter, h_g64, y_pairs);
        } else if (tile_m <= 4) {
            launch_moe_down_q8_sk<4>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                     max_tiles, hidden, inter, h_g64, y_pairs);
        } else {
            launch_moe_down_q8_sk<8>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev,
                                     max_tiles, hidden, inter, h_g64, y_pairs);
        }
        return;
    }
    if (tile_m <= 1) {
        launch_moe_down_q8<1>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev, max_tiles,
                              hidden, inter, h_f32, h_g64, y_pairs);
    } else if (tile_m <= 2) {
        launch_moe_down_q8<2>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev, max_tiles,
                              hidden, inter, h_f32, h_g64, y_pairs);
    } else if (tile_m <= 4) {
        launch_moe_down_q8<4>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev, max_tiles,
                              hidden, inter, h_f32, h_g64, y_pairs);
    } else {
        launch_moe_down_q8<8>(q, ex_layer, topk_w, tile_exp, tile_off, tile_cnt, pair_list, n_tiles_dev, max_tiles,
                              hidden, inter, h_f32, h_g64, y_pairs);
    }
}

bool strata_mmq_usable(void* stream) { return iq_mmq_usable(Q(stream)); }

size_t strata_mmq_act_bytes(int64_t rows, int64_t cols) { return iq_mmq_act_bytes(rows, cols); }

void strata_moe_plan_mmq(const int32_t* topk_idx, const int32_t* gu_slot_of_exp, const int32_t* dn_slot_of_exp,
                         const int32_t* gu_bkt_of_slot, const int32_t* dn_bkt_of_slot, int P, int n_experts,
                         int32_t* gu_bounds, int32_t* dn_bounds, int32_t* gu_slot_of_pair, int32_t* gu_to_dn_row,
                         int32_t* gu_row_exp, int32_t* dn_pairs, int32_t* bucket_stats, void* stream) {
    if (P <= 0 || n_experts <= 0) return;
    constexpr int kPlanWg = 256;
    const size_t n_e = (size_t) std::max(kPlanWg, n_experts);
    Q(stream).submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> sh_gu_cnt(sycl::range<1>(n_e), h);
        sycl::local_accessor<int32_t, 1> sh_dn_cnt(sycl::range<1>(n_e), h);
        sycl::local_accessor<int32_t, 1> sh_gu_cur(sycl::range<1>(n_e), h);
        sycl::local_accessor<int32_t, 1> sh_dn_cur(sycl::range<1>(n_e), h);
        h.parallel_for(sycl::nd_range<1>(kPlanWg, kPlanWg), [=](sycl::nd_item<1> it) {
            const int tid = (int) it.get_local_id(0);
            for (int s = tid; s < n_experts; s += kPlanWg) {
                sh_gu_cnt[s] = 0;
                sh_dn_cnt[s] = 0;
            }
            sycl::group_barrier(it.get_group());
            for (int pid = tid; pid < P; pid += kPlanWg) {
                const int e = topk_idx[pid];
                if (e >= 0 && e < n_experts) {
                    const int gs = gu_slot_of_exp[e];
                    const int ds = dn_slot_of_exp[e];
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sh_gu_cnt[gs])
                        .fetch_add(1);
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(sh_dn_cnt[ds])
                        .fetch_add(1);
                }
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int32_t gu_max[6] = {0, 0, 0, 0, 0, 0};
                int32_t gu_rows[6] = {0, 0, 0, 0, 0, 0};
                int32_t dn_max[6] = {0, 0, 0, 0, 0, 0};
                int32_t dn_rows[6] = {0, 0, 0, 0, 0, 0};
                int32_t pg = 0, pd = 0;
                for (int s = 0; s < n_experts; ++s) {
                    const int32_t cg = sh_gu_cnt[s];
                    gu_bounds[s] = pg;
                    sh_gu_cur[s] = pg;
                    pg += cg;
                    const int bg = gu_bkt_of_slot[s];
                    if (bg >= 0 && bg < 6) {
                        if (cg > gu_max[bg]) gu_max[bg] = cg;
                        gu_rows[bg] += cg;
                    }
                    const int32_t cd = sh_dn_cnt[s];
                    dn_bounds[s] = pd;
                    sh_dn_cur[s] = pd;
                    pd += cd;
                    const int bd = dn_bkt_of_slot[s];
                    if (bd >= 0 && bd < 6) {
                        if (cd > dn_max[bd]) dn_max[bd] = cd;
                        dn_rows[bd] += cd;
                    }
                }
                gu_bounds[n_experts] = pg;
                dn_bounds[n_experts] = pd;
                for (int b = 0; b < 6; ++b) {
                    bucket_stats[b] = gu_max[b];
                    bucket_stats[6 + b] = gu_rows[b];
                    bucket_stats[12 + b] = dn_max[b];
                    bucket_stats[18 + b] = dn_rows[b];
                }
            }
            sycl::group_barrier(it.get_group());
            for (int pid = tid; pid < P; pid += kPlanWg) {
                const int e = topk_idx[pid];
                if (e >= 0 && e < n_experts) {
                    const int gs = gu_slot_of_exp[e];
                    const int ds = dn_slot_of_exp[e];
                    const int r_gu = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                      sycl::memory_scope::work_group,
                                                      sycl::access::address_space::local_space>(sh_gu_cur[gs])
                                         .fetch_add(1);
                    const int r_dn = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                      sycl::memory_scope::work_group,
                                                      sycl::access::address_space::local_space>(sh_dn_cur[ds])
                                         .fetch_add(1);
                    gu_slot_of_pair[pid] = r_gu;
                    gu_to_dn_row[r_gu] = r_dn;
                    gu_row_exp[r_gu] = e;
                    dn_pairs[r_dn] = pid;
                }
            }
        });
    });
}

void strata_mmq_quantize_scatter(const float* x, const int32_t* slot, void* xq, int64_t cols, int64_t tokens,
                                 int k_used, void* stream) {
    if (tokens <= 0 || cols <= 0 || k_used <= 0) return;
    iq_mmq_quantize_scatter(Q(stream), x, slot, xq, cols, cols, tokens, k_used, false);
}

void strata_mmq_grouped_sk(int sk_code, bool paired, int64_t w_rows, int64_t w_cols, int n_experts, const void* xq,
                           int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids, float* dst,
                           int64_t ld_dst, const uint8_t* const* wtab, int64_t rows, void* stream) {
    if (n_experts <= 0 || max_rows <= 0 || rows <= 0) return;
    const int ty = (paired ? kStrataSkPaired : kStrataSk) + sk_code;
    iq_mmq_grouped(Q(stream), ty, nullptr, 0, w_rows, w_cols, n_experts, xq, total_rows, bounds, max_rows, ids, dst,
                   ld_dst, wtab, 0, rows);
}

void strata_moe_situ_invsq_quant_mmq(const StrataExpertDev* ex_layer, const float* y_gu, const int32_t* gu_row_exp,
                                     const int32_t* gu_to_dn_row, int P, int inter, float situ_beta,
                                     float situ_linear_beta, void* hq_mmq, void* stream) {
    if (P <= 0 || inter <= 0) return;
    const int nb = inter >> 5;
    const size_t total_blks = (size_t) P * (size_t) nb;
    const size_t groups = (total_blks + 63u) / 64u;
    auto* x8 = static_cast<int8_t*>(hq_mmq);
    auto* xs = reinterpret_cast<float*>(x8 + (size_t) P * (size_t) inter);
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256u, 256u),
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
        auto sg = it.get_sub_group();
        const int lid = (int) it.get_local_id(0);
        const size_t blk_g = (size_t) it.get_group(0) * 64u + (size_t) (lid >> 2);
        const int l4 = lid & 3;
        const bool live = blk_g < total_blks;
        const size_t safe_b = live ? blk_g : (total_blks - 1u);
        const int r_gu = (int) (safe_b / (size_t) nb);
        const int b = (int) (safe_b % (size_t) nb);
        const int e = gu_row_exp[r_gu];
        const int r_dn = gu_to_dn_row[r_gu];
        const StrataExpertDev ed = ex_layer[e];
        const bool is_sk_row =
            live && ed.gu_code != kStrataFmtSf4 && ed.gu_code != kStrataFmtMx8 && ed.dn_code != kStrataFmtSf4 &&
            ed.dn_code != kStrataFmtMx8;
        const uint8_t* body = ed.body_ptr;
        const int col0 = b * 32 + l4 * 8;
        float hv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (is_sk_row) {
            const float* gp = y_gu + (size_t) r_gu * (size_t) (2 * inter) + (size_t) (2 * col0);
            const auto v0 = *reinterpret_cast<const sycl::vec<float, 4>*>(gp);
            const auto v1 = *reinterpret_cast<const sycl::vec<float, 4>*>(gp + 4);
            const auto v2 = *reinterpret_cast<const sycl::vec<float, 4>*>(gp + 8);
            const auto v3 = *reinterpret_cast<const sycl::vec<float, 4>*>(gp + 12);
            const uint8_t* sqp = body + (size_t) (2 * col0);
            hv[0] = situ(v0[0], v0[1], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 0));
            hv[1] = situ(v0[2], v0[3], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 2));
            hv[2] = situ(v1[0], v1[1], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 4));
            hv[3] = situ(v1[2], v1[3], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 6));
            hv[4] = situ(v2[0], v2[1], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 8));
            hv[5] = situ(v2[2], v2[3], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 10));
            hv[6] = situ(v3[0], v3[1], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 12));
            hv[7] = situ(v3[2], v3[3], situ_beta, situ_linear_beta) / h2f_bits(ld16_u(sqp + 14));
        }
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = sycl::fmax(amax, sycl::fabs(hv[j]));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
        const float d = amax * (1.0f / 127.0f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = sycl::clamp((int) sycl::round(hv[j] * id), -127, 127);
            const int q1 = sycl::clamp((int) sycl::round(hv[4 + j] * id), -127, 127);
            w0 |= ((uint32_t) (uint8_t) (int8_t) q0) << (8 * j);
            w1 |= ((uint32_t) (uint8_t) (int8_t) q1) << (8 * j);
        }
        if (is_sk_row) {
            *reinterpret_cast<sycl::vec<uint32_t, 2>*>(x8 + (size_t) r_dn * (size_t) inter + (size_t) col0) =
                sycl::vec<uint32_t, 2>(w0, w1);
            if (l4 == 0) xs[(size_t) r_dn * (size_t) nb + (size_t) b] = d;
        }
    });
}

void strata_moe_weighted_reduce(const float* y_pairs, const float* topk_w, float* moe_out, int M, int hidden,
                                int top_k, void* stream) {
    if (M <= 0 || hidden <= 0 || top_k <= 0) return;
    if ((hidden & 3) == 0 && ((reinterpret_cast<uintptr_t>(y_pairs) | reinterpret_cast<uintptr_t>(moe_out)) & 15u) == 0) {
        const int hidden4 = hidden >> 2;
        Q(stream).parallel_for(sycl::nd_range<1>((size_t) M * 256u, 256u), [=](sycl::nd_item<1> it) {
            const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const float* tw = topk_w + (size_t) m * (size_t) top_k;
            const auto* yp4 = reinterpret_cast<const sycl::vec<float, 4>*>(y_pairs);
            auto* out4 = reinterpret_cast<sycl::vec<float, 4>*>(moe_out + (size_t) m * (size_t) hidden);
            const size_t pbase = (size_t) m * (size_t) top_k;
            for (int d = tid; d < hidden4; d += 256) {
                sycl::vec<float, 4> acc(0.0f, 0.0f, 0.0f, 0.0f);
                for (int k = 0; k < top_k; ++k) {
                    const float w = tw[k];
                    const auto v = yp4[(pbase + (size_t) k) * (size_t) hidden4 + (size_t) d];
                    acc[0] = sycl::fma(v[0], w, acc[0]);
                    acc[1] = sycl::fma(v[1], w, acc[1]);
                    acc[2] = sycl::fma(v[2], w, acc[2]);
                    acc[3] = sycl::fma(v[3], w, acc[3]);
                }
                out4[d] = acc;
            }
        });
        return;
    }
    Q(stream).parallel_for(sycl::nd_range<1>((size_t) M * 256u, 256u), [=](sycl::nd_item<1> it) {
        const int m = (int) it.get_group(0), tid = (int) it.get_local_id(0);
        const float* tw = topk_w + (size_t) m * (size_t) top_k;
        float* out = moe_out + (size_t) m * (size_t) hidden;
        const size_t pbase = (size_t) m * (size_t) top_k;
        for (int d = tid; d < hidden; d += 256) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k)
                acc = sycl::fma(y_pairs[(pbase + (size_t) k) * (size_t) hidden + (size_t) d], tw[k], acc);
            out[d] = acc;
        }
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
            [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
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
                            const float scg = e4m3_to_f32(sg_p[b]) * outer * 0.5f;
                            const float scu = e4m3_to_f32(su_p[b]) * outer * 0.5f;
                            const uint8_t* bg = pg + (size_t) b * 8u;
                            const uint8_t* bu = pu + (size_t) b * 8u;
                            const float* xp = x_row + (size_t) b * 16u;
                            const float dg = sf4_dot16_f32(bg, xp);
                            const float du = sf4_dot16_f32(bu, xp);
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
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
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
                        const float scg = e4m3_to_f32(sg_p[b]) * outer * 0.5f;
                        const float scu = e4m3_to_f32(su_p[b]) * outer * 0.5f;
                        const uint8_t* bg = pg + (size_t) b * 8u;
                        const uint8_t* bu = pu + (size_t) b * 8u;
                        float wg[16], wu[16];
                        sf4_unpack16_f32(bg, wg);
                        sf4_unpack16_f32(bu, wu);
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
            [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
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
                            const float sc0 = e4m3_to_f32(s0[b]) * outer * 0.5f;
                            const float sc1 = e4m3_to_f32(s1[b]) * outer * 0.5f;
                            const uint8_t* b0 = p0 + (size_t) b * 8u;
                            const uint8_t* b1 = p1 + (size_t) b * 8u;
                            const float* xp = h_row + (size_t) b * 16u;
                            const float d0 = sf4_dot16_f32(b0, xp);
                            const float d1 = sf4_dot16_f32(b1, xp);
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
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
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
                        const float sc0 = e4m3_to_f32(s0[b]) * outer * 0.5f;
                        const float sc1 = e4m3_to_f32(s1[b]) * outer * 0.5f;
                        const uint8_t* b0 = p0 + (size_t) b * 8u;
                        const uint8_t* b1 = p1 + (size_t) b * 8u;
                        float w0[16], w1[16];
                        sf4_unpack16_f32(b0, w0);
                        sf4_unpack16_f32(b1, w1);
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

void strata_moe_reduce(const float* y_pairs, float* moe_out, int M, int hidden, int top_k, void* stream,
                       const int32_t* topk_idx) {
    if (M <= 0 || hidden <= 0 || top_k <= 0) return;
    const size_t gx = (size_t) ((hidden + 255) / 256);
    Q(stream).parallel_for(sycl::nd_range<2>({(size_t) M, gx * 256u}, {1, 256u}), [=](sycl::nd_item<2> it) {
        const int m = (int) it.get_group(0);
        const int d = (int) it.get_group(1) * 256 + (int) it.get_local_id(1);
        if (d >= hidden) return;
        float s = 0.0f;
        const size_t pbase = (size_t) m * (size_t) top_k;
        for (int k = 0; k < top_k; ++k) {
            if (topk_idx != nullptr && topk_idx[pbase + (size_t) k] < 0) continue;
            s += y_pairs[(pbase + (size_t) k) * (size_t) hidden + (size_t) d];
        }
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
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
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
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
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
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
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
                const float sc = e4m3_to_f32(sr[b]) * outer * 0.5f;
                const uint8_t* bp = pr + (size_t) b * 8u;
                const uint32_t w0 = ld32_bytes(bp);
                const uint32_t w1 = ld32_bytes(bp + 4u);
                const uint32_t lo0 = nvfp4_swar4(w0), hi0 = nvfp4_swar4(w0 >> 4);
                const uint32_t lo1 = nvfp4_swar4(w1), hi1 = nvfp4_swar4(w1 >> 4);
                sycl::vec<sycl::half, 8> v0, v1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v0[2 * j] = (sycl::half) (u32_s8_to_f32(lo0, j * 8) * sc);
                    v0[2 * j + 1] = (sycl::half) (u32_s8_to_f32(hi0, j * 8) * sc);
                    v1[2 * j] = (sycl::half) (u32_s8_to_f32(lo1, j * 8) * sc);
                    v1[2 * j + 1] = (sycl::half) (u32_s8_to_f32(hi1, j * 8) * sc);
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
    Q(stream).parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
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
                const float sc0 = e4m3_to_f32(s0[b]) * outer * 0.5f;
                const float sc1 = e4m3_to_f32(s1[b]) * outer * 0.5f;
                const uint8_t* b0 = p0 + (size_t) b * 8u;
                const uint8_t* b1 = p1 + (size_t) b * 8u;
                const uint32_t a0 = ld32_bytes(b0), a1 = ld32_bytes(b0 + 4u);
                const uint32_t c0 = ld32_bytes(b1), c1 = ld32_bytes(b1 + 4u);
                const uint32_t alo0 = nvfp4_swar4(a0), ahi0 = nvfp4_swar4(a0 >> 4);
                const uint32_t alo1 = nvfp4_swar4(a1), ahi1 = nvfp4_swar4(a1 >> 4);
                const uint32_t clo0 = nvfp4_swar4(c0), chi0 = nvfp4_swar4(c0 >> 4);
                const uint32_t clo1 = nvfp4_swar4(c1), chi1 = nvfp4_swar4(c1 >> 4);
                sycl::vec<sycl::half, 8> u0, u1, w0, w1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u0[2 * j] = (sycl::half) (u32_s8_to_f32(alo0, j * 8) * sc0);
                    u0[2 * j + 1] = (sycl::half) (u32_s8_to_f32(ahi0, j * 8) * sc0);
                    u1[2 * j] = (sycl::half) (u32_s8_to_f32(alo1, j * 8) * sc0);
                    u1[2 * j + 1] = (sycl::half) (u32_s8_to_f32(ahi1, j * 8) * sc0);
                    w0[2 * j] = (sycl::half) (u32_s8_to_f32(clo0, j * 8) * sc1);
                    w0[2 * j + 1] = (sycl::half) (u32_s8_to_f32(chi0, j * 8) * sc1);
                    w1[2 * j] = (sycl::half) (u32_s8_to_f32(clo1, j * 8) * sc1);
                    w1[2 * j + 1] = (sycl::half) (u32_s8_to_f32(chi1, j * 8) * sc1);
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
        } else if (fmt == kStrataFmtMx8) {
            // E4M3 [vocab_padded][D], then UE8M0 [vocab_padded][D / 32]
            const uint8_t* wr = W + (size_t) id * (size_t) D;
            const uint8_t* sr = W + (size_t) vocab_padded * (size_t) D + (size_t) id * (size_t) (D >> 5);
            for (int d = tid; d < D; d += 256) dst[d] = e4m3_to_f32(wr[d]) * ue8m0_to_f32(sr[d >> 5]);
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
            const uint32_t w_lo = ld32_bytes(qp);
            const uint32_t w_hi = ld32_bytes(qp + 4u);
            const uint32_t v0 = nvfp4_swar4(w_lo);
            const uint32_t v1 = nvfp4_swar4(w_hi);
            const uint32_t v2 = nvfp4_swar4(w_lo >> 4);
            const uint32_t v3 = nvfp4_swar4(w_hi >> 4);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) s += u32_s8_to_f32(v0, j * 8) * x0[j];
#pragma unroll
            for (int j = 0; j < 4; ++j) s += u32_s8_to_f32(v1, j * 8) * x1[j];
#pragma unroll
            for (int j = 0; j < 4; ++j) s += u32_s8_to_f32(v2, j * 8) * x2[j];
#pragma unroll
            for (int j = 0; j < 4; ++j) s += u32_s8_to_f32(v3, j * 8) * x3[j];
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
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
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
                            nvfp4_split16_f32(qg, wg);
                            nvfp4_split16_f32(qu, wu);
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
        [=](sycl::nd_item<2> it) STRATA_EX_REQD_WG2(1, kWg) {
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
                            nvfp4_split16_f32(q0, w0);
                            nvfp4_split16_f32(q1, w1);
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
            const uint32_t w_lo = ld32_bytes(qp);
            const uint32_t w_hi = ld32_bytes(qp + 4u);
            const uint32_t p0 = nvfp4_swar4(w_lo), p1 = nvfp4_swar4(w_hi);
            const uint32_t p2 = nvfp4_swar4(w_lo >> 4), p3 = nvfp4_swar4(w_hi >> 4);
            sycl::vec<sycl::half, 8> v0, v1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[j] = (sycl::half) (u32_s8_to_f32(p0, j * 8) * sc);
                v0[4 + j] = (sycl::half) (u32_s8_to_f32(p1, j * 8) * sc);
                v1[j] = (sycl::half) (u32_s8_to_f32(p2, j * 8) * sc);
                v1[4 + j] = (sycl::half) (u32_s8_to_f32(p3, j * 8) * sc);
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
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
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
    q.parallel_for(sycl::nd_range<1>(groups * 256u, 256u), [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(256) {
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
                           [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
                       [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
                   [=](sycl::nd_item<1> it) STRATA_EX_REQD_WG1(kWg) {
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
