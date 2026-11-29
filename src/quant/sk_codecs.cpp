// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/quant/sk_codecs.cpp - Native .strata v1.0/v1.1 S_K / SF4 / MX8 codecs with runtime ISA dispatch
// (AVX-512 VNNI via sk_codecs_avx512.cpp, AVX-VNNI via target("avxvnni"), AVX2 via target("avx2,fma,f16c"),
// ARM NEON dotprod, and baseline scalar fallback).
//
// This TU is compiled WITHOUT file-wide -mavx2 / -mavxvnni / -mavx512*: the dispatcher and scalar fallback stay
// on baseline x86-64 so any CPU can query active_sk_isa() and take its fastest supported path safely.
#include "strata/quant/sk_codecs.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define STRATA_SK_X86_SIMD 1
#define STRATA_SK_AVX2_FN __attribute__((target("avx2,fma,f16c")))
#if STRATA_AVXVNNI
#define STRATA_SK_AVXVNNI_FN __attribute__((target("avx2,fma,f16c,avxvnni")))
#endif
#elif defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#endif
#define STRATA_SK_NEON_DOTPROD 1
#endif

namespace strata::quant::sk {
namespace {

enum class SkIsa : uint8_t {
    Scalar = 0,
    NeonDotprod = 1,
    Avx2 = 2,
    AvxVnni = 3,
    Avx512Vnni = 4,
};

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// Exact match to S125_CODEBOOK in tools/squant/codecs.py
alignas(64) constexpr int8_t kS125Codebook[32][4] = {
    {-1, -1, -1, -1}, {-1, -1, -1,  1}, {-1, -1,  1, -1}, {-1, -1,  1,  1},
    {-1,  1, -1, -1}, {-1,  1, -1,  1}, {-1,  1,  1, -1}, {-1,  1,  1,  1},
    { 1, -1, -1, -1}, { 1, -1, -1,  1}, { 1, -1,  1, -1}, { 1, -1,  1,  1},
    { 1,  1, -1, -1}, { 1,  1, -1,  1}, { 1,  1,  1, -1}, { 1,  1,  1,  1},
    { 2,  0,  0,  0}, {-2,  0,  0,  0}, { 0,  2,  0,  0}, { 0, -2,  0,  0},
    { 0,  0,  2,  0}, { 0,  0, -2,  0}, { 0,  0,  0,  2}, { 0,  0,  0, -2},
    { 0,  0,  0,  0}, { 2,  2,  0,  0}, {-2, -2,  0,  0}, { 0,  0,  2,  2},
    { 0,  0, -2, -2}, { 2, -2,  0,  0}, { 0,  0,  2, -2}, { 2,  0,  2,  0},
};

struct Trit5Table {
    int8_t v[256][5]{};
    constexpr Trit5Table() {
        for (int b = 0; b < 243; ++b) {
            int x = b;
            for (int j = 0; j < 5; ++j) {
                v[b][j] = static_cast<int8_t>((x % 3) - 1);
                x /= 3;
            }
        }
    }
};
constexpr Trit5Table kT5{};

alignas(64) constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact 2x integer LUT for 1-instruction pshufb / vqtbl1q E2M1 decode (scaled by 0.5f via block scale)
[[maybe_unused]] alignas(16) constexpr int8_t kE2M1Lut2xI8[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

struct E4M3Table {
    float v[256];
    constexpr E4M3Table() : v{} {
        for (int c = 0; c < 256; ++c) {
            const int exp = (c & 0x7F) >> 3;
            const int man = c & 0x07;
            float val = 0.0f;
            if ((c & 0x7F) == 0x7F) {
                val = 0.0f;  // NaN sentinel guarded in encoder
            } else if (exp == 0) {
                val = static_cast<float>(man) * (1.0f / 512.0f);
            } else {
                const int shift = exp - 7;
                const float base = 1.0f + static_cast<float>(man) * 0.125f;
                float p2 = 1.0f;
                if (shift > 0) {
                    for (int k = 0; k < shift; ++k) p2 *= 2.0f;
                } else if (shift < 0) {
                    for (int k = 0; k < -shift; ++k) p2 *= 0.5f;
                }
                val = base * p2;
            }
            v[c] = (c & 0x80) ? -val : val;
        }
    }
};
constexpr E4M3Table kE4M3Lut{};

inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 5.877471754111438e-39f;  // 2^-127
    if (e == 255) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline void unpack_s15_sb(const uint8_t* pl, int8_t q[256]) noexcept {
    for (int i = 0; i < 51; ++i) {
        const int8_t* t = kT5.v[pl[i]];
        q[5 * i + 0] = t[0];
        q[5 * i + 1] = t[1];
        q[5 * i + 2] = t[2];
        q[5 * i + 3] = t[3];
        q[5 * i + 4] = t[4];
    }
    q[255] = kT5.v[pl[51]][0];
}

inline void unpack_s125_sb(const uint8_t* pl, int8_t q[256], float fine[4]) noexcept {
    for (int g = 0; g < 8; ++g) {
        const uint8_t* p = pl + static_cast<std::ptrdiff_t>(g) * 5;
        const uint64_t bits40 =
            static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8) |
            (static_cast<uint64_t>(p[2]) << 16) | (static_cast<uint64_t>(p[3]) << 24) |
            (static_cast<uint64_t>(p[4]) << 32);
        for (int j = 0; j < 8; ++j) {
            const uint32_t idx = static_cast<uint32_t>((bits40 >> (5 * j)) & 0x1Fu);
            const int8_t* c = kS125Codebook[idx];
            const int base = (g * 8 + j) * 4;
            q[base + 0] = c[0];
            q[base + 1] = c[1];
            q[base + 2] = c[2];
            q[base + 3] = c[3];
        }
    }
    const uint8_t f0 = pl[40], f1 = pl[41];
    fine[0] = 0.5f + static_cast<float>(f0 & 0x0Fu) / 15.0f;
    fine[1] = 0.5f + static_cast<float>((f0 >> 4) & 0x0Fu) / 15.0f;
    fine[2] = 0.5f + static_cast<float>(f1 & 0x0Fu) / 15.0f;
    fine[3] = 0.5f + static_cast<float>((f1 >> 4) & 0x0Fu) / 15.0f;
}

// =========================================================================
// Scalar (and ARM NEON dotprod) reference implementations
// =========================================================================

#if defined(STRATA_SK_NEON_DOTPROD)
inline bool sk_has_neon_dp() noexcept {
    static const bool v = []() {
#if defined(__linux__)
        return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__APPLE__)
        return true;
#else
        return false;
#endif
    }();
    return v;
}

#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+dotprod")))
#endif
inline int32_t dot_u8_i8_64_neon_dp(const uint8_t* w, const int8_t* x) noexcept {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(w + 0)), vld1q_s8(x + 0));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(w + 16)), vld1q_s8(x + 16));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vld1q_u8(w + 32)), vld1q_s8(x + 32));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vld1q_u8(w + 48)), vld1q_s8(x + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

#if !defined(__ARM_FEATURE_DOTPROD) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("+dotprod")))
#endif
inline int32_t dot_i8_i8_64_neon_dp(const int8_t* w, const int8_t* x) noexcept {
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    acc0 = vdotq_s32(acc0, vld1q_s8(w + 0), vld1q_s8(x + 0));
    acc1 = vdotq_s32(acc1, vld1q_s8(w + 16), vld1q_s8(x + 16));
    acc0 = vdotq_s32(acc0, vld1q_s8(w + 32), vld1q_s8(x + 32));
    acc1 = vdotq_s32(acc1, vld1q_s8(w + 48), vld1q_s8(x + 48));
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#endif

inline int32_t dot_u8_i8_64_scalar(const uint8_t* w, const int8_t* x) noexcept {
#if defined(STRATA_SK_NEON_DOTPROD)
    if (sk_has_neon_dp()) return dot_u8_i8_64_neon_dp(w, x);
#endif
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
}

inline int32_t dot_i8_i8_64_scalar(const int8_t* w, const int8_t* x) noexcept {
#if defined(STRATA_SK_NEON_DOTPROD)
    if (sk_has_neon_dp()) return dot_i8_i8_64_neon_dp(w, x);
#endif
    int32_t s = 0;
    for (int i = 0; i < 64; ++i) s += static_cast<int32_t>(w[i]) * static_cast<int32_t>(x[i]);
    return s;
}

inline void unpack_s2k_sb_scalar(const uint8_t* pl, uint8_t q[256]) noexcept {
    for (int i = 0; i < 64; ++i) {
        const uint8_t b = pl[i];
        q[4 * i + 0] = b & 0x03u;
        q[4 * i + 1] = (b >> 2) & 0x03u;
        q[4 * i + 2] = (b >> 4) & 0x03u;
        q[4 * i + 3] = (b >> 6) & 0x03u;
    }
}

inline void unpack_s3k_sb_scalar(const uint8_t* pl, uint8_t q[256]) noexcept {
    unpack_s2k_sb_scalar(pl, q);
    const uint8_t* p_hi = pl + 64;
    for (int i = 0; i < 32; ++i) {
        const uint8_t h = p_hi[i];
        for (int b = 0; b < 8; ++b) {
            q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 2);
        }
    }
}

inline void unpack_s4k_sb_scalar(const uint8_t* pl, uint8_t q[256]) noexcept {
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = pl[i];
        q[2 * i + 0] = b & 0x0Fu;
        q[2 * i + 1] = (b >> 4) & 0x0Fu;
    }
}

inline void unpack_s5k_sb_scalar(const uint8_t* pl, uint8_t q[256]) noexcept {
    unpack_s4k_sb_scalar(pl, q);
    const uint8_t* p_hi = pl + 128;
    for (int i = 0; i < 32; ++i) {
        const uint8_t h = p_hi[i];
        for (int b = 0; b < 8; ++b) {
            q[8 * i + b] |= static_cast<uint8_t>(((h >> b) & 1u) << 4);
        }
    }
}

inline void unpack_s6k_sb_scalar(const uint8_t* pl, uint8_t q[256]) noexcept {
    unpack_s4k_sb_scalar(pl, q);
    const uint8_t* p_hi = pl + 128;
    for (int i = 0; i < 64; ++i) {
        const uint8_t h = p_hi[i];
        q[4 * i + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
        q[4 * i + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
        q[4 * i + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
        q[4 * i + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
    }
}

inline bool unpack_u8_sb_scalar(SkCode code, const uint8_t* pl, uint8_t q[256], float& half) noexcept {
    switch (code) {
        case SkCode::S2_K: unpack_s2k_sb_scalar(pl, q); half = 1.5f;  return true;
        case SkCode::S3_K: unpack_s3k_sb_scalar(pl, q); half = 3.5f;  return true;
        case SkCode::S4_K: unpack_s4k_sb_scalar(pl, q); half = 7.5f;  return true;
        case SkCode::S5_K: unpack_s5k_sb_scalar(pl, q); half = 15.5f; return true;
        case SkCode::S6_K: unpack_s6k_sb_scalar(pl, q); half = 31.5f; return true;
        default:           return false;
    }
}

void quantize_q8_1_g64_scalar(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
    const size_t nb = n / SUB_G;
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * SUB_G;
        float amax = 0.0f;
        for (int i = 0; i < SUB_G; ++i) {
            amax = std::max(amax, std::fabs(xb[i]));
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t sum = 0;
        for (int i = 0; i < SUB_G; ++i) {
            int v = static_cast<int>(std::nearbyintf(xb[i] * inv));
            v = std::clamp(v, -127, 127);
            out[b].qs[i] = static_cast<int8_t>(v);
            sum += v;
        }
        out[b].d = d;
        out[b].s = d * static_cast<float>(sum);
    }
}

void dequant_sk_row_scalar(const uint8_t* raw, SkCode code, float* out, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        float* dst = out + s * QK_S;

        if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
            alignas(64) int8_t q_buf[256];
            float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            const int8_t* q = nullptr;
            if (code == SkCode::S8_K) {
                q = reinterpret_cast<const int8_t*>(pl);
            } else if (code == SkCode::S1_5) {
                unpack_s15_sb(pl, q_buf);
                q = q_buf;
            } else {
                unpack_s125_sb(pl, q_buf, fine);
                q = q_buf;
            }
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                for (int i = 0; i < SUB_G; ++i) {
                    dst[g * SUB_G + i] = static_cast<float>(q[g * SUB_G + i]) * eff;
                }
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_scalar(code, pl, q, half)) return;
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                for (int i = 0; i < SUB_G; ++i) {
                    dst[g * SUB_G + i] = (static_cast<float>(q[g * SUB_G + i]) - half) * eff;
                }
            }
        }
    }
}

float dot_sk_q8_1_row_scalar(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    float total = 0.0f;
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        const BlockQ8_1_G64* xb = x + s * NUM_SUB;

        if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
            alignas(64) int8_t q_buf[256];
            float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            const int8_t* q = nullptr;
            if (code == SkCode::S8_K) {
                q = reinterpret_cast<const int8_t*>(pl);
            } else if (code == SkCode::S1_5) {
                unpack_s15_sb(pl, q_buf);
                q = q_buf;
            } else {
                unpack_s125_sb(pl, q_buf, fine);
                q = q_buf;
            }
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                const int32_t isum = dot_i8_i8_64_scalar(q + static_cast<std::ptrdiff_t>(g) * SUB_G, xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_scalar(code, pl, q, half)) return 0.0f;
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const int32_t isum = dot_u8_i8_64_scalar(q + static_cast<std::ptrdiff_t>(g) * SUB_G, xb[g].qs);
                total += eff * (xb[g].d * static_cast<float>(isum) - half * xb[g].s);
            }
        }
    }
    return total;
}

void gemm_sk_q8_1_rows_scalar(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs,
                              const BlockQ8_1_G64* const* x_ptrs, float* out, size_t nrows, size_t ncols, size_t m,
                              size_t r0, size_t r1, size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_sb = ncols / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t row_bytes = n_sb * sb_b;
    const size_t x_stride = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        const BlockQ8_1_G64* xt[16];
        for (size_t t = 0; t < m_tile; ++t) {
            xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * x_stride);
        }
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* row = weights + r * row_bytes;
            if (m_tile == 1) {
                out[t0 * ld + (r - r0)] = dot_sk_q8_1_row_scalar(row, code, xt[0], ncols);
                continue;
            }
            float acc[16]{};
            for (size_t s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q_buf[256];
                    float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    const int8_t* q = nullptr;
                    if (code == SkCode::S8_K) {
                        q = reinterpret_cast<const int8_t*>(pl);
                    } else if (code == SkCode::S1_5) {
                        unpack_s15_sb(pl, q_buf);
                        q = q_buf;
                    } else {
                        unpack_s125_sb(pl, q_buf, fine);
                        q = q_buf;
                    }
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            acc[t] += eff * xb.d * static_cast<float>(
                                dot_i8_i8_64_scalar(q + static_cast<std::ptrdiff_t>(g) * SUB_G, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_scalar(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            const int32_t isum = dot_u8_i8_64_scalar(q + static_cast<std::ptrdiff_t>(g) * SUB_G, xb.qs);
                            acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            for (size_t t = 0; t < m_tile; ++t) out[(t0 + t) * ld + (r - r0)] = acc[t];
        }
    }
}

void gemm_paired2_sk_q8_1_rows_scalar(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out,
                                      size_t nrows, size_t ncols, size_t m, size_t p0, size_t p1,
                                      size_t out_stride) noexcept {
    const size_t n_pairs = nrows / 2;
    p1 = std::min(p1, n_pairs);
    if (m == 0 || p0 >= p1 || ncols == 0) return;
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t pair_bytes = sb_per_pair * sb_b;
    const size_t sub_per_row = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (2u * (p1 - p0));

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t p = p0; p < p1; ++p) {
            const uint8_t* pr = weights + p * pair_bytes;
            float acc0[16]{};
            float acc1[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < sb_per_pair; ++s) {
                const uint8_t* blk = pr + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q_buf[256];
                    float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    const int8_t* q = nullptr;
                    if (code == SkCode::S8_K) {
                        q = reinterpret_cast<const int8_t*>(pl);
                    } else if (code == SkCode::S1_5) {
                        unpack_s15_sb(pl, q_buf);
                        q = q_buf;
                    } else {
                        unpack_s125_sb(pl, q_buf, fine);
                        q = q_buf;
                    }
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            dst_acc[t] += eff * xb.d * static_cast<float>(
                                dot_i8_i8_64_scalar(q + static_cast<std::ptrdiff_t>(g) * SUB_G, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_scalar(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const int32_t isum = dot_u8_i8_64_scalar(q + static_cast<std::ptrdiff_t>(g) * SUB_G, xb.qs);
                            dst_acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            const size_t out_col = 2u * (p - p0);
            for (size_t t = 0; t < m_tile; ++t) {
                out[(t0 + t) * ld + out_col] = acc0[t];
                out[(t0 + t) * ld + out_col + 1] = acc1[t];
            }
        }
    }
}

void dequant_sf4_row_scalar(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale, float* out,
                            size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
#if defined(STRATA_SK_NEON_DOTPROD)
    const int8x16_t lut = vld1q_s8(kE2M1Lut2xI8);
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t b = 0; b < n_blk; ++b) {
        const float32x4_t sc = vdupq_n_f32(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const uint8x8_t raw = vld1_u8(packed_e2m1 + b * 8);
        const uint8x8_t lo = vand_u8(raw, mask0f);
        const uint8x8_t hi = vshr_n_u8(raw, 4);
        const uint8x8x2_t zp = vzip_u8(lo, hi);
        const uint8x16_t idx = vcombine_u8(zp.val[0], zp.val[1]);
        const int8x16_t w2x = vqtbl1q_s8(lut, idx);
        const int16x8_t wlo = vmovl_s8(vget_low_s8(w2x));
        const int16x8_t whi = vmovl_s8(vget_high_s8(w2x));
        float* dst = out + b * 16;
        vst1q_f32(dst + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  sc));
        vst1q_f32(dst + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), sc));
        vst1q_f32(dst + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  sc));
        vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), sc));
    }
#else
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = kE4M3Lut.v[scales_e4m3[b]] * outer_scale;
        const uint8_t* p = packed_e2m1 + b * 8;
        float* dst = out + b * 16;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            dst[2 * j]     = kE2M1Lut[byte & 0x0F] * sc;
            dst[2 * j + 1] = kE2M1Lut[byte >> 4] * sc;
        }
    }
#endif
}

float dot_sf4_f32_row_scalar(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale, const float* x,
                             size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
#if defined(STRATA_SK_NEON_DOTPROD)
    const int8x16_t lut = vld1q_s8(kE2M1Lut2xI8);
    const uint8x8_t mask0f = vdup_n_u8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (size_t b = 0; b < n_blk; ++b) {
        const float32x4_t sc = vdupq_n_f32(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const uint8x8_t raw = vld1_u8(packed_e2m1 + b * 8);
        const uint8x8_t lo = vand_u8(raw, mask0f);
        const uint8x8_t hi = vshr_n_u8(raw, 4);
        const uint8x8x2_t zp = vzip_u8(lo, hi);
        const uint8x16_t idx = vcombine_u8(zp.val[0], zp.val[1]);
        const int8x16_t w2x = vqtbl1q_s8(lut, idx);
        const int16x8_t wlo = vmovl_s8(vget_low_s8(w2x));
        const int16x8_t whi = vmovl_s8(vget_high_s8(w2x));
        const float* xb = x + b * 16;
        acc0 = vfmaq_f32(acc0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wlo))),  sc), vld1q_f32(xb + 0));
        acc1 = vfmaq_f32(acc1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wlo))), sc), vld1q_f32(xb + 4));
        acc0 = vfmaq_f32(acc0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(whi))),  sc), vld1q_f32(xb + 8));
        acc1 = vfmaq_f32(acc1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(whi))), sc), vld1q_f32(xb + 12));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float total = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = kE4M3Lut.v[scales_e4m3[b]] * outer_scale;
        const uint8_t* p = packed_e2m1 + b * 8;
        const float* xb = x + b * 16;
        float acc = 0.0f;
        for (size_t j = 0; j < 8; ++j) {
            const uint8_t byte = p[j];
            acc += kE2M1Lut[byte & 0x0F] * xb[2 * j] + kE2M1Lut[byte >> 4] * xb[2 * j + 1];
        }
        total += acc * sc;
    }
    return total;
#endif
}

void gemm_sf4_f32_rows_scalar(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale,
                              const float* xs, const float* const* x_ptrs, float* out, size_t nrows, size_t ncols,
                              size_t m, size_t r0, size_t r1, size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_blk = ncols / 16;
    const size_t pack_stride = ncols / 2;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    if (m == 1) {
        const float* xp = (x_ptrs != nullptr) ? x_ptrs[0] : xs;
        for (size_t r = r0; r < r1; ++r) {
            out[r - r0] = dot_sf4_f32_row_scalar(packed_e2m1 + r * pack_stride, scales_e4m3 + r * n_blk,
                                                 outer_scale, xp, ncols);
        }
        return;
    }
    for (size_t t0 = 0; t0 < m; t0 += 8) {
        const size_t mt = std::min<size_t>(8, m - t0);
        const float* xt[8];
        for (size_t t = 0; t < mt; ++t) xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * ncols);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* pr = packed_e2m1 + r * pack_stride;
            const uint8_t* sr = scales_e4m3 + r * n_blk;
            float acc[8]{};
            for (size_t b = 0; b < n_blk; ++b) {
                const float sc = kE4M3Lut.v[sr[b]] * outer_scale;
                const uint8_t* p = pr + b * 8;
                float wf[16];
                for (size_t j = 0; j < 8; ++j) {
                    const uint8_t byte = p[j];
                    wf[2 * j]     = kE2M1Lut[byte & 0x0F] * sc;
                    wf[2 * j + 1] = kE2M1Lut[byte >> 4] * sc;
                }
                const size_t col = b * 16;
                for (size_t t = 0; t < mt; ++t) {
                    const float* xb = xt[t] + col;
                    float s = 0.0f;
                    for (int j = 0; j < 16; ++j) s += wf[j] * xb[j];
                    acc[t] += s;
                }
            }
            for (size_t t = 0; t < mt; ++t) out[(t0 + t) * ld + (r - r0)] = acc[t];
        }
    }
}

void dequant_mx8_row_scalar(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, float* out,
                            size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* w = weights_e4m3 + b * 32;
        float* dst = out + b * 32;
        for (int j = 0; j < 32; ++j) {
            dst[j] = kE4M3Lut.v[w[j]] * sc;
        }
    }
}

float dot_mx8_f32_row_scalar(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* x,
                             size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    float total = 0.0f;
    for (size_t b = 0; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(scales_ue8m0[b]);
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int j = 0; j < 32; j += 4) {
            acc0 += kE4M3Lut.v[w[j + 0]] * xb[j + 0];
            acc1 += kE4M3Lut.v[w[j + 1]] * xb[j + 1];
            acc2 += kE4M3Lut.v[w[j + 2]] * xb[j + 2];
            acc3 += kE4M3Lut.v[w[j + 3]] * xb[j + 3];
        }
        total += ((acc0 + acc1) + (acc2 + acc3)) * sc;
    }
    return total;
}

void gemm_mx8_f32_rows_scalar(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* xs,
                              const float* const* x_ptrs, float* out, size_t nrows, size_t ncols, size_t m, size_t r0,
                              size_t r1, size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_blk = ncols / 32;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    if (m == 1) {
        const float* xp = (x_ptrs != nullptr) ? x_ptrs[0] : xs;
        for (size_t r = r0; r < r1; ++r) {
            out[r - r0] = dot_mx8_f32_row_scalar(weights_e4m3 + r * ncols, scales_ue8m0 + r * n_blk, xp, ncols);
        }
        return;
    }
    for (size_t t0 = 0; t0 < m; t0 += 8) {
        const size_t mt = std::min<size_t>(8, m - t0);
        const float* xt[8];
        for (size_t t = 0; t < mt; ++t) xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * ncols);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* wr = weights_e4m3 + r * ncols;
            const uint8_t* sr = scales_ue8m0 + r * n_blk;
            float acc[8]{};
            for (size_t b = 0; b < n_blk; ++b) {
                const float sc = ue8m0_to_f32(sr[b]);
                const uint8_t* w = wr + b * 32;
                float wf[32];
                for (int j = 0; j < 32; ++j) wf[j] = kE4M3Lut.v[w[j]] * sc;
                const size_t col = b * 32;
                for (size_t t = 0; t < mt; ++t) {
                    const float* xb = xt[t] + col;
                    float s = 0.0f;
                    for (int j = 0; j < 32; ++j) s += wf[j] * xb[j];
                    acc[t] += s;
                }
            }
            for (size_t t = 0; t < mt; ++t) out[(t0 + t) * ld + (r - r0)] = acc[t];
        }
    }
}

inline float situ_scalar_one(float g, float u, float beta, float linear_beta) noexcept {
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float ga = beta * std::tanh(std::clamp(g / beta, -15.0f, 15.0f)) * sig;
    const float ua = linear_beta * std::tanh(std::clamp(u / linear_beta, -15.0f, 15.0f));
    return ga * ua;
}

void situ_invsq_interleaved_scalar(const float* gu, const float* inv_sq, float* out, size_t n, float beta,
                                   float linear_beta) noexcept {
    if (inv_sq != nullptr) {
        for (size_t r = 0; r < n; ++r) {
            out[r] = situ_scalar_one(gu[2 * r], gu[2 * r + 1], beta, linear_beta) * inv_sq[r];
        }
    } else {
        for (size_t r = 0; r < n; ++r) {
            out[r] = situ_scalar_one(gu[2 * r], gu[2 * r + 1], beta, linear_beta);
        }
    }
}

void scale_f32_inplace_scalar(float* dst, size_t n, float scale) noexcept {
    for (size_t i = 0; i < n; ++i) dst[i] *= scale;
}

// =========================================================================
// x86-64 AVX2 (target("avx2,fma,f16c")) and AVX-VNNI (target("...avxvnni"))
// =========================================================================

#if defined(STRATA_SK_X86_SIMD)

STRATA_SK_AVX2_FN inline float fp16_to_fp32_avx2(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

STRATA_SK_AVX2_FN inline int32_t hsum_i32_256(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

STRATA_SK_AVX2_FN inline float hsum_f32_256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

STRATA_SK_AVX2_FN inline float hmax_f32_256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

STRATA_SK_AVX2_FN inline int32_t dot_u8_i8_64_vec_avx2(__m256i w0, __m256i w1, const int8_t* x) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    const __m256i p0 = _mm256_maddubs_epi16(w0, x0);
    const __m256i p1 = _mm256_maddubs_epi16(w1, x1);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i s = _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
    return hsum_i32_256(s);
}

// Signed int8 x int8 via |w| (u8 in 0..128) and sign(x, w) (s8 in -127..127); exact with zero int16 saturation
// because 128 * 127 + 128 * 127 = 32512 <= 32767 for all BlockQ8_1_G64 activations (clamped to [-127, 127]).
STRATA_SK_AVX2_FN inline int32_t dot_i8_i8_64_vec_avx2(__m256i w0, __m256i w1, __m256i aw0, __m256i aw1,
                                                       const int8_t* x) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    const __m256i sx0 = _mm256_sign_epi8(x0, w0);
    const __m256i sx1 = _mm256_sign_epi8(x1, w1);
    const __m256i p0 = _mm256_maddubs_epi16(aw0, sx0);
    const __m256i p1 = _mm256_maddubs_epi16(aw1, sx1);
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i s = _mm256_add_epi32(_mm256_madd_epi16(p0, ones), _mm256_madd_epi16(p1, ones));
    return hsum_i32_256(s);
}

STRATA_SK_AVX2_FN inline void unpack_s2k_sb_avx2(const uint8_t* pl, uint8_t q[256]) noexcept {
    const __m256i m3 = _mm256_set1_epi32(0x03);
    for (size_t c = 0; c < 8; ++c) {
        const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + c * 8));
        const __m256i w = _mm256_cvtepu8_epi32(b8);
        const __m256i q0 = _mm256_and_si256(w, m3);
        const __m256i q1 = _mm256_and_si256(_mm256_srli_epi32(w, 2), m3);
        const __m256i q2 = _mm256_and_si256(_mm256_srli_epi32(w, 4), m3);
        const __m256i q3 = _mm256_srli_epi32(w, 6);
        const __m256i packed = _mm256_or_si256(
            _mm256_or_si256(q0, _mm256_slli_epi32(q1, 8)),
            _mm256_or_si256(_mm256_slli_epi32(q2, 16), _mm256_slli_epi32(q3, 24)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 32), packed);
    }
}

STRATA_SK_AVX2_FN inline void unpack_s3k_sb_avx2(const uint8_t* pl, uint8_t q[256]) noexcept {
    const uint8_t* p_hi = pl + 64;
    const __m256i m3 = _mm256_set1_epi32(0x03);
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i bit4 = _mm256_set1_epi8(4);
    for (size_t c = 0; c < 8; ++c) {
        const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + c * 8));
        const __m256i w = _mm256_cvtepu8_epi32(b8);
        const __m256i q0 = _mm256_and_si256(w, m3);
        const __m256i q1 = _mm256_and_si256(_mm256_srli_epi32(w, 2), m3);
        const __m256i q2 = _mm256_and_si256(_mm256_srli_epi32(w, 4), m3);
        const __m256i q3 = _mm256_srli_epi32(w, 6);
        const __m256i lo = _mm256_or_si256(
            _mm256_or_si256(q0, _mm256_slli_epi32(q1, 8)),
            _mm256_or_si256(_mm256_slli_epi32(q2, 16), _mm256_slli_epi32(q3, 24)));
        uint32_t m32 = 0;
        std::memcpy(&m32, p_hi + c * 4, 4);
        __m256i v = _mm256_set1_epi32(static_cast<int>(m32));
        v = _mm256_shuffle_epi8(v, shuf);
        v = _mm256_cmpeq_epi8(_mm256_and_si256(v, bit_mask), bit_mask);
        const __m256i hi = _mm256_and_si256(v, bit4);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 32), _mm256_or_si256(lo, hi));
    }
}

STRATA_SK_AVX2_FN inline void unpack_s4k_sb_avx2(const uint8_t* pl, uint8_t q[256]) noexcept {
    const __m256i m0f = _mm256_set1_epi16(0x000F);
    for (size_t c = 0; c < 8; ++c) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + c * 16));
        const __m256i w = _mm256_cvtepu8_epi16(b16);
        const __m256i q0 = _mm256_and_si256(w, m0f);
        const __m256i q1 = _mm256_slli_epi16(_mm256_srli_epi16(w, 4), 8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 32), _mm256_or_si256(q0, q1));
    }
}

STRATA_SK_AVX2_FN inline void unpack_s5k_sb_avx2(const uint8_t* pl, uint8_t q[256]) noexcept {
    const uint8_t* p_hi = pl + 128;
    const __m256i m0f = _mm256_set1_epi16(0x000F);
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i bit16 = _mm256_set1_epi8(16);
    for (size_t c = 0; c < 8; ++c) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + c * 16));
        const __m256i w = _mm256_cvtepu8_epi16(b16);
        const __m256i lo = _mm256_or_si256(_mm256_and_si256(w, m0f),
                                           _mm256_slli_epi16(_mm256_srli_epi16(w, 4), 8));
        uint32_t m32 = 0;
        std::memcpy(&m32, p_hi + c * 4, 4);
        __m256i v = _mm256_set1_epi32(static_cast<int>(m32));
        v = _mm256_shuffle_epi8(v, shuf);
        v = _mm256_cmpeq_epi8(_mm256_and_si256(v, bit_mask), bit_mask);
        const __m256i hi = _mm256_and_si256(v, bit16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 32), _mm256_or_si256(lo, hi));
    }
}

STRATA_SK_AVX2_FN inline void unpack_s6k_sb_avx2(const uint8_t* pl, uint8_t q[256]) noexcept {
    const uint8_t* p_hi = pl + 128;
    const __m256i m0f = _mm256_set1_epi16(0x000F);
    const __m256i m3 = _mm256_set1_epi32(0x03);
    for (size_t c = 0; c < 8; ++c) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + c * 16));
        const __m256i w = _mm256_cvtepu8_epi16(b16);
        const __m256i lo = _mm256_or_si256(_mm256_and_si256(w, m0f),
                                           _mm256_slli_epi16(_mm256_srli_epi16(w, 4), 8));
        const __m128i h8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p_hi + c * 8));
        const __m256i hw = _mm256_cvtepu8_epi32(h8);
        const __m256i h0 = _mm256_slli_epi32(_mm256_and_si256(hw, m3), 4);
        const __m256i h1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hw, 2), m3), 12);
        const __m256i h2 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(hw, 4), m3), 20);
        const __m256i h3 = _mm256_slli_epi32(_mm256_srli_epi32(hw, 6), 28);
        const __m256i vh = _mm256_or_si256(_mm256_or_si256(h0, h1), _mm256_or_si256(h2, h3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + c * 32), _mm256_or_si256(lo, vh));
    }
}

STRATA_SK_AVX2_FN inline bool unpack_u8_sb_avx2(SkCode code, const uint8_t* pl, uint8_t q[256], float& half) noexcept {
    switch (code) {
        case SkCode::S2_K: unpack_s2k_sb_avx2(pl, q); half = 1.5f;  return true;
        case SkCode::S3_K: unpack_s3k_sb_avx2(pl, q); half = 3.5f;  return true;
        case SkCode::S4_K: unpack_s4k_sb_avx2(pl, q); half = 7.5f;  return true;
        case SkCode::S5_K: unpack_s5k_sb_avx2(pl, q); half = 15.5f; return true;
        case SkCode::S6_K: unpack_s6k_sb_avx2(pl, q); half = 31.5f; return true;
        default:           return false;
    }
}

// Convert 8 F8_E4M3FN bytes (in low 64 bits of b8) to 8 IEEE-754 FP32 values, bit-exact with kE4M3Lut.
STRATA_SK_AVX2_FN inline __m256 e4m3_to_f32_8_avx2(__m128i b8) noexcept {
    const __m256i u = _mm256_cvtepu8_epi32(b8);
    const __m256i sign = _mm256_and_si256(_mm256_slli_epi32(u, 24),
                                          _mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256i a = _mm256_and_si256(u, _mm256_set1_epi32(0x7F));
    const __m256i is_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), a);
    const __m256i is_nan = _mm256_cmpeq_epi32(a, _mm256_set1_epi32(0x7F));
    const __m256 norm = _mm256_castsi256_ps(
        _mm256_add_epi32(_mm256_slli_epi32(a, 20), _mm256_set1_epi32(120 << 23)));
    const __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(1.0f / 512.0f));
    const __m256 mag = _mm256_blendv_ps(norm, sub, _mm256_castsi256_ps(is_sub));
    const __m256i mag_i = _mm256_andnot_si256(is_nan, _mm256_castps_si256(mag));
    return _mm256_castsi256_ps(_mm256_or_si256(mag_i, sign));
}

STRATA_SK_AVX2_FN inline __m256i quant8_avx2(__m256 v, __m256 vinv, __m256i vmin, __m256i vmax) noexcept {
    const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(v, vinv));
    return _mm256_max_epi32(_mm256_min_epi32(q, vmax), vmin);
}

STRATA_SK_AVX2_FN inline __m256i pack32_i32_to_i8_avx2(__m256i a, __m256i b, __m256i c, __m256i d_vec) noexcept {
    const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
    const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(c, d_vec), 0xD8);
    return _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
}

STRATA_SK_AVX2_FN void quantize_q8_1_g64_avx2(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
    const size_t nb = n / SUB_G;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * SUB_G;
        const __m256 x0 = _mm256_loadu_ps(xb + 0);
        const __m256 x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16);
        const __m256 x3 = _mm256_loadu_ps(xb + 24);
        const __m256 x4 = _mm256_loadu_ps(xb + 32);
        const __m256 x5 = _mm256_loadu_ps(xb + 40);
        const __m256 x6 = _mm256_loadu_ps(xb + 48);
        const __m256 x7 = _mm256_loadu_ps(xb + 56);
        __m256 mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), vzero);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x1), mv);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), mv);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x3), mv);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x4), mv);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x5), mv);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x6), mv);
        mv = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x7), mv);
        const float amax = hmax_f32_256(mv);
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256i q0 = quant8_avx2(x0, vinv, vmin, vmax);
        const __m256i q1 = quant8_avx2(x1, vinv, vmin, vmax);
        const __m256i q2 = quant8_avx2(x2, vinv, vmin, vmax);
        const __m256i q3 = quant8_avx2(x3, vinv, vmin, vmax);
        const __m256i q4 = quant8_avx2(x4, vinv, vmin, vmax);
        const __m256i q5 = quant8_avx2(x5, vinv, vmin, vmax);
        const __m256i q6 = quant8_avx2(x6, vinv, vmin, vmax);
        const __m256i q7 = quant8_avx2(x7, vinv, vmin, vmax);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs + 0), pack32_i32_to_i8_avx2(q0, q1, q2, q3));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[b].qs + 32), pack32_i32_to_i8_avx2(q4, q5, q6, q7));
        const __m256i s03 = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
        const __m256i s47 = _mm256_add_epi32(_mm256_add_epi32(q4, q5), _mm256_add_epi32(q6, q7));
        const int32_t sum = hsum_i32_256(_mm256_add_epi32(s03, s47));
        out[b].d = d;
        out[b].s = d * static_cast<float>(sum);
    }
}

STRATA_SK_AVX2_FN void dequant_sk_row_avx2(const uint8_t* raw, SkCode code, float* out, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32_avx2(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        float* dst = out + s * QK_S;

        if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
            alignas(64) int8_t q_buf[256];
            float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            const int8_t* q = nullptr;
            if (code == SkCode::S8_K) {
                q = reinterpret_cast<const int8_t*>(pl);
            } else if (code == SkCode::S1_5) {
                unpack_s15_sb(pl, q_buf);
                q = q_buf;
            } else {
                unpack_s125_sb(pl, q_buf, fine);
                q = q_buf;
            }
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                const __m256 veff = _mm256_set1_ps(eff);
                const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                float* dg = dst + static_cast<std::ptrdiff_t>(g) * SUB_G;
                for (int i = 0; i < SUB_G; i += 8) {
                    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qg + i));
                    const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                    _mm256_storeu_ps(dg + i, _mm256_mul_ps(wf, veff));
                }
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_avx2(code, pl, q, half)) return;
            const __m256 vhalf = _mm256_set1_ps(half);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const __m256 veff = _mm256_set1_ps(eff);
                const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                float* dg = dst + static_cast<std::ptrdiff_t>(g) * SUB_G;
                for (int i = 0; i < SUB_G; i += 8) {
                    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qg + i));
                    const __m256 wf = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8)), vhalf);
                    _mm256_storeu_ps(dg + i, _mm256_mul_ps(wf, veff));
                }
            }
        }
    }
}

STRATA_SK_AVX2_FN float dot_sk_q8_1_row_avx2(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x,
                                             size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    float total = 0.0f;
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32_avx2(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        const BlockQ8_1_G64* xb = x + s * NUM_SUB;

        if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
            alignas(64) int8_t q_buf[256];
            float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            const int8_t* q = nullptr;
            if (code == SkCode::S8_K) {
                q = reinterpret_cast<const int8_t*>(pl);
            } else if (code == SkCode::S1_5) {
                unpack_s15_sb(pl, q_buf);
                q = q_buf;
            } else {
                unpack_s125_sb(pl, q_buf, fine);
                q = q_buf;
            }
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                const int32_t isum = dot_i8_i8_64_vec_avx2(w0, w1, _mm256_abs_epi8(w0), _mm256_abs_epi8(w1), xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_avx2(code, pl, q, half)) return 0.0f;
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                const int32_t isum = dot_u8_i8_64_vec_avx2(w0, w1, xb[g].qs);
                total += eff * (xb[g].d * static_cast<float>(isum) - half * xb[g].s);
            }
        }
    }
    return total;
}

STRATA_SK_AVX2_FN void gemm_sk_q8_1_rows_avx2(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs,
                                              const BlockQ8_1_G64* const* x_ptrs, float* out, size_t nrows,
                                              size_t ncols, size_t m, size_t r0, size_t r1,
                                              size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_sb = ncols / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t row_bytes = n_sb * sb_b;
    const size_t x_stride = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        const BlockQ8_1_G64* xt[16];
        for (size_t t = 0; t < m_tile; ++t) {
            xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * x_stride);
        }
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* row = weights + r * row_bytes;
            if (m_tile == 1) {
                out[t0 * ld + (r - r0)] = dot_sk_q8_1_row_avx2(row, code, xt[0], ncols);
                continue;
            }
            float acc[16]{};
            for (size_t s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32_avx2(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q_buf[256];
                    float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    const int8_t* q = nullptr;
                    if (code == SkCode::S8_K) {
                        q = reinterpret_cast<const int8_t*>(pl);
                    } else if (code == SkCode::S1_5) {
                        unpack_s15_sb(pl, q_buf);
                        q = q_buf;
                    } else {
                        unpack_s125_sb(pl, q_buf, fine);
                        q = q_buf;
                    }
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        const __m256i aw0 = _mm256_abs_epi8(w0);
                        const __m256i aw1 = _mm256_abs_epi8(w1);
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64_vec_avx2(w0, w1, aw0, aw1, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_avx2(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            const int32_t isum = dot_u8_i8_64_vec_avx2(w0, w1, xb.qs);
                            acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            for (size_t t = 0; t < m_tile; ++t) out[(t0 + t) * ld + (r - r0)] = acc[t];
        }
    }
}

STRATA_SK_AVX2_FN void gemm_paired2_sk_q8_1_rows_avx2(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs,
                                                      float* out, size_t nrows, size_t ncols, size_t m, size_t p0,
                                                      size_t p1, size_t out_stride) noexcept {
    const size_t n_pairs = nrows / 2;
    p1 = std::min(p1, n_pairs);
    if (m == 0 || p0 >= p1 || ncols == 0) return;
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t pair_bytes = sb_per_pair * sb_b;
    const size_t sub_per_row = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (2u * (p1 - p0));

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t p = p0; p < p1; ++p) {
            const uint8_t* pr = weights + p * pair_bytes;
            float acc0[16]{};
            float acc1[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < sb_per_pair; ++s) {
                const uint8_t* blk = pr + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32_avx2(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q_buf[256];
                    float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    const int8_t* q = nullptr;
                    if (code == SkCode::S8_K) {
                        q = reinterpret_cast<const int8_t*>(pl);
                    } else if (code == SkCode::S1_5) {
                        unpack_s15_sb(pl, q_buf);
                        q = q_buf;
                    } else {
                        unpack_s125_sb(pl, q_buf, fine);
                        q = q_buf;
                    }
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        const __m256i aw0 = _mm256_abs_epi8(w0);
                        const __m256i aw1 = _mm256_abs_epi8(w1);
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            dst_acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64_vec_avx2(w0, w1, aw0, aw1, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_avx2(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const int32_t isum = dot_u8_i8_64_vec_avx2(w0, w1, xb.qs);
                            dst_acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            const size_t out_col = 2u * (p - p0);
            for (size_t t = 0; t < m_tile; ++t) {
                out[(t0 + t) * ld + out_col] = acc0[t];
                out[(t0 + t) * ld + out_col + 1] = acc1[t];
            }
        }
    }
}

STRATA_SK_AVX2_FN void dequant_sf4_row_avx2(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale,
                                            float* out, size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    size_t b = 0;
    for (; b + 1 < n_blk; b += 2) {
        const __m256 sc0 = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m256 sc1 = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b + 1]] * half_outer);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        const __m128i w2x1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
        float* dst = out + b * 16;
        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x0)), sc0));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x0, 8))), sc0));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x1)), sc1));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x1, 8))), sc1));
    }
    for (; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        _mm256_storeu_ps(out + b * 16,     _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x)), sc));
        _mm256_storeu_ps(out + b * 16 + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8))), sc));
    }
}

STRATA_SK_AVX2_FN float dot_sf4_f32_row_avx2(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale,
                                             const float* x, size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    __m256 vacc2 = _mm256_setzero_ps();
    __m256 vacc3 = _mm256_setzero_ps();
    size_t b = 0;
    for (; b + 1 < n_blk; b += 2) {
        const __m256 sc0 = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m256 sc1 = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b + 1]] * half_outer);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        const __m128i w2x1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x0)), sc0);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x0, 8))), sc0);
        const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x1)), sc1);
        const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x1, 8))), sc1);
        const float* xb = x + b * 16;
        vacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), vacc0);
        vacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), vacc1);
        vacc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), vacc2);
        vacc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), vacc3);
    }
    for (; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x)), sc);
        const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8))), sc);
        const float* xb = x + b * 16;
        vacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), vacc0);
        vacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), vacc1);
    }
    return hsum_f32_256(_mm256_add_ps(_mm256_add_ps(vacc0, vacc1), _mm256_add_ps(vacc2, vacc3)));
}

STRATA_SK_AVX2_FN void gemm_sf4_f32_rows_avx2(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale,
                                              const float* xs, const float* const* x_ptrs, float* out, size_t nrows,
                                              size_t ncols, size_t m, size_t r0, size_t r1,
                                              size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_blk = ncols / 16;
    const size_t pack_stride = ncols / 2;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    if (m == 1) {
        const float* xp = (x_ptrs != nullptr) ? x_ptrs[0] : xs;
        for (size_t r = r0; r < r1; ++r) {
            out[r - r0] = dot_sf4_f32_row_avx2(packed_e2m1 + r * pack_stride, scales_e4m3 + r * n_blk,
                                               outer_scale, xp, ncols);
        }
        return;
    }
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t t0 = 0; t0 < m; t0 += 8) {
        const size_t mt = std::min<size_t>(8, m - t0);
        const float* xt[8];
        for (size_t t = 0; t < mt; ++t) xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * ncols);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* pr = packed_e2m1 + r * pack_stride;
            const uint8_t* sr = scales_e4m3 + r * n_blk;
            if (mt == 1) {
                out[t0 * ld + (r - r0)] = dot_sf4_f32_row_avx2(pr, sr, outer_scale, xt[0], ncols);
                continue;
            }
            __m256 acc[8];
            for (size_t t = 0; t < mt; ++t) acc[t] = _mm256_setzero_ps();
            for (size_t b = 0; b < n_blk; ++b) {
                const __m256 sc = _mm256_set1_ps(kE4M3Lut.v[sr[b]] * half_outer);
                const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pr + b * 8));
                const __m128i lo = _mm_and_si128(raw, mask0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                const __m128i w2x = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
                const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w2x)), sc);
                const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(w2x, 8))), sc);
                const size_t col = b * 16;
                for (size_t t = 0; t < mt; ++t) {
                    const float* xb = xt[t] + col;
                    acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), acc[t]);
                }
            }
            for (size_t t = 0; t < mt; ++t) out[(t0 + t) * ld + (r - r0)] = hsum_f32_256(acc[t]);
        }
    }
}

STRATA_SK_AVX2_FN void dequant_mx8_row_avx2(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, float* out,
                                            size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* w = weights_e4m3 + b * 32;
        float* dst = out + b * 32;
        const __m256 w0 = e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 0)));
        const __m256 w1 = e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 8)));
        const __m256 w2 = e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 16)));
        const __m256 w3 = e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 24)));
        _mm256_storeu_ps(dst + 0,  _mm256_mul_ps(w0, sc));
        _mm256_storeu_ps(dst + 8,  _mm256_mul_ps(w1, sc));
        _mm256_storeu_ps(dst + 16, _mm256_mul_ps(w2, sc));
        _mm256_storeu_ps(dst + 24, _mm256_mul_ps(w3, sc));
    }
}

STRATA_SK_AVX2_FN float dot_mx8_f32_row_avx2(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* x,
                                             size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    __m256 vacc2 = _mm256_setzero_ps();
    __m256 vacc3 = _mm256_setzero_ps();
    for (size_t b = 0; b < n_blk; ++b) {
        const __m256 sc = _mm256_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        const __m256 w0 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 0))), sc);
        const __m256 w1 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 8))), sc);
        const __m256 w2 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 16))), sc);
        const __m256 w3 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 24))), sc);
        vacc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), vacc0);
        vacc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), vacc1);
        vacc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), vacc2);
        vacc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), vacc3);
    }
    return hsum_f32_256(_mm256_add_ps(_mm256_add_ps(vacc0, vacc1), _mm256_add_ps(vacc2, vacc3)));
}

STRATA_SK_AVX2_FN void gemm_mx8_f32_rows_avx2(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0,
                                              const float* xs, const float* const* x_ptrs, float* out, size_t nrows,
                                              size_t ncols, size_t m, size_t r0, size_t r1,
                                              size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_blk = ncols / 32;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    if (m == 1) {
        const float* xp = (x_ptrs != nullptr) ? x_ptrs[0] : xs;
        for (size_t r = r0; r < r1; ++r) {
            out[r - r0] = dot_mx8_f32_row_avx2(weights_e4m3 + r * ncols, scales_ue8m0 + r * n_blk, xp, ncols);
        }
        return;
    }
    for (size_t t0 = 0; t0 < m; t0 += 8) {
        const size_t mt = std::min<size_t>(8, m - t0);
        const float* xt[8];
        for (size_t t = 0; t < mt; ++t) xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * ncols);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* wr = weights_e4m3 + r * ncols;
            const uint8_t* sr = scales_ue8m0 + r * n_blk;
            if (mt == 1) {
                out[t0 * ld + (r - r0)] = dot_mx8_f32_row_avx2(wr, sr, xt[0], ncols);
                continue;
            }
            __m256 acc[8];
            for (size_t t = 0; t < mt; ++t) acc[t] = _mm256_setzero_ps();
            for (size_t b = 0; b < n_blk; ++b) {
                const __m256 sc = _mm256_set1_ps(ue8m0_to_f32(sr[b]));
                const uint8_t* wb = wr + b * 32;
                const __m256 w0 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 0))), sc);
                const __m256 w1 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 8))), sc);
                const __m256 w2 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 16))), sc);
                const __m256 w3 = _mm256_mul_ps(e4m3_to_f32_8_avx2(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wb + 24))), sc);
                const size_t col = b * 32;
                for (size_t t = 0; t < mt; ++t) {
                    const float* xb = xt[t] + col;
                    acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), acc[t]);
                    acc[t] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), acc[t]);
                }
            }
            for (size_t t = 0; t < mt; ++t) out[(t0 + t) * ld + (r - r0)] = hsum_f32_256(acc[t]);
        }
    }
}

STRATA_SK_AVX2_FN inline __m256 exp_f32_8_avx2(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-87.3f));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127));
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

STRATA_SK_AVX2_FN inline __m256 tanh_f32_8_avx2(__m256 z) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 sign = _mm256_and_ps(z, sign_mask);
    const __m256 a = _mm256_andnot_ps(sign_mask, z);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 e = exp_f32_8_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0f), a));
    const __m256 big = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    const __m256 a2 = _mm256_mul_ps(a, a);
    const __m256 poly = _mm256_fnmadd_ps(
        a2, _mm256_fnmadd_ps(a2, _mm256_set1_ps(2.0f / 15.0f), _mm256_set1_ps(1.0f / 3.0f)), one);
    const __m256 small = _mm256_mul_ps(a, poly);
    const __m256 use_small = _mm256_cmp_ps(a, _mm256_set1_ps(0.0625f), _CMP_LT_OQ);
    return _mm256_or_ps(_mm256_blendv_ps(big, small, use_small), sign);
}

STRATA_SK_AVX2_FN void situ_invsq_interleaved_avx2(const float* gu, const float* inv_sq, float* out, size_t n,
                                                   float beta, float linear_beta) noexcept {
    const __m256 vbeta = _mm256_set1_ps(beta);
    const __m256 vinv_beta = _mm256_set1_ps(1.0f / beta);
    const __m256 vlbeta = _mm256_set1_ps(linear_beta);
    const __m256 vinv_lbeta = _mm256_set1_ps(1.0f / linear_beta);
    const __m256 vlo = _mm256_set1_ps(-15.0f);
    const __m256 vhi = _mm256_set1_ps(15.0f);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 vneg = _mm256_set1_ps(-0.0f);

    size_t r = 0;
    for (; r + 8 <= n; r += 8) {
        const __m256 v0 = _mm256_loadu_ps(gu + 2 * r);
        const __m256 v1 = _mm256_loadu_ps(gu + 2 * r + 8);
        const __m256 g = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0x88)), 0xD8));
        const __m256 u = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(v0, v1, 0xDD)), 0xD8));
        const __m256 sig = _mm256_div_ps(vone, _mm256_add_ps(vone, exp_f32_8_avx2(_mm256_xor_ps(g, vneg))));
        const __m256 gz = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(g, vinv_beta), vhi), vlo);
        const __m256 uz = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(u, vinv_lbeta), vhi), vlo);
        const __m256 ga = _mm256_mul_ps(_mm256_mul_ps(vbeta, tanh_f32_8_avx2(gz)), sig);
        const __m256 ua = _mm256_mul_ps(vlbeta, tanh_f32_8_avx2(uz));
        __m256 y = _mm256_mul_ps(ga, ua);
        if (inv_sq != nullptr) y = _mm256_mul_ps(y, _mm256_loadu_ps(inv_sq + r));
        _mm256_storeu_ps(out + r, y);
    }
    for (; r < n; ++r) {
        const float v = situ_scalar_one(gu[2 * r], gu[2 * r + 1], beta, linear_beta);
        out[r] = (inv_sq != nullptr) ? (v * inv_sq[r]) : v;
    }
}

STRATA_SK_AVX2_FN void scale_f32_inplace_avx2(float* dst, size_t n, float scale) noexcept {
    const __m256 vs = _mm256_set1_ps(scale);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_ps(dst + i + 0,  _mm256_mul_ps(_mm256_loadu_ps(dst + i + 0), vs));
        _mm256_storeu_ps(dst + i + 8,  _mm256_mul_ps(_mm256_loadu_ps(dst + i + 8), vs));
        _mm256_storeu_ps(dst + i + 16, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 16), vs));
        _mm256_storeu_ps(dst + i + 24, _mm256_mul_ps(_mm256_loadu_ps(dst + i + 24), vs));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), vs));
    }
    for (; i < n; ++i) dst[i] *= scale;
}

#if STRATA_AVXVNNI

STRATA_SK_AVXVNNI_FN inline int32_t dot_u8_i8_64_vec_avxvnni(__m256i w0, __m256i w1, const int8_t* x) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    __m256i acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
    acc = _mm256_dpbusd_avx_epi32(acc, w1, x1);
    return hsum_i32_256(acc);
}

STRATA_SK_AVXVNNI_FN inline int32_t dot_i8_i8_64_vec_avxvnni(__m256i w0, __m256i w1, __m256i aw0, __m256i aw1,
                                                             const int8_t* x) noexcept {
    const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32));
    const __m256i sx0 = _mm256_sign_epi8(x0, w0);
    const __m256i sx1 = _mm256_sign_epi8(x1, w1);
    __m256i acc = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw0, sx0);
    acc = _mm256_dpbusd_avx_epi32(acc, aw1, sx1);
    return hsum_i32_256(acc);
}

STRATA_SK_AVXVNNI_FN float dot_sk_q8_1_row_avxvnni(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x,
                                                   size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    float total = 0.0f;
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32_avx2(d_bits);
        const uint8_t* u = blk + 2;
        const uint8_t* pl = blk + 6;
        const BlockQ8_1_G64* xb = x + s * NUM_SUB;

        if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
            alignas(64) int8_t q_buf[256];
            float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            const int8_t* q = nullptr;
            if (code == SkCode::S8_K) {
                q = reinterpret_cast<const int8_t*>(pl);
            } else if (code == SkCode::S1_5) {
                unpack_s15_sb(pl, q_buf);
                q = q_buf;
            } else {
                unpack_s125_sb(pl, q_buf, fine);
                q = q_buf;
            }
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                const int32_t isum = dot_i8_i8_64_vec_avxvnni(w0, w1, _mm256_abs_epi8(w0), _mm256_abs_epi8(w1),
                                                              xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_avx2(code, pl, q, half)) return 0.0f;
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                const int32_t isum = dot_u8_i8_64_vec_avxvnni(w0, w1, xb[g].qs);
                total += eff * (xb[g].d * static_cast<float>(isum) - half * xb[g].s);
            }
        }
    }
    return total;
}

STRATA_SK_AVXVNNI_FN void gemm_sk_q8_1_rows_avxvnni(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs,
                                                    const BlockQ8_1_G64* const* x_ptrs, float* out, size_t nrows,
                                                    size_t ncols, size_t m, size_t r0, size_t r1,
                                                    size_t out_stride) noexcept {
    r1 = std::min(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_sb = ncols / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t row_bytes = n_sb * sb_b;
    const size_t x_stride = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        const BlockQ8_1_G64* xt[16];
        for (size_t t = 0; t < m_tile; ++t) {
            xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * x_stride);
        }
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* row = weights + r * row_bytes;
            if (m_tile == 1) {
                out[t0 * ld + (r - r0)] = dot_sk_q8_1_row_avxvnni(row, code, xt[0], ncols);
                continue;
            }
            float acc[16]{};
            for (size_t s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32_avx2(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q_buf[256];
                    float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    const int8_t* q = nullptr;
                    if (code == SkCode::S8_K) {
                        q = reinterpret_cast<const int8_t*>(pl);
                    } else if (code == SkCode::S1_5) {
                        unpack_s15_sb(pl, q_buf);
                        q = q_buf;
                    } else {
                        unpack_s125_sb(pl, q_buf, fine);
                        q = q_buf;
                    }
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        const __m256i aw0 = _mm256_abs_epi8(w0);
                        const __m256i aw1 = _mm256_abs_epi8(w1);
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64_vec_avxvnni(w0, w1, aw0, aw1, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_avx2(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            const int32_t isum = dot_u8_i8_64_vec_avxvnni(w0, w1, xb.qs);
                            acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            for (size_t t = 0; t < m_tile; ++t) out[(t0 + t) * ld + (r - r0)] = acc[t];
        }
    }
}

STRATA_SK_AVXVNNI_FN void gemm_paired2_sk_q8_1_rows_avxvnni(const uint8_t* weights, SkCode code,
                                                            const BlockQ8_1_G64* xs, float* out, size_t nrows,
                                                            size_t ncols, size_t m, size_t p0, size_t p1,
                                                            size_t out_stride) noexcept {
    const size_t n_pairs = nrows / 2;
    p1 = std::min(p1, n_pairs);
    if (m == 0 || p0 >= p1 || ncols == 0) return;
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t pair_bytes = sb_per_pair * sb_b;
    const size_t sub_per_row = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (2u * (p1 - p0));

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = std::min<size_t>(16, m - t0);
        for (size_t p = p0; p < p1; ++p) {
            const uint8_t* pr = weights + p * pair_bytes;
            float acc0[16]{};
            float acc1[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < sb_per_pair; ++s) {
                const uint8_t* blk = pr + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32_avx2(d_bits);
                const uint8_t* u = blk + 2;
                const uint8_t* pl = blk + 6;

                if (code == SkCode::S8_K || code == SkCode::S1_5 || code == SkCode::S1_25) {
                    alignas(64) int8_t q_buf[256];
                    float fine[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                    const int8_t* q = nullptr;
                    if (code == SkCode::S8_K) {
                        q = reinterpret_cast<const int8_t*>(pl);
                    } else if (code == SkCode::S1_5) {
                        unpack_s15_sb(pl, q_buf);
                        q = q_buf;
                    } else {
                        unpack_s125_sb(pl, q_buf, fine);
                        q = q_buf;
                    }
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f) * fine[g];
                        const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        const __m256i aw0 = _mm256_abs_epi8(w0);
                        const __m256i aw1 = _mm256_abs_epi8(w1);
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            dst_acc[t] += eff * xb.d * static_cast<float>(
                                dot_i8_i8_64_vec_avxvnni(w0, w1, aw0, aw1, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_avx2(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg));
                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qg + 32));
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const int32_t isum = dot_u8_i8_64_vec_avxvnni(w0, w1, xb.qs);
                            dst_acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            const size_t out_col = 2u * (p - p0);
            for (size_t t = 0; t < m_tile; ++t) {
                out[(t0 + t) * ld + out_col] = acc0[t];
                out[(t0 + t) * ld + out_col + 1] = acc1[t];
            }
        }
    }
}

#endif  // STRATA_AVXVNNI
#endif  // STRATA_SK_X86_SIMD

SkIsa sk_isa() noexcept {
    static const SkIsa isa = []() noexcept -> SkIsa {
#if defined(__x86_64__) || defined(_M_X64)
        const char* force_env = strata::env_get("FORCE_AVX2");
        const bool force_avx2 = (force_env != nullptr && force_env[0] == '1');
        if (!force_avx2 && strata::kernels::cpu::cpu_avx2_ok() &&
            strata::kernels::cpu::cpu_avx512_ok() && strata::kernels::cpu::cpu_avx512vnni_ok()) {
            return SkIsa::Avx512Vnni;
        }
#if defined(STRATA_SK_X86_SIMD) && STRATA_AVXVNNI
        if (!force_avx2 && strata::kernels::cpu::cpu_avxvnni_ok()) {
            return SkIsa::AvxVnni;
        }
#endif
#if defined(STRATA_SK_X86_SIMD)
        if (strata::kernels::cpu::cpu_avx2_ok()) {
            return SkIsa::Avx2;
        }
#endif
        return SkIsa::Scalar;
#elif defined(STRATA_SK_NEON_DOTPROD)
        return sk_has_neon_dp() ? SkIsa::NeonDotprod : SkIsa::Scalar;
#else
        return SkIsa::Scalar;
#endif
    }();
    return isa;
}

}  // namespace

const char* active_sk_isa() noexcept {
    switch (sk_isa()) {
        case SkIsa::Avx512Vnni:  return "avx512-vnni";
        case SkIsa::AvxVnni:     return "avx-vnni";
        case SkIsa::Avx2:        return "avx2";
        case SkIsa::NeonDotprod: return "neon-dotprod";
        case SkIsa::Scalar:      return "scalar";
    }
    return "scalar";
}

void quantize_q8_1_g64(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_quantize_q8_1_g64_avx512(x, out, n);
        return;
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        quantize_q8_1_g64_avx2(x, out, n);
        return;
    }
#endif
#endif
    quantize_q8_1_g64_scalar(x, out, n);
}

void fwht64_f32(const float* in, float* out, size_t n) noexcept {
    const size_t nb = n / 64;
    constexpr float kInv8 = 0.125f;
    for (size_t b = 0; b < nb; ++b) {
        float tmp[64];
        std::memcpy(tmp, in + b * 64, 64 * sizeof(float));
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    const float u = tmp[i + j];
                    const float v = tmp[i + j + len];
                    tmp[i + j] = u + v;
                    tmp[i + j + len] = u - v;
                }
            }
        }
        float* dst = out + b * 64;
        for (int i = 0; i < 64; ++i) dst[i] = tmp[i] * kInv8;
    }
}

void dequant_sk_row(const uint8_t* raw, SkCode code, float* out, size_t n) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_dequant_sk_row_avx512(raw, code, out, n);
        return;
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        dequant_sk_row_avx2(raw, code, out, n);
        return;
    }
#endif
#endif
    dequant_sk_row_scalar(raw, code, out, n);
}

float dot_sk_q8_1_row(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        return sk_detail::sk_dot_sk_q8_1_row_avx512(raw, code, x, n);
    }
#if defined(STRATA_SK_X86_SIMD) && STRATA_AVXVNNI
    if (isa == SkIsa::AvxVnni) {
        return dot_sk_q8_1_row_avxvnni(raw, code, x, n);
    }
#endif
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::Avx2) {
        return dot_sk_q8_1_row_avx2(raw, code, x, n);
    }
#endif
#endif
    return dot_sk_q8_1_row_scalar(raw, code, x, n);
}

void gemm_sk_q8_1_rows(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out, size_t nrows,
                       size_t ncols, size_t m, size_t r0, size_t r1, size_t out_stride) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_gemm_sk_q8_1_rows_avx512(weights, code, xs, nullptr, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#if defined(STRATA_SK_X86_SIMD) && STRATA_AVXVNNI
    if (isa == SkIsa::AvxVnni) {
        gemm_sk_q8_1_rows_avxvnni(weights, code, xs, nullptr, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#endif
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::Avx2) {
        gemm_sk_q8_1_rows_avx2(weights, code, xs, nullptr, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#endif
#endif
    gemm_sk_q8_1_rows_scalar(weights, code, xs, nullptr, out, nrows, ncols, m, r0, r1, out_stride);
}

void gemm_sk_q8_1_rows_indexed(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* const* x_ptrs, float* out,
                               size_t nrows, size_t ncols, size_t m, size_t r0, size_t r1, size_t out_stride) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_gemm_sk_q8_1_rows_avx512(weights, code, nullptr, x_ptrs, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#if defined(STRATA_SK_X86_SIMD) && STRATA_AVXVNNI
    if (isa == SkIsa::AvxVnni) {
        gemm_sk_q8_1_rows_avxvnni(weights, code, nullptr, x_ptrs, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#endif
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::Avx2) {
        gemm_sk_q8_1_rows_avx2(weights, code, nullptr, x_ptrs, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#endif
#endif
    gemm_sk_q8_1_rows_scalar(weights, code, nullptr, x_ptrs, out, nrows, ncols, m, r0, r1, out_stride);
}

void gemm_sk_q8_1(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out, size_t nrows, size_t ncols,
                  size_t m) noexcept {
    gemm_sk_q8_1_rows(weights, code, xs, out, nrows, ncols, m, 0, nrows, nrows);
}

void dequant_sf4_row(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale, float* out,
                     size_t ncols) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_dequant_sf4_row_avx512(packed_e2m1, scales_e4m3, outer_scale, out, ncols);
        return;
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        dequant_sf4_row_avx2(packed_e2m1, scales_e4m3, outer_scale, out, ncols);
        return;
    }
#endif
#endif
    dequant_sf4_row_scalar(packed_e2m1, scales_e4m3, outer_scale, out, ncols);
}

float dot_sf4_f32_row(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale, const float* x,
                      size_t ncols) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        return sk_detail::sk_dot_sf4_f32_row_avx512(packed_e2m1, scales_e4m3, outer_scale, x, ncols);
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        return dot_sf4_f32_row_avx2(packed_e2m1, scales_e4m3, outer_scale, x, ncols);
    }
#endif
#endif
    return dot_sf4_f32_row_scalar(packed_e2m1, scales_e4m3, outer_scale, x, ncols);
}

void gemm_sf4_f32_rows(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale, const float* xs,
                       const float* const* x_ptrs, float* out, size_t nrows, size_t ncols, size_t m, size_t r0,
                       size_t r1, size_t out_stride) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_gemm_sf4_f32_rows_avx512(packed_e2m1, scales_e4m3, outer_scale, xs, x_ptrs, out, nrows, ncols, m,
                                              r0, r1, out_stride);
        return;
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        gemm_sf4_f32_rows_avx2(packed_e2m1, scales_e4m3, outer_scale, xs, x_ptrs, out, nrows, ncols, m, r0, r1,
                               out_stride);
        return;
    }
#endif
#endif
    gemm_sf4_f32_rows_scalar(packed_e2m1, scales_e4m3, outer_scale, xs, x_ptrs, out, nrows, ncols, m, r0, r1,
                             out_stride);
}

void dequant_mx8_row(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, float* out, size_t ncols) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_dequant_mx8_row_avx512(weights_e4m3, scales_ue8m0, out, ncols);
        return;
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        dequant_mx8_row_avx2(weights_e4m3, scales_ue8m0, out, ncols);
        return;
    }
#endif
#endif
    dequant_mx8_row_scalar(weights_e4m3, scales_ue8m0, out, ncols);
}

float dot_mx8_f32_row(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* x, size_t ncols) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        return sk_detail::sk_dot_mx8_f32_row_avx512(weights_e4m3, scales_ue8m0, x, ncols);
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        return dot_mx8_f32_row_avx2(weights_e4m3, scales_ue8m0, x, ncols);
    }
#endif
#endif
    return dot_mx8_f32_row_scalar(weights_e4m3, scales_ue8m0, x, ncols);
}

void gemm_mx8_f32_rows(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* xs,
                       const float* const* x_ptrs, float* out, size_t nrows, size_t ncols, size_t m, size_t r0,
                       size_t r1, size_t out_stride) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_gemm_mx8_f32_rows_avx512(weights_e4m3, scales_ue8m0, xs, x_ptrs, out, nrows, ncols, m, r0, r1,
                                              out_stride);
        return;
    }
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        gemm_mx8_f32_rows_avx2(weights_e4m3, scales_ue8m0, xs, x_ptrs, out, nrows, ncols, m, r0, r1, out_stride);
        return;
    }
#endif
#endif
    gemm_mx8_f32_rows_scalar(weights_e4m3, scales_ue8m0, xs, x_ptrs, out, nrows, ncols, m, r0, r1, out_stride);
}

void dequant_paired2_sk_rows(const uint8_t* pair_raw, SkCode code, float* out_row0, float* out_row1,
                             size_t ncols) noexcept {
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    for (size_t s = 0; s < sb_per_pair; ++s) {
        const size_t flat0 = s * QK_S;
        const uint8_t* blk = pair_raw + s * sb_b;
        if (flat0 + QK_S <= ncols) {
            dequant_sk_row(blk, code, out_row0 + flat0, QK_S);
        } else if (flat0 >= ncols) {
            dequant_sk_row(blk, code, out_row1 + (flat0 - ncols), QK_S);
        } else {
            alignas(64) float tmp[QK_S];
            dequant_sk_row(blk, code, tmp, QK_S);
            const size_t n0 = ncols - flat0;
            std::memcpy(out_row0 + flat0, tmp, n0 * sizeof(float));
            std::memcpy(out_row1, tmp + n0, (QK_S - n0) * sizeof(float));
        }
    }
}

void gemm_paired2_sk_q8_1_rows(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out, size_t nrows,
                               size_t ncols, size_t m, size_t p0, size_t p1, size_t out_stride) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni) {
        sk_detail::sk_gemm_paired2_sk_q8_1_rows_avx512(weights, code, xs, out, nrows, ncols, m, p0, p1, out_stride);
        return;
    }
#if defined(STRATA_SK_X86_SIMD) && STRATA_AVXVNNI
    if (isa == SkIsa::AvxVnni) {
        gemm_paired2_sk_q8_1_rows_avxvnni(weights, code, xs, out, nrows, ncols, m, p0, p1, out_stride);
        return;
    }
#endif
#if defined(STRATA_SK_X86_SIMD)
    if (isa == SkIsa::Avx2) {
        gemm_paired2_sk_q8_1_rows_avx2(weights, code, xs, out, nrows, ncols, m, p0, p1, out_stride);
        return;
    }
#endif
#endif
    gemm_paired2_sk_q8_1_rows_scalar(weights, code, xs, out, nrows, ncols, m, p0, p1, out_stride);
}

void gemv_paired2_sk_q8_1(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* x, float* out, size_t nrows,
                          size_t ncols) noexcept {
    gemm_paired2_sk_q8_1_rows(weights, code, x, out, nrows, ncols, 1, 0, nrows / 2, nrows);
}

void gemm_paired2_sk_q8_1(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out, size_t nrows,
                          size_t ncols, size_t m) noexcept {
    gemm_paired2_sk_q8_1_rows(weights, code, xs, out, nrows, ncols, m, 0, nrows / 2, nrows);
}

void situ_invsq_interleaved_f32(const float* gu_interleaved, const float* inv_sq, float* out, size_t n, float beta,
                                float linear_beta) noexcept {
#if defined(STRATA_SK_X86_SIMD)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni || isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        situ_invsq_interleaved_avx2(gu_interleaved, inv_sq, out, n, beta, linear_beta);
        return;
    }
#endif
    situ_invsq_interleaved_scalar(gu_interleaved, inv_sq, out, n, beta, linear_beta);
}

void scale_f32_inplace(float* dst, size_t n, float scale) noexcept {
#if defined(STRATA_SK_X86_SIMD)
    const SkIsa isa = sk_isa();
    if (isa == SkIsa::Avx512Vnni || isa == SkIsa::AvxVnni || isa == SkIsa::Avx2) {
        scale_f32_inplace_avx2(dst, n, scale);
        return;
    }
#endif
    scale_f32_inplace_scalar(dst, n, scale);
}

}  // namespace strata::quant::sk
