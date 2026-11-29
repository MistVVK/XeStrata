// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/quant/sk_codecs_avx512.cpp - AVX-512 VNNI kernels for .strata S_K / SF4 / MX8 codecs.
// Compiled with STRATA_AVX512_FLAGS; every entry point is reached only behind cpu_avx512_ok().
// Keeps STL containers and header templates out so no weak/COMDAT wide symbols are emitted.
#include "strata/quant/sk_codecs.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace strata::quant::sk::sk_detail {
namespace {

inline size_t min_sz(size_t a, size_t b) noexcept { return a < b ? a : b; }

inline float fp16_to_fp32_512(uint16_t h) noexcept {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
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

alignas(16) constexpr int8_t kE2M1Lut2xI8[16] = {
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
                val = 0.0f;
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

inline int32_t dot_u8_i8_64_vec(__m512i vw, const int8_t* x) noexcept {
    const __m512i vx = _mm512_loadu_si512(x);
    const __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vw, vx);
    return _mm512_reduce_add_epi32(acc);
}

inline int32_t dot_i8_i8_64_biased_vec(__m512i vwu, const int8_t* x) noexcept {
    const __m512i vx = _mm512_loadu_si512(x);
    const __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), vwu, vx);
    const __m512i sumx = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), vx);
    return _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, _mm512_slli_epi32(sumx, 7)));
}

inline void unpack_s2k_sb_512(const uint8_t* pl, uint8_t q[256]) noexcept {
    const __m512i m3 = _mm512_set1_epi32(0x03);
    for (size_t c = 0; c < 4; ++c) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + c * 16));
        const __m512i w = _mm512_cvtepu8_epi32(b16);
        const __m512i q0 = _mm512_and_si512(w, m3);
        const __m512i q1 = _mm512_and_si512(_mm512_srli_epi32(w, 2), m3);
        const __m512i q2 = _mm512_and_si512(_mm512_srli_epi32(w, 4), m3);
        const __m512i q3 = _mm512_srli_epi32(w, 6);
        const __m512i packed = _mm512_or_si512(
            _mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
            _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
        _mm512_storeu_si512(q + c * 64, packed);
    }
}

inline void unpack_s3k_sb_512(const uint8_t* pl, uint8_t q[256]) noexcept {
    const uint8_t* p_hi = pl + 64;
    const __m512i m3 = _mm512_set1_epi32(0x03);
    const __m512i bit4 = _mm512_set1_epi8(4);
    for (size_t c = 0; c < 4; ++c) {
        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + c * 16));
        const __m512i w = _mm512_cvtepu8_epi32(b16);
        const __m512i q0 = _mm512_and_si512(w, m3);
        const __m512i q1 = _mm512_and_si512(_mm512_srli_epi32(w, 2), m3);
        const __m512i q2 = _mm512_and_si512(_mm512_srli_epi32(w, 4), m3);
        const __m512i q3 = _mm512_srli_epi32(w, 6);
        const __m512i lo = _mm512_or_si512(
            _mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
            _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
        uint64_t mask64 = 0;
        std::memcpy(&mask64, p_hi + c * 8, 8);
        const __m512i hi = _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), bit4);
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(lo, hi));
    }
}

inline void unpack_s4k_sb_512(const uint8_t* pl, uint8_t q[256]) noexcept {
    const __m512i m0f = _mm512_set1_epi16(0x000F);
    for (size_t c = 0; c < 4; ++c) {
        const __m256i b32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + c * 32));
        const __m512i w = _mm512_cvtepu8_epi16(b32);
        const __m512i q0 = _mm512_and_si512(w, m0f);
        const __m512i q1 = _mm512_slli_epi16(_mm512_srli_epi16(w, 4), 8);
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(q0, q1));
    }
}

inline void unpack_s5k_sb_512(const uint8_t* pl, uint8_t q[256]) noexcept {
    const uint8_t* p_hi = pl + 128;
    const __m512i m0f = _mm512_set1_epi16(0x000F);
    const __m512i bit16 = _mm512_set1_epi8(16);
    for (size_t c = 0; c < 4; ++c) {
        const __m256i b32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + c * 32));
        const __m512i w = _mm512_cvtepu8_epi16(b32);
        const __m512i lo = _mm512_or_si512(_mm512_and_si512(w, m0f),
                                           _mm512_slli_epi16(_mm512_srli_epi16(w, 4), 8));
        uint64_t mask64 = 0;
        std::memcpy(&mask64, p_hi + c * 8, 8);
        const __m512i hi = _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), bit16);
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(lo, hi));
    }
}

inline void unpack_s6k_sb_512(const uint8_t* pl, uint8_t q[256]) noexcept {
    const uint8_t* p_hi = pl + 128;
    const __m512i m0f = _mm512_set1_epi16(0x000F);
    const __m512i m3 = _mm512_set1_epi32(0x03);
    for (size_t c = 0; c < 4; ++c) {
        const __m256i b32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + c * 32));
        const __m512i w = _mm512_cvtepu8_epi16(b32);
        const __m512i lo = _mm512_or_si512(_mm512_and_si512(w, m0f),
                                           _mm512_slli_epi16(_mm512_srli_epi16(w, 4), 8));
        const __m128i h16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p_hi + c * 16));
        const __m512i hw = _mm512_cvtepu8_epi32(h16);
        const __m512i h0 = _mm512_slli_epi32(_mm512_and_si512(hw, m3), 4);
        const __m512i h1 = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hw, 2), m3), 12);
        const __m512i h2 = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(hw, 4), m3), 20);
        const __m512i h3 = _mm512_slli_epi32(_mm512_srli_epi32(hw, 6), 28);
        const __m512i vh = _mm512_or_si512(_mm512_or_si512(h0, h1), _mm512_or_si512(h2, h3));
        _mm512_storeu_si512(q + c * 64, _mm512_or_si512(lo, vh));
    }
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

inline bool unpack_u8_sb_512(SkCode code, const uint8_t* pl, uint8_t q[256], float& half) noexcept {
    switch (code) {
        case SkCode::S2_K: unpack_s2k_sb_512(pl, q); half = 1.5f;  return true;
        case SkCode::S3_K: unpack_s3k_sb_512(pl, q); half = 3.5f;  return true;
        case SkCode::S4_K: unpack_s4k_sb_512(pl, q); half = 7.5f;  return true;
        case SkCode::S5_K: unpack_s5k_sb_512(pl, q); half = 15.5f; return true;
        case SkCode::S6_K: unpack_s6k_sb_512(pl, q); half = 31.5f; return true;
        default:           return false;
    }
}

// Convert 16 F8_E4M3FN bytes to 16 IEEE-754 FP32 values, bit-exact with kE4M3Lut.
inline __m512 e4m3_to_f32_16_512(__m128i b16) noexcept {
    const __m512i u = _mm512_cvtepu8_epi32(b16);
    const __m512i sign = _mm512_and_si512(_mm512_slli_epi32(u, 24),
                                          _mm512_set1_epi32(static_cast<int>(0x80000000u)));
    const __m512i a = _mm512_and_si512(u, _mm512_set1_epi32(0x7F));
    const __mmask16 is_sub = _mm512_cmplt_epi32_mask(a, _mm512_set1_epi32(8));
    const __mmask16 is_nan = _mm512_cmpeq_epi32_mask(a, _mm512_set1_epi32(0x7F));
    const __m512 norm = _mm512_castsi512_ps(
        _mm512_add_epi32(_mm512_slli_epi32(a, 20), _mm512_set1_epi32(120 << 23)));
    const __m512 sub = _mm512_mul_ps(_mm512_cvtepi32_ps(a), _mm512_set1_ps(1.0f / 512.0f));
    __m512 mag = _mm512_mask_mov_ps(norm, is_sub, sub);
    mag = _mm512_mask_mov_ps(mag, is_nan, _mm512_setzero_ps());
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
}

}  // namespace

void sk_quantize_q8_1_g64_avx512(const float* x, BlockQ8_1_G64* out, size_t n) noexcept {
    const size_t nb = n / SUB_G;
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax = _mm512_set1_epi32(127);
    for (size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * SUB_G;
        const __m512 x0 = _mm512_loadu_ps(xb + 0);
        const __m512 x1 = _mm512_loadu_ps(xb + 16);
        const __m512 x2 = _mm512_loadu_ps(xb + 32);
        const __m512 x3 = _mm512_loadu_ps(xb + 48);
        const __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), abs_mask));
        const __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), abs_mask));
        const __m512 a2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x2), abs_mask));
        const __m512 a3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x3), abs_mask));
        __m512 mv = _mm512_max_ps(a0, vzero);
        mv = _mm512_max_ps(a1, mv);
        mv = _mm512_max_ps(a2, mv);
        mv = _mm512_max_ps(a3, mv);
        const float amax = _mm512_reduce_max_ps(mv);
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i q0 = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(x0, vinv)), vmax), vmin);
        const __m512i q1 = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(x1, vinv)), vmax), vmin);
        const __m512i q2 = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(x2, vinv)), vmax), vmin);
        const __m512i q3 = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(x3, vinv)), vmax), vmin);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 0), _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 16), _mm512_cvtepi32_epi8(q1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 32), _mm512_cvtepi32_epi8(q2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + 48), _mm512_cvtepi32_epi8(q3));
        const __m512i vsum = _mm512_add_epi32(_mm512_add_epi32(q0, q1), _mm512_add_epi32(q2, q3));
        const int32_t sum = _mm512_reduce_add_epi32(vsum);
        out[b].d = d;
        out[b].s = d * static_cast<float>(sum);
    }
}

void sk_dequant_sk_row_avx512(const uint8_t* raw, SkCode code, float* out, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32_512(d_bits);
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
                const __m512 veff = _mm512_set1_ps(eff);
                const int8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                float* dg = dst + static_cast<std::ptrdiff_t>(g) * SUB_G;
                for (int i = 0; i < SUB_G; i += 16) {
                    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg + i));
                    const __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b16));
                    _mm512_storeu_ps(dg + i, _mm512_mul_ps(wf, veff));
                }
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_512(code, pl, q, half)) return;
            const __m512 vhalf = _mm512_set1_ps(half);
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const __m512 veff = _mm512_set1_ps(eff);
                const uint8_t* qg = q + static_cast<std::ptrdiff_t>(g) * SUB_G;
                float* dg = dst + static_cast<std::ptrdiff_t>(g) * SUB_G;
                for (int i = 0; i < SUB_G; i += 16) {
                    const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg + i));
                    const __m512 wf = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b16)), vhalf);
                    _mm512_storeu_ps(dg + i, _mm512_mul_ps(wf, veff));
                }
            }
        }
    }
}

float sk_dot_sk_q8_1_row_avx512(const uint8_t* raw, SkCode code, const BlockQ8_1_G64* x, size_t n) noexcept {
    const size_t n_sb = n / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));
    float total = 0.0f;

    for (size_t s = 0; s < n_sb; ++s) {
        const uint8_t* blk = raw + s * sb_b;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float D = fp16_to_fp32_512(d_bits);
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
                const __m512i vwu = _mm512_xor_si512(
                    _mm512_loadu_si512(q + static_cast<std::ptrdiff_t>(g) * SUB_G), bias80);
                const int32_t isum = dot_i8_i8_64_biased_vec(vwu, xb[g].qs);
                total += eff * xb[g].d * static_cast<float>(isum);
            }
        } else {
            alignas(64) uint8_t q[256];
            float half = 0.0f;
            if (!unpack_u8_sb_512(code, pl, q, half)) return 0.0f;
            for (int g = 0; g < NUM_SUB; ++g) {
                const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                const __m512i vw = _mm512_loadu_si512(q + static_cast<std::ptrdiff_t>(g) * SUB_G);
                const int32_t isum = dot_u8_i8_64_vec(vw, xb[g].qs);
                total += eff * (xb[g].d * static_cast<float>(isum) - half * xb[g].s);
            }
        }
    }
    return total;
}

void sk_gemm_sk_q8_1_rows_avx512(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs,
                                 const BlockQ8_1_G64* const* x_ptrs, float* out, size_t nrows, size_t ncols, size_t m,
                                 size_t r0, size_t r1, size_t out_stride) noexcept {
    r1 = min_sz(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_sb = ncols / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t row_bytes = n_sb * sb_b;
    const size_t x_stride = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = min_sz(16, m - t0);
        const BlockQ8_1_G64* xt[16];
        for (size_t t = 0; t < m_tile; ++t) {
            xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * x_stride);
        }
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* row = weights + r * row_bytes;
            if (m_tile == 1) {
                out[t0 * ld + (r - r0)] = sk_dot_sk_q8_1_row_avx512(row, code, xt[0], ncols);
                continue;
            }
            float acc[16]{};
            for (size_t s = 0; s < n_sb; ++s) {
                const uint8_t* blk = row + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32_512(d_bits);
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
                        const __m512i vwu = _mm512_xor_si512(
                            _mm512_loadu_si512(q + static_cast<std::ptrdiff_t>(g) * SUB_G), bias80);
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64_biased_vec(vwu, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_512(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g) {
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const __m512i vw = _mm512_loadu_si512(q + static_cast<std::ptrdiff_t>(g) * SUB_G);
                        const size_t xoff = s * NUM_SUB + static_cast<size_t>(g);
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xt[t][xoff];
                            const int32_t isum = dot_u8_i8_64_vec(vw, xb.qs);
                            acc[t] += eff * (xb.d * static_cast<float>(isum) - half * xb.s);
                        }
                    }
                }
            }
            for (size_t t = 0; t < m_tile; ++t) out[(t0 + t) * ld + (r - r0)] = acc[t];
        }
    }
}

void sk_gemm_paired2_sk_q8_1_rows_avx512(const uint8_t* weights, SkCode code, const BlockQ8_1_G64* xs, float* out,
                                         size_t nrows, size_t ncols, size_t m, size_t p0, size_t p1,
                                         size_t out_stride) noexcept {
    const size_t n_pairs = nrows / 2;
    p1 = min_sz(p1, n_pairs);
    if (m == 0 || p0 >= p1 || ncols == 0) return;
    const size_t sb_per_pair = (2 * ncols) / QK_S;
    const size_t sb_b = superblock_bytes(code);
    const size_t pair_bytes = sb_per_pair * sb_b;
    const size_t sub_per_row = ncols / SUB_G;
    const size_t ld = (out_stride > 0) ? out_stride : (2u * (p1 - p0));
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));

    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t m_tile = min_sz(16, m - t0);
        for (size_t p = p0; p < p1; ++p) {
            const uint8_t* pr = weights + p * pair_bytes;
            float acc0[16]{};
            float acc1[16]{};
            size_t sub_global = 0;
            for (size_t s = 0; s < sb_per_pair; ++s) {
                const uint8_t* blk = pr + s * sb_b;
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk, 2);
                const float D = fp16_to_fp32_512(d_bits);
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
                        const __m512i vwu = _mm512_xor_si512(
                            _mm512_loadu_si512(q + static_cast<std::ptrdiff_t>(g) * SUB_G), bias80);
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            dst_acc[t] += eff * xb.d * static_cast<float>(dot_i8_i8_64_biased_vec(vwu, xb.qs));
                        }
                    }
                } else {
                    alignas(64) uint8_t q[256];
                    float half = 0.0f;
                    if (!unpack_u8_sb_512(code, pl, q, half)) break;
                    for (int g = 0; g < NUM_SUB; ++g, ++sub_global) {
                        const bool is_r1 = (sub_global >= sub_per_row);
                        const size_t xg = is_r1 ? (sub_global - sub_per_row) : sub_global;
                        const float eff = D * (static_cast<float>(u[g]) / 255.0f);
                        const __m512i vw = _mm512_loadu_si512(q + static_cast<std::ptrdiff_t>(g) * SUB_G);
                        float* dst_acc = is_r1 ? acc1 : acc0;
                        for (size_t t = 0; t < m_tile; ++t) {
                            const auto& xb = xs[(t0 + t) * sub_per_row + xg];
                            const int32_t isum = dot_u8_i8_64_vec(vw, xb.qs);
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

void sk_dequant_sf4_row_avx512(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale, float* out,
                               size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    size_t b = 0;
    for (; b + 1 < n_blk; b += 2) {
        const __m512 sc0 = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m512 sc1 = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b + 1]] * half_outer);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        const __m128i w2x1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
        _mm512_storeu_ps(out + b * 16,      _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x0)), sc0));
        _mm512_storeu_ps(out + b * 16 + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x1)), sc1));
    }
    for (; b < n_blk; ++b) {
        const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        _mm512_storeu_ps(out + b * 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x)), sc));
    }
}

float sk_dot_sf4_f32_row_avx512(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale,
                                const float* x, size_t ncols) noexcept {
    const size_t n_blk = ncols / 16;
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    size_t b = 0;
    for (; b + 1 < n_blk; b += 2) {
        const __m512 sc0 = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m512 sc1 = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b + 1]] * half_outer);
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        const __m128i w2x1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(lo, hi));
        const __m512 wf0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x0)), sc0);
        const __m512 wf1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x1)), sc1);
        vacc0 = _mm512_fmadd_ps(wf0, _mm512_loadu_ps(x + b * 16), vacc0);
        vacc1 = _mm512_fmadd_ps(wf1, _mm512_loadu_ps(x + b * 16 + 16), vacc1);
    }
    for (; b < n_blk; ++b) {
        const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[scales_e4m3[b]] * half_outer);
        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed_e2m1 + b * 8));
        const __m128i lo = _mm_and_si128(raw, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
        const __m128i w2x = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
        const __m512 wf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x)), sc);
        vacc0 = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + b * 16), vacc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(vacc0, vacc1));
}

void sk_gemm_sf4_f32_rows_avx512(const uint8_t* packed_e2m1, const uint8_t* scales_e4m3, float outer_scale,
                                 const float* xs, const float* const* x_ptrs, float* out, size_t nrows, size_t ncols,
                                 size_t m, size_t r0, size_t r1, size_t out_stride) noexcept {
    r1 = min_sz(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_blk = ncols / 16;
    const size_t pack_stride = ncols / 2;
    const size_t scale_stride = n_blk;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    if (m == 1) {
        const float* xp = (x_ptrs != nullptr) ? x_ptrs[0] : xs;
        for (size_t r = r0; r < r1; ++r) {
            out[r - r0] = sk_dot_sf4_f32_row_avx512(packed_e2m1 + r * pack_stride, scales_e4m3 + r * scale_stride,
                                                    outer_scale, xp, ncols);
        }
        return;
    }
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2M1Lut2xI8));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const float half_outer = 0.5f * outer_scale;
    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t mt = min_sz(16, m - t0);
        const float* xt[16];
        for (size_t t = 0; t < mt; ++t) xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * ncols);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* pr = packed_e2m1 + r * pack_stride;
            const uint8_t* sr = scales_e4m3 + r * scale_stride;
            if (mt == 1) {
                out[t0 * ld + (r - r0)] = sk_dot_sf4_f32_row_avx512(pr, sr, outer_scale, xt[0], ncols);
                continue;
            }
            __m512 acc[16];
            for (size_t t = 0; t < mt; ++t) acc[t] = _mm512_setzero_ps();
            for (size_t b = 0; b < n_blk; ++b) {
                const __m512 sc = _mm512_set1_ps(kE4M3Lut.v[sr[b]] * half_outer);
                const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pr + b * 8));
                const __m128i lo = _mm_and_si128(raw, mask0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                const __m128i w2x = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(lo, hi));
                const __m512 wf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w2x)), sc);
                const size_t col = b * 16;
                for (size_t t = 0; t < mt; ++t) {
                    acc[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(xt[t] + col), acc[t]);
                }
            }
            for (size_t t = 0; t < mt; ++t) out[(t0 + t) * ld + (r - r0)] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

void sk_dequant_mx8_row_avx512(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, float* out,
                               size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    for (size_t b = 0; b < n_blk; ++b) {
        const __m512 sc = _mm512_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* w = weights_e4m3 + b * 32;
        const __m512 w0 = e4m3_to_f32_16_512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)));
        const __m512 w1 = e4m3_to_f32_16_512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)));
        _mm512_storeu_ps(out + b * 32,      _mm512_mul_ps(w0, sc));
        _mm512_storeu_ps(out + b * 32 + 16, _mm512_mul_ps(w1, sc));
    }
}

float sk_dot_mx8_f32_row_avx512(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* x,
                                size_t ncols) noexcept {
    const size_t n_blk = ncols / 32;
    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    for (size_t b = 0; b < n_blk; ++b) {
        const __m512 sc = _mm512_set1_ps(ue8m0_to_f32(scales_ue8m0[b]));
        const uint8_t* w = weights_e4m3 + b * 32;
        const float* xb = x + b * 32;
        const __m512 w0 = _mm512_mul_ps(e4m3_to_f32_16_512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w))), sc);
        const __m512 w1 = _mm512_mul_ps(
            e4m3_to_f32_16_512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16))), sc);
        vacc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), vacc0);
        vacc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), vacc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(vacc0, vacc1));
}

void sk_gemm_mx8_f32_rows_avx512(const uint8_t* weights_e4m3, const uint8_t* scales_ue8m0, const float* xs,
                                 const float* const* x_ptrs, float* out, size_t nrows, size_t ncols, size_t m,
                                 size_t r0, size_t r1, size_t out_stride) noexcept {
    r1 = min_sz(r1, nrows);
    if (m == 0 || r0 >= r1 || ncols == 0) return;
    const size_t n_blk = ncols / 32;
    const size_t ld = (out_stride > 0) ? out_stride : (r1 - r0);
    if (m == 1) {
        const float* xp = (x_ptrs != nullptr) ? x_ptrs[0] : xs;
        for (size_t r = r0; r < r1; ++r) {
            out[r - r0] = sk_dot_mx8_f32_row_avx512(weights_e4m3 + r * ncols, scales_ue8m0 + r * n_blk, xp, ncols);
        }
        return;
    }
    for (size_t t0 = 0; t0 < m; t0 += 16) {
        const size_t mt = min_sz(16, m - t0);
        const float* xt[16];
        for (size_t t = 0; t < mt; ++t) xt[t] = (x_ptrs != nullptr) ? x_ptrs[t0 + t] : (xs + (t0 + t) * ncols);
        for (size_t r = r0; r < r1; ++r) {
            const uint8_t* wr = weights_e4m3 + r * ncols;
            const uint8_t* sr = scales_ue8m0 + r * n_blk;
            if (mt == 1) {
                out[t0 * ld + (r - r0)] = sk_dot_mx8_f32_row_avx512(wr, sr, xt[0], ncols);
                continue;
            }
            __m512 acc[16];
            for (size_t t = 0; t < mt; ++t) acc[t] = _mm512_setzero_ps();
            for (size_t b = 0; b < n_blk; ++b) {
                const __m512 sc = _mm512_set1_ps(ue8m0_to_f32(sr[b]));
                const uint8_t* wb = wr + b * 32;
                const __m512 w0 = _mm512_mul_ps(
                    e4m3_to_f32_16_512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb))), sc);
                const __m512 w1 = _mm512_mul_ps(
                    e4m3_to_f32_16_512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + 16))), sc);
                const size_t col = b * 32;
                for (size_t t = 0; t < mt; ++t) {
                    const float* xb = xt[t] + col;
                    acc[t] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xb), acc[t]);
                    acc[t] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16), acc[t]);
                }
            }
            for (size_t t = 0; t < mt; ++t) out[(t0 + t) * ld + (r - r0)] = _mm512_reduce_add_ps(acc[t]);
        }
    }
}

}  // namespace strata::quant::sk::sk_detail
#endif
