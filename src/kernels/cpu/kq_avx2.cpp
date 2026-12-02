// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/kq_avx2.cpp - the routing-aware prefetch's BF16 router dot product, four tokens per pass over the
// weights.  Compiled with -mavx2 -mfma; called only where cpu_avx2_ok().
#include "strata/kernels/cpu/kq_avx2.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float h2f_at(const uint8_t* p) {
    uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

inline __m256i bytes_from_nibbles_32(const uint8_t* qs) {
    const __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    return _mm256_and_si256(_mm256_set1_epi8(0x0F), bytes);
}

}  // namespace

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + (size_t) t0 * cols;
        const float* x1 = x0 + cols;
        const float* x2 = x1 + cols;
        const float* x3 = x2 + cols;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (int c = 0; c + 8 <= cols; c += 8) {
                const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c));
                const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
                if (m > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
                if (m > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
                if (m > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t) t0 * rows + r] = hsum8(a0);
            if (m > 1) out[(size_t) (t0 + 1) * rows + r] = hsum8(a1);
            if (m > 2) out[(size_t) (t0 + 2) * rows + r] = hsum8(a2);
            if (m > 3) out[(size_t) (t0 + 3) * rows + r] = hsum8(a3);
        }
    }
}

void kq256_down_t1_q5_0(const uint8_t* w, size_t row_bytes, int n, const void* hq0, float* out0, int r0, int r1) {
    constexpr size_t kBlkQ5_0 = 22;   // ggml block_q5_0: fp16 d (2) + qh[4] (4) + qs[16] (16)
    constexpr size_t kBlkQ8_0 = 34;   // ggml block_q8_0: fp16 d (2) + qs[32] (32)
    const int nb = n / 32;
    const auto* y = static_cast<const uint8_t*>(hq0);
    float yd[256];
    alignas(32) __m256i y16[256];
    const int lim = nb < 256 ? nb : 256;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    for (int ib = 0; ib < lim; ++ib) {
        const uint8_t* yb = y + (size_t) ib * kBlkQ8_0;
        yd[ib] = h2f_at(yb);
        const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb + 2));
        y16[ib] = _mm256_madd_epi16(_mm256_maddubs_epi16(m10, qy), ones);
    }
    const __m256i q5_shuf = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                              0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i q5_bsel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    // Unpack Q5_0 weights directly to unsigned [0, 31] so vpmaddubsw runs without vpsignb pairs;
    // subtract the pre-summed 16 * qy bias once per block (exact int32 arithmetic, max |31*128*2| = 7936).
    auto unpack_u5 = [&](const uint8_t* blk) -> __m256i {
        uint32_t x32 = 0;
        std::memcpy(&x32, blk + 2, sizeof(uint32_t));
        const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(x32)), q5_shuf);
        const __m256i hi = _mm256_cmpeq_epi8(_mm256_and_si256(b, q5_bsel), q5_bsel);
        return _mm256_or_si256(bytes_from_nibbles_32(blk + 6), _mm256_and_si256(hi, m10));
    };

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t* x0 = w + (size_t) r * row_bytes;
        const uint8_t* x1 = w + (size_t) (r + 1) * row_bytes;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        for (int ib = 0; ib < lim; ++ib) {
            const size_t off = (size_t) ib * kBlkQ5_0;
            if ((ib & 3) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(x0 + off) + 2048, _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(x1 + off) + 2048, _MM_HINT_T0);
            }
            const float ydi = yd[ib];
            const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + (size_t) ib * kBlkQ8_0 + 2));
            const __m256i b16 = y16[ib];
            const __m256i d0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u5(x0 + off), qy), ones), b16);
            const __m256i d1 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u5(x1 + off), qy), ones), b16);
            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f_at(x0 + off) * ydi), _mm256_cvtepi32_ps(d0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f_at(x1 + off) * ydi), _mm256_cvtepi32_ps(d1), acc1);
        }
        out0[r]     = hsum8(acc0);
        out0[r + 1] = hsum8(acc1);
    }
    for (; r < r1; ++r) {
        const uint8_t* x0 = w + (size_t) r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (int ib = 0; ib < lim; ++ib) {
            const size_t off = (size_t) ib * kBlkQ5_0;
            const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + (size_t) ib * kBlkQ8_0 + 2));
            const __m256i d0 = _mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(unpack_u5(x0 + off), qy), ones), y16[ib]);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(h2f_at(x0 + off) * yd[ib]), _mm256_cvtepi32_ps(d0), acc);
        }
        out0[r] = hsum8(acc);
    }
}

}  // namespace strata::kernels::cpu
