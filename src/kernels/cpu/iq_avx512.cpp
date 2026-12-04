// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/iq_avx512.cpp - plan v0.3 P6: the i-quant expert rows in 512-bit lanes, several tokens at once.
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token re-decodes the weights
// and a sign is applied with five instructions per 32 values.  Here 64 values are decoded once (8 or 16 grid
// lookups, one 64-bit sign mask, one vector of scales) and every token applies them with a masked subtract, a
// `maddubs` and a `madd`.  The arithmetic is ggml's (ggml-cpu/quants.c, the `_generic` references): integer sums
// per block, times d_x * d_y * the format's constant - only the order of the float additions differs.
//
// Formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ3_S (21), IQ2_S (22), IQ4_XS (23;
// XESTRATA_IQ512_IQ4XS=0 turns it off; its rows round differently from ggml-cpu's), IQ1_M (29).
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/platform/env.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint16_t iq1m_d_u16(const uint8_t* b) {
    const uint16_t s0 = u16(b + 48), s1 = u16(b + 50), s2 = u16(b + 52), s3 = u16(b + 54);
    return (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
}
template <int TY>
inline float block_d(const uint8_t* b) {
    if constexpr (TY == 29) return h2f(iq1m_d_u16(b));
    else return h2f(u16(b));
}

// E-2: the IQ3 grids by one AVX-512 gather (the same words, the same results) - measured 3-5% SLOWER than the scalar
// lookups on a Ryzen 5 7600 (Zen 4 gathers are microcoded) and faster on a core whose gather is one instruction, so
// the two decodes are timed once at the first use (iq3_gather_probe): a CPU's name does not say which it is.
// XESTRATA_IQ_GATHER=0/1 fixes one; unset/auto measures.
bool gather = false;

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

bool use_code_table() {
    // Both entry points are reached only after cpu_avx512_ok() (including VBMI and OS ZMM state).
    static const bool on = strata::env_auto("AVX512_CODETABLE") != 0;
    return on;
}

// Store an IQ2 grid word in 16 bits, or an IQ3 word in 12 bits. Derive the alphabet from GGML's
// tables rather than maintaining a second copy. If the alphabet grows, leave that format on the old decode.
template <int Bits, class Word, size_t N>
struct CodeTable {
    alignas(64) std::array<uint16_t, N> codes{};
    std::array<int32_t, N / 2> pairs{};
    std::array<uint8_t, 16> alphabet{};
    bool valid = false;

    explicit CodeTable(const Word (&grid)[N]) {
        size_t used = 0;
        for (size_t i = 0; i < N; ++i) {
            uint32_t code = 0;
            for (size_t j = 0; j < sizeof(Word); ++j) {
                const auto value = static_cast<uint8_t>(grid[i] >> (8 * j));
                size_t k = 0;
                while (k < used && alphabet[k] != value) ++k;
                if (k == used) {
                    if (used == (1u << Bits)) return;
                    alphabet[used++] = value;
                }
                code |= static_cast<uint32_t>(k) << (Bits * j);
            }
            codes[i] = static_cast<uint16_t>(code);
            if constexpr (Bits == 2) {
                if (i % 2 == 0) pairs[i / 2] = static_cast<int32_t>(code);
                else pairs[i / 2] |= static_cast<int32_t>(code << 16);
            }
        }
        valid = true;
    }
};

// Each word permute addresses a bank of 64 entries. Select the bank with the upper index bits.
template <size_t N>
inline __m512i code_lookup(const uint16_t* table, __m512i idx) {
    if constexpr (N == 64) {
        return _mm512_permutex2var_epi16(_mm512_load_si512(table), idx, _mm512_load_si512(table + 32));
    } else {
        const __mmask32 hi = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(static_cast<short>(N / 2)));
        return _mm512_mask_blend_epi16(hi, code_lookup<N / 2>(table, idx), code_lookup<N / 2>(table + N / 2, idx));
    }
}

inline __m512i expand_codes(__m512i codes, uint64_t shifts, int mask, const void* alphabet) {
    const __m512i fields = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(static_cast<long long>(shifts)), codes);
    return _mm512_shuffle_epi8(_mm512_broadcast_i32x4(_mm_loadu_si128(static_cast<const __m128i*>(alphabet))),
                              _mm512_and_si512(fields, _mm512_set1_epi8(static_cast<char>(mask))));
}

template <size_t N>
inline bool iq2_codes(const CodeTable<2, uint64_t, N>& tab, __m128i words, __m512i& g) {
    if (!tab.valid) return false;
    // Only eight indices per chunk; a masked gather from the compact table avoids permuting 8–16 banks.
    const __m512i idx = _mm512_castsi256_si512(_mm256_cvtepu16_epi32(words));
    const __m512i pair = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), 0xff, _mm512_srli_epi32(idx, 1),
                                                    tab.pairs.data(), 4);
    const __m512i odd = _mm512_slli_epi32(_mm512_and_si512(idx, _mm512_set1_epi32(1)), 4);
    const __m512i code = _mm512_srlv_epi32(pair, odd);
    const __m512i lanes = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(code));
    g = expand_codes(lanes, 0x0e0c0a0806040200ull, 3, tab.alphabet.data());
    return true;
}

template <size_t N>
inline bool iq3_codes(const CodeTable<3, uint32_t, N>& tab, const uint8_t* qs, __mmask32 upper, __m512i* g) {
    if (!tab.valid) return false;
    __m512i idx = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs)));
    if constexpr (N > 256) idx = _mm512_mask_add_epi16(idx, upper, idx, _mm512_set1_epi16(256));
    const __m512i codes = code_lookup<N>(tab.codes.data(), idx);
    // Amortize the bank lookups across two dot chunks. Place two 12-bit codes in each qword.
    const __m512i lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(codes));
    const __m512i hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(codes, 1));
    g[0] = expand_codes(lo, 0x1916131009060300ull, 7, tab.alphabet.data());
    g[1] = expand_codes(hi, 0x1916131009060300ull, 7, tab.alphabet.data());
    return true;
}

// ---- per format: 64 values (chunk j of a 256-value block) -> grid magnitudes, sign mask, scales
template <int TY> struct Fmt;

template <> struct Fmt<16> {   // IQ2_XXS: d, qs[32] u16
    static constexpr int bytes = 66;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * (ptrdiff_t) j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a1 & 127] | ((uint64_t) ksigns_iq2xs[(a1 >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a1 >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a1 >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[b1 & 127] << 32) | ((uint64_t) ksigns_iq2xs[(b1 >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(b1 >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(b1 >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<17> {   // IQ2_XS: d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int bytes = 74;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 2 + 16 * (ptrdiff_t) j;
        uint16_t v[8];
        std::memcpy(v, q, 16);
        bool decoded = false;
        if (use_code_table()) {
            static const CodeTable<2, uint64_t, 512> tab(iq2xs_grid);
            const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
            decoded = iq2_codes(tab, _mm_and_si128(words, _mm_set1_epi16(511)), g);
        }
        if (!decoded) g = _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        uint64_t s = 0;
        for (int l = 0; l < 8; ++l) s |= (uint64_t) ksigns_iq2xs[v[l] >> 9] << (8 * l);
        m = _cvtu64_mask64(s);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<22> {   // IQ2_S: d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = 82;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const int o = 8 * j;   // int, not ptrdiff_t: the wider product changed this decode's AVX-512 code
        const uint8_t* qs = b + 2 + o;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        bool decoded = false;
        if (use_code_table()) {
            static const CodeTable<2, uint64_t, 1024> tab(iq2s_grid);
            const __m128i lo = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs)));
            const __m128i hi = _mm_set_epi16((short) (h1 << 2), (short) (h1 << 4), (short) (h1 << 6), (short) (h1 << 8),
                                             (short) (h0 << 2), (short) (h0 << 4), (short) (h0 << 6), (short) (h0 << 8));
            decoded = iq2_codes(tab, _mm_or_si128(lo, _mm_and_si128(hi, _mm_set1_epi16(0x300))), g);
        }
        if (!decoded) g = _mm512_set_epi64((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                             (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        m = _cvtu64_mask64(u64(b + 2 + 32 + o));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct Fmt<18> {   // IQ3_XXS: d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int bytes = 98;
    static constexpr float K = 0.25f;
    static bool grids(const uint8_t* b, int j, __m512i* g) {
        static const CodeTable<3, uint32_t, 256> tab(iq3xxs_grid);
        return iq3_codes(tab, b + 2 + 16 * static_cast<ptrdiff_t>(j), 0, g);
    }
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool decoded = false) {
        const uint8_t* q = b + 2 + 16 * (ptrdiff_t) j;
        // E-2: one gather of the 16 grid words (the scalar lookups assembled with set_epi32 cost ~30 uops)
        if (!decoded) g = gather ? _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q))), iq3xxs_grid, 4)
                   : _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]], (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * (ptrdiff_t) j), c = u32(b + 2 + 64 + 8 * (ptrdiff_t) j + 4);
        const uint64_t s = (uint64_t) ksigns_iq2xs[a & 127] | ((uint64_t) ksigns_iq2xs[(a >> 7) & 127] << 8) |
                           ((uint64_t) ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint64_t) ksigns_iq2xs[(a >> 21) & 127] << 24) |
                           ((uint64_t) ksigns_iq2xs[c & 127] << 32) | ((uint64_t) ksigns_iq2xs[(c >> 7) & 127] << 40) |
                           ((uint64_t) ksigns_iq2xs[(c >> 14) & 127] << 48) | ((uint64_t) ksigns_iq2xs[(c >> 21) & 127] << 56);
        m = _cvtu64_mask64(s);
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<21> {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int bytes = 110;
    static constexpr float K = 1.0f;
    static bool grids(const uint8_t* b, int j, __m512i* g) {
        static const CodeTable<3, uint32_t, 512> tab(iq3s_grid);
        return iq3_codes(tab, b + 2 + 16 * static_cast<ptrdiff_t>(j), u32(b + 66 + 2 * static_cast<ptrdiff_t>(j)), g);
    }
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc, bool decoded = false) {
        const uint8_t* q = b + 2 + 16 * (ptrdiff_t) j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        if (!decoded && gather) {   // E-2: the 9-bit indices (the high bit from qh under a mask), one gather
            __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
            idx = _mm512_mask_add_epi32(idx, (__mmask16) (h0 | (h1 << 8)), idx, _mm512_set1_epi32(256));
            g = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
        } else if (!decoded) {
#define G3(k, h, kk) (int) iq3s_grid[q[(k)] | ((((h) >> (kk)) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1), G3(8, h1, 0),
                             G3(7, h0, 7), G3(6, h0, 6), G3(5, h0, 5), G3(4, h0, 4),
                             G3(3, h0, 3), G3(2, h0, 2), G3(1, h0, 1), G3(0, h0, 0));
#undef G3
        }
        m = _cvtu64_mask64(u64(b + 74 + 8 * (ptrdiff_t) j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct Fmt<23> {   // IQ4_XS: d, scales_h, scales_l[4], qs[128] - 136 B, 8 signed sub-scales
    // The same 16-value codebook as IQ4_NL (kvalues_iq4nl), a 32-value sub-block from 16 bytes of nibbles (the low
    // nibbles first, then the high ones).  Each of the eight 32-value sub-blocks carries its own signed 6-bit scale
    // (a nibble of scales_l and two bits of scales_h, less 32), which folds into the int16 operand of madd_epi16 as in
    // the AVX-2 kernel (iq_avx2.cpp's Fmt32<23>); the codebook's sign becomes the activation's mask.
    static constexpr int bytes = 136;
    static constexpr float K = 1.0f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const __m512i tab = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl)));
        // int, not ptrdiff_t: the wider products changed this decode's AVX-512 code
        const int o0 = 16 * (2 * j), o1 = 16 * (2 * j + 1);
        __m512i q;
        if (use_code_table()) {
            const __m512i packed = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 8 + o0)));
            const __m512i lanes = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3), packed);
            constexpr long long low = 0x3830282018100800ll, high = 0x3c342c241c140c04ll;
            const __m512i ctl = _mm512_setr_epi64(low, low, high, high, low, low, high, high);
            q = _mm512_shuffle_epi8(tab, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, lanes), _mm512_set1_epi8(15)));
        } else {
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + o0));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 + o1));
            const __m128i m4 = _mm_set1_epi8(0x0f);
            const __m256i h0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4), _mm_and_si128(q0, m4));
            const __m256i h1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4), _mm_and_si128(q1, m4));
            const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
            q = _mm512_permutexvar_epi8(idx, tab);
        }
        g = _mm512_abs_epi8(q);
        m = _mm512_movepi8_mask(q);
        const int H0 = 2 * j, H1 = H0 + 1;
        const uint8_t l = b[4 + j];
        const uint16_t h = u16(b + 2);
        const int s0 = ((l & 15) | ((h >> (2 * H0) & 3) << 4)) - 32;
        const int s1 = ((l >> 4) | ((h >> (2 * H1) & 3) << 4)) - 32;
        sc = scales4(s0, s0, s1, s1);
    }
};

template <> struct Fmt<19> {   // IQ1_S: d, qs[32], qh[8] u16 (50 B; 64 values = 2 halves per chunk j)
    static constexpr int bytes = 50;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const int ib0 = 2 * j, ib1 = ib0 + 1;
        const uint8_t* q0 = b + 2 + 4 * (ptrdiff_t) ib0;
        const uint8_t* q1 = b + 2 + 4 * (ptrdiff_t) ib1;
        const uint32_t h0 = u16(b + 34 + 2 * (ptrdiff_t) ib0);
        const uint32_t h1 = u16(b + 34 + 2 * (ptrdiff_t) ib1);
        const __m512i v = _mm512_set_epi64((long long) iq1s_grid[q1[3] | (((h1 >> 9) & 7) << 8)],
                                           (long long) iq1s_grid[q1[2] | (((h1 >> 6) & 7) << 8)],
                                           (long long) iq1s_grid[q1[1] | (((h1 >> 3) & 7) << 8)],
                                           (long long) iq1s_grid[q1[0] | ((h1 & 7) << 8)],
                                           (long long) iq1s_grid[q0[3] | (((h0 >> 9) & 7) << 8)],
                                           (long long) iq1s_grid[q0[2] | (((h0 >> 6) & 7) << 8)],
                                           (long long) iq1s_grid[q0[1] | (((h0 >> 3) & 7) << 8)],
                                           (long long) iq1s_grid[q0[0] | ((h0 & 7) << 8)]);
        constexpr uint64_t kPos = 0x0101010101010101ull;
        constexpr uint64_t kNeg = 0xFFFFFFFFFFFFFFFFull;
        const long long d0 = (long long) ((h0 & 0x8000u) ? kNeg : kPos);
        const long long d1 = (long long) ((h1 & 0x8000u) ? kNeg : kPos);
        const __m512i dv = _mm512_set_epi64(d1, d1, d1, d1, d0, d0, d0, d0);
        const __m512i v2 = _mm512_add_epi8(v, v), v4 = _mm512_add_epi8(v2, v2);
        const __m512i v8 = _mm512_add_epi8(_mm512_add_epi8(v4, v4), dv);
        g = _mm512_abs_epi8(v8);
        m = _mm512_movepi8_mask(v8);
        const int s0 = 2 * (int) ((h0 >> 12) & 7) + 1;
        const int s1 = 2 * (int) ((h1 >> 12) & 7) + 1;
        sc = scales4(s0, s0, s1, s1);
    }
};

template <> struct Fmt<29> {   // IQ1_M: qs[32], qh[16], scales[8] (56 B; FP16 d spread in scales[0..3] top nibbles)
    static constexpr int bytes = 56;
    static constexpr float K = 0.125f;
    static inline void decode(const uint8_t* b, int j, __m512i& g, __mmask64& m, __m512i& sc) {
        const uint8_t* q = b + 8 * (ptrdiff_t) j;
        const uint8_t* qh = b + 32 + 4 * (ptrdiff_t) j;
        const __m512i v = _mm512_set_epi64((long long) iq1s_grid[q[7] | (((qh[3] >> 4) & 7) << 8)],
                                           (long long) iq1s_grid[q[6] | ((qh[3] & 7) << 8)],
                                           (long long) iq1s_grid[q[5] | (((qh[2] >> 4) & 7) << 8)],
                                           (long long) iq1s_grid[q[4] | ((qh[2] & 7) << 8)],
                                           (long long) iq1s_grid[q[3] | (((qh[1] >> 4) & 7) << 8)],
                                           (long long) iq1s_grid[q[2] | ((qh[1] & 7) << 8)],
                                           (long long) iq1s_grid[q[1] | (((qh[0] >> 4) & 7) << 8)],
                                           (long long) iq1s_grid[q[0] | ((qh[0] & 7) << 8)]);
        constexpr uint64_t kPos = 0x0101010101010101ull;
        constexpr uint64_t kNeg = 0xFFFFFFFFFFFFFFFFull;
        const __m512i dv = _mm512_set_epi64((long long) ((qh[3] & 0x80u) ? kNeg : kPos),
                                            (long long) ((qh[3] & 0x08u) ? kNeg : kPos),
                                            (long long) ((qh[2] & 0x80u) ? kNeg : kPos),
                                            (long long) ((qh[2] & 0x08u) ? kNeg : kPos),
                                            (long long) ((qh[1] & 0x80u) ? kNeg : kPos),
                                            (long long) ((qh[1] & 0x08u) ? kNeg : kPos),
                                            (long long) ((qh[0] & 0x80u) ? kNeg : kPos),
                                            (long long) ((qh[0] & 0x08u) ? kNeg : kPos));
        const __m512i v2 = _mm512_add_epi8(v, v), v4 = _mm512_add_epi8(v2, v2);
        const __m512i v8 = _mm512_add_epi8(_mm512_add_epi8(v4, v4), dv);
        g = _mm512_abs_epi8(v8);
        m = _mm512_movepi8_mask(v8);
        const uint16_t scj = u16(b + 48 + 2 * (ptrdiff_t) j);
        sc = scales4(2 * (int) (scj & 7) + 1, 2 * (int) ((scj >> 3) & 7) + 1,
                     2 * (int) ((scj >> 6) & 7) + 1, 2 * (int) ((scj >> 9) & 7) + 1);
    }
};

// XESTRATA_IQ_GATHER=auto (unset): the two decodes, gather and scalar lookups, on 256 blocks of each IQ3 format, in
// turn after a warm-up; the gather is taken when it is 2% faster.  The margin keeps a start from moving the choice
// where the two are close, and the difference the gather makes is 3-5%: one instruction on some cores, microcode on
// others, which a CPU's name does not say.
bool iq3_gather_probe() {
    constexpr int kBlocks = 256, kReps = 64;
    static uint8_t blocks18[kBlocks * Fmt<18>::bytes], blocks21[kBlocks * Fmt<21>::bytes];
    static bool filled = false;
    if (!filled) {
        uint32_t x = 2463534242u;
        for (uint8_t& c : blocks18) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; c = (uint8_t) x; }
        for (uint8_t& c : blocks21) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; c = (uint8_t) x; }
        filled = true;
    }
    static volatile int64_t sink = 0;
    auto time = [](bool g) {
        gather = g;
        __m512i acc = _mm512_setzero_si512();
        auto pass = [&acc]() {
            for (int b = 0; b < kBlocks; ++b)
                for (int j = 0; j < 4; ++j) {
                    __m512i gg, sc;
                    __mmask64 m;
                    Fmt<18>::decode(blocks18 + (size_t) b * Fmt<18>::bytes, j, gg, m, sc);
                    acc = _mm512_add_epi64(acc, gg);
                    Fmt<21>::decode(blocks21 + (size_t) b * Fmt<21>::bytes, j, gg, m, sc);
                    acc = _mm512_add_epi64(acc, gg);
                }
        };
        for (int w = 0; w < 4; ++w) pass();   // the clocks up
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < kReps; ++r) pass();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        sink += _mm512_reduce_add_epi64(acc);
        return us;
    };
    const double scalar = std::min(time(false), time(false));
    const double gathered = std::min(time(true), time(true));
    gather = false;
    const bool on = gathered * 1.02 < scalar;
    std::fprintf(stderr, "xestrata: the IQ3 decode: AVX-512 gather %.0f us, scalar lookups %.0f us (%d blocks x 4; "
                         "XESTRATA_IQ_GATHER=0/1 picks one)\n", gathered, scalar, kBlocks);
    return on;
}

void iq3_gather_decide() {
    static const bool once = [] {
        const int v = strata::env_auto("IQ_GATHER");
        gather = v >= 0 ? v == 1 : iq3_gather_probe();
        return true;
    }();
    (void) once;
}

// prefetch_ahead: E-2's software prefetch distance in bytes (iq_prefetch_bytes, STRATA_IQ_PREFETCH; 0 = off): -2-3%
// gate/up time on IQ3_S decode (the rows are read at ~30 GB/s by 6 cores, near what DDR5 with 4 KB pages gives: the
// pool is memory-bound)
template <int TY, int NT>
inline void row_dot(const uint8_t* row, int nblocks, const block_q8_K* const* y, float* res, int prefetch_ahead) {
    __m512 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t* blk = row + (size_t) i * Fmt<TY>::bytes;
        // E-2: the weight rows stream from DRAM (4 KB pages when large pages are refused): ask for the bytes a few
        // blocks ahead (the next row's start included) before the decode needs them
        if (prefetch_ahead > 0) {
            const uint8_t* ahead = blk + (size_t) prefetch_ahead;
            _mm_prefetch((const char*) ahead, _MM_HINT_T0);
            _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
        }
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) acci[t] = _mm512_setzero_si512();
        auto dot_chunk = [&](int j, __m512i g, __mmask64 m, __m512i sc) {
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * (ptrdiff_t) j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_add_epi32(acci[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
            }
        };
        if constexpr (TY == 18 || TY == 21) {
            for (int j = 0; j < 4; j += 2) {
                __m512i g[2]{};
                const bool decoded = use_code_table() && Fmt<TY>::grids(blk, j, g);
                for (int k = 0; k < 2; ++k) {
                    __m512i sc;
                    __mmask64 m;
                    Fmt<TY>::decode(blk, j + k, g[k], m, sc, decoded);
                    dot_chunk(j + k, g[k], m, sc);
                }
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                __m512i g, sc;
                __mmask64 m;
                Fmt<TY>::decode(blk, j, g, m, sc);
                dot_chunk(j, g, m, sc);
            }
        }
        const float dx = block_d<TY>(blk) * Fmt<TY>::K;
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm512_fmadd_ps(_mm512_set1_ps(dx * y[t][i].d), _mm512_cvtepi32_ps(acci[t]), accf[t]);
    }
    for (int t = 0; t < NT; ++t) res[t] = _mm512_reduce_add_ps(accf[t]);
}

bool ab_cpu_moe_4row() {
    static const bool on = [] {
        if (const char* all = strata::env_get("AB_ALL"))
            if (all[0] != '\0' && std::strtol(all, nullptr, 10) == 0) return false;
        if (const char* e = strata::env_get("AB_CPU_MOE_4ROW"))
            if (e[0] != '\0') return std::strtol(e, nullptr, 10) != 0;
        return true;
    }();
    return on;
}

// Single-token (NT == 1) 4-row unrolled AVX-512 dot: loads each 64-value activation chunk once across 4 weight rows,
// cutting activation loads to 1/4 while preserving exact per-row integer and FMA order.
template <int TY>
inline void row_dot4_t1(const uint8_t* row0, const uint8_t* row1, const uint8_t* row2, const uint8_t* row3,
                        int nblocks, const block_q8_K* y, float* res4, int prefetch_ahead) {
    __m512 accf0 = _mm512_setzero_ps(), accf1 = _mm512_setzero_ps();
    __m512 accf2 = _mm512_setzero_ps(), accf3 = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const size_t boff = (size_t) i * Fmt<TY>::bytes;
        const uint8_t* blk[4] = {row0 + boff, row1 + boff, row2 + boff, row3 + boff};
        if (prefetch_ahead > 0) {
            for (int r = 0; r < 4; ++r) {
                const uint8_t* ahead = blk[r] + (size_t) prefetch_ahead;
                _mm_prefetch((const char*) ahead, _MM_HINT_T0);
                _mm_prefetch((const char*) ahead + 64, _MM_HINT_T0);
            }
        }
        __m512i acci[4] = {zero, zero, zero, zero};
        auto dot_row = [&](int r, __m512i yv, __m512i g, __mmask64 m, __m512i sc) {
            const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
            acci[r] = _mm512_add_epi32(acci[r], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
        };
        if constexpr (TY == 18 || TY == 21) {
            for (int j = 0; j < 4; j += 2) {
                const __m512i yv0 = _mm512_loadu_si512((const void*) (y[i].qs + 64 * (ptrdiff_t) j));
                const __m512i yv1 = _mm512_loadu_si512((const void*) (y[i].qs + 64 * (ptrdiff_t) (j + 1)));
                for (int r = 0; r < 4; ++r) {
                    __m512i g[2]{};
                    const bool decoded = use_code_table() && Fmt<TY>::grids(blk[r], j, g);
                    __m512i sc;
                    __mmask64 m;
                    Fmt<TY>::decode(blk[r], j, g[0], m, sc, decoded);
                    dot_row(r, yv0, g[0], m, sc);
                    Fmt<TY>::decode(blk[r], j + 1, g[1], m, sc, decoded);
                    dot_row(r, yv1, g[1], m, sc);
                }
            }
        } else {
            for (int j = 0; j < 4; ++j) {
                const __m512i yv = _mm512_loadu_si512((const void*) (y[i].qs + 64 * (ptrdiff_t) j));
                for (int r = 0; r < 4; ++r) {
                    __m512i g, sc;
                    __mmask64 m;
                    Fmt<TY>::decode(blk[r], j, g, m, sc);
                    dot_row(r, yv, g, m, sc);
                }
            }
        }
        const float yd = y[i].d;
        accf0 = _mm512_fmadd_ps(_mm512_set1_ps((block_d<TY>(blk[0]) * Fmt<TY>::K) * yd),
                                _mm512_cvtepi32_ps(acci[0]), accf0);
        accf1 = _mm512_fmadd_ps(_mm512_set1_ps((block_d<TY>(blk[1]) * Fmt<TY>::K) * yd),
                                _mm512_cvtepi32_ps(acci[1]), accf1);
        accf2 = _mm512_fmadd_ps(_mm512_set1_ps((block_d<TY>(blk[2]) * Fmt<TY>::K) * yd),
                                _mm512_cvtepi32_ps(acci[2]), accf2);
        accf3 = _mm512_fmadd_ps(_mm512_set1_ps((block_d<TY>(blk[3]) * Fmt<TY>::K) * yd),
                                _mm512_cvtepi32_ps(acci[3]), accf3);
    }
    res4[0] = _mm512_reduce_add_ps(accf0);
    res4[1] = _mm512_reduce_add_ps(accf1);
    res4[2] = _mm512_reduce_add_ps(accf2);
    res4[3] = _mm512_reduce_add_ps(accf3);
}

template <int TY, int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, float* const* ff,
             int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int nb = n / QK_K;
    const float lim = expert_swiglu_limit();
    const int pf = iq_prefetch_bytes();
    if constexpr (NT == 1) {
        if (ab_cpu_moe_4row()) {
            int r = r0;
            for (; r + 1 < r1; r += 2) {
                float gu4[4];
                row_dot4_t1<TY>(blob + (size_t) r * gu_row, blob + (size_t) (r + 1) * gu_row,
                                blob + up_off + (size_t) r * gu_row, blob + up_off + (size_t) (r + 1) * gu_row,
                                nb, y[0], gu4, pf);
                ff[0][r] = swiglu_host(gu4[0], gu4[2], lim);
                ff[0][r + 1] = swiglu_host(gu4[1], gu4[3], lim);
            }
            for (; r < r1; ++r) {
                float g1[1], u1[1];
                row_dot<TY, 1>(blob + (size_t) r * gu_row, nb, y, g1, pf);
                row_dot<TY, 1>(blob + up_off + (size_t) r * gu_row, nb, y, u1, pf);
                ff[0][r] = swiglu_host(g1[0], u1[0], lim);
            }
            return;
        }
    }
    float g[NT], u[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(blob + (size_t) r * gu_row, nb, y, g, pf);
        row_dot<TY, NT>(blob + up_off + (size_t) r * gu_row, nb, y, u, pf);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu_host(g[t], u[t], lim);
    }
}

template <int TY, int NT>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    const int pf = iq_prefetch_bytes();
    if constexpr (NT == 1) {
        if (ab_cpu_moe_4row()) {
            const int nb = n / QK_K;
            int r = r0;
            for (; r + 3 < r1; r += 4) {
                float res4[4];
                row_dot4_t1<TY>(w + (size_t) r * row_bytes, w + (size_t) (r + 1) * row_bytes,
                                w + (size_t) (r + 2) * row_bytes, w + (size_t) (r + 3) * row_bytes,
                                nb, y[0], res4, pf);
                out[0][r] = res4[0];
                out[0][r + 1] = res4[1];
                out[0][r + 2] = res4[2];
                out[0][r + 3] = res4[3];
            }
            for (; r < r1; ++r) {
                float res[1];
                row_dot<TY, 1>(w + (size_t) r * row_bytes, nb, y, res, pf);
                out[0][r] = res[0];
            }
            return;
        }
    }
    float res[NT];
    for (int r = r0; r < r1; ++r) {
        row_dot<TY, NT>(w + (size_t) r * row_bytes, n / QK_K, y, res, pf);
        for (int t = 0; t < NT; ++t) out[t][r] = res[t];
    }
}

template <int TY>
void gu_rows_nt(int nt, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                float* const* ff, int r0, int r1) {
    switch (nt) {
        case 1: gu_rows<TY, 1>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 2: gu_rows<TY, 2>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 3: gu_rows<TY, 3>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 4: gu_rows<TY, 4>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 5: gu_rows<TY, 5>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 6: gu_rows<TY, 6>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 7: gu_rows<TY, 7>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 8: gu_rows<TY, 8>(blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 8) {
            const int k = nt - t0 < 8 ? nt - t0 : 8;
            gu_rows_nt<TY>(k, blob, gu_row, up_off, n, act + t0, ff + t0, r0, r1);
        }
    }
}

template <int TY>
void dot_rows_nt(int nt, const uint8_t* w, size_t row_bytes, int n, const void* const* act, float* const* out, int r0,
                 int r1) {
    switch (nt) {
        case 1: dot_rows<TY, 1>(w, row_bytes, n, act, out, r0, r1); break;
        case 2: dot_rows<TY, 2>(w, row_bytes, n, act, out, r0, r1); break;
        case 3: dot_rows<TY, 3>(w, row_bytes, n, act, out, r0, r1); break;
        case 4: dot_rows<TY, 4>(w, row_bytes, n, act, out, r0, r1); break;
        default: for (int t0 = 0; t0 < nt; t0 += 4) {
            const int k = nt - t0 < 4 ? nt - t0 : 4;
            dot_rows_nt<TY>(k, w, row_bytes, n, act + t0, out + t0, r0, r1);
        }
    }
}

}  // namespace

void iq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (!use_code_table() && (type == 18 || type == 21)) iq3_gather_decide();
    switch (type) {
        case 16: gu_rows_nt<16>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 17: gu_rows_nt<17>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 18: gu_rows_nt<18>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 19: gu_rows_nt<19>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 21: gu_rows_nt<21>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 22: gu_rows_nt<22>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 23: gu_rows_nt<23>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        case 29: gu_rows_nt<29>(nt, blob, gu_row, up_off, n, act, ff, r0, r1); break;
        default: break;
    }
}

void iq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (!use_code_table() && (type == 18 || type == 21)) iq3_gather_decide();
    switch (type) {
        case 16: dot_rows_nt<16>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 17: dot_rows_nt<17>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 18: dot_rows_nt<18>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 19: dot_rows_nt<19>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 21: dot_rows_nt<21>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 22: dot_rows_nt<22>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 23: dot_rows_nt<23>(nt, w, row_bytes, n, act, out, r0, r1); break;
        case 29: dot_rows_nt<29>(nt, w, row_bytes, n, act, out, r0, r1); break;
        default: break;
    }
}

}  // namespace strata::kernels::cpu
