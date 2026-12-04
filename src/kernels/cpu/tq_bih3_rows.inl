// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Included in tq_avx2.cpp for AVX2, AVX-VNNI and AVX-512 VNNI.  All three keep the scalar kernel's four
// independent Q8_0 sums and the same ordered float operations.

// Direct-load 16 states (half c = 0 or 1) as 16 unsigned 15-bit words with zero stack copy.
// KIND 0: k == 8 (32 B/blk), KIND 1: k >= 4 && k != 8 (16..56 B/blk), KIND 2: k == 2 || k == 3 (8 or 12 B/blk).
template <int KIND> BIH3_FN inline
__m256i states16_direct(const uint8_t* code, int k, int c, const Bih3Plan& p) {
    if constexpr (KIND == 0) {
        const int step = c * 16;
        const __m128i cur = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + step));
        const __m128i prev = step == 0 ? _mm_or_si128(_mm_slli_si128(cur, 1), _mm_cvtsi32_si128(code[31]))
                                       : _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + step - 1));
        const __m256i pairs = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(cur, prev)),
                                                      _mm_unpackhi_epi8(cur, prev), 1);
        return _mm256_and_si256(pairs, _mm256_set1_epi16(0x7fff));
    }
    const __m256i mask15 = _mm256_set1_epi32(0x7fff);
    if constexpr (KIND == 2) {
        __m128i f = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(code));
        if (k == 3) f = _mm_insert_epi32(f, (int) tq_ld32(code + 8), 2);
        const __m256i fv = _mm256_broadcastsi128_si256(f);
        const int g0 = 2 * c, g1 = 2 * c + 1;
        const __m256i s0 = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_shuffle_epi8(fv, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shuf[g0]))),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shift[g0]))),
            mask15);
        const __m256i s1 = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_shuffle_epi8(fv, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shuf[g1]))),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shift[g1]))),
            mask15);
        return _mm256_permute4x64_epi64(_mm256_packus_epi32(s0, s1), 0xD8);
    }
    // KIND == 1: k >= 4 && k != 8 (blk_bytes = 4 * k >= 16). Only g == 0 wraps around blk_bytes.
    const int g0 = 2 * c, g1 = 2 * c + 1;
    __m256i b0;
    if (c == 0) {
        const __m256i ev = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + p.base[0])));
        const __m256i fv = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(code)));
        b0 = _mm256_or_si256(
            _mm256_shuffle_epi8(ev, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shuf[0]))),
            _mm256_shuffle_epi8(fv, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shuf0_f))));
    } else {
        const __m256i v0 = _mm256_broadcastsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + p.base[g0])));
        b0 = _mm256_shuffle_epi8(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shuf[g0])));
    }
    const __m256i s0 = _mm256_and_si256(
        _mm256_srlv_epi32(b0, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shift[g0]))), mask15);
    const __m256i v1 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + p.base[g1])));
    const __m256i s1 = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_shuffle_epi8(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shuf[g1]))),
                          _mm256_load_si256(reinterpret_cast<const __m256i*>(p.shift[g1]))),
        mask15);
    return _mm256_permute4x64_epi64(_mm256_packus_epi32(s0, s1), 0xD8);
}

// Byte shuffle masks extracting stride-4 int8s from a 32-byte Q8_0 payload into dword 0 of each 128-bit lane.
constexpr uint8_t bih3_bshuf[4][32] = {
    {0, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
     0, 4, 8, 12, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
    {1, 5, 9, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
     1, 5, 9, 13, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
    {2, 6, 10, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
     2, 6, 10, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
    {3, 7, 11, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
     3, 7, 11, 15, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80}};

// Gather 16 stride-4 int8s from two 32-byte Q8_0 payloads (64 activations) for weight kind g.
BIH3_FN inline __m128i gather16_i8(__m256i q0, __m256i q1, int g) {
    const __m256i m = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bih3_bshuf[g]));
    const __m256i u = _mm256_unpacklo_epi32(_mm256_shuffle_epi8(q0, m), _mm256_shuffle_epi8(q1, m));
    return _mm_unpacklo_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
}

BIH3_FN inline __m128 load_q8_scales4(const uint8_t* p) {
    return _mm_setr_ps(tq_half_to_float(tq_ld16(p + 0)), tq_half_to_float(tq_ld16(p + 34)),
                       tq_half_to_float(tq_ld16(p + 68)), tq_half_to_float(tq_ld16(p + 102)));
}

#if BIH3_MODE != 2
// The AVX2 / AVX-VNNI copies spend their width on 16 states at once and keep the weights weight-major: the
// four 32-bit products become pairs of 16-bit halves (VPMULLW / VPMULHUW, three 16-bit products per constant:
// s is 15 bits, so s*C = mullo(s,C_lo) + (mulhi_u(s,C_lo) + mullo(s,C_hi))<<16), the three byte planes are two
// 16-bit shifts and one AND per product, and the weights are 16-bit sums - no 32-bit planes, no VPMULLD, no
// pack to activation order.  The dot reads the activations transposed directly from Q8_0 payloads into
// weight-major order (qtrans_q8, once per call and block, amortised over the rows); two VPHADDD and one
// interleave leave the four exact Q8_0 sub-block sums in lane order.
BIH3_FN inline void qtrans_q8_64(const uint8_t* p, __m256i* qT) {
    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 36));
    for (int g = 0; g < 4; ++g) qT[g] = _mm256_cvtepi8_epi16(gather16_i8(q0, q1, g));
}

// 16 states yield w0..w3: weight g of the 16 states, signed 16-bit, activation value (sum - 384).
BIH3_FN inline void weights16(__m256i s, __m256i& w0, __m256i& w1, __m256i& w2, __m256i& w3) {
    const __m256i la = _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0x79b1));
    const __m256i ha = _mm256_add_epi16(_mm256_mulhi_epu16(s, _mm256_set1_epi16((short) 0x79b1)),
                                        _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0x9e37)));
    const __m256i lb = _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0xca6b));
    const __m256i hb = _mm256_add_epi16(_mm256_mulhi_epu16(s, _mm256_set1_epi16((short) 0xca6b)),
                                        _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0x85eb)));
    const __m256i lc = _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0xae35));
    const __m256i hc = _mm256_add_epi16(_mm256_mulhi_epu16(s, _mm256_set1_epi16((short) 0xae35)),
                                        _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0xc2b2)));
    const __m256i ld = _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0xeb2f));
    const __m256i hd = _mm256_add_epi16(_mm256_mulhi_epu16(s, _mm256_set1_epi16((short) 0xeb2f)),
                                        _mm256_mullo_epi16(s, _mm256_set1_epi16((short) 0x27d4)));
    const __m256i mask = _mm256_set1_epi16(255), centre = _mm256_set1_epi16(384);
    const __m256i a1 = _mm256_srli_epi16(la, 8), a2 = _mm256_and_si256(ha, mask), a3 = _mm256_srli_epi16(ha, 8);
    const __m256i b1 = _mm256_srli_epi16(lb, 8), b2 = _mm256_and_si256(hb, mask), b3 = _mm256_srli_epi16(hb, 8);
    const __m256i c1 = _mm256_srli_epi16(lc, 8), c2 = _mm256_and_si256(hc, mask), c3 = _mm256_srli_epi16(hc, 8);
    const __m256i d1 = _mm256_srli_epi16(ld, 8), d2 = _mm256_and_si256(hd, mask), d3 = _mm256_srli_epi16(hd, 8);
    w0 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a1, b2), c3), centre);
    w1 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a2, b3), d1), centre);
    w2 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(a3, c1), d2), centre);
    w3 = _mm256_sub_epi16(_mm256_add_epi16(_mm256_add_epi16(b1, c2), d3), centre);
}
#else
// The AVX-512 copy takes the same 16-bit-word form as the AVX2 / AVX-VNNI copies, 32 states (one whole
// 128-weight block) at a time in ZMM: three VPMULLW/VPMULHUW per constant, the byte planes as 16-bit shifts
// and ANDs, the weights weight-major, the activations transposed directly from Q8_0 payloads once per call
// and block (qtrans512_q8_128), and two in-lane permute+add folds plus one VPERMD leave the four Q8_0
// sub-block sums in lane order (AVX-512 has no VPHADDD).
// No VBMI: the condition is AVX-512 F/BW/VL/VNNI (cpu_avx512_latent_ok), so AVX-512 CPUs without VBMI
// run it too.
BIH3_FN inline void qtrans512_q8_128(const uint8_t* p, __m512i* qT) {
    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 36));
    const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 70));
    const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 104));
    for (int g = 0; g < 4; ++g) {
        const __m128i lo = gather16_i8(q0, q1, g);
        const __m128i hi = gather16_i8(q2, q3, g);
        qT[g] = _mm512_cvtepi8_epi16(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1));
    }
}

// 32 states as 32 unsigned 15-bit words directly from `code` (zero stack copy).
template <int KIND> BIH3_FN inline
__m512i states32_direct(const uint8_t* code, int k, const Bih3Plan& plan) {
    if constexpr (KIND == 0) {
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code));
        const __m128i c0 = _mm256_castsi256_si128(c);
        const __m128i p0 = _mm_or_si128(_mm_slli_si128(c0, 1), _mm_cvtsi32_si128(code[31]));
        const __m128i p1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code + 15));
        const __m256i p = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);
        const __m256i lo = _mm256_unpacklo_epi8(c, p), hi = _mm256_unpackhi_epi8(c, p);
        // the 256-bit unpacks interleave within lanes: [s0-7 | s16-23] and [s8-15 | s24-31]; the two
        // vperm2i128 put the four 8-state groups back in order
        const __m256i l01 = _mm256_permute2x128_si256(lo, hi, 0x20);
        const __m256i l23 = _mm256_permute2x128_si256(lo, hi, 0x31);
        const __m512i pairs = _mm512_inserti64x4(_mm512_castsi256_si512(l01), l23, 1);
        return _mm512_and_si512(pairs, _mm512_set1_epi16(0x7fff));
    }
    const __m256i lo16 = states16_direct<KIND>(code, k, 0, plan);
    const __m256i hi16 = states16_direct<KIND>(code, k, 1, plan);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo16), hi16, 1);
}

// 32 states yield w0..w3: weight g of the 32 states, signed 16-bit, activation value (sum - 384).
BIH3_FN inline void weights32(__m512i s, __m512i& w0, __m512i& w1, __m512i& w2, __m512i& w3) {
    const __m512i la = _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0x79b1));
    const __m512i ha = _mm512_add_epi16(_mm512_mulhi_epu16(s, _mm512_set1_epi16((short) 0x79b1)),
                                        _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0x9e37)));
    const __m512i lb = _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0xca6b));
    const __m512i hb = _mm512_add_epi16(_mm512_mulhi_epu16(s, _mm512_set1_epi16((short) 0xca6b)),
                                        _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0x85eb)));
    const __m512i lc = _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0xae35));
    const __m512i hc = _mm512_add_epi16(_mm512_mulhi_epu16(s, _mm512_set1_epi16((short) 0xae35)),
                                        _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0xc2b2)));
    const __m512i ld = _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0xeb2f));
    const __m512i hd = _mm512_add_epi16(_mm512_mulhi_epu16(s, _mm512_set1_epi16((short) 0xeb2f)),
                                        _mm512_mullo_epi16(s, _mm512_set1_epi16((short) 0x27d4)));
    const __m512i mask = _mm512_set1_epi16(255), centre = _mm512_set1_epi16(384);
    const __m512i a1 = _mm512_srli_epi16(la, 8), a2 = _mm512_and_si512(ha, mask), a3 = _mm512_srli_epi16(ha, 8);
    const __m512i b1 = _mm512_srli_epi16(lb, 8), b2 = _mm512_and_si512(hb, mask), b3 = _mm512_srli_epi16(hb, 8);
    const __m512i c1 = _mm512_srli_epi16(lc, 8), c2 = _mm512_and_si512(hc, mask), c3 = _mm512_srli_epi16(hc, 8);
    const __m512i d1 = _mm512_srli_epi16(ld, 8), d2 = _mm512_and_si512(hd, mask), d3 = _mm512_srli_epi16(hd, 8);
    w0 = _mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(a1, b2), c3), centre);
    w1 = _mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(a2, b3), d1), centre);
    w2 = _mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(a3, c1), d2), centre);
    w3 = _mm512_sub_epi16(_mm512_add_epi16(_mm512_add_epi16(b1, c2), d3), centre);
}
#endif

// Evaluate one weight row against all NT tokens using pre-transposed activations `qT` (block-major layout,
// avoiding 16 KiB power-of-2 L1 set-aliasing across tokens).
template <int NT, int KIND> BIH3_FN inline
void eval_row(const uint8_t* row, int k, int nb, const Bih3Plan& plan, const __m128 (*d_act)[NT],
#if BIH3_MODE == 2
              const __m512i (*qT)[NT][4],
#else
              const __m256i (*qT)[2][NT][4],
#endif
              const uint8_t* qr, const float* colsc, const float* p2, float rowbase, float* dst) {
    constexpr int nt = NT;
    __m128 acc[NT];
    for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
    const size_t blk_bytes = (size_t) 4 * (size_t) k;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* code = row + (size_t) b * blk_bytes;
        const float scale = colsc[b] * p2[(qr[b >> 2] >> (2 * (b & 3))) & 3];
#if BIH3_MODE == 2
        const __m512i s = states32_direct<KIND>(code, k, plan);
        __m512i w0, w1, w2, w3;
        weights32(s, w0, w1, w2, w3);
        const __m512i adj = _mm512_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
        const __m512i pair = _mm512_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        const __m512i fold = _mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        for (int t = 0; t < nt; ++t) {
            const __m512i* qt = qT[b][t];
            __m512i lo, hi;
            __asm__("vpmaddwd %3, %1, %0\n\tvpdpwssd %4, %2, %0"
                    : "=&x"(lo) : "x"(w0), "x"(w1), "m"(qt[0]), "m"(qt[1]));
            __asm__("vpmaddwd %3, %1, %0\n\tvpdpwssd %4, %2, %0"
                    : "=&x"(hi) : "x"(w2), "x"(w3), "m"(qt[2]), "m"(qt[3]));
            const __m512i sums = _mm512_add_epi32(lo, hi);
            const __m512i pairs = _mm512_add_epi32(sums, _mm512_permutexvar_epi32(adj, sums));
            const __m512i quad = _mm512_add_epi32(pairs, _mm512_permutexvar_epi32(pair, pairs));
            const __m128i dot = _mm_slli_epi32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(fold, quad)), 6);
            const __m128 sc = _mm_mul_ps(_mm_set1_ps(scale), d_act[b][t]);
            acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(dot), sc, acc[t]);
        }
#else
        __m256i sums[NT][2];
        for (int c = 0; c < 2; ++c) {
            const __m256i s = states16_direct<KIND>(code, k, c, plan);
            __m256i w0, w1, w2, w3;
            weights16(s, w0, w1, w2, w3);
            for (int t = 0; t < nt; ++t) {
                const __m256i* qt = qT[b][c][t];
#if BIH3_MODE == 1
                __m256i lo, hi;
                __asm__("vpmaddwd %3, %1, %0\n\t%{vex%} vpdpwssd %4, %2, %0"
                        : "=&x"(lo) : "x"(w0), "x"(w1), "m"(qt[0]), "m"(qt[1]));
                __asm__("vpmaddwd %3, %1, %0\n\t%{vex%} vpdpwssd %4, %2, %0"
                        : "=&x"(hi) : "x"(w2), "x"(w3), "m"(qt[2]), "m"(qt[3]));
                sums[t][c] = _mm256_add_epi32(lo, hi);
#else
                sums[t][c] = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(w0, qt[0]), _mm256_madd_epi16(w1, qt[1])),
                    _mm256_add_epi32(_mm256_madd_epi16(w2, qt[2]), _mm256_madd_epi16(w3, qt[3])));
#endif
            }
        }
        for (int t = 0; t < nt; ++t) {
            const __m256i pairs = _mm256_hadd_epi32(sums[t][0], sums[t][1]);
            const __m256i quad = _mm256_hadd_epi32(pairs, pairs);
            const __m256i ordered = _mm256_unpacklo_epi32(quad, _mm256_permute2x128_si256(quad, quad, 0x01));
            const __m128i dot = _mm_slli_epi32(_mm256_castsi256_si128(ordered), 6);
            const __m128 sc = _mm_mul_ps(_mm_set1_ps(scale), d_act[b][t]);
            acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(dot), sc, acc[t]);
        }
#endif
    }
    for (int t = 0; t < nt; ++t) {
        alignas(16) float v[4];
        _mm_store_ps(v, acc[t]);
        dst[t] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.f / 8192.f) * rowbase;
    }
}

template <int NT, int KIND> BIH3_FN inline
void rows_loop(const uint8_t* w, size_t row_bytes, int k, int nb, const Bih3Plan& plan, const __m128 (*d_act)[NT],
#if BIH3_MODE == 2
               const __m512i (*qT)[NT][4],
#else
               const __m256i (*qT)[2][NT][4],
#endif
               const float* colsc, float* const* out, int r0, int r1, const TqR1q2Scales& scales) {
    for (int r = r0; r < r1; ++r) {
        float vals[NT];
        const float rowbase = tq_half_to_float(tq_ld16(scales.rowbase + 2 * (size_t) r));
        eval_row<NT, KIND>(w + (size_t) r * row_bytes, k, nb, plan, d_act, qT,
                           scales.q + (size_t) r * scales.qbytes, colsc, scales.p2, rowbase, vals);
        for (int t = 0; t < NT; ++t) out[t][r] = vals[t];
    }
}

template <int NT, int KIND> BIH3_FN inline
void gu_rows_loop(const uint8_t* blob, size_t row_bytes, size_t up_off, int k, int nb, const Bih3Plan& plan,
                  const __m128 (*d_act)[NT],
#if BIH3_MODE == 2
                  const __m512i (*qT)[NT][4],
#else
                  const __m256i (*qT)[2][NT][4],
#endif
                  const float* gcol, const float* ucol, float* const* ff, int r0, int r1,
                  const TqR1q2Scales& gate, const TqR1q2Scales& up) {
    const uint8_t* wup = blob + up_off;
    for (int r = r0; r < r1; ++r) {
        float gv[NT], uv[NT];
        const float gb = tq_half_to_float(tq_ld16(gate.rowbase + 2 * (size_t) r));
        const float ub = tq_half_to_float(tq_ld16(up.rowbase + 2 * (size_t) r));
        eval_row<NT, KIND>(blob + (size_t) r * row_bytes, k, nb, plan, d_act, qT,
                           gate.q + (size_t) r * gate.qbytes, gcol, gate.p2, gb, gv);
        eval_row<NT, KIND>(wup + (size_t) r * row_bytes, k, nb, plan, d_act, qT,
                           up.q + (size_t) r * up.qbytes, ucol, up.p2, ub, uv);
        for (int t = 0; t < NT; ++t) ff[t][r] = (gv[t] / (1.f + std::exp(-gv[t]))) * uv[t];
    }
}

template <int NT> BIH3_FN
void rows_t(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
            float* const* out, int r0, int r1, const TqR1q2Scales& scales) {
    const int k = type - 180, nb = n / 128;
    if (r0 >= r1) return;
    const Bih3Plan& plan = kBih3Plans[(size_t) (k - 2)];
    float colsc[kTqMaxN / 128];
    for (int b = 0; b < nb; ++b) colsc[b] = tq_half_to_float(tq_ld16(scales.colscale + 2 * (size_t) b));
    alignas(16) __m128 d_act[kTqMaxN / 128][NT];
#if BIH3_MODE == 2
    alignas(64) __m512i qT[kTqMaxN / 128][NT][4];
    for (int b = 0; b < nb; ++b)
        for (int t = 0; t < NT; ++t) {
            const uint8_t* p = static_cast<const uint8_t*>(act[t]) + (size_t) b * 136;
            d_act[b][t] = load_q8_scales4(p);
            qtrans512_q8_128(p, qT[b][t]);
        }
#else
    alignas(32) __m256i qT[kTqMaxN / 128][2][NT][4];
    for (int b = 0; b < nb; ++b)
        for (int t = 0; t < NT; ++t) {
            const uint8_t* p = static_cast<const uint8_t*>(act[t]) + (size_t) b * 136;
            d_act[b][t] = load_q8_scales4(p);
            qtrans_q8_64(p, qT[b][0][t]);
            qtrans_q8_64(p + 68, qT[b][1][t]);
        }
#endif
    if (k == 8) rows_loop<NT, 0>(w, row_bytes, k, nb, plan, d_act, qT, colsc, out, r0, r1, scales);
    else if (k >= 4) rows_loop<NT, 1>(w, row_bytes, k, nb, plan, d_act, qT, colsc, out, r0, r1, scales);
    else rows_loop<NT, 2>(w, row_bytes, k, nb, plan, d_act, qT, colsc, out, r0, r1, scales);
}

// Fused gate + up + SiLU rows: shares one Q8_0 transpose across both matrices and computes SwiGLU per row in
// registers with zero heap allocations.
template <int NT> BIH3_FN
void gu_rows_t(int type, const uint8_t* blob, size_t row_bytes, size_t up_off, int n, const void* const* act,
               float* const* ff, int r0, int r1, const TqR1q2Scales& gate, const TqR1q2Scales& up) {
    const int k = type - 180, nb = n / 128;
    if (r0 >= r1) return;
    const Bih3Plan& plan = kBih3Plans[(size_t) (k - 2)];
    float gcol[kTqMaxN / 128], ucol[kTqMaxN / 128];
    for (int b = 0; b < nb; ++b) {
        gcol[b] = tq_half_to_float(tq_ld16(gate.colscale + 2 * (size_t) b));
        ucol[b] = tq_half_to_float(tq_ld16(up.colscale + 2 * (size_t) b));
    }
    alignas(16) __m128 d_act[kTqMaxN / 128][NT];
#if BIH3_MODE == 2
    alignas(64) __m512i qT[kTqMaxN / 128][NT][4];
    for (int b = 0; b < nb; ++b)
        for (int t = 0; t < NT; ++t) {
            const uint8_t* p = static_cast<const uint8_t*>(act[t]) + (size_t) b * 136;
            d_act[b][t] = load_q8_scales4(p);
            qtrans512_q8_128(p, qT[b][t]);
        }
#else
    alignas(32) __m256i qT[kTqMaxN / 128][2][NT][4];
    for (int b = 0; b < nb; ++b)
        for (int t = 0; t < NT; ++t) {
            const uint8_t* p = static_cast<const uint8_t*>(act[t]) + (size_t) b * 136;
            d_act[b][t] = load_q8_scales4(p);
            qtrans_q8_64(p, qT[b][0][t]);
            qtrans_q8_64(p + 68, qT[b][1][t]);
        }
#endif
    if (k == 8) gu_rows_loop<NT, 0>(blob, row_bytes, up_off, k, nb, plan, d_act, qT, gcol, ucol, ff, r0, r1, gate, up);
    else if (k >= 4) gu_rows_loop<NT, 1>(blob, row_bytes, up_off, k, nb, plan, d_act, qT, gcol, ucol, ff, r0, r1, gate, up);
    else gu_rows_loop<NT, 2>(blob, row_bytes, up_off, k, nb, plan, d_act, qT, gcol, ucol, ff, r0, r1, gate, up);
}

BIH3_FN void rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1, const TqR1q2Scales& scales) {
    switch (nt) {
    case 1: rows_t<1>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 2: rows_t<2>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 3: rows_t<3>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 4: rows_t<4>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 5: rows_t<5>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 6: rows_t<6>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 7: rows_t<7>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    case 8: rows_t<8>(type, w, row_bytes, n, act, out, r0, r1, scales); break;
    default: std::abort();
    }
}

BIH3_FN void gu_rows(int type, const uint8_t* blob, size_t row_bytes, size_t up_off, int n, const void* const* act,
                     int nt, float* const* ff, int r0, int r1, const TqR1q2Scales& gate, const TqR1q2Scales& up) {
    switch (nt) {
    case 1: gu_rows_t<1>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 2: gu_rows_t<2>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 3: gu_rows_t<3>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 4: gu_rows_t<4>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 5: gu_rows_t<5>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 6: gu_rows_t<6>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 7: gu_rows_t<7>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    case 8: gu_rows_t<8>(type, blob, row_bytes, up_off, n, act, ff, r0, r1, gate, up); break;
    default: std::abort();
    }
}
