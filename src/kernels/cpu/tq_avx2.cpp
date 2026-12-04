// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/cpu/tq_avx2.cpp - the trellis expert rows (TQ2_T / TQK6 / TQK7 / TQP5-7) on AVX2 + FMA (tq_cpu.hpp).
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Per 128-weight block: the 32 states in scalar code (tq_states.hpp: one 32-bit read, a shift and a mask each, used
// as table indices straight away), four 8-byte state-table rows per YMM register as scalar loads, then per token
// VPMADDWD against the unpacked int16 activations and a VPHADDD tree that leaves the four exact sub-block sums
// S[k] in one XMM, so the float part is the scalar kernel's, lane for lane.  The weights are decoded once per block
// for all the tokens of the group.
//
// Measured on Zen 5 (cycles per block, one token, AVX2): ~48 with this scheme; computing the states with byte
// shuffles instead (VPSHUFB / VPSRLVD per 8 states) and moving them to GPRs or through memory was slower (60-80),
// and ggml-cpu's AVX2 vec_dot for these types (agentionai llama.cpp, the same state table) takes about 2.3x as long.
#include "strata/kernels/cpu/tq_cpu.hpp"

#include "tq_states.hpp"

#include <immintrin.h>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>

#if !defined(STRATA_AVXVNNI)
#define STRATA_AVXVNNI 0
#endif

namespace strata::kernels::cpu::tq_detail {
namespace {

// four state-table rows (8 bytes each) into one YMM: a load and three broadcast loads blended in.  Broadcast loads
// and VPBLENDD avoid the shuffle port that VPINSRQ / VINSERTI128 need (the two measure the same on Zen 5).
inline __m256i rows4(const long long* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tab + s0)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s1]), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s2]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s3]), 0xC0);
}

// a TQP register: eight steps' first pairs (4 bytes each, the state-table row's first half) as scalar loads, like
// rows4 (no gather: see tq_avx512.cpp)
template <int TY>
inline __m256i pairs8(const int32_t* tab, const uint8_t* qs, uint64_t wr, int t0) {
    return _mm256_setr_epi32(tab[2 * tq_state<TY>(qs, wr, t0)], tab[2 * tq_state<TY>(qs, wr, t0 + 1)],
                             tab[2 * tq_state<TY>(qs, wr, t0 + 2)], tab[2 * tq_state<TY>(qs, wr, t0 + 3)],
                             tab[2 * tq_state<TY>(qs, wr, t0 + 4)], tab[2 * tq_state<TY>(qs, wr, t0 + 5)],
                             tab[2 * tq_state<TY>(qs, wr, t0 + 6)], tab[2 * tq_state<TY>(qs, wr, t0 + 7)]);
}

// NT, the token count, is a template parameter so the accumulators stay in registers: with nt at run time clang kept
// acc[] on the stack, a store and a load in every block's chain (TQ2_T rows 13-36% slower on an i7-14700's P-core than
// GCC's build, 2026-10-23)
template <int TY, int NT>
void rows_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, float* const* out, int r0, int r1) {
    constexpr int nt = NT;
    // i < n / 128 and n is int, so i * 128 and i * 4 fit int.
    const int nb = n / 128;
    constexpr size_t bsz = 2 + TqFmt<TY>::NB;
    const long long* tab = (const long long*) tq_state_table();
    const int32_t* tab32 = (const int32_t*) tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[NT];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq_wrap<TY>(qs);
            __m256i wv[8];   // wv[m] = weights 16m .. 16m+15 (states 4m .. 4m+3; TQP: 8m .. 8m+7)
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (int m = 0; m < 8; ++m) {
                if constexpr (TqFmt<TY>::NS == 64) wv[m] = pairs8<TY>(tab32, qs, wr, 8 * m);
                else
                    wv[m] = rows4(tab, tq_state<TY>(qs, wr, 4 * m), tq_state<TY>(qs, wr, 4 * m + 1),
                                  tq_state<TY>(qs, wr, 4 * m + 2), tq_state<TY>(qs, wr, 4 * m + 3));
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + static_cast<size_t>(i * 128));
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(wv[0], _mm256_load_si256(q + 0)),
                                                    _mm256_madd_epi16(wv[1], _mm256_load_si256(q + 1)));
                const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(wv[2], _mm256_load_si256(q + 2)),
                                                    _mm256_madd_epi16(wv[3], _mm256_load_si256(q + 3)));
                const __m256i p2 = _mm256_add_epi32(_mm256_madd_epi16(wv[4], _mm256_load_si256(q + 4)),
                                                    _mm256_madd_epi16(wv[5], _mm256_load_si256(q + 5)));
                const __m256i p3 = _mm256_add_epi32(_mm256_madd_epi16(wv[6], _mm256_load_si256(q + 6)),
                                                    _mm256_madd_epi16(wv[7], _mm256_load_si256(q + 7)));
                // per 128-bit lane [p0, p1, p2, p3] partial sums, then the two lanes added: S[0..3], exact
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + static_cast<size_t>(i * 4)));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

template <int TY>
void rows_nt(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
             int r1) {
    static_assert(kTqMaxTokens == 8, "one case per token count");
    switch (nt) {
    case 1: rows_t<TY, 1>(w, row_bytes, n, a, out, r0, r1); break;
    case 2: rows_t<TY, 2>(w, row_bytes, n, a, out, r0, r1); break;
    case 3: rows_t<TY, 3>(w, row_bytes, n, a, out, r0, r1); break;
    case 4: rows_t<TY, 4>(w, row_bytes, n, a, out, r0, r1); break;
    case 5: rows_t<TY, 5>(w, row_bytes, n, a, out, r0, r1); break;
    case 6: rows_t<TY, 6>(w, row_bytes, n, a, out, r0, r1); break;
    case 7: rows_t<TY, 7>(w, row_bytes, n, a, out, r0, r1); break;
    case 8: rows_t<TY, 8>(w, row_bytes, n, a, out, r0, r1); break;
    default: break;
    }
}

}  // namespace

void tq_rows_avx2(int ty, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                  float* const* out, int r0, int r1) {
    switch (ty) {
        case 144: rows_nt<144>(w, row_bytes, n, a, nt, out, r0, r1); break;
        case 145: rows_nt<145>(w, row_bytes, n, a, nt, out, r0, r1); break;
        case 146: rows_nt<146>(w, row_bytes, n, a, nt, out, r0, r1); break;
        case 147: rows_nt<147>(w, row_bytes, n, a, nt, out, r0, r1); break;
        case 148: rows_nt<148>(w, row_bytes, n, a, nt, out, r0, r1); break;
        case 149: rows_nt<149>(w, row_bytes, n, a, nt, out, r0, r1); break;
        default: break;
    }
}


namespace {
// Precomputed direct-load AVX2 vpshufb + vpsrlvd extraction plans for bih3 K = 2..14 (zero stack copy).
// For K >= 4 (nb = 4*K >= 16): groups g = 1..3 never wrap and fit in one in-bounds 16-byte load at
// base[g] = min(bmin, nb - 16); group g = 0 merges non-wrapped bytes from E = code[nb-16..nb-1] (shuf[0])
// with wrapped bytes 0..1 from F = code[0..15] (shuf0_f).  For K = 2, 3 (nb = 8, 12): the whole block is
// loaded into F and every group reads directly via modulo indices in shuf[g].
struct Bih3Plan {
    alignas(32) uint8_t shuf[4][32];
    alignas(32) uint8_t shuf0_f[32];
    alignas(32) uint32_t shift[4][8];
    int base[4];
};

constexpr Bih3Plan make_bih3_plan(int k) {
    Bih3Plan p{};
    const int nb = 4 * k;
    for (int i = 0; i < 32; ++i) p.shuf0_f[i] = 0x80u;
    for (int g = 0; g < 4; ++g) {
        if (nb < 16) {
            p.base[g] = 0;
            for (int j = 0; j < 8; ++j) {
                const int bit = (31 - (8 * g + j)) * k;
                const int i0 = bit / 8;
                p.shuf[g][4 * j + 0] = (uint8_t) (i0 % nb);
                p.shuf[g][4 * j + 1] = (uint8_t) ((i0 + 1) % nb);
                p.shuf[g][4 * j + 2] = (uint8_t) ((i0 + 2) % nb);
                p.shuf[g][4 * j + 3] = 0x80u;
                p.shift[g][j] = (uint32_t) (bit % 8);
            }
        } else if (g == 0) {
            const int ebase = nb - 16;
            p.base[0] = ebase;
            for (int j = 0; j < 8; ++j) {
                const int bit = (31 - j) * k;
                const int i0 = bit / 8;
                for (int b = 0; b < 3; ++b) {
                    const int idx = i0 + b;
                    if (idx < nb) {
                        p.shuf[0][4 * j + b] = (uint8_t) (idx - ebase);
                        p.shuf0_f[4 * j + b] = 0x80u;
                    } else {
                        p.shuf[0][4 * j + b] = 0x80u;
                        p.shuf0_f[4 * j + b] = (uint8_t) (idx - nb);
                    }
                }
                p.shuf[0][4 * j + 3] = 0x80u;
                p.shuf0_f[4 * j + 3] = 0x80u;
                p.shift[0][j] = (uint32_t) (bit % 8);
            }
        } else {
            const int bmin = ((31 - (8 * g + 7)) * k) / 8;
            const int base = bmin <= nb - 16 ? bmin : nb - 16;
            p.base[g] = base;
            for (int j = 0; j < 8; ++j) {
                const int bit = (31 - (8 * g + j)) * k;
                const int off = bit / 8 - base;
                p.shuf[g][4 * j + 0] = (uint8_t) off;
                p.shuf[g][4 * j + 1] = (uint8_t) (off + 1);
                p.shuf[g][4 * j + 2] = (uint8_t) (off + 2);
                p.shuf[g][4 * j + 3] = 0x80u;
                p.shift[g][j] = (uint32_t) (bit % 8);
            }
        }
    }
    return p;
}

constexpr std::array<Bih3Plan, 13> make_bih3_plans() {
    std::array<Bih3Plan, 13> a{};
    for (int i = 0; i < 13; ++i) a[(size_t) i] = make_bih3_plan(i + 2);
    return a;
}

alignas(64) constexpr std::array<Bih3Plan, 13> kBih3Plans = make_bih3_plans();

namespace bih3_avx2 {
#define BIH3_MODE 0
#define BIH3_FN
#include "tq_bih3_rows.inl"
#undef BIH3_FN
#undef BIH3_MODE
}
#if STRATA_AVXVNNI
namespace bih3_avxvnni {
#define BIH3_MODE 1
#define BIH3_FN __attribute__((target("avxvnni")))
#include "tq_bih3_rows.inl"
#undef BIH3_FN
#undef BIH3_MODE
}
#endif
namespace bih3_avx512vnni {
#define BIH3_MODE 2
#define BIH3_FN __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#include "tq_bih3_rows.inl"
#undef BIH3_FN
#undef BIH3_MODE
}
}  // namespace

void bih3_rows_x86(Bih3Isa isa, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
                    int nt, float* const* out, int r0, int r1, const TqR1q2Scales& scales) {
    switch (isa) {
        case Bih3Isa::avx512vnni: bih3_avx512vnni::rows(type, w, row_bytes, n, act, nt, out, r0, r1, scales); return;
#if STRATA_AVXVNNI
        case Bih3Isa::avxvnni: bih3_avxvnni::rows(type, w, row_bytes, n, act, nt, out, r0, r1, scales); return;
#endif
        case Bih3Isa::avx2: bih3_avx2::rows(type, w, row_bytes, n, act, nt, out, r0, r1, scales); return;
        default: std::abort();
    }
}

void bih3_gu_rows_x86(Bih3Isa isa, int type, const uint8_t* blob, size_t row_bytes, size_t up_off, int n,
                       const void* const* act, int nt, float* const* ff, int r0, int r1,
                       const TqR1q2Scales& gate, const TqR1q2Scales& up) {
    switch (isa) {
        case Bih3Isa::avx512vnni:
            bih3_avx512vnni::gu_rows(type, blob, row_bytes, up_off, n, act, nt, ff, r0, r1, gate, up);
            return;
#if STRATA_AVXVNNI
        case Bih3Isa::avxvnni:
            bih3_avxvnni::gu_rows(type, blob, row_bytes, up_off, n, act, nt, ff, r0, r1, gate, up);
            return;
#endif
        case Bih3Isa::avx2:
            bih3_avx2::gu_rows(type, blob, row_bytes, up_off, n, act, nt, ff, r0, r1, gate, up);
            return;
        default: std::abort();
    }
}

}  // namespace strata::kernels::cpu::tq_detail
