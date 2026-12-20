// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the two YASAKANI bit orders to a shared trellis reader for matrices and cache rows.
// include/strata/kernels/trellis.hpp - the state of a trellis code's step and its table lookup, the one place for the
// readers that decode a bit stream through a state table: the .yskn matrices (artifact/yskn.cpp's unit_state, the GPU
// kernels' state_of) and the KV trellis code (kv_tcq_parts.hpp).  The two bit orders are the parameters: the state's
// width and whether the stream reads least- or most-significant bit first.
//
// LSB first (the .yskn matrices, YASAKANI's lnord.cu): a step j of K-bit steps holds the L bits of the stream that end
// at bit K (j + 1), the words little-endian, the bits below the stream's start zero (start "zero").  The state picks an
// entry of the step's table (the int8 pair lut8, the FP16 pair lut16).
//
// MSB first (the KV trellis, YASAKANI's kvx_codec.cuh): a step's state is the bits that end at `end`, not below the
// chain's first bit `first`, read out of a 64-bit big-endian window (window_msb); the width varies with the step's
// place in its chain (state_msb).  The state picks a codebook value (kv_tcq_parts.hpp's code_val).
//
// Plain C++ with no library call: the host compiler and every SYCL device compile it the same.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::trellis {

/// The stream's bit order: the .yskn matrices read least-significant first, the KV trellis most-significant first
enum class Order { Lsb, Msb };

/// The L-bit state of step j (0-based) of K-bit steps, zero below the stream's start (Order::Lsb).  `w` holds the
/// unit's words (4 K of them for L 12, K in {4..8, 10}); the window stays inside them
inline uint32_t state(const uint32_t* w, int K, int j, int L) {
    const int e = K * (j + 1);
    if (e < L) return (w[0] & ((1u << e) - 1u)) << (L - e);
    const int start = e - L, word = start >> 5, sh = start & 31;
    uint32_t v = w[word] >> sh;
    if (sh + L > 32) v |= w[word + 1] << (32 - sh);
    return v & ((1u << L) - 1u);
}

/// The same with the state's width and the step's K compile-time (the GPU kernels unroll the steps)
template<int K, int L = 12> inline uint32_t state_of(const uint32_t* w, int j) {
    const int e = K * (j + 1);
    if (e < L) return (w[0] & ((1u << e) - 1u)) << (L - e);
    const int start = e - L, word = start >> 5, sh = start & 31;
    uint32_t v = w[word] >> sh;
    if (sh + L > 32) v |= w[word + 1] << (32 - sh);
    return v & ((1u << L) - 1u);
}

/// The L-bit state of step j (0..127) from a half-unit window `w` whose `w[0]` holds word `base - 1` (zero for the
/// first half, word `2 * K - 1` for the second half of an even-K unit, K in {4, 6, 8, 10}) and `w[1 .. 2 * K]` hold
/// words `base .. base + 2 * K - 1`.  Stays in bounds for every step in that half.
template<int K, int L = 12> inline uint32_t state_half(const uint32_t* w, int j, int base) {
    const int e = K * (j + 1);
    if (e < L) return (w[1] & ((1u << e) - 1u)) << (L - e);
    const int start = e - L, word = (start >> 5) - base + 1, sh = start & 31;
    uint32_t v = w[word] >> sh;
    if (sh + L > 32) v |= w[word + 1] << (32 - sh);
    return v & ((1u << L) - 1u);
}

/// Uniform half-unit state for even K (4, 6, 8, 10) and relative step j0 in 0..63: since 64 * K is a multiple of 32
/// and w[0] is 0 in the first half and word 2 * K - 1 in the second, both halves share the same word index and shift
/// with zero branch divergence across lanes.
template<int K, int L = 12> inline uint32_t state_half_uniform(const uint32_t* w, int j0) {
    static_assert(K % 2 == 0, "state_half_uniform requires even K");
    const int start = K * (j0 + 1) - L;
    if (start < 0) return ((w[0] >> (32 + start)) | (w[1] << (-start))) & ((1u << L) - 1u);
    const int word = (start >> 5) + 1, sh = start & 31;
    uint32_t v = w[word] >> sh;
    if (sh + L > 32) v |= w[word + 1] << (32 - sh);
    return v & ((1u << L) - 1u);
}

/// 64 bits of the stream from bit `at` on, most significant first (Order::Msb): the words big-endian, the read staying
/// inside the row (the code's last word is followed by the scale's)
inline uint64_t window_msb(const uint32_t* w, int at) {
    const int wi = at >> 5, o = at & 31;
    const uint64_t z = ((uint64_t) w[wi] << 32) | w[wi + 1];
    return o == 0 ? z : (z << o) | (w[wi + 2] >> (32 - o));
}

/// The state of a step whose bits end at `end`, not below the chain's first bit `first` (Order::Msb): the width is
/// end - lo, at most 8 (a 64-bit window holds it and the bits before)
inline uint32_t state_msb(const uint32_t* w, int end, int first) {
    const int lo = end - 8 > first ? end - 8 : first, n = end - lo;
    const int wi = lo >> 5, o = lo & 31;
    const uint64_t z = ((uint64_t) w[wi] << 32) | w[wi + 1];
    return (uint32_t) (z >> (64 - o - n)) & ((1u << n) - 1u);
}

/// The int8 pair a state picks from the table (the low byte the first value): the .yskn weights' lut8
inline uint32_t pair8(const uint16_t* lut8, uint32_t st) { return lut8[st]; }
/// The FP16 pair a state picks (the .yskn prompt's dequantization, lut16): the two halves as one word
inline uint32_t pair16(const uint16_t* lut16, uint32_t st) {
    const std::size_t i = static_cast<std::size_t>(st) * 2;
    return (uint32_t) lut16[i] | ((uint32_t) lut16[i + 1] << 16);
}

}  // namespace strata::kernels::trellis
