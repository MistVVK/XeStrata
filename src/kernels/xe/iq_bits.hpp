// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/iq_bits.hpp - the i-quant decoders' word handling, shared by the dot products (iq_kernels.cpp) and
// the int8 matrix products (iq_mmq.cpp): unaligned words of a block, the grids' value pairs, the sign bytes, IQ4's
// 16-entry tables, Q2_0's codes and IQ1_M's block scale.  Transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh; MIT license, third_party/main/ggml/LICENSE, quoted in iq_kernels.cpp) through
// Strata's CUDA version.
#pragma once

#include "cuda_intrinsics.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace strata::kernels::iq_bits {

using xe::byte_perm;

inline int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}
inline int get_int_b4(const void* x, int i32) { return ((const int*) x)[i32]; }
// Two consecutive ints at a two-byte aligned address (get_int_b2 at i32 and i32 + 1): the aligned words around them,
// joined by shifts, instead of four 16-bit loads each with its own address.
struct U2 { uint32_t x, y; };
inline U2 get_int2_b2(const void* x, int i32) {
    const uintptr_t a = (uintptr_t) ((const uint8_t*) x + (size_t) 4 * i32);
    const uint32_t* w = (const uint32_t*) (a & ~(uintptr_t) 3);
    const uint32_t w0 = w[0], w1 = w[1];
    if ((a & 2) == 0) return {w0, w1};
    const uint32_t w2 = w[2];
    return {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16)};
}
inline uint8_t byte_of(uint32_t v, int i) { return (uint8_t) (v >> (8 * i)); }
inline uint16_t half_of(uint32_t v, int i) { return (uint16_t) (v >> (16 * i)); }
// The 7-bit signs with their parity as bit 7 (CUDA's unpack_ksigns, one byte instead of four copies).
inline uint32_t ksigns_byte(uint8_t v) { return (uint32_t) (v ^ (sycl::popcount((uint32_t) v) & 1) << 7) & 0xFF; }
struct Int2 { int x, y; };
inline Int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(table);
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | (((uint32_t) q4 & 0x88888888) >> 1);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = byte_perm(table32[0], table32[1], (uint32_t) q4 >> shift);
        const uint32_t high = byte_perm(table32[2], table32[3], (uint32_t) q4 >> shift);
        tmp[i] = byte_perm(low, high, sel >> shift);
    }
    return {(int) byte_perm(tmp[0], tmp[1], 0x6420), (int) byte_perm(tmp[0], tmp[1], 0x7531)};
}
inline Int2 grid_pair(const uint64_t* grid, int index) {
    const uint64_t g = grid[index];
    return {(int) (uint32_t) g, (int) (uint32_t) (g >> 32)};
}
// four sign bits as a 0xFF byte mask each
inline constexpr uint32_t sign_mask(uint32_t nib) { return (((nib & 0xF) * 0x00204081u) & 0x01010101u) * 0xFFu; }

// Each nibble of an IQ2_S sign byte addresses the same table.
inline constexpr uint32_t iq2s_sign_masks[16] = {
    sign_mask(0), sign_mask(1), sign_mask(2), sign_mask(3),
    sign_mask(4), sign_mask(5), sign_mask(6), sign_mask(7),
    sign_mask(8), sign_mask(9), sign_mask(10), sign_mask(11),
    sign_mask(12), sign_mask(13), sign_mask(14), sign_mask(15),
};

// Q2_0's four 2-bit codes of a byte (the lowest first) as four signed bytes code - 1: the bytes CUDA's __byte_perm
// table 0x020100FF gives.  The codes are spread to the low bits of the four bytes with two shift-and-mask steps, and
// each byte has 1 taken off without a borrow crossing bytes (its high bit set first, flipped back after).  On Xe the
// __byte_perm translation was about 30 integer instructions a call, and the expert down projections ran out of
// integer issue (VTune: ALU1 72% busy at 95 GB/s).
inline uint32_t q2_0_bytes(uint32_t b) {
    uint32_t t = (b | (b << 12)) & 0x000F000Fu;
    t = (t | (t << 6)) & 0x03030303u;
    return ((t | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// IQ4_NL's 16 codebook values as bytes, byte-parallel through a 4-level bit-select tree (register-only, no constant
// table loads on targets without hardware byte-permute): four nibbles (0..15, one per byte) in -> four int8 out.
inline uint32_t iq4nl_lut4(uint32_t q) {
    constexpr uint32_t kTab[16] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu, 0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u, 0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u,
    };
    const uint32_t m0 = (q & 0x01010101u) * 0xFFu;
    const uint32_t m1 = ((q >> 1) & 0x01010101u) * 0xFFu;
    const uint32_t m2 = ((q >> 2) & 0x01010101u) * 0xFFu;
    const uint32_t m3 = ((q >> 3) & 0x01010101u) * 0xFFu;
    uint32_t a[8], b[4], c[2];
    for (size_t i = 0; i < 8; ++i) a[i] = sycl::bitselect(kTab[2u * i], kTab[2u * i + 1u], m0);
    for (size_t i = 0; i < 4; ++i) b[i] = sycl::bitselect(a[2u * i], a[2u * i + 1u], m1);
    for (size_t i = 0; i < 2; ++i) c[i] = sycl::bitselect(b[2u * i], b[2u * i + 1u], m2);
    return sycl::bitselect(c[0], c[1], m3);
}

// IQ1_M's FP16 block scale, its four nibbles spread over the tops of the four scale words.
inline float iq1m_scale(const uint16_t* sc) {
    const uint16_t u16 =
        (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    return (float) sycl::bit_cast<sycl::half>(u16);
}

}  // namespace strata::kernels::iq_bits
