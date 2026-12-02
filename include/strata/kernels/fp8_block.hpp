// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/fp8_block.hpp - block-scaled FP8 E4M3 weights as a checkpoint stores them (DeepSeek's and
// ERNIE 5.5's `quant_method: fp8`, `weight_block_size` [128, 128]): a weight [n, k] of E4M3FN bytes and a
// `weight_scale_inv` F32 [ceil(n / bn), ceil(k / bk)], and the exact dequantization of a row to FP32 or BF16.
//
// The arithmetic is vLLM-ERNIE's `dequantize_block_fp8` (nvidia/quant_config.py): value = e4m3(w[r][c]) x
// scale_inv[r / bn][c / bk], the scale MULTIPLIED in despite its name.  ERNIE's scales are positive powers of two
// (`scale_fmt: ue8m0`; vLLM-ERNIE's `to_mxfp8_weight_scale` refuses any other), so with such a scale the product is
// exact in FP32 and in BF16 (E4M3 has 3 fraction bits), and the BF16 value is the FP32 value's top half.  A scale that
// is not a power of two makes the BF16 row a truncation, not vLLM's rounding: `pow2_scale` says which.
#pragma once

#include <bit>
#include <cstdint>

namespace strata::kernels::fp8_block {

/// E4M3FN (sign, 4 exponent bits with bias 7, 3 mantissa bits; no infinities, 0x7F and 0xFF NaN, 448 the largest):
/// m x 2^-9 for exponent 0, else 2^(e - 7) x (1 + m / 8).  Built from the bits.
constexpr float e4m3(uint8_t b) {
    const uint32_t s = (uint32_t) (b & 0x80u) << 24, e = (b >> 3) & 0xFu, m = b & 0x7u;
    if ((b & 0x7Fu) == 0x7Fu) return std::bit_cast<float>(s | 0x7FC00000u);
    if (e == 0) return std::bit_cast<float>(s | std::bit_cast<uint32_t>((float) m * 0.001953125f));
    return std::bit_cast<float>(s | ((e + 120u) << 23) | (m << 20));
}

/// e4m3 for every byte (a table lookup a value in the rows below).
struct E4M3Table {
    float v[256];
    constexpr E4M3Table() : v() {
        for (int x = 0; x < 256; ++x) v[x] = e4m3((uint8_t) x);
    }
};
inline constexpr E4M3Table kE4M3{};

/// Whether `s` is a positive normal power of two (the scales this reading is exact for).
constexpr bool pow2_scale(float s) {
    const uint32_t u = std::bit_cast<uint32_t>(s);
    return (u & 0x807FFFFFu) == 0 && (u >> 23) != 0 && (u >> 23) != 0xFF;
}

/// The block geometry of one weight.
struct Shape {
    int64_t n, k;          ///< the weight's rows and columns
    int64_t bn = 128, bk = 128;
    int64_t scale_cols() const { return (k + bk - 1) / bk; }
    int64_t scale_rows() const { return (n + bn - 1) / bn; }
};

/// Row `r` of the weight: `w` the whole weight's bytes, `scale` the whole scale.
inline void dequant_row_f32(const uint8_t* w, const float* scale, const Shape& g, int64_t r, float* out) {
    const uint8_t* row = w + r * g.k;
    const float* srow = scale + (r / g.bn) * g.scale_cols();
    for (int64_t c = 0; c < g.k; ++c) out[c] = kE4M3.v[row[c]] * srow[c / g.bk];
}
inline void dequant_row_bf16(const uint8_t* w, const float* scale, const Shape& g, int64_t r, uint16_t* out) {
    const uint8_t* row = w + r * g.k;
    const float* srow = scale + (r / g.bn) * g.scale_cols();
    for (int64_t c = 0; c < g.k; ++c)
        out[c] = (uint16_t) (std::bit_cast<uint32_t>(kE4M3.v[row[c]] * srow[c / g.bk]) >> 16);
}

inline void dequant_f32(const uint8_t* w, const float* scale, const Shape& g, float* out) {
    for (int64_t r = 0; r < g.n; ++r) dequant_row_f32(w, scale, g, r, out + r * g.k);
}
inline void dequant_bf16(const uint8_t* w, const float* scale, const Shape& g, uint16_t* out) {
    for (int64_t r = 0; r < g.n; ++r) dequant_row_bf16(w, scale, g, r, out + r * g.k);
}

}  // namespace strata::kernels::fp8_block
