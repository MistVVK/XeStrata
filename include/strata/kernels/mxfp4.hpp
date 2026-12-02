// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/mxfp4.hpp - the one reading of MXFP4 as a checkpoint stores it (OCP MX: 32 E2M1 values share
// one E8M0 scale): the code and scale tables and the exact dequantization of a row to FP32 or BF16.  ERNIE 5.5 Flash
// Preview's routed experts are this format (`experts.N.w{1,2,3}.weight` I8 [N, K/2] with `weight_scale_inv`
// F8_E8M0 [N, K/32]); it is the floating-point base path (dequantize, then a BF16 product), not a kernel.
//
// A value is e2m1(code) x 2^(e - 127).  An E2M1 code has two significant bits and the scale is a power of two, so
// the product is exact in FP32 and in BF16 (same exponent range, 7 fraction bits) for every code and every finite
// scale, subnormals included: the BF16 value is the FP32 value's top half, with no rounding.
//
// The nibble order of ERNIE's checkpoint is `even_low` (kCheckpoint below; confirmed 2026-11-25).  The 32 values of a
// block are 16 bytes in every order below, so a wrong order permutes values only inside a block: no shape, range or
// row statistic sees it.  Two references settle it.  vLLM 0.32.0, which vLLM-ERNIE hands the bytes to unchanged,
// decodes them so (fused_moe/flashinfer_moe_ep.py `_dequant_mxfp4_ue8m0_gran32`: values[:, ::2] the low nibble,
// values[:, 1::2] the high one, the E8M0 scale multiplied over 32 values of a row) and packs them so in its own
// quantizer (mxfp4_utils.py: `evens | (odds << 4)`).  And against the same experts of
// baidu/ERNIE-5.5-Flash-Preview-BF16 (1,008 matrices of one shard, every layer): even_low decodes at cosine
// 0.9924..0.9932 and 0.117 relative error (the 4-bit grid's), and the BF16 value rounded to nearest on the file's scale
// is the file's code for 99.5 % of the values; even_high and split_half are at cosine 0.00 and 0.06.  The other orders
// stay for other files and for the tests.
#pragma once

#include <bit>
#include <cstdint>
#include <cstring>

namespace strata::kernels::mxfp4 {

inline constexpr int kBlock = 32;         ///< values a scale
inline constexpr int kBlockBytes = 16;    ///< code bytes a block

/// Where a block's 32 values sit in its 16 bytes.
enum class Nibbles : uint8_t {
    even_low,     ///< byte i: value 2i in bits 0-3, value 2i+1 in bits 4-7 (ModelOpt's NVFP4 files, sk_codecs' SF4)
    even_high,    ///< byte i: value 2i in bits 4-7, value 2i+1 in bits 0-3
    split_half,   ///< byte j: value j in bits 0-3, value j+16 in bits 4-7 (ggml's block_mxfp4)
};
inline constexpr Nibbles kAllNibbles[] = {Nibbles::even_low, Nibbles::even_high, Nibbles::split_half};
/// The order of the checkpoints this reading is for (ERNIE 5.5 Flash Preview; vLLM's MXFP4 MoE weights).
inline constexpr Nibbles kCheckpoint = Nibbles::even_low;

constexpr const char* nibbles_name(Nibbles n) {
    return n == Nibbles::even_low ? "even_low" : n == Nibbles::even_high ? "even_high" : "split_half";
}

/// E2M1 (sign, 2 exponent bits with bias 1, 1 mantissa bit): 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives (code 8
/// is -0).  No infinities, no NaN.
inline constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

/// E8M0: 2^(e - 127) for e 0..254 (e 0 is 2^-127, an FP32 subnormal), NaN for 255.  Built from the bits.
constexpr float e8m0(uint8_t e) {
    if (e == 0xFF) return std::bit_cast<float>(0x7FC00000u);
    if (e == 0) return std::bit_cast<float>(0x00400000u);
    return std::bit_cast<float>((uint32_t) e << 23);
}

/// The code of value `i` (0..31) of a block's 16 bytes.
constexpr uint8_t code_at(const uint8_t* block, int i, Nibbles order) {
    switch (order) {
    case Nibbles::even_low: return (uint8_t) ((block[i >> 1] >> ((i & 1) * 4)) & 0xF);
    case Nibbles::even_high: return (uint8_t) ((block[i >> 1] >> ((~i & 1) * 4)) & 0xF);
    case Nibbles::split_half: return (uint8_t) ((block[i & 15] >> ((i >> 4) * 4)) & 0xF);
    }
    return 0;
}

/// One row of `k` values (k a multiple of 32): `codes` k / 2 bytes, `scales` k / 32 E8M0 bytes.
inline void dequant_row_f32(const uint8_t* codes, const uint8_t* scales, int64_t k, float* out,
                            Nibbles order = kCheckpoint) {
    for (int64_t b = 0; b < k / kBlock; ++b) {
        const float s = e8m0(scales[b]);
        const uint8_t* q = codes + b * kBlockBytes;
        for (int i = 0; i < kBlock; ++i) out[b * kBlock + i] = kE2M1[code_at(q, i, order)] * s;
    }
}

/// The same row as BF16 bits (the FP32 value's top half: exact, see above).
inline void dequant_row_bf16(const uint8_t* codes, const uint8_t* scales, int64_t k, uint16_t* out,
                             Nibbles order = kCheckpoint) {
    for (int64_t b = 0; b < k / kBlock; ++b) {
        const float s = e8m0(scales[b]);
        const uint8_t* q = codes + b * kBlockBytes;
        for (int i = 0; i < kBlock; ++i)
            out[b * kBlock + i] = (uint16_t) (std::bit_cast<uint32_t>(kE2M1[code_at(q, i, order)] * s) >> 16);
    }
}

/// A matrix [n, k] (row-major, a row's codes then the next's; scales [n, k / 32]).
inline void dequant_f32(const uint8_t* codes, const uint8_t* scales, int64_t n, int64_t k, float* out,
                        Nibbles order = kCheckpoint) {
    for (int64_t r = 0; r < n; ++r)
        dequant_row_f32(codes + r * (k / 2), scales + r * (k / kBlock), k, out + r * k, order);
}
inline void dequant_bf16(const uint8_t* codes, const uint8_t* scales, int64_t n, int64_t k, uint16_t* out,
                         Nibbles order = kCheckpoint) {
    for (int64_t r = 0; r < n; ++r)
        dequant_row_bf16(codes + r * (k / 2), scales + r * (k / kBlock), k, out + r * k, order);
}

}  // namespace strata::kernels::mxfp4
