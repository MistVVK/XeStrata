// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/comfy_quant_kernels.hpp - shared GPU dequantization kernels for `.comfy_quant` matrices
// (`asym_w4a8_int8` -> FP16 or INT8 for W8A8 tensor cores, and `int8_tensorwise` -> FP16).
#pragma once

#include <cstdint>

namespace strata::image {

/// Dequantize rows `[r0, r1)` of a `w4a8` matrix slice (the caller passes the expert/row slice starting at `r0 = 0` or
/// pre-offset pointers matching `r1 - r0` rows): two 4-bit codes per byte (even column in low nibble), `codebook[16]`,
/// FP8 e4m3 group scale `s_rel` per `group` columns, and per-row FP32 `s_channel` -> FP16 `[r1 - r0][K]`.
void comfy_w4a8_dequant16(const int8_t* codes, const uint8_t* s_rel, const float* s_channel, const float* codebook,
                          int64_t r0, int64_t r1, int64_t N, int64_t K, int64_t group, uint16_t* out16, void* stream);

/// Dequantize rows `[r0, r1)` of a `w4a8` matrix slice directly onto the INT8 grid `[-127, 127]` consumed by
/// `prefill::Gemm::w8a8`: `round_to_even(clamp(codebook[nibble] * e4m3(s_rel), -127, 127))` (or uniform `nibble - 8`
/// when `codebook == nullptr`).  The caller passes `s_channel` directly as the per-row weight scale `sw` to `w8a8`.
void comfy_w4a8_dequant_i8(const int8_t* codes, const uint8_t* s_rel, const float* codebook, int64_t r0, int64_t r1,
                           int64_t N, int64_t K, int64_t group, int8_t* out8, void* stream);

/// Dequantize rows `[r0, r1)` of an `int8_tensorwise` matrix slice (int8 values with one FP32 scale per row) -> FP16
/// `[r1 - r0][K]`.
void comfy_int8_dequant16(const int8_t* w, const float* row_scale, int64_t r0, int64_t r1, int64_t N, int64_t K,
                          uint16_t* out16, void* stream);

}  // namespace strata::image
