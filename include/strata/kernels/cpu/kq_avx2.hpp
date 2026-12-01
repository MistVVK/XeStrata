// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/cpu/kq_avx2.hpp - the routing-aware prefetch's router dot product (AVX2).  Upstream's file
// also holds UD-Q4_K_XL's multi-token expert rows, which XeStrata does not take (measured no faster).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// out[t * rows + r] = w_r . x_t for BF16 rows (bits) and `nt` <= 8 fp32 tokens (x: nt rows of cols, cols % 8 == 0):
/// the router of RouterLookahead (an estimate only).  Needs AVX2 and FMA (cpu_avx2_ok).
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

/// Single-token (T == 1) 4-row unrolled Q5_0 x Q8_0 down projection with SIMD high-bit unpack (n <= 8192,
/// n % 32 == 0; bit-exact against ggml_vec_dot_q5_0_q8_0 on AVX2).
void kq256_down_t1_q5_0(const uint8_t* w, size_t row_bytes, int n, const void* hq0, float* out0, int r0, int r1);

}  // namespace strata::kernels::cpu
