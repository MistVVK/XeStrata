// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/fp8_gemm.hpp - C4: shared OCP FP8 E4M3FN GEMM (Dense & MoE common across 3 GPU vendors).
//
// Capability-driven backend selection (never by vendor/model name):
//   - CUDA sm_89+ (contrib-llvm only): cublasLt native FP8 E4M3 + BudgetSlot::CublasLtWorkspace
//   - Intel GPUs (free & contrib-llvm): oneDNN f8_e4m3 matmul (non-reference impl verified by trial)
//   - AMD GFX12 / RDNA4 (free & contrib-llvm): native WMMA FP8 E4M3 SYCL kernel (verified by trial)
//   - Elsewhere / XESTRATA_NO_XMX=1: fp8_gemm_ok() returns false cleanly.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Quantizes `rows` rows of `K` 16-bit floats (`src_bf16` ? BF16 : FP16) into OCP FP8 E4M3FN (`out_fp8` [rows][K])
/// with per-row scales `scales[r] = amax(row r) / 448.0f`.
void rows_fp8_f16(const uint16_t* x16, bool src_bf16, int64_t rows, int64_t K, uint8_t* out_fp8, float* scales,
                  void* stream);

/// Same as `rows_fp8_f16` reading FP32 rows `x [rows][ldx]`.
void rows_fp8_f32(const float* x, int64_t ldx, int64_t rows, int64_t K, uint8_t* out_fp8, float* scales, void* stream);

/// Scales FP32 raw dot-product sums `y [T][ldy]` in place: y[t, n] = y[t, n] * sx[t] * sw[n] + bias[n].
void fp8_scale_f32(float* y, int64_t T, int64_t N, int64_t ldy, const float* sx, const float* sw, const float* bias,
                   void* stream);

/// Scales BF16 raw dot-product sums `y16 [T][ldy]` in place: y16[t, n] = bf16(f32(y16[t, n]) * sx[t] * sw[n] + bias[n]).
void fp8_scale_bf16_inplace(uint16_t* y16, int64_t T, int64_t N, int64_t ldy, const float* sx, const float* sw,
                            const float* bias, void* stream);

/// Whether `stream`'s GPU has a hardware-accelerated FP8 E4M3 GEMM path (verified once per device by a 64x64x64 trial).
bool fp8_gemm_ok(void* stream);

/// Dense FP8 E4M3 GEMM: Y[T, N] (`bf16_out` ? BF16 : FP32, stride ldy) = (X[T, K] . W[N, K]^T) * sx[t] * sw[n] + bias[n].
/// Returns false (nothing written) if unsupported on this GPU or shape.
bool fp8_gemm(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, const float* bias, void* Y,
              int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, void* stream);

/// Grouped MoE FP8 E4M3 GEMM: for each expert e in [0, G), rows bounds[e] .. bounds[e+1] of X/sx/Y (FP32, stride N)
/// multiplied by W + e * w_stride and sw + e * sw_stride. Returns false if unsupported.
bool fp8_gemm_grouped(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, int64_t w_stride,
                      int64_t sw_stride, float* Y, const int32_t* bounds, int G, int64_t N, int64_t K, void* stream);

}  // namespace strata::kernels
