// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/cublaslt_gemm.hpp - C4b: NVIDIA cublasLt heuristic + budgeted workspace + FP16/BF16/FP8
// compute modes (contrib-llvm + CUDA only; compiles to zero-overhead no-op stubs in free / non-CUDA builds).
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Whether cublasLt is compiled in (contrib-llvm + CUDA), loaded at runtime, and usable on `stream`'s GPU.
/// Always false in free builds, on Intel/AMD GPUs, or when XESTRATA_NO_BLAS=1 / XESTRATA_CUBLASLT=0.
bool cublaslt_usable(void* stream);

/// Whether cublasLt native FP8 E4M3 matmul is supported on `stream`'s GPU (CUDA sm_89+ verified by a 64x64x64 trial).
bool cublaslt_fp8_usable(void* stream);

/// Row-major Y[T, N] (FP32, stride ldy) = X[T, K] . W[N, K]^T (+ Y when `accumulate`), X and W FP16 (`!bf16`) or BF16
/// (`bf16`), via cublasLt heuristic with workspace from PrefillVramBudget::BudgetSlot::CublasLtWorkspace.
/// Returns false (nothing submitted) if unavailable or heuristic finds no algorithm.
bool cublaslt_dense_f32(bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                        int64_t ldy, bool accumulate, void* stream);

/// Row-major Y16[T, N] (FP16, stride ldy) = X[T, K] . W[N, K]^T, X and W FP16, via cublasLt heuristic + workspace.
/// `f16_compute`: true uses CUBLAS_COMPUTE_16F (2x Tensor Core throughput on Ada/Ampere/Hopper); false uses
/// CUBLAS_COMPUTE_32F (FP32 accumulate -> FP16 output).
bool cublaslt_dense_f16(const uint16_t* X, const uint16_t* W, uint16_t* Y16, int64_t T, int64_t N, int64_t K,
                        int64_t ldy, bool f16_compute, void* stream);

/// Row-major Y[T, N] (`bf16_out` ? BF16 : FP32, stride ldy) = X[T, K] . W[N, K]^T, X and W OCP FP8 E4M3FN,
/// CUBLAS_COMPUTE_32F + FAST_ACCUM + heuristic + workspace.
/// `w_scale` and `x_scale` are optional device scalar float pointers (nullptr -> 1.0).
bool cublaslt_fp8_gemm(const uint8_t* X, const uint8_t* W, void* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       bool bf16_out, const float* w_scale, const float* x_scale, void* stream);

}  // namespace strata::kernels
