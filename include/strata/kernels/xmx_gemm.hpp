// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/xmx_gemm.hpp - the prompt path's matrix products on the XMX engines (SYCL joint_matrix).
//
// Y[T, N] (fp32, row stride ldy) = X[T, K] . W[N, K]^T with X and W row-major in FP16 or BF16 and FP32 accumulation.
#pragma once

#include <cstdint>

namespace strata::kernels {

enum class XmxType { f16, bf16 };

/// Whether the compute device runs the XMX kernels for inputs of type `t` (joint_matrix 8 x 16 x 16 with FP32
/// accumulators and 16-wide sub-groups, as it reports them; STRATA_NO_XMX=1 says no).  Without them the products run
/// through DP4a.  For matrix_report's has_form: a path asks for its form there.
bool xmx_available(XmxType t);

/// Whether the compute device runs FP16 products on its matrix engines (the XMX kernels, or mma_gemm's joint_matrix).
bool f16_matrix_engines();

/// Whether the compute device's matrix engines take FP16 inputs and not BF16 ones (NVIDIA's before sm_80): its BF16
/// products are faster through FP16 (prefill::Gemm::bf16).
bool f16_only_matrix_engines();

/// Whether xmx_gemm runs inputs of type `t` on the compute device's matrix engines through mma_gemm (Intel's 8 x 8 x 16
/// XMX on Alchemist, NVIDIA's tensor cores, the WMMA of RDNA3 and RDNA4), the kernels prefill::Gemm measures against
/// the library to pick the faster (`kn`: also gemm_kn, FP16 only).  False on GPUs that run xmx_gemm's own 8 x 16 x 16
/// XMX kernels (unless XESTRATA_MMA=1) and without matrix engines.
bool mma_products(XmxType t, bool kn = false);

/// Y[T, N] (row stride ldy) = X[T, K] . W[K, N], W as it is (row stride ldw), FP16 in, FP32 out, on mma_gemm where
/// mma_products(f16, true); false, with nothing queued, where it is not or the shape is not its (N, ldw and ldy
/// multiples of 16, K of 32, X, W, Y 64-byte aligned).
bool gemm_kn(const uint16_t* X, const uint16_t* W, int64_t ldw, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
             void* stream);

/// The path xmx_gemm takes for inputs of type `t` on the compute device, for the startup report: "XMX 8x16x16/16",
/// "joint_matrix <m>x<n>x<k>/<sg>" / "WMMA <m>x<n>x<k>/<sg>" (mma_gemm, the tile shape and sub-group size reported by
/// a GPU without the XMX kernels), or "DP4a".
const char* gemm_path(XmxType t);

/// Whether xmx_gemm takes the product: N a multiple of 16, K of 32, ldy of 16, and X, W, Y 64-byte aligned (the 2D
/// block loads and stores).  The others go to gemm_rows.
bool xmx_gemm_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t K, int64_t ldy) noexcept;

/// `accumulate`: Y += X . W^T (Y read before the product is added, in FP32); on the XMX engines, and without
/// them through gemm_rows.  (An image engine's LoRA delta adds into a product's output this way.)
void xmx_gemm(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
              void* stream, bool accumulate = false);

/// The fewest rows xmx_gemm_f32x takes plus one: from there xmx_gemm splits no product's K (its sums' order is
/// xmx_gemm_f32x's).
constexpr int64_t kF32xRows = 256;
/// xmx_gemm in FP16 with X in FP32 rows (K values a row, 64-byte aligned): each tile of X converted to FP16 (to nearest
/// even, as f32_to_f16_bulk converts) in local memory as the product reads it, so that Y is xmx_gemm's of the converted
/// rows (the same bits) without them written and read back.  Only on xmx_gemm's own XMX kernels (not mma_gemm's) and
/// at more than kF32xRows rows; false, nothing queued, elsewhere.
bool xmx_gemm_f32x(const float* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   void* stream);

/// The products of G experts in one launch (FP16): expert e multiplies rows bounds[e] .. bounds[e + 1] of X (and
/// writes them in Y, ldy = N) by its weights at W + e * w_stride.  `bounds` is on the device; `max_rows` bounds every
/// expert's row count (it sizes the launch).
void xmx_gemm_grouped(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, const int32_t* bounds, int G,
                      int64_t max_rows, int64_t N, int64_t K, void* stream);

/// Y = X . W^T, one sub-group an output: the small products xmx_gemm does not take.
void gemm_rows(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               void* stream, bool accumulate = false);

}  // namespace strata::kernels
