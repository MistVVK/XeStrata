// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// include/strata/kernels/rad_ops.hpp - shared GPU helper kernels for .rad v2 models and .rad-embedded DFlash2
// drafters (row split for fused projections, FP16->rotated-i8 activation quantizer, OCP-MXFP4 linear GEMV/dequant,
// 2-bit asymmetric draft head GEMV, top-32 candidate selection, and exact target-head top-32 -> top-16 rescoring).
#pragma once


#include "strata/prefill/act_contract.hpp"
#include "strata/kernels/iqr.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels::rad_ops {

constexpr int kRadDraftTopCands = 32;
constexpr int kRadDraftTopBlocks = 64;

/// Split a row-major fused FP32 matrix `src [M, na + nb]` into `a [M, na]` and `b [M, nb]`.
void split_rows_f32(const float* src, float* a, float* b, int M, int64_t na, int64_t nb, void* stream);

/// Fused fwht128 + int8 activation quantization directly from FP16 rows (e.g. GDN prefill output `P.y16`).
void had_quant_act_i8_f16(const uint16_t* x_f16, int64_t ldx, int M, int K, int8_t* q, float* s,
                          iqr::ActScaleMode mode, void* stream);

/// Dequantize a row slice `[row0 .. row0 + n_rows)` of an IQR-V4 `TrellisMad` or `SignedI8` weight matrix directly to
/// FP16 (`out_f16 [n_rows, K]`) scaled by `sqrt(128)` so it pairs with orthonormal `(1/sqrt(128)) * fwht128(x)` in
/// shared `prefill::Gemm::f16` (`oneDNN` / `rocBLAS` / `cuBLAS` / `xmx_gemm`).
/// Pass `unrotated` for a SignedI8 matrix paired with unrotated inputs (no sqrt(128) factor).
void iqr_dequant_f16(const iqr::WeightDev& w, int64_t row0, int64_t n_rows, uint16_t* out_f16, void* stream,
                     bool unrotated = false);

/// Fused RMSNorm + orthonormal `(1/sqrt(128)) * fwht128` -> FP16 `[M, K]` (optionally also writing unrotated FP32
/// `norm_out [M, K]` when non-null).
void rmsnorm_fwht_f16(const float* x, const float* norm_w, int M, int K, float eps, uint16_t* out_f16, float* norm_out,
                      void* stream);

/// Fused SwiGLU (`silu(gate) * up`) + orthonormal `(1/sqrt(128)) * fwht128` -> FP16 `[M, K]`. When `up == nullptr`,
/// `gate` is interleaved `[M, 2*K]` (`[gate(K), up(K)]`). Optionally writes unrotated FP32 `act_out [M, K]`.
// Keeps the residual in FP32; performs squared sum and FWHT on the newly added register values.
inline constexpr int kAddRmsnormMaxCols = 8192;
void add_rmsnorm_fwht_f16(prefill::ActView residual, prefill::ActView delta, const float* norm_w, float eps,
                          prefill::ActView out, float* norm_out, void* stream);

void gated_fwht_f16(const float* gate, const float* up, int M, int K, uint16_t* out_f16, float* act_out, void* stream);
/// Same as `gated_fwht_f16` reading FP16 (`bf16 == false`) or BF16 (`bf16 == true`) gate/up inputs, saturating output to FP16.
void gated_fwht_f16_from_16(const uint16_t* gate, const uint16_t* up, bool bf16, int M, int K, uint16_t* out_f16,
                            float* act_out, void* stream);

/// Orthonormal `(1/sqrt(128)) * fwht128` from FP32 or FP16 rows -> FP16 `[M, K]`.
void fwht_f16_from_f32(const float* x, int64_t ldx, int M, int K, uint16_t* out_f16, void* stream);
void fwht_f16_from_f16(const uint16_t* x_f16, int64_t ldx, int M, int K, uint16_t* out_f16, void* stream);

/// Quantize FP32 activation rows `x [M, ldx]` (width `K`, `K % 32 == 0`) into per-32-element symmetric int8 blocks:
/// `xq [M, K]`, `xs [M, K/32]`, and optional per-block integer sum `xsum [M, K/32]` (for u2 affine zero-point).
void quant_rows_q8_32(const float* x, int64_t ldx, int M, int K, int8_t* xq, float* xs, float* xsum, void* stream);

/// OCP-MXFP4 DP4a GEMV using per-32-element int8 activations (`xq [M, K]`, `xs [M, K/32]`).
void mxfp4_gemv_q8(const uint8_t* codes, const uint8_t* scales, const int8_t* xq, const float* xs, float* y,
                   int64_t ldy, int M, int N, int K, void* stream, bool add = false);

/// OCP-MXFP4 DP4a fused SwiGLU gate+up GEMV using per-32-element int8 activations.
void mxfp4_swiglu_gemv_q8(const uint8_t* codes, const uint8_t* scales, const int8_t* xq, const float* xs, float* out,
                          int64_t ld_out, int M, int N, int K, void* stream);

/// 2-bit asymmetric affine DP4a GEMV (`dflash.draft_head.weight`, group=128) using per-32-element int8 activations
/// and precomputed per-32-element sums `xsum [M, K/32]`.
void u2_affine_gemv_q8(const uint8_t* codes, const uint16_t* scale_f16, const uint8_t* zero_u8, const int8_t* xq,
                       const float* xs, const float* xsum, float* logits, int64_t ld_logits, int M, int N, int K,
                       void* stream);

/// OCP-MXFP4 GEMV (`codes` [N, K/2] even_low E2M1 nibbles, `scales` [N, K/32] E8M0) for small M (1..16).
void mxfp4_gemv(const uint8_t* codes, const uint8_t* scales, const float* x, int64_t ldx, float* y, int64_t ldy,
                int M, int N, int K, void* stream, bool add = false);

/// OCP-MXFP4 fused SwiGLU gate+up GEMV (`codes` [2*N, K/2] gate then up) -> FP32 `out [M, N]` = silu(gate) * up.
void mxfp4_swiglu_gemv(const uint8_t* codes, const uint8_t* scales, const float* x, int64_t ldx, float* out,
                       int64_t ld_out, int M, int N, int K, void* stream);

/// Exact OCP-MXFP4 -> FP16 dequantization of column slice `[col0 .. col0 + K)` from `[N, K_total]` (`K_total == 0`
/// means `K`) for batched prompt context GEMM.
void mxfp4_dequant_f16(const uint8_t* codes, const uint8_t* scales, int64_t N, int64_t K, uint16_t* out_f16,
                       void* stream, int64_t col0 = 0, int64_t K_total = 0);

/// Convert FP32 row slice `src [rows, lds]` starting at column `col0` (`cols` wide) to contiguous FP16 `[rows, cols]`.
void f32_to_f16_slice(const float* src, int64_t lds, int64_t col0, int rows, int64_t cols, uint16_t* dst, void* stream);

/// Symmetric per-512-element int8 quantization/dequantization for `DraftRingHistory` activation logging and replay.
void quant_rows_i8_512(const float* x, int rows, int cols, int8_t* q, float* scales, void* stream);
void dequant_rows_i8_512(const int8_t* q, const float* scales, int rows, int cols, float* x, void* stream);

/// 2-bit asymmetric affine GEMV (`codes` [N, K/4] packed u2, `scale_f16` [N, K/128] f16, `zero_u8` [N, K/128] u8):
/// dequant(w) = (code - zero) * scale_f16; computes `logits [M, N]` for M = 1..16.
void u2_affine_gemv(const uint8_t* codes, const uint16_t* scale_f16, const uint8_t* zero_u8, const float* x,
                    int64_t ldx, float* logits, int64_t ld_logits, int M, int N, int K, void* stream);

/// Top-32 per row of `logits [rows, n]` (descending value, lower index breaks ties).
/// `scratch` requires `rows * kRadDraftTopBlocks * kRadDraftTopCands * 2` uint32 words.
void topk32(const float* logits, int n, int rows, uint32_t* scratch, float* val32, int32_t* tok32, void* stream);

/// Rescore `kRadDraftTopCands` (32) candidate token IDs per row against a vocabulary-weighted target head (`vhead`
/// with inverse map `vrow [n_vocab]`: `(bits << 28) | row_in_class`) and emit sorted exact top-16 `(val16, tok16)`.
/// `cand_scores` is a `float[M * kRadDraftTopCands]` device scratch buffer; `scratch` requires
/// `iqr::logits_vocab_scratch_bytes(M, head.cols)` bytes.
void vhead_rescore_top16(const iqr::VheadDev& head, const int32_t* vrow, const float* x, int64_t ldx,
                         const int32_t* cand32, int M, float* val16, int32_t* tok16, float* cand_scores, void* scratch,
                         void* stream);

/// Rescore `kRadDraftTopCands` (32) candidate token IDs per row against an unrotated `SignedI8` target head
/// (`IQ6R-L..IQ8R`) and emit sorted exact top-16 `(val16, tok16)`. `cand_scores` is `float[M * kRadDraftTopCands]`.
void i8_head_rescore_top16(const iqr::WeightDev& head_i8, const float* x, int64_t ldx, const int32_t* cand32, int M,
                           float* val16, int32_t* tok16, float* cand_scores, void* stream);

}  // namespace strata::kernels::rad_ops
