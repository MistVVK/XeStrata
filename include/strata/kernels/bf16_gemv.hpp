// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/bf16_gemv.hpp - the GEMV for a BF16 weight, P2.S5.
//
// WHY THIS EXISTS WHEN `s_gemv` ALREADY DOES.  `s_gemv` decodes the S-family canonical forms (S2/S4/S8) from
// `codes` + `scales`, and a BF16 weight is not one of them - it has no codes and no scales, it is a plain
// 16-bit matrix.  Six tensors per layer are in that state:
//
//     ssm_alpha.weight, ssm_beta.weight                 GDN,  [n_embd, 48]
//     indexer.q_proj.weight, indexer.k_proj.weight      QSA,  [n_embd, 512] and [n_embd, 128]
//     ple_value.weight                                  layer 1, [n_embd, n_embd]
//     ffn_gate_inp.weight                               handled inside `router_top10`
//
// The entry points follow the pinned CUDA single-token MMVF contract: BF16 weights, FP32 activations.  See
// docs/activation-contract.md for why activation precision depends on backend and batch geometry rather than weight
// type alone.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Single-token, contiguous 2D BF16-weight/F32-activation MMVF from the pinned llama.cpp CUDA path.
/// Preserves pair accumulation, adaptive block size and warp-XOR reduction order.
/// `w[o*n_in+i]` is BF16 bits; x/y are F32. n_in must be positive and even, n_out positive, both <= INT_MAX.
/// x must be 8-byte aligned, w 4-byte aligned, and y 4-byte aligned. Throws on invalid geometry/pointers.
/// The device buffers must not overlap; allocation bounds remain the caller's responsibility.
/// No allocations or synchronization, including when stream is null (the CUDA default stream).
void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream);
/// The same single-token MMVF for an F32 weight (ggml-cuda's mmvf with float weights): the router and the shared
/// expert's scalar gate of qwen35moe / qwen3moe, which their GGUFs keep in F32.  w must be 8-byte aligned.
void f32_gemv_fp32_mmvf(const float* x, const float* w, float* y, int64_t n_in, int64_t n_out, void* stream);
/// f32_gemv_fp32_mmvf for n_tok (1..8) activation rows x[t * ldx], outputs y[t * ldy + j]; one launch, the weight
/// read once, every output bit-identical to its own single-row call.  ldx even.
void f32_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in,
                              int64_t n_out, int n_tok, void* stream);
/// Indexed BF16-weight/FP32-activation GEMV for n_tok (1..8) rows:
/// y[t * ldy + j] = dot(w[ids[j]], x[t * ldx ..]) for j in [0, n_ids). Out-of-range ids yield -1e30f.
void bf16_gemv_fp32_indexed(const float* x, int64_t ldx, const uint16_t* w, const int32_t* ids, int64_t n_ids,
                            float* y, int64_t ldy, int64_t n_in, int64_t n_vocab, int n_tok, void* stream);
/// Indexed F32-weight/FP32-activation GEMV for n_tok (1..8) rows:
/// y[t * ldy + j] = dot(w[ids[j]], x[t * ldx ..]) for j in [0, n_ids). Out-of-range ids yield -1e30f.
void f32_gemv_fp32_indexed(const float* x, int64_t ldx, const float* w, const int32_t* ids, int64_t n_ids,
                           float* y, int64_t ldy, int64_t n_in, int64_t n_vocab, int n_tok, void* stream);
/// y[t * ldy + j] = x[t * ldx ..] . w[j * n_in ..] for n_tok rows at once, F32 throughout: the prompt's router and
/// shared-expert gate, where n_tok is hundreds and the MMVF would read the activations again for every output.  Sums
/// in another order than the MMVF (the same values to rounding).
void f32_gemm_rows(const float* x, int64_t ldx, const float* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
                   int64_t n_tok, void* stream);
/// bf16_gemv_fp32_mmvf for n_tok (1..8) activation rows x[t * ldx], outputs y[t * ldy + j]; one launch,
/// the weight read once, every output bit-identical to its own single-row call.
/// `skip_a`, `skip_b` (both or neither; device memory read when the launch runs, so a captured graph follows it): the
/// launch does nothing while *skip_a <= *skip_b, and y keeps what it held - for a product whose reader is known, at
/// run time, not to read it (the QSA indexer's queries while the selection is every cell).
void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream, const int32_t* skip_a = nullptr,
                               const int32_t* skip_b = nullptr);
/// Times bf16_gemv_fp32_mmvf's single-row forms (when `n_in % 8 == 0`) and bf16_gemv_fp32_mmvf_multi's two forms
/// (a row a work-group, 4 rows a work-group: the same bits) for 2..min(max_t, 8) rows on the stream's device for an
/// n_in x n_out matrix, and keeps the faster for each; call it before any graph is recorded (once a device and shape).
/// If `w_dev` is non-null, it is read in place without allocating a second copy of the weight matrix.
/// XESTRATA_MMVF_ROWS=0|1 fixes the multi-row form; XESTRATA_MMVF_T1=0|1|2|3 fixes the single-row form.
void bf16_gemv_fp32_mmvf_multi_tune(int64_t n_in, int64_t n_out, void* stream,
                                    const uint16_t* w_dev = nullptr, int max_t = 8);
/// Single-token fused Q/K/V BF16 GEMV: computes y0 = w0 * x, y1 = w1 * x, y2 = w2 * x in one launch, sharing x across
/// rows. Returns false (launching nothing) if geometry or 16-byte alignment does not match the vectorized path.
bool bf16_gemv_fp32_triple(const float* x, const uint16_t* w0, float* y0, int64_t n_out0,
                           const uint16_t* w1, float* y1, int64_t n_out1,
                           const uint16_t* w2, float* y2, int64_t n_out2, int64_t n_in, void* stream);
/// Single-token fused gate + up + SwiGLU BF16 GEMV: computes y[r] = silu(w_gate[r] . x) * (w_up[r] . x) in one launch
/// without materializing gate/up intermediates. Returns false (launching nothing) if geometry/alignment does not match.
bool bf16_gemv_fp32_swiglu(const float* x, const uint16_t* w_gate, const uint16_t* w_up, float* y,
                           int64_t n_in, int64_t n_out, void* stream);
/// bf16_gemv_fp32_mmvf_multi(x, ldx, w, y, ldy, n_in, n_out, n_tok) and an auxiliary
/// bf16_gemv_fp32_mmvf_multi(x, ldx, w_aux, y_aux, ldy_aux, n_in, n_out_aux, n_tok) in one launch, every output the two
/// calls' bits (e.g. router + shared_gate or qsa_idx_q + qsa_idx_k). 1..8 rows (`n_out_aux > 1` supported for n_tok==1).
/// Returns false, launching nothing, when the main product takes an incompatible form.
bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream, int64_t n_out_aux = 1);
/// Single-token (n_tok == 1) fused BF16 GEMV (`y = w * x`, plus optional `y_aux = w_aux * x` when `w_aux != nullptr &&
/// n_out_aux > 0`) and MIX2 v2 Group128 Hadamard activation quantization of the same FP32 input `x[0..n_in)` into
/// `(xq_out, xs_out)`, piggybacking 1-2 quantization work-groups onto the GEMV grid with zero barriers and zero SLM.
/// `fwht_block` must be 0, 128, or 256 and `n_in` a multiple of `max(128, fwht_block)`. Returns false (launching
/// nothing) when geometry or 16-byte alignment does not match the vectorized single-token path.
bool bf16_gemv_fp32_mmvf_t1_hadquant_v2(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                                        const uint16_t* w_aux, float* y_aux, int64_t n_out_aux, int fwht_block,
                                        const float* smooth_inv, const uint8_t* sign_u8, int8_t* xq_out,
                                        float* xs_out, void* stream);
/// Multi-token (1..8) fused BF16 GEMV (+ optional auxiliary BF16 GEMV) and MIX2 v2 Group128 Hadamard activation
/// quantization of `x` into `(xq_out, xs_out)` in one launch. Returns false when geometry/alignment or MMA dispatch
/// does not match the fused vectorized path.
bool bf16_gemv_fp32_mmvf_multi_hadquant_v2(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                           int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                           int64_t ldy_aux, int64_t n_out_aux, int fwht_block, const float* smooth_inv,
                                           const uint8_t* sign_u8, int8_t* xq_out, float* xs_out, void* stream);
/// Multi-token FP32-activation GEMV against Q8_0 row-split weights (`kNativeQ8Rows`: n_in int8 values, then n_in/32
/// fp16 scales per row; n_in must be a multiple of 128). Supports 1..kWindowMaxT tokens and optional skip_a/skip_b.
void q8_rows_gemv_fp32_multi(const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy, int64_t n_in,
                             int64_t n_out, int n_tok, void* stream, const int32_t* skip_a = nullptr,
                             const int32_t* skip_b = nullptr);
/// Same as q8_rows_gemv_fp32_multi plus a 1-row BF16 auxiliary projection (`w_aux` -> `y_aux`) in the same launch.
void q8_rows_gemv_fp32_multi_aux(const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy, int64_t n_in,
                                 int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                                 void* stream);
/// Multi-token (1..8) fused Q8_0 row-split GEMV (+ optional 1-row BF16 aux) and MIX2 v2 Group128 Hadamard activation
/// quantization of `x` into `(xq_out, xs_out)` in one launch. Returns false if unsupported.
bool q8_rows_gemv_fp32_multi_hadquant_v2(const float* x, int64_t ldx, const uint8_t* w_q8, float* y, int64_t ldy,
                                         int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                         int64_t ldy_aux, int fwht_block, const float* smooth_inv,
                                         const uint8_t* sign_u8, int8_t* xq_out, float* xs_out, void* stream);

}  // namespace strata::kernels
