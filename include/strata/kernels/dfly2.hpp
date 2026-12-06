// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/dfly2.hpp - SYCL kernels for the Q4DFly2DraftModel (DFly2-KV) Zero-KV drafter.
//
// Large linear projections reuse df2_gemm (Q8_0 tiled) and bf16_gemv_fp32_mmvf[_multi] (BF16).
// Context attention over the target QSA layers' <=2051 selected entries reuses qsa_decode_attn_partial_batch,
// qsa_decode_attn_step, and qsa_attn_partial_finalize. This header holds only the small glue and intra-block
// attention kernels specific to DFly2-KV. All launches are asynchronous on `stream`, allocate nothing, and
// are graph-capturable.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Host-side FP64 partial RoPE cos/sin table for `rows` positions:
/// table[r][0][i] = cos(pos[r] * theta^(-2*i / rotary_dim)), table[r][1][i] = sin(...) for i < rotary_dim / 2.
void dfly2_rope_table_cpu(const int32_t* pos, int rows, int rotary_dim, double theta, float* table);

/// Builds the 8-row block input from anchor embedding, MTP fusion output/gate, and mask embedding:
///   h[0][d] = anchor_emb[d] + fused[d] * gate[d]
///   h[r][d] = mask_emb[d]   for r = 1 .. block_size - 1
void dfly2_init_block(const float* anchor_emb, const float* fused, const float* gate, const float* mask_emb,
                      float* h, int hidden, int block_size, void* stream);

/// Fused block initialization + layer-0 RMSNorm + optional planar Q8_0 quantization in one launch:
///   h[0][d] = anchor_emb[d] + fused[d] * gate[d];  h[r][d] = mask_emb[d] (r >= 1)
///   nv = rms_norm(h[r], gamma, eps) -> out_f32 (if non-null) and/or planar Q8_0 (xq, xd) (if non-null).
void dfly2_init_block_rms_quant(const float* anchor_emb, const float* fused, const float* gate, const float* mask_emb,
                                const float* gamma, float* h, float* out_f32, void* xq, float* xd,
                                int block_size, int hidden, float eps, void* stream);

/// Per-head RMSNorm + NeoX partial RoPE (first `rotary_dim` channels rotated in pairs `(j, j + rotary_dim/2)`,
/// remaining `rotary_dim .. head_dim` normalized only). In-place (`out == x`) is supported.
/// `x` / `out`: [rows, n_heads, head_dim]; `gamma`: [head_dim] (with `+1.0` already folded);
/// `rope_table`: [rows, 2, rotary_dim / 2] from dfly2_rope_table_cpu.
void dfly2_head_norm_rope(const float* x, const float* gamma, const float* rope_table, float* out,
                          int rows, int n_heads, int head_dim, int rotary_dim, float eps, void* stream);

/// Fused Q (with optional interleaved `[q | gate]` stride) + K per-head RMSNorm + NeoX partial RoPE in one launch.
/// - `q_src`: [rows, n_head, q_head_stride] (use `2 * head_dim` for interleaved `[q | gate]`, `head_dim` otherwise)
/// - `q_out`: [rows, n_head, head_dim] (may alias `q_src` when `q_head_stride == head_dim`)
/// - `k_in` / `k_out`: [rows, n_kv, head_dim] (in-place supported)
void dfly2_qk_norm_rope_split(const float* q_src, int q_head_stride, const float* q_gamma, float* q_out,
                              const float* k_in, const float* k_gamma, float* k_out,
                              const float* rope_table, int rows, int n_head, int n_kv,
                              int head_dim, int rotary_dim, float eps, void* stream);

/// Fused dual RMSNorm + optional planar Q8_0 activation quantization of the concatenated `[2 * N]` vector:
///   cat[0..N)   = rms_norm(a, gamma_a, eps)
///   cat[N..2N)  = rms_norm(b, gamma_b, eps)
/// When `xq` and `xd` are non-null, writes planar Q8_0 blocks for `cat[0..2N)` matching `df2_quant_rows(..., 2*N, 1)`.
void dfly2_dual_rms_quant(const float* a, const float* gamma_a, const float* b, const float* gamma_b,
                          float* cat, void* xq, float* xd, int n, float eps, void* stream);

/// Elementwise 3-way residual accumulate with optional fused `q8_1` (Q81Rule::Decode) quantization in one launch:
///   dst[i] = dst[i] + a[i] + b[i]
/// When `x_q8_1` is non-null (`n % 32 == 0`), writes `q8_1` blocks matching `quantize_q8_1(..., Q81Rule::Decode)`.
void dfly2_add3_q8_1(float* dst, const float* a, const float* b, void* x_q8_1, int64_t n, void* stream);

/// Fused non-causal intra-block GQA attention + online-softmax merge with context partials `(o_ctx, m_ctx, l_ctx)`
/// + output sigmoid gate (`q_full[y, h, head_dim + d]`) + optional planar Q8_0 quantization in one launch.
/// Writes FP32 `out_f32` (when non-null) and/or planar Q8_0 `(xq, xd)` (when non-null) for `df2_gemm`.
void dfly2_block_attn_merge_gate_quant(const float* q_in, const float* k_d, const float* v_d,
                                       const float* o_ctx, const float* m_ctx, const float* l_ctx,
                                       const float* q_full, float* out_f32, void* xq, float* xd,
                                       int block_size, int n_head, int n_head_kv, int head_dim, float scale,
                                       void* stream);

/// Fused in-place residual add + RMSNorm + optional planar Q8_0 quantization:
///   h[r, i] += delta[r, i]
///   nv = rms_norm(h[r], gamma, eps)
/// Writes `out_f32` (may alias `h` when `xq == nullptr`) and/or planar Q8_0 `(xq, xd)` for `df2_gemm`.
void dfly2_add_rms_quant(float* h, const float* delta, const float* gamma, float* out_f32,
                         void* xq, float* xd, int rows, int n, float eps, void* stream);

/// Stages varying per-round device inputs (`prev_hidden`, `step`, `n_layers` QSA selection rows, `anchor_tok`, and
/// optional GPU-computed partial RoPE table) into fixed-address graph buffers in a single kernel launch.
void dfly2_stage_inputs(const float* prev_hidden_src, float* prev_hidden_dst, int hidden,
                        const int32_t* step_src, int32_t* step_dst,
                        const int32_t* const* sel_srcs, int32_t* sel_dst, int n_layers, int64_t cap,
                        int32_t anchor_tok, int32_t* d_tok0, void* stream,
                        const float* rope_inv_freq = nullptr, float* rope_dst = nullptr,
                        int32_t rope_pos0 = 0, int block_size = 0, int rotary_dim = 0);

/// Broadcasts one QSA selection row (`src_ids[cap]`, `src_step[kStepCount]`) to `n_rows` contiguous rows so
/// `qsa_decode_attn_partial_batch` can attend all block queries against the same target QSA selection in one call.
void dfly2_broadcast_qsa_sel(const int32_t* src_ids, const int32_t* src_step, int32_t* dst_ids, int32_t* dst_steps,
                             int64_t cap, int n_rows, void* stream);

/// Fused BF16 block-gate projection + block-gated causal intra-block attention + optional planar Q8_0 quantization
/// for Q4AttentiveCorrection at slot `slot_idx` (0 .. max_block_slots - 1):
/// computes `gate_raw[h] = dot(cat_in[0..gate_dim), block_gate_w[h])` (or `[cat_in[0..gate_dim/2), cat_hi[0..gate_dim/2)]`
/// when `cat_hi` is non-null), attends `q [n_head, head_dim]` over `blk_k / blk_v [0..slot_idx, n_head_kv, head_dim]`
/// with relative bias `block_rel_bias[h, slot_idx - j]` and sink `block_sink[h]`, computes
/// `val = ctx_out + read * tanh(gate_raw[h] + block_gate_bias[h, slot_idx])`, and writes FP32 `out_f32` (when
/// non-null, may alias `ctx_out`) and/or planar Q8_0 `(xq, xd)` (when non-null) for `df2_gemm`.
void dfly2_attentive_block_gated_quant(const float* q, const float* blk_k, const float* blk_v,
                                       const float* block_rel_bias, const float* block_sink,
                                       const float* cat_in, const uint16_t* block_gate_w, int gate_dim,
                                       const float* block_gate_bias, const float* ctx_out,
                                       float* out_f32, void* xq, float* xd,
                                       int slot_idx, int n_head, int n_head_kv, int head_dim,
                                       int max_block_slots, float scale, void* stream,
                                       const float* cat_hi = nullptr);

/// Fused HC split-projection combine for slot `slot >= 1`: adds precomputed hidden-half outputs (`*_h`) into the
/// slot's embed-half outputs (`*_e`), optionally writes slot 0's K/V (`k0_h + k_e`, `v0_h + v_e` when `k0_out` and
/// `v0_out` are non-null, sharing `anchor_emb`'s embed-half product), and computes `silu(gate) * up` with optional
/// planar Q8_0 quantization into `(xq, xd)` (or FP32 `glu_out`).
void dfly2_hc_combine_slot(const float* gate_h, const float* up_h, const float* q_h, const float* k_h,
                           const float* v_h, float* gate_e, float* up_e, float* q_e, float* k_e, float* v_e,
                           const float* k0_h, const float* v0_h, float* k0_out, float* v0_out,
                           float* glu_out, void* xq, float* xd,
                           int hc_inter, int q_dim, int kv_dim, void* stream);

/// Elementwise FP32 SwiGLU: out[i] = silu(gate[i]) * up[i] for n elements (used by BF16 matrix path).
void dfly2_swiglu(const float* gate, const float* up, float* out, int64_t n, void* stream);

}  // namespace strata::kernels
