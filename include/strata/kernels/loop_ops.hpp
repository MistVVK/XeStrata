// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/loop_ops.hpp - shared parameterized device-side kernels for looped-core, Attention-Residual,
// ShortConv, L2-clipped QK/R, SiTU, softcap, and sigmoid-bias MoE routing architectures (Stage 3c: B1, B3, B4, B6, B7,
// B12, B14).  Every shape and constant is passed at run time; zero baked model dimensions.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// B1: RMSNorm post-embedding rows [M][D] with `norm_w[D]` and `eps`; rows where `is_img != nullptr && is_img[m] != 0`
/// bypass normalization and copy `img_emb[m]` verbatim into `out[m]`.  `out` may alias `raw_emb`.
void embed_norm_rows(const float* raw_emb, const float* norm_w, const uint8_t* is_img, const float* img_emb, float* out,
                     int M, int D, float eps, void* stream);

/// B3: Attention-Residual mix over `n_blocks` stored blocks (`blocks_buf + s * block_stride + m * D`) plus current
/// residual (`cur_buf + m * D`) for `n_queries` query vectors (`queries[q][D]`) -> `out_buf[q][M][D]`.
/// `n_blocks` in [0, 15], `n_queries` in [1, 8].
void attn_res_mix(const float* blocks_buf, const float* cur_buf, const float* queries, float* out_buf, int n_blocks,
                  int block_stride, int M, int D, int n_queries, float eps, void* stream);

/// Fused single-query Attention-Residual mix + weighted RMSNorm (`norm_w[D]`, `eps`) -> `out_buf[M][D]`.
void attn_res_mix_norm(const float* blocks_buf, const float* cur_buf, const float* query, const float* norm_w,
                       float* out_buf, int n_blocks, int block_stride, int M, int D, float eps, void* stream);

/// Single-token fused post-QKV pipeline: Q/R L2 clip + log-scale tau AND K/V ShortConv4 + K L2 clip + V RMSNorm +
/// FP16 KV-cache store in one kernel launch (eliminates intermediate K/V global round-trips).
void post_qkv_fused_m1(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const float* k_raw,
                       const float* v_raw, const float* static_w_k, const float* static_w_v, const float* dyn_taps_k,
                       const float* dyn_taps_v, float* hist_k, float* hist_v, uint16_t* k_cache, uint16_t* v_cache,
                       const int32_t* slot_ids, const int32_t* pos_buf, int n_head, int n_head_kv, int head_dim,
                       int d_rel, float qk_clip, float rel_clip, int log_scale_floor, float log_scale_alpha, float eps,
                       bool is_swa, int swa_win, int kv_stride, void* stream);

/// Single-token fused static ShortConv4 + residual add or Attention-Residual block boundary save/reset.
void sconv4_m1_res_or_block(const float* x_in, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                            float* cur_buf, float* block_dst, int D, bool is_block_boundary, void* stream);

/// Single-token fused MoE weighted-pair reduction + static ShortConv4 + residual add into `cur_buf`.
/// When `topk_idx != nullptr`, pairs with `topk_idx[k] < 0` (CED-deferred slots) are skipped.
void moe_reduce_sconv4_add_m1(const float* y_pairs, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                              float* cur_buf, int D, int top_k, void* stream, const int32_t* topk_idx = nullptr);

/// B4a: RMS-normalize `cur_buf[M][D]` and `msg_buf[M][D]` independently and concatenate into `cat_out[M][2 * D]`.
void loop_ctrl_cat_rms(const float* cur_buf, const float* msg_buf, float* cat_out, int M, int D, float eps,
                       void* stream);

/// B4b: Apply rank-`rank` loop controller gates (`gate_buf[M][rank]`, `w_gain[D][rank]`, `w_forget[D][rank]`) to blend
/// `cur_buf` and `msg_buf` with tanh(clamp(., -15, 15)), then optionally RMSNorm with `norm_w[D]` and `eps`.
/// `out_buf` may alias `cur_buf`.  `rank` in [1, 256].
void loop_ctrl_apply_norm(const float* cur_buf, const float* msg_buf, const float* gate_buf, const float* w_gain,
                          const float* w_forget, const float* norm_w, float* out_buf, int M, int D, int rank, float eps,
                          bool do_norm, void* stream);

struct LoopCtrlApply {
    const float *cur, *msg, *gate, *gain, *forget, *norm;
    float* out;
};

/// Submit three independent tiled controller blends and their per-row norms in two launches.
/// Returns false before submission if the tiled implementation cannot take the inputs.
bool loop_ctrl_apply_norm3(const LoopCtrlApply (&ctrl)[3], int M, int D, int rank, float eps, void* stream);

struct ShortConvResidual {
    float* cur = nullptr;    ///< add to cur, or replace it when block is provided
    float* block = nullptr;  ///< save the previous cur on a block boundary
};

/// B6: 4-tap causal depthwise short convolution across `n_active_slots` slots, each with its ordered token indices
/// `(slot_tok_off, slot_tok_cnt, slot_tok_idx)`.  `static_w` is [C][4]; `dyn_taps` (optional, null when none) is
/// [M][n_dyn_heads][4] where channel `c` maps to head `c / head_dim`.  `hist_pool` is [n_slots][3][C].
/// When `ring_out != nullptr && ring_cap > 0`, slot 0's first `ring_cap` post-step histories are saved for O(1) rollback.
void shortconv4_multi(const float* x_in, const float* static_w, const float* dyn_taps, float* hist_pool,
                      const int32_t* active_slots, const int32_t* slot_tok_off, const int32_t* slot_tok_cnt,
                      const int32_t* slot_tok_idx, float* y_out, int n_active_slots, int C, int n_dyn_heads,
                      int head_dim, void* stream, float* ring_out = nullptr, int ring_cap = 0, int total_M = 0,
                      ShortConvResidual residual = {});

/// B7a: Per-head Q (and optional R) scale, L2 clip (`qk_clip`, `rel_clip`), and non-SWA log-scale
/// `tau = 1 + log_scale_alpha * log(max(1, (pos + 1) / log_scale_floor))`.
void qr_l2_clip_tau(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const int32_t* pos_buf,
                    int M, int n_head, int head_dim, int d_rel, float qk_clip, float rel_clip, int log_scale_floor,
                    float log_scale_alpha, bool is_swa, void* stream);

/// B7b: Per-head K L2 clip (`qk_clip`) and V RMSNorm (`eps`), stored as FP16 into `[slot][kpos][n_head_kv][head_dim]`.
void kv_clip_rms_store_f16(const float* k_in, const float* v_in, uint16_t* k_cache, uint16_t* v_cache,
                           const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv, int head_dim,
                           float qk_clip, float eps, bool is_swa, int swa_win, int kv_stride, void* stream);

/// Range-filtered B7b for tiered / paged global KV caches: stores only rows whose `pos_buf[m]` lies inside
/// `[range_start, range_start + range_len)` into local position `pos_buf[m] - range_start` of a
/// `[n_slots][range_len][n_head_kv][head_dim]` FP16 buffer.
void kv_clip_rms_store_f16_range(const float* k_in, const float* v_in, uint16_t* k_cache, uint16_t* v_cache,
                                 const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv, int head_dim,
                                 float qk_clip, float eps, int range_start, int range_len, void* stream);

/// B12: Standalone elementwise parameterized SiTU:
/// `out[i] = beta * tanh(clamp(gate[i] / beta, -15, 15)) * sigmoid(gate[i]) * linear_beta * tanh(clamp(up[i] / linear_beta, -15, 15))`.
void situ_f32(const float* gate, const float* up, float* out, int64_t n, float beta, float linear_beta, void* stream);

/// B14a: In-place logit softcap `x = cap * tanh(clamp(x / cap, -15, 15))` (no-op when `cap <= 0`).
void logit_softcap(float* logits, int64_t total, float cap, void* stream);

/// B14b: Sigmoid (+ optional `r_bias[n_experts]`) top-`k_used` router selection with `route_scale` normalization.
/// `n_experts` in [1, 512], `k_used` in [1, 16].
/// Optional CED-MoE (arXiv:2611.34983): when `ced_native_k > k_used`, normalize over top-`ced_native_k` without
/// renormalizing retained weights; when `ced_theta` in `(0, 0.99)`, defer suffix slots where prefix-relative score
/// `p_j / (cumsum(p)_j + 1e-9) < ced_theta` by emitting sentinel `id = -1`, `weight = 0.0f`.  When `ced_active_acc != nullptr`,
/// atomically adds the number of retained (non-deferred) expert assignments to `*ced_active_acc`.
void router_sigmoid_bias_topk(const float* r_logits, const float* r_bias, int32_t* topk_idx, float* topk_w, int M,
                              int n_experts, int k_used, float route_scale, void* stream, int ced_native_k = 0,
                              float ced_theta = 0.0f, uint32_t* ced_active_acc = nullptr);

/// Looped Qwen3.8-27B PreFoldedWorkspaceEntry in FP32:
///   ns = rms_norm(s_prev, norm_s, eps_norm), na = rms_norm(anchor, norm_a, eps_norm)
///   s_hat = rms_match(ns, anchor, eps_match)
///   delta = (cat([ns, na]) @ entry_a^T) @ entry_b^T
///   out = anchor + gs_eff * (s_hat - anchor) + gm_eff * delta
/// `cat_scratch` holds [M, 2 * D], `rank_scratch` [M, rank], `delta_scratch` [M, D]; `out` may alias `s_prev`.
void loop_workspace_entry(const float* anchor, const float* s_prev, const float* norm_a, const float* norm_s,
                          const float* gs_eff, const float* gm_eff, const float* entry_a, const float* entry_b,
                          float* out, float* cat_scratch, float* rank_scratch, float* delta_scratch, int M, int D,
                          int rank, float eps_norm, float eps_match, void* stream);

/// Looped Qwen3.8-27B PreFoldedCrossPassMixer in FP32:
///   u = rms_norm(m_prev, norm_w, eps_norm)
///   delta = (u @ mix_a^T) @ mix_b^T
///   x = x + dk_eff * x + g_eff * delta
/// `u_scratch` and `delta_scratch` hold [M, D], `rank_scratch` holds [M, rank].
void loop_cross_pass_mix(const float* m_prev, const float* norm_w, const float* mix_a, const float* mix_b,
                         const float* g_eff, const float* dk_eff, float* x, float* u_scratch, float* rank_scratch,
                         float* delta_scratch, int M, int D, int rank, float eps_norm, void* stream);

/// Looped Qwen3.8-27B / Flash-Next low-rank projections in FP32:
///   loop_lora_proj_a:     rank_scratch[m, r] = (x[m] @ lora_a^T)[r]
///   loop_lora_proj_b_add: y[m, j] += (rank_scratch[m] @ lora_b_eff^T)[j]
///   loop_lora_add:        proj_a followed by proj_b_add.
/// `lora_a` is [rank, n_in] and `lora_b_eff` is [n_out, rank]; `rank_scratch` holds [M, rank].
void loop_lora_proj_a(const float* x, int64_t ldx, const float* lora_a, float* rank_scratch, int M, int n_in, int rank,
                      void* stream);
void loop_lora_proj_b_add(const float* rank_scratch, const float* lora_b_eff, float* y, int64_t ldy, int M, int n_out,
                          int rank, void* stream);
void loop_lora_add(const float* x, int64_t ldx, const float* lora_a, const float* lora_b_eff, float* y, int64_t ldy,
                   float* rank_scratch, int M, int n_in, int n_out, int rank, void* stream);

/// BF16 low-rank projection pair used by LoRA hooks and cross-pass mixers (`flash_loop_adapter` and plain engine).
/// `lora_a_bf16` is [rank, n_in] BF16 row-major; `lora_b_bf16` is [n_out, rank] BF16 row-major.
/// `loop_lora_proj_a_bf16` computes `rank_scratch = x @ lora_a^T` and fuses the optional rank-axis epilogue:
///     if apply_silu: v = silu(v);
///     if row_flag:   v *= (1 - row_flag[m]) + row_flag[m] * row_flag_cd;
///     if rank_scale: v *= rank_scale[r]; else v *= scalar_scale;
/// When `M > 16` and `x_bf16_scratch` + `rank_bf16_out` are provided with `xmx_gemm_ok` shapes, prefill runs on the
/// device's matrix engines (`xmx_gemm`, BF16 -> FP32).  `loop_lora_proj_b_add_bf16` computes
///     y[m, j] += (sum_r v[m, r] * lora_b_bf16[j, r]) * (col_scale ? col_scale[j] : 1)
/// using `xmx_gemm(..., accumulate=true)` for prefill when `col_scale == nullptr`, or `delta_scratch` + vectorized
/// gated add when `col_scale != nullptr`.
void loop_lora_proj_a_bf16(const float* x, int64_t ldx, const uint16_t* lora_a_bf16, float* rank_scratch, int M,
                           int n_in, int rank, void* stream, uint16_t* x_bf16_scratch = nullptr,
                           bool apply_silu = false, const float* row_flag = nullptr, float row_flag_cd = 1.0f,
                           const float* rank_scale = nullptr, float scalar_scale = 1.0f,
                           uint16_t* rank_bf16_out = nullptr);
void loop_lora_proj_b_add_bf16(const float* rank_scratch, const uint16_t* lora_b_bf16, float* y, int64_t ldy, int M,
                               int n_out, int rank, void* stream, const float* col_scale = nullptr,
                               const uint16_t* rank_bf16 = nullptr, float* delta_scratch = nullptr);

/// Looped Qwen3.8-27B LoopCD-Hidden extrapolation in FP32 (`outlier_guarded_loopcd_hidden`):
///   h_cd = active ? m_prev + omega * (m_prev - m_ref) : m_prev
///   optionally RMS-matched back to `m_prev` with `eps`, masking outliers above `outlier_rms_thresh * rms(m_prev)`.
void loop_cd_hidden(float* m_prev, const float* m_ref, float omega, bool rms_match_enabled, float outlier_rms_thresh,
                    float eps, int M, int D, void* stream);

/// Separate GDN alpha/beta raw projections [M, HV] -> gate = softplus(alpha + dt) * ssm_a, beta = sigmoid(beta).
/// Used when GDN alpha/beta have LoRA deltas added before the elementwise nonlinearities.
void loop_gdn_ab_gates(const float* alpha_raw, const float* beta_raw, const float* dt, const float* ssm_a,
                       float* gate_out, float* beta_out, int M, int HV, void* stream);

/// Fused single-slot multi-token (`M >= 2`) post-QKV kernel: Q/R L2 clip + log-scale tau and K/V ShortConv4 +
/// K L2 clip + V RMSNorm + FP16 KV store in a single launch (zero intermediate K/V DRAM buffers).
void post_qkv_fused_multi(float* q_buf, const float* q_scale, float* r_buf, const float* r_scale, const float* k_raw,
                          const float* v_raw, const float* static_w_k, const float* static_w_v, const float* dyn_taps_k,
                          const float* dyn_taps_v, float* hist_k, float* hist_v, uint16_t* k_cache, uint16_t* v_cache,
                          const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head, int n_head_kv,
                          int head_dim, int d_rel, float qk_clip, float rel_clip, int log_scale_floor,
                          float log_scale_alpha, float eps, bool is_swa, int swa_win, int kv_stride, void* stream,
                          bool tile_kv = false);

/// Fused single-slot multi-token ShortConv4 + residual add or block boundary save (`M >= 2`).
void sconv4_res_or_block_multi(const float* x_in, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                               float* cur_buf, float* block_dst, int M, int D, bool is_block_boundary, void* stream);

/// Fused single-slot multi-token MoE pair reduction + ShortConv4 + residual add into `cur_buf` (`M >= 2`).
/// When `topk_idx != nullptr`, pairs with `topk_idx[m * top_k + k] < 0` (CED-deferred slots) are skipped.
void moe_reduce_sconv4_add_multi(const float* y_pairs, const float* static_w, float* hist_pool, const int32_t* slot_ids,
                                 float* cur_buf, int M, int D, int top_k, void* stream,
                                 const int32_t* topk_idx = nullptr);

/// Elementwise FP16 -> FP32 conversion for `n` values (e.g. post-norm gated GDN output before out_proj LoRA).
void loop_f16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream);

/// LLKV (`LLK1`) helpers: unweighted RMSNorm -> FP16 [M, D]; bias + SiLU -> FP16 [M, H];
/// fused residual K/V + bias + L2-clip(K) / RMSNorm(V) -> FP16 global KV cache; SWA KV slot copy;
/// 4-token block mean pool in FP16; and in-place row bias add.
void llkv_rms_norm_f16(const float* cur, uint16_t* out_f16, int M, int D, float eps, void* stream);
void llkv_bias_silu_f16(const float* in, const float* bias, uint16_t* out_f16, int M, int H, void* stream);
void llkv_residual_kv_clip_rms_store_f16(const uint16_t* src_k_cache, const uint16_t* src_v_cache, const float* dk,
                                         const float* bk, const float* dv, const float* bv, uint16_t* dst_k_cache,
                                         uint16_t* dst_v_cache, const int32_t* slot_ids, const int32_t* pos_buf, int M,
                                         int n_head_kv, int head_dim, float qk_clip, float eps, int kv_stride,
                                         void* stream);
void llkv_copy_swa_kv_f16(const uint16_t* src_k, const uint16_t* src_v, uint16_t* dst_k, uint16_t* dst_v,
                          const int32_t* slot_ids, const int32_t* pos_buf, int M, int kv_dim, int kv_stride,
                          void* stream);
void llkv_pool4_f16(const uint16_t* h_p_f16, uint16_t* h_mean_f16, int n_blocks, int H, void* stream);
void llkv_add_bias_inplace(float* y, const float* bias, int rows, int cols, void* stream);

}  // namespace strata::kernels
