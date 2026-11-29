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

/// B4a: RMS-normalize `cur_buf[M][D]` and `msg_buf[M][D]` independently and concatenate into `cat_out[M][2 * D]`.
void loop_ctrl_cat_rms(const float* cur_buf, const float* msg_buf, float* cat_out, int M, int D, float eps,
                       void* stream);

/// B4b: Apply rank-`rank` loop controller gates (`gate_buf[M][rank]`, `w_gain[D][rank]`, `w_forget[D][rank]`) to blend
/// `cur_buf` and `msg_buf` with tanh(clamp(., -15, 15)), then optionally RMSNorm with `norm_w[D]` and `eps`.
/// `out_buf` may alias `cur_buf`.  `rank` in [1, 256].
void loop_ctrl_apply_norm(const float* cur_buf, const float* msg_buf, const float* gate_buf, const float* w_gain,
                          const float* w_forget, const float* norm_w, float* out_buf, int M, int D, int rank, float eps,
                          bool do_norm, void* stream);

/// B6: 4-tap causal depthwise short convolution across `n_active_slots` slots, each with its ordered token indices
/// `(slot_tok_off, slot_tok_cnt, slot_tok_idx)`.  `static_w` is [C][4]; `dyn_taps` (optional, null when none) is
/// [M][n_dyn_heads][4] where channel `c` maps to head `c / head_dim`.  `hist_pool` is [n_slots][3][C].
/// When `ring_out != nullptr && ring_cap > 0`, slot 0's first `ring_cap` post-step histories are saved for O(1) rollback.
void shortconv4_multi(const float* x_in, const float* static_w, const float* dyn_taps, float* hist_pool,
                      const int32_t* active_slots, const int32_t* slot_tok_off, const int32_t* slot_tok_cnt,
                      const int32_t* slot_tok_idx, float* y_out, int n_active_slots, int C, int n_dyn_heads,
                      int head_dim, void* stream, float* ring_out = nullptr, int ring_cap = 0);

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
void router_sigmoid_bias_topk(const float* r_logits, const float* r_bias, int32_t* topk_idx, float* topk_w, int M,
                              int n_experts, int k_used, float route_scale, void* stream);

}  // namespace strata::kernels
