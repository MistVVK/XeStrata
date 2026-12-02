// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/dspark_ops.hpp - shared parameterized device-side kernels for the DSpark Block-N recurrent
// Markov drafter (Stage 3d, U3): tap fusion, context K/V norm+RoPE store, block Q/K norm+RoPE, non-causal GQA over
// context + block keys, Markov joint assembly, recurrent state update, bias add, and 2-stage argmax.
// Every shape and constant is passed at run time; zero baked model dimensions.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Softmax-weighted fusion of `n_taps` (<= 8) tap tensors `taps[n_taps][tap_m_stride][D]` using `fuse_w[row][n_taps]`
/// followed by RMSNorm with `norm_w[D]` and `eps` -> `out[M][D]`.
void dspark_mix_taps(const float* taps, const float* fuse_w, const float* norm_w, float* out, int n_taps, int row,
                     int M, int tap_m_stride, int D, float eps, void* stream);

/// Per-head RMSNorm (`k_nw[head_dim]`, `eps`) + NeoX RoPE (`theta`) on K at `pos_buf[m]`, storing K and V as FP16 into
/// `[slot][pos][n_head_kv][head_dim]`.
void dspark_ctx_kv_store_f16(const float* k_in, const float* v_in, const float* k_nw, uint16_t* k_cache,
                             uint16_t* v_cache, const int32_t* slot_ids, const int32_t* pos_buf, int M, int n_head_kv,
                             int head_dim, int kv_stride, float theta, float eps, void* stream);

/// In-place per-head RMSNorm (`nw[head_dim]`, `eps`) + NeoX RoPE (`theta`) at position `anchor_pos + b` for
/// `x_buf[block_rows][n_head][head_dim]`.
void dspark_qk_norm_rope(float* x_buf, const float* nw, int block_rows, int n_head, int head_dim, int anchor_pos,
                         float theta, float eps, void* stream);

/// Non-causal GQA over `[ctx_k[slot, c0..anchor_pos-1], kd_buf[0..block_rows-1]]` (FP16 context + FP32 block) ->
/// `out_buf[block_rows][n_head][head_dim]`.  Supports `head_dim` in {64, 128, 256}.
void dspark_block_attn(const float* q_buf, const float* kd_buf, const float* vd_buf, const uint16_t* ctx_k,
                       const uint16_t* ctx_v, float* out_buf, int block_rows, int n_head, int n_head_kv, int head_dim,
                       int slot, int anchor_pos, bool is_swa, int swa_win, int kv_stride, void* stream);

/// Assemble Markov joint input `[state[rank], prev_emb[tok_chain[slot_i - 1], rank], cur_all[slot_i, D], ctx_vec[D]]`
/// into `joint_out[2 * rank + 2 * D]` on-device (zero host sync).  Exactly one of `prev_emb_f32` or `prev_emb_bf16`
/// must be non-null.
void dspark_markov_joint(const float* state_buf, const float* prev_emb_f32, const uint16_t* prev_emb_bf16,
                         const float* cur_all, const float* ctx_vec, const int32_t* tok_chain, float* joint_out,
                         int slot_i, int rank, int D, void* stream);

/// Recurrent Markov state update (`proj[3 * rank]`, `proj_b[3 * rank]`):
/// `gate = sigmoid(p0)`, `cand = tanh(clamp(p1, -15, 15))`, `state = cand + gate * (state - cand)`,
/// `latent = tanh(clamp(p2, -15, 15))`.
void dspark_markov_rnn_update(const float* proj, const float* proj_b, float* state_buf, float* latent_out, int rank,
                              void* stream);

/// In-place `x[i] += bias[i]` for `n` elements.
void dspark_add_bias(float* x, const float* bias, int64_t n, void* stream);

/// In-place `out[i] = a[i] + b[i]` for `n` elements.
void dspark_add(const float* a, const float* b, float* out, int64_t n, void* stream);

/// 2-stage deterministic tie-breaking argmax over `logits[V]` -> writes winning index into `*out_tok`.
/// `part_val` and `part_idx` must hold at least 256 elements on device.
void dspark_argmax_row(const float* logits, float* part_val, int32_t* part_idx, int32_t* out_tok, int V, void* stream);

/// 2-stage deterministic tie-breaking argmax + softcapped softmax top-1 probability over `logits[V]`.
/// Writes winning index into `*out_tok` and top-1 probability into `*out_prob` (after applying
/// `softcap * tanh(v / softcap)` when `softcap > 0`).
/// `part_val` must hold at least 512 floats and `part_idx` at least 256 int32s on device.
void dspark_argmax_prob_row(const float* logits, float* part_val, int32_t* part_idx, int32_t* out_tok, float* out_prob,
                            int V, float softcap, void* stream);

}  // namespace strata::kernels
