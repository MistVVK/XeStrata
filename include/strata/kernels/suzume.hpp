// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/suzume.hpp - SYCL kernels for Suzume-1Bv0's model-specific primitives:
//   1. Complex diagonal linear Reservoir recurrence (`s[t] = lam * s[t-1] + u[t]`, `feat = tanh(Re(s))`)
//   2. Gated residual addition (`h += out * sigmoid(gate)`)
//   3. Post-norm CausalSDAMemory (FP32 soft archive read, block mean-pool pending accumulation, delta/Algorithm-R write)
//   4. Sparse per-row TokenBinding logit scatter-add
//
// All dense linear projections, RMSNorm, NeoX RoPE, SwiGLU, KV append, FlashAttention (SWA), and sampling
// reuse XeStrata's shared compute stack.
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Runs the complex diagonal Reservoir recurrence on `T` rows of `R` channels (`R = banks * reservoir_dim`).
/// `u_raw` is `[T, R]` FP32 (output of `projection @ norm1(h)`), `input_scale`/`lam_real`/`lam_imag` are `[R]` FP32,
/// `s_re`/`s_im` are `[R]` FP32 recurrent states updated in place, and `feat_out` is `[T, R]` FP32 (`tanh(Re(s))`,
/// optionally BF16-rounded to match PyTorch's `.to(x.dtype)` before `out_proj`).
void suzume_reservoir_step(const float* u_raw, const float* input_scale, const float* lam_real, const float* lam_imag,
                           float* s_re, float* s_im, float* feat_out, int64_t T, int64_t R, bool bf16_round_feat,
                           void* stream = nullptr);

/// Residual gated add in place: `h[i] += o[i] * sigmoid(g[i])` for `i in [0, n)` (FP32).
/// Matches PyTorch `x + out_proj(feat) * gate_proj(h).sigmoid()`.
void suzume_gated_residual_add(float* h, const float* o, const float* g, int64_t n, void* stream = nullptr);

/// CausalSDAMemory read for a sub-block of `n` rows (`1 <= n <= block_size`):
/// - `q_raw`: `[n, key_dim]` FP32 (output of `memory.q(x)`)
/// - `gate_raw`: `[n]` FP32 (output of `memory.gate(x)`) + scalar `gate_bias`
/// - `fast`: `[key_dim, value_dim]` FP32
/// - `keys`: `[capacity, key_dim]` FP32, `values`: `[capacity, value_dim]` FP32 (only first `cap_used` valid)
/// - `scale`: `exp(clamp(log_scale, -1.38629436, 3.46573590))`
/// - `mixed_out`: `[n, value_dim]` FP32 (optionally BF16-rounded before `memory.out`)
void suzume_sda_read(const float* q_raw, const float* gate_raw, float gate_bias, const float* fast, const float* keys,
                     const float* values, int64_t cap_used, float scale, float* mixed_out, int64_t n, int64_t key_dim,
                     int64_t value_dim, bool bf16_round_out, void* stream = nullptr);

/// Accumulates `pending[d] += sum_{t=0..n-1} x[t, d]` (FP32) for `d in [0, D)`.
/// When `finalize` is true (`count + n == block_size`), writes `pooled_out[d] = bf16_round(pending[d] / block_size)`
/// and zeroes `pending[d]` in the same kernel launch.
void suzume_sda_pending_add(const float* x, float* pending, float* pooled_out, int64_t n, int64_t D, int64_t block_size,
                            bool finalize, void* stream = nullptr);

/// CausalSDAMemory write for one committed block:
/// - `k_raw`: `[key_dim]` FP32 (L2-normalized inside kernel), `v_raw`: `[value_dim]` FP32
/// - `fast`: `[key_dim, value_dim]` FP32 updated in place (`fast += beta * outer(k, v - k @ fast)`)
/// - `keys`: `[capacity, key_dim]`, `values`: `[capacity, value_dim]` updated at row `slot` when `0 <= slot < capacity`
void suzume_sda_write(const float* k_raw, const float* v_raw, float* fast, float* keys, float* values, int64_t slot,
                      int64_t capacity, float beta, int64_t key_dim, int64_t value_dim, void* stream = nullptr);

/// Adds `boost` to `logits[row * vocab + token_id]` on device (for TokenBinding).
/// For single-token decode (`T = 1`), launches a 1-item kernel directly without extra host-to-device staging.
void suzume_logit_add_one(float* logits, int64_t row, int64_t vocab, int32_t token_id, float delta,
                          void* stream = nullptr);

/// Batched TokenBinding logit scatter-add for `n_boosts` entries (`rows[i]`, `token_ids[i]`, `deltas[i]` in device memory).
void suzume_logit_add_batch(float* logits, int64_t vocab, const int32_t* rows, const int32_t* token_ids,
                            const float* deltas, int64_t n_boosts, void* stream = nullptr);

/// Converts `n` FP32 elements to BF16 (round-to-nearest-even) on device.
void suzume_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream = nullptr);

/// Gathers `T` token rows from a device BF16 embedding table `[vocab, D]` into FP32 `out [T, D]`.
void suzume_embed_bf16(const uint16_t* table, const int32_t* token_ids, float* out, int64_t T, int64_t D,
                       int64_t vocab, void* stream = nullptr);

}  // namespace strata::kernels
