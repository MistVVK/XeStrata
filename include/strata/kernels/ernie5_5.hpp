// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/ernie5_5.hpp - ERNIE 5.5 Flash Preview's own pieces for its floating-point base path (all
// FP32): the HCA layers' compressor and attention, the head mixing (VHA), the RoPE forms, the DSA layers' sparse MLA
// and indexer keys, the split-feature router, SiTU, the learned stream contraction and multimax.  What the model shares
// with GLM-5.3-Flash it takes from glm5.hpp: the mHC read (glm5_hc_pre with HcRms::eps_outside_sqrt), the mHC write
// (glm5_hc_post) and the indexer's scores (glm5_idx_scores over ernie5_5_idx_steps); the head norms and rotations go
// through the shared qk_norm_rope.hpp.
//
// The arithmetic is read from vLLM 0.32.0 (vllm/models/deepseek_v4/ and its CPU port's torch references in
// tests/kernels/test_deepseek_v4_cpu_kernels.py; fused_moe; activation.py) and vLLM-ERNIE
// (models/ernie5_5/nvidia/), as the data folder's ERNIE-IMPL2 notes (ARITH-2.md) record line by line.
//
// Every buffer is a device pointer; `stream` null runs synchronously.  T is the number of tokens.  `pos` [T] are the
// tokens' sequence positions from 0; a cache row is a position's (`kv` [cells][D] row p is position p's).
#pragma once

#include <cstdint>

namespace strata::kernels {

// ---- RoPE

/// The inverse frequencies of a rotation of `rope_dim` columns (rope_dim / 2 of them, written to the HOST array
/// `inv_freq`): theta^(-2 i / rope_dim), or with factor > 1 DeepSeek's YaRN blend of those and their 1 / factor
/// (vLLM's DeepseekScalingRotaryEmbedding._compute_inv_freq: the ramp between the correction dims of beta_fast and
/// beta_slow rotations over `orig_max` positions).  ERNIE's HCA layers: theta 160000 (compress_rope_theta), factor 16,
/// orig_max 65536, beta 32 and 1, no magnitude scale (mscale 0); DSA and indexer: theta 8e6, factor 1.
void ernie5_5_rope_freqs(double theta, int rope_dim, double factor, double orig_max, double beta_fast,
                         double beta_slow, float* inv_freq);

/// Where a head's rotated columns are and how they pair.
enum class Ernie5_5Rope : uint8_t {
    gptj_tail,   ///< the LAST rope_dim columns, pairs (2i, 2i + 1) (HCA's q, kv and output; DSA's q_pe and k_pe)
    neox_head,   ///< the FIRST rope_dim columns, pairs (i, i + rope_dim / 2) (the indexer's q and k)
};

/// In place on x [T][n_heads][head_dim], through qk_norm_rope.hpp: with `norm_w` (DEVICE [head_dim]) each head first
/// RMS-normed (x / sqrt(mean(x^2) + norm_eps) norm_w; HCA's per-head q norm has no weight: pass ones), then the
/// rotated columns turned by pos[t] inv_freq[i] (`inverse`: turned back, the HCA output's de-rotation).  The other
/// columns stay (normed where there is a norm).  inv_freq: DEVICE [rope_dim / 2].  rope_dim even, at most head_dim.
void ernie5_5_rope(float* x, const int32_t* pos, const float* inv_freq, int64_t n_tokens, int n_heads, int head_dim,
                   int rope_dim, Ernie5_5Rope form, bool inverse, const float* norm_w, float norm_eps, void* stream);

// ---- the HCA layers (compressed attention, ratio 128, no overlap)

/// The compressor: for each token t whose position p completes a block ((p + 1) % ratio == 0), block c = p / ratio,
///   C[d] = sum_j softmax_j(score[c ratio + j][d] + ape[j][d]) kv[c ratio + j][d],  out[c] = RMSNorm(C) norm_w (eps).
/// kv, score [cells][dim] by position (x W_wkv and x W_wgate); ape [ratio][dim]; out [blocks][dim] row c.  The
/// rotation of out (gptj_tail at position c ratio) is the caller's.  Tokens completing no block write nothing.
void ernie5_5_compress(const float* kv, const float* score, const float* ape, const float* norm_w, float eps,
                       int ratio, const int32_t* pos, int64_t n_tokens, int64_t dim, float* out, void* stream);

/// HCA's attention, one key-and-value row a cell (MQA, K = V): the token at p sees the window's cells
/// max(0, p - window + 1) .. p of `kv` and the blocks 0 .. (p + 1) / ratio - 1 of `comp`, all in one softmax with a
/// sink: s_j = q[t][h] . row_j scale, P = softmax(s_0 .. s_n, sink[h]), out[t][h] = sum_j P_j row_j (the sink adds to
/// the denominator only).  q, out [T][n_heads][D]; kv [cells][D]; comp [blocks][D]; sink [n_heads].  D = 512.
void ernie5_5_hca_attn(const float* q, const float* kv, const float* comp, const float* sink, const int32_t* pos,
                       int64_t n_tokens, int n_heads, int window, int ratio, float scale, float* out, void* stream);

/// VHA's head mixing: out[t][h] = sum_g m[h][g] o[t][g], m [H][H] (I + V U^T, `ernie5_5_vha_matrix`).
/// o, out [T][H][dim] (not the same buffer).
void ernie5_5_vha(const float* m, const float* o, float* out, int64_t n_tokens, int n_heads, int64_t dim,
                  void* stream);
/// m = I + V U^T from vha_postmix_U and _V [H][rank] (HOST arrays in and out).
void ernie5_5_vha_matrix(const float* u, const float* v, int n_heads, int rank, float* m);

// ---- the DSA layers (MLA with a token-level indexer)

/// The indexer's key of each token into its cell's row: key = LayerNorm(k_raw) w + b (eps), then its first rope_dim
/// columns rotated neox_head at pos[t].  k_raw [T][D]; keys [cells][D].  D = 128.  inv_freq: DEVICE [rope_dim / 2].
void ernie5_5_idx_keys(const float* k_raw, const float* ln_w, const float* ln_b, float eps, const float* inv_freq,
                       int rope_dim, const int32_t* pos, int64_t n_tokens, float* keys, void* stream);

/// The step records glm5_idx_scores reads, for keys of one cell each (no pools) with the newest `window` cells left
/// out: kStepNBid = kStepNKv = max(pos + 1 - window, 0) candidates, kStepWidth = min(that, top_k).
/// steps_in, steps_out [T][kStepCount] (qsa.hpp; only kStepPos read).
void ernie5_5_idx_steps(const int32_t* steps_in, int64_t n_tokens, int window, int top_k, int32_t* steps_out,
                        void* stream);

/// The cells each token's sparse MLA reads (vLLM-ERNIE's merge_swa_topk): row t = the first n = min(max(p + 1 -
/// window, 0), top_k) of its indexer picks `topk` [T][topk_stride], then the window's cells p + 1 - w .. p
/// (w = min(p + 1, window)), then -1 up to `cap` (>= top_k + window).  ids [T][cap].
void ernie5_5_dsa_ids(const int32_t* topk, int64_t topk_stride, const int32_t* pos, int top_k, int window,
                      int64_t n_tokens, int64_t cap, int32_t* ids, void* stream);

/// The absorbed sparse MLA with a rotated part and a sink: for head h, s_j = (q_lat[t][h] . latent[c_j] + q_pe[t][h]
/// . k_pe[c_j]) scale over the cells c_j of ids[t] (to the first -1), P = softmax(s, sink[h]), out[t][h] = sum_j P_j
/// latent[c_j].  q_lat, out [T][H][L]; q_pe [T][H][R]; latent [cells][L]; k_pe [cells][R].  L = 512, R = 64.  The
/// up-projections (W_UK^T q_nope before, W_UV after) are the caller's products.
void ernie5_5_mla_attn(const float* q_lat, const float* q_pe, const float* latent, const float* k_pe,
                       const int32_t* ids, int64_t cap, const float* sink, int n_heads, float scale, int64_t n_tokens,
                       float* out, void* stream);

// ---- FFN and output

/// The split-feature router: score[e] = sigmoid(logits[e]) + sigmoid(logits[E + e]); the k experts with the largest
/// score + bias (ties to the lower index); weights = their scores / max(sum, 1e-20), times expert_scale[id].
/// logits [T][2E] (gate.weight then gate.weight_1); bias, expert_scale [E]; ids, weights [T][k].  k <= 32.
void ernie5_5_router(const float* logits, const float* bias, const float* expert_scale, int n_tokens, int n_expert,
                     int k, int32_t* ids, float* weights, void* stream);

/// SiTU-GLU: out[t][i] = beta tanh(g / beta) sigmoid(g) * linear_beta tanh(u / linear_beta), g = gate_up[t][i],
/// u = gate_up[t][width + i].  gate_up [T][2 width] (the gate rows, then the up rows); out [T][width].
void ernie5_5_situ_glu(const float* gate_up, float* out, int64_t width, int64_t n_tokens, float beta,
                       float linear_beta, void* stream);

/// The learned contraction of the 4 mHC streams before the output norm: y[t] = sum_s pre_s x[t][s], pre_s =
/// sigmoid(mixes[t][s] rsqrt(mean(x[t]^2) + rms_eps) scale + base[s]) + hc_eps, the mean over the token's 4N values
/// (eps inside the root, unlike the mHC read).  x [T][4][N]; mixes [T][4] = hc_head_fn x[t] as it is; base [4]
/// (device); y [T][N].
void ernie5_5_hc_head(const float* x, const float* mixes, float scale, const float* base, float rms_eps, float hc_eps,
                      float* y, int64_t n_embd, int64_t n_tokens, void* stream);

/// multimax in place: y = x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2 + t3 relu(x - r3)^2, summed in
/// that order.  ranges, ts: DEVICE [4] (FP32; the file's BF16 widened).
void ernie5_5_multimax(float* logits, int64_t n, const float* ranges, const float* ts, void* stream);

// ---- the engine's glue (src/ernie5_5/)

/// The indexer's token-level top-k: row t takes the k = min(n, top_k) cells of the largest scores[t][0 .. n), n =
/// steps[t][kStepNBid] (ernie5_5_idx_steps' candidates), ties to the lower cell, written to ids[t] in ascending cell
/// order and -1 after them.  scores [T][stride]; ids [T][top_k].
void ernie5_5_topk(const float* scores, const int32_t* steps, int64_t n_tokens, int64_t stride, int top_k,
                   int32_t* ids, void* stream);

/// dst[i] = src[rows[i]] for n rows of `width` floats (the routed experts' rows, grouped by expert).
void ernie5_5_gather_rows(const float* src, const int32_t* rows, int64_t n, int64_t width, float* dst,
                          void* stream);

/// The routed experts' sum: out[t] = sum_j w[t][j] y[slot[t][j]] over j = 0 .. k-1 in order.  y [rows][width];
/// slot, w [T][k]; out [T][width].
void ernie5_5_moe_combine(const float* y, const int32_t* slot, const float* w, int64_t n_tokens, int k,
                          int64_t width, float* out, void* stream);

/// x[i] *= sigmoid(gate[i]) (the attentions' output gate).
void ernie5_5_sigmoid_mul(float* x, const float* gate, int64_t n, void* stream);

/// An MXFP4 matrix [rows][k] (codes [rows][k / 2] in the checkpoint's even_low order, E8M0 scales [rows][k / 32]) to
/// BF16 [rows][k] on the device, exact (mxfp4.hpp's dequant_bf16).
void ernie5_5_mxfp4_bf16(const uint8_t* codes, const uint8_t* scales, int64_t rows, int64_t k, uint16_t* out,
                         void* stream);

}  // namespace strata::kernels
