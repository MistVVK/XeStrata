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

#include <cstddef>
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
/// Contiguous prefill positions, indexer records, and completed compressor-block positions in one submission.
void ernie5_5_prompt_steps(int64_t pos0, int64_t rows, int window, int top_k, int ratio, int32_t* steps,
                            int32_t* pos, int32_t* block_pos, void* stream);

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

// ---- fast FP8, MXFP4, ring HCA, and FP8 DSA/indexer kernels

/// FP32 [n] -> BF16 [n] (round-to-nearest-even via bf16_bits.hpp).
void ernie5_5_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream);

/// Block-FP8 E4M3 [n_rows, k] starting at matrix row `row_off` (128x128 F32 scales, row stride `s_cols`) -> BF16
/// [n_rows, k] on the device (for tiled feeding into shared prefill::Gemm::bf16).
void ernie5_5_fp8_dequant_bf16(const uint8_t* w_fp8, const float* w_scale, uint16_t* out_bf16, int64_t row_off,
                               int64_t n_rows, int64_t k, int64_t s_cols, void* stream);

/// Direct block-FP8 E4M3 matrix-vector product (small-T decode/prefill): Y[t, r] = sum_c X[t, c] * e4m3(W[r, c]) *
/// S[r/128, c/128].  `t` <= 8 (loops in chunks of up to 8 for larger `t`).  When `add_vec` is non-null (for `t == 1`),
/// stores `sum + add_vec[r]` instead of `sum` (fusing residual/shared add).
void ernie5_5_fp8_gemv(const float* x, int64_t ldx, const uint8_t* w_fp8, const float* w_scale, float* y, int64_t ldy,
                       int64_t n, int64_t k, int64_t t, void* stream, bool accumulate = false,
                       const float* add_vec = nullptr);

/// Single-token fused block-FP8 E4M3 gate+up+SiTU-GLU GEMV: out[r] = situ(w1[r] . x, w3[r] . x, beta, linear_beta).
/// Reads `x` once for both matrices and skips the intermediate gate/up buffer (`k % 16 == 0`).
void ernie5_5_fp8_situ_gemv(const float* x, const uint8_t* w1_fp8, const float* w1_scale, const uint8_t* w3_fp8,
                            const float* w3_scale, float* out, int64_t n, int64_t k, float beta, float linear_beta,
                            void* stream);

/// Single-token fused block-FP8 E4M3 gate GEMV + sigmoid multiply: y_inout[r] *= sigmoid(w_fp8[r] . x) (`k % 16 == 0`).
void ernie5_5_fp8_gemv_sigmoid_mul(const float* x, const uint8_t* w_fp8, const float* w_scale, float* y_inout,
                                   int64_t n, int64_t k, void* stream);

/// Single-token fused mHC pre-mix + Sinkhorn + RMSNorm (`HC = 4`, `n_embd % 128 == 0`): computes `mixes = hc_fn . hs`,
/// 4-stream Sinkhorn (`iters` rounds, `eps_outside_sqrt`), `y = sum_s pre[s] * hs[s]`, and `x_out = rms_norm(y, norm_w)`
/// in two launches using `partials_buf` (at least `32 * 32` floats on the device).
void ernie5_5_hc_pre_rms_t1(const float* hs, const float* hc_fn, const float* scale, const float* base,
                            const float* norm_w, float rms_eps, float hc_eps, int iters, float* partials_buf,
                            float* y_out, float* x_out, float* post_out, float* comb_out, int64_t n_embd, void* stream);

/// Single-token fused 2-matrix block-FP8 E4M3 GEMV sharing input `x` (`k % 16 == 0`):
/// computes `y0 = w0 . x` [n0] and `y1 = w1 . x` [n1] in one launch.
void ernie5_5_fp8_pair_gemv_t1(const float* x, const uint8_t* w0_fp8, const float* w0_scale, float* y0, int64_t n0,
                               const uint8_t* w1_fp8, const float* w1_scale, float* y1, int64_t n1, int64_t k,
                               void* stream);

/// Single-token fused 2-matrix BF16 GEMV sharing input `x` (`k % 8 == 0`):
/// computes `y0 = w0 . x` [n0] and `y1 = w1 . x` [n1] in one launch.
void ernie5_5_bf16_pair_gemv_t1(const float* x, const uint16_t* w0, float* y0, int64_t n0, const uint16_t* w1,
                                float* y1, int64_t n1, int64_t k, void* stream);

/// Single-token vectorized F32 GEMV (`k % 16 == 0`, zero SLM/barriers): Y[r] = sum_c X[c] * W[r, c].
void ernie5_5_f32_gemv_t1(const float* x, const float* w, float* y, int64_t n, int64_t k, void* stream);

/// Single-token vectorized mHC post-mix (`HC = 4`, `n_embd % 4 == 0`): out[d, n] = f[n]*post[d] + sum_s res[s, n]*comb[s, d].
void ernie5_5_hc_post_t1(const float* f, const float* residual, const float* post, const float* comb, float* out,
                         int64_t n_embd, void* stream);

/// Gather `k` device expert pointers (`out_ptrs[i] = layer_ptrs[rid[i]]`) on the GPU for zero-host-sync MoE decode.
void ernie5_5_gather_exp_ptrs(const int32_t* rid, const uint64_t* layer_ptrs, unsigned long long* out_ptrs, int k,
                              void* stream);

/// Grouped direct block-FP8 E4M3 GEMV for `groups` slices in one launch (HCA wo_a: 8 groups x [1024, 4096]):
/// group g reads X[t, g * x_g_stride + c] and W[g * n_per_g + r, c], writes Y[t, g * y_g_stride + r].
/// `n_per_g` must be a multiple of 128 so each group's scale rows align to 128x128 FP8 scale blocks.
void ernie5_5_fp8_grouped_gemv(const float* x, int64_t ldx, int64_t x_g_stride, const uint8_t* w_fp8,
                               const float* w_scale, float* y, int64_t ldy, int64_t y_g_stride, int64_t groups,
                               int64_t n_per_g, int64_t k, int64_t t, void* stream);

/// Batched BF16 GEMV for `batches` independent heads in one launch (DSA absorbed uk_t and uv: 64 heads):
/// batch b reads X[t, b * x_b_stride + c] and W[b * n_per_b * k + r * k + c], writes Y[t, b * y_b_stride + r].
void ernie5_5_bf16_batched_gemv(const float* x, int64_t ldx, int64_t x_b_stride, const uint16_t* w_bf16, float* y,
                                int64_t ldy, int64_t y_b_stride, int64_t batches, int64_t n_per_b, int64_t k, int64_t t,
                                void* stream);

/// Dynamic per-token 128-wide FP8 E4M3 activation quantization with UE8M0 power-of-two scales (素Q):
/// scale = 2^ceil(log2(max(amax, 1e-4) / 448)).  Out is dequantized BF16 (exact for E4M3*UE8M0) or FP32.
void ernie5_5_fp8_act_quant_bf16(const float* x, uint16_t* out_bf16, int64_t rows, int64_t k, void* stream);
void ernie5_5_fp8_act_quant_f32(const float* x, float* out_f32, int64_t rows, int64_t k, void* stream);

/// Direct MXFP4 fused gate+up+SiTU GEMV for small `t` (no BF16 expansion).  w1/w3 [n, k] in even_low MXFP4.
void ernie5_5_mxfp4_situ_gemv(const float* x, int64_t ldx, const uint8_t* w1_c, const uint8_t* w1_s,
                              const uint8_t* w3_c, const uint8_t* w3_s, float* h_out, int64_t ldh, int64_t n, int64_t k,
                              int64_t t, float beta, float linear_beta, void* stream);

/// Direct MXFP4 down GEMV for small `t` (optional per-row routing `weights` and `accumulate`).
void ernie5_5_mxfp4_down_gemv(const float* h, int64_t ldh, const uint8_t* w2_c, const uint8_t* w2_s, float* y_out,
                              int64_t ldy, int64_t n, int64_t k, int64_t t, const float* weights, bool accumulate,
                              void* stream);

/// Grouped direct MXFP4 decode for 1 token across `n_exp` (<= 16) VRAM-resident experts in 2 launches (gate+up+SiTU,
/// then down+weighted sum into y_out).  `exp_ptrs` [n_exp] and `exp_weights` [n_exp] are HOST arrays copied into the
/// kernel arguments (pointers are device pointers to packed blobs: w1,w3,w2 codes [3*cb] then scales [3*sb]);
/// `h_buf` [n_exp * n_ff] is device scratch.
void ernie5_5_mxfp4_moe_decode(const float* x_lt, const uint64_t* exp_ptrs, const float* exp_weights, int n_exp,
                               int64_t n_ff, int64_t n_lt, size_t cb, size_t sb, float beta, float linear_beta,
                               float* h_buf, float* y_out, bool accum_y, void* stream, bool quant_h = false);

/// Scatter-add one expert's output rows into token outputs: out[tok_idx[r]] += weights[r] * exp_y[r] (tok_idx unique).
void ernie5_5_moe_scatter_add(const float* exp_y, const int32_t* tok_idx, const float* weights, int64_t n_rows,
                              int64_t width, float* out, void* stream);

/// Pack HCA [n_rows, 512] FP32 rows into 584-byte fp8_ds_mla rows (448 E4M3 + 64 BF16 + 7 UE8M0 + 1 pad).
void ernie5_5_hca_quant_584(const float* src, uint8_t* dst_584, int64_t n_rows, void* stream);

/// HCA compression over a compact tail [tail_len, dim] + current chunk [n_tokens, dim] into `comp_out` [n_blocks, dim]
/// where tail_len = pos0 % ratio and n_blocks = (tail_len + n_tokens) / ratio.
void ernie5_5_hca_compress_ring(const float* tail_kv, const float* tail_score, int tail_len, const float* chunk_kv,
                                const float* chunk_score, int64_t n_tokens, const float* ape, const float* norm_w,
                                float eps, int ratio, int64_t head_dim, float* comp_out, void* stream);

/// Update circular HCA window ring [window, row_bytes] with the last min(n_tokens, window) rows of chunk starting at
/// global position `pos0` (or device `d_pos[0]` for static-graph capture).
void ernie5_5_hca_ring_update_bytes(const void* chunk_rows, void* win_ring, int64_t pos0, int64_t n_tokens, int window,
                                    size_t row_bytes, void* stream);
void ernie5_5_hca_ring_update_bytes_pos(const void* chunk_rows, void* win_ring, const int32_t* d_pos, int64_t n_tokens,
                                        int window, size_t row_bytes, void* stream);

/// Single-token HCA tail store reading `slot = d_pos[0] % ratio`: copies `chunk_kv` [dim] and `chunk_score` [dim]
/// into `tail_kv[slot * dim]` and `tail_score[slot * dim]` in one kernel (static-graph-safe).
void ernie5_5_hca_tail_store_t1(const float* chunk_kv, const float* chunk_score, float* tail_kv, float* tail_score,
                                const int32_t* d_pos, int ratio, int64_t dim, void* stream);

/// HCA attention reading circular `win_ring` [window] for positions < pos0, `chunk_rows` [T] for >= pos0, and `comp`:
/// F32, BF16, and 584-byte fp8_ds_mla forms (plus device-pos overloads reading `pos0 = d_pos[0]` for static graphs).
void ernie5_5_hca_attn_ring_f32(const float* q, const float* win_ring, const float* chunk_rows, const float* comp,
                                const float* sink, int64_t pos0, int64_t n_tokens, int n_heads, int window, int ratio,
                                float scale, float* out, void* stream);
void ernie5_5_hca_attn_ring_bf16(const float* q, const uint16_t* win_ring, const uint16_t* chunk_rows,
                                 const uint16_t* comp, const float* sink, int64_t pos0, int64_t n_tokens, int n_heads,
                                 int window, int ratio, float scale, float* out, void* stream);
void ernie5_5_hca_attn_ring_fp8(const float* q, const uint8_t* win_ring_584, const uint8_t* chunk_rows_584,
                                const uint8_t* comp_584, const float* sink, int64_t pos0, int64_t n_tokens, int n_heads,
                                int window, int ratio, float scale, float* out, void* stream);
void ernie5_5_hca_attn_ring_f32_pos(const float* q, const float* win_ring, const float* chunk_rows, const float* comp,
                                    const float* sink, const int32_t* d_pos, int64_t n_tokens, int n_heads, int window,
                                    int ratio, float scale, float* out, void* stream);
void ernie5_5_hca_attn_ring_bf16_pos(const float* q, const uint16_t* win_ring, const uint16_t* chunk_rows,
                                     const uint16_t* comp, const float* sink, const int32_t* d_pos, int64_t n_tokens,
                                     int n_heads, int window, int ratio, float scale, float* out, void* stream);
void ernie5_5_hca_attn_ring_fp8_pos(const float* q, const uint8_t* win_ring_584, const uint8_t* chunk_rows_584,
                                    const uint8_t* comp_584, const float* sink, const int32_t* d_pos, int64_t n_tokens,
                                    int n_heads, int window, int ratio, float scale, float* out, void* stream);

/// Store DSA KV rows [n_tokens] at `pos0` (or device `d_pos[0]`) into F32/BF16 caches or 656-byte fp8_ds_mla cache.
void ernie5_5_dsa_kv_store_bf16(const float* latent, const float* k_pe, uint16_t* dst_latent, uint16_t* dst_kpe,
                                int64_t pos0, int64_t n_tokens, void* stream);
void ernie5_5_dsa_kv_store_fp8(const float* latent, const float* k_pe, uint8_t* dst_656, int64_t pos0, int64_t n_tokens,
                               void* stream);
void ernie5_5_dsa_kv_store_f32_pos(const float* latent, const float* k_pe, float* dst_latent, float* dst_kpe,
                                   const int32_t* d_pos, int64_t n_tokens, void* stream);
void ernie5_5_dsa_kv_store_bf16_pos(const float* latent, const float* k_pe, uint16_t* dst_latent, uint16_t* dst_kpe,
                                    const int32_t* d_pos, int64_t n_tokens, void* stream);
void ernie5_5_dsa_kv_store_fp8_pos(const float* latent, const float* k_pe, uint8_t* dst_656, const int32_t* d_pos,
                                   int64_t n_tokens, void* stream);

/// Sparse MLA attention reading BF16 or 656-byte fp8_ds_mla caches.
void ernie5_5_mla_attn_bf16(const float* q_lat, const float* q_pe, const uint16_t* latent, const uint16_t* k_pe,
                            const int32_t* ids, int64_t cap, const float* sink, int n_heads, float scale,
                            int64_t n_tokens, float* out, void* stream);
void ernie5_5_mla_attn_fp8(const float* q_lat, const float* q_pe, const uint8_t* kv_656, const int32_t* ids,
                           int64_t cap, const float* sink, int n_heads, float scale, int64_t n_tokens, float* out,
                           void* stream);

/// DSA indexer key transform into contiguous scratch [n_tokens, 128] (LayerNorm + neox RoPE on first 64 dims).
void ernie5_5_idx_keys_rows(const float* k_raw, const float* ln_w, const float* ln_b, float eps, const float* inv_freq,
                            int rope_dim, const int32_t* pos, int64_t n_tokens, float* keys_out, void* stream);

/// Store indexer keys [n_tokens, 128] at `pos[t]` as F32, BF16, or 132-byte FP8 (128 E4M3 + 4B F32 UE8M0 scale).
void ernie5_5_idx_keys_store_f32(const float* keys_f32, const int32_t* pos, int64_t n_tokens, float* dst_f32,
                                 void* stream);
void ernie5_5_idx_keys_store_bf16(const float* keys_f32, const int32_t* pos, int64_t n_tokens, uint16_t* dst_bf16,
                                  void* stream);
void ernie5_5_idx_keys_store_fp8(const float* keys_f32, const int32_t* pos, int64_t n_tokens, uint8_t* dst_132,
                                 void* stream);

/// Quantize post-Hadamard indexer Q [n_tokens, n_heads, 128] per-(t,h) to E4M3 UE8M0 and fold q_scale * norm_scale
/// into weights [n_tokens, n_heads].
void ernie5_5_idx_q_quant_fp8(const float* q_f32, const float* w_in, int n_heads, int64_t n_tokens, float norm_scale,
                              uint8_t* q_fp8, float* w_out, void* stream);

/// Fast SLM-cached indexer scoring over BF16 or 132-byte FP8 key caches.
void ernie5_5_idx_scores_bf16(const uint16_t* keys_bf16, const uint16_t* q_bf16, const float* w, int n_heads,
                              const int32_t* steps, int64_t n_tokens, int64_t max_blocks, float* scores, void* stream);
void ernie5_5_idx_scores_fp8(const uint8_t* keys_132, const uint8_t* q_fp8, const float* w_scaled, int n_heads,
                             const int32_t* steps, int64_t n_tokens, int64_t max_blocks, float* scores, void* stream);

/// Helpers for XMX/GEMM-accelerated exact indexer scoring via shared prefill::Gemm::bf16:
/// - `ernie5_5_e4m3_to_bf16`: bit-exact E4M3 [n] -> BF16 [n] (every finite E4M3 has <= 3 mantissa bits).
/// - `ernie5_5_idx_keys_dequant_fp8`: unpack `nk` 132B FP8 keys from `k0` into BF16 [nk, 128] and F32 scales [nk].
/// - `ernie5_5_idx_reduce_relu`: reduce GEMM dot products [ns, H, nk] with ReLU and per-(t,h) weights (and optional
///   key scales [nk]) into `scores[t, k0 + j]` for `k0 + j < n_bid`.
void ernie5_5_e4m3_to_bf16(const uint8_t* src, uint16_t* dst, int64_t n, void* stream);
void ernie5_5_idx_keys_dequant_fp8(const uint8_t* keys_132, int64_t k0, int64_t nk, uint16_t* out_bf16,
                                   float* out_scales, void* stream);
void ernie5_5_idx_reduce_relu(const float* dots, const float* w, const float* k_scales, const int32_t* steps,
                              int64_t ns, int n_heads, int64_t nk, int64_t k0, int64_t sc_stride, float* scores,
                              void* stream);

/// Batched transpose for multi-head absorbed projections: [A, B, C] -> [B, A, C] in FP32.
void ernie5_5_transpose_01(const float* src, float* dst, int64_t a, int64_t b, int64_t c, void* stream);

/// Helpers for XMX/GEMM-accelerated chunk-batched HCA attention via shared prefill::Gemm::f16:
/// - `ernie5_5_hca_unpack_kv_tile_{fp8,bf16}`: unpack logical KV rows `[j0, j0 + nk)` (window `[0, n_win)` +
///   compressed `[n_win, ...)`) into FP16 `k_f16 [pad_nk, 512]` and transposed `v_t_f16 [512, pad_nk]` (zero-padded).
/// - `ernie5_5_hca_tile_softmax`: apply causal window + compressed-block mask on `scores [M, pad_nk]`, update
///   online softmax `(m_buf, l_buf)` (folding `sink[h]` on `first_tile`), rescale `o_acc [M, 512]` when needed,
///   and emit unnormalized FP16 weights `p_f16 [M, pad_nk]` for `P * V` GEMM.
/// - `ernie5_5_hca_inv_scale_rows`: divide each row `r` of `o [rows, dim]` by `l_buf[r]`.
void ernie5_5_hca_unpack_kv_tile_fp8(const uint8_t* win_ring_584, const uint8_t* chunk_rows_584,
                                     const uint8_t* comp_584, int64_t pos0, int64_t win_base, int64_t n_win,
                                     int64_t j0, int64_t nk, int64_t pad_nk, int window, uint16_t* k_f16,
                                     uint16_t* v_t_f16, void* stream);
void ernie5_5_hca_unpack_kv_tile_bf16(const uint16_t* win_ring, const uint16_t* chunk_rows, const uint16_t* comp,
                                      int64_t pos0, int64_t win_base, int64_t n_win, int64_t j0, int64_t nk,
                                      int64_t pad_nk, int window, uint16_t* k_f16, uint16_t* v_t_f16, void* stream);
void ernie5_5_hca_tile_softmax(const float* scores, const float* sink, int64_t pos0, int64_t win_base, int64_t n_win,
                               int64_t j0, int64_t nk, int64_t pad_nk, int n_heads, int window, int ratio, float scale,
                               int64_t n_tokens, bool first_tile, float* m_buf, float* l_buf, float* o_acc,
                               uint16_t* p_f16, void* stream);
void ernie5_5_hca_inv_scale_rows(float* o, const float* l_buf, int64_t rows, int64_t dim, void* stream);

}  // namespace strata::kernels
