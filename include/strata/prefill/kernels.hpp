// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/prefill/kernels.hpp - plan v0.3 P5: the element-wise and stateful kernels of a prompt chunk.
//
// T tokens at a time, all row-major with the token as the slow index.  The arithmetic mirrors the per-token native
// kernels (the decode path), batched; where a step is a recurrence in time (the GDN conv and state, the PLE conv)
// the kernel walks the chunk's tokens in order inside one launch.
#pragma once

#include "strata/prefill/act_contract.hpp"

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/prefill/act_contract.hpp"

#include <cstdint>

namespace strata::prefill {

// ---- hyper-connection (n_embd 2560, hc 4, hc_lr 320)
/// rs[t*4 + c] = rsqrt(mean_d R[t,c,:]^2 + eps) and xn16[t, c*2560 + d] = bf16(R[t,c,d] * rs * w_norm[c*2560 + d]); the
/// FP32 normalized rows are not written, gr_mix_r recomputes them (F-1, upstream 882bb6d).
/// `xn16_lo` (null: none) takes bf16(x - xn16): W.xn16 + W.xn16_lo is the product with ~16 mantissa bits of x
/// (STRATA_PREFILL_BF16X2); the other `*_lo` arguments below the same for their BF16 images.
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo = nullptr, int n_embd = 2560);
/// mixed[t, d] = mean_c xn[t,c,d] * sigmoid(gated[t,c,d]), xn = R * rs * w_norm as gr_norm_rs computes it (the same
/// bits); FP32, BF16 and FP16 (either image may be null).
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr, int n_embd = 2560);
/// F-2 (upstream b046845): gr_write, then gr_norm_rs of the next half (its norm weights) over the rows just written -
/// the same bits as the two calls, without reading R back.
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr,
                      int n_embd = 2560, bool bo_bf16 = false);
/// E4: vectorized gr_norm_rs fused with hc_inject projection (w_inj [HC, D] BF16 -> inj_out [T, HC] FP32) in one
/// pass per token, eliminating the separate hc_inject GEMM and its global re-read of xn16.
void gr_norm_rs_inj(const float* R, const float* w_norm, const uint16_t* w_inj, float eps, float* rs, uint16_t* xn16,
                    float* inj_out, int64_t T, void* stream, int n_embd = 2560);
/// E4: vectorized gr_write (reading bo once per token across all HC streams) fused with next-half gr_norm_rs and
/// next-half hc_inject projection (safe when inj_next == inj_prev because inj_prev is loaded before the first barrier).
void gr_write_norm_rs_inj(float* R, const float* bo, const float* inj_prev, int64_t inj_ld, const float* w_norm_next,
                          const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next, int64_t T,
                          void* stream, int n_embd = 2560, bool bo_bf16 = false, bool r_f16 = false);
/// E4 fallback mix: vectorized stream mix reading BF16 xn16 (half the bandwidth of FP32 R) with FP32 accumulation.
void gr_mix_xn16(const uint16_t* xn16, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
                 uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr, int n_embd = 2560);
/// Vectorized stream mix reading BF16 xn16 and pre-sigmoided BF16 gate weights (halves gated bandwidth and drops exp).
void gr_mix_xn16_sig_bf16(const uint16_t* xn16, const uint16_t* sig_g16, float* mixed, uint16_t* mixed16, int64_t T,
                          void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr, int n_embd = 2560);
/// lo16[t, k] = bf16(silu(lo[t, k] / hc))
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo = nullptr, int hc_lr = 320);
/// R[t, c, d] += bo[t, d] * 2 sigmoid(inj[t, c] / hc)   (inj has row stride inj_ld)
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream, int n_embd = 2560,
              bool bo_bf16 = false);
/// gr_write, cvec_apply(R, layer, ...) of the loaded control vector and gr_norm_rs of the next half in one pass over R
/// (upstream 6448f0f7): gr_write's expression, cvec_apply's dot order and two-level sum, gr_norm_rs's sum order and
/// block_sum - the same bits as the three launches.
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t layer,
                           const float* w_norm_next, float eps, float* rs_out, uint16_t* xn16, int64_t T, void* stream,
                           uint16_t* xn16_lo = nullptr, int n_embd = 2560);
/// R[t, c, :] = e[t, :] for all four streams (the embedding broadcast).
void gr_broadcast(const float* e, float* R, int64_t T, void* stream, int n_embd = 2560);

// ---- GDN (state 128, 4 taps; h_k key heads and h_v value heads, C = 2 h_k 128 + h_v 128 conv channels: Qwen3.8's
// 16 and 48, the defaults, and qwen35moe's 16 and 32 - any other shape throws)
/// gate[t,h] = softplus(ab[t,h] + dt[h]) * ssm_a[h];  beta[t,h] = sigmoid(ab[t, h_v + h])  (ab: [T, 2 h_v])
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream,
               int64_t h_k = 16, int64_t h_v = 48);
/// The 4-tap causal conv + SiLU over the chunk (history [C][3] in, updated to the chunk's last three inputs), then
/// the L2 norm of the q and k heads of every token.  h: [T, C].
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream,
              int64_t h_k = 16, int64_t h_v = 48);
/// Narrow normalized activations and the two GDN weight slabs in one launch for the FP32-accumulating GEMM.
void gdn_pack_ab(ActView x, const float* alpha, const float* beta, ActView x16, ActView w16, void* stream);
/// Read QKV directly from a view of the projection; compute its conv, L2 norm and alpha/beta gates together.
void gdn_prepare(float* history, ActView qkv, const float* conv_w, float* h, ActView ab, const float* dt,
                 const float* ssm_a, float* gate, float* beta, float eps, void* stream, int64_t h_k, int64_t h_v);
/// The recurrence over the chunk, state in registers; y16[t] = rmsnorm(o) * gamma * sigmoid(z) in FP16 (what the
/// out projection reads; `silu`: * silu(z), qwen35moe's gate); y is FP32 scratch.
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t h_k = 16,
                    int64_t h_v = 48, bool silu = false, int64_t z_ld_elems = 0, const uint16_t* z_bf16 = nullptr);
/// KVA (kva.hpp): the same recurrence kernels as gdn_recurrence, the same state bits, without the output
/// normalization: state, h, gate, beta and the scratch `y` only.  A state-only late layer has no reader for the output
/// projection or the gated residual write, nor for their input (z, the gate projection).
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                               void* stream, int64_t h_k = 16, int64_t h_v = 48);
// ---- MoE
/// softmax over n_expert, top-k (ties to the lower id), weights renormalised over the k (the native router).
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, int k = 10);
/// Device-side CSR dispatch lists for top-K routed MoE (`kernels::moe_route_lists`): groups `T * K` assignments into
/// per-expert spans `[bounds[e], bounds[e + 1])` with token indices `rows`, optional weights `w`, and optional inverse
/// map `slot`.
void moe_route_lists(const int32_t* idx, const float* wt, int64_t T, int64_t K, int64_t E, int32_t* bounds,
                     int32_t* rows, float* w, int32_t* cursor, void* stream, int32_t* slot = nullptr);
/// Gate scores -> top-K routing (softmax or sigmoid with optional bias/norm/scale) + per-expert CSR dispatch lists.
void moe_route_dispatch_lists(const float* logits, const float* bias, bool sigmoid, bool norm, float scale, int64_t T,
                              int64_t E, int64_t K, int32_t* idx, float* wt, int32_t* bounds, int32_t* rows, float* w,
                              int32_t* cursor, void* stream, int32_t* slot = nullptr);
/// Expert blob (Strata pack layout, Q2_0) -> BF16 matrices: gate/up interleaved [1280, 2560], down [2560, 640].
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream,
                  int n_embd = 2560, int n_ff = 640);
/// h16[n, r] = fp16(silu(gu[n, 2r]) * gu[n, 2r + 1])   (the interleaved expert gate/up)
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream, int64_t width = 640);
/// Device-bounded swiglu_interleaved over rows [bounds[0], bounds[G]) (zero host sync, bit-exact with swiglu_interleaved).
void swiglu_interleaved_range(const float* gu, uint16_t* h16, const int32_t* bounds, int G, void* stream,
                              int64_t width = 640);
/// h16[n, r] = fp16(silu(g[n, r]) * u[n, r])   (the shared expert, gate and up separate, n rows of `width`: Qwen3.8's
/// 640, qwen35moe's 512; the image engine's blocks), FP16's range saturated; g's and u's rows `ld` apart (0: width),
/// h16's width apart
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t width = 640,
                 int64_t ld = 0);
/// swiglu_pair from FP16 g and u (Gemm::native_half's sums), n rows of `width` each, h16's too.
void swiglu_pair_h(const uint16_t* g16, const uint16_t* u16, uint16_t* h16, int64_t n, void* stream, int64_t width);
/// swiglu_pair from BF16 g and u -> FP16 (hf_sat) or BF16 (out_bf16=true), n rows of `width` each.
void swiglu_pair_f16(const uint16_t* g_bf16, const uint16_t* u_bf16, uint16_t* h16, bool out_bf16, int64_t n,
                      void* stream, int64_t width);
/// Typed W0-2 SwiGLU dispatch over ActView (FP32 / FP16 / BF16 inputs -> FP16 hf_sat or BF16 output).
/// When `u.data == nullptr`, `g` holds packed `[rows, 2 * out.cols]` (`[gate, up]`).
void swiglu_pair_16(const ActView& g, const ActView& u, const ActView& out, void* stream);
/// x[i] += y16[i] for n values, y16 FP16 sums (Gemm::native_half's): the residual's add without widening them first.
void add_h(float* x, const uint16_t* y16, int64_t n, void* stream);
/// x[i] += f32(y_bf16[i]) for n values, BF16 sums into FP32 residual stream.
void add_bf16(float* x, const uint16_t* y_bf16, int64_t n, void* stream);
/// Typed W0-2 residual add: FP32 residual += delta (FP32 / FP16 / BF16), dispatched from `delta.dtype`.
void add_16(const ActView& residual_f32, const ActView& delta, void* stream);
/// Gather rows: dst16[i, :] = x16[src[i], :] (n rows of `width` 16-bit elements: FP16 or BF16).
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream);
/// Gather rows: dst[i, :] = x[src[i], :] (n rows of `width` floats).
void gather_rows(const float* x, const int32_t* src, float* dst, int64_t n, int64_t width, void* stream);
/// Scatter rows: dst[dst_row[i], :] = src[i, :] (n rows of `width` floats).
void scatter_rows(const float* src, const int32_t* dst_row, float* dst, int64_t n, int64_t width, void* stream);
/// bo[t, :] = shared[t, :] * sigmoid(sg[t]) + sum_k w[t, k] * D[slot[t, k], :]
void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, int k = 10, int n_embd = 2560);
/// E5 epilogue fusion: fuses moe_combine directly into gr_write + next-half gr_norm_rs + next-half hc_inject in one
/// pass per token, keeping bo in registers without writing/re-reading T x N FP32 bo to global memory.
void moe_combine_gr_write_norm_rs_inj(const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                      const float* sg, int k, float* R, const float* inj_prev, int64_t inj_ld,
                                      const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out,
                                      uint16_t* xn16, float* inj_next, int64_t T, void* stream, int n_embd = 2560,
                                      bool r_f16 = false);
/// BF16-Dm variant of `moe_combine_gr_write_norm_rs_inj` for paths whose down-projection output is BF16 (e.g. IQR/MIX1).
void moe_combine_bf16_gr_write_norm_rs_inj(const uint16_t* Dm, const int32_t* slot, const float* w,
                                           const float* shared, const float* sg, int k, float* R,
                                           const float* inj_prev, int64_t inj_ld, const float* w_norm_next,
                                           const uint16_t* w_inj_next, float eps, float* rs_out, uint16_t* xn16,
                                           float* inj_next, int64_t T, void* stream, int n_embd = 2560,
                                           bool shared_bf16 = false, bool r_f16 = false);
/// Layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): acc[t, :] = shared[t, :] * sigmoid(sg[t]) - the shared expert's
/// part of moe_combine, written before the routed experts are known.
/// Layer-major prefill: initialize the super-chunk's MoE output accumulator with the gated shared expert,
/// `acc[t, d] = shared[t, d] * sigmoid(sg[t])`.  Rows of `width` (0: Qwen3.8-Flash-Next's 2560).
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream, int64_t width = 0);
/// Layer-major prefill: one expert group's rows added into the super-chunk's accumulator, per token in a fixed order
/// (deterministic, no atomics): for each u < n_u, acc[u_tok[u], :] += sum_{j in [u_off[u], u_off[u+1])} u_w[j] *
/// Dm[u_rows[j], :].  The sum runs in the group's row order, not moe_combine's k order (FP32 rounding only).  Rows of
/// `width` (0: Qwen3.8-Flash-Next's 2560); u_off and u_rows null: token u's one row is row u (an expert's own rows,
/// one a token: HunyuanImage 3.0's experts one after another).
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream, int64_t width = 0);

// ---- QSA helpers
/// NEOX rotary on the first 64 dims of each head: x [T, heads, dim] at positions pos0 + t.  The rope
/// scaling (rope_scaling.hpp) rides in as the process config - none is today's arithmetic exactly.
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream);
/// q_full [T, n_head, 512] (q | gate per head) -> q [T, n_head, 256]
void split_q(const float* q_full, float* q, int64_t T, void* stream, int64_t n_head = 24);

/// K and V of T consecutive cells (positions pos0..pos0+T-1; K normed and rotated) into the paged pools: FP16
/// (`k_pool`/`v_pool`) or INT8 codes + FP16 scale per 64 (`k_q`...), the decode append's arithmetic.
/// K, V: [T, 2, 256].
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host = nullptr,
               const strata::kernels::KvHostPools* stage = nullptr);

/// fp32 -> bf16, n elements (the prompt GEMMs' BF16 activations; their FP16 ones: kernels::f32_to_f16_bulk).
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo = nullptr);
void from_f16(const uint16_t* x, float* y, int64_t n, void* stream);
/// bf16 -> fp16 bits, n elements, finite values past FP16's range saturated at +-65504 (Inf and NaN stay): exact for
/// every value in FP16's normal range (Gemm::bf16 through FP16)
void bf16_to_f16(const uint16_t* x, uint16_t* y, int64_t n, void* stream);
/// y = fp32(fp16(x)): what an FP16 store of x would read back (the FP16 indexer-key experiment)
void round_f16(const float* x, float* y, int64_t n, void* stream);
/// Expert blob -> FP16 (Q2_0 values are exact in FP16).
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream,
                      int n_embd = 2560, int n_ff = 640);

}  // namespace strata::prefill
