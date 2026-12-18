// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/draft_head.hpp - a draft head's coarse pass: the vocabulary's rows at 2 bits, the few best
// of their products chosen, and those rows taken again from the head itself (the idea of vllm-radiance's int2 draft
// head with an exact rerank, written anew).  A draft only proposes; the verify window decides with the model's own
// head, so a draft head may be approximate: what it costs is acceptance.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// The int2 form's group: 128 values with their minimum and their step in FP16.
constexpr int kInt2Group = 128;

/// The bytes of one row of `n_in` values (a positive multiple of kInt2Group): the codes, 4 a byte, then each group's
/// minimum and step.
std::size_t int2_row_bytes(int n_in);

/// Host: `n_rows` rows of `n_in` floats to the int2 form, each group's minimum and step from its least and largest
/// value (rounded to the nearest of the four levels).
void int2_pack_rows(const float* rows, int64_t n_rows, int n_in, uint8_t* out);

/// y[r] = the int2 row r of `w` . x for the `n_out` rows (`x`: `n_in` floats).  Device pointers.
void int2_gemv(const uint8_t* w, const float* x, float* y, int n_in, int64_t n_out, void* stream);

/// The largest topk_max values a call can choose.
constexpr int kTopKMax = 64;             ///< the int2 draft head's configured candidate limit
constexpr int kTopKSelectionMax = 512;   ///< the shared selector's limit (SHEAD)

/// The scratch topk needs for `n` values.
std::size_t topk_scratch_bytes(int64_t n, int k);

/// The indices of the `k` (1..kTopKSelectionMax) largest of the `n` values in `v`, in no order, into `ids`.  Device
/// pointers; `scratch` holds topk_scratch_bytes(n, k).
void topk(const float* v, int64_t n, int k, int32_t* ids, void* scratch, void* stream);
/// The same selection with an optional input ID map and optional output values.  IDs must be distinct and nonnegative;
/// ties go to the lower mapped ID.
void topk_mapped(const float* v, const int32_t* id_map, int64_t n, int k, int32_t* ids, float* values,
                 void* scratch, void* stream);

/// y[0..n) = -1.7e38 (a probability of 0) when the device value *pos is `from` or more, else nothing: a decision the
/// device makes, so a captured graph takes it at every replay.
void int2_pad_from(const int32_t* pos, int32_t from, float* y, int64_t n, void* stream);

/// y[ids[j]] = vals[j] for the `k` values (the chosen rows' products written back over their coarse ones).
void scatter_values(const float* vals, const int32_t* ids, int k, float* y, void* stream);

// ---- 2-stage exact sketch lm_head (id mod 64 stratified shortlist + exact real lm_head block verification)

/// Number of vocabulary strata (id mod 64) for conflict-free parallel candidate selection.
constexpr int kSketchStrata = 64;
/// Group size for full-dimension 1-bit sign+scale stratified sketch (128 weights -> 16B bits + 4B FP16 mean/scale).
constexpr int kSketchI1Group = 128;
/// Default low-rank orthonormal sketch dimension (fallback when n_in is not a multiple of kSketchI1Group).
constexpr int kSketchRank = 64;
/// Default candidates selected per stratum (64 * 40 = 2,560 candidates).
constexpr int kSketchPerStratumDefault = 40;
/// Maximum candidates selected per stratum (64 * 64 = 4,096 candidates).
constexpr int kSketchPerStratumMax = 64;

/// Stage 1a (full-dim 1-bit): computes norms[0] = 0.0f and norms[1] = ||x||_2 for Cauchy-Schwarz exactness bounds.
void sketch_input_norm(const float* x, float* norms, int n_in, void* stream);

/// Stage 1b (full-dim 1-bit): asymmetric 1-bit sign+scale GEMV in stratum-major layout [kSketchStrata][stride].
/// Each row stores `n_in / 16` uint16_t bit words (read as coalesced uint32_t) and `(n_in / 128) * 2` FP16 (mean, scale)
/// pairs. Uses a bank-conflict-free 16-entry FP16 quartet LUT in SLM when local memory fits, with a portable fallback.
void sketch_gemv_i1(const uint16_t* codes, const uint16_t* scales_f16, const float* x, float* stratum_scores, int n_in,
                    int64_t n_out, int64_t stride, void* stream);

/// Stage 1a (low-rank fallback): project x[0..n_in) onto orthonormal basis[rank][n_in] -> q[0..rank).
/// When `norms` is non-null (2 floats), writes norms[0] = ||q||_2 and norms[1] = ||x - B^T q||_2.
void sketch_project(const float* basis, const float* x, float* q, float* norms, int rank, int n_in, void* stream);

/// Stage 1b (low-rank fallback): int8 sketch GEMV in stratum-major layout [kSketchStrata][stride][rank].
/// Slot (p * stride + idx) represents original token index `idx * kSketchStrata + p` (< n_out).
void sketch_gemv_i8(const int8_t* codes, const float* scales, const float* q, float* stratum_scores, int rank,
                    int64_t n_out, int64_t stride, void* stream);

/// Stage 1c: per-stratum (id mod 64) top-k selection from stratum_scores -> out_ids[kSketchStrata * k_per_stratum]
/// (original token indices). When `part_bounds` is non-null (kSketchStrata floats) and FP16 residual error norms +
/// `norms` are provided (`err_norm_f16` may be null for 1-bit mode), records each stratum's Cauchy-Schwarz upper bound.
void sketch_stratified_topk(const float* stratum_scores, const uint16_t* res_norm_f16, const uint16_t* err_norm_f16,
                            const float* norms, int64_t n_out, int64_t stride, int k_per_stratum, int32_t* out_ids,
                            float* part_bounds, void* stream);

/// Stage 2: exact block argmax + softmax probability over the `n_cand` verified real lm_head logits `cand_logits`.
/// Ties break by lowest candidate index `cand_ids[i]`. Maps the winning index through `vocab_map` when non-null.
/// When `part_bounds` and `out_certified` are non-null, sets *out_certified = 1 iff exact max >= max(part_bounds).
/// When `mapped_id` / `mapped_prob` are non-null (mapped host staging), mirrors the result with a system-scope release
/// store to `mapped_id` after `mapped_prob` so the host can poll without a per-slot stream_sync.
void sketch_exact_argmax_prob(const float* cand_logits, const int32_t* cand_ids, const int32_t* vocab_map, int n_cand,
                              const float* part_bounds, int n_strata, int32_t* out_id, float* out_prob,
                              int32_t* out_certified, void* stream,
                              int32_t* mapped_id = nullptr, float* mapped_prob = nullptr);

/// Unstratifes stratum_scores[p * stride + idx] -> out[idx * kSketchStrata + p] for callers inspecting full logits.
void sketch_scatter_stratum_scores(const float* stratum_scores, int64_t n_out, int64_t stride, float* out,
                                   void* stream);

/// Device-side MTP draft chain helper: writes anchor token tok_buf[*row_dev] directly into verify_ids[0].
void mtp_write_verify_anchor(const int32_t* tok_buf, const int32_t* row_dev, int32_t* verify_ids, void* stream);

/// Device-side MTP draft chain helper: writes drafted token *tok_dev directly into verify_ids[slot].
void mtp_write_verify_draft(const int32_t* tok_dev, int32_t* verify_ids, int slot, void* stream);

// ---- Had128NoPerm/Had64 + INT4-G16 draft lm_head (group-16 micro-scales u_pack + per-row FP32 d_row, ~4.26 bpw)

/// Group size for INT4-G16 hierarchical micro-scales (16 rotated weights share one 4-bit scale u in 1..16).
constexpr int kInt4Group = 16;
/// Hadamard rotation block sizes: 128 when n_in % 128 == 0, else 64 when n_in % 64 == 0.
constexpr int kInt4HadBlock = 128;
constexpr int kInt4HadBlockSmall = 64;
/// Maximum rows (M) fused in one kernel launch (covers MTP M=1 and DFlash2 blocks M=7..16).
constexpr int kInt4MaxBatch = 16;
/// Column-stride alignment for q_pack [n_in/8, stride_n] and u_pack [n_in/64, stride_n] (128 B / 64 B coalescing).
constexpr int kInt4ColAlign = 32;

/// Hadamard block size for input width `n_in`: 128 when divisible by 128, 64 when divisible by 64, else 0.
int int4_had_block(int n_in) noexcept;

/// Padded column stride (>= n_out, multiple of kInt4ColAlign) for packed column-major q_pack and u_pack tensors.
int64_t int4_col_stride(int64_t n_out) noexcept;

/// Host: deterministic +/-1 sign vector of length `n_in` shared by the CPU quantizer and the fused GPU kernel.
void int4_make_signs(int n_in, int8_t* signs);

/// Host: apply `signs[0..n_in)` and orthonormal Sylvester FWHT (block 128 or 64) in place on `row[0..n_in)`.
void int4_hadamard_row(float* row, int n_in, const int8_t* signs);

/// Host: rotate, quantize, and pack `n_rows` FP32 rows (output columns [col0, col0 + n_rows) inside matrices of
/// padded column stride `stride_n`) into canonical interleaved-nibble `q_pack` [n_in/8, stride_n],
/// `u_pack` [n_in/64, stride_n], and `d_row` [n_out].
void int4_pack_rows(const float* rows, int64_t col0, int64_t n_rows, int n_in, int64_t stride_n, const int8_t* signs,
                    uint32_t* q_pack, uint16_t* u_pack, float* d_row);

/// Device: dequantize unrotated SignedI8 IQR rows (Bf16Group128 or U8Group256RowBf16), rotate with `signs` + FWHT,
/// quantize to INT4-G16, and write `q_pack`, `u_pack`, and `d_row` directly in VRAM without D2H/H2D staging.
/// Returns false if device limits (SLM/sub-group) require the host fallback.
bool int4_pack_from_iqr(const int8_t* w_codes, const void* w_scale, const uint16_t* w_scale2, bool g256,
                        int64_t full_rows, const int32_t* subset_ids_dev, int64_t n_rows, int n_in, int64_t stride_n,
                        const int8_t* signs_dev, uint32_t* q_pack, uint16_t* u_pack, float* d_row, void* stream);

/// Device: fused in-register FWHT-128/64 + INT4-G16 unpack + FP32 dot product.
/// Computes out[m * n_out + n] = dot(W_hat[n], x[m]) for m in [0, n_batch) and n in [0, n_out).
/// All pointers are device pointers; `n_batch >= 1` is chunked by kInt4MaxBatch internally when wider.
void int4_gemm(const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row, const int8_t* signs,
               const float* x, float* out, int n_in, int64_t n_out, int64_t stride_n, int n_batch, void* stream);

}  // namespace strata::kernels
