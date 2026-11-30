// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/qsa_select.hpp - plan v0.3 P5/P7: the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel): ~0.1-0.2 ms per query at 32K,
// once per QSA layer and token - 1-2 ms of a decode token and most of a 32K prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1);   ///< perf-review C-1: > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)

/// The same scores for a verify window's rows (consecutive positions of one sequence, so their n_bid rise): one
/// sub-group a block reads its key once for every row, and the four heads' lane sums reduce with the same pairings as
/// qsa_block_scores' (the bits are its own, upstream 5b6c9398's STRATA_QSA_ROWS).  For a graph: the grid is max_blocks.
void qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                           int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
/// The same with each row's own indexer keys (a batch window: a slot's pooled blocks and dead key; upstream
/// 7a9245b6c).  `rows.n` must be nq; every row's keys are read for its own blocks only.
struct QsaScoreRows {
    const float* pooled[kQsaRowsMax] = {};
    const float* dead[kQsaRowsMax] = {};
    int n = 0;
};
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
/// Whether the one-launch form beats a qsa_block_scores call a row on this device for `n_rows` rows of `blocks`
/// blocks (timed once per device and shape on dummy keys; the caller's own choice).
bool qsa_rows_pays(int n_rows, int64_t blocks, const QsaShapes& s, void* stream);

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream);
/// Select complete blocks up to the token budget, plus all causal cells in the query's current block.
/// The latter includes a just-completed block even when it was not in the ranked set. Updates each step's width;
/// ids need a capacity of at least idx_top_k + idx_block cells per query.
void qsa_block_topk_with_current(const float* scores, int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 const QsaShapes& s, int32_t* ids, void* stream);

/// The original kernel (keys read from memory on every radix pass), for tests: the same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

// ---- U4: shared pre-projection pooling & head-weighted NoPE QSA indexer helpers ----

/// Mean-pool `idx_block` key inputs into FP16 `[n_new][n_embd]` before the indexer key projection (`src >= 0`: batch
/// row in `in_k`; `src < 0`: tail entry `-1 - src` in `tail[slot][n_full][idx_block][n_embd]`).
void qsa_pool_preproj_f16(const float* in_k, const float* tail, const int32_t* new_src, uint16_t* kmean16,
                          int n_new, int n_embd, int n_full, int full_idx, int idx_block, void* stream);

/// Scatter incomplete-block key inputs from batch rows `tail_row[j]` into `tail[slot][n_full][q][n_embd]`.
void qsa_tail_scatter(const float* in_k, const int32_t* tail_row, const int32_t* tail_dst, float* tail,
                      int n_tail, int n_embd, int n_full, int full_idx, int idx_block, void* stream);

/// RMSNorm projected indexer keys `[n_new][d_idx]` with `k_norm[d_idx]` and scatter to `k_comp[slot][n_full][max_blocks][d_idx]`.
void qsa_rmsnorm_scatter_blocks(const float* kraw, const float* k_norm, const int32_t* new_dst, float* k_comp,
                                int n_new, int d_idx, int n_full, int full_idx, int max_blocks, float eps,
                                void* stream);

/// RMSNorm projected indexer queries `[n_rows][d_idx]` in-place with `q_norm[d_idx]`.
/// When `w_head != nullptr && h_idx > 0`, also scales head `row % h_idx` by `w_head[row % h_idx] * extra_scale`
/// (absorbing positive per-head QSA weights and `1 / sqrt(d_idx)` into queries for Twindex).
void qsa_rmsnorm_heads_inplace(float* qraw, const float* q_norm, int n_rows, int d_idx, float eps, void* stream,
                               const float* w_head = nullptr, int h_idx = 0, float extra_scale = 1.0f);

/// Head-weighted NoPE block scores `[M][max_blocks]` over `k_comp[slot][n_full][max_blocks][d_idx]` and
/// `q_idx[M][h_idx][d_idx]`: `b < sink_blocks || b >= n_bid - local_blocks` -> `1e6f`; else
/// `sum_h (w_head ? w_head[h] : 1) * max(0, dot(q, k) / sqrt(d_idx))`.  Feeds directly into `qsa_block_topk_with_current`.
void qsa_weighted_block_scores(const float* k_comp, const float* q_idx, const float* w_head, const int32_t* steps,
                               const int32_t* q_slot, const uint8_t* use, int M, int n_full, int full_idx,
                               int max_blocks, int h_idx, int d_idx, int idx_block, int sink_blocks, int local_blocks,
                               float* scores, void* stream);

}  // namespace strata::kernels
