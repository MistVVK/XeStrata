// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/qsa_tiling.hpp - Host-side QSA indexer L2 query tiling and split-WG top-k planning.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Target FP32 score working set ([q_tile, active_blocks] * 4 B) kept within L2 between scorer and top-k.
inline constexpr size_t kQsaIdxScoreL2Bytes = 12u << 20;

/// Split-WG top-k parameters for long-context decode/verify (small nq, large block count).
inline constexpr int kQsaTopkSplitChunks = 16;
inline constexpr int64_t kQsaTopkSplitMaxNq = 16;
inline constexpr int64_t kQsaTopkSplitMinBlocks = 8192;

/// Query rows per prefill QSA indexer tile so [q_tile, score_stride] FP32 scores stay L2-resident.
inline int64_t qsa_idx_q_tile(int64_t nq, bool prefill, int64_t score_stride) noexcept {
    if (nq <= 0) return 0;
    if (!prefill) return std::min<int64_t>(nq, 128);
    if (score_stride <= 0) return std::min<int64_t>(nq, 128);
    int64_t floor_rows = 128;
    if (score_stride > 49152) floor_rows = 32;
    else if (score_stride > 24576) floor_rows = 64;
    const int64_t l2_fit = static_cast<int64_t>(kQsaIdxScoreL2Bytes / sizeof(float)) / score_stride;
    return std::min<int64_t>(nq, std::max<int64_t>(floor_rows, l2_fit));
}

/// Number of work-groups per query for split-WG top-k (0 means keep single-WG path).
inline int qsa_topk_split_chunks(int64_t nq, int64_t max_blocks) noexcept {
    if (nq >= 1 && nq <= kQsaTopkSplitMaxNq && max_blocks >= kQsaTopkSplitMinBlocks) {
        return kQsaTopkSplitChunks;
    }
    return 0;
}

}  // namespace strata::kernels
