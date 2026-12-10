// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/qsa_tiling_test.cpp - CPU-only tests for QSA L2 query tiling and split-WG top-k planner.
#include "strata/kernels/qsa_tiling.hpp"

#include <cstdio>

namespace {
int g_fail = 0;
#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)
}  // namespace

int main() {
    using namespace strata::kernels;

    // 8K context -> 2048 blocks: 12 MiB / 4 B / 2048 = 1536 rows fit in L2.
    CHECK(qsa_idx_q_tile(2048, true, 2048) == 1536, "8K context prefill fits 1536 rows in 12 MiB L2");
    CHECK(qsa_idx_q_tile(512, true, 2048) == 512, "nq smaller than L2 fit is clamped to nq");

    // 128K context -> 32768 blocks: 12 MiB / 4 B / 32768 = 96 rows (> 64 floor).
    CHECK(qsa_idx_q_tile(2048, true, 32768) == 96, "128K context prefill fits 96 rows in 12 MiB L2");

    // 256K context -> 65536 blocks: 12 MiB / 4 B / 65536 = 48 rows (> 32 floor).
    CHECK(qsa_idx_q_tile(2048, true, 65536) == 48, "256K context prefill fits 48 rows in 12 MiB L2");

    // 1M context -> 262144 blocks: L2 fit is 12 -> clamped up to 32-row floor.
    CHECK(qsa_idx_q_tile(2048, true, 262144) == 32, "1M context prefill keeps 32-row floor");

    // Decode caps at 128.
    CHECK(qsa_idx_q_tile(8, false, 32768) == 8, "decode returns nq when <= 128");
    CHECK(qsa_idx_q_tile(256, false, 32768) == 128, "decode caps at 128");

    // Split-WG top-k triggers for long-context decode/verify (1..16 queries, >= 8192 blocks).
    CHECK(qsa_topk_split_chunks(1, 32768) == kQsaTopkSplitChunks, "128K decode enables split-WG top-k");
    CHECK(qsa_topk_split_chunks(8, 8192) == kQsaTopkSplitChunks, "32K verify enables split-WG top-k");
    CHECK(qsa_topk_split_chunks(1, 4096) == 0, "16K decode stays on single-WG path");
    CHECK(qsa_topk_split_chunks(64, 32768) == 0, "large prefill stays on prefill top-k path");

    if (g_fail != 0) return 1;
    std::printf("qsa_tiling_test: OK\n");
    return 0;
}
