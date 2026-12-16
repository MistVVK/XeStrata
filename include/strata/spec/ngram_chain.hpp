// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Cross-request 8-gram shared suffix cache adapted from kusuriya-labs/shelf
// (commit 0a70273cc1c2a86bfe54079f9fde51d755da6916, SHELF_NGRAM_SHARED_CACHE, docs/developer/online_ngram.md, MIT).
// include/strata/spec/ngram_chain.hpp - multi-order prompt/output n-gram chain drafter (--ngram-chain).
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace strata::spec {

/// Multi-order prompt/output n-gram chain drafter (`--ngram-chain N`).
/// Indexes tokens seen in the prompt and emitted output into a fixed-size open-addressed hash table for orders
/// `min_order .. kMaxOrder` and chains continuation tokens onto MTP or other drafter proposals.
/// 2-gram matches require at least two agreeing observations to suppress noisy bigrams; >=3-gram matches activate
/// immediately from the most recent exact match.
class NgramChain {
public:
    static constexpr int kMaxOrder = 6;
    static constexpr int kDefaultMinOrder = 2;

    explicit NgramChain(int min_order = kDefaultMinOrder);

    void reset();
    void ingest(const int32_t* tokens, int64_t n);
    void append(int32_t tok);

    /// Proposes up to `max_ext` continuation tokens after `[history..., base[0..n_base-1]]`.
    /// `base` holds tokens not yet appended to `history` (typically the pending token followed by MTP drafts).
    /// Writes continuation tokens into `out[0..k)` and returns `k`; `*match_len` (when non-null) gets the matched
    /// n-gram order (0 when no match).
    int propose_after(const int32_t* base, int n_base, int max_ext, int32_t* out, int* match_len = nullptr) const;

    int64_t size() const { return (int64_t) tokens_.size(); }

    static uint64_t hash_ngram(const int32_t* p, int n);

private:
    struct Slot {
        uint64_t key = 0;
        int32_t pos = -1;     ///< index in tokens_ of the token following the matched n-gram
        uint16_t hits = 0;    ///< agreeing observations for the same continuation token
        uint8_t order = 0;    ///< n-gram length (2..kMaxOrder)
        uint8_t used = 0;
    };

    static constexpr size_t kTableSize = 1u << 18;   // 262,144 slots (~4 MiB flat table)
    static constexpr size_t kTableMask = kTableSize - 1;
    static constexpr size_t kMaxProbes = 4;

    void index_at(int64_t next_pos);
    bool match_at(int32_t pos, const int32_t* ctx, int ctx_len, int ord) const;

    int min_order_ = kDefaultMinOrder;
    std::vector<int32_t> tokens_;
    std::vector<Slot> table_;
};

/// Process-wide cross-request 8-gram -> 15-token continuation cache (`XESTRATA_NGRAM_SHARED_CACHE`).
class SharedNgram8Cache {
public:
    static constexpr int kOrder = 8;
    static constexpr int kMaxCont = 15;
    static constexpr size_t kTableSize = 1u << 14;
    static constexpr size_t kMaxProbes = 4;

    SharedNgram8Cache();

    static SharedNgram8Cache& global();
    static bool enabled() noexcept;

    void clear();
    void ingest(const int32_t* tokens, size_t n);
    int propose(const int32_t* tail, size_t n_tail, int max_k, int32_t* out) const;
    bool fallback_propose(const std::vector<int32_t>& history, int max_k, int32_t* copy_buf, int& copy_k,
                          int& match_len, bool& contiguous) const;

private:
    struct Slot {
        uint64_t hash = 0;
        uint64_t seq = 0;
        int32_t key[kOrder] = {};
        int32_t cont[kMaxCont] = {};
        uint8_t cont_len = 0;
        uint8_t used = 0;
    };

    mutable std::mutex mu_;
    std::vector<Slot> table_;
    uint64_t seq_ = 0;
};

}  // namespace strata::spec
