// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/spec/spec_tree.hpp - Multi-branch, multi-level speculative tree (omega mode) with ancestor masks.
//
// Shared across every LLM engine (Qwen3.8-Flash-Next's generate.cpp / Verifier and PlainModel / plain_generate.cpp).
// Packs a primary trunk and one or more multi-depth alternative branches into a single verify window (<= kWindowMaxT)
// with per-node RoPE depths, parent links, and 32-bit ancestor masks. `walk_greedy` guarantees exact greedy output
// identical to single-token autoregressive decoding.
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

/// Compact speculative token tree (topologically ordered: root = 0, parent[i] < i for all i > 0).
struct SpecTree {
    static constexpr int kMaxNodes = strata::kernels::kWindowMaxT;

    int n_nodes = 0;                               ///< total nodes M in [1..kMaxNodes]
    int trunk_len = 0;                             ///< primary linear trunk nodes [0..trunk_len-1]
    int32_t token[kMaxNodes] = {};                 ///< token ID at each tree node
    int16_t parent[kMaxNodes] = {};                ///< parent index (-1 for root 0)
    int16_t depth[kMaxNodes] = {};                 ///< distance from root (RoPE pos = pos0 + depth[i])
    uint32_t ancestor_mask[kMaxNodes] = {};        ///< bit j set iff node j is an ancestor of node i (inclusive)

    struct WalkResult {
        int accepted_rows[kMaxNodes] = {};         ///< node indices along accepted path, starting with 0
        int n_rows = 0;                            ///< number of accepted tree nodes (committed KV/GDN rows)
        int32_t emitted[kMaxNodes] = {};           ///< greedy emitted tokens [argmax[r_0], ..., argmax[r_{k-1}]]
        int n_emit = 0;                            ///< == n_rows (capped by limit and EOS)
        bool off_trunk = false;                    ///< true if any accepted node came from an off-trunk branch
        int trunk_matched = 0;                     ///< number of trunk drafts accepted before divergence
        int branch_bonus = 0;                      ///< extra accepted drafts rescued by off-trunk tree branches
    };

    void reset(int32_t frontier);
    /// Append a child of `parent_idx` with `tok`. If an identical sibling already exists, returns its index.
    /// Returns -1 if the tree is full or `parent_idx` is invalid.
    int add_node(int parent_idx, int32_t tok);
    /// Append primary trunk tokens after root 0; updates `trunk_len`.
    int add_trunk(const int32_t* drafts, int n_drafts);
    /// Append a multi-level branch chain starting at `parent_idx`, reusing matching prefix nodes.
    int add_branch_chain(int parent_idx, const int32_t* toks, int n_toks, int max_nodes, int max_depth);

    bool has_branches() const noexcept { return n_nodes > trunk_len; }
    bool is_ancestor(int u, int v) const noexcept {
        return u >= 0 && u < n_nodes && v >= 0 && v < n_nodes && ((ancestor_mask[v] >> u) & 1u) != 0u;
    }
    int max_depth() const noexcept;

    /// Exact greedy walk over model argmax outputs `argmax_out[0..n_nodes-1]`.
    WalkResult walk_greedy(const int32_t* argmax_out, const std::vector<int32_t>& stop_tokens, int64_t limit) const;
};

/// Adaptive multi-branch / multi-level tree builder (omega mode, XESTRATA_OMEGA=0/1/2/3/auto).
class OmegaTreeBuilder {
public:
    struct Stats {
        int64_t tree_rounds = 0;
        int64_t branch_nodes = 0;
        int64_t branch_hits = 0;
        int64_t branch_bonus_tokens = 0;
    };

    /// XESTRATA_OMEGA: 0 off, 1 shallow single-step branches, 2 (default) multi-branch/multi-depth <= 12, 3 <= 16.
    static int mode() noexcept;
    static bool enabled() noexcept { return mode() > 0; }

    OmegaTreeBuilder();

    void reset(const int32_t* prompt, size_t n_prompt);
    void observe_committed(const int32_t* tokens, size_t n);
    void observe_committed(int32_t tok) { observe_committed(&tok, 1); }

    /// Build a speculative tree combining primary trunk drafts, an optional alternative chain (e.g. CopyIndex /
    /// EditCopy divergence against MTP/DFlash2/Bdraft2), and online bigram/trigram alternative branches.
    void build(SpecTree& tree, int32_t frontier, const int32_t* primary_drafts, int n_primary,
               const float* primary_probs, const int32_t* alt_chain, int n_alt, int max_nodes,
               int max_depth_room) const;

    void observe_walk(const SpecTree::WalkResult& walk, int n_branch_nodes);
    const Stats& stats() const noexcept { return stats_; }

private:
    static constexpr size_t kTableBits = 13;
    static constexpr size_t kTableSize = 1u << kTableBits;
    static constexpr size_t kTableMask = kTableSize - 1;

    struct AltEntry {
        uint64_t key = 0;
        int32_t tok[2] = {-1, -1};
        uint16_t cnt[2] = {0, 0};
    };

    static uint64_t key2(int32_t prev, int32_t cur) noexcept;
    static uint64_t key3(int32_t p2, int32_t prev, int32_t cur) noexcept;
    void record_alt(uint64_t key, int32_t next_tok);
    int lookup_alts(int32_t p2, int32_t prev, int32_t cur, int32_t (&out)[3]) const;

    std::vector<AltEntry> table_;
    int32_t last_[3] = {-1, -1, -1};
    double hit_ema_ = 0.25;
    int64_t rounds_since_probe_ = 0;
    Stats stats_{};
};

}  // namespace strata::spec
