// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/spec/spec_tree.cpp - Multi-branch, multi-level speculative tree (omega mode) with ancestor masks.
#include "strata/spec/spec_tree.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace strata::spec {

// ---- SpecTree ----

void SpecTree::reset(int32_t frontier) {
    n_nodes = 1;
    trunk_len = 1;
    token[0] = frontier;
    parent[0] = -1;
    depth[0] = 0;
    ancestor_mask[0] = 1u;
}

int SpecTree::add_node(int parent_idx, int32_t tok) {
    if (parent_idx < 0 || parent_idx >= n_nodes) return -1;
    // Reuse an existing identical sibling under the same parent.
    for (int i = parent_idx + 1; i < n_nodes; ++i) {
        if (parent[i] == parent_idx && token[i] == tok) return i;
    }
    if (n_nodes >= kMaxNodes) return -1;
    const int idx = n_nodes++;
    token[idx] = tok;
    parent[idx] = (int16_t) parent_idx;
    depth[idx] = (int16_t) (depth[parent_idx] + 1);
    ancestor_mask[idx] = ancestor_mask[parent_idx] | (1u << (unsigned) idx);
    return idx;
}

int SpecTree::add_trunk(const int32_t* drafts, int n_drafts) {
    int cur = 0;
    int added = 0;
    for (int i = 0; i < n_drafts && n_nodes < kMaxNodes; ++i) {
        const int nxt = add_node(cur, drafts[i]);
        if (nxt < 0) break;
        cur = nxt;
        ++added;
    }
    trunk_len = n_nodes;
    return added;
}

int SpecTree::add_branch_chain(int parent_idx, const int32_t* toks, int n_toks, int max_nodes, int max_depth) {
    if (parent_idx < 0 || parent_idx >= n_nodes || toks == nullptr || n_toks <= 0) return 0;
    const int cap = std::min(max_nodes, kMaxNodes);
    int cur = parent_idx;
    int added = 0;
    for (int i = 0; i < n_toks; ++i) {
        if (depth[cur] + 1 > max_depth) break;
        // Check existing child first (does not consume a new node slot).
        int existing = -1;
        for (int j = cur + 1; j < n_nodes; ++j) {
            if (parent[j] == cur && token[j] == toks[i]) {
                existing = j;
                break;
            }
        }
        if (existing >= 0) {
            cur = existing;
            continue;
        }
        if (n_nodes >= cap) break;
        const int nxt = add_node(cur, toks[i]);
        if (nxt < 0) break;
        cur = nxt;
        ++added;
    }
    return added;
}

int SpecTree::max_depth() const noexcept {
    int d = 0;
    for (int i = 0; i < n_nodes; ++i) d = std::max(d, (int) depth[i]);
    return d;
}

SpecTree::WalkResult SpecTree::walk_greedy(const int32_t* argmax_out, const std::vector<int32_t>& stop_tokens,
                                           int64_t limit) const {
    WalkResult w;
    if (n_nodes <= 0 || limit <= 0) return w;
    auto is_stop = [&](int32_t t) {
        return std::find(stop_tokens.begin(), stop_tokens.end(), t) != stop_tokens.end();
    };
    int cur = 0;
    for (;;) {
        const int32_t pred = argmax_out[cur];
        w.accepted_rows[w.n_rows++] = cur;
        w.emitted[w.n_emit++] = pred;
        if (is_stop(pred) || (int64_t) w.n_emit >= limit) break;
        // Look for a child of `cur` whose token matches the exact greedy prediction `pred`.
        int nxt = -1;
        for (int c = cur + 1; c < n_nodes; ++c) {
            if (parent[c] == cur && token[c] == pred) {
                nxt = c;
                break;
            }
        }
        if (nxt < 0) break;
        if (nxt < trunk_len && !w.off_trunk) {
            ++w.trunk_matched;
        } else {
            w.off_trunk = true;
            ++w.branch_bonus;
        }
        cur = nxt;
    }
    return w;
}

// ---- OmegaTreeBuilder ----

int OmegaTreeBuilder::mode() noexcept {
    static const int m = [] {
        const char* e = strata::env_get("OMEGA");
        if (e == nullptr || e[0] == '\0' || std::string(e) == "auto") return 2;
        const int v = (int) std::strtol(e, nullptr, 10);
        return std::clamp(v, 0, 3);
    }();
    return m;
}

OmegaTreeBuilder::OmegaTreeBuilder() : table_(kTableSize) {}

uint64_t OmegaTreeBuilder::key2(int32_t prev, int32_t cur) noexcept {
    uint64_t h = ((uint64_t) (uint32_t) prev << 32) ^ (uint64_t) (uint32_t) cur;
    h ^= 0x9E3779B97F4A7C15ull;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 31;
    return h | 1ull;
}

uint64_t OmegaTreeBuilder::key3(int32_t p2, int32_t prev, int32_t cur) noexcept {
    uint64_t h = ((uint64_t) (uint32_t) p2 * 0x9E3779B97F4A7C15ull) ^
                 ((uint64_t) (uint32_t) prev << 32) ^ (uint64_t) (uint32_t) cur;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 30;
    return h | 1ull;
}

void OmegaTreeBuilder::record_alt(uint64_t key, int32_t next_tok) {
    if (next_tok < 0) return;
    AltEntry& e = table_[(size_t) (key & kTableMask)];
    if (e.key != key) {
        e.key = key;
        e.tok[0] = next_tok;
        e.cnt[0] = 1;
        e.tok[1] = -1;
        e.cnt[1] = 0;
        return;
    }
    if (e.tok[0] == next_tok) {
        if (e.cnt[0] < 65000) ++e.cnt[0];
        return;
    }
    if (e.tok[1] == next_tok) {
        if (e.cnt[1] < 65000) ++e.cnt[1];
        if (e.cnt[1] > e.cnt[0]) {
            std::swap(e.tok[0], e.tok[1]);
            std::swap(e.cnt[0], e.cnt[1]);
        }
        return;
    }
    if (e.tok[1] < 0 || e.cnt[1] <= 1) {
        e.tok[1] = next_tok;
        e.cnt[1] = 1;
    } else {
        --e.cnt[1];
    }
}

int OmegaTreeBuilder::lookup_alts(int32_t p2, int32_t prev, int32_t cur, int32_t (&out)[3]) const {
    int n = 0;
    auto push = [&](int32_t t) {
        if (t < 0 || n >= 3) return;
        for (int i = 0; i < n; ++i)
            if (out[i] == t) return;
        out[n++] = t;
    };
    if (p2 >= 0 && prev >= 0) {
        const uint64_t k3 = key3(p2, prev, cur);
        const AltEntry& e3 = table_[(size_t) (k3 & kTableMask)];
        if (e3.key == k3) {
            push(e3.tok[0]);
            push(e3.tok[1]);
        }
    }
    if (prev >= 0) {
        const uint64_t k2 = key2(prev, cur);
        const AltEntry& e2 = table_[(size_t) (k2 & kTableMask)];
        if (e2.key == k2) {
            push(e2.tok[0]);
            push(e2.tok[1]);
        }
    }
    return n;
}

void OmegaTreeBuilder::reset(const int32_t* prompt, size_t n_prompt) {
    std::fill(table_.begin(), table_.end(), AltEntry{});
    last_[0] = -1;
    last_[1] = -1;
    last_[2] = -1;
    hit_ema_ = 0.25;
    rounds_since_probe_ = 0;
    stats_ = Stats{};
    observe_committed(prompt, n_prompt);
}

void OmegaTreeBuilder::observe_committed(const int32_t* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (last_[1] >= 0 && last_[2] >= 0) record_alt(key2(last_[1], last_[2]), t);
        if (last_[0] >= 0 && last_[1] >= 0 && last_[2] >= 0) record_alt(key3(last_[0], last_[1], last_[2]), t);
        last_[0] = last_[1];
        last_[1] = last_[2];
        last_[2] = t;
    }
}

void OmegaTreeBuilder::build(SpecTree& tree, int32_t frontier, const int32_t* primary_drafts, int n_primary,
                             const float* primary_probs, const int32_t* alt_chain, int n_alt, int max_nodes,
                             int max_depth_room) const {
    tree.reset(frontier);
    const int cap = std::min(max_nodes, SpecTree::kMaxNodes);
    const int depth_cap = std::max(0, max_depth_room);
    const int trunk_n = std::min({n_primary, cap - 1, depth_cap});
    tree.add_trunk(primary_drafts, trunk_n);

    const int m = mode();
    if (m <= 0 || cap <= tree.n_nodes || depth_cap < 1) return;

    // Throttle speculative branches when empirical branch hit rate is very low, probing periodically.
    const bool allow_alt_table = (hit_ema_ >= 0.04) || (rounds_since_probe_ >= 16);
    const int node_budget = std::min(cap, m == 1 ? std::min(cap, tree.trunk_len + 2)
                                        : m == 2 ? std::min(cap, 12)
                                                 : cap);

    // 1. High-value cross-drafter branch: if an alternative chain (e.g. CopyIndex / EditCopy vs MTP/DFlash2)
    // diverges from the primary trunk, attach it as a multi-depth branch at the divergence point!
    if (alt_chain != nullptr && n_alt > 0 && tree.n_nodes < node_budget) {
        const int max_branch_len = (m == 1) ? 1 : std::min(n_alt, 4);
        tree.add_branch_chain(0, alt_chain, max_branch_len, node_budget, depth_cap);
    }

    // 2. Multi-branch / multi-level alternative continuations from online n-gram table at low-confidence trunk nodes.
    if (!allow_alt_table || tree.n_nodes >= node_budget) return;

    const int32_t root_prev = (last_[2] == frontier) ? last_[1] : last_[2];
    const int32_t root_p2 = (last_[2] == frontier) ? last_[0] : last_[1];
    auto node_ctx = [&](int node_idx, int32_t& p2, int32_t& prev, int32_t& cur) {
        cur = tree.token[node_idx];
        const int par = tree.parent[node_idx];
        if (par >= 0) {
            prev = tree.token[par];
            const int gpar = tree.parent[par];
            p2 = gpar >= 0 ? tree.token[gpar] : root_prev;
        } else {
            prev = root_prev;
            p2 = root_p2;
        }
    };

    const int max_branch_depth = (m == 1) ? 1 : 2;
    for (int p = 0; p < tree.trunk_len && tree.n_nodes < node_budget; ++p) {
        if (tree.depth[p] >= depth_cap) continue;
        // Skip high-confidence trunk positions (where primary draft probability is >= 0.85) unless p == 0.
        if (primary_probs != nullptr && p < n_primary && primary_probs[p] >= 0.85f && p > 0) continue;
        int32_t p2 = -1, prev = -1, cur = -1;
        node_ctx(p, p2, prev, cur);
        int32_t alts[3] = {-1, -1, -1};
        const int n_alts = lookup_alts(p2, prev, cur, alts);
        for (int a = 0; a < n_alts && tree.n_nodes < node_budget; ++a) {
            const int before = tree.n_nodes;
            const int b = tree.add_node(p, alts[a]);
            if (b < 0 || tree.n_nodes == before) continue;
            // Extend branch to depth + 2 (multi-level tree) in omega mode >= 2.
            if (max_branch_depth >= 2 && tree.depth[b] < depth_cap && tree.n_nodes < node_budget) {
                int32_t alts2[3] = {-1, -1, -1};
                if (lookup_alts(prev, cur, alts[a], alts2) > 0) {
                    (void) tree.add_node(b, alts2[0]);
                }
            }
        }
    }
}

void OmegaTreeBuilder::observe_walk(const SpecTree::WalkResult& walk, int n_branch_nodes) {
    if (n_branch_nodes <= 0) {
        ++rounds_since_probe_;
        return;
    }
    ++stats_.tree_rounds;
    stats_.branch_nodes += n_branch_nodes;
    rounds_since_probe_ = 0;
    const double hit = walk.off_trunk ? 1.0 : 0.0;
    hit_ema_ = 0.92 * hit_ema_ + 0.08 * hit;
    if (walk.off_trunk) {
        ++stats_.branch_hits;
        stats_.branch_bonus_tokens += walk.branch_bonus;
    }
}

}  // namespace strata::spec
