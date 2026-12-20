// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted CopyIndex and EditCopy drafting logic (conservative Apache-2.0 notice; upstream file not recorded).
// include/strata/spec/copy_edit.hpp - Pattern EditCopy + 4-token hash-chain CopyIndex drafter (pure C++ host side).
//
// Shared across every LLM engine (Qwen3.8-Flash-Next's generate.cpp and PlainModel's plain_generate.cpp):
//   - CopyIndex: 4-token hash-chain index (newest first) with copy-cursor continuation and sequential-order bias.
//   - EditCopy: learns literal replacements, insertions/deletions, 1-slot & 2-slot variable capture + reordering,
//     and affine integer-token progressions ($s + delta, |delta| <= 4) from confirmed prompt-to-output edits.
//   - CopyEditDrafter: stateful per-request coordinator over both, proposing exact or edited continuations.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

/// 4-token hash-chain index over the token history (prompt + committed output).
class CopyIndex {
public:
    static constexpr int kGram = 4;

    void reset(int capacity_tokens);
    void index_upto(const int32_t* tokens, int end);

    /// Earlier position p < frontier whose trailing 4 tokens match tokens[frontier-3..frontier].
    /// Prefers the nearest place >= after (sequential resumption) unless its backward match is shorter than
    /// min(best_len, 8); otherwise returns the longest backward match (newest on ties), or -1 if none.
    int find(const int32_t* tokens, int frontier, int after, int max_cand, int max_back, int* out_len) const;

private:
    static uint32_t hash4(const int32_t* s);

    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;
    uint32_t mask_ = 0;
    int upto_ = 0;
};

/// Online pattern edit learner & predictor (literal, 1/2-slot variable capture & swap, affine +-4 progression).
class EditCopy {
public:
    static constexpr int kGap = 8;
    static constexpr int kAnchor = 4;
    static constexpr int kRuleLimit = 16;
    static constexpr int kKeptRatio = 4;
    static constexpr int kMissLimit = 2;
    static constexpr int kMaxSlots = 2;
    static constexpr int kMaxDelta = 4;

    explicit EditCopy(int input_end = 0);

    void reset(int input_end);
    void advance(const std::vector<int32_t>& ids, int end, int raw_next);
    void missed();
    void hit();

    /// Replay from the current alignment cursor, verifying uncommitted tokens up to `end` and emitting up to `limit`
    /// predicted continuation tokens into `out`. Returns the index of the first rule-predicted edit in `out`, or -1.
    int propose(const std::vector<int32_t>& ids, int end, int limit, std::vector<int32_t>& out) const;

    int usable_rule_count() const;

private:
    struct OutElem {
        int32_t lit = 0;
        int16_t slot_idx = -1;   // -1: literal; 0: $1; 1: $2
        int16_t delta = 0;       // emitted token = captured[slot_idx] + delta
    };

    struct Rule {
        std::array<int32_t, kGap + 1> from{};
        std::array<int16_t, kGap + 1> from_slot_id{};
        int nf = 0;
        int n_slots = 0;
        std::array<OutElem, kGap + 1> to{};
        int nt = 0;
        int score = 0;
        int last = -1;
        int n_edit = 0;
        int n_kept = 0;
        int miss_run = 0;
        int miss_src = -1;

        bool usable() const {
            return score >= 2 && n_kept * kKeptRatio <= n_edit && miss_run < kMissLimit;
        }
    };

    bool match_rule(const Rule& r, const std::vector<int32_t>& ids, int at, int32_t (&caps)[kMaxSlots]) const;
    static void eval_rule_to(const Rule& r, const int32_t (&caps)[kMaxSlots],
                             std::array<int32_t, kGap + 1>& rendered);
    int match(const std::vector<int32_t>& ids, int at, int32_t (&best_caps)[kMaxSlots]) const;
    static bool try_generalize_literal_rule(Rule& r, const int32_t* src_new, const int32_t* out_new, int src_pos);
    void observe_edit(const std::vector<int32_t>& ids, int ns, int no);
    void observe_kept(const std::vector<int32_t>& ids);

    std::array<Rule, kRuleLimit> rules_{};
    int used_ = 0;
    int input_end_ = 0;
    int source_ = -1;
    int output_ = -1;
    int literal_ = 0;
    int run_ = 0;
    mutable int prop_rule_ = -1;
    mutable int prop_src_ = -1;
};

/// Shared per-request copy + pattern-edit drafter over CopyIndex and EditCopy.
class CopyEditDrafter {
public:
    struct Proposal {
        std::vector<int32_t> tokens;
        int match_len = 0;    ///< backward match length (capped at 8 for CopyIndex; >= 6 for edits)
        int first_edit = -1;  ///< offset of first rule-predicted edit in `tokens` (-1 for pure copy)
        int source_pos = -1;  ///< source index in history of the first copied token
        bool is_edit = false;
    };

    struct Stats {
        int64_t cursor_hits = 0;
        int64_t copy_proposals = 0;
        int64_t edit_proposals = 0;
        int64_t edit_hits = 0;
        int64_t edit_accepted = 0;
    };

    /// Runtime switches (read once via strata::env_get): XESTRATA_COPY_INDEX=0 / XESTRATA_EDIT_COPY=0 disable them.
    static bool copy_index_enabled() noexcept;
    static bool edit_copy_enabled() noexcept;

    void reset(const int32_t* prompt, size_t n_prompt, int max_extra_tokens = 4096);
    void append(const int32_t* tokens, size_t n);
    void append(int32_t tok) { append(&tok, 1); }

    /// Propose up to `max_k` continuation tokens (or up to `wide_cap` when an edit/copy spans longer).
    Proposal propose(int max_k, int wide_cap = 64);

    /// Observe verification outcome: updates copy cursor, EditCopy hit/miss counters, and edit acceptance EMA.
    void observe(int accepted, int proposed, const Proposal& prop);

    double edit_hit_rate() const noexcept { return edit_p_; }
    bool edit_last_hit() const noexcept { return edit_last_; }
    int usable_rules() const { return edit_.usable_rule_count(); }
    const Stats& stats() const noexcept { return stats_; }
    const std::vector<int32_t>& history() const noexcept { return ids_; }

private:
    int copy_lookup(int frontier, std::vector<int32_t>& chain, int max_k, int& out_src);

    std::vector<int32_t> ids_;
    CopyIndex index_;
    EditCopy edit_;
    int input_end_ = 0;
    int cur_ = -1;
    int last_src_ = -1;
    int last_src_at_ = -1;
    int edit_pause_ = 0;
    double edit_p_ = 0.0;
    bool edit_last_ = false;
    Stats stats_{};
};

}  // namespace strata::spec
