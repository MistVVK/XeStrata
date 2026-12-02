// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code, JSONL) the continuation is usually exact, and a verify
// pass accepts many tokens at once (up to 64 rows). It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in a
// fixed-size open-addressing table, so memory is bounded and appends are O(1). A lightweight sequential copy cursor
// tracks the previous matched continuation so long 32-64 row runs through common boilerplate/indentation stay aligned
// even when a frequent trigram overflows the table slot. Strictly longer matches always take precedence.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 8;
    static constexpr int kMaxCopyRows = 64;
    static constexpr int kMaxCopyDrafts = kMaxCopyRows - 1;

    struct CopyProposal {
        int n = 0;               ///< proposed draft tokens written to `out` (0..kMaxCopyDrafts)
        int match_len = 0;       ///< backward suffix match length (0 if none)
        size_t source_pos = 0;   ///< history index of the first proposed continuation token
        bool contiguous = false; ///< true when aligned directly with the previous accepted copy cursor
    };

    explicit SuffixDrafter(int min_match = 3, int max_match = 64, size_t capacity_tokens = 1u << 19);

    void reset();
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// Structured Copy (D0) proposal up to `max_k` (typically 31..63 tokens for 32..64 verify rows).
    CopyProposal propose_copy(int max_k, int32_t* out);

    /// Inform the sequential copy cursor how many proposed tokens were accepted (0 clears the cursor).
    void note_accepted(int accepted);

    /// --lookup-chain: as propose(), for the history followed by `extra` (the draft head's proposal for the next
    /// tokens), so the lookup continues where those drafts end. The history itself is unchanged; the extra tokens are
    /// only part of the suffix being matched and may be read back as part of a periodic continuation.
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    /// Whether the last proposal continued directly from the prior copy cursor.
    bool last_contiguous() const { return last_contiguous_; }
    /// History start position of the last proposal's continuation (0 if none).
    size_t last_source_pos() const { return last_source_pos_; }
    size_t size() const { return hist_.size(); }
    const std::vector<int32_t>& history() const { return hist_; }

private:
    struct Slot {
        uint64_t key = 0;             // trigram hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(uint64_t key, bool insert);
    uint64_t key_at(size_t end) const;

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    std::vector<Slot> table_;
    size_t mask_ = 0;
    int last_match_ = 0;
    bool last_contiguous_ = false;
    size_t last_source_pos_ = 0;
    size_t cursor_end_ = 0;
    size_t cursor_hist_cur_ = 0;
    bool cursor_valid_ = false;
};

}  // namespace strata::spec
