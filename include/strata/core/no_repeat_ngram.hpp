// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/no_repeat_ngram.hpp - Hugging Face compatible NoRepeatNGram constraint shared
// by both engines (`generate.cpp` and `plain_generate.cpp`).
//
// Given `n = no_repeat_ngram_size` (>= 2), any token `v` that would complete an `n`-gram already seen
// anywhere in the sequence (prompt + generated prefix + preceding speculative window tokens) is masked
// out (bit cleared to 0) in the sampler's `allowed` bitmask.  If masking would forbid every remaining
// allowed token on a row, that row is left untouched so sampling never deadlocks.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace strata::core {

class NoRepeatNgram {
public:
    void reset(int n, int vocab) {
        n_ = (n >= 2 && vocab > 0) ? n : 0;
        vocab_ = n_ > 0 ? vocab : 0;
        words_ = n_ > 0 ? (vocab + 31) / 32 : 0;
        history_.clear();
        index_.clear();
    }

    bool active() const noexcept { return n_ >= 2 && vocab_ > 0; }
    int ngram_size() const noexcept { return n_; }
    int words() const noexcept { return words_; }

    void ingest(const int32_t* tokens, size_t count) {
        if (!active() || !tokens || count == 0) return;
        history_.reserve(history_.size() + count);
        for (size_t i = 0; i < count; ++i) append(tokens[i]);
    }

    void append(int32_t tok) {
        if (!active()) return;
        const size_t pos = history_.size();
        history_.push_back(tok);
        const size_t nm1 = static_cast<size_t>(n_ - 1);
        if (pos >= nm1) {
            const size_t start = pos - nm1;
            const uint64_t h = hash_span(history_.data() + start, nm1);
            index_[h].push_back(start);
        }
    }

    /// Single-row convenience for callers whose `history_` already includes the latest fed token (`seen`):
    /// fills one mask row of `words()` uint32_t words for the next token after `history_`.
    bool fill_after_history(uint32_t* mask_row, bool had_mask) const {
        if (!active() || !mask_row) return had_mask;
        const size_t nm1 = static_cast<size_t>(n_ - 1);
        const size_t hist_n = history_.size();
        if (hist_n < nm1) return had_mask;
        const int32_t* pref = history_.data() + (hist_n - nm1);
        const uint64_t h = hash_span(pref, nm1);
        const auto it = index_.find(h);
        if (it == index_.end()) return had_mask;
        std::vector<int32_t> banned;
        for (const size_t s : it->second) {
            if (s + nm1 >= hist_n) continue;
            bool eq = true;
            for (size_t k = 0; k < nm1; ++k) {
                if (history_[s + k] != pref[k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                const int32_t next_tok = history_[s + nm1];
                if (next_tok >= 0 && next_tok < vocab_) banned.push_back(next_tok);
            }
        }
        if (banned.empty()) return had_mask;
        const size_t W = static_cast<size_t>(words_);
        if (!had_mask) {
            std::memset(mask_row, 0xFF, W * sizeof(uint32_t));
            const int tail_bits = vocab_ & 31;
            if (tail_bits != 0) mask_row[W - 1u] = (1u << tail_bits) - 1u;
        }
        std::vector<uint32_t> saved(mask_row, mask_row + W);
        for (const int32_t id : banned) mask_row[static_cast<uint32_t>(id) >> 5] &= ~(1u << (static_cast<uint32_t>(id) & 31u));
        bool any = false;
        for (size_t w = 0; w < W; ++w) {
            if (mask_row[w] != 0u) {
                any = true;
                break;
            }
        }
        if (!any) std::memcpy(mask_row, saved.data(), W * sizeof(uint32_t));
        return true;
    }

    /// Fills `T` rows of `words()` uint32_t bitmasks (stride `words()`), representing the allowed set
    /// after consuming `history_` followed by `win[0..t]` for each row `t in [0, T)`.
    /// When `had_mask` is true, `mask_rows` already contains a bitmask (grammar / script guard) and banned
    /// tokens are cleared in place; when false, `mask_rows` is initialized to all-1s only if at least one
    /// token is actually banned across the `T` rows.  Returns true iff `mask_rows` now holds an active mask.
    bool fill(const int32_t* win, int T, uint32_t* mask_rows, bool had_mask) const {
        if (!active() || !win || T <= 0 || !mask_rows) return had_mask;
        const size_t nm1 = static_cast<size_t>(n_ - 1);
        const size_t hist_n = history_.size();
        const size_t total = hist_n + static_cast<size_t>(T);
        if (total < nm1) return had_mask;

        auto token_at = [&](size_t idx) -> int32_t {
            return idx < hist_n ? history_[idx] : win[idx - hist_n];
        };

        // Collect per-row banned tokens first so we avoid initializing `T * words_` when nothing is banned.
        std::vector<int32_t> banned;
        std::vector<size_t> row_off(static_cast<size_t>(T) + 1u, 0);
        std::vector<int32_t> prefix(nm1);

        for (int t = 0; t < T; ++t) {
            row_off[static_cast<size_t>(t)] = banned.size();
            const size_t cur_len = hist_n + static_cast<size_t>(t) + 1u;
            if (cur_len < nm1) continue;
            const size_t pref_start = cur_len - nm1;
            for (size_t k = 0; k < nm1; ++k) prefix[k] = token_at(pref_start + k);
            const uint64_t h = hash_span(prefix.data(), nm1);

            // 1. Matches whose (n-1)-gram prefix + next token both lie inside `history_`.
            if (const auto it = index_.find(h); it != index_.end()) {
                for (const size_t s : it->second) {
                    bool eq = true;
                    for (size_t k = 0; k < nm1; ++k) {
                        if (history_[s + k] != prefix[k]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) {
                        const int32_t next_tok = history_[s + nm1];
                        if (next_tok >= 0 && next_tok < vocab_) banned.push_back(next_tok);
                    }
                }
            }

            // 2. Matches whose next token falls in `win[0..t]` (boundary spanning `history_` and `win`).
            const size_t min_start = hist_n > nm1 ? (hist_n - nm1) : 0;
            // Start `s` needs `s + nm1 < cur_len` (i.e., `s + nm1` is at most `hist_n + t`).
            for (size_t s = min_start; s + nm1 < cur_len; ++s) {
                if (s + nm1 < hist_n) continue;  // already indexed in `index_`
                bool eq = true;
                for (size_t k = 0; k < nm1; ++k) {
                    if (token_at(s + k) != prefix[k]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    const int32_t next_tok = token_at(s + nm1);
                    if (next_tok >= 0 && next_tok < vocab_) banned.push_back(next_tok);
                }
            }
        }
        row_off[static_cast<size_t>(T)] = banned.size();
        if (banned.empty()) return had_mask;

        const size_t W = static_cast<size_t>(words_);
        if (!had_mask) {
            std::memset(mask_rows, 0xFF, static_cast<size_t>(T) * W * sizeof(uint32_t));
            const int tail_bits = vocab_ & 31;
            if (tail_bits != 0) {
                const uint32_t tail_mask = (1u << tail_bits) - 1u;
                for (int t = 0; t < T; ++t) mask_rows[static_cast<size_t>(t) * W + (W - 1u)] = tail_mask;
            }
        }

        // Apply bans row by row, reverting a row if it would become completely empty (all zeros).
        std::vector<uint32_t> saved;
        for (int t = 0; t < T; ++t) {
            const size_t b0 = row_off[static_cast<size_t>(t)];
            const size_t b1 = row_off[static_cast<size_t>(t) + 1u];
            if (b0 == b1) continue;
            uint32_t* row = mask_rows + static_cast<size_t>(t) * W;
            saved.assign(row, row + W);
            for (size_t i = b0; i < b1; ++i) {
                const uint32_t id = static_cast<uint32_t>(banned[i]);
                row[id >> 5] &= ~(1u << (id & 31u));
            }
            bool any = false;
            for (size_t w = 0; w < W; ++w) {
                if (row[w] != 0u) {
                    any = true;
                    break;
                }
            }
            if (!any) std::memcpy(row, saved.data(), W * sizeof(uint32_t));
        }
        return true;
    }

private:
    static uint64_t hash_span(const int32_t* p, size_t len) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(len);
        for (size_t i = 0; i < len; ++i) {
            uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            h ^= x ^ (x >> 31);
            h = (h << 13) | (h >> 51);
            h = h * 5ULL + 0xE6546B64ULL;
        }
        return h;
    }

    int n_ = 0;
    int vocab_ = 0;
    int words_ = 0;
    std::vector<int32_t> history_;
    std::unordered_map<uint64_t, std::vector<size_t>> index_;
};

}  // namespace strata::core
