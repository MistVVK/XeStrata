// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
    size_t cap = 1;
    while (cap < capacity_tokens * 2) cap <<= 1;          // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
    last_contiguous_ = false;
    last_source_pos_ = 0;
    cursor_end_ = 0;
    cursor_hist_cur_ = 0;
    cursor_valid_ = false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

void SuffixDrafter::note_accepted(int accepted) {
    if (accepted <= 0) cursor_valid_ = false;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    last_contiguous_ = false;
    last_source_pos_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    size_t best_end = 0;
    int best_len = 0;
    bool from_cursor = false;

    // Check sequential continuation from the previous copy cursor first: breaks ties in favor of sequential copy
    // and survives trigram-slot eviction on common code/JSONL boilerplate while letting strictly longer matches win.
    if (cursor_valid_ && cur > cursor_hist_cur_) {
        const size_t delta = cur - cursor_hist_cur_;
        const size_t cand = cursor_end_ + delta;
        if (cand < cur && delta <= (size_t) kMaxCopyRows + 4) {
            int len = 0;
            while (len < max_match_ && len <= (int) cand && hist_[cand - (size_t) len] == hist_[cur - (size_t) len])
                ++len;
            if (len >= min_match_) {
                best_len = len;
                best_end = cand;
                from_cursor = true;
            }
        }
    }

    const Slot* s = find_slot(key_at(cur), false);
    if (s != nullptr) {
        for (int w = 0; w < s->n; ++w) {
            const size_t p = s->pos[w];
            if (p >= cur) continue;                         // the current suffix itself
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
            if (len > best_len) {
                best_len = len;
                best_end = p;
                from_cursor = false;
            }   // most recent first, so ties keep the cursor or newer occurrence
        }
    }
    if (best_len < min_match_) {
        cursor_valid_ = false;
        return 0;
    }
    last_match_ = best_len;
    last_contiguous_ = from_cursor;
    last_source_pos_ = best_end + 1;
    cursor_end_ = best_end;
    cursor_hist_cur_ = cur;
    cursor_valid_ = true;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

namespace {
// LZ77 periodic overlap copy: when a matched continuation reaches the end of history and at least
// one full period repeated (`match_len >= period`), extend the proposal up to `max_k` by repeating the period.
int periodic_copy(int32_t* out, int k, int max_k, int match_len, size_t source_pos, size_t hist_size) {
    if (k <= 0 || k >= max_k || source_pos + (size_t) k != hist_size) return k;
    const int period = k;
    if (match_len < period) return k;
    for (int i = period; i < max_k; ++i) out[i] = out[i - period];
    return max_k;
}
}  // namespace

SuffixDrafter::CopyProposal SuffixDrafter::propose_copy(int max_k, int32_t* out) {
    CopyProposal p;
    if (max_k <= 0 || out == nullptr) return p;
    p.n = propose(max_k, out);
    p.match_len = last_match_;
    p.source_pos = last_source_pos_;
    p.contiguous = last_contiguous_;
    p.n = periodic_copy(out, p.n, max_k, p.match_len, p.source_pos, hist_.size());
    return p;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    if (n_extra <= 0) return propose(max_k, out);
    // the index holds the history's trigrams only: appended without indexing, the extra tokens just form the suffix
    const size_t n0 = hist_.size();
    const size_t saved_end = cursor_end_;
    const size_t saved_cur = cursor_hist_cur_;
    const bool saved_valid = cursor_valid_;
    cursor_valid_ = false;
    hist_.insert(hist_.end(), extra, extra + n_extra);
    const int k = propose(max_k, out);
    hist_.resize(n0);
    cursor_end_ = saved_end;
    cursor_hist_cur_ = saved_cur;
    cursor_valid_ = saved_valid;
    return k;
}

}  // namespace strata::spec
