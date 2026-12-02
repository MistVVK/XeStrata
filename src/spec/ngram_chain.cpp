// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/spec/ngram_chain.cpp - see include/strata/spec/ngram_chain.hpp.
#include "strata/spec/ngram_chain.hpp"

#include <algorithm>
#include <cstring>

namespace strata::spec {

NgramChain::NgramChain(int min_order)
    : min_order_(std::clamp(min_order, 2, kMaxOrder)), table_(kTableSize) {}

void NgramChain::reset() {
    tokens_.clear();
    std::memset(table_.data(), 0, table_.size() * sizeof(Slot));
}

uint64_t NgramChain::hash_ngram(const int32_t* p, int n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t) (uint32_t) n;
    for (int i = 0; i < n; ++i) {
        uint64_t v = (uint64_t) (uint32_t) p[i] + 0x9e3779b97f4a7c15ULL;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        v ^= v >> 31;
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h == 0 ? 1ULL : h;
}

void NgramChain::index_at(int64_t next_pos) {
    if (next_pos <= 0 || next_pos >= (int64_t) tokens_.size()) return;
    const int32_t next_tok = tokens_[(size_t) next_pos];
    const int max_ord = (int) std::min<int64_t>(kMaxOrder, next_pos);
    for (int ord = min_order_; ord <= max_ord; ++ord) {
        const int32_t* ctx = tokens_.data() + (size_t) (next_pos - ord);
        const uint64_t key = hash_ngram(ctx, ord);
        const size_t base = (size_t) key & kTableMask;
        size_t victim = base;
        bool found = false;
        for (size_t p = 0; p < kMaxProbes; ++p) {
            const size_t idx = (base + p) & kTableMask;
            Slot& s = table_[idx];
            if (s.used == 0) {
                s.key = key;
                s.pos = (int32_t) next_pos;
                s.hits = 1;
                s.order = (uint8_t) ord;
                s.used = 1;
                found = true;
                break;
            }
            if (s.key == key && s.order == (uint8_t) ord) {
                const bool same_next = s.pos >= 0 && (size_t) s.pos < tokens_.size() &&
                                       tokens_[(size_t) s.pos] == next_tok;
                s.hits = same_next ? (uint16_t) std::min<uint32_t>(65535u, (uint32_t) s.hits + 1u) : uint16_t{1};
                s.pos = (int32_t) next_pos;
                found = true;
                break;
            }
            if (s.pos < table_[victim].pos) victim = idx;
        }
        if (!found) {
            Slot& s = table_[victim];
            s.key = key;
            s.pos = (int32_t) next_pos;
            s.hits = 1;
            s.order = (uint8_t) ord;
            s.used = 1;
        }
    }
}

void NgramChain::ingest(const int32_t* tokens, int64_t n) {
    if (tokens == nullptr || n <= 0) return;
    const int64_t start = (int64_t) tokens_.size();
    tokens_.insert(tokens_.end(), tokens, tokens + n);
    const int64_t end = (int64_t) tokens_.size();
    for (int64_t p = std::max<int64_t>(min_order_, start); p < end; ++p) index_at(p);
}

void NgramChain::append(int32_t tok) {
    const int64_t pos = (int64_t) tokens_.size();
    tokens_.push_back(tok);
    if (pos >= min_order_) index_at(pos);
}

bool NgramChain::match_at(int32_t pos, const int32_t* ctx, int ctx_len, int ord) const {
    if (pos < ord || pos >= (int32_t) tokens_.size() || ctx_len < ord) return false;
    const int32_t* hist = tokens_.data() + (size_t) (pos - ord);
    const int32_t* tail = ctx + (ctx_len - ord);
    for (int i = 0; i < ord; ++i)
        if (hist[i] != tail[i]) return false;
    return true;
}

int NgramChain::propose_after(const int32_t* base, int n_base, int max_ext, int32_t* out, int* match_len) const {
    if (match_len != nullptr) *match_len = 0;
    if (out == nullptr || max_ext <= 0 || tokens_.size() < (size_t) min_order_) return 0;

    // Build a small tail context combining the end of tokens_ and base[0..n_base).
    constexpr int kCtxCap = kMaxOrder + 32;
    int32_t ctx[kCtxCap];
    int ctx_len = 0;
    const int keep_base = std::min(std::max(0, n_base), kCtxCap);
    const int need_hist = std::min<int>((int) tokens_.size(), kMaxOrder);
    const int take_hist = std::min(need_hist, kCtxCap - keep_base);
    const size_t h_off = tokens_.size() - (size_t) take_hist;
    for (int i = 0; i < take_hist; ++i) ctx[ctx_len++] = tokens_[h_off + (size_t) i];
    for (int i = 0; i < keep_base; ++i) ctx[ctx_len++] = base[i];
    if (ctx_len < min_order_) return 0;

    const int max_ord = std::min(kMaxOrder, ctx_len);
    for (int ord = max_ord; ord >= min_order_; --ord) {
        const uint64_t key = hash_ngram(ctx + (ctx_len - ord), ord);
        const size_t start = (size_t) key & kTableMask;
        int32_t best_pos = -1;
        for (size_t p = 0; p < kMaxProbes; ++p) {
            const Slot& s = table_[(start + p) & kTableMask];
            if (s.used == 0) break;
            if (s.key != key || s.order != (uint8_t) ord) continue;
            if (ord == 2 && s.hits < 2) continue;   // require repeated agreement for 2-grams
            if (!match_at(s.pos, ctx, ctx_len, ord)) continue;
            if (s.pos > best_pos) best_pos = s.pos;
        }
        if (best_pos >= 0) {
            const int avail = (int) std::min<int64_t>((int64_t) max_ext, (int64_t) tokens_.size() - best_pos);
            if (avail <= 0) continue;
            for (int i = 0; i < avail; ++i) out[i] = tokens_[(size_t) best_pos + (size_t) i];
            if (match_len != nullptr) *match_len = ord;
            return avail;
        }
    }
    return 0;
}

}  // namespace strata::spec
