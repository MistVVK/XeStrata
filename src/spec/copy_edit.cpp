// SPDX-FileCopyrightText: 2026 the YASAKANI authors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted CopyIndex and EditCopy drafting logic (conservative Apache-2.0 notice; upstream file not recorded).
// src/spec/copy_edit.cpp - Pattern EditCopy + 4-token hash-chain CopyIndex drafter.
#include "strata/spec/copy_edit.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::spec {

// ---- CopyIndex ----

uint32_t CopyIndex::hash4(const int32_t* s) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < kGram; ++k) {
        h ^= (uint64_t) (uint32_t) s[k];
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 29;
    }
    return (uint32_t) (h >> 32);
}

void CopyIndex::reset(int capacity_tokens) {
    const size_t cap = (size_t) std::max(capacity_tokens, 64);
    size_t want = 1024;
    while (want < cap * 2) want <<= 1;
    if (head_.size() != want) {
        head_.assign(want, -1);
        mask_ = (uint32_t) (want - 1);
    } else {
        std::fill(head_.begin(), head_.end(), -1);
    }
    if (prev_.size() < cap) prev_.resize(cap);
    upto_ = 0;
}

void CopyIndex::index_upto(const int32_t* tokens, int end) {
    if (end <= upto_) return;
    if ((size_t) end > prev_.size()) {
        reset(std::max(end, (int) prev_.size() * 2));
    }
    for (; upto_ < end; ++upto_) {
        if (upto_ < kGram - 1) {
            prev_[(size_t) upto_] = -1;
            continue;
        }
        const uint32_t h = hash4(tokens + upto_ - kGram + 1) & mask_;
        prev_[(size_t) upto_] = head_[h];
        head_[h] = upto_;
    }
}

int CopyIndex::find(const int32_t* tokens, int frontier, int after, int max_cand, int max_back, int* out_len) const {
    *out_len = 0;
    if (frontier < kGram - 1 || head_.empty()) return -1;
    const uint32_t h = hash4(tokens + frontier - kGram + 1) & mask_;
    int best = -1, best_len = 0;
    int cand = -1, cand_len = 0;
    int c = 0, steps = 0;
    for (int p = head_[h]; p >= 0 && c < max_cand && steps < 4 * max_cand; p = prev_[(size_t) p], ++steps) {
        if (p >= frontier) continue;
        int l = 0;
        while (l < max_back && p - l >= 0 && tokens[p - l] == tokens[frontier - l]) ++l;
        if (l < kGram) continue;
        ++c;
        if (l > best_len) {
            best_len = l;
            best = p;
        }
        if (after >= 0 && p >= after) {
            cand = p;
            cand_len = l;
        }
    }
    if (cand >= 0 && cand_len >= std::min(best_len, 8)) {
        *out_len = cand_len;
        return cand;
    }
    *out_len = best_len;
    return best;
}

// ---- EditCopy ----

EditCopy::EditCopy(int input_end) : input_end_(input_end) {}

void EditCopy::reset(int input_end) {
    rules_.fill(Rule{});
    used_ = 0;
    input_end_ = input_end;
    source_ = -1;
    output_ = -1;
    literal_ = 0;
    run_ = 0;
    prop_rule_ = -1;
    prop_src_ = -1;
}

bool EditCopy::match_rule(const Rule& r, const std::vector<int32_t>& ids, int at,
                          int32_t (&caps)[kMaxSlots]) const {
    if (r.nf <= 0 || at < 0 || at + r.nf > input_end_) return false;
    for (int k = 0; k < r.nf; ++k) {
        const int sid = (int) r.from_slot_id[(size_t) k];
        const size_t pos = (size_t) at + (size_t) k;
        if (sid >= 0) {
            caps[(unsigned) sid] = ids[pos];
        } else if (ids[pos] != r.from[(size_t) k]) {
            return false;
        }
    }
    return true;
}

void EditCopy::eval_rule_to(const Rule& r, const int32_t (&caps)[kMaxSlots],
                            std::array<int32_t, kGap + 1>& rendered) {
    for (int k = 0; k < r.nt; ++k) {
        const OutElem& e = r.to[(size_t) k];
        const int slot = (int) e.slot_idx;
        rendered[(size_t) k] = (slot >= 0) ? (caps[(unsigned) slot] + (int32_t) e.delta) : e.lit;
    }
}

int EditCopy::match(const std::vector<int32_t>& ids, int at, int32_t (&best_caps)[kMaxSlots]) const {
    int best = -1;
    int best_lit_count = -1;
    for (int i = 0; i < used_; ++i) {
        const Rule& r = rules_[(size_t) i];
        if (!r.usable()) continue;
        int32_t caps[kMaxSlots]{};
        if (!match_rule(r, ids, at, caps)) continue;
        const int lit_cnt = r.nf - r.n_slots;
        if (best < 0 || r.nf > rules_[(size_t) best].nf ||
            (r.nf == rules_[(size_t) best].nf && lit_cnt > best_lit_count) ||
            (r.nf == rules_[(size_t) best].nf && lit_cnt == best_lit_count &&
             r.score > rules_[(size_t) best].score)) {
            best = i;
            best_lit_count = lit_cnt;
            best_caps[0] = caps[0];
            best_caps[1] = caps[1];
        }
    }
    return best;
}

bool EditCopy::try_generalize_literal_rule(Rule& r, const int32_t* src_new, const int32_t* out_new, int src_pos) {
    if (r.n_slots > 0) return false;
    int diff_pos[kMaxSlots]{};
    int n_diff = 0;
    for (int k = 0; k < r.nf; ++k) {
        if (r.from[(size_t) k] != src_new[k]) {
            if (n_diff >= kMaxSlots) return false;
            diff_pos[n_diff++] = k;
        }
    }
    if (n_diff == 0 || r.nf - n_diff < 1) return false;

    int32_t old_caps[kMaxSlots]{}, new_caps[kMaxSlots]{};
    for (int s = 0; s < n_diff; ++s) {
        old_caps[s] = r.from[(size_t) diff_pos[s]];
        new_caps[s] = src_new[diff_pos[s]];
    }

    std::array<OutElem, kGap + 1> cand_to{};
    for (int k = 0; k < r.nt; ++k) {
        const int32_t old_y = r.to[(size_t) k].lit;
        const int32_t new_y = out_new[k];
        if (old_y == new_y) {
            cand_to[(size_t) k] = OutElem{old_y, -1, 0};
            continue;
        }
        bool mapped = false;
        for (int s = 0; s < n_diff; ++s) {
            const int64_t d_old = (int64_t) old_y - (int64_t) old_caps[s];
            const int64_t d_new = (int64_t) new_y - (int64_t) new_caps[s];
            if (d_old == d_new && d_old >= -kMaxDelta && d_old <= kMaxDelta) {
                cand_to[(size_t) k] = OutElem{0, (int16_t) s, (int16_t) d_old};
                mapped = true;
                break;
            }
        }
        if (!mapped) return false;
    }

    r.from_slot_id.fill(-1);
    for (int s = 0; s < n_diff; ++s) r.from_slot_id[(size_t) diff_pos[s]] = (int16_t) s;
    r.n_slots = n_diff;
    r.to = cand_to;
    r.score = std::min(7, r.score + 1);
    ++r.n_edit;
    r.miss_run = std::max(0, r.miss_run - 1);
    r.last = src_pos;
    return true;
}

void EditCopy::observe_edit(const std::vector<int32_t>& ids, int ns, int no) {
    if (ns == 0 || no == 0) {
        if (source_ + ns < input_end_ && output_ + no < (int) ids.size()) {
            ++ns;
            ++no;
        } else {
            return;
        }
    }
    if (ns > kGap + 1 || no > kGap + 1) return;

    const int32_t* src_ptr = ids.data() + source_;
    const int32_t* out_ptr = ids.data() + output_;

    for (int i = 0; i < used_; ++i) {
        Rule& r = rules_[(size_t) i];
        if (r.nf != ns) continue;
        int32_t caps[kMaxSlots]{};
        if (!match_rule(r, ids, source_, caps)) continue;
        std::array<int32_t, kGap + 1> rendered{};
        eval_rule_to(r, caps, rendered);
        if (r.nt == no && std::equal(rendered.begin(), rendered.begin() + no, out_ptr)) {
            if (r.last != source_) {
                r.score = std::min(7, r.score + 1);
                ++r.n_edit;
                r.miss_run = std::max(0, r.miss_run - 1);
            }
            r.last = source_;
            return;
        }
        if (r.n_slots == 0 && r.last != source_) {
            r.score = std::max(0, r.score - 1);
        }
    }

    for (int i = 0; i < used_; ++i) {
        Rule& r = rules_[(size_t) i];
        if (r.nf == ns && r.nt == no && r.last != source_) {
            if (try_generalize_literal_rule(r, src_ptr, out_ptr, source_)) return;
        }
    }

    int slot = -1;
    if (used_ < kRuleLimit) {
        slot = used_++;
    } else {
        for (int i = 0; i < used_; ++i) {
            if (!rules_[(size_t) i].usable()) {
                slot = i;
                break;
            }
        }
        if (slot < 0) return;
    }
    Rule& nr = rules_[(size_t) slot];
    nr = Rule{};
    nr.nf = ns;
    nr.nt = no;
    nr.n_slots = 0;
    nr.from_slot_id.fill(-1);
    std::copy_n(src_ptr, ns, nr.from.begin());
    for (int k = 0; k < no; ++k) nr.to[(size_t) k] = OutElem{out_ptr[k], -1, 0};
    nr.score = 1;
    nr.last = source_;
    nr.n_edit = 1;
}

void EditCopy::observe_kept(const std::vector<int32_t>& ids) {
    for (int i = 0; i < used_; ++i) {
        Rule& r = rules_[(size_t) i];
        if (run_ < kAnchor + r.nf || source_ - r.nf < 0) continue;
        int32_t caps[kMaxSlots]{};
        if (match_rule(r, ids, source_ - r.nf, caps)) ++r.n_kept;
    }
}

void EditCopy::advance(const std::vector<int32_t>& ids, int end, int raw_next) {
    if (source_ >= 0) {
        while (source_ < input_end_ && output_ < end) {
            if (ids[(size_t) source_] == ids[(size_t) output_]) {
                ++source_;
                ++output_;
                literal_ = std::min(kAnchor, literal_ + 1);
                ++run_;
                if (used_ > 0) observe_kept(ids);
                continue;
            }
            int ds = -1, dout = -1;
            for (int cost = 1; cost <= kGap * 2 && ds < 0; ++cost) {
                for (int s = std::max(0, cost - kGap); s <= std::min(kGap, cost); ++s) {
                    const int o = cost - s;
                    if (source_ + s + kAnchor > input_end_ || output_ + o + kAnchor > end) continue;
                    if (std::equal(ids.begin() + source_ + s, ids.begin() + source_ + s + kAnchor,
                                   ids.begin() + output_ + o)) {
                        ds = s;
                        dout = o;
                        break;
                    }
                }
            }
            if (ds >= 0) {
                if (literal_ >= kAnchor) observe_edit(ids, ds, dout);
                source_ += ds;
                output_ += dout;
                literal_ = 0;
                run_ = 0;
                continue;
            }
            if (end - output_ < kGap + kAnchor) return;
            source_ = -1;
            break;
        }
        if (source_ >= 0 && source_ < input_end_) return;
    }
    source_ = -1;
    if (end - input_end_ >= kAnchor && raw_next >= kAnchor && raw_next < input_end_) {
        source_ = raw_next;
        output_ = end;
        literal_ = kAnchor;
        run_ = kAnchor;
    }
}

void EditCopy::missed() {
    if (prop_rule_ < 0 || prop_rule_ >= used_) return;
    Rule& r = rules_[(size_t) prop_rule_];
    if (r.miss_src != prop_src_) {
        ++r.miss_run;
        r.miss_src = prop_src_;
        r.last = prop_src_;
    }
    prop_rule_ = -1;
}

void EditCopy::hit() {
    if (prop_rule_ >= 0 && prop_rule_ < used_) rules_[(size_t) prop_rule_].miss_run = 0;
    prop_rule_ = -1;
}

int EditCopy::propose(const std::vector<int32_t>& ids, int end, int limit, std::vector<int32_t>& out) const {
    out.clear();
    prop_rule_ = -1;
    if (source_ < 0 || limit <= 0 ||
        std::none_of(rules_.begin(), rules_.begin() + used_, [](const Rule& r) { return r.usable(); })) {
        return -1;
    }
    int s = source_, o = output_, first_edit = -1;
    std::array<int32_t, kGap + 1> rendered{};
    while (s < input_end_ && (int) out.size() < limit) {
        int32_t caps[kMaxSlots]{};
        const int ri = match(ids, s, caps);
        const Rule* rule = ri >= 0 ? &rules_[(size_t) ri] : nullptr;
        const int32_t* data = nullptr;
        int count = 1;
        if (rule != nullptr) {
            eval_rule_to(*rule, caps, rendered);
            data = rendered.data();
            count = rule->nt;
        } else {
            data = &ids[(size_t) s];
            count = 1;
        }
        for (int j = 0; j < count && (int) out.size() < limit; ++j) {
            if (o < end) {
                if (ids[(size_t) o++] != data[j]) {
                    out.clear();
                    return -1;
                }
            } else {
                if (rule != nullptr && first_edit < 0) {
                    first_edit = (int) out.size();
                    prop_rule_ = ri;
                    prop_src_ = s;
                }
                out.push_back(data[j]);
            }
        }
        s += rule != nullptr ? rule->nf : 1;
    }
    return (o == end) ? first_edit : -1;
}

int EditCopy::usable_rule_count() const {
    return (int) std::count_if(rules_.begin(), rules_.begin() + used_, [](const Rule& r) { return r.usable(); });
}

// ---- CopyEditDrafter ----

bool CopyEditDrafter::copy_index_enabled() noexcept {
    static const bool on = [] {
        const int v = strata::env_auto("COPY_INDEX");
        return v < 0 ? true : v != 0;
    }();
    return on;
}

bool CopyEditDrafter::edit_copy_enabled() noexcept {
    static const bool on = [] {
        const int v = strata::env_auto("EDIT_COPY");
        return v < 0 ? true : v != 0;
    }();
    return on;
}

void CopyEditDrafter::reset(const int32_t* prompt, size_t n_prompt, int max_extra_tokens) {
    ids_.assign(prompt, prompt + n_prompt);
    input_end_ = (int) n_prompt;
    index_.reset((int) n_prompt + std::max(64, max_extra_tokens));
    edit_.reset(input_end_);
    cur_ = -1;
    last_src_ = -1;
    last_src_at_ = -1;
    edit_pause_ = 0;
    edit_p_ = 0.0;
    edit_last_ = false;
    stats_ = Stats{};
}

void CopyEditDrafter::append(const int32_t* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    ids_.insert(ids_.end(), tokens, tokens + n);
}

int CopyEditDrafter::copy_lookup(int frontier, std::vector<int32_t>& chain, int max_k, int& out_src) {
    chain.clear();
    out_src = -1;
    if (!copy_index_enabled() || max_k <= 0 || frontier < CopyIndex::kGram - 1) return 0;
    int p = -1, len = 0;
    if (cur_ > 0 && cur_ <= frontier && ids_[(size_t) (cur_ - 1)] == ids_[(size_t) frontier]) {
        const int q = cur_ - 1;
        int l = 0;
        while (l < 64 && q - l >= 0 && ids_[(size_t) (q - l)] == ids_[(size_t) (frontier - l)]) ++l;
        if (l >= CopyIndex::kGram) {
            p = q;
            len = l;
            ++stats_.cursor_hits;
        }
    }
    if (p < 0) {
        index_.index_upto(ids_.data(), frontier);
        const int after = (last_src_ >= 0 && frontier - last_src_at_ <= 256) ? last_src_ : -1;
        p = index_.find(ids_.data(), frontier, after, 256, 64, &len);
    }
    if (p < 0 || len < CopyIndex::kGram) return 0;
    for (int q = p + 1; q <= frontier && (int) chain.size() < max_k; ++q) chain.push_back(ids_[(size_t) q]);
    if (chain.empty()) return 0;
    out_src = p + 1;
    return std::min(len, 8);
}

CopyEditDrafter::Proposal CopyEditDrafter::propose(int max_k, int wide_cap) {
    Proposal res;
    if (ids_.empty() || max_k <= 0) return res;
    const int frontier = (int) ids_.size() - 1;
    const int cap = std::max(max_k, wide_cap);

    std::vector<int32_t> copy_toks;
    int copy_src = -1;
    const int copy_match = copy_lookup(frontier, copy_toks, cap, copy_src);

    if (edit_copy_enabled()) {
        edit_.advance(ids_, frontier + 1, copy_match >= 6 ? copy_src : -1);
        if (edit_pause_ > 0) {
            --edit_pause_;
        } else {
            std::vector<int32_t> edited;
            const int edit_first = edit_.propose(ids_, frontier + 1, cap, edited);
            if (edit_first >= 0 && !edited.empty()) {
                res.tokens = std::move(edited);
                res.match_len = std::max(copy_match, 6);
                res.first_edit = edit_first;
                res.source_pos = copy_src;
                res.is_edit = true;
                ++stats_.edit_proposals;
                return res;
            }
        }
    }

    if (copy_match > 0 && !copy_toks.empty()) {
        res.tokens = std::move(copy_toks);
        res.match_len = copy_match;
        res.first_edit = -1;
        res.source_pos = copy_src;
        res.is_edit = false;
        ++stats_.copy_proposals;
    }
    return res;
}

void CopyEditDrafter::observe(int accepted, int proposed, const Proposal& prop) {
    (void) proposed;
    if (prop.is_edit) {
        stats_.edit_accepted += accepted;
        const bool took_edit = prop.first_edit >= 0 && accepted > prop.first_edit;
        edit_p_ += ((took_edit ? 1.0 : 0.0) - edit_p_) / 8.0;
        edit_last_ = took_edit;
        if (took_edit) {
            ++stats_.edit_hits;
            edit_.hit();
        } else {
            edit_pause_ = 3;
            if (accepted == prop.first_edit) edit_.missed();
        }
    }
    // Update the copy cursor against what was just appended to ids_ (caller appends emitted tokens before observe).
    const int end = (int) ids_.size();
    const int n_emitted = accepted + 1;
    const int start_emitted = end - n_emitted;
    if (prop.source_pos >= 0 && start_emitted >= 0 && prop.source_pos < end) {
        int k = 0;
        while (k < n_emitted && prop.source_pos + k < end &&
               ids_[(size_t) prop.source_pos + (size_t) k] == ids_[(size_t) start_emitted + (size_t) k]) {
            ++k;
        }
        if (k == n_emitted) {
            cur_ = prop.source_pos + n_emitted;
        } else {
            cur_ = -1;
            last_src_ = prop.source_pos + k;
            last_src_at_ = start_emitted + k;
        }
    } else {
        cur_ = -1;
    }
}

}  // namespace strata::spec
