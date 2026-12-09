// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/program/phase_sampling.hpp - 3-phase token state machine (Thinking / Answer / Tool + Grammar clamp)
// and verify-window boundary cutoff shared by both engines (generate.cpp and plain_generate.cpp / PlainModel).
#pragma once

#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::program {

enum class SamplingPhase : uint8_t {
    Answer = 0,
    Think = 1,
    Tool = 2,
};

/// Parses a comma-separated list of non-negative token IDs (e.g. "248068,248069"; "" clears `out`).
inline bool parse_phase_ids_csv(const char* v, std::vector<int32_t>& out) {
    out.clear();
    if (v == nullptr || *v == '\0') return true;
    for (const char* q = v; *q != '\0';) {
        char* qe = nullptr;
        const long id = std::strtol(q, &qe, 10);
        if (qe == q || id < 0 || id > INT32_MAX || (*qe != ',' && *qe != '\0')) {
            out.clear();
            return false;
        }
        if (std::find(out.begin(), out.end(), (int32_t) id) == out.end()) out.push_back((int32_t) id);
        q = *qe == ',' ? qe + 1 : qe;
    }
    return true;
}

struct PhaseSampling {
    float think_temperature = -1.0f;       ///< >= 0: temperature in SamplingPhase::Think (< 0: inherit base)
    float think_top_p = -1.0f;             ///< > 0: top_p in SamplingPhase::Think (<= 0: inherit base)
    float think_penalty_present = -1.0f;   ///< >= 0: presence penalty in SamplingPhase::Think (< 0: inherit base)
    float tool_temperature = -1.0f;        ///< >= 0: temperature in Tool or grammar.active() (< 0: 0.25 * base when active)
    std::vector<int32_t> phase_think_ids;
    std::vector<int32_t> phase_ans_ids;
    std::vector<int32_t> phase_tool_ids;
    std::vector<int32_t> phase_end_ids;

    bool has_triggers() const noexcept {
        return !phase_think_ids.empty() || !phase_ans_ids.empty() ||
               !phase_tool_ids.empty() || !phase_end_ids.empty();
    }

    bool has_overrides() const noexcept {
        return think_temperature >= 0.0f || think_top_p > 0.0f ||
               think_penalty_present >= 0.0f || tool_temperature >= 0.0f;
    }

    bool active() const noexcept { return has_triggers() || has_overrides(); }
};

inline bool phase_id_in(const std::vector<int32_t>& ids, int32_t tok) noexcept {
    return std::find(ids.begin(), ids.end(), tok) != ids.end();
}

inline SamplingPhase step_phase(const PhaseSampling& ps, SamplingPhase cur, int32_t tok) noexcept {
    if (!ps.has_triggers()) return cur;
    if (phase_id_in(ps.phase_think_ids, tok)) return SamplingPhase::Think;
    if (phase_id_in(ps.phase_ans_ids, tok)) return SamplingPhase::Answer;
    if (phase_id_in(ps.phase_tool_ids, tok)) return SamplingPhase::Tool;
    if (phase_id_in(ps.phase_end_ids, tok)) return SamplingPhase::Answer;
    return cur;
}

template <typename Tok>
inline SamplingPhase phase_after_tokens(const PhaseSampling& ps, const Tok* tokens, size_t n,
                                        SamplingPhase init = SamplingPhase::Answer) noexcept {
    if (!ps.has_triggers() || tokens == nullptr) return init;
    SamplingPhase p = init;
    for (size_t i = 0; i < n; ++i) p = step_phase(ps, p, (int32_t) tokens[i]);
    return p;
}

/// Largest penalty window needed across all reachable phases of a request so history buffers are always staged
/// before entering a penalised phase (such as Think-only presence_penalty).
inline int max_phase_penalty_last_n(const strata::kernels::SamplerParams& base, const PhaseSampling& ps) noexcept {
    if (base.greedy || base.temperature <= 0.0f) return 0;
    const bool base_pen = base.penalty_repeat != 1.0f || base.penalty_freq != 0.0f || base.penalty_present != 0.0f;
    int max_n = (base_pen && base.penalty_last_n > 0) ? base.penalty_last_n : 0;
    if (ps.think_penalty_present > 0.0f) {
        const int think_n = base.penalty_last_n > 0 ? base.penalty_last_n : 64;
        max_n = std::max(max_n, think_n);
    }
    return max_n;
}

/// Effective SamplerParams for `phase` and `grammar_active`.  Greedy requests and requests with neither phase
/// configuration nor EDT return `base` unchanged so existing runs remain bit-identical.
inline strata::kernels::SamplerParams resolve_phase_sampling(const strata::kernels::SamplerParams& base,
                                                             const PhaseSampling& ps, SamplingPhase phase,
                                                             bool grammar_active, int staged_hist_n = -1) noexcept {
    if (base.greedy || base.temperature <= 0.0f || (!ps.active() && !base.edt)) return base;
    strata::kernels::SamplerParams sp = base;
    if (grammar_active || (ps.active() && phase == SamplingPhase::Tool)) {
        const float target = ps.tool_temperature >= 0.0f ? ps.tool_temperature : (0.25f * base.temperature);
        sp.temperature = std::min(target, base.temperature);
        sp.greedy = sp.temperature <= 0.0f;
        sp.edt = false;
    } else if (ps.active() && phase == SamplingPhase::Think) {
        if (ps.think_temperature >= 0.0f) {
            sp.temperature = ps.think_temperature;
            sp.greedy = sp.temperature <= 0.0f;
        }
        if (ps.think_top_p > 0.0f) sp.top_p = ps.think_top_p;
        if (ps.think_penalty_present >= 0.0f) {
            sp.penalty_present = ps.think_penalty_present;
            if (sp.penalty_present > 0.0f && sp.penalty_last_n <= 0) sp.penalty_last_n = 64;
        }
        sp.edt = false;
    }
    const bool has_pen = sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f;
    if (!has_pen || staged_hist_n == 0 || sp.greedy) sp.penalty_last_n = 0;
    else if (staged_hist_n > 0 && sp.penalty_last_n > staged_hist_n) sp.penalty_last_n = staged_hist_n;
    return sp;
}

inline bool same_phase_sampling(const strata::kernels::SamplerParams& a,
                                const strata::kernels::SamplerParams& b) noexcept {
    return a.greedy == b.greedy && a.temperature == b.temperature && a.top_p == b.top_p && a.top_k == b.top_k &&
           a.min_p == b.min_p && a.penalty_last_n == b.penalty_last_n && a.penalty_repeat == b.penalty_repeat &&
           a.penalty_freq == b.penalty_freq && a.penalty_present == b.penalty_present && a.edt == b.edt &&
           a.edt_min == b.edt_min && a.edt_max == b.edt_max && a.edt_kref == b.edt_kref;
}

struct WindowPhaseCut {
    int T = 1;
    bool split_bonus = false;
    SamplingPhase bonus_phase = SamplingPhase::Answer;
};

/// Truncates a speculative verify window [0..T) (`window[0]` already reflected in `cur_phase`, `window[1..T-1]`
/// proposed drafts) at the first draft `i` (`1 <= i < T`) that transitions out of `cur_phase`: keeps draft `i` in the
/// acceptance check (`T = i + 1`) so rejection sampling is unconditioned, and flags row `i` (the bonus token after
/// `window[i]`) to sample under `bonus_phase`.
inline WindowPhaseCut cut_window_at_phase(const PhaseSampling& ps, SamplingPhase cur_phase, const int32_t* window,
                                          int T) noexcept {
    WindowPhaseCut res{T, false, cur_phase};
    if (!ps.active() || !ps.has_triggers() || window == nullptr || T <= 1) return res;
    for (int i = 1; i < T; ++i) {
        const SamplingPhase next_p = step_phase(ps, cur_phase, window[i]);
        if (next_p != cur_phase) {
            res.T = i + 1;
            res.split_bonus = true;
            res.bonus_phase = next_p;
            return res;
        }
    }
    return res;
}

}  // namespace strata::program
