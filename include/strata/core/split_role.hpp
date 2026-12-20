// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/split_role.hpp - the second GPU's role in --layer-split auto: a stage of the split, a helper
// expert cache (RemoteExperts, as --expert-cache-device1) beside the first GPU alone, or no role at all.  The window
// prediction and the choice are one part both engines call (generate.cpp's Qwen3.8-Flash-Next and plain_model.cpp's
// other models), so the two cannot come to choose differently from the same measurements.  The prediction prices a
// decode window only, not the prompt: the choice keeps the margin (XESTRATA_SPLIT_GAIN_PCT) for that error.
// The prediction and the choice are pure (header-only, CPU, split_role_test.cpp); only probe_helper_layer_ms touches
// the GPU (split_role.cpp).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// Paired helper fixed-cost probe result from a single trial sequence (v5 §4.1):
/// `submit_ms` = median(t1 - t0) and `exec_after_submit_ms` = median(t2 - t1) over 16 valid pairs after warm-up.
struct HelperLayerProbe {
    double submit_ms = -1.0;
    double exec_after_submit_ms = -1.0;
    bool ok() const noexcept {
        return std::isfinite(submit_ms) && submit_ms >= 0.0 && std::isfinite(exec_after_submit_ms) &&
               exec_after_submit_ms >= 0.0;
    }
};

/// Measure paired (submit_ms, exec_after_submit_ms) on the current device (OnDevice set by caller).
HelperLayerProbe probe_helper_layer_paired();

/// A helper GPU's fixed cost a layer (RemoteExperts::begin and finish): a small upload and three small commands on one
/// of its streams, then polled until done, the median of 16 after one warm-up.  `submit_ms`: the host's part, the
/// submissions, which come before the CPU pool's work; the return: launch to done.  -1 where it could not run.  Runs
/// on the current device (the caller sets it with OnDevice).
double probe_helper_layer_ms(double& submit_ms);

/// The helper expert cache's predicted decode window: the first GPU's cache takes the profile's hottest pairs as it
/// does alone, the helper the next ones that fit its free memory; in a layer the GPU's, the CPU's and the helper's
/// shares overlap (the largest counts), and the helper's pays a round trip over its link.  `mass` empty: every pair
/// counts the same.  Only the prediction, no choice and no side effect.
struct HelperCacheInputs {
    int64_t layers = 0;
    std::vector<std::pair<int32_t, int32_t>> profile;   ///< (layer, expert), hottest first
    std::vector<double> mass;                         ///< each pair's routed weight (empty: equal)
    std::function<int64_t(int64_t, int64_t)> cost;    ///< a (layer, expert) pair's bytes in the cache
    std::function<double(int64_t)> blob_bytes;        ///< the bytes a routed expert reads, by its layer
    int64_t cap0 = 0;                                 ///< the first GPU's room for experts alone (bytes)
    int64_t caph = 0;                                 ///< the helper's room for experts (bytes)
    double bw0 = 0, bwh = 0;                          ///< the two GPUs' read bandwidths (bytes/ms)
    double cpu_bw = 0;                                ///< the CPU experts' RAM read bandwidth (bytes/ms)
    double link_scale0 = 1;                           ///< the first GPU's miss cost scale (its link)
    double rows = 0;                                  ///< the window's rows (the average verify window)
    double experts_per_row = 0;                       ///< the experts a row routes to
    double dense_layer = 0;                           ///< a layer's dense bytes
    double tail_keep = 1;                             ///< the route tail skip's share of the misses kept
    double head_bytes = 0;
    double rt = 0;                                    ///< the helper's round trip a layer it computes in (ms)
    double submit_ms = 0;                             ///< the host's submissions of that round trip (ms)
    bool drafts = false;
};
struct HelperCachePrediction {
    double ms = 0;            ///< the predicted decode window
    int64_t held = 0;         ///< the experts the helper takes
    double kept_mass = 0;     ///< the share of the routed mass on the two GPUs (0..1)
};
inline HelperCachePrediction predict_helper_cache(const HelperCacheInputs& in) {
    HelperCachePrediction out;
    const int64_t L = in.layers;
    std::vector<double> held0_l((size_t) L, 0.0), heldh_l((size_t) L, 0.0), layer_mass((size_t) L, 0.0);
    for (size_t r = 0; r < in.profile.size(); ++r)
        layer_mass[(size_t) in.profile[r].first] += in.mass.empty() ? 1.0 : in.mass[r];
    // the first GPU's cache takes the hottest pairs until it is full, then the helper's until it is
    int64_t u0 = 0, uh = 0;
    bool full0 = false;
    for (size_t r = 0; r < in.profile.size(); ++r) {
        const int64_t l = in.profile[r].first;
        const double m = in.mass.empty() ? 1.0 : in.mass[r];
        const int64_t c = in.cost(l, in.profile[r].second);
        if (!full0) {
            if (u0 + c <= in.cap0) {
                u0 += c;
                held0_l[(size_t) l] += m;
                continue;
            }
            full0 = true;
        }
        if (uh + c > in.caph) break;
        uh += c;
        heldh_l[(size_t) l] += m;
        ++out.held;
    }
    double ms = 0, kept = 0, all = 0;
    for (int64_t l = 0; l < L; ++l) {
        const double lm = layer_mass[(size_t) l];
        const double hit0 = lm > 0 ? held0_l[(size_t) l] / lm : 1.0;
        const double hith = lm > 0 ? heldh_l[(size_t) l] / lm : 0.0;
        const double experts = in.experts_per_row * in.rows * in.blob_bytes(l);
        const double gpu = experts * hit0 / in.bw0;
        const double cpu = experts * std::max(0.0, 1.0 - hit0 - hith) * in.tail_keep / in.cpu_bw * in.link_scale0;
        const double help = hith > 0 ? experts * hith / in.bwh + in.rt : 0.0;
        ms += in.dense_layer / in.bw0 + (hith > 0 ? in.submit_ms : 0.0) + std::max({gpu, cpu, help});
        kept += held0_l[(size_t) l] + heldh_l[(size_t) l];
        all += lm;
    }
    ms += (in.head_bytes + (in.drafts ? (in.rows - 1.0) * in.dense_layer : 0.0)) / in.bw0;
    out.ms = ms;
    out.kept_mass = all > 0 ? kept / all : 0.0;
    return out;
}

/// Placement-independent Prefill composition coefficients for J(mode) when prefill_lambda > 0 (v5 §4.1, §4.2).
struct PrefillCostCoeffs {
    bool valid = false;
    double dense_ms_per_tok = 0.0;       ///< per-layer dense prefill time per token (ms)
    double moe_gpu_ms_per_tok = 0.0;     ///< per-layer GPU-resident MoE prefill time per token (ms)
    double moe_cpu_ovf_ms_per_tok = 0.0; ///< per-layer CPU-overflow MoE prefill time per token (ms)
    double slab_h2d_bytes_per_ms = 0.0;  ///< per-layer PCIe slab H2D bandwidth (bytes/ms)
    double handoff_bytes_per_ms = 0.0;   ///< stage boundary chunk/super-chunk handoff bandwidth (bytes/ms)
};

/// New dimensional cost model inputs for J(mode) (v5 §4.2).
/// Legacy compatibility branch (`balance_mass == false && prefill_lambda == 0.0`) remains frozen in
/// `predict_helper_cache` above.
struct NewModeCostInputs {
    int64_t layers = 0;
    double rows = 1.0;
    double bw0 = 0.0;                   ///< primary GPU read bandwidth (bytes/ms)
    double bwh = 0.0;                   ///< helper GPU read bandwidth (bytes/ms)
    double cpu_bw = 0.0;                ///< CPU expert read bandwidth (bytes/ms)
    double bw_last = 0.0;               ///< last-stage bandwidth for head (bytes/ms; <=0 falls back to bw0)
    double bw_drafter = 0.0;            ///< drafter-stage bandwidth (bytes/ms; <=0 falls back to bw_last)
    double link_scale0 = 1.0;
    double tail_keep = 1.0;
    double submit_ms = 0.0;             ///< per-active-helper-layer host submit time (ms)
    double fixed_ex_submit_ms = 0.0;    ///< per-active-helper-layer fixed exec_after_submit (ms)
    double codec_and_reduce_ms = 0.0;   ///< per-active-helper-layer conversion + reduction kernel time (ms)
    double head_bytes = 0.0;
    double draft_dense_equiv_bytes = 0.0; ///< includes MTP routed expert bytes when MTP layer is MoE
    bool drafts = false;
    double stage_handoff_ms = 0.0;      ///< sum of boundary stage_ms across sequential window

    // Per-layer vectors [layers]
    std::vector<double> dense_l_bytes;
    std::vector<double> k_l;
    std::vector<double> blob_bytes_l;
    std::vector<double> hit0_l;
    std::vector<double> hith_l;
    std::vector<int64_t> helper_count_l;
    std::vector<double> var_xfer_ms_l;  ///< variable payload bytes_i/bw_i per active helper layer

    // Optional TTFT coupling (prefill_lambda == 0 disables TTFT computation completely).
    double prefill_lambda = 0.0;
    double prompt_tokens = 0.0;
    double gen_tokens = 0.0;
    double accept_per_win = 0.0;
    double ttft_ms = 0.0;               ///< synthesized from PrefillCostCoeffs when prefill_lambda > 0
};

struct NewModeCostResult {
    bool valid = false;
    double t_decode_win = 0.0;
    double j_total = 0.0;
    std::string reject_reason;
};

inline NewModeCostResult evaluate_new_mode_cost(const NewModeCostInputs& in) {
    NewModeCostResult out;
    auto fail = [&](std::string r) {
        out.valid = false;
        out.reject_reason = std::move(r);
        return out;
    };
    if (in.layers <= 0 || !std::isfinite(in.rows) || in.rows <= 0.0 || !std::isfinite(in.bw0) || in.bw0 <= 0.0 ||
        !std::isfinite(in.cpu_bw) || in.cpu_bw <= 0.0 || !std::isfinite(in.link_scale0) || in.link_scale0 <= 0.0 ||
        !std::isfinite(in.tail_keep) || in.tail_keep < 0.0 || in.tail_keep > 1.0 ||
        !std::isfinite(in.submit_ms) || in.submit_ms < 0.0 || !std::isfinite(in.fixed_ex_submit_ms) ||
        in.fixed_ex_submit_ms < 0.0 || !std::isfinite(in.codec_and_reduce_ms) || in.codec_and_reduce_ms < 0.0 ||
        !std::isfinite(in.stage_handoff_ms) || in.stage_handoff_ms < 0.0 || !std::isfinite(in.prefill_lambda) ||
        in.prefill_lambda < 0.0) {
        return fail("invalid or non-finite scalar cost input");
    }
    const size_t L = (size_t) in.layers;
    if (in.dense_l_bytes.size() != L || in.k_l.size() != L || in.blob_bytes_l.size() != L || in.hit0_l.size() != L ||
        in.hith_l.size() != L || in.helper_count_l.size() != L) {
        return fail("per-layer cost vector size mismatch");
    }
    double sum_layers = 0.0;
    for (size_t l = 0; l < L; ++l) {
        const double dl = in.dense_l_bytes[l];
        const double kl = in.k_l[l];
        const double bl = in.blob_bytes_l[l];
        const double h0 = in.hit0_l[l];
        const double hh = in.hith_l[l];
        const int64_t hc = in.helper_count_l[l];
        if (!std::isfinite(dl) || dl < 0.0 || !std::isfinite(kl) || kl < 0.0 || !std::isfinite(bl) || bl < 0.0 ||
            !std::isfinite(h0) || h0 < 0.0 || !std::isfinite(hh) || hh < 0.0) {
            return fail("non-finite per-layer input");
        }
        const double e_l = (kl > 0.0) ? (in.rows * kl * bl) : 0.0;
        const double primary = e_l * h0 / in.bw0;
        const double cpu = e_l * std::max(0.0, 1.0 - h0 - hh) * in.tail_keep / in.cpu_bw * in.link_scale0;
        double helper = 0.0;
        if (hc > 0) {
            if (!std::isfinite(in.bwh) || in.bwh <= 0.0) return fail("invalid helper bandwidth");
            const double vx = (in.var_xfer_ms_l.size() == L) ? in.var_xfer_ms_l[l] : 0.0;
            if (!std::isfinite(vx) || vx < 0.0) return fail("invalid helper variable xfer time");
            const double helper_compute = e_l * hh / in.bwh + in.codec_and_reduce_ms;
            helper = helper_compute + in.fixed_ex_submit_ms + vx;
        }
        sum_layers += dl / in.bw0 + (hc > 0 ? in.submit_ms : 0.0) + std::max({primary, cpu, helper});
    }
    const double bw_last = (std::isfinite(in.bw_last) && in.bw_last > 0.0) ? in.bw_last : in.bw0;
    const double bw_dr = (std::isfinite(in.bw_drafter) && in.bw_drafter > 0.0) ? in.bw_drafter : bw_last;
    const double head_ms = (in.head_bytes > 0.0) ? (in.head_bytes / bw_last) : 0.0;
    const double draft_ms =
        (in.drafts && in.rows > 1.0 && in.draft_dense_equiv_bytes > 0.0)
            ? ((in.rows - 1.0) * in.draft_dense_equiv_bytes / bw_dr)
            : 0.0;
    out.t_decode_win = sum_layers + in.stage_handoff_ms + head_ms + draft_ms;
    out.j_total = out.t_decode_win;
    if (in.prefill_lambda > 0.0) {
        if (!std::isfinite(in.prompt_tokens) || in.prompt_tokens <= 0.0 || !std::isfinite(in.gen_tokens) ||
            in.gen_tokens <= 0.0 || !std::isfinite(in.accept_per_win) || in.accept_per_win <= 0.0 ||
            in.accept_per_win > in.rows || !std::isfinite(in.ttft_ms) || in.ttft_ms < 0.0) {
            return fail("prefill_lambda > 0 requires valid P_prompt, G_gen, A_win <= rows, and synthesized TTFT");
        }
        const double w_turn = in.gen_tokens / in.accept_per_win;
        out.j_total = out.t_decode_win + in.prefill_lambda * in.ttft_ms / w_turn;
    }
    if (!std::isfinite(out.j_total)) return fail("non-finite J(mode)");
    out.valid = true;
    return out;
}

/// `--split-roles` mode (v5 §4.3): `any`, `helper`, or `auto-elastic`.
enum class SplitRolesMode : uint8_t {
    Any = 0,
    Helper = 1,
    AutoElastic = 2,
};

inline bool parse_split_roles_mode(const std::string& v, SplitRolesMode& out) noexcept {
    if (v == "any") {
        out = SplitRolesMode::Any;
        return true;
    }
    if (v == "helper") {
        out = SplitRolesMode::Helper;
        return true;
    }
    if (v == "auto-elastic") {
        out = SplitRolesMode::AutoElastic;
        return true;
    }
    return false;
}

/// The role --layer-split auto gives the second GPU, from the three predicted windows and the margins.
/// Implements the complete 8-row truth table (v5 §4.3: rows 1, 2, 3, 4, 5, 5b, 6, 7) while remaining
/// 100% source- and behavior-compatible with all 14 asserts of `split_role_test.cpp`.
enum class SplitRole { Split, Helper, Alone, SkipIfFits, Error };
struct SplitRoleInputs {
    double alone_ms = 0;      ///< the first GPU alone's predicted window (J_A)
    double split_ms = 0;      ///< the split's predicted window (J_S)
    double helper_ms = 0;     ///< the helper cache's predicted window (J_H)
    bool alone_holds_all = false;   ///< the first GPU alone holds every profiled pair
    int64_t helper_held = 0;        ///< the experts the helper would take
    double gain = 0.05;             ///< the margin a role must beat the next choice by (XESTRATA_SPLIT_GAIN_PCT)
    double helper_gain = 0.05;      ///< the helper's own margin against the split (XESTRATA_SPLIT_HELPER_GAIN_PCT)
    bool roles_helper = false;      ///< legacy compat: --split-roles helper (normalized into SplitRolesMode::Helper)
    bool skip_if_fits = false;      ///< --split-skip-if-fits
    bool helper_eligible = false;   ///< two GPUs, eligible engine/pool, no pipeline windows, no batch slots
    std::string role;               ///< XESTRATA_SPLIT_ROLE ("", "split", "helper")

    // v5 §4.3 extensions (defaults preserve full backward compatibility with split_role_test.cpp).
    SplitRolesMode roles_mode = SplitRolesMode::Any;
    bool roles_explicit = false;    ///< true for explicit user CLI; false for implicit server-added auto-elastic
    bool feasible_alone = true;     ///< combined with alone_ms < 1e29
    bool feasible_split = true;     ///< combined with split_ms < 1e29
    bool has_invalid_input = false;
};
struct SplitRoleChoice {
    SplitRole role = SplitRole::Split;
    double ms = 0;            ///< best non-Alone contender's J_b (or J_A when no contender; -1 for SkipIfFits)
    bool helper_chosen = false;   ///< whether Helper was the contender b (before Alone comparison)
    bool has_contender = false;   ///< true when a non-Alone contender b existed (distinguishes J_A from J_b)
    double J_selected = 0;        ///< J of the actually selected role
    int truth_row = 0;            ///< 1..7 (52 = row 5b)
    std::string error_reason;
};
inline SplitRoleChoice choose_split_role(const SplitRoleInputs& in) {
    SplitRoleChoice out;
    auto make_err = [&](int row, std::string reason) -> SplitRoleChoice {
        out.role = SplitRole::Error;
        out.ms = 0.0;
        out.helper_chosen = false;
        out.has_contender = false;
        out.J_selected = 0.0;
        out.truth_row = row;
        out.error_reason = std::move(reason);
        return out;
    };

    // Normalize legacy `roles_helper` into SplitRolesMode while preserving origin bit (v5 §4.3).
    SplitRolesMode mode = in.roles_mode;
    bool explicit_restrict = in.roles_explicit;
    if (mode == SplitRolesMode::Any && in.roles_helper) {
        mode = SplitRolesMode::Helper;
        explicit_restrict = true;
    }

    // Row 1: invalid inputs or explicit contradictions (implicit server auto-elastic yields to explicit role force).
    if (in.has_invalid_input) return make_err(1, "invalid role selector input");
    if (!std::isfinite(in.gain) || in.gain < 0.0 || in.gain >= 1.0 || !std::isfinite(in.helper_gain) ||
        in.helper_gain < 0.0 || in.helper_gain >= 1.0) {
        return make_err(1, "gain/helper_gain must be finite and in [0, 1)");
    }
    if (!in.role.empty() && in.role != "split" && in.role != "helper") {
        return make_err(1, "XESTRATA_SPLIT_ROLE must be empty, 'split', or 'helper'");
    }
    if (in.role == "split" && explicit_restrict && mode != SplitRolesMode::Any) {
        return make_err(1, "XESTRATA_SPLIT_ROLE=split contradicts explicit --split-roles restriction");
    }

    const bool A = in.feasible_alone && std::isfinite(in.alone_ms) && in.alone_ms < 1e29;
    const bool S = in.feasible_split && std::isfinite(in.split_ms) && in.split_ms < 1e29;
    const bool H = A && in.helper_eligible && in.helper_held > 0 && std::isfinite(in.helper_ms) && in.helper_ms < 1e29;

    auto force_split = [&](int row) -> SplitRoleChoice {
        if (!S) return make_err(row, "split role is infeasible");
        out.role = SplitRole::Split;
        out.helper_chosen = false;
        out.has_contender = true;
        out.ms = in.split_ms;
        out.J_selected = in.split_ms;
        out.truth_row = row;
        return out;
    };
    auto force_helper = [&](int row) -> SplitRoleChoice {
        if (!H) return make_err(row, "helper role is infeasible");
        out.role = SplitRole::Helper;
        out.helper_chosen = true;
        out.has_contender = true;
        out.ms = in.helper_ms;
        out.J_selected = in.helper_ms;
        out.truth_row = row;
        return out;
    };
    auto eval_F = [&](int row, bool allow_H, bool allow_S) -> SplitRoleChoice {
        const bool cand_H = allow_H && H;
        const bool cand_S = allow_S && S;
        out.truth_row = row;
        if (!cand_H && !cand_S) {
            out.role = SplitRole::Alone;
            out.helper_chosen = false;
            out.has_contender = false;
            out.ms = in.alone_ms;
            out.J_selected = in.alone_ms;
            return out;
        }
        SplitRole b = SplitRole::Split;
        double jb = in.split_ms;
        if (cand_H && cand_S) {
            if (in.helper_ms < in.split_ms * (1.0 - in.helper_gain)) {
                b = SplitRole::Helper;
                jb = in.helper_ms;
            } else {
                b = SplitRole::Split;
                jb = in.split_ms;
            }
        } else if (cand_H) {
            b = SplitRole::Helper;
            jb = in.helper_ms;
        } else {
            b = SplitRole::Split;
            jb = in.split_ms;
        }
        const bool h_flag = (b == SplitRole::Helper);
        out.helper_chosen = h_flag;
        out.has_contender = true;
        out.ms = jb;
        if (jb < in.alone_ms * (1.0 - in.gain)) {
            out.role = b;
            out.J_selected = jb;
        } else {
            out.role = SplitRole::Alone;
            out.J_selected = in.alone_ms;
        }
        return out;
    };

    // Row 2: explicit split force (takes precedence over implicit server auto-elastic).
    if (in.role == "split") return force_split(2);
    // Row 3: explicit helper force.
    if (in.role == "helper") return force_helper(3);

    const bool skip = A && in.skip_if_fits && in.alone_holds_all;
    auto make_skip = [&](int row) -> SplitRoleChoice {
        out.role = SplitRole::SkipIfFits;
        out.helper_chosen = false;
        out.has_contender = false;
        out.ms = -1.0;
        out.J_selected = in.alone_ms;
        out.truth_row = row;
        return out;
    };

    // Row 4: no force, helper restriction.
    if (mode == SplitRolesMode::Helper) {
        if (!A) return make_err(4, "alone is infeasible under --split-roles helper");
        if (skip) return make_skip(4);
        return eval_F(4, /*allow_H=*/true, /*allow_S=*/false);
    }
    // Row 5 & Row 5b: no force, auto-elastic.
    if (mode == SplitRolesMode::AutoElastic) {
        if (A) {
            if (skip) return make_skip(5);
            return eval_F(5, /*allow_H=*/true, /*allow_S=*/false);
        }
        return force_split(52);
    }
    // Row 6 & Row 7: no force, any.
    if (A) {
        if (skip) return make_skip(6);
        return eval_F(6, /*allow_H=*/true, /*allow_S=*/true);
    }
    return force_split(7);
}

// ================================ v2 Execution Plan Selector (§2.2–§2.4) ================================
// Isolated from `choose_split_role` above so all 14 checks in `split_role_test.cpp` remain untouched (m01, G1).
// Pure header-only C++20 (zero SYCL / strata_core ODR dependencies).

enum class Origin : uint8_t {
    Absent = 0,
    Implicit = 1,
    Explicit = 2,
    Legacy = 3,
};

enum class SkipIfFitsMode : uint8_t {
    Force = 0,
    Auto = 1,
    Off = 2,
};

enum class ExecutionMode : uint8_t {
    Alone = 0,
    Helper = 1,
    SplitSerial = 2,
    SplitPrefill = 3,
    SplitPipe2 = 4,
    Tp = 5,
    Error = 6,
};

inline const char* execution_mode_name(ExecutionMode m) noexcept {
    switch (m) {
        case ExecutionMode::Alone: return "alone";
        case ExecutionMode::Helper: return "helper";
        case ExecutionMode::SplitSerial: return "split_serial";
        case ExecutionMode::SplitPrefill: return "split_prefill";
        case ExecutionMode::SplitPipe2: return "split_pipe2";
        case ExecutionMode::Tp: return "tp";
        case ExecutionMode::Error: return "error";
    }
    return "error";
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

/// Per-GPU and host peak-memory feasibility record (v2 §2.2, B02).
struct DeviceMemoryBudget {
    uint64_t fresh_free_bytes = 0;
    uint64_t limit_rem_bytes = UINT64_MAX;
    uint64_t ledger_room_bytes = UINT64_MAX;
    uint64_t reserved_margin_bytes = UINT64_MAX;
    uint64_t unreflected_reserve_bytes = 0;
    uint64_t additional_peak_bytes = 0;
    bool free_known = false;
};

struct CandidateBudget {
    std::vector<DeviceMemoryBudget> gpus;
    uint64_t host_free_bytes = 0;
    uint64_t host_additional_peak_bytes = 0;
    bool host_known = false;
};

inline bool evaluate_budget_feasible(const CandidateBudget& b, std::string& reject_reason) {
    if (b.gpus.empty()) {
        reject_reason = "no devices in candidate budget";
        return false;
    }
    for (size_t i = 0; i < b.gpus.size(); ++i) {
        const auto& g = b.gpus[i];
        if (!g.free_known) {
            reject_reason = "device free VRAM unknown";
            return false;
        }
        uint64_t avail = std::min({g.fresh_free_bytes, g.limit_rem_bytes, g.ledger_room_bytes, g.reserved_margin_bytes});
        if (g.unreflected_reserve_bytes >= avail) {
            reject_reason = "device VRAM reserve exceeds available headroom";
            return false;
        }
        avail -= g.unreflected_reserve_bytes;
        if (g.additional_peak_bytes > avail) {
            reject_reason = "device additional peak exceeds available VRAM";
            return false;
        }
    }
    if (b.host_known && b.host_additional_peak_bytes > b.host_free_bytes) {
        reject_reason = "host additional peak exceeds available RAM";
        return false;
    }
    return true;
}

/// Prefill chunk-pipeline DAG timing (v2 §2.3, M05): exact C = ceil(P / b), P == 0 -> 0,
/// models tail chunk rows and stage-to-stage + shared-link serialization dependencies.
struct PrefillDagInputs {
    int64_t prompt_rows = 0;
    int64_t chunk_rows = 512;
    std::vector<double> stage_ms_per_row;      ///< per-stage compute ms per prompt row
    std::vector<double> stage_fixed_chunk_ms;  ///< optional per-stage fixed cost per chunk
    std::vector<double> edge_ms_per_row;       ///< [S-1] transfer ms per row across stage boundary
    std::vector<double> edge_fixed_chunk_ms;   ///< [S-1] fixed per-chunk handoff overhead
    bool share_host_link = false;              ///< serialize transfers across shared PCIe/host path
    double tail_checkpoint_ms = 0.0;
};

inline bool evaluate_prefill_dag_ms(const PrefillDagInputs& in, double& out_tprompt_ms) {
    out_tprompt_ms = 0.0;
    if (in.prompt_rows < 0 || in.chunk_rows <= 0 || in.stage_ms_per_row.empty()) return false;
    if (in.prompt_rows == 0) {
        out_tprompt_ms = 0.0;
        return true;
    }
    const size_t S = in.stage_ms_per_row.size();
    if (S > 1 && in.edge_ms_per_row.size() != S - 1) return false;
    for (double v : in.stage_ms_per_row) {
        if (!std::isfinite(v) || v < 0.0) return false;
    }
    for (double v : in.edge_ms_per_row) {
        if (!std::isfinite(v) || v < 0.0) return false;
    }
    const int64_t C = in.prompt_rows / in.chunk_rows + (in.prompt_rows % in.chunk_rows != 0 ? 1 : 0);
    std::vector<double> stage_free(S, 0.0);
    std::vector<double> edge_free(S > 1 ? S - 1 : 0, 0.0);
    double shared_link_free = 0.0;
    double last_exit = 0.0;
    for (int64_t c = 0; c < C; ++c) {
        const int64_t rows = std::min<int64_t>(in.chunk_rows, in.prompt_rows - c * in.chunk_rows);
        double cur_ready = 0.0;
        for (size_t s = 0; s < S; ++s) {
            const double s_fix = (s < in.stage_fixed_chunk_ms.size()) ? in.stage_fixed_chunk_ms[s] : 0.0;
            const double s_dur = s_fix + in.stage_ms_per_row[s] * static_cast<double>(rows);
            const double s_start = std::max(cur_ready, stage_free[s]);
            const double s_end = s_start + s_dur;
            stage_free[s] = s_end;
            cur_ready = s_end;
            if (s + 1 < S) {
                const double e_fix = (s < in.edge_fixed_chunk_ms.size()) ? in.edge_fixed_chunk_ms[s] : 0.0;
                const double e_dur = e_fix + in.edge_ms_per_row[s] * static_cast<double>(rows);
                double e_start = std::max(cur_ready, edge_free[s]);
                if (in.share_host_link) e_start = std::max(e_start, shared_link_free);
                const double e_end = e_start + e_dur;
                edge_free[s] = e_end;
                if (in.share_host_link) shared_link_free = e_end;
                cur_ready = e_end;
            }
        }
        last_exit = cur_ready;
    }
    const double total = last_exit + std::max(0.0, in.tail_checkpoint_ms);
    if (!std::isfinite(total) || total < 0.0) return false;
    out_tprompt_ms = total;
    return true;
}

/// Token-normalized SplitPipe2 cost (v2 §2.3, M04): avoids fixed 0.20 guess and compares per committed token.
struct Pipe2CostInputs {
    double front_stage_ms = 0.0;
    double back_stage_ms = 0.0;
    double non_overlapped_handoff_ms = 0.0;
    double non_overlapped_draft_commit_ms = 0.0;
    double miss_extra_ms = 0.0;
    double miss_rate = -1.0;          ///< must be calibrated in [0, 1]; negative disables auto certification
    double edge_amortized_ms = 0.0;   ///< fill + drain / expected_windows
    double avg_committed_tokens = 0.0;
};

inline bool evaluate_pipe2_cost(const Pipe2CostInputs& in, double& out_d_ms_per_tok) {
    out_d_ms_per_tok = 0.0;
    if (!std::isfinite(in.front_stage_ms) || in.front_stage_ms < 0.0 || !std::isfinite(in.back_stage_ms) ||
        in.back_stage_ms < 0.0 || !std::isfinite(in.non_overlapped_handoff_ms) || in.non_overlapped_handoff_ms < 0.0 ||
        !std::isfinite(in.non_overlapped_draft_commit_ms) || in.non_overlapped_draft_commit_ms < 0.0 ||
        !std::isfinite(in.miss_extra_ms) || in.miss_extra_ms < 0.0 || !std::isfinite(in.miss_rate) ||
        in.miss_rate < 0.0 || in.miss_rate > 1.0 || !std::isfinite(in.edge_amortized_ms) ||
        in.edge_amortized_ms < 0.0 || !std::isfinite(in.avg_committed_tokens) || in.avg_committed_tokens <= 0.0) {
        return false;
    }
    const double t_hit =
        std::max(in.front_stage_ms, in.back_stage_ms) + in.non_overlapped_handoff_ms + in.non_overlapped_draft_commit_ms;
    const double t_eff = t_hit + in.miss_rate * in.miss_extra_ms + in.edge_amortized_ms;
    out_d_ms_per_tok = t_eff / in.avg_committed_tokens;
    return std::isfinite(out_d_ms_per_tok) && out_d_ms_per_tok > 0.0;
}

/// Per-synchronization-segment TP cost model (v2 §2.3, M06): max across ranks taken AT EACH SYNC BARRIER.
struct TpSyncSegment {
    std::vector<double> rank_compute_ms;   ///< length == tp_degree
    double collective_ms = 0.0;            ///< measured end-to-end collective time (no double-counted RTT+payload)
};

struct TpCostInputs {
    int tp_degree = 0;
    bool same_backend_p2p = false;
    bool auto_certified = false;
    std::vector<TpSyncSegment> segments;   ///< per visit/layer sync segments
    double head_draft_commit_ms = 0.0;
    double avg_committed_tokens = 0.0;
};

inline bool evaluate_tp_cost(const TpCostInputs& in, double& out_d_ms_per_tok) {
    out_d_ms_per_tok = 0.0;
    if ((in.tp_degree != 2 && in.tp_degree != 4) || in.segments.empty() || !std::isfinite(in.head_draft_commit_ms) ||
        in.head_draft_commit_ms < 0.0 || !std::isfinite(in.avg_committed_tokens) || in.avg_committed_tokens <= 0.0) {
        return false;
    }
    double total = in.head_draft_commit_ms;
    for (const auto& seg : in.segments) {
        if ((int) seg.rank_compute_ms.size() != in.tp_degree || !std::isfinite(seg.collective_ms) ||
            seg.collective_ms < 0.0) {
            return false;
        }
        double slowest = 0.0;
        for (double c : seg.rank_compute_ms) {
            if (!std::isfinite(c) || c < 0.0) return false;
            if (c > slowest) slowest = c;
        }
        total += slowest + seg.collective_ms;
    }
    out_d_ms_per_tok = total / in.avg_committed_tokens;
    return std::isfinite(out_d_ms_per_tok) && out_d_ms_per_tok > 0.0;
}

struct ExecutionCandidate {
    ExecutionMode mode = ExecutionMode::Error;
    int tp_degree = 0;                        ///< 2 or 4 when mode == Tp
    int pipeline_windows = 0;                 ///< 0, 1, or 2
    int num_gpus = 1;
    std::vector<std::string> ordered_pcis;
    std::vector<int64_t> stage_cuts;
    bool feasible = false;
    bool auto_certified = true;               ///< new modes require certification for auto selection (v2 §7 L400)
    double t_prompt_ms = 0.0;
    double first_window_ms = 0.0;
    double d_ms_per_tok = 0.0;                ///< committed output token unit [ms/tok]
    double j_ms_per_tok = 0.0;                ///< D_m + lambda * Tprompt_m / G (or Tprompt_m when G==0)
    double ttft_ms = 0.0;                     ///< Tprompt_m + first_window_ms
    std::string rationale;
    std::string reject_reason;

    bool finalize_objective(double lambda, double expected_gen_tokens) noexcept {
        if (!feasible || !std::isfinite(t_prompt_ms) || t_prompt_ms < 0.0 || !std::isfinite(first_window_ms) ||
            first_window_ms < 0.0 || !std::isfinite(lambda) || lambda < 0.0) {
            return false;
        }
        ttft_ms = t_prompt_ms + first_window_ms;
        if (expected_gen_tokens == 0.0) {
            j_ms_per_tok = t_prompt_ms;
            return std::isfinite(j_ms_per_tok);
        }
        if (!std::isfinite(expected_gen_tokens) || expected_gen_tokens < 0.0 || !std::isfinite(d_ms_per_tok) ||
            d_ms_per_tok <= 0.0) {
            return false;
        }
        j_ms_per_tok = d_ms_per_tok + (lambda > 0.0 ? lambda * t_prompt_ms / expected_gen_tokens : 0.0);
        return std::isfinite(j_ms_per_tok);
    }
};

struct ExecutionPlanInput {
    bool single_gpu_off = false;               ///< Row 0: XESTRATA_LAYER_SPLIT=off or single-GPU lock
    bool has_invalid_input = false;
    std::string invalid_reason;
    std::string explicit_role;                 ///< "", "split", "helper"
    bool fixed_split_boundary = false;         ///< explicit --layer-split K
    int explicit_tp_degree = 0;                ///< 0=auto/unset, -1=off, 2 or 4=explicit
    Origin tp_origin = Origin::Absent;
    int explicit_pipeline_windows = -1;        ///< -1=auto/unset, 0/1/2=explicit
    Origin pipeline_windows_origin = Origin::Absent;
    SplitRolesMode roles_mode = SplitRolesMode::Any;
    Origin roles_origin = Origin::Absent;
    SkipIfFitsMode skip_mode = SkipIfFitsMode::Auto;
    Origin skip_origin = Origin::Absent;
    bool alone_holds_all = false;              ///< profile all-held (fit = A_ok && alone_holds_all)
    bool resident_all = false;                 ///< all experts physically resident in VRAM
    bool known_long_prompt_cli = false;        ///< enables F under Row 8 when lambda > 0
    double prefill_lambda = 0.0;
    double expected_gen_tokens = 128.0;
    double gain = 0.05;                        ///< legacy A vs H/S margin [0, 1)
    double helper_gain = 0.05;                 ///< legacy H vs S margin [0, 1)
    double multi_compute_gain = 0.08;          ///< new F/P2/TP vs J_ref margin [0, 1)
    std::vector<ExecutionCandidate> candidates;
};

struct ExecutionPlanChoice {
    ExecutionMode mode = ExecutionMode::Error;
    int truth_row = 0;                         ///< 0..9 per v2 §2.4
    bool skip_if_fits_triggered = false;
    int selected_index = -1;
    double j_selected = 0.0;
    std::string error_reason;
};

inline int new_mode_tie_rank(ExecutionMode m) noexcept {
    switch (m) {
        case ExecutionMode::SplitPrefill: return 0;
        case ExecutionMode::SplitPipe2: return 1;
        case ExecutionMode::Tp: return 2;
        default: return 3;
    }
}

inline bool candidate_better_tiebreak(const ExecutionCandidate& a, const ExecutionCandidate& b) {
    if (a.j_ms_per_tok != b.j_ms_per_tok) return a.j_ms_per_tok < b.j_ms_per_tok;
    const int ra = new_mode_tie_rank(a.mode), rb = new_mode_tie_rank(b.mode);
    if (ra != rb) return ra < rb;
    if (a.num_gpus != b.num_gpus) return a.num_gpus < b.num_gpus;
    if (a.ordered_pcis != b.ordered_pcis) return a.ordered_pcis < b.ordered_pcis;
    return a.stage_cuts < b.stage_cuts;
}

/// 10-row truth table (v2 §2.4, rows 0..9) comparing token-normalized J_m with strict feasibility and margin guards.
inline ExecutionPlanChoice choose_execution_plan(const ExecutionPlanInput& in) {
    ExecutionPlanChoice out;
    auto err = [&](int row, std::string why) -> ExecutionPlanChoice {
        out.mode = ExecutionMode::Error;
        out.truth_row = row;
        out.selected_index = -1;
        out.error_reason = std::move(why);
        return out;
    };
    auto pick = [&](int row, int idx, bool skip_flag = false) -> ExecutionPlanChoice {
        out.mode = in.candidates[(size_t) idx].mode;
        out.truth_row = row;
        out.skip_if_fits_triggered = skip_flag;
        out.selected_index = idx;
        out.j_selected = in.candidates[(size_t) idx].j_ms_per_tok;
        return out;
    };

    auto find_best = [&](auto pred) -> int {
        int best = -1;
        for (size_t i = 0; i < in.candidates.size(); ++i) {
            const auto& c = in.candidates[i];
            if (!c.feasible || !std::isfinite(c.j_ms_per_tok)) continue;
            if (!pred(c)) continue;
            if (best < 0 || candidate_better_tiebreak(c, in.candidates[(size_t) best])) best = (int) i;
        }
        return best;
    };

    // Row 0: XESTRATA_LAYER_SPLIT=off or single-GPU lock.
    if (in.single_gpu_off) {
        const int a = find_best([](const ExecutionCandidate& c) { return c.mode == ExecutionMode::Alone; });
        return a >= 0 ? pick(0, a) : err(0, "single-GPU mode infeasible");
    }

    // Row 1: invalid inputs or explicit contradictions.
    if (in.has_invalid_input) return err(1, in.invalid_reason.empty() ? "invalid execution plan input" : in.invalid_reason);
    if (!std::isfinite(in.gain) || in.gain < 0.0 || in.gain >= 1.0 || !std::isfinite(in.helper_gain) ||
        in.helper_gain < 0.0 || in.helper_gain >= 1.0 || !std::isfinite(in.multi_compute_gain) ||
        in.multi_compute_gain < 0.0 || in.multi_compute_gain >= 1.0) {
        return err(1, "margin parameters must be finite and in [0, 1)");
    }
    if (!in.explicit_role.empty() && in.explicit_role != "split" && in.explicit_role != "helper") {
        return err(1, "XESTRATA_SPLIT_ROLE must be empty, 'split', or 'helper'");
    }
    const bool explicit_tp = (in.tp_origin == Origin::Explicit && in.explicit_tp_degree > 0);
    if (explicit_tp && in.explicit_tp_degree != 2 && in.explicit_tp_degree != 4) {
        return err(1, "explicit --tp degree must be 2 or 4");
    }
    if (explicit_tp && in.pipeline_windows_origin == Origin::Explicit && in.explicit_pipeline_windows > 0) {
        return err(1, "explicit --tp contradicts non-zero --pipeline-windows");
    }
    if (explicit_tp && (in.fixed_split_boundary || !in.explicit_role.empty())) {
        return err(1, "explicit --tp contradicts explicit split/helper selection");
    }
    const bool roles_explicit = (in.roles_origin == Origin::Explicit);
    if (roles_explicit && in.roles_mode != SplitRolesMode::Any &&
        (in.explicit_role == "split" || in.fixed_split_boundary || explicit_tp)) {
        return err(1, "explicit --split-roles restriction contradicts forced split or TP");
    }

    const int idx_A = find_best([](const ExecutionCandidate& c) { return c.mode == ExecutionMode::Alone; });
    const int idx_H = find_best([](const ExecutionCandidate& c) { return c.mode == ExecutionMode::Helper; });
    const int idx_S = find_best([](const ExecutionCandidate& c) { return c.mode == ExecutionMode::SplitSerial; });
    const bool A_ok = idx_A >= 0;
    const bool fit = A_ok && in.alone_holds_all;
    const bool tp_allowed = !(in.tp_origin == Origin::Explicit && in.explicit_tp_degree < 0);
    const bool pipe2_allowed = !(in.pipeline_windows_origin == Origin::Explicit && in.explicit_pipeline_windows == 0);

    auto pick_new_vs_ref = [&](int row, int legacy_idx, bool allow_F, bool allow_P2, bool allow_TP,
                               bool include_S_in_ref) -> ExecutionPlanChoice {
        double j_ref = std::numeric_limits<double>::infinity();
        if (legacy_idx >= 0) j_ref = std::min(j_ref, in.candidates[(size_t) legacy_idx].j_ms_per_tok);
        if (A_ok) j_ref = std::min(j_ref, in.candidates[(size_t) idx_A].j_ms_per_tok);
        if (include_S_in_ref && idx_S >= 0) j_ref = std::min(j_ref, in.candidates[(size_t) idx_S].j_ms_per_tok);

        const int best_new = find_best([&](const ExecutionCandidate& c) {
            if (!c.auto_certified) return false;
            if (c.mode == ExecutionMode::SplitPrefill) return allow_F;
            if (c.mode == ExecutionMode::SplitPipe2) return allow_P2 && pipe2_allowed;
            if (c.mode == ExecutionMode::Tp) return allow_TP && tp_allowed;
            return false;
        });
        if (best_new >= 0) {
            const double jn = in.candidates[(size_t) best_new].j_ms_per_tok;
            if (!std::isfinite(j_ref)) return pick(row, best_new);
            if (jn <= (1.0 - in.multi_compute_gain) * j_ref && jn < j_ref) return pick(row, best_new);
        }
        if (legacy_idx >= 0) return pick(row, legacy_idx);
        return err(row, "no feasible execution candidate");
    };

    auto eval_legacy = [&](bool allow_A, bool allow_H, bool allow_S) -> int {
        const int h = (allow_H && A_ok) ? idx_H : -1;
        const int s = allow_S ? idx_S : -1;
        int contender = -1;
        if (h >= 0 && s >= 0) {
            const double jh = in.candidates[(size_t) h].j_ms_per_tok;
            const double js = in.candidates[(size_t) s].j_ms_per_tok;
            contender = (jh < js * (1.0 - in.helper_gain)) ? h : s;
        } else if (h >= 0) {
            contender = h;
        } else if (s >= 0) {
            contender = s;
        }
        if (allow_A && A_ok) {
            if (contender < 0) return idx_A;
            const double jc = in.candidates[(size_t) contender].j_ms_per_tok;
            const double ja = in.candidates[(size_t) idx_A].j_ms_per_tok;
            return (jc < ja * (1.0 - in.gain)) ? contender : idx_A;
        }
        return contender;
    };

    // Row 2: forced split (XESTRATA_SPLIT_ROLE=split or fixed boundary) beats implicit auto-elastic and skip.
    if (in.explicit_role == "split" || in.fixed_split_boundary) {
        if (in.pipeline_windows_origin == Origin::Explicit && in.explicit_pipeline_windows >= 2) {
            const int p2 = find_best([](const ExecutionCandidate& c) { return c.mode == ExecutionMode::SplitPipe2; });
            return p2 >= 0 ? pick(2, p2) : err(2, "explicit --pipeline-windows 2 infeasible on forced split");
        }
        return pick_new_vs_ref(2, idx_S, /*allow_F=*/in.prefill_lambda > 0.0, /*allow_P2=*/true, /*allow_TP=*/false,
                               /*include_S_in_ref=*/true);
    }

    // Row 3: forced helper or explicit TP=2,4.
    if (in.explicit_role == "helper") {
        if (!A_ok) return err(3, "forced helper requires feasible Alone baseline");
        return idx_H >= 0 ? pick(3, idx_H) : err(3, "forced helper is infeasible");
    }
    if (explicit_tp) {
        const int tp = find_best([&](const ExecutionCandidate& c) {
            return c.mode == ExecutionMode::Tp && c.tp_degree == in.explicit_tp_degree;
        });
        return tp >= 0 ? pick(3, tp) : err(3, "explicit --tp configuration is infeasible");
    }

    // Row 4: Force SkipIfFits && fit.
    if (in.skip_mode == SkipIfFitsMode::Force && fit) {
        return pick(4, idx_A, /*skip_flag=*/true);
    }

    // Row 5: --split-roles helper.
    if (in.roles_mode == SplitRolesMode::Helper) {
        if (!A_ok) return err(5, "alone infeasible under --split-roles helper");
        const int leg = eval_legacy(/*allow_A=*/true, /*allow_H=*/true, /*allow_S=*/false);
        return leg >= 0 ? pick(5, leg) : err(5, "no feasible helper/alone candidate");
    }

    // Row 6: auto-elastic (explicit or image-coexistence implicit).
    if (in.roles_mode == SplitRolesMode::AutoElastic) {
        if (A_ok) {
            const int leg = eval_legacy(/*allow_A=*/true, /*allow_H=*/true, /*allow_S=*/false);
            return leg >= 0 ? pick(6, leg) : err(6, "no feasible auto-elastic candidate");
        }
        return pick_new_vs_ref(6, idx_S, /*allow_F=*/in.prefill_lambda > 0.0, /*allow_P2=*/true, /*allow_TP=*/false,
                               /*include_S_in_ref=*/true);
    }

    // Row 7: any, !A_ok -> best of S-family and TP.
    if (!A_ok) {
        return pick_new_vs_ref(7, idx_S, /*allow_F=*/in.prefill_lambda > 0.0, /*allow_P2=*/true, /*allow_TP=*/true,
                               /*include_S_in_ref=*/true);
    }

    // Row 8: any, Auto && fit -> A, P2, TP (+ F only for known long prompt with lambda > 0); S/H excluded as winners.
    if (in.skip_mode == SkipIfFitsMode::Auto && fit) {
        const bool allow_F = in.known_long_prompt_cli && in.prefill_lambda > 0.0;
        return pick_new_vs_ref(8, idx_A, allow_F, /*allow_P2=*/true, /*allow_TP=*/true, /*include_S_in_ref=*/true);
    }

    // Row 9: Off or !fit -> all feasible candidates within constraints.
    const int leg = eval_legacy(/*allow_A=*/true, /*allow_H=*/true, /*allow_S=*/true);
    return pick_new_vs_ref(9, leg, /*allow_F=*/in.prefill_lambda > 0.0, /*allow_P2=*/true, /*allow_TP=*/true,
                           /*include_S_in_ref=*/true);
}

}  // namespace strata::core
