// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/coupled_draft.hpp - COUPLED DRAFT SAMPLING (on by default for temperature sampling;
// XESTRATA_SPEC_COUPLED=0 or --no-coupled-draft turns it off).
//
// Under sampling the verify window samples row t of a window at position pos0 as Philox(seed, pos0 + t) over the
// sampler chain (penalties -> top_k -> top_p -> min_p -> temperature -> inverse-CDF pick; verify.cpp run(),
// sampler.cu), and a draft is kept only when it EQUALS that row's pick.  The output is therefore a function of the
// seed alone, whatever the drafts are: drafts only decide how many tokens a window yields.
//
// The MTP draft layer used to propose its ARGMAX.  In coupled mode it SAMPLES instead, with the target's own chain
// (the request's top_k / top_p / min_p / temperature and penalties over the same history) and the SAME uniform the
// target will draw for the row that verifies the draft.  When the draft's distribution is close to the target's,
// the two inverse-CDF picks from one uniform agree far more often than an argmax agrees with a sample; the target's
// pick - and so the text - does not change, because verification is still exact-match against the target's sample.
//
// THE COUNTER ARITHMETIC (all positions are sequence indices; a window's row t holds the token at pos0 + t and its
// pick is the token at pos0 + t + 1, drawn with counter pos0 + t):
//   * MTP cell c pairs the main model's residual at position c with the token at c + 1 and predicts the token at
//     c + 2 (mtp.hpp).
//   * After a window at p with a drafts accepted, the next window starts at p' = p + a + 1 (its row 0 is the token
//     the window picked at row a).  Chain step j (j = 0 ..) runs at cell p + a + j and predicts the token at
//     p + a + j + 2 = p' + j + 1: row j + 1 of the next window, VERIFIED BY ROW j's pick, counter p' + j.
//   * So a draft made at cell c is verified with counter c + 1 - whatever the window size T, the accepted count, a
//     suffix-drafter window in between (its drafts are then simply not used), or `draft_first` (cell p - 1, a = 0 for
//     a window at p).  The kernel reads c from the step record the host already stages for the cell (device memory,
//     so the captured graphs replay with each round's own counter), and the seed and chain from a device copy of the
//     request's SamplerParams, refreshed at the start of every round graph.
//
// THE PENALTY HISTORY.  The verify row j of the next window counts penalties over penalty_rows(consumed', window')
// row j: the last h of (consumed', x', drafts 0 .. j-1), where consumed' is what the session holds after the commit
// and x' the window's pick at row a.  The drafter keeps a device RING of kCoupledHistCap + max_t slots: the host
// stages the base (the last h of consumed' + x', -1 padded in front) in [cap - h, cap) before the round, and draft j
// writes its token to cap + j - so draft j's window is [cap + j - h, cap + j), exactly the row the target will use.
#pragma once

#include "strata/kernels/sampler.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_COUPLED_HD __host__ __device__
#else
#define STRATA_COUPLED_HD
#endif

namespace strata::core {

/// The longest penalty window the coupled drafter mirrors (serve's kPenaltyWindowCap).
inline constexpr int kCoupledHistCap = 4096;

/// The default for coupled draft sampling: ON for temperature sampling, off only when XESTRATA_SPEC_COUPLED=0.
/// Greedy decoding (temperature == 0) is bit-exact regardless (SpecTree::walk_greedy), so the ON default only changes
/// sampled requests.  --coupled-draft / --no-coupled-draft override it per run.
inline bool coupled_draft_default() {
    const char* e = strata::env_get("SPEC_COUPLED");
    return e == nullptr || std::strcmp(e, "0") != 0;
}

inline bool& coupled_draft_state() {
    static bool on = coupled_draft_default();
    return on;
}

/// Whether coupled draft sampling is enabled (the ON default, XESTRATA_SPEC_COUPLED=0, or the --coupled-draft flag).
inline bool coupled_draft_env() {
    return coupled_draft_state();
}

inline void set_coupled_draft(bool on) {
    coupled_draft_state() = on;
}

/// Verification mode for coupled draft sampling (XESTRATA_DRAFT_VERIFY=traversal|token).
/// Greedy decoding (temperature == 0) always uses bit-exact argmax / SpecTree::walk_greedy regardless of this setting.
enum class DraftVerifyMode {
    Token,       ///< row-wise coupled verification (shared Philox/Gumbel uniform + exact token equality)
    Traversal,   ///< exact Traversal Verification (Weng et al., arXiv:2505.12398) + RRS with top-K draft Q
};

inline DraftVerifyMode& draft_verify_mode_state() {
    static DraftVerifyMode mode = [] {
        const char* e = strata::env_get("DRAFT_VERIFY");
        if (e != nullptr && std::strcmp(e, "token") == 0) return DraftVerifyMode::Token;
        return DraftVerifyMode::Traversal;
    }();
    return mode;
}

/// Active coupled-draft verification mode (XESTRATA_DRAFT_VERIFY=traversal|token; default traversal).
inline DraftVerifyMode draft_verify_mode() {
    return draft_verify_mode_state();
}

inline void set_draft_verify_mode(DraftVerifyMode mode) {
    draft_verify_mode_state() = mode;
}

inline bool draft_verify_traversal_active() {
    return draft_verify_mode() == DraftVerifyMode::Traversal;
}

/// The MTP cell of chain step j after a window at `p` with `a` drafts accepted (draft() runs step j there).
STRATA_COUPLED_HD inline int64_t coupled_draft_cell(int64_t p, int a, int j) { return p + a + j; }

/// The Philox counter the verify window will draw for the row that checks the draft made at MTP cell `cell`.
STRATA_COUPLED_HD inline uint64_t coupled_draft_counter(int64_t cell) { return (uint64_t) (cell + 1); }

/// Next window's starting sequence position after a verify window (neural or wide 32-64 row Copy D0) at `p` accepts
/// `accepted` drafts (commits `accepted + 1` tokens), preserving exact Philox counter alignment across hybrid rounds.
STRATA_COUPLED_HD inline int64_t coupled_window_next_pos(int64_t p, int accepted) { return p + accepted + 1; }

/// Philox counter for verify row `row` (0..63) of a window starting at `pos0`.
STRATA_COUPLED_HD inline uint64_t coupled_window_counter(int64_t pos0, int row) {
    return (uint64_t) (pos0 + (int64_t) row);
}

/// The penalty window the draft layer and the target use: min(penalty_last_n, cap), 0 when penalties are off.
STRATA_COUPLED_HD inline int coupled_hist_len(int penalty_last_n, int cap) {
    return penalty_last_n <= 0 ? 0 : (penalty_last_n < cap ? penalty_last_n : cap);
}

/// Where draft j's penalty window starts in the ring (base in [cap - h, cap), draft i at cap + i).
STRATA_COUPLED_HD inline int coupled_hist_start(int cap, int j, int h) { return cap + j - h; }

/// The ring's base on the host: the last `h` tokens of (tail[0..n_tail), next), -1 padded in front, into
/// out[0..h) - row 0 of `penalty_rows` for the one-token window [next].
inline void coupled_hist_base(const int32_t* tail, int64_t n_tail, int32_t next, int h, int32_t* out) {
    if (h <= 0) return;
    strata::kernels::penalty_rows(tail, n_tail, &next, 1, h, out);
}

}  // namespace strata::core
