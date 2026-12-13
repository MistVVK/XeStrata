// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/sampler.hpp - the sampler chain, host-callable (P2.S2).
//
//     penalties -> top_k -> top_p -> min_p -> temperature -> pick
//
// llama.cpp's default chain (issue #53): ONE penalties stage, first, and temperature AFTER the truncation filters;
// top_p cuts before min_p.  `Strata's src/kernels/cuda/sampler.cu` has the details and `sampler_parity` pins them.
#pragma once

#include "strata/spec/traversal_verify.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct SamplerParams {
    int top_k = 20;              // sampled path: 1..64 as given; 0 (off) or more than 64 keep the widest list, 64
    float top_p = 0.95f;         // 1.0 disables the filter
    float min_p = 0.0f;          // 0 disables; keeps tokens with p >= min_p * p_max (a prefix of the top_k list)
    float temperature = 1.0f;    // <= 0 means greedy
    int min_keep = 1;            // top_p keeps at least this many
    int penalty_last_n = 0;      // 0 disables; the window over `history` to count occurrences in
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint64_t seed = 0;           // drives Philox, which is counter-based on (seed, token index)
    uint64_t counter = 0;        // absolute draw index of row 0; advance across decode calls
    bool greedy = false;
    const float* logit_bias = nullptr; // optional device array [n_vocab], added BEFORE penalties/filters; -inf bans
    // optional alternate device bias [n_vocab] selected per row `t` when bit `t` of `logit_bias_alt_mask` is 1
    // (used by ScriptGuard v3 for context-dependent soft penalties without per-step H2D uploads)
    const float* logit_bias_alt = nullptr;
    uint64_t logit_bias_alt_mask = 0;
    // optional device bitmask, one row of (n_vocab + 31) / 32 words per token row: a token whose bit is 0 is banned
    // (-inf) before penalties and filters.  Grammar-constrained decoding (src/core/grammar.cpp): row t's allowed tokens
    // after the window's tokens 0..t
    const uint32_t* allowed = nullptr;
    // Gumbel-max pick: argmax_i z_i + G_i, G_i a Gumbel noise hashed from (seed, counter, token id), over the top
    // kGumbelK of the surviving list (sampler.cpp).  XESTRATA_SPEC_GUMBEL (auto|0|1) and gumbel_active() decide.
    bool gumbel = false;
    // Fixed-reference Entropy Dynamic Temperature (EDT): interpolates T_eff in [edt_min, edt_max] from the Shannon
    // entropy H of the surviving post-(top_k -> top_p -> min_p) logits normalized by ln(edt_kref).  Off by default so
    // non-EDT runs and sampler_parity stay bit-identical; deterministic on sorted logits, so kept under a fixed seed.
    bool edt = false;
    float edt_min = 0.30f;
    float edt_max = 0.80f;
    float edt_kref = 8.0f;
};

// The most candidates a Gumbel draw is made for (YASAKANI's Q35_SMP_K, q35.hpp): a tail beyond them would rarely
// win a draw, and the list is cut before the draws so their cost stays small whatever top_k the request asked for.
inline constexpr int kGumbelK = 20;

// XESTRATA_SPEC_GUMBEL: auto (unset or "auto"), 0, 1.  Auto: for a request that samples, the serve loop learns both
// arms (Gumbel off and on) by the tokens per ms the request decoded at - spec/drafter_policy.hpp's two-arm learner -
// and sets the arm the request runs (set_gumbel_auto).  The Gumbel arm samples only the top kGumbelK survivors;
// the other arm samples all survivors, so their distributions can differ.  XESTRATA_EXACT=1 fixes it off (a run whose answers must
// repeat); 0 and 1 force it off and on.
enum class GumbelMode { kAuto, kOff, kOn };
GumbelMode gumbel_mode();
void set_gumbel_auto(bool on);   // the arm for the request now decoding (auto mode only)
bool gumbel_active();            // what the sampler consults: the mode, and in auto the arm last set

// logits (n_tokens, n_vocab) -> one sampled token id per row in `out`.
//
// **`logits` AND `out` ARE DEVICE POINTERS.**  This is a CUDA kernel launch, not a host function, and nothing
// in the parameter names or the types says so - `const float* logits` reads exactly like a host buffer.
// Measured: passing host memory for `logits` faults inside the kernel with an ILLEGAL MEMORY ACCESS that is
// reported by whatever synchronising call happens NEXT, which will be somewhere else entirely and will name a
// buffer that has nothing to do with it.  A sticky async fault does not know where it came from.
//
// `history` is (n_tokens, history_len) int32 - ONE ROW PER TOKEN ROW, at a stride of `history_len` - the most
// recent tokens that row's pick follows, with any unused slots set to -1; only the last `p.penalty_last_n` of
// each row are counted, and ids outside [0, n_vocab) are ignored.  Pass nullptr and 0 when no penalties apply.
// A verify window's rows need DIFFERENT histories: row t follows the window's drafts 1..t (`penalty_rows`).
void sample_tokens(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                   const SamplerParams& p, int* out, void* stream);
// The greedy pick of sample_tokens without a history (p greedy; its bias and mask as there) and, from the same pass
// over the logits, logits_nonfinite_rows' flags (verify_kernels.hpp): flags[t * n_blocks + b] = 1 when slice b of row
// t holds a NaN or an infinity, else 0; n_blocks 1..32.  The same picks and the same flags as the two launches.
void sample_tokens_nonfinite(const float* logits, int n_tokens, int n_vocab, const SamplerParams& p, int* out,
                             uint32_t* flags, int n_blocks, void* stream);

// One parameter record per row, on the device. A negative penalty_last_n leaves that row's output unchanged.
// Each record's counter and allowed pointer belong to that row (not row zero of a window).
void sample_token_rows(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                       const SamplerParams* params, int* out, void* stream);

// Compact per-row surviving candidate table (penalties -> logit_bias -> allowed -> top_k -> top_p -> min_p ->
// 1/temperature) written by `sample_candidates` for Traversal Verification / RRS.
struct SampleCandidates {
    static constexpr int kMaxCand = 64;
    int32_t count = 0;
    int32_t ids[kMaxCand] = {};
    float val[kMaxCand] = {};
};

// Extracts each row's filtered target candidates into device/mapped `out_cands[0..n_tokens)`.
// When `out` is non-null, also writes each row's standard sampled token to `out[0..n_tokens)`.
void sample_candidates(const float* logits, int n_tokens, int n_vocab, const int* history, int history_len,
                       const SamplerParams& p, SampleCandidates* out_cands, int* out, void* stream);

// ---- COUPLED DRAFT SAMPLING (include/strata/core/coupled_draft.hpp, STRATA_SPEC_COUPLED=1).  Device pointers
// throughout; every per-request / per-round value comes from device memory, so the calls can be captured.
//
// The scratch `coupled_draft_sample` needs for `nv` logits (0: too wide for the split merge, coupled cannot run).
size_t coupled_draft_scratch_bytes(int nv);
// A round's inputs: `*params` <- `*mapped_params`, ring[cap - h, cap) <- mapped_hist[cap - h, cap) with h =
// coupled_hist_len(penalty_last_n, cap).  `mapped_*` are mapped host memory.
void coupled_draft_stage(const SamplerParams* mapped_params, const int32_t* mapped_hist, SamplerParams* params,
                         int32_t* ring, int cap, void* stream);
// Draft j of the chain from ONE row of `nv` logits (modified in place: the penalties): the target's chain with
// `*params`, the penalty window ring[cap + j - h, cap + j), Philox counter coupled_draft_counter(step_rec[0]).
// `sub_to_id` / `id_to_sub` map the draft head's subset to token ids and back (null: the whole vocabulary,
// `id_vocab` ids).  Writes the token id to *out_id, its probability under the final distribution to *out_prob, and
// the id to ring[cap + j].  When `out_dist` is non-null and `traversal_draw` is true, samples from top-K (K <= 8)
// Q using an independent SplitMix64 draft stream and writes the exact draft distribution into `*out_dist`.
// With `gate_qmax`, *out_prob is the distribution's mode probability, independent of the sampled id.
void coupled_draft_sample(float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub, int id_vocab,
                          const SamplerParams* params, int32_t* ring, int cap, int j, const int32_t* step_rec,
                          void* scratch, int32_t* out_id, float* out_prob, void* stream,
                          strata::spec::DraftDeviceOut* out_dist = nullptr, bool traversal_draw = false, bool gate_qmax = false);

// The penalty-history rows of a verify window, on the host: row t of `out` (T rows of `h` slots) is the last `h`
// tokens of `tail[0..n_tail)` followed by `window[0..t]`, most recent LAST, -1 in the unused front slots.
// `tail` is what the state consumed before the window, `window[0]` the fed-back token and `window[1..]` the
// drafts: row t is exactly the history plain decode counts when it picks the token after `window[t]`, so drafting
// cannot change which tokens are penalised.  Row 0 alone is the single row the engine staged before 0.1.19.
inline void penalty_rows(const int32_t* tail, int64_t n_tail, const int32_t* window, int T, int h, int32_t* out) {
    for (int t = 0; t < T; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int64_t avail = n_tail + t + 1;                      // tail + window[0..t]
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (tail, window)
            row[h - take + j] = i < n_tail ? tail[i] : window[i - n_tail];
        }
    }
}

// #4590 (upstream): which tokens the repeat / frequency / presence penalties count.  The reply's window is the
// tokens the answer has written; the window starts at the last prompt token, the one the first decode step feeds in.
// The prompt, including earlier assistant turns in it, is then not counted, so a number or a quoted answer in the new
// task is not penalised just for being there.  XESTRATA_PENALTY_PROMPT=1 keeps the old window: the last
// penalty_last_n tokens of prompt + reply together; 0 is the reply's own tokens.  Unset is this build's default,
// which stays the old window until the quality check (quality027) passes on XeStrata's GPUs: the change of the
// answers it makes is taken only where that line is met (the user's rule for output-changing changes).
inline bool penalty_counts_prompt(const char* env) { return env == nullptr || env[0] != '0'; }
// The first index of the session's consumed tokens (prompt, then reply) the penalty window may read, given how many
// were consumed when the request's decode began (the prompt without its last token).
inline size_t penalty_window_from(size_t consumed_at_decode_start, bool counts_prompt) {
    return counts_prompt ? 0 : consumed_at_decode_start;
}

// The penalty-history rows of a BATCH window, on the host: row t of the window fed `tokens[t]` to slot `rows[t]`,
// and its row of `out` (S rows of `h` slots) is the last `h` tokens of that slot's reply tail (`tails[slot]` with
// `n_tails[slot]` tokens: what the slot's session consumed since the reply began, the fed-back head not yet in it)
// followed by the tokens this window's rows of the same slot fed up to and including row t, most recent LAST, -1 in
// the unused front slots.  A slot may hold several rows (--batch-mtp's drafts).  This is exactly what `penalty_rows`
// gives a solo window, slot by slot, so a request's picks are the ones it would have made alone.
inline void slot_penalty_rows(const int* rows, const int32_t* tokens, int S, const int32_t* const* tails,
                              const int64_t* n_tails, int h, int32_t* out) {
    for (int t = 0; t < S; ++t) {
        int32_t* row = out + (size_t) t * (size_t) h;
        const int slot = rows[t];
        const int32_t* tail = tails != nullptr ? tails[slot] : nullptr;
        const int64_t n_tail = tail != nullptr ? n_tails[slot] : 0;
        int64_t in_window = 0;                                     // this window's rows of the slot, up to t
        for (int u = 0; u <= t; ++u) in_window += rows[u] == slot;
        const int64_t avail = n_tail + in_window;
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;                     // index into (the tail, the slot's window tokens)
            if (i < n_tail) { row[h - take + j] = tail[i]; continue; }
            int64_t k = i - n_tail, seen = 0;
            for (int u = 0; u <= t; ++u)
                if (rows[u] == slot) {
                    if (seen == k) { row[h - take + j] = tokens[u]; break; }
                    ++seen;
                }
        }
    }
}

// The widest penalty window a history row keeps, the engine's own cap (serve's kPenaltyWindowCap in generate.cpp):
// a longer penalty_last_n is counted over the last this many tokens.
constexpr int kPenaltyWindowCap = 4096;

}  // namespace strata::kernels
