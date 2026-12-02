// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/spec/drafter_policy.hpp - which drafter a request uses: the MTP layer or DFlash2.
//
// The two drafters propose different candidates at different costs, and which is faster depends on the kind of
// request (its system prompt) and how deep the context is (a DFlash2 ring row costs the same at any depth; the MTP
// layer's attention and the verify window cost more as the context grows).  This learns, per (kind, depth) cell,
// each drafter's measured decode speed and picks the faster, exploring the other now and then.  It only chooses
// which drafter proposes: the verify window decides every emitted token, so the output is unchanged.
//
// Nothing is written to disk: a new process measures again from its first requests (the user's decision).  The
// startup prior is the MTP (conservative: DFlash2 tied or lost on the Arc A-series in upstream's measurement, and
// the RDNA4 prompt stall is open); the first requests of each kind measure both arms and the faster one wins.
#pragma once

#include <cstdint>
#include <map>

namespace strata::spec {

class DrafterPolicy {
public:
    // Two arms and the same learner with the same cell key.  The default use is which drafter proposes: arm `First`
    // is the MTP (the startup prior) and `Second` DFlash2.  A second instance of this class serves
    // XESTRATA_SPEC_GUMBEL: arm `First` is Gumbel off (the prior) and `Second` Gumbel on (sampler.hpp).
    // A third, per window, picks the DFlash2 block's width: `First` the short block, kept on near ties.
    enum Arm { First = 0, Second = 1, Mtp = First, Df2 = Second };
    static constexpr int kArms = 2;
    static constexpr int kDepthBuckets = 4;   // [0,2K) [2K,8K) [8K,32K) [32K,...)
    static constexpr int kMinTokens = 48;     // a request shorter than this teaches nothing (its speed is noise)

    DrafterPolicy() = default;
    /// `second_margin`: the second arm must measure at least this fraction of the first to be taken at a tie
    /// (0.99 = the second unless the first is clearly ahead; the Gumbel arm uses 1.01 - it must be measurably,
    /// by 1%, faster than off, the prior).  `min_tokens`: a request shorter than this teaches nothing (the default
    /// is kMinTokens; the Gumbel arm's rates are steady enough that shorter replies teach it too).
    explicit DrafterPolicy(double second_margin, int min_tokens = kMinTokens)
        : second_margin_(second_margin), min_tokens_(min_tokens) {}

    /// Request-level arbiter for Neural-only (`First`) vs Copy(D0)+Neural Hybrid (`Second`): requires `Second` to be
    /// within 0.5% of `First` (ensuring <= 1% overhead on free generation while adopting Copy+Neural on edit workloads).
    static DrafterPolicy make_copy_hybrid_policy();

    /// The request's kind: FNV-1a of its first prompt tokens (the system prompt decides the kind; the first token,
    /// a BOS, is skipped).  Upstream's bandit key.
    static uint64_t kind_of(const int64_t* ids, int64_t n);
    /// The context-depth bucket of a position.
    static int depth_bucket(int64_t pos);

    /// Pick the arm for a request of `kind` starting at context position `pos`.  `second_avail`: the second arm can
    /// run.  Each arm is tried twice in a cell before the faster is exploited; the loser is retried every 6th request
    /// when the two are within 4%, every 12th otherwise.  Without the second arm the first is the only one.
    Arm choose(uint64_t kind, int64_t pos, bool second_avail);
    /// After a request: the arm it used, the tokens it committed, its decode time (ms).  Only >= kMinTokens teaches.
    void observe(uint64_t kind, int64_t pos, Arm arm, int64_t committed, double decode_ms);

    /// The measured decode tok/s of an arm in a cell (0: not measured yet).
    double tps(uint64_t kind, int64_t pos, Arm arm) const;
    /// How many requests of a kind have been seen (any depth).
    int64_t requests(uint64_t kind) const;

private:
    struct Bucket {
        double tps[kArms] = {0, 0};
        int n[kArms] = {0, 0};
        int64_t reqs = 0;
    };
    struct Cell {
        Bucket b[kDepthBuckets];
        int64_t reqs = 0;
    };
    std::map<uint64_t, Cell> cells_;
    double second_margin_ = 0.99;   // the second arm's bar over the first (choose())
    int min_tokens_ = kMinTokens;   // a shorter request teaches nothing (observe())
    Arm prior_ = First;             // startup exploration prior (First = MTP; Second = Copy+Hybrid)
};

/// Intra-request online adaptive DFlash2 <-> MTP switcher with exponential backoff re-probing (T1-7).
///
/// When both DFlash2 and MTP are loaded (`--draft auto` or `--draft dflash2 --draft-fallback mtp`), a single request
/// can alternate between high-acceptance code spans (where DFlash2 accepts 4-6 tokens/step) and low-acceptance prose
/// spans (e.g. CJK / multilingual text where DFlash2 drops below 2 tokens/step).  This lightweight state machine tracks
/// DFlash2's accepted-token EMA, switches immediately to MTP when DFlash2 falls below `min_acc`, and re-probes DFlash2
/// every `gap` MTP steps (fixed 8 steps on MoE models; exponential 8 -> 16 -> 32 backoff on dense models to bound
/// 8-row verify cost on failing probes).  Verification stays exact against the target model, so emitted tokens never
/// change.
class IntraRequestHybridSwitch {
public:
    static constexpr int kBaseGap = 8;
    static constexpr int kMaxGap = 32;
    static constexpr double kDefaultMinAcc = 2.0;

    struct Stats {
        int64_t switches_to_mtp = 0;
        int64_t switches_to_df2 = 0;
        int64_t reprobes = 0;
    };

    /// Runtime switch: XESTRATA_INTRA_HYBRID=0 disables intra-request switching (default: on).
    static bool enabled() noexcept;
    /// Default EMA threshold: XESTRATA_INTRA_HYBRID_MIN_ACC (default: 2.0 accepted drafts/step).
    static double default_min_acc() noexcept;

    /// Initialize for a new request (`start_df2`: request-level prior, `is_moe`: true for MoE targets).
    void reset(bool start_df2, bool is_moe, double min_acc = -1.0) noexcept;

    /// Choose the drafter for the upcoming round (`true` = DFlash2, `false` = MTP).
    bool pick_df2() noexcept;

    /// Observe accepted drafts from a DFlash2 verify round (updates EMA, triggers fallback or re-probe verdict).
    void observe_df2(int accepted) noexcept;

    /// Observe an MTP verify round (advances re-probe countdown).
    void observe_mtp() noexcept;

    bool using_df2() const noexcept { return using_df2_; }
    bool probing() const noexcept { return probing_; }
    double ema() const noexcept { return dfl_ema_; }
    int gap() const noexcept { return gap_; }
    const Stats& stats() const noexcept { return stats_; }

private:
    bool is_moe_ = false;
    bool using_df2_ = true;
    bool probing_ = false;
    double min_acc_ = kDefaultMinAcc;
    double dfl_ema_ = 3.0;
    int warmup_ = 2;
    int gap_ = kBaseGap;
    int mtp_steps_ = 0;
    Stats stats_{};
};

}  // namespace strata::spec