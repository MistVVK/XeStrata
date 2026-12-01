// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/spec/drafter_policy.cpp - see include/strata/spec/drafter_policy.hpp.
#include "strata/spec/drafter_policy.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::spec {

DrafterPolicy DrafterPolicy::make_copy_hybrid_policy() {
    DrafterPolicy p(1.005, 32);
    p.prior_ = Second;
    return p;
}

uint64_t DrafterPolicy::kind_of(const int64_t* ids, int64_t n) {
    uint64_t key = 1469598103934665603ull;
    const int64_t lim = std::min<int64_t>(n, 33);
    for (int64_t i = 1; i < lim; ++i) key = (key ^ (uint64_t) ids[i]) * 1099511628211ull;
    return key;
}

int DrafterPolicy::depth_bucket(int64_t pos) {
    if (pos < 2048) return 0;
    if (pos < 8192) return 1;
    if (pos < 32768) return 2;
    return 3;
}

DrafterPolicy::Arm DrafterPolicy::choose(uint64_t kind, int64_t pos, bool second_avail) {
    if (!second_avail) return First;
    Cell& c = cells_[kind];
    Bucket& b = c.b[depth_bucket(pos)];
    // explore each arm twice before exploiting (default prior: MTP first; Copy+Hybrid prior: Second first)
    const Arm first_explore = prior_;
    const Arm second_explore = prior_ == First ? Second : First;
    if (b.n[first_explore] < 2) return first_explore;
    if (b.n[second_explore] < 2) return second_explore;
    const double t0 = b.tps[Mtp], t1 = b.tps[Df2];
    const bool df_better = t1 >= second_margin_ * t0;   // the second arm unless the first is clearly ahead
    const int every = (t0 > 0 && std::fabs(t1 / t0 - 1.0) < 0.04) ? 6 : 12;
    const int64_t r = b.reqs++;
    const bool explore = r % every == every - 1;
    if (explore) return df_better ? Mtp : Df2;
    return df_better ? Df2 : Mtp;
}

void DrafterPolicy::observe(uint64_t kind, int64_t pos, Arm arm, int64_t committed, double decode_ms) {
    if (committed < min_tokens_ || decode_ms <= 0.0 || (int) arm < 0 || (int) arm >= kArms) return;
    const double speed = (double) committed / (decode_ms / 1000.0);
    Cell& c = cells_[kind];
    ++c.reqs;
    Bucket& b = c.b[depth_bucket(pos)];
    double& cur = b.tps[arm];
    cur = b.n[arm] == 0 ? speed : 0.7 * cur + 0.3 * speed;   // EMA: adapts to the machine and the text
    ++b.n[arm];
}

double DrafterPolicy::tps(uint64_t kind, int64_t pos, Arm arm) const {
    auto it = cells_.find(kind);
    if (it == cells_.end()) return 0.0;
    return it->second.b[depth_bucket(pos)].tps[arm];
}

int64_t DrafterPolicy::requests(uint64_t kind) const {
    auto it = cells_.find(kind);
    return it == cells_.end() ? 0 : it->second.reqs;
}

// ---------------------------------------------------------------------------------------------------- IntraRequestHybridSwitch

bool IntraRequestHybridSwitch::enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("INTRA_HYBRID");
        return v == nullptr || v[0] == '\0' || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

double IntraRequestHybridSwitch::default_min_acc() noexcept {
    static const double val = [] {
        const char* v = strata::env_get("INTRA_HYBRID_MIN_ACC");
        if (v == nullptr || v[0] == '\0') return kDefaultMinAcc;
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || !std::isfinite(d) || d <= 0.0) return kDefaultMinAcc;
        return std::clamp(d, 0.25, 7.0);
    }();
    return val;
}

void IntraRequestHybridSwitch::reset(bool start_df2, bool is_moe, double min_acc) noexcept {
    is_moe_ = is_moe;
    using_df2_ = start_df2;
    probing_ = false;
    min_acc_ = min_acc > 0.0 ? min_acc : default_min_acc();
    dfl_ema_ = start_df2 ? std::max(min_acc_ + 1.0, 3.0) : min_acc_ * 0.75;
    warmup_ = start_df2 ? 2 : 0;
    gap_ = kBaseGap;
    mtp_steps_ = 0;
}

bool IntraRequestHybridSwitch::pick_df2() noexcept {
    if (using_df2_) return true;
    if (mtp_steps_ >= gap_) {
        probing_ = true;
        mtp_steps_ = 0;
        return true;
    }
    return false;
}

void IntraRequestHybridSwitch::observe_df2(int accepted) noexcept {
    const double acc = (double) std::max(0, accepted);
    dfl_ema_ = 0.75 * dfl_ema_ + 0.25 * acc;
    if (probing_) {
        probing_ = false;
        ++stats_.reprobes;
        if (acc >= min_acc_ || dfl_ema_ >= min_acc_) {
            using_df2_ = true;
            gap_ = kBaseGap;
            warmup_ = 1;
            ++stats_.switches_to_df2;
        } else {
            using_df2_ = false;
            gap_ = is_moe_ ? kBaseGap : std::min(kMaxGap, gap_ * 2);
        }
        return;
    }
    if (warmup_ > 0) {
        --warmup_;
        return;
    }
    if (dfl_ema_ < min_acc_) {
        using_df2_ = false;
        gap_ = kBaseGap;
        mtp_steps_ = 0;
        ++stats_.switches_to_mtp;
    }
}

void IntraRequestHybridSwitch::observe_mtp() noexcept {
    ++mtp_steps_;
}

}  // namespace strata::spec