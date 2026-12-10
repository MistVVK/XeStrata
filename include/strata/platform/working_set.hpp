// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/platform/working_set.hpp - bookkeeping for the Windows hard working-set minimum.
//
// VirtualLock can lock no more pages than the process's minimum working set holds, so every locked region needs
// room in that minimum. The minimum is one process-wide number shared across regions that lock and unlock in any
// order, so it is derived from the bytes currently held rather than accumulated monotonically per call.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::platform {

class WorkingSetLedger {
public:
    /// Headroom kept above the locked bytes for the rest of the process's pages.
    static constexpr uint64_t kSlack = uint64_t(512) << 20;

    /// `base` is the process's own working-set minimum before any region was held.
    explicit WorkingSetLedger(uint64_t base = 0) : base_(base), applied_(base) {}

    /// Reserves `bytes` in the minimum. The minimum stays `base` while nothing is held, then grows to at least
    /// `base + held + kSlack` when locked bytes outgrow it. Returns true when `minimum()` changed and must be applied.
    bool hold(uint64_t bytes) {
        held_ = sat_add(held_, bytes);
        const uint64_t floor = sat_add(base_, held_);
        if (floor <= applied_) return false;
        applied_ = sat_add(floor, kSlack);
        return true;
    }

    /// Releases `bytes` from the minimum (clamped to `held()`). When `held()` remains non-zero, the minimum is
    /// lowered only once headroom above `target` exceeds another `kSlack` so park/restore cycles inside the 512 MiB
    /// slack band avoid OS quota calls. Returns true when `minimum()` changed.
    bool release(uint64_t bytes) {
        held_ -= (std::min)(bytes, held_);
        const uint64_t target = held_ == 0 ? base_ : sat_add(sat_add(base_, held_), kSlack);
        if (held_ != 0 && applied_ <= sat_add(target, kSlack)) return false;
        if (applied_ == target) return false;
        applied_ = target;
        return true;
    }

    /// Reverts `minimum()` after the OS rejected the last requested minimum.
    void refused(uint64_t previous) { applied_ = previous; }

    uint64_t minimum() const { return applied_; }
    uint64_t held() const { return held_; }
    uint64_t base() const { return base_; }

private:
    static uint64_t sat_add(uint64_t a, uint64_t b) {
        return b > (std::numeric_limits<uint64_t>::max)() - a ? (std::numeric_limits<uint64_t>::max)() : a + b;
    }

    uint64_t base_ = 0;
    uint64_t applied_ = 0;
    uint64_t held_ = 0;
};

}  // namespace strata::platform
