// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include "strata/core/stdin_lines.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>

namespace strata::program {

// Only out-of-band controls can pass the request being read. Leave the next GEN/SAVE/etc. in order.
template<class StopSlot>
int batch_prefill_controls(core::StdinLines& in, StopSlot stop_slot) {
    int yield_slot = -1;
    std::lock_guard<std::mutex> lock(in.mu());
    auto& lines = in.lines();
    for (auto it = lines.begin(); it != lines.end();) {
        const bool stop = it->starts_with("BSTOP ");
        if (!stop && !it->starts_with("BYIELD ")) { ++it; continue; }
        int slot = -1;
        const char* end = it->data() + it->size();
        if (const auto r = std::from_chars(it->data() + (stop ? 6 : 7), end, slot);
            r.ec == std::errc{} && r.ptr == end && slot >= 0) {
            if (stop) stop_slot(slot);
            else yield_slot = slot;
        }
        it = lines.erase(it);
    }
    return yield_slot;
}

// Run at least one window when decoding is enabled, but give the prefill the next slice after its budget.
template<class Active, class Step>
bool batch_prefill_decode(std::chrono::steady_clock::duration prefill, Active active, Step step) {
    static const double share = [] {
        const char* v = strata::env_get("BATCH_DECODE_SHARE");
        return v != nullptr ? std::max(0.0, std::strtod(v, nullptr)) : 0.5;
    }();
    if (share <= 0.0 || !active()) return true;
    const auto start = std::chrono::steady_clock::now();
    do {
        if (!step()) return false;
    } while (active() && std::chrono::steady_clock::now() - start < prefill * share);
    return true;
}

}  // namespace strata::program
