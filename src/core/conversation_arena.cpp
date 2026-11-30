// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// src/core/conversation_arena.cpp - conversation-adaptive NVMe<->RAM arena & short-turn lazy prestage policy.
#include "strata/core/conversation_arena.hpp"

#include "strata/platform/env.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::core {

int64_t lazy_prestage_max_rows() noexcept {
    static const int64_t lim = [] {
        const char* e = strata::env_get("LAZY_PRESTAGE_MAX_ROWS");
        if (e == nullptr || e[0] == '\0') return kLazyPrestageDefaultMaxRows;
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0' || v < 0) return kLazyPrestageDefaultMaxRows;
        return static_cast<int64_t>(v);
    }();
    return lim;
}

bool conversation_arena_enabled() noexcept {
    static const bool on = [] {
        const char* e = strata::env_get("CONV_ARENA");
        if (e == nullptr || e[0] == '\0') return true;
        return std::strtol(e, nullptr, 10) != 0;
    }();
    return on;
}

int conversation_arena_swaps_per_gap() noexcept {
    static const int cap = [] {
        const char* e = strata::env_get("CONV_ARENA_SWAPS");
        if (e == nullptr || e[0] == '\0') return 64;
        const long v = std::strtol(e, nullptr, 10);
        if (v <= 0) return 0;
        return static_cast<int>(std::clamp<long>(v, 1, 1024));
    }();
    return cap;
}

std::vector<ConversationArenaSwap> ConversationArena::plan_idle_swaps(const float* usage, const int32_t* res,
                                                                      int64_t layers, int64_t n_expert,
                                                                      const FileExpertSource& src, int max_swaps) {
    std::vector<ConversationArenaSwap> swaps;
    if (usage == nullptr || res == nullptr || layers <= 0 || n_expert <= 0 || max_swaps <= 0 ||
        src.exchange_rotation()) {
        return swaps;
    }

    constexpr float kHotFloor = 1.5f;
    constexpr float kColdCeiling = 0.75f;
    constexpr float kMinGain = 1.0f;
    constexpr size_t kPerLayer = 6;

    std::vector<int32_t> ins;
    std::vector<int32_t> outs;
    for (int64_t l = 0; l < layers; ++l) {
        const float* u = usage + static_cast<size_t>(l) * static_cast<size_t>(n_expert);
        const int32_t* r = res + static_cast<size_t>(l) * static_cast<size_t>(n_expert);
        ins.clear();
        outs.clear();
        for (int32_t e = 0; e < static_cast<int32_t>(n_expert); ++e) {
            if (r[e] >= 0) continue;   // Resident in VRAM; not managed by the RAM complement copy.
            if (src.has_resident(l, e)) {
                if (u[e] < kColdCeiling) outs.push_back(e);
            } else if (u[e] >= kHotFloor) {
                ins.push_back(e);
            }
        }
        if (ins.empty() || outs.empty()) continue;
        const size_t ni = std::min(ins.size(), kPerLayer);
        const size_t no = std::min(outs.size(), kPerLayer);
        std::partial_sort(ins.begin(), ins.begin() + static_cast<std::ptrdiff_t>(ni), ins.end(),
                          [&](int32_t a, int32_t b) { return u[a] > u[b]; });
        std::partial_sort(outs.begin(), outs.begin() + static_cast<std::ptrdiff_t>(no), outs.end(),
                          [&](int32_t a, int32_t b) { return u[a] < u[b]; });
        const size_t np = std::min(ni, no);
        for (size_t i = 0; i < np; ++i) {
            const float gain = u[ins[i]] - u[outs[i]];
            if (gain < kMinGain) break;
            swaps.push_back({gain, static_cast<int32_t>(l), ins[i], outs[i]});
        }
    }

    std::sort(swaps.begin(), swaps.end(), [](const ConversationArenaSwap& a, const ConversationArenaSwap& b) {
        return a.gain > b.gain;
    });
    if (static_cast<int>(swaps.size()) > max_swaps) swaps.resize(static_cast<size_t>(max_swaps));
    return swaps;
}

int ConversationArena::run_idle_gap(const float* usage, const int32_t* res, int64_t layers, int64_t n_expert,
                                    FileExpertSource& src, const std::function<bool()>& should_yield) {
    if (!conversation_arena_enabled()) return 0;
    const int cap = conversation_arena_swaps_per_gap();
    if (cap <= 0) return 0;
    if (should_yield && should_yield()) return 0;

    // Install any already-staged async RAM promotions before scanning for fresh file-tier promotions.
    (void) src.ram_install(res, n_expert);

    const std::vector<ConversationArenaSwap> plan = plan_idle_swaps(usage, res, layers, n_expert, src, cap);
    if (plan.empty()) return 0;

    int done = 0;
    for (const ConversationArenaSwap& sw : plan) {
        if (should_yield && should_yield()) {
            ++yielded_;
            break;
        }
        // Prefer already-staged buffer (zero extra file read), otherwise read the exact immutable blob from disk.
        const bool moved = src.replace_resident_staged(sw.layer, sw.in, sw.out) ||
                           src.replace_resident(sw.layer, sw.in, sw.out);
        if (moved) {
            ++done;
            ++swaps_done_;
            bytes_swapped_ += src.blob_bytes(sw.layer);
        }
    }
    if (done > 0) ++gaps_used_;
    return done;
}

std::string ConversationArena::report() const {
    if (swaps_done_ == 0) return {};
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "conversation arena: %llu idle NVMe->RAM swaps (%.1f MiB) across %llu gap%s (yielded %llu)",
                  (unsigned long long) swaps_done_, static_cast<double>(bytes_swapped_) / 1048576.0,
                  (unsigned long long) gaps_used_, gaps_used_ == 1 ? "" : "s", (unsigned long long) yielded_);
    return buf;
}

}  // namespace strata::core
