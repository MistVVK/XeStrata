// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// include/strata/core/conversation_arena.hpp - shared conversation-adaptive NVMe<->RAM expert arena and short-turn
// lazy prestage policy for both Qwen3.8-Flash-Next (generate.cpp / prefill.cpp) and PlainModel (plain_generate.cpp /
// plain_prompt.cpp).
//
// Two cooperating mechanisms:
//   1. Lazy short-turn prestage (<3072 rows by default, XESTRATA_LAZY_PRESTAGE_MAX_ROWS):
//      Short prompt turns (e.g. tool outputs, follow-up user messages) route first and prestage/expand ONLY routed
//      experts instead of eagerly streaming all non-resident experts across every layer.
//   2. Conversation-adaptive NVMe<->RAM swap during --serve tool-execution gaps (XESTRATA_CONV_ARENA=1/0,
//      XESTRATA_CONV_ARENA_SWAPS=N):
//      Between turns while waiting for the next client/tool request, promotes the conversation's hottest file-tier
//      experts into the RAM complement in place of the coldest RAM experts via bit-exact blob swaps, yielding
//      immediately as soon as a new request arrives on stdin.
#pragma once

#include "strata/core/expert_source.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace strata::core {

/// Default row threshold below which prompt turns use lazy routed-only expert prestage.
inline constexpr int64_t kLazyPrestageDefaultMaxRows = 3072;

/// Configured short-turn lazy prestage row threshold from XESTRATA_LAZY_PRESTAGE_MAX_ROWS (0 disables; unset = 3072).
int64_t lazy_prestage_max_rows() noexcept;

/// True when a prompt chunk of `rows` rows should use routed-only lazy expert prestage (`rows < threshold`).
inline bool lazy_prestage_active(int64_t rows) noexcept {
    const int64_t lim = lazy_prestage_max_rows();
    return lim > 0 && rows > 0 && rows < lim;
}

/// Whether the conversation-adaptive idle NVMe<->RAM arena is enabled (XESTRATA_CONV_ARENA; default ON).
bool conversation_arena_enabled() noexcept;

/// Max NVMe<->RAM expert swaps performed during one idle tool-execution gap (XESTRATA_CONV_ARENA_SWAPS; default 64).
int conversation_arena_swaps_per_gap() noexcept;

struct ConversationArenaSwap {
    float gain = 0.0f;
    int32_t layer = 0;
    int32_t in = 0;
    int32_t out = 0;
};

/// Shared conversation-adaptive NVMe<->RAM swapper executed during --serve idle gaps (tool execution gaps).
/// Bit-exact: moves immutable raw expert blobs from file storage into existing RAM complement slots only while
/// no GPU/CPU inference is running, so every weight byte read on subsequent turns is bit-for-bit identical.
class ConversationArena {
public:
    ConversationArena() = default;

    /// Rank candidate NVMe->RAM swaps for one idle gap from decayed routing heat `usage [layers * n_expert]` and
    /// VRAM residency `res [layers * n_expert]`, capped at `max_swaps` pairs globally (highest gain first).
    static std::vector<ConversationArenaSwap> plan_idle_swaps(const float* usage, const int32_t* res, int64_t layers,
                                                              int64_t n_expert, const FileExpertSource& src,
                                                              int max_swaps);

    /// Execute bit-exact NVMe<->RAM swaps during an idle gap between turns, checking `should_yield()` before every
    /// swap so an incoming request is never delayed.  Returns the number of swaps committed in this gap.
    int run_idle_gap(const float* usage, const int32_t* res, int64_t layers, int64_t n_expert, FileExpertSource& src,
                     const std::function<bool()>& should_yield);

    uint64_t swaps_done() const noexcept { return swaps_done_; }
    uint64_t bytes_swapped() const noexcept { return bytes_swapped_; }
    uint64_t gaps_used() const noexcept { return gaps_used_; }
    uint64_t yielded_for_request() const noexcept { return yielded_; }

    /// Concise summary line for shutdown diagnostics (empty when no swaps occurred).
    std::string report() const;

private:
    uint64_t swaps_done_ = 0;
    uint64_t bytes_swapped_ = 0;
    uint64_t gaps_used_ = 0;
    uint64_t yielded_ = 0;
};

}  // namespace strata::core
