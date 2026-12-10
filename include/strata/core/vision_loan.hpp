// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vision_loan.hpp - pure host-only planning and safety guards for Dynamic Vision Loan.
//
// Determines which tail slots of ExpertCache may be temporarily lent to the in-engine vision encoder without losing
// any VRAM-only expert (every occupied lent slot must have a restorable RAM copy), and packs the encoder's weight
// chunks and activation scratch across one contiguous span (Tier 1 / single-alloc) or multiple device pieces
// (Tier 2/3 USM elastic pieces or iGPU set_max_piece allocations).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::core {

/// Lowest cache slot in `[0, live)` from which every slot `[floor, live)` is either empty or holds an expert with a
/// RAM copy (`in_ram[i] != 0`) so refill restores it from RAM without SSD reads or data loss.
/// Only rows `[row0, row1)` of `slot_of` and `in_ram` are inspected (for layer splits where each card owns a slice of
/// layers and its own cache slot numbering).  An empty `in_ram` means every expert is RAM-backed (floor = 0).
inline int64_t image_lend_floor_rows(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                                     int64_t live, size_t row0, size_t row1) {
    int64_t floor = 0;
    if (live <= 0 || in_ram.empty()) return floor;
    const size_t end = std::min({row1, slot_of.size(), in_ram.size()});
    for (size_t i = row0; i < end; ++i) {
        const int64_t s = slot_of[i];
        if (s < 0 || s >= live) continue;
        if (in_ram[i] == 0) floor = std::max<int64_t>(floor, s + 1);
    }
    return std::min(floor, live);
}

/// Whole-table form of `image_lend_floor_rows`.
inline int64_t image_lend_floor(const std::vector<int32_t>& slot_of, const std::vector<uint8_t>& in_ram,
                                int64_t live) {
    return image_lend_floor_rows(slot_of, in_ram, live, 0, slot_of.size());
}

/// Placement of one contiguous tensor/chunk block inside a list of borrowed device spans.
struct ArenaBlockPlacement {
    size_t span_index = 0;
    uint64_t offset = 0;
};

/// Packs `block_sizes` (in order, each rounded up to `align` bytes) into `spans` (each `(ptr, bytes)`) without
/// splitting any block across a piece boundary.  Returns false if any block cannot fit in any span.
inline bool pack_arena_blocks(const std::vector<std::pair<uint8_t*, uint64_t>>& spans,
                              const std::vector<uint64_t>& block_sizes,
                              std::vector<ArenaBlockPlacement>& placements, uint64_t align = 256) {
    placements.clear();
    placements.reserve(block_sizes.size());
    if (align == 0) align = 1;
    auto round_up = [align](uint64_t v) -> uint64_t {
        return v == 0 ? 0 : ((v + align - 1) / align) * align;
    };
    std::vector<uint64_t> cursors(spans.size(), 0);
    for (const uint64_t raw_bytes : block_sizes) {
        if (raw_bytes == 0) {
            placements.push_back({0, 0});
            continue;
        }
        const uint64_t need = round_up(raw_bytes);
        bool placed = false;
        for (size_t s = 0; s < spans.size(); ++s) {
            if (spans[s].first == nullptr) continue;
            const uint64_t at = round_up(cursors[s]);
            if (at <= spans[s].second && need <= spans[s].second - at) {
                placements.push_back({s, at});
                cursors[s] = at + need;
                placed = true;
                break;
            }
        }
        if (!placed) {
            placements.clear();
            return false;
        }
    }
    return true;
}

/// Finds the highest `first_slot` in `[lend_floor, live_slots)` (borrowing the minimum tail slots) whose device spans
/// from `collect_spans(first_slot, spans)` can pack every block in `block_sizes`.
/// Returns `-1` (leaving `out_spans` empty) when even `[lend_floor, live_slots)` cannot fit all blocks.
template <class CollectSpans>
inline int64_t plan_vision_loan_slots(int64_t live_slots, int64_t lend_floor, CollectSpans&& collect_spans,
                                      const std::vector<uint64_t>& block_sizes,
                                      std::vector<std::pair<uint8_t*, uint64_t>>& out_spans, uint64_t align = 256) {
    out_spans.clear();
    if (live_slots <= 0 || lend_floor < 0 || lend_floor >= live_slots || block_sizes.empty()) return -1;
    std::vector<std::pair<uint8_t*, uint64_t>> spans;
    std::vector<ArenaBlockPlacement> placements;
    // Verify the full lendable range [lend_floor, live_slots) first so failure is O(1).
    collect_spans(lend_floor, spans);
    if (!pack_arena_blocks(spans, block_sizes, placements, align)) return -1;

    // Monotonic binary search: smaller first_slot exposes monotonically more (or equal) span bytes.
    int64_t lo = lend_floor;
    int64_t hi = live_slots - 1;
    int64_t best = lend_floor;
    out_spans = std::move(spans);
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (mid == best) {
            lo = mid + 1;
            continue;
        }
        std::vector<std::pair<uint8_t*, uint64_t>> cand;
        collect_spans(mid, cand);
        if (pack_arena_blocks(cand, block_sizes, placements, align)) {
            best = mid;
            out_spans = std::move(cand);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

}  // namespace strata::core
