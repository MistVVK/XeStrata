// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/visit_schedule.hpp - model-agnostic physical-layer to visit schedule & per-visit state separation
// (Stage 3 A4): maps N physical layers (shared read-only weights) to V visits (independent mutable KV / ShortConv /
// QSA indexer states) purely from run-time metadata, with zero baked layer numbers.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct VisitEntry {
    int32_t visit = 0;        ///< mutable state slot index [0, n_visits)
    int32_t phys_layer = 0;   ///< shared physical weight layer index [0, n_phys_layers)
    int32_t loop_pass = 0;    ///< 0 for first visit to this phys_layer, 1 for second, ...
    bool full_attn = false;   ///< true: full-context attention (eligible for QSA indexer); false: sliding window
    int32_t full_idx = -1;    ///< compact index in [0, n_full_visits) when full_attn, else -1
};

struct VisitSchedule {
    int32_t n_phys_layers = 0;
    int32_t n_full_visits = 0;
    std::vector<VisitEntry> visits;

    /// Builds a schedule from run-time `layer_phys[v]` (physical layer index per visit) and `phys_full[p]` (whether
    /// physical layer `p` is full attention).  Returns false with `err` on invalid indices.
    bool build(int32_t phys_layers, const std::vector<int32_t>& layer_phys, const std::vector<uint8_t>& phys_full,
               std::string& err) {
        visits.clear();
        n_phys_layers = phys_layers;
        n_full_visits = 0;
        if (phys_layers <= 0 || layer_phys.empty() || (int32_t) phys_full.size() != phys_layers) {
            err = "VisitSchedule: invalid physical layer count or metadata length";
            return false;
        }
        std::vector<int32_t> seen((size_t) phys_layers, 0);
        visits.reserve(layer_phys.size());
        for (size_t v = 0; v < layer_phys.size(); ++v) {
            const int32_t p = layer_phys[v];
            if (p < 0 || p >= phys_layers) {
                err = "VisitSchedule: layer_phys out of range at visit " + std::to_string(v);
                return false;
            }
            const bool is_full = phys_full[(size_t) p] != 0;
            const int32_t fidx = is_full ? n_full_visits++ : -1;
            visits.push_back(VisitEntry{(int32_t) v, p, seen[(size_t) p]++, is_full, fidx});
        }
        return true;
    }

    int32_t n_visits() const { return (int32_t) visits.size(); }
    int32_t n_swa_visits() const { return n_visits() - n_full_visits; }
    const VisitEntry& at(int32_t visit) const { return visits[(size_t) visit]; }
};

/// Per-visit mutable state cursor (KV length & rollback ring position), strictly indexed by `visit` (never `phys_layer`)
/// so repeated visits through a looped physical layer never overwrite each other's state.
struct VisitStateCursor {
    std::vector<int32_t> kv_len;
    std::vector<int32_t> conv_pos;

    void reset(int32_t n_visits) {
        kv_len.assign((size_t) (n_visits > 0 ? n_visits : 0), 0);
        conv_pos.assign((size_t) (n_visits > 0 ? n_visits : 0), 0);
    }

    void advance_visit(int32_t visit, int32_t n_tokens) {
        kv_len[(size_t) visit] += n_tokens;
        conv_pos[(size_t) visit] += n_tokens;
    }

    void rollback_all(int32_t new_len) {
        for (int32_t& l : kv_len) l = new_len;
        for (int32_t& c : conv_pos) c = new_len;
    }
};

}  // namespace strata::core
