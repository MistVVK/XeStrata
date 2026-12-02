// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include "strata/core/probe_cache.hpp"
#include "strata/spec/wide_copy.hpp"

#include <cmath>

namespace strata::core {

// Do not reuse a bitwise verification result across models, even when all their shapes match.
inline std::string wide_probe_key(uint64_t fp, int max_t, std::string_view kv, uint64_t cvec) {
    return std::to_string(fp) + ',' + std::to_string(max_t) + ',' + std::string(kv) + ',' + std::to_string(cvec);
}

template <typename Queue>
bool load_wide_probe(Queue& q, const std::string& key, int max_t, spec::WideCalibResult& result) {
    if (key.empty()) return false;
    int64_t v[6]{};
    if (!probe_load(q, "probe.wide_copy", key, v) ||
        (v[0] != 1 && v[0] != 4 && v[0] != 8 && v[0] != max_t) || v[0] > max_t ||
        v[1] < 0 || v[1] > 7 || (v[0] == 1 && v[1] != 0)) return false;
    for (size_t i = 0; i < 4; ++i)
        if (v[i + 2] < (v[1] != 0 ? 50 : 0) || v[i + 2] > 600'000'000) return false;
    result.calibrated = true;
    result.max_exact_width = (int) v[0];
    result.width_mask = (uint32_t) v[1];
    for (size_t i = 0; i < 4; ++i) result.t_ms[i] = (double) v[i + 2] / 1000.0;
    return true;
}

template <typename Queue>
void save_wide_probe(Queue& q, const std::string& key, const spec::WideCalibResult& r) {
    if (key.empty() || !r.calibrated) return;
    for (double t : r.t_ms) if (!std::isfinite(t) || t < 0.0 || t > 600000.0) return;
    probe_save(q, "probe.wide_copy", key, tune_fields({r.max_exact_width, r.width_mask,
        std::llround(r.t_ms[0] * 1000.0), std::llround(r.t_ms[1] * 1000.0),
        std::llround(r.t_ms[2] * 1000.0), std::llround(r.t_ms[3] * 1000.0)}));
}

}  // namespace strata::core
