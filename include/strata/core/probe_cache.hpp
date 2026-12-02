// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include "strata/core/tune_cache.hpp"

namespace strata::core {

inline bool probe_load(sycl::queue& q, std::string_view domain, std::string_view key, std::span<int64_t> values) {
    if (const auto found = TuneCache(q).get(domain, key)) return parse_tune_fields(*found, values);
    return false;
}

inline void probe_save(sycl::queue& q, std::string_view domain, std::string_view key, std::string_view values) {
    TuneCache cache(q);
    cache.put(domain, key, values);
    cache.flush();
}

}  // namespace strata::core
