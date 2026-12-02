// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include <sycl/queue.hpp>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace strata::core {

// Bump when a kernel's tuning choices, sample shapes or bucket boundaries change.
inline constexpr int kTuneSchemaRev = 1;

std::string tune_fields(std::initializer_list<int64_t> values);
bool parse_tune_fields(std::string_view text, std::span<int64_t> values) noexcept;

// Construct after discovering the probe's library candidates, off the dispatch fast path. Pass the assigned
// workspace caps when they differ from the baseline (64 MiB strip scratch, no cuBLASLt workspace).
// Entries are hints, not authority: callers must validate value ranges and current path support before use.
class TuneCache {
public:
    explicit TuneCache(sycl::queue& q, uint64_t gemm_scratch_cap_mib = 64, uint64_t cublaslt_ws_mib = 0) noexcept;

    std::optional<std::string> get(std::string_view domain, std::string_view key) const noexcept;
    void put(std::string_view domain, std::string_view key, std::string_view value) const noexcept;
    void flush() const noexcept;

private:
    struct Store;
    std::shared_ptr<Store> store_;
};

}  // namespace strata::core
