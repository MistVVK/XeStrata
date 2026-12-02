// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include "strata/core/gpu.hpp"

#include <memory>
#include <vector>

namespace strata::core {

enum class FreezeState : uint8_t { Freezing, FrozenInVram, ReadyHost, Failed, Discarded };

struct StateSpan {
    const void* dev = nullptr;
    size_t bytes = 0;
    uint8_t typesize = 0;
    bool volatile_state = true;
    bool host_mem = false;
    // A serialized part may straddle the last complete page. Only the prefix is immutable.
    size_t stable_prefix = 0;
    // Consecutive parts of the same allocation can share a single D2D freeze, without changing the host layout.
    const void* slab = nullptr;
    size_t slab_bytes = 0;
};

struct AsyncSnapshotRecord;

class AsyncSnapshotHandle {
public:
    explicit operator bool() const noexcept;
    int64_t tokens() const noexcept;
    size_t total_bytes() const noexcept;
    FreezeState state() const noexcept;
    bool wait_host_ready(std::string& err) const;
    // Uses the original compute stream; D2D reads and subsequent writes to a reused slot are ordered on that stream.
    bool try_restore_from_vram(const std::vector<void*>& dst_ptrs, gpu::Stream cs, std::string& err) const;
    const std::vector<std::vector<uint8_t>>& host_parts() const;
    const std::vector<uint8_t>& typesizes() const;
    void discard() noexcept;
    static AsyncSnapshotHandle from_host(int64_t tokens, std::vector<std::vector<uint8_t>> parts,
                                        std::vector<uint8_t> typesizes);

private:
    std::shared_ptr<AsyncSnapshotRecord> rec_;
    friend class StateFreezePool;
};

// Called on the engine's control thread. Only the D2H worker writes host parts before ReadyHost is published.
class StateFreezePool {
public:
    explicit StateFreezePool(int device_ordinal);
    ~StateFreezePool();
    StateFreezePool(const StateFreezePool&) = delete;
    StateFreezePool& operator=(const StateFreezePool&) = delete;

    AsyncSnapshotHandle freeze_async(int64_t tokens, const std::vector<StateSpan>& spans,
                                     gpu::Stream compute_stream, uint64_t kv_gen, std::string& err);
    bool barrier_before_kv_mutate(uint64_t kv_gen, std::string& err);
    void cancel_and_join_all() noexcept;
    size_t release_idle_vram() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core
