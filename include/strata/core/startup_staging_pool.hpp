// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/startup_staging_pool.hpp - shared pinned host slab and reusable GPU event pool for startup loaders.
#pragma once

#include "strata/core/gpu.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class ExpertCache;
class ExpertSource;

/// Reusable pinned host staging slab and GPU event table shared across startup upload phases (NativeDense weight
/// loading, ExpertCache initial profile/tier fill) on one device, then released before serving begins so no pinned
/// RAM or driver events stay resident during inference.
class StartupStagingPool {
public:
    StartupStagingPool() = default;
    ~StartupStagingPool();
    StartupStagingPool(const StartupStagingPool&) = delete;
    StartupStagingPool& operator=(const StartupStagingPool&) = delete;

    /// Allocates up to `want_bytes` (default 64 MiB, overridden by XESTRATA_STARTUP_POOL_MIB; 0 disables) and
    /// `want_events` reusable non-timing GPU events on the current device.  Falls back to smaller slabs if the driver
    /// refuses the full size; returns false without partial leaks if even the smallest slab cannot be allocated.
    bool open(size_t want_bytes = 64u << 20, size_t want_events = 32);
    void release();

    bool valid() const { return slab_ != nullptr && slab_bytes_ > 0; }
    int device() const { return dev_; }
    void* slab() const { return slab_; }
    size_t slab_bytes() const { return slab_bytes_; }
    const std::vector<strata::gpu::Event*>& events() const { return events_; }

    /// Active pool for the current device (null if no StartupStagingScope is open on this device).
    static StartupStagingPool* active_for_current_device();

private:
    friend class StartupStagingScope;
    void* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    std::vector<strata::gpu::Event*> events_;
    int dev_ = -1;
};

/// RAII scope that opens a StartupStagingPool on the current device (best-effort; never fatal if pinned memory is
/// unavailable) and releases it on scope exit or explicit release().
class StartupStagingScope {
public:
    explicit StartupStagingScope(size_t want_bytes = 64u << 20, size_t want_events = 32);
    ~StartupStagingScope();
    StartupStagingScope(const StartupStagingScope&) = delete;
    StartupStagingScope& operator=(const StartupStagingScope&) = delete;

    StartupStagingPool& pool() { return pool_; }
    void release();

private:
    StartupStagingPool pool_;
    StartupStagingPool* prev_ = nullptr;
    int dev_ = -1;
    bool registered_ = false;
};

struct PipelineFillItem {
    int64_t layer = 0;
    int64_t expert = 0;
    int32_t slot = -1;
};

/// Shared pipelined bulk fill for ExpertCache (used by both generate.cpp and PlainModel): directly copyable
/// (pinned / host USM) blobs are submitted via `fill_slots_queued_batch`; unpinned mmap blobs are sorted in
/// ascending host-address (file-offset) order and staged with parallel non-temporal copies into a borrowed
/// StartupStagingPool slab (or a temporary pinned slab) with batched event synchronization.
bool fill_slots_pipeline(ExpertCache& cache, const std::vector<PipelineFillItem>& items, ExpertSource* src,
                         std::string& err, uint64_t* bytes_out = nullptr);

}  // namespace strata::core
