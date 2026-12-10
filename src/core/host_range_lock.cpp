// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/host_range_lock.cpp - OS page-lock hook for parked conversations' host K/V buffers.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace strata::core {
namespace {

// A refused or partial page lock is non-fatal (unlocked pages stay pageable), but logging the stop reason helps
// diagnose swap refaulting. Rate-limited to at most once every ten seconds across all ranges and parks.
void note_short_lock(size_t asked, size_t got, const std::string& note) {
    static std::atomic<int64_t> last{std::numeric_limits<int64_t>::min() / 2};
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    int64_t prev = last.load(std::memory_order_relaxed);
    if (now - prev < 10 || !last.compare_exchange_strong(prev, now)) return;
    std::fprintf(stderr, "xestrata serve: conversation cache: page lock took %zu of %zu MiB (%s)\n",
                 got >> 20, asked >> 20, note.c_str());
}

size_t lock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return 0;
    const strata::platform::LockResult r = strata::platform::lock_resident(const_cast<void*>(p), bytes);
    if (r.locked_bytes < bytes) note_short_lock(bytes, r.locked_bytes, r.note);
    return static_cast<size_t>(r.locked_bytes);
}

void unlock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    strata::platform::unlock_resident(const_cast<void*>(p), bytes);
}

}  // namespace

const HostRangeLock kMlockRange = {lock_range, unlock_range};

size_t conversation_lock_cap(size_t budget, size_t already_locked, uint64_t reserve_bytes) {
    if (budget == 0) return 0;
    // Re-read available RAM on each park rather than fixing the ceiling at startup: an engine starting beside an
    // outgoing one sees the machine's tightest instant, and a fixed cap would leave the tier pageable for the whole
    // run. Parked K/V buffers are anonymous memory (unevictable once mlocked), so they are already charged against
    // MemAvailable and cgroup memory.current (never credited as evictable file cache and not counted in RssFile).
    const auto mem = sample_host_memory();
    if (!mem) return budget;   // unknown telemetry: ask up to the tier budget and let the OS refuse what cannot fit
    uint64_t avail = mem->available;
    const uint64_t cma = strata::platform::cma_free_bytes();
    if (cma > 0 && mem->mem_available > 0) {
        const uint64_t host_pinnable = mem->mem_available > cma ? mem->mem_available - cma : 0;
        avail = std::min(avail, host_pinnable);
    }
    const uint64_t floor = std::max(reserve_bytes, detail::ram_reserve_bytes());
    const uint64_t spare = avail > floor ? avail - floor : 0;
    const uint64_t cap =
        spare > std::numeric_limits<uint64_t>::max() - already_locked ? std::numeric_limits<uint64_t>::max()
                                                                      : already_locked + spare;
    return cap < budget ? static_cast<size_t>(cap) : budget;
}

void ConversationCache::enable_default_lock(uint64_t reserve_bytes) {
    if (!enabled()) return;
    set_lock(&kMlockRange, [this, reserve_bytes] {
        return conversation_lock_cap(budget_, locked_, reserve_bytes);
    });
}

}  // namespace strata::core
