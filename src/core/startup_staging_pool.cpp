// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/startup_staging_pool.cpp - shared startup pinned staging pool and pipelined ExpertCache bulk fill.
#include "strata/core/startup_staging_pool.hpp"

#include "strata/core/device.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pinned_copy.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core {
namespace {

std::mutex g_pool_mu;
std::map<int, StartupStagingPool*> g_active_pools;

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

size_t env_pool_bytes(size_t fallback) {
    const char* v = strata::env_get("STARTUP_POOL_MIB");
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long long mib = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || mib < 0) return fallback;
    if (mib == 0) return 0;
    return (size_t) std::min<long long>(mib, 512) << 20;
}

}  // namespace

StartupStagingPool::~StartupStagingPool() { release(); }

bool StartupStagingPool::open(size_t want_bytes, size_t want_events) {
    release();
    const size_t target = env_pool_bytes(want_bytes);
    if (target == 0) return false;
    const int dev = current_device();
    size_t got_bytes = 0;
    for (size_t try_b = target; try_b >= (16u << 20); try_b /= 2) {
        if (strata::gpu::alloc_host(&slab_, try_b)) {
            got_bytes = try_b;
            break;
        }
        if (try_b == (16u << 20)) break;
    }
    if (slab_ == nullptr) return false;
    slab_bytes_ = got_bytes;
    dev_ = dev;
    events_.reserve(want_events);
    for (size_t i = 0; i < want_events; ++i) {
        strata::gpu::Event* ev = nullptr;
        if (!strata::gpu::event_create(&ev, false)) break;
        events_.push_back(ev);
    }
    if (events_.size() < 2) {
        release();
        return false;
    }
    return true;
}

void StartupStagingPool::release() {
    if (dev_ >= 0 && (slab_ != nullptr || !events_.empty())) {
        const OnDevice on(dev_);
        (void) strata::gpu::stream_sync(nullptr);
        for (strata::gpu::Event* ev : events_)
            if (ev != nullptr) strata::gpu::event_destroy(ev);
        if (slab_ != nullptr) strata::gpu::free(slab_);
    }
    events_.clear();
    slab_ = nullptr;
    slab_bytes_ = 0;
    dev_ = -1;
}

StartupStagingPool* StartupStagingPool::active_for_current_device() {
    const int dev = current_device();
    std::lock_guard<std::mutex> lk(g_pool_mu);
    const auto it = g_active_pools.find(dev);
    return (it != g_active_pools.end() && it->second != nullptr && it->second->valid()) ? it->second : nullptr;
}

StartupStagingScope::StartupStagingScope(size_t want_bytes, size_t want_events) {
    dev_ = current_device();
    if (pool_.open(want_bytes, want_events)) {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        prev_ = g_active_pools[dev_];
        g_active_pools[dev_] = &pool_;
        registered_ = true;
    }
}

StartupStagingScope::~StartupStagingScope() { release(); }

void StartupStagingScope::release() {
    if (registered_) {
        std::lock_guard<std::mutex> lk(g_pool_mu);
        if (g_active_pools[dev_] == &pool_) {
            if (prev_ != nullptr) g_active_pools[dev_] = prev_;
            else g_active_pools.erase(dev_);
        }
        registered_ = false;
        prev_ = nullptr;
    }
    pool_.release();
}

bool fill_slots_pipeline(ExpertCache& cache, const std::vector<PipelineFillItem>& items, ExpertSource* src,
                         std::string& err, uint64_t* bytes_out) {
    if (items.empty()) return true;
    if (src == nullptr) {
        err = "fill_slots_pipeline: null expert source";
        return false;
    }
    const auto& lay = strata::kernels::cpu::expert_layout();
    struct StageJob {
        PipelineFillItem item;
        const uint8_t* blob = nullptr;
        int64_t nb = 0;
        bool transient = false;
    };
    std::vector<ExpertCache::BatchFill> direct;
    std::vector<StageJob> staged;
    direct.reserve(items.size());
    bool any_transient = false;
    int64_t max_nb = 0;
    for (const PipelineFillItem& it : items) {
        const int64_t nb = (int64_t) lay.blob_bytes(it.layer, it.expert);
        const bool tr = src->transient(it.layer, it.expert);
        const uint8_t* b = tr ? nullptr : src->blob(it.layer, it.expert);
        if (!tr && b == nullptr) {
            err = "fill_slots_pipeline: null host blob";
            return false;
        }
        if (!tr && (src->pinned(it.layer, it.expert) || strata::gpu::is_host_usm(b))) {
            direct.push_back({it.slot, b, nb});
        } else {
            any_transient = any_transient || tr;
            max_nb = std::max(max_nb, nb);
            staged.push_back({it, b, nb, tr});
        }
        if (bytes_out != nullptr) *bytes_out += (uint64_t) nb;
    }
    if (!direct.empty() && !cache.fill_slots_queued_batch(direct, err)) return false;
    if (staged.empty()) return cache.sync_queued(err);

    // Sort non-transient mapped blobs by ascending host address (= file offset) for sequential OS read-ahead.
    if (!any_transient && staged.size() > 1) {
        std::stable_sort(staged.begin(), staged.end(),
                         [](const StageJob& a, const StageJob& b) { return a.blob < b.blob; });
    }

    const size_t stride = ((size_t) max_nb + 63u) & ~size_t{63};
    struct Guard {
        void* slab = nullptr;
        bool owns_s = false;
        std::vector<strata::gpu::Event*> evs;
        bool owns_e = false;
        bool dma_issued = false;
        ~Guard() {
            if (dma_issued) (void) strata::gpu::stream_sync(nullptr);
            if (owns_e)
                for (strata::gpu::Event* e : evs)
                    if (e != nullptr) strata::gpu::event_destroy(e);
            if (owns_s && slab != nullptr) strata::gpu::free(slab);
        }
    } guard;
    size_t S = 0;

    if (StartupStagingPool* pool = StartupStagingPool::active_for_current_device();
        pool != nullptr && pool->slab_bytes() > 64u && stride > 0) {
        const size_t fit = (pool->slab_bytes() - 64u) / stride;
        const size_t ev_fit = pool->events().size();
        if (fit >= 4 && ev_fit >= 4) {
            S = std::min<size_t>({fit, ev_fit, staged.size(), size_t{32}});
            guard.slab = pool->slab();
            guard.evs.assign(pool->events().begin(), pool->events().begin() + (std::ptrdiff_t) S);
        }
    }

    if (S == 0 && stride > 0 && staged.size() >= 2) {
        const size_t want_s = std::min<size_t>(staged.size(), size_t{16});
        for (size_t try_s = want_s; try_s >= 4; try_s /= 2) {
            if (try_s <= (std::numeric_limits<size_t>::max() - 64u) / stride &&
                strata::gpu::alloc_host(&guard.slab, try_s * stride + 64u)) {
                guard.owns_s = true;
                S = try_s;
                break;
            }
        }
        if (S > 0) {
            guard.evs.reserve(S);
            guard.owns_e = true;
            for (size_t i = 0; i < S; ++i) {
                strata::gpu::Event* ev = nullptr;
                if (!strata::gpu::event_create(&ev, false)) break;
                guard.evs.push_back(ev);
            }
            if (guard.evs.size() < S) {
                S = 0;
            }
        }
    }

    // Fallback: single-slot synchronous copy when pinned staging memory/events are unavailable.
    if (S < 4) {
        std::vector<uint8_t> tmp((size_t) max_nb);
        void* one_pin = nullptr;
        const bool got_pin = strata::gpu::alloc_host(&one_pin, (size_t) max_nb);
        uint8_t* dst = got_pin ? static_cast<uint8_t*>(one_pin) : tmp.data();
        for (const StageJob& j : staged) {
            if (j.transient) {
                if (!src->copy_blob(j.item.layer, j.item.expert, dst)) {
                    if (got_pin) strata::gpu::free(one_pin);
                    err = "fill_slots_pipeline: copy_blob failed";
                    return false;
                }
            } else {
                strata::kernels::cpu::copy_to_pinned(dst, j.blob, (size_t) j.nb, got_pin);
            }
            if (!cache.fill_slot_blocking(j.item.slot, dst, err, j.nb)) {
                if (got_pin) strata::gpu::free(one_pin);
                return false;
            }
        }
        if (got_pin) strata::gpu::free(one_pin);
        return cache.sync_queued(err);
    }

    uint8_t* const stage_base =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(guard.slab) + 63u) & ~uintptr_t{63});
    auto& events = guard.evs;
    const int64_t N = (int64_t) staged.size();
    const int64_t Si = (int64_t) S;
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t W = any_transient ? 1u : (size_t) std::clamp(hw / 4u, 2u, 4u);
    const int64_t F = std::clamp<int64_t>(Si / 2, 2, Si - 2);
    const int64_t B = std::clamp<int64_t>(4, 1, std::min<int64_t>(F, Si - F + 1));

    std::vector<std::atomic<int64_t>> ticket(S), filled(S);
    for (size_t s = 0; s < S; ++s) {
        ticket[s].store((int64_t) s, std::memory_order_relaxed);
        filled[s].store(-1, std::memory_order_relaxed);
    }
    std::atomic<bool> stop{false};
    std::atomic<bool> copy_failed{false};
    std::atomic<int64_t> next_k{0};

    struct WorkerJoin {
        std::atomic<bool>& stop_flag;
        std::vector<std::thread> threads;
        ~WorkerJoin() {
            stop_flag.store(true, std::memory_order_release);
            for (std::thread& t : threads)
                if (t.joinable()) t.join();
        }
    } wjoin{stop, {}};

    auto worker = [&]() {
        for (;;) {
            const int64_t k = next_k.fetch_add(1, std::memory_order_relaxed);
            if (k >= N || stop.load(std::memory_order_acquire)) return;
            const size_t s = (size_t) (k % Si);
            for (unsigned spin = 0; ticket[s].load(std::memory_order_acquire) != k; ++spin) {
                if (stop.load(std::memory_order_acquire)) return;
                if (spin < 64) cpu_pause();
                else std::this_thread::yield();
            }
            const StageJob& j = staged[(size_t) k];
            uint8_t* dst = stage_base + s * stride;
            if (j.transient) {
                if (!src->copy_blob(j.item.layer, j.item.expert, dst)) {
                    copy_failed.store(true, std::memory_order_release);
                    stop.store(true, std::memory_order_release);
                    return;
                }
            } else {
                strata::kernels::cpu::copy_to_pinned(dst, j.blob, (size_t) j.nb, true);
            }
            filled[s].store(k, std::memory_order_release);
        }
    };

    const size_t use_w = std::min<size_t>(W, (size_t) N);
    wjoin.threads.reserve(use_w);
    for (size_t i = 0; i < use_w; ++i) wjoin.threads.emplace_back(worker);

    std::vector<bool> has_ev(S, false);
    int64_t next_rel = 0;
    for (int64_t k = 0; k < N; ++k) {
        const size_t s = (size_t) (k % Si);
        for (unsigned spin = 0; filled[s].load(std::memory_order_acquire) != k; ++spin) {
            if (copy_failed.load(std::memory_order_acquire)) {
                err = "fill_slots_pipeline: copy_blob failed";
                return false;
            }
            if (spin < 64) cpu_pause();
            else std::this_thread::yield();
        }
        const StageJob& j = staged[(size_t) k];
        guard.dma_issued = true;
        if (!cache.fill_slot_queued(j.item.slot, stage_base + s * stride, err, j.nb)) return false;
        const bool is_tail = (B == 1) || (k % B == B - 1) || (k == N - 1);
        if (is_tail) {
            if (!strata::gpu::event_record(events[s], nullptr)) {
                err = std::string("fill_slots_pipeline: event_record failed: ") + strata::gpu::last_error();
                return false;
            }
            has_ev[s] = true;
        }
        if (k + 1 >= F) {
            const int64_t done_k = k + 1 - F;
            if (B == 1) {
                const size_t ds = (size_t) (done_k % Si);
                if (has_ev[ds]) {
                    if (!strata::gpu::event_sync(events[ds])) {
                        err = std::string("fill_slots_pipeline: event_sync failed: ") + strata::gpu::last_error();
                        return false;
                    }
                    has_ev[ds] = false;
                }
                ticket[ds].store(done_k + Si, std::memory_order_release);
                next_rel = done_k + 1;
            } else {
                while (next_rel <= done_k) {
                    const int64_t tail = std::min<int64_t>(next_rel + B - 1, N - 1);
                    if (tail > done_k) break;
                    const size_t ts = (size_t) (tail % Si);
                    if (has_ev[ts]) {
                        if (!strata::gpu::event_sync(events[ts])) {
                            err = std::string("fill_slots_pipeline: event_sync failed: ") + strata::gpu::last_error();
                            return false;
                        }
                        has_ev[ts] = false;
                    }
                    for (int64_t kk = next_rel; kk <= tail; ++kk)
                        ticket[(size_t) (kk % Si)].store(kk + Si, std::memory_order_release);
                    next_rel = tail + 1;
                }
            }
        }
    }
    if (!cache.sync_queued(err)) return false;
    guard.dma_issued = false;
    return true;
}

}  // namespace strata::core
