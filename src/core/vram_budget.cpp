// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vram_budget.cpp - unified per-device prefill temporary VRAM budget manager (W0-3 contract).
#include "strata/core/vram_budget.hpp"

#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <mutex>

namespace strata::core {

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kDefaultReserveFloor = 192ull * kMiB;
constexpr uint64_t kDefaultReserveCeil = 768ull * kMiB;

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    if (a <= 1) return v;
    const uint64_t rem = v % a;
    return rem == 0 ? v : v + (a - rem);
}

bool is_aux_slot(BudgetSlot s) noexcept {
    return s == BudgetSlot::AuxIqrScratch || s == BudgetSlot::AuxW8Fp8Scratch || s == BudgetSlot::AuxGdnChunk ||
           s == BudgetSlot::AuxPromptAttn;
}

}  // namespace

struct PrefillVramBudget::Impl {
    struct Entry {
        void* ptr = nullptr;
        uint64_t bytes = 0;
        bool external = false;
    };

    explicit Impl(int ord) : ordinal(ord) {}

    ~Impl() {
        // Owned allocations are freed when the process tears down if still live.
        for (auto& e : slots) {
            if (!e.external && e.ptr != nullptr) {
                try {
                    const OnDevice on(ordinal);
                    gpu::free(e.ptr);
                } catch (...) {
                    // Destructor must not throw during runtime teardown.
                }
                e.ptr = nullptr;
                e.bytes = 0;
            }
        }
    }

    uint64_t reserved_sum_locked() const noexcept {
        uint64_t sum = 0;
        for (const auto& e : slots) sum += e.bytes;
        return sum;
    }

    void query_effective_locked(uint64_t& free_eff, uint64_t& total_eff, uint64_t& max_alloc_eff,
                                bool& is_uma) const {
        const OnDevice on(ordinal);
        size_t fb = 0, tb = 0;
        if (gpu::mem_info(&fb, &tb)) {
            free_eff = static_cast<uint64_t>(fb);
            total_eff = static_cast<uint64_t>(tb);
        } else {
            free_eff = 0;
            total_eff = 0;
        }
        max_alloc_eff = max_alloc_bytes();
        is_uma = integrated_gpu(Runtime::at(ordinal).device());
    }

    void free_entry_locked(Entry& e, void* stream) {
        if (e.external) {
            e.ptr = nullptr;
            e.bytes = 0;
            e.external = false;
            return;
        }
        if (e.ptr != nullptr) {
            const OnDevice on(ordinal);
            if (stream != nullptr) (void) gpu::stream_sync(stream);
            else (void) gpu::device_sync();
            gpu::free(e.ptr);
            graph_epoch_bump();
            e.ptr = nullptr;
            e.bytes = 0;
        }
    }

    int ordinal = 0;
    mutable std::mutex mu;
    bool configured = false;
    uint64_t pool_bytes = 0;
    uint64_t reserve_eff = 0;
    bool tight = false;
    bool integrated = false;
    std::array<Entry, static_cast<size_t>(BudgetSlot::Count)> slots{};
};

PrefillVramBudget::PrefillVramBudget(int ordinal) : impl_(new Impl(ordinal)) {}

PrefillVramBudget::~PrefillVramBudget() { delete impl_; }

PrefillVramBudget& PrefillVramBudget::for_device(int ordinal) {
    struct Deleter {
        void operator()(PrefillVramBudget* p) const noexcept { delete p; }
    };
    static std::mutex g_mu;
    static std::map<int, std::unique_ptr<PrefillVramBudget, Deleter>> g_map;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_map.find(ordinal);
    if (it == g_map.end()) {
        std::unique_ptr<PrefillVramBudget, Deleter> p(new PrefillVramBudget(ordinal));
        it = g_map.emplace(ordinal, std::move(p)).first;
    }
    return *it->second;
}

void PrefillVramBudget::configure(uint64_t pool_bytes, uint64_t reserve_eff, bool tight, bool integrated) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->configured = true;
    impl_->pool_bytes = pool_bytes;
    impl_->reserve_eff = reserve_eff;
    impl_->tight = tight;
    impl_->integrated = integrated;
}

BudgetGrant PrefillVramBudget::acquire(BudgetSlot slot, uint64_t want_bytes, uint64_t min_bytes, uint64_t align_bytes,
                                       void* stream) {
    const size_t idx = static_cast<size_t>(slot);
    if (idx >= static_cast<size_t>(BudgetSlot::Count) || want_bytes == 0) return {};

    std::lock_guard<std::mutex> lk(impl_->mu);
    auto& e = impl_->slots[idx];

    const uint64_t want_aligned = align_up(want_bytes, align_bytes);
    const uint64_t min_aligned = align_up(std::min(min_bytes, want_bytes), align_bytes);

    // Reuse existing owned buffer if it already satisfies the request and stays within current max_alloc/budget.
    if (!e.external && e.ptr != nullptr && e.bytes >= want_aligned) {
        return {e.ptr, e.bytes};
    }

    uint64_t free_eff = 0, total_eff = 0, max_alloc_eff = 0;
    bool is_uma = false;
    impl_->query_effective_locked(free_eff, total_eff, max_alloc_eff, is_uma);

    // Current free headroom includes whatever this slot already owns (we will free it before reallocating).
    const uint64_t own_bytes = (!e.external && e.ptr != nullptr) ? e.bytes : 0;
    const uint64_t other_reserved = impl_->reserved_sum_locked() - e.bytes;

    uint64_t res_eff = impl_->configured
                           ? impl_->reserve_eff
                           : vram_room(total_eff, 1, kDefaultReserveFloor, kDefaultReserveCeil);
    const uint64_t live_avail = (free_eff + own_bytes > res_eff) ? (free_eff + own_bytes - res_eff) : 0;

    uint64_t pool_rem = live_avail;
    if (impl_->configured) {
        const uint64_t cfg_rem = (impl_->pool_bytes > other_reserved) ? (impl_->pool_bytes - other_reserved) : 0;
        pool_rem = std::min(pool_rem, cfg_rem);
    }

    // W0-3 Tier 5 Aux* cap: <= min(max_alloc_eff, 0.50 * B_rem) so auxiliary scratch never starves primary tiers.
    uint64_t cap = std::min(max_alloc_eff, pool_rem);
    if (is_aux_slot(slot)) {
        cap = std::min(cap, pool_rem / 2);
    }

    if (cap < min_aligned || cap == 0) {
        return {};
    }

    uint64_t target = std::min(want_aligned, cap);
    if (align_bytes > 1) target = (target / align_bytes) * align_bytes;
    if (target < min_aligned) return {};

    // Free old allocation before growing/shrinking, syncing queue and bumping graph epoch.
    if (!e.external && e.ptr != nullptr) {
        impl_->free_entry_locked(e, stream);
    }

    const OnDevice on(impl_->ordinal);
    while (target >= min_aligned && target > 0) {
        void* p = gpu::alloc_device(static_cast<size_t>(target));
        if (p != nullptr) {
            e.ptr = p;
            e.bytes = target;
            e.external = false;
            return {e.ptr, e.bytes};
        }
        if (target == min_aligned) break;
        const uint64_t next = target / 2;
        target = next < min_aligned ? min_aligned : align_up(next, align_bytes);
        if (target > cap) break;
    }
    return {};
}

bool PrefillVramBudget::reserve_external(BudgetSlot slot, uint64_t bytes) {
    const size_t idx = static_cast<size_t>(slot);
    if (idx >= static_cast<size_t>(BudgetSlot::Count)) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto& e = impl_->slots[idx];
    if (!e.external && e.ptr != nullptr) impl_->free_entry_locked(e, nullptr);
    const uint64_t other = impl_->reserved_sum_locked() - e.bytes;
    if (impl_->configured && other + bytes > impl_->pool_bytes) return false;
    e.ptr = nullptr;
    e.bytes = bytes;
    e.external = true;
    return true;
}

void PrefillVramBudget::release(BudgetSlot slot, void* stream) {
    const size_t idx = static_cast<size_t>(slot);
    if (idx >= static_cast<size_t>(BudgetSlot::Count)) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->free_entry_locked(impl_->slots[idx], stream);
}

uint64_t PrefillVramBudget::reclaim_optional(uint64_t need_bytes, void* stream) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    constexpr BudgetSlot kOrder[] = {
        BudgetSlot::AuxIqrScratch,    BudgetSlot::AuxW8Fp8Scratch,  BudgetSlot::AuxGdnChunk,
        BudgetSlot::AuxPromptAttn,    BudgetSlot::KvStageDoubleBuf, BudgetSlot::SplitKWorkspace,
        BudgetSlot::CublasLtWorkspace,
    };
    uint64_t freed = 0;
    for (BudgetSlot s : kOrder) {
        auto& e = impl_->slots[static_cast<size_t>(s)];
        if (!e.external && e.ptr != nullptr) {
            const uint64_t b = e.bytes;
            impl_->free_entry_locked(e, stream);
            freed += b;
            if (need_bytes > 0 && freed >= need_bytes) break;
        }
    }
    return freed;
}

BudgetSnapshot PrefillVramBudget::snapshot() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    BudgetSnapshot snap{};
    bool is_uma = false;
    impl_->query_effective_locked(snap.free_eff, snap.total_eff, snap.max_alloc_eff, is_uma);
    snap.reserve_eff = impl_->configured
                           ? impl_->reserve_eff
                           : vram_room(snap.total_eff, 1, kDefaultReserveFloor, kDefaultReserveCeil);
    snap.pool_bytes = impl_->configured ? impl_->pool_bytes
                                        : (snap.free_eff > snap.reserve_eff ? snap.free_eff - snap.reserve_eff : 0);
    snap.reserved_total = impl_->reserved_sum_locked();
    snap.tight = impl_->tight;
    snap.integrated = impl_->configured ? impl_->integrated : is_uma;
    return snap;
}

}  // namespace strata::core
