// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vram_budget.cpp - Single per-device prefill temporary VRAM budget manager (W0-3 contract).
#include "strata/core/vram_budget.hpp"

#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_profile.hpp"

#include <algorithm>

namespace strata::core {
namespace {

constexpr uint64_t kMib = 1ull << 20;
constexpr uint64_t kDefaultFloorBytes = 192ull << 20;

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    if (a <= 1) return v;
    const uint64_t rem = v % a;
    return rem == 0 ? v : v + (a - rem);
}

uint64_t align_down(uint64_t v, uint64_t a) noexcept {
    if (a <= 1) return v;
    return v - (v % a);
}

// Tie PrefillVramBudget lifetime to the device's Runtime compute queue so owned device allocations are released while
// the SYCL context is still alive and drained.
struct BudgetItem {
    explicit BudgetItem(sycl::queue& q) : budget(Runtime::of_queue(q).ordinal()) {}
    PrefillVramBudget budget;
};

}  // namespace

PrefillVramBudget::PrefillVramBudget(int ordinal) : ordinal_(ordinal) {}

PrefillVramBudget::~PrefillVramBudget() {
    std::lock_guard<std::mutex> lock(mu_);
    const OnDevice on(ordinal_);
    bool freed_any = false;
    for (auto& s : slots_) {
        if (s.owned && s.ptr != nullptr) {
            gpu::free(s.ptr);
            freed_any = true;
        }
        s = {};
    }
    reserved_total_ = 0;
    if (freed_any) graph_epoch_bump();
}

PrefillVramBudget& PrefillVramBudget::for_device(int ordinal) {
    Runtime& rt = Runtime::at(ordinal);
    return rt.queue_item<BudgetItem>(rt.compute()).budget;
}

void PrefillVramBudget::configure(uint64_t pool_bytes, uint64_t reserve_eff, bool tight, bool integrated) {
    std::lock_guard<std::mutex> lock(mu_);
    pool_bytes_ = pool_bytes;
    reserve_eff_ = reserve_eff;
    tight_ = tight;
    integrated_ = integrated;
    configured_ = true;
}

uint64_t PrefillVramBudget::slot_cap_locked(BudgetSlot slot, uint64_t total_eff, uint64_t free_eff,
                                            uint64_t max_alloc_eff, uint64_t pool_eff, uint64_t reserve_eff,
                                            bool tight, bool integrated) const {
    const size_t idx = static_cast<size_t>(slot);
    const SlotEntry& cur = slots_[idx];
    const uint64_t other_reserved = reserved_total_ >= cur.bytes ? reserved_total_ - cur.bytes : 0;
    const uint64_t pool_rem = pool_eff > other_reserved ? pool_eff - other_reserved : 0;
    const uint64_t live_free = free_eff > reserve_eff ? free_eff - reserve_eff : 0;
    const uint64_t live_rem = live_free + (cur.owned ? cur.bytes : 0);
    const uint64_t b_rem = std::min(pool_rem, live_rem);
    if (b_rem == 0 || max_alloc_eff == 0) return 0;

    uint64_t cap = b_rem;
    switch (slot) {
        case BudgetSlot::GemmScratch: {
            const uint64_t c1_cap = (tight || integrated)
                ? (uint64_t{128} * kMib)
                : std::min<uint64_t>(uint64_t{512} * kMib, pool_eff / 4);
            cap = std::min(cap, c1_cap);
            break;
        }
        case BudgetSlot::CublasLtWorkspace:
            cap = std::min<uint64_t>({cap, uint64_t{64} * kMib, b_rem / 4});
            break;
        case BudgetSlot::SplitKWorkspace:
            cap = std::min<uint64_t>({cap, (tight ? uint64_t{32} : uint64_t{64}) * kMib, b_rem / 4});
            break;
        case BudgetSlot::KvStageDoubleBuf:
            if (integrated) return 0;
            cap = std::min<uint64_t>({cap, b_rem / 2, total_eff / 16});
            break;
        case BudgetSlot::AuxIqrScratch:
            cap = std::min<uint64_t>({cap, uint64_t{256} * kMib, b_rem / 2});
            break;
        case BudgetSlot::AuxW8Fp8Scratch:
        case BudgetSlot::AuxGdnChunk:
        case BudgetSlot::AuxPromptAttn:
            cap = std::min(cap, b_rem / 2);
            break;
        case BudgetSlot::Count:
            return 0;
    }
    return std::min(cap, max_alloc_eff);
}

void PrefillVramBudget::release_locked(size_t idx, void* stream) {
    SlotEntry& cur = slots_[idx];
    if (cur.bytes == 0 && cur.ptr == nullptr) return;
    if (cur.owned && cur.ptr != nullptr) {
        const OnDevice on(ordinal_);
        if (stream != nullptr) {
            if (!gpu::is_capturing(stream)) (void) gpu::stream_sync(stream);
        } else {
            Runtime::at(ordinal_).finish();
        }
        gpu::free(cur.ptr);
        graph_epoch_bump();
    }
    reserved_total_ = reserved_total_ >= cur.bytes ? reserved_total_ - cur.bytes : 0;
    cur = {};
}

BudgetGrant PrefillVramBudget::acquire(BudgetSlot slot, uint64_t want_bytes, uint64_t min_bytes,
                                       uint64_t align_bytes, void* stream) {
    const size_t idx = static_cast<size_t>(slot);
    if (idx >= static_cast<size_t>(BudgetSlot::Count) || want_bytes == 0) return {};

    std::lock_guard<std::mutex> lock(mu_);
    const OnDevice on(ordinal_);

    size_t free_sz = 0, total_sz = 0;
    (void) gpu::mem_info(&free_sz, &total_sz);
    const uint64_t free_eff = static_cast<uint64_t>(free_sz);
    const uint64_t total_eff = static_cast<uint64_t>(total_sz);
    const uint64_t max_alloc_eff = max_alloc_bytes();

    const bool tight = configured_ ? tight_ : detect_vram_tier_profile(total_eff, free_eff).tight;
    const bool integrated = configured_ ? integrated_ : integrated_gpu(Runtime::at(ordinal_).device());
    const uint64_t reserve_eff = configured_ ? reserve_eff_ : vram_room(total_eff, 1, kDefaultFloorBytes);
    const uint64_t pool_eff = configured_
        ? pool_bytes_
        : ((free_eff > reserve_eff ? free_eff - reserve_eff : 0) + reserved_total_);

    const uint64_t align = std::max<uint64_t>(align_bytes, 256);
    const uint64_t cap = align_down(
        slot_cap_locked(slot, total_eff, free_eff, max_alloc_eff, pool_eff, reserve_eff, tight, integrated), align);
    const uint64_t min_aligned = align_up(std::max<uint64_t>(min_bytes, 1), align);
    const uint64_t want_aligned = align_up(want_bytes, align);

    SlotEntry& cur = slots_[idx];
    if (cap < min_aligned) return {};

    const uint64_t target = std::min(want_aligned, cap);
    if (cur.owned && cur.ptr != nullptr && cur.bytes >= target && cur.bytes <= cap) {
        return {cur.ptr, cur.bytes};
    }

    // Never reallocate or sync while a stream is capturing a SYCL graph; reuse if the current buffer covers min_bytes.
    if (stream != nullptr && gpu::is_capturing(stream)) {
        if (cur.owned && cur.ptr != nullptr && cur.bytes >= min_aligned) {
            return {cur.ptr, std::min(cur.bytes, cap)};
        }
        return {};
    }

    // Drain before releasing/growing the existing owned buffer so in-flight work finishes cleanly.
    if (cur.owned && cur.ptr != nullptr) {
        release_locked(idx, stream);
    } else if (cur.bytes > 0) {
        reserved_total_ = reserved_total_ >= cur.bytes ? reserved_total_ - cur.bytes : 0;
        cur = {};
    }

    // Try target size with step-down halving fallback on driver fragmentation / OOM (W0-3 section 2.3).
    uint64_t try_bytes = target;
    void* ptr = nullptr;
    while (try_bytes >= min_aligned) {
        ptr = gpu::alloc_device(static_cast<size_t>(try_bytes));
        if (ptr != nullptr) break;
        if (try_bytes == min_aligned) break;
        try_bytes = std::max(min_aligned, align_down(try_bytes / 2, align));
    }
    if (ptr == nullptr) return {};

    cur.ptr = ptr;
    cur.bytes = try_bytes;
    cur.owned = true;
    reserved_total_ += try_bytes;
    graph_epoch_bump();
    return {ptr, try_bytes};
}

bool PrefillVramBudget::reserve_external(BudgetSlot slot, uint64_t bytes) {
    const size_t idx = static_cast<size_t>(slot);
    if (idx >= static_cast<size_t>(BudgetSlot::Count)) return false;

    std::lock_guard<std::mutex> lock(mu_);
    SlotEntry& cur = slots_[idx];
    if (cur.owned && cur.ptr != nullptr) release_locked(idx, nullptr);
    const uint64_t other = reserved_total_ >= cur.bytes ? reserved_total_ - cur.bytes : 0;
    if (configured_ && other + bytes > pool_bytes_) return false;
    reserved_total_ = other + bytes;
    cur.ptr = nullptr;
    cur.bytes = bytes;
    cur.owned = false;
    return true;
}

void PrefillVramBudget::release(BudgetSlot slot, void* stream) {
    const size_t idx = static_cast<size_t>(slot);
    if (idx >= static_cast<size_t>(BudgetSlot::Count)) return;
    std::lock_guard<std::mutex> lock(mu_);
    release_locked(idx, stream);
}

uint64_t PrefillVramBudget::reclaim_optional(uint64_t need_bytes, void* stream) {
    static constexpr BudgetSlot kOrder[] = {
        BudgetSlot::AuxPromptAttn,
        BudgetSlot::AuxGdnChunk,
        BudgetSlot::AuxW8Fp8Scratch,
        BudgetSlot::AuxIqrScratch,
        BudgetSlot::KvStageDoubleBuf,
        BudgetSlot::SplitKWorkspace,
        BudgetSlot::CublasLtWorkspace,
        BudgetSlot::GemmScratch,
    };
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t reclaimed = 0;
    for (const BudgetSlot slot : kOrder) {
        if (need_bytes > 0 && reclaimed >= need_bytes) break;
        const size_t idx = static_cast<size_t>(slot);
        if (slots_[idx].owned && slots_[idx].ptr != nullptr) {
            const uint64_t b = slots_[idx].bytes;
            release_locked(idx, stream);
            reclaimed += b;
        }
    }
    return reclaimed;
}

BudgetSnapshot PrefillVramBudget::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    const OnDevice on(ordinal_);
    size_t free_sz = 0, total_sz = 0;
    (void) gpu::mem_info(&free_sz, &total_sz);

    BudgetSnapshot s;
    s.total_eff = static_cast<uint64_t>(total_sz);
    s.free_eff = static_cast<uint64_t>(free_sz);
    s.max_alloc_eff = max_alloc_bytes();
    s.tight = configured_ ? tight_ : detect_vram_tier_profile(s.total_eff, s.free_eff).tight;
    s.integrated = configured_ ? integrated_ : integrated_gpu(Runtime::at(ordinal_).device());
    s.reserve_eff = configured_ ? reserve_eff_ : vram_room(s.total_eff, 1, kDefaultFloorBytes);
    s.pool_bytes = configured_
        ? pool_bytes_
        : ((s.free_eff > s.reserve_eff ? s.free_eff - s.reserve_eff : 0) + reserved_total_);
    s.reserved_total = reserved_total_;
    return s;
}

}  // namespace strata::core
