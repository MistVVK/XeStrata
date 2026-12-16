// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/vram_budget.cpp - see include/strata/core/vram_budget.hpp.
#include "strata/core/vram_budget.hpp"

#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_profile.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

struct PrefillVramBudgetItem {
    explicit PrefillVramBudgetItem(sycl::queue& q)
        : q_(q), budget(Runtime::of_queue(q).ordinal()) {}
    ~PrefillVramBudgetItem() {
        // Runtime::~Runtime() has already drained all queues before destroying queue items.
        // Free owned USM directly through the queue's context to avoid re-entering Runtime::owner().
        std::lock_guard<std::mutex> lock(budget.mu_);
        for (auto& st : budget.slots_) {
            if (st.owned && st.ptr != nullptr) {
                sycl::free(st.ptr, q_);
                st.ptr = nullptr;
                st.bytes = 0;
                st.owned = false;
            }
        }
    }
    sycl::queue q_;
    PrefillVramBudget budget;
};

namespace {

constexpr uint64_t kMiB = 1ull << 20;

uint64_t round_up(uint64_t v, uint64_t align) noexcept {
    if (align <= 1) return v;
    const uint64_t rem = v % align;
    return rem == 0 ? v : v + (align - rem);
}

}  // namespace

PrefillVramBudget::PrefillVramBudget(int ordinal) : ordinal_(ordinal) {}

PrefillVramBudget& PrefillVramBudget::for_device(int ordinal) {
    const int ord = ordinal >= 0 ? ordinal : current_device();
    Runtime& rt = Runtime::at(ord);
    return rt.queue_item<PrefillVramBudgetItem>(rt.compute()).budget;
}

PrefillVramBudget& PrefillVramBudget::for_stream(void* stream) {
    sycl::queue& q = Runtime::get().stream(stream);
    Runtime& rt = Runtime::of_queue(q);
    return rt.queue_item<PrefillVramBudgetItem>(rt.compute()).budget;
}

void PrefillVramBudget::query_device_locked(uint64_t& free_eff, uint64_t& total_eff, uint64_t& max_alloc_eff,
                                            bool& tight, bool& integrated) const {
    const OnDevice on(ordinal_);
    size_t fb = 0, tb = 0;
    if (gpu::mem_info(&fb, &tb)) {
        free_eff = static_cast<uint64_t>(fb);
        total_eff = static_cast<uint64_t>(tb);
    } else {
        free_eff = 0;
        total_eff = 0;
    }
    max_alloc_eff = max_alloc_bytes();
    const sycl::device& dev = Runtime::at(ordinal_).device();
    integrated = configured_ ? integrated_ : integrated_gpu(dev);
    if (configured_) {
        tight = tight_;
    } else {
        tight = detect_vram_tier_profile(total_eff, free_eff, 0).tight;
    }
}

uint64_t PrefillVramBudget::reserved_sum_locked(int skip_idx) const noexcept {
    uint64_t sum = 0;
    for (size_t i = 0; i < static_cast<size_t>(BudgetSlot::Count); ++i) {
        if (static_cast<int>(i) == skip_idx) continue;
        sum += slots_[i].bytes;
    }
    return sum;
}

uint64_t PrefillVramBudget::slot_cap_locked(BudgetSlot slot, uint64_t pool_rem, uint64_t max_alloc_eff,
                                            bool tight, bool integrated) const noexcept {
    uint64_t cap = std::min(pool_rem, max_alloc_eff);
    switch (slot) {
        case BudgetSlot::GemmScratch: {
            const uint64_t tier_cap =
                (tight || integrated) ? (128ull * kMiB) : std::min<uint64_t>(512ull * kMiB, pool_bytes_ / 4);
            // Allow at least 64 MiB (or pool_rem) when pool_bytes_ is unconfigured or small.
            const uint64_t floor_cap = std::min<uint64_t>(64ull * kMiB, pool_rem);
            cap = std::min(cap, std::max(tier_cap, floor_cap));
            break;
        }
        case BudgetSlot::CublasLtWorkspace: {
#if defined(STRATA_CUDA_CUBLASLT)
            if (Runtime::at(ordinal_).device().get_backend() != sycl::backend::ext_oneapi_cuda) {
                cap = 0;
                break;
            }
            const uint64_t tier_cap = tight ? (16ull * kMiB) : (64ull * kMiB);
            cap = std::min({cap, tier_cap, pool_rem / 4});
#else
            cap = 0;
#endif
            break;
        }
        case BudgetSlot::SplitKWorkspace: {
            const uint64_t tier_cap = tight ? (32ull * kMiB) : (64ull * kMiB);
            cap = std::min({cap, tier_cap, pool_rem / 4});
            break;
        }
        case BudgetSlot::KvStageDoubleBuf: {
            cap = std::min(cap, pool_rem);
            break;
        }
        case BudgetSlot::AuxIqrScratch: {
            cap = std::min<uint64_t>({cap, uint64_t{256} * kMiB, pool_rem});
            break;
        }
        case BudgetSlot::AuxW8Fp8Scratch: {
            cap = std::min(cap, pool_rem);
            break;
        }
        case BudgetSlot::AuxGdnChunk: {
            cap = std::min(cap, pool_rem / 2);
            break;
        }
        case BudgetSlot::AuxPromptAttn: {
            cap = std::min(cap, pool_rem);
            break;
        }
        case BudgetSlot::Count:
            cap = 0;
            break;
    }
    return cap;
}

void PrefillVramBudget::free_owned_locked(SlotState& st, void* stream) {
    if (!st.owned || st.ptr == nullptr) return;
    if (stream != nullptr) {
        (void) gpu::stream_sync(stream);
    } else {
        const OnDevice on(ordinal_);
        (void) gpu::device_sync();
    }
    graph_epoch_bump();
    gpu::free(st.ptr);
    st.ptr = nullptr;
    st.bytes = 0;
    st.owned = false;
}

void PrefillVramBudget::configure(uint64_t pool_bytes, uint64_t reserve_eff, bool tight, bool integrated) {
    std::lock_guard<std::mutex> lock(mu_);
    configured_ = true;
    pool_bytes_ = pool_bytes;
    reserve_eff_ = reserve_eff;
    tight_ = tight;
    integrated_ = integrated;
}

BudgetGrant PrefillVramBudget::acquire(BudgetSlot slot, uint64_t want_bytes, uint64_t min_bytes,
                                       uint64_t align_bytes, void* stream) {
    if (static_cast<size_t>(slot) >= static_cast<size_t>(BudgetSlot::Count) || want_bytes == 0) return {};
    const size_t idx = backing_index(slot);

    const uint64_t align = align_bytes > 0 ? align_bytes : 256;
    const uint64_t want = round_up(want_bytes, align);
    const uint64_t need_min = round_up(std::min(min_bytes, want_bytes), align);

    std::lock_guard<std::mutex> lock(mu_);
    SlotState& st = slots_[idx];

    // F4 owns its plane exclusively until both queues drain and the caller releases the slot.
    const bool kv = slot == BudgetSlot::KvStageDoubleBuf;
    if (kv && (st.bytes != 0 || (stream && gpu::is_capturing(stream)))) return {};
    if (kv) {
        const auto& dev = Runtime::at(ordinal_).device();
        if (integrated_gpu(dev)) return {};
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (dev.get_backend() == sycl::backend::ext_oneapi_level_zero && v2 && std::strcmp(v2, "0") == 0)
            return {};
    }

    // Fast path: existing owned allocation already covers the request.
    if (st.owned && st.ptr != nullptr && st.bytes >= want) {
        return {st.ptr, st.bytes};
    }

    // Never sync, free, or reallocate during SYCL graph capture.
    if (stream != nullptr && gpu::is_capturing(stream)) {
        if (st.owned && st.ptr != nullptr && st.bytes >= need_min && need_min > 0) {
            return {st.ptr, st.bytes};
        }
        return {};
    }

    uint64_t free_eff = 0, total_eff = 0, max_alloc_eff = 0;
    bool tight = false, integrated = false;
    query_device_locked(free_eff, total_eff, max_alloc_eff, tight, integrated);

    const uint64_t reserve = configured_ ? reserve_eff_ : vram_room(total_eff, 1, 192ull * kMiB);
    // Small runtime workspaces (GDN chunk scan, Split-K, cublasLt) and aliased prompt-attention unpack buffers are
    // bounded by slot_cap_locked and should not be starved when cache sizing already left 128+ MiB of headroom.
    const bool small_ws = slot == BudgetSlot::AuxGdnChunk || slot == BudgetSlot::SplitKWorkspace ||
                          slot == BudgetSlot::CublasLtWorkspace;
    const bool light_reserve = small_ws || slot == BudgetSlot::AuxPromptAttn;
    const uint64_t eff_reserve = light_reserve ? std::min<uint64_t>(reserve, 128ull * kMiB) : reserve;
    const uint64_t live_free_pool = free_eff > eff_reserve ? (free_eff - eff_reserve) : 0;
    const uint64_t other_reserved = reserved_sum_locked(static_cast<int>(idx));

    // Bound by BOTH the configured pool (minus other slots) and real current device free memory (+ our old owned bytes).
    uint64_t pool_rem = live_free_pool + (st.owned ? st.bytes : 0);
    if (configured_ && !small_ws) {
        const uint64_t cfg_rem = pool_bytes_ > other_reserved ? (pool_bytes_ - other_reserved) : 0;
        // Live free memory already reflects external allocations (PromptBufs) and other owned slots.
        pool_rem = std::min(pool_rem, cfg_rem);
    }

    uint64_t cap = slot_cap_locked(slot, pool_rem, max_alloc_eff, tight, integrated);
    if (kv) cap = integrated ? 0 : std::min(cap, total_eff / 16);
    if (cap < need_min || cap == 0) {
        if (st.owned && st.ptr != nullptr && st.bytes >= need_min && need_min > 0) {
            return {st.ptr, st.bytes};
        }
        return {};
    }

    // Release previous owned buffer (if any) before allocating the larger one so we don't double-hold VRAM.
    if (st.owned && st.ptr != nullptr) {
        free_owned_locked(st, stream);
    } else if (!st.owned) {
        st.bytes = 0;
    }

    const OnDevice on(ordinal_);
    uint64_t target = std::min(want, cap);
    target = (target / align) * align;
    while (target >= std::max<uint64_t>(need_min, align)) {
        if (target <= max_alloc_eff) {
            void* p = gpu::alloc_device(static_cast<size_t>(target));
            if (p != nullptr) {
                st.ptr = p;
                st.bytes = target;
                st.owned = true;
                return {st.ptr, st.bytes};
            }
        }
        if (target <= need_min) break;
        uint64_t next = (target / 2 / align) * align;
        if (next < need_min) next = need_min;
        if (next >= target) break;
        target = next;
    }
    return {};
}

bool PrefillVramBudget::reserve_external(BudgetSlot slot, uint64_t bytes) {
    if (static_cast<size_t>(slot) >= static_cast<size_t>(BudgetSlot::Count)) return false;
    const size_t idx = backing_index(slot);

    std::lock_guard<std::mutex> lock(mu_);
    SlotState& st = slots_[idx];
    if (slot == BudgetSlot::KvStageDoubleBuf && st.owned) return false;
    if (st.owned && st.ptr != nullptr) {
        free_owned_locked(st, nullptr);
    }
    st.ptr = nullptr;
    st.owned = false;
    st.bytes = bytes;
    return true;
}

void PrefillVramBudget::release(BudgetSlot slot, void* stream) {
    if (static_cast<size_t>(slot) >= static_cast<size_t>(BudgetSlot::Count)) return;
    const size_t idx = backing_index(slot);

    std::lock_guard<std::mutex> lock(mu_);
    SlotState& st = slots_[idx];
    if (st.owned && st.ptr != nullptr) {
        free_owned_locked(st, stream);
    } else {
        st.ptr = nullptr;
        st.bytes = 0;
        st.owned = false;
    }
}

uint64_t PrefillVramBudget::reclaim_optional(uint64_t need_bytes, void* stream) {
    // Reclaim order per W0-3 contract: Aux* -> KvStageDoubleBuf -> SplitKWorkspace -> CublasLtWorkspace -> GemmScratch.
    // AuxPromptAttn aliases AuxW8Fp8Scratch so only AuxW8Fp8Scratch is visited here.
    static constexpr std::array<BudgetSlot, 7> kOrder = {
        BudgetSlot::AuxW8Fp8Scratch,
        BudgetSlot::AuxGdnChunk,
        BudgetSlot::AuxIqrScratch,
        BudgetSlot::KvStageDoubleBuf,
        BudgetSlot::SplitKWorkspace,
        BudgetSlot::CublasLtWorkspace,
        BudgetSlot::GemmScratch,
    };

    std::lock_guard<std::mutex> lock(mu_);
    uint64_t freed = 0;
    for (BudgetSlot slot : kOrder) {
        if (need_bytes > 0 && freed >= need_bytes) break;
        if (slot == BudgetSlot::KvStageDoubleBuf) continue;  // active cross-stream lease
        SlotState& st = slots_[backing_index(slot)];
        if (st.owned && st.ptr != nullptr) {
            const uint64_t b = st.bytes;
            free_owned_locked(st, stream);
            freed += b;
        }
    }
    return freed;
}

BudgetSnapshot PrefillVramBudget::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    BudgetSnapshot snap;
    query_device_locked(snap.free_eff, snap.total_eff, snap.max_alloc_eff, snap.tight, snap.integrated);
    snap.reserve_eff = configured_ ? reserve_eff_ : vram_room(snap.total_eff, 1, 192ull * kMiB);
    snap.pool_bytes = configured_ ? pool_bytes_
                                  : (snap.free_eff > snap.reserve_eff ? snap.free_eff - snap.reserve_eff : 0);
    snap.reserved_total = reserved_sum_locked();
    return snap;
}

uint64_t PrefillVramBudget::plan_gemm_scratch_bytes(uint64_t w_max_bytes, uint64_t min_strip_bytes,
                                                    uint64_t avail_bytes) const {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t free_eff = 0, total_eff = 0, max_alloc_eff = 0;
    bool tight = false, integrated = false;
    query_device_locked(free_eff, total_eff, max_alloc_eff, tight, integrated);

    const uint64_t reserve = configured_ ? reserve_eff_ : vram_room(total_eff, 1, 192ull * kMiB);
    const uint64_t b_prefill =
        configured_ ? pool_bytes_ : (free_eff > reserve ? free_eff - reserve : 0);
    const uint64_t b_rem = avail_bytes != kAutoAvail ? avail_bytes : b_prefill;
    if (w_max_bytes == 0 || b_rem == 0) return 0;

    // Tier 1 cap: 128 MiB when tight or UMA; else min(512 MiB, 0.25 * B_prefill).
    const uint64_t cap_c1 =
        (tight || integrated) ? (128ull * kMiB) : std::min<uint64_t>(512ull * kMiB, b_prefill / 4);
    const uint64_t hard_cap = std::min({max_alloc_eff, b_rem});

    // Step-down ladder: W_max -> 256 -> 128 -> 64 -> 32 -> min_strip_bytes.
    const uint64_t limit = std::min(hard_cap, std::max(cap_c1, std::min<uint64_t>(64ull * kMiB, hard_cap)));
    const uint64_t target = std::min(w_max_bytes, limit);
    const uint64_t min_aligned = round_up(min_strip_bytes, 256);

    const uint64_t ladder[] = {
        target,
        256ull * kMiB,
        128ull * kMiB,
        64ull * kMiB,
        32ull * kMiB,
        min_aligned,
    };
    for (uint64_t step : ladder) {
        if (step == 0) continue;
        const uint64_t cand = std::min(w_max_bytes, step);
        if (cand <= limit && cand <= max_alloc_eff && cand >= min_aligned) {
            return round_up(cand, 256);
        }
    }
    return std::min<uint64_t>(round_up(w_max_bytes, 256),
                              std::min<uint64_t>(hard_cap, min_aligned > 0 ? min_aligned : uint64_t{64} * kMiB));
}

uint64_t PrefillVramBudget::plan_cublaslt_workspace_bytes(bool cuda_blas_enabled, uint64_t avail_rem) const {
#if !defined(STRATA_CUDA_CUBLASLT)
    (void) cuda_blas_enabled;
    (void) avail_rem;
    return 0;
#else
    if (!cuda_blas_enabled) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t free_eff = 0, total_eff = 0, max_alloc_eff = 0;
    bool tight = false, integrated = false;
    query_device_locked(free_eff, total_eff, max_alloc_eff, tight, integrated);
    const uint64_t reserve = configured_ ? reserve_eff_ : vram_room(total_eff, 1, 192ull * kMiB);
    const uint64_t b_rem = avail_rem != kAutoAvail
                               ? avail_rem
                               : (configured_ ? pool_bytes_ : (free_eff > reserve ? free_eff - reserve : 0));
    const uint64_t want = tight ? (16ull * kMiB)
                                : std::min<uint64_t>(64ull * kMiB, std::max<uint64_t>(32ull * kMiB, b_rem / 10));
    const uint64_t limit = std::min<uint64_t>({uint64_t{64} * kMiB, max_alloc_eff, b_rem / 4});
    const uint64_t ladder[] = {want, 64ull * kMiB, 32ull * kMiB, 16ull * kMiB, 8ull * kMiB, 4ull * kMiB};
    for (uint64_t step : ladder) {
        if (step <= limit && step <= want) return step;
    }
    return 0;
#endif
}

uint64_t PrefillVramBudget::plan_splitk_workspace_bytes(bool matrix_ok, uint32_t max_cu, uint64_t avail_rem) const {
    if (!matrix_ok || max_cu < 16) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t free_eff = 0, total_eff = 0, max_alloc_eff = 0;
    bool tight = false, integrated = false;
    query_device_locked(free_eff, total_eff, max_alloc_eff, tight, integrated);
    const uint64_t reserve = configured_ ? reserve_eff_ : vram_room(total_eff, 1, 192ull * kMiB);
    const uint64_t b_rem = avail_rem != kAutoAvail
                               ? avail_rem
                               : (configured_ ? pool_bytes_ : (free_eff > reserve ? free_eff - reserve : 0));
    const uint64_t tier_cap = tight ? (32ull * kMiB) : (64ull * kMiB);
    const uint64_t limit = std::min({max_alloc_eff, tier_cap, b_rem / 4});
    const uint64_t ladder[] = {tier_cap, 32ull * kMiB, 16ull * kMiB, 8ull * kMiB};
    for (uint64_t step : ladder) {
        if (step <= limit) return step;
    }
    return 0;
}

}  // namespace strata::core
