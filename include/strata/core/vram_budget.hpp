// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vram_budget.hpp - Single per-device prefill temporary VRAM budget manager (W0-3 contract).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::core {

enum class BudgetSlot : uint8_t {
    GemmScratch       = 0,  // C1:  prefill::Gemm / PromptBufs::gemm_scratch extension
    CublasLtWorkspace = 1,  // C4b: contrib-llvm CUDA only (0 on free / non-CUDA)
    SplitKWorkspace   = 2,  // C11: shared partial reduction workspace for mma_gemm / xmx_gemm
    KvStageDoubleBuf  = 3,  // F4:  second plane for kv_stage_from_host
    AuxIqrScratch     = 4,  // iqr_mma stage-1 int8 dequant scratch
    AuxW8Fp8Scratch   = 5,  // Gemm::native_w8a8 / FP8 / HalfBuf / F32Buf
    AuxGdnChunk       = 6,  // gdn_chunk super-block tp/sc
    AuxPromptAttn     = 7,  // prompt_attn scratch[0..1]
    Count             = 8,
};

struct BudgetSnapshot {
    uint64_t total_eff      = 0;  // mem_info().total (with VRAM_LIMIT_MIB applied)
    uint64_t free_eff       = 0;  // mem_info().free  (with UMA / OS / i915 / VRAM_LIMIT applied)
    uint64_t max_alloc_eff  = 0;  // core::max_alloc_bytes() (with MAX_ALLOC_MIB applied)
    uint64_t reserve_eff    = 0;  // vram_room + draft_reserve_bytes
    uint64_t pool_bytes     = 0;  // shared prefill temporary pool B_temp
    uint64_t reserved_total = 0;  // sum of all slots' reservations
    bool     tight          = false;
    bool     integrated     = false;
};

struct BudgetGrant {
    void*    ptr   = nullptr;
    uint64_t bytes = 0;
    bool     ok() const noexcept { return ptr != nullptr && bytes > 0; }
};

/// Per-device (ordinal) unified prefill VRAM workspace budget manager.
class PrefillVramBudget {
public:
    static PrefillVramBudget& for_device(int ordinal);

    /// Sets or updates the shared prefill temporary pool (called at open_dense / open_experts / Prefill::init).
    void configure(uint64_t pool_bytes, uint64_t reserve_eff, bool tight, bool integrated);

    /// Acquires or resizes a device workspace for `slot` within [min_bytes, want_bytes], strictly bounded by
    /// `max_alloc_eff` and the shared pool budget.  Reallocation drains `stream` and calls `core::graph_epoch_bump()`.
    BudgetGrant acquire(BudgetSlot slot, uint64_t want_bytes, uint64_t min_bytes,
                        uint64_t align_bytes = 256, void* stream = nullptr);

    /// Tracks an externally allocated buffer (e.g. C1 / F4 inside PromptBufs) against the shared budget table.
    bool reserve_external(BudgetSlot slot, uint64_t bytes);

    /// Releases a slot's allocation (if owned) and clears its budget reservation.
    void release(BudgetSlot slot, void* stream = nullptr);

    /// Releases optional owned workspaces under VRAM pressure in W0-3 priority order:
    /// Aux* -> KvStageDoubleBuf -> SplitKWorkspace -> CublasLtWorkspace -> GemmScratch.
    uint64_t reclaim_optional(uint64_t need_bytes, void* stream = nullptr);

    BudgetSnapshot snapshot() const;

    explicit PrefillVramBudget(int ordinal);
    ~PrefillVramBudget();
    PrefillVramBudget(const PrefillVramBudget&) = delete;
    PrefillVramBudget& operator=(const PrefillVramBudget&) = delete;

private:
    struct SlotEntry {
        void*    ptr   = nullptr;
        uint64_t bytes = 0;
        bool     owned = false;
    };

    uint64_t slot_cap_locked(BudgetSlot slot, uint64_t total_eff, uint64_t free_eff, uint64_t max_alloc_eff,
                             uint64_t pool_eff, uint64_t reserve_eff, bool tight, bool integrated) const;
    void release_locked(size_t idx, void* stream);

    int ordinal_ = 0;
    mutable std::mutex mu_;
    bool configured_ = false;
    uint64_t pool_bytes_ = 0;
    uint64_t reserve_eff_ = 0;
    uint64_t reserved_total_ = 0;
    bool tight_ = false;
    bool integrated_ = false;
    std::array<SlotEntry, static_cast<size_t>(BudgetSlot::Count)> slots_{};
};

}  // namespace strata::core
