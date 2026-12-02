// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vram_budget.hpp - unified per-device prefill temporary VRAM budget manager.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

enum class BudgetSlot : uint8_t {
    GemmScratch = 0,        // C1:  prefill::Gemm / PromptBufs::gemm_scratch extended workspace
    CublasLtWorkspace = 1,  // C4b: contrib-llvm CUDA only (always 0 in free / non-CUDA builds)
    SplitKWorkspace = 2,    // C11: shared mma_gemm / xmx_gemm partial reduction workspace
    KvStageDoubleBuf = 3,   // F4:  kv_stage_from_host second staging plane
    AuxIqrScratch = 4,      // iqr_mma stage-1 int8 dequant scratch
    AuxW8Fp8Scratch = 5,    // Gemm::native_w8a8 / FP8 / HalfBuf / F32Buf
    AuxGdnChunk = 6,        // gdn_chunk super-block tp/sc
    AuxPromptAttn = 7,      // prompt_attn scratch[0..1]
    Count = 8,
};

struct BudgetSnapshot {
    uint64_t total_eff = 0;       // mem_info().total (XESTRATA_VRAM_LIMIT_MIB applied)
    uint64_t free_eff = 0;        // mem_info().free  (UMA / OS / i915 / VRAM_LIMIT applied)
    uint64_t max_alloc_eff = 0;   // core::max_alloc_bytes() (XESTRATA_MAX_ALLOC_MIB applied)
    uint64_t reserve_eff = 0;     // vram_room + draft_reserve_bytes
    uint64_t pool_bytes = 0;      // shared prefill temporary budget B_temp
    uint64_t reserved_total = 0;  // sum of all slots currently reserved
    bool tight = false;
    bool integrated = false;
};

struct BudgetGrant {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    bool ok() const noexcept { return ptr != nullptr && bytes > 0; }
};

/// Per-device (ordinal) unified prefill temporary VRAM budget manager.
class PrefillVramBudget {
public:
    static PrefillVramBudget& for_device(int ordinal);

    /// Sets or updates the shared prefill temporary budget at open_dense / open_experts / Prefill::init.
    void configure(uint64_t pool_bytes, uint64_t reserve_eff, bool tight, bool integrated);

    /// Acquires or shrinks a device buffer for `slot` within [min_bytes, want_bytes], honoring max_alloc_eff and the
    /// shared pool budget. Allocates strictly via gpu::alloc_device and runs stream_sync + graph_epoch_bump() on
    /// reallocation or release.
    BudgetGrant acquire(BudgetSlot slot, uint64_t want_bytes, uint64_t min_bytes, uint64_t align_bytes = 256,
                        void* stream = nullptr);

    /// Registers an externally allocated buffer's byte reservation in the budget table.
    bool reserve_external(BudgetSlot slot, uint64_t bytes);

    /// Releases a slot's buffer or external reservation (syncing stream and bumping graph_epoch if owned).
    void release(BudgetSlot slot, void* stream = nullptr);

    /// Reclaims optional slots in low-to-high priority order:
    /// Aux* -> KvStageDoubleBuf -> SplitKWorkspace -> CublasLtWorkspace -> GemmScratch excess.
    uint64_t reclaim_optional(uint64_t need_bytes, void* stream = nullptr);

    BudgetSnapshot snapshot() const;

private:
    explicit PrefillVramBudget(int ordinal);
    ~PrefillVramBudget();
    PrefillVramBudget(const PrefillVramBudget&) = delete;
    PrefillVramBudget& operator=(const PrefillVramBudget&) = delete;

    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::core
