// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vram_budget.hpp - unified per-device prefill VRAM budget manager (W0-3).
//
// Single source of truth for temporary prefill workspaces (GemmScratch, CublasLtWorkspace, SplitKWorkspace,
// KvStageDoubleBuf, and auxiliary GEMM / attention / GDN scratch) so that every consumer draws from one device budget
// bounded by gpu::mem_info() and core::max_alloc_bytes() with non-fatal step-down fallbacks and graph-epoch bumps.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace strata::core {

enum class BudgetSlot : uint8_t {
    GemmScratch       = 0,  // C1:  prefill::Gemm / PromptBufs::gemm_scratch
    CublasLtWorkspace = 1,  // C4b: contrib-llvm CUDA only (0 B in free / non-CUDA builds)
    SplitKWorkspace   = 2,  // C11: mma_gemm / xmx_gemm shared partial reduction
    KvStageDoubleBuf  = 3,  // F4:  kv_stage_from_host second ping-pong plane
    AuxIqrScratch     = 4,  // iqr_mma stage-1 int8 dequant scratch
    AuxW8Fp8Scratch   = 5,  // Gemm::native_w8a8 / FP8 / HalfBuf / CopiesBuf / F32Buf
    AuxGdnChunk       = 6,  // gdn_chunk super-block tp/sc
    AuxPromptAttn     = 7,  // prompt_attn scratch[0..1]
    Count             = 8,
};

struct BudgetSnapshot {
    uint64_t total_eff      = 0;  // mem_info().total (VRAM_LIMIT_MIB applied)
    uint64_t free_eff       = 0;  // mem_info().free  (UMA / OS / i915 / VRAM_LIMIT applied)
    uint64_t max_alloc_eff  = 0;  // core::max_alloc_bytes() (MAX_ALLOC_MIB applied)
    uint64_t reserve_eff    = 0;  // vram_room + draft_reserve_bytes
    uint64_t pool_bytes     = 0;  // shared temporary prefill pool B_prefill
    uint64_t reserved_total = 0;  // sum of all slots currently reserved
    bool     tight          = false;
    bool     integrated     = false;
};

struct BudgetGrant {
    void*    ptr   = nullptr;
    uint64_t bytes = 0;
    bool     ok() const noexcept { return ptr != nullptr && bytes > 0; }
};

/// Per-device (ordinal) unified prefill VRAM budget manager.
class PrefillVramBudget {
public:
    static PrefillVramBudget& for_device(int ordinal);
    static PrefillVramBudget& for_stream(void* stream);

    /// Configures or refreshes the shared prefill temporary pool for this device (open_dense / open_experts / Prefill::init).
    void configure(uint64_t pool_bytes, uint64_t reserve_eff, bool tight, bool integrated);

    /// Acquires (or reuses/resizes) a device buffer for `slot` within [min_bytes, want_bytes], strictly respecting
    /// max_alloc_eff, per-slot tier caps, and pool_bytes. Allocates via gpu::alloc_device.
    /// Synchronizes `stream` (or device) and calls core::graph_epoch_bump() before freeing/replacing an existing buffer.
    /// KvStageDoubleBuf is exclusive until release; its caller must drain both queues before releasing.
    /// During graph capture, never reallocates (returns existing buffer if >= min_bytes, else {nullptr, 0}).
    BudgetGrant acquire(BudgetSlot slot, uint64_t want_bytes, uint64_t min_bytes,
                        uint64_t align_bytes = 256, void* stream = nullptr);

    /// Registers or updates the byte count of a caller-owned external buffer (e.g. PromptBufs::gemm_scratch, F4 plane).
    bool reserve_external(BudgetSlot slot, uint64_t bytes);

    /// Releases a slot's allocation (if owned) or external reservation. Synchronizes + bumps graph_epoch when freeing.
    void release(BudgetSlot slot, void* stream = nullptr);

    /// Reclaims idle optional owned slots in ascending priority order (Aux* -> SplitKWorkspace ->
    /// CublasLtWorkspace -> GemmScratch) until at least `need_bytes` are freed (or none remain).
    uint64_t reclaim_optional(uint64_t need_bytes, void* stream = nullptr);

    BudgetSnapshot snapshot() const;

    static constexpr uint64_t kAutoAvail = UINT64_MAX;

    /// Tier 1 (C1) target bytes for gemm_scratch given largest dense weight `w_max_bytes`, minimum 16-row strip
    /// `min_strip_bytes`, and remaining budget `avail_bytes` (kAutoAvail = use current pool remainder).
    uint64_t plan_gemm_scratch_bytes(uint64_t w_max_bytes, uint64_t min_strip_bytes,
                                     uint64_t avail_bytes = kAutoAvail) const;

    /// Tier 2 (C4b) target bytes for cublasLt workspace (0 B in free builds, non-CUDA GPUs, or NO_BLAS).
    uint64_t plan_cublaslt_workspace_bytes(bool cuda_blas_enabled, uint64_t avail_rem = kAutoAvail) const;

    /// Tier 3 (C11) target bytes for Split-K workspace (0 B without matrix units or on small CU count).
    uint64_t plan_splitk_workspace_bytes(bool matrix_ok, uint32_t max_cu, uint64_t avail_rem = kAutoAvail) const;

    ~PrefillVramBudget() = default;

private:
    struct SlotState {
        void*    ptr      = nullptr;
        uint64_t bytes    = 0;
        bool     owned    = false;
    };

    explicit PrefillVramBudget(int ordinal);
    PrefillVramBudget(const PrefillVramBudget&) = delete;
    PrefillVramBudget& operator=(const PrefillVramBudget&) = delete;

    static constexpr size_t backing_index(BudgetSlot slot) noexcept {
        // AuxPromptAttn (attention unpack) and AuxW8Fp8Scratch (GEMM/MoE) have strictly disjoint lifetimes
        // on the same in-order compute stream; aliasing avoids duplicate 200-320 MiB reservations.
        if (slot == BudgetSlot::AuxPromptAttn) return static_cast<size_t>(BudgetSlot::AuxW8Fp8Scratch);
        return static_cast<size_t>(slot);
    }
    void query_device_locked(uint64_t& free_eff, uint64_t& total_eff, uint64_t& max_alloc_eff,
                             bool& tight, bool& integrated) const;
    uint64_t reserved_sum_locked(int skip_idx = -1) const noexcept;
    uint64_t slot_cap_locked(BudgetSlot slot, uint64_t pool_rem, uint64_t max_alloc_eff,
                             bool tight, bool integrated) const noexcept;
    void free_owned_locked(SlotState& st, void* stream);

    int ordinal_ = 0;
    mutable std::mutex mu_;
    bool configured_ = false;
    uint64_t pool_bytes_ = 0;
    uint64_t reserve_eff_ = 0;
    bool tight_ = false;
    bool integrated_ = false;
    SlotState slots_[static_cast<size_t>(BudgetSlot::Count)]{};

    friend struct PrefillVramBudgetItem;
};

}  // namespace strata::core
