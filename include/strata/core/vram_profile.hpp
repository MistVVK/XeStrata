// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vram_profile.hpp - tight-VRAM auto profile, dynamic VRAM pressure monitor, WINDOW_REDO switch,
// and dynamic batch-sized MMVQ scratch shared by Qwen3.8-Flash-Next (generate.cpp) and PlainModel (plain_model.cpp).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::core {

/// Hardware-independent VRAM tier profile derived strictly from device-reported VRAM capacity/free headroom.
struct VramTierProfile {
    bool tight = false;                     ///< true on <= 13 GiB class devices or tight headroom (XESTRATA_TIGHT_VRAM)
    int moe_staging_blobs = 16;             ///< MoeWindow PCIe fetch staging slots (8 on tight VRAM, 16 otherwise)
    int qsa_score_cap_mib = 32;             ///< prompt QSA score scratch cap (16 MiB on tight VRAM)
    bool omit_aux_head_on_spill = false;    ///< omit optional draft/MTP head when it would spill trunk or starve cache
    bool prefer_compressed_kv = false;      ///< prefer high-compression KV (tcq4 / q4_0 / int8) when VRAM is tight
    uint64_t prompt_pad_bytes = 1ull << 30; ///< auto_gpu_layers prompt/window reserve pad (1 GiB so open_dense keeps batched prompt chunks)
    int default_max_t_cap = 16;             ///< conservative default max_t cap on tight VRAM when no wide drafter runs
};

/// Computes the tight-VRAM auto profile from device-reported memory bytes.
/// XESTRATA_TIGHT_VRAM=1/on forces tight mode; 0/off disables it; auto/unset uses device reports.
VramTierProfile detect_vram_tier_profile(uint64_t total_vram_bytes, uint64_t free_vram_bytes = 0,
                                         uint64_t model_bytes = 0);

/// Whether dynamic batch-sized MMVQ/expert scratch allocation is enabled (XESTRATA_DYNAMIC_MMVQ_SCRATCH, default on).
bool dynamic_mmvq_scratch_on() noexcept;

/// Whether stalled-window retry (WINDOW_REDO) is enabled (XESTRATA_WINDOW_REDO, default on).
bool window_redo_on() noexcept;

/// Maximum retries per stalled decode/verify window (XESTRATA_WINDOW_REDO_MAX, default 2).
int window_redo_max() noexcept;

/// Shared VRAM pressure hysteresis controller for dynamic expert-cache shrinking and restoration.
/// Monitors device-reported free VRAM at bounded intervals and requests step-wise shrink under sustained pressure
/// (or immediate shrink under critical pressure) and step-wise restoration once headroom stays clear.
class VramPressureMonitor {
public:
    enum class Action { None, Shrink, Grow };

    VramPressureMonitor() = default;

    /// Initializes thresholds from environment (XESTRATA_VRAM_PRESSURE, _LOW, _STEP, _BACK_S).
    /// Returns true if enabled.
    bool init(bool serve_mode, bool elastic_capable, const char* who);

    bool active() const noexcept { return on_; }
    int64_t low_mib() const noexcept { return low_mib_; }
    int64_t step_mib() const noexcept { return step_mib_; }
    int64_t back_mib() const noexcept { return back_mib_; }
    int64_t shrinks() const noexcept { return shrinks_; }
    int64_t grows() const noexcept { return grows_; }

    /// Evaluates current `free_bytes` and returns whether the caller should shrink, grow back, or hold steady.
    /// `has_shrunk` is true while the expert cache is below its full size due to earlier pressure shrinks.
    /// `at_start` bypasses the 500 ms poll interval (used at request start).
    Action tick(uint64_t free_bytes, bool has_shrunk, bool at_start);

    void note_shrink() noexcept { ++shrinks_; }
    void note_grow() noexcept { ++grows_; }

private:
    using Clock = std::chrono::steady_clock;

    bool on_ = false;
    bool low_run_ = false;
    bool high_run_ = false;
    int64_t low_mib_ = 128;
    int64_t step_mib_ = 256;
    int64_t back_mib_ = 512;
    int64_t back_s_ = 30;
    int64_t shrinks_ = 0;
    int64_t grows_ = 0;
    Clock::time_point last_{};
    Clock::time_point low_since_{};
    Clock::time_point high_since_{};
};

/// Dynamic device scratch buffer sized to the actual runtime token batch length (rather than upfront max_t).
/// Must always be ensured outside graph capture; reallocations bump the graph epoch so callers re-record safely.
class DynamicDeviceScratch {
public:
    DynamicDeviceScratch() = default;
    ~DynamicDeviceScratch() { release(); }

    DynamicDeviceScratch(const DynamicDeviceScratch&) = delete;
    DynamicDeviceScratch& operator=(const DynamicDeviceScratch&) = delete;

    /// Ensures at least `need_bytes` of device memory are allocated (rounded up to 256 B).
    /// Sets `*reallocated = true` (if non-null) when the device pointer changed.
    bool ensure(size_t need_bytes, std::string& err, bool* reallocated = nullptr);

    /// Frees the device buffer if allocated (safe to call when already empty).
    void release();

    uint8_t* data() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }
    int batch_cap() const noexcept { return batch_cap_; }
    void set_batch_cap(int t) noexcept { batch_cap_ = t; }

private:
    uint8_t* ptr_ = nullptr;
    size_t cap_ = 0;
    int batch_cap_ = 0;
};

}  // namespace strata::core
