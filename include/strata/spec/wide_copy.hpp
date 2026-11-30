// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/spec/wide_copy.hpp - Wide Copy Pass (32/48/64 width) and GPU startup bitwise auto-calibration.
//
// Hardware-independent across Intel Arc, NVIDIA CUDA, and AMD ROCm: no GPU name or model name branching.
// At startup, `calibrate_wide_copy` verifies that candidate window widths match single-token greedy output bit for
// bit on the active device and measures per-width pass latencies. `WideCopyController` then escalates confirmed copy
// and edit-copy runs to 32 / 48 / 64 tokens and backs off automatically whenever wider passes do not beat base
// throughput.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::spec {

/// Bit mask of calibrated wide copy widths.
inline constexpr uint32_t kWideMask32 = 1u << 0;
inline constexpr uint32_t kWideMask48 = 1u << 1;
inline constexpr uint32_t kWideMask64 = 1u << 2;
inline constexpr int kWideCopyMaxTokens = 64;

/// Result of startup bitwise width-invariance and latency calibration on the active device.
struct WideCalibResult {
    bool calibrated = false;
    uint32_t width_mask = 0;        ///< bit 0 = 32, bit 1 = 48, bit 2 = 64
    int max_exact_width = 1;        ///< largest verify sub-window width matching width-1 greedy argmax 100%
    std::array<double, 4> t_ms{};   ///< calibrated pass time (ms) for base (<=16), 32, 48, 64
    int mismatches = 0;
};

/// Runtime switches: XESTRATA_WIDE_COPY (auto/0/1; default auto) and XESTRATA_WIDE_CALIB (0/1; default 1).
bool wide_copy_enabled() noexcept;
bool wide_calib_enabled() noexcept;

/// Startup GPU bitwise auto-calibration (no GPU/model name branching).
/// `run_chunk(toks, n, pos0, out, err)` runs `n` tokens starting at `pos0` and writes greedy argmax into `out[0..n-1]`.
/// `reset_fn(err)` resets KV/recurrent state before each calibration pass and once more before returning.
WideCalibResult calibrate_wide_copy(
    int max_t, int64_t max_cells, int32_t vocab_size,
    const std::function<bool(const int32_t* toks, int n, int64_t pos0, int32_t* out, std::string& err)>& run_chunk,
    const std::function<bool(std::string& err)>& reset_fn, std::string& err);

/// Per-request adaptive controller for 32/48/64-token Wide Copy Passes (shared by both engines).
class WideCopyController {
public:
    struct Stats {
        int64_t wide_passes = 0;
        int64_t wide_tokens = 0;
        int64_t wide_full = 0;
        int64_t backoffs = 0;
    };

    explicit WideCopyController(const WideCalibResult& calib = {}, int base_width = 16);

    void configure(const WideCalibResult& calib, int base_width);
    void reset_request();

    bool active() const noexcept { return enabled_ && width_mask_ != 0; }
    uint32_t width_mask() const noexcept { return enabled_ ? width_mask_ : 0u; }
    int base_width() const noexcept { return base_width_; }

    /// Choose total window rows (1 + drafts) for a pure copy proposal of `avail_drafts` tokens within `room` rows.
    /// Returns 32, 48, or 64 when escalating to a wide pass, or 0 to stay at base verify width.
    int choose_copy_width(int avail_drafts, int room) const noexcept;

    /// Choose total window rows (1 + drafts) for a pattern-edit proposal of `avail_drafts` tokens.
    /// Uses calibrated pass times and empirical edit hit probability; never widens immediately after an edit miss.
    int choose_edit_width(int avail_drafts, int first_edit, double edit_hit_rate, bool edit_last_hit,
                          int room) const noexcept;

    /// Observe the outcome of a copy or edit pass (`rows_used` total rows including frontier, `accepted` drafts).
    void observe(int rows_used, int accepted, int drafted, bool is_edit, double pass_ms);

    /// Reset consecutive copy-run streak (called on non-copy rounds).
    void note_non_copy() noexcept { wide_run_ = 0; }

    const Stats& stats() const noexcept { return stats_; }

private:
    static int width_slot(int W) noexcept;
    bool edit_width_pays(int W, int first_edit, double edit_hit_rate, bool edit_last_hit) const noexcept;

    bool enabled_ = false;
    uint32_t width_mask_ = 0;
    int base_width_ = 16;
    std::array<double, 4> t_ms_{1.0, 1.8, 2.6, 3.4};
    int wide_need_ = 1;
    int wide_run_ = 0;
    double wst_tok_ = 0.0;
    double wst_ms_ = 0.0;
    int wide_k_ = 0;
    double wpv_tok_ = 0.0;
    double wpv_ms_ = 0.0;
    int wpv_k_ = 0;
    Stats stats_{};
};

}  // namespace strata::spec
