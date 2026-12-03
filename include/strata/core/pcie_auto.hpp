// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/pcie_auto.hpp - 2-point measured CPU vs PCIe+GPU auto-tuner and persisted state.
//
// Shared by Qwen3.8-Flash-Next (generate.cpp) and PlainModel (plain_model.cpp) across all MoE expert formats
// (including Trellis/R1Q2 and low-bit packs).  Maintains a 2-point secant controller over the measured per-window
// CPU-vs-GPU/PCIe wall-time gap, and persists the converged share and CPU/GPU scale factor per (model, GPU, CPU,
// mode) into a small JSON state file (~/.config/xestrata/pcie-share.json by default, or XESTRATA_PCIE_AUTO_STATE)
// so subsequent starts warm-start directly at the settled operating point.
#pragma once

#include "strata/core/expert_source.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct PcieAutoEntry {
    std::string key;
    double share = -1.0;       ///< settled EMA PCIe share in [0, 1]
    double cpu_scale = 1.0;    ///< settled CPU time scale relative to startup probe [0.5, 2.0]
    int decode_pcie = -1;      ///< PlainModel decode PCIe A/B outcome (-1 unknown, 0 off, 1 on)
    int64_t time = 0;          ///< unix timestamp (seconds)
};

/// Default safe state path: $XDG_CONFIG_HOME/xestrata/pcie-share.json or $HOME/.config/xestrata/pcie-share.json
/// (on Windows: %APPDATA%\xestrata\pcie-share.json or %USERPROFILE%\.config\xestrata\pcie-share.json).
/// Empty when no home/config directory is available.
std::string pcie_auto_default_state_path();

/// Resolves the effective state file path from XESTRATA_PCIE_AUTO_STATE (empty/unset -> default path; "0"/"off" -> empty).
std::string pcie_auto_state_path();

/// Builds the lookup key for one (model, GPU, CPU workers, pcie_mode) combination.
std::string pcie_auto_make_key(const std::string& model_id, const std::string& gpu_name, int cpu_workers,
                               int pcie_mode);

/// Reads up to 16 entries from a JSON state file.  Malformed or oversized files return false without error side-effects.
bool pcie_auto_read_state(const std::string& path, std::vector<PcieAutoEntry>& out, std::string& why);

/// Atomically writes `entries` (at most 16, newest first) to `path` via temporary file + rename.
bool pcie_auto_write_state(const std::string& path, const std::vector<PcieAutoEntry>& entries, std::string& why);

class PcieAutoTuner {
public:
    PcieAutoTuner() = default;
    ~PcieAutoTuner() { flush(); }

    PcieAutoTuner(const PcieAutoTuner&) = delete;
    PcieAutoTuner& operator=(const PcieAutoTuner&) = delete;

    /// Initializes the tuner from environment knobs and any persisted entry matching `key`.
    /// When `explicit_frac` is true (user passed --pcie-frac), the tuner stays inactive so explicit overrides win.
    /// When `split_base != nullptr`, stores the startup-measured PcieSplitTimes baseline and applies any persisted
    /// `cpu_scale` immediately for warm start.
    void init(const std::string& model_id, const std::string& gpu_name, int cpu_workers, int pcie_mode,
              bool explicit_frac, ExpertDispatch& d, const PcieSplitTimes* split_base, const char* who);

    bool active() const noexcept { return on_; }
    bool warm_started() const noexcept { return warm_started_; }
    int saved_decode_pcie() const noexcept { return decode_pcie_; }
    double avg_share() const noexcept { return avg_share_; }
    double cpu_scale() const noexcept { return cpu_scale_; }
    int decisions() const noexcept { return decisions_; }

    /// Records one completed decode window's measured CPU pool time, GPU wait time, and expert miss counts.
    /// Periodically updates the CPU-vs-PCIe+GPU split in `d` via 2-point secant (or proportional fallback).
    void observe_window(double cpu_ms, double gpu_wait_ms, int64_t cpu_experts, int64_t pcie_experts,
                        ExpertDispatch& d);

    /// Records PlainModel's decode PCIe on/off probe verdict so the next start can warm-start without re-probing.
    void record_decode_pcie(bool enabled);

    /// Persists the settled entry to the state file if modified since last write.
    void flush();

private:
    bool on_ = false;
    bool verbose_ = false;
    bool secant_ = true;
    bool warm_started_ = false;
    bool dirty_ = false;
    bool has_base_ = false;
    bool low_link_ = false;

    double lo_ = 0.0;
    double hi_ = 1.0;
    double band_ms_ = 0.8;
    double max_jump_ = 0.25;
    int every_ = 16;
    int fast_n_ = 4;
    int fast_every_ = 4;

    int decisions_ = 0;
    int win_count_ = 0;
    double sum_gap_ms_ = 0.0;
    double sum_round_ms_ = 0.0;
    int64_t sum_cpu_exp_ = 0;
    int64_t sum_pcie_exp_ = 0;

    double prev_share_ = -1.0;
    double prev_gap_ms_ = 0.0;
    double prev_round_ms_ = 0.0;
    int prev_dec_ = -100;

    double avg_share_ = -1.0;
    double saved_share_ = -1.0;
    double cpu_scale_ = 1.0;
    double saved_scale_ = 1.0;
    int decode_pcie_ = -1;
    int saved_decode_pcie_ = -1;

    PcieSplitTimes split_base_{};
    std::string state_path_;
    std::string state_key_;
    std::string who_ = "xestrata";
};

}  // namespace strata::core
