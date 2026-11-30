// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/twindex.hpp - shared Twindex runtime manager (config, .twx fit loader,
// compressed VRAM cache + hot buffer lifecycle) used identically by generate and plain engines.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/twindex.hpp"

#include <climits>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

enum class TwindexMode : int {
    Off = 0,      ///< XESTRATA_TWINDEX=0|off|false|no (completely disabled)
    Auto = 1,     ///< unset or "auto" (default ON when a matching .twx exists, gated by calibration & VRAM)
    ForceOn = 2,  ///< XESTRATA_TWINDEX=1|on|true|<path-or-dir> (unconditional when .twx loads)
};

struct TwindexConfig {
    static constexpr int64_t kDefaultCandMRope = 1280;
    static constexpr int64_t kDefaultCandMNoPe = 2048;

    TwindexMode mode = TwindexMode::Auto;
    std::string spec;                                                     ///< XESTRATA_TWINDEX (ForceOn value/path)
    std::string dir;                                                      ///< XESTRATA_TWINDEX_DIR
    strata::kernels::TwindexFmt fmt = strata::kernels::TwindexFmt::Nvfp4; ///< XESTRATA_TWINDEX_FMT
    int64_t cand_m = kDefaultCandMRope;                                   ///< XESTRATA_TWINDEX_M
    bool cand_m_explicit = false;                                         ///< true when XESTRATA_TWINDEX_M is set
    int64_t hot_cap = 4096;                                               ///< XESTRATA_TWINDEX_HOT
    int64_t native_first = 0;                                             ///< XESTRATA_TWINDEX_NATIVE_FIRST (keep leading QSA layers native in VRAM)
    bool enabled() const { return mode != TwindexMode::Off; }
    bool auto_mode() const { return mode == TwindexMode::Auto; }
    bool force_on() const { return mode == TwindexMode::ForceOn; }
    /// Effective candidate budget M: explicit XESTRATA_TWINDEX_M overrides; otherwise 2048 for NoPE (idx_rot == 0)
    /// and 1280 for RoPE indexers (verified on Arc Pro B70, RTX 4070, and RX 9060 XT).
    int64_t effective_cand_m(int64_t idx_rot) const {
        return cand_m_explicit ? cand_m : (idx_rot == 0 ? kDefaultCandMNoPe : kDefaultCandMRope);
    }
};

/// Reads XESTRATA_TWINDEX / _DIR / _FMT / _M / _HOT via strata::env_get.
const TwindexConfig& twindex_config();

/// True unless XESTRATA_TWINDEX is explicitly disabled ("0"/"off"/"false"/"no").
inline bool twindex_requested() { return twindex_config().enabled(); }

const char* twindex_fmt_name(strata::kernels::TwindexFmt fmt);

/// Validated host-side Twindex offline calibration artifact (.twx, magic TWX1).
struct TwindexFit {
    std::string path;
    std::string indexer_sha256;
    int64_t n_layers = 0;
    int64_t idx_dim = 0;
    int64_t proj_dim = 0;
    int64_t idx_rot = 0;
    uint32_t flags = 0;
    std::vector<std::vector<float>> mu;      ///< [n_layers][128]
    std::vector<std::vector<float>> proj_a;  ///< [n_layers][64 * 128]
    std::vector<std::vector<float>> proj_bt; ///< [n_layers][64 * 128] (B transposed for coalesced device reads)
};

/// Resolves and validates the .twx fit matching `indexer_sha256` and `expected_layers`.
/// `model_hints` provides model/pack paths used to search `<data>/models/twindex/` alongside `XESTRATA_TWINDEX_DIR`.
/// When `not_found != nullptr`, sets `*not_found = true` iff no candidate `.twx` file existed on disk.
bool twindex_load_fit(const std::string& indexer_sha256, int64_t expected_layers, TwindexFit& out, std::string& err,
                      const std::vector<std::string>& model_hints = {}, bool* not_found = nullptr);

/// Sentinel threshold indicating Twindex did not beat native slope for that `nq` on this device.
inline constexpr int64_t kTwindexNeverBlocks = INT64_MAX / 4;

/// Per-device break-even block thresholds calibrated by a 2-point startup micro-benchmark.
struct TwindexCalibration {
    bool valid = false;
    /// Break-even blocks comparing native QSA over VRAM pooled keys vs Twindex (Stage 3a startup gate).
    int64_t vram_breakeven[strata::kernels::kTwindexMaxBatch + 1] = {};
    /// Break-even blocks comparing native QSA over host USM pooled keys vs Twindex (Stage 3b runtime switch).
    int64_t host_breakeven[strata::kernels::kTwindexMaxBatch + 1] = {};
    double native_vram_us[2] = {};
    double twindex_us[2] = {};
    int64_t b1 = 0;
    int64_t b2 = 0;

    int64_t vram_threshold(int64_t nq) const;
    int64_t host_threshold(int64_t nq) const;
};

struct TwindexStartupDecision {
    bool enable = false;        ///< true: place pooled keys in host USM and initialize TwindexEngine
    bool vram_relief = false;   ///< true: enabled for VRAM budget pressure relief
    bool force_on = false;      ///< true: explicitly forced via XESTRATA_TWINDEX=1|on|<path>
    int64_t max_blocks = 0;
    uint64_t native_bytes = 0;
    uint64_t twindex_bytes = 0;
    uint64_t saved_bytes = 0;
    TwindexCalibration calib;
};

/// Exact VRAM bytes for native FP32 pooled indexer keys vs TwindexEngine across `active_layers` QSA layers.
uint64_t twindex_native_pooled_bytes(int64_t active_layers, int64_t max_blocks);
uint64_t twindex_estimate_vram_bytes(int64_t active_layers, int64_t max_blocks, int64_t max_nq,
                                     const TwindexConfig& cfg,
                                     int64_t idx_rot = strata::kernels::kTwindexRotDim);

/// Runs (once per device + config + engine mode, cached via TimedCache) a 2-point startup micro-benchmark
/// comparing native QSA (VRAM and host USM pooled keys) against Twindex for nq in 1..4.
TwindexCalibration twindex_calibrate(bool with_current, bool native_use_rows, const strata::kernels::RopeScaling& rope,
                                     bool rope_bf16_table, const TwindexFit& fit, void* stream = nullptr,
                                     int sink_blocks = 0, int local_blocks = 0);

/// Evaluates startup activation (Stage 3a): combines TwindexConfig, 2-point calibration, and VRAM pressure.
/// `avail_vram_bytes` is the free VRAM after fixed startup allocations (weights, KV, head, reserve),
/// before allocating QSA pooled indexer keys (ignored when `vram_known == false`).
TwindexStartupDecision twindex_decide_startup(int64_t active_layers, int64_t max_blocks, int64_t max_nq,
                                              uint64_t avail_vram_bytes, bool vram_known, bool with_current,
                                              bool native_use_rows, const strata::kernels::RopeScaling& rope,
                                              bool rope_bf16_table, const TwindexFit& fit, const char* log_prefix,
                                              void* stream = nullptr, int sink_blocks = 0, int local_blocks = 0);

/// Per-session / per-device Twindex runtime state shared across QSA layers.
class TwindexEngine {
public:
    TwindexEngine() = default;
    ~TwindexEngine();
    TwindexEngine(const TwindexEngine&) = delete;
    TwindexEngine& operator=(const TwindexEngine&) = delete;

    /// Initializes device fit weights, compressed VRAM index caches, direct-mapped hot buffers, and shared scratch.
    /// `host_pooled_by_layer` must have length `fit.n_layers`; null entries skip layers owned by other GPU stages
    /// or kept native in VRAM (`XESTRATA_TWINDEX_NATIVE_FIRST`).
    bool init(const TwindexFit& fit, const std::vector<const float*>& host_pooled_by_layer, int64_t max_blocks,
              int64_t max_nq, const strata::kernels::RopeScaling& rope, bool rope_bf16_table, std::string& err,
              int32_t pos_base = 0, bool log_summary = true, const TwindexStartupDecision* decision = nullptr,
              int sink_blocks = 0, int local_blocks = 0);

    void destroy();

    bool ready() const { return ready_; }
    bool force_on() const { return force_on_; }
    bool vram_relief() const { return vram_relief_; }
    int64_t n_layers() const { return static_cast<int64_t>(layers_.size()); }
    int64_t max_blocks() const { return max_blocks_; }
    int64_t max_nq() const { return max_nq_; }
    int64_t cand_m() const { return cand_m_; }
    uint64_t vram_bytes() const { return vram_bytes_; }
    strata::kernels::TwindexFmt fmt() const { return fmt_; }
    const std::string& sha256() const { return sha256_; }
    const TwindexCalibration& calibration() const { return calib_; }

    /// Runtime block threshold for switching from native QSA to Twindex for a window of `nq` queries.
    /// Returns 0 in ForceOn mode; returns kTwindexNeverBlocks if native wins for `nq` on this device.
    int64_t runtime_threshold(int64_t nq) const;

    /// Stage 3b guard: true when a decode window ending at `n_kv` tokens (`pos + T`) with `nq` queries
    /// should use Twindex instead of native QSA.
    bool should_select(int64_t n_kv, int64_t nq, int64_t top_k = 2048) const;

    bool has_layer(int64_t qi) const {
        return ready_ && qi >= 0 && static_cast<size_t>(qi) < layers_.size() && layers_[static_cast<size_t>(qi)].codes != nullptr;
    }
    const strata::kernels::TwindexLayerBufs& layer(int64_t qi) const { return layers_[static_cast<size_t>(qi)]; }
    const strata::kernels::TwindexScratch& scratch() const { return scratch_; }
    const strata::kernels::TwindexRopeArgs& rope() const { return rope_; }

    void reset_layer(int64_t qi, void* stream) const;
    void reset_all(void* stream) const;

    void compress_range(int64_t qi, int64_t b0, int64_t count, void* stream,
                        const strata::kernels::TwindexRopeArgs* rope_override = nullptr) const;
    /// Compresses all blocks completed by prefill chunk [p0, p0 + n_tok), matching native_qsa_indexer_append_batch.
    void compress_prompt_chunk(int64_t qi, int64_t p0, int64_t n_tok, void* stream,
                               const strata::kernels::TwindexRopeArgs* rope_override = nullptr) const;
    void compress_steps(int64_t qi, const int32_t* pos_dev, int pos_stride, int n_steps, int64_t max_cells,
                        void* stream, const strata::kernels::TwindexRopeArgs* rope_override = nullptr) const;
    void compress_steps_layers(const int64_t* qsa_layers, int n_layers, const int32_t* pos_dev, int pos_stride,
                               int n_steps, int64_t max_cells, void* stream) const;
    /// Rebuilds compressed VRAM caches and hot buffers for blocks [0, n_blocks) after snapshot/checkpoint restore.
    void recompress_all(int64_t n_blocks, void* stream) const;

    void select(int64_t qi, const float* dead, const float* q_idx, int32_t* steps_dev, int64_t nq, int64_t cap,
                bool with_current, const strata::kernels::QsaShapes& s, int32_t* out_ids, void* stream,
                int64_t active_blocks = 0, const strata::kernels::TwindexRopeArgs* rope_override = nullptr) const;
    void select_const_steps(int64_t qi, const float* dead, const float* q_idx, const int32_t* steps_dev, int64_t nq,
                            int64_t cap, const strata::kernels::QsaShapes& s, int32_t* out_ids, void* stream,
                            int64_t active_blocks = 0,
                            const strata::kernels::TwindexRopeArgs* rope_override = nullptr) const;

private:
    bool ready_ = false;
    bool force_on_ = false;
    bool vram_relief_ = false;
    int device_ = -1;
    std::string sha256_;
    int64_t max_blocks_ = 0;
    int64_t max_nq_ = 0;
    int64_t cand_m_ = 1280;
    int64_t hot_cap_ = 4096;
    int sink_blocks_ = 0;
    int local_blocks_ = 0;
    strata::kernels::TwindexFmt fmt_ = strata::kernels::TwindexFmt::Nvfp4;
    strata::kernels::TwindexRopeArgs rope_;
    strata::kernels::TwindexScratch scratch_;
    TwindexCalibration calib_;
    std::vector<strata::kernels::TwindexLayerBufs> layers_;
    void* arena_ = nullptr;
    uint64_t vram_bytes_ = 0;
};

}  // namespace strata::core
