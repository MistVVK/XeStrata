// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/twindex.hpp - shared Twindex runtime manager (config, .twx fit loader,
// compressed VRAM cache + hot buffer lifecycle) used identically by generate and plain engines.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/twindex.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

struct TwindexConfig {
    std::string spec;                                                     ///< XESTRATA_TWINDEX
    std::string dir;                                                      ///< XESTRATA_TWINDEX_DIR
    strata::kernels::TwindexFmt fmt = strata::kernels::TwindexFmt::Nvfp4; ///< XESTRATA_TWINDEX_FMT
    int64_t cand_m = 1280;                                                ///< XESTRATA_TWINDEX_M
    int64_t hot_cap = 2048;                                               ///< XESTRATA_TWINDEX_HOT
    bool enabled() const { return !spec.empty(); }
};

/// Reads XESTRATA_TWINDEX / _DIR / _FMT / _M / _HOT via strata::env_get.
const TwindexConfig& twindex_config();

/// True when XESTRATA_TWINDEX is enabled (non-empty and not "0"/"off"/"false").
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
/// Returns false with a human-readable diagnostic in `err` on missing file, hash mismatch, or bad geometry.
bool twindex_load_fit(const std::string& indexer_sha256, int64_t expected_layers, TwindexFit& out, std::string& err);

/// Per-session / per-device Twindex runtime state shared across QSA layers.
class TwindexEngine {
public:
    TwindexEngine() = default;
    ~TwindexEngine();
    TwindexEngine(const TwindexEngine&) = delete;
    TwindexEngine& operator=(const TwindexEngine&) = delete;

    /// Initializes device fit weights, compressed VRAM index caches, direct-mapped hot buffers, and shared scratch.
    /// `host_pooled_by_layer` must have length `fit.n_layers`; null entries skip layers owned by other GPU stages.
    bool init(const TwindexFit& fit, const std::vector<const float*>& host_pooled_by_layer, int64_t max_blocks,
              int64_t max_nq, const strata::kernels::RopeScaling& rope, bool rope_bf16_table, std::string& err,
              int32_t pos_base = 0, bool log_summary = true);

    void destroy();

    bool ready() const { return ready_; }
    int64_t n_layers() const { return static_cast<int64_t>(layers_.size()); }
    int64_t max_blocks() const { return max_blocks_; }
    int64_t max_nq() const { return max_nq_; }
    int64_t cand_m() const { return cand_m_; }
    uint64_t vram_bytes() const { return vram_bytes_; }
    strata::kernels::TwindexFmt fmt() const { return fmt_; }
    const std::string& sha256() const { return sha256_; }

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
    int device_ = -1;
    std::string sha256_;
    int64_t max_blocks_ = 0;
    int64_t max_nq_ = 0;
    int64_t cand_m_ = 1280;
    int64_t hot_cap_ = 2048;
    strata::kernels::TwindexFmt fmt_ = strata::kernels::TwindexFmt::Nvfp4;
    strata::kernels::TwindexRopeArgs rope_;
    strata::kernels::TwindexScratch scratch_;
    std::vector<strata::kernels::TwindexLayerBufs> layers_;
    void* arena_ = nullptr;
    uint64_t vram_bytes_ = 0;
};

}  // namespace strata::core
