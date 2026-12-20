// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
// XeStrata adapted the embedded DFlash2 runner interface for .rad v2 (conservative Apache-2.0 notice).
// include/strata/core/rad_dflash2_runner.hpp - generic runner for .rad-embedded DFlash2 drafters (OCP-MXFP4 linears,
// BF16 dynamic convs and selector, 2-bit asymmetric draft head with exact target vhead/i8 rescoring).
#pragma once

#include "strata/core/coupled_draft.hpp"
#include "strata/core/draft_ring_log.hpp"
#include "strata/core/gpu.hpp"
#include "strata/kernels/dflash2.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class PlainModel;

class RadDflash2Runner {
public:
    RadDflash2Runner() = default;
    ~RadDflash2Runner();
    RadDflash2Runner(const RadDflash2Runner&) = delete;
    RadDflash2Runner& operator=(const RadDflash2Runner&) = delete;

    /// Cheap probe: returns true if `path` is a .rad v2 container carrying embedded `dflash.*` drafter tensors.
    static bool has_drafter(const std::string& path);
    /// Read only the target tap layer list before `PlainModel::load()` sizes tap staging.
    static bool taps(const std::string& path, std::vector<int>& result, std::string& err);
    /// Approximate VRAM footprint (weights + KV rings + workspace) so callers can reserve VRAM before model load.
    static uint64_t estimate_bytes(const std::string& path);

    bool load(const std::string& path, PlainModel& model, int device, std::string& err, uint64_t keep_free = 0);
    void release();
    bool loaded() const { return loaded_; }
    uint64_t bytes() const { return bytes_; }
    int block_size() const { return cfg_.block; }
    bool uses_u2_head() const { return draft_head_.codes != nullptr; }

    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold, std::string& err);
    void note_rows(const int32_t* tokens, int64_t n, int64_t pos0) { history_.note_rows(tokens, n, pos0); }
    bool context(const float* taps, int64_t rows, int64_t pos0, std::string& err);
    bool draft(const float* taps, int rows, int64_t pos0, int32_t anchor, int32_t* drafts, float* probabilities,
               std::string& err);
    bool draft(int32_t anchor, int64_t position, int32_t* drafts, float* probabilities, std::string& err);
    bool epoch(int32_t value, std::string& err);
    /// Synchronize request sampling parameters for exact Traversal Verification (`temperature > 0` + coupled draft).
    void set_draft_sampling(const strata::kernels::SamplerParams& sp, bool coupled) {
        draft_sp_ = sp;
        coupled_draft_ = coupled;
        if (!coupled || sp.greedy || !(sp.temperature > 0.0f)) n_draft_dists_ = 0;
    }
    const strata::spec::DraftDist* draft_dists() const { return draft_dists_; }
    int n_draft_dists() const { return n_draft_dists_; }
    void clear_draft_dists() { n_draft_dists_ = 0; }

private:
    struct Config {
        int layers = 0;
        int hidden = 0;
        int ffn = 0;
        int heads = 0;
        int kv_heads = 0;
        int head_dim = 0;
        int block = 0;
        int window = 0;
        int slots = 0;
        int conv_group = 16;
        int conv_kernel = 2;
        int mask_token = 0;
        int rank = 256;
        int top_k = 16;
        int vocab = 0;
        float rope_theta = 10000000.0f;
        float eps = 1e-6f;
        std::vector<int> target_layers;
    };

    struct Mxfp4Dev {
        uint8_t* codes = nullptr;
        uint8_t* scales = nullptr;
        int rows = 0;
        int cols = 0;
    };

    struct U2HeadDev {
        uint8_t* codes = nullptr;
        uint16_t* scale_f16 = nullptr;
        uint8_t* zero_u8 = nullptr;
        int rows = 0;
        int cols = 0;
    };

    struct LayerDev {
        float* attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* attn_conv_base = nullptr;   // [2, 2, H]
        float* ffn_conv_base = nullptr;    // [2, 2, H]
        uint16_t* attn_conv_proj = nullptr; // [4*H/group, H] BF16
        uint16_t* ffn_conv_proj = nullptr;  // [4*H/group, H] BF16
        Mxfp4Dev q, k, v, o;
        Mxfp4Dev gate_up, down;
    };

    bool stage_positions(const int32_t* positions, int rows, int32_t* h_pos, float* h_rope, int32_t* d_pos,
                         float* d_rope, std::string& err);
    void run_context(const float* taps, int rows);
    void run_context_from_norm(int rows);
    void run_block();
    bool replay(const int8_t* q, const float* scales, const int32_t* positions, int rows, std::string& err);
    void destroy_graphs();
    void ensure_block_graph();
    void ensure_context_graph(const float* taps, int rows);

    bool loaded_ = false;
    Config cfg_{};
    PlainModel* model_ = nullptr;
    gpu::Stream stream_ = nullptr;
    int device_ = -1;
    uint64_t bytes_ = 0;
    DraftRingHistory history_;

    Mxfp4Dev fc_{};
    float* hidden_norm_ = nullptr;
    float* final_norm_ = nullptr;
    uint16_t* sel_proj_ = nullptr;
    uint16_t* sel_pred_ = nullptr;
    uint16_t* sel_succ_ = nullptr;
    U2HeadDev draft_head_{};
    std::vector<LayerDev> layers_;

    std::vector<void*> allocations_;
    std::vector<void*> host_allocs_;
    std::vector<float*> keys_;
    std::vector<float*> values_;
    int64_t* tags_ = nullptr;
    int32_t *positions_ = nullptr, *ctx_positions_ = nullptr, *anchor_ = nullptr, *epoch_ = nullptr, *out_ = nullptr;
    float *rope_ = nullptr, *ctx_rope_ = nullptr, *anchor_embedding_ = nullptr, *mask_embedding_ = nullptr,
          *probabilities_ = nullptr;

    // Context workspace
    float *ctx_fc_ = nullptr, *ctx_norm_ = nullptr, *ctx_key_ = nullptr, *ctx_val_ = nullptr, *ctx_scales_ = nullptr;
    int8_t* ctx_q_ = nullptr;

    // Block workspace
    float *blk_h_ = nullptr, *blk_norm_ = nullptr, *blk_conv_ = nullptr, *blk_dyn_ = nullptr, *blk_out_ = nullptr;
    float *blk_q_ = nullptr, *blk_qnorm_ = nullptr, *blk_k_ = nullptr, *blk_knorm_ = nullptr, *blk_v_ = nullptr;
    float *blk_attn_ = nullptr, *blk_glu_ = nullptr, *blk_final_ = nullptr, *blk_hp_ = nullptr, *blk_part_ = nullptr;
    float *blk_logits_ = nullptr, *blk_val32_ = nullptr, *blk_scores_ = nullptr;
    int8_t* blk_xq_ = nullptr;
    float *blk_xs_ = nullptr, *blk_xsum_ = nullptr;
    uint32_t* blk_top_scratch_ = nullptr;
    int32_t *blk_tok32_ = nullptr, *blk_ids_ = nullptr;
    void* blk_rescore_scratch_ = nullptr;

    // Host pinned staging
    int32_t *h_pos_ = nullptr, *h_ctx_pos_ = nullptr, *h_anchor_ = nullptr, *h_epoch_ = nullptr, *h_out_ = nullptr;
    float *h_rope_ = nullptr, *h_ctx_rope_ = nullptr, *h_emb_ = nullptr, *h_prob_ = nullptr, *h_log_scales_ = nullptr;
    int8_t* h_log_q_ = nullptr;
    strata::kernels::Df2SelectDraw* d_draw_ = nullptr;
    strata::kernels::Df2SelectDraw* h_draw_ = nullptr;
    strata::spec::DraftDeviceOut* d_dists_ = nullptr;
    strata::spec::DraftDeviceOut* h_dists_ = nullptr;
    strata::spec::DraftDist draft_dists_[strata::kernels::kDf2Rows - 1] = {};
    int n_draft_dists_ = 0;
    strata::kernels::SamplerParams draft_sp_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    bool coupled_draft_ = false;
    int32_t last_epoch_ = -1;

    gpu::Graph* block_graph_ = nullptr;
    bool block_warm_ = false;
    bool block_graph_failed_ = false;
    const float* ctx_graph_taps_ = nullptr;
    std::vector<gpu::Graph*> context_graph_;
    std::vector<bool> ctx_warm_;
    std::vector<bool> ctx_graph_failed_;
};

}  // namespace strata::core
