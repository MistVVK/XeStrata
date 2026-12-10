// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/dspark.hpp - shared DSpark Block-N recurrent Markov drafter (Stage 3d, U3/U5(a)): reads
// embedded DSpark weights from .strata containers or YASAKANI's Inkling-2 drafter (.yskn version 2; GGUF dflash
// reading is out of scope) and executes the
// full context update + block transformer + Markov chain on GPU via dspark_ops and prefill::Gemm with zero host
// round-trips across draft steps.
#pragma once

#include "strata/core/coupled_draft.hpp"
#include "strata/core/draft_head.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

struct DsparkConfig {
    int hidden = 2304;
    int n_head = 24;
    int n_head_kv = 8;
    int head_dim = 128;
    int inter = 9216;
    int n_layers = 3;
    int rank = 256;
    int block_rows = 8;
    int n_taps = 4;
    int vocab_unpadded = 0;
    int noise_token_id = -1;
    float rope_theta = 10000.0f;
    float eps = 1e-6f;
    float logit_softcap = 0.0f;
    int swa_win = 1024;
    std::vector<int> tap_visits;
    std::vector<uint8_t> is_swa;
};

class DsparkDrafter {
public:
    /// Target callbacks: `embed_anchor(tok, dst_f32, stream)` writes normalized anchor embedding [D] on device;
    /// `unembed(x_f32, logits_out, V_un, stream)` computes single-row logits [V_un] on device.
    using AnchorEmbedFn = std::function<void(int32_t tok, float* dst, void* stream)>;
    using UnembedFn = std::function<void(const float* x, float* logits, int V_un, void* stream)>;
    /// `unembed_rows(x_f32, logits_out, rows, V_un, stream)` computes logits [rows][V_un] of x [rows][D] on device in
    /// one pass over the head.
    using UnembedRowsFn = std::function<void(const float* x, float* logits, int rows, int V_un, void* stream)>;

    DsparkDrafter() = default;
    ~DsparkDrafter();
    DsparkDrafter(const DsparkDrafter&) = delete;
    DsparkDrafter& operator=(const DsparkDrafter&) = delete;

    /// Loads embedded DSpark weights from a `.strata` container (Section 0 manifest + Section 2 drafter blob).
    bool load_from_strata(const std::string& path, int max_slots, int max_ctx, int max_batch, void* stream,
                          std::string& err);

    /// Loads YASAKANI's Inkling-2 drafter (a .yskn version 2 container of kind inkling2-drafter: model.mtp_config and
    /// its tensors).  `vocab_unpadded` and `logit_softcap` are the main model's.  When `main_unembed_sha256` (the main
    /// model's unembed fingerprint, yskn::Container::unembed_fingerprint) equals the file's model.fold.unembed_sha256,
    /// the folded head fold.weight [V][rank] = U . hidden_out.weight and fold.bias [V] = U . hidden_out.bias is loaded
    /// too, and draft_block's full-vocabulary steps use it once bind_target_rows gives the head's rows product.
    bool load_from_yskn(const std::string& path, int vocab_unpadded, float logit_softcap,
                        const std::string& main_unembed_sha256, int max_slots, int max_ctx, int max_batch,
                        void* stream, std::string& err);

    /// Initializes from host FP32 weight map (for unit tests without a multi-GB .strata file).
    bool init_synthetic(const DsparkConfig& cfg, const std::unordered_map<std::string, std::vector<float>>& weights,
                        int max_slots, int max_ctx, int max_batch, void* stream, std::string& err);

    void bind_target(AnchorEmbedFn embed_anchor, UnembedFn unembed);
    /// Binds the head's rows product for the folded head (load_from_yskn): the block's base logits U . cur are taken
    /// for every draft row at once, and each Markov step adds fold.weight . latent + fold.bias to its row instead of
    /// hidden_out and a full unembed.  Unused without a folded head.
    void bind_target_rows(UnembedRowsFn unembed_rows);
    /// Whether the folded head was loaded (the main model's unembed matched the drafter's fingerprint).
    bool folded_head() const noexcept { return fold_w_.w != nullptr; }
    /// Binds an optional dynamic shortlist for fast draft unembed with exact full-head fallback on low confidence.
    void bind_shortlist(DraftShortlist* shortlist, const void* full_head_rows, UnembedFn shortlist_unembed);
    void release();

    bool loaded() const noexcept { return loaded_; }
    const DsparkConfig& config() const noexcept { return cfg_; }
    uint64_t vram_bytes() const noexcept { return vram_bytes_; }

    /// Records context K/V and Markov `f_rnn` state for `M` committed tokens from `taps_dev[n_taps][M][D]`.
    void record_context(const float* taps_dev, const int32_t* slot_ids_dev, const int32_t* pos_dev,
                        const int32_t* slot_ids_host, int M);

    /// Prefill-optimized context recording for a contiguous single-slot chunk `[chunk_pos0, chunk_pos0 + M)` inside a
    /// prompt ending at `prompt_end_pos`: skips context K/V outside the post-prompt SWA window on SWA layers, and only
    /// computes `frnn_slot_` for the final row of the final prompt chunk.
    void record_context_prefill(const float* taps_dev, const int32_t* slot_ids_dev, const int32_t* pos_dev,
                                const int32_t* slot_ids_host, int M, int chunk_pos0, int prompt_end_pos,
                                bool is_last_chunk);

    /// True when every drafter layer uses sliding-window attention with `swa_win > 0`.
    bool all_layers_swa() const noexcept;

    /// Earliest context position read by `draft_block(..., anchor_pos = end_pos)` on an SWA layer.
    int swa_keep_from(int end_pos) const noexcept;

    /// Runs the Block-N transformer + up to `max_drafts` (default `block_rows - 1`) Markov chain steps on GPU.
    /// When `min_prob > 0` or `min_cum_prob > 0`, stops early before emitting a draft whose step probability or
    /// cumulative probability drops below threshold, saving both unembed calls and verify-window rows.
    int draft_block(int slot, int32_t anchor_tok, int anchor_pos, int32_t* out_drafts, int max_drafts = -1,
                    float min_prob = 0.0f, float min_cum_prob = 0.0f);

    /// Synchronize request sampling parameters for exact Traversal Verification (`temperature > 0` + coupled draft).
    void set_draft_sampling(const strata::kernels::SamplerParams& sp, bool coupled) {
        draft_sp_ = sp;
        coupled_draft_ = coupled;
        if (!coupled || sp.greedy || !(sp.temperature > 0.0f)) draft_dists_.clear();
    }
    const strata::spec::DraftDist* draft_dists() const { return draft_dists_.empty() ? nullptr : draft_dists_.data(); }
    int n_draft_dists() const { return (int) draft_dists_.size(); }
    void clear_draft_dists() { draft_dists_.clear(); }

    void reset_slot(int slot);
    void rollback_slot(int slot, int step_idx);

private:
    struct Mat16 {
        uint16_t* w = nullptr;   // FP16 [n_out][n_in] on device
        int n_out = 0, n_in = 0;
    };
    struct LayerW {
        float* dflare_norm = nullptr;
        Mat16 k_proj_ctx, v_proj_ctx;
        float* k_norm_ctx = nullptr;
        float* in_ln = nullptr;
        Mat16 q_proj, k_proj, v_proj, o_proj;
        float *q_norm = nullptr, *k_norm = nullptr;
        float* post_ln = nullptr;
        Mat16 gate_proj, up_proj, down_proj;
    };

    bool alloc_state(int max_slots, int max_ctx, int max_batch, std::string& err);
    float* upload_f32(const float* src, size_t n);
    Mat16 upload_mat16(const float* src_f32, int n_out, int n_in);
    void linear(const Mat16& m, const float* x_f32, float* y_f32, int rows);

    bool loaded_ = false;
    void* stream_ = nullptr;
    DsparkConfig cfg_;
    prefill::Gemm gemm_;
    AnchorEmbedFn embed_anchor_;
    UnembedFn unembed_;
    UnembedRowsFn unembed_rows_;
    DraftShortlist* shortlist_ = nullptr;
    const void* shortlist_head_rows_ = nullptr;
    UnembedFn shortlist_unembed_;

    int max_slots_ = 1, max_ctx_ = 0, max_batch_ = 0;
    uint64_t vram_bytes_ = 0;
    std::vector<void*> allocs_;

    // Weights
    float* fuse_w_ = nullptr;
    float* mask_emb_ = nullptr;
    float* final_norm_ = nullptr;
    float* frnn_norm_ = nullptr;
    std::vector<LayerW> layers_;
    float* markov_w1_f32_ = nullptr;
    Mat16 rnn_proj_w_, hidden_out_w_;
    float *rnn_proj_b_ = nullptr, *hidden_out_b_ = nullptr;
    Mat16 fold_w_;                    // the folded head [V][rank] (load_from_yskn with a matching unembed), or none
    float* fold_b_ = nullptr;         // [V]
    float* base_logits_ = nullptr;    // U . cur of the draft rows [block_rows - 1][V], with the folded head

    // Persistent KV + f_rnn state
    std::vector<uint16_t*> ctx_k_, ctx_v_;
    float* frnn_slot_ = nullptr;
    float* frnn_tmp_ = nullptr;

    // Work buffers
    uint16_t* x16_ = nullptr;
    float *ctx_in_ = nullptr, *ctx_kraw_ = nullptr, *ctx_vraw_ = nullptr;
    float *cur_ = nullptr, *res_ = nullptr, *h_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *ao_ = nullptr, *proj_ = nullptr;
    float *mg_ = nullptr, *mu_ = nullptr, *mh_ = nullptr;
    float *state_ = nullptr, *joint_ = nullptr, *rproj_ = nullptr, *latent_ = nullptr;
    float *corr_ = nullptr, *comb_ = nullptr, *logits_ = nullptr, *part_v_ = nullptr;
    float* d_step_prob_ = nullptr;
    int32_t *part_i_ = nullptr, *tok_chain_ = nullptr, *d_step_tok_ = nullptr;
    int32_t* h_step_tok_ = nullptr;
    float* h_step_prob_ = nullptr;
    strata::kernels::SampleCandidates* d_cand_ = nullptr;
    strata::kernels::SampleCandidates* h_cand_ = nullptr;
    std::vector<strata::spec::DraftDist> draft_dists_;
    strata::kernels::SamplerParams draft_sp_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    bool coupled_draft_ = false;
};

}  // namespace strata::core
