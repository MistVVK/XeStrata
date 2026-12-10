// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/dfly2.hpp - Q4DFly2DraftModel (DFly2-KV) Zero-KV speculative drafter runtime.
//
// Reads a deterministic DFY2 v1 runtime pack (`q8_0` default or `bf16` for parity/comparison) and drafts up to
// `block_size - 1` (= 7) tokens in one 4-layer block-parallel pass plus sequential block-gated AttentiveCorrection.
// Zero draft KV cache (0 B/tok): cross-attends directly into the target QSA layers' selected post-RoPE KV cache
// entries (<= 2,051 tokens per layer) through the shared `qsa_decode_attn` kernels.
#pragma once

#include "strata/core/coupled_draft.hpp"
#include "strata/core/draft_head.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

class NativeHead;

class Dfly2Drafter {
public:
    static constexpr int kMaxBlockSlots = 16;

    struct PackShape {
        std::vector<int> target_kv_layers;
        int hidden = 0;
        int intermediate = 0;
        int layers = 0;
        int n_head = 0;
        int n_kv = 0;
        int head_dim = 0;
        int rotary_dim = 0;
        int block_size = 0;
        int hc_intermediate = 0;
        int64_t vocab = 0;
        int32_t mask_token_id = 0;
        double rope_theta = 10000000.0;
        float rms_norm_eps = 1e-6f;
        std::string weight_dtype;   ///< "q8_0" or "bf16"
        uint64_t bytes = 0;         ///< tensor blob bytes on device
    };

    struct SharedHead {
        const uint8_t* rows = nullptr;
        const int32_t* vocab_dev = nullptr;
        int64_t n = 0;
        int type = -1;
    };

    using EmbedFn = std::function<bool(const int32_t* tokens_dev, int n, float* out, void* stream, std::string& err)>;
    using HeadLogitsFn = std::function<void(const float* x, float* logits, void* stream)>;
    /// Early-stop callback (same contract as MtpDrafter::More): after `n_made` drafts have been produced with
    /// probabilities `probs[0..n_made-1]`, returns true to compute slot `n_made + 1`, false to stop drafting early.
    using More = std::function<bool(int n_made, const float* probs)>;

    Dfly2Drafter() = default;
    ~Dfly2Drafter();
    Dfly2Drafter(const Dfly2Drafter&) = delete;
    Dfly2Drafter& operator=(const Dfly2Drafter&) = delete;

    /// Cheap magic check: true iff `path` begins with "DFY2" version 1.
    static bool is_dfly2_pack(const std::string& path);
    /// Reads pack metadata and tensor footprint without allocating GPU memory.
    static bool read_shape(const std::string& path, PackShape& shape, std::string& err);

    /// Loads the DFY2 pack onto `device` (tiling `q8_0` matrices for `df2_gemm`, keeping `bf16` matrices direct).
    bool load(const std::string& path, int device, std::string& err);
    /// Upper-bound device bytes for binding the draft head (for VRAM budgeting before `bind`).
    uint64_t bind_bytes(size_t head_row_bytes, int64_t n_vocab, const std::string& vocab_file,
                        int64_t hidden = 0) const;
    /// Optionally share an existing gathered draft-vocabulary head (e.g. from the MTP drafter).
    void share_head(const SharedHead& s) { shared_ = s; }
    bool head_shared() const { return dhead_shared_; }
    /// Binds the target's embedding and native LM head (with optional subset vocab and DraftHeadSketch auto-select).
    bool bind(const WeightTable& wt, const ModelGeometry& g, const NativeHead* head, const std::string& vocab_file,
              std::string& err);
    /// Test/parity binding with caller-supplied device embedding and head callbacks.
    bool bind_raw(EmbedFn embed, HeadLogitsFn head_logits, int64_t vocab_rows, std::string& err);

    void release();
    void destroy_graphs();
    bool loaded() const { return blob_ != nullptr; }
    bool bound() const { return bound_; }
    uint64_t vram_bytes() const { return vram_; }

    const PackShape& shape() const { return shape_; }
    const std::vector<int>& target_kv_layers() const { return shape_.target_kv_layers; }
    int block_size() const { return shape_.block_size; }
    int max_drafts() const { return shape_.block_size > 1 ? shape_.block_size - 1 : 0; }
    const std::string& weight_dtype() const { return shape_.weight_dtype; }

    /// Runs one DFly2-KV draft block (4 backbone layers + sequential AttentiveCorrection) and returns `n_out`
    /// drafted tokens and their probabilities (`n_drafts == 0` uses `max_drafts()`, clamped to `1..max_drafts()`).
    /// - `prev_hidden_dev`: target post-HC mixer hidden state at `anchor_pos - 1` (`[hidden]` FP32 on device)
    /// - `sel_ids_devs`: array of `shape_.layers` device pointers, each `[cap]` int32 QSA selected cell IDs at `anchor_pos - 1`
    /// - `step_dev`: device `[kStepCount]` int32 step record at `anchor_pos - 1`
    /// - `anchor_tok`: newly emitted token at `anchor_pos`
    /// - `rope_pos0`: rotary position of `anchor_tok` (normally `anchor_pos`; next text position under M-RoPE)
    /// - `out_corr_hidden_host` (optional): if non-null, copies `[n_drafts, hidden]` corrected hidden states to host (parity)
    bool draft(const SessionState& ss, const ModelGeometry& g, const float* prev_hidden_dev,
               const int32_t* const* sel_ids_devs, const int32_t* step_dev, int32_t anchor_tok, int32_t rope_pos0,
               int32_t* out_toks, float* out_probs, std::string& err, int n_drafts = 0,
               float* out_corr_hidden_host = nullptr, const More& more = {}, int64_t verify_pos0 = -1);

    /// Parity/testing entry point accepting explicit per-layer `QsaState` pointers (length `shape_.layers`).
    bool draft_with_states(const QsaState* const* states, const ModelGeometry& g, const float* prev_hidden_dev,
                           const int32_t* const* sel_ids_devs, const int32_t* step_dev, int32_t anchor_tok,
                           int32_t rope_pos0, int32_t* out_toks, float* out_probs, std::string& err, int n_drafts = 0,
                           float* out_corr_hidden_host = nullptr, const More& more = {},
                           const SessionState* ple_ss = nullptr, int64_t verify_pos0 = -1);

    /// Synchronize request sampling parameters for exact Traversal Verification (`temperature > 0` + coupled draft).
    void set_draft_sampling(const strata::kernels::SamplerParams& sp, bool coupled) {
        draft_sp_ = sp;
        coupled_draft_ = coupled;
        if (!coupled || sp.greedy || !(sp.temperature > 0.0f)) n_draft_dists_ = 0;
    }
    const strata::spec::DraftDist* draft_dists() const { return draft_dists_; }
    int n_draft_dists() const { return n_draft_dists_; }
    void clear_draft_dists() { n_draft_dists_ = 0; }

    int64_t rounds = 0;
    int64_t slots_computed = 0;

private:
    struct Tensor {
        std::string name;
        std::string dtype;
        int64_t rows = 0;
        int64_t cols = 0;
        uint64_t off = 0;
        uint64_t bytes = 0;
    };

    struct Mat {
        const void* ptr = nullptr;
        int rows = 0;
        int cols = 0;
        bool is_q8 = false;
    };

    struct LayerWeights {
        const float* in_norm = nullptr;
        const float* post_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        Mat q_proj, k_proj, v_proj, o_proj;
        Mat gate_proj, up_proj, down_proj;
    };

    struct GraphKey {
        int layers = 0;
        const void* k_ptr[8] = {};
        const void* v_ptr[8] = {};
        const void* pt_ptr[8] = {};
        int kv_i4r[8] = {};
        bool kv_rot[8] = {};
        bool kv_hybrid[8] = {};
        bool operator==(const GraphKey& o) const;
    };

    bool resolve_weights(std::string& err);
    bool alloc_work(std::string& err);
    void setup_sketch(const NativeHead* head, bool from_full_vocab);
    void project_single(const Mat& m, const float* x, float* y, int rows) const;
    void project_multi(const Mat* mats, float* const* ys, int n_mats, const float* x, int rows, bool x_quantized = false) const;
    void pick_slot_token(const float* h_corr, int32_t* d_tok_out, float* d_prob_out, bool xq_ready = false,
                         int32_t* m_tok_out = nullptr, float* m_prob_out = nullptr) const;
    bool sample_slot_token(const float* h_corr, int slot, uint64_t base_pos, bool xq_ready, int32_t& out_tok,
                           float& out_prob, strata::spec::DraftDist& out_dist, std::string& err);
    bool record_backbone(const QsaState* const* states, const ModelGeometry& g, const float* prev_hidden,
                         const int32_t* const* sel_ids, const int32_t* step, bool do_resolve, std::string& err);
    bool record_slot(int slot, const QsaState& st_last, const ModelGeometry& g, const int32_t* sel_last,
                     const int32_t* step, float* out_corr_hidden_host, bool write_mapped, std::string& err,
                     bool do_pick = true);
    bool ensure_graphs(const QsaState* const* states, const ModelGeometry& g, std::string& err);

    int device_ = -1;
    strata::gpu::Stream cs_ = nullptr;
    PackShape shape_{};
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string, size_t> index_;

    uint8_t* blob_ = nullptr;
    uint8_t* slab_ = nullptr;
    uint64_t vram_ = 0;

    // Resolved weight pointers into `blob_`
    const float* mask_emb_ = nullptr;
    const float* mtp_gate_ = nullptr;
    const float* mtp_enorm_ = nullptr;
    const float* mtp_hnorm_ = nullptr;
    Mat mtp_eh_proj_{};
    std::vector<LayerWeights> layers_;
    const float* final_norm_ = nullptr;
    const float* hc_hnorm_ = nullptr;
    const float* hc_enorm_ = nullptr;
    Mat hc_gate_proj_{}, hc_up_proj_{}, hc_down_proj_{};
    const float* hc_blk_sink_ = nullptr;
    const float* hc_blk_rel_bias_ = nullptr;
    const float* hc_blk_gate_bias_ = nullptr;
    const float* hc_q_norm_ = nullptr;
    const float* hc_k_blk_norm_ = nullptr;
    Mat hc_q_in_{}, hc_o_proj_{}, hc_k_blk_proj_{}, hc_v_blk_proj_{};
    // Split Q8_0 hidden-half [M, N] and embed-half [M, N] views for the 5 HC projections (0 extra VRAM):
    // W_h * rms(h[0..B-1]) runs once per round (batched B=8), halving per-slot HC weight bandwidth.
    bool hc_split_q8_ = false;
    Mat hc_gate_h_{}, hc_gate_e_{};
    Mat hc_up_h_{}, hc_up_e_{};
    Mat hc_q_h_{}, hc_q_e_{};
    Mat hc_k_blk_h_{}, hc_k_blk_e_{};
    Mat hc_v_blk_h_{}, hc_v_blk_e_{};
    const uint16_t* hc_blk_gate_w_ = nullptr;

    // Work buffers carved from `slab_`
    float* h_ = nullptr;            ///< [B, N]
    float* xn_ = nullptr;           ///< [B, N]
    float* fused_ = nullptr;        ///< [N]
    float* anchor_emb_ = nullptr;   ///< [N]
    float* prev_emb_ = nullptr;     ///< [N]
    float* cat_ = nullptr;          ///< [2 * N]
    float* qfull_ = nullptr;        ///< [B, NH * 2 * HD]
    float* qcur_ = nullptr;         ///< [B, NH * HD]
    float* qctx_ = nullptr;         ///< [B, NH * HD] (rotated copy when KV uses FWHT)
    float* kd_ = nullptr;           ///< [B, NKV * HD]
    float* vd_ = nullptr;           ///< [B, NKV * HD]
    float* o_ctx_ = nullptr;        ///< [B, NH * HD]
    float* m_ctx_ = nullptr;        ///< [B, NH]
    float* l_ctx_ = nullptr;        ///< [B, NH]
    float* attn_ = nullptr;         ///< [B, NH * HD]
    float* attn_gated_ = nullptr;   ///< [B, NH * HD]
    float* o_proj_out_ = nullptr;   ///< [B, N]
    float* gate_buf_ = nullptr;     ///< [B, I]
    float* up_buf_ = nullptr;       ///< [B, I]
    float* glu_buf_ = nullptr;      ///< [B, I]
    float* hc_delta_ = nullptr;     ///< [N]
    float* hc_attn_delta_ = nullptr;///< [N]
    float* hc_hn_buf_ = nullptr;    ///< [B, N] rms(h[0..B-1], hc_hnorm_) for split HC + block gate
    float* hc_en_buf_ = nullptr;    ///< [N] rms(e_prev, hc_enorm_) for split HC + block gate
    float* hc_gate_h_out_ = nullptr;///< [B, HCI] precomputed W_h * rms(h[0..B-1])
    float* hc_up_h_out_ = nullptr;  ///< [B, HCI]
    float* hc_q_h_out_ = nullptr;   ///< [B, NH * HD]
    float* hc_k_h_out_ = nullptr;   ///< [B, NKV * HD]
    float* hc_v_h_out_ = nullptr;   ///< [B, NKV * HD]
    float* hc_blk_k_ = nullptr;     ///< [kMaxBlockSlots, NKV * HD]
    float* hc_blk_v_ = nullptr;     ///< [kMaxBlockSlots, NKV * HD]
    float* rope_dev_ = nullptr;     ///< [B, rotary_dim]
    float* rope_inv_freq_dev_ = nullptr; ///< [rotary_dim / 2] precomputed inverse frequencies on device
    float* qsa_scratch_ = nullptr;  ///< [B * qsa_decode_attn_scratch_floats]
    int32_t* bcast_ids_ = nullptr;  ///< [B * cap]
    int32_t* bcast_steps_ = nullptr;///< [B * kStepCount]
    float* prev_hidden_buf_ = nullptr; ///< [N] fixed-address staging for graph capture
    int32_t* sel_buf_ = nullptr;    ///< [layers * cap] fixed-address staging for graph capture
    int32_t* step_buf_ = nullptr;   ///< [kStepCount] fixed-address staging for graph capture
    int32_t* d_toks_ = nullptr;     ///< [kMaxBlockSlots] (slot 0 = anchor, 1..B-1 = drafts)
    float* d_probs_ = nullptr;      ///< [kMaxBlockSlots]
    uint8_t* xqp_ = nullptr;        ///< planar int8 activations for df2_gemm
    float* xdp_ = nullptr;          ///< planar fp32 scales for df2_gemm
    uint8_t* xq_head_ = nullptr;    ///< q8_1 single-row activation for target NativeHead
    int64_t qsa_cap_ = 0;

    // Split GPU command graphs (fused backbone + slot 0 + slot 1, and each sequential slot 2..B-1)
    strata::gpu::Graph* graph_bb_slot1_ = nullptr;
    strata::gpu::Graph* graph_slot_[kMaxBlockSlots] = {};
    strata::gpu::Event* ev_draft_ = nullptr;
    GraphKey graph_key_{};
    bool graphs_disabled_ = false;
    bool graph_warmed_ = false;
    bool head_is_full_vocab_ = false;
    bool mapped_out_ = false;
    std::vector<double> rope_inv_freq_;
    double prof_bb_ms_ = 0.0;
    double prof_slot_ms_ = 0.0;
    int64_t prof_rounds_ = 0;
    int64_t prof_slots_ = 0;

    // Host staging (pinned; m_toks_/m_probs_ are device-accessible mapped pointers when mapped_out_ is true)
    float* h_rope_ = nullptr;
    int32_t* h_toks_ = nullptr;
    float* h_probs_ = nullptr;
    int32_t* m_toks_ = nullptr;
    float* m_probs_ = nullptr;
    strata::kernels::SampleCandidates* d_cand_ = nullptr;
    strata::kernels::SampleCandidates* h_cand_ = nullptr;
    strata::spec::DraftDist draft_dists_[kMaxBlockSlots] = {};
    int n_draft_dists_ = 0;
    strata::kernels::SamplerParams draft_sp_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    bool coupled_draft_ = false;

    // Target head / embedding bindings
    bool bound_ = false;
    EmbedFn embed_;
    HeadLogitsFn raw_head_logits_;
    const NativeHead* native_head_ = nullptr;
    SharedHead shared_{};
    std::unique_ptr<DraftSubset> subset_;
    std::shared_ptr<DraftHeadSketch> sketch_;
    const uint8_t* head_w_ = nullptr;
    const int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    int head_type_ = -1;
    bool dhead_shared_ = false;
    float* logits_ = nullptr;       ///< [n_dvocab] single-slot logits
};

}  // namespace strata::core
