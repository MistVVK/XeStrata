// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/mtp.hpp - plan v0.3 P6: the MTP draft layer on the GPU.
//
// The model ships one multi-token-prediction layer (vLLM 0.30.0 `qwen4_exp` MTP; transcribed and validated in
// `tools/mtp_probe.py`, where it accepts 0.89 / 0.86 / 0.85 of greedy drafts at steps 1-3).  Cell i of its
// sequence pairs the main model's final multi-stream residual at position i with the token at position i+1, at
// rope position i (vLLM's convention); its output predicts the token at position i+2, and its own residual feeds
// the next draft step.
//
//   e = fc_embedding(rms(embed(tok)) * (1+w))           h = fc_hidden per stream(rms_10240(R) * (1+w))
//   R = h + e  ->  attention hyper-connection  ->  QSA attention (own K/V)  ->  MLP hyper-connection  ->
//   MoE (512 experts, top-10, shared expert)  ->  R += y * 2 sigmoid(inject / hc)  ->  final mixer  ->  head
//
// Runtime choices, each a trade of exactness for simplicity that only affects DRAFT quality, never the output
// (the verify window decides every emitted token):
//   * the large projections run as Q8_0 through the multi-column MMVQ (`tools/mtp_rt.py` quantizes them);
//   * the attention is DENSE over every cell the layer has seen - identical to the model's sparse selection
//     below 2,051 cells - so speculative cells (draft steps, rejected window rows) never touch indexer state and
//     are simply overwritten when their positions are processed again;
//   * all 512 routed experts live in VRAM (708 MB) and run through the grouped hit kernels.
#pragma once

#include "strata/core/draft_head.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/spec/traversal_verify.hpp"

#include "strata/core/gpu.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

// Default-on native MTP optimizations; 0 keeps the previous path for comparison.
bool mtp_kv_snap_enabled();

class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();
    /// Everything given back (VRAM, the host staging, the streams and graphs): the engine's start measured that no
    /// drafter or DFlash2 decodes faster.  The drafter is as a new one after this (unloaded).
    void release();
    /// The layer's weights, its draft head (unless `keep_head`: DFlash2 reads the same gathered rows), its buffers,
    /// graphs and host staging given back, its K/V kept: a parked or saved conversation carries the draft layer's
    /// K/V (conversation_snapshot_*, conversation_kv_*), so the engine keeps that part when the start's measurement
    /// chose DFlash2 or no drafter.  Nothing drafts or reads a prompt with it after this; kv_state() and kv_restore()
    /// still work.
    void release_weights(bool keep_head);
    bool loaded() const { return dense_ != nullptr; }
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    /// Loads `rt_dir` (from tools/mtp_rt.py) and allocates the layer's K/V and buffers for up to `max_t` rows.
    /// Call before the VRAM expert tier is sized: this takes ~0.9 GB.
    /// `shared` (--batch-mtp's slot drafters): its weights are used, not loaded again; this one keeps its own state.
    bool load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
              int64_t window = 32768, const MtpDrafter* shared = nullptr);
    /// The prompt's length: prefill() skips the cells the attention window can never reach again.
    void set_prompt_len(int64_t n) { prompt_len_ = n; }
    /// At most this many drafts per round (below max_t - 1): a window longer than the MTP's comes from elsewhere.
    void set_max_drafts(int k) { max_drafts_ = k; }
    int max_drafts() const { return max_drafts_; }
    int max_t() const { return max_t_; }
    /// --mtp-hnorm stream (opt-in; before the first draft or prefill): pre_fc_norm_hidden normalizes each
    /// hyper-connection stream on its own, as llama.cpp's qwen4exp MTP graph does, instead of one RMS over all four.
    void set_hnorm_per_stream(bool on) { hnorm_stream_ = on; }
    bool hnorm_per_stream() const { return hnorm_stream_; }
    /// STRATA_MTP_TOP2=1 (diagnostic): draft j's runner-up token in the last draft() (-1 = unknown)
    static bool top2_env();
    int32_t top2(int j) const { return j >= 0 && j < (int) top2_.size() ? top2_[(size_t) j] : -1; }
    uint64_t vram_bytes() const { return vram_; }
    /// Device bytes reclaimed when releasing this drafter (`keep_kv` keeps only the K/V state for saved sessions).
    uint64_t releasable_vram_bytes(bool keep_kv) const {
        return keep_kv && vram_ > kv_vram_bytes_ ? vram_ - kv_vram_bytes_ : vram_;
    }
    /// The 512 routed experts moved from VRAM to pinned host memory, which the drafter's kernels read in place (the
    /// few a draft routes to): a card the expert cache would otherwise leave short (generate's cache sizing).  Fails,
    /// leaving them where they are, where this GPU's kernels cannot read host memory or none can be pinned.  The slot
    /// drafters that share them follow with share_experts.
    bool experts_to_host(std::string& err);
    bool experts_on_host() const { return experts_host_; }
    /// The draft head's token subset is read from `name` beside the layer in place of draft_vocab.bin (before bind):
    /// the English subset setup puts there, a card the expert cache would otherwise leave short.  False (nothing
    /// changed) where the file is not there or holds no fewer tokens.
    bool use_vocab_file(const std::string& name);
    const std::string& vocab_file() const { return vocab_file_; }
    void share_experts(const MtpDrafter& owner) { experts_ = owner.experts_; experts_host_ = owner.experts_host_; }
    /// DF-05: the gathered (or zero-copy) draft-head rows and vocabulary (this drafter keeps owning them), for the
    /// DFlash2 drafter to share when they are the same head and vocabulary file.  rows null: full/zero-copy head.
    struct SharedHead {
        const uint8_t* rows = nullptr;
        const int32_t* vocab_dev = nullptr;
        int64_t n = 0;
        int type = -1;
        std::shared_ptr<DraftSubset> subset;
    };
    SharedHead shared_head() const;
    /// Seeds dynamic zero-copy draft-head slots (most-recent-first) from prompt tokens (no-op unless zero-copy subset).
    bool seed_dynamic_tokens(const int32_t* ids, int64_t n, std::vector<int32_t>* dirty_out = nullptr);
    /// Admits newly emitted out-of-subset tokens into dynamic zero-copy draft-head slots.
    bool observe_dynamic_tokens(const int32_t* toks, int64_t n, std::vector<int32_t>* dirty_out = nullptr);
    void set_parkable_head(bool on) { parkable_head_ = on; }
    bool head_can_park() const { return subset_ && subset_->can_park(); }
    uint64_t parkable_head_bytes() const { return subset_ ? subset_->bytes() : 0; }
    bool park_head(std::string& err, bool* returned = nullptr) { return subset_ && subset_->park(err, returned); }
    bool restore_head(std::string& err) { return subset_ && subset_->restore(err); }

    /// The draft layer's K/V state (read-only: --serve's STRATA_STATE_HASH check hashes it)
    const QsaState& kv_state() const { return st_; }
    /// KV streaming: refill the ring of the drafter's window from its host copy for a sequence that continues at
    /// `upto` (a conversation-cache resume). No-op unless the drafter's K/V is a ring.
    void kv_restore(int64_t upto);
    /// The VRAM bind() will allocate for a native head of `head_row_bytes` per vocabulary row: the draft logits and
    /// the draft head over rt/draft_vocab.bin's subset.  The expert cache is sized before bind(), so it reserves this.
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const;
    /// The main model's embedding and head, and the verify window's final residuals (T rows, hc*n_embd each).
    bool bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
              const MtpDrafter* shared = nullptr, bool prompt_only = false);

    /// Prompt cells [cell0, cell0 + n): residual rows `R_rows` (device, hc*n_embd each) and `next_tokens` (host,
    /// the token at position cell+1).  Runs in batches of up to max_t rows.
    /// `sync` false: returns without waiting for the drafter's stream (the caller orders on it: `stream()`).
    bool prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                 bool sync = true);
    /// --pipeline-windows: capture the prefill graphs and size its input records for windows of up to max_t rows now,
    /// so a later prefill(sync = false) of a window neither captures nor allocates (both wait for the device).
    bool prepare_prefill(std::string& err);
    /// Orders `verify_stream` (on the same device) or host-syncs before the verifier overwrites `R_` after an
    /// asynchronous `prefill(..., sync=false)` (v5 §2.2.2).
    bool wait_prefill_read(strata::gpu::Stream verify_stream, int verify_dev, std::string& err);
    strata::gpu::Stream stream() const { return cs_; }

    /// Whether the chain drafts one more after `n` drafts, whose probabilities are probs[0..n-1] (the window's own
    /// rule: the policy's expected tokens per ms, or a floor on the last draft's probability); empty = every draft.
    using More = std::function<bool(int n, const float* probs)>;

    /// One round: catch-up over T cells from `p` (rows = the window's final residuals, `tokens` = the window's
    /// argmaxes: row t pairs R_{p+t} with the token at p+t+1), then the draft chain from row `a` (the last
    /// accepted row) for T-1 drafts at cells p+a+1 ...  `drafts` gets T-1 tokens.
    bool draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
               float* probs = nullptr, const More& more = {}, int* n_drafts = nullptr);

    /// The first round: one cell (`cell`) from `R_row` (device) and `token` -> T-1 drafts.
    bool draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                     float* probs = nullptr, const More& more = {}, int* n_drafts = nullptr);

    /// Device-side single-sync draft chain submission: catches up only the accepted rows [0..a] (keeping rejected KV
    /// rows uncommitted with zero rollback cost), submits `n_drafts` chained steps back-to-back on `stream()` with
    /// zero intermediate host syncs, and writes [tokens[a], draft_0, ..., draft_{n-1}] directly into
    /// `verify_tokens_device()` on device. Wait on `chain_event()` from the verify stream to submit verify + draft
    /// together with one sync per cycle, then call `draft_chain_collect()`.
    bool draft_chain_submit(int T, const int32_t* tokens, int64_t p, int a, int n_drafts, std::string& err);
    bool draft_chain_collect(int32_t* drafts, float* probs, int* n_drafts, std::string& err);
    /// Device buffer [0..max_t_-1] populated on device by the draft chain: slot 0 = anchor token, slots 1..n = drafts.
    const int32_t* verify_tokens_device() const { return verify_ids_dev_; }
    /// Event recorded at the end of `draft_chain_submit()` / `chain_launch()` for cross-stream GPU-to-GPU ordering.
    strata::gpu::Event* chain_event() const { return ev_chain_; }
    /// Committed KV cell horizon (draft cells at >= this horizon are uncommitted and overwritten with zero rollback).
    int64_t committed_kv_cells() const { return committed_kv_cells_; }
    /// Whether the 2-stage exact sketch LM head is active on this drafter.
    bool sketch_active() const { return sketch_ != nullptr; }

    /// COUPLED DRAFT SAMPLING (core/coupled_draft.hpp; STRATA_SPEC_COUPLED=1, set up by bind()): the request's
    /// sampling.  A sampled request (temperature > 0, not greedy) then drafts by SAMPLING with the target's chain and
    /// the target's Philox draw for the verifying row, and `probs` is the draft's probability under that chain; a
    /// greedy one keeps the argmax drafts and their graphs.  A no-op when the switch is off.
    void set_draft_sampling(const strata::kernels::SamplerParams& sp);
    /// Coupled mode with penalties: the history the next draft() chain starts from - what the session holds after the
    /// window's commit (`tail`) and the window's pick at its last accepted row (`next`, the next window's row 0).
    void set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next);
    bool coupled() const { return coupled_active_; }
    /// Top-K draft distributions from the last coupled draft round (populated under XESTRATA_DRAFT_VERIFY=traversal).
    const strata::spec::DraftDist* draft_dists() const { return draft_dists_; }
    int n_draft_dists() const { return n_draft_dists_; }

    // ---- --pipeline-windows 2 (upstream 8ba583fe): the chain as one asynchronous launch (the round and its steps back
    // to back, no host wait), its first `n_force` steps fed the given tokens instead of their own picks (teacher
    // forcing: the drafts of a window already in flight), each output read once the event after its step has completed.
    /// Before `load`: the round/step graphs get the forcing kernel (a no-op while its token is -1).
    void set_force_capture(bool on) { force_on_ = on; }
    /// The rows the next round reads (null: the bound `window_R`), copied into the bound buffer before the round.
    void set_source_R(const float* rows) { src_R_ = rows; }
    /// Capture the round graphs for T = 1..max_t and every step graph now (a capture syncs the drafter's stream).
    bool prepare_chain(std::string& err);
    /// The catch-up over T cells from `p` (as draft()), then `n_out` outputs from row `a`: output j is the chain's
    /// own pick, and step j (1 <= j <= n_force) takes force[j - 1] as its input token instead of output j - 1.
    /// `n_early`: an event after each of the first `n_early` outputs (chain_outputs_ready).
    bool chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force, int n_out,
                      int n_early, std::string& err);
    /// More outputs of the last chain, up to `n_out` in all: its next steps queued behind the ones already launched (a
    /// step is a graph of its own and every step's cell was staged by chain_launch), each with its event.  The chain
    /// may still be running or have ended; nothing else may have run on the drafter since.  Needs the chain launched
    /// with n_early == n_out.  The pipelined decode (XESTRATA_PIPELINE_LAZY_CHAIN) asks for a step only once the
    /// outputs before it say it can be used.
    bool chain_extend(int n_out, std::string& err);
    /// 1: every output is in chain_tok()/chain_prob(); 0: still running; -1: an error.
    int chain_poll(std::string& err);
    /// How many of the chain's first outputs (up to `n_early`; all of them once the chain is done) have landed in
    /// chain_tok()/chain_prob(); -1: an error.
    int chain_outputs_ready(std::string& err);
    bool chain_live() const { return chain_live_; }
    const int32_t* chain_tok() const { return chain_tok_; }
    const float* chain_prob() const { return chain_prob_; }

    double ms_draft = 0, ms_prefill = 0;
    int64_t rounds = 0;

    /// E-9 (upstream c6c6594): the prompt path computes this layer's prompt K/V in batches (Prefill::draft_kv): its
    /// tensors, its K/V state, the first cell a round can still read, its device, and a wait for its own stream.
    const float* tensor_f32(const char* name) const { return f32(name); }
    const uint16_t* tensor_bf16(const char* name) const { return bf16(name); }
    const void* tensor_q8(const char* name) const { return q8(name); }
    int tensor_q8_type(const char* name) const { return q8_type(name); }   // Q8_0, or kNativeQ8Rows once rewritten
    QsaState& kv_state_rw() { return st_; }
    int64_t first_needed() const { return (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0; }
    int device() const { return device_; }
    bool idle(std::string& err);

private:
    bool record_forward(int T, int step_row0, strata::gpu::Stream cs, std::string& err, bool rest_only = false);
    bool capture_prefill(int T, std::string& err);
    bool capture_prefill_dev(int T, std::string& err);   ///< E-4: without the mapped staging (inputs copied on device)
    bool capture_round(int T, bool coupled, std::string& err);
    bool capture_step(int j, bool coupled, std::string& err);
    strata::gpu::Graph* step_exec_[9] = {};
    // coupled draft sampling: its own round/step graphs (the argmax ones stay as they were), the request's
    // parameters and the penalty ring (mapped staging + device copies), the split scratch, token id -> subset index
    bool setup_coupled(std::string& err);
    strata::gpu::Graph* round_exec_c_[9] = {};
    strata::gpu::Graph* step_exec_c_[9] = {};
    bool coupled_ok_ = false, coupled_active_ = false;
    bool coupled_rec_ = false;   ///< record_forward: the full layer ends in the coupled sampler (draft coupled_j_)
    int coupled_j_ = 0;
    strata::kernels::SamplerParams *h_cparams_ = nullptr, *m_cparams_ = nullptr, *cparams_ = nullptr;
    int32_t *h_chist_ = nullptr, *m_chist_ = nullptr, *cring_ = nullptr, *dinv_ = nullptr;
    strata::spec::DraftDeviceOut *h_cdist_ = nullptr, *m_cdist_ = nullptr;
    strata::spec::DraftDist draft_dists_[strata::kernels::kVerifyNarrowT] = {};
    int n_draft_dists_ = 0;
    void* cscratch_ = nullptr;
    const float* f32(const char* name) const;
    const uint16_t* bf16(const char* name) const;
    const uint8_t* hc_q8(const char* name) const;
    const void* q8(const char* name) const;
    int q8_type(const char* name) const;   // the GGML type to read a q8 tensor with: Q8_0, or kNativeQ8Rows once rewritten

    const ModelGeometry* g_ = nullptr;
    SessionState* ss_ = nullptr;
    const WeightTable* wt_ = nullptr;
    const NativeHead* head_ = nullptr;
    const float* window_R_ = nullptr;
    int max_t_ = 0;
    int device_ = -1;   ///< the device `load` ran on: the public calls switch to it (layer split)
    int max_drafts_ = 1 << 30;
    bool hnorm_stream_ = false;
    void record_top2(int j);
    std::vector<int32_t> top2_, dvocab_host_;
    std::vector<float> lg_host_;
    int64_t n_vocab_ = 0;
    uint64_t vram_ = 0;
    uint64_t kv_vram_bytes_ = 0;
    strata::gpu::Stream cs_ = nullptr;
    strata::gpu::Stream side_ = nullptr;   ///< the shared expert's branch of the draft graphs
    strata::gpu::Graph* prefill_exec_[9] = {};
    strata::gpu::Graph* prefill_dev_exec_[9] = {};
    // --pipeline-windows 2 (chain_launch)
    bool ensure_subset_ids_synced(std::string& err);
    bool stage_source_R(int T, std::string& err);   ///< set_source_R's rows into the bound buffer
    bool force_on_ = false, chain_live_ = false;
    const float* src_R_ = nullptr;
    int32_t *h_force_ = nullptr, *m_force_ = nullptr;   ///< the forced tokens (mapped), -1 = the step's own pick
    strata::gpu::Event* ev_chain_ = nullptr;
    strata::gpu::Event* ev_step_[8] = {};               ///< after each of the first n_early outputs
    strata::gpu::Event* ev_draft_ = nullptr;            ///< draft(): after each launch, read by its wait (#78)
    int steps_seen_ = 0, chain_n_ = 0, chain_early_ = 0;
    int32_t chain_tok_[8] = {};
    float chain_prob_[8] = {};
    int32_t* pf_dev_ = nullptr;   ///< E-4: a prompt's rows' token / step / position records, uploaded at once
    int64_t pf_cap_ = 0;          ///< its capacity in ints
    /// upstream #1996: those records' pinned host side and the event of the copy that last read it (a pageable source
    /// went out of scope before an asynchronous copy read it)
    int32_t* pf_host_ = nullptr;
    int64_t pf_host_cap_ = 0;
    strata::gpu::Event* pf_ev_ = nullptr;
    strata::gpu::Event* pf_r_done_ = nullptr;
    bool pf_r_done_live_ = false;
    strata::gpu::Graph* round_exec_[9] = {};

    struct Tensor {
        std::string name, kind;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
        uint64_t hc_q8_off = ~uint64_t{0};
        bool q8_rows = false;   // a Q8_0 matrix rewritten into kNativeQ8Rows' layout at load (the aligned read)
        bool q4_1 = false;      // a Q8_0 matrix quantized in place to Q4_1 at load (XESTRATA_MTP_Q4)
    };
    std::vector<Tensor> tensors_;
    uint8_t* dense_ = nullptr;
    uint8_t* hc_q8_ = nullptr;   ///< quantized row-split copies of the 6 hyper-connection down/up matrices (+ optional router Q8)
    uint8_t hc_q8_fmt_ = 0;      ///< strata::kernels::HcQuantFmt for hc_q8_
    const uint8_t* router_q8_ = nullptr;   ///< Q8_0 row-split copy of mlp.gate.weight inside hc_q8_ (when quantized)
    // a slot drafter borrows the immutable weights and the draft head; each still owns its state and scratch
    bool owns_weights_ = true;
    bool owns_draft_head_ = true;
    bool parkable_head_ = false;
    uint8_t* experts_ = nullptr;
    bool experts_host_ = false;   ///< experts_ is pinned host memory (experts_to_host)
    void* state_arena_ = nullptr;
    QsaState st_;
    void* arena_ = nullptr;

    // mapped staging: tokens, step records (2*max_t rows), positions per head (2*max_t rows), the selected row,
    // the drafts out
    int32_t *h_tok_ = nullptr, *m_tok_ = nullptr, *h_step_ = nullptr, *m_step_ = nullptr;
    int32_t *h_pos_ = nullptr, *m_pos_ = nullptr, *h_row_ = nullptr, *m_row_ = nullptr;
    int32_t *h_out_ = nullptr, *m_out_ = nullptr;
    float *h_prob_ = nullptr, *m_prob_ = nullptr;   // each draft's probability under the draft layer
    // the draft head: the main head's rows for a token subset (rt/draft_vocab.bin), dynamic shortlist, or whole head
    uint8_t* dhead_ = nullptr;   ///< subset_ or shortlist_ rows, ids and size, or null (the whole/zero-copy head)
    bool zero_copy_sub_ = false;
    bool has_subset() const { return dhead_ != nullptr || zero_copy_sub_; }
    std::shared_ptr<DraftSubset> subset_;
    std::shared_ptr<DraftShortlist> shortlist_;
    /// The 2-stage exact sketch draft head (DraftHeadSketch), preferred on large vocabularies when measured faster.
    std::shared_ptr<DraftHeadSketch> sketch_;
    /// The draft head at 2 bits (DraftHeadInt2), where this device drafts faster with it; shared with --batch-mtp's
    /// drafters as the head itself is.
    std::shared_ptr<DraftHeadInt2> int2_;
    bool setup_shortlist();
    bool setup_sketch(const uint8_t* host_rows);
    void setup_int2(const uint8_t* host_rows = nullptr);
    void setup_fast_head();
    int32_t* dvocab_ = nullptr;
    int64_t n_dvocab_ = 0;
    std::string rt_dir_;
    std::string vocab_file_ = "draft_vocab.bin";
    int64_t window_ = 0;        // attention over the last window_ cells (0 = every cell)
    int64_t prompt_len_ = 0;
    int64_t committed_kv_cells_ = 0;
    int eager_depth_ = 2;       // adaptive device-side burst depth for draft()
    double ema_drafts_ = 2.0;   // EMA of steps kept by `more`
    float* probs_ = nullptr;
    // device
    int32_t *tok_ = nullptr, *step_ = nullptr, *pos_ = nullptr, *row_ = nullptr;
    int32_t* verify_ids_dev_ = nullptr;   ///< on-device verify pass token ID list [anchor, draft_0, ...]
    float *Rin_ = nullptr, *R_ = nullptr, *emb_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *hn_ = nullptr, *h2_ = nullptr;
    float *mixed_ = nullptr, *inj_ = nullptr, *inj2_ = nullptr, *lo_ = nullptr, *rs_ = nullptr, *bo_ = nullptr;
    float* xn_ = nullptr;
    uint8_t* xq_ = nullptr;
    float *qfull_ = nullptr, *qcur_ = nullptr, *kcur_ = nullptr, *vcur_ = nullptr, *attn_ = nullptr, *attn32_ = nullptr;
    float* attn_scratch_ = nullptr;
    float *logits_ = nullptr, *w_ = nullptr, *shared_ = nullptr, *parts_ = nullptr, *y_ = nullptr, *sample_ = nullptr;
    /// gr_read's scratch of the drafter's own, not the session's ss.block.gr: the last stage's verifier uses that one,
    /// and with --pipeline-windows a chain and that stage's window can run on the card at once (upstream 553b0b78)
    strata::kernels::GrWorkspace own_gr_;
    int32_t *ids_ = nullptr, *hit_slot_ = nullptr, *hit_dst_ = nullptr, *hit_count_ = nullptr, *out_ids_ = nullptr;
    uint8_t* hit_xq_ = nullptr;
    unsigned long long* grp_ptr_ = nullptr;
    int32_t *grp_start_ = nullptr, *grp_counts_ = nullptr;
    float* hit_xs_ = nullptr;
    void* hit_scratch_ = nullptr;
    float* sh_scratch_ = nullptr;
    float* head_logits_ = nullptr;
    float* dummy_inj_ = nullptr;
    int64_t cap_ = 0, attn_scratch_floats_ = 0;
};

}  // namespace strata::core
