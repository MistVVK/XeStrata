// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/core/dflash2.hpp - the DFlash2 block drafter, for every engine (Qwen3.8-Flash-Next's today; the
// mechanism is the plain engine's too, over its own embedding and head).
//
// incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0) is a block drafter: 5 transformer layers of hidden 2560 that read
// the target's hidden states (the mean of the hyper-connection streams after the pack's tap layers) as context and,
// from the last accepted token plus 7 mask tokens, produce 7 draft tokens in one forward pass.  A candidate selector
// (the head's top-16 per row, a rank-256 bilinear score between the previous pick and each candidate) picks the path
// left to right.  tools/dflash2_pack.py packs it (Q4_0 or Q8_0 matrices, bf16 or Q4_0 selector codebooks).
//
//   context    taps (ntap x 2560 per accepted row) -> fc -> hidden_norm -> per layer K (norm + rope) and V -> ring slot pos % R
//   block      8 rows: embed(anchor), embed(mask) x 7; per layer
//                rms -> dynamic 2-tap conv (prepare) -> q, k, v -> q/k norm + rope -> attention over the ring + the block's own keys
//                -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate/up -> silu*up -> down -> conv (finish) + residual
//   selector   final norm -> head over the draft vocabulary (rows 1..7) -> top-16 -> walk
//
// The ring holds only COMMITTED rows (an accepted window row's taps arrive after the verify window), and the block's
// keys stay outside it, so a rejected draft leaves nothing to roll back.  One graph per context-row count n = 1..8
// holds the context update and the block; the host stages the positions, the anchor and the rope tables (computed on
// the host: no device FP64) and waits for the 7 drafts.  A draft only proposes: the verify window decides every
// emitted token, so the drafter changes the speed, never the answer.
#pragma once

#include "strata/core/coupled_draft.hpp"
#include "strata/core/draft_head.hpp"
#include "strata/core/draft_ring_log.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = strata::kernels::kVerifyNarrowT;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kMaxRows = strata::kernels::kWindowMaxT;
    static constexpr int kMaxDrafts = kMaxRows - 1;
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// A pack's tap layers, hidden size and vocabulary, and the bytes its tensors take on the GPU, from its index
    /// alone (nothing is loaded): an engine sets its taps before the drafter is loaded and checks the pack is its
    /// model's (the hidden size, the vocabulary, the taps inside the model's layers).
    struct PackShape { std::vector<int> taps; int hidden = 0; int64_t vocab = 0; uint64_t bytes = 0; bool causal = false; };
    static bool read_shape(const std::string& pack_path, PackShape& shape, std::string& err);
    /// Reads the pack (tools/dflash2_pack.py) to the GPU `device` and allocates the ring and the buffers.
    bool load(const std::string& pack_path, int device, std::string& err);
    /// Set before load: reserve the wider buffers only when a caller will measure or use them.
    void set_capacity_rows(int rows);
    /// The rows its windows are sized for: what set_capacity_rows asked until load, then the load's
    int capacity_rows() const { return device_ >= 0 ? capacity_rows_ : requested_capacity_rows_; }
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).  The head's
    /// rows over the subset are gathered once (core/draft_head, the MTP drafter's shared part).
    bool bind(const WeightTable& wt, const ModelGeometry& g, const NativeHead* head, const std::string& vocab_file,
              std::string& err);
    /// XESTRATA_DF2_HEAD=native: skip gathering a pruned draft-vocabulary head copy and share the target's whole head.
    static bool head_native();
    /// XESTRATA_DF2_COMPACT_CB=auto|1|0 (default on): keep selector codebooks in host RAM and cache only the active
    /// draft vocabulary rows (+ 1 anchor fallback row) in VRAM.
    static bool compact_cb_enabled();
    /// The MTP drafter's gathered (or zero-copy) draft-head rows and vocabulary (it keeps owning them) when they are
    /// the same head and vocabulary file: bind then uses them instead of a second copy.
    struct SharedHead {
        const uint8_t* rows = nullptr;
        const int32_t* vocab_dev = nullptr;
        int64_t n = 0;
        int type = -1;
        std::shared_ptr<DraftSubset> subset;
    };
    void share_head(const SharedHead& s) { shared_ = s; }
    /// Seeds dynamic zero-copy draft-head slots (most-recent-first) from prompt tokens and syncs compact codebooks.
    void seed_dynamic_tokens(const int32_t* prompt_ids, int64_t n);
    /// Admits newly emitted out-of-subset tokens into dynamic zero-copy draft-head slots and syncs compact codebooks.
    void observe_dynamic_tokens(const int32_t* toks, int64_t n);
    /// Syncs compact codebook rows for externally dirtied dynamic subset slots (when sharing a DraftSubset with PlainModel/MTP).
    bool sync_compact_codebook_slots(const std::vector<int32_t>& slots, const int32_t* ids_host);
    /// Synchronizes any pending dynamic DraftSubset replacements (owned or shared with MTP/PlainModel) into compact codebooks.
    bool sync_active_subset();
    /// Attaches a shared DraftSubset owned by PlainModel for dynamic token/codebook synchronization in bind_host().
    void attach_host_subset(const std::shared_ptr<DraftSubset>& sub) { host_subset_ = sub; }
    bool head_shared() const { return dhead_shared_; }
    /// A test's embedding and head: raw callbacks (the head runs over the q8_1 rows this drafter quantizes - `xq`,
    /// or the same rows in fp32, `xf`, for a head of bf16 rows - `head_rows` rows of the native form, or the gathered
    /// subset).
    using EmbedFn = std::function<bool(const int32_t* tokens_dev, int n, float* out, void* stream, std::string& err)>;
    using HeadFn = std::function<void(const uint8_t* rows, const uint8_t* xq, const float* xf, int n, float* y,
                                      void* stream)>;
    bool bind_raw(EmbedFn embed, HeadFn head, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab,
                  std::string& err, bool defer_codebooks = false);
    /// The plain engine's: its embedding is dequantized on the host a token at a time (the table stays in the model's
    /// mapping), so the drafter asks for two rows only - the mask token's once here, the anchor's as it stages a
    /// round - and the round's graph copies them into the block.  `head_rows` rows of the head, `vocab_dev` (null:
    /// the whole head) the token of each row, the engine's (it keeps owning it).  When `head_rows_dev` and `head_type`
    /// are provided, may build an INT4-G16 draft head copy (`XESTRATA_DRAFT_INT4=auto|1|0`).
    using HostEmbedFn = std::function<bool(int32_t token, float* row)>;
    bool bind_host(HostEmbedFn embed, HeadFn head, int64_t head_rows, const int32_t* vocab_dev, std::string& err,
                   const void* head_rows_dev = nullptr, int head_type = -1, size_t head_row_bytes = 0);
    /// Whether this drafter uses a quantized INT4-G16 draft head for logit computation.
    bool head_int4_active() const { return head_int4_ != nullptr; }
    /// Everything this drafter holds on the GPU and in RAM given back (the pack, the work buffers and the rings, the
    /// draft head and logits it owns, the ring log and its stash, the stream and the graphs): the engine's startup
    /// measurement drops the drafter that lost.  It is unloaded after this (load again to use it).
    void release();
    bool loaded() const { return blob_ != nullptr; }
    /// The host memory the drafter holds (the staging and the ring log with its stash).
    uint64_t ram_bytes() const;

    /// A new request: the ring is empty again.
    void reset();
    /// Serve: a request starts with prompt `ids` (n tokens) and the session continues at `resume`.  The drafter keeps
    /// the token history of the rows its ring was filled for, and (the ring log) the activation rows those K/V rows
    /// were made from.  The window the first draft reads is positions n - 2047 ... n - 1; the part below `resume` is
    /// not read again by the prompt, so it must already be in the ring: a lineage whose history agrees with
    /// ids[0, resume) has its overwritten slots rebuilt from the log; a parked lineage (the stash) that agrees is
    /// swapped in; neither: the ring starts over and `*cold` is set (the drafts are poor for the first rounds, never
    /// wrong: the verify decides).  `*cold` is also set when some of the window's rows were never logged.
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    /// The ring log (XESTRATA_DF2_RING_LOG=0 turns it off, the pre-log behaviour for A/Bs; XESTRATA_DF2_LOG_MIB sets
    /// the stash, default 256): every context update copies the quantized activation rows the K/V of the layers are
    /// made from (2560 int8 codes + 80 block scales a position, 2.9 KB) into a host log of the lineage; a rebuild runs
    /// the K/V projections, norms, rope and ring writes over the logged rows with the same kernels, so the rebuilt
    /// K/V bytes are those of the original update.
    using RingStats = DraftRingHistory::Stats;
    RingStats ring_stats;
    int64_t last_rebuilt = 0, last_missing = 0;
    double last_ms = 0;
    bool last_swapped = false;
    bool ring_log_on() const { return log_on_; }
    uint64_t ring_log_bytes() const;
    uint64_t ring_stash_bytes() const;
    /// Serve: rows [pos0, pos0 + n) were committed with these tokens (a prompt chunk, a window's accepted rows).
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    /// Context rows without a draft: `n` rows of taps (device, [n][ntap * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// The same without the wait: the rows are queued on the drafter's stream and a later context_wait() (or the next
    /// draft / context call, which waits first) finds them done.  --draft auto keeps the idle drafter current this way.
    bool context_async(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    bool context_wait(std::string& err);
    /// One round: the new context rows (n_new in 1..capacity: the committed window rows, taps device
    /// [n_new][ntap * n_embd], positions pos0 ...), then the block for `anchor` (the last committed token, at
    /// pos0 + n_new). `drafts` / `probs` each hold the selected block's rows - 1 entries. The taps pointer must be the same
    /// device buffer on every call (the graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs,
               std::string& err);
    /// Captures the round graphs on `taps` now. With 15 drafts enabled this captures both block shapes and context counts.
    bool prepare(const float* taps_dev, std::string& err);
    /// The most drafts a window will use (1..capacity - 1, default 7). The head and selector stop at that many rows.
    /// The draft block itself is non-causal: changing its shape can change even the first seven drafts. A later change
    /// drops the graphs.
    void set_max_drafts(int n);
    /// Select a captured shape. The caller supplies arrays of rows - 1 entries.
    void set_block_rows(int rows);
    /// Synchronize request sampling parameters for exact Traversal Verification (`temperature > 0` + coupled draft).
    void set_draft_sampling(const strata::kernels::SamplerParams& sp, bool coupled) {
        draft_sp_ = sp;
        coupled_draft_ = coupled;
        if (!coupled || sp.greedy || !(sp.temperature > 0.0f)) n_draft_dists_ = 0;
    }
    const strata::spec::DraftDist* draft_dists() const { return draft_dists_; }
    int n_draft_dists() const { return n_draft_dists_; }
    void clear_draft_dists() { n_draft_dists_ = 0; }
    /// Highest-EV 2nd-choice branch chain returned alongside greedy drafts in `d_out_[32..63]` (zero extra D2H bytes).
    struct AltBranch {
        int split_pos = -1;                  ///< draft index 0..3 where the 2nd-choice diverges (SpecTree parent = split_pos)
        int len = 0;                         ///< valid tokens in tok[0..len-1] (up to 3)
        int32_t tok[3] = {-1, -1, -1};       ///< 2nd-choice token and up to 2 selector-chained continuations
        float prob[3] = {};                  ///< selector softmax probabilities for tok[0..2]
        int32_t pos_alt[kMaxDrafts] = {};    ///< per-position 2nd-choice token
        float pos_alt_p[kMaxDrafts] = {};    ///< per-position 2nd-choice probability
    };
    const AltBranch& alt_branch() const { return alt_branch_; }

    uint64_t vram_bytes() const { return vram_; }
    /// The VRAM bind() will allocate for the draft head over `vocab_file`'s subset (or the whole head): the gathered
    /// rows and the draft logits.  The expert cache is sized before bind(), so it reserves this.
    uint64_t bind_bytes(uint64_t head_row_bytes, int64_t n_vocab, const std::string& vocab_file,
                        const NativeHead* head = nullptr) const;
    /// Selector codebook VRAM deferred from load() to bind() when XESTRATA_DF2_COMPACT_CB is active (0 otherwise).
    uint64_t deferred_codebook_bytes(const std::string& vocab_file, const NativeHead* head = nullptr) const;
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int64_t vocab() const { return vocab_; }
    int n_embd() const { return N_; }
    int mask_token() const { return mask_token_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    bool causal() const { return causal_; }
    int device() const { return device_; }
    strata::gpu::Stream stream() const { return cs_; }
    /// Tests: the whole ring as it is now (layer-major: per layer K then V, each [8 heads][kRing slots][128]) and its
    /// slot tags (epoch << 32 | position, -1 none).
    bool debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err);

    double ms_draft = 0, ms_ctx = 0, ms_capture = 0;
    int64_t rounds = 0, rounds_short = 0, rounds_wide = 0;

private:
    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };
    const Tensor& find(const std::string& name) const;
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    /// The matrices of one launch (1..3, same input width) times the planar activations xq / xd (ncols columns).
    bool gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
              const uint8_t* xq, const float* xd, std::string& err);
    bool record_context(const float* taps, int n, std::string& err);
    bool record_kv(int n, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err);
    bool record_block(std::string& err);
    bool capture(int n, const float* taps, std::string& err);
    /// The block's input rows into h_: the target's embedding of the anchor and the mask tokens
    bool embed_rows(std::string& err);
    bool alloc(std::string& err);
    bool init_codebooks(std::string& err);
    bool try_enable_head_int4(int type, const void* src_rows, size_t row_bytes, int64_t n_rows,
                              const int32_t* subset_ids_dev, bool replaces_copy,
                              const std::function<void(float*, void*)>& full_probe, int probe_m);
    DraftSubset* active_subset() const {
        if (subset_) return subset_.get();
        if (host_subset_) return host_subset_.get();
        return shared_.subset.get();
    }
    /// Stage the context and block positions, rope tables, and anchor (and its host embedding) in one device copy.
    bool stage(int n_ctx, int64_t pos0, int64_t block_s, int32_t anchor, bool block = true);
    int meta_ints() const { return capacity_rows_ == kRows ? 32 : 64; }
    int table_floats() const { return capacity_rows_ * 2 * 128; }
    size_t meta_bytes() const { return (size_t) (meta_ints() + table_floats()) * 4; }
    int block_pos_offset() const { return capacity_rows_ == kRows ? 8 : 32; }
    int token_offset() const { return capacity_rows_ == kRows ? 24 : 48; }

    int device_ = -1;
    strata::gpu::Stream cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    uint8_t* slab_ = nullptr;       ///< one device allocation for the work buffers, the rings and the rebuild scratch
    uint64_t vram_ = 0;
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256,
        mask_token_ = 0;
    int in_max_ = 12800;            ///< the widest product input (the taps' fc, the FFN's down, the attention's o)
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;
    bool sel_q4_ = false;           ///< the selector's codebooks are Q4_0 rows (the converted pack)
    bool causal_ = false;           ///< causal block self-attention (RadixArk/SpecForge DFlash2 checkpoints)
    bool head_uses_xf_ = false;     ///< head_fn_ consumes FP32 `xf` directly (IQR LM head) rather than `xq_`

    // target pieces
    EmbedFn embed_;
    HostEmbedFn host_embed_;        ///< bind_host: the anchor's row staged with the round (h_meta_), the mask's in emb_mask_
    HeadFn head_fn_;
    const uint8_t* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    const int32_t* dvocab_ = nullptr;
    std::shared_ptr<DraftSubset> subset_;   ///< the gathered or zero-copy draft head subset
    std::shared_ptr<DraftSubset> host_subset_;   ///< optional shared subset attached by PlainModel (bind_host)
    std::unique_ptr<DraftHeadInt4> head_int4_;   ///< optional INT4-G16 draft head (graph-capture safe)
    uint8_t* iq_sub_codes_ = nullptr;       ///< optional 8-bit SignedI8 gathered subset codes for IQR target heads
    uint16_t* iq_sub_scale_ = nullptr;      ///< optional BF16-group-128 gathered subset scales for IQR target heads
    // Compact selector codebooks (Pillar 3): full tables in host RAM, compact [n_dvocab_ + 1] rows in VRAM.
    std::vector<uint8_t> host_pred_cb_;
    std::vector<uint8_t> host_succ_cb_;
    std::vector<int32_t> cb_tok_to_slot_;
    uint8_t* d_pred_cb_ = nullptr;
    uint8_t* d_succ_cb_ = nullptr;
    size_t cb_row_bytes_ = 0;
    int64_t cb_rows_ = 0;
    bool cb_owned_ = false;
    bool compact_cb_active_ = false;
    bool zero_copy_head_ = false;
    uint64_t synced_subset_epoch_ = 0;
    SharedHead shared_;
    bool dhead_shared_ = false;
    bool bound_ = false;

    // device buffers (the slab)
    int32_t* d_meta_ = nullptr;     ///< context positions, anchor at 16, position 17, epoch 18, block positions/tokens;
                                    ///< layout offsets and rope-table count depend on capacity_rows_
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (host USM); then, with bind_host, the anchor's row
    float* emb_mask_ = nullptr;     ///< bind_host: the mask token's embedding row
    bool vocab_borrowed_ = false;   ///< bind_host's vocab_dev: the engine's, not freed here
    float* rt_ctx_ = nullptr;       ///< d_meta_ + meta_ints(); rt_blk_ follows capacity_rows_ rope tables
    float* rt_blk_ = nullptr;
    int32_t* d_out_ = nullptr;      ///< up to 15 picks, then probabilities at float offset 16
    int32_t* h_out_ = nullptr;
    strata::kernels::Df2SelectDraw* d_draw_ = nullptr;
    strata::kernels::Df2SelectDraw* h_draw_ = nullptr;
    strata::spec::DraftDeviceOut* d_dists_ = nullptr;
    strata::spec::DraftDeviceOut* h_dists_ = nullptr;
    strata::spec::DraftDist draft_dists_[kMaxDrafts] = {};
    int n_draft_dists_ = 0;
    strata::kernels::SamplerParams draft_sp_ = [] {
        strata::kernels::SamplerParams s;
        s.greedy = true;
        s.temperature = 0.0f;
        return s;
    }();
    bool coupled_draft_ = false;
    AltBranch alt_branch_{};
    uint8_t* kring_[8] = {};        ///< [NKV_][kRing][HD_] in FP16 (kv_f16_) or FP32
    uint8_t* vring_[8] = {};
    bool kv_f16_ = false;           ///< K/V context ring stored in FP16 (XESTRATA_DF2_KV_F16, default on)
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xqp_ = nullptr;        ///< planar activations of the block's GEMMs
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update
    float* xdc_ = nullptr;
    float *fcy_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr,
          *kblk_ = nullptr;
    float *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr;
    int32_t* toptok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    int64_t* tag_ = nullptr;
    strata::gpu::Graph* exec_[2][kMaxRows + 1] = {};
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;
    int block_rows_ = kRows;
    int capacity_rows_ = kRows;
    int requested_capacity_rows_ = kRows;
    int64_t have_ctx_ = 0;
    bool ctx_pending_ = false;      ///< context_async queued rows nobody has waited for yet

    // ---- ring log (see begin_request)
    DraftRingHistory history_;
    bool log_on_ = true;
    uint64_t stash_budget_ = 256ull << 20;
    int8_t* h_logq_ = nullptr;      ///< host USM: the last update's codes [8][2560] ...
    float* h_logd_ = nullptr;       ///< ... and scales [8][80], copied from the device after the update
    int64_t pend_pos0_ = -1;
    int pend_n_ = 0;
    uint8_t* rb_q_ = nullptr;       ///< rebuild scratch (device): the window's codes, scales and positions
    float* rb_d_ = nullptr;
    int32_t* rb_pos_ = nullptr;
    void log_stage(int64_t pos0, int n);
    void log_fetch(int n);
    void log_flush();
    bool replay(const int32_t* positions, const int8_t* q, const float* scales, int rows, int32_t epoch,
                std::string& err);
};

}  // namespace strata::core