// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/draft_head.hpp - the MTP drafts' head at 2 bits, for Qwen3.8-Flash-Next's drafter (mtp.cpp) and
// the other models' (PlainModel): the coarse products of every row of the draft head (its token subset, or the whole
// vocabulary), the k best of them taken again with the head's own rows and written back.  The logits it leaves are
// the coarse ones but for those k (from a long context on, those k alone), so the picks and the draft probabilities
// after it are taken as before.  A draft only proposes (the verify window decides with the model's head): a worse
// pick costs acceptance, not the answer.
//
// Which form a device takes is measured at load (`choose`), not told by its name: on the 2560 x 106,299 subset of
// Qwen3.8's Q5_K head, a draft step's head took 556 -> 288 us on the B70 and 400 -> 325 us on the RTX 4070 (k = 16,
// 2026-10-26, records/2026-10-26-plan/d1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::gpu { struct VmemSegment; }
namespace strata::kernels::iqr { struct WeightDev; }

namespace strata::core {

/// The drafts' token subset (tools/draft_vocab.py's int32 ids, setup's data/draft_vocab*.bin) and the head's rows of
/// those tokens gathered into VRAM, for both engines' MTP drafters: a draft's pick is its index here.  A head over a
/// subset reads less a draft step (upstream #474); a file with no usable ids leaves size() 0, the whole head.
class DraftSubset {
public:
    static constexpr int kDynamicSlots = 1024;
    /// XESTRATA_DRAFT_ZERO_COPY=auto|1|0 (default on): keep only the fixed int32 ID table in VRAM and index the
    /// target LM head directly instead of duplicating gathered draft-head weight rows.
    static bool zero_copy_enabled();

    DraftSubset() = default;
    ~DraftSubset();
    DraftSubset(const DraftSubset&) = delete;
    DraftSubset& operator=(const DraftSubset&) = delete;

    /// The tokens of the file at `path` (0 when there is none), for planning the VRAM before it is loaded.
    static int64_t file_tokens(const std::string& path);
    /// Reads `path`'s ids below `n_vocab` and uploads only the int32 id table to device (no gathered weight copy).
    /// Used when a sketch or quantized draft head gathers candidate rows directly from `head_rows` via `id_map`.
    bool load_ids(const std::string& path, int64_t n_vocab, const char* who, std::string& err);
    /// Zero-copy draft subset: loads deduplicated static base token IDs from `path` plus `dynamic_slots` fixed tail
    /// slots for per-prompt/live out-of-subset tokens, allocating only the int32 ID table in VRAM (`rows() == nullptr`).
    bool load_zero_copy(const std::string& path, int64_t n_vocab, int dynamic_slots, const char* who, std::string& err);
    /// Reads `path`'s ids below `n_vocab` and gathers their `row_bytes` rows of `head_rows` (device) into VRAM.
    /// False (and `err`) when they do not fit, after a hint of the smaller subsets setup ships; true with size() 0
    /// when the file has no usable id (`who` names the engine in the lines).
    bool load(const std::string& path, int64_t n_vocab, const void* head_rows, size_t row_bytes, void* stream,
              const char* who, std::string& err, bool virtual_rows = false);
    int64_t size() const { return (int64_t) ids_.size(); }
    int64_t base_size() const { return n_base_; }
    int64_t dynamic_capacity() const { return dyn_cap_; }
    bool zero_copy() const { return zero_copy_; }
    /// Compact slot index [0, size()) of `token_id`, or -1 if absent.
    int32_t slot_of(int32_t token_id) const noexcept {
        return (token_id >= 0 && (size_t) token_id < tok_to_slot_.size()) ? tok_to_slot_[(size_t) token_id] : -1;
    }
    /// Populates dynamic tail slots most-recent-first from `prompt_ids[0..n)` and async-uploads only the tail IDs.
    bool seed_tokens(const int32_t* prompt_ids, int64_t n, void* stream, std::vector<int32_t>* dirtied_slots = nullptr);
    /// Admits newly emitted out-of-subset tokens into the dynamic tail ring and async-uploads only the tail IDs.
    bool observe_tokens(const int32_t* toks, int64_t n, void* stream, std::vector<int32_t>* dirtied_slots = nullptr);
    /// Monotonic epoch incremented on every dynamic slot replacement so shared consumers (DFlash2) stay in sync.
    uint64_t dynamic_epoch() const noexcept { return dyn_epoch_; }
    /// Stream on which the most recent dynamic ID table upload succeeded (may be nullptr for synchronous copy).
    void* last_upload_stream() const noexcept { return last_upload_stream_; }
    /// True if host dynamic IDs were modified but have not yet been successfully uploaded to `d_ids_`.
    bool gpu_ids_dirty() const noexcept { return gpu_ids_dirty_; }
    /// Retries uploading the dynamic tail of `ids_` to `d_ids_` when `gpu_ids_dirty()` is true.
    bool flush_dirty_ids(void* stream);
    /// Collects all dynamic slot indices [n_base_, n_base_ + dyn_cap_) modified strictly after `seen_epoch`.
    void dynamic_slots_since(uint64_t seen_epoch, std::vector<int32_t>& out_slots) const;
    const uint8_t* rows() const { return rows_; }
    const int32_t* ids_device() const { return d_ids_; }
    const std::vector<int32_t>& ids() const { return ids_; }
    uint64_t bytes() const { return bytes_; }
    bool can_park() const { return mapping_ != nullptr; }
    /// The rows to pinned memory and their VRAM given up; `returned` (when given): whether the device has that VRAM
    /// again (gpu::vmem_unmap_returns), without which parking makes no room.
    bool park(std::string& err, bool* returned = nullptr);
    bool restore(std::string& err);

private:
    uint8_t* rows_ = nullptr;
    int32_t* d_ids_ = nullptr;
    std::vector<int32_t> ids_;
    std::vector<int32_t> tok_to_slot_;
    int64_t n_vocab_ = 0;
    int64_t n_base_ = 0;
    int64_t dyn_cap_ = 0;
    int64_t dyn_cursor_ = 0;
    bool zero_copy_ = false;
    uint64_t dyn_epoch_ = 0;
    std::vector<uint64_t> dyn_slot_epoch_;
    bool gpu_ids_dirty_ = false;
    void* last_upload_stream_ = nullptr;
    uint64_t bytes_ = 0;
    size_t mapping_bytes_ = 0;
    strata::gpu::VmemSegment* mapping_ = nullptr;
    void* saved_rows_ = nullptr;
};

class DraftHeadInt2 {
public:
    /// The head's own product of `n` rows (`rows`, in the head's form, gathered in candidate order) into y[0..n).
    using Exact = std::function<void(const uint8_t* rows, int n, float* y, void* stream)>;

    DraftHeadInt2() = default;
    ~DraftHeadInt2();
    DraftHeadInt2(const DraftHeadInt2&) = delete;
    DraftHeadInt2& operator=(const DraftHeadInt2&) = delete;

    /// The int2 copy of `n_rows` rows of `n_in` values of GGUF type `type`, row i's bytes at `row(i)` (host memory),
    /// and the buffers of the k candidates (`exact_row_bytes` a row of the head's own form).  False (and `err`) when
    /// the type has no host dequantizer or the memory is not there; the caller then keeps its head.
    bool build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
               size_t exact_row_bytes, std::string& err);
    bool built() const { return codes_ != nullptr; }
    /// The device bytes it holds.
    uint64_t bytes() const { return bytes_; }

    /// The logits of the draft head's rows for the float row `x` (device, n_in values): coarse, but the k best, which
    /// `exact` computes from `head_rows` (the head's rows in the same order as the int2 ones).  `pos` (device, the
    /// draft row's position; null: never) at kPadFrom or more leaves the k alone, the rest at a probability of 0.
    void logits(const float* x, const uint8_t* head_rows, const Exact& exact, float* out, void* stream,
                const int32_t* pos = nullptr) const;
    static constexpr int32_t kPadFrom = 49152;

    /// Whether this device drafts faster with it than with `full` (the head's own product of every row into `out`):
    /// both timed here, after a warm-up.  STRATA_DRAFT_INT2=0|1 says it instead.  Logs the times.
    bool choose(const float* x, const uint8_t* head_rows, const Exact& exact, const std::function<void(float*, void*)>& full,
                float* out, void* stream, const char* who);

private:
    uint8_t* codes_ = nullptr;
    int32_t* cand_ = nullptr;
    uint8_t* cand_rows_ = nullptr;
    float* cand_y_ = nullptr;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
    int64_t n_rows_ = 0;
    int n_in_ = 0, k_ = 0;
    size_t exact_row_bytes_ = 0;
};

/// 2-stage exact sketch LM head for large vocabularies (vocab >= 64K):
/// - Stage 1 scores all vocabulary rows in `id mod 64` stratified layout using a full-dimension 1-bit sign+scale
///   sketch (per-128-group mean & scale, 400 B/row at n_in=2560, cosine similarity ~0.80 across all dimensions; falls
///   back to an orthonormal rank-64 INT8 projection when n_in is not a multiple of 128), then selects the top-K
///   candidates per stratum (~2,560 candidates total, auto-derived from vocab size) in one register-resident pass.
/// - Stage 2 gathers those candidate rows from the real target LM head (`head_rows`), runs exact `native_mmvq`, and
///   computes exact block argmax + softmax probability (plus optional Cauchy-Schwarz exactness certificate).
/// Hardware-independent (Intel Arc / NVIDIA CUDA / AMD ROCm); automatically chosen at bind time when measured faster
/// than the full head (`XESTRATA_DRAFT_SKETCH=0|1` overrides).
class DraftHeadSketch {
public:
    using Exact = DraftHeadInt2::Exact;
    /// Optional indexed exact verifier: computes `out[r] = dot(head_rows[vocab_map ? vocab_map[cand[r]] : cand[r]], x)`
    /// directly without materializing a `gather_rows` copy in VRAM. Returns true if handled.
    using ExactIndexed = std::function<bool(const uint8_t* head_rows, const int32_t* cand, const int32_t* vocab_map,
                                            int n_cand, float* out, void* stream)>;

    static constexpr int64_t kMinVocab = 65536;

    DraftHeadSketch() = default;
    ~DraftHeadSketch();
    DraftHeadSketch(const DraftHeadSketch&) = delete;
    DraftHeadSketch& operator=(const DraftHeadSketch&) = delete;

    /// Parsed XESTRATA_DRAFT_SKETCH: -1 = auto, 0 = disabled, 1 = forced on.
    static int env_mode();
    /// Candidates per stratum (id mod 64), auto-derived from `n_rows` (40 -> 2,560 candidates for 64K..262K).
    static int derive_per_stratum(int64_t n_rows);
    /// Upper-bound device memory in bytes for VRAM planning (`MtpDrafter::bind_bytes`).
    static uint64_t estimate_bytes(int64_t n_rows, int n_in, size_t exact_row_bytes);

    /// Builds the stratum-major 1-bit sign+scale sketch (or rank-64 INT8 fallback) + FP16 residual bounds from host rows.
    bool build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
               size_t exact_row_bytes, std::string& err);
    /// Builds directly from a device LM head table `head_rows_dev` in bounded chunks through pinned host memory.
    /// When `subset_ids_dev` is non-null, gathers those `n_rows` subset rows on the fly without allocating a
    /// full-precision DraftSubset weight copy in VRAM or host RAM.
    bool build_from_device(int type, const void* head_rows_dev, size_t exact_row_bytes, int64_t n_rows, int n_in,
                           const int32_t* subset_ids_dev, void* stream, std::string& err);
    /// Builds the 1-bit sign+scale sketch directly from a device IQR SignedI8 LM head (`Bf16Group128` or
    /// `U8Group256RowBf16`) without allocating a gathered exact-weight copy. When `subset_ids_host` is non-null,
    /// indexes only those `n_rows` token IDs from `w` into the stratified sketch.
    bool build_from_iqr(const strata::kernels::iqr::WeightDev& w, const int32_t* subset_ids_host, int64_t n_rows,
                        void* stream, std::string& err);
    bool built() const { return codes_i1_ != nullptr || codes_ != nullptr; }
    bool is_i1() const { return use_i1_; }
    uint64_t bytes() const { return bytes_; }
    int rank() const { return rank_; }
    int num_candidates() const { return n_cand_; }
    int64_t num_rows() const { return n_rows_; }

    /// Fast graph-capturable 2-stage greedy pick: produces exact candidate argmax `out_id` (mapped through `vocab_map`
    /// when non-null) and exact softmax probability `out_prob` over all `num_candidates()` verified rows.
    /// When `head_is_full_vocab` is true and `vocab_map` is non-null, gathers candidate rows directly from the full
    /// target LM head `head_rows` via `vocab_map[cand[i]]` without needing a contiguous subset copy in VRAM.
    void greedy_pick(const float* x, const uint8_t* head_rows, const Exact& exact, const int32_t* vocab_map,
                     int32_t* out_id, float* out_prob, void* stream, bool compute_bounds = false,
                     bool head_is_full_vocab = false, const ExactIndexed& exact_indexed = {},
                     int32_t* mapped_id = nullptr, float* mapped_prob = nullptr) const;

    /// Stage 1 + Stage 2 exact candidate scoring without final argmax: populates `cand_indices()[0..num_candidates())`
    /// and `cand_logits()[0..num_candidates())` on device for downstream candidate sampling (Traversal Verification).
    void score_candidates(const float* x, const uint8_t* head_rows, const Exact& exact, const int32_t* vocab_map,
                          void* stream, bool head_is_full_vocab = false, const ExactIndexed& exact_indexed = {}) const;
    const float* cand_logits() const { return cand_y_; }
    const int32_t* cand_indices() const { return cand_; }

    /// Full-logits form (populates `out[0..n_rows)` with sketch scores and scatters all verified exact logits over
    /// them), for diagnostics (`XESTRATA_MTP_TOP2=1`) or callers requiring a full logit vector.
    void logits(const float* x, const uint8_t* head_rows, const Exact& exact, float* out, void* stream,
                const int32_t* pos = nullptr, const int32_t* vocab_map = nullptr,
                bool head_is_full_vocab = false, const ExactIndexed& exact_indexed = {}) const;

    /// Host-callable 100% mathematically certified exact greedy argmax: runs `greedy_pick` with Cauchy-Schwarz bounds
    /// and invokes `full_exact` if the exactness certificate did not clear every partition.
    bool exact_greedy_verified(const float* x, const uint8_t* head_rows, const Exact& exact,
                               const std::function<void(int32_t*, float*, void*)>& full_greedy,
                               const int32_t* vocab_map, int32_t* out_id, float* out_prob, void* stream,
                               bool* used_fallback = nullptr, bool head_is_full_vocab = false,
                               const ExactIndexed& exact_indexed = {}) const;

    /// Benchmarks `greedy_pick` vs `full_greedy` on `stream` after warm-up; respects XESTRATA_DRAFT_SKETCH=0|1.
    bool choose(const float* x, const uint8_t* head_rows, const Exact& exact,
                const std::function<void(int32_t*, float*, void*)>& full_greedy, const int32_t* vocab_map,
                int32_t* out_id, float* out_prob, void* stream, const char* who,
                bool head_is_full_vocab = false, const ExactIndexed& exact_indexed = {});

private:
    uint16_t* codes_i1_ = nullptr;      // [64, stride, n_in / 16] 1-bit sign words (stratum-major)
    uint16_t* scales_i1_ = nullptr;     // [64, stride, (n_in / 128) * 2] FP16 (mean, scale) pairs
    float* basis_ = nullptr;            // [rank, n_in] FP32 orthonormal basis (low-rank fallback)
    int8_t* codes_ = nullptr;           // [64, stride, rank] INT8 stratum-major sketch (low-rank fallback)
    float* scales_ = nullptr;           // [64, stride] FP32 per-row sketch scale (low-rank fallback)
    uint16_t* res_norm_f16_ = nullptr;  // [64, stride] FP16 (rounded up) ||w - w_hat||_2 or ||w_perp||_2
    uint16_t* err_norm_f16_ = nullptr;  // [64, stride] FP16 (rounded up) ||delta||_2 (low-rank fallback)
    float* q_ = nullptr;                // [rank] projected input (low-rank fallback)
    float* norms_ = nullptr;            // [2]: (0, ||x||_2) for 1-bit, or (||q||_2, ||x_perp||_2) for low-rank
    float* stratum_scores_ = nullptr;   // [64, stride] stage-1 scores
    int32_t* cand_ = nullptr;           // [n_cand] original token indices
    uint8_t* cand_rows_ = nullptr;      // [n_cand, exact_row_bytes] gathered real lm_head rows
    float* cand_y_ = nullptr;           // [n_cand] exact verified logits
    float* part_bounds_ = nullptr;      // [64] per-stratum Cauchy-Schwarz upper bounds
    int32_t* certified_ = nullptr;      // [1] device exactness certificate flag
    uint64_t bytes_ = 0;
    int64_t n_rows_ = 0;
    int64_t stride_ = 0;
    int n_in_ = 0;
    int rank_ = 0;
    int k_per_stratum_ = 0;
    int n_cand_ = 0;
    size_t exact_row_bytes_ = 0;
    bool use_i1_ = false;
};

/// Dynamic hot-vocabulary shortlist for speculative draft heads (MTP and DSpark):
/// Keeps a fixed-capacity gathered slice [base_cap + dyn_cap] of the target LM head in VRAM:
/// - Static slots [0, base_cap): lowest token IDs (frequent BPE merges and ASCII/punctuation tokens).
/// - Dynamic ring [base_cap, cap): distinct tokens observed in the prompt and emitted output, updated in-place on the
///   GPU via gather_rows so captured graphs keep fixed device pointers and row counts.
/// When the shortlist's top-1 probability falls below `fallback_prob_threshold()`, the caller can run the exact full
/// head on the already-computed normed hidden state and promote the exact argmax token into the dynamic ring.
/// Enabled automatically when `choose()` measures it faster than the full head (`XESTRATA_MTP_SHORTLIST=0` disables;
/// `XESTRATA_MTP_SHORTLIST=N` forces capacity N).
class DraftShortlist {
public:
    DraftShortlist() = default;
    ~DraftShortlist();
    DraftShortlist(const DraftShortlist&) = delete;
    DraftShortlist& operator=(const DraftShortlist&) = delete;

    static constexpr int64_t kMinVocab = 49152;
    static constexpr int64_t kDefaultCap = 16384;
    static constexpr int64_t kMinCap = 4096;

    /// Parsed XESTRATA_MTP_SHORTLIST: -1 = auto, 0 = disabled, >0 = explicit total capacity.
    static int64_t env_cap();
    /// Parsed XESTRATA_MTP_SHORTLIST_FALLBACK_P (default 0.35f; <= 0 disables exact fallback).
    static float fallback_prob_threshold();

    /// Allocates fixed device/host buffers for `cap` rows (0 = auto) and initializes slots [0 .. cap) from `head_rows`.
    /// Returns false without error when the vocabulary is too small or the device lacks headroom for the shortlist.
    bool init(int64_t n_vocab, const void* head_rows, size_t row_bytes, void* stream, const char* who,
              std::string& err, int64_t cap = 0);

    /// Benchmarks `short_proj` (cap rows) vs `full_proj` (n_vocab rows) on `stream`, after warm-up.
    /// Respects XESTRATA_MTP_SHORTLIST=0|N, sets active(), and logs the timing.
    bool choose(const std::function<void(float*, void*)>& short_proj,
                const std::function<void(float*, void*)>& full_proj,
                float* out, void* stream, const char* who);

    /// Resets dynamic slots to their initial IDs and seeds them with distinct unseen tokens from `tokens[0..n)`.
    void seed_tokens(const int32_t* tokens, int64_t n, const void* head_rows, void* stream);
    /// Promotes any unseen tokens in `tokens[0..n)` into the dynamic ring [base_cap .. cap) via gather_rows on `stream`.
    void observe_tokens(const int32_t* tokens, int64_t n, const void* head_rows, void* stream);

    bool built() const { return rows_ != nullptr && cap_ > 0; }
    bool active() const { return active_ && built(); }
    void set_active(bool on) { active_ = on && built(); }
    const uint8_t* rows() const { return rows_; }
    const int32_t* ids_device() const { return d_ids_; }
    const std::vector<int32_t>& ids() const { return ids_; }
    int64_t count() const { return cap_; }
    int64_t vocab_size() const { return n_vocab_; }
    size_t row_bytes() const { return row_bytes_; }
    uint64_t bytes() const { return bytes_; }
    int32_t map_id(int32_t idx) const { return idx >= 0 && idx < cap_ ? ids_[(size_t) idx] : -1; }
    bool contains(int32_t tok) const { return tok >= 0 && tok < n_vocab_ && slot_of_[(size_t) tok] >= 0; }

private:
    void sync_range(int64_t slot0, int64_t len, const void* head_rows, void* stream);

    uint8_t* rows_ = nullptr;
    int32_t* d_ids_ = nullptr;
    int32_t* h_ids_ = nullptr;
    std::vector<int32_t> ids_;
    std::vector<int32_t> slot_of_;
    int64_t n_vocab_ = 0;
    int64_t cap_ = 0;
    int64_t base_cap_ = 0;
    int64_t dyn_cap_ = 0;
    int64_t dyn_cursor_ = 0;
    size_t row_bytes_ = 0;
    uint64_t bytes_ = 0;
    bool active_ = false;
};

/// Had128NoPerm/Had64 + INT4-G16 quantized draft LM head (group-16 4-bit micro-scales u_pack + per-row FP32 d_row,
/// ~4.26 bpw).  Built at load time in parallel on the CPU from any supported host or device LM head slice (including
/// split-row kNativeQ8Rows and kNativeQ6KRows) without touching the target verification head, so verified output
/// distributions remain 100% lossless.  Controlled by XESTRATA_DRAFT_INT4=auto|1|0.
class DraftHeadInt4 {
public:
    DraftHeadInt4() = default;
    ~DraftHeadInt4();
    DraftHeadInt4(const DraftHeadInt4&) = delete;
    DraftHeadInt4& operator=(const DraftHeadInt4&) = delete;

    /// Parsed XESTRATA_DRAFT_INT4: -1 = auto (default), 0 = disabled, 1 = forced on.
    static int env_mode();
    /// Whether `type` is supported by the host dequantizer (including kNativeQ8Rows and kNativeQ6KRows) for `n_in`.
    static bool type_supported(int type, int n_in);
    /// Whether `type` is wide enough (e.g. F32/F16/BF16/Q8_0/Q6_K/Q5_K/Q5_0/Q5_1) that INT4-G16 (~4.26 bpw)
    /// meaningfully reduces bandwidth and VRAM in auto mode.
    static bool auto_beneficial(int type, int n_in);
    /// Device VRAM bytes required for `n_rows` rows of width `n_in` (0 when `n_in` is not divisible by 64).
    static uint64_t estimate_bytes(int64_t n_rows, int n_in);

    /// Build from host rows: row `i` in [0, n_rows) of `type` and width `n_in` (multiple of 128 or 64) at `row(i)`.
    bool build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row, std::string& err);

    /// Build directly from a device head table `head_rows_dev` (`type`, `row_bytes` bytes/row; 0 infers from `type`)
    /// in bounded chunks through pinned host memory.  When `subset_ids_dev` is non-null, gathers and quantizes those
    /// `n_rows` subset rows on the fly without allocating a full-precision subset copy in VRAM.
    bool build_from_device(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows, int n_in,
                           const int32_t* subset_ids_dev, void* stream, std::string& err);

    /// Build directly from an unrotated SignedI8 IQR LM head (`Bf16Group128` or `U8Group256RowBf16`, MIX1/MIX2).
    /// When `subset_ids_host` is non-null, quantizes only those `n_rows` vocabulary entries in subset order.
    bool build_from_iqr(const strata::kernels::iqr::WeightDev& w, const int32_t* subset_ids_host, int64_t n_rows,
                        void* stream, std::string& err);

    bool built() const { return q_pack_ != nullptr; }
    uint64_t bytes() const { return bytes_; }
    int64_t num_rows() const { return n_rows_; }
    int n_in() const { return n_in_; }
    int had_block() const { return had_block_; }

    /// Fused in-register FWHT-128/64 + INT4-G16 logits for `n_batch` input rows (`x`: device float[n_batch * n_in])
    /// into `out` (device float[n_batch * n_rows]).  Graph-capture safe.
    void logits(const float* x, int n_batch, float* out, void* stream) const;

    /// Benchmarks INT4-G16 `logits(x, n_batch, out, stream)` vs `full(out, stream)` on `stream` after warm-up.
    /// Respects XESTRATA_DRAFT_INT4=0|1|auto.  When `replaces_copy` is true, accounts for VRAM saved over `orig_bytes`.
    bool choose(const float* x, int n_batch, const std::function<void(float*, void*)>& full, float* out, void* stream,
                const char* who, bool replaces_copy = false, uint64_t orig_bytes = 0);

private:
    void release_device();

    uint32_t* q_pack_ = nullptr;
    uint16_t* u_pack_ = nullptr;
    float* d_row_ = nullptr;
    int8_t* signs_ = nullptr;
    uint64_t bytes_ = 0;
    int64_t n_rows_ = 0;
    int64_t stride_n_ = 0;
    int n_in_ = 0;
    int had_block_ = 0;
};

}  // namespace strata::core
