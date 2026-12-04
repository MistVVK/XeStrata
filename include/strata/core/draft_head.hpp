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

namespace strata::core {

/// The drafts' token subset (tools/draft_vocab.py's int32 ids, setup's data/draft_vocab*.bin) and the head's rows of
/// those tokens gathered into VRAM, for both engines' MTP drafters: a draft's pick is its index here.  A head over a
/// subset reads less a draft step (upstream #474); a file with no usable ids leaves size() 0, the whole head.
class DraftSubset {
public:
    DraftSubset() = default;
    ~DraftSubset();
    DraftSubset(const DraftSubset&) = delete;
    DraftSubset& operator=(const DraftSubset&) = delete;

    /// The tokens of the file at `path` (0 when there is none), for planning the VRAM before it is loaded.
    static int64_t file_tokens(const std::string& path);
    /// Reads `path`'s ids below `n_vocab` and gathers their `row_bytes` rows of `head_rows` (device) into VRAM.
    /// False (and `err`) when they do not fit, after a hint of the smaller subsets setup ships; true with size() 0
    /// when the file has no usable id (`who` names the engine in the lines).
    bool load(const std::string& path, int64_t n_vocab, const void* head_rows, size_t row_bytes, void* stream,
              const char* who, std::string& err, bool virtual_rows = false);
    int64_t size() const { return (int64_t) ids_.size(); }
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
    bool built() const { return codes_i1_ != nullptr || codes_ != nullptr; }
    bool is_i1() const { return use_i1_; }
    uint64_t bytes() const { return bytes_; }
    int rank() const { return rank_; }
    int num_candidates() const { return n_cand_; }
    int64_t num_rows() const { return n_rows_; }

    /// Fast graph-capturable 2-stage greedy pick: produces exact candidate argmax `out_id` (mapped through `vocab_map`
    /// when non-null) and exact softmax probability `out_prob` over all `num_candidates()` verified rows.
    void greedy_pick(const float* x, const uint8_t* head_rows, const Exact& exact, const int32_t* vocab_map,
                     int32_t* out_id, float* out_prob, void* stream, bool compute_bounds = false) const;

    /// Full-logits form (populates `out[0..n_rows)` with sketch scores and scatters all verified exact logits over
    /// them), for diagnostics (`XESTRATA_MTP_TOP2=1`) or callers requiring a full logit vector.
    void logits(const float* x, const uint8_t* head_rows, const Exact& exact, float* out, void* stream,
                const int32_t* pos = nullptr) const;

    /// Host-callable 100% mathematically certified exact greedy argmax: when `AB_CERT_HEAD` is enabled and a
    /// `CertifiedGreedyHead` is attached via `attach_cert_head()`, runs the 4-bit ULP-certified ballot-compacted path;
    /// otherwise runs `greedy_pick` with Cauchy-Schwarz bounds and invokes `full_greedy` if the exactness certificate
    /// did not clear every partition.
    bool exact_greedy_verified(const float* x, const uint8_t* head_rows, const Exact& exact,
                               const std::function<void(int32_t*, float*, void*)>& full_greedy,
                               const int32_t* vocab_map, int32_t* out_id, float* out_prob, void* stream,
                               bool* used_fallback = nullptr) const;

    /// Optionally attaches a built `CertifiedGreedyHead` so `exact_greedy_verified()` prefers the 4-bit CERT_HEAD path
    /// when `XESTRATA_AB_CERT_HEAD` is enabled. Non-owning pointer (caller manages lifetime).
    void attach_cert_head(const class CertifiedGreedyHead* cert) noexcept { cert_head_ = cert; }

    /// Benchmarks `greedy_pick` vs `full_greedy` on `stream` after warm-up; respects XESTRATA_DRAFT_SKETCH=0|1.
    bool choose(const float* x, const uint8_t* head_rows, const Exact& exact,
                const std::function<void(int32_t*, float*, void*)>& full_greedy, const int32_t* vocab_map,
                int32_t* out_id, float* out_prob, void* stream, const char* who);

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
    const class CertifiedGreedyHead* cert_head_ = nullptr;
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
    /// Same as `build()`, and also computes conservative per-row L2 quantization error norms (`row_err_device()`) for
    /// 0-ULP certified greedy verification (`CertifiedGreedyHead`).
    bool build_with_error(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                          std::string& err);

    /// Build directly from a device head table `head_rows_dev` (`type`, `row_bytes` bytes/row; 0 infers from `type`)
    /// in bounded chunks through pinned host memory.  When `subset_ids_dev` is non-null, gathers and quantizes those
    /// `n_rows` subset rows on the fly without allocating a full-precision subset copy in VRAM.
    bool build_from_device(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows, int n_in,
                           const int32_t* subset_ids_dev, void* stream, std::string& err);
    /// Same as `build_from_device()`, and also computes conservative per-row L2 quantization error norms.
    bool build_from_device_with_error(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows, int n_in,
                                      const int32_t* subset_ids_dev, void* stream, std::string& err);

    bool built() const { return q_pack_ != nullptr; }
    bool has_row_err() const { return row_err_ != nullptr; }
    const float* row_err_device() const { return row_err_; }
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
    bool build_impl(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
                    bool compute_row_err, std::string& err);
    bool build_from_device_impl(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows, int n_in,
                                const int32_t* subset_ids_dev, bool compute_row_err, void* stream, std::string& err);
    void release_device();

    uint32_t* q_pack_ = nullptr;
    uint16_t* u_pack_ = nullptr;
    float* d_row_ = nullptr;
    int8_t* signs_ = nullptr;
    float* row_err_ = nullptr;  // [n_rows] conservative upper bound on ||H w_v - w_hat_v||_2
    uint64_t bytes_ = 0;
    int64_t n_rows_ = 0;
    int64_t stride_n_ = 0;
    int n_in_ = 0;
    int had_block_ = 0;
};

/// Hardware-independent, 3-vendor SYCL 0-ULP target greedy LM head (`CERT_HEAD`):
/// - Computes all vocabulary proxy logits via `DraftHeadInt4` (4-bit Hadamard + INT4-G16).
/// - Bounds every token's true logit with conservative IEEE-754 ULP factor `(1 + k * 2^-23)` plus per-row
///   quantization error norm `row_err[v] * ||x||_2`.
/// - Dynamically compacts only candidates whose upper bound can match or exceed the tentative top-1 lower bound
///   using portable SYCL sub-group ballot (`sycl::ext::oneapi::group_ballot`).
/// - Evaluates only that small candidate set through the exact target LM head; sets device-side overflow/certified
///   flags with zero host synchronization so callers can capture the full path in a SYCL graph and fall back to the
///   full vocabulary when candidates overflow.
/// Controlled by `XESTRATA_AB_CERT_HEAD` (default 1 = on; 0 or `XESTRATA_AB_ALL=0` disables and falls back).
class CertifiedGreedyHead {
public:
    using Exact = DraftHeadInt2::Exact;

    static constexpr int kDefaultMaxCandidates = 256;
    static constexpr int kMaxCandidatesLimit = 2048;

    CertifiedGreedyHead() = default;
    ~CertifiedGreedyHead();
    CertifiedGreedyHead(const CertifiedGreedyHead&) = delete;
    CertifiedGreedyHead& operator=(const CertifiedGreedyHead&) = delete;

    /// Runtime A/B switch (`XESTRATA_AB_CERT_HEAD`, default 1; disabled when 0 or `XESTRATA_AB_ALL=0`).
    static bool enabled() noexcept;
    /// Estimated total device VRAM bytes for `n_rows` vocabulary rows and `max_cand` exact verification slots.
    static uint64_t estimate_bytes(int64_t n_rows, int n_in, size_t exact_row_bytes,
                                   int max_cand = kDefaultMaxCandidates);

    /// Build 4-bit proxy, conservative per-row quantization error norms, and graph-safe scratch from host rows.
    bool build(int type, int64_t n_rows, int n_in, const std::function<const uint8_t*(int64_t)>& row,
               size_t exact_row_bytes, std::string& err, int max_cand = kDefaultMaxCandidates);

    /// Build directly from a device target LM head table in bounded chunks.
    bool build_from_device(int type, const void* head_rows_dev, size_t row_bytes, int64_t n_rows, int n_in,
                           const int32_t* subset_ids_dev, size_t exact_row_bytes, void* stream, std::string& err,
                           int max_cand = kDefaultMaxCandidates);

    bool built() const { return int4_.built() && int4_.has_row_err() && cand_ids_ != nullptr; }
    uint64_t bytes() const { return bytes_; }
    int64_t num_rows() const { return int4_.num_rows(); }
    int n_in() const { return int4_.n_in(); }
    int max_candidates() const { return max_cand_; }

    /// Device-side status flags updated by `greedy_try_device` (graph-capture safe, no host sync required).
    const int32_t* certified_device() const { return certified_; }
    const int32_t* overflow_device() const { return overflow_; }
    const uint32_t* cand_count_device() const { return cand_count_; }

    /// Graph-safe, host-sync-free 0-ULP candidate selection + exact evaluation:
    /// Writes `*certified_device() = 1` and exact `(out_id, out_prob)` when the candidate set fits within
    /// `max_candidates()` and is mathematically certified; otherwise sets `*overflow_device() = 1` and
    /// `*certified_device() = 0` so a subsequent device-side fallback can run without host synchronization.
    void greedy_try_device(const float* x, const uint8_t* head_rows, const Exact& exact, const int32_t* vocab_map,
                           int32_t* out_id, float* out_prob, void* stream) const;

    /// Graph-safe device merge: overwrites `(out_id, out_prob)` with `(fallback_id, fallback_prob)` iff
    /// `*certified_device() == 0`.
    void select_fallback_device(const int32_t* fallback_id, const float* fallback_prob, int32_t* out_id,
                                float* out_prob, void* stream) const;

    /// Clean entry point for `PlainModel` / `Verify`: runs `greedy_try_device` when `enabled() && built()`, and falls
    /// back to `full_greedy` if `AB_CERT_HEAD` is disabled or the device-side certificate did not pass.
    bool exact_greedy_verified(const float* x, const uint8_t* head_rows, const Exact& exact,
                               const std::function<void(int32_t*, float*, void*)>& full_greedy,
                               const int32_t* vocab_map, int32_t* out_id, float* out_prob, void* stream,
                               bool* used_fallback = nullptr) const;

private:
    bool alloc_scratch(size_t exact_row_bytes, int max_cand, std::string& err);
    void release_scratch();

    DraftHeadInt4 int4_;
    float* proxy_scores_ = nullptr;   // [n_rows] 4-bit proxy logits
    float* x_norm_ = nullptr;         // [1] conservative upper bound on ||x||_2
    float* part_tau_ = nullptr;       // [n_part] partial max lower bounds
    float* tau_ = nullptr;            // [1] global max conservative lower bound
    int32_t* cand_ids_ = nullptr;     // [max_cand] compacted candidate token IDs
    uint8_t* cand_rows_ = nullptr;    // [max_cand, exact_row_bytes] gathered exact head rows
    float* cand_y_ = nullptr;         // [max_cand] exact verified candidate logits
    uint32_t* cand_count_ = nullptr;  // [1] number of compacted candidates (may exceed max_cand on overflow)
    int32_t* overflow_ = nullptr;     // [1] 1 if candidate buffer overflowed or inputs were non-finite
    int32_t* certified_ = nullptr;    // [1] 1 iff 0-ULP greedy argmax is certified
    int max_cand_ = 0;
    int n_part_ = 0;
    size_t exact_row_bytes_ = 0;
    uint64_t bytes_ = 0;
};

}  // namespace strata::core
