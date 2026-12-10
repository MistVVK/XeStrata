// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_ernie_internal.hpp - Internal ERNIE 5.5 state shared between plain_model_ernie.cpp and
// plain_prompt_ernie.cpp inside PlainModel.  Supports Maya-GGUF (`ernie55`, IQ1_S/IQ2_XXS/IQ3_S + draft head),
// XQ-Uncensored (`ernie5_5`, Q8_0 + stacked IQ2/IQ3), and secondary MXFP4/FP8 safetensors directories, all on
// shared compute kernels and Track H's 5-step 3-tier NVMe offload scheduler.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_spec.hpp"
#include "strata/artifact/safetensors_dir.hpp"
#include "strata/core/ernie5_5_layout.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/moe_wave_plan.hpp"
#include "strata/core/plain_model.hpp"
#include "strata/core/router_lookahead_v2.hpp"
#include "strata/core/ssd_stream_scheduler.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace strata::core {

enum class ErnieSourceKind : uint8_t {
    MayaGguf,       ///< peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF (`ernie55`, HF names + raw FP8 + IQ experts)
    XqGguf,         ///< IndrasMirror/ERNIE-5.5-Flash-XQ-Uncensored (`ernie5_5`, blk.* Q8_0 + stacked IQ experts)
    SafetensorsMx,  ///< official baidu/ERNIE-5.5-Flash-Preview safetensors directory (secondary MXFP4/FP8 path)
};

enum class ErnieKvMode : uint8_t { f32, bf16, fp8 };

/// Unified resident linear matrix [n_out, n_in]: BF16, native FP8 E4M3 (+ 128x128 F32 scales), F32, or GGUF quantized.
struct ErnieLin {
    enum class Kind : uint8_t { None, Bf16, Fp8, F32, Quant };
    Kind kind = Kind::None;
    const uint16_t* bf16 = nullptr;
    const uint8_t* fp8 = nullptr;
    const float* scale = nullptr;
    const float* f32 = nullptr;
    const void* quant = nullptr;
    int ggml_type = -1;
    int64_t n_out = 0, n_in = 0, s_cols = 0;

    bool valid() const noexcept { return kind != Kind::None; }
    bool is_fp8() const noexcept { return kind == Kind::Fp8; }
    bool is_quant() const noexcept { return kind == Kind::Quant; }

    ErnieLin rows(int64_t r0, int64_t m) const;
};

/// Sector-aligned unbuffered shard reader (Step 1 of ERNIE_WIRING_SPEC.md): queries hardware sector alignment via
/// platform::DirectFile, opens per-shard OS handles with O_DIRECT / FILE_FLAG_NO_BUFFERING, falls back cleanly to
/// buffered I/O + POSIX_FADV_DONTNEED on overlayfs/tmpfs, and handles arbitrary unaligned tensor offsets safely.
class ErnieDirectShards {
public:
    ErnieDirectShards() = default;
    ~ErnieDirectShards() { close(); }
    ErnieDirectShards(const ErnieDirectShards&) = delete;
    ErnieDirectShards& operator=(const ErnieDirectShards&) = delete;

    bool open(const std::vector<std::string>& paths, bool try_direct, bool drop_os_cache, std::string& err);
    void close();

    size_t sector_alignment() const noexcept { return sector_align_; }
    size_t shard_count() const noexcept { return shards_.size(); }
    bool any_direct() const noexcept { return any_direct_; }

    /// Thread-safe sector-aligned read of `bytes` at `file_off` from shard `file_idx` into `dst`.
    bool read_at(int file_idx, uint64_t file_off, uint8_t* dst, size_t bytes) const;

    /// Coalesced read for up to 6 nearby slices inside the same shard (reduces MXFP4 IOPS up to 6x).
    bool read_slices_coalesced(int file_idx, const uint64_t* offs, uint8_t* const* dsts,
                               const size_t* lens, int count) const;

private:
    struct Shard {
        std::string path;
        intptr_t handle = -1;
        uint64_t file_size = 0;
        bool direct = false;
    };
    std::vector<Shard> shards_;
    size_t sector_align_ = 4096u;
    bool drop_os_cache_ = false;
    bool any_direct_ = false;
};

/// Tier 2 host DRAM expert cache (clock-LRU, thread-safe, sector-aligned slots, supports copyback and 1/4 prefetch cap).
struct ErnieDramCache {
    int64_t n_slots = 0;
    int64_t n_moe = 0;
    int64_t per_layer_cap = 0;
    int64_t prefetch_cap = 0;
    size_t slot_stride = 0;
    bool pinned = false;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<void*> raw_chunks;
    std::vector<int32_t> key_to_slot;
    std::vector<int32_t> slot_to_key;
    std::vector<int64_t> layer_used;
    std::vector<uint8_t> ref_bit;
    std::vector<uint8_t> pin_cnt;
    std::vector<uint8_t> is_prefetch_slot;
    int64_t prefetch_active = 0;
    int64_t clock_hand = 0;
    int64_t used = 0;
    std::mutex mu;

    ~ErnieDramCache() { close(); }
    void close();
    void init(int64_t want_slots, int64_t moe_layers, int64_t n_keys, size_t stride, size_t align, bool try_pin);
    uint8_t* lookup_ptr(int32_t key);
    bool lookup_copy(int32_t key, uint8_t* dst, size_t bytes);
    uint8_t* reserve_slot(int32_t key, int64_t ml, bool allow_evict, bool for_prefetch, int32_t& out_slot);
    void commit_slot(int32_t slot, int32_t key, bool ok, bool was_prefetch);
    void release_prefetch_mark(int32_t slot);
    int64_t free_slots() {
        std::lock_guard<std::mutex> lk(mu);
        return n_slots > used ? n_slots - used : 0;
    }
};

/// Tier 1 VRAM per-layer LRU over shared core::ExpertCache (variable per-layer blob sizes supported).
struct ErnieVramTier {
    ExpertCache arena;
    int64_t n_moe = 0, n_exp = 0, n_slots = 0;
    std::vector<int64_t> lo, hi;
    std::vector<int32_t> exp_to_slot;
    std::vector<int32_t> slot_to_exp;
    std::vector<uint64_t> slot_tick;
    std::vector<int64_t> layer_used;
    uint64_t tick = 0;

    bool init(int64_t total_slots, int64_t moe_layers, int64_t experts, const std::vector<size_t>& layer_blob_bytes,
              uint64_t max_piece, std::string& err);
    int32_t lookup(int64_t ml, int64_t e);
    int64_t free_in_layer(int64_t ml) const;
    int32_t claim_empty(int64_t ml, int64_t e);
    /// Returns claimed slot; if an existing expert was evicted, sets `evicted_e` >= 0 and `evicted_ptr` to its old slot.
    int32_t admit_lru(int64_t ml, int64_t e, const int32_t* pinned_exps, int n_pinned, int32_t& evicted_e);
    uint8_t* ptr(int32_t slot) { return arena.device_slot(slot); }
};

/// Multi-GPU helper expert tier (`--expert-cache-device1..3`): static profile-filled ExpertCache on another GPU.
struct ErnieHelperGpu {
    int device = -1;
    ExpertCache cache;
    gpu::Stream stream = nullptr;
    float* d_x = nullptr;
    void* d_q8 = nullptr;
    void* d_scratch = nullptr;
    float* d_out = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t* d_start = nullptr;
    int32_t* d_dst = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_count = nullptr;
    unsigned long long* h_ptr = nullptr;
    float* h_x = nullptr;
    float* h_out = nullptr;
    int64_t n_exp = 0;
    int64_t latent = 0;
    int64_t expert_ffn = 0;
    int64_t computed = 0;
    std::vector<int32_t> exp_to_slot;
    std::vector<void*> allocs;

    ~ErnieHelperGpu() { close(); }
    void close();
    bool holds(int64_t ml, int32_t e) const noexcept {
        if (device < 0 || ml < 0 || e < 0 || e >= n_exp) return false;
        const size_t idx = (size_t) (ml * n_exp + e);
        return idx < exp_to_slot.size() && exp_to_slot[idx] >= 0;
    }
};

struct ErnieLayer {
    bool dsa = false;
    bool has_compressor = true;   ///< false for DSpark MTP SWA-only layers
    float *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_fn[2] = {}, *hc_base[2] = {}, *hc_scale[2] = {};
    float* vha = nullptr;
    // Attention weights
    ErnieLin q_down, kv, q_up, wo_a, wo_b, gate, c_wkv, c_wgate;
    ErnieLin q_a, kv_a, q_b, uk_t, uv, idx_q, idx_k, idx_w;
    float *q_norm = nullptr, *kv_norm = nullptr, *sink = nullptr, *ape = nullptr, *c_norm = nullptr;
    float *q_a_norm = nullptr, *kv_a_norm = nullptr, *idx_ln_w = nullptr, *idx_ln_b = nullptr;
    // HCA compact ring caches
    float *tail_kv = nullptr, *tail_score = nullptr;
    int tail_len = 0;
    void* win_ring = nullptr;
    void* comp = nullptr;
    // DSA KV and indexer caches
    float *latent_f32 = nullptr, *k_pe_f32 = nullptr, *idx_keys_f32 = nullptr;
    uint16_t *latent_bf16 = nullptr, *k_pe_bf16 = nullptr, *idx_keys_bf16 = nullptr;
    uint8_t *kv_fp8 = nullptr, *idx_keys_fp8 = nullptr;
    // FFN / MoE weights
    ErnieLin f_gate, f_up, f_down, router, fc1, fc2;
    float *r_bias = nullptr, *r_scale = nullptr, *latent_norm = nullptr;
    // Host router copy for Step 3 RouterLookaheadV2 (only populated when lookahead is active)
    std::vector<float> h_router_w;      ///< [E, N] folded/first-half router logits for fast host lookahead
    std::vector<float> h_router_bias;   ///< [E]
    // Per-layer routed expert format (GGUF IQ or MXFP4)
    bool experts_mxfp4 = false;
    kernels::cpu::NativeFmt cpu_fmt{};
    kernels::NativeExpertLayout dev_fmt{};
    size_t blob_bytes = 0;
    struct ExpertLoc {
        // GGUF mode: 3 projection spans (gate=w1, up=w3, down=w2)
        int file_idx[3] = {0, 0, 0};
        uint64_t file_off[3] = {0, 0, 0};
        size_t proj_bytes[3] = {0, 0, 0};
        const uint8_t* mmap_ptr[3] = {nullptr, nullptr, nullptr};
        // MXFP4 mode: 3 codes + 3 scales spans
        int mx_c_file[3] = {0, 0, 0};
        int mx_s_file[3] = {0, 0, 0};
        uint64_t mx_c_off[3] = {0, 0, 0};
        uint64_t mx_s_off[3] = {0, 0, 0};
        const uint8_t* mx_codes[3] = {nullptr, nullptr, nullptr};
        const uint8_t* mx_scales[3] = {nullptr, nullptr, nullptr};
        artifact::TensorView mx_views[6];
        size_t sort_shard = 0;
        uint64_t sort_off = 0;
    };
    std::vector<ExpertLoc> experts;
};

/// ERNIE 5.5 DSpark drafter (`model.mtp.*` from Maya draft-head GGUF).
struct ErnieDsparkDrafter {
    bool loaded = false;
    int n_layers = 3;
    int block_size = 7;
    int markov_rank = 256;
    int32_t noise_token_id = 1024;
    std::vector<int> target_layer_ids;   ///< e.g. {40, 41, 42}
    std::unique_ptr<GgufModel> gguf;
    ErnieDirectShards direct_shards;
    ErnieLin feature_proj;
    float* feature_norm = nullptr;
    float* out_norm = nullptr;
    float *head_fn = nullptr, *head_base = nullptr;
    float head_scale = 0.0f;
    ErnieLin markov_w1;      ///< [256, vocab] or lookup rows
    ErnieLin markov_w2;      ///< [vocab, 256]
    ErnieLin conf_proj;      ///< [1, hidden + rank]
    std::vector<ErnieLayer> layers;      ///< 3 SWA-only MoE layers (MXFP4 experts)
    // Tap capture buffers on GPU: [max_t, n_taps, hidden]
    float* tap_buf = nullptr;
    float* ctx_feat = nullptr;
    float* draft_hs = nullptr;
    float* draft_x = nullptr;
    float* draft_y = nullptr;
    float* draft_f = nullptr;
    float* draft_logits = nullptr;
    float* draft_markov = nullptr;
    std::vector<void*> allocs;
    int64_t ctx_pos = 0;
    int last_tap_row = 0;

    ~ErnieDsparkDrafter() { close(); }
    void close();
};

struct ErnieStageProfile {
    int64_t tokens = 0;
    double total_ms = 0.0;
    double embed_ms = 0.0, steps_ms = 0.0;
    double idx_total_ms = 0.0;
    double idx_scan_ms = 0.0;
    double attn_ms = 0.0;
    double hca_proj_ms = 0.0;
    double hca_core_ms = 0.0;
    double dsa_proj_ms = 0.0;
    double dsa_core_ms = 0.0;
    double moe_ms = 0.0;
    double moe_io_ms = 0.0;
    double moe_router_ms = 0.0;
    double moe_shared_ms = 0.0;
    double moe_hits_ms = 0.0;
    double moe_miss_comp_ms = 0.0;
    double moe_tail_ms = 0.0;
    double dense_ms = 0.0;
    double dense_hc_ms = 0.0;
    double dense_l0_ms = 0.0;
    double dense_head_ms = 0.0;
    int64_t vram_hits = 0;
    int64_t dram_hits = 0;
    int64_t ssd_misses = 0;
    int64_t zero_sync_experts = 0;
    int64_t cpu_experts = 0;
    int64_t helper_experts = 0;
    int64_t copybacks = 0;
    int64_t lookahead_hits = 0;
    int64_t small_m_experts = 0;
    int64_t large_m_experts = 0;
};

struct PlainModel::ErnieState {
    PlainModel* owner = nullptr;
    static constexpr int HC = 4;
    static constexpr int MIX = (2 + HC) * HC;
    static constexpr int TOPK = 2048;
    static constexpr int WINDOW = 128;
    static constexpr int RATIO = 128;
    static constexpr int ROT = 64;
    static constexpr int ATTN_MICRO = 128;
    static constexpr int IDX_SLICE = 16;
    static constexpr int GLU_MICRO = 512;
    static constexpr int EXP_MICRO = 1024;
    static constexpr int RING = 16;
    static constexpr int D_RING = 4;
    static constexpr int D_RING_MAX = 16;
    static constexpr int GRP_STAGE_SLOTS = 64;

    /// Pinned host staging slot for async grouped-expert / MMQ metadata copies (avoids stack-lifetime DMA faults).
    struct GrpStageSlot {
        unsigned long long ptrs[16];
        int32_t starts[17];
        int32_t dsts[16];
        int32_t toks[16];
        int32_t cnt;
        int32_t mmq_bounds[2];
        float ws[16];
    };

    ErnieSourceKind src_kind = ErnieSourceKind::MayaGguf;
    ErnieKvMode kv_mode = ErnieKvMode::fp8;
    bool fp8_quant = true;
    bool act_fp8 = false;
    bool drop_os_cache = false;
    bool profile = false;
    bool use_mmq = false;
    bool use_cpu_pool = false;
    bool kernels_read_host = false;
    double pcie_frac = -1.0;
    float eps = 1e-6f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    int attn_t = ATTN_MICRO;
    int idx_t = IDX_SLICE;
    int max_t = 512;
    int64_t max_cells = 4096;
    int64_t cur_pos = 0;
    int64_t layers_limit = -1;
    std::string dump_dir;

    ernie5_5::Dims d;
    std::unique_ptr<GgufModel> gguf;
    std::unique_ptr<artifact::SafeTensorsDir> st;
    std::unordered_set<std::string> raw_f8_e4m3;
    ErnieDirectShards direct_shards;

    gpu::Stream cs = nullptr;
    gpu::Stream copy_s = nullptr;
    gpu::Stream copyback_s = nullptr;
    prefill::Gemm gemm;
    prefill::mmq::Context mmq_ctx;
    std::vector<void*> allocs;
    std::vector<ErnieLayer> layers;

    // Embeddings & head
    int embed_type = 30;   ///< GGML type of token embeddings (30=BF16, 8=Q8_0, etc.)
    const uint8_t* embed_host = nullptr;
    size_t embed_row_bytes = 0;
    ErnieLin lm_head;
    float *out_norm = nullptr, *head_fn = nullptr, *head_base = nullptr;
    float *mm_ranges = nullptr, *mm_ts = nullptr, *inv_hca = nullptr, *inv_dsa = nullptr, *ones = nullptr;
    float head_scale = 0.0f;

    // 3-Tier Expert Cache + CPU ExpertPool + Multi-GPU Helpers + Track H Schedulers
    size_t mx_cb = 0, mx_sb = 0, mx_bytes = 0;
    size_t max_blob_bytes = 0;
    size_t ring_stride = 0;
    ErnieVramTier vram_tier;
    ErnieDramCache dram_tier;
    std::unique_ptr<kernels::cpu::ExpertPool> cpu_pool;
    std::unique_ptr<kernels::cpu::ExpertPool> embed_pool;
    std::vector<std::unique_ptr<ErnieHelperGpu>> helpers;
    TwoPriorityExpertScheduler ssd_sched;
    VramCopybackQueue copyback_q;
    IdlePreloader idle_preloader;
    std::atomic<uint64_t> decode_gen{0};
    std::atomic<bool> lookahead_stop{false};
    struct LookaheadJob {
        int64_t ml = -1;
        uint64_t gen = 0;
        std::vector<float> x_post_attn;
        std::vector<float> shared_out;
    };
    LatestLookaheadMailbox<LookaheadJob> lookahead_mb;
    std::mutex lookahead_mu;
    std::condition_variable lookahead_cv;
    std::thread lookahead_thread;
    bool lookahead_enabled = false;
    std::vector<std::atomic<uint64_t>> expert_freq;   ///< routing frequency for IdlePreloader
    std::atomic<size_t> idle_cursor{0};
    std::atomic<int64_t> stat_copybacks{0};
    std::atomic<int64_t> stat_lookahead_enq{0};

    // Staging rings & GPU events
    uint8_t* h_ring_raw = nullptr;
    uint8_t* h_ring[RING] = {};
    uint8_t* h_dram_stage_raw = nullptr;
    uint8_t* h_dram_stage[RING] = {};
    uint8_t* d_ring[D_RING_MAX] = {};
    int d_ring_n = D_RING;
    gpu::Event* ev_copy[RING] = {};
    gpu::Event* ev_comp[D_RING_MAX] = {};
    gpu::Event* ev_miss_copy[2] = {};
    gpu::Event* ev_miss_comp[2] = {};
    gpu::Event* ev_copyback = nullptr;
    gpu::Event* ev_decode_miss = nullptr;
    gpu::Event* ev_prefill_evict = nullptr;
    gpu::Event* ev_route = nullptr;
    gpu::Event* ev_lat_cpu = nullptr;
    gpu::Event* ev_la = nullptr;
    float* h_la_y = nullptr;
    float* h_la_shared = nullptr;
    int64_t la_pending_ml = -1;
    uint64_t la_pending_gen = 0;
    bool la_pending = false;
    int32_t* h_route_id = nullptr;
    float* h_route_w = nullptr;
    GrpStageSlot* h_grp_stage = nullptr;
    gpu::Event* ev_grp_stage[GRP_STAGE_SLOTS] = {};
    bool grp_stage_busy[GRP_STAGE_SLOTS] = {};
    int grp_stage_cursor = 0;

    // Reusable GEMM / MMQ / native_mmvq / native_expert_grouped scratch
    int64_t w16_elems = 0, x16_elems = 0, x_pack_elems = 0;
    prefill::ActSlot w16, x16;
    float* x_pack = nullptr;
    float *tr_a = nullptr, *tr_b = nullptr;
    void* d_q8_1 = nullptr;
    size_t d_q8_1_bytes = 0;
    void* d_exp_scratch = nullptr;
    size_t d_exp_scratch_bytes = 0;
    void* d_mmq_xq = nullptr;
    size_t d_mmq_xq_bytes = 0;
    void* d_mmq_hq = nullptr;
    size_t d_mmq_hq_bytes = 0;
    int64_t mmq_hq_cap_rows = 0;
    int32_t* d_mmq_bounds = nullptr;
    int32_t* d_mmq_bounds_all = nullptr;
    int32_t* d_mmq_rbounds = nullptr;
    int32_t* d_mmq_iota = nullptr;
    int32_t* d_mmq_r_ids = nullptr;
    int32_t* d_entry = nullptr;
    int32_t* d_tok_slot = nullptr;
    const uint8_t** d_mmq_wtab = nullptr;
    float* d_parts = nullptr;
    int32_t* h_mmq_bounds = nullptr;
    int32_t* h_mmq_rbounds = nullptr;
    int32_t* h_mmq_r_ids = nullptr;
    int32_t* h_entry = nullptr;
    int32_t* h_tok_slot = nullptr;
    const uint8_t** h_mmq_wtab = nullptr;
    float* d_hc_parts = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_grp_dst = nullptr, *d_grp_tok = nullptr, *d_grp_cnt = nullptr;
    int32_t *d_grp_start_t1 = nullptr, *d_grp_dst_t1 = nullptr, *d_grp_tok_t1 = nullptr, *d_grp_cnt_k = nullptr;
    uint64_t* d_exp_ptrs = nullptr;
    std::vector<uint64_t> h_exp_ptrs;
    std::vector<int32_t> layer_gpu_readable;
    std::vector<uint8_t> exp_ptr_dirty;
    float* d_grp_out = nullptr;
    float* h_lat_cpu = nullptr;
    float* h_cpu_out = nullptr;
    float* h_cpu_accum_pin = nullptr;

    // Shared window & micro-batch scratch
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    float *h_emb = nullptr, *h_logits = nullptr, *h_grp_w = nullptr;
    int32_t *h_small = nullptr, *h_grp_tok = nullptr, *h_hist = nullptr;
    int32_t *d_pos = nullptr, *d_steps_in = nullptr, *d_steps = nullptr, *d_bpos = nullptr;
    int32_t *d_rows = nullptr, *d_rid = nullptr, *d_topk = nullptr, *d_ids = nullptr;
    float* d_tok_w = nullptr;
    float *hs = nullptr, *mixes = nullptr, *post = nullptr, *comb = nullptr;
    float *y = nullptr, *x = nullptr, *f = nullptr;
    float *qr = nullptr, *q = nullptr, *qpe = nullptr, *qlat = nullptr, *o = nullptr, *o2 = nullptr;
    float *z = nullptr, *gt = nullptr, *kvl = nullptr;
    float *chunk_ckv = nullptr, *chunk_cscore = nullptr, *chunk_crows = nullptr, *chunk_comp = nullptr;
    void *chunk_crows_p = nullptr, *chunk_comp_p = nullptr;
    float *dsa_lat = nullptr, *dsa_pe = nullptr;
    float *iq = nullptr, *ik = nullptr, *ik_rot = nullptr, *iw = nullptr, *iw_sc = nullptr, *scores = nullptr;
    uint16_t* iq_bf16 = nullptr;
    uint8_t* iq_fp8 = nullptr;
    float *gu = nullptr, *act = nullptr, *shared = nullptr, *rlog = nullptr, *rw = nullptr, *lat = nullptr;
    float *r = nullptr, *xs = nullptr, *gus = nullptr, *as = nullptr, *ys = nullptr, *h_moe_dec = nullptr;
    float *hmix = nullptr, *logits = nullptr;
    int32_t *d_hist = nullptr, *d_sample_out = nullptr;
    kernels::SampleCandidates* d_cand = nullptr;
    std::vector<kernels::SampleCandidates> h_cands;
    bool capture_cands = false;
    float* d_logit_bias = nullptr;
    float* d_logit_bias_alt = nullptr;
    bool logit_bias_alt_on = false;
    uint64_t logit_bias_alt_mask = 0;
    uint32_t* d_allowed = nullptr;
    int allowed_rows = 0;
    std::vector<int32_t> h_rid;
    std::vector<float> h_rw;
    std::vector<int32_t> history_host;
    kernels::SamplerParams sampler{};
    kernels::SamplerParams bonus_sampler{};
    bool bonus_sampler_on = false;

    // Speculative decoding state (DSpark drafter + suffix draft verification with HCA rollback)
    ErnieDsparkDrafter drafter;
    int32_t pending_tok = -1;
    int64_t pending_pos = 0;
    std::vector<int32_t> pending_drafts;
    std::vector<strata::spec::DraftDist> pending_draft_dists;
    int64_t spec_windows = 0, spec_drafted = 0, spec_accepted = 0;
    double spec_ms_check = 0.0, spec_ms_draft = 0.0;
    struct HcaRollback {
        int tail_len = 0;
        std::vector<uint8_t> win_ring;
        std::vector<float> tail_kv;
        std::vector<float> tail_score;
    };
    std::vector<HcaRollback> rollback_hca;
    uint8_t* d_hca_rb_ring = nullptr;
    int hca_rb_cap = 0;
    int64_t hca_rb_pos0 = 0;
    int hca_rb_T = 0;
    bool hca_rb_crossed_ratio = false;
    std::vector<int> hca_rb_tail_len;

    // Accounting & profiling
    size_t resident_bytes = 0, kv_bytes = 0, scratch_bytes = 0;
    size_t vram_cache_bytes = 0, dram_cache_bytes = 0;
    int64_t total_experts = 0;
    std::string mode_label, kv_label;
    ErnieStageProfile prof_prefill, prof_decode;
    int64_t stat_hits = 0, stat_misses = 0, stat_swaps = 0, stat_offloaded = 0;
    int64_t stat_ram_reads = 0, stat_file_reads = 0;
    uint64_t stat_file_bytes = 0;

    // Static T=1 decode graph cache + hardware-independent StepForm auto-selection (XESTRATA_PLAIN_EAGER=0/1)
    struct DecodeGraphKey {
        int64_t idx_cap = 0;
        uint64_t zero_sync_mask = 0;
        uint64_t cpu_overlap_mask = 0;
        bool need_head = false;
        bool record_taps = false;

        bool operator==(const DecodeGraphKey& o) const noexcept {
            return idx_cap == o.idx_cap && zero_sync_mask == o.zero_sync_mask &&
                   cpu_overlap_mask == o.cpu_overlap_mask && need_head == o.need_head &&
                   record_taps == o.record_taps;
        }
        bool operator<(const DecodeGraphKey& o) const noexcept {
            if (idx_cap != o.idx_cap) return idx_cap < o.idx_cap;
            if (zero_sync_mask != o.zero_sync_mask) return zero_sync_mask < o.zero_sync_mask;
            if (cpu_overlap_mask != o.cpu_overlap_mask) return cpu_overlap_mask < o.cpu_overlap_mask;
            if (need_head != o.need_head) return need_head < o.need_head;
            return record_taps < o.record_taps;
        }
    };
    struct DecodeGraphPlan {
        bool warmed = false;
        std::vector<int> dyn_layers;
        std::vector<gpu::Graph*> main_segs;
    };
    StepForm step_form{"PLAIN_EAGER"};
    std::map<DecodeGraphKey, DecodeGraphPlan> decode_graphs;
    uint64_t cached_graph_epoch = 0;
    bool has_timing_key = false;
    DecodeGraphKey timing_key{};
    int timing_trial = 0;
    double timing_ms[2] = {};
    bool graph_disabled_log = false;

    ~ErnieState();
    void clear_decode_graphs();

    // Device/host allocation & transfer helpers
    template <class T> T* dev(size_t count, size_t* acct = nullptr) {
        const size_t bytes = std::max<size_t>(count * sizeof(T), 256);
        T* p = nullptr;
        if (!gpu::alloc_device(&p, bytes))
            throw std::runtime_error("no VRAM for " + std::to_string(bytes) + " bytes (" + gpu::last_error() + ")");
        allocs.push_back(static_cast<void*>(p));
        if (acct) *acct += bytes;
        return p;
    }
    void* dev_bytes(size_t bytes, size_t* acct = nullptr) {
        const size_t b = std::max<size_t>(bytes, 256);
        void* p = gpu::alloc_device(b);
        if (!p) throw std::runtime_error("no VRAM for " + std::to_string(b) + " bytes (" + gpu::last_error() + ")");
        allocs.push_back(p);
        if (acct) *acct += b;
        return p;
    }
    template <class T> T* host(size_t count) {
        T* p = nullptr;
        if (!gpu::alloc_host(&p, std::max<size_t>(count * sizeof(T), 256)))
            throw std::runtime_error("no pinned memory for " + std::to_string(count * sizeof(T)) + " bytes");
        allocs.push_back(static_cast<void*>(p));
        return p;
    }

    size_t hca_row_bytes() const noexcept;
    void upload(void* dst, const void* src, size_t bytes);
    void download(void* dst, const void* src, size_t bytes);
    GrpStageSlot& acquire_grp_stage(int& out_slot);
    void release_grp_stage(int slot);
    void rms(const float* in, const float* w, float* out, int64_t n, int64_t T);
    void mv(const ErnieLin& W, const float* X, int64_t ldx, float* Y, int64_t ldy, int64_t T);
    void sync_for_prof();
    void embed_lookup(const int32_t* tokens, int T, float* dst_host) const;
    bool read_expert_blob(int64_t ml, int32_t e, uint8_t* dst) const;
    StreamExpertReq build_expert_req(int64_t ml, int32_t e, uint64_t gen, int slot, uint8_t* dst) const;
    void schedule_copyback(int64_t ml, int32_t old_e, const uint8_t* old_dev_ptr);
    void start_schedulers();
    void stop_schedulers();
    void refresh_layer_exp_ptrs(int64_t ml);
    void flush_layer_exp_ptrs(int64_t ml);
    void queue_lookahead(int64_t ml, uint64_t gen, const float* x_post_attn_dev, const float* shared_out_dev);
    void flush_lookahead();

    // Core forward (prefill T > 1 uses plain_prompt_ernie.cpp's MoeWavePlan + iq_mmq/Gemm; decode T == 1 uses fast path)
    void run_attention_and_hc(int l, int T, int64_t pos, int64_t win_c_first, ErnieStageProfile& sp);
    void emit_attention_and_hc_t1_static(int l, int64_t idx_cap);
    void emit_ffn_hc_pre_t1(int l);
    void emit_hc_post_and_tap_t1(int l, bool record_taps);
    void emit_l0_ffn_t1();
    void emit_moe_shared_t1(int l);
    void emit_moe_tail_t1(int l);
    void emit_moe_zero_sync_t1(int l);
    void emit_moe_dyn_pre_t1(int l, bool copy_lat_cpu);
    void emit_head_t1();
    void run_moe_decode_dynamic_body(int l, bool lat_cpu_queued, bool lat_cpu_ready_at_route, ErnieStageProfile& sp,
                                     bool& decode_h_ring_busy, double* ssd_wait_ms_out = nullptr);
    void run_moe_decode(int l, ErnieStageProfile& sp, bool& decode_h_ring_busy);
    void run_moe_prefill(int l, int T, ErnieStageProfile& sp);
    void compute_expert_prefill_mxfp4(const uint8_t* blob, const int32_t* d_tok_idx, const float* d_w, int64_t m);
    void compute_expert_prefill_gguf(const ErnieLayer& L, const uint8_t* blob, const int32_t* d_tok_idx,
                                     const float* d_w, int64_t m);
    bool forward_window(const int32_t* tokens, int T, int64_t pos, bool want_all_logits, int32_t* out_toks,
                        float* out_logits, std::string& err);
    void save_hca_rollback();
    void restore_hca_rollback(int64_t pos);
    void save_hca_rollback_fast(int64_t pos0, int T);
    bool restore_hca_rollback_fast(int64_t pos0, int T, int accepted);
    void print_profile() const;
};

}  // namespace strata::core
