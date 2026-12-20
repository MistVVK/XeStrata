// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/mix_loader.hpp - MIX1 v1 container loader and heterogeneous-form MoE runner for qwen4exp.
#pragma once

#include "strata/core/expert_placement.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/shard_manifest.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/iqr_moe.hpp"
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

/// Explicit execution mode for `MixLoader::run_moe` (v5 §3.2.2): avoids guessing Decode vs Prefill from `T`.
enum class MixExecMode : uint8_t {
    Decode = 0,
    Prefill = 1,
};

/// Optional stage slice for `.mix` Asymmetric Layer Split (v5 §3.3). Default loads all layers `[0, n_layers)`.
struct MixStageRange {
    int64_t layer_lo = 0;
    int64_t layer_hi = -1;       ///< <= 0 means g.n_layers
    bool is_first = true;        ///< owns embed_tokens (host) and layer 1 PLE
    bool is_last = true;         ///< owns output.weight and output_hc_*
    bool load_embed_on_device = false; ///< true on last stage when --mtp is active (~615 MiB IQR device embed)
};

/// Read-only view of the immutable primary CPU overflow shadow arena (v5 §3.2.1).
struct OverflowShadowSpan {
    const uint8_t* ptr = nullptr;
    uint64_t bytes = 0;
    uint64_t gen = 0;
    bool valid() const noexcept { return ptr != nullptr && bytes > 0; }
};

/// GPU-free static manifest layout summary of a MIX1/MIX2 container for auto split/helper selection (v5 §3.3, §4.2).
struct MixLayoutStats {
    std::vector<uint64_t> layer_fixed_bytes; ///< [n_layers] per-layer plain + xform + dense IQR aligned VRAM bytes
    uint64_t first_only_bytes = 0;           ///< stage-0-only PLE plain VRAM bytes (embed_host_ is host RAM)
    uint64_t last_only_bytes = 0;            ///< last-stage output.weight + output_hc_* VRAM bytes
    uint64_t device_embed_bytes = 0;         ///< last-stage token_embd.weight IQR VRAM bytes when --mtp is active
    std::vector<std::pair<int32_t, int32_t>> profile; ///< (layer, expert) sorted descending by share (or (l, e))
    std::vector<double> mass;                ///< share weight corresponding to each entry in `profile`
    std::vector<uint64_t> expert_cost;       ///< [n_layers * n_expert] align256(GU) + align256(DN)
    std::vector<uint64_t> layer_expert_sum;  ///< [n_layers] sum of expert_cost in each layer
    uint64_t slab_est = 0;                   ///< max_l align256(layer_expert_sum[l])
    bool has_profile = false;
};

class MixLoader {
public:
    MixLoader() = default;
    ~MixLoader();
    MixLoader(const MixLoader&) = delete;
    MixLoader& operator=(const MixLoader&) = delete;

    /// Inspect a MIX1 v1 file and derive its `ModelGeometry`, vocabulary size, and optional PLE hash constants
    /// without allocating GPU memory.
    static bool read_geometry(const std::string& path, ModelGeometry& g, int64_t& n_vocab,
                              strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, std::string& err);

    /// Inspect a MIX1/MIX2 manifest without allocating GPU memory for auto split / MixHelperGpu role planning.
    static bool inspect_layout(const std::string& path, const ModelGeometry& g, MixLayoutStats& out, std::string& err);

    /// Optional callback invoked after plain/dense weights are loaded into `wt` and all MoE expert sizes are
    /// inspected, returning the final VRAM budget (total for plain + dense + MoE + stream slab). Allows the caller
    /// to finalize context/KV-streaming and Twindex startup decisions against the actual indexer weights before
    /// placing MoE experts.
    using BudgetFn = std::function<uint64_t(const WeightTable& wt, uint64_t fixed_used, uint64_t all_experts_bytes)>;

    struct DecodeStats {
        double wait_ms = 0.0;
        double cpu_ms = 0.0;
        int64_t cpu_distinct = 0;
        int64_t cpu_routed = 0;
    };

    /// Configure Tensor Parallelism + EP-TP sharding BEFORE `open_and_load` (v2 §4.2–§4.4, B11–B15).
    /// `manifest` must remain valid through `open_and_load` (its ownership table is copied internally).
    void set_tp_sharding(int rank, int degree, const ShardManifest* manifest) {
        tp_rank_ = rank;
        tp_degree_ = degree;
        if (manifest != nullptr && degree > 1) {
            tp_manifest_ = *manifest;
            tp_has_manifest_ = true;
        } else {
            tp_manifest_ = ShardManifest{};
            tp_has_manifest_ = false;
            tp_degree_ = 1;
            tp_rank_ = 0;
        }
    }
    int tp_degree() const noexcept { return tp_degree_; }
    int tp_rank() const noexcept { return tp_rank_; }

    /// Open a MIX1/MIX2 file, validate full manifest geometry/PLE constants, upload stage-local protected plain
    /// weights, quantized dense/embed/head weights, and profile-prioritized MoE experts (GPU VRAM chunked by
    /// `max_alloc_bytes()`, with automatic CPU RAM overflow). `head` is optional; when non-null it is loaded with
    /// the IQR output head on the last stage.
    bool open_and_load(const std::string& path, WeightTable& wt, NativeHead* head, ModelGeometry& g,
                       strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, uint64_t vram_budget_bytes,
                       std::string& err, const BudgetFn& budget_fn = {}, const MixStageRange& stage = {});

    /// Execute routed MoE + shared expert combination for `layer` (`T` tokens, `top_k` routed experts per token).
    /// `exec_mode` explicitly separates Decode and Prefill paths (v5 §3.2.2).
    bool run_moe(int64_t layer, const float* x_f32, const int32_t* ids_dev, const float* weights_dev, int64_t T,
                 int64_t top_k, float* out_f32, const float* shared_f32, const float* shared_gate_f32, void* stream,
                 std::string& err, MixExecMode exec_mode, void* ext_scratch = nullptr, size_t ext_scratch_bytes = 0,
                 const int8_t* pre_xq = nullptr, const float* pre_xs = nullptr, bool pre_xq_rotated = false,
                 bool pre_xq_g256 = false, strata::kernels::iqr::MoeDeferredCombine* deferred_out = nullptr,
                 bool add_to_out = false, bool pre_xq_is_v2 = false, int pre_xq_fwht_block = 0,
                 uint64_t pre_xq_xform_id = 0, void* shared_join_stream = nullptr,
                 const uint32_t* pre_dedup_n = nullptr, const void* pre_dedup_entries = nullptr,
                 int pre_dedup_kcap = 0, DecodeStats* decode_stats = nullptr);

    /// Attach a MixHelperGpu on `helper_dev` populated from the immutable overflow shadow arena (v5 §3.2).
    /// When `fit == true` and 0 overflow experts fit after the 512 MiB margin + scratch, returns true with
    /// `helper_active() == false` and `helper_expert_count() == 0` (NoRoom).
    bool open_helper(int helper_dev, uint64_t vram_cap_bytes, std::string& err, bool fit = true, int max_t = 16,
                     int top_k = 10, bool balance_mass = true, double bw0 = 0.0, double bwh = 0.0,
                     double cpu_bw = 0.0, double submit_ms = 0.0, double rt_ms = 0.0);
    /// Checked drain-and-close of MixHelperGpu (v5 §3.2.3, §3.4): drains helper streams, batch-frees helper VRAM,
    /// restores full overflow residual tables, and increments `helper_gen_`.
    bool drain_and_close_helper(std::string& err);
    bool helper_active() const noexcept { return helper_active_; }
    int helper_device() const noexcept { return helper_.dev; }
    size_t helper_expert_count() const noexcept { return helper_active_ ? helper_.n_experts : 0; }
    uint64_t helper_device_bytes() const noexcept { return helper_active_ ? helper_.vram_bytes : 0; }
    uint64_t helper_fixed_bytes() const noexcept { return helper_.fixed_bytes; }
    uint64_t helper_gen() const noexcept { return helper_gen_; }
    OverflowShadowSpan overflow_shadow_span() const noexcept {
        return {moe_cpu_pinned_ ? static_cast<const uint8_t*>(moe_cpu_pinned_) : moe_cpu_arena_.data(), moe_cpu_bytes_,
                overflow_gen_};
    }
    /// Asynchronously prefetch `layer`'s CPU overflow experts into the dedicated PCIe stream slab on the copy stream
    /// so DMA overlaps with Attention / Shared Expert / GPU MoE computation during prefill.
    void prefetch_layer(int64_t layer, void* compute_stream) noexcept;
    /// Reset prefill prefetch state (e.g. before a new chunk or after a loop pass jump).
    void reset_prefetch(void* compute_stream) noexcept;
    /// Pre-allocate MoE scratch for up to `(max_t, top_k)` so resident SYCL graph capture performs zero allocations.
    bool reserve_moe_scratch(int max_t, int top_k, std::string& err);
    void release_all() noexcept;

    bool loaded() const noexcept { return loaded_; }
    /// True when `layer` has all experts GPU-resident and `ext_scratch_bytes` fits `T` in one pass so `run_moe`
    /// will defer combine into BF16 `hc write`.
    bool can_defer_chunk(int64_t layer, int64_t T, int64_t top_k, size_t ext_scratch_bytes) const noexcept {
        if (!loaded_ || helper_active_ || tp_degree_ > 1 || layer < 0 || static_cast<size_t>(layer) >= layers_.size() ||
            T <= 0 || top_k <= 0)
            return false;
        const auto& lay = layers_[static_cast<size_t>(layer)];
        if (!lay.has_gpu || lay.has_cpu) return false;
        const size_t need = strata::kernels::iqr::moe_ffn_scratch_bytes(
            static_cast<int>(T), static_cast<int>(top_k), static_cast<int>(g_.n_expert), static_cast<int>(g_.n_embd),
            static_cast<int>(g_.n_ff), /*has_gate=*/true, /*bf16_io=*/false,
            strata::kernels::iqr::ActScaleMode::Group128);
        return ext_scratch_bytes >= need;
    }
    bool all_gpu_resident() const noexcept { return loaded_ && !helper_active_ && tp_degree_ <= 1 && cpu_experts_ == 0; }
    /// Maximum decode window width T directly readable by GPU kernels via VRAM or single-GPU pinned host USM mapped
    /// overflow (`XESTRATA_MIX_MAPPED_OVERFLOW=0|1|8|auto`). Returns 8 when all experts reside in VRAM, 0 when helper ON.
    int decode_mapped_max_t() const noexcept {
        return (loaded_ && !helper_active_ && tp_degree_ <= 1) ? (cpu_experts_ == 0 ? 8 : decode_mapped_max_t_) : 0;
    }
    /// True when every expert is directly readable by GPU kernels for a decode window of width `T`.
    bool decode_mapped_for_t(int64_t T) const noexcept {
        return loaded_ && !helper_active_ && tp_degree_ <= 1 && (cpu_experts_ == 0 || (T >= 1 && T <= decode_mapped_max_t_));
    }
    bool all_decode_device_accessible() const noexcept { return decode_mapped_for_t(1); }
    int small_batch_dedup_kcap(int64_t layer, int64_t T, int64_t top_k, void* stream) const noexcept;
    const ModelGeometry& geometry() const noexcept { return g_; }
    int64_t vocab_size() const noexcept { return n_vocab_; }
    uint64_t plain_vram_bytes() const noexcept { return plain_bytes_; }
    uint64_t dense_vram_bytes() const noexcept { return dense_bytes_; }
    uint64_t embed_host_bytes() const noexcept { return embed_host_bytes_; }
    uint64_t moe_vram_bytes() const noexcept { return moe_vram_bytes_; }
    uint64_t stream_slab_vram_bytes() const noexcept { return d_stream_slab_bytes_; }
    uint64_t moe_cpu_bytes() const noexcept { return moe_cpu_bytes_; }
    uint64_t total_vram_bytes() const noexcept {
        return plain_bytes_ + dense_bytes_ + xform_bytes_ + moe_vram_bytes_ + d_stream_slab_bytes_;
    }
    size_t gpu_expert_count() const noexcept { return gpu_experts_; }
    size_t cpu_expert_count() const noexcept { return cpu_experts_; }
    size_t total_expert_count() const noexcept { return gpu_experts_ + cpu_experts_; }
    bool layer_has_cpu_overflow(int64_t layer) const noexcept {
        return layer >= 0 && static_cast<size_t>(layer) < layers_.size() && layers_[static_cast<size_t>(layer)].has_cpu;
    }
    uint64_t layer_cpu_blob_bytes(int64_t layer) const noexcept {
        if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return 0;
        return layers_[static_cast<size_t>(layer)].cpu_blob_bytes;
    }
    size_t layer_gpu_expert_count(int64_t layer) const noexcept {
        if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return 0;
        size_t n = 0;
        for (uint8_t v : layers_[static_cast<size_t>(layer)].is_gpu_res) n += (v != 0);
        return n;
    }
    size_t layer_cpu_expert_count(int64_t layer) const noexcept {
        if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return 0;
        size_t n = 0;
        for (uint8_t v : layers_[static_cast<size_t>(layer)].is_gpu_res) n += (v == 0);
        return n;
    }
    /// True when `layer` is fully GPU-resident and its GU weights match the caller's pre-quantized INT8 activation
    /// contract so pre-quantized INT8 activations can be reused directly without writing FP32 `mixed`.
    bool can_reuse_pre_xq(int64_t layer, bool rotated, bool g256, bool is_v2 = false, int fwht_block = 0,
                          uint64_t xform_id = 0) const noexcept {
        if (helper_active_ || layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return false;
        const auto& lay = layers_[static_cast<size_t>(layer)];
        if (lay.has_cpu || !lay.has_gpu || lay.gpu_gu.empty()) return false;
        const auto& f = lay.gpu_gu[0].mat.form;
        if (f.is_mix_v2() != is_v2) return false;
        if (is_v2) return f.fwht_block == fwht_block && f.xform_id == xform_id;
        return f.rotated == rotated &&
               (f.scale == strata::kernels::iqr::ScaleKind::U8Group256RowBf16) == g256;
    }
    bool is_mix_v2() const noexcept { return is_mix_v2_; }
    uint64_t xform_vram_bytes() const noexcept { return xform_bytes_; }

private:
    struct DevicePtrTable {
        uint64_t* codes = nullptr;
        uint64_t* scale = nullptr;
        uint64_t* scale2 = nullptr;
        uint64_t* aux = nullptr;
    };

    struct HostPtrTable {
        std::vector<uint64_t> codes;
        std::vector<uint64_t> scale;
        std::vector<uint64_t> scale2;
        std::vector<uint64_t> aux;
    };

    struct LayerMoe {
        std::vector<strata::kernels::iqr::MoeExpertWeights> gpu_gu;
        std::vector<strata::kernels::iqr::MoeExpertWeights> gpu_dn;
        std::vector<DevicePtrTable> gpu_ptrs;
        int32_t* gpu_live_res_slot = nullptr;   ///< [n_expert] >=0 if expert is GPU-resident, -1 if CPU overflow

        // Unified GPU VRAM + pinned host USM Mode-3 pointer tables for T <= 8 decode only (T >= 16 prefill always
        // keeps `d_stream_slab_` DMA streaming so overflow weights are never re-read over PCIe across M-tiles).
        std::vector<strata::kernels::iqr::MoeExpertWeights> mapped_gu;
        std::vector<strata::kernels::iqr::MoeExpertWeights> mapped_dn;
        std::vector<DevicePtrTable> mapped_ptrs;
        bool decode_mapped_ready = false;

        std::vector<strata::kernels::iqr::MoeExpertWeights> cpu_gu;
        std::vector<strata::kernels::iqr::MoeExpertWeights> cpu_dn;
        std::vector<HostPtrTable> cpu_ptrs;
        std::vector<int32_t> cpu_live_res_slot; ///< [n_expert] >=0 if expert is on CPU, -1 if GPU-resident

        // Contiguous byte range of this layer's CPU overflow experts inside the host arena, plus cached device
        // pointer tables for streaming overflow experts over PCIe into a reusable GPU slab during prefill (T >= 16).
        uint64_t cpu_blob_off = 0;
        uint64_t cpu_blob_bytes = 0;
        std::vector<strata::kernels::iqr::MoeExpertWeights> stream_gu;
        std::vector<strata::kernels::iqr::MoeExpertWeights> stream_dn;
        std::vector<DevicePtrTable> stream_ptrs;
        std::vector<HostPtrTable> stream_rel_ptrs;
        int32_t* stream_live_res_slot = nullptr;
        uintptr_t stream_bound_slab = 0;

        std::vector<uint8_t> is_gpu_res;        ///< [n_expert] 1 if GPU-resident, 0 if CPU overflow
        std::vector<uint8_t> is_helper_res;     ///< [n_expert] 1 if owned by MixHelperGpu in current helper_gen_
        std::vector<int32_t> decode_residual_live_slot; ///< [n_expert] >=0 for Decode CPU residual (excludes helper)
        bool has_gpu = false;
        bool has_cpu = false;
    };

    struct OverflowExpertMeta {
        int32_t layer = 0;
        int32_t expert = 0;
        strata::kernels::iqr::ExpertMatLayout gu_lay{};
        strata::kernels::iqr::ExpertMatLayout dn_lay{};
        bool gu_has_cf = false;
        bool dn_has_cf = false;
        uint64_t gu_off = 0;
        uint64_t dn_off = 0;
        uint64_t total_bytes = 0;
        float score = 0.0f;
        int32_t rank = 0;
    };

    struct HelperLayerMoe {
        std::vector<strata::kernels::iqr::MoeExpertWeights> gu;
        std::vector<strata::kernels::iqr::MoeExpertWeights> dn;
        std::vector<DevicePtrTable> ptrs;
        int32_t* live_res_slot = nullptr;
        bool has_experts = false;
    };

    struct MixHelperState {
        int dev = -1;
        strata::gpu::Stream stream = nullptr;
        strata::gpu::Stream copy_stream = nullptr;
        void* xform_arena = nullptr;
        uint64_t xform_bytes = 0;
        std::vector<const float*> xform_smooth_inv; ///< indexed by xform_groups_ slot
        std::vector<const uint8_t*> xform_sign;
        std::vector<void*> vram_chunks;
        std::vector<HelperLayerMoe> layers;
        void* scratch = nullptr;
        size_t scratch_bytes = 0;
        float* d_x = nullptr;
        int32_t* d_ids = nullptr;
        float* d_w = nullptr;
        float* d_out = nullptr;
        float* h_x = nullptr;
        int32_t* h_ids = nullptr;
        float* h_w = nullptr;
        float* h_out = nullptr;
        int max_t = 0;
        int max_k = 0;
        size_t n_experts = 0;
        uint64_t vram_bytes = 0;
        uint64_t fixed_bytes = 0;
    };

    bool ensure_moe_scratch(int T, int top_k, std::string& err);
    bool ensure_cpu_out_dev(size_t elems, std::string& err);
    bool ensure_helper_out_dev(size_t elems, std::string& err);
    bool bind_stream_slab(LayerMoe& lay, void* slab, void* stream, std::string& err);
    bool ensure_decode_host_pin(size_t n_slots, size_t x_elems, size_t T) noexcept;

    struct XformGroupBuf {
        uint64_t xform_id = 0;
        int fwht_block = 0;
        int cols = 0;
        std::vector<float> host_smooth_inv;
        std::vector<uint8_t> host_sign;
        const float* dev_smooth_inv = nullptr;
        const uint8_t* dev_sign = nullptr;
    };

    bool loaded_ = false;
    int decode_mapped_max_t_ = 0;
    bool is_mix_v2_ = false;
    ModelGeometry g_{};
    int64_t n_vocab_ = 0;

    void* plain_arena_ = nullptr;
    void* hc_plain_arena_ = nullptr;
    std::unique_ptr<NativeDense> hc_dense_;
    uint64_t plain_bytes_ = 0;

    void* xform_arena_ = nullptr;
    uint64_t xform_bytes_ = 0;
    std::vector<XformGroupBuf> xform_groups_;

    void* embed_host_ = nullptr;
    uint64_t embed_host_bytes_ = 0;

    std::vector<void*> dense_arenas_;
    uint64_t dense_bytes_ = 0;
    int8_t* iq_xq_ = nullptr;
    float* iq_xs_ = nullptr;
    std::deque<strata::kernels::iqr::WeightDev> dense_weights_;

    std::vector<void*> moe_vram_chunks_;
    uint64_t moe_vram_bytes_ = 0;
    void* moe_cpu_pinned_ = nullptr;
    std::vector<uint8_t> moe_cpu_arena_;
    uint64_t moe_cpu_bytes_ = 0;
    size_t gpu_experts_ = 0;
    size_t cpu_experts_ = 0;

    std::vector<LayerMoe> layers_;

    void* moe_scratch_ = nullptr;
    size_t moe_scratch_bytes_ = 0;
    void* d_stream_slab_ = nullptr;
    size_t d_stream_slab_bytes_ = 0;
    void* copy_stream_ = nullptr;
    strata::gpu::Event* ev_slab_ready_ = nullptr;
    strata::gpu::Event* ev_slab_done_ = nullptr;
    strata::gpu::Event* ev_d2h_done_ = nullptr;
    int64_t prefetched_layer_ = -1;
    bool slab_busy_ = false;
    float* d_cpu_out_ = nullptr;
    size_t d_cpu_out_elems_ = 0;
    float* d_helper_out_ = nullptr;
    size_t d_helper_out_elems_ = 0;

    bool helper_active_ = false;
    uint64_t helper_gen_ = 0;
    uint64_t overflow_gen_ = 0;
    int64_t stage_lb_ = 0;
    int64_t stage_le_ = 0;
    int tp_degree_ = 1;
    int tp_rank_ = 0;
    bool tp_has_manifest_ = false;
    ShardManifest tp_manifest_{};
    std::vector<OverflowExpertMeta> overflow_meta_;
    MixHelperState helper_;

    void* decode_host_pin_ = nullptr;
    size_t decode_host_pin_bytes_ = 0;
    uint32_t decode_pin_slot_ = 0;
    std::vector<int32_t> h_ids_;
    std::vector<float> h_w_;
    std::vector<float> h_x_;
    std::vector<float> h_shared_;
    std::vector<float> h_shared_gate_;
    std::vector<float> h_cpu_out_;
};

}  // namespace strata::core
