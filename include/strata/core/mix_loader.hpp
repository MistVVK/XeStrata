// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/mix_loader.hpp - MIX1 v1 container loader and heterogeneous-form MoE runner for qwen4exp.
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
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

    /// Open a MIX1 v1 file, validate geometry/PLE constants, upload protected plain weights, quantized dense/embed/head
    /// weights, and profile-prioritized MoE experts (GPU VRAM chunked by `max_alloc_bytes()`, with automatic CPU RAM
    /// overflow). `head` is optional; when non-null it is loaded with the IQR output head.
    bool open_and_load(const std::string& path, WeightTable& wt, NativeHead* head, ModelGeometry& g,
                       strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, uint64_t vram_budget_bytes,
                       std::string& err, const BudgetFn& budget_fn = {});

    /// Execute routed MoE + shared expert combination for `layer` (`T` tokens, `top_k` routed experts per token).
    /// Writes `out_f32[T, n_embd] = (add_to_out ? out_f32 : 0) + routed + (shared_gate ? sigmoid(shared_gate) : 1) * shared`.
    /// When `ext_scratch` / `ext_scratch_bytes` are supplied (e.g. from Prefill's reused scratch region) and large
    /// enough, `run_moe` uses them directly without allocating extra MoE scratch VRAM.
    bool run_moe(int64_t layer, const float* x_f32, const int32_t* ids_dev, const float* weights_dev, int64_t T,
                 int64_t top_k, float* out_f32, const float* shared_f32, const float* shared_gate_f32, void* stream,
                 std::string& err, void* ext_scratch = nullptr, size_t ext_scratch_bytes = 0,
                 const int8_t* pre_xq = nullptr, const float* pre_xs = nullptr, bool pre_xq_rotated = false,
                 bool pre_xq_g256 = false, strata::kernels::iqr::MoeDeferredCombine* deferred_out = nullptr,
                 bool add_to_out = false, bool pre_xq_is_v2 = false, int pre_xq_fwht_block = 0,
                 uint64_t pre_xq_xform_id = 0, void* shared_join_stream = nullptr,
                 const uint32_t* pre_dedup_n = nullptr, const void* pre_dedup_entries = nullptr,
                 int pre_dedup_kcap = 0, DecodeStats* decode_stats = nullptr);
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
        if (!loaded_ || layer < 0 || static_cast<size_t>(layer) >= layers_.size() || T <= 0 || top_k <= 0) return false;
        const auto& lay = layers_[static_cast<size_t>(layer)];
        if (!lay.has_gpu || lay.has_cpu) return false;
        const size_t need = strata::kernels::iqr::moe_ffn_scratch_bytes(
            static_cast<int>(T), static_cast<int>(top_k), static_cast<int>(g_.n_expert), static_cast<int>(g_.n_embd),
            static_cast<int>(g_.n_ff), /*has_gate=*/true, /*bf16_io=*/false,
            strata::kernels::iqr::ActScaleMode::Group128);
        return ext_scratch_bytes >= need;
    }
    bool all_gpu_resident() const noexcept { return loaded_ && cpu_experts_ == 0; }
    /// Maximum decode window width T directly readable by GPU kernels via VRAM or single-GPU pinned host USM mapped
    /// overflow (`XESTRATA_MIX_MAPPED_OVERFLOW=0|1|8|auto`). Returns 8 when all experts reside in VRAM.
    int decode_mapped_max_t() const noexcept { return loaded_ ? (cpu_experts_ == 0 ? 8 : decode_mapped_max_t_) : 0; }
    /// True when every expert is directly readable by GPU kernels for a decode window of width `T`.
    bool decode_mapped_for_t(int64_t T) const noexcept {
        return loaded_ && (cpu_experts_ == 0 || (T >= 1 && T <= decode_mapped_max_t_));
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
        if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return false;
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
        bool has_gpu = false;
        bool has_cpu = false;
    };

    bool ensure_moe_scratch(int T, int top_k, std::string& err);
    bool ensure_cpu_out_dev(size_t elems, std::string& err);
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
