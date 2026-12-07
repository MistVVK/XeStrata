// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/mix_loader.hpp - MIX1 v1 container loader and heterogeneous-form MoE runner for qwen4exp.
#pragma once

#include "strata/core/layout.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/iqr_moe.hpp"
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <deque>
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

    /// Open a MIX1 v1 file, validate geometry/PLE constants, upload protected plain weights, quantized dense/embed/head
    /// weights, and profile-prioritized MoE experts (GPU VRAM chunked by `max_alloc_bytes()`, with automatic CPU RAM
    /// overflow). `head` is optional; when non-null it is loaded with the IQR output head.
    bool open_and_load(const std::string& path, WeightTable& wt, NativeHead* head, ModelGeometry& g,
                       strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, uint64_t vram_budget_bytes,
                       std::string& err);

    /// Execute routed MoE + shared expert combination for `layer` (`T` tokens, `top_k` routed experts per token).
    /// Writes `out_f32[T, n_embd] = routed + (shared_gate ? sigmoid(shared_gate) : 1) * shared`.
    bool run_moe(int64_t layer, const float* x_f32, const int32_t* ids_dev, const float* weights_dev, int64_t T,
                 int64_t top_k, float* out_f32, const float* shared_f32, const float* shared_gate_f32, void* stream,
                 std::string& err);
    /// Pre-allocate MoE scratch for up to `(max_t, top_k)` so resident SYCL graph capture performs zero allocations.
    bool reserve_moe_scratch(int max_t, int top_k, std::string& err);
    void release_all() noexcept;

    bool loaded() const noexcept { return loaded_; }
    bool all_gpu_resident() const noexcept { return loaded_ && cpu_experts_ == 0; }
    const ModelGeometry& geometry() const noexcept { return g_; }
    int64_t vocab_size() const noexcept { return n_vocab_; }
    uint64_t plain_vram_bytes() const noexcept { return plain_bytes_; }
    uint64_t dense_vram_bytes() const noexcept { return dense_bytes_; }
    uint64_t moe_vram_bytes() const noexcept { return moe_vram_bytes_; }
    uint64_t moe_cpu_bytes() const noexcept { return moe_cpu_bytes_; }
    uint64_t total_vram_bytes() const noexcept { return plain_bytes_ + dense_bytes_ + moe_vram_bytes_; }
    size_t gpu_expert_count() const noexcept { return gpu_experts_; }
    size_t cpu_expert_count() const noexcept { return cpu_experts_; }
    size_t total_expert_count() const noexcept { return gpu_experts_ + cpu_experts_; }
    bool layer_has_cpu_overflow(int64_t layer) const noexcept {
        return layer >= 0 && static_cast<size_t>(layer) < layers_.size() && layers_[static_cast<size_t>(layer)].has_cpu;
    }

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

    bool loaded_ = false;
    ModelGeometry g_{};
    int64_t n_vocab_ = 0;

    void* plain_arena_ = nullptr;
    void* hc_plain_arena_ = nullptr;
    std::unique_ptr<NativeDense> hc_dense_;
    uint64_t plain_bytes_ = 0;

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
    float* d_cpu_out_ = nullptr;
    size_t d_cpu_out_elems_ = 0;

    std::vector<int32_t> h_ids_;
    std::vector<float> h_w_;
    std::vector<float> h_x_;
    std::vector<float> h_shared_;
    std::vector<float> h_shared_gate_;
    std::vector<float> h_cpu_out_;
};

}  // namespace strata::core
