// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// include/strata/core/kv_split_decode.hpp - shared simultaneous GPU+CPU split KV decode (--kv-vram N).
//
// Keeps the trailing `kv_vram` cells in VRAM (handled by the GPU via qsa_*_attn_partial_batch with vram_only=true,
// zero PCIe KV traffic) while computing the older host-RAM cells in parallel across CPU threads directly from pinned
// KvHostPools, then merges both unnormalized online-softmax partials via qsa_attn_partial_finalize (exact log-sum-exp).
// Shared by both PlainModel (dense and sparse QSA) and generate.cpp / Verifier (Qwen3.8-Flash-Next QSA).
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

/// Resolve the CPU worker count for split KV decode from XESTRATA_KV_SPLIT_THREADS (0/unset = hardware auto).
int kv_split_cpu_threads() noexcept;

/// Shared simultaneous GPU+CPU split KV decode coordinator.
/// One instance per model/session; allocates persistent pinned host + device partial staging buffers on first use
/// and reuses them across all attention layers and decode steps.
class KvSplitDecode {
public:
    KvSplitDecode() = default;
    ~KvSplitDecode();

    KvSplitDecode(const KvSplitDecode&) = delete;
    KvSplitDecode& operator=(const KvSplitDecode&) = delete;

    /// Release all GPU/pinned staging buffers and join CPU worker threads.
    void free_all();

    /// Dense GQA decode attention split between GPU (trailing `pools.resident` cells in VRAM) and CPU parallel threads
    /// (older cells `[lo, n_kv - pools.resident)` in pinned `pools.host`), finalized via log-sum-exp on `cs`.
    /// When no query overflows `pools.resident`, falls through to `qsa_dense_attn_batch` directly with zero sync.
    bool attend_dense(const float* q_dev, const strata::kernels::QsaAttnPools& pools, const int32_t* steps_dev,
                      const int32_t* steps_host, int64_t max_cells, const strata::kernels::QsaShapes& s,
                      float* scratch_dev, float* attn_dev, int64_t n_q, int64_t window, strata::gpu::Stream cs,
                      std::string& err);

    /// Sparse QSA decode attention split between GPU (selected cells `>= n_kv - pools.resident` in VRAM) and CPU
    /// parallel threads (selected cells `< n_kv - pools.resident` in pinned `pools.host`), finalized via log-sum-exp.
    /// When no query overflows `pools.resident`, falls through to `qsa_decode_attn_batch` directly with zero sync.
    bool attend_sparse(const float* q_dev, const strata::kernels::QsaAttnPools& pools, const int32_t* ids_dev,
                       const int32_t* steps_dev, const int32_t* steps_host, int64_t cap,
                       const strata::kernels::QsaShapes& s, float* scratch_dev, float* attn_dev, int64_t n_q,
                       strata::gpu::Stream cs, std::string& err);

    /// Standalone deterministic CPU partial attention helper (exposed for direct verification/reuse).
    /// Writes unnormalized `(out_o [n_q, n_head, head_dim], out_m [n_q, n_head], out_l [n_q, n_head])`.
    void compute_cpu_partial(const float* h_q, const strata::kernels::KvHostPools& host, const int32_t* h_ids,
                             const int32_t* h_steps, int64_t cap, const strata::kernels::QsaShapes& s, int64_t n_q,
                             int64_t window, int32_t resident, bool sparse, float* out_o, float* out_m, float* out_l);

    uint64_t split_calls() const noexcept { return split_calls_; }
    uint64_t cpu_cells_total() const noexcept { return cpu_cells_total_; }

private:
    bool ensure_buffers(int64_t n_q, int64_t n_head, int64_t head_dim, int64_t cap, std::string& err);
    void ensure_workers();
    void stop_workers();
    void parallel_for(int64_t count, const std::function<void(int64_t)>& fn);

    // Persistent pinned host staging buffers
    float* h_q_ = nullptr;
    float* h_cpu_o_ = nullptr;
    float* h_cpu_m_ = nullptr;
    float* h_cpu_l_ = nullptr;
    int32_t* h_ids_ = nullptr;
    int32_t* h_steps_ = nullptr;

    // Persistent device partial buffers
    float* d_gpu_o_ = nullptr;
    float* d_gpu_m_ = nullptr;
    float* d_gpu_l_ = nullptr;
    float* d_cpu_o_ = nullptr;
    float* d_cpu_m_ = nullptr;
    float* d_cpu_l_ = nullptr;

    strata::gpu::Event* ev_q_ready_ = nullptr;
    int device_ = -1;

    int64_t cap_q_ = 0;
    int64_t cap_nh_ = 0;
    int64_t cap_hd_ = 0;
    int64_t cap_ids_ = 0;

    // Reusable chunk-partial workspace for deterministic multi-threaded reduction
    struct ChunkPartial {
        std::vector<float> o;   // [G * HD]
        std::vector<float> m;   // [G]
        std::vector<float> l;   // [G]
    };
    std::vector<ChunkPartial> chunk_ws_;

    // Lightweight persistent CPU thread pool
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int64_t)>* cur_fn_ = nullptr;
    std::atomic<int64_t> next_item_{0};
    int64_t total_items_ = 0;
    uint64_t gen_ = 0;
    int active_workers_ = 0;
    bool stop_ = false;

    uint64_t split_calls_ = 0;
    uint64_t cpu_cells_total_ = 0;
};

}  // namespace strata::core
