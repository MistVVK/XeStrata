// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// include/strata/core/elastic_kv_ssd.hpp - shared 3-tier Elastic Global KV-SSD manager (VRAM -> Host RAM -> NVMe SSD)
// for long-context global-attention layers over strata::gpu::* and relpos_sink_gqa_attn_partial/finalize.
//
// Strictly OFF by default (opt-in via XESTRATA_ELASTIC_KV_SSD=1 or XESTRATA_ELASTIC_1M=1):
//   Matches upstream's opt-in ELASTIC_1M long-context lane so baseline contexts that fit in VRAM avoid temporary
//   NVMe backing files and multi-pass online-softmax merges.
// Zero CUDA-only APIs: builds identically in free and contrib-llvm modes on Linux and Windows.
#pragma once

#include "strata/core/gpu.hpp"
#include "strata/kernels/relpos_attn.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <cstddef>
#endif

namespace strata::core {

/// Opt-in switch for the 3-tier Elastic Global KV-SSD path (OFF by default; enable via XESTRATA_ELASTIC_KV_SSD=1 or
/// XESTRATA_ELASTIC_1M=1).
bool elastic_kv_ssd_enabled() noexcept;

/// Explicit host RAM ceiling in bytes from XESTRATA_ELASTIC_RAM_CAP_MB (0 = unset).
uint64_t elastic_ram_cap_bytes() noexcept;

struct ProcMemStats {
    uint64_t vm_rss_bytes = 0;
    uint64_t vm_hwm_bytes = 0;
    uint64_t rss_anon_bytes = 0;
    uint64_t rss_file_bytes = 0;
    uint64_t rss_shmem_bytes = 0;
};

ProcMemStats query_proc_mem_stats() noexcept;

/// Available host RAM tightened by cgroup limits, CMA exclusions, and XESTRATA_ELASTIC_RAM_CAP_MB.
uint64_t elastic_avail_ram_bytes(uint64_t raw_avail) noexcept;

struct ElasticKvConfig {
    int n_visits = 0;
    std::vector<int> global_visits;   ///< visit indices participating in 3-tier global KV
    int max_slots = 1;
    int max_ctx = 4096;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int vram_fit_ctx = 0;             ///< estimated tokens per global visit that fit in free VRAM
    int kv_offload_mode = 0;          ///< 0: auto VRAM+RAM+SSD, 1: force Tier0 = 0 (RAM+SSD)
};

struct ElasticKvPlan {
    int dev_cap = 0;                  ///< Tier 0 VRAM cells per global visit [0 .. dev_cap)
    int tier1_max_ctx = 0;            ///< Tier 1 Host RAM ceiling [dev_cap .. ssd_base)
    int ssd_base = 0;                 ///< Tier 2 NVMe SSD start position (dev_cap + tier1_max_ctx)
    int num_ssd_pages = 0;            ///< ceil((max_ctx - ssd_base) / kPageTokens)
    size_t page_bytes = 0;            ///< 16 KiB-aligned bytes per (global_visit, page)
};

/// Shared 3-Tier Elastic Global KV manager:
///   - Tier 0 (VRAM):        hot prefix [0 .. dev_cap), caller-allocated device buffers
///   - Tier 1 (Host RAM):    warm window [dev_cap .. dev_cap + tier1_max_ctx), grown lazily one visit at a time
///   - Tier 2 (NVMe SSD):    cold tail [ssd_base .. max_ctx) in 16 KiB-aligned 2048-token pages with O_DIRECT
///                           (automatic buffered + POSIX_FADV_DONTNEED fallback on overlayfs) and double-buffered
///                           background async NVMe reader thread
class ElasticKvSsd {
public:
    static constexpr int kPageTokens = 2048;
    static constexpr size_t kAlignBytes = 16384u;

    ElasticKvSsd() = default;
    ~ElasticKvSsd();

    ElasticKvSsd(const ElasticKvSsd&) = delete;
    ElasticKvSsd& operator=(const ElasticKvSsd&) = delete;

    bool plan(const ElasticKvConfig& cfg, ElasticKvPlan& out, std::string& err);

    /// Bind caller-owned Tier-0 VRAM K/V buffers for each global visit (`tier0_k[gv]`, `tier0_v[gv]`,
    /// layout `[max_slots, dev_cap, n_head_kv, head_dim]` FP16; null when `dev_cap == 0`).
    void attach_tier0(const std::vector<uint16_t*>& tier0_k, const std::vector<uint16_t*>& tier0_v);

    /// Grow Tier-1 Host RAM lazily up to `tier1_max_ctx` (failing over to Tier-2 SSD if host pinning fails) and
    /// open Tier-2 NVMe backing when `needed_pos > ssd_base`. Sets `grew_tier1 = true` if Tier-1 buffers moved.
    bool ensure_cap(int needed_pos, strata::gpu::Stream cs, bool& grew_tier1, std::string& err);

    /// Store FP32 K/V `[M, n_head_kv, head_dim]` (with per-head L2 clip and V RMSNorm) across Tier 0 / 1 / 2.
    bool store_batch(int visit, const float* k_in, const float* v_in, const int32_t* d_slot_ids,
                     const int32_t* d_pos, int p_min, int p_max, int M, float qk_clip, float eps,
                     strata::gpu::Stream cs, std::string& err);

    /// Online-softmax GQA attention across Tier 0 (VRAM) -> Tier 1 (Host RAM) -> Tier 2 (double-buffered NVMe SSD).
    bool attend_batch(int visit, const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                      const float* sinks_buf, const float* gate_buf, const int32_t* d_slot_ids,
                      const int32_t* d_pos, int max_qpos, float* attn_out, int M,
                      const kernels::RelPosAttnShape& base_shape, strata::gpu::Stream cs, std::string& err);

    void reset_all();
    void reset_slot(int slot);
    void free_all();
    void print_stats() const;

    bool enabled() const noexcept { return enabled_; }
    bool ssd_open() const noexcept { return ssd_open_; }
    bool ssd_direct() const noexcept { return ssd_direct_; }
    int dev_cap() const noexcept { return dev_cap_; }
    int tier1_alloc_ctx() const noexcept { return tier1_alloc_ctx_; }
    int tier1_max_ctx() const noexcept { return tier1_max_ctx_; }
    int ssd_base() const noexcept { return ssd_base_; }
    int num_ssd_pages() const noexcept { return num_ssd_pages_; }
    int global_visit_index(int visit) const noexcept {
        return (visit >= 0 && visit < static_cast<int>(visit_to_gv_.size())) ? visit_to_gv_[static_cast<size_t>(visit)]
                                                                             : -1;
    }
    bool is_global_visit(int visit) const noexcept { return global_visit_index(visit) >= 0; }
    bool needs_eager_for_pos(int max_pos) const noexcept { return enabled_ && max_pos >= dev_cap_; }

    uint64_t bytes_read() const noexcept { return ssd_bytes_read_.load(std::memory_order_relaxed); }
    uint64_t bytes_written() const noexcept { return ssd_bytes_written_.load(std::memory_order_relaxed); }

private:
    struct PageBuf {
        void* raw = nullptr;
        uint8_t* h_base = nullptr;     ///< 16 KiB-aligned host USM base
        bool kernel_readable = false;  ///< strata::gpu::kernels_read_host(h_base)
        int cur_gv = -1;
        int cur_page = -1;
        bool dirty = false;
    };

    struct AsyncReadReq {
        bool valid = false;
        int buf_idx = 0;
        int gv = 0;
        int page = 0;
    };

    bool alloc_page_buf(PageBuf& pb);
    void free_page_buf(PageBuf& pb);
    bool ensure_dev_stage(std::string& err);
    bool ensure_decode_run_bufs(int M, std::string& err);
    bool ensure_ssd_open(std::string& err);
    void free_ssd_only();

    uint64_t page_file_offset(int gv, int page) const noexcept;
    bool pw_get(int gv, int page) const;
    void pw_set(int gv, int page);
    bool raw_write_page(int gv, int page, const uint8_t* src) noexcept;
    bool raw_read_page(int gv, int page, uint8_t* dst) noexcept;
    bool flush_write_buf(int gv, strata::gpu::Stream cs, std::string& err);
    bool bind_write_page(int gv, int pg, strata::gpu::Stream cs, std::string& err);

    void wait_buf_gpu_done(int buf_idx);
    void mark_buf_gpu_used(int buf_idx, strata::gpu::Stream cs);
    void submit_async_read(int buf_idx, int gv, int page);
    bool wait_async_read();

    bool enabled_ = false;
    bool ssd_open_ = false;
    bool ssd_direct_ = false;
    int n_visits_ = 0;
    int n_gv_ = 0;
    int max_slots_ = 1;
    int max_ctx_ = 0;
    int n_head_ = 0;
    int n_head_kv_ = 0;
    int head_dim_ = 0;

    int dev_cap_ = 0;
    int tier1_max_ctx_ = 0;
    int tier1_alloc_ctx_ = 0;
    int ssd_base_ = 0;
    int num_ssd_pages_ = 0;
    int alloc_ctx_ = 0;

    std::vector<int> gv_to_visit_;
    std::vector<int> visit_to_gv_;

    size_t k_bytes_page_ = 0;
    size_t page_bytes_ = 0;

    // Tier 0 (caller-owned VRAM)
    std::vector<uint16_t*> tier0_k_;
    std::vector<uint16_t*> tier0_v_;

    // Tier 1 (lazy host USM, one allocation per global visit)
    std::vector<uint16_t*> tier1_k_;
    std::vector<uint16_t*> tier1_v_;
    bool tier1_kernel_readable_ = false;

    // Reusable VRAM staging page for backends where !strata::gpu::kernels_read_host
    uint16_t* dev_stage_k_ = nullptr;
    uint16_t* dev_stage_v_ = nullptr;

    // Online-softmax running accumulators in VRAM
    float* d_run_m_ = nullptr;
    float* d_run_l_ = nullptr;
    float* d_run_o_ = nullptr;
    int run_cap_M_ = 0;

    // Tier 2 NVMe backing file & double-buffered staging
    std::string ssd_path_;
#if defined(_WIN32)
    void* h_file_ = nullptr;   // HANDLE (INVALID_HANDLE_VALUE stored as nullptr when closed)
#else
    int fd_ = -1;
    // Aligned anonymous RAM bounce pages allocated only when O_DIRECT rejects direct I/O on driver-mapped host USM
    // (e.g. Level Zero VM_PFNMAP pages returning EFAULT on FOLL_PIN), preserving true O_DIRECT without page-cache bloat.
    uint8_t* write_bounce_ = nullptr;
    uint8_t* read_bounce_ = nullptr;
#endif
    std::vector<PageBuf> write_buf_;
    PageBuf read_buf_[2]{};
    strata::gpu::Event* ev_read_done_[2] = {nullptr, nullptr};
    bool read_ev_pending_[2] = {false, false};

    std::vector<uint8_t> page_written_;
    mutable std::mutex pw_mu_;
    std::vector<int> slot_max_pos_;

    std::atomic<uint64_t> ssd_bytes_read_{0};
    std::atomic<uint64_t> ssd_bytes_written_{0};
    std::atomic<uint64_t> ssd_pages_read_{0};
    std::atomic<uint64_t> ssd_pages_written_{0};

    std::thread io_thr_;
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    bool io_stop_ = false;
    bool io_busy_ = false;
    bool io_ok_ = true;
    AsyncReadReq io_req_{};
};

}  // namespace strata::core
