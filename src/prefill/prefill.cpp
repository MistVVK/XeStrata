// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 Edge0
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// XeStrata adapted Edge0's latent prefill path for its grouped native and MMQ kernels.
// src/prefill/prefill.cpp - see include/strata/prefill/prefill.hpp.
#include "strata/prefill/prefill.hpp"
#include "gdn_chunk.hpp"
#include "kv_stage_prefetch.hpp"
#include "strata/prefill/act_contract.hpp"
#include "strata/core/auto_pick.hpp"
#include "strata/core/conversation_arena.hpp"
#include "strata/core/expert_tier.hpp"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/device.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/mix_loader.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/peer_link.hpp"
#include "strata/core/stage_handoff.hpp"
#include "strata/core/twindex.hpp"
#include "strata/core/stream_watch.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/timed_choice.hpp"
#include "strata/core/tune_cache.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/core/vram_profile.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/platform/direct_file.hpp"

#include "strata/core/layout.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/nvfp4.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/canon_expert.hpp"
#include "strata/kernels/cpu/pinned_copy.hpp"
#include "strata/core/latent.hpp"
#include "strata/core/latent_share.hpp"
#include "strata/kernels/latent.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/flash_loop_adapter.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/kv_i4r.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/twindex_capture.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/core/graph.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/moe_route.hpp"
#include "strata/kernels/exact.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/kva.hpp"   // STRATA_KVA: the approximate late-layer prompt read (opt-in)
#include "strata/prefill/timer_marks.hpp"   // upstream 4006: a mark that repeats its phase is not recorded

#include "strata/core/gpu.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::prefill {

int64_t dynamic_chunk_cap(int ordinal) {
    if (strata::env_auto("DYNAMIC_CHUNK") == 0) return 0;
    const int dev = ordinal >= 0 ? ordinal : core::current_device();
    const auto b = core::PrefillVramBudget::for_device(dev).snapshot();
    if (b.total_eff == 0 || b.max_alloc_eff == 0) return 0;
    const auto cu = core::Runtime::at(dev).device().get_info<sycl::info::device::max_compute_units>();
    if (cu == 0) return 0;
    // Heuristic, not a timing probe: keep enough rows to fill the GPU, but limit the scratch working set on
    // low-memory devices. The arena's model-specific actual byte sizing remains the hard bound.
    constexpr uint64_t GiB = 1ull << 30;
    const uint64_t memory_rows = std::min(b.total_eff / (4 * GiB), b.max_alloc_eff / GiB) * 1024;
    const uint64_t compute_rows = (uint64_t) cu * 64;
    const auto rows = std::clamp<uint64_t>(std::min(memory_rows, compute_rows), 1024, 8192);
    return static_cast<int64_t>(std::bit_floor(rows));
}

PromptChunkPlan plan_prompt_chunks(int64_t n, int64_t pos, int64_t capacity, int64_t soft_cap, int64_t stream_floor) {
    (void) pos;
    (void) soft_cap;
    PromptChunkPlan p{n, capacity};
    // The B5 Graph owns the shape and padding of short requests. Do not cut them here.
    if (capacity <= 0 || n <= 128) return p;
    // Never shrink p.cap below the arena's already-allocated capacity: forcing extra chunks multiplies weight-read
    // and dequant bandwidth across every layer (measured +41.8% slower at 16K on RX 9060 XT when cu*64 capped 4096
    // to 1024/2048). Only equalize remainders across the minimum chunk count ceil(n / capacity) to avoid tiny tails.
    if (n <= p.cap) return p;
    const int64_t chunks = 1 + (n - 1) / p.cap;
    const int64_t rows = n / chunks;
    if (p.cap >= stream_floor && rows < stream_floor) return p;
    p.even_rows = rows;
    p.larger_prefix = (n % chunks) * (rows + 1);
    return p;
}

namespace {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
constexpr int64_t HC = 4, kModelK = 10;
int64_t g_prefill_k = 0;   // Prefill::set_moe_top_k: 0 follows SessionState::k
// plan v0.3 P6: staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) strata::kernels::cpu::expert_layout().max_blob; }
constexpr int STAGE = 8;           // host->device expert staging ring (chunks below STREAM_ALL_MIN)
// Step 3: from this chunk size on, every non-resident expert of every layer streams in a fixed order through a
// RING_MAX-slot ring (nearly all 512 are routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 1024;          // the arrays; the ring itself is ring_slots()
// STRATA_TEST_PAGEABLE=1 (upstream cfe09ab5) makes every pinned host allocation with a pageable fallback in
// Prefill::init fail, so the fallbacks (what a container's memlock limit forces) run on a PC that can pin - for ASan /
// MALLOC_CHECK_=3 runs.
// #1454 (upstream 199fd1d5, 55dee8ed): `bo` shares `emb`'s storage (carve), which frees T * N floats per chunk.  The
// planner keeps counting them by default, so the auto chunk and the borrowed cache slots (and with them the prompt
// path's bits) stay as before; STRATA_EMB_REUSE_ACCOUNT=1 lets it use the saved bytes: a larger chunk or more borrowed
// slots where VRAM is the limit (upstream, RTX 3060, IQ3_XXS: chunk 6400 -> 6656, prompt +3.9%).
inline bool emb_reuse_account() {
    static const bool on = [] { const char* v = strata::env_get("EMB_REUSE_ACCOUNT"); return v != nullptr && v[0] == '1'; }();
    return on;
}
inline bool force_pageable() {
    static const bool v = [] { const char* e = strata::env_get("TEST_PAGEABLE"); return e != nullptr && e[0] == '1'; }();
    return v;
}
// STRATA_PLE_COMPACT (upstream 17b08c963): the prompt chunk's PLE rows go up raw and are dequantized on the device
// (IQ4_NL tables held in memory); the same floats as the host dequant, 7x fewer bytes over the host link.
// STRATA_PLE_COPY_STREAM (upstream d6428bf29): the raw rows go up on a stream of their own instead of the compute
// stream, which otherwise idles for the copy; the same bytes and kernels.
// 0/1 forces each; unset/auto times the first chunk's landing both ways at the first init (ple_landing_probe).
int ple_compact_pick = -1;       // -1: not decided, 0/1: off/on
int ple_copy_stream_pick = -1;
inline bool ple_compact_on() { return ple_compact_pick == 1; }
inline bool ple_copy_stream_on() { return ple_compact_pick == 1 && ple_copy_stream_pick == 1; }
// E4 / E5 diagnostic bypass toggles (default ON; =0 falls back to baseline for Leave-One-Out A/B).
inline bool hc_prefill_fuse_enabled() noexcept {
    static const bool on = strata::env_auto("HC_PREFILL_FUSE") != 0;
    return on;
}
inline bool expert_stream_overlap_enabled() noexcept {
    static const bool on = strata::env_auto("EXPERT_STREAM_OVERLAP") != 0;
    return on;
}
// E5 / W0-3: separate copy stream is disabled on UMA (shared DRAM) and Level Zero v1 (event wait hang).
inline bool ple_async_copy_safe(int dev) {
    const sycl::device& d = core::Runtime::at(dev).device();
    if (core::integrated_gpu(d)) return false;
    if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (v2 != nullptr && std::strcmp(v2, "0") == 0) return false;
    }
    return true;
}
// A host table the GPU reads or writes every layer (the routing ids, the row maps, the group bounds): USM host
// memory that a kernel reads and writes in place (to_device / from_device: copy_i32_from_mapped), so these small copies
// never queue behind the streamed experts on the copy engine (upstream 1b3bb8f8).  A copy from or to pageable memory
// went through that engine: on the RTX 4070 the GPU waited 1.25 s of a 4K prompt at the routing syncs.  The host
// rewrites a table only after the next layer's sync, when the kernel that read it is done.  Pageable, with copies, when
// the allocation fails or STRATA_TEST_PAGEABLE=1.  resize keeps no contents.
template <class T> class HostVec {
public:
    HostVec() = default;
    HostVec(const HostVec&) = delete;
    HostVec& operator=(const HostVec&) = delete;
    ~HostVec() { release(); }
    void resize(size_t n) {
        if (n > cap_) {
            release();
            if (!force_pageable() && strata::gpu::alloc_host(&pinned_, n * sizeof(T))) cap_ = n;
            else { pinned_ = nullptr; fallback_.resize(n); cap_ = n; }
        }
        n_ = n;
    }
    T* data() { return pinned_ != nullptr ? pinned_ : fallback_.data(); }
    size_t size() const { return n_; }
    T& operator[](size_t i) { return data()[i]; }
    void from_device(const T* src, strata::gpu::Stream s) {   // the first size() values, queued on `s`
        if (pinned_ != nullptr) strata::kernels::copy_i32_from_mapped(pinned_, src, (int64_t) n_, s);
        else strata::gpu::copy_async(fallback_.data(), src, n_ * sizeof(T), s);
    }
    void to_device(T* dst, strata::gpu::Stream s) {
        if (pinned_ != nullptr) strata::kernels::copy_i32_from_mapped(dst, pinned_, (int64_t) n_, s);
        else strata::gpu::copy_async(dst, fallback_.data(), n_ * sizeof(T), s);
    }
private:
    static_assert(sizeof(T) == 4, "copied as int32");
    void release() {
        if (pinned_ != nullptr) strata::gpu::free(pinned_);
        pinned_ = nullptr;
        fallback_.clear();
        cap_ = n_ = 0;
    }
    T* pinned_ = nullptr;
    std::vector<T> fallback_;
    size_t cap_ = 0, n_ = 0;
};

// The staged walk lets the CPU pool share missed experts up to 3072 rows.  Keep the existing
// threshold until the staged walk has been measured against streaming on the target device.
inline double cpu_share_env();
// set_cpu_share_rule (share_rules::link_rule): on a slow link the staged walk with the share pays up to a longer chunk,
// with wider experts on the CPU
int64_t g_share_limit = 0;   // 0: the plain 3,072
int g_share_nt = 0;          // 0: the pool's MAXT
inline int64_t stream_all_min() {
    const int mode = strata::core::cpu_share_staged_3k_mode();
    const int64_t base = cpu_share_env() != 0.0 && mode != 0 ? std::max<int64_t>(3073, g_share_limit + 1) : 2048;
    // Short-turn lazy prestage (<3072 rows by default, XESTRATA_LAZY_PRESTAGE_MAX_ROWS): keep turns under the
    // threshold on the routed-only staged path so unrouted experts are never eagerly expanded/streamed.
    const int64_t lazy_min = strata::core::lazy_prestage_max_rows();
    return lazy_min > 0 ? std::max(base, lazy_min) : base;
}
// the most rows one expert may route and still be the CPU share's (a wider one runs as jobs of MAXT rows)
inline int64_t share_nt() { return std::max<int64_t>(strata::kernels::cpu::MAXT, g_share_nt); }
// XESTRATA_PREFILL_EQUAL (upstream 7104c8b8e, 51e5e7adc, idea own-prompt-plan): a prompt longer than its chunk is read
// in n = ceil(tokens / chunk) chunks of equal size (the first n - 1 of ceil(tokens / n) tokens) instead of full chunks
// and a remainder (20,931 tokens at 10,240: 3 x 6,977, not 10,240 + 10,240 + 451): the same number of chunks, and no
// short last chunk under the stream floor, whose staged walk costs close to a full pass where most experts stream.
// Upstream measured 0.923-1.001 of the time at 14,000-32,000 tokens (RTX 5070 12 GB); a chunk more than needed was
// slower, so the count stays.  Only on one GPU (a layer split's stages and a helper GPU keep the cut: evening out a
// short tail added a full pass there, two RTX 4090: 25% slower), and only where the equal chunk is at or above the
// stream floor.  Opt-in here (1; unset and 0: full chunks and a remainder): this path's short tail is staged with the
// CPU share, cheaper than the full pass the equal cut gives it.  Measured 2026-11-23, Qwen3.8-Flash-Next IQ3_XXS, 3
// alternating rounds: RTX 4070, 16,999 tokens in 2 chunks 17,947 ms cut as today against 18,983 ms equal (+5.8%; the
// tail of 615 tokens took 1,371 experts on the CPU); B70, 33,500 tokens 16,679 against 16,652 ms (equal).  The cut
// changes the answer's bits (the chunks' rows differ), so neither A/B kept the same greedy text.
inline int64_t equal_step(int64_t n, int64_t cap, bool one_gpu) {
    static const core::Pick pick = core::pick_from_env("PREFILL_EQUAL");
    if (pick != core::Pick::On || !one_gpu || cap <= 0 || n <= cap) return cap;
    const int64_t c = (n + cap - 1) / cap, step = (n + c - 1) / c;
    return step >= stream_all_min() ? step : cap;
}
// STRATA_PREFILL_CPU_SHARE (set_cpu_pool, upstream 978d3558, opt-in there): a chunk below STREAM_ALL_MIN hands the
// decode CPU pool - idle while a prompt is read - the non-resident experts few of its tokens route to, instead of
// streaming them.  `auto` (the default here): the share measured (each layer's CPU time per expert and the GPU's per
// streamed expert, events around its expert work read after the next layer's routing sync, as running means): the
// next layers hand the CPU g / (c + g), where both sides end together, so a GPU that streams faster than the CPU
// computes gives it little.  x: a fixed x.  0: every expert on the GPU.  The CPU rounds differently from the GPU, so
// an answer can differ slightly from the GPU-only one.  The measured share also moves from run to run (the B70,
// 2026-11-13: 0.53 to 0.83 over five runs, and five greedy 256-token runs of one prompt gave five answers), so a run
// whose answer must not move needs a fixed share: setup's warm-up measures it once per PC and model with `auto` and
// writes the value into the run config (--prefill-cpu-share), and 0 is the GPU-only answer every time.  A share fixed
// where the cache's tier does not move keeps a reply too (the RTX 4070's 0.84: 8 runs alike; its 0.5 moved in 3 runs
// of 2 answers).
double g_cpu_share_fixed = -1.0;   // set_cpu_share: -1 measured
inline double cpu_share_env() {   // -1: measured
    static const double v = [] {
        const char* e = strata::env_get("PREFILL_CPU_SHARE");
        if (e == nullptr) return g_cpu_share_fixed;
        if (std::strcmp(e, "auto") == 0) return -1.0;
        return std::clamp(std::strtod(e, nullptr), 0.0, 1.0);
    }();
    return v;
}
inline bool cpu_share_on() { return cpu_share_env() != 0.0; }
// XESTRATA_PREFILL_CPU_SHARE_BATCH: a batch slot is decoding beside this read (Prefill::set_share_blocked): the pool
// is its windows'
std::atomic<bool> g_share_blocked{false};
double g_pinned_share = 1.0;
int g_ring_override = 0;
// The streamed ring: 384 slots when (nearly) every streamed expert is DMA'd from pinned RAM - measured on Q2_0,
// 8192-token chunks: 96 slots 1153 tok/s, 384 1294 (the next layer's experts arrive during its attention half) -
// and 96 when a large share goes through host copies (IQ3_S on 64 GB, a third unpinned: 96 slots 1216, 256 1070 -
// the host copies are the limit and the bigger ring only takes cache slots).  STRATA_PREFILL_RING overrides.
// On a card with little memory the ring takes at most an eighth of it (384 of IQ3_S's 2.7 MB blobs is 1 GiB, 3% of
// a 32 GB card), so the prompt path's buffers do not crowd out the chunk.  From 8192-token chunks on, up to 512 as
// long as the ring stays within kRingBigBytes (RTX 4070, IQ2_XS's 1.5 MB blobs, a 32K prompt in 8192-token chunks: 384
// slots 1296 tok/s, 512 1364, 768 1376; IQ3_XXS's 2.3 MB blobs, 64K: 384 1043, 512 1034, the ring's slots taken from
// the cache's resident experts).
constexpr uint64_t kRingBigBytes = 800ull << 20;
// XESTRATA_PREFILL_RING_DEPTH (upstream a1e6ef324): the pinned read's ring is 192 slots, not 384, below 8192-token
// chunks - a short chunk's attention half is short and the deeper ring's staging only waits longer.  Measured on the
// RTX 4070 at a 4K prompt: +1.2% and then +1.6% with 192, the B70 the same; a 32K prompt in one 16384-token chunk
// loses 12.5% with it, so the chunk's size decides.  Upstream's boundary is 12K-token chunks; this path's big-ring
// rule starts at 8192-token chunks and measured better there (384 slots 1296 tok/s, 512 1364 at 8192-token chunks),
// so the shallow ring stops at it.  auto (unset): the chunk's size; 0: 384 everywhere; 1: 192 everywhere.
// STRATA_PREFILL_RING's exact count still wins over all three (the A/B's switch).
constexpr int64_t kRingShallowT = 8192;
inline core::Pick ring_depth_pick() {
    static const core::Pick v = core::pick_from_env("PREFILL_RING_DEPTH");
    return v;
}
inline int ring_slots(size_t T) {
    const char* v = strata::env_get("PREFILL_RING");
    const uint64_t blob_b = (uint64_t) std::max<int64_t>(MAXBLOB(), 1);
    const int big_ring = (int) std::clamp<uint64_t>(kRingBigBytes / blob_b, 384, 512);
    const core::Pick depth = ring_depth_pick();
    const bool shallow = depth == core::Pick::On || (depth == core::Pick::Auto && (int64_t) T < kRingShallowT);
    const int pinned = shallow ? 192 : (int64_t) T >= 8192 ? big_ring : 384;
    int r = v ? (int) std::strtol(v, nullptr, 10)
              : (g_ring_override > 0 ? g_ring_override : g_pinned_share >= 0.9 ? pinned : 96);
    if (!v) {
        static strata::core::PerDevice<uint64_t> per_device;   // the current device's memory, read once for each GPU
        const int dev = strata::core::current_device();
        const uint64_t mem = per_device.get(strata::core::Runtime::at(dev).device(),
                                            [dev] { return strata::core::device_info(dev).total_bytes; });
        const uint64_t blob = (uint64_t) std::max<int64_t>(MAXBLOB(), 1);
        r = (int) std::min<uint64_t>((uint64_t) r, mem / 8 / blob);
    }
    const int big = std::clamp<int>(r, 16, RING_MAX);
    return (int64_t) T >= stream_all_min() ? big : STAGE;
}
// The BF16-weight projections (hyper-connection, SSM alpha/beta, indexer, router, shared gate, PLE key/value) take
// BF16 activations here and FP32 ones in decode.  STRATA_PREFILL_BF16X2 adds each activation's BF16 remainder as a
// second GEMM (Y = W.hi + W.lo, ~16 mantissa bits; upstream 61638c1, 4e0592b): a router that picks its top 10 from
// the x decode would.  2 = all but the hyper-connection's; 1 = the hyper-connection's too (its activations are 10240
// wide and its up projection writes as much: slower); 0 (the default: it changes the prompt path's numbers) = off.
inline int bf16x2_mode() {
    static const int v = [] {
        const char* e = strata::env_get("PREFILL_BF16X2");
        return e != nullptr ? (int) std::strtol(e, nullptr, 10) : 0;
    }();
    return v;
}
inline bool bf16x2() { return bf16x2_mode() != 0; }
inline bool bf16x2_hc() { return bf16x2_mode() == 1; }
// A small card's prompt chunk is what its buffers leave room for, and every chunk streams the experts again (an
// 8 GB RTX 4070 at a 64K prompt: 2048-token chunks, 291 tok/s against 1,066 with 12 GB).  Two places the buffers
// overlap: the hyper-connection block's rows (xn16, lo, lo16, gated: written and read before a half's GDN, QSA or MoE
// work starts, and xn16 again after it ends) live in the region that work uses (STRATA_PREFILL_HC_IN_REGION=0: their
// own place); the FP16 experts' input rows (Xs) live in the upper half of their down outputs' rows (Dm), each group's
// down written after its gate/up read them, the rows in ascending order (STRATA_PREFILL_XS_IN_DM=0: their own place).
inline bool env_off(const char* name) {
    const char* v = strata::env_get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) == 0;
}
inline bool env_on(const char* name) {
    const char* v = strata::env_get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) != 0;
}
inline bool hc_in_region() { static const bool v = !env_off("PREFILL_HC_IN_REGION"); return v; }
inline bool xs_in_dm() { static const bool v = !env_off("PREFILL_XS_IN_DM"); return v; }
// Experts dequantized (FP16) before one grouped product: G of them take G x 9.4 MiB (--prefill-experts)
int g_expert_group = 16;
inline int64_t gu_elems_of(const core::ModelGeometry& g) { return 2 * g.n_ff * g.n_embd; }
inline int64_t d_elems_of(const core::ModelGeometry& g) { return g.n_embd * g.n_ff; }

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// upstream 4084979c: XESTRATA_PF_ALLOC_TRACE=1 (diagnostic, no behaviour change): the free-memory figure around the
// prompt path's allocations, against what the code asked for, to see what `bytes_needed` does not count.
inline bool pf_alloc_trace() {
    static const bool on = [] { const char* e = strata::env_get("PF_ALLOC_TRACE"); return e != nullptr && e[0] == '1'; }();
    return on;
}
inline int64_t pf_free_mib() {
    size_t f = 0, t = 0;
    return strata::gpu::mem_info(&f, &t) ? (int64_t) (f >> 20) : -1;
}
inline void pf_mark(const char* what, int64_t& last, uint64_t asked_bytes = 0) {
    if (!pf_alloc_trace()) return;
    const int64_t now = pf_free_mib();
    if (now < 0) return;
    std::fprintf(stderr, "prefill alloc trace: %-44s free %7lld MiB, dropped %7lld MiB, asked %7lld MiB\n", what,
                 (long long) now, (long long) (last - now), (long long) (asked_bytes >> 20));
    last = now;
}

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
struct Alloc {
    uint64_t tr_asked = 0, tr_n = 0;   ///< XESTRATA_PF_ALLOC_TRACE: the device takes' sizes, and how far the free figure fell over them
    int64_t tr_drop = 0;
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    uint64_t failed_bytes = 0;          ///< the take that could not be allocated; the failure message names it
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 255) & ~255ull;
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; failed_bytes = bytes; return nullptr; }
            T* p = reinterpret_cast<T*>(base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        const int64_t tr0 = pf_alloc_trace() ? pf_free_mib() : 0;
        if (!strata::gpu::alloc_device(&p, bytes)) { ok = false; failed_bytes = bytes; return nullptr; }
        if (pf_alloc_trace()) {
            const int64_t tr1 = pf_free_mib();
            if (tr0 >= 0 && tr1 >= 0) tr_drop += tr0 - tr1;
            tr_asked += bytes;
            ++tr_n;
        }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

// upstream 4a9b9041 (#796): what a failed carve had and wanted, for the "do not fit" error
std::string fit_failure(const Alloc& o) {
    size_t fb = 0, tb = 0;
    const bool known = strata::gpu::mem_info(&fb, &tb);
    return " (" + (known ? std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; "
                         : std::string()) +
           std::to_string(o.used >> 20) + " MiB taken, the failing buffer wanted " + std::to_string(o.failed_bytes >> 20) +
           " MiB)";
}

}  // namespace

void set_cpu_share(double share) { g_cpu_share_fixed = share < 0.0 ? -1.0 : std::min(share, 1.0); }
double cpu_share_setting() { return cpu_share_env(); }
void set_cpu_share_rule(int64_t limit, int nt) {
    g_share_limit = limit;
    g_share_nt = nt;
}

// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
bool stager_sleep() {
    static const bool on = [] {
        const char* v = strata::env_get("STAGER_SLEEP");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // `from` set: a transient source (the GGUF read in place) copies the blob of (l, e) itself (copy_blob), since its
    // blob() pointers do not outlast a chunk's queue
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::atomic<bool> failed{false};
    uint8_t* slab_raw = nullptr;                    // single contiguous 64B-aligned pinned slab when granted
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<strata::gpu::Event*> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    // layer-major prefill: a job the routing turned out not to need (`skip`) is not read once nobody has claimed it
    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        const char* ring_env = strata::env_get("STAGER_RING");
        const bool adaptive_deep = (ring_env == nullptr && expert_stream_overlap_enabled() && !force_pageable());
        if (ring_env != nullptr) {
            kRing = (int) std::clamp<long>(std::strtol(ring_env, nullptr, 10), 2, 256);
        } else if (adaptive_deep) {
            // E5: deeper host pinned staging ring ahead of DMA (up to 48 slots, capped cleanly at >=16 pinned slots
            // if pinned RAM runs short so we never spill into slow pageable bounce buffers).
            kRing = 48;
        }
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        bool single_slab = false;
        if (!force_pageable() && blob_bytes > 0 && kRing > 0) {
            const size_t stride = (blob_bytes + 63u) & ~size_t{63};
            if (stride <= (std::numeric_limits<size_t>::max() - 64u) / (size_t) kRing) {
                if (strata::gpu::alloc_host((void**) &slab_raw, (size_t) kRing * stride + 64u)) {
                    uint8_t* aligned = reinterpret_cast<uint8_t*>(
                        (reinterpret_cast<uintptr_t>(slab_raw) + 63u) & ~uintptr_t{63});
                    for (int i = 0; i < kRing; ++i) {
                        buf[(size_t) i] = aligned + (size_t) i * stride;
                        pinned[(size_t) i] = 1;
                    }
                    single_slab = true;
                }
            }
        }
        if (single_slab) {
            for (int i = 0; i < kRing; ++i)
                if (!strata::gpu::event_create(&dma_done[(size_t) i])) return false;
        } else {
            for (int i = 0; i < kRing; ++i) {
                pinned[(size_t) i] = (char) (!force_pageable() && strata::gpu::alloc_host((void**) &buf[(size_t) i], blob_bytes));
                if (!pinned[(size_t) i]) {
                    if (adaptive_deep && i >= 16) {
                        kRing = i;
                        buf.resize((size_t) kRing);
                        pinned.resize((size_t) kRing);
                        dma_done.resize((size_t) kRing);
                        pageable.resize((size_t) kRing);
                        break;
                    }
                    pageable[(size_t) i].resize(blob_bytes);
                    buf[(size_t) i] = pageable[(size_t) i].data();
                }
                if (!strata::gpu::event_create(&dma_done[(size_t) i])) return false;
            }
        }
        std::fprintf(stderr, "prefill: stager: pinned %d of %d buffers%s, %d threads, ring %d\n",
                     (int) std::count(pinned.begin(), pinned.end(), (char) 1), kRing,
                     single_slab ? " (single slab)" : "", nthreads, kRing);
        device = strata::core::current_device();
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this] {
                // The host thread is pinned to one logical CPU; widen first so copy threads never inherit that single
                // CPU when --aux-cpus is off (and so aux_cpus::restore() puts back the wide mask).
                strata::aux_cpus::leave_host_cpu(false);
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                static const bool keep = [] { const char* v = strata::env_get("AUX_STAGER"); return v != nullptr && std::strtol(v, nullptr, 10) == 0; }();
                if (keep) strata::aux_cpus::note_owned_thread();
                else strata::aux_cpus::pin_current_thread();
                work();
            });
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (int i = 0; i < kRing; ++i)
            if (dma_done[(size_t) i]) strata::gpu::event_destroy(dma_done[(size_t) i]);
        if (slab_raw != nullptr) {
            strata::gpu::free(slab_raw);
        } else {
            for (int i = 0; i < kRing; ++i)
                if (buf[(size_t) i] && pinned[(size_t) i]) strata::gpu::free(buf[(size_t) i]);
        }
    }
    void work() {
        const strata::core::OnDevice on_device(device);   // the stage's GPU, on this worker thread too
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing)   // job j - kRing's DMA from this buffer is queued: sleep until it is (upstream #1057:
                                  // with --mmap-experts the 32 spinning stagers starved the launching thread)
                    for (int v = issued.load(std::memory_order_acquire); v <= j - kRing;
                         v = issued.load(std::memory_order_acquire)) {
                        if (stager_sleep()) issued.wait(v, std::memory_order_acquire);   // STRATA_STAGER_SLEEP=0: spin
                        else std::this_thread::yield();
                    }
                // ...and its own copy into the buffer is done: `issued` is a watermark, so a job nobody waits for (the
                // layer-major prefetch reads experts the routing may skip) can be passed while its thread still writes
                // the buffer this job is about to fill (upstream fca1936c2)
                if (j >= kRing)
                    while (!ready[(size_t) (j - kRing)].load(std::memory_order_acquire)) {
                        if (stager_sleep() && expert_stream_overlap_enabled())
                            ready[(size_t) (j - kRing)].wait(0, std::memory_order_acquire);
                        else
                            std::this_thread::yield();
                    }
                // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped
                if (strata::gpu::event_recorded(dma_done[b])) strata::gpu::event_sync(dma_done[b]);
                const Job& jb = jobs[(size_t) j];
                if (skipped[(size_t) j].load(std::memory_order_acquire)) {
                    // nothing will read it: no copy
                } else if (jb.from != nullptr) {
                    if (!jb.from->copy_blob(jb.l, jb.e, buf[b])) failed.store(true, std::memory_order_release);
                } else {
                    strata::kernels::cpu::copy_to_pinned(buf[(size_t) b], jb.src, jb.bytes, pinned[(size_t) b] != 0);
                }
                ready[(size_t) j].store(1, std::memory_order_release);
                if (expert_stream_overlap_enabled()) ready[(size_t) j].notify_all();
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
            skipped.reset(new std::atomic<char>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ready[i].store(0, std::memory_order_relaxed);
            skipped[i].store(0, std::memory_order_relaxed);
        }
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
    /// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
    void skip(int j) { skipped[(size_t) j].store(1, std::memory_order_release); }
    /// Layer-major prefill, before wait(j): the launching thread stages its jobs in increasing order, so a job below j it
    /// has not issued was skipped and never gets a DMA - the watermark moves to j.  A skipped job is never issued, so
    /// without this a routed job after about a ring's depth of skipped ones waits for `issued` forever.
    void pass(int j) {
        if (issued.load(std::memory_order_relaxed) < j) {
            issued.store(j, std::memory_order_release);
            issued.notify_all();
        }
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) {
            if (stager_sleep() && expert_stream_overlap_enabled())
                ready[(size_t) j].wait(0, std::memory_order_acquire);
            else
                std::this_thread::yield();
        }
        return buf[j % kRing];   // a failed copy_blob leaves `failed` set: the chunk ends in an error
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    void issued_one(int j, strata::gpu::Stream copy) {
        strata::gpu::event_record(dma_done[j % kRing], copy);
        issued.store(j + 1, std::memory_order_release);
        issued.notify_all();
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        // Acquire the last claim, including the worker's active increment before that claim.
        head.exchange((uint64_t) gen << 32, std::memory_order_acq_rel);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
        issued.notify_all();
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// #1712 (upstream b97a36a4): a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned
// buffer.  A copy from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one
// was seen to read stale step records that way.  The event holds the next upload back until the last one has left the
// buffer.  No pinned RAM (or a table larger than the buffer): the copy is made from the caller's memory and the stream
// is waited for, so the source is free to change on return all the same (upstream #1996: a pageable source the caller
// changed before the copy read it faulted a 4-hour load on 2x RX 7900 XTX).
struct PinnedUpload {
    int32_t* p = nullptr;
    size_t n = 0;
    strata::gpu::Event* ev = nullptr;
    void init(size_t count) {   // at least `count` ints; a larger count takes a larger buffer once the last copy is out
        if (force_pageable() || (p && count <= n)) return;
        if (p) {
            if (strata::gpu::event_recorded(ev) && !strata::gpu::event_sync(ev)) return;   // keep the old buffer: begin() then falls back
            release();
        }
        if (!strata::gpu::alloc_host(&p, count * sizeof(int32_t))) {
            p = nullptr;
            return;
        }
        n = count;
        if (!strata::gpu::event_create(&ev)) {
            strata::gpu::free(p);
            p = nullptr;
            n = 0;
            ev = nullptr;
        }
    }
    bool upload(void* dst, const int32_t* src, size_t count, strata::gpu::Stream s) {
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n) return strata::gpu::copy_async(dst, src, bytes, s) && strata::gpu::stream_sync(s);
        if (strata::gpu::event_recorded(ev) && !strata::gpu::event_sync(ev)) return false;   // the previous upload is out of the buffer
        std::memcpy(p, src, bytes);
        return strata::gpu::copy_async(dst, p, bytes, s) && strata::gpu::event_record(ev, s);
    }
    /// For several copies out of one buffer: the pinned buffer once the last upload has left it (nullptr: none of
    /// `count` ints, so copy from the source and wait for the stream), then end() once the copies are queued.
    int32_t* begin(size_t count) {
        return p && count <= n && (!strata::gpu::event_recorded(ev) || strata::gpu::event_sync(ev)) ? p : nullptr;
    }
    bool end(strata::gpu::Stream s) { return strata::gpu::event_record(ev, s); }
    void release() {
        if (ev) strata::gpu::event_destroy(ev);
        if (p) strata::gpu::free(p);
        p = nullptr;
        ev = nullptr;
        n = 0;
    }
};

// STRATA_PREFILL_WARM=1 (upstream 162dec341, opt-in there too): chunks below STREAM_ALL_MIN take the per-layer walk,
// where each layer's file-tier experts are page faults of the stager's few threads.  This thread hands the source a
// layer's whole list at once (ExpertSource::warm: the drive sees one deep queue), and the next layer's list from the
// previous chunk while this layer computes.  Only warms pages: what the stager copies is unchanged.
struct PrefillWarmer {
    core::ExpertSource* src = nullptr;
    struct Job { int64_t layer; std::vector<int64_t> experts; };
    std::deque<Job> queue;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;

    explicit PrefillWarmer(core::ExpertSource* s) : src(s) {
        thread = std::thread([this] {
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                Job j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return quit || !queue.empty(); });
                    if (quit) return;
                    j = std::move(queue.front());
                    queue.pop_front();
                }
                src->warm(j.layer, j.experts.data(), (int64_t) j.experts.size());
            }
        });
    }
    ~PrefillWarmer() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
    void submit(int64_t layer, std::vector<int64_t> experts) {
        if (experts.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            while (queue.size() >= 4) queue.pop_front();   // behind: the oldest layer is done or nearly so
            queue.push_back({layer, std::move(experts)});
        }
        cv.notify_one();
    }
};

// STRATA_HANDOFF_PIPE=P (2..16, default 8; 0/1 = the one copy; upstream 1d9758f8, opt-in there): a layer split hands a
// chunk's rows on in P row pieces.  The stage records an event when its chunk's work is done and one after each piece's copy
// into the pinned hand-off buffer, waits on the host only for the first (what on_stage_chunk's checkpoint parts and the
// error check need), and starts the next stage at once: its thread queues piece i's upload once piece i has landed, so
// the uploads overlap the remaining downloads (each GPU's own link).  The wait is the host's, not a queue's: the two
// stages can be GPUs of two backends.  The same bytes land in the same rows before the next stage's first kernel:
// exact.  No device memory; the events and the existing two pinned buffers per stage only.  B70 + RTX 4070, IQ3_XXS,
// serve 32K, --layer-split 24: prompt 1,866 -> 1,868 tok/s, decode 75.8 -> 76.0 (equal), the same answers.
static constexpr int kHandPiecesMax = 16;
static bool resolve_handoff_pipe_env(int64_t rows, strata::core::HandoffPipePlan& plan, std::string& err,
                                     bool auto_allow_pipe = true) {
    static bool warned_sat = false;
    if (!strata::core::resolve_handoff_pipe(rows, strata::env_get("HANDOFF_PIPE"), plan, err, auto_allow_pipe)) {
        return false;
    }
    if (plan.saturated_from_legacy && !warned_sat) {
        warned_sat = true;
        std::fprintf(stderr, "xestrata prefill: XESTRATA_HANDOFF_PIPE > 16 saturated to legacy maximum 16 "
                             "(dispatched in waves of %d physical slots)\n",
                     plan.wave_size);
    }
    return true;
}
// Persistent link worker thread (avoids per-chunk std::async thread startup latency and guarantees
// deterministic join on cancellation / drain).
struct JobThread {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<bool()>> jobs;
    bool stop = false;
    std::thread th;
    JobThread() {
        th = std::thread([this] {
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                std::packaged_task<bool()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;   // stopped, and every job taken has run (no broken promise)
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    JobThread(const JobThread&) = delete;
    JobThread& operator=(const JobThread&) = delete;
    std::future<bool> submit(std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(job));
        }
        cv.notify_one();
        return f;
    }
    ~JobThread() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    core::MixLoader* mix_moe = nullptr;
    void* mix_moe_scratch = nullptr;
    size_t mix_moe_scratch_bytes = 0;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0, K = kModelK, dynamic_chunk_cap = 0;
    bool borrowed = false;
    uint8_t* borrow_base = nullptr;
    strata::gpu::Stream cs = nullptr, copy = nullptr;
    Gemm gemm;
    int64_t gemm_scratch_elems = 32ll << 20;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float *R_anchor = nullptr, *R_mprev = nullptr, *R_m0 = nullptr;   // Looped adapter residual checkpoints
    float* cd_omega = nullptr;                                        // Looped adapter per-token LoopCD / dual-coda flag [T]
    std::vector<float> cd_omega_host;
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    bool xn16_disjoint = false;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    float* attn_union_scratch = nullptr;
    size_t attn_union_scratch_bytes = 0;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    void *bih3_xq = nullptr, *bih3_scratch = nullptr;
    float* bih3_rotated = nullptr;
    // the resident experts' direct products in one call a layer: their blob pointers (two words each), row bounds and
    // K (gate/up | down << 8), n_expert each (start one more)
    int32_t* bih3_meta = nullptr;
    HostVec<int32_t> bih3_meta_host;
    uint8_t* bih3_w = nullptr;   // kBih3PassExperts experts' codes for the matrix passes (bih3_r1q2_prompt_mmq)
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    int32_t* ids_rel = nullptr;               // row r of the chunk -> r - its group's first row (the gate/up's dst rows)
    HostVec<int32_t> ids_rel_host;
    std::vector<int32_t> grp_start, grp_of, grp_pos;   // the groups over `order`: starts (ng + 1), and expert j's group and place
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    uint8_t* mring = nullptr;                 // MMQ_RING slots of MMQ_SLOT() bytes (chunks below STREAM_ALL_MIN)
    strata::gpu::Event* mgrp_used[2] = {};    // a group of ring slots read by its products, by the group's parity
    bool mgrp_live[2] = {};
    HostVec<int32_t> bounds_host;
    // the MMQ products' pointer tables (mmq_tab_on): expert j's gate|up and down, n_expert pointers each, as two
    // int32 words a pointer (HostVec copies int32)
    int32_t* tab_dev = nullptr;
    HostVec<int32_t> tab_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    HostVec<int32_t> ids_host, slot_host, src_host;
    std::vector<int32_t> cnt, off;
    // E1 GPU router-grouping scratch & cached per-layer resident pointer table (XESTRATA_GPU_ROUTER_GROUP=0 bypasses).
    int32_t *gpu_grp_cnt_dev = nullptr, *gpu_grp_off_dev = nullptr, *gpu_grp_cur_dev = nullptr;
    int64_t gpu_grp_e_cap = 0;
    HostVec<int32_t> gpu_grp_cnt_host, gpu_grp_off_host;
    const uint8_t** gpu_res_wtab_dev = nullptr;
    int64_t gpu_res_wtab_cap = 0;
    const uint8_t* gpu_res_cache_base = nullptr;
    uint64_t gpu_res_off_epoch = 0;
    std::vector<int32_t> gpu_res_shadow;
    int32_t* gpu_routed_acc_dev = nullptr;
    int64_t gpu_routed_acc_cap = 0;
    bool gpu_routed_acc_dirty = false;

    bool ensure_gpu_grp_bufs(int64_t E) {
        if (E <= 0) return false;
        if (gpu_grp_e_cap >= E && gpu_grp_cnt_dev && gpu_grp_off_dev && gpu_grp_cur_dev) return true;
        if (cs) strata::gpu::stream_sync(cs);
        bool freed = false;
        for (int32_t** p : {&gpu_grp_cnt_dev, &gpu_grp_off_dev, &gpu_grp_cur_dev}) {
            if (*p != nullptr) {
                strata::gpu::free(*p);
                *p = nullptr;
                freed = true;
            }
        }
        if (freed) strata::core::graph_epoch_bump();
        gpu_grp_e_cap = 0;
        if (!strata::gpu::alloc_device(&gpu_grp_cnt_dev, static_cast<size_t>(E + 1) * sizeof(int32_t)) ||
            !strata::gpu::alloc_device(&gpu_grp_off_dev, static_cast<size_t>(E) * sizeof(int32_t)) ||
            !strata::gpu::alloc_device(&gpu_grp_cur_dev, static_cast<size_t>(E) * sizeof(int32_t))) {
            for (int32_t** p : {&gpu_grp_cnt_dev, &gpu_grp_off_dev, &gpu_grp_cur_dev}) {
                if (*p != nullptr) {
                    strata::gpu::free(*p);
                    *p = nullptr;
                }
            }
            return false;
        }
        gpu_grp_e_cap = E;
        return true;
    }

    bool ensure_gpu_res_wtab(int64_t n_layers, int64_t E) {
        const int64_t total = n_layers * E;
        if (total <= 0 || host_res == nullptr || cache == nullptr) return false;
        const uint8_t* base0 = cache->slots() > 0 ? cache->device_slot(0) : nullptr;
        const uint64_t off_ep = cache->off_epoch();
        bool same = (gpu_res_wtab_dev != nullptr && gpu_res_wtab_cap >= total && gpu_res_cache_base == base0 &&
                     gpu_res_off_epoch == off_ep &&
                     static_cast<int64_t>(gpu_res_shadow.size()) == total &&
                     std::memcmp(gpu_res_shadow.data(), host_res, static_cast<size_t>(total) * sizeof(int32_t)) == 0);
        if (!same) {
            if (cs) strata::gpu::stream_sync(cs);
            if (gpu_res_wtab_cap < total || gpu_res_wtab_dev == nullptr) {
                if (gpu_res_wtab_dev != nullptr) {
                    strata::gpu::free(static_cast<const void*>(gpu_res_wtab_dev));
                    gpu_res_wtab_dev = nullptr;
                    gpu_res_wtab_cap = 0;
                    strata::core::graph_epoch_bump();
                }
                if (!strata::gpu::alloc_device(&gpu_res_wtab_dev, static_cast<size_t>(total) * sizeof(void*))) {
                    gpu_res_wtab_dev = nullptr;
                    return false;
                }
                gpu_res_wtab_cap = total;
            }
            std::vector<const uint8_t*> h(static_cast<size_t>(total), nullptr);
            for (int64_t i = 0; i < total; ++i) {
                const int32_t sl = host_res[i];
                if (sl >= 0) h[static_cast<size_t>(i)] = cache->device_slot(sl);
            }
            if (!strata::gpu::copy(static_cast<void*>(gpu_res_wtab_dev), static_cast<const void*>(h.data()),
                                   h.size() * sizeof(void*)))
                return false;
            gpu_res_cache_base = base0;
            gpu_res_off_epoch = off_ep;
            gpu_res_shadow.assign(host_res, host_res + total);
        }
        if (gpu_routed_acc_dev == nullptr || gpu_routed_acc_cap < total) {
            if (cs) strata::gpu::stream_sync(cs);
            if (gpu_routed_acc_dev != nullptr) {
                strata::gpu::free(gpu_routed_acc_dev);
                gpu_routed_acc_dev = nullptr;
                gpu_routed_acc_cap = 0;
                strata::core::graph_epoch_bump();
            }
            if (!strata::gpu::alloc_device(&gpu_routed_acc_dev, static_cast<size_t>(total) * sizeof(int32_t))) {
                gpu_routed_acc_dev = nullptr;
                return false;
            }
            gpu_routed_acc_cap = total;
            if (!strata::gpu::memset_async(gpu_routed_acc_dev, 0, static_cast<size_t>(total) * sizeof(int32_t), cs))
                return false;
        }
        return true;
    }
    uint16_t* dq_gu = nullptr;               // G experts' gate/up, GU_ELEMS apart, and down, D_ELEMS apart
    uint16_t* dq_d = nullptr;
    int32_t* xb_dev = nullptr;               // the experts' first rows in `order`, and the total (grouped products)
    HostVec<int32_t> xb_host;
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies (step 4)
    std::unique_ptr<PrefillWarmer> warmer;   // STRATA_PREFILL_WARM=1: the per-layer walk's page warming
    std::vector<std::vector<int64_t>> warm_prev;   // per layer: the file-tier experts of the previous chunk
    strata::gpu::Event *copied[RING_MAX] = {}, *used[RING_MAX] = {};
    int used_of[RING_MAX] = {};              // the slot whose `used` event releases this one (a gathered group's last)
    bool stage_live[RING_MAX] = {};
    // the latent MoE (Edge0): the experts at the latent width, D/U the shell's projections (latent_prefill arm)
    bool latent_ = false;
    int64_t lat_ELL_ = 0, lat_I_ = 0;
    int lat_G_ = 8, lat_fmt_ = 8;
    const uint8_t* lat_d_ = nullptr;         // the session's D/U pair on the device (latent_share.hpp)
    const uint8_t* lat_u_ = nullptr;
    int64_t lat_layer0_ = 0;                 // the first layer the pair holds (a layer-split stage's first; 0: all)
    // streamed D/U layers (LatentShared::stream): a ring of two in the chunk's buffers (carve), the next streamed
    // layer landing on `copy` while this one is read.  No copy outlives the chunk: its buffers may be lent slots.
    strata::core::LatentShared lat_sh_;
    uint8_t* lat_ring_ = nullptr;
    strata::gpu::Event* lat_ring_copied_[2] = {};
    strata::gpu::Event* lat_ring_free_[2] = {};
    int64_t lat_ring_layer_[2] = {-1, -1};
    int64_t lat_ring_last_ = -1;   // the last layer lat_stream_in saw (a smaller one starts a chunk)
    uint8_t* lat_ring_slot(int64_t l) const {
        return lat_ring_ + (size_t) (lat_sh_.stream_index(l) % 2) * (lat_sh_.d_bytes + lat_sh_.u_bytes);
    }
    const uint8_t* lat_d_at(int64_t l, size_t d_bytes) const {
        if (lat_sh_.ring > 0) return lat_sh_.streamed(l) ? lat_ring_slot(l) : lat_sh_.res_d(l);
        return lat_d_ + (size_t) (l - lat_layer0_) * d_bytes;
    }
    const uint8_t* lat_u_at(int64_t l, size_t u_bytes) const {
        if (lat_sh_.ring > 0) return lat_sh_.streamed(l) ? lat_ring_slot(l) + lat_sh_.d_bytes : lat_sh_.res_u(l);
        return lat_u_ + (size_t) (l - lat_layer0_) * u_bytes;
    }
    // before layer l's D: a streamed layer's copy landed (or made now), and the next streamed layer of the chunk
    // starts landing in the other slot once the layer that held it is done (its U is on cs already)
    bool lat_stream_in(int64_t l) {
        if (lat_sh_.ring <= 0) return true;
        if (l <= lat_ring_last_) lat_ring_layer_[0] = lat_ring_layer_[1] = -1;   // a new chunk: nothing in the ring
        lat_ring_last_ = l;
        if (!lat_sh_.streamed(l)) return true;
        const uint64_t bytes = lat_sh_.d_bytes + lat_sh_.u_bytes;
        auto land = [&](int64_t layer) {
            const int s = (int) (lat_sh_.stream_index(layer) % 2);
            lat_ring_layer_[s] = layer;
            return strata::gpu::event_record(lat_ring_free_[s], cs) &&
                   strata::gpu::stream_wait_event(copy, lat_ring_free_[s]) &&
                   strata::gpu::copy_async(lat_ring_slot(layer), lat_sh_.host_du(layer), bytes, copy, "latent D/U",
                                           (int) layer) &&
                   strata::gpu::event_record(lat_ring_copied_[s], copy);
        };
        const int s = (int) (lat_sh_.stream_index(l) % 2);
        if (lat_ring_layer_[s] != l && !land(l)) return false;
        if (!strata::gpu::stream_wait_event(cs, lat_ring_copied_[s])) return false;
        const int64_t next = lat_sh_.streamed_after(l);
        return next < 0 || land(next);
    }
    std::vector<int32_t> lat_labels_;
    int32_t* lat_labels_dev_ = nullptr;
    float* lat_xl_ = nullptr;                // the dp4a arm's buffers: in the MoE stage's set (latent_set_sizes, carve)
    uint8_t* lat_xlq_ = nullptr;
    uint8_t* lat_xq_ = nullptr;
    float* lat_yl_ = nullptr;
    uint8_t* lat_ylq_ = nullptr;
    uint8_t* lat_scratch_ = nullptr;
    uint8_t* lat_blobs_ = nullptr;           // a batch of staged expert blobs
    // the batch tables, double-buffered: batch b uploads set b&1 on m.cs while batch b-1's kernel still reads
    // set (b-1)&1, so no stream_sync between batches.  The host source is double-buffered too; a per-set event
    // (recorded after the upload) is waited on before the host rewrites that set two batches later.
    unsigned long long* lat_ptrs_[2] = {};
    int32_t* lat_start_[2] = {};
    int32_t* lat_ng_[2] = {};
    int32_t* lat_dst_[2] = {};
    int32_t* lat_tok_[2] = {};
    HostVec<int32_t> lat_h_ptrs[2];   // ng*2 int32: the device pointers' bytes (pinned, fast copy kernel)
    HostVec<int32_t> lat_h_start[2], lat_h_dst[2], lat_h_tok[2], lat_h_ng[2];
    strata::gpu::Event* lat_tbl_ev[2] = {};
    bool lat_events_ = false;                // lat_tbl_ev made
    // the latent experts on the standard path's int8 products (latent_mmq_d / latent_mmq_u), in the MoE stage's set
    uint8_t* lmmq_xq_ = nullptr;               // D input (q8, T rows of N)
    float* lmmq_xl_ = nullptr;                 // D output (T*G rows of ELL), the experts' rows
    float* lmmq_yl_ = nullptr;                 // the experts' outputs (T*K expert-order rows of ELL)
    uint8_t* lmmq_ylq_ = nullptr;              // U input (q8, T*K group-order rows of ELL)
    int32_t* lmmq_ids_ = nullptr;              // U's row map: group-order row -> its yl row
    int32_t* lmmq_bounds_ = nullptr;           // D's {0, T} | U's group bounds (G + 1)
    HostVec<int32_t> lmmq_ids_h_, lmmq_bnd_h_; // their pinned host tables, built and uploaded once a layer
    bool lmmq_forms_ = false;                  // the D and U products' forms chosen
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    strata::gpu::Event* ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    bool ple_compact[2] = {false, false};    // STRATA_PLE_COMPACT: the pinned buffer holds raw IQ4_NL rows
    uint8_t* ple_raw_dev = nullptr;          // their device copy (the chunk's 16 rows a token)
    strata::gpu::Stream ple_copy = nullptr;  // STRATA_PLE_COPY_STREAM: the raw rows' upload stream (null: on cs)
    strata::gpu::Event* ple_raw_free = nullptr;   // cs has dequantized ple_raw_dev: the next upload may overwrite it
    strata::gpu::Event* ple_emb_free = nullptr;   // E5: cs finished layer-1 PLE reads from ple_emb
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    // set_cpu_pool: a small chunk's CPU experts.  The layer's MoE input (T x N, from `mixed`) and the rows the pool
    // writes (the tail of Dm, in Dm's row order), both in host memory; the pool's activations and jobs
    float *cpu_x = nullptr, *cpu_rows = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<strata::kernels::cpu::NativeAct> cpu_nact;
    std::vector<strata::kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert
    strata::core::CpuShareMeter cpu_meter;
    strata::gpu::Event* cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer
    bool cpu_pend = false, pend_cpu_capped = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // the staged 3K share's own schedule: an eligible layer's wall time per non-resident expert, from before its
    // routing sync to its combine (events, two sets: a layer's start is recorded before the last one's is read)
    int64_t cpu_layers = 0;     // the eligible layers so far (the schedule's index)
    strata::gpu::Event* cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    strata::core::PromptShareChoice share_3k;
    // layer split: the device, and the hand-off to the next stage (two chunk buffers, used in turn).
    // Transport is chosen via select_transport (SameDevice / DualStaging / SharedPinned / Peer).
    int device = -1;
    strata::core::TransportKind hand_transport = strata::core::TransportKind::DualStaging;
    strata::core::HandoffCodec hand_codec = strata::core::HandoffCodec::Fp32;
    size_t hand_elem_bytes = 4;
    int64_t hand_rows_cap = 0;
    int hand_next_dev = -1;
    bool hand_peer_held = false;
    void* hand[2] = {};               // sender host buffer (SharedPinned data or sender-owned alloc_host)
    void* hand_rx_host[2] = {};       // receiver-owned alloc_host on hand_next_dev (DualStaging only)
    strata::core::SharedPinned hand_shared[2];
    void* d_hand_in[2] = {};          // receiver device double-buffer for Peer / SameDevice
    size_t d_hand_in_bytes = 0;
    bool d_hand_in_owned = false;     // true if allocated via alloc_device (outside carve/borrow)
    uint16_t* d_hand_bf16 = nullptr;  // device BF16 conversion buffer [T, D] on compute queue m.cs
    size_t d_hand_bf16_elems = 0;
    bool d_hand_bf16_owned = false;
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    strata::gpu::Event* hand_done[2] = {};
    strata::gpu::Event* hand_ev[2][kHandPiecesMax] = {};
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    PinnedUpload tok_up;
    // the draft K/V pass's token ids, a batch at a time from one host vector (upstream #1996)
    PinnedUpload draft_tok_up;
    // a chunk's picture embedding rows, gathered from the caller's memory (upstream #1996); taken at the first picture
    PinnedUpload emb_up;
    // layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): a super-chunk's state between a layer's attention halves and
    // its experts - device buffers per prompt (lm_prepare / lm_release), pinned host buffers and events kept
    std::unique_ptr<JobThread> lm_worker;
    struct LmBufs {
        int64_t S = 0;                       // tokens of a super-chunk (0: not allocated)
        bool r_dev = false;                  // its residual rows in VRAM (else R_host, copied per sub-chunk)
        void* dev = nullptr;                 // the one device allocation the pointers below are carved from
        float *mixed = nullptr, *acc = nullptr, *inj = nullptr, *R = nullptr, *w = nullptr;
        uint16_t* mixed_h = nullptr;         // the FFN half's FP16 rows (the FP16 path's inputs)
        int32_t *ids = nullptr, *tab = nullptr;
        size_t tab_n = 0;
        int32_t *steps_dev = nullptr, *tok_dev = nullptr;
        uint8_t *grp_gu = nullptr, *grp_d = nullptr;   // the int8 products' group buffers, where the chunk's layout has none
        float* R_host = nullptr;
        size_t R_host_n = 0;
        // a layer split: per-boundary handoff buffers respecting device/backend ownership
        strata::core::TransportKind hand_transport = strata::core::TransportKind::DualStaging;
        strata::core::HandoffCodec hand_codec = strata::core::HandoffCodec::Fp32;
        size_t hand_elem_bytes = 4;
        int hand_next_dev = -1;
        bool hand_peer_held = false;
        strata::core::SharedPinned R_out_shared;
        void* R_out = nullptr;               // sender-owned host buffer (DualStaging) or R_out_shared.data()
        size_t R_out_bytes = 0;
        bool R_out_owned = false;            // true when allocated via gpu::alloc_host on sender device
        void* R_in_own = nullptr;            // receiver-owned host buffer (DualStaging only)
        size_t R_in_own_bytes = 0;
        void* R_in_dev = nullptr;            // carved inside lb.dev on receiver when Peer/SameDevice
        uint16_t* R_bf16 = nullptr;          // carved inside lb.dev ([m.T, D] BF16) for compute-queue conversion
        const void* R_in = nullptr;          // non-owning view: R_in_dev, R_out_shared, or R_in_own
        bool R_in_on_device = false;
        bool R_in_bf16 = false;
        int32_t* tab_host = nullptr;
        size_t tab_host_n = 0;
        int32_t* idsw_host = nullptr;
        size_t idsw_host_n = 0;
        int32_t* steps_host = nullptr;
        size_t steps_host_n = 0;
        int32_t* tok_host = nullptr;
        size_t tok_host_n = 0;
        strata::gpu::Event* ev_meta = nullptr;
        int64_t free_mib = 0;                // VRAM free when the buffers were sized (the log line)
        // Borrowed workspace from ExpertCache slots (small VRAM): `dev` points into `cache` slots [borrow_lo, borrow_hi)
        // instead of a fresh gpu::alloc_device(); displaced resident experts are streamed during the prompt and restored
        // in lm_release() so the caller's residency table remains intact.
        bool borrowed = false;
        int32_t borrow_lo = -1, borrow_hi = -1;
        struct Displaced { int32_t layer, expert, slot; };
        std::vector<Displaced> displaced;
        // host mode: the residual rows of two sub-chunks on the device in turn (the chunk's R and R2), so the copy
        // stream uploads the next one and downloads the last one while the compute stream works on this one
        float* R2 = nullptr;
        strata::gpu::Event *ev_in[2] = {}, *ev_done[2] = {}, *ev_out[2] = {};
    } lm;
};

namespace {
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots, so a
// streamed run lends the prompt path exactly the slots a resident one does (a lent expert runs on the CPU, which
// rounds differently: without this an A/B compares two expert placements as well as two KV placements)
bool stage_own() { static const bool v = strata::env_get("KV_STAGE_OWN") != nullptr; return v; }
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool& ok) {
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1 && !(q0.kv_mode == 2 && q0.idx_pooled_rows > 2)) return;
    if (stage_own() && o_borrowed.count_only) return;
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = stage_own() ? own : o_borrowed;
    const size_t rows = (size_t) q0.n_pages * s.n_head_kv * s.page_size;
    if (q0.kv_i4r != 0) {
        const size_t i4kb = (size_t) strata::kernels::kv_i4r_plane_bytes_per_head((int) s.head_dim, q0.kv_i4r, false);
        const size_t i4vb = (size_t) strata::kernels::kv_i4r_plane_bytes_per_head((int) s.head_dim, q0.kv_i4r, true);
        st.k_i4r = o.take<uint8_t>(rows * i4kb, ok);
        st.v_i4r = o.take<uint8_t>(rows * i4vb, ok);
        st.i4r_bits = q0.kv_i4r;
    } else if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
        st.v_q4 = o.take<uint8_t>(rows * strata::kernels::kv_q4_bytes_per_head((int) s.head_dim), ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.v_q = o.take<int8_t>(rows * s.head_dim, ok);
        st.k_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
        st.v_scale = o.take<uint16_t>(rows * (s.head_dim / 64), ok);
    } else {
        st.k_pool = o.take<uint16_t>(rows * s.head_dim, ok);
        st.v_pool = o.take<uint16_t>(rows * s.head_dim, ok);
    }
}
bool staged_kv(const core::QsaState& st) {
    return st.kv_mode == 1 || (st.kv_mode == 2 && st.idx_pooled_rows > 2);
}
// The attention stage is shared by chunk-major and layer-major prefill.
void qsa_attention(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                   const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& shapes,
                   float* scratch, float* out, int64_t n, int64_t batch, bool rotate, gpu::Stream stream,
                   size_t scratch_bytes_override = 0,
                   const strata::kernels::QsaAttnEpilogue* epilogue = nullptr,
                   int64_t i4r_phys_pages = 0) {
    // the decode kernel's scratch serves the prompt kernel's union lists too (flash_attn_select)
    const size_t min_scratch_bytes = (size_t) batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, shapes) * 4;
    const size_t scratch_bytes =
        scratch_bytes_override >= min_scratch_bytes ? scratch_bytes_override : min_scratch_bytes;
    const int64_t q_width = shapes.n_head * shapes.head_dim;
    const bool was_i4r = (pools.k_i4r != nullptr);
    if (epilogue != nullptr && epilogue->applied != nullptr) *epilogue->applied = false;

    // Pre-unpack resident i4r/i6r K/V pages ONCE per QSA layer into a reusable temporary INT8 pool so
    // prompt sparse attention avoids repeating 4/6-bit bit-unpacking hundreds of times per KV cell and
    // unlocks 2D/cp.async contiguous INT8 loads across Intel, NVIDIA, and AMD GPUs (exact 2*c+1 representation).
    strata::kernels::QsaAttnPools run_pools = pools;
    static const bool i4r_unpack_on = strata::env_auto("KV_I4R_PREFILL_UNPACK") != 0;
    if (i4r_unpack_on && was_i4r && pools.v_i4r != nullptr && pools.k_sink == nullptr && pools.v_sink == nullptr &&
        !pools.sparse_host && !pools.vram_only &&
        (pools.i4r_bits == 4 || pools.i4r_bits == 5 || pools.i4r_bits == 6) &&
        shapes.head_dim == 256 && i4r_phys_pages > 0 && n >= 256) {
        const int64_t n_rows = i4r_phys_pages * shapes.n_head_kv * shapes.page_size;
        const auto up256 = [](uint64_t v) noexcept -> uint64_t { return (v + 255ull) & ~255ull; };
        const bool gqa_union_shape =
            (shapes.n_head == 4 * shapes.n_head_kv || shapes.n_head == 6 * shapes.n_head_kv ||
             shapes.n_head == 8 * shapes.n_head_kv) &&
            (shapes.page_size >= 4) && ((shapes.page_size & 3) == 0);
        const auto acquire_prompt_pool = [&](uint64_t need) -> core::BudgetGrant {
            if (need > (320ull << 20)) return {};
            const uint64_t want =
                (need > (132ull << 20))
                    ? std::min<uint64_t>(320ull << 20, ((need + (64ull << 20) - 1ull) & ~((64ull << 20) - 1ull)))
                    : need;
            return core::PrefillVramBudget::for_stream(stream).acquire(
                core::BudgetSlot::AuxPromptAttn, want, need, 256u, stream);
        };
        bool repacked_s4 = false;
        if (pools.i4r_bits == 4 && (n_rows & 3) == 0 && gqa_union_shape &&
            strata::kernels::qsa_s4_dpas_available(stream)) {
            const uint64_t q_bytes = up256(static_cast<uint64_t>(n_rows) * 128ull);
            const uint64_t s_bytes = up256(static_cast<uint64_t>(n_rows) * sizeof(uint16_t));
            const uint64_t need = 2ull * q_bytes + 2ull * s_bytes;
            const auto grant = acquire_prompt_pool(need);
            if (grant.ok() && grant.bytes >= need) {
                auto* base = static_cast<uint8_t*>(grant.ptr);
                auto* k_s4 = base;
                auto* v_s4 = reinterpret_cast<uint16_t*>(base + q_bytes);
                auto* k_sc = reinterpret_cast<uint16_t*>(base + 2ull * q_bytes);
                auto* v_sc = reinterpret_cast<uint16_t*>(base + 2ull * q_bytes + s_bytes);
                strata::kernels::kv_i4r_repack_s4(pools.k_i4r, pools.v_i4r, n_rows, 256, k_s4, v_s4, k_sc, v_sc,
                                                  stream);
                run_pools.k_i4r = nullptr;
                run_pools.v_i4r = nullptr;
                run_pools.i4r_bits = 0;
                run_pools.k_q = reinterpret_cast<const int8_t*>(k_s4);
                run_pools.v_q = reinterpret_cast<const int8_t*>(v_s4);
                run_pools.k_scale = k_sc;
                run_pools.v_scale = v_sc;
                run_pools.kv_1plane = true;
                run_pools.kv_s4 = true;
                repacked_s4 = true;
            }
        }
        if (!repacked_s4) {
            const uint64_t q_bytes = up256(static_cast<uint64_t>(n_rows) * 256ull);
            const uint64_t s_bytes = up256(static_cast<uint64_t>(n_rows) * 4ull * sizeof(uint16_t));
            const uint64_t need = 2ull * q_bytes + 2ull * s_bytes;
            const auto grant = acquire_prompt_pool(need);
            if (grant.ok() && grant.bytes >= need) {
                auto* base = static_cast<uint8_t*>(grant.ptr);
                auto* k_q = reinterpret_cast<int8_t*>(base);
                auto* v_q = reinterpret_cast<int8_t*>(base + q_bytes);
                auto* k_sc = reinterpret_cast<uint16_t*>(base + 2ull * q_bytes);
                auto* v_sc = reinterpret_cast<uint16_t*>(base + 2ull * q_bytes + s_bytes);
                strata::kernels::kv_i4r_unpack_int8(pools.k_i4r, pools.v_i4r, pools.i4r_bits, n_rows, 256, k_q, v_q,
                                                    k_sc, v_sc, stream);
                run_pools.k_i4r = nullptr;
                run_pools.v_i4r = nullptr;
                run_pools.i4r_bits = 0;
                run_pools.k_q = k_q;
                run_pools.v_q = v_q;
                run_pools.k_scale = k_sc;
                run_pools.v_scale = v_sc;
                run_pools.kv_1plane = true;
            }
        }
    }

    const strata::kernels::QsaAttnEpilogue* active_epi =
        (!rotate && run_pools.k_i4r == nullptr && epilogue != nullptr && (!was_i4r || epilogue->i4r_inv))
            ? epilogue
            : nullptr;

    if (!strata::kernels::flash_attn_select(q, run_pools, ids, steps, cap, shapes, out, n, stream, scratch,
                                            scratch_bytes, active_epi)) {
        if (epilogue != nullptr && epilogue->applied != nullptr) *epilogue->applied = false;
        for (int64_t t = 0; t < n; t += batch) {
            const int64_t nb = std::min(batch, n - t);
            if (!strata::kernels::flash_attn_select(q + t * q_width, run_pools, ids + t * cap,
                                                    steps + t * strata::kernels::kStepCount, cap, shapes,
                                                    out + t * q_width, nb, stream, scratch, scratch_bytes))
                strata::kernels::qsa_decode_attn_batch(q + t * q_width, run_pools, ids + t * cap,
                                                       steps + t * strata::kernels::kStepCount, cap,
                                                       shapes, scratch, out + t * q_width, nb, stream);
        }
    }
    const bool epi_ran = (active_epi != nullptr && active_epi->applied != nullptr && *active_epi->applied);
    if (was_i4r && !epi_ran) strata::kernels::fwht_i4r(out, n * shapes.n_head, (int) shapes.head_dim, true, stream);
    else if (rotate) strata::kernels::fwht256_inplace_cuda(out, n * shapes.n_head, stream);
}

// Temporary 1-layer VRAM staging buffer for Twindex prompt prefill: copies active pooled blocks from host USM once
// per (chunk, layer) so native tiled GEMM selection runs at full VRAM speed with bit-exact prefill KV state.
struct TwIdxStage {
    float* p = nullptr;
    int64_t blocks = 0;
    bool tried = false;
    strata::gpu::Stream s = nullptr;
    const float* last_host = nullptr;
    int64_t last_blocks = 0;

    ~TwIdxStage() {
        if (p != nullptr) {
            if (s != nullptr) strata::gpu::stream_sync(s);
            strata::gpu::free(p);
        }
    }

    const float* stage(const float* host_pooled, int64_t need_blocks, int64_t alloc_blocks, strata::gpu::Stream cs) {
        if (need_blocks <= 0 || host_pooled == nullptr) return nullptr;
        if (!tried) {
            tried = true;
            const int64_t cap = std::max(need_blocks, alloc_blocks);
            if (cap > 0 && strata::gpu::alloc_device((void**) &p, (size_t) cap * 128 * sizeof(float))) {
                blocks = cap;
                s = cs;
            } else {
                std::fprintf(stderr,
                             "xestrata prefill: Twindex prompt stage alloc failed (%lld blocks, %.1f MiB); "
                             "falling back to Twindex select\n",
                             (long long) cap, (double) cap * 128.0 * 4.0 / 1048576.0);
            }
        }
        if (p == nullptr || need_blocks > blocks) return nullptr;
        int64_t from_blk = 0;
        if (last_host == host_pooled && last_blocks > 0 && last_blocks <= need_blocks) {
            // Re-copy the boundary block in case the previous sub-chunk ended mid-block (p0 % 4 != 0).
            from_blk = last_blocks - 1;
        }
        const int64_t copy_blocks = need_blocks - from_blk;
        if (copy_blocks > 0) {
            if (!strata::gpu::copy_async(p + (size_t) from_blk * 128, host_pooled + (size_t) from_blk * 128,
                                         (size_t) copy_blocks * 128 * sizeof(float), cs)) {
                last_host = nullptr;
                last_blocks = 0;
                return nullptr;
            }
        }
        last_host = host_pooled;
        last_blocks = need_blocks;
        return p;
    }
};
}  // namespace

// set_helper: a helper GPU's share of a small chunk's experts.  Per MoE layer this GPU gathers the rows of the tokens
// the helper's experts read and transfers them via SharedPinned (when enabled and supported on both GPUs) or per-device
// DualStaging host buffers; the helper multiplies them against its cache's blobs and returns the results.
struct Prefill::HelperShare {
    core::RemoteExperts* h = nullptr;
    int prim = -1, dev = -1;       // this GPU, the helper
    int64_t max_rows = 0;          // an expert's rows at most
    int64_t cap = 0;               // a layer's rows at most
    int32_t* tok_dev = nullptr;    // this GPU's: the tokens to gather, the gathered rows
    float* xg = nullptr;
    bool shared_ok = false;
    strata::core::SharedPinned x_shared;
    strata::core::SharedPinned d_shared;
    float* x_prim = nullptr;       // prim's host buffer (SharedPinned data or alloc_host on prim)
    float* x_dev = nullptr;        // dev's host buffer (SharedPinned data or alloc_host on dev)
    float* d_prim = nullptr;       // prim's result host buffer
    float* d_dev = nullptr;        // dev's result host buffer
    strata::gpu::Stream s = nullptr;   // the helper's
    std::unique_ptr<mmq::Context> ctx;
    float *x = nullptr, *gu = nullptr, *hh = nullptr, *d = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *hq = nullptr;
    int32_t* meta = nullptr;       // src [cap] | bounds [cap + 1] | identity [cap]
    const uint8_t** wtab = nullptr;
    int32_t* h_meta = nullptr;     // the helper's host USM, staging the two above
    const uint8_t** h_wtab = nullptr;
    std::vector<int32_t> toks, tok_of;
    bool live = false;
    int64_t rows = 0;
    // Copy stream (this GPU's) and its events, and the persistent worker that queues the helper's share once landed.
    strata::gpu::Stream out = nullptr;
    strata::gpu::Event* gathered = nullptr;
    strata::gpu::Event* landed = nullptr;
    std::unique_ptr<JobThread> worker;
    std::future<bool> job;
    std::string err;
    uint64_t helper_dev_bytes = 0;

    bool drain_and_close(std::string& out_err) {
        bool ok = true;
        try {
            if (job.valid()) {
                if (!job.get()) {
                    ok = false;
                    if (out_err.empty()) out_err = err.empty() ? "prefill helper worker failed" : err;
                }
            }
            worker.reset();
            if (dev >= 0) {
                const core::OnDevice on(dev);
                if (s != nullptr && !strata::gpu::stream_sync(s)) {
                    ok = false;
                    if (out_err.empty()) out_err = std::string("helper stream sync: ") + strata::gpu::last_error();
                }
                ctx.reset();
                const void* dev_ptrs[] = {
                    x, gu, hh, d, xq, xq2, hq, meta, static_cast<const void*>(wtab), h_meta,
                    static_cast<const void*>(h_wtab),
                    shared_ok ? nullptr : static_cast<const void*>(x_dev),
                    shared_ok ? nullptr : static_cast<const void*>(d_dev),
                };
                strata::gpu::free_batch_synced(dev, dev_ptrs, sizeof(dev_ptrs) / sizeof(dev_ptrs[0]));
                x = gu = hh = d = nullptr;
                xq = xq2 = hq = nullptr;
                meta = h_meta = nullptr;
                wtab = h_wtab = nullptr;
                if (!shared_ok) { x_dev = d_dev = nullptr; }
                if (s != nullptr) { strata::gpu::stream_destroy(s); s = nullptr; }
            }
            if (prim >= 0) {
                const core::OnDevice on(prim);
                if (out != nullptr && !strata::gpu::stream_sync(out)) {
                    ok = false;
                    if (out_err.empty()) out_err = std::string("primary helper copy stream sync: ") + strata::gpu::last_error();
                }
                if (out != nullptr) { strata::gpu::stream_destroy(out); out = nullptr; }
                for (strata::gpu::Event** e : {&gathered, &landed}) {
                    if (*e != nullptr) { strata::gpu::event_destroy(*e); *e = nullptr; }
                }
                const void* prim_ptrs[] = {
                    tok_dev, xg,
                    shared_ok ? nullptr : static_cast<const void*>(x_prim),
                    shared_ok ? nullptr : static_cast<const void*>(d_prim),
                };
                strata::gpu::free_batch_synced(prim, prim_ptrs, sizeof(prim_ptrs) / sizeof(prim_ptrs[0]));
                tok_dev = nullptr;
                xg = nullptr;
                if (!shared_ok) { x_prim = d_prim = nullptr; }
            }
            if (shared_ok) {
                std::string rel_err;
                if (!x_shared.release_checked(rel_err)) {
                    ok = false;
                    if (out_err.empty()) out_err = rel_err;
                }
                if (!d_shared.release_checked(rel_err)) {
                    ok = false;
                    if (out_err.empty()) out_err = rel_err;
                }
                x_prim = x_dev = d_prim = d_dev = nullptr;
                shared_ok = false;
            }
            if (dev >= 0) strata::gpu::settle_vram_fast(dev, 30, 2);
            dev = -1;
            prim = -1;
        } catch (const std::exception& e) {
            ok = false;
            if (out_err.empty()) out_err = std::string("prefill: releasing the helper share: ") + e.what();
        }
        return ok;
    }

    ~HelperShare() {
        std::string ignore;
        if (!drain_and_close(ignore) && !ignore.empty())
            std::fprintf(stderr, "prefill: releasing the helper share: %s\n", ignore.c_str());
    }
};

bool Prefill::drain_and_close_helper(std::string& err) {
    if (!helper_) return true;
    const bool ok = helper_->drain_and_close(err);
    helper_.reset();
    return ok;
}

uint64_t Prefill::helper_device_bytes() const noexcept {
    return helper_ ? helper_->helper_dev_bytes : 0ull;
}

uint64_t Prefill::estimate_helper_device_bytes(int64_t n_embd, int64_t cap) noexcept {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty() || cap <= 0) return 0ull;
    int64_t gu_w = 0, ff = 0;
    for (const auto& f : lay.fmt) {
        gu_w = std::max<int64_t>(gu_w, 2 * f.n_ff);
        ff = std::max<int64_t>(ff, f.n_ff);
    }
    const int64_t N = n_embd > 0 ? n_embd : (lay.fmt[0].n_embd > 0 ? lay.fmt[0].n_embd : 2560);
    const uint64_t rows_b = (uint64_t) cap * (uint64_t) N * sizeof(float);
    return rows_b * 2ull + (uint64_t) cap * (uint64_t) (gu_w + ff) * sizeof(float) +
           (uint64_t) mmq::q8_bytes(cap, N) * 4ull + (uint64_t) mmq::q8_bytes(cap, ff) * 2ull +
           (uint64_t) (3 * cap + 1) * sizeof(int32_t) + (uint64_t) cap * sizeof(void*);
}

bool Prefill::set_helper(core::RemoteExperts* helper, int64_t max_rows, std::string& err) {
    if (helper_) {
        std::string close_err;
        if (!drain_and_close_helper(close_err)) {
            err = close_err;
            return false;
        }
    }
    if (helper == nullptr || helper->device() < 0 || max_rows <= 0) return true;
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) { err = "the helper's prompt share needs a native pack"; return false; }
    auto hs = std::make_unique<HelperShare>();
    hs->h = helper;
    hs->prim = core::current_device();
    hs->max_rows = max_rows;
    // a layer's rows at most: an 8192-row share is ~84 MB each of rows and results, and few layers of a chunk below
    // the streamed walk's 2048 tokens give the helper more
    hs->cap = 8192;
    const int64_t cap = hs->cap;
    int64_t gu_w = 0, ff = 0;
    for (const auto& f : lay.fmt) { gu_w = std::max<int64_t>(gu_w, 2 * f.n_ff); ff = std::max<int64_t>(ff, f.n_ff); }
    const int64_t N = (impl_ && impl_->g) ? impl_->g->n_embd : (lay.fmt[0].n_embd > 0 ? lay.fmt[0].n_embd : 2560);
    const size_t rows_b = (size_t) cap * N * sizeof(float);
    try {
        {
            const core::OnDevice on(hs->dev = helper->device());
            if (!mmq::chosen() && !mmq::built_dp4a()) { err = "the helper GPU has no int8 products"; return false; }
            for (const auto& f : lay.fmt)
                if (!mmq::supported(f.gu_type) || !mmq::supported(f.d_type) ||
                    (strata::kernels::cpu::native_mixed_gu(f) && !mmq::supported(f.up_type))) {
                    err = "the helper GPU's int8 products do not take these experts' types";
                    return false;
                }
            hs->s = strata::gpu::stream_create();
            hs->ctx = std::make_unique<mmq::Context>();
            const bool ok = hs->s != nullptr &&
                strata::gpu::alloc_device(&hs->x, rows_b) && strata::gpu::alloc_device(&hs->d, rows_b) &&
                strata::gpu::alloc_device(&hs->gu, (size_t) cap * gu_w * sizeof(float)) &&
                strata::gpu::alloc_device(&hs->hh, (size_t) cap * ff * sizeof(float)) &&
                strata::gpu::alloc_device(&hs->xq, mmq::q8_bytes(cap, N) * 2) &&
                strata::gpu::alloc_device(&hs->xq2, mmq::q8_bytes(cap, N) * 2) &&
                strata::gpu::alloc_device(&hs->hq, mmq::q8_bytes(cap, ff) * 2) &&
                strata::gpu::alloc_device(&hs->meta, (size_t) (3 * cap + 1) * sizeof(int32_t)) &&
                strata::gpu::alloc_device(&hs->wtab, (size_t) cap * sizeof(void*)) &&
                strata::gpu::alloc_host(&hs->h_meta, (size_t) (3 * cap + 1) * sizeof(int32_t)) &&
                strata::gpu::alloc_host(&hs->h_wtab, (size_t) cap * sizeof(void*));
            if (!ok) { err = std::string("the helper GPU's buffers: ") + strata::gpu::last_error(); return false; }
            hs->helper_dev_bytes = rows_b * 2ull + (uint64_t) cap * (uint64_t) (gu_w + ff) * sizeof(float) +
                                   (uint64_t) mmq::q8_bytes(cap, N) * 4ull + (uint64_t) mmq::q8_bytes(cap, ff) * 2ull +
                                   (uint64_t) (3 * cap + 1) * sizeof(int32_t) + (uint64_t) cap * sizeof(void*);
            for (int64_t i = 0; i < cap; ++i) hs->h_meta[2 * cap + 1 + i] = (int32_t) i;   // the identity
        }
        if (!strata::gpu::alloc_device(&hs->tok_dev, (size_t) cap * sizeof(int32_t)) ||
            !strata::gpu::alloc_device(&hs->xg, rows_b)) {
            err = std::string("this GPU's buffers for the helper: ") + strata::gpu::last_error();
            return false;
        }
        // Respect XESTRATA_SHARED_PINNED=0 / XESTRATA_TP2_PEER=0 and iGPU dual-staging restriction:
        // SharedPinned::alloc short-circuits without calling host_register_on when disabled or integrated.
        if (strata::core::shared_pinned_on() && hs->prim != hs->dev) {
            std::string sp_err;
            if (hs->x_shared.alloc(rows_b, {hs->prim, hs->dev}, sp_err) &&
                hs->d_shared.alloc(rows_b, {hs->prim, hs->dev}, sp_err)) {
                hs->shared_ok = true;
                hs->x_prim = hs->x_dev = hs->x_shared.data();
                hs->d_prim = hs->d_dev = hs->d_shared.data();
            } else {
                std::string rel_err;
                (void) hs->x_shared.release_checked(rel_err);
                (void) hs->d_shared.release_checked(rel_err);
            }
        }
        if (!hs->shared_ok) {
            // DualStaging: per-device host USM owned by each device; zero host_register_on calls.
            if (!strata::gpu::alloc_host(&hs->x_prim, rows_b) || !strata::gpu::alloc_host(&hs->d_prim, rows_b)) {
                err = std::string("primary host staging for the helper: ") + strata::gpu::last_error();
                return false;
            }
            const core::OnDevice on(hs->dev);
            if (!strata::gpu::alloc_host(&hs->x_dev, rows_b) || !strata::gpu::alloc_host(&hs->d_dev, rows_b)) {
                err = std::string("helper host staging: ") + strata::gpu::last_error();
                return false;
            }
        }
        // Always use the copy stream + persistent worker so DualStaging also overlaps helper compute with primary streaming.
        hs->out = strata::gpu::stream_create_copy();
        if (hs->out == nullptr || !strata::gpu::event_create(&hs->gathered) ||
            !strata::gpu::event_create(&hs->landed)) {
            err = std::string("this GPU's copy stream for the helper: ") + strata::gpu::last_error();
            return false;
        }
        hs->worker = std::make_unique<JobThread>();
    } catch (const std::exception& e) {
        err = std::string("the helper share: ") + e.what();
        return false;
    }
    hs->tok_of.assign((size_t) 1 << 16, -1);
    helper_ = std::move(hs);
    return true;
}

Prefill::Prefill() : impl_(new Impl) {}

int Prefill::device() const { return impl_ ? impl_->device : -1; }

bool Prefill::set_tap_rows(int64_t cap_rows, std::string& err) {
    tap_cap_ = cap_rows;
    if (tap_local_.empty() || cap_rows == tap_alloc_) return true;
    if (impl_ && impl_->cs) strata::gpu::stream_sync(impl_->cs);
    strata::gpu::free(tap_dev_);
    tap_dev_ = nullptr;
    tap_alloc_ = 0;
    if (!strata::gpu::alloc_device(&tap_dev_, (size_t) cap_rows * tap_local_.size() * (size_t) tap_n_ * 4)) {
        err = "prefill: the DFlash2 tap staging does not fit";
        return false;
    }
    tap_alloc_ = cap_rows;
    return true;
}

void Prefill::taps_off() {
    if (impl_ && impl_->cs) strata::gpu::stream_sync(impl_->cs);
    strata::gpu::free(tap_dev_);
    tap_dev_ = nullptr;
    tap_layers_.clear();
    tap_local_.clear();
    tap_next_attn_mix_ = false;
    std::fill(tap_slot_.begin(), tap_slot_.end(), -1);
    tap_cap_ = tap_alloc_ = 0;
    on_taps = nullptr;
}
Prefill::~Prefill() { release(); }
void Prefill::reset() { release(); impl_ = std::make_unique<Impl>(); stats_ = {}; }
void Prefill::release() {
    if (!impl_) return;
    lm_release();
    impl_->lm_worker.reset();
    if (tap_dev_) { strata::gpu::free(tap_dev_); tap_dev_ = nullptr; }
    tap_alloc_ = 0;
    impl_->stager.reset();
    if (impl_->cs) strata::gpu::stream_sync(impl_->cs);
    if (impl_->copy) strata::gpu::stream_sync(impl_->copy);
    if (impl_->ple_copy) strata::gpu::stream_sync(impl_->ple_copy);
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->draft_tok_up.release();
    impl_->emb_up.release();
    for (float* p : {impl_->cpu_x, impl_->cpu_rows})
        if (p) strata::gpu::free(p);
    for (strata::gpu::Event* e : impl_->cpu_ev)
        if (e) strata::gpu::event_destroy(e);
    for (strata::gpu::Event* e : impl_->cpu_wall)
        if (e) strata::gpu::event_destroy(e);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) strata::gpu::event_destroy(impl_->copied[i]);
        if (impl_->used[i]) strata::gpu::event_destroy(impl_->used[i]);
    }
    if (impl_->hand_peer_held && impl_->device >= 0 && impl_->hand_next_dev >= 0) {
        strata::gpu::disable_peer_access(impl_->device, impl_->hand_next_dev);
        impl_->hand_peer_held = false;
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->mgrp_used[b]) strata::gpu::event_destroy(impl_->mgrp_used[b]);
        if (impl_->lat_tbl_ev[b]) strata::gpu::event_destroy(impl_->lat_tbl_ev[b]);
        if (impl_->lat_ring_copied_[b]) strata::gpu::event_destroy(impl_->lat_ring_copied_[b]);
        if (impl_->lat_ring_free_[b]) strata::gpu::event_destroy(impl_->lat_ring_free_[b]);
        if (impl_->hand[b] && impl_->hand[b] != impl_->hand_shared[b].data()) strata::gpu::free(impl_->hand[b]);
        impl_->hand[b] = nullptr;
        {
            std::string rel_err;
            (void) impl_->hand_shared[b].release_checked(rel_err);
        }
        if (impl_->hand_rx_host[b] != nullptr) {
            if (impl_->hand_next_dev >= 0) {
                const core::OnDevice on_rx(impl_->hand_next_dev);
                strata::gpu::free(impl_->hand_rx_host[b]);
            } else {
                strata::gpu::free(impl_->hand_rx_host[b]);
            }
            impl_->hand_rx_host[b] = nullptr;
        }
        if (impl_->d_hand_in_owned && impl_->d_hand_in[b] != nullptr) strata::gpu::free(impl_->d_hand_in[b]);
        impl_->d_hand_in[b] = nullptr;
        if (impl_->hand_done[b]) strata::gpu::event_destroy(impl_->hand_done[b]);
        for (strata::gpu::Event* e : impl_->hand_ev[b])
            if (e) strata::gpu::event_destroy(e);
        if (impl_->ple_copied[b]) strata::gpu::event_destroy(impl_->ple_copied[b]);
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) strata::gpu::free(impl_->ple_emb_host[b]);
    }
    impl_->d_hand_in_owned = false;
    impl_->d_hand_in_bytes = 0;
    if (impl_->d_hand_bf16_owned && impl_->d_hand_bf16 != nullptr) strata::gpu::free(impl_->d_hand_bf16);
    impl_->d_hand_bf16 = nullptr;
    impl_->d_hand_bf16_owned = false;
    impl_->d_hand_bf16_elems = 0;
    if (impl_->ple_raw_dev) strata::gpu::free(impl_->ple_raw_dev);
    if (impl_->ple_copy) strata::gpu::stream_destroy(impl_->ple_copy);
    if (impl_->ple_raw_free) strata::gpu::event_destroy(impl_->ple_raw_free);
    if (impl_->ple_emb_free) strata::gpu::event_destroy(impl_->ple_emb_free);
    if (impl_->copy) strata::gpu::stream_destroy(impl_->copy);
    if (impl_->cs) {
        auto& budget = core::PrefillVramBudget::for_stream(impl_->cs);
        budget.release(core::BudgetSlot::GemmScratch, impl_->cs);
        budget.release(core::BudgetSlot::AuxPromptAttn, impl_->cs);
        budget.release(core::BudgetSlot::AuxGdnChunk, impl_->cs);
        budget.release(core::BudgetSlot::AuxW8Fp8Scratch, impl_->cs);
        budget.release(core::BudgetSlot::AuxIqrScratch, impl_->cs);
    }
    for (void* p : impl_->owned) strata::gpu::free(p);
    for (int32_t** p : {&impl_->gpu_grp_cnt_dev, &impl_->gpu_grp_off_dev, &impl_->gpu_grp_cur_dev,
                        &impl_->gpu_routed_acc_dev}) {
        if (*p != nullptr) {
            strata::gpu::free(*p);
            *p = nullptr;
        }
    }
    if (impl_->gpu_res_wtab_dev != nullptr) {
        strata::gpu::free(static_cast<const void*>(impl_->gpu_res_wtab_dev));
        impl_->gpu_res_wtab_dev = nullptr;
    }
    impl_->gpu_grp_e_cap = impl_->gpu_res_wtab_cap = impl_->gpu_routed_acc_cap = 0;
    impl_->gpu_routed_acc_dirty = false;
    Impl::LmBufs& lb = impl_->lm;
    if (lb.hand_peer_held && impl_->device >= 0 && lb.hand_next_dev >= 0) {
        strata::gpu::disable_peer_access(impl_->device, lb.hand_next_dev);
        lb.hand_peer_held = false;
    }
    if (lb.R_out_owned && lb.R_out != nullptr) strata::gpu::free(lb.R_out);
    lb.R_out = nullptr;
    lb.R_out_owned = false;
    lb.R_out_bytes = 0;
    {
        std::string rel_err;
        (void) lb.R_out_shared.release_checked(rel_err);
    }
    if (lb.R_in_own != nullptr) {
        strata::gpu::free(lb.R_in_own);
        lb.R_in_own = nullptr;
        lb.R_in_own_bytes = 0;
    }
    for (const void* p : {(const void*) lb.R_host, (const void*) lb.tab_host,
                          (const void*) lb.idsw_host, (const void*) lb.steps_host, (const void*) lb.tok_host})
        if (p) strata::gpu::free(p);
    for (int b = 0; b < 2; ++b)
        for (strata::gpu::Event* e : {lb.ev_in[b], lb.ev_done[b], lb.ev_out[b]})
            if (e) strata::gpu::event_destroy(e);
    if (lb.ev_meta) strata::gpu::event_destroy(lb.ev_meta);
}

bool Prefill::ensure_peer_rx(int64_t chunk, size_t elem_bytes, std::string& err) {
    if (!impl_ || impl_->g == nullptr || impl_->device < 0 || chunk <= 0 || elem_bytes == 0) {
        err = "prefill: receiver stage is not initialized";
        return false;
    }
    size_t row_bytes = 0, need = 0;
    if (!core::checked_mul_size((size_t) impl_->g->hc_dim(), elem_bytes, row_bytes) ||
        !core::checked_mul_size((size_t) chunk, row_bytes, need)) {
        err = "prefill: peer RX handoff byte size overflow";
        return false;
    }
    if (impl_->d_hand_in[0] != nullptr && impl_->d_hand_in[1] != nullptr && impl_->d_hand_in_bytes >= need)
        return true;
    const core::OnDevice on(impl_->device);
    if (impl_->d_hand_in_owned) {
        for (int b = 0; b < 2; ++b) {
            if (impl_->d_hand_in[b] != nullptr) strata::gpu::free(impl_->d_hand_in[b]);
            impl_->d_hand_in[b] = nullptr;
        }
        impl_->d_hand_in_owned = false;
        impl_->d_hand_in_bytes = 0;
    }
    void* bufs[2] = {nullptr, nullptr};
    for (int b = 0; b < 2; ++b) {
        if (!strata::gpu::alloc_device(&bufs[b], need)) {
            for (int j = 0; j < b; ++j) strata::gpu::free(bufs[j]);
            err = std::string("prefill: peer RX device buffer allocation failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    impl_->d_hand_in[0] = bufs[0];
    impl_->d_hand_in[1] = bufs[1];
    impl_->d_hand_in_bytes = need;
    impl_->d_hand_in_owned = true;
    return true;
}

void* Prefill::peer_rx_buf(int slot) const {
    if (!impl_ || slot < 0 || slot > 1) return nullptr;
    return impl_->d_hand_in[slot];
}

int64_t Prefill::max_chunk() const {
    return impl_ ? impl_->T_max : 0;
}

bool Prefill::stage_rx_stripe(const void* h_rx, int64_t r0, int64_t nr, bool bf16, std::string& err) {
    if (!impl_ || impl_->g == nullptr || impl_->device < 0 || impl_->R == nullptr) {
        err = "prefill: receiver stage is not initialized for striped preload";
        return false;
    }
    if (nr <= 0) return true;
    if (r0 < 0 || r0 + nr > impl_->T_max) {
        err = "prefill: striped preload row range exceeds receiver chunk capacity";
        return false;
    }
    const int64_t D = impl_->g->hc_dim();
    const core::OnDevice on(impl_->device);
    if (bf16) {
        if (impl_->d_hand_bf16 == nullptr || impl_->d_hand_bf16_elems < (size_t) nr * (size_t) D) {
            err = "prefill: missing BF16 unpack buffer for striped preload";
            return false;
        }
        if (!strata::gpu::copy_async(impl_->d_hand_bf16, h_rx, (size_t) nr * (size_t) D * sizeof(uint16_t),
                                     impl_->cs)) {
            err = std::string("prefill: striped BF16 upload failed: ") + strata::gpu::last_error();
            return false;
        }
        strata::kernels::bf16_to_fp32_rows(impl_->d_hand_bf16, impl_->R + (size_t) r0 * (size_t) D,
                                           (size_t) nr * (size_t) D, impl_->cs);
    } else {
        if (!strata::gpu::copy_async(impl_->R + (size_t) r0 * (size_t) D, h_rx,
                                     (size_t) nr * (size_t) D * sizeof(float), impl_->cs)) {
            err = std::string("prefill: striped FP32 upload failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    if (!strata::gpu::stream_sync(impl_->cs)) {
        err = std::string("prefill: striped preload sync failed: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool Prefill::ensure_bf16_scratch(int64_t chunk, std::string& err) {
    if (!impl_ || impl_->g == nullptr || impl_->device < 0 || chunk <= 0) {
        err = "prefill: stage is not initialized for BF16 scratch";
        return false;
    }
    size_t elems = 0, bytes = 0;
    if (!core::checked_mul_size((size_t) chunk, (size_t) impl_->g->hc_dim(), elems) ||
        !core::checked_mul_size(elems, sizeof(uint16_t), bytes)) {
        err = "prefill: BF16 handoff scratch size overflow";
        return false;
    }
    if (impl_->d_hand_bf16 != nullptr && impl_->d_hand_bf16_elems >= elems) return true;
    const core::OnDevice on(impl_->device);
    if (impl_->d_hand_bf16_owned && impl_->d_hand_bf16 != nullptr) {
        strata::gpu::free(impl_->d_hand_bf16);
        impl_->d_hand_bf16 = nullptr;
        impl_->d_hand_bf16_owned = false;
        impl_->d_hand_bf16_elems = 0;
    }
    uint16_t* p = nullptr;
    if (!strata::gpu::alloc_device(&p, bytes)) {
        err = std::string("prefill: BF16 handoff scratch allocation failed: ") + strata::gpu::last_error();
        return false;
    }
    impl_->d_hand_bf16 = p;
    impl_->d_hand_bf16_elems = elems;
    impl_->d_hand_bf16_owned = true;
    return true;
}

namespace {
constexpr int64_t kDefaultGemmScratchElems = 32ll << 20;   // baseline FP16 elements for Qwen3.8 dense weights

int64_t dynamic_gemm_scratch_elems(const core::ModelGeometry& g, int device,
                                   uint64_t avail_bytes = core::PrefillVramBudget::kAutoAvail,
                                   int64_t chunk = 0) {
    // Largest dense projection in Qwen3.8 family: attn_qkv (10240 x 2560 = 26.2M) or q_proj (12288 x 2560 = 31.5M).
    // When chunk > 0, also cover unsplit IQR quantized activations + group128 FP32 scales [chunk, max_act_k] so large
    // chunks (e.g. 32768 on 32 GiB GPUs) keep Gemm::can_cache_iqr, fused QSA EPI==2, and unsplit ssm_out enabled.
    const int64_t q_dim = g.n_head * g.head_dim;
    int64_t max_elems = std::max<int64_t>({kDefaultGemmScratchElems, q_dim * 2 * g.n_embd,
                                           (int64_t) g.n_embd * g.n_embd * 4});
    if (chunk > 0) {
        const int64_t max_act_k =
            (std::max<int64_t>({g.n_embd + g.n_ff, q_dim, g.ssm_value_dim, 128}) + 127) & ~int64_t{127};
        const int64_t per_row_b = max_act_k + (max_act_k / 128) * (int64_t) sizeof(float);
        const int64_t want_act_b = chunk * per_row_b + 1024;
        max_elems = std::max<int64_t>(max_elems, (want_act_b + 1) / 2);
    }
    const int64_t max_k = std::max<int64_t>({g.n_embd, q_dim, (int64_t) g.hc * g.n_embd});
    const int64_t min_strip = std::min<int64_t>(max_elems, 16ll * std::max<int64_t>(max_k, 1));
    const uint64_t planned_b = core::PrefillVramBudget::for_device(device).plan_gemm_scratch_bytes(
        static_cast<uint64_t>(max_elems) * 2, static_cast<uint64_t>(min_strip) * 2, avail_bytes);
    return std::min<int64_t>(max_elems, std::max<int64_t>(static_cast<int64_t>(planned_b / 2), min_strip));
}

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.  That is ~260 KB of the ~680 KB a prompt token cost - which is what lets a chunk
// grow (every expert is streamed once per chunk, so a bigger chunk streams fewer bytes per token).  The sizes are
// counted with the same `take` sequence `init` uses; a mismatch makes `init` fail with "do not fit", never overlap.
uint64_t gdn_set_bytes(size_t T, const core::ModelGeometry& g) {
    const size_t C = (size_t) g.ssm_conv_channels, ZV = (size_t) g.ssm_value_dim, HV = (size_t) g.ssm_v_heads;
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<uint16_t>(T * ZV, ok);
    return a.used;
}
uint64_t qsa_set_bytes(size_t T, const core::ModelGeometry& g, int64_t cap, int64_t max_blocks, int64_t sel_batch,
                       int64_t attn_batch, const strata::kernels::QsaShapes& s) {
    const size_t KV = (size_t) (g.n_head_kv * g.head_dim);
    const size_t QDIM = (size_t) (g.n_head * g.head_dim);
    const size_t ID = (size_t) g.idx_key_dim;
    const size_t IQD = (size_t) (g.idx_q_heads * g.idx_key_dim);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * KV, ok); a.take<float>(T * KV, ok); a.take<float>(T * 2 * QDIM, ok); a.take<float>(T * QDIM, ok);
    a.take<float>(T * ID, ok); a.take<float>(T * IQD, ok); a.take<float>(T * QDIM, ok); a.take<uint16_t>(T * QDIM, ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) sel_batch * (size_t) max_blocks, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return a.used;
}
// Step 2b: which layers' experts go through MMQ (a native pack's layer whose two weight types it covers; a Strata
// pack's experts keep the FP16 path), whether any layer keeps the FP16 path (a type MMQ lacks), and the largest
// gate/up and down matrices a group buffer slot holds.  STRATA_PREFILL_MMQ=0: the FP16 path everywhere (the A/B).
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch
// The int8 products' group scratch (GU, H, Hq) holds one group's rows instead of the chunk's T x K when the group
// cap is on (Prefill::set_group_cap: the chunk's planner, where the chunk-sized buffers do not fit the cache): a
// group of up to MMQ_GROUP experts ends early when its rows would pass the cap (an expert alone has up to T rows,
// so at least T).  Chunk-sized, GU/H/Hq took 0.69 GB of an 8192-token chunk's buffers and kept a 12 GB card
// (RTX 4070) at that chunk for a 32K prompt; capped at a chunk's rows / 8 they take 0.1 GB.  Off where the
// chunk-sized buffers fit: the smaller groups cost launches (B70, 1K: prefill 1167 -> 1039 tok/s), and a group's
// tile shape rounds its sums, so the answer can differ from the uncapped run's.  STRATA_MMQ_GROUP_CAP=0 / 1: never /
// always.
bool g_group_cap = false;
inline int64_t mmq_group_rows_cap(size_t T) {
    static const int env = [] { const char* v = strata::env_get("MMQ_GROUP_CAP"); return v == nullptr ? -1 : (*v != '0' ? 1 : 0); }();
    const bool on = env < 0 ? g_group_cap : env != 0;
    return on ? std::max<int64_t>((int64_t) T, ((int64_t) T * kModelK + 7) / 8) : (int64_t) T * kModelK;
}
// Below STREAM_ALL_MIN the MMQ layers' experts are multiplied where their blobs land: a ring of two groups' slots in
// one allocation (a group's slots MMQ_SLOT apart), the streamed ones copied there from the host and the resident ones
// from the cache, so that a group's products read its experts in place.  A group's slots are released together, when
// its products are done (a gather into separate group buffers was three copies an expert, and the RTX 4070's prompt
// path waited on their launches: 980 ms of 4170).  The streamed walk (STREAM_ALL_MIN on) still gathers.
constexpr int MMQ_RING = 2 * MMQ_GROUP;
inline size_t MMQ_SLOT() { return ((size_t) MAXBLOB() + 255) & ~(size_t) 255; }
// The MMQ products read a resident expert where it is, in its cache slot, through a pointer table (upstream 7d9b50dc's
// STRATA_MMQ_DIRECT; XeStrata's int8 products read no byte past a matrix, so no guard): it is no longer copied into
// the group's buffer or ring slot first.  The same bytes are read, so the same answers.  STRATA_MMQ_TAB=0: copied, as
// before.
// The int8 products' launch takes its tile from the group's rows (iq_mmq's by_rows: 16 rows where no expert has more,
// 64, or 128 where they average more than 64), and each of an expert's row tiles decodes its weights again; a group of
// experts in id order mixes a 300-row expert with 20-row ones, whose work-groups past their rows are empty.  So a
// layer of the streamed walk takes its resident ones first, in falling row count (as a layer with none streamed
// already did: MMQ_GROUP_SORT), and takes the stream a window at a time (stream_window_on).  Each row's bits are the
// same whatever its group (no stream-k split).  B70, Qwen3.8-Flash-Next IQ3_XXS, a 3,560-token chunk (13.4K of its
// 24.3K routed experts resident), read ms: 2,115 in id order, 2,018 with the resident ones sorted; 14,243 tokens (the
// FP16 products) 6,008 / 6,009; RTX 4070 8K streamed 6,861 / 6,871.  Not the staged walk: its missed experts come
// through the STAGE ring a few ahead of the launches, and with the resident ones first they all wait at the layer's
// end, copy after copy, where in id order their copies ran beside the resident ones' products.  Staged, id order /
// sorted: RX 9060 XT 1K 719.5 / 664.1 tok/s (3 runs' medians, 2026-11-26), RTX 4070 1K 1,851 / 1,863 ms, 3.6K
// 4,006 / 4,081 ms, B70 1K 1,261 / 1,255 tok/s.  XESTRATA_MMQ_GROUP_SORT_MIXED=0: id order.
// Both only where the layer's experts average kSortMeanRows rows or fewer: the tiles are 64 and 128 rows, so larger
// experts waste little of them, and a window's slots go back together, which holds the copy stream back where the
// link is the limit (RTX 4070, read ms in id order / sorted and by windows: 7,999 tokens, 156 rows an expert, 6,865 /
// 6,889; the 32K prompt's 16K-token chunks, 320 rows, 21,602 / 22,134; B70: 70 rows 2,115 / 1,934, 117 rows 3,209 /
// 2,987).
constexpr int64_t kSortMeanRows = 128;
inline bool group_sort_mixed() {
    static const bool on = [] {
        const char* v = strata::env_get("MMQ_GROUP_SORT_MIXED");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
// The streamed walk's int8 layers a window at a time: half the ring's entries.  A window whose copies have all landed
// when the layer's routing is read (the copy stream is ahead of the products: the B70's 28 GB/s link) has its routed
// experts taken in falling row count, and the products read each expert where its copy landed, in its ring slot,
// through the pointer table (as a resident expert in its cache slot: mmq_tab_on) - no gather into the group's buffer,
// which was a device copy of every streamed expert (B70: 6 us an expert, 10.9K of them a 3.6K-token chunk).  Its
// slots, the unrouted entries' too, go back with one event after its last group.  A window still on its way (the
// link is the limit: the RTX 4070's 6.4 GB/s) is taken as before, an entry at a time in id order, gathered, a group's
// slots back as it is gathered: waiting for a whole window's copies there cost the RTX 4070's 32K prompt 21,602 ->
// 22,180 ms.  The groups end with the windows.  The same bytes are multiplied, so the same answers.  B70,
// Qwen3.8-Flash-Next IQ3_XXS, read ms: 3,560 tokens 2,018 (the resident experts sorted) -> 1,934, 5,999 tokens 3,209
// (id order) -> 2,987.  XESTRATA_PREFILL_STREAM_WINDOW=0: every window as before.
inline bool stream_window_on() {
    static const bool on = [] {
        const char* v = strata::env_get("PREFILL_STREAM_WINDOW");
        const char* g = strata::env_get("PREFILL_GROUP_GATHER");
        return (v == nullptr || std::strtol(v, nullptr, 10) != 0) && (g == nullptr || std::strtol(g, nullptr, 10) != 0);
    }();
    return on;
}
inline bool mmq_tab_on() {
    static const bool on = [] {
        const char* v = strata::env_get("MMQ_TAB");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}
struct MmqPlan {
    bool any = false, fallback = true, layer_fallback = true;
    bool canon = false;                        // a layer takes the fixed-point products (canon_prefill_layer)
    std::vector<char> layer;                   // per layer: MMQ
    size_t gu_max = 0, d_max = 0;
    int64_t int8_below = INT64_MAX;            // a layer of a chunk takes MMQ while its experts average fewer rows
};
inline bool chunk_needs_fallback(size_t T, int64_t n_expert, const MmqPlan& mp) {
    if (!mp.fallback) return false;
    if (mp.layer_fallback || !mp.any || mp.int8_below <= 0) return true;
    if (mp.int8_below == INT64_MAX) return false;
    return (int64_t) T * kModelK >= mp.int8_below * std::max<int64_t>(n_expert, 1);
}
// STRATA_PREFILL_MMQ: 0 the FP16 path, 1 the int8 products in every layer that takes them; unset, each chunk's layer
// by its experts' rows against what this GPU measured (int8_rows_below).
int mmq_env() {
    const char* env = strata::env_get("PREFILL_MMQ");
    return env == nullptr || env[0] == '\0' ? -1 : (int) std::strtol(env, nullptr, 10);
}
bool mmq_wanted() { return mmq::chosen() && mmq_env() != 0; }
// The layers whose experts the CPU computes in the canonical rows (canon_expert.hpp) and whose every part has the
// fixed-point int8 products (kernels::iq_mmq_fx), with the fixed-point sums on (kernels::exact_sums, XESTRATA_EXACT=1):
// a chunk the CPU may share takes those products, with the canonical activations and SwiGLU, for such a layer on the
// GPU, so an expert gives the same bits on either side and the share the chunk measures leaves the answer as it is
// (the measured share moved from run to run, and the greedy text with it).
bool canon_prefill_on() { return strata::kernels::exact_sums(); }
bool canon_prefill_layer(const strata::kernels::cpu::NativeFmt& f) {
    const int up = f.up_type < 0 ? f.gu_type : f.up_type;
    return canon_prefill_on() && strata::kernels::cpu::canon_layer(f) && !f.had_gu && !f.had_d && up == f.gu_type &&
           strata::kernels::iq_mmq_fx(f.gu_type) != 0 && strata::kernels::iq_mmq_fx(f.d_type) != 0;
}

// A latent pack (Edge0): its experts' width is not the shell's.  Their products take the int8 path only (the FP16
// path's dequantized groups are the shell's width).
bool lay_latent(const strata::kernels::cpu::ExpertLayout& lay, int64_t n_embd = 0) {
    if (!lay.native || lay.fmt.empty()) return false;
    return n_embd > 0 ? (lay.fmt[0].n_embd != n_embd) : (lay.expert_embd > 0);
}

const MmqPlan& mmq_plan();
// The latent experts on the standard path's int8 products, where this GPU takes them for every layer
// (XESTRATA_LATENT_FUSED=0: the dp4a arm, Prefill::latent_experts)
bool latent_on_standard_path() { return strata::env_auto("LATENT_FUSED") != 0 && mmq_plan().any && !mmq_plan().fallback; }

const MmqPlan& mmq_plan() {
    // per GPU (the current device's): a layer split's stages can differ, and a stage that took the first GPU's plan
    // ran int8 products its own GPU lacks (B70 + RTX 4070: the 4070's prompt chunk stopped at its first layer)
    static core::PerDevice<MmqPlan> plans;
    return plans.get(core::Runtime::get().device(), [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const bool on = mmq_wanted() && lay.native;
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fallback = !on || layers <= 0;
        p.layer_fallback = p.fallback;
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.fmt[(size_t) l].gu_type, dt = lay.fmt[(size_t) l].d_type;
            // and gate's rows right before up's (the products read them as one matrix)
            // APR: a Hadamard-folded layer takes the FP16 path, which rotates its rows (the int8 products do not)
            // the experts' width: the shell's, or a latent pack's (Edge0: its experts take the D stage's rows); the
            // products below are written for 640-wide experts
            const int64_t ew = lay.fmt[(size_t) l].n_embd;
            const int64_t ff = lay.fmt[(size_t) l].n_ff;
            if (!mmq::supported(gt) || !mmq::supported(dt) || ff <= 0 || (ff % 64) != 0 ||
                strata::kernels::cpu::native_mixed_gu(lay.fmt[(size_t) l]) ||
                lay.fmt[(size_t) l].up_off != mmq::matrix_bytes(gt, ff, ew) ||
                lay.fmt[(size_t) l].had_gu || lay.fmt[(size_t) l].had_d) {
                p.fallback = true;
                p.layer_fallback = true;
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.canon = p.canon || canon_prefill_layer(lay.fmt[(size_t) l]);
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, 2 * ff, ew));
            // NVFP4: each expert's down slot keeps the blob's tail after its rows (mmq::TailAt)
            const size_t tail = lay.fmt[(size_t) l].tail_off ? strata::kernels::nvfp4::kTailBytes : 0;
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, ew, ff) + tail);
        }
        // the products' forms timed for each layer's types (Intel's XMX take two), before the int8 and FP16 paths are
        // timed against each other below
        for (int64_t l = 0; l < layers; ++l)
            if (p.layer[(size_t) l]) {
                const int64_t ew = lay.fmt[(size_t) l].n_embd;
                const int64_t ff = lay.fmt[(size_t) l].n_ff;
                mmq::choose_forms(lay.fmt[(size_t) l].gu_type, 2 * ff, ew, 16, nullptr);
                mmq::choose_forms(lay.fmt[(size_t) l].d_type, ew, ff, 16, nullptr);
                if (canon_prefill_layer(lay.fmt[(size_t) l])) {
                    mmq::choose_forms(strata::kernels::iq_mmq_fx(lay.fmt[(size_t) l].gu_type), 2 * ff, ew, 16, nullptr);
                    mmq::choose_forms(strata::kernels::iq_mmq_fx(lay.fmt[(size_t) l].d_type), ew, ff, 16, nullptr);
                }
            }
        // by the rows a layer's experts average, against this GPU's timing (a latent pack's experts have no FP16 path,
        // nor NVFP4's: the FP16 dequantizers do not apply the experts' tail scales)
        bool tails = false;
        for (const auto& f : lay.fmt) tails = tails || f.tail_off != 0;
        if (p.any && mmq_env() < 0 && !lay_latent(lay) && !tails) {
            int64_t first = 0;
            while (!p.layer[(size_t) first]) ++first;
            // as a chunk's layer launches them: MMQ_GROUP experts an int8 launch, each gathered into the group's
            // buffer first; the FP16 path's groups of g_expert_group (MMQ_GROUP at most)
            mmq::ExpertLaunches launches;
            launches.n_expert = lay.n_expert;
            launches.int8_group = MMQ_GROUP;
            launches.f16_group = std::min(MMQ_GROUP, g_expert_group);
            launches.int8_gathers = true;
            p.int8_below = mmq::int8_rows_below(lay.fmt[(size_t) first], (size_t) lay.blob_bytes(first),
                                                 strata::kernels::has_form(strata::kernels::MatrixForm::f16_grouped) ? 0 : INT64_MAX,
                                                 launches);
            if (p.int8_below == 0 && !p.canon) {   // FP16 at every size
                p = MmqPlan{};
                p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
            } else if (p.int8_below != INT64_MAX) {   // (with canon: the int8 products for the shared chunks only)
                p.fallback = true;   // both kinds of layer: their scratch at one place (moe_set_bytes)
            }
        }
        // the FP16 path's straight products timed for each layer's format here (mmq::direct_rows_most, kept), not in
        // the first prompt
        if (lay.native && !lay.mixed() && !lay_latent(lay))
            for (int64_t l = 0; l < layers; ++l)
                (void) mmq::direct_rows_most(lay.fmt[(size_t) l], (size_t) lay.blob_bytes(l));
        return p;
    });
}
// The MoE half's scratch, carve's order.  A layer reads its experts' rows either as FP16 (Xs, Hh) or as int8 (Xq, H,
// Hq), on m.cs, the layer before it done with them: a model with both kinds of layer (the int8 products lack some of
// its types: UD-Q4_K_XL) keeps the larger set's room, not both: 0.42 and 0.40 GB at an 8192-token chunk.  Their sum
// (with the expert groups', expert_group_bytes) cost an RTX 4070 the 8192 chunk at a 32K UD-Q4_K_XL prompt: 6144-token
// chunks streamed 36% more experts, 615 -> 460 tok/s.
// The latent MoE's (Edge0) prompt buffers, in carve's order: the int8 arm's (latent_mmq_d / latent_mmq_u) or the dp4a
// arm's (Prefill::latent_experts), sized by the chunk.  They live while the MoE stage runs (D, the experts, U) and
// nowhere else, so they are part of the stage's set (moe_set_bytes, carve): the prompt path's size (bytes_needed),
// what it borrows from the expert cache and how long a chunk it takes count them.  Allocated apart, they were not
// counted, and the cache's automatic size took their VRAM: the RX 9060 XT stopped a 32K prompt with "the latent
// scratch does not fit" at the default reserve (Edge0-120B-q3k, 2026-11-16).  Empty for a pack that is not latent.
constexpr int kLatentBatch = 32;   // the dp4a arm's staged blobs a batch
std::vector<size_t> latent_set_sizes(size_t T, const core::ModelGeometry& g) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t N = g.n_embd;
    if (!lay_latent(lay, N)) return {};
    const size_t ELL = (size_t) lay.fmt[0].n_embd, I = (size_t) lay.fmt[0].n_ff, TK = T * kModelK;
    const size_t G = (size_t) strata::core::kLatentGroups, lq_row = ELL / 32 * 36;
    if (latent_on_standard_path()) return {mmq::q8_bytes((int64_t) T, N), TK * 4, (G + 3) * 4};
    size_t blob = 0;
    for (int64_t l = 0; l < (int64_t) lay.fmt.size(); ++l) blob = std::max(blob, (size_t) lay.blob_bytes(l));
    return {T * G * ELL * 4, T * G * lq_row, T * (size_t) (N / 32) * 36, TK * ELL * 4, TK * lq_row,
            strata::kernels::native_expert_scratch_bytes((int64_t) TK, (int64_t) I), kLatentBatch * blob,
            (size_t) kLatentBatch * 8, (size_t) kLatentBatch * 8, ((size_t) kLatentBatch + 1) * 4,
            ((size_t) kLatentBatch + 1) * 4, 4, 4,
            TK * 4, TK * 4, TK * 4, TK * 4};
}

// A mixed (bih3 R1Q2) layer's resident experts in the prompt: in passes of whole experts whose rows fit the chunk,
// through the direct products (bih3_r1q2_prompt_groups) or the matrix ones (bih3_r1q2_prompt_mmq, at most
// kBih3PassExperts experts' codes a pass).  Their table a layer (bih3_meta, int32): the experts' blob pointers (two
// words each), K, row bounds (a pass's own, one more a pass) and the passes' routed rows.
constexpr size_t kBih3PassExperts = 32;
// The matrix passes from this many rows an expert on (a layer's average): the B70's Sync-S prompt of 1K (20 rows an
// expert) took 558 tok/s direct against 450 in the matrix passes, of 3.5K (70 rows) 579 against 685 (2026-11-20);
// the codes are decoded in the tile once a plane, three times a state, which the direct products' few rows do not pay.
constexpr int64_t kBih3MatrixRows = 48;
// A mixed layer whose experts average this many rows or more takes the shared FP16 path (each expert dequantized by
// bih3_r1q2_dequant_f16, the FP16 grouped products, as every native pack without int8 products), where the device has
// FP16 matrix engines.  16 is the fastest on the B70, the RTX 4070 and the RX 9060 XT (ROCm 7.2 and 10.1) alike, 8 the
// same: 1K prompts' layers average 21.5 to 37 rows an expert, and their prefill runs against 48 +19 to 35% on the B70,
// +27 to 60% on the RTX and +4 to 20% on the RX; the 4K prompt the same (2026-11-21).  XESTRATA_BIH3_F16_ROWS sets the
// rows, XESTRATA_BIH3_PROMPT_F16=0|1 fixes the choice (A/B).
constexpr int64_t kBih3F16Rows = 16;
bool bih3_prompt_f16(int64_t rows, int64_t experts) {
    static const int env = [] {
        const char* v = strata::env_get("BIH3_PROMPT_F16");
        return v == nullptr || v[0] == '\0' ? -1 : (int) std::strtol(v, nullptr, 10);
    }();
    if (env >= 0) return env != 0;
    static const int64_t min_rows = [] {
        const char* v = strata::env_get("BIH3_F16_ROWS");
        return v == nullptr || v[0] == '\0' ? kBih3F16Rows : (int64_t) std::strtol(v, nullptr, 10);
    }();
    return strata::kernels::has_form(strata::kernels::MatrixForm::f16_grouped) && rows >= min_rows * experts;
}
size_t bih3_meta_ints(size_t T, int64_t k, int64_t n_expert) { return (size_t) (6 * n_expert + 2) + T * (size_t) k; }

// Keep the MoE tables and combine inputs at the front. The later temporaries (shared gate/up, quantization,
// latent products) are dead before the fused combine writes the next half's HC rows.
Alloc moe_front_layout(size_t T, const core::ModelGeometry& g, bool mix_mode = false) {
    const MmqPlan& mp = mmq_plan();
    const bool fb = chunk_needs_fallback(T, g.n_expert, mp);
    const size_t N = (size_t) g.n_embd, FF2 = (size_t) (2 * g.n_ff);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * (size_t) g.n_expert, ok); a.take<float>(T * kModelK, ok); a.take<int32_t>(T * kModelK, ok);
    if (mix_mode) {
        a.take<float>(T * N, ok); a.take<float>(T, ok);
        return a;
    }
    a.take<int32_t>(T * kModelK, ok); a.take<int32_t>(T * kModelK, ok);
    const size_t GR = mp.any && !fb ? (size_t) mmq_group_rows_cap(T) : T * kModelK;   // as carve()
    a.take<float>(GR * FF2, ok);
    a.take<float>(T * kModelK * N, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    return a;
}
uint64_t moe_set_bytes(size_t T, const core::ModelGeometry& g, bool mix_mode = false) {
    const size_t N = (size_t) g.n_embd, FF = (size_t) g.n_ff;
    Alloc a = moe_front_layout(T, g, mix_mode);
    bool ok = true;
    a.take<float>(T * FF, ok); a.take<float>(T * FF, ok); a.take<uint16_t>(T * FF, ok);
    if (mix_mode) {
        const size_t mix_scr = strata::kernels::iqr::moe_ffn_scratch_bytes(
            (int) T, (int) kModelK, (int) g.n_expert, (int) N, (int) FF, /*has_gate=*/true, /*bf16_io=*/true,
            strata::kernels::iqr::ActScaleMode::Group128);
        a.take<uint8_t>(mix_scr, ok);
        return a.used;
    }
    const MmqPlan& mp = mmq_plan();
    const bool fb = chunk_needs_fallback(T, g.n_expert, mp);
    const size_t GR = mp.any && !fb ? (size_t) mmq_group_rows_cap(T) : T * kModelK;
    Alloc q8 = a;
    if (fb) {
        if (!xs_in_dm()) a.take<uint16_t>(T * kModelK * N, ok);
        a.take<uint16_t>(T * kModelK * FF, ok);
    }
    if (mp.any) {
        q8.take<uint8_t>(mmq::q8_bytes((int64_t) (T * kModelK), (int64_t) N), ok);
        q8.take<float>(GR * FF, ok);
        q8.take<uint8_t>(mmq::q8_bytes((int64_t) GR, (int64_t) FF), ok);
    }
    Alloc all = a;   // carve's order: the larger of the two sets, then the latent buffers
    all.used = std::max(a.used, q8.used);
    for (const size_t bytes : latent_set_sizes(T, g)) all.take<uint8_t>(bytes, ok);
    if (strata::kernels::cpu::expert_layout().mixed()) {
        all.take<float>(T * N, ok);
        all.take<uint8_t>(T * (N / 32) * 36, ok);
        all.take<uint8_t>(strata::kernels::bih3_r1q2_prompt_scratch_bytes((int64_t) T, (int64_t) N, (int64_t) FF), ok);
        all.take<int32_t>(bih3_meta_ints(T, kModelK, g.n_expert), ok);
        all.take<uint8_t>(kBih3PassExperts * strata::kernels::bih3_r1q2_code_bytes((int64_t) N, (int64_t) FF), ok);
    }
    return all.used;
}
uint64_t hc_set_bytes(size_t T, const core::ModelGeometry& g, bool include_xn16 = true) {
    const size_t D = (size_t) g.hc_dim(), LR = (size_t) g.hc_lr;
    Alloc a; a.count_only = true; bool ok = true;
    if (include_xn16) a.take<uint16_t>(T * D, ok);
    a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok); a.take<float>(T * D, ok);
    if (bf16x2_hc()) { a.take<uint16_t>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    return a.used;
}
bool split_hc_rows() {
    return hc_in_region() && expert_stream_overlap_enabled() && hc_prefill_fuse_enabled() &&
           !prefill_fp32_ref_enabled() && !bf16x2_hc();
}
uint64_t xn16_region_offset(size_t T, const core::ModelGeometry& g, bool mix_mode = false) {
    // In mix_mode, deferred BF16 combine reads slot_map and dn_out from mix_moe_scratch, so place xn16 after it.
    const uint64_t moe_off = mix_mode ? moe_set_bytes(T, g, true) : moe_front_layout(T, g, false).used;
    return std::max(hc_set_bytes(T, g, false), moe_off);
}
uint64_t scratch_region_bytes(size_t T, const core::ModelGeometry& g, int64_t cap, int64_t max_blocks,
                              int64_t sel_batch, int64_t attn_batch, const strata::kernels::QsaShapes& s,
                              bool mix_mode = false) {
    const size_t D = (size_t) g.hc_dim();
    uint64_t hc = 0;
    if (split_hc_rows()) {
        Alloc tail;
        tail.count_only = true;
        tail.used = xn16_region_offset(T, g, mix_mode);
        bool ok = true;
        tail.take<uint16_t>(T * D, ok);
        hc = tail.used;
    } else if (hc_in_region()) {
        hc = hc_set_bytes(T, g);
    }
    return std::max({gdn_set_bytes(T, g), qsa_set_bytes(T, g, cap, max_blocks, sel_batch, attn_batch, s),
                     moe_set_bytes(T, g, mix_mode), hc});
}

uint64_t expert_group_bytes(size_t T, const core::ModelGeometry& g) {
    const MmqPlan& mp = mmq_plan();
    Alloc dq, q8;
    dq.count_only = q8.count_only = true;
    bool ok = true;
    if (chunk_needs_fallback(T, g.n_expert, mp)) {
        dq.take<uint16_t>((size_t) (g_expert_group * gu_elems_of(g)), ok);
        dq.take<uint16_t>((size_t) (g_expert_group * d_elems_of(g)), ok);
    }
    if (mp.any && (int64_t) T >= stream_all_min()) {
        q8.take<uint8_t>(MMQ_GROUP * mp.gu_max, ok);
        q8.take<uint8_t>(MMQ_GROUP * mp.d_max, ok);
    }
    return std::max(dq.used, q8.used);
}
}

// XESTRATA_PLE_COMPACT=auto: one 512-token chunk's PLE landing, the host gather included, timed in turn at the first
// init - the host dequant and 10,240 floats a token over the link against the raw IQ4_NL rows (1,440 bytes a token)
// and the device's dequant.  The compact form is taken when it is 3% faster: upstream's reporters had +1.0..1.7% of a
// prompt on a PCIe Gen2 x4 link, and a Gen4 x16 link is where it saves nothing.  The copy stream goes with it: the same
// bytes and kernels, the upload moved off the compute stream.
void ple_landing_probe(void* stream, strata::kernels::PleTable& table, int64_t chunk, int64_t n_embd) {
    constexpr int64_t kTokens = 512, kRounds = 2;
    const int64_t T = std::min<int64_t>(chunk, kTokens);
    const uint64_t nrows = table.rows();
    std::vector<uint32_t> rows((size_t) T * strata::kernels::PLE_N_HEADS);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = (uint32_t) ((i * 2654435761u) % (nrows != 0 ? nrows : 1));
    std::vector<float> floats((size_t) T * (size_t) n_embd);
    std::vector<uint8_t> raw((size_t) T * strata::kernels::PLE_N_HEADS * table.row_bytes());
    void* fdev = nullptr;
    void* rdev = nullptr;
    const bool alloc = strata::gpu::alloc_device(&fdev, floats.size() * 4) && strata::gpu::alloc_device(&rdev, raw.size());
    if (!alloc) {
        if (fdev != nullptr) strata::gpu::free(fdev);
        if (rdev != nullptr) strata::gpu::free(rdev);
        std::fprintf(stderr, "prefill: the PLE landing's timing: no device memory for 512 tokens: the host dequant\n");
        ple_compact_pick = 0;
        ple_copy_stream_pick = 0;
        return;
    }
    const auto now = [] { return std::chrono::steady_clock::now(); };
    std::string e;
    auto time_of = [&](bool compact) {
        const auto t0 = now();
        if (compact) {
            if (!table.can_gather_raw()) return -1.0;
            if (!table.gather_raw(rows.data(), (size_t) T, raw.data(), e)) return -1.0;
            if (!strata::gpu::copy_async(rdev, raw.data(), raw.size(), stream)) return -1.0;
            strata::kernels::ple_dequant(table.format_id(), (const uint8_t*) rdev,
                                         T * strata::kernels::PLE_N_HEADS, table.fp8_scale(),
                                         (float*) fdev, stream, table.head_dim());
        } else {
            if (!table.gather_batch(rows.data(), (size_t) T, floats.data(), e)) return -1.0;
            if (!strata::gpu::copy_async(fdev, floats.data(), floats.size() * 4, stream)) return -1.0;
        }
        if (!strata::gpu::stream_sync(stream)) return -1.0;
        return std::chrono::duration<double, std::milli>(now() - t0).count();
    };
    double host = 1e30, compact = 1e30;
    for (int r = 0; r < kRounds; ++r) {
        if (const double t = time_of(false); t >= 0.0) host = std::min(host, t);
        if (const double t = time_of(true); t >= 0.0) compact = std::min(compact, t);
    }
    strata::gpu::free(fdev);
    strata::gpu::free(rdev);
    const bool on = compact >= 0.0 && host < 1e29 && compact <= 0.97 * host;
    ple_compact_pick = on ? 1 : 0;
    ple_copy_stream_pick = on ? 1 : 0;
    auto text = [](double ms) {
        if (ms >= 1e29) return std::string("did not run");
        char b[48];
        std::snprintf(b, sizeof b, "%.2f ms", ms);
        return std::string(b);
    };
    std::fprintf(stderr, "prefill: the PLE landing of %lld tokens: the host dequant %s, the raw rows and the device's "
                         "dequant %s: the %s (XESTRATA_PLE_COMPACT=0/1 picks one)\n", (long long) T,
                 text(host).c_str(), text(compact).c_str(), on ? "raw rows" : "host dequant");
}

// The latent MoE's prompt arm (Edge0): the chunk's rows through D, the grouped native experts at the latent width
// over the staged blobs, U back to the shell's width, the combine.  All routed experts on the GPU (the CPU share
// and the helper are the decode's; the prompt path's int8 MMQ machinery is the non-latent arm).  The experts are
// taken in batches of kLatBatch: a batch's non-resident blobs DMA into the batch's buffers, the grouped kernel
// reads them where they are (a resident expert in its cache slot), the buffers go back to the next batch once the
// kernel has read them.  The rows stay in routing order (ent_dst = the route), so U and the combine read them as
// the router gave them.  Written after edge0-strata's prefill latent arm, on XeStrata's grouped native kernel.
// The latent MoE's prompt arm on the int8 matrix units (iq_mmq): D, the experts (Q3_K gate/up, IQ4_NL down at the
// latent width), U, each a grouped MMQ product.  The same implementation the standard experts take (Intel's XMX,
// NVIDIA's mma, RDNA's WMMA, dp4a where no matrix unit), so the fast path is not a second copy.  The latent-specific
// glue is only the row maps: D's group rows, the experts' token*G+label activation rows, U's bucketing by group.
// gu reads the absolute expert-order bounds (the whole xlq), down the group's relative ones (its own hq); U treats
// the G groups as experts.  Written after edge0-strata's moe_fused, on XeStrata's mmq.
// The latent MoE (Edge0) on the standard expert path's int8 products: the experts are an ordinary MoE layer at the
// latent width ELL, whose rows are the D stage's (row token*G + label of the expert's group) and whose outputs (yl,
// ELL wide) U takes back to the shell's width.  latent_mmq_d runs before the experts (D, its column scales, the U
// stage's tables, the combine's slots); latent_mmq_u after them.  The experts themselves are the standard path's:
// its staging, in-place reads and groups.
bool Prefill::latent_mmq_d(int64_t l, int64_t T, int64_t K, Impl& m, std::string& err) {
    using namespace strata::kernels;
    const int64_t N = m.g->n_embd, ELL = m.lat_ELL_;
    const int G = m.lat_G_, E = (int) m.g->n_expert;
    const int du_t = m.lat_fmt_ == 4 ? 2 : 8;   // ggml's Q4_0 / Q8_0 (the latent pack codes Q4_0 as fmt 4)
    const size_t row_b = m.lat_fmt_ == 4 ? 18 : 34;
    const size_t d_bytes = (size_t) G * (size_t) ELL * (size_t) (N / 32) * row_b;
    if (!m.lmmq_forms_) {   // the buffers are the MoE stage's (carve)
        mmq::choose_forms(du_t, G * ELL, N, 1, m.cs);
        mmq::choose_forms(du_t, N, ELL, G, m.cs);
        m.lmmq_forms_ = true;
    }
    // U's tables: the routes bucketed by their expert's group (U takes the G groups as experts), each bucket in the
    // experts' row order; idsU maps a bucket row to its yl row, and the combine reads a route's U row (slot)
    const int32_t* labels = m.lat_labels_.data() + (size_t) l * E;
    m.lmmq_ids_h_.resize((size_t) (T * K));
    m.lmmq_bnd_h_.resize(static_cast<size_t>(G) + 3);
    std::vector<int32_t> route_of((size_t) (T * K));
    for (int64_t i = 0; i < T * K; ++i) route_of[(size_t) m.slot_host[(size_t) i]] = (int32_t) i;
    m.lmmq_bnd_h_[0] = 0;
    m.lmmq_bnd_h_[1] = (int32_t) T;
    {
        int64_t u = 0;
        m.lmmq_bnd_h_[2] = 0;
        for (int gg = 0; gg < G; ++gg) {
            for (int64_t r = 0; r < T * K; ++r) {
                const int32_t i = route_of[(size_t) r];
                if (labels[m.ids_host[(size_t) i]] != gg) continue;
                m.lmmq_ids_h_[(size_t) u] = (int32_t) r;
                m.slot_host[(size_t) i] = (int32_t) u;
                ++u;
            }
            m.lmmq_bnd_h_[static_cast<size_t>(gg) + 3] = (int32_t) u;
        }
    }
    m.lmmq_ids_h_.to_device(m.lmmq_ids_, m.cs);
    m.lmmq_bnd_h_.to_device(m.lmmq_bounds_, m.cs);
    m.slot_host.to_device(m.slot_dev, m.cs);
    // D: the chunk's rows through the layer's D, then the column scales
    if (!m.lat_stream_in(l)) {
        err = "prefill: the latent D/U copy of layer " + std::to_string(l) + ": " + strata::gpu::last_error();
        return false;
    }
    mmq::quantize(m.mixed, nullptr, m.lmmq_xq_, du_t, N, N, T, m.cs);
    mmq::Product d;
    d.w = m.lat_d_at(l, d_bytes); d.type = du_t; d.w_rows = G * ELL; d.w_cols = N;
    d.expert_bytes = mmq::matrix_bytes(du_t, G * ELL, N); d.n = 1; d.xq = m.lmmq_xq_;
    d.bounds = m.lmmq_bounds_; d.ids = m.ids_identity; d.total_rows = T; d.max_rows = T; d.rows = T;
    d.dst = m.lmmq_xl_; d.ld_dst = G * ELL;
    m.mmq_ctx->run(d, m.cs);   // the column scales: in the experts' quantize (run_impl)
    return true;
}

bool Prefill::latent_mmq_u(int64_t l, int64_t T, int64_t K, Impl& m, std::string&) {
    const int64_t N = m.g->n_embd, ELL = m.lat_ELL_;
    const int G = m.lat_G_;
    const int du_t = m.lat_fmt_ == 4 ? 2 : 8;
    const size_t row_b = m.lat_fmt_ == 4 ? 18 : 34;
    const size_t u_bytes = (size_t) G * (size_t) N * (size_t) (ELL / 32) * row_b;
    mmq::quantize(m.lmmq_yl_, m.lmmq_ids_, m.lmmq_ylq_, du_t, ELL, ELL, T * K, m.cs);
    int64_t maxr = 0;
    for (int gg = 0; gg < G; ++gg)
        maxr = std::max<int64_t>(maxr, m.lmmq_bnd_h_[static_cast<size_t>(gg) + 3] - m.lmmq_bnd_h_[static_cast<size_t>(gg) + 2]);
    mmq::Product up;
    up.w = m.lat_u_at(l, u_bytes); up.type = du_t; up.w_rows = N; up.w_cols = ELL;
    up.expert_bytes = mmq::matrix_bytes(du_t, N, ELL); up.n = G; up.xq = m.lmmq_ylq_;
    up.bounds = m.lmmq_bounds_ + 2; up.ids = m.ids_identity; up.total_rows = T * K; up.max_rows = maxr; up.rows = T * K;
    up.dst = m.Dm; up.ld_dst = N;
    m.mmq_ctx->run(up, m.cs);
    return true;
}

bool Prefill::latent_experts(int64_t l, int64_t T, int64_t K, Impl& m, std::string& err) {
    using namespace strata::kernels;
    const int64_t N = m.g->n_embd, ELL = m.lat_ELL_, I = m.lat_I_;
    const int G = m.lat_G_, E = (int) m.g->n_expert;
    const auto& lay = cpu::expert_layout();
    const auto& f = lay.fmt[(size_t) l];
    const size_t row_b = m.lat_fmt_ == 4 ? 18 : 34;
    const size_t d_bytes = (size_t) G * (size_t) ELL * (size_t) (N / 32) * row_b;
    const size_t u_bytes = (size_t) G * (size_t) N * (size_t) (ELL / 32) * row_b;
    const size_t blob_bytes = (size_t) lay.blob_bytes(l);
    constexpr int kLatBatch = kLatentBatch;
    if (!m.lat_events_) {   // the buffers are the MoE stage's (carve)
        bool ok = true;
        for (int s = 0; s < 2 && ok; ++s) ok = strata::gpu::event_create(&m.lat_tbl_ev[s]);
        if (!ok) { err = "prefill: the latent arm's events could not be made"; return false; }
        m.lat_events_ = true;
        strata::gpu::event_record(m.used[0], m.cs);   // a valid marker: the first batch's DMA may wait on it
    }
    // D: the chunk's rows through the layer's D, the column scales, the experts' q8_1 image
    if (!m.lat_stream_in(l)) {
        err = "prefill: the latent D/U copy of layer " + std::to_string(l) + ": " + strata::gpu::last_error();
        return false;
    }
    quantize_q8_1(m.mixed, m.lat_xq_, N, T, Q81Rule::Canon, m.cs);
    native_mmvq(m.lat_fmt_ == 4 ? 2 : 8, m.lat_d_at(l, d_bytes), m.lat_xq_, m.lat_xl_, (int) N, (int) (G * ELL),
            (int) T, m.cs);
    latent_colscale_rows(m.lat_xl_, T * G, (int) ELL, latent_colscale_dev((int) l, (int) ELL), m.cs);
    quantize_q8_1(m.lat_xl_, m.lat_xlq_, ELL, T * G, Q81Rule::Canon, m.cs);
    // the routes of each expert (routing order), and the experts this layer routes to
    std::vector<std::vector<int32_t>> routes((size_t) E);
    for (int64_t i = 0; i < T * K; ++i) routes[(size_t) m.ids_host[(size_t) i]].push_back((int32_t) i);
    std::vector<int32_t> order;
    for (int32_t e = 0; e < E; ++e) if (!routes[(size_t) e].empty()) order.push_back(e);
    const NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, ELL, I, f.up_type);
    const int32_t* labels = m.lat_labels_.data() + (size_t) l * E;
    // The experts neither the cache nor page-locked RAM holds go through the stager's pinned ring, as on the standard
    // path: a copy straight from pageable memory (the model file's mapping, a RAM copy the PC could not lock) hands the
    // GPU's runtime the caller's pages, and where the OS takes those back the GPU's queues are suspended.  On a PC
    // whose RAM is smaller than the experts the chunk stopped there for good (RX 9060 XT, 15 GiB of RAM, Edge0-120B,
    // 2026-11-21: one expert's copy did not return in 16 minutes; through the ring the same reads finish).
    std::vector<int> job_of(order.size(), -1);
    {
        std::vector<Stager::Job> js;
        for (size_t j = 0; j < order.size(); ++j) {
            const int32_t e = order[j];
            if (m.host_res && m.cache && m.host_res[(size_t) l * E + e] >= 0) continue;
            const bool tr = m.src->transient(l, e);   // copied by the source (never pinned)
            if (!tr && m.src->pinned(l, e)) continue;
            const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
            if (!tr && !b) { err = "prefill: expert source has no blob"; return false; }
            job_of[j] = (int) js.size();
            js.push_back({b, blob_bytes, tr ? m.src : nullptr, (int32_t) l, e});
        }
        m.stager->start(std::move(js));
    }
    struct StagerDone {
        Stager* st;
        ~StagerDone() { st->finish(); }
    } stager_done{m.stager.get()};
    int bi = 0;
    for (size_t b0 = 0; b0 < order.size(); b0 += kLatBatch, ++bi) {
        const size_t b1 = std::min(order.size(), b0 + kLatBatch);
        const int ng = (int) (b1 - b0);
        const int s = bi & 1;
        // set s's host source was last read by batch bi-2's upload: wait for that copy before rewriting it here
        if (bi >= 2) strata::gpu::event_sync(m.lat_tbl_ev[s]);
        auto& ptrs = m.lat_h_ptrs[s];
        auto& start = m.lat_h_start[s];
        auto& dst = m.lat_h_dst[s];
        auto& tok = m.lat_h_tok[s];
        ptrs.resize((size_t) ng * 2);
        start.resize((size_t) ng + 1);
        dst.resize((size_t) (T * K));
        tok.resize((size_t) (T * K));
        m.lat_h_ng[s].resize(1);
        // the batch's blobs: a resident expert in its cache slot, the others DMA into the batch's buffers
        bool dma = false;
        for (size_t j = b0; j < b1; ++j) {
            const int32_t e = order[j];
            const int32_t slot = (m.host_res && m.cache) ? m.host_res[(size_t) l * E + e] : -1;
            unsigned long long p;
            if (slot >= 0) {
                p = (unsigned long long) m.cache->device_slot(slot);
            } else {
                // page-locked RAM is read in place; the others from the stager's pinned buffer (it waits if behind)
                const uint8_t* b = job_of[j] < 0 ? m.src->blob(l, e) : m.stager->wait(job_of[j]);
                if (b == nullptr) { err = "prefill: expert source has no blob"; return false; }
                if (m.stager->failed.exchange(false)) { err = "prefill: the expert source could not copy a blob"; return false; }
                strata::gpu::stream_wait_event(m.copy, m.used[0]);   // the last batch's kernel has read the buffers
                strata::gpu::copy_async(m.lat_blobs_ + (j - b0) * blob_bytes, b, blob_bytes, m.copy);
                if (job_of[j] >= 0) m.stager->issued_one(job_of[j], m.copy);
                p = (unsigned long long) (m.lat_blobs_ + (j - b0) * blob_bytes);
                dma = true;
            }
            std::memcpy(&ptrs[2 * (j - b0)], &p, 8);
        }
        if (dma) {
            strata::gpu::event_record(m.copied[0], m.copy);
            strata::gpu::stream_wait_event(m.cs, m.copied[0]);
        }
        // the batch's entry tables: the routes in expert order, ent_dst = the route, ent_tok = its xl row
        start[0] = 0;
        int64_t nd = 0;
        for (size_t j = b0; j < b1; ++j) {
            const int32_t e = order[j];
            const int32_t g = labels[e];
            for (const int32_t i : routes[(size_t) e]) {
                dst[nd] = i;
                tok[nd] = (i / (int32_t) K) * G + g;
                ++nd;
            }
            start[j - b0 + 1] = (int32_t) nd;
        }
        dst.resize((size_t) nd); tok.resize((size_t) nd);
        // upload set s on m.cs through the pinned copy kernel (fast, not the pageable copy engine), ordered with
        // the kernels: batch bi-1's kernel reads set (bi-1)&1, and batch bi+1's upload of this set is ordered after
        // this batch's kernel, so the device tables never race.  No stream_sync between batches: the host runs
        // ahead, bounded only by the per-set event above.
        m.lat_h_ng[s][0] = ng;
        ptrs.to_device((int32_t*) m.lat_ptrs_[s], m.cs);
        start.to_device(m.lat_start_[s], m.cs);
        m.lat_h_ng[s].to_device(m.lat_ng_[s], m.cs);
        dst.to_device(m.lat_dst_[s], m.cs);
        tok.to_device(m.lat_tok_[s], m.cs);
        strata::gpu::event_record(m.lat_tbl_ev[s], m.cs);
        native_expert_grouped(L, m.lat_ptrs_[s], m.lat_start_[s], m.lat_ng_[s], m.lat_dst_[s], m.lat_tok_[s], ng, nd,
                              m.lat_xlq_, m.lat_scratch_, m.lat_yl_, m.cs, ng);
        strata::gpu::event_record(m.used[0], m.cs);   // the batch's blobs read: the next batch may reuse them
    }
    // U: each route's latent output back to the shell's width, then the combine (the rows are in routing order)
    quantize_q8_1(m.lat_yl_, m.lat_ylq_, ELL, T * K, Q81Rule::Canon, m.cs);
    latent_u_grouped(m.lat_u_at(l, u_bytes), m.lat_ylq_, m.ids, m.lat_labels_dev_ + (size_t) l * E, E, T * K,
                     (int) ELL, (int) N, m.Dm, m.cs, m.lat_fmt_);
    m.slot_host.resize((size_t) (T * K));
    for (int64_t i = 0; i < T * K; ++i) m.slot_host[(size_t) i] = (int32_t) i;   // the identity: the rows are in routing order
    m.slot_host.to_device(m.slot_dev, m.cs);
    moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
    return true;
}

void Prefill::set_mix_loader(core::MixLoader* loader) {
    if (impl_) impl_->mix_moe = loader;
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    Impl& m = *impl_;
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = stream; m.stats = &stats_;
    const int64_t N = g.n_embd, D = g.hc_dim();
    const core::OnDevice on_device(m.device);
    if ((g.n_embd != 2560 && g.n_embd != 2048) || g.hc != HC || (g.hc_lr != 320 && g.hc_lr != 256) ||
        g.n_expert < 1 || ss.k < 1 || ss.k > kModelK) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    const int64_t k_use = g_prefill_k > 0 ? g_prefill_k : ss.k;
    if (k_use < 1 || k_use > kModelK) {
        err = "prefill: routed experts per token " + std::to_string(k_use) + " exceeds " + std::to_string(kModelK);
        return false;
    }
    m.K = k_use;
    m.device = strata::core::current_device();
    m.dynamic_chunk_cap = dynamic_chunk_cap(m.device);
    {   // NVFP4 experts carry per-expert scales that only the int8 products apply (mmq::swiglu_tails)
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].tail_off != 0 && (l >= mmq_plan().layer.size() || !mmq_plan().layer[l])) {
                err = "prefill: NVFP4 experts need the int8 products (XESTRATA_PREFILL_MMQ=0, or a GPU without them)";
                return false;
            }
    }
    int64_t tr_last = pf_alloc_trace() ? pf_free_mib() : 0;
    pf_mark("init: start (host sides, then the chunk's buffers)", tr_last);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    // the DFlash2 drafter's taps (set_taps): this stage's share of the layers, below the last
    tap_local_.clear();
    tap_slot_.assign((size_t) g.n_layers, -1);
    for (int l : tap_layers_) {
        const int l_exec = tap_next_attn_mix_ ? (l + 1) : l;
        if (l >= 0 && l < g.n_layers - 1 && l_exec >= stage_lb_ && l_exec < stage_le_ && l_exec < g.n_layers) {
            tap_slot_[(size_t) l_exec] = (int) tap_local_.size();
            tap_local_.push_back(l);
        }
    }
    tap_n_ = N;
    if (!tap_local_.empty() && tap_dev_ == nullptr) {
        if (tap_cap_ < 1 || !strata::gpu::alloc_device(&tap_dev_, (size_t) tap_cap_ * tap_local_.size() * N * 4)) {
            err = "prefill: the DFlash2 tap staging does not fit";
            return false;
        }
        tap_alloc_ = tap_cap_;
    }
    // Boundary handoff transport selection (v5 §2.1.1 / §2.1.3): SameDevice -> DualStaging / SharedPinned / Peer.
    const int next_dev = next_ != nullptr && next_->local_next() != nullptr ? next_->local_next()->device() : -1;
    m.hand_next_dev = next_dev;
    m.hand_codec = strata::core::resolve_handoff_codec();
    m.hand_elem_bytes = (m.hand_codec == strata::core::HandoffCodec::Bf16) ? 2u : 4u;
    if (next_ != nullptr) {
        if (m.hand_codec == strata::core::HandoffCodec::Bf16) {
            std::string bf_err;
            const bool tx_ok = ensure_bf16_scratch(chunk, bf_err);
            const bool rx_ok = tx_ok && next_->local_next() != nullptr &&
                               next_->local_next()->ensure_bf16_scratch(chunk, bf_err);
            if (!rx_ok) {
                std::fprintf(stderr, "xestrata prefill: BF16 handoff scratch unavailable (%s); falling back to FP32\n",
                             bf_err.c_str());
                m.hand_codec = strata::core::HandoffCodec::Fp32;
                m.hand_elem_bytes = 4u;
            }
        }
        size_t row_bytes = 0, full_bytes = 0;
        if (!core::checked_mul_size((size_t) D, m.hand_elem_bytes, row_bytes) ||
            !core::checked_mul_size((size_t) chunk, row_bytes, full_bytes)) {
            err = "prefill: handoff buffer size overflow";
            return false;
        }
        strata::core::TransportSelection sel;
        if (next_dev >= 0) {
            std::string sel_err;
            if (!strata::core::select_transport(m.device, next_dev, full_bytes, sel, sel_err)) {
                err = "prefill: boundary transport probe failed: " + sel_err;
                return false;
            }
        } else {
            sel.kind = strata::core::TransportKind::DualStaging;
            sel.reason = "external_link";
        }
        m.hand_transport = sel.kind;
        m.hand_rows_cap = chunk;
        // Peer / SameDevice: verify receiver double-buffered d_hand_in[2]; degrade cleanly if OOM.
        if (m.hand_transport == strata::core::TransportKind::SameDevice ||
            m.hand_transport == strata::core::TransportKind::Peer) {
            std::string peer_err;
            bool peer_ok = next_->local_next() != nullptr &&
                           next_->local_next()->ensure_peer_rx(chunk, m.hand_elem_bytes, peer_err);
            if (peer_ok && m.hand_transport == strata::core::TransportKind::Peer) {
                if (strata::gpu::enable_peer_access(m.device, next_dev)) {
                    m.hand_peer_held = true;
                } else {
                    peer_ok = false;
                    peer_err = strata::gpu::last_error();
                }
            }
            if (!peer_ok) {
                std::fprintf(stderr, "xestrata prefill: peer/same-device handoff degraded (%s); using host transport\n",
                             peer_err.c_str());
                m.hand_transport = (strata::core::shared_pinned_on() && next_dev >= 0 && next_dev != m.device)
                                       ? strata::core::TransportKind::SharedPinned
                                       : strata::core::TransportKind::DualStaging;
            }
        }
        // Host transports (SharedPinned or DualStaging) with row-cap halving down to 1 row on host OOM.
        if (m.hand_transport == strata::core::TransportKind::SharedPinned) {
            int64_t cap = chunk;
            bool ok_sp = false;
            std::string why;
            while (cap >= 1) {
                const size_t b_cap = (size_t) cap * row_bytes;
                bool both = true;
                for (int b = 0; b < 2; ++b) {
                    if (!m.hand_shared[b].alloc(b_cap, {m.device, next_dev}, why)) {
                        both = false;
                        break;
                    }
                }
                if (both) {
                    m.hand[0] = m.hand_shared[0].data();
                    m.hand[1] = m.hand_shared[1].data();
                    m.hand_rows_cap = cap;
                    ok_sp = true;
                    break;
                }
                std::string rel_err;
                (void) m.hand_shared[0].release_checked(rel_err);
                (void) m.hand_shared[1].release_checked(rel_err);
                if (cap == 1) break;
                cap /= 2;
            }
            if (!ok_sp) {
                std::fprintf(stderr, "xestrata prefill: SharedPinned handoff unavailable (%s); using DualStaging\n",
                             why.c_str());
                m.hand_transport = strata::core::TransportKind::DualStaging;
            }
        }
        if (m.hand_transport == strata::core::TransportKind::DualStaging) {
            int64_t cap = chunk;
            bool ok_ds = false;
            while (cap >= 1) {
                const size_t b_cap = (size_t) cap * row_bytes;
                bool both = true;
                for (int b = 0; b < 2; ++b) {
                    if (!strata::gpu::alloc_host(&m.hand[b], b_cap)) { both = false; break; }
                    if (next_dev >= 0) {
                        const core::OnDevice on_rx(next_dev);
                        if (!strata::gpu::alloc_host(&m.hand_rx_host[b], b_cap)) { both = false; break; }
                    }
                }
                if (both) {
                    m.hand_rows_cap = cap;
                    ok_ds = true;
                    break;
                }
                for (int b = 0; b < 2; ++b) {
                    if (m.hand[b] != nullptr) { strata::gpu::free(m.hand[b]); m.hand[b] = nullptr; }
                    if (m.hand_rx_host[b] != nullptr) {
                        const core::OnDevice on_rx(next_dev);
                        strata::gpu::free(m.hand_rx_host[b]);
                        m.hand_rx_host[b] = nullptr;
                    }
                }
                if (cap == 1) break;
                cap /= 2;
            }
            if (!ok_ds) {
                err = "prefill: the layer split's hand-off host buffers do not fit even for 1 row";
                return false;
            }
        }
    }
    if (next_ != nullptr) {   // validate XESTRATA_HANDOFF_PIPE up front and allocate 16 piece events per plane
        strata::core::HandoffPipePlan check_plan;
        if (!resolve_handoff_pipe_env(std::max<int64_t>(1, chunk), check_plan, err, /*auto_allow_pipe=*/true)) {
            return false;
        }
        if (m.hand_pieces == 0) {
            bool ok = true;
            auto make = [](strata::gpu::Event*& e) { return e != nullptr || strata::gpu::event_create(&e); };
            for (int b = 0; b < 2; ++b) {
                ok = ok && make(m.hand_done[b]);
                for (int i = 0; ok && i < kHandPiecesMax; ++i) ok = make(m.hand_ev[b][i]);
            }
            if (!ok) { err = "prefill: the layer split's hand-off events (XESTRATA_HANDOFF_PIPE)"; return false; }
            m.hand_pieces = kHandPiecesMax;
        }
    }
    if (m.tok_dev == nullptr) {
        if (!strata::gpu::alloc_device((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t))) {
            err = "prefill: the token id buffer";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
    m.copy = strata::gpu::stream_create_copy();
    if (!m.copy) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    m.borrow_base = static_cast<uint8_t*>(borrow);
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < RING_MAX; ++i) {
        if (!strata::gpu::event_create(&m.copied[i])) ok = false;
        if (!strata::gpu::event_create(&m.used[i])) ok = false;
    }
    for (int p = 0; p < 2; ++p)
        if (!m.mgrp_used[p] && !strata::gpu::event_create(&m.mgrp_used[p])) ok = false;
    if (!m.stager && src != nullptr && MAXBLOB() > 0) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = strata::env_get("STAGER_THREADS");   // D-5: the host copy threads of unpinned blobs
        // The GGUF read in place (the low-RAM mode): most of a chunk's blobs are page faults on the SSD, so the copies
        // need many reads in flight (upstream 361537b: 32 threads and a 128-deep ring, measured on an RTX 5070 / NVMe
        // PC).  Here as many threads as the CPU has, up to 32, and a ring 4 x as deep; every other source keeps
        // the defaults.
        bool files = false;
        for (int64_t l = 0; src != nullptr && !files && l < g.n_layers; ++l)
            for (int64_t e = 0; !files && e < g.n_expert; ++e) files = src->transient(l, e);
        // #1353 (upstream 83a7dbc0): ... but a source answers transient() for every blob it copies out of the GGUF,
        // including the ones whose pages are already in the page cache (a Q8 pack on a big-RAM box with a warm cache).
        // Those copies are memcpy from RAM, where 32 threads and a 128-deep ring ran 4-7x slower than the defaults.  So
        // ask the OS: the SSD profile only when fewer than 90% of a sample of the blobs' pages are resident (-1: it
        // cannot tell, keep it).
        if (files && !stv) {
            const char* ev = strata::env_get("STAGER_SSD");   // 1 / 0: force the profile (A/B, support)
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n",
                             warm * 100.0);
            }
        }
        const int threads = stv ? std::clamp((int) std::strtol(stv, nullptr, 10), 1, 32)
                          : files ? std::clamp(hw, 4, 32) : std::max(2, std::min(4, hw / 4));
        if (files && strata::env_get("STAGER_RING") == nullptr) m.stager->kRing = 4 * threads;
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
    }
    if (!m.warmer && src != nullptr && src->warms() && env_on("PREFILL_WARM")) {
        m.warmer = std::make_unique<PrefillWarmer>(src);
        m.warm_prev.assign((size_t) g.n_layers, {});
        std::fprintf(stderr, "prefill: XESTRATA_PREFILL_WARM=1: the per-layer walk warms this layer's and the next layer's "
                             "file-tier experts\n");
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.steps_up.init(T * strata::kernels::kStepCount);
    m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    for (int b = 0; b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            (force_pageable() || !strata::gpu::alloc_host((void**) &m.ple_emb_host[b], (size_t) T * N * 4))) {
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && !strata::gpu::event_create(&m.ple_copied[b]))
            ok = false;
        m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
    }
    // STRATA_PLE_COMPACT/PLE_COPY_STREAM: the environment, else the first chunk's landing timed once
    if (ple_compact_pick < 0) {
        const int c = strata::env_auto("PLE_COMPACT");
        const int s = strata::env_auto("PLE_COPY_STREAM");
        if (c >= 0) {
            ple_compact_pick = c;
            ple_copy_stream_pick = s >= 0 ? s : 0;
        } else if (ss.ple.table != nullptr && ss.ple.table->is_open()) {
            ple_landing_probe(m.cs, *ss.ple.table, chunk, g.n_embd);
            if (s >= 0) ple_copy_stream_pick = s;
        }
    }
    // STRATA_PLE_COMPACT: without the buffer (no VRAM for it) the rows take the host dequant as before
    const size_t ple_rb = (ss.ple.table != nullptr && ss.ple.table->is_open()) ? ss.ple.table->row_bytes()
                                                                                : (size_t) strata::kernels::PLE_ROW_BYTES;
    if (ple_compact_on() && m.ple_raw_dev == nullptr &&
        !strata::gpu::alloc_device((void**) &m.ple_raw_dev,
                                   T * strata::kernels::PLE_N_HEADS * ple_rb))
        m.ple_raw_dev = nullptr;
    // STRATA_PLE_COPY_STREAM / E5: dedicated upload stream for PLE rows (both compact raw and host-dequantized FP32
    // when expert_stream_overlap_enabled() and safe on this device, overlapping chunk c0>0 uploads with layer 0).
    const bool want_ple_copy = (ple_copy_stream_on() && m.ple_raw_dev != nullptr) ||
                               (expert_stream_overlap_enabled() && ss.ple.table != nullptr && ss.ple.table->is_open() &&
                                ple_async_copy_safe(m.device));
    if (want_ple_copy) {
        if (!m.ple_copy) m.ple_copy = strata::gpu::stream_create_copy();
        if (m.ple_copy == nullptr || (!m.ple_raw_free && !strata::gpu::event_create(&m.ple_raw_free)) ||
            (!m.ple_emb_free && !strata::gpu::event_create(&m.ple_emb_free))) {
            // an optional optimization: the PLE rows go up on the compute stream
            if (m.ple_copy) { strata::gpu::stream_destroy(m.ple_copy); m.ple_copy = nullptr; }
            std::fprintf(stderr, "prefill: XESTRATA_PLE_COPY_STREAM=1: the upload stream could not be created, the PLE "
                                 "rows go up on the compute stream\n");
        }
    }
    if (ss.qsa_states[ss.qsa_primary()].kv_mode == 1 ||
        (ss.qsa_states[ss.qsa_primary()].kv_mode == 2 && ss.qsa_states[ss.qsa_primary()].idx_pooled_rows > 2)) {   // KV streaming / --kv-vram split: the staging pool's identity page table
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (!strata::gpu::alloc_device((void**) &m.ident_table, ident.size() * 4) ||
            !strata::gpu::copy(m.ident_table, ident.data(), ident.size() * 4))
            ok = false;
        else
            m.owned.push_back(m.ident_table);
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    pf_mark("init: host buffers, PLE rows, identity table", tr_last);
    Alloc o;
    o.base = (uint8_t*) borrow;
    m.borrow_base = static_cast<uint8_t*>(borrow);
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        const int dev = core::Runtime::of_queue(core::Runtime::get().stream(stream)).ordinal();
        size_t fb = 0, tb = 0;
        if (strata::gpu::mem_info(&fb, &tb)) {
            // When prefill borrows expert-cache slots or runs MIX1 (where MixLoader already reserved runtime, KV,
            // prefill, and PCIe stream-slab headroom), keep a lighter 128-256 MiB live floor so transient AuxIqrScratch
            // (used by two-stage dense INT8/oneDNN prefill) is not starved on 4-16 GB GPUs.
            const uint64_t reserve = (borrow != nullptr || m.mix_moe != nullptr)
                                         ? core::vram_room(tb, 4, 128ull << 20, 256ull << 20)
                                         : core::vram_room(tb, 1, 700ull << 20);
            const uint64_t pool = fb > reserve ? (fb - reserve) : 0;
            const bool is_uma = core::integrated_gpu(core::Runtime::at(dev).device());
            const bool tight = core::detect_vram_tier_profile(tb, fb, 0).tight;
            core::PrefillVramBudget::for_device(dev).configure(
                borrow != nullptr ? std::max<uint64_t>(pool, borrow_bytes) : pool, reserve, tight, is_uma);
        }
        m.gemm_scratch_elems = dynamic_gemm_scratch_elems(
            g, dev, borrow != nullptr ? borrow_bytes : core::PrefillVramBudget::kAutoAvail, chunk);
        uint16_t* gs = o.take<uint16_t>((size_t) m.gemm_scratch_elems, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        core::PrefillVramBudget::for_device(dev).reserve_external(
            core::BudgetSlot::GemmScratch, static_cast<uint64_t>(m.gemm_scratch_elems) * 2);
        m.gemm.init_external(stream, gs, m.gemm_scratch_elems);
        pf_mark("init: GEMM scratch + workspace (Alloc takes so far)", tr_last, o.tr_asked);
    }
    if (!carve(T, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit" +
              fit_failure(o);
        return false;
    }
    pf_mark("init: carve (all buffers of the chunk)", tr_last, o.tr_asked);
    if (pf_alloc_trace())
        std::fprintf(stderr, "prefill alloc trace: Alloc takes: %llu device allocations, asked %lld MiB, free fell %lld MiB "
                             "over them (bytes_needed counts %lld MiB for this chunk's own buffers; o.used %lld MiB)\n",
                     (unsigned long long) o.tr_n, (long long) (o.tr_asked >> 20), (long long) o.tr_drop,
                     (long long) (Prefill::bytes_needed(g, ss, chunk) >> 20), (long long) (o.used >> 20));
    // the latent MoE (Edge0): detected from the expert layout (the experts' width differs from the shell's); the
    // session's D/U pair is the driver's (latent_share.hpp), the labels are labels.bin beside the A pack
    {
        const auto& lay0 = strata::kernels::cpu::expert_layout();
        m.latent_ = lay0.native && !lay0.fmt.empty() && lay0.fmt[0].n_embd != g.n_embd;
        if (m.latent_) {
            m.lat_ELL_ = lay0.fmt[0].n_embd;
            m.lat_I_ = lay0.fmt[0].n_ff;
            const auto& sh = strata::core::latent_shared();   // this device's pair (a layer-split stage: its layers)
            m.lat_d_ = sh.d;
            m.lat_u_ = sh.u;
            m.lat_fmt_ = sh.fmt;
            m.lat_layer0_ = sh.layer0;
            m.lat_sh_ = sh;
            if (sh.ring > 0) {   // streamed layers: their ring is in the chunk's buffers (carve)
                for (int s = 0; s < 2; ++s)
                    if ((m.lat_ring_copied_[s] == nullptr && !strata::gpu::event_create(&m.lat_ring_copied_[s])) ||
                        (m.lat_ring_free_[s] == nullptr && !strata::gpu::event_create(&m.lat_ring_free_[s]))) {
                        err = "prefill: the streamed D/U layers' events could not be made";
                        return false;
                    }
                if (m.lat_ring_ == nullptr) {
                    err = "prefill: the streamed D/U layers' ring is not in the chunk's buffers";
                    return false;
                }
            } else if (m.lat_d_ == nullptr || m.lat_u_ == nullptr) {
                err = "prefill: the latent D/U pair is not on the device (the driver uploads it before the prompt path)";
                return false;
            }
            const char* apack = strata::env_get("LATENT_A");
            if (apack == nullptr || apack[0] == '\0') {
                err = "prefill: the latent layout needs XESTRATA_LATENT_A=<experts.bin>";
                return false;
            }
            const std::string labels_path = strata::core::latent_labels_path(apack);
            if (!strata::core::latent_labels_read(labels_path, g.n_layers, g.n_expert, m.lat_G_, m.lat_labels_, err))
                return false;
            if (!strata::gpu::alloc_device((void**) &m.lat_labels_dev_, m.lat_labels_.size() * sizeof(int32_t)) ||
                !strata::gpu::copy(m.lat_labels_dev_, m.lat_labels_.data(), m.lat_labels_.size() * sizeof(int32_t))) {
                err = "prefill: the latent labels upload failed";
                return false;
            }
            m.owned.push_back(m.lat_labels_dev_);
        }
    }
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.
bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const size_t N = (size_t) g.n_embd, D = (size_t) g.hc_dim(), LR = (size_t) g.hc_lr;
    const size_t C = (size_t) g.ssm_conv_channels, ZV = (size_t) g.ssm_value_dim, HV = (size_t) g.ssm_v_heads;
    const size_t KV = (size_t) (g.n_head_kv * g.head_dim), QDIM = (size_t) (g.n_head * g.head_dim);
    const size_t ID = (size_t) g.idx_key_dim, IQD = (size_t) (g.idx_q_heads * g.idx_key_dim);
    const size_t FF = (size_t) g.n_ff, FF2 = (size_t) (2 * g.n_ff);
    const size_t GU_ELEMS = (size_t) gu_elems_of(g), D_ELEMS = (size_t) d_elems_of(g);
    bool ok = true;
    // xn: the row scales only (F-1, gr_norm_rs: the FP32 normalized rows are not kept; a T x D buffer was 335 MB of
    // the borrowed cache slots at an 8192-token chunk)
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok); m.xn = o.take<float>(T * HC, ok);
    if (strata::kernels::flash_loop::adapter().loaded()) {
        m.R_anchor = o.take<float>(T * D, ok); m.R_mprev = o.take<float>(T * D, ok); m.R_m0 = o.take<float>(T * D, ok);
        m.cd_omega = o.take<float>(T, ok);
    }
    m.xn16_disjoint = false;
    const bool split_xn16 = split_hc_rows();
    auto take_hc = [&](Alloc& h) {
        if (!split_xn16) m.xn16 = h.take<uint16_t>(T * D, ok);
        m.lo = h.take<float>(T * LR, ok); m.lo16 = h.take<uint16_t>(T * LR, ok);
        m.gated = h.take<float>(T * D, ok);
        if (bf16x2_hc()) { m.xn16_lo = h.take<uint16_t>(T * D, ok); m.lo16_lo = h.take<uint16_t>(T * LR, ok); }
    };
    if (!hc_in_region()) take_hc(o);
    m.inj = o.take<float>(T * HC, ok);
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    // the embedding rows are dead once gr_broadcast has read them on m.cs; the half outputs written into bo come after
    // it on the same in-order queue (the GEMMs' too)
    m.bo = m.emb;
    if (bf16x2()) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const bool mix_mode = (m.mix_moe != nullptr);
    m.mix_moe_scratch = nullptr;
    m.mix_moe_scratch_bytes = 0;
    {
        // one region for the attention half's and the MoE half's scratch (see gdn_set_bytes).
        // Base region is sized at sel_batch = 256 (matching bytes_needed); expand sel_batch in multiples of 256
        // inside the existing region slack (+0 VRAM) to reduce qsa_select_prefill launches on large chunks.
        m.sel_batch = 256;
        const uint64_t region =
            scratch_region_bytes(T, g, m.cap, m.max_blocks, m.sel_batch, m.attn_batch, s, mix_mode);
        if (m.max_blocks > 0 && T > 256) {
            const int64_t cap_batches = std::min<int64_t>(65280, ((int64_t) T + 255) / 256 * 256) / 256;
            int64_t lo = 1, hi = cap_batches;
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo + 1) / 2;
                if (qsa_set_bytes(T, g, m.cap, m.max_blocks, mid * 256, m.attn_batch, s) <= region) lo = mid;
                else hi = mid - 1;
            }
            m.sel_batch = lo * 256;
        }
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        // no region: the sub-allocators below would each allocate their share (hundreds of MiB) on a card that has
        // just shown it has no room (upstream 2a9a67c17).  The caller reports the failure.
        if (base == nullptr && !o.count_only) return false;
        m.region = base;
        m.region_bytes = region;
        if (hc_in_region()) {
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            take_hc(h);
            if (split_xn16) {
                h.used = xn16_region_offset(T, g, mix_mode);
                m.xn16 = h.take<uint16_t>(T * D, ok);
            }
        }
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * ZV, ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * KV, ok); m.Vc = b.take<float>(T * KV, ok); m.Qf = b.take<float>(T * 2 * QDIM, ok);
        m.q = b.take<float>(T * QDIM, ok); m.idx_raw = b.take<float>(T * ID, ok); m.q_idx = b.take<float>(T * IQD, ok);
        m.attn = b.take<float>(T * QDIM, ok); m.attn_h = b.take<uint16_t>(T * QDIM, ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.sel_batch * (size_t) m.max_blocks, ok);
        const size_t min_attn_scr_floats =
            (size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s);
        m.attn_scratch = b.take<float>(min_attn_scr_floats, ok);
        // After selection completes, sel_scores + attn_scratch + trailing region slack form one contiguous scratch block
        // so flash_attn_select's union_lists runs in a single pass with zero extra VRAM.
        if (ok && base != nullptr && m.sel_scores != nullptr) {
            const size_t sel_off = static_cast<size_t>(reinterpret_cast<uint8_t*>(m.sel_scores) - base);
            const size_t avail = sel_off < region ? static_cast<size_t>(region - sel_off) : 0u;
            if (avail >= min_attn_scr_floats * sizeof(float)) {
                m.attn_union_scratch = m.sel_scores;
                m.attn_union_scratch_bytes = avail;
            } else {
                m.attn_union_scratch = m.attn_scratch;
                m.attn_union_scratch_bytes = min_attn_scr_floats * sizeof(float);
            }
        } else {
            m.attn_union_scratch = m.attn_scratch;
            m.attn_union_scratch_bytes = min_attn_scr_floats * sizeof(float);
        }
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * kModelK, ok); m.ids = c.take<int32_t>(T * kModelK, ok);
        if (mix_mode) {
            m.slot_dev = nullptr; m.src_dev = nullptr; m.GU = nullptr; m.Dm = nullptr;
            m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
            m.sgate = c.take<float>(T * FF, ok); m.sup = c.take<float>(T * FF, ok); m.sh_h = c.take<uint16_t>(T * FF, ok);
            const size_t mix_scr = strata::kernels::iqr::moe_ffn_scratch_bytes(
                (int) T, (int) kModelK, (int) m.g->n_expert, (int) N, (int) FF, /*has_gate=*/true, /*bf16_io=*/true,
                strata::kernels::iqr::ActScaleMode::Group128);
            m.mix_moe_scratch = c.take<uint8_t>(mix_scr, ok);
            m.mix_moe_scratch_bytes = m.mix_moe_scratch ? mix_scr : 0;
            const auto x = reinterpret_cast<uintptr_t>(m.xn16), front = reinterpret_cast<uintptr_t>(base);
            m.xn16_disjoint = ok && m.xn16 && base &&
                              (x < front ? front - x >= T * D * sizeof(*m.xn16) : x - front >= c.used);
            m.Xs = nullptr; m.Hh = nullptr; m.Xq = nullptr; m.H = nullptr; m.Hq = nullptr;
            if (base == nullptr) ok = false;
        } else {
        m.slot_dev = c.take<int32_t>(T * kModelK, ok); m.src_dev = c.take<int32_t>(T * kModelK, ok);
        const MmqPlan& mp = mmq_plan();
        const bool fb = chunk_needs_fallback(T, m.g->n_expert, mp);
        // GU, H and Hq: one group's rows where every layer takes the int8 products (mmq_group_rows_cap); the chunk's
        // where some layer's FP16 products write GU by the chunk's rows
        const size_t GR = mp.any && !fb ? (size_t) mmq_group_rows_cap(T) : T * kModelK;
        // XESTRATA_MMQ_GROUP_CAP: once per chunk layout, say that the int8 group scratch took effect (the rows it
        // holds), and once why it is ignored where the layout cannot use it
        if (!o.count_only) {
            static int64_t said_chunk = -1;
            static bool said_ignored = false;
            const bool mmq_only = mp.any && !fb;
            const char* v = strata::env_get("MMQ_GROUP_CAP");
            const bool forced = v != nullptr && std::strtol(v, nullptr, 10) != 0;
            if (mmq_only && (int64_t) GR < (int64_t) T * kModelK && (int64_t) T != said_chunk) {
                said_chunk = (int64_t) T;
                std::fprintf(stderr, "xestrata prefill: chunk %zu tokens: the int8 group scratch holds one group's rows "
                                     "(%zu of %zu; XESTRATA_MMQ_GROUP_CAP)\n", T, GR, T * kModelK);
            }
            if (forced && !mmq_only && !said_ignored) {
                said_ignored = true;
                std::fprintf(stderr, "xestrata prefill: XESTRATA_MMQ_GROUP_CAP=1 is ignored: %s\n",
                             !mp.any ? "the prompt path runs the FP16 path here, not the int8 products"
                                     : "a layer takes the FP16 fallback");
            }
        }
        m.GU = c.take<float>(GR * FF2, ok);
        m.Dm = c.take<float>(T * kModelK * N, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        // Check actual address ranges, independently of the sizing pass: [base, base + c.used) contains
        // logits, w, ids, slot_dev, src_dev, GU, Dm, shared and sg, including alignment padding.
        const auto x = reinterpret_cast<uintptr_t>(m.xn16), front = reinterpret_cast<uintptr_t>(base);
        m.xn16_disjoint = ok && m.xn16 && base &&
                          (x < front ? front - x >= T * D * sizeof(*m.xn16) : x - front >= c.used);
        m.sgate = c.take<float>(T * FF, ok); m.sup = c.take<float>(T * FF, ok); m.sh_h = c.take<uint16_t>(T * FF, ok);
        // the experts' rows: FP16 (Xs, Hh) or int8 (Xq, H, Hq), at the same place (see moe_set_bytes)
        Alloc q8 = c;
        // the upper half of Dm's T*kModelK rows of N floats holds the T*kModelK rows of N halves
        m.Xs = !fb ? nullptr : xs_in_dm() && m.Dm ? reinterpret_cast<uint16_t*>(m.Dm) + T * kModelK * N
                                                  : c.take<uint16_t>(T * kModelK * N, ok);
        m.Hh = fb ? c.take<uint16_t>(T * kModelK * FF, ok) : nullptr;
        if (mp.any) {
            m.Xq = q8.take<uint8_t>(mmq::q8_bytes((int64_t) (T * kModelK), (int64_t) N), ok);
            m.H = q8.take<float>(GR * FF, ok);
            m.Hq = q8.take<uint8_t>(mmq::q8_bytes((int64_t) GR, (int64_t) FF), ok);
        }
        c.used = std::max(c.used, q8.used);
        {   // the latent MoE's buffers (latent_set_sizes' order)
            const std::vector<size_t> ls = latent_set_sizes(T, g);
            std::vector<uint8_t*> p;
            p.reserve(ls.size());
            for (const size_t bytes : ls) p.push_back(c.take<uint8_t>(bytes, ok));
            if (ls.size() == 3) {
                m.lmmq_xq_ = p[0];
                m.lmmq_ids_ = reinterpret_cast<int32_t*>(p[1]);
                m.lmmq_bounds_ = reinterpret_cast<int32_t*>(p[2]);
                // in the stage's order, each read before the one that shares its place is written: xl (D's rows,
                // T*G*ELL floats) is read by the experts' quantize into Xq; yl (the experts' rows, T*K*ELL floats)
                // is written by their down products and read by U's quantize into U's int8 rows (Xq's place: the
                // experts' int8 rows are dead after their gate/up products); then U writes Dm.  Dm holds T*K*N
                // floats: both fit (ELL < N, G <= K)
                m.lmmq_xl_ = m.Dm;
                m.lmmq_yl_ = m.Dm;
                m.lmmq_ylq_ = static_cast<uint8_t*>(m.Xq);
            } else if (ls.size() == 17) {
                m.lat_xl_ = reinterpret_cast<float*>(p[0]); m.lat_xlq_ = p[1]; m.lat_xq_ = p[2];
                m.lat_yl_ = reinterpret_cast<float*>(p[3]); m.lat_ylq_ = p[4];
                m.lat_scratch_ = p[5]; m.lat_blobs_ = p[6];
                for (int s = 0; s < 2; ++s) {
                    m.lat_ptrs_[s] = reinterpret_cast<unsigned long long*>(p[7 + s]);
                    m.lat_start_[s] = reinterpret_cast<int32_t*>(p[9 + s]);
                    m.lat_ng_[s] = reinterpret_cast<int32_t*>(p[11 + s]);
                    m.lat_dst_[s] = reinterpret_cast<int32_t*>(p[13 + s]);
                    m.lat_tok_[s] = reinterpret_cast<int32_t*>(p[15 + s]);
                }
            }
        }
        if (strata::kernels::cpu::expert_layout().mixed()) {
            m.bih3_rotated = c.take<float>(T * N, ok);
            m.bih3_xq = c.take<uint8_t>(T * (N / 32) * 36, ok);
            m.bih3_scratch = c.take<uint8_t>(strata::kernels::bih3_r1q2_prompt_scratch_bytes((int64_t) T, (int64_t) N, (int64_t) FF), ok);
            m.bih3_meta = c.take<int32_t>(bih3_meta_ints(T, kModelK, m.g->n_expert), ok);
            m.bih3_w = c.take<uint8_t>(kBih3PassExperts * strata::kernels::bih3_r1q2_code_bytes((int64_t) N, (int64_t) FF), ok);
        }
        if (base == nullptr) ok = false;
        }
    }
    // the experts' group: FP16 (dq_gu, dq_d) and int8 (grp_gu, grp_d) at one place (see expert_group_bytes)
    m.dq_gu = m.dq_d = nullptr;
    m.grp_gu = m.grp_d = m.mring = nullptr;
    if (!mix_mode) {
        if (const uint64_t group_bytes = expert_group_bytes(T, g)) {
            uint8_t* group = o.take<uint8_t>((size_t) group_bytes, ok);
            Alloc dq, q8;
            dq.base = q8.base = group;
            dq.cap = q8.cap = group_bytes;
            if (group == nullptr) ok = false;
            if (ok && chunk_needs_fallback(T, m.g->n_expert, mmq_plan())) {
                m.dq_gu = dq.take<uint16_t>((size_t) (g_expert_group * GU_ELEMS), ok);
                m.dq_d = dq.take<uint16_t>((size_t) (g_expert_group * D_ELEMS), ok);
            }
            if (ok && mmq_plan().any && (int64_t) T >= stream_all_min()) {
                m.grp_gu = q8.take<uint8_t>(MMQ_GROUP * mmq_plan().gu_max, ok);
                m.grp_d = q8.take<uint8_t>(MMQ_GROUP * mmq_plan().d_max, ok);
            }
        }
    }
    m.xb_dev = mix_mode ? nullptr : o.take<int32_t>((size_t) m.g->n_expert + 1, ok);
    m.mring = nullptr;  // relayout may move from a short (MMQ_RING) chunk back to the streamed layout
    if (!mix_mode && mmq_plan().any) {
        m.ids_identity = o.take<int32_t>(T * kModelK, ok);
        m.ids_rel = o.take<int32_t>(T * kModelK, ok);
        // the bounds: n + 1 absolute, then MMQ_GROUP + 1 relative a group; a group may hold one expert (the rows cap)
        m.bounds_dev = o.take<int32_t>((size_t) (m.g->n_expert + 1 + m.g->n_expert * (MMQ_GROUP + 1)), ok);
        m.tab_dev = o.take<int32_t>((size_t) (4 * m.g->n_expert), ok);
        if ((int64_t) T < stream_all_min()) m.mring = o.take<uint8_t>(MMQ_RING * MMQ_SLOT(), ok);
        m.mgrp_live[0] = m.mgrp_live[1] = false;
        // (written at every run's start, not here: when serving, these are live expert-cache slots until a request
        // lends them - a write now would corrupt a resident expert)
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    }
    m.ring = mix_mode ? 0 : ring_slots(T);
    if (o.base == nullptr && m.ring > 0) {
        // OWNED buffers: the ring in ONE allocation (upstream 4a9b9041).  384 separate 2.7 MiB allocations took
        // 1,556 MiB on an RTX 4070 (each rounded up to its 2 MiB pages), one of the same total 1,038.  A borrowed
        // region keeps its per-slot layout (and so its price, `bytes_needed`: the loans' slot counts do not move).
        uint8_t* ring_base = o.take<uint8_t>((size_t) m.ring * MMQ_SLOT(), ok);   // slots 256-byte aligned, as alone
        for (int i = 0; ok && i < m.ring; ++i) {
            m.stage_dev[i] = ring_base + (size_t) i * MMQ_SLOT();
            m.stage_live[i] = false;                    // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    } else {
        for (int i = 0; i < m.ring; ++i) {
            m.stage_dev[i] = o.take<uint8_t>((size_t) MAXBLOB(), ok);
            m.stage_live[i] = false;                    // a new buffer: nothing of an earlier layout to wait for
            m.used_of[i] = i;
        }
    }
    m.lat_ring_ = nullptr;
    if (const uint64_t lr = strata::core::latent_prefill_ring_bytes()) m.lat_ring_ = o.take<uint8_t>((size_t) lr, ok);
    m.lat_ring_layer_[0] = m.lat_ring_layer_[1] = -1;
    m.ple_emb = o.take<float>(T * N, ok);
    m.ple_norm = o.take<float>(D, ok);
    take_stage(o, ss, s, m.stage, ok);
    if (peer_rx_hint_ && stage_lb_ > 0) {
        const size_t eb = strata::core::resolve_handoff_codec() == strata::core::HandoffCodec::Bf16 ? 2u : 4u;
        const size_t rx_b = T * D * eb;
        if (m.d_hand_in_owned) {
            for (int b = 0; b < 2; ++b) {
                if (m.d_hand_in[b] != nullptr) strata::gpu::free(m.d_hand_in[b]);
                m.d_hand_in[b] = nullptr;
            }
            m.d_hand_in_owned = false;
        }
        m.d_hand_in[0] = o.take<uint8_t>(rx_b, ok);
        m.d_hand_in[1] = o.take<uint8_t>(rx_b, ok);
        m.d_hand_in_bytes = ok ? rx_b : 0;
        if (eb == 2u) {
            if (m.d_hand_bf16_owned && m.d_hand_bf16 != nullptr) {
                strata::gpu::free(m.d_hand_bf16);
                m.d_hand_bf16_owned = false;
            }
            m.d_hand_bf16 = o.take<uint16_t>(T * D, ok);
            m.d_hand_bf16_elems = ok ? T * D : 0;
        }
    }
    // the host row tables copy their whole length (HostVec::to_device): keep them at this layout's rows, as the
    // device tables above are.  A relayout to a smaller chunk left them at the init chunk's length, and the slot
    // upload wrote past slot_dev into src_dev (the row map the FP16 and latent paths read), the src upload past
    // src_dev into the scratch after it
    m.ids_host.resize(T * kModelK); m.slot_host.resize(T * kModelK); m.src_host.resize(T * kModelK);
    m.T = (int64_t) T;
    return ok;
}

bool Prefill::finish_loan(std::string& err) {
    const bool compute = strata::gpu::stream_sync(impl_->cs);
    const bool copies = strata::gpu::stream_sync(impl_->copy);
    if (compute && copies) return true;
    err = std::string("prefill: loan streams did not drain: ") + strata::gpu::last_error();
    return false;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err) {
    Impl& m = *impl_;
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (!strata::gpu::stream_sync(m.cs) || !strata::gpu::stream_sync(m.copy)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    m.borrow_base = static_cast<uint8_t*>(borrow);
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    const int dev = core::Runtime::of_queue(core::Runtime::get().stream(m.cs)).ordinal();
    m.gemm_scratch_elems = dynamic_gemm_scratch_elems(*m.g, dev, borrow_bytes);
    uint16_t* gs = o.take<uint16_t>((size_t) m.gemm_scratch_elems, ok);
    if (ok) {
        core::PrefillVramBudget::for_device(dev).reserve_external(
            core::BudgetSlot::GemmScratch, static_cast<uint64_t>(m.gemm_scratch_elems) * 2);
        m.gemm.rebind(gs, m.gemm_scratch_elems);
    }
    if (!ok || !carve((size_t) chunk, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit" +
              fit_failure(o);
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
    auto decline = [why](const char* reason) {
        if (why != nullptr) *why = reason;
        return false;
    };
    static const bool off = [] {
        const char* v = strata::env_get("MTP_BATCH");
        return v != nullptr && v[0] == '0';
    }();
    // A ring (KV streaming: the drafter's window, page p in slot p % n_slots over a host copy) takes the same appends
    // with its own page table and host copy, as a streamed main layer does; the cells written are those the window can
    // still reach (r0 below), which the ring holds, so no two of them share a slot.  STRATA_MTP_BATCH_RING=0: the
    // drafter's own pass for a ring (the A/B).
    static const bool ring_ok = [] {
        const char* v = strata::env_get("MTP_BATCH_RING");
        return v == nullptr || v[0] != '0';
    }();
    core::QsaState& st = mtp.kv_state_rw();
    if (off) return decline("XESTRATA_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and XESTRATA_MTP_BATCH_RING=0"
                                       : "the drafter's K/V mode is not paged or a ring");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prompt path");
    const core::OnDevice on_device(m.device);
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, LR = g.hc_lr, KV = g.n_head_kv * g.head_dim;
    if ((Nn != 2560 && Nn != 2048) || g.hc != HC || (LR != 320 && LR != 256))
        return decline("the geometry is not supported by the hyper-connection kernels");
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections or norms)");
    strata::kernels::EmbedTable emb_table;
    if (std::string why; !core::embed_table(*m.wt, g, m.cs, emb_table, why))
        return decline("the token embedding is not gatherable on this path");
    // the cells the drafter's window can still reach
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    // per row: emb/e2 (N), en16 (N half), hn/h2/Rm/gated (HCN), hn16/xn16 (HCN half), lo (LR) + lo16, rs, mixed
    // (N) + mixed_h, K and V (KV each), the token id; up to 256 bytes of alignment for each of the 17 buffers
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn);
    constexpr uint64_t kAlignBytes = (uint64_t) 17 * 256;
    if (m.region_bytes < kAlignBytes) return decline("too little scratch for a 64-row batch");
    int64_t B = std::min<int64_t>(n - r0, (int64_t) ((m.region_bytes - kAlignBytes) / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)   // a ring: one batch's cells must not share a slot (a batch can straddle one page more)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint8_t* q = m.region;
    auto carve = [&](size_t bytes) { void* p = q; q += (bytes + 255) & ~(size_t) 255; return p; };
    auto* emb = (float*) carve((size_t) B * Nn * 4);
    auto* e2 = (float*) carve((size_t) B * Nn * 4);
    auto* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    auto* hn = (float*) carve((size_t) B * HCN * 4);
    auto* h2 = (float*) carve((size_t) B * HCN * 4);
    auto* Rm = (float*) carve((size_t) B * HCN * 4);
    auto* gated = (float*) carve((size_t) B * HCN * 4);
    auto* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    auto* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    auto* lo = (float*) carve((size_t) B * LR * 4);
    auto* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    auto* rs = (float*) carve((size_t) B * HC * 4);
    auto* mixed = (float*) carve((size_t) B * Nn * 4);
    auto* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    auto* Kc = (float*) carve((size_t) B * KV * 4);
    auto* Vc = (float*) carve((size_t) B * KV * 4);
    auto* tok = (int32_t*) carve((size_t) B * 4);
    if ((uint64_t) (q - m.region) > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    static const bool timing = strata::env_get("DRAFT_TIMING") != nullptr;   // debug: where this pass's time goes
    if (timing) strata::gpu::stream_sync(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;   // the drafter's own stream (its graph uploads) before this writes its K/V
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    std::vector<int32_t> tk((size_t) B);
    m.draft_tok_up.init((size_t) B);   // tk is refilled every batch: each batch goes up from the pinned buffer
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        for (int64_t i = 0; i < nb; ++i) tk[(size_t) i] = next_tokens[b0 + i];
        if (!m.draft_tok_up.upload(tok, tk.data(), (size_t) nb, m.cs)) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        // the input branches: the next token's embedding, and this cell's final residual rows
        strata::kernels::embed_rows(emb_table, tok, 0, nb, emb, m.cs);
        kernels::rms_norm_rows(emb, w_ne, 1, emb, nullptr, (int) (Nn), (int) (nb), EPS, m.cs);
        kernels::f32_to_f16_bulk(emb, en16, nb * Nn, m.cs);
        m.gemm.native(en16, mtp.tensor_q8_type("fc_embedding.weight"), w_fe, e2, nb, Nn, Nn);
        if (!strata::gpu::copy_async(hn, R_rows + (size_t) b0 * HCN, (size_t) nb * HCN * 4, m.cs)) {
            err = "prefill: the draft rows' copy failed";
            return false;
        }
        if (mtp.hnorm_per_stream())   // --mtp-hnorm stream: as the drafter's own pass (mtp.cpp)
            strata::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
        else
            kernels::rms_norm_rows(hn, w_nh, 1, hn, nullptr, (int) (HCN), (int) (nb), EPS, m.cs);
        kernels::f32_to_f16_bulk(hn, hn16, nb * HCN, m.cs);
        m.gemm.native(hn16, mtp.tensor_q8_type("fc_hidden.weight"), w_fh, h2, nb * g.hc, Nn, Nn);   // every stream through fc_hidden
        strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
        // the attention hyper-connection's read (its mixed input only: this pass writes nothing back)
        gr_norm_rs(Rm, w_hn, EPS, rs, xn16, nb, m.cs, nullptr, (int) Nn);
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs, nullptr, (int) LR);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
        gr_mix_r(Rm, rs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h, nullptr, (int) Nn);
        // K and V into the drafter's cache, as the prompt path's QSA layers append theirs
        m.gemm.native(mixed_h, mtp.tensor_q8_type("self_attn.k_proj.weight"), w_k, Kc, nb, KV, Nn);
        m.gemm.native(mixed_h, mtp.tensor_q8_type("self_attn.v_proj.weight"), w_v, Vc, nb, KV, Nn);
        kernels::rms_norm_rows(Kc, w_kn, 1, Kc, nullptr, (int) (g.head_dim), (int) (nb * g.n_head_kv), EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_i4r != 0) {
            strata::kernels::fwht_i4r(Kc, nb * g.n_head_kv, (int) g.head_dim, false, m.cs);
            strata::kernels::fwht_i4r(Vc, nb * g.n_head_kv, (int) g.head_dim, false, m.cs);
        } else if (st.kv_rot) {   // rotated as the drafter's own pass stores them (mtp.cpp)
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_i4r != 0) {
            strata::kernels::kv_append_i4r_prompt(st.k_i4r, st.v_i4r, st.kv_i4r, st.page_table, c0, nb, Kc, Vc, s,
                                                  m.cs, &st.host, nullptr, st.k_sink, st.v_sink);
        } else if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (!strata::gpu::stream_sync(m.cs)) {
        err = std::string("prefill: the draft layer's K/V: ") + strata::gpu::last_error();
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    if (timing)
        std::fprintf(stderr, "xestrata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0,
                     (long long) cell0 + (long long) r0, (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
void Prefill::set_ring_override(int slots) { g_ring_override = std::clamp(slots,0,RING_MAX); }
int Prefill::ring_override() { return g_ring_override; }
void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_group_cap(bool on) { g_group_cap = on; }
void Prefill::set_share_blocked(bool blocked) { g_share_blocked.store(blocked, std::memory_order_release); }
bool Prefill::group_cap() { return g_group_cap; }
void Prefill::set_expert_group(int g) { g_expert_group = std::clamp(g, 1, 64); }
int Prefill::expert_group() { return g_expert_group; }
void Prefill::set_moe_top_k(int64_t k) { g_prefill_k = k > 0 ? k : 0; }
int64_t Prefill::moe_top_k() { return g_prefill_k; }
double Prefill::pinned_share() { return g_pinned_share; }

uint64_t Prefill::handoff_peer_rx_bytes(const core::ModelGeometry& g, int64_t chunk) {
    if (chunk <= 0) return 0;
    const size_t T = (size_t) chunk;
    const size_t D = (size_t) g.hc_dim();
    const size_t eb = strata::core::resolve_handoff_codec() == strata::core::HandoffCodec::Bf16 ? 2u : 4u;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint8_t>(T * D * eb, ok);
    o.take<uint8_t>(T * D * eb, ok);
    if (eb == 2u) o.take<uint16_t>(T * D, ok);
    return o.used;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                               bool mix_mode, bool peer_rx_handoff) {
    // the same allocation sequence as `init`, counted
    const size_t T = (size_t) chunk;
    const size_t N = (size_t) g.n_embd, D = (size_t) g.hc_dim();
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) dynamic_gemm_scratch_elems(g, core::current_device(),
                                                         core::PrefillVramBudget::kAutoAvail, chunk),
                     ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    f(T * N); f(T * D); f(T * HC);
    if (strata::kernels::flash_loop::adapter().loaded()) { f(T * D); f(T * D); f(T * D); f(T); }   // R_anchor/mprev/m0/cd_omega
    if (!hc_in_region()) o.take<uint8_t>((size_t) hc_set_bytes(T, g), ok);
    f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (!emb_reuse_account()) f(T * N);   // bo: aliases emb in carve; still counted unless STRATA_EMB_REUSE_ACCOUNT=1
    if (bf16x2()) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    o.take<uint8_t>((size_t) scratch_region_bytes(T, g, cap, max_blocks, 256, 32, s, mix_mode), ok);
    if (!mix_mode) {
        if (const uint64_t group_bytes = expert_group_bytes(T, g)) o.take<uint8_t>((size_t) group_bytes, ok);
        o.take<int32_t>((size_t) g.n_expert + 1, ok);
        if (mmq_plan().any) {
            o.take<int32_t>(T * kModelK, ok);
            o.take<int32_t>((size_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2)), ok);
            o.take<int32_t>((size_t) (4 * g.n_expert), ok);
            if ((int64_t) T < stream_all_min()) o.take<uint8_t>(MMQ_RING * MMQ_SLOT(), ok);
        }
        for (int i = 0; i < ring_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
    }
    if (const uint64_t lr = strata::core::latent_prefill_ring_bytes()) o.take<uint8_t>((size_t) lr, ok);
    f(T * N);
    f(D);
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, ok);
    if (peer_rx_handoff) {
        const size_t eb = strata::core::resolve_handoff_codec() == strata::core::HandoffCodec::Bf16 ? 2u : 4u;
        o.take<uint8_t>(T * D * eb, ok);
        o.take<uint8_t>(T * D * eb, ok);
        if (eb == 2u) o.take<uint16_t>(T * D, ok);
    }
    return o.used + (8u << 20);   // alignment slack
}

uint64_t Prefill::bytes_needed_mix_est(const core::ModelGeometry& g, int64_t max_context, int64_t chunk,
                                       bool peer_rx_handoff) {
    if (chunk <= 0) return 0;
    const size_t T = (size_t) chunk;
    const size_t N = (size_t) g.n_embd, D = (size_t) g.hc_dim();
    bool ok = true;
    Alloc o;
    o.count_only = true;
    o.take<uint16_t>((size_t) dynamic_gemm_scratch_elems(g, core::current_device(),
                                                         core::PrefillVramBudget::kAutoAvail, chunk),
                     ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    f(T * N); f(T * D); f(T * HC);
    if (strata::kernels::flash_loop::adapter().loaded()) { f(T * D); f(T * D); f(T * D); f(T); }
    if (!hc_in_region()) o.take<uint8_t>((size_t) hc_set_bytes(T, g), ok);
    f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (!emb_reuse_account()) f(T * N);
    if (bf16x2()) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = std::max<int64_t>(1, max_context) / s.idx_block + 2;
    o.take<uint8_t>((size_t) scratch_region_bytes(T, g, cap, max_blocks, 256, 32, s, /*mix_mode=*/true), ok);
    f(T * N);
    f(D);
    if (peer_rx_handoff) {
        const size_t eb = strata::core::resolve_handoff_codec() == strata::core::HandoffCodec::Bf16 ? 2u : 4u;
        o.take<uint8_t>(T * D * eb, ok);
        o.take<uint8_t>(T * D * eb, ok);
        if (eb == 2u) o.take<uint16_t>(T * D, ok);
    }
    return o.used + (24u << 20);   // alignment slack + PLE raw staging
}

namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0) {
    if (w->iq) {
        gm.iqr(X, *w->iq, Y, T, ldy);
        return true;
    }
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (run with --native)"; return false; }
    // dense=false: this engine's models have experts (Prefill::init rejects n_expert < 1), so the W8A8 form is
    // their opt-in (XESTRATA_LLM_W8A8=1), never the timed default
    gm.native_llm(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, /*dense=*/false, ldy);
    return true;
}
bool native_proj_bf16(Gemm& gm, const core::WeightRef* w, const uint16_t* X, uint16_t* Y_bf16, int64_t T,
                      int64_t ldy = 0) {
    if (w != nullptr && w->iq != nullptr) {
        return gm.iqr_bf16(X, *w->iq, Y_bf16, T, ldy);
    }
    return false;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    if (X_lo) gm.bf16(X_lo, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, true);
    return true;
}

// Rounds full-chunk row counts up to a multiple of 8 when oneDNN is active and the chunk buffers have capacity `cap`:
// oneDNN's jit:gemm specializes on M alignment, so odd prompt lengths (e.g. 3561, 31565) otherwise miss the pre-warmed
// aligned kernels and compile tail-masked variants synchronously. Rows [0, T) are mathematically independent of [T, T_pad).
int64_t dense_gemm_rows(int64_t T, int64_t cap, strata::gpu::Stream cs) {
    const int64_t padded = (T + 7) & ~int64_t{7};
    return (T >= 32 && padded != T && padded <= cap && strata::kernels::onednn_dense_ok(cs)) ? padded : T;
}

// Decides once per GPU whether fused_gr_up_mix_bf16 beats bf16_proj + gr_mix_xn16 by at least 5% (XESTRATA_HC_PREFILL_FUSE=1
// forces it on, =0 disables E4 completely). On B70, warmed oneDNN BF16 + gr_mix_xn16 beats fused_gr_up_mix_bf16 at all
// prompt lengths (1K / 4K / 32K) while keeping gr_norm_rs_inj + gr_mix_xn16 active.
bool hc_up_fuse_pick(Gemm& gm, const core::WeightRef* wuv, const uint16_t* lo16, const uint16_t* xn16, float* gated,
                     float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h, uint16_t* mixed_bf_lo, int64_t T,
                     int64_t T_gemm, int64_t n_embd, int64_t hc_lr, strata::gpu::Stream cs) {
    if (wuv == nullptr || wuv->kind != core::WeightKind::Bf16InF32 || wuv->data == nullptr) return false;
    const int env = strata::env_auto("HC_PREFILL_FUSE");
    if (env == 0) return false;
    if (env == 1) return true;
    static core::PerDevice<std::shared_ptr<std::atomic<int>>> per_dev;
    auto& slot = *per_dev.get(core::Runtime::get().device(), [] { return std::make_shared<std::atomic<int>>(-1); });
    const int cur = slot.load(std::memory_order_relaxed);
    if (cur >= 0) return cur != 0;
    if (T < 256 || core::timing_depth != 0) return false;
    const core::TuneCache cache(core::Runtime::get().stream(cs));
    const std::string tkey = "v7:" + std::to_string(n_embd) + "x" + std::to_string(hc_lr);
    int64_t saved[1];
    if (const auto value = cache.get("prefill.hc_up_fuse", tkey);
        value && core::parse_tune_fields(*value, saved) && (saved[0] == 0 || saved[0] == 1)) {
        slot.store((int) saved[0], std::memory_order_relaxed);
        return saved[0] != 0;
    }
    const int64_t t_tr = std::min<int64_t>(T, 4096);
    const int64_t t_tr_g = ((t_tr + 7) & ~int64_t{7}) <= T_gemm ? ((t_tr + 7) & ~int64_t{7}) : t_tr;
    // Resolve dense GEMM backend choice and JIT-warm both candidates outside timed_choice.
    const int64_t up_n = wuv->ne1 > 0 ? wuv->ne1 : 1;
    auto* gated_bf16 = reinterpret_cast<uint16_t*>(gated);
    const bool use_bf16_sig =
        strata::kernels::onednn_dense_bf16_out(lo16, (const uint16_t*) wuv->data, gated_bf16, t_tr_g, up_n, wuv->ne0,
                                               /*eltwise=*/2, 1.0f, cs);
    if (!use_bf16_sig) gm.bf16(lo16, (const uint16_t*) wuv->data, gated, t_tr_g, up_n, wuv->ne0);
    (void) strata::kernels::fused_gr_up_mix_bf16(lo16, (const uint16_t*) wuv->data, xn16, mixed, mixed_bf, t_tr, cs,
                                                 mixed_h, mixed_bf_lo, (int) n_embd, (int) hc_lr);
    strata::gpu::stream_sync(cs);
    std::vector<core::TimedCandidate> cands;
    cands.push_back({[&] {
        if (use_bf16_sig) {
            strata::kernels::onednn_dense_bf16_out(lo16, (const uint16_t*) wuv->data, gated_bf16, t_tr_g, up_n,
                                                   wuv->ne0, /*eltwise=*/2, 1.0f, cs);
            gr_mix_xn16_sig_bf16(xn16, gated_bf16, mixed, mixed_bf, t_tr, cs, mixed_h, mixed_bf_lo, (int) n_embd);
        } else {
            gm.bf16(lo16, (const uint16_t*) wuv->data, gated, t_tr_g, up_n, wuv->ne0);
            gr_mix_xn16(xn16, gated, mixed, mixed_bf, t_tr, cs, mixed_h, mixed_bf_lo, (int) n_embd);
        }
        return true;
    }});
    cands.push_back({[&] {
        return strata::kernels::fused_gr_up_mix_bf16(lo16, (const uint16_t*) wuv->data, xn16, mixed, mixed_bf, t_tr,
                                                     cs, mixed_h, mixed_bf_lo, (int) n_embd, (int) hc_lr);
    }});
    int pick = 0;
    try {
        const auto m = core::timed_choice(cands, [&] { strata::gpu::stream_sync(cs); }, 5, 1.05, 0.15);
        pick = m.pick == 1 ? 1 : 0;
        if (m.seconds.size() >= 2 && m.seconds[0] > 0.0 && m.seconds[1] > 0.0) {
            std::fprintf(stderr,
                         "xestrata: HC up+mix (%lldx%lld, T=%lld): separate %.2f ms, fused %.2f ms: %s "
                         "(XESTRATA_HC_PREFILL_FUSE=0/1 picks one)\n",
                         (long long) n_embd, (long long) hc_lr, (long long) t_tr, m.seconds[0] * 1e3,
                         m.seconds[1] * 1e3, pick ? "fused" : "separate");
        }
        cache.put("prefill.hc_up_fuse", tkey, core::tune_fields({pick}));
        cache.flush();
    } catch (const std::exception&) {
        pick = 0;
    }
    slot.store(pick, std::memory_order_relaxed);
    return pick != 0;
}

// Choose the token strip width for L2-resident HC write -> down+silu -> up+mix ring execution from reported device L2
// cache capacity (0 disables stripping; XESTRATA_HC_STRIP_B overrides).
int64_t hc_strip_tokens(strata::gpu::Stream cs, int64_t n_embd) {
    const char* env = strata::env_get("HC_STRIP_B");
    if (env != nullptr) {
        const long v = std::strtol(env, nullptr, 10);
        return v > 0 ? (int64_t) v : 0;
    }
    const sycl::device dev = core::Runtime::get().stream(cs).get_device();
    const uint64_t l2 = dev.get_info<sycl::info::device::global_mem_cache_size>();
    // RDNA3/RDNA4 (gfx11/gfx12) report only the per-chiplet L2 (4-6 MiB) and omit their 32-96 MiB Infinity Cache.
    // At strip=1024, xn16 (16 MiB at n_embd=2048) + lo16 + w_down/w_up (4.5 MiB) fit inside 32 MiB IC.
    // On 36 MiB L2 (RTX 4070, 46 SMs), strip=2048 cuts HC write 1964 -> 1832 ms at 64k against strip=1536
    // (fewer HC launches per chunk).
    if (strata::kernels::wmma_gfx(dev) >= 11) {
        return n_embd <= 2048 ? 1024 : 768;
    }
    if (l2 >= 32ull * 1024ull * 1024ull) {
        return n_embd <= 2048 ? 2048 : 768;
    }
    if (l2 >= 22ull * 1024ull * 1024ull) {
        return n_embd <= 2048 ? 1024 : 768;
    }
    if (l2 >= 12ull * 1024ull * 1024ull) return n_embd <= 2048 ? 1024 : 768;
    return 0;
}

}  // namespace

std::string experts_path() {
    const MmqPlan& p = mmq_plan();
    if (!p.any) return "FP16";
    std::string s = std::string("int8 (") + mmq::path() + ")";
    if (p.int8_below != INT64_MAX) s += " below " + std::to_string(p.int8_below) + " rows an expert, FP16 above";
    bool lacks = false;
    for (const char c : p.layer) lacks = lacks || !c;
    if (lacks) s += ", FP16 in the layers of types it lacks";
    return s;
}

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.  The folding itself (a query per
// mark, ~500 a layer at 32K tokens) is host time while the GPU is idle: it lands on 'host grouping' (2.7 s of a 32K
// prompt on a B70, where the grouping is 25 ms) and the host line gives it apart.  The wait for the first chunk's PLE
// rows (ple_land, read from the SSD beside layer 0) lands on layer 0's 'hc write'.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut,
               kPfHcWrite, kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu", "hc read: up",
                                        "hc read: inject", "hc read: mix"};
struct PfTimer {
    bool on = env_on("PREFILL_TIMING");
    // XESTRATA_PREFILL_TIMING=2: the experts' four phases (wait copy, dequant, gemm gate/up, gemm down) as one, under
    // 'dequant'.  Where a mark is a kernel of its own (Level Zero has no timestamp command: a B70's 4K chunk took
    // 4,118 ms with the ~600 marks a layer of =1 against 2,081 ms without, 2026-11-25), the experts' groups keep
    // their launches back to back and the other phases' times are the untimed run's.
    bool coarse = [] { const char* v = strata::env_get("PREFILL_TIMING"); return v != nullptr && v[0] == '2'; }();
    std::vector<strata::gpu::Event*> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kPfCount] = {};
    void mark(int phase, strata::gpu::Stream s) {
        if (!on) return;
        if (coarse && (phase == kPfWaitCopy || phase == kPfGemmGU || phase == kPfGemmD)) phase = kPfDequant;
        // a mark in the phase already running adds nothing to the totals (the gaps are charged to the earlier mark's
        // phase either way), but every event record is a submission of its own under WDDM (~80 us on a 6900 XT,
        // Windows 11): compute() marks "dequant" once per expert, which put ~16 records per MMQ group on the stream
        // and charged the launch gaps they made to "dequant".  The same totals, a fraction of the records.
        if (strata::prefill::timer_mark_repeats(ph.data(), used, phase)) return;
        if (used == ev.size()) {
            strata::gpu::Event* e = nullptr;
            strata::gpu::event_create(&e, true);
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        strata::gpu::event_record(ev[used], s);
        ++used;
    }
    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (strata::gpu::event_elapsed_ms(&t, ev[i], ev[i + 1])) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }
    ~PfTimer() {
        for (strata::gpu::Event* e : ev) strata::gpu::event_destroy(e);
    }
};

// ---- KVA (STRATA_KVA, research): the capture and oracle taps of the late layers' block inputs ---------------
//
// A capture run writes, for every layer at or after the split and every chunk, the chunk's multi-stream residual
// R [T, hc*n_embd] as it ENTERS the layer - exactly the vector a projector would have to produce.  One file per
// layer (`L<layer>.bin`), rows in position order, bf16 (fp32 with STRATA_KVA_CAPTURE_FP32, for parity runs): a
// reader seeks straight to a position.  The oracle mode replays such a file in place of a projector, which is how
// the state-only path is checked against the full one before any weights are fitted.
struct KvaTap {
    std::string dir;
    bool fp32 = false;
    std::vector<std::FILE*> f;      // one per layer, opened on first use
    std::vector<int64_t> next_pos;  // where the next record must start (0: nothing written yet)
    std::vector<float> host;        // one chunk's rows, fp32
    std::vector<uint16_t> bf;       // their bf16 image
    std::string err;

    void open(const std::string& d, bool is_fp32) {
        dir = d;
        fp32 = is_fp32;
        f.assign(128, nullptr);
        next_pos.assign(128, 0);
    }
    void close() {
        for (std::FILE*& p : f) { if (p != nullptr) std::fclose(p); p = nullptr; }
    }
    /// A new cold read starts: a capture file holds one prompt's rows, so every layer starts over.
    void begin_prompt() {
        close();
        if (next_pos.empty()) next_pos.assign(f.size(), 0);
        for (int64_t& p : next_pos) p = 0;
    }
    std::string path(int64_t layer) const { return dir + "/L" + std::to_string((long long) layer) + ".bin"; }

    /// The chunk's rows of `layer` from the device residual `R` - a capture.
    bool write(int64_t layer, const float* R, int64_t T, int64_t p0, int64_t Dw, strata::gpu::Stream cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva capture: layer out of range"; return false; }
        if (next_pos[(size_t) layer] != p0) {
            err = "kva capture: layer " + std::to_string((long long) layer) + " expects position " +
                  std::to_string((long long) next_pos[(size_t) layer]) + ", got " + std::to_string((long long) p0) +
                  " (a capture needs one cold, in-order read)";
            return false;
        }
        host.resize((size_t) (T * Dw));
        if (!strata::gpu::copy_async(host.data(), R, (size_t) (T * Dw) * 4, cs) || !strata::gpu::stream_sync(cs)) {
            err = "kva capture: the residual copy failed";
            return false;
        }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "wb");
            if (p == nullptr) { err = "kva capture: cannot write " + path(layer); return false; }
        }
        if (fp32) {
            std::fwrite(host.data(), 4, host.size(), p);
        } else {
            bf.resize(host.size());
            for (size_t i = 0; i < bf.size(); ++i) {   // round to nearest even, as STRATA_PREFILL_DUMP_R_ALL does
                uint32_t u;
                std::memcpy(&u, &host[i], 4);
                u += 0x7fffu + ((u >> 16) & 1u);
                bf[i] = (uint16_t) (u >> 16);
            }
            std::fwrite(bf.data(), 2, bf.size(), p);
        }
        std::fflush(p);
        next_pos[(size_t) layer] = p0 + T;
        return true;
    }

    /// The chunk's rows of `layer` into the device residual `R` - an oracle replay.
    bool read(int64_t layer, float* R, int64_t T, int64_t p0, int64_t Dw, strata::gpu::Stream cs) {
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva oracle: layer out of range"; return false; }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "rb");
            if (p == nullptr) { err = "kva oracle: cannot read " + path(layer); return false; }
        }
        const int64_t nv = T * Dw;
        const int64_t esz = fp32 ? 4 : 2;
        const long long off = (long long) p0 * Dw * esz;
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(p, off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(p, (off_t) off, SEEK_SET) == 0;
#endif
        if (!seek_ok) { err = "kva oracle: cannot seek " + path(layer); return false; }
        // the previous chunk's upload may still read `host`: it is refilled only once that copy has landed
        if (!strata::gpu::stream_sync(cs)) { err = "kva oracle: the stream failed"; return false; }
        host.resize((size_t) nv);
        size_t got = 0;
        if (fp32) {
            got = std::fread(host.data(), 4, (size_t) nv, p);
        } else {
            bf.resize((size_t) nv);
            got = std::fread(bf.data(), 2, (size_t) nv, p);
            for (size_t i = 0; i < got; ++i) {   // bf16 -> fp32: the top half, exactly
                const uint32_t u = (uint32_t) bf[i] << 16;
                std::memcpy(&host[i], &u, 4);
            }
        }
        if (got != (size_t) nv) {
            err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                  ": wanted " + std::to_string((long long) nv) + " values, got " + std::to_string((long long) got);
            return false;
        }
        if (!strata::gpu::copy_async(R, host.data(), (size_t) nv * 4, cs)) {
            err = "kva oracle: the upload failed";
            return false;
        }
        return true;
    }
};
}  // namespace

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    // upstream 711a7e937: the stall report asks this stream (the one the waits below block on) whether its work is done
    const core::WatchedStream watched("the prompt path's compute stream", (void*) m.cs, m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    TwIdxStage tw_stage;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
    const bool single_stage = next_ == nullptr && hand_in_ == nullptr && !helper_;
    const bool resident = !m.src || (m.cache && !m.borrowed && m.cache->slots() >= (LE - LB) * g.n_expert);
    // Hand-offs and the layer-major path keep their own chunk grid. The callbacks below still report only
    // completed chunks, in position order, including when a caller stops at a BYIELD boundary.
    const PromptChunkPlan chunks = single_stage && strata::env_auto("DYNAMIC_CHUNK") != 0
        ? plan_prompt_chunks(n, pos0, m.T, resident ? m.dynamic_chunk_cap : 0, resident ? 0 : stream_all_min())
        : PromptChunkPlan{n, equal_step(n, m.T, single_stage)};
    // STRATA_KVA: the approximate-prefix plan of this run, if it qualifies (a cold read of one long prompt, one
    // stage, no capture).  Positions [0, kva_frontier) are approximated in the layers at and after the split.
    const KvaConfig& kva = kva_config();
    const KvaEngine& kva_eng = kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    const bool kva_unmeasured = g.n_layers != 48 || g.n_expert != 512;   // Qwen3.8-Flash-Next's shape
    const char* kva_why_not = kva.decline(kva_eng, pos0, n, LB, LE, (int64_t) g.n_layers, embd_rows != nullptr,
                                          kva_unmeasured);
    if (kva_why_not == nullptr && kva_unmeasured) {
        // STRATA_KVA_ANY_MODEL=1 (research): allowed on a shape KVA was not measured on, with a warning once
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "xestrata prefill: WARNING: XESTRATA_KVA_ANY_MODEL=1: KVA was only measured on Qwen3.8-Flash-Next "
                                 "(48 layers, 512 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    const int64_t kva_split = std::min<int64_t>(std::max<int64_t>(kva.split, 1), g.n_layers);
    const int64_t kva_frontier = std::max<int64_t>(0, n - kva_suffix);
    static KvaTap kva_capture;   // process-wide: one cold read at a time, so the per-layer position is enough
    static KvaTap kva_oracle;
    int64_t kva_positions = 0, kva_chunks = 0;   // what actually took the approximate path (diagnostics)
    if (kva.capture && kva_capture.f.empty()) kva_capture.open(kva.capture_dir, kva.capture_fp32);
    if (kva.capture && pos0 == 0 && hand_in_ == nullptr) kva_capture.begin_prompt();   // one prompt per capture
    if (kva_run && kva.mode == KvaConfig::Mode::Oracle && kva_oracle.f.empty())
        kva_oracle.open(kva.oracle_dir, kva.oracle_fp32);
    // the next stage reads chunk c while this one reads chunk c + 1 (declared first: an early return waits for it
    // before anything it reads goes away)
    struct NextWait {
        PrefillLink* l;
        ~NextWait() {
            std::string e;
            if (l != nullptr) (void) l->wait(e);
        }
    } next_wait{next_};
    struct PleDrain {   // STRATA_PLE_COPY_STREAM: no upload left in flight from a buffer the next run refills
        strata::gpu::Stream s;
        ~PleDrain() { if (s) strata::gpu::stream_sync(s); }
    } ple_drain{m.ple_copy};
    int hand_buf = 0;
    bool ple_emb_live = false;   // E5: previous chunk recorded ple_emb_free after layer-1 PLE
    bool ple_raw_live = false;   // previous chunk recorded ple_raw_free after ple_dequant
    bool ple_buf_used[2] = {false, false};
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;   // STRATA_PREFILL_TIMING: the host's share
    double host_route_ms = 0, host_fold_ms = 0, host_group_ms = 0;   // ...at each MoE layer: the routing's sync, the
                                                                     // timer's own folding, the grouping
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const uint64_t gdn_state_elems = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const uint64_t gdn_state_slots = strata::kernels::gdn_recurrent_slots(gdn_state_elems, ss.gdn_state_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    struct GdnF32Scratch {
        float* ptr = nullptr;
        ~GdnF32Scratch() {
            if (ptr != nullptr) strata::gpu::free(ptr);
        }
    } gdn_f32_work;
    if (ss.gdn_state_bf16 && gdn_state_elems > 0) {
        if (!strata::gpu::alloc_device(&gdn_f32_work.ptr, (size_t) gdn_state_elems * sizeof(float))) {
            err = std::string("prefill: GDN FP32 scratch allocation failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    PfTimer pt;
    const strata::gpu::Stream cs = m.cs;
    const int64_t K = m.K;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * kModelK, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    // the PLE block batched over the chunk: the pinned postops and a BF16 or GGUF-native key (else token by token);
    // STRATA_PLE_BATCH=0 keeps the per-token block (the A/B)
    static const bool ple_batch_env = [] {
        const char* v = strata::env_get("PLE_BATCH");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const int64_t N = g.n_embd, D = g.hc_dim(), LR = g.hc_lr;
    const int64_t C = g.ssm_conv_channels, ZV = g.ssm_value_dim, HV = g.ssm_v_heads, HK = g.ssm_k_heads;
    const int64_t NH = g.n_head, QDIM = g.n_head * g.head_dim, FF = g.n_ff, FF2 = 2 * g.n_ff;
    const int64_t GU_ELEMS = gu_elems_of(g), D_ELEMS = d_elems_of(g);
    const size_t ple_rb = (ss.ple.table != nullptr && ss.ple.table->is_open()) ? ss.ple.table->row_bytes()
                                                                                : (size_t) strata::kernels::PLE_ROW_BYTES;
    const int ple_hd = (ss.ple.table != nullptr && ss.ple.table->is_open()) ? ss.ple.table->head_dim()
                                                                             : strata::kernels::PLE_HEAD_DIM;
    const bool ple_batch = ple_on && ple_batch_env &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / (((uint64_t) 3 * (uint64_t) D + (uint64_t) N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, prev0, chunks](int64_t c0, int buf, std::string& e) -> bool {
        const int64_t T = chunks.rows_at(c0);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };   // prev0, then the tokens
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        // STRATA_PLE_COMPACT: gather raw quantized PLE rows into the same pinned buffer and dequantize on device.
        if (ple_compact_on() && m.ple_pageable[buf].empty() && m.ple_raw_dev != nullptr &&
            ss.ple.table->can_gather_raw()) {
            if (!ss.ple.table->gather_raw(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf], e))
                return false;
            m.ple_compact[buf] = true;
            return true;
        }
        m.ple_compact[buf] = false;
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;
    // Start chunk 0's PLE gather immediately before chunk setup / embedding / QSA step prep so host I/O overlaps
    // with all of chunk 0's setup and layer 0 compute.
    if (ple_on && n > 0) {
        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err] {
            strata::aux_cpus::pin_current_thread();
            return ple_gather(0, 0, ple_next_err);
        });
    }

    struct NextWaitGuard {
        PrefillLink* link = nullptr;
        ~NextWaitGuard() {
            if (link != nullptr) {
                std::string ignore;
                (void) link->wait(ignore);
            }
        }
    } next_wait_guard{next_};

    KvStagePrefetch kv_prefetch(cs, s, ss.qsa_states[ss.qsa_primary()].n_pages, m.stage, m.ident_table);
    size_t stream_ring_head = 0;
    for (int64_t c0 = 0; c0 < n; c0 += chunks.rows_at(c0)) {
        kv_prefetch.begin_sweep();
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        if (strata::env_get("TRACE")) {   // the stage and the time, one clock for the process (upstream 14d076ee2, 3a2675302)
            static const Clock::time_point t0 = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "xestrata trace: prompt chunk %lld of %lld stage [%lld,%lld) %.1f ms\n", (long long) c0,
                         (long long) n, (long long) stage_lb_, (long long) stage_le_, ms);
            std::fflush(stderr);
        }
        const int64_t T = chunks.rows_at(c0), p0 = pos0 + c0;
        // the DFlash2 taps of this chunk: the rows at or after tap_first_ (the ring's window)
        const int64_t tap_t0 = tap_dev_ ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : 0;
        const int64_t tap_rows = tap_dev_ ? T - tap_t0 : 0;
        if (tap_rows > std::min(tap_cap_, tap_alloc_)) { err = "prefill: the DFlash2 tap staging is smaller than the chunk's tapped rows"; return false; }
        // STRATA_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the request's full-computation suffix; a chunk in the suffix runs the ordinary path everywhere.
        const bool kva_approx = kva_run && (p0 + T <= kva_frontier);
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on (always populating all T rows in m.R before layer stage_lb_ compute: B05)
        const bool has_hand_in = (hand_in_ != nullptr) || hand_in_preloaded_;
        if (hand_in_preloaded_) {
            // Striped fallback already preloaded all T rows into m.R on m.cs.
        } else if (hand_in_ != nullptr && hand_ev_ != nullptr && hand_pieces_ > 0) {
            const bool whole = c0 == 0 && T == n;
            const size_t elem_b = hand_in_bf16_ ? sizeof(uint16_t) : sizeof(float);
            const size_t row_bytes = (size_t) D * elem_b;
            bool ok = true;
            if (hand_in_bf16_ && !hand_in_on_device_ &&
                (m.d_hand_bf16 == nullptr || m.d_hand_bf16_elems < (size_t) T * (size_t) D)) {
                err = "prefill: missing BF16 unpack buffer on receiving stage";
                return false;
            }
            auto piece_range = [&](int i, int64_t& r0, int64_t& nr) {
                if ((size_t) i < hand_ranges_.size()) {
                    r0 = hand_ranges_[(size_t) i].begin;
                    nr = hand_ranges_[(size_t) i].len;
                } else {
                    handoff_piece(n, hand_pieces_, i, r0, nr);
                }
            };
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                piece_range(i, r0, nr);
                // Sync producer piece event on its owning device context (never cross-context stream_wait_event).
                if (hand_in_src_dev_ >= 0) {
                    const core::OnDevice on_tx(hand_in_src_dev_);
                    ok = strata::gpu::event_sync(hand_ev_[i]);
                } else {
                    ok = strata::gpu::event_sync(hand_ev_[i]);
                }
                if (!ok || !whole || nr <= 0) continue;
                const size_t off_b = (size_t) r0 * row_bytes;
                const size_t nb = (size_t) nr * row_bytes;
                if (hand_in_on_device_) {
                    if (hand_in_bf16_) {
                        const auto* src_bf16 = static_cast<const uint16_t*>(hand_in_) + (size_t) r0 * (size_t) D;
                        strata::kernels::bf16_to_fp32_rows(src_bf16, m.R + (size_t) r0 * (size_t) D,
                                                           (size_t) nr * (size_t) D, m.cs);
                    } else {
                        const auto* src_f32 = static_cast<const float*>(hand_in_) + (size_t) r0 * (size_t) D;
                        ok = strata::gpu::copy_async(m.R + (size_t) r0 * (size_t) D, src_f32, nb, m.cs);
                    }
                } else {
                    const uint8_t* tx_piece = static_cast<const uint8_t*>(hand_in_) + off_b;
                    const uint8_t* rx_piece = tx_piece;
                    if (hand_in_rx_host_ != nullptr) {
                        uint8_t* rx_dst = static_cast<uint8_t*>(hand_in_rx_host_) + off_b;
                        std::memcpy(rx_dst, tx_piece, nb);
                        rx_piece = rx_dst;
                    }
                    if (hand_in_bf16_) {
                        uint16_t* dst_bf16 = m.d_hand_bf16 + (size_t) r0 * (size_t) D;
                        ok = strata::gpu::copy_async(dst_bf16, rx_piece, nb, m.cs);
                        if (ok) {
                            strata::kernels::bf16_to_fp32_rows(dst_bf16, m.R + (size_t) r0 * (size_t) D,
                                                               (size_t) nr * (size_t) D, m.cs);
                        }
                    } else {
                        ok = strata::gpu::copy_async(m.R + (size_t) r0 * (size_t) D, rx_piece, nb, m.cs);
                    }
                }
            }
            if (ok && !whole) {
                const size_t off_b = (size_t) c0 * row_bytes;
                const size_t nb = (size_t) T * row_bytes;
                if (hand_in_on_device_) {
                    if (hand_in_bf16_) {
                        const auto* src_bf16 = static_cast<const uint16_t*>(hand_in_) + (size_t) c0 * (size_t) D;
                        strata::kernels::bf16_to_fp32_rows(src_bf16, m.R, (size_t) T * (size_t) D, m.cs);
                    } else {
                        ok = strata::gpu::copy_async(m.R, static_cast<const uint8_t*>(hand_in_) + off_b, nb, m.cs);
                    }
                } else {
                    const uint8_t* tx_slice = static_cast<const uint8_t*>(hand_in_) + off_b;
                    const uint8_t* rx_slice = tx_slice;
                    if (hand_in_rx_host_ != nullptr) {
                        uint8_t* rx_dst = static_cast<uint8_t*>(hand_in_rx_host_) + off_b;
                        std::memcpy(rx_dst, tx_slice, nb);
                        rx_slice = rx_dst;
                    }
                    if (hand_in_bf16_) {
                        ok = strata::gpu::copy_async(m.d_hand_bf16, rx_slice, nb, m.cs);
                        if (ok) strata::kernels::bf16_to_fp32_rows(m.d_hand_bf16, m.R, (size_t) T * (size_t) D, m.cs);
                    } else {
                        ok = strata::gpu::copy_async(m.R, rx_slice, nb, m.cs);
                    }
                }
            }
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (XESTRATA_HANDOFF_PIPE): ") +
                      strata::gpu::last_error();
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_on_device_) {
            // Peer / SameDevice handoff: payload already landed on this stage's device buffer.
            if (hand_in_bf16_) {
                const auto* src_bf16 = static_cast<const uint16_t*>(hand_in_) + (size_t) c0 * D;
                strata::kernels::bf16_to_fp32_rows(src_bf16, m.R, (size_t) T * (size_t) D, m.cs);
            } else {
                const auto* src_f32 = static_cast<const float*>(hand_in_) + (size_t) c0 * D;
                if (!strata::gpu::copy_async(m.R, src_f32, (size_t) T * D * sizeof(float), m.cs)) {
                    err = "prefill: the layer split's device hand-off copy failed";
                    return false;
                }
            }
        } else if (hand_in_ != nullptr) {
            // Host handoff (SharedPinned or receiver-owned DualStaging): H2D + BF16 unpack run exclusively on this
            // receiver worker's compute queue m.cs.
            if (hand_in_bf16_) {
                if (m.d_hand_bf16 == nullptr || m.d_hand_bf16_elems < (size_t) T * D) {
                    err = "prefill: missing BF16 unpack buffer on receiving stage";
                    return false;
                }
                const auto* src_bf16 = static_cast<const uint16_t*>(hand_in_) + (size_t) c0 * D;
                if (!strata::gpu::copy_async(m.d_hand_bf16, src_bf16, (size_t) T * D * sizeof(uint16_t), m.cs)) {
                    err = "prefill: the layer split's BF16 hand-off upload failed";
                    return false;
                }
                strata::kernels::bf16_to_fp32_rows(m.d_hand_bf16, m.R, (size_t) T * (size_t) D, m.cs);
            } else {
                const auto* src_f32 = static_cast<const float*>(hand_in_) + (size_t) c0 * D;
                if (!strata::gpu::copy_async(m.R, src_f32, (size_t) T * D * sizeof(float), m.cs)) {
                    err = "prefill: the layer split's hand-off upload failed";
                    return false;
                }
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        strata::kernels::EmbedTable emb_table;
        std::string why;
        bool batched = !has_hand_in && m.tok_dev != nullptr && core::embed_table(*m.wt, g, m.cs, emb_table, why);
        for (int64_t t = 0; batched && t < T; ++t) {
            const int64_t tok = tokens[c0 + t];
            if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || tok >= emb_table.n_rows) batched = false;
            else m.tok_host[(size_t) t] = (int32_t) tok;
        }
        if (batched) {
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, m.cs)) {
                err = "prefill: the token id upload failed";
                return false;
            }
            strata::kernels::embed_rows(emb_table, m.tok_dev, 0, T, m.emb, m.cs);
        }
        // the picture rows go up from one pinned buffer (upstream #1996: from the caller's pageable memory a later
        // prompt on gfx1100 read stale rows); without one, from the caller's memory with the stream waited for
        // (packed: only the chunk's picture rows, so the buffer is a picture's size, not a chunk's)
        int64_t pic_rows = 0;
        for (int64_t t = 0; !has_hand_in && !batched && embd_rows && t < T; ++t)
            pic_rows += embd_rows[p0 + t] != nullptr;
        float* rows_stage = nullptr;
        if (pic_rows > 0) {
            m.emb_up.init((size_t) (pic_rows * N));
            rows_stage = reinterpret_cast<float*>(m.emb_up.begin((size_t) (pic_rows * N)));
        }
        const bool rows_pinned = rows_stage != nullptr, rows_pageable = pic_rows > 0 && !rows_pinned;
        int64_t k_row = 0;
        for (int64_t t = 0; !has_hand_in && !batched && t < T; ++t) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                const float* src = row;
                if (rows_pinned) {
                    std::memcpy(rows_stage + k_row * N, row, (size_t) N * 4);
                    src = rows_stage + k_row * N;
                    ++k_row;
                }
                if (!strata::gpu::copy_async(m.emb + t * N, src, (size_t) N * 4, m.cs)) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
            } else if (!core::embed_rows(*m.wt, g, nullptr, tokens[c0 + t], 1, m.emb + t * N, m.cs, err)) {
                return false;
            }
        }
        if ((rows_pinned && !m.emb_up.end(m.cs)) || (rows_pageable && !strata::gpu::stream_sync(m.cs))) {
            err = "prefill: the image embedding upload failed";
            return false;
        }
        if (!has_hand_in) gr_broadcast(m.emb, m.R, T, m.cs, (int) N);
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (upstream; RTX 4070, 997
        // tokens: 42 ms)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c0, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        bool ple_pre_uploaded = false;
        // E5: when the host PLE gather is already ready (for c0 > 0 from the previous chunk, or for c0 == 0 when the
        // early gather finished during embedding setup), launch its H2D copy on m.ple_copy immediately so the upload
        // overlaps with layer 0 instead of stalling at layer 1.
        if (ple_on && expert_stream_overlap_enabled() && m.ple_copy != nullptr && m.ple_emb_free != nullptr &&
            m.ple_pageable[ple_buf].empty() && ple_next.valid() &&
            ple_next.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            if (m.ple_compact[ple_buf]) {
                if (ple_raw_live && m.ple_raw_free) strata::gpu::stream_wait_event(m.ple_copy, m.ple_raw_free);
                strata::gpu::copy_async(m.ple_raw_dev, m.ple_emb_host[ple_buf],
                                        (size_t) T * strata::kernels::PLE_N_HEADS * ple_rb,
                                        m.ple_copy);
            } else {
                if (ple_emb_live) strata::gpu::stream_wait_event(m.ple_copy, m.ple_emb_free);
                strata::gpu::copy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, m.ple_copy);
            }
            strata::gpu::event_record(m.ple_copied[ple_buf], m.ple_copy);
            ple_buf_used[ple_buf] = true;
            ple_pre_uploaded = true;
        }
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            ple_pending = false;
            const auto tp = Clock::now();
            if (!ple_pre_uploaded) {
                if (!ple_next.get()) {
                    err = ple_next_err;
                    return false;
                }
                if (m.ple_compact[ple_buf]) {
                    // STRATA_PLE_COPY_STREAM: the raw rows go up on their own stream once the previous chunk's dequant
                    // has read the buffer (ple_raw_free), and the compute stream waits for them (ple_copied) only at
                    // the dequant.  ple_copied still marks the buffer's upload done for the host-side reuse guard below.
                    const strata::gpu::Stream up = m.ple_copy != nullptr ? m.ple_copy : m.cs;
                    if (up != m.cs && ple_raw_live && m.ple_raw_free)
                        strata::gpu::stream_wait_event(up, m.ple_raw_free);
                    strata::gpu::copy_async(m.ple_raw_dev, m.ple_emb_host[ple_buf],
                                            (size_t) T * strata::kernels::PLE_N_HEADS * ple_rb,
                                            up);
                    strata::gpu::event_record(m.ple_copied[ple_buf], up);
                    ple_buf_used[ple_buf] = true;
                    if (up != m.cs) strata::gpu::stream_wait_event(m.cs, m.ple_copied[ple_buf]);
                    strata::kernels::ple_dequant(ss.ple.table->format_id(), m.ple_raw_dev,
                                                 T * strata::kernels::PLE_N_HEADS, ss.ple.table->fp8_scale(),
                                                 m.ple_emb, m.cs, ple_hd);
                    if (up != m.cs && m.ple_raw_free) {
                        strata::gpu::event_record(m.ple_raw_free, m.cs);
                        ple_raw_live = true;
                    }
                } else {
                    const strata::gpu::Stream up =
                        (expert_stream_overlap_enabled() && m.ple_copy != nullptr && m.ple_pageable[ple_buf].empty())
                            ? m.ple_copy
                            : m.cs;
                    if (up != m.cs && ple_emb_live) strata::gpu::stream_wait_event(up, m.ple_emb_free);
                    strata::gpu::copy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, up);
                    strata::gpu::event_record(m.ple_copied[ple_buf], up);
                    ple_buf_used[ple_buf] = true;
                    if (up != m.cs) strata::gpu::stream_wait_event(m.cs, m.ple_copied[ple_buf]);
                }
                // the pageable fallback (no pinned RAM): waited for, as a pageable source can be read out of order
                // (upstream #1996)
                if (!m.ple_pageable[ple_buf].empty()) strata::gpu::stream_sync(m.cs);
            } else {
                strata::gpu::stream_wait_event(m.cs, m.ple_copied[ple_buf]);
                if (m.ple_compact[ple_buf]) {
                    strata::kernels::ple_dequant(ss.ple.table->format_id(), m.ple_raw_dev,
                                                 T * strata::kernels::PLE_N_HEADS, ss.ple.table->fp8_scale(),
                                                 m.ple_emb, m.cs, ple_hd);
                    if (m.ple_raw_free) {
                        strata::gpu::event_record(m.ple_raw_free, m.cs);
                        ple_raw_live = true;
                    }
                }
            }
            if (c0 + T < n) {
                if (ple_buf_used[ple_buf ^ 1])
                    strata::gpu::event_sync(m.ple_copied[ple_buf ^ 1]);   // the other buffer's upload (a chunk ago) is done
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + T, b = ple_buf ^ 1] {
                    strata::aux_cpus::pin_current_thread();
                    return ple_gather(c1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
        // ---- the QSA step records of every position in the chunk
        for (int64_t t = 0; t < T; ++t) strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
            err = "prefill: the QSA step records' upload failed";
            return false;
        }

        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        // the latent MoE's dp4a arm (Prefill::latent_experts) copies its own blobs and gives no ring entry back: its
        // chunks take no stream (one did not finish: the stream waited for slots the arm never released)
        const bool lat_arm = m.latent_ && !latent_on_standard_path();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr && !lat_arm;
        // A group shares one used event. Keep slot order continuous across chunks so that recording that event
        // again means the issuer has already taken the old dependency for *all* slots of the previous group.
        const auto ring_slot = [&](size_t k) { return (int) ((stream_ring_head + k) % (size_t) m.ring); };
        struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        size_t issued = 0, consumed = 0;
        // execution schedule (LB..LE-1 when the loop adapter is off or bypassed; expands the core passes when on)
        const auto& la = strata::kernels::flash_loop::adapter();
        const bool loop_on = la.loaded() && !loop_bypass_;
        const auto loop_plan = strata::kernels::flash_loop::schedule(g.n_layers, g.qsa_interval, LB, LE, loop_bypass_);
        const bool chunk_think_before = loop_cd_in_thinking_;
        if (loop_on && m.cd_omega != nullptr) {
            const float eff_cd_omega = loop_req_set_ ? loop_cd_omega_ : la.cd_omega;
            const bool eff_cd_thinking = loop_req_set_ ? loop_cd_thinking_ : la.cd_thinking;
            if (c0 > 0) strata::gpu::stream_sync(m.cs);
            m.cd_omega_host.resize((size_t) T);
            loop_cd_in_thinking_ = strata::kernels::flash_loop::cd_fill_omega(
                tokens + c0, T, eff_cd_omega, eff_cd_thinking, la.think_start_id, la.think_end_id,
                loop_cd_in_thinking_, m.cd_omega_host.data());
            if (!strata::gpu::copy_async(m.cd_omega, m.cd_omega_host.data(), (size_t) T * sizeof(float), m.cs)) {
                err = std::string("prefill: cd_omega upload: ") + strata::gpu::last_error();
                return false;
            }
        }
        // STRATA_KVA: `kva_layer(l)` - layer l of this chunk has no consumer left for its output: it advances only its
        // state (or, STRATA_KVA_SKIP=moe, skips only its MoE half), so its MoE half and its expert transfers are skipped
        auto kva_layer = [&](int64_t l) {
            return kva_approx && !loop_on && l >= kva_split &&
                   (kva.only == KvaConfig::Only::All || (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
        };
        if (stream_all) {
            seq_start.assign(loop_plan.size() + 1, 0);
            std::vector<Stager::Job> js;
            for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
                const int64_t l = loop_plan[sidx].layer;
                seq_start[sidx] = seq.size();
                if (kva_layer(l)) continue;   // no transfer for a layer whose MoE half is skipped
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    const bool tr = m.src->transient(l, e);   // copied by the source in the stager (never pinned)
                    const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
                    if (!tr && !b) { err = "prefill: expert source has no blob"; return false; }
                    int job = -1;
                    if (tr || !m.src->pinned(l, e)) {
                        job = (int) js.size();
                        js.push_back({b, (size_t) lay0.blob_bytes(l, e), tr ? m.src : nullptr, (int32_t) l, e});
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            seq_start[loop_plan.size()] = seq.size();
            m.stager->start(std::move(js));
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        auto issue_one = [&](size_t idx, double& ms, int64_t& n_streamed, int64_t& n_dma) {
            const StreamEntry& en = seq[idx];
            const int sl = ring_slot(idx);
            const auto th = Clock::now();
            const size_t bytes = (size_t) lay0.blob_bytes(en.l, en.e);
            const strata::gpu::Event* after = m.stage_live[sl] ? m.used[m.used_of[sl]] : nullptr;
            const uint8_t* hb = en.job < 0 ? en.blob : m.stager->wait(en.job);
            if (!strata::gpu::copy_async_after(m.stage_dev[sl], hb, bytes, m.copy, after, m.copied[sl])) return false;
            if (en.job < 0) ++n_dma;
            else m.stager->issued_one(en.job, m.copy);
            m.stage_live[sl] = true;
            ms += ms_since(th);
            ++n_streamed;
            return true;
        };
        bool issue_failed_inline = false;
        auto issue_until = [&](size_t limit) {
            limit = std::min(limit, seq.size());
            while (issued < limit && !issue_failed_inline) {
                if (issue_one(issued, stats_.ms_experts_host, stats_.experts_streamed, stats_.experts_dma)) ++issued;
                else issue_failed_inline = true;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        static const bool issuer_on = [] {
            const char* v = strata::env_get("PREFILL_ISSUER");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        std::string issuer_error;
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        struct IssuerJoin {
            std::atomic<size_t>* consumed;
            std::thread* t;
            ~IssuerJoin() {
                if (t->joinable()) {
                    // Notify alone cannot wake atomic::wait with the same value.
                    consumed->store(SIZE_MAX, std::memory_order_release);
                    consumed->notify_all();
                    t->join();
                }
            }
        } issuer_join{&a_consumed, &issuer};
        const bool threaded_issue = stream_all && issuer_on;
        if (threaded_issue) {
            issuer = std::thread([&] {
                const core::OnDevice od(m.device);
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    for (;;) {
                        const size_t c = a_consumed.load(std::memory_order_acquire);
                        if (c == SIZE_MAX) return;
                        if (idx < c + (size_t) m.ring) break;
                        if (expert_stream_overlap_enabled()) a_consumed.wait(c, std::memory_order_acquire);
                        else std::this_thread::yield();
                    }
                    if (!issue_one(idx, iss_ms, iss_streamed, iss_dma)) {
                        issuer_error = strata::gpu::last_error();
                        a_issued.store(SIZE_MAX, std::memory_order_release);
                        a_issued.notify_all();
                        return;
                    }
                    a_issued.store(idx + 1, std::memory_order_release);
                    if (expert_stream_overlap_enabled()) a_issued.notify_all();
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) {
                if (!issue_failed_inline && issued > k) return true;
                err = issue_failed_inline ? std::string("prefill: expert copy: ") + strata::gpu::last_error()
                                          : "prefill: expert copy was not issued";
                return false;
            }
            for (;;) {
                const size_t cur = a_issued.load(std::memory_order_acquire);
                if (cur == SIZE_MAX) {
                    err = "prefill: expert copy: " + issuer_error;
                    return false;
                }
                if (cur > k) return true;
                if (expert_stream_overlap_enabled()) a_issued.wait(cur, std::memory_order_acquire);
                else std::this_thread::yield();
            }
        };
        auto give_back = [&](size_t upto) {
            if (threaded_issue) {
                a_consumed.store(upto, std::memory_order_release);
                if (expert_stream_overlap_enabled()) a_consumed.notify_all();
            } else {
                issue_until(upto + (size_t) m.ring);
            }
        };
        host_setup_ms += ms_since(tsetup);
        const bool hc_fuse = hc_prefill_fuse_enabled() && !prefill_fp32_ref_enabled() && !bf16x2_hc();
        const int64_t hc_strip_b = hc_fuse ? hc_strip_tokens(m.cs, N) : 0;
        bool normed = false;          // F-2: the previous half's write already normed R for this half (rs, xn16)
        bool inj_ready = false;       // E4: the previous write or norm already computed m.inj for this half
        bool hc_mixed_ready = false;  // L2 ring strip: previous write already ran down+silu+up+mix for this half
        auto hc_need_mixed_f32 = [&](int h_idx, int64_t l_idx, int p_idx, const core::LayerView& lv,
                                     int64_t t_gemm_v) -> bool {
            bool mix_skips = false;
            if (h_idx != 0 && m.mix_moe != nullptr && m.mix_moe_scratch != nullptr && T >= 16 && !loop_on &&
                !prefill_fp32_ref_enabled()) {
                const core::WeightRef* wsg_chk = lv.get("ffn_gate_shexp.weight");
                if (wsg_chk != nullptr && wsg_chk->iq != nullptr &&
                    ((wsg_chk->iq->form.kind == strata::kernels::iqr::Kind::TrellisMad &&
                      wsg_chk->iq->form.bits >= 2 && wsg_chk->iq->form.bits <= 7) ||
                     wsg_chk->iq->form.kind == strata::kernels::iqr::Kind::SignedI8 ||
                     (wsg_chk->iq->form.is_mix_v2() &&
                      (wsg_chk->iq->form.kind == strata::kernels::iqr::Kind::TrellisLut ||
                       wsg_chk->iq->form.kind == strata::kernels::iqr::Kind::TrellisMadG))) &&
                    (wsg_chk->iq->form.is_mix_v2() || strata::kernels::iqr::mma_usable(m.cs))) {
                    const core::WeightRef* wsd_chk = lv.get("ffn_down_shexp.weight");
                    const bool v2_sh = wsg_chk->iq->form.is_mix_v2();
                    const bool r_sh = wsg_chk->iq->form.rotated;
                    const bool g2_sh = !v2_sh &&
                                       (wsg_chk->iq->form.scale == strata::kernels::iqr::ScaleKind::U8Group256RowBf16);
                    const bool d_v2 = (wsd_chk != nullptr && wsd_chk->iq != nullptr) && wsd_chk->iq->form.is_mix_v2();
                    const bool d_g2 = (wsd_chk != nullptr && wsd_chk->iq != nullptr) && !d_v2 &&
                                      wsd_chk->iq->form.has_256_group();
                    const size_t xq_b = (static_cast<size_t>(T) * static_cast<size_t>(N) + 255u) & ~size_t{255u};
                    const size_t ngrp = static_cast<size_t>(N / (g2_sh ? 256 : strata::kernels::iqr::kBlockK));
                    const size_t xs_b = (static_cast<size_t>(T) * ngrp * sizeof(float) + 255u) & ~size_t{255u};
                    const size_t c_xq_b = (static_cast<size_t>(t_gemm_v) * static_cast<size_t>(N) + 255u) & ~size_t{255u};
                    const size_t c_xs_b = (static_cast<size_t>(t_gemm_v) * ngrp * sizeof(float) + 255u) & ~size_t{255u};
                    const size_t d_ngrp = static_cast<size_t>(FF / (d_g2 ? 256 : strata::kernels::iqr::kBlockK));
                    const size_t sh_xq_b =
                        (static_cast<size_t>(t_gemm_v) * static_cast<size_t>(FF) + 255u) & ~size_t{255u};
                    const size_t sh_xs_b =
                        (static_cast<size_t>(t_gemm_v) * d_ngrp * sizeof(float) + 255u) & ~size_t{255u};
                    const size_t scr_b = static_cast<size_t>(m.gemm.scratch_elems()) * sizeof(uint16_t);
                    mix_skips = wsd_chk != nullptr && wsd_chk->iq != nullptr &&
                                m.mix_moe->can_reuse_pre_xq(l_idx, r_sh, g2_sh, v2_sh, wsg_chk->iq->form.fwht_block,
                                                            wsg_chk->iq->form.xform_id) &&
                                m.gemm.can_cache_iqr(t_gemm_v, N, g2_sh) &&
                                (c_xq_b + c_xs_b + sh_xq_b + sh_xs_b <= scr_b) && (xq_b + xs_b <= m.mix_moe_scratch_bytes);
                }
            }
            return ((h_idx != 0) && !mix_skips) ||
                   (loop_on && (la.has_lora(p_idx, l_idx, strata::kernels::flash_loop::Target::Attn) ||
                                (!core::is_qsa_layer(g, l_idx)
                                     ? la.has_gdn_lora(p_idx, l_idx)
                                     : (la.has_lora(p_idx, l_idx, strata::kernels::flash_loop::Target::QsaQ) ||
                                        la.has_lora(p_idx, l_idx, strata::kernels::flash_loop::Target::QsaK) ||
                                        la.has_lora(p_idx, l_idx, strata::kernels::flash_loop::Target::QsaV) ||
                                        la.has_lora(p_idx, l_idx, strata::kernels::flash_loop::Target::QsaO)))));
        };
        if (m.mix_moe != nullptr && T >= 16) {
            m.mix_moe->reset_prefetch(m.cs);
            for (const auto& stp0 : loop_plan) {
                if (m.mix_moe->layer_has_cpu_overflow(stp0.layer)) {
                    m.mix_moe->prefetch_layer(stp0.layer, m.cs);
                    break;
                }
            }
        }
        const bool allow_r_f16 = (strata::env_auto("PREFILL_R_F16") != 0) && hc_fuse && !loop_on && !kva.capture &&
                                  !kva_run && !strata::kernels::cvec().loaded() && (tap_next_attn_mix_ || tap_rows == 0) &&
                                  m.xn16 != nullptr && T >= 16 && g.n_layers >= 4 && LB == 0 && LE == g.n_layers;
        bool r_is_f16 = false;
        auto R_ptr = [&](int64_t t0) -> float* {
            return r_is_f16 ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(m.R) + (size_t) t0 * D)
                             : (m.R + (size_t) t0 * D);
        };
        auto r_to_f32 = [&]() {
            if (!r_is_f16) return;
            strata::gpu::copy_async(m.xn16, m.R, (size_t) T * D * 2, m.cs);
            from_f16(m.xn16, m.R, (int64_t) T * D, m.cs);
            r_is_f16 = false;
        };
        for (size_t sidx = 0; sidx < loop_plan.size(); ++sidx) {
            const strata::kernels::flash_loop::Step& stp = loop_plan[sidx];
            const int64_t l = stp.layer;
            const int pass = stp.pass;
            core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
            core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
            const core::LayerView v(*m.wt, l);
            // STRATA_KVA: a state-only layer advances its state and writes nothing to R; STRATA_KVA_SKIP=moe runs the
            // whole attention half and skips the MoE half; `kva_subst` replays the block input from a capture (oracle)
            const bool kva_l = kva_layer(l);
            const bool kva_moe_only = kva_l && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_l && !kva_moe_only;
            const bool kva_subst = kva_l && kva.mode == KvaConfig::Mode::Oracle;
            const bool kva_cap_layer = kva.capture && LB == 0 && LE == g.n_layers && l >= kva_split;
            if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
            // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
            if (l == 1 && ple_on && ple_batch) {
                // the whole chunk at once, in sub-batches carved from the idle scratch region: the key and value
                // projections as GEMMs (a token at a time they re-read ~52 MB of BF16 key per token on the IQ
                // files), the rest with the per-token kernels' arithmetic (native_ple_postops_batch)
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                const strata::kernels::PleWeights& pw = ss.ple.w;
                const int64_t HD = D;
                const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2() ? 4 : 2) + 4096;
                const int64_t sb_cap = (int64_t) (m.region_bytes / per_token);
                const int64_t SB = std::min<int64_t>(T, sb_cap > 8 ? (sb_cap & ~int64_t{7}) : sb_cap);
                for (int64_t s0 = 0; s0 < T; s0 += SB) {
                    const int64_t nb = std::min(SB, T - s0);
                    const int64_t nb_g = dense_gemm_rows(nb, sb_cap, m.cs);
                    uint8_t* q = m.region;
                    auto carve_f = [&](size_t n) { float* p = reinterpret_cast<float*>(q); q += (n * 4 + 255) & ~(size_t) 255; return p; };
                    float* key = carve_f((size_t) nb_g * HD);
                    float* qn = carve_f((size_t) nb * HD);
                    float* gated = carve_f((size_t) nb * HD);
                    float* val = carve_f((size_t) nb_g * N);
                    float* gate = carve_f((size_t) nb * 4);
                    uint16_t* e16 = (uint16_t*) carve_f((size_t) nb_g * N / 2);
                    uint16_t* e16_lo = bf16x2() ? (uint16_t*) carve_f((size_t) nb_g * N / 2) : nullptr;
                    const float* emb = m.ple_emb + s0 * N;
                    if (pw.key_bf16 != nullptr) {
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                        m.gemm.bf16(e16, pw.key_bf16, key, nb_g, HD, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb_g, HD, N, 0, true);
                    } else {
                        kernels::f32_to_f16_bulk(emb, e16, nb * N, m.cs);
                        m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb_g, HD, N);
                        to_bf16(emb, e16, nb * N, m.cs, e16_lo);
                    }
                    m.gemm.bf16(e16, pw.value_bf16, val, nb_g, N, N);
                    if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb_g, N, N, 0, true);
                    try {
                        strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                  gate, (int) nb, m.cs, (int) N);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                }
                stats_.ms_ple += ms_since(tp);
                if (m.ple_emb_free != nullptr) {
                    strata::gpu::event_record(m.ple_emb_free, m.cs);
                    ple_emb_live = true;
                }
            } else if (l == 1 && ple_on) {
                pt.mark(kPfPle, cs);
                const auto tp = Clock::now();
                for (int64_t t = 0; t < T; ++t) {
                    strata::kernels::PleOut po;
                    po.normalized = m.ple_norm;
                    po.result = m.R + t * D;
                    try {
                        strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                   ss.ple.scratch, m.cs, (int) N);
                    } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, m.cs, (int) N);
                }
                stats_.ms_ple += ms_since(tp);
                if (m.ple_emb_free != nullptr) {
                    strata::gpu::event_record(m.ple_emb_free, m.cs);
                    ple_emb_live = true;
                }
            }
            // STRATA_KVA: the capture and the oracle hook the residual ENTERING the layer - the vector a projector
            // has to produce for it.  A capture run is an ordinary full read; the oracle replaces the input.
            if (kva_cap_layer && !kva_capture.write(l, m.R, T, p0, D, cs)) { err = kva_capture.err; return false; }
            if (kva_subst) {
                if (!kva_oracle.read(l, m.R, T, p0, D, cs)) { err = kva_oracle.err; return false; }
                normed = false;   // the previous half's norm of R is stale once the input is replaced
                inj_ready = false;
                hc_mixed_ready = false;
            }
            // the core's anchor / previous-pass checkpoints and the pass's entry & mixer, before this step's read
            if (stp.save_anchor_before)
                strata::gpu::copy_async(m.R_anchor, m.R, (size_t) T * D * 4, m.cs);
            if (stp.run_workspace_entry) {
                strata::kernels::flash_loop::workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
                normed = false;
                inj_ready = false;
                hc_mixed_ready = false;
            }
            if (stp.run_cross_pass_mixer) {
                strata::kernels::flash_loop::cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, stp.core_step, (int) T, m.cs);
                normed = false;
                inj_ready = false;
                hc_mixed_ready = false;
            }
            for (int half = 0; half < 2; ++half) {
                bool combine_deferred = false;
                bool shared_is_bf16 = false;
                strata::kernels::iqr::MoeDeferredCombine mix_deferred{};
                if (kva_moe_only && half == 1) {
                    // KVA moe-skip: the attention half wrote its output into R (its write normed R with this layer's
                    // FFN weights, which nothing reads now); this layer's MoE half has no consumer left
                    normed = false;
                    inj_ready = false;
                    hc_mixed_ready = false;
                    if (stream_all) {   // the stream holds no entry of this layer: what came before is given back
                        consumed = std::max(consumed, seq_start[sidx + 1]);
                        give_back(consumed);
                    }
                    break;
                }
                // ---- the hyper-connection read of this half
                const int64_t T_gemm = dense_gemm_rows(T, m.T, m.cs);
                if (hc_mixed_ready) {
                    hc_mixed_ready = false;
                    normed = false;
                    inj_ready = false;
                    m.gemm.invalidate_iqr_cache();
                } else {
                const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                  su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                pt.mark(kPfHc, cs);
                // STRATA_HC_Q8 with the BF16 copies dropped: each from its Q8_0 copy, dequantized on m.cs
                core::WeightRef wdv = *wd, wuv = *wu;
                if (wd->data == nullptr) wdv.data = core::hc_bf16_view(wd, 0, m.cs);
                if (wu->data == nullptr) wuv.data = core::hc_bf16_view(wu, 1, m.cs);
                if (hc_fuse) {
                    if (r_is_f16 && !normed) r_to_f32();
                    const bool wi_ok = (wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr);
                    const bool need_mixed_f32 = hc_need_mixed_f32(half, l, pass, v, T_gemm);
                    float* const mixed_out = need_mixed_f32 ? m.mixed : nullptr;
                    const bool ring_ok =
                        !normed && wi_ok && hc_strip_b > 0 && T > hc_strip_b && m.mixed_bf_lo == nullptr &&
                        wdv.kind == core::WeightKind::Bf16InF32 && wdv.data != nullptr &&
                        wuv.kind == core::WeightKind::Bf16InF32 && wuv.data != nullptr &&
                        hc_up_fuse_pick(m.gemm, &wuv, m.lo16, m.xn16, m.gated, mixed_out, m.mixed_bf, m.mixed_h,
                                        m.mixed_bf_lo, T, T_gemm, N, LR, m.cs);
                    if (ring_ok) {
                        pt.mark(kPfHc, cs);
                        for (int64_t t0 = 0; t0 < T;) {
                            const int64_t rem = T - t0;
                            const int64_t bt = (rem <= hc_strip_b + 64) ? rem : hc_strip_b;
                            gr_norm_rs_inj(m.R + t0 * D, (const float*) wn->data, (const uint16_t*) wi->data, EPS,
                                           nullptr, m.xn16, m.inj + t0 * HC, bt, m.cs, (int) N);
                            if (!strata::kernels::fused_gr_down_silu_bf16(m.xn16, (const uint16_t*) wdv.data, m.lo16,
                                                                          bt, m.cs, (int) N, (int) LR)) {
                                if (!bf16_proj(m.gemm, &wdv, m.xn16, m.lo, bt, sd, err, 0, nullptr)) return false;
                                gr_silu(m.lo, m.lo16, bt, m.cs, nullptr, (int) LR);
                            }
                            if (!strata::kernels::fused_gr_up_mix_bf16(
                                    m.lo16, (const uint16_t*) wuv.data, m.xn16, mixed_out ? mixed_out + t0 * N : nullptr,
                                    m.mixed_bf + t0 * N, bt, m.cs, m.mixed_h + t0 * N, nullptr, (int) N, (int) LR)) {
                                if (!bf16_proj(m.gemm, &wuv, m.lo16, m.gated, bt, su, err, 0, nullptr)) return false;
                                gr_mix_xn16(m.xn16, m.gated, mixed_out ? mixed_out + t0 * N : nullptr,
                                            m.mixed_bf + t0 * N, bt, m.cs, m.mixed_h + t0 * N, nullptr, (int) N);
                            }
                            t0 += bt;
                        }
                        normed = false;
                        inj_ready = false;
                        m.gemm.invalidate_iqr_cache();
                    } else {
                    if (!normed) {
                        gr_norm_rs_inj(m.R, (const float*) wn->data, wi_ok ? (const uint16_t*) wi->data : nullptr, EPS,
                                       m.xn, m.xn16, wi_ok ? m.inj : nullptr, T, m.cs, (int) N);
                        inj_ready = wi_ok;
                    }
                    normed = false;
                    pt.mark(kPfHcDown, cs);
                    if (wdv.kind != core::WeightKind::Bf16InF32 || wdv.data == nullptr || prefill_fp32_ref_enabled() ||
                        !strata::kernels::fused_gr_down_silu_bf16(m.xn16, (const uint16_t*) wdv.data, m.lo16, T, m.cs,
                                                                  (int) N, (int) LR)) {
                        if (!bf16_proj(m.gemm, &wdv, m.xn16, m.lo, T_gemm, sd, err, 0, nullptr)) return false;
                        gr_silu(m.lo, m.lo16, T, m.cs, nullptr, (int) LR);
                    }
                    if (!inj_ready) {
                        pt.mark(kPfHcInj, cs);
                        if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T_gemm, si, err, 0, nullptr)) return false;
                    }
                    inj_ready = false;
                    pt.mark(kPfHcUp, cs);
                    const bool up_fused =
                        hc_up_fuse_pick(m.gemm, &wuv, m.lo16, m.xn16, m.gated, mixed_out, m.mixed_bf, m.mixed_h,
                                        m.mixed_bf_lo, T, T_gemm, N, LR, m.cs) &&
                        strata::kernels::fused_gr_up_mix_bf16(m.lo16, (const uint16_t*) wuv.data, m.xn16, mixed_out,
                                                              m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo, (int) N,
                                                              (int) LR);
                    if (!up_fused) {
                        auto* gated_bf16 = reinterpret_cast<uint16_t*>(m.gated);
                        if (wuv.kind == core::WeightKind::Bf16InF32 && wuv.data != nullptr &&
                            strata::kernels::onednn_dense_bf16_out(m.lo16, (const uint16_t*) wuv.data, gated_bf16,
                                                                   T_gemm, wuv.ne1, wuv.ne0, /*eltwise=*/2, 1.0f,
                                                                   m.cs)) {
                            pt.mark(kPfHcMix, cs);
                            gr_mix_xn16_sig_bf16(m.xn16, gated_bf16, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h,
                                                 m.mixed_bf_lo, (int) N);
                        } else {
                            if (!bf16_proj(m.gemm, &wuv, m.lo16, m.gated, T_gemm, su, err, 0, nullptr)) return false;
                            pt.mark(kPfHcMix, cs);
                            gr_mix_xn16(m.xn16, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo,
                                        (int) N);
                        }
                    }
                    m.gemm.invalidate_iqr_cache();
                    }
                } else {
                    // F-1: the row scales into the start of xn (the FP32 normalized rows are not written; gr_mix_r
                    // recomputes them from R)
                    if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, (int) N);
                    normed = false;
                    inj_ready = false;
                    pt.mark(kPfHcDown, cs);   // STRATA_PREFILL_TIMING: the hyper-connection read's parts on their own lines
                    if (!bf16_proj(m.gemm, &wdv, m.xn16, m.lo, T_gemm, sd, err, 0, m.xn16_lo)) return false;
                    gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo, (int) LR);
                    pt.mark(kPfHcUp, cs);
                    if (!bf16_proj(m.gemm, &wuv, m.lo16, m.gated, T_gemm, su, err, 0, m.lo16_lo)) return false;
                    pt.mark(kPfHcInj, cs);
                    if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T_gemm, si, err, 0, m.xn16_lo)) return false;
                    pt.mark(kPfHcMix, cs);
                    gr_mix_r(m.R, m.xn, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h,
                             m.mixed_bf_lo, (int) N);
                    m.gemm.invalidate_iqr_cache();
                }
                }
                if (tap_next_attn_mix_ && half == 0 && tap_rows > 0 && l < (int64_t) tap_slot_.size() &&
                    tap_slot_[(size_t) l] >= 0 && strata::kernels::flash_loop::tap_pass(stp, la, loop_bypass_)) {
                    float* dst = tap_dev_ + (size_t) tap_slot_[(size_t) l] * N;
                    if (m.mixed_bf != nullptr) {
                        strata::kernels::df2_tap_bf16_rows(
                            m.mixed_bf + (size_t) tap_t0 * N,
                            m.mixed_bf_lo ? m.mixed_bf_lo + (size_t) tap_t0 * N : nullptr, dst,
                            (int64_t) tap_local_.size() * N, N, (int) tap_rows, m.cs);
                    } else {
                        strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, dst,
                                                      (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, m.cs);
                    }
                }

                bool bo_is_bf16 = false;
                const bool allow_bo_bf16 = !prefill_fp32_ref_enabled() && !(loop_on && la.dual_coda) &&
                                           !strata::kernels::cvec().covers_block_out(l);
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                          *wsa = need(v, "ssm_a", err);
                    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                    pt.mark(kPfGdn, cs);
                    const int64_t gi = loop_on ? stp.gdn_slot : gdn_index;
                    const bool has_gdn_l = loop_on && la.has_gdn_lora(pass, l);
                    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                    float* conv = state + gdn_state_slots;
                    // KVA: the gate projection feeds only the output normalization, which a state-only layer skips
                    // (STRATA_KVA_GDN_NORM=1 keeps the full recurrence as the A/B control for the state-only one)
                    static const bool kva_gdn_norm = [] {
                        const char* e = strata::env_get("KVA_GDN_NORM");
                        return e != nullptr && (int) std::strtol(e, nullptr, 10) != 0;
                    }();
                    const bool want_gdn_z = (!kva_state_only || kva_gdn_norm);
                    const bool use_iqr_bf16_gdn = !has_gdn_l && !prefill_fp32_ref_enabled();
                    bool qkv_bf16 = false;
                    bool z_bf16 = false;
                    const bool qkv_z_paired =
                        want_gdn_z && !has_gdn_l && wqkv->iq != nullptr && wg->iq != nullptr &&
                        m.gemm.iqr_pair(m.mixed_h, *wqkv->iq, *wg->iq, m.qkv, C, use_iqr_bf16_gdn ? 1 : 0, m.z, ZV,
                                        use_iqr_bf16_gdn ? 1 : 0, T_gemm);
                    if (qkv_z_paired) {
                        qkv_bf16 = use_iqr_bf16_gdn;
                        z_bf16 = use_iqr_bf16_gdn;
                    } else {
                        qkv_bf16 = use_iqr_bf16_gdn &&
                                   native_proj_bf16(m.gemm, wqkv, m.mixed_h, reinterpret_cast<uint16_t*>(m.qkv), T_gemm);
                        if (!qkv_bf16 &&
                            !native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T_gemm, v.name("attn_qkv.weight"), err))
                            return false;
                        if (has_gdn_l)
                            strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.qkv, (int) C, pass, l,
                                                                  strata::kernels::flash_loop::Target::GdnQkv, (int) T, m.cs);
                        if (want_gdn_z) {
                            z_bf16 = use_iqr_bf16_gdn &&
                                     native_proj_bf16(m.gemm, wg, m.mixed_h, reinterpret_cast<uint16_t*>(m.z), T_gemm);
                            if (!z_bf16 &&
                                !native_proj(m.gemm, wg, m.mixed_h, m.z, T_gemm, v.name("attn_gate.weight"), err))
                                return false;
                        }
                        if (has_gdn_l && want_gdn_z)
                            strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.z, (int) ZV, pass, l,
                                                                  strata::kernels::flash_loop::Target::GdnZ, (int) T, m.cs);
                    }
                    const bool ab_fused =
                        !has_gdn_l && wa->kind == core::WeightKind::Bf16InF32 &&
                        wb->kind == core::WeightKind::Bf16InF32 && wa->data != nullptr && wb->data != nullptr &&
                        wa->ne0 == N && wb->ne0 == N && wa->ne1 == HV && wb->ne1 == HV &&
                        (static_cast<const uint16_t*>(wb->data) == static_cast<const uint16_t*>(wa->data) + HV * N);
                    if (ab_fused) {
                        m.gemm.bf16(m.mixed_bf, static_cast<const uint16_t*>(wa->data), m.ab, T_gemm, 2 * HV, N);
                        if (m.mixed_bf_lo) {
                            m.gemm.bf16(m.mixed_bf_lo, static_cast<const uint16_t*>(wa->data), m.ab, T_gemm, 2 * HV, N,
                                        0, true);
                        }
                    } else {
                        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T_gemm, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                        if (has_gdn_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), pass, l,
                                                                              strata::kernels::flash_loop::Target::GdnA, (int) T, m.cs);
                        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T_gemm, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                        if (has_gdn_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), pass, l,
                                                                              strata::kernels::flash_loop::Target::GdnB, (int) T, m.cs);
                    }
                    pt.mark(kPfGdnConv, cs);   // "gdn" is the projections in; the rest on their own lines
                    if (!prefill_fp32_ref_enabled()) {
                        const ActView qkv{m.qkv, T, C, C, qkv_bf16 ? ActDtype::BF16 : ActDtype::FP32};
                        const ActView ab{m.ab, T, 2 * HV, 2 * HV, ActDtype::FP32};
                        gdn_prepare(conv, qkv, (const float*) wc->data, m.hbuf, ab, (const float*) wdt->data,
                                    (const float*) wsa->data, m.gate, m.beta, EPS, m.cs, HK, HV);
                    } else {
                        gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, HK, HV);
                        gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, m.cs, HK, HV);
                    }
                    pt.mark(kPfGdnRec, cs);
                    float* rec_state = state;
                    if (ss.gdn_state_bf16) {
                        strata::kernels::gdn_state_bf16_to_f32(state, gdn_f32_work.ptr, gdn_state_elems, m.cs);
                        rec_state = gdn_f32_work.ptr;
                    }
                    if (kva_state_only && !kva_gdn_norm)   // KVA: the recurrence without the output normalization
                        gdn_recurrence_state_only(rec_state, m.hbuf, m.gate, m.beta, m.y, T, m.cs, HK, HV);
                    else
                        gdn_recurrence(rec_state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T,
                                       m.cs, HK, HV, false, 0, z_bf16 ? reinterpret_cast<const uint16_t*>(m.z) : nullptr);
                    if (ss.gdn_state_bf16)
                        strata::kernels::gdn_state_f32_to_bf16(gdn_f32_work.ptr, state, gdn_state_elems, m.cs);
                    pt.mark(kPfGdnOut, cs);
                    // KVA: the out projection feeds only the residual write and the MoE half
                    m.gemm.invalidate_iqr_cache();
                    if (!kva_state_only) {
                        if (allow_bo_bf16 && !has_gdn_l &&
                            native_proj_bf16(m.gemm, wo, m.y_h, reinterpret_cast<uint16_t*>(m.bo), T_gemm)) {
                            bo_is_bf16 = true;
                        } else if (!native_proj(m.gemm, wo, m.y_h, m.bo, T_gemm, v.name("ssm_out.weight"), err)) {
                            return false;
                        }
                    }
                    if (has_gdn_l && !kva_state_only)
                        strata::kernels::flash_loop::lora_add_f16(m.y_h, (int) ZV, m.bo, (int) N, pass, l,
                                                                  strata::kernels::flash_loop::Target::GdnOut, (int) T, m.cs);
                    ++gdn_index;
                    if (kva_state_only) {
                        // the layer consumes no expert (its stream holds none): what came before is given back, so
                        // the issuer thread never waits for this layer
                        if (stream_all) {
                            consumed = std::max(consumed, seq_start[sidx + 1]);
                            give_back(consumed);
                        }
                        break;   // state advanced: no gated residual write, no MoE half of this layer
                    }
                } else if (half == 0) {
                    // ======================= QSA =======================
                    const int64_t qi = loop_on ? stp.qsa_slot : qsa_index;
                    const bool has_qsa_l = loop_on && (la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaQ) ||
                                                       la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaK) ||
                                                       la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaV) ||
                                                       la.has_lora(pass, l, strata::kernels::flash_loop::Target::QsaO));
                    const core::QsaState& st = ss.qsa_states[qi];
                    const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                          *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                          *wik = need(v, "indexer.k_proj.weight", err),
                                          *wiq = need(v, "indexer.q_proj.weight", err),
                                          *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                          *wiqn = need(v, "indexer.q_norm.weight", err),
                                          *wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                    pt.mark(kPfQsa, cs);
                    const bool kv_paired =
                        !has_qsa_l && wk->iq != nullptr && wv->iq != nullptr &&
                        m.gemm.iqr_pair(m.mixed_h, *wk->iq, *wv->iq, m.Kc, 512, 0, m.Vc, 512, 0, T_gemm);
                    if (!kv_paired) {
                        if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T_gemm, v.name("attn_k.weight"), err)) return false;
                        if (has_qsa_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.Kc, 512, pass, l,
                                                                              strata::kernels::flash_loop::Target::QsaK, (int) T, m.cs);
                        if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T_gemm, v.name("attn_v.weight"), err)) return false;
                        if (has_qsa_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.Vc, 512, pass, l,
                                                                              strata::kernels::flash_loop::Target::QsaV, (int) T, m.cs);
                    }
                    // KVA: the query projections have no consumer when only the KV/indexer state advances
                    const bool fused_i4r = st.kv_i4r != 0 && !prefill_fp32_ref_enabled();
                    bool qf_is_bf16 = false;
                    if (!kva_state_only) {
                        if (!has_qsa_l && !prefill_fp32_ref_enabled() && !fused_i4r && QDIM == NH * 256 &&
                            native_proj_bf16(m.gemm, wq, m.mixed_h, reinterpret_cast<uint16_t*>(m.Qf), T_gemm)) {
                            qf_is_bf16 = true;
                        } else if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T_gemm, v.name("attn_q.weight"), err)) {
                            return false;
                        }
                    }
                    if (has_qsa_l && !kva_state_only)
                        strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.Qf, (int) (m.g->n_head * 2 * m.g->head_dim), pass, l,
                                                              strata::kernels::flash_loop::Target::QsaQ, (int) T, m.cs);
                    const bool iqk_fused =
                        !kva_state_only && !prefill_fp32_ref_enabled() && N >= 640 &&
                        wiq->kind == core::WeightKind::Bf16InF32 && wik->kind == core::WeightKind::Bf16InF32 &&
                        wiq->data != nullptr && wik->data != nullptr && wiq->ne0 == N && wik->ne0 == N &&
                        wiq->ne1 == 512 && wik->ne1 == 128 &&
                        (static_cast<const uint16_t*>(wik->data) == static_cast<const uint16_t*>(wiq->data) + 512 * N);
                    if (iqk_fused) {
                        m.gemm.bf16(m.mixed_bf, static_cast<const uint16_t*>(wiq->data), m.bo, T_gemm, 640, N);
                        if (m.mixed_bf_lo) {
                            m.gemm.bf16(m.mixed_bf_lo, static_cast<const uint16_t*>(wiq->data), m.bo, T_gemm, 640, N,
                                        0, true);
                        }
                    } else {
                        if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T_gemm, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        if (!kva_state_only && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T_gemm, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    }
                    const bool staged = staged_kv(st);
                    const bool kv_resident_covers =
                        staged && st.kv_mode == 2 && st.n_slots > 0 && (p0 + T) <= st.n_slots * s.page_size;
                    const bool staged_read = staged && !kv_resident_covers;
                    const auto* kv_plane = &m.stage;
                    // the chunk's cells reach the host copy by DMA from the staging pool (or resident VRAM slots when
                    // kv_resident_covers holds), not by the append kernel's stores over the link (core/kv_host_dma.hpp)
                    const bool host_by_dma = core::kv_host_dma_use(core::kv_host_dma(), staged,
                                                                   staged_read ? m.stage.present() : st.host.present());
                    if (!fused_i4r) {
                        if (!prefill_fp32_ref_enabled()) {
                            strata::kernels::rms_norm_rope_heads(m.Kc, 512, 256, (const float*) wkn->data, m.Kc, 512,
                                                                 T, 2, 256, 64, EPS, p0,
                                                                 strata::kernels::rope_scaling(), m.cs);
                        } else {
                            kernels::rms_norm_rows(m.Kc, (const float*) wkn->data, 1, m.Kc, nullptr, 256,
                                                   (int) (T * 2), EPS, m.cs);
                            rope(m.Kc, T, 2, 256, 512, p0, strata::kernels::rope_scaling(), m.cs);
                        }
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    if (staged_read) {
                        pt.mark(kPfKvStage, cs);
                        const int fmt = core::qsa_kv_format(st);
                        const strata::kernels::KvHostPools* next = nullptr;
                        if (!loop_on && p0 > 0) {
                            for (size_t i = sidx + 1; i < loop_plan.size(); ++i) {
                                if (!core::is_qsa_layer(g, loop_plan[i].layer)) continue;
                                const auto& candidate = ss.qsa_states[qi + 1];
                                if (staged_kv(candidate) && core::qsa_kv_format(candidate) == fmt &&
                                    !(candidate.kv_mode == 2 && candidate.n_slots > 0 &&
                                      (p0 + T) <= candidate.n_slots * s.page_size))
                                    next = &candidate.host;
                                break;
                            }
                        }
                        kv_plane = &kv_prefetch.stage(st.host, fmt, (p0 + s.page_size - 1) / s.page_size,
                                                     next, (p0 + s.page_size - 1) / s.page_size);
                        pt.mark(kPfQsa, cs);
                    }
                    if (fused_i4r) {
                        strata::kernels::QkNormRopeFwhtKvI4r f3;
                        if (!kva_state_only) {
                            f3.q_in = m.Qf; f3.q_out = m.q; f3.q_in_head_stride = 512;
                            f3.q_norm = (const float*) wqn->data;
                        }
                        f3.k_in = m.Kc; f3.v_in = m.Vc; f3.k_norm = (const float*) wkn->data;
                        f3.eps = EPS; f3.n_rot = 64; f3.rope = strata::kernels::rope_scaling();
                        f3.pos0 = p0; f3.n_tok = T;
                        f3.k_i4r = st.k_i4r; f3.v_i4r = st.v_i4r; f3.i4r_bits = st.kv_i4r;
                        f3.k_sink = st.k_sink; f3.v_sink = st.v_sink;
                        f3.page_table = st.page_table;
                        f3.host = (!host_by_dma && st.host.present()) ? &st.host : nullptr;
                        f3.stage = staged_read ? kv_plane : nullptr;
                        strata::kernels::qk_norm_rope_fwht_kv_i4r(f3, s, m.cs);
                    } else if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                        // streamed: each half writes its part of the host copy and of the staging pool
                        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                           sk = strata::kernels::kv_hybrid_k_half(*kv_plane),
                                                           sv = strata::kernels::kv_hybrid_v_half(*kv_plane);
                        const bool mirror = st.host.present() && !host_by_dma;
                        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                  st.k_q, st.k_q, st.k_scale, st.k_scale, m.cs, mirror ? &hk : nullptr,
                                  staged_read ? &sk : nullptr);
                        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, m.cs,
                                                      mirror ? &hv : nullptr, staged_read ? &sv : nullptr);
                    } else {
                        if (st.kv_i4r != 0) {
                            strata::kernels::fwht_i4r(m.Kc, T * 2, (int) s.head_dim, false, m.cs);
                            strata::kernels::fwht_i4r(m.Vc, T * 2, (int) s.head_dim, false, m.cs);
                        } else if (st.kv_rot) {   // rotated K and V (kv_q4.hpp), the queries below too, the output back
                            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, m.cs);
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, m.cs);
                        }
                        if (st.kv_i4r != 0)
                            strata::kernels::kv_append_i4r_prompt(st.k_i4r, st.v_i4r, st.kv_i4r, st.page_table, p0, T,
                                                                  m.Kc, m.Vc, s, m.cs,
                                                                  host_by_dma ? nullptr : &st.host,
                                                                  staged_read ? kv_plane : nullptr, st.k_sink,
                                                                  st.v_sink);
                        else if (st.kv_q4)
                            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, m.cs,
                                                          host_by_dma ? nullptr : &st.host,
                                                          staged_read ? kv_plane : nullptr);
                        else
                            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs,
                                      host_by_dma ? nullptr : &st.host, staged_read ? kv_plane : nullptr);
                    }
                    if (host_by_dma)
                        strata::kernels::kv_unstage_to_host(
                            staged_read ? pools_of(*kv_plane, m.ident_table) : core::qsa_attn_pools(st), st.host,
                            core::qsa_kv_format(st), p0 / s.page_size, (p0 + T + s.page_size - 1) / s.page_size, s,
                            m.cs);
                    if (st.kv_mode == 2 && st.host.present() && st.n_slots > 0 &&
                        (p0 + T - 1) / s.page_size - p0 / s.page_size >= st.n_slots) {
                        const int64_t b1 = (p0 + T + s.page_size - 1) / s.page_size;
                        const int64_t b0 = std::max<int64_t>(0, b1 - st.n_slots);
                        strata::kernels::kv_ring_restore(core::qsa_attn_pools(st), st.host, core::qsa_kv_format(st), b0,
                                                         b1, st.n_slots, s, m.cs);
                    }
                    if (!kva_state_only) {   // KVA: a state-only layer has no queries
                        if (!fused_i4r) {
                            if (qf_is_bf16) {
                                strata::kernels::rms_norm_rope_heads_bf16(
                                    reinterpret_cast<const uint16_t*>(m.Qf), NH * 512, 512, (const float*) wqn->data,
                                    m.q, QDIM, T, NH, 256, 64, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                            } else if (!prefill_fp32_ref_enabled() && QDIM == NH * 256) {
                                strata::kernels::rms_norm_rope_heads(m.Qf, NH * 512, 512, (const float*) wqn->data, m.q,
                                                                     QDIM, T, NH, 256, 64, EPS, p0,
                                                                     strata::kernels::rope_scaling(), m.cs);
                            } else {
                                split_q(m.Qf, m.q, T, m.cs, NH);
                                kernels::rms_norm_rows(m.q, (const float*) wqn->data, 1, m.q, nullptr, 256,
                                                       (int) (T * NH), EPS, m.cs);
                                rope(m.q, T, NH, 256, QDIM, p0, strata::kernels::rope_scaling(), m.cs);
                            }
                            if (st.kv_i4r != 0) strata::kernels::fwht_i4r(m.q, T * NH, (int) s.head_dim, false, m.cs);
                            else if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * NH, m.cs);
                        }
                        if (!prefill_fp32_ref_enabled()) {
                            strata::kernels::rms_norm_rope_heads(
                                iqk_fused ? m.bo : m.q_idx, iqk_fused ? 640 : 512, 128, (const float*) wiqn->data,
                                m.q_idx, 512, T, 4, 128, 64, EPS, p0, strata::kernels::rope_scaling(), m.cs);
                        } else {
                            kernels::rms_norm_rows(m.q_idx, (const float*) wiqn->data, 1, m.q_idx, nullptr, 128,
                                                   (int) (T * 4), EPS, m.cs);
                            rope(m.q_idx, T, 4, 128, 512, p0, strata::kernels::rope_scaling(), m.cs);
                        }
                    }
                    // the indexer appends, token by token; then scores + selection for many queries at once:
                    // a query reads completed blocks (final once completed) and `dead` for its own tail block
                    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                            st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s};
                    pt.mark(kPfQsaIdx, cs);
                    // C-2: the chunk's appends in three launches instead of one per token (the same end state:
                    // the queries below read it only after the whole chunk is appended)
                    try {
                        strata::kernels::native_qsa_indexer_append_batch(
                            iqk_fused ? (m.bo + 512) : m.idx_raw, T, p0, 0, (const float*) wikn->data, EPS, ib, s,
                            st.max_cells, strata::kernels::rope_scaling(), m.cs, nullptr, false, iqk_fused ? 640 : 0);
                        if (st.twindex != nullptr && st.twindex_layer >= 0)
                            st.twindex->compress_prompt_chunk(st.twindex_layer, p0, T, m.cs);
                    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                    // KVA: the KV pages and the indexer's keys/pool are complete for this chunk.  Nothing that reads
                    // them (query side, selection, attention, output projection, the MoE half) has a consumer left, so
                    // the layer ends here.
                    if (kva_state_only) {
                        ++qsa_index;
                        if (stream_all) {   // the stream holds no entry of this layer: what came before is given back
                            consumed = std::max(consumed, seq_start[sidx + 1]);
                            give_back(consumed);
                        }
                        break;
                    }
                    pt.mark(kPfQsaSel, cs);
                    const bool use_tw = st.twindex != nullptr && st.twindex_layer >= 0;
                    const int64_t chunk_active = std::min<int64_t>(
                        (int64_t) m.steps_host[(size_t) ((T - 1) * strata::kernels::kStepCount +
                                                         strata::kernels::kStepNBid)] + 1,
                        m.max_blocks);
                    const float* tw_pooled =
                        use_tw ? tw_stage.stage(st.idx_pooled, chunk_active,
                                                std::min<int64_t>((pos0 + n) / 4 + 1, m.max_blocks), m.cs)
                               : nullptr;
                    const float* score_pooled = use_tw ? tw_pooled : st.idx_pooled;
                    const size_t sel_cap_bytes = (size_t) m.sel_batch * (size_t) m.max_blocks * sizeof(float);
                    int64_t pooled_bf_ready = 0;
                    for (int64_t t0 = 0; t0 < T; ) {
                        int64_t nb = std::min(m.sel_batch, T - t0);
                        if (!(use_tw && score_pooled == nullptr) && m.max_blocks > 0 && T - t0 > m.sel_batch) {
                            const int64_t a0 = std::min<int64_t>(
                                (int64_t) m.steps_host[(size_t) (t0 * strata::kernels::kStepCount +
                                                                 strata::kernels::kStepNBid)] + 1,
                                m.max_blocks);
                            const int64_t ld_est = std::min<int64_t>(m.max_blocks, ((a0 + 512 + 63) / 64) * 64);
                            const int64_t fit_q =
                                ld_est > 0 ? ((int64_t) (sel_cap_bytes / ((size_t) ld_est * sizeof(uint16_t))) &
                                              ~int64_t{31})
                                           : m.sel_batch;
                            const int64_t want =
                                std::min<int64_t>({T - t0, int64_t{2048}, std::max<int64_t>(m.sel_batch, fit_q)});
                            const int64_t a_hi = std::min<int64_t>(
                                (int64_t) m.steps_host[(size_t) ((t0 + want - 1) * strata::kernels::kStepCount +
                                                                 strata::kernels::kStepNBid)] + 1,
                                m.max_blocks);
                            const int64_t ld_hi = std::min<int64_t>(m.max_blocks, ((a_hi + 63) / 64) * 64);
                            const int64_t exact_fit =
                                ld_hi > 0 ? ((int64_t) (sel_cap_bytes / ((size_t) ld_hi * sizeof(uint16_t))) &
                                             ~int64_t{31})
                                          : m.sel_batch;
                            nb = std::min<int64_t>(want, std::max<int64_t>(m.sel_batch, exact_fit));
                        }
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        if (use_tw && score_pooled == nullptr) {
                            st.twindex->select_const_steps(st.twindex_layer, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                           m.cap, s, m.sel_ids + t0 * m.cap, m.cs, active);
                        } else {
                            strata::kernels::qsa_select_prefill(score_pooled, st.idx_dead, m.q_idx + t0 * 512, steps0, nb,
                                                                m.max_blocks, active, m.cap, s, m.sel_scores,
                                                                m.sel_ids + t0 * m.cap, m.cs, pooled_bf_ready,
                                                                sel_cap_bytes);
                            pooled_bf_ready = active;
                        }
                        t0 += nb;
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (static const bool ovl = strata::env_get("SEL_OVERLAP") != nullptr; ovl && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        strata::gpu::copy_async(ids.data(), m.sel_ids, ids.size() * 4, m.cs);
                        strata::gpu::stream_sync(m.cs);
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "xestrata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (static const bool f16chk = strata::env_get("IDX_FP16_CHECK") != nullptr; f16chk) {
                        static float *pooled16 = nullptr, *dead16 = nullptr;
                        static int32_t* ids16 = nullptr;
                        static double shared = 0, cells = 0;
                        static long long queries = 0, same = 0, sel_queries = 0;
                        const int64_t rows = st.idx_pooled_rows;
                        if (pooled16 == nullptr &&
                            (!strata::gpu::alloc_device((void**) &pooled16, (size_t) rows * s.idx_dim * 4) ||
                             !strata::gpu::alloc_device((void**) &dead16, (size_t) s.idx_dim * 4) ||
                             !strata::gpu::alloc_device((void**) &ids16, (size_t) (m.T * m.cap) * 4))) {
                            err = "XESTRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = std::min(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * 512, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        strata::gpu::copy_async(a.data(), m.sel_ids, a.size() * 4, m.cs);
                        strata::gpu::copy_async(b.data(), ids16, b.size() * 4, m.cs);
                        strata::gpu::stream_sync(m.cs);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "xestrata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa slot, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question)
                    if (static const char* dump = strata::env_get("QSA_DUMP"); dump != nullptr) {
                        static const long long last = strata::env_get("QSA_DUMP_LAST")
                                                          ? std::strtoll(strata::env_get("QSA_DUMP_LAST"), nullptr, 10) : 4096;
                        if (p0 + T > pos0 + n - last) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            strata::gpu::copy_async(h.data(), m.sel_ids, h.size() * 4, m.cs);
                            strata::gpu::stream_sync(m.cs);
                            if (std::FILE* f = std::fopen(dump, "ab")) {
                                const int32_t hdr[4] = {(int32_t) qi, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                                std::fwrite(hdr, 4, 4, f);
                                std::fwrite(h.data(), 4, h.size(), f);
                                std::fclose(f);
                            }
                        }
                    }
                    strata::kernels::QsaAttnPools pools = staged_read ? pools_of(*kv_plane, m.ident_table)
                                                                      : core::qsa_attn_pools(st);
                    if (staged_read) {
                        pools.k_sink = st.k_sink;
                        pools.v_sink = st.v_sink;
                    } else if (kv_resident_covers) {
                        // Cells [0, p0 + T) all reside in VRAM at identity page slots: keep sparse_host off
                        // so prompt attention and i4r unpack use the direct VRAM fast path.
                        pools.sparse_host = false;
                        pools.host = {};
                    }
                    if (core::twindex_capture_enabled()) {
                        core::twindex_capture_queries(qi, p0, T, m.q_idx, m.q, m.sel_ids, m.steps_dev, m.cap,
                                                      pools, s, m.cs);
                    }
                    pt.mark(kPfQsaAttn, cs);
                    const bool wo_v2 = (wo->iq != nullptr && wo->iq->form.is_mix_v2());
                    const bool wo_iqr_fuse =
                        !prefill_fp32_ref_enabled() && !has_qsa_l && !st.kv_rot && !st.kv_hybrid &&
                        wo->iq != nullptr && wo->iq->cols == QDIM &&
                        ((wo->iq->form.kind == strata::kernels::iqr::Kind::TrellisMad && wo->iq->form.bits >= 2 &&
                          wo->iq->form.bits <= 7) ||
                         wo->iq->form.kind == strata::kernels::iqr::Kind::SignedI8 ||
                         (wo_v2 && (wo->iq->form.kind == strata::kernels::iqr::Kind::TrellisLut ||
                                    wo->iq->form.kind == strata::kernels::iqr::Kind::TrellisMadG))) &&
                        (wo_v2 ? (wo->iq->form.fwht_block == 0 || wo->iq->form.fwht_block == 128 ||
                                  wo->iq->form.fwht_block == 256)
                               : (!wo->iq->form.has_256_group() && T_gemm >= 2 &&
                                  strata::kernels::iqr::mma_usable(m.cs)));
                    int8_t* wo_xq = nullptr;
                    float* wo_xs = nullptr;
                    if (wo_iqr_fuse && m.gemm.scratch() != nullptr) {
                        const size_t scr_b = static_cast<size_t>(m.gemm.scratch_elems()) * sizeof(uint16_t);
                        const size_t xq_b =
                            strata::kernels::iqr::align256(static_cast<size_t>(T_gemm) * static_cast<size_t>(QDIM));
                        const size_t xs_b = strata::kernels::iqr::align256(
                            static_cast<size_t>(T_gemm) * static_cast<size_t>(QDIM / strata::kernels::iqr::kBlockK) *
                            sizeof(float));
                        if (xq_b + xs_b <= scr_b) {
                            auto* sb = reinterpret_cast<uint8_t*>(m.gemm.scratch());
                            wo_xq = reinterpret_cast<int8_t*>(sb);
                            wo_xs = reinterpret_cast<float*>(sb + xq_b);
                        }
                    }
                    bool epi_applied = false;
                    strata::kernels::QsaAttnEpilogue epi{};
                    const strata::kernels::QsaAttnEpilogue* epi_ptr = nullptr;
                    if (!prefill_fp32_ref_enabled() && !st.kv_rot && !st.kv_hybrid && QDIM == NH * 256) {
                        epi.q_gate = m.Qf;
                        epi.gate_bf16 = qf_is_bf16;
                        epi.i4r_inv = (pools.k_i4r != nullptr);
                        if (wo_xq != nullptr && wo_xs != nullptr) {
                            epi.out_xq = wo_xq;
                            epi.out_xs = wo_xs;
                            if (wo_v2) {
                                const int fb = wo->iq->form.fwht_block;
                                epi.rotated = (fb == 128);
                                epi.rot256 = (fb == 256);
                                epi.xform_smooth_inv = (fb > 0) ? wo->iq->xform_smooth_inv : nullptr;
                                epi.xform_sign = (fb > 0) ? wo->iq->xform_sign : nullptr;
                                epi.act_scale = (fb > 0) ? (1.0f / std::sqrt(static_cast<float>(fb))) : 1.0f;
                                epi.zero_empty_scale = true;
                            } else {
                                epi.rotated = wo->iq->form.rotated;
                            }
                        } else {
                            epi.out_f16 = m.attn_h;
                        }
                        epi.applied = &epi_applied;
                        epi_ptr = &epi;
                    }
                    const int64_t i4r_phys_pages =
                        (pools.k_i4r != nullptr)
                            ? (staged_read ? ((p0 + T + s.page_size - 1) / s.page_size)
                                           : ((st.kv_mode == 0 || kv_resident_covers)
                                                  ? std::min<int64_t>(st.n_slots, (p0 + T + s.page_size - 1) / s.page_size)
                                                  : st.n_slots))
                            : 0;
                    qsa_attention(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                  m.attn_union_scratch ? m.attn_union_scratch : m.attn_scratch, m.attn, T, m.attn_batch,
                                  st.kv_rot || st.kv_hybrid, m.cs, m.attn_union_scratch_bytes, epi_ptr, i4r_phys_pages);
                    pt.mark(kPfQsa, cs);
                    m.gemm.invalidate_iqr_cache();
                    if (epi_applied && epi.out_xq != nullptr) {
                        if (T_gemm > T) {
                            const size_t pad_xs =
                                static_cast<size_t>(T_gemm - T) *
                                static_cast<size_t>(QDIM / strata::kernels::iqr::kBlockK) * sizeof(float);
                            strata::gpu::memset_async(
                                wo_xs + static_cast<size_t>(T) * static_cast<size_t>(QDIM / strata::kernels::iqr::kBlockK),
                                0, pad_xs, m.cs);
                        }
                        if (allow_bo_bf16) {
                            strata::kernels::iqr::gemm_bf16(*wo->iq, wo_xq, wo_xs, static_cast<int>(T_gemm),
                                                            reinterpret_cast<uint16_t*>(m.bo), N, m.cs);
                            bo_is_bf16 = true;
                        } else {
                            strata::kernels::iqr::gemm(*wo->iq, wo_xq, wo_xs, static_cast<int>(T_gemm), m.bo, N, m.cs);
                        }
                    } else {
                        if (!epi_applied) {
                            kernels::native_qsa_gate_apply(m.attn, m.Qf, nullptr, (int) (T * NH), 256, m.cs, m.attn_h,
                                                           qf_is_bf16);
                        }
                        if (allow_bo_bf16 && !has_qsa_l &&
                            native_proj_bf16(m.gemm, wo, m.attn_h, reinterpret_cast<uint16_t*>(m.bo), T_gemm)) {
                            bo_is_bf16 = true;
                        } else if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T_gemm, v.name("attn_output.weight"), err)) {
                            return false;
                        }
                    }
                    if (has_qsa_l) strata::kernels::flash_loop::lora_add_f16(m.attn_h, (int) QDIM, m.bo, (int) N,
                                                                              pass, l, strata::kernels::flash_loop::Target::QsaO, (int) T, m.cs);
                    ++qsa_index;
                } else {
                    // ======================= MoE =======================
                    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                                          *wsu = need(v, "ffn_up_shexp.weight", err),
                                          *wsd = need(v, "ffn_down_shexp.weight", err);
                    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                    pt.mark(kPfRouter, cs);
                    const bool has_gate_l = loop_on && la.has_lora(pass, l, strata::kernels::flash_loop::Target::MoeGate);
                    const bool has_sh_l = loop_on && la.has_sh_lora(pass, l);
                    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T_gemm, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                    if (has_gate_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.logits, (int) m.g->n_expert,
                                                                           pass, l, strata::kernels::flash_loop::Target::MoeGate, (int) T, m.cs);
                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs, (int) K);
                    // Run shared-expert scalar gate before iqr_pair so CUDA/HIP bf16_through_f16 never overwrites
                    // moe_pre_xq cached inside m.gemm.scratch().
                    if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T_gemm, 1, N);
                    if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T_gemm, 1, N, 0, true);
                    // the shared expert and its scalar gate
                    auto can_defer_combine = [&]() -> bool {
                        static const bool dbg_nan_env = strata::env_get("DBG_NAN") != nullptr;
                        const bool next_exists_e = (sidx + 1 < loop_plan.size());
                        const int64_t nl_e = next_exists_e ? loop_plan[sidx + 1].layer : LE;
                        const bool loop_mat_e = loop_on && stp.materialize_after;
                        const bool has_mlp_lora_e =
                            loop_on && la.dual_coda && la.has_lora(pass, l, strata::kernels::flash_loop::Target::Mlp);
                        const bool steered_e = strata::kernels::cvec().covers(l);
                        return expert_stream_overlap_enabled() && hc_fuse && m.xn16_disjoint && !dbg_nan_env &&
                               !steered_e && !loop_mat_e && !has_mlp_lora_e && !strata::kernels::cvec().covers_block_out(l) &&
                               next_exists_e && !(nl_e == 1 && ple_on) && K >= 1 && K <= 15;
                    };
                    const bool defer_mix_now =
                        m.mix_moe != nullptr && can_defer_combine() &&
                        m.mix_moe->can_defer_chunk(l, T, K, m.mix_moe_scratch_bytes);
                    const int8_t* moe_pre_xq = nullptr;
                    const float* moe_pre_xs = nullptr;
                    bool moe_pre_rot = false, moe_pre_g256 = false, moe_pre_v2 = false;
                    int moe_pre_fwht = 0;
                    uint64_t moe_pre_xform = 0;
                    bool shexp_fused_done = false;
                    if (!has_sh_l && !prefill_fp32_ref_enabled() && wsg->iq != nullptr && wsu->iq != nullptr &&
                        wsd->iq != nullptr && (FF % strata::kernels::iqr::kBlockK) == 0) {
                        if (m.gemm.iqr_pair(m.mixed_h, *wsg->iq, *wsu->iq, m.sgate, FF, 0, m.sup, FF, 0, T_gemm)) {
                            swiglu_pair(m.sgate, m.sup, m.sh_h, T_gemm, m.cs, FF);
                            const bool v2_sh = wsg->iq->form.is_mix_v2();
                            const bool r_sh = wsg->iq->form.rotated;
                            const bool g2_sh = !v2_sh && wsg->iq->form.has_256_group();
                            const bool d_v2 = wsd->iq->form.is_mix_v2();
                            const bool d_g256 = !d_v2 && wsd->iq->form.has_256_group();
                            const bool d_mma =
                                ((wsd->iq->form.kind == strata::kernels::iqr::Kind::TrellisMad &&
                                  wsd->iq->form.bits >= 2 && wsd->iq->form.bits <= 7) ||
                                 wsd->iq->form.kind == strata::kernels::iqr::Kind::SignedI8 ||
                                 (d_v2 && (wsd->iq->form.kind == strata::kernels::iqr::Kind::TrellisLut ||
                                           wsd->iq->form.kind == strata::kernels::iqr::Kind::TrellisMadG))) &&
                                (!d_g256 || (FF % 256) == 0);
                            const size_t scr_bytes = static_cast<size_t>(m.gemm.scratch_elems()) * sizeof(uint16_t);
                            const size_t c_ngrp =
                                static_cast<size_t>(N / (g2_sh ? 256 : strata::kernels::iqr::kBlockK));
                            const size_t c_xq_b =
                                strata::kernels::iqr::align256(static_cast<size_t>(T_gemm) * static_cast<size_t>(N));
                            const size_t c_xs_b =
                                strata::kernels::iqr::align256(static_cast<size_t>(T_gemm) * c_ngrp * sizeof(float));
                            const size_t d_ngrp =
                                static_cast<size_t>(FF / (d_g256 ? 256 : strata::kernels::iqr::kBlockK));
                            const size_t sh_xq_b =
                                strata::kernels::iqr::align256(static_cast<size_t>(T_gemm) * static_cast<size_t>(FF));
                            const size_t sh_xs_b =
                                strata::kernels::iqr::align256(static_cast<size_t>(T_gemm) * d_ngrp * sizeof(float));
                            const int8_t* c_xq = nullptr;
                            const float* c_xs = nullptr;
                            const bool have_cached = m.gemm.iqr_cached_i8(
                                m.mixed_h, T_gemm, N, r_sh, g2_sh, c_xq, c_xs, v2_sh, wsg->iq->form.fwht_block,
                                wsg->iq->form.xform_id);
                            if (d_mma && have_cached && c_xq_b + c_xs_b + sh_xq_b + sh_xs_b <= scr_bytes) {
                                if (m.mix_moe != nullptr) {
                                    moe_pre_xq = c_xq;
                                    moe_pre_xs = c_xs;
                                    moe_pre_rot = r_sh;
                                    moe_pre_g256 = g2_sh;
                                    moe_pre_v2 = v2_sh;
                                    moe_pre_fwht = wsg->iq->form.fwht_block;
                                    moe_pre_xform = wsg->iq->form.xform_id;
                                }
                                auto* sh_base = reinterpret_cast<uint8_t*>(m.gemm.scratch()) + c_xq_b + c_xs_b;
                                auto* sh_xq = reinterpret_cast<int8_t*>(sh_base);
                                auto* sh_xs = reinterpret_cast<float*>(sh_base + sh_xq_b);
                                if (d_v2) {
                                    strata::kernels::iqr::had_quant_act_v2_i8_f16(
                                        m.sh_h, FF, static_cast<int>(T_gemm), static_cast<int>(FF),
                                        wsd->iq->form.fwht_block, wsd->iq->xform_smooth_inv, wsd->iq->xform_sign, sh_xq,
                                        sh_xs, m.cs);
                                } else {
                                    const auto sm_d = d_g256 ? strata::kernels::iqr::ActScaleMode::Group256
                                                             : strata::kernels::iqr::ActScaleMode::Group128;
                                    strata::kernels::iqr::had_quant_act_i8_f16(
                                        m.sh_h, FF, static_cast<int>(T_gemm), static_cast<int>(FF), sh_xq, sh_xs, sm_d,
                                        m.cs, wsd->iq->form.rotated);
                                }
                                if (defer_mix_now) {
                                    strata::kernels::iqr::gemm_bf16(*wsd->iq, sh_xq, sh_xs, static_cast<int>(T_gemm),
                                                                    reinterpret_cast<uint16_t*>(m.shared), N, m.cs);
                                    shared_is_bf16 = true;
                                } else {
                                    strata::kernels::iqr::gemm(*wsd->iq, sh_xq, sh_xs, static_cast<int>(T_gemm),
                                                               m.shared, N, m.cs);
                                    shared_is_bf16 = false;
                                }
                                shexp_fused_done = true;
                            } else {
                                if (have_cached && m.mix_moe != nullptr && m.mix_moe_scratch != nullptr) {
                                    const size_t xq_t =
                                        strata::kernels::iqr::align256(static_cast<size_t>(T) * static_cast<size_t>(N));
                                    const size_t xs_t = strata::kernels::iqr::align256(static_cast<size_t>(T) * c_ngrp *
                                                                                       sizeof(float));
                                    if (xq_t + xs_t <= m.mix_moe_scratch_bytes) {
                                        auto* dst_xq = static_cast<int8_t*>(m.mix_moe_scratch);
                                        auto* dst_xs =
                                            reinterpret_cast<float*>(static_cast<uint8_t*>(m.mix_moe_scratch) + xq_t);
                                        if (strata::gpu::copy_async(dst_xq, c_xq,
                                                                    static_cast<size_t>(T) * static_cast<size_t>(N),
                                                                    m.cs) &&
                                            strata::gpu::copy_async(dst_xs, c_xs,
                                                                    static_cast<size_t>(T) * c_ngrp * sizeof(float),
                                                                    m.cs)) {
                                            moe_pre_xq = dst_xq;
                                            moe_pre_xs = dst_xs;
                                            moe_pre_rot = r_sh;
                                            moe_pre_g256 = g2_sh;
                                            moe_pre_v2 = v2_sh;
                                            moe_pre_fwht = wsg->iq->form.fwht_block;
                                            moe_pre_xform = wsg->iq->form.xform_id;
                                        }
                                    }
                                }
                                m.gemm.invalidate_iqr_cache();
                                shared_is_bf16 =
                                    defer_mix_now &&
                                    native_proj_bf16(m.gemm, wsd, m.sh_h, reinterpret_cast<uint16_t*>(m.shared), T_gemm);
                                if (!shared_is_bf16 &&
                                    !native_proj(m.gemm, wsd, m.sh_h, m.shared, T_gemm, v.name("ffn_down_shexp.weight"),
                                                 err))
                                    return false;
                                shexp_fused_done = true;
                            }
                        }
                    }
                    if (!shexp_fused_done) {
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T_gemm, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (has_sh_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.sgate, (int) FF, pass, l,
                                                                             strata::kernels::flash_loop::Target::ShGate, (int) T, m.cs);
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T_gemm, v.name("ffn_up_shexp.weight"), err)) return false;
                        if (has_sh_l) strata::kernels::flash_loop::lora_add(m.mixed, (int) N, m.sup, (int) FF, pass, l,
                                                                             strata::kernels::flash_loop::Target::ShUp, (int) T, m.cs);
                        if (m.mix_moe != nullptr && m.mix_moe_scratch != nullptr && wsg->iq != nullptr) {
                            const bool v2_sh = wsg->iq->form.is_mix_v2();
                            const bool r_sh = wsg->iq->form.rotated;
                            const bool g2_sh = !v2_sh &&
                                               (wsg->iq->form.scale == strata::kernels::iqr::ScaleKind::U8Group256RowBf16);
                            const int8_t* c_xq = nullptr;
                            const float* c_xs = nullptr;
                            if (m.gemm.iqr_cached_i8(m.mixed_h, T_gemm, N, r_sh, g2_sh, c_xq, c_xs, v2_sh,
                                                     wsg->iq->form.fwht_block, wsg->iq->form.xform_id)) {
                                const size_t xq_b = (static_cast<size_t>(T) * static_cast<size_t>(N) + 255u) & ~size_t{255u};
                                const size_t ngrp = static_cast<size_t>(N / (g2_sh ? 256 : strata::kernels::iqr::kBlockK));
                                const size_t xs_b = (static_cast<size_t>(T) * ngrp * sizeof(float) + 255u) & ~size_t{255u};
                                if (xq_b + xs_b <= m.mix_moe_scratch_bytes) {
                                    auto* dst_xq = static_cast<int8_t*>(m.mix_moe_scratch);
                                    auto* dst_xs = reinterpret_cast<float*>(static_cast<uint8_t*>(m.mix_moe_scratch) + xq_b);
                                    if (strata::gpu::copy_async(dst_xq, c_xq, static_cast<size_t>(T) * static_cast<size_t>(N),
                                                                m.cs) &&
                                        strata::gpu::copy_async(dst_xs, c_xs, static_cast<size_t>(T) * ngrp * sizeof(float),
                                                                m.cs)) {
                                        moe_pre_xq = dst_xq;
                                        moe_pre_xs = dst_xs;
                                        moe_pre_rot = r_sh;
                                        moe_pre_g256 = g2_sh;
                                        moe_pre_v2 = v2_sh;
                                        moe_pre_fwht = wsg->iq->form.fwht_block;
                                        moe_pre_xform = wsg->iq->form.xform_id;
                                    }
                                }
                            }
                        }
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, FF);
                        m.gemm.invalidate_iqr_cache();
                        shared_is_bf16 =
                            defer_mix_now && !has_sh_l && !prefill_fp32_ref_enabled() &&
                            native_proj_bf16(m.gemm, wsd, m.sh_h, reinterpret_cast<uint16_t*>(m.shared), T_gemm);
                        if (!shared_is_bf16) {
                            if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T_gemm, v.name("ffn_down_shexp.weight"), err))
                                return false;
                        }
                        if (has_sh_l) strata::kernels::flash_loop::lora_add_f16(m.sh_h, (int) FF, m.shared, (int) N, pass, l,
                                                                                 strata::kernels::flash_loop::Target::ShDown, (int) T, m.cs);
                    }
                    // group the (token, k) pairs by expert (E1 GPU grouping when enabled, else host grouping)
                    pt.mark(kPfHostGroup, cs);
                    const auto t_route = Clock::now();
                    const strata::kernels::cpu::ExpertLayout& lay_c = strata::kernels::cpu::expert_layout();
                    const int64_t n_exp = m.g->n_expert;
                    const bool gpu_group_on = strata::kernels::moe_route_gpu_enabled();
                    bool layer_all_res = (!stream_all || seq_start[sidx] == seq_start[sidx + 1]) &&
                                         !m.latent_ && !helper_ && m.host_res != nullptr && m.cache != nullptr;
                    if (layer_all_res) {
                        for (int64_t e = 0; e < n_exp; ++e) {
                            if (m.host_res[(size_t) l * (size_t) n_exp + (size_t) e] < 0) {
                                layer_all_res = false;
                                break;
                            }
                        }
                    }
                    const bool all_res_mmq_ok =
                        gpu_group_on && layer_all_res && lay_c.native && !lay_c.mixed() && !lay_c.fmt.empty() &&
                        mmq_plan().any && mmq_plan().layer[(size_t) l] && mmq_tab_on() && m.tab_dev != nullptr &&
                        mmq_group_rows_cap((size_t) T) >= T * K && !m.cpu_pend && !m.pend_wall &&
                        lay_c.fmt[(size_t) l].tail_off == 0 && !lay_c.fmt[(size_t) l].had_gu &&
                        !lay_c.fmt[(size_t) l].had_d && !strata::kernels::cpu::native_mixed_gu(lay_c.fmt[(size_t) l]) &&
                        strata::env_get("DBG_NAN") == nullptr &&
                        (mmq_plan().int8_below == INT64_MAX ||
                         T * K < mmq_plan().int8_below * std::min<int64_t>(n_exp, std::max<int64_t>(T * K, 1)));
                    const bool all_res_f16_ok =
                        !all_res_mmq_ok && gpu_group_on && layer_all_res && lay_c.native && !lay_c.mixed() &&
                        !lay_c.fmt.empty() && !m.cpu_pend && !m.pend_wall &&
                        strata::kernels::has_form(strata::kernels::MatrixForm::f16_grouped) &&
                        !prefill_fp32_ref_enabled() && !Gemm::llm_fp8(m.cs, false) &&
                        m.Xs != nullptr && m.Hh != nullptr && m.dq_gu != nullptr && m.dq_d != nullptr &&
                        lay_c.fmt[(size_t) l].tail_off == 0 && !lay_c.fmt[(size_t) l].had_gu &&
                        !lay_c.fmt[(size_t) l].had_d && !strata::kernels::cpu::native_mixed_gu(lay_c.fmt[(size_t) l]) &&
                        lay_c.fmt[(size_t) l].has_gate && lay_c.fmt[(size_t) l].n_embd % 256 == 0 &&
                        strata::env_get("DBG_NAN") == nullptr &&
                        strata::kernels::xmx_gemm_ok(m.Xs, m.dq_gu, m.GU, FF2, N, FF2) &&
                        strata::kernels::xmx_gemm_ok(m.Hh, m.dq_d, m.Dm, N, FF, N) &&
                        (GU_ELEMS * 2) % 64 == 0 && (D_ELEMS * 2) % 64 == 0;
                    // MIX1 heterogeneous-form MoE path: GPU multi-form buckets + optional PCIe-streamed CPU overflow.
                    if (m.mix_moe != nullptr) {
                        const bool defer_mix = can_defer_combine();
                        if (!m.mix_moe->run_moe(l, m.mixed, m.ids, m.w, T, K, m.bo, m.shared, m.sg, m.cs, err,
                                                core::MixExecMode::Prefill, m.mix_moe_scratch, m.mix_moe_scratch_bytes,
                                                moe_pre_xq, moe_pre_xs, moe_pre_rot, moe_pre_g256,
                                                defer_mix ? &mix_deferred : nullptr, false, moe_pre_v2, moe_pre_fwht,
                                                moe_pre_xform))
                            return false;
                        if (mix_deferred.dm_bf16 != nullptr) combine_deferred = true;
                        m.gemm.invalidate_iqr_cache();
                    } else if (all_res_mmq_ok && m.ensure_gpu_grp_bufs(n_exp) && m.ensure_gpu_res_wtab(m.g->n_layers, n_exp) &&
                        mmq::run_map_reserve(std::min<int64_t>(T * K, n_exp) + (T * K) / 16 + 1, m.cs)) {
                        const auto& f = lay_c.fmt[(size_t) l];
                        const int64_t nr = T * K;
                        const int64_t ew = f.n_embd;
                        const int mmq_gt = f.gu_type, mmq_dt = f.d_type;
                        strata::kernels::moe_route_lists(m.ids, nullptr, T, K, n_exp, m.bounds_dev, m.src_dev, nullptr,
                                                         m.gpu_grp_cur_dev, m.cs, m.slot_dev, nullptr,
                                                         m.gpu_routed_acc_dev + l * n_exp);
                        m.gpu_routed_acc_dirty = true;
                        pt.mark(kPfGather, cs);
                        mmq::quantize_scatter(m.mixed, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs, 0);
                        pt.mark(kPfGemmGU, cs);
                        const uint8_t* const* layer_wtab = m.gpu_res_wtab_dev + l * n_exp;
                        mmq::Product gu;
                        gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = ew; gu.n = (int) n_exp; gu.xq = m.Xq;
                        gu.bounds = m.bounds_dev; gu.ids = m.ids_identity; gu.total_rows = nr; gu.max_rows = 0;
                        gu.rows = nr; gu.dst = m.GU; gu.ld_dst = FF2; gu.wtab = layer_wtab; gu.woff = 0;
                        const bool fused = m.mmq_ctx->run_swiglu(gu, m.Hq, mmq_dt, nr, 0, false, m.cs);
                        if (!fused) {
                            m.mmq_ctx->run(gu, m.cs);
                            mmq::swiglu(m.GU, m.H, nr, FF, false, m.cs, false);
                            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs, 0);
                        }
                        pt.mark(kPfGemmD, cs);
                        mmq::Product dn;
                        dn.type = mmq_dt; dn.w_rows = ew; dn.w_cols = FF; dn.n = (int) n_exp; dn.xq = m.Hq;
                        dn.bounds = m.bounds_dev; dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = 0;
                        dn.rows = nr; dn.dst = m.Dm; dn.ld_dst = ew; dn.wtab = layer_wtab; dn.woff = f.down_off;
                        m.mmq_ctx->run(dn, m.cs);
                        stats_.experts_resident += n_exp;
                        if (can_defer_combine()) {
                            combine_deferred = true;
                        } else {
                            pt.mark(kPfCombine, cs);
                            moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
                        }
                    } else if (all_res_f16_ok && m.ensure_gpu_grp_bufs(n_exp) &&
                               m.ensure_gpu_res_wtab(m.g->n_layers, n_exp)) {
                        // E1 Fast Path 1b: All experts of layer l are resident on the FP16 path -> pure GPU grouping +
                        // batched FP16 dequant + compact tile-map grouped GEMM with ZERO per-layer host sync.
                        const auto& f = lay_c.fmt[(size_t) l];
                        const int64_t nr = T * K;
                        const int64_t avg_rows = std::max<int64_t>(1, (nr + n_exp - 1) / n_exp);
                        const int G = std::min<int>(g_expert_group, strata::kernels::kIqDequantBatchMax);
                        const uint8_t* const* layer_wtab = m.gpu_res_wtab_dev + l * n_exp;
                        strata::kernels::moe_route_lists(m.ids, nullptr, T, K, n_exp, m.bounds_dev, m.src_dev, nullptr,
                                                         m.gpu_grp_cur_dev, m.cs, m.slot_dev, nullptr,
                                                         m.gpu_routed_acc_dev + l * n_exp);
                        m.gpu_routed_acc_dirty = true;
                        pt.mark(kPfGather, cs);
                        gather_rows16(m.mixed_h, m.src_dev, m.Xs, nr, N, m.cs);
                        if (pt.coarse) pt.mark(kPfDequant, cs);
                        for (int64_t e0 = 0; e0 < n_exp; e0 += G) {
                            const int g = (int) std::min<int64_t>(G, n_exp - e0);
                            if (!pt.coarse) pt.mark(kPfDequant, cs);
                            strata::kernels::iq_dequant_experts_f16_batch(
                                f.gu_type, f.d_type, layer_wtab + e0, g, f.up_off, f.down_off, f.n_ff, f.n_embd,
                                m.dq_gu, GU_ELEMS, m.dq_d, D_ELEMS, m.bounds_dev + e0, m.cs);
                            if (!pt.coarse) pt.mark(kPfGemmGU, cs);
                            strata::kernels::xmx_gemm_grouped_indirect(m.Xs, m.dq_gu, GU_ELEMS, m.GU,
                                                                       m.bounds_dev + e0, g, nr, avg_rows, FF2, N,
                                                                       m.cs);
                            swiglu_interleaved_range(m.GU, m.Hh, m.bounds_dev + e0, g, m.cs, FF);
                            if (!pt.coarse) pt.mark(kPfGemmD, cs);
                            strata::kernels::xmx_gemm_grouped_indirect(m.Hh, m.dq_d, D_ELEMS, m.Dm, m.bounds_dev + e0,
                                                                       g, nr, avg_rows, N, FF, m.cs,
                                                                       /*reuse_tiles=*/true);
                        }
                        stats_.experts_resident += n_exp;
                        if (can_defer_combine()) {
                            combine_deferred = true;
                        } else {
                            pt.mark(kPfCombine, cs);
                            moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
                        }
                    } else {
                    // E1 Fast Path 2 (mixed resident/offloaded): GPU histogram transfers only (E+1) ints D2H instead
                    // of T*K, and GPU scatter writes src_dev/slot_dev from E offsets H2D instead of 2*T*K.
                    const bool use_gpu_hist = gpu_group_on && !m.latent_ && m.ensure_gpu_grp_bufs(n_exp);
                    if (use_gpu_hist) {
                        strata::kernels::moe_route_histogram(m.ids, T * K, n_exp, m.gpu_grp_cnt_dev, m.cs,
                                                             /*allow_neg1=*/false);
                        m.gpu_grp_cnt_host.resize((size_t) (n_exp + 1));
                        m.gpu_grp_cnt_host.from_device(m.gpu_grp_cnt_dev, m.cs);
                    } else {
                        m.ids_host.resize((size_t) T * K);
                        m.ids_host.from_device(m.ids, m.cs);
                    }
                    bool cpu_maybe = cpu_pool_ != nullptr && cpu_share_on() && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                     !m.latent_ &&
                                     !g_share_blocked.load(std::memory_order_acquire) &&
                                     lay_c.native && !lay_c.fmt.empty();
                    // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                    // nothing left (upstream 04dbe561, 0.1.41 report: tight RAM, chats failing).  A buffer that cannot be
                    // had ends the share for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0
                    // - instead of failing the request.
                    auto cpu_share_off = [&](const char* what) {
                        m.cpu_dead = true;
                        cpu_maybe = false;
                        std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                             "(RAM is short); the GPU streams every expert\n", what);
                    };
                    bool cpu_arm = true;     // this layer may share (the schedule says so)
                    int cpu_set = -1;        // the wall events' set, -1 when not measured
                    bool cpu_cold = false;   // one-time costs in the window (no reading)
                    const bool tune_3k = strata::core::cpu_share_staged_3k_mode() < 0 &&
                                         strata::core::cpu_share_batched(T, true);
                    if (cpu_maybe && tune_3k) {
                        const int64_t i = m.cpu_layers++;
                        cpu_arm = m.share_3k.next();
                        if (m.cpu_wall[0] == nullptr)
                            for (strata::gpu::Event*& e : m.cpu_wall)
                                if (!strata::gpu::event_create(&e, true)) {
                                    err = "prefill: CPU share events";
                                    return false;
                                }
                        cpu_set = (int) (i & 1);
                        strata::gpu::event_record(m.cpu_wall[(size_t) 2 * cpu_set], m.cs);
                    }
                    if (cpu_maybe && cpu_arm) {   // the MoE input, for the CPU's experts
                        const size_t want = (size_t) T * N;
                        if (m.cpu_x_n < want) {
                            cpu_cold = true;
                            if (m.cpu_x) strata::gpu::free(m.cpu_x);
                            m.cpu_x = nullptr;
                            m.cpu_x_n = 0;
                            if (!strata::gpu::alloc_host(&m.cpu_x, want * sizeof(float))) {
                                m.cpu_x = nullptr;
                                cpu_share_off("the activation buffer");
                            } else {
                                m.cpu_x_n = want;
                            }
                        }
                    }
                    strata::gpu::stream_sync(m.cs);
                    host_route_ms += ms_since(t_route);
                    const auto t_fold = Clock::now();
                    pt.fold();
                    host_fold_ms += ms_since(t_fold);
                    const auto t_group = Clock::now();
                    if (m.cpu_pend) {   // auto: the last CPU-sharing layer's GPU time is final now
                        m.cpu_pend = false;
                        float g_ms = 0;
                        if (strata::gpu::event_elapsed_ms(&g_ms, m.cpu_ev[0], m.cpu_ev[1]))
                            m.cpu_meter.add(m.pend_cpu_ms, m.pend_n_cpu, g_ms, m.pend_n_gpu, m.pend_cpu_capped);
                    }
                    if (cpu_maybe) {   // the rows buffer, once, at its largest for this chunk
                        const size_t cap = (size_t) (strata::core::cpu_share_batched(T, true) ? T * K :
                            std::min<int64_t>(T * K, share_nt() * m.g->n_expert)) * N;
                        if (m.cpu_rows_n < cap) {
                            cpu_cold = true;
                            if (m.cpu_rows) strata::gpu::free(m.cpu_rows);
                            m.cpu_rows = nullptr;
                            m.cpu_rows_n = 0;
                            if (!strata::gpu::alloc_host(&m.cpu_rows, cap * sizeof(float))) {
                                m.cpu_rows = nullptr;
                                cpu_share_off("the rows buffer");
                            } else {
                                m.cpu_rows_n = cap;
                            }
                        }
                    }
                    if (m.pend_wall) {   // the last eligible layer's wall, for the staged share's schedule
                        float w_ms = 0;
                        if (strata::gpu::event_elapsed_ms(&w_ms, m.cpu_wall[(size_t) 2 * m.pend_set], m.cpu_wall[(size_t) 2 * m.pend_set + 1])) {
                            m.share_3k.add(m.pend_wall == 2, m.pend_l, m.pend_wall_n, w_ms, "Qwen3.8");
                        }
                        m.pend_wall = 0;
                    }
                    if (use_gpu_hist) {
                        if (m.gpu_grp_cnt_host[(size_t) n_exp] != 0) {
                            err = "prefill: routed id out of range";
                            return false;
                        }
                        for (int32_t e = 0; e < m.g->n_expert; ++e) m.cnt[(size_t) e] = m.gpu_grp_cnt_host[(size_t) e];
                    } else {
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = m.ids_host[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                    }
                    if (stats_.routed.empty()) stats_.routed.assign((size_t) (m.g->n_layers * m.g->n_expert), 0);
                    stats_.routed_k = K;
                    for (int32_t e = 0; e < m.g->n_expert; ++e)
                        stats_.routed[(size_t) (l * m.g->n_expert + e)] += m.cnt[(size_t) e];
                    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
                    int64_t routed = 0;   // the experts this layer routes to: a chunk's layer takes MMQ by their mean rows
                    for (int32_t e = 0; e < m.g->n_expert; ++e) routed += m.cnt[(size_t) e] > 0;
                    // a mixed (bih3 R1Q2) layer: its own products, or dequantized into the FP16 path below
                    const bool bih3_own = lay.mixed() && !bih3_prompt_f16(T * K, routed);
                    // ---- the latent MoE (Edge0): the experts run at the latent width on the GPU, D and U the
                    // shell's projections around them.  Where this layer takes the int8 products, its experts are the
                    // standard path's below (latent_mmq_d before them, latent_mmq_u after); else the dp4a arm
                    // (Prefill::latent_experts).  XESTRATA_LATENT_FUSED=0 takes the dp4a arm.
                    const bool lat_std = m.latent_ && latent_on_standard_path() && mmq_plan().layer[(size_t) l];
                    if (m.latent_ && !lat_std) {
                        if (!latent_experts(l, T, K, m, err)) return false;
                    } else {
                        const int64_t below = mmq_plan().int8_below;
                        // a chunk the CPU may share: the canonical layers' experts on the GPU in the CPU's bits (not a
                        // latent pack's: its D stage's rows are quantized column-scaled, without the canonical rule)
                        const bool canon_l = cpu_maybe && !m.latent_ && lay.native && mmq_plan().any &&
                                             mmq_plan().layer[(size_t) l] && canon_prefill_layer(lay.fmt[(size_t) l]);
                        const bool use_mmq =
                            canon_l || (mmq_plan().any && mmq_plan().layer[(size_t) l] &&
                                        (below == INT64_MAX || m.Xs == nullptr || m.dq_gu == nullptr ||
                                         T * K < below * std::max<int64_t>(routed, 1)));
                        // set_helper: the experts the helper GPU computes this layer, the ones it holds that this GPU
                        // would stream and at most max_rows tokens route to (their rows last, after the CPU's)
                        std::vector<char> on_help;
                        int64_t rows_help = 0, n_help = 0;
                        if (helper_ && !stream_all && lay_c.native && !lay_c.mixed() && !m.latent_) {
                            HelperShare& hs = *helper_;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || c > hs.max_rows || rows_help + c > hs.cap ||
                                    (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !hs.h->holds(l, e))
                                    continue;
                                if (on_help.empty()) on_help.assign((size_t) m.g->n_expert, 0);
                                on_help[(size_t) e] = 1;
                                rows_help += c;
                                ++n_help;
                            }
                        }
                        auto helped = [&](int32_t e) { return !on_help.empty() && on_help[(size_t) e]; };
                        // set_cpu_pool: the experts the CPU computes this layer (their rows after the GPU's, before the
                        // helper's: [rows_gpu, rows_gpu + rows_cpu))
                        std::vector<char> on_cpu;
                        std::vector<const uint8_t*> cpu_blob;   // their blobs, taken here (the CPU thread calls no ExpertSource)
                        int64_t rows_cpu = 0, n_cpu = 0, n_stream = 0;
                        bool cpu_capped = false;
                        if (cpu_maybe) {
                            // the candidates (core/expert_tier, as the other models' prompt path takes them)
                            const strata::core::CpuShareCandidates cc = strata::core::cpu_share_candidates(
                                m.cnt.data(), m.g->n_expert, l, *m.src,
                                [&](int32_t e) {
                                    return m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                },
                                helped, strata::core::cpu_share_batched(T, true) ? T : share_nt());
                            const std::vector<std::pair<int32_t, int32_t>>& cand = cc.cand;   // (tokens, expert)
                            n_stream = cc.missed;
                            // how many: core's rule (the share measured on this prompt's layers; the gate's arm without
                            // the share takes none)
                            const int64_t want = !cpu_arm
                                                     ? 0
                                                     : strata::core::cpu_share_count(n_stream, 0, cpu_share_env(), &m.cpu_meter, nullptr);
                            cpu_capped = want > (int64_t) cand.size();
                            const int64_t take = std::min<int64_t>((int64_t) cand.size(), want);
                            // the MoE input for the CPU's experts, only when it takes some (a layer whose experts all have
                            // more rows than the CPU takes, MAXT, copied the whole input for nothing: 323 MB at 32K tokens)
                            if (take > 0 && (!strata::gpu::copy_async(m.cpu_x, m.mixed, (size_t) T * N * sizeof(float), m.cs) ||
                                             !strata::gpu::stream_sync(m.cs))) {
                                err = std::string("prefill: the CPU share's input: ") + strata::gpu::last_error();
                                return false;
                            }
                            n_cpu = strata::core::cpu_share_take(
                                cand, take, INT64_MAX, [&](int32_t e) { return m.src->blob(l, e); },
                                [&](int32_t e, int32_t rows, const uint8_t* b) {
                                    if (on_cpu.empty()) {
                                        on_cpu.assign((size_t) m.g->n_expert, 0);
                                        cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                    }
                                    on_cpu[(size_t) e] = 1;
                                    cpu_blob[(size_t) e] = b;
                                    rows_cpu += rows;
                                });
                        }
                        auto gpu_side = [&](int32_t e) { return (on_cpu.empty() || !on_cpu[(size_t) e]) && !helped(e); };
                        // The experts, in id order: resident ones from VRAM, the others through the staging ring.  F8:
                        // first, out of that order, the resident experts of at most direct_rows_most rows, whose
                        // products iq_gemm_grouped_f16 takes straight from their GGUF blocks in the cache (dequantized
                        // in local memory to the same FP16 values: the same bits as dequantizing and multiplying,
                        // without writing 9.4 MiB an expert; past that bound, this GPU's timing, the weights decoded
                        // again for each tile of rows cost more than dequantizing them once).
                        // The rows are laid out in this order, so the others' groups stay contiguous.
                        // STRATA_PREFILL_FUSED=0: every expert dequantized.
                        static const bool fused_on = [] {
                            const char* v = strata::env_get("PREFILL_FUSED");
                            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                        }();
                        const strata::kernels::cpu::NativeFmt* ffmt = lay.native ? &lay.fmt[(size_t) l] : nullptr;
                        // A mixed (R1Q2) layer on the FP16 path takes its resident experts the same way
                        // (bih3_r1q2_gemm_grouped_f16: the codes decoded in the tile to bih3_r1q2_dequant_f16's values).
                        const bool fuse_bih3 = lay.mixed() && !bih3_own && ffmt != nullptr && ffmt->n_embd % 128 == 0 &&
                                               ffmt->n_ff % 128 == 0;
                        const bool fuse_res = fused_on && !use_mmq && ffmt != nullptr && m.host_res && m.cache &&
                                              strata::kernels::has_form(strata::kernels::MatrixForm::f16_from_blocks) &&
                                              (fuse_bih3 ||
                                               (!lay.mixed() && !strata::kernels::cpu::native_mixed_gu(*ffmt) &&
                                                ffmt->up_off == (size_t) ffmt->n_ff * ffmt->gu_row &&
                                                strata::kernels::iq_gemm_grouped_ok(ffmt->gu_type, 2 * ffmt->n_ff, ffmt->n_embd) &&
                                                strata::kernels::iq_gemm_grouped_ok(ffmt->d_type, ffmt->n_embd, ffmt->n_ff)));
                        // (a mixed layer's R1Q2 experts: up to one tile of rows, as before direct_rows_most)
                        const int64_t direct_most =
                            !fuse_res ? 0
                            : fuse_bih3 ? strata::kernels::kIqGemmTileRows
                                        : mmq::direct_rows_most(*ffmt, (size_t) lay.blob_bytes(l));
                        auto fusable = [&](int32_t e) {
                            return fuse_res && m.cnt[(size_t) e] <= direct_most &&
                                   m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                        };
                        std::vector<int32_t> order;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && gpu_side(e) && fusable(e)) order.push_back(e);
                        const size_t nf = order.size();
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && gpu_side(e) && !fusable(e)) order.push_back(e);
                        // upstream 62fc7c8a (STRATA_MMQ_GROUP_SORT): an MMQ group's launch covers its largest expert's
                        // rows (max_rows), so a layer whose GPU experts are all resident takes them in falling row count:
                        // the groups' padding shrinks.  XeStrata's int8 products give each row the same bits whatever its
                        // group-mates (no stream-k split), so the order changes no answer.  The streamed walk reads its
                        // entries in id order: only a layer with nothing streamed.  STRATA_MMQ_GROUP_SORT=0: id order.
                        static const bool group_sort = [] {
                            const char* v = strata::env_get("MMQ_GROUP_SORT");
                            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                        }();
                        // (a layer with streamed experts: only where the experts average kSortMeanRows rows or fewer)
                        int64_t order_rows = 0;
                        for (const int32_t e : order) order_rows += m.cnt[(size_t) e];
                        const bool few_rows = order_rows <= kSortMeanRows * (int64_t) order.size();
                        if (group_sort && nf == 0 && m.host_res && m.cache &&
                            order.size() > (size_t) (use_mmq ? MMQ_GROUP : g_expert_group) &&
                            ((use_mmq && group_sort_mixed() && few_rows && stream_all) ||
                             std::all_of(order.begin(), order.end(), [&](int32_t e) {
                                 return m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                             }))) {
                            const auto streamed_from = std::stable_partition(order.begin(), order.end(), [&](int32_t e) {
                                return m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            });
                            std::stable_sort(order.begin(), streamed_from,
                                             [&](int32_t a, int32_t b) { return m.cnt[(size_t) a] > m.cnt[(size_t) b]; });
                        }
                        // stream_window_on: the streamed experts by the stream's windows, each in falling row count;
                        // stream_k[j]: order[j]'s entry of the stream (-1: resident), grp_cut[j]: a group ends before j
                        const bool window_walk = stream_all && use_mmq && m.mring == nullptr && !bih3_own && nf == 0 &&
                                                 few_rows && stream_window_on() && m.host_res && m.cache;
                        const size_t win_entries = (size_t) std::max(m.ring / 2, 1);
                        std::vector<int64_t> stream_k;
                        std::vector<char> grp_cut, win_landed;   // win_landed[w]: window w's copies had landed here
                        if (window_walk) {
                            const auto streamed_from = std::stable_partition(order.begin(), order.end(), [&](int32_t e) {
                                return m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            });
                            const size_t n_res = (size_t) (streamed_from - order.begin());
                            std::vector<char> routed_gpu((size_t) m.g->n_expert, 0);
                            for (size_t j = n_res; j < order.size(); ++j) routed_gpu[(size_t) order[j]] = 1;
                            stream_k.assign(order.size(), -1);
                            grp_cut.assign(order.size(), 0);
                            const size_t k0 = seq_start[sidx], k1 = seq_start[sidx + 1];
                            size_t j = n_res;
                            for (size_t w0 = k0; w0 < k1; w0 += win_entries) {
                                const size_t jw = j;
                                for (size_t kk = w0; kk < std::min(k1, w0 + win_entries); ++kk)
                                    if (routed_gpu[(size_t) seq[kk].e]) {
                                        order[j] = seq[kk].e;
                                        stream_k[j++] = (int64_t) kk;
                                    }
                                if (j > jw && jw > 0) grp_cut[jw] = 1;
                                // its last copy issued (the copy queue is in order) and done
                                const size_t klast = std::min(k1, w0 + win_entries) - 1;
                                const size_t ready = threaded_issue ? a_issued.load(std::memory_order_acquire) : issued;
                                const bool landed = ready != SIZE_MAX && ready > klast &&
                                                    strata::gpu::event_query(m.copied[ring_slot(klast)]);
                                win_landed.push_back((char) landed);
                                if (!landed) continue;
                                // (order and stream_k together: the pairs sorted by the rows, the stream's order kept)
                                std::vector<size_t> idx(j - jw);
                                for (size_t i = 0; i < idx.size(); ++i) idx[i] = jw + i;
                                std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                                    return m.cnt[(size_t) order[a]] > m.cnt[(size_t) order[b]];
                                });
                                std::vector<int32_t> oe(idx.size());
                                std::vector<int64_t> ok(idx.size());
                                for (size_t i = 0; i < idx.size(); ++i) { oe[i] = order[idx[i]]; ok[i] = stream_k[idx[i]]; }
                                for (size_t i = 0; i < idx.size(); ++i) { order[jw + i] = oe[i]; stream_k[jw + i] = ok[i]; }
                            }
                            if (j != order.size()) { err = "prefill: a streamed expert is not in the chunk's stream"; return false; }
                        }
                        {
                            int32_t at = 0;
                            for (const int32_t e : order) { m.off[(size_t) e] = at; at += m.cnt[(size_t) e]; }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = at; at += m.cnt[(size_t) e]; }
                            for (int32_t e = 0; e < m.g->n_expert && !on_help.empty(); ++e)   // the helper's, last
                                if (on_help[(size_t) e]) { m.off[(size_t) e] = at; at += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = at;
                        }
                        const int64_t rows_gpu = T * K - rows_cpu - rows_help;
                        if (use_gpu_hist) {
                            m.gpu_grp_off_host.resize((size_t) n_exp);
                            std::copy(m.off.begin(), m.off.begin() + (ptrdiff_t) n_exp, m.gpu_grp_off_host.data());
                            m.gpu_grp_off_host.to_device(m.gpu_grp_off_dev, m.cs);
                            strata::kernels::moe_route_scatter_from_offsets(m.ids, nullptr, T, K, n_exp,
                                                                            m.gpu_grp_off_dev, m.src_dev, nullptr,
                                                                            m.gpu_grp_cur_dev, m.cs, m.slot_dev, nullptr);
                            if (rows_cpu + rows_help > 0) {
                                m.src_host.resize((size_t) (T * K));
                                if (!strata::gpu::copy_async(m.src_host.data() + rows_gpu, m.src_dev + rows_gpu,
                                                             (size_t) (rows_cpu + rows_help) * sizeof(int32_t), m.cs) ||
                                    !strata::gpu::stream_sync(m.cs)) {
                                    err = std::string("prefill: the CPU/helper scatter tail: ") + strata::gpu::last_error();
                                    return false;
                                }
                            }
                        } else {
                            m.slot_host.resize((size_t) (T * K));
                            m.src_host.resize((size_t) (T * K));
                            std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
                            for (int64_t i = 0; i < T * K; ++i) {
                                const int32_t e = m.ids_host[(size_t) i];
                                const int32_t p = fill[(size_t) e]++;
                                m.slot_host[(size_t) i] = p;
                                m.src_host[(size_t) p] =
                                    m.latent_ ? (int32_t) (i / K) * m.lat_G_ + m.lat_labels_[(size_t) (l * m.g->n_expert + e)]
                                              : (int32_t) (i / K);
                            }
                            m.src_host.to_device(m.src_dev, m.cs);
                            // latent: D, and U's tables (the combine's slots are U's rows, latent_mmq_d uploads them)
                            if (m.latent_) {
                                if (!latent_mmq_d(l, T, K, m, err)) return false;
                            } else {
                                m.slot_host.to_device(m.slot_dev, m.cs);
                            }
                        }
                        // set_helper: its rows' tokens gathered here and copied to the shared host rows (the host waits
                        // for them: the helper's stream cannot wait on this GPU's), then its products, queued on its own
                        // stream; the results come back at the combine.  XESTRATA_TP2_PEER: the rows go down on a copy
                        // stream of their own, and the helper's thread waits for them and queues its products while this
                        // one queues this GPU's experts (in line, this GPU idled from the rows' copy to its experts'
                        // first launch: the copy, the host's wake-up and the helper's launches)
                        if (rows_help > 0) {
                            HelperShare& hs = *helper_;
                            if (hs.job.valid()) hs.job.wait();   // (a prompt that failed before its combine)
                            const auto& hf = lay.fmt[(size_t) l];
                            const int64_t r0 = rows_gpu + rows_cpu;
                            if (hs.tok_of.size() < (size_t) T) hs.tok_of.resize((size_t) T);
                            hs.toks.clear();
                            int32_t* src = hs.h_meta;
                            int32_t* bounds = hs.h_meta + hs.cap;
                            int64_t ne = 0, maxr = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                if (!helped(e)) continue;
                                bounds[ne] = m.off[(size_t) e] - (int32_t) r0;
                                hs.h_wtab[ne++] = hs.h->blob_on_device(l, e);
                                maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                            }
                            bounds[ne] = (int32_t) rows_help;
                            for (int64_t p = 0; p < rows_help; ++p) {
                                const int32_t t = m.src_host[(size_t) (r0 + p)];
                                if (hs.tok_of[(size_t) t] < 0) {
                                    hs.tok_of[(size_t) t] = (int32_t) hs.toks.size();
                                    hs.toks.push_back(t);
                                }
                                src[p] = hs.tok_of[(size_t) t];
                            }
                            for (const int32_t t : hs.toks) hs.tok_of[(size_t) t] = -1;
                            const int64_t U = (int64_t) hs.toks.size();
                            if (!strata::gpu::copy_async(hs.tok_dev, hs.toks.data(), (size_t) U * sizeof(int32_t), m.cs)) {
                                err = std::string("prefill: the helper's tokens: ") + strata::gpu::last_error();
                                return false;
                            }
                            gather_rows(m.mixed, hs.tok_dev, hs.xg, U, N, m.cs);
                            const bool async = hs.worker != nullptr;
                            if (async ? !strata::gpu::event_record(hs.gathered, m.cs) ||
                                            !strata::gpu::copy_async_after(hs.x_prim, hs.xg, (size_t) U * N * sizeof(float),
                                                                           hs.out, hs.gathered, hs.landed)
                                      : !strata::gpu::copy_async(hs.x_prim, hs.xg, (size_t) U * N * sizeof(float), m.cs) ||
                                            !strata::gpu::stream_sync(m.cs)) {
                                err = std::string("prefill: the helper's rows: ") + strata::gpu::last_error();
                                return false;
                            }
                            const bool first = !hs.live;
                            auto submit = [&hs, &hf, N, rows_help, ne, maxr, U, src, bounds, first](std::string& herr) -> bool {
                                try {
                                    if (!hs.shared_ok) {
                                        std::memcpy(hs.x_dev, hs.x_prim, (size_t) U * N * sizeof(float));
                                    }
                                    const core::OnDevice on(hs.dev);
                                    const strata::gpu::Stream q = hs.s;
                                    int32_t* d_src = hs.meta;
                                    int32_t* d_bounds = hs.meta + hs.cap;
                                    const int32_t* d_ident = hs.meta + 2 * hs.cap + 1;
                                    const bool up_mixed = strata::kernels::cpu::native_mixed_gu(hf);
                                    const int up_type = up_mixed ? hf.up_type : hf.gu_type;
                                    const bool up_xq2 = strata::kernels::iq_mmq_type_dup(up_type) != strata::kernels::iq_mmq_type_dup(hf.gu_type);
                                    strata::gpu::CopyOp h_ops[5];
                                    size_t n_h_ops = 0;
                                    h_ops[n_h_ops++] = {hs.x, hs.x_dev, (size_t) U * N * sizeof(float)};
                                    h_ops[n_h_ops++] = {d_src, src, (size_t) rows_help * sizeof(int32_t)};
                                    h_ops[n_h_ops++] = {d_bounds, bounds, (size_t) (ne + 1) * sizeof(int32_t)};
                                    if (first)
                                        h_ops[n_h_ops++] = {const_cast<int32_t*>(d_ident), hs.h_meta + 2 * hs.cap + 1,
                                                            (size_t) hs.cap * sizeof(int32_t)};
                                    h_ops[n_h_ops++] = {static_cast<void*>(hs.wtab), static_cast<const void*>(hs.h_wtab),
                                                        (size_t) ne * sizeof(void*)};
                                    if (!strata::gpu::copy_batch_async(h_ops, n_h_ops, q, "prefill helper tables")) {
                                        herr = std::string("prefill: the helper's tables: ") + strata::gpu::last_error();
                                        return false;
                                    }
                                    mmq::quantize(hs.x, d_src, hs.xq, hf.gu_type, N, N, rows_help, q);
                                    if (up_mixed && up_xq2) mmq::quantize(hs.x, d_src, hs.xq2, up_type, N, N, rows_help, q);
                                    const int64_t ff = hf.n_ff;
                                    mmq::Product gu;
                                    gu.type = hf.gu_type; gu.w_rows = 2 * ff; gu.w_cols = N; gu.n = (int) ne; gu.xq = hs.xq;
                                    gu.bounds = d_bounds; gu.ids = d_ident; gu.total_rows = rows_help; gu.max_rows = maxr;
                                    gu.rows = rows_help; gu.dst = hs.gu; gu.ld_dst = 2 * ff; gu.wtab = hs.wtab; gu.woff = 0;
                                    if (up_mixed) {   // the gate rows, then the up rows in their own type
                                        gu.w_rows = ff;
                                        hs.ctx->run(gu, q);
                                        gu.type = up_type; gu.xq = up_xq2 ? hs.xq2 : hs.xq; gu.dst = hs.gu + ff; gu.woff = hf.up_off;
                                    }
                                    // NVFP4: the experts' tail scales (s_gate / s_up into the SwiGLU, s_down on the down
                                    // rows), as the main path's: without them the helper's rows combine unscaled
                                    const bool nv_tail = hf.tail_off != 0;
                                    const bool fused = !up_mixed && !nv_tail &&
                                                       hs.ctx->run_swiglu(gu, hs.hq, hf.d_type, rows_help, 0, false, q);
                                    if (!fused) hs.ctx->run(gu, q);
                                    mmq::Product dn;
                                    dn.type = hf.d_type; dn.w_rows = N; dn.w_cols = ff; dn.n = (int) ne; dn.xq = hs.hq;
                                    dn.bounds = d_bounds; dn.ids = d_ident; dn.total_rows = rows_help; dn.max_rows = maxr;
                                    dn.rows = rows_help; dn.dst = hs.d; dn.ld_dst = N; dn.wtab = hs.wtab; dn.woff = hf.down_off;
                                    const mmq::TailAt tails = mmq::tails_of(dn, mmq::matrix_bytes(hf.d_type, N, ff));
                                    if (nv_tail) mmq::swiglu_tails(hs.gu, hs.hh, rows_help, ff, d_bounds, (int) ne, tails, q);
                                    else if (!fused) mmq::swiglu(hs.gu, hs.hh, rows_help, ff, /*interleaved=*/false, q);
                                    if (!fused) mmq::quantize(hs.hh, nullptr, hs.hq, hf.d_type, ff, ff, rows_help, q);
                                    hs.ctx->run(dn, q);
                                    if (nv_tail) mmq::scale_rows_tails(hs.d, N, N, rows_help, d_bounds, (int) ne, tails, q);
                                    if (!strata::gpu::copy_async(hs.d_dev, hs.d, (size_t) rows_help * N * sizeof(float), q)) {
                                        herr = std::string("prefill: the helper's results: ") + strata::gpu::last_error();
                                        return false;
                                    }
                                } catch (const std::exception& e) {
                                    herr = std::string("prefill: the helper GPU: ") + e.what();
                                    return false;
                                }
                                return true;
                            };
                            if (async)
                                hs.job = hs.worker->submit(std::packaged_task<bool()>([&hs, submit] {
                                    if (!strata::gpu::event_sync(hs.landed)) {
                                        hs.err = std::string("prefill: the helper's rows: ") + strata::gpu::last_error();
                                        return false;
                                    }
                                    return submit(hs.err);
                                }));
                            else if (!submit(err))
                                return false;
                            hs.live = true;
                            hs.rows = rows_help;
                        }
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row.  The
                        // blobs are taken here: the thread calls no ExpertSource (upstream 667f2eca)
                        std::future<bool> cpu_fut;
                        double cpu_ms = 0;
                        if (rows_cpu > 0) {
                            // (the rows buffer was had at its largest after the routing sync)
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            m.cpu_jobs.clear();
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                if (!on_cpu[(size_t) e]) continue;
                                const strata::kernels::cpu::NativeFmt* ef = lay.mixed() ? &lay.format(l, e) : nullptr;
                                for (int start = 0; start < m.cnt[(size_t) e]; start += strata::kernels::cpu::MAXT) {
                                    strata::kernels::cpu::ExpertJobMulti j;
                                    j.blob = cpu_blob[(size_t) e];
                                    j.fmt = ef;
                                    j.nt = std::min(strata::kernels::cpu::MAXT, m.cnt[(size_t) e] - start);
                                    for (int r = 0; r < j.nt; ++r)   // the activations are set on the thread
                                        j.out[r] = m.cpu_rows + (size_t) ((int64_t) m.off[(size_t) e] + start + r - rows_gpu) * N;
                                    m.cpu_jobs.push_back(j);
                                }
                            }
                            if (cpu_share_env() < 0.0) {
                                if (m.cpu_ev[0] == nullptr &&
                                    (!strata::gpu::event_create(&m.cpu_ev[0], true) || !strata::gpu::event_create(&m.cpu_ev[1], true))) {
                                    err = "prefill: CPU share events";
                                    return false;
                                }
                                strata::gpu::event_record(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &cf, &cpu_ms, T, N, rows_gpu, rows_cpu, pool = cpu_pool_]() -> bool {
                                // Move off the host's pinned CPU onto a spare logical CPU (its SMT sibling or a core
                                // with no pool worker) so participating in the pool never preempts the host's GPU
                                // submission loop on that single CPU.
                                strata::aux_cpus::leave_host_cpu(true);
                                const auto t0 = std::chrono::steady_clock::now();
                                if (m.cpu_nact.size() < (size_t) T) m.cpu_nact.resize((size_t) T);
                                std::vector<char> need((size_t) T, 0);   // the tokens the CPU's experts read
                                std::vector<int32_t> toks;
                                for (int64_t p = rows_gpu; p < rows_gpu + rows_cpu; ++p) {
                                    const int32_t t = m.src_host[(size_t) p];
                                    if (!need[(size_t) t]) { need[(size_t) t] = 1; toks.push_back(t); }
                                }
                                // upstream 431a26db1: each token's activation quantized on the pool, 32 tokens a piece
                                pool->run_items((int) toks.size(), 32, 64, [&](int i) {
                                    const int64_t t = toks[(size_t) i];
                                    strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N, m.cpu_nact[(size_t) t].bytes);
                                });
                                for (auto& j : m.cpu_jobs)
                                    for (int r = 0; r < j.nt; ++r) {
                                        const int64_t p = rows_gpu + (int64_t) (j.out[r] - m.cpu_rows) / N;
                                        const int64_t tok = m.src_host[(size_t) p];
                                        j.nact[r] = m.cpu_nact[(size_t) tok].bytes;
                                    }
                                pool->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
                        struct CpuJoin {   // an early return waits for the thread (it reads this layer's tables)
                            std::future<bool>& f;
                            ~CpuJoin() { if (f.valid()) f.wait(); }
                        } cpu_join{cpu_fut};
                        const int mmq_gt = canon_l ? strata::kernels::iq_mmq_fx(lay.fmt[(size_t) l].gu_type)
                                                   : lay.native ? lay.fmt[(size_t) l].gu_type : 42;
                        const int mmq_dt = canon_l ? strata::kernels::iq_mmq_fx(lay.fmt[(size_t) l].d_type)
                                                   : lay.native ? lay.fmt[(size_t) l].d_type : 42;
                        // APR (prism.hadamard): folded gate/up take H (s * x), folded down H (s * h), on the FP16 path
                        // (mmq_plan gives such a layer no int8 products); the CPU's rows rotate in native_quant_act
                        const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
                        const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
                        const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
                        const float* had_sx = had_gu ? strata::kernels::hadamard_device_signs(lay.fmt[(size_t) l].gu_signs,
                                                                                              (int) lay.fmt[(size_t) l].n_embd)
                                                     : nullptr;
                        // the sign vectors at the layout's widths (upstream dd32704d4), this device's copies made once
                        const float* had_sh = had_d ? strata::kernels::hadamard_device_signs(lay.fmt[(size_t) l].d_signs,
                                                                                             (int) lay.fmt[(size_t) l].n_ff)
                                                    : nullptr;
                        // the experts' width: the shell's, or the latent one (their rows are the D stage's, their
                        // outputs U's rows)
                        const int64_t ew = lay.native ? lay.fmt[(size_t) l].n_embd : N;
                        float* const ex_out = m.latent_ ? m.lmmq_yl_ : m.Dm;
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, FF2, ew) : 0;
                        // NVFP4: a down slot keeps the expert's tail after its rows (the gathers copy it with them)
                        const size_t mmq_dmat = use_mmq ? mmq::matrix_bytes(mmq_dt, ew, FF) : 0;
                        const bool nv_tail = use_mmq && lay.native && lay.fmt[(size_t) l].tail_off != 0;
                        const size_t mmq_db = mmq_dmat + (nv_tail ? strata::kernels::nvfp4::kTailBytes : 0);
                        host_group_ms += ms_since(t_group);
                        pt.mark(kPfGather, cs);
                        // E5: in-place ring-group MMQ streaming when !window_walk (large-T 32K prompts) - reads
                        // streamed expert blobs directly from m.stage_dev[sl] via m.tab_dev, eliminating the
                        // gather_native_group D2D copy and waiting once per group instead of once per expert.
                        bool stream_ring_direct = expert_stream_overlap_enabled() && stream_all && use_mmq &&
                                                  m.mring == nullptr && !window_walk && mmq_tab_on() &&
                                                  m.tab_dev != nullptr && m.host_res && m.cache && !bih3_own &&
                                                  consumed == seq_start[sidx] && nf == 0 && m.ring >= 4 * MMQ_GROUP &&
                                                  (lay.fmt[(size_t) l].down_off % 16) == 0;
                        if (stream_ring_direct) {
                            for (int sl = 0; sl < m.ring; ++sl) {
                                if (m.stage_dev[sl] == nullptr || ((uintptr_t) m.stage_dev[sl] % 16) != 0) {
                                    stream_ring_direct = false;
                                    break;
                                }
                            }
                        }
                        std::vector<int64_t> direct_k;
                        if (stream_ring_direct) {
                            direct_k.assign(order.size(), -1);
                            size_t kk = seq_start[sidx];
                            const size_t kend_s = seq_start[sidx + 1];
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                while (kk < kend_s && seq[kk].e < e) ++kk;
                                if (kk < kend_s && seq[kk].e == e) {
                                    direct_k[j] = (int64_t) kk++;
                                } else {
                                    stream_ring_direct = false;
                                    break;
                                }
                            }
                        }
                        if (bih3_own) {
                            const float* x = m.mixed;
                            if (had_gu) {
                                strata::kernels::hadamard_rows(x, m.bih3_rotated, T, N, had_block, had_sx, m.cs);
                                x = m.bih3_rotated;
                            }
                            strata::kernels::quantize_q8_1(x, m.bih3_xq, N, T, strata::kernels::Q81Rule::Canon, m.cs);
                        } else if (use_mmq) {
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed`
                            if (m.latent_)   // the D stage's rows, each route's of its expert's group, column-scaled
                                mmq::quantize(m.lmmq_xl_, m.src_dev, m.Xq, mmq_gt, ew, ew, T * K, m.cs, 0,
                                              strata::kernels::latent_colscale_dev((int) l, (int) ew));
                            else
                                mmq::quantize_scatter(m.mixed, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K,
                                                      m.cs, canon_l ? 256 : 0);
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            // the groups: up to MMQ_GROUP experts in `order`, ended early when the rows would pass the
                            // group scratch's cap (mmq_group_rows_cap)
                            const size_t n = order.size();
                            const int64_t cap = mmq_group_rows_cap(T);
                            m.grp_start.clear();
                            m.grp_of.assign(n, 0);
                            m.grp_pos.assign(n, 0);
                            // Simulate the walk's release watermark: a closed group returns through its last
                            // streamed entry, then the next group's unrouted prefix is drained before it waits.
                            size_t srd_cursor = consumed;
                            int64_t group_last_k = -1;
                            const size_t max_k_span = (size_t) std::max(1, m.ring / 2);
                            for (size_t j = 0, rows = 0; j < n; ++j) {
                                const int64_t c = m.cnt[(size_t) order[j]];
                                const int64_t dk = stream_ring_direct ? direct_k[j] : -1;
                                const bool span_cut = dk >= 0 && group_last_k >= 0 &&
                                                      (size_t) dk - srd_cursor >= max_k_span;
                                if (m.grp_start.empty() || j - (size_t) m.grp_start.back() >= (size_t) MMQ_GROUP ||
                                    (int64_t) rows + c > cap || (window_walk && grp_cut[j]) || span_cut) {
                                    m.grp_start.push_back((int32_t) j);
                                    rows = 0;
                                    if (group_last_k >= 0) srd_cursor = (size_t) group_last_k + 1;
                                    group_last_k = -1;
                                }
                                if (dk >= 0) {
                                    if (group_last_k < 0) srd_cursor = (size_t) dk;   // skip_to(dk) before this group
                                    group_last_k = dk;
                                }
                                m.grp_of[j] = (int32_t) (m.grp_start.size() - 1);
                                m.grp_pos[j] = (int32_t) (j - (size_t) m.grp_start.back());
                                rows += (size_t) c;
                            }
                            m.grp_start.push_back((int32_t) n);
                            const size_t ng = m.grp_start.size() - 1;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_gpu;
                            m.ids_rel_host.resize((size_t) (T * K));
                            for (size_t g = 0; g < ng; ++g) {
                                const size_t j0 = (size_t) m.grp_start[g], j1 = (size_t) m.grp_start[g + 1];
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(j1, j0 + i)] - m.bounds_host[j0];
                                // the gate/up product writes a group's rows from 0 (GU holds one group): row r -> r - first
                                for (int32_t r = m.bounds_host[j0]; r < m.bounds_host[j1]; ++r)
                                    m.ids_rel_host[(size_t) r] = r - m.bounds_host[j0];
                            }
                            m.bounds_host.to_device(m.bounds_dev, m.cs);
                            m.ids_rel_host.to_device(m.ids_rel, m.cs);
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's own gathered copy (rotated in
                            // FP16 storage, in float arithmetic)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            // the grouped products' row bounds, `order`'s first rows and the total
                            m.xb_host.resize(order.size() + 1);
                            for (size_t j = 0; j < order.size(); ++j) m.xb_host[j] = m.off[(size_t) order[j]];
                            m.xb_host[order.size()] = (int32_t) rows_gpu;
                            m.xb_host.to_device(m.xb_dev, m.cs);
                            // F8: the fusable resident experts, kIqGemmGroup a launch
                            std::vector<const void*> fgu, fd;
                            std::vector<int32_t> fk;
                            strata::kernels::Bih3R1q2Layer bl;
                            if (fuse_bih3) {
                                bl.n_embd = (int) ffmt->n_embd; bl.n_ff = (int) ffmt->n_ff;
                                std::memcpy(bl.p2, lay.format(l, 0).p2, sizeof bl.p2);
                            }
                            for (size_t j0 = 0; j0 < nf; j0 += (size_t) strata::kernels::kIqGemmGroup) {
                                const size_t j1 = std::min(nf, j0 + (size_t) strata::kernels::kIqGemmGroup);
                                fgu.clear();
                                fd.clear();
                                fk.clear();
                                int64_t maxr = 0;
                                for (size_t j = j0; j < j1; ++j) {
                                    const int32_t e = order[j];
                                    const uint8_t* b = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    fgu.push_back(b);
                                    if (fuse_bih3) {
                                        const auto& f = lay.format(l, e);
                                        fk.push_back((f.gu_type - 180) | (f.d_type - 180) << 8);
                                    } else {
                                        fd.push_back(b + ffmt->down_off);
                                    }
                                    maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                }
                                const int G = (int) (j1 - j0);
                                const int64_t r0 = m.xb_host[j0], nr = m.xb_host[j1] - r0;
                                pt.mark(kPfGemmGU, cs);
                                if (fuse_bih3)
                                    strata::kernels::bih3_r1q2_gemm_grouped_f16(bl, false, m.Xs, fgu.data(), fk.data(), m.GU,
                                                                                FF2, m.xb_dev + j0, G, maxr, m.cs);
                                else
                                    strata::kernels::iq_gemm_grouped_f16(ffmt->gu_type, m.Xs, fgu.data(), ffmt->n_ff, m.GU,
                                                                         FF2, m.xb_dev + j0, G, maxr, FF2, N, m.cs);
                                swiglu_interleaved(m.GU + r0 * FF2, m.Hh + r0 * FF, nr, m.cs, FF);
                                if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + r0 * FF, nr, FF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                if (fuse_bih3)
                                    strata::kernels::bih3_r1q2_gemm_grouped_f16(bl, true, m.Hh, fgu.data(), fk.data(), m.Dm, N,
                                                                                m.xb_dev + j0, G, maxr, m.cs);
                                else
                                    strata::kernels::iq_gemm_grouped_f16(ffmt->d_type, m.Hh, fd.data(), 0, m.Dm, N,
                                                                         m.xb_dev + j0, G, maxr, N, FF, m.cs);
                                stats_.experts_resident += G;
                            }
                        }
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        std::vector<int> stage_of(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        std::vector<int> job_of(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                const bool tr = m.src->transient(l, e);   // copied by the source (never pinned)
                                if (!tr && m.src->pinned(l, e)) continue;
                                const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
                                if (!tr && !b) { err = "prefill: expert source has no blob"; return false; }
                                job_of[j] = (int) js.size();
                                js.push_back({b, (size_t) lay.blob_bytes(l, e), tr ? m.src : nullptr, (int32_t) l, e});
                            }
                            if (m.warmer) {   // STRATA_PREFILL_WARM: this layer's list, and the next layer's of the last chunk
                                std::vector<int64_t> cur;
                                for (size_t j = 0; j < order.size(); ++j)
                                    if (job_of[j] >= 0) cur.push_back(order[j]);
                                m.warm_prev[(size_t) l] = cur;
                                m.warmer->submit(l, std::move(cur));
                                if (l + 1 < m.g->n_layers) {
                                    std::vector<int64_t> nxt;
                                    for (const int64_t e : m.warm_prev[(size_t) (l + 1)]) {
                                        if (m.host_res && m.cache && m.host_res[(size_t) (l + 1) * m.g->n_expert + e] >= 0) continue;
                                        if (m.src->pinned(l + 1, (int32_t) e)) continue;
                                        nxt.push_back(e);
                                    }
                                    m.warmer->submit(l + 1, std::move(nxt));
                                }
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        // MMQ in place (MMQ_RING): expert j's blob in ring slot j % MMQ_RING, its group's slots released
                        // together; else the STAGE ring, a slot at a time
                        const bool mmq_direct = use_mmq && m.mring != nullptr;
                        auto slot_ptr = [&](int sl) { return mmq_direct ? m.mring + (size_t) sl * MMQ_SLOT() : m.stage_dev[sl]; };
                        // mmq_tab_on: the products' pointer tables, a resident expert's entries in its cache slot (`direct`,
                        // when 16-byte aligned) and every other one's where it is copied (its ring slot, or its group buffer)
                        const bool mtab = use_mmq && mmq_tab_on() && m.tab_dev != nullptr && m.host_res && m.cache;
                        std::vector<char> direct(mtab ? order.size() : 0, 0);
                        if (mtab) {
                            const auto& f = lay.fmt[(size_t) l];
                            const size_t n = order.size();
                            m.tab_host.resize(4 * n);
                            auto put = [&](size_t i, const uint8_t* p) {
                                std::memcpy(m.tab_host.data() + 2 * i, static_cast<const void*>(&p), sizeof p);
                            };
                            for (size_t j = 0; j < n; ++j) {
                                const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                                const uint8_t* gu = s >= 0 ? m.cache->device_slot(s) : nullptr;
                                const uint8_t* dn = nullptr;
                                if (gu == nullptr && window_walk &&
                                    win_landed[((size_t) stream_k[j] - seq_start[sidx]) / win_entries])
                                    gu = m.stage_dev[ring_slot((size_t) stream_k[j])];
                                else if (gu == nullptr && stream_ring_direct && direct_k[j] >= 0)
                                    gu = m.stage_dev[ring_slot((size_t) direct_k[j])];
                                direct[j] = (char) (gu != nullptr && ((uintptr_t) gu | f.down_off) % 16 == 0);
                                if (direct[j]) {
                                    dn = gu + f.down_off;
                                } else if (mmq_direct) {
                                    gu = slot_ptr((int) (j % MMQ_RING));
                                    dn = gu + f.down_off;
                                } else {
                                    gu = m.grp_gu + (size_t) m.grp_pos[j] * mmq_gub;
                                    dn = m.grp_d + (size_t) m.grp_pos[j] * mmq_db;
                                }
                                put(j, gu);
                                put(n + j, dn);
                            }
                            m.tab_host.to_device(m.tab_dev, m.cs);
                        }
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            int sl = (int) (j % MMQ_RING);
                            if (!mmq_direct) {
                                sl = stage_next;
                                stage_next = (stage_next + 1) % STAGE;
                            }
                            const int par = (int) (j / MMQ_GROUP % 2);
                            auto wait_slot = [&] {
                                if (mmq_direct) {
                                    if (m.mgrp_live[par]) strata::gpu::stream_wait_event(m.copy, m.mgrp_used[par]);
                                } else if (m.stage_live[sl]) {
                                    strata::gpu::stream_wait_event(m.copy, m.used[m.used_of[sl]]);
                                }
                            };
                            const auto th = Clock::now();
                            const bool tr = m.src->transient(l, e);
                            const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
                            if (!tr && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (!tr && m.src->pinned(l, e)) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                wait_slot();
                                strata::gpu::copy_async(slot_ptr(sl), b, (size_t) lay.blob_bytes(l, e), m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (m.stager->failed.exchange(false)) { err = "prefill: the expert source could not copy a blob"; return false; }
                                wait_slot();
                                strata::gpu::copy_async(slot_ptr(sl), hb, (size_t) lay.blob_bytes(l, e), m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            strata::gpu::event_record(m.copied[sl], m.copy);
                            if (!mmq_direct) m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // The streamed walk gathers an MMQ group in one launch, after one wait on its last streamed copy
                        // (the copy queue is in order), and releases its ring slots with one event (upstream b3096357,
                        // e8de49eb): a wait, a gather and a mark an expert were three submissions each, and the RTX 4070's
                        // copy engine stood idle behind them.  Its slots go back to the issuer only then; a skipped ring
                        // entry first flushes the open group (`flush`), so at most a group's entries are held back.
                        // STRATA_PREFILL_GROUP_GATHER=0: one wait, gather and mark an expert.
                        static const bool group_env = [] {
                            const char* v = strata::env_get("PREFILL_GROUP_GATHER");
                            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                        }();
                        const bool group_gather = group_env && stream_all && use_mmq && !mmq_direct && !stream_ring_direct;
                        int64_t srd_last_k = -1;
                        // Wait for this generation before returning [consumed, k]: acquire pairs with the issuer's
                        // publication, and the in-order copy queue makes its last event cover the whole interval.
                        auto wait_stream_copy = [&](size_t k) {
                            if (k < consumed || k - consumed >= (size_t) m.ring) {
                                err = "prefill: expert copy is outside the live stream ring";
                                return false;
                            }
                            if (!wait_issued(k)) return false;
                            if (strata::gpu::stream_wait_event(m.cs, m.copied[ring_slot(k)])) return true;
                            err = std::string("prefill: waiting for expert copy: ") + strata::gpu::last_error();
                            return false;
                        };
                        auto release_stream_to = [&](size_t end) {
                            const int rel = ring_slot(end - 1);
                            // The copy wait and all readers are already queued; the issuer may reuse the slots
                            // only after this record and the publication of the new watermark.
                            if (!strata::gpu::event_record(m.used[rel], m.cs)) {
                                err = std::string("prefill: releasing expert slots: ") + strata::gpu::last_error();
                                return false;
                            }
                            for (size_t k = consumed; k < end; ++k) m.used_of[ring_slot(k)] = rel;
                            consumed = end;
                            give_back(consumed);
                            return true;
                        };
                        auto skip_stream_to = [&](size_t end) {
                            // Skipped entries still have an issuer. Drain long gaps one ring at a time, even
                            // though the compute stream doesn't read their bytes.
                            while (consumed < end) {
                                const size_t next = std::min(end, consumed + (size_t) m.ring);
                                if (!wait_stream_copy(next - 1) || !release_stream_to(next)) return false;
                            }
                            return true;
                        };
                        mmq::GatherGroup gg;
                        bool ring_in_place = false;   // a landed window's (stream_window_on): its slots are the walk's
                        int gg_slots[MMQ_GROUP];
                        int gg_nslots = 0;            // ring slots gathered by the next flush
                        size_t gg_consumed = consumed;   // what the issuer may have back after the next flush
                        auto flush = [&]() {
                            if (gg.n > gg.first) {
                                const auto& f = lay.fmt[(size_t) l];
                                if (gg_nslots > 0) {
                                    pt.mark(kPfWaitCopy, cs);
                                    if (!strata::gpu::stream_wait_event(m.cs, m.copied[gg_slots[gg_nslots - 1]])) {
                                        err = std::string("prefill: waiting for gathered expert copy: ") + strata::gpu::last_error();
                                        return false;
                                    }
                                    pt.mark(kPfDequant, cs);
                                }
                                if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                              m.grp_d, mmq_db, m.cs)) {
                                    for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                        const uint8_t* b = gg.blob[i];
                                        if (b == nullptr) continue;   // read in its cache slot (mmq_tab_on)
                                        mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                           m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs);
                                    }
                                }
                                if (gg_nslots > 0) {
                                    const int rel = gg_slots[gg_nslots - 1];
                                    if (!strata::gpu::event_record(m.used[rel], m.cs)) {
                                        err = std::string("prefill: releasing gathered expert slots: ") + strata::gpu::last_error();
                                        return false;
                                    }
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                }
                                gg_nslots = 0;
                                gg.first = gg.n;
                            }
                            if (gg_consumed > consumed) {
                                consumed = gg_consumed;
                                give_back(consumed);
                            }
                            return true;
                        };
                        // the MMQ group's last streamed copy into its ring slot (the copy queue is in order): the products
                        // wait for it once, not each copy for its own (upstream 653f0113's grouped staged walk); -1: none yet
                        int grp_last_copy = -1;
                        int64_t grp_rows_last = 0;   // the rows of the last int8 group (GU and H hold that group's)
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read
                        // a mixed layer's resident experts: computed together after the walk (bih3_r1q2_prompt_groups),
                        // the streamed ones as each lands
                        std::vector<const uint8_t*> bih3_res(bih3_own ? order.size() : 0, nullptr);
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot) -> bool {
                            if (bih3_own && slot < 0) { bih3_res[j] = blob_dev; return true; }
                            pt.mark(kPfDequant, cs);
                            if (bih3_own) {
                                const int32_t e = order[j];
                                const auto& f = lay.format(l, e);
                                strata::kernels::Bih3R1q2Layer layer;
                                layer.n_embd = (int) f.n_embd; layer.n_ff = (int) f.n_ff;
                                layer.had_block = f.had_d ? f.had_block : 0; layer.d_signs = had_sh;
                                std::memcpy(layer.p2, f.p2, sizeof layer.p2);
                                strata::kernels::bih3_r1q2_prompt(layer, blob_dev, f.gu_type - 180, f.d_type - 180,
                                    m.src_dev + m.off[(size_t) e], m.cnt[(size_t) e], T, m.bih3_xq,
                                    m.bih3_scratch, ex_out + (size_t) m.off[(size_t) e] * N, m.cs);
                                if (slot >= 0) { strata::gpu::event_record(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                return true;
                            }
                            if (use_mmq) {
                                const size_t q = (size_t) m.grp_pos[j];
                                const bool last_of_group = j + 1 >= (size_t) m.grp_start[(size_t) m.grp_of[j] + 1];
                                const auto& f = lay.fmt[(size_t) l];
                                const bool in_place = mtab && direct[j];   // read in its cache slot: not copied
                                if (mmq_direct) {
                                    // a resident expert into its ring slot (the slot's last group is done: same stream)
                                    if (slot < 0 && !in_place)
                                        strata::gpu::copy_async(slot_ptr((int) (j % MMQ_RING)), blob_dev,
                                                                (size_t) lay.blob_bytes(l, order[j]), m.cs);
                                } else if (group_gather) {
                                    gg.blob[q] = in_place ? nullptr : blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0 && !ring_in_place) gg_slots[gg_nslots++] = slot;
                                    if (!last_of_group) return true;
                                    if (!flush()) return false;
                                    gg = mmq::GatherGroup{};
                                } else if (!in_place) {
                                    // gather the expert into its group slot (its GGUF blocks; mmq_plan takes native packs)
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    if (slot >= 0) { strata::gpu::event_record(m.used[slot], m.cs); m.used_of[slot] = slot; }
                                }
                                if (!last_of_group) return true;
                                // the group's products: gate/up, swiglu, the group's H to int8, down
                                const size_t j0 = j - q, g = (size_t) m.grp_of[j], n = order.size();
                                const int ngx = (int) (q + 1);
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                if (grp_last_copy >= 0) {
                                    pt.mark(kPfWaitCopy, cs);
                                    strata::gpu::stream_wait_event(m.cs, m.copied[grp_last_copy]);
                                    grp_last_copy = -1;
                                }
                                if (stream_ring_direct && srd_last_k >= 0) {
                                    pt.mark(kPfWaitCopy, cs);
                                    if (!wait_stream_copy((size_t) srd_last_k)) return false;
                                }
                                pt.mark(kPfGemmGU, cs);
                                const uint8_t* ring0 = mmq_direct ? slot_ptr((int) (j0 % MMQ_RING)) : nullptr;
                                mmq::Product gu;
                                gu.w = mmq_direct ? ring0 : m.grp_gu; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = ew;
                                gu.expert_bytes = mmq_direct ? MMQ_SLOT() : mmq_gub;
                                // the chunk's rows read (absolute bounds), the group's rows written from 0 (ids_rel)
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_rel;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.rows = nr; gu.dst = m.GU; gu.ld_dst = FF2;
                                const auto* tabs = reinterpret_cast<const uint8_t* const*>(m.tab_dev);
                                if (mtab) { gu.wtab = tabs + j0; gu.woff = 0; }
                                // the SwiGLU and the down's int8 rows in the gate/up kernel where it takes them
                                const bool fused = !nv_tail && !canon_l &&
                                                   m.mmq_ctx->run_swiglu(gu, m.Hq, mmq_dt, nr, 0, !lay.native, m.cs);
                                if (!fused) m.mmq_ctx->run(gu, m.cs);
                                mmq::Product dn;
                                dn.w = mmq_direct ? ring0 + f.down_off : m.grp_d; dn.type = mmq_dt; dn.w_rows = ew; dn.w_cols = FF;
                                dn.expert_bytes = mmq_direct ? MMQ_SLOT() : mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = ex_out + r0 * ew;
                                dn.ld_dst = ew;
                                if (mtab) { dn.wtab = tabs + n + j0; dn.woff = 0; }
                                // NVFP4: the experts' s_gate / s_up into the SwiGLU, s_down on the down rows (after
                                // each expert's down matrix in every slot form: mmq::TailAt)
                                const mmq::TailAt tails = mmq::tails_of(dn, mmq_dmat);
                                if (nv_tail) mmq::swiglu_tails(m.GU, m.H, nr, FF, gu.bounds, ngx, tails, m.cs);
                                else if (!fused) mmq::swiglu(m.GU, m.H, nr, FF, !lay.native, m.cs, canon_l);
                                pt.mark(kPfGemmD, cs);
                                if (!fused) mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, FF, FF, nr, m.cs, canon_l ? 32 : 0);
                                grp_rows_last = nr;
                                m.mmq_ctx->run(dn, m.cs);
                                if (nv_tail) mmq::scale_rows_tails(dn.dst, ew, ew, nr, dn.bounds, ngx, tails, m.cs);
                                if (stream_ring_direct && srd_last_k >= 0) {
                                    if (!release_stream_to((size_t) srd_last_k + 1)) return false;
                                    srd_last_k = -1;
                                }
                                if (mmq_direct) {
                                    const int par = (int) (g % 2);
                                    strata::gpu::event_record(m.mgrp_used[par], m.cs);
                                    m.mgrp_live[par] = true;
                                }
                                return true;
                            }
                            // dequantize into the group's slot q; the group's products once it is full (or the last)
                            const int G = g_expert_group, q = (int) ((j - nf) % (size_t) G);   // groups from nf on
                            uint16_t *gu16 = m.dq_gu + q * GU_ELEMS, *d16 = m.dq_d + q * D_ELEMS;
                            // Batch consecutive resident native experts within a group into one dequant launch.
                            static const bool dq_fused = [] {
                                const char* v = strata::env_get("PF_DQ_FUSED");
                                return v == nullptr || std::strtol(v, nullptr, 10) != 0;
                            }();
                            if (lay.mixed()) {
                                const auto& f = lay.format(l, order[j]);
                                strata::kernels::Bih3R1q2Layer layer;
                                layer.n_embd = (int) f.n_embd; layer.n_ff = (int) f.n_ff;
                                std::memcpy(layer.p2, f.p2, sizeof layer.p2);
                                strata::kernels::bih3_r1q2_dequant_f16(layer, blob_dev, f.gu_type - 180, f.d_type - 180,
                                                                       gu16, d16, m.cs);
                            } else if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                if (dq_fused) {
                                    strata::kernels::iq_dequant_expert_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                                           f.n_embd, gu16, f.d_type, blob_dev + f.down_off,
                                                                           d16, m.cs, f.up_type);
                                } else {
                                    strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                                       f.n_embd, gu16, m.cs, f.up_type);
                                    strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, d16,
                                                                    m.cs);
                                }
                            } else {
                                blob_dequant_f16(blob_dev, gu16, d16, m.cs, (int) N, (int) FF);
                            }
                            if (slot >= 0) { strata::gpu::event_record(m.used[slot], m.cs); m.used_of[slot] = slot; }
                            if (q + 1 < G && j + 1 < order.size()) return true;
                            const size_t j0 = j - (size_t) q;
                            int64_t maxr = 0;
                            for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                            const int64_t r0 = m.xb_host[j0], nr = m.xb_host[j + 1] - r0;
                            pt.mark(kPfGemmGU, cs);
                            if (!Gemm::f16_groups(m.Xs, m.dq_gu, GU_ELEMS, m.GU, m.xb_host.data() + j0, q + 1, FF2, N, m.cs))
                                strata::kernels::xmx_gemm_grouped(m.Xs, m.dq_gu, GU_ELEMS, m.GU, m.xb_dev + j0, q + 1, maxr,
                                                                  FF2, N, m.cs);
                            swiglu_interleaved(m.GU + r0 * FF2, m.Hh + r0 * FF, nr, m.cs, FF);
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + r0 * FF, nr, FF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            if (!Gemm::f16_groups(m.Hh, m.dq_d, D_ELEMS, m.Dm, m.xb_host.data() + j0, q + 1, N, FF, m.cs))
                                strata::kernels::xmx_gemm_grouped(m.Hh, m.dq_d, D_ELEMS, m.Dm, m.xb_dev + j0, q + 1, maxr, N,
                                                                  FF, m.cs);
                            return true;
                        };
                        if (!stream_all) {
                            size_t staged = nf;
                            const size_t lookahead = mmq_direct ? (size_t) MMQ_GROUP : (size_t) STAGE - 1;
                            for (size_t j = nf; j < order.size(); ++j) {
                                while (staged < order.size() && staged <= j + lookahead) {
                                    if (!stage_one(staged)) return false;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                } else {
                                    if (mmq_direct && group_env) {
                                        grp_last_copy = stage_of[j];   // waited for once, before the group's products
                                    } else {
                                        pt.mark(kPfWaitCopy, cs);
                                        strata::gpu::stream_wait_event(m.cs, m.copied[stage_of[j]]);
                                    }
                                    if (!compute(j, slot_ptr(stage_of[j]), stage_of[j])) return false;
                                }
                            }
                        } else if (window_walk) {
                            // the resident experts, then the stream a window at a time (stream_window_on)
                            size_t j = 0;
                            for (; j < order.size() && stream_k[j] < 0; ++j) {
                                ++stats_.experts_resident;
                                if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + order[j]]), -1))
                                    return false;
                            }
                            const size_t kend = seq_start[sidx + 1];
                            size_t wi = 0;
                            for (size_t w0 = seq_start[sidx]; w0 < kend; w0 += win_entries, ++wi) {
                                const size_t w1 = std::min(kend, w0 + win_entries);
                                if (!win_landed[wi]) {
                                    // still on its way: an entry at a time in id order, gathered, as before
                                    size_t k = w0;
                                    auto skip_to = [&](size_t kstop) {   // unrouted entries only give their slots back
                                        if (k == kstop) return true;
                                        if (!flush()) return false;
                                        k = kstop;
                                        return skip_stream_to(kstop);
                                    };
                                    for (; j < order.size() && (size_t) stream_k[j] < w1; ++j) {
                                        const size_t kk = (size_t) stream_k[j];
                                        if (!skip_to(kk)) return false;
                                        pt.mark(kPfWaitCopy, cs);
                                        if (group_gather) {
                                            if (!wait_issued(kk)) return false;
                                            gg_consumed = kk + 1;   // given back by the flush that gathers it
                                        } else {
                                            if (!wait_stream_copy(kk)) return false;
                                        }
                                        const int sl = ring_slot(kk);
                                        if (!compute(j, m.stage_dev[sl], sl)) return false;
                                        k = kk + 1;
                                        if (!group_gather && !release_stream_to(k)) return false;
                                    }
                                    if (!skip_to(w1)) return false;
                                    continue;
                                }
                                // The window's last copy covers both routed and unrouted entries.
                                pt.mark(kPfWaitCopy, cs);
                                if (!wait_stream_copy(w1 - 1)) return false;
                                ring_in_place = true;
                                for (; j < order.size() && (size_t) stream_k[j] < w1; ++j) {
                                    const int sl = ring_slot((size_t) stream_k[j]);
                                    if (!compute(j, m.stage_dev[sl], sl)) return false;
                                }
                                ring_in_place = false;
                                if (!release_stream_to(w1)) return false;
                            }
                        } else if (stream_ring_direct) {
                            // Weights stay in the ring through the group's last down/tail kernel.
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int64_t dk = direct_k[j];
                                if (dk >= 0) {
                                    if (srd_last_k < 0 && !skip_stream_to((size_t) dk)) return false;
                                    srd_last_k = dk;
                                    const int sl = ring_slot((size_t) dk);
                                    if (!compute(j, m.stage_dev[sl], -1)) return false;
                                } else {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + order[j]]), -1))
                                        return false;
                                }
                            }
                            if (!skip_stream_to(seq_start[sidx + 1])) return false;
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[sidx];
                            const size_t kend = seq_start[sidx + 1];
                            auto release_to = [&](int32_t e_stop) {
                                const size_t begin = k;
                                while (k < kend && seq[k].e < e_stop) ++k;
                                if (k == begin) return true;
                                if (group_gather && !flush()) return false;
                                return skip_stream_to(k);
                            };
                            for (size_t j = nf; j < order.size(); ++j) {   // from nf on: the streamed ones in id order
                                const int32_t e = order[j];
                                const bool streamed = !(m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0);
                                if (streamed && !release_to(e)) return false;
                                if (streamed && k < kend && seq[k].e == e) {
                                    const int sl = ring_slot(k);
                                    pt.mark(kPfWaitCopy, cs);
                                    if (!wait_issued(k)) return false;
                                    if (group_gather) {
                                        gg_consumed = k + 1;   // given back by the flush that gathers it
                                    } else {
                                        strata::gpu::stream_wait_event(m.cs, m.copied[sl]);
                                    }
                                    if (!compute(j, m.stage_dev[sl], sl)) return false;
                                    ++k;
                                    if (!group_gather) {
                                        consumed = k;
                                        give_back(consumed);
                                    }
                                } else {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1)) return false;
                                }
                            }
                            if (!release_to((int32_t) m.g->n_expert)) return false;
                        }
                        if (bih3_own && std::any_of(bih3_res.begin(), bih3_res.end(), [](const uint8_t* b) { return b; })) {
                            pt.mark(kPfDequant, cs);
                            const size_t n = order.size(), E = (size_t) m.g->n_expert;
                            const auto& f = lay.format(l, order[0]);
                            strata::kernels::Bih3R1q2Layer layer;
                            layer.n_embd = (int) f.n_embd; layer.n_ff = (int) f.n_ff;
                            layer.had_block = f.had_d ? f.had_block : 0; layer.d_signs = had_sh;
                            std::memcpy(layer.p2, f.p2, sizeof layer.p2);
                            auto kpack = [&](int32_t e) {
                                const auto& fe = lay.format(l, e);
                                return (int32_t) ((fe.gu_type - 180) | ((fe.d_type - 180) << 8));
                            };
                            size_t n_res = 0, rows_res = 0;
                            for (size_t j = 0; j < n; ++j)
                                if (bih3_res[j]) { ++n_res; rows_res += (size_t) m.cnt[(size_t) order[j]]; }
                            m.bih3_meta_host.resize(bih3_meta_ints((size_t) T, K, (int64_t) E));
                            int32_t* mh = m.bih3_meta_host.data();
                            if ((int64_t) rows_res >= kBih3MatrixRows * (int64_t) n_res &&
                                strata::kernels::iq_mmq_path(strata::core::Runtime::get().compute()) != nullptr) {
                                // the matrix passes: the resident experts in order, their rows packed
                                int32_t* k_h = mh + 2 * E;
                                int32_t* bnd_h = k_h + E;          // a pass's bounds, one more a pass
                                int32_t* rows_h = bnd_h + 2 * E;   // the passes' routed rows
                                struct Pass { size_t e0, e1, b0, r0, r1; int64_t max_rows; };
                                std::vector<Pass> passes;
                                size_t ne = 0, nb = 0, nr = 0;
                                for (size_t j = 0; j < n; ++j) {
                                    if (!bih3_res[j]) continue;
                                    const int32_t e = order[j];
                                    const int64_t c = m.cnt[(size_t) e];
                                    if (passes.empty() || passes.back().e1 - passes.back().e0 >= kBih3PassExperts ||
                                        (int64_t) (nr - passes.back().r0) + c > T) {
                                        if (!passes.empty()) bnd_h[nb++] = (int32_t) (nr - passes.back().r0);
                                        passes.push_back({ne, ne, nb, nr, nr, 0});
                                    }
                                    Pass& p = passes.back();
                                    std::memcpy(mh + 2 * ne, static_cast<const void*>(&bih3_res[j]), sizeof bih3_res[j]);
                                    k_h[ne] = kpack(e);
                                    bnd_h[nb++] = (int32_t) (nr - p.r0);
                                    for (int64_t i = 0; i < c; ++i) rows_h[nr++] = m.off[(size_t) e] + (int32_t) i;
                                    p.e1 = ++ne;
                                    p.r1 = nr;
                                    p.max_rows = std::max<int64_t>(p.max_rows, c);
                                }
                                bnd_h[nb++] = (int32_t) (nr - passes.back().r0);
                                m.bih3_meta_host.to_device(m.bih3_meta, m.cs);
                                const auto* ptr_d = reinterpret_cast<const unsigned long long*>(m.bih3_meta);
                                const int32_t* k_d = m.bih3_meta + 2 * E;
                                const int32_t* bnd_d = k_d + E;
                                const int32_t* rows_d = bnd_d + 2 * E;
                                for (const Pass& p : passes)
                                    strata::kernels::bih3_r1q2_prompt_mmq(
                                        layer, (int) (p.e1 - p.e0), ptr_d + p.e0, k_d + p.e0, bnd_d + p.b0, p.max_rows,
                                        rows_d + p.r0, m.src_dev, (int64_t) (p.r1 - p.r0), m.bih3_xq, m.bih3_scratch,
                                        m.bih3_w, ex_out, m.cs);
                            } else {
                                // the direct products: every expert of `order` a group, the streamed ones without a blob
                                int32_t* start_h = mh + 2 * E;
                                int32_t* k_h = start_h + E + 1;
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order[j];
                                    std::memcpy(mh + 2 * j, static_cast<const void*>(&bih3_res[j]), sizeof bih3_res[j]);
                                    start_h[j] = m.off[(size_t) e];
                                    k_h[j] = kpack(e);
                                }
                                start_h[n] = m.off[(size_t) order[n - 1]] + m.cnt[(size_t) order[n - 1]];
                                m.bih3_meta_host.to_device(m.bih3_meta, m.cs);
                                strata::kernels::bih3_r1q2_prompt_groups(
                                    layer, reinterpret_cast<const unsigned long long*>(m.bih3_meta), m.bih3_meta + 2 * E,
                                    m.bih3_meta + 3 * E + 1, start_h, (int) n, m.src_dev, m.bih3_xq, m.bih3_scratch, T,
                                    ex_out, m.cs);
                            }
                        }
                        pt.mark(kPfCombine, cs);
                        if (rows_help > 0) {   // set_helper: its rows into Dm's tail, once its stream is done
                            HelperShare& hs = *helper_;
                            // XESTRATA_TP2_PEER: the helper's thread queued its share
                            if (hs.job.valid() && !hs.job.get()) {
                                err = hs.err;
                                return false;
                            }
                            bool ok = false;
                            {
                                const core::OnDevice on(hs.dev);
                                ok = strata::gpu::stream_sync(hs.s);
                            }
                            if (ok && !hs.shared_ok) {
                                std::memcpy(hs.d_prim, hs.d_dev, (size_t) rows_help * N * sizeof(float));
                            }
                            if (!ok || !strata::gpu::copy_async(m.Dm + (size_t) (rows_gpu + rows_cpu) * N, hs.d_prim,
                                                                (size_t) rows_help * N * sizeof(float), m.cs)) {
                                err = std::string("prefill: the helper GPU's rows: ") + strata::gpu::last_error();
                                return false;
                            }
                            stats_.experts_helper += n_help;
                            if (static bool said = false; !said) {
                                said = true;
                                std::fprintf(stderr, "xestrata: the helper GPU computes the prompt's experts it holds that at "
                                                     "most %lld tokens route to (%lld of a layer's, %lld rows)\n",
                                             (long long) hs.max_rows, (long long) n_help, (long long) rows_help);
                            }
                        }
                        if (cpu_fut.valid()) {   // set_cpu_pool: the CPU's rows into Dm's tail
                            if (cpu_share_env() < 0.0) strata::gpu::event_record(m.cpu_ev[1], m.cs);   // after the GPU's experts
                            if (!cpu_fut.get()) { err = "prefill: the CPU experts failed"; return false; }
                            if (cpu_share_env() < 0.0 && n_stream > n_cpu) {
                                m.cpu_pend = true;
                                m.pend_cpu_capped = cpu_capped;
                                m.pend_cpu_ms = cpu_ms;
                                m.pend_n_cpu = n_cpu;
                                m.pend_n_gpu = n_stream - n_cpu;
                            }
                            stats_.cpu_share = cpu_share_env() >= 0.0 ? cpu_share_env() : m.cpu_meter.share;
                            strata::gpu::copy_async(m.Dm + (size_t) rows_gpu * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                                    m.cs);
                            stats_.experts_cpu += n_cpu;
                            if (static bool said = false; !said) {
                                said = true;
                                std::fprintf(stderr, "xestrata: XESTRATA_PREFILL_CPU_SHARE: the CPU pool computes %lld of a layer's "
                                             "%lld streamed experts (share %.2f)\n", (long long) n_cpu, (long long) n_stream,
                                             stats_.cpu_share);
                            }
                        }
                        // no reading from a layer the share could not change (nothing taken) or with one-time costs
                        if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold &&
                            (!tune_3k || !m.share_3k.decided())) {
                            strata::gpu::event_record(m.cpu_wall[(size_t) 2 * cpu_set + 1], m.cs);
                            m.pend_wall = cpu_arm ? 2 : 1;
                            m.pend_set = cpu_set;
                            m.pend_l = (int) l;
                            m.pend_wall_n = n_stream;
                        }
                        if (m.latent_ && !latent_mmq_u(l, T, K, m, err)) return false;   // yl -> Dm at U's rows
                        static const bool dbg_nan_env = strata::env_get("DBG_NAN") != nullptr;
                        const bool next_exists_e = (sidx + 1 < loop_plan.size());
                        const int64_t nl_e = next_exists_e ? loop_plan[sidx + 1].layer : LE;
                        const bool loop_mat_e = loop_on && stp.materialize_after;
                        const bool has_mlp_lora_e =
                            loop_on && la.dual_coda && la.has_lora(pass, l, strata::kernels::flash_loop::Target::Mlp);
                        const bool steered_e = strata::kernels::cvec().covers(l);
                        if (expert_stream_overlap_enabled() && hc_fuse && m.xn16_disjoint && !dbg_nan_env && !steered_e &&
                            !loop_mat_e && !has_mlp_lora_e && !strata::kernels::cvec().covers_block_out(l) && next_exists_e &&
                            !(nl_e == 1 && ple_on) && K >= 1 && K <= 15) {
                            combine_deferred = true;
                        } else {
                            moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
                        }
                        // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                        if (static const bool dbg = strata::env_get("DBG_NAN") != nullptr; dbg) {
                            strata::gpu::stream_sync(m.cs);
                            auto bad = [&](const float* d, int64_t n) {
                                std::vector<float> h((size_t) n);
                                strata::gpu::copy(h.data(), d, (size_t) n * 4);
                                int64_t c = 0;
                                for (float v : h) c += !std::isfinite(v);
                                return c;
                            };
                            // (the CPU's rows of GU and H are never written by the GPU: not counted, upstream 4322e241)
                            // (the int8 path's GU and H hold the last group's rows only)
                            const int64_t bgu = bad(m.GU, (use_mmq ? grp_rows_last : rows_gpu) * FF2), bdm = bad(m.Dm, T * K * N),
                                          bbo = bad(m.bo, T * N);
                            const int64_t bh = use_mmq && m.H ? bad(m.H, grp_rows_last * FF) : -1;
                            static int64_t reported = -1;
                            if ((bgu || bdm || bbo || bh > 0) && reported != stats_.chunks) {
                                reported = stats_.chunks;
                                std::fprintf(stderr, "xestrata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                             "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                             order.size(), (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                             (long long) T);
                            }
                        }
                    }
                    }   // end else (!all_res_mmq_ok)
                }
                // ---- the hyper-connection write of this half; F-2: fused with the next half's norm when nothing else
                // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
                // residual-stream control vector)
                if (loop_on && la.dual_coda) {
                    strata::kernels::flash_loop::lora_add_gated(
                        m.mixed, (int) N, m.bo, (int) N, pass, l,
                        half == 0 ? strata::kernels::flash_loop::Target::Attn
                                  : strata::kernels::flash_loop::Target::Mlp,
                        (int) T, m.cs, m.cd_omega);
                }
                if (strata::kernels::cvec().covers_block_out(l, half)) {
                    try {
                        strata::kernels::cvec_apply_block_out(m.bo, l, T, N, m.cs, half);
                    } catch (const std::exception& e) {
                        err = std::string("prefill: ") + e.what();
                        return false;
                    }
                }
                const bool next_exists = (half == 0) || (sidx + 1 < loop_plan.size());
                const int64_t nl = half == 0 ? l : (next_exists ? loop_plan[sidx + 1].layer : LE);
                const bool loop_mat = half == 1 && loop_on && stp.materialize_after;
                pt.mark(kPfHcWrite, cs);   // (after layer 0's: the wait for the PLE rows, ple_land)
                // a steered layer's write, vector and next norm as one pass too (upstream 6448f0f7; the same bits);
                // STRATA_CVEC_FUSE=0: gr_write, cvec_apply, then the next half's own norm
                static const bool cvec_fuse = [] {
                    const char* e = strata::env_get("CVEC_FUSE");
                    return e == nullptr || std::strtol(e, nullptr, 10) != 0;
                }();
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const bool fuse_cvec_ok =
                    cvec_fuse && strata::kernels::cvec().rank == 1 && strata::kernels::cvec().subblocks == 1;
                const bool fuse = next_exists && !(half == 1 && nl == 1 && ple_on) && (!steered || fuse_cvec_ok) && !loop_mat;
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                bool ring_done = false;
                // Ring strip reuses m.xn16[0..bt*D) and places lo16 in the unused upper tail of m.xn16 so it never
                // aliases m.region (where deferred MoE dm_bf16 / slot_map / shared / w live).
                const int64_t ring_xn_elems = (hc_strip_b + 64) * D;
                const int64_t ring_lo_elems = (hc_strip_b + 64) * LR;
                const bool ring_lo_fits =
                    m.xn16 != nullptr && (!combine_deferred || m.xn16_disjoint) &&
                    (ring_xn_elems + ring_lo_elems <= T * D);
                if (wnn && !steered && hc_fuse && hc_strip_b > 0 && T > hc_strip_b && m.mixed_bf_lo == nullptr &&
                    ring_lo_fits) {
                    uint16_t* const lo16_ring = combine_deferred ? (m.xn16 + ring_xn_elems) : m.lo16;
                    const int next_half = 1 - half;
                    const bool next_skipped = (half == 0 && kva_moe_only);
                    bool next_overwrites_r = false;
                    int next_pass = pass;
                    if (half == 1 && sidx + 1 < loop_plan.size()) {
                        const auto& stp_n = loop_plan[sidx + 1];
                        next_pass = stp_n.pass;
                        next_overwrites_r = stp_n.run_workspace_entry || stp_n.run_cross_pass_mixer ||
                                            (kva_layer(nl) && kva.mode == KvaConfig::Mode::Oracle);
                    }
                    if (!next_skipped && !next_overwrites_r) {
                        const core::LayerView vn(*m.wt, nl);
                        const char* pre_n = next_half == 0 ? "hc_attn_" : "hc_ffn_";
                        const core::WeightRef* win = vn.get((std::string(pre_n) + "inject.weight").c_str());
                        const core::WeightRef* wd_n = vn.get((std::string(pre_n) + "down.weight").c_str());
                        const core::WeightRef* wu_n = vn.get((std::string(pre_n) + "up.weight").c_str());
                        const bool win_ok =
                            (win != nullptr && win->kind == core::WeightKind::Bf16InF32 && win->data != nullptr);
                        if (win_ok && wd_n != nullptr && wu_n != nullptr) {
                            core::WeightRef wdv_n = *wd_n, wuv_n = *wu_n;
                            if (wd_n->data == nullptr) wdv_n.data = core::hc_bf16_view(wd_n, 0, m.cs);
                            if (wu_n->data == nullptr) wuv_n.data = core::hc_bf16_view(wu_n, 1, m.cs);
                            const bool next_need_f32 = hc_need_mixed_f32(next_half, nl, next_pass, vn, T_gemm);
                            float* const next_mixed_out = next_need_f32 ? m.mixed : nullptr;
                            if (wdv_n.kind == core::WeightKind::Bf16InF32 && wdv_n.data != nullptr &&
                                wuv_n.kind == core::WeightKind::Bf16InF32 && wuv_n.data != nullptr &&
                                hc_up_fuse_pick(m.gemm, &wuv_n, m.lo16, m.xn16, m.gated, next_mixed_out, m.mixed_bf,
                                                m.mixed_h, m.mixed_bf_lo, T, T_gemm, N, LR, m.cs)) {
                                pt.mark(kPfHcWrite, cs);
                                for (int64_t t0 = 0; t0 < T;) {
                                    const int64_t rem = T - t0;
                                    const int64_t bt = (rem <= hc_strip_b + 64) ? rem : hc_strip_b;
                                    if (combine_deferred) {
                                        if (mix_deferred.dm_bf16 != nullptr) {
                                            const float* sh_p =
                                                m.shared == nullptr ? nullptr
                                                : shared_is_bf16
                                                    ? reinterpret_cast<const float*>(
                                                          reinterpret_cast<const uint16_t*>(m.shared) + t0 * N)
                                                    : (m.shared + t0 * N);
                                            const uint16_t* dm_p = mix_deferred.slot_map
                                                                       ? mix_deferred.dm_bf16
                                                                       : (mix_deferred.dm_bf16 + t0 * K * N);
                                            moe_combine_bf16_gr_write_norm_rs_inj(
                                                dm_p,
                                                mix_deferred.slot_map ? mix_deferred.slot_map + t0 * K : nullptr,
                                                m.w + t0 * K, sh_p, m.sg ? m.sg + t0 : nullptr, (int) K,
                                                R_ptr(t0), m.inj + t0 * HC, HC, (const float*) wnn->data,
                                                (const uint16_t*) win->data, EPS, nullptr, m.xn16,
                                                m.inj + t0 * HC, bt, m.cs, (int) N, shared_is_bf16, r_is_f16);
                                        } else {
                                            const float* dm_p = m.slot_dev ? m.Dm : (m.Dm + t0 * K * N);
                                            moe_combine_gr_write_norm_rs_inj(
                                                dm_p, m.slot_dev ? m.slot_dev + t0 * K : nullptr, m.w + t0 * K,
                                                m.shared ? m.shared + t0 * N : nullptr, m.sg ? m.sg + t0 : nullptr,
                                                (int) K, R_ptr(t0), m.inj + t0 * HC, HC, (const float*) wnn->data,
                                                (const uint16_t*) win->data, EPS, nullptr, m.xn16,
                                                m.inj + t0 * HC, bt, m.cs, (int) N, r_is_f16);
                                        }
                                    } else {
                                        const float* bo_p =
                                            bo_is_bf16
                                                ? reinterpret_cast<const float*>(
                                                      reinterpret_cast<const uint16_t*>(m.bo) + t0 * N)
                                                : (m.bo + t0 * N);
                                        gr_write_norm_rs_inj(R_ptr(t0), bo_p, m.inj + t0 * HC, HC,
                                                             (const float*) wnn->data, (const uint16_t*) win->data, EPS,
                                                             nullptr, m.xn16, m.inj + t0 * HC, bt, m.cs,
                                                             (int) N, bo_is_bf16, r_is_f16);
                                    }
                                    if (!strata::kernels::fused_gr_down_silu_bf16(
                                            m.xn16, (const uint16_t*) wdv_n.data, lo16_ring, bt, m.cs, (int) N, (int) LR)) {
                                        if (!bf16_proj(m.gemm, &wdv_n, m.xn16, m.lo, bt, "hc_down", err, 0, nullptr))
                                            return false;
                                        gr_silu(m.lo, lo16_ring, bt, m.cs, nullptr, (int) LR);
                                    }
                                    if (!strata::kernels::fused_gr_up_mix_bf16(
                                            lo16_ring, (const uint16_t*) wuv_n.data, m.xn16,
                                            next_mixed_out ? next_mixed_out + t0 * N : nullptr, m.mixed_bf + t0 * N, bt,
                                            m.cs, m.mixed_h + t0 * N, nullptr, (int) N, (int) LR)) {
                                        if (!bf16_proj(m.gemm, &wuv_n, lo16_ring, m.gated, bt, "hc_up", err, 0, nullptr))
                                            return false;
                                        gr_mix_xn16(m.xn16, m.gated, next_mixed_out ? next_mixed_out + t0 * N : nullptr,
                                                    m.mixed_bf + t0 * N, bt, m.cs, m.mixed_h + t0 * N, nullptr,
                                                    (int) N);
                                    }
                                    t0 += bt;
                                }
                                normed = false;
                                inj_ready = false;
                                hc_mixed_ready = true;
                                ring_done = true;
                            }
                        }
                    }
                }
                if (ring_done) {
                } else if (combine_deferred && wnn && !steered) {
                    const core::LayerView vn(*m.wt, nl);
                    const core::WeightRef* win = vn.get("hc_attn_inject.weight");
                    const bool win_ok =
                        (win != nullptr && win->kind == core::WeightKind::Bf16InF32 && win->data != nullptr);
                    if (mix_deferred.dm_bf16 != nullptr) {
                        moe_combine_bf16_gr_write_norm_rs_inj(mix_deferred.dm_bf16, mix_deferred.slot_map, m.w,
                                                              m.shared, m.sg, (int) K, m.R, m.inj, HC,
                                                              (const float*) wnn->data,
                                                              win_ok ? (const uint16_t*) win->data : nullptr, EPS, m.xn,
                                                              m.xn16, win_ok ? m.inj : nullptr, T, m.cs, (int) N,
                                                              shared_is_bf16, r_is_f16);
                        normed = true;
                        inj_ready = win_ok;
                    } else {
                        moe_combine_gr_write_norm_rs_inj(m.Dm, m.slot_dev, m.w, m.shared, m.sg, (int) K, m.R, m.inj, HC,
                                                         (const float*) wnn->data,
                                                         win_ok ? (const uint16_t*) win->data : nullptr, EPS, m.xn,
                                                         m.xn16, win_ok ? m.inj : nullptr, T, m.cs, (int) N,
                                                         r_is_f16);
                        normed = true;
                        inj_ready = win_ok;
                    }
                } else if (wnn && steered) {
                    if (combine_deferred) moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, l, (const float*) wnn->data, EPS, m.xn, m.xn16, T, m.cs,
                                          m.xn16_lo, (int) N);
                    normed = true;
                    inj_ready = false;
                } else if (wnn) {
                    if (combine_deferred) moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
                    if (hc_fuse) {
                        const core::LayerView vn(*m.wt, nl);
                        const core::WeightRef* win = vn.get(half == 0 ? "hc_ffn_inject.weight" : "hc_attn_inject.weight");
                        const bool win_ok =
                            (win != nullptr && win->kind == core::WeightKind::Bf16InF32 && win->data != nullptr);
                        gr_write_norm_rs_inj(m.R, m.bo, m.inj, HC, (const float*) wnn->data,
                                             win_ok ? (const uint16_t*) win->data : nullptr, EPS, m.xn, m.xn16,
                                             win_ok ? m.inj : nullptr, T, m.cs, (int) N, bo_is_bf16, r_is_f16);
                        normed = true;
                        inj_ready = win_ok;
                    } else {
                        r_to_f32();
                        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.xn, m.xn16, T, m.cs,
                                         m.xn16_lo, (int) N, bo_is_bf16);
                        normed = true;
                        inj_ready = false;
                    }
                } else {
                    r_to_f32();
                    if (combine_deferred) moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, (int) K, (int) N);
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs, (int) N, bo_is_bf16);
                    if (steered)   // --control-vector-scaled
                        strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                    inj_ready = false;
                }
                // the core's materialized checkpoints after this step's write (and LoopCD on the last pass)
                if (loop_mat) {
                    if (stp.save_anchor_after)
                        strata::gpu::copy_async(m.R_anchor, m.R, (size_t) T * D * 4, m.cs);
                    if (stp.save_mprev_after) {
                        const float eff_cd_omega = loop_req_set_ ? loop_cd_omega_ : la.cd_omega;
                        if (pass == 0 && !la.dual_coda && eff_cd_omega != 0.0f)
                            strata::gpu::copy_async(m.R_m0, m.R, (size_t) T * D * 4, m.cs);
                        if (pass == la.num_passes - 1 && !la.dual_coda && eff_cd_omega != 0.0f && m.cd_omega != nullptr)
                            strata::kernels::flash_loop::cd_hidden_per_tok(m.R, m.R_m0, m.R, m.cd_omega, (int) T, m.cs);
                        strata::gpu::copy_async(m.R_mprev, m.R, (size_t) T * D * 4, m.cs);
                    }
                }
                // the DFlash2 tap: this layer's completed output (the GR write has landed), the mean of the streams;
                // a looped core taps only its final pass
                if (!tap_next_attn_mix_ && half == 1 && tap_rows > 0 && l < (int64_t) tap_slot_.size() &&
                    tap_slot_[(size_t) l] >= 0 &&
                    strata::kernels::flash_loop::tap_pass(stp, la, loop_bypass_)) {
                    strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D,
                                                  tap_dev_ + (size_t) tap_slot_[(size_t) l] * N,
                                                  (int64_t) tap_local_.size() * N, N, (int) HC, (int) tap_rows, m.cs);
                }
                if (allow_r_f16 && !r_is_f16 && l == 1 && half == 1 && ring_done) {
                    strata::kernels::f32_to_f16_bulk(m.R, m.xn16, (int64_t) T * D, m.cs);
                    strata::gpu::copy_async(m.R, m.xn16, (size_t) T * D * 2, m.cs);
                    r_is_f16 = true;
                }
            }
        }
        r_to_f32();
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        if (stream_all && seq.size() != consumed) {
            err = "prefill: expert stream did not release every entry";
            return false;
        }
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
        }
        if (stream_all) stream_ring_head = (size_t) ring_slot(seq.size());
        if (m.stager && m.stager->failed.exchange(false)) {   // a transient source's copy_blob failed
            err = "prefill: the expert source could not copy a blob";
            return false;
        }
        stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
        if (next_ != nullptr) {
            Prefill* np = next_->local_next();
            if (np != nullptr) np->loop_cd_in_thinking_ = chunk_think_before;
            const bool bf16 = (m.hand_codec == strata::core::HandoffCodec::Bf16);
            const size_t elem_b = m.hand_elem_bytes;
            size_t row_bytes = 0, total_bytes = 0;
            if (T < 0 || !core::checked_mul_size((size_t) D, elem_b, row_bytes) ||
                !core::checked_mul_size((size_t) T, row_bytes, total_bytes)) {
                err = "prefill: handoff extent overflow";
                return false;
            }
            strata::core::HandoffPipePlan pipe_plan;
            if (!resolve_handoff_pipe_env(T, pipe_plan, err, /*auto_allow_pipe=*/true)) {
                return false;
            }
            const int hp = (int) std::min<int64_t>(pipe_plan.pieces, kHandPiecesMax);
            // Record stage-compute completion BEFORE piece copies so on_stage_chunk can run once compute finishes
            // while pieces 0..hp-1 continue transferring asynchronously to the receiver (v2 §3.1, §3.2, B04, B05).
            if (m.hand_done[hand_buf] != nullptr && !strata::gpu::event_record(m.hand_done[hand_buf], m.cs)) {
                err = std::string("prefill: hand_done event_record failed: ") + strata::gpu::last_error();
                return false;
            }
            if (bf16) {
                if (m.d_hand_bf16 == nullptr || m.d_hand_bf16_elems < (size_t) T * D) {
                    err = "prefill: missing BF16 pack buffer on sender stage";
                    return false;
                }
                strata::kernels::fp32_to_bf16_rows(m.R, m.d_hand_bf16, (size_t) T * (size_t) D, m.cs);
            }
            const void* src_dev = bf16 ? static_cast<const void*>(m.d_hand_bf16) : static_cast<const void*>(m.R);
            if (m.hand_transport == strata::core::TransportKind::SameDevice ||
                m.hand_transport == strata::core::TransportKind::Peer) {
                // Device-to-device double-buffered handoff: piece-piped when hp >= 2 (zero host copies).
                void* dst_dev = np != nullptr ? np->peer_rx_buf(hand_buf) : nullptr;
                if (dst_dev == nullptr) {
                    err = "prefill: receiver peer RX double-buffer is null";
                    return false;
                }
                bool ok = true;
                if (hp >= 2 && m.hand_pieces >= hp) {
                    for (int i = 0; ok && i < hp; ++i) {
                        const auto& rng = pipe_plan.ranges[(size_t) i];
                        if (rng.len > 0) {
                            const size_t off = (size_t) rng.begin * row_bytes;
                            const size_t nb = (size_t) rng.len * row_bytes;
                            ok = (m.hand_transport == strata::core::TransportKind::SameDevice)
                                     ? strata::gpu::copy_async(static_cast<uint8_t*>(dst_dev) + off,
                                                               static_cast<const uint8_t*>(src_dev) + off, nb, m.cs)
                                     : strata::gpu::copy_peer_async(static_cast<uint8_t*>(dst_dev) + off,
                                                                    m.hand_next_dev,
                                                                    static_cast<const uint8_t*>(src_dev) + off,
                                                                    m.device, nb, m.cs);
                        }
                        ok = ok && strata::gpu::event_record(m.hand_ev[hand_buf][i], m.cs);
                    }
                    ok = ok && strata::gpu::event_sync(m.hand_done[hand_buf]);
                } else {
                    const bool copied = (m.hand_transport == strata::core::TransportKind::SameDevice)
                                            ? strata::gpu::copy_async(dst_dev, src_dev, total_bytes, m.cs)
                                            : strata::gpu::copy_peer_async(dst_dev, m.hand_next_dev, src_dev, m.device,
                                                                           total_bytes, m.cs);
                    ok = copied && strata::gpu::stream_sync(m.cs);
                }
                if (!ok) {
                    err = std::string("prefill: the layer split's peer/device hand-off: ") + strata::gpu::last_error();
                    return false;
                }
                if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
                if (!next_->wait(err)) return false;
                HandoffBundle bundle{};
                bundle.src_buf = dst_dev;
                bundle.src_dev = m.device;
                bundle.on_device = true;
                bundle.bf16 = bf16;
                if (hp >= 2 && m.hand_pieces >= hp) {
                    bundle.landed = m.hand_ev[hand_buf];
                    bundle.ranges = pipe_plan.ranges.data();
                    bundle.pieces = hp;
                }
                if (!next_->chunk_bundle(bundle, tokens + c0, T, p0, err)) return false;
                hand_buf ^= 1;
                continue;
            }
            // Host branch (SharedPinned or DualStaging): piece-piped nonblocking overlap when T <= cap.
            const int64_t cap = std::max<int64_t>(1, m.hand_rows_cap);
            if (T <= cap) {
                auto* h_tx = static_cast<uint8_t*>(m.hand[hand_buf]);
                bool ok = true;
                if (hp >= 2 && m.hand_pieces >= hp) {
                    for (int i = 0; ok && i < hp; ++i) {
                        const auto& rng = pipe_plan.ranges[(size_t) i];
                        if (rng.len > 0) {
                            const size_t off = (size_t) rng.begin * row_bytes;
                            ok = strata::gpu::copy_async(h_tx + off, static_cast<const uint8_t*>(src_dev) + off,
                                                         (size_t) rng.len * row_bytes, m.cs);
                        }
                        ok = ok && strata::gpu::event_record(m.hand_ev[hand_buf][i], m.cs);
                    }
                    // Wait ONLY for stage compute completion (m.hand_done), NOT the D2H piece copies: the receiver
                    // thread syncs each piece event on m.device and immediately launches its H2D + BF16 unpack.
                    ok = ok && strata::gpu::event_sync(m.hand_done[hand_buf]);
                } else {
                    ok = strata::gpu::copy_async(h_tx, src_dev, total_bytes, m.cs) && strata::gpu::stream_sync(m.cs);
                }
                if (!ok) {
                    err = std::string("prefill: the layer split's hand-off: ") + strata::gpu::last_error();
                    return false;
                }
                if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
                if (!next_->wait(err)) return false;
                HandoffBundle bundle{};
                bundle.src_buf = h_tx;
                bundle.rx_host_buf = (m.hand_transport == strata::core::TransportKind::DualStaging)
                                         ? m.hand_rx_host[hand_buf]
                                         : nullptr;
                bundle.src_dev = m.device;
                bundle.on_device = false;
                bundle.bf16 = bf16;
                if (hp >= 2 && m.hand_pieces >= hp) {
                    bundle.landed = m.hand_ev[hand_buf];
                    bundle.ranges = pipe_plan.ranges.data();
                    bundle.pieces = hp;
                } else if (bundle.rx_host_buf != nullptr) {
                    std::memcpy(bundle.rx_host_buf, h_tx, total_bytes);
                    bundle.src_buf = bundle.rx_host_buf;
                    bundle.rx_host_buf = nullptr;
                }
                if (!next_->chunk_bundle(bundle, tokens + c0, T, p0, err)) return false;
                hand_buf ^= 1;
                continue;
            }
            // Halved host-buffer fallback (T > hand_rows_cap): preload all stripes into receiver's m.R first so
            // receiver compute still runs ONCE over the full logical chunk T (v2 §3.2, B05).
            if (!strata::gpu::stream_sync(m.cs)) {
                err = std::string("prefill: the layer split's hand-off: ") + strata::gpu::last_error();
                return false;
            }
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (!next_->wait(err)) return false;
            const bool can_preload_full = (np != nullptr && T <= np->max_chunk());
            for (int64_t r0 = 0; r0 < T; r0 += cap) {
                const int64_t nr = std::min(cap, T - r0);
                const size_t off = (size_t) r0 * row_bytes;
                const size_t nb = (size_t) nr * row_bytes;
                auto* h_tx = static_cast<uint8_t*>(m.hand[hand_buf]);
                if (!strata::gpu::copy_async(h_tx, static_cast<const uint8_t*>(src_dev) + off, nb, m.cs) ||
                    !strata::gpu::stream_sync(m.cs)) {
                    err = std::string("prefill: the layer split's striped hand-off: ") + strata::gpu::last_error();
                    return false;
                }
                const void* h_rx = h_tx;
                if (m.hand_transport == strata::core::TransportKind::DualStaging && m.hand_rx_host[hand_buf] != nullptr) {
                    std::memcpy(m.hand_rx_host[hand_buf], h_tx, nb);
                    h_rx = m.hand_rx_host[hand_buf];
                }
                if (can_preload_full) {
                    if (!np->stage_rx_stripe(h_rx, r0, nr, bf16, err)) return false;
                } else {
                    if (!next_->chunk_ex(h_rx, /*on_device=*/false, bf16, tokens + c0 + r0, nr, p0 + r0, err) ||
                        !next_->wait(err))
                        return false;
                }
                hand_buf ^= 1;
            }
            if (can_preload_full) {
                HandoffBundle preloaded{};
                preloaded.preloaded_in_R = true;
                if (!next_->chunk_bundle(preloaded, tokens + c0, T, p0, err) || !next_->wait(err)) return false;
            }
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (const char* dump = strata::env_get("PREFILL_DUMP_R")) {   // debug: the final residuals, every 64th
            strata::gpu::stream_sync(m.cs);                                  // position (A/B quality of this path)
            if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                std::vector<float> row((size_t) D);
                for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                    strata::gpu::copy(row.data(), m.R + t * D, (size_t) D * 4);
                    const int64_t pos = p0 + t;
                    std::fwrite(&pos, sizeof pos, 1, f);
                    std::fwrite(row.data(), 4, row.size(), f);
                }
                std::fclose(f);
            }
        }
        if (const char* dump = strata::env_get("PREFILL_DUMP_R_ALL")) {
            // draft-layer distillation data (opt-in, upstream 48d10a49): every position's final multi-stream residual
            // as BF16 (round-to-nearest-even), rows in position order, appended across chunks and requests:
            // [n][hc*n_embd]
            strata::gpu::stream_sync(m.cs);
            if (std::FILE* f = std::fopen(dump, "ab")) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    strata::gpu::copy(rows.data(), m.R + t0 * D, (size_t) (nr * D) * 4);
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    std::fwrite(out.data(), 2, (size_t) (nr * D), f);
                }
                std::fclose(f);
            }
        }
        if (on_chunk || on_stage_chunk || (on_taps && tap_rows > 0)) {
            const auto toc = Clock::now();
            if (!strata::gpu::stream_sync(m.cs)) {
                err = std::string("prefill: ") + strata::gpu::last_error();
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_taps && tap_rows > 0 && !on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
    if (next_ != nullptr && !next_->wait(err)) return false;
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (strata::env_get("DBG_NAN") != nullptr) {   // debug: the state the prompt leaves for the token path
        strata::gpu::stream_sync(m.cs);
        auto bad = [&](const float* d, int64_t n) {
            std::vector<float> h((size_t) n);
            strata::gpu::copy(h.data(), d, (size_t) n * 4);
            int64_t c = 0;
            double mx = 0;
            for (float v : h) { c += !std::isfinite(v); if (std::isfinite(v)) mx = std::max(mx, (double) std::fabs(v)); }
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) c, mx);
        };
        const int64_t last = chunks.last_rows() - 1;
        std::fprintf(stderr, "xestrata dbg: prompt end: last residual row");
        bad(m.R + last * D, D);
        if (ss.ple.ready()) { std::fprintf(stderr, "; PLE history"); bad(ss.ple.hist, (int64_t) strata::kernels::NG_HIST * D); }
        if (!ss.gdn_state_bf16) {
            std::fprintf(stderr, "; GDN state 0");
            bad(ss.gdn_state, (int64_t) 64 * 1024);
        }
        std::fprintf(stderr, "\n");
    }
    if (!strata::gpu::stream_sync(m.cs)) {
        err = std::string("prefill: ") + strata::gpu::last_error();
        return false;
    }
    // All ring reads are complete. The next request can start a new stream at slot zero.
    std::fill_n(m.stage_live, m.ring, false);
    if (m.gpu_routed_acc_dirty && m.gpu_routed_acc_dev != nullptr) {
        const size_t total = static_cast<size_t>(m.g->n_layers * m.g->n_expert);
        std::vector<int32_t> acc(total, 0);
        if (strata::gpu::copy(acc.data(), m.gpu_routed_acc_dev, total * sizeof(int32_t))) {
            if (stats_.routed.empty()) stats_.routed.assign(total, 0);
            stats_.routed_k = K;
            for (size_t i = 0; i < total; ++i) stats_.routed[i] += acc[i];
        }
        strata::gpu::memset_async(m.gpu_routed_acc_dev, 0, total * sizeof(int32_t), m.cs);
        m.gpu_routed_acc_dirty = false;
    }
    stats_.ms_total += ms_since(t_start);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double v : pt.ms) total += v;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "xestrata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "xestrata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms; at each MoE layer: the routing's sync %.0f ms, folding these marks %.0f ms "
                             "(the timing's own cost, charged to 'host grouping'), the grouping %.0f ms\n",
                     host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple, host_route_ms, host_fold_ms, host_group_ms);
    }
    if (kva_run || kva.capture) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip"
                         : kva.mode == KvaConfig::Mode::Oracle ? "oracle"
                         : kva.mode == KvaConfig::Mode::Linear ? "linear" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "xestrata prefill: KVA %s: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s%s\n",
                     kva_run ? "on" : "off (capture)", (long long) kva_split, (long long) kva_suffix,
                     (long long) kva_positions, (long long) n, (long long) kva_chunks,
                     (long long) chunks.chunk_count(), mode, only,
                     kva.capture ? ", capturing the late layers' inputs" : "");
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "xestrata prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); XESTRATA_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on) {
        // a run that was configured for KVA but read exactly says so and why, or an operator cannot tell it apart
        // from a run where the feature was never asked for (KVA runs only when STRATA_KVA=1 asked for it)
        if (kva_why_not == kKvaShapeReason)
            std::fprintf(stderr, "xestrata prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (XESTRATA_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "xestrata prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    if (strata::env_get("STATE_HASH_GDN") != nullptr) {   // debug: the GDN states as the prompt path leaves them
        strata::gpu::stream_sync(m.cs);
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {   // the GDN layers this session owns
            strata::gpu::copy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size());
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "xestrata prefill: GDN_HASH %s\n", line.c_str());
    }
    return true;
}

// ============================================================================================================
// Layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1, upstream #3976 after vizdatom's #1670).
//
// The default prompt path reads a chunk through all the stage's layers, so every chunk streams every routed expert of
// every layer to the GPU again: what bounds a prompt on a card whose experts do not fit, with a small chunk.  This
// path reads a SUPER-CHUNK of S tokens layer by layer instead: for layer l it runs each sub-chunk (a chunk of the
// default path's size) through the attention half, the FFN half's hyper-connection read, the router and the shared
// expert (in order, so the GDN / QSA / PLE state advance exactly as in the default path), parks what the experts need
// (the FFN input rows, the routing, the shared expert's part of the output) and then runs the layer's experts ONCE for
// all S tokens: each routed expert is staged once, its rows of every sub-chunk computed in one group, and the results
// added per token into the super-chunk's accumulator.  The FFN half's hyper-connection write of layer l runs at the
// start of the sub-chunk's layer l + 1 (or in the final pass).  The experts' traffic drops by about S / chunk.
//
// The residual rows of the super-chunk live in VRAM when they fit (STRATA_PREFILL_LM_R=vram) or in pinned host
// memory, copied in and out per sub-chunk and layer (host).  Only the experts' sum differs from the default path: it
// is added per expert group in the groups' order, not in the router's k order (FP32 rounding), the products run on
// other row groupings.  on_chunk reports every sub-chunk in order from the final pass; while it reports one before the super-chunk's end,
// layer_major_mid() is true (the session state is the super-chunk's end: no checkpoint).  On a layer split (upstream
// 6eff377a7) each stage runs its own layers over the same super-chunk and hands its final rows to the next stage, which
// reads that super-chunk on a thread while this stage reads its next one.  Off unless
// STRATA_PREFILL_LAYER_MAJOR=1: where it pays (a card whose experts are streamed, a small chunk) is measured first.
namespace {
enum class LmMode { Off, Auto, Force };
LmMode lm_mode() {
    static const LmMode v = [] {
        const char* e = strata::env_get("PREFILL_LAYER_MAJOR");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "auto") == 0) return LmMode::Auto;
        if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) return LmMode::Off;
        if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0) return LmMode::Force;
        return std::strtol(e, nullptr, 10) != 0 ? LmMode::Force : LmMode::Off;
    }();
    return v;
}
bool lm_even_env() {   // even super-chunks (STRATA_PREFILL_LM_EVEN=0: the largest that fits, then the rest)
    static const bool v = [] { const char* e = strata::env_get("PREFILL_LM_EVEN"); return !(e && e[0] == '0'); }();
    return v;
}
int64_t lm_tokens_env() {   // the super-chunk's target size (0: the default)
    static const int64_t v = [] {
        const char* e = strata::env_get("PREFILL_LM_TOKENS");
        return e ? (int64_t) std::strtoll(e, nullptr, 10) : (int64_t) 0;
    }();
    return v;
}
int lm_r_env() {            // 0 auto, 1 vram, 2 host
    static const int v = [] {
        const char* e = strata::env_get("PREFILL_LM_R");
        if (!e) return 0;
        return std::strcmp(e, "vram") == 0 ? 1 : std::strcmp(e, "host") == 0 ? 2 : 0;
    }();
    return v;
}
// VRAM left free while a prompt runs (the verify windows, the driver): STRATA_PREFILL_LM_MARGIN_MIB, 96 MiB unset
int64_t lm_margin_bytes(bool mix_mode = false) {
    static const int64_t env_mib = [] {
        const char* e = strata::env_get("PREFILL_LM_MARGIN_MIB");
        return e ? (int64_t) std::strtoll(e, nullptr, 10) : (int64_t) -1;
    }();
    if (env_mib >= 0) return env_mib << 20;
    // On HIP, leave 256 MiB so PrefillVramBudget, GDN probes, and hipBLASLt do not hit hipErrorOutOfMemory while
    // layer-major R in VRAM holds the super-chunk workspace.
    if (strata::core::Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_hip)
        return (int64_t) 256 << 20;
    // MIX1 pre-allocates its scratch region and PCIe stream slab before prefill, so 64 MiB headroom suffices and lets
    // 8K+ prompts fit R in VRAM as a single super-chunk under tight VRAM budgets (avoiding 25+ GB of R PCIe traffic).
    return (mix_mode ? (int64_t) 64 : (int64_t) 96) << 20;
}
constexpr int64_t kLmDefaultTokens = 8192;
constexpr int64_t kLmDefaultMixTokens = 16384;
// the device tables of one layer, in int32s: row_tok (rows) | bounds (2 E) | u_tok (rows) | u_off (rows + E) |
// u_rows (rows) | u_w (rows), E = the most entries a layer can split into
int64_t lm_entries_max(int64_t n_expert, int64_t rows, int64_t G) { return n_expert + rows / std::max<int64_t>(G, 1) + 2; }
int64_t lm_table_ints(int64_t n_expert, int64_t rows, int64_t G) { return 5 * rows + 3 * lm_entries_max(n_expert, rows, G); }
// The rows of one expert group (Xq, GU, H, Hq, Dm hold a group's): the int8 products' capped group scratch where every
// layer takes them (mmq_group_rows_cap), else the chunk's rows
int64_t lm_group_rows(int64_t T) {
    const MmqPlan& mp = mmq_plan();
    return mp.any && !mp.fallback ? mmq_group_rows_cap((size_t) T) : T * kModelK;
}
}  // namespace

void Prefill::lm_release() {
    Impl& m = *impl_;
    if (m.lm.dev) {
        const core::OnDevice on_device(m.device);
        strata::gpu::stream_sync(m.cs);
        strata::gpu::stream_sync(m.copy);
        if (m.lm.borrowed) {
            // Restore displaced expert cache slots before returning control so m.host_res stays exact.
            if (m.cache != nullptr && m.src != nullptr && !m.lm.displaced.empty()) {
                const auto& lay = strata::kernels::cpu::expert_layout();
                uint8_t* bounce = nullptr;
                for (const auto& d : m.lm.displaced) {
                    const size_t nb = (size_t) lay.blob_bytes(d.layer, d.expert);
                    auto* dst = const_cast<uint8_t*>(m.cache->device_slot(d.slot));
                    const bool tr = m.src->transient(d.layer, d.expert);
                    const uint8_t* hb = tr ? nullptr : m.src->blob(d.layer, d.expert);
                    const bool direct = hb != nullptr && !tr && m.src->pinned(d.layer, d.expert);
                    if (direct) {
                        strata::gpu::copy_async(dst, hb, nb, m.copy);
                    } else {
                        if (bounce == nullptr) (void) strata::gpu::alloc_host(&bounce, std::max<size_t>((size_t) lay.max_blob, 256));
                        if (bounce != nullptr) {
                            bool ok_rd = hb != nullptr;
                            if (ok_rd) std::memcpy(bounce, hb, nb);
                            else ok_rd = m.src->copy_blob(d.layer, d.expert, bounce);
                            if (ok_rd) {
                                strata::gpu::copy_async(dst, bounce, nb, m.copy);
                                strata::gpu::stream_sync(m.copy);
                            }
                        } else if (hb != nullptr) {
                            strata::gpu::copy(dst, hb, nb);
                        }
                    }
                }
                strata::gpu::stream_sync(m.copy);
                if (bounce != nullptr) strata::gpu::free(bounce);
            }
        } else {
            strata::gpu::free(m.lm.dev);
        }
    }
    if (m.lm.hand_peer_held && m.device >= 0 && m.lm.hand_next_dev >= 0) {
        strata::gpu::disable_peer_access(m.device, m.lm.hand_next_dev);
        m.lm.hand_peer_held = false;
    }
    m.lm.dev = nullptr;
    m.lm.borrowed = false;
    m.lm.borrow_lo = m.lm.borrow_hi = -1;
    m.lm.displaced.clear();
    m.lm.mixed = m.lm.acc = m.lm.inj = m.lm.R = m.lm.w = m.lm.R2 = nullptr;
    m.lm.mixed_h = nullptr;
    m.lm.ids = m.lm.tab = m.lm.steps_dev = m.lm.tok_dev = nullptr;
    m.lm.grp_gu = m.lm.grp_d = nullptr;
    m.lm.R_in_dev = nullptr;
    m.lm.R_bf16 = nullptr;
    m.lm.R_in = nullptr;
    m.lm.R_in_on_device = false;
    m.lm.R_in_bf16 = false;
    m.lm.S = 0;
}

int64_t Prefill::lm_prepare(int64_t n, std::string& why, int64_t cap) {
    Impl& m = *impl_;
    if (m.g == nullptr) { why = "not initialized"; return 0; }
    const core::ModelGeometry& g = *m.g;
    const int64_t N = g.n_embd, D = g.hc_dim();
    const int64_t NE = g.n_expert;
    // a layer split: each stage runs its own layers over the same super-chunk and hands its rows to the next one
    // (lm_prepare_chain), which it drives itself: only a next stage in this process
    const bool split = stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr;
    if (hand_in_ != nullptr) { why = "a layer split's chunk hand-off is in use"; return 0; }
    if (next_ != nullptr && lm_next() == nullptr) { why = "the next stage of the layer split is not in this process"; return 0; }
    // the PLE block (layer 1) reads the token history: on a split it runs in a first stage that holds layers 0 and 1
    // (a later stage never reaches it; upstream c6f6db857)
    if (split && m.ss->ple.ready() && stage_lb_ <= 1 && !(stage_lb_ == 0 && stage_le_ >= 2)) {
        why = "a layer split whose PLE layer is not in the first stage";
        return 0;
    }
    if (helper_ != nullptr) { why = "a helper GPU's expert share"; return 0; }
    if (embd_rows != nullptr) { why = "an image prompt"; return 0; }
    // KVA's approximate late layers have no layer-major form: a prompt that wants them reads chunk-major (upstream 0.2.7)
    if (kva_config().on) { why = "XESTRATA_KVA is on"; return 0; }
    // the default path's debug dump of every row has no layer-major form
    if (strata::env_get("PREFILL_DUMP_R_ALL")) { why = "a row debug dump (XESTRATA_PREFILL_DUMP_R_ALL)"; return 0; }
    const bool mix_mode = (m.mix_moe != nullptr);
    const MmqPlan& mp = mmq_plan();
    int64_t n_mmq = 0;
    if (mix_mode) {
        if (!m.mix_moe->loaded()) { why = "the MIX1 loader is not loaded"; return 0; }
    } else {
        if ((int64_t) mp.layer.size() < g.n_layers) { why = "the expert plan has fewer layers than the model"; return 0; }
        for (const auto& f : strata::kernels::cpu::expert_layout().fmt)   // swiglu_tails is the chunk-major path's
            if (f.tail_off != 0) { why = "NVFP4 experts (their tail scales)"; return 0; }
        // each layer's experts on the int8 products, or on the FP16 path (a type they lack, mixed R1Q2, Hadamard-folded,
        // or a layer whose experts average more rows than this GPU's int8 products win at: int8_rows_below); the buffers each
        // one needs
        const strata::kernels::cpu::ExpertLayout& lay_chk = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const bool had = lay_chk.native && (lay_chk.fmt[(size_t) l].had_gu || lay_chk.fmt[(size_t) l].had_d);
            if (!lay_chk.mixed() && !had && mp.layer[(size_t) l]) ++n_mmq;
        }
        if (n_mmq > 0 && (!m.Xq || !m.H || !m.Hq || !m.ids_identity || !m.mmq_ctx)) { why = "the int8 products' buffers are missing"; return 0; }
        if ((n_mmq < g.n_layers || chunk_needs_fallback((size_t) m.T, g.n_expert, mp)) &&
            (!m.Xs || !m.Hh || !m.dq_gu || !m.dq_d)) {
            why = "the FP16 expert path's buffers are missing";
            return 0;
        }
        if (!m.GU || !m.Dm) { why = "the MoE buffers are missing"; return 0; }
    }
    // (an explicit STRATA_PREFILL_LM_TOKENS may be one chunk: the A/B against the default path, experts aside)
    const int64_t min_s = lm_tokens_env() > 0 ? m.T : 2 * m.T;
    if (n < min_s) { why = "a short prompt"; return 0; }
    const int64_t want = lm_tokens_env() > 0 ? lm_tokens_env() : (mix_mode ? kLmDefaultMixTokens : kLmDefaultTokens);
    int64_t S = std::max<int64_t>(min_s, want / m.T * m.T);
    S = std::min<int64_t>(S, (n + m.T - 1) / m.T * m.T);
    if (cap > 0) {
        if (cap % m.T != 0 || cap < min_s) { why = "the layer split's stages read different chunks"; return 0; }
        S = std::min(S, cap);
    }
    const int64_t G = mix_mode ? 0 : lm_group_rows(m.T);
    const int64_t K = m.K;
    // the int8 products' group buffers, where this chunk's layout has none (a chunk below STREAM_ALL_MIN reads its
    // experts in the MMQ ring instead)
    const uint64_t grp_bytes = (!mix_mode && n_mmq > 0 && m.grp_gu == nullptr)
                                   ? (uint64_t) MMQ_GROUP * (mp.gu_max + mp.d_max) + 512 : 0;
    const strata::core::HandoffCodec lm_codec = strata::core::resolve_handoff_codec();
    const bool lm_bf16 = (lm_codec == strata::core::HandoffCodec::Bf16) && (next_ != nullptr || stage_lb_ > 0);
    const size_t lm_eb = (lm_codec == strata::core::HandoffCodec::Bf16) ? 2u : 4u;
    const uint64_t lm_bf16_bytes = lm_bf16 ? ((uint64_t) m.T * D * 2ull + 256ull) : 0ull;
    const uint64_t meta_per = (uint64_t) (strata::kernels::kStepCount + 1) * 4;
    const auto dev_bytes = [&](int64_t s, bool r_dev) {
        const uint64_t peer_in_bytes = (stage_lb_ > 0 && lm_peer_rx_) ? ((uint64_t) s * D * lm_eb + 256ull) : 0ull;
        if (mix_mode) {
            const uint64_t per = (uint64_t) (2 * N + HC + 2 * K) * 4 + meta_per + (r_dev ? (uint64_t) D * 4 : 0);
            return (uint64_t) s * per + 4608 + (r_dev ? 0 : (uint64_t) m.T * D * 4 + 256) + peer_in_bytes + lm_bf16_bytes;
        }
        const uint64_t per =
            (uint64_t) (2 * N + HC + 2 * K) * 4 + meta_per + (uint64_t) N * 2 + (r_dev ? (uint64_t) D * 4 : 0);
        return (uint64_t) s * per + (uint64_t) lm_table_ints(NE, s * K, G) * 4 + 4608 + grp_bytes +
               (r_dev ? 0 : (uint64_t) m.T * D * 4 + 256) + peer_in_bytes + lm_bf16_bytes;
    };
    // Pre-allocate GDN chunked-scan scratch (~13 MiB) inside PrefillVramBudget before lb.dev consumes free VRAM,
    // because PrefillVramBudget enforces a 128 MiB reserve for AuxGdnChunk on first acquire; starving it here forces
    // every GDN layer onto the slow token-by-token fallback.
    if (g.ssm_k_heads > 0 && g.ssm_v_heads > 0 && m.cs != nullptr) {
        const core::OnDevice on_dev(m.device);
        (void) gdn_chunk_prepare(core::Runtime::get().stream(m.cs), g.ssm_k_heads, g.ssm_v_heads, m.T);
    }
    size_t free_b = 0, total_b = 0;
    if (!strata::gpu::mem_info(&free_b, &total_b)) { why = "the free VRAM is not known"; return 0; }
    int64_t lm_margin = lm_margin_bytes(mix_mode);
    // Keep room for TwIdxStage (FP32 pooled) + BF16 selection scratch when Twindex is active so lb.dev never starves
    // qsa_select_prefill into decode-sized TwindexEngine::select_const_steps.
    if (m.ss != nullptr && m.ss->qsa_states != nullptr && m.max_blocks > 0) {
        bool has_tw = false;
        for (int64_t qi = 0; qi < g.n_qsa_layers(); ++qi) {
            const auto& qst = m.ss->qsa_states[qi];
            if (qst.twindex != nullptr && qst.twindex_layer >= 0) { has_tw = true; break; }
        }
        if (has_tw) {
            const int64_t tw_need = m.max_blocks * g.idx_key_dim * 6 + (int64_t{24} << 20);
            lm_margin = std::max<int64_t>(lm_margin, ((mix_mode ? int64_t{64} : int64_t{96}) << 20) + tw_need);
        }
    }
    const int64_t room = (int64_t) free_b - lm_margin;
    m.lm.free_mib = (int64_t) (free_b >> 20);
    auto fit_room = [&](int64_t avail, bool r_dev_flag) {   // the largest super-chunk (a multiple of the chunk) that fits `avail`
        int64_t s = S;
        while (s >= min_s && (int64_t) dev_bytes(s, r_dev_flag) > avail) s -= m.T;
        return s >= min_s ? s : (int64_t) 0;
    };
    const int mode = lm_r_env();
    auto choose_in = [&](int64_t avail, bool& r_dev_out) -> int64_t {
        if (mode == 1) { r_dev_out = true; return fit_room(avail, true); }
        if (mode == 2) { r_dev_out = false; return fit_room(avail, false); }
        const int64_t sv = fit_room(avail, true);
        if (sv == S) { r_dev_out = true; return sv; }
        const int64_t sh = fit_room(avail, false);
        if (mix_mode && sv > 0) {
            if (sh <= sv) { r_dev_out = true; return sv; }
            // Compare total PCIe traffic: R in VRAM avoids 2 * L * n * D * 4 bytes of H2D+D2H residual streaming,
            // which usually outweighs one extra CPU-expert pass across super-chunks.
            const uint64_t kv = (uint64_t) ((n + sv - 1) / sv);
            const uint64_t kh = (uint64_t) ((n + sh - 1) / sh);
            const uint64_t cpu_b = m.mix_moe->moe_cpu_bytes();
            const uint64_t r_xfer =
                2ull * (uint64_t) std::max<int64_t>(1, stage_le_ - stage_lb_) * (uint64_t) n * (uint64_t) D * 4ull;
            if (kv * cpu_b <= kh * cpu_b + r_xfer) { r_dev_out = true; return sv; }
        }
        r_dev_out = false;
        return sh;
    };
    bool r_dev = false;
    int64_t s_use = choose_in(room, r_dev);
    // On a single-stage prompt, apply even super-chunk rounding BEFORE alloc_device so drivers that retain freed
    // device allocations (e.g. Level Zero) do not fail a release-and-reallocate pass in lm_prepare_chain().
    if (!split && cap == 0 && lm_even_env() && s_use > 0) {
        const int64_t k = (n + s_use - 1) / s_use;
        const int64_t even = ((n + k - 1) / k + m.T - 1) / m.T * m.T;
        if (k >= 2 && even >= min_s && even < s_use) {
            s_use = even;
            if (mode == 0 && !r_dev && fit_room(room, true) >= s_use) r_dev = true;
        }
    }
    // Borrowed workspace (small VRAM): when free VRAM cannot hold a super-chunk (or gpu::alloc_device fails), borrow
    // contiguous trailing slots from the expert cache (below any chunk-major loan) and restore them in lm_release().
    bool use_borrow = false;
    int64_t borrow_lo = -1, borrow_hi = -1;
    auto find_borrow_range = [&](int64_t& out_lo_min, int64_t& out_hi, int64_t& out_avail) -> bool {
        if (m.cache == nullptr || m.src == nullptr || m.cache->slots() < 2) return false;
        const int64_t n_slots = m.cache->slots();
        const int64_t piece0 = m.cache->last_piece_first();
        int64_t hi = n_slots;
        if (m.borrowed && m.borrow_base != nullptr) {
            hi = -1;
            for (int64_t s = piece0; s < n_slots; ++s) {
                if (m.cache->device_slot((int32_t) s) == m.borrow_base) { hi = s; break; }
            }
            if (hi <= piece0) return false;
        }
        const int64_t pct = std::clamp<int64_t>(lend_pct(65), 1, 95);
        const int64_t lo_min = std::max({n_slots - n_slots * pct / 100, std::min<int64_t>(64, n_slots / 2), piece0});
        if (hi <= lo_min) return false;
        const uint64_t span = (uint64_t) (m.cache->bytes_of(hi) - m.cache->bytes_of(lo_min));
        const uint8_t* p0 = m.cache->device_slot((int32_t) lo_min);
        const uint8_t* p1 = m.cache->device_slot((int32_t) (hi - 1));
        if (p0 == nullptr || p1 == nullptr || p1 < p0 ||
            (uint64_t) (p1 - p0) != (uint64_t) (m.cache->bytes_of(hi - 1) - m.cache->bytes_of(lo_min)))
            return false;
        out_lo_min = lo_min;
        out_hi = hi;
        out_avail = (int64_t) span;
        return true;
    };
    auto pick_borrow = [&]() -> bool {
        int64_t lo_min = 0, hi = 0, avail = 0;
        if (!find_borrow_range(lo_min, hi, avail)) return false;
        bool rd = false;
        const int64_t sb = choose_in(avail, rd);
        if (sb <= 0) return false;
        const uint64_t need = dev_bytes(sb, rd);
        int64_t lo = hi;
        while (lo > lo_min && (uint64_t) (m.cache->bytes_of(hi) - m.cache->bytes_of(lo)) < need) --lo;
        if ((uint64_t) (m.cache->bytes_of(hi) - m.cache->bytes_of(lo)) < need) return false;
        s_use = sb;
        r_dev = rd;
        borrow_lo = lo;
        borrow_hi = hi;
        use_borrow = true;
        return true;
    };
    if (s_use <= 0 && !pick_borrow()) {
        why = "no VRAM for a super-chunk (" + std::to_string(free_b >> 20) + " MiB free)";
        return 0;
    }
    Impl::LmBufs& lb = m.lm;
    // pinned host: the routing's copy, the tables (non-MIX1), and (host mode) the residual rows
    auto host_grow = [](int32_t*& p, size_t& have, size_t want_n) -> bool {
        if (have >= want_n) return true;
        if (p) strata::gpu::free(p);
        p = nullptr;
        have = 0;
        if (force_pageable() || !strata::gpu::alloc_host(&p, want_n * 4)) { p = nullptr; return false; }
        have = want_n;
        return true;
    };
    auto ensure_host_for_s = [&](int64_t s_cur, bool r_dev_cur) -> bool {
        if (!mix_mode) {
            const size_t idsw = (size_t) (2 * s_cur * K), tab = (size_t) lm_table_ints(NE, s_cur * K, G);
            if (!host_grow(lb.idsw_host, lb.idsw_host_n, idsw) || !host_grow(lb.tab_host, lb.tab_host_n, tab)) {
                why = "no pinned RAM for the routing tables";
                return false;
            }
        }
        if (!r_dev_cur) {
            int32_t* rh = reinterpret_cast<int32_t*>(lb.R_host);
            const bool got = host_grow(rh, lb.R_host_n, (size_t) s_cur * D);
            lb.R_host = reinterpret_cast<float*>(rh);
            if (!got) { why = "no pinned RAM for the residual rows"; return false; }
        }
        return true;
    };
    while (!ensure_host_for_s(s_use, r_dev)) {
        const int64_t halved = ((s_use / 2) / m.T) * m.T;
        if (halved < min_s || halved >= s_use) return 0;
        s_use = halved;
    }
    const uint64_t bytes = dev_bytes(s_use, r_dev);
    void* d = use_borrow ? nullptr : strata::gpu::alloc_device((size_t) bytes);
    if (!use_borrow && d == nullptr && pick_borrow()) {
        // Re-check host tables if borrow chose a smaller/different s_use or host mode.
        while (!ensure_host_for_s(s_use, r_dev)) {
            const int64_t halved = ((s_use / 2) / m.T) * m.T;
            if (halved < min_s || halved >= s_use) return 0;
            s_use = halved;
        }
    }
    if (use_borrow) {
        d = const_cast<uint8_t*>(m.cache->device_slot((int32_t) borrow_lo));
        lb.borrowed = true;
        lb.borrow_lo = (int32_t) borrow_lo;
        lb.borrow_hi = (int32_t) borrow_hi;
        lb.displaced.clear();
        if (m.host_res != nullptr) {
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < NE; ++e) {
                    const int32_t sl = m.host_res[(size_t) l * (size_t) NE + (size_t) e];
                    if (sl >= borrow_lo && sl < borrow_hi)
                        lb.displaced.push_back({(int32_t) l, (int32_t) e, sl});
                }
        }
    }
    if (d == nullptr) {
        why = "the super-chunk's buffers (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return 0;
    }
    lb.dev = d;
    uint8_t* q = static_cast<uint8_t*>(d);
    auto carve_b = [&](size_t b) { uint8_t* p = q; q += (b + 255) & ~(size_t) 255; return p; };
    lb.mixed = reinterpret_cast<float*>(carve_b((size_t) s_use * N * 4));
    lb.acc = reinterpret_cast<float*>(carve_b((size_t) s_use * N * 4));
    lb.mixed_h = mix_mode ? nullptr : reinterpret_cast<uint16_t*>(carve_b((size_t) s_use * N * 2));
    lb.inj = reinterpret_cast<float*>(carve_b((size_t) s_use * HC * 4));
    lb.ids = reinterpret_cast<int32_t*>(carve_b((size_t) s_use * K * 4));
    lb.w = reinterpret_cast<float*>(carve_b((size_t) s_use * K * 4));
    const bool have_steps_host = host_grow(lb.steps_host, lb.steps_host_n, (size_t) s_use * strata::kernels::kStepCount);
    const bool have_tok_host = host_grow(lb.tok_host, lb.tok_host_n, (size_t) s_use);
    lb.steps_dev = have_steps_host ? reinterpret_cast<int32_t*>(carve_b((size_t) s_use * strata::kernels::kStepCount * 4))
                                   : nullptr;
    lb.tok_dev = have_tok_host ? reinterpret_cast<int32_t*>(carve_b((size_t) s_use * 4)) : nullptr;
    lb.R = r_dev ? reinterpret_cast<float*>(carve_b((size_t) s_use * D * 4)) : nullptr;
    if (!mix_mode) {
        const size_t tab_final = (size_t) lm_table_ints(NE, s_use * K, G);
        lb.tab = reinterpret_cast<int32_t*>(carve_b(tab_final * 4));
        lb.tab_n = tab_final;
    } else {
        lb.tab = nullptr;
        lb.tab_n = 0;
    }
    lb.R2 = r_dev ? nullptr : reinterpret_cast<float*>(carve_b((size_t) m.T * D * 4));
    lb.R_in_dev = (stage_lb_ > 0 && lm_peer_rx_) ? static_cast<void*>(carve_b((size_t) s_use * D * lm_eb)) : nullptr;
    lb.R_bf16 = lm_bf16 ? reinterpret_cast<uint16_t*>(carve_b((size_t) m.T * D * 2)) : nullptr;
    if (!mix_mode && grp_bytes > 0) {
        lb.grp_gu = carve_b((size_t) MMQ_GROUP * mp.gu_max);
        lb.grp_d = carve_b((size_t) MMQ_GROUP * mp.d_max);
    } else {
        lb.grp_gu = nullptr;
        lb.grp_d = nullptr;
    }
    lb.hand_codec = lm_codec;
    lb.hand_elem_bytes = lm_eb;
    for (int b = 0; b < 2; ++b)
        for (strata::gpu::Event** e : {&lb.ev_in[b], &lb.ev_done[b], &lb.ev_out[b]})
            if (*e == nullptr && !strata::gpu::event_create(e)) {
                *e = nullptr;
                why = "the copy events";
                lm_release();
                return 0;
            }
    if (lb.ev_meta == nullptr && !strata::gpu::event_create(&lb.ev_meta)) {
        lb.ev_meta = nullptr;
        why = "the metadata copy event";
        lm_release();
        return 0;
    }
    lb.r_dev = r_dev;
    lb.S = s_use;
    return s_use;
}

// A layer split: every stage gets the same super-chunk (the smallest any of them fits), re-sized until they agree.
int64_t Prefill::lm_prepare_chain(int64_t n, std::string& why) {
    for (Prefill* p = this; p != nullptr; p = p->lm_next()) {
        if (p->lm_next_run_.valid()) { why = "a layer split's hand-off is in flight"; return 0; }
        // the layer-major walk has no D / U stage around the experts
        if (p->impl_ && p->impl_->latent_) { why = "a latent MoE pack (Edge0)"; return 0; }
    }
    // a later stage's hand_in_ still points at the last chunk a chunk-major prompt handed it (run_impl never clears it):
    // with no hand-off in flight that is stale, not in use (upstream e7318fa23)
    for (Prefill* p = lm_next(); p != nullptr; p = p->lm_next()) {
        p->hand_in_ = nullptr;
        p->hand_ev_ = nullptr;
        p->hand_pieces_ = 0;
    }
    auto named = [](const Prefill* p, std::string& w) {
        w = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + w;
    };
    const strata::core::HandoffCodec lm_codec = strata::core::resolve_handoff_codec();
    const size_t lm_eb = (lm_codec == strata::core::HandoffCodec::Bf16) ? 2u : 4u;
    const int64_t D = (impl_ && impl_->g) ? impl_->g->hc_dim() : 0;
    // Choose per-boundary transport via select_transport (never alias R_out across distinct devices/backends).
    for (Prefill* p = this; p != nullptr; p = p->lm_next()) p->lm_peer_rx_ = false;
    for (Prefill* p = this; p->lm_next() != nullptr; p = p->lm_next()) {
        Prefill* nx = p->lm_next();
        Impl::LmBufs& plb = p->impl_->lm;
        plb.hand_codec = lm_codec;
        plb.hand_elem_bytes = lm_eb;
        plb.hand_next_dev = nx->impl_->device;
        size_t probe_b = 0;
        if (!core::checked_mul_size((size_t) p->impl_->T, (size_t) D * lm_eb, probe_b)) {
            why = "layer-major handoff size overflow";
            return 0;
        }
        strata::core::TransportSelection sel;
        std::string sel_err;
        if (!strata::core::select_transport(p->impl_->device, nx->impl_->device, probe_b, sel, sel_err)) {
            why = "layer-major transport probe failed: " + sel_err;
            return 0;
        }
        plb.hand_transport = sel.kind;
        if (sel.kind == strata::core::TransportKind::SameDevice || sel.kind == strata::core::TransportKind::Peer) {
            nx->lm_peer_rx_ = true;
        }
    }
    auto wire = [&](int64_t s_agreed, std::string& werr) -> bool {
        for (Prefill* p = this; p->lm_next() != nullptr; p = p->lm_next()) {
            Prefill* nx = p->lm_next();
            Impl::LmBufs& plb = p->impl_->lm;
            Impl::LmBufs& nlb = nx->impl_->lm;
            size_t row_b = 0, need_b = 0;
            if (!core::checked_mul_size((size_t) D, lm_eb, row_b) ||
                !core::checked_mul_size((size_t) s_agreed, row_b, need_b)) {
                werr = "layer-major handoff byte size overflow";
                return false;
            }
            const bool bf16 = (lm_codec == strata::core::HandoffCodec::Bf16);
            if (plb.hand_transport == strata::core::TransportKind::SameDevice ||
                plb.hand_transport == strata::core::TransportKind::Peer) {
                bool peer_ok = (nlb.R_in_dev != nullptr);
                if (peer_ok && plb.hand_transport == strata::core::TransportKind::Peer) {
                    if (strata::gpu::enable_peer_access(p->impl_->device, nx->impl_->device)) {
                        plb.hand_peer_held = true;
                    } else {
                        peer_ok = false;
                    }
                }
                if (peer_ok) {
                    nlb.R_in = nlb.R_in_dev;
                    nlb.R_in_on_device = true;
                    nlb.R_in_bf16 = bf16;
                    continue;
                }
                plb.hand_transport = (strata::core::shared_pinned_on() && p->impl_->device != nx->impl_->device)
                                         ? strata::core::TransportKind::SharedPinned
                                         : strata::core::TransportKind::DualStaging;
            }
            if (plb.hand_transport == strata::core::TransportKind::SharedPinned) {
                if (plb.R_out_owned && plb.R_out != nullptr) {
                    const core::OnDevice on_tx(p->impl_->device);
                    strata::gpu::free(plb.R_out);
                    plb.R_out = nullptr;
                    plb.R_out_owned = false;
                    plb.R_out_bytes = 0;
                }
                bool sp_ok = plb.R_out_shared.bytes() >= need_b;
                std::string sp_err;
                if (!sp_ok) {
                    sp_ok = plb.R_out_shared.alloc(need_b, {p->impl_->device, nx->impl_->device}, sp_err);
                }
                if (sp_ok) {
                    plb.R_out = plb.R_out_shared.data();
                    plb.R_out_bytes = need_b;
                    plb.R_out_owned = false;
                    nlb.R_in = plb.R_out_shared.data();
                    nlb.R_in_on_device = false;
                    nlb.R_in_bf16 = bf16;
                    continue;
                }
                std::string rel_err;
                (void) plb.R_out_shared.release_checked(rel_err);
                plb.hand_transport = strata::core::TransportKind::DualStaging;
            }
            // DualStaging: sender owns R_out on sender device, receiver owns R_in_own on receiver device.
            if (plb.hand_transport == strata::core::TransportKind::DualStaging) {
                if (plb.R_out_shared.data() != nullptr) {
                    std::string rel_err;
                    (void) plb.R_out_shared.release_checked(rel_err);
                    if (!plb.R_out_owned) plb.R_out = nullptr;
                }
                {
                    const core::OnDevice on_tx(p->impl_->device);
                    if (!plb.R_out_owned || plb.R_out_bytes < need_b) {
                        if (plb.R_out_owned && plb.R_out != nullptr) strata::gpu::free(plb.R_out);
                        plb.R_out = nullptr;
                        plb.R_out_owned = false;
                        plb.R_out_bytes = 0;
                        if (force_pageable() || !strata::gpu::alloc_host(&plb.R_out, need_b)) {
                            werr = "no pinned RAM for layer-major sender hand-off rows";
                            return false;
                        }
                        plb.R_out_owned = true;
                        plb.R_out_bytes = need_b;
                    }
                }
                {
                    const core::OnDevice on_rx(nx->impl_->device);
                    if (nlb.R_in_own == nullptr || nlb.R_in_own_bytes < need_b) {
                        if (nlb.R_in_own != nullptr) strata::gpu::free(nlb.R_in_own);
                        nlb.R_in_own = nullptr;
                        nlb.R_in_own_bytes = 0;
                        if (force_pageable() || !strata::gpu::alloc_host(&nlb.R_in_own, need_b)) {
                            werr = "no pinned RAM for layer-major receiver hand-off rows";
                            return false;
                        }
                        nlb.R_in_own_bytes = need_b;
                    }
                }
                nlb.R_in = nlb.R_in_own;
                nlb.R_in_on_device = false;
                nlb.R_in_bf16 = bf16;
            }
        }
        return true;
    };
    const int64_t T_min_s = lm_tokens_env() > 0 ? impl_->T : 2 * impl_->T;
    int64_t cap = 0;
    for (int round = 0; round < 6; ++round) {
        bool same = true;
        for (Prefill* p = this; p != nullptr; p = p->lm_next()) {
            Impl::LmBufs& lb = p->impl_->lm;
            if (lb.S > 0 && lb.S == cap) continue;
            if (lb.S > 0) p->lm_release();
            int64_t s = p->lm_prepare(n, why, cap);
            if (s <= 0 && p->lm_peer_rx_) {
                // Degrade peer RX to host transport if device RX buffer did not fit.
                p->lm_peer_rx_ = false;
                for (Prefill* q = this; q != nullptr && q->lm_next() != nullptr; q = q->lm_next()) {
                    if (q->lm_next() == p && q->impl_->lm.hand_transport == strata::core::TransportKind::Peer) {
                        q->impl_->lm.hand_transport = strata::core::shared_pinned_on()
                                                          ? strata::core::TransportKind::SharedPinned
                                                          : strata::core::TransportKind::DualStaging;
                    }
                }
                s = p->lm_prepare(n, why, cap);
            }
            if (s <= 0) {
                if (p != this) named(p, why);
                lm_release_chain();
                return 0;
            }
            if (cap > 0 && s != cap) same = false;
            cap = s;
        }
        if (same) {
            const int64_t T = impl_->T;
            const int64_t k = (n + cap - 1) / cap;
            const int64_t even = ((n + k - 1) / k + T - 1) / T * T;
            int64_t final_s = cap;
            if (k >= 2 && even < cap && even >= T_min_s && lm_even_env()) {
                bool ok_even = true;
                for (Prefill* p = this; p != nullptr; p = p->lm_next()) {
                    p->lm_release();
                    if (p->lm_prepare(n, why, even) != even) {
                        if (p != this) named(p, why);
                        ok_even = false;
                        break;
                    }
                }
                if (!ok_even) {
                    lm_release_chain();
                    return 0;
                }
                final_s = even;
            }
            if (wire(final_s, why)) return final_s;
            // Host handoff allocation failed: halve super-chunk in m.T multiples down to min_s, else fallback to chunk-major.
            const int64_t next_cap = ((final_s / 2) / T) * T;
            lm_release_chain();
            if (next_cap < T_min_s || next_cap >= final_s) return 0;
            cap = next_cap;
            continue;
        }
    }
    why = "the layer split's stages found no common super-chunk";
    lm_release_chain();
    return 0;
}

void Prefill::lm_release_chain() {
    for (Prefill* p = this; p != nullptr; p = p->lm_next())
        if (p->impl_) p->lm_release();
}

// A layer split: each stage's last super-chunk, run by the stage before it on a thread, in the chain's order.
bool Prefill::lm_drain(std::string& err) {
    bool ok = true;
    for (Prefill* p = this; p != nullptr; p = p->lm_next())
        if (p->lm_next_run_.valid() && !p->lm_next_run_.get() && ok) {
            err = p->lm_next_err_;
            ok = false;
        }
    return ok;
}

bool Prefill::run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Impl& m = *impl_;
    // RAII drain guard: on early cancellation or mid-layer failure, always wait for any in-flight downstream
    // super-chunk worker before returning so caller buffers (tokens / handoff surfaces) stay alive until joined.
    struct LmNextWait {
        std::future<bool>& fut;
        ~LmNextWait() {
            if (fut.valid()) fut.wait();
        }
    } lm_next_wait{lm_next_run_};
    const core::OnDevice on_device(m.device);
    // upstream 711a7e937: as the default path
    const core::WatchedStream watched("the prompt path's compute stream", (void*) m.cs, m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    TwIdxStage tw_stage;
    const auto t_start = Clock::now();
    const strata::gpu::Stream cs = m.cs;
    Impl::LmBufs& lb = m.lm;
    const int64_t S = lb.S, L = g.n_layers, NE = g.n_expert, K = m.K;
    const int64_t LB = stage_lb_, LE = stage_le_;
    strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    const uint64_t gdn_state_elems = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const uint64_t gdn_state_slots = strata::kernels::gdn_recurrent_slots(gdn_state_elems, ss.gdn_state_bf16);
    const uint64_t gdn_floats = gdn_state_slots + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    struct LmGdnF32Scratch {
        float* ptr = nullptr;
        ~LmGdnF32Scratch() {
            if (ptr != nullptr) strata::gpu::free(ptr);
        }
    } gdn_f32_work;
    if (ss.gdn_state_bf16 && gdn_state_elems > 0) {
        if (!strata::gpu::alloc_device(&gdn_f32_work.ptr, (size_t) gdn_state_elems * sizeof(float))) {
            err = std::string("prefill(lm): GDN FP32 scratch allocation failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    PfTimer pt;
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites: written for
    // every prompt (none without an int8 layer)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * kModelK, cs);
    // ---- the PLE rows, read per chunk on a thread as the default path does (the same state machine, in chunk order)
    const bool ple_on = ss.ple.ready() && LB <= 1 && 1 < LE;
    static const bool ple_batch_env = [] {
        const char* v = strata::env_get("PLE_BATCH");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const int64_t N = g.n_embd, D = g.hc_dim(), LR = g.hc_lr;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, HK = g.ssm_k_heads;
    const int64_t NH = g.n_head, QDIM = g.n_head * g.head_dim, FF = g.n_ff, FF2 = 2 * g.n_ff;
    const int64_t GU_ELEMS = gu_elems_of(g), D_ELEMS = d_elems_of(g);
    const size_t ple_rb = (ss.ple.table != nullptr && ss.ple.table->is_open()) ? ss.ple.table->row_bytes()
                                                                                : (size_t) strata::kernels::PLE_ROW_BYTES;
    const int ple_hd = (ss.ple.table != nullptr && ss.ple.table->is_open()) ? ss.ple.table->head_dim()
                                                                             : strata::kernels::PLE_HEAD_DIM;
    const bool ple_batch = ple_on && ple_batch_env &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           m.region_bytes / (((uint64_t) 3 * (uint64_t) D + (uint64_t) N + 4) * 4 + (uint64_t) N * 2 + 4096) >= 64;
    // When compact raw PLE rows for an entire super-chunk (S tokens) fit inside one pinned host staging buffer
    // (m.T * N * 4 bytes), gather the whole super-chunk in one batched I/O during layer 0 and stream each sub-chunk's
    // slice at layer 1 with zero mid-super-chunk CPU event_sync stalls.
    const bool ple_sc_bulk = ple_on && ple_compact_on() && m.ple_pageable[0].empty() && m.ple_pageable[1].empty() &&
                             m.ple_raw_dev != nullptr && ss.ple.table->can_gather_raw() &&
                             (uint64_t) S * (uint64_t) strata::kernels::PLE_N_HEADS * (uint64_t) ple_rb <=
                                 (uint64_t) m.T * (uint64_t) N * 4;
    struct PleDrain {
        strata::gpu::Stream s;
        ~PleDrain() { if (s) strata::gpu::stream_sync(s); }
    } ple_drain{m.ple_copy};
    const int32_t prev0[2] = {prev[0], prev[1]};
    auto ple_gather = [&m, &ss, tokens, n, prev0, ple_sc_bulk](int64_t c0, int64_t count, int buf, std::string& e) -> bool {
        const int64_t T = std::min(count, n - c0);
        const size_t need_rows = (size_t) T * strata::kernels::PLE_N_HEADS;
        if (m.ple_rows[buf].size() < need_rows) m.ple_rows[buf].resize(need_rows);
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        for (int64_t t = 0; t < T; ++t) {
            const int32_t tok = (int32_t) tokens[c0 + t];
            strata::kernels::ngram_rows(&tok, pv, 1, ss.ple.consts,
                                        m.ple_rows[buf].data() + t * strata::kernels::PLE_N_HEADS);
            pv[0] = pv[1];
            pv[1] = tok;
        }
        if ((ple_sc_bulk || (ple_compact_on() && m.ple_pageable[buf].empty() && m.ple_raw_dev != nullptr &&
                             ss.ple.table->can_gather_raw()))) {
            if (!ss.ple.table->gather_raw(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf], e))
                return false;
            m.ple_compact[buf] = true;
            return true;
        }
        m.ple_compact[buf] = false;
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e);
    };
    std::string ple_next_err;
    std::future<bool> ple_next;             // declared after everything it reads: an early return waits for it
    int ple_buf = 0;
    bool ple_raw_live = false;
    bool ple_buf_used[2] = {false, false};
    auto ple_land = [&](int64_t c, int64_t nc, int64_t sc0, int64_t c0, int64_t T) -> bool {
        const auto tp = Clock::now();
        if (ple_sc_bulk) {
            if (c == 0) {
                if (!ple_next.get()) { err = ple_next_err; return false; }
            }
            const strata::gpu::Stream up = m.ple_copy != nullptr ? m.ple_copy : cs;
            if (up != cs && ple_raw_live && m.ple_raw_free != nullptr)
                strata::gpu::stream_wait_event(up, m.ple_raw_free);
            const uint8_t* src_raw = (const uint8_t*) m.ple_emb_host[ple_buf] +
                                     (size_t) (c * m.T) * strata::kernels::PLE_N_HEADS * ple_rb;
            strata::gpu::copy_async(m.ple_raw_dev, src_raw,
                                    (size_t) T * strata::kernels::PLE_N_HEADS * ple_rb, up);
            strata::gpu::event_record(m.ple_copied[ple_buf], up);
            ple_buf_used[ple_buf] = true;
            if (up != cs) strata::gpu::stream_wait_event(cs, m.ple_copied[ple_buf]);
            strata::kernels::ple_dequant(ss.ple.table->format_id(), m.ple_raw_dev,
                                         T * strata::kernels::PLE_N_HEADS, ss.ple.table->fp8_scale(),
                                         m.ple_emb, cs, ple_hd);
            if (up != cs && m.ple_raw_free != nullptr) {
                strata::gpu::event_record(m.ple_raw_free, cs);
                ple_raw_live = true;
            }
            if (c + 1 == nc) {
                if (sc0 + S < n) {
                    if (ple_buf_used[ple_buf ^ 1])
                        strata::gpu::event_sync(m.ple_copied[ple_buf ^ 1]);
                    const int64_t next_sc = sc0 + S;
                    const int64_t next_sn = std::min(S, n - next_sc);
                    ple_next = std::async(std::launch::async,
                                          [&ple_gather, &ple_next_err, next_sc, next_sn, b = ple_buf ^ 1] {
                                              strata::aux_cpus::pin_current_thread();
                                              return ple_gather(next_sc, next_sn, b, ple_next_err);
                                          });
                }
                ple_buf ^= 1;
            }
            stats_.ms_ple += ms_since(tp);
            return true;
        }
        if (!ple_next.get()) { err = ple_next_err; return false; }
        if (m.ple_compact[ple_buf]) {
            const strata::gpu::Stream up = m.ple_copy != nullptr ? m.ple_copy : cs;
            if (up != cs && ple_raw_live && m.ple_raw_free != nullptr)
                strata::gpu::stream_wait_event(up, m.ple_raw_free);
            strata::gpu::copy_async(m.ple_raw_dev, m.ple_emb_host[ple_buf],
                                    (size_t) T * strata::kernels::PLE_N_HEADS * ple_rb, up);
            strata::gpu::event_record(m.ple_copied[ple_buf], up);
            ple_buf_used[ple_buf] = true;
            if (up != cs) strata::gpu::stream_wait_event(cs, m.ple_copied[ple_buf]);
            strata::kernels::ple_dequant(ss.ple.table->format_id(), m.ple_raw_dev,
                                         T * strata::kernels::PLE_N_HEADS, ss.ple.table->fp8_scale(),
                                         m.ple_emb, cs, ple_hd);
            if (up != cs && m.ple_raw_free != nullptr) {
                strata::gpu::event_record(m.ple_raw_free, cs);
                ple_raw_live = true;
            }
        } else {
            strata::gpu::copy_async(m.ple_emb, m.ple_emb_host[ple_buf], (size_t) T * N * 4, cs);
            strata::gpu::event_record(m.ple_copied[ple_buf], cs);
            ple_buf_used[ple_buf] = true;
            // the pageable fallback (no pinned RAM): waited for, as a pageable source can be read out of order (#1996)
            if (!m.ple_pageable[ple_buf].empty()) strata::gpu::stream_sync(cs);
        }
        if (c0 + m.T < n) {
            if (ple_buf_used[ple_buf ^ 1])
                strata::gpu::event_sync(m.ple_copied[ple_buf ^ 1]);   // the other buffer's upload (a chunk ago) is done
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = c0 + m.T, b = ple_buf ^ 1, cnt = m.T] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c1, cnt, b, ple_next_err);
            });
        }
        ple_buf ^= 1;
        stats_.ms_ple += ms_since(tp);
        return true;
    };
    // the chunk buffers this path points into the super-chunk (restored on every return)
    struct Restore {
        Impl& m;
        float *R, *mixed, *inj;
        uint16_t* mixed_h;
        ~Restore() { m.R = R; m.mixed = mixed; m.inj = inj; m.mixed_h = mixed_h; }
    } restore{m, m.R, m.mixed, m.inj, m.mixed_h};
    float* const R_chunk = m.R;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    double ms_attn = 0, ms_experts = 0, ms_host_tables = 0, ms_wait_a = 0;
    std::vector<int> pf_job((size_t) NE, -1);   // the layer's prefetch: expert -> stager job (-1: not streamed)
    // every streamed expert of layer l, in id order, to the stager - started with the layer's attention halves, so the
    // SSD / page-cache reads overlap them (at a super-chunk's size nearly every expert is routed).  STRATA_LM_PREFETCH=0:
    // the routed ones only, once the routing is known.
    static const bool pf_on = [] { const char* e = strata::env_get("LM_PREFETCH"); return e == nullptr || e[0] != '0'; }();
    auto resident_at = [&](int64_t l, int32_t e) {
        if (!m.host_res || !m.cache) return false;
        const int32_t sl = m.host_res[(size_t) l * NE + e];
        return sl >= 0 && !(lb.borrowed && sl >= lb.borrow_lo && sl < lb.borrow_hi);
    };
    const bool mix_mode = (m.mix_moe != nullptr);
    struct MixPrefetchStop {
        core::MixLoader* ml;
        strata::gpu::Stream cs;
        ~MixPrefetchStop() { if (ml) ml->reset_prefetch(cs); }
    } mix_pf_stop{m.mix_moe, cs};
    auto lm_prefetch = [&](int64_t l) -> bool {
        if (mix_mode) {
            m.mix_moe->prefetch_layer(l, cs);
            return true;
        }
        std::fill(pf_job.begin(), pf_job.end(), -1);
        if (m.src == nullptr || !pf_on) return true;
        std::vector<Stager::Job> js;
        for (int32_t e = 0; e < NE; ++e) {
            if (resident_at(l, e)) continue;
            const bool tr = m.src->transient(l, e);   // copied by the source in the stager (never pinned)
            if (!tr && m.src->pinned(l, e)) continue;
            const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
            if (!tr && !b) {   // upstream 08e8770c (#4695): no contiguous mapped blob (the mapping dropped): the source copies it itself
                pf_job[(size_t) e] = (int) js.size();
                js.push_back({nullptr, (size_t) lay.blob_bytes(l, e), m.src, (int32_t) l, e});
                continue;
            }
            pf_job[(size_t) e] = (int) js.size();
            js.push_back({b, (size_t) lay.blob_bytes(l, e), tr ? m.src : nullptr, (int32_t) l, e});
        }
        m.stager->start(std::move(js));
        return true;
    };
    struct StagerStop {
        Stager* st;
        ~StagerStop() { if (st) st->finish(); }   // an early return in a layer's attention halves
    } stager_stop{m.stager.get()};
    int64_t lm_streamed = 0, lm_resident = 0, lm_groups = 0, lm_supers = 0, lm_groups_f16 = 0;
    uint64_t lm_bytes = 0;
    const int64_t G = mix_mode ? 0 : lm_group_rows(m.T);   // the MoE buffers' rows (Xq, GU, H, Hq, Dm): a group's most
    uint8_t* const grp_gu = m.grp_gu != nullptr ? m.grp_gu : lb.grp_gu;
    uint8_t* const grp_d = m.grp_d != nullptr ? m.grp_d : lb.grp_d;

    // ---- one layer's experts over the super-chunk's Sn tokens
    auto lm_experts = [&](int64_t l, int64_t Sn) -> bool {
        if (mix_mode) {
            const auto th0 = Clock::now();
            core::progress_at("reading the prompt (layer-major): the experts of layer", l, pos0);
            pt.mark(kPfGemmGU, cs);
            // m.region is completely idle between sub-chunk attention/shared loops and the next layer's HC read,
            // so pass the full region as MoE scratch to maximize MixLoader's sub-batch width with zero extra VRAM.
            void* moe_scr = m.region != nullptr ? static_cast<void*>(m.region) : m.mix_moe_scratch;
            const size_t moe_scr_bytes = m.region != nullptr ? m.region_bytes : m.mix_moe_scratch_bytes;
            if (!m.mix_moe->run_moe(l, lb.mixed, lb.ids, lb.w, Sn, K, lb.acc, nullptr, nullptr, cs, err,
                                    core::MixExecMode::Prefill, moe_scr, moe_scr_bytes, nullptr, nullptr, false, false,
                                    nullptr, /*add_to_out=*/true)) {
                return false;
            }
            m.gemm.invalidate_iqr_cache();
            const int64_t n_cpu_e = (int64_t) m.mix_moe->layer_cpu_expert_count(l);
            const int64_t n_gpu_e = (int64_t) m.mix_moe->layer_gpu_expert_count(l);
            if (n_cpu_e > 0) {
                lm_streamed += n_cpu_e;
                lm_bytes += m.mix_moe->layer_cpu_blob_bytes(l);
                stats_.experts_streamed += n_cpu_e;
            }
            lm_resident += n_gpu_e;
            stats_.experts_resident += n_gpu_e;
            ++lm_groups;
            ms_experts += ms_since(th0);
            return true;
        }
        const auto th0 = Clock::now();
        const int64_t rows = Sn * K;
        int32_t* idsw = lb.idsw_host;
        // the routing down through kernels that write the pinned table in place (not behind the streamed experts on
        // the copy engine, as HostVec)
        strata::kernels::copy_i32_from_mapped(idsw, lb.ids, rows, cs);
        strata::kernels::copy_i32_from_mapped(idsw + rows, reinterpret_cast<const int32_t*>(lb.w), rows, cs);
        core::progress_at("reading the prompt (layer-major): waiting for the GPU (attention, router) at layer", l, pos0);
        pt.mark(kPfHostGroup, cs);
        if (!strata::gpu::stream_sync(cs)) {
            err = std::string("prefill (layer-major): ") + strata::gpu::last_error();
            return false;
        }
        core::progress_at("reading the prompt (layer-major): the experts of layer", l, pos0);
        pt.fold();
        ms_wait_a += ms_since(th0);
        const auto th1 = Clock::now();
        const int32_t* ids_h = idsw;
        const float* w_h = reinterpret_cast<const float*>(idsw + rows);
        std::vector<int32_t> cnt((size_t) NE, 0), off((size_t) NE + 1, 0);
        for (int64_t i = 0; i < rows; ++i) {
            const int32_t e = ids_h[(size_t) i];
            if (e < 0 || e >= NE) { err = "prefill (layer-major): routed id out of range"; return false; }
            ++cnt[(size_t) e];
        }
        for (int32_t e = 0; e < NE; ++e) off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
        if (stats_.routed.empty()) stats_.routed.assign((size_t) (g.n_layers * NE), 0);
        stats_.routed_k = K;
        for (int32_t e = 0; e < NE; ++e) stats_.routed[(size_t) (l * NE + e)] += cnt[(size_t) e];
        // ---- the routed experts in id order: resident ones from the cache, the others staged once (the default
        // path's walk; started before the tables are built: the stager's threads read while the host builds them)
        std::vector<int32_t> uniq;
        for (int32_t e = 0; e < NE; ++e)
            if (cnt[(size_t) e] > 0) uniq.push_back(e);
        // the int8 products or the FP16 path, as the default path chooses for a chunk's layer (int8_rows_below), by
        // the rows the super-chunk's routed experts average; mixed R1Q2 and Hadamard-folded layers take the FP16 path.
        const bool had_gu = lay.native && lay.fmt[(size_t) l].had_gu;
        const bool had_d = lay.native && lay.fmt[(size_t) l].had_d;
        const int had_block = lay.native ? lay.fmt[(size_t) l].had_block : 0;
        const float* had_sx = had_gu ? strata::kernels::hadamard_device_signs(lay.fmt[(size_t) l].gu_signs,
                                                                              (int) lay.fmt[(size_t) l].n_embd)
                                     : nullptr;
        const float* had_sh = had_d ? strata::kernels::hadamard_device_signs(lay.fmt[(size_t) l].d_signs,
                                                                             (int) lay.fmt[(size_t) l].n_ff)
                                    : nullptr;
        const MmqPlan& mp = mmq_plan();
        const int64_t below = mp.int8_below;
        const bool use_mmq = !lay.mixed() && !had_gu && !had_d && mp.any && mp.layer[(size_t) l] &&
                             (below == INT64_MAX || m.Xs == nullptr || m.dq_gu == nullptr ||
                              rows < below * std::max<int64_t>((int64_t) uniq.size(), 1));
        const bool fp16_l = !use_mmq;
        // the stager was started with every streamed expert of the layer when its attention halves began (the
        // prefetch); an expert the routing skipped is never waited for (a later job's pass covers its buffer)
        std::vector<int> job_of(uniq.size(), -1), stage_of(uniq.size(), -1);
        for (size_t u = 0; u < uniq.size(); ++u) job_of[u] = pf_job[(size_t) uniq[u]];
        for (int32_t e = 0; e < NE; ++e)   // prefetched but not routed: not read, if not started yet
            if (cnt[(size_t) e] == 0 && pf_job[(size_t) e] >= 0) m.stager->skip(pf_job[(size_t) e]);
        if (!pf_on && m.src != nullptr) {   // STRATA_LM_PREFETCH=0: the routed experts only, started now
            std::vector<Stager::Job> js;
            for (size_t u = 0; u < uniq.size(); ++u) {
                const int32_t e = uniq[u];
                if (resident_at(l, e)) continue;
                const bool tr = m.src->transient(l, e);
                if (!tr && m.src->pinned(l, e)) continue;
                const uint8_t* b = tr ? nullptr : m.src->blob(l, e);
                if (!tr && !b) {   // upstream 08e8770c (#4695): as in lm_prefetch
                    job_of[u] = (int) js.size();
                    js.push_back({nullptr, (size_t) lay.blob_bytes(l, e), m.src, (int32_t) l, e});
                    continue;
                }
                job_of[u] = (int) js.size();
                js.push_back({b, (size_t) lay.blob_bytes(l, e), tr ? m.src : nullptr, (int32_t) l, e});
            }
            m.stager->start(std::move(js));
        }
        StagerStop stager_done{m.stager.get()};
        // the tables: rows sorted by expert (token order within one), then per group its bounds and per-token CSR
        int32_t* th = lb.tab_host;
        int32_t* row_tok = th;
        std::vector<float> row_w((size_t) rows);
        {
            std::vector<int32_t> fill(off.begin(), off.end() - 1);
            for (int64_t i = 0; i < rows; ++i) {
                const int32_t e = ids_h[(size_t) i];
                const int32_t p = fill[(size_t) e]++;
                row_tok[p] = (int32_t) (i / K);
                row_w[(size_t) p] = w_h[(size_t) i];
            }
        }
        // an expert's rows in entries of at most G (one group's rows); a group takes up to MMQ_GROUP entries (the FP16
        // path's dequantized group, g_expert_group, at most) of G rows together
        struct Entry { int32_t e, r0, nr; };
        std::vector<Entry> ents;
        for (int32_t e = 0; e < NE; ++e)
            for (int32_t r = off[(size_t) e]; r < off[(size_t) e + 1]; r += (int32_t) G)
                ents.push_back({e, r, (int32_t) std::min<int64_t>(G, off[(size_t) e + 1] - r)});
        const size_t group_max = fp16_l ? (size_t) std::min(MMQ_GROUP, g_expert_group) : (size_t) MMQ_GROUP;
        struct Grp { size_t j0, j1; int32_t r0, nr, maxr; int64_t b_at, u_at, uo_at, nu; };
        std::vector<Grp> grps;
        for (size_t j = 0; j < ents.size();) {
            Grp gp{};
            gp.j0 = j;
            gp.r0 = ents[j].r0;
            int32_t nr = 0, maxr = 0;
            while (j < ents.size() && j - gp.j0 < group_max && nr + ents[j].nr <= G) {
                nr += ents[j].nr;
                maxr = std::max(maxr, ents[j].nr);
                ++j;
            }
            gp.j1 = j;
            gp.nr = nr;
            gp.maxr = maxr;
            grps.push_back(gp);
        }
        const int64_t E = (int64_t) ents.size(), EM = lm_entries_max(NE, rows, G);
        if (E > EM) { err = "prefill (layer-major): more expert entries than the tables hold"; return false; }
        int64_t at = rows;
        int32_t* bounds = th + at;
        int64_t b_used = 0;
        at += 2 * EM;
        int32_t* u_tok = th + at;
        at += rows;
        int32_t* u_off = th + at;
        at += rows + EM;
        int32_t* u_rows = th + at;
        at += rows;
        float* u_w = reinterpret_cast<float*>(th + at);
        at += rows;
        if (at > (int64_t) lb.tab_n || at > (int64_t) lb.tab_host_n) { err = "prefill (layer-major): the tables overflow"; return false; }
        int64_t u_used = 0, uo_used = 0;
        // per group, the tokens in order of first appearance and each token's rows in row order (counting, O(rows));
        // `slot` maps a token to its place in the group (-1: not in it), reset through the group's own token list
        std::vector<int32_t> slot((size_t) Sn, -1), fillp;
        for (Grp& gp : grps) {
            gp.b_at = b_used;
            for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
            bounds[b_used++] = gp.nr;
            gp.u_at = u_used;
            gp.uo_at = uo_used;
            int32_t* ut = u_tok + u_used;
            int32_t* uo = u_off + uo_used;
            int64_t nu = 0;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t t = row_tok[gp.r0 + r];
                if (slot[(size_t) t] < 0) { slot[(size_t) t] = (int32_t) nu; ut[nu] = t; uo[nu] = 0; ++nu; }
                ++uo[slot[(size_t) t]];
            }
            fillp.assign((size_t) nu, 0);
            for (int64_t i = 0, acc_n = 0; i < nu; ++i) {
                const int32_t c = uo[i];
                uo[i] = (int32_t) acc_n;
                fillp[(size_t) i] = (int32_t) acc_n;
                acc_n += c;
            }
            uo[nu] = gp.nr;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t p = fillp[(size_t) slot[(size_t) row_tok[gp.r0 + r]]]++;
                u_rows[gp.r0 + p] = r;
                u_w[gp.r0 + p] = row_w[(size_t) gp.r0 + (size_t) r];
            }
            for (int64_t i = 0; i < nu; ++i) slot[(size_t) ut[i]] = -1;
            gp.nu = nu;
            u_used += nu;
            uo_used += nu + 1;
        }
        // (u_rows / u_w are indexed by the group's own row range [r0, r0 + nr) of the layer)
        strata::kernels::copy_i32_from_mapped(lb.tab, th, at, cs);
        const int32_t* d_row_tok = lb.tab;
        const int32_t* d_bounds = lb.tab + rows;
        const int32_t* d_u_tok = lb.tab + rows + 2 * EM;
        const int32_t* d_u_off = d_u_tok + rows;
        const int32_t* d_u_rows = d_u_off + rows + EM;
        const float* d_u_w = reinterpret_cast<const float*>(d_u_rows + rows);
        ms_host_tables += ms_since(th1);
        // (the entries' last index per expert, for releasing a staged blob's ring slot)
        std::vector<size_t> last_ent;
        for (size_t j = 0; j < ents.size(); ++j) {
            if (j == 0 || ents[j - 1].e != ents[j].e) last_ent.push_back(j);
            else last_ent.back() = j;
        }
        int stage_next = 0;
        auto stage_one = [&](size_t u) -> bool {
            const int32_t e = uniq[u];
            if (resident_at(l, e)) return true;
            if (m.src == nullptr) { err = "prefill (layer-major): an expert is neither resident nor in a source"; return false; }
            const int sl = stage_next;
            stage_next = (stage_next + 1) % STAGE;
            const auto tq = Clock::now();
            const bool tr = m.src->transient(l, e);
            const bool pinned = !tr && m.src->pinned(l, e);
            const uint8_t* b = pinned ? m.src->blob(l, e) : nullptr;
            if (pinned && !b) { err = "prefill (layer-major): expert source has no blob"; return false; }
            if (m.stage_live[sl]) strata::gpu::stream_wait_event(m.copy, m.used[m.used_of[sl]]);
            if (pinned) {
                // DMA straight from the page-locked arena
                strata::gpu::copy_async(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l, e), m.copy);
                ++stats_.experts_dma;
            } else {
                m.stager->pass(job_of[u]);   // the prefetched jobs below it the routing skipped get no DMA
                const uint8_t* hb = m.stager->wait(job_of[u]);
                if (m.stager->failed.exchange(false)) { err = "prefill: the expert source could not copy a blob"; return false; }
                strata::gpu::copy_async(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l, e), m.copy);
                m.stager->issued_one(job_of[u], m.copy);
            }
            strata::gpu::event_record(m.copied[sl], m.copy);
            m.stage_live[sl] = true;
            stage_of[u] = sl;
            stats_.ms_experts_host += ms_since(tq);
            ++stats_.experts_streamed;
            ++lm_streamed;
            lm_bytes += (uint64_t) lay.blob_bytes(l, e);
            return true;
        };
        const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
        const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, FF2, N) : 0;
        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, FF) : 0;
        static const bool dq_fused = [] {   // STRATA_PF_DQ_FUSED=0: the two launches, as the default path
            const char* v = strata::env_get("PF_DQ_FUSED");
            return v == nullptr || std::strtol(v, nullptr, 10) != 0;
        }();
        size_t staged = 0, u = 0;
        const uint8_t* blob_dev = nullptr;
        size_t gi = 0;
        for (size_t j = 0; j < ents.size(); ++j) {
            const int32_t e = ents[j].e;
            const bool first_ent = j == 0 || ents[j - 1].e != e;
            if (first_ent) {   // the next expert: staged ahead, waited for, its blob located
                if (j > 0) ++u;
                while (staged < uniq.size() && staged <= u + (size_t) STAGE - 1) {
                    if (!stage_one(staged)) return false;
                    ++staged;
                }
                if (stage_of[u] < 0) {
                    blob_dev = m.cache->device_slot(m.host_res[(size_t) l * NE + e]);
                    ++stats_.experts_resident;
                    ++lm_resident;
                } else {
                    pt.mark(kPfWaitCopy, cs);
                    strata::gpu::stream_wait_event(cs, m.copied[stage_of[u]]);
                    blob_dev = m.stage_dev[stage_of[u]];
                }
            }
            const Grp& gp = grps[gi];
            const size_t q = j - gp.j0;
            pt.mark(kPfDequant, cs);
            if (fp16_l) {
                // the expert's FP16 matrices into the group's slot q (the default path's dequantization); an entry that
                // goes on with the expert before it is a group's first (the one before had G rows), in slot 0 already
                if (first_ent || q != 0) {
                    uint16_t *gu16 = m.dq_gu + q * GU_ELEMS, *d16 = m.dq_d + q * D_ELEMS;
                    if (lay.mixed()) {
                        const auto& f = lay.format(l, e);
                        strata::kernels::Bih3R1q2Layer bl;
                        bl.n_embd = (int) f.n_embd; bl.n_ff = (int) f.n_ff;
                        std::memcpy(bl.p2, f.p2, sizeof bl.p2);
                        strata::kernels::bih3_r1q2_dequant_f16(bl, blob_dev, f.gu_type - 180, f.d_type - 180,
                                                               gu16, d16, cs);
                    } else if (lay.native) {
                        const auto& f = lay.fmt[(size_t) l];
                        if (dq_fused) {
                            strata::kernels::iq_dequant_expert_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                                   f.n_embd, gu16, f.d_type, blob_dev + f.down_off,
                                                                   d16, cs, f.up_type);
                        } else {
                            strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff,
                                                               f.n_embd, gu16, cs, f.up_type);
                            strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, d16, cs);
                        }
                    } else {
                        blob_dequant_f16(blob_dev, gu16, d16, cs, (int) N, (int) FF);
                    }
                }
            } else {
                const auto& f = lay.fmt[(size_t) l];
                mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off, mmq_db,
                                   grp_gu + q * mmq_gub, grp_d + q * mmq_db, cs);
            }
            if (j == last_ent[u] && stage_of[u] >= 0) {   // the blob is read: its ring slot is free
                strata::gpu::event_record(m.used[stage_of[u]], cs);
                m.used_of[stage_of[u]] = stage_of[u];
            }
            if (j + 1 < gp.j1) continue;
            // ---- the group's products over all of its rows of the super-chunk, then the rows added per token
            const int ngx = (int) (gp.j1 - gp.j0);
            if (fp16_l) {
                // the group's FP16 input rows (the bits the default path's gather reads), gate/up, SwiGLU, down
                gather_rows16(lb.mixed_h, d_row_tok + gp.r0, m.Xs, gp.nr, N, cs);
                if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, gp.nr, N, had_block, had_sx, cs);
                const int32_t* hb = bounds + gp.b_at;   // host values (f16_groups)
                pt.mark(kPfGemmGU, cs);
                if (!Gemm::f16_groups(m.Xs, m.dq_gu, GU_ELEMS, m.GU, hb, ngx, FF2, N, cs))
                    strata::kernels::xmx_gemm_grouped(m.Xs, m.dq_gu, GU_ELEMS, m.GU, d_bounds + gp.b_at, ngx, gp.maxr,
                                                      FF2, N, cs);
                swiglu_interleaved(m.GU, m.Hh, gp.nr, cs, FF);
                if (had_d) strata::kernels::hadamard_rows_f16(m.Hh, gp.nr, FF, had_block, had_sh, cs);
                pt.mark(kPfGemmD, cs);
                if (!Gemm::f16_groups(m.Hh, m.dq_d, D_ELEMS, m.Dm, hb, ngx, N, FF, cs))
                    strata::kernels::xmx_gemm_grouped(m.Hh, m.dq_d, D_ELEMS, m.Dm, d_bounds + gp.b_at, ngx, gp.maxr, N,
                                                      FF, cs);
                ++lm_groups_f16;
            } else {
                pt.mark(kPfGemmGU, cs);
                mmq::quantize(lb.mixed, d_row_tok + gp.r0, m.Xq, mmq_gt, N, N, gp.nr, cs);
                mmq::Product gu;
                gu.w = grp_gu; gu.type = mmq_gt; gu.w_rows = FF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                gu.n = ngx; gu.xq = m.Xq; gu.bounds = d_bounds + gp.b_at; gu.ids = m.ids_identity;
                gu.total_rows = gp.nr; gu.max_rows = gp.maxr; gu.rows = gp.nr; gu.dst = m.GU; gu.ld_dst = FF2;
                const bool fused = m.mmq_ctx->run_swiglu(gu, m.Hq, mmq_dt, gp.nr, 0, !lay.native, cs);
                if (!fused) {
                    m.mmq_ctx->run(gu, cs);
                    mmq::swiglu(m.GU, m.H, gp.nr, FF, !lay.native, cs);
                }
                pt.mark(kPfGemmD, cs);
                if (!fused) mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, FF, FF, gp.nr, cs);
                mmq::Product dn;
                dn.w = grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = mmq_db;
                dn.n = ngx; dn.xq = m.Hq; dn.bounds = d_bounds + gp.b_at; dn.ids = m.ids_identity;
                dn.total_rows = gp.nr; dn.max_rows = gp.maxr; dn.rows = gp.nr; dn.dst = m.Dm; dn.ld_dst = N;
                m.mmq_ctx->run(dn, cs);
            }
            pt.mark(kPfCombine, cs);
            moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0, d_u_w + gp.r0, gp.nu,
                            lb.acc, cs, N);
            ++lm_groups;
            ++gi;
            core::progress_beat();
        }
        ms_experts += ms_since(th0);
        return true;
    };

    KvStagePrefetch kv_prefetch(cs, s, ss.qsa_states[ss.qsa_primary()].n_pages, m.stage, m.ident_table);
    for (int64_t sc0 = 0; sc0 < n; sc0 += S) {
        const int64_t Sn = std::min(S, n - sc0);
        // Start the super-chunk's PLE gather before QSA step prep, token upload, and layer-0 prefetch/compute.
        if (ple_on && !ple_next.valid()) {
            const int64_t cnt = ple_sc_bulk ? Sn : std::min(m.T, Sn);
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, sc0, cnt, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(sc0, cnt, b, ple_next_err);
            });
        }
        kv_prefetch.begin_sweep();
        if (mix_mode) m.mix_moe->reset_prefetch(cs);
        const int64_t nc = (Sn + m.T - 1) / m.T;
        ++lm_supers;
        lm_mid_ = true;
        // Upload the whole super-chunk's QSA step records and layer-0 token IDs once per super-chunk instead of using
        // single-slot PinnedUpload inside the per-layer/per-subchunk loop (which forced an event_sync GPU stall on
        // every sub-chunk of every QSA layer).
        bool lm_steps_ready = false;
        bool lm_tok_ready = false;
        strata::kernels::EmbedTable lm_emb_table{};
        if (sc0 > 0 && lb.ev_meta != nullptr && (lb.steps_dev != nullptr || lb.tok_dev != nullptr) &&
            !strata::gpu::event_sync(lb.ev_meta)) {
            err = std::string("prefill (layer-major): ") + strata::gpu::last_error();
            return false;
        }
        if (lb.steps_dev != nullptr && lb.steps_host != nullptr) {
            for (int64_t t = 0; t < Sn; ++t) {
                strata::kernels::qsa_step_fill(lb.steps_host + t * strata::kernels::kStepCount, pos0 + sc0 + t, s);
            }
            if (!strata::gpu::copy_async(lb.steps_dev, lb.steps_host,
                                         (size_t) Sn * strata::kernels::kStepCount * sizeof(int32_t), cs)) {
                err = "prefill (layer-major): the QSA step records' upload failed";
                return false;
            }
            lm_steps_ready = true;
        }
        if (LB == 0 && lb.tok_dev != nullptr && lb.tok_host != nullptr) {
            std::string emb_why;
            if (core::embed_table(*m.wt, g, cs, lm_emb_table, emb_why)) {
                bool ok_tok = true;
                for (int64_t t = 0; t < Sn; ++t) {
                    const int64_t tok = tokens[sc0 + t];
                    if (tok < 0 || tok >= lm_emb_table.n_rows) { ok_tok = false; break; }
                    lb.tok_host[(size_t) t] = (int32_t) tok;
                }
                if (ok_tok) {
                    if (!strata::gpu::copy_async(lb.tok_dev, lb.tok_host, (size_t) Sn * sizeof(int32_t), cs)) {
                        err = "prefill (layer-major): the token id upload failed";
                        return false;
                    }
                    lm_tok_ready = true;
                }
            }
        }
        if ((lm_steps_ready || lm_tok_ready) && lb.ev_meta != nullptr) {
            strata::gpu::event_record(lb.ev_meta, cs);
        }
        for (int64_t l = LB; l <= LE; ++l) {
            const auto ta = Clock::now();
            if (l < LE && !lm_prefetch(l)) return false;
            // host mode: sub-chunk c's rows go up on the copy stream into buffer c % 2 (issued one sub-chunk ahead)
            auto r_buf = [&](int64_t c) { return (c & 1) ? lb.R2 : R_chunk; };
            const bool lm_custom_in = (l == LB && LB > 0 && (lb.R_in_on_device || lb.R_in_bf16));
            // (a later stage's first layer: the rows the stage before it wrote, receiver-owned or SharedPinned)
            const float* const r_src = l == LB && LB > 0 ? static_cast<const float*>(lb.R_in) : lb.R_host;
            auto issue_up = [&](int64_t c) {
                const int64_t cc0 = sc0 + c * m.T, TT = std::min(m.T, n - cc0);
                strata::gpu::copy_async(r_buf(c), r_src + (size_t) (c * m.T) * D, (size_t) TT * D * 4, m.copy);
                strata::gpu::event_record(lb.ev_in[c & 1], m.copy);
            };
            if (!lb.r_dev && l > 0 && !lm_custom_in) issue_up(0);
            int64_t qsa_index = 0, gdn_index = 0;
            for (int64_t i = 0; i < std::min(l, L); ++i) (core::is_qsa_layer(g, i) ? qsa_index : gdn_index) += 1;
            const int64_t qsa_index0 = qsa_index, gdn_index0 = gdn_index;
            // Within one QSA layer's sub-chunk loop, once prior KV pages are staged into kv_plane, subsequent
            // sub-chunks append directly into kv_plane and reuse it without re-copying [0, p0) from host RAM.
            const strata::kernels::KvHostPools* layer_kv_plane = nullptr;
            for (int64_t c = 0; c < nc; ++c) {
                if (should_stop && should_stop()) { err = "cancelled"; return false; }
                core::progress_beat();
                core::progress_at("reading the prompt (layer-major): layer", l, pos0 + sc0 + c * m.T);
                qsa_index = qsa_index0;
                gdn_index = gdn_index0;
                const int64_t c0 = sc0 + c * m.T;          // in this run's tokens
                const int64_t T = std::min(m.T, n - c0), p0 = pos0 + c0;
                const int64_t t0 = c * m.T;                // in the super-chunk
                const int64_t tap_t0 = tap_dev_ ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : 0;
                const int64_t tap_rows = tap_dev_ ? T - tap_t0 : 0;
                // the staging holds the super-chunk's tapped rows: each sub-chunk writes at its own offset (the
                // layer loop overwrites a shared row 0 with the next sub-chunk's rows before this one's upload)
                const int64_t tap_off = tap_rows > 0 ? p0 + tap_t0 - std::max<int64_t>(tap_first_, pos0 + sc0) : 0;
                if (tap_off + tap_rows > std::min(tap_cap_, tap_alloc_)) { err = "prefill: the DFlash2 tap staging is smaller than the super-chunk's tapped rows"; return false; }
                m.R = lb.r_dev ? lb.R + t0 * D : r_buf(c);
                if (!lb.r_dev && lm_custom_in && c >= 2) {
                    strata::gpu::stream_wait_event(cs, lb.ev_out[c & 1]);
                }
                if (l == LB && LB > 0) {
                    if (lb.R_in_on_device) {
                        if (lb.R_in_bf16) {
                            const auto* src_bf16 = static_cast<const uint16_t*>(lb.R_in) + (size_t) t0 * D;
                            strata::kernels::bf16_to_fp32_rows(src_bf16, m.R, (size_t) T * (size_t) D, cs);
                        } else if (!strata::gpu::copy_async(m.R, static_cast<const float*>(lb.R_in) + (size_t) t0 * D,
                                                            (size_t) T * D * sizeof(float), cs)) {
                            err = "prefill (layer-major): the layer split's device hand-off copy failed";
                            return false;
                        }
                    } else if (lb.R_in_bf16) {
                        if (lb.R_bf16 == nullptr) {
                            err = "prefill (layer-major): missing BF16 unpack buffer";
                            return false;
                        }
                        const auto* src_bf16 = static_cast<const uint16_t*>(lb.R_in) + (size_t) t0 * D;
                        if (!strata::gpu::copy_async(lb.R_bf16, src_bf16, (size_t) T * D * sizeof(uint16_t), cs)) {
                            err = "prefill (layer-major): the layer split's BF16 hand-off upload failed";
                            return false;
                        }
                        strata::kernels::bf16_to_fp32_rows(lb.R_bf16, m.R, (size_t) T * (size_t) D, cs);
                    } else if (lb.r_dev &&
                               !strata::gpu::copy_async(m.R, static_cast<const float*>(lb.R_in) + (size_t) t0 * D,
                                                        (size_t) T * D * sizeof(float), cs)) {
                        err = "prefill (layer-major): the layer split's hand-off upload failed";
                        return false;
                    }
                }
                if (!lb.r_dev && !lm_custom_in) {
                    if (l > 0) {
                        if (c + 1 < nc) issue_up(c + 1);
                        strata::gpu::stream_wait_event(cs, lb.ev_in[c & 1]);
                    } else {
                        strata::gpu::stream_wait_event(cs, lb.ev_out[c & 1]);   // its last download (sub-chunk c - 2) is done
                    }
                }
                m.mixed = lb.mixed + t0 * N;
                if (lb.mixed_h != nullptr) m.mixed_h = lb.mixed_h + t0 * N;   // non-MIX1: keep FP16 rows for the FP16 expert pass
                m.inj = lb.inj + t0 * HC;
                float* const acc = lb.acc + t0 * N;
                if (l == LB)
                    for (int64_t t = 0; t < T; ++t) { prev[0] = prev[1]; prev[1] = (int32_t) tokens[c0 + t]; }
                if (l == 0) {
                    // ---- embeddings, broadcast to the four streams (the default path's C-4 batched gather, else per
                    // token)
                    pt.mark(kPfStart, cs);
                    if (lm_tok_ready) {
                        strata::kernels::embed_rows(lm_emb_table, lb.tok_dev + t0, 0, T, m.emb, cs);
                    } else {
                        strata::kernels::EmbedTable emb_table;
                        std::string why;
                        bool batched = m.tok_dev != nullptr && core::embed_table(*m.wt, g, cs, emb_table, why);
                        for (int64_t t = 0; batched && t < T; ++t) {
                            const int64_t tok = tokens[c0 + t];
                            if (tok < 0 || tok >= emb_table.n_rows) batched = false;
                            else m.tok_host[(size_t) t] = (int32_t) tok;
                        }
                        if (batched) {
                            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {
                                err = "prefill: the token id upload failed";
                                return false;
                            }
                            strata::kernels::embed_rows(emb_table, m.tok_dev, 0, T, m.emb, cs);
                        }
                        for (int64_t t = 0; !batched && t < T; ++t)
                            if (!core::embed_rows(*m.wt, g, nullptr, tokens[c0 + t], 1, m.emb + t * N, cs, err))
                                return false;
                    }
                    gr_broadcast(m.emb, m.R, T, cs, (int) N);
                    if (ple_on && !ple_next.valid()) {
                        const int64_t cnt = ple_sc_bulk ? Sn : T;
                        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, cnt, b = ple_buf] {
                            strata::aux_cpus::pin_current_thread();
                            return ple_gather(c0, cnt, b, ple_next_err);
                        });
                    }
                } else if (l > LB) {   // (a later stage's first layer: the stage before wrote layer LB - 1)
                    // the previous layer's experts: the hyper-connection write of its FFN half
                    pt.mark(kPfHcWrite, cs);
                    if (strata::kernels::cvec().covers_block_out(l - 1, 1)) {
                        try {
                            strata::kernels::cvec_apply_block_out(acc, l - 1, T, N, cs, 1);
                        } catch (const std::exception& e) {
                            err = std::string("prefill (layer-major): ") + e.what();
                            return false;
                        }
                    }
                    gr_write(m.R, acc, m.inj, HC, T, cs, (int) N);
                    if (strata::kernels::cvec().covers(l - 1))   // --control-vector-scaled
                        strata::kernels::cvec_apply(m.R, l - 1, T, D, nullptr, 0, nullptr, 0, false, cs);
                    // the DFlash2 tap of layer l - 1: its completed output, the mean of the streams
                    if (!tap_next_attn_mix_ && tap_rows > 0 && l - 1 < (int64_t) tap_slot_.size() &&
                        tap_slot_[(size_t) (l - 1)] >= 0) {
                        strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D,
                                                      tap_dev_ + ((size_t) tap_off * tap_local_.size() +
                                                                  (size_t) tap_slot_[(size_t) (l - 1)]) * N,
                                                      (int64_t) tap_local_.size() * N, N, (int) HC, (int) tap_rows, cs);
                    }
                }
                if (l == LE && next_ != nullptr) {
                    // ---- a layer split: hand this sub-chunk's rows to the next stage using the selected transport.
                    // Wait prior super-chunk consumption before overwriting SharedPinned or receiver device buffers.
                    stats_.tokens += T;
                    ++stats_.chunks;
                    const bool shared_or_dev = (lb.hand_transport != strata::core::TransportKind::DualStaging);
                    if (c == 0 && shared_or_dev && lm_next_run_.valid() && !lm_next_run_.get()) {
                        err = lm_next_err_;
                        return false;
                    }
                    const bool bf16 = (lb.hand_codec == strata::core::HandoffCodec::Bf16);
                    const size_t eb = lb.hand_elem_bytes;
                    if (bf16) {
                        if (lb.R_bf16 == nullptr) {
                            err = "prefill (layer-major): missing BF16 pack buffer";
                            return false;
                        }
                        // On host transport, wait for prior m.copy to finish reading lb.R_bf16 before converting on cs.
                        if (c > 0 && lb.hand_transport != strata::core::TransportKind::SameDevice &&
                            lb.hand_transport != strata::core::TransportKind::Peer) {
                            strata::gpu::stream_wait_event(cs, lb.ev_out[(c - 1) & 1]);
                        }
                        strata::kernels::fp32_to_bf16_rows(m.R, lb.R_bf16, (size_t) T * (size_t) D, cs);
                    }
                    const void* src_dev = bf16 ? static_cast<const void*>(lb.R_bf16) : static_cast<const void*>(m.R);
                    const size_t off_b = (size_t) t0 * D * eb;
                    const size_t xfer_b = (size_t) T * D * eb;
                    if (lb.hand_transport == strata::core::TransportKind::SameDevice ||
                        lb.hand_transport == strata::core::TransportKind::Peer) {
                        Prefill* const nx = lm_next();
                        void* dst_dev = static_cast<uint8_t*>(nx->impl_->lm.R_in_dev) + off_b;
                        const bool copied = (lb.hand_transport == strata::core::TransportKind::SameDevice)
                                                ? strata::gpu::copy_async(dst_dev, src_dev, xfer_b, cs)
                                                : strata::gpu::copy_peer_async(dst_dev, nx->impl_->device, src_dev,
                                                                               m.device, xfer_b, cs);
                        if (!copied) {
                            err = std::string("prefill (layer-major): peer/device hand-off failed: ") +
                                  strata::gpu::last_error();
                            return false;
                        }
                    } else {
                        strata::gpu::event_record(lb.ev_done[c & 1], cs);
                        strata::gpu::stream_wait_event(m.copy, lb.ev_done[c & 1]);
                        if (!strata::gpu::copy_async(static_cast<uint8_t*>(lb.R_out) + off_b, src_dev, xfer_b, m.copy)) {
                            err = "prefill (layer-major): the layer split's hand-off failed";
                            return false;
                        }
                        strata::gpu::event_record(lb.ev_out[c & 1], m.copy);
                    }
                    continue;
                }
                if (l == LE) {
                    // ---- the final rows of this sub-chunk: reported in order, as the default path's chunks are
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (!lb.r_dev) {   // the buffer's next upload waits for this sub-chunk's work
                        strata::gpu::event_record(lb.ev_done[c & 1], cs);
                        strata::gpu::stream_wait_event(m.copy, lb.ev_done[c & 1]);
                    }
                    if (const char* dump = strata::env_get("PREFILL_DUMP_R")) {   // debug: the default path's format
                        strata::gpu::stream_sync(cs);
                        if (std::FILE* f = std::fopen(dump, c0 == 0 ? "wb" : "ab")) {
                            std::vector<float> row((size_t) D);
                            for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
                                strata::gpu::copy(row.data(), m.R + t * D, (size_t) D * 4);
                                const int64_t pos = p0 + t;
                                std::fwrite(&pos, sizeof pos, 1, f);
                                std::fwrite(row.data(), 4, row.size(), f);
                            }
                            std::fclose(f);
                        }
                    }
                    if (on_chunk || on_stage_chunk || (on_taps && tap_rows > 0)) {
                        if (!strata::gpu::stream_sync(cs)) {
                            err = std::string("prefill: ") + strata::gpu::last_error();
                            return false;
                        }
                        lm_mid_ = c + 1 < nc;
                        if (on_taps && tap_rows > 0 &&
                            !on_taps(tap_dev_ + (size_t) tap_off * tap_local_.size() * N, tap_rows, p0 + tap_t0, err))
                            return false;
                        if (on_stage_chunk && !lm_mid_ && !on_stage_chunk(p0 + T, err)) return false;
                        if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
                    }
                    continue;
                }
                const core::LayerView v(*m.wt, l);
                if (l == 1 && ple_on && !ple_land(c, nc, sc0, c0, T)) return false;
                // ---- the PLE block at layer 1 (the default path's, batched or token by token)
                if (l == 1 && ple_on && ple_batch) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    const strata::kernels::PleWeights& pw = ss.ple.w;
                    const int64_t HD = D;
                    const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2() ? 4 : 2) + 4096;
                    const int64_t sb_cap = (int64_t) (m.region_bytes / per_token);
                    const int64_t SB = std::min<int64_t>(T, sb_cap > 8 ? (sb_cap & ~int64_t{7}) : sb_cap);
                    for (int64_t s0 = 0; s0 < T; s0 += SB) {
                        const int64_t nb = std::min(SB, T - s0);
                        const int64_t nb_g = dense_gemm_rows(nb, sb_cap, cs);
                        uint8_t* q = m.region;
                        auto carve_f = [&](size_t nn) { float* p = reinterpret_cast<float*>(q); q += (nn * 4 + 255) & ~(size_t) 255; return p; };
                        float* key = carve_f((size_t) nb_g * HD);
                        float* qn = carve_f((size_t) nb * HD);
                        float* gated = carve_f((size_t) nb * HD);
                        float* val = carve_f((size_t) nb_g * N);
                        float* gate = carve_f((size_t) nb * 4);
                        uint16_t* e16 = (uint16_t*) carve_f((size_t) nb_g * N / 2);
                        uint16_t* e16_lo = bf16x2() ? (uint16_t*) carve_f((size_t) nb_g * N / 2) : nullptr;
                        const float* emb = m.ple_emb + s0 * N;
                        if (pw.key_bf16 != nullptr) {
                            to_bf16(emb, e16, nb * N, cs, e16_lo);
                            m.gemm.bf16(e16, pw.key_bf16, key, nb_g, HD, N);
                            if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb_g, HD, N, 0, true);
                        } else {
                            kernels::f32_to_f16_bulk(emb, e16, nb * N, cs);
                            m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb_g, HD, N);
                            to_bf16(emb, e16, nb * N, cs, e16_lo);
                        }
                        m.gemm.bf16(e16, pw.value_bf16, val, nb_g, N, N);
                        if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb_g, N, N, 0, true);
                        try {
                            strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ss.ple.hist, pw, qn, gated,
                                                                      gate, (int) nb, cs, (int) N);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                    }
                    stats_.ms_ple += ms_since(tp);
                } else if (l == 1 && ple_on) {
                    pt.mark(kPfPle, cs);
                    const auto tp = Clock::now();
                    for (int64_t t = 0; t < T; ++t) {
                        strata::kernels::PleOut po;
                        po.normalized = m.ple_norm;
                        po.result = m.R + t * D;
                        try {
                            strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ss.ple.hist, ss.ple.w, po,
                                                       ss.ple.scratch, cs, (int) N);
                        } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
                        strata::kernels::ple_history_advance(ss.ple.hist, m.ple_norm, cs, (int) N);
                    }
                    stats_.ms_ple += ms_since(tp);
                }
                const int32_t* steps_d = m.steps_dev;
                const int32_t* steps_h = m.steps_host.data();
                if (core::is_qsa_layer(g, l)) {   // the QSA step records of this sub-chunk's positions
                    if (lm_steps_ready) {
                        steps_d = lb.steps_dev + t0 * strata::kernels::kStepCount;
                        steps_h = lb.steps_host + t0 * strata::kernels::kStepCount;
                    } else {
                        for (int64_t t = 0; t < T; ++t)
                            strata::kernels::qsa_step_fill(m.steps_host.data() + t * strata::kernels::kStepCount, p0 + t, s);
                        if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, cs)) {
                            err = "prefill: the QSA step records' upload failed";
                            return false;
                        }
                    }
                }
                const bool lm_hc_fuse = hc_prefill_fuse_enabled() && !prefill_fp32_ref_enabled() && !bf16x2_hc();
                const int64_t lm_hc_strip_b = lm_hc_fuse ? hc_strip_tokens(cs, N) : 0;
                bool lm_inj_ready = false;
                bool lm_hc_mixed_ready = false;
                for (int half = 0; half < 2; ++half) {
                    const int64_t T_gemm = dense_gemm_rows(T, m.T, cs);
                    if (lm_hc_mixed_ready) {
                        lm_hc_mixed_ready = false;
                        m.gemm.invalidate_iqr_cache();
                    } else {
                    // ---- the hyper-connection read of this half (the default path's)
                    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
                    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
                    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                    if (!wn || !wd || !wu || !wi) return false;
                    pt.mark(kPfHc, cs);
                    // STRATA_HC_Q8 with the BF16 copies dropped: each from its Q8_0 copy, dequantized on cs
                    core::WeightRef wdv = *wd, wuv = *wu;
                    if (wd->data == nullptr) wdv.data = core::hc_bf16_view(wd, 0, cs);
                    if (wu->data == nullptr) wuv.data = core::hc_bf16_view(wu, 1, cs);
                    if (lm_hc_fuse) {
                        const bool wi_ok = (wi->kind == core::WeightKind::Bf16InF32 && wi->data != nullptr);
                        float* const mixed_out = (half != 0) ? m.mixed : nullptr;
                        const bool ring_ok =
                            half == 0 && wi_ok && lm_hc_strip_b > 0 && T > lm_hc_strip_b && m.mixed_bf_lo == nullptr &&
                            wdv.kind == core::WeightKind::Bf16InF32 && wdv.data != nullptr &&
                            wuv.kind == core::WeightKind::Bf16InF32 && wuv.data != nullptr &&
                            hc_up_fuse_pick(m.gemm, &wuv, m.lo16, m.xn16, m.gated, mixed_out, m.mixed_bf, m.mixed_h,
                                            m.mixed_bf_lo, T, T_gemm, N, LR, cs);
                        if (ring_ok) {
                            for (int64_t st0 = 0; st0 < T;) {
                                const int64_t rem = T - st0;
                                const int64_t bt = (rem <= lm_hc_strip_b + 64) ? rem : lm_hc_strip_b;
                                gr_norm_rs_inj(m.R + st0 * D, (const float*) wn->data, (const uint16_t*) wi->data, EPS,
                                               m.xn + st0 * HC, m.xn16, m.inj + st0 * HC, bt, cs, (int) N);
                                if (!strata::kernels::fused_gr_down_silu_bf16(m.xn16, (const uint16_t*) wdv.data,
                                                                              m.lo16, bt, cs, (int) N, (int) LR)) {
                                    if (!bf16_proj(m.gemm, &wdv, m.xn16, m.lo, bt, sd, err, 0, nullptr)) return false;
                                    gr_silu(m.lo, m.lo16, bt, cs, nullptr, (int) LR);
                                }
                                if (!strata::kernels::fused_gr_up_mix_bf16(
                                        m.lo16, (const uint16_t*) wuv.data, m.xn16,
                                        mixed_out ? mixed_out + st0 * N : nullptr, m.mixed_bf + st0 * N, bt, cs,
                                        m.mixed_h + st0 * N, nullptr, (int) N, (int) LR)) {
                                    if (!bf16_proj(m.gemm, &wuv, m.lo16, m.gated, bt, su, err, 0, nullptr))
                                        return false;
                                    gr_mix_xn16(m.xn16, m.gated, mixed_out ? mixed_out + st0 * N : nullptr,
                                                m.mixed_bf + st0 * N, bt, cs, m.mixed_h + st0 * N, nullptr, (int) N);
                                }
                                st0 += bt;
                            }
                            lm_inj_ready = false;
                        } else {
                        if (half == 0) {
                            gr_norm_rs_inj(m.R, (const float*) wn->data, wi_ok ? (const uint16_t*) wi->data : nullptr,
                                           EPS, m.xn, m.xn16, wi_ok ? m.inj : nullptr, T, cs, (int) N);
                            lm_inj_ready = wi_ok;
                        }
                        pt.mark(kPfHcDown, cs);
                        if (wdv.kind != core::WeightKind::Bf16InF32 || wdv.data == nullptr ||
                            prefill_fp32_ref_enabled() ||
                            !strata::kernels::fused_gr_down_silu_bf16(m.xn16, (const uint16_t*) wdv.data, m.lo16, T, cs,
                                                                      (int) N, (int) LR)) {
                            if (!bf16_proj(m.gemm, &wdv, m.xn16, m.lo, T_gemm, sd, err, 0, nullptr)) return false;
                            gr_silu(m.lo, m.lo16, T, cs, nullptr, (int) LR);
                        }
                        if (!lm_inj_ready) {
                            pt.mark(kPfHcInj, cs);
                            if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T_gemm, si, err, 0, nullptr)) return false;
                        }
                        lm_inj_ready = false;
                        pt.mark(kPfHcUp, cs);
                        const bool up_fused =
                            hc_up_fuse_pick(m.gemm, &wuv, m.lo16, m.xn16, m.gated, mixed_out, m.mixed_bf, m.mixed_h,
                                            m.mixed_bf_lo, T, T_gemm, N, LR, cs) &&
                            strata::kernels::fused_gr_up_mix_bf16(m.lo16, (const uint16_t*) wuv.data, m.xn16, mixed_out,
                                                                  m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo, (int) N,
                                                                  (int) LR);
                        if (!up_fused) {
                            auto* gated_bf16 = reinterpret_cast<uint16_t*>(m.gated);
                            if (wuv.kind == core::WeightKind::Bf16InF32 && wuv.data != nullptr &&
                                strata::kernels::onednn_dense_bf16_out(m.lo16, (const uint16_t*) wuv.data, gated_bf16,
                                                                       T_gemm, wuv.ne1, wuv.ne0, /*eltwise=*/2, 1.0f,
                                                                       cs)) {
                                pt.mark(kPfHcMix, cs);
                                gr_mix_xn16_sig_bf16(m.xn16, gated_bf16, mixed_out, m.mixed_bf, T, cs, m.mixed_h,
                                                     m.mixed_bf_lo, (int) N);
                            } else {
                                if (!bf16_proj(m.gemm, &wuv, m.lo16, m.gated, T_gemm, su, err, 0, nullptr)) return false;
                                pt.mark(kPfHcMix, cs);
                                gr_mix_xn16(m.xn16, m.gated, mixed_out, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo,
                                            (int) N);
                            }
                        }
                        }
                    } else {
                        // (the FFN half's norm ran with the attention half's write: gr_write_norm_rs below)
                        if (half == 0) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, cs, m.xn16_lo, (int) N);
                        pt.mark(kPfHcDown, cs);   // (as the default path: the hyper-connection read's parts on their own lines)
                        if (!bf16_proj(m.gemm, &wdv, m.xn16, m.lo, T_gemm, sd, err, 0, m.xn16_lo)) return false;
                        gr_silu(m.lo, m.lo16, T, cs, m.lo16_lo, (int) LR);
                        pt.mark(kPfHcUp, cs);
                        if (!bf16_proj(m.gemm, &wuv, m.lo16, m.gated, T_gemm, su, err, 0, m.lo16_lo)) return false;
                        pt.mark(kPfHcInj, cs);
                        if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T_gemm, si, err, 0, m.xn16_lo)) return false;
                        pt.mark(kPfHcMix, cs);
                        gr_mix_r(m.R, m.xn, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, cs, m.mixed_h,
                                 m.mixed_bf_lo, (int) N);
                    }
                    m.gemm.invalidate_iqr_cache();
                    }
                    if (tap_next_attn_mix_ && half == 0 && tap_rows > 0 && l < (int64_t) tap_slot_.size() &&
                        tap_slot_[(size_t) l] >= 0) {
                        float* dst = tap_dev_ +
                                     ((size_t) tap_off * tap_local_.size() + (size_t) tap_slot_[(size_t) l]) * N;
                        if (m.mixed_bf != nullptr) {
                            strata::kernels::df2_tap_bf16_rows(
                                m.mixed_bf + (size_t) tap_t0 * N,
                                m.mixed_bf_lo ? m.mixed_bf_lo + (size_t) tap_t0 * N : nullptr, dst,
                                (int64_t) tap_local_.size() * N, N, (int) tap_rows, cs);
                        } else {
                            strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, dst,
                                                          (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, cs);
                        }
                    }
                    bool lm_bo_bf16 = false;
                    const bool lm_allow_bo_bf16 = !prefill_fp32_ref_enabled() && !strata::kernels::cvec().covers_block_out(l);
                    if (half == 0 && !core::is_qsa_layer(g, l)) {
                        // ======================= GDN (the default path's) =======================
                        const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                              *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                              *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                              *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                              *wsa = need(v, "ssm_a", err);
                        if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                        pt.mark(kPfGdn, cs);
                        float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                        float* conv = state + gdn_state_slots;
                        if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T_gemm, v.name("attn_qkv.weight"), err)) return false;
                        if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T_gemm, v.name("attn_gate.weight"), err)) return false;
                        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T_gemm, v.name("ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T_gemm, v.name("ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
                        pt.mark(kPfGdnConv, cs);
                        if (!prefill_fp32_ref_enabled()) {
                            const ActView qkv{m.qkv, T, C, C, ActDtype::FP32};
                            const ActView ab{m.ab, T, 2 * HV, 2 * HV, ActDtype::FP32};
                            gdn_prepare(conv, qkv, (const float*) wc->data, m.hbuf, ab, (const float*) wdt->data,
                                        (const float*) wsa->data, m.gate, m.beta, EPS, cs, HK, HV);
                        } else {
                            gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, cs, HK, HV);
                            gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, cs, HK, HV);
                        }
                        pt.mark(kPfGdnRec, cs);
                        float* rec_state = state;
                        if (ss.gdn_state_bf16) {
                            strata::kernels::gdn_state_bf16_to_f32(state, gdn_f32_work.ptr, gdn_state_elems, cs);
                            rec_state = gdn_f32_work.ptr;
                        }
                        gdn_recurrence(rec_state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, cs, HK, HV);
                        if (ss.gdn_state_bf16)
                            strata::kernels::gdn_state_f32_to_bf16(gdn_f32_work.ptr, state, gdn_state_elems, cs);
                        pt.mark(kPfGdnOut, cs);
                        m.gemm.invalidate_iqr_cache();
                        if (lm_allow_bo_bf16 &&
                            native_proj_bf16(m.gemm, wo, m.y_h, reinterpret_cast<uint16_t*>(m.bo), T_gemm)) {
                            lm_bo_bf16 = true;
                        } else if (!native_proj(m.gemm, wo, m.y_h, m.bo, T_gemm, v.name("ssm_out.weight"), err)) {
                            return false;
                        }
                        ++gdn_index;
                    } else if (half == 0) {
                        // ======================= QSA (the default path's, without its debug dumps) ==========
                        const core::QsaState& st = ss.qsa_states[qsa_index];
                        const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                              *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                              *wik = need(v, "indexer.k_proj.weight", err),
                                              *wiq = need(v, "indexer.q_proj.weight", err),
                                              *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                              *wiqn = need(v, "indexer.q_norm.weight", err),
                                              *wikn = need(v, "indexer.k_norm.weight", err);
                        if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                        pt.mark(kPfQsa, cs);
                        if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T_gemm, v.name("attn_k.weight"), err)) return false;
                        if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T_gemm, v.name("attn_v.weight"), err)) return false;
                        const bool fused_i4r = st.kv_i4r != 0 && !prefill_fp32_ref_enabled();
                        bool lm_qf_bf16 = false;
                        if (!prefill_fp32_ref_enabled() && !fused_i4r && QDIM == NH * 256 &&
                            native_proj_bf16(m.gemm, wq, m.mixed_h, reinterpret_cast<uint16_t*>(m.Qf), T_gemm)) {
                            lm_qf_bf16 = true;
                        } else if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T_gemm, v.name("attn_q.weight"), err)) {
                            return false;
                        }
                        if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T_gemm, v.name("indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        if (!bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T_gemm, v.name("indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        const bool staged = staged_kv(st);
                        const bool kv_resident_covers =
                            staged && st.kv_mode == 2 && st.n_slots > 0 && (p0 + T) <= st.n_slots * s.page_size;
                        const bool staged_read = staged && !kv_resident_covers;
                        const auto* kv_plane = &m.stage;
                        // the chunk's cells reach the host copy by DMA from the staging pool (or resident VRAM slots
                        // when kv_resident_covers holds), not by the append kernel's stores over the link
                        const bool host_by_dma = core::kv_host_dma_use(
                            core::kv_host_dma(), staged, staged_read ? m.stage.present() : st.host.present());
                        if (!fused_i4r) {
                            kernels::rms_norm_rows(m.Kc, (const float*) wkn->data, 1, m.Kc, nullptr, 256, (int) (T * 2),
                                                   EPS, cs);
                            rope(m.Kc, T, 2, 256, 512, p0, strata::kernels::rope_scaling(), cs);
                        }
                        if (staged_read) {
                            if (layer_kv_plane != nullptr) {
                                kv_plane = layer_kv_plane;
                            } else {
                                pt.mark(kPfKvStage, cs);
                                const int fmt = core::qsa_kv_format(st);
                                const strata::kernels::KvHostPools* next = nullptr;
                                if (pos0 + sc0 > 0) {
                                    const int64_t next_first_end = pos0 + sc0 + std::min(m.T, Sn);
                                    for (int64_t i = l + 1; i < LE; ++i) {
                                        if (!core::is_qsa_layer(g, i)) continue;
                                        const auto& candidate = ss.qsa_states[qsa_index + 1];
                                        if (staged_kv(candidate) && core::qsa_kv_format(candidate) == fmt &&
                                            !(candidate.kv_mode == 2 && candidate.n_slots > 0 &&
                                              next_first_end <= candidate.n_slots * s.page_size))
                                            next = &candidate.host;
                                        break;
                                    }
                                }
                                kv_plane = &kv_prefetch.stage(st.host, fmt, (p0 + s.page_size - 1) / s.page_size,
                                                              next, (pos0 + sc0 + s.page_size - 1) / s.page_size);
                                layer_kv_plane = kv_plane;
                                pt.mark(kPfQsa, cs);
                            }
                        }
                        if (fused_i4r) {
                            strata::kernels::QkNormRopeFwhtKvI4r f3;
                            f3.q_in = m.Qf; f3.q_out = m.q; f3.q_in_head_stride = 512;
                            f3.q_norm = (const float*) wqn->data;
                            f3.k_in = m.Kc; f3.v_in = m.Vc; f3.k_norm = (const float*) wkn->data;
                            f3.eps = EPS; f3.n_rot = 64; f3.rope = strata::kernels::rope_scaling();
                            f3.pos0 = p0; f3.n_tok = T;
                            f3.k_i4r = st.k_i4r; f3.v_i4r = st.v_i4r; f3.i4r_bits = st.kv_i4r;
                            f3.k_sink = st.k_sink; f3.v_sink = st.v_sink;
                            f3.page_table = st.page_table;
                            f3.host = (!host_by_dma && st.host.present()) ? &st.host : nullptr;
                            f3.stage = staged_read ? kv_plane : nullptr;
                            strata::kernels::qk_norm_rope_fwht_kv_i4r(f3, s, cs);
                        } else if (st.kv_hybrid) {   // K8V4: K INT8 unrotated, V rotated Q4_0 (only V and the output rotate)
                            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
                            const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                                               hv = strata::kernels::kv_hybrid_v_half(st.host),
                                                               sk = strata::kernels::kv_hybrid_k_half(*kv_plane),
                                                               sv = strata::kernels::kv_hybrid_v_half(*kv_plane);
                            const bool mirror = st.host.present() && !host_by_dma;
                            kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                                      st.k_q, st.k_q, st.k_scale, st.k_scale, cs, mirror ? &hk : nullptr,
                                      staged_read ? &sk : nullptr);
                            strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, cs,
                                                          mirror ? &hv : nullptr, staged_read ? &sv : nullptr);
                        } else {
                            if (st.kv_i4r != 0) {
                                strata::kernels::fwht_i4r(m.Kc, T * 2, (int) s.head_dim, false, cs);
                                strata::kernels::fwht_i4r(m.Vc, T * 2, (int) s.head_dim, false, cs);
                            } else if (st.kv_rot) {
                                strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, cs);
                                strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
                            }
                            if (st.kv_i4r != 0)
                                strata::kernels::kv_append_i4r_prompt(st.k_i4r, st.v_i4r, st.kv_i4r, st.page_table, p0,
                                                                      T, m.Kc, m.Vc, s, cs,
                                                                      host_by_dma ? nullptr : &st.host,
                                                                      staged_read ? kv_plane : nullptr, st.k_sink,
                                                                      st.v_sink);
                            else if (st.kv_q4)
                                strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, cs,
                                                              host_by_dma ? nullptr : &st.host,
                                                              staged_read ? kv_plane : nullptr);
                            else
                                kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                                          st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, cs,
                                          host_by_dma ? nullptr : &st.host, staged_read ? kv_plane : nullptr);
                        }
                        if (host_by_dma)
                            strata::kernels::kv_unstage_to_host(
                                staged_read ? pools_of(*kv_plane, m.ident_table) : core::qsa_attn_pools(st), st.host,
                                core::qsa_kv_format(st), p0 / s.page_size, (p0 + T + s.page_size - 1) / s.page_size,
                                s, cs);
                        if (st.kv_mode == 2 && st.host.present() && st.n_slots > 0 &&
                            (p0 + T - 1) / s.page_size - p0 / s.page_size >= st.n_slots) {
                            const int64_t b1 = (p0 + T + s.page_size - 1) / s.page_size;
                            const int64_t b0 = std::max<int64_t>(0, b1 - st.n_slots);
                            strata::kernels::kv_ring_restore(core::qsa_attn_pools(st), st.host, core::qsa_kv_format(st),
                                                             b0, b1, st.n_slots, s, cs);
                        }
                        if (!fused_i4r) {
                            if (lm_qf_bf16) {
                                strata::kernels::rms_norm_rope_heads_bf16(
                                    reinterpret_cast<const uint16_t*>(m.Qf), NH * 512, 512, (const float*) wqn->data,
                                    m.q, QDIM, T, NH, 256, 64, EPS, p0, strata::kernels::rope_scaling(), cs);
                            } else {
                                split_q(m.Qf, m.q, T, cs, NH);
                                kernels::rms_norm_rows(m.q, (const float*) wqn->data, 1, m.q, nullptr, 256,
                                                       (int) (T * NH), EPS, cs);
                                rope(m.q, T, NH, 256, QDIM, p0, strata::kernels::rope_scaling(), cs);
                            }
                            if (st.kv_i4r != 0) strata::kernels::fwht_i4r(m.q, T * NH, (int) s.head_dim, false, cs);
                            else if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * NH, cs);
                        }
                        kernels::rms_norm_rows(m.q_idx, (const float*) wiqn->data, 1, m.q_idx, nullptr, 128,
                                               (int) (T * 4), EPS, cs);
                        rope(m.q_idx, T, 4, 128, 512, p0, strata::kernels::rope_scaling(), cs);
                        const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                            st.idx_pooled_q8, st.idx_pooled_q8_s, st.idx_dead_q8, st.idx_dead_q8_s};
                        pt.mark(kPfQsaIdx, cs);
                        try {
                            strata::kernels::native_qsa_indexer_append_batch(m.idx_raw, T, p0, 0, (const float*) wikn->data,
                                                                             EPS, ib, s, st.max_cells,
                                                                             strata::kernels::rope_scaling(), cs);
                            if (st.twindex != nullptr && st.twindex_layer >= 0)
                                st.twindex->compress_prompt_chunk(st.twindex_layer, p0, T, cs);
                        } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
                        pt.mark(kPfQsaSel, cs);
                        const bool use_tw = st.twindex != nullptr && st.twindex_layer >= 0;
                        const int64_t chunk_active = std::min<int64_t>(
                            (int64_t) steps_h[(size_t) ((T - 1) * strata::kernels::kStepCount +
                                                        strata::kernels::kStepNBid)] + 1,
                            m.max_blocks);
                        const float* tw_pooled =
                            use_tw ? tw_stage.stage(st.idx_pooled, chunk_active,
                                                    std::min<int64_t>((pos0 + n) / 4 + 1, m.max_blocks), cs)
                                   : nullptr;
                        const float* score_pooled = use_tw ? tw_pooled : st.idx_pooled;
                        const size_t sel_cap_bytes = (size_t) m.sel_batch * (size_t) m.max_blocks * sizeof(float);
                        int64_t pooled_bf_ready = 0;
                        for (int64_t q0 = 0; q0 < T; ) {
                            int64_t nb = std::min(m.sel_batch, T - q0);
                            if (!(use_tw && score_pooled == nullptr) && m.max_blocks > 0 && T - q0 > m.sel_batch) {
                                const int64_t a0 = std::min<int64_t>(
                                    (int64_t) steps_h[(size_t) (q0 * strata::kernels::kStepCount +
                                                                strata::kernels::kStepNBid)] + 1,
                                    m.max_blocks);
                                const int64_t ld_est = std::min<int64_t>(m.max_blocks, ((a0 + 512 + 63) / 64) * 64);
                                const int64_t fit_q =
                                    ld_est > 0 ? ((int64_t) (sel_cap_bytes / ((size_t) ld_est * sizeof(uint16_t))) &
                                                  ~int64_t{31})
                                               : m.sel_batch;
                                const int64_t want =
                                    std::min<int64_t>({T - q0, int64_t{2048}, std::max<int64_t>(m.sel_batch, fit_q)});
                                const int64_t a_hi = std::min<int64_t>(
                                    (int64_t) steps_h[(size_t) ((q0 + want - 1) * strata::kernels::kStepCount +
                                                                strata::kernels::kStepNBid)] + 1,
                                    m.max_blocks);
                                const int64_t ld_hi = std::min<int64_t>(m.max_blocks, ((a_hi + 63) / 64) * 64);
                                const int64_t exact_fit =
                                    ld_hi > 0 ? ((int64_t) (sel_cap_bytes / ((size_t) ld_hi * sizeof(uint16_t))) &
                                                 ~int64_t{31})
                                              : m.sel_batch;
                                nb = std::min<int64_t>(want, std::max<int64_t>(m.sel_batch, exact_fit));
                            }
                            const int32_t* steps0 = steps_d + q0 * strata::kernels::kStepCount;
                            const int64_t active = (int64_t) steps_h[(size_t) ((q0 + nb - 1) * strata::kernels::kStepCount +
                                                                               strata::kernels::kStepNBid)] + 1;
                            if (use_tw && score_pooled == nullptr) {
                                st.twindex->select_const_steps(st.twindex_layer, st.idx_dead, m.q_idx + q0 * 512, steps0, nb,
                                                               m.cap, s, m.sel_ids + q0 * m.cap, cs, active);
                            } else {
                                strata::kernels::qsa_select_prefill(score_pooled, st.idx_dead, m.q_idx + q0 * 512, steps0, nb,
                                                                    m.max_blocks, active, m.cap, s, m.sel_scores,
                                                                    m.sel_ids + q0 * m.cap, cs, pooled_bf_ready,
                                                                    sel_cap_bytes);
                                pooled_bf_ready = active;
                            }
                            q0 += nb;
                        }
                        strata::kernels::QsaAttnPools pools = staged_read ? pools_of(*kv_plane, m.ident_table)
                                                                          : core::qsa_attn_pools(st);
                        if (staged_read) {
                            pools.k_sink = st.k_sink;
                            pools.v_sink = st.v_sink;
                        } else if (kv_resident_covers) {
                            pools.sparse_host = false;
                            pools.host = {};
                        }
                        pt.mark(kPfQsaAttn, cs);
                        const bool lm_wo_v2 = (wo->iq != nullptr && wo->iq->form.is_mix_v2());
                        const bool lm_wo_iqr_fuse =
                            !prefill_fp32_ref_enabled() && !st.kv_rot && !st.kv_hybrid &&
                            wo->iq != nullptr && wo->iq->cols == QDIM &&
                            ((wo->iq->form.kind == strata::kernels::iqr::Kind::TrellisMad && wo->iq->form.bits >= 2 &&
                              wo->iq->form.bits <= 7) ||
                             wo->iq->form.kind == strata::kernels::iqr::Kind::SignedI8 ||
                             (lm_wo_v2 && (wo->iq->form.kind == strata::kernels::iqr::Kind::TrellisLut ||
                                           wo->iq->form.kind == strata::kernels::iqr::Kind::TrellisMadG))) &&
                            (lm_wo_v2 ? (wo->iq->form.fwht_block == 0 || wo->iq->form.fwht_block == 128 ||
                                         wo->iq->form.fwht_block == 256)
                                      : (!wo->iq->form.has_256_group() && T_gemm >= 2 &&
                                         strata::kernels::iqr::mma_usable(cs)));
                        int8_t* lm_wo_xq = nullptr;
                        float* lm_wo_xs = nullptr;
                        if (lm_wo_iqr_fuse && m.gemm.scratch() != nullptr) {
                            const size_t scr_b = static_cast<size_t>(m.gemm.scratch_elems()) * sizeof(uint16_t);
                            const size_t xq_b =
                                strata::kernels::iqr::align256(static_cast<size_t>(T_gemm) * static_cast<size_t>(QDIM));
                            const size_t xs_b = strata::kernels::iqr::align256(
                                static_cast<size_t>(T_gemm) * static_cast<size_t>(QDIM / strata::kernels::iqr::kBlockK) *
                                sizeof(float));
                            if (xq_b + xs_b <= scr_b) {
                                auto* sb = reinterpret_cast<uint8_t*>(m.gemm.scratch());
                                lm_wo_xq = reinterpret_cast<int8_t*>(sb);
                                lm_wo_xs = reinterpret_cast<float*>(sb + xq_b);
                            }
                        }
                        bool lm_epi_applied = false;
                        strata::kernels::QsaAttnEpilogue lm_epi{};
                        const strata::kernels::QsaAttnEpilogue* lm_epi_ptr = nullptr;
                        if (!prefill_fp32_ref_enabled() && !st.kv_rot && !st.kv_hybrid && QDIM == NH * 256) {
                            lm_epi.q_gate = m.Qf;
                            lm_epi.gate_bf16 = lm_qf_bf16;
                            lm_epi.i4r_inv = (pools.k_i4r != nullptr);
                            if (lm_wo_xq != nullptr && lm_wo_xs != nullptr) {
                                lm_epi.out_xq = lm_wo_xq;
                                lm_epi.out_xs = lm_wo_xs;
                                if (lm_wo_v2) {
                                    const int fb = wo->iq->form.fwht_block;
                                    lm_epi.rotated = (fb == 128);
                                    lm_epi.rot256 = (fb == 256);
                                    lm_epi.xform_smooth_inv = (fb > 0) ? wo->iq->xform_smooth_inv : nullptr;
                                    lm_epi.xform_sign = (fb > 0) ? wo->iq->xform_sign : nullptr;
                                    lm_epi.act_scale = (fb > 0) ? (1.0f / std::sqrt(static_cast<float>(fb))) : 1.0f;
                                    lm_epi.zero_empty_scale = true;
                                } else {
                                    lm_epi.rotated = wo->iq->form.rotated;
                                }
                            } else {
                                lm_epi.out_f16 = m.attn_h;
                            }
                            lm_epi.applied = &lm_epi_applied;
                            lm_epi_ptr = &lm_epi;
                        }
                        const int64_t lm_i4r_phys_pages =
                            (pools.k_i4r != nullptr)
                                ? (staged_read
                                       ? ((p0 + T + s.page_size - 1) / s.page_size)
                                       : ((st.kv_mode == 0 || kv_resident_covers)
                                              ? std::min<int64_t>(st.n_slots, (p0 + T + s.page_size - 1) / s.page_size)
                                              : st.n_slots))
                                : 0;
                        qsa_attention(m.q, pools, m.sel_ids, steps_d, m.cap, s,
                                      m.attn_union_scratch ? m.attn_union_scratch : m.attn_scratch, m.attn, T,
                                      m.attn_batch, st.kv_rot || st.kv_hybrid, cs, m.attn_union_scratch_bytes,
                                      lm_epi_ptr, lm_i4r_phys_pages);
                        pt.mark(kPfQsa, cs);
                        m.gemm.invalidate_iqr_cache();
                        if (lm_epi_applied && lm_epi.out_xq != nullptr) {
                            if (T_gemm > T) {
                                const size_t pad_xs =
                                    static_cast<size_t>(T_gemm - T) *
                                    static_cast<size_t>(QDIM / strata::kernels::iqr::kBlockK) * sizeof(float);
                                strata::gpu::memset_async(
                                    lm_wo_xs +
                                        static_cast<size_t>(T) * static_cast<size_t>(QDIM / strata::kernels::iqr::kBlockK),
                                    0, pad_xs, cs);
                            }
                            if (lm_allow_bo_bf16) {
                                strata::kernels::iqr::gemm_bf16(*wo->iq, lm_wo_xq, lm_wo_xs, static_cast<int>(T_gemm),
                                                                reinterpret_cast<uint16_t*>(m.bo), N, cs);
                                lm_bo_bf16 = true;
                            } else {
                                strata::kernels::iqr::gemm(*wo->iq, lm_wo_xq, lm_wo_xs, static_cast<int>(T_gemm), m.bo,
                                                           N, cs);
                            }
                        } else {
                            if (!lm_epi_applied) {
                                kernels::native_qsa_gate_apply(m.attn, m.Qf, nullptr, (int) (T * NH), 256, cs, m.attn_h,
                                                               lm_qf_bf16);
                            }
                            if (lm_allow_bo_bf16 &&
                                native_proj_bf16(m.gemm, wo, m.attn_h, reinterpret_cast<uint16_t*>(m.bo), T_gemm)) {
                                lm_bo_bf16 = true;
                            } else if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T_gemm, v.name("attn_output.weight"),
                                                    err)) {
                                return false;
                            }
                        }
                        ++qsa_index;
                    } else {
                        // ======================= the FFN half: router + shared expert now, the experts later =========
                        const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                              *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                              *wsg = need(v, "ffn_gate_shexp.weight", err),
                                              *wsu = need(v, "ffn_up_shexp.weight", err),
                                              *wsd = need(v, "ffn_down_shexp.weight", err);
                        if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                        pt.mark(kPfRouter, cs);
                        if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T_gemm, v.name("ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
                        route(m.logits, lb.ids + t0 * K, lb.w + t0 * K, T, NE, cs, (int) K);
                        if (!native_proj(m.gemm, wsg, m.mixed_h, m.sgate, T_gemm, v.name("ffn_gate_shexp.weight"), err)) return false;
                        if (!native_proj(m.gemm, wsu, m.mixed_h, m.sup, T_gemm, v.name("ffn_up_shexp.weight"), err)) return false;
                        swiglu_pair(m.sgate, m.sup, m.sh_h, T, cs, FF);
                        m.gemm.invalidate_iqr_cache();
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T_gemm, v.name("ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T_gemm, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T_gemm, 1, N, 0, true);
                        moe_shared_init(m.shared, m.sg, acc, T, cs, N);
                        break;   // the FFN half's write waits for the experts (the next layer, or the final pass)
                    }
                    // ---- the attention half's write, fused with the FFN half's norm (and L2 ring strip when eligible)
                    const core::WeightRef* wnn = need(v, "hc_ffn_norm.weight", err);
                    if (!wnn) return false;
                    pt.mark(kPfHcWrite, cs);
                    if (strata::kernels::cvec().covers_block_out(l, 0)) {
                        try {
                            strata::kernels::cvec_apply_block_out(m.bo, l, T, N, cs, 0);
                        } catch (const std::exception& e) {
                            err = std::string("prefill (layer-major): ") + e.what();
                            return false;
                        }
                    }
                    bool lm_ring_done = false;
                    if (lm_hc_fuse && lm_hc_strip_b > 0 && T > lm_hc_strip_b && m.mixed_bf_lo == nullptr) {
                        const core::WeightRef* win = v.get("hc_ffn_inject.weight");
                        const core::WeightRef* wd_n = v.get("hc_ffn_down.weight");
                        const core::WeightRef* wu_n = v.get("hc_ffn_up.weight");
                        const bool win_ok =
                            (win != nullptr && win->kind == core::WeightKind::Bf16InF32 && win->data != nullptr);
                        if (win_ok && wd_n != nullptr && wu_n != nullptr) {
                            core::WeightRef wdv_n = *wd_n, wuv_n = *wu_n;
                            if (wd_n->data == nullptr) wdv_n.data = core::hc_bf16_view(wd_n, 0, cs);
                            if (wu_n->data == nullptr) wuv_n.data = core::hc_bf16_view(wu_n, 1, cs);
                            if (wdv_n.kind == core::WeightKind::Bf16InF32 && wdv_n.data != nullptr &&
                                wuv_n.kind == core::WeightKind::Bf16InF32 && wuv_n.data != nullptr &&
                                hc_up_fuse_pick(m.gemm, &wuv_n, m.lo16, m.xn16, m.gated, m.mixed, m.mixed_bf,
                                                m.mixed_h, m.mixed_bf_lo, T, T_gemm, N, LR, cs)) {
                                for (int64_t st0 = 0; st0 < T;) {
                                    const int64_t rem = T - st0;
                                    const int64_t bt = (rem <= lm_hc_strip_b + 64) ? rem : lm_hc_strip_b;
                                    const float* bo_p =
                                        lm_bo_bf16
                                            ? reinterpret_cast<const float*>(
                                                  reinterpret_cast<const uint16_t*>(m.bo) + st0 * N)
                                            : (m.bo + st0 * N);
                                    gr_write_norm_rs_inj(m.R + st0 * D, bo_p, m.inj + st0 * HC, HC,
                                                         (const float*) wnn->data, (const uint16_t*) win->data, EPS,
                                                         m.xn + st0 * HC, m.xn16, m.inj + st0 * HC, bt, cs, (int) N,
                                                         lm_bo_bf16);
                                    if (!strata::kernels::fused_gr_down_silu_bf16(
                                            m.xn16, (const uint16_t*) wdv_n.data, m.lo16, bt, cs, (int) N, (int) LR)) {
                                        if (!bf16_proj(m.gemm, &wdv_n, m.xn16, m.lo, bt, "hc_down", err, 0, nullptr))
                                            return false;
                                        gr_silu(m.lo, m.lo16, bt, cs, nullptr, (int) LR);
                                    }
                                    if (!strata::kernels::fused_gr_up_mix_bf16(
                                            m.lo16, (const uint16_t*) wuv_n.data, m.xn16, m.mixed + st0 * N,
                                            m.mixed_bf + st0 * N, bt, cs, m.mixed_h + st0 * N, nullptr, (int) N,
                                            (int) LR)) {
                                        if (!bf16_proj(m.gemm, &wuv_n, m.lo16, m.gated, bt, "hc_up", err, 0, nullptr))
                                            return false;
                                        gr_mix_xn16(m.xn16, m.gated, m.mixed + st0 * N, m.mixed_bf + st0 * N, bt, cs,
                                                    m.mixed_h + st0 * N, nullptr, (int) N);
                                    }
                                    st0 += bt;
                                }
                                lm_inj_ready = false;
                                lm_hc_mixed_ready = true;
                                lm_ring_done = true;
                            }
                        }
                    }
                    if (!lm_ring_done && lm_hc_fuse) {
                        const core::WeightRef* win = v.get("hc_ffn_inject.weight");
                        const bool win_ok =
                            (win != nullptr && win->kind == core::WeightKind::Bf16InF32 && win->data != nullptr);
                        gr_write_norm_rs_inj(m.R, m.bo, m.inj, HC, (const float*) wnn->data,
                                             win_ok ? (const uint16_t*) win->data : nullptr, EPS, m.xn, m.xn16,
                                             win_ok ? m.inj : nullptr, T, cs, (int) N, lm_bo_bf16);
                        lm_inj_ready = win_ok;
                    } else if (!lm_ring_done) {
                        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.xn, m.xn16, T, cs,
                                         m.xn16_lo, (int) N, lm_bo_bf16);
                    }
                }
                if (!lb.r_dev) {   // down on the copy stream once this sub-chunk's work is done
                    strata::gpu::event_record(lb.ev_done[c & 1], cs);
                    strata::gpu::stream_wait_event(m.copy, lb.ev_done[c & 1]);
                    if (!strata::gpu::copy_async(lb.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4, m.copy)) {
                        err = "prefill (layer-major): the residual rows' download failed";
                        return false;
                    }
                    strata::gpu::event_record(lb.ev_out[c & 1], m.copy);
                }
            }
            ms_attn += ms_since(ta);
            if (l == LE) break;
            if (!lm_experts(l, Sn)) return false;
        }
        if (next_ != nullptr) {   // all sub-chunks landed: sync both streams and dispatch to persistent link worker
            if (!strata::gpu::stream_sync(cs) || !strata::gpu::stream_sync(m.copy)) {
                err = std::string("prefill (layer-major): the layer split's hand-off: ") + strata::gpu::last_error();
                return false;
            }
            // this stage's state is at the super-chunk's end now
            if (on_stage_chunk && !on_stage_chunk(pos0 + sc0 + Sn, err)) return false;
            Prefill* const nx = lm_next();
            if (lb.hand_transport == strata::core::TransportKind::DualStaging) {
                if (lm_next_run_.valid() && !lm_next_run_.get()) {
                    err = lm_next_err_;
                    return false;
                }
                std::memcpy(nx->impl_->lm.R_in_own, lb.R_out, (size_t) Sn * D * lb.hand_elem_bytes);
            }
            lm_next_err_.clear();
            if (!m.lm_worker) m.lm_worker = std::make_unique<JobThread>();
            lm_next_run_ = m.lm_worker->submit(std::packaged_task<bool()>([this, nx, tokens, sc0, Sn, pos0] {
                return nx->run_layer_major(tokens + sc0, Sn, pos0 + sc0, lm_next_err_);
            }));
        }
    }
    lm_mid_ = false;
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (ple_next.valid()) ple_next.wait();
    if (mix_mode) m.mix_moe->reset_prefetch(cs);
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("prefill: ") + strata::gpu::last_error();
        return false;
    }
    if (!strata::gpu::stream_sync(m.copy)) {
        err = std::string("prefill: expert copy stream: ") + strata::gpu::last_error();
        return false;
    }
    if (m.stager && m.stager->failed.exchange(false)) {   // a transient source's copy_blob failed
        err = "prefill: the expert source could not copy a blob";
        return false;
    }
    stats_.ms_total += ms_since(t_start);
    std::fprintf(stderr, "xestrata prefill: layer-major (layers %lld..%lld): %lld tokens in %lld super-chunk(s) of up to %lld "
                         "(R in %s%s, %lld MiB VRAM free before), %lld expert blobs streamed (%.1f MB), %lld resident, %lld "
                         "expert groups (%lld on the FP16 path); %.0f ms (host: enqueueing the attention halves %.0f, the "
                         "experts %.0f: waiting for the attention halves %.0f, the routing tables %.0f)\n",
                 (long long) LB, (long long) LE, (long long) n, (long long) lm_supers, (long long) S,
                 lb.r_dev ? "VRAM" : "pinned RAM",
                 lb.borrowed ? (", borrowed " + std::to_string(lb.borrow_hi - lb.borrow_lo) + " cache slots").c_str() : "",
                 (long long) lb.free_mib, (long long) lm_streamed,
                 (double) lm_bytes / 1e6, (long long) lm_resident, (long long) lm_groups, (long long) lm_groups_f16,
                 ms_since(t_start), ms_attn, ms_experts, ms_wait_a, ms_host_tables);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        for (double x : pt.ms) total += x;
        std::string line;
        char b[96];
        for (int i = 0; i < kPfCount; ++i) {
            if (pt.ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", kPfNames[i], pt.ms[i], total > 0 ? 100.0 * pt.ms[i] / total : 0.0);
            line += b;
        }
        std::fprintf(stderr, "xestrata prefill timing (layer-major): %lld tokens, GPU timeline %.0f ms:%s\n",
                     (long long) n, total, line.c_str());
    }
    return true;
}

void Prefill::set_loop_request(int passes, float cd_omega, bool cd_thinking, bool in_thinking) {
    const auto& la = strata::kernels::flash_loop::adapter();
    const bool bypass = la.loaded() && passes == 1;
    for (Prefill* p = this; p != nullptr; p = p->lm_next()) {
        p->loop_req_set_ = true;
        p->loop_bypass_ = bypass;
        p->loop_cd_omega_ = cd_omega;
        p->loop_cd_thinking_ = cd_thinking;
        p->loop_cd_in_thinking_ = in_thinking;
    }
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    // Layer-major prefill (XESTRATA_PREFILL_LAYER_MAJOR=auto|1|0, default auto): automatically switches on for
    // multi-chunk prompts where experts are streamed from host/SSD (small VRAM / small chunk), using free VRAM or a
    // borrowed workspace from ExpertCache slots.
    const LmMode mode = lm_mode();
    auto auto_wants_lm = [&]() -> bool {
        if (mode != LmMode::Auto || !impl_ || impl_->g == nullptr || impl_->T <= 0) return false;
        if (n < 2 * impl_->T) return false;
        if (impl_->mix_moe != nullptr) {
            if (impl_->mix_moe->all_gpu_resident()) return false;
            const uint64_t cpu_b = impl_->mix_moe->moe_cpu_bytes();
            const size_t tot_e = impl_->mix_moe->total_expert_count();
            const double res_frac =
                tot_e > 0 ? (double) impl_->mix_moe->gpu_expert_count() / (double) tot_e : 1.0;
            return cpu_b >= (128ull << 20) || res_frac < 0.98;
        }
        int64_t total_pairs = 0, res_pairs = 0;
        for (const Prefill* p = this; p != nullptr; p = p->lm_next()) {
            if (!p->impl_ || !p->impl_->g) return false;
            const int64_t ne = p->impl_->g->n_expert;
            const int64_t lb = p->stage_lb_, le = p->stage_le_;
            if (ne <= 0 || le <= lb) continue;
            total_pairs += (le - lb) * ne;
            if (p->impl_->host_res && p->impl_->cache) {
                for (int64_t l = lb; l < le; ++l)
                    for (int64_t e = 0; e < ne; ++e)
                        if (p->impl_->host_res[(size_t) l * (size_t) ne + (size_t) e] >= 0) ++res_pairs;
            }
        }
        const double res_frac = total_pairs > 0 ? (double) res_pairs / (double) total_pairs : 1.0;
        return res_frac < 0.85 && (impl_->T <= 2048 || n >= 4 * impl_->T);
    };
    if (hand_in_ == nullptr && impl_ &&
        !(strata::kernels::flash_loop::adapter().loaded() && !loop_bypass_) &&
        (mode == LmMode::Force || auto_wants_lm())) {
        std::string why;
        if (lm_prepare_chain(n, why) > 0) {
            bool ok = run_layer_major(tokens, n, pos0, err);
            std::string drain_err;   // a layer split: the later stages' last super-chunk
            if (!lm_drain(drain_err) && ok) {
                ok = false;
                err = drain_err;
            }
            for (Prefill* p = this; p != nullptr; p = p->lm_next()) p->lm_mid_ = false;
            lm_release_chain();
            return ok;
        }
        if (mode == LmMode::Force) {
            static std::string said;
            if (why != said) {
                said = why;
                std::fprintf(stderr, "xestrata prefill: layer-major off for this prompt: %s\n", why.c_str());
            }
        }
    }
    return run_impl(tokens, n, pos0, err);
}

// ---- the next stage in this process (PrefillLink)

void handoff_piece(int64_t T, int P, int i, int64_t& r0, int64_t& nr) {
    if (T <= 0 || P <= 0 || i < 0 || i >= P) {
        r0 = 0;
        nr = 0;
        return;
    }
    const int64_t eff_p = std::min<int64_t>(T, P);
    if (i >= eff_p) {
        r0 = T;
        nr = 0;
        return;
    }
    const int64_t q = T / eff_p;
    const int64_t r = T % eff_p;
    r0 = (int64_t) i * q + std::min<int64_t>(i, r);
    nr = q + (i < r ? 1 : 0);
}

bool PrefillLink::chunk_bundle(const HandoffBundle& bundle, const int64_t* tokens, int64_t T, int64_t p0,
                               std::string& err) {
    if (bundle.preloaded_in_R) {
        err = "prefill link does not support preloaded_in_R outside InProcessPrefill";
        return false;
    }
    if (bundle.landed != nullptr && bundle.pieces > 0) {
        for (int i = 0; i < bundle.pieces; ++i) {
            bool ok = false;
            if (bundle.src_dev >= 0) {
                const core::OnDevice on_tx(bundle.src_dev);
                ok = strata::gpu::event_sync(bundle.landed[i]);
            } else {
                ok = strata::gpu::event_sync(bundle.landed[i]);
            }
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off: ") + strata::gpu::last_error();
                return false;
            }
        }
    }
    return chunk_ex(bundle.src_buf, bundle.on_device, bundle.bf16, tokens, T, p0, err);
}

bool PrefillLink::chunk_pieces(const float* rows, gpu::Event* const* landed, int pieces, const int64_t* tokens,
                               int64_t T, int64_t p0, std::string& err) {
    for (int i = 0; i < pieces; ++i)
        if (!strata::gpu::event_sync(landed[i])) {
            err = std::string("prefill: the layer split's hand-off: ") + strata::gpu::last_error();
            return false;
        }
    return chunk(rows, tokens, T, p0, err);
}

// STRATA_HANDOFF_PIPE: the next stage's chunks' thread
struct InProcessPrefill::Worker : JobThread {};

InProcessPrefill::InProcessPrefill() = default;

InProcessPrefill::~InProcessPrefill() {
    if (run_.valid()) run_.wait();   // the chain's last chunk, before the thread that would run the next one goes
}

bool InProcessPrefill::start(const int64_t* tokens, int64_t T, int64_t p0) {
    if (!worker_) worker_ = std::make_unique<Worker>();
    run_ = worker_->submit(
        std::packaged_task<bool()>([this, tokens, T, p0] { return next_->run(tokens, T, p0, err_); }));
    return true;
}

bool InProcessPrefill::chunk(const float* rows, const int64_t* tokens, int64_t T, int64_t p0, std::string& err) {
    (void) err;
    next_->accept_rows(rows);
    return start(tokens, T, p0);
}

bool InProcessPrefill::chunk_ex(const void* rows, bool on_device, bool bf16, const int64_t* tokens, int64_t T,
                                int64_t p0, std::string& err) {
    (void) err;
    next_->accept_rows_ex(rows, on_device, bf16);
    return start(tokens, T, p0);
}

bool InProcessPrefill::chunk_bundle(const HandoffBundle& bundle, const int64_t* tokens, int64_t T, int64_t p0,
                                    std::string& err) {
    (void) err;
    next_->accept_bundle(bundle);
    return start(tokens, T, p0);
}

bool InProcessPrefill::chunk_pieces(const float* rows, gpu::Event* const* landed, int pieces, const int64_t* tokens,
                                    int64_t T, int64_t p0, std::string& err) {
    (void) err;
    next_->accept_rows(rows, landed, pieces);
    return start(tokens, T, p0);
}

bool InProcessPrefill::wait(std::string& err) {
    if (!run_.valid() || run_.get()) return true;
    err = err_;
    return false;
}

}  // namespace strata::prefill
