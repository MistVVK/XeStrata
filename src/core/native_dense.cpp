// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 ruc1j
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 hiruhiru2005
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/core/native_dense.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/run_manifest.hpp"
#include "strata/core/startup_staging_pool.hpp"
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/pinned_copy.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <limits>
#include <memory>
#include <set>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core {
namespace {
std::map<std::string, DenseNqEntry> g_dense_nq;
std::string g_dense_nq_file;

struct DenseUploadJob {
    const uint8_t* src = nullptr;
    void* dst = nullptr;
    uint64_t bytes = 0;
    uint8_t post_op = 0;   // 0 none, 1 Q6_K rows, 2 Q8_0 rows
    int ne0 = 0;
    int ne1 = 0;
    const uint8_t* release_src = nullptr;
    size_t release_bytes = 0;
};

inline void dense_cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

bool dense_pipeline_enabled() noexcept {
    static const bool on = [] {
        const char* v = strata::env_get("DENSE_PIPELINE");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

void enqueue_dense_post_op(const DenseUploadJob& j, sycl::queue& compute) {
    if (j.post_op == 1)
        strata::kernels::native_q6_k_to_rows(j.dst, j.ne0, j.ne1, &compute);
    else if (j.post_op == 2)
        strata::kernels::native_q8_0_to_rows(j.dst, j.ne0, j.ne1, &compute);
}

bool run_dense_upload_serial(const std::vector<DenseUploadJob>& jobs, sycl::queue& compute, std::string& err) {
    for (const DenseUploadJob& j : jobs) {
        if (j.bytes > 0 && !strata::gpu::copy(j.dst, j.src, (size_t) j.bytes)) {
            err = std::string("native dense upload: ") + strata::gpu::last_error();
            return false;
        }
        if (j.release_src != nullptr && j.release_bytes > 0)
            strata::core::release_mapped_pages(j.release_src, j.release_bytes);
        enqueue_dense_post_op(j, compute);
    }
    return true;
}

bool run_dense_upload_pipeline(const std::vector<DenseUploadJob>& jobs, sycl::queue& compute, std::string& err) {
    if (jobs.empty()) return true;
    if (!dense_pipeline_enabled() || jobs.size() < 2) return run_dense_upload_serial(jobs, compute, err);

    uint64_t max_bytes = 0;
    for (const DenseUploadJob& j : jobs) max_bytes = std::max(max_bytes, j.bytes);
    if (max_bytes == 0) return true;

    size_t chunk = 4u << 20;
    if (max_bytes < chunk) chunk = std::max<size_t>(64u << 10, (size_t) ((max_bytes + 4095u) & ~uint64_t{4095}));
    const size_t stride = (chunk + 63u) & ~size_t{63};

    // Plan chunks in ascending source address (= file offset) order, never crossing a tensor.
    std::vector<uint32_t> order;
    order.reserve(jobs.size());
    for (uint32_t i = 0; i < (uint32_t) jobs.size(); ++i)
        if (jobs[i].bytes > 0) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return jobs[a].src < jobs[b].src; });

    struct Chunk {
        uint32_t pos = 0;
        uint64_t off = 0;
        uint64_t len = 0;
    };
    std::vector<Chunk> chunks;
    std::vector<uint64_t> remaining(jobs.size(), 0);
    for (uint32_t pos : order) {
        const DenseUploadJob& j = jobs[pos];
        for (uint64_t at = 0; at < j.bytes; at += chunk) {
            const uint64_t len = std::min<uint64_t>(chunk, j.bytes - at);
            chunks.push_back({pos, at, len});
            ++remaining[pos];
        }
    }
    const int64_t N = (int64_t) chunks.size();
    if (N < 2) return run_dense_upload_serial(jobs, compute, err);

    struct Guard {
        void* slab = nullptr;
        bool owns_s = false;
        std::vector<strata::gpu::Event*> evs;
        bool owns_e = false;
        bool dma_issued = false;
        ~Guard() {
            if (dma_issued) (void) strata::gpu::stream_sync(nullptr);
            if (owns_e)
                for (strata::gpu::Event* e : evs)
                    if (e != nullptr) strata::gpu::event_destroy(e);
            if (owns_s && slab != nullptr) strata::gpu::free(slab);
        }
    } guard;
    size_t S = 0;

    if (StartupStagingPool* pool = StartupStagingPool::active_for_current_device();
        pool != nullptr && pool->slab_bytes() > 64u) {
        const size_t fit = (pool->slab_bytes() - 64u) / stride;
        const size_t ev_fit = pool->events().size();
        if (fit >= 4 && ev_fit >= 4) {
            S = std::min<size_t>({fit, ev_fit, (size_t) N, size_t{16}});
            guard.slab = pool->slab();
            guard.evs.assign(pool->events().begin(), pool->events().begin() + (std::ptrdiff_t) S);
        }
    }

    if (S == 0) {
        const size_t want_s = std::min<size_t>((size_t) N, size_t{16});
        for (size_t try_s = want_s; try_s >= 4; try_s /= 2) {
            if (try_s <= (std::numeric_limits<size_t>::max() - 64u) / stride &&
                strata::gpu::alloc_host(&guard.slab, try_s * stride + 64u)) {
                guard.owns_s = true;
                S = try_s;
                break;
            }
        }
        if (S >= 4) {
            guard.evs.reserve(S);
            guard.owns_e = true;
            for (size_t i = 0; i < S; ++i) {
                strata::gpu::Event* ev = nullptr;
                if (!strata::gpu::event_create(&ev, false)) break;
                guard.evs.push_back(ev);
            }
            if (guard.evs.size() < S) S = 0;
        }
    }
    if (S < 4) return run_dense_upload_serial(jobs, compute, err);

    uint8_t* const stage_base =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(guard.slab) + 63u) & ~uintptr_t{63});
    auto& events = guard.evs;
    const int64_t Si = (int64_t) S;
    const int64_t F = std::clamp<int64_t>(Si / 2, 2, Si - 2);
    const int64_t B = std::clamp<int64_t>(2, 1, std::min<int64_t>(F, Si - F + 1));
    const unsigned hw = std::thread::hardware_concurrency();
    const size_t W = std::min<size_t>((size_t) std::clamp(hw / 4u, 2u, 4u), (size_t) N);

    std::vector<std::atomic<int64_t>> ticket(S), filled(S);
    for (size_t s = 0; s < S; ++s) {
        ticket[s].store((int64_t) s, std::memory_order_relaxed);
        filled[s].store(-1, std::memory_order_relaxed);
    }
    std::atomic<bool> stop{false};
    std::atomic<int64_t> next_k{0};

    struct WorkerJoin {
        std::atomic<bool>& stop_flag;
        std::vector<std::thread> threads;
        ~WorkerJoin() {
            stop_flag.store(true, std::memory_order_release);
            for (std::thread& t : threads)
                if (t.joinable()) t.join();
        }
    } wjoin{stop, {}};

    auto worker = [&]() {
        for (;;) {
            const int64_t k = next_k.fetch_add(1, std::memory_order_relaxed);
            if (k >= N || stop.load(std::memory_order_acquire)) return;
            const size_t s = (size_t) (k % Si);
            for (unsigned spin = 0; ticket[s].load(std::memory_order_acquire) != k; ++spin) {
                if (stop.load(std::memory_order_acquire)) return;
                if (spin < 64) dense_cpu_pause();
                else std::this_thread::yield();
            }
            const Chunk& c = chunks[(size_t) k];
            const DenseUploadJob& j = jobs[c.pos];
            strata::kernels::cpu::copy_to_pinned(stage_base + s * stride, j.src + c.off, (size_t) c.len, true);
            filled[s].store(k, std::memory_order_release);
        }
    };
    wjoin.threads.reserve(W);
    for (size_t i = 0; i < W; ++i) wjoin.threads.emplace_back(worker);

    std::vector<bool> has_ev(S, false);
    int64_t next_rel = 0;
    for (int64_t k = 0; k < N; ++k) {
        const size_t s = (size_t) (k % Si);
        for (unsigned spin = 0; filled[s].load(std::memory_order_acquire) != k; ++spin) {
            if (spin < 64) dense_cpu_pause();
            else std::this_thread::yield();
        }
        const Chunk& c = chunks[(size_t) k];
        const DenseUploadJob& j = jobs[c.pos];
        guard.dma_issued = true;
        if (!strata::gpu::copy_async(static_cast<uint8_t*>(j.dst) + c.off, stage_base + s * stride, (size_t) c.len,
                                     nullptr)) {
            err = std::string("native dense pipeline upload: ") + strata::gpu::last_error();
            return false;
        }
        const bool is_tail = (B == 1) || (k % B == B - 1) || (k == N - 1);
        if (is_tail) {
            if (!strata::gpu::event_record(events[s], nullptr)) {
                err = std::string("native dense pipeline event: ") + strata::gpu::last_error();
                return false;
            }
            has_ev[s] = true;
        }
        if (--remaining[c.pos] == 0) {
            if (j.release_src != nullptr && j.release_bytes > 0)
                strata::core::release_mapped_pages(j.release_src, j.release_bytes);
            enqueue_dense_post_op(j, compute);
        }
        if (k + 1 >= F) {
            const int64_t done_k = k + 1 - F;
            if (B == 1) {
                const size_t ds = (size_t) (done_k % Si);
                if (has_ev[ds]) {
                    if (!strata::gpu::event_sync(events[ds])) {
                        err = std::string("native dense pipeline wait: ") + strata::gpu::last_error();
                        return false;
                    }
                    has_ev[ds] = false;
                }
                ticket[ds].store(done_k + Si, std::memory_order_release);
                next_rel = done_k + 1;
            } else {
                while (next_rel <= done_k) {
                    const int64_t tail = std::min<int64_t>(next_rel + B - 1, N - 1);
                    if (tail > done_k) break;
                    const size_t ts = (size_t) (tail % Si);
                    if (has_ev[ts]) {
                        if (!strata::gpu::event_sync(events[ts])) {
                            err = std::string("native dense pipeline wait: ") + strata::gpu::last_error();
                            return false;
                        }
                        has_ev[ts] = false;
                    }
                    for (int64_t kk = next_rel; kk <= tail; ++kk)
                        ticket[(size_t) (kk % Si)].store(kk + Si, std::memory_order_release);
                    next_rel = tail + 1;
                }
            }
        }
    }
    if (!strata::gpu::stream_sync(nullptr)) {
        err = std::string("native dense pipeline sync: ") + strata::gpu::last_error();
        return false;
    }
    guard.dma_issued = false;
    return true;
}
}

bool dense_nq_init(const std::string& pack_dir, std::string& err) {
    std::map<std::string, DenseNqEntry> entries;
    const std::string path = pack_dir + "/dense_nq.txt", binary = pack_dir + "/dense_nq.bin";
    std::ifstream in(path);
    if (!in) {
        if (std::filesystem::exists(path) || std::filesystem::exists(binary)) {
            err = "dense_nq: cannot open " + path;
            return false;
        }
        g_dense_nq.clear(); g_dense_nq_file.clear();
        return true;
    }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string name, extra;
        DenseNqEntry e;
        if (!(ss >> name >> e.type >> e.ne0 >> e.ne1 >> e.offset >> e.bytes) || (ss >> extra) ||
            (name != "output.weight" && !(name.rfind("blk.", 0) == 0 && name.ends_with(".attn_gate.weight"))) ||
            (e.type != 11 && e.type != 12 && e.type != 13) || e.ne0 <= 0 || e.ne0 > INT_MAX ||
            e.ne1 <= 0 || e.ne1 > INT_MAX || e.ne0 % 256 ||
            e.bytes != strata::kernels::native_mmvq_weight_bytes(e.type, (int) e.ne0, (int) e.ne1) ||
            e.offset > std::numeric_limits<uint64_t>::max() - e.bytes || !entries.emplace(name, e).second) {
            err = "dense_nq.txt: invalid or duplicate row: " + line;
            return false;
        }
        ranges.emplace_back(e.offset, e.offset + e.bytes);
    }
    if (in.bad() || entries.empty()) { err = "dense_nq.txt: empty or unreadable index"; return false; }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) { err = "dense_nq.txt: overlapping tensors"; return false; }
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(binary, ec);
    if (ec || ranges.back().second > size) { err = "dense_nq.bin is absent or shorter than its index"; return false; }
    g_dense_nq = std::move(entries); g_dense_nq_file = binary;
    return true;
}

bool dense_nq_active() { return !g_dense_nq.empty(); }

const DenseNqEntry* dense_nq_find(const std::string& name) {
    const auto it = g_dense_nq.find(name);
    return it == g_dense_nq.end() ? nullptr : &it->second;
}

bool dense_nq_read(const std::string& name, int64_t ne0, int64_t ne1, std::vector<uint8_t>& data,
                   std::string& err) {
    const DenseNqEntry* e = dense_nq_find(name);
    if (!e) { err = "dense_nq: missing " + name; return false; }
    if (e->ne0 != ne0 || e->ne1 != ne1 || e->bytes > std::numeric_limits<size_t>::max() ||
        e->offset > (uint64_t) std::numeric_limits<std::streamoff>::max() ||
        e->bytes > (uint64_t) std::numeric_limits<std::streamsize>::max()) {
        err = "dense_nq: wrong dimensions or oversized tensor " + name; return false;
    }
    std::ifstream in(g_dense_nq_file, std::ios::binary);
    data.resize((size_t) e->bytes);
    in.seekg((std::streamoff) e->offset);
    if (!in || !in.read((char*) data.data(), (std::streamsize) e->bytes)) {
        err = "dense_nq.bin: short read for " + name; return false;
    }
    return true;
}

namespace {
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const long l = std::strtol(name.c_str() + 4, nullptr, 10);
    return l >= g_layer_lb && l < g_layer_le;
}
// STRATA_HC_Q8 (upstream fe6c5260, 58729711): the hyper-connection down and up projections (the final mixer's too)
// as the GGUF's Q8_0 values for the verify window's read, beside the pack's BF16 rounding of them.  The GGUF's inject
// rows are F32 holding BF16 values, so the read keeps the pack's BF16 for them.  Another summation order and other
// weights: the output changes (KL 0.025-0.031 against the BF16 read, IQ3_XXS, 2026-10-14).  =1 always, =0 never;
// unset, the read is timed in both forms at load and the Q8_0 one kept only where it is faster (the user's decision
// of 2026-10-15: 32K decode B70 +3.7%, RX 9060 XT -2.9% with it).
enum class HcQ8 { Off, On, Auto };
HcQ8 hc_q8_mode() {
    static const HcQ8 mode = [] {
        const char* v = strata::env_get("HC_Q8");
        if (v == nullptr || *v == 0) return HcQ8::Auto;
        return std::strtol(v, nullptr, 10) != 0 ? HcQ8::On : HcQ8::Off;
    }();
    return mode;
}
bool hc_q8_requested() { return hc_q8_mode() != HcQ8::Off; }
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_ffn_down.weight",
                                     ".hc_ffn_up.weight", ".hc_attn_down_inject.weight", ".hc_ffn_down_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
std::string hc_q8_canonical_name(const std::string& name) {
    if (name.ends_with(".hc_attn_down_inject.weight"))
        return name.substr(0, name.size() - std::strlen("down_inject.weight")) + "down.weight";
    if (name.ends_with(".hc_ffn_down_inject.weight"))
        return name.substr(0, name.size() - std::strlen("down_inject.weight")) + "down.weight";
    return name;
}
bool is_fused_qkv_gate(const std::string& name) {
    return name.rfind("blk.", 0) == 0 && name.ends_with(".attn_qkv_gate.weight");
}
int64_t gguf_trunk_layers(const strata::GgufFile& g) {
    const auto* bc = g.get("qwen4exp.block_count");
    if (!bc || bc->u == 0) return -1;
    const auto* nn = g.get("qwen4exp.nextn_predict_layers");
    const uint64_t nextn = nn ? nn->u : 0;
    return bc->u > nextn ? (int64_t) (bc->u - nextn) : (int64_t) bc->u;
}
bool in_trunk(const std::string& name, int64_t trunk_layers) {
    if (trunk_layers <= 0 || name.rfind("blk.", 0) != 0) return true;
    char* end = nullptr;
    const long l = std::strtol(name.c_str() + 4, &end, 10);
    return end == nullptr || *end != '.' || (l >= 0 && l < trunk_layers);
}
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".attn_qkv_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// upstream b0b942fa9 (#4741): a native-eligible projection a pack keeps unquantized (BF16, GGUF type 30) has no
// native kernel, and the prompt path and the verify window then stop with "has no native GGUF blocks".  Its siblings
// are Q8_0, so it is served as Q8_0 made from the pack's BF16 values (ggml's rounding, as the XESTRATA_HC_Q8 copies),
// and every dispatcher finds a native projection; the pack's BF16 copy stays.  Not bit-exact against reading the BF16
// values.
bool bf16_file_shape(const strata::TensorInfo& tensor) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           tensor.shape[0] > 0 && tensor.shape[0] <= (uint64_t) INT_MAX && tensor.shape[1] > 0 &&
           tensor.shape[1] <= (uint64_t) INT_MAX && tensor.shape[0] % 32 == 0;
}
bool bf16_as_q8_0(const strata::TensorInfo& tensor, const WeightRef& ref) {
    return bf16_file_shape(tensor) && !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           ref.ne0 > 0 && ref.ne1 > 0 && ref.elements == ref.ne0 * ref.ne1 &&
           ref.bytes == (uint64_t) ref.elements * 2 && tensor.shape[0] == (uint64_t) ref.ne0 &&
           tensor.shape[1] == (uint64_t) ref.ne1;
}
struct DeviceFree { void operator()(void* p) const { if (p) strata::gpu::free(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data;   ///< in a block (NativeDense::Block)
};
// STRATA_HC_Q8 unset: the first layer's attention-half read timed with its Q8_0 copies and without, on one token and
// on a window of four; true when the Q8_0 read is faster over both.  Said either way.
bool hc_q8_faster(const WeightTable& table, const std::vector<std::pair<WeightRef*, void*>>& q8, void* stream) {
    auto copy_of = [&q8](const WeightRef* ref) -> const uint8_t* {
        for (const auto& [r, data] : q8)
            if (r == ref) return static_cast<const uint8_t*>(data);
        return nullptr;
    };
    for (int l = 0; l < 1024; ++l) {
        const std::string layer = "blk." + std::to_string(l) + ".";
        const WeightRef* down = table.find(layer + "hc_attn_down.weight");
        const WeightRef* up = table.find(layer + "hc_attn_up.weight");
        const WeightRef* norm = table.find(layer + "hc_attn_norm.weight");
        const WeightRef* inject = table.find(layer + "hc_attn_inject.weight");
        if (down == nullptr || up == nullptr || norm == nullptr || inject == nullptr || copy_of(down) == nullptr ||
            copy_of(up) == nullptr)
            continue;
        strata::kernels::FusedGrArgs w;
        w.n_embd = (int) (down->ne0 / 4);
        w.hc_lr = (int) down->ne1;
        w.w_norm = static_cast<const float*>(norm->data);
        w.w_down = static_cast<const uint16_t*>(down->data);
        w.w_up = static_cast<const uint16_t*>(up->data);
        w.w_inject = static_cast<const uint16_t*>(inject->data);
        w.q8_down = copy_of(down);
        w.q8_up = copy_of(up);
        w.hc_fmt = strata::kernels::hc_quant_fmt();
        double b1 = 0, q1 = 0, f1 = 0, b4 = 0, q4 = 0, f4 = 0;
        try {
            strata::kernels::fused_gr_time_q8(w, 1, 20, stream, b1, q1, f1);
            strata::kernels::fused_gr_time_q8(w, 4, 20, stream, b4, q4, f4);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: timing the read failed (%s): the BF16 read\n", e.what());
            return false;
        }
        // the read with the launch that quantizes mixed after it, or (the 32-column Q8_0 up) writing the q8_1 itself
        // STRATA_HC_Q8_FUSE=0/1 overrides the choice between the two Q8_0 forms (the same bits either way)
        static const int fuse_env = [] {
            const char* v = strata::env_get("HC_Q8_FUSE");
            return v == nullptr || *v == 0 ? -1 : (int) (std::strtol(v, nullptr, 10) != 0);
        }();
        const bool fuse = w.hc_fmt == strata::kernels::HcQuantFmt::Q8_0 &&
                          (fuse_env >= 0 ? fuse_env == 1 : f1 + f4 < q1 + q4);
        const double best = fuse ? f1 + f4 : q1 + q4;
        const bool faster = best < 0.99 * (b1 + b4);
        strata::kernels::fused_gr_set_q8_fuse(faster && fuse);
        std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: the hyper-connection read and mixed's q8_1, 1 and 4 tokens: BF16 "
                             "%.1f + %.1f us, Q8_0 %.1f + %.1f us, Q8_0 writing the q8_1 %.1f + %.1f us: the %s read "
                             "(XESTRATA_HC_Q8=0/1 picks one)\n",
                     b1, b4, q1, q4, f1, f4, faster ? (fuse ? "Q8_0 (q8_1 in the read)" : "Q8_0") : "BF16");
        return faster;
    }
    return false;
}
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        int64_t trunk_layers = -1;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            if (trunk_layers < 0) trunk_layers = gguf_trunk_layers(gguf);
            for (const auto& tensor : gguf.tensors()) {
                if (!in_trunk(tensor.name, trunk_layers)) continue;
                if (eligible(tensor, include_ple_key) && strata::kernels::native_mmvq_supported((int) tensor.type) &&
                    tensor.shape.size() == 2) {
                    if (is_fused_qkv_gate(tensor.name)) {
                        const std::string pfx = tensor.name.substr(0, tensor.name.size() - std::strlen("attn_qkv_gate.weight"));
                        out.insert(pfx + "attn_qkv.weight");
                        out.insert(pfx + "attn_gate.weight");
                    } else {
                        out.insert(tensor.name);
                    }
                }
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }

bool NativeDense::layer_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                              std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err) {
    per_layer.assign((size_t) std::max<int64_t>(n_layers, 0), 0);
    shared = 0;
    try {
        int64_t trunk_layers = -1;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            if (trunk_layers < 0) trunk_layers = gguf_trunk_layers(gguf);
            for (const auto& tensor : gguf.tensors()) {
                if (!in_trunk(tensor.name, trunk_layers)) continue;
                if (!eligible(tensor, include_ple_key) || tensor.shape.size() != 2 || tensor.shape[0] > INT_MAX ||
                    tensor.shape[1] > INT_MAX)
                    continue;
                const DenseNqEntry* nq = dense_nq_find(tensor.name);
                if (nq && (nq->ne0 != (int64_t) tensor.shape[0] || nq->ne1 != (int64_t) tensor.shape[1])) {
                    err = "dense_nq: wrong dimensions for " + tensor.name; return false;
                }
                const bool as_q8 = !nq && bf16_file_shape(tensor);     // #4741: its Q8_0 copy is what is allocated
                if (!nq && !as_q8 && !strata::kernels::native_mmvq_supported((int) tensor.type)) continue;
                const uint64_t b = nq ? nq->bytes : as_q8 ? (uint64_t) tensor.shape[0] / 32 * 34 * (uint64_t) tensor.shape[1]
                                         : strata::kernels::native_mmvq_weight_bytes((int) tensor.type,
                                                                                     (int) tensor.shape[0],
                                                                                     (int) tensor.shape[1]);
                const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                if (tensor.name.find("ple") != std::string::npos || l < 0 || l >= n_layers) shared += b;
                else per_layer[(size_t) l] += b;
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string ple_tensor = "blk.1.ple_key.weight";
    if (!skip.count(ple_tensor)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, ple_tensor, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(ple_tensor);
    return true;
}

NativeDense::~NativeDense() {
    if (scratch_) strata::gpu::free(scratch_);
    for (const Block& b : blocks_) strata::gpu::free(b.p);
    for (const Block& b : hc_blocks_) strata::gpu::free(b.p);
    for (const Block& b : bf16_q8_blocks_) strata::gpu::free(b.p);
    for (void* p : host_) strata::gpu::free(p);
    for (void*& p : hc_scratch_) {
        if (p != nullptr) {
            strata::gpu::free(p);
            p = nullptr;
        }
    }
}

void NativeDense::quantize_bf16_q8(WeightTable& table) {
    sycl::queue& compute = strata::core::Runtime::get().compute();
    const char* env_v = strata::env_get("BF16_Q8");
    const bool env_set = env_v != nullptr && *env_v != '\0';
    if (env_set && std::strtol(env_v, nullptr, 10) == 0) return;
    auto bf16_q8_eligible = [&](const std::string& name, const WeightRef& ref) {
        if (ref.data == nullptr || ref.bf16_q8 != nullptr || ref.kind != WeightKind::Bf16InF32 ||
            ref.ne0 <= 0 || ref.ne1 <= 0 || (ref.ne0 % 128) != 0 || ref.ne0 > INT_MAX || ref.ne1 > INT_MAX ||
            ref.elements != ref.ne0 * ref.ne1 || ref.bytes != (uint64_t) ref.elements * 2)
            return false;
        if (name == "blk.1.ple_key.weight" || name == "blk.1.ple_value.weight") return true;
        if (name.rfind("blk.", 0) != 0 || !in_range(name)) return false;
        static const char* suffixes[] = {".ffn_gate_inp.weight", ".indexer.q_proj.weight",
                                         ".indexer.k_proj.weight", ".ssm_alpha.weight", ".ssm_beta.weight"};
        for (const char* sfx : suffixes)
            if (name.ends_with(sfx)) return true;
        return false;
    };
    uint64_t need = 0;
    for (const auto& [name, ref] : table.table_)
        if (bf16_q8_eligible(name, ref))
            need += ((uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1 + 255u) & ~uint64_t{255};
    if (need == 0 || need > strata::core::max_alloc_bytes()) return;
    const auto dev = compute.get_device();
    const bool is_hip = dev.get_backend() == sycl::backend::ext_oneapi_hip;
    const bool is_igpu = strata::core::integrated_gpu(dev);
    bool bf16_q8_on = env_set ? (std::strtol(env_v, nullptr, 10) != 0) : (is_hip && is_igpu);
    // On HIP discrete GPUs (which lack fused BF16 decode tensor-core GEMV and are bandwidth-bound on small BF16
    // router/indexer/gdn-ab projections), enable Q8_0 decode copies when >= 1 GiB of free VRAM remains.
    if (!env_set && !bf16_q8_on && is_hip) {
        size_t free_b = 0, total_b = 0;
        const size_t min_leave = size_t{1024} << 20;
        bf16_q8_on = !strata::gpu::mem_info(&free_b, &total_b) || free_b == 0 ||
                     (free_b > min_leave && need <= free_b - min_leave);
    }
    if (!bf16_q8_on) return;
    void* slab = nullptr;
    if (!strata::gpu::alloc_device(&slab, need)) return;
    uint64_t off = 0;
    uint64_t added_bytes = 0;
    size_t added_count = 0;
    for (auto& [name, ref] : table.table_) {
        if (!bf16_q8_eligible(name, ref)) continue;
        const uint64_t b = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
        uint8_t* dst = static_cast<uint8_t*>(slab) + off;
        strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(ref.data), dst, ref.ne0, ref.ne1,
                                                   strata::kernels::HcQuantFmt::Q8_0, &compute);
        ref.bf16_q8 = dst;
        off += (b + 255u) & ~uint64_t{255};
        added_bytes += b;
        ++added_count;
    }
    compute.wait();
    bf16_q8_blocks_.push_back(Block{slab, need, off, -1, -1});
    bf16_q8_bytes_ += added_bytes;
    bytes_ += added_bytes;
    if (added_count > 0)
        std::fprintf(stderr, "xestrata: XESTRATA_BF16_Q8: %.1f MiB of Q8_0 decode copies for %zu BF16 projections\n",
                     (double) added_bytes / 1048576.0, added_count);
}

bool NativeDense::hc_q8_wanted() { return hc_q8_requested(); }

namespace {
// the layer of a "blk.N." row, -1 for another (the PLE key is the shared rows', as layer_bytes counts it)
int row_layer(const std::string& name) {
    if (name.rfind("blk.", 0) != 0 || name.find("ple") != std::string::npos) return -1;
    char* end = nullptr;
    const long l = std::strtol(name.c_str() + 4, &end, 10);
    return end != nullptr && *end == '.' ? (int) l : -1;
}

// The free device memory as the device reports it, without STRATA_VRAM_LIMIT_MIB (0: not reported)
uint64_t raw_free() {
    uint64_t f = 0;
    return strata::core::device_free_memory(strata::core::Runtime::get().device(), f) ? f : 0;
}

// Whether a freed allocation of `bytes` shows in the device's free memory again
bool freed_shows(uint64_t bytes) {
    void* p = nullptr;
    const uint64_t f0 = raw_free();
    if (f0 < bytes + (bytes >> 1) || !strata::gpu::alloc_device(&p, bytes)) return true;   // (not measured)
    strata::gpu::memset(p, 0, bytes);
    strata::gpu::device_sync();
    const uint64_t f1 = raw_free();
    strata::gpu::free(p);
    strata::gpu::device_sync();
    const uint64_t f2 = raw_free();
    if (f0 == 0 || f0 < f1 + (bytes >> 1)) return true;   // the allocation did not show either: not measured
    return f2 >= f1 + (bytes >> 1);
}

// The bytes the layers' projections are allocated together in (0: a layer an allocation).  A small card's last steps
// move the hyper-connection copies and some layers to pinned memory and free their VRAM, but Level Zero's driver keeps
// freed device allocations up to some size for reuse and the device's free memory does not show them (the B70,
// 2026-11-17: freed allocations of 256 MiB and less kept, 257 MiB and more given back; the projections' ~12 MiB
// matrices one an allocation never came back).  Where a freed 64 MiB is kept, the layers go together in blocks of
// the smallest size of 512 MiB doubled up to the largest allocation that is seen given back.  Measured once a device.
uint64_t block_target() {
    static PerDevice<uint64_t> target;
    return target.get(strata::core::Runtime::get().device(), [] {
        if (freed_shows(64ull << 20)) return (uint64_t) 0;
        const uint64_t most = strata::core::max_alloc_bytes();
        uint64_t s = 512ull << 20;
        while (s < most && !freed_shows(s)) s *= 2;
        s = std::min(s, most);
        std::fprintf(stderr, "xestrata: this driver keeps freed device allocations: the layers' projections in blocks "
                             "of %llu MiB, which it gives back\n", (unsigned long long) (s >> 20));
        return s;
    });
}

// Moves a block to pinned memory: every row whose `field` points into it follows
template <class Field>
bool block_out(NativeDense::Block& b, std::map<std::string, WeightRef>& table, Field field, std::vector<void*>& host, std::string& err) {
    if (b.p == nullptr) return true;
    void* h = nullptr;
    if (!strata::gpu::alloc_host(&h, b.used) || !strata::gpu::kernels_read_host(h) || !strata::gpu::copy(h, b.p, b.used)) {
        if (h != nullptr) strata::gpu::free(h);
        err = "to pinned memory (" + std::to_string(b.used >> 20) + " MiB): " + strata::gpu::last_error();
        return false;
    }
    const auto* lo = static_cast<const uint8_t*>(b.p);
    for (auto& kv : table) {
        const void*& at = field(kv.second);
        const auto* q = static_cast<const uint8_t*>(at);
        if (q != nullptr && q >= lo && q < lo + b.used) at = static_cast<const uint8_t*>(h) + (q - lo);
    }
    strata::gpu::free(b.p);
    b.p = nullptr;
    host.push_back(h);
    return true;
}
}  // namespace

bool NativeDense::block_to_host(WeightTable& table, size_t i, std::string& err) {
    if (i >= blocks_.size() || blocks_[i].p == nullptr) return true;
    const uint64_t b = blocks_[i].used;
    if (!block_out(blocks_[i], table.table_, [](WeightRef& r) -> const void*& { return r.native_data; }, host_, err)) {
        err.insert(0, "layers " + std::to_string(blocks_[i].l0) + "-" + std::to_string(blocks_[i].l1) + "'s projections ");
        return false;
    }
    bytes_ -= std::min(bytes_, b);
    return true;
}

bool NativeDense::hc_q8_to_host(WeightTable& table, std::string& err) {
    if (hc_q8_host_ || hc_q8_refs_.empty()) return true;
    for (Block& b : hc_blocks_)
        if (!block_out(b, table.table_, [](WeightRef& r) -> const void*& { return r.hc_q8; }, host_, err)) {
            err.insert(0, "the hyper-connection projections ");
            return false;
        }
    hc_q8_host_ = true;
    bytes_ -= std::min(bytes_, hc_q8_bytes_);
    return true;
}

bool NativeDense::hc_side_names(const std::string& pack_dir, std::set<std::string>& hc, std::set<std::string>& others,
                                std::string& err) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (f == nullptr) { err = "cannot open " + pack_dir + "/index.txt"; return false; }
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        const bool side = n.rfind("blk.", 0) == 0 && (n.ends_with(".hc_attn_down.weight") ||
                          n.ends_with(".hc_attn_up.weight") || n.ends_with(".hc_ffn_down.weight") ||
                          n.ends_with(".hc_ffn_up.weight"));
        (side ? hc : others).insert(n);
    }
    std::fclose(f);
    return true;
}

void NativeDense::adopt(WeightTable& main, const WeightTable& side) {
    for (const auto& [name, ref] : side.table_) {
        if (!ref.resident || ref.data == nullptr) continue;
        auto it = main.table_.find(name);
        if (it == main.table_.end()) continue;
        it->second.data = ref.data;
        it->second.resident = true;
    }
}

bool NativeDense::drop_hc_bf16(WeightTable& table, std::string& err) {
    uint64_t largest = 0;
    for (auto& [name, ref] : table.table_) {
        if (name.rfind("blk.", 0) != 0 || ref.hc_q8 == nullptr) continue;
        largest = (std::max)(largest, (uint64_t) ref.ne0 * (uint64_t) ref.ne1 * 2);
        ref.data = nullptr;
        ref.resident = false;
        ref.hc_scratch = hc_scratch_;
    }
    for (void*& p : hc_scratch_) {
        if (p == nullptr && !strata::gpu::alloc_device(&p, largest)) {
            err = std::string("native dense (XESTRATA_HC_Q8): the BF16 scratch: ") + strata::gpu::last_error();
            return false;
        }
    }
    return true;
}

const uint16_t* hc_bf16_view(const WeightRef* w, int slot, void* stream) {
    if (w->data != nullptr || w->hc_q8 == nullptr || w->hc_scratch == nullptr || slot < 0 || slot > 3 ||
        w->hc_scratch[slot] == nullptr)
        return static_cast<const uint16_t*>(w->data);
    auto* dst = static_cast<uint16_t*>(w->hc_scratch[slot]);
    strata::kernels::fused_gr_hc_rows_to_bf16(static_cast<const uint8_t*>(w->hc_q8), dst, w->ne0, w->ne1,
                                              static_cast<strata::kernels::HcQuantFmt>(w->hc_q8_fmt), stream);
    return dst;
}

bool NativeDense::load_hc_q8_from_host(const std::vector<HcHostRow>& rows, WeightTable& table, std::string& err) {
    quantize_bf16_q8(table);
    if (!hc_q8_requested() || rows.empty()) return true;
    try {
        const auto hc_fmt = strata::kernels::hc_quant_fmt();
        sycl::queue& compute = strata::core::Runtime::get().compute();
        std::vector<const HcHostRow*> valid;
        valid.reserve(rows.size());
        uint64_t need_total = 0;
        uint64_t largest_bf16 = 0;
        for (const auto& r : rows) {
            if (r.name.rfind("blk.", 0) != 0 || !in_range(r.name) || !hc_q8_name(r.name) || r.bf16 == nullptr)
                continue;
            if (r.ne0 <= 0 || r.ne1 <= 0 || r.ne0 > INT_MAX || r.ne1 > INT_MAX ||
                !strata::kernels::native_q8_0_rows_ok((int) r.ne0))
                continue;
            const uint64_t elems = (uint64_t) r.ne0 * (uint64_t) r.ne1;
            const uint64_t b = strata::kernels::hc_quant_row_bytes(r.ne0, hc_fmt) * (uint64_t) r.ne1;
            need_total += (b + 255) & ~uint64_t{255};
            largest_bf16 = (std::max)(largest_bf16, elems * 2);
            valid.push_back(&r);
        }
        if (valid.empty() || need_total == 0) return true;

        // Allocate the persistent single-matrix BF16 scratch (`hc_scratch_[0..3]`, ~4 MiB each) up front and reuse
        // slots 0 and 1 to stage the single-layer Auto timing pair without ever uploading a 0.62 GiB BF16 arena.
        for (void*& p : hc_scratch_) {
            if (p == nullptr && !strata::gpu::alloc_device(&p, largest_bf16)) {
                if (hc_q8_mode() == HcQ8::Auto) return true;
                err = std::string("native dense (XESTRATA_HC_Q8): the BF16 scratch: ") + strata::gpu::last_error();
                return false;
            }
        }

        // Auto mode: time one layer's attn down/up pair using `hc_scratch_[0..1]` for BF16 and `[2..3]` for Q8_0.
        if (hc_q8_mode() == HcQ8::Auto) {
            const HcHostRow* p_down = nullptr;
            const HcHostRow* p_up = nullptr;
            const WeightRef* norm = nullptr;
            const WeightRef* inject = nullptr;
            for (int l = 0; l < 1024; ++l) {
                const std::string pfx = "blk." + std::to_string(l) + ".";
                norm = table.find(pfx + "hc_attn_norm.weight");
                inject = table.find(pfx + "hc_attn_inject.weight");
                if (!norm || !inject) continue;
                const std::string dn_name = pfx + "hc_attn_down.weight";
                const std::string up_name = pfx + "hc_attn_up.weight";
                p_down = p_up = nullptr;
                for (const auto* r : valid) {
                    if (r->name == dn_name) p_down = r;
                    else if (r->name == up_name) p_up = r;
                }
                if (p_down && p_up) break;
            }
            if (p_down && p_up) {
                const uint64_t dn_elems = (uint64_t) p_down->ne0 * (uint64_t) p_down->ne1;
                const uint64_t up_elems = (uint64_t) p_up->ne0 * (uint64_t) p_up->ne1;
                if (!strata::gpu::copy(hc_scratch_[0], p_down->bf16, dn_elems * 2) ||
                    !strata::gpu::copy(hc_scratch_[1], p_up->bf16, up_elems * 2)) {
                    err = std::string("native dense (XESTRATA_HC_Q8): staging probe pair: ") + strata::gpu::last_error();
                    return false;
                }
                strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(hc_scratch_[0]),
                                                           static_cast<uint8_t*>(hc_scratch_[2]), p_down->ne0,
                                                           p_down->ne1, hc_fmt, &compute);
                strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(hc_scratch_[1]),
                                                           static_cast<uint8_t*>(hc_scratch_[3]), p_up->ne0,
                                                           p_up->ne1, hc_fmt, &compute);
                compute.wait();

                WeightRef r_dn{}, r_up{};
                r_dn.data = hc_scratch_[0];
                r_dn.ne0 = p_down->ne0;
                r_dn.ne1 = p_down->ne1;
                r_dn.elements = (int64_t) dn_elems;
                r_dn.bytes = dn_elems * 2;
                r_dn.kind = WeightKind::Bf16InF32;
                r_up.data = hc_scratch_[1];
                r_up.ne0 = p_up->ne0;
                r_up.ne1 = p_up->ne1;
                r_up.elements = (int64_t) up_elems;
                r_up.bytes = up_elems * 2;
                r_up.kind = WeightKind::Bf16InF32;

                table.insert(p_down->name, r_dn);
                table.insert(p_up->name, r_up);
                std::vector<std::pair<WeightRef*, void*>> probe_q8;
                probe_q8.emplace_back(&table.table_.at(p_down->name), hc_scratch_[2]);
                probe_q8.emplace_back(&table.table_.at(p_up->name), hc_scratch_[3]);
                const bool faster = hc_q8_faster(table, probe_q8, &compute);
                table.table_.erase(p_down->name);
                table.table_.erase(p_up->name);
                if (!faster) return true;
            }
        }

        std::vector<Block> hc_blocks;
        auto free_blocks = [&] {
            for (const Block& b : hc_blocks) strata::gpu::free(b.p);
            hc_blocks.clear();
        };
        const uint64_t bcap = block_target();
        const uint64_t hc_chunk = bcap > 0 ? std::min(bcap, need_total) : need_total;
        auto take_hc = [&](uint64_t bytes) -> void* {
            const uint64_t need = (bytes + 255) & ~uint64_t{255};
            for (Block& b : hc_blocks) {
                if (b.cap - b.used >= need) {
                    void* p = static_cast<uint8_t*>(b.p) + b.used;
                    b.used += need;
                    return p;
                }
            }
            const uint64_t cap = std::max(hc_chunk, need);
            void* p = nullptr;
            if (!strata::gpu::alloc_device(&p, cap)) return nullptr;
            hc_blocks.push_back(Block{p, cap, need, -1, -1});
            return p;
        };

        std::vector<std::pair<std::string, WeightRef>> built;
        built.reserve(valid.size());
        uint64_t hc_q8_bytes = 0;
        for (size_t i = 0; i < valid.size(); ++i) {
            const HcHostRow& r = *valid[i];
            const uint64_t elems = (uint64_t) r.ne0 * (uint64_t) r.ne1;
            const uint64_t qbytes = strata::kernels::hc_quant_row_bytes(r.ne0, hc_fmt) * (uint64_t) r.ne1;
            void* data = take_hc(qbytes);
            if (data == nullptr) {
                free_blocks();
                if (hc_q8_mode() == HcQ8::Auto) return true;
                err = "native dense (XESTRATA_HC_Q8) alloc " + r.name + ": " + strata::gpu::last_error();
                return false;
            }
            // Alternate across the 4 reusable scratch slots so copy and quantize can pipeline on the compute queue.
            void* stage = hc_scratch_[i & 3u];
            if (!strata::gpu::copy_async(stage, r.bf16, elems * 2, &compute)) {
                compute.wait();
                free_blocks();
                err = "native dense (XESTRATA_HC_Q8) upload " + r.name + ": " + strata::gpu::last_error();
                return false;
            }
            strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(stage), static_cast<uint8_t*>(data),
                                                       r.ne0, r.ne1, hc_fmt, &compute);
            WeightRef ref{};
            ref.data = nullptr;
            ref.bytes = elems * 2;
            ref.ne0 = r.ne0;
            ref.ne1 = r.ne1;
            ref.elements = (int64_t) elems;
            ref.kind = WeightKind::Bf16InF32;
            ref.resident = false;
            ref.hc_q8 = data;
            ref.hc_q8_fmt = static_cast<uint8_t>(hc_fmt);
            ref.hc_scratch = hc_scratch_;
            built.emplace_back(r.name, ref);
            hc_q8_bytes += qbytes;
        }
        compute.wait();

        for (auto& [name, ref] : built) {
            table.insert(name, ref);
            hc_q8_refs_.push_back(&table.table_.at(name));
        }
        hc_blocks_ = std::move(hc_blocks);
        hc_q8_bytes_ = hc_q8_bytes;
        bytes_ += hc_q8_bytes;
        quantize_bf16_q8(table);
        std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: %.2f GiB of %s hyper-connection projections (%zu)\n",
                     (double) hc_q8_bytes / 1073741824.0, strata::kernels::hc_quant_fmt_name(hc_fmt),
                     hc_q8_refs_.size());
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense (XESTRATA_HC_Q8): ") + error.what();
        return false;
    }
}

bool NativeDense::load_hc_q8_only(WeightTable& table, std::string& err) {
    quantize_bf16_q8(table);
    if (!hc_q8_requested()) return true;
    try {
        const auto hc_fmt = strata::kernels::hc_quant_fmt();
        sycl::queue& compute = strata::core::Runtime::get().compute();
        std::vector<Block> hc_blocks;
        auto free_blocks = [&] {
            for (const Block& b : hc_blocks) strata::gpu::free(b.p);
            hc_blocks.clear();
        };
        const uint64_t bcap = block_target();
        uint64_t need_total = 0;
        for (const auto& [name, ref] : table.table_) {
            if (name.rfind("blk.", 0) != 0 || !in_range(name) || !hc_q8_name(name) || ref.data == nullptr ||
                ref.hc_q8 != nullptr)
                continue;
            if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 > INT_MAX || ref.ne1 > INT_MAX ||
                ref.elements != ref.ne0 * ref.ne1 || ref.bytes != (uint64_t) ref.elements * 2 ||
                !strata::kernels::native_q8_0_rows_ok((int) ref.ne0))
                continue;
            const uint64_t b = strata::kernels::hc_quant_row_bytes(ref.ne0, hc_fmt) * (uint64_t) ref.ne1;
            need_total += (b + 255) & ~uint64_t{255};
        }
        if (need_total == 0) return true;
        const uint64_t hc_chunk = bcap > 0 ? std::min(bcap, need_total) : need_total;
        auto take_hc = [&](uint64_t bytes) -> void* {
            const uint64_t need = (bytes + 255) & ~uint64_t{255};
            for (Block& b : hc_blocks) {
                if (b.cap - b.used >= need) {
                    void* p = static_cast<uint8_t*>(b.p) + b.used;
                    b.used += need;
                    return p;
                }
            }
            const uint64_t cap = std::max(hc_chunk, need);
            void* p = nullptr;
            if (!strata::gpu::alloc_device(&p, cap)) return nullptr;
            hc_blocks.push_back(Block{p, cap, need, -1, -1});
            return p;
        };

        std::vector<std::pair<WeightRef*, void*>> hc_q8;
        bool hc_q8_short = false;
        for (auto& [name, ref] : table.table_) {
            if (name.rfind("blk.", 0) != 0 || !in_range(name) || !hc_q8_name(name) || ref.data == nullptr ||
                ref.hc_q8 != nullptr)
                continue;
            if (ref.ne0 <= 0 || ref.ne1 <= 0 || ref.ne0 > INT_MAX || ref.ne1 > INT_MAX ||
                ref.elements != ref.ne0 * ref.ne1 || ref.bytes != (uint64_t) ref.elements * 2 ||
                !strata::kernels::native_q8_0_rows_ok((int) ref.ne0))
                continue;
            const uint64_t bytes = strata::kernels::hc_quant_row_bytes(ref.ne0, hc_fmt) * (uint64_t) ref.ne1;
            void* data = take_hc(bytes);
            if (data == nullptr) {
                if (hc_q8_mode() == HcQ8::Auto) { hc_q8_short = true; break; }
                free_blocks();
                err = "native dense (XESTRATA_HC_Q8) alloc " + name + ": " + strata::gpu::last_error();
                return false;
            }
            strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(ref.data),
                                                       static_cast<uint8_t*>(data), ref.ne0, ref.ne1, hc_fmt, &compute);
            hc_q8.emplace_back(&ref, data);
        }
        compute.wait();
        if (hc_q8_mode() == HcQ8::Auto && !hc_q8_short && !hc_q8.empty()) {
            if (!hc_q8_faster(table, hc_q8, &compute)) hc_q8.clear();
        }
        if (hc_q8_short || hc_q8.empty()) {
            free_blocks();
            return true;
        }
        uint64_t hc_q8_bytes = 0;
        for (auto& [ref, data] : hc_q8) {
            ref->hc_q8 = data;
            ref->hc_q8_fmt = static_cast<uint8_t>(hc_fmt);
            ref->hc_scratch = hc_scratch_;
            hc_q8_refs_.push_back(ref);
            hc_q8_bytes += strata::kernels::hc_quant_row_bytes(ref->ne0, hc_fmt) * (uint64_t) ref->ne1;
        }
        hc_blocks_ = std::move(hc_blocks);
        hc_q8_bytes_ = hc_q8_bytes;
        bytes_ += hc_q8_bytes;
        std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: %.2f GiB of %s hyper-connection projections (%zu)\n",
                     (double) hc_q8_bytes / 1073741824.0, strata::kernels::hc_quant_fmt_name(hc_fmt),
                     hc_q8_refs_.size());
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense (XESTRATA_HC_Q8): ") + error.what();
        return false;
    }
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key) {
    if (scratch_ || !blocks_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        sycl::queue& compute = strata::core::Runtime::get().compute();
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0;
        bool hc_q8_short = false;   // STRATA_HC_Q8 unset: no VRAM for the Q8_0 copies, the BF16 read
        std::vector<std::pair<WeightRef*, void*>> hc_q8;
        // The layers' projections go into blocks of some layers (block_target), planned from the GGUF headers
        // (layer_bytes); the hyper-connection copies into one block.  A row its block has no room for (a plan that
        // missed it) gets an allocation of its own.  Freed, unless kept, when the load fails.
        std::vector<Block> blocks, hc_blocks;
        struct Guard {
            std::vector<Block>* v[2];
            bool keep = false;
            ~Guard() {
                if (!keep)
                    for (auto* x : v)
                        for (const Block& b : *x) strata::gpu::free(b.p);
            }
        } guard{{&blocks, &hc_blocks}};
        constexpr int kMaxLayers = 4096;
        std::vector<int> layer_block(kMaxLayers, -1);
        {
            std::vector<uint64_t> per_layer;
            uint64_t shared_b = 0;
            if (!layer_bytes(shards, include_ple_key, kMaxLayers, per_layer, shared_b, err)) return false;
            const uint64_t target = block_target(), most = strata::core::max_alloc_bytes();
            constexpr uint64_t kSlack = 64ull << 10;   // the rows' 256-byte alignment, a layer
            Block cur;
            std::vector<int> members;
            auto close = [&]() -> bool {
                if (cur.cap == 0) return true;
                if (!strata::gpu::alloc_device(&cur.p, cur.cap)) {
                    err = "native dense: layers " + std::to_string(cur.l0) + "-" + std::to_string(cur.l1) + " (" +
                          std::to_string(cur.cap >> 20) + " MiB): " + strata::gpu::last_error();
                    return false;
                }
                for (const int l : members) layer_block[(size_t) l] = (int) blocks.size();
                blocks.push_back(cur);
                cur = Block{};
                members.clear();
                return true;
            };
            for (int l = 0; l < kMaxLayers; ++l) {
                const uint64_t b = per_layer[(size_t) l];
                if (b == 0 || !in_range("blk." + std::to_string(l) + ".")) continue;
                if (cur.cap > 0 && cur.cap + b + kSlack > most && !close()) return false;
                if (cur.cap == 0) cur.l0 = l;
                cur.l1 = l;
                cur.cap += b + kSlack;
                members.push_back(l);
                if (cur.cap >= target && !close()) return false;
            }
            if (!close()) return false;
        }
        auto take = [&](const std::string& name, uint64_t bytes) -> void* {
            const int l = row_layer(name);
            if (l >= 0 && l < kMaxLayers && layer_block[(size_t) l] >= 0) {
                Block& b = blocks[(size_t) layer_block[(size_t) l]];
                const uint64_t at = (b.used + 255) / 256 * 256;
                if (at + bytes <= b.cap) {
                    b.used = at + bytes;
                    return static_cast<uint8_t*>(b.p) + at;
                }
            }
            Block own;
            own.l0 = own.l1 = l;
            if (!strata::gpu::alloc_device(&own.p, bytes)) return nullptr;
            own.cap = own.used = bytes;
            blocks.push_back(own);
            return own.p;
        };
        const auto hc_fmt = strata::kernels::hc_quant_fmt();
        if (hc_q8_requested()) {   // the hyper-connection copies' block, from the canonical rows' shapes
            uint64_t hb = 0;
            for (const auto& [name, ref] : table.table_)
                if (hc_q8_name(name) && in_range(name) && ref.ne0 > 0 && ref.ne0 % 32 == 0 && ref.ne1 > 0)
                    hb += (strata::kernels::hc_quant_row_bytes(ref.ne0, hc_fmt) * (uint64_t) ref.ne1 + 255) / 256 * 256;
            Block hcb;
            if (hb > 0 && hb <= strata::core::max_alloc_bytes() && strata::gpu::alloc_device(&hcb.p, hb)) {
                hcb.cap = hb;
                hc_blocks.push_back(hcb);
            }
        }
        auto take_hc = [&](uint64_t bytes) -> void* {
            if (!hc_blocks.empty()) {
                Block& b = hc_blocks.front();
                const uint64_t at = (b.used + 255) / 256 * 256;
                if (at + bytes <= b.cap) {
                    b.used = at + bytes;
                    return static_cast<uint8_t*>(b.p) + at;
                }
            }
            Block own;
            if (!strata::gpu::alloc_device(&own.p, bytes)) return nullptr;
            own.cap = own.used = bytes;
            hc_blocks.push_back(own);
            return own.p;
        };
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        int64_t trunk_layers = -1;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = strata::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                trunk_layers = gguf_trunk_layers(gguf);
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) &&
                    (in_range(tensor.name) || tensor.name.find("ple") != std::string::npos) &&
                    strata::kernels::native_mmvq_supported((int) tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            std::vector<DenseUploadJob> shard_uploads;
            for (const auto& tensor : gguf.tensors()) {
                if (!in_trunk(tensor.name, trunk_layers)) continue;
                if (!eligible(tensor, include_ple_key)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (is_fused_qkv_gate(tensor.name)) {
                    // Qwen4 fused [attn_qkv | attn_gate] along ne1: upload the two contiguous slices into their
                    // canonical WeightRefs so every downstream GDN path works unchanged.
                    if (!strata::kernels::native_mmvq_supported((int) tensor.type)) continue;
                    const std::string pfx = tensor.name.substr(0, tensor.name.size() - std::strlen("attn_qkv_gate.weight"));
                    const std::string n_qkv = pfx + "attn_qkv.weight";
                    const std::string n_gate = pfx + "attn_gate.weight";
                    if (!seen.insert(n_qkv).second || !seen.insert(n_gate).second) {
                        err = "native dense: duplicate tensor " + tensor.name; return false;
                    }
                    auto fq = table.table_.find(n_qkv), fg = table.table_.find(n_gate);
                    if (fq == table.table_.end() || fg == table.table_.end()) {
                        err = "native dense: split targets absent from canonical table for " + tensor.name; return false;
                    }
                    auto& rq = fq->second;
                    auto& rg = fg->second;
                    if (rq.native_data || rg.native_data) { err = "native dense: override already attached"; return false; }
                    if (!rq.quantized() || !rg.quantized() || tensor.shape.size() != 2 ||
                        rq.ne0 <= 0 || rq.ne0 > INT_MAX || rq.ne1 <= 0 || rq.ne1 > INT_MAX ||
                        rg.ne0 != rq.ne0 || rg.ne1 <= 0 || rg.ne1 > INT_MAX ||
                        tensor.shape[0] != (uint64_t) rq.ne0 ||
                        tensor.shape[1] != (uint64_t) rq.ne1 + (uint64_t) rg.ne1) {
                        err = "native dense: incompatible fused matrix " + tensor.name; return false;
                    }
                    const auto bq = strata::kernels::native_mmvq_weight_bytes((int) tensor.type, (int) rq.ne0, (int) rq.ne1);
                    const auto bg = strata::kernels::native_mmvq_weight_bytes((int) tensor.type, (int) rg.ne0, (int) rg.ne1);
                    const auto* src = static_cast<const uint8_t*>(gguf.tensor_data(tensor));
                    auto queue_slice = [&](const std::string& nm, WeightRef& ref, const uint8_t* ptr, uint64_t bytes,
                                           const uint8_t* rel_ptr, size_t rel_bytes) -> bool {
                        void* data = take(nm, bytes);
                        if (!data) {
                            err = "native dense upload " + nm + ": " + strata::gpu::last_error(); return false;
                        }
                        int type = (int) tensor.type;
                        uint8_t post_op = 0;
                        if (type == 14 && strata::kernels::native_q6_k_rows_ok((int) ref.ne0)) {
                            post_op = 1;
                            type = strata::kernels::kNativeQ6KRows;
                        } else if (type == 8 && strata::kernels::native_q8_0_rows_ok((int) ref.ne0)) {
                            post_op = 2;
                            type = strata::kernels::kNativeQ8Rows;
                        }
                        shard_uploads.push_back(
                            DenseUploadJob{ptr, data, bytes, post_op, (int) ref.ne0, (int) ref.ne1, rel_ptr, rel_bytes});
                        max_in = (std::max)(max_in, (int) ref.ne0);
                        total += bytes;
                        if (strata::core::manifest::enabled())
                            strata::core::manifest::instance().tensors("dense", strata::ggml_type_name((uint32_t) tensor.type), 1, bytes);
                        pending.push_back(Pending{&ref, type, bytes, data});
                        return true;
                    };
                    if (!queue_slice(n_qkv, rq, src, bq, src, (size_t) bq) ||
                        !queue_slice(n_gate, rg, src + bq, bg, src + bq, (size_t) bg))
                        return false;
                    continue;
                }
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                const DenseNqEntry* nq = dense_nq_find(tensor.name);
                if (nq) {
                    if (tensor.shape.size() != 2 || tensor.shape[0] != (uint64_t) ref.ne0 ||
                        tensor.shape[1] != (uint64_t) ref.ne1) {
                        err = "dense_nq: incompatible matrix " + tensor.name; return false;
                    }
                    std::vector<uint8_t> host;
                    if (!dense_nq_read(tensor.name, ref.ne0, ref.ne1, host, err)) return false;
                    void* data = take(tensor.name, nq->bytes);
                    if (!data || !strata::gpu::copy(data, host.data(), host.size())) {
                        err = "dense_nq upload " + tensor.name + ": " + strata::gpu::last_error(); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += nq->bytes;
                    pending.push_back(Pending{&ref, nq->type, nq->bytes, data});
                    continue;
                }
                if (bf16_as_q8_0(tensor, ref)) {   // #4741: a BF16 projection of the pack, served as Q8_0
                    const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                    void* data = take(tensor.name, bytes);
                    const bool status = data != nullptr;
                    if (status)
                        strata::kernels::fused_gr_quantize_q8_0(static_cast<const uint16_t*>(ref.data),
                                                                static_cast<uint8_t*>(data), (int64_t) nb,
                                                                &compute);
                    if (!status) {
                        err = "native dense upload " + tensor.name + ": " + strata::gpu::last_error(); return false;
                    }
                    int type = 8;
                    if (strata::kernels::native_q8_0_rows_ok((int) ref.ne0)) {   // the layout its Q8_0 siblings have
                        strata::kernels::native_q8_0_to_rows(data, (int) ref.ne0, (int) ref.ne1, &compute);
                        type = strata::kernels::kNativeQ8Rows;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += bytes;
                    std::fprintf(stderr, "native dense: %s is BF16 in the pack: served as Q8_0 like its siblings\n",
                                 tensor.name.c_str());
                    pending.push_back(Pending{&ref, type, bytes, data});
                    continue;
                }
                if (!strata::kernels::native_mmvq_supported((int) tensor.type)) continue;
                // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                    (int) tensor.type, (int) ref.ne0, (int) ref.ne1);
                void* data = take(tensor.name, bytes);
                if (!data) {
                    err = "native dense upload " + tensor.name + ": " + strata::gpu::last_error(); return false;
                }
                int type = (int) tensor.type;
                uint8_t post_op = 0;
                if (type == 14 && strata::kernels::native_q6_k_rows_ok((int) ref.ne0)) {   // aligned loads
                    post_op = 1;
                    type = strata::kernels::kNativeQ6KRows;
                } else if (type == 8 && strata::kernels::native_q8_0_rows_ok((int) ref.ne0)) {
                    post_op = 2;
                    type = strata::kernels::kNativeQ8Rows;
                }
                const auto* src = static_cast<const uint8_t*>(gguf.tensor_data(tensor));
                shard_uploads.push_back(
                    DenseUploadJob{src, data, bytes, post_op, (int) ref.ne0, (int) ref.ne1, src, (size_t) bytes});
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                // upstream 89f4fa18 (XESTRATA_MANIFEST): the dense formats as held
                if (strata::core::manifest::enabled())
                    strata::core::manifest::instance().tensors("dense", strata::ggml_type_name((uint32_t) tensor.type), 1, bytes);
                pending.push_back(Pending{&ref, type, bytes, data});
            }
            void* hc_stage = nullptr;
            uint64_t hc_stage_cap = 0;
            struct StageGuard {
                void*& p;
                ~StageGuard() { if (p) strata::gpu::free(p); }
            } hc_stage_guard{hc_stage};
            for (const auto& tensor : gguf.tensors()) {
                if (!in_trunk(tensor.name, trunk_layers)) continue;
                if (!hc_q8_requested() || hc_q8_short || (tensor.type != 8 && tensor.type != 30) || !hc_q8_name(tensor.name) ||
                    !in_range(tensor.name))
                    continue;
                const std::string cname = hc_q8_canonical_name(tensor.name);
                const bool fused_di = cname != tensor.name;
                auto found = table.table_.find(cname);
                if (found == table.table_.end()) continue;
                auto& ref = found->second;
                if (ref.hc_q8 != nullptr) { err = "native dense: duplicate tensor " + tensor.name; return false; }
                const uint64_t want_ne1 = fused_di ? (uint64_t) ref.ne1 + 4ull : (uint64_t) ref.ne1;
                if (tensor.shape.size() != 2 || tensor.shape[0] != (uint64_t) ref.ne0 ||
                    tensor.shape[1] != want_ne1 || ref.ne0 > INT_MAX || ref.ne1 > INT_MAX ||
                    !strata::kernels::native_q8_0_rows_ok((int) ref.ne0)) {
                    err = "native dense (XESTRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                }
                const uint64_t row_b = strata::kernels::hc_quant_row_bytes(ref.ne0, hc_fmt);
                const uint64_t bytes = row_b * (uint64_t) ref.ne1;
                void* data = take_hc(bytes);
                if (!data) {
                    if (hc_q8_mode() == HcQ8::Auto) { hc_q8_short = true; break; }
                    err = "native dense (XESTRATA_HC_Q8) upload " + tensor.name + ": " + strata::gpu::last_error();
                    return false;
                }
                const auto* src = static_cast<const uint8_t*>(gguf.tensor_data(tensor));
                if (hc_fmt == strata::kernels::HcQuantFmt::Q8_0 && tensor.type == 8) {
                    shard_uploads.push_back(
                        DenseUploadJob{src, data, bytes, 2, (int) ref.ne0, (int) ref.ne1, src, (size_t) bytes});
                } else {
                    const uint64_t raw_bytes = tensor.type == 30
                                                   ? (uint64_t) ref.ne0 * (uint64_t) ref.ne1 * 2
                                                   : (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    bool status = true;
                    if (raw_bytes > hc_stage_cap) {
                        if (hc_stage != nullptr) {
                            compute.wait();
                            strata::gpu::free(hc_stage);
                            hc_stage = nullptr;
                            hc_stage_cap = 0;
                        }
                        if (!strata::gpu::alloc_device(&hc_stage, raw_bytes)) status = false;
                        else hc_stage_cap = raw_bytes;
                    }
                    if (status) status = strata::gpu::copy_async(hc_stage, src, raw_bytes, &compute);
                    if (status) {
                        if (tensor.type == 30)
                            strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(hc_stage),
                                                                       static_cast<uint8_t*>(data), ref.ne0, ref.ne1,
                                                                       hc_fmt, &compute);
                        else
                            strata::kernels::fused_gr_quantize_hc_q8_0(static_cast<const uint8_t*>(hc_stage),
                                                                       static_cast<uint8_t*>(data), ref.ne0, ref.ne1,
                                                                       hc_fmt, &compute);
                        compute.wait();
                    }
                    if (!status) {
                        if (hc_q8_mode() == HcQ8::Auto) { hc_q8_short = true; break; }
                        err = "native dense (XESTRATA_HC_Q8) upload " + tensor.name + ": " + strata::gpu::last_error();
                        return false;
                    }
                    strata::core::release_mapped_pages(src, (size_t) raw_bytes);
                }
                hc_q8_bytes += bytes;
                hc_q8.emplace_back(&ref, data);
            }
            if (!run_dense_upload_pipeline(shard_uploads, compute, err)) return false;
        }
        for (const auto& [name, entry] : g_dense_nq) {
            (void) entry;
            if (name != "output.weight" && in_range(name) && !seen.count(name)) {
                err = "dense_nq: no native projection for " + name; return false;
            }
        }
        // upstream 0a379a1f: a pack whose GGUF has no Q8_0 copy of the layers' hyper-connection down / up projections
        // (the GSQ-RCO files store them in BF16): quantized to Q8_0 from the arena's BF16 at load, then into
        // kNativeQ8Rows' layout as the GGUF's copies are.  The inject rows and the final mixer stay BF16 (the inject
        // rows are 82 KB, the mixer runs once a window).
        if (hc_q8_requested() && !hc_q8_short)
            for (auto& [name, ref] : table.table_) {
                if (name.rfind("blk.", 0) != 0 || !in_range(name) || !hc_q8_name(name) || ref.data == nullptr ||
                    std::any_of(hc_q8.begin(), hc_q8.end(), [&ref](const auto& h) { return h.first == &ref; }))
                    continue;
                if (ref.ne0 > INT_MAX || ref.ne1 > INT_MAX || ref.elements != ref.ne0 * ref.ne1 ||
                    ref.bytes != (uint64_t) ref.elements * 2 || !strata::kernels::native_q8_0_rows_ok((int) ref.ne0)) {
                    err = "native dense (XESTRATA_HC_Q8): the arena copy of " + name + " is not a BF16 matrix";
                    return false;
                }
                const uint64_t bytes = strata::kernels::hc_quant_row_bytes(ref.ne0, hc_fmt) * (uint64_t) ref.ne1;
                void* data = take_hc(bytes);
                if (data == nullptr) {
                    if (hc_q8_mode() == HcQ8::Auto) { hc_q8_short = true; break; }
                    err = "native dense (XESTRATA_HC_Q8) alloc " + name + ": " + strata::gpu::last_error();
                    return false;
                }
                strata::kernels::fused_gr_quantize_hc_bf16(static_cast<const uint16_t*>(ref.data),
                                                           static_cast<uint8_t*>(data), ref.ne0, ref.ne1, hc_fmt,
                                                           &compute);
                hc_q8_bytes += bytes;
                hc_q8.emplace_back(&ref, data);
            }
        compute.wait();   // the Q6_K rewrites, before any other queue reads the weights
        if (hc_q8_mode() == HcQ8::Auto && !hc_q8_short && !hc_q8.empty()) {
            // the copies' VRAM is the expert cache's: on the RTX 4070 (12 GB, IQ3_XXS) they were 9.7% of the VRAM
            // free here and took 14% of its slots, and the decode lost 3% though the read itself was 18% faster; on
            // the B70 (32 GB) 2.4% and +3.3% (2026-10-15).  So the read is timed only where they are under 5% - unless
            // the BF16 copies are in a side allocation the caller frees on the Q8_0 read (set_hc_side): the Q8_0
            // copies then take less VRAM than they give back.
            uint64_t q8_bytes = 0;
            for (const auto& h : hc_q8)
                q8_bytes += strata::kernels::hc_quant_row_bytes(h.first->ne0, hc_fmt) * (uint64_t) h.first->ne1;
            size_t free_b = 0, total_b = 0;
            const double share = strata::gpu::mem_info(&free_b, &total_b) && free_b + q8_bytes > 0
                                     ? (double) q8_bytes / (double) (free_b + q8_bytes) : 1.0;
            if (!hc_side_ && share > 0.05) {
                std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: the Q8_0 hyper-connection projections would take %.1f%% "
                                     "of the free VRAM from the expert cache: the BF16 read (XESTRATA_HC_Q8=1 keeps "
                                     "them)\n", 100.0 * share);
                hc_q8.clear();
            } else if (!hc_q8_faster(table, hc_q8, &compute)) {
                hc_q8.clear();
            }
        }
        if (hc_q8_short) hc_q8.clear();
        if (hc_q8.empty()) {   // the BF16 read: the copies' VRAM back
            for (const Block& b : hc_blocks) strata::gpu::free(b.p);
            hc_blocks.clear();
        }
        hc_q8_bytes = 0;
        for (const auto& h : hc_q8)
            hc_q8_bytes += strata::kernels::hc_quant_row_bytes(h.first->ne0, hc_fmt) * (uint64_t) h.first->ne1;
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const bool status = strata::gpu::alloc_device(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (!status) { err = std::string("native dense scratch: ") + strata::gpu::last_error(); return false; }
        // All checks and allocations finish before publishing any reference.
        // the timing's launches read the weights uploaded here, as the decode reads a matrix after the others (not a
        // span allocated for it, which a GPU's driver may keep from the free memory after it is freed)
        std::vector<const void*> at;
        std::vector<uint64_t> at_bytes;
        for (const auto& item : pending) {
            at.push_back(item.data);
            at_bytes.push_back(item.bytes);
        }
        for (auto& item : pending) {
            // each shape's decode layout on this GPU, before any graph captures it (native_mmvq_tune)
            strata::kernels::native_mmvq_tune(item.type, item.data, (int) item.ref->ne0, (int) item.ref->ne1,
                                              &compute, (int) at.size(), at.data(), at_bytes.data());
            item.ref->native_data = item.data;
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
        }
        scratch_ = scratch.release();
        count_ = pending.size();
        for (auto& [ref, data] : hc_q8) {
            ref->hc_q8 = data;
            ref->hc_q8_fmt = static_cast<uint8_t>(hc_fmt);
            ref->hc_scratch = hc_scratch_;
            hc_q8_refs_.push_back(ref);
        }
        for (Block& b : blocks)   // a planned block no row went into
            if (b.used == 0) { strata::gpu::free(b.p); b.p = nullptr; }
        blocks.erase(std::remove_if(blocks.begin(), blocks.end(), [](const Block& b) { return b.p == nullptr; }),
                     blocks.end());
        blocks_ = std::move(blocks);
        hc_blocks_ = std::move(hc_blocks);
        guard.keep = true;
        hc_q8_bytes_ = hc_q8_bytes;
        bytes_ = total + hc_q8_bytes;
        quantize_bf16_q8(table);
        if (strata::core::manifest::enabled()) {   // upstream 89f4fa18: whether the hyper-connection rows were copied, and why
            const char* v = strata::env_get("HC_Q8");
            const bool on = hc_q8_requested() && !hc_q8_short;
            strata::core::manifest::instance().path(
                "dense", "hc_q8", on,
                on ? (hc_q8_mode() == HcQ8::Auto ? "XESTRATA_HC_Q8=auto: measured faster on this GPU" : "XESTRATA_HC_Q8=1")
                   : (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0 ? "XESTRATA_HC_Q8 turned it off"
                                                                                 : "off: the BF16 read, or no VRAM for the copies"));
        }
        if (!hc_q8_refs_.empty())
            std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: %.2f GiB of %s hyper-connection projections (%zu)\n",
                         (double) hc_q8_bytes / 1073741824.0, strata::kernels::hc_quant_fmt_name(hc_fmt),
                         hc_q8_refs_.size());
        else if (hc_q8_short)
            std::fprintf(stderr, "xestrata: XESTRATA_HC_Q8: no VRAM for the Q8_0 hyper-connection projections, the BF16 "
                                 "read\n");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
} // namespace strata::core
