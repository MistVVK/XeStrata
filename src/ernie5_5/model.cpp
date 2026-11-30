// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/ernie5_5/model.cpp - see model.hpp.
#include "model.hpp"

#include "strata/core/device.hpp"
#include "strata/core/ernie5_5_layout.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/fp8_block.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/platform/env.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::ernie5_5 {
namespace {

namespace k = strata::kernels;
namespace lay = strata::core::ernie5_5;
using artifact::TensorView;
using Clock = std::chrono::steady_clock;

constexpr int HC = 4, MIX = (2 + HC) * HC, TOPK = 2048, WINDOW = 128, RATIO = 128, ROT = 64;
constexpr int ATTN_MICRO = 128;   // attention micro-batch keeps q/o/o2 scratch compact while MoE amortizes full max_t
constexpr int IDX_SLICE = 16;     // indexer score slice keeps M.scores <= 16 MiB even at 262K context
constexpr int GLU_MICRO = 512;    // dense/shared FFN micro-batch caps gu+act scratch at 84 MiB even at window 4096
constexpr int EXP_MICRO = 1024;   // routed expert GEMM micro-batch caps xs/gus/as/ys scratch at 56 MiB
constexpr float EPS = 1e-6f;      // rms_norm_eps, hc_eps and indexer LayerNorm (checked against config.json at load)

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return {std::istreambuf_iterator<char>(f), {}};
}

bool json_value(const std::string& j, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    for (size_t p = 0; (p = j.find(needle, p)) != std::string::npos; p += needle.size()) {
        int depth = 0;
        bool in = false;
        for (size_t i = 0; i < p; ++i) {
            if (j[i] == '"' && (i == 0 || j[i - 1] != '\\')) in = !in;
            if (!in) depth += (j[i] == '{') - (j[i] == '}');
        }
        if (depth != 1) continue;
        size_t b = j.find(':', p + needle.size());
        if (b == std::string::npos) return false;
        ++b;
        while (b < j.size() && std::isspace((unsigned char) j[b])) ++b;
        size_t e = b;
        if (b < j.size() && j[b] == '"') {
            for (e = b + 1; e < j.size() && (j[e] != '"' || j[e - 1] == '\\'); ++e) {}
            out = j.substr(b + 1, e - b - 1);
            return true;
        }
        int d = 0;
        for (; e < j.size(); ++e) {
            if (j[e] == '[' || j[e] == '{') ++d;
            else if (j[e] == ']' || j[e] == '}') {
                if (d == 0) break;
                --d;
            } else if (d == 0 && j[e] == ',') break;
        }
        out = j.substr(b, e - b);
        while (!out.empty() && std::isspace((unsigned char) out.back())) out.pop_back();
        return true;
    }
    return false;
}

float bf16f(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
const uint16_t* bits16(const TensorView& v) { return reinterpret_cast<const uint16_t*>(v.data); }

void append(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f || !f.write((const char*) data, (std::streamsize) bytes))
        throw std::runtime_error("cannot write " + path);
}

template <class Fn> void parallel(int64_t n, Fn&& fn) {
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(n, (int64_t) std::thread::hardware_concurrency()));
    if (nt == 1) {
        for (int64_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::thread> ts;
    for (int64_t t = 0; t < nt; ++t) {
        const int64_t b = n * t / nt, e = n * (t + 1) / nt;
        ts.emplace_back([&, b, e] {
            for (int64_t i = b; i < e; ++i) fn(i);
        });
    }
    for (auto& th : ts) th.join();
}

enum class KvMode { f32, bf16, fp8 };

/// A device linear matrix [n_out, n_in]: either native BF16 or native FP8 E4M3 + 128x128 F32 block scales.
struct Lin {
    const uint16_t* bf16 = nullptr;
    const uint8_t* fp8 = nullptr;
    const float* scale = nullptr;
    int64_t n_out = 0, n_in = 0, s_cols = 0;
    bool is_fp8() const { return fp8 != nullptr; }
    Lin rows(int64_t r0, int64_t m) const {
        if (fp8) {
            if (r0 % 128 != 0) throw std::runtime_error("ernie5_5: unaligned FP8 row slice");
            return {nullptr, fp8 + r0 * n_in, scale + (r0 / 128) * s_cols, m, n_in, s_cols};
        }
        return {bf16 + r0 * n_in, nullptr, nullptr, m, n_in, 0};
    }
};

struct Layer {
    bool dsa = false;
    float *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_fn[2] = {}, *hc_base[2] = {}, *hc_scale[2] = {};
    float* vha = nullptr;
    // attention weights
    Lin q_down, kv, q_up, wo_a, wo_b, gate, c_wkv, c_wgate;
    Lin q_a, kv_a, q_b, uk_t, uv, idx_q, idx_k, idx_w;
    float *q_norm = nullptr, *kv_norm = nullptr, *sink = nullptr, *ape = nullptr, *c_norm = nullptr;
    float *q_a_norm = nullptr, *kv_a_norm = nullptr, *idx_ln_w = nullptr, *idx_ln_b = nullptr;
    // HCA compact ring caches: 128-row tail for compression, 128-row circular window ring, (cells/128) compressed rows
    float *tail_kv = nullptr, *tail_score = nullptr;
    int tail_len = 0;
    void* win_ring = nullptr;   // F32 [WINDOW, 512], BF16 [WINDOW, 512], or FP8 [WINDOW, 584]
    void* comp = nullptr;       // F32/BF16 [(cells/RATIO)+1, 512] or FP8 [(cells/RATIO)+1, 584]
    // DSA KV and indexer caches
    float *latent_f32 = nullptr, *k_pe_f32 = nullptr, *idx_keys_f32 = nullptr;
    uint16_t *latent_bf16 = nullptr, *k_pe_bf16 = nullptr, *idx_keys_bf16 = nullptr;
    uint8_t *kv_fp8 = nullptr, *idx_keys_fp8 = nullptr;   // 656B fp8_ds_mla, 132B fp8 idx
    // FFN
    Lin f_gate, f_up, f_down, router, fc1, fc2;
    float *r_bias = nullptr, *r_scale = nullptr, *latent_norm = nullptr;
    struct Expert {
        const uint8_t *codes[3] = {}, *scales[3] = {};
        TensorView views[6];
        size_t shard_index = 0;
        uint64_t file_offset = 0;
    };
    std::vector<Expert> experts;
};

/// Tier 2 host DRAM cache (per-layer scan-resistant fill during prefill, clock-LRU during decode).
/// Thread-safe across multiple copy workers: copies never run under `mu`, and `pin_cnt` protects in-flight slots.
struct DramCache {
    int64_t n_slots = 0;
    int64_t n_moe = 0;
    int64_t per_layer_cap = 0;
    size_t blob_bytes = 0;
    bool pinned = false;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<void*> raw_chunks;
    std::vector<int32_t> key_to_slot;   // [n_moe * E] -> slot or -1
    std::vector<int32_t> slot_to_key;   // [n_slots] -> key or -1
    std::vector<int64_t> layer_used;    // [n_moe] slots filled during scan-resistant prefill
    std::vector<uint8_t> ref_bit;       // clock second-chance bit
    std::vector<uint8_t> pin_cnt;       // active concurrent readers or in-flight writer
    int64_t clock_hand = 0;
    int64_t used = 0;
    std::mutex mu;

    ~DramCache() { close(); }

    void close() {
        for (void* p : raw_chunks) {
            if (!p) continue;
            if (pinned) gpu::free(p);
            else std::free(p);
        }
        raw_chunks.clear();
        slot_ptrs.clear();
        key_to_slot.clear();
        slot_to_key.clear();
        layer_used.clear();
        ref_bit.clear();
        pin_cnt.clear();
        n_slots = 0;
        n_moe = 0;
        per_layer_cap = 0;
        used = 0;
    }

    void init(int64_t want_slots, int64_t moe_layers, int64_t n_keys, size_t blob_b, bool try_pin) {
        close();
        blob_bytes = blob_b;
        n_moe = moe_layers;
        key_to_slot.assign((size_t) n_keys, -1);
        layer_used.assign((size_t) std::max<int64_t>(1, moe_layers), 0);
        if (want_slots <= 0) return;
        pinned = try_pin;
        constexpr int64_t kChunkSlots = 32;   // ~204 MiB per allocation chunk
        slot_ptrs.reserve((size_t) want_slots);
        int64_t rem = want_slots;
        while (rem > 0) {
            const int64_t take = std::min(rem, kChunkSlots);
            const size_t bytes = (size_t) take * blob_bytes;
            void* p = pinned ? gpu::alloc_host(bytes) : std::malloc(bytes);
            if (!p) break;
            raw_chunks.push_back(p);
            auto* b = static_cast<uint8_t*>(p);
            for (int64_t i = 0; i < take; ++i) slot_ptrs.push_back(b + (size_t) i * blob_bytes);
            rem -= take;
        }
        n_slots = (int64_t) slot_ptrs.size();
        per_layer_cap = n_moe > 0 ? (n_slots + n_moe - 1) / n_moe : n_slots;
        slot_to_key.assign((size_t) n_slots, -1);
        ref_bit.assign((size_t) n_slots, 0);
        pin_cnt.assign((size_t) n_slots, 0);
        clock_hand = 0;
        used = 0;
    }

    uint8_t* lookup_ptr(int32_t key) {
        if (n_slots <= 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const int32_t s = key_to_slot[(size_t) key];
        if (s < 0) return nullptr;
        ref_bit[(size_t) s] = 1;
        return slot_ptrs[(size_t) s];
    }

    bool lookup_copy(int32_t key, uint8_t* dst) {
        if (n_slots <= 0) return false;
        int32_t s = -1;
        uint8_t* src = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu);
            s = key_to_slot[(size_t) key];
            if (s < 0) return false;
            ref_bit[(size_t) s] = 1;
            ++pin_cnt[(size_t) s];
            src = slot_ptrs[(size_t) s];
        }
        std::memcpy(dst, src, blob_bytes);
        {
            std::lock_guard<std::mutex> lk(mu);
            --pin_cnt[(size_t) s];
        }
        return true;
    }

    /// Reserve a writable cached-RAM slot for `key` (returns nullptr when already present or admission refused).
    /// Caller writes the blob directly into the returned pointer (avoiding read-back from write-combined pinned
    /// staging memory), copies sequentially to `h_ring`, then calls `commit_slot(out_slot, key)`.
    uint8_t* reserve_slot(int32_t key, int64_t ml, bool allow_evict, int32_t& out_slot) {
        out_slot = -1;
        if (n_slots <= 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        if (key_to_slot[(size_t) key] >= 0) {
            ref_bit[(size_t) key_to_slot[(size_t) key]] = 1;
            return nullptr;
        }
        int32_t slot = -1;
        if (used < n_slots) {
            if (!allow_evict && ml >= 0 && ml < n_moe && layer_used[(size_t) ml] >= per_layer_cap) return nullptr;
            slot = (int32_t) used++;
            if (ml >= 0 && ml < n_moe) ++layer_used[(size_t) ml];
        } else {
            if (!allow_evict) return nullptr;
            for (int64_t tries = 0; tries < 2 * n_slots; ++tries) {
                const int64_t c = clock_hand;
                clock_hand = (clock_hand + 1) % n_slots;
                if (pin_cnt[(size_t) c] > 0) continue;
                if (ref_bit[(size_t) c]) {
                    ref_bit[(size_t) c] = 0;
                    continue;
                }
                slot = (int32_t) c;
                break;
            }
            if (slot < 0) return nullptr;
            const int32_t old = slot_to_key[(size_t) slot];
            if (old >= 0) key_to_slot[(size_t) old] = -1;
            slot_to_key[(size_t) slot] = -1;
        }
        ++pin_cnt[(size_t) slot];
        out_slot = slot;
        return slot_ptrs[(size_t) slot];
    }

    void commit_slot(int32_t slot, int32_t key) {
        if (slot < 0) return;
        std::lock_guard<std::mutex> lk(mu);
        if (key_to_slot[(size_t) key] < 0) {
            slot_to_key[(size_t) slot] = key;
            key_to_slot[(size_t) key] = slot;
            ref_bit[(size_t) slot] = 1;
        } else {
            slot_to_key[(size_t) slot] = -1;
            ref_bit[(size_t) slot] = 0;
        }
        --pin_cnt[(size_t) slot];
    }
};

/// Persistent host worker pool for parallel DRAM/SSD expert staging (eliminates per-layer thread creation overhead).
struct HostPool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void()> task_fn;
    uint64_t gen = 0;
    int active = 0;
    bool stop = false;

    ~HostPool() { shutdown(); }

    void start(int n_threads) {
        shutdown();
        n_threads = std::max(1, n_threads);
        workers.reserve((size_t) n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] {
                uint64_t my_gen = 0;
                for (;;) {
                    std::function<void()> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&] { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = task_fn;
                    }
                    fn();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active == 0) cv_done.notify_all();
                    }
                }
            });
        }
    }

    void shutdown() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& th : workers)
            if (th.joinable()) th.join();
        workers.clear();
        stop = false;
    }

    /// Launch `fn` asynchronously on all worker threads; caller must later call `wait()`.
    void launch(std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(mu);
        task_fn = std::move(fn);
        active = (int) workers.size();
        ++gen;
        cv_work.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return active == 0; });
    }
};

/// Tier 1 VRAM per-layer LRU over core::ExpertCache's arena.
struct VramTier {
    core::ExpertCache arena;
    int64_t n_moe = 0, n_exp = 0, n_slots = 0;
    std::vector<int64_t> lo, hi;           // [n_moe] slot range [lo, hi)
    std::vector<int32_t> exp_to_slot;      // [n_moe * n_exp] -> slot or -1
    std::vector<int32_t> slot_to_exp;      // [n_slots] -> expert (0..n_exp-1) or -1
    std::vector<uint64_t> slot_tick;       // [n_slots] LRU timestamp
    std::vector<int64_t> layer_used;       // [n_moe] count of filled slots
    uint64_t tick = 0;

    bool init(int64_t slots, int64_t moe_layers, int64_t experts, size_t blob_bytes, uint64_t max_piece,
              std::string& err) {
        n_moe = moe_layers;
        n_exp = experts;
        n_slots = 0;
        exp_to_slot.assign((size_t) (moe_layers * experts), -1);
        lo.assign((size_t) moe_layers, 0);
        hi.assign((size_t) moe_layers, 0);
        layer_used.assign((size_t) moe_layers, 0);
        if (slots <= 0 || moe_layers <= 0) return true;
        arena.set_max_piece(max_piece);
        // Back off smoothly if VRAM fragmentation refuses the top estimate; open_sized honors set_max_piece
        int64_t try_slots = std::min<int64_t>(slots, moe_layers * experts);
        while (try_slots > 0) {
            std::vector<int64_t> sizes((size_t) try_slots, (int64_t) blob_bytes);
            if (arena.open_sized(sizes, moe_layers, experts, err)) break;
            try_slots = try_slots >= 8 ? (try_slots * 7) / 8 : 0;
        }
        if (try_slots <= 0) return true;   // 0 slots: streaming fallback
        n_slots = arena.slots();
        slot_to_exp.assign((size_t) n_slots, -1);
        slot_tick.assign((size_t) n_slots, 0);
        const int64_t base = n_slots / moe_layers, rem = n_slots % moe_layers;
        int64_t cur = 0;
        for (int64_t l = 0; l < moe_layers; ++l) {
            lo[(size_t) l] = cur;
            cur += base + (l < rem ? 1 : 0);
            hi[(size_t) l] = cur;
        }
        return true;
    }

    int32_t lookup(int64_t ml, int64_t e) {
        if (n_slots <= 0) return -1;
        const int32_t s = exp_to_slot[(size_t) (ml * n_exp + e)];
        if (s >= 0) slot_tick[(size_t) s] = ++tick;
        return s;
    }

    int64_t free_in_layer(int64_t ml) const {
        if (n_slots <= 0) return 0;
        return (hi[(size_t) ml] - lo[(size_t) ml]) - layer_used[(size_t) ml];
    }

    /// Claim an empty slot in layer `ml` (returns -1 when layer's range is full).
    int32_t claim_empty(int64_t ml, int64_t e) {
        if (free_in_layer(ml) <= 0) return -1;
        const int64_t a = lo[(size_t) ml], b = hi[(size_t) ml];
        for (int64_t s = a; s < b; ++s) {
            if (slot_to_exp[(size_t) s] < 0) {
                slot_to_exp[(size_t) s] = (int32_t) e;
                exp_to_slot[(size_t) (ml * n_exp + e)] = (int32_t) s;
                slot_tick[(size_t) s] = ++tick;
                ++layer_used[(size_t) ml];
                return (int32_t) s;
            }
        }
        return -1;
    }

    /// Claim an empty slot or evict the LRU slot in layer `ml` whose expert is not in `pinned_exps`.
    int32_t admit_lru(int64_t ml, int64_t e, const int32_t* pinned_exps, int n_pinned) {
        if (n_slots <= 0) return -1;
        const int32_t empty = claim_empty(ml, e);
        if (empty >= 0) return empty;
        const int64_t a = lo[(size_t) ml], b = hi[(size_t) ml];
        int64_t victim = -1;
        uint64_t best = std::numeric_limits<uint64_t>::max();
        for (int64_t s = a; s < b; ++s) {
            const int32_t cur = slot_to_exp[(size_t) s];
            bool pin = false;
            for (int i = 0; i < n_pinned; ++i)
                if (pinned_exps[i] == cur) {
                    pin = true;
                    break;
                }
            if (pin) continue;
            if (slot_tick[(size_t) s] < best) {
                best = slot_tick[(size_t) s];
                victim = s;
            }
        }
        if (victim < 0) return -1;
        const int32_t old_e = slot_to_exp[(size_t) victim];
        if (old_e >= 0) exp_to_slot[(size_t) (ml * n_exp + old_e)] = -1;
        slot_to_exp[(size_t) victim] = (int32_t) e;
        exp_to_slot[(size_t) (ml * n_exp + e)] = (int32_t) victim;
        slot_tick[(size_t) victim] = ++tick;
        return (int32_t) victim;
    }

    uint8_t* ptr(int32_t slot) { return arena.device_slot(slot); }
};

void prefetch_expert_ssd(const Layer::Expert& X, const artifact::SafeTensorsDir& st) {
    for (int i = 0; i < 6; ++i) st.prefetch(X.views[i]);
}

bool expert_in_page_cache(const Layer::Expert& X) {
#if defined(__linux__)
    static const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(X.codes[0]) & ~(uintptr_t) (pg - 1);
    unsigned char vec = 0;
    return mincore(reinterpret_cast<void*>(addr), pg, &vec) == 0 && (vec & 1u) != 0;
#else
    (void) X;
    return false;
#endif
}

void copy_expert_ssd(const Layer::Expert& X, uint8_t* dst, size_t cb, size_t sb,
                     const artifact::SafeTensorsDir& st, bool drop_os_cache) {
    for (int i = 0; i < 3; ++i) {
        std::memcpy(dst + (size_t) i * cb, X.codes[i], cb);
        std::memcpy(dst + 3 * cb + (size_t) i * sb, X.scales[i], sb);
    }
    if (drop_os_cache) {
        for (int i = 0; i < 6; ++i) st.drop_cache(X.views[i]);
    }
}

}  // namespace

struct Model::Impl {
    lay::Dims d;
    KvMode kv_mode = KvMode::fp8;
    bool fp8_quant = true;
    bool act_fp8 = false;
    bool drop_os_cache = false;
    bool profile = false;
    int attn_t = ATTN_MICRO;
    int idx_t = IDX_SLICE;

    std::unique_ptr<artifact::SafeTensorsDir> st;
    gpu::Stream cs = nullptr;
    gpu::Stream copy_s = nullptr;
    prefill::Gemm gemm;
    std::vector<void*> allocs;
    std::vector<Layer> layers;
    TensorView embed;
    Lin lm_head;
    float *out_norm = nullptr, *head_fn = nullptr, *head_base = nullptr;
    float *mm_ranges = nullptr, *mm_ts = nullptr, *inv_hca = nullptr, *inv_dsa = nullptr, *ones = nullptr;
    float head_scale = 0.0f;

    // 3-tier routed expert cache & async staging ring (RING=10 covers all 10 decode misses in one parallel sweep)
    static constexpr int RING = 10;
    static constexpr int D_RING = 4;
    size_t ex_cb = 0, ex_sb = 0, ex_bytes = 0;
    VramTier vram_tier;
    DramCache dram_tier;
    HostPool pool;
    uint8_t* h_ring[RING] = {};
    uint8_t* d_ring[D_RING] = {};
    gpu::Event* ev_copy[RING] = {};
    gpu::Event* ev_comp[D_RING] = {};
    gpu::Event* ev_decode_miss = nullptr;
    gpu::Event* ev_route = nullptr;
    int32_t* h_route_id = nullptr;
    float* h_route_w = nullptr;

    // Reusable GEMM / dequant / quantization scratch
    int64_t w_bf16_elems = 0;
    int64_t x_bf16_elems = 0;
    int64_t x_pack_elems = 0;
    uint16_t* w_bf16 = nullptr;    // 32 MiB reusable BF16 weight dequant scratch
    uint16_t* x_bf16 = nullptr;    // 32 MiB reusable BF16 activation scratch
    float* x_pack = nullptr;       // 32 MiB packed/quantized FP32 activations for GEMV/strided inputs
    float* tr_a = nullptr;         // transposed multi-head scratch [H * ATTN_MICRO * 512]
    float* tr_b = nullptr;

    // Shared window & micro-batch scratch
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;
    float *h_emb = nullptr, *h_logits = nullptr, *h_grp_w = nullptr;
    int32_t *h_small = nullptr, *h_grp_tok = nullptr, *h_hist = nullptr;
    int32_t *d_pos = nullptr, *d_steps_in = nullptr, *d_steps = nullptr, *d_bpos = nullptr;
    int32_t *d_rows = nullptr, *d_rid = nullptr, *d_topk = nullptr, *d_ids = nullptr;
    float *d_tok_w = nullptr;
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
    std::vector<int32_t> h_rid;
    std::vector<float> h_rw;

    // Memory & profile accounting
    CacheInfo info;
    ProfileStats prof;

    ~Impl() {
        pool.shutdown();
        dram_tier.close();
        vram_tier.arena.close();
        if (ev_route) gpu::event_destroy(ev_route);
        if (ev_decode_miss) gpu::event_destroy(ev_decode_miss);
        for (int i = 0; i < RING; ++i)
            if (ev_copy[i]) gpu::event_destroy(ev_copy[i]);
        for (int i = 0; i < D_RING; ++i)
            if (ev_comp[i]) gpu::event_destroy(ev_comp[i]);
        for (void* p : allocs) gpu::free(p);
        if (copy_s) gpu::stream_destroy(copy_s);
        if (cs) gpu::stream_destroy(cs);
    }

    template <class T> T* dev(size_t count, size_t* acct = nullptr) {
        const size_t bytes = std::max<size_t>(count * sizeof(T), 256);
        T* p = nullptr;
        if (!gpu::alloc_device(&p, bytes))
            throw std::runtime_error("no VRAM for " + std::to_string(bytes) + " bytes (" + gpu::last_error() + ")");
        allocs.push_back(p);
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
        allocs.push_back(p);
        return p;
    }

    void upload(void* dst, const void* src, size_t bytes) {
        for (size_t at = 0; at < bytes; at += stage_bytes) {
            const size_t n = std::min(stage_bytes, bytes - at);
            std::memcpy(stage, static_cast<const uint8_t*>(src) + at, n);
            if (!gpu::copy_async(static_cast<uint8_t*>(dst) + at, stage, n, cs, "ernie5_5 upload") ||
                !gpu::stream_sync(cs))
                throw std::runtime_error(std::string("upload: ") + gpu::last_error());
        }
    }
    void download(void* dst, const void* src, size_t bytes) {
        for (size_t at = 0; at < bytes; at += stage_bytes) {
            const size_t n = std::min(stage_bytes, bytes - at);
            if (!gpu::copy_async(stage, static_cast<const uint8_t*>(src) + at, n, cs, "ernie5_5 download") ||
                !gpu::stream_sync(cs))
                throw std::runtime_error(std::string("download: ") + gpu::last_error());
            std::memcpy(static_cast<uint8_t*>(dst) + at, stage, n);
        }
    }

    TensorView view(const lay::Tensor& t) {
        static const char* names[] = {"BF16", "F32", "F8_E4M3", "I8"};
        std::vector<int64_t> shape = t.shape;
        if (t.type == lay::DType::mxfp4) shape.back() /= 2;
        return st->view(t.name, names[(int) t.type], shape);
    }
    TensorView view(const std::string& name) { return st->view(name); }

    /// Native resident linear weight: BF16 stays BF16, FP8 E4M3 stays FP8 + F32 block scales (saves ~6.5 GiB VRAM).
    Lin lin(const lay::Tensor& t) {
        const TensorView v = view(t);
        if (t.type == lay::DType::bf16) {
            uint16_t* w = dev<uint16_t>((size_t) (t.shape[0] * t.shape[1]), &info.resident_bytes);
            upload(w, v.data, v.bytes);
            st->drop_cache(v);
            return {w, nullptr, nullptr, t.shape[0], t.shape[1], 0};
        }
        const TensorView s = st->view(artifact::SafeTensorsDir::scale_name(t.name), "F32");
        const k::fp8_block::Shape g{t.shape[0], t.shape[1]};
        if (s.elements() != g.scale_rows() * g.scale_cols()) throw std::runtime_error(t.name + ": its scale's shape");
        uint8_t* w = dev<uint8_t>((size_t) (t.shape[0] * t.shape[1]), &info.resident_bytes);
        float* sc = dev<float>((size_t) s.elements(), &info.resident_bytes);
        upload(w, v.data, v.bytes);
        upload(sc, s.data, s.bytes);
        st->drop_cache(v);
        st->drop_cache(s);
        return {nullptr, w, sc, t.shape[0], t.shape[1], g.scale_cols()};
    }

    float* vec(const std::string& name, int64_t n) {
        const TensorView v = view(name);
        if (v.elements() != n) throw std::runtime_error(name + ": " + std::to_string(v.elements()) + " values");
        std::vector<float> h((size_t) n);
        if (v.dtype == "F32") std::memcpy(h.data(), v.data, (size_t) n * 4);
        else if (v.dtype == "BF16")
            for (int64_t i = 0; i < n; ++i) h[(size_t) i] = bf16f(bits16(v)[i]);
        else throw std::runtime_error(name + ": dtype " + v.dtype);
        float* p = dev<float>((size_t) n, &info.resident_bytes);
        upload(p, h.data(), h.size() * 4);
        st->drop_cache(v);
        return p;
    }

    float* f32_t(const std::string& name, int64_t in, int64_t out) {
        const TensorView v = st->view(name, "F32", {in, out});
        std::vector<float> h((size_t) (in * out));
        const float* s = reinterpret_cast<const float*>(v.data);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t o = 0; o < out; ++o) h[(size_t) (o * in + i)] = s[i * out + o];
        float* p = dev<float>(h.size(), &info.resident_bytes);
        upload(p, h.data(), h.size() * 4);
        st->drop_cache(v);
        return p;
    }

    float scalar(const std::string& name) {
        const TensorView v = st->view(name, "F32", {1});
        float s;
        std::memcpy(&s, v.data, 4);
        st->drop_cache(v);
        return s;
    }

    size_t hca_row_bytes() const {
        if (kv_mode == KvMode::fp8) return 584;
        if (kv_mode == KvMode::bf16) return (size_t) d.head_dim * 2;
        return (size_t) d.head_dim * 4;
    }

    void load_layer(int64_t l, Layer& L, int64_t cells) {
        const std::vector<lay::Tensor> ts = layer_tensors(l, L.dsa ? lay::Attn::dsa : lay::Attn::hca, d);
        auto T = [&](const std::string& suffix) -> const lay::Tensor& {
            const std::string name = "model.layers." + std::to_string(l) + "." + suffix;
            for (const auto& t : ts)
                if (t.name == name) return t;
            throw std::runtime_error("layout: no " + name);
        };
        const std::string p = "model.layers." + std::to_string(l) + ".";
        const int64_t N = d.hidden;
        L.attn_norm = vec(p + "input_layernorm.weight", N);
        L.ffn_norm = vec(p + "post_attention_layernorm.weight", N);
        const char* hcn[2] = {"self_attention_hyper_connection.", "mlp_hyper_connection."};
        for (int i = 0; i < 2; ++i) {
            const std::string h = p + hcn[i];
            L.hc_fn[i] = f32_t(h + "mapping_proj.weight", HC * N, MIX);
            L.hc_base[i] = vec(h + "bias", MIX);
            const float sc[3] = {scalar(h + "alpha_pre"), scalar(h + "alpha_post"), scalar(h + "alpha_res")};
            L.hc_scale[i] = dev<float>(3, &info.resident_bytes);
            upload(L.hc_scale[i], sc, sizeof sc);
        }
        {
            const TensorView u = view(T("self_attn.vha_postmix_U")), v = view(T("self_attn.vha_postmix_V"));
            const int64_t H = u.dim(0), R = u.dim(1);
            std::vector<float> uf((size_t) (H * R)), vf(uf.size()), m((size_t) (H * H));
            for (size_t i = 0; i < uf.size(); ++i) uf[i] = bf16f(bits16(u)[i]), vf[i] = bf16f(bits16(v)[i]);
            k::ernie5_5_vha_matrix(uf.data(), vf.data(), (int) H, (int) R, m.data());
            L.vha = dev<float>(m.size(), &info.resident_bytes);
            upload(L.vha, m.data(), m.size() * 4);
            st->drop_cache(u);
            st->drop_cache(v);
        }
        const std::string a = p + "self_attn.", c = a + "core_attention.";
        L.gate = lin(T("self_attn.gate_proj.weight"));
        L.wo_b = lin(T("self_attn.o_proj.weight"));
        if (!L.dsa) {
            L.q_down = lin(T("self_attn.linear_q_down_proj.weight"));
            L.kv = lin(T("self_attn.linear_kv_proj.weight"));
            L.q_up = lin(T("self_attn.linear_q_up_proj.weight"));
            L.wo_a = lin(T("self_attn.linear_o_group_proj"));
            L.c_wkv = lin(T("self_attn.core_attention.compressor.linear_wkv.weight"));
            L.c_wgate = lin(T("self_attn.core_attention.compressor.linear_wgate.weight"));
            L.q_norm = vec(a + "q_layernorm.weight", d.q_lora);
            L.kv_norm = vec(a + "kv_layernorm.weight", d.head_dim);
            L.sink = vec(c + "attn_sink", d.heads);
            L.ape = vec(c + "compressor.ape", d.ratio * d.head_dim);
            L.c_norm = vec(c + "compressor.norm.weight", d.head_dim);
            // Compact HCA ring caches: only RATIO=128 tail rows + WINDOW=128 circular ring + cells/128 compressed rows
            L.tail_kv = dev<float>((size_t) (RATIO * d.head_dim), &info.kv_bytes);
            L.tail_score = dev<float>((size_t) (RATIO * d.head_dim), &info.kv_bytes);
            L.tail_len = 0;
            const size_t rb = hca_row_bytes();
            L.win_ring = dev_bytes((size_t) WINDOW * rb, &info.kv_bytes);
            L.comp = dev_bytes((size_t) (cells / RATIO + 1) * rb, &info.kv_bytes);
        } else {
            L.q_a = lin(T("self_attn.q_a_proj.weight"));
            L.kv_a = lin(T("self_attn.kv_a_proj_with_mqa.weight"));
            L.q_b = lin(T("self_attn.q_b_proj.weight"));
            L.idx_q = lin(T("self_attn.core_attention.indexer.wq_b.weight"));
            L.idx_k = lin(T("self_attn.core_attention.indexer.wk.weight"));
            L.idx_w = lin(T("self_attn.core_attention.indexer.weights_proj.weight"));
            L.q_a_norm = vec(a + "q_a_layernorm.weight", d.mla_q_lora);
            L.kv_a_norm = vec(a + "kv_a_layernorm.weight", d.kv_lora);
            L.idx_ln_w = vec(c + "indexer.k_norm.weight", d.idx_dim);
            L.idx_ln_b = vec(c + "indexer.k_norm.bias", d.idx_dim);
            L.sink = vec(c + "softmax_offset", d.mla_heads);
            {
                const lay::Tensor& t = T("self_attn.kv_b_proj.weight");
                const TensorView v = view(t);
                const TensorView s = st->view(artifact::SafeTensorsDir::scale_name(t.name), "F32");
                const int64_t H = d.mla_heads, NO = d.nope, VD = d.v_head, LR = d.kv_lora;
                const k::fp8_block::Shape g{t.shape[0], t.shape[1]};
                std::vector<uint16_t> full((size_t) (g.n * g.k)), ukt((size_t) (H * LR * NO)), uv((size_t) (H * VD * LR));
                parallel(g.n, [&](int64_t r) {
                    k::fp8_block::dequant_row_bf16(v.data, reinterpret_cast<const float*>(s.data), g, r,
                                                   full.data() + r * g.k);
                });
                for (int64_t h = 0; h < H; ++h) {
                    const uint16_t* hb = full.data() + h * (NO + VD) * LR;
                    for (int64_t i = 0; i < NO; ++i)
                        for (int64_t j = 0; j < LR; ++j) ukt[(size_t) ((h * LR + j) * NO + i)] = hb[i * LR + j];
                    std::memcpy(uv.data() + h * VD * LR, hb + NO * LR, (size_t) (VD * LR) * 2);
                }
                uint16_t* d_ukt = dev<uint16_t>(ukt.size(), &info.resident_bytes);
                upload(d_ukt, ukt.data(), ukt.size() * 2);
                L.uk_t = {d_ukt, nullptr, nullptr, H * LR, NO, 0};
                uint16_t* d_uv = dev<uint16_t>(uv.size(), &info.resident_bytes);
                upload(d_uv, uv.data(), uv.size() * 2);
                L.uv = {d_uv, nullptr, nullptr, H * VD, LR, 0};
                st->drop_cache(v);
                st->drop_cache(s);
            }
            if (kv_mode == KvMode::f32) {
                L.latent_f32 = dev<float>((size_t) (cells * d.kv_lora), &info.kv_bytes);
                L.k_pe_f32 = dev<float>((size_t) (cells * d.rope), &info.kv_bytes);
                L.idx_keys_f32 = dev<float>((size_t) (cells * d.idx_dim), &info.kv_bytes);
            } else if (kv_mode == KvMode::bf16) {
                L.latent_bf16 = dev<uint16_t>((size_t) (cells * d.kv_lora), &info.kv_bytes);
                L.k_pe_bf16 = dev<uint16_t>((size_t) (cells * d.rope), &info.kv_bytes);
                L.idx_keys_bf16 = dev<uint16_t>((size_t) (cells * d.idx_dim), &info.kv_bytes);
            } else {
                L.kv_fp8 = dev<uint8_t>((size_t) cells * 656, &info.kv_bytes);
                L.idx_keys_fp8 = dev<uint8_t>((size_t) cells * 132, &info.kv_bytes);
            }
        }
        if (l == 0) {
            L.f_gate = lin(T("mlp.gate_proj.weight"));
            L.f_up = lin(T("mlp.up_proj.weight"));
            L.f_down = lin(T("mlp.down_proj.weight"));
            return;
        }
        const std::string m = p + "block_sparse_moe.";
        L.f_gate = lin(T("block_sparse_moe.shared_experts.w1.weight"));
        L.f_up = lin(T("block_sparse_moe.shared_experts.w3.weight"));
        L.f_down = lin(T("block_sparse_moe.shared_experts.w2.weight"));
        L.fc1 = lin(T("block_sparse_moe.fc1_latent_proj.weight"));
        L.fc2 = lin(T("block_sparse_moe.fc2_latent_proj.weight"));
        L.latent_norm = vec(m + "latent_norm.weight", d.latent);
        {
            const TensorView g0 = view(T("block_sparse_moe.gate.weight")), g1 = view(T("block_sparse_moe.gate.weight_1"));
            uint16_t* rw_d = dev<uint16_t>((size_t) (2 * d.experts * N), &info.resident_bytes);
            upload(rw_d, g0.data, g0.bytes);
            upload(rw_d + d.experts * N, g1.data, g1.bytes);
            L.router = {rw_d, nullptr, nullptr, 2 * d.experts, N, 0};
            st->drop_cache(g0);
            st->drop_cache(g1);
        }
        L.r_bias = vec(m + "e_score_correction_bias", d.experts);
        L.r_scale = vec(m + "gate.routed_scaling_factor_param", d.experts);
        L.experts.resize((size_t) d.experts);
        for (int64_t e = 0; e < d.experts; ++e) {
            const auto et = lay::expert_tensors(l, e, d);
            auto& X = L.experts[(size_t) e];
            for (size_t i = 0; i < 3; ++i) {
                const TensorView vc = view(et[i]);
                const TensorView vs = st->view(et[i].name + "_scale_inv", "F8_E8M0",
                                               {et[i].shape[0], et[i].shape[1] / 32});
                X.codes[i] = vc.data;
                X.scales[i] = vs.data;
                X.views[2 * i] = vc;
                X.views[2 * i + 1] = vs;
                if (i == 0) {
                    X.shard_index = vc.shard_index;
                    X.file_offset = vc.file_offset;
                }
            }
        }
    }

    void rms(const float* in, const float* w, float* out, int64_t n, int64_t T) {
        k::rms_norm_rows(in, w, 1, out, nullptr, (int) n, (int) T, EPS, cs);
    }

    /// Linear product Y[T, N] = X[T, K] @ W[N, K]^T using direct FP8/BF16 GEMV for T <= 8 and shared prefill::Gemm
    /// for T > 8.  Applies optional dynamic per-token 128-wide FP8 UE8M0 activation quantization when `act_fp8` is on.
    void mv(const Lin& W, const float* X, int64_t ldx, float* Y, int64_t ldy, int64_t T) {
        if (T <= 0 || W.n_out <= 0 || W.n_in <= 0) return;
        const int64_t K = W.n_in, N = W.n_out;
        const bool qa = act_fp8 && W.is_fp8() && (K % 128 == 0);
        if (T <= 8) {
            const float* xin = X;
            int64_t ldx_in = ldx;
            if (qa) {
                if (ldx != K) {
                    gpu::copy2d_async(x_pack, (size_t) K * 4, X, (size_t) ldx * 4, (size_t) K * 4, (size_t) T, cs);
                    k::ernie5_5_fp8_act_quant_f32(x_pack, x_pack, T, K, cs);
                } else {
                    k::ernie5_5_fp8_act_quant_f32(X, x_pack, T, K, cs);
                }
                xin = x_pack;
                ldx_in = K;
            }
            if (W.is_fp8()) k::ernie5_5_fp8_gemv(xin, ldx_in, W.fp8, W.scale, Y, ldy, N, K, T, cs);
            else k::bf16_gemv_fp32_mmvf_multi(xin, ldx_in, W.bf16, Y, ldy, K, N, (int) T, cs);
            return;
        }
        const int64_t t_step = std::max<int64_t>(1, std::min<int64_t>(T, std::min(x_bf16_elems, x_pack_elems) / K));
        for (int64_t t0 = 0; t0 < T; t0 += t_step) {
            const int64_t nt = std::min(t_step, T - t0);
            const float* xs_src = X + t0 * ldx;
            if (ldx != K) {
                gpu::copy2d_async(x_pack, (size_t) K * 4, xs_src, (size_t) ldx * 4, (size_t) K * 4, (size_t) nt, cs);
                xs_src = x_pack;
            }
            if (qa) k::ernie5_5_fp8_act_quant_bf16(xs_src, x_bf16, nt, K, cs);
            else k::ernie5_5_f32_to_bf16(xs_src, x_bf16, nt * K, cs);

            float* y_dst = Y + t0 * ldy;
            if (!W.is_fp8()) {
                gemm.bf16(x_bf16, W.bf16, y_dst, nt, N, K, ldy);
            } else {
                int64_t tile_n = (w_bf16_elems / K) & ~127ll;
                if (tile_n < 128) tile_n = std::max<int64_t>(1, w_bf16_elems / K);
                for (int64_t n0 = 0; n0 < N; n0 += tile_n) {
                    const int64_t tn = std::min(tile_n, N - n0);
                    k::ernie5_5_fp8_dequant_bf16(W.fp8, W.scale, w_bf16, n0, tn, K, W.s_cols, cs);
                    gemm.bf16(x_bf16, w_bf16, y_dst + n0, nt, tn, K, ldy);
                }
            }
        }
    }

    /// Compute one routed expert for `m` routed rows (`d_tok_idx[0..m)` in `lat`) from device blob `blob`, accumulating
    /// weighted outputs directly into `r` [T, LT].  Weights dequantize once; rows micro-batch at EXP_MICRO.
    void compute_expert_prefill(const uint8_t* blob, const int32_t* d_tok_idx, const float* d_w, int64_t m) {
        const int64_t LT = d.latent, IF = d.expert_ffn;
        const uint8_t* w1_c = blob;
        const uint8_t* w3_c = blob + ex_cb;
        const uint8_t* w2_c = blob + 2 * ex_cb;
        const uint8_t* w1_s = blob + 3 * ex_cb;
        const uint8_t* w3_s = blob + 3 * ex_cb + ex_sb;
        const uint8_t* w2_s = blob + 3 * ex_cb + 2 * ex_sb;
        if (m <= 8) {
            k::ernie5_5_gather_rows(lat, d_tok_idx, m, LT, xs, cs);
            const float* xin = xs;
            if (act_fp8) {
                k::ernie5_5_fp8_act_quant_f32(xs, x_pack, m, LT, cs);
                xin = x_pack;
            }
            k::ernie5_5_mxfp4_situ_gemv(xin, LT, w1_c, w1_s, w3_c, w3_s, as, IF, IF, LT, m, 4.0f, 25.0f, cs);
            if (act_fp8) k::ernie5_5_fp8_act_quant_f32(as, as, m, IF, cs);
            k::ernie5_5_mxfp4_down_gemv(as, IF, w2_c, w2_s, ys, LT, LT, IF, m, nullptr, false, cs);
            k::ernie5_5_moe_scatter_add(ys, d_tok_idx, d_w, m, LT, r, cs);
            return;
        }
        // Matrix path: dequant all 3 MXFP4 matrices once (12M BF16 elems = 24 MiB <= 32 MiB w_bf16), then prefill::Gemm
        uint16_t* w1_b = w_bf16;
        uint16_t* w3_b = w_bf16 + IF * LT;
        uint16_t* w2_b = w_bf16 + 2 * IF * LT;
        k::ernie5_5_mxfp4_bf16(w1_c, w1_s, IF, LT, w1_b, cs);
        k::ernie5_5_mxfp4_bf16(w3_c, w3_s, IF, LT, w3_b, cs);
        k::ernie5_5_mxfp4_bf16(w2_c, w2_s, LT, IF, w2_b, cs);
        for (int64_t r0 = 0; r0 < m; r0 += EXP_MICRO) {
            const int64_t rm = std::min<int64_t>(EXP_MICRO, m - r0);
            k::ernie5_5_gather_rows(lat, d_tok_idx + r0, rm, LT, xs, cs);
            if (act_fp8) k::ernie5_5_fp8_act_quant_bf16(xs, x_bf16, rm, LT, cs);
            else k::ernie5_5_f32_to_bf16(xs, x_bf16, rm * LT, cs);
            gemm.bf16(x_bf16, w1_b, gus, rm, IF, LT, 2 * IF);
            gemm.bf16(x_bf16, w3_b, gus + IF, rm, IF, LT, 2 * IF);
            k::ernie5_5_situ_glu(gus, as, IF, rm, 4.0f, 25.0f, cs);
            if (act_fp8) k::ernie5_5_fp8_act_quant_bf16(as, x_bf16, rm, IF, cs);
            else k::ernie5_5_f32_to_bf16(as, x_bf16, rm * IF, cs);
            gemm.bf16(x_bf16, w2_b, ys, rm, LT, IF, LT);
            k::ernie5_5_moe_scatter_add(ys, d_tok_idx + r0, d_w + r0, rm, LT, r, cs);
        }
    }

    void sync_for_prof() {
        if (profile && !gpu::stream_sync(cs))
            throw std::runtime_error(std::string("profile sync: ") + gpu::last_error());
    }
};

Model::Model() = default;
Model::~Model() = default;
int64_t Model::vocab() const { return m_ ? m_->d.vocab : 0; }
const float* Model::logits_dev() const { return m_ ? m_->logits : nullptr; }
const ProfileStats& Model::profile_stats() const {
    static const ProfileStats empty{};
    return m_ ? m_->prof : empty;
}
void Model::reset_profile() {
    if (m_) m_->prof = ProfileStats{};
}
CacheInfo Model::cache_info() const { return m_ ? m_->info : CacheInfo{}; }

void Model::reset() {
    pos_ = 0;
    if (!m_) return;
    for (auto& L : m_->layers) L.tail_len = 0;
}

bool is_ernie5_5_dir(const std::string& dir) {
    std::string type;
    return json_value(read_file(dir + "/config.json"), "model_type", type) && type == "ernie5_5_moe";
}

bool Model::load(const Options& opt, std::string& err) {
    try {
        opt_ = opt;
        if (!is_ernie5_5_dir(opt.dir)) throw std::runtime_error(opt.dir + " is not an ERNIE 5.5 folder");
        m_ = std::make_unique<Impl>();
        Impl& M = *m_;
        const std::string cfg = read_file(opt.dir + "/config.json");
        if (cfg.empty()) throw std::runtime_error(opt.dir + ": cannot read config.json");
        auto num = [&](const std::string& k, double want) {
            std::string v;
            if (!json_value(cfg, k, v)) throw std::runtime_error("config.json: no " + k);
            if (std::fabs(std::stod(v) - want) > 1e-12)
                throw std::runtime_error("config.json: " + k + " is " + v + ", expected " + std::to_string(want));
        };
        const lay::Dims& d = M.d;
        num("num_hidden_layers", (double) d.layers);
        num("hidden_size", (double) d.hidden);
        num("vocab_size", (double) d.vocab);
        num("num_attention_heads", (double) d.heads);
        num("head_dim", (double) d.head_dim);
        num("q_lora_rank", (double) d.q_lora);
        num("o_groups", (double) d.o_groups);
        num("o_lora_rank", (double) d.o_lora);
        num("hybrid_mla_num_attention_heads", (double) d.mla_heads);
        num("hybrid_mla_q_lora_rank", (double) d.mla_q_lora);
        num("hybrid_mla_kv_lora_rank", (double) d.kv_lora);
        num("hybrid_mla_qk_nope_head_dim", (double) d.nope);
        num("hybrid_mla_qk_rope_head_dim", (double) d.rope);
        num("hybrid_mla_v_head_dim", (double) d.v_head);
        num("index_n_heads", (double) d.idx_heads);
        num("index_head_dim", (double) d.idx_dim);
        num("intermediate_size", (double) d.dense_ffn);
        num("moe_latent_size", (double) d.latent);
        num("moe_intermediate_size", (double) d.expert_ffn);
        num("hc_mult", HC);
        num("hc_sinkhorn_iters", 20);
        num("hc_eps", 1e-6);
        num("rms_norm_eps", 1e-6);
        num("num_experts_per_tok", 10);
        num("n_routed_experts", (double) d.experts);
        num("first_k_dense_replace", 1);
        num("sliding_window", WINDOW);
        num("index_topk", TOPK);
        num("compress_rope_theta", 160000);
        num("rope_theta", 8000000);
        num("activation_situ_beta", 4);
        num("activation_situ_linear_beta", 25);
        std::string ratios;
        if (!json_value(cfg, "compress_ratios", ratios)) throw std::runtime_error("config.json: no compress_ratios");
        std::vector<int> kinds;
        for (char& ch : ratios)
            if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
        std::istringstream rs(ratios);
        for (int r; rs >> r;) {
            if (r != RATIO && r > 0) throw std::runtime_error("config.json: a compress ratio of " + std::to_string(r));
            kinds.push_back(r);
        }
        if ((int64_t) kinds.size() != d.layers) throw std::runtime_error("config.json: compress_ratios' length");
        if (opt.max_t < 1 || opt.max_cells < opt.max_t || opt.max_cells % RATIO != 0)
            throw std::runtime_error("--max-context must be a multiple of 128, at least the window");

        M.fp8_quant = opt.fp8_quant;
        M.act_fp8 = opt.act_fp8;
        M.drop_os_cache = (opt.expert_ram_mib == 0);
        M.profile = opt.profile || (strata::env_get("ERNIE_PROFILE") != nullptr &&
                                    strata::env_get("ERNIE_PROFILE")[0] == '1');
        if (opt.kv_format == "f32") M.kv_mode = KvMode::f32;
        else if (opt.kv_format == "bf16") M.kv_mode = KvMode::bf16;
        else if (opt.kv_format == "fp8") M.kv_mode = KvMode::fp8;
        else if (!opt.kv_format.empty()) throw std::runtime_error("unknown --kv-format: " + opt.kv_format);
        else M.kv_mode = M.fp8_quant ? KvMode::fp8 : KvMode::bf16;

        M.info.mode_label = M.act_fp8 ? "素Q(fp8+act)" : (M.fp8_quant ? "素Q(fp8)" : "素F(fp)");
        M.info.kv_label = M.kv_mode == KvMode::fp8 ? "fp8_ds_mla" : M.kv_mode == KvMode::bf16 ? "bf16" : "f32";

        M.cs = gpu::stream_create();
        M.copy_s = gpu::stream_create_copy();
        if (!M.cs || !M.copy_s) throw std::runtime_error(std::string("stream: ") + gpu::last_error());
        std::string gerr;
        if (!M.gemm.init(M.cs, 0, gerr)) throw std::runtime_error("prefill::Gemm: " + gerr);
        M.gemm.prepare();

        M.stage_bytes = 64u << 20;
        M.stage = M.host<uint8_t>(M.stage_bytes);
        M.st = std::make_unique<artifact::SafeTensorsDir>(opt.dir);

        const int64_t N = d.hidden, cells = opt.max_cells, T = opt.max_t;
        const int T_a = std::min<int>((int) T, ATTN_MICRO);
        const int T_i = std::min<int>(T_a, IDX_SLICE);
        M.attn_t = T_a;
        M.idx_t = T_i;

        const int nl = opt.layers > 0 ? (int) std::min<int64_t>(opt.layers, d.layers) : (int) d.layers;
        M.layers.resize((size_t) nl);
        for (int l = 0; l < nl; ++l) {
            M.layers[(size_t) l].dsa = lay::attn_kind(kinds[(size_t) l]) == lay::Attn::dsa;
            M.load_layer(l, M.layers[(size_t) l], cells);
            std::fprintf(stderr, "\rxestrata (ernie5.5): layer %d of %d loaded", l + 1, nl);
        }
        std::fprintf(stderr, "\n");

        M.embed = M.st->view("model.embed_tokens.weight", "BF16", {d.vocab, N});
        M.lm_head = M.lin({"lm_head.weight", lay::DType::bf16, {d.vocab, N}});
        M.out_norm = M.vec("model.norm.weight", N);
        M.head_fn = M.f32_t("model.mhc_contract.hc_head_fn", HC * N, HC);
        M.head_base = M.vec("model.mhc_contract.hc_head_base", HC);
        M.head_scale = M.scalar("model.mhc_contract.hc_head_scale");
        M.mm_ranges = M.vec("model.lm_head.multimax_ranges", 4);
        M.mm_ts = M.vec("model.lm_head.multimax_ts", 4);
        {
            float hca[ROT / 2], dsa[ROT / 2];
            k::ernie5_5_rope_freqs(160000.0, ROT, 16.0, 65536, 32, 1, hca);
            k::ernie5_5_rope_freqs(8e6, ROT, 1.0, 65536, 32, 1, dsa);
            M.inv_hca = M.dev<float>(ROT / 2, &M.info.resident_bytes);
            M.inv_dsa = M.dev<float>(ROT / 2, &M.info.resident_bytes);
            M.upload(M.inv_hca, hca, sizeof hca);
            M.upload(M.inv_dsa, dsa, sizeof dsa);
            std::vector<float> ones((size_t) d.head_dim, 1.0f);
            M.ones = M.dev<float>(ones.size(), &M.info.resident_bytes);
            M.upload(M.ones, ones.data(), ones.size() * 4);
        }

        // Shared reusable GEMM & dequant scratch (32 MiB W_bf16 + 32 MiB X_bf16 + >=32 MiB X_pack)
        M.w_bf16_elems = 16ll << 20;   // 32 MiB (>= 3 * 2048 * 2048 for routed expert dequant, tiled FP8 dense)
        M.x_bf16_elems = 16ll << 20;   // 32 MiB (>= EXP_MICRO * 2048 and T_a * 64 * 512)
        M.x_pack_elems = std::max<int64_t>(8ll << 20, (int64_t) T_a * d.heads * d.head_dim);
        M.w_bf16 = M.dev<uint16_t>((size_t) M.w_bf16_elems, &M.info.scratch_bytes);
        M.x_bf16 = M.dev<uint16_t>((size_t) M.x_bf16_elems, &M.info.scratch_bytes);
        M.x_pack = M.dev<float>((size_t) M.x_pack_elems, &M.info.scratch_bytes);
        M.tr_a = M.dev<float>((size_t) ((int64_t) T_a * d.mla_heads * d.kv_lora), &M.info.scratch_bytes);
        M.tr_b = M.dev<float>((size_t) ((int64_t) T_a * d.mla_heads * d.kv_lora), &M.info.scratch_bytes);

        // Async routed expert staging ring & persistent host copy pool
        M.ex_cb = (size_t) (d.expert_ffn * d.latent / 2);
        M.ex_sb = (size_t) (d.expert_ffn * d.latent / 32);
        M.ex_bytes = 3 * (M.ex_cb + M.ex_sb);
        for (int i = 0; i < Impl::RING; ++i) {
            M.h_ring[i] = M.host<uint8_t>(M.ex_bytes);
            if (!gpu::event_create(&M.ev_copy[i])) throw std::runtime_error("event_create");
        }
        for (int i = 0; i < Impl::D_RING; ++i) {
            M.d_ring[i] = M.dev<uint8_t>(M.ex_bytes, &M.info.scratch_bytes);
            if (!gpu::event_create(&M.ev_comp[i])) throw std::runtime_error("event_create");
        }
        if (!gpu::event_create(&M.ev_decode_miss) || !gpu::event_create(&M.ev_route))
            throw std::runtime_error("event_create");
        M.h_route_id = M.host<int32_t>(16);
        M.h_route_w = M.host<float>(16);
        const int hw_t = (int) std::thread::hardware_concurrency();
        M.pool.start(std::max(1, std::min(4, hw_t >= 4 ? hw_t / 2 : 1)));

        // Window & micro-batch scratch
        const int64_t K = 10, P = T * K, W = std::max(d.dense_ffn, d.shared_ffn);
        M.h_emb = M.host<float>((size_t) (T * N));
        M.h_small = M.host<int32_t>((size_t) (T * (1 + k::kStepCount) + T / RATIO + 4));
        M.h_grp_tok = M.host<int32_t>((size_t) P);
        M.h_grp_w = M.host<float>((size_t) P);
        M.h_hist = M.host<int32_t>((size_t) k::kPenaltyWindowCap);
        M.h_logits = M.host<float>((size_t) d.vocab);
        M.d_pos = M.dev<int32_t>((size_t) T, &M.info.scratch_bytes);
        M.d_steps_in = M.dev<int32_t>((size_t) (T * k::kStepCount), &M.info.scratch_bytes);
        M.d_steps = M.dev<int32_t>((size_t) (T * k::kStepCount), &M.info.scratch_bytes);
        M.d_bpos = M.dev<int32_t>((size_t) (T / RATIO + 4), &M.info.scratch_bytes);
        M.d_rows = M.dev<int32_t>((size_t) P, &M.info.scratch_bytes);
        M.d_rid = M.dev<int32_t>((size_t) P, &M.info.scratch_bytes);
        M.d_tok_w = M.dev<float>((size_t) P, &M.info.scratch_bytes);
        M.d_topk = M.dev<int32_t>((size_t) T_a * (size_t) TOPK, &M.info.scratch_bytes);
        M.d_ids = M.dev<int32_t>((size_t) T_a * (size_t) (TOPK + WINDOW), &M.info.scratch_bytes);

        M.hs = M.dev<float>((size_t) (T * HC * N), &M.info.scratch_bytes);
        M.mixes = M.dev<float>((size_t) (T * MIX), &M.info.scratch_bytes);
        M.post = M.dev<float>((size_t) (T * HC), &M.info.scratch_bytes);
        M.comb = M.dev<float>((size_t) (T * HC * HC), &M.info.scratch_bytes);
        M.y = M.dev<float>((size_t) (T * N), &M.info.scratch_bytes);
        M.x = M.dev<float>((size_t) (T * N), &M.info.scratch_bytes);
        M.f = M.dev<float>((size_t) (T * N), &M.info.scratch_bytes);

        M.qr = M.dev<float>((size_t) ((int64_t) T_a * d.q_lora), &M.info.scratch_bytes);
        M.q = M.dev<float>((size_t) ((int64_t) T_a * d.heads * d.head_dim), &M.info.scratch_bytes);
        M.qpe = M.dev<float>((size_t) ((int64_t) T_a * d.mla_heads * d.rope), &M.info.scratch_bytes);
        M.qlat = M.dev<float>((size_t) ((int64_t) T_a * d.mla_heads * d.kv_lora), &M.info.scratch_bytes);
        M.o = M.dev<float>((size_t) ((int64_t) T_a * d.heads * d.head_dim), &M.info.scratch_bytes);
        M.o2 = M.dev<float>((size_t) ((int64_t) T_a * d.heads * d.head_dim), &M.info.scratch_bytes);
        M.z = M.dev<float>((size_t) ((int64_t) T_a * d.o_groups * d.o_lora), &M.info.scratch_bytes);
        M.gt = M.dev<float>((size_t) ((int64_t) T_a * d.mla_heads * d.v_head), &M.info.scratch_bytes);
        M.kvl = M.dev<float>((size_t) ((int64_t) T_a * (d.kv_lora + d.rope)), &M.info.scratch_bytes);
        M.chunk_ckv = M.dev<float>((size_t) ((int64_t) T_a * d.head_dim), &M.info.scratch_bytes);
        M.chunk_cscore = M.dev<float>((size_t) ((int64_t) T_a * d.head_dim), &M.info.scratch_bytes);
        M.chunk_crows = M.dev<float>((size_t) ((int64_t) T_a * d.head_dim), &M.info.scratch_bytes);
        M.chunk_comp = M.dev<float>((size_t) ((int64_t) (T_a / RATIO + 2) * d.head_dim), &M.info.scratch_bytes);
        M.chunk_crows_p = M.dev_bytes((size_t) T_a * M.hca_row_bytes(), &M.info.scratch_bytes);
        M.chunk_comp_p = M.dev_bytes((size_t) (T_a / RATIO + 2) * M.hca_row_bytes(), &M.info.scratch_bytes);
        M.dsa_lat = M.dev<float>((size_t) ((int64_t) T_a * d.kv_lora), &M.info.scratch_bytes);
        M.dsa_pe = M.dev<float>((size_t) ((int64_t) T_a * d.rope), &M.info.scratch_bytes);

        M.iq = M.dev<float>((size_t) ((int64_t) T_a * d.idx_heads * d.idx_dim), &M.info.scratch_bytes);
        M.ik = M.dev<float>((size_t) ((int64_t) T_a * d.idx_dim), &M.info.scratch_bytes);
        M.ik_rot = M.dev<float>((size_t) ((int64_t) T_a * d.idx_dim), &M.info.scratch_bytes);
        M.iw = M.dev<float>((size_t) ((int64_t) T_a * d.idx_heads), &M.info.scratch_bytes);
        M.iw_sc = M.dev<float>((size_t) ((int64_t) T_a * d.idx_heads), &M.info.scratch_bytes);
        M.iq_bf16 = M.dev<uint16_t>((size_t) ((int64_t) T_a * d.idx_heads * d.idx_dim), &M.info.scratch_bytes);
        M.iq_fp8 = M.dev<uint8_t>((size_t) ((int64_t) T_a * d.idx_heads * d.idx_dim), &M.info.scratch_bytes);
        M.scores = M.dev<float>((size_t) ((int64_t) T_i * cells), &M.info.scratch_bytes);

        const int64_t T_glu = std::min<int64_t>(T, GLU_MICRO);
        const int64_t T_exp = std::min<int64_t>(T, EXP_MICRO);
        M.gu = M.dev<float>((size_t) (T_glu * 2 * W), &M.info.scratch_bytes);
        M.act = M.dev<float>((size_t) (T_glu * W), &M.info.scratch_bytes);
        M.shared = M.dev<float>((size_t) (T * N), &M.info.scratch_bytes);
        M.rlog = M.dev<float>((size_t) (T * 2 * d.experts), &M.info.scratch_bytes);
        M.rw = M.dev<float>((size_t) P, &M.info.scratch_bytes);
        M.lat = M.dev<float>((size_t) (T * d.latent), &M.info.scratch_bytes);
        M.r = M.dev<float>((size_t) (T * d.latent), &M.info.scratch_bytes);
        M.xs = M.dev<float>((size_t) (T_exp * d.latent), &M.info.scratch_bytes);
        M.gus = M.dev<float>((size_t) (T_exp * 2 * d.expert_ffn), &M.info.scratch_bytes);
        M.as = M.dev<float>((size_t) (T_exp * d.expert_ffn), &M.info.scratch_bytes);
        M.ys = M.dev<float>((size_t) (T_exp * d.latent), &M.info.scratch_bytes);
        M.h_moe_dec = M.dev<float>((size_t) (16 * d.expert_ffn), &M.info.scratch_bytes);
        M.hmix = M.dev<float>(HC, &M.info.scratch_bytes);
        M.logits = M.dev<float>((size_t) d.vocab, &M.info.scratch_bytes);
        M.d_hist = M.dev<int32_t>((size_t) k::kPenaltyWindowCap, &M.info.scratch_bytes);
        M.d_sample_out = M.dev<int32_t>(1, &M.info.scratch_bytes);

        M.gemm.settle();
        if (!opt.dump.empty()) {
            std::ofstream meta(opt.dump + "/meta.txt");
            meta << "max_cells " << cells << "\nlayers " << nl << "\n";
        }

        // ---- 3-Tier Routed Expert Cache Sizing (hardware-independent: from GPU & host reports)
        const int64_t n_moe = std::max<int64_t>(0, nl - 1);
        M.info.total_experts = n_moe * d.experts;
        if (n_moe > 0) {
            size_t free_b = 0, total_b = 0;
            gpu::mem_info(&free_b, &total_b);
            const uint64_t max_piece = core::max_alloc_bytes();
            // Reserve headroom scaled to device size
            const uint64_t req_res = opt.vram_reserve_mib > 0 ? ((uint64_t) opt.vram_reserve_mib << 20) : 0;
            const uint64_t res = total_b > 0 ? std::min<uint64_t>(req_res, total_b / 8) : req_res;
            uint64_t vram_budget = free_b > res ? free_b - res : 0;
            if (opt.expert_vram_mib >= 0) vram_budget = std::min<uint64_t>(vram_budget, (uint64_t) opt.expert_vram_mib << 20);
            const int64_t want_vram = (int64_t) (vram_budget / M.ex_bytes);
            std::string cerr;
            M.vram_tier.init(want_vram, n_moe, d.experts, M.ex_bytes, max_piece, cerr);
            M.info.vram_slots = M.vram_tier.n_slots;
            M.info.vram_cache_bytes = (size_t) M.vram_tier.n_slots * M.ex_bytes;

            // Tier 2 DRAM cache: when all non-VRAM experts fit pinned in host RAM, allocate pinned zero-copy DRAM
            // slots; otherwise let the OS file page cache serve Tier 2 directly from the mmap'd shards (avoids
            // duplicating 80+ GiB into anonymous RAM, zero double-copy, zero swap pressure, and leaves ~100 GiB of
            // clean reclaimable page cache).  Explicit `--expert-ram-mib N` (>0) forces a dedicated DramCache;
            // `--expert-ram-mib 0` drops page cache after every read for pure SSD streaming measurements.
            const int64_t rem_experts = std::max<int64_t>(0, M.info.total_experts - M.info.vram_slots);
            uint64_t dram_budget = 0;
            core::detail::HostMemory hm{};
            const bool have_hm = core::detail::host_available_memory(hm);
            const uint64_t base_headroom = core::detail::ram_headroom(16ull << 30);
            const uint64_t headroom = have_hm ? std::max<uint64_t>(base_headroom, hm.available / 8) : base_headroom;
            if (opt.expert_ram_mib == 0) {
                dram_budget = 0;
            } else if (opt.expert_ram_mib > 0) {
                dram_budget = (uint64_t) opt.expert_ram_mib << 20;
            } else if (have_hm && hm.available > headroom) {
                dram_budget = hm.available - headroom;
            }
            const int64_t want_dram = std::min<int64_t>(rem_experts, (int64_t) (dram_budget / M.ex_bytes));
            const uint64_t dram_bytes = (uint64_t) want_dram * M.ex_bytes;
            const uint64_t ssd_rem = (uint64_t) std::max<int64_t>(0, rem_experts - want_dram) * M.ex_bytes;
            std::string pin_why;
            bool do_pin = false;
            if (want_dram > 0 && have_hm) {
                do_pin = core::detail::resident_pin_fits(dram_bytes, ssd_rem, headroom, hm.available, pin_why);
                if (const char* penv = strata::env_get("RESIDENT_PIN")) {
                    if (penv[0] == '1') do_pin = true;
                    else if (penv[0] == '0') do_pin = false;
                }
            }
            const bool alloc_dram = (do_pin || opt.expert_ram_mib > 0) && want_dram > 0;
            if (alloc_dram) {
                if (do_pin) gpu::pin_reserve_take();
                M.dram_tier.init(want_dram, n_moe, M.info.total_experts, M.ex_bytes, do_pin);
                if (do_pin) gpu::pin_reserve_release();
                M.info.dram_slots = M.dram_tier.n_slots;
                M.info.dram_pinned = M.dram_tier.pinned;
                M.info.dram_cache_bytes = (size_t) M.dram_tier.n_slots * M.ex_bytes;
            } else if (opt.expert_ram_mib < 0 && want_dram > 0) {
                // OS file page cache serves Tier 2 directly (no duplicate anonymous buffer)
                M.info.dram_slots = want_dram;
                M.info.dram_pinned = false;
                M.info.dram_cache_bytes = (size_t) want_dram * M.ex_bytes;
            }
        }

        const double gib = 1073741824.0;
        const char* dram_kind = M.dram_tier.n_slots > 0
                                    ? (M.info.dram_pinned ? "pinned" : "pageable")
                                    : (M.info.dram_slots > 0 ? "pagecache" : "off");
        std::fprintf(
            stderr,
            "xestrata (ernie5.5): mode=%s kv=%s ctx=%lld win=%d | resident=%.2f GiB kv=%.2f GiB scratch=%.2f GiB | "
            "experts: VRAM=%lld (%.2f GiB) DRAM=%lld (%.2f GiB %s) SSD=%lld / %lld\n",
            M.info.mode_label.c_str(), M.info.kv_label.c_str(), (long long) cells, (int) T,
            (double) M.info.resident_bytes / gib, (double) M.info.kv_bytes / gib, (double) M.info.scratch_bytes / gib,
            (long long) M.info.vram_slots, (double) M.info.vram_cache_bytes / gib, (long long) M.info.dram_slots,
            (double) M.info.dram_cache_bytes / gib, dram_kind,
            (long long) std::max<int64_t>(0, M.info.total_experts - M.info.vram_slots - M.info.dram_slots),
            (long long) M.info.total_experts);
        pos_ = 0;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        m_.reset();
        return false;
    }
}

bool Model::forward_dev(const int32_t* tokens, int T, int64_t pos, bool want_logits, std::string& err) {
    try {
        if (!m_) throw std::runtime_error("model not loaded");
        if (T < 1 || T > opt_.max_t || pos < 0 || pos + T > opt_.max_cells)
            throw std::runtime_error("window [" + std::to_string(pos) + ", " + std::to_string(pos + T) + ") outside " +
                                     std::to_string(opt_.max_cells));
        Impl& M = *m_;
        const lay::Dims& d = M.d;
        const int64_t N = d.hidden, cells = opt_.max_cells, K = 10;
        const bool dump = !opt_.dump.empty();
        gpu::Stream cs = M.cs;
        const bool is_decode = (T == 1 && pos > 0);
        StageProfile& sp = is_decode ? M.prof.decode : M.prof.prefill;
        const auto t_step0 = Clock::now();

        if (pos == 0)
            for (auto& L : M.layers) L.tail_len = 0;

        // Embedding lookup from host mmap -> pinned h_emb -> device M.x -> replicated into 4 mHC streams M.hs
        const uint16_t* emb = bits16(M.embed);
        for (int t = 0; t < T; ++t) {
            const int32_t id = tokens[t];
            if (id < 0 || id >= d.vocab) throw std::runtime_error("token id " + std::to_string(id) + " out of range");
            const uint16_t* row = emb + (int64_t) id * N;
            float* out = M.h_emb + (int64_t) t * N;
            for (int64_t j = 0; j < N; ++j) out[j] = bf16f(row[j]);
        }
        gpu::copy_async(M.x, M.h_emb, (size_t) (T * N) * 4, cs, "ernie5_5 embed");
        k::glm5_hc_init(M.x, M.hs, N, T, cs);

        // Upload positions, indexer step descriptors, and HCA compressed block positions once for the whole window
        int32_t* hp = M.h_small;
        int32_t* hs_in = hp + T;
        int32_t* hb = hs_in + (int64_t) T * k::kStepCount;
        for (int t = 0; t < T; ++t) {
            hp[t] = (int32_t) (pos + t);
            hs_in[t * k::kStepCount + k::kStepPos] = hp[t];
        }
        const int64_t win_c_first = pos / RATIO;
        const int64_t win_c_blocks = (pos % RATIO + T) / RATIO;
        for (int64_t b = 0; b < win_c_blocks; ++b) hb[b] = (int32_t) ((win_c_first + b) * RATIO);
        gpu::copy_async(M.d_pos, hp, (size_t) T * 4, cs);
        gpu::copy_async(M.d_steps_in, hs_in, (size_t) (T * k::kStepCount) * 4, cs);
        if (win_c_blocks > 0) gpu::copy_async(M.d_bpos, hb, (size_t) win_c_blocks * 4, cs);
        k::ernie5_5_idx_steps(M.d_steps_in, T, WINDOW, TOPK, M.d_steps, cs);

        const int nl = (int) M.layers.size();
        bool decode_h_ring_busy = false;
        for (int l = 0; l < nl; ++l) {
            Layer& L = M.layers[(size_t) l];
            auto hc_read = [&](int which, const float* norm_w) {
                const auto t0 = Clock::now();
                if (T == 1) k::f32_gemv_fp32_mmvf(M.hs, L.hc_fn[which], M.mixes, HC * N, MIX, cs);
                else if (T <= 8)
                    k::f32_gemv_fp32_mmvf_multi(M.hs, HC * N, L.hc_fn[which], M.mixes, MIX, HC * N, MIX, T, cs);
                else k::f32_gemm_rows(M.hs, HC * N, L.hc_fn[which], M.mixes, MIX, HC * N, MIX, T, cs);
                k::glm5_hc_pre(M.hs, M.mixes, L.hc_scale[which], L.hc_base[which], EPS, EPS, 20, M.y, M.post, M.comb,
                               N, T, cs, HC, 1.0f, k::HcRms::eps_outside_sqrt);
                M.rms(M.y, norm_w, M.x, N, T);
                if (M.profile) {
                    M.sync_for_prof();
                    sp.dense_ms += ms_since(t0);
                }
            };

            // ---- Attention (micro-batched in ATTN_MICRO chunks to keep attention scratch small)
            hc_read(0, L.attn_norm);
            for (int t0 = 0; t0 < T; t0 += M.attn_t) {
                const int Ta = std::min(M.attn_t, T - t0);
                const int64_t p0 = pos + t0;
                const float* x_sub = M.x + (int64_t) t0 * N;
                float* f_sub = M.f + (int64_t) t0 * N;
                const int32_t* d_pos_sub = M.d_pos + t0;
                const int32_t* d_steps_sub = M.d_steps + (int64_t) t0 * k::kStepCount;

                if (!L.dsa) {
                    const auto ta0 = Clock::now();
                    const int64_t H = d.heads, D = d.head_dim;
                    M.mv(L.q_down, x_sub, N, M.qr, d.q_lora, Ta);
                    M.rms(M.qr, L.q_norm, M.qr, d.q_lora, Ta);
                    M.mv(L.q_up, M.qr, d.q_lora, M.q, H * D, Ta);
                    k::ernie5_5_rope(M.q, d_pos_sub, M.inv_hca, Ta, (int) H, (int) D, ROT, k::Ernie5_5Rope::gptj_tail,
                                     false, M.ones, EPS, cs);
                    M.mv(L.kv, x_sub, N, M.chunk_crows, D, Ta);
                    M.rms(M.chunk_crows, L.kv_norm, M.chunk_crows, D, Ta);
                    M.mv(L.c_wkv, x_sub, N, M.chunk_ckv, D, Ta);
                    M.mv(L.c_wgate, x_sub, N, M.chunk_cscore, D, Ta);
                    k::ernie5_5_rope(M.chunk_crows, d_pos_sub, M.inv_hca, Ta, 1, (int) D, ROT,
                                     k::Ernie5_5Rope::gptj_tail, false, nullptr, EPS, cs);

                    // Ring compression into L.comp
                    const int tail_len = L.tail_len;
                    const int64_t n_blocks = (tail_len + Ta) / RATIO;
                    if (n_blocks > 0) {
                        const int64_t c_first = p0 / RATIO;
                        const int32_t* d_bpos_sub = M.d_bpos + (c_first - win_c_first);
                        k::ernie5_5_hca_compress_ring(L.tail_kv, L.tail_score, tail_len, M.chunk_ckv, M.chunk_cscore,
                                                      Ta, L.ape, L.c_norm, EPS, RATIO, D, M.chunk_comp, cs);
                        k::ernie5_5_rope(M.chunk_comp, d_bpos_sub, M.inv_hca, n_blocks, 1, (int) D, ROT,
                                         k::Ernie5_5Rope::gptj_tail, false, nullptr, EPS, cs);
                        const size_t rb = M.hca_row_bytes();
                        if (M.kv_mode == KvMode::f32) {
                            gpu::copy_async(static_cast<uint8_t*>(L.comp) + (size_t) c_first * rb, M.chunk_comp,
                                            (size_t) n_blocks * rb, cs);
                        } else if (M.kv_mode == KvMode::bf16) {
                            k::ernie5_5_f32_to_bf16(M.chunk_comp,
                                                    static_cast<uint16_t*>(L.comp) + c_first * D, n_blocks * D, cs);
                        } else {
                            k::ernie5_5_hca_quant_584(M.chunk_comp,
                                                      static_cast<uint8_t*>(L.comp) + (size_t) c_first * 584, n_blocks,
                                                      cs);
                        }
                    }
                    const int new_tail = (int) ((tail_len + Ta) % RATIO);
                    if (n_blocks > 0) {
                        if (new_tail > 0) {
                            const int64_t off = (Ta - new_tail) * D;
                            gpu::copy_async(L.tail_kv, M.chunk_ckv + off, (size_t) (new_tail * D) * 4, cs);
                            gpu::copy_async(L.tail_score, M.chunk_cscore + off, (size_t) (new_tail * D) * 4, cs);
                        }
                    } else {
                        gpu::copy_async(L.tail_kv + (int64_t) tail_len * D, M.chunk_ckv, (size_t) (Ta * D) * 4, cs);
                        gpu::copy_async(L.tail_score + (int64_t) tail_len * D, M.chunk_cscore, (size_t) (Ta * D) * 4,
                                        cs);
                    }
                    L.tail_len = new_tail;

                    // HCA attention over circular window ring + chunk rows + compressed rows
                    const float sc = 1.0f / std::sqrt((float) D);
                    if (M.kv_mode == KvMode::f32) {
                        k::ernie5_5_hca_attn_ring_f32(M.q, static_cast<const float*>(L.win_ring), M.chunk_crows,
                                                      static_cast<const float*>(L.comp), L.sink, p0, Ta, (int) H,
                                                      WINDOW, RATIO, sc, M.o, cs);
                        k::ernie5_5_hca_ring_update_bytes(M.chunk_crows, L.win_ring, p0, Ta, WINDOW, (size_t) D * 4, cs);
                    } else if (M.kv_mode == KvMode::bf16) {
                        auto* cr16 = static_cast<uint16_t*>(M.chunk_crows_p);
                        k::ernie5_5_f32_to_bf16(M.chunk_crows, cr16, (int64_t) Ta * D, cs);
                        k::ernie5_5_hca_attn_ring_bf16(M.q, static_cast<const uint16_t*>(L.win_ring), cr16,
                                                       static_cast<const uint16_t*>(L.comp), L.sink, p0, Ta, (int) H,
                                                       WINDOW, RATIO, sc, M.o, cs);
                        k::ernie5_5_hca_ring_update_bytes(cr16, L.win_ring, p0, Ta, WINDOW, (size_t) D * 2, cs);
                    } else {
                        auto* cr8 = static_cast<uint8_t*>(M.chunk_crows_p);
                        k::ernie5_5_hca_quant_584(M.chunk_crows, cr8, Ta, cs);
                        k::ernie5_5_hca_attn_ring_fp8(M.q, static_cast<const uint8_t*>(L.win_ring), cr8,
                                                      static_cast<const uint8_t*>(L.comp), L.sink, p0, Ta, (int) H,
                                                      WINDOW, RATIO, sc, M.o, cs);
                        k::ernie5_5_hca_ring_update_bytes(cr8, L.win_ring, p0, Ta, WINDOW, 584, cs);
                    }

                    k::ernie5_5_vha(L.vha, M.o, M.o2, Ta, (int) H, D, cs);
                    k::ernie5_5_rope(M.o2, d_pos_sub, M.inv_hca, Ta, (int) H, (int) D, ROT, k::Ernie5_5Rope::gptj_tail,
                                     true, nullptr, EPS, cs);
                    const int64_t G = d.o_groups, OL = d.o_lora, GW = H / G * D;
                    if (Ta <= 8 && L.wo_a.is_fp8() && !M.act_fp8) {
                        k::ernie5_5_fp8_grouped_gemv(M.o2, H * D, GW, L.wo_a.fp8, L.wo_a.scale, M.z, G * OL, OL, G, OL,
                                                     GW, Ta, cs);
                    } else {
                        for (int64_t g = 0; g < G; ++g)
                            M.mv(L.wo_a.rows(g * OL, OL), M.o2 + g * GW, H * D, M.z + g * OL, G * OL, Ta);
                    }
                    M.mv(L.gate, M.qr, d.q_lora, M.gt, G * OL, Ta);
                    k::ernie5_5_sigmoid_mul(M.z, M.gt, (int64_t) Ta * G * OL, cs);
                    M.mv(L.wo_b, M.z, G * OL, f_sub, N, Ta);
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.attn_ms += ms_since(ta0);
                    }
                } else {
                    // ---- DSA MLA layer (6 layers: 7, 14, 21, 28, 35, 42)
                    const auto ta0 = Clock::now();
                    const int64_t H = d.mla_heads, QK = d.nope + d.rope, LR = d.kv_lora, R = d.rope, VD = d.v_head;
                    const int64_t IH = d.idx_heads, ID = d.idx_dim;
                    M.mv(L.q_a, x_sub, N, M.qr, d.mla_q_lora, Ta);
                    M.rms(M.qr, L.q_a_norm, M.qr, d.mla_q_lora, Ta);
                    M.mv(L.kv_a, x_sub, N, M.kvl, LR + R, Ta);
                    gpu::copy2d_async(M.dsa_lat, (size_t) LR * 4, M.kvl, (size_t) (LR + R) * 4, (size_t) LR * 4,
                                      (size_t) Ta, cs);
                    gpu::copy2d_async(M.dsa_pe, (size_t) R * 4, M.kvl + LR, (size_t) (LR + R) * 4, (size_t) R * 4,
                                      (size_t) Ta, cs);
                    M.rms(M.dsa_lat, L.kv_a_norm, M.dsa_lat, LR, Ta);
                    k::ernie5_5_rope(M.dsa_pe, d_pos_sub, M.inv_dsa, Ta, 1, (int) R, ROT, k::Ernie5_5Rope::gptj_tail,
                                     false, nullptr, EPS, cs);
                    if (M.kv_mode == KvMode::f32) {
                        gpu::copy_async(L.latent_f32 + p0 * LR, M.dsa_lat, (size_t) (Ta * LR) * 4, cs);
                        gpu::copy_async(L.k_pe_f32 + p0 * R, M.dsa_pe, (size_t) (Ta * R) * 4, cs);
                    } else if (M.kv_mode == KvMode::bf16) {
                        k::ernie5_5_dsa_kv_store_bf16(M.dsa_lat, M.dsa_pe, L.latent_bf16, L.k_pe_bf16, p0, Ta, cs);
                    } else {
                        k::ernie5_5_dsa_kv_store_fp8(M.dsa_lat, M.dsa_pe, L.kv_fp8, p0, Ta, cs);
                    }

                    M.mv(L.q_b, M.qr, d.mla_q_lora, M.q, H * QK, Ta);
                    k::ernie5_5_rope(M.q, d_pos_sub, M.inv_dsa, Ta, (int) H, (int) QK, ROT, k::Ernie5_5Rope::gptj_tail,
                                     false, nullptr, EPS, cs);
                    gpu::copy2d_async(M.qpe, (size_t) R * 4, M.q + d.nope, (size_t) QK * 4, (size_t) R * 4,
                                      (size_t) (Ta * H), cs);
                    if (Ta <= 8) {
                        k::ernie5_5_bf16_batched_gemv(M.q, H * QK, QK, L.uk_t.bf16, M.qlat, H * LR, LR, H, LR, d.nope,
                                                      Ta, cs);
                    } else {
                        // Batched transpose -> prefill::Gemm per head -> transpose back
                        gpu::copy2d_async(M.tr_a, (size_t) d.nope * 4, M.q, (size_t) QK * 4, (size_t) d.nope * 4,
                                          (size_t) (Ta * H), cs);
                        k::ernie5_5_transpose_01(M.tr_a, M.tr_b, Ta, H, d.nope, cs);
                        k::ernie5_5_f32_to_bf16(M.tr_b, M.x_bf16, (int64_t) Ta * H * d.nope, cs);
                        for (int64_t h = 0; h < H; ++h)
                            M.gemm.bf16(M.x_bf16 + h * Ta * d.nope, L.uk_t.bf16 + h * LR * d.nope,
                                        M.tr_a + h * Ta * LR, Ta, LR, d.nope, LR);
                        k::ernie5_5_transpose_01(M.tr_a, M.qlat, H, Ta, LR, cs);
                    }
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.attn_ms += ms_since(ta0);
                    }

                    // ---- 6-layer DSA Indexer (separately profiled for Gate G0 `f`)
                    const auto ti0 = Clock::now();
                    M.mv(L.idx_q, M.qr, d.mla_q_lora, M.iq, IH * ID, Ta);
                    k::ernie5_5_rope(M.iq, d_pos_sub, M.inv_dsa, Ta, (int) IH, (int) ID, ROT, k::Ernie5_5Rope::neox_head,
                                     false, nullptr, EPS, cs);
                    M.mv(L.idx_k, x_sub, N, M.ik, ID, Ta);
                    k::ernie5_5_idx_keys_rows(M.ik, L.idx_ln_w, L.idx_ln_b, EPS, M.inv_dsa, ROT, d_pos_sub, Ta,
                                              M.ik_rot, cs);
                    M.mv(L.idx_w, x_sub, N, M.iw, IH, Ta);
                    const float norm_sc = 1.0f / std::sqrt((float) (ID * IH));
                    if (M.kv_mode == KvMode::fp8 || M.fp8_quant) {
                        k::hadamard_rows(M.iq, M.iq, (int64_t) Ta * IH, ID, 128, nullptr, cs);
                        k::hadamard_rows(M.ik_rot, M.ik_rot, Ta, ID, 128, nullptr, cs);
                    }
                    if (M.kv_mode == KvMode::fp8) {
                        k::ernie5_5_idx_keys_store_fp8(M.ik_rot, d_pos_sub, Ta, L.idx_keys_fp8, cs);
                        k::ernie5_5_idx_q_quant_fp8(M.iq, M.iw, (int) IH, Ta, norm_sc, M.iq_fp8, M.iw_sc, cs);
                    } else if (M.kv_mode == KvMode::bf16) {
                        k::ernie5_5_idx_keys_store_bf16(M.ik_rot, d_pos_sub, Ta, L.idx_keys_bf16, cs);
                        k::ernie5_5_f32_to_bf16(M.iq, M.iq_bf16, (int64_t) Ta * IH * ID, cs);
                        k::scale_inplace(M.iw, (int64_t) Ta * IH, norm_sc, cs);
                    } else {
                        gpu::copy_async(L.idx_keys_f32 + p0 * ID, M.ik_rot, (size_t) (Ta * ID) * 4, cs);
                        k::scale_inplace(M.iw, (int64_t) Ta * IH, norm_sc, cs);
                    }

                    M.sync_for_prof();
                    const auto tscan0 = Clock::now();
                    // Score & top-2048 in IDX_SLICE sub-batches so M.scores stays <= 16 MiB at 262K.
                    // Reuse shared prefill::Gemm::bf16 (XMX / tensor cores / WMMA) for exact FP8 & BF16 Q @ K^T
                    // (finite E4M3 converts losslessly to BF16), falling back to glm5_idx_scores for F32 KV.
                    const int64_t sc_stride = dump ? cells : std::max<int64_t>(1, std::min<int64_t>(cells, p0 + Ta));
                    for (int s0 = 0; s0 < Ta; s0 += M.idx_t) {
                        const int ns = std::min(M.idx_t, Ta - s0);
                        const int32_t* st_sub = d_steps_sub + (int64_t) s0 * k::kStepCount;
                        const int64_t max_bid = std::max<int64_t>(0, p0 + s0 + ns - WINDOW);
                        if (M.kv_mode == KvMode::fp8 || M.kv_mode == KvMode::bf16) {
                            if (max_bid > 0) {
                                const int64_t q_rows = (int64_t) ns * IH;
                                const uint16_t* q_b = nullptr;
                                const float* w_use = nullptr;
                                if (M.kv_mode == KvMode::fp8) {
                                    k::ernie5_5_e4m3_to_bf16(M.iq_fp8 + (int64_t) s0 * IH * ID, M.iq_bf16, q_rows * ID,
                                                             cs);
                                    q_b = M.iq_bf16;
                                    w_use = M.iw_sc + (int64_t) s0 * IH;
                                } else {
                                    q_b = M.iq_bf16 + (int64_t) s0 * IH * ID;
                                    w_use = M.iw + (int64_t) s0 * IH;
                                }
                                int64_t k_blk = std::min<int64_t>(std::min<int64_t>(M.x_pack_elems, 4ll << 20) / q_rows,
                                                                  M.w_bf16_elems / ID);
                                if (M.kv_mode == KvMode::fp8) {
                                    const int64_t tr_cap = (int64_t) M.attn_t * d.mla_heads * d.kv_lora;
                                    k_blk = std::min<int64_t>(k_blk, tr_cap);
                                }
                                k_blk = std::max<int64_t>(128, k_blk & ~127ll);
                                for (int64_t k0 = 0; k0 < max_bid; k0 += k_blk) {
                                    const int64_t nk = std::min<int64_t>(k_blk, max_bid - k0);
                                    const uint16_t* k_b = nullptr;
                                    const float* k_sc = nullptr;
                                    if (M.kv_mode == KvMode::fp8) {
                                        k::ernie5_5_idx_keys_dequant_fp8(L.idx_keys_fp8, k0, nk, M.w_bf16, M.tr_a, cs);
                                        k_b = M.w_bf16;
                                        k_sc = M.tr_a;
                                    } else {
                                        k_b = L.idx_keys_bf16 + k0 * ID;
                                    }
                                    M.gemm.bf16(q_b, k_b, M.x_pack, q_rows, nk, ID, nk);
                                    k::ernie5_5_idx_reduce_relu(M.x_pack, w_use, k_sc, st_sub, ns, (int) IH, nk, k0,
                                                                sc_stride, M.scores, cs);
                                }
                            }
                        } else {
                            k::glm5_idx_scores(L.idx_keys_f32, M.iq + (int64_t) s0 * IH * ID, M.iw + (int64_t) s0 * IH,
                                               (int) IH, st_sub, ns, sc_stride, M.scores, cs);
                        }
                        k::ernie5_5_topk(M.scores, st_sub, ns, sc_stride, TOPK, M.d_topk + (int64_t) s0 * TOPK, cs);
                        if (dump) {
                            std::vector<float> sc((size_t) (ns * sc_stride));
                            std::vector<int32_t> sel((size_t) (ns * TOPK));
                            M.download(sc.data(), M.scores, sc.size() * 4);
                            M.download(sel.data(), M.d_topk + (int64_t) s0 * TOPK, sel.size() * 4);
                            for (int t = 0; t < ns; ++t)
                                for (int64_t j = std::max<int64_t>(p0 + s0 + t + 1 - WINDOW, 0); j < sc_stride; ++j)
                                    sc[(size_t) (t * sc_stride + j)] = std::numeric_limits<float>::quiet_NaN();
                            append(opt_.dump + "/idx" + std::to_string(l) + ".f32", sc.data(), sc.size() * 4);
                            append(opt_.dump + "/sel" + std::to_string(l) + ".i32", sel.data(), sel.size() * 4);
                        }
                    }
                    k::ernie5_5_dsa_ids(M.d_topk, TOPK, d_pos_sub, TOPK, WINDOW, Ta, TOPK + WINDOW, M.d_ids, cs);
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.idx_scan_ms += ms_since(tscan0);
                        sp.idx_total_ms += ms_since(ti0);
                    }

                    // ---- MLA Attention & output projection
                    const auto ta1 = Clock::now();
                    const float mla_sc = 1.0f / std::sqrt((float) QK);
                    if (M.kv_mode == KvMode::f32) {
                        k::ernie5_5_mla_attn(M.qlat, M.qpe, L.latent_f32, L.k_pe_f32, M.d_ids, TOPK + WINDOW, L.sink,
                                             (int) H, mla_sc, Ta, M.o, cs);
                    } else if (M.kv_mode == KvMode::bf16) {
                        k::ernie5_5_mla_attn_bf16(M.qlat, M.qpe, L.latent_bf16, L.k_pe_bf16, M.d_ids, TOPK + WINDOW,
                                                  L.sink, (int) H, mla_sc, Ta, M.o, cs);
                    } else {
                        k::ernie5_5_mla_attn_fp8(M.qlat, M.qpe, L.kv_fp8, M.d_ids, TOPK + WINDOW, L.sink, (int) H,
                                                 mla_sc, Ta, M.o, cs);
                    }
                    if (Ta <= 8) {
                        k::ernie5_5_bf16_batched_gemv(M.o, H * LR, LR, L.uv.bf16, M.o2, H * VD, VD, H, VD, LR, Ta, cs);
                    } else {
                        k::ernie5_5_transpose_01(M.o, M.tr_a, Ta, H, LR, cs);
                        k::ernie5_5_f32_to_bf16(M.tr_a, M.x_bf16, (int64_t) Ta * H * LR, cs);
                        for (int64_t h = 0; h < H; ++h)
                            M.gemm.bf16(M.x_bf16 + h * Ta * LR, L.uv.bf16 + h * VD * LR, M.tr_b + h * Ta * VD, Ta, VD,
                                        LR, VD);
                        k::ernie5_5_transpose_01(M.tr_b, M.o2, H, Ta, VD, cs);
                    }
                    k::ernie5_5_vha(L.vha, M.o2, M.o, Ta, (int) H, VD, cs);
                    M.mv(L.gate, M.qr, d.mla_q_lora, M.gt, H * VD, Ta);
                    k::ernie5_5_sigmoid_mul(M.o, M.gt, (int64_t) Ta * H * VD, cs);
                    M.mv(L.wo_b, M.o, H * VD, f_sub, N, Ta);
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.attn_ms += ms_since(ta1);
                    }
                }
            }
            {
                const auto th0 = Clock::now();
                k::glm5_hc_post(M.f, M.hs, M.post, M.comb, M.hs, N, T, cs);
                if (M.profile) {
                    M.sync_for_prof();
                    sp.dense_ms += ms_since(th0);
                }
            }

            // ---- FFN (Layer 0 dense; Layers 1..42 shared + 3-tier routed MoE)
            hc_read(1, L.ffn_norm);
            auto glu = [&](const Lin& g, const Lin& u, const Lin& dn, const float* in, float* out) {
                const int64_t W = g.n_out;
                for (int64_t t0 = 0; t0 < T; t0 += GLU_MICRO) {
                    const int64_t nt = std::min<int64_t>(GLU_MICRO, T - t0);
                    M.mv(g, in + t0 * N, N, M.gu, 2 * W, nt);
                    M.mv(u, in + t0 * N, N, M.gu + W, 2 * W, nt);
                    k::ernie5_5_situ_glu(M.gu, M.act, W, nt, 4.0f, 25.0f, cs);
                    M.mv(dn, M.act, W, out + t0 * N, N, nt);
                }
            };
            if (l == 0) {
                const auto td0 = Clock::now();
                glu(L.f_gate, L.f_up, L.f_down, M.x, M.f);
                if (M.profile) {
                    M.sync_for_prof();
                    sp.dense_ms += ms_since(td0);
                }
            } else {
                const int64_t ml = l - 1, E = d.experts, LT = d.latent, IF = d.expert_ffn;
                if (T == 1) {
                    // ---- Fast Decode MoE: launch router FIRST -> async copy of 80B route -> enqueue shared + fc1 on
                    // `cs` -> host waits only on `ev_route` and launches parallel HostPool + copy_s H2D overlapped
                    // with shared FFN, fc1, and VRAM-hit grouped MXFP4 compute!
                    const auto tm0 = Clock::now();
                    M.mv(L.router, M.x, N, M.rlog, 2 * E, 1);
                    k::ernie5_5_router(M.rlog, L.r_bias, L.r_scale, 1, (int) E, (int) K, M.d_rid, M.rw, cs);
                    if (!gpu::copy_async(M.h_route_id, M.d_rid, (size_t) K * 4, cs, "ernie5_5 rid") ||
                        !gpu::copy_async(M.h_route_w, M.rw, (size_t) K * 4, cs, "ernie5_5 rw") ||
                        !gpu::event_record(M.ev_route, cs))
                        throw std::runtime_error(std::string("route copy: ") + gpu::last_error());

                    glu(L.f_gate, L.f_up, L.f_down, M.x, M.shared);
                    M.mv(L.fc1, M.x, N, M.lat, LT, 1);
                    const float* x_lat_in = M.lat;
                    if (M.act_fp8) {
                        k::ernie5_5_fp8_act_quant_f32(M.lat, M.x_pack, 1, LT, cs);
                        x_lat_in = M.x_pack;
                    }
                    if (!gpu::event_sync(M.ev_route))
                        throw std::runtime_error(std::string("route sync: ") + gpu::last_error());

                    M.h_rid.resize((size_t) K);
                    M.h_rw.resize((size_t) K);
                    std::memcpy(M.h_rid.data(), M.h_route_id, (size_t) K * 4);
                    std::memcpy(M.h_rw.data(), M.h_route_w, (size_t) K * 4);

                    uint64_t hit_ptrs[16] = {}, miss_ptrs[16] = {};
                    float hit_w[16] = {}, miss_w[16] = {};
                    int32_t pinned_exps[16] = {};
                    int n_hits = 0, n_misses = 0;
                    int32_t miss_e[16] = {};
                    for (int j = 0; j < K; ++j) {
                        const int32_t e = M.h_rid[(size_t) j];
                        if (e < 0 || e >= E) throw std::runtime_error("router: expert " + std::to_string(e));
                        pinned_exps[j] = e;
                        const int32_t vs = M.vram_tier.lookup(ml, e);
                        if (vs >= 0) {
                            hit_ptrs[n_hits] = (uint64_t) reinterpret_cast<uintptr_t>(M.vram_tier.ptr(vs));
                            hit_w[n_hits] = M.h_rw[(size_t) j];
                            ++n_hits;
                            ++sp.vram_hits;
                        } else {
                            miss_e[n_misses] = e;
                            miss_w[n_misses] = M.h_rw[(size_t) j];
                            ++n_misses;
                        }
                    }

                    // Launch VRAM hits immediately on `cs` so they overlap with parallel DRAM/SSD + PCIe copy!
                    if (n_hits > 0) {
                        k::ernie5_5_mxfp4_moe_decode(x_lat_in, hit_ptrs, hit_w, n_hits, IF, LT, M.ex_cb, M.ex_sb, 4.0f,
                                                     25.0f, M.h_moe_dec, M.r, false, cs, M.act_fp8);
                    }

                    if (n_misses > 0) {
                        const auto tio0 = Clock::now();
                        bool miss_in_pc[16] = {};
                        for (int i = 0; i < n_misses; ++i) {
                            const int32_t key = (int32_t) (ml * E + miss_e[i]);
                            const auto& X = L.experts[(size_t) miss_e[i]];
                            if (!M.dram_tier.lookup_ptr(key)) {
                                if (!M.drop_os_cache && M.dram_tier.n_slots == 0 && expert_in_page_cache(X)) {
                                    miss_in_pc[i] = true;
                                } else {
                                    prefetch_expert_ssd(X, *M.st);
                                }
                            }
                        }
                        if (decode_h_ring_busy && !gpu::event_sync(M.ev_decode_miss))
                            throw std::runtime_error("decode miss sync");
                        int batch_start = 0;
                        float batch_w[16] = {};
                        while (batch_start < n_misses) {
                            int batch_n = 0;
                            int ring_used = 0;
                            uint8_t* dst_devs[Impl::RING] = {};
                            int32_t b_exps[Impl::RING] = {};
                            int32_t b_vs[Impl::RING] = {};
                            bool b_pc[Impl::RING] = {};
                            for (int i = batch_start; i < n_misses && batch_n < Impl::RING; ++i) {
                                const int32_t e = miss_e[i];
                                int32_t vs = M.vram_tier.admit_lru(ml, e, pinned_exps, (int) K);
                                uint8_t* dst_dev = nullptr;
                                if (vs >= 0) {
                                    dst_dev = M.vram_tier.ptr(vs);
                                } else {
                                    if (ring_used >= Impl::D_RING) break;
                                    dst_dev = M.d_ring[ring_used++];
                                }
                                dst_devs[batch_n] = dst_dev;
                                b_exps[batch_n] = e;
                                b_vs[batch_n] = vs;
                                b_pc[batch_n] = miss_in_pc[i];
                                miss_ptrs[batch_n] = (uint64_t) reinterpret_cast<uintptr_t>(dst_dev);
                                batch_w[batch_n] = miss_w[i];
                                ++batch_n;
                            }

                            const uint8_t* src_pins[Impl::RING] = {};
                            std::atomic<int> ready[Impl::RING];
                            for (int i = 0; i < batch_n; ++i) ready[i].store(0, std::memory_order_relaxed);
                            std::atomic<int> next_i{0};
                            std::atomic<int64_t> loc_dram{0}, loc_ssd{0};
                            std::mutex d_mu;
                            std::condition_variable d_cv;
                            std::exception_ptr d_err;

                            auto fill_one = [&](int bi) {
                                const int32_t e = b_exps[bi];
                                const int32_t key = (int32_t) (ml * E + e);
                                const uint8_t* sp_ptr = nullptr;
                                if (M.dram_tier.pinned) {
                                    sp_ptr = M.dram_tier.lookup_ptr(key);
                                    if (sp_ptr) loc_dram.fetch_add(1, std::memory_order_relaxed);
                                }
                                if (!sp_ptr) {
                                    if (M.dram_tier.lookup_copy(key, M.h_ring[bi])) {
                                        loc_dram.fetch_add(1, std::memory_order_relaxed);
                                    } else {
                                        int32_t dslot = -1;
                                        uint8_t* dptr = (b_vs[bi] < 0)
                                                            ? M.dram_tier.reserve_slot(key, ml, true, dslot)
                                                            : nullptr;
                                        if (dptr) {
                                            copy_expert_ssd(L.experts[(size_t) e], dptr, M.ex_cb, M.ex_sb, *M.st,
                                                            M.drop_os_cache);
                                            std::memcpy(M.h_ring[bi], dptr, M.ex_bytes);
                                            M.dram_tier.commit_slot(dslot, key);
                                        } else {
                                            copy_expert_ssd(L.experts[(size_t) e], M.h_ring[bi], M.ex_cb, M.ex_sb,
                                                            *M.st, M.drop_os_cache);
                                        }
                                        if (b_pc[bi]) loc_dram.fetch_add(1, std::memory_order_relaxed);
                                        else loc_ssd.fetch_add(1, std::memory_order_relaxed);
                                    }
                                    sp_ptr = M.h_ring[bi];
                                }
                                src_pins[bi] = sp_ptr;
                                ready[bi].store(1, std::memory_order_release);
                                std::lock_guard<std::mutex> lk(d_mu);
                                d_cv.notify_one();
                            };

                            const bool use_pool = batch_n >= 2;
                            if (use_pool) {
                                M.pool.launch([&] {
                                    try {
                                        for (;;) {
                                            const int bi = next_i.fetch_add(1, std::memory_order_relaxed);
                                            if (bi >= batch_n) break;
                                            fill_one(bi);
                                        }
                                    } catch (...) {
                                        std::lock_guard<std::mutex> lk(d_mu);
                                        if (!d_err) d_err = std::current_exception();
                                        d_cv.notify_all();
                                    }
                                });
                            }
                            struct PoolWait {
                                HostPool& p;
                                bool on;
                                ~PoolWait() {
                                    if (on) p.wait();
                                }
                            } pwait{M.pool, use_pool};

                            for (int bi = 0; bi < batch_n; ++bi) {
                                if (use_pool) {
                                    if (ready[bi].load(std::memory_order_acquire) == 0) {
                                        std::unique_lock<std::mutex> lk(d_mu);
                                        d_cv.wait(lk, [&] {
                                            return ready[bi].load(std::memory_order_acquire) != 0 || d_err != nullptr;
                                        });
                                        if (d_err) std::rethrow_exception(d_err);
                                    }
                                } else {
                                    fill_one(bi);
                                }
                                if (!gpu::copy_async(dst_devs[bi], src_pins[bi], M.ex_bytes, M.copy_s,
                                                     "ernie5_5 expert"))
                                    throw std::runtime_error(std::string("expert copy: ") + gpu::last_error());
                            }
                            if (use_pool) {
                                M.pool.wait();
                                pwait.on = false;
                                if (d_err) std::rethrow_exception(d_err);
                            }
                            sp.dram_hits += loc_dram.load(std::memory_order_relaxed);
                            sp.ssd_misses += loc_ssd.load(std::memory_order_relaxed);

                            if (!gpu::event_record(M.ev_decode_miss, M.copy_s) ||
                                !gpu::stream_wait_event(cs, M.ev_decode_miss))
                                throw std::runtime_error(std::string("expert sync: ") + gpu::last_error());
                            if (M.profile) {
                                gpu::event_sync(M.ev_decode_miss);
                                sp.moe_io_ms += ms_since(tio0);
                            }
                            k::ernie5_5_mxfp4_moe_decode(x_lat_in, miss_ptrs, batch_w, batch_n, IF, LT, M.ex_cb,
                                                         M.ex_sb, 4.0f, 25.0f, M.h_moe_dec, M.r,
                                                         (n_hits > 0 || batch_start > 0), cs, M.act_fp8);
                            if (ring_used > 0 && !gpu::stream_sync(cs)) throw std::runtime_error("ring sync");
                            if (batch_start + batch_n < n_misses && !gpu::event_sync(M.ev_decode_miss))
                                throw std::runtime_error("decode miss sync");
                            batch_start += batch_n;
                        }
                        decode_h_ring_busy = !M.profile;
                    }

                    M.rms(M.r, L.latent_norm, M.r, LT, 1);
                    M.mv(L.fc2, M.r, LT, M.f, N, 1);
                    k::add_inplace(M.f, M.shared, N, cs);
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.moe_ms += ms_since(tm0);
                    }
                } else {
                    const auto td0 = Clock::now();
                    glu(L.f_gate, L.f_up, L.f_down, M.x, M.shared);
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.dense_ms += ms_since(td0);
                    }

                    const auto tm0 = Clock::now();
                    M.mv(L.router, M.x, N, M.rlog, 2 * E, T);
                    k::ernie5_5_router(M.rlog, L.r_bias, L.r_scale, T, (int) E, (int) K, M.d_rid, M.rw, cs);
                    M.mv(L.fc1, M.x, N, M.lat, LT, T);

                    M.h_rid.resize((size_t) (T * K));
                    M.h_rw.resize((size_t) (T * K));
                    M.download(M.h_rid.data(), M.d_rid, M.h_rid.size() * 4);
                    M.download(M.h_rw.data(), M.rw, M.h_rw.size() * 4);

                    // ---- Fast Grouped Prefill MoE: VRAM hits first, then DRAM hits + shard-sorted SSD misses with
                    // persistent multi-threaded HostPool + async copy_s + shared prefill::Gemm!
                    gpu::memset_async(M.r, 0, (size_t) (T * LT) * 4, cs);
                    std::vector<int32_t> count((size_t) E + 1, 0);
                    for (int32_t e : M.h_rid) {
                        if (e < 0 || e >= E) throw std::runtime_error("router: expert " + std::to_string(e));
                        ++count[(size_t) e + 1];
                    }
                    for (int64_t e = 0; e < E; ++e) count[(size_t) e + 1] += count[(size_t) e];
                    std::vector<int32_t> fill(count.begin(), count.end() - 1);
                    for (int64_t i = 0; i < T * K; ++i) {
                        const int32_t p = fill[(size_t) M.h_rid[(size_t) i]]++;
                        M.h_grp_tok[p] = (int32_t) (i / K);
                        M.h_grp_w[p] = M.h_rw[(size_t) i];
                    }
                    gpu::copy_async(M.d_rows, M.h_grp_tok, (size_t) (T * K) * 4, cs);
                    gpu::copy_async(M.d_tok_w, M.h_grp_w, (size_t) (T * K) * 4, cs);

                    struct Active {
                        int64_t e, p0, m;
                        int32_t vram_slot;
                        bool in_dram;
                        uint8_t* dram_ptr;
                        size_t shard;
                        uint64_t off;
                    };
                    std::vector<Active> hits, misses;
                    hits.reserve((size_t) E);
                    misses.reserve((size_t) E);
                    for (int64_t e = 0; e < E; ++e) {
                        const int64_t p0 = count[(size_t) e], m = count[(size_t) e + 1] - p0;
                        if (m == 0) continue;
                        const int32_t vs = M.vram_tier.lookup(ml, e);
                        if (vs >= 0) {
                            hits.push_back({e, p0, m, vs, false, nullptr, 0, 0});
                            ++sp.vram_hits;
                        } else {
                            const int32_t key = (int32_t) (ml * E + e);
                            uint8_t* dp = M.dram_tier.lookup_ptr(key);
                            const auto& X = L.experts[(size_t) e];
                            const bool in_ram =
                                (dp != nullptr) ||
                                (!M.drop_os_cache && M.dram_tier.n_slots == 0 && expert_in_page_cache(X));
                            misses.push_back({e, p0, m, -1, in_ram, dp, X.shard_index, X.file_offset});
                        }
                    }

                    // Warm-populate any EMPTY Tier 1 VRAM slots in layer `ml` with the highest-frequency miss experts!
                    const int64_t free_v = M.vram_tier.free_in_layer(ml);
                    if (free_v > 0 && !misses.empty()) {
                        std::vector<size_t> order(misses.size());
                        std::iota(order.begin(), order.end(), 0);
                        const size_t take = std::min<size_t>((size_t) free_v, order.size());
                        std::partial_sort(order.begin(), order.begin() + (std::ptrdiff_t) take, order.end(),
                                          [&](size_t a, size_t b) { return misses[a].m > misses[b].m; });
                        for (size_t i = 0; i < take; ++i) {
                            auto& item = misses[order[i]];
                            item.vram_slot = M.vram_tier.claim_empty(ml, item.e);
                        }
                    }

                    // Order misses: DRAM hits first, then SSD misses sorted by (shard_index, file_offset)
                    std::sort(misses.begin(), misses.end(), [](const Active& a, const Active& b) {
                        if (a.in_dram != b.in_dram) return a.in_dram > b.in_dram;
                        if (!a.in_dram) {
                            if (a.shard != b.shard) return a.shard < b.shard;
                            return a.off < b.off;
                        }
                        return a.e < b.e;
                    });

                    // Multi-threaded persistent HostPool fills RING=10 host slots ahead (SSD -> cached DRAM -> h_ring)
                    std::mutex pf_mu;
                    std::condition_variable pf_cv;
                    std::atomic<size_t> next_claim{0};
                    size_t consumed_h = 0;
                    int64_t slot_ready[Impl::RING];
                    for (int s = 0; s < Impl::RING; ++s) slot_ready[s] = -1;
                    bool abort_pf = false;
                    std::exception_ptr pf_err;
                    std::atomic<int64_t> local_dram_hits{0}, local_ssd_misses{0};
                    const bool zero_copy_dram =
                        M.dram_tier.pinned && (M.dram_tier.n_slots >= M.info.total_experts - M.info.vram_slots);
                    const bool use_pool = misses.size() >= 2;

                    auto fill_host_slot = [&](size_t idx) {
                        const Active& it = misses[idx];
                        const int slot = (int) (idx % Impl::RING);
                        const int32_t key = (int32_t) (ml * E + it.e);
                        if (idx + 8 < misses.size() && !misses[idx + 8].in_dram)
                            prefetch_expert_ssd(L.experts[(size_t) misses[idx + 8].e], *M.st);
                        if (it.in_dram && zero_copy_dram) {
                            local_dram_hits.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        if (M.dram_tier.lookup_copy(key, M.h_ring[slot])) {
                            local_dram_hits.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            int32_t dslot = -1;
                            uint8_t* dptr = (it.vram_slot < 0)
                                                ? M.dram_tier.reserve_slot(key, ml, false, dslot)
                                                : nullptr;
                            if (dptr) {
                                copy_expert_ssd(L.experts[(size_t) it.e], dptr, M.ex_cb, M.ex_sb, *M.st,
                                                M.drop_os_cache);
                                std::memcpy(M.h_ring[slot], dptr, M.ex_bytes);
                                M.dram_tier.commit_slot(dslot, key);
                            } else {
                                copy_expert_ssd(L.experts[(size_t) it.e], M.h_ring[slot], M.ex_cb, M.ex_sb, *M.st,
                                                M.drop_os_cache);
                            }
                            if (it.in_dram) local_dram_hits.fetch_add(1, std::memory_order_relaxed);
                            else local_ssd_misses.fetch_add(1, std::memory_order_relaxed);
                        }
                    };
                    for (size_t kpf = 0; kpf < std::min<size_t>(8, misses.size()); ++kpf) {
                        if (!misses[kpf].in_dram) prefetch_expert_ssd(L.experts[(size_t) misses[kpf].e], *M.st);
                    }
                    if (use_pool) {
                        M.pool.launch([&] {
                            try {
                                for (;;) {
                                    const size_t idx = next_claim.fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= misses.size()) break;
                                    {
                                        std::unique_lock<std::mutex> lk(pf_mu);
                                        pf_cv.wait(lk, [&] { return abort_pf || (idx - consumed_h) < Impl::RING; });
                                        if (abort_pf) return;
                                    }
                                    fill_host_slot(idx);
                                    {
                                        std::lock_guard<std::mutex> lk(pf_mu);
                                        slot_ready[idx % Impl::RING] = (int64_t) idx;
                                    }
                                    pf_cv.notify_all();
                                }
                            } catch (...) {
                                std::lock_guard<std::mutex> lk(pf_mu);
                                if (!pf_err) pf_err = std::current_exception();
                                abort_pf = true;
                                pf_cv.notify_all();
                            }
                        });
                    }
                    struct PoolGuard {
                        HostPool& p;
                        std::mutex& mu;
                        std::condition_variable& cv;
                        bool& abort;
                        bool on;
                        ~PoolGuard() {
                            if (!on) return;
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                abort = true;
                            }
                            cv.notify_all();
                            p.wait();
                        }
                    } pguard{M.pool, pf_mu, pf_cv, abort_pf, use_pool};

                    // 1) Compute all VRAM hits immediately while HostPool fills h_ring[0..RING-1]
                    for (const Active& it : hits) {
                        M.compute_expert_prefill(M.vram_tier.ptr(it.vram_slot), M.d_rows + it.p0, M.d_tok_w + it.p0,
                                                 it.m);
                    }

                    // 2) Stream misses through copy_s -> d_ring (or empty VRAM slot) -> cs
                    bool d_ring_busy[Impl::D_RING] = {};
                    bool copy_pending[Impl::RING] = {};
                    for (size_t idx = 0; idx < misses.size(); ++idx) {
                        const auto tw0 = Clock::now();
                        const int hslot = (int) (idx % Impl::RING);
                        const int dslot = (int) (idx % Impl::D_RING);
                        if (use_pool) {
                            std::unique_lock<std::mutex> lk(pf_mu);
                            pf_cv.wait(lk, [&] { return slot_ready[hslot] == (int64_t) idx || abort_pf; });
                            if (pf_err) std::rethrow_exception(pf_err);
                        } else {
                            fill_host_slot(idx);
                        }
                        const Active& it = misses[idx];
                        const uint8_t* src_pin = (it.in_dram && zero_copy_dram) ? it.dram_ptr : M.h_ring[hslot];
                        uint8_t* dst_dev = (it.vram_slot >= 0) ? M.vram_tier.ptr(it.vram_slot) : M.d_ring[dslot];
                        if (it.vram_slot < 0 && d_ring_busy[dslot]) {
                            if (!gpu::stream_wait_event(M.copy_s, M.ev_comp[dslot]))
                                throw std::runtime_error(std::string("copy wait comp: ") + gpu::last_error());
                        }
                        if (!gpu::copy_async(dst_dev, src_pin, M.ex_bytes, M.copy_s, "ernie5_5 expert") ||
                            !gpu::event_record(M.ev_copy[hslot], M.copy_s))
                            throw std::runtime_error(std::string("expert copy: ") + gpu::last_error());
                        copy_pending[hslot] = true;
                        if (!gpu::stream_wait_event(cs, M.ev_copy[hslot]))
                            throw std::runtime_error(std::string("comp wait copy: ") + gpu::last_error());
                        if (M.profile) {
                            gpu::event_sync(M.ev_copy[hslot]);
                            sp.moe_io_ms += ms_since(tw0);
                        }
                        M.compute_expert_prefill(dst_dev, M.d_rows + it.p0, M.d_tok_w + it.p0, it.m);
                        if (it.vram_slot < 0) {
                            if (!gpu::event_record(M.ev_comp[dslot], cs))
                                throw std::runtime_error("event_record comp");
                            d_ring_busy[dslot] = true;
                        }
                        // Recycle host ring slot from (RING - 2) steps ago so workers never stall
                        if (use_pool && idx + 1 >= (size_t) (Impl::RING - 1)) {
                            const size_t done_idx = idx + 1 - (size_t) (Impl::RING - 1);
                            const int done_hslot = (int) (done_idx % Impl::RING);
                            if (copy_pending[done_hslot]) {
                                if (!gpu::event_sync(M.ev_copy[done_hslot])) throw std::runtime_error("event_sync");
                                copy_pending[done_hslot] = false;
                            }
                            {
                                std::lock_guard<std::mutex> lk(pf_mu);
                                consumed_h = done_idx + 1;
                            }
                            pf_cv.notify_all();
                        }
                    }
                    for (int s = 0; s < Impl::RING; ++s) {
                        if (copy_pending[s] && !gpu::event_sync(M.ev_copy[s])) throw std::runtime_error("event_sync");
                    }
                    if (use_pool) {
                        {
                            std::lock_guard<std::mutex> lk(pf_mu);
                            consumed_h = misses.size();
                        }
                        pf_cv.notify_all();
                        M.pool.wait();
                        pguard.on = false;
                        if (pf_err) std::rethrow_exception(pf_err);
                    }
                    sp.dram_hits += local_dram_hits.load(std::memory_order_relaxed);
                    sp.ssd_misses += local_ssd_misses.load(std::memory_order_relaxed);

                    M.rms(M.r, L.latent_norm, M.r, LT, T);
                    M.mv(L.fc2, M.r, LT, M.f, N, T);
                    k::add_inplace(M.f, M.shared, T * N, cs);
                    if (M.profile) {
                        M.sync_for_prof();
                        sp.moe_ms += ms_since(tm0);
                    }
                }
                if (dump) {
                    append(opt_.dump + "/route" + std::to_string(l) + ".i32", M.h_rid.data(), M.h_rid.size() * 4);
                    append(opt_.dump + "/route" + std::to_string(l) + ".f32", M.h_rw.data(), M.h_rw.size() * 4);
                }
            }
            {
                const auto th1 = Clock::now();
                k::glm5_hc_post(M.f, M.hs, M.post, M.comb, M.hs, N, T, cs);
                if (M.profile) {
                    M.sync_for_prof();
                    sp.dense_ms += ms_since(th1);
                }
            }
            if (dump) {
                std::vector<float> h((size_t) T * HC * (size_t) N);
                M.download(h.data(), M.hs, h.size() * 4);
                append(opt_.dump + "/l" + std::to_string(l) + ".f32", h.data(), h.size() * 4);
            }
        }

        if (want_logits) {
            const auto th2 = Clock::now();
            const float* last = M.hs + (int64_t) (T - 1) * HC * N;
            k::f32_gemv_fp32_mmvf(last, M.head_fn, M.hmix, HC * N, HC, cs);
            k::ernie5_5_hc_head(last, M.hmix, M.head_scale, M.head_base, EPS, EPS, M.y, N, 1, cs);
            M.rms(M.y, M.out_norm, M.x, N, 1);
            k::bf16_gemv_fp32_mmvf(M.x, M.lm_head.bf16, M.logits, N, d.vocab, cs);
            k::ernie5_5_multimax(M.logits, d.vocab, M.mm_ranges, M.mm_ts, cs);
            if (M.profile) {
                M.sync_for_prof();
                sp.dense_ms += ms_since(th2);
            }
        }
        if (decode_h_ring_busy && !gpu::event_sync(M.ev_decode_miss))
            throw std::runtime_error("decode miss sync");
        if (!gpu::stream_sync(cs)) throw std::runtime_error(std::string("the window: ") + gpu::last_error());
        sp.tokens += T;
        sp.total_ms += ms_since(t_step0);
        pos_ = pos + T;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::forward(const int32_t* tokens, int T, int64_t pos, float* logits_out, std::string& err) {
    if (!forward_dev(tokens, T, pos, logits_out != nullptr, err)) return false;
    if (logits_out != nullptr) {
        try {
            Impl& M = *m_;
            M.download(logits_out, M.logits, (size_t) M.d.vocab * 4);
            if (!opt_.dump.empty()) append(opt_.dump + "/logits.f32", logits_out, (size_t) M.d.vocab * 4);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    return true;
}

bool Model::sample_last(const kernels::SamplerParams& sp, const int32_t* history_host, int history_len,
                        int32_t& token_out, std::string& err) {
    try {
        if (!m_) throw std::runtime_error("model not loaded");
        Impl& M = *m_;
        const int32_t* hist_dev = nullptr;
        int hlen = 0;
        if (history_host != nullptr && history_len > 0 && sp.penalty_last_n > 0) {
            hlen = std::min(history_len, k::kPenaltyWindowCap);
            const int32_t* tail = history_host + (history_len - hlen);
            std::memcpy(M.h_hist, tail, (size_t) hlen * 4);
            if (!gpu::copy_async(M.d_hist, M.h_hist, (size_t) hlen * 4, M.cs, "ernie5_5 history"))
                throw std::runtime_error(std::string("history copy: ") + gpu::last_error());
            hist_dev = M.d_hist;
        }
        k::sample_tokens(M.logits, 1, (int) M.d.vocab, hist_dev, hlen, sp, M.d_sample_out, M.cs);
        int32_t picked = 0;
        M.download(&picked, M.d_sample_out, sizeof picked);
        token_out = picked;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::ernie5_5
