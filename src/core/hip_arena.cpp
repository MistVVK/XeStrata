// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/hip_arena.cpp - Radeon (HIP) coarse-grained host memory probe and allocator for RAM expert arenas.
//
// Uses runtime symbol resolution against the already-loaded AMD HIP library (same pattern as src/core/stream_memop.cpp)
// so no ROCm SDK headers are required at build time and non-HIP builds/devices incur zero overhead.
#include "strata/core/hip_arena.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU core_hip_arena
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/detail/backend_traits_hip.hpp>
#include <sycl/ext/oneapi/backend/hip.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <stdlib.h>
#endif

namespace strata::core::hip_arena {
namespace {

// HIP runtime constants (from hip_runtime_api.h; stable ABI values across ROCm 6..10).
constexpr unsigned int kHipHostMallocPortable = 0x1u;
constexpr unsigned int kHipHostMallocMapped = 0x2u;
constexpr unsigned int kHipHostMallocUncached = 0x10000000u;
constexpr unsigned int kHipHostMallocCoherent = 0x40000000u;
constexpr unsigned int kHipHostMallocNonCoherent = 0x80000000u;

constexpr unsigned int kHipHostRegisterPortable = 0x1u;
constexpr unsigned int kHipHostRegisterMapped = 0x2u;
constexpr unsigned int kHipExtHostRegisterCoarseGrained = 0x8u;

constexpr int kThreads = 256;
constexpr size_t kStaleBytes = 256u << 10;   // smaller than any supported RDNA L2 cache
constexpr double kGiB = 1073741824.0;

void* open_loaded(const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetModuleHandleA(name));
#else
    return dlopen(name, RTLD_NOW | RTLD_NOLOAD);
#endif
}

void* find_sym(void* lib, const char* name) {
#if defined(_WIN32)
    return lib != nullptr ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name)) : nullptr;
#else
    return lib != nullptr ? dlsym(lib, name) : nullptr;
#endif
}

struct HipApi {
    int (*get_dev)(int*) = nullptr;
    int (*set_dev)(int) = nullptr;
    int (*host_malloc)(void**, size_t, unsigned int) = nullptr;
    int (*host_free)(void*) = nullptr;
    int (*host_register)(void*, size_t, unsigned int) = nullptr;
    int (*host_unregister)(void*) = nullptr;
    int (*host_dev_ptr)(void**, void*, unsigned int) = nullptr;
    const char* (*error_name)(int) = nullptr;
    int (*get_last_error)() = nullptr;

    bool ok() const {
        return host_malloc != nullptr && host_free != nullptr && host_register != nullptr &&
               host_unregister != nullptr && host_dev_ptr != nullptr;
    }
};

const HipApi& hip_api() {
    static const HipApi api = [] {
        HipApi r;
        void* h = nullptr;
#if defined(_WIN32)
        for (const char* n : {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"}) {
            h = open_loaded(n);
            if (h != nullptr) break;
        }
#else
        for (const char* n : {"libamdhip64.so", "libamdhip64.so.10", "libamdhip64.so.7", "libamdhip64.so.6"}) {
            h = open_loaded(n);
            if (h != nullptr) break;
        }
#endif
        auto sym = [h](const char* name) -> void* {
            if (void* p = find_sym(h, name)) return p;
#if !defined(_WIN32)
            return dlsym(RTLD_DEFAULT, name);
#else
            return nullptr;
#endif
        };
        r.get_dev = reinterpret_cast<decltype(r.get_dev)>(sym("hipGetDevice"));
        r.set_dev = reinterpret_cast<decltype(r.set_dev)>(sym("hipSetDevice"));
        r.host_malloc = reinterpret_cast<decltype(r.host_malloc)>(sym("hipHostMalloc"));
        r.host_free = reinterpret_cast<decltype(r.host_free)>(sym("hipHostFree"));
        r.host_register = reinterpret_cast<decltype(r.host_register)>(sym("hipHostRegister"));
        r.host_unregister = reinterpret_cast<decltype(r.host_unregister)>(sym("hipHostUnregister"));
        r.host_dev_ptr = reinterpret_cast<decltype(r.host_dev_ptr)>(sym("hipHostGetDevicePointer"));
        r.error_name = reinterpret_cast<decltype(r.error_name)>(sym("hipGetErrorName"));
        r.get_last_error = reinterpret_cast<decltype(r.get_last_error)>(sym("hipGetLastError"));
        return r;
    }();
    return api;
}

std::string hip_err_text(const HipApi& api, int err) {
    if (api.error_name != nullptr) {
        if (const char* s = api.error_name(err); s != nullptr && *s != '\0') return s;
    }
    return "hipError(" + std::to_string(err) + ")";
}

void clear_hip_error(const HipApi& api) {
    if (api.get_last_error != nullptr) (void) api.get_last_error();
}

struct HipDevGuard {
    int prev = -1;
    bool restore = false;
    HipDevGuard(const HipApi& api, int dev) {
        if (dev < 0 || api.get_dev == nullptr || api.set_dev == nullptr) return;
        if (api.get_dev(&prev) == 0 && prev != dev && api.set_dev(dev) == 0) restore = true;
    }
    ~HipDevGuard() {
        if (restore) (void) hip_api().set_dev(prev);
    }
    HipDevGuard(const HipDevGuard&) = delete;
    HipDevGuard& operator=(const HipDevGuard&) = delete;
};

int current_hip_device(const Runtime& rt) {
    try {
        return sycl::get_native<sycl::backend::ext_oneapi_hip>(rt.device());
    } catch (const std::exception&) {
        return -1;
    }
}

void* page_alloc(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, 4096, bytes) == 0 ? p : nullptr;
#endif
}

void page_free(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    (void) VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

// Tracked coarse-grained blocks (typically 1..64 blocks).  Atomic flag keeps the fast path lock-free on non-HIP.
struct Block {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    int mode = kCoherent;
    int owner_ordinal = -1;
    int hip_dev = -1;
};

std::atomic<bool> g_has_blocks{false};
std::mutex g_blocks_mu;
std::vector<Block> g_blocks;

void record_block(void* p, size_t bytes, int mode, int owner_ordinal, int hip_dev) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(g_blocks_mu);
    g_blocks.push_back(Block{lo, lo + bytes, mode, owner_ordinal, hip_dev});
    g_has_blocks.store(true, std::memory_order_release);
}

bool remove_block(const void* p, Block& out) {
    if (!g_has_blocks.load(std::memory_order_acquire) || p == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(g_blocks_mu);
    for (size_t i = 0; i < g_blocks.size(); ++i) {
        if (g_blocks[i].lo == addr) {
            out = g_blocks[i];
            g_blocks.erase(g_blocks.begin() + static_cast<std::ptrdiff_t>(i));
            if (g_blocks.empty()) g_has_blocks.store(false, std::memory_order_release);
            return true;
        }
    }
    return false;
}

void release_hip_block(const HipApi& api, const Block& blk) {
    HipDevGuard dg(api, blk.hip_dev);
    void* ptr = reinterpret_cast<void*>(blk.lo);
    if (blk.mode == kRegister) {
        (void) api.host_unregister(ptr);
        clear_hip_error(api);
        page_free(ptr);
    } else {
        (void) api.host_free(ptr);
        clear_hip_error(api);
    }
}

struct Region {
    void* host = nullptr;
    int mode = kCoherent;
    int hip_dev = -1;
    bool ok = false;
    std::string why;
};

void drop_region(const HipApi& api, Region& r) {
    if (r.host != nullptr) {
        if (r.mode == kCoherent) {
            gpu::free(r.host);
        } else {
            HipDevGuard dg(api, r.hip_dev);
            if (r.mode == kRegister) {
                (void) api.host_unregister(r.host);
                clear_hip_error(api);
                page_free(r.host);
            } else {
                (void) api.host_free(r.host);
                clear_hip_error(api);
            }
        }
    }
    r.host = nullptr;
    r.ok = false;
}

Region take_region(const HipApi& api, int hip_dev, int mode, size_t bytes) {
    Region r;
    r.mode = mode;
    r.hip_dev = hip_dev;
    if (mode == kCoherent) {
        r.host = gpu::alloc_host(bytes);
        if (r.host == nullptr) {
            r.why = gpu::last_error();
            return r;
        }
        void* d = nullptr;
        if (!gpu::device_pointer(&d, r.host) || d != r.host) {
            r.why = "no identity device alias";
            drop_region(api, r);
            return r;
        }
        r.ok = true;
        return r;
    }

    HipDevGuard dg(api, hip_dev);
    int rc = 0;
    if (mode == kNonCoherent) {
        // Omit hipHostMallocMapped: HIP forces Mapped allocations to fine-grained coherent.
        rc = api.host_malloc(&r.host, bytes, kHipHostMallocPortable | kHipHostMallocNonCoherent);
    } else if (mode == kUncached) {
        rc = api.host_malloc(&r.host, bytes, kHipHostMallocPortable | kHipHostMallocUncached);
    } else {
        r.host = page_alloc(bytes);
        if (r.host == nullptr) {
            r.why = "no host memory for the block";
            return r;
        }
        rc = api.host_register(r.host, bytes,
                               kHipHostRegisterMapped | kHipHostRegisterPortable | kHipExtHostRegisterCoarseGrained);
        if (rc != 0) {
            page_free(r.host);
            r.host = nullptr;
        }
    }
    if (rc != 0 || r.host == nullptr) {
        r.why = rc != 0 ? hip_err_text(api, rc) : "null allocation";
        clear_hip_error(api);
        r.host = nullptr;
        return r;
    }
    void* d = nullptr;
    const int drc = api.host_dev_ptr(&d, r.host, 0u);
    if (drc != 0 || d == nullptr) {
        r.why = "no device alias (" + hip_err_text(api, drc) + ")";
        clear_hip_error(api);
        drop_region(api, r);
        return r;
    }
    // XeStrata's gpu::device_pointer contract requires host and device addresses to be identical.
    if (d != r.host) {
        r.why = "non-identity device alias";
        drop_region(api, r);
        return r;
    }
    r.ok = true;
    return r;
}

// ---- SYCL device probe kernels --------------------------------------------------------------------------------------

inline uint32_t read_host_u32(const uint32_t* p) {
    const uint32_t v = *reinterpret_cast<const volatile uint32_t*>(p);
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    return v;
}

void enqueue_read_xor(sycl::queue& q, const sycl::uint4* p, uint64_t n16, uint32_t* out, size_t blocks) {
    const size_t global = blocks * static_cast<size_t>(kThreads);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> smem(sycl::range<1>(kThreads), h);
        h.parallel_for(sycl::nd_range<1>(global, kThreads), [=](sycl::nd_item<1> it) {
            const uint64_t tid = static_cast<uint64_t>(it.get_local_id(0));
            const uint64_t stride = static_cast<uint64_t>(it.get_global_range(0));
            uint32_t acc = 0u;
            for (uint64_t i = static_cast<uint64_t>(it.get_global_id(0)); i < n16; i += stride) {
                const sycl::uint4 v = p[i];
                acc ^= v.x() ^ v.y() ^ v.z() ^ v.w();
            }
            smem[tid] = acc;
            sycl::group_barrier(it.get_group());
            for (uint32_t w = kThreads / 2; w > 0; w >>= 1) {
                if (tid < w) smem[tid] ^= smem[tid + w];
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*out)
                    .fetch_xor(smem[0]);
            }
        });
    });
}

void enqueue_read_signal(sycl::queue& q, const sycl::uint4* p, uint64_t n16, uint32_t* out, uint32_t* done_flag,
                         uint32_t token) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> smem(sycl::range<1>(kThreads), h);
        h.parallel_for(sycl::nd_range<1>(kThreads, kThreads), [=](sycl::nd_item<1> it) {
            const uint64_t tid = static_cast<uint64_t>(it.get_local_id(0));
            uint32_t acc = 0u;
            for (uint64_t i = tid; i < n16; i += static_cast<uint64_t>(kThreads)) {
                const sycl::uint4 v = p[i];
                acc ^= v.x() ^ v.y() ^ v.z() ^ v.w();
            }
            smem[tid] = acc;
            sycl::group_barrier(it.get_group());
            for (uint32_t w = kThreads / 2; w > 0; w >>= 1) {
                if (tid < w) smem[tid] ^= smem[tid + w];
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) {
                *out = smem[0];
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                *reinterpret_cast<volatile uint32_t*>(done_flag) = token;
                sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            }
        });
    });
}

void enqueue_wait_flag(sycl::queue& q, const uint32_t* go_flag, uint32_t token, uint32_t* status) {
    q.single_task([=] {
        uint32_t st = 1u;
        // Bounded spin matching verify_kernels.cpp's doorbell_visible: each PCIe read takes ~0.5-1 us,
        // so 2^20 iterations gives ~0.5-1 s (well under TDR) while host rewrite of 256 KiB takes <0.1 ms.
        for (uint32_t n = 0; read_host_u32(go_flag) != token; ++n) {
            if (n >= (1u << 20)) {
                st = 2u;
                break;
            }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
            __builtin_amdgcn_s_sleep(2);
#endif
        }
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        *status = st;
    });
}

// ---- Probe measurement ----------------------------------------------------------------------------------------------

struct ProbeCtx {
    gpu::Stream st = nullptr;
    uint32_t* d_words = nullptr;    // [0] first read, [1] second read, [2] wait status, [3] bandwidth sink
    void* d_buf = nullptr;          // copy-engine destination
    size_t buf_bytes = 0;
    void* h_flag_block = nullptr;   // coherent host block: [0] done, [1] go
    volatile uint32_t* h_flags = nullptr;
    uint32_t* d_flags = nullptr;
    int hip_dev = -1;
    int cus = 16;
    uint32_t token = 0x51A70000u;
};

struct Meas {
    bool ok = false;
    std::string why;
    double gpu = 0.0;
    double copy = 0.0;
    double cpu = 0.0;
    int stale = -1;   // -1 not run, 0 fresh, 1 stale read observed, 2 inconclusive
    bool graph = false;
};

volatile uint64_t g_cpu_sink = 0;

uint32_t pattern(uint32_t i, uint32_t seed) {
    uint32_t x = i * 0x9E3779B1u ^ seed;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    return x;
}

uint32_t fill_pattern(void* p, size_t bytes, uint32_t seed) {
    auto* w = static_cast<uint32_t*>(p);
    uint32_t x = 0u;
    for (size_t i = 0; i < bytes / 4; ++i) {
        const uint32_t v = pattern(static_cast<uint32_t>(i), seed);
        w[i] = v;
        x ^= v;
    }
    return x;
}

double cpu_read_gbs(const void* p, size_t bytes) {
    const auto* w = static_cast<const uint64_t*>(p);
    double best = 0.0;
    for (int rep = 0; rep < 2; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t s = 0;
        for (size_t i = 0; i < bytes / 8; ++i) s += w[i];
        g_cpu_sink = s;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec > 0.0) best = std::max(best, static_cast<double>(bytes) / sec / 1e9);
    }
    return best;
}

double gpu_read_gbs(const void* dev, size_t bytes, ProbeCtx& c) {
    const uint64_t n16 = static_cast<uint64_t>(bytes / 16);
    const uint64_t want = static_cast<uint64_t>(std::max(1, c.cus)) * 8ull;
    const size_t blocks = static_cast<size_t>(std::max<uint64_t>(1ull, std::min(want, (n16 + kThreads - 1) / kThreads)));
    auto& q = Runtime::get().stream(c.st);
    double best_ms = 0.0;
    for (int rep = 0; rep < 4; ++rep) {   // rep 0 warms up
        if (!gpu::stream_sync(c.st)) return 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            enqueue_read_xor(q, static_cast<const sycl::uint4*>(dev), n16, c.d_words + 3, blocks);
        } catch (const std::exception&) {
            return 0.0;
        }
        if (!gpu::stream_sync(c.st)) return 0.0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rep > 0 && ms > 0.0 && (best_ms == 0.0 || ms < best_ms)) best_ms = ms;
    }
    return best_ms > 0.0 ? static_cast<double>(bytes) / (best_ms * 1e6) : 0.0;
}

double copy_gbs(const void* host, size_t bytes, ProbeCtx& c) {
    if (c.d_buf == nullptr || c.buf_bytes == 0) return 0.0;
    double best_ms = 0.0;
    for (int rep = 0; rep < 3; ++rep) {   // rep 0 warms up
        if (!gpu::stream_sync(c.st)) return 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        for (size_t off = 0; off < bytes && ok; off += c.buf_bytes) {
            ok = gpu::copy_async(c.d_buf, static_cast<const uint8_t*>(host) + off,
                                 std::min(c.buf_bytes, bytes - off), c.st, "hip_arena probe copy");
        }
        if (!ok || !gpu::stream_sync(c.st)) return 0.0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rep > 0 && ms > 0.0 && (best_ms == 0.0 || ms < best_ms)) best_ms = ms;
    }
    return best_ms > 0.0 ? static_cast<double>(bytes) / (best_ms * 1e6) : 0.0;
}

// Verifies that host rewrites between two dispatches on the same stream (or inside one captured SYCL graph)
// are visible to the second dispatch without host synchronization between them.
// Returns: 0 fresh both rounds, 1 stale read observed, 2 inconclusive, 3 graph capture unavailable.
int stale_rounds(const Region& r, ProbeCtx& c, bool use_graph, std::string& why) {
    const uint64_t n16 = static_cast<uint64_t>(kStaleBytes / 16);
    auto& q = Runtime::get().stream(c.st);
    for (int round = 0; round < 2; ++round) {
        const uint32_t tok = ++c.token;
        const uint32_t xa = fill_pattern(r.host, kStaleBytes, 0xA5000000u ^ tok);
        c.h_flags[0] = 0u;
        c.h_flags[1] = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (!gpu::memset_async(c.d_words, 0, 3 * sizeof(uint32_t), c.st)) {
            why = "memset refused";
            return 2;
        }
        gpu::Graph* graph = nullptr;
        auto enqueue = [&]() {
            enqueue_read_signal(q, static_cast<const sycl::uint4*>(r.host), n16, c.d_words + 0, c.d_flags + 0, tok);
            enqueue_wait_flag(q, c.d_flags + 1, tok, c.d_words + 2);
            enqueue_read_xor(q, static_cast<const sycl::uint4*>(r.host), n16, c.d_words + 1, 16);
        };
        if (use_graph) {
            if (!gpu::begin_capture(c.st)) {
                why = "no stream capture";
                return 3;
            }
            bool cap_ok = true;
            try {
                enqueue();
            } catch (const std::exception&) {
                cap_ok = false;
            }
            if (!cap_ok || !gpu::end_capture(c.st, &graph) || graph == nullptr) {
                gpu::abandon_capture(c.st);
                if (graph != nullptr) gpu::graph_destroy(graph);
                why = "no graph";
                return 3;
            }
            if (!gpu::graph_launch(graph, c.st)) {
                gpu::graph_destroy(graph);
                (void) gpu::stream_sync(c.st);
                why = "graph launch failed";
                return 3;
            }
        } else {
            try {
                enqueue();
            } catch (const std::exception& e) {
                why = std::string("kernel launch failed: ") + e.what();
                return 2;
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        bool seen = true;
        while (c.h_flags[0] != tok) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
                seen = false;
                break;
            }
            std::this_thread::yield();
        }
        const uint32_t xb = fill_pattern(r.host, kStaleBytes, 0x5A000000u ^ tok);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        c.h_flags[1] = tok;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        const bool synced = gpu::stream_sync(c.st);
        if (graph != nullptr) gpu::graph_destroy(graph);
        uint32_t w[3] = {0u, 0u, 0u};
        if (!synced || !gpu::copy(w, c.d_words, sizeof w)) {
            why = "probe kernels failed";
            return 2;
        }
        if (!seen || w[2] != 1u || w[0] != xa) {
            why = !seen ? "first read not seen" : w[2] != 1u ? "wait timed out" : "first read mismatch";
            return 2;
        }
        if (w[1] != xb) {
            why = w[1] == xa ? "second read saw old bytes" : "second read saw mixed old/new bytes";
            return 1;
        }
    }
    return 0;
}

Meas measure_mode(const HipApi& api, int mode, size_t bytes, ProbeCtx& c) {
    Meas m;
    Region r = take_region(api, c.hip_dev, mode, bytes);
    if (!r.ok) {
        m.why = r.why;
        return m;
    }
    std::memset(r.host, 0x5a, bytes);
    m.cpu = cpu_read_gbs(r.host, std::min<size_t>(bytes, 16u << 20));
    m.gpu = gpu_read_gbs(r.host, bytes, c);
    m.copy = copy_gbs(r.host, bytes, c);
    std::string why;
    m.stale = stale_rounds(r, c, false, why);
    if (m.stale == 0) {
        std::string gwhy;
        const int gs = stale_rounds(r, c, true, gwhy);
        m.graph = gs != 3;
        if (gs == 1 || gs == 2) {
            m.stale = gs;
            why = "graph: " + gwhy;
        }
    }
    if (m.stale != 0) m.why = why;
    drop_region(api, r);
    m.ok = true;
    return m;
}

std::mutex g_choose_mu;
std::map<int, int> g_cached_mode;   // per engine device ordinal

}  // namespace

const char* mode_name(int mode) {
    switch (mode) {
    case kNonCoherent: return "noncoherent";
    case kUncached:    return "uncached";
    case kRegister:    return "register";
    default:           return "coherent";
    }
}

bool active() {
    try {
        if (Runtime::get().device().get_backend() != sycl::backend::ext_oneapi_hip) return false;
    } catch (const std::exception&) {
        return false;
    }
    return hip_api().ok();
}

int choose(size_t bytes) {
    if (!active()) return kCoherent;
    auto& rt = Runtime::get();
    const int ordinal = rt.ordinal();
    std::lock_guard<std::mutex> lk(g_choose_mu);
    if (const auto it = g_cached_mode.find(ordinal); it != g_cached_mode.end()) return it->second;

    std::string v;
    if (const char* e = strata::env_get("HIP_ARENA"); e != nullptr) v = e;
    for (char& ch : v) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (v == "coherent" || v == "0" || v == "off" || v == "false" || v == "no") {
        std::fprintf(stderr, "xestrata: hip_arena: XESTRATA_HIP_ARENA=%s: using coherent host USM (not probed)\n",
                     v.c_str());
        return g_cached_mode[ordinal] = kCoherent;
    }
    int forced = -1;
    if (v == "noncoherent" || v == "nc") forced = kNonCoherent;
    else if (v == "uncached" || v == "uc") forced = kUncached;
    else if (v == "register" || v == "reg") forced = kRegister;
    else if (!v.empty() && v != "auto" && v != "1" && v != "on" && v != "true" && v != "yes") {
        std::fprintf(stderr,
                     "xestrata: hip_arena: XESTRATA_HIP_ARENA=%s is not auto|coherent|noncoherent|uncached|register: "
                     "using auto\n",
                     v.c_str());
    }

    size_t probe = 64u << 20;
    if (const char* e = strata::env_get("HIP_ARENA_PROBE_MIB"); e != nullptr && *e != '\0') {
        const long mib = std::strtol(e, nullptr, 10);
        if (mib > 0) probe = static_cast<size_t>(std::max<long>(16, std::min<long>(512, mib))) << 20;
    }
    if (bytes > 0 && bytes < (16u << 20)) probe = std::max<size_t>(bytes, kStaleBytes) / 4096 * 4096;
    probe = std::max<size_t>(probe, kStaleBytes);

    const HipApi& api = hip_api();
    const auto t0 = std::chrono::steady_clock::now();
    ProbeCtx c;
    c.hip_dev = current_hip_device(rt);
    int units = 16, khz = 0;
    if (gpu::device_speed(ordinal, &units, &khz) && units > 0) c.cus = units;

    Meas m[4];
    std::string setup;
    c.st = gpu::stream_create(false);
    if (c.st == nullptr) {
        setup = "no stream";
    } else if (!gpu::alloc_device(&c.d_words, 4 * sizeof(uint32_t))) {
        c.d_words = nullptr;
        setup = "no device words";
    } else {
        HipDevGuard dg(api, c.hip_dev);
        void* d_fl = nullptr;
        if (api.host_malloc(&c.h_flag_block, 64,
                            kHipHostMallocMapped | kHipHostMallocPortable | kHipHostMallocCoherent) != 0 ||
            c.h_flag_block == nullptr || api.host_dev_ptr(&d_fl, c.h_flag_block, 0u) != 0 || d_fl == nullptr) {
            clear_hip_error(api);
            setup = "no coherent flags";
        } else {
            c.h_flags = static_cast<volatile uint32_t*>(c.h_flag_block);
            c.d_flags = static_cast<uint32_t*>(d_fl);
            c.buf_bytes = 8u << 20;
            if (!gpu::alloc_device(&c.d_buf, c.buf_bytes)) {
                c.d_buf = nullptr;
                c.buf_bytes = 0;
            }
        }
    }

    if (setup.empty()) {
        for (int k = 0; k < 4; ++k) m[k] = measure_mode(api, k, probe, c);
    }

    if (c.d_buf != nullptr) gpu::free(c.d_buf);
    if (c.h_flag_block != nullptr) {
        HipDevGuard dg(api, c.hip_dev);
        (void) api.host_free(c.h_flag_block);
        clear_hip_error(api);
    }
    if (c.d_words != nullptr) gpu::free(c.d_words);
    if (c.st != nullptr) gpu::stream_destroy(c.st);

    // Selection rule: require a clean coherent control (including fresh stale-read test), fresh stream+graph stale-read
    // test on the candidate, >= 5% GPU read win over coherent (>= 10% for register, and >= 5% over a winning
    // hipHostMalloc candidate), and neither CPU reads (< 0.8x) nor DMA copies (< 0.9x) regressing significantly.
    int pick = kCoherent;
    std::string reason;
    const Meas& co = m[kCoherent];
    if (forced >= 0) {
        pick = forced;
        reason = std::string("forced by XESTRATA_HIP_ARENA") +
                 (m[forced].ok && m[forced].stale == 0 ? "" : "; WARNING: candidate did not pass probe");
    } else if (!setup.empty()) {
        reason = "probe not run (" + setup + ")";
    } else if (!co.ok || co.gpu <= 0.0 || co.stale != 0) {
        reason = "coherent control did not measure cleanly";
    } else {
        double need = co.gpu * 1.05;
        for (int k : {static_cast<int>(kNonCoherent), static_cast<int>(kUncached), static_cast<int>(kRegister)}) {
            const Meas& x = m[k];
            if (!x.ok || x.stale != 0 || x.gpu <= 0.0) continue;
            if (co.cpu > 0.0 && x.cpu < 0.8 * co.cpu) continue;
            if (co.copy > 0.0 && x.copy > 0.0 && x.copy < 0.9 * co.copy) continue;
            const double bar = k == kRegister ? std::max(need, co.gpu * 1.10) : need;
            if (x.gpu > bar) {
                pick = k;
                need = x.gpu * 1.05;
            }
        }
        reason = pick == kCoherent ? "no coarse-grained mode was both safe and faster" : "faster, stale test fresh";
    }

    std::string line;
    for (int k = 0; k < 4; ++k) {
        char b[256];
        if (!m[k].ok) {
            std::snprintf(b, sizeof b, "%s%s %s", k != 0 ? "; " : "", mode_name(k),
                          setup.empty() ? ("not taken (" + m[k].why + ")").c_str() : "not measured");
        } else {
            std::snprintf(b, sizeof b, "%s%s GPU %.1f / copy %.1f / CPU %.1f GB/s, stale %s%s%s%s",
                          k != 0 ? "; " : "", mode_name(k), m[k].gpu, m[k].copy, m[k].cpu,
                          m[k].stale == 0 ? "fresh" : m[k].stale == 1 ? "STALE" : "inconclusive",
                          m[k].stale == 0 ? (m[k].graph ? " (stream+graph)" : " (stream only)") : " (",
                          m[k].stale == 0 ? "" : m[k].why.c_str(), m[k].stale == 0 ? "" : ")");
        }
        line += b;
    }
    std::fprintf(stderr, "xestrata: hip_arena: XESTRATA_HIP_ARENA=%s: %.0f MiB probe in %.0f ms: %s -> %s (%s)\n",
                 forced >= 0 ? mode_name(forced) : "auto", static_cast<double>(probe) / 1048576.0,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                 line.c_str(), mode_name(pick), reason.c_str());
    std::fflush(stderr);
    return g_cached_mode[ordinal] = pick;
}

bool alloc(void** p, size_t bytes, int mode, int* taken) {
    *p = nullptr;
    if (taken != nullptr) *taken = kCoherent;
    if (mode != kCoherent && active()) {
        auto& rt = Runtime::get();
        const int ordinal = rt.ordinal();
        const int hip_dev = current_hip_device(rt);
        Region r = take_region(hip_api(), hip_dev, mode, bytes);
        if (r.ok) {
            record_block(r.host, bytes, mode, ordinal, hip_dev);
            *p = r.host;
            if (taken != nullptr) *taken = mode;
            return true;
        }
        std::fprintf(stderr,
                     "xestrata: hip_arena: %s allocation of %.2f GiB refused (%s); falling back to coherent host USM\n",
                     mode_name(mode), static_cast<double>(bytes) / kGiB, r.why.c_str());
    }
    return gpu::alloc_host(p, bytes);
}

void free_arena(void* p) {
    if (p == nullptr) return;
    if (free_if_owned(p)) return;
    gpu::free(p);
}

bool free_if_owned(const void* p) {
    Block blk;
    if (!remove_block(p, blk)) return false;
    try {
        if (blk.owner_ordinal >= 0) Runtime::at(blk.owner_ordinal).finish();
        else Runtime::get().finish();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xestrata: hip_arena: sync before free failed: %s\n", e.what());
    }
    release_hip_block(hip_api(), blk);
    return true;
}

bool is_owned(const void* p) {
    if (!g_has_blocks.load(std::memory_order_acquire) || p == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(g_blocks_mu);
    for (const Block& b : g_blocks)
        if (b.lo == addr) return true;
    return false;
}

bool contains(const void* p, int* owner_device) {
    if (!g_has_blocks.load(std::memory_order_acquire) || p == nullptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    std::lock_guard<std::mutex> lk(g_blocks_mu);
    for (const Block& b : g_blocks) {
        if (addr >= b.lo && addr < b.hi) {
            if (owner_device != nullptr) *owner_device = b.owner_ordinal;
            return true;
        }
    }
    return false;
}

bool registered_identity_alias() {
    if (!active()) return false;
    auto& rt = Runtime::get();
    const int ordinal = rt.ordinal();
    static std::mutex mu;
    static std::map<int, bool> cache;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (auto it = cache.find(ordinal); it != cache.end()) return it->second;
    }
    bool identity = false;
    constexpr size_t kProbeBytes = 4096;
    if (void* p = page_alloc(kProbeBytes); p != nullptr) {
        if (gpu::host_register(p, kProbeBytes)) {
            const HipApi& api = hip_api();
            const int hip_dev = current_hip_device(rt);
            HipDevGuard dg(api, hip_dev);
            void* d = nullptr;
            const int rc = api.host_dev_ptr(&d, p, 0u);
            if (rc == 0 && d == p) identity = true;
            else clear_hip_error(api);
            gpu::host_unregister(p);
        }
        page_free(p);
    }
    std::lock_guard<std::mutex> lk(mu);
    cache[ordinal] = identity;
    return identity;
}

}  // namespace strata::core::hip_arena
