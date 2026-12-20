// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/gpu.cpp - see include/strata/core/gpu.hpp.
#include "strata/core/gpu.hpp"
#include "strata/core/device.hpp"
#include "strata/core/hip_arena.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/watchdog.hpp"
#include "strata/platform/memory.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU core_gpu
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"

#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <filesystem>
#include <fstream>
#include <sstream>
#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace strata::gpu {

namespace sx = sycl::ext::oneapi::experimental;

struct Event {
    std::optional<sycl::event> ev;
    bool timing = false;
    bool recorded = false;
    int device = -1;
};

struct Graph {
    sx::command_graph<sx::graph_state::executable> exec;
    size_t nodes;
};

struct VmemSegment {
    sx::physical_mem mem;
};

namespace {

thread_local std::string g_error;

// The live alloc_device blocks, so a refusal can say how much this process holds (the refusals seen so far came
// with ~26 GiB free in the runs that passed, cause unknown: the 2026-09-30-xe-iq3xxs record)
std::mutex g_live_mu;
std::map<const void*, std::pair<size_t, int>> g_live;   // the block's bytes and engine device
size_t g_live_bytes = 0;
std::map<int, size_t> g_live_on;                        // per engine device
std::map<int, size_t> g_live_peak;                      // high-water mark per engine device

struct PeerKey {
    int src = -1;
    int dst = -1;
    uint64_t src_gen = 0;
    uint64_t dst_gen = 0;
    bool operator<(const PeerKey& o) const {
        if (src != o.src) return src < o.src;
        if (dst != o.dst) return dst < o.dst;
        if (src_gen != o.src_gen) return src_gen < o.src_gen;
        return dst_gen < o.dst_gen;
    }
};
std::mutex g_peer_mu;
std::map<PeerKey, int> g_peer_refs;

std::string refusal_state() {
    size_t held = 0, n = 0;
    {
        std::lock_guard<std::mutex> lock(g_live_mu);
        held = g_live_bytes;
        n = g_live.size();
    }
    std::string free_mib = "unknown (set ZES_ENABLE_SYSMAN=1)";
    try {
        const auto& d = strata::core::Runtime::get().device();
        if (uint64_t free = 0; core::device_free_memory(d, free)) free_mib = std::to_string(free >> 20) + " MiB";
    } catch (const std::exception& e) { free_mib = std::string("unreadable: ") + e.what(); }
    std::string ram;
    // the xe driver gives VRAM only with RAM free beside it, and the file cache does not count as free there: a big
    // model file read just before (by any program) left in the cache refused the allocations (B70, 2026-10-19)
    uint64_t mem_free = 0, cached = 0;
    if (strata::core::Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero &&
        strata::platform::free_and_cached(mem_free, cached) && cached > mem_free)
        ram = "; the RAM free is " + std::to_string(mem_free >> 30) + " GiB and the file cache holds " +
              std::to_string(cached >> 30) + " GiB, which this GPU's driver does not take as free: "
              "`sync; echo 1 | sudo tee /proc/sys/vm/drop_caches` empties it";
    return "; device free " + free_mib + ", this process holds " + std::to_string(held >> 20) + " MiB in " +
           std::to_string(n) + " blocks" + ram;
}

bool is_ur_device_lost(const std::exception& e) {
    if (const auto* se = dynamic_cast<const sycl::exception*>(&e))
        return sycl::detail::get_ur_error(*se) == UR_RESULT_ERROR_DEVICE_LOST;
    return false;
}

bool fail(const char* what, const std::exception& e) {
    g_error = std::string(what) + ": " + e.what();
    if (is_ur_device_lost(e))
        core::gpu_fatal(core::kExitGpuFatal, "device_lost", g_error.c_str(), core::current_device());
    return false;
}

// a failed poll, with the Unified Runtime result: the device's error, which the adapter prints on its own lines
Status fail_query(const char* what, const std::exception& e) {
    g_error = std::string(what) + ": " + e.what();
    if (const auto* se = dynamic_cast<const sycl::exception*>(&e)) {
        const int32_t ur = sycl::detail::get_ur_error(*se);
        g_error += " [UR result " + std::to_string((int) ur) + "]";
        if (ur == UR_RESULT_ERROR_DEVICE_LOST) {
            std::fprintf(stderr, "xestrata gpu-failsafe: %s\n", g_error.c_str());
            core::dump_launch_ring(stderr, 32);
            std::fflush(stderr);
        }
    }
    return Status::Failed;
}

core::Runtime& rt() { return core::Runtime::get(); }

// Vectorized 16-byte fill kernel replacing queue.memset (which lowers to 1-byte hipMemsetD8Async on ROCm and
// triggers slow __amd_rocclr_fillBufferUnAligned for byte/non-16B-aligned fills).  Handles arbitrary pointer
// alignment and byte counts in one graph-capturable launch per <=1 GiB piece across Intel, NVIDIA, and AMD GPUs.
// A single fill of more than 4 GiB never completes on the B70; 1 GiB pieces avoid that limit as before.
struct FillBytesKernel {
    uint8_t* base;
    size_t head_bytes;
    size_t n_vec;
    size_t tail_off;
    size_t tail_bytes;
    uint32_t word;
    uint8_t byte_val;

    void operator()(sycl::nd_item<1> it) const {
        const size_t gid = it.get_global_id(0);
        const size_t stride = it.get_global_range(0);
        if (gid < head_bytes) base[gid] = byte_val;
        if (n_vec > 0u) {
            auto* p16 = reinterpret_cast<sycl::uint4*>(base + head_bytes);
            const sycl::uint4 v4{word, word, word, word};
            for (size_t i = gid; i < n_vec; i += stride) p16[i] = v4;
        }
        if (gid < tail_bytes) base[tail_off + gid] = byte_val;
    }
};

constexpr size_t kPiece = size_t(1) << 30;
sycl::event memset_pieces(sycl::queue& queue, void* dst, int value, size_t bytes) {
    if (bytes == 0u) return {};
    const uint8_t b = static_cast<uint8_t>(value);
    const uint32_t word = static_cast<uint32_t>(b) * 0x01010101u;
    constexpr size_t kWg = 256u;
    constexpr size_t kMaxGroups = 4096u;
    sycl::event e;
    for (size_t o = 0; o < bytes; o += kPiece) {
        auto* base = static_cast<uint8_t*>(dst) + o;
        const size_t n = std::min(kPiece, bytes - o);
        const size_t align_off = static_cast<size_t>(reinterpret_cast<uintptr_t>(base) & 15u);
        size_t head_bytes = (align_off == 0u) ? 0u : (16u - align_off);
        if (head_bytes > n) head_bytes = n;
        const size_t rem = n - head_bytes;
        const size_t n_vec = rem >> 4;
        const size_t tail_off = head_bytes + (n_vec << 4);
        const size_t tail_bytes = n - tail_off;
        const size_t work = std::max<size_t>({n_vec, head_bytes, tail_bytes, size_t{1}});
        const size_t groups = std::min<size_t>(kMaxGroups, (work + kWg - 1u) / kWg);
        e = queue.parallel_for(sycl::nd_range<1>(groups * kWg, kWg),
                               FillBytesKernel{base, head_bytes, n_vec, tail_off, tail_bytes, word, b});
    }
    return e;
}
// A stream is a queue of the device it was created on, whichever device is current (null: the current device's
// compute queue).
sycl::queue& q(Stream s) {
    if (!s) return rt().compute();
    core::Runtime* owner = core::Runtime::owner_of_stream(s);
    if (!owner) throw core::DeviceError("the stream is not a queue of the Xe runtime");
    return owner->stream(s);
}
core::Runtime& rt_of(Stream s) {
    if (!s) return rt();
    core::Runtime* owner = core::Runtime::owner_of_stream(s);
    return owner ? *owner : rt();
}

// the recordings in progress, by queue
std::mutex g_capture_mutex;
std::map<const sycl::queue*, sx::command_graph<sx::graph_state::modifiable>> g_captures;

}  // namespace

const char* last_error() { return g_error.c_str(); }

std::string failure_report(const std::exception& e) {
    std::string r = e.what();
    bool out_of_host_memory = false;
    if (const auto* se = dynamic_cast<const sycl::exception*>(&e)) {
        const int32_t ur = sycl::detail::get_ur_error(*se);
        out_of_host_memory = ur == UR_RESULT_ERROR_OUT_OF_HOST_MEMORY;
        char buf[96];
        std::snprintf(buf, sizeof buf, " [SYCL code %d, UR result %d]", se->code().value(), (int) ur);
        r += buf;
    }
    try {
        auto& runtime = rt();
        const std::string status = runtime.device_status();
        if (status == "lost") core::dump_launch_ring(stderr, 32);
        // with more than one GPU, which one (the logs' CUDA<n>)
        r += (core::Runtime::count() > 1 ? "; GPU " + std::to_string(runtime.ordinal()) : std::string("; the GPU")) +
             ": " + status;
        size_t free_b = 0, total_b = 0;
        if (status != "lost" && mem_info(&free_b, &total_b)) {
            char buf[64];
            std::snprintf(buf, sizeof buf, ", %zu MiB of VRAM free", free_b >> 20);
            r += buf;
        }
    } catch (const std::exception&) {
        r += "; the GPU: unknown";
    }
    if (out_of_host_memory) {
        // Issue #77: a graph submission on a small first card reported UR 38 with tens of GiB of RAM free.  The
        // driver's command buffers, the graph's events and the card's own space are sized from the same log's
        // figures; the name of the UR result alone sends a user to the wrong place.  Say what to check, without
        // claiming that RAM or the card was short here (no reproduction on this machine).
        r += "; OUT_OF_HOST_MEMORY can be the RAM or the room a command graph needs for its buffers, events and "
             "driver command space: check the RAM available and the sizes at start (expert cache, --prefill, "
             "--max-context, --spec, --vram-reserve-mib); on a small card raise --vram-reserve-mib (and "
             "--vram-reserve-later-mib on later cards), shrink the cache or context, or put a larger card first";
    }
    return r;
}

Stream stream_create(bool high_priority) {
    try { return rt().create_stream(high_priority); }
    catch (const std::exception& e) { fail("stream_create", e); return nullptr; }
}

Stream stream_create_copy() {
    try { return rt().create_copy_stream(); }
    catch (const std::exception& e) { fail("stream_create_copy", e); return nullptr; }
}

bool stream_is_copy_only(Stream s) {
    if (s == nullptr) return false;
    try {
        auto* r = core::Runtime::owner_of_stream(s);
        return r != nullptr && r->is_copy_only_stream(s);
    } catch (const std::exception&) {
        return false;
    }
}

void stream_destroy(Stream s) {
    try {
        if (s != nullptr) abandon_capture(s);   // an open recording goes with its queue (destroy_stream refuses one)
        rt_of(s).destroy_stream(static_cast<sycl::queue*>(s));
    } catch (const std::exception& e) { fail("stream_destroy", e); }
}

bool stream_sync(Stream s) {
    try {
        auto& queue = q(s);
        rt_of(s).wait_short(queue, queue.ext_oneapi_submit_barrier(), "engine stream drain");
        return true;
    } catch (const std::exception& e) { return fail("stream_sync", e); }
}

Status stream_status(Stream s) {
    try { return q(s).ext_oneapi_empty() ? Status::Done : Status::Pending; }
    catch (const std::exception& e) { return fail_query("stream query", e); }
}

bool stream_idle(Stream s) { return stream_status(s) == Status::Done; }

bool device_sync() {
    try { rt().finish(); return true; }
    catch (const std::exception& e) { return fail("device_sync", e); }
}

void* alloc_device(size_t bytes) {
    try {
        void* p = sycl::malloc_device(bytes, rt().device(), rt().context());
        if (!p) {
            g_error = "alloc_device: " + std::to_string(bytes) + " bytes refused" + refusal_state();
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(g_live_mu);
        g_live[p] = {bytes, rt().ordinal()};
        g_live_bytes += bytes;
        g_live_on[rt().ordinal()] += bytes;
        g_live_peak[rt().ordinal()] = std::max(g_live_peak[rt().ordinal()], g_live_on[rt().ordinal()]);
        return p;
    } catch (const std::exception& e) { fail("alloc_device", e); return nullptr; }
}

size_t device_held() {
    std::lock_guard<std::mutex> lock(g_live_mu);
    const auto it = g_live_on.find(rt().ordinal());
    return it != g_live_on.end() ? it->second : 0;
}

size_t device_peak_held() {
    std::lock_guard<std::mutex> lock(g_live_mu);
    const auto it = g_live_peak.find(rt().ordinal());
    return it != g_live_peak.end() ? it->second : 0;
}

void device_peak_reset() {
    std::lock_guard<std::mutex> lock(g_live_mu);
    const auto it = g_live_on.find(rt().ordinal());
    g_live_peak[rt().ordinal()] = it != g_live_on.end() ? it->second : 0;
}

namespace {
// Linux DRM fdinfo is per client, not per fd. The runtime may hold several fds for one client; count it once.
bool drm_process_memory(const std::string& pci, size_t& bytes) {
#if defined(__linux__)
    std::map<std::string, uint64_t> clients;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/fdinfo", ec)) {
        std::ifstream in(e.path());
        std::string line, driver, device, client;
        uint64_t xe_vram = 0, amd_vram = 0;
        bool found_xe = false, found_amd = false;
        while (std::getline(in, line)) {
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string key = line.substr(0, colon);
            std::istringstream value(line.substr(colon + 1));
            if (key == "drm-driver") value >> driver;
            else if (key == "drm-pdev") value >> device;
            else if (key == "drm-client-id") value >> client;
            else if (key.rfind("drm-total-vram", 0) == 0 || key == "drm-memory-vram") {
                const bool xe_field = key.rfind("drm-total-vram", 0) == 0;
                uint64_t n = 0;
                std::string unit;
                if (!(value >> n)) continue;
                value >> unit;
                if (unit == "KiB") n *= 1024;
                else if (unit == "MiB") n *= uint64_t{1024} * 1024;
                else if (!unit.empty() && unit != "B") continue;
                if (xe_field) { xe_vram += n; found_xe = true; }
                else { amd_vram += n; found_amd = true; }
            }
        }
        if (device != pci) continue;
        // amdgpu exposes both names for the same allocations; adding them would count every byte twice.
        if ((driver == "xe" && !found_xe) || (driver == "amdgpu" && !found_amd) ||
            (driver != "xe" && driver != "amdgpu")) continue;
        const uint64_t vram = driver == "xe" ? xe_vram : amd_vram;
        if (client.empty()) client = e.path().filename().string();
        clients[client] = std::max(clients[client], vram);
    }
    if (clients.empty()) return false;
    uint64_t total = 0;
    for (const auto& [client, n] : clients) { (void) client; total += n; }
    bytes = (size_t) total;
    return true;
#else
    (void) pci;
    (void) bytes;
    return false;
#endif
}
// The optional contrib-llvm NVIDIA driver API reports this process directly, including its primary context and
// runtime pools. Load it at runtime; the free build has no path through the non-free library.
bool nvml_process_memory(const std::string& pci, size_t& bytes) {
#if defined(__linux__) && defined(STRATA_NVML)
    // nvmlProcessInfo_t as used by nvmlDeviceGetComputeRunningProcesses_v3 (the stable v2 record layout).
    struct Process { unsigned int pid; unsigned long long used; unsigned int gpu_instance, compute_instance; };
    struct Api {
        void* lib = nullptr;
        int (*init)() = nullptr;
        int (*handle)(const char*, void**) = nullptr;
        int (*processes)(void*, unsigned int*, Process*) = nullptr;
        Api() {
            lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (lib == nullptr) return;
            init = reinterpret_cast<decltype(init)>(dlsym(lib, "nvmlInit_v2"));
            handle = reinterpret_cast<decltype(handle)>(dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
            processes = reinterpret_cast<decltype(processes)>(dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
            if (init == nullptr || handle == nullptr || processes == nullptr || init() != 0) processes = nullptr;
        }
    };
    static const Api api;
    if (api.processes == nullptr) return false;
    void* device = nullptr;
    if (api.handle(pci.c_str(), &device) != 0) return false;
    unsigned int count = 0;
    constexpr int kInsufficientSize = 7;
    const int first = api.processes(device, &count, nullptr);
    if (first != 0 && first != kInsufficientSize) return false;
    if (count == 0) return false;
    std::vector<Process> rows(count);
    if (api.processes(device, &count, rows.data()) != 0) return false;
    bool found = false;
    unsigned long long total = 0;
    for (unsigned int i = 0; i < count; ++i) {
        if (rows[i].pid != static_cast<unsigned int>(getpid())) continue;
        if (rows[i].used == ~0ULL || total > ~0ULL - rows[i].used) return false;
        total += rows[i].used;
        found = true;
    }
    if (!found || total > SIZE_MAX) return false;
    bytes = static_cast<size_t>(total);
    return true;
#else
    (void) pci;
    (void) bytes;
    return false;
#endif
}
}  // namespace

bool process_memory(size_t* bytes, const char** source) {
    auto& runtime = rt();
    const size_t live = device_held();
    size_t reported = 0;
    const std::string pci = core::device_info(runtime.ordinal()).pci;
    if (drm_process_memory(pci, reported)) {
        *bytes = std::max(reported, live);
        *source = "fdinfo";
        return true;
    }
    if (nvml_process_memory(pci, reported)) {
        *bytes = std::max(reported, live);
        *source = "nvml";
        return true;
    }
    size_t free = 0, total = 0, short_b = 0;
    if (!mem_info(&free, &total, &short_b)) return false;
    if (auto before = runtime.free_before_context()) {
        // mem_info may cap total at XESTRATA_VRAM_LIMIT_MIB; short_b restores any use above that cap.
        const uint64_t physical = runtime.device().get_info<sycl::info::device::global_mem_size>();
        const uint64_t occupied = (uint64_t) total - free + short_b;
        const uint64_t now_free = physical > occupied ? physical - occupied : 0;
        const uint64_t used = *before > now_free ? *before - now_free : 0;
        // The report can move by a fraction of a MiB as kernels load; round the estimate up, never down.
        *bytes = std::max(live, (size_t) ((used + ((uint64_t{1} << 20) - 1)) & ~((uint64_t{1} << 20) - 1)));
        *source = "delta";
        return true;
    }
    *bytes = std::max(live, total - free + short_b);
    *source = "global";
    return true;
}

namespace {
std::mutex g_pin_mu;
void* g_pin_soft = nullptr;
void* g_pin_hard = nullptr;
void* host_usm(size_t bytes) {
    try {
        return sycl::malloc_host(bytes, rt().context());
    } catch (const std::exception&) { return nullptr; }
}
}  // namespace

void* alloc_host(size_t bytes) {
    try {
        void* p = sycl::malloc_host(bytes, rt().context());
        if (p == nullptr) {   // the hard reserve back, once
            void* hard = nullptr;
            {
                std::lock_guard<std::mutex> lock(g_pin_mu);
                std::swap(hard, g_pin_hard);
            }
            if (hard != nullptr) {
                free(hard);
                std::fprintf(stderr, "xestrata: pinned memory: %zu bytes refused, the reserve given back for them\n", bytes);
                p = sycl::malloc_host(bytes, rt().context());
            }
        }
        if (!p) g_error = "alloc_host: " + std::to_string(bytes) + " bytes refused";
        return p;
    } catch (const std::exception& e) { fail("alloc_host", e); return nullptr; }
}

void pin_reserve_take() {
    uint64_t mib = 0;
    if (const char* e = strata::env_get("PIN_RESERVE_MIB"); e != nullptr && *e != '\0') {
        mib = std::strtoull(e, nullptr, 10);
    } else {
#if defined(_WIN32)
        mib = 640;   // WDDM caps what a process pins for any GPU, Level Zero's and HIP's as CUDA's (#36)
#endif
    }
    if (mib == 0) return;
    std::lock_guard<std::mutex> lock(g_pin_mu);
    if (g_pin_soft != nullptr || g_pin_hard != nullptr) return;
    auto take = [](uint64_t want) -> void* {
        for (uint64_t b = want << 20; b >= (16ull << 20); b /= 2)
            if (void* p = host_usm((size_t) b)) return p;
        return nullptr;
    };
    g_pin_soft = take(mib);
    g_pin_hard = take(std::max<uint64_t>(mib / 4, 64));
}

void pin_reserve_release_soft() {
    void* p = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_pin_mu);
        std::swap(p, g_pin_soft);
    }
    if (p != nullptr) free(p);
}

void pin_reserve_release() {
    pin_reserve_release_soft();
    void* p = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_pin_mu);
        std::swap(p, g_pin_hard);
    }
    if (p != nullptr) free(p);
}

void free(const void* p) {
    if (core::hip_arena::free_if_owned(p)) return;
    {
        std::lock_guard<std::mutex> lock(g_live_mu);
        if (auto it = g_live.find(p); it != g_live.end()) {
            g_live_bytes -= it->second.first;
            g_live_on[it->second.second] -= it->second.first;
            g_live.erase(it);
        }
    }
    // freed by the device that allocated it, whichever is current
    core::Runtime* owner = core::Runtime::owner(p);
    (owner ? *owner : rt()).free(const_cast<void*>(p));
}

void free_batch_synced(int device, const void* const* ptrs, size_t count) {
    if (ptrs == nullptr || count == 0) return;
    std::vector<const void*> to_free;
    to_free.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const void* p = ptrs[i];
        if (p == nullptr) continue;
        if (core::hip_arena::free_if_owned(p)) continue;
        to_free.push_back(p);
    }
    if (to_free.empty()) return;
    {
        std::lock_guard<std::mutex> lock(g_live_mu);
        for (const void* p : to_free) {
            if (auto it = g_live.find(p); it != g_live.end()) {
                g_live_bytes -= it->second.first;
                g_live_on[it->second.second] -= it->second.first;
                g_live.erase(it);
            }
        }
    }
    core::Runtime& fallback = (device >= 0 && device < core::Runtime::count()) ? core::Runtime::at(device) : rt();
    for (const void* p : to_free) {
        core::Runtime* owner = core::Runtime::owner(p);
        (owner ? *owner : fallback).free_synced(const_cast<void*>(p));
    }
}

bool settle_vram_fast(int device, int max_ms, int poll_ms) {
    try {
        core::Runtime& r = (device >= 0 && device < core::Runtime::count()) ? core::Runtime::at(device) : rt();
        return r.settle_vram_bounded(max_ms, poll_ms);
    } catch (const std::exception& e) { return fail("settle_vram_fast", e); }
}

namespace {

// Whether a range mapped again reaches its new memory on the current device, from the copies as from the kernels.
// On AMD GPUs Linux leaves a range's old translations in the GPU's TLB after an unmap (intel/llvm's patch
// hip-virtual-mem-unmap drops them): a copy into the range mapped again lands in the memory it had, which is
// another's by then, and a kernel reads that memory or the new one, by what its TLB still holds.
// Segment A is mapped at a range, written by a copy and read by a kernel, so both have reached the range; A moves to
// a second range and segment B takes its place; a copy into the first range must then be read from it by a kernel,
// and A must still hold its bytes.  Everything is allocated before the unmap: an allocation is a mapping of the
// driver's own, which drops the stale translations and would hide them.
bool vmem_remaps(std::string& why) {
    auto& runtime = rt();
    auto& queue = runtime.compute();
    const size_t gran = vmem_granularity();
    if (gran == 0) { why = "no granularity: " + g_error; return false; }
    const size_t bytes = (65536 + gran - 1) / gran * gran, words = bytes / 4;
    void* v0 = vmem_reserve(bytes);
    void* v1 = vmem_reserve(bytes);
    VmemSegment* a = vmem_new(bytes);
    VmemSegment* b = vmem_new(bytes);
    auto* host = static_cast<uint32_t*>(host_usm(2 * bytes));   // the pattern to write, what was read
    auto* dev = static_cast<uint32_t*>(alloc_device(bytes));
    bool at0 = false, at1 = false;
    auto pattern = [](size_t i, uint32_t salt) { return (uint32_t) i * 2654435761u ^ salt; };
    // what a kernel reads at `va`: every word the pattern of `salt`
    auto reads = [&](const void* va, uint32_t salt) {
        const auto* src = static_cast<const uint32_t*>(va);
        uint32_t* dst = dev;
        runtime.wait(queue.parallel_for(sycl::range<1>(words), [=](sycl::id<1> i) { dst[i] = src[i]; }),
                     "virtual memory check");
        if (!copy(host + words, dev, bytes)) return false;
        for (size_t i = 0; i < words; ++i)
            if (host[words + i] != pattern(i, salt)) return false;
        return true;
    };
    auto writes = [&](void* va, uint32_t salt) {
        for (size_t i = 0; i < words; ++i) host[i] = pattern(i, salt);
        return copy(va, host, bytes);
    };
    // A to the second range, B in its place
    auto moves = [&] {
        if (!device_sync() || !vmem_detach(v0, bytes)) return false;
        at0 = false;
        at1 = vmem_attach(a, v1, bytes);
        if (at1) at0 = vmem_attach(b, v0, bytes);
        return at0;
    };
    bool ok = false;
    try {
        if (v0 != nullptr && v1 != nullptr && a != nullptr && b != nullptr && host != nullptr && dev != nullptr)
            at0 = vmem_attach(a, v0, bytes);
        if (!at0) {
            why = "its memory or its mapping was refused: " + g_error;
        } else if (!writes(v0, 1) || !reads(v0, 1)) {
            why = "a mapped range does not read back what a copy wrote: " + g_error;
        } else if (!moves()) {
            why = "a range was not mapped again: " + g_error;
        } else if (!writes(v0, 2) || !reads(v0, 2) || !reads(v1, 1)) {
            why = "a range mapped again is still reached through the mapping it had (on an AMD GPU: the SYCL runtime "
                  "lacks tools/intel_llvm_build.py's fix hip-virtual-mem-unmap)";
        } else {
            ok = true;
        }
        device_sync();
    } catch (const std::exception& e) { why = e.what(); }
    if (at0) vmem_detach(v0, bytes);
    if (at1) vmem_detach(v1, bytes);
    vmem_delete(a);
    vmem_delete(b);
    if (v0 != nullptr) vmem_free(v0, bytes);
    if (v1 != nullptr) vmem_free(v1, bytes);
    if (host != nullptr) runtime.free(host);
    if (dev != nullptr) free(dev);
    return ok;
}

std::mutex g_vmem_mu;
std::map<int, bool> g_vmem_ok;   // per engine device: vmem_usable's answer, found once

}  // namespace

bool vmem_hip_backend() {
    try { return rt().device().get_backend() == sycl::backend::ext_oneapi_hip; }
    catch (const std::exception&) { return false; }
}

bool backend_is_level_zero() {
    try { return rt().device().get_backend() == sycl::backend::ext_oneapi_level_zero; }
    catch (const std::exception&) { return false; }
}

bool vmem_supported() {
    try { return rt().device().has(sycl::aspect::ext_oneapi_virtual_mem); }
    catch (const std::exception& e) { return fail("vmem_supported", e); }
}

bool vmem_usable() {
    try {
        auto& runtime = rt();
        std::lock_guard<std::mutex> lock(g_vmem_mu);
        if (const auto it = g_vmem_ok.find(runtime.ordinal()); it != g_vmem_ok.end()) return it->second;
        bool ok = runtime.device().has(sycl::aspect::ext_oneapi_virtual_mem);
        if (ok) {
            std::string why;
            ok = vmem_remaps(why);
            if (!ok)
                std::fprintf(stderr, "xestrata: virtual memory is not used on %s: %s. --vram-elastic, --kv-grow and "
                                     "the draft head parked for a prompt do without it\n",
                             runtime.device().get_info<sycl::info::device::name>().c_str(), why.c_str());
        }
        g_vmem_ok[runtime.ordinal()] = ok;
        return ok;
    } catch (const std::exception& e) { return fail("vmem_usable", e); }
}

size_t vmem_granularity() {
    try { return sx::get_mem_granularity(rt().device(), rt().context(), sx::granularity_mode::recommended); }
    catch (const std::exception& e) { fail("vmem_granularity", e); return 0; }
}

void* vmem_reserve(size_t bytes) {
    try { return reinterpret_cast<void*>(sx::reserve_virtual_mem(bytes, rt().context())); }
    catch (const std::exception& e) { fail("vmem_reserve", e); return nullptr; }
}

void vmem_free(void* va, size_t bytes) {
    try { sx::free_virtual_mem(reinterpret_cast<uintptr_t>(va), bytes, rt().context()); }
    catch (const std::exception& e) { fail("vmem_free", e); }
}

VmemSegment* vmem_map(void* va, size_t bytes) {
    try {
        auto* seg = new VmemSegment{sx::physical_mem(rt().device(), rt().context(), bytes)};
        try {
            seg->mem.map(reinterpret_cast<uintptr_t>(va), bytes, sx::address_access_mode::read_write);
        } catch (...) {
            delete seg;
            throw;
        }
        {
            std::lock_guard<std::mutex> lock(g_live_mu);
            g_live[va] = {bytes, rt().ordinal()};
            g_live_bytes += bytes;
            g_live_on[rt().ordinal()] += bytes;
            g_live_peak[rt().ordinal()] = std::max(g_live_peak[rt().ordinal()], g_live_on[rt().ordinal()]);
        }
        return seg;
    } catch (const std::exception& e) { fail("vmem_map", e); return nullptr; }
}

bool vmem_unmap(void* va, size_t bytes, VmemSegment* seg) {
    try { sx::unmap(va, bytes, rt().context()); }
    catch (const std::exception& e) { return fail("vmem_unmap", e); }
    {
        std::lock_guard<std::mutex> lock(g_live_mu);
        if (auto it = g_live.find(va); it != g_live.end()) {
            g_live_bytes -= it->second.first;
            g_live_on[it->second.second] -= it->second.first;
            g_live.erase(it);
        }
    }
    delete seg;
    return true;
}

bool vmem_unmap_returns(void* va, size_t bytes, VmemSegment* seg, bool* returned) {
    size_t before = 0, after = 0, total = 0;
    const bool read = device_sync() && mem_info(&before, &total);
    if (!vmem_unmap(va, bytes, seg)) return false;
    *returned = read && device_sync() && mem_info(&after, &total) && after >= before + bytes / 2;
    return true;
}

VmemSegment* vmem_new(size_t bytes) {
    try { return new VmemSegment{sx::physical_mem(rt().device(), rt().context(), bytes)}; }
    catch (const std::exception& e) { fail("vmem_new", e); return nullptr; }
}

bool vmem_attach(VmemSegment* seg, void* va, size_t bytes) {
    try {
        seg->mem.map(reinterpret_cast<uintptr_t>(va), bytes, sx::address_access_mode::read_write);
        return true;
    } catch (const std::exception& e) { return fail("vmem_attach", e); }
}

bool vmem_detach(void* va, size_t bytes) {
    try {
        sx::unmap(va, bytes, rt().context());
        return true;
    } catch (const std::exception& e) { return fail("vmem_detach", e); }
}

void vmem_delete(VmemSegment* seg) { delete seg; }

bool is_host_usm(const void* p) {
    if (!p) return false;
    if (core::hip_arena::contains(p, nullptr)) return true;
    try {
        const core::Runtime* owner = core::Runtime::owner(p);
        return owner && sycl::get_pointer_type(p, owner->context()) == sycl::usm::alloc::host;
    }
    catch (const std::exception&) { return false; }   // a query the runtime refuses: not host USM (the copy path)
}

bool kernels_read_host(const void* p) {
    if (!p) return false;
    int hip_owner = -1;
    if (core::hip_arena::contains(p, &hip_owner)) return hip_owner == rt().ordinal();
    try { return core::Runtime::owner(p) == &rt() && sycl::get_pointer_type(p, rt().context()) == sycl::usm::alloc::host; }
    catch (const std::exception&) { return false; }
}

bool kernels_read_registered() {
    const auto b = rt().device().get_backend();
    if (b == sycl::backend::ext_oneapi_level_zero) return false;
    if (b == sycl::backend::ext_oneapi_hip) return core::hip_arena::registered_identity_alias();
    return true;
}

bool copies_read_mapped_files() { return rt().device().get_backend() == sycl::backend::ext_oneapi_cuda; }

bool copy(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return true;
    try {
        auto& runtime = rt();
        sycl::event event;
        { core::Runtime::CopyWatch watch(runtime, "synchronous copy", bytes);
          event = runtime.compute().memcpy(dst, src, bytes); }
        runtime.wait(event, "synchronous copy"); return true;
    }
    catch (const std::exception& e) { return fail("copy", e); }
}

bool copy_async(void* dst, const void* src, size_t bytes, Stream s, const char* what, int layer) {
    if (bytes == 0) return true;
    try {
        auto& queue = q(s);
        core::Runtime::CopyWatch watch(rt_of(s), what, bytes, layer);
        queue.memcpy(dst, src, bytes); return true;
    }
    catch (const std::exception& e) { return fail("copy_async", e); }
}

bool copy_async_after(void* dst, const void* src, size_t bytes, Stream s, const Event* after, Event* done) {
    try {
        auto& queue = q(s);
        core::Runtime::CopyWatch watch(rt_of(s), "dependent GPU copy", bytes);
        const sycl::event e = queue.submit([&](sycl::handler& h) {
            if (after != nullptr && after->ev) h.depends_on(*after->ev);
            if (bytes > 0) h.memcpy(dst, src, bytes);
        });
        if (done != nullptr) {
            done->ev = e;
            done->recorded = true;
            done->device = rt_of(s).ordinal();
        }
        return true;
    } catch (const std::exception& e) { return fail("copy_async_after", e); }
}

bool copy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, Stream s) {
    if (width == 0 || height == 0) return true;
    // a kernel rather than ext_oneapi_memcpy2d, which a SYCL graph recording does not accept: the verify window and
    // the drafter record this copy
    try {
        auto& queue = q(s);
        core::record_gpu_launch("copy2d_async", -1, static_cast<int32_t>(std::min<size_t>(height, INT32_MAX)),
                                static_cast<uint32_t>(height), static_cast<uint32_t>(width), 1,
                                0, 0, 0, rt_of(s).ordinal());
        const bool words = ((uintptr_t) dst | (uintptr_t) src | dpitch | spitch | width) % 4 == 0;
        if (words) {
            const size_t w = width / 4, dp = dpitch / 4, sp = spitch / 4;
            auto* d = static_cast<uint32_t*>(dst);
            const auto* x = static_cast<const uint32_t*>(src);
            queue.parallel_for(sycl::range<2>(height, w), [=](sycl::id<2> id) { d[id[0] * dp + id[1]] = x[id[0] * sp + id[1]]; });
        } else {
            auto* d = static_cast<uint8_t*>(dst);
            const auto* x = static_cast<const uint8_t*>(src);
            queue.parallel_for(sycl::range<2>(height, width),
                               [=](sycl::id<2> id) { d[id[0] * dpitch + id[1]] = x[id[0] * spitch + id[1]]; });
        }
        return true;
    } catch (const std::exception& e) { return fail("copy2d_async", e); }
}

bool memset(void* dst, int value, size_t bytes) {
    if (bytes == 0) return true;
    try {
        core::record_gpu_launch("memset", -1, static_cast<int32_t>(std::min<size_t>(bytes, INT32_MAX)),
                                0, 0, 0, 0, 0, 0, rt().ordinal());
        rt().wait(memset_pieces(rt().compute(), dst, value, bytes), "synchronous memset");
        return true;
    }
    catch (const std::exception& e) { return fail("memset", e); }
}

bool memset_async(void* dst, int value, size_t bytes, Stream s) {
    if (bytes == 0) return true;
    try {
        core::record_gpu_launch("memset_async", -1, static_cast<int32_t>(std::min<size_t>(bytes, INT32_MAX)),
                                0, 0, 0, 0, 0, 0, rt_of(s).ordinal());
        memset_pieces(q(s), dst, value, bytes);
        return true;
    }
    catch (const std::exception& e) { return fail("memset_async", e); }
}

bool mem_info(size_t* free_bytes, size_t* total_bytes, size_t* short_bytes) {
    try {
        const auto& d = rt().device();
        uint64_t free = 0;
        if (!core::device_free_memory(d, free)) {
            g_error = "mem_info: the device does not report free memory (set ZES_ENABLE_SYSMAN=1)";
            return false;
        }
        uint64_t total = d.get_info<sycl::info::device::global_mem_size>(), margin = 0;
        if (core::integrated_gpu(d)) core::apply_uma_limit(free, total);   // its memory is the system RAM
        else if (d.has(sycl::aspect::ext_intel_pci_address)) {
            std::string pci = d.get_info<sycl::ext::intel::info::device::pci_address>();
            for (auto& c : pci) c = (char) std::tolower((unsigned char) c);
            core::apply_os_budget(pci, free);
            margin = core::unreported_vram_margin(pci, total);
        }
        size_t held = 0;
        {
            std::lock_guard<std::mutex> lock(g_live_mu);
            if (auto it = g_live_on.find(rt().ordinal()); it != g_live_on.end()) held = it->second;
        }
        // i915 reports an A380's free memory as all of its 5783 MiB however much is allocated (2026-11-03), so the
        // expert cache was sized past the card, and i915 took the allocations past it and lost their contents (a GPU
        // hang, a router reading garbage, OUT_OF_HOST_MEMORY at the next submission).  There the free memory is the
        // total less what this process holds and the runtime's and the driver's own (unreported_vram_margin).  Not
        // elsewhere: the B70 reports its total 1.7 GiB under its 32 GiB and its free memory from the 32 GiB, which
        // the cache has used
        if (margin > 0) free = std::min<uint64_t>(free, total > held + margin ? total - held - margin : 0);
        uint64_t short_b = 0;
        core::apply_vram_limit(free, total, held, &short_b);
        if (free_bytes) *free_bytes = (size_t) free;
        if (short_bytes) *short_bytes = (size_t) short_b;
        if (total_bytes) *total_bytes = (size_t) total;
        return true;
    } catch (const std::exception& e) { return fail("mem_info", e); }
}

bool device_speed(int device, int* units, int* khz) {
    try {
        const auto& d = core::Runtime::at(device < 0 ? core::current_device() : device).device();
        *units = (int) d.get_info<sycl::info::device::max_compute_units>();
        *khz = (int) d.get_info<sycl::info::device::max_clock_frequency>() * 1000;
        return true;
    } catch (const std::exception& e) { return fail("device_speed", e); }
}

bool host_register(void* p, size_t bytes) {
    try { sx::prepare_for_device_copy(p, bytes, rt().context()); return true; }
    catch (const std::exception& e) { return fail("host_register", e); }
}

bool host_register_on(int device, void* p, size_t bytes) {
    try { sx::prepare_for_device_copy(p, bytes, core::Runtime::at(device).context()); return true; }
    catch (const std::exception& e) { return fail("host_register_on", e); }
}

bool peer_access(int a, int b) {
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        if (a == b || a < 0 || b < 0 || a >= core::Runtime::count() || b >= core::Runtime::count()) return false;
        sycl::device da = core::Runtime::at(a).device();   // a copy: ext_oneapi_can_access_peer is not const
        const sycl::device& db = core::Runtime::at(b).device();
        if (da.get_backend() != db.get_backend()) return false;
        return da.ext_oneapi_can_access_peer(db, sycl::ext::oneapi::peer_access::access_supported);
    } catch (const std::exception&) {
        return false;   // the backend does not answer the query: no peer access
    }
#else
    (void) a;
    (void) b;
    return false;
#endif
}

bool enable_peer_access(int src, int dst) {
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        if (src == dst || src < 0 || dst < 0 || src >= core::Runtime::count() || dst >= core::Runtime::count()) {
            g_error = "enable_peer_access: invalid or identical device ordinals";
            return false;
        }
        if (!same_backend(src, dst) || !peer_access(src, dst) || !peer_access(dst, src)) {
            g_error = "enable_peer_access: bidirectional peer access unsupported";
            return false;
        }
        auto& rsrc = core::Runtime::at(src);
        auto& rdst = core::Runtime::at(dst);
        const PeerKey key{src, dst, rsrc.context_gen(), rdst.context_gen()};
        std::lock_guard<std::mutex> lock(g_peer_mu);
        int& ref = g_peer_refs[key];
        if (ref == 0) {
            sycl::device da = rsrc.device();
            da.ext_oneapi_enable_peer_access(rdst.device());
        }
        ++ref;
        return true;
    } catch (const std::exception& e) { return fail("enable_peer_access", e); }
#else
    (void) src;
    (void) dst;
    g_error = "enable_peer_access: SYCL_EXT_ONEAPI_PEER_ACCESS not supported by toolchain";
    return false;
#endif
}

bool disable_peer_access(int src, int dst) {
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        if (src == dst || src < 0 || dst < 0 || src >= core::Runtime::count() || dst >= core::Runtime::count()) {
            g_error = "disable_peer_access: invalid device ordinals";
            return false;
        }
        auto& rsrc = core::Runtime::at(src);
        auto& rdst = core::Runtime::at(dst);
        const PeerKey key{src, dst, rsrc.context_gen(), rdst.context_gen()};
        std::lock_guard<std::mutex> lock(g_peer_mu);
        auto it = g_peer_refs.find(key);
        if (it == g_peer_refs.end() || it->second <= 0) {
            g_error = "disable_peer_access: reference count underflow";
            return false;
        }
        --it->second;
        if (it->second == 0) {
            g_peer_refs.erase(it);
            sycl::device da = rsrc.device();
            da.ext_oneapi_disable_peer_access(rdst.device());
        }
        return true;
    } catch (const std::exception& e) { return fail("disable_peer_access", e); }
#else
    (void) src;
    (void) dst;
    return false;
#endif
}

bool copy_peer_async(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes, Stream s, const char* what,
                     int layer) {
    if (bytes == 0) return true;
    try {
        if (src_dev == dst_dev || src_dev < 0 || dst_dev < 0 || src_dev >= core::Runtime::count() ||
            dst_dev >= core::Runtime::count()) {
            g_error = "copy_peer_async: invalid device ordinals";
            return false;
        }
        if (dst == nullptr || src == nullptr) {
            g_error = "copy_peer_async: null pointer";
            return false;
        }
        auto& rsrc = core::Runtime::at(src_dev);
        auto& rdst = core::Runtime::at(dst_dev);
        if (rsrc.device().get_backend() != rdst.device().get_backend()) {
            g_error = "copy_peer_async: cross-backend peer copy forbidden";
            return false;
        }
        {
            const PeerKey key{src_dev, dst_dev, rsrc.context_gen(), rdst.context_gen()};
            std::lock_guard<std::mutex> lock(g_peer_mu);
            auto it = g_peer_refs.find(key);
            if (it == g_peer_refs.end() || it->second <= 0) {
                g_error = "copy_peer_async: peer access not enabled for directed pair";
                return false;
            }
        }
        sycl::queue& queue = s != nullptr ? *static_cast<sycl::queue*>(s) : rsrc.compute();
        auto& owner = core::Runtime::of_queue(queue);
        if (owner.ordinal() != src_dev) {
            g_error = "copy_peer_async: stream does not belong to source device";
            return false;
        }
        core::Runtime::CopyWatch watch(owner, what, bytes, layer);
        queue.memcpy(dst, src, bytes);
        return true;
    } catch (const std::exception& e) { return fail("copy_peer_async", e); }
}

bool same_backend(int a, int b) {
    try { return core::Runtime::at(a).device().get_backend() == core::Runtime::at(b).device().get_backend(); }
    catch (const std::exception& e) { return fail("same_backend", e); }
}

std::string device_name(int device) {
    try { return core::Runtime::at(device).device().get_info<sycl::info::device::name>(); }
    catch (const std::exception& e) { fail("device_name", e); return {}; }
}

bool host_unregister_on(int device, void* p) {
    try { sx::release_from_device_copy(p, core::Runtime::at(device).context()); return true; }
    catch (const std::exception& e) { return fail("host_unregister_on", e); }
}

bool host_unregister(void* p) {
    try { sx::release_from_device_copy(p, rt().context()); return true; }
    catch (const std::exception& e) { return fail("host_unregister", e); }
}

bool launch_host(Stream s, std::function<void()> fn) {
    try {
        q(s).submit([&](sycl::handler& h) { h.host_task([fn = std::move(fn)] { fn(); }); });
        return true;
    } catch (const std::exception& e) { return fail("launch_host", e); }
}

bool event_create(Event** e, bool timing) {
    *e = new Event();
    (*e)->timing = timing;
    return true;
}

void event_destroy(Event* e) { delete e; }

bool event_record(Event* e, Stream s) {
    if (e == nullptr) { g_error = "event_record: null event"; return false; }
    // an event without timing is a barrier where the runtime measured timestamps to slow the waits (measure_marks)
    try {
        auto& queue = q(s);
        auto& owner = rt_of(s);
        e->ev = e->timing || !owner.marks_by_barrier() ? sx::submit_profiling_tag(queue)
                                                       : queue.ext_oneapi_submit_barrier();
        e->recorded = true;
        e->device = owner.ordinal();
        return true;
    }
    catch (const std::exception& ex) {
        e->ev.reset();
        e->recorded = false;
        e->device = -1;
        return fail("event_record", ex);
    }
}

bool event_recorded(const Event* e) { return e != nullptr && e->recorded && e->ev.has_value(); }

void event_reset(Event* e) {
    if (e == nullptr) return;
    e->ev.reset();
    e->recorded = false;
    e->device = -1;
}

Status event_status(const Event* e) {
    if (!event_recorded(e)) {
        g_error = "event_status: event was not recorded";
        return Status::Failed;
    }
    try {
        return e->ev->get_info<sycl::info::event::command_execution_status>() ==
               sycl::info::event_command_status::complete ? Status::Done : Status::Pending;
    } catch (const std::exception& ex) { return fail_query("event query", ex); }
}

bool event_query(const Event* e) { return event_status(e) == Status::Done; }

bool event_sync(const Event* e) {
    if (!event_recorded(e)) {
        g_error = "event_sync: event was not recorded";
        return false;
    }
    try {
        core::Runtime& owner = (e->device >= 0 && e->device < core::Runtime::count())
                                   ? core::Runtime::at(e->device)
                                   : rt();
        owner.wait(*e->ev, "event sync");
        return true;
    }
    catch (const std::exception& ex) { return fail("event_sync", ex); }
}

bool stream_wait_event(Stream s, const Event* e) {
    if (!event_recorded(e)) return true;
    try { q(s).ext_oneapi_submit_barrier({*e->ev}); return true; }
    catch (const std::exception& ex) { return fail("stream_wait_event", ex); }
}

bool event_elapsed_ms(float* ms, const Event* from, const Event* to) {
    if (!from->ev || !to->ev) { g_error = "event_elapsed_ms: an event was not recorded"; return false; }
    if (!from->timing || !to->timing) { g_error = "event_elapsed_ms: an event was not created for timing"; return false; }
    try {
        const auto a = from->ev->get_profiling_info<sycl::info::event_profiling::command_end>();
        const auto b = to->ev->get_profiling_info<sycl::info::event_profiling::command_end>();
        *ms = (float) ((double) (int64_t) (b - a) / 1e6);
        return true;
    } catch (const std::exception& ex) { return fail("event_elapsed_ms", ex); }
}

bool begin_capture(Stream s) {
    try {
        auto& queue = q(s);
        std::lock_guard<std::mutex> lock(g_capture_mutex);
        if (g_captures.count(&queue)) { g_error = "begin_capture: the stream is already recording"; return false; }
        auto it = g_captures.emplace(&queue, sx::command_graph<sx::graph_state::modifiable>(queue.get_context(),
                                                                                             queue.get_device())).first;
        it->second.begin_recording(queue);
        return true;
    } catch (const std::exception& e) { return fail("begin_capture", e); }
}

bool end_capture(Stream s, Graph** out) {
    *out = nullptr;
    try {
        auto& queue = q(s);
        std::lock_guard<std::mutex> lock(g_capture_mutex);
        auto it = g_captures.find(&queue);
        if (it == g_captures.end()) { g_error = "end_capture: the stream is not recording"; return false; }
        auto graph = std::move(it->second);
        g_captures.erase(it);
        graph.end_recording(queue);
        const size_t nodes = graph.get_nodes().size();
        if (nodes == 0) { g_error = "end_capture: the recording holds ZERO nodes - the body submitted nothing"; return false; }
        *out = new Graph{graph.finalize(), nodes};
        return true;
    } catch (const std::exception& e) { return fail("end_capture", e); }
}

void abandon_capture(Stream s) {
    try {
        auto& queue = q(s);
        std::lock_guard<std::mutex> lock(g_capture_mutex);
        auto it = g_captures.find(&queue);
        if (it == g_captures.end()) return;
        const auto graph = it->second;
        for (auto b = g_captures.begin(); b != g_captures.end();) {   // the queue and its open branches
            if (b->second == graph) {
                b->second.end_recording(*const_cast<sycl::queue*>(b->first));
                b = g_captures.erase(b);
            } else {
                ++b;
            }
        }
    } catch (const std::exception& e) { fail("abandon_capture", e); }
}

bool stream_fork(Stream from, Stream to) {
    try {
        auto& a = q(from);
        auto& b = q(to);
        {
            std::lock_guard<std::mutex> lock(g_capture_mutex);
            auto it = g_captures.find(&a);
            if (it != g_captures.end()) {
                if (g_captures.count(&b)) { g_error = "stream_fork: the branch is already recording"; return false; }
                auto graph = it->second;   // a handle: the branch records into the same graph
                graph.begin_recording(b);
                g_captures.emplace(&b, graph);
            }
        }
        const sycl::event e = a.ext_oneapi_submit_barrier();
        b.ext_oneapi_submit_barrier({e});
        return true;
    } catch (const std::exception& e) { return fail("stream_fork", e); }
}

bool stream_join(Stream into, Stream from) {
    try {
        auto& a = q(into);
        auto& b = q(from);
        const sycl::event e = b.ext_oneapi_submit_barrier();
        a.ext_oneapi_submit_barrier({e});
        std::lock_guard<std::mutex> lock(g_capture_mutex);
        auto it = g_captures.find(&b);
        if (it != g_captures.end()) {
            it->second.end_recording(b);
            g_captures.erase(it);
        }
        return true;
    } catch (const std::exception& e) { return fail("stream_join", e); }
}

bool is_capturing(Stream s) {
    try {
        auto& queue = q(s);
        std::lock_guard<std::mutex> lock(g_capture_mutex);
        return g_captures.count(&queue) != 0;
    } catch (const std::exception& e) { return fail("is_capturing", e); }
}

bool graph_launch(const Graph* g, Stream s, Event* done) {
    if (!g) { g_error = "graph_launch: null graph"; return false; }
    try {
        core::record_gpu_launch("graph_launch", -1, static_cast<int32_t>(std::min<size_t>(g->nodes, INT32_MAX)),
                                static_cast<uint32_t>(g->nodes), 1, 1, 0, 0, 0, rt_of(s).ordinal());
        const sycl::event ev = q(s).ext_oneapi_graph(g->exec);
        if (done != nullptr) {
            done->ev = ev;
            done->recorded = true;
            done->device = rt_of(s).ordinal();
        }
        return true;
    }
    catch (const std::exception& e) { return fail("graph_launch", e); }
}

bool graph_branches_may_wait_for_host() {
    // HIP launches a graph without branches as one batch of packets, one with branches a node at a time from the
    // launching thread: a verify window with the mixer's side branches hung there on an RX 9060 XT, its launch
    // waiting for the kernel-argument ring behind the window's first wait for the CPU's rows (2026-11-16)
    return rt().device().get_backend() != sycl::backend::ext_oneapi_hip;
}

size_t graph_nodes(const Graph* g) { return g ? g->nodes : 0; }

void graph_destroy(Graph* g) {
    if (!g) return;
    try { rt().finish(); } catch (const std::exception& e) { fail("graph_destroy", e); }
    delete g;
}

}  // namespace strata::gpu
