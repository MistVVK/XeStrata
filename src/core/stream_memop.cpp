// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/stream_memop.cpp - hardware stream memory operations (write/wait) across CUDA, HIP, and Level Zero.
//
// Replaces 1-thread spinning wait kernels (wait_flag_ge) and 1-thread flag-store kernels (mapped_flag_store) with
// command-processor memory ops where the backend and driver pass a startup self-test:
//   - CUDA (contrib-llvm): cuStreamWriteValue32_v2 / cuStreamWaitValue32_v2 (plain queues and SYCL graphs via
//     cuStreamBeginCaptureToGraph; V2 works without the deprecated V1 attribute / NVreg_EnableStreamMemOPs;
//     CU_STREAM_WAIT_VALUE_FLUSH is added when CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES is reported).
//   - HIP: hipStreamWriteValue32 / hipStreamWaitValue32 are implemented and pass the standalone self-test when forced
//     with XESTRATA_STREAM_MEMOP=1, but are left off in auto mode.  Measured on RX 9060 XT (gfx1200, ROCm 10.1,
//     Qwen3.8-Flash-Next IQ3_XXS --spec 4):
//       1. hipStreamWaitValue32 has no remote-write/GPU L2 flush flag and caused token divergence at token 20 even
//          with --adapt-every 0 (pcie=kernel);
//       2. capturing native commands into a HIP graph wraps them in hipGraphAddChildGraphNode, regressing decode by
//          -17.0% on pcie=kernel (--adapt-every 0: 37.60 -> 31.21 tok/s) and -7.9% on pcie=dma (39.60 -> 36.49 tok/s).
//   - Level Zero: zexCommandListAppendWriteToMemory / zexCommandListAppendWaitOnMemory on immediate in-order command
//     lists (plain queues, with ZEX_MEM_ACTION_SCOPE_FLAG_DEVICE | HOST).  Graph mode is left off on Level Zero
//     because intel/llvm's Level Zero v2 UR adapter (urCommandBufferAppendNativeCommandExp) holds a non-recursive
//     commandListManager lock while invoking the native callback, which deadlocks if the callback calls
//     ext_codeplay_get_native_graph (urCommandBufferGetNativeHandleExp).
//
// Driver entry points are resolved dynamically from the libraries the SYCL runtime has already loaded (no vendor SDK
// headers required; the free build compiles without any CUDA symbol lookup).
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU core_stream_memop
#include "strata/kernels/device_arch_tag.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/spin_wait.hpp"

#include <sycl/detail/backend_traits_cuda.hpp>
#include <sycl/detail/backend_traits_hip.hpp>
#include <sycl/detail/backend_traits_level_zero.hpp>
#include <sycl/ext/oneapi/backend/hip.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::gpu {
namespace {

namespace sx = sycl::ext::oneapi::experimental;

enum class EnvMode { Off, Auto, Force };

EnvMode env_mode() {
    static const EnvMode mode = [] {
        const char* v = strata::env_get("STREAM_MEMOP");
        if (v == nullptr || *v == '\0') return EnvMode::Auto;
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false" || s == "no") return EnvMode::Off;
        if (s == "1" || s == "on" || s == "true" || s == "yes") return EnvMode::Force;
        return EnvMode::Auto;
    }();
    return mode;
}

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

// ---------------------------------------------------------------- CUDA (contrib-llvm only)

#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA
constexpr int kCuAttrCanUseStreamMemOpsV1 = 92;
constexpr int kCuAttrCanFlushRemoteWrites = 98;
constexpr unsigned int kCuWriteDefault = 0u;
constexpr unsigned int kCuWaitGeq = 0u;
constexpr unsigned int kCuWaitFlush = 1u << 30;
constexpr int kCuCaptureGlobal = 0;

struct CudaApi {
    int (*device_attr)(int*, int, CUdevice) = nullptr;
    int (*ctx_retain)(CUcontext*, CUdevice) = nullptr;
    int (*ctx_push)(CUcontext) = nullptr;
    int (*ctx_pop)(CUcontext*) = nullptr;
    int (*host_dev_ptr)(CUdeviceptr*, void*, unsigned int) = nullptr;
    int (*write32)(CUstream, CUdeviceptr, uint32_t, unsigned int) = nullptr;
    int (*wait32)(CUstream, CUdeviceptr, uint32_t, unsigned int) = nullptr;
    int (*cap_begin)(CUstream, CUgraph, const void*, const void*, size_t, int) = nullptr;
    int (*cap_end)(CUstream, CUgraph*) = nullptr;
    bool has_v2 = false;

    bool memop_ok() const { return device_attr != nullptr && write32 != nullptr && wait32 != nullptr; }
    bool capture_ok() const { return cap_begin != nullptr && cap_end != nullptr; }
};

const CudaApi& cuda_api() {
    static const CudaApi api = [] {
        CudaApi r;
#if defined(_WIN32)
        void* h = open_loaded("nvcuda.dll");
#else
        void* h = open_loaded("libcuda.so.1");
        if (h == nullptr) h = open_loaded("libcuda.so");
#endif
        if (h == nullptr) return r;
        r.device_attr = reinterpret_cast<decltype(r.device_attr)>(find_sym(h, "cuDeviceGetAttribute"));
        r.ctx_retain = reinterpret_cast<decltype(r.ctx_retain)>(find_sym(h, "cuDevicePrimaryCtxRetain"));
        r.ctx_push = reinterpret_cast<decltype(r.ctx_push)>(find_sym(h, "cuCtxPushCurrent_v2"));
        r.ctx_pop = reinterpret_cast<decltype(r.ctx_pop)>(find_sym(h, "cuCtxPopCurrent_v2"));
        r.host_dev_ptr = reinterpret_cast<decltype(r.host_dev_ptr)>(find_sym(h, "cuMemHostGetDevicePointer_v2"));
        auto w_v2 = reinterpret_cast<decltype(r.write32)>(find_sym(h, "cuStreamWriteValue32_v2"));
        auto r_v2 = reinterpret_cast<decltype(r.wait32)>(find_sym(h, "cuStreamWaitValue32_v2"));
        r.has_v2 = w_v2 != nullptr && r_v2 != nullptr;
        r.write32 = w_v2 != nullptr ? w_v2 : reinterpret_cast<decltype(r.write32)>(find_sym(h, "cuStreamWriteValue32"));
        r.wait32 = r_v2 != nullptr ? r_v2 : reinterpret_cast<decltype(r.wait32)>(find_sym(h, "cuStreamWaitValue32"));
        r.cap_begin = reinterpret_cast<decltype(r.cap_begin)>(find_sym(h, "cuStreamBeginCaptureToGraph"));
        r.cap_end = reinterpret_cast<decltype(r.cap_end)>(find_sym(h, "cuStreamEndCapture"));
        return r;
    }();
    return api;
}

struct CudaCtxGuard {
    bool pushed = false;
    CudaCtxGuard(const CudaApi& api, CUcontext ctx) {
        if (ctx != nullptr && api.ctx_push != nullptr && api.ctx_pop != nullptr && api.ctx_push(ctx) == 0)
            pushed = true;
    }
    ~CudaCtxGuard() {
        if (pushed) {
            CUcontext prev = nullptr;
            cuda_api().ctx_pop(&prev);
        }
    }
    CudaCtxGuard(const CudaCtxGuard&) = delete;
    CudaCtxGuard& operator=(const CudaCtxGuard&) = delete;
};

CUdeviceptr cuda_ptr(const CudaApi& api, void* mapped_ptr) {
    CUdeviceptr dp = 0;
    if (api.host_dev_ptr != nullptr && api.host_dev_ptr(&dp, mapped_ptr, 0u) == 0 && dp != 0) return dp;
    return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(mapped_ptr));
}
#endif

// ---------------------------------------------------------------- HIP

constexpr int kHipAttrCanUseStreamWaitValue = 10013;
constexpr unsigned int kHipWaitGte = 0u;
constexpr int kHipCaptureGlobal = 0;

struct HipApi {
    int (*device_attr)(int*, int, HIPdevice) = nullptr;
    int (*get_dev)(int*) = nullptr;
    int (*set_dev)(int) = nullptr;
    int (*host_dev_ptr)(void**, void*, unsigned int) = nullptr;
    int (*write32)(HIPstream, void*, uint32_t, unsigned int) = nullptr;
    int (*wait32)(HIPstream, void*, uint32_t, unsigned int, uint32_t) = nullptr;
    int (*cap_begin)(HIPstream, HIPGraph, const void*, const void*, size_t, int) = nullptr;
    int (*cap_end)(HIPstream, HIPGraph*) = nullptr;

    bool memop_ok() const { return device_attr != nullptr && write32 != nullptr && wait32 != nullptr; }
    bool capture_ok() const { return cap_begin != nullptr && cap_end != nullptr; }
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
        for (const char* n : {"libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.10"}) {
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
        r.device_attr = reinterpret_cast<decltype(r.device_attr)>(sym("hipDeviceGetAttribute"));
        r.get_dev = reinterpret_cast<decltype(r.get_dev)>(sym("hipGetDevice"));
        r.set_dev = reinterpret_cast<decltype(r.set_dev)>(sym("hipSetDevice"));
        r.host_dev_ptr = reinterpret_cast<decltype(r.host_dev_ptr)>(sym("hipHostGetDevicePointer"));
        r.write32 = reinterpret_cast<decltype(r.write32)>(sym("hipStreamWriteValue32"));
        r.wait32 = reinterpret_cast<decltype(r.wait32)>(sym("hipStreamWaitValue32"));
        r.cap_begin = reinterpret_cast<decltype(r.cap_begin)>(sym("hipStreamBeginCaptureToGraph"));
        r.cap_end = reinterpret_cast<decltype(r.cap_end)>(sym("hipStreamEndCapture"));
        return r;
    }();
    return api;
}

struct HipDevGuard {
    int prev = -1;
    bool restore = false;
    HipDevGuard(const HipApi& api, HIPdevice dev) {
        if (dev < 0 || api.get_dev == nullptr || api.set_dev == nullptr) return;
        if (api.get_dev(&prev) == 0 && prev != dev && api.set_dev(dev) == 0) restore = true;
    }
    ~HipDevGuard() {
        if (restore) hip_api().set_dev(prev);
    }
    HipDevGuard(const HipDevGuard&) = delete;
    HipDevGuard& operator=(const HipDevGuard&) = delete;
};

void* hip_ptr(const HipApi& api, void* mapped_ptr) {
    void* dp = nullptr;
    if (api.host_dev_ptr != nullptr && api.host_dev_ptr(&dp, mapped_ptr, 0u) == 0 && dp != nullptr) return dp;
    return mapped_ptr;
}

// ---------------------------------------------------------------- Level Zero (zex_cmdlist.h / zex_common.h)

constexpr uint32_t kZexScopeDeviceHost = (1u << 1) | (1u << 2);   // ZEX_MEM_ACTION_SCOPE_FLAG_DEVICE | HOST
constexpr uint32_t kZexWaitGeq = 1u << 3;                          // ZEX_WAIT_ON_MEMORY_FLAG_GREATER_THAN_EQUAL

struct ZexWaitOnMemDesc {
    uint32_t actionFlag;
    uint32_t waitScope;
};

struct ZexWriteToMemDesc {
    uint32_t writeScope;
};

using ZexWaitFn = int32_t (*)(ze_command_list_handle_t, ZexWaitOnMemDesc*, void*, uint32_t,
                                               ze_event_handle_t);
using ZexWriteFn = int32_t (*)(ze_command_list_handle_t, ZexWriteToMemDesc*, void*, uint64_t);

struct ZeDriverExt {
    int32_t (*get_ext)(ze_driver_handle_t, const char*, void**) = nullptr;
};

const ZeDriverExt& ze_driver_ext() {
    static const ZeDriverExt api = [] {
        ZeDriverExt r;
#if defined(_WIN32)
        void* h = open_loaded("ze_loader.dll");
#else
        void* h = open_loaded("libze_loader.so.1");
#endif
        if (h == nullptr) return r;
        r.get_ext = reinterpret_cast<decltype(r.get_ext)>(find_sym(h, "zeDriverGetExtensionFunctionAddress"));
        return r;
    }();
    return api;
}

// ---------------------------------------------------------------- Per-device capability + raw submission

struct DeviceCaps {
    sycl::backend backend = sycl::backend::opencl;
    bool plain_write = false;
    uint64_t coherent_spin_ns = 0;
    bool plain_wait = false;
    bool graph_write = false;
    bool graph_wait = false;
#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA
    CUcontext cu_ctx = nullptr;
    unsigned int cu_wait_flags = kCuWaitGeq;
#endif
    HIPdevice hip_dev = 0;
    ZexWriteFn zex_write = nullptr;
    ZexWaitFn zex_wait = nullptr;
};

bool coherent_spin_enabled() {
    static const bool on = strata::env_auto("COHERENT_SPIN") != 0;
    return on;
}

bool raw_write64(sycl::queue& q, const DeviceCaps& caps, uint64_t* addr, uint64_t value) {
    // This native command has a host-scope flush and an actual 64-bit store on an immediate list.
    // Do not infer the same guarantees from the general 32-bit stream-memop capability.
    if (caps.zex_write == nullptr) return false;
    const auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q);
    const auto* cl = std::get_if<ze_command_list_handle_t>(&native);
    if (cl == nullptr || *cl == nullptr) return false;
    ZexWriteToMemDesc desc{kZexScopeDeviceHost};
    return caps.zex_write(*cl, &desc, addr, value) == 0;
}

// Low-level backend submit (no capability gating; used by both the startup self-test and the public API).
bool raw_submit(sycl::queue& q, const DeviceCaps& caps, bool is_wait, void* mapped_ptr, uint32_t value) {
    const bool rec = q.ext_oneapi_get_state() == sx::queue_state::recording;
    switch (caps.backend) {
#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA
    case sycl::backend::ext_oneapi_cuda: {
        const CudaApi& api = cuda_api();
        if (!api.memop_ok() || (rec && !api.capture_ok())) return false;
        const CUcontext ctx = caps.cu_ctx;
        const unsigned int wait_flags = caps.cu_wait_flags;
        q.submit([=](sycl::handler& h) {
            h.ext_codeplay_enqueue_native_command([=](const sycl::interop_handle& ih) {
                const CudaApi& dr = cuda_api();
                const bool in_g = ih.ext_codeplay_has_graph();
                // UR CUDA command_buffer does not push a ScopedContext around pfnNativeCommand.
                CudaCtxGuard cg(dr, in_g ? ctx : nullptr);
                const CUstream cs = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
                CUgraph g = in_g ? ih.ext_codeplay_get_native_graph<sycl::backend::ext_oneapi_cuda>() : nullptr;
                const CUdeviceptr dp = cuda_ptr(dr, mapped_ptr);
                if (in_g && g != nullptr &&
                    dr.cap_begin(cs, g, nullptr, nullptr, 0, kCuCaptureGlobal) != 0)
                    throw std::runtime_error("cuStreamBeginCaptureToGraph failed");
                const int rc = is_wait ? dr.wait32(cs, dp, value, wait_flags)
                                       : dr.write32(cs, dp, value, kCuWriteDefault);
                if (in_g && g != nullptr) {
                    const int ec = dr.cap_end(cs, &g);
                    if (ec != 0 && rc == 0) throw std::runtime_error("cuStreamEndCapture failed");
                }
                if (rc != 0)
                    throw std::runtime_error(std::string(is_wait ? "cuStreamWaitValue32" : "cuStreamWriteValue32") +
                                             " failed (" + std::to_string(rc) + ")");
            });
        });
        return true;
    }
#endif
    case sycl::backend::ext_oneapi_hip: {
        const HipApi& api = hip_api();
        if (!api.memop_ok() || (rec && !api.capture_ok())) return false;
        const HIPdevice hdev = caps.hip_dev;
        q.submit([=](sycl::handler& h) {
            h.ext_codeplay_enqueue_native_command([=](const sycl::interop_handle& ih) {
                const HipApi& dr = hip_api();
                const bool in_g = ih.ext_codeplay_has_graph();
                // UR HIP command_buffer does not switch active device around pfnNativeCommand.
                HipDevGuard dg(dr, in_g ? hdev : -1);
                const HIPstream hs = ih.get_native_queue<sycl::backend::ext_oneapi_hip>();
                HIPGraph g = in_g ? ih.ext_codeplay_get_native_graph<sycl::backend::ext_oneapi_hip>() : nullptr;
                void* dp = hip_ptr(dr, mapped_ptr);
                if (in_g && g != nullptr &&
                    dr.cap_begin(hs, g, nullptr, nullptr, 0, kHipCaptureGlobal) != 0)
                    throw std::runtime_error("hipStreamBeginCaptureToGraph failed");
                const int rc = is_wait ? dr.wait32(hs, dp, value, kHipWaitGte, 0xFFFFFFFFu)
                                       : dr.write32(hs, dp, value, 0u);
                if (in_g && g != nullptr) {
                    const int ec = dr.cap_end(hs, &g);
                    if (ec != 0 && rc == 0) throw std::runtime_error("hipStreamEndCapture failed");
                }
                if (rc != 0)
                    throw std::runtime_error(std::string(is_wait ? "hipStreamWaitValue32" : "hipStreamWriteValue32") +
                                             " failed (" + std::to_string(rc) + ")");
            });
        });
        return true;
    }
    case sycl::backend::ext_oneapi_level_zero: {
        if (rec) return false;   // UR L0 v2 deadlocks on ext_codeplay_get_native_graph inside native commands
        if (is_wait ? (caps.zex_wait == nullptr) : (caps.zex_write == nullptr)) return false;
        const auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q);
        const auto* cl = std::get_if<ze_command_list_handle_t>(&native);
        if (cl == nullptr || *cl == nullptr) return false;
        int32_t rc = 0;
        if (is_wait) {
            ZexWaitOnMemDesc desc{kZexWaitGeq, kZexScopeDeviceHost};
            rc = caps.zex_wait(*cl, &desc, mapped_ptr, value, nullptr);
        } else {
            ZexWriteToMemDesc desc{kZexScopeDeviceHost};
            rc = caps.zex_write(*cl, &desc, mapped_ptr, static_cast<uint64_t>(value));
        }
        return rc == 0;
    }
    default:
        return false;
    }
}

bool wait_flag_until(const uint32_t* h_ptr, uint32_t want, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (__atomic_load_n(h_ptr, __ATOMIC_ACQUIRE) >= want) return true;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return __atomic_load_n(h_ptr, __ATOMIC_ACQUIRE) >= want;
}

constexpr int kProbePayloadWords = 64;

uint32_t probe_payload_word(uint32_t round, int idx) {
    return round * 0x9E3779B1u ^ (static_cast<uint32_t>(idx) * 0x85EBCA6Bu + 0xC2B2AE35u);
}

uint32_t probe_payload_hash(uint32_t round) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < kProbePayloadWords; ++i) h = (h ^ probe_payload_word(round, i)) * 16777619u;
    return h;
}

void write_probe_payload(uint32_t* h_pay, uint32_t round) {
    for (int i = 0; i < kProbePayloadWords; ++i) h_pay[i] = probe_payload_word(round, i);
    std::atomic_thread_fence(std::memory_order_release);
}

// Reads reused host-mapped memory with volatile loads and NO system acquire fence (matching copy_i32_from_mapped /
// copy_from_mapped in elementwise.cpp).  If the preceding stream wait did not make host writes visible to GPU shader
// loads (e.g. missing L2 invalidate/remote-write flush), a later round reads stale data from the previous round.
void enqueue_payload_hash(sycl::queue& q, const uint32_t* pay, uint32_t* out) {
    q.single_task([=] {
        const volatile uint32_t* p = pay;
        uint32_t h = 2166136261u;
        for (int i = 0; i < kProbePayloadWords; ++i) h = (h ^ p[i]) * 16777619u;
        *reinterpret_cast<volatile uint32_t*>(out) = h;
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    });
}

DeviceCaps probe_device(const sycl::device& dev, const sycl::context& ctx) {
    DeviceCaps caps;
    caps.backend = dev.get_backend();
    const EnvMode mode = env_mode();
    if (mode == EnvMode::Off) return caps;

    bool has_api = false;
    bool try_wait = false;
    bool try_graph = false;

    switch (caps.backend) {
#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA
    case sycl::backend::ext_oneapi_cuda: {
        const CudaApi& api = cuda_api();
        if (!api.memop_ok()) return caps;
        const CUdevice cdev = sycl::get_native<sycl::backend::ext_oneapi_cuda>(dev);
        int can_memop = 0, can_flush = 0;
        // V2 stream memops (CUDA 11.7+) do not require the deprecated V1 attribute / NVreg_EnableStreamMemOPs=1.
        if (!api.has_v2 && (api.device_attr(&can_memop, kCuAttrCanUseStreamMemOpsV1, cdev) != 0 || can_memop == 0))
            return caps;
        if (api.device_attr(&can_flush, kCuAttrCanFlushRemoteWrites, cdev) == 0 && can_flush != 0)
            caps.cu_wait_flags |= kCuWaitFlush;
        if (api.ctx_retain != nullptr) (void) api.ctx_retain(&caps.cu_ctx, cdev);
        has_api = true;
        try_wait = true;
        try_graph = api.capture_ok();
        break;
    }
#endif
    case sycl::backend::ext_oneapi_hip: {
        // Off in auto mode (see header comment for RX 9060 XT / ROCm 10.1 measurements: L2 incoherency on
        // hipStreamWaitValue32 and hipGraphAddChildGraphNode decode regression).  XESTRATA_STREAM_MEMOP=1 opts in
        // for diagnostics/future ROCm testing.
        if (mode != EnvMode::Force) return caps;
        const HipApi& api = hip_api();
        if (!api.memop_ok()) return caps;
        caps.hip_dev = sycl::get_native<sycl::backend::ext_oneapi_hip>(dev);
        int can_wait = 0;
        if (api.device_attr(&can_wait, kHipAttrCanUseStreamWaitValue, caps.hip_dev) != 0 || can_wait == 0)
            return caps;
        has_api = true;
        try_wait = true;
        try_graph = api.capture_ok();
        break;
    }
    case sycl::backend::ext_oneapi_level_zero: {
        const ZeDriverExt& ze = ze_driver_ext();
        if (ze.get_ext == nullptr) return caps;
        const ze_driver_handle_t drv = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev.get_platform());
        if (drv == nullptr) return caps;
        void* fn_w = nullptr;
        void* fn_r = nullptr;
        if (ze.get_ext(drv, "zexCommandListAppendWriteToMemory", &fn_w) == 0)
            caps.zex_write = reinterpret_cast<ZexWriteFn>(fn_w);
        if (ze.get_ext(drv, "zexCommandListAppendWaitOnMemory", &fn_r) == 0)
            caps.zex_wait = reinterpret_cast<ZexWaitFn>(fn_r);
        has_api = caps.zex_write != nullptr || caps.zex_wait != nullptr;
        try_wait = caps.zex_wait != nullptr;
        // Level Zero graph capture is intentionally left disabled: UR L0 v2 command_buffer.cpp locks a non-recursive
        // ur_mutex around pfnNativeCommand and locks it again inside urCommandBufferGetNativeHandleExp.
        try_graph = false;
        break;
    }
    default:
        return caps;
    }

    if (!has_api) return caps;

    // Self-test on a private in-order queue so an active capture on the compute queue is never disturbed.
    uint32_t* h_wait = nullptr;
    uint32_t* h_done = nullptr;
    uint32_t* h_pay = nullptr;
    uint32_t* h_out = nullptr;
    uint64_t* h_seq = nullptr;
    uint32_t* d_payload = nullptr;
    try {
        sycl::queue q(ctx, dev, {sycl::property::queue::in_order{}});
        h_wait = static_cast<uint32_t*>(sycl::malloc_host(64, ctx));
        h_done = static_cast<uint32_t*>(sycl::malloc_host(64, ctx));
        h_pay = static_cast<uint32_t*>(sycl::malloc_host(kProbePayloadWords * sizeof(uint32_t), ctx));
        h_out = static_cast<uint32_t*>(sycl::malloc_host(64, ctx));
        if (h_wait == nullptr || h_done == nullptr || h_pay == nullptr || h_out == nullptr) {
            if (h_wait != nullptr) sycl::free(h_wait, ctx);
            if (h_done != nullptr) sycl::free(h_done, ctx);
            if (h_pay != nullptr) sycl::free(h_pay, ctx);
            if (h_out != nullptr) sycl::free(h_out, ctx);
            return caps;
        }
        std::memset(h_wait, 0, 64);
        std::memset(h_done, 0, 64);
        std::memset(h_pay, 0, kProbePayloadWords * sizeof(uint32_t));
        std::memset(h_out, 0, 64);

        // 1. Plain write
        try {
            __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
            if (raw_submit(q, caps, false, h_done, 7u)) {
                q.wait_and_throw();
                caps.plain_write = __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 7u;
            }
        } catch (const std::exception&) {
            caps.plain_write = false;
        }

        // Exercise the host read BEFORE blocking on the queue. Check both sequence halves and
        // visibility of a preceding device-to-host copy, using the same barrier as the hot path.
        if (coherent_spin_enabled() && caps.plain_write && caps.zex_write != nullptr &&
            dev.has(sycl::aspect::usm_host_allocations)) {
            try {
                h_seq = static_cast<uint64_t*>(sycl::aligned_alloc_host(64, 64, ctx));
                d_payload = sycl::malloc_device<uint32_t>(1, q);
                if (h_seq != nullptr && d_payload != nullptr) {
                    *h_seq = 0;
                    bool ok = true;
                    uint64_t fastest = 2'000'000;
                    for (uint32_t i = 1; i <= 4 && ok; ++i) {
                        const uint64_t seq = (static_cast<uint64_t>(i) << 32) | i;
                        q.fill(d_payload, i, 1);
                        q.memcpy(h_out, d_payload, sizeof(*h_out));
                        q.ext_oneapi_submit_barrier();
                        if (!raw_write64(q, caps, h_seq, seq)) { ok = false; break; }
                        using Clock = std::chrono::steady_clock;
                        const auto start = Clock::now();
                        ok = platform::spin_until_u64(h_seq, seq, 2'000'000) && *h_out == i;
                        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
                        fastest = (std::min)(fastest, static_cast<uint64_t>(ns));
                    }
                    q.wait_and_throw();
                    // Allow for jitter in the short-wait case, but cap busy-waiting: longer GPU work belongs
                    // to the event/driver watchdog. The probe's 2 ms deadline is only for capability detection.
                    if (ok) caps.coherent_spin_ns = (std::clamp)(2 * fastest, uint64_t{1'000}, uint64_t{8'000});
                }
            } catch (const std::exception&) {
                caps.coherent_spin_ns = 0;
            }
        }

        // 2. Plain wait (>= comparison, blocks until host raises signal) + reused host-payload coherency check
        if (try_wait && caps.plain_write) {
            try {
                // Warm up the payload-hash kernel module before any blocking wait: CUDA's cuModuleLoadDataEx
                // synchronizes the context and would deadlock if triggered behind an unreleased stream wait.
                enqueue_payload_hash(q, h_pay, h_out);
                q.wait_and_throw();
                bool ok = true;
                for (uint32_t iter = 1u; iter <= 16u && ok; ++iter) {
                    const uint32_t thresh = iter == 1u ? 3u : iter + 2u;
                    const uint32_t done_v = 10u + iter;
                    __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
                    __atomic_store_n(h_out, 0u, __ATOMIC_RELEASE);
                    if (!raw_submit(q, caps, true, h_wait, thresh)) {
                        ok = false;
                        break;
                    }
                    enqueue_payload_hash(q, h_pay, h_out);
                    if (!raw_submit(q, caps, false, h_done, done_v)) {
                        __atomic_store_n(h_wait, 0xFFFFFFFFu, __ATOMIC_RELEASE);
                        ok = false;
                        break;
                    }
                    if (iter == 1u) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                        ok = ok && __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u;
                        __atomic_store_n(h_wait, thresh - 1u, __ATOMIC_RELEASE);   // below threshold: must still wait
                        std::this_thread::sleep_for(std::chrono::milliseconds(3));
                        ok = ok && __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u;
                    }
                    write_probe_payload(h_pay, iter);
                    __atomic_store_n(h_wait, thresh, __ATOMIC_RELEASE);
                    if (wait_flag_until(h_done, done_v, 2000)) {
                        q.wait_and_throw();
                        ok = ok && __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == done_v &&
                             __atomic_load_n(h_out, __ATOMIC_ACQUIRE) == probe_payload_hash(iter);
                    } else {
                        __atomic_store_n(h_wait, 0xFFFFFFFFu, __ATOMIC_RELEASE);
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                        ok = false;
                    }
                }
                caps.plain_wait = ok;
            } catch (const std::exception&) {
                __atomic_store_n(h_wait, 0xFFFFFFFFu, __ATOMIC_RELEASE);
                caps.plain_wait = false;
            }
        }

        // 3. Graph write (2 replays prove the op is captured into the graph, not executed once at record time)
        if (try_graph && caps.plain_write) {
            try {
                sx::command_graph<sx::graph_state::modifiable> g(ctx, dev);
                g.begin_recording(q);
                const bool sub = raw_submit(q, caps, false, h_done, 13u);
                g.end_recording(q);
                if (sub) {
                    auto exec = g.finalize();
                    bool ok = true;
                    for (int r = 0; r < 2 && ok; ++r) {
                        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
                        q.ext_oneapi_graph(exec);
                        q.wait_and_throw();
                        ok = __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 13u;
                    }
                    caps.graph_write = ok;
                }
            } catch (const std::exception&) {
                caps.graph_write = false;
            }
        }

        // 4. Graph wait + reused host-payload coherency + write (8 replays prove wait blocks and sees fresh host data)
        if (try_graph && try_wait && caps.graph_write && caps.plain_wait) {
            try {
                sx::command_graph<sx::graph_state::modifiable> g(ctx, dev);
                g.begin_recording(q);
                bool sub = raw_submit(q, caps, true, h_wait, 5u);
                if (sub) enqueue_payload_hash(q, h_pay, h_out);
                sub = sub && raw_submit(q, caps, false, h_done, 19u);
                g.end_recording(q);
                if (sub) {
                    auto exec = g.finalize();
                    bool ok = true;
                    for (uint32_t r = 0u; r < 8u && ok; ++r) {
                        const uint32_t round = 100u + r;
                        __atomic_store_n(h_wait, 0u, __ATOMIC_RELEASE);
                        __atomic_store_n(h_done, 0u, __ATOMIC_RELEASE);
                        __atomic_store_n(h_out, 0u, __ATOMIC_RELEASE);
                        q.ext_oneapi_graph(exec);
                        if (r < 2u) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(5));
                            ok = ok && __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 0u;
                        }
                        write_probe_payload(h_pay, round);
                        __atomic_store_n(h_wait, 5u, __ATOMIC_RELEASE);
                        if (wait_flag_until(h_done, 19u, 2000)) {
                            q.wait_and_throw();
                            ok = ok && __atomic_load_n(h_done, __ATOMIC_ACQUIRE) == 19u &&
                                 __atomic_load_n(h_out, __ATOMIC_ACQUIRE) == probe_payload_hash(round);
                        } else {
                            __atomic_store_n(h_wait, 0xFFFFFFFFu, __ATOMIC_RELEASE);
                            std::this_thread::sleep_for(std::chrono::milliseconds(50));
                            ok = false;
                        }
                    }
                    caps.graph_wait = ok;
                }
            } catch (const std::exception&) {
                __atomic_store_n(h_wait, 0xFFFFFFFFu, __ATOMIC_RELEASE);
                caps.graph_wait = false;
            }
        }

        q.wait();
    } catch (const std::exception&) {
        caps.coherent_spin_ns = 0;
        caps.plain_write = caps.plain_wait = caps.graph_write = caps.graph_wait = false;
    }
    if (h_wait != nullptr) sycl::free(h_wait, ctx);
    if (h_done != nullptr) sycl::free(h_done, ctx);
    if (h_pay != nullptr) sycl::free(h_pay, ctx);
    if (h_out != nullptr) sycl::free(h_out, ctx);

    if (h_seq != nullptr) sycl::free(h_seq, ctx);
    if (d_payload != nullptr) sycl::free(d_payload, ctx);

    std::fprintf(stderr, "xestrata: stream memop (%s): plain write=%d wait=%d, graph write=%d wait=%d, coherent write64 spin=%llu ns\n",
                 dev.get_info<sycl::info::device::name>().c_str(),
                 caps.plain_write ? 1 : 0, caps.plain_wait ? 1 : 0,
                 caps.graph_write ? 1 : 0, caps.graph_wait ? 1 : 0, (unsigned long long) caps.coherent_spin_ns);
    return caps;
}

const DeviceCaps& caps_of(const sycl::device& dev, const sycl::context& ctx) {
    static core::PerDevice<DeviceCaps> cache;
    return cache.get(dev, [&] { return probe_device(dev, ctx); });
}

// Queue-owned so even a timed-out native store cannot target freed memory. Runtime drains the
// queue before destroying its items. Reuse an outstanding slot only after observing its store.
struct CoherentSlot {
    explicit CoherentSlot(sycl::queue& q) : ctx(q.get_context()), caps(caps_of(q.get_device(), ctx)) {
        if (caps.coherent_spin_ns != 0) {
            word = static_cast<uint64_t*>(sycl::aligned_alloc_host(64, 64, ctx));
            if (word != nullptr) *word = 0;
        }
    }
    ~CoherentSlot() {
        if (word != nullptr) sycl::free(word, ctx);
    }
    const sycl::context ctx;
    const DeviceCaps& caps;
    std::mutex mutex;
    uint64_t* word = nullptr;
    uint64_t seq = 0;
    bool refused = false;
};

sycl::queue* queue_of(Stream s) {
    if (s == nullptr) return &core::Runtime::get().compute();
    core::Runtime* owner = core::Runtime::owner_of_stream(s);
    if (owner == nullptr) return nullptr;
    return &owner->stream(s);
}

}  // namespace

bool alloc_signal_u32(uint32_t** h_ptr, uint32_t** d_ptr) {
    if (h_ptr == nullptr || d_ptr == nullptr) return false;
    *h_ptr = nullptr;
    *d_ptr = nullptr;
    void* h = alloc_host(64);
    if (h == nullptr) return false;
    std::memset(h, 0, 64);
    void* d = nullptr;
    if (!device_pointer(&d, h)) {
        free(h);
        return false;
    }
    *h_ptr = static_cast<uint32_t*>(h);
    *d_ptr = static_cast<uint32_t*>(d);
    return true;
}

void free_signal_u32(uint32_t* h_ptr) {
    if (h_ptr != nullptr) free(h_ptr);
}

bool stream_memop_usable(bool in_graph) {
    if (env_mode() == EnvMode::Off) return false;
    try {
        auto& rt = core::Runtime::get();
        const DeviceCaps& c = caps_of(rt.device(), rt.context());
        return in_graph ? (c.graph_write && c.graph_wait) : (c.plain_write && c.plain_wait);
    } catch (const std::exception&) {
        return false;
    }
}

bool stream_write_u32(uint32_t* mapped_ptr, uint32_t value, Stream s) {
    if (mapped_ptr == nullptr || env_mode() == EnvMode::Off) return false;
    try {
        sycl::queue* q = queue_of(s);
        if (q == nullptr) return false;
        const DeviceCaps& c = caps_of(q->get_device(), q->get_context());
        const bool rec = q->ext_oneapi_get_state() == sx::queue_state::recording;
        if (!(rec ? c.graph_write : c.plain_write)) return false;
        return raw_submit(*q, c, false, mapped_ptr, value);
    } catch (const std::exception&) {
        return false;
    }
}

bool stream_wait_u32_ge(const uint32_t* mapped_ptr, uint32_t value, Stream s) {
    if (mapped_ptr == nullptr || env_mode() == EnvMode::Off) return false;
    try {
        sycl::queue* q = queue_of(s);
        if (q == nullptr) return false;
        const DeviceCaps& c = caps_of(q->get_device(), q->get_context());
        const bool rec = q->ext_oneapi_get_state() == sx::queue_state::recording;
        if (!(rec ? c.graph_wait : c.plain_wait)) return false;
        return raw_submit(*q, c, true, const_cast<uint32_t*>(mapped_ptr), value);
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace strata::gpu

namespace strata::core {

bool Runtime::try_coherent_wait(sycl::queue& queue) {
    if (!gpu::coherent_spin_enabled() || gpu::env_mode() == gpu::EnvMode::Off) return false;
    try {
        if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.is_in_order() ||
            queue.ext_oneapi_get_state() !=
            sycl::ext::oneapi::experimental::queue_state::executing) return false;
        auto& slot = queue_item<gpu::CoherentSlot>(queue);
        std::unique_lock lock(slot.mutex, std::try_to_lock);
        if (!lock || slot.word == nullptr || slot.refused || __atomic_load_n(slot.word, __ATOMIC_ACQUIRE) != slot.seq)
            return false;
        ++slot.seq;
        if (!gpu::raw_write64(queue, slot.caps, slot.word, slot.seq)) {
            slot.refused = true;
            return false;
        }
        return platform::spin_until_u64(slot.word, slot.seq, slot.caps.coherent_spin_ns);
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace strata::core
