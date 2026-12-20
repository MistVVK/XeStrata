// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/batch_copy.cpp - CUDA 13+ (and 12.8+) batched async DMA submission (cuMemcpyBatchAsync_v2 / cuMemcpyBatchAsync)
// with per-device self-test and portable fallback to individual gpu::copy_async calls.
//
// In contrib-llvm builds targeting CUDA, driver entry points are resolved dynamically from the already-loaded CUDA
// driver library (libcuda.so.1 / nvcuda.dll), requiring no CUDA link dependency. Free builds and non-CUDA backends
// compile without any CUDA lookup and use the standard SYCL copy_async path unchanged.
#include "strata/core/gpu.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/platform/env.hpp"

#include <sycl/detail/backend_traits_cuda.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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

enum class BatchEnvMode { Off, Auto, Force };

BatchEnvMode batch_env_mode() {
    static const BatchEnvMode mode = [] {
        const char* v = strata::env_get("CUDA_BATCH_DMA");
        if (v == nullptr || *v == '\0') return BatchEnvMode::Auto;
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false" || s == "no") return BatchEnvMode::Off;
        if (s == "1" || s == "on" || s == "true" || s == "yes") return BatchEnvMode::Force;
        return BatchEnvMode::Auto;
    }();
    return mode;
}

#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA

sycl::queue* queue_of(Stream s) {
    if (s == nullptr) return &core::Runtime::get().compute();
    core::Runtime* owner = core::Runtime::owner_of_stream(s);
    if (owner == nullptr) return nullptr;
    return &owner->stream(s);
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

// ABI-compatible definitions matching CUDA 12.8 / 13.0+ driver headers (cuda.h).
constexpr int kCuMemcpySrcAccessOrderStream = 1;
constexpr int kCuMemLocationTypeNone = 0;

struct CuMemLocation {
    int type = kCuMemLocationTypeNone;
    int id = 0;
};

struct CuMemcpyAttributes {
    int src_access_order = kCuMemcpySrcAccessOrderStream;
    CuMemLocation src_loc_hint{};
    CuMemLocation dst_loc_hint{};
    unsigned int flags = 0u;
};

static_assert(sizeof(CuMemLocation) == 8, "CUmemLocation ABI size");
static_assert(sizeof(CuMemcpyAttributes) == 24, "CUmemcpyAttributes ABI size");

struct CudaBatchApi {
    using BatchV2Fn = int (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                              CuMemcpyAttributes*, size_t*, size_t, CUstream);
    using BatchV1Fn = int (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                              CuMemcpyAttributes*, size_t*, size_t, size_t*, CUstream);
    BatchV2Fn batch_v2 = nullptr;
    BatchV1Fn batch_v1 = nullptr;
    int (*ctx_retain)(CUcontext*, CUdevice) = nullptr;
    int (*ctx_push)(CUcontext) = nullptr;
    int (*ctx_pop)(CUcontext*) = nullptr;

    bool available() const { return batch_v2 != nullptr || batch_v1 != nullptr; }
};

const CudaBatchApi& cuda_batch_api() {
    static const CudaBatchApi api = [] {
        CudaBatchApi r;
#if defined(_WIN32)
        void* h = open_loaded("nvcuda.dll");
#else
        void* h = open_loaded("libcuda.so.1");
        if (h == nullptr) h = open_loaded("libcuda.so");
#endif
        if (h == nullptr) return r;
        r.batch_v2 = reinterpret_cast<CudaBatchApi::BatchV2Fn>(find_sym(h, "cuMemcpyBatchAsync_v2"));
        r.batch_v1 = reinterpret_cast<CudaBatchApi::BatchV1Fn>(find_sym(h, "cuMemcpyBatchAsync"));
        r.ctx_retain = reinterpret_cast<decltype(r.ctx_retain)>(find_sym(h, "cuDevicePrimaryCtxRetain"));
        r.ctx_push = reinterpret_cast<decltype(r.ctx_push)>(find_sym(h, "cuCtxPushCurrent_v2"));
        r.ctx_pop = reinterpret_cast<decltype(r.ctx_pop)>(find_sym(h, "cuCtxPopCurrent_v2"));
        return r;
    }();
    return api;
}

struct BatchPayload {
    std::vector<CUdeviceptr> dsts;
    std::vector<CUdeviceptr> srcs;
    std::vector<size_t> sizes;
};

struct BatchCaps {
    bool usable = false;
    bool v2 = false;
    CUcontext cu_ctx = nullptr;
};

bool raw_cuda_batch_submit(sycl::queue& q, const std::shared_ptr<BatchPayload>& payload) {
    const CudaBatchApi& api = cuda_batch_api();
    if (!api.available() || !payload || payload->sizes.empty()) return false;
    q.submit([payload](sycl::handler& h) {
        h.ext_codeplay_enqueue_native_command([payload](const sycl::interop_handle& ih) {
            const CudaBatchApi& dr = cuda_batch_api();
            const CUstream cs = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
            CuMemcpyAttributes attr{};
            attr.src_access_order = kCuMemcpySrcAccessOrderStream;
            size_t attr_idx = 0;
            int rc = -1;
            if (dr.batch_v2 != nullptr) {
                rc = dr.batch_v2(payload->dsts.data(), payload->srcs.data(), payload->sizes.data(),
                                 payload->sizes.size(), &attr, &attr_idx, 1u, cs);
            } else if (dr.batch_v1 != nullptr) {
                size_t fail_idx = 0;
                rc = dr.batch_v1(payload->dsts.data(), payload->srcs.data(), payload->sizes.data(),
                                 payload->sizes.size(), &attr, &attr_idx, 1u, &fail_idx, cs);
            }
            if (rc != 0)
                throw std::runtime_error("cuMemcpyBatchAsync failed (" + std::to_string(rc) + ")");
        });
    });
    return true;
}

BatchCaps probe_batch_device(const sycl::device& dev, const sycl::context& ctx) {
    BatchCaps caps;
    if (dev.get_backend() != sycl::backend::ext_oneapi_cuda) return caps;
    const CudaBatchApi& api = cuda_batch_api();
    if (!api.available()) return caps;
    if (api.ctx_retain != nullptr) {
        const CUdevice cdev = sycl::get_native<sycl::backend::ext_oneapi_cuda>(dev);
        (void) api.ctx_retain(&caps.cu_ctx, cdev);
    }

    constexpr size_t kN = 256;
    uint8_t* h_src = nullptr;
    uint8_t* h_dst = nullptr;
    uint8_t* d_buf = nullptr;
    try {
        sycl::queue q(ctx, dev, {sycl::property::queue::in_order{}});
        h_src = static_cast<uint8_t*>(sycl::malloc_host(2 * kN, ctx));
        h_dst = static_cast<uint8_t*>(sycl::malloc_host(2 * kN, ctx));
        d_buf = static_cast<uint8_t*>(sycl::malloc_device(2 * kN, dev, ctx));
        if (h_src != nullptr && h_dst != nullptr && d_buf != nullptr) {
            for (size_t i = 0; i < 2 * kN; ++i) {
                h_src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
                h_dst[i] = 0u;
            }
            auto h2d = std::make_shared<BatchPayload>();
            h2d->dsts = {reinterpret_cast<CUdeviceptr>(d_buf), reinterpret_cast<CUdeviceptr>(d_buf + kN)};
            h2d->srcs = {reinterpret_cast<CUdeviceptr>(h_src), reinterpret_cast<CUdeviceptr>(h_src + kN)};
            h2d->sizes = {kN, kN};
            auto d2h = std::make_shared<BatchPayload>();
            d2h->dsts = {reinterpret_cast<CUdeviceptr>(h_dst), reinterpret_cast<CUdeviceptr>(h_dst + kN)};
            d2h->srcs = {reinterpret_cast<CUdeviceptr>(d_buf), reinterpret_cast<CUdeviceptr>(d_buf + kN)};
            d2h->sizes = {kN, kN};
            if (raw_cuda_batch_submit(q, h2d) && raw_cuda_batch_submit(q, d2h)) {
                q.wait_and_throw();
                caps.usable = std::memcmp(h_src, h_dst, 2 * kN) == 0;
                caps.v2 = api.batch_v2 != nullptr;
            }
        }
    } catch (const std::exception&) {
        caps.usable = false;
    }
    if (d_buf != nullptr) sycl::free(d_buf, ctx);
    if (h_dst != nullptr) sycl::free(h_dst, ctx);
    if (h_src != nullptr) sycl::free(h_src, ctx);

    std::fprintf(stderr, "xestrata: CUDA batch DMA (%s): %s (%s)\n",
                 dev.get_info<sycl::info::device::name>().c_str(),
                 caps.usable ? "enabled" : "unavailable (fallback to per-copy async)",
                 caps.v2 ? "cuMemcpyBatchAsync_v2" : (api.batch_v1 != nullptr ? "cuMemcpyBatchAsync" : "absent"));
    return caps;
}

const BatchCaps& batch_caps_of(const sycl::device& dev, const sycl::context& ctx) {
    static core::PerDevice<BatchCaps> cache;
    return cache.get(dev, [&] { return probe_batch_device(dev, ctx); });
}

#endif  // defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA

}  // namespace

bool copy_batch_native_usable() {
    if (batch_env_mode() == BatchEnvMode::Off) return false;
#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA
    try {
        auto& rt = core::Runtime::get();
        if (rt.device().get_backend() != sycl::backend::ext_oneapi_cuda) return false;
        return batch_caps_of(rt.device(), rt.context()).usable;
    } catch (const std::exception&) {
        return false;
    }
#else
    return false;
#endif
}

bool copy_batch_async(const CopyOp* ops, size_t count, Stream s, const char* what, int layer) {
    if (count == 0) return true;
    if (ops == nullptr) return false;

    size_t nonzero = 0;
    size_t total_bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        if (ops[i].bytes == 0) continue;
        if (ops[i].dst == nullptr || ops[i].src == nullptr) return false;
        ++nonzero;
        total_bytes += ops[i].bytes;
    }
    if (nonzero == 0) return true;

#if defined(STRATA_CUDA_MEMOP) && SYCL_EXT_ONEAPI_BACKEND_CUDA
    if (nonzero >= 2 && batch_env_mode() != BatchEnvMode::Off) {
        try {
            sycl::queue* q = queue_of(s);
            if (q != nullptr && q->get_device().get_backend() == sycl::backend::ext_oneapi_cuda &&
                q->ext_oneapi_get_state() != sx::queue_state::recording &&
                batch_caps_of(q->get_device(), q->get_context()).usable) {
                // Reject pointers owned by a foreign SYCL runtime's USM (e.g. Level Zero host USM) from
                // cuMemcpyBatchAsync_v2 so unregistered cross-driver VMAs fall back cleanly to standard copy_async.
                const sycl::context qctx = q->get_context();
                bool foreign_usm = false;
                uintptr_t prev_src_page = ~uintptr_t{0};
                uintptr_t prev_dst_page = ~uintptr_t{0};
                for (size_t i = 0; i < count && !foreign_usm; ++i) {
                    if (ops[i].bytes == 0) continue;
                    const uintptr_t sp = reinterpret_cast<uintptr_t>(ops[i].src) >> 26;
                    if (sp != prev_src_page) {
                        prev_src_page = sp;
                        if (sycl::get_pointer_type(ops[i].src, qctx) == sycl::usm::alloc::unknown &&
                            core::Runtime::owner(ops[i].src) != nullptr) {
                            foreign_usm = true;
                        }
                    }
                    const uintptr_t dp = reinterpret_cast<uintptr_t>(ops[i].dst) >> 26;
                    if (!foreign_usm && dp != prev_dst_page) {
                        prev_dst_page = dp;
                        if (sycl::get_pointer_type(ops[i].dst, qctx) == sycl::usm::alloc::unknown &&
                            core::Runtime::owner(ops[i].dst) != nullptr) {
                            foreign_usm = true;
                        }
                    }
                }
                if (!foreign_usm) {
                    auto payload = std::make_shared<BatchPayload>();
                    payload->dsts.reserve(nonzero);
                    payload->srcs.reserve(nonzero);
                    payload->sizes.reserve(nonzero);
                    for (size_t i = 0; i < count; ++i) {
                        if (ops[i].bytes == 0) continue;
                        payload->dsts.push_back(reinterpret_cast<CUdeviceptr>(ops[i].dst));
                        payload->srcs.push_back(reinterpret_cast<CUdeviceptr>(const_cast<void*>(ops[i].src)));
                        payload->sizes.push_back(ops[i].bytes);
                    }
                    core::Runtime* owner = s != nullptr ? core::Runtime::owner_of_stream(s) : &core::Runtime::get();
                    core::Runtime::CopyWatch watch(owner != nullptr ? *owner : core::Runtime::get(), what, total_bytes,
                                                   layer);
                    if (raw_cuda_batch_submit(*q, payload)) return true;
                }
            }
        } catch (const std::exception& e) {
            // Fall through to standard per-op async copies if native batch submission refuses a pointer or state.
            std::fprintf(stderr, "xestrata: CUDA batch DMA fallback (%s): %s\n", what != nullptr ? what : "copy", e.what());
        }
    }
#else
    (void) total_bytes;
#endif

    for (size_t i = 0; i < count; ++i) {
        if (ops[i].bytes == 0) continue;
        if (!copy_async(ops[i].dst, ops[i].src, ops[i].bytes, s, what, layer)) return false;
    }
    return true;
}

}  // namespace strata::gpu
