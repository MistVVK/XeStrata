// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/cublaslt_gemm.cpp - see include/strata/kernels/cublaslt_gemm.hpp.
//
// Compiled with STRATA_CUDA_CUBLASLT=1 ONLY in contrib-llvm builds when CUDA headers are available.
// Dynamically loads libcublasLt at runtime (no hard link dependency) and acquires its workspace exclusively through
// core::PrefillVramBudget (BudgetSlot::CublasLtWorkspace) so workspace growth/reclaim bumps core::graph_epoch().
#include "strata/kernels/cublaslt_gemm.hpp"

#if !defined(STRATA_CUDA_CUBLASLT)

namespace strata::kernels {

bool cublaslt_usable(void*) { return false; }
bool cublaslt_fp8_usable(void*) { return false; }
bool cublaslt_dense_f32(bool, const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, bool,
                        void*) {
    return false;
}
bool cublaslt_dense_f16(const uint16_t*, const uint16_t*, uint16_t*, int64_t, int64_t, int64_t, int64_t, bool, void*) {
    return false;
}
bool cublaslt_fp8_gemm(const uint8_t*, const uint8_t*, void*, int64_t, int64_t, int64_t, int64_t, bool, const float*,
                       const float*, void*) {
    return false;
}

}  // namespace strata::kernels

#else  // defined(STRATA_CUDA_CUBLASLT)

#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/platform/downgrade.hpp"
#include "strata/platform/env.hpp"

#include <cublasLt.h>
#include <cuda.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::kernels {
namespace {

bool env_flag_eq(const char* name, int val) {
    const char* v = strata::env_get(name);
    return v != nullptr && std::strtol(v, nullptr, 10) == val;
}

struct CudaDriver {
    CUresult (*retain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*push)(CUcontext) = nullptr;
    CUresult (*pop)(CUcontext*) = nullptr;
    CUresult (*attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
#if CUDA_VERSION >= 12030
    CUresult (*begin)(CUstream, CUgraph, const CUgraphNode*, const CUgraphEdgeData*, size_t,
                      CUstreamCaptureMode) = nullptr;
    CUresult (*end)(CUstream, CUgraph*) = nullptr;
#endif
    bool ok() const noexcept { return retain != nullptr && push != nullptr && pop != nullptr && attr != nullptr; }
    bool capture_ok() const noexcept {
#if CUDA_VERSION >= 12030
        return begin != nullptr && end != nullptr;
#else
        return false;
#endif
    }
};

const CudaDriver& cuda_driver() {
    static const CudaDriver d = [] {
        CudaDriver r;
#if defined(_WIN32)
        HMODULE h = GetModuleHandleW(L"nvcuda.dll");
        if (!h) h = LoadLibraryA("nvcuda.dll");
        auto sym = [h](const char* n) { return h ? (void*) GetProcAddress(h, n) : nullptr; };
#else
        void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        auto sym = [h](const char* n) { return h ? dlsym(h, n) : nullptr; };
#endif
        r.retain = reinterpret_cast<decltype(r.retain)>(sym("cuDevicePrimaryCtxRetain"));
        r.push = reinterpret_cast<decltype(r.push)>(sym("cuCtxPushCurrent_v2"));
        r.pop = reinterpret_cast<decltype(r.pop)>(sym("cuCtxPopCurrent_v2"));
        r.attr = reinterpret_cast<decltype(r.attr)>(sym("cuDeviceGetAttribute"));
#if CUDA_VERSION >= 12030
        r.begin = reinterpret_cast<decltype(r.begin)>(sym("cuStreamBeginCaptureToGraph"));
        r.end = reinterpret_cast<decltype(r.end)>(sym("cuStreamEndCapture"));
#endif
        return r;
    }();
    return d;
}

struct CublasLtApi {
    cublasStatus_t (CUBLASWINAPI* create)(cublasLtHandle_t*) = nullptr;
    cublasStatus_t (CUBLASWINAPI* destroy)(cublasLtHandle_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* desc_create)(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* desc_destroy)(cublasLtMatmulDesc_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* desc_set)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*,
                                            size_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* layout_create)(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t,
                                                 int64_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* layout_destroy)(cublasLtMatrixLayout_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* pref_create)(cublasLtMatmulPreference_t*) = nullptr;
    cublasStatus_t (CUBLASWINAPI* pref_destroy)(cublasLtMatmulPreference_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* pref_set)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t,
                                            const void*, size_t) = nullptr;
    cublasStatus_t (CUBLASWINAPI* heuristic)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                                             cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                             cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t[],
                                             int*) = nullptr;
    cublasStatus_t (CUBLASWINAPI* matmul)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*,
                                          cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*,
                                          const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                                          const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t) = nullptr;
    bool ok() const noexcept {
        return create && destroy && desc_create && desc_destroy && desc_set && layout_create && layout_destroy &&
               pref_create && pref_destroy && pref_set && heuristic && matmul;
    }
};

const CublasLtApi& lt_api() {
    static const CublasLtApi api = [] {
        CublasLtApi r;
#if defined(_WIN32)
        HMODULE h = nullptr;
        for (const char* name : {"cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll"}) {
            h = GetModuleHandleA(name);
            if (h) break;
            h = LoadLibraryA(name);
            if (h) break;
        }
        auto sym = [h](const char* n) { return h ? (void*) GetProcAddress(h, n) : nullptr; };
#else
        void* h = nullptr;
        for (const char* name : {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"}) {
            h = dlopen(name, RTLD_NOW | RTLD_NOLOAD);
            if (h) break;
            h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (h) break;
        }
        auto sym = [h](const char* n) { return h ? dlsym(h, n) : nullptr; };
#endif
        r.create = reinterpret_cast<decltype(r.create)>(sym("cublasLtCreate"));
        r.destroy = reinterpret_cast<decltype(r.destroy)>(sym("cublasLtDestroy"));
        r.desc_create = reinterpret_cast<decltype(r.desc_create)>(sym("cublasLtMatmulDescCreate"));
        r.desc_destroy = reinterpret_cast<decltype(r.desc_destroy)>(sym("cublasLtMatmulDescDestroy"));
        r.desc_set = reinterpret_cast<decltype(r.desc_set)>(sym("cublasLtMatmulDescSetAttribute"));
        r.layout_create = reinterpret_cast<decltype(r.layout_create)>(sym("cublasLtMatrixLayoutCreate"));
        r.layout_destroy = reinterpret_cast<decltype(r.layout_destroy)>(sym("cublasLtMatrixLayoutDestroy"));
        r.pref_create = reinterpret_cast<decltype(r.pref_create)>(sym("cublasLtMatmulPreferenceCreate"));
        r.pref_destroy = reinterpret_cast<decltype(r.pref_destroy)>(sym("cublasLtMatmulPreferenceDestroy"));
        r.pref_set = reinterpret_cast<decltype(r.pref_set)>(sym("cublasLtMatmulPreferenceSetAttribute"));
        r.heuristic = reinterpret_cast<decltype(r.heuristic)>(sym("cublasLtMatmulAlgoGetHeuristic"));
        r.matmul = reinterpret_cast<decltype(r.matmul)>(sym("cublasLtMatmul"));
        return r;
    }();
    return api;
}

struct CtxGuard {
    bool pushed = false;
    explicit CtxGuard(CUcontext ctx) {
        const CudaDriver& dr = cuda_driver();
        if (ctx != nullptr && dr.ok() && dr.push(ctx) == CUDA_SUCCESS) pushed = true;
    }
    ~CtxGuard() {
        if (pushed) {
            CUcontext prev = nullptr;
            cuda_driver().pop(&prev);
        }
    }
    CtxGuard(const CtxGuard&) = delete;
    CtxGuard& operator=(const CtxGuard&) = delete;
};

// Kinds for cached cublasLt heuristic plans
enum class LtKind : uint8_t {
    F16_F32     = 0,  // FP16 x FP16 -> FP32 (CUBLAS_COMPUTE_32F)
    BF16_F32    = 1,  // BF16 x BF16 -> FP32 (CUBLAS_COMPUTE_32F)
    F16_F16_C32 = 2,  // FP16 x FP16 -> FP16 (CUBLAS_COMPUTE_32F)
    F16_F16_C16 = 3,  // FP16 x FP16 -> FP16 (CUBLAS_COMPUTE_16F)
    FP8_F32     = 4,  // E4M3 x E4M3 -> FP32 (CUBLAS_COMPUTE_32F + FAST_ACCUM)
    FP8_BF16    = 5,  // E4M3 x E4M3 -> BF16 (CUBLAS_COMPUTE_32F + FAST_ACCUM)
};

using AlgoKey = std::tuple<uint8_t, int64_t, int64_t, int64_t, int64_t, bool, size_t>;

struct AlgoEntry {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_needed = 0;
};

struct LtDevice {
    std::mutex mu;
    bool init_done = false;
    bool ready = false;
    int cc = 0;
    int fp8_ok = -1;  // -1: untested, 0: no, 1: yes
    CUcontext ctx = nullptr;
    cublasLtHandle_t handle = nullptr;
    static constexpr size_t kMaxCache = 512;
    std::map<AlgoKey, std::pair<AlgoEntry, std::list<AlgoKey>::iterator>> cache;
    std::list<AlgoKey> lru;

    ~LtDevice() {
        if (handle != nullptr && lt_api().destroy != nullptr) {
            CtxGuard g(ctx);
            lt_api().destroy(handle);
            handle = nullptr;
        }
    }
};

LtDevice& lt_device(const sycl::device& dev) {
    static core::PerDevice<std::shared_ptr<LtDevice>> per_dev;
    return *per_dev.get(dev, [] { return std::make_shared<LtDevice>(); });
}

bool ensure_init(const sycl::device& dev, LtDevice& d) {
    if (d.init_done) return d.ready;
    d.init_done = true;
    if (dev.get_backend() != sycl::backend::ext_oneapi_cuda) return false;
    if (env_flag_eq("NO_BLAS", 1) || env_flag_eq("CUBLASLT", 0)) return false;
    const CudaDriver& dr = cuda_driver();
    const CublasLtApi& api = lt_api();
    if (!dr.ok() || !api.ok()) return false;
    const CUdevice cdev = sycl::get_native<sycl::backend::ext_oneapi_cuda>(dev);
    int major = 0, minor = 0;
    if (dr.attr(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cdev) != CUDA_SUCCESS ||
        dr.attr(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cdev) != CUDA_SUCCESS) {
        return false;
    }
    d.cc = major * 10 + minor;
    if (dr.retain(&d.ctx, cdev) != CUDA_SUCCESS || d.ctx == nullptr) return false;
    CtxGuard guard(d.ctx);
    if (api.create(&d.handle) != CUBLAS_STATUS_SUCCESS || d.handle == nullptr) {
        platform::downgrade("gemm.cublaslt", "cublasLtCreate failed; falling back to oneMath cuBLAS");
        return false;
    }
    d.ready = true;
    return true;
}

bool kind_types(LtKind kind, cudaDataType_t& ab_t, cudaDataType_t& cd_t, cublasComputeType_t& comp_t,
                cudaDataType_t& scale_t, bool& is_fp8) {
    is_fp8 = false;
    switch (kind) {
        case LtKind::F16_F32:
            ab_t = CUDA_R_16F; cd_t = CUDA_R_32F; comp_t = CUBLAS_COMPUTE_32F; scale_t = CUDA_R_32F; return true;
        case LtKind::BF16_F32:
            ab_t = CUDA_R_16BF; cd_t = CUDA_R_32F; comp_t = CUBLAS_COMPUTE_32F; scale_t = CUDA_R_32F; return true;
        case LtKind::F16_F16_C32:
            ab_t = CUDA_R_16F; cd_t = CUDA_R_16F; comp_t = CUBLAS_COMPUTE_32F; scale_t = CUDA_R_32F; return true;
        case LtKind::F16_F16_C16:
            ab_t = CUDA_R_16F; cd_t = CUDA_R_16F; comp_t = CUBLAS_COMPUTE_16F; scale_t = CUDA_R_16F; return true;
        case LtKind::FP8_F32:
            ab_t = CUDA_R_8F_E4M3; cd_t = CUDA_R_32F; comp_t = CUBLAS_COMPUTE_32F; scale_t = CUDA_R_32F;
            is_fp8 = true; return true;
        case LtKind::FP8_BF16:
            ab_t = CUDA_R_8F_E4M3; cd_t = CUDA_R_16BF; comp_t = CUBLAS_COMPUTE_32F; scale_t = CUDA_R_32F;
            is_fp8 = true; return true;
    }
    return false;
}

// Acquire budgeted cublasLt workspace (Tier 2: BudgetSlot::CublasLtWorkspace).
// Returns {nullptr, 0} cleanly when tight or during graph capture with no existing buffer; cublasLt still runs with 0 B
// workspace if a heuristic algorithm fits.
core::BudgetGrant acquire_workspace(void* stream) {
    core::PrefillVramBudget& budget = core::PrefillVramBudget::for_stream(stream);
    const uint64_t want = budget.plan_cublaslt_workspace_bytes(true);
    if (want == 0) return {};
    // Minimum 4 MiB if available; if acquire fails, cublasLt will run with 0 B workspace.
    return budget.acquire(core::BudgetSlot::CublasLtWorkspace, want, std::min<uint64_t>(want, 4ull << 20), 256, stream);
}

bool run_lt_matmul(sycl::queue& q, LtDevice& d, LtKind kind, const void* X, const void* W, void* Y, int64_t T,
                   int64_t N, int64_t K, int64_t ldy, bool accumulate, const float* w_scale, const float* x_scale,
                   void* ws_ptr, size_t ws_bytes) {
    namespace sx = sycl::ext::oneapi::experimental;
    const bool recording = q.ext_oneapi_get_state() == sx::queue_state::recording;
    if (recording && !cuda_driver().capture_ok()) return false;

    cudaDataType_t ab_t{}, cd_t{}, scale_t{};
    cublasComputeType_t comp_t{};
    bool is_fp8 = false;
    if (!kind_types(kind, ab_t, cd_t, comp_t, scale_t, is_fp8)) return false;

    const CublasLtApi& api = lt_api();
    AlgoEntry entry;
    const AlgoKey key = std::make_tuple(static_cast<uint8_t>(kind), T, N, K, ldy, accumulate, ws_bytes);
    {
        std::lock_guard<std::mutex> lock(d.mu);
        const auto it = d.cache.find(key);
        if (it != d.cache.end()) {
            d.lru.splice(d.lru.begin(), d.lru, it->second.second);
            entry = it->second.first;
        } else {
            CtxGuard guard(d.ctx);
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t a_lay = nullptr, b_lay = nullptr, c_lay = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            auto cleanup = [&] {
                if (pref) api.pref_destroy(pref);
                if (c_lay) api.layout_destroy(c_lay);
                if (b_lay) api.layout_destroy(b_lay);
                if (a_lay) api.layout_destroy(a_lay);
                if (desc) api.desc_destroy(desc);
            };
            const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
            const int8_t fast_accum = 1;
            // Column-major Y^T[N, T] = op(W)[N, K] * op(X)[K, T] with W stored as col-major [K, N] (transA=T) and
            // X stored as col-major [K, T] (transB=N).
            if (api.desc_create(&desc, comp_t, scale_t) == CUBLAS_STATUS_SUCCESS &&
                api.desc_set(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS &&
                api.desc_set(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS &&
                (!is_fp8 ||
                 api.desc_set(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) ==
                     CUBLAS_STATUS_SUCCESS) &&
                api.layout_create(&a_lay, ab_t, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K) ==
                    CUBLAS_STATUS_SUCCESS &&
                api.layout_create(&b_lay, ab_t, static_cast<uint64_t>(K), static_cast<uint64_t>(T), K) ==
                    CUBLAS_STATUS_SUCCESS &&
                api.layout_create(&c_lay, cd_t, static_cast<uint64_t>(N), static_cast<uint64_t>(T), ldy) ==
                    CUBLAS_STATUS_SUCCESS &&
                api.pref_create(&pref) == CUBLAS_STATUS_SUCCESS &&
                api.pref_set(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) ==
                    CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulHeuristicResult_t res[4]{};
                int got = 0;
                if (api.heuristic(d.handle, desc, a_lay, b_lay, c_lay, c_lay, pref, 4, res, &got) ==
                        CUBLAS_STATUS_SUCCESS &&
                    got > 0) {
                    for (int i = 0; i < got; ++i) {
                        if (res[i].state == CUBLAS_STATUS_SUCCESS && res[i].workspaceSize <= ws_bytes) {
                            entry.valid = true;
                            entry.algo = res[i].algo;
                            entry.ws_needed = res[i].workspaceSize;
                            break;
                        }
                    }
                }
            }
            cleanup();
            if (d.cache.size() >= LtDevice::kMaxCache) {
                const AlgoKey old = d.lru.back();
                d.lru.pop_back();
                d.cache.erase(old);
            }
            d.lru.push_front(key);
            d.cache.emplace(key, std::make_pair(entry, d.lru.begin()));
        }
    }
    if (!entry.valid) return false;

    const cublasLtHandle_t handle = d.handle;
    const CUcontext ctx = d.ctx;
    const cublasLtMatmulAlgo_t algo = entry.algo;
    const size_t ws_use = entry.ws_needed > 0 ? ws_bytes : 0;
    void* const ws_arg = ws_use > 0 ? ws_ptr : nullptr;

    q.submit([&](sycl::handler& h) {
        h.ext_codeplay_enqueue_native_command(
            [handle, ctx, algo, ab_t, cd_t, comp_t, scale_t, is_fp8, X, W, Y, T, N, K, ldy, accumulate, w_scale,
             x_scale, ws_arg, ws_use](const sycl::interop_handle& ih) {
                CtxGuard guard(ctx);
                const CublasLtApi& api_i = lt_api();
                const CUstream cs = ih.get_native_queue<sycl::backend::ext_oneapi_cuda>();
                cublasLtMatmulDesc_t desc = nullptr;
                cublasLtMatrixLayout_t a_lay = nullptr, b_lay = nullptr, c_lay = nullptr;
                auto cleanup = [&] {
                    if (c_lay) api_i.layout_destroy(c_lay);
                    if (b_lay) api_i.layout_destroy(b_lay);
                    if (a_lay) api_i.layout_destroy(a_lay);
                    if (desc) api_i.desc_destroy(desc);
                };
                const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
                const int8_t fast_accum = 1;
                cublasStatus_t st = api_i.desc_create(&desc, comp_t, scale_t);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = api_i.desc_set(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = api_i.desc_set(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
                if (st == CUBLAS_STATUS_SUCCESS && is_fp8) {
                    st = api_i.desc_set(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
                    if (st == CUBLAS_STATUS_SUCCESS && w_scale != nullptr)
                        st = api_i.desc_set(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale));
                    if (st == CUBLAS_STATUS_SUCCESS && x_scale != nullptr)
                        st = api_i.desc_set(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale, sizeof(x_scale));
                }
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = api_i.layout_create(&a_lay, ab_t, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = api_i.layout_create(&b_lay, ab_t, static_cast<uint64_t>(K), static_cast<uint64_t>(T), K);
                if (st == CUBLAS_STATUS_SUCCESS)
                    st = api_i.layout_create(&c_lay, cd_t, static_cast<uint64_t>(N), static_cast<uint64_t>(T), ldy);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    cleanup();
                    throw std::runtime_error("cublasLt descriptor setup failed");
                }

                const float alpha_f = 1.0f, beta_f = accumulate ? 1.0f : 0.0f;
                const uint16_t alpha_h = 0x3c00u, beta_h = accumulate ? 0x3c00u : 0x0000u;
                const void* alpha_p = scale_t == CUDA_R_16F ? static_cast<const void*>(&alpha_h)
                                                            : static_cast<const void*>(&alpha_f);
                const void* beta_p = scale_t == CUDA_R_16F ? static_cast<const void*>(&beta_h)
                                                           : static_cast<const void*>(&beta_f);

#if CUDA_VERSION >= 12030
                const bool rec = ih.ext_codeplay_has_graph();
                CUgraph g = rec ? ih.ext_codeplay_get_native_graph<sycl::backend::ext_oneapi_cuda>() : nullptr;
                if (rec &&
                    cuda_driver().begin(cs, g, nullptr, nullptr, 0, CU_STREAM_CAPTURE_MODE_GLOBAL) != CUDA_SUCCESS) {
                    cleanup();
                    throw std::runtime_error("cuStreamBeginCaptureToGraph failed");
                }
                st = api_i.matmul(handle, desc, alpha_p, W, a_lay, X, b_lay, beta_p, Y, c_lay, Y, c_lay, &algo, ws_arg,
                                  ws_use, reinterpret_cast<cudaStream_t>(cs));
                if (rec && cuda_driver().end(cs, &g) != CUDA_SUCCESS) {
                    cleanup();
                    throw std::runtime_error("cuStreamEndCapture failed");
                }
#else
                st = api_i.matmul(handle, desc, alpha_p, W, a_lay, X, b_lay, beta_p, Y, c_lay, Y, c_lay, &algo, ws_arg,
                                  ws_use, reinterpret_cast<cudaStream_t>(cs));
#endif
                cleanup();
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("cublasLtMatmul failed (status=" + std::to_string(static_cast<int>(st)) +
                                             ")");
                }
            });
    });
    return true;
}

}  // namespace

bool cublaslt_usable(void* stream) {
    if (no_xmx()) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    if (dev.get_backend() != sycl::backend::ext_oneapi_cuda) return false;
    LtDevice& d = lt_device(dev);
    std::lock_guard<std::mutex> lock(d.mu);
    return ensure_init(dev, d);
}

bool cublaslt_fp8_usable(void* stream) {
    if (!cublaslt_usable(stream)) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::device dev = q.get_device();
    LtDevice& d = lt_device(dev);
    {
        std::lock_guard<std::mutex> lock(d.mu);
        if (d.fp8_ok >= 0) return d.fp8_ok == 1;
        // FP8 Tensor Cores require compute capability >= 8.9 (Ada Lovelace / Hopper / Blackwell).
        if (d.cc < 89) {
            d.fp8_ok = 0;
            return false;
        }
    }
    // One-time 64x64x64 functional trial on an isolated queue (0x38 == 1.0 in OCP FP8 E4M3FN).
    constexpr int64_t n = 64;
    auto failed = std::make_shared<bool>(false);
    sycl::queue t(q.get_context(), dev,
                  [failed](const sycl::exception_list& l) { *failed = *failed || l.size() > 0; },
                  sycl::property::queue::in_order{});
    auto* a = sycl::malloc_device<uint8_t>(n * n, t);
    auto* b = sycl::malloc_device<uint8_t>(n * n, t);
    auto* y = sycl::malloc_device<uint16_t>(n * n, t);
    bool ok = a != nullptr && b != nullptr && y != nullptr;
    if (ok) {
        try {
            t.fill<uint8_t>(a, 0x38u, n * n);  // 1.0 in E4M3FN
            t.fill<uint8_t>(b, 0x38u, n * n);
            ok = run_lt_matmul(t, d, LtKind::FP8_BF16, a, b, y, n, n, n, n, false, nullptr, nullptr, nullptr, 0);
            if (ok) {
                t.wait_and_throw();
                uint16_t v = 0;
                t.memcpy(&v, y + n * n - 1, sizeof(v)).wait();
                ok = !*failed && std::fabs(f32_from_bf16(v) - static_cast<float>(n)) < 0.5f;
            }
        } catch (const std::exception&) {
            ok = false;
        }
    }
    t.wait();
    if (a != nullptr) sycl::free(a, t);
    if (b != nullptr) sycl::free(b, t);
    if (y != nullptr) sycl::free(y, t);
    std::lock_guard<std::mutex> lock(d.mu);
    d.fp8_ok = ok ? 1 : 0;
    return ok;
}

bool cublaslt_dense_f32(bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                        int64_t ldy, bool accumulate, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return true;
    if (!cublaslt_usable(stream)) return false;
    if (bf16 && no_bf16_mma()) return false;
    if (ldy <= 0) ldy = N;
    sycl::queue& q = core::Runtime::get().stream(stream);
    LtDevice& d = lt_device(q.get_device());
    if (bf16 && d.cc < 80) return false;
    const core::BudgetGrant ws = acquire_workspace(stream);
    try {
        return run_lt_matmul(q, d, bf16 ? LtKind::BF16_F32 : LtKind::F16_F32, X, W, Y, T, N, K, ldy, accumulate,
                             nullptr, nullptr, ws.ptr, static_cast<size_t>(ws.bytes));
    } catch (const std::exception&) {
        return false;
    }
}

bool cublaslt_dense_f16(const uint16_t* X, const uint16_t* W, uint16_t* Y16, int64_t T, int64_t N, int64_t K,
                        int64_t ldy, bool f16_compute, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return true;
    if (!cublaslt_usable(stream)) return false;
    if (ldy <= 0) ldy = N;
    sycl::queue& q = core::Runtime::get().stream(stream);
    LtDevice& d = lt_device(q.get_device());
    const core::BudgetGrant ws = acquire_workspace(stream);
    try {
        return run_lt_matmul(q, d, f16_compute ? LtKind::F16_F16_C16 : LtKind::F16_F16_C32, X, W, Y16, T, N, K, ldy,
                             false, nullptr, nullptr, ws.ptr, static_cast<size_t>(ws.bytes));
    } catch (const std::exception&) {
        return false;
    }
}

bool cublaslt_fp8_gemm(const uint8_t* X, const uint8_t* W, void* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       bool bf16_out, const float* w_scale, const float* x_scale, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return true;
    if (K % 16 != 0 || N % 16 != 0) return false;
    if (ldy <= 0) ldy = N;
    if (ldy % 16 != 0) return false;
    if (!cublaslt_fp8_usable(stream)) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    LtDevice& d = lt_device(q.get_device());
    const core::BudgetGrant ws = acquire_workspace(stream);
    try {
        return run_lt_matmul(q, d, bf16_out ? LtKind::FP8_BF16 : LtKind::FP8_F32, X, W, Y, T, N, K, ldy, false,
                             w_scale, x_scale, ws.ptr, static_cast<size_t>(ws.bytes));
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace strata::kernels

#endif  // defined(STRATA_CUDA_CUBLASLT)
