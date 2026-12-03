// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/fp8_gemm.cpp - see include/strata/kernels/fp8_gemm.hpp.
#include "strata/kernels/fp8_gemm.hpp"

#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/cublaslt_gemm.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "strata/kernels/rows_cols.hpp"
#include "strata/platform/env.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_fp8_gemm
#include "strata/kernels/device_arch_tag.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>

#if STRATA_ONEDNN_I8
#include "strata/kernels/onednn.hpp"
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#endif

namespace strata::kernels {
namespace {

constexpr float kFp8E4M3Max = 448.0f;

/// Exact OCP FP8 E4M3FN conversion with round-to-nearest-even and saturation to +/-448.0 (never produces NaN from
/// finite/Inf inputs).
inline uint8_t fp8_e4m3_from_f32(float x) noexcept {
    const uint32_t bits = sycl::bit_cast<uint32_t>(x);
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) return static_cast<uint8_t>(sign | 0x7fu);  // NaN
    if (abs_bits >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);  // >= 448.0 -> saturate
    const float ax = sycl::bit_cast<float>(abs_bits);
    if (ax < 0.015625f) {  // subnormal range [0, 2^-6)
        const uint32_t m = static_cast<uint32_t>(sycl::rint(ax * 512.0f));
        if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | m);
    }
    uint32_t e4 = ((abs_bits >> 23) & 0xffu) - 120u;
    const uint32_t m23 = abs_bits & 0x7fffffu;
    const uint32_t round_bit = (m23 >> 19) & 1u;
    const uint32_t sticky = (m23 & 0x7ffffu) != 0u ? 1u : 0u;
    const uint32_t lsb = (m23 >> 20) & 1u;
    uint32_t m3 = (m23 >> 20) + ((round_bit & (sticky | lsb)) ? 1u : 0u);
    if (m3 == 8u) {
        m3 = 0u;
        ++e4;
    }
    if (e4 > 15u || (e4 == 15u && m3 >= 7u)) {
        e4 = 15u;
        m3 = 6u;
    }
    return static_cast<uint8_t>(sign | (e4 << 3) | m3);
}

constexpr size_t kQuantWg = 256;

template <bool SRC_BF16>
struct RowsFp8F16Kernel {
    const uint16_t* x16;
    uint8_t* out_fp8;
    float* scales;
    int64_t K;

    [[sycl::reqd_work_group_size(kQuantWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        const uint16_t* xr = x16 + r * K;
        uint8_t* qr = out_fp8 + r * K;
        float amax = 0.0f;
        for (int64_t k = lid; k < K; k += static_cast<int64_t>(kQuantWg)) {
            const float v = SRC_BF16 ? f32_from_bf16(xr[k]) : f32_from_f16(xr[k]);
            amax = sycl::fmax(amax, sycl::fabs(v));
        }
        amax = sycl::reduce_over_group(it.get_group(), amax, sycl::maximum<float>{});
        const float sc = amax > 0.0f ? (amax / kFp8E4M3Max) : 1.0f;
        const float inv = amax > 0.0f ? (kFp8E4M3Max / amax) : 0.0f;
        if (lid == 0) scales[r] = sc;
        for (int64_t k = lid; k < K; k += static_cast<int64_t>(kQuantWg)) {
            const float v = SRC_BF16 ? f32_from_bf16(xr[k]) : f32_from_f16(xr[k]);
            qr[k] = fp8_e4m3_from_f32(v * inv);
        }
    }
};

struct RowsFp8F32Kernel {
    const float* x;
    int64_t ldx;
    uint8_t* out_fp8;
    float* scales;
    int64_t K;

    [[sycl::reqd_work_group_size(kQuantWg)]]
    void operator()(sycl::nd_item<1> it) const {
        const int64_t r = static_cast<int64_t>(it.get_group(0));
        const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
        const float* xr = x + r * ldx;
        uint8_t* qr = out_fp8 + r * K;
        float amax = 0.0f;
        for (int64_t k = lid; k < K; k += static_cast<int64_t>(kQuantWg)) {
            amax = sycl::fmax(amax, sycl::fabs(xr[k]));
        }
        amax = sycl::reduce_over_group(it.get_group(), amax, sycl::maximum<float>{});
        const float sc = amax > 0.0f ? (amax / kFp8E4M3Max) : 1.0f;
        const float inv = amax > 0.0f ? (kFp8E4M3Max / amax) : 0.0f;
        if (lid == 0) scales[r] = sc;
        for (int64_t k = lid; k < K; k += static_cast<int64_t>(kQuantWg)) {
            qr[k] = fp8_e4m3_from_f32(xr[k] * inv);
        }
    }
};

// ---- Vendor 3: AMD GFX12 (RDNA4) native WMMA FP8 E4M3 SYCL kernel (free & contrib-llvm) ----
// 64x64 output tile per work-group (4 wave32 subgroups = 128 threads, 2x2 warps, each warp computes 2x2 of 16x16 tiles),
// K step 32 (two 16-wide WMMA steps per SLM load).
template <bool BF16_OUT>
struct Gfx12Fp8GemmKernel {
    static constexpr int kBm = 64;
    static constexpr int kBn = 64;
    static constexpr int kBk = 32;
    static constexpr int kSld = kBk + 8;  // +8 byte padding avoids LDS bank conflicts on 8-byte loads
    static constexpr size_t kWg = 128;    // 4 wave32 subgroups

    const uint8_t* X;
    const float* sx;
    const uint8_t* W;
    const float* sw;
    const float* bias;
    void* Y;
    int64_t T, N, K, ldy;
    sycl::local_accessor<uint8_t, 1> smem;

    [[sycl::reqd_work_group_size(kWg), sycl::reqd_sub_group_size(32)]]
    void operator()(sycl::nd_item<2> it) const {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && defined(__GFX12__)
        using fv8 = float __attribute__((ext_vector_type(8)));
        using iv2 = int __attribute__((ext_vector_type(2)));
        const int64_t bm = static_cast<int64_t>(it.get_group(0)) * kBm;
        const int64_t bn = static_cast<int64_t>(it.get_group(1)) * kBn;
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int warp = lid >> 5;
        const int lane = lid & 31;
        const int wm = (warp >> 1) * 32;  // 0 or 32
        const int wn = (warp & 1) * 32;   // 0 or 32
        const int lo = lane & 15;
        const int hi = lane >> 4;  // 0 or 1

        uint8_t* sa = smem.get_multi_ptr<sycl::access::decorated::no>().get();
        uint8_t* sb = sa + kBm * kSld;

        fv8 acc[2][2];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) acc[mi][ni] = fv8{0, 0, 0, 0, 0, 0, 0, 0};

        // Load 16 bytes per thread per tile (64 * 32 / 128 = 16 bytes each)
        const int load_r = lid >> 1;          // 0..63
        const int load_c = (lid & 1) * 16;    // 0 or 16
        for (int64_t k0 = 0; k0 < K; k0 += kBk) {
            const int64_t gx = bm + load_r;
            const int64_t gw = bn + load_r;
            sycl::uint4 va{0, 0, 0, 0};
            sycl::uint4 vb{0, 0, 0, 0};
            if (gx < T) va = *reinterpret_cast<const sycl::uint4*>(X + gx * K + k0 + load_c);
            if (gw < N) vb = *reinterpret_cast<const sycl::uint4*>(W + gw * K + k0 + load_c);
            *reinterpret_cast<sycl::uint4*>(sa + load_r * kSld + load_c) = va;
            *reinterpret_cast<sycl::uint4*>(sb + load_r * kSld + load_c) = vb;
            sycl::group_barrier(it.get_group());

#pragma unroll
            for (int ks = 0; ks < kBk; ks += 16) {
                iv2 fa[2], fb[2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const uint8_t* pa = sa + (wm + mi * 16 + lo) * kSld + ks + hi * 8;
                    __builtin_memcpy(&fa[mi], pa, 8);
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const uint8_t* pb = sb + (wn + ni * 16 + lo) * kSld + ks + hi * 8;
                    __builtin_memcpy(&fb[ni], pb, 8);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni)
                        acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa[mi], fb[ni], acc[mi][ni]);
            }
            sycl::group_barrier(it.get_group());
        }

        // Fused epilogue: scale by sx[t] * sw[n] + bias[n], store FP32 or BF16.
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int64_t col = bn + wn + ni * 16 + lo;
            if (col >= N) continue;
            const float wsc = sw != nullptr ? sw[col] : 1.0f;
            const float bval = bias != nullptr ? bias[col] : 0.0f;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int64_t row = bm + wm + mi * 16 + hi * 8 + e;
                    if (row >= T) continue;
                    const float xsc = sx != nullptr ? sx[row] : 1.0f;
                    const float val = acc[mi][ni][e] * (xsc * wsc) + bval;
                    if constexpr (BF16_OUT) {
                        static_cast<uint16_t*>(Y)[row * ldy + col] = bf16_from_f32(val);
                    } else {
                        static_cast<float*>(Y)[row * ldy + col] = val;
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }
};

bool launch_gfx12_fp8(sycl::queue& q, const uint8_t* X, const float* sx, const uint8_t* W, const float* sw,
                      const float* bias, void* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out) {
    if (K % 32 != 0) return false;
    const size_t gm = static_cast<size_t>((T + 63) / 64);
    const size_t gn = static_cast<size_t>((N + 63) / 64);
    constexpr size_t kSmemBytes = size_t{2} * 64 * (32 + 8);
    auto run = [&](auto bf_tag) {
        constexpr bool BF = decltype(bf_tag)::value;
        using K_t = Gfx12Fp8GemmKernel<BF>;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint8_t, 1> smem(sycl::range<1>(kSmemBytes), h);
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gm * K_t::kWg, gn), sycl::range<2>(K_t::kWg, 1)),
                           K_t{X, sx, W, sw, bias, Y, T, N, K, ldy, smem});
        });
    };
    if (bf16_out) run(std::true_type{});
    else run(std::false_type{});
    return true;
}

bool gfx12_fp8_ok(sycl::queue& q) {
    if (no_xmx() || wmma_gfx(q.get_device()) != 12) return false;
    static core::PerDevice<int> verified;
    return verified.get(q.get_device(), [&q] {
        constexpr int64_t n = 64;
        auto failed = std::make_shared<bool>(false);
        sycl::queue t(q.get_context(), q.get_device(),
                      [failed](const sycl::exception_list& l) { *failed = *failed || l.size() > 0; },
                      sycl::property::queue::in_order{});
        auto* a = sycl::malloc_device<uint8_t>(n * n, t);
        auto* b = sycl::malloc_device<uint8_t>(n * n, t);
        auto* y = sycl::malloc_device<float>(n * n, t);
        int ok = 0;
        if (a && b && y) {
            try {
                t.fill<uint8_t>(a, 0x38u, n * n);  // 1.0 in OCP E4M3FN
                t.fill<uint8_t>(b, 0x38u, n * n);
                if (launch_gfx12_fp8(t, a, nullptr, b, nullptr, nullptr, y, n, n, n, n, false)) {
                    t.wait_and_throw();
                    float v = 0.0f;
                    t.memcpy(&v, y + n * n - 1, sizeof(v)).wait();
                    ok = (!*failed && std::fabs(v - static_cast<float>(n)) < 0.5f) ? 1 : 0;
                }
            } catch (const std::exception&) {
                ok = 0;
            }
        }
        t.wait();
        if (a) sycl::free(a, t);
        if (b) sycl::free(b, t);
        if (y) sycl::free(y, t);
        return ok;
    }) == 1;
}

#if STRATA_ONEDNN_I8
// ---- Vendor 2: Intel GPU oneDNN FP8 E4M3 matmul (free & contrib-llvm) ----
struct DnnlFp8 {
    std::optional<dnnl::engine> eng;
    int usable = -1;  // -1: untested, 0: no, 1: yes
    using Key = std::tuple<int64_t, int64_t, int64_t, int64_t, bool, bool>;
    std::map<Key, std::optional<dnnl::matmul>> prims;
};

struct DnnlFp8Stream {
    explicit DnnlFp8Stream(sycl::queue&) {}
    std::optional<dnnl::stream> s;
};

std::mutex g_dnnl_fp8_mu;
std::unordered_map<sycl::device, DnnlFp8> g_dnnl_fp8;

bool onednn_fp8_exec(sycl::queue& q, const uint8_t* X, const float* sx, const uint8_t* W, const float* sw,
                     const float* bias, void* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out) {
    using namespace dnnl;
    onednn_quiet();
    std::lock_guard<std::mutex> lock(g_dnnl_fp8_mu);
    DnnlFp8& d = g_dnnl_fp8[q.get_device()];
    if (!d.eng) {
        try {
            d.eng = sycl_interop::make_engine(q.get_device(), q.get_context());
        } catch (const std::exception&) {
            d.usable = 0;
            return false;
        }
    }
    const auto key = std::make_tuple(T, N, K, ldy, bias != nullptr, bf16_out);
    const memory::desc a_md({T, K}, memory::data_type::f8_e4m3, memory::format_tag::ab);
    const memory::desc w_md({K, N}, memory::data_type::f8_e4m3, memory::format_tag::ba);
    const memory::desc b_md({1, N}, memory::data_type::f32, memory::format_tag::ab);
    const memory::desc y_md({T, N}, bf16_out ? memory::data_type::bf16 : memory::data_type::f32, memory::dims{ldy, 1});
    auto it = d.prims.find(key);
    if (it == d.prims.end()) {
        if (d.prims.size() >= 512) d.prims.clear();
        std::optional<matmul> prim;
        try {
            primitive_attr attr;
            if (sx != nullptr) attr.set_scales(DNNL_ARG_SRC, 3, {1, K}, memory::data_type::f32);
            if (sw != nullptr) attr.set_scales_mask(DNNL_ARG_WEIGHTS, 1 << 1);
            const auto pd = bias != nullptr ? matmul::primitive_desc(*d.eng, a_md, w_md, b_md, y_md, attr)
                                            : matmul::primitive_desc(*d.eng, a_md, w_md, y_md, attr);
            if (std::strncmp(pd.impl_info_str(), "ref", 3) != 0) prim.emplace(pd);
        } catch (const std::exception&) {
            prim.reset();
        }
        it = d.prims.emplace(key, std::move(prim)).first;
    }
    if (!it->second) return false;
    try {
        DnnlFp8Stream& ds = core::Runtime::of_queue(q).queue_item<DnnlFp8Stream>(q);
        if (!ds.s) ds.s = sycl_interop::make_stream(*d.eng, q);
        const auto usm = sycl_interop::memory_kind::usm;
        auto mem = [&](const memory::desc& md, const void* p) {
            return sycl_interop::make_memory(md, *d.eng, usm, const_cast<void*>(p));
        };
        std::unordered_map<int, memory> args = {
            {DNNL_ARG_SRC, mem(a_md, X)},
            {DNNL_ARG_WEIGHTS, mem(w_md, W)},
            {DNNL_ARG_DST, mem(y_md, Y)},
        };
        if (sx != nullptr)
            args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,
                         mem(memory::desc({T, 1}, memory::data_type::f32, memory::format_tag::ab), sx));
        if (sw != nullptr)
            args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS,
                         mem(memory::desc({N}, memory::data_type::f32, memory::format_tag::a), sw));
        if (bias != nullptr) args.emplace(DNNL_ARG_BIAS, mem(b_md, bias));
        it->second->execute(*ds.s, args);
        return true;
    } catch (const std::exception&) {
        it->second.reset();
        return false;
    }
}

bool onednn_fp8_ok(sycl::queue& q) {
    if (no_xmx()) return false;
    const sycl::device dev = q.get_device();
    // oneDNN's GPU engine runs on the Level Zero and OpenCL backends; the trial product below decides the rest
    const sycl::backend be = dev.get_backend();
    if (!dev.is_gpu() || (be != sycl::backend::ext_oneapi_level_zero && be != sycl::backend::opencl)) return false;
    {
        std::lock_guard<std::mutex> lock(g_dnnl_fp8_mu);
        const DnnlFp8& d = g_dnnl_fp8[dev];
        if (d.usable >= 0) return d.usable == 1;
    }
    constexpr int64_t n = 64;
    auto failed = std::make_shared<bool>(false);
    sycl::queue t(q.get_context(), dev,
                  [failed](const sycl::exception_list& l) { *failed = *failed || l.size() > 0; },
                  sycl::property::queue::in_order{});
    auto* a = sycl::malloc_device<uint8_t>(n * n, t);
    auto* b = sycl::malloc_device<uint8_t>(n * n, t);
    auto* sc = sycl::malloc_device<float>(n, t);
    auto* y = sycl::malloc_device<uint16_t>(n * n, t);
    int ok = 0;
    if (a && b && sc && y) {
        try {
            t.fill<uint8_t>(a, 0x38u, n * n);
            t.fill<uint8_t>(b, 0x38u, n * n);
            t.fill<float>(sc, 1.0f, n);
            if (onednn_fp8_exec(t, a, sc, b, sc, nullptr, y, n, n, n, n, true)) {
                t.wait_and_throw();
                uint16_t v = 0;
                t.memcpy(&v, y + n * n - 1, sizeof(v)).wait();
                ok = (!*failed && std::fabs(f32_from_bf16(v) - static_cast<float>(n)) < 0.5f) ? 1 : 0;
            }
        } catch (const std::exception&) {
            ok = 0;
        }
    }
    t.wait();
    if (a) sycl::free(a, t);
    if (b) sycl::free(b, t);
    if (sc) sycl::free(sc, t);
    if (y) sycl::free(y, t);
    std::lock_guard<std::mutex> lock(g_dnnl_fp8_mu);
    g_dnnl_fp8[dev].usable = ok;
    return ok == 1;
}
#endif

}  // namespace

void rows_fp8_f16(const uint16_t* x16, bool src_bf16, int64_t rows, int64_t K, uint8_t* out_fp8, float* scales,
                  void* stream) {
    if (rows <= 0 || K <= 0) return;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::nd_range<1> r(sycl::range<1>(static_cast<size_t>(rows) * kQuantWg), sycl::range<1>(kQuantWg));
    sycl::event ev = src_bf16 ? q.parallel_for(r, RowsFp8F16Kernel<true>{x16, out_fp8, scales, K})
                              : q.parallel_for(r, RowsFp8F16Kernel<false>{x16, out_fp8, scales, K});
    if (!stream) core::Runtime::get().wait(ev, "rows_fp8_f16");
}

void rows_fp8_f32(const float* x, int64_t ldx, int64_t rows, int64_t K, uint8_t* out_fp8, float* scales, void* stream) {
    if (rows <= 0 || K <= 0) return;
    if (ldx <= 0) ldx = K;
    sycl::queue& q = core::Runtime::get().stream(stream);
    const sycl::nd_range<1> r(sycl::range<1>(static_cast<size_t>(rows) * kQuantWg), sycl::range<1>(kQuantWg));
    sycl::event ev = q.parallel_for(r, RowsFp8F32Kernel{x, ldx, out_fp8, scales, K});
    if (!stream) core::Runtime::get().wait(ev, "rows_fp8_f32");
}

void fp8_scale_f32(float* y, int64_t T, int64_t N, int64_t ldy, const float* sx, const float* sw, const float* bias,
                   void* stream) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    sycl::queue& q = core::Runtime::get().stream(stream);
    for_rows_cols(q, T, N, [=](int64_t t, int64_t n) {
        const float xsc = sx != nullptr ? sx[t] : 1.0f;
        const float wsc = sw != nullptr ? sw[n] : 1.0f;
        const float bval = bias != nullptr ? bias[n] : 0.0f;
        y[t * ldy + n] = y[t * ldy + n] * (xsc * wsc) + bval;
    });
    if (!stream) q.wait();
}

void fp8_scale_bf16_inplace(uint16_t* y16, int64_t T, int64_t N, int64_t ldy, const float* sx, const float* sw,
                            const float* bias, void* stream) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    sycl::queue& q = core::Runtime::get().stream(stream);
    for_rows_cols(q, T, N, [=](int64_t t, int64_t n) {
        const float xsc = sx != nullptr ? sx[t] : 1.0f;
        const float wsc = sw != nullptr ? sw[n] : 1.0f;
        const float bval = bias != nullptr ? bias[n] : 0.0f;
        y16[t * ldy + n] = bf16_from_f32(f32_from_bf16(y16[t * ldy + n]) * (xsc * wsc) + bval);
    });
    if (!stream) q.wait();
}

bool fp8_gemm_ok(void* stream) {
    if (no_xmx()) return false;
    sycl::queue& q = core::Runtime::get().stream(stream);
    if (cublaslt_fp8_usable(stream)) return true;
#if STRATA_ONEDNN_I8
    if (onednn_fp8_ok(q)) return true;
#endif
    if (gfx12_fp8_ok(q)) return true;
    return false;
}

bool fp8_gemm(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, const float* bias, void* Y,
              int64_t T, int64_t N, int64_t K, int64_t ldy, bool bf16_out, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return true;
    if (ldy <= 0) ldy = N;
    sycl::queue& q = core::Runtime::get().stream(stream);
    // 1. NVIDIA CUDA sm_89+ via cublasLt (contrib-llvm only)
    if (cublaslt_fp8_gemm(X, W, Y, T, N, K, ldy, bf16_out, nullptr, nullptr, stream)) {
        if (sx != nullptr || sw != nullptr || bias != nullptr) {
            if (bf16_out) fp8_scale_bf16_inplace(static_cast<uint16_t*>(Y), T, N, ldy, sx, sw, bias, stream);
            else fp8_scale_f32(static_cast<float*>(Y), T, N, ldy, sx, sw, bias, stream);
        } else if (!stream) {
            q.wait();
        }
        return true;
    }
#if STRATA_ONEDNN_I8
    // 2. Intel GPU via oneDNN f8_e4m3 (free & contrib-llvm)
    if (onednn_fp8_ok(q) && onednn_fp8_exec(q, X, sx, W, sw, bias, Y, T, N, K, ldy, bf16_out)) {
        if (!stream) q.wait();
        return true;
    }
#endif
    // 3. AMD RDNA4 (GFX12) native WMMA FP8 kernel (free & contrib-llvm)
    if (gfx12_fp8_ok(q) && launch_gfx12_fp8(q, X, sx, W, sw, bias, Y, T, N, K, ldy, bf16_out)) {
        if (!stream) q.wait();
        return true;
    }
    return false;
}

bool fp8_gemm_grouped(const uint8_t* X, const float* sx, const uint8_t* W, const float* sw, int64_t w_stride,
                      int64_t sw_stride, float* Y, const int32_t* bounds, int G, int64_t N, int64_t K, void* stream) {
    if (G <= 0 || N <= 0 || K <= 0) return true;
    if (!fp8_gemm_ok(stream)) return false;
    for (int e = 0; e < G; ++e) {
        const int64_t r0 = bounds[e];
        const int64_t rows = static_cast<int64_t>(bounds[e + 1]) - r0;
        if (rows <= 0) continue;
        if (!fp8_gemm(X + r0 * K, sx != nullptr ? sx + r0 : nullptr, W + e * w_stride,
                      sw != nullptr ? sw + e * sw_stride : nullptr, nullptr, Y + r0 * N, rows, N, K, N, false,
                      stream)) {
            return false;
        }
    }
    return true;
}

}  // namespace strata::kernels
