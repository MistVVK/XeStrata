// SPDX-FileCopyrightText: 2026 ArcHitecture contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/xmx_gemm.cpp - see include/strata/kernels/xmx_gemm.hpp.
//
// The scheme of intel/llvm's joint_matrix performance tests (joint_matrix_bf16_fill_k_cache): a sub-group computes a
// 32 x 64 tile of Y as 4 x 4 accumulators of 8 x 16, K advances 32 at a time.  The work-groups are numbered in strips
// of GM row tiles, so the ones running at once share both their A and their B tiles in the cache: without the strips
// the wide products (N 10240) ran at 105 TFLOP/s, with them at 140-150, oneMKL at 158.  W is the B operand read
// column-major straight from its rows, as fast as the VNNI-packed layout the XMX engines take natively (143-153
// TFLOP/s against 142-147 for the wide products), while the dequantizers write row-major twice as fast as packed (the
// 2026-10-02-xmx-gemm record).
// The tests' prefetch of the next A and B tiles (joint_matrix_prefetch) is left out: it gained nothing (B70, Gyro-M
// 32K prefill 2,137 tok/s with it and without, IGC 2.41.9, 2026-10-22), and since intel/llvm v7.2.0 IGC 2.28 does
// not build a kernel with it ("Failed to resolve matrix prefetch pointer type").
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/per_device.hpp"
#include "dp4a_gemm.hpp"
#include "mma_gemm.hpp"
#include "amd_wmma.hpp"
#include "strata/kernels/matrix_report.hpp"
#include "device_target.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_xmx_gemm
#include "strata/kernels/device_arch_tag.hpp"
#include "device_caps.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>

namespace strata::kernels {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace ix = sycl::ext::intel::experimental::matrix;
namespace syclex = sycl::ext::oneapi::experimental;
using bf16_t = sycl::ext::oneapi::bfloat16;

constexpr int TM = 8, TN = 16, TK = 16;     // one XMX tile (FP16 and BF16)
constexpr int SGM = 4, SGN = 4;             // accumulators a sub-group
constexpr int MS = TM * SGM, NS = TN * SGN; // a sub-group's tile of Y: 32 x 64
[[maybe_unused]] constexpr int KC = 32;     // K a step (unused where the device compile leaves out tile())

template<typename E>
inline auto global(const E* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
        const_cast<E*>(p));
}

#if !STRATA_DEVICE_NOT_INTEL
// One sub-group's tile at (m0, n0) of a WM x WN work-group tile at (wm0, wn0), accumulating K in [kb, ke).
// CM / CN: the tile may cross the last row / column, so its loads and stores are the bounds-checked ones (the others
// read past nothing).  ACC: Y += the product (a template argument: as a run-time flag the default products ran 6 times
// slower).  A is double-buffered in registers (a[2][SGM]) and each B tile b[j] is immediately refetched for the next
// TK=16 step right after its 4 DPAS MADs complete, hiding 2D block load latency without joint_matrix_prefetch (which
// IGC 2.28 rejects) while staying well under the 256-GRF budget (~192 GRFs live).
template<typename E, int WM, int WN, bool CM, bool CN, bool ACC>
inline void tile(sycl::sub_group sg, int sgid, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy, int64_t wm0, int64_t wn0, int64_t kb, int64_t ke) {
    constexpr int NSG_N = WN / NS;
    const int64_t m0 = wm0 + (int64_t) (sgid / NSG_N) * MS, n0 = wn0 + (int64_t) (sgid % NSG_N) * NS;
    if constexpr (CM || CN) {
        if (m0 >= T || n0 >= N) return;
    }
    // A column-major B tile past the last row of W is read from the last 16 rows instead (its columns of Y are not
    // stored): the bounds-checked column-major load lost the device.
    int64_t bn[SGN];
    for (int j = 0; j < SGN; ++j) bn[j] = CN ? sycl::min(n0 + (int64_t) j * TN, N - TN) : n0 + (int64_t) j * TN;
    const auto gx = global(X), gw = global(W);
    const auto gy = global(Y);
    mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, TM, TN> c[SGM][SGN];
#pragma unroll
    for (int i = 0; i < SGM; ++i)
#pragma unroll
        for (int j = 0; j < SGN; ++j) {
            if constexpr (!ACC) mx::joint_matrix_fill(sg, c[i][j], 0.0f);
            else if constexpr (CM || CN)
                ix::joint_matrix_load_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, T, N, m0 + (int64_t) i * TM,
                                              n0 + (int64_t) j * TN);
            else
                mx::joint_matrix_load(sg, c[i][j], gy + (m0 + (int64_t) i * TM) * ldy + n0 + (int64_t) j * TN, ldy,
                                      mx::layout::row_major);
        }
    if (kb < ke) {
        mx::joint_matrix<sycl::sub_group, E, mx::use::a, TM, TK, mx::layout::row_major> a[2][SGM];
        mx::joint_matrix<sycl::sub_group, E, mx::use::b, TK, TN, mx::layout::col_major> b[SGN];
        auto load_a = [&](int slot, int64_t k) {
#pragma unroll
            for (int i = 0; i < SGM; ++i) {
                if constexpr (CM) ix::joint_matrix_load_checked(sg, a[slot][i], gx, K, T, K, m0 + (int64_t) i * TM, k);
                else mx::joint_matrix_load(sg, a[slot][i], gx + (m0 + (int64_t) i * TM) * K + k, K);
            }
        };
        load_a(0, kb);
#pragma unroll
        for (int j = 0; j < SGN; ++j) mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + kb, K);
        for (int64_t k0 = kb; k0 < ke; k0 += KC) {
            // Half 0 (k = k0): prefetch A for k0 + TK into slot 1, overlap B[j] refetch for k0 + TK with MADs.
            const int64_t k1 = k0 + TK;
            const bool has1 = k1 < ke;
            if (has1) load_a(1, k1);
#pragma unroll
            for (int j = 0; j < SGN; ++j) {
#pragma unroll
                for (int i = 0; i < SGM; ++i) mx::joint_matrix_mad(sg, c[i][j], a[0][i], b[j], c[i][j]);
                if (has1) mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k1, K);
            }
            if (!has1) break;
            // Half 1 (k = k0 + TK): prefetch A for k0 + KC into slot 0, overlap B[j] refetch for k0 + KC with MADs.
            const int64_t k2 = k0 + KC;
            const bool has2 = k2 < ke;
            if (has2) load_a(0, k2);
#pragma unroll
            for (int j = 0; j < SGN; ++j) {
#pragma unroll
                for (int i = 0; i < SGM; ++i) mx::joint_matrix_mad(sg, c[i][j], a[1][i], b[j], c[i][j]);
                if (has2) mx::joint_matrix_load(sg, b[j], gw + bn[j] * K + k2, K);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < SGM; ++i)
#pragma unroll
        for (int j = 0; j < SGN; ++j) {
            if constexpr (CM || CN)
                ix::joint_matrix_store_checked(sg, c[i][j], gy, ldy, mx::layout::row_major, T, N, m0 + (int64_t) i * TM,
                                               n0 + (int64_t) j * TN);
            else
                mx::joint_matrix_store(sg, c[i][j], gy + (m0 + (int64_t) i * TM) * ldy + n0 + (int64_t) j * TN, ldy,
                                       mx::layout::row_major);
        }
}

template<typename E, int WM, int WN, bool ACC = false>
inline void tile_any(sycl::sub_group sg, int sgid, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy, int64_t wm0, int64_t wn0, int64_t kb, int64_t ke) {
    if (wm0 + WM <= T && wn0 + WN <= N)
        tile<E, WM, WN, false, false, ACC>(sg, sgid, X, W, Y, T, N, K, ldy, wm0, wn0, kb, ke);
    else tile<E, WM, WN, true, true, ACC>(sg, sgid, X, W, Y, T, N, K, ldy, wm0, wn0, kb, ke);
}
#endif

// The kernels are functors whose properties ask for the large register file (the 16 accumulators and their operands
// spill with 128 registers) and 16-wide sub-groups.  Their arguments are their own members: a functor wrapping the
// kernel lambda passed the captures as one by-value struct, and the same code ran 8-30% slower.
#define STRATA_XMX_PROPERTIES                                                                                          \
    auto get(syclex::properties_tag) const {                                                                           \
        return syclex::properties{sycl::ext::intel::experimental::grf_size<256>, syclex::sub_group_size<16>};         \
    }

template<typename E, int WM, int WN, bool ACC = false>
struct GemmKernel {
    const E* X;
    const E* W;
    float* Y;
    int64_t T, N, K, ldy, nM, nN, kslice, gm_strip;
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t) it.get_group(0);
        const int64_t slice = g / (nM * nN), rem = g % (nM * nN);
        const int64_t strip = rem / (gm_strip * nN), r = rem % (gm_strip * nN);
        const int64_t gm = std::min<int64_t>(gm_strip, nM - strip * gm_strip);
        const int64_t tm = strip * gm_strip + r % gm, tn = r / gm;
        const int64_t kb = slice * kslice, ke = std::min<int64_t>(K, kb + kslice);
        tile_any<E, WM, WN, ACC>(sg, (int) sg.get_group_linear_id(), X, W, Y + slice * T * ldy, T, N, K, ldy,
                                 tm * WM, tn * WN, kb, ke);
#endif
    }
    STRATA_XMX_PROPERTIES
};

template<int WM, int WN>
struct GroupedKernel {
    const sycl::half* X;
    const sycl::half* W;
    float* Y;
    const int32_t* bounds;
    int64_t w_stride, tiles_m, nN, N, K;
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int64_t g = (int64_t) it.get_group(0);
        const int64_t ex = g / (tiles_m * nN), r = g % (tiles_m * nN), tm = r / nN, tn = r % nN;
        const int64_t row0 = bounds[ex], rows = bounds[ex + 1] - row0;
        if (tm * WM >= rows) return;   // the expert has fewer rows than the launch allows for
        tile_any<sycl::half, WM, WN>(sg, (int) sg.get_group_linear_id(), X + row0 * K, W + ex * w_stride,
                                     Y + row0 * N, rows, N, K, N, tm * WM, tn * WN, 0, K);
#endif
    }
    STRATA_XMX_PROPERTIES
};

template<int WM, int WN>
struct GroupedIndirectKernel {
    const sycl::half* X;
    const sycl::half* W;
    float* Y;
    const int32_t* bounds;
    const uint32_t* tile_map;
    const uint32_t* tile_cnt;
    int64_t w_stride, nN, N, K, num_wgs;
    void operator()(sycl::nd_item<1> it) const {
#if STRATA_DEVICE_NOT_INTEL
        (void) it;
#else
        const auto sg = it.get_sub_group();
        const int sg_id = (int) sg.get_group_linear_id();
        const int64_t total_work = (int64_t) (*tile_cnt) * nN;
        for (int64_t wi = (int64_t) it.get_group(0); wi < total_work; wi += num_wgs) {
            const uint32_t ent = tile_map[wi / nN];
            const int64_t ex = (int64_t) (ent >> 20);
            const int64_t tm = (int64_t) (ent & 0xfffffu);
            const int64_t tn = wi % nN;
            const int64_t row0 = bounds[ex], rows = bounds[ex + 1] - row0;
            tile_any<sycl::half, WM, WN>(sg, sg_id, X + row0 * K, W + ex * w_stride, Y + row0 * N, rows, N, K, N,
                                         tm * WM, tn * WN, 0, K);
        }
#endif
    }
    STRATA_XMX_PROPERTIES
};
#undef STRATA_XMX_PROPERTIES

template<typename E, int WM, int WN, bool ACC = false>
sycl::event launch_raw(sycl::queue& q, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       int64_t ns, int64_t kslice) {
    constexpr int NSG = (WM / MS) * (WN / NS);
    const int64_t nM = (T + WM - 1) / WM, nN = (N + WN - 1) / WN;
    const int64_t gm = (K >= 8192 && WM <= 128) ? 4 : 2;
    return q.parallel_for(sycl::nd_range<1>((size_t) (ns * nM * nN * NSG * 16), (size_t) NSG * 16),
                          GemmKernel<E, WM, WN, ACC>{X, W, Y, T, N, K, ldy, nM, nN, kslice, gm});
}

// Split-K wrapper for xmx_gemm (C11 / W0-3 contract): for short-to-medium prompts (T <= 256) with large K, shares
// BudgetSlot::SplitKWorkspace with mma_gemm, shrinking ns to fit the grant and falling back to ns=1 without error.
template<typename E, int WM, int WN, bool ACC = false>
sycl::event launch(sycl::queue& q, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    constexpr int NSG = (WM / MS) * (WN / NS);
    if (T > 0 && T <= 256 && K >= (int64_t) 8 * KC && !no_xmx()) {
        const int64_t cu = (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>();
        const int64_t tiles = ((T + WM - 1) / WM) * ((N + WN - 1) / WN);
        // In GRF256 mode a 16-lane compute unit runs ~4 concurrent sub-groups.
        const int64_t target_wgs = std::max<int64_t>(1, (cu * 4) / NSG);
        if (cu >= 16 && tiles < target_wgs) {
            const int64_t by_cu = (target_wgs + tiles - 1) / tiles;
            const int64_t by_k = K / ((int64_t) 8 * KC);
            const int64_t ns_want = std::clamp<int64_t>(std::min(by_cu, by_k), 1, 16);
            if (ns_want >= 2) {
                const xe::SplitKGrant grant = xe::acquire_split_k(q, ns_want, T, N);
                if (grant.ptr != nullptr && grant.slices >= 2) {
                    const int64_t kslice = (K / grant.slices + KC - 1) / KC * KC;
                    const int64_t ns = (K + kslice - 1) / kslice;
                    if (ns >= 2) {
                        launch_raw<E, WM, WN, false>(q, X, W, grant.ptr, T, N, K, N, ns, kslice);
                        return xe::reduce_split_k(q, grant.ptr, Y, ns, T, N, ldy, ACC);
                    }
                }
            }
        }
    }
    return launch_raw<E, WM, WN, ACC>(q, X, W, Y, T, N, K, ldy, 1, K);
}

// The work-group tile: small-T tiles (WM = 32 / 64) avoid idle sub-groups and maximize N-tile + Split-K parallelism
// on short prompts; large-T tiles (128 / 256) maximize L1/L2 reuse across sub-groups.  Row thresholds scale with the
// device's compute units.
template<typename E, bool ACC = false>
sycl::event dispatch(sycl::queue& q, const E* X, const E* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    const int64_t many = xe::fill_rows(q, 4096), few = xe::fill_rows(q, 1024);
    if (T <= 32) {
        if (N <= 128) return launch<E, 32, 64, ACC>(q, X, W, Y, T, N, K, ldy);
        return launch<E, 32, 128, ACC>(q, X, W, Y, T, N, K, ldy);
    }
    if (T <= 64) {
        if (N <= 128) return launch<E, 64, 64, ACC>(q, X, W, Y, T, N, K, ldy);
        return launch<E, 64, 128, ACC>(q, X, W, Y, T, N, K, ldy);
    }
    if (T <= 128) {
        if (N <= 64) return launch<E, 128, 64, ACC>(q, X, W, Y, T, N, K, ldy);
        if (N <= 2048) return launch<E, 128, 128, ACC>(q, X, W, Y, T, N, K, ldy);
        return launch<E, 128, 256, ACC>(q, X, W, Y, T, N, K, ldy);
    }
    if (N <= 64) return launch<E, 256, 64, ACC>(q, X, W, Y, T, N, K, ldy);
    if (T >= many) {
        if (N <= 128) return launch<E, 256, 128, ACC>(q, X, W, Y, T, N, K, ldy);
        if (N <= 384 && K >= 4096) return launch<E, 128, 512, ACC>(q, X, W, Y, T, N, K, ldy);
        return launch<E, 256, 256, ACC>(q, X, W, Y, T, N, K, ldy);
    }
    if (N <= 512 || (T < few && N < 2048)) return launch<E, 128, 256, ACC>(q, X, W, Y, T, N, K, ldy);
    return launch<E, 256, 256, ACC>(q, X, W, Y, T, N, K, ldy);
}

// Whether the device runs these kernels: a joint_matrix combination of 8 x 16 x 16 for the input type with FP32
// accumulators, and 16-wide sub-groups, as the device (and the SYCL runtime) reports them.  Otherwise the products go
// to dp4a_gemm.  STRATA_NO_XMX=1 forces that path, to compare the two.
bool device_has_xmx(const sycl::device& d, mx::matrix_type in) {
    if (no_xmx()) return false;
    if (!xe::has_sub_group(d, 16)) return false;
    for (const auto& c : matrix_combinations(d)) {
        const bool m = c.msize == TM || (c.msize == 0 && c.max_msize >= TM);
        const bool n = c.nsize == TN || (c.nsize == 0 && c.max_nsize >= TN);
        const bool k = c.ksize == TK || (c.ksize == 0 && c.max_ksize >= TK);
        if (c.atype == in && c.btype == in && c.ctype == mx::matrix_type::fp32 && c.dtype == mx::matrix_type::fp32 &&
            m && n && k)
            return true;
    }
    return false;
}

// Whether the device builds the kernels' large register file (grf_size<256>): XMX devices that list the matrix
// combinations may still lack the mode, and a kernel that asks for it then fails to build at its first launch.  One
// kernel is built here, once, before any is launched.
bool large_grf_ok(const sycl::device& d) {
    try {
        const auto ctx = core::Runtime::get().compute().get_context();
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(
            ctx, {d}, {sycl::get_kernel_id<GemmKernel<sycl::half, 128, 256>>()});
        return true;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "xestrata: the GPU does not build kernels with the large register file (%s): XeStrata's own "
                     "matrix-product kernels take their DP4a form\n", e.what());
        return false;
    }
}

// the current device's XMX, worked out and reported once for each GPU
struct XmxUse {
    bool f16, bf16;
};
bool use_xmx(XmxType t) {
    static core::PerDevice<XmxUse> per_device;
    auto& q = core::Runtime::get().compute();
    const XmxUse& u = per_device.get(q.get_device(), [&q] {
        const sycl::device dev = q.get_device();
        const bool grf = (device_has_xmx(dev, mx::matrix_type::fp16) || device_has_xmx(dev, mx::matrix_type::bf16))
                         && large_grf_ok(dev);
        // (the path the products take is reported once, from the prompt path's Gemm::path: oneMath may run them)
        return XmxUse{grf && device_has_xmx(dev, mx::matrix_type::fp16), grf && device_has_xmx(dev, mx::matrix_type::bf16)};
    });
    return t == XmxType::f16 ? u.f16 : u.bf16;
}

void finish(void* stream, const sycl::event& e, const char* what) {
    if (!stream) core::Runtime::get().wait(e, what);
}

}  // namespace

bool xmx_available(XmxType t) { return use_xmx(t); }

bool f16_matrix_engines() {
    return use_xmx(XmxType::f16) || xe::mma_usable(core::Runtime::get().compute(), false);
}

bool f16_only_matrix_engines() {
    static core::PerDevice<bool> per_device;
    auto& q = core::Runtime::get().compute();
    return per_device.get(q.get_device(), [&q] {
        return (use_xmx(XmxType::f16) || xe::mma_usable(q, false)) && !use_xmx(XmxType::bf16) && !xe::mma_usable(q, true);
    });
}

bool mma_products(XmxType t, bool kn) {
    auto& q = core::Runtime::get().compute();
    const bool bf16 = t == XmxType::bf16;
    if (kn && (bf16 || !xe::mma_gemm_kn_usable(q))) return false;
    return xe::mma_usable(q, bf16) && (xe::mma_forced() || !use_xmx(t));
}

bool gemm_kn(const uint16_t* X, const uint16_t* W, int64_t ldw, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
             void* stream) {
    if (T <= 0 || N <= 0) return true;
    const auto al = [](const void* p) { return ((uintptr_t) p & 63) == 0; };
    if (N % 16 != 0 || K % 32 != 0 || ldw < N || ldw % 16 != 0 || ldy < N || ldy % 16 != 0 || !al(X) || !al(W) ||
        !al(Y))
        return false;
    auto& q = core::Runtime::get().stream(stream);
    if (!xe::mma_gemm_kn_usable(q)) return false;
    sycl::event e;
    try {
        e = xe::mma_gemm_kn(q, X, W, ldw, Y, T, N, K, ldy);
    } catch (const sycl::exception& ex) {
        if (!xe::mma_kn_on_launch_error(q.get_device(), ex.what())) throw;
        return false;
    }
    finish(stream, e, "gemm_kn");
    return true;
}

const char* gemm_path(XmxType t) {
    sycl::queue& q = core::Runtime::get().compute();
    if (const bool bf16 = t == XmxType::bf16; xe::mma_usable(q, bf16) && (xe::mma_forced() || !use_xmx(t)))
        if (const char* name = xe::mma_path_name(q, bf16)) return name;
    return use_xmx(t) ? "XMX 8x16x16/16" : "DP4a";
}

bool xmx_gemm_ok(const void* X, const void* W, const float* Y, int64_t N, int64_t K, int64_t ldy) noexcept {
    const auto al = [](const void* p) { return ((uintptr_t) p & 63) == 0; };
    return N >= 16 && N % 16 == 0 && K >= 32 && K % 32 == 0 && ldy >= N && ldy % 16 == 0 && al(X) && al(W) && al(Y);
}

void xmx_gemm(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
              void* stream, bool accumulate) {
    if (T <= 0 || N <= 0) return;
    if (!xmx_gemm_ok(X, W, Y, N, K, ldy))
        throw core::DeviceError("xmx_gemm: shape " + std::to_string(N) + " x " + std::to_string(K) + " not supported");
    auto& q = core::Runtime::get().stream(stream);
    if (const bool bf16 = t == XmxType::bf16; xe::mma_usable(q, bf16) && (xe::mma_forced() || !use_xmx(t))) {
        sycl::event e;
        bool launched = false;
        try {
            e = xe::mma_gemm(q, bf16, X, W, Y, T, N, K, ldy, accumulate);
            launched = true;
        } catch (const sycl::exception& ex) {
            if (use_xmx(t) || !xe::mma_on_launch_error(q.get_device(), bf16, ex.what())) throw;
        }
        if (launched) {
            finish(stream, e, "xmx_gemm");
            return;
        }
    }
    if (!use_xmx(t)) {
        // the remainder products go to gemm_rows: an accumulating DP4a kernel beside the others moved the last bits
        // of the default products (icpx's fast floating-point model)
        if (accumulate) gemm_rows(t, X, W, Y, T, N, K, ldy, stream, true);
        else finish(stream, xe::dp4a_gemm(q, t == XmxType::bf16, X, W, Y, T, N, K, ldy), "xmx_gemm");
        return;
    }
    if (accumulate) {
        // the opt-in remainder products (STRATA_PREFILL_BF16X2) and the image engine's adapters (a LoRA's delta into
        // a product's output): one tile shape keeps the device image small while still using Split-K when T <= 256
        if (t == XmxType::bf16)
            finish(stream, launch<bf16_t, 128, 256, true>(q, reinterpret_cast<const bf16_t*>(X),
                                                          reinterpret_cast<const bf16_t*>(W), Y, T, N, K, ldy),
                   "xmx_gemm");
        else
            finish(stream, launch<sycl::half, 128, 256, true>(q, reinterpret_cast<const sycl::half*>(X),
                                                              reinterpret_cast<const sycl::half*>(W), Y, T, N, K, ldy),
                   "xmx_gemm");
        return;
    }
    const sycl::event e = t == XmxType::f16
        ? dispatch<sycl::half>(q, reinterpret_cast<const sycl::half*>(X), reinterpret_cast<const sycl::half*>(W), Y, T,
                               N, K, ldy)
        : dispatch<bf16_t>(q, reinterpret_cast<const bf16_t*>(X), reinterpret_cast<const bf16_t*>(W), Y, T, N, K, ldy);
    finish(stream, e, "xmx_gemm");
}

namespace {
template<int WM, int WN>
sycl::event launch_grouped(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                           const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K) {
    constexpr int NSG = (WM / MS) * (WN / NS);
    const int64_t tiles_m = (max_rows + WM - 1) / WM, nN = (N + WN - 1) / WN;
    return q.parallel_for(
        sycl::nd_range<1>((size_t) (G * tiles_m * nN * NSG * 16), (size_t) NSG * 16),
        GroupedKernel<WM, WN>{reinterpret_cast<const sycl::half*>(X), reinterpret_cast<const sycl::half*>(W), Y,
                              bounds, w_stride, tiles_m, nN, N, K});
}

template<int WM, int WN>
sycl::event launch_grouped_indirect(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                                    const int32_t* bounds, const uint32_t* tile_map, const uint32_t* tile_cnt,
                                    int64_t max_tiles, int64_t N, int64_t K) {
    constexpr int NSG = (WM / MS) * (WN / NS);
    const int64_t nN = (N + WN - 1) / WN;
    const int64_t cu = std::max<int64_t>(1, (int64_t) q.get_device().get_info<sycl::info::device::max_compute_units>());
    const int64_t num_wgs = std::min<int64_t>(max_tiles * nN, std::max<int64_t>(cu * 8, 256));
    return q.parallel_for(
        sycl::nd_range<1>((size_t) (num_wgs * NSG * 16), (size_t) NSG * 16),
        GroupedIndirectKernel<WM, WN>{reinterpret_cast<const sycl::half*>(X), reinterpret_cast<const sycl::half*>(W), Y,
                                      bounds, tile_map, tile_cnt, w_stride, nN, N, K, num_wgs});
}

struct GroupedTileMapBuf {
    ~GroupedTileMapBuf() {
        if (entries != nullptr) {
            gpu::free(entries);
            core::graph_epoch_bump();
        }
        if (count != nullptr) {
            gpu::free(count);
            core::graph_epoch_bump();
        }
    }
    std::mutex mu;
    uint32_t* entries = nullptr;
    uint32_t* count = nullptr;
    int64_t cap = 0;
    const int32_t* last_bounds = nullptr;
    int last_G = 0;
    int last_wm = 0;
};

struct BuildGroupedTiles {
    const int32_t* bounds;
    int G, wm;
    uint32_t* entries;
    uint32_t* count;
    uint32_t cap;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_id(0) != 0) return;
        uint32_t total = 0;
        for (int e = 0; e < G; ++e) {
            const int rows = bounds[e + 1] - bounds[e];
            const int nt = rows > 0 ? (rows + wm - 1) / wm : 0;
            for (int tm = 0; tm < nt && total < cap; ++tm)
                entries[total++] = (static_cast<uint32_t>(e) << 20) | static_cast<uint32_t>(tm);
        }
        *count = total;
    }
};

bool ensure_grouped_tile_map(sycl::queue& q, int64_t need, const int32_t* bounds, int G, int wm, bool reuse_tiles,
                             uint32_t*& entries_out, uint32_t*& count_out, bool& need_build) {
    static core::PerDevice<std::shared_ptr<GroupedTileMapBuf>> per_dev;
    GroupedTileMapBuf& b = *per_dev.get(q.get_device(), [] { return std::make_shared<GroupedTileMapBuf>(); });
    std::lock_guard<std::mutex> lock(b.mu);
    if (b.count == nullptr) {
        if (!gpu::alloc_device(&b.count, sizeof(uint32_t))) return false;
    }
    if (b.entries == nullptr || b.cap < need) {
        const int64_t alloc_n = std::max<int64_t>(need, std::max<int64_t>(b.cap * 2, 1024));
        uint32_t* p = nullptr;
        if (!gpu::alloc_device(&p, (size_t) alloc_n * sizeof(uint32_t))) return false;
        if (b.entries != nullptr) {
            q.wait();
            gpu::free(b.entries);
            core::graph_epoch_bump();
        }
        b.entries = p;
        b.cap = alloc_n;
        b.last_bounds = nullptr;
        b.last_G = 0;
        b.last_wm = 0;
    }
    need_build = !(reuse_tiles && b.last_bounds == bounds && b.last_G == G && b.last_wm == wm);
    if (need_build) {
        b.last_bounds = bounds;
        b.last_G = G;
        b.last_wm = wm;
    }
    entries_out = b.entries;
    count_out = b.count;
    return true;
}

template<int WM, int WN>
bool grouped_wg_fits(sycl::queue& q) {
    static core::PerDevice<bool> per_device;
    return per_device.get(q.get_device(), [&q] {
        constexpr size_t want = (size_t) ((WM / MS) * (WN / NS)) * 16;
        try {
            const sycl::kernel_id id = sycl::get_kernel_id<GroupedKernel<WM, WN>>();
            const auto kb =
                sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()}, {id});
            const size_t most = kb.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(
                q.get_device());
            return most >= want;
        } catch (const std::exception&) {
            return false;
        }
    });
}
}  // namespace

void xmx_gemm_grouped(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y, const int32_t* bounds, int G,
                      int64_t max_rows, int64_t N, int64_t K, void* stream) {
    if (G <= 0 || max_rows <= 0) return;
    if (!xmx_gemm_ok(X, W, Y, N, K, N) || (w_stride * 2) % 64 != 0)
        throw core::DeviceError("xmx_gemm_grouped: shape " + std::to_string(N) + " x " + std::to_string(K));
    // 128-row work-group tiles: the best of 32, 64 and 128 for 16 experts of 20-420 rows (56 and 55 TFLOP/s for the
    // gate/up and down shapes against oneMKL's 45 and 44, one call per expert)
    if (auto& q = core::Runtime::get().stream(stream); xe::mma_usable(q, false) &&
                                                        (xe::mma_forced() || !use_xmx(XmxType::f16))) {
        sycl::event e;
        bool launched = false;
        try {
            e = xe::mma_gemm_grouped(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
            launched = true;
        } catch (const sycl::exception& ex) {
            if (use_xmx(XmxType::f16) || !xe::mma_on_launch_error(q.get_device(), false, ex.what())) throw;
        }
        if (launched) {
            finish(stream, e, "xmx_gemm_grouped");
            return;
        }
    }
    if (!use_xmx(XmxType::f16)) {
        finish(stream, xe::dp4a_gemm_grouped(core::Runtime::get().stream(stream), X, W, w_stride, Y, bounds, G,
                                             max_rows, N, K), "xmx_gemm_grouped");
        return;
    }
    auto& q = core::Runtime::get().stream(stream);
    static const bool large_m_on = strata::env_auto("MOE_LARGE_M") != 0;
    sycl::event e;
    if (large_m_on) {
        if (max_rows <= 32) {
            e = (N >= 128) ? launch_grouped<32, 128>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K)
                           : launch_grouped<32, 64>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
        } else if (max_rows <= 64) {
            e = (N >= 128) ? launch_grouped<64, 128>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K)
                           : launch_grouped<64, 64>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
        } else if (max_rows >= 256 && N >= 512 && grouped_wg_fits<256, 256>(q)) {
            e = launch_grouped<256, 256>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
        } else {
            e = launch_grouped<128, 256>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
        }
    } else {
        e = launch_grouped<128, 256>(q, X, W, w_stride, Y, bounds, G, max_rows, N, K);
    }
    finish(stream, e, "xmx_gemm_grouped");
}

void xmx_gemm_grouped_indirect(const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                               const int32_t* bounds, int G, int64_t total_rows_cap, int64_t avg_rows, int64_t N,
                               int64_t K, void* stream, bool reuse_tiles) {
    if (G <= 0 || total_rows_cap <= 0) return;
    if (!xmx_gemm_ok(X, W, Y, N, K, N) || (w_stride * 2) % 64 != 0)
        throw core::DeviceError("xmx_gemm_grouped_indirect: shape " + std::to_string(N) + " x " + std::to_string(K));
    auto& q = core::Runtime::get().stream(stream);
    const int64_t eff_avg = std::max<int64_t>(avg_rows, 1);
    if (xe::mma_usable(q, false) && (xe::mma_forced() || !use_xmx(XmxType::f16))) {
        const int wm = xe::mma_gemm_grouped_wm(q, eff_avg);
        const int64_t max_tiles = (int64_t) G + total_rows_cap / wm;
        uint32_t* tile_map = nullptr;
        uint32_t* tile_cnt = nullptr;
        bool need_build = true;
        if (!ensure_grouped_tile_map(q, max_tiles, bounds, G, wm, reuse_tiles, tile_map, tile_cnt, need_build))
            throw core::DeviceError("xmx_gemm_grouped_indirect: tile map allocation failed");
        if (need_build) {
            q.parallel_for(sycl::nd_range<1>(1, 1),
                           BuildGroupedTiles{bounds, G, wm, tile_map, tile_cnt, (uint32_t) max_tiles});
        }
        sycl::event e;
        bool launched = false;
        try {
            e = xe::mma_gemm_grouped_indirect(q, X, W, w_stride, Y, bounds, G, eff_avg, N, K, tile_map, tile_cnt,
                                              max_tiles);
            launched = true;
        } catch (const sycl::exception& ex) {
            if (use_xmx(XmxType::f16) || !xe::mma_on_launch_error(q.get_device(), false, ex.what())) throw;
        }
        if (launched) {
            finish(stream, e, "xmx_gemm_grouped_indirect");
            return;
        }
    }
    if (!use_xmx(XmxType::f16)) {
        finish(stream, xe::dp4a_gemm_grouped(q, X, W, w_stride, Y, bounds, G, total_rows_cap, N, K),
               "xmx_gemm_grouped_indirect");
        return;
    }
    static const bool large_m_on = strata::env_auto("MOE_LARGE_M") != 0;
    int wm = 128;
    int wn = 256;
    if (large_m_on) {
        if (eff_avg <= 32) {
            wm = 32;
            wn = N >= 128 ? 128 : 64;
        } else if (eff_avg <= 64) {
            wm = 64;
            wn = N >= 128 ? 128 : 64;
        } else if (eff_avg >= 256 && N >= 512 && grouped_wg_fits<256, 256>(q)) {
            wm = 256;
            wn = 256;
        }
    }
    const int64_t max_tiles = (int64_t) G + total_rows_cap / wm;
    uint32_t* tile_map = nullptr;
    uint32_t* tile_cnt = nullptr;
    bool need_build = true;
    if (!ensure_grouped_tile_map(q, max_tiles, bounds, G, wm, reuse_tiles, tile_map, tile_cnt, need_build))
        throw core::DeviceError("xmx_gemm_grouped_indirect: tile map allocation failed");
    if (need_build) {
        q.parallel_for(sycl::nd_range<1>(1, 1),
                       BuildGroupedTiles{bounds, G, wm, tile_map, tile_cnt, (uint32_t) max_tiles});
    }
    sycl::event e;
    if (wm == 32 && wn == 128)
        e = launch_grouped_indirect<32, 128>(q, X, W, w_stride, Y, bounds, tile_map, tile_cnt, max_tiles, N, K);
    else if (wm == 32)
        e = launch_grouped_indirect<32, 64>(q, X, W, w_stride, Y, bounds, tile_map, tile_cnt, max_tiles, N, K);
    else if (wm == 64 && wn == 128)
        e = launch_grouped_indirect<64, 128>(q, X, W, w_stride, Y, bounds, tile_map, tile_cnt, max_tiles, N, K);
    else if (wm == 64)
        e = launch_grouped_indirect<64, 64>(q, X, W, w_stride, Y, bounds, tile_map, tile_cnt, max_tiles, N, K);
    else if (wm == 256)
        e = launch_grouped_indirect<256, 256>(q, X, W, w_stride, Y, bounds, tile_map, tile_cnt, max_tiles, N, K);
    else
        e = launch_grouped_indirect<128, 256>(q, X, W, w_stride, Y, bounds, tile_map, tile_cnt, max_tiles, N, K);
    finish(stream, e, "xmx_gemm_grouped_indirect");
}

namespace {
// gemm_rows on sub-groups of SG lanes: a sub-group a row of X and up to 16 outputs, so X is read once (one output a
// sub-group read it N times: the hyper-connection's inject, N 4 K 10240, took 1.7 ms a chunk of 8192 tokens); 8 values
// a load when K allows
template<int SG>
sycl::event rows_kernel(sycl::queue& q, bool half, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                        int64_t N, int64_t K, int64_t ldy, bool accumulate) {
    constexpr int NB = 16;
    const bool vec = K % 8 == 0 && ((uintptr_t) X | (uintptr_t) W) % 16 == 0;
    const int64_t nb = (N + NB - 1) / NB;
    // the rows in the last dimension: a CUDA grid's second dimension is capped at 65535 blocks, which the rows of a
    // large product (a VAE convolution's 262144 pixels) pass; the output blocks (N / 16) stay far below it
    return q.parallel_for(
        sycl::nd_range<2>({(size_t) nb, (size_t) T * SG}, {1, SG}), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]] {
            const auto sg = it.get_sub_group();
            const int64_t r = (int64_t) it.get_group(1), n0 = (int64_t) it.get_group(0) * NB;
            const int lane = (int) sg.get_local_linear_id();
            const auto val = [half](uint16_t b) {
                return half ? (float) sycl::bit_cast<sycl::half>(b) : sycl::bit_cast<float>((uint32_t) b << 16);
            };
            float acc[NB] = {};
            const uint16_t* x = X + r * K;
            if (vec) {
                using V = sycl::vec<uint16_t, 8>;
                for (int64_t k = (int64_t) lane * 8; k < K; k += SG * 8ll) {
                    const V xv = *reinterpret_cast<const V*>(x + k);
                    for (int n = 0; n < NB; ++n) {
                        if (n0 + n >= N) break;
                        const V wv = *reinterpret_cast<const V*>(W + (n0 + n) * K + k);
                        for (int j = 0; j < 8; ++j) acc[n] = sycl::fma(val(xv[j]), val(wv[j]), acc[n]);
                    }
                }
            } else {
                for (int64_t k = lane; k < K; k += SG)
                    for (int n = 0; n < NB; ++n) {
                        if (n0 + n >= N) break;
                        acc[n] = sycl::fma(val(x[k]), val(W[(n0 + n) * K + k]), acc[n]);
                    }
            }
            for (int n = 0; n < NB; ++n) {
                if (n0 + n >= N) break;
                const float s = sycl::reduce_over_group(sg, acc[n], sycl::plus<float>());
                if (lane == 0) Y[r * ldy + n0 + n] = accumulate ? Y[r * ldy + n0 + n] + s : s;
            }
        });
}
// Small-N multi-row kernel (N <= 16, K % 8 == 0, 16B-aligned X and W): each sub-group computes RM rows x NN outputs
// so W is loaded once per RM rows (e.g. 4x fewer W loads for HC inject N=4, K=10240), packed with SGW sub-groups per
// work-group for latency hiding.  Each (row, output) keeps rows_kernel's exact K order, sycl::fma and sub-group sum.
template<int SG, int RM, int NN, int SGW>
sycl::event rows_small_kernel(sycl::queue& q, bool half, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                              int64_t N, int64_t K, int64_t ldy, bool accumulate) {
    const int64_t groups = (T + (int64_t) RM * SGW - 1) / ((int64_t) RM * SGW);
    return q.parallel_for(
        sycl::nd_range<1>((size_t) groups * (size_t) SGW * SG, (size_t) SGW * SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(STRATA_SUB_GROUP(SG))]] {
            const auto sg = it.get_sub_group();
            const int64_t r0 = ((int64_t) it.get_group(0) * SGW + (int64_t) sg.get_group_linear_id()) * RM;
            if constexpr (SGW > 1)
                if (r0 >= T) return;
            const int lane = (int) sg.get_local_linear_id();
            const int nv = (int) N;
            const auto val = [half](uint16_t b) {
                return half ? (float) sycl::bit_cast<sycl::half>(b) : sycl::bit_cast<float>((uint32_t) b << 16);
            };
            using V = sycl::vec<uint16_t, 8>;
            const uint16_t* xk[RM];
            for (int m = 0; m < RM; ++m) xk[m] = X + (r0 + m < T ? r0 + m : T - 1) * K + (int64_t) lane * 8;
            const uint16_t* wk[NN];
            for (int n = 0; n < NN; ++n) wk[n] = W + (int64_t) (n < nv ? n : 0) * K + (int64_t) lane * 8;
            float acc[RM][NN];
            for (int m = 0; m < RM; ++m)
                for (int n = 0; n < NN; ++n) acc[m][n] = 0.0f;
            for (int64_t k = (int64_t) lane * 8; k < K; k += SG * 8ll) {
                V xv[RM];
                for (int m = 0; m < RM; ++m) {
                    xv[m] = *reinterpret_cast<const V*>(xk[m]);
                    xk[m] += SG * 8;
                }
                for (int n = 0; n < NN; ++n) {
                    if (n >= nv) break;
                    const V wv = *reinterpret_cast<const V*>(wk[n]);
                    wk[n] += SG * 8;
                    for (int m = 0; m < RM; ++m)
                        for (int j = 0; j < 8; ++j) acc[m][n] = sycl::fma(val(xv[m][j]), val(wv[j]), acc[m][n]);
                }
            }
            for (int m = 0; m < RM; ++m)
                for (int n = 0; n < NN; ++n) {
                    if (n >= nv) break;
                    const float s = sycl::reduce_over_group(sg, acc[m][n], sycl::plus<float>());
                    if (lane == 0 && r0 + m < T) {
                        float* y = Y + (r0 + m) * ldy + n;
                        *y = accumulate ? *y + s : s;
                    }
                }
        });
}

template<int SG>
sycl::event launch_rows_small(sycl::queue& q, bool half, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                              int64_t N, int64_t K, int64_t ldy, bool accumulate) {
    const bool wide_wg = xe::max_work_group(q) >= (size_t) (8 * SG);
    if (N <= 4)
        return wide_wg ? rows_small_kernel<SG, 4, 4, 8>(q, half, X, W, Y, T, N, K, ldy, accumulate)
                       : rows_small_kernel<SG, 4, 4, 1>(q, half, X, W, Y, T, N, K, ldy, accumulate);
    if (N <= 8)
        return wide_wg ? rows_small_kernel<SG, 4, 8, 8>(q, half, X, W, Y, T, N, K, ldy, accumulate)
                       : rows_small_kernel<SG, 4, 8, 1>(q, half, X, W, Y, T, N, K, ldy, accumulate);
    return wide_wg ? rows_small_kernel<SG, 2, 16, 8>(q, half, X, W, Y, T, N, K, ldy, accumulate)
                   : rows_small_kernel<SG, 2, 16, 1>(q, half, X, W, Y, T, N, K, ldy, accumulate);
}
}  // namespace

void gemm_rows(XmxType t, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               void* stream, bool accumulate) {
    if (T <= 0 || N <= 0) return;
    auto& q = core::Runtime::get().stream(stream);
    const bool half = t == XmxType::f16;
    const bool small_vec = N <= 16 && K % 8 == 0 && (((uintptr_t) X | (uintptr_t) W) & 15) == 0;
    const sycl::event e =
        small_vec
            ? (xe::narrow_sub_group(q) == 16 ? launch_rows_small<16>(q, half, X, W, Y, T, N, K, ldy, accumulate)
                                             : launch_rows_small<32>(q, half, X, W, Y, T, N, K, ldy, accumulate))
            : (xe::narrow_sub_group(q) == 16 ? rows_kernel<16>(q, half, X, W, Y, T, N, K, ldy, accumulate)
                                             : rows_kernel<32>(q, half, X, W, Y, T, N, K, ldy, accumulate));
    finish(stream, e, "gemm_rows");
}

}  // namespace strata::kernels
