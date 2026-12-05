// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/mma_gemm.hpp - xmx_gemm's products on the matrix engines of GPUs other than Intel's (NVIDIA's tensor
// cores), through joint_matrix's portable API only: the tile shape and the sub-group size are the ones the device
// reports in its matrix combinations.  xmx_gemm.cpp's kernels use Intel's extensions (checked loads, prefetches, the
// large register file) and run on Intel GPUs; these run where those do not.
//
// In a source file of its own, so its kernels are in a device image apart from the Intel-only ones.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::xe {

/// Whether mma_gemm runs on `q`'s device for 16-bit inputs (`bf16`: BF16, else FP16): one of its tile shapes with FP32
/// accumulators in the device's matrix combinations, at the sub-group size that shape takes.  STRATA_NO_XMX=1 says no
/// (it asks for the products without matrix engines); STRATA_MMA=1 says yes wherever the shape is reported, also
/// where xmx_gemm's kernels would run, to check these on an Intel GPU.
bool mma_usable(const sycl::queue& q, bool bf16);

/// STRATA_MMA=1: take mma_gemm before xmx_gemm's own kernels.
bool mma_forced();

/// Whether mma_usable(q, false) with the FP16 tile shape m x n x k on sg lanes (a kernel written for that shape alone,
/// such as the prompt attention's portable one, asks this).
bool mma_shape_is(const sycl::queue& q, int m, int n, int k, int sg);

/// Human-readable path and tile shape for the startup report (e.g. "joint_matrix 8x8x16/8", "WMMA 16x16x16/32"), or
/// nullptr when mma_usable(q, bf16) is false.
const char* mma_path_name(const sycl::queue& q, bool bf16);

/// Called when mma_gemm / mma_gemm_grouped throws sycl::exception during launch (e.g. a JIT ICE on the reported
/// matrix shape).  Returns true and disables mma_gemm for `(d, bf16)` so the caller can fall back to DP4a only if no
/// launch has succeeded yet on that device; once a launch has succeeded, returns false so runtime errors are rethrown.
bool mma_on_launch_error(const sycl::device& d, bool bf16, const char* what);

/// Same as mma_on_launch_error, for mma_gemm_kn.
bool mma_kn_on_launch_error(const sycl::device& d, const char* what);

/// Y[T, N] (row stride ldy) = X[T, K] . W[N, K]^T (`accumulate`: Y +=), N a multiple of 16, K of 32.
sycl::event mma_gemm(sycl::queue& q, bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                     int64_t K, int64_t ldy, bool accumulate);

/// Whether mma_gemm_kn runs on `q`'s device: the f16_kn form (matrix_report.hpp) and mma_gemm's FP16 products.
bool mma_gemm_kn_usable(const sycl::queue& q);

/// Y[T, N] (row stride ldy) = X[T, K] . W[K, N], W as it is (row stride ldw), FP16, where mma_gemm_kn_usable: a
/// training step's dgrad, dY . W, without a transposed copy of W.  N a multiple of 16 (ldw, ldy too), K of 32.
sycl::event mma_gemm_kn(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                        int64_t N, int64_t K, int64_t ldy);

/// xmx_gemm_grouped's G experts (FP16): rows bounds[e] .. bounds[e + 1] of X and Y (ldy = N) by W + e * w_stride.
sycl::event mma_gemm_grouped(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                             const int32_t* bounds, int G, int64_t max_rows, int64_t N, int64_t K);

/// M tile height mma_gemm_grouped_indirect uses for `avg_rows` on `q`'s device (for sizing its device tile map).
int mma_gemm_grouped_wm(const sycl::queue& q, int64_t avg_rows);

/// Compact tile-map variant of mma_gemm_grouped (zero host sync, zero empty-expert padding tiles).
sycl::event mma_gemm_grouped_indirect(sycl::queue& q, const uint16_t* X, const uint16_t* W, int64_t w_stride, float* Y,
                                      const int32_t* bounds, int G, int64_t avg_rows, int64_t N, int64_t K,
                                      const uint32_t* tile_map, const uint32_t* tile_cnt, int64_t max_tiles);

/// Shared W0-3 Split-K workspace acquisition (BudgetSlot::SplitKWorkspace) for mma_gemm and xmx_gemm.
/// Returns `{nullptr, 1}` when T > 256, matrix engines are off (XESTRATA_NO_XMX=1), max_compute_units < 16,
/// or the budget cannot grant at least 2 slices; shrinks `slices` to fit the granted budget otherwise.
struct SplitKGrant {
    float* ptr = nullptr;
    int64_t slices = 1;
};
SplitKGrant acquire_split_k(sycl::queue& q, int64_t want_slices, int64_t T, int64_t N);

/// Vectorized Split-K slice reduction: sums `ns` partial [T, N] slices into Y[T, ldy] (adding into Y when `accumulate`).
sycl::event reduce_split_k(sycl::queue& q, const float* part, float* Y, int64_t ns, int64_t T, int64_t N, int64_t ldy,
                           bool accumulate = false);

}  // namespace strata::kernels::xe
