// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/i8_gemm.hpp - the int8 products whose sums leave scaled (src/kernels/xe/i8_gemm.cpp, on NVIDIA
// GPUs CUTLASS's kernel in the contrib-llvm mode: src/kernels/cuda/i8_gemm_cutlass.cu): Y =
// (X . W^T) times X's row scales and W's (a W8A8 product's), plus a bias, written as BF16 - what the products' readers
// take, where a library's int8 product writes int32 sums for them to scale (prefill::Gemm::i8): half the bytes read
// after it.  BF16, not FP16: some models' products leave values past FP16's range (Mage-Flow's to 4e8), and the
// reference implementations keep these activations in BF16.  The GPU makers' libraries take no such product
// (cuBLASLt and hipBLASLt write int8 products' sums as int32 or int8 only, 2026-11-06).
// RTX 4070, 2026-11-10: Qwen-Image-2.1-Turbo sampling took 3.43 s with W8A8 and 6.85 s with the removed Q8_0
// row kernel (1024 x 1024, 8 steps), so the dense int8 path uses W8A8 instead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::kernels {

/// Runtime capabilities of `stream`'s fused int8->BF16 GEMM backend.
/// Zero tile fields mean the backend consumes row-major operands directly without a layout transform.
struct I8GemmCaps {
    bool ok = false;        // i8_gemm_bf16 has a kernel on this device
    int64_t min_rows = 1;   // smallest T accepted by the fused kernel
    int64_t align_k = 1;    // required K alignment
    int64_t align_n = 1;    // required N and ldy alignment
    int64_t a_tile_m = 0;   // prepared A tile rows (e.g. 128 on tiled-A backends; 0 = row-major)
    int64_t a_tile_k = 0;   // prepared A tile cols (e.g. 128; 0 = row-major)
    int64_t b_tile_n = 0;   // prepared B tile rows (e.g. 256 for PackedInt8B; 0 = row-major)
    int64_t b_tile_k = 0;   // prepared B tile cols (e.g. 64 for PackedInt8B; 0 = row-major)
};

/// Runtime capability report for `stream`'s fused int8->BF16 GEMM backend.
I8GemmCaps i8_gemm_caps(void* stream);

/// Whether `stream`'s GPU has a kernel for it (NVIDIA's from sm_80 on, where the build carries CUTLASS's).
bool i8_gemm_ok(void* stream);

/// Whether `i8_gemm_bf16` accepts `(T, N, K, ldy)` on `stream` without launching the kernel.
bool i8_gemm_takes(int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

/// Byte size of a device buffer holding prepared A (`X [T][K]`) on `stream` (0 when no transform is used or K is
/// unaligned to `a_tile_k`).
size_t i8_gemm_prepare_x_bytes(int64_t T, int64_t K, void* stream);

/// Prepares `X [T][K]` (int8 row-major) into `dst` (at least `i8_gemm_prepare_x_bytes(T, K, stream)` bytes) for reuse
/// across multiple `i8_gemm_bf16_ex(..., x_prepared=true, ...)` calls on `stream`.
/// Returns `dst` if transformed, `X` if no transform applies, or nullptr if `dst` is too small.
const int8_t* i8_gemm_prepare_x(const int8_t* X, int8_t* dst, size_t dst_bytes, int64_t T, int64_t K, void* stream);

/// Prepares `X [T][K]` into a per-queue internal scratch buffer and returns the prepared pointer (`x_prepared` set to
/// true), or returns `X` (`x_prepared` false) when no transform applies or scratch cannot be grown (e.g. graph
/// recording).  When `reuse` is true and the queue's last prepared buffer already matches `(X, T, K)`, skips the copy
/// and returns that buffer directly.
const int8_t* i8_gemm_prepare_x_scratch(const int8_t* X, int64_t T, int64_t K, bool reuse, bool& x_prepared,
                                        void* stream);

/// Whether `W [N][K]` can be packed into `stream`'s prepared B layout (`b_tile_n / b_tile_k`, exact `N * K` bytes).
bool i8_gemm_can_pack_w(int64_t N, int64_t K, void* stream);

/// Packs `W [N][K]` (int8 row-major) into `dst` (`N * K` bytes, must not alias `W`) in `stream`'s prepared B layout
/// (`[N/b_tile_n][K/b_tile_k][b_tile_n][b_tile_k]`).  Returns false (nothing written) when unsupported or unaligned.
bool i8_gemm_pack_w(const int8_t* W, int8_t* dst, int64_t N, int64_t K, void* stream);

/// Y [T][N] (BF16, row stride ldy, 0: N) = (X [T][K] . W [N][K]^T) * sx[t] * sw[n] + bias[n] (null: none), X and W
/// int8 row-major; false (nothing written) where no kernel takes the product, for the caller's library product.
bool i8_gemm_bf16(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias, uint16_t* Y,
                 int64_t T, int64_t N, int64_t K, int64_t ldy, void* stream);

/// Extended form of `i8_gemm_bf16` accepting pre-prepared `X` (`x_prepared`) and/or `W` (`w_prepared`).
/// Returns false (nothing written) if the device or shape does not support the requested layout.
bool i8_gemm_bf16_ex(const int8_t* X, const float* sx, const int8_t* W, const float* sw, const float* bias,
                     uint16_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool x_prepared, bool w_prepared,
                     void* stream);

/// One row-scaled INT8->BF16 GEMM shape to pre-compile on backends with runtime JIT (oneDNN).
struct I8WarmShape {
    int64_t N = 0;
    int64_t K = 0;
    bool bias = false;
};

/// Pre-compiles row-scaled INT8->BF16 kernels for `shapes` x `rows` on background CPU threads (zero VRAM / GPU exec)
/// so first-use shapes avoid synchronous JIT stalls.  No-op on backends without runtime JIT.
void onednn_i8_warm_async(const std::vector<I8WarmShape>& shapes, const std::vector<int64_t>& rows,
                          void* stream = nullptr);

/// Y [T][N] (int32 sums, row stride ldy, 0: N) = X [T][K] . W [N][K]^T through oneDNN, where its GPU engine takes
/// `stream`'s GPU (Intel's): the int8 product prefill::Gemm::i8 takes where oneMath has none (the free mode); false
/// (nothing written) where oneDNN does not take it.
bool i8_gemm_s32(const int8_t* X, const int8_t* W, int32_t* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                 void* stream);
/// Whether i8_gemm_s32 takes `stream`'s GPU.
bool i8_gemm_s32_ok(void* stream);

/// Group-scaled INT8 GEMM through oneDNN (`jit:gemm:any`, both free and contrib-llvm):
/// Y [M][N] (out_kind: 0=f32, 1=bf16, 2=f16; row stride ldy, 0: N) =
///   sum_g (X [M][K] . W [N][K]^T)_g * xs[M][K/group_k] * ws_kn[K/group_k][N] (+ Y if accumulate).
/// Returns false (nothing written) when oneDNN does not take the GPU, shape, or queue state (e.g. graph recording).
bool onednn_i8_group_gemm(const int8_t* X, const float* xs, const int8_t* W, const float* ws_kn, void* Y, int out_kind,
                          int64_t M, int64_t N, int64_t K, int64_t ldy, int64_t group_k, bool accumulate, void* stream);

/// One group-scaled INT8 GEMM shape `(out_kind, N, K, group_k, accumulate)` to pre-compile in oneDNN's GPU cache.
struct I8GroupWarmShape {
    int out_kind = 0;  // 0=f32, 1=bf16, 2=f16
    int64_t N = 0;
    int64_t K = 0;
    int64_t group_k = 128;
    bool accumulate = false;
};

/// Pre-compiles oneDNN's `jit:gemm:any` group-scaled INT8 kernels on background CPU threads (zero VRAM / GPU exec)
/// so the very first prompt avoids synchronous JIT stalls.  No-op when oneDNN is unavailable.
void onednn_i8_group_warm_async(const std::vector<I8GroupWarmShape>& shapes, const std::vector<int64_t>& rows,
                                void* stream = nullptr);

/// Y [T][N] (FP32, row stride ldy, 0: N) = X [T][K] . W [N][K]^T (`accumulate`: added to Y), X and W FP16 or BF16
/// (`bf16`) row-major, through oneDNN's matmul on the int8 products' engine: one of the dense products' candidates
/// (prefill::Gemm, own_first).  False (nothing written) where oneDNN does not take the GPU or the shape.
bool onednn_dense(bool bf16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, bool accumulate, void* stream);
/// Whether onednn_dense takes `stream`'s GPU (an Intel GPU, in a build with oneDNN).
bool onednn_dense_ok(void* stream);

/// One dense GEMM shape `(bf16, N, K)` to pre-populate oneDNN's in-process GPU kernel cache (`jit:gemm:any`).
struct DenseWarmShape {
    bool bf16 = false;
    int64_t N = 0;
    int64_t K = 0;
};

/// Pre-compiles oneDNN's `jit:gemm:any` kernels for `shapes` x `rows` on background CPU threads (no VRAM or GPU
/// execution) so the first prompt avoids per-shape synchronous kernel generation.  No-op when oneDNN is unavailable.
void onednn_dense_warm_async(const std::vector<DenseWarmShape>& shapes, const std::vector<int64_t>& rows,
                             void* stream = nullptr);

/// Waits for any in-flight `onednn_dense_warm_async` background job to finish.
void onednn_dense_warm_wait();

/// Joins background oneDNN warm-up threads and releases cached oneDNN engines/primitives while SYCL runtimes are
/// still alive (before static teardown at process exit, issue #101).
void onednn_release();

/// Batched / transposed form of onednn_dense (prefill::Gemm::f16_batch and f16_batch_ex):
/// Y [batch][T][N] (FP32, stride sy, row stride ldy) = op(X) . op(W) + beta * Y, where X is [T][K] (!x_t, row stride
/// ldx) or [K][T] (x_t, row stride ldx) with batch stride sx, and W is [N][K] (w_nk, row stride ldw) or [K][N] (!w_nk,
/// row stride ldw) with batch stride sw.  False (nothing written) where oneDNN does not take the GPU or the shape.
bool onednn_dense_ex(bool bf16, bool x_t, bool w_nk, const uint16_t* X, const uint16_t* W, float* Y, int64_t T,
                     int64_t N, int64_t K, int64_t batch, int64_t sx, int64_t sw, int64_t sy, int64_t ldx, int64_t ldw,
                     int64_t ldy, float beta, void* stream);

/// Y [T][N] (BF16, row-major) = eltwise(scale * (X [T][K] . W [N][K]^T)), X and W BF16 row-major, through oneDNN
/// matmul with fused post-op (`eltwise`: 0=none, 1=SiLU/swish, 2=sigmoid/logistic).  Halves output bandwidth vs
/// FP32 Y and eliminates a separate activation pass on hyper-connection down+SiLU and up+sigmoid projections.
/// Returns false (nothing written) where oneDNN does not take the GPU or the shape.
bool onednn_dense_bf16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                           int eltwise, float scale, void* stream);

}  // namespace strata::kernels
