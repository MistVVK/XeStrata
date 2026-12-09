// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/comfy_quant_kernels.hpp - shared GPU dequantization and fused W4A8 product kernels for
// `.comfy_quant` matrices (`asym_w4a8_int8` -> FP16, INT8, or single-pass fused INT8 GEMM; and
// `int8_tensorwise` -> FP16).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill {
class Gemm;
}

namespace strata::image {

/// Dequantize rows `[r0, r1)` of a `w4a8` matrix slice (the caller passes the expert/row slice starting at `r0 = 0` or
/// pre-offset pointers matching `r1 - r0` rows): two 4-bit codes per byte (even column in low nibble), `codebook[16]`,
/// FP8 e4m3 group scale `s_rel` per `group` columns, and per-row FP32 `s_channel` -> FP16 `[r1 - r0][K]`.
void comfy_w4a8_dequant16(const int8_t* codes, const uint8_t* s_rel, const float* s_channel, const float* codebook,
                          int64_t r0, int64_t r1, int64_t N, int64_t K, int64_t group, uint16_t* out16, void* stream);

/// Dequantize rows `[r0, r1)` of a `w4a8` matrix slice directly onto the INT8 grid `[-127, 127]` consumed by
/// `prefill::Gemm::w8a8`: `round_to_even(clamp(codebook[nibble] * e4m3(s_rel), -127, 127))` (or uniform `nibble - 8`
/// when `codebook == nullptr`).  The caller passes `s_channel` directly as the per-row weight scale `sw` to `w8a8`.
void comfy_w4a8_dequant_i8(const int8_t* codes, const uint8_t* s_rel, const float* codebook, int64_t r0, int64_t r1,
                           int64_t N, int64_t K, int64_t group, int8_t* out8, void* stream);

/// Dequantize rows `[r0, r1)` of an `int8_tensorwise` matrix slice (int8 values with one FP32 scale per row) -> FP16
/// `[r1 - r0][K]`.
void comfy_int8_dequant16(const int8_t* w, const float* row_scale, int64_t r0, int64_t r1, int64_t N, int64_t K,
                          uint16_t* out16, void* stream);

/// Arguments for the shared fused / striped-pipelined `asym_w4a8_int8` matrix product:
///   Y[t, n] = sx[t] * s_channel[n] * sum_k(x8[t, k] * dequant_i8(codes, s_rel, codebook)[n, k]) + bias[n]
/// Output `out` is FP32 `[T][ldy]` when `bf16_out == false`, or BF16 `uint16_t[T][ldy]` when `bf16_out == true`
/// (`ldy == 0` uses `N`).
struct ComfyW4A8GemmArgs {
    const int8_t* x8 = nullptr;        ///< Quantized activations `[T][K]` (int8 row-major).
    const float* sx = nullptr;         ///< Per-row activation scales `[T]`.
    const uint16_t* x16 = nullptr;     ///< Optional FP16 activations `[T][K]` for non-W8A8 FP16 fallback.
    const int8_t* codes = nullptr;     ///< Packed 4-bit weight codes `[N][K/2]` (low nibble = even column).
    const uint8_t* s_rel = nullptr;    ///< Per-group FP8 e4m3 scales `[N][K/group]`.
    const float* s_channel = nullptr;  ///< Per-row FP32 weight scales `[N]`.
    const float* codebook = nullptr;   ///< Optional 16-entry FP32 codebook (null: uniform `nibble - 8`).
    const float* bias = nullptr;       ///< Optional FP32 bias `[N]`.
    void* out = nullptr;               ///< Output `[T][ldy]`: FP32 or BF16 (`uint16_t`) per `bf16_out`.
    int64_t T = 0;
    int64_t N = 0;
    int64_t K = 0;
    int64_t group = 16;
    int64_t ldy = 0;                   ///< Output row stride in elements (`0` -> `N`).
    bool bf16_out = false;
    bool reuse_x = false;              ///< True when `x8` is unchanged since the previous product on `stream`.
    void* scratch = nullptr;           ///< Optional caller scratch for striped fallback (`null`: queue-owned).
    size_t scratch_bytes = 0;
    prefill::Gemm* gemm = nullptr;     ///< Optional `prefill::Gemm` for FP16 fallback on non-W8A8 devices.
};

/// Whether the single-pass tile-fused W4A8 matrix-engine kernel is usable on `stream`'s device.
bool comfy_w4a8_fused_usable(void* stream);

/// Single-pass tile-fused W4A8 INT8 product (decodes 4-bit weights into local memory, never writes global INT8).
/// Returns false when the device or shape does not take the fused matrix-engine kernel.
bool comfy_w4a8_gemm_fused(const ComfyW4A8GemmArgs& a, void* stream);

/// Striped `comfy_w4a8_dequant_i8` + `prefill::Gemm::w8a8` pipeline (or FP16 fallback on non-W8A8 devices).
void comfy_w4a8_gemm_striped(const ComfyW4A8GemmArgs& a, void* stream);

/// Execute the shared W4A8 matrix product, automatically picking the fastest verified path (tile-fused matrix-engine
/// kernel, striped `dequant_i8` + `w8a8`, DP4a fused, or FP16 fallback) for `stream`'s device and shape.
void comfy_w4a8_gemm(const ComfyW4A8GemmArgs& a, void* stream);

}  // namespace strata::image
