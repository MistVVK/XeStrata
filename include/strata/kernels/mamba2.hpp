// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/mamba2.hpp - Mamba-2 selective state-space layer kernels and ReLU^2 shared-expert helpers.
//
// Clean-room implementation for single-mixer hybrid architectures (e.g. nemotron_h / nemotron_h_moe):
//   - causal depthwise 1D convolution + SiLU over [x, B, C] channels with state update
//   - discretized FP32 SSM scan: head-parallel sequential scan (T <= 256) and chunk-128 SSD path (T > 256)
//   - gated grouped RMSNorm with norm_before_gate = false (SiLU(z) gate applied before per-group RMSNorm)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct Mamba2Params {
    int64_t d_inner = 4096;  ///< ssm.inner_size (n_heads * head_dim)
    int64_t n_heads = 64;    ///< ssm.time_step_rank (H)
    int64_t head_dim = 64;   ///< d_inner / n_heads (P)
    int64_t d_state = 128;   ///< ssm.state_size (S)
    int64_t n_groups = 8;    ///< ssm.group_count (G)
    int64_t d_conv = 4;      ///< ssm.conv_kernel (K_conv)
    float rms_eps = 1e-5f;

    int64_t conv_channels() const { return d_inner + 2 * n_groups * d_state; }
    int64_t proj_dim() const { return d_inner + conv_channels() + n_heads; }
    int64_t conv_state_floats() const { return (d_conv - 1) * conv_channels(); }
    int64_t ssm_state_floats() const { return n_heads * head_dim * d_state; }
};

/// Scratch bytes needed by mamba2_step's chunk-128 SSD path.
size_t mamba2_ssd_scratch_bytes(const Mamba2Params& p) noexcept;

// Optional prefill-only matrix dispatch. GEMM belongs to the shared prefill library, not to the kernel library.
struct Mamba2Prefill {
    uint16_t* pack = nullptr;
    void* context = nullptr;
    void (*gram)(void*, const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t) = nullptr;
    bool profile = false;
};
inline constexpr int64_t kMamba2GramRows = 128;
inline constexpr int64_t kMamba2ScanThreshold = 256;
inline constexpr int64_t kMamba2MinGramRows = 64;

/// Runs T tokens of one Mamba-2 block (causal conv1d + SiLU, FP32 SSM scan, SiLU(z)-gated grouped RMSNorm).
/// `ssm_a` is already `-exp(A_log)` (as stored in GGUF); do not negate or exponentiate again.
/// `xbc_buf` holds [T, conv_channels()] floats; `y_ssm_buf` holds [T, d_inner] floats (may alias `y_out`).
/// `ssd_scratch`, when non-null, holds mamba2_ssd_scratch_bytes(p) bytes; otherwise use the FP32 sequential scan.
/// `prefill->pack`, when used, holds 2 * kMamba2GramRows * p.d_state FP16 elements on the same stream.
/// `y16_out` is optional: when non-null, writes FP16 copies of the normalized output in the same pass.
void mamba2_step(const Mamba2Params& p, const float* proj, const float* conv_w, const float* conv_bias,
                 const float* dt_bias, const float* ssm_a, const float* ssm_d, const float* ssm_norm,
                 float* conv_state, float* ssm_state, float* xbc_buf, float* y_ssm_buf, float* ssd_scratch,
                 float* y_out, uint16_t* y16_out, int64_t T, void* stream, const Mamba2Prefill* prefill = nullptr);

/// Elementwise ReLU^2: out[i] = max(in[i], 0)^2 for n floats (in and out may alias).
void relu2_f32(const float* in, float* out, int64_t n, void* stream);

/// Elementwise ReLU^2 followed by Q8_1 quantization (Ggml decode rule) for `rows` rows of `n_in` values.
void relu2_q8_1(const float* in, void* out_q8_1, int64_t n_in, int64_t rows, void* stream);

}  // namespace strata::kernels
