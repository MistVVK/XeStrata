// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/strata_experts.hpp - unified parameterized GPU kernels for .strata v1.1 container codecs
// (U6(b): Q8_ROW, S2_K..S8_K, paired 2-row S_K, SF4, MX8).  Zero hardcoded model dimensions; works on any SYCL GPU.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// Format codes matching .strata v1.1 manifest / expert directory wire IDs.
enum StrataFmt : int32_t {
    kStrataFmtS2 = 2,
    kStrataFmtS3 = 3,
    kStrataFmtS4 = 4,
    kStrataFmtS5 = 5,
    kStrataFmtS6 = 6,
    kStrataFmtS8 = 8,
    kStrataFmtSf4 = 15,
    kStrataFmtMx8 = 16,
    kStrataFmtQ8Row = 100,
    kStrataFmtF32 = 101,
    kStrataFmtBf16 = 102,
};

/// Device/host-pinned descriptor for one heterogeneous .strata expert.
struct StrataExpertDev {
    const uint8_t* body_ptr = nullptr;
    uint32_t dn_off = 0;
    uint8_t gu_code = 0;
    uint8_t dn_code = 0;
    uint8_t in_vram = 0;
    uint8_t pad = 0;
};

/// Quantize FP32 rows `X[M][K]` to per-row symmetric int8 `xq[M][K]` + `xsc[M]` for Q8_ROW DP4a decode.
void strata_quantize_x_q8(const float* X, int M, int K, int8_t* xq, float* xsc, void* stream);

/// Q8_ROW DP4a decode using already-quantized `(xq, xsc)` from `strata_quantize_x_q8`, avoiding redundant
/// quantization launches when multiple projections (Q/K/V/R/gate) share the same input tensor.
void strata_linear_q8row_prequant(const uint8_t* W, int N, int N_total, int K, const int8_t* xq, const float* xsc,
                                  float* Y, int M, void* stream);

/// Decode linear projection (`M < 16` or fallback without matrix engines): supports Q8_ROW (DP4a), S2_K..S8_K,
/// BF16, F32.  `N_total` is the full matrix row count for Q8_ROW's leading scale table (`<= 0` means `N`).
void strata_linear_decode(int32_t fmt, const uint8_t* W, int N, int N_total, int K, const float* X, float* Y, int M,
                          int8_t* xq_scratch, float* xsc_scratch, void* stream);

/// Dequantize dense rows `[n0, n0 + nc)` of length `K` from Q8_ROW, S2_K..S8_K, or BF16 into FP16 `dst[nc][K]`
/// for shared `prefill::Gemm::f16`.
void strata_dequant_dense_f16(int32_t fmt, const uint8_t* W, int n0, int nc, int K, int N_total, uint16_t* dst,
                              void* stream);

/// GPU-side expert binning over `P = M * top_k` routed pairs across `n_experts` (1..512).
void strata_moe_plan(const int32_t* topk_idx, int P, int n_experts, int32_t* uexp, int32_t* uoff, int32_t* ucnt,
                     int32_t* pair_list, int32_t* n_uniq_dev, void* stream);

/// Parameterized fused gate/up + SiTU (+ optional `1/sq_xd_dn` for S_K down) for heterogeneous .strata experts
/// (`SF4`, `MX8`, `S2_K..S8_K`).
void strata_moe_gu_situ(const StrataExpertDev* ex_layer, const float* x_in, const int32_t* uexp, const int32_t* uoff,
                        const int32_t* ucnt, const int32_t* pair_list, const int32_t* n_uniq_dev, int max_uniq,
                        int hidden, int inter, int top_k, float situ_beta, float situ_linear_beta, float* h_act,
                        void* stream);

/// Parameterized down projection (`SF4`, `MX8`, paired 2-row `S2_K..S8_K`) scaled by `topk_w` into `y_pairs[P][hidden]`.
void strata_moe_down(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* uexp, const int32_t* uoff,
                     const int32_t* ucnt, const int32_t* pair_list, const int32_t* n_uniq_dev, int max_uniq,
                     int hidden, int inter, const float* h_act, float* y_pairs, void* stream);

/// Weighted-pair reduction across `top_k` routed experts: `moe_out[m][d] = sum_k y_pairs[(m * top_k + k) * hidden + d]`.
void strata_moe_reduce(const float* y_pairs, float* moe_out, int M, int hidden, int top_k, void* stream);

/// Single-expert FP16 dequantization of gate/up `[2 * inter, hidden]` and down `[hidden, inter]` for prefill
/// `prefill::Gemm::f16`.
void strata_dequant_expert_gu_f16(StrataExpertDev ed, int hidden, int inter, uint16_t* dst_f16, void* stream);
void strata_dequant_expert_dn_f16(StrataExpertDev ed, int hidden, int inter, uint16_t* dst_f16, void* stream);

/// Prefill expert helpers: gather FP32 tokens to FP16, apply SiTU (+ `1/sq` for S_K down) -> FP16, scatter * router w.
void strata_moe_gather_f16(const float* x_in, const int32_t* pair_list, int off, int n, int hidden, int top_k,
                           uint16_t* x_f16, void* stream);
void strata_moe_situ_invsq_f16(StrataExpertDev ed, const float* y_gu, int n, int inter, float situ_beta,
                               float situ_linear_beta, uint16_t* h_f16, void* stream);
void strata_moe_scatter_w(const float* y_dn, const float* topk_w, const int32_t* pair_list, int off, int n, int hidden,
                          float* y_pairs, void* stream);

/// Device embedding lookup for `.strata` trunk `embed.weight` (`BF16`, `Q8_ROW`, or `F32`) -> raw FP32 `[M][D]`.
void strata_embed_lookup(int32_t fmt, const uint8_t* W, int vocab_padded, int D, const int32_t* tok_ids, float* out,
                         int M, void* stream);

/// Scatter CPU-evaluated weighted expert outputs `[n_pairs][hidden]` into `y_pairs[pair_ids[j]][hidden]`.
void strata_moe_scatter_cpu(const float* y_cpu, const int32_t* pair_ids, float* y_pairs, int n_pairs, int hidden,
                            void* stream);

}  // namespace strata::kernels
