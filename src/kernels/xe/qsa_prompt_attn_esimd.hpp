// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/xe/qsa_prompt_attn_esimd.hpp - the QSA prompt attention on Xe2's int8 DPAS (qsa_prompt_attn_esimd.cpp).
#pragma once

#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <sycl/sycl.hpp>

#include <cstdint>

namespace strata::kernels::xe {

/// Whether device `d`'s matrix engines take int8 8 x 16 x 32 tiles on 16 lanes (Xe2's DPAS), the ESIMD kernel's form.
bool int8_dpas16(const sycl::device& d);

/// Whether device `d` supports SIMD8 int8 8 x 8 x 32 ESIMD DPAS (Xe1) without 16-lane int8 DPAS.
bool int8_dpas8(const sycl::device& d);

/// Whether device `d` supports SIMD8 fp16 8 x 8 x 16 ESIMD DPAS (Xe1) without 16-lane fp16 DPAS.
bool fp16_dpas8(const sycl::device& d);

/// FP16 KV pool selection attention on SIMD8 fp16 8 x 8 x 16 ESIMD DPAS (12 query heads/KV head, 256 dims, 128 GRF).
bool prompt_attn_esimd_fp16(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* ids,
                            const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn,
                            int64_t n_q, sycl::event& e);

/// Whether queue `q`'s device supports Xe2 ESIMD native s4 x s8 and s4 x u8 8 x 16 x 32 DPAS (checked once per device
/// via capability query + 1-tile self-check; false on non-SPIR-V backends or under XESTRATA_NO_XMX=1).
bool s4_dpas16(sycl::queue& q);

/// flash_attn.cpp's selection form for INT8 K and V (12 query heads a KV head, 256 dims): q [n_q][n_kv * 12][256],
/// ids [n_q][cap] with steps' widths, attn as q.  False, nothing launched, where the page size is not a power of
/// two; `e` the last launch's event.
bool prompt_attn_esimd(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* ids,
                       const int32_t* steps, int64_t cap, int64_t n_kv, int64_t page_size, float* attn, int64_t n_q,
                       sycl::event& e);

/// The queries a work-group of the union form (prompt_attn_esimd_union).
constexpr int kUnionT = 4;

/// The same for i4r / i6r pools over the union of kUnionT neighbouring queries' selections, a work-group a group:
/// uids, umasks [group][ucap] and ucount [group] as flash_attn.cpp's union_lists writes them (cells ascending, bit j
/// where query j of the group selected the cell).  False, nothing launched, for other pools, a page size that is not a
/// power of two, or a device with less local memory than a work-group takes (prompt_attn_esimd_union_slm).
bool prompt_attn_esimd_union(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* uids,
                             const uint8_t* umasks, const int32_t* ucount, int64_t ucap, int64_t n_kv,
                             int64_t page_size, float* attn, int64_t n_q, sycl::event& e);
size_t prompt_attn_esimd_union_slm();

/// GQA-4 (g_heads=4, 4 queries x 4 heads = 16 rows) and GQA-6 (g_heads=6, 2 queries x 6 heads = 12 rows) int8 DPAS
/// over the union of neighbouring queries' selections (i4r / i6r / INT8 pools, 256 dims).
/// Optional `epilogue` fuses sigmoid output gating (and optional group-128 FWHT128 + INT8 quantization) in registers/SLM.
bool prompt_attn_esimd_gqa_union(sycl::queue& q, const float* qv, const QsaAttnPools& pools, const int32_t* uids,
                                 const uint8_t* umasks, const int32_t* ucount, int64_t ucap, int64_t n_kv,
                                 int g_heads, int64_t page_size, float* attn, int64_t n_q, sycl::event& e,
                                 const QsaAttnEpilogue* epilogue = nullptr);
size_t prompt_attn_esimd_gqa_union_slm();

/// Clean-room Xe2 native s4 DPAS grouped GEMM on raw Q4_0 weights and q8_1 activations (iq_mmq_grouped's arguments).
/// Returns false (nothing launched) when s4_dpas16(q) is false or shapes are unsupported, so iq_mmq falls back cleanly.
bool iq_mmq_q4_0_esimd(sycl::queue& q, const uint8_t* w, const uint8_t* const* wtab, size_t woff, size_t expert_bytes,
                       int64_t w_rows, int64_t w_cols, int n, const int8_t* x8, const float* xs, int64_t total_rows,
                       const int32_t* bounds, int64_t max_rows, const int32_t* ids, float* dst, int64_t ld_dst,
                       sycl::event& e);

/// Load-time repack of a Q4_0 matrix [N, K] (N % 16 == 0, K % 32 == 0) into contiguous Xe2 s4 VNNI 16x32 tiles
/// (288 bytes per tile: 16 FP16 scales + 64 int32 VNNI words; exact same byte footprint as raw Q4_0).
sycl::event repack_q4_0_s4_vnni(sycl::queue& q, const uint8_t* w_q4_0, uint8_t* w_vnni, int64_t N, int64_t K);

/// Load-time-repacked s4 DPAS GEMM on FP32 activations with 2-byte-plane 16-bit quantization (x = 256*hi + lo,
/// s8 hi + u8 lo; when two_plane=false uses 1-plane s8).  When named_barrier=true runs the producer/consumer
/// named_barrier prototype for A/B benchmarking.  Returns false if s4_dpas16(q) is false.
bool gemm_q4_0_s4_esimd(sycl::queue& q, const uint8_t* w_vnni, const float* x, float* y, int64_t M, int64_t N,
                        int64_t K, bool two_plane, bool named_barrier, sycl::event& e);

/// Whether device `d` supports Xe2 8x16x16 BF16 ESIMD DPAS + LSC 2D block loads (hardware capability check).
bool bf16_dpas16(const sycl::device& d);

/// Single-pass Xe2 ESIMD BF16 GEMM + SiLU (`lo16 = bf16(silu((xn16 @ w_down^T) * pre_scale))`): reads each row of
/// `xn16` once across all `LR` output columns (eliminating multi-pass DRAM re-reads and FP32 `lo` traffic).
bool fused_gr_down_silu_esimd(sycl::queue& q, const uint16_t* xn16, const uint16_t* w_down, uint16_t* lo16,
                              int64_t T, int64_t D, int64_t LR, float pre_scale, sycl::event& e);

/// Zero-SLM / SLM-staged Xe2 ESIMD BF16 up-projection + sigmoid + stream mix:
/// `mixed[t, d] = mean_c f32(xn16[t, c*N+d]) * sigmoid(lo16[t,:] . w_up[c*N+d,:]^T)`.
bool fused_gr_up_mix_esimd(sycl::queue& q, const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16,
                           float* mixed, uint16_t* mixed16, uint16_t* mixed_h, uint16_t* mixed16_lo,
                           int64_t T, int64_t N, int64_t LR, sycl::event& e);

/// Multi-token Xe2 ESIMD HC norm + XMX BF16 DPAS injection (no residual write):
/// reads `R [T, 4*N]`, computes per-stream RMSNorm -> `rs_out`, `xn16`, and optional `inj_out`.
bool hc_norm_rs_inj_esimd(sycl::queue& q, const float* R, const float* w_norm, const uint16_t* w_inj, float eps,
                          float* rs_out, uint16_t* xn16, float* inj_out, int64_t T, int n_embd, sycl::event& e);

/// Multi-token Xe2 ESIMD fused HC residual write + next-half RMSNorm + XMX BF16 DPAS injection.
bool hc_write_norm_rs_inj_esimd(sycl::queue& q, float* R, const float* bo, const float* inj_prev, int64_t inj_ld,
                                const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs_out,
                                uint16_t* xn16, float* inj_next, int64_t T, int n_embd, sycl::event& e,
                                bool bo_bf16 = false, bool r_f16 = false);

/// Multi-token Xe2 ESIMD fused MoE combine + HC residual write + next-half RMSNorm + XMX BF16 DPAS injection.
/// Supports FP32 or BF16 `Dm` (`dm_bf16`), FP32 or BF16 `shared` (`shared_bf16`), and FP32 or FP16 `R` (`r_f16`).
bool hc_moe_combine_write_norm_rs_inj_esimd(sycl::queue& q, const void* Dm, const int32_t* slot, const float* w_exp,
                                            const void* shared, const float* sg_ptr, int k, float* R,
                                            const float* inj_prev, int64_t inj_ld, const float* w_norm_next,
                                            const uint16_t* w_inj_next, float eps, float* rs_out, uint16_t* xn16,
                                            float* inj_next, int64_t T, int n_embd, bool dm_bf16, bool shared_bf16,
                                            sycl::event& e, bool r_f16 = false);

/// Zero-SLM, zero-barrier Xe2 ESIMD BF16 XMX QSA block scorer: computes `sum_{h=0..3} max(0, q_bf[q,h,:] . pooled_bf[b,:])`
/// using hardware-transposed `lsc_load_2d` + `dpas_bf16` and register-only ReLU+sum epilogue.
/// When `out_bf16 != nullptr`, writes BF16 scores (`uint16_t`) to halve DRAM score traffic; else writes FP32 `out`.
bool qsa_block_scores_bf16_esimd(sycl::queue& q, const uint16_t* pooled_bf, const uint16_t* q_bf, const int32_t* steps,
                                 int step_count, int step_nbid, int64_t nq, int64_t max_blocks, int64_t reach,
                                 float* out, uint16_t* out_bf16 = nullptr);

/// Xe2 ESIMD single-token hyper-connection read of Q6_0 / Q5_0 / Q8_0 projections (fused_gr.cpp's STRATA_HC_Q8
/// path).  The down kernel writes the partial dots `part[kc][hc_lr + 4]` (`kc < 16`) and the chunk sums of squares
/// after them; the up kernel adds SiLU(lo), the stream mix, `rs` and `inject_out`.  Both return false, nothing
/// launched, for other geometries, formats or devices (the caller then uses its SYCL kernels).
bool gr_read_q8_down_t1_esimd(sycl::queue& q, const float* R, const float* bo_prev, const float* inj_prev,
                              const float* w_norm, const uint16_t* w_inject, const uint8_t* q8_down, float* part,
                              bool apply, int n_embd, int hc_lr, HcQuantFmt hc_fmt, sycl::event& e);
bool gr_up_q8_t1_esimd(sycl::queue& q, const uint8_t* q8_up, const float* part, const float* R, float* R_out,
                       const float* bo_prev, const float* inj_prev, const float* w_norm, float eps, float* rs,
                       float* inject_out, float* mixed, bool apply, bool has_inject, int n_embd, int hc_lr,
                       HcQuantFmt hc_fmt, sycl::event& e);

}  // namespace strata::kernels::xe
