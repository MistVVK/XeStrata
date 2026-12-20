// SPDX-FileCopyrightText: 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
// XeStrata adapted radiance's grouped expert interfaces for device caches and CPU offload.
// include/strata/kernels/iqr_moe.hpp - model-agnostic grouped MoE kernels and CPU offload/oracle over IQR-V4 weights
// (written after radiance's libr4d/r4d_moe_iqr.hip and libref/ref_moe.cpp; small-batch routing/pack/CSR fusion after
// kusuriya-labs/shelf commit 0a70273cc1c2a86bfe54079f9fde51d755da6916, MIT License, Copyright (c) 2026 kusuriya-labs).
//
// Shared across all MoE models (any expert count E, top_k, (hidden, inter), activation, and iqr::Form) and all
// backends (Intel XMX16/XMX8, AMD RDNA3/4 WMMA, NVIDIA sm_80+ mma_s8, portable joint_matrix, DP4a fallback, and CPU).
// Supports contiguous VRAM expert arrays, PlainModel-style tiered VRAM caches (res_slot + slot_offsets / host-USM
// fallback / skip-miss for concurrent CPU ExpertPool execution), and arbitrary per-expert pointer tables.
#pragma once

#include "strata/kernels/iqr.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels::iqr {

/// MoE FFN activation kind for fused gate_up -> activation -> fwht128 int8 quantization.
enum class MoeActKind : int {
    SwiGLU = 0,     ///< (gate / (1 + exp(-gate))) * up
    SiTU = 1,       ///< beta * tanh(clamp(gate/beta, -15, 15)) * sigmoid(gate) * linear_beta * tanh(clamp(up/linear_beta, -15, 15))
    ReLU2 = 2,      ///< max(up, 0)^2 when !has_gate, or max(gate, 0)^2 * up when has_gate
    SigmoidMul = 3, ///< sigmoid(gate) * up
};

/// Parameters of the MoE intermediate activation.
struct MoeActParams {
    MoeActKind kind = MoeActKind::SwiGLU;
    bool has_gate = true;      ///< true: gate_up is [2*inter] = [gate; up]; false: [inter] = [up] only
    float beta = 4.0f;         ///< SiTU gate tanh scale (default 4.0)
    float linear_beta = 25.0f; ///< SiTU up tanh scale (default 25.0)
};

/// Layout of one repacked IQR matrix (gate_up or down) inside an expert buffer.
struct ExpertMatLayout {
    Form form{};
    int rows = 0;           ///< N (multiple of 16 for sub-byte forms)
    int cols = 0;           ///< K (multiple of 128; multiple of 256 for U8Group256RowBf16)
    size_t codes_off = 0;   ///< 256B-aligned offset of repacked codes plane
    size_t scale_off = 0;   ///< 256B-aligned offset of primary scale plane
    size_t scale2_off = 0;  ///< 256B-aligned offset of secondary scale plane (col_factor / scale.1)
    size_t aux_off = 0;     ///< 256B-aligned offset of lut or zeros plane
    size_t total_bytes = 0; ///< 256B-aligned total size of this matrix
    bool has_scale2 = false;
    bool has_aux = false;
};

/// Unified contiguous layout of one full MoE expert blob `[gu | dn]`.
struct ExpertBlobLayout {
    ExpertMatLayout gu{};
    ExpertMatLayout dn{};
    int hidden = 0;
    int inter = 0;
    bool has_gate = true;
    size_t gu_off = 0;
    size_t dn_off = 0;
    size_t total_bytes = 0;
};

/// Compute the 256B-aligned repacked layout of a single expert matrix.
ExpertMatLayout make_expert_mat_layout(const Form& form, int rows, int cols, bool has_col_factor = false) noexcept;

/// Compute the 256B-aligned repacked layout of a complete `[gate_up | down]` expert blob.
ExpertBlobLayout make_expert_blob_layout(const Form& gu_form, const Form& dn_form, int hidden, int inter,
                                         bool has_gate = true, bool gu_has_col_factor = false,
                                         bool dn_has_col_factor = false) noexcept;

/// Build a `WeightDev` view into a repacked matrix buffer starting at `mat_base`.
WeightDev weight_dev_from_blob(const ExpertMatLayout& layout, const uint8_t* mat_base) noexcept;

/// Repack canonical `.rad` planes of one expert matrix into `dst_mat[0..layout.total_bytes)`.
bool repack_expert_mat(const ExpertMatLayout& layout, const CanonicalPlanes& src, uint8_t* dst_mat, size_t dst_bytes,
                       std::string* err = nullptr);

/// Repack canonical `.rad` planes of both `gu` and `dn` into one contiguous expert blob `dst_blob[0..layout.total_bytes)`.
bool repack_expert_blob(const ExpertBlobLayout& layout, const CanonicalPlanes& gu_src, const CanonicalPlanes& dn_src,
                        uint8_t* dst_blob, size_t dst_bytes, std::string* err = nullptr);

/// Device (or host for CPU reference) weight addressing descriptor for one projection of `n_expert` experts.
/// Supports three residency modes in a single grouped launch:
///   1. Contiguous VRAM array: `blob_base != nullptr`, `blob_stride > 0`, `res_slot == nullptr`.
///      Expert `e` is at `blob_base + e * blob_stride + mat_off`.
///   2. Tiered VRAM cache (`PlainModel` res_d_ / slot_off_d_): `blob_base != nullptr`, `res_slot != nullptr`.
///      For `slot = res_slot[e] >= 0`, expert `e` is at `blob_base + (slot_offsets ? slot_offsets[slot] : slot * blob_stride) + mat_off`.
///      For `res_slot[e] < 0`, if `fallback_blobs != nullptr && fallback_blobs[e] != 0`, reads `fallback_blobs[e] + mat_off`
///      (e.g. mapped pinned host USM); otherwise skips expert `e` on GPU (leaving misses to CPU `ExpertPool` or zeroing
///      when `zero_missing` is true).
///   3. Explicit per-expert pointer tables (`RAD_OPD_WTAB`): `blob_base == nullptr`, `codes_ptrs != nullptr`,
///      `scale_ptrs != nullptr` (device arrays of `uint64_t[n_expert]`, 0 entry = miss/skip).
struct MoeExpertWeights {
    ExpertMatLayout mat{};
    int n_expert = 0;
    int n_active = 0;  ///< optional upper bound of live experts in this bucket (0 = n_expert)
    const uint8_t* blob_base = nullptr;
    size_t blob_stride = 0;
    size_t mat_off = 0;
    const int32_t* res_slot = nullptr;
    const uint64_t* slot_offsets = nullptr;
    const uint64_t* fallback_blobs = nullptr;
    const uint64_t* codes_ptrs = nullptr;
    const uint64_t* scale_ptrs = nullptr;
    const uint64_t* scale2_ptrs = nullptr;
    const uint64_t* aux_ptrs = nullptr;
    const float* xform_smooth_inv = nullptr;  ///< MIX2 v2: [mat.cols] FP32 1/smooth
    const uint8_t* xform_sign = nullptr;      ///< MIX2 v2: [mat.cols/8] LSB-first sign bits
};

/// Direct (unsorted) routing descriptor: slot `s = tok * top_k + k` routes to `expert_ids[s]`.
/// Ideal for decode (`T = 1..16`): zero sorting or block-map overhead, single grouped launch.
struct MoeDirectRoute {
    const int32_t* expert_ids = nullptr; ///< [T * top_k] expert id per (token, slot); <0 or >=n_expert = dropped
    int T = 0;                           ///< number of tokens
    int top_k = 0;                       ///< routed experts per token
    bool a_sorted = false;               ///< false (gate_up): read X[slot / top_k]; true (down): read X[slot]
    bool zero_missing = false;           ///< true: zero rows of non-resident experts; false: leave untouched
};

/// Sorted CSR routing descriptor (matching `ref_moe.cpp` / `r4d_moe_iqr.hip` and `moe_route_lists`):
/// Expert `e` owns sorted rows `[expert_off[e], expert_off[e + 1])`.
struct MoeSortedRoute {
    const int32_t* sorted_slots = nullptr; ///< [n_slots] flattened `tok * top_k + k` (or bare `tok` when tok_div == 1), -1 dropped
    const int32_t* expert_off = nullptr;   ///< [n_expert + 1] CSR offsets
    int n_slots = 0;                       ///< total routed rows (`T * top_k`)
    int top_k = 1;                         ///< routed experts per token
    int tok_div = 0;                       ///< divisor for token id from `sorted_slots[r]` (0 => use `top_k`, 1 => already token id)
    bool a_sorted = false;                 ///< false (gate_up): gather X[sorted_slots[r] / div]; true (down): read X[r]
    bool zero_missing = false;             ///< true: zero rows of non-resident experts; false: leave untouched
};

// ---- GPU entry points (src/kernels/xe/iqr_moe.cpp) ----

/// Scratch bytes required by `moe_gemm_sorted` / `moe_gemm_sorted_bf16` (device run-map buffers).
size_t moe_gemm_scratch_bytes(int n_slots, int n_expert) noexcept;

/// Direct (unsorted) grouped MoE GEMM / GEMV: `Y[s, :] = X[row(s), :] @ W[expert_ids[s]]^T`.
void moe_gemm_direct(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                     float* y, int64_t ldy, void* stream);
void moe_gemm_direct_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                          uint16_t* y, int64_t ldy, void* stream);

/// Sorted CSR grouped MoE GEMM: builds device run-map in `scratch` and dispatches 0-LUT DP4a for tiny runs (<=2 rows)
/// and 3-GPU int8 MMA (Intel XMX / AMD WMMA / NVIDIA mma_s8 / joint_matrix / DP4a fallback) for larger runs.
void moe_gemm_sorted(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                     float* y, int64_t ldy, void* scratch, void* stream);
void moe_gemm_sorted_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                          uint16_t* y, int64_t ldy, void* scratch, void* stream);

/// Fused MoE intermediate activation (SwiGLU / SiTU / ReLU2 / SigmoidMul) + optional fwht128 + int8 quantization.
/// Optional `row_expert` + `res_slot` + `fallback_blobs` allows skipping missed rows on GPU.
void moe_gated_had_quant_i8(const float* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                            bool rotated, ActScaleMode scale_mode, int8_t* q, float* s, void* stream,
                            const int32_t* row_expert = nullptr, int n_expert = 0, const int32_t* res_slot = nullptr,
                            const uint64_t* fallback_blobs = nullptr);
void moe_gated_had_quant_i8_bf16(const uint16_t* gate_up, int64_t ld_gu, int n_rows, int inter,
                                 const MoeActParams& act, bool rotated, ActScaleMode scale_mode, int8_t* q, float* s,
                                 void* stream, const int32_t* row_expert = nullptr, int n_expert = 0,
                                 const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);
/// MIX2 v2 MoE intermediate activation + optional signed wide FWHT (B in {0, 128, 256, 512}) + Group128 A8 quant.
void moe_gated_had_quant_v2_i8(const float* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                               int fwht_block, const float* smooth_inv, const uint8_t* sign_u8, int8_t* q, float* s,
                               void* stream, const int32_t* row_expert = nullptr, int n_expert = 0,
                               const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);
void moe_gated_had_quant_v2_i8_bf16(const uint16_t* gate_up, int64_t ld_gu, int n_rows, int inter,
                                    const MoeActParams& act, int fwht_block, const float* smooth_inv,
                                    const uint8_t* sign_u8, int8_t* q, float* s, void* stream,
                                    const int32_t* row_expert = nullptr, int n_expert = 0,
                                    const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);

/// Deterministic router-weighted reduction over `top_k` expert outputs per token.
/// When `slot_map != nullptr`, `(tok, k)` reads row `slot_map[tok * top_k + k]` of `down_out`; else reads `tok * top_k + k`.
/// Optional `res_slot` / `fallback_blobs` skips non-resident experts (so GPU combines resident hits and CPU adds misses).
void moe_combine(const float* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w, int T,
                 int top_k, int hidden, float* out, int64_t ld_out, void* stream, const int32_t* slot_map = nullptr,
                 const float* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false,
                 int n_expert = 0, const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);
void moe_combine_bf16(const uint16_t* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w,
                      int T, int top_k, int hidden, uint16_t* out, int64_t ld_out, void* stream,
                      const int32_t* slot_map = nullptr, const uint16_t* shared = nullptr,
                      const float* shared_gate = nullptr, bool add_out = false, int n_expert = 0,
                      const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);

/// Total device scratch bytes required by `moe_ffn*` (covers activation quant, CSR routing, run-map, and intermediates).
size_t moe_ffn_scratch_bytes(int T, int top_k, int n_expert, int hidden, int inter, bool has_gate, bool bf16_io,
                             ActScaleMode act_scale_mode = ActScaleMode::Group128) noexcept;

/// End-to-end MoE FFN from pre-quantized `(xq, xs)`: `gate_up` -> fused act+fwht128+i8 -> `down` -> router combine.
/// Automatically chooses direct decode (T == 1 or tiny batches) vs CSR-sorted 3-GPU MMA prefill.
void moe_ffn_from_i8(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                     const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                     float* out, int64_t ld_out, void* scratch, void* stream, const float* shared = nullptr,
                     const float* shared_gate = nullptr, bool add_out = false);
void moe_ffn_from_i8_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                          const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                          uint16_t* out, int64_t ld_out, void* scratch, void* stream, const uint16_t* shared = nullptr,
                          const float* shared_gate = nullptr, bool add_out = false);

/// End-to-end MoE FFN from FP32 or BF16 token hidden states `x[T, hidden]` (performs fwht128+i8 quant into `scratch`).
void moe_ffn(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const float* x, int64_t ldx,
             const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act, float* out,
             int64_t ld_out, void* scratch, void* stream, const float* shared = nullptr,
             const float* shared_gate = nullptr, bool add_out = false);
void moe_ffn_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const uint16_t* x, int64_t ldx,
                  const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                  uint16_t* out, int64_t ld_out, void* scratch, void* stream, const uint16_t* shared = nullptr,
                  const float* shared_gate = nullptr, bool add_out = false);

/// Optional handle populated by `moe_ffn*_multi` when the caller defers `moe_combine` into a fused epilogue
/// (e.g. `moe_combine_bf16_gr_write_norm_rs_inj`). Populated only when sorted BF16 down-output runs in a single
/// pass with all experts GPU-resident (`T > 8`, `!add_out`, `live_res_slot == nullptr`).
struct MoeDeferredCombine {
    const uint16_t* dm_bf16 = nullptr;   ///< [T * top_k, hidden] BF16 expert down outputs in caller scratch
    const int32_t* slot_map = nullptr;   ///< [T * top_k] mapping from (t * top_k + k) to sorted row in dm_bf16
};

/// Heterogeneous-form MoE FFN (e.g. MIX1 layers with multiple per-expert/per-slot IQR forms sharing the same
/// activation contract): quantizes input once, runs CSR sort once (T >= 2), dispatches one grouped GEMM per unique
/// GU/DN form bucket (Mode 3 pointer tables skip experts outside each bucket), fuses activation once, and combines
/// once. Optional `live_res_slot` / `live_fallback` marks GPU-live experts across all buckets when offloading misses
/// to CPU ExpertPool.
void moe_ffn_from_i8_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                           const int8_t* xq, const float* xs, const int32_t* expert_ids, const float* router_w, int T,
                           int top_k, const MoeActParams& act, float* out, int64_t ld_out, void* scratch, void* stream,
                           const float* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false,
                           const int32_t* live_res_slot = nullptr, const uint64_t* live_fallback = nullptr,
                           MoeDeferredCombine* deferred_out = nullptr, void* shared_join_stream = nullptr,
                           const uint32_t* pre_dedup_n = nullptr, const void* pre_dedup_entries = nullptr,
                           int pre_dedup_kcap = 0);
void moe_ffn_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                   const float* x, int64_t ldx, const int32_t* expert_ids, const float* router_w, int T, int top_k,
                   const MoeActParams& act, float* out, int64_t ld_out, void* scratch, void* stream,
                   const float* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false,
                   const int32_t* live_res_slot = nullptr, const uint64_t* live_fallback = nullptr,
                   MoeDeferredCombine* deferred_out = nullptr, void* shared_join_stream = nullptr,
                   const uint32_t* pre_dedup_n = nullptr, const void* pre_dedup_entries = nullptr,
                   int pre_dedup_kcap = 0);

/// Return the `K_CAP` (2, 4, or 8) that `moe_ffn_from_i8_multi` uses for single-list `multi_dedup` on `stream`'s
/// device for `(gu_buckets, dn_buckets, T, top_k)`, or 0 when pre-packed dedup is not applicable.
int moe_small_batch_dedup_kcap(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets,
                               int n_dn, int T, int top_k, void* stream,
                               const int32_t* live_res_slot = nullptr) noexcept;

/// Fused 1-dispatch small-batch router top-k + bitmask/popcount dedup packing (`T = 2..8`, `T * top_k <= 128`,
/// `n_expert <= 512`, `k_cap in {2, 4, 8}`). Writes `(ids, weights)` AND `(d_n_entries, dedup_entries)` in one
/// work-group. Returns false without launching if shape/device is unsupported (caller falls back to `router_top10`).
bool moe_route_and_pack_dedup(const float* logits, int32_t* ids, float* weights, uint32_t* d_n_entries,
                              void* dedup_entries, int T, int n_expert, int top_k, int k_cap, void* stream,
                              bool norm = true, float scale = 1.0f, int ced_native_k = 0, float ced_theta = 0.0f);

// ---- CPU reference and small-VRAM offload (src/kernels/cpu/iqr_moe_cpu.cpp) ----

namespace cpu {

/// Evaluate one scalar element of the MoE intermediate activation (`SwiGLU`, `SiTU`, `ReLU2`, `SigmoidMul`).
float eval_moe_act(float g, float u, const MoeActParams& act) noexcept;

/// Execute one expert (`gate_up` -> activation + fwht128/i8 quant -> `down`) on CPU for `n_rows` input rows.
/// Designed for both exact CPU oracle verification and low-VRAM CPU ExpertPool offload.
void moe_expert_gu_dn(const WeightDev& gu, const WeightDev& dn, const int8_t* xq, const float* xs, int n_rows,
                      const MoeActParams& act, float* out, int64_t ld_out);
void moe_expert_gu_dn_bf16(const WeightDev& gu, const WeightDev& dn, const int8_t* xq, const float* xs, int n_rows,
                           const MoeActParams& act, uint16_t* out, int64_t ld_out);

/// Direct CPU oracle for one expert straight from canonical `.rad` planes (no repacking required).
void moe_expert_gu_dn_canonical(const Form& gu_form, const CanonicalPlanes& gu_planes, const Form& dn_form,
                                const CanonicalPlanes& dn_planes, int hidden, int inter, const int8_t* xq,
                                const float* xs, int n_rows, const MoeActParams& act, float* out, int64_t ld_out);

void moe_gemm_direct(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                     float* y, int64_t ldy);
void moe_gemm_direct_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeDirectRoute& route,
                          uint16_t* y, int64_t ldy);

void moe_gemm_sorted(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                     float* y, int64_t ldy);
void moe_gemm_sorted_bf16(const MoeExpertWeights& w, const int8_t* xq, const float* xs, const MoeSortedRoute& route,
                          uint16_t* y, int64_t ldy);

void moe_gated_had_quant_i8(const float* gate_up, int64_t ld_gu, int n_rows, int inter, const MoeActParams& act,
                            bool rotated, ActScaleMode scale_mode, int8_t* q, float* s,
                            const int32_t* row_expert = nullptr, int n_expert = 0, const int32_t* res_slot = nullptr,
                            const uint64_t* fallback_blobs = nullptr);
void moe_gated_had_quant_i8_bf16(const uint16_t* gate_up, int64_t ld_gu, int n_rows, int inter,
                                 const MoeActParams& act, bool rotated, ActScaleMode scale_mode, int8_t* q, float* s,
                                 const int32_t* row_expert = nullptr, int n_expert = 0,
                                 const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);

void moe_combine(const float* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w, int T,
                 int top_k, int hidden, float* out, int64_t ld_out, const int32_t* slot_map = nullptr,
                 const float* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false,
                 int n_expert = 0, const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);
void moe_combine_bf16(const uint16_t* down_out, int64_t ld_down, const int32_t* expert_ids, const float* router_w,
                      int T, int top_k, int hidden, uint16_t* out, int64_t ld_out, const int32_t* slot_map = nullptr,
                      const uint16_t* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false,
                      int n_expert = 0, const int32_t* res_slot = nullptr, const uint64_t* fallback_blobs = nullptr);

void moe_ffn_from_i8(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                     const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                     float* out, int64_t ld_out, const float* shared = nullptr, const float* shared_gate = nullptr,
                     bool add_out = false);
void moe_ffn_from_i8_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const int8_t* xq, const float* xs,
                          const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                          uint16_t* out, int64_t ld_out, const uint16_t* shared = nullptr,
                          const float* shared_gate = nullptr, bool add_out = false);

void moe_ffn(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const float* x, int64_t ldx,
             const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act, float* out,
             int64_t ld_out, const float* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false);
void moe_ffn_bf16(const MoeExpertWeights& gu, const MoeExpertWeights& dn, const uint16_t* x, int64_t ldx,
                  const int32_t* expert_ids, const float* router_w, int T, int top_k, const MoeActParams& act,
                  uint16_t* out, int64_t ld_out, const uint16_t* shared = nullptr, const float* shared_gate = nullptr,
                  bool add_out = false);
void moe_ffn_from_i8_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                           const int8_t* xq, const float* xs, const int32_t* expert_ids, const float* router_w, int T,
                           int top_k, const MoeActParams& act, float* out, int64_t ld_out,
                           const float* shared = nullptr, const float* shared_gate = nullptr, bool add_out = false,
                           const int32_t* live_res_slot = nullptr, const uint64_t* live_fallback = nullptr);
void moe_ffn_multi(const MoeExpertWeights* gu_buckets, int n_gu, const MoeExpertWeights* dn_buckets, int n_dn,
                   const float* x, int64_t ldx, const int32_t* expert_ids, const float* router_w, int T, int top_k,
                   const MoeActParams& act, float* out, int64_t ld_out, const float* shared = nullptr,
                   const float* shared_gate = nullptr, bool add_out = false,
                   const int32_t* live_res_slot = nullptr, const uint64_t* live_fallback = nullptr);

}  // namespace cpu

}  // namespace strata::kernels::iqr
