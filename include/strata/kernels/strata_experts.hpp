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

/// Quantized 64-element activation block for S_K DP4a kernels (matches strata::quant::sk::BlockQ8_1_G64).
struct alignas(16) StrataQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;  ///< d * sum(qs[0..63])
};
static_assert(sizeof(StrataQ8_1_G64) == 80, "StrataQ8_1_G64 must be 80 bytes");

/// Quantize FP32 rows `X[M][K]` (K multiple of 64) to `StrataQ8_1_G64` blocks `[M][K / 64]`.
void strata_quantize_q8_1_g64(const float* X, int M, int K, StrataQ8_1_G64* out, void* stream);

/// Quantize FP32 rows `X[M][K]` to per-row symmetric int8 `xq[M][K]` + `xsc[M]` for Q8_ROW DP4a decode.
void strata_quantize_x_q8(const float* X, int M, int K, int8_t* xq, float* xsc, void* stream);

/// Q8_ROW DP4a decode using already-quantized `(xq, xsc)` from `strata_quantize_x_q8`, avoiding redundant
/// quantization launches when multiple projections (Q/K/V/R/gate) share the same input tensor.
void strata_linear_q8row_prequant(const uint8_t* W, int N, int N_total, int K, const int8_t* xq, const float* xsc,
                                  float* Y, int M, void* stream);

/// S_K (`S2_K..S8_K`) DP4a linear projection using pre-quantized `StrataQ8_1_G64` activations `x_g64[M][K / 64]`.
void strata_linear_sk_q8(int32_t fmt, const uint8_t* W, int N, int K, const StrataQ8_1_G64* x_g64, float* Y, int M,
                         void* stream);

/// Decode linear projection (`M < 16` or fallback without matrix engines): supports Q8_ROW (DP4a), S2_K..S8_K,
/// BF16, F32, and dense SF4 / MX8.  `N_total` is the full matrix row count for Q8_ROW's leading scale table and the
/// SF4 / MX8 scale tables after the codes (`<= 0` means `N`).  Dense SF4: a 16-byte header {amax, denominator, 0, 0},
/// E2M1 nibbles [N_total][K/2], E4M3 scales [N_total][K/16]; dense MX8: E4M3 [N_total][K], UE8M0 [N_total][K/32]
/// (K a multiple of 32); the products run in FP32 from the stored codes.
void strata_linear_decode(int32_t fmt, const uint8_t* W, int N, int N_total, int K, const float* X, float* Y, int M,
                          int8_t* xq_scratch, float* xsc_scratch, void* stream);

/// Dequantize dense rows `[n0, n0 + nc)` of length `K` from Q8_ROW, S2_K..S8_K, BF16, F32, SF4 or MX8 into FP16
/// `dst[nc][K]` for shared `prefill::Gemm::f16`.
void strata_dequant_dense_f16(int32_t fmt, const uint8_t* W, int n0, int nc, int K, int N_total, uint16_t* dst,
                              void* stream);

/// GPU-side expert binning over `P = M * top_k` routed pairs across `n_experts` (1..512).
void strata_moe_plan(const int32_t* topk_idx, int P, int n_experts, int32_t* uexp, int32_t* uoff, int32_t* ucnt,
                     int32_t* pair_list, int32_t* n_uniq_dev, void* stream);

/// GPU-side load-balanced tile-list binning over `P = M * top_k` pairs into tiles of at most `tile_m` tokens per
/// active expert (zero host sync, graph-capturable).  Each emitted tile `t` owns expert `tile_exp[t]` and pair range
/// `pair_list[tile_off[t] .. tile_off[t] + tile_cnt[t])`.
void strata_moe_plan_tiles(const int32_t* topk_idx, int P, int n_experts, int tile_m, int32_t* tile_exp,
                           int32_t* tile_off, int32_t* tile_cnt, int32_t* pair_list, int32_t* n_tiles_dev,
                           void* stream);

/// Whether the device supports shared INT8 matrix-engine grouped products (`iq_mmq_grouped`) for `.strata` S_K prefill.
bool strata_mmq_usable(void* stream);

/// Byte size of an `iq_mmq` INT8 activation buffer for `rows` x `cols` (wraps `iq_mmq_act_bytes`).
size_t strata_mmq_act_bytes(int64_t rows, int64_t cols);

/// Dual-order device MoE binning for S_K INT8 `iq_mmq_grouped` prefill: bins `P` pairs into pre-sorted `gu` and `dn`
/// expert-code buckets (`n_experts <= 256`, up to 6 code buckets) and emits per-bucket `{gu_max[6], gu_rows[6],
/// dn_max[6], dn_rows[6]}` in `bucket_stats[24]`.
void strata_moe_plan_mmq(const int32_t* topk_idx, const int32_t* gu_slot_of_exp, const int32_t* dn_slot_of_exp,
                         const int32_t* gu_bkt_of_slot, const int32_t* dn_bkt_of_slot, int P, int n_experts,
                         int32_t* gu_bounds, int32_t* dn_bounds, int32_t* gu_slot_of_pair, int32_t* gu_to_dn_row,
                         int32_t* gu_row_exp, int32_t* dn_pairs, int32_t* bucket_stats, void* stream);

/// Quantize `tokens` FP32 rows of `cols` values once each and scatter into `tokens * k_used` `iq_mmq` INT8 rows at
/// `slot[t * k_used + k]`.
void strata_mmq_quantize_scatter(const float* x, const int32_t* slot, void* xq, int64_t cols, int64_t tokens,
                                 int k_used, void* stream);

/// Shared INT8 matrix-engine grouped product (`iq_mmq_grouped`) for one `.strata` S_K code bucket (`paired == false`:
/// `kStrataSk + code`; `paired == true`: `kStrataSkPaired + code`).
void strata_mmq_grouped_sk(int sk_code, bool paired, int64_t w_rows, int64_t w_cols, int n_experts, const void* xq,
                           int64_t total_rows, const int32_t* bounds, int64_t max_rows, const int32_t* ids, float* dst,
                           int64_t ld_dst, const uint8_t* const* wtab, int64_t rows, void* stream);

/// Fused SiTU + `1/sq_xd_dn` scaling + `iq_mmq` INT8 (`q8_32`) quantization with direct scatter from `gu`-sorted row
/// `r_gu` to `dn`-sorted row `gu_to_dn_row[r_gu]`.
void strata_moe_situ_invsq_quant_mmq(const StrataExpertDev* ex_layer, const float* y_gu, const int32_t* gu_row_exp,
                                     const int32_t* gu_to_dn_row, int P, int inter, float situ_beta,
                                     float situ_linear_beta, void* hq_mmq, void* stream);

/// Weighted reduction across `top_k` routed experts: `moe_out[m][d] = sum_k topk_w[m*top_k+k] * y_pairs[(m*top_k+k)*hidden+d]`.
void strata_moe_weighted_reduce(const float* y_pairs, const float* topk_w, float* moe_out, int M, int hidden,
                                int top_k, void* stream);

/// Parameterized fused gate/up + SiTU (+ optional `1/sq_xd_dn` for S_K down) for heterogeneous .strata experts
/// (`SF4`, `MX8`, `S2_K..S8_K`).
void strata_moe_gu_situ(const StrataExpertDev* ex_layer, const float* x_in, const int32_t* uexp, const int32_t* uoff,
                        const int32_t* ucnt, const int32_t* pair_list, const int32_t* n_uniq_dev, int max_uniq,
                        int hidden, int inter, int top_k, float situ_beta, float situ_linear_beta, float* h_act,
                        void* stream, bool single_tok = false);

/// Whether the device supports single-launch heterogeneous S_K INT8 matrix-engine prefill MoE (zero host sync).
bool strata_moe_sk_tc_usable(void* stream);

/// Single-launch heterogeneous S_K INT8 matrix-engine MoE gate/up + SiTU + `1/sq_xd_dn` + fused `StrataQ8_1_G64`
/// epilogue over tiles from `strata_moe_plan_tiles` (`tile_m` in {16, 32, 64}).
void strata_moe_sk_tc_gu(const StrataExpertDev* ex_layer, const StrataQ8_1_G64* x_g64, const int32_t* tile_exp,
                         const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                         const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden, int inter, int top_k,
                         float situ_beta, float situ_linear_beta, StrataQ8_1_G64* h_g64, void* stream);

/// Single-launch heterogeneous paired-2-row S_K INT8 matrix-engine MoE down projection (multiplied by `topk_w`).
void strata_moe_sk_tc_dn(const StrataExpertDev* ex_layer, const float* topk_w, const StrataQ8_1_G64* h_g64,
                         const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                         const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden,
                         int inter, float* y_pairs, void* stream);

/// Companion gate/up + SiTU kernel for `SF4`/`MX8` experts only (skips S_K tiles immediately); writes `h_f32`
/// (and `h_g64` when `dn_code` is S_K and `h_g64 != nullptr`).  Uses FP16 matrix engines when `tile_m >= 16` on
/// capable devices, else vectorized scalar fallback.
void strata_moe_sf4_mx8_gu(const StrataExpertDev* ex_layer, const float* x_in, const int32_t* tile_exp,
                           const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                           const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter, int top_k,
                           float situ_beta, float situ_linear_beta, float* h_f32, StrataQ8_1_G64* h_g64, void* stream,
                           int tile_m = 4);

/// Companion down projection kernel for `SF4`/`MX8` experts only (skips S_K tiles immediately); reads `h_f32` and
/// writes `y_pairs` (optionally multiplied by `topk_w` when `apply_topk_w` is true).  Uses FP16 matrix engines when
/// `tile_m >= 16` on capable devices.
void strata_moe_sf4_mx8_dn(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* tile_exp,
                           const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                           const int32_t* n_tiles_dev, int max_tiles, int hidden, int inter, const float* h_f32,
                           float* y_pairs, bool apply_topk_w, void* stream, int tile_m = 4);

/// Tile-balanced Q8_1_G64 DP4a fused gate/up + SiTU + fused `Q8_1_G64` epilogue (`h_g64` when `dn_code` is S_K,
/// `h_f32` when `dn_code` is SF4/MX8) over tiles from `strata_moe_plan_tiles`.  When `all_sk` is true, dispatches
/// a barrier-free S_K-only kernel without SF4/MX8 register pressure.
void strata_moe_gu_situ_q8(const StrataExpertDev* ex_layer, const float* x_in, const StrataQ8_1_G64* x_g64,
                           const int32_t* tile_exp, const int32_t* tile_off, const int32_t* tile_cnt,
                           const int32_t* pair_list, const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden,
                           int inter, int top_k, float situ_beta, float situ_linear_beta, float* h_f32,
                           StrataQ8_1_G64* h_g64, void* stream, bool all_sk = false);

/// Parameterized down projection (`SF4`, `MX8`, paired 2-row `S2_K..S8_K`) scaled by `topk_w` into `y_pairs[P][hidden]`.
void strata_moe_down(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* uexp, const int32_t* uoff,
                     const int32_t* ucnt, const int32_t* pair_list, const int32_t* n_uniq_dev, int max_uniq,
                     int hidden, int inter, const float* h_act, float* y_pairs, void* stream, bool single_tok = false);

/// Tile-balanced Q8_1_G64 DP4a paired-2-row down projection (plus SF4/MX8 fallback) reading `h_g64` for S_K down
/// experts and `h_f32` for SF4/MX8 down experts.  When `all_sk` is true, dispatches a barrier-free S_K-only kernel.
void strata_moe_down_q8(const StrataExpertDev* ex_layer, const float* topk_w, const int32_t* tile_exp,
                        const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_list,
                        const int32_t* n_tiles_dev, int max_tiles, int tile_m, int hidden, int inter,
                        const float* h_f32, const StrataQ8_1_G64* h_g64, float* y_pairs, void* stream,
                        bool all_sk = false);

/// FP32-activation Q8_0 (`type 8` and `kNativeQ8Rows`) decode linear (`M < 16`) for exact parity without Q8_1
/// activation quantization.
void gguf_linear_q8_0_f32(int32_t w_type, const void* W_blocks, int N, int K, const float* X, float* Y, int M,
                          void* stream);

/// FP32-activation grouped GGUF MoE gate/up + SiTU (`NVFP4` type 40 and `Q8_0` type 8) directly on `ExpertCache` blobs.
void gguf_moe_gu_situ_f32(int32_t gu_type, int32_t up_type, uint64_t up_off, uint64_t tail_off,
                          const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                          const int32_t* ent_tok, int max_groups, int hidden, int inter, float situ_beta,
                          float situ_linear_beta, const float* x_in, float* h_act, bool single_tok, void* stream);

/// FP32-activation grouped GGUF MoE down projection (`NVFP4` type 40 and `Q8_0` type 8) into `exp_parts`.
void gguf_moe_down_f32(int32_t d_type, uint64_t down_off, uint64_t tail_off, const unsigned long long* grp_ptr,
                       const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, int max_groups,
                       int hidden, int inter, const float* h_act, float* exp_parts, bool single_tok, void* stream);

/// Weighted-pair reduction across `top_k` routed experts: `moe_out[m][d] = sum_k y_pairs[(m * top_k + k) * hidden + d]`.
/// When `topk_idx != nullptr`, pairs with `topk_idx[m * top_k + k] < 0` (CED-deferred slots) are skipped.
void strata_moe_reduce(const float* y_pairs, float* moe_out, int M, int hidden, int top_k, void* stream,
                       const int32_t* topk_idx = nullptr);

/// Single-expert FP16 dequantization of gate/up `[2 * inter, hidden]` and down `[hidden, inter]` for prefill
/// `prefill::Gemm::f16`.
void strata_dequant_expert_gu_f16(StrataExpertDev ed, int hidden, int inter, uint16_t* dst_f16, void* stream);
void strata_dequant_expert_dn_f16(StrataExpertDev ed, int hidden, int inter, uint16_t* dst_f16, void* stream);

/// Single-expert vectorized FP16 dequantization for GGUF NVFP4 (40) / Q8_0 (8) `ExpertCache` blobs (writes
/// interleaved `[2 * inter, hidden]` gate/up with per-projection tail scales folded in, or `[hidden, inter]` down).
void gguf_dequant_expert_gu_f16(int32_t gu_type, int32_t up_type, const uint8_t* blob, uint64_t up_off,
                                uint64_t tail_off, int hidden, int inter, uint16_t* dst_u16, void* stream);
void gguf_dequant_expert_dn_f16(int32_t d_type, const uint8_t* blob, uint64_t down_off, uint64_t tail_off, int hidden,
                                int inter, uint16_t* dst_u16, void* stream);

/// Prefill expert helpers: gather FP32 tokens to FP16, apply SiTU (+ `1/sq` for S_K down) -> FP16, scatter (scaled
/// by `topk_w` when non-null, or unweighted copy when `topk_w == nullptr`).
void strata_moe_gather_f16(const float* x_in, const int32_t* pair_list, int off, int n, int hidden, int top_k,
                           uint16_t* x_f16, void* stream);
void strata_moe_situ_invsq_f16(StrataExpertDev ed, const float* y_gu, int n, int inter, float situ_beta,
                               float situ_linear_beta, uint16_t* h_f16, void* stream);
void strata_moe_scatter_w(const float* y_dn, const float* topk_w, const int32_t* pair_list, int off, int n, int hidden,
                          float* y_pairs, void* stream);

/// Device embedding lookup for `.strata` / `.yskn` trunk `embed.weight` (`BF16`, `Q8_ROW`, `MX8` or `F32`) -> raw
/// FP32 `[M][D]`.
void strata_embed_lookup(int32_t fmt, const uint8_t* W, int vocab_padded, int D, const int32_t* tok_ids, float* out,
                         int M, void* stream);

/// Scatter CPU-evaluated weighted expert outputs `[n_pairs][hidden]` into `y_pairs[pair_ids[j]][hidden]`.
void strata_moe_scatter_cpu(const float* y_cpu, const int32_t* pair_ids, float* y_pairs, int n_pairs, int hidden,
                            void* stream);

}  // namespace strata::kernels
