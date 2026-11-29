// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/relpos_attn.hpp - shared relative-position + learned-sink + sigmoid-gated GQA attention
// (Stage 3 B9), fully parameterized at run time with no hardcoded model constants.
#pragma once

#include <cstdint>

namespace strata::kernels {

struct RelPosAttnShape {
    int n_head = 0;       ///< query heads (must be a multiple of n_head_kv)
    int n_head_kv = 0;    ///< KV heads
    int head_dim = 0;     ///< head dimension (64, 128, or 256)
    int d_rel = 0;        ///< relative-position projection width (1..32)
    int rel_extent = 0;   ///< maximum clamped relative distance (rel_proj_pad row stride = rel_extent + 1)
    int is_swa = 0;       ///< 1: sliding-window ring KV cache; 0: full attention
    int swa_win = 0;      ///< sliding window size when is_swa != 0
    int kv_stride = 0;    ///< cells per batch slot in k_cache / v_cache
};

/// Fused relative-position + learned-sink GQA attention with sigmoid output gate and optional QSA block-selection IDs.
/// Layouts:
///   q_buf, gate_buf, attn_out : [M, n_head, head_dim] FP32
///   r_buf                     : [M, n_head, d_rel] FP32
///   rel_proj_pad              : [d_rel, rel_extent + 1] FP32
///   sinks_buf                 : [M, n_head] FP32
///   k_cache, v_cache          : [n_slots * kv_stride, n_head_kv, head_dim] FP16 (uint16_t bits)
///   slot_ids, pos_buf         : [M] int32
///   sel_ids (optional)        : [M, sel_cap] int32 ascending cell positions
///   sel_steps (optional)      : [M, kStepCount] int32 (width at kStepWidth)
///   sel_use (optional)        : [M] uint8 (nonzero -> attend to sel_ids)
void relpos_sink_gqa_attn(const float* q_buf, const float* r_buf, const float* rel_proj_pad, const float* sinks_buf,
                          const float* gate_buf, const uint16_t* k_cache, const uint16_t* v_cache,
                          const int32_t* slot_ids, const int32_t* pos_buf, float* attn_out, int M,
                          const RelPosAttnShape& shape, void* stream, const int32_t* sel_ids = nullptr,
                          const int32_t* sel_steps = nullptr, const uint8_t* sel_use = nullptr, int sel_cap = 0);

/// Range-bounded online-softmax partial accumulation for tiered / paged global KV (VRAM / Host RAM / NVMe SSD).
/// Attends to keys with logical positions in `[range_start, min(range_end, pos_buf[m] + 1))` stored at local index
/// `k - range_start` inside `k_cache` / `v_cache` (layout `[n_slots * shape.kv_stride, n_head_kv, head_dim]`).
/// When `accumulate == false`, initializes `(run_m [M, n_head], run_l [M, n_head], run_o [M, n_head, head_dim])`
/// (folding `sinks_buf` when `include_sink` is true); when `accumulate == true`, merges via exact online softmax.
void relpos_sink_gqa_attn_partial(const float* q_buf, const float* r_buf, const float* rel_proj_pad,
                                  const float* sinks_buf, const uint16_t* k_cache, const uint16_t* v_cache,
                                  const int32_t* slot_ids, const int32_t* pos_buf, float* run_m, float* run_l,
                                  float* run_o, int M, const RelPosAttnShape& shape, int range_start, int range_end,
                                  bool include_sink, bool accumulate, void* stream);

/// Finalize online-softmax accumulators `(run_l [M, n_head], run_o [M, n_head, head_dim])` with fused sigmoid gate
/// into `attn_out [M, n_head, head_dim]`.
void relpos_sink_gqa_attn_finalize(const float* run_l, const float* run_o, const float* gate_buf, float* attn_out,
                                   int M, int n_head, int head_dim, void* stream);

}  // namespace strata::kernels
