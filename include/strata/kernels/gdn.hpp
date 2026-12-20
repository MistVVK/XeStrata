// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/gdn.hpp - the gated delta-net (GDN) layer's non-projection parts, P2.S2.
//
// Transcribed from `ref/gdn.py`, which is itself transcribed from `build_layer_attn_linear` and
// `build_delta_net_autoregressive`.  The kernels are native_gdn.hpp's recurrence and native_gdn_preprocess.hpp's
// conv, norms and gates (fused in fused_gdn.hpp); this header holds the geometry and the gate setting they share.
//
// Geometry of the real artifact (48 layers are GDN, 12 are QSA):
//
//     S = state_size = 128          head_k_dim == head_v_dim
//     h_k = 16  k/q heads           h_v = 48  v heads        (idx[h] = h % h_k)
//     C   = 2*128*16 + 128*48 = 10240 channels               d_conv = 4
//
// STATE LAYOUT.  This is the one place the kernels deliberately differ from the reference, and the reason is
// coalescing.  `ref/gdn.py` carries the state as (S, S, H_v) = (i, j, h); here it is **(S, H_v, S)** =
// (i, h, j), so that for a fixed i a warp walking consecutive j reads CONTIGUOUS memory.  The state is a
// runtime buffer, not a weight, so this costs nothing to choose - but it must be said, because the two
// layouts index the same three numbers and a mismatch is silent.
//
// WHAT MAKES THE RECURRENCE PARALLEL, and it is worth stating because it is not obvious:
//
//     dec      = exp(gate)                          (h_v,)
//     st       = state * dec
//     sk[h,j]  = sum_i st[i,j,h] * k[idx[h]][i]
//     d[h,j]   = (v[h,j] - sk[h,j]) * beta[h]
//     st[i,j,h] += k[idx[h]][i] * d[h,j]
//     o[h,j]   = sum_i st[i,j,h] * q[idx[h]][i]
//
// Every line touches ONLY the (j, h) column.  Nothing couples one column to another, so one thread can own a
// column for the whole step and no barrier is needed anywhere in the recurrence.  (The decay must still be
// applied BEFORE the rank-1 update - `ref/gdn.py` PROPERTY 5 pins that, and the test re-pins it here.)
#pragma once

#include "strata/kernels/window_limits.hpp"

#include <cstdint>

namespace strata::kernels {

/// Geometry of one GDN layer.  The real artifact: S = 128, h_k = 16, h_v = 48.
struct GdnShapes {
    int64_t S = 0;    ///< head dim, and the state's contracted axis
    int64_t h_k = 0;  ///< key/query heads (q and k are (h_k, S))
    int64_t h_v = 0;  ///< value heads (v, z, o are (h_v, S)); h_v must be a multiple of h_k
};

/// The closing norm's gate for every GDN kernel that applies it (`native_gdn_out_norm`, `fused_gdn_step_norm` and
/// the verify-window kernels): false (the default) `sigmoid(z)`, qwen4exp's; true
/// `silu(z)`, qwen35moe's.  Set before the session's graphs are captured; captured graphs keep the gate they saw.
void gdn_set_silu_gate(bool silu);
bool gdn_silu_gate();

/// How value heads pair with key/query heads when h_v > h_k: false (the default) modulo `h % h_k` (qwen4exp,
/// qwen35moe); true grouped `h / (h_v / h_k)` (repeat_interleave, gigachat4).  Set before graphs are captured.
void gdn_set_grouped_heads(bool grouped);
bool gdn_grouped_heads();

/// Compact off-trunk accepted tree rows in-place across all GDN layers (qkv/h/gate/beta), QSA raw indexer keys,
/// final residual R, and DFlash2 tap rows in a single launch. Pairs must satisfy dst[p] < src[p] with ascending dst.
struct TreeRowsCompactArgs {
    int n_pairs = 0;
    int dst[kWindowMaxT] = {};
    int src[kWindowMaxT] = {};
    float* qkv_l = nullptr;
    float* h_l = nullptr;
    float* gate_l = nullptr;
    float* beta_l = nullptr;
    int64_t n_gdn = 0;
    int64_t mt = 0;
    int64_t c_dim = 0;
    int64_t hv_dim = 0;
    float* idx_raw_l = nullptr;
    int64_t n_qsa = 0;
    int64_t id_dim = 0;
    float* r_buf = nullptr;
    int64_t r_dim = 0;
    float* tap_buf = nullptr;
    int64_t tap_dim = 0;
    float* hist_snap = nullptr;
    int64_t hist_snap_dim = 0;
};

/// Promote off-trunk accepted KV cells in-place across up to kMaxLayers QSA layers in one launch (supports kv_mode
/// 0 identity, 1 streamed page_table, and 2 ring). Pairs must satisfy dst_cell[p] < src_cell[p] in ascending order.
struct TreeKvCompactArgs {
    static constexpr int kMaxLayers = 12;
    int n_layers = 0;
    int n_pairs = 0;
    int kv_mode = 0;
    int64_t page_size = 0;
    int64_t n_head_kv = 0;
    int64_t n_slots = 0;
    int64_t dst_cell[kWindowMaxT] = {};
    int64_t src_cell[kWindowMaxT] = {};
    int n_planes = 0;
    uint32_t plane_u16[4] = {};
    uint16_t* dev_planes[kMaxLayers][4] = {};
    uint16_t* host_planes[kMaxLayers][4] = {};
    const int32_t* page_table[kMaxLayers] = {};
};

void tree_compact_rows(const TreeRowsCompactArgs& args, void* stream);
void tree_compact_kv_layers(const TreeKvCompactArgs& args, void* stream);

}  // namespace strata::kernels
