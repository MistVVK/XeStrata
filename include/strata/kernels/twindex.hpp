// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/kernels/twindex.hpp - hardware-independent SYCL kernels for Twindex
// (arXiv:2611.25078) compressed coarse-to-fine QSA index scanning, exact top-k rescore over
// host page-locked native keys with direct-mapped VRAM hot buffer, and online block compression.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int kTwindexIdxDim = 128;
inline constexpr int kTwindexProjDim = 64;
inline constexpr int kTwindexRotDim = 64;
inline constexpr int kTwindexRotPairs = 32;
inline constexpr int kTwindexHeads = 4;
inline constexpr int kTwindexHistBins = 512;
inline constexpr int kTwindexMaxWin = 520;

enum class TwindexFmt : int {
    Nvfp4 = 0,  ///< 4 groups of 16 E2M1 FP4 codes + 4 packed UE5M3 scales (36 B/block)
    Fp16 = 1,   ///< 64 IEEE FP16 codes (128 B/block)
    Bf16 = 2,   ///< 64 BF16 codes (128 B/block)
};

/// Precomputed per-pair inverse frequencies and magnitude scale matching rope_scaling.hpp.
/// Trivially copyable and constant across decode steps, so graph-capturable.
struct TwindexRopeArgs {
    float inv_freq[kTwindexRotPairs] = {};
    float inv_cyc_hi[kTwindexRotPairs] = {};  ///< inv_freq / (2*pi) high float32 part for fast exact range reduction
    float inv_cyc_lo[kTwindexRotPairs] = {};  ///< inv_freq / (2*pi) low float32 residual
    float mscale = 1.0f;
    int32_t pos_base = 0;
    bool bf16_table = false;
};

/// Builds TwindexRopeArgs matching native_qsa_indexer.cpp and tools/twindex_fit.py.
TwindexRopeArgs twindex_make_rope_args(const RopeScaling& rs, int n_rot, bool bf16_table, int32_t pos_base = 0);

/// Device/USM pointers for one QSA layer's Twindex state.
struct TwindexLayerBufs {
    const float* mu = nullptr;           ///< [128] device FP32 pre-RoPE shared mean
    const float* proj_a = nullptr;       ///< [64, 128] device FP32 row-major encoder A
    const float* proj_bt = nullptr;      ///< [64, 128] device FP32 row-major query decoder B^T
    const float* host_pooled = nullptr;  ///< [max_blocks, 128] host USM (or device) FP32 exact pooled keys
    void* codes = nullptr;               ///< compressed VRAM codes
    uint32_t* scales = nullptr;          ///< [max_blocks] packed 4xUE5M3 scales (Nvfp4 only; null for Fp16/Bf16)
    float* hot_keys = nullptr;           ///< [hot_cap, 128] VRAM direct-mapped hot cache (null if hot_cap == 0)
    int32_t* hot_tags = nullptr;         ///< [hot_cap] VRAM block-ID tags (-1 = empty)
    int32_t* hot_claim = nullptr;        ///< [hot_cap] VRAM race-free update claims (-1 = unclaimed)
    int64_t max_blocks = 0;
    int64_t hot_cap = 0;                 ///< 0 or power-of-two
    TwindexFmt fmt = TwindexFmt::Nvfp4;
};

/// Shared per-engine device scratch reused sequentially across QSA layers.
struct TwindexScratch {
    float* q_tilde = nullptr;        ///< [max_nq, 4, 64]
    float* alpha = nullptr;          ///< [max_nq, 4, 32]
    float* beta = nullptr;           ///< [max_nq, 4, 32]
    float* s_nope = nullptr;         ///< [max_nq, 4]
    uint16_t* coarse_key16 = nullptr;///< [max_nq, max_blocks] 9-bit coarse histogram bin [0..511] per block
    int32_t* hist = nullptr;         ///< [max_nq, 512]
    int32_t* sel_ctrl = nullptr;     ///< [max_nq, 8] {thr, gt_count, eq_budget, gt_cur, eq_cur, n_cands, mode, pad}
    int32_t* cand_ids = nullptr;     ///< [max_nq, cand_m + 1]
    float* cand_scores = nullptr;    ///< [max_nq, cand_m + 1]
    int64_t max_nq = 0;
    int64_t max_blocks = 0;
    int64_t cand_m = 0;
};

/// Bytes needed for one layer's compressed codes / scales and for shared scratch.
uint64_t twindex_codes_bytes(int64_t max_blocks, TwindexFmt fmt);
uint64_t twindex_scales_bytes(int64_t max_blocks, TwindexFmt fmt);
uint64_t twindex_scratch_bytes(int64_t max_nq, int64_t max_blocks, int64_t cand_m);
uint64_t twindex_scratch_init(int64_t max_nq, int64_t max_blocks, int64_t cand_m, void* base, TwindexScratch& sc);

/// Clears hot_tags and hot_claim to -1 on stream.
void twindex_reset_hot(const TwindexLayerBufs& layer, void* stream);

/// Compresses completed blocks [b0, b0 + count) from layer.host_pooled into compressed VRAM codes/scales,
/// and populates the hot buffer with the trailing min(count, hot_cap) blocks. Host-side bounds (prefill/restore).
void twindex_compress_range(const TwindexLayerBufs& layer, int64_t b0, int64_t count, const TwindexRopeArgs& rope,
                            void* stream);

/// Graph-capturable decode/commit hook: inspects n_steps device positions at pos_dev[j * pos_stride] and compresses
/// every completed block bl = pos / 4 where pos >= 3 && (pos % 4) == 3 && pos < max_cells, updating hot_keys/hot_tags.
void twindex_compress_steps(const TwindexLayerBufs& layer, const int32_t* pos_dev, int pos_stride, int n_steps,
                            int64_t max_cells, const TwindexRopeArgs& rope, void* stream);

/// Multi-layer batch form of twindex_compress_steps (e.g. Verifier::commit): one launch for up to kMax QSA layers.
struct TwindexCompressLayers {
    static constexpr int kMax = 16;
    TwindexLayerBufs layers[kMax] = {};
    int n = 0;
};

void twindex_compress_steps_layers(const TwindexCompressLayers& batch, const int32_t* pos_dev, int pos_stride,
                                   int n_steps, int64_t max_cells, const TwindexRopeArgs& rope, void* stream);

/// End-to-end Twindex coarse-to-fine selection replacing qsa_block_scores + qsa_block_topk[_with_current].
///   with_current == false: exact qsa_block_topk semantics (steps_dev is read-only; tail block gets dead + 1e9).
///   with_current == true : exact qsa_block_topk_with_current semantics (unions current block and updates kStepWidth).
///   active_blocks > 0    : prefill hint bounding coarse grid width (must be 0 inside captured graphs).
void twindex_select(const TwindexLayerBufs& layer, const float* dead, const float* q_idx, int32_t* steps_dev,
                    int64_t nq, int64_t cap, int64_t cand_m, bool with_current, const QsaShapes& s,
                    const TwindexRopeArgs& rope, const TwindexScratch& sc, int32_t* out_ids, void* stream,
                    int64_t active_blocks = 0);

/// Read-only steps overload for with_current == false callers.
void twindex_select_const_steps(const TwindexLayerBufs& layer, const float* dead, const float* q_idx,
                                const int32_t* steps_dev, int64_t nq, int64_t cap, int64_t cand_m, const QsaShapes& s,
                                const TwindexRopeArgs& rope, const TwindexScratch& sc, int32_t* out_ids, void* stream,
                                int64_t active_blocks = 0);

}  // namespace strata::kernels
