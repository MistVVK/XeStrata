// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_train.hpp - P-H3-Image DiT block forward and backward for LoRA training
// (src/image/p_h3_image_train_block.cpp): single-stream packed transformer (D=7168 != C=5376, heads=56, hd=128,
// n_rot=96 partial NeoX RoPE, SwiGLU F=14336, modality-tagged AdaLN `mod[mod_idx[t]]`), with `recompute_mlp` (bands
// of 1024 rows recomputed in backward instead of storing R*2*F on tape), QKV row banding (band=1024), on-demand
// single-matrix dgrad, `w4a8`/`int8_convrot`/`bf16` base weights, and live frozen assistant LoRA forward/backward.
#pragma once

#include "strata/image/train_ops.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::image {

/// The block's four linear products: qkv_proj [3*D, C], out_proj [C, D], mlp.fc1 [2*F, C] ([gate | up]),
/// mlp.fc2 [C, F].
enum PH3ImageTrainProduct : int { kPH3Qkv = 0, kPH3O, kPH3Fc1, kPH3Fc2, kPH3Products };

struct PH3ImageBlockRun {
    int64_t C = 0;         ///< residual width (5376)
    int64_t D = 0;         ///< attention width (heads * hd: 7168 for DiT blocks, 5376 for token_refiner)
    int64_t heads = 0;     ///< attention heads (56 for DiT, 42 for token_refiner)
    int64_t hd = 0;        ///< head dim (128)
    int64_t n_rot = 0;     ///< rotated channels per head (96 for DiT, 0 for token_refiner)
    int64_t F = 0;         ///< MLP intermediate width (14336)
    int64_t rows = 0;      ///< total sequence rows R
    float eps = 1e-5f;     ///< RMSNorm epsilon
    const float* x = nullptr;                     ///< [rows][C] FP32 input
    const float* cos = nullptr;                   ///< [rows][hd / 2] (null when n_rot == 0)
    const float* sin = nullptr;                   ///< [rows][hd / 2] (null when n_rot == 0)
    const float* mod = nullptr;                   ///< [M][6][C]: shift1, scale1, gate1, shift2, scale2, gate2 (null: unmodulated refiner)
    const int32_t* mod_idx = nullptr;             ///< [rows] index into mod (0..M-1; null when mod == nullptr)
    const float *n1 = nullptr, *n2 = nullptr;     ///< [C] pre-attn and pre-MLP RMSNorm weights (may be null -> unit 1.0)
    const float *nq = nullptr, *nk = nullptr;     ///< [hd] QK RMSNorm weights
    train::Product p[kPH3Products];               ///< frozen base weights (+ optional p[i].assist frozen assistant LoRA)
    const train::Adapter* ad[kPH3Products] = {};  ///< trainable LoRA adapters (null: not adapted)
    float* out = nullptr;                         ///< [rows][C] FP32 output
    const float* dout = nullptr;                  ///< [rows][C] output gradient (null: forward only)
    float* dx = nullptr;                          ///< [rows][C] input gradient, added into (null: not computed)
    train::Arena* tape = nullptr;                 ///< optional tape arena for replay
    bool tape_replay = false;
    bool recompute_mlp = true;                    ///< recompute fc1 per MLP band in backward (saves R*2*F*4 tape bytes)
};

/// Execute one P-H3-Image DiT (or token_refiner) block forward, and backward when `run.dout != nullptr`.
void p_h3_image_block(const PH3ImageBlockRun& run, prefill::Gemm& gemm, void* stream, train::Arena* arena = nullptr);

/// Device tape bytes needed for one block with `run`'s geometry and adapters.
size_t p_h3_image_block_tape_bytes(const PH3ImageBlockRun& run, prefill::Gemm& gemm);

/// Print per-stage timing report when `XESTRATA_TRAIN_PROFILE=1`.
void p_h3_image_block_profile_report();

}  // namespace strata::image
