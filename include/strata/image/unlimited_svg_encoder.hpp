// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/unlimited_svg_encoder.hpp - Stage 1 DeepEncoder for Unlimited-SVG:
//   SAM ViT-B (12 blocks: 8 windowed 14x14 + 4 global 128x128 with decomposed 2D relative position bias + neck/4x
//   downsample) -> CLIP-L (24 layers via shared ImageVitRunner with QuickGELU) -> linear projector [CLIP, SAM] ->
//   2D image_newline / view_seperator tags ([1057, 1280] FP32 visual embeddings).
//
// Weights are loaded sequentially per sub-stage from model-00001-of-000001.safetensors and all GPU buffers are freed
// immediately on completion so Stage 2 (PlainModel) starts with 0.0 MiB held by Stage 1.
#pragma once

#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

/// Optional intermediate L2 norms for parity verification against Phase 0 golden.
struct UnlimitedSvgEncoderStats {
    double sam_l2 = 0.0;
    double clip_l2 = 0.0;
    double proj_l2 = 0.0;
    double vis_l2 = 0.0;
    double sam_s = 0.0;
    double clip_s = 0.0;
    double proj_s = 0.0;
};

class UnlimitedSvgEncoder {
public:
    static constexpr int64_t kImageSize = 2048;
    static constexpr int64_t kVisTokens = 1057;   ///< 32 * (32 + 1) + 1
    static constexpr int64_t kEmbedDim = 1280;

    UnlimitedSvgEncoder() = default;
    ~UnlimitedSvgEncoder() = default;
    UnlimitedSvgEncoder(const UnlimitedSvgEncoder&) = delete;
    UnlimitedSvgEncoder& operator=(const UnlimitedSvgEncoder&) = delete;

    /// Validate that `model_dir` contains `model-00001-of-000001.safetensors` with the expected DeepEncoder tensors.
    /// Allocates no GPU memory.
    bool open(const std::string& model_dir, std::string& err);

    /// Run Stage 1 DeepEncoder on `img_rgba` and write `[1057, 1280]` FP32 embeddings to `out_embeds`.
    /// All GPU memory allocated during encoding is released before returning.
    bool encode(const QiRef& img_rgba, std::vector<float>& out_embeds, double& encode_s, std::string& err,
                void* stream = nullptr, UnlimitedSvgEncoderStats* stats = nullptr) const;

    /// Estimated peak GPU memory required by Stage 1 (SAM / CLIP sequential load + scratch).
    static uint64_t need_bytes();

private:
    std::string st_path_;
};

}  // namespace strata::image
