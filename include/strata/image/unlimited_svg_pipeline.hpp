// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/unlimited_svg_pipeline.hpp - two-stage sequential image-to-SVG pipeline for
// baidu/Unlimited-SVG:
//   Stage 1: UnlimitedSvgEncoder (SAM ViT-B + CLIP-L via ImageVitRunner + Projector + 2D tags) -> [1057, 1280] FP32
//            visual embeddings, then 100% Stage 1 VRAM release (0.0 MiB).
//   Stage 2: PlainModel (ModelArch::DeepseekV2 non-MLA BF16 safetensors, max_t=1) with set_embeddings() ->
//            autoregressive token IDs until EOS (1) or max_tokens, then 100% Stage 2 VRAM release (0.0 MiB).
#pragma once

#include "strata/image/pipeline.hpp"
#include "strata/image/unlimited_svg_encoder.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::image {

struct UnlimitedSvgRequest {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    int max_tokens = 30000;
    uint64_t seed = 0;
    uint64_t budget_bytes = 0;   ///< 0: use free VRAM
};

struct UnlimitedSvgTimes {
    double encode_s = 0.0;
    double load_s = 0.0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    bool ended_with_eos = false;
    uint64_t stage1_after_bytes = 0;   ///< gpu::device_held() right after Stage 1 release
    uint64_t stage2_after_bytes = 0;   ///< gpu::device_held() right after Stage 2 release
    UnlimitedSvgEncoderStats enc_stats;
};

struct UnlimitedSvgNeed {
    uint64_t least = 0;
    uint64_t full = 0;
};

class UnlimitedSvgPipeline {
public:
    static constexpr int32_t kBosTokenId = 0;
    static constexpr int32_t kEosTokenId = 1;
    static constexpr int32_t kImageTokenId = 128815;
    static constexpr int32_t kSvgPromptTok0 = 125430;   ///< " SVG"
    static constexpr int32_t kSvgPromptTok1 = 28;       ///< ":"
    static constexpr int64_t kPromptTokens = 1060;      ///< 1 + 1057 + 2
    static constexpr int64_t kMaxContext = 32768;

    /// Estimate least and full VRAM bytes needed for `max_tokens`.
    static UnlimitedSvgNeed need_bytes(int max_tokens);

    /// Execute Stage 1 + Stage 2 on `img_rgba`.  Returns false on error (or sets `cancelled = true` if stopped).
    /// Optional `prefill_logits_out` (if non-null) receives the 129,280 prefill logits for probe verification.
    /// Optional `vis_embeds_out` (if non-null) receives the [1057, 1280] Stage 1 visual embeddings.
    static bool run(const std::string& model_dir, const QiRef& img_rgba, const UnlimitedSvgRequest& req,
                    std::vector<int32_t>& out_token_ids, UnlimitedSvgTimes& times, std::string& err,
                    const std::function<void(const char*)>& stage_cb = {},
                    const std::function<bool(int, int)>& step_cb = {},
                    const std::atomic<bool>* cancel_flag = nullptr,
                    bool* cancelled = nullptr,
                    std::vector<float>* prefill_logits_out = nullptr,
                    std::vector<float>* vis_embeds_out = nullptr);
};

}  // namespace strata::image
