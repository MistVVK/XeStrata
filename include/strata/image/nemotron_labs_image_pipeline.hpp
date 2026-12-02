// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/nemotron_labs_image_pipeline.hpp - clean-room two-stage image pipeline for
// Nemotron-Labs-Image-30B-A3B:
//
//   Stage 1: PlainModel (nemotron_h_moe / nemotron_h, stateless max_t=1, FP16 KV) autoregressively generates
//            <|img_start|> height=H width=W (<|vis_row|> <vis_code>*gw)*gh <|img_end|>
//   Handoff: PlainModel is completely destroyed and stream-synchronized so 100% of Stage 1 VRAM is released.
//   Stage 2: NemotronLabsImageDecoder (L24SQ 24-layer ViT decoder via shared ImageVitRunner) decodes the [gh * gw]
//            visual codes into RGBA8 pixels.
#pragma once

#include "strata/image/nemotron_labs_image_decoder.hpp"
#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

/// True when `path` is a GGUF file whose `general.architecture` is `nemotron_h_moe` or `nemotron_h`.
bool nemotron_labs_image_is_dit(const std::string& path);

class NemotronLabsImagePipeline : public ImagePipeline {
public:
    NemotronLabsImagePipeline() = default;
    ~NemotronLabsImagePipeline() override;

    bool open(const std::string& dit, const std::string& vae, std::string& err);

    void set_budget(uint64_t bytes) override;
    void release(bool all = false) override;
    uint64_t held() const override;
    QiNeed need(int64_t n_text, int64_t width, int64_t height,
                const std::vector<std::pair<int64_t, int64_t>>& refs = {}, bool mask = false, int64_t n_neg = 0,
                const std::vector<LoraUse>& loras = {}) override;
    const char* no_loras_message() const override {
        return "image engine: Nemotron-Labs-Image-30B-A3B takes no adapters";
    }
    bool warm_up_request(QiRequest& r) const override;

    std::vector<uint8_t> generate(const QiRequest& r, QiTimes* times = nullptr, QiPlan* plan = nullptr,
                                  const std::function<bool(int, int)>& step = {},
                                  const std::function<void(const char*)>& stage = {}) override;

private:
    bool parse_tokens(const std::vector<int32_t>& gen, int64_t& gh, int64_t& gw, std::vector<int32_t>& codes,
                      std::string& header_text, std::string& err) const;

    void* s_ = nullptr;
    std::string dit_path_;
    std::string vae_path_;

    // Special token IDs resolved from the GGUF vocabulary.
    int32_t tok_img_start_ = 131072;
    int32_t tok_img_end_ = 131073;
    int32_t tok_vis_row_ = 131074;
    int32_t tok_vis0_ = 131075;
    int32_t tok_im_end_ = 11;
    int64_t codebook_size_ = 196560;

    // Text vocabulary prefix [0..tok_img_start_) for decoding the ASCII `height=H width=W` header.
    std::vector<std::string> text_vocab_;

    // VRAM estimates derived from GGUF + safetensors headers (no GPU memory held at open).
    uint64_t stage1_dense_bytes_ = 0;
    uint64_t stage1_state_bytes_ = 0;
    uint64_t stage1_experts_bytes_ = 0;
    uint64_t stage1_min_expert_bytes_ = 0;

    std::unique_ptr<NemotronLabsImageDecoder> decoder_size_;
    std::unique_ptr<NemotronLabsImageDecoder> decoder_;
};

}  // namespace strata::image
