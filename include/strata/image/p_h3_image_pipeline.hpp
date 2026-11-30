// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_pipeline.hpp - P-H3-Image 4-stage sequential pipeline:
//   Stage 1: Dedicated Qwen3.5-9B prompt upsampler (PH3ImageUpsampler -> PlainModel destroyed, 0 VRAM retained)
//   Stage 2: Text encoder + connector (PH3ImageTextEncoder) + Edit-only VAE CNN encoder (dropped before Stage 3)
//   Stage 3: Pruned 20.15B 50-layer DiT 8-step Euler (official ManualSigmas, CFG=1.0, MiniMaxH3SigmaShift 1.0/1.0,
//            audio 4 rows parallel & discarded before decode, Edit max 8 refs, LayerStream dynamic budget)
//   Stage 4: Tiled 36-layer ViT VAE decoder (256x256 px, overlap 64 px, < 110 MiB activations)
#pragma once

#include "strata/image/p_h3_image_dit.hpp"
#include "strata/image/p_h3_image_text.hpp"
#include "strata/image/p_h3_image_upsampler.hpp"
#include "strata/image/p_h3_image_vae.hpp"
#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

/// Official 8-step Euler ManualSigmas for P-H3-Image (`p-image-oss_{text_to_image,edit}.json`).
std::vector<float> p_h3_image_default_sigmas();

class PH3ImagePipeline : public ImagePipeline {
public:
    static constexpr int64_t kDefaultSize = 2912;   // 8 MP default (2912x2912)
    static constexpr int64_t kMaxRefs = 8;

    PH3ImagePipeline() = default;
    ~PH3ImagePipeline() override;

    bool takes_loras() const override { return true; }

    /// Open checkpoint headers (no large GPU buffers allocated until generate()).
    bool open(const std::string& dit, const std::string& vae, const std::string& text, std::string& err,
              const std::string& upsampler = "", const std::string& upsampler_vision = "");

    void set_budget(uint64_t bytes) override;
    void release(bool all = false) override;
    uint64_t held() const override;

    QiNeed need(int64_t n_text, int64_t width, int64_t height,
                const std::vector<std::pair<int64_t, int64_t>>& refs = {}, bool mask = false,
                int64_t n_neg = 0, const std::vector<LoraUse>& loras = {}) override;

    std::vector<uint8_t> generate(const QiRequest& r, QiTimes* times = nullptr, QiPlan* plan = nullptr,
                                  const std::function<bool(int, int)>& step = {},
                                  const std::function<void(const char*)>& stage = {}) override;

    /// Run Stage 1 dedicated prompt upsampler (releases all upsampler VRAM before returning).
    bool upsample(const std::vector<int32_t>& prompt_ids, const std::vector<QiRef>& refs, int max_new_tokens,
                  std::vector<int32_t>& out_ids, std::string& err, double* elapsed_s = nullptr);

    const std::string& upsampler_path() const { return upsampler_path_; }
    const std::string& upsampler_vision_path() const { return upsampler_vision_path_; }

private:
    void release_impl(bool all);
    bool ensure_dit(std::string& err);
    bool ensure_vae(std::string& err);
    bool ensure_text(std::string& err);
    static std::string refs_signature(const std::vector<QiRef>& refs, int64_t area);

    void* s_ = nullptr;
    std::string dit_path_, vae_path_, text_path_;
    std::string upsampler_path_, upsampler_vision_path_;

    std::unique_ptr<PH3ImageDit> dit_, dit_size_;
    std::unique_ptr<PH3ImageVae> vae_, vae_size_;
    std::unique_ptr<PH3ImageTextEncoder> text_, text_size_;

    // Host cache for Stage 2 outputs (zero VRAM)
    std::vector<int32_t> cached_ids_;
    std::string cached_refs_sig_;
    PH3ImageTextOutput cached_text_;
    std::vector<PH3ImageRefLatent> cached_ref_latents_;

    // Host cache for refined text (invalidated when prompt or LoRA changes)
    std::string cached_refined_lora_;
    std::vector<float> cached_refined_;
};

}  // namespace strata::image
