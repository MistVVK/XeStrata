// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/hunyuanimage3_vision.hpp - HunyuanImage 3.0's reading of a reference image: SigLIP2 (the
// model's `vision_model`, so400m, patch 16, naflex) and the `vision_aligner` that puts its features into the
// decoder's width, on the GPU.
//
// The 27-layer ViT encoder runs through the shared ImageVitRunner (image_vit.hpp); this class owns the SigLIP2
// patch/positional embeddings, weights, and the model-specific `vision_aligner`.
#pragma once

#include "strata/image/image_vit.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

class HunyuanImage3Vision {
public:
    HunyuanImage3Vision();
    ~HunyuanImage3Vision();
    HunyuanImage3Vision(const HunyuanImage3Vision&) = delete;
    HunyuanImage3Vision& operator=(const HunyuanImage3Vision&) = delete;

    /// `vision`: a safetensors file with the model's `vision_model.*` tensors (its bf16 shard, or a file of those
    /// tensors alone); `dit`: the quantized file, for `vision_aligner.*`.  `dry`: the sizes only, nothing on the GPU.
    bool open(const std::string& vision, const std::string& dit, void* stream, std::string& err, bool dry = false);

    int64_t patch() const { return kPatch; }
    int64_t max_patches() const { return kMaxPatches; }
    /// The aligner's output width (the decoder's hidden, 4096).
    int64_t out_width() const { return out_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    /// What the part holds on the GPU now: the weights and, after a run, its buffers.
    uint64_t held() const { return weight_bytes_ + held_bytes_ + vit_.held_bytes(); }
    /// The buffers a run takes (device), for the plan.
    uint64_t scratch_bytes() const;
    void drop_scratch();

    /// The 1024 rows of a reference whose patches (hunyuanimage3_vit_patches: [max_patches][768], the real `ph` x
    /// `pw` first, zeros after) are `patches`: `rows` the host buffer of max_patches * out_width() floats.  False
    /// with `err`.
    bool rows(const float* patches, int64_t ph, int64_t pw, float* rows, std::string& err);

    /// The last run's post-LayerNorm features ([max_patches][hidden], host FP32), for the probe's stage check
    /// against the golden's `cond_vit_hidden`.
    const std::vector<float>& last_hidden() const { return last_hidden_; }

private:
    ImageVitLinear lin(class SafeTensors& st, const std::string& name, std::string& err);
    ImageVitNorm norm(class SafeTensors& st, const std::string& name, std::string& err);
    const float* vec(class SafeTensors& st, const std::string& name, std::string& err);
    uint64_t adapter_scratch_bytes() const;
    void grow();

    void* s_ = nullptr;
    prefill::Gemm gemm_;
    ImageVitRunner vit_;
    std::vector<void*> weights_, scratch_;
    uint64_t weight_bytes_ = 0, held_bytes_ = 0;
    bool dry_ = false;
    int64_t hidden_ = 0, inter_ = 0, out_ = 0, n_layers_ = 0;
    ImageVitLinear patch_;
    std::vector<float> pos_;   // the 16 x 16 positional grid, host FP32 [256][hidden]
    int64_t pos_side_ = 0;
    std::vector<ImageVitBlock> layers_;
    ImageVitNorm post_;
    ImageVitLinear al0_, al2_;
    // adapter-side scratch (transformer scratch belongs to vit_)
    uint16_t *patches16_ = nullptr, *a16_ = nullptr, *al16_ = nullptr;
    float *x32_ = nullptr, *al32_ = nullptr, *out32_ = nullptr, *pos32_ = nullptr;
    int64_t pos_ph_ = 0, pos_pw_ = 0;   // the grid pos32_ holds
    std::vector<float> last_hidden_;

    static constexpr int64_t kPatch = 16, kMaxPatches = 1024;   // the model's vit_processor (config.json)
    static constexpr int64_t kHeads = 16;                       // its vit.num_attention_heads
    static constexpr int64_t kHeadPad = 128;                    // the shared attention's max head_dim
    static constexpr float kEps = 1e-6f;                        // its layer_norm_eps
};

}  // namespace strata::image
