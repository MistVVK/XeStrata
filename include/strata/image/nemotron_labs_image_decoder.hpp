// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/nemotron_labs_image_decoder.hpp - clean-room GPU decoder for the L24SQ visual tokenizer used by
// Nemotron-Labs-Image-30B-A3B.
//
// Reads only the decoder weights (48.1% of model.safetensors; skips encoder.*, quant_embed.* and
// decoder.distill_mlp.*).  Each visual code index in [0, codebook_size) looks up its 24-d codebook row, applies L2
// normalization, projects 24 -> 1024 via post_quant_embed, runs 24 RMSNorm + 2D split-NeoX RoPE + SwiGLU ViT blocks
// through the shared ImageVitRunner, and projects RMSNorm -> Linear+tanh(1024 -> 3072) -> Linear(3072 -> 768) ->
// channel-first (3, 16, 16) patch unpack into RGBA8.
#pragma once

#include "strata/image/image_vit.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

class SafeTensors;

class NemotronLabsImageDecoder {
public:
    static constexpr int64_t kPatch = 16;
    static constexpr int64_t kHeads = 16;
    static constexpr float kEps = 1e-6f;
    static constexpr double kRopeTheta = 10000.0;

    NemotronLabsImageDecoder();
    ~NemotronLabsImageDecoder();
    NemotronLabsImageDecoder(const NemotronLabsImageDecoder&) = delete;
    NemotronLabsImageDecoder& operator=(const NemotronLabsImageDecoder&) = delete;

    /// Validate and (when `dry` is false) upload the decoder weights from `model.safetensors`.
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false);

    /// Decode `gh * gw` visual code indices (`[0, codebook_size())`) into RGBA8 `[gh * 16][gw * 16][4]`.
    bool decode_codes(const int32_t* codes, int64_t gh, int64_t gw, std::vector<uint8_t>& rgba, std::string& err);

    /// Release sequence scratch buffers while keeping weights resident.
    void drop_scratch();

    /// Release all GPU weights, scratch buffers, and host codebook.
    void release();

    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t scratch_bytes(int64_t gh, int64_t gw) const;
    uint64_t held_bytes() const { return held_weights_ + held_scratch_ + vit_.held_bytes(); }

    int64_t codebook_size() const { return codebook_size_; }
    int64_t codebook_dim() const { return codebook_dim_; }
    int64_t hidden() const { return hidden_; }
    int64_t num_blocks() const { return static_cast<int64_t>(blocks_.size()); }
    bool is_open() const { return open_; }

private:
    const float* load_vec(SafeTensors& st, const std::string& name, std::string& err);
    ImageVitLinear load_lin16(SafeTensors& st, const std::string& name, bool with_bias, std::string& err);
    void ensure_scratch(int64_t T);

    void* s_ = nullptr;
    bool dry_ = false;
    bool open_ = false;

    int64_t codebook_size_ = 0;
    int64_t codebook_dim_ = 0;
    int64_t hidden_ = 0;
    int64_t inter_ = 0;
    int64_t head_dim_ = 0;
    int64_t ffn_dim_ = 0;
    int64_t out_dim_ = 0;

    uint64_t weight_bytes_ = 0;
    uint64_t held_weights_ = 0;
    uint64_t held_scratch_ = 0;
    int64_t cap_T_ = 0;
    int64_t rope_gh_ = 0;
    int64_t rope_gw_ = 0;

    std::vector<float> codebook_;      // host [codebook_size_, codebook_dim_] F32
    std::vector<void*> weights_;
    std::vector<void*> scratch_;

    const float* post_quant_w_ = nullptr;   // [hidden_, codebook_dim_] F32
    const float* post_quant_b_ = nullptr;   // [hidden_] F32
    std::vector<ImageVitBlock> blocks_;
    ImageVitNorm final_norm_;
    ImageVitLinear ffn0_;
    ImageVitLinear conv_out_;

    prefill::Gemm gemm_;
    ImageVitRunner vit_;

    float* zq32_ = nullptr;       // [T, codebook_dim_]
    float* x32_ = nullptr;        // [T, hidden_]
    uint16_t* a16_ = nullptr;     // [T, hidden_]
    float* ffn32_ = nullptr;      // [T, ffn_dim_]
    uint16_t* ffn16_ = nullptr;   // [T, ffn_dim_]
    float* out32_ = nullptr;      // [T, out_dim_]
    uint8_t* rgba_dev_ = nullptr; // [T * 256 * 4]
    float* cos_ = nullptr;        // [T, head_dim_ / 2]
    float* sin_ = nullptr;        // [T, head_dim_ / 2]
};

}  // namespace strata::image
