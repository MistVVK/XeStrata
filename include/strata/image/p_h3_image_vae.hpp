// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_vae.hpp - P-H3-Image VAE:
// 1) 36-layer ViT Decoder (dim=2048, heads=32, head_dim=64, n_rot=48, weightless QK RMSNorm, LayerScale,
//    4 register_tokens + 1 zero cls_token, proj_out [768, 2048] 16x16 PixelShuffle) built on shared
//    `ImageVitRunner` + `qi_sdpa_ex` + `qk_norm_rope`, with default 256x256 px spatial tiling (overlap 64 px,
//    261 tokens/tile, linear fade blend) keeping 8 MP activation memory under 110 MiB.
//    Supports `p-image-oss_vae_int8_convrot.safetensors` and `bf16` (with automatic FP16 fallback on non-W8A8 GPUs).
// 2) Edit-only 3D Causal CNN Encoder reduced to 2D (`kt=2` slice for single still frame T=1, F32 688 MiB,
//    spatial tiling 256x256 px / overlap 64 px, posterior sample seed=42), loaded on demand during Edit Stage 2
//    and released before Stage 3 (DiT).
#pragma once

#include "strata/image/comfy_quant_file.hpp"
#include "strata/image/image_vit.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::image {

class PH3ImageVae {
public:
    static constexpr int64_t kLatCh = 24;
    static constexpr int64_t kVaeRatio = 16;
    static constexpr int64_t kDecDim = 2048;
    static constexpr int64_t kDecHeads = 32;
    static constexpr int64_t kDecHeadDim = 64;
    static constexpr int64_t kDecInter = 8192;
    static constexpr int64_t kDecRopeDim = 48;
    static constexpr int64_t kDecRegTokens = 4;
    static constexpr int64_t kDecLayers = 36;
    static constexpr int64_t kTileSize = 256;          // pixels (16x16 latent = 256 + 5 = 261 tokens)
    static constexpr int64_t kTileOverlapMin = 64;     // pixels (4 latent cells)
    static constexpr float kFramePos = -6.0f / 7.0f;   // 2 * (0.5 / 7) - 1

    PH3ImageVae() = default;
    ~PH3ImageVae();
    PH3ImageVae(const PH3ImageVae&) = delete;
    PH3ImageVae& operator=(const PH3ImageVae&) = delete;

    /// Open VAE safetensors (`p-image-oss_vae_int8_convrot.safetensors` or `bf16`).
    /// Does not upload encoder or decoder weights until `decode` / `encode` is called.
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false);
    void close();

    /// Release all GPU memory held by decoder and/or encoder.
    void drop_decoder();
    void drop_encoder();
    void drop_all() {
        drop_decoder();
        drop_encoder();
    }

    uint64_t decoder_bytes() const { return dec_weight_bytes_; }
    uint64_t decoder_stream_bytes() const { return dec_stream_weight_bytes_; }
    bool decoder_loaded() const { return dec_loaded_; }
    uint64_t encoder_bytes() const { return enc_weight_bytes_; }
    uint64_t held_bytes() const { return dec_held_bytes_ + enc_held_bytes_ + vit_.held_bytes(); }

    /// Decode normalized latent `[24][lat_h][lat_w]` -> RGBA8 `[lat_h*16][lat_w*16][4]` (default tiled 256 px).
    /// When `stream_weights` is true and W8A8 int8 weights are active (and not already resident), streams the 36
    /// transformer blocks through two device slots overlapped with compute on a dedicated copy stream.
    void decode(const float* latent, int64_t lat_h, int64_t lat_w, std::vector<uint8_t>& out_rgba,
                bool tiled = true, bool stream_weights = false);

    /// Encode RGBA8 `[height][width][4]` (multiples of 16) -> normalized latent `[24][height/16][width/16]`
    /// using the 3D Causal CNN Encoder (reduced to `kt=2` 2D slices for T=1) + posterior sample (`seed = 42`
    /// when `sample_posterior = true`; posterior mean when false).  If `out_logvar != nullptr`, also returns
    /// `[24][lat_h][lat_w]` logvar (before normalization) for training cache export.
    void encode(const uint8_t* rgba, int64_t width, int64_t height, std::vector<float>& out_latent,
                bool sample_posterior = true, std::vector<float>* out_logvar = nullptr, bool tiled = true);

    const std::vector<float>& latents_mean() const { return latents_mean_; }
    const std::vector<float>& latents_std() const { return latents_std_; }

private:
    struct DecBatchScratch;
    struct DecStreamBuffers;
    struct EncScratch;
    struct DecLayerMeta {
        ComfyQuantMatrix qkv, o, fc1, fc2;
        size_t n1 = 0, n2 = 0, ls1 = 0, ls2 = 0;
        size_t qkv_b = 0, qkv_s = 0, o_b = 0, o_s = 0, fc1_b = 0, fc1_s = 0, fc2_b = 0, fc2_s = 0;
        size_t n_qkv = 0, n_o = 0, n_fc1 = 0, n_fc2 = 0, blk_bytes = 0;
    };
    bool ensure_dec_meta(std::string& err);
    bool load_decoder_common(std::string& err);
    bool load_decoder_stream(std::string& err);
    bool load_decoder(std::string& err);
    void pack_dec_block(int layer_idx, int8_t* dst, int nt) const;
    void decode_tile(const float* z_tile, int64_t th, int64_t tw, std::vector<float>& rgb_out);
    void decode_tiles_batch(const std::vector<const float*>& z_tiles, int64_t th, int64_t tw,
                            DecBatchScratch& sc, std::vector<std::vector<float>>& rgb_outs,
                            DecStreamBuffers* stream_bufs = nullptr);
    void ensure_tile_rope(int64_t th, int64_t tw);

    struct EncBlock {
        int64_t in_ch = 0, out_ch = 0;
        float *n1w = nullptr, *n1b = nullptr, *n2w = nullptr, *n2b = nullptr;
        float *c1w = nullptr, *c1b = nullptr, *c2w = nullptr, *c2b = nullptr;   // [out][in][3][3] (kt=2 slice)
        float *scw = nullptr, *scb = nullptr;                                    // [out][in] 1x1 shortcut if in!=out
    };
    struct EncDown {
        int64_t ch = 0;
        float *w = nullptr, *b = nullptr;                                        // [ch][ch][3][3] stride 2
    };
    bool load_encoder(std::string& err);
    void encode_tile(const float* rgb_chw, int64_t h, int64_t w, EncScratch& sc, std::vector<float>& moments_48);
    void encode_tiles_batch(const std::vector<const float*>& rgb_tiles, int64_t h, int64_t w, EncScratch& sc,
                            std::vector<std::vector<float>>& moments_out);

    std::unique_ptr<ComfyQuantFile> file_;
    void* s_ = nullptr;
    void* copy_s_ = nullptr;
    bool dry_ = false;
    bool dec_is_int8_ = false;
    bool use_w8_ = false;
    prefill::Gemm gemm_;
    bool gemm_ok_ = false;
    ImageVitRunner vit_;

    std::vector<float> latents_mean_, latents_std_;
    uint64_t dec_weight_bytes_ = 0, dec_stream_weight_bytes_ = 0, enc_weight_bytes_ = 0;

    // Cached host metadata for W8A8 int8 decoder blocks (persists across drop_decoder, cleared in close)
    bool dec_meta_ready_ = false;
    std::vector<DecLayerMeta> dec_meta_;
    std::vector<float> dec_small_host_;
    size_t dec_max_blk_w8_ = 0;

    // Decoder GPU state
    bool dec_small_loaded_ = false;
    bool dec_loaded_ = false;
    std::vector<void*> dec_allocs_;
    uint64_t dec_held_bytes_ = 0;
    std::vector<ImageVitBlock> dec_blocks_;
    float* dec_small_d_ = nullptr;
    int8_t* dec_stream_slots_[2] = {nullptr, nullptr};
    std::vector<float> post_quant_w_, post_quant_b_;       // [24*24], [24] F32 on host (tiny)
    uint16_t* x_emb_w16_ = nullptr;                        // [2048, 24] FP16
    float* x_emb_b_ = nullptr;                             // [2048] F32
    float* reg_tok_ = nullptr;                             // [4, 2048] F32
    float *norm_out_w_ = nullptr, *norm_out_b_ = nullptr;  // [2048] F32
    uint16_t* proj_out_w16_ = nullptr;                     // [768, 2048] FP16
    float* proj_out_b_ = nullptr;                          // [768] F32
    float* dec_ones_hd_ = nullptr;                         // [64] F32 ones for weightless QK RMSNorm
    float *rope_cos_ = nullptr, *rope_sin_ = nullptr;      // [T][32] F32
    int64_t rope_th_ = 0, rope_tw_ = 0;

    // Encoder GPU state (Edit only)
    bool enc_loaded_ = false;
    std::vector<void*> enc_allocs_;
    uint64_t enc_held_bytes_ = 0;
    float *conv_in_w_ = nullptr, *conv_in_b_ = nullptr;
    std::vector<EncBlock> enc_blocks_;                     // 6 levels * 2 = 12 blocks
    std::vector<EncDown> enc_downs_;                       // 4 downsamples (levels 0..3)
    float *enc_norm_out_w_ = nullptr, *enc_norm_out_b_ = nullptr;
    float *enc_conv_out_w_ = nullptr, *enc_conv_out_b_ = nullptr;
    float *quant_conv_w_ = nullptr, *quant_conv_b_ = nullptr;
};

}  // namespace strata::image
