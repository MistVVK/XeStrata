// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_text.hpp - P-H3-Image text encoder + connector: reads the official
// `p-image-oss_text_encoder_w4a8.safetensors` (or BF16) checkpoint directly via the shared ComfyQuantFile, runs the
// optional 24-layer Qwen3-VL vision encoder (`model.visual.*` on ImageVitRunner, with DeepStack `[5, 11, 17]`) for
// edits, streams the 36-layer distilled Qwen3-VL-4B LM layer by layer (shared comfy_w4a8_dequant_i8 -> w8a8, with
// dequant16 FP16 fallback, flash_attn causal GQA, qk_norm_rope interleaved M-RoPE), projects the 5 captured layers
// `[13, 19, 25, 31, 36]` through the FP32 `text_connector` (replacing row 0 with `sink_embedding`), and releases all
// VRAM before returning.
#pragma once

#include "strata/image/comfy_quant_file.hpp"
#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

/// Output of P-H3-Image text + vision conditioning.
struct PH3ImageTextOutput {
    std::vector<float> states;    ///< [rows][5120] FP32 after text_connector (row 0 = sink_embedding)
    std::vector<int32_t> tags;    ///< [rows]: 0 for vision blocks (incl. <|vision_start|>/<|vision_end|>), 1 for text
    int64_t rows = 0;
};

/// Aspect-preserving downscale within `max_pixels`, rounded to multiples of `grid` (32 for P-H3-Image).
std::pair<int64_t, int64_t> p_h3_image_size_within_area(int64_t width, int64_t height, int64_t max_pixels,
                                                        int64_t grid = 32);

/// Qwen3-VL `smart_resize` (factor=32, min_pixels=3136, max_pixels=12845056).
std::pair<int64_t, int64_t> p_h3_image_smart_resize(int64_t width, int64_t height, int64_t factor = 32,
                                                    int64_t min_pixels = 3136, int64_t max_pixels = 12845056);

class PH3ImageTextEncoder {
public:
    static constexpr int64_t kLayers = 36;
    static constexpr int64_t kHidden = 2560;
    static constexpr int64_t kHeads = 32;
    static constexpr int64_t kKvHeads = 8;
    static constexpr int64_t kHeadDim = 128;
    static constexpr int64_t kInter = 9728;
    static constexpr int64_t kConnectorIn = 12800;
    static constexpr int64_t kConnectorOut = 5120;
    static constexpr int64_t kVisLayers = 24;
    static constexpr int64_t kVisHidden = 1024;
    static constexpr int64_t kVisHeads = 16;
    static constexpr int64_t kVisHeadDim = 64;
    static constexpr int64_t kVisInter = 4096;
    static constexpr int64_t kVisPatch = 16;
    static constexpr int64_t kVisMerge = 2;
    static constexpr int64_t kVisGrid = 48;
    static constexpr int32_t kVisionStartId = 151652;
    static constexpr int32_t kVisionEndId = 151653;
    static constexpr int32_t kImagePadId = 151655;
    static constexpr int32_t kEosId = 151643;
    static constexpr int64_t kVisionPixels = 1000000;

    PH3ImageTextEncoder() = default;
    ~PH3ImageTextEncoder() = default;
    PH3ImageTextEncoder(const PH3ImageTextEncoder&) = delete;
    PH3ImageTextEncoder& operator=(const PH3ImageTextEncoder&) = delete;

    /// Open and validate the safetensors checkpoint (no persistent VRAM allocated).
    bool open(const std::string& path, void* stream, std::string& err, bool dry = false);
    void close();
    bool is_open() const { return open_; }
    bool has_vision() const { return has_vision_; }

    /// Peak transient VRAM required during `encode()` for `T` LM tokens and (optional) edit image patches.
    uint64_t peak_bytes(int64_t T, int64_t max_pic_patches = 0) const;

    /// Encode Qwen3-VL-4B prompt `ids` and optional edit reference pictures `refs` -> `out` (`[T][5120]` + tags).
    /// All device buffers are allocated per stage (vision -> LM -> connector) and freed before returning.
    bool encode(const std::vector<int32_t>& ids, const std::vector<QiRef>& refs, PH3ImageTextOutput& out,
                std::string& err);

private:
    struct VisionPic {
        int64_t grid_h = 0, grid_w = 0;   ///< merged token grid (H / 32, W / 32)
        std::vector<float> main;          ///< [grid_h * grid_w][2560]
        std::vector<float> deep[3];       ///< DeepStack blocks [5, 11, 17], each [grid_h * grid_w][2560]
    };

    bool encode_vision_pics(const std::vector<QiRef>& refs, std::vector<VisionPic>& out, std::string& err);
    bool run_lm(const std::vector<int32_t>& ids, const std::vector<VisionPic>& pics,
                const std::vector<int64_t>& pic_starts, std::vector<float> captured[5], std::string& err);
    bool run_connector(const std::vector<float> captured[5], int64_t T, std::vector<float>& out, std::string& err);

    std::unique_ptr<ComfyQuantFile> file_;
    void* s_ = nullptr;
    bool open_ = false;
    bool dry_ = false;
    bool has_vision_ = false;
    int64_t vocab_size_ = 0;
};

}  // namespace strata::image
