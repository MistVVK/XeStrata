// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/p_h3_image_upsampler.hpp - P-H3-Image dedicated prompt upsampler (Mode C, Qwen3.5-9B): runs
// through unmodified `core::PlainModel` (`qwen35`), accepting either a GGUF checkpoint directly or the official
// `p-image-oss_prompt_upsampler_w4a8.safetensors` (unpacked + inverse Regular Hadamard 256 + GDN V-head tiled into a
// size+mtime-keyed Q4_0 GGUF cache under `<cache>/p-h3-image/`).  Destroys `PlainModel` and synchronizes the GPU
// before returning so 0 VRAM carries over into Stage 2.
#pragma once

#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

/// Qwen3.5 special token IDs used by the P-H3-Image prompt upsampler.
struct PH3ImageUpsamplerTokens {
    static constexpr int32_t kEot = 248044;          ///< <|endoftext|>
    static constexpr int32_t kImStart = 248045;      ///< <|im_start|>
    static constexpr int32_t kImEnd = 248046;        ///< <|im_end|>
    static constexpr int32_t kVisionStart = 248053;  ///< <|vision_start|>
    static constexpr int32_t kVisionEnd = 248054;    ///< <|vision_end|>
    static constexpr int32_t kImagePad = 248056;     ///< <|image_pad|>
    static constexpr int32_t kThinkStart = 248068;   ///< <think>
    static constexpr int32_t kThinkEnd = 248069;     ///< </think>
};

/// Resolve `model_path` to a GGUF runnable by `core::PlainModel`.  If `model_path` is a `.safetensors` checkpoint
/// (e.g. `p-image-oss_prompt_upsampler_w4a8.safetensors`), converts and caches it as a Q4_0 GGUF keyed by
/// `(file_size, mtime)` under `<cache_dir>/p-h3-image/` (or `$XESTRATA_CACHE_DIR/p-h3-image/`, else sibling `.cache/`).
bool p_h3_image_ensure_upsampler_gguf(const std::string& model_path, const std::string& cache_dir,
                                      std::string& out_gguf, std::string& err);

/// Format the Mode C T2I upsampler chat prompt (`<|im_start|>user\nAspect ratio: W:H\nRequest: ...\n<think>\n`).
std::string p_h3_image_format_upsampler_t2i(const std::string& request, int64_t width, int64_t height);

/// Format the Mode C Edit upsampler chat prompt with `n_pics` `<Picture i>: <|vision_start|><|image_pad|><|vision_end|>`
/// slots followed by `Edit <Picture 1>. <request>` (or verbatim if already formatted).
std::string p_h3_image_format_upsampler_edit(const std::string& request, int n_pics);

/// Strip `<think>...</think>` prefix from upsampler text output and trim whitespace.
std::string p_h3_image_strip_think(const std::string& text);

/// Strip token IDs up to and including `</think>` (`248069`), returning the post-thinking token sequence.
std::vector<int32_t> p_h3_image_strip_think_ids(const std::vector<int32_t>& ids);

/// Validate an Edit upsampler output (`subject_definitions:` or `Edit <Picture N>` present and non-empty).
bool p_h3_image_validate_edit_upsample(const std::string& stripped_text);

class PH3ImageUpsampler {
public:
    /// Run greedy generation through unmodified `core::PlainModel` (`qwen35`, + optional `core::Vision` when `refs`
    /// and `vision_mmproj` are given).  Destroys `PlainModel` and calls `gpu::stream_sync` before returning.
    static bool generate(const std::string& model_path, const std::string& vision_mmproj,
                         const std::vector<int32_t>& prompt_ids, const std::vector<QiRef>& refs, int max_new_tokens,
                         std::vector<int32_t>& out_ids, std::string& err, const std::string& cache_dir = "",
                         int64_t max_cells = 4096, double* elapsed_s = nullptr);
};

}  // namespace strata::image
