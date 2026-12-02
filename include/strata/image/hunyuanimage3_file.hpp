// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/hunyuanimage3_file.hpp - HunyuanImage 3.0's weight file reader, built on the shared
// ComfyQuantFile reader (comfy_quant_file.hpp).
#pragma once

#include "strata/image/comfy_quant_file.hpp"

#include <cstdint>
#include <string>

namespace strata::image {

/// Aliases kept for existing HunyuanImage 3.0 callers; the shared definitions live in comfy_quant_file.hpp.
using HunyuanImage3Quant = ComfyQuantFormat;
using HunyuanImage3Matrix = ComfyQuantMatrix;

/// Whether a DiT file is laid out as a HunyuanImage 3.0 model: its header says so (`format`), or it holds the model's
/// own pieces (`model.wte.weight` beside `patch_embed.model.0.weight`, or `model.layers.0.self_attn.qkv_proj.weight`
/// with `.comfy_quant`).  The header alone is read (no mapping), so strata-image can pick its pipeline.
bool hunyuanimage3_is_dit_file(const std::string& path);

class HunyuanImage3File : public ComfyQuantFile {
public:
    /// Whether the tensors are laid out as a quantized HunyuanImage 3.0 file (its `format` or `.comfy_quant`).
    bool quantized() const;

    /// How many decoder layers the file holds (the largest N with a `model.layers.N.self_attn.qkv_proj.weight`).
    int64_t layer_count() const;
};

}  // namespace strata::image
