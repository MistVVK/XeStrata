// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/hunyuanimage3_file.cpp - see include/strata/image/hunyuanimage3_file.hpp.
#include "strata/image/hunyuanimage3_file.hpp"

namespace strata::image {

bool hunyuanimage3_is_dit_file(const std::string& path) {
    try {
        const SafeTensors headers(path);   // header alone: no mapping, no weights read
        if (headers.meta("format") == "hunyuan_image_3_quantized") return true;
        if (headers.find("model.wte.weight") != nullptr && headers.find("patch_embed.model.0.weight") != nullptr)
            return true;
        // Differentiate HunyuanImage 3.0 quantized checkpoints from other `.comfy_quant` models (e.g. P-H3-Image,
        // SeedVR2) by checking for HunyuanImage 3.0's decoder layer tensor name alongside `.comfy_quant`.
        if (headers.find("model.layers.0.self_attn.qkv_proj.comfy_quant") != nullptr) return true;
        return false;
    } catch (const std::exception&) {
        return false;
    }
}

bool HunyuanImage3File::quantized() const {
    return meta("format") == "hunyuan_image_3_quantized" || has_comfy_quant();
}

int64_t HunyuanImage3File::layer_count() const {
    int64_t n = 0;
    while (st_->find("model.layers." + std::to_string(n) + ".self_attn.qkv_proj.weight") != nullptr) ++n;
    return n;
}

}  // namespace strata::image
