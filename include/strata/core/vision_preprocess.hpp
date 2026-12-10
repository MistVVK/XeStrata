// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/vision_preprocess.hpp - shared image sizing, Pillow-bicubic canvas preprocessing, and SVE1
// embedding file writer shared by xestrata-vision and the engines' in-process Dynamic Vision Loan path.
#pragma once

#include "strata/core/vision.hpp"
#include "strata/image/img_crop.hpp"
#include "strata/image/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core::vision_prep {

struct Size {
    int64_t w = 0;
    int64_t h = 0;
};

/// Dynamic aspect-preserving grid size aligned to `align = patch * merge`, clamped to `[min_tokens, max_tokens]`.
inline Size reader_size(int64_t width, int64_t height, int64_t align, int64_t min_tokens, int64_t max_tokens) {
    const int64_t patch_area = align * align;
    const int64_t min_pixels = std::max<int64_t>(0, min_tokens) * patch_area;
    const int64_t max_pixels = std::max<int64_t>(0, max_tokens) * patch_area;
    auto round_by = [align](double x) { return (int64_t) std::llround(x / (double) align) * align; };
    auto ceil_by = [align](double x) { return (int64_t) std::ceil(x / (double) align) * align; };
    auto floor_by = [align](double x) { return (int64_t) std::floor(x / (double) align) * align; };
    int64_t w = std::max<int64_t>(align, round_by((double) width));
    int64_t h = std::max<int64_t>(align, round_by((double) height));
    if (max_pixels > 0 && h * w > max_pixels) {
        const double beta = std::sqrt((double) height * (double) width / (double) max_pixels);
        h = std::max<int64_t>(align, floor_by((double) height / beta));
        w = std::max<int64_t>(align, floor_by((double) width / beta));
    } else if (min_pixels > 0 && h * w < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / ((double) height * (double) width));
        h = ceil_by((double) height * beta);
        w = ceil_by((double) width * beta);
    }
    return {w, h};
}

/// Scales RGBA8 to fit `size` with Pillow bicubic, centers on a black canvas, and returns planar RGB float in [-1, 1].
inline std::vector<float> picture_planes(const std::vector<uint8_t>& rgba, int64_t width, int64_t height,
                                         const Size& size) {
    const float scale = std::min((float) size.w / (float) width, (float) size.h / (float) height);
    const int64_t new_w = std::min<int64_t>((int64_t) std::ceil((float) width * scale), size.w);
    const int64_t new_h = std::min<int64_t>((int64_t) std::ceil((float) height * scale), size.h);
    const strata::image::QiRef src{rgba, width, height};
    const strata::image::QiRef at =
        strata::image::pillow_resize(src, new_w, new_h, strata::image::Filter::bicubic);
    std::vector<uint8_t> canvas((size_t) (size.w * size.h * 4), 0);
    for (size_t i = 3; i < canvas.size(); i += 4) canvas[i] = 255;
    const int64_t ox = (size.w - new_w) / 2;
    const int64_t oy = (size.h - new_h) / 2;
    for (int64_t y = 0; y < new_h; ++y)
        std::memcpy(canvas.data() + (size_t) ((y + oy) * size.w + ox) * 4,
                    at.rgba.data() + (size_t) (y * new_w) * 4, (size_t) new_w * 4);
    const size_t plane = (size_t) (size.w * size.h);
    std::vector<float> out(plane * 3);
    for (size_t i = 0; i < plane; ++i) {
        out[i] = (float) canvas[i * 4] * (2.f / 255.f) - 1.f;
        out[plane + i] = (float) canvas[i * 4 + 1] * (2.f / 255.f) - 1.f;
        out[2 * plane + i] = (float) canvas[i * 4 + 2] * (2.f / 255.f) - 1.f;
    }
    return out;
}

/// Writes one SVE1 record (`{0x31455653, n, nx, ny, dim}` + `n * dim` float32) to `out_path`.
inline bool write_sve1_file(const std::string& out_path, const VisionOut& out, std::string& err) {
    std::FILE* f = std::fopen(out_path.c_str(), "wb");
    if (f == nullptr) {
        err = "cannot write " + out_path;
        return false;
    }
    const int32_t hdr[5] = {0x31455653, (int32_t) out.rows, (int32_t) out.grid_w, (int32_t) out.grid_h,
                            (int32_t) out.dim};
    const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                    std::fwrite(out.main.data(), sizeof(float) * (size_t) out.dim, (size_t) out.rows, f) ==
                        (size_t) out.rows;
    std::fclose(f);
    if (!ok) {
        err = "short write to " + out_path;
        return false;
    }
    return true;
}

}  // namespace strata::core::vision_prep
