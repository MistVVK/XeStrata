// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/hunyuanimage3_refs.cpp - see include/strata/image/hunyuanimage3_refs.hpp.
//
// Host-side PIL resampling, cover/crop normalization, NaFlex sizing and ViT patch extraction live in the shared
// image_preprocess.{hpp,cpp}; this file keeps HunyuanImage 3.0's own 37-bucket resolution table and forwards the
// generic preprocessing helpers.
#include "strata/image/hunyuanimage3_refs.hpp"

#include "strata/image/image_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace strata::image {

std::vector<HunyuanImage3Bucket> hunyuanimage3_buckets(int64_t base_size, int64_t align, int64_t step) {
    if (step <= 0) step = base_size / 16;
    const int64_t lo = base_size / 2, hi = base_size * 2;
    std::vector<std::pair<int64_t, int64_t>> sizes{{base_size, base_size}};
    int64_t h = base_size, w = base_size;
    while (h < hi || w > lo) {
        h = std::min(h + step, hi);
        w = std::max(w - step, lo);
        sizes.emplace_back(h / align * align, w / align * align);
    }
    h = base_size, w = base_size;
    while (h > lo || w < hi) {
        h = std::max(h - step, lo);
        w = std::min(w + step, hi);
        sizes.emplace_back(h / align * align, w / align * align);
    }
    std::stable_sort(sizes.begin(), sizes.end(), [](const auto& a, const auto& b) {
        return static_cast<double>(a.first) / static_cast<double>(a.second) <
               static_cast<double>(b.first) / static_cast<double>(b.second);
    });
    // the four ratios the processor adds, (height, width), when the walk has not got them
    for (auto [eh, ew] : {std::pair<int64_t, int64_t>{1024, 768}, {1280, 720}, {768, 1024}, {720, 1280}}) {
        const double r = static_cast<double>(eh) / static_cast<double>(ew);
        bool have = false;
        for (const auto& s : sizes)
            have = have || (static_cast<double>(s.first) / static_cast<double>(s.second) == r);
        if (!have) sizes.emplace_back(eh, ew);
    }
    std::vector<HunyuanImage3Bucket> out;
    out.reserve(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i)
        out.push_back({static_cast<int32_t>(i), sizes[i].first, sizes[i].second,
                       static_cast<double>(sizes[i].first) / static_cast<double>(sizes[i].second)});
    return out;
}

const HunyuanImage3Bucket& hunyuanimage3_nearest_bucket(const std::vector<HunyuanImage3Bucket>& table, int64_t width,
                                                        int64_t height) {
    if (table.empty()) throw std::invalid_argument("hunyuanimage3_nearest_bucket: an empty table");
    const double r = static_cast<double>(height) / static_cast<double>(width);
    size_t best = 0;
    for (size_t i = 1; i < table.size(); ++i)
        if (std::fabs(table[i].ratio - r) < std::fabs(table[best].ratio - r)) best = i;
    return table[best];
}

void hunyuanimage3_naflex_size(int64_t width, int64_t height, int64_t patch, int64_t max_patches, int64_t& out_w,
                               int64_t& out_h) {
    naflex_patch_size(width, height, patch, max_patches, out_w, out_h);
}

std::vector<float> hunyuanimage3_resize(const std::vector<float>& rgb, int64_t channels, int64_t W, int64_t H,
                                        int64_t W2, int64_t H2, bool lanczos, bool round8) {
    return pil_resize_chw(rgb, channels, W, H, W2, H2, lanczos ? ResampleFilter::lanczos : ResampleFilter::bilinear,
                          round8);
}

std::vector<float> hunyuanimage3_ref_rgb(const QiRef& f) { return rgba8_to_rgb_chw(f); }

std::vector<float> hunyuanimage3_vae_copy(const QiRef& f, int64_t tw, int64_t th) {
    return resize_center_crop_norm(f, tw, th, ResampleFilter::lanczos);
}

std::vector<float> hunyuanimage3_vit_patches(const QiRef& f, int64_t patch, int64_t max_patches, int64_t& ph,
                                             int64_t& pw) {
    return extract_vit_patches(f, patch, max_patches, ph, pw);
}

}  // namespace strata::image
