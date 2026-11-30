// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/image/image_preprocess.hpp - shared host-side image loading, PIL-compatible resampling (BILINEAR and
// LANCZOS), aspect-preserving cover+center-crop normalization, NaFlex sizing, and ViT patch extraction.
#pragma once

#include "strata/image/pipeline.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::image {

/// Separable resampling filter matching PIL's Imaging/Resample.c.
enum class ResampleFilter : uint8_t { bilinear, lanczos };

/// Resize planar CHW image `[channels][H][W]` to `[channels][H2][W2]` using PIL's two-pass separable resampling
/// (horizontal then vertical, widened filter support on downscale).  `round8 = true` rounds each pass to `[0, 255]`
/// integers as PIL 8-bit images do; `round8 = false` keeps floating-point values (e.g. positional grid resize).
std::vector<float> pil_resize_chw(const std::vector<float>& img, int64_t channels, int64_t W, int64_t H, int64_t W2,
                                  int64_t H2, ResampleFilter filter, bool round8 = true);

/// Convert packed RGBA8 `[H][W][4]` to planar RGB float `[3][H][W]` in `0..255` (dropping alpha as PIL `convert("RGB")`).
std::vector<float> rgba8_to_rgb_chw(const uint8_t* rgba, int64_t width, int64_t height);
std::vector<float> rgba8_to_rgb_chw(const QiRef& f);

/// Load an image file (PNG/JPEG/BMP/GIF via `load_rgba8`) as planar RGB float `[3][H][W]` in `0..255`.
/// Returns empty vector with `err` on failure.
std::vector<float> load_rgb_chw(const std::string& path, int64_t& width, int64_t& height, std::string& err);

/// Aspect-preserving cover resize (sides Python-rounded with `nearbyint`), center crop to `[tw, th]`, and normalize to
/// `[-1, 1]` -> planar `[3][th][tw]`.
std::vector<float> resize_center_crop_norm(const QiRef& f, int64_t tw, int64_t th,
                                           ResampleFilter filter = ResampleFilter::lanczos);

/// NaFlex sizing (transformers' `get_image_size_for_max_num_patches`): largest multiples of `patch` preserving aspect
/// ratio with `(out_h / patch) * (out_w / patch) <= max_patches`, each side at least `patch`.
void naflex_patch_size(int64_t width, int64_t height, int64_t patch, int64_t max_patches, int64_t& out_w,
                       int64_t& out_h);

/// Extract `[max_patches][patch * patch * 3]` normalized `[-1, 1]` ViT patches (bilinear NaFlex resize, row-major
/// patches with `(dy, dx, c)` inner layout, zero-padded past `ph * pw`).  Outputs the real patch grid `(ph, pw)`.
std::vector<float> extract_vit_patches(const QiRef& f, int64_t patch, int64_t max_patches, int64_t& ph, int64_t& pw);

}  // namespace strata::image
