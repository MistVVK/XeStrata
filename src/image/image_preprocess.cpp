// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/image_preprocess.cpp - see include/strata/image/image_preprocess.hpp.
//
// Resampling matches PIL's Imaging/Resample.c: for an output pixel centered at (o + 0.5) * scale, taps span
// [floor(center - support + 0.5), floor(center + support + 0.5)), weighted by filter((i - center + 0.5) / fs) with
// fs = max(scale, 1) and normalized.  LANCZOS uses sinc(x) * sinc(x / 3) on |x| < 3; BILINEAR uses 1 - |x| on |x| < 1.
#include "strata/image/image_preprocess.hpp"

#include "strata/image/qi_image_io.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::image {

namespace {

constexpr double kPi = 3.14159265358979323846;   // MSVC <cmath> lacks M_PI without a define

double sinc(double x) {
    if (x == 0.0) return 1.0;
    const double px = kPi * x;
    return std::sin(px) / px;
}

double lanczos_w(double x) { return (x >= -3.0 && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0; }

double bilinear_w(double x) {
    x = std::fabs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

void resample_axis(const std::vector<float>& src, int64_t lines, int64_t n_in, int64_t stride_line, int64_t stride_in,
                   int64_t n_out, std::vector<float>& dst, int64_t dst_line, int64_t dst_out, ResampleFilter filter,
                   bool round8) {
    const bool lanczos = filter == ResampleFilter::lanczos;
    const double scale = static_cast<double>(n_in) / static_cast<double>(n_out);
    const double fs = std::max(scale, 1.0);
    const double support = (lanczos ? 3.0 : 1.0) * fs;
    for (int64_t o = 0; o < n_out; ++o) {
        const double center = (static_cast<double>(o) + 0.5) * scale;
        const auto lo = std::max<int64_t>(static_cast<int64_t>(std::floor(center - support + 0.5)), 0);
        const auto hi = std::min<int64_t>(static_cast<int64_t>(std::floor(center + support + 0.5)), n_in);
        std::vector<double> w(static_cast<size_t>(std::max<int64_t>(hi - lo, 0)));
        double sum = 0.0;
        for (int64_t i = lo; i < hi; ++i) {
            const double t = (static_cast<double>(i) - center + 0.5) / fs;
            sum += w[static_cast<size_t>(i - lo)] = lanczos ? lanczos_w(t) : bilinear_w(t);
        }
        if (sum == 0.0) sum = 1.0;
        for (int64_t l = 0; l < lines; ++l) {
            double v = 0.0;
            for (int64_t i = lo; i < hi; ++i)
                v += w[static_cast<size_t>(i - lo)] * src[static_cast<size_t>(l * stride_line + i * stride_in)];
            v /= sum;
            dst[static_cast<size_t>(l * dst_line + o * dst_out)] =
                round8 ? static_cast<float>(std::clamp(std::nearbyint(v), 0.0, 255.0)) : static_cast<float>(v);
        }
    }
}

}  // namespace

std::vector<float> pil_resize_chw(const std::vector<float>& img, int64_t channels, int64_t W, int64_t H, int64_t W2,
                                  int64_t H2, ResampleFilter filter, bool round8) {
    if (W == W2 && H == H2) return img;
    std::vector<float> t(static_cast<size_t>(channels * H * W2));
    std::vector<float> out(static_cast<size_t>(channels * H2 * W2));
    if (W != W2) resample_axis(img, channels * H, W, W, 1, W2, t, W2, 1, filter, round8);
    else t = img;
    if (H == H2) return t;
    for (int64_t c = 0; c < channels; ++c) {
        std::vector<float> plane(t.begin() + c * H * W2, t.begin() + (c + 1) * H * W2);
        std::vector<float> o(static_cast<size_t>(H2 * W2));
        resample_axis(plane, W2, H, 1, W2, H2, o, 1, W2, filter, round8);
        std::copy(o.begin(), o.end(), out.begin() + c * H2 * W2);
    }
    return out;
}

std::vector<float> rgba8_to_rgb_chw(const uint8_t* rgba, int64_t width, int64_t height) {
    if (width <= 0 || height <= 0 || rgba == nullptr) return {};
    const int64_t n = width * height;
    std::vector<float> rgb(static_cast<size_t>(3 * n));
    for (int64_t q = 0; q < n; ++q)
        for (int c = 0; c < 3; ++c)
            rgb[static_cast<size_t>(c * n + q)] = static_cast<float>(rgba[static_cast<size_t>(q * 4 + c)]);
    return rgb;
}

std::vector<float> rgba8_to_rgb_chw(const QiRef& f) {
    return rgba8_to_rgb_chw(f.rgba.data(), f.width, f.height);
}

std::vector<float> load_rgb_chw(const std::string& path, int64_t& width, int64_t& height, std::string& err) {
    const std::vector<uint8_t> rgba = load_rgba8(path, width, height, err);
    if (rgba.empty()) return {};
    return rgba8_to_rgb_chw(rgba.data(), width, height);
}

std::vector<float> resize_center_crop_norm(const QiRef& f, int64_t tw, int64_t th, ResampleFilter filter) {
    if (f.width <= 0 || f.height <= 0 || tw <= 0 || th <= 0)
        throw std::invalid_argument("resize_center_crop_norm: an empty image or target");
    const double tr = static_cast<double>(th) / static_cast<double>(tw);
    const double r = static_cast<double>(f.height) / static_cast<double>(f.width);
    int64_t rw = 0, rh = 0;
    if (r < tr) {
        rh = th;
        rw = static_cast<int64_t>(std::nearbyint(static_cast<double>(th) / static_cast<double>(f.height) *
                                                 static_cast<double>(f.width)));
    } else {
        rw = tw;
        rh = static_cast<int64_t>(std::nearbyint(static_cast<double>(tw) / static_cast<double>(f.width) *
                                                 static_cast<double>(f.height)));
    }
    rw = std::max(rw, tw);
    rh = std::max(rh, th);
    const int64_t top = static_cast<int64_t>(std::nearbyint(static_cast<double>(rh - th) / 2.0));
    const int64_t left = static_cast<int64_t>(std::nearbyint(static_cast<double>(rw - tw) / 2.0));
    const std::vector<float> big = pil_resize_chw(rgba8_to_rgb_chw(f), 3, f.width, f.height, rw, rh, filter, true);
    std::vector<float> out(static_cast<size_t>(3 * th * tw));
    for (int c = 0; c < 3; ++c)
        for (int64_t y = 0; y < th; ++y)
            for (int64_t x = 0; x < tw; ++x)
                out[static_cast<size_t>((c * th + y) * tw + x)] =
                    big[static_cast<size_t>((c * rh + (y + top)) * rw + (x + left))] / 127.5f - 1.0f;
    return out;
}

void naflex_patch_size(int64_t width, int64_t height, int64_t patch, int64_t max_patches, int64_t& out_w,
                       int64_t& out_h) {
    auto scaled = [patch](double scale, int64_t size) {
        const double s = static_cast<double>(size) * scale;
        const int64_t v = static_cast<int64_t>(std::ceil(s / static_cast<double>(patch))) * patch;
        return std::max(patch, v);
    };
    constexpr double eps = 1e-5;
    double lo = eps / 10.0, hi = 100.0;
    while (hi - lo >= eps) {
        const double mid = (lo + hi) / 2.0;
        const int64_t th = scaled(mid, height), tw = scaled(mid, width);
        if ((th / patch) * (tw / patch) <= max_patches) lo = mid;
        else hi = mid;
    }
    out_h = scaled(lo, height);
    out_w = scaled(lo, width);
}

std::vector<float> extract_vit_patches(const QiRef& f, int64_t patch, int64_t max_patches, int64_t& ph, int64_t& pw) {
    if (f.width <= 0 || f.height <= 0) throw std::invalid_argument("extract_vit_patches: an empty image");
    int64_t rw = 0, rh = 0;
    naflex_patch_size(f.width, f.height, patch, max_patches, rw, rh);
    ph = rh / patch;
    pw = rw / patch;
    if (ph * pw > max_patches) throw std::logic_error("extract_vit_patches: more patches than the most");
    const std::vector<float> img =
        pil_resize_chw(rgba8_to_rgb_chw(f), 3, f.width, f.height, rw, rh, ResampleFilter::bilinear, true);
    const int64_t D = patch * patch * 3;
    std::vector<float> out(static_cast<size_t>(max_patches * D), 0.0f);
    for (int64_t py = 0; py < ph; ++py)
        for (int64_t px = 0; px < pw; ++px) {
            float* dst = out.data() + (py * pw + px) * D;
            for (int64_t dy = 0; dy < patch; ++dy)
                for (int64_t dx = 0; dx < patch; ++dx)
                    for (int64_t c = 0; c < 3; ++c)
                        dst[(dy * patch + dx) * 3 + c] =
                            img[static_cast<size_t>((c * rh + (py * patch + dy)) * rw + (px * patch + dx))] / 127.5f -
                            1.0f;
        }
    return out;
}

}  // namespace strata::image
