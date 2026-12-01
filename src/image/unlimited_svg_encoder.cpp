// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/unlimited_svg_encoder.cpp - see include/strata/image/unlimited_svg_encoder.hpp.
#include "strata/image/unlimited_svg_encoder.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/image_vit.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/qi_sdpa_ex.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/prefill/gemm.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;
using Clock = std::chrono::steady_clock;
using strata::kernels::f16_from_f32;
using strata::kernels::f32_from_f16;

namespace {

constexpr const char* kWhat = "image engine (Unlimited-SVG DeepEncoder)";
constexpr int64_t kImgSize = 2048;
constexpr int64_t kSamGrid = 128;       // 2048 / 16
constexpr int64_t kSamTokens = 16384;   // 128 * 128
constexpr int64_t kSamDim = 768;
constexpr int64_t kSamHeads = 12;
constexpr int64_t kSamHeadDim = 64;
constexpr int64_t kSamMlpDim = 3072;
constexpr int64_t kSamWin = 14;
constexpr int64_t kSamWinGrid = 10;     // ceil(128 / 14) = 10 (140 / 14)
constexpr int64_t kSamWinCount = 100;   // 10 * 10
constexpr int64_t kSamWinTokens = 196;  // 14 * 14
constexpr int64_t kClipTokens = 1025;   // 1 CLS + 32 * 32
constexpr int64_t kClipDim = 1024;
constexpr int64_t kClipHeads = 16;
constexpr int64_t kClipMlpDim = 4096;
constexpr int64_t kProjDim = 1280;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double vec_l2_gpu(const float* d, int64_t n, void* s) {
    gpu::stream_sync(s);
    std::vector<float> h(static_cast<size_t>(n));
    if (!gpu::copy(h.data(), d, h.size() * sizeof(float))) return 0.0;
    double acc = 0.0;
    for (float v : h) acc += static_cast<double>(v) * static_cast<double>(v);
    return std::sqrt(acc);
}

// Keys cubic filter (a = -0.5, matching Pillow BICUBIC and PyTorch F.interpolate(bicubic, antialias=True)).
inline double cubic_w(double x) {
    const double t = std::abs(x);
    if (t < 1.0) return ((1.5 * t - 2.5) * t * t) + 1.0;
    if (t < 2.0) return ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0;
    return 0.0;
}

// Separable 2D bicubic resize with Pillow / PyTorch antialias=True, align_corners=False on NHWC [sh, sw, C] FP32.
std::vector<float> bicubic_aa_nhwc(const float* src, int64_t sh, int64_t sw, int64_t dh, int64_t dw, int64_t C) {
    auto pass_1d = [&](const float* in, int64_t outer, int64_t sn, int64_t dn, int64_t inner, float* out) {
        const double scale = static_cast<double>(sn) / static_cast<double>(dn);
        const double support = 2.0 * std::max(scale, 1.0);
        const double invscale = 1.0 / std::max(scale, 1.0);
        struct Tap { int64_t k; float w; };
        std::vector<std::vector<Tap>> table(static_cast<size_t>(dn));
        for (int64_t j = 0; j < dn; ++j) {
            const double center = (static_cast<double>(j) + 0.5) * scale;
            const int64_t xmin = std::max<int64_t>(0, static_cast<int64_t>(std::floor(center - support + 0.5)));
            const int64_t xmax = std::min<int64_t>(sn, static_cast<int64_t>(std::floor(center + support + 0.5)));
            double sum = 0.0;
            table[static_cast<size_t>(j)].reserve(static_cast<size_t>(std::max<int64_t>(1, xmax - xmin)));
            for (int64_t k = xmin; k < xmax; ++k) {
                const double w = cubic_w((static_cast<double>(k) + 0.5 - center) * invscale);
                table[static_cast<size_t>(j)].push_back({k, static_cast<float>(w)});
                sum += w;
            }
            if (sum != 0.0) {
                const float inv = static_cast<float>(1.0 / sum);
                for (Tap& tp : table[static_cast<size_t>(j)]) tp.w *= inv;
            }
        }
        for (int64_t o = 0; o < outer; ++o) {
            for (int64_t j = 0; j < dn; ++j) {
                float* dst = out + (o * dn + j) * inner;
                std::fill(dst, dst + inner, 0.0f);
                for (const Tap& tp : table[static_cast<size_t>(j)]) {
                    const float* sp = in + (o * sn + tp.k) * inner;
                    const float w = tp.w;
                    for (int64_t c = 0; c < inner; ++c) dst[c] += w * sp[c];
                }
            }
        }
    };

    // Horizontal pass: [sh, sw, C] -> [sh, dw, C]
    std::vector<float> tmp(static_cast<size_t>(sh * dw * C));
    pass_1d(src, sh, sw, dw, C, tmp.data());
    // Vertical pass: treat as [1, sh, dw * C] -> [1, dh, dw * C]
    std::vector<float> dst(static_cast<size_t>(dh * dw * C));
    pass_1d(tmp.data(), 1, sh, dh, dw * C, dst.data());
    return dst;
}

// 1D linear interpolation matching PyTorch F.interpolate(mode="linear", align_corners=False) on [sn, C] -> [dn, C].
std::vector<float> linear_1d_f32(const float* src, int64_t sn, int64_t dn, int64_t C) {
    std::vector<float> dst(static_cast<size_t>(dn * C));
    const double scale = static_cast<double>(sn) / static_cast<double>(dn);
    for (int64_t j = 0; j < dn; ++j) {
        double x = (static_cast<double>(j) + 0.5) * scale - 0.5;
        if (x < 0.0) x = 0.0;
        if (x > static_cast<double>(sn - 1)) x = static_cast<double>(sn - 1);
        const int64_t i0 = static_cast<int64_t>(std::floor(x));
        const int64_t i1 = std::min(i0 + 1, sn - 1);
        const float w1 = static_cast<float>(x - static_cast<double>(i0));
        const float w0 = 1.0f - w1;
        const float* p0 = src + i0 * C;
        const float* p1 = src + i1 * C;
        float* d = dst.data() + j * C;
        for (int64_t c = 0; c < C; ++c) d[c] = w0 * p0[c] + w1 * p1[c];
    }
    return dst;
}

// Preprocess RGBA8 input into [2048, 2048, 3] FP16 in [-1, 1] (NHWC).
// Matches upstream flatten_alpha -> ImageOps.pad((2048, 2048), BICUBIC, (127, 127, 127)) -> (x / 255 - 0.5) / 0.5.
// If input is already 2048x2048 opaque, skips resize so Pillow-prepared PNGs match bit-for-bit.
std::vector<uint16_t> preprocess_to_nhwc16(const QiRef& img) {
    if (img.width <= 0 || img.height <= 0 ||
        img.rgba.size() != static_cast<size_t>(img.width * img.height * 4))
        throw std::invalid_argument("UnlimitedSvgEncoder: invalid input RGBA image");
    const int64_t W = img.width, H = img.height;
    bool opaque = true;
    for (int64_t i = 0; i < W * H; ++i) {
        if (img.rgba[static_cast<size_t>(i * 4 + 3)] != 255u) {
            opaque = false;
            break;
        }
    }
    std::vector<uint8_t> rgb(static_cast<size_t>(W * H * 3));
    if (opaque) {
        for (int64_t i = 0; i < W * H; ++i) {
            rgb[static_cast<size_t>(i * 3 + 0)] = img.rgba[static_cast<size_t>(i * 4 + 0)];
            rgb[static_cast<size_t>(i * 3 + 1)] = img.rgba[static_cast<size_t>(i * 4 + 1)];
            rgb[static_cast<size_t>(i * 3 + 2)] = img.rgba[static_cast<size_t>(i * 4 + 2)];
        }
    } else {
        for (int64_t i = 0; i < W * H; ++i) {
            const uint32_t a = img.rgba[static_cast<size_t>(i * 4 + 3)];
            const uint32_t inv = 255u - a;
            for (int c = 0; c < 3; ++c) {
                const uint32_t v = img.rgba[static_cast<size_t>(i * 4 + c)];
                rgb[static_cast<size_t>(i * 3 + c)] = static_cast<uint8_t>((v * a + 255u * inv + 127u) / 255u);
            }
        }
    }

    std::vector<uint8_t> canvas;
    const uint8_t* src_2048 = rgb.data();
    if (W != kImgSize || H != kImgSize) {
        const double ratio = std::min(static_cast<double>(kImgSize) / static_cast<double>(W),
                                      static_cast<double>(kImgSize) / static_cast<double>(H));
        const int64_t rw = std::max<int64_t>(
            1, std::min<int64_t>(kImgSize, static_cast<int64_t>(std::llround(static_cast<double>(W) * ratio))));
        const int64_t rh = std::max<int64_t>(
            1, std::min<int64_t>(kImgSize, static_cast<int64_t>(std::llround(static_cast<double>(H) * ratio))));
        std::vector<float> src_f(static_cast<size_t>(W * H * 3));
        for (size_t i = 0; i < rgb.size(); ++i) src_f[i] = static_cast<float>(rgb[i]);
        const std::vector<float> res_f = bicubic_aa_nhwc(src_f.data(), H, W, rh, rw, 3);
        canvas.assign(static_cast<size_t>(kImgSize * kImgSize * 3), 127u);
        const int64_t oy = (kImgSize - rh) / 2;
        const int64_t ox = (kImgSize - rw) / 2;
        for (int64_t y = 0; y < rh; ++y) {
            uint8_t* dst_row = canvas.data() + static_cast<size_t>(((oy + y) * kImgSize + ox) * 3);
            const float* src_row = res_f.data() + static_cast<size_t>(y * rw * 3);
            for (int64_t x = 0; x < rw * 3; ++x) {
                const float v = std::clamp(std::rint(src_row[x]), 0.0f, 255.0f);
                dst_row[x] = static_cast<uint8_t>(v);
            }
        }
        src_2048 = canvas.data();
    }

    std::vector<uint16_t> out(static_cast<size_t>(kImgSize * kImgSize * 3));
    constexpr float kScale = 2.0f / 255.0f;
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = f16_from_f32(static_cast<float>(src_2048[i]) * kScale - 1.0f);
    return out;
}

// Convert Conv2d weight OIHW [O, I, kH, kW] -> OHWI [O, kH, kW, I] FP16 for qi_im2col16 + prefill::Gemm.
std::vector<uint16_t> conv_oihw_to_ohwi16(const std::vector<float>& w, int64_t O, int64_t I, int64_t kH, int64_t kW) {
    std::vector<uint16_t> out(static_cast<size_t>(O * kH * kW * I));
    for (int64_t o = 0; o < O; ++o) {
        for (int64_t dy = 0; dy < kH; ++dy) {
            for (int64_t dx = 0; dx < kW; ++dx) {
                for (int64_t i = 0; i < I; ++i) {
                    const float v = w[static_cast<size_t>(((o * I + i) * kH + dy) * kW + dx)];
                    out[static_cast<size_t>((((o * kH + dy) * kW + dx) * I) + i)] = f16_from_f32(v);
                }
            }
        }
    }
    return out;
}

// RAII pool of device allocations for one sub-stage.
struct DevScope {
    void* s = nullptr;
    std::vector<void*> ptrs;
    explicit DevScope(void* stream) : s(stream) {}
    ~DevScope() { release(); }
    DevScope(const DevScope&) = delete;
    DevScope& operator=(const DevScope&) = delete;

    void release() {
        if (!ptrs.empty()) {
            if (s != nullptr) gpu::stream_sync(s);
            for (void* p : ptrs) gpu::free(p);
            ptrs.clear();
        }
    }

    template <typename T> T* make(int64_t n) { return alloc<T>(ptrs, n, kWhat); }

    float* upload_f32(const std::vector<float>& v) {
        float* d = make<float>(static_cast<int64_t>(v.size()));
        if (!gpu::copy(d, v.data(), v.size() * sizeof(float)))
            throw std::runtime_error(std::string(kWhat) + ": upload f32 failed: " + gpu::last_error());
        return d;
    }

    uint16_t* upload_f16(const std::vector<uint16_t>& v) {
        uint16_t* d = make<uint16_t>(static_cast<int64_t>(v.size()));
        if (!gpu::copy(d, v.data(), v.size() * sizeof(uint16_t)))
            throw std::runtime_error(std::string(kWhat) + ": upload f16 failed: " + gpu::last_error());
        return d;
    }

    uint16_t* load_mat16(SafeTensors& st, const std::string& name) {
        const std::vector<float> w = st.f32(name);
        std::vector<uint16_t> h(w.size());
        for (size_t i = 0; i < w.size(); ++i) h[i] = f16_from_f32(w[i]);
        return upload_f16(h);
    }

    float* load_vec32(SafeTensors& st, const std::string& name) {
        return upload_f32(st.f32(name));
    }

    ImageVitLinear load_vit_lin(SafeTensors& st, const std::string& pfx) {
        const SafeTensor* t = st.find(pfx + ".weight");
        if (t == nullptr || t->shape.size() != 2)
            throw std::runtime_error(std::string(kWhat) + ": missing 2D weight " + pfx + ".weight");
        ImageVitLinear l;
        l.out = t->shape[0];
        l.in = t->shape[1];
        l.w16 = load_mat16(st, pfx + ".weight");
        l.bias = load_vec32(st, pfx + ".bias");
        return l;
    }
};

// SAM window_partition: NHWC [128, 128, 768] FP16 -> [100, 14, 14, 768] FP16 (zero-padded to 140x140).
void sam_window_partition16(const uint16_t* in, uint16_t* out, void* s) {
    const int64_t total = kSamWinCount * kSamWinTokens * kSamDim;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % kSamDim;
        const int64_t tok = idx / kSamDim;
        const int64_t win_tok = tok % kSamWinTokens;
        const int64_t w_idx = tok / kSamWinTokens;
        const int64_t wy = w_idx / kSamWinGrid;
        const int64_t wx = w_idx % kSamWinGrid;
        const int64_t ly = win_tok / kSamWin;
        const int64_t lx = win_tok % kSamWin;
        const int64_t y = wy * kSamWin + ly;
        const int64_t x = wx * kSamWin + lx;
        out[idx] = (y < kSamGrid && x < kSamGrid) ? in[(y * kSamGrid + x) * kSamDim + c] : static_cast<uint16_t>(0);
    });
}

// SAM window_unpartition + residual add: [100, 14, 14, 768] FP32 -> x [128, 128, 768] FP32 (x += unpart).
void sam_window_unpartition_add(const float* win, float* x, void* s) {
    const int64_t total = kSamTokens * kSamDim;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % kSamDim;
        const int64_t p = idx / kSamDim;
        const int64_t y = p / kSamGrid;
        const int64_t xx = p % kSamGrid;
        const int64_t wy = y / kSamWin;
        const int64_t wx = xx / kSamWin;
        const int64_t ly = y % kSamWin;
        const int64_t lx = xx % kSamWin;
        const int64_t w_idx = wy * kSamWinGrid + wx;
        const int64_t w_tok = ly * kSamWin + lx;
        x[idx] += win[(w_idx * kSamWinTokens + w_tok) * kSamDim + c];
    });
}

// Split QKV [T, 3 * C] FP32 (+ optional bias [3 * C]) into separate Q, K, V [T, C] FP16.
void split_qkv_bias16(const float* qkv, const float* bias, int64_t T, int64_t C,
                      uint16_t* q16, uint16_t* k16, uint16_t* v16, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(T * C)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / C;
        const int64_t c = idx % C;
        const float* row = qkv + t * 3 * C;
        q16[idx] = f16_from_f32(row[c] + (bias != nullptr ? bias[c] : 0.0f));
        k16[idx] = f16_from_f32(row[C + c] + (bias != nullptr ? bias[C + c] : 0.0f));
        v16[idx] = f16_from_f32(row[2 * C + c] + (bias != nullptr ? bias[2 * C + c] : 0.0f));
    });
}

// Compute SAM decomposed 2D relative position terms rel_h and rel_w for a batch of [B, H*W, heads, 64] FP16 queries:
//   rel_h[(b * heads + h) * (H * W) * H + (qy * W + qx) * H + kh] = dot(q[b, qy*W+qx, h, :], rel_pos_h[qy - kh + H - 1, :])
//   rel_w[(b * heads + h) * (H * W) * W + (qy * W + qx) * W + kw] = dot(q[b, qy*W+qx, h, :], rel_pos_w[qx - kw + W - 1, :])
// `head_start` and `heads_run` allow computing all 12 heads at once (window blocks) or 1 head at a time (global blocks)
// while reading q16 with row stride `q_row` (768).
void sam_decomposed_rel_pos(const uint16_t* q16, int64_t q_row, int64_t q_batch,
                            const float* rp_h, const float* rp_w,
                            int64_t B, int64_t head_start, int64_t heads_run, int64_t H, int64_t W,
                            float* rel_h, float* rel_w, void* s) {
    const int64_t lq = H * W;
    // Compute rel_h [B * heads_run, H * W, H]
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(B * heads_run * lq * H)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t kh = idx % H;
        const int64_t tmp = idx / H;
        const int64_t q_pos = tmp % lq;
        const int64_t bh = tmp / lq;
        const int64_t hr = bh % heads_run;
        const int64_t b = bh / heads_run;
        const int64_t h = head_start + hr;
        const int64_t qy = q_pos / W;
        const uint16_t* qp = q16 + b * q_batch + q_pos * q_row + h * kSamHeadDim;
        const float* rp = rp_h + (qy - kh + (H - 1)) * kSamHeadDim;
        float acc = 0.0f;
        for (int64_t d = 0; d < kSamHeadDim; ++d) acc += f32_from_f16(qp[d]) * rp[d];
        rel_h[idx] = acc;
    });
    // Compute rel_w [B * heads_run, H * W, W]
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(B * heads_run * lq * W)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t kw = idx % W;
        const int64_t tmp = idx / W;
        const int64_t q_pos = tmp % lq;
        const int64_t bh = tmp / lq;
        const int64_t hr = bh % heads_run;
        const int64_t b = bh / heads_run;
        const int64_t h = head_start + hr;
        const int64_t qx = q_pos % W;
        const uint16_t* qp = q16 + b * q_batch + q_pos * q_row + h * kSamHeadDim;
        const float* rp = rp_w + (qx - kw + (W - 1)) * kSamHeadDim;
        float acc = 0.0f;
        for (int64_t d = 0; d < kSamHeadDim; ++d) acc += f32_from_f16(qp[d]) * rp[d];
        rel_w[idx] = acc;
    });
}

// Assemble CLIP-L input: row 0 = cls + pos[0], rows 1..1024 = sam_out[0..1023] + pos[1..1024].
void build_clip_input(const float* cls, const float* sam_out, const float* pos, float* dst, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(kClipTokens * kClipDim)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / kClipDim;
        const int64_t c = idx % kClipDim;
        const float base = (t == 0) ? cls[c] : sam_out[(t - 1) * kClipDim + c];
        dst[idx] = base + pos[idx];
    });
}

// Concatenate [CLIP[1..1024], SAM[0..1023]] -> [1024, 2048] FP16 (strict [CLIP, SAM] channel order).
void concat_clip_sam16(const float* clip_out, const float* sam_out, uint16_t* cat16, void* s) {
    constexpr int64_t N = 1024;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(N * 2 * kClipDim)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / (2 * kClipDim);
        const int64_t c = idx % (2 * kClipDim);
        const float v = (c < kClipDim) ? clip_out[(t + 1) * kClipDim + c] : sam_out[t * kClipDim + (c - kClipDim)];
        cat16[idx] = f16_from_f32(v);
    });
}

}  // namespace

uint64_t UnlimitedSvgEncoder::need_bytes() {
    // Peak occurs in Stage 1A (SAM ViT-B weights ~191 MiB + activations/scratch ~280 MiB) or Stage 1B (CLIP-L ~605 MiB
    // + ImageVitRunner scratch ~64 MiB).  Reserve 1,200 MiB total.
    return 1200ull << 20;
}

bool UnlimitedSvgEncoder::open(const std::string& model_dir, std::string& err) {
    namespace fs = std::filesystem;
    const fs::path p = fs::path(model_dir) / "model-00001-of-000001.safetensors";
    if (!fs::is_regular_file(p)) {
        err = "UnlimitedSvgEncoder: missing " + p.string();
        return false;
    }
    try {
        SafeTensors st(p.string());
        const char* required[] = {
            "model.sam_model.patch_embed.proj.weight",
            "model.sam_model.pos_embed",
            "model.sam_model.net_3.weight",
            "model.vision_model.embeddings.class_embedding",
            "model.vision_model.embeddings.position_embedding.weight",
            "model.vision_model.pre_layrnorm.weight",
            "model.projector.layers.weight",
            "model.image_newline",
            "model.view_seperator",
        };
        for (const char* name : required) {
            if (st.find(name) == nullptr) {
                err = std::string("UnlimitedSvgEncoder: missing required tensor ") + name;
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("UnlimitedSvgEncoder: ") + e.what();
        return false;
    }
    st_path_ = p.string();
    return true;
}

bool UnlimitedSvgEncoder::encode(const QiRef& img_rgba, std::vector<float>& out_embeds, double& encode_s,
                                 std::string& err, void* stream, UnlimitedSvgEncoderStats* stats) const {
    if (st_path_.empty()) {
        err = "UnlimitedSvgEncoder: not opened";
        return false;
    }
    const auto t_total = Clock::now();
    void* own_stream = nullptr;
    void* s = stream;
    try {
        if (s == nullptr) {
            own_stream = core::Runtime::get().create_stream();
            s = own_stream;
        }
        SafeTensors st(st_path_);

        prefill::Gemm gemm;
        if (!gemm.init(s, 0, err)) {
            if (own_stream != nullptr) gpu::stream_destroy(own_stream);
            return false;
        }

        // Preprocess input RGBA8 -> [2048, 2048, 3] FP16 on host.
        const std::vector<uint16_t> img16_host = preprocess_to_nhwc16(img_rgba);

        // Shared cross-stage output buffer: sam_out [1024, 1024] FP32 (4 MiB).
        DevScope shared_scope(s);
        float* sam_out32 = shared_scope.make<float>(1024 * kClipDim);

        // =====================================================================
        // Stage 1A: SAM ViT-B (`model.sam_model.*`)
        // =====================================================================
        const auto t_sam = Clock::now();
        {
            DevScope sam(s);
            // Patch embed: Conv2d(3, 768, k=16, s=16, p=0) via qi_im2col16 + prefill::Gemm.
            uint16_t* x_in16 = sam.upload_f16(img16_host);
            uint16_t* col16 = sam.make<uint16_t>(kSamTokens * 768);
            qi_im2col16(x_in16, 1, kImgSize, kImgSize, 3, 1, 16, 16, 0, kSamGrid, kSamGrid, 0, kSamTokens, col16, s);
            const std::vector<uint16_t> pe_w_h =
                conv_oihw_to_ohwi16(st.f32("model.sam_model.patch_embed.proj.weight"), kSamDim, 3, 16, 16);
            uint16_t* pe_w16 = sam.upload_f16(pe_w_h);
            float* pe_b = sam.load_vec32(st, "model.sam_model.patch_embed.proj.bias");

            // Interpolate pos_embed [1, 64, 64, 768] -> [128, 128, 768] in FP32 on CPU (bicubic antialias=True).
            const std::vector<float> pos_raw = st.f32("model.sam_model.pos_embed");
            const std::vector<float> pos_interp = bicubic_aa_nhwc(pos_raw.data(), 64, 64, kSamGrid, kSamGrid, kSamDim);
            float* pos_d = sam.upload_f32(pos_interp);

            float* x32 = sam.make<float>(kSamTokens * kSamDim);
            gemm.f16(col16, pe_w16, x32, kSamTokens, kSamDim, 768);
            qi_bias_add(x32, pe_b, kSamTokens, kSamDim, s);
            kernels::add_inplace(x32, pos_d, kSamTokens * kSamDim, s);

            // Free patch_embed & image input before allocating transformer scratch.
            // (Keep them in a sub-scope? Even better: copy x32 out of a dedicated patch scope or reuse.)
            // Actually patch_embed + img16 is only ~52 MiB, tiny compared to 8 GB, so keeping inside `sam` is fine.

            // Shared scratch across the 12 SAM blocks (max tokens = 19,600 for 100 windows of 14x14).
            constexpr int64_t kMaxTok = kSamWinCount * kSamWinTokens;   // 19,600
            uint16_t* a16 = sam.make<uint16_t>(kSamTokens * kSamDim);
            uint16_t* win16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            float* qkv32 = sam.make<float>(kMaxTok * 3 * kSamDim);
            uint16_t* q16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            uint16_t* k16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            uint16_t* v16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            uint16_t* out16 = sam.make<uint16_t>(kMaxTok * kSamDim);
            float* tmp32 = sam.make<float>(kMaxTok * kSamDim);
            float* mlp32 = sam.make<float>(kSamTokens * kSamMlpDim);
            uint16_t* mlp16 = sam.make<uint16_t>(kSamTokens * kSamMlpDim);
            // Decomposed 2D relative position scratch: max of window (100*12*196*14 = 3.29M) and 1-head global (16384*128 = 2.10M).
            constexpr int64_t kRelElems = std::max<int64_t>(kSamWinCount * kSamHeads * kSamWinTokens * kSamWin,
                                                            kSamTokens * kSamGrid);
            float* d_rel_h = sam.make<float>(kRelElems);
            float* d_rel_w = sam.make<float>(kRelElems);

            for (int i = 0; i < 12; ++i) {
                DevScope blk(s);
                const std::string p = "model.sam_model.blocks." + std::to_string(i) + ".";
                const bool is_global = (i == 2 || i == 5 || i == 8 || i == 11);

                const float* n1_w = blk.load_vec32(st, p + "norm1.weight");
                const float* n1_b = blk.load_vec32(st, p + "norm1.bias");
                const uint16_t* qkv_w = blk.load_mat16(st, p + "attn.qkv.weight");
                const float* qkv_b = blk.load_vec32(st, p + "attn.qkv.bias");
                const uint16_t* proj_w = blk.load_mat16(st, p + "attn.proj.weight");
                const float* proj_b = blk.load_vec32(st, p + "attn.proj.bias");

                const std::vector<float> rph_raw = st.f32(p + "attn.rel_pos_h");
                const std::vector<float> rpw_raw = st.f32(p + "attn.rel_pos_w");
                const float* rp_h = is_global
                    ? blk.upload_f32(linear_1d_f32(rph_raw.data(), 127, 255, kSamHeadDim))
                    : blk.upload_f32(rph_raw);
                const float* rp_w = is_global
                    ? blk.upload_f32(linear_1d_f32(rpw_raw.data(), 127, 255, kSamHeadDim))
                    : blk.upload_f32(rpw_raw);

                qi_layer_norm16(x32, n1_w, n1_b, kSamTokens, kSamDim, 1e-6f, a16, s);

                if (!is_global) {
                    sam_window_partition16(a16, win16, s);
                    gemm.f16(win16, qkv_w, qkv32, kMaxTok, 3 * kSamDim, kSamDim);
                    split_qkv_bias16(qkv32, qkv_b, kMaxTok, kSamDim, q16, k16, v16, s);
                    sam_decomposed_rel_pos(q16, kSamDim, kSamWinTokens * kSamDim, rp_h, rp_w,
                                           kSamWinCount, 0, kSamHeads, kSamWin, kSamWin, d_rel_h, d_rel_w, s);
                    QiSdpa sdpa{};
                    sdpa.q = q16;
                    sdpa.k = k16;
                    sdpa.v = v16;
                    sdpa.out = out16;
                    sdpa.batch = kSamWinCount;
                    sdpa.heads = kSamHeads;
                    sdpa.lq = kSamWinTokens;
                    sdpa.lk = kSamWinTokens;
                    sdpa.hd = kSamHeadDim;
                    sdpa.q_row = sdpa.k_row = sdpa.v_row = sdpa.o_row = kSamDim;
                    sdpa.q_batch = sdpa.k_batch = sdpa.v_batch = sdpa.o_batch = kSamWinTokens * kSamDim;
                    sdpa.scale = 1.0f / 8.0f;
                    sdpa.rel_h = d_rel_h;
                    sdpa.rel_w = d_rel_w;
                    sdpa.rel_h_dim = kSamWin;
                    sdpa.rel_w_dim = kSamWin;
                    qi_sdpa_ex(sdpa, s);
                    gemm.f16(out16, proj_w, tmp32, kMaxTok, kSamDim, kSamDim);
                    qi_bias_add(tmp32, proj_b, kMaxTok, kSamDim, s);
                    sam_window_unpartition_add(tmp32, x32, s);
                } else {
                    gemm.f16(a16, qkv_w, qkv32, kSamTokens, 3 * kSamDim, kSamDim);
                    split_qkv_bias16(qkv32, qkv_b, kSamTokens, kSamDim, q16, k16, v16, s);
                    // Head-by-head online decomposed 2D relative position attention: only 16 MiB rel_h/rel_w scratch.
                    for (int64_t h_idx = 0; h_idx < kSamHeads; ++h_idx) {
                        sam_decomposed_rel_pos(q16, kSamDim, kSamTokens * kSamDim, rp_h, rp_w,
                                               1, h_idx, 1, kSamGrid, kSamGrid, d_rel_h, d_rel_w, s);
                        QiSdpa sdpa{};
                        sdpa.q = q16 + h_idx * kSamHeadDim;
                        sdpa.k = k16 + h_idx * kSamHeadDim;
                        sdpa.v = v16 + h_idx * kSamHeadDim;
                        sdpa.out = out16 + h_idx * kSamHeadDim;
                        sdpa.batch = 1;
                        sdpa.heads = 1;
                        sdpa.lq = kSamTokens;
                        sdpa.lk = kSamTokens;
                        sdpa.hd = kSamHeadDim;
                        sdpa.q_row = sdpa.k_row = sdpa.v_row = sdpa.o_row = kSamDim;
                        sdpa.scale = 1.0f / 8.0f;
                        sdpa.rel_h = d_rel_h;
                        sdpa.rel_w = d_rel_w;
                        sdpa.rel_h_dim = kSamGrid;
                        sdpa.rel_w_dim = kSamGrid;
                        qi_sdpa_ex(sdpa, s);
                    }
                    gemm.f16(out16, proj_w, tmp32, kSamTokens, kSamDim, kSamDim);
                    qi_bias_add(tmp32, proj_b, kSamTokens, kSamDim, s);
                    kernels::add_inplace(x32, tmp32, kSamTokens * kSamDim, s);
                }

                // MLP: norm2 -> lin1 -> exact GELU -> lin2 -> residual add.
                const float* n2_w = blk.load_vec32(st, p + "norm2.weight");
                const float* n2_b = blk.load_vec32(st, p + "norm2.bias");
                const uint16_t* l1_w = blk.load_mat16(st, p + "mlp.lin1.weight");
                const float* l1_b = blk.load_vec32(st, p + "mlp.lin1.bias");
                const uint16_t* l2_w = blk.load_mat16(st, p + "mlp.lin2.weight");
                const float* l2_b = blk.load_vec32(st, p + "mlp.lin2.bias");

                qi_layer_norm16(x32, n2_w, n2_b, kSamTokens, kSamDim, 1e-6f, a16, s);
                gemm.f16(a16, l1_w, mlp32, kSamTokens, kSamMlpDim, kSamDim);
                qi_bias_add(mlp32, l1_b, kSamTokens, kSamMlpDim, s);
                qi_gelu_erf16(mlp32, kSamTokens * kSamMlpDim, mlp16, s);
                gemm.f16(mlp16, l2_w, tmp32, kSamTokens, kSamDim, kSamMlpDim);
                qi_bias_add(tmp32, l2_b, kSamTokens, kSamDim, s);
                kernels::add_inplace(x32, tmp32, kSamTokens * kSamDim, s);
            }

            // Neck & 4x Downsample (x32 is already NHWC [128, 128, 768]):
            //   neck.0: Conv1x1(768->256) -> neck.1: LN2d(256) -> neck.2: Conv3x3(256->256, p=1) ->
            //   neck.3: LN2d(256) -> net_2: Conv3x3(256->512, s=2, p=1) -> net_3: Conv3x3(512->1024, s=2, p=1)
            DevScope neck(s);
            const uint16_t* n0_w = neck.upload_f16(conv_oihw_to_ohwi16(st.f32("model.sam_model.neck.0.weight"), 256, 768, 1, 1));
            const float* n1_w = neck.load_vec32(st, "model.sam_model.neck.1.weight");
            const float* n1_b = neck.load_vec32(st, "model.sam_model.neck.1.bias");
            const uint16_t* n2_w = neck.upload_f16(conv_oihw_to_ohwi16(st.f32("model.sam_model.neck.2.weight"), 256, 256, 3, 3));
            const float* n3_w = neck.load_vec32(st, "model.sam_model.neck.3.weight");
            const float* n3_b = neck.load_vec32(st, "model.sam_model.neck.3.bias");
            const uint16_t* ds2_w = neck.upload_f16(conv_oihw_to_ohwi16(st.f32("model.sam_model.net_2.weight"), 512, 256, 3, 3));
            const uint16_t* ds3_w = neck.upload_f16(conv_oihw_to_ohwi16(st.f32("model.sam_model.net_3.weight"), 1024, 512, 3, 3));

            float* buf32 = neck.make<float>(kSamTokens * 256);
            uint16_t* buf16 = neck.make<uint16_t>(kSamTokens * 256);
            uint16_t* imcol = neck.make<uint16_t>(kSamTokens * 256 * 9);   // 72 MiB

            qi_f32_to_f16(x32, kSamTokens * kSamDim, a16, s);
            gemm.f16(a16, n0_w, buf32, kSamTokens, 256, 768);
            qi_layer_norm16(buf32, n1_w, n1_b, kSamTokens, 256, 1e-6f, buf16, s);

            qi_im2col16(buf16, 1, 128, 128, 256, 1, 3, 1, 1, 128, 128, 0, kSamTokens, imcol, s);
            gemm.f16(imcol, n2_w, buf32, kSamTokens, 256, 2304);
            qi_layer_norm16(buf32, n3_w, n3_b, kSamTokens, 256, 1e-6f, buf16, s);

            // net_2: [128, 128, 256] -> [64, 64, 512]
            qi_im2col16(buf16, 1, 128, 128, 256, 1, 3, 2, 1, 64, 64, 0, 4096, imcol, s);
            gemm.f16(imcol, ds2_w, buf32, 4096, 512, 2304);
            qi_f32_to_f16(buf32, int64_t{4096} * 512, buf16, s);

            // net_3: [64, 64, 512] -> [32, 32, 1024] == [1024, 1024]
            qi_im2col16(buf16, 1, 64, 64, 512, 1, 3, 2, 1, 32, 32, 0, 1024, imcol, s);
            gemm.f16(imcol, ds3_w, sam_out32, 1024, kClipDim, 4608);
        }
        // Stage 1A VRAM is now released except sam_out32 (4 MiB).
        if (stats != nullptr) {
            stats->sam_s = seconds_since(t_sam);
            stats->sam_l2 = vec_l2_gpu(sam_out32, 1024 * kClipDim, s);
        }

        // =====================================================================
        // Stage 1B: CLIP-L (`model.vision_model.*`) via shared ImageVitRunner
        // =====================================================================
        const auto t_clip = Clock::now();
        float* clip_out32 = shared_scope.make<float>(kClipTokens * kClipDim);
        {
            DevScope clip(s);
            const float* cls_d = clip.load_vec32(st, "model.vision_model.embeddings.class_embedding");
            // Interpolate position_embedding.weight [257, 1024]: keep [0], bicubic-aa [1:] 16x16 -> 32x32.
            const std::vector<float> pos_raw = st.f32("model.vision_model.embeddings.position_embedding.weight");
            if (pos_raw.size() != static_cast<size_t>(257 * kClipDim))
                throw std::runtime_error(std::string(kWhat) + ": unexpected CLIP position_embedding shape");
            std::vector<float> pos_full(static_cast<size_t>(kClipTokens * kClipDim));
            std::memcpy(pos_full.data(), pos_raw.data(), static_cast<size_t>(kClipDim) * sizeof(float));
            const std::vector<float> pos_grid =
                bicubic_aa_nhwc(pos_raw.data() + kClipDim, 16, 16, 32, 32, kClipDim);
            std::memcpy(pos_full.data() + kClipDim, pos_grid.data(), pos_grid.size() * sizeof(float));
            const float* pos_d = clip.upload_f32(pos_full);

            const float* pre_w = clip.load_vec32(st, "model.vision_model.pre_layrnorm.weight");
            const float* pre_b = clip.load_vec32(st, "model.vision_model.pre_layrnorm.bias");

            build_clip_input(cls_d, sam_out32, pos_d, clip_out32, s);
            qi_layer_norm_f32(clip_out32, pre_w, pre_b, kClipTokens, kClipDim, 1e-5f, clip_out32, s);

            ImageVitConfig cfg;
            cfg.hidden = kClipDim;
            cfg.heads = kClipHeads;
            cfg.head_dim = kClipDim / kClipHeads;
            cfg.inter = kClipMlpDim;
            cfg.eps = 1e-5f;
            cfg.norm = VitNormKind::layer_norm;
            cfg.mlp = VitMlpKind::quick_gelu;
            cfg.rope = VitRopeKind::none;
            cfg.qkv_fused = true;

            ImageVitRunner runner;
            if (!runner.init(cfg, &gemm, s, err)) {
                if (own_stream != nullptr) gpu::stream_destroy(own_stream);
                return false;
            }
            runner.ensure_scratch(kClipTokens);

            // Load and run CLIP-L blocks one by one to keep peak VRAM minimal (~75 MiB vs ~605 MiB).
            for (int i = 0; i < 24; ++i) {
                DevScope blk_scope(s);
                const std::string p = "model.vision_model.transformer.layers." + std::to_string(i) + ".";
                ImageVitBlock blk;
                blk.norm1.w = blk_scope.load_vec32(st, p + "layer_norm1.weight");
                blk.norm1.b = blk_scope.load_vec32(st, p + "layer_norm1.bias");
                blk.norm2.w = blk_scope.load_vec32(st, p + "layer_norm2.weight");
                blk.norm2.b = blk_scope.load_vec32(st, p + "layer_norm2.bias");
                blk.qkv = blk_scope.load_vit_lin(st, p + "self_attn.qkv_proj");
                blk.o = blk_scope.load_vit_lin(st, p + "self_attn.out_proj");
                blk.fc1 = blk_scope.load_vit_lin(st, p + "mlp.fc1");
                blk.fc2 = blk_scope.load_vit_lin(st, p + "mlp.fc2");
                runner.run_block(blk, clip_out32, kClipTokens);
            }
            runner.drop_scratch();
        }
        if (stats != nullptr) {
            stats->clip_s = seconds_since(t_clip);
            stats->clip_l2 = vec_l2_gpu(clip_out32, kClipTokens * kClipDim, s);
        }

        // =====================================================================
        // Stage 1C: Concat [CLIP[1:], SAM], Linear Projector, 2D newline + sep
        // =====================================================================
        const auto t_proj = Clock::now();
        std::vector<float> proj_host(static_cast<size_t>(1024 * kProjDim));
        {
            DevScope proj(s);
            uint16_t* cat16 = proj.make<uint16_t>(int64_t{1024} * 2 * kClipDim);
            concat_clip_sam16(clip_out32, sam_out32, cat16, s);

            const uint16_t* pw = proj.load_mat16(st, "model.projector.layers.weight");
            const float* pb = proj.load_vec32(st, "model.projector.layers.bias");
            float* proj32 = proj.make<float>(1024 * kProjDim);
            gemm.f16(cat16, pw, proj32, 1024, kProjDim, 2 * kClipDim);
            qi_bias_add(proj32, pb, 1024, kProjDim, s);
            gpu::stream_sync(s);
            if (!gpu::copy(proj_host.data(), proj32, proj_host.size() * sizeof(float)))
                throw std::runtime_error(std::string(kWhat) + ": copy projector output failed: " + gpu::last_error());
        }
        shared_scope.release();
        gpu::stream_sync(s);

        // Interleave image_newline after each 32-token row and append view_seperator -> [1057, 1280].
        const std::vector<float> newline = st.f32("model.image_newline");
        const std::vector<float> sep = st.f32("model.view_seperator");
        if (newline.size() != static_cast<size_t>(kProjDim) || sep.size() != static_cast<size_t>(kProjDim))
            throw std::runtime_error(std::string(kWhat) + ": unexpected image_newline/view_seperator size");

        out_embeds.resize(static_cast<size_t>(kVisTokens * kProjDim));
        int64_t dst_row = 0;
        for (int64_t r = 0; r < 32; ++r) {
            std::memcpy(out_embeds.data() + static_cast<size_t>(dst_row * kProjDim),
                        proj_host.data() + static_cast<size_t>(r * 32 * kProjDim),
                        static_cast<size_t>(32 * kProjDim) * sizeof(float));
            dst_row += 32;
            std::memcpy(out_embeds.data() + static_cast<size_t>(dst_row * kProjDim),
                        newline.data(), static_cast<size_t>(kProjDim) * sizeof(float));
            dst_row += 1;
        }
        std::memcpy(out_embeds.data() + static_cast<size_t>(dst_row * kProjDim),
                    sep.data(), static_cast<size_t>(kProjDim) * sizeof(float));

        if (stats != nullptr) {
            stats->proj_s = seconds_since(t_proj);
            double acc_p = 0.0, acc_v = 0.0;
            for (float v : proj_host) acc_p += static_cast<double>(v) * static_cast<double>(v);
            for (float v : out_embeds) acc_v += static_cast<double>(v) * static_cast<double>(v);
            stats->proj_l2 = std::sqrt(acc_p);
            stats->vis_l2 = std::sqrt(acc_v);
        }

        if (own_stream != nullptr) {
            gpu::stream_sync(own_stream);
            gpu::stream_destroy(own_stream);
        }
        encode_s = seconds_since(t_total);
        return true;
    } catch (const std::exception& e) {
        if (own_stream != nullptr) {
            gpu::stream_sync(own_stream);
            gpu::stream_destroy(own_stream);
        }
        err = e.what();
        return false;
    }
}

}  // namespace strata::image
