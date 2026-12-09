// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_vae.cpp - see include/strata/image/p_h3_image_vae.hpp.
#include "strata/image/p_h3_image_vae.hpp"

#include "dit_rows.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/moss_pipeline.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/qi_sdpa_ex.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/qk_norm_rope.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;

namespace p_h3_image_vae_detail {

constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImageNetStd[3] = {0.229f, 0.224f, 0.225f};

constexpr float kDefaultLatentsMean[24] = {
    0.858090341091156f,  -0.9606591463088989f, 1.0661640167236328f,  -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f,  0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f,  -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

constexpr float kDefaultLatentsStd[24] = {
    1.2223774194717407f, 1.2767263650894165f, 1.68317747116088865f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f,  0.96531379222869875f, 1.05698859691619875f,
    0.841948926448822f,  0.7729952931404114f, 1.8955937623977661f,  0.946841835975647f,
    0.7996809482574463f, 0.44988900423049925f, 0.7197399735450745f, 0.69362932443618775f,
    2.961095094680786f,  2.7694199085235595f, 3.0496184825897215f,  2.1088054180145265f,
    3.276226282119751f,  3.1627357006073f,    2.28168129920959475f, 2.6127843856811525f,
};

constexpr double kPi = 3.14159265358979323846;

inline int64_t perm_qkv_row(int64_t dst) {
    // dst = (qkv * 32 + h) * 64 + d  <-  src = (h * 3 + qkv) * 64 + d
    const int64_t d = dst % PH3ImageVae::kDecHeadDim;
    const int64_t qh = dst / PH3ImageVae::kDecHeadDim;
    const int64_t qkv = qh / PH3ImageVae::kDecHeads;
    const int64_t h = qh % PH3ImageVae::kDecHeads;
    return (h * 3 + qkv) * PH3ImageVae::kDecHeadDim + d;
}

void regular256_host(float* v, int64_t K) {
    float tmp[256];
    for (int64_t g = 0; g < K; g += 256) {
        float* t = v + g;
        for (int stride = 64; stride >= 1; stride /= 4) {
            for (int lid = 0; lid < 256; ++lid) {
                const int i = (lid / stride) % 4;
                const int first = lid - i * stride;
                float sum = 0.f;
                for (int j = 0; j < 4; ++j)
                    sum += (i + j == 3) ? -t[first + j * stride] : t[first + j * stride];
                tmp[lid] = sum;
            }
            std::memcpy(t, tmp, sizeof tmp);
        }
        for (int j = 0; j < 256; ++j) t[j] *= (1.f / 16.f);
    }
}

void read_f32_vec(const ComfyQuantFile& f, const std::string& name, std::vector<float>& out) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) throw std::runtime_error("image engine (P-H3-Image VAE): missing tensor " + name);
    out.resize(static_cast<size_t>(t->elements()));
    if (t->dtype == "F32") {
        f.f32(name, out.data());
    } else if (t->dtype == "BF16") {
        f.bf16(name, out.data());
    } else if (t->dtype == "F16") {
        const uint8_t* raw = nullptr;
        uint64_t bytes = 0;
        std::string err;
        if (!f.raw(name, raw, bytes, err)) throw std::runtime_error(err);
        const auto* h = reinterpret_cast<const uint16_t*>(raw);
        for (int64_t i = 0; i < t->elements(); ++i) out[static_cast<size_t>(i)] = kernels::f32_from_f16(h[i]);
    } else {
        throw std::runtime_error("image engine (P-H3-Image VAE): unsupported dtype " + t->dtype + " for " + name);
    }
}

float* up_f32(const std::vector<float>& v, std::vector<void*>& allocs, uint64_t& held, const char* what) {
    float* d = alloc<float>(allocs, static_cast<int64_t>(v.size()), what);
    const size_t bytes = v.size() * sizeof(float);
    if (!gpu::copy(d, v.data(), bytes))
        throw std::runtime_error(std::string(what) + ": upload failed: " + gpu::last_error());
    held += bytes;
    return d;
}

uint16_t* up_f16_from_f32(const std::vector<float>& v, std::vector<void*>& allocs, uint64_t& held, const char* what) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = kernels::f16_from_f32(std::clamp(v[i], -65504.f, 65504.f));
    uint16_t* d = alloc<uint16_t>(allocs, static_cast<int64_t>(h.size()), what);
    const size_t bytes = h.size() * sizeof(uint16_t);
    if (!gpu::copy(d, h.data(), bytes))
        throw std::runtime_error(std::string(what) + ": upload failed: " + gpu::last_error());
    held += bytes;
    return d;
}

// ComfyUI MiniMaxH3VideoVAE::split_tiles (exact match to vae.py lines 686-708).
struct TilePlan {
    std::vector<int64_t> idx;
    std::vector<int64_t> len;
    std::vector<int64_t> overlap;
};

TilePlan split_tiles(int64_t input_len, int64_t tile_size, int64_t overlap_min, int64_t ratio) {
    TilePlan p;
    if (tile_size >= input_len) {
        p.idx = {0};
        p.len = {input_len};
        return p;
    }
    int64_t N = (input_len + tile_size - 1) / tile_size;
    std::vector<int64_t> overlaps;
    int64_t remaining = 0;
    for (;;) {
        overlaps.assign(static_cast<size_t>(N - 1), overlap_min);
        remaining = tile_size * N - overlap_min * (N - 1) - input_len;
        if (remaining < 0) ++N;
        else break;
    }
    const int64_t rem_units = remaining / ratio;
    for (int64_t i = 0; i < rem_units; ++i) overlaps[static_cast<size_t>(i % (N - 1))] += ratio;
    p.idx.push_back(0);
    for (int64_t i = 0; i < N - 1; ++i) p.idx.push_back(p.idx.back() + tile_size - overlaps[static_cast<size_t>(i)]);
    p.len.assign(static_cast<size_t>(N), tile_size);
    p.overlap = std::move(overlaps);
    return p;
}

// Blend CHW tile B onto the tail of A along dim (1=height, 2=width) matching vae.py blend().
void blend_chw(const std::vector<float>& a, int64_t C, int64_t ah, int64_t aw, const std::vector<float>& b, int64_t bh,
               int64_t bw, int64_t extent, bool along_h, std::vector<float>& out) {
    out = b;
    if (along_h) {
        const int64_t ext = std::min({ah, bh, extent});
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t y = 0; y < ext; ++y) {
                const float wb = static_cast<float>(y) / static_cast<float>(ext);
                const float wa = 1.f - wb;
                const float* ra = a.data() + (c * ah + (ah - ext + y)) * aw;
                float* rb = out.data() + (c * bh + y) * bw;
                for (int64_t x = 0; x < bw; ++x) rb[x] = ra[x] * wa + rb[x] * wb;
            }
        }
    } else {
        const int64_t ext = std::min({aw, bw, extent});
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t y = 0; y < bh; ++y) {
                const float* ra = a.data() + (c * ah + y) * aw + (aw - ext);
                float* rb = out.data() + (c * bh + y) * bw;
                for (int64_t x = 0; x < ext; ++x) {
                    const float wb = static_cast<float>(x) / static_cast<float>(ext);
                    const float wa = 1.f - wb;
                    rb[x] = ra[x] * wa + rb[x] * wb;
                }
            }
        }
    }
}

// Reflect index helper matching PyTorch F.pad(..., mode="reflect") for 1-pixel borders.
inline int32_t reflect_idx(int32_t p, int32_t n) {
    if (n <= 1) return 0;
    if (p < 0) return -p;
    if (p >= n) return 2 * n - 2 - p;
    return p;
}

// GroupNorm(32, eps=1e-6) + SiLU on batched HWC [B][H*W][C] FP32 -> [B][H*W][C] FP16 directly (halves memory traffic
// into the following 3x3 im2col and eliminates per-tap F32->F16 conversion).
void group_norm_silu_hwc_f16_batched(const float* in, const float* w, const float* b, int64_t B, int64_t HW, int64_t C,
                                     uint16_t* out16, void* s) {
    constexpr int64_t kGroups = 32;
    constexpr int64_t kWG = 256;
    const int64_t gch = C / kGroups;
    const int64_t gn = HW * gch;
    q_of(s).parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(B * kGroups * kWG)), sycl::range<1>(kWG)),
        [=](sycl::nd_item<1> it) {
            const int64_t gid = static_cast<int64_t>(it.get_group_linear_id());
            const int64_t bi = gid / kGroups;
            const int64_t g = gid - bi * kGroups;
            const int64_t lane = static_cast<int64_t>(it.get_local_linear_id());
            const int64_t c0 = g * gch;
            const float* tin = in + bi * HW * C;
            uint16_t* tout = out16 + bi * HW * C;
            float sum = 0.f, sq = 0.f;
            for (int64_t idx = lane; idx < gn; idx += kWG) {
                const int64_t p = idx / gch, dc = idx - p * gch;
                const float v = tin[p * C + c0 + dc];
                sum += v;
                sq += v * v;
            }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            sq = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
            const float mean = sum / static_cast<float>(gn);
            const float var = sycl::fmax(0.f, sq / static_cast<float>(gn) - mean * mean);
            const float inv = 1.f / sycl::sqrt(var + 1e-6f);
            for (int64_t idx = lane; idx < gn; idx += kWG) {
                const int64_t p = idx / gch, dc = idx - p * gch;
                const int64_t c = c0 + dc;
                const float y = (tin[p * C + c] - mean) * inv * w[c] + b[c];
                const float sv = y / (1.f + sycl::exp(-y));
                tout[p * C + c] = dit_rows::f16_from_f32(sycl::clamp(sv, -65504.f, 65504.f));
            }
        });
}

// 3x3 im2col from FP16 HWC [B, H, W, Cin] -> FP16 [B * Ho * Wo, 9 * Cin]: 3D grid avoids 64-bit integer divisions and
// coalesces channel loads/stores across all 9 taps per thread.
void im2col_3x3_f16_to_f16_batched(const uint16_t* in16, int64_t B, int64_t H, int64_t W, int64_t Cin, int64_t stride,
                                   int64_t pad_tl, uint16_t* out16, void* s) {
    const int32_t hi = static_cast<int32_t>(H), wi = static_cast<int32_t>(W);
    const int32_t ho = stride == 1 ? hi : hi / 2;
    const int32_t wo = stride == 1 ? wi : wi / 2;
    const int32_t st = static_cast<int32_t>(stride), ptl = static_cast<int32_t>(pad_tl);
    const int64_t hw_in = H * W;
    const int64_t k9 = 9 * Cin;
    q_of(s).parallel_for(
        sycl::range<3>(static_cast<size_t>(B * ho), static_cast<size_t>(wo), static_cast<size_t>(Cin)),
        [=](sycl::id<3> id) {
            const int32_t boy = static_cast<int32_t>(id[0]);
            const int32_t ox = static_cast<int32_t>(id[1]);
            const int64_t ci = static_cast<int64_t>(id[2]);
            const int32_t bi = boy / ho;
            const int32_t oy = boy - bi * ho;
            const uint16_t* tin = in16 + static_cast<int64_t>(bi) * hw_in * Cin + ci;
            uint16_t* dst = out16 + (static_cast<int64_t>(boy) * wo + ox) * k9 + ci;
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int32_t iy = reflect_idx(oy * st + ky - ptl, hi);
                const uint16_t* row = tin + static_cast<int64_t>(iy) * wi * Cin;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    const int32_t ix = reflect_idx(ox * st + kx - ptl, wi);
                    dst[(ky * 3 + kx) * Cin] = row[static_cast<int64_t>(ix) * Cin];
                }
            }
        });
}

// 3x3 im2col from FP32 HWC [B, H, W, Cin] -> FP16 [B * Ho * Wo, 9 * Cin] (for conv_in and downsamples).
void im2col_3x3_f32_to_f16_batched(const float* in, int64_t B, int64_t H, int64_t W, int64_t Cin, int64_t stride,
                                   int64_t pad_tl, uint16_t* out16, void* s) {
    const int32_t hi = static_cast<int32_t>(H), wi = static_cast<int32_t>(W);
    const int32_t ho = stride == 1 ? hi : hi / 2;
    const int32_t wo = stride == 1 ? wi : wi / 2;
    const int32_t st = static_cast<int32_t>(stride), ptl = static_cast<int32_t>(pad_tl);
    const int64_t hw_in = H * W;
    const int64_t k9 = 9 * Cin;
    q_of(s).parallel_for(
        sycl::range<3>(static_cast<size_t>(B * ho), static_cast<size_t>(wo), static_cast<size_t>(Cin)),
        [=](sycl::id<3> id) {
            const int32_t boy = static_cast<int32_t>(id[0]);
            const int32_t ox = static_cast<int32_t>(id[1]);
            const int64_t ci = static_cast<int64_t>(id[2]);
            const int32_t bi = boy / ho;
            const int32_t oy = boy - bi * ho;
            const float* tin = in + static_cast<int64_t>(bi) * hw_in * Cin + ci;
            uint16_t* dst = out16 + (static_cast<int64_t>(boy) * wo + ox) * k9 + ci;
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int32_t iy = reflect_idx(oy * st + ky - ptl, hi);
                const float* row = tin + static_cast<int64_t>(iy) * wi * Cin;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    const int32_t ix = reflect_idx(ox * st + kx - ptl, wi);
                    const float v = sycl::clamp(row[static_cast<int64_t>(ix) * Cin], -65504.f, 65504.f);
                    dst[(ky * 3 + kx) * Cin] = dit_rows::f16_from_f32(v);
                }
            }
        });
}

void f32_to_f16_clamped(const float* in, uint16_t* out16, int64_t n, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) {
        out16[id[0]] = dit_rows::f16_from_f32(sycl::clamp(in[id[0]], -65504.f, 65504.f));
    });
}

void add_f32_inplace(float* a, const float* b, int64_t n, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { a[id[0]] += b[id[0]]; });
}

void conv_gemm_f16_direct(const uint16_t* in16, const uint16_t* w16, const float* bias, int64_t rows, int64_t Cout,
                          int64_t K, float* out_f32, prefill::Gemm& gemm, void* s, bool half_sums = true) {
    gemm.f16(in16, w16, out_f32, rows, Cout, K, Cout, half_sums);
    if (bias != nullptr) qi_bias_add(out_f32, bias, rows, Cout, s);
}

// Extract kt=2 slice of [Cout][Cin][3][3][3] conv weight directly from raw safetensors bytes -> [Cout][9 * Cin] FP16.
uint16_t* load_conv3d_kt2_f16(const ComfyQuantFile& f, const std::string& name, int64_t Cout, int64_t Cin,
                              std::vector<void*>& allocs, uint64_t& held, const char* what) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) throw std::runtime_error("image engine (P-H3-Image VAE): missing tensor " + name);
    if (t->elements() != Cout * Cin * 27)
        throw std::runtime_error("image engine (P-H3-Image VAE): unexpected 3D conv weight shape for " + name);
    const uint8_t* raw = nullptr;
    uint64_t raw_bytes = 0;
    std::string err;
    if (!f.raw(name, raw, raw_bytes, err)) throw std::runtime_error(err);
    const bool is_f32 = (t->dtype == "F32");
    const bool is_bf16 = (t->dtype == "BF16");
    const bool is_f16 = (t->dtype == "F16");
    if (!is_f32 && !is_bf16 && !is_f16)
        throw std::runtime_error("image engine (P-H3-Image VAE): unsupported dtype " + t->dtype + " for " + name);

    std::vector<uint16_t> h(static_cast<size_t>(Cout * 9 * Cin));
    const int nt = (Cout < 32) ? 1 : std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
    auto work = [&](int tid) {
        const auto* rf = reinterpret_cast<const float*>(raw);
        const auto* r16 = reinterpret_cast<const uint16_t*>(raw);
        for (int64_t co = tid; co < Cout; co += nt) {
            for (int64_t ci = 0; ci < Cin; ++ci) {
                const int64_t src_off = ((co * Cin + ci) * 3 + 2) * 9;
                if (is_f32) {
                    const float* src = rf + src_off;
                    for (int64_t tap = 0; tap < 9; ++tap)
                        h[static_cast<size_t>((co * 9 + tap) * Cin + ci)] =
                            kernels::f16_from_f32(std::clamp(src[tap], -65504.f, 65504.f));
                } else if (is_bf16) {
                    const uint16_t* src = r16 + src_off;
                    for (int64_t tap = 0; tap < 9; ++tap)
                        h[static_cast<size_t>((co * 9 + tap) * Cin + ci)] =
                            kernels::f16_from_f32(std::clamp(kernels::f32_from_bf16(src[tap]), -65504.f, 65504.f));
                } else {
                    const uint16_t* src = r16 + src_off;
                    for (int64_t tap = 0; tap < 9; ++tap) h[static_cast<size_t>((co * 9 + tap) * Cin + ci)] = src[tap];
                }
            }
        }
    };
    if (nt <= 1) {
        work(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nt - 1));
        for (int ti = 1; ti < nt; ++ti) th.emplace_back(work, ti);
        work(0);
        for (std::thread& x : th) x.join();
    }
    uint16_t* d = alloc<uint16_t>(allocs, static_cast<int64_t>(h.size()), what);
    const size_t bytes = h.size() * sizeof(uint16_t);
    if (!gpu::copy(d, h.data(), bytes))
        throw std::runtime_error(std::string(what) + ": upload failed: " + gpu::last_error());
    held += bytes;
    return d;
}

// Batched ViT decoder helpers (W8A8 Regular Hadamard 256 fused 1-pass input quantization + deferred DitOut readers).
struct VaeRmsI8Reg {
    static constexpr bool kRms = true, kKeep = false, kRegular = true;
    const float* x;
    const float* w;
    int64_t C;
    float eps;
    float raw(int64_t t, int64_t c) const { return x[t * C + c]; }
    template <int W> void raw_w(int64_t t, int64_t c, float* o) const {
        const Packed<float, W> fv = *reinterpret_cast<const Packed<float, W>*>(x + t * C + c);
        for (int p = 0; p < W; ++p) o[p] = fv.v[p];
    }
    void keep(int64_t, int64_t, float) const {}
    float inv(float ss) const { return 1.f / sycl::sqrt(ss / static_cast<float>(C) + eps); }
    float out(int64_t, int64_t c, float v, float iv) const { return v * iv * w[c]; }
    template <int W> void out_w(int64_t, int64_t c, float* v, float iv) const {
        const Packed<float, W> wv = *reinterpret_cast<const Packed<float, W>*>(w + c);
        for (int p = 0; p < W; ++p) v[p] = v[p] * iv * wv.v[p];
    }
};

struct VaeSwiGluI8Vec {
    static constexpr bool kRms = false, kKeep = false, kRegular = true;
    DitOut g;
    int64_t F;
    float raw(int64_t t, int64_t c) const { return kernels::rows16::swiglu(g.at(t, c), g.at(t, c + F)); }
    template <int W> void raw_w(int64_t t, int64_t c, float* o) const {
        float a[W], b[W];
        g.at_w<W>(t, c, a);
        g.at_w<W>(t, c + F, b);
        for (int p = 0; p < W; ++p) o[p] = kernels::rows16::swiglu(a[p], b[p]);
    }
    void keep(int64_t, int64_t, float) const {}
    float inv(float) const { return 1.f; }
};

struct VaePeriodicTables {
    static constexpr bool on = true;
    const float *cos, *sin;
    int64_t period, half;
    auto row(int64_t t) const {
        const int64_t r = t % period;
        const float *c0 = cos + r * half, *s0 = sin + r * half;
        return [c0, s0](int64_t j, float& c, float& s) {
            c = c0[j];
            s = s0[j];
        };
    }
};

struct VaeQkvOutIn {
    DitOut qkv;
    int64_t inner, hd;
    auto head(int which, int64_t t, int64_t h) const {
        return qkv.row(t, static_cast<int64_t>(which) * inner + h * hd);
    }
};

void ls_add_f32_out(float* x, const DitOut& y, const float* ls, int64_t M, int64_t C, void* s) {
    if (M <= 0) return;
    if (C % 4 == 0) {
        const int64_t cw = C / 4;
        q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(M * cw)), [=](sycl::id<1> id) {
            const int64_t idx = static_cast<int64_t>(id[0]);
            const int64_t t = idx / cw, c = (idx - t * cw) * 4;
            float yv[4];
            y.at_w<4>(t, c, yv);
            auto* xp = reinterpret_cast<Packed<float, 4>*>(x + t * C + c);
            Packed<float, 4> xv = *xp;
            const Packed<float, 4> lv = *reinterpret_cast<const Packed<float, 4>*>(ls + c);
            for (int p = 0; p < 4; ++p) xv.v[p] += lv.v[p] * yv[p];
            *xp = xv;
        });
        return;
    }
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(M * C)), [=](sycl::id<1> id) {
        const int64_t idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / C, c = idx - t * C;
        x[idx] += ls[c] * y.at(t, c);
    });
}

void scatter_tile_embed(const float* emb, const float* bias, const float* reg_tok, int64_t B, int64_t N, int64_t n_reg,
                        int64_t T_tile, int64_t C, float* x32, void* s) {
    const int64_t total = B * T_tile * C;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const int64_t idx = static_cast<int64_t>(id[0]);
        const int64_t c = idx % C;
        const int64_t row = idx / C;
        const int64_t b = row / T_tile;
        const int64_t lt = row - b * T_tile;
        if (lt < N) x32[idx] = emb[(b * N + lt) * C + c] + bias[c];
        else if (lt < N + n_reg) x32[idx] = reg_tok[(lt - N) * C + c];
        else x32[idx] = 0.f;
    });
}

void gather_layer_norm16(const float* x32, const float* w, const float* b, int64_t B, int64_t N, int64_t T_tile,
                         int64_t C, float eps, uint16_t* out16, void* s) {
    constexpr int64_t kWG = 256;
    const int64_t rows = B * N;
    q_of(s).parallel_for(sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(rows * kWG)), sycl::range<1>(kWG)),
                         [=](sycl::nd_item<1> it) {
                             const int64_t row = static_cast<int64_t>(it.get_group_linear_id());
                             const int64_t lane = static_cast<int64_t>(it.get_local_linear_id());
                             const int64_t bi = row / N, lt = row - bi * N;
                             const float* xr = x32 + (bi * T_tile + lt) * C;
                             float sum = 0.f, sq = 0.f;
                             for (int64_t c = lane; c < C; c += kWG) {
                                 const float v = xr[c];
                                 sum += v;
                                 sq += v * v;
                             }
                             sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                             sq = sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>());
                             const float mean = sum / static_cast<float>(C);
                             const float var = sycl::fmax(0.f, sq / static_cast<float>(C) - mean * mean);
                             const float inv = 1.f / sycl::sqrt(var + eps);
                             uint16_t* dr = out16 + row * C;
                             for (int64_t c = lane; c < C; c += kWG) {
                                 const float y = (xr[c] - mean) * inv * w[c] + b[c];
                                 dr[c] = dit_rows::f16_from_f32(sycl::clamp(y, -65504.f, 65504.f));
                             }
                         });
}

}  // namespace p_h3_image_vae_detail

using namespace p_h3_image_vae_detail;

PH3ImageVae::~PH3ImageVae() { close(); }

void PH3ImageVae::close() {
    drop_all();
    if (copy_s_ != nullptr) {
        gpu::stream_sync(copy_s_);
        gpu::stream_destroy(copy_s_);
        copy_s_ = nullptr;
    }
    dec_meta_.clear();
    dec_small_host_.clear();
    dec_max_blk_w8_ = 0;
    dec_meta_ready_ = false;
    file_.reset();
    gemm_ok_ = false;
}

bool PH3ImageVae::open(const std::string& path, void* stream, std::string& err, bool dry) {
    try {
        close();
        s_ = stream;
        dry_ = dry;
        file_ = std::make_unique<ComfyQuantFile>();
        if (!file_->open(path, err, /*header_only=*/false)) return false;

        if (file_->tensors().find("decoder.x_embedder.weight") == nullptr) {
            err = "image engine (P-H3-Image VAE): missing decoder.x_embedder.weight in " + path;
            return false;
        }
        dec_is_int8_ = file_->has_matrix_quant("decoder.transformer_blocks.0.attn.to_qkv.weight");
        const bool w8_ok = dec_is_int8_ && strata::env_get("NO_W8A8") == nullptr && stream != nullptr &&
                           prefill::Gemm::i8_usable(stream);
        use_w8_ = !dry_ && w8_ok;

        // Read latents_mean / latents_std (present in file, fallback to vae.py constants)
        if (file_->tensors().find("latents_mean") != nullptr) read_f32_vec(*file_, "latents_mean", latents_mean_);
        else latents_mean_.assign(std::begin(kDefaultLatentsMean), std::end(kDefaultLatentsMean));
        if (file_->tensors().find("latents_std") != nullptr) read_f32_vec(*file_, "latents_std", latents_std_);
        else latents_std_.assign(std::begin(kDefaultLatentsStd), std::end(kDefaultLatentsStd));

        // Read small host post_quant_conv [24, 24, 1, 1, 1] + bias [24]
        read_f32_vec(*file_, "post_quant_conv.weight", post_quant_w_);
        read_f32_vec(*file_, "post_quant_conv.bias", post_quant_b_);

        // Estimate decoder & encoder VRAM sizes
        dec_weight_bytes_ = w8_ok ? (2314ull << 20) : (4615ull << 20);
        dec_stream_weight_bytes_ = w8_ok ? (160ull << 20) : dec_weight_bytes_;
        enc_weight_bytes_ = 360ull << 20;   // kt=2 FP16 slice (1/3 of 688 MiB F32 -> ~115 MiB weights + scratch)

        if (!dry_ && !gemm_.init(stream, 0, err)) return false;
        gemm_ok_ = !dry_;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void PH3ImageVae::drop_decoder() {
    vit_.drop_scratch();
    if (!dec_allocs_.empty()) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        if (copy_s_ != nullptr) gpu::stream_sync(copy_s_);
        for (void* p : dec_allocs_) gpu::free(p);
        dec_allocs_.clear();
    }
    dec_blocks_.clear();
    dec_held_bytes_ = 0;
    dec_loaded_ = false;
    dec_small_loaded_ = false;
    dec_small_d_ = nullptr;
    dec_stream_slots_[0] = dec_stream_slots_[1] = nullptr;
    x_emb_w16_ = proj_out_w16_ = nullptr;
    x_emb_b_ = reg_tok_ = norm_out_w_ = norm_out_b_ = proj_out_b_ = dec_ones_hd_ = rope_cos_ = rope_sin_ = nullptr;
    rope_th_ = rope_tw_ = 0;
}

void PH3ImageVae::drop_encoder() {
    if (!enc_allocs_.empty()) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : enc_allocs_) gpu::free(p);
        enc_allocs_.clear();
    }
    enc_blocks_.clear();
    enc_downs_.clear();
    enc_held_bytes_ = 0;
    enc_loaded_ = false;
    conv_in_w_ = conv_in_b_ = enc_norm_out_w_ = enc_norm_out_b_ = enc_conv_out_w_ = enc_conv_out_b_ = quant_conv_w_ =
        quant_conv_b_ = nullptr;
}

bool PH3ImageVae::ensure_dec_meta(std::string& err) {
    if (dec_meta_ready_) return true;
    try {
        dec_meta_.assign(kDecLayers, DecLayerMeta{});
        dec_small_host_.clear();
        dec_small_host_.reserve(static_cast<size_t>(kDecLayers) * 70000u);
        std::vector<float> v;
        auto push_f32 = [&](const float* src, size_t n) -> size_t {
            const size_t off = dec_small_host_.size();
            dec_small_host_.insert(dec_small_host_.end(), src, src + n);
            return off;
        };
        auto push_vec = [&](const std::string& tname) -> size_t {
            read_f32_vec(*file_, tname, v);
            return push_f32(v.data(), v.size());
        };
        size_t max_blk_w8 = 0;
        for (int i = 0; i < kDecLayers; ++i) {
            const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
            DecLayerMeta& m = dec_meta_[static_cast<size_t>(i)];
            m.n1 = push_vec(p + "norm1.weight");
            m.n2 = push_vec(p + "norm2.weight");
            m.ls1 = push_vec(p + "scale1");
            m.ls2 = push_vec(p + "scale2");

            auto inspect_q = [&](const std::string& base, bool perm, ComfyQuantMatrix& qm, size_t& b_off,
                                 size_t& s_off) {
                read_f32_vec(*file_, base + ".bias", v);
                if (perm) {
                    std::vector<float> pb(v.size());
                    for (int64_t r = 0; r < static_cast<int64_t>(v.size()); ++r)
                        pb[static_cast<size_t>(r)] = v[static_cast<size_t>(perm_qkv_row(r))];
                    v = std::move(pb);
                }
                b_off = push_f32(v.data(), v.size());
                if (!file_->matrix(base + ".weight", qm, err)) throw std::runtime_error(err);
                if (perm) {
                    std::vector<float> ps(static_cast<size_t>(qm.n));
                    for (int64_t r = 0; r < qm.n; ++r) ps[static_cast<size_t>(r)] = qm.row_scale[perm_qkv_row(r)];
                    s_off = push_f32(ps.data(), ps.size());
                } else {
                    s_off = push_f32(qm.row_scale, static_cast<size_t>(qm.n));
                }
            };
            inspect_q(p + "attn.to_qkv", true, m.qkv, m.qkv_b, m.qkv_s);
            inspect_q(p + "attn.to_out", false, m.o, m.o_b, m.o_s);
            inspect_q(p + "ff.w1", false, m.fc1, m.fc1_b, m.fc1_s);
            inspect_q(p + "ff.w2", false, m.fc2, m.fc2_b, m.fc2_s);
            m.n_qkv = static_cast<size_t>(m.qkv.n * m.qkv.k);
            m.n_o = static_cast<size_t>(m.o.n * m.o.k);
            m.n_fc1 = static_cast<size_t>(m.fc1.n * m.fc1.k);
            m.n_fc2 = static_cast<size_t>(m.fc2.n * m.fc2.k);
            m.blk_bytes = m.n_qkv + m.n_o + m.n_fc1 + m.n_fc2;
            max_blk_w8 = std::max(max_blk_w8, m.blk_bytes);
        }
        dec_max_blk_w8_ = max_blk_w8;
        dec_meta_ready_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        dec_meta_.clear();
        dec_small_host_.clear();
        dec_max_blk_w8_ = 0;
        dec_meta_ready_ = false;
        return false;
    }
}

void PH3ImageVae::pack_dec_block(int layer_idx, int8_t* dst, int nt) const {
    const DecLayerMeta& m = dec_meta_[static_cast<size_t>(layer_idx)];
    auto pack = [&](int tid) {
        const int64_t qrows = m.qkv.n, qk = m.qkv.k;
        const int64_t r0 = (qrows * tid) / nt, r1 = (qrows * (tid + 1)) / nt;
        for (int64_t r = r0; r < r1; ++r) {
            const int64_t sr = perm_qkv_row(r);
            std::memcpy(dst + static_cast<size_t>(r * qk), m.qkv.weight + sr * qk, static_cast<size_t>(qk));
        }
        auto copy_part = [&](int8_t* out_p, const int8_t* in_p, size_t len) {
            const size_t lo = (len * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
            const size_t hi = (len * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);
            if (hi > lo) std::memcpy(out_p + lo, in_p + lo, hi - lo);
        };
        copy_part(dst + m.n_qkv, m.o.weight, m.n_o);
        copy_part(dst + m.n_qkv + m.n_o, m.fc1.weight, m.n_fc1);
        copy_part(dst + m.n_qkv + m.n_o + m.n_fc1, m.fc2.weight, m.n_fc2);
    };
    if (nt <= 1) {
        pack(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nt - 1));
        for (int ti = 1; ti < nt; ++ti) th.emplace_back(pack, ti);
        pack(0);
        for (std::thread& x : th) x.join();
    }
}

bool PH3ImageVae::load_decoder_common(std::string& err) {
    if (dec_small_loaded_ || dry_) return true;
    try {
        const char* what = "image engine (P-H3-Image VAE dec)";
        ImageVitConfig cfg;
        cfg.hidden = kDecDim;
        cfg.heads = kDecHeads;
        cfg.head_dim = kDecHeadDim;
        cfg.inter = kDecInter;
        cfg.eps = 1e-5f;
        cfg.norm = VitNormKind::rms_norm;
        cfg.mlp = VitMlpKind::swiglu;
        cfg.mlp_gate_up_fused = true;
        cfg.rope = VitRopeKind::neox;
        cfg.rope_dim = kDecRopeDim;
        cfg.has_qk_norm = true;
        cfg.qk_norm_eps = 1e-5f;
        cfg.qkv_fused = true;
        cfg.w8_regular = use_w8_;
        if (!vit_.init(cfg, &gemm_, s_, err, false)) return false;

        std::vector<float> v;
        read_f32_vec(*file_, "decoder.x_embedder.weight", v);
        x_emb_w16_ = up_f16_from_f32(v, dec_allocs_, dec_held_bytes_, what);
        read_f32_vec(*file_, "decoder.x_embedder.bias", v);
        x_emb_b_ = up_f32(v, dec_allocs_, dec_held_bytes_, what);
        read_f32_vec(*file_, "decoder.register_tokens", v);
        reg_tok_ = up_f32(v, dec_allocs_, dec_held_bytes_, what);
        read_f32_vec(*file_, "decoder.norm_out.weight", v);
        norm_out_w_ = up_f32(v, dec_allocs_, dec_held_bytes_, what);
        read_f32_vec(*file_, "decoder.norm_out.bias", v);
        norm_out_b_ = up_f32(v, dec_allocs_, dec_held_bytes_, what);
        read_f32_vec(*file_, "decoder.proj_out.weight", v);
        proj_out_w16_ = up_f16_from_f32(v, dec_allocs_, dec_held_bytes_, what);
        read_f32_vec(*file_, "decoder.proj_out.bias", v);
        proj_out_b_ = up_f32(v, dec_allocs_, dec_held_bytes_, what);
        std::vector<float> ones_hd(static_cast<size_t>(kDecHeadDim), 1.f);
        dec_ones_hd_ = up_f32(ones_hd, dec_allocs_, dec_held_bytes_, what);

        if (use_w8_ && dec_is_int8_) {
            if (!ensure_dec_meta(err)) return false;
            dec_small_d_ = up_f32(dec_small_host_, dec_allocs_, dec_held_bytes_, what);
        }
        dec_small_loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        drop_decoder();
        return false;
    }
}

bool PH3ImageVae::load_decoder_stream(std::string& err) {
    if (dry_) return true;
    if (dec_small_loaded_ && dec_stream_slots_[0] != nullptr && dec_stream_slots_[1] != nullptr) return true;
    try {
        if (!load_decoder_common(err)) return false;
        const char* what = "image engine (P-H3-Image VAE stream)";
        for (int k = 0; k < 2; ++k) {
            if (dec_stream_slots_[k] == nullptr) {
                dec_stream_slots_[k] = alloc<int8_t>(dec_allocs_, static_cast<int64_t>(dec_max_blk_w8_), what);
                dec_held_bytes_ += dec_max_blk_w8_;
            }
        }
        if (copy_s_ == nullptr) copy_s_ = gpu::stream_create_copy();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        drop_decoder();
        return false;
    }
}

bool PH3ImageVae::load_decoder(std::string& err) {
    if (dec_loaded_ || dry_) return true;
    try {
        if (dec_stream_slots_[0] != nullptr || dec_stream_slots_[1] != nullptr) drop_decoder();
        const char* what = "image engine (P-H3-Image VAE dec)";
        if (!load_decoder_common(err)) return false;

        std::vector<float> v;
        dec_blocks_.clear();
        dec_blocks_.reserve(kDecLayers);

        if (use_w8_ && dec_is_int8_) {
            // Double-buffered page-locked host staging (2 x 64 MiB); gracefully falls back to single heap buffer.
            int8_t* stage[2] = {nullptr, nullptr};
            gpu::Event* ev[2] = {nullptr, nullptr};
            bool stage_pinned = gpu::alloc_host(reinterpret_cast<void**>(&stage[0]), dec_max_blk_w8_) &&
                                gpu::alloc_host(reinterpret_cast<void**>(&stage[1]), dec_max_blk_w8_) &&
                                gpu::event_create(&ev[0]) && gpu::event_create(&ev[1]);
            auto free_stage = [&] {
                if (s_ != nullptr) gpu::stream_sync(s_);
                for (int k = 0; k < 2; ++k) {
                    if (ev[k] != nullptr) gpu::event_destroy(ev[k]);
                    if (stage[k] != nullptr) gpu::free(stage[k]);
                    ev[k] = nullptr;
                    stage[k] = nullptr;
                }
            };
            if (!stage_pinned) free_stage();
            std::vector<int8_t> stage_heap;
            if (!stage_pinned) stage_heap.resize(dec_max_blk_w8_);

            const int nt = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
            bool ev_used[2] = {false, false};
            try {
                for (int i = 0; i < kDecLayers; ++i) {
                    const DecLayerMeta& m = dec_meta_[static_cast<size_t>(i)];
                    int8_t* w8_d = alloc<int8_t>(dec_allocs_, static_cast<int64_t>(m.blk_bytes), what);
                    dec_held_bytes_ += m.blk_bytes;

                    const int slot = i & 1;
                    if (stage_pinned && ev_used[slot]) gpu::event_sync(ev[slot]);
                    int8_t* dst = stage_pinned ? stage[slot] : stage_heap.data();
                    pack_dec_block(i, dst, nt);

                    if (stage_pinned) {
                        if (!gpu::copy_async(w8_d, dst, m.blk_bytes, s_, "VAE dec", i))
                            throw std::runtime_error(std::string(what) + ": upload failed: " + gpu::last_error());
                        gpu::event_record(ev[slot], s_);
                        ev_used[slot] = true;
                    } else {
                        if (!gpu::copy(w8_d, dst, m.blk_bytes))
                            throw std::runtime_error(std::string(what) + ": upload failed: " + gpu::last_error());
                    }

                    ImageVitBlock blk{};
                    blk.norm1.w = dec_small_d_ + m.n1;
                    blk.norm2.w = dec_small_d_ + m.n2;
                    blk.ls1 = dec_small_d_ + m.ls1;
                    blk.ls2 = dec_small_d_ + m.ls2;
                    blk.qkv = {nullptr, w8_d, dec_small_d_ + m.qkv_s, dec_small_d_ + m.qkv_b, m.qkv.k, m.qkv.n};
                    blk.o = {nullptr, w8_d + m.n_qkv, dec_small_d_ + m.o_s, dec_small_d_ + m.o_b, m.o.k, m.o.n};
                    blk.fc1 = {nullptr, w8_d + m.n_qkv + m.n_o, dec_small_d_ + m.fc1_s, dec_small_d_ + m.fc1_b,
                               m.fc1.k, m.fc1.n};
                    blk.fc2 = {nullptr, w8_d + m.n_qkv + m.n_o + m.n_fc1, dec_small_d_ + m.fc2_s,
                               dec_small_d_ + m.fc2_b, m.fc2.k, m.fc2.n};
                    dec_blocks_.push_back(blk);
                }
                free_stage();
            } catch (...) {
                free_stage();
                throw;
            }
        } else {
            // Non-W8A8 or BF16 fallback loader
            auto load_lin = [&](const std::string& base, bool perm_qkv) -> ImageVitLinear {
                ImageVitLinear lin{};
                const std::string wname = base + ".weight";
                std::vector<float> bias;
                read_f32_vec(*file_, base + ".bias", bias);
                if (perm_qkv) {
                    std::vector<float> pb(bias.size());
                    for (int64_t r = 0; r < static_cast<int64_t>(bias.size()); ++r)
                        pb[static_cast<size_t>(r)] = bias[static_cast<size_t>(perm_qkv_row(r))];
                    bias = std::move(pb);
                }
                lin.bias = up_f32(bias, dec_allocs_, dec_held_bytes_, what);

                if (file_->has_matrix_quant(wname)) {
                    ComfyQuantMatrix qm;
                    if (!file_->matrix(wname, qm, err)) throw std::runtime_error(err);
                    lin.out = qm.n;
                    lin.in = qm.k;
                    std::vector<float> wf(static_cast<size_t>(qm.n * qm.k));
                    file_->rows(qm, 0, 0, qm.n, wf.data());
                    if (qm.rotate == 256)
                        for (int64_t r = 0; r < qm.n; ++r) regular256_host(wf.data() + r * qm.k, qm.k);
                    if (perm_qkv) {
                        std::vector<float> pw(wf.size());
                        for (int64_t r = 0; r < qm.n; ++r) {
                            const int64_t sr = perm_qkv_row(r);
                            std::memcpy(pw.data() + r * qm.k, wf.data() + sr * qm.k,
                                        static_cast<size_t>(qm.k) * sizeof(float));
                        }
                        wf = std::move(pw);
                    }
                    lin.w16 = up_f16_from_f32(wf, dec_allocs_, dec_held_bytes_, what);
                } else {
                    const SafeTensor* t = file_->tensors().find(wname);
                    if (t == nullptr || t->shape.size() != 2)
                        throw std::runtime_error("image engine (P-H3-Image VAE): missing 2D weight " + wname);
                    lin.out = t->shape[0];
                    lin.in = t->shape[1];
                    std::vector<float> wf;
                    read_f32_vec(*file_, wname, wf);
                    if (perm_qkv) {
                        std::vector<float> pw(wf.size());
                        for (int64_t r = 0; r < lin.out; ++r) {
                            const int64_t sr = perm_qkv_row(r);
                            std::memcpy(pw.data() + r * lin.in, wf.data() + sr * lin.in,
                                        static_cast<size_t>(lin.in) * sizeof(float));
                        }
                        wf = std::move(pw);
                    }
                    lin.w16 = up_f16_from_f32(wf, dec_allocs_, dec_held_bytes_, what);
                }
                return lin;
            };
            for (int i = 0; i < kDecLayers; ++i) {
                const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
                ImageVitBlock blk{};
                read_f32_vec(*file_, p + "norm1.weight", v);
                blk.norm1.w = up_f32(v, dec_allocs_, dec_held_bytes_, what);
                read_f32_vec(*file_, p + "norm2.weight", v);
                blk.norm2.w = up_f32(v, dec_allocs_, dec_held_bytes_, what);
                read_f32_vec(*file_, p + "scale1", v);
                blk.ls1 = up_f32(v, dec_allocs_, dec_held_bytes_, what);
                read_f32_vec(*file_, p + "scale2", v);
                blk.ls2 = up_f32(v, dec_allocs_, dec_held_bytes_, what);
                blk.qkv = load_lin(p + "attn.to_qkv", /*perm_qkv=*/true);
                blk.o = load_lin(p + "attn.to_out", /*perm_qkv=*/false);
                blk.fc1 = load_lin(p + "ff.w1", /*perm_qkv=*/false);
                blk.fc2 = load_lin(p + "ff.w2", /*perm_qkv=*/false);
                dec_blocks_.push_back(blk);
            }
        }
        dec_loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        drop_decoder();
        return false;
    }
}

void PH3ImageVae::ensure_tile_rope(int64_t th, int64_t tw) {
    if (rope_th_ == th && rope_tw_ == tw && rope_cos_ != nullptr) return;
    const int64_t num_patches = th * tw;
    const int64_t T = num_patches + kDecRegTokens + 1;
    constexpr int64_t kHalf = kDecHeadDim / 2;   // 32 (first 24 pairs rotated: 8 per axis t/h/w)
    float inv_freq[8];
    for (int k = 0; k < 8; ++k)
        inv_freq[k] = static_cast<float>(1.0 / std::pow(100.0, static_cast<double>(k) * (6.0 / 48.0)));

    std::vector<float> cos_h(static_cast<size_t>(T * kHalf), 1.f);
    std::vector<float> sin_h(static_cast<size_t>(T * kHalf), 0.f);
    for (int64_t ih = 0; ih < th; ++ih) {
        const double ch = 2.0 * ((static_cast<double>(ih) + 0.5) / static_cast<double>(th)) - 1.0;
        for (int64_t iw = 0; iw < tw; ++iw) {
            const double cw = 2.0 * ((static_cast<double>(iw) + 0.5) / static_cast<double>(tw)) - 1.0;
            const int64_t row = ih * tw + iw;
            float* cr = cos_h.data() + static_cast<size_t>(row * kHalf);
            float* sr = sin_h.data() + static_cast<size_t>(row * kHalf);
            for (int k = 0; k < 8; ++k) {
                const double at = 2.0 * kPi * static_cast<double>(kFramePos) * static_cast<double>(inv_freq[k]);
                const double ah = 2.0 * kPi * ch * static_cast<double>(inv_freq[k]);
                const double aw = 2.0 * kPi * cw * static_cast<double>(inv_freq[k]);
                cr[k] = static_cast<float>(std::cos(at));
                sr[k] = static_cast<float>(std::sin(at));
                cr[8 + k] = static_cast<float>(std::cos(ah));
                sr[8 + k] = static_cast<float>(std::sin(ah));
                cr[16 + k] = static_cast<float>(std::cos(aw));
                sr[16 + k] = static_cast<float>(std::sin(aw));
            }
        }
    }
    // Suffix tokens (register_tokens + cls_token) stay at coords (0,0,0) -> cos=1, sin=0.
    if (rope_cos_ != nullptr) {
        gpu::stream_sync(s_);
        release(dec_allocs_, rope_cos_);
        release(dec_allocs_, rope_sin_);
        rope_cos_ = rope_sin_ = nullptr;
    }
    const char* what = "image engine (P-H3-Image VAE rope)";
    rope_cos_ = alloc<float>(dec_allocs_, T * kHalf, what);
    rope_sin_ = alloc<float>(dec_allocs_, T * kHalf, what);
    gpu::copy(rope_cos_, cos_h.data(), cos_h.size() * sizeof(float));
    gpu::copy(rope_sin_, sin_h.data(), sin_h.size() * sizeof(float));
    rope_th_ = th;
    rope_tw_ = tw;
}

void PH3ImageVae::decode_tile(const float* z_tile, int64_t th, int64_t tw, std::vector<float>& rgb_out) {
    const int64_t N = th * tw;
    const int64_t T = N + kDecRegTokens + 1;
    // 1) post_quant_conv [24, 24] + bias on host -> [N, 24] FP16
    std::vector<uint16_t> z16(static_cast<size_t>(N * kLatCh));
    for (int64_t p = 0; p < N; ++p) {
        for (int64_t co = 0; co < kLatCh; ++co) {
            float acc = post_quant_b_[static_cast<size_t>(co)];
            const float* wr = post_quant_w_.data() + static_cast<size_t>(co * kLatCh);
            for (int64_t ci = 0; ci < kLatCh; ++ci) acc += z_tile[ci * N + p] * wr[ci];
            z16[static_cast<size_t>(p * kLatCh + co)] = kernels::f16_from_f32(std::clamp(acc, -65504.f, 65504.f));
        }
    }

    ensure_tile_rope(th, tw);

    std::vector<void*> tmp;
    const char* what = "image engine (P-H3-Image VAE tile)";
    auto cleanup = [&] {
        if (!tmp.empty()) {
            gpu::stream_sync(s_);
            for (void* p : tmp) gpu::free(p);
            tmp.clear();
        }
    };
    try {
        uint16_t* z16_d = alloc<uint16_t>(tmp, N * kLatCh, what);
        float* x32 = alloc<float>(tmp, T * kDecDim, what);
        uint16_t* h16 = alloc<uint16_t>(tmp, N * kDecDim, what);
        float* out32 = alloc<float>(tmp, N * 768, what);
        gpu::copy(z16_d, z16.data(), z16.size() * sizeof(uint16_t));

        // 2) x_embedder + suffix tokens [register_tokens(4) | zero_cls(1)]
        gemm_.f16(z16_d, x_emb_w16_, x32, N, kDecDim, kLatCh, kDecDim);
        qi_bias_add(x32, x_emb_b_, N, kDecDim, s_);
        gpu::copy_async(x32 + N * kDecDim, reg_tok_, static_cast<size_t>(kDecRegTokens * kDecDim) * sizeof(float), s_,
                        "VAE reg");
        gpu::memset_async(x32 + (N + kDecRegTokens) * kDecDim, 0, static_cast<size_t>(kDecDim) * sizeof(float), s_);

        // 3) 36 ViT blocks via shared ImageVitRunner
        ImageVitRopeTables rope{rope_cos_, rope_sin_, kDecHeadDim / 2};
        vit_.forward(dec_blocks_, x32, T, T, &rope);

        // 4) norm_out (LayerNorm) + proj_out [768, 2048]
        qi_layer_norm16(x32, norm_out_w_, norm_out_b_, N, kDecDim, 1e-5f, h16, s_);
        gemm_.f16(h16, proj_out_w16_, out32, N, 768, kDecDim, 768);
        qi_bias_add(out32, proj_out_b_, N, 768, s_);
        gpu::stream_sync(s_);

        std::vector<float> patches(static_cast<size_t>(N * 768));
        gpu::copy(patches.data(), out32, patches.size() * sizeof(float));
        cleanup();

        // 5) PixelShuffle unpatchify: [th, tw, 3, 16, 16] -> [3, th*16, tw*16]
        const int64_t H = th * kVaeRatio, W = tw * kVaeRatio;
        rgb_out.resize(static_cast<size_t>(3 * H * W));
        for (int64_t ih = 0; ih < th; ++ih) {
            for (int64_t iw = 0; iw < tw; ++iw) {
                const float* src = patches.data() + static_cast<size_t>((ih * tw + iw) * 768);
                for (int64_t c = 0; c < 3; ++c) {
                    for (int64_t py = 0; py < 16; ++py) {
                        float* dst = rgb_out.data() + (c * H + ih * 16 + py) * W + iw * 16;
                        std::memcpy(dst, src + (c * 16 + py) * 16, 16u * sizeof(float));
                    }
                }
            }
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

struct PH3ImageVae::DecBatchScratch {
    std::vector<void*> allocs;
    int64_t cap_B = 0;
    int64_t cap_N = 0;
    bool y_f32 = false;
    uint16_t* z16 = nullptr;       // [B * N, 24]
    float* emb32 = nullptr;        // [B * N, 2048] (aliases y32; live only in embed step)
    float* x32 = nullptr;          // [B * T_tile, 2048]
    uint16_t* h16 = nullptr;       // [B * N, 2048] (aliases q16; live only in output step)
    float* out32 = nullptr;        // [B * N, 768]  (aliases y32; live only in output step)
    uint16_t *q16 = nullptr, *k16 = nullptr, *v16 = nullptr, *att16 = nullptr;   // [B * T_tile, 2048]
    float* y32 = nullptr;          // [B * T_tile, 2 * 8192] (BF16 when y_f32=false, F32/I32 when y_f32=true)
    int8_t* x8 = nullptr;          // [B * T_tile, 8192]
    float* sx = nullptr;           // [2 * B * T_tile]

    static uint64_t per_tile_bytes(int64_t N, bool y_bf16) {
        const uint64_t n = static_cast<uint64_t>(N);
        const uint64_t t = static_cast<uint64_t>(N + kDecRegTokens + 1);
        const uint64_t y_elem = y_bf16 ? 2u : 4u;
        return n * (static_cast<uint64_t>(kLatCh) * 2u) +
               t * (static_cast<uint64_t>(kDecDim) * 4u + 4u * static_cast<uint64_t>(kDecDim) * 2u +
                    2u * static_cast<uint64_t>(kDecInter) * y_elem + static_cast<uint64_t>(kDecInter) + 8u);
    }

    void release(void* s) {
        if (!allocs.empty()) {
            if (s != nullptr) gpu::stream_sync(s);
            for (void* p : allocs) gpu::free(p);
            allocs.clear();
        }
        cap_B = cap_N = 0;
        y_f32 = false;
        z16 = h16 = q16 = k16 = v16 = att16 = nullptr;
        emb32 = x32 = out32 = y32 = sx = nullptr;
        x8 = nullptr;
    }

    void ensure(int64_t B, int64_t N, void* s, bool want_y_bf16) {
        if (B <= cap_B && N <= cap_N && x32 != nullptr && (y_f32 || want_y_bf16)) return;
        release(s);
        const int64_t T_tile = N + kDecRegTokens + 1;
        const int64_t M = B * T_tile;
        const char* what = "image engine (P-H3-Image VAE batch)";
        z16 = alloc<uint16_t>(allocs, B * N * kLatCh, what);
        x32 = alloc<float>(allocs, M * kDecDim, what);
        q16 = alloc<uint16_t>(allocs, M * kDecDim, what);
        k16 = alloc<uint16_t>(allocs, M * kDecDim, what);
        v16 = alloc<uint16_t>(allocs, M * kDecDim, what);
        att16 = alloc<uint16_t>(allocs, M * kDecDim, what);
        const int64_t y_u16 = want_y_bf16 ? (M * 2 * kDecInter) : (M * 4 * kDecInter);
        y32 = reinterpret_cast<float*>(alloc<uint16_t>(allocs, y_u16, what));
        x8 = alloc<int8_t>(allocs, M * kDecInter, what);
        sx = alloc<float>(allocs, 2 * M, what);
        emb32 = y32;
        h16 = q16;
        out32 = y32;
        y_f32 = !want_y_bf16;
        cap_B = B;
        cap_N = N;
    }

    void grow_y_f32(void* s) {
        if (y_f32) return;
        if (s != nullptr) gpu::stream_sync(s);
        strata::image::release(allocs, y32);
        const int64_t M = cap_B * (cap_N + kDecRegTokens + 1);
        const char* what = "image engine (P-H3-Image VAE batch)";
        y32 = alloc<float>(allocs, M * 2 * kDecInter, what);
        emb32 = y32;
        out32 = y32;
        y_f32 = true;
    }
};

struct PH3ImageVae::DecStreamBuffers {
    int8_t* stage[2] = {nullptr, nullptr};
    std::vector<int8_t> stage_heap[2];
    gpu::Event* slot_ready[2] = {nullptr, nullptr};
    gpu::Event* slot_used[2] = {nullptr, nullptr};
    gpu::Event* stage_free[2] = {nullptr, nullptr};
    bool stage_pinned = false;

    void init(size_t max_blk_w8) {
        for (int k = 0; k < 2; ++k) {
            if (!gpu::event_create(&slot_ready[k]) || !gpu::event_create(&slot_used[k]) ||
                !gpu::event_create(&stage_free[k])) {
                release(nullptr, nullptr);
                throw std::runtime_error("image engine (P-H3-Image VAE stream): event_create failed: " +
                                         std::string(gpu::last_error()));
            }
        }
        stage_pinned = gpu::alloc_host(reinterpret_cast<void**>(&stage[0]), max_blk_w8) &&
                       gpu::alloc_host(reinterpret_cast<void**>(&stage[1]), max_blk_w8);
        if (!stage_pinned) {
            for (int k = 0; k < 2; ++k) {
                if (stage[k] != nullptr) gpu::free(stage[k]);
                stage[k] = nullptr;
                stage_heap[k].resize(max_blk_w8);
            }
        }
    }

    void release(void* s, void* copy_s) {
        if (s != nullptr) gpu::stream_sync(s);
        if (copy_s != nullptr) gpu::stream_sync(copy_s);
        for (int k = 0; k < 2; ++k) {
            if (slot_ready[k] != nullptr) gpu::event_destroy(slot_ready[k]);
            if (slot_used[k] != nullptr) gpu::event_destroy(slot_used[k]);
            if (stage_free[k] != nullptr) gpu::event_destroy(stage_free[k]);
            if (stage[k] != nullptr) gpu::free(stage[k]);
            slot_ready[k] = slot_used[k] = stage_free[k] = nullptr;
            stage[k] = nullptr;
            stage_heap[k].clear();
        }
        stage_pinned = false;
    }
};

void PH3ImageVae::decode_tiles_batch(const std::vector<const float*>& z_tiles, int64_t th, int64_t tw,
                                     DecBatchScratch& sc, std::vector<std::vector<float>>& rgb_outs,
                                     DecStreamBuffers* stream_bufs) {
    const int64_t B = static_cast<int64_t>(z_tiles.size());
    if (B <= 0) return;
    const int64_t N = th * tw;
    const int64_t T_tile = N + kDecRegTokens + 1;
    const int64_t M = B * T_tile;
    const int64_t C = kDecDim;
    const int64_t F = kDecInter;

    // 1) Host post_quant_conv [24, 24] -> [B * N, 24] FP16
    std::vector<uint16_t> z16_h(static_cast<size_t>(B * N * kLatCh));
    for (int64_t b = 0; b < B; ++b) {
        const float* zt = z_tiles[static_cast<size_t>(b)];
        uint16_t* dst = z16_h.data() + static_cast<size_t>(b * N * kLatCh);
        for (int64_t p = 0; p < N; ++p) {
            for (int64_t co = 0; co < kLatCh; ++co) {
                float acc = post_quant_b_[static_cast<size_t>(co)];
                const float* wr = post_quant_w_.data() + static_cast<size_t>(co * kLatCh);
                for (int64_t ci = 0; ci < kLatCh; ++ci) acc += zt[ci * N + p] * wr[ci];
                dst[static_cast<size_t>(p * kLatCh + co)] = kernels::f16_from_f32(std::clamp(acc, -65504.f, 65504.f));
            }
        }
    }

    ensure_tile_rope(th, tw);
    const char* wf = strata::env_get("W8_FUSED");
    const bool wf_off = wf != nullptr && std::strtol(wf, nullptr, 10) == 0;
    const bool want_y_bf16 = !wf_off && use_w8_ && kernels::i8_gemm_takes(M, 2 * F, C, 2 * F, s_) &&
                             kernels::i8_gemm_takes(M, 3 * C, C, 3 * C, s_) &&
                             kernels::i8_gemm_takes(M, C, C, C, s_) && kernels::i8_gemm_takes(M, C, F, C, s_);
    sc.ensure(B, N, s_, want_y_bf16);
    gpu::copy(sc.z16, z16_h.data(), z16_h.size() * sizeof(uint16_t));

    // 2) Batched x_embedder + scatter register/cls tokens
    gemm_.f16(sc.z16, x_emb_w16_, sc.emb32, B * N, C, kLatCh, C);
    scatter_tile_embed(sc.emb32, x_emb_b_, reg_tok_, B, N, kDecRegTokens, T_tile, C, sc.x32, s_);

    // 3) 36 ViT blocks batched across B tiles (W8A8 fused i8_gemm_bf16 / deferred DitOut + batched qi_sdpa_ex)
    int sx_slot = 0;
    auto next_sx = [&]() -> float* {
        sx_slot ^= 1;
        return sc.sx + static_cast<int64_t>(sx_slot) * M;
    };
    bool fused_ok = want_y_bf16;
    auto run_w8_deferred = [&](const ImageVitLinear& l, const int8_t* x8_in, const float* sx_in) -> DitOut {
        DitOut out;
        out.C = l.out;
        if (!sc.y_f32 && l.out > F) {
            if (fused_ok &&
                kernels::i8_gemm_bf16(x8_in, sx_in, l.w8, l.sw, l.bias, reinterpret_cast<uint16_t*>(sc.y32), M,
                                      l.out, l.in, l.out, s_)) {
                out.bf = reinterpret_cast<const uint16_t*>(sc.y32);
                return out;
            }
            sc.grow_y_f32(s_);
        }
        if (prefill::Gemm::w8a8(x8_in, sx_in, l.w8, l.sw, l.bias, sc.y32, M, l.out, l.in, l.out, /*bf16_out=*/true,
                                s_)) {
            out.bf = reinterpret_cast<const uint16_t*>(sc.y32);
            fused_ok = true;
        } else {
            out.i = reinterpret_cast<const int32_t*>(sc.y32);
            out.sx = sx_in;
            out.sw = l.sw;
            out.b = l.bias;
            fused_ok = false;
        }
        return out;
    };

    auto run_block = [&](const ImageVitBlock& blk) {
        // Attention: RMSNorm + Regular256 -> QKV GEMM -> QK-norm + periodic RoPE -> batched SDPA -> O GEMM + LS1
        float* sx1 = next_sx();
        kernels::rows_i8_of(VaeRmsI8Reg{sc.x32, blk.norm1.w, C, 1e-5f}, M, C, sc.x8, sx1, s_);
        const DitOut qkv_out = run_w8_deferred(blk.qkv, sc.x8, sx1);
        {
            kernels::qk::Shape sh{M, kDecHeads, kDecHeads, kDecHeadDim};
            sh.wq = dec_ones_hd_;
            sh.wk = dec_ones_hd_;
            sh.neox = true;
            sh.eps = 1e-5f;
            sh.n_rot = kDecRopeDim;
            const VaeQkvOutIn in{qkv_out, C, kDecHeadDim};
            const VaePeriodicTables tab{rope_cos_, rope_sin_, T_tile, kDecHeadDim / 2};
            const kernels::qk::Rows16 out{sc.q16, sc.k16, sc.v16, kDecHeads, kDecHeads, kDecHeadDim};
            kernels::qk::qk_norm_rope(q_of(s_), sh, in, tab, out);
        }
        {
            QiSdpa a{};
            a.q = sc.q16;
            a.k = sc.k16;
            a.v = sc.v16;
            a.out = sc.att16;
            a.batch = B;
            a.heads = kDecHeads;
            a.lq = T_tile;
            a.lk = T_tile;
            a.hd = kDecHeadDim;
            a.q_row = a.k_row = a.v_row = a.o_row = C;
            a.q_batch = a.k_batch = a.v_batch = a.o_batch = T_tile * C;
            a.scale = 1.0f / std::sqrt(static_cast<float>(kDecHeadDim));
            qi_sdpa_ex(a, s_);
        }
        float* sx_o = next_sx();
        kernels::rows_i8(sc.att16, false, M, C, sc.x8, sx_o, nullptr, s_, true);
        const DitOut o_out = run_w8_deferred(blk.o, sc.x8, sx_o);
        ls_add_f32_out(sc.x32, o_out, blk.ls1, M, C, s_);

        // SwiGLU MLP: RMSNorm + Regular256 -> FC1 GEMM -> SwiGLU + Regular256 -> FC2 GEMM + LS2
        float* sx_m1 = next_sx();
        kernels::rows_i8_of(VaeRmsI8Reg{sc.x32, blk.norm2.w, C, 1e-5f}, M, C, sc.x8, sx_m1, s_);
        const DitOut fc1_out = run_w8_deferred(blk.fc1, sc.x8, sx_m1);
        float* sx_m2 = next_sx();
        kernels::rows_i8_of(VaeSwiGluI8Vec{fc1_out, F}, M, F, sc.x8, sx_m2, s_);
        const DitOut fc2_out = run_w8_deferred(blk.fc2, sc.x8, sx_m2);
        ls_add_f32_out(sc.x32, fc2_out, blk.ls2, M, C, s_);
    };

    if (stream_bufs == nullptr) {
        for (const ImageVitBlock& blk : dec_blocks_) run_block(blk);
    } else {
        // 2-slot async streaming decode: a background packer thread packs block i+2 into pinned staging and submits
        // async H2D for block i+1 on copy_s_ while compute runs block i on s_.
        std::mutex mu;
        std::condition_variable cv;
        int slot_released_for[2] = {0, 1};
        int slot_issued_for[2] = {-1, -1};
        bool abort_worker = false;
        std::string worker_err;
        const int nt = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);

        std::thread worker([&] {
            try {
                for (int i = 0; i < kDecLayers; ++i) {
                    const int k = i & 1;
                    if (stream_bufs->stage_pinned && i >= 2) gpu::event_sync(stream_bufs->stage_free[k]);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (abort_worker) return;
                    }
                    int8_t* dst = stream_bufs->stage_pinned ? stream_bufs->stage[k] : stream_bufs->stage_heap[k].data();
                    pack_dec_block(i, dst, nt);
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return abort_worker || slot_released_for[k] == i; });
                        if (abort_worker) return;
                    }
                    if (i >= 2 && !gpu::stream_wait_event(copy_s_, stream_bufs->slot_used[k]))
                        throw std::runtime_error("image engine (P-H3-Image VAE stream): wait failed: " +
                                                 std::string(gpu::last_error()));
                    const size_t blk_bytes = dec_meta_[static_cast<size_t>(i)].blk_bytes;
                    if (!gpu::copy_async(dec_stream_slots_[k], dst, blk_bytes, copy_s_, "VAE dec", i))
                        throw std::runtime_error("image engine (P-H3-Image VAE stream): copy failed: " +
                                                 std::string(gpu::last_error()));
                    if (stream_bufs->stage_pinned && !gpu::event_record(stream_bufs->stage_free[k], copy_s_))
                        throw std::runtime_error("image engine (P-H3-Image VAE stream): event failed: " +
                                                 std::string(gpu::last_error()));
                    if (!gpu::event_record(stream_bufs->slot_ready[k], copy_s_))
                        throw std::runtime_error("image engine (P-H3-Image VAE stream): event failed: " +
                                                 std::string(gpu::last_error()));
                    if (!stream_bufs->stage_pinned) gpu::event_sync(stream_bufs->slot_ready[k]);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_issued_for[k] = i;
                    }
                    cv.notify_all();
                }
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                worker_err = e.what();
                cv.notify_all();
            }
        });

        try {
            for (int i = 0; i < kDecLayers; ++i) {
                const int k = i & 1;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return !worker_err.empty() || slot_issued_for[k] == i; });
                    if (!worker_err.empty()) throw std::runtime_error(worker_err);
                }
                if (!gpu::stream_wait_event(s_, stream_bufs->slot_ready[k]))
                    throw std::runtime_error("image engine (P-H3-Image VAE stream): compute wait failed: " +
                                             std::string(gpu::last_error()));
                const DecLayerMeta& m = dec_meta_[static_cast<size_t>(i)];
                int8_t* w8_d = dec_stream_slots_[k];
                ImageVitBlock blk{};
                blk.norm1.w = dec_small_d_ + m.n1;
                blk.norm2.w = dec_small_d_ + m.n2;
                blk.ls1 = dec_small_d_ + m.ls1;
                blk.ls2 = dec_small_d_ + m.ls2;
                blk.qkv = {nullptr, w8_d, dec_small_d_ + m.qkv_s, dec_small_d_ + m.qkv_b, m.qkv.k, m.qkv.n};
                blk.o = {nullptr, w8_d + m.n_qkv, dec_small_d_ + m.o_s, dec_small_d_ + m.o_b, m.o.k, m.o.n};
                blk.fc1 = {nullptr, w8_d + m.n_qkv + m.n_o, dec_small_d_ + m.fc1_s, dec_small_d_ + m.fc1_b,
                           m.fc1.k, m.fc1.n};
                blk.fc2 = {nullptr, w8_d + m.n_qkv + m.n_o + m.n_fc1, dec_small_d_ + m.fc2_s, dec_small_d_ + m.fc2_b,
                           m.fc2.k, m.fc2.n};
                run_block(blk);
                if (!gpu::event_record(stream_bufs->slot_used[k], s_))
                    throw std::runtime_error("image engine (P-H3-Image VAE stream): used event failed: " +
                                             std::string(gpu::last_error()));
                {
                    std::lock_guard<std::mutex> lk(mu);
                    slot_released_for[k] = i + 2;
                }
                cv.notify_all();
            }
            worker.join();
            if (!worker_err.empty()) throw std::runtime_error(worker_err);
            gpu::stream_sync(copy_s_);
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu);
                abort_worker = true;
            }
            cv.notify_all();
            if (worker.joinable()) worker.join();
            gpu::stream_sync(s_);
            gpu::stream_sync(copy_s_);
            throw;
        }
    }

    // 4) Gather first N tokens of each tile -> LayerNorm16 -> proj_out [768, 2048]
    gather_layer_norm16(sc.x32, norm_out_w_, norm_out_b_, B, N, T_tile, C, 1e-5f, sc.h16, s_);
    gemm_.f16(sc.h16, proj_out_w16_, sc.out32, B * N, 768, C, 768);
    qi_bias_add(sc.out32, proj_out_b_, B * N, 768, s_);
    gpu::stream_sync(s_);

    std::vector<float> patches(static_cast<size_t>(B * N * 768));
    gpu::copy(patches.data(), sc.out32, patches.size() * sizeof(float));

    // 5) PixelShuffle unpatchify for all B tiles
    const int64_t H = th * kVaeRatio, W = tw * kVaeRatio;
    rgb_outs.resize(static_cast<size_t>(B));
    for (int64_t b = 0; b < B; ++b) {
        std::vector<float>& rgb = rgb_outs[static_cast<size_t>(b)];
        rgb.resize(static_cast<size_t>(3 * H * W));
        const float* bp = patches.data() + static_cast<size_t>(b * N * 768);
        for (int64_t ih = 0; ih < th; ++ih) {
            for (int64_t iw = 0; iw < tw; ++iw) {
                const float* src = bp + static_cast<size_t>((ih * tw + iw) * 768);
                for (int64_t c = 0; c < 3; ++c) {
                    for (int64_t py = 0; py < 16; ++py) {
                        float* dst = rgb.data() + (c * H + ih * 16 + py) * W + iw * 16;
                        std::memcpy(dst, src + (c * 16 + py) * 16, 16u * sizeof(float));
                    }
                }
            }
        }
    }
}

void PH3ImageVae::decode(const float* latent, int64_t lat_h, int64_t lat_w, std::vector<uint8_t>& out_rgba,
                         bool tiled, bool stream_weights) {
    const int64_t H = lat_h * kVaeRatio, W = lat_w * kVaeRatio;
    out_rgba.assign(static_cast<size_t>(H * W * 4), 255);
    if (dry_) return;
    std::string err;
    const bool use_stream = stream_weights && !dec_loaded_ && use_w8_ && dec_is_int8_;
    if (use_stream) {
        if (!load_decoder_stream(err)) throw std::runtime_error(err);
    } else {
        if (!load_decoder(err)) throw std::runtime_error(err);
    }

    // Un-normalize latent: z = z * latents_std + latents_mean
    std::vector<float> z(static_cast<size_t>(kLatCh * lat_h * lat_w));
    for (int64_t c = 0; c < kLatCh; ++c) {
        const float mu = latents_mean_[static_cast<size_t>(c)];
        const float sd = latents_std_[static_cast<size_t>(c)];
        const float* src = latent + c * lat_h * lat_w;
        float* dst = z.data() + c * lat_h * lat_w;
        for (int64_t i = 0; i < lat_h * lat_w; ++i) dst[i] = src[i] * sd + mu;
    }

    std::vector<float> canvas(static_cast<size_t>(3 * H * W), 0.f);
    if (!tiled || (H <= kTileSize && W <= kTileSize)) {
        if (use_stream) {
            DecBatchScratch sc;
            DecStreamBuffers sbufs;
            try {
                sbufs.init(dec_max_blk_w8_);
                std::vector<std::vector<float>> outs;
                decode_tiles_batch({z.data()}, lat_h, lat_w, sc, outs, &sbufs);
                canvas = std::move(outs[0]);
                sbufs.release(s_, copy_s_);
                sc.release(s_);
            } catch (...) {
                sbufs.release(s_, copy_s_);
                sc.release(s_);
                throw;
            }
        } else {
            decode_tile(z.data(), lat_h, lat_w, canvas);
        }
    } else {
        const TilePlan yp = split_tiles(H, kTileSize, kTileOverlapMin, kVaeRatio);
        const TilePlan xp = split_tiles(W, kTileSize, kTileOverlapMin, kVaeRatio);
        const size_t ny = yp.idx.size(), nx = xp.idx.size();
        const size_t n_tiles = ny * nx;
        const int64_t zth = yp.len[0] / kVaeRatio;
        const int64_t ztw = xp.len[0] / kVaeRatio;
        bool uniform_tiles = use_w8_ && (use_stream || (!dec_blocks_.empty() && dec_blocks_[0].qkv.is_w8()));
        for (size_t i = 0; uniform_tiles && i < ny; ++i)
            if (yp.len[i] / kVaeRatio != zth) uniform_tiles = false;
        for (size_t j = 0; uniform_tiles && j < nx; ++j)
            if (xp.len[j] / kVaeRatio != ztw) uniform_tiles = false;
        if (!uniform_tiles && use_stream) {
            if (!load_decoder(err)) throw std::runtime_error(err);
        }

        std::vector<std::vector<float>> decoded_tiles(n_tiles);
        if (uniform_tiles) {
            std::vector<std::vector<float>> z_tiles(n_tiles);
            for (size_t i = 0; i < ny; ++i) {
                const int64_t zy0 = yp.idx[i] / kVaeRatio;
                for (size_t j = 0; j < nx; ++j) {
                    const int64_t zx0 = xp.idx[j] / kVaeRatio;
                    std::vector<float>& zt = z_tiles[i * nx + j];
                    zt.resize(static_cast<size_t>(kLatCh * zth * ztw));
                    for (int64_t c = 0; c < kLatCh; ++c)
                        for (int64_t yy = 0; yy < zth; ++yy)
                            std::memcpy(zt.data() + (c * zth + yy) * ztw,
                                        z.data() + (c * lat_h + zy0 + yy) * lat_w + zx0,
                                        static_cast<size_t>(ztw) * sizeof(float));
                }
            }
            size_t free_b = 0, total_b = 0;
            gpu::mem_info(&free_b, &total_b);
            const char* wf = strata::env_get("W8_FUSED");
            const bool wf_off = wf != nullptr && std::strtol(wf, nullptr, 10) == 0;
            const bool y_bf16_est = !wf_off && kernels::i8_gemm_ok(s_);
            const uint64_t per_tile = DecBatchScratch::per_tile_bytes(zth * ztw, y_bf16_est);
            const uint64_t headroom = 192ull << 20;
            const uint64_t usable = free_b > headroom ? free_b - headroom : 0;
            const size_t batch_cap = std::clamp<size_t>(
                static_cast<size_t>(usable / std::max<uint64_t>(per_tile, 1u)), 1u, std::min<size_t>(n_tiles, 64u));
            DecBatchScratch sc;
            DecStreamBuffers sbufs;
            try {
                if (use_stream) sbufs.init(dec_max_blk_w8_);
                for (size_t off = 0; off < n_tiles; off += batch_cap) {
                    const size_t cnt = std::min(batch_cap, n_tiles - off);
                    std::vector<const float*> ptrs(cnt);
                    for (size_t k = 0; k < cnt; ++k) ptrs[k] = z_tiles[off + k].data();
                    std::vector<std::vector<float>> outs;
                    decode_tiles_batch(ptrs, zth, ztw, sc, outs, use_stream ? &sbufs : nullptr);
                    for (size_t k = 0; k < cnt; ++k) decoded_tiles[off + k] = std::move(outs[k]);
                }
                if (use_stream) sbufs.release(s_, copy_s_);
                sc.release(s_);
            } catch (...) {
                if (use_stream) sbufs.release(s_, copy_s_);
                sc.release(s_);
                throw;
            }
        } else {
            for (size_t i = 0; i < ny; ++i) {
                const int64_t zy0 = yp.idx[i] / kVaeRatio;
                const int64_t th_i = yp.len[i] / kVaeRatio;
                for (size_t j = 0; j < nx; ++j) {
                    const int64_t zx0 = xp.idx[j] / kVaeRatio;
                    const int64_t tw_j = xp.len[j] / kVaeRatio;
                    std::vector<float> z_tile(static_cast<size_t>(kLatCh * th_i * tw_j));
                    for (int64_t c = 0; c < kLatCh; ++c)
                        for (int64_t yy = 0; yy < th_i; ++yy)
                            std::memcpy(z_tile.data() + (c * th_i + yy) * tw_j,
                                        z.data() + (c * lat_h + zy0 + yy) * lat_w + zx0,
                                        static_cast<size_t>(tw_j) * sizeof(float));
                    decode_tile(z_tile.data(), th_i, tw_j, decoded_tiles[i * nx + j]);
                }
            }
        }

        std::vector<float> strip;
        int64_t strip_h = 0;
        int64_t out_y = 0;
        for (size_t i = 0; i < ny; ++i) {
            const int64_t zth_i = yp.len[i] / kVaeRatio;
            const int64_t next_y_ov = (i + 1 < ny) ? yp.overlap[i] : 0;
            std::vector<float> new_strip;
            if (next_y_ov > 0) new_strip.assign(static_cast<size_t>(3 * next_y_ov * W), 0.f);
            std::vector<float> left_tail;
            int64_t left_w = 0;
            int64_t out_x = 0;
            int64_t tile_kept_h = 0;
            for (size_t j = 0; j < nx; ++j) {
                const int64_t ztw_j = xp.len[j] / kVaeRatio;
                std::vector<float> tile = std::move(decoded_tiles[i * nx + j]);
                int64_t th_px = zth_i * kVaeRatio, tw_px = ztw_j * kVaeRatio;

                if (i > 0) {
                    const int64_t y_ov = yp.overlap[i - 1];
                    std::vector<float> strip_slice(static_cast<size_t>(3 * strip_h * tw_px));
                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t yy = 0; yy < strip_h; ++yy)
                            std::memcpy(strip_slice.data() + (c * strip_h + yy) * tw_px,
                                        strip.data() + (c * strip_h + yy) * W + xp.idx[j],
                                        static_cast<size_t>(tw_px) * sizeof(float));
                    std::vector<float> blended;
                    blend_chw(strip_slice, 3, strip_h, tw_px, tile, th_px, tw_px, y_ov, true, blended);
                    tile = std::move(blended);
                }
                if (j > 0) {
                    std::vector<float> blended;
                    blend_chw(left_tail, 3, th_px, left_w, tile, th_px, tw_px, xp.overlap[j - 1], false, blended);
                    tile = std::move(blended);
                }
                if (j + 1 < nx) {
                    const int64_t x_ov = xp.overlap[j];
                    left_tail.resize(static_cast<size_t>(3 * th_px * x_ov));
                    left_w = x_ov;
                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t yy = 0; yy < th_px; ++yy)
                            std::memcpy(left_tail.data() + (c * th_px + yy) * x_ov,
                                        tile.data() + (c * th_px + yy) * tw_px + (tw_px - x_ov),
                                        static_cast<size_t>(x_ov) * sizeof(float));
                    const int64_t keep_w = tw_px - x_ov;
                    std::vector<float> trimmed(static_cast<size_t>(3 * th_px * keep_w));
                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t yy = 0; yy < th_px; ++yy)
                            std::memcpy(trimmed.data() + (c * th_px + yy) * keep_w,
                                        tile.data() + (c * th_px + yy) * tw_px,
                                        static_cast<size_t>(keep_w) * sizeof(float));
                    tile = std::move(trimmed);
                    tw_px = keep_w;
                }
                if (next_y_ov > 0) {
                    const int64_t keep_h = th_px - next_y_ov;
                    for (int64_t c = 0; c < 3; ++c)
                        for (int64_t yy = 0; yy < next_y_ov; ++yy)
                            std::memcpy(new_strip.data() + (c * next_y_ov + yy) * W + out_x,
                                        tile.data() + (c * th_px + keep_h + yy) * tw_px,
                                        static_cast<size_t>(tw_px) * sizeof(float));
                    th_px = keep_h;
                }
                for (int64_t c = 0; c < 3; ++c)
                    for (int64_t yy = 0; yy < th_px; ++yy)
                        std::memcpy(canvas.data() + (c * H + out_y + yy) * W + out_x,
                                    tile.data() + (c * (th_px + next_y_ov) + yy) * tw_px,
                                    static_cast<size_t>(tw_px) * sizeof(float));
                tile_kept_h = th_px;
                out_x += tw_px;
            }
            strip = std::move(new_strip);
            strip_h = next_y_ov;
            out_y += tile_kept_h;
        }
    }

    // Finalize ImageNet -> [0, 1] -> RGBA8 in parallel across rows
    const int nt = (H < 64) ? 1 : std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
    auto conv_rows = [&](int tid) {
        const int64_t y0 = (H * tid) / nt;
        const int64_t y1 = (H * (tid + 1)) / nt;
        for (int64_t y = y0; y < y1; ++y) {
            for (int64_t x = 0; x < W; ++x) {
                uint8_t* px = out_rgba.data() + (y * W + x) * 4;
                for (int c = 0; c < 3; ++c) {
                    const float v = canvas[(c * H + y) * W + x] * kImageNetStd[c] + kImageNetMean[c];
                    const float cl = std::clamp(v, 0.f, 1.f);
                    px[c] = static_cast<uint8_t>(std::lround(cl * 255.f));
                }
                px[3] = 255;
            }
        }
    };
    if (nt <= 1) {
        conv_rows(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(static_cast<size_t>(nt - 1));
        for (int ti = 1; ti < nt; ++ti) th.emplace_back(conv_rows, ti);
        conv_rows(0);
        for (std::thread& x : th) x.join();
    }
}

bool PH3ImageVae::load_encoder(std::string& err) {
    if (enc_loaded_ || dry_) return true;
    try {
        const char* what = "image engine (P-H3-Image VAE enc)";
        std::vector<float> v;
        conv_in_w_ = reinterpret_cast<float*>(load_conv3d_kt2_f16(*file_, "encoder.conv_in.weight", 128, 3,
                                                                  enc_allocs_, enc_held_bytes_, what));
        read_f32_vec(*file_, "encoder.conv_in.bias", v);
        conv_in_b_ = up_f32(v, enc_allocs_, enc_held_bytes_, what);

        constexpr int64_t kCh[6] = {128, 256, 256, 512, 512, 1024};
        enc_blocks_.clear();
        enc_downs_.clear();
        int64_t cur_ch = 128;
        for (int lv = 0; lv < 6; ++lv) {
            const int64_t out_ch = kCh[lv];
            for (int bi = 0; bi < 2; ++bi) {
                const std::string p = "encoder.down." + std::to_string(lv) + ".block." + std::to_string(bi) + ".";
                const int64_t in_ch = (bi == 0) ? cur_ch : out_ch;
                EncBlock b{};
                b.in_ch = in_ch;
                b.out_ch = out_ch;
                read_f32_vec(*file_, p + "norm1.weight", v);
                b.n1w = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                read_f32_vec(*file_, p + "norm1.bias", v);
                b.n1b = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                read_f32_vec(*file_, p + "norm2.weight", v);
                b.n2w = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                read_f32_vec(*file_, p + "norm2.bias", v);
                b.n2b = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                b.c1w = reinterpret_cast<float*>(load_conv3d_kt2_f16(*file_, p + "conv1.weight", out_ch, in_ch,
                                                                     enc_allocs_, enc_held_bytes_, what));
                read_f32_vec(*file_, p + "conv1.bias", v);
                b.c1b = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                b.c2w = reinterpret_cast<float*>(load_conv3d_kt2_f16(*file_, p + "conv2.weight", out_ch, out_ch,
                                                                     enc_allocs_, enc_held_bytes_, what));
                read_f32_vec(*file_, p + "conv2.bias", v);
                b.c2b = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                if (in_ch != out_ch) {
                    read_f32_vec(*file_, p + "nin_shortcut.weight", v);
                    b.scw = reinterpret_cast<float*>(up_f16_from_f32(v, enc_allocs_, enc_held_bytes_, what));
                    read_f32_vec(*file_, p + "nin_shortcut.bias", v);
                    b.scb = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                }
                enc_blocks_.push_back(b);
            }
            cur_ch = out_ch;
            if (lv < 4) {
                const std::string dp = "encoder.down." + std::to_string(lv) + ".downsample.conv.";
                EncDown d{};
                d.ch = out_ch;
                d.w = reinterpret_cast<float*>(load_conv3d_kt2_f16(*file_, dp + "weight", out_ch, out_ch, enc_allocs_,
                                                                   enc_held_bytes_, what));
                read_f32_vec(*file_, dp + "bias", v);
                d.b = up_f32(v, enc_allocs_, enc_held_bytes_, what);
                enc_downs_.push_back(d);
            }
        }
        read_f32_vec(*file_, "encoder.norm_out.weight", v);
        enc_norm_out_w_ = up_f32(v, enc_allocs_, enc_held_bytes_, what);
        read_f32_vec(*file_, "encoder.norm_out.bias", v);
        enc_norm_out_b_ = up_f32(v, enc_allocs_, enc_held_bytes_, what);
        enc_conv_out_w_ = reinterpret_cast<float*>(
            load_conv3d_kt2_f16(*file_, "encoder.conv_out.weight", 48, 1024, enc_allocs_, enc_held_bytes_, what));
        read_f32_vec(*file_, "encoder.conv_out.bias", v);
        enc_conv_out_b_ = up_f32(v, enc_allocs_, enc_held_bytes_, what);
        read_f32_vec(*file_, "quant_conv.weight", v);
        quant_conv_w_ = reinterpret_cast<float*>(up_f16_from_f32(v, enc_allocs_, enc_held_bytes_, what));
        read_f32_vec(*file_, "quant_conv.bias", v);
        quant_conv_b_ = up_f32(v, enc_allocs_, enc_held_bytes_, what);
        enc_loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        drop_encoder();
        return false;
    }
}

struct PH3ImageVae::EncScratch {
    std::vector<void*> allocs;
    int64_t cap_b = 0;
    int64_t cap_hw0 = 0;
    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;
    uint16_t* col16 = nullptr;

    void release(void* s) {
        if (!allocs.empty()) {
            if (s != nullptr) gpu::stream_sync(s);
            for (void* p : allocs) gpu::free(p);
            allocs.clear();
        }
        cap_b = 0;
        cap_hw0 = 0;
        a = b = c = nullptr;
        col16 = nullptr;
    }

    static uint64_t bytes_for(int64_t B, int64_t HW0) {
        const int64_t max_act = B * std::max<int64_t>(HW0 * 128, (HW0 / 4) * 256);
        const int64_t max_col =
            B * std::max<int64_t>({HW0 * 9 * 128, (HW0 / 4) * 9 * 256, (HW0 / 16) * 9 * 512,
                                   (HW0 / 256) * 9 * 1024, std::max<int64_t>(HW0 * 128, (HW0 / 4) * 256)});
        return static_cast<uint64_t>(max_act) * 12u + static_cast<uint64_t>(max_col) * 2u;
    }

    void ensure(int64_t B, int64_t HW0, void* s) {
        if (B <= cap_b && HW0 <= cap_hw0 && a != nullptr) return;
        release(s);
        const char* what = "image engine (P-H3-Image VAE enc tile)";
        const int64_t max_act = B * std::max<int64_t>(HW0 * 128, (HW0 / 4) * 256);
        const int64_t max_col =
            B * std::max<int64_t>({HW0 * 9 * 128, (HW0 / 4) * 9 * 256, (HW0 / 16) * 9 * 512,
                                   (HW0 / 256) * 9 * 1024, std::max<int64_t>(HW0 * 128, (HW0 / 4) * 256)});
        a = alloc<float>(allocs, max_act, what);
        b = alloc<float>(allocs, max_act, what);
        c = alloc<float>(allocs, max_act, what);
        col16 = alloc<uint16_t>(allocs, max_col, what);
        cap_b = B;
        cap_hw0 = HW0;
    }
};

void PH3ImageVae::encode_tile(const float* rgb_chw, int64_t H, int64_t W, EncScratch& sc,
                              std::vector<float>& moments_48) {
    std::vector<const float*> ptrs = {rgb_chw};
    std::vector<std::vector<float>> outs;
    encode_tiles_batch(ptrs, H, W, sc, outs);
    moments_48 = std::move(outs[0]);
}

void PH3ImageVae::encode_tiles_batch(const std::vector<const float*>& rgb_tiles, int64_t H, int64_t W, EncScratch& sc,
                                     std::vector<std::vector<float>>& moments_out) {
    const int64_t B = static_cast<int64_t>(rgb_tiles.size());
    if (B <= 0) return;
    const int64_t HW0 = H * W;
    std::vector<float> hwc_in(static_cast<size_t>(B * HW0 * 3));
    for (int64_t bi = 0; bi < B; ++bi) {
        const float* rgb_chw = rgb_tiles[static_cast<size_t>(bi)];
        float* dst = hwc_in.data() + static_cast<size_t>(bi * HW0 * 3);
        for (int64_t p = 0; p < HW0; ++p) {
            dst[static_cast<size_t>(p * 3 + 0)] = rgb_chw[0 * HW0 + p];
            dst[static_cast<size_t>(p * 3 + 1)] = rgb_chw[1 * HW0 + p];
            dst[static_cast<size_t>(p * 3 + 2)] = rgb_chw[2 * HW0 + p];
        }
    }

    sc.ensure(B, HW0, s_);
    float* a = sc.a;
    float* b = sc.b;
    float* c = sc.c;
    uint16_t* col16 = sc.col16;

    // conv_in: 3 -> 128
    gpu::copy(a, hwc_in.data(), hwc_in.size() * sizeof(float));
    im2col_3x3_f32_to_f16_batched(a, B, H, W, 3, 1, 1, col16, s_);
    conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(conv_in_w_), conv_in_b_, B * HW0, 128, 27, b, gemm_,
                         s_, /*half_sums=*/true);
    std::swap(a, b);   // a holds current feature map

    int64_t h = H, w = W;
    for (int lv = 0; lv < 6; ++lv) {
        for (int bi = 0; bi < 2; ++bi) {
            const EncBlock& blk = enc_blocks_[static_cast<size_t>(lv) * 2u + static_cast<size_t>(bi)];
            const int64_t hw = h * w;
            const int64_t bhw = B * hw;
            auto* b16 = reinterpret_cast<uint16_t*>(b);
            group_norm_silu_hwc_f16_batched(a, blk.n1w, blk.n1b, B, hw, blk.in_ch, b16, s_);
            im2col_3x3_f16_to_f16_batched(b16, B, h, w, blk.in_ch, 1, 1, col16, s_);
            conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(blk.c1w), blk.c1b, bhw, blk.out_ch,
                                 9 * blk.in_ch, c, gemm_, s_, /*half_sums=*/true);
            group_norm_silu_hwc_f16_batched(c, blk.n2w, blk.n2b, B, hw, blk.out_ch, b16, s_);
            im2col_3x3_f16_to_f16_batched(b16, B, h, w, blk.out_ch, 1, 1, col16, s_);
            conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(blk.c2w), blk.c2b, bhw, blk.out_ch,
                                 9 * blk.out_ch, c, gemm_, s_, /*half_sums=*/true);
            if (blk.in_ch != blk.out_ch) {
                f32_to_f16_clamped(a, col16, bhw * blk.in_ch, s_);
                conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(blk.scw), blk.scb, bhw, blk.out_ch,
                                     blk.in_ch, b, gemm_, s_, /*half_sums=*/true);
                add_f32_inplace(c, b, bhw * blk.out_ch, s_);
            } else {
                add_f32_inplace(c, a, bhw * blk.out_ch, s_);
            }
            std::swap(a, c);
        }
        if (lv < 4) {
            const EncDown& d = enc_downs_[static_cast<size_t>(lv)];
            im2col_3x3_f32_to_f16_batched(a, B, h, w, d.ch, 2, 0, col16, s_);
            h /= 2;
            w /= 2;
            conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(d.w), d.b, B * h * w, d.ch, 9 * d.ch, b,
                                 gemm_, s_, /*half_sums=*/true);
            std::swap(a, b);
        }
    }
    const int64_t hw = h * w;
    const int64_t bhw = B * hw;
    auto* b16 = reinterpret_cast<uint16_t*>(b);
    group_norm_silu_hwc_f16_batched(a, enc_norm_out_w_, enc_norm_out_b_, B, hw, 1024, b16, s_);
    im2col_3x3_f16_to_f16_batched(b16, B, h, w, 1024, 1, 1, col16, s_);
    conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(enc_conv_out_w_), enc_conv_out_b_, bhw, 48,
                         int64_t{9} * 1024, c, gemm_, s_, /*half_sums=*/true);
    f32_to_f16_clamped(c, col16, bhw * 48, s_);
    conv_gemm_f16_direct(col16, reinterpret_cast<const uint16_t*>(quant_conv_w_), quant_conv_b_, bhw, 48, 48, b, gemm_,
                         s_, /*half_sums=*/false);
    gpu::stream_sync(s_);

    std::vector<float> hwc_out(static_cast<size_t>(bhw * 48));
    gpu::copy(hwc_out.data(), b, hwc_out.size() * sizeof(float));

    moments_out.resize(static_cast<size_t>(B));
    for (int64_t bi = 0; bi < B; ++bi) {
        std::vector<float>& m = moments_out[static_cast<size_t>(bi)];
        m.resize(static_cast<size_t>(48 * hw));
        const float* src = hwc_out.data() + static_cast<size_t>(bi * hw * 48);
        for (int64_t p = 0; p < hw; ++p)
            for (int64_t ch = 0; ch < 48; ++ch) m[static_cast<size_t>(ch * hw + p)] = src[static_cast<size_t>(p * 48 + ch)];
    }
}

void PH3ImageVae::encode(const uint8_t* rgba, int64_t width, int64_t height, std::vector<float>& out_latent,
                         bool sample_posterior, std::vector<float>* out_logvar, bool tiled) {
    if (width <= 0 || height <= 0 || width % kVaeRatio != 0 || height % kVaeRatio != 0)
        throw std::invalid_argument("image engine (P-H3-Image VAE): image sides must be multiples of 16");
    const int64_t lat_h = height / kVaeRatio, lat_w = width / kVaeRatio;
    out_latent.assign(static_cast<size_t>(kLatCh * lat_h * lat_w), 0.f);
    if (out_logvar != nullptr) out_logvar->assign(static_cast<size_t>(kLatCh * lat_h * lat_w), 0.f);
    if (dry_) return;
    std::string err;
    if (!load_encoder(err)) throw std::runtime_error(err);

    // RGBA8 -> ImageNet normalized CHW [3][H][W] in parallel across rows
    std::vector<float> rgb(static_cast<size_t>(3 * height * width));
    {
        const int nt = (height < 64) ? 1 : std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8);
        auto conv_rows = [&](int tid) {
            const int64_t y0 = (height * tid) / nt;
            const int64_t y1 = (height * (tid + 1)) / nt;
            for (int64_t y = y0; y < y1; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    const uint8_t* px = rgba + (y * width + x) * 4;
                    for (int c = 0; c < 3; ++c)
                        rgb[static_cast<size_t>((c * height + y) * width + x)] =
                            (static_cast<float>(px[c]) / 255.f - kImageNetMean[c]) / kImageNetStd[c];
                }
            }
        };
        if (nt <= 1) {
            conv_rows(0);
        } else {
            std::vector<std::thread> th;
            th.reserve(static_cast<size_t>(nt - 1));
            for (int ti = 1; ti < nt; ++ti) th.emplace_back(conv_rows, ti);
            conv_rows(0);
            for (std::thread& x : th) x.join();
        }
    }

    std::vector<float> moments(static_cast<size_t>(48 * lat_h * lat_w));
    EncScratch sc;
    try {
        if (!tiled || (height <= kTileSize && width <= kTileSize)) {
            encode_tile(rgb.data(), height, width, sc, moments);
        } else {
            const TilePlan yp = split_tiles(height, kTileSize, kTileOverlapMin, kVaeRatio);
            const TilePlan xp = split_tiles(width, kTileSize, kTileOverlapMin, kVaeRatio);
            const size_t ny = yp.idx.size(), nx = xp.idx.size();
            const size_t n_tiles = ny * nx;
            std::vector<std::vector<std::vector<float>>> rows(ny);
            std::vector<std::vector<int64_t>> rh(ny), rw(ny);
            for (size_t i = 0; i < ny; ++i) {
                rows[i].resize(nx);
                rh[i].resize(nx);
                rw[i].resize(nx);
            }
            const int64_t th0 = yp.len[0], tw0 = xp.len[0];
            bool uniform = true;
            for (size_t i = 0; uniform && i < ny; ++i)
                if (yp.len[i] != th0) uniform = false;
            for (size_t j = 0; uniform && j < nx; ++j)
                if (xp.len[j] != tw0) uniform = false;

            if (uniform && n_tiles > 1) {
                size_t free_b = 0, total_b = 0;
                gpu::mem_info(&free_b, &total_b);
                const uint64_t one_tile_bytes = EncScratch::bytes_for(1, th0 * tw0);
                const uint64_t avail = free_b > (1024ull << 20) ? (free_b - (1024ull << 20)) / 2u : 0u;
                size_t batch_cap = one_tile_bytes > 0 ? static_cast<size_t>(avail / one_tile_bytes) : 1u;
                batch_cap = std::clamp<size_t>(batch_cap, 1u, std::min<size_t>(8u, n_tiles));

                std::vector<std::vector<float>> patches(batch_cap);
                for (size_t off = 0; off < n_tiles; off += batch_cap) {
                    const size_t cnt = std::min(batch_cap, n_tiles - off);
                    std::vector<const float*> ptrs(cnt);
                    for (size_t k = 0; k < cnt; ++k) {
                        const size_t idx = off + k;
                        const size_t ti = idx / nx, tj = idx % nx;
                        std::vector<float>& patch = patches[k];
                        patch.resize(static_cast<size_t>(3 * th0 * tw0));
                        for (int64_t c = 0; c < 3; ++c)
                            for (int64_t yy = 0; yy < th0; ++yy)
                                std::memcpy(patch.data() + (c * th0 + yy) * tw0,
                                            rgb.data() + (c * height + yp.idx[ti] + yy) * width + xp.idx[tj],
                                            static_cast<size_t>(tw0) * sizeof(float));
                        ptrs[k] = patch.data();
                    }
                    std::vector<std::vector<float>> outs;
                    encode_tiles_batch(ptrs, th0, tw0, sc, outs);
                    for (size_t k = 0; k < cnt; ++k) {
                        const size_t idx = off + k;
                        const size_t ti = idx / nx, tj = idx % nx;
                        rows[ti][tj] = std::move(outs[k]);
                        rh[ti][tj] = th0 / kVaeRatio;
                        rw[ti][tj] = tw0 / kVaeRatio;
                    }
                }
            } else {
                for (size_t i = 0; i < ny; ++i) {
                    for (size_t j = 0; j < nx; ++j) {
                        const int64_t th = yp.len[i], tw = xp.len[j];
                        std::vector<float> patch(static_cast<size_t>(3 * th * tw));
                        for (int64_t c = 0; c < 3; ++c)
                            for (int64_t yy = 0; yy < th; ++yy)
                                std::memcpy(patch.data() + (c * th + yy) * tw,
                                            rgb.data() + (c * height + yp.idx[i] + yy) * width + xp.idx[j],
                                            static_cast<size_t>(tw) * sizeof(float));
                        encode_tile(patch.data(), th, tw, sc, rows[i][j]);
                        rh[i][j] = th / kVaeRatio;
                        rw[i][j] = tw / kVaeRatio;
                    }
                }
            }
            // Blend tiles matching vae.py tiled_encode
            int64_t out_y = 0;
            for (size_t i = 0; i < ny; ++i) {
                int64_t out_x = 0, row_h = 0;
                for (size_t j = 0; j < nx; ++j) {
                    std::vector<float> t = rows[i][j];
                    int64_t th = rh[i][j], tw = rw[i][j];
                    if (i > 0) {
                        std::vector<float> bl;
                        blend_chw(rows[i - 1][j], 48, rh[i - 1][j], rw[i - 1][j], t, th, tw,
                                  yp.overlap[i - 1] / kVaeRatio, true, bl);
                        t = std::move(bl);
                    }
                    if (j > 0) {
                        std::vector<float> bl;
                        blend_chw(rows[i][j - 1], 48, rh[i][j - 1], rw[i][j - 1], t, th, tw,
                                  xp.overlap[j - 1] / kVaeRatio, false, bl);
                        t = std::move(bl);
                    }
                    const int64_t kh = (i + 1 < ny) ? (th - yp.overlap[i] / kVaeRatio) : th;
                    const int64_t kw = (j + 1 < nx) ? (tw - xp.overlap[j] / kVaeRatio) : tw;
                    for (int64_t c = 0; c < 48; ++c)
                        for (int64_t yy = 0; yy < kh; ++yy)
                            std::memcpy(moments.data() + (c * lat_h + out_y + yy) * lat_w + out_x,
                                        t.data() + (c * th + yy) * tw, static_cast<size_t>(kw) * sizeof(float));
                    row_h = kh;
                    out_x += kw;
                }
                out_y += row_h;
            }
        }
        sc.release(s_);
    } catch (...) {
        sc.release(s_);
        throw;
    }

    // Posterior sample (seed=42 matching ComfyUI H3ImageVAE IMAGE_ENCODE_SEED) and latent normalization
    const int64_t hw = lat_h * lat_w;
    const std::vector<float> eps =
        sample_posterior ? torch_cpu_randn(42u, static_cast<uint64_t>(kLatCh * hw)) : std::vector<float>{};
    for (int64_t c = 0; c < kLatCh; ++c) {
        const float mu_l = latents_mean_[static_cast<size_t>(c)];
        const float sd_l = latents_std_[static_cast<size_t>(c)];
        for (int64_t i = 0; i < hw; ++i) {
            const size_t idx = static_cast<size_t>(c * hw + i);
            const float mean = moments[idx];
            const float logvar = std::clamp(moments[static_cast<size_t>((kLatCh + c) * hw + i)], -30.f, 20.f);
            if (out_logvar != nullptr) (*out_logvar)[idx] = logvar;
            const float sample = sample_posterior ? (mean + std::exp(0.5f * logvar) * eps[idx]) : mean;
            out_latent[idx] = (sample - mu_l) / sd_l;
        }
    }
}

}  // namespace strata::image
