// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_text.cpp - see include/strata/image/p_h3_image_text.hpp.
#include "strata/image/p_h3_image_text.hpp"

#include "dit_rows.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/comfy_quant_kernels.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/image_preprocess.hpp"
#include "strata/image/image_vit.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/flash_attn.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/kernels/qk_norm_rope.hpp"
#include "strata/prefill/gemm.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::image {

namespace gpu = strata::gpu;

namespace p_h3_image_text_detail {

using namespace dit_rows;

constexpr int64_t align64(int64_t x) { return (x + 63) & ~int64_t{63}; }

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

// RMSNorm x32 [T][C] -> y32 [T][C] (FP32)
void rms_norm_f32(const float* x, const float* w, int64_t T, int64_t C, float eps, float* y, void* stream) {
    sycl::queue& q = q_of(stream);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) T * 256, 256), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xr = x + t * C;
            float* yr = y + t * C;
            float ss = 0.f;
            for (int64_t c = lid; c < C; c += 256) {
                const float v = xr[c];
                ss += v * v;
            }
            const float inv = 1.f / sycl::sqrt(sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>()) / (float) C + eps);
            for (int64_t c = lid; c < C; c += 256) yr[c] = xr[c] * inv * w[c];
        });
    });
}

// Quantize FP32 x [T][K] with Regular Hadamard 256 into INT8 q [T][K] and per-row scale sx [T]
void quant_regular256_i8(const float* x, int64_t T, int64_t K, int8_t* out8, float* sx, void* stream) {
    sycl::queue& q = q_of(stream);
    const int64_t groups = K / 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) T * 256, 256), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const float* xr = x + t * K;
            float* buf = &smem[0];
            float amax = 0.f;
            for (int64_t g = 0; g < groups; ++g) {
                buf[lid] = xr[g * 256 + lid];
                sycl::group_barrier(it.get_group());
                const float v = regular256(buf, lid, it.get_group());
                amax = sycl::fmax(amax, sycl::fabs(v));
                sycl::group_barrier(it.get_group());
            }
            amax = sycl::reduce_over_group(it.get_group(), amax, sycl::maximum<float>());
            const float d = amax > 0.f ? amax / 127.f : 1.f;
            const float inv = amax > 0.f ? 127.f / amax : 0.f;
            if (lid == 0) sx[t] = d;
            int8_t* qr = out8 + t * K;
            for (int64_t g = 0; g < groups; ++g) {
                buf[lid] = xr[g * 256 + lid];
                sycl::group_barrier(it.get_group());
                const float v = regular256(buf, lid, it.get_group());
                const float sc = sycl::clamp(sycl::rint(v * inv), -127.f, 127.f);
                qr[g * 256 + lid] = (int8_t) sc;
                sycl::group_barrier(it.get_group());
            }
        });
    });
}

// Regular Hadamard 256 FP32 x [T][K] -> FP16 out16 [T][K] (for non-W8A8 fallback on rotated weights)
void regular256_f32_to_f16(const float* x, int64_t T, int64_t K, uint16_t* out16, void* stream) {
    sycl::queue& q = q_of(stream);
    const int64_t groups = K / 256;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>(256), h);
        h.parallel_for(sycl::nd_range<1>((size_t) (T * groups) * 256, 256), [=](sycl::nd_item<1> it) {
            const int64_t gi = (int64_t) it.get_group(0);
            const int lid = (int) it.get_local_id(0);
            const int64_t at = gi * 256 + lid;
            float* buf = &smem[0];
            buf[lid] = x[at];
            sycl::group_barrier(it.get_group());
            const float v = regular256(buf, lid, it.get_group());
            out16[at] = f16_from_f32(v);
        });
    });
}

// Scale int32 GEMM output [T][N] -> FP32 [T][N] (accumulate or overwrite)
void scale_i32_to_f32(const int32_t* y32i, const float* sx, const float* sw, int64_t T, int64_t N, float* out,
                      bool accumulate, void* stream) {
    sycl::queue& q = q_of(stream);
    const int64_t total = T * N;
    const size_t wg = 256;
    const size_t nwg = ((size_t) total + wg - 1) / wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * wg, wg), [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t) it.get_global_linear_id();
            if (idx >= total) return;
            const int64_t t = idx / N;
            const int64_t n = idx % N;
            const float v = (float) y32i[idx] * sx[t] * sw[n];
            out[idx] = accumulate ? out[idx] + v : v;
        });
    });
}

// BF16 [T][N] -> FP32 [T][N] (accumulate or overwrite)
void bf16_to_f32_out(const uint16_t* src, int64_t total, float* out, bool accumulate, void* stream) {
    sycl::queue& q = q_of(stream);
    const size_t wg = 256;
    const size_t nwg = ((size_t) total + wg - 1) / wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * wg, wg), [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t) it.get_global_linear_id();
            if (idx >= total) return;
            const uint32_t u = (uint32_t) src[idx] << 16;
            const float v = sycl::bit_cast<float>(u);
            out[idx] = accumulate ? out[idx] + v : v;
        });
    });
}

// SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu_f32(const float* gate, const float* up, int64_t total, float* out, void* stream) {
    sycl::queue& q = q_of(stream);
    const size_t wg = 256;
    const size_t nwg = ((size_t) total + wg - 1) / wg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nwg * wg, wg), [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t) it.get_global_linear_id();
            if (idx >= total) return;
            const float g = gate[idx];
            out[idx] = (g / (1.f + sycl::exp(-g))) * up[idx];
        });
    });
}

// Separate Q, K, V FP32 [T][H*D] / [T][KV*D] -> qk_norm_rope In adapter
struct SepQkvIn {
    const float *q, *k, *v;
    int64_t q_ld, kv_ld, hd;
    auto head(int which, int64_t t, int64_t h) const {
        const float* p = (which == 0 ? q + t * q_ld : (which == 1 ? k + t * kv_ld : v + t * kv_ld)) + h * hd;
        return [p](int64_t d) { return p[d]; };
    }
};

// FP32 GEMM Y[T][N] = X[T][K] @ W[N][K]^T * output_std[n] + output_mean[n], exact FP32 accumulation (for TextConnector)
void connector_gemm_f32(const float* X, const float* W, const float* out_std, const float* out_mean, int64_t T,
                        int64_t N, int64_t K, float* Y, void* stream) {
    sycl::queue& q = q_of(stream);
    // One sub-group of 32 computes one (t, n) dot product over K=12800; 8 outputs per work-group (256 threads).
    constexpr int64_t kRowsPerWg = 8;
    const int64_t total_out = T * N;
    const int64_t nwg = (total_out + kRowsPerWg - 1) / kRowsPerWg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((size_t) (nwg * 256), 256),
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const auto sg = it.get_sub_group();
                           const int lane = (int) sg.get_local_linear_id();
                           const int64_t job = (int64_t) it.get_group(0) * kRowsPerWg + (int64_t) sg.get_group_linear_id();
                           if (job >= total_out) return;
                           const int64_t t = job / N;
                           const int64_t n = job % N;
                           const float* xr = X + t * K;
                           const float* wr = W + n * K;
                           float acc = 0.f;
                           for (int64_t k = lane; k < K; k += 32) acc += xr[k] * wr[k];
                           const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                           if (lane == 0) Y[job] = sum * out_std[n] + out_mean[n];
                       });
    });
}

// Helper to load a BF16 or F32 tensor to FP32 vector on host
bool read_tensor_f32(const ComfyQuantFile& f, const std::string& name, std::vector<float>& out, std::string& err) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) {
        err = "p-h3-image text encoder: missing tensor " + name;
        return false;
    }
    const int64_t n = t->elements();
    out.resize((size_t) n);
    if (t->dtype == "F32") return f.f32(name, out.data());
    if (t->dtype == "BF16") return f.bf16(name, out.data());
    err = "p-h3-image text encoder: unsupported dtype " + t->dtype + " for " + name;
    return false;
}

// Helper to upload FP32 host vector to freshly allocated device memory (synchronous so caller's vector may be freed)
float* upload_f32(const std::vector<float>& v, std::vector<void*>& allocs, void* /*stream*/) {
    float* d = nullptr;
    if (!gpu::alloc_device(&d, v.size() * sizeof(float)))
        throw std::runtime_error(std::string("p-h3-image text encoder: GPU alloc: ") + gpu::last_error());
    allocs.push_back(d);
    if (!gpu::copy(d, v.data(), v.size() * sizeof(float)))
        throw std::runtime_error(std::string("p-h3-image text encoder: GPU copy: ") + gpu::last_error());
    return d;
}

// Helper to load a BF16 matrix tensor to FP16 on device (for Vision encoder)
uint16_t* upload_bf16_as_f16(const ComfyQuantFile& f, const std::string& name, std::vector<void*>& allocs,
                             void* /*stream*/) {
    const SafeTensor* t = f.tensors().find(name);
    if (t == nullptr) throw std::runtime_error("p-h3-image text encoder: missing " + name);
    const uint8_t* raw = nullptr;
    uint64_t bytes = 0;
    std::string err;
    if (!f.raw(name, raw, bytes, err)) throw std::runtime_error(err);
    const int64_t elems = t->elements();
    std::vector<uint16_t> h16((size_t) elems);
    if (t->dtype == "BF16") {
        const auto* src = reinterpret_cast<const uint16_t*>(raw);
        for (int64_t i = 0; i < elems; ++i) h16[(size_t) i] = kernels::f16_from_f32(kernels::f32_from_bf16(src[i]));
    } else if (t->dtype == "F32") {
        const auto* src = reinterpret_cast<const float*>(raw);
        for (int64_t i = 0; i < elems; ++i) h16[(size_t) i] = kernels::f16_from_f32(src[i]);
    } else if (t->dtype == "F16") {
        std::memcpy(h16.data(), raw, (size_t) elems * 2);
    } else {
        throw std::runtime_error("p-h3-image text encoder: unsupported dtype " + t->dtype + " for " + name);
    }
    uint16_t* d = nullptr;
    if (!gpu::alloc_device(&d, (size_t) elems * 2))
        throw std::runtime_error(std::string("p-h3-image text encoder: GPU alloc: ") + gpu::last_error());
    allocs.push_back(d);
    if (!gpu::copy(d, h16.data(), (size_t) elems * 2))
        throw std::runtime_error(std::string("p-h3-image text encoder: GPU copy: ") + gpu::last_error());
    return d;
}

}  // namespace p_h3_image_text_detail

using namespace p_h3_image_text_detail;

std::pair<int64_t, int64_t> p_h3_image_size_within_area(int64_t width, int64_t height, int64_t max_pixels,
                                                        int64_t grid) {
    const double scale = std::min(1.0, std::sqrt((double) max_pixels / (double) std::max<int64_t>(1, width * height)));
    auto snap = [&](int64_t side) {
        const int64_t s = (int64_t) std::nearbyint((double) side * scale / (double) grid) * grid;
        return std::max(grid, s);
    };
    return {snap(width), snap(height)};
}

std::pair<int64_t, int64_t> p_h3_image_smart_resize(int64_t width, int64_t height, int64_t factor,
                                                    int64_t min_pixels, int64_t max_pixels) {
    int64_t h_bar = std::max(factor, (int64_t) std::llround((double) height / (double) factor) * factor);
    int64_t w_bar = std::max(factor, (int64_t) std::llround((double) width / (double) factor) * factor);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt((double) (height * width) / (double) max_pixels);
        h_bar = std::max(factor, (int64_t) std::floor((double) height / beta / (double) factor) * factor);
        w_bar = std::max(factor, (int64_t) std::floor((double) width / beta / (double) factor) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / (double) (height * width));
        h_bar = (int64_t) std::ceil((double) height * beta / (double) factor) * factor;
        w_bar = (int64_t) std::ceil((double) width * beta / (double) factor) * factor;
    }
    return {w_bar, h_bar};
}

bool PH3ImageTextEncoder::open(const std::string& path, void* stream, std::string& err, bool dry) {
    close();
    file_ = std::make_unique<ComfyQuantFile>();
    if (!file_->open(path, err)) {
        file_.reset();
        return false;
    }

    const SafeTensor* emb = file_->tensors().find("model.language_model.embed_tokens.weight");
    const SafeTensor* proj = file_->tensors().find("text_connector.proj.weight");
    const SafeTensor* sink = file_->tensors().find("text_connector.sink_embedding");
    if (emb == nullptr || proj == nullptr || sink == nullptr || emb->shape.size() != 2 || emb->shape[1] != kHidden ||
        proj->shape.size() != 2 || proj->shape[0] != kConnectorOut || proj->shape[1] != kConnectorIn) {
        err = "p-h3-image text encoder: " + path + " is not a P-H3-Image text encoder safetensors file";
        file_.reset();
        return false;
    }
    if (file_->tensors().find("model.language_model.layers.35.mlp.down_proj.weight") == nullptr) {
        err = "p-h3-image text encoder: " + path + " does not have 36 LM layers";
        file_.reset();
        return false;
    }
    vocab_size_ = emb->shape[0];
    has_vision_ = file_->tensors().find("model.visual.blocks.23.mlp.linear_fc2.weight") != nullptr;
    s_ = stream;
    dry_ = dry;
    open_ = true;
    return true;
}

void PH3ImageTextEncoder::close() {
    file_.reset();
    s_ = nullptr;
    open_ = false;
    dry_ = false;
    has_vision_ = false;
    vocab_size_ = 0;
}

uint64_t PH3ImageTextEncoder::peak_bytes(int64_t T, int64_t max_pic_patches) const {
    // Strictly sequential: Vision -> LM (1 layer streamed) -> Connector.
    // LM 1 layer max weights (dequantized scratch): ~120 MiB + activations (T * 9728 * 4 * 3) + QKV + attention.
    const int64_t Tp = align64(std::max<int64_t>(T, 64));
    const uint64_t lm_bytes =
        uint64_t{200u << 20} +
        static_cast<uint64_t>(Tp) * (kHidden * 8u + kInter * 16u + kHeads * kHeadDim * 8u);
    const uint64_t conn_bytes =
        static_cast<uint64_t>(kConnectorOut) * static_cast<uint64_t>(kConnectorIn) * 4u +
        static_cast<uint64_t>(std::max<int64_t>(T, 1)) * (kConnectorIn + kConnectorOut) * 4u + (32u << 20);
    uint64_t vis_bytes = 0;
    if (max_pic_patches > 0) {
        // 24-layer ViT BF16 weights (~620 MiB as FP16) + scratch for max_pic_patches
        vis_bytes = uint64_t{720u << 20} + static_cast<uint64_t>(max_pic_patches) * (kVisInter * 12u + kVisHidden * 16u);
    }
    return std::max({lm_bytes, conn_bytes, vis_bytes});
}

bool PH3ImageTextEncoder::encode_vision_pics(const std::vector<QiRef>& refs, std::vector<VisionPic>& out,
                                             std::string& err) {
    out.clear();
    if (refs.empty()) return true;
    if (!has_vision_) {
        err = "p-h3-image text encoder: checkpoint lacks model.visual.* required for edit reference images";
        return false;
    }

    std::vector<void*> allocs;
    ImageVitRunner vit;
    prefill::Gemm gemm;
    auto cleanup = [&] {
        vit.drop_scratch();
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : allocs) gpu::free(p);
        allocs.clear();
    };

    try {
        if (!gemm.init(s_, 0, err)) {
            cleanup();
            return false;
        }
        ImageVitConfig cfg;
        cfg.hidden = kVisHidden;
        cfg.heads = kVisHeads;
        cfg.head_dim = kVisHeadDim;
        cfg.inter = kVisInter;
        cfg.eps = 1e-6f;
        cfg.norm = VitNormKind::layer_norm;
        cfg.mlp = VitMlpKind::gelu_tanh;
        cfg.rope = VitRopeKind::neox;
        cfg.rope_dim = kVisHeadDim;
        cfg.has_qk_norm = false;
        cfg.qkv_fused = true;
        if (!vit.init(cfg, &gemm, s_, err)) {
            cleanup();
            return false;
        }

        // Load patch_embed: [1024, 3, 2, 16, 16] -> temporal sum -> [1024, 3 * 16 * 16] FP16 on device
        std::vector<float> patch_w_f32, patch_b_f32, pos_embed;
        if (!read_tensor_f32(*file_, "model.visual.patch_embed.proj.weight", patch_w_f32, err) ||
            !read_tensor_f32(*file_, "model.visual.patch_embed.proj.bias", patch_b_f32, err) ||
            !read_tensor_f32(*file_, "model.visual.pos_embed.weight", pos_embed, err)) {
            cleanup();
            return false;
        }
        const int64_t pk = 3 * kVisPatch * kVisPatch;
        std::vector<uint16_t> patch_w16((size_t) (kVisHidden * pk));
        for (int64_t o = 0; o < kVisHidden; ++o) {
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t p = 0; p < kVisPatch * kVisPatch; ++p) {
                    const int64_t idx0 = (((o * 3 + c) * 2 + 0) * kVisPatch * kVisPatch) + p;
                    const int64_t idx1 = (((o * 3 + c) * 2 + 1) * kVisPatch * kVisPatch) + p;
                    const float sum = patch_w_f32[(size_t) idx0] + patch_w_f32[(size_t) idx1];
                    patch_w16[(size_t) (o * pk + c * kVisPatch * kVisPatch + p)] = kernels::f16_from_f32(sum);
                }
            }
        }
        uint16_t* d_patch_w = nullptr;
        if (!gpu::alloc_device(&d_patch_w, patch_w16.size() * 2) ||
            !gpu::copy(d_patch_w, patch_w16.data(), patch_w16.size() * 2)) {
            throw std::runtime_error(std::string("p-h3-image vision: patch_w alloc/copy: ") + gpu::last_error());
        }
        allocs.push_back(d_patch_w);
        const float* d_patch_b = upload_f32(patch_b_f32, allocs, s_);

        // Load 24 ViT blocks onto device
        std::vector<ImageVitBlock> blocks(kVisLayers);
        auto load_norm = [&](const std::string& pfx) -> ImageVitNorm {
            std::vector<float> w, b;
            if (!read_tensor_f32(*file_, pfx + ".weight", w, err) || !read_tensor_f32(*file_, pfx + ".bias", b, err))
                throw std::runtime_error(err);
            return {upload_f32(w, allocs, s_), upload_f32(b, allocs, s_)};
        };
        auto load_lin = [&](const std::string& pfx, int64_t out_n, int64_t in_k) -> ImageVitLinear {
            ImageVitLinear l;
            l.in = in_k;
            l.out = out_n;
            l.w16 = upload_bf16_as_f16(*file_, pfx + ".weight", allocs, s_);
            std::vector<float> b;
            if (!read_tensor_f32(*file_, pfx + ".bias", b, err)) throw std::runtime_error(err);
            l.bias = upload_f32(b, allocs, s_);
            return l;
        };
        for (int64_t i = 0; i < kVisLayers; ++i) {
            const std::string pfx = "model.visual.blocks." + std::to_string(i);
            ImageVitBlock& b = blocks[(size_t) i];
            b.norm1 = load_norm(pfx + ".norm1");
            b.norm2 = load_norm(pfx + ".norm2");
            b.qkv = load_lin(pfx + ".attn.qkv", 3 * kVisHidden, kVisHidden);
            b.o = load_lin(pfx + ".attn.proj", kVisHidden, kVisHidden);
            b.fc1 = load_lin(pfx + ".mlp.linear_fc1", kVisInter, kVisHidden);
            b.fc2 = load_lin(pfx + ".mlp.linear_fc2", kVisHidden, kVisInter);
        }

        struct Merger {
            ImageVitNorm norm;
            ImageVitLinear fc1, fc2;
            bool norm_merged = false;
        };
        auto load_merger = [&](const std::string& pfx, bool norm_merged) -> Merger {
            Merger m;
            m.norm_merged = norm_merged;
            m.norm = load_norm(pfx + ".norm");
            m.fc1 = load_lin(pfx + ".linear_fc1", 4096, 4096);
            m.fc2 = load_lin(pfx + ".linear_fc2", kHidden, 4096);
            return m;
        };
        const Merger main_merger = load_merger("model.visual.merger", false);
        const Merger deep_mergers[3] = {
            load_merger("model.visual.deepstack_merger_list.0", true),
            load_merger("model.visual.deepstack_merger_list.1", true),
            load_merger("model.visual.deepstack_merger_list.2", true),
        };
        constexpr int64_t kDeepLayers[3] = {5, 11, 17};

        out.reserve(refs.size());
        for (const QiRef& ref : refs) {
            // ComfyUI PH3ImageConditioning: _size_within_area(w, h, 1000000) -> smart_resize(h, w, 32, 3136, 12845056)
            auto [vw, vh] = p_h3_image_size_within_area(ref.width, ref.height, kVisionPixels, 32);
            std::vector<float> rgb = rgba8_to_rgb_chw(ref);
            if (vw != ref.width || vh != ref.height)
                rgb = pil_resize_chw(rgb, 3, ref.width, ref.height, vw, vh, ResampleFilter::lanczos, true);
            auto [sw, sh] = p_h3_image_smart_resize(vw, vh, 32, 3136, 12845056);
            if (sw != vw || sh != vh)
                rgb = pil_resize_chw(rgb, 3, vw, vh, sw, sh, ResampleFilter::bilinear, false);

            // Normalize to [-1, 1]
            for (float& v : rgb) v = (v / 255.f - 0.5f) / 0.5f;

            const int64_t ph = sh / kVisPatch;
            const int64_t pw = sw / kVisPatch;
            const int64_t T = ph * pw;
            const int64_t merged_rows = (ph / kVisMerge) * (pw / kVisMerge);

            // Build patches in 2x2 merge order + bilinear pos_embed (align_corners=true) + 2D RoPE cos/sin
            std::vector<uint16_t> patches16((size_t) (T * pk));
            std::vector<float> pos_interp((size_t) (T * kVisHidden));
            std::vector<float> cos_tab((size_t) (T * (kVisHeadDim / 2)));
            std::vector<float> sin_tab((size_t) (T * (kVisHeadDim / 2)));

            double inv_freq[16];
            for (int f = 0; f < 16; ++f) inv_freq[f] = std::pow(10000.0, -2.0 * (double) f / 32.0);

            auto coord = [&](int64_t i, int64_t n, int64_t& lo, int64_t& hi, float& frac) {
                const double g = n > 1 ? (double) i * (double) (kVisGrid - 1) / (double) (n - 1) : 0.0;
                lo = (int64_t) std::floor(g);
                hi = std::min(lo + 1, kVisGrid - 1);
                frac = (float) (g - (double) lo);
            };

            int64_t t = 0;
            for (int64_t y2 = 0; y2 < ph / kVisMerge; ++y2) {
                for (int64_t x2 = 0; x2 < pw / kVisMerge; ++x2) {
                    for (int64_t dy = 0; dy < kVisMerge; ++dy) {
                        for (int64_t dx = 0; dx < kVisMerge; ++dx, ++t) {
                            const int64_t py = y2 * kVisMerge + dy;
                            const int64_t px = x2 * kVisMerge + dx;
                            uint16_t* prow = patches16.data() + t * pk;
                            for (int64_t c = 0; c < 3; ++c)
                                for (int64_t ky = 0; ky < kVisPatch; ++ky)
                                    for (int64_t kx = 0; kx < kVisPatch; ++kx) {
                                        const float val =
                                            rgb[(size_t) ((c * sh + py * kVisPatch + ky) * sw + px * kVisPatch + kx)];
                                        prow[(c * kVisPatch + ky) * kVisPatch + kx] = kernels::f16_from_f32(val);
                                    }
                            int64_t y0 = 0, y1 = 0, x0 = 0, x1 = 0;
                            float fy = 0.f, fx = 0.f;
                            coord(py, ph, y0, y1, fy);
                            coord(px, pw, x0, x1, fx);
                            const float w00 = (1.f - fy) * (1.f - fx), w01 = (1.f - fy) * fx;
                            const float w10 = fy * (1.f - fx), w11 = fy * fx;
                            const float* p00 = pos_embed.data() + (y0 * kVisGrid + x0) * kVisHidden;
                            const float* p01 = pos_embed.data() + (y0 * kVisGrid + x1) * kVisHidden;
                            const float* p10 = pos_embed.data() + (y1 * kVisGrid + x0) * kVisHidden;
                            const float* p11 = pos_embed.data() + (y1 * kVisGrid + x1) * kVisHidden;
                            float* dp = pos_interp.data() + t * kVisHidden;
                            for (int64_t c = 0; c < kVisHidden; ++c)
                                dp[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];

                            float* cr = cos_tab.data() + t * (kVisHeadDim / 2);
                            float* sr = sin_tab.data() + t * (kVisHeadDim / 2);
                            for (int f = 0; f < 16; ++f) {
                                const double ay = (double) py * inv_freq[f];
                                const double ax = (double) px * inv_freq[f];
                                cr[f] = (float) std::cos(ay);
                                sr[f] = (float) std::sin(ay);
                                cr[16 + f] = (float) std::cos(ax);
                                sr[16 + f] = (float) std::sin(ax);
                            }
                        }
                    }
                }
            }

            // Per-picture device buffers
            std::vector<void*> pic_allocs;
            auto pic_free = [&] {
                if (s_ != nullptr) gpu::stream_sync(s_);
                for (void* p : pic_allocs) gpu::free(p);
                pic_allocs.clear();
            };
            try {
                uint16_t* d_patches = nullptr;
                float *d_x = nullptr, *d_pos = nullptr, *d_cos = nullptr, *d_sin = nullptr;
                uint16_t* d_m16 = nullptr;
                float *d_m32 = nullptr, *d_mout = nullptr;
                auto palloc = [&](auto*& ptr, size_t nbytes) {
                    if (!gpu::alloc_device(&ptr, nbytes))
                        throw std::runtime_error(std::string("p-h3-image vision: pic alloc: ") + gpu::last_error());
                    pic_allocs.push_back(ptr);
                };
                palloc(d_patches, patches16.size() * 2);
                palloc(d_x, (size_t) (T * kVisHidden) * 4);
                palloc(d_pos, pos_interp.size() * 4);
                palloc(d_cos, cos_tab.size() * 4);
                palloc(d_sin, sin_tab.size() * 4);
                palloc(d_m16, (size_t) (merged_rows * 4096) * 2);
                palloc(d_m32, (size_t) (merged_rows * 4096) * 4);
                palloc(d_mout, (size_t) (merged_rows * kHidden) * 4);

                if (!gpu::copy(d_patches, patches16.data(), patches16.size() * 2) ||
                    !gpu::copy(d_pos, pos_interp.data(), pos_interp.size() * 4) ||
                    !gpu::copy(d_cos, cos_tab.data(), cos_tab.size() * 4) ||
                    !gpu::copy(d_sin, sin_tab.data(), sin_tab.size() * 4))
                    throw std::runtime_error(std::string("p-h3-image vision: pic copy: ") + gpu::last_error());

                // Patch embedding: d_x = d_patches @ d_patch_w^T + d_patch_b + d_pos
                gemm.f16(d_patches, d_patch_w, d_x, T, kVisHidden, pk);
                qi_bias_add(d_x, d_patch_b, T, kVisHidden, s_, d_pos);

                auto run_merger = [&](const Merger& m, std::vector<float>& host_out) {
                    if (m.norm_merged) {
                        // LayerNorm(4096) after 2x2 merge (x is already contiguous in 2x2 merge order)
                        qi_layer_norm16(d_x, m.norm.w, m.norm.b, merged_rows, 4096, 1e-6f, d_m16, s_);
                    } else {
                        // LayerNorm(1024) before 2x2 merge
                        qi_layer_norm16(d_x, m.norm.w, m.norm.b, T, kVisHidden, 1e-6f, d_m16, s_);
                    }
                    gemm.f16(d_m16, m.fc1.w16, d_m32, merged_rows, 4096, 4096);
                    qi_bias_add(d_m32, m.fc1.bias, merged_rows, 4096, s_);
                    qi_gelu_erf16(d_m32, merged_rows * 4096, d_m16, s_);
                    gemm.f16(d_m16, m.fc2.w16, d_mout, merged_rows, kHidden, 4096);
                    qi_bias_add(d_mout, m.fc2.bias, merged_rows, kHidden, s_);
                    host_out.resize((size_t) (merged_rows * kHidden));
                    if (!gpu::copy_async(host_out.data(), d_mout, host_out.size() * 4, s_))
                        throw std::runtime_error(std::string("p-h3-image vision: merger copy: ") + gpu::last_error());
                    gpu::stream_sync(s_);
                };

                ImageVitRopeTables rope{d_cos, d_sin, kVisHeadDim / 2};
                vit.ensure_scratch(T);
                VisionPic vp;
                vp.grid_h = ph / kVisMerge;
                vp.grid_w = pw / kVisMerge;
                int deep_idx = 0;
                for (int64_t l = 0; l < kVisLayers; ++l) {
                    vit.run_block(blocks[(size_t) l], d_x, T, T, &rope);
                    if (deep_idx < 3 && l == kDeepLayers[deep_idx]) {
                        run_merger(deep_mergers[deep_idx], vp.deep[deep_idx]);
                        ++deep_idx;
                    }
                }
                run_merger(main_merger, vp.main);
                out.push_back(std::move(vp));
                pic_free();
            } catch (...) {
                pic_free();
                throw;
            }
        }

        cleanup();
        return true;
    } catch (const std::exception& e) {
        cleanup();
        err = e.what();
        return false;
    }
}

bool PH3ImageTextEncoder::run_lm(const std::vector<int32_t>& ids, const std::vector<VisionPic>& pics,
                                 const std::vector<int64_t>& pic_starts, std::vector<float> captured[5],
                                 std::string& err) {
    const int64_t T = (int64_t) ids.size();
    const int64_t Tp = align64(T);
    const bool use_w8 = prefill::Gemm::i8_usable(s_);

    // 1. Host token embedding lookup (supports int8_rotated with convrot=256 AND BF16)
    std::vector<float> x_host((size_t) (T * kHidden), 0.f);
    if (file_->has_matrix_quant("model.language_model.embed_tokens.weight")) {
        ComfyQuantMatrix emb_m;
        if (!file_->matrix("model.language_model.embed_tokens.weight", emb_m, err)) return false;
        for (int64_t t = 0; t < T; ++t) {
            const int32_t id = ids[(size_t) t];
            if (id < 0 || id >= vocab_size_) continue;
            float* row = x_host.data() + t * kHidden;
            file_->rows(emb_m, 0, id, id + 1, row);
            if (emb_m.rotate == 256) regular256_host(row, kHidden);
        }
    } else {
        const uint8_t* raw = nullptr;
        uint64_t bytes = 0;
        if (!file_->raw("model.language_model.embed_tokens.weight", raw, bytes, err)) return false;
        const SafeTensor* et = file_->tensors().find("model.language_model.embed_tokens.weight");
        const auto* src16 = reinterpret_cast<const uint16_t*>(raw);
        const auto* src32 = reinterpret_cast<const float*>(raw);
        for (int64_t t = 0; t < T; ++t) {
            const int32_t id = ids[(size_t) t];
            if (id < 0 || id >= vocab_size_) continue;
            float* row = x_host.data() + t * kHidden;
            if (et->dtype == "BF16") {
                for (int64_t c = 0; c < kHidden; ++c) row[c] = kernels::f32_from_bf16(src16[(int64_t) id * kHidden + c]);
            } else {
                std::memcpy(row, src32 + (int64_t) id * kHidden, (size_t) kHidden * 4);
            }
        }
    }

    // Overwrite image token spans with Vision embeddings
    for (size_t i = 0; i < pics.size(); ++i) {
        const int64_t at = pic_starts[i];
        const int64_t cnt = pics[i].grid_h * pics[i].grid_w;
        std::memcpy(x_host.data() + at * kHidden, pics[i].main.data(), (size_t) (cnt * kHidden) * 4);
    }

    // 2. Interleaved M-RoPE cos/sin [T][64] (mrope_section=[24, 20, 20], theta=5000000.0)
    std::vector<std::array<int32_t, 3>> pos3((size_t) T);
    {
        int64_t p = 0, c = 0;
        for (size_t i = 0; i < pics.size(); ++i) {
            const int64_t at = pic_starts[i];
            for (; c < at; ++c, ++p) pos3[(size_t) c] = {(int32_t) p, (int32_t) p, (int32_t) p};
            const int64_t gh = pics[i].grid_h, gw = pics[i].grid_w;
            for (int64_t j = 0; j < gh * gw; ++j)
                pos3[(size_t) (c + j)] = {(int32_t) p, (int32_t) (p + j / gw), (int32_t) (p + j % gw)};
            c += gh * gw;
            p += std::max(gh, gw);
        }
        for (; c < T; ++c, ++p) pos3[(size_t) c] = {(int32_t) p, (int32_t) p, (int32_t) p};
    }

    std::vector<float> cos_h((size_t) (T * 64)), sin_h((size_t) (T * 64));
    double inv_freq[64];
    for (int j = 0; j < 64; ++j) inv_freq[j] = std::pow(5000000.0, -2.0 * (double) j / 128.0);
    for (int64_t t = 0; t < T; ++t) {
        for (int j = 0; j < 64; ++j) {
            int axis = 0;
            if (j < 60 && (j % 3 == 1)) axis = 1;
            else if (j < 60 && (j % 3 == 2)) axis = 2;
            const double ang = (double) pos3[(size_t) t][(size_t) axis] * inv_freq[j];
            cos_h[(size_t) (t * 64 + j)] = (float) std::cos(ang);
            sin_h[(size_t) (t * 64 + j)] = (float) std::sin(ang);
        }
    }

    // 3. Allocate transient LM buffers (stream 1 layer at a time)
    std::vector<void*> allocs;
    prefill::Gemm gemm;
    auto cleanup = [&] {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : allocs) gpu::free(p);
        allocs.clear();
    };

    try {
        if (!gemm.init(s_, 0, err)) {
            cleanup();
            return false;
        }
        auto dalloc = [&](auto*& ptr, size_t nbytes) {
            if (!gpu::alloc_device(&ptr, std::max<size_t>(nbytes, 16)))
                throw std::runtime_error(std::string("p-h3-image lm: GPU alloc: ") + gpu::last_error());
            allocs.push_back(ptr);
        };

        float *d_x = nullptr, *d_norm = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_attn = nullptr, *d_gate = nullptr, *d_up = nullptr, *d_mlp = nullptr;
        float *d_cos = nullptr, *d_sin = nullptr;
        float *d_lnw = nullptr, *d_qn = nullptr, *d_kn = nullptr;
        uint16_t *d_q16 = nullptr, *d_k16 = nullptr, *d_v16 = nullptr;
        int8_t *d_x8 = nullptr, *d_w8 = nullptr;
        float *d_sx = nullptr, *d_sw = nullptr, *d_cb = nullptr;
        int8_t* d_w4 = nullptr;
        uint8_t* d_srel = nullptr;
        uint16_t *d_x16 = nullptr, *d_w16 = nullptr;
        int32_t* d_y32i = nullptr;

        dalloc(d_x, (size_t) (T * kHidden) * 4);
        dalloc(d_norm, (size_t) (T * kHidden) * 4);
        dalloc(d_q, (size_t) (T * kHeads * kHeadDim) * 4);
        dalloc(d_k, (size_t) (T * kKvHeads * kHeadDim) * 4);
        dalloc(d_v, (size_t) (T * kKvHeads * kHeadDim) * 4);
        dalloc(d_attn, (size_t) (T * kHeads * kHeadDim) * 4);
        dalloc(d_gate, (size_t) (T * kInter) * 4);
        dalloc(d_up, (size_t) (T * kInter) * 4);
        dalloc(d_mlp, (size_t) (T * kHidden) * 4);
        dalloc(d_cos, cos_h.size() * 4);
        dalloc(d_sin, sin_h.size() * 4);
        dalloc(d_lnw, (size_t) kHidden * 4);
        dalloc(d_qn, (size_t) kHeadDim * 4);
        dalloc(d_kn, (size_t) kHeadDim * 4);
        dalloc(d_q16, (size_t) (Tp * kHeads * kHeadDim) * 2);
        dalloc(d_k16, (size_t) (Tp * kKvHeads * kHeadDim) * 2);
        dalloc(d_v16, (size_t) (Tp * kKvHeads * kHeadDim) * 2);

        const int64_t max_k = kInter;
        const int64_t max_n = kInter;
        const int64_t max_nk = kInter * kHidden;   // 9728 * 2560
        dalloc(d_x8, (size_t) (T * max_k));
        dalloc(d_sx, (size_t) T * 4);
        dalloc(d_x16, (size_t) (T * max_k) * 2);
        dalloc(d_w4, (size_t) (max_nk / 2));
        dalloc(d_srel, (size_t) (max_nk / 16));
        dalloc(d_sw, (size_t) max_n * 4);
        dalloc(d_cb, size_t{16} * 4u);
        if (use_w8) {
            dalloc(d_w8, (size_t) max_nk);
            dalloc(d_y32i, (size_t) (T * max_n) * 4);
        } else {
            dalloc(d_w16, (size_t) max_nk * 2);
        }

        // Pre-upload all 36 layers' small norm weights + final norm once (~0.75 MiB total) so the loop needs no syncs.
        const int64_t layer_norm_floats = 2 * kHidden + 2 * kHeadDim;
        std::vector<float> all_norms_h((size_t) (kLayers * layer_norm_floats + kHidden));
        {
            std::vector<float> tmp_w;
            for (int64_t l = 0; l < kLayers; ++l) {
                const std::string pfx = "model.language_model.layers." + std::to_string(l);
                float* dst = all_norms_h.data() + l * layer_norm_floats;
                if (!read_tensor_f32(*file_, pfx + ".input_layernorm.weight", tmp_w, err)) throw std::runtime_error(err);
                std::memcpy(dst, tmp_w.data(), (size_t) kHidden * 4);
                if (!read_tensor_f32(*file_, pfx + ".post_attention_layernorm.weight", tmp_w, err))
                    throw std::runtime_error(err);
                std::memcpy(dst + kHidden, tmp_w.data(), (size_t) kHidden * 4);
                if (!read_tensor_f32(*file_, pfx + ".self_attn.q_norm.weight", tmp_w, err))
                    throw std::runtime_error(err);
                std::memcpy(dst + 2 * kHidden, tmp_w.data(), (size_t) kHeadDim * 4);
                if (!read_tensor_f32(*file_, pfx + ".self_attn.k_norm.weight", tmp_w, err))
                    throw std::runtime_error(err);
                std::memcpy(dst + 2 * kHidden + kHeadDim, tmp_w.data(), (size_t) kHeadDim * 4);
            }
            if (!read_tensor_f32(*file_, "model.language_model.norm.weight", tmp_w, err)) throw std::runtime_error(err);
            std::memcpy(all_norms_h.data() + kLayers * layer_norm_floats, tmp_w.data(), (size_t) kHidden * 4);
        }
        float* d_all_norms = upload_f32(all_norms_h, allocs, s_);
        (void) d_lnw;
        (void) d_qn;
        (void) d_kn;

        // Upload x, cos, sin, and zero-pad Q/K/V tails for flash_attn
        if (!gpu::copy(d_x, x_host.data(), x_host.size() * 4) ||
            !gpu::copy(d_cos, cos_h.data(), cos_h.size() * 4) ||
            !gpu::copy(d_sin, sin_h.data(), sin_h.size() * 4))
            throw std::runtime_error(std::string("p-h3-image lm: init copy: ") + gpu::last_error());
        if (Tp > T) {
            gpu::memset_async(d_q16 + T * kHeads * kHeadDim, 0, (size_t) ((Tp - T) * kHeads * kHeadDim) * 2, s_);
            gpu::memset_async(d_k16 + T * kKvHeads * kHeadDim, 0, (size_t) ((Tp - T) * kKvHeads * kHeadDim) * 2, s_);
            gpu::memset_async(d_v16 + T * kKvHeads * kHeadDim, 0, (size_t) ((Tp - T) * kKvHeads * kHeadDim) * 2, s_);
        }

        // Upload DeepStack slices for layers 0..2
        struct DeepDev {
            int64_t at = 0, cnt = 0;
            float* d[3] = {nullptr, nullptr, nullptr};
        };
        std::vector<DeepDev> deep_devs;
        for (size_t i = 0; i < pics.size(); ++i) {
            DeepDev dd;
            dd.at = pic_starts[i];
            dd.cnt = pics[i].grid_h * pics[i].grid_w;
            for (int k = 0; k < 3; ++k) {
                dalloc(dd.d[k], pics[i].deep[k].size() * 4);
                if (!gpu::copy(dd.d[k], pics[i].deep[k].data(), pics[i].deep[k].size() * 4))
                    throw std::runtime_error(std::string("p-h3-image lm: deepstack copy: ") + gpu::last_error());
            }
            deep_devs.push_back(dd);
        }

        // Helper: run one linear projection (w4a8, int8_rotated, or bf16) from FP32 input d_in [T][K] -> d_out [T][N]
        auto run_proj_safe = [&](const std::string& wname, const float* d_in, float* d_out, int64_t N, int64_t K,
                                 bool reuse_in, bool accumulate) {
            if (file_->has_matrix_quant(wname)) {
                ComfyQuantMatrix m;
                if (!file_->matrix(wname, m, err)) throw std::runtime_error(err);
                if (m.quant == ComfyQuantFormat::w4a8) {
                    if (!gpu::copy_async(d_w4, m.weight, (size_t) (N * K / 2), s_) ||
                        !gpu::copy_async(d_srel, m.s_rel, (size_t) (N * (K / m.group)), s_) ||
                        !gpu::copy_async(d_sw, m.s_channel, (size_t) N * 4, s_) ||
                        !gpu::copy_async(d_cb, m.codebook, size_t{16} * 4u, s_))
                        throw std::runtime_error(std::string("p-h3-image lm: w4a8 copy: ") + gpu::last_error());
                    if (use_w8) {
                        if (!reuse_in) quant_regular256_i8(d_in, T, K, d_x8, d_sx, s_);
                        comfy_w4a8_dequant_i8(d_w4, d_srel, d_cb, 0, N, N, K, m.group, d_w8, s_);
                        const bool fused =
                            prefill::Gemm::w8a8(d_x8, d_sx, d_w8, d_sw, nullptr, (void*) d_y32i, T, N, K, N, true, s_);
                        if (fused) {
                            bf16_to_f32_out(reinterpret_cast<const uint16_t*>(d_y32i), T * N, d_out, accumulate, s_);
                        } else {
                            scale_i32_to_f32(d_y32i, d_sx, d_sw, T, N, d_out, accumulate, s_);
                        }
                    } else {
                        if (!reuse_in) regular256_f32_to_f16(d_in, T, K, d_x16, s_);
                        comfy_w4a8_dequant16(d_w4, d_srel, d_sw, d_cb, 0, N, N, K, m.group, d_w16, s_);
                        gemm.f16(d_x16, d_w16, d_out, T, N, K, N, false, accumulate);
                    }
                    return;
                }
                // int8_rotated
                if (use_w8) {
                    if (!gpu::copy_async(d_w8, m.weight, (size_t) (N * K), s_) ||
                        !gpu::copy_async(d_sw, m.row_scale, (size_t) N * 4, s_))
                        throw std::runtime_error(std::string("p-h3-image lm: i8 copy: ") + gpu::last_error());
                    if (!reuse_in) quant_regular256_i8(d_in, T, K, d_x8, d_sx, s_);
                    const bool fused =
                        prefill::Gemm::w8a8(d_x8, d_sx, d_w8, d_sw, nullptr, (void*) d_y32i, T, N, K, N, true, s_);
                    if (fused) {
                        bf16_to_f32_out(reinterpret_cast<const uint16_t*>(d_y32i), T * N, d_out, accumulate, s_);
                    } else {
                        scale_i32_to_f32(d_y32i, d_sx, d_sw, T, N, d_out, accumulate, s_);
                    }
                } else {
                    std::vector<float> tmp((size_t) (N * K));
                    file_->rows(m, 0, 0, N, tmp.data());
                    std::vector<uint16_t> h16((size_t) (N * K));
                    for (int64_t i = 0; i < N * K; ++i) h16[(size_t) i] = kernels::f16_from_f32(tmp[(size_t) i]);
                    gpu::stream_sync(s_);
                    if (!gpu::copy(d_w16, h16.data(), h16.size() * 2))
                        throw std::runtime_error(std::string("p-h3-image lm: i8 f16 copy: ") + gpu::last_error());
                    if (!reuse_in) regular256_f32_to_f16(d_in, T, K, d_x16, s_);
                    gemm.f16(d_x16, d_w16, d_out, T, N, K, N, false, accumulate);
                }
                return;
            }
            // Unquantized BF16 / F32 fallback
            if (!reuse_in) qi_f32_to_f16(d_in, T * K, d_x16, s_);
            std::vector<float> wf;
            if (!read_tensor_f32(*file_, wname, wf, err)) throw std::runtime_error(err);
            std::vector<uint16_t> h16((size_t) (N * K));
            for (int64_t i = 0; i < N * K; ++i) h16[(size_t) i] = kernels::f16_from_f32(wf[(size_t) i]);
            uint16_t* tw = d_w16;
            if (tw == nullptr) {
                dalloc(d_w16, (size_t) max_nk * 2);
                tw = d_w16;
            }
            gpu::stream_sync(s_);
            if (!gpu::copy(tw, h16.data(), h16.size() * 2))
                throw std::runtime_error(std::string("p-h3-image lm: bf16 copy: ") + gpu::last_error());
            gemm.f16(d_x16, tw, d_out, T, N, K, N, false, accumulate);
        };

        constexpr int64_t kCapture[4] = {12, 18, 24, 30};   // 0-indexed -> layers [13, 19, 25, 31]
        int cap_slot = 0;

        for (int64_t l = 0; l < kLayers; ++l) {
            const std::string pfx = "model.language_model.layers." + std::to_string(l);
            const float* ln_in = d_all_norms + l * layer_norm_floats;
            const float* ln_post = ln_in + kHidden;
            const float* qn_w = ln_in + 2 * kHidden;
            const float* kn_w = qn_w + kHeadDim;

            // Input RMSNorm
            rms_norm_f32(d_x, ln_in, T, kHidden, 1e-6f, d_norm, s_);

            // Q, K, V projections
            run_proj_safe(pfx + ".self_attn.q_proj.weight", d_norm, d_q, kHeads * kHeadDim, kHidden, false, false);
            run_proj_safe(pfx + ".self_attn.k_proj.weight", d_norm, d_k, kKvHeads * kHeadDim, kHidden, true, false);
            run_proj_safe(pfx + ".self_attn.v_proj.weight", d_norm, d_v, kKvHeads * kHeadDim, kHidden, true, false);

            // QK RMSNorm + NeoX Interleaved M-RoPE -> FP16 q16, k16, v16
            kernels::qk::Shape sh;
            sh.T = T;
            sh.q_heads = kHeads;
            sh.kv_heads = kKvHeads;
            sh.head_dim = kHeadDim;
            sh.n_rot = kHeadDim;
            sh.wq = qn_w;
            sh.wk = kn_w;
            sh.eps = 1e-6f;
            sh.neox = true;
            sh.rope_first = false;
            sh.values = true;
            sh.tail = true;
            const SepQkvIn in_qkv{d_q, d_k, d_v, kHeads * kHeadDim, kKvHeads * kHeadDim, kHeadDim};
            const kernels::qk::Tables ang{d_cos, d_sin, kHeadDim / 2};
            const kernels::qk::Rows16 out_qkv{d_q16, d_k16, d_v16, kHeads, kKvHeads, kHeadDim, 1};
            kernels::qk::qk_norm_rope(q_of(s_), sh, in_qkv, ang, out_qkv);

            // Causal GQA Attention via shared flash_attn_tuned (also works without XMX via built-in FMA path)
            kernels::FlashAttnArgs fa;
            fa.q = d_q16;
            fa.q_ld = kHeads * kHeadDim;
            fa.k = d_k16;
            fa.v = d_v16;
            fa.kv_ld = kKvHeads * kHeadDim;
            fa.n_head = kHeads;
            fa.n_kv = kKvHeads;
            fa.head_dim = kHeadDim;
            fa.rows = T;
            fa.keys = T;
            fa.n_causal = T;
            fa.pos0 = 0;
            fa.first = 0;
            fa.row_end = T;
            fa.out = d_attn;
            fa.out_ld = kHeads * kHeadDim;
            fa.out_f32 = true;
            fa.scale = 1.f / std::sqrt((float) kHeadDim);
            if (!kernels::flash_attn_tuned(fa, s_))
                throw std::runtime_error("p-h3-image lm: flash_attn_tuned refused causal GQA shape");

            // O projection + residual
            run_proj_safe(pfx + ".self_attn.o_proj.weight", d_attn, d_x, kHidden, kHeads * kHeadDim, false, true);

            // Post-attention RMSNorm
            rms_norm_f32(d_x, ln_post, T, kHidden, 1e-6f, d_norm, s_);

            // SwiGLU MLP + residual
            run_proj_safe(pfx + ".mlp.gate_proj.weight", d_norm, d_gate, kInter, kHidden, false, false);
            run_proj_safe(pfx + ".mlp.up_proj.weight", d_norm, d_up, kInter, kHidden, true, false);
            swiglu_f32(d_gate, d_up, T * kInter, d_gate, s_);
            run_proj_safe(pfx + ".mlp.down_proj.weight", d_gate, d_x, kHidden, kInter, false, true);

            // DeepStack injection after layers 0, 1, 2
            if (l < 3) {
                for (const DeepDev& dd : deep_devs)
                    qi_axpy(d_x + dd.at * kHidden, dd.d[l], 1.f, dd.cnt * kHidden, s_);
            }

            // Capture unnormalized hidden states after layers [12, 18, 24, 30]
            if (cap_slot < 4 && l == kCapture[cap_slot]) {
                captured[cap_slot].resize((size_t) (T * kHidden));
                if (!gpu::copy_async(captured[cap_slot].data(), d_x, captured[cap_slot].size() * 4, s_))
                    throw std::runtime_error(std::string("p-h3-image lm: capture copy: ") + gpu::last_error());
                ++cap_slot;
            }
        }

        // Layer 36 = final-RMSNormed output after layer 35
        const float* ln_final = d_all_norms + kLayers * layer_norm_floats;
        rms_norm_f32(d_x, ln_final, T, kHidden, 1e-6f, d_norm, s_);
        captured[4].resize((size_t) (T * kHidden));
        if (!gpu::copy_async(captured[4].data(), d_norm, captured[4].size() * 4, s_))
            throw std::runtime_error(std::string("p-h3-image lm: final capture copy: ") + gpu::last_error());
        gpu::stream_sync(s_);

        cleanup();
        return true;
    } catch (const std::exception& e) {
        cleanup();
        err = e.what();
        return false;
    }
}

bool PH3ImageTextEncoder::run_connector(const std::vector<float> captured[5], int64_t T, std::vector<float>& out,
                                        std::string& err) {
    std::vector<float> in_mean, in_std, proj_w, out_mean, out_std, sink;
    if (!read_tensor_f32(*file_, "text_connector.input_mean", in_mean, err) ||
        !read_tensor_f32(*file_, "text_connector.input_std", in_std, err) ||
        !read_tensor_f32(*file_, "text_connector.proj.weight", proj_w, err) ||
        !read_tensor_f32(*file_, "text_connector.output_mean", out_mean, err) ||
        !read_tensor_f32(*file_, "text_connector.output_std", out_std, err) ||
        !read_tensor_f32(*file_, "text_connector.sink_embedding", sink, err))
        return false;

    // Concatenate and standardize [T][12800] on host
    std::vector<float> x_std((size_t) (T * kConnectorIn));
    for (int64_t t = 0; t < T; ++t) {
        float* dst = x_std.data() + t * kConnectorIn;
        for (int s = 0; s < 5; ++s) {
            const float* src = captured[s].data() + t * kHidden;
            const int64_t off = (int64_t) s * kHidden;
            for (int64_t c = 0; c < kHidden; ++c)
                dst[off + c] = (src[c] - in_mean[(size_t) (off + c)]) / in_std[(size_t) (off + c)];
        }
    }

    // Run exact FP32 projection on GPU and release immediately
    std::vector<void*> allocs;
    auto cleanup = [&] {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : allocs) gpu::free(p);
        allocs.clear();
    };
    try {
        float* d_x = upload_f32(x_std, allocs, s_);
        float* d_w = upload_f32(proj_w, allocs, s_);
        float* d_os = upload_f32(out_std, allocs, s_);
        float* d_om = upload_f32(out_mean, allocs, s_);
        float* d_y = nullptr;
        if (!gpu::alloc_device(&d_y, (size_t) (T * kConnectorOut) * 4))
            throw std::runtime_error(std::string("p-h3-image connector: GPU alloc: ") + gpu::last_error());
        allocs.push_back(d_y);

        connector_gemm_f32(d_x, d_w, d_os, d_om, T, kConnectorOut, kConnectorIn, d_y, s_);

        out.resize((size_t) (T * kConnectorOut));
        if (!gpu::copy_async(out.data(), d_y, out.size() * 4, s_))
            throw std::runtime_error(std::string("p-h3-image connector: copy: ") + gpu::last_error());
        gpu::stream_sync(s_);

        // Replace row 0 with sink_embedding
        if (T > 0) std::memcpy(out.data(), sink.data(), (size_t) kConnectorOut * 4);
        cleanup();
        return true;
    } catch (const std::exception& e) {
        cleanup();
        err = e.what();
        return false;
    }
}

bool PH3ImageTextEncoder::encode(const std::vector<int32_t>& ids, const std::vector<QiRef>& refs,
                                 PH3ImageTextOutput& out, std::string& err) {
    if (!open_ || dry_) {
        err = "p-h3-image text encoder is not open";
        return false;
    }

    // Stage 2a: Vision encoder (edit only; frees all vision VRAM before LM)
    std::vector<VisionPic> pics;
    if (!refs.empty()) {
        if (!encode_vision_pics(refs, pics, err)) return false;
    }

    // Expand <|image_pad|> placeholders in ids to each picture's merged token count
    std::vector<int32_t> expanded;
    std::vector<int64_t> pic_starts;
    if (pics.empty()) {
        expanded = ids.empty() ? std::vector<int32_t>{kEosId} : ids;
    } else {
        expanded.reserve(ids.size() + pics.size() * 1024);
        size_t pic_i = 0;
        for (size_t i = 0; i < ids.size();) {
            if (ids[i] == kImagePadId && pic_i < pics.size()) {
                // Consume contiguous run of <|image_pad|> tokens (either 1 placeholder or already expanded)
                size_t run_end = i;
                while (run_end < ids.size() && ids[run_end] == kImagePadId) ++run_end;
                const int64_t cnt = pics[pic_i].grid_h * pics[pic_i].grid_w;
                pic_starts.push_back((int64_t) expanded.size());
                expanded.insert(expanded.end(), (size_t) cnt, kImagePadId);
                ++pic_i;
                i = run_end;
            } else {
                expanded.push_back(ids[i]);
                ++i;
            }
        }
        if (pic_i != pics.size()) {
            err = "p-h3-image text encoder: prompt has " + std::to_string(pic_i) +
                  " <|image_pad|> placeholders for " + std::to_string(pics.size()) + " reference images";
            return false;
        }
    }

    const int64_t T = (int64_t) expanded.size();
    // Build token tags: 0 for vision spans including flanking <|vision_start|>/<|vision_end|>, 1 for text
    out.tags.assign((size_t) T, 1);
    for (size_t i = 0; i < pics.size(); ++i) {
        const int64_t a = std::max<int64_t>(0, pic_starts[i] - 1);
        const int64_t b = std::min<int64_t>(T, pic_starts[i] + pics[i].grid_h * pics[i].grid_w + 1);
        for (int64_t k = a; k < b; ++k) out.tags[(size_t) k] = 0;
    }

    // Stage 2b: 36-layer LM (frees all LM VRAM before connector)
    std::vector<float> captured[5];
    if (!run_lm(expanded, pics, pic_starts, captured, err)) return false;

    // Stage 2c: F32 TextConnector (frees all connector VRAM before returning)
    if (!run_connector(captured, T, out.states, err)) return false;
    out.rows = T;
    return true;
}

}  // namespace strata::image
