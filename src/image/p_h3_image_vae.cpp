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
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/platform/env.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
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
inline int64_t reflect_idx(int64_t p, int64_t n) {
    if (n <= 1) return 0;
    if (p < 0) return -p;
    if (p >= n) return 2 * n - 2 - p;
    return p;
}

// GroupNorm(32, eps=1e-6) + SiLU on HWC [H*W][C] FP32 -> [H*W][C] FP32.
void group_norm_silu_hwc(const float* in, const float* w, const float* b, int64_t HW, int64_t C, float* out, void* s) {
    constexpr int64_t kGroups = 32;
    constexpr int64_t kWG = 256;
    const int64_t gch = C / kGroups;
    const int64_t gn = HW * gch;
    q_of(s).parallel_for(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(kGroups * kWG)), sycl::range<1>(kWG)),
        [=](sycl::nd_item<1> it) {
            const int64_t g = static_cast<int64_t>(it.get_group_linear_id());
            const int64_t lane = static_cast<int64_t>(it.get_local_linear_id());
            const int64_t c0 = g * gch;
            float sum = 0.f, sq = 0.f;
            for (int64_t idx = lane; idx < gn; idx += kWG) {
                const int64_t p = idx / gch, dc = idx - p * gch;
                const float v = in[p * C + c0 + dc];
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
                const float y = (in[p * C + c] - mean) * inv * w[c] + b[c];
                out[p * C + c] = y / (1.f + sycl::exp(-y));
            }
        });
}

// im2col for 3x3 conv on HWC [H, W, Cin] -> FP32 [H_out * W_out, 9 * Cin] with reflect padding.
// pad_top/pad_left = 1 for stride 1 (symmetric 1,1,1,1); 0 for stride 2 (asymmetric 0,1,0,1).
void im2col_3x3_hwc(const float* in, int64_t H, int64_t W, int64_t Cin, int64_t stride, int64_t pad_tl, float* out,
                    void* s) {
    const int64_t Ho = stride == 1 ? H : H / 2;
    const int64_t Wo = stride == 1 ? W : W / 2;
    const int64_t K = 9 * Cin;
    const int64_t total = Ho * Wo * K;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
        const int64_t i = static_cast<int64_t>(id[0]);
        const int64_t k = i % K;
        const int64_t pos = i / K;
        const int64_t oy = pos / Wo, ox = pos - oy * Wo;
        const int64_t tap = k / Cin, ci = k - tap * Cin;
        const int64_t ky = tap / 3, kx = tap - ky * 3;
        const int64_t iy = reflect_idx(oy * stride + ky - pad_tl, H);
        const int64_t ix = reflect_idx(ox * stride + kx - pad_tl, W);
        out[i] = in[(iy * W + ix) * Cin + ci];
    });
}

void add_f32_inplace(float* a, const float* b, int64_t n, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(n)), [=](sycl::id<1> id) { a[id[0]] += b[id[0]]; });
}

// Direct F32 matmul for small/medium encoder convs (or GEMM via rows16 + gemm.f16):
// Using dit_rows::rows16 + gemm.f16 + dit_rows::rows_back is fast on XMX/Tensor Cores and keeps FP32 dynamic range.
void conv_gemm_f16(const float* col_f32, const uint16_t* w16, const float* bias, int64_t rows, int64_t Cout, int64_t K,
                   float* out_f32, uint16_t* tmp16, float* tmp_rs, prefill::Gemm& gemm, void* s) {
    dit_rows::rows16(dit_rows::Plain{col_f32, K}, rows, K, tmp16, tmp_rs, s);
    gemm.f16(tmp16, w16, out_f32, rows, Cout, K, Cout);
    dit_rows::rows_back(out_f32, tmp_rs, bias, rows, Cout, s);
}

// Extract kt=2 slice of [Cout][Cin][3][3][3] F32 conv weight -> [Cout][9 * Cin] FP16 (in (ky, kx, ci) order for HWC).
uint16_t* load_conv3d_kt2_f16(const ComfyQuantFile& f, const std::string& name, int64_t Cout, int64_t Cin,
                              std::vector<void*>& allocs, uint64_t& held, const char* what) {
    std::vector<float> w5;
    read_f32_vec(f, name, w5);
    if (static_cast<int64_t>(w5.size()) != Cout * Cin * 27)
        throw std::runtime_error("image engine (P-H3-Image VAE): unexpected 3D conv weight shape for " + name);
    std::vector<float> w2(static_cast<size_t>(Cout * 9 * Cin));
    for (int64_t co = 0; co < Cout; ++co) {
        for (int64_t ci = 0; ci < Cin; ++ci) {
            // [co][ci][kt=2][ky][kx] -> [co][(ky*3+kx)*Cin + ci]
            const float* src = w5.data() + ((co * Cin + ci) * 3 + 2) * 9;
            for (int64_t tap = 0; tap < 9; ++tap) w2[static_cast<size_t>((co * 9 + tap) * Cin + ci)] = src[tap];
        }
    }
    return up_f16_from_f32(w2, allocs, held, what);
}

}  // namespace p_h3_image_vae_detail

using namespace p_h3_image_vae_detail;

PH3ImageVae::~PH3ImageVae() { close(); }

void PH3ImageVae::close() {
    drop_all();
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
        use_w8_ = !dry_ && dec_is_int8_ && strata::env_get("NO_W8A8") == nullptr && prefill::Gemm::i8_usable(stream);

        // Read latents_mean / latents_std (present in file, fallback to vae.py constants)
        if (file_->tensors().find("latents_mean") != nullptr) read_f32_vec(*file_, "latents_mean", latents_mean_);
        else latents_mean_.assign(std::begin(kDefaultLatentsMean), std::end(kDefaultLatentsMean));
        if (file_->tensors().find("latents_std") != nullptr) read_f32_vec(*file_, "latents_std", latents_std_);
        else latents_std_.assign(std::begin(kDefaultLatentsStd), std::end(kDefaultLatentsStd));

        // Read small host post_quant_conv [24, 24, 1, 1, 1] + bias [24]
        read_f32_vec(*file_, "post_quant_conv.weight", post_quant_w_);
        read_f32_vec(*file_, "post_quant_conv.bias", post_quant_b_);

        // Estimate decoder & encoder VRAM sizes
        dec_weight_bytes_ = use_w8_ ? (2314ull << 20) : (4615ull << 20);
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
        for (void* p : dec_allocs_) gpu::free(p);
        dec_allocs_.clear();
    }
    dec_blocks_.clear();
    dec_held_bytes_ = 0;
    dec_loaded_ = false;
    x_emb_w16_ = proj_out_w16_ = nullptr;
    x_emb_b_ = reg_tok_ = norm_out_w_ = norm_out_b_ = proj_out_b_ = rope_cos_ = rope_sin_ = nullptr;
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

bool PH3ImageVae::load_decoder(std::string& err) {
    if (dec_loaded_ || dry_) return true;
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

        // Helper to load one linear layer (with optional [H, 3, D] -> [3, H, D] row permutation for to_qkv).
        auto load_lin = [&](const std::string& base, bool perm_qkv) -> ImageVitLinear {
            ImageVitLinear lin{};
            const std::string wname = base + ".weight";
            std::vector<float> bias;
            read_f32_vec(*file_, base + ".bias", bias);
            auto perm_row = [](int64_t dst) -> int64_t {
                // dst = (qkv * 32 + h) * 64 + d  <-  src = (h * 3 + qkv) * 64 + d
                const int64_t d = dst % kDecHeadDim;
                const int64_t qh = dst / kDecHeadDim;
                const int64_t qkv = qh / kDecHeads;
                const int64_t h = qh % kDecHeads;
                return (h * 3 + qkv) * kDecHeadDim + d;
            };
            if (perm_qkv) {
                std::vector<float> pb(bias.size());
                for (int64_t r = 0; r < static_cast<int64_t>(bias.size()); ++r)
                    pb[static_cast<size_t>(r)] = bias[static_cast<size_t>(perm_row(r))];
                bias = std::move(pb);
            }
            lin.bias = up_f32(bias, dec_allocs_, dec_held_bytes_, what);

            if (file_->has_matrix_quant(wname)) {
                ComfyQuantMatrix qm;
                if (!file_->matrix(wname, qm, err)) throw std::runtime_error(err);
                lin.out = qm.n;
                lin.in = qm.k;
                if (use_w8_) {
                    int8_t* w8_d = alloc<int8_t>(dec_allocs_, qm.n * qm.k, what);
                    float* sw_d = alloc<float>(dec_allocs_, qm.n, what);
                    if (perm_qkv) {
                        std::vector<int8_t> pw(static_cast<size_t>(qm.n * qm.k));
                        std::vector<float> ps(static_cast<size_t>(qm.n));
                        for (int64_t r = 0; r < qm.n; ++r) {
                            const int64_t sr = perm_row(r);
                            std::memcpy(pw.data() + r * qm.k, qm.weight + sr * qm.k, static_cast<size_t>(qm.k));
                            ps[static_cast<size_t>(r)] = qm.row_scale[sr];
                        }
                        gpu::copy(w8_d, pw.data(), pw.size());
                        gpu::copy(sw_d, ps.data(), ps.size() * sizeof(float));
                    } else {
                        gpu::copy(w8_d, qm.weight, static_cast<size_t>(qm.n * qm.k));
                        gpu::copy(sw_d, qm.row_scale, static_cast<size_t>(qm.n) * sizeof(float));
                    }
                    dec_held_bytes_ += static_cast<uint64_t>(qm.n * qm.k) + static_cast<uint64_t>(qm.n) * 4u;
                    lin.w8 = w8_d;
                    lin.sw = sw_d;
                } else {
                    // Non-W8A8 fallback: dequantize + inverse regular256 on CPU -> FP16
                    std::vector<float> wf(static_cast<size_t>(qm.n * qm.k));
                    file_->rows(qm, 0, 0, qm.n, wf.data());
                    if (qm.rotate == 256)
                        for (int64_t r = 0; r < qm.n; ++r) regular256_host(wf.data() + r * qm.k, qm.k);
                    if (perm_qkv) {
                        std::vector<float> pw(wf.size());
                        for (int64_t r = 0; r < qm.n; ++r) {
                            const int64_t sr = perm_row(r);
                            std::memcpy(pw.data() + r * qm.k, wf.data() + sr * qm.k,
                                        static_cast<size_t>(qm.k) * sizeof(float));
                        }
                        wf = std::move(pw);
                    }
                    lin.w16 = up_f16_from_f32(wf, dec_allocs_, dec_held_bytes_, what);
                }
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
                        const int64_t sr = perm_row(r);
                        std::memcpy(pw.data() + r * lin.in, wf.data() + sr * lin.in,
                                    static_cast<size_t>(lin.in) * sizeof(float));
                    }
                    wf = std::move(pw);
                }
                lin.w16 = up_f16_from_f32(wf, dec_allocs_, dec_held_bytes_, what);
            }
            return lin;
        };

        dec_blocks_.clear();
        dec_blocks_.reserve(kDecLayers);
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

void PH3ImageVae::decode(const float* latent, int64_t lat_h, int64_t lat_w, std::vector<uint8_t>& out_rgba,
                         bool tiled) {
    const int64_t H = lat_h * kVaeRatio, W = lat_w * kVaeRatio;
    out_rgba.assign(static_cast<size_t>(H * W * 4), 255);
    if (dry_) return;
    std::string err;
    if (!load_decoder(err)) throw std::runtime_error(err);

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
        decode_tile(z.data(), lat_h, lat_w, canvas);
    } else {
        const TilePlan yp = split_tiles(H, kTileSize, kTileOverlapMin, kVaeRatio);
        const TilePlan xp = split_tiles(W, kTileSize, kTileOverlapMin, kVaeRatio);
        std::vector<float> strip;
        int64_t strip_h = 0;
        int64_t out_y = 0;
        for (size_t i = 0; i < yp.idx.size(); ++i) {
            const int64_t zy0 = yp.idx[i] / kVaeRatio;
            const int64_t zth = yp.len[i] / kVaeRatio;
            const int64_t next_y_ov = (i + 1 < yp.idx.size()) ? yp.overlap[i] : 0;
            std::vector<float> new_strip;
            if (next_y_ov > 0) new_strip.assign(static_cast<size_t>(3 * next_y_ov * W), 0.f);
            std::vector<float> left_tail;
            int64_t left_w = 0;
            int64_t out_x = 0;
            int64_t tile_kept_h = 0;
            for (size_t j = 0; j < xp.idx.size(); ++j) {
                const int64_t zx0 = xp.idx[j] / kVaeRatio;
                const int64_t ztw = xp.len[j] / kVaeRatio;
                std::vector<float> z_tile(static_cast<size_t>(kLatCh * zth * ztw));
                for (int64_t c = 0; c < kLatCh; ++c)
                    for (int64_t yy = 0; yy < zth; ++yy)
                        std::memcpy(z_tile.data() + (c * zth + yy) * ztw,
                                    z.data() + (c * lat_h + zy0 + yy) * lat_w + zx0,
                                    static_cast<size_t>(ztw) * sizeof(float));
                std::vector<float> tile;
                decode_tile(z_tile.data(), zth, ztw, tile);
                int64_t th_px = zth * kVaeRatio, tw_px = ztw * kVaeRatio;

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
                if (j + 1 < xp.idx.size()) {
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

    // Finalize ImageNet -> [0, 1] -> RGBA8
    for (int64_t y = 0; y < H; ++y) {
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

void PH3ImageVae::encode_tile(const float* rgb_chw, int64_t H, int64_t W, std::vector<float>& moments_48) {
    const int64_t HW0 = H * W;
    std::vector<float> hwc_in(static_cast<size_t>(HW0 * 3));
    for (int64_t p = 0; p < HW0; ++p) {
        hwc_in[static_cast<size_t>(p * 3 + 0)] = rgb_chw[0 * HW0 + p];
        hwc_in[static_cast<size_t>(p * 3 + 1)] = rgb_chw[1 * HW0 + p];
        hwc_in[static_cast<size_t>(p * 3 + 2)] = rgb_chw[2 * HW0 + p];
    }

    std::vector<void*> tmp;
    const char* what = "image engine (P-H3-Image VAE enc tile)";
    auto cleanup = [&] {
        if (!tmp.empty()) {
            gpu::stream_sync(s_);
            for (void* p : tmp) gpu::free(p);
            tmp.clear();
        }
    };
    try {
        // Max intermediate sizes across levels for tile H x W:
        // Level 0: H*W * 128 (im2col: H*W * 1152); Level 1: (H/2*W/2) * 256 (im2col: * 2304)
        const int64_t max_act = std::max<int64_t>(HW0 * 128, (HW0 / 4) * 256);
        const int64_t max_col = std::max<int64_t>({HW0 * 9 * 128, (HW0 / 4) * 9 * 256, (HW0 / 16) * 9 * 512,
                                                   (HW0 / 256) * 9 * 1024});
        float* a = alloc<float>(tmp, max_act, what);
        float* b = alloc<float>(tmp, max_act, what);
        float* c = alloc<float>(tmp, max_act, what);
        float* col = alloc<float>(tmp, max_col, what);
        uint16_t* col16 = alloc<uint16_t>(tmp, max_col, what);
        float* rs = alloc<float>(tmp, HW0, what);

        // conv_in: 3 -> 128
        gpu::copy(a, hwc_in.data(), hwc_in.size() * sizeof(float));
        im2col_3x3_hwc(a, H, W, 3, 1, 1, col, s_);
        conv_gemm_f16(col, reinterpret_cast<const uint16_t*>(conv_in_w_), conv_in_b_, HW0, 128, 27, b, col16, rs,
                      gemm_, s_);
        std::swap(a, b);   // a holds current feature map

        int64_t h = H, w = W;
        for (int lv = 0; lv < 6; ++lv) {
            for (int bi = 0; bi < 2; ++bi) {
                const EncBlock& blk = enc_blocks_[static_cast<size_t>(lv) * 2u + static_cast<size_t>(bi)];
                const int64_t hw = h * w;
                group_norm_silu_hwc(a, blk.n1w, blk.n1b, hw, blk.in_ch, b, s_);
                im2col_3x3_hwc(b, h, w, blk.in_ch, 1, 1, col, s_);
                conv_gemm_f16(col, reinterpret_cast<const uint16_t*>(blk.c1w), blk.c1b, hw, blk.out_ch, 9 * blk.in_ch,
                              c, col16, rs, gemm_, s_);
                group_norm_silu_hwc(c, blk.n2w, blk.n2b, hw, blk.out_ch, b, s_);
                im2col_3x3_hwc(b, h, w, blk.out_ch, 1, 1, col, s_);
                conv_gemm_f16(col, reinterpret_cast<const uint16_t*>(blk.c2w), blk.c2b, hw, blk.out_ch, 9 * blk.out_ch,
                              c, col16, rs, gemm_, s_);
                if (blk.in_ch != blk.out_ch) {
                    conv_gemm_f16(a, reinterpret_cast<const uint16_t*>(blk.scw), blk.scb, hw, blk.out_ch, blk.in_ch, b,
                                  col16, rs, gemm_, s_);
                    add_f32_inplace(c, b, hw * blk.out_ch, s_);
                } else {
                    add_f32_inplace(c, a, hw * blk.out_ch, s_);
                }
                std::swap(a, c);
            }
            if (lv < 4) {
                const EncDown& d = enc_downs_[static_cast<size_t>(lv)];
                im2col_3x3_hwc(a, h, w, d.ch, 2, 0, col, s_);
                h /= 2;
                w /= 2;
                conv_gemm_f16(col, reinterpret_cast<const uint16_t*>(d.w), d.b, h * w, d.ch, 9 * d.ch, b, col16, rs,
                              gemm_, s_);
                std::swap(a, b);
            }
        }
        const int64_t hw = h * w;
        group_norm_silu_hwc(a, enc_norm_out_w_, enc_norm_out_b_, hw, 1024, b, s_);
        im2col_3x3_hwc(b, h, w, 1024, 1, 1, col, s_);
        conv_gemm_f16(col, reinterpret_cast<const uint16_t*>(enc_conv_out_w_), enc_conv_out_b_, hw, 48,
                      int64_t{9} * 1024, c, col16, rs, gemm_, s_);
        conv_gemm_f16(c, reinterpret_cast<const uint16_t*>(quant_conv_w_), quant_conv_b_, hw, 48, 48, b, col16, rs,
                      gemm_, s_);
        gpu::stream_sync(s_);

        std::vector<float> hwc_out(static_cast<size_t>(hw * 48));
        gpu::copy(hwc_out.data(), b, hwc_out.size() * sizeof(float));
        cleanup();

        moments_48.resize(static_cast<size_t>(48 * hw));
        for (int64_t p = 0; p < hw; ++p)
            for (int64_t ch = 0; ch < 48; ++ch) moments_48[static_cast<size_t>(ch * hw + p)] = hwc_out[static_cast<size_t>(p * 48 + ch)];
    } catch (...) {
        cleanup();
        throw;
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

    // RGBA8 -> ImageNet normalized CHW [3][H][W]
    std::vector<float> rgb(static_cast<size_t>(3 * height * width));
    for (int64_t y = 0; y < height; ++y) {
        for (int64_t x = 0; x < width; ++x) {
            const uint8_t* px = rgba + (y * width + x) * 4;
            for (int c = 0; c < 3; ++c)
                rgb[static_cast<size_t>((c * height + y) * width + x)] =
                    (static_cast<float>(px[c]) / 255.f - kImageNetMean[c]) / kImageNetStd[c];
        }
    }

    std::vector<float> moments(static_cast<size_t>(48 * lat_h * lat_w));
    if (!tiled || (height <= kTileSize && width <= kTileSize)) {
        encode_tile(rgb.data(), height, width, moments);
    } else {
        const TilePlan yp = split_tiles(height, kTileSize, kTileOverlapMin, kVaeRatio);
        const TilePlan xp = split_tiles(width, kTileSize, kTileOverlapMin, kVaeRatio);
        const size_t ny = yp.idx.size(), nx = xp.idx.size();
        std::vector<std::vector<std::vector<float>>> rows(ny);
        std::vector<std::vector<int64_t>> rh(ny), rw(ny);
        for (size_t i = 0; i < ny; ++i) {
            rows[i].resize(nx);
            rh[i].resize(nx);
            rw[i].resize(nx);
            for (size_t j = 0; j < nx; ++j) {
                const int64_t th = yp.len[i], tw = xp.len[j];
                std::vector<float> patch(static_cast<size_t>(3 * th * tw));
                for (int64_t c = 0; c < 3; ++c)
                    for (int64_t yy = 0; yy < th; ++yy)
                        std::memcpy(patch.data() + (c * th + yy) * tw,
                                    rgb.data() + (c * height + yp.idx[i] + yy) * width + xp.idx[j],
                                    static_cast<size_t>(tw) * sizeof(float));
                encode_tile(patch.data(), th, tw, rows[i][j]);
                rh[i][j] = th / kVaeRatio;
                rw[i][j] = tw / kVaeRatio;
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
                    blend_chw(rows[i - 1][j], 48, rh[i - 1][j], rw[i - 1][j], t, th, tw, yp.overlap[i - 1] / kVaeRatio,
                              true, bl);
                    t = std::move(bl);
                }
                if (j > 0) {
                    std::vector<float> bl;
                    blend_chw(rows[i][j - 1], 48, rh[i][j - 1], rw[i][j - 1], t, th, tw, xp.overlap[j - 1] / kVaeRatio,
                              false, bl);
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
