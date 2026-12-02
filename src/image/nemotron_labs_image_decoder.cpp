// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/nemotron_labs_image_decoder.cpp - see include/strata/image/nemotron_labs_image_decoder.hpp.
#include "strata/image/nemotron_labs_image_decoder.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::image {

namespace gpu = strata::gpu;
using strata::kernels::f16_from_f32;

namespace {

constexpr const char* kWhat = "image engine (Nemotron-Labs-Image L24SQ)";

// FP32 linear projection for the narrow codebook embedding (`D_q = 24 -> C = 1024`) with bias.
void post_quant_proj(const float* zq, const float* w, const float* b, float* y, int64_t T, int64_t C, int64_t Dq,
                     void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(T * C)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t t = idx / C;
        const int64_t c = idx % C;
        const float* xrow = zq + t * Dq;
        const float* wrow = w + c * Dq;
        float acc = b != nullptr ? b[c] : 0.0f;
        for (int64_t k = 0; k < Dq; ++k) acc += xrow[k] * wrow[k];
        y[idx] = acc;
    });
}

// Add FP32 bias, apply tanh, and convert to FP16 for `decoder.ffn.0`.
void bias_tanh_f16(const float* x, const float* bias, uint16_t* y16, int64_t T, int64_t N, void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(T * N)), [=](sycl::id<1> id) {
        const auto idx = static_cast<int64_t>(id[0]);
        const int64_t col = idx % N;
        const float v = sycl::tanh(x[idx] + (bias != nullptr ? bias[col] : 0.0f));
        y16[idx] = f16_from_f32(v);
    });
}

// Add FP32 bias, unpack channel-first patches `(c=3, 16, 16)` from `[gh * gw, 768]`, clamp to `[-1, 1]`, and convert
// to RGBA8 (`A = 255`).
void unpack_patches_rgba8(const float* out32, const float* bias, uint8_t* rgba, int64_t gh, int64_t gw, void* s) {
    const int64_t H = gh * 16;
    const int64_t W = gw * 16;
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(H * W)), [=](sycl::id<1> id) {
        const auto p = static_cast<int64_t>(id[0]);
        const int64_t y = p / W;
        const int64_t x = p % W;
        const int64_t ih = y / 16;
        const int64_t py = y % 16;
        const int64_t iw = x / 16;
        const int64_t px = x % 16;
        const int64_t t = ih * gw + iw;
        const int64_t spatial = py * 16 + px;
        const float* row = out32 + t * 768;
        uint8_t* dst = rgba + p * 4;
        for (int c = 0; c < 3; ++c) {
            const int64_t col = static_cast<int64_t>(c) * 256 + spatial;
            float v = row[col] + (bias != nullptr ? bias[col] : 0.0f);
            v = sycl::clamp(v, -1.0f, 1.0f);
            const float scaled = sycl::rint((v + 1.0f) * 127.5f);
            dst[c] = static_cast<uint8_t>(sycl::clamp(scaled, 0.0f, 255.0f));
        }
        dst[3] = 255u;
    });
}

}  // namespace

NemotronLabsImageDecoder::NemotronLabsImageDecoder() = default;

NemotronLabsImageDecoder::~NemotronLabsImageDecoder() { release(); }

const float* NemotronLabsImageDecoder::load_vec(SafeTensors& st, const std::string& name, std::string& err) {
    const SafeTensor* t = st.find(name);
    if (t == nullptr) {
        err = "Nemotron-Labs-Image L24SQ: missing tensor " + name;
        return nullptr;
    }
    const uint64_t bytes = static_cast<uint64_t>(t->elements()) * sizeof(float);
    weight_bytes_ += bytes;
    if (dry_) return nullptr;
    const auto v = st.f32(name);
    float* d = alloc<float>(weights_, static_cast<int64_t>(v.size()), kWhat);
    if (!gpu::copy(d, v.data(), v.size() * sizeof(float))) {
        err = std::string(kWhat) + ": copy failed for " + name + ": " + gpu::last_error();
        return nullptr;
    }
    held_weights_ += bytes;
    return d;
}

ImageVitLinear NemotronLabsImageDecoder::load_lin16(SafeTensors& st, const std::string& name, bool with_bias,
                                                    std::string& err) {
    ImageVitLinear l;
    const SafeTensor* t = st.find(name + ".weight");
    if (t == nullptr || t->shape.size() != 2) {
        err = "Nemotron-Labs-Image L24SQ: missing 2D matrix " + name + ".weight";
        return l;
    }
    l.out = t->shape[0];
    l.in = t->shape[1];
    const uint64_t bytes = static_cast<uint64_t>(l.out) * static_cast<uint64_t>(l.in) * sizeof(uint16_t);
    weight_bytes_ += bytes;
    if (!dry_) {
        const auto w = st.f32(name + ".weight");
        std::vector<uint16_t> h(w.size());
        for (size_t i = 0; i < w.size(); ++i) h[i] = f16_from_f32(w[i]);
        uint16_t* d = alloc<uint16_t>(weights_, static_cast<int64_t>(h.size()), kWhat);
        if (!gpu::copy(d, h.data(), h.size() * sizeof(uint16_t))) {
            err = std::string(kWhat) + ": copy failed for " + name + ".weight: " + gpu::last_error();
            return l;
        }
        l.w16 = d;
        held_weights_ += bytes;
    }
    if (with_bias) l.bias = load_vec(st, name + ".bias", err);
    return l;
}

bool NemotronLabsImageDecoder::open(const std::string& path, void* stream, std::string& err, bool dry) {
    release();
    try {
        s_ = stream;
        dry_ = dry;
        SafeTensors st(path);

        const SafeTensor* cb = st.find("quantize.embedding.weight");
        if (cb == nullptr || cb->shape.size() != 2 || cb->shape[0] <= 0 || cb->shape[1] <= 0) {
            err = "Nemotron-Labs-Image L24SQ: missing or invalid quantize.embedding.weight";
            return false;
        }
        codebook_size_ = cb->shape[0];
        codebook_dim_ = cb->shape[1];
        if (!dry_) codebook_ = st.f32("quantize.embedding.weight");

        const SafeTensor* pq = st.find("post_quant_embed.weight");
        if (pq == nullptr || pq->shape.size() != 2 || pq->shape[1] != codebook_dim_) {
            err = "Nemotron-Labs-Image L24SQ: invalid post_quant_embed.weight";
            return false;
        }
        hidden_ = pq->shape[0];
        if (hidden_ <= 0 || hidden_ % kHeads != 0) {
            err = "Nemotron-Labs-Image L24SQ: hidden width " + std::to_string(hidden_) + " not divisible by " +
                  std::to_string(kHeads);
            return false;
        }
        head_dim_ = hidden_ / kHeads;
        post_quant_w_ = load_vec(st, "post_quant_embed.weight", err);
        if (!err.empty()) return false;
        post_quant_b_ = load_vec(st, "post_quant_embed.bias", err);
        if (!err.empty()) return false;

        int64_t n_blocks = 0;
        while (st.find("decoder.blocks." + std::to_string(n_blocks) + ".norm1.weight") != nullptr) ++n_blocks;
        if (n_blocks <= 0) {
            err = "Nemotron-Labs-Image L24SQ: no decoder.blocks.* tensors found";
            return false;
        }
        blocks_.resize(static_cast<size_t>(n_blocks));
        for (int64_t i = 0; i < n_blocks; ++i) {
            const std::string p = "decoder.blocks." + std::to_string(i) + ".";
            ImageVitBlock& b = blocks_[static_cast<size_t>(i)];
            b.norm1.w = load_vec(st, p + "norm1.weight", err);
            if (!err.empty()) return false;
            b.norm2.w = load_vec(st, p + "norm2.weight", err);
            if (!err.empty()) return false;
            b.q = load_lin16(st, p + "attn.q_proj", false, err);
            if (!err.empty()) return false;
            b.k = load_lin16(st, p + "attn.k_proj", false, err);
            if (!err.empty()) return false;
            b.v = load_lin16(st, p + "attn.v_proj", false, err);
            if (!err.empty()) return false;
            b.o = load_lin16(st, p + "attn.out_proj", false, err);
            if (!err.empty()) return false;
            b.fc1 = load_lin16(st, p + "mlp.gate_proj", false, err);
            if (!err.empty()) return false;
            b.up = load_lin16(st, p + "mlp.up_proj", false, err);
            if (!err.empty()) return false;
            b.fc2 = load_lin16(st, p + "mlp.down_proj", false, err);
            if (!err.empty()) return false;
            if (b.q.in != hidden_ || b.q.out != hidden_ || b.o.in != hidden_ || b.o.out != hidden_ ||
                b.fc1.in != hidden_ || b.up.in != hidden_ || b.fc1.out != b.up.out || b.fc2.in != b.fc1.out ||
                b.fc2.out != hidden_) {
                err = "Nemotron-Labs-Image L24SQ: block " + std::to_string(i) + " shape mismatch";
                return false;
            }
            inter_ = b.fc1.out;
        }

        final_norm_.w = load_vec(st, "decoder.norm.weight", err);
        if (!err.empty()) return false;
        ffn0_ = load_lin16(st, "decoder.ffn.0", true, err);
        if (!err.empty()) return false;
        conv_out_ = load_lin16(st, "decoder.conv_out", true, err);
        if (!err.empty()) return false;
        if (ffn0_.in != hidden_ || conv_out_.in != ffn0_.out || conv_out_.out != 3 * kPatch * kPatch) {
            err = "Nemotron-Labs-Image L24SQ: output head shape mismatch";
            return false;
        }
        ffn_dim_ = ffn0_.out;
        out_dim_ = conv_out_.out;

        if (!dry_ && !gemm_.init(s_, 16, err)) return false;
        ImageVitConfig cfg;
        cfg.hidden = hidden_;
        cfg.heads = kHeads;
        cfg.head_dim = head_dim_;
        cfg.inter = inter_;
        cfg.eps = kEps;
        cfg.norm = VitNormKind::rms_norm;
        cfg.mlp = VitMlpKind::swiglu;
        cfg.rope = VitRopeKind::split_2d_neox;
        cfg.rope_dim = head_dim_;
        cfg.has_qk_norm = false;
        cfg.qkv_fused = false;
        cfg.mlp_gate_up_fused = false;
        if (!vit_.init(cfg, dry_ ? nullptr : &gemm_, s_, err, dry_)) return false;
        open_ = true;
        return true;
    } catch (const std::exception& e) {
        release();
        err = e.what();
        return false;
    }
}

uint64_t NemotronLabsImageDecoder::scratch_bytes(int64_t gh, int64_t gw) const {
    const int64_t T = gh * gw;
    if (T <= 0) return 0;
    uint64_t b = vit_.scratch_bytes(T);
    b += static_cast<uint64_t>(T * codebook_dim_) * sizeof(float);       // zq32_
    b += static_cast<uint64_t>(T * hidden_) * sizeof(float);             // x32_
    b += static_cast<uint64_t>(T * hidden_) * sizeof(uint16_t);          // a16_
    b += static_cast<uint64_t>(T * ffn_dim_) * sizeof(float);            // ffn32_
    b += static_cast<uint64_t>(T * ffn_dim_) * sizeof(uint16_t);         // ffn16_
    b += static_cast<uint64_t>(T * out_dim_) * sizeof(float);            // out32_
    b += static_cast<uint64_t>(T * kPatch * kPatch * 4);                 // rgba_dev_
    b += static_cast<uint64_t>(2 * T * (head_dim_ / 2)) * sizeof(float); // cos_, sin_
    return b;
}

void NemotronLabsImageDecoder::ensure_scratch(int64_t T) {
    if (dry_ || T <= 0) return;
    if (cap_T_ >= T && x32_ != nullptr) return;
    drop_scratch();
    const int64_t half = head_dim_ / 2;
    zq32_ = alloc<float>(scratch_, T * codebook_dim_, kWhat);
    x32_ = alloc<float>(scratch_, T * hidden_, kWhat);
    a16_ = alloc<uint16_t>(scratch_, T * hidden_, kWhat);
    ffn32_ = alloc<float>(scratch_, T * ffn_dim_, kWhat);
    ffn16_ = alloc<uint16_t>(scratch_, T * ffn_dim_, kWhat);
    out32_ = alloc<float>(scratch_, T * out_dim_, kWhat);
    rgba_dev_ = alloc<uint8_t>(scratch_, T * kPatch * kPatch * 4, kWhat);
    cos_ = alloc<float>(scratch_, T * half, kWhat);
    sin_ = alloc<float>(scratch_, T * half, kWhat);
    vit_.ensure_scratch(T);
    cap_T_ = T;
    rope_gh_ = rope_gw_ = 0;
    held_scratch_ = scratch_bytes(T, 1) - vit_.scratch_bytes(T);
}

void NemotronLabsImageDecoder::drop_scratch() {
    vit_.drop_scratch();
    if (!scratch_.empty()) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : scratch_) gpu::free(p);
        scratch_.clear();
    }
    zq32_ = x32_ = ffn32_ = out32_ = cos_ = sin_ = nullptr;
    a16_ = ffn16_ = nullptr;
    rgba_dev_ = nullptr;
    cap_T_ = 0;
    rope_gh_ = rope_gw_ = 0;
    held_scratch_ = 0;
}

void NemotronLabsImageDecoder::release() {
    drop_scratch();
    if (!weights_.empty()) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : weights_) gpu::free(p);
        weights_.clear();
    }
    blocks_.clear();
    codebook_.clear();
    post_quant_w_ = post_quant_b_ = nullptr;
    final_norm_ = {};
    ffn0_ = {};
    conv_out_ = {};
    weight_bytes_ = 0;
    held_weights_ = 0;
    open_ = false;
}

bool NemotronLabsImageDecoder::decode_codes(const int32_t* codes, int64_t gh, int64_t gw, std::vector<uint8_t>& rgba,
                                            std::string& err) {
    if (!open_ || dry_) {
        err = "Nemotron-Labs-Image L24SQ: decoder is not opened";
        return false;
    }
    if (codes == nullptr || gh <= 0 || gw <= 0) {
        err = "Nemotron-Labs-Image L24SQ: invalid grid or null codes";
        return false;
    }
    const int64_t T = gh * gw;
    try {
        ensure_scratch(T);

        // 1. Codebook lookup + mandatory L2 normalization (l2_norm = true, eps = 1e-12).
        std::vector<float> zq_host(static_cast<size_t>(T * codebook_dim_));
        for (int64_t t = 0; t < T; ++t) {
            const int32_t idx = codes[t];
            if (idx < 0 || idx >= codebook_size_) {
                err = "Nemotron-Labs-Image L24SQ: code index " + std::to_string(idx) + " out of range [0, " +
                      std::to_string(codebook_size_) + ")";
                return false;
            }
            const float* src = codebook_.data() + static_cast<size_t>(idx) * static_cast<size_t>(codebook_dim_);
            float* dst = zq_host.data() + static_cast<size_t>(t * codebook_dim_);
            double ss = 0.0;
            for (int64_t d = 0; d < codebook_dim_; ++d) ss += static_cast<double>(src[d]) * static_cast<double>(src[d]);
            const float inv = static_cast<float>(1.0 / std::max(std::sqrt(ss), 1e-12));
            for (int64_t d = 0; d < codebook_dim_; ++d) dst[d] = src[d] * inv;
        }
        if (!gpu::copy_async(zq32_, zq_host.data(), zq_host.size() * sizeof(float), s_)) {
            err = std::string(kWhat) + ": upload zq failed: " + gpu::last_error();
            return false;
        }

        // 2. Build 2D split-NeoX RoPE cos/sin tables: first half = h axis (16 pairs), second half = w axis (16 pairs).
        const int64_t half = head_dim_ / 2;
        const int64_t quarter = head_dim_ / 4;
        if (rope_gh_ != gh || rope_gw_ != gw) {
            std::vector<double> inv_freq(static_cast<size_t>(quarter));
            for (int64_t j = 0; j < quarter; ++j)
                inv_freq[static_cast<size_t>(j)] =
                    1.0 / std::pow(kRopeTheta, static_cast<double>(2 * j) / static_cast<double>(half));
            std::vector<float> h_cos(static_cast<size_t>(T * half));
            std::vector<float> h_sin(static_cast<size_t>(T * half));
            for (int64_t ih = 0; ih < gh; ++ih) {
                for (int64_t iw = 0; iw < gw; ++iw) {
                    const int64_t t = ih * gw + iw;
                    float* cr = h_cos.data() + static_cast<size_t>(t * half);
                    float* sr = h_sin.data() + static_cast<size_t>(t * half);
                    for (int64_t j = 0; j < quarter; ++j) {
                        const double ah = static_cast<double>(ih) * inv_freq[static_cast<size_t>(j)];
                        const double aw = static_cast<double>(iw) * inv_freq[static_cast<size_t>(j)];
                        cr[j] = static_cast<float>(std::cos(ah));
                        sr[j] = static_cast<float>(std::sin(ah));
                        cr[quarter + j] = static_cast<float>(std::cos(aw));
                        sr[quarter + j] = static_cast<float>(std::sin(aw));
                    }
                }
            }
            if (!gpu::copy_async(cos_, h_cos.data(), h_cos.size() * sizeof(float), s_) ||
                !gpu::copy_async(sin_, h_sin.data(), h_sin.size() * sizeof(float), s_)) {
                err = std::string(kWhat) + ": upload RoPE tables failed: " + gpu::last_error();
                return false;
            }
            rope_gh_ = gh;
            rope_gw_ = gw;
        }

        // 3. post_quant_embed (24 -> 1024 + bias) -> 24 shared ImageVitRunner blocks.
        post_quant_proj(zq32_, post_quant_w_, post_quant_b_, x32_, T, hidden_, codebook_dim_, s_);
        const ImageVitRopeTables rope{cos_, sin_, half};
        vit_.forward(blocks_, x32_, T, T, &rope);

        // 4. Final RMSNorm -> Linear+tanh (1024 -> 3072) -> Linear (3072 -> 768) -> channel-first (3, 16, 16) unpack.
        vit_.apply_norm16(x32_, final_norm_, T, a16_);
        gemm_.f16(a16_, ffn0_.w16, ffn32_, T, ffn_dim_, hidden_);
        bias_tanh_f16(ffn32_, ffn0_.bias, ffn16_, T, ffn_dim_, s_);
        gemm_.f16(ffn16_, conv_out_.w16, out32_, T, out_dim_, ffn_dim_);
        unpack_patches_rgba8(out32_, conv_out_.bias, rgba_dev_, gh, gw, s_);

        const size_t nbytes = static_cast<size_t>(T * kPatch * kPatch * 4);
        rgba.resize(nbytes);
        if (!gpu::copy_async(rgba.data(), rgba_dev_, nbytes, s_) || !gpu::stream_sync(s_)) {
            err = std::string(kWhat) + ": download RGBA8 failed: " + gpu::last_error();
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::image
