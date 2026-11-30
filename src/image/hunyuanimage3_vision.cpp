// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/hunyuanimage3_vision.cpp - see include/strata/image/hunyuanimage3_vision.hpp.
#include "strata/image/hunyuanimage3_vision.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/hunyuanimage3_kernels.hpp"
#include "strata/image/image_preprocess.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/safetensors.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cmath>
#include <stdexcept>

namespace strata::image {

namespace gpu = strata::gpu;

using strata::kernels::f16_from_f32;

HunyuanImage3Vision::HunyuanImage3Vision() = default;

HunyuanImage3Vision::~HunyuanImage3Vision() {
    vit_.drop_scratch();
    if (s_ != nullptr) gpu::stream_sync(s_);
    for (void* p : scratch_) gpu::free(p);
    for (void* p : weights_) gpu::free(p);
}

const float* HunyuanImage3Vision::vec(SafeTensors& st, const std::string& name, std::string& err) {
    const SafeTensor* t = st.find(name);
    if (t == nullptr) {
        err = "HunyuanImage 3.0 (SigLIP2): no tensor " + name;
        return nullptr;
    }
    weight_bytes_ += static_cast<uint64_t>(t->elements()) * 4u;
    if (dry_) return nullptr;
    const auto v = st.f32(name);
    float* d = alloc<float>(weights_, static_cast<int64_t>(v.size()), "image engine (HunyuanImage 3.0 SigLIP2)");
    gpu::copy(d, v.data(), v.size() * 4u);
    return d;
}

ImageVitNorm HunyuanImage3Vision::norm(SafeTensors& st, const std::string& name, std::string& err) {
    ImageVitNorm n;
    n.w = vec(st, name + ".weight", err);
    if (err.empty()) n.b = vec(st, name + ".bias", err);
    return n;
}

// a Linear's weight [out][in] (BF16 in the file) as the product's FP16 W[N][K], and its bias FP32
ImageVitLinear HunyuanImage3Vision::lin(SafeTensors& st, const std::string& name, std::string& err) {
    ImageVitLinear l;
    const SafeTensor* t = st.find(name + ".weight");
    if (t == nullptr || t->shape.size() != 2) {
        err = "HunyuanImage 3.0 (SigLIP2): no matrix " + name;
        return l;
    }
    l.out = t->shape[0];
    l.in = t->shape[1];
    weight_bytes_ += static_cast<uint64_t>(l.out) * static_cast<uint64_t>(l.in) * 2u;
    if (!dry_) {
        const auto w = st.f32(name + ".weight");
        std::vector<uint16_t> h(w.size());
        for (size_t i = 0; i < w.size(); ++i) h[i] = f16_from_f32(w[i]);
        uint16_t* d =
            alloc<uint16_t>(weights_, static_cast<int64_t>(h.size()), "image engine (HunyuanImage 3.0 SigLIP2)");
        gpu::copy(d, h.data(), h.size() * 2u);
        l.w16 = d;
    }
    l.bias = vec(st, name + ".bias", err);
    return l;
}

bool HunyuanImage3Vision::open(const std::string& vision, const std::string& dit, void* stream, std::string& err,
                               bool dry) {
    try {
        s_ = stream;
        dry_ = dry;
        SafeTensors vs(vision);
        const std::string pre = "vision_model.";
        patch_ = lin(vs, pre + "embeddings.patch_embedding", err);
        if (!err.empty()) return false;
        hidden_ = patch_.out;
        if (patch_.in != kPatch * kPatch * 3) {
            err = "HunyuanImage 3.0 (SigLIP2): the patch embedding reads " + std::to_string(patch_.in) +
                  " values, not a " + std::to_string(kPatch) + " x " + std::to_string(kPatch) + " RGB patch";
            return false;
        }
        if (hidden_ % kHeads != 0 || hidden_ / kHeads > kHeadPad) {
            err = "HunyuanImage 3.0 (SigLIP2): a hidden width of " + std::to_string(hidden_) + " is not " +
                  std::to_string(kHeads) + " heads of at most " + std::to_string(kHeadPad);
            return false;
        }
        const SafeTensor* pe = vs.find(pre + "embeddings.position_embedding.weight");
        if (pe == nullptr || pe->shape.size() != 2 || pe->shape[1] != hidden_) {
            err = "HunyuanImage 3.0 (SigLIP2): no positional grid";
            return false;
        }
        pos_side_ = static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(pe->shape[0]))));
        if (pos_side_ * pos_side_ != pe->shape[0]) {
            err = "HunyuanImage 3.0 (SigLIP2): the positional grid is not square";
            return false;
        }
        weight_bytes_ += static_cast<uint64_t>(pe->elements()) * 4u;
        if (!dry_) pos_ = vs.f32(pre + "embeddings.position_embedding.weight");
        n_layers_ = 0;
        while (vs.find(pre + "encoder.layers." + std::to_string(n_layers_) + ".layer_norm1.weight") != nullptr)
            ++n_layers_;
        if (n_layers_ == 0) {
            err = "HunyuanImage 3.0 (SigLIP2): no encoder layers";
            return false;
        }
        layers_.resize(static_cast<size_t>(n_layers_));
        for (int64_t i = 0; i < n_layers_; ++i) {
            const std::string p = pre + "encoder.layers." + std::to_string(i) + ".";
            ImageVitBlock& l = layers_[static_cast<size_t>(i)];
            l.norm1 = norm(vs, p + "layer_norm1", err);
            l.norm2 = norm(vs, p + "layer_norm2", err);
            l.q = lin(vs, p + "self_attn.q_proj", err);
            l.k = lin(vs, p + "self_attn.k_proj", err);
            l.v = lin(vs, p + "self_attn.v_proj", err);
            l.o = lin(vs, p + "self_attn.out_proj", err);
            l.fc1 = lin(vs, p + "mlp.fc1", err);
            l.fc2 = lin(vs, p + "mlp.fc2", err);
            if (!err.empty()) return false;
            if (l.q.out != hidden_ || l.fc2.out != hidden_ || l.fc1.out != l.fc2.in) {
                err = "HunyuanImage 3.0 (SigLIP2): layer " + std::to_string(i) + "'s shapes are not the model's";
                return false;
            }
            inter_ = l.fc1.out;
        }
        post_ = norm(vs, pre + "post_layernorm", err);
        if (!err.empty()) return false;
        SafeTensors ds(dit);
        al0_ = lin(ds, "vision_aligner.layers.0", err);
        if (!err.empty()) return false;
        al2_ = lin(ds, "vision_aligner.layers.2", err);
        if (!err.empty()) return false;
        if (al0_.in != hidden_ || al2_.in != al0_.out) {
            err = "HunyuanImage 3.0 (SigLIP2): the aligner does not read the vision model's width";
            return false;
        }
        out_ = al2_.out;
        if (!dry_ && !gemm_.init(s_, 16, err)) return false;
        ImageVitConfig vit_cfg;
        vit_cfg.hidden = hidden_;
        vit_cfg.heads = kHeads;
        vit_cfg.head_dim = hidden_ / kHeads;
        vit_cfg.inter = inter_;
        vit_cfg.eps = kEps;
        vit_cfg.norm = VitNormKind::layer_norm;
        vit_cfg.mlp = VitMlpKind::gelu_tanh;
        vit_cfg.rope = VitRopeKind::none;
        vit_cfg.qkv_fused = false;
        return vit_.init(vit_cfg, dry_ ? nullptr : &gemm_, s_, err, dry_);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

uint64_t HunyuanImage3Vision::adapter_scratch_bytes() const {
    const int64_t P = kMaxPatches, C = hidden_;
    uint64_t b = 0;
    b += static_cast<uint64_t>(P * patch_.in) * 2u;   // patches16_
    b += static_cast<uint64_t>(P * C) * 2u;           // a16_
    b += static_cast<uint64_t>(P * al0_.out) * 6u;    // al32_, al16_
    b += static_cast<uint64_t>(P * out_) * 4u;        // out32_
    b += static_cast<uint64_t>(P * C) * 8u;           // x32_, pos32_
    return b;
}

uint64_t HunyuanImage3Vision::scratch_bytes() const {
    return adapter_scratch_bytes() + vit_.scratch_bytes(kMaxPatches);
}

void HunyuanImage3Vision::grow() {
    if (x32_ != nullptr) return;
    const int64_t P = kMaxPatches, C = hidden_;
    const char* what = "image engine (HunyuanImage 3.0 SigLIP2)";
    patches16_ = alloc<uint16_t>(scratch_, P * patch_.in, what);
    a16_ = alloc<uint16_t>(scratch_, P * C, what);
    al16_ = alloc<uint16_t>(scratch_, P * al0_.out, what);
    x32_ = alloc<float>(scratch_, P * C, what);
    al32_ = alloc<float>(scratch_, P * al0_.out, what);
    out32_ = alloc<float>(scratch_, P * out_, what);
    pos32_ = alloc<float>(scratch_, P * C, what);
    held_bytes_ = adapter_scratch_bytes();
    vit_.ensure_scratch(P);
}

void HunyuanImage3Vision::drop_scratch() {
    vit_.drop_scratch();
    if (s_ != nullptr) gpu::stream_sync(s_);
    for (void* p : scratch_) gpu::free(p);
    scratch_.clear();
    patches16_ = a16_ = al16_ = nullptr;
    x32_ = al32_ = out32_ = pos32_ = nullptr;
    pos_ph_ = pos_pw_ = 0;
    held_bytes_ = 0;
}

bool HunyuanImage3Vision::rows(const float* patches, int64_t ph, int64_t pw, float* out, std::string& err) {
    if (dry_) {
        err = "HunyuanImage 3.0 (SigLIP2): the part was opened for its sizes only";
        return false;
    }
    const int64_t P = kMaxPatches, C = hidden_, n = ph * pw;
    if (n <= 0 || n > P) {
        err = "HunyuanImage 3.0 (SigLIP2): a " + std::to_string(ph) + " x " + std::to_string(pw) + " grid";
        return false;
    }
    try {
        grow();
        // the patches, FP16
        std::vector<uint16_t> h16(static_cast<size_t>(P * patch_.in));
        for (size_t i = 0; i < h16.size(); ++i) h16[i] = f16_from_f32(patches[i]);
        if (!gpu::copy(patches16_, h16.data(), h16.size() * 2u)) throw std::runtime_error(gpu::last_error());
        // the positional grid at this grid's size: bilinear antialiased resize of [side][side] -> [ph][pw]
        if (ph != pos_ph_ || pw != pos_pw_) {
            std::vector<float> grid(static_cast<size_t>(C * pos_side_ * pos_side_));
            for (int64_t q = 0; q < pos_side_ * pos_side_; ++q)
                for (int64_t c = 0; c < C; ++c)
                    grid[static_cast<size_t>(c * pos_side_ * pos_side_ + q)] = pos_[static_cast<size_t>(q * C + c)];
            const std::vector<float> rs =
                pil_resize_chw(grid, C, pos_side_, pos_side_, pw, ph, ResampleFilter::bilinear, false);
            std::vector<float> rows_pos(static_cast<size_t>(P * C));
            for (int64_t p = 0; p < P; ++p) {
                const int64_t src = p < n ? p : 0;
                for (int64_t c = 0; c < C; ++c)
                    rows_pos[static_cast<size_t>(p * C + c)] = rs[static_cast<size_t>(c * n + src)];
            }
            if (!gpu::copy(pos32_, rows_pos.data(), rows_pos.size() * 4u)) throw std::runtime_error(gpu::last_error());
            pos_ph_ = ph;
            pos_pw_ = pw;
        }
        gemm_.f16(patches16_, patch_.w16, x32_, P, C, patch_.in);
        hunyuanimage3_bias_add32(x32_, patch_.bias, P, C, s_);
        hunyuanimage3_add(x32_, pos32_, P * C, s_);
        vit_.forward(layers_, x32_, P, n);
        vit_.apply_norm16(x32_, post_, P, a16_);
        // the post-norm features, kept for the probe (FP16 as the aligner reads them)
        {
            std::vector<uint16_t> bits(static_cast<size_t>(P * C));
            gpu::stream_sync(s_);
            gpu::copy(bits.data(), a16_, bits.size() * 2u);
            last_hidden_.resize(bits.size());
            for (size_t i = 0; i < bits.size(); ++i) last_hidden_[i] = kernels::f32_from_f16(bits[i]);
        }
        gemm_.f16(a16_, al0_.w16, al32_, P, al0_.out, C);
        hunyuanimage3_bias_add32(al32_, al0_.bias, P, al0_.out, s_);
        qi_gelu_erf16(al32_, P * al0_.out, al16_, s_);
        gemm_.f16(al16_, al2_.w16, out32_, P, out_, al2_.in);
        hunyuanimage3_bias_add32(out32_, al2_.bias, P, out_, s_);
        gpu::stream_sync(s_);
        if (!gpu::copy(out, out32_, static_cast<size_t>(P * out_) * 4u)) throw std::runtime_error(gpu::last_error());
        return true;
    } catch (const std::exception& e) {
        err = std::string("HunyuanImage 3.0 (SigLIP2): ") + e.what();
        return false;
    }
}

}  // namespace strata::image
