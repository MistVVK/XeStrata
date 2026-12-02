// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/image_vit.cpp - see include/strata/image/image_vit.hpp.
#include "strata/image/image_vit.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/image/gpu_buf.hpp"
#include "strata/image/qi_kernels.hpp"
#include "strata/image/qi_sdpa_ex.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qk_norm_rope.hpp"
#include "strata/kernels/rows_i8.hpp"
#include "strata/prefill/kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::image {

namespace image_vit_detail {

using strata::kernels::f16_from_f32;

// Pack FP32 qkv [T][3 * inner] (with optional per-projection biases) into head-padded FP16 q16, k16, v16 [T][H][128]
// for `qi_attention_cross` when head_dim is neither 64 nor 128 (e.g. SigLIP2 head_dim = 72).
// Rows past `n_keys` in k16/v16 are zeroed so padded patches attend only to the real keys.
void heads_to_padded128(const float* qkv, const float* bq, const float* bk, const float* bv, int64_t P, int64_t n_keys,
                        int64_t inner, int64_t H, int64_t D, float q_scale, uint16_t* q16, uint16_t* k16, uint16_t* v16,
                        void* s) {
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(H * P * 128)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const int64_t d = i % 128, h = (i / 128) % H, p = i / (128 * H);
        const int64_t col = h * D + d;
        const float val = d < D ? (qkv[p * 3 * inner + col] + (bq != nullptr ? bq[col] : 0.f)) * q_scale : 0.f;
        q16[i] = d < D ? f16_from_f32(val) : static_cast<uint16_t>(0);
    });
    q_of(s).parallel_for(sycl::range<1>(static_cast<size_t>(2 * H * P * 128)), [=](sycl::id<1> id) {
        const auto i = static_cast<int64_t>(id[0]);
        const bool side = i >= H * P * 128;
        const auto j = side ? i - H * P * 128 : i;
        const int64_t d = j % 128, h = (j / 128) % H, p = j / (128 * H);
        const float* row = qkv + p * 3 * inner + (side ? 2 * inner : inner);
        const float* b = side ? bv : bk;
        const int64_t col = h * D + d;
        (side ? v16 : k16)[j] =
            (p < n_keys && d < D) ? f16_from_f32(row[col] + (b != nullptr ? b[col] : 0.f)) : static_cast<uint16_t>(0);
    });
}

// QKV reader for `kernels::qk::qk_norm_rope` / `rope_2d_split_neox`: reads interleaved-by-projection FP32
// `qkv[t * 3 * inner + which * inner + h * hd + d]` with optional per-projection bias.
struct QkvBiasIn {
    const float* qkv;
    const float *bq, *bk, *bv;
    int64_t inner, hd;
    auto head(int which, int64_t t, int64_t h) const {
        const float* p = qkv + t * 3 * inner + static_cast<int64_t>(which) * inner + h * hd;
        const float* b = which == 0 ? bq : (which == 1 ? bk : bv);
        const float* bp = b != nullptr ? b + h * hd : nullptr;
        return [p, bp](int64_t d) { return bp != nullptr ? p[d] + bp[d] : p[d]; };
    }
};

}  // namespace image_vit_detail

ImageVitRunner::~ImageVitRunner() {
    drop_scratch();
    if (ones_hd_ != nullptr) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        gpu::free(ones_hd_);
        ones_hd_ = nullptr;
    }
}

bool ImageVitRunner::init(const ImageVitConfig& cfg, prefill::Gemm* gemm, void* stream, std::string& err, bool dry) {
    if (cfg.hidden <= 0 || cfg.heads <= 0 || cfg.inter <= 0) {
        err = "ImageVitRunner: invalid hidden/heads/inter dimensions";
        return false;
    }
    const int64_t hd = cfg.head_dim > 0 ? cfg.head_dim : cfg.hidden / cfg.heads;
    if (hd <= 0 || hd > 128 || (cfg.head_dim == 0 && cfg.hidden % cfg.heads != 0)) {
        err = "ImageVitRunner: invalid head_dim " + std::to_string(hd);
        return false;
    }
    const int64_t rdim = cfg.rope_dim > 0 ? cfg.rope_dim : hd;
    if (cfg.rope != VitRopeKind::none && (rdim <= 0 || rdim > hd || (rdim % 2 != 0))) {
        err = "ImageVitRunner: invalid rope_dim " + std::to_string(rdim);
        return false;
    }
    if (cfg.rope == VitRopeKind::split_2d_neox && (rdim % 4 != 0)) {
        err = "ImageVitRunner: split_2d_neox requires rope_dim divisible by 4";
        return false;
    }
    if (!dry && gemm == nullptr) {
        err = "ImageVitRunner: Gemm handle is required";
        return false;
    }
    drop_scratch();
    if (ones_hd_ != nullptr) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        gpu::free(ones_hd_);
        ones_hd_ = nullptr;
    }
    cfg_ = cfg;
    gemm_ = gemm;
    s_ = stream;
    dry_ = dry;
    head_dim_ = hd;
    attn_dim_ = cfg.heads * hd;
    use_sdpa_ex_ = (hd == 64 || hd == 128);
    head_pad_ = use_sdpa_ex_ ? hd : 128;
    if (!dry_ && cfg_.has_qk_norm) {
        void* p = nullptr;
        if (!gpu::alloc_device(&p, static_cast<size_t>(head_dim_) * sizeof(float))) {
            err = std::string("ImageVitRunner: failed to allocate unit QK-norm weights: ") + gpu::last_error();
            return false;
        }
        std::vector<float> ones(static_cast<size_t>(head_dim_), 1.0f);
        if (!gpu::copy(p, ones.data(), ones.size() * sizeof(float))) {
            gpu::free(p);
            err = std::string("ImageVitRunner: failed to upload unit QK-norm weights: ") + gpu::last_error();
            return false;
        }
        ones_hd_ = static_cast<float*>(p);
    }
    return true;
}

uint64_t ImageVitRunner::scratch_bytes(int64_t T) const {
    if (T <= 0) return 0;
    const int64_t C = cfg_.hidden, H = cfg_.heads, Dp = head_pad_, F = cfg_.inter;
    const int64_t mlp32_cols = cfg_.mlp == VitMlpKind::swiglu ? 2 * F : F;
    uint64_t b = 0;
    b += static_cast<uint64_t>(T * std::max(C, attn_dim_)) * 2u;   // a16_
    b += static_cast<uint64_t>(4 * T * H * Dp) * 2u;               // q16_, k16_, v16_, out16_
    b += static_cast<uint64_t>(T * F) * 2u;                        // mlp16_
    b += static_cast<uint64_t>(T * 3 * attn_dim_) * 4u;            // qkv32_
    b += static_cast<uint64_t>(T * C) * 4u;                        // tmp32_
    b += static_cast<uint64_t>(T * mlp32_cols) * 4u;               // mlp32_
    if (cfg_.w8_regular) {
        const int64_t max_k = std::max({C, attn_dim_, F});
        b += static_cast<uint64_t>(T * max_k);                     // x8_
        b += static_cast<uint64_t>(T) * 4u;                        // sx_
    }
    return b;
}

void ImageVitRunner::ensure_scratch(int64_t T) {
    if (dry_ || T <= 0) return;
    if (cap_T_ >= T && a16_ != nullptr) return;
    drop_scratch();
    const int64_t C = cfg_.hidden, H = cfg_.heads, Dp = head_pad_, F = cfg_.inter;
    const int64_t mlp32_cols = cfg_.mlp == VitMlpKind::swiglu ? 2 * F : F;
    const char* what = "image engine (ImageVitRunner)";
    a16_ = alloc<uint16_t>(scratch_, T * std::max(C, attn_dim_), what);
    q16_ = alloc<uint16_t>(scratch_, T * H * Dp, what);
    k16_ = alloc<uint16_t>(scratch_, T * H * Dp, what);
    v16_ = alloc<uint16_t>(scratch_, T * H * Dp, what);
    out16_ = alloc<uint16_t>(scratch_, T * H * Dp, what);
    attn_proj16_ = use_sdpa_ex_ ? out16_ : a16_;
    mlp16_ = alloc<uint16_t>(scratch_, T * F, what);
    qkv32_ = alloc<float>(scratch_, T * 3 * attn_dim_, what);
    tmp32_ = alloc<float>(scratch_, T * C, what);
    mlp32_ = alloc<float>(scratch_, T * mlp32_cols, what);
    if (cfg_.w8_regular) {
        const int64_t max_k = std::max({C, attn_dim_, F});
        x8_ = alloc<int8_t>(scratch_, T * max_k, what);
        sx_ = alloc<float>(scratch_, T, what);
    }
    cap_T_ = T;
    held_bytes_ = scratch_bytes(T);
}

void ImageVitRunner::drop_scratch() {
    if (!scratch_.empty()) {
        if (s_ != nullptr) gpu::stream_sync(s_);
        for (void* p : scratch_) gpu::free(p);
        scratch_.clear();
    }
    a16_ = q16_ = k16_ = v16_ = out16_ = attn_proj16_ = mlp16_ = nullptr;
    qkv32_ = tmp32_ = mlp32_ = nullptr;
    x8_ = nullptr;
    sx_ = nullptr;
    cap_T_ = 0;
    held_bytes_ = 0;
}

void ImageVitRunner::apply_norm16(const float* x32, const ImageVitNorm& n, int64_t T, uint16_t* out16) const {
    if (T <= 0) return;
    if (cfg_.norm == VitNormKind::layer_norm) {
        qi_layer_norm16(x32, n.w, n.b, T, cfg_.hidden, cfg_.eps, out16, s_);
    } else {
        kernels::rms_norm_rows(x32, n.w, 1, nullptr, out16, static_cast<int>(cfg_.hidden), static_cast<int>(T),
                               cfg_.eps, s_);
    }
}

void ImageVitRunner::run_linear(const ImageVitLinear& l, const uint16_t* x16, float* y32, int64_t T, int64_t ldy,
                                bool add_bias, bool reuse_x8) {
    const int64_t stride = ldy > 0 ? ldy : l.out;
    if (l.is_w8()) {
        if (x8_ == nullptr || sx_ == nullptr)
            throw std::runtime_error("ImageVitRunner: W8A8 weight requires w8_regular scratch enabled");
        if (!reuse_x8) kernels::rows_i8(x16, false, T, l.in, x8_, sx_, nullptr, s_, cfg_.w8_regular);
        prefill::Gemm::w8a8(x8_, sx_, l.w8, l.sw, add_bias ? l.bias : nullptr, y32, T, l.out, l.in, stride, false, s_);
        kernels::i8_scale(y32, T, l.out, stride, sx_, l.sw, add_bias ? l.bias : nullptr, nullptr, s_);
        return;
    }
    gemm_->f16(x16, l.w16, y32, T, l.out, l.in, stride);
    if (add_bias && l.bias != nullptr) qi_bias_add(y32, l.bias, T, l.out, s_, nullptr, stride);
}

void ImageVitRunner::run_attention(const ImageVitBlock& blk, float* x32, int64_t T, int64_t n_keys,
                                   const ImageVitRopeTables* rope) {
    const int64_t C = cfg_.hidden, H = cfg_.heads, D = head_dim_, inner = attn_dim_;
    const float *bq = nullptr, *bk = nullptr, *bv = nullptr;
    if (cfg_.qkv_fused) {
        run_linear(blk.qkv, a16_, qkv32_, T, 3 * inner, /*add_bias=*/false);
        if (blk.qkv.bias != nullptr) {
            bq = blk.qkv.bias;
            bk = blk.qkv.bias + inner;
            bv = blk.qkv.bias + 2 * inner;
        }
    } else {
        run_linear(blk.q, a16_, qkv32_, T, 3 * inner, /*add_bias=*/false, /*reuse_x8=*/false);
        run_linear(blk.k, a16_, qkv32_ + inner, T, 3 * inner, /*add_bias=*/false, /*reuse_x8=*/true);
        run_linear(blk.v, a16_, qkv32_ + 2 * inner, T, 3 * inner, /*add_bias=*/false, /*reuse_x8=*/true);
        bq = blk.q.bias;
        bk = blk.k.bias;
        bv = blk.v.bias;
    }

    if (use_sdpa_ex_) {
        const image_vit_detail::QkvBiasIn in{qkv32_, bq, bk, bv, inner, D};
        const kernels::qk::Rows16 out{q16_, k16_, v16_, H, H, D};
        kernels::qk::Shape sh{T, H, H, D};
        sh.n_rot = cfg_.rope_dim;
        sh.eps = cfg_.qk_norm_eps;
        sh.neox = (cfg_.rope != VitRopeKind::interleaved);
        if (cfg_.has_qk_norm) {
            sh.wq = blk.q_norm != nullptr ? blk.q_norm : ones_hd_;
            sh.wk = blk.k_norm != nullptr ? blk.k_norm : ones_hd_;
        }
        if (cfg_.rope == VitRopeKind::none) {
            kernels::qk::qk_norm_rope(q_of(s_), sh, in, kernels::qk::NoRope{}, out);
        } else {
            if (rope == nullptr || rope->cos == nullptr || rope->sin == nullptr)
                throw std::runtime_error("ImageVitRunner: RoPE tables are required");
            const int64_t r_stride = rope->stride > 0 ? rope->stride : (D / 2);
            const kernels::qk::Tables tab{rope->cos, rope->sin, r_stride};
            if (cfg_.rope == VitRopeKind::split_2d_neox)
                kernels::qk::rope_2d_split_neox(q_of(s_), sh, in, tab, out);
            else
                kernels::qk::qk_norm_rope(q_of(s_), sh, in, tab, out);
        }
        QiSdpa a{};
        a.q = q16_;
        a.k = k16_;
        a.v = v16_;
        a.out = out16_;
        a.batch = 1;
        a.heads = H;
        a.lq = T;
        a.lk = n_keys;
        a.hd = D;
        a.q_row = a.k_row = a.v_row = a.o_row = inner;
        a.scale = 1.0f / std::sqrt(static_cast<float>(D));
        qi_sdpa_ex(a, s_);
    } else {
        const float q_scale = std::sqrt(128.0f / static_cast<float>(D));
        image_vit_detail::heads_to_padded128(qkv32_, bq, bk, bv, T, n_keys, inner, H, D, q_scale, q16_, k16_, v16_, s_);
        qi_attention_cross(q16_, k16_, v16_, T, n_keys, H, 128, out16_, s_);
        qi_unpad_heads16(out16_, T, H, D, attn_proj16_, s_);
    }

    run_linear(blk.o, attn_proj16_, tmp32_, T, C, /*add_bias=*/true);
    if (blk.ls1 != nullptr) qi_axpy_scale(x32, tmp32_, blk.ls1, T, C, s_);
    else kernels::add_inplace(x32, tmp32_, T * C, s_);
}

void ImageVitRunner::run_mlp(const ImageVitBlock& blk, float* x32, int64_t T) {
    const int64_t C = cfg_.hidden, F = cfg_.inter;
    if (cfg_.mlp == VitMlpKind::gelu_tanh) {
        run_linear(blk.fc1, a16_, mlp32_, T, F, /*add_bias=*/true);
        qi_gelu16(mlp32_, T * F, mlp16_, s_);
    } else if (cfg_.mlp == VitMlpKind::gelu_exact) {
        run_linear(blk.fc1, a16_, mlp32_, T, F, /*add_bias=*/true);
        qi_gelu_erf16(mlp32_, T * F, mlp16_, s_);
    } else if (cfg_.mlp == VitMlpKind::quick_gelu) {
        run_linear(blk.fc1, a16_, mlp32_, T, F, /*add_bias=*/true);
        qi_quick_gelu16(mlp32_, T * F, mlp16_, s_);
    } else if (cfg_.mlp_gate_up_fused) {
        run_linear(blk.fc1, a16_, mlp32_, T, 2 * F, /*add_bias=*/true);
        prefill::swiglu_pair(mlp32_, mlp32_ + F, mlp16_, T, s_, F, 2 * F);
    } else {
        run_linear(blk.fc1, a16_, mlp32_, T, F, /*add_bias=*/true, /*reuse_x8=*/false);
        run_linear(blk.up, a16_, mlp32_ + T * F, T, F, /*add_bias=*/true, /*reuse_x8=*/true);
        prefill::swiglu_pair(mlp32_, mlp32_ + T * F, mlp16_, T, s_, F, F);
    }
    run_linear(blk.fc2, mlp16_, tmp32_, T, C, /*add_bias=*/true);
    if (blk.ls2 != nullptr) qi_axpy_scale(x32, tmp32_, blk.ls2, T, C, s_);
    else kernels::add_inplace(x32, tmp32_, T * C, s_);
}

void ImageVitRunner::run_block(const ImageVitBlock& blk, float* x32, int64_t T, int64_t valid_keys,
                               const ImageVitRopeTables* rope) {
    if (dry_ || T <= 0) return;
    ensure_scratch(T);
    const int64_t n_keys = (valid_keys > 0 && valid_keys <= T) ? valid_keys : T;
    apply_norm16(x32, blk.norm1, T, a16_);
    run_attention(blk, x32, T, n_keys, rope);
    apply_norm16(x32, blk.norm2, T, a16_);
    run_mlp(blk, x32, T);
}

void ImageVitRunner::forward(const std::vector<ImageVitBlock>& blocks, float* x32, int64_t T, int64_t valid_keys,
                             const ImageVitRopeTables* rope) {
    if (dry_ || T <= 0) return;
    ensure_scratch(T);
    for (const ImageVitBlock& blk : blocks) run_block(blk, x32, T, valid_keys, rope);
}

}  // namespace strata::image
