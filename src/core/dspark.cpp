// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/dspark.cpp - shared DSpark Block-N recurrent Markov drafter (Stage 3d, U3/U5(a)).
#include "strata/core/dspark.hpp"

#include "strata/artifact/strata_reader.hpp"
#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/dspark_ops.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::core {

namespace {

// Minimal JSON cursor for .strata Section 0 drafter metadata (same pattern as src/core/vision.cpp).
struct JsonScan {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && std::isspace((unsigned char) s[p])) ++p; }
    bool eat(char c) { ws(); if (p < s.size() && s[p] == c) { ++p; return true; } return false; }
    std::string str() {
        ws();
        if (p >= s.size() || s[p] != '"') throw std::runtime_error("dspark: expected JSON string");
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) ++p;
            out.push_back(s[p++]);
        }
        if (p >= s.size()) throw std::runtime_error("dspark: unterminated JSON string");
        ++p;
        return out;
    }
    double num() {
        ws();
        char* end = nullptr;
        const double v = std::strtod(s.c_str() + p, &end);
        if (end == s.c_str() + p) throw std::runtime_error("dspark: expected JSON number");
        p = (size_t) (end - s.c_str());
        return v;
    }
    void skip() {
        ws();
        if (p >= s.size()) return;
        const char c = s[p];
        if (c == '"') { (void) str(); return; }
        if (c == '{') {
            ++p;
            if (eat('}')) return;
            do { (void) str(); eat(':'); skip(); } while (eat(','));
            eat('}');
            return;
        }
        if (c == '[') {
            ++p;
            if (eat(']')) return;
            do { skip(); } while (eat(','));
            eat(']');
            return;
        }
        while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && !std::isspace((unsigned char) s[p])) ++p;
    }
};

struct RawTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;
};

template <typename T> T* dalloc(std::vector<void*>& allocs, uint64_t& bytes_acc, size_t n) {
    T* p = nullptr;
    const size_t nb = std::max<size_t>(1, n) * sizeof(T);
    if (!gpu::alloc_device(&p, nb)) throw std::runtime_error(std::string("dspark: alloc: ") + gpu::last_error());
    allocs.push_back(p);
    bytes_acc += nb;
    return p;
}

}  // namespace

DsparkDrafter::~DsparkDrafter() { release(); }

void DsparkDrafter::release() {
    for (void* p : allocs_) gpu::free(p);
    allocs_.clear();
    layers_.clear();
    ctx_k_.clear();
    ctx_v_.clear();
    fuse_w_ = mask_emb_ = final_norm_ = frnn_norm_ = markov_w1_f32_ = nullptr;
    rnn_proj_b_ = hidden_out_b_ = frnn_slot_ = frnn_tmp_ = nullptr;
    x16_ = nullptr;
    ctx_in_ = ctx_kraw_ = ctx_vraw_ = cur_ = res_ = h_ = nullptr;
    q_ = k_ = v_ = ao_ = proj_ = mg_ = mu_ = mh_ = nullptr;
    state_ = joint_ = rproj_ = latent_ = corr_ = comb_ = logits_ = part_v_ = nullptr;
    part_i_ = tok_chain_ = nullptr;
    vram_bytes_ = 0;
    loaded_ = false;
}

float* DsparkDrafter::upload_f32(const float* src, size_t n) {
    float* d = dalloc<float>(allocs_, vram_bytes_, n);
    if (!gpu::copy(d, src, n * sizeof(float)))
        throw std::runtime_error(std::string("dspark: copy: ") + gpu::last_error());
    return d;
}

DsparkDrafter::Mat16 DsparkDrafter::upload_mat16(const float* src_f32, int n_out, int n_in) {
    const size_t n = (size_t) n_out * (size_t) n_in;
    std::vector<uint16_t> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = kernels::f16_from_f32(src_f32[i]);
    uint16_t* d = dalloc<uint16_t>(allocs_, vram_bytes_, n);
    if (!gpu::copy(d, h.data(), n * sizeof(uint16_t)))
        throw std::runtime_error(std::string("dspark: copy: ") + gpu::last_error());
    return {d, n_out, n_in};
}

bool DsparkDrafter::alloc_state(int max_slots, int max_ctx, int max_batch, std::string& err) {
    try {
        max_slots_ = std::max(1, max_slots);
        max_ctx_ = std::max(64, max_ctx);
        max_batch_ = std::max(1, max_batch);
        const auto D = (size_t) cfg_.hidden;
        const auto B = (size_t) cfg_.block_rows;
        const auto NH = (size_t) cfg_.n_head;
        const auto NKV = (size_t) cfg_.n_head_kv;
        const auto HD = (size_t) cfg_.head_dim;
        const auto I = (size_t) cfg_.inter;
        const auto R = (size_t) cfg_.rank;
        const auto MB = (size_t) max_batch_;

        ctx_k_.resize((size_t) cfg_.n_layers);
        ctx_v_.resize((size_t) cfg_.n_layers);
        const size_t kv_elems = (size_t) max_slots_ * (size_t) max_ctx_ * NKV * HD;
        for (int l = 0; l < cfg_.n_layers; ++l) {
            ctx_k_[(size_t) l] = dalloc<uint16_t>(allocs_, vram_bytes_, kv_elems);
            ctx_v_[(size_t) l] = dalloc<uint16_t>(allocs_, vram_bytes_, kv_elems);
        }
        frnn_slot_ = dalloc<float>(allocs_, vram_bytes_, (size_t) max_slots_ * D);
        frnn_tmp_ = dalloc<float>(allocs_, vram_bytes_, MB * D);

        const size_t max_in = std::max({MB * D, B * std::max({D, I, NH * HD}), (size_t) (2 * R + 2 * D)});
        x16_ = dalloc<uint16_t>(allocs_, vram_bytes_, max_in);
        ctx_in_ = dalloc<float>(allocs_, vram_bytes_, MB * D);
        ctx_kraw_ = dalloc<float>(allocs_, vram_bytes_, MB * NKV * HD);
        ctx_vraw_ = dalloc<float>(allocs_, vram_bytes_, MB * NKV * HD);

        cur_ = dalloc<float>(allocs_, vram_bytes_, B * D);
        res_ = dalloc<float>(allocs_, vram_bytes_, B * D);
        h_ = dalloc<float>(allocs_, vram_bytes_, B * D);
        q_ = dalloc<float>(allocs_, vram_bytes_, B * NH * HD);
        k_ = dalloc<float>(allocs_, vram_bytes_, B * NKV * HD);
        v_ = dalloc<float>(allocs_, vram_bytes_, B * NKV * HD);
        ao_ = dalloc<float>(allocs_, vram_bytes_, B * NH * HD);
        proj_ = dalloc<float>(allocs_, vram_bytes_, B * D);
        mg_ = dalloc<float>(allocs_, vram_bytes_, B * I);
        mu_ = dalloc<float>(allocs_, vram_bytes_, B * I);
        mh_ = dalloc<float>(allocs_, vram_bytes_, B * I);

        state_ = dalloc<float>(allocs_, vram_bytes_, R);
        joint_ = dalloc<float>(allocs_, vram_bytes_, 2 * R + 2 * D);
        rproj_ = dalloc<float>(allocs_, vram_bytes_, 3 * R);
        latent_ = dalloc<float>(allocs_, vram_bytes_, R);
        corr_ = dalloc<float>(allocs_, vram_bytes_, D);
        comb_ = dalloc<float>(allocs_, vram_bytes_, D);
        logits_ = dalloc<float>(allocs_, vram_bytes_, (size_t) std::max(1, cfg_.vocab_unpadded));
        part_v_ = dalloc<float>(allocs_, vram_bytes_, 256);
        part_i_ = dalloc<int32_t>(allocs_, vram_bytes_, 256);
        tok_chain_ = dalloc<int32_t>(allocs_, vram_bytes_, B);
        return gemm_.init(stream_, 16, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool DsparkDrafter::init_synthetic(const DsparkConfig& cfg,
                                   const std::unordered_map<std::string, std::vector<float>>& weights, int max_slots,
                                   int max_ctx, int max_batch, void* stream, std::string& err) {
    release();
    stream_ = stream;
    cfg_ = cfg;
    if (cfg_.is_swa.size() < (size_t) cfg_.n_layers) cfg_.is_swa.assign((size_t) cfg_.n_layers, 0);
    try {
        auto get = [&](const std::string& name) -> const std::vector<float>& {
            const auto it = weights.find(name);
            if (it == weights.end()) throw std::runtime_error("dspark: missing weight " + name);
            return it->second;
        };
        const int D = cfg_.hidden, Q = cfg_.n_head * cfg_.head_dim, KV = cfg_.n_head_kv * cfg_.head_dim;
        const int I = cfg_.inter, R = cfg_.rank;
        fuse_w_ = upload_f32(get("dspark.fuse_weight").data(), get("dspark.fuse_weight").size());
        mask_emb_ = upload_f32(get("dspark.mask_embed").data(), (size_t) D);
        final_norm_ = upload_f32(get("dspark.norm.weight").data(), (size_t) D);
        frnn_norm_ = upload_f32(get("dspark.markov_head.dflare_norm.weight").data(), (size_t) D);

        layers_.resize((size_t) cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "dspark.layers." + std::to_string(l);
            LayerW& lw = layers_[(size_t) l];
            lw.dflare_norm = upload_f32(get(p + ".dflare_norm.weight").data(), (size_t) D);
            lw.k_proj_ctx = upload_mat16(get(p + ".self_attn.k_proj_ctx.weight").data(), KV, D);
            lw.v_proj_ctx = upload_mat16(get(p + ".self_attn.v_proj_ctx.weight").data(), KV, D);
            lw.k_norm_ctx = upload_f32(get(p + ".self_attn.k_norm_ctx.weight").data(), (size_t) cfg_.head_dim);
            lw.in_ln = upload_f32(get(p + ".input_layernorm.weight").data(), (size_t) D);
            lw.q_proj = upload_mat16(get(p + ".self_attn.q_proj.weight").data(), Q, D);
            lw.k_proj = upload_mat16(get(p + ".self_attn.k_proj.weight").data(), KV, D);
            lw.v_proj = upload_mat16(get(p + ".self_attn.v_proj.weight").data(), KV, D);
            lw.o_proj = upload_mat16(get(p + ".self_attn.o_proj.weight").data(), D, Q);
            lw.q_norm = upload_f32(get(p + ".self_attn.q_norm.weight").data(), (size_t) cfg_.head_dim);
            lw.k_norm = upload_f32(get(p + ".self_attn.k_norm.weight").data(), (size_t) cfg_.head_dim);
            lw.post_ln = upload_f32(get(p + ".post_attention_layernorm.weight").data(), (size_t) D);
            lw.gate_proj = upload_mat16(get(p + ".mlp.gate_proj.weight").data(), I, D);
            lw.up_proj = upload_mat16(get(p + ".mlp.up_proj.weight").data(), I, D);
            lw.down_proj = upload_mat16(get(p + ".mlp.down_proj.weight").data(), D, I);
        }
        const auto& mw1 = get("dspark.markov_head.markov_w1.weight");
        markov_w1_f32_ = upload_f32(mw1.data(), mw1.size());
        rnn_proj_w_ = upload_mat16(get("dspark.markov_head.rnn_proj.weight").data(), 3 * R, 2 * R + 2 * D);
        rnn_proj_b_ = upload_f32(get("dspark.markov_head.rnn_proj.bias").data(), (size_t) 3 * (size_t) R);
        hidden_out_w_ = upload_mat16(get("dspark.markov_head.hidden_out.weight").data(), D, R);
        hidden_out_b_ = upload_f32(get("dspark.markov_head.hidden_out.bias").data(), (size_t) D);
        if (!alloc_state(max_slots, max_ctx, max_batch, err)) return false;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        release();
        err = e.what();
        return false;
    }
}

bool DsparkDrafter::load_from_strata(const std::string& path, int max_slots, int max_ctx, int max_batch, void* stream,
                                     std::string& err) {
    release();
    artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    if (rd.header().sections[2].byte_length == 0) {
        err = "dspark: no embedded drafter section in " + path;
        return false;
    }
    try {
        DsparkConfig cfg;
        std::unordered_map<std::string, RawTensor> rmap;
        JsonScan js{rd.manifest_json()};
        if (!js.eat('{')) throw std::runtime_error("dspark: invalid manifest JSON");
        if (!js.eat('}')) {
            do {
                const std::string k = js.str();
                js.eat(':');
                if (k == "hidden_size") cfg.hidden = (int) js.num();
                else if (k == "num_attention_heads") cfg.n_head = (int) js.num();
                else if (k == "num_key_value_heads") cfg.n_head_kv = (int) js.num();
                else if (k == "head_dim") cfg.head_dim = (int) js.num();
                else if (k == "vocab_size_unpadded") cfg.vocab_unpadded = (int) js.num();
                else if (k == "dspark_intermediate_size") cfg.inter = (int) js.num();
                else if (k == "dspark_num_layers") cfg.n_layers = (int) js.num();
                else if (k == "dspark_rope_theta") cfg.rope_theta = (float) js.num();
                else if (k == "dspark_swa_window") cfg.swa_win = (int) js.num();
                else if (k == "drafter_tensors" && js.eat('[')) {
                    if (!js.eat(']')) {
                        do {
                            if (!js.eat('{')) throw std::runtime_error("dspark: bad drafter tensor entry");
                            std::string tname;
                            RawTensor rt;
                            if (!js.eat('}')) {
                                do {
                                    const std::string tk = js.str();
                                    js.eat(':');
                                    if (tk == "name") tname = js.str();
                                    else if (tk == "dtype") rt.dtype = js.str();
                                    else if (tk == "shape" && js.eat('[')) {
                                        if (!js.eat(']')) {
                                            do { rt.shape.push_back((int64_t) js.num()); } while (js.eat(','));
                                            js.eat(']');
                                        }
                                    } else if (tk == "offset") rt.off = (uint64_t) js.num();
                                    else if (tk == "bytes") rt.bytes = (uint64_t) js.num();
                                    else js.skip();
                                } while (js.eat(','));
                                js.eat('}');
                            }
                            if (!tname.empty()) rmap[tname] = std::move(rt);
                        } while (js.eat(','));
                        js.eat(']');
                    }
                } else {
                    js.skip();
                }
            } while (js.eat(','));
            js.eat('}');
        }
        std::vector<uint8_t> s2;
        if (!rd.read_section(2, s2, err)) return false;
        std::unordered_map<std::string, std::vector<float>> f32_map;
        for (const auto& kv : rmap) {
            const RawTensor& rt = kv.second;
            size_t n = 1;
            for (int64_t d : rt.shape) n *= (size_t) d;
            if (rt.off + rt.bytes > s2.size()) throw std::runtime_error("dspark: tensor out of range: " + kv.first);
            std::vector<float> w(n);
            const uint8_t* src = s2.data() + rt.off;
            if (rt.dtype == "bf16" || rt.dtype == "BF16") {
                const auto* p = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < n; ++i) w[i] = kernels::f32_from_bf16(p[i]);
            } else if (rt.dtype == "f16" || rt.dtype == "F16" || rt.dtype == "fp16") {
                const auto* p = reinterpret_cast<const uint16_t*>(src);
                for (size_t i = 0; i < n; ++i) w[i] = kernels::f32_from_f16(p[i]);
            } else if (rt.dtype == "f32" || rt.dtype == "F32" || rt.dtype == "fp32") {
                std::memcpy(w.data(), src, n * sizeof(float));
            } else if (rt.dtype == "q8_row" || rt.dtype == "Q8_ROW") {
                const int64_t rows = rt.shape.empty() ? 1 : rt.shape[0];
                const int64_t cols = rows > 0 ? (int64_t) (n / (size_t) rows) : 0;
                const auto* scales = reinterpret_cast<const float*>(src);
                const auto* qs = reinterpret_cast<const int8_t*>(src + (size_t) rows * 4);
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c)
                        w[(size_t) r * (size_t) cols + (size_t) c] = (float) qs[(size_t) r * (size_t) cols + (size_t) c] * scales[r];
            } else {
                throw std::runtime_error("dspark: unsupported dtype " + rt.dtype + " for " + kv.first);
            }
            f32_map[kv.first] = std::move(w);
        }
        return init_synthetic(cfg, f32_map, max_slots, max_ctx, max_batch, stream, err);
    } catch (const std::exception& e) {
        release();
        err = e.what();
        return false;
    }
}

void DsparkDrafter::bind_target(AnchorEmbedFn embed_anchor, UnembedFn unembed) {
    embed_anchor_ = std::move(embed_anchor);
    unembed_ = std::move(unembed);
}

void DsparkDrafter::linear(const Mat16& m, const float* x_f32, float* y_f32, int rows) {
    image::qi_f32_to_f16(x_f32, (int64_t) rows * (int64_t) m.n_in, x16_, stream_);
    gemm_.f16(x16_, m.w, y_f32, rows, m.n_out, m.n_in);
}

void DsparkDrafter::record_context(const float* taps_dev, const int32_t* slot_ids_dev, const int32_t* pos_dev,
                                   const int32_t* slot_ids_host, int M) {
    if (!loaded_ || M <= 0) return;
    const int D = cfg_.hidden;
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerW& lw = layers_[(size_t) l];
        kernels::dspark_mix_taps(taps_dev, fuse_w_, lw.dflare_norm, ctx_in_, cfg_.n_taps, l, M, M, D, cfg_.eps,
                                 stream_);
        linear(lw.k_proj_ctx, ctx_in_, ctx_kraw_, M);
        linear(lw.v_proj_ctx, ctx_in_, ctx_vraw_, M);
        kernels::dspark_ctx_kv_store_f16(ctx_kraw_, ctx_vraw_, lw.k_norm_ctx, ctx_k_[(size_t) l], ctx_v_[(size_t) l],
                                         slot_ids_dev, pos_dev, M, cfg_.n_head_kv, cfg_.head_dim, max_ctx_,
                                         cfg_.rope_theta, cfg_.eps, stream_);
    }
    kernels::dspark_mix_taps(taps_dev, fuse_w_, frnn_norm_, frnn_tmp_, cfg_.n_taps, cfg_.n_layers, M, M, D, cfg_.eps,
                             stream_);
    for (int m = 0; m < M; ++m) {
        gpu::copy_async(frnn_slot_ + (size_t) slot_ids_host[m] * (size_t) D, frnn_tmp_ + (size_t) m * (size_t) D,
                        (size_t) D * sizeof(float), stream_);
    }
}

int DsparkDrafter::draft_block(int slot, int32_t anchor_tok, int anchor_pos, int32_t* out_drafts) {
    if (!loaded_ || !embed_anchor_ || !unembed_ || anchor_pos <= 0 || anchor_pos + cfg_.block_rows >= max_ctx_)
        return 0;
    const int D = cfg_.hidden, B = cfg_.block_rows, I = cfg_.inter, R = cfg_.rank, V = cfg_.vocab_unpadded;
    gpu::memset_async(state_, 0, (size_t) R * sizeof(float), stream_);
    gpu::copy_async(tok_chain_, &anchor_tok, sizeof(int32_t), stream_);
    embed_anchor_(anchor_tok, cur_, stream_);
    for (int b = 1; b < B; ++b)
        gpu::copy_async(cur_ + (size_t) b * (size_t) D, mask_emb_, (size_t) D * sizeof(float), stream_);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerW& lw = layers_[(size_t) l];
        gpu::copy_async(res_, cur_, (size_t) B * (size_t) D * sizeof(float), stream_);
        kernels::embed_norm_rows(cur_, lw.in_ln, nullptr, nullptr, h_, B, D, cfg_.eps, stream_);
        linear(lw.q_proj, h_, q_, B);
        linear(lw.k_proj, h_, k_, B);
        linear(lw.v_proj, h_, v_, B);
        kernels::dspark_qk_norm_rope(q_, lw.q_norm, B, cfg_.n_head, cfg_.head_dim, anchor_pos, cfg_.rope_theta,
                                     cfg_.eps, stream_);
        kernels::dspark_qk_norm_rope(k_, lw.k_norm, B, cfg_.n_head_kv, cfg_.head_dim, anchor_pos, cfg_.rope_theta,
                                     cfg_.eps, stream_);
        kernels::dspark_block_attn(q_, k_, v_, ctx_k_[(size_t) l], ctx_v_[(size_t) l], ao_, B, cfg_.n_head,
                                   cfg_.n_head_kv, cfg_.head_dim, slot, anchor_pos, cfg_.is_swa[(size_t) l] != 0,
                                   cfg_.swa_win, max_ctx_, stream_);
        linear(lw.o_proj, ao_, proj_, B);
        kernels::dspark_add(res_, proj_, cur_, (int64_t) B * (int64_t) D, stream_);

        gpu::copy_async(res_, cur_, (size_t) B * (size_t) D * sizeof(float), stream_);
        kernels::embed_norm_rows(cur_, lw.post_ln, nullptr, nullptr, h_, B, D, cfg_.eps, stream_);
        linear(lw.gate_proj, h_, mg_, B);
        linear(lw.up_proj, h_, mu_, B);
        kernels::native_swiglu_f32(mg_, mu_, mh_, I, B, stream_);
        linear(lw.down_proj, mh_, proj_, B);
        kernels::dspark_add(res_, proj_, cur_, (int64_t) B * (int64_t) D, stream_);
    }
    kernels::embed_norm_rows(cur_, final_norm_, nullptr, nullptr, cur_, B, D, cfg_.eps, stream_);

    const float* ctx_vec = frnn_slot_ + (size_t) slot * (size_t) D;
    for (int s = 1; s < B; ++s) {
        kernels::dspark_markov_joint(state_, markov_w1_f32_, nullptr, cur_, ctx_vec, tok_chain_, joint_, s, R, D,
                                     stream_);
        linear(rnn_proj_w_, joint_, rproj_, 1);
        kernels::dspark_markov_rnn_update(rproj_, rnn_proj_b_, state_, latent_, R, stream_);
        linear(hidden_out_w_, latent_, corr_, 1);
        kernels::dspark_add_bias(corr_, hidden_out_b_, D, stream_);
        kernels::dspark_add(cur_ + (size_t) s * (size_t) D, corr_, comb_, D, stream_);
        unembed_(comb_, logits_, V, stream_);
        kernels::dspark_argmax_row(logits_, part_v_, part_i_, tok_chain_ + s, V, stream_);
    }

    std::vector<int32_t> chain((size_t) B, 0);
    gpu::stream_sync(stream_);
    gpu::copy(chain.data(), tok_chain_, (size_t) B * sizeof(int32_t));
    for (int i = 0; i < B - 1; ++i) out_drafts[i] = chain[(size_t) i + 1];
    return B - 1;
}

void DsparkDrafter::reset_slot(int slot) {
    if (!loaded_ || slot < 0 || slot >= max_slots_) return;
    gpu::memset_async(frnn_slot_ + (size_t) slot * (size_t) cfg_.hidden, 0, (size_t) cfg_.hidden * sizeof(float),
                      stream_);
}

void DsparkDrafter::rollback_slot(int slot, int step_idx) {
    if (!loaded_ || slot < 0 || slot >= max_slots_ || step_idx < 0 || step_idx >= max_batch_) return;
    gpu::copy_async(frnn_slot_ + (size_t) slot * (size_t) cfg_.hidden,
                    frnn_tmp_ + (size_t) step_idx * (size_t) cfg_.hidden, (size_t) cfg_.hidden * sizeof(float),
                    stream_);
}

}  // namespace strata::core
