// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/dspark.cpp - shared DSpark Block-N recurrent Markov drafter (Stage 3d, U3/U5(a)).
#include "strata/core/dspark.hpp"

#include "strata/artifact/strata_manifest.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/dspark_ops.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::core {

namespace {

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
    if (h_step_tok_ != nullptr) { gpu::free(h_step_tok_); h_step_tok_ = nullptr; }
    if (h_step_prob_ != nullptr) { gpu::free(h_step_prob_); h_step_prob_ = nullptr; }
    if (h_cand_ != nullptr) { gpu::free(h_cand_); h_cand_ = nullptr; }
    d_cand_ = nullptr;
    draft_dists_.clear();
    layers_.clear();
    ctx_k_.clear();
    ctx_v_.clear();
    fuse_w_ = mask_emb_ = final_norm_ = frnn_norm_ = markov_w1_f32_ = nullptr;
    rnn_proj_b_ = hidden_out_b_ = frnn_slot_ = frnn_tmp_ = nullptr;
    fold_w_ = {};
    fold_b_ = base_logits_ = nullptr;
    x16_ = nullptr;
    ctx_in_ = ctx_kraw_ = ctx_vraw_ = cur_ = res_ = h_ = nullptr;
    q_ = k_ = v_ = ao_ = proj_ = mg_ = mu_ = mh_ = nullptr;
    state_ = joint_ = rproj_ = latent_ = corr_ = comb_ = logits_ = part_v_ = d_step_prob_ = nullptr;
    part_i_ = tok_chain_ = d_step_tok_ = nullptr;
    shortlist_ = nullptr;
    shortlist_head_rows_ = nullptr;
    shortlist_unembed_ = {};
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
        part_v_ = dalloc<float>(allocs_, vram_bytes_, 512);
        part_i_ = dalloc<int32_t>(allocs_, vram_bytes_, 256);
        tok_chain_ = dalloc<int32_t>(allocs_, vram_bytes_, B);
        d_step_tok_ = dalloc<int32_t>(allocs_, vram_bytes_, 1);
        d_step_prob_ = dalloc<float>(allocs_, vram_bytes_, 1);
        d_cand_ = dalloc<kernels::SampleCandidates>(allocs_, vram_bytes_, 1);
        if (!gpu::alloc_host(&h_step_tok_, 16) || !gpu::alloc_host(&h_step_prob_, 16) ||
            !gpu::alloc_host(&h_cand_, sizeof(kernels::SampleCandidates)))
            throw std::runtime_error(std::string("dspark: pinned scalar alloc: ") + gpu::last_error());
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
        // A weight with at least `n` values: the uploads below read that many
        auto get_n = [&](const std::string& name, size_t n) -> const std::vector<float>& {
            const auto it = weights.find(name);
            if (it == weights.end()) throw std::runtime_error("dspark: missing weight " + name);
            if (it->second.size() < n)
                throw std::runtime_error("dspark: " + name + " has " + std::to_string(it->second.size()) +
                                         " values, fewer than " + std::to_string(n));
            return it->second;
        };
        const int D = cfg_.hidden, Q = cfg_.n_head * cfg_.head_dim, KV = cfg_.n_head_kv * cfg_.head_dim;
        const int I = cfg_.inter, R = cfg_.rank, HD = cfg_.head_dim;
        auto get_vec = [&](const std::string& name, int n) { return get_n(name, (size_t) n).data(); };
        auto get_mat = [&](const std::string& name, int n_out, int n_in) {
            return upload_mat16(get_n(name, (size_t) n_out * (size_t) n_in).data(), n_out, n_in);
        };
        const auto& fuse = get_n("dspark.fuse_weight", (size_t) (cfg_.n_layers + 1) * (size_t) cfg_.n_taps);
        fuse_w_ = upload_f32(fuse.data(), fuse.size());
        // Strict noise/mask embedding check: require a valid finite non-zero dspark.mask_embed [D], or fall back to
        // embedding cfg_.noise_token_id when explicitly specified in mtp_config.
        if (const auto it_mask = weights.find("dspark.mask_embed"); it_mask != weights.end()) {
            const auto& mv = it_mask->second;
            if ((int) mv.size() != D)
                throw std::runtime_error("dspark: dspark.mask_embed length mismatch (" + std::to_string(mv.size()) +
                                         " vs " + std::to_string(D) + ")");
            double l2 = 0.0;
            for (float v : mv) {
                if (!std::isfinite(v)) throw std::runtime_error("dspark: dspark.mask_embed contains non-finite value");
                l2 += (double) v * (double) v;
            }
            if (l2 > 0.0) {
                mask_emb_ = upload_f32(mv.data(), (size_t) D);
            } else if (cfg_.noise_token_id < 0) {
                throw std::runtime_error("dspark: dspark.mask_embed is all zeros and no noise_token_id is set");
            }
        } else if (cfg_.noise_token_id < 0) {
            throw std::runtime_error("dspark: missing weight dspark.mask_embed (and no noise_token_id in config)");
        }
        final_norm_ = upload_f32(get_vec("dspark.norm.weight", D), (size_t) D);
        frnn_norm_ = upload_f32(get_vec("dspark.markov_head.dflare_norm.weight", D), (size_t) D);

        layers_.resize((size_t) cfg_.n_layers);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "dspark.layers." + std::to_string(l);
            LayerW& lw = layers_[(size_t) l];
            lw.dflare_norm = upload_f32(get_vec(p + ".dflare_norm.weight", D), (size_t) D);
            lw.k_proj_ctx = get_mat(p + ".self_attn.k_proj_ctx.weight", KV, D);
            lw.v_proj_ctx = get_mat(p + ".self_attn.v_proj_ctx.weight", KV, D);
            lw.k_norm_ctx = upload_f32(get_vec(p + ".self_attn.k_norm_ctx.weight", HD), (size_t) HD);
            lw.in_ln = upload_f32(get_vec(p + ".input_layernorm.weight", D), (size_t) D);
            lw.q_proj = get_mat(p + ".self_attn.q_proj.weight", Q, D);
            lw.k_proj = get_mat(p + ".self_attn.k_proj.weight", KV, D);
            lw.v_proj = get_mat(p + ".self_attn.v_proj.weight", KV, D);
            lw.o_proj = get_mat(p + ".self_attn.o_proj.weight", D, Q);
            lw.q_norm = upload_f32(get_vec(p + ".self_attn.q_norm.weight", HD), (size_t) HD);
            lw.k_norm = upload_f32(get_vec(p + ".self_attn.k_norm.weight", HD), (size_t) HD);
            lw.post_ln = upload_f32(get_vec(p + ".post_attention_layernorm.weight", D), (size_t) D);
            lw.gate_proj = get_mat(p + ".mlp.gate_proj.weight", I, D);
            lw.up_proj = get_mat(p + ".mlp.up_proj.weight", I, D);
            lw.down_proj = get_mat(p + ".mlp.down_proj.weight", D, I);
        }
        const auto& mw1 = get_n("dspark.markov_head.markov_w1.weight", (size_t) cfg_.vocab_unpadded * (size_t) R);
        markov_w1_f32_ = upload_f32(mw1.data(), mw1.size());
        rnn_proj_w_ = get_mat("dspark.markov_head.rnn_proj.weight", 3 * R, 2 * R + 2 * D);
        rnn_proj_b_ = upload_f32(get_vec("dspark.markov_head.rnn_proj.bias", 3 * R), (size_t) 3 * (size_t) R);
        hidden_out_w_ = get_mat("dspark.markov_head.hidden_out.weight", D, R);
        hidden_out_b_ = upload_f32(get_vec("dspark.markov_head.hidden_out.bias", D), (size_t) D);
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
    artifact::StrataManifest man;
    if (!artifact::parse_strata_manifest(rd.manifest_json(), man, err)) return false;
    if (!man.has_dspark || man.dspark.empty()) {
        err = "dspark: no embedded drafter tensors in " + path;
        return false;
    }
    const auto& sec1 = rd.header().sections[1];
    if (sec1.byte_length == 0) {
        err = "dspark: missing Section 1 in " + path;
        return false;
    }
    try {
        DsparkConfig cfg;
        cfg.vocab_unpadded = (int) man.spec.vocab_unpadded;
        // Parse config.mtp_config from manifest JSON
        artifact::manifest_detail::JsonParser jp{rd.manifest_json().data(), rd.manifest_json().size(), 0};
        const auto root = jp.parse_val();
        if (const auto* jcfg = root.get("config")) {
            if (const auto* mtp = jcfg->get("mtp_config")) {
                if (const auto* v = mtp->get("hidden_size")) cfg.hidden = (int) v->as_i64(cfg.hidden);
                if (const auto* v = mtp->get("num_hidden_layers")) cfg.n_layers = (int) v->as_i64(cfg.n_layers);
                if (const auto* v = mtp->get("num_attention_heads")) cfg.n_head = (int) v->as_i64(cfg.n_head);
                if (const auto* v = mtp->get("num_key_value_heads")) cfg.n_head_kv = (int) v->as_i64(cfg.n_head_kv);
                if (const auto* v = mtp->get("head_dim")) cfg.head_dim = (int) v->as_i64(cfg.head_dim);
                if (const auto* v = mtp->get("intermediate_size")) cfg.inter = (int) v->as_i64(cfg.inter);
                if (const auto* v = mtp->get("block_size")) cfg.block_rows = (int) v->as_i64(cfg.block_rows);
                if (const auto* v = mtp->get("markov_rank")) cfg.rank = (int) v->as_i64(cfg.rank);
                if (const auto* v = mtp->get("sliding_window_size")) cfg.swa_win = (int) v->as_i64(1024) + 1;
                if (const auto* v = mtp->get("rms_norm_eps")) cfg.eps = (float) v->as_f64(cfg.eps);
                if (const auto* v = mtp->get("rope_theta")) cfg.rope_theta = (float) v->as_f64(cfg.rope_theta);
                if (const auto* v = mtp->get("noise_token_id")) cfg.noise_token_id = (int) v->as_i64(-1);
                if (cfg.noise_token_id < 0)
                    if (const auto* v = mtp->get("mask_token_id")) cfg.noise_token_id = (int) v->as_i64(-1);
                if (const auto* loc = mtp->get("local_layer_ids");
                    loc && loc->kind == artifact::manifest_detail::JsonVal::Arr) {
                    cfg.is_swa.assign((size_t) cfg.n_layers, 0);
                    for (const auto& x : loc->av) {
                        const int id = (int) x.as_i64(-1);
                        if (id >= 0 && id < cfg.n_layers) cfg.is_swa[(size_t) id] = 1;
                    }
                }
                if (const auto* tv = mtp->get("target_layer_ids");
                    tv && tv->kind == artifact::manifest_detail::JsonVal::Arr) {
                    cfg.tap_visits.clear();
                    for (const auto& x : tv->av) cfg.tap_visits.push_back((int) x.as_i64(0));
                    cfg.n_taps = (int) cfg.tap_visits.size();
                }
            }
            if (const auto* tc = jcfg->get("text_config")) {
                if (const auto* v = tc->get("final_logit_softcapping"))
                    cfg.logit_softcap = (float) v->as_f64(0.0);
            }
        }

        auto fmt_to_sk = [](int32_t fmt, quant::sk::SkCode& code) -> bool {
            switch (fmt) {
                case kernels::kStrataFmtS2: code = quant::sk::SkCode::S2_K; return true;
                case kernels::kStrataFmtS3: code = quant::sk::SkCode::S3_K; return true;
                case kernels::kStrataFmtS4: code = quant::sk::SkCode::S4_K; return true;
                case kernels::kStrataFmtS5: code = quant::sk::SkCode::S5_K; return true;
                case kernels::kStrataFmtS6: code = quant::sk::SkCode::S6_K; return true;
                case kernels::kStrataFmtS8: code = quant::sk::SkCode::S8_K; return true;
                default: return false;
            }
        };

        std::unordered_map<std::string, std::vector<float>> f32_map;
        std::vector<uint8_t> raw;
        for (const auto& kv : man.dspark) {
            const auto& ti = kv.second;
            size_t n = 1;
            for (int64_t d : ti.shape) n *= (size_t) d;
            if (ti.off + ti.bytes > sec1.byte_length)
                throw std::runtime_error("dspark: tensor out of Section 1 range: " + kv.first);
            raw.resize((size_t) ti.bytes);
            if (!rd.read_at(sec1.file_offset + ti.off, raw.data(), (size_t) ti.bytes, err))
                throw std::runtime_error(err);
            std::vector<float> w(n);
            quant::sk::SkCode skc = quant::sk::SkCode::S4_K;
            if (ti.fmt == kernels::kStrataFmtF32) {
                std::memcpy(w.data(), raw.data(), n * sizeof(float));
            } else if (ti.fmt == kernels::kStrataFmtBf16) {
                const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
                for (size_t i = 0; i < n; ++i) w[i] = kernels::f32_from_bf16(p[i]);
            } else if (ti.fmt == kernels::kStrataFmtQ8Row) {
                const int64_t rows = ti.rows();
                const int64_t cols = rows > 0 ? (int64_t) (n / (size_t) rows) : 0;
                const auto* scales = reinterpret_cast<const float*>(raw.data());
                const auto* qs = reinterpret_cast<const int8_t*>(raw.data() + (size_t) rows * 4);
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c)
                        w[(size_t) r * (size_t) cols + (size_t) c] = (float) qs[(size_t) r * (size_t) cols + (size_t) c] * scales[r];
            } else if (fmt_to_sk(ti.fmt, skc)) {
                const int64_t rows = ti.rows();
                const int64_t cols = ti.cols();
                const size_t rb = (size_t) (cols / 256) * quant::sk::superblock_bytes(skc);
                for (int64_t r = 0; r < rows; ++r)
                    quant::sk::dequant_sk_row(raw.data() + (size_t) r * rb, skc, w.data() + (size_t) r * (size_t) cols,
                                              (size_t) cols);
            } else {
                throw std::runtime_error("dspark: unsupported format " + std::to_string(ti.fmt) + " for " + kv.first);
            }
            const std::string key = kv.first.rfind("dspark.", 0) == 0 ? kv.first : ("dspark." + kv.first);
            f32_map[key] = std::move(w);
        }
        return init_synthetic(cfg, f32_map, max_slots, max_ctx, max_batch, stream, err);
    } catch (const std::exception& e) {
        release();
        err = e.what();
        return false;
    }
}

bool DsparkDrafter::load_from_yskn(const std::string& path, int vocab_unpadded, float logit_softcap,
                                   const std::string& main_unembed_sha256, int max_slots, int max_ctx, int max_batch,
                                   void* stream, std::string& err) {
    release();
    try {
        const yskn::Container c(path);
        const yskn::V2ModelDesc& m = c.v2_model();
        if (!c.is_v2() || c.kind() != yskn::ModelKind::Inkling2Drafter || !m.has_mtp_config) {
            err = "dspark: " + path + " is a .yskn container of kind " + yskn::model_kind_name(c.kind()) +
                  ", not an Inkling-2 drafter with an mtp_config";
            return false;
        }
        const yskn::V2MtpConfig& mc = m.mtp_config;
        if (!mc.markov_head_type.empty() && mc.markov_head_type != "rnn_hidden") {
            err = "dspark: " + path + ": Markov head " + mc.markov_head_type + " (the drafter runs rnn_hidden)";
            return false;
        }
        if (vocab_unpadded <= 0) {
            err = "dspark: the main model's vocabulary size is not known";
            return false;
        }
        DsparkConfig cfg;
        cfg.vocab_unpadded = vocab_unpadded;
        cfg.logit_softcap = logit_softcap;
        if (mc.hidden_size > 0) cfg.hidden = mc.hidden_size;
        if (mc.num_hidden_layers > 0) cfg.n_layers = mc.num_hidden_layers;
        if (mc.num_attention_heads > 0) cfg.n_head = mc.num_attention_heads;
        if (mc.num_key_value_heads > 0) cfg.n_head_kv = mc.num_key_value_heads;
        if (mc.head_dim > 0) cfg.head_dim = mc.head_dim;
        if (mc.intermediate_size > 0) cfg.inter = mc.intermediate_size;
        if (mc.block_size > 0) cfg.block_rows = mc.block_size;
        if (mc.markov_rank > 0) cfg.rank = mc.markov_rank;
        if (mc.sliding_window_size > 0) cfg.swa_win = mc.sliding_window_size + 1;   // as load_from_strata
        if (mc.rms_norm_eps > 0.f) cfg.eps = mc.rms_norm_eps;
        if (mc.rope_theta > 0.f) cfg.rope_theta = mc.rope_theta;
        cfg.is_swa.assign((size_t) cfg.n_layers, 0);
        for (int id : mc.local_layer_ids)
            if (id >= 0 && id < cfg.n_layers) cfg.is_swa[(size_t) id] = 1;
        if (!mc.target_layer_ids.empty()) {
            cfg.tap_visits = mc.target_layer_ids;
            cfg.n_taps = (int) cfg.tap_visits.size();
        }

        // Every tensor but the folded head, decoded to FP32 (NVFP4 / BF16 / F32), under the names init_synthetic reads
        std::unordered_map<std::string, std::vector<float>> f32_map;
        for (const yskn::V2TensorDesc& t : c.v2_tensors()) {
            if (t.name.rfind("fold.", 0) == 0) continue;
            std::vector<float> w((size_t) t.numel());
            yskn::decode_v2_f32(c, t, w.data());
            f32_map["dspark." + t.name] = std::move(w);
        }
        if (!init_synthetic(cfg, f32_map, max_slots, max_ctx, max_batch, stream, err)) return false;
        f32_map.clear();

        // The folded head is U . hidden_out for one U: only the main model whose unembed has its fingerprint.
        if (!m.has_fold || main_unembed_sha256.empty() || main_unembed_sha256 != m.fold.unembed_sha256) return true;
        const int V = cfg_.vocab_unpadded, R = cfg_.rank;
        const yskn::V2TensorDesc* fw = c.find_v2_tensor("fold.weight");
        const yskn::V2TensorDesc* fb = c.find_v2_tensor("fold.bias");
        if (fw == nullptr || fb == nullptr || fw->shape != std::vector<int64_t>{V, R} ||
            fb->shape != std::vector<int64_t>{V}) {
            std::fprintf(stderr, "dspark: %s: the folded head does not have the main model's %d x %d shape; the "
                         "drafter projects through hidden_out\n", path.c_str(), V, R);
            return true;
        }
        std::vector<float> w((size_t) V * (size_t) R);
        yskn::decode_v2_f32(c, *fw, w.data());
        fold_w_ = upload_mat16(w.data(), V, R);
        w.assign((size_t) V, 0.f);
        yskn::decode_v2_f32(c, *fb, w.data());
        fold_b_ = upload_f32(w.data(), (size_t) V);
        base_logits_ = dalloc<float>(allocs_, vram_bytes_, (size_t) std::max(1, cfg_.block_rows - 1) * (size_t) V);
        return true;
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

void DsparkDrafter::bind_target_rows(UnembedRowsFn unembed_rows) { unembed_rows_ = std::move(unembed_rows); }

void DsparkDrafter::bind_shortlist(DraftShortlist* shortlist, const void* full_head_rows,
                                   UnembedFn shortlist_unembed) {
    shortlist_ = shortlist;
    shortlist_head_rows_ = full_head_rows;
    shortlist_unembed_ = std::move(shortlist_unembed);
}

void DsparkDrafter::linear(const Mat16& m, const float* x_f32, float* y_f32, int rows) {
    kernels::f32_to_f16_bulk(x_f32, x16_, (int64_t) rows * (int64_t) m.n_in, stream_);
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

bool DsparkDrafter::all_layers_swa() const noexcept {
    if (!loaded_ || cfg_.n_layers <= 0 || cfg_.swa_win <= 0 || cfg_.is_swa.size() < (size_t) cfg_.n_layers)
        return false;
    for (int l = 0; l < cfg_.n_layers; ++l)
        if (cfg_.is_swa[(size_t) l] == 0) return false;
    return true;
}

int DsparkDrafter::swa_keep_from(int end_pos) const noexcept {
    return cfg_.swa_win > 0 ? std::max(0, end_pos - cfg_.swa_win + 1) : 0;
}

void DsparkDrafter::record_context_prefill(const float* taps_dev, const int32_t* slot_ids_dev, const int32_t* pos_dev,
                                           const int32_t* slot_ids_host, int M, int chunk_pos0, int prompt_end_pos,
                                           bool is_last_chunk) {
    if (!loaded_ || M <= 0) return;
    const int D = cfg_.hidden;
    const int keep_from = swa_keep_from(prompt_end_pos);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        int row0 = 0;
        if (cfg_.is_swa[(size_t) l] != 0 && cfg_.swa_win > 0) {
            if (chunk_pos0 + M <= keep_from) continue;
            row0 = std::max(0, keep_from - chunk_pos0);
        }
        const int cnt = M - row0;
        if (cnt <= 0) continue;
        const LayerW& lw = layers_[(size_t) l];
        kernels::dspark_mix_taps(taps_dev + (size_t) row0 * (size_t) D, fuse_w_, lw.dflare_norm, ctx_in_, cfg_.n_taps,
                                 l, cnt, M, D, cfg_.eps, stream_);
        linear(lw.k_proj_ctx, ctx_in_, ctx_kraw_, cnt);
        linear(lw.v_proj_ctx, ctx_in_, ctx_vraw_, cnt);
        kernels::dspark_ctx_kv_store_f16(ctx_kraw_, ctx_vraw_, lw.k_norm_ctx, ctx_k_[(size_t) l], ctx_v_[(size_t) l],
                                         slot_ids_dev + row0, pos_dev + row0, cnt, cfg_.n_head_kv, cfg_.head_dim,
                                         max_ctx_, cfg_.rope_theta, cfg_.eps, stream_);
    }
    if (is_last_chunk) {
        const int last = M - 1;
        kernels::dspark_mix_taps(taps_dev + (size_t) last * (size_t) D, fuse_w_, frnn_norm_,
                                 frnn_slot_ + (size_t) slot_ids_host[last] * (size_t) D, cfg_.n_taps, cfg_.n_layers,
                                 1, M, D, cfg_.eps, stream_);
    }
}

int DsparkDrafter::draft_block(int slot, int32_t anchor_tok, int anchor_pos, int32_t* out_drafts, int max_drafts,
                               float min_prob, float min_cum_prob) {
    if (!loaded_ || !embed_anchor_ || anchor_pos <= 0 || anchor_pos + cfg_.block_rows >= max_ctx_) return 0;
    const bool use_shortlist = shortlist_ != nullptr && shortlist_->active() && static_cast<bool>(shortlist_unembed_);
    const bool use_fold = !use_shortlist && fold_w_.w != nullptr && static_cast<bool>(unembed_rows_);
    if (!use_fold && !unembed_) return 0;
    const int D = cfg_.hidden, B = cfg_.block_rows, I = cfg_.inter, R = cfg_.rank, V = cfg_.vocab_unpadded;
    const int limit_drafts = max_drafts > 0 ? std::min(B - 1, max_drafts) : (B - 1);
    if (limit_drafts <= 0) return 0;

    gpu::memset_async(state_, 0, (size_t) R * sizeof(float), stream_);
    *h_step_tok_ = anchor_tok;
    gpu::copy_async(tok_chain_, h_step_tok_, sizeof(int32_t), stream_);
    embed_anchor_(anchor_tok, cur_, stream_);
    if (mask_emb_ != nullptr) {
        for (int b = 1; b < B; ++b)
            gpu::copy_async(cur_ + (size_t) b * (size_t) D, mask_emb_, (size_t) D * sizeof(float), stream_);
    } else if (cfg_.noise_token_id >= 0) {
        embed_anchor_(cfg_.noise_token_id, cur_ + (size_t) D, stream_);
        for (int b = 2; b < B; ++b)
            gpu::copy_async(cur_ + (size_t) b * (size_t) D, cur_ + (size_t) D, (size_t) D * sizeof(float), stream_);
    }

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
    const bool gate_conf = min_prob > 0.0f || min_cum_prob > 0.0f;
    const bool trav_draw = coupled_draft_ && !draft_sp_.greedy && draft_sp_.temperature > 0.0f &&
                           draft_verify_traversal_active() && d_cand_ != nullptr && h_cand_ != nullptr;
    draft_dists_.clear();
    // The folded head on the full-vocabulary paths: U (cur + hidden_out . latent + b) = U . cur + fold . latent +
    // fold.bias, the first term for every draft row in one pass over U, then a rank-wide product a step.
    if (use_fold) unembed_rows_(cur_ + (size_t) D, base_logits_, limit_drafts, V, stream_);
    auto folded_logits = [&](int s) {
        linear(fold_w_, latent_, logits_, 1);
        kernels::dspark_add(base_logits_ + (size_t) (s - 1) * (size_t) V, logits_, logits_, V, stream_);
        kernels::dspark_add_bias(logits_, fold_b_, V, stream_);
    };
    if (!use_shortlist && !gate_conf && !trav_draw) {
        // Zero-sync fast path when fixed block drafting without shortlist is requested.
        for (int s = 1; s <= limit_drafts; ++s) {
            kernels::dspark_markov_joint(state_, markov_w1_f32_, nullptr, cur_, ctx_vec, tok_chain_, joint_, s, R, D,
                                         stream_);
            linear(rnn_proj_w_, joint_, rproj_, 1);
            kernels::dspark_markov_rnn_update(rproj_, rnn_proj_b_, state_, latent_, R, stream_);
            if (use_fold) {
                folded_logits(s);
            } else {
                linear(hidden_out_w_, latent_, corr_, 1);
                kernels::dspark_add_bias(corr_, hidden_out_b_, D, stream_);
                kernels::dspark_add(cur_ + (size_t) s * (size_t) D, corr_, comb_, D, stream_);
                unembed_(comb_, logits_, V, stream_);
            }
            kernels::dspark_argmax_row(logits_, part_v_, part_i_, tok_chain_ + s, V, stream_);
        }
        std::vector<int32_t> chain((size_t) (limit_drafts + 1), 0);
        gpu::stream_sync(stream_);
        gpu::copy(chain.data(), tok_chain_, (size_t) (limit_drafts + 1) * sizeof(int32_t));
        for (int i = 0; i < limit_drafts; ++i) out_drafts[i] = chain[(size_t) i + 1];
        return limit_drafts;
    }

    const float fallback_p = use_shortlist ? DraftShortlist::fallback_prob_threshold() : 0.0f;
    const int sl_cap = use_shortlist ? (int) shortlist_->count() : V;
    float cum_p = 1.0f;
    int n_out = 0;
    for (int s = 1; s <= limit_drafts; ++s) {
        kernels::dspark_markov_joint(state_, markov_w1_f32_, nullptr, cur_, ctx_vec, tok_chain_, joint_, s, R, D,
                                     stream_);
        linear(rnn_proj_w_, joint_, rproj_, 1);
        kernels::dspark_markov_rnn_update(rproj_, rnn_proj_b_, state_, latent_, R, stream_);
        if (use_fold) {
            folded_logits(s);
        } else {
            linear(hidden_out_w_, latent_, corr_, 1);
            kernels::dspark_add_bias(corr_, hidden_out_b_, D, stream_);
            kernels::dspark_add(cur_ + (size_t) s * (size_t) D, corr_, comb_, D, stream_);
        }

        int32_t tok = -1;
        float prob = 1.0f;
        strata::spec::DraftDist dist;
        if (trav_draw) {
            kernels::SamplerParams sp = draft_sp_;
            sp.counter = (uint64_t) (anchor_pos + s - 1);
            sp.logit_bias = nullptr;
            sp.allowed = nullptr;
            sp.penalty_last_n = 0;
            auto draw_from_logits = [&](int nv, bool from_sl, float& mode_p) -> bool {
                if (cfg_.logit_softcap > 0.0f) kernels::logit_softcap(logits_, nv, cfg_.logit_softcap, stream_);
                kernels::sample_candidates(logits_, 1, nv, nullptr, 0, sp, d_cand_, nullptr, stream_);
                gpu::copy_async(h_cand_, d_cand_, sizeof(kernels::SampleCandidates), stream_);
                gpu::stream_sync(stream_);
                const int cnt = std::clamp((int) h_cand_->count, 0, kernels::SampleCandidates::kMaxCand);
                int32_t mapped_ids[kernels::SampleCandidates::kMaxCand] = {};
                for (int i = 0; i < cnt; ++i) {
                    mapped_ids[i] = from_sl ? shortlist_->map_id(h_cand_->ids[i]) : h_cand_->ids[i];
                }
                float picked_p = 1.0f;
                if (strata::spec::draft_dist_sample_chain(mapped_ids, h_cand_->val, cnt, V, sp.seed,
                                                          (uint64_t) anchor_pos, (uint64_t) (anchor_pos + s - 1), s,
                                                          &dist, &picked_p)) {
                    tok = dist.x;
                    mode_p = (float) *std::max_element(dist.q, dist.q + dist.count);
                    return true;
                }
                dist = strata::spec::DraftDist{};
                dist.status = -1;
                tok = cnt > 0 && mapped_ids[0] >= 0 ? mapped_ids[0] : -1;
                mode_p = 0.0f;
                return false;
            };
            if (use_shortlist) {
                shortlist_unembed_(comb_, logits_, sl_cap, stream_);
                draw_from_logits(sl_cap, true, prob);
                if (fallback_p > 0.0f && prob < fallback_p) {
                    unembed_(comb_, logits_, V, stream_);
                    draw_from_logits(V, false, prob);
                    if (tok >= 0 && tok < V && shortlist_head_rows_ != nullptr)
                        shortlist_->observe_tokens(&tok, 1, shortlist_head_rows_, stream_);
                }
            } else {
                if (!use_fold) unembed_(comb_, logits_, V, stream_);
                draw_from_logits(V, false, prob);
            }
        } else if (use_shortlist) {
            shortlist_unembed_(comb_, logits_, sl_cap, stream_);
            kernels::dspark_argmax_prob_row(logits_, part_v_, part_i_, d_step_tok_, d_step_prob_, sl_cap,
                                            cfg_.logit_softcap, stream_);
            gpu::copy_async(h_step_tok_, d_step_tok_, sizeof(int32_t), stream_);
            gpu::copy_async(h_step_prob_, d_step_prob_, sizeof(float), stream_);
            gpu::stream_sync(stream_);
            tok = shortlist_->map_id(*h_step_tok_);
            prob = *h_step_prob_;
            if (fallback_p > 0.0f && prob < fallback_p) {
                unembed_(comb_, logits_, V, stream_);
                kernels::dspark_argmax_prob_row(logits_, part_v_, part_i_, d_step_tok_, d_step_prob_, V,
                                                cfg_.logit_softcap, stream_);
                gpu::copy_async(h_step_tok_, d_step_tok_, sizeof(int32_t), stream_);
                gpu::copy_async(h_step_prob_, d_step_prob_, sizeof(float), stream_);
                gpu::stream_sync(stream_);
                tok = *h_step_tok_;
                prob = *h_step_prob_;
                if (tok >= 0 && tok < V && shortlist_head_rows_ != nullptr)
                    shortlist_->observe_tokens(&tok, 1, shortlist_head_rows_, stream_);
            }
        } else {
            if (!use_fold) unembed_(comb_, logits_, V, stream_);
            kernels::dspark_argmax_prob_row(logits_, part_v_, part_i_, d_step_tok_, d_step_prob_, V,
                                            cfg_.logit_softcap, stream_);
            gpu::copy_async(h_step_tok_, d_step_tok_, sizeof(int32_t), stream_);
            gpu::copy_async(h_step_prob_, d_step_prob_, sizeof(float), stream_);
            gpu::stream_sync(stream_);
            tok = *h_step_tok_;
            prob = *h_step_prob_;
        }

        if (tok < 0 || tok >= V) break;
        cum_p *= prob;
        if ((min_prob > 0.0f && prob < min_prob) || (min_cum_prob > 0.0f && cum_p < min_cum_prob)) break;
        out_drafts[n_out++] = tok;
        if (trav_draw) draft_dists_.push_back(dist);
        if (s < limit_drafts) {
            *h_step_tok_ = tok;
            gpu::copy_async(tok_chain_ + s, h_step_tok_, sizeof(int32_t), stream_);
        }
    }
    return n_out;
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
