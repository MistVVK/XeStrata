// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_glm5.cpp - MLA/DSA hybrid models (GLM-5.3-Flash, GigaChat 4) in PlainModel (plain_model.hpp).
//
// GLM-5.3-Flash (`glm5-next`, llama.cpp src/models/glm5-next.cpp at f9a95ae) and GigaChat 4 (`gigachat4`,
// llama.cpp src/models/gigachat4.cpp) share this path via runtime spec parameters:
//
//   residuals:  4-stream mHC (GLM-5.3-Flash: hc_pre / hc_post / hc_mean) or 1-stream pre_post GatedNorm (GigaChat 4)
//   recurrent:  KDA (GLM-5.3-Flash) or grouped-head Gated DeltaNet with 2x sigmoid gate (GigaChat 4)
//   MLA/DSA:    absorbed MLA (NoPE 256/256 for GLM-5.3-Flash; NORM-YaRN-RoPE 192/128 + alpha_q/kv + gated_attention
//               for GigaChat 4) with either 4-pool NoPE DSA (GLM-5.3-Flash) or 1-token NEOX-YaRN-RoPE DSA (GigaChat 4)
//   FFN:        leading dense SwiGLU, then sigmoid-routed MoE + shared expert (no gate), clamped SwiGLU;
//               MTP block with either MoE (GLM-5.3-Flash) or dense FFN + optional own embed/head (GigaChat 4)
//
// The prompt runs in chunks (src/prefill/plain_prompt_glm5.cpp).
#include "strata/core/plain_model.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kHC = 4, kMix = (2 + kHC) * kHC;
constexpr int kF32 = 0, kBF16 = 30;
constexpr int kQ6K = 14, kQ80 = 8;
constexpr float kL2Eps = 1e-6f;   // llama.cpp's FLA l2 norm

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

/// A projection's GGUF type before the engine's row order (the byte count of its rows)
int file_type(int t) { return t == k::kNativeQ6KRows ? kQ6K : t == k::kNativeQ8Rows ? kQ80 : t; }

/// Byte stride of one per-head matrix `[n_in, n_out]` inside a 3D MLA tensor (`attn_k_b` / `attn_v_b`)
size_t head_bytes(int type, int n_in, int n_out) {
    if (type == kBF16) return (size_t) n_in * (size_t) n_out * 2;
    if (type == kF32) return (size_t) n_in * (size_t) n_out * 4;
    return k::native_mmvq_weight_bytes(file_type(type), n_in, n_out);
}

bool is_q8_weight(int type) { return type >= 0 && type != kBF16 && type != kF32; }

}  // namespace

bool PlainModel::upload_gated_norm(const GgufModel& m, const std::string& base, uint64_t dim, GatedNormW& out,
                                   std::string& err, bool optional) {
    out = GatedNormW{};
    if (optional && m.find(base + ".weight") == nullptr) return true;
    if (!upload_f32(m, base + ".weight", dim, out.w, err)) return false;
    if (spec_.norm_gate_rank > 0) {
        const uint64_t r = (uint64_t) spec_.norm_gate_rank;
        if (!upload_f32(m, base + "_gate_up.weight", dim * r, out.gate_up, err) ||
            !upload_f32(m, base + "_gate_down.weight", r * dim, out.gate_down, err))
            return false;
    }
    return true;
}

bool PlainModel::load_gblock(const GgufModel& m, int64_t l, GBlock& b, std::string& err, bool mtp) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const int64_t H = s.n_head, S = s.kda_head_dim, C = H * S;
    const int64_t QLR = s.q_lora_rank, KVR = s.kv_lora_rank, QK = s.key_length_mla, VD = s.value_length_mla;
    const int64_t QK_NOPE = QK - g_qk_rope_;
    const int64_t IH = s.idx_n_head, ID = s.idx_key_length;
    const std::string p = "blk." + std::to_string(l) + ".";
    auto bad = [&](const char* what) {
        err = "plain model: block " + std::to_string(l) + "'s " + what + " have other shapes";
        return false;
    };
    if (!upload_gated_norm(m, p + "attn_norm", N, b.attn_norm_g, err) ||
        !upload_gated_norm(m, p + "ffn_norm", N, b.ffn_norm_g, err))
        return false;
    b.attn_norm = b.attn_norm_g.w;
    b.ffn_norm = b.ffn_norm_g.w;
    if (g_pre_post_ &&
        (!upload_gated_norm(m, p + "post_attention_norm", N, b.attn_post_g, err) ||
         !upload_gated_norm(m, p + "post_ffw_norm", N, b.ffn_post_g, err)))
        return false;
    if (!mtp && g_hc_ > 1) {
        if (!upload(m, p + "hc_attn_fn.weight", b.hc_attn_fn, err) ||
            !upload_f32(m, p + "hc_attn_base.weight", kMix, b.hc_attn_base, err) ||
            !upload_f32(m, p + "hc_attn_scale.weight", 3, b.hc_attn_scale, err) ||
            !upload(m, p + "hc_ffn_fn.weight", b.hc_ffn_fn, err) ||
            !upload_f32(m, p + "hc_ffn_base.weight", kMix, b.hc_ffn_base, err) ||
            !upload_f32(m, p + "hc_ffn_scale.weight", 3, b.hc_ffn_scale, err))
            return false;
        for (const W* w : {&b.hc_attn_fn, &b.hc_ffn_fn})
            if ((uint64_t) w->n_in != kHC * N || w->n_out != kMix) return bad("mHC mixes");
    }
    if (b.kda) {
        if (!upload(m, p + "attn_q.weight", b.q, err) || !upload(m, p + "attn_k.weight", b.k, err) ||
            !upload(m, p + "attn_v.weight", b.v, err) || !upload(m, p + "ssm_f_a.weight", b.f_a, err) ||
            !upload(m, p + "ssm_f_b.weight", b.f_b, err) || !upload(m, p + "ssm_beta.weight", b.beta, err) ||
            !upload(m, p + "ssm_g_a.weight", b.g_a, err) || !upload(m, p + "ssm_g_b.weight", b.g_b, err) ||
            !upload(m, p + "attn_output.weight", b.o, err) ||
            !upload_f32(m, p + "ssm_conv1d_q.weight", (uint64_t) (C * s.ssm_d_conv), b.conv_q, err) ||
            !upload_f32(m, p + "ssm_conv1d_k.weight", (uint64_t) (C * s.ssm_d_conv), b.conv_k, err) ||
            !upload_f32(m, p + "ssm_conv1d_v.weight", (uint64_t) (C * s.ssm_d_conv), b.conv_v, err) ||
            !upload_f32(m, p + "ssm_dt.bias", (uint64_t) C, b.dt, err) ||
            !upload_f32(m, p + "ssm_a", (uint64_t) H, b.a, err) ||
            !upload_f32(m, p + "ssm_norm.weight", (uint64_t) S, b.o_norm, err))
            return false;
        for (const W* w : {&b.q, &b.k, &b.v})
            if ((uint64_t) w->n_in != N || w->n_out != C) return bad("KDA projections");
        if (b.f_a.n_out != S || b.g_a.n_out != S || b.f_b.n_in != S || b.g_b.n_in != S || b.f_b.n_out != C ||
            b.g_b.n_out != C || b.beta.n_out != H || b.o.n_in != C || (uint64_t) b.o.n_out != N)
            return bad("KDA gates");
    } else if (b.gdn) {
        const uint64_t GC = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner);
        if (!upload(m, p + "attn_qkv.weight", b.gdn_qkv, err) ||
            !upload(m, p + "attn_gate.weight", b.gdn_z, err) ||
            !upload(m, p + "ssm_alpha.weight", b.gdn_alpha, err, true) ||
            !upload(m, p + "ssm_beta.weight", b.gdn_beta, err, true) ||
            (b.gdn_alpha.type != kBF16 && b.gdn_alpha.type != kF32 &&
             (!upload(m, p + "ssm_alpha.weight", b.gdn_alpha_f, err, true, true) ||
              !upload(m, p + "ssm_beta.weight", b.gdn_beta_f, err, true, true))) ||
            !upload(m, p + "ssm_out.weight", b.o, err) ||
            !upload_f32(m, p + "ssm_conv1d.weight", GC * (uint64_t) s.ssm_d_conv, b.gdn_conv, err) ||
            !upload_f32(m, p + "ssm_dt.bias", (uint64_t) s.ssm_dt_rank, b.dt, err) ||
            !upload_f32(m, p + "ssm_a", (uint64_t) s.ssm_dt_rank, b.a, err) ||
            !upload_f32(m, p + "ssm_norm.weight", (uint64_t) s.ssm_d_state, b.o_norm, err))
            return false;
        // GigaChat 4 scales the sigmoid-gated GDN output norm by 2.0 (linear_sigmoid_gate_scale); folding the exact
        // power-of-two factor into ssm_norm keeps decode, prefill and chunked-scan kernels bit-identical.
        if (s.arch == ModelArch::GigaChat4)
            k::scale_inplace(const_cast<float*>(b.o_norm), s.ssm_d_state, 2.0f, cs_);
        if ((uint64_t) b.gdn_qkv.n_in != N || (uint64_t) b.gdn_qkv.n_out != GC || (uint64_t) b.gdn_z.n_in != N ||
            b.gdn_z.n_out != s.ssm_d_inner || b.gdn_alpha.n_out != s.ssm_dt_rank ||
            b.gdn_beta.n_out != s.ssm_dt_rank || b.o.n_in != s.ssm_d_inner || (uint64_t) b.o.n_out != N)
            return bad("GDN projections");
    } else {
        b.indexed = mtp ? (s.idx_top_k > 0) : s.layer_indexed(l);
        if (!upload(m, p + "attn_q_a.weight", b.q_a, err) || !upload(m, p + "attn_q_b.weight", b.q_b, err) ||
            !upload(m, p + "attn_kv_a_mqa.weight", b.kv_a, err) || !upload(m, p + "attn_k_b.weight", b.k_b, err) ||
            !upload(m, p + "attn_v_b.weight", b.v_b, err) || !upload(m, p + "attn_output.weight", b.o, err) ||
            !upload_gated_norm(m, p + "attn_q_a_norm", (uint64_t) QLR, b.q_a_norm_g, err) ||
            !upload_gated_norm(m, p + "attn_kv_a_norm", (uint64_t) KVR, b.kv_a_norm_g, err))
            return false;
        b.q_a_norm = b.q_a_norm_g.w;
        b.kv_a_norm = b.kv_a_norm_g.w;
        if (g_gated_attn_ && !upload(m, p + "attn_gate.weight", b.attn_gate, err)) return false;
        if ((uint64_t) b.q_a.n_in != N || b.q_a.n_out != QLR || b.q_b.n_in != QLR || b.q_b.n_out != H * QK ||
            (uint64_t) b.kv_a.n_in != N || b.kv_a.n_out != g_lat_w_ || b.k_b.n_in != QK_NOPE ||
            b.k_b.n_out != KVR * H || b.v_b.n_in != KVR || b.v_b.n_out != VD * H || b.o.n_in != H * VD ||
            (uint64_t) b.o.n_out != N ||
            (g_gated_attn_ && ((uint64_t) b.attn_gate.n_in != N || b.attn_gate.n_out != H * VD)))
            return bad("MLA projections");
        if (b.indexed) {
            if (!upload(m, p + "indexer.attn_q_b.weight", b.idx_q_b, err) ||
                !upload(m, p + "indexer.attn_k.weight", b.idx_k, err) ||
                !upload_f32(m, p + "indexer.k_norm.weight", (uint64_t) ID, b.idx_k_norm, err) ||
                !upload(m, p + "indexer.proj.weight", b.idx_proj_w, err, true))
                return false;
            if (s.idx_kpool > 1 &&
                (!upload(m, p + "indexer_compressor_gate.weight", b.idx_gate, err) ||
                 !upload_f32(m, p + "indexer.k_norm.bias", (uint64_t) ID, b.idx_k_norm_b, err) ||
                 !upload_f32(m, p + "indexer_compressor_ape.weight", (uint64_t) (ID * s.idx_kpool), b.idx_ape, err)))
                return false;
            if (b.idx_q_b.n_in != QLR || b.idx_q_b.n_out != IH * ID || (uint64_t) b.idx_k.n_in != N ||
                b.idx_k.n_out != ID || (uint64_t) b.idx_proj_w.n_in != N || b.idx_proj_w.n_out != IH ||
                (s.idx_kpool > 1 && ((uint64_t) b.idx_gate.n_in != N || b.idx_gate.n_out != ID)))
                return bad("indexer projections");
        }
    }
    // the FFN: a leading/dense-MTP layer's dense SwiGLU, else the router and the shared expert; the clamp the file gives
    const bool dense = l < s.n_dense_lead || (mtp && mtp_dense_);
    const int64_t FW = dense ? s.n_ff : s.n_ff_shexp;
    if (!upload(m, p + (dense ? "ffn_gate.weight" : "ffn_gate_shexp.weight"), b.ffn_gate, err) ||
        !upload(m, p + (dense ? "ffn_up.weight" : "ffn_up_shexp.weight"), b.ffn_up, err) ||
        !upload(m, p + (dense ? "ffn_down.weight" : "ffn_down_shexp.weight"), b.ffn_down, err))
        return false;
    if ((uint64_t) b.ffn_gate.n_in != N || b.ffn_gate.n_out != FW || (uint64_t) b.ffn_up.n_in != N ||
        b.ffn_up.n_out != FW || b.ffn_down.n_in != FW || (uint64_t) b.ffn_down.n_out != N)
        return bad(dense ? "dense FFN" : "shared expert");
    if (!dense && (!upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err) ||
                   !upload_f32(m, p + "exp_probs_b.bias", E, b.router_b, err)))
        return false;
    b.clamp = (size_t) l < s.swiglu_clamp_shexp.size() ? (float) s.swiglu_clamp_shexp[(size_t) l] : 0.0f;
    return true;
}

bool PlainModel::load_glm5(std::string& err) {
    const ModelSpec& s = spec_;
    const bool gc4 = s.arch == ModelArch::GigaChat4;
    glm_ = true;
    g_hc_ = gc4 ? 1 : s.hc;
    g_qk_rope_ = gc4 ? s.rope_dims : 0;
    g_lat_w_ = s.kv_lora_rank + g_qk_rope_;
    g_pre_post_ = s.norm_gate_rank > 0;
    g_gated_attn_ = gc4;
    g_mla_scale_ = gc4;
    mtp_dense_ = gc4;
    // MLA latent and indexer caches are FP16 only
    if (opt_.kv_int8 || opt_.kv_q4 != 0 || opt_.kv_tcq != 0 || opt_.kv_i4r != 0) {
        err = "plain model: --kv int8, q4_0, k8v4, tcq4, tcq5, i4r and i6r are not available for " + s.arch_name + " yet";
        return false;
    }
    const bool has_kda = s.kda_head_dim > 0;
    const bool has_gdn = !has_kda && s.ssm_dt_rank > 0;
    const bool shape_ok =
        (g_hc_ == 1 || g_hc_ == 4) &&
        s.kv_lora_rank == 512 && s.key_length_mla > g_qk_rope_ && s.value_length_mla > 0 &&
        (g_qk_rope_ == 0 || g_qk_rope_ == 64) &&
        (s.idx_top_k == 0 || (s.idx_key_length == 128 && (s.idx_kpool == 1 || s.idx_kpool == 4))) &&
        s.n_expert_used <= 15 && s.gating == ExpertGating::Sigmoid && s.n_ff_shexp > 0 &&
        s.n_embd % 256 == 0 && s.q_lora_rank % 32 == 0 &&
        (!has_kda || (s.kda_head_dim == 128 && s.ssm_d_conv == 4 && s.kda_gate_lower_bound < 0 && g_hc_ == 4)) &&
        (!has_gdn || (s.ssm_d_state == 128 && s.ssm_d_conv == 4 && s.ssm_dt_rank % s.ssm_n_group == 0 &&
                      s.ssm_d_inner == s.ssm_dt_rank * s.ssm_d_state));
    if (!shape_ok) {
        err = "plain model: a " + s.arch_name + " shape this engine's kernels are not built for";
        return false;
    }
    if (g_qk_rope_ > 0) {
        if (!rope_scalings(s, opt_, rope_full_, rope_swa_, err)) return false;
        k::rope_scaling_set(rope_full_);
        const double attn_org = opt_.yarn_attn_factor;
        const double lm = s.yarn_log_mul > 0.0 ? s.yarn_log_mul : 0.0;
        const double ms = (rope_full_.type != k::RopeScalingType::None && rope_full_.ext_factor != 0.0)
                              ? attn_org * (1.0 + lm * std::log(1.0 / rope_full_.freq_scale()))
                              : attn_org;
        g_kq_scale_ = (float) (ms * ms / std::sqrt((double) s.key_length_mla));
    } else {
        g_kq_scale_ = 1.0f / std::sqrt((float) s.key_length_mla);
    }
    if (has_gdn) {
        k::gdn_set_silu_gate(false);
        k::gdn_set_grouped_heads(true);
    }
    // the MTP layer (blk.<n_layer>, nextn.*): drafts for speculative windows, as the Qwen-family files'; the last
    // stage's
    model_mtp_ = opt_.spec >= 2 && s.n_nextn == 1 &&
                 model_->find("blk." + std::to_string(s.n_layer) + ".nextn.eh_proj.weight") != nullptr;
    has_mtp_ = model_mtp_ && last();
    // its decode windows keep their graphs, as the other MoE models' (load_qwen): a window answers the CPU's rings
    // between its graph segments, which the straight form does not.
    step_form_.fix(0);
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }
    // the routed experts' SwiGLU limit: one for every MoE layer (a process setting, before any graph)
    {
        float lim = 0.0f;
        bool one = true;
        for (int64_t l = s.n_dense_lead; l < s.n_layer; ++l) {
            const float v = (size_t) l < s.swiglu_clamp_exp.size() ? (float) s.swiglu_clamp_exp[(size_t) l] : 0.0f;
            if (l == s.n_dense_lead) lim = v;
            else one = one && v == lim;
        }
        if (!one) { err = "plain model: the experts' SwiGLU limits differ between layers"; return false; }
        k::expert_swiglu_set_limit(lim);
    }

    const GgufModel& m = *model_;
    if (!load_embedding(err)) return false;
    if (last()) {   // the head: the last stage's
        if (!upload(m, head_name(), head_, err) ||
            !upload_gated_norm(m, "output_norm", (uint64_t) s.n_embd, out_norm_g_, err))
            return false;
        out_norm_ = out_norm_g_.w;
        if (head_.n_in != s.n_embd || head_.n_out != n_vocab_) {
            err = std::string("plain model: ") + head_name() + "'s shape";
            return false;
        }
    }
    gblocks_.resize((size_t) s.n_layer);
    int64_t n_rec = 0, n_dsa = 0;
    for (int64_t l = 0; l < s.n_layer; ++l) {   // the indices count every block; this stage loads its own
        GBlock& b = gblocks_[(size_t) l];
        b.kda = has_kda && s.recurrent[(size_t) l];
        b.gdn = has_gdn && s.recurrent[(size_t) l];
        b.idx = (b.kda || b.gdn) ? n_rec++ : n_dsa++;
        if (l >= lb_ && l < le_ && !load_gblock(m, l, b, err)) return false;
    }
    if (n_dsa == 0) { err = "plain model: the model has no MLA/DSA block"; return false; }
    if (!setup_taps(err)) return false;
    if (has_mtp_) {   // an MLA/DSA block of its own caches, after the trunk's
        const std::string p = "blk." + std::to_string(s.n_layer) + ".nextn.";
        mtp_allocs_[0] = allocs_.size();   // the layer's own weights (release_mtp)
        gmtp_.kda = false;
        gmtp_.gdn = false;
        gmtp_.idx = n_dsa++;
        if (!load_gblock(m, s.n_layer, gmtp_, err, true) || !upload(m, p + "eh_proj.weight", mtp_eh_, err) ||
            !upload_gated_norm(m, p + "enorm", (uint64_t) s.n_embd, mtp_enorm_g_, err) ||
            !upload_gated_norm(m, p + "hnorm", (uint64_t) s.n_embd, mtp_hnorm_g_, err))
            return false;
        mtp_enorm_ = mtp_enorm_g_.w;
        mtp_hnorm_ = mtp_hnorm_g_.w;
        if (m.find(p + "shared_head_norm.weight") == nullptr) {
            mtp_head_norm_g_ = out_norm_g_;
            mtp_head_norm_ = out_norm_;
        } else {
            if (!upload_gated_norm(m, p + "shared_head_norm", (uint64_t) s.n_embd, mtp_head_norm_g_, err))
                return false;
            mtp_head_norm_ = mtp_head_norm_g_.w;
        }
        if (mtp_eh_.n_in != 2 * s.n_embd || mtp_eh_.n_out != s.n_embd) {
            err = "plain model: the MTP layer's eh_proj has another shape";
            return false;
        }
        // optional MTP-specific embedding (read on the host, 0 VRAM) and LM head (on GPU)
        size_t eat = 0;
        if (const TensorInfo* et = m.find(p + "embed_tokens.weight", &eat)) {
            if (et->shape.size() != 2 || (int64_t) et->shape[0] != s.n_embd || (int64_t) et->shape[1] != n_vocab_ ||
                !m.in_bounds(*et, eat)) {
                err = "plain model: the MTP layer's embed_tokens has another shape";
                return false;
            }
            mtp_emb_type_ = (int) et->type;
            mtp_emb_row_ = k::cpu::native_row_bytes(mtp_emb_type_, s.n_embd);
            if (mtp_emb_row_ == 0) {
                err = "plain model: the MTP layer's embed_tokens has no host dequantizer";
                return false;
            }
            mtp_emb_ = m.shard(eat).tensor_data(*et);
        }
        if (m.find(p + "shared_head_head.weight") != nullptr) {
            mtp_head_name_ = p + "shared_head_head.weight";
            if (!upload(m, mtp_head_name_, mtp_head_, err)) return false;
            if (mtp_head_.n_in != s.n_embd || mtp_head_.n_out != n_vocab_) {
                err = "plain model: the MTP layer's shared_head_head has another shape";
                return false;
            }
        }
        mtp_allocs_[1] = allocs_.size();
    }

    if (!tune_uploaded(err)) return false;
    try {   // BF16 GEMV tuning and GDN decode-window form tuning
        auto tune_bf16 = [&](const GBlock& b) {
            for (const W* w : {&b.hc_attn_fn, &b.hc_ffn_fn, &b.q, &b.k, &b.v, &b.f_a, &b.f_b, &b.beta, &b.g_a, &b.g_b,
                               &b.gdn_qkv, &b.gdn_z, &b.gdn_alpha, &b.gdn_beta, &b.q_a, &b.q_b, &b.kv_a, &b.attn_gate,
                               &b.idx_q_b, &b.idx_k, &b.idx_gate, &b.idx_proj_w, &b.o, &b.ffn_gate, &b.ffn_up,
                               &b.ffn_down})
                if (w->data != nullptr && w->type == kBF16) k::bf16_gemv_fp32_mmvf_multi_tune(w->n_in, w->n_out, cs_);
            if (b.k_b.data != nullptr && b.k_b.type == kBF16)
                k::bf16_gemv_fp32_mmvf_multi_tune(b.k_b.n_in, (int) s.kv_lora_rank, cs_);
            if (b.v_b.data != nullptr && b.v_b.type == kBF16)
                k::bf16_gemv_fp32_mmvf_multi_tune(b.v_b.n_in, (int) s.value_length_mla, cs_);
        };
        for (int64_t l = lb_; l < le_; ++l) tune_bf16(gblocks_[(size_t) l]);
        if (has_mtp_) {
            tune_bf16(gmtp_);
            if (mtp_eh_.type == kBF16) k::bf16_gemv_fp32_mmvf_multi_tune(mtp_eh_.n_in, mtp_eh_.n_out, cs_);
            if (mtp_head_.data != nullptr && mtp_head_.type == kBF16)
                k::bf16_gemv_fp32_mmvf_multi_tune(mtp_head_.n_in, mtp_head_.n_out, cs_);
        }
        if (last() && head_.type == kBF16) k::bf16_gemv_fp32_mmvf_multi_tune(head_.n_in, head_.n_out, cs_);
        if (has_gdn && std::any_of(gblocks_.begin() + lb_, gblocks_.begin() + le_, [](const GBlock& b) { return b.gdn; }))
            k::gdn_step_tune((int) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner), (int) s.ssm_n_group,
                             (int) s.ssm_dt_rank, cs_);
    } catch (const std::exception& e) {
        err = std::string("plain model: timing BF16 products / GDN recurrence: ") + e.what();
        return false;
    }

    // per-sequence state: recurrent states (KDA or GDN) and MLA/DSA caches
    const int64_t H = s.n_head, S = has_kda ? s.kda_head_dim : s.ssm_d_state;
    const int64_t C_kda = has_kda ? H * S : 0;
    const int64_t HK = s.ssm_n_group, HV = s.ssm_dt_rank, ZV = s.ssm_d_inner;
    const int64_t C_gdn = has_gdn ? 2 * HK * S + ZV : 0;
    const int64_t KVR = s.kv_lora_rank, ID = s.idx_key_length;
    if (auto_max_cells_ && first()) {
        auto_max_cells_ = false;
        size_t fb = 0, tb = 0;
        if (strata::gpu::mem_info(&fb, &tb) && fb > 0) {
            const uint64_t free_b = std::min<uint64_t>(fb, opt_.vram_free_mib >= 0 ? ((uint64_t) opt_.vram_free_mib << 20) : fb);
            const bool need_ic = s.idx_top_k > 0 && s.idx_kpool > 1;
            const bool need_pl = s.idx_top_k > 0 && s.idx_kpool > 0;
            const uint64_t per_cell_dsa =
                (need_ic ? (uint64_t) (2 * ID) * 4 : 0ull) +
                (need_pl ? ((uint64_t) ID * 4 + (uint64_t) s.idx_kpool - 1) / (uint64_t) s.idx_kpool : 0ull) +
                (opt_.kv_ram ? 0ull : (uint64_t) g_lat_w_ * 2);
            const uint64_t stage_per_cell = opt_.kv_ram ? (uint64_t) g_lat_w_ * 2 : 0ull;
            auto pick_stage = [&](uint64_t s_free, uint64_t s_tb, int64_t res_mib_s, bool is_last,
                                  int64_t n_dsa_s, int64_t cap_cells) -> int64_t {
                const uint64_t res_b =
                    (res_mib_s >= 0 ? (static_cast<uint64_t>(res_mib_s) << 20)
                                    : core::vram_room(s_tb, 1, kTierRoomLeast)) +
                    (is_last ? opt_.draft_reserve_bytes : 0ull) + (512ull << 20);
                const uint64_t healthy_tier = std::max<uint64_t>(1536ull << 20, s_free / 4);
                const uint64_t hard_tier = 640ull << 20;
                const uint64_t per_cell =
                    static_cast<uint64_t>(std::max<int64_t>(1, n_dsa_s)) * per_cell_dsa + stage_per_cell;
                auto pick_for = [&](uint64_t tier_floor) -> int64_t {
                    if (s_free <= res_b + tier_floor || per_cell == 0) return 0;
                    const uint64_t room = s_free - res_b - tier_floor;
                    return std::min<int64_t>(cap_cells, (int64_t) (room / per_cell / 1024 * 1024));
                };
                int64_t p = pick_for(healthy_tier);
                if (p < 4096) p = pick_for(hard_tier);
                return p;
            };
            int64_t n_dsa_0 = 0;
            for (int64_t l = lb_; l < le_; ++l)
                if (!gblocks_[(size_t) l].kda && !gblocks_[(size_t) l].gdn) ++n_dsa_0;
            if (has_mtp_) ++n_dsa_0;
            int64_t picked = pick_stage(free_b, tb, opt_.reserve_mib, last(), n_dsa_0, auto_max_cap_);
            if (!last() && !opt_.split_at.empty() && split_devs_.size() >= opt_.split_at.size() + 1) {
                const int n_stages = static_cast<int>(opt_.split_at.size()) + 1;
                const size_t rec_state_b = has_kda ? (size_t) (H * S * S) * 4
                                                   : (has_gdn ? (size_t) (S * HV * S) * 4 : 0u);
                const size_t rec_conv_b = has_kda ? (size_t) (3 * C_kda * (s.ssm_d_conv - 1)) * 4
                                                  : (has_gdn ? (size_t) (C_gdn * (s.ssm_d_conv - 1)) * 4 : 0u);
                const int64_t snap_mult =
                    1 + ((model_mtp_ || opt_.draft_windows > 0) ? std::max<int64_t>(1, opt_.max_t - 1) : 0);
                for (int si = 1; si < n_stages; ++si) {
                    const size_t idx = static_cast<size_t>(si);
                    const int64_t s_lb = opt_.split_at[idx - 1];
                    const int64_t s_le = si + 1 < n_stages ? opt_.split_at[idx] : s.n_layer;
                    const bool is_last = (si + 1 == n_stages);
                    size_t sf = 0, st = 0;
                    {
                        const OnDevice on(split_devs_[idx]);
                        if (!strata::gpu::mem_info(&sf, &st) || sf == 0) {
                            picked = std::min<int64_t>(picked > 0 ? picked : 32768, 32768);
                            break;
                        }
                    }
                    uint64_t fixed_s = 0;
                    for (size_t sh = 0; sh < m.size(); ++sh) {
                        for (const TensorInfo& ti : m.shard(sh).tensors()) {
                            if (ti.name.rfind("blk.", 0) == 0) {
                                if (ti.name.find("_exps.weight") != std::string::npos) continue;
                                const int64_t l = std::strtoll(ti.name.c_str() + 4, nullptr, 10);
                                if ((l >= s_lb && l < s_le) || (is_last && model_mtp_ && l == s.n_layer))
                                    fixed_s += tensor_payload_bytes(ti);
                            } else if (is_last && (ti.name == head_name() || ti.name == "output_norm.weight")) {
                                fixed_s += tensor_payload_bytes(ti);
                            }
                        }
                    }
                    int64_t n_rec_s = 0, n_dsa_s = 0;
                    for (int64_t l = s_lb; l < s_le; ++l) {
                        if (gblocks_[(size_t) l].kda || gblocks_[(size_t) l].gdn) ++n_rec_s;
                        else ++n_dsa_s;
                    }
                    if (is_last && model_mtp_) ++n_dsa_s;
                    fixed_s += static_cast<uint64_t>(n_rec_s) * static_cast<uint64_t>(rec_state_b + rec_conv_b) *
                               static_cast<uint64_t>(snap_mult);
                    const uint64_t s_free = static_cast<uint64_t>(sf) > fixed_s ? (static_cast<uint64_t>(sf) - fixed_s) : 0ull;
                    const int64_t res_mib_s = opt_.reserve_later_mib >= 0 ? opt_.reserve_later_mib : opt_.reserve_mib;
                    const int64_t ps = pick_stage(s_free, st, res_mib_s, is_last, n_dsa_s,
                                                  picked > 0 ? picked : auto_max_cap_);
                    picked = picked > 0 ? std::min<int64_t>(picked, ps) : ps;
                }
            }
            opt_.max_cells = std::clamp<int64_t>(picked > 0 ? picked : 4096, 2048, auto_max_cap_);
            std::fprintf(stderr, "xestrata plain: --max-context auto resolved ceiling to %lld tokens (MLA/DSA)\n",
                         (long long) opt_.max_cells);
        } else {
            opt_.max_cells = std::min<int64_t>(auto_max_cap_, 32768);
        }
    }
    if (s.idx_kpool > 1)
        opt_.max_cells = (opt_.max_cells + s.idx_kpool - 1) / s.idx_kpool * s.idx_kpool;
    const int64_t cells = opt_.max_cells;
    if (has_kda) {
        state_bytes_ = (size_t) (H * S * S) * 4;
        conv_bytes_ = (size_t) (3 * C_kda * (s.ssm_d_conv - 1)) * 4;
    } else if (has_gdn) {
        state_bytes_ = (size_t) (S * HV * S) * 4;
        conv_bytes_ = (size_t) (C_gdn * (s.ssm_d_conv - 1)) * 4;
    }
    g_max_blocks_ = s.idx_kpool > 0 ? cells / s.idx_kpool + 1 : 0;
    auto mine = [&](bool rec, int64_t idx) {   // a recurrent or MLA/DSA block of this stage's (MTP on the last)
        if (!rec && has_mtp_ && idx == gmtp_.idx) return true;
        for (int64_t l = lb_; l < le_; ++l) {
            const bool is_rec = gblocks_[(size_t) l].kda || gblocks_[(size_t) l].gdn;
            if (is_rec == rec && gblocks_[(size_t) l].idx == idx) return true;
        }
        return false;
    };
    gdn_state_.assign((size_t) n_rec, nullptr);
    gdn_conv_.assign((size_t) n_rec, nullptr);
    for (int64_t i = 0; i < n_rec; ++i) {
        if (!mine(true, i)) continue;
        float *st = nullptr, *cv = nullptr;
        if (!strata::gpu::alloc_device(&st, state_bytes_) || !strata::gpu::alloc_device(&cv, conv_bytes_)) {
            err = "plain model: no VRAM for the recurrent states";
            return false;
        }
        allocs_.push_back(st);
        allocs_.push_back(cv);
        gdn_state_[(size_t) i] = st;
        gdn_conv_[(size_t) i] = cv;
    }
    // recurrent states after a window's rows but its last, for going back to the last accepted draft (every stage's)
    if (model_mtp_ || opt_.draft_windows > 0) {
        if (model_mtp_) opt_.spec = std::min({opt_.spec, opt_.max_t, k::kGlm5MaxSnaps + 1});
        n_mtp_ = model_mtp_ ? opt_.spec - 1 : 0;
        n_snap_load_ = n_mtp_;
        n_snap_ = std::max(n_mtp_, std::min({opt_.draft_windows, opt_.max_t - 1, k::kGlm5MaxSnaps}));
        gdn_snap_.assign(gdn_state_.size(), {});
        conv_snap_.assign(gdn_state_.size(), {});
        for (size_t g = 0; g < gdn_state_.size(); ++g)
            for (int t = 0; t < n_snap_ && gdn_state_[g] != nullptr; ++t) {
                float *st = nullptr, *cv = nullptr;
                if (!strata::gpu::alloc_device(&st, state_bytes_) || !strata::gpu::alloc_device(&cv, conv_bytes_)) {
                    strata::gpu::free(st);
                    err = "plain model: no VRAM for the recurrent states' copies (--spec)";
                    return false;
                }
                if (t < n_snap_load_) {
                    allocs_.push_back(st);
                    allocs_.push_back(cv);
                }
                gdn_snap_[g].push_back(st);
                conv_snap_[g].push_back(cv);
            }
    }
    if (s.idx_top_k > 0) {
        k::QsaShapes qs;
        qs.idx_block = s.idx_kpool;
        qs.idx_top_k = s.idx_top_k;
        g_cap_ = k::qsa_selection_width(k::kTopkMaxCells, qs);
    } else {
        g_cap_ = cells;
    }
    const int64_t gather_stride = g_cap_ + (s.idx_kpool_select_tail && s.idx_kpool > 1 ? s.idx_kpool - 1 : 0);
    // Keep MLA latent cells directly in VRAM unless --kv-ram was forced or offloading genuinely saves VRAM needed by
    // the expert tier (> 64 MiB net savings over the staging buffers and experts do not already fit with headroom).
    bool use_kv_ram = opt_.kv_ram && n_dsa > 0;
    if (use_kv_ram && !opt_.kv_ram_explicit) {
        int64_t stage_dsa = 0;
        for (int64_t i = 0; i < n_dsa; ++i)
            if (mine(false, i)) ++stage_dsa;
        const size_t lat_bytes = (size_t) (stage_dsa * cells * g_lat_w_) * 2;
        const size_t stage_bytes = (size_t) ((opt_.max_t * gather_stride + cells) * g_lat_w_) * 2;
        size_t exp_bytes = 0;
        for (int64_t l = std::max(lb_, s.n_dense_lead); l < le_; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char* nm : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
                if (const TensorInfo* ti = m.find(p + nm)) exp_bytes += tensor_payload_bytes(*ti);
        }
        size_t free_b = 0, total_b = 0;
        const bool have_mem = strata::gpu::mem_info(&free_b, &total_b) && free_b > 0;
        const bool small_net = lat_bytes <= stage_bytes + (size_t{64} << 20);
        const bool fits_all = have_mem && free_b > exp_bytes + lat_bytes + (size_t{2} << 30);
        if (small_net || fits_all) use_kv_ram = false;
    }
    g_idx_cache_.assign((size_t) n_dsa, nullptr);
    g_pooled_.assign((size_t) n_dsa, nullptr);
    g_latent_.assign((size_t) n_dsa, nullptr);
    const bool need_idx_cache = s.idx_top_k > 0 && s.idx_kpool > 1;
    const bool need_pooled = s.idx_top_k > 0;
    for (int64_t i = 0; i < n_dsa; ++i) {
        if (!mine(false, i)) continue;
        float *ic = nullptr, *pl = nullptr;
        uint16_t* lat = nullptr;
        void* lat_host = nullptr;   // --kv-ram: the cells in host memory the GPU reads (lat its device address)
        if ((need_idx_cache && !strata::gpu::alloc_device(&ic, (size_t) (cells * 2 * ID) * 4)) ||
            (need_pooled && !strata::gpu::alloc_device(&pl, (size_t) (g_max_blocks_ * ID) * 4)) ||
            !(use_kv_ram ? mapped((size_t) (cells * g_lat_w_) * 2, &lat_host, (void**) &lat)
                         : strata::gpu::alloc_device(&lat, (size_t) (cells * g_lat_w_) * 2))) {
            err = "plain model: no " + std::string(use_kv_ram ? "RAM" : "VRAM") + " for the MLA/DSA caches (" +
                  std::to_string(cells) + " cells)";
            return false;
        }
        if (ic != nullptr) allocs_.push_back(ic);
        if (pl != nullptr) allocs_.push_back(pl);
        allocs_.push_back(use_kv_ram ? lat_host : (void*) lat);
        g_idx_cache_[(size_t) i] = ic;
        g_pooled_[(size_t) i] = pl;
        g_latent_[(size_t) i] = lat;
    }
    if (use_kv_ram && n_dsa > 0) {   // the window's gathered rows and the prompt's layer of cells, in VRAM
        g_gather_stride_ = gather_stride;
        if (!strata::gpu::alloc_device(&g_lat_gather_, (size_t) (opt_.max_t * g_gather_stride_ * g_lat_w_) * 2) ||
            !strata::gpu::alloc_device(&g_lat_stage_, (size_t) (cells * g_lat_w_) * 2)) {
            err = "plain model: no VRAM for --kv-ram's buffers";
            return false;
        }
        allocs_.push_back(g_lat_gather_);
        allocs_.push_back(g_lat_stage_);
        std::fprintf(stderr, "xestrata plain: --kv-ram: the MLA latent cells in RAM (%.1f MiB), %.1f MiB of VRAM for them\n",
                     (double) (n_dsa * cells * g_lat_w_ * 2) / 1048576.0,
                     (double) ((opt_.max_t * g_gather_stride_ + cells) * g_lat_w_ * 2) / 1048576.0);
    }

    // the window's buffers
    const uint64_t T = (uint64_t) opt_.max_t, N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const uint64_t K = (uint64_t) s.n_expert_used, NH = (uint64_t) H;
    const uint64_t QLR = (uint64_t) s.q_lora_rank, QK = (uint64_t) s.key_length_mla, VD = (uint64_t) s.value_length_mla;
    const uint64_t QK_NOPE = (uint64_t) (QK - (uint64_t) g_qk_rope_);
    const uint64_t IH = (uint64_t) s.idx_n_head, FW = (uint64_t) std::max<int64_t>(s.n_ff, s.n_ff_shexp);
    hand_w_ = g_hc_ * s.n_embd;
    if (!mapped(T * N * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * k::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) ||
        !mapped(T * (NH + 1) * 4, (void**) &h_pos_, (void**) &m_pos_) ||
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        (!first() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_in_, (void**) &m_in_)) ||
        (!last() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_hand_, (void**) &m_hand_))) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    const size_t xq = std::max({k::native_q8_1_bytes((int) std::max<uint64_t>({(uint64_t) hand_w_, has_mtp_ ? 2 * N : N,
                                                                               (uint64_t) ZV, QLR, FW, NH * VD}),
                                                     (int) T),
                                k::native_q8_1_rows_bytes((int) KVR, (int64_t) (NH * T)),
                                k::native_q8_1_rows_bytes((int) QK_NOPE, (int64_t) (NH * T))});
    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    const uint64_t UC = T * (uint64_t) C_kda, L4 = T * NH * (uint64_t) KVR;
    const uint64_t qbT_w = std::max<uint64_t>(NH * QK, has_mtp_ ? 2 * N : 0);
    if (!dev(&step_, T * k::kStepCount * 4) || !dev(&g_steps_, T * k::kStepCount * 4) || !dev(&x_, T * N * 4) ||
        !dev(&hn_, T * N * 4) || !dev(&mix_, T * N * 4) || !dev(&g_xq_, xq) ||
        (g_hc_ > 1 && (!dev(&g_hs_, T * (uint64_t) g_hc_ * N * 4) || !dev(&g_mixes_, T * kMix * 4) ||
                       !dev(&g_post_, T * (uint64_t) g_hc_ * 4) ||
                       !dev(&g_comb_, T * (uint64_t) (g_hc_ * g_hc_) * 4) || !dev(&g_y_, T * N * 4))) ||
        // KDA
        (has_kda &&
         (!dev(&g_q_, UC * 4) || !dev(&g_k_, UC * 4) || !dev(&g_v_, UC * 4) || !dev(&g_qc_, UC * 4) ||
          !dev(&g_kc_, UC * 4) || !dev(&g_vc_, UC * 4) || !dev(&g_fa_, T * (uint64_t) S * 4) || !dev(&g_f_, UC * 4) ||
          !dev(&g_gate_, UC * 4) || !dev(&g_beta_, T * NH * 4) || !dev(&g_ga_, T * (uint64_t) S * 4) ||
          !dev(&g_g2_, UC * 4) || !dev(&g_o_, UC * 4) || !dev(&g_oy_, UC * 4))) ||
        // GDN
        (has_gdn &&
         (!dev(&qkv_, T * (uint64_t) C_gdn * 4) || !dev(&hc_, T * (uint64_t) C_gdn * 4) ||
          !dev(&z_, T * (uint64_t) ZV * 4) || !dev(&beta_, T * (uint64_t) HV * 4) ||
          !dev(&gate_, T * (uint64_t) HV * 4) || !dev(&y_, T * (uint64_t) ZV * 4) || !dev(&counts_, (T + 1) * 4))) ||
        // MLA/DSA
        !dev(&g_qa_, T * QLR * 4) || !dev(&g_qr_, T * QLR * 4) || !dev(&g_qb_, T * NH * QK * 4) ||
        !dev(&g_qbT_, T * qbT_w * 4) || !dev(&g_absT_, L4 * 4) || !dev(&g_abs_, L4 * 4) ||
        !dev(&g_kv_, T * (uint64_t) KVR * 4) || !dev(&g_lat_, L4 * 4) || !dev(&g_latT_, L4 * 4) ||
        !dev(&g_voT_, T * NH * VD * 4) || !dev(&g_vo_, T * NH * VD * 4) ||
        (g_qk_rope_ > 0 && (!dev(&g_qpe_, T * NH * (uint64_t) g_qk_rope_ * 4) ||
                            !dev(&g_kpe_, T * (uint64_t) g_qk_rope_ * 4) ||
                            !dev(&g_kvraw_, T * (uint64_t) g_lat_w_ * 4))) ||
        (g_gated_attn_ && !dev(&g_agate_, T * NH * VD * 4)) ||
        (s.idx_top_k > 0 &&
         (!dev(&g_iq_, T * IH * (uint64_t) ID * 4) || !dev(&g_ik_, T * (uint64_t) ID * 4) ||
          (need_idx_cache && !dev(&g_ig_, T * (uint64_t) ID * 4)) || !dev(&g_iw_, T * IH * 4) ||
          !dev(&g_scores_, T * (uint64_t) g_max_blocks_ * 4) || !dev(&g_ids_, T * (uint64_t) g_cap_ * 4))) ||
        // the FFN
        !dev(&g_ffg_, T * FW * 4) || !dev(&g_ffu_, T * FW * 4) || !dev(&rlog_, T * E * 4) || !dev(&ids_, T * K * 4) ||
        !dev(&w_, T * K * 4) || !dev(&shared_, T * N * 4) || !dev(&moe_out_, T * N * 4) ||
        !dev(&logits_, T * (uint64_t) n_vocab_ * 4) || (has_mtp_ && !dev(&mtp_h_, T * N * 4))) {
        err = "plain model: no VRAM for the window's buffers";
        return false;
    }
    if (has_gdn) {
        std::vector<int32_t> counts((size_t) T + 1);
        for (size_t i = 0; i < counts.size(); ++i) counts[i] = (int32_t) i;
        if (!strata::gpu::copy(counts_, counts.data(), counts.size() * 4)) {
            err = "plain model: uploading GDN row counts failed";
            return false;
        }
    }
    xq_ = g_xq_;   // the head's q8_1 rows (head_logits / draft_logits)
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    setup_int2();   // before the expert tier takes what VRAM is left
    if (!open_experts(err)) return false;
    init_exec_slots();
    if (root_ == this)
        std::fprintf(stderr, "xestrata plain: %s, %lld %s and %lld MLA/DSA blocks, %lld cells; the prompt in chunks "
                             "of %lld%s\n", s.arch_name.c_str(), (long long) n_rec, has_kda ? "KDA" : "GDN",
                     (long long) (has_mtp_ ? n_dsa - 1 : n_dsa), (long long) cells, (long long) opt_.prompt_chunk,
                     model_mtp_ ? "; the MTP layer drafts" : "");
    return true;
}

bool PlainModel::reset_glm5(std::string& err) {
    bool ok = true;
    for (float* p : gdn_state_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, state_bytes_));
    for (float* p : gdn_conv_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, conv_bytes_));
    cur_ = -1;
    drafts_.clear();
    if (!ok) err = "plain model: resetting the state failed";
    return ok;
}

void PlainModel::gproj(const W& w, const float* x, float* y, int T, bool quantized, strata::gpu::Stream cs) {
    if (w.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const uint16_t*>(w.data), y, w.n_out, w.n_in, w.n_out, T, cs);
        return;
    }
    if (w.type == kF32) {
        k::f32_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out, T, cs);
        return;
    }
    if (!quantized) k::quantize_q8_1(x, g_xq_, w.n_in, T, k::Q81Rule::Decode, cs);
    k::native_mmvq(w.type, w.data, g_xq_, y, w.n_in, w.n_out, T, cs);
}

void PlainModel::gnorm(const GatedNormW& g, const float* plain_w, const float* x, float* out, int64_t dim,
                       int64_t in_stride, int T, float eps, float scale, bool add_to_out, strata::gpu::Stream cs) {
    if (g.gated()) {
        k::glm5_gated_rms_norm(x, g.w, g.gate_up, g.gate_down, out, dim, spec_.norm_gate_rank, in_stride, T, eps, scale,
                               add_to_out, cs);
        return;
    }
    if (in_stride > 0 && in_stride != dim)
        k::glm5_rms_norm_strided(x, plain_w, out, dim, in_stride, T, eps, cs);
    else
        k::native_qsa_rms_norm_weighted(x, plain_w, out, (int) dim, T, eps, cs);
    if (scale != 1.0f) k::scale_inplace(out, (int64_t) T * dim, scale, cs);
}

void PlainModel::record_gdn_hybrid(const GBlock& b, int T, strata::gpu::Stream cs) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, HK = s.ssm_n_group, HV = s.ssm_dt_rank, S = s.ssm_d_state, ZV = s.ssm_d_inner;
    const int64_t C = 2 * HK * S + ZV;
    const float eps = (float) s.rms_eps;
    float* state = gdn_state_[(size_t) b.idx];
    float* hist = gdn_conv_[(size_t) b.idx];
    gproj(b.gdn_qkv, hn_, qkv_, T, true, cs);
    gproj(b.gdn_z, hn_, z_, T, true, cs);
    const bool q8_out = is_q8_weight(b.o.type);
    const size_t q8_row = (size_t) (ZV / 32) * 36;
    const W& wa = b.gdn_alpha_f.type >= 0 ? b.gdn_alpha_f : b.gdn_alpha;
    const W& wb = b.gdn_alpha_f.type >= 0 ? b.gdn_beta_f : b.gdn_beta;
    const int n_snaps = std::min(T - 1, n_snap_);
    for (int t0 = 0; t0 < T; t0 += k::kVerifyMaxT) {
        const int n = std::min(T - t0, k::kVerifyMaxT);
        if (wa.type == kBF16)
            k::gdn_ab_multi(hn_ + (size_t) t0 * N, static_cast<const uint16_t*>(wa.data),
                            static_cast<const uint16_t*>(wb.data), b.dt, b.a, gate_ + (size_t) t0 * HV,
                            beta_ + (size_t) t0 * HV, (int) N, (int) HV, n, cs);
        else
            k::gdn_ab_multi(hn_ + (size_t) t0 * N, static_cast<const float*>(wa.data),
                            static_cast<const float*>(wb.data), b.dt, b.a, gate_ + (size_t) t0 * HV,
                            beta_ + (size_t) t0 * HV, (int) N, (int) HV, n, cs);
        k::GdnRowCopies conv_snaps, st_snaps;
        if (t0 == 0 && n_snaps > 0) {
            conv_snaps.n = st_snaps.n = std::min(n_snaps, n);
            for (int i = 0; i < conv_snaps.n; ++i) {
                conv_snaps.p[i] = conv_snap_[(size_t) b.idx][(size_t) i];
                st_snaps.p[i] = gdn_snap_[(size_t) b.idx][(size_t) i];
            }
        }
        const float* q = qkv_ + (size_t) t0 * C;
        k::gdn_conv_l2_multi(hist, q, b.gdn_conv, hc_ + (size_t) t0 * C, (int) C, (int) (2 * HK), eps, n, cs, 0, n == 1,
                             &conv_snaps);
        if (n > 1) k::gdn_conv_commit(hist, q, (int) C, counts_ + n, cs);
        k::gdn_step_norm_multi(state, hc_ + (size_t) t0 * C, (int) C, gate_ + (size_t) t0 * HV, beta_ + (size_t) t0 * HV,
                               z_ + (size_t) t0 * ZV, b.o_norm, eps, y_ + (size_t) t0 * ZV, (int) HK, (int) HV, n,
                               counts_ + n, cs, 0, q8_out ? (void*) (g_xq_ + (size_t) t0 * q8_row) : nullptr, &st_snaps);
    }
    gproj(b.o, y_, mix_, T, q8_out, cs);
}

bool PlainModel::record_gblock(const GBlock& b, int64_t l, int T, uint32_t& ring, std::vector<strata::gpu::Graph*>& segs,
                               strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, S = s.kda_head_dim, C = H * S;
    const float eps = (float) s.rms_eps, hc_eps = (float) s.hc_eps;
    const int iters = (int) s.hc_sinkhorn_iters;
    const float gscale = g_pre_post_ ? 2.0f : 1.0f;
    // pre-block read: mHC 4-stream read (GLM-5) or single-stream GatedNorm/RMSNorm (GigaChat 4)
    auto read_norm = [&](const W& fn, const float* scale, const float* base, const GatedNormW& g, const float* norm) {
        if (g_hc_ > 1) {
            gproj(fn, g_hs_, g_mixes_, T, false, cs);
            k::glm5_hc_pre(g_hs_, g_mixes_, scale, base, eps, hc_eps, iters, g_y_, g_post_, g_comb_, N, T, cs);
            k::native_qsa_rms_norm_weighted_q8_1(g_y_, norm, hn_, g_xq_, (int) N, T, eps, cs);
        } else {
            gnorm(g, norm, x_, hn_, N, 0, T, eps, gscale, false, cs);
            k::quantize_q8_1(hn_, g_xq_, (int) N, T, k::Q81Rule::Decode, cs);
        }
    };

    // ---- the mixer
    read_norm(b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, b.attn_norm_g, b.attn_norm);
    if (b.kda) {
        float* state = gdn_state_[(size_t) b.idx];
        float* conv = gdn_conv_[(size_t) b.idx];
        const int64_t hist = C * (s.ssm_d_conv - 1);
        const std::pair<const W*, float*> from_row[] = {{&b.q, g_q_},   {&b.k, g_k_},   {&b.v, g_v_},
                                                        {&b.f_a, g_fa_}, {&b.g_a, g_ga_}, {&b.beta, g_beta_}};
        for (const auto& [w, y] : from_row) gproj(*w, hn_, y, T, true, cs);
        gproj(b.f_b, g_fa_, g_f_, T, false, cs);
        gproj(b.g_b, g_ga_, g_g2_, T, false, cs);
        const int n_snaps = std::min(T - 1, n_snap_);
        if (n_snaps <= 0) {
            k::glm5_kda_conv(g_q_, conv, b.conv_q, g_qc_, C, T, true, cs);
            k::glm5_kda_conv(g_k_, conv + hist, b.conv_k, g_kc_, C, T, true, cs);
            k::glm5_kda_conv(g_v_, conv + 2 * hist, b.conv_v, g_vc_, C, T, true, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                const size_t r = (size_t) t * (size_t) C;
                k::glm5_kda_conv(g_q_ + r, conv, b.conv_q, g_qc_ + r, C, 1, true, cs);
                k::glm5_kda_conv(g_k_ + r, conv + hist, b.conv_k, g_kc_ + r, C, 1, true, cs);
                k::glm5_kda_conv(g_v_ + r, conv + 2 * hist, b.conv_v, g_vc_ + r, C, 1, true, cs);
                if (t < n_snaps)
                    k::copy_from_mapped(conv_snap_[(size_t) b.idx][(size_t) t], conv, (int64_t) (conv_bytes_ / 4), cs);
            }
        }
        float* snaps[k::kGlm5MaxSnaps] = {};
        for (int t = 0; t < n_snaps; ++t) snaps[t] = gdn_snap_[(size_t) b.idx][(size_t) t];
        k::glm5_l2_heads(g_qc_, H, kL2Eps, T, cs);
        k::glm5_l2_heads(g_kc_, H, kL2Eps, T, cs);
        k::glm5_kda_gate(g_f_, b.dt, b.a, (float) s.kda_gate_lower_bound, g_gate_, H, S, T, cs);
        k::native_gdn_beta_gate(g_beta_, H * T, cs);
        k::glm5_kda_scan(state, g_qc_, g_kc_, g_vc_, g_gate_, g_beta_, g_o_, H, T, cs, snaps,
                         std::max(n_snaps, 0));
        k::glm5_kda_out(g_o_, g_g2_, b.o_norm, eps, g_oy_, H, T, cs);
        gproj(b.o, g_oy_, mix_, T, false, cs);
    } else if (b.gdn) {
        record_gdn_hybrid(b, T, cs);
    } else {
        record_dsa(b, T, cs);
    }
    if (k::cvec().covers_block_out(l, 0)) k::cvec_apply_block_out(mix_, l, T, N, cs, 0);
    if (g_hc_ > 1) {
        k::glm5_hc_post(mix_, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
    } else if (g_pre_post_) {
        gnorm(b.attn_post_g, b.attn_post_g.w, mix_, x_, N, 0, T, eps, 2.0f, true, cs);
    } else {
        k::add_inplace(x_, mix_, (int64_t) T * N, cs);
    }

    // ---- the FFN
    read_norm(b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base, b.ffn_norm_g, b.ffn_norm);
    auto swiglu = [&](float* out) {
        const int FW = b.ffn_gate.n_out;
        if (is_q8_weight(b.ffn_gate.type) && b.ffn_gate.type == b.ffn_up.type &&
            k::native_mmvq_pair(b.ffn_gate.type, b.ffn_gate.data, b.ffn_up.data, g_xq_, g_ffg_, g_ffu_, (int) N, FW, T,
                                cs)) {
        } else {
            gproj(b.ffn_gate, hn_, g_ffg_, T, true, cs);
            gproj(b.ffn_up, hn_, g_ffu_, T, true, cs);
        }
        k::glm5_swiglu_clamp(g_ffg_, g_ffu_, g_ffg_, (int64_t) T * FW, b.clamp, cs);
        gproj(b.ffn_down, g_ffg_, out, T, false, cs);
    };
    float* ffn_out = mix_;
    if (l < s.n_dense_lead) {
        swiglu(mix_);
    } else {
        if (!record_moe(b, s.moe_index(l), T, ring, segs, cs, err)) return false;
        ffn_out = moe_out_;
    }
    if (k::cvec().covers_block_out(l, 1)) k::cvec_apply_block_out(ffn_out, l, T, N, cs, 1);
    if (g_hc_ > 1) {
        k::glm5_hc_post(ffn_out, g_hs_, g_post_, g_comb_, g_hs_, N, T, cs);
        tap_rows(l, g_hs_, kHC, T, 0, true, cs);   // DFlash2's taps: the mean of the four streams
    } else if (g_pre_post_) {
        gnorm(b.ffn_post_g, b.ffn_post_g.w, ffn_out, x_, N, 0, T, eps, 2.0f, true, cs);
        if (k::cvec().covers(l)) k::cvec_apply(x_, l, T, N, nullptr, 0, nullptr, 0, false, cs);
        tap_rows(l, x_, 1, T, 0, true, cs);
    } else {
        k::add_inplace(x_, ffn_out, (int64_t) T * N, cs);
        if (k::cvec().covers(l)) k::cvec_apply(x_, l, T, N, nullptr, 0, nullptr, 0, false, cs);
        tap_rows(l, x_, 1, T, 0, true, cs);
    }
    return true;
}

void PlainModel::record_dsa(const GBlock& b, int T, strata::gpu::Stream cs, bool tail_only) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, QLR = s.q_lora_rank, KVR = s.kv_lora_rank, QK = s.key_length_mla,
                  VD = s.value_length_mla, IH = s.idx_n_head, ID = s.idx_key_length;
    const int64_t QK_NOPE = QK - g_qk_rope_;
    const float eps = (float) s.rms_eps;
    const int64_t d = b.idx;
    const float gscale = g_pre_post_ ? 2.0f : 1.0f;
    const float scale_q = gscale * (g_mla_scale_ ? std::sqrt((float) N / (float) QLR) : 1.0f);
    const float scale_kv = gscale * (g_mla_scale_ ? std::sqrt((float) N / (float) KVR) : 1.0f);
    const bool cut = tail_only && T > 1;
    const int qT = cut ? 1 : T;
    const float* hn_q = cut ? (hn_ + (size_t) (T - 1) * N) : hn_;
    const int32_t* steps_q = cut ? (g_steps_ + (size_t) (T - 1) * k::kStepCount) : g_steps_;
    float* mix_q = cut ? (mix_ + (size_t) (T - 1) * N) : mix_;

    // 1. KV & indexer key cache updates for all T rows (hn_ already quantized in g_xq_).
    float* kv_in = g_qk_rope_ > 0 ? g_kvraw_ : g_absT_;
    gproj(b.kv_a, hn_, kv_in, T, true, cs);
    gnorm(b.kv_a_norm_g, b.kv_a_norm, kv_in, g_kv_, KVR, g_qk_rope_ > 0 ? g_lat_w_ : 0, T, eps, scale_kv, false, cs);
    if (g_qk_rope_ > 0) {
        k::glm5_mla_rope_k_pe(g_kvraw_, g_steps_, T, KVR, g_qk_rope_, rope_full_, g_kpe_, cs);
        k::glm5_latent_store(g_kv_, g_steps_, T, KVR, g_latent_[(size_t) d], cs, g_kpe_, g_qk_rope_);
    } else {
        k::glm5_latent_store(g_kv_, g_steps_, T, KVR, g_latent_[(size_t) d], cs);
    }
    if (b.indexed) {
        gproj(b.idx_k, hn_, g_ik_, T, true, cs);
        if (s.idx_kpool > 1) {
            gproj(b.idx_gate, hn_, g_ig_, T, true, cs);
            k::glm5_idx_append(g_ik_, g_ig_, b.idx_k_norm, b.idx_k_norm_b,
                               s.norm_eps > 0 ? (float) s.norm_eps : 1e-6f, g_steps_, T, g_idx_cache_[(size_t) d], cs);
            k::glm5_idx_pool(g_idx_cache_[(size_t) d], b.idx_ape, (int) s.idx_kpool, g_steps_, T, g_pooled_[(size_t) d],
                             cs);
        } else {
            k::glm5_idx_append_rms_rope(g_ik_, b.idx_k_norm, 1e-6f, g_steps_, T, g_qk_rope_, rope_full_,
                                        g_pooled_[(size_t) d], cs);
        }
    }

    // 2. Query projections, indexer scoring/selection, MLA attention, and O projection (row T - 1 only when tail_only).
    if (cut) k::quantize_q8_1(hn_q, g_xq_, (int) N, 1, k::Q81Rule::Decode, cs);
    gproj(b.q_a, hn_q, g_qa_, qT, true, cs);
    if (g_gated_attn_) gproj(b.attn_gate, hn_q, g_agate_, qT, true, cs);
    if (b.indexed) {
        gproj(b.idx_proj_w, hn_q, g_iw_, qT, true, cs);
        k::scale_inplace(g_iw_, (int64_t) qT * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
    }
    if (b.q_a_norm_g.gated() || scale_q != 1.0f) {
        gnorm(b.q_a_norm_g, b.q_a_norm, g_qa_, g_qr_, QLR, 0, qT, eps, scale_q, false, cs);
        if (is_q8_weight(b.q_b.type) || (b.indexed && is_q8_weight(b.idx_q_b.type)))
            k::quantize_q8_1(g_qr_, g_xq_, (int) QLR, qT, k::Q81Rule::Decode, cs);
    } else {
        k::native_qsa_rms_norm_weighted_q8_1(g_qa_, b.q_a_norm, g_qr_, g_xq_, (int) QLR, qT, eps, cs);
    }
    gproj(b.q_b, g_qr_, g_qb_, qT, true, cs);
    if (b.indexed) {
        gproj(b.idx_q_b, g_qr_, g_iq_, qT, true, cs);
        if (s.idx_kpool <= 1 && g_qk_rope_ > 0)
            k::glm5_idx_rope_q(g_iq_, steps_q, qT, IH, ID, g_qk_rope_, rope_full_, cs);
        k::glm5_idx_scores(g_pooled_[(size_t) d], g_iq_, g_iw_, (int) IH, steps_q, qT, g_max_blocks_, g_scores_, cs);
        k::QsaShapes qs;
        qs.idx_block = s.idx_kpool;
        qs.idx_top_k = s.idx_top_k;
        k::qsa_block_topk(g_scores_, steps_q, qT, g_max_blocks_, g_cap_, qs, g_ids_, cs);
    }
    if (g_qk_rope_ > 0) {
        k::glm5_mla_split_rope_q(g_qb_, steps_q, qT, H, QK_NOPE, g_qk_rope_, rope_full_, g_qbT_, g_qpe_, cs);
    } else {
        k::glm5_transpose_abd(g_qb_, g_qbT_, qT, H, QK, cs);
    }
    const size_t kb = head_bytes(b.k_b.type, (int) QK_NOPE, (int) KVR);
    const size_t vb = head_bytes(b.v_b.type, (int) KVR, (int) VD);
    if (b.k_b.type == kBF16) {
        for (int64_t h = 0; h < H; ++h)
            k::bf16_gemv_fp32_mmvf_multi(g_qbT_ + h * qT * QK_NOPE, QK_NOPE,
                                         reinterpret_cast<const uint16_t*>((const uint8_t*) b.k_b.data + h * kb),
                                         g_absT_ + h * qT * KVR, KVR, QK_NOPE, KVR, qT, cs);
    } else if (b.k_b.type == kF32) {
        for (int64_t h = 0; h < H; ++h)
            k::f32_gemv_fp32_mmvf_multi(g_qbT_ + h * qT * QK_NOPE, QK_NOPE,
                                        reinterpret_cast<const float*>((const uint8_t*) b.k_b.data + h * kb),
                                        g_absT_ + h * qT * KVR, KVR, QK_NOPE, KVR, qT, cs);
    } else {
        k::quantize_q8_1(g_qbT_, g_xq_, (int) QK_NOPE, H * qT, k::Q81Rule::Decode, cs);
        for (int64_t h = 0; h < H; ++h)
            k::native_mmvq(b.k_b.type, (const uint8_t*) b.k_b.data + h * kb,
                           g_xq_ + k::native_q8_1_rows_bytes((int) QK_NOPE, h * qT), g_absT_ + h * qT * KVR,
                           (int) QK_NOPE, (int) KVR, qT, cs);
    }
    k::glm5_transpose_abd(g_absT_, g_abs_, H, qT, KVR, cs);
    const int32_t* sel_ids = b.indexed ? g_ids_ : nullptr;
    const int tail = (b.indexed && s.idx_kpool_select_tail && s.idx_kpool > 1) ? (int) s.idx_kpool : 0;
    if (g_lat_gather_ != nullptr) {   // --kv-ram: each token's cells from RAM once, the attention over them
        k::glm5_latent_gather(g_latent_[(size_t) d], sel_ids, g_cap_, steps_q, qT, tail, g_gather_stride_,
                              g_lat_gather_, cs, (int) g_qk_rope_);
        k::glm5_mla_attn(g_abs_, g_lat_gather_, sel_ids, g_cap_, steps_q, (int) H, g_kq_scale_, qT, g_lat_, cs, tail,
                         g_gather_stride_, g_qpe_, (int) g_qk_rope_);
    } else {
        k::glm5_mla_attn(g_abs_, g_latent_[(size_t) d], sel_ids, g_cap_, steps_q, (int) H, g_kq_scale_, qT, g_lat_, cs,
                         tail, 0, g_qpe_, (int) g_qk_rope_);
    }
    k::glm5_transpose_abd(g_lat_, g_latT_, qT, H, KVR, cs);
    if (b.v_b.type == kBF16) {
        for (int64_t h = 0; h < H; ++h)
            k::bf16_gemv_fp32_mmvf_multi(g_latT_ + h * qT * KVR, KVR,
                                         reinterpret_cast<const uint16_t*>((const uint8_t*) b.v_b.data + h * vb),
                                         g_voT_ + h * qT * VD, VD, KVR, VD, qT, cs);
    } else if (b.v_b.type == kF32) {
        for (int64_t h = 0; h < H; ++h)
            k::f32_gemv_fp32_mmvf_multi(g_latT_ + h * qT * KVR, KVR,
                                        reinterpret_cast<const float*>((const uint8_t*) b.v_b.data + h * vb),
                                        g_voT_ + h * qT * VD, VD, KVR, VD, qT, cs);
    } else {
        k::quantize_q8_1(g_latT_, g_xq_, (int) KVR, H * qT, k::Q81Rule::Decode, cs);
        for (int64_t h = 0; h < H; ++h)
            k::native_mmvq(b.v_b.type, (const uint8_t*) b.v_b.data + h * vb,
                           g_xq_ + k::native_q8_1_rows_bytes((int) KVR, h * qT), g_voT_ + h * qT * VD, (int) KVR,
                           (int) VD, qT, cs);
    }
    k::glm5_transpose_abd(g_voT_, g_vo_, H, qT, VD, cs);
    if (g_gated_attn_) k::glm5_sigmoid_gate_mul(g_vo_, g_agate_, g_vo_, (int64_t) qT * H * VD, 1.0f, false, cs);
    gproj(b.o, g_vo_, mix_q, qT, false, cs);
}

bool PlainModel::record_moe(const GBlock& b, int64_t ml, int T, uint32_t& ring, std::vector<strata::gpu::Graph*>& segs,
                            strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, E = s.n_expert, K = moe_k();
    k::f32_gemv_fp32_mmvf_multi(hn_, N, b.router, rlog_, E, N, E, T, cs);
    const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
    k::glm5_router_sigmoid(rlog_, b.router_b, T, (int) E, (int) K, s.expert_weights_norm, scale, ids_, w_, cs);
    moe_ring(ml, T, ring, nullptr, cs);
    {   // the shared expert while the host serves: gate / up from hn_'s q8_1, the clamp, down
        const int FW = b.ffn_gate.n_out;
        if (is_q8_weight(b.ffn_gate.type) && b.ffn_gate.type == b.ffn_up.type &&
            k::native_mmvq_pair(b.ffn_gate.type, b.ffn_gate.data, b.ffn_up.data, g_xq_, g_ffg_, g_ffu_, (int) N, FW, T,
                                cs)) {
        } else {
            gproj(b.ffn_gate, hn_, g_ffg_, T, true, cs);
            gproj(b.ffn_up, hn_, g_ffu_, T, true, cs);
        }
        k::glm5_swiglu_clamp(g_ffg_, g_ffu_, g_ffg_, (int64_t) T * FW, b.clamp, cs);
        gproj(b.ffn_down, g_ffg_, shared_, T, false, cs);
    }
    if (!moe_experts(ml, T, ring, segs, cs, err)) return false;
    win_.combine(0, 0, T, w_, shared_, moe_out_, nullptr, cs, res_rec_);
    return true;
}

bool PlainModel::record_mtp_glm5(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd;
    const float eps = (float) s.rms_eps;
    const float gscale = g_pre_post_ ? 2.0f : 1.0f;
    const GBlock& b = gmtp_;
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    k::glm5_idx_steps(step_, T, s.idx_kpool > 0 ? (int) s.idx_kpool : 1,
                      s.idx_top_k > 0 ? (int) s.idx_top_k : (int) opt_.max_cells, g_steps_, cs);
    // llama.cpp's graph_mtp: x = eh_proj([norm(e) | norm(h)]), then the single-stream MLA/DSA block + FFN + head norm
    gnorm(mtp_enorm_g_, mtp_enorm_, x_, hn_, N, 0, T, eps, gscale, false, cs);
    gnorm(mtp_hnorm_g_, mtp_hnorm_, mtp_h_, mix_, N, 0, T, eps, gscale, false, cs);
    k::concat_rows(g_qbT_, hn_, mix_, N, T, cs);
    gproj(mtp_eh_, g_qbT_, x_, T, false, cs);
    if (b.attn_norm_g.gated()) {
        gnorm(b.attn_norm_g, b.attn_norm, x_, hn_, N, 0, T, eps, gscale, false, cs);
        k::quantize_q8_1(hn_, g_xq_, (int) N, T, k::Q81Rule::Decode, cs);
    } else {
        k::native_qsa_rms_norm_weighted_q8_1(x_, b.attn_norm, hn_, g_xq_, (int) N, T, eps, cs);
    }
    const bool tail_cut = mtp_tail_only_ok(T);
    record_dsa(b, T, cs, tail_cut);
    const int fT = tail_cut ? 1 : T;
    float* x_f = tail_cut ? (x_ + (size_t) (T - 1) * N) : x_;
    float* mix_f = tail_cut ? (mix_ + (size_t) (T - 1) * N) : mix_;
    if (g_pre_post_) gnorm(b.attn_post_g, b.attn_post_g.w, mix_f, x_f, N, 0, fT, eps, 2.0f, true, cs);
    else k::add_inplace(x_f, mix_f, (int64_t) fT * N, cs);
    if (b.ffn_norm_g.gated()) {
        gnorm(b.ffn_norm_g, b.ffn_norm, x_f, hn_, N, 0, fT, eps, gscale, false, cs);
        k::quantize_q8_1(hn_, g_xq_, (int) N, fT, k::Q81Rule::Decode, cs);
    } else {
        k::native_qsa_rms_norm_weighted_q8_1(x_f, b.ffn_norm, hn_, g_xq_, (int) N, fT, eps, cs);
    }
    const float* ffn_out = mix_f;
    if (mtp_dense_) {
        const int FW = b.ffn_gate.n_out;
        if (is_q8_weight(b.ffn_gate.type) && b.ffn_gate.type == b.ffn_up.type &&
            k::native_mmvq_pair(b.ffn_gate.type, b.ffn_gate.data, b.ffn_up.data, g_xq_, g_ffg_, g_ffu_, (int) N, FW, fT,
                                cs)) {
        } else {
            gproj(b.ffn_gate, hn_, g_ffg_, fT, true, cs);
            gproj(b.ffn_up, hn_, g_ffu_, fT, true, cs);
        }
        k::glm5_swiglu_clamp(g_ffg_, g_ffu_, g_ffg_, (int64_t) fT * FW, b.clamp, cs);
        gproj(b.ffn_down, g_ffg_, mix_f, fT, false, cs);
    } else {
        uint32_t ring = 0;
        if (!record_moe(b, n_moe_ - 1, fT, ring, msegs_[(size_t) T], cs, err)) return false;
        ffn_out = moe_out_;
    }
    if (g_pre_post_) gnorm(b.ffn_post_g, b.ffn_post_g.w, ffn_out, x_f, N, 0, fT, eps, 2.0f, true, cs);
    else k::add_inplace(x_f, ffn_out, (int64_t) fT * N, cs);
    // the last row only: its norm is the next step's trunk row, and its logits pick the draft
    gnorm(mtp_head_norm_g_, mtp_head_norm_, x_ + (size_t) (T - 1) * N, hn_, N, 0, 1, eps, gscale, false, cs);
    k::copy_from_mapped(mtp_h_, hn_, N, cs);
    draft_logits(step_ + (size_t) (T - 1) * k::kStepCount + k::kStepPos, cs);
    return true;
}

bool PlainModel::record_window_glm5(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd;
    const float eps = (float) s.rms_eps;
    const float gscale = g_pre_post_ ? 2.0f : 1.0f;
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    // the selection's step records, shared by every MLA/DSA block of the window
    k::glm5_idx_steps(step_, T, s.idx_kpool > 0 ? (int) s.idx_kpool : 1,
                      s.idx_top_k > 0 ? (int) s.idx_top_k : (int) opt_.max_cells, g_steps_, cs);
    if (g_hc_ > 1) {
        if (first()) {   // the four streams from the embeddings, or as the stage before left them
            k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
            k::glm5_hc_init(x_, g_hs_, N, T, cs);
        } else {
            k::copy_from_mapped(g_hs_, m_in_, (int64_t) T * kHC * N, cs);
        }
    } else {
        k::copy_from_mapped(x_, first() ? m_emb_ : m_in_, (int64_t) T * N, cs);
    }
    uint32_t ring = 0;
    for (int64_t l = lb_; l < le_; ++l)
        if (!record_gblock(gblocks_[(size_t) l], l, T, ring, segs_[(size_t) T], cs, err)) return false;
    if (!last()) {
        k::copy_from_mapped(m_hand_, g_hc_ > 1 ? g_hs_ : x_, (int64_t) T * hand_w_, cs);
        return true;
    }
    if (g_hc_ > 1) k::glm5_hc_mean(g_hs_, x_, N, T, cs);
    gnorm(out_norm_g_, out_norm_, x_, hn_, N, 0, T, eps, gscale, false, cs);
    head_logits(hn_, T, cs);   // the tokens are picked after the graph (forward), with the run's sampler
    return true;
}

}  // namespace strata::core
