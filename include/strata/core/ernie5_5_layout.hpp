// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/core/ernie5_5_layout.hpp - ERNIE 5.5 Flash Preview's checkpoint as the engine reads it: each layer's
// kind from config.json's compress_ratios, and every tensor a layer (and the model around them) needs, with its file
// name, dtype and shape.  The loader takes its names from here; ernie5_5_layout_check holds it against the checkpoint.
//
// The names are the file's (vLLM-ERNIE's ernie5_5_mapper maps them to its modules; the data folder's ERNIE-IMPL2
// ARITH-2.md says what each does).  A block-quantized FP8 weight `X` comes with `X_scale_inv` F32 [ceil(n/128),
// ceil(k/128)] (`linear_o_group_proj` has no ".weight"); a routed expert's `w1`/`w2`/`w3` are MXFP4 (I8 [n, k/2] and
// `weight_scale_inv` F8_E8M0 [n, k/32]).  The DSpark draft (`model.mtp.*`) is not read (the plan's policy 7).
#pragma once

#include <cctype>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace strata::core::ernie5_5 {

/// Extracts a top-level (depth 1) JSON value for `key` from `j`.
inline bool json_top_value(const std::string& j, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    for (size_t p = 0; (p = j.find(needle, p)) != std::string::npos; p += needle.size()) {
        int depth = 0;
        bool in = false;
        for (size_t i = 0; i < p; ++i) {
            if (j[i] == '"' && (i == 0 || j[i - 1] != '\\')) in = !in;
            if (!in) depth += (j[i] == '{') - (j[i] == '}');
        }
        if (depth != 1) continue;
        size_t b = j.find(':', p + needle.size());
        if (b == std::string::npos) return false;
        ++b;
        while (b < j.size() && std::isspace(static_cast<unsigned char>(j[b]))) ++b;
        size_t e = b;
        if (b < j.size() && j[b] == '"') {
            for (e = b + 1; e < j.size() && (j[e] != '"' || j[e - 1] == '\\'); ++e) {}
            out = j.substr(b + 1, e - b - 1);
            return true;
        }
        int d = 0;
        for (; e < j.size(); ++e) {
            if (j[e] == '[' || j[e] == '{') ++d;
            else if (j[e] == ']' || j[e] == '}') {
                if (d == 0) break;
                --d;
            } else if (d == 0 && j[e] == ',') break;
        }
        out = j.substr(b, e - b);
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
        return true;
    }
    return false;
}

/// Whether `dir` is an ERNIE 5.5 Flash Preview checkpoint folder (config.json's model_type `ernie5_5_moe`).
inline bool is_ernie5_5_dir(const std::string& dir) {
    if (dir.empty()) return false;
    std::ifstream f(dir + "/config.json", std::ios::binary);
    if (!f) return false;
    const std::string cfg((std::istreambuf_iterator<char>(f)), {});
    std::string type;
    return json_top_value(cfg, "model_type", type) && type == "ernie5_5_moe";
}

/// The shapes the layout is written for (config.json of baidu/ERNIE-5.5-Flash-Preview, ace1100d).
struct Dims {
    int64_t hidden = 4096, vocab = 201216, layers = 43, hc = 4;
    // HCA
    int64_t heads = 64, head_dim = 512, q_lora = 1024, o_groups = 8, o_lora = 1024, ratio = 128;
    // DSA (MLA)
    int64_t mla_heads = 64, mla_q_lora = 1024, kv_lora = 512, nope = 192, rope = 64, v_head = 256;
    int64_t idx_heads = 64, idx_dim = 128;
    // FFN
    int64_t dense_ffn = 14336, experts = 512, expert_ffn = 2048, latent = 2048, shared_ffn = 2048;
};

enum class Attn : uint8_t { hca, dsa };

/// A layer's attention from its compress_ratios entry: a positive ratio is HCA (compressed attention), zero or
/// below (-2 in the file) MLA with the DSA indexer (vLLM-ERNIE's Ernie5_5Config.is_dsa_layer).
inline Attn attn_kind(int compress_ratio) { return compress_ratio > 0 ? Attn::hca : Attn::dsa; }

enum class DType : uint8_t { bf16, f32, fp8, mxfp4 };

struct Tensor {
    std::string name;
    DType type;
    std::vector<int64_t> shape;   ///< the logical [out, in] (an MXFP4 weight's values, not its bytes)
};

/// Every tensor of layer `l` but the routed experts' (`expert_tensors`).
inline std::vector<Tensor> layer_tensors(int64_t l, Attn kind, const Dims& d = {}) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    const std::string a = p + "self_attn.", c = a + "core_attention.", m = p + "block_sparse_moe.";
    const int64_t H = d.hidden, mix = (2 + d.hc) * d.hc;
    std::vector<Tensor> t = {
        {p + "input_layernorm.weight", DType::bf16, {H}},
        {p + "post_attention_layernorm.weight", DType::bf16, {H}},
        {a + "vha_postmix_U", DType::bf16, {d.heads, 16}},
        {a + "vha_postmix_V", DType::bf16, {d.heads, 16}},
    };
    for (const char* hc : {"self_attention_hyper_connection.", "mlp_hyper_connection."}) {
        t.push_back({p + hc + "mapping_proj.weight", DType::f32, {d.hc * H, mix}});   // [in, out]
        t.push_back({p + hc + "bias", DType::f32, {mix}});
        for (const char* al : {"alpha_pre", "alpha_post", "alpha_res"}) t.push_back({p + hc + al, DType::f32, {1}});
    }
    if (kind == Attn::hca) {
        const int64_t qd = d.heads * d.head_dim;
        t.insert(t.end(), {
            {a + "linear_q_down_proj.weight", DType::fp8, {d.q_lora, H}},
            {a + "q_layernorm.weight", DType::bf16, {d.q_lora}},
            {a + "linear_q_up_proj.weight", DType::fp8, {qd, d.q_lora}},
            {a + "linear_kv_proj.weight", DType::fp8, {d.head_dim, H}},
            {a + "kv_layernorm.weight", DType::bf16, {d.head_dim}},
            {a + "gate_proj.weight", DType::fp8, {d.o_groups * d.o_lora, d.q_lora}},
            {a + "linear_o_group_proj", DType::fp8, {d.o_groups * d.o_lora, qd / d.o_groups}},
            {a + "o_proj.weight", DType::fp8, {H, d.o_groups * d.o_lora}},
            {c + "attn_sink", DType::f32, {d.heads}},
            {c + "compressor.ape", DType::f32, {d.ratio, d.head_dim}},
            {c + "compressor.linear_wkv.weight", DType::bf16, {d.head_dim, H}},
            {c + "compressor.linear_wgate.weight", DType::bf16, {d.head_dim, H}},
            {c + "compressor.norm.weight", DType::bf16, {d.head_dim}},
        });
    } else {
        const int64_t mh = d.mla_heads;
        t.insert(t.end(), {
            {a + "q_a_proj.weight", DType::fp8, {d.mla_q_lora, H}},
            {a + "q_a_layernorm.weight", DType::bf16, {d.mla_q_lora}},
            {a + "q_b_proj.weight", DType::fp8, {mh * (d.nope + d.rope), d.mla_q_lora}},
            {a + "kv_a_proj_with_mqa.weight", DType::fp8, {d.kv_lora + d.rope, H}},
            {a + "kv_a_layernorm.weight", DType::bf16, {d.kv_lora}},
            {a + "kv_b_proj.weight", DType::fp8, {mh * (d.nope + d.v_head), d.kv_lora}},
            {a + "gate_proj.weight", DType::fp8, {mh * d.v_head, d.mla_q_lora}},
            {a + "o_proj.weight", DType::fp8, {H, mh * d.v_head}},
            {c + "softmax_offset", DType::bf16, {mh}},
            {c + "indexer.wq_b.weight", DType::fp8, {d.idx_heads * d.idx_dim, d.mla_q_lora}},
            {c + "indexer.wk.weight", DType::bf16, {d.idx_dim, H}},
            {c + "indexer.weights_proj.weight", DType::bf16, {d.idx_heads, H}},
            {c + "indexer.k_norm.weight", DType::bf16, {d.idx_dim}},
            {c + "indexer.k_norm.bias", DType::bf16, {d.idx_dim}},
        });
    }
    if (l == 0) {   // first_k_dense_replace 1: a dense FFN
        t.insert(t.end(), {
            {p + "mlp.gate_proj.weight", DType::fp8, {d.dense_ffn, H}},
            {p + "mlp.up_proj.weight", DType::fp8, {d.dense_ffn, H}},
            {p + "mlp.down_proj.weight", DType::fp8, {H, d.dense_ffn}},
        });
    } else {
        t.insert(t.end(), {
            {m + "gate.weight", DType::bf16, {d.experts, H}},
            {m + "gate.weight_1", DType::bf16, {d.experts, H}},
            {m + "gate.routed_scaling_factor_param", DType::f32, {d.experts}},
            {m + "e_score_correction_bias", DType::f32, {d.experts}},
            {m + "fc1_latent_proj.weight", DType::fp8, {d.latent, H}},
            {m + "fc2_latent_proj.weight", DType::fp8, {H, d.latent}},
            {m + "latent_norm.weight", DType::bf16, {d.latent}},
            {m + "shared_experts.w1.weight", DType::fp8, {d.shared_ffn, H}},
            {m + "shared_experts.w3.weight", DType::fp8, {d.shared_ffn, H}},
            {m + "shared_experts.w2.weight", DType::fp8, {H, d.shared_ffn}},
        });
    }
    return t;
}

/// Routed expert `e` of layer `l`: w1 (gate) and w3 (up) [expert_ffn, latent], w2 (down) [latent, expert_ffn].
inline std::vector<Tensor> expert_tensors(int64_t l, int64_t e, const Dims& d = {}) {
    const std::string p = "model.layers." + std::to_string(l) + ".block_sparse_moe.experts." + std::to_string(e) + ".";
    return {{p + "w1.weight", DType::mxfp4, {d.expert_ffn, d.latent}},
            {p + "w3.weight", DType::mxfp4, {d.expert_ffn, d.latent}},
            {p + "w2.weight", DType::mxfp4, {d.latent, d.expert_ffn}}};
}

/// The tensors outside the layers.
inline std::vector<Tensor> model_tensors(const Dims& d = {}) {
    return {{"model.embed_tokens.weight", DType::bf16, {d.vocab, d.hidden}},
            {"lm_head.weight", DType::bf16, {d.vocab, d.hidden}},
            {"model.norm.weight", DType::bf16, {d.hidden}},
            {"model.mhc_contract.hc_head_fn", DType::f32, {d.hc * d.hidden, d.hc}},   // [in, out]
            {"model.mhc_contract.hc_head_base", DType::f32, {d.hc}},
            {"model.mhc_contract.hc_head_scale", DType::f32, {1}},
            {"model.lm_head.multimax_ranges", DType::bf16, {4}},
            {"model.lm_head.multimax_ts", DType::bf16, {4}}};
}

}  // namespace strata::core::ernie5_5
