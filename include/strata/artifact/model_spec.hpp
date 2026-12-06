// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// include/strata/artifact/model_spec.hpp - a model's shape, read from its GGUF metadata.
//
// The engine was built for one model, and `ModelGeometry` (core/layout.hpp) holds that model's numbers as
// defaults.  This reads the shape of every architecture XeStrata is being taught, by the key names llama.cpp
// writes (`src/llama-arch.cpp` at de7fa0a3), so that a second model is a second set of read values and not a
// second set of constants:
//
//   qwen4exp   Qwen3.8-Flash-Next and its fine-tunes (the engine's model)
//   qwen35moe  Qwen3.5 MoE (Ornith-1.5-35B-A3B): gated delta-net + full attention every 4th layer, MTP
//   qwen35     Qwen3.5 (Qwen3.5-9B): qwen35moe's block with a dense SwiGLU FFN in place of the MoE, MTP
//   sensenova_loop SenseNova-Loop-9B: dense Qwen3.5 blocks visited in a loop, with mHC
//   qwen3moe   Qwen3 MoE (llm-jp-4.1-32b-a3b): full attention only, no shared expert
//   plamo3     PLaMo 3 (PLaMo 3 Translate): full attention, sliding-window layers between every 8th, fused QKV and
//              gate|up, RMSNorms after the attention and the FFN as well as before
//   glm5-next  GLM-5.3-Flash: KDA + NoPE MLA with a k-pool indexer, mHC, leading dense layers, MTP.  Also spelled
//              `glm5next` (Project Maya's quants, after unsloth's first GGUFs), with the same keys under that name.
//   inkling2_loop Inkling-2-Mini (Thinking Machines): hybrid sliding-window / relative-attention layers with short
//              convolutions, AttnRes every 6 layers, sigmoid-gated MoE and a 3-pass loop over core layers 6-17.
//
// `block_count` counts the MTP (NextN) layers too; `n_layer` here is the trunk, block_count minus
// `nextn_predict_layers`, as llama.cpp's `n_layer()`.  A key a model does not carry reads as 0 (or false), and
// the keys an architecture cannot run without are required: a missing one is an error naming the key.
//
// Header-only, like gguf_reader.hpp, and with no ggml or SYCL dependency.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/ernie5_5_layout.hpp"
#include "strata/core/visit_schedule.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata {

enum class ModelArch {
    Qwen4Exp, Qwen35Moe, Qwen3Moe, Glm5Next, Qwen35, Plamo3, Qwen3, Inkling2Loop, SenseNovaLoop, GigaChat4, Ernie55,
    NemotronH, DeepseekV2, Suzume
};

/// Per-layer block role for single-mixer hybrid architectures (e.g. nemotron_h / nemotron_h_moe).
enum class BlockKind : uint8_t { Attention = 0, Gdn = 1, Mamba2 = 2, Moe = 3 };

/// llama.cpp's `llama_expert_gating_func_type`
enum class ExpertGating : uint32_t { None = 0, Softmax = 1, Sigmoid = 2 };

struct ModelSpec {
    ModelArch arch = ModelArch::Qwen4Exp;
    std::string arch_name;                ///< general.architecture

    int64_t n_layer = 0;                  ///< trunk layers (block_count - nextn_predict_layers)
    int64_t n_nextn = 0;                  ///< MTP layers after the trunk
    int64_t n_embd = 0;
    int64_t context_length = 0;
    double rms_eps = 0;
    double norm_eps = 0;                  ///< attention.layer_norm_epsilon: the LayerNorms' (GLM-5.3-Flash's indexer keys)

    // attention.  head_count_kv may be per layer (GLM-5.3-Flash writes 0 on its recurrent layers).
    int64_t n_head = 0;
    std::vector<int64_t> n_head_kv;       ///< per layer, block_count entries
    int64_t key_length = 0, value_length = 0;
    int64_t rope_dims = 0;                ///< rotated dimensions of a head (llama.cpp's default: the whole key)
    std::vector<int64_t> rope_sections;   ///< MRoPE sections, empty when not written
    double rope_base = 0;
    std::string rope_scaling_type;
    double rope_scaling_factor = 0, rope_scaling_orig_ctx = 0;
    double yarn_beta_fast = 0, yarn_beta_slow = 0;   ///< rope.scaling.yarn_beta_*: 0 when not written
    double yarn_log_mul = 0;                         ///< rope.scaling.yarn_log_multiplier: 0 when not written

    // sliding-window attention (plamo3).  `swa` is per layer: true for a layer that sees the last `swa_window`
    // positions only, rotated with `rope_base_swa` and no scaling (llama.cpp's freq_base_swa, freq_scale_swa 1).
    int64_t swa_window = 0;
    std::vector<bool> swa;                ///< block_count entries, all false without a window
    double rope_base_swa = 0;
    /// True when trunk layer `l` is a sliding-window layer.
    bool layer_swa(int64_t l) const { return swa_window > 0 && l >= 0 && l < (int64_t) swa.size() && swa[(size_t) l]; }
    /// A dense model: a SwiGLU FFN in every block and no experts.
    bool dense() const {
        return arch == ModelArch::Qwen35 || arch == ModelArch::Plamo3 || arch == ModelArch::Qwen3 ||
               arch == ModelArch::SenseNovaLoop || arch == ModelArch::Suzume;
    }

    // inkling2_loop (Inkling-2-Mini).  No RoPE: the relative-position bias carries the positions.  The GGUF's keys
    // are those mainline llama.cpp writes in src/llama-arch.cpp (PR #32694).  The loop expands the trunk's 24 physical
    // layers to 48 cache slots; the extra 24 share their weights with core layers 6-17 but keep their own K/V and
    // convolution state.  `layer_phys` is the slot -> physical layer map of llama_model_inkling2_loop::layer_phys.
    // loop_start, loop_end and loop_count are also SenseNova-Loop's (below): both write <arch>.loop.start, .end and
    // .count, the physical layers [loop_start, loop_end) run loop_count times.  Each architecture reads and checks
    // them in its own branch of read_model_spec, and each accessor answers for its own architecture only.
    int64_t loop_start = 0, loop_end = 0, loop_count = 0, loop_gate_rank = 0;
    bool loop_varying = false;
    int64_t attn_res_block = 0;                 ///< inkling2_loop.attn_res.block_size
    int64_t sconv_l_cache = 0;                  ///< inkling2_loop.shortconv.l_cache (kernel size)
    int64_t relative_length = 0;                ///< d_rel
    int64_t relative_extent = 0;                ///< the distances the bias table covers
    double relative_clip = 0;                   ///< L2 cap of the relative vectors
    double qk_clip = 0;                         ///< L2 cap of Q and K
    int64_t log_scale_floor = 0;
    double log_scale_alpha = 0;
    double situ_beta = 0, situ_linear_beta = 0; ///< beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
    double final_logit_softcap = 0;
    int64_t vocab_padded = 0, vocab_unpadded = 0;
    bool expert_gate_bias = false;              ///< blk.*.exp_probs_b.bias present

    int64_t n_slot() const {
        if (arch != ModelArch::Inkling2Loop || loop_count <= 0 || loop_end <= loop_start) return n_layer;
        return n_layer + (loop_count - 1) * (loop_end - loop_start);
    }
    int64_t layer_phys(int64_t il) const {
        if (arch != ModelArch::Inkling2Loop || il < n_layer || loop_end <= loop_start) return il;
        return loop_start + (il - n_layer) % (loop_end - loop_start);
    }
    /// True when cache slot `il` is a copy of a physical core layer (its weights are shared, its state is not).
    bool loop_slot(int64_t il) const { return arch == ModelArch::Inkling2Loop && il >= n_layer && il < n_slot(); }

    // linear attention.  `recurrent` is per layer: true for a gated delta-net / KDA layer.
    std::vector<bool> recurrent;          ///< block_count entries; the MTP layers are false
    int64_t full_attention_interval = 0;
    int64_t ssm_d_conv = 0, ssm_d_inner = 0, ssm_d_state = 0;
    int64_t ssm_dt_rank = 0;              ///< the value heads of a gated delta-net
    int64_t ssm_n_group = 0;              ///< its key heads
    int64_t kda_head_dim = 0;
    double kda_gate_lower_bound = 0;

    // SenseNova-Loop: layer numbers are visits; tensor names after the loop use the visit number.  The loop is
    // loop_start, loop_end and loop_count above; here n_layer counts the visits, inkling2_loop's the physical layers.
    int64_t mhc_start = 0, mhc_end = 0, mhc_streams = 0, mhc_iterations = 0;
    bool mhc_fixed_identity = false;
    double mhc_pre_scale = 0;
    int64_t physical_layer(int64_t visit) const {
        if (arch != ModelArch::SenseNovaLoop || visit < loop_start || visit >= n_layer) return visit;
        const int64_t width = loop_end - loop_start, extra = (loop_count - 1) * width;
        return visit < loop_end + extra ? loop_start + (visit - loop_start) % width : visit - extra;
    }
    bool mhc_active_before(int64_t visit) const {
        if (arch != ModelArch::SenseNovaLoop || visit >= n_layer) return false;
        const int64_t physical = physical_layer(visit);
        return physical > mhc_start && physical < mhc_end;
    }
    int64_t tensor_layer(int64_t visit) const {
        const int64_t physical = physical_layer(visit);
        return arch == ModelArch::SenseNovaLoop && physical < loop_end ? physical : visit;
    }

    // MoE
    int64_t n_expert = 0, n_expert_used = 0;
    int64_t n_ff_exp = 0;                 ///< a routed expert's width
    int64_t n_ff_shexp = 0;               ///< the shared expert's width (0: none)
    int64_t n_expert_shared = 0;
    int64_t n_dense_lead = 0;             ///< leading layers with a dense FFN instead of the MoE
    int64_t n_ff = 0;                     ///< the dense FFN's width
    ExpertGating gating = ExpertGating::None;
    bool expert_weights_norm = false;
    double expert_weights_scale = 0;
    double routed_scaling_factor = 1.0;   ///< DeepSeek-V2 routed expert scaling factor
    bool shared_expert_gated = true;      ///< true for Qwen3.5-MoE sigmoid-gated shared expert; false for DeepSeek-V2
    std::vector<double> swiglu_clamp_exp, swiglu_clamp_shexp;   ///< per layer, empty when not written

    // hyper-connections (qwen4exp's gated residual, GLM-5.3-Flash's mHC)
    int64_t hc = 0, hc_low_rank = 0, hc_sinkhorn_iters = 0;
    double hc_eps = 0;

    // MLA and the sparse indexer
    int64_t norm_gate_rank = 0;           ///< low-rank GatedNorm rank (GigaChat 4: 16; 0: plain RMSNorm)
    int64_t q_lora_rank = 0, kv_lora_rank = 0, key_length_mla = 0, value_length_mla = 0;
    int64_t idx_n_head = 0, idx_key_length = 0, idx_top_k = 0, idx_kpool = 0;
    bool idx_kpool_select_tail = false;
    std::vector<bool> idx_full;           ///< per trunk layer: true when the MLA layer has an indexer (empty: all)
    bool layer_indexed(int64_t l) const {
        return idx_top_k > 0 && (idx_full.empty() || l < 0 || l >= (int64_t) idx_full.size() || idx_full[(size_t) l]);
    }

    // ERNIE 5.5 Flash Preview (Maya-GGUF `ernie55`, XQ-Uncensored `ernie5_5`, and safetensors `ernie5_5_moe`)
    int64_t ernie_head_dim_hca = 0;
    int64_t ernie_o_groups = 0, ernie_o_lora_rank = 0;
    int64_t ernie_latent_moe = 0;
    int64_t ernie_vocab_size = 0;
    std::vector<int> ernie_compress_ratios;   ///< >0: HCA with that ratio (128); <=0: DSA/MLA
    std::array<float, 4> ernie_multimax_ranges{};
    std::array<float, 4> ernie_multimax_ts{};
    bool ernie_has_multimax_kv = false;       ///< true when ranges/ts came from KV metadata (ernie5_5)
    bool ernie_maya_layout = false;           ///< true for `ernie55` Maya-GGUF (HF tensor names + raw FP8 I8)

    // Single-mixer hybrid architectures (nemotron_h / nemotron_h_moe): each layer holds one mixer (Mamba-2, NoPE
    // Attention, or 2-projection ReLU^2 MoE), derived from per-layer GGUF metadata rather than a hardcoded pattern.
    bool single_mixer = false;
    std::vector<BlockKind> block_kind;    ///< n_layer entries when single_mixer is true
    bool no_rope = false;                 ///< true when attention layers omit RoPE (NoPE)
    bool moe_has_gate = true;             ///< false for 2-projection experts (up + down only, no gate tensor)
    int moe_act = 0;                      ///< expert_act.hpp: 0 SwiGLU, 1 SiTU, 2 ReLU^2
    std::vector<int64_t> moe_map;         ///< n_layer entries: 0-based MoE index or -1 (empty: contiguous from n_dense_lead)
    int64_t n_moe_count = 0;              ///< count of MoE layers when moe_map is populated

    // Suzume-1Bv0 (`suzume` / `SuzumeBindingForCausalLM`): hybrid complex-diagonal Reservoir + SWA Attention +
    // post-norm CausalSDAMemory + post-head TokenBinding.
    int64_t suzume_banks = 0;
    int64_t suzume_reservoir_dim = 0;
    std::vector<bool> suzume_attn_layers;  ///< n_layer entries: true for SWA Attention, false for Reservoir
    bool suzume_has_sda = false;
    int64_t suzume_sda_key_dim = 64;
    int64_t suzume_sda_value_dim = 128;
    int64_t suzume_sda_capacity = 256;
    int64_t suzume_sda_block_size = 32;
    int64_t suzume_sda_seed = 713;
    double suzume_sda_beta = 0.25;
    bool suzume_has_binding = false;
    bool suzume_tie_word_embeddings = false;
    int32_t suzume_bos_token_id = 2;
    int32_t suzume_eos_token_id = 3;
    int32_t suzume_pad_token_id = 0;

    /// True when trunk layer `l` routes experts (the MTP layers are not counted here).
    bool layer_routes(int64_t l) const {
        if (n_expert <= 0 || l < 0 || l >= n_layer) return false;
        if (!moe_map.empty()) return l < (int64_t) moe_map.size() && moe_map[(size_t) l] >= 0;
        return l >= n_dense_lead;
    }
    /// Trunk layers that route experts.
    int64_t n_moe_layers() const {
        if (n_expert <= 0) return 0;
        if (!moe_map.empty()) return n_moe_count;
        return n_layer > n_dense_lead ? n_layer - n_dense_lead : 0;
    }
    /// The 0-based index of trunk layer `l` among the layers that route, -1 when it does not route.  An expert's
    /// number in the cache is `moe_index(l) * n_expert + e`, which is `l * n_expert + e` when every layer routes.
    int64_t moe_index(int64_t l) const {
        if (!layer_routes(l)) return -1;
        return !moe_map.empty() ? moe_map[(size_t) l] : (l - n_dense_lead);
    }

    /// Builds the model-agnostic physical-layer -> visit schedule purely from run-time metadata (`n_layer`,
    /// `loop_start`, `loop_end`, `loop_count`, `swa`, `recurrent`).
    bool build_visit_schedule(core::VisitSchedule& out, std::string& err) const {
        if (n_layer <= 0) {
            err = "ModelSpec::build_visit_schedule: invalid n_layer";
            return false;
        }
        std::vector<int32_t> lphys;
        std::vector<uint8_t> pfull;
        int32_t n_phys = (int32_t) n_layer;
        if (arch == ModelArch::Inkling2Loop && loop_count > 1 && loop_end > loop_start) {
            lphys.reserve((size_t) n_slot());
            for (int64_t i = 0; i < loop_start; ++i) lphys.push_back((int32_t) i);
            for (int64_t rep = 0; rep < loop_count; ++rep)
                for (int64_t i = loop_start; i < loop_end; ++i) lphys.push_back((int32_t) i);
            for (int64_t i = loop_end; i < n_layer; ++i) lphys.push_back((int32_t) i);
            pfull.resize((size_t) n_phys, 0);
            for (int64_t p = 0; p < n_layer; ++p)
                pfull[(size_t) p] = (!layer_swa(p) && (p >= (int64_t) recurrent.size() || !recurrent[(size_t) p])) ? 1 : 0;
        } else if (arch == ModelArch::SenseNovaLoop && loop_count > 1 && loop_end > loop_start) {
            const int64_t extra = (loop_count - 1) * (loop_end - loop_start);
            n_phys = (int32_t) (n_layer - extra);
            lphys.reserve((size_t) n_layer);
            for (int64_t v = 0; v < n_layer; ++v) lphys.push_back((int32_t) physical_layer(v));
            pfull.assign((size_t) n_phys, 0);
            for (int64_t v = 0; v < n_layer; ++v) {
                const int64_t p = physical_layer(v);
                if (p >= 0 && p < n_phys)
                    pfull[(size_t) p] = (!layer_swa(v) && (v >= (int64_t) recurrent.size() || !recurrent[(size_t) v])) ? 1 : 0;
            }
        } else {
            lphys.reserve((size_t) n_layer);
            pfull.resize((size_t) n_layer, 0);
            for (int64_t i = 0; i < n_layer; ++i) {
                lphys.push_back((int32_t) i);
                if (single_mixer && i < (int64_t) block_kind.size())
                    pfull[(size_t) i] = block_kind[(size_t) i] == BlockKind::Attention ? 1 : 0;
                else
                    pfull[(size_t) i] = (!layer_swa(i) && (i >= (int64_t) recurrent.size() || !recurrent[(size_t) i])) ? 1 : 0;
            }
        }
        return out.build(n_phys, lphys, pfull, err);
    }
};

namespace detail {

inline const MetaValue* spec_get(const GgufFile& g, const std::string& arch, const char* key) {
    return g.get(arch + "." + key);
}
inline int64_t spec_int(const GgufFile& g, const std::string& arch, const char* key, int64_t dflt = 0) {
    const MetaValue* v = spec_get(g, arch, key);
    if (!v || !v->is_num()) return dflt;
    return (int64_t) v->u;
}
inline double spec_num(const GgufFile& g, const std::string& arch, const char* key, double dflt = 0) {
    const MetaValue* v = spec_get(g, arch, key);
    return v && v->is_num() ? v->num() : dflt;
}
/// A key written either as one number or as one number per layer (llama.cpp's get_key_or_arr).
inline bool spec_per_layer(const GgufFile& g, const std::string& arch, const char* key, int64_t n,
                           std::vector<double>& out) {
    out.clear();
    const MetaValue* v = spec_get(g, arch, key);
    if (!v) return false;
    if (v->type == MetaType::ARRAY) {
        if ((int64_t) v->count != n) return false;
        if (v->items.size() == (size_t) v->count) {
            out.reserve(v->items.size());
            for (const MetaValue& e : v->items) out.push_back(e.num());
        } else {
            out = g.number_array(arch + "." + key);
            if ((int64_t) out.size() != n) return false;
        }
    } else if (v->is_num()) {
        out.assign((size_t) n, v->num());
    } else {
        return false;
    }
    return true;
}

}  // namespace detail

/// Populates `ModelSpec` from an ERNIE 5.5 Hugging Face `config.json` string (shared by safetensors directories and
/// Maya-GGUF `ernie55.config_json`).
inline bool read_ernie55_config_json(const std::string& cfg, ModelSpec& s, std::string& err,
                                     std::string arch_name = "ernie5_5_moe") {
    s = ModelSpec{};
    s.arch = ModelArch::Ernie55;
    s.arch_name = std::move(arch_name);
    auto req_num = [&](const char* key, double& out) -> bool {
        std::string v;
        if (!core::ernie5_5::json_top_value(cfg, key, v)) {
            err = std::string("ernie5_5 config.json: missing ") + key;
            return false;
        }
        try {
            out = std::stod(v);
        } catch (...) {
            err = std::string("ernie5_5 config.json: invalid ") + key + "=" + v;
            return false;
        }
        return true;
    };
    auto opt_num = [&](const char* key, double dflt) -> double {
        std::string v;
        if (!core::ernie5_5::json_top_value(cfg, key, v)) return dflt;
        try { return std::stod(v); } catch (...) { return dflt; }
    };
    double n_layer = 0, hidden = 0, vocab = 0, heads = 0, hdim = 0, ql = 0, og = 0, ol = 0;
    double mla_h = 0, mla_ql = 0, kvl = 0, nope = 0, rope = 0, vh = 0, ih = 0, id = 0;
    double dff = 0, lat = 0, eff = 0, nexp = 0, kexp = 0, dlead = 0, win = 0, itopk = 0;
    if (!req_num("num_hidden_layers", n_layer) || !req_num("hidden_size", hidden) ||
        !req_num("vocab_size", vocab) || !req_num("num_attention_heads", heads) ||
        !req_num("head_dim", hdim) || !req_num("q_lora_rank", ql) ||
        !req_num("o_groups", og) || !req_num("o_lora_rank", ol) ||
        !req_num("hybrid_mla_num_attention_heads", mla_h) || !req_num("hybrid_mla_q_lora_rank", mla_ql) ||
        !req_num("hybrid_mla_kv_lora_rank", kvl) || !req_num("hybrid_mla_qk_nope_head_dim", nope) ||
        !req_num("hybrid_mla_qk_rope_head_dim", rope) || !req_num("hybrid_mla_v_head_dim", vh) ||
        !req_num("index_n_heads", ih) || !req_num("index_head_dim", id) ||
        !req_num("intermediate_size", dff) || !req_num("moe_latent_size", lat) ||
        !req_num("moe_intermediate_size", eff) || !req_num("n_routed_experts", nexp) ||
        !req_num("num_experts_per_tok", kexp) || !req_num("first_k_dense_replace", dlead) ||
        !req_num("sliding_window", win) || !req_num("index_topk", itopk))
        return false;

    s.n_layer = (int64_t) n_layer;
    s.n_embd = (int64_t) hidden;
    s.ernie_vocab_size = (int64_t) vocab;
    s.context_length = (int64_t) opt_num("max_position_embeddings", 1048576.0);
    s.rms_eps = opt_num("rms_norm_eps", 1e-6);
    s.norm_eps = s.rms_eps;
    s.n_head = (int64_t) heads;
    s.n_head_kv.assign((size_t) s.n_layer, 1);
    s.ernie_head_dim_hca = (int64_t) hdim;
    s.key_length = (int64_t) (kvl + rope);
    s.value_length = (int64_t) hdim;
    s.q_lora_rank = (int64_t) ql;
    s.kv_lora_rank = (int64_t) kvl;
    s.key_length_mla = (int64_t) (nope + rope);
    s.value_length_mla = (int64_t) vh;
    s.rope_dims = (int64_t) rope;
    s.rope_base = opt_num("rope_theta", 8000000.0);
    s.rope_base_swa = opt_num("compress_rope_theta", 160000.0);
    s.rope_scaling_type = "yarn";
    s.rope_scaling_factor = 16.0;
    s.rope_scaling_orig_ctx = 65536.0;
    s.yarn_beta_fast = 32.0;
    s.yarn_beta_slow = 1.0;
    s.swa_window = (int64_t) win;
    s.ernie_o_groups = (int64_t) og;
    s.ernie_o_lora_rank = (int64_t) ol;
    s.idx_n_head = (int64_t) ih;
    s.idx_key_length = (int64_t) id;
    s.idx_top_k = (int64_t) itopk;
    s.n_ff = (int64_t) dff;
    s.ernie_latent_moe = (int64_t) lat;
    s.n_ff_exp = (int64_t) eff;
    s.n_ff_shexp = (int64_t) eff;
    s.n_expert = (int64_t) nexp;
    s.n_expert_used = (int64_t) kexp;
    s.n_expert_shared = (int64_t) opt_num("n_shared_experts", 1.0);
    s.n_dense_lead = (int64_t) dlead;
    s.gating = ExpertGating::Sigmoid;
    s.expert_weights_norm = true;
    s.hc = (int64_t) opt_num("hc_mult", 4.0);
    s.hc_sinkhorn_iters = (int64_t) opt_num("hc_sinkhorn_iters", 20.0);
    s.hc_eps = opt_num("hc_eps", 1e-6);
    s.situ_beta = opt_num("activation_situ_beta", 4.0);
    s.situ_linear_beta = opt_num("activation_situ_linear_beta", 25.0);

    std::string ratios;
    if (!core::ernie5_5::json_top_value(cfg, "compress_ratios", ratios)) {
        err = "ernie5_5 config.json: missing compress_ratios";
        return false;
    }
    for (char& ch : ratios)
        if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
    std::istringstream rs(ratios);
    s.ernie_compress_ratios.clear();
    for (int r; rs >> r;) s.ernie_compress_ratios.push_back(r);
    if ((int64_t) s.ernie_compress_ratios.size() != s.n_layer) {
        err = "ernie5_5 config.json: compress_ratios length mismatch";
        return false;
    }
    s.swa.assign((size_t) s.n_layer, false);
    s.idx_full.assign((size_t) s.n_layer, false);
    for (int64_t i = 0; i < s.n_layer; ++i) {
        const bool is_hca = s.ernie_compress_ratios[(size_t) i] > 0;
        s.swa[(size_t) i] = is_hca;
        s.idx_full[(size_t) i] = !is_hca;
    }
    if ((int64_t) mla_h != s.n_head || (int64_t) mla_ql != s.q_lora_rank) {
        err = "ernie5_5 config.json: hybrid_mla_num_attention_heads / q_lora_rank mismatch";
        return false;
    }
    return true;
}

/// Reads the shape of the model `g` holds (its first shard, which carries the metadata).  Returns false with a
/// reason naming the key or value at fault.
inline bool read_model_spec(const GgufFile& g, ModelSpec& s, std::string& err) {
    using namespace detail;
    s = ModelSpec{};
    const MetaValue* a = g.get("general.architecture");
    if (!a || a->type != MetaType::STRING) { err = "missing general.architecture"; return false; }
    const std::string A = a->s;
    s.arch_name = A;
    if (A == "qwen4exp") s.arch = ModelArch::Qwen4Exp;
    else if (A == "qwen35moe") s.arch = ModelArch::Qwen35Moe;
    else if (A == "qwen35") s.arch = ModelArch::Qwen35;
    else if (A == "sensenova_loop") s.arch = ModelArch::SenseNovaLoop;
    else if (A == "qwen3moe") s.arch = ModelArch::Qwen3Moe;
    else if (A == "glm5-next" || A == "glm5next") s.arch = ModelArch::Glm5Next;
    else if (A == "plamo3") s.arch = ModelArch::Plamo3;
    // Qwen3 and Qwen3-VL's language part (the image models' text encoders): every layer full attention, dense
    else if (A == "qwen3" || A == "qwen3vl") s.arch = ModelArch::Qwen3;
    else if (A == "inkling2_loop" || A == "inkling2") s.arch = ModelArch::Inkling2Loop;
    else if (A == "gigachat4") s.arch = ModelArch::GigaChat4;
    else if (A == "ernie55" || A == "ernie5_5") s.arch = ModelArch::Ernie55;
    else if (A == "nemotron_h_moe" || A == "nemotron_h") s.arch = ModelArch::NemotronH;
    else {
        err = "architecture '" + A + "' is not supported (qwen4exp, qwen35moe, qwen35, qwen3moe, glm5-next, plamo3, "
              "qwen3, qwen3vl, inkling2_loop, sensenova_loop, gigachat4, ernie55, ernie5_5, nemotron_h_moe, nemotron_h)";
        return false;
    }

    // Maya-GGUF (`ernie55`): embeds config.json in `ernie55.config_json` and uses Hugging Face tensor names.
    if (A == "ernie55") {
        const MetaValue* fk = g.get("ernie55.file_kind");
        if (fk && fk->type == MetaType::STRING && fk->s == "draft") {
            err = "ernie55: this GGUF is a draft head (use --draft-model with the main ERNIE 5.5 GGUF)";
            return false;
        }
        const MetaValue* cj = g.get("ernie55.config_json");
        if (!cj || cj->type != MetaType::STRING || cj->s.empty()) {
            err = "missing ernie55.config_json";
            return false;
        }
        if (!read_ernie55_config_json(cj->s, s, err, A)) return false;
        s.ernie_maya_layout = true;
        return true;
    }

    // the keys every architecture here needs; the experts' all but the dense models'
    const bool dense = s.dense();
    const char* required[] = {"block_count", "embedding_length", "attention.head_count", "expert_count",
                              "expert_used_count", "attention.layer_norm_rms_epsilon"};
    for (const char* k : required)
        if (!(dense && std::strncmp(k, "expert_", 7) == 0) && !spec_get(g, A, k)) {
            err = "missing " + A + "." + k;
            return false;
        }

    const int64_t n_all = spec_int(g, A, "block_count");
    s.n_nextn = spec_int(g, A, "nextn_predict_layers");
    if (n_all <= 0 || s.n_nextn < 0 || s.n_nextn >= n_all) {
        err = A + ".block_count " + std::to_string(n_all) + " with " + std::to_string(s.n_nextn) + " MTP layers";
        return false;
    }
    s.n_layer = n_all - s.n_nextn;
    s.n_embd = spec_int(g, A, "embedding_length");
    s.context_length = spec_int(g, A, "context_length");
    s.rms_eps = spec_num(g, A, "attention.layer_norm_rms_epsilon");
    s.norm_eps = spec_num(g, A, "attention.layer_norm_epsilon");

    s.n_head = spec_int(g, A, "attention.head_count");
    if (s.arch == ModelArch::Inkling2Loop && s.n_head == 0) {
        // inkling2 writes one head count per layer; the engine uses one value and checks the layers below
        std::vector<double> heads;
        if (!spec_per_layer(g, A, "attention.head_count", n_all, heads) || heads.empty()) {
            err = A + ".attention.head_count is neither a number nor one per layer";
            return false;
        }
        s.n_head = (int64_t) heads[0];
        for (size_t i = 1; i < heads.size(); ++i)
            if (heads[i] != heads[0]) {
                err = A + ".attention.head_count differs between layers";
                return false;
            }
    }
    std::vector<double> kv;
    if (spec_get(g, A, "attention.head_count_kv") && !spec_per_layer(g, A, "attention.head_count_kv", n_all, kv)) {
        err = A + ".attention.head_count_kv is neither a number nor one per layer";
        return false;
    }
    s.n_head_kv.assign((size_t) n_all, 0);
    for (size_t i = 0; i < kv.size(); ++i) s.n_head_kv[i] = (int64_t) kv[i];
    // llama.cpp's defaults (llama_model::load_hparams): a head is n_embd / n_head wide unless the file says, and
    // rotated over its whole key unless the file says (qwen3moe writes no rope.dimension_count)
    const int64_t head_w = s.n_head > 0 ? s.n_embd / s.n_head : 0;
    s.key_length = spec_int(g, A, "attention.key_length", head_w);
    s.value_length = spec_int(g, A, "attention.value_length", head_w);
    s.rope_dims = spec_int(g, A, "rope.dimension_count", s.key_length);
    if (const MetaValue* v = spec_get(g, A, "rope.dimension_sections"); v && v->type == MetaType::ARRAY)
        for (const MetaValue& e : v->items) s.rope_sections.push_back((int64_t) e.u);
    s.rope_base = spec_num(g, A, "rope.freq_base");
    if (const MetaValue* v = spec_get(g, A, "rope.scaling.type"); v && v->type == MetaType::STRING)
        s.rope_scaling_type = v->s;
    s.rope_scaling_factor = spec_num(g, A, "rope.scaling.factor");
    s.rope_scaling_orig_ctx = spec_num(g, A, "rope.scaling.original_context_length");
    s.yarn_beta_fast = spec_num(g, A, "rope.scaling.yarn_beta_fast");
    s.yarn_beta_slow = spec_num(g, A, "rope.scaling.yarn_beta_slow");
    s.yarn_log_mul = spec_num(g, A, "rope.scaling.yarn_log_multiplier");
    // llama.cpp's plamo3.cpp: a window makes every layer a sliding-window one but each pattern-th (the pattern's
    // last, il % n < n - 1: set_swa_pattern without dense_first), 8 when the file writes no pattern
    s.swa.assign((size_t) n_all, false);
    if (s.arch == ModelArch::Plamo3) {
        s.swa_window = spec_int(g, A, "attention.sliding_window");
        s.rope_base_swa = spec_num(g, A, "rope.freq_base_swa", 10000.0);
        if (s.swa_window > 0) {
            std::vector<double> pat;
            const MetaValue* pv = spec_get(g, A, "attention.sliding_window_pattern");
            if (pv && pv->type == MetaType::ARRAY) {
                if (!spec_per_layer(g, A, "attention.sliding_window_pattern", n_all, pat)) {
                    err = A + ".attention.sliding_window_pattern has another length than block_count";
                    return false;
                }
                for (int64_t i = 0; i < n_all; ++i) s.swa[(size_t) i] = pat[(size_t) i] != 0;
            } else {
                const int64_t n = spec_int(g, A, "attention.sliding_window_pattern", 8);
                for (int64_t i = 0; i < n_all; ++i) s.swa[(size_t) i] = n == 0 || i % n < n - 1;
            }
        }
    } else if (s.arch == ModelArch::Inkling2Loop) {
        // inkling2.cpp reads the pattern as one flag per layer; the GGUF writes true for a sliding-window layer.
        // Older PR #32187 GGUFs store block_count = 48 (visits) and a 48-element pattern; normalize to physical layers below.
        s.swa_window = spec_int(g, A, "attention.sliding_window", 1024);
        std::vector<double> pat;
        if (spec_per_layer(g, A, "attention.sliding_window_pattern", n_all, pat)) {
            for (int64_t i = 0; i < n_all; ++i) s.swa[(size_t) i] = pat[(size_t) i] != 0;
        } else if (A == "inkling2") {
            for (int64_t i = 0; i < n_all; ++i) s.swa[(size_t) i] = ((i + 1) % 6 != 0);
        } else {
            err = A + ".attention.sliding_window_pattern must be one flag per layer";
            return false;
        }
    }

    if (s.arch == ModelArch::Inkling2Loop) {
        auto int_alt = [&](const char* k1, const char* k2, int64_t dflt) {
            return spec_get(g, A, k1) ? spec_int(g, A, k1, dflt) : spec_int(g, A, k2, dflt);
        };
        auto num_alt = [&](const char* k1, const char* k2, double dflt) {
            return spec_get(g, A, k1) ? spec_num(g, A, k1, dflt) : spec_num(g, A, k2, dflt);
        };
        s.loop_start = int_alt("loop.start", "loop.core_start", 6);
        s.loop_end = int_alt("loop.end", "loop.core_end", 18);
        s.loop_count = int_alt("loop.count", "num_loops", 3);
        s.loop_gate_rank = spec_int(g, A, "loop.gate_rank", 64);
        s.loop_varying = spec_int(g, A, "loop.varying") != 0;
        s.attn_res_block = spec_int(g, A, "attn_res.block_size", 6);
        s.sconv_l_cache = int_alt("shortconv.l_cache", "shortconv_kernel", 4);
        s.relative_length = int_alt("attention.relative_length", "d_rel", 16);
        s.relative_extent = int_alt("attention.relative_extent", "rel_extent", 1024);
        s.relative_clip = num_alt("attention.relative_clip", "rel_clip_threshold", 8.0);
        s.qk_clip = num_alt("attention.qk_clip", "qk_clip_threshold", 22.627416997969522);
        s.log_scale_floor = int_alt("attention.log_scale_floor", "log_scaling_n_floor", 8192);
        s.log_scale_alpha = num_alt("attention.log_scale_alpha", "log_scaling_alpha", 0.1);
        s.situ_beta = num_alt("activation.situ_beta", "mlp_gate_softcap", 4.0);
        s.situ_linear_beta = num_alt("activation.situ_linear_beta", "mlp_up_softcap", 25.0);
        s.final_logit_softcap = spec_num(g, A, "final_logit_softcapping", 30.0);
        s.vocab_padded = spec_int(g, A, "vocab_size");
        if (s.vocab_padded <= 0) {
            if (const TensorInfo* te = g.find("token_embd.weight"); te && te->shape.size() >= 2)
                s.vocab_padded = (int64_t) te->shape[1];
        }
        s.vocab_unpadded = int_alt("vocab_size_unpadded", "unpadded_vocab_size", s.vocab_padded);
        s.expert_gate_bias = spec_get(g, A, "expert_gate_bias") != nullptr ||
                             spec_get(g, A, "use_gate_bias") != nullptr ||
                             g.find("blk.0.exp_probs_b.bias") != nullptr;
        // Older PR #32187 GGUFs write visit count (e.g. 48) in block_count instead of physical layers (e.g. 24).
        if (A == "inkling2" && s.loop_count > 1 && s.loop_end > s.loop_start) {
            const int64_t core_len = s.loop_end - s.loop_start;
            const int64_t n_phys = s.n_layer - (s.loop_count - 1) * core_len;
            if (n_phys > 0 && g.find("blk." + std::to_string(n_phys) + ".attn_q.weight") == nullptr) {
                std::vector<bool> pswa((size_t) n_phys, true);
                std::vector<int64_t> pkv((size_t) n_phys, s.n_head_kv.empty() ? 0 : s.n_head_kv[0]);
                for (int64_t l = 0; l < n_phys; ++l) {
                    const int64_t v = l >= s.loop_end ? l + (s.loop_count - 1) * core_len : l;
                    if (v < (int64_t) s.swa.size()) pswa[(size_t) l] = s.swa[(size_t) v];
                    if (v < (int64_t) s.n_head_kv.size()) pkv[(size_t) l] = s.n_head_kv[(size_t) v];
                }
                s.n_layer = n_phys;
                s.swa = std::move(pswa);
                s.n_head_kv = std::move(pkv);
            }
        }
        // llama_model_inkling2_loop::load_arch_hparams's checks, here before a slot is allocated
        const int64_t block = s.attn_res_block;
        if (s.loop_count < (s.loop_varying ? 1 : 2) || s.loop_gate_rank <= 0 || s.loop_start <= 0 ||
            s.loop_start >= s.loop_end || s.loop_end > s.n_layer || block <= 0 ||
            s.loop_start % block != 0 || s.loop_end % block != 0 || s.n_nextn != 0) {
            err = A + ": invalid loop core [" + std::to_string(s.loop_start) + ", " + std::to_string(s.loop_end) +
                  ") with AttnRes block " + std::to_string(block) + ", " + std::to_string(s.loop_count) +
                  " passes or gate rank " + std::to_string(s.loop_gate_rank);
            return false;
        }
        if (!s.relative_length || !s.relative_extent || !s.swa_window || !s.log_scale_floor ||
            s.sconv_l_cache < 2 || s.sconv_l_cache > 64 || s.vocab_unpadded <= 0 ||
            s.vocab_unpadded > s.vocab_padded || s.qk_clip <= 0 || s.relative_clip <= 0 || s.situ_beta <= 0 ||
            s.situ_linear_beta <= 0) {
            err = A + ": invalid relative attention, short convolution, softcap or vocabulary dimensions";
            return false;
        }
        if (s.n_slot() > 512) {   // llama.cpp's LLAMA_MAX_LAYERS; keep the check local to the header
            err = A + ": " + std::to_string(s.n_slot()) + " cache slots exceed the maximum of 512";
            return false;
        }
    }

    s.full_attention_interval = spec_int(g, A, "full_attention_interval");
    s.ssm_d_conv = spec_int(g, A, "ssm.conv_kernel");
    s.ssm_d_inner = spec_int(g, A, "ssm.inner_size");
    s.ssm_d_state = spec_int(g, A, "ssm.state_size");
    s.ssm_dt_rank = spec_int(g, A, "ssm.time_step_rank");
    s.ssm_n_group = spec_int(g, A, "ssm.group_count");
    s.kda_head_dim = spec_int(g, A, "kda.head_dim");
    s.kda_gate_lower_bound = spec_num(g, A, "kda.gate_lower_bound");

    // which layers are recurrent: llama.cpp's rule per architecture
    s.recurrent.assign((size_t) n_all, false);
    switch (s.arch) {
    case ModelArch::Qwen4Exp:
    case ModelArch::Qwen35Moe:
    case ModelArch::Qwen35:
    case ModelArch::SenseNovaLoop:
    case ModelArch::GigaChat4: {
        // qwen35moe.cpp / gigachat4.cpp: attention.recurrent_layers when written, else every layer but each interval-th
        std::vector<double> r;
        const MetaValue* rv = spec_get(g, A, "attention.recurrent_layers");
        if ((s.arch == ModelArch::SenseNovaLoop || s.arch == ModelArch::GigaChat4) &&
            (!rv || rv->type != MetaType::ARRAY || rv->elem != MetaType::BOOL)) {
            err = A + ".attention.recurrent_layers must have one value per layer"; return false;
        }
        if (spec_per_layer(g, A, "attention.recurrent_layers", n_all, r)) {
            if ((s.arch == ModelArch::SenseNovaLoop || s.arch == ModelArch::GigaChat4) &&
                s.n_nextn && r[(size_t) s.n_layer] != 0) {
                err = A + ": MTP attention cannot be recurrent"; return false;
            }
            for (int64_t i = 0; i < n_all; ++i) s.recurrent[(size_t) i] = i < s.n_layer && r[(size_t) i] != 0;
        } else {
            if (s.arch == ModelArch::SenseNovaLoop || s.arch == ModelArch::GigaChat4) {
                err = A + ".attention.recurrent_layers must have one value per layer";
                return false;
            }
            const int64_t iv = s.full_attention_interval > 0 ? s.full_attention_interval : 4;
            for (int64_t i = 0; i < s.n_layer; ++i) s.recurrent[(size_t) i] = (i + 1) % iv != 0;
        }
        if (s.ssm_d_inner <= 0 || s.ssm_d_state <= 0 || s.ssm_dt_rank <= 0 || s.ssm_n_group <= 0 || s.ssm_d_conv <= 0) {
            err = A + ": the gated delta-net needs ssm.conv_kernel, inner_size, state_size, time_step_rank and group_count";
            return false;
        }
        break;
    }
    case ModelArch::Glm5Next:
        // glm5-next.cpp: a layer without K/V heads is a KDA layer
        for (int64_t i = 0; i < s.n_layer; ++i) s.recurrent[(size_t) i] = s.n_head_kv[(size_t) i] == 0;
        break;
    case ModelArch::NemotronH:
    case ModelArch::DeepseekV2:
    case ModelArch::Suzume:
    case ModelArch::Qwen3Moe:
    case ModelArch::Plamo3:
    case ModelArch::Qwen3:
    case ModelArch::Inkling2Loop:
    case ModelArch::Ernie55:
        break;
    }

    if (s.arch == ModelArch::SenseNovaLoop) {
        const char* keys[] = {"loop.start", "loop.end", "loop.count", "mhc.start", "mhc.end", "mhc.streams",
                              "mhc.iterations", "mhc.fixed_identity", "mhc.pre_scale"};
        for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); ++i) {
            const MetaValue* v = spec_get(g, A, keys[i]);
            const MetaType type = i == 7 ? MetaType::BOOL : i == 8 ? MetaType::F32 : MetaType::U32;
            if (!v || v->type != type) { err = "missing or invalid " + A + "." + keys[i]; return false; }
        }
        s.loop_start = spec_int(g, A, "loop.start");
        s.loop_end = spec_int(g, A, "loop.end");
        s.loop_count = spec_int(g, A, "loop.count");
        s.mhc_start = spec_int(g, A, "mhc.start");
        s.mhc_end = spec_int(g, A, "mhc.end");
        s.mhc_streams = spec_int(g, A, "mhc.streams");
        s.mhc_iterations = spec_int(g, A, "mhc.iterations");
        s.mhc_fixed_identity = spec_int(g, A, "mhc.fixed_identity") != 0;
        s.mhc_pre_scale = spec_num(g, A, "mhc.pre_scale");
        if (s.n_nextn > 1 || s.loop_start < 0 || s.loop_start >= s.loop_end || s.loop_end > s.n_layer ||
            s.loop_count < 1 || s.loop_count - 1 > (s.n_layer - s.loop_end) / (s.loop_end - s.loop_start)) {
            err = A + ": invalid loop range or count"; return false;
        }
        const int64_t extra = (s.loop_count - 1) * (s.loop_end - s.loop_start);
        const int64_t n_physical = s.n_layer - extra;
        if (s.mhc_start < 0 || s.mhc_start >= s.mhc_end || s.mhc_end > n_physical || s.mhc_streams != 2 ||
            s.mhc_iterations < 1 || s.mhc_iterations > 20 || s.mhc_fixed_identity ||
            !std::isfinite(s.mhc_pre_scale) || s.mhc_pre_scale <= 0 ||
            !((s.mhc_end <= s.loop_start) || (s.mhc_start >= s.loop_start && s.mhc_end <= s.loop_end) ||
              s.mhc_start >= s.loop_end)) {
            err = A + ": unsupported mHC configuration"; return false;
        }
        for (int64_t i = 0; i < s.n_layer; ++i) {
            if (s.recurrent[(size_t) i] != s.recurrent[(size_t) s.tensor_layer(i)]) {
                err = A + ": loop visits have different attention types"; return false;
            }
        }
    }

    s.n_expert = spec_int(g, A, "expert_count");
    s.n_expert_used = spec_int(g, A, "expert_used_count");
    s.n_ff_exp = spec_int(g, A, "expert_feed_forward_length");
    s.n_ff_shexp = spec_int(g, A, "expert_shared_feed_forward_length");
    s.n_expert_shared = spec_int(g, A, "expert_shared_count", s.n_ff_shexp > 0 ? 1 : 0);
    s.n_dense_lead = spec_int(g, A, "leading_dense_block_count");
    s.n_ff = spec_int(g, A, "feed_forward_length");
    s.gating = (ExpertGating) spec_int(g, A, "expert_gating_func");
    if (s.gating == ExpertGating::None)   // llama.cpp's defaults: GLM-5.3-Flash, inkling2, GigaChat 4, ERNIE 5.5, Nemotron-H sigmoid
        s.gating = (s.arch == ModelArch::Glm5Next || s.arch == ModelArch::Inkling2Loop ||
                    s.arch == ModelArch::GigaChat4 || s.arch == ModelArch::Ernie55 ||
                    s.arch == ModelArch::NemotronH)
                       ? ExpertGating::Sigmoid : ExpertGating::Softmax;
    if (s.gating != ExpertGating::Softmax && s.gating != ExpertGating::Sigmoid) {
        err = A + ".expert_gating_func " + std::to_string((uint32_t) s.gating) + " is not supported";
        return false;
    }
    s.expert_weights_norm = spec_int(g, A, "expert_weights_norm") != 0;
    s.expert_weights_scale = spec_num(g, A, "expert_weights_scale");
    spec_per_layer(g, A, "swiglu_clamp_exp", n_all, s.swiglu_clamp_exp);
    spec_per_layer(g, A, "swiglu_clamp_shexp", n_all, s.swiglu_clamp_shexp);
    if (dense) {   // llama.cpp's qwen35, plamo3 and qwen3: a SwiGLU of n_ff in every block
        if (s.n_expert != 0 || s.n_ff <= 0) {
            err = A + ": expert_count " + std::to_string(s.n_expert) + ", feed_forward_length " + std::to_string(s.n_ff);
            return false;
        }
    } else if (s.n_expert <= 0 || s.n_expert_used <= 0 || s.n_expert_used > s.n_expert || s.n_ff_exp <= 0) {
        err = A + ": expert_count " + std::to_string(s.n_expert) + ", expert_used_count " +
              std::to_string(s.n_expert_used) + ", expert_feed_forward_length " + std::to_string(s.n_ff_exp);
        return false;
    }
    if (s.n_dense_lead < 0 || s.n_dense_lead >= s.n_layer || (s.n_dense_lead > 0 && s.n_ff <= 0)) {
        err = A + ".leading_dense_block_count " + std::to_string(s.n_dense_lead) + " with feed_forward_length " +
              std::to_string(s.n_ff);
        return false;
    }

    s.hc = spec_int(g, A, "hyper_connection.count");
    s.hc_low_rank = spec_int(g, A, "hyper_connection.low_rank");
    s.hc_sinkhorn_iters = spec_int(g, A, "hyper_connection.sinkhorn_iterations");
    s.hc_eps = spec_num(g, A, "hyper_connection.epsilon");

    s.norm_gate_rank = spec_int(g, A, "norm_gate_rank");
    s.q_lora_rank = spec_int(g, A, "attention.q_lora_rank");
    s.kv_lora_rank = spec_int(g, A, "attention.kv_lora_rank");
    s.key_length_mla = spec_int(g, A, "attention.key_length_mla");
    s.value_length_mla = spec_int(g, A, "attention.value_length_mla");
    s.idx_n_head = spec_int(g, A, "attention.indexer.head_count");
    s.idx_key_length = spec_int(g, A, "attention.indexer.key_length");
    s.idx_top_k = spec_int(g, A, "attention.indexer.top_k");
    s.idx_kpool = spec_int(g, A, "attention.indexer.kpool");
    // llama.cpp's default where the file has no such key (llama-hparams.h): GLM-5.3-Flash's GGUF writes none
    s.idx_kpool_select_tail = spec_int(g, A, "attention.indexer.kpool_select_tail", 1) != 0;

    if (s.arch == ModelArch::Glm5Next) {
        // glm5-next.cpp asserts these: an mHC of 4 streams and a pool size that divides the indexer's budget
        if (s.hc != 4) { err = A + ".hyper_connection.count " + std::to_string(s.hc) + ", only 4 is supported"; return false; }
        if (s.idx_kpool <= 1 || s.idx_top_k <= 0 || s.idx_top_k % s.idx_kpool != 0) {
            err = A + ": indexer.kpool " + std::to_string(s.idx_kpool) + " must be above 1 and divide indexer.top_k " +
                  std::to_string(s.idx_top_k);
            return false;
        }
        if (s.kda_head_dim <= 0 || s.kv_lora_rank <= 0 || s.q_lora_rank <= 0) {
            err = A + ": needs kda.head_dim, attention.q_lora_rank and attention.kv_lora_rank";
            return false;
        }
    } else if (s.arch == ModelArch::GigaChat4) {
        s.final_logit_softcap = spec_num(g, A, "final_logit_softcapping");
        if (!std::isfinite(s.final_logit_softcap) || s.final_logit_softcap < 0.0) {
            err = A + ": final_logit_softcapping must be finite and non-negative";
            return false;
        }
        if (s.norm_gate_rank <= 0 || s.q_lora_rank <= 0 || s.kv_lora_rank <= 0 ||
            s.key_length_mla <= 0 || s.value_length_mla <= 0) {
            err = A + ": needs norm_gate_rank, attention.q_lora_rank, kv_lora_rank, key_length_mla and value_length_mla";
            return false;
        }
        if (s.rope_dims <= 0 || s.rope_dims % 2 != 0 || s.key_length_mla <= s.rope_dims ||
            s.key_length != s.kv_lora_rank + s.rope_dims) {
            err = A + ": MLA key_length (" + std::to_string(s.key_length) + "), kv_lora_rank (" +
                  std::to_string(s.kv_lora_rank) + "), key_length_mla (" + std::to_string(s.key_length_mla) +
                  ") and rope.dimension_count (" + std::to_string(s.rope_dims) + ") disagree";
            return false;
        }
        if (s.ssm_dt_rank % s.ssm_n_group != 0 || s.ssm_d_inner != s.ssm_d_state * s.ssm_dt_rank || s.ssm_d_conv < 2) {
            err = A + ": invalid GDN dimensions";
            return false;
        }
        if (s.gating != ExpertGating::Sigmoid) {
            err = A + ": expert_gating_func must be sigmoid";
            return false;
        }
        if (s.idx_top_k > 0) {
            if (s.idx_kpool == 0) s.idx_kpool = 1;
            if (s.idx_kpool == 1) s.idx_kpool_select_tail = false;
            if (s.idx_n_head <= 0 || s.idx_key_length <= 0 || s.idx_key_length < s.rope_dims ||
                s.idx_key_length % 2 != 0 || s.idx_top_k % s.idx_kpool != 0) {
                err = A + ": invalid DSA indexer dimensions";
                return false;
            }
            std::vector<double> itypes;
            if (spec_per_layer(g, A, "attention.indexer.types", s.n_layer, itypes)) {
                s.idx_full.assign((size_t) s.n_layer, false);
                for (int64_t i = 0; i < s.n_layer; ++i) s.idx_full[(size_t) i] = itypes[(size_t) i] != 0;
            }
        }
    } else if (s.arch == ModelArch::Ernie55) {
        // `ernie5_5` (XQ-Uncensored / llama.cpp-style GGUF)
        s.ernie_maya_layout = false;
        s.swa_window = spec_int(g, A, "attention.sliding_window", 128);
        s.rope_base_swa = spec_num(g, A, "attention.compress_rope_freq_base", 160000.0);
        s.ernie_head_dim_hca = spec_int(g, A, "attention.key_length_swa", 512);
        s.ernie_o_groups = spec_int(g, A, "attention.output_group_count", 8);
        s.ernie_o_lora_rank = spec_int(g, A, "attention.output_lora_rank", 1024);
        s.ernie_latent_moe = spec_int(g, A, "expert_latent_length", 2048);
        if (s.n_ff_shexp <= 0) s.n_ff_shexp = s.n_ff_exp;
        s.situ_beta = spec_num(g, A, "activation.situ_beta", 4.0);
        s.situ_linear_beta = spec_num(g, A, "activation.situ_linear_beta", 25.0);
        std::vector<double> ratios;
        if (!spec_per_layer(g, A, "attention.compress_ratios", s.n_layer, ratios)) {
            err = A + ".attention.compress_ratios missing or length mismatch";
            return false;
        }
        s.ernie_compress_ratios.resize((size_t) s.n_layer);
        s.swa.assign((size_t) s.n_layer, false);
        s.idx_full.assign((size_t) s.n_layer, false);
        for (int64_t i = 0; i < s.n_layer; ++i) {
            const int r = (int) ratios[(size_t) i];
            s.ernie_compress_ratios[(size_t) i] = r;
            s.swa[(size_t) i] = r > 0;
            s.idx_full[(size_t) i] = r <= 0;
        }
        if (const MetaValue* mm = spec_get(g, A, "logit_multimax"); mm && mm->type == MetaType::ARRAY && mm->items.size() == 8) {
            for (int i = 0; i < 4; ++i) s.ernie_multimax_ranges[(size_t) i] = (float) mm->items[(size_t) i].num();
            for (int i = 0; i < 4; ++i) s.ernie_multimax_ts[(size_t) i] = (float) mm->items[(size_t) i + 4u].num();
            s.ernie_has_multimax_kv = true;
        }
        if (const TensorInfo* emb = g.find("token_embd.weight"); emb && emb->shape.size() >= 2)
            s.ernie_vocab_size = (int64_t) emb->shape[1];
        if (s.hc != 4 || s.kv_lora_rank <= 0 || s.q_lora_rank <= 0 || s.ernie_head_dim_hca <= 0 ||
            s.ernie_latent_moe <= 0 || s.ernie_o_groups <= 0 || s.ernie_o_lora_rank <= 0) {
            err = A + ": invalid ERNIE 5.5 dimensions";
            return false;
        }
    } else if (s.arch == ModelArch::NemotronH) {
        s.single_mixer = true;
        s.no_rope = true;
        s.moe_has_gate = false;
        s.moe_act = 2;   // kernels::kActRelu2
        if (s.expert_weights_scale <= 0.0) s.expert_weights_scale = 1.0;
        std::vector<double> ff_arr;
        const bool has_ff_arr = spec_per_layer(g, A, "feed_forward_length", n_all, ff_arr);
        s.block_kind.resize((size_t) s.n_layer, BlockKind::Mamba2);
        s.moe_map.assign((size_t) s.n_layer, -1);
        int64_t n_mamba = 0, n_attn = 0, n_moe = 0, first_moe = -1;
        for (int64_t i = 0; i < s.n_layer; ++i) {
            const bool is_attn = i < (int64_t) s.n_head_kv.size() && s.n_head_kv[(size_t) i] > 0;
            const std::string bp = "blk." + std::to_string(i) + ".";
            const bool is_moe = !is_attn &&
                ((has_ff_arr && ff_arr[(size_t) i] > 0.0) ||
                 (!has_ff_arr && (g.find(bp + "ffn_up_exps.weight") != nullptr ||
                                  g.find(bp + "ffn_gate_inp.weight") != nullptr)));
            if (is_attn) {
                s.block_kind[(size_t) i] = BlockKind::Attention;
                s.recurrent[(size_t) i] = false;
                ++n_attn;
            } else if (is_moe) {
                s.block_kind[(size_t) i] = BlockKind::Moe;
                s.recurrent[(size_t) i] = false;
                s.moe_map[(size_t) i] = n_moe++;
                if (first_moe < 0) first_moe = i;
            } else {
                s.block_kind[(size_t) i] = BlockKind::Mamba2;
                s.recurrent[(size_t) i] = true;
                ++n_mamba;
            }
        }
        s.n_moe_count = n_moe;
        if (first_moe >= 0) {
            s.expert_gate_bias = g.find("blk." + std::to_string(first_moe) + ".exp_probs_b.bias") != nullptr;
            if (g.find("blk." + std::to_string(first_moe) + ".ffn_gate_exps.weight") != nullptr)
                s.moe_has_gate = true;
        }
        if (n_mamba > 0 &&
            (s.ssm_d_inner <= 0 || s.ssm_d_state <= 0 || s.ssm_dt_rank <= 0 || s.ssm_n_group <= 0 ||
             s.ssm_d_conv < 2 || s.ssm_d_inner % s.ssm_dt_rank != 0 || s.ssm_dt_rank % s.ssm_n_group != 0)) {
            err = A + ": invalid Mamba-2 dimensions (ssm.inner_size, state_size, time_step_rank, group_count, conv_kernel)";
            return false;
        }
        if (n_attn == 0 && n_mamba == 0 && n_moe == 0) {
            err = A + ": no valid layers derived from metadata";
            return false;
        }
    }
    return true;
}

/// Populates `ModelSpec` from a non-MLA DeepSeek-V2 Hugging Face `config.json` string (e.g. Unlimited-SVG).
inline bool read_deepseek_v2_config_json(const std::string& cfg, ModelSpec& s, std::string& err) {
    s = ModelSpec{};
    s.arch = ModelArch::DeepseekV2;
    s.arch_name = "deepseek_v2";
    std::string lang_cfg;
    const std::string& src =
        core::ernie5_5::json_top_value(cfg, "language_config", lang_cfg) && !lang_cfg.empty() && lang_cfg[0] == '{'
            ? lang_cfg
            : cfg;
    auto find_val = [&](const char* key, std::string& out) -> bool {
        return core::ernie5_5::json_top_value(src, key, out) ||
               (&src != &cfg && core::ernie5_5::json_top_value(cfg, key, out));
    };
    auto req_num = [&](const char* key, double& out) -> bool {
        std::string v;
        if (!find_val(key, v)) {
            err = std::string("deepseek_v2 config.json: missing ") + key;
            return false;
        }
        try {
            out = std::stod(v);
        } catch (...) {
            err = std::string("deepseek_v2 config.json: invalid ") + key + "=" + v;
            return false;
        }
        return true;
    };
    auto opt_num = [&](const char* key, double dflt) -> double {
        std::string v;
        if (!find_val(key, v)) return dflt;
        try { return std::stod(v); } catch (...) { return dflt; }
    };
    auto opt_bool = [&](const char* key, bool dflt) -> bool {
        std::string v;
        if (!find_val(key, v)) return dflt;
        if (v == "true") return true;
        if (v == "false") return false;
        return dflt;
    };
    if (opt_bool("use_mla", false)) {
        err = "deepseek_v2 config.json: MLA DeepSeek-V2 safetensors is not supported by this path (expected use_mla=false)";
        return false;
    }
    double n_layer = 0, hidden = 0, vocab = 0, heads = 0, kv_heads = 0, dff = 0, eff = 0, nexp = 0, kexp = 0;
    if (!req_num("num_hidden_layers", n_layer) || !req_num("hidden_size", hidden) ||
        !req_num("vocab_size", vocab) || !req_num("num_attention_heads", heads) ||
        !req_num("intermediate_size", dff) || !req_num("moe_intermediate_size", eff) ||
        !req_num("n_routed_experts", nexp) || !req_num("num_experts_per_tok", kexp))
        return false;
    kv_heads = opt_num("num_key_value_heads", heads);
    const int64_t nl = static_cast<int64_t>(n_layer);
    const int64_t nh = static_cast<int64_t>(heads);
    const int64_t nkv = static_cast<int64_t>(kv_heads);
    const int64_t hdim = nh > 0 ? static_cast<int64_t>(hidden) / nh : 0;
    if (nl <= 0 || nh <= 0 || nkv <= 0 || hdim <= 0 || static_cast<int64_t>(hidden) != nh * hdim) {
        err = "deepseek_v2 config.json: invalid layer/head dimensions";
        return false;
    }
    s.n_layer = nl;
    s.n_embd = static_cast<int64_t>(hidden);
    s.vocab_padded = s.vocab_unpadded = static_cast<int64_t>(vocab);
    s.context_length = static_cast<int64_t>(opt_num("max_position_embeddings", 32768.0));
    s.rms_eps = opt_num("rms_norm_eps", 1e-6);
    s.norm_eps = s.rms_eps;
    s.n_head = nh;
    s.n_head_kv.assign(static_cast<size_t>(nl), nkv);
    s.key_length = hdim;
    s.value_length = hdim;
    s.rope_dims = hdim;
    s.rope_base = opt_num("rope_theta", 10000.0);
    s.recurrent.assign(static_cast<size_t>(nl), false);
    s.swa.assign(static_cast<size_t>(nl), false);
    s.n_dense_lead = static_cast<int64_t>(opt_num("first_k_dense_replace", 0.0));
    s.n_ff = static_cast<int64_t>(dff);
    s.n_expert = static_cast<int64_t>(nexp);
    s.n_expert_used = static_cast<int64_t>(kexp);
    s.n_ff_exp = static_cast<int64_t>(eff);
    s.n_expert_shared = static_cast<int64_t>(opt_num("n_shared_experts", 0.0));
    s.n_ff_shexp = s.n_expert_shared > 0 ? s.n_expert_shared * s.n_ff_exp : 0;
    s.gating = ExpertGating::Softmax;
    s.expert_weights_norm = opt_bool("norm_topk_prob", false);
    s.routed_scaling_factor = opt_num("routed_scaling_factor", 1.0);
    s.shared_expert_gated = false;
    if (s.n_dense_lead < 0 || s.n_dense_lead >= s.n_layer || (s.n_dense_lead > 0 && s.n_ff <= 0) ||
        s.n_expert <= 0 || s.n_expert_used <= 0 || s.n_expert_used > s.n_expert || s.n_ff_exp <= 0) {
        err = "deepseek_v2 config.json: invalid dense/MoE dimensions";
        return false;
    }
    return true;
}

/// True when `path` is a directory containing `config.json` for a non-MLA DeepSeek-V2 model
/// (e.g. `UnlimitedSVGForCausalLM` or `DeepseekV2ForCausalLM` with `use_mla=false`) and at least one `.safetensors`.
inline bool is_deepseek_v2_safetensors_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path cfg_path = fs::path(path) / "config.json";
    if (!fs::is_regular_file(cfg_path, ec)) return false;
    bool has_st = false;
    for (const auto& e : fs::directory_iterator(path, ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") {
            has_st = true;
            break;
        }
    }
    if (!has_st) return false;
    std::ifstream f(cfg_path, std::ios::binary);
    if (!f) return false;
    const std::string cfg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string archs;
    if (!core::ernie5_5::json_top_value(cfg, "architectures", archs)) return false;
    if (archs.find("UnlimitedSVGForCausalLM") == std::string::npos &&
        archs.find("DeepseekV2ForCausalLM") == std::string::npos)
        return false;
    std::string mla;
    if (core::ernie5_5::json_top_value(cfg, "use_mla", mla) && mla == "true") return false;
    return true;
}

/// Populates `ModelSpec` from a Suzume Hugging Face `config.json` string (`summerAIO/Suzume-1Bv0`).
inline bool read_suzume_config_json(const std::string& cfg, ModelSpec& s, std::string& err) {
    s = ModelSpec{};
    s.arch = ModelArch::Suzume;
    s.arch_name = "suzume";
    auto req_num = [&](const std::string& src, const char* key, double& out) -> bool {
        std::string v;
        if (!core::ernie5_5::json_top_value(src, key, v)) {
            err = std::string("suzume config.json: missing ") + key;
            return false;
        }
        try {
            out = std::stod(v);
        } catch (...) {
            err = std::string("suzume config.json: invalid ") + key + "=" + v;
            return false;
        }
        return true;
    };
    auto opt_num = [&](const std::string& src, const char* key, double dflt) -> double {
        std::string v;
        if (!core::ernie5_5::json_top_value(src, key, v)) return dflt;
        try { return std::stod(v); } catch (...) { return dflt; }
    };
    auto opt_bool = [&](const std::string& src, const char* key, bool dflt) -> bool {
        std::string v;
        if (!core::ernie5_5::json_top_value(src, key, v)) return dflt;
        if (v == "true") return true;
        if (v == "false") return false;
        return dflt;
    };

    double n_layer = 0, hidden = 0, vocab = 0, heads = 0, kv_heads = 0, dff = 0;
    if (!req_num(cfg, "num_hidden_layers", n_layer) || !req_num(cfg, "hidden_size", hidden) ||
        !req_num(cfg, "vocab_size", vocab) || !req_num(cfg, "num_attention_heads", heads) ||
        !req_num(cfg, "intermediate_size", dff))
        return false;
    kv_heads = opt_num(cfg, "num_key_value_heads", heads);
    const int64_t nl = static_cast<int64_t>(n_layer);
    const int64_t nh = static_cast<int64_t>(heads);
    const int64_t nkv = static_cast<int64_t>(kv_heads);
    const int64_t hd = nh > 0 ? static_cast<int64_t>(hidden) / nh : 0;
    if (nl <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || static_cast<int64_t>(hidden) != nh * hd || nh % nkv != 0) {
        err = "suzume config.json: invalid layer/head dimensions";
        return false;
    }

    s.n_layer = nl;
    s.n_embd = static_cast<int64_t>(hidden);
    s.vocab_padded = s.vocab_unpadded = static_cast<int64_t>(vocab);
    s.n_ff = static_cast<int64_t>(dff);
    s.context_length = static_cast<int64_t>(opt_num(cfg, "max_position_embeddings", 262144.0));
    s.rms_eps = opt_num(cfg, "rms_norm_eps", 1e-6);
    s.norm_eps = s.rms_eps;
    s.n_head = nh;
    s.key_length = hd;
    s.value_length = hd;
    s.rope_dims = hd;
    s.rope_base = opt_num(cfg, "rope_base", 10000.0);
    s.rope_base_swa = s.rope_base;
    s.swa_window = static_cast<int64_t>(opt_num(cfg, "window_size", 512.0));
    s.suzume_banks = static_cast<int64_t>(opt_num(cfg, "banks", 8.0));
    s.suzume_reservoir_dim = static_cast<int64_t>(opt_num(cfg, "reservoir_dim", 512.0));
    s.suzume_tie_word_embeddings = opt_bool(cfg, "tie_word_embeddings", false);
    s.suzume_bos_token_id = static_cast<int32_t>(opt_num(cfg, "bos_token_id", 2.0));
    s.suzume_eos_token_id = static_cast<int32_t>(opt_num(cfg, "eos_token_id", 3.0));
    s.suzume_pad_token_id = static_cast<int32_t>(opt_num(cfg, "pad_token_id", 0.0));
    if (s.n_ff <= 0 || s.vocab_padded <= 0 || s.context_length <= 0 || s.swa_window <= 0 ||
        s.suzume_banks <= 0 || s.suzume_reservoir_dim <= 0) {
        err = "suzume config.json: invalid ffn, vocab, window_size, or reservoir dimensions";
        return false;
    }

    s.suzume_attn_layers.assign(static_cast<size_t>(nl), false);
    std::string al_raw;
    if (core::ernie5_5::json_top_value(cfg, "attn_layers", al_raw) && al_raw != "null") {
        for (char& ch : al_raw)
            if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
        std::istringstream iss(al_raw);
        for (int64_t idx = 0; iss >> idx;) {
            if (idx < 0 || idx >= nl) {
                err = "suzume config.json: attn_layers index out of range: " + std::to_string(idx);
                return false;
            }
            s.suzume_attn_layers[static_cast<size_t>(idx)] = true;
        }
    } else {
        for (int64_t i = 2; i < nl; i += 3) s.suzume_attn_layers[static_cast<size_t>(i)] = true;
    }
    s.n_head_kv.assign(static_cast<size_t>(nl), 0);
    s.recurrent.assign(static_cast<size_t>(nl), false);
    s.swa.assign(static_cast<size_t>(nl), false);
    for (int64_t i = 0; i < nl; ++i) {
        if (s.suzume_attn_layers[static_cast<size_t>(i)]) {
            s.n_head_kv[static_cast<size_t>(i)] = nkv;
            s.swa[static_cast<size_t>(i)] = true;
        } else {
            s.recurrent[static_cast<size_t>(i)] = true;
        }
    }

    std::string archs;
    const bool has_archs = core::ernie5_5::json_top_value(cfg, "architectures", archs);
    s.suzume_has_binding = has_archs && archs.find("SuzumeBindingForCausalLM") != std::string::npos;

    std::string sda_raw;
    if (core::ernie5_5::json_top_value(cfg, "sda_memory", sda_raw) && !sda_raw.empty() && sda_raw[0] == '{') {
        s.suzume_has_sda = true;
        s.suzume_sda_key_dim = static_cast<int64_t>(opt_num(sda_raw, "key_dim", 64.0));
        s.suzume_sda_value_dim = static_cast<int64_t>(opt_num(sda_raw, "value_dim", 128.0));
        s.suzume_sda_capacity = static_cast<int64_t>(opt_num(sda_raw, "capacity", 256.0));
        s.suzume_sda_block_size = static_cast<int64_t>(opt_num(sda_raw, "block_size", 32.0));
        s.suzume_sda_seed = static_cast<int64_t>(opt_num(sda_raw, "seed", 713.0));
        s.suzume_sda_beta = opt_num(sda_raw, "beta", 0.25);
        if (s.suzume_sda_key_dim < 1 || s.suzume_sda_value_dim < 1 || s.suzume_sda_block_size < 1 ||
            s.suzume_sda_capacity < 0 || !(s.suzume_sda_beta > 0.0 && s.suzume_sda_beta <= 1.0)) {
            err = "suzume config.json: invalid sda_memory parameters";
            return false;
        }
    } else if (has_archs && (archs.find("SuzumeSDAForCausalLM") != std::string::npos || s.suzume_has_binding)) {
        err = "suzume config.json: missing sda_memory object";
        return false;
    }
    return true;
}

/// True when `path` is a directory containing `config.json` with `model_type == "suzume"` (or Suzume architecture)
/// and at least one `.safetensors` file.
inline bool is_suzume_safetensors_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path cfg_path = fs::path(path) / "config.json";
    if (!fs::is_regular_file(cfg_path, ec)) return false;
    bool has_st = false;
    for (const auto& e : fs::directory_iterator(path, ec)) {
        if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") {
            has_st = true;
            break;
        }
    }
    if (!has_st) return false;
    std::ifstream f(cfg_path, std::ios::binary);
    if (!f) return false;
    const std::string cfg((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::string mtype;
    if (core::ernie5_5::json_top_value(cfg, "model_type", mtype) && mtype == "suzume") return true;
    std::string archs;
    return core::ernie5_5::json_top_value(cfg, "architectures", archs) &&
           (archs.find("SuzumeBindingForCausalLM") != std::string::npos ||
            archs.find("SuzumeSDAForCausalLM") != std::string::npos ||
            archs.find("SuzumeLongForCausalLM") != std::string::npos ||
            archs.find("SuzumeForCausalLM") != std::string::npos);
}

}  // namespace strata
