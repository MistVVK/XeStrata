// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/layout.cpp - the shape checks.  See the header for why this exists.
#include "strata/core/layout.hpp"

#include "strata/artifact/model_spec.hpp"

#include <cstdio>

namespace strata::core {
namespace {

/// A required 2-D shape.  `ne0` is the CONTIGUOUS axis, matching the manifest and `s_gemv`'s convention
/// (`y[o] = sum_i x[i]*W[i][o]`, row o contiguous of length ne0).
struct Want2 {
    const char* suffix;
    int64_t ne0;
    int64_t ne1;
    bool qsa_only;
    bool gdn_only;
};

/// A required element count and ENGINE FORM for a 1-D tensor.
///
/// `kind` is not decoration.  The engine form of a 1-D tensor is whatever `WeightKind` the loader applied -
/// `F32` copies 4 B/elem, `Bf16InF32` re-rounds to 2 - and a consumer that casts either one to `const float*`
/// reads 2x its length.  **THAT IS NOT HYPOTHETICAL: `ffn_gate_inp_shexp.weight` is BF16, so the arena holds
/// 5120 B for 2560 elements, and `shared_expert` read it as f32.  Every one of the 2560 MoE outputs came out
/// non-finite** - a wrong answer loud enough to notice, which is the lucky version.  Reading 5120 B past the
/// end of a tensor inside a 4.5 GiB arena does not fault, so the same mistake on a tensor followed by
/// plausible bytes would have produced plausible logits.
struct Want1 {
    const char* suffix;
    int64_t elements;
    WeightKind kind;
    bool qsa_only;
    bool gdn_only;
};

bool fail(std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got,
          int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld",
                  (long long) v.layer(), v.name(suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

bool check_one(const WeightTable& t, const ModelGeometry& g, int64_t layer, std::string& err) {
    const LayerView v(t, layer);
    const bool qsa = is_qsa_layer(g, layer);

    // ---- the 2-D tensor set, per layer family
    const Want2 want2[] = {
        // gated residual, EVERY layer - `gr_read` takes w_down (hc_lr, hc_dim) and w_up (hc_lr, hc_dim)
        // after its own transpose, so the pack's orientation is [hc_dim, hc_lr] and [hc_lr, hc_dim].
        {"hc_attn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_attn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_attn_inject.weight", g.hc_dim(), g.hc, false, false},
        {"hc_ffn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_ffn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_ffn_inject.weight", g.hc_dim(), g.hc, false, false},
        // MoE, EVERY layer
        {"ffn_gate_inp.weight", g.n_embd, g.n_expert, false, false},
        {"ffn_gate_shexp.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_up_shexp.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_down_shexp.weight", g.n_ff, g.n_embd, false, false},
        // GDN only
        {"attn_qkv.weight", g.n_embd, g.ssm_conv_channels, false, true},
        {"attn_gate.weight", g.n_embd, g.ssm_value_dim, false, true},
        {"ssm_out.weight", g.ssm_value_dim, g.n_embd, false, true},
        {"ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, false, true},
        {"ssm_alpha.weight", g.n_embd, g.ssm_v_heads, false, true},
        {"ssm_beta.weight", g.n_embd, g.ssm_v_heads, false, true},
        // QSA only
        {"attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, true, false},
        {"attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_output.weight", g.n_head * g.head_dim, g.n_embd, true, false},
        // THE INDEXER.  `q_proj` is the QUERY count and `k_proj` is the KEY width, and they are different
        // numbers - conflating them is what made the planner's indexer term 4x too big in round 194.
        {"indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, true, false},
        {"indexer.k_proj.weight", g.n_embd, g.idx_key_dim, true, false},
    };
    for (const Want2& w : want2) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->ne0 != w.ne0) return fail(err, v, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, v, w.suffix, "ne1", r->ne1, w.ne1);
    }

    // ---- the 1-D set.  EVERY ONE OF THESE IS `F32` EXCEPT the shared expert's scalar gate, which is BF16 -
    // and that single exception is the one a reader would not guess, so it is written down rather than
    // inferred from the tensor count.
    const Want1 want1[] = {
        {"hc_attn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"hc_ffn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"ffn_gate_inp_shexp.weight", g.n_embd, WeightKind::Bf16InF32, false, false},
        {"ssm_a", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_dt.bias", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_norm.weight", g.ssm_state_size, WeightKind::F32, false, true},
        {"attn_q_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"attn_k_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"indexer.q_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
        {"indexer.k_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
    };
    for (const Want1& w : want1) {
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->elements != w.elements) return fail(err, v, w.suffix, "elements", r->elements, w.elements);
        if (r->kind != w.kind) {
            // The byte count is what makes this a REAL check and not a label: a 4 B/elem tensor holds
            // `elements * 4`, a 2 B/elem one holds `elements * 2`, and a consumer reading it as the wrong one
            // walks off the end.
            const uint64_t want_bytes = (uint64_t) w.elements *
                                        (w.kind == WeightKind::Bf16InF32 ? 2u : 4u);
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, v.name(w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, (int) w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace

std::string LayerView::name(const char* suffix) const {
    return "blk." + std::to_string(layer_) + "." + suffix;
}

bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err) {
    if (layer < 0 || layer >= g.n_layers) {
        err = "layer " + std::to_string(layer) + " is outside 0.." + std::to_string(g.n_layers - 1);
        return false;
    }
    return check_one(table, g, layer, err);
}

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    int64_t n_qsa = 0, n_gdn = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!check_one(table, g, l, err)) return false;
        if (is_qsa_layer(g, l)) {
            ++n_qsa;
        } else {
            ++n_gdn;
        }
    }
    // The split is derived twice over in `docs/semantics.md` - the interval and an explicit ratio array -
    // and both give 36 GDN and 12 QSA.  Counting them here is the check that the LAYER TYPE PREDICATE and
    // the pack agree, which no per-tensor shape check can see.
    if (n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld QSA / %lld GDN, the geometry says %lld / %lld",
                      (long long) n_qsa, (long long) n_gdn, (long long) g.n_qsa_layers(),
                      (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

bool geometry_from_spec(const strata::ModelSpec& s, ModelGeometry& g, std::string& err) {
    if (s.arch != strata::ModelArch::Qwen4Exp) {
        err = "architecture '" + s.arch_name + "': these layers are qwen4exp's";
        return false;
    }
    const ModelGeometry& d = kCompiledGeometry;
    // the full-attention layers' K/V heads: the first layer that is not recurrent
    int64_t head_kv = 0;
    for (int64_t l = 0; l < s.n_layer; ++l)
        if (!s.recurrent[(size_t) l]) { head_kv = s.n_head_kv[(size_t) l]; break; }
    // Fields held fixed across qwen4exp shapes (matching geometry_checks.hpp)
    struct Field {
        const char* key;
        int64_t file;
        int64_t want;
    };
    const Field fixed[] = {
        {"full_attention_interval", s.full_attention_interval, d.qsa_interval},
        {"ssm.state_size", s.ssm_d_state, d.ssm_state_size},
        {"ssm.group_count", s.ssm_n_group, d.ssm_k_heads},
        {"ssm.conv_kernel", s.ssm_d_conv, d.ssm_d_conv},
        {"attention.head_count_kv", head_kv, d.n_head_kv},
        {"attention.key_length", s.key_length, d.head_dim},
        {"attention.indexer.head_count", s.idx_n_head, d.idx_q_heads},
        {"attention.indexer.key_length", s.idx_key_length, d.idx_key_dim},
        {"hyper_connection.count", s.hc, d.hc},
    };
    for (const Field& f : fixed) {
        if (f.file == 0) continue;   // not written: the default stands
        if (f.file != f.want) {
            err = "qwen4exp." + std::string(f.key) + " is " + std::to_string(f.file) + ", the kernels require " +
                  std::to_string(f.want);
            return false;
        }
    }
    g = d;
    if (s.n_embd > 0) g.n_embd = s.n_embd;
    if (s.n_layer > 0) g.n_layers = s.n_layer;
    if (s.ssm_dt_rank > 0) g.ssm_v_heads = s.ssm_dt_rank;
    if (s.n_head > 0) g.n_head = s.n_head;
    if (s.hc_low_rank > 0) g.hc_lr = s.hc_low_rank;
    if (s.n_ff_exp > 0) g.n_ff = s.n_ff_exp;
    if (s.n_expert > 0) g.n_expert = s.n_expert;
    if (s.n_expert_used > 0) g.n_expert_used = s.n_expert_used;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;

    if (s.ssm_d_inner > 0 && s.ssm_d_inner != g.ssm_value_dim) {
        err = "qwen4exp.ssm.inner_size is " + std::to_string(s.ssm_d_inner) + ", expected " +
              std::to_string(g.ssm_value_dim);
        return false;
    }
    const bool valid_gr = (g.n_embd == 2560 && g.hc_lr == 320) || (g.n_embd == 2048 && g.hc_lr == 256);
    if (!valid_gr) {
        err = "qwen4exp: unsupported (embedding_length, hyper_connection.low_rank) = (" + std::to_string(g.n_embd) +
              ", " + std::to_string(g.hc_lr) + "); supported pairs are (2560, 320) and (2048, 256)";
        return false;
    }
    if (g.n_layers <= 0 || g.n_layers % g.qsa_interval != 0) {
        err = "qwen4exp.block_count (trunk " + std::to_string(g.n_layers) + ") must be a positive multiple of " +
              std::to_string(g.qsa_interval);
        return false;
    }
    if (g.ssm_v_heads != 32 && g.ssm_v_heads != 48) {
        err = "qwen4exp.ssm.time_step_rank is " + std::to_string(g.ssm_v_heads) + ", supported values are 32 and 48";
        return false;
    }
    if (g.n_head <= 0 || g.n_head % g.n_head_kv != 0 || g.n_head / g.n_head_kv > 16) {
        err = "qwen4exp.attention.head_count " + std::to_string(g.n_head) + " is not compatible with head_count_kv " +
              std::to_string(g.n_head_kv);
        return false;
    }
    if (g.n_ff != 512 && g.n_ff != 640) {
        err = "qwen4exp.expert_feed_forward_length is " + std::to_string(g.n_ff) + ", supported values are 512 and 640";
        return false;
    }
    if (g.n_expert <= 0 || g.n_expert % 32 != 0 || g.n_expert > 512) {
        err = "qwen4exp.expert_count is " + std::to_string(g.n_expert) + ", must be a multiple of 32 in 32..512";
        return false;
    }
    if (g.n_expert_used <= 0 || g.n_expert_used > 16 || g.n_expert_used > g.n_expert) {
        err = "qwen4exp.expert_used_count is " + std::to_string(g.n_expert_used) + ", unsupported";
        return false;
    }
    return true;
}

}  // namespace strata::core
