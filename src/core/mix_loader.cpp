// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/mix_loader.cpp - MIX1 v1 container loader and heterogeneous-form MoE runner for qwen4exp.
#include "strata/core/mix_loader.hpp"

#include "strata/artifact/model_spec.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/core/device.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/platform/env.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <tuple>
#include <utility>

namespace strata::core {
namespace {

// Parse XESTRATA_MIX_MAPPED_OVERFLOW: -1 = auto, 0 = off, 1 = T==1 only, 8 = T<=8.
int parse_mix_mapped_overflow_env() noexcept {
    const char* v = strata::env_get("MIX_MAPPED_OVERFLOW");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) return -1;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "no") == 0) {
        return 0;
    }
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "8") == 0 || std::strcmp(v, "all") == 0 || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "yes") == 0) {
        return 8;
    }
    return -1;
}

constexpr const char* kHfPfx = "model.language_model.";
constexpr uint64_t kAlign = 256u;

inline uint64_t align_up(uint64_t v, uint64_t a = kAlign) noexcept { return (v + a - 1u) / a * a; }

struct FormKey {
    uint32_t family = 0;
    uint32_t kind = 0;
    uint32_t scale = 0;
    int bits = 0;
    int g = 1;
    int state_bits = 0;
    int run_rows = 0;
    bool rotated = false;
    int fwht_block = 0;
    uint32_t mad_a = 0;
    uint32_t mad_b = 0;
    std::array<uint32_t, 4> mad_a_g = {0u, 0u, 0u, 0u};
    std::array<uint32_t, 4> mad_b_g = {0u, 0u, 0u, 0u};
    uint64_t xform_id = 0;
    bool has_col_factor = false;

    bool operator<(const FormKey& o) const noexcept {
        return std::tie(family, kind, scale, bits, g, state_bits, run_rows, rotated, fwht_block, mad_a, mad_b,
                        mad_a_g, mad_b_g, xform_id, has_col_factor) <
               std::tie(o.family, o.kind, o.scale, o.bits, o.g, o.state_bits, o.run_rows, o.rotated, o.fwht_block,
                        o.mad_a, o.mad_b, o.mad_a_g, o.mad_b_g, o.xform_id, o.has_col_factor);
    }
};

FormKey make_form_key(const strata::kernels::iqr::Form& f, bool has_col_factor) noexcept {
    FormKey k;
    k.family = static_cast<uint32_t>(f.family);
    k.kind = static_cast<uint32_t>(f.kind);
    k.scale = static_cast<uint32_t>(f.scale);
    k.bits = f.bits;
    k.g = f.g;
    k.state_bits = f.state_bits;
    k.run_rows = f.run_rows;
    k.rotated = f.rotated;
    k.fwht_block = f.fwht_block;
    k.mad_a = f.mad_a;
    k.mad_b = f.mad_b;
    for (int j = 0; j < 4; ++j) {
        k.mad_a_g[static_cast<size_t>(j)] = (j < f.g) ? f.mad_a_g[j] : 0u;
        k.mad_b_g[static_cast<size_t>(j)] = (j < f.g) ? f.mad_b_g[j] : 0u;
    }
    k.xform_id = f.xform_id;
    k.has_col_factor = has_col_factor;
    return k;
}

enum class V2XformGroup : int {
    None = -1,
    AttnIn = 0,
    GdnOut = 1,
    QsaOut = 2,
    MlpIn = 3,
    SharedDn = 4,
    MoeDn = 5,
    Count = 6,
};

constexpr const char* kV2XformGroupNames[6] = {"attn_in", "gdn_out", "qsa_out", "mlp_in", "shared_dn", "moe_dn"};

V2XformGroup parse_v2_xform_group_name(std::string_view sv) noexcept {
    for (int i = 0; i < 6; ++i) {
        if (sv == kV2XformGroupNames[i]) return static_cast<V2XformGroup>(i);
    }
    return V2XformGroup::None;
}

V2XformGroup v2_group_for_dense_suffix(std::string_view suffix, bool is_qsa) noexcept {
    if (!is_qsa) {
        if (suffix == "linear_attn.in_proj_qkv.weight" || suffix == "linear_attn.in_proj_z.weight") {
            return V2XformGroup::AttnIn;
        }
        if (suffix == "linear_attn.out_proj.weight") return V2XformGroup::GdnOut;
    } else {
        if (suffix == "self_attn.q_proj.weight" || suffix == "self_attn.k_proj.weight" ||
            suffix == "self_attn.v_proj.weight") {
            return V2XformGroup::AttnIn;
        }
        if (suffix == "self_attn.o_proj.weight") return V2XformGroup::QsaOut;
    }
    if (suffix == "mlp.shared_expert.gate_proj.weight" || suffix == "mlp.shared_expert.up_proj.weight") {
        return V2XformGroup::MlpIn;
    }
    if (suffix == "mlp.shared_expert.down_proj.weight") return V2XformGroup::SharedDn;
    return V2XformGroup::None;
}

struct V2XformContentKey {
    int K = 0;
    int B = 0;
    std::vector<uint8_t> smooth_raw;
    std::vector<uint8_t> sign_raw;

    bool operator<(const V2XformContentKey& o) const noexcept {
        if (K != o.K) return K < o.K;
        if (B != o.B) return B < o.B;
        if (smooth_raw != o.smooth_raw) return smooth_raw < o.smooth_raw;
        return sign_raw < o.sign_raw;
    }
};

int64_t entry_elements(const strata::rad::RadFileEntry& e) noexcept {
    if (e.rank == 0) return 0;
    int64_t n = 1;
    for (uint32_t i = 0; i < e.rank; ++i) n *= e.shape[i];
    return n;
}

bool read_plain_as_f32(const strata::rad::RadReader& rd, const strata::rad::RadFileEntry& e, std::vector<float>& out,
                       bool add_one, bool neg_exp, std::string& err) {
    const strata::rad::RadEncoding& enc = rd.encoding(e);
    if (std::strcmp(enc.scheme, "plain") != 0 || enc.n_planes < 1) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " is not plain";
        return false;
    }
    const strata::rad::RadFilePlane* pl = nullptr;
    const strata::rad::RadEncPlane* ep = nullptr;
    const uint8_t* ptr = rd.find_plane(e, "codes", &pl, &ep);
    if (!ptr || !pl || !ep) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " missing plain codes plane";
        return false;
    }
    const int64_t n = entry_elements(e);
    if (n <= 0) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " has empty shape";
        return false;
    }
    out.resize(static_cast<size_t>(n));
    if (ep->dtype == strata::rad::kRadBf16) {
        if (pl->bytes < static_cast<uint64_t>(n) * 2u) {
            err = std::string("mix loader: truncated bf16 plane in ") + std::string(rd.entry_name(e));
            return false;
        }
        const auto* src = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; ++i) {
            float v = strata::kernels::f32_from_bf16(src[i]);
            if (add_one) v += 1.0f;
            if (neg_exp) v = -std::exp(v);
            out[static_cast<size_t>(i)] = v;
        }
        return true;
    }
    if (ep->dtype == strata::rad::kRadF32) {
        if (pl->bytes < static_cast<uint64_t>(n) * 4u) {
            err = std::string("mix loader: truncated f32 plane in ") + std::string(rd.entry_name(e));
            return false;
        }
        const auto* src = reinterpret_cast<const float*>(ptr);
        for (int64_t i = 0; i < n; ++i) {
            float v = src[i];
            if (add_one) v += 1.0f;
            if (neg_exp) v = -std::exp(v);
            out[static_cast<size_t>(i)] = v;
        }
        return true;
    }
    if (ep->dtype == strata::rad::kRadF16) {
        if (pl->bytes < static_cast<uint64_t>(n) * 2u) {
            err = std::string("mix loader: truncated f16 plane in ") + std::string(rd.entry_name(e));
            return false;
        }
        const auto* src = reinterpret_cast<const uint16_t*>(ptr);
        for (int64_t i = 0; i < n; ++i) {
            float v = strata::kernels::f32_from_f16(src[i]);
            if (add_one) v += 1.0f;
            if (neg_exp) v = -std::exp(v);
            out[static_cast<size_t>(i)] = v;
        }
        return true;
    }
    err = std::string("mix loader: unsupported plain dtype for ") + std::string(rd.entry_name(e));
    return false;
}

bool read_plain_as_bf16(const strata::rad::RadReader& rd, const strata::rad::RadFileEntry& e,
                        std::vector<uint16_t>& out, std::string& err) {
    const strata::rad::RadEncoding& enc = rd.encoding(e);
    if (std::strcmp(enc.scheme, "plain") != 0 || enc.n_planes < 1) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " is not plain";
        return false;
    }
    const strata::rad::RadFilePlane* pl = nullptr;
    const strata::rad::RadEncPlane* ep = nullptr;
    const uint8_t* ptr = rd.find_plane(e, "codes", &pl, &ep);
    if (!ptr || !pl || !ep) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " missing plain codes plane";
        return false;
    }
    const int64_t n = entry_elements(e);
    if (n <= 0) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " has empty shape";
        return false;
    }
    out.resize(static_cast<size_t>(n));
    if (ep->dtype == strata::rad::kRadBf16) {
        if (pl->bytes < static_cast<uint64_t>(n) * 2u) {
            err = std::string("mix loader: truncated bf16 plane in ") + std::string(rd.entry_name(e));
            return false;
        }
        std::memcpy(out.data(), ptr, static_cast<size_t>(n) * 2u);
        return true;
    }
    if (ep->dtype == strata::rad::kRadF32) {
        if (pl->bytes < static_cast<uint64_t>(n) * 4u) {
            err = std::string("mix loader: truncated f32 plane in ") + std::string(rd.entry_name(e));
            return false;
        }
        const auto* src = reinterpret_cast<const float*>(ptr);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = strata::kernels::bf16_from_f32(src[i]);
        return true;
    }
    err = std::string("mix loader: unsupported plain bf16 dtype for ") + std::string(rd.entry_name(e));
    return false;
}

bool read_plain_i64(const strata::rad::RadReader& rd, const strata::rad::RadFileEntry& e, std::vector<int64_t>& out,
                    std::string& err) {
    const strata::rad::RadEncoding& enc = rd.encoding(e);
    if (std::strcmp(enc.scheme, "plain") != 0 || enc.n_planes < 1) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " is not plain";
        return false;
    }
    const strata::rad::RadFilePlane* pl = nullptr;
    const strata::rad::RadEncPlane* ep = nullptr;
    const uint8_t* ptr = rd.find_plane(e, "codes", &pl, &ep);
    if (!ptr || !pl || !ep || ep->dtype != strata::rad::kRadI64) {
        err = std::string("mix loader: ") + std::string(rd.entry_name(e)) + " is not plain i64";
        return false;
    }
    const int64_t n = entry_elements(e);
    if (n <= 0 || pl->bytes < static_cast<uint64_t>(n) * 8u) {
        err = std::string("mix loader: truncated i64 plane in ") + std::string(rd.entry_name(e));
        return false;
    }
    out.resize(static_cast<size_t>(n));
    std::memcpy(out.data(), ptr, static_cast<size_t>(n) * 8u);
    return true;
}

bool read_geometry_from_reader(const strata::rad::RadReader& rd, ModelGeometry& g, int64_t& n_vocab,
                               strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, std::string& err) {
    if (!rd.is_mix()) {
        err = rd.path() + ": not a MIX1 v1 file";
        return false;
    }
    if (rd.arch_id() != "qwen4exp") {
        err = rd.path() + ": MIX1 arch_id is '" + std::string(rd.arch_id()) + "', expected 'qwen4exp'";
        return false;
    }

    int32_t max_layer = -1;
    for (size_t i = 0; i < rd.entry_count(); ++i) {
        const auto& e = rd.entry(i);
        if (e.layer > max_layer) max_layer = e.layer;
    }
    const int64_t n_layers = static_cast<int64_t>(max_layer) + 1;
    if (n_layers <= 0 || (n_layers % 4) != 0) {
        err = rd.path() + ": invalid MIX1 layer count " + std::to_string(n_layers);
        return false;
    }

    auto need_entry = [&](const std::string& name) -> const strata::rad::RadFileEntry* {
        const auto* e = rd.find(name);
        if (!e) err = rd.path() + ": missing required MIX1 entry '" + name + "'";
        return e;
    };

    const auto* e_emb = need_entry(std::string(kHfPfx) + "embed_tokens.weight");
    const auto* e_hcd = need_entry(std::string(kHfPfx) + "hyper_connection_mixer.input_mix_weight_down.weight");
    const auto* e_dt = need_entry(std::string(kHfPfx) + "layers.0.linear_attn.dt_bias");
    const auto* e_sn = need_entry(std::string(kHfPfx) + "layers.0.linear_attn.norm.weight");
    const auto* e_conv = need_entry(std::string(kHfPfx) + "layers.0.linear_attn.conv1d.weight");
    const auto* e_gate = need_entry(std::string(kHfPfx) + "layers.0.mlp.gate.weight");
    const auto* e_shg = need_entry(std::string(kHfPfx) + "layers.0.mlp.shared_expert.gate_proj.weight");
    const auto* e_qn = need_entry(std::string(kHfPfx) + "layers.3.self_attn.q_norm.weight");
    const auto* e_qp = need_entry(std::string(kHfPfx) + "layers.3.self_attn.q_proj.weight");
    const auto* e_kp = need_entry(std::string(kHfPfx) + "layers.3.self_attn.k_proj.weight");
    const auto* e_ikn = need_entry(std::string(kHfPfx) + "layers.3.self_attn.indexer.k_layernorm.weight");
    const auto* e_iqk = need_entry(std::string(kHfPfx) + "layers.3.self_attn.indexer.index_qk_proj.weight");
    if (!e_emb || !e_hcd || !e_dt || !e_sn || !e_conv || !e_gate || !e_shg || !e_qn || !e_qp || !e_kp || !e_ikn ||
        !e_iqk)
        return false;

    if (e_emb->rank != 2 || e_hcd->rank != 2 || e_gate->rank != 2 || e_shg->rank != 2 || e_qp->rank != 2 ||
        e_kp->rank != 2 || e_iqk->rank != 2) {
        err = rd.path() + ": unexpected tensor rank when deriving MIX1 geometry";
        return false;
    }

    n_vocab = e_emb->shape[0];
    const int64_t n_embd = e_emb->shape[1];
    const int64_t hc_lr = e_hcd->shape[0];
    const int64_t hc_dim = e_hcd->shape[1];
    if (n_embd <= 0 || hc_dim <= 0 || (hc_dim % n_embd) != 0) {
        err = rd.path() + ": invalid hyper-connection shape";
        return false;
    }
    const int64_t hc = hc_dim / n_embd;
    const int64_t ssm_v_heads = e_dt->shape[0];
    const int64_t ssm_state_size = e_sn->shape[0];
    const int64_t ssm_conv_channels = e_conv->shape[0];
    const int64_t ssm_d_conv = e_conv->rank >= 2 ? e_conv->shape[e_conv->rank - 1] : 0;
    if (ssm_state_size <= 0 || ssm_conv_channels <= ssm_state_size * ssm_v_heads ||
        ((ssm_conv_channels - ssm_state_size * ssm_v_heads) % (2 * ssm_state_size)) != 0) {
        err = rd.path() + ": invalid GDN conv/state dimensions";
        return false;
    }
    const int64_t ssm_k_heads = (ssm_conv_channels - ssm_state_size * ssm_v_heads) / (2 * ssm_state_size);
    const int64_t n_expert = e_gate->shape[0];
    const int64_t n_ff = e_shg->shape[0];
    const int64_t head_dim = e_qn->shape[0];
    if (head_dim <= 0 || (e_qp->shape[0] % (2 * head_dim)) != 0 || (e_kp->shape[0] % head_dim) != 0) {
        err = rd.path() + ": invalid QSA head dimensions";
        return false;
    }
    const int64_t n_head = e_qp->shape[0] / (2 * head_dim);
    const int64_t n_head_kv = e_kp->shape[0] / head_dim;
    const int64_t idx_key_dim = e_ikn->shape[0];
    if (idx_key_dim <= 0 || (e_iqk->shape[0] % idx_key_dim) != 0 || e_iqk->shape[0] / idx_key_dim < 2) {
        err = rd.path() + ": invalid QSA indexer dimensions";
        return false;
    }
    const int64_t idx_q_heads = e_iqk->shape[0] / idx_key_dim - 1;

    int64_t n_expert_used = 0;
    if (!rd.get_i("qwen4exp.expert_used_count", n_expert_used) || n_expert_used <= 0) {
        n_expert_used = (n_expert == 512 && n_embd == 2560) ? 10 : 8;
    }

    strata::ModelSpec spec;
    spec.arch = strata::ModelArch::Qwen4Exp;
    spec.arch_name = "qwen4exp";
    spec.n_layer = n_layers;
    spec.n_embd = n_embd;
    spec.n_head = n_head;
    spec.key_length = head_dim;
    spec.full_attention_interval = 4;
    spec.ssm_d_conv = ssm_d_conv;
    spec.ssm_d_inner = ssm_state_size * ssm_v_heads;
    spec.ssm_d_state = ssm_state_size;
    spec.ssm_n_group = ssm_k_heads;
    spec.ssm_dt_rank = ssm_v_heads;
    spec.idx_n_head = idx_q_heads;
    spec.idx_key_length = idx_key_dim;
    spec.hc = hc;
    spec.hc_low_rank = hc_lr;
    spec.n_ff_exp = n_ff;
    spec.n_expert = n_expert;
    spec.n_expert_used = n_expert_used;
    spec.recurrent.resize(static_cast<size_t>(n_layers), true);
    spec.n_head_kv.resize(static_cast<size_t>(n_layers), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        const bool qsa = ((l + 1) % 4) == 0;
        spec.recurrent[static_cast<size_t>(l)] = !qsa;
        spec.n_head_kv[static_cast<size_t>(l)] = qsa ? n_head_kv : 0;
    }

    if (!geometry_from_spec(spec, g, err)) return false;

    // Optional I64 PLE hash buffers carried in MIX1 globals: cross-check if caller already read external PLE GGUF,
    // otherwise populate `ple_consts`.
    const std::string ple_pfx = std::string(kHfPfx) + "layers.1.ple.ple_embedding.";
    const auto* e_mult = rd.find(ple_pfx + "layer_multipliers");
    const auto* e_off = rd.find(ple_pfx + "ngram_heads_offsets");
    const auto* e_mod = rd.find(ple_pfx + "ngram_heads_vocab_sizes");
    if (e_mult && e_off && e_mod) {
        std::vector<int64_t> mult, off, mod;
        if (!read_plain_i64(rd, *e_mult, mult, err) || !read_plain_i64(rd, *e_off, off, err) ||
            !read_plain_i64(rd, *e_mod, mod, err))
            return false;
        if (mult.size() != strata::kernels::NGRAM_SIZE || off.size() != strata::kernels::PLE_N_HEADS ||
            mod.size() != strata::kernels::PLE_N_HEADS) {
            err = rd.path() + ": PLE hash buffers have unexpected lengths";
            return false;
        }
        if (has_ple_consts) {
            for (int m = 0; m < strata::kernels::NGRAM_SIZE; ++m) {
                if (ple_consts.mult[m] != static_cast<uint64_t>(mult[static_cast<size_t>(m)])) {
                    err = rd.path() + ": PLE multiplier in MIX1 disagrees with --ple-gguf at index " +
                          std::to_string(m);
                    return false;
                }
            }
            for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
                if (ple_consts.offset[h] != static_cast<uint64_t>(off[static_cast<size_t>(h)]) ||
                    ple_consts.vocab[h] != static_cast<uint64_t>(mod[static_cast<size_t>(h)])) {
                    err = rd.path() + ": PLE hash constants in MIX1 disagree with --ple-gguf at head " +
                          std::to_string(h);
                    return false;
                }
            }
        } else {
            for (int m = 0; m < strata::kernels::NGRAM_SIZE; ++m) {
                ple_consts.mult[m] = static_cast<uint64_t>(mult[static_cast<size_t>(m)]);
            }
            for (int h = 0; h < strata::kernels::PLE_N_HEADS; ++h) {
                ple_consts.offset[h] = static_cast<uint64_t>(off[static_cast<size_t>(h)]);
                ple_consts.vocab[h] = static_cast<uint64_t>(mod[static_cast<size_t>(h)]);
            }
            if (int64_t eos = 0; rd.get_i("qwen4exp.ple.eos_id", eos) && eos >= 0) {
                ple_consts.eos_token_id = static_cast<int32_t>(eos);
            } else if (rd.vocab() && rd.vocab().hdr->eos >= 0) {
                ple_consts.eos_token_id = rd.vocab().hdr->eos;
            }
            has_ple_consts = true;
        }
    }

    return true;
}

struct PlainUpload {
    std::string dst_name;
    WeightKind kind = WeightKind::F32;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t elements = 0;
    std::vector<uint8_t> bytes;
    uint64_t offset = 0;
};

struct SlicedCanonicalHolder {
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scale;
    std::vector<uint8_t> scale2;
    std::vector<float> col_factor;
    std::vector<uint8_t> zero;
};

bool slice_canonical_planes(const strata::kernels::iqr::Form& f, int full_rows, int full_cols,
                            const strata::kernels::iqr::CanonicalPlanes& src,
                            const std::vector<ShardRange>& row_ranges, const std::vector<ShardRange>& col_ranges,
                            int& out_rows, int& out_cols, strata::kernels::iqr::CanonicalPlanes& out_planes,
                            SlicedCanonicalHolder& hold, std::string& err) {
    namespace iqr = strata::kernels::iqr;
    const std::vector<ShardRange> rr = row_ranges.empty() ? std::vector<ShardRange>{{0, full_rows}} : row_ranges;
    const std::vector<ShardRange> cr = col_ranges.empty() ? std::vector<ShardRange>{{0, full_cols}} : col_ranges;

    const int64_t o_align = iqr::is_trellis(f.kind) ? std::max(f.run_rows, iqr::kTileRows) : iqr::kTileRows;
    uint64_t i_align = static_cast<uint64_t>(iqr::kBlockK);
    if (f.has_256_group() && !checked_lcm_u64(i_align, 256u, i_align)) {
        err = "mix TP: I-alignment overflow";
        return false;
    }
    if (f.fwht_block > 0 && !checked_lcm_u64(i_align, static_cast<uint64_t>(f.fwht_block), i_align)) {
        err = "mix TP: fwht_block I-alignment overflow";
        return false;
    }

    int64_t nr = 0, nc = 0;
    for (const ShardRange& rg : rr) {
        if (rg.begin < 0 || rg.len <= 0 || rg.begin > full_rows - rg.len ||
            (rg.begin % o_align) != 0 || (rg.len % o_align) != 0) {
            err = "mix TP: O-slice range [" + std::to_string(rg.begin) + ", +" + std::to_string(rg.len) +
                  ") unaligned to " + std::to_string(o_align) + " or out of bounds";
            return false;
        }
        nr += rg.len;
    }
    for (const ShardRange& cg : cr) {
        if (cg.begin < 0 || cg.len <= 0 || cg.begin > full_cols - cg.len ||
            (static_cast<uint64_t>(cg.begin) % i_align) != 0 || (static_cast<uint64_t>(cg.len) % i_align) != 0) {
            err = "mix TP: I-slice range [" + std::to_string(cg.begin) + ", +" + std::to_string(cg.len) +
                  ") unaligned to " + std::to_string(i_align) + " or out of bounds";
            return false;
        }
        nc += cg.len;
    }
    out_rows = static_cast<int>(nr);
    out_cols = static_cast<int>(nc);
    out_planes = src;

    const int full_nkb = full_cols / iqr::kBlockK;
    const int out_nkb = out_cols / iqr::kBlockK;

    // 1. Slice codes plane (all canonical layouts are plain row-major [rows, cols] or [rows/g, cols/128]).
    if (f.kind == iqr::Kind::SignedI8) {
        hold.codes.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(out_cols));
        uint8_t* dst = hold.codes.data();
        for (const ShardRange& rg : rr) {
            for (int64_t r = rg.begin; r < rg.begin + rg.len; ++r) {
                const uint8_t* srow = src.codes + static_cast<size_t>(r) * static_cast<size_t>(full_cols);
                for (const ShardRange& cg : cr) {
                    std::memcpy(dst, srow + cg.begin, static_cast<size_t>(cg.len));
                    dst += cg.len;
                }
            }
        }
    } else if (f.kind == iqr::Kind::TrellisMadG) {
        const int g_step = std::max(1, f.g);
        const size_t step_blk_b = static_cast<size_t>(iqr::kBlockK / 8) * static_cast<size_t>(f.bits);
        const size_t full_step_b = static_cast<size_t>(full_nkb) * step_blk_b;
        const size_t out_step_b = static_cast<size_t>(out_nkb) * step_blk_b;
        hold.codes.resize(static_cast<size_t>(out_rows / g_step) * out_step_b);
        uint8_t* dst = hold.codes.data();
        for (const ShardRange& rg : rr) {
            for (int64_t st = rg.begin / g_step; st < (rg.begin + rg.len) / g_step; ++st) {
                const uint8_t* srow = src.codes + static_cast<size_t>(st) * full_step_b;
                for (const ShardRange& cg : cr) {
                    const size_t kb0 = static_cast<size_t>(cg.begin / iqr::kBlockK);
                    const size_t kbl = static_cast<size_t>(cg.len / iqr::kBlockK);
                    std::memcpy(dst, srow + kb0 * step_blk_b, kbl * step_blk_b);
                    dst += kbl * step_blk_b;
                }
            }
        }
    } else {
        // Sub-byte row-major codes: each 128-K block is exact 16 * bits bytes.
        const size_t blk_b = static_cast<size_t>(iqr::kBlockK / 8) * static_cast<size_t>(f.bits);
        const size_t full_row_b = static_cast<size_t>(full_nkb) * blk_b;
        const size_t out_row_b = static_cast<size_t>(out_nkb) * blk_b;
        hold.codes.resize(static_cast<size_t>(out_rows) * out_row_b);
        uint8_t* dst = hold.codes.data();
        for (const ShardRange& rg : rr) {
            for (int64_t r = rg.begin; r < rg.begin + rg.len; ++r) {
                const uint8_t* srow = src.codes + static_cast<size_t>(r) * full_row_b;
                for (const ShardRange& cg : cr) {
                    const size_t kb0 = static_cast<size_t>(cg.begin / iqr::kBlockK);
                    const size_t kbl = static_cast<size_t>(cg.len / iqr::kBlockK);
                    std::memcpy(dst, srow + kb0 * blk_b, kbl * blk_b);
                    dst += kbl * blk_b;
                }
            }
        }
    }
    out_planes.codes = hold.codes.data();
    out_planes.codes_bytes = hold.codes.size();

    // 2. Slice scale / scale2 / col_factor planes.
    if (f.scale == iqr::ScaleKind::RowF32) {
        hold.scale.resize(static_cast<size_t>(out_rows) * sizeof(float));
        uint8_t* dst = hold.scale.data();
        for (const ShardRange& rg : rr) {
            std::memcpy(dst, src.scale + static_cast<size_t>(rg.begin) * sizeof(float),
                        static_cast<size_t>(rg.len) * sizeof(float));
            dst += static_cast<size_t>(rg.len) * sizeof(float);
        }
        out_planes.scale = hold.scale.data();
        out_planes.scale_bytes = hold.scale.size();
        if (src.col_factor != nullptr && src.col_factor_count > 0) {
            hold.col_factor.reserve(static_cast<size_t>(out_nkb));
            for (const ShardRange& cg : cr) {
                const size_t kb0 = static_cast<size_t>(cg.begin / iqr::kBlockK);
                const size_t kbl = static_cast<size_t>(cg.len / iqr::kBlockK);
                hold.col_factor.insert(hold.col_factor.end(), src.col_factor + kb0, src.col_factor + kb0 + kbl);
            }
            out_planes.col_factor = hold.col_factor.data();
            out_planes.col_factor_count = hold.col_factor.size();
        }
    } else if (f.scale == iqr::ScaleKind::Bf16Group128 || f.scale == iqr::ScaleKind::E4m3Group128TensorF32 ||
               f.scale == iqr::ScaleKind::E4m3Group128RowF32) {
        const size_t eb = (f.scale == iqr::ScaleKind::Bf16Group128) ? sizeof(uint16_t) : sizeof(uint8_t);
        hold.scale.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(out_nkb) * eb);
        uint8_t* dst = hold.scale.data();
        for (const ShardRange& rg : rr) {
            for (int64_t r = rg.begin; r < rg.begin + rg.len; ++r) {
                const uint8_t* srow = src.scale + static_cast<size_t>(r) * static_cast<size_t>(full_nkb) * eb;
                for (const ShardRange& cg : cr) {
                    const size_t kb0 = static_cast<size_t>(cg.begin / iqr::kBlockK);
                    const size_t kbl = static_cast<size_t>(cg.len / iqr::kBlockK);
                    std::memcpy(dst, srow + kb0 * eb, kbl * eb);
                    dst += kbl * eb;
                }
            }
        }
        out_planes.scale = hold.scale.data();
        out_planes.scale_bytes = hold.scale.size();
        if (f.scale == iqr::ScaleKind::E4m3Group128RowF32 && src.scale2 != nullptr) {
            const size_t s2b = src.scale2_is_bf16 ? sizeof(uint16_t) : sizeof(float);
            hold.scale2.resize(static_cast<size_t>(out_rows) * s2b);
            uint8_t* d2 = hold.scale2.data();
            for (const ShardRange& rg : rr) {
                std::memcpy(d2, src.scale2 + static_cast<size_t>(rg.begin) * s2b, static_cast<size_t>(rg.len) * s2b);
                d2 += static_cast<size_t>(rg.len) * s2b;
            }
            out_planes.scale2 = hold.scale2.data();
            out_planes.scale2_bytes = hold.scale2.size();
        }
    } else if (f.scale == iqr::ScaleKind::U8Group256RowBf16) {
        const int full_ng = full_cols / 256;
        const int out_ng = out_cols / 256;
        hold.scale.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(out_ng));
        uint8_t* dst = hold.scale.data();
        for (const ShardRange& rg : rr) {
            for (int64_t r = rg.begin; r < rg.begin + rg.len; ++r) {
                const uint8_t* srow = src.scale + static_cast<size_t>(r) * static_cast<size_t>(full_ng);
                for (const ShardRange& cg : cr) {
                    const size_t g0 = static_cast<size_t>(cg.begin / 256);
                    const size_t gl = static_cast<size_t>(cg.len / 256);
                    std::memcpy(dst, srow + g0, gl);
                    dst += gl;
                }
            }
        }
        out_planes.scale = hold.scale.data();
        out_planes.scale_bytes = hold.scale.size();
        if (src.scale2 != nullptr) {
            hold.scale2.resize(static_cast<size_t>(out_rows) * sizeof(uint16_t));
            uint8_t* d2 = hold.scale2.data();
            for (const ShardRange& rg : rr) {
                std::memcpy(d2, src.scale2 + static_cast<size_t>(rg.begin) * sizeof(uint16_t),
                            static_cast<size_t>(rg.len) * sizeof(uint16_t));
                d2 += static_cast<size_t>(rg.len) * sizeof(uint16_t);
            }
            out_planes.scale2 = hold.scale2.data();
            out_planes.scale2_bytes = hold.scale2.size();
        }
    }

    // 3. Slice optional Zero plane [rows, cols/128].
    if (f.kind == iqr::Kind::Zero && src.zero != nullptr) {
        hold.zero.resize(static_cast<size_t>(out_rows) * static_cast<size_t>(out_nkb));
        uint8_t* dz = hold.zero.data();
        for (const ShardRange& rg : rr) {
            for (int64_t r = rg.begin; r < rg.begin + rg.len; ++r) {
                const uint8_t* srow = src.zero + static_cast<size_t>(r) * static_cast<size_t>(full_nkb);
                for (const ShardRange& cg : cr) {
                    const size_t kb0 = static_cast<size_t>(cg.begin / iqr::kBlockK);
                    const size_t kbl = static_cast<size_t>(cg.len / iqr::kBlockK);
                    std::memcpy(dz, srow + kb0, kbl);
                    dz += kbl;
                }
            }
        }
        out_planes.zero = hold.zero.data();
    }
    return true;
}

struct DenseUpload {
    std::string dst_name;
    strata::kernels::iqr::Form form{};
    int rows = 0;
    int cols = 0;
    strata::kernels::iqr::CanonicalPlanes planes{};
    std::unique_ptr<SlicedCanonicalHolder> sliced_hold;
    size_t codes_bytes = 0;
    size_t scale_bytes = 0;
    size_t scale2_bytes = 0;
    size_t aux_bytes = 0;
    size_t chunk_idx = 0;
    uint64_t codes_off = 0;
    uint64_t scale_off = 0;
    uint64_t scale2_off = 0;
    uint64_t aux_off = 0;
    bool is_head = false;
    bool is_embed = false;
    bool on_host = false;
    const float* xform_smooth_inv = nullptr;
    const uint8_t* xform_sign = nullptr;
};

}  // namespace

MixLoader::~MixLoader() { release_all(); }

void MixLoader::release_all() noexcept {
    {
        std::string herr;
        (void) drain_and_close_helper(herr);
    }
    if (loaded_ || plain_arena_ || hc_plain_arena_ || hc_dense_ || xform_arena_ || embed_host_ || moe_scratch_ ||
        d_stream_slab_ || d_cpu_out_ || d_helper_out_ || copy_stream_ || decode_host_pin_ || !dense_arenas_.empty() ||
        !moe_vram_chunks_.empty() || !layers_.empty() || moe_cpu_pinned_) {
        strata::gpu::device_sync();
    }
    if (ev_slab_ready_) { strata::gpu::event_destroy(ev_slab_ready_); ev_slab_ready_ = nullptr; }
    if (ev_slab_done_) { strata::gpu::event_destroy(ev_slab_done_); ev_slab_done_ = nullptr; }
    if (ev_d2h_done_) { strata::gpu::event_destroy(ev_d2h_done_); ev_d2h_done_ = nullptr; }
    if (copy_stream_) { strata::gpu::stream_destroy(copy_stream_); copy_stream_ = nullptr; }
    prefetched_layer_ = -1;
    slab_busy_ = false;
    if (decode_host_pin_) { strata::gpu::free(decode_host_pin_); decode_host_pin_ = nullptr; decode_host_pin_bytes_ = 0; }
    hc_dense_.reset();
    for (auto& lay : layers_) {
        for (auto& p : lay.gpu_ptrs) {
            if (p.codes) strata::gpu::free(p.codes);
            if (p.scale) strata::gpu::free(p.scale);
            if (p.scale2) strata::gpu::free(p.scale2);
            if (p.aux) strata::gpu::free(p.aux);
        }
        if (lay.gpu_live_res_slot) strata::gpu::free(lay.gpu_live_res_slot);
        for (auto& p : lay.mapped_ptrs) {
            if (p.codes) strata::gpu::free(p.codes);
            if (p.scale) strata::gpu::free(p.scale);
            if (p.scale2) strata::gpu::free(p.scale2);
            if (p.aux) strata::gpu::free(p.aux);
        }
        for (auto& p : lay.stream_ptrs) {
            if (p.codes) strata::gpu::free(p.codes);
            if (p.scale) strata::gpu::free(p.scale);
            if (p.scale2) strata::gpu::free(p.scale2);
            if (p.aux) strata::gpu::free(p.aux);
        }
        if (lay.stream_live_res_slot) strata::gpu::free(lay.stream_live_res_slot);
    }
    layers_.clear();
    if (d_stream_slab_) { strata::gpu::free(d_stream_slab_); d_stream_slab_ = nullptr; d_stream_slab_bytes_ = 0; }
    if (d_cpu_out_) { strata::gpu::free(d_cpu_out_); d_cpu_out_ = nullptr; d_cpu_out_elems_ = 0; }
    if (d_helper_out_) { strata::gpu::free(d_helper_out_); d_helper_out_ = nullptr; d_helper_out_elems_ = 0; }
    if (moe_scratch_) { strata::gpu::free(moe_scratch_); moe_scratch_ = nullptr; moe_scratch_bytes_ = 0; }
    for (void* p : moe_vram_chunks_)
        if (p) strata::gpu::free(p);
    moe_vram_chunks_.clear();
    if (moe_cpu_pinned_) { strata::gpu::free(moe_cpu_pinned_); moe_cpu_pinned_ = nullptr; }
    if (iq_xq_) { strata::gpu::free(iq_xq_); iq_xq_ = nullptr; }
    if (iq_xs_) { strata::gpu::free(iq_xs_); iq_xs_ = nullptr; }
    for (void* p : dense_arenas_)
        if (p) strata::gpu::free(p);
    dense_arenas_.clear();
    if (embed_host_) { strata::gpu::free(embed_host_); embed_host_ = nullptr; embed_host_bytes_ = 0; }
    if (hc_plain_arena_) { strata::gpu::free(hc_plain_arena_); hc_plain_arena_ = nullptr; }
    if (plain_arena_) { strata::gpu::free(plain_arena_); plain_arena_ = nullptr; }
    if (xform_arena_) { strata::gpu::free(xform_arena_); xform_arena_ = nullptr; }
    xform_groups_.clear();
    xform_bytes_ = 0;
    dense_weights_.clear();
    moe_cpu_arena_.clear();
    plain_bytes_ = 0;
    dense_bytes_ = 0;
    embed_host_bytes_ = 0;
    moe_vram_bytes_ = 0;
    moe_cpu_bytes_ = 0;
    gpu_experts_ = 0;
    cpu_experts_ = 0;
    decode_mapped_max_t_ = 0;
    is_mix_v2_ = false;
    helper_active_ = false;
    overflow_meta_.clear();
    stage_lb_ = 0;
    stage_le_ = 0;
    loaded_ = false;
}

bool MixLoader::read_geometry(const std::string& path, ModelGeometry& g, int64_t& n_vocab,
                              strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, std::string& err) {
    strata::rad::RadReader rd;
    if (!rd.open(path, err)) return false;
    return read_geometry_from_reader(rd, g, n_vocab, ple_consts, has_ple_consts, err);
}

bool MixLoader::inspect_layout(const std::string& path, const ModelGeometry& g, MixLayoutStats& out, std::string& err) {
    out = MixLayoutStats{};
    strata::rad::RadReader rd;
    if (!rd.open(path, err)) return false;
    ModelGeometry rg{};
    int64_t nv = 0;
    strata::kernels::PleConsts pc{};
    bool has_pc = false;
    if (!read_geometry_from_reader(rd, rg, nv, pc, has_pc, err)) return false;

    const int64_t L = g.n_layers;
    const int64_t E = g.n_expert;
    out.layer_fixed_bytes.assign(static_cast<size_t>(L), 0u);
    out.expert_cost.assign(static_cast<size_t>(L * E), 0u);
    out.layer_expert_sum.assign(static_cast<size_t>(L), 0u);

    auto find_req = [&](const std::string& name) -> const strata::rad::RadFileEntry* {
        const auto* e = rd.find(name);
        if (!e) err = path + ": missing required MIX tensor '" + name + "'";
        return e;
    };
    namespace iqr = strata::kernels::iqr;
    auto iqr_bytes = [&](const std::string& hf_name, uint64_t& bytes_out) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        iqr::Form form{};
        int rows = 0, cols = 0;
        iqr::CanonicalPlanes planes{};
        std::string perr;
        if (!iqr::extract_canonical_planes(rd, *e, form, rows, cols, planes, &perr)) {
            err = path + ": " + hf_name + ": " + perr;
            return false;
        }
        const uint64_t cb = iqr::repacked_codes_bytes(form, rows, cols);
        const uint64_t sb = iqr::repacked_scale_bytes(form, rows, cols);
        const uint64_t s2b = (form.scale == iqr::ScaleKind::RowF32 && !planes.col_factor)
                                 ? 0u
                                 : iqr::repacked_scale2_bytes(form, rows, cols);
        const uint64_t ab = iqr::repacked_aux_bytes(form, rows, cols);
        bytes_out = align_up(cb) + align_up(sb) + align_up(s2b) + align_up(ab);
        return true;
    };

    // Global head & output_hc weights (last stage only) + device embed_tokens (last stage when --mtp is active).
    uint64_t head_iqr = 0;
    if (!iqr_bytes("lm_head.weight", head_iqr)) return false;
    out.last_only_bytes = head_iqr +
                          align_up(static_cast<uint64_t>(g.hc_dim()) * sizeof(float)) +
                          align_up(static_cast<uint64_t>(g.hc_dim() * g.hc_lr) * sizeof(uint16_t)) +
                          align_up(static_cast<uint64_t>(g.hc_lr * g.hc_dim()) * sizeof(uint16_t));
    if (!iqr_bytes(std::string(kHfPfx) + "embed_tokens.weight", out.device_embed_bytes)) return false;

    // Layer 1 PLE plain tensors (stage 0 when present).
    if (rd.find(std::string(kHfPfx) + "layers.1.ple.key_proj.weight") != nullptr) {
        out.first_only_bytes =
            align_up(static_cast<uint64_t>(g.n_embd * g.hc_dim()) * sizeof(uint16_t)) +
            align_up(static_cast<uint64_t>(g.n_embd * g.n_embd) * sizeof(uint16_t)) +
            3u * align_up(static_cast<uint64_t>(g.hc_dim()) * sizeof(float)) +
            align_up(static_cast<uint64_t>(strata::kernels::PLE_CONV_KERNEL * g.hc_dim()) * sizeof(uint16_t));
    }

    // Per-layer plain + dense IQR + MIX2 xform + MoE expert costs.
    const bool is_v2 = rd.is_mix_v2();
    for (int64_t l = 0; l < L; ++l) {
        const std::string hp = std::string(kHfPfx) + "layers." + std::to_string(l) + ".";
        const bool qsa = is_qsa_layer(g, l);
        uint64_t lb = 0;
        // Plain tensors per layer (mirrors open_and_load).
        lb += 2u * align_up(static_cast<uint64_t>(g.hc_dim()) * sizeof(float));
        lb += 4u * align_up(static_cast<uint64_t>(g.hc_dim() * g.hc_lr) * sizeof(uint16_t));
        lb += 2u * align_up(static_cast<uint64_t>(g.hc_dim() * g.hc) * sizeof(uint16_t));
        lb += align_up(static_cast<uint64_t>(g.n_embd * g.n_expert) * sizeof(uint16_t));
        lb += align_up(static_cast<uint64_t>(g.n_embd) * sizeof(uint16_t));
        if (!qsa) {
            lb += 2u * align_up(static_cast<uint64_t>(g.ssm_v_heads) * sizeof(float));
            lb += align_up(static_cast<uint64_t>(g.ssm_state_size) * sizeof(float));
            lb += align_up(static_cast<uint64_t>(g.ssm_d_conv * g.ssm_conv_channels) * sizeof(float));
            lb += 2u * align_up(static_cast<uint64_t>(g.n_embd * g.ssm_v_heads) * sizeof(uint16_t));
        } else {
            lb += 2u * align_up(static_cast<uint64_t>(g.head_dim) * sizeof(float));
            lb += 2u * align_up(static_cast<uint64_t>(g.idx_key_dim) * sizeof(float));
            lb += align_up(static_cast<uint64_t>(g.idx_q_heads * g.idx_key_dim * g.n_embd) * sizeof(uint16_t));
            lb += align_up(static_cast<uint64_t>(g.idx_key_dim * g.n_embd) * sizeof(uint16_t));
        }
        // Dense IQR weights per layer.
        auto add_dense = [&](const char* suf) -> bool {
            uint64_t b = 0;
            if (!iqr_bytes(hp + suf, b)) return false;
            lb += b;
            return true;
        };
        if (!add_dense("mlp.shared_expert.gate_proj.weight") ||
            !add_dense("mlp.shared_expert.up_proj.weight") ||
            !add_dense("mlp.shared_expert.down_proj.weight")) {
            return false;
        }
        if (!qsa) {
            if (!add_dense("linear_attn.in_proj_qkv.weight") ||
                !add_dense("linear_attn.in_proj_z.weight") ||
                !add_dense("linear_attn.out_proj.weight")) {
                return false;
            }
        } else {
            if (!add_dense("self_attn.q_proj.weight") ||
                !add_dense("self_attn.k_proj.weight") ||
                !add_dense("self_attn.v_proj.weight") ||
                !add_dense("self_attn.o_proj.weight")) {
                return false;
            }
        }
        // MIX2 xform buffers per layer (if present).
        if (is_v2) {
            for (const char* gn : kV2XformGroupNames) {
                const auto* se = rd.find(hp + "xform." + gn + ".smooth");
                if (se != nullptr && se->rank == 1 && se->shape[0] > 0) {
                    const uint64_t cols = static_cast<uint64_t>(se->shape[0]);
                    lb += align_up(cols * sizeof(float)) + align_up(cols / 8u);
                }
            }
        }
        out.layer_fixed_bytes[static_cast<size_t>(l)] = lb;

        // MoE experts in layer l.
        const auto* grp = rd.group_for_layer(static_cast<int32_t>(l));
        if (!grp || grp->n_expert != E || grp->n_slot != 2) {
            err = path + ": layer " + std::to_string(l) + " missing expected MoE expert group";
            return false;
        }
        uint64_t layer_sum = 0;
        for (int64_t e = 0; e < E; ++e) {
            const auto& ge = rd.expert_entry(*grp, static_cast<int32_t>(e), 0);
            const auto& de = rd.expert_entry(*grp, static_cast<int32_t>(e), 1);
            iqr::Form gf{}, df{};
            int gr = 0, gc = 0, dr = 0, dc = 0;
            iqr::CanonicalPlanes gp{}, dp{};
            std::string perr;
            if (!iqr::extract_canonical_planes(rd, ge, gf, gr, gc, gp, &perr) ||
                !iqr::extract_canonical_planes(rd, de, df, dr, dc, dp, &perr)) {
                err = path;
                err += ": L";
                err += std::to_string(l);
                err += " E";
                err += std::to_string(e);
                err += ": ";
                err += perr;
                return false;
            }
            const bool g_cf = (gf.scale == iqr::ScaleKind::RowF32 && gp.col_factor != nullptr);
            const bool d_cf = (df.scale == iqr::ScaleKind::RowF32 && dp.col_factor != nullptr);
            const auto gl = iqr::make_expert_mat_layout(gf, gr, gc, g_cf);
            const auto dl = iqr::make_expert_mat_layout(df, dr, dc, d_cf);
            const uint64_t cost = align_up(gl.total_bytes) + align_up(dl.total_bytes);
            out.expert_cost[static_cast<size_t>(l * E + e)] = cost;
            layer_sum += cost;
        }
        out.layer_expert_sum[static_cast<size_t>(l)] = layer_sum;
        out.slab_est = std::max(out.slab_est, align_up(layer_sum));
    }

    // Build descending profile + mass vectors.
    const size_t total = static_cast<size_t>(L * E);
    std::vector<float> scores(total, 1.0f);
    if (rd.profile_count() > 0 && rd.profile() != nullptr) {
        out.has_profile = true;
        scores.assign(total, 0.0f);
        const auto* prof = rd.profile();
        for (size_t i = 0; i < rd.profile_count(); ++i) {
            const int32_t pl = prof[i].layer;
            const int32_t pe = prof[i].expert;
            if (pl >= 0 && pl < L && pe >= 0 && pe < E) {
                scores[static_cast<size_t>(pl) * static_cast<size_t>(E) + static_cast<size_t>(pe)] = prof[i].share;
            }
        }
    }
    std::vector<size_t> idx(total);
    std::iota(idx.begin(), idx.end(), size_t{0});
    if (out.has_profile) {
        std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return scores[a] > scores[b]; });
    }
    out.profile.reserve(total);
    out.mass.reserve(total);
    for (size_t k : idx) {
        out.profile.emplace_back(static_cast<int32_t>(k / static_cast<size_t>(E)),
                                 static_cast<int32_t>(k % static_cast<size_t>(E)));
        out.mass.push_back(static_cast<double>(scores[k]));
    }
    return true;
}

bool MixLoader::open_and_load(const std::string& path, WeightTable& wt, NativeHead* head, ModelGeometry& g,
                              strata::kernels::PleConsts& ple_consts, bool& has_ple_consts, uint64_t vram_budget_bytes,
                              std::string& err, const BudgetFn& budget_fn, const MixStageRange& stage) {
    release_all();
    wt.clear();

    strata::rad::RadReader rd;
    if (!rd.open(path, err)) return false;
    if (!read_geometry_from_reader(rd, g, n_vocab_, ple_consts, has_ple_consts, err)) return false;
    g_ = g;
    is_mix_v2_ = rd.is_mix_v2();

    const int64_t stage_lb = stage.layer_lo;
    const int64_t stage_le = stage.layer_hi > 0 ? stage.layer_hi : g.n_layers;
    if (stage_lb < 0 || stage_le <= stage_lb || stage_le > g.n_layers) {
        err = path + ": invalid MixStageRange [" + std::to_string(stage_lb) + ", " + std::to_string(stage_le) + ")";
        return false;
    }
    stage_lb_ = stage_lb;
    stage_le_ = stage_le;
    const bool tp_on = (tp_degree_ > 1 && tp_has_manifest_);
    const bool full_model = !tp_on && (stage_lb == 0 && stage_le == g.n_layers && stage.is_first && stage.is_last);
    const bool owns_layer1 = (stage_lb <= 1 && 1 < stage_le) && (!tp_on || tp_rank_ == 0);
    const bool need_embed = (stage.is_first || stage.load_embed_on_device) && (!tp_on || tp_rank_ == 0);
    const bool own_head = stage.is_last && (!tp_on || tp_rank_ == 0);
    const bool own_indexer = !tp_on || tp_rank_ == 0;

    auto find_req = [&](const std::string& name) -> const strata::rad::RadFileEntry* {
        const auto* e = rd.find(name);
        if (!e) err = path + ": missing required MIX1 tensor '" + name + "'";
        return e;
    };

    // Full-manifest structural validation across ALL layers (even non-owned layers in a layer split, v5 §3.3).
    if (!full_model) {
        if (!find_req(std::string(kHfPfx) + "embed_tokens.weight") || !find_req("lm_head.weight") ||
            !find_req(std::string(kHfPfx) + "hyper_connection_mixer.hc_norm.weight") ||
            !find_req(std::string(kHfPfx) + "hyper_connection_mixer.input_mix_weight_down.weight") ||
            !find_req(std::string(kHfPfx) + "hyper_connection_mixer.input_mix_weight_up.weight")) {
            return false;
        }
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const auto* mgrp = rd.group_for_layer(static_cast<int32_t>(l));
            if (!mgrp || mgrp->n_expert != g.n_expert || mgrp->n_slot != 2) {
                err = path + ": layer " + std::to_string(l) + " missing expected MoE expert group";
                return false;
            }
            const std::string hp = std::string(kHfPfx) + "layers." + std::to_string(l) + ".";
            if (!find_req(hp + "mlp.gate.weight") || !find_req(hp + "mlp.shared_expert_gate.weight")) return false;
        }
    }

    // -------------------------------------------------------------------------
    // 1. Collect and convert all protected plain tensors into one device arena.
    // -------------------------------------------------------------------------
    std::vector<PlainUpload> plains;
    plains.reserve(static_cast<size_t>(g.n_layers) * 16u + 16u);

    auto push_f32 = [&](const std::string& hf_name, const std::string& dst_name, int64_t ne0, int64_t ne1,
                        bool add_one, bool neg_exp) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        std::vector<float> vals;
        if (!read_plain_as_f32(rd, *e, vals, add_one, neg_exp, err)) return false;
        PlainUpload u;
        u.dst_name = dst_name;
        u.kind = WeightKind::F32;
        u.ne0 = ne0;
        u.ne1 = ne1;
        u.elements = static_cast<int64_t>(vals.size());
        u.bytes.resize(vals.size() * sizeof(float));
        std::memcpy(u.bytes.data(), vals.data(), u.bytes.size());
        plains.push_back(std::move(u));
        return true;
    };

    auto push_bf16 = [&](const std::string& hf_name, const std::string& dst_name, int64_t ne0, int64_t ne1) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        std::vector<uint16_t> vals;
        if (!read_plain_as_bf16(rd, *e, vals, err)) return false;
        PlainUpload u;
        u.dst_name = dst_name;
        u.kind = WeightKind::Bf16InF32;
        u.ne0 = ne0;
        u.ne1 = ne1;
        u.elements = static_cast<int64_t>(vals.size());
        u.bytes.resize(vals.size() * sizeof(uint16_t));
        std::memcpy(u.bytes.data(), vals.data(), u.bytes.size());
        plains.push_back(std::move(u));
        return true;
    };

    auto push_f16 = [&](const std::string& hf_name, const std::string& dst_name, int64_t ne0, int64_t ne1) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        std::vector<float> vals;
        if (!read_plain_as_f32(rd, *e, vals, false, false, err)) return false;
        PlainUpload u;
        u.dst_name = dst_name;
        u.kind = WeightKind::F16InF32;
        u.ne0 = ne0;
        u.ne1 = ne1;
        u.elements = static_cast<int64_t>(vals.size());
        u.bytes.resize(vals.size() * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(u.bytes.data());
        for (size_t i = 0; i < vals.size(); ++i) dst[i] = strata::kernels::f16_from_f32(vals[i]);
        plains.push_back(std::move(u));
        return true;
    };

    auto push_f32_ranges = [&](const std::string& hf_name, const std::string& dst_name, int64_t inner_stride,
                               const std::vector<ShardRange>& ranges, int64_t ne0, int64_t ne1, bool add_one,
                               bool neg_exp) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        std::vector<float> full_vals;
        if (!read_plain_as_f32(rd, *e, full_vals, add_one, neg_exp, err)) return false;
        std::vector<float> sliced;
        for (const ShardRange& rg : ranges) {
            const size_t off = static_cast<size_t>(rg.begin * inner_stride);
            const size_t cnt = static_cast<size_t>(rg.len * inner_stride);
            if (rg.begin < 0 || rg.len <= 0 || off > full_vals.size() || cnt > full_vals.size() - off) {
                err = path;
                err += ": TP F32 slice out of bounds for ";
                err += hf_name;
                return false;
            }
            sliced.insert(sliced.end(), full_vals.begin() + static_cast<std::ptrdiff_t>(off),
                          full_vals.begin() + static_cast<std::ptrdiff_t>(off + cnt));
        }
        PlainUpload u;
        u.dst_name = dst_name;
        u.kind = WeightKind::F32;
        u.ne0 = ne0;
        u.ne1 = ne1;
        u.elements = static_cast<int64_t>(sliced.size());
        u.bytes.resize(sliced.size() * sizeof(float));
        std::memcpy(u.bytes.data(), sliced.data(), u.bytes.size());
        plains.push_back(std::move(u));
        return true;
    };

    auto push_bf16_ranges = [&](const std::string& hf_name, const std::string& dst_name, int64_t inner_stride,
                                const std::vector<ShardRange>& ranges, int64_t ne0, int64_t ne1) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        std::vector<uint16_t> full_vals;
        if (!read_plain_as_bf16(rd, *e, full_vals, err)) return false;
        std::vector<uint16_t> sliced;
        for (const ShardRange& rg : ranges) {
            const size_t off = static_cast<size_t>(rg.begin * inner_stride);
            const size_t cnt = static_cast<size_t>(rg.len * inner_stride);
            if (rg.begin < 0 || rg.len <= 0 || off > full_vals.size() || cnt > full_vals.size() - off) {
                err = path;
                err += ": TP BF16 slice out of bounds for ";
                err += hf_name;
                return false;
            }
            sliced.insert(sliced.end(), full_vals.begin() + static_cast<std::ptrdiff_t>(off),
                          full_vals.begin() + static_cast<std::ptrdiff_t>(off + cnt));
        }
        PlainUpload u;
        u.dst_name = dst_name;
        u.kind = WeightKind::Bf16InF32;
        u.ne0 = ne0;
        u.ne1 = ne1;
        u.elements = static_cast<int64_t>(sliced.size());
        u.bytes.resize(sliced.size() * sizeof(uint16_t));
        std::memcpy(u.bytes.data(), sliced.data(), u.bytes.size());
        plains.push_back(std::move(u));
        return true;
    };

    // Global protected weights (output hyper-connection mixer: last stage / Rank 0 only).
    if (own_head) {
        if (!push_f32(std::string(kHfPfx) + "hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight",
                      g.hc_dim(), 1, /*add_one=*/true, /*neg_exp=*/false) ||
            !push_bf16(std::string(kHfPfx) + "hyper_connection_mixer.input_mix_weight_down.weight",
                       "output_hc_down.weight", g.hc_dim(), g.hc_lr) ||
            !push_bf16(std::string(kHfPfx) + "hyper_connection_mixer.input_mix_weight_up.weight",
                       "output_hc_up.weight", g.hc_lr, g.hc_dim())) {
            return false;
        }
    }

    // Per-layer protected weights for owned range [stage_lb, stage_le).
    for (int64_t l = stage_lb; l < stage_le; ++l) {
        const std::string hp = std::string(kHfPfx) + "layers." + std::to_string(l) + ".";
        const std::string dp = "blk." + std::to_string(l) + ".";
        const bool qsa = is_qsa_layer(g, l);

        if (!push_f32(hp + "attn_hyper_connection.hc_norm.weight", dp + "hc_attn_norm.weight", g.hc_dim(), 1, true,
                      false) ||
            !push_bf16(hp + "attn_hyper_connection.input_mix_weight_down.weight", dp + "hc_attn_down.weight",
                       g.hc_dim(), g.hc_lr) ||
            !push_bf16(hp + "attn_hyper_connection.input_mix_weight_up.weight", dp + "hc_attn_up.weight", g.hc_lr,
                       g.hc_dim()) ||
            !push_bf16(hp + "attn_hyper_connection.block_inject_weight.weight", dp + "hc_attn_inject.weight",
                       g.hc_dim(), g.hc) ||
            !push_f32(hp + "mlp_hyper_connection.hc_norm.weight", dp + "hc_ffn_norm.weight", g.hc_dim(), 1, true,
                      false) ||
            !push_bf16(hp + "mlp_hyper_connection.input_mix_weight_down.weight", dp + "hc_ffn_down.weight", g.hc_dim(),
                       g.hc_lr) ||
            !push_bf16(hp + "mlp_hyper_connection.input_mix_weight_up.weight", dp + "hc_ffn_up.weight", g.hc_lr,
                       g.hc_dim()) ||
            !push_bf16(hp + "mlp_hyper_connection.block_inject_weight.weight", dp + "hc_ffn_inject.weight", g.hc_dim(),
                       g.hc) ||
            !push_bf16(hp + "mlp.gate.weight", dp + "ffn_gate_inp.weight", g.n_embd, g.n_expert) ||
            !push_bf16(hp + "mlp.shared_expert_gate.weight", dp + "ffn_gate_inp_shexp.weight", g.n_embd, 1)) {
            return false;
        }

        if (!qsa) {
            if (tp_on && tp_manifest_.has_gdn) {
                const GdnTpMap& gm = tp_manifest_.gdn;
                const int64_t S = gm.S;
                const int64_t k0 = tp_rank_ * gm.h_k_r;
                const int64_t v0 = tp_rank_ * gm.h_v_r;
                const std::vector<ShardRange> vh_rg = {{v0, gm.h_v_r}};
                const std::vector<ShardRange> qkv_rg = {
                    {k0 * S, gm.h_k_r * S},
                    {(gm.h_k + k0) * S, gm.h_k_r * S},
                    {(2 * gm.h_k + v0) * S, gm.h_v_r * S},
                };
                if (!push_f32_ranges(hp + "linear_attn.A_log", dp + "ssm_a", 1, vh_rg, gm.h_v_r, 1,
                                     /*add_one=*/false, /*neg_exp=*/true) ||
                    !push_f32_ranges(hp + "linear_attn.dt_bias", dp + "ssm_dt.bias", 1, vh_rg, gm.h_v_r, 1, false,
                                     false) ||
                    !push_f32(hp + "linear_attn.norm.weight", dp + "ssm_norm.weight", g.ssm_state_size, 1,
                              /*add_one=*/false, false) ||
                    !push_f32_ranges(hp + "linear_attn.conv1d.weight", dp + "ssm_conv1d.weight", g.ssm_d_conv, qkv_rg,
                                     g.ssm_d_conv, gm.local_qkv_channels, false, false) ||
                    !push_bf16_ranges(hp + "linear_attn.in_proj_a.weight", dp + "ssm_alpha.weight", g.n_embd, vh_rg,
                                      g.n_embd, gm.h_v_r) ||
                    !push_bf16_ranges(hp + "linear_attn.in_proj_b.weight", dp + "ssm_beta.weight", g.n_embd, vh_rg,
                                      g.n_embd, gm.h_v_r)) {
                    return false;
                }
            } else if (!push_f32(hp + "linear_attn.A_log", dp + "ssm_a", g.ssm_v_heads, 1, /*add_one=*/false,
                                 /*neg_exp=*/true) ||
                       !push_f32(hp + "linear_attn.dt_bias", dp + "ssm_dt.bias", g.ssm_v_heads, 1, false, false) ||
                       !push_f32(hp + "linear_attn.norm.weight", dp + "ssm_norm.weight", g.ssm_state_size, 1,
                                 /*add_one=*/false, false) ||
                       !push_f32(hp + "linear_attn.conv1d.weight", dp + "ssm_conv1d.weight", g.ssm_d_conv,
                                 g.ssm_conv_channels, false, false) ||
                       !push_bf16(hp + "linear_attn.in_proj_a.weight", dp + "ssm_alpha.weight", g.n_embd,
                                  g.ssm_v_heads) ||
                       !push_bf16(hp + "linear_attn.in_proj_b.weight", dp + "ssm_beta.weight", g.n_embd,
                                  g.ssm_v_heads)) {
                return false;
            }
        } else {
            if (!push_f32(hp + "self_attn.q_norm.weight", dp + "attn_q_norm.weight", g.head_dim, 1, true, false) ||
                !push_f32(hp + "self_attn.k_norm.weight", dp + "attn_k_norm.weight", g.head_dim, 1, true, false)) {
                return false;
            }
            if (own_indexer) {
                if (!push_f32(hp + "self_attn.indexer.q_layernorm.weight", dp + "indexer.q_norm.weight", g.idx_key_dim,
                              1, true, false) ||
                    !push_f32(hp + "self_attn.indexer.k_layernorm.weight", dp + "indexer.k_norm.weight", g.idx_key_dim,
                              1, true, false)) {
                    return false;
                }
                // Split fused index_qk_proj [(idx_q_heads + 1) * idx_key_dim, n_embd] -> q_proj and k_proj.
                const auto* e_iqk = find_req(hp + "self_attn.indexer.index_qk_proj.weight");
                if (!e_iqk) return false;
                std::vector<uint16_t> qk;
                if (!read_plain_as_bf16(rd, *e_iqk, qk, err)) return false;
                const int64_t q_rows = g.idx_q_heads * g.idx_key_dim;
                const int64_t k_rows = g.idx_key_dim;
                const size_t q_elems = static_cast<size_t>(q_rows * g.n_embd);
                const size_t k_elems = static_cast<size_t>(k_rows * g.n_embd);
                if (qk.size() != q_elems + k_elems) {
                    err = path + ": unexpected index_qk_proj size at layer " + std::to_string(l);
                    return false;
                }
                PlainUpload uq;
                uq.dst_name = dp + "indexer.q_proj.weight";
                uq.kind = WeightKind::Bf16InF32;
                uq.ne0 = g.n_embd;
                uq.ne1 = q_rows;
                uq.elements = static_cast<int64_t>(q_elems);
                uq.bytes.resize(q_elems * sizeof(uint16_t));
                std::memcpy(uq.bytes.data(), qk.data(), uq.bytes.size());
                plains.push_back(std::move(uq));

                PlainUpload uk;
                uk.dst_name = dp + "indexer.k_proj.weight";
                uk.kind = WeightKind::Bf16InF32;
                uk.ne0 = g.n_embd;
                uk.ne1 = k_rows;
                uk.elements = static_cast<int64_t>(k_elems);
                uk.bytes.resize(k_elems * sizeof(uint16_t));
                std::memcpy(uk.bytes.data(), qk.data() + q_elems, uk.bytes.size());
                plains.push_back(std::move(uk));
            }
        }

        // Layer 1 PLE weights (when present in the model and owned by this stage).
        if (owns_layer1 && l == 1 && rd.find(hp + "ple.key_proj.weight") != nullptr) {
            if (!push_bf16(hp + "ple.key_proj.weight", "blk.1.ple_key.weight", g.n_embd, g.hc_dim()) ||
                !push_bf16(hp + "ple.value_proj.weight", "blk.1.ple_value.weight", g.n_embd, g.n_embd) ||
                !push_f32(hp + "ple.norm_key.weight", "blk.1.ple_norm_key.weight", g.hc_dim(), 1, true, false) ||
                !push_f32(hp + "ple.norm_query.weight", "blk.1.ple_norm_query.weight", g.hc_dim(), 1, true, false) ||
                !push_f32(hp + "ple.norm_conv.weight", "blk.1.ple_norm_conv.weight", g.hc_dim(), 1, true, false) ||
                !push_f16(hp + "ple.conv1d.weight", "blk.1.ple_conv1d.weight", strata::kernels::PLE_CONV_KERNEL,
                          g.hc_dim())) {
                return false;
            }
        }
    }

    auto is_layer_hc_bf16 = [](const PlainUpload& u) noexcept {
        if (u.kind != WeightKind::Bf16InF32 || u.dst_name.rfind("blk.", 0) != 0) return false;
        static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_ffn_down.weight",
                                         ".hc_ffn_up.weight"};
        for (const char* s : suffixes) {
            if (u.dst_name.ends_with(s)) return true;
        }
        return false;
    };

    const bool split_hc_plain = NativeDense::hc_q8_wanted();
    std::vector<PlainUpload> main_plains, hc_plains;
    main_plains.reserve(plains.size());
    for (auto& u : plains) {
        if (split_hc_plain && is_layer_hc_bf16(u)) hc_plains.push_back(std::move(u));
        else main_plains.push_back(std::move(u));
    }
    plains.clear();

    auto upload_plain_group = [&](std::vector<PlainUpload>& grp, void*& arena_out, uint64_t& bytes_out) -> bool {
        uint64_t total = 0;
        for (auto& u : grp) {
            u.offset = total;
            total += align_up(u.bytes.size());
        }
        bytes_out = total;
        if (total == 0) return true;
        if (!strata::gpu::alloc_device(&arena_out, total)) {
            err = std::string("mix loader: plain VRAM alloc failed: ") + strata::gpu::last_error();
            return false;
        }
        std::vector<uint8_t> host_buf(total, 0u);
        for (const auto& u : grp) std::memcpy(host_buf.data() + u.offset, u.bytes.data(), u.bytes.size());
        if (!strata::gpu::copy(arena_out, host_buf.data(), total)) {
            err = std::string("mix loader: plain VRAM upload failed: ") + strata::gpu::last_error();
            return false;
        }
        auto* base = static_cast<const uint8_t*>(arena_out);
        for (const auto& u : grp) {
            WeightRef ref;
            ref.data = base + u.offset;
            ref.bytes = u.bytes.size();
            ref.ne0 = u.ne0;
            ref.ne1 = u.ne1;
            ref.elements = u.elements;
            ref.kind = u.kind;
            ref.resident = true;
            wt.insert(u.dst_name, ref);
        }
        grp.clear();
        return true;
    };

    uint64_t plain_total = 0, hc_plain_total = 0;
    if (!upload_plain_group(main_plains, plain_arena_, plain_total)) {
        release_all();
        return false;
    }

    // Quantize hyper-connection down / up BF16 matrices to Q8_0 directly from host memory using a single ~4 MiB
    // staging slot (no 0.62 GiB BF16 device arena allocation/free, avoiding Level Zero/HIP USM pool retention).
    bool hc_q8_done = false;
    if (!hc_plains.empty() && NativeDense::hc_q8_wanted()) {
        std::vector<NativeDense::HcHostRow> hc_rows;
        hc_rows.reserve(hc_plains.size());
        for (const auto& u : hc_plains) {
            NativeDense::HcHostRow r;
            r.name = u.dst_name;
            r.bf16 = reinterpret_cast<const uint16_t*>(u.bytes.data());
            r.ne0 = u.ne0;
            r.ne1 = u.ne1;
            hc_rows.push_back(std::move(r));
        }
        hc_dense_ = std::make_unique<NativeDense>();
        hc_dense_->set_hc_side(true);
        NativeDense::set_layer_range(static_cast<int>(stage_lb), static_cast<int>(stage_le));
        std::string hcerr;
        const bool hc_ok = hc_dense_->load_hc_q8_from_host(hc_rows, wt, hcerr);
        NativeDense::set_layer_range(-1, -1);
        if (!hc_ok) {
            std::fprintf(stderr, "xestrata generate: XESTRATA_HC_Q8 skipped on MIX1: %s\n", hcerr.c_str());
            hc_dense_.reset();
        } else if (hc_dense_->hc_q8_chosen()) {
            hc_q8_done = true;
            plain_bytes_ = plain_total + hc_dense_->hc_q8_device_bytes();
            hc_plains.clear();
        } else {
            hc_dense_.reset();
        }
    }
    if (!hc_q8_done) {
        if (!upload_plain_group(hc_plains, hc_plain_arena_, hc_plain_total)) {
            release_all();
            return false;
        }
        plain_bytes_ = plain_total + hc_plain_total;
    }

    // -------------------------------------------------------------------------
    // 1.5. MIX2 v2: resolve, strictly validate, and upload per-(layer, group)
    //      xform.{group}.{smooth,sign} descriptors with content-addressed TransformId.
    // -------------------------------------------------------------------------
    namespace iqr = strata::kernels::iqr;
    const size_t n_xform_slots = static_cast<size_t>(g.n_layers) * static_cast<size_t>(V2XformGroup::Count);
    auto xform_slot = [](int64_t layer, V2XformGroup grp) noexcept -> size_t {
        return static_cast<size_t>(layer) * static_cast<size_t>(V2XformGroup::Count) + static_cast<size_t>(grp);
    };
    if (is_mix_v2_) {
        struct RawXform {
            const strata::rad::RadFileEntry* smooth_e = nullptr;
            const strata::rad::RadFileEntry* sign_e = nullptr;
            int expected_fwht = -1;  // -1 unset, 0 unrotated, 128/256/512 rotated
            int expected_cols = 0;
        };
        std::vector<RawXform> raw_xf(n_xform_slots);

        // Scan every xform.* entry in the file to catch orphans, unknown groups, wrong layer/expert/slot, or bad suffixes.
        const std::string layers_pfx = std::string(kHfPfx) + "layers.";
        for (size_t i = 0; i < rd.entry_count(); ++i) {
            const auto& e = rd.entry(i);
            const std::string_view nm = rd.entry_name(e);
            if (nm.find(".xform.") == std::string_view::npos) continue;
            if (nm.rfind(layers_pfx, 0) != 0) {
                err = path + ": invalid MIX2 xform entry path '" + std::string(nm) + "'";
                release_all();
                return false;
            }
            const std::string_view rest = nm.substr(layers_pfx.size());
            const size_t dot1 = rest.find('.');
            if (dot1 == std::string_view::npos || dot1 == 0) {
                err = path + ": malformed MIX2 xform layer index in '" + std::string(nm) + "'";
                release_all();
                return false;
            }
            int64_t l_parsed = -1;
            {
                const std::string_view lsv = rest.substr(0, dot1);
                int64_t acc = 0;
                for (char ch : lsv) {
                    if (ch < '0' || ch > '9') {
                        acc = -1;
                        break;
                    }
                    acc = acc * 10 + (ch - '0');
                }
                l_parsed = acc;
            }
            if (l_parsed < 0 || l_parsed >= g.n_layers || e.layer != l_parsed || e.expert != -1 || e.slot != -1) {
                err = path + ": MIX2 xform entry '" + std::string(nm) + "' has mismatched (layer,expert,slot)";
                release_all();
                return false;
            }
            const std::string_view after_l = rest.substr(dot1 + 1);
            if (after_l.rfind("xform.", 0) != 0) {
                err = path + ": unexpected MIX2 xform entry '" + std::string(nm) + "'";
                release_all();
                return false;
            }
            const std::string_view gs = after_l.substr(6);
            const size_t dot2 = gs.find('.');
            if (dot2 == std::string_view::npos) {
                err = path + ": missing MIX2 xform kind in '" + std::string(nm) + "'";
                release_all();
                return false;
            }
            const V2XformGroup grp = parse_v2_xform_group_name(gs.substr(0, dot2));
            const std::string_view kind_sv = gs.substr(dot2 + 1);
            if (grp == V2XformGroup::None || (kind_sv != "smooth" && kind_sv != "sign")) {
                err = path + ": unknown MIX2 xform group/kind in '" + std::string(nm) + "'";
                release_all();
                return false;
            }
            const bool qsa = is_qsa_layer(g, l_parsed);
            if ((qsa && grp == V2XformGroup::GdnOut) || (!qsa && grp == V2XformGroup::QsaOut)) {
                err = path + ": MIX2 xform group '" + std::string(nm) + "' does not match layer type";
                release_all();
                return false;
            }
            auto& rx = raw_xf[xform_slot(l_parsed, grp)];
            if (kind_sv == "smooth") {
                if (rx.smooth_e != nullptr) {
                    err = path + ": duplicate MIX2 xform smooth '" + std::string(nm) + "'";
                    release_all();
                    return false;
                }
                rx.smooth_e = &e;
            } else {
                if (rx.sign_e != nullptr) {
                    err = path + ": duplicate MIX2 xform sign '" + std::string(nm) + "'";
                    release_all();
                    return false;
                }
                rx.sign_e = &e;
            }
        }

        // Inspect all quantized consumers per (layer, group) to enforce identical fwht_block and K.
        auto record_consumer = [&](int64_t layer, V2XformGroup grp, const strata::rad::RadFileEntry& e,
                                   const std::string& label) -> bool {
            const int gi = static_cast<int>(grp);
            if (gi < 0 || gi >= static_cast<int>(std::size(kV2XformGroupNames))) {
                err = path + ": " + label + ": unknown MIX2 xform group";
                return false;
            }
            iqr::Form cf{};
            std::string cerr;
            if (!iqr::classify_encoding(rd.encoding(e), cf, rd.family(), &cerr)) {
                err = path + ": " + label + ": " + cerr;
                return false;
            }
            int64_t r64 = 0, c64 = 0;
            strata::rad::rad_enc_view(e.rank, e.shape, r64, c64);
            if (c64 <= 0 || (c64 % iqr::kBlockK) != 0) {
                err = path + ": " + label + ": invalid K dimension";
                return false;
            }
            auto& rx = raw_xf[xform_slot(layer, grp)];
            if (rx.expected_fwht == -1) {
                rx.expected_fwht = cf.fwht_block;
                rx.expected_cols = static_cast<int>(c64);
            } else {
                if (rx.expected_fwht != cf.fwht_block || rx.expected_cols != static_cast<int>(c64)) {
                    err = path + ": MIX2 xform group '" + std::string(kV2XformGroupNames[gi]) +
                          "' at layer " + std::to_string(layer) + " has mismatched transform width or K";
                    return false;
                }
            }
            return true;
        };

        for (int64_t l = 0; l < g.n_layers; ++l) {
            const std::string hp = std::string(kHfPfx) + "layers." + std::to_string(l) + ".";
            const bool qsa = is_qsa_layer(g, l);
            auto check_dense = [&](const char* suffix) -> bool {
                const auto* e = find_req(hp + suffix);
                if (!e) return false;
                const V2XformGroup grp = v2_group_for_dense_suffix(suffix, qsa);
                return record_consumer(l, grp, *e, hp + suffix);
            };
            if (!check_dense("mlp.shared_expert.gate_proj.weight") ||
                !check_dense("mlp.shared_expert.up_proj.weight") ||
                !check_dense("mlp.shared_expert.down_proj.weight")) {
                release_all();
                return false;
            }
            if (!qsa) {
                if (!check_dense("linear_attn.in_proj_qkv.weight") || !check_dense("linear_attn.in_proj_z.weight") ||
                    !check_dense("linear_attn.out_proj.weight")) {
                    release_all();
                    return false;
                }
            } else {
                if (!check_dense("self_attn.q_proj.weight") || !check_dense("self_attn.k_proj.weight") ||
                    !check_dense("self_attn.v_proj.weight") || !check_dense("self_attn.o_proj.weight")) {
                    release_all();
                    return false;
                }
            }
            const auto* mgrp = rd.group_for_layer(static_cast<int32_t>(l));
            if (!mgrp || mgrp->n_expert != g.n_expert || mgrp->n_slot != 2) {
                err = path + ": layer " + std::to_string(l) + " missing expected MoE expert group";
                release_all();
                return false;
            }
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const auto& ge = rd.expert_entry(*mgrp, static_cast<int32_t>(e), 0);
                const auto& de = rd.expert_entry(*mgrp, static_cast<int32_t>(e), 1);
                if (!record_consumer(l, V2XformGroup::MlpIn, ge,
                                     "L" + std::to_string(l) + " E" + std::to_string(e) + " GU") ||
                    !record_consumer(l, V2XformGroup::MoeDn, de,
                                     "L" + std::to_string(l) + " E" + std::to_string(e) + " DN")) {
                    release_all();
                    return false;
                }
            }
        }

        xform_groups_.resize(n_xform_slots);
        std::map<V2XformContentKey, uint64_t> xform_id_intern;
        uint64_t next_xform_id = 1u;
        uint64_t xform_arena_total = 0;
        std::vector<std::pair<uint64_t, uint64_t>> xform_dev_offs(n_xform_slots, {0u, 0u});

        for (size_t sidx = 0; sidx < n_xform_slots; ++sidx) {
            const int64_t xl = static_cast<int64_t>(sidx / static_cast<size_t>(V2XformGroup::Count));
            const auto& rx = raw_xf[sidx];
            auto& xb = xform_groups_[sidx];
            if (rx.expected_fwht <= 0) {
                if (rx.smooth_e != nullptr || rx.sign_e != nullptr) {
                    err = path + ": unrotated MIX2 xform group must not contain smooth/sign entries";
                    release_all();
                    return false;
                }
                xb.xform_id = 0;
                xb.fwht_block = 0;
                xb.cols = rx.expected_cols;
                continue;
            }
            if (rx.smooth_e == nullptr || rx.sign_e == nullptr) {
                err = path + ": rotated MIX2 xform group is missing smooth or sign entry";
                release_all();
                return false;
            }
            const int K = rx.expected_cols;
            const int B = rx.expected_fwht;
            if ((K % B) != 0) {
                err = path + ": MIX2 xform K=" + std::to_string(K) + " not divisible by B=" + std::to_string(B);
                release_all();
                return false;
            }
            // Validate smooth: plain BF16 [K], strictly positive finite, reciprocal finite positive.
            const auto& se = *rx.smooth_e;
            const auto& senc = rd.encoding(se);
            const strata::rad::RadFilePlane* spl = nullptr;
            const strata::rad::RadEncPlane* sep = nullptr;
            const uint8_t* sptr = rd.find_plane(se, "codes", &spl, &sep);
            if (std::strcmp(senc.scheme, "plain") != 0 || senc.n_planes != 1 || se.rank != 1 || se.shape[0] != K ||
                !sptr || !spl || !sep || sep->dtype != strata::rad::kRadBf16 ||
                spl->bytes != static_cast<uint64_t>(K) * sizeof(uint16_t)) {
                err = path + ": invalid MIX2 xform smooth entry '" + std::string(rd.entry_name(se)) + "'";
                release_all();
                return false;
            }
            // Validate sign: plain U8 [K/8].
            const auto& gne = *rx.sign_e;
            const auto& genc = rd.encoding(gne);
            const strata::rad::RadFilePlane* gpl = nullptr;
            const strata::rad::RadEncPlane* gep = nullptr;
            const uint8_t* gptr = rd.find_plane(gne, "codes", &gpl, &gep);
            if (std::strcmp(genc.scheme, "plain") != 0 || genc.n_planes != 1 || gne.rank != 1 ||
                gne.shape[0] != (K / 8) || !gptr || !gpl || !gep || gep->dtype != strata::rad::kRadU8 ||
                gpl->bytes != static_cast<uint64_t>(K / 8)) {
                err = path + ": invalid MIX2 xform sign entry '" + std::string(rd.entry_name(gne)) + "'";
                release_all();
                return false;
            }

            xb.fwht_block = B;
            int eff_K = K;
            int64_t xslice_c0 = 0;
            if (tp_on) {
                const auto v2grp = static_cast<V2XformGroup>(sidx % static_cast<size_t>(V2XformGroup::Count));
                ShardRange sr{0, K};
                bool sliced_x = false;
                if (v2grp == V2XformGroup::GdnOut && tp_manifest_.has_gdn) {
                    sr = tp_manifest_.gdn.ssm_out_i_slices[static_cast<size_t>(tp_rank_)];
                    sliced_x = true;
                } else if (v2grp == V2XformGroup::QsaOut && tp_manifest_.has_attn) {
                    sr = tp_manifest_.attn.wo_i_slices[static_cast<size_t>(tp_rank_)];
                    sliced_x = true;
                } else if (v2grp == V2XformGroup::SharedDn && tp_manifest_.has_dense_ffn) {
                    sr = tp_manifest_.ffn_slices[static_cast<size_t>(tp_rank_)];
                    sliced_x = true;
                }
                if (sliced_x) {
                    if (sr.begin < 0 || sr.len <= 0 || sr.begin > K - sr.len || (sr.begin % B) != 0 ||
                        (sr.len % B) != 0 || (sr.begin % 8) != 0 || (sr.len % 8) != 0) {
                        err = path + ": MIX2 TP xform slice unaligned to B=" + std::to_string(B);
                        release_all();
                        return false;
                    }
                    xslice_c0 = sr.begin;
                    eff_K = static_cast<int>(sr.len);
                }
            }
            xb.cols = eff_K;
            xb.host_smooth_inv.resize(static_cast<size_t>(eff_K));
            const auto* s_bf16 = reinterpret_cast<const uint16_t*>(sptr);
            for (int k = 0; k < eff_K; ++k) {
                const float sv = strata::kernels::f32_from_bf16(s_bf16[xslice_c0 + k]);
                if (!std::isfinite(sv) || sv <= 0.0f) {
                    err = path + ": MIX2 xform smooth must be strictly positive and finite";
                    release_all();
                    return false;
                }
                const float inv_s = 1.0f / sv;
                if (!std::isfinite(inv_s) || inv_s <= 0.0f) {
                    err = path + ": MIX2 xform 1/smooth is non-finite or non-positive";
                    release_all();
                    return false;
                }
                xb.host_smooth_inv[static_cast<size_t>(k)] = inv_s;
            }
            xb.host_sign.assign(gptr + (xslice_c0 / 8), gptr + ((xslice_c0 + eff_K) / 8));

            V2XformContentKey ckey;
            ckey.K = eff_K;
            ckey.B = B;
            ckey.smooth_raw.assign(sptr + static_cast<size_t>(xslice_c0) * sizeof(uint16_t),
                                   sptr + static_cast<size_t>(xslice_c0 + eff_K) * sizeof(uint16_t));
            ckey.sign_raw = xb.host_sign;
            auto it = xform_id_intern.find(ckey);
            if (it == xform_id_intern.end()) {
                it = xform_id_intern.emplace(std::move(ckey), next_xform_id++).first;
            }
            xb.xform_id = it->second;

            // Allocate device xform storage only for layers owned by this stage.
            if (xl >= stage_lb && xl < stage_le) {
                xform_dev_offs[sidx].first = xform_arena_total;
                xform_arena_total += align_up(static_cast<uint64_t>(eff_K) * sizeof(float));
                xform_dev_offs[sidx].second = xform_arena_total;
                xform_arena_total += align_up(static_cast<uint64_t>(eff_K / 8));
            }
        }

        if (xform_arena_total > 0u) {
            if (!strata::gpu::alloc_device(&xform_arena_, static_cast<size_t>(xform_arena_total))) {
                err = std::string("mix loader: xform VRAM alloc failed: ") + strata::gpu::last_error();
                release_all();
                return false;
            }
            std::vector<uint8_t> hbuf(static_cast<size_t>(xform_arena_total), 0u);
            auto* dbase = static_cast<const uint8_t*>(xform_arena_);
            for (size_t sidx = 0; sidx < n_xform_slots; ++sidx) {
                const int64_t xl = static_cast<int64_t>(sidx / static_cast<size_t>(V2XformGroup::Count));
                auto& xb = xform_groups_[sidx];
                if (xb.fwht_block <= 0 || xl < stage_lb || xl >= stage_le) continue;
                const uint64_t o_inv = xform_dev_offs[sidx].first;
                const uint64_t o_sgn = xform_dev_offs[sidx].second;
                std::memcpy(hbuf.data() + o_inv, xb.host_smooth_inv.data(),
                            xb.host_smooth_inv.size() * sizeof(float));
                std::memcpy(hbuf.data() + o_sgn, xb.host_sign.data(), xb.host_sign.size());
                xb.dev_smooth_inv = reinterpret_cast<const float*>(dbase + o_inv);
                xb.dev_sign = dbase + o_sgn;
            }
            if (!strata::gpu::copy(xform_arena_, hbuf.data(), static_cast<size_t>(xform_arena_total))) {
                err = std::string("mix loader: xform VRAM upload failed: ") + strata::gpu::last_error();
                release_all();
                return false;
            }
            xform_bytes_ = xform_arena_total;
        }
    }

    // -------------------------------------------------------------------------
    // 2. Collect, repack, and upload quantized Dense, Embed, and Head tensors.
    // -------------------------------------------------------------------------
    std::vector<DenseUpload> denses;
    denses.reserve(static_cast<size_t>(g.n_layers) * 7u + 4u);

    auto add_iqr = [&](const std::string& hf_name, const std::string& dst_name, bool is_head = false,
                       bool is_embed = false, int64_t xform_layer = -1,
                       V2XformGroup xform_grp = V2XformGroup::None,
                       const std::vector<ShardRange>& row_ranges = {},
                       const std::vector<ShardRange>& col_ranges = {}) -> bool {
        const auto* e = find_req(hf_name);
        if (!e) return false;
        DenseUpload du;
        du.dst_name = dst_name;
        du.is_head = is_head;
        du.is_embed = is_embed;
        std::string perr;
        if (!iqr::extract_canonical_planes(rd, *e, du.form, du.rows, du.cols, du.planes, &perr)) {
            err = path + ": " + hf_name + ": " + perr;
            return false;
        }
        if (tp_on && (!row_ranges.empty() || !col_ranges.empty())) {
            du.sliced_hold = std::make_unique<SlicedCanonicalHolder>();
            iqr::CanonicalPlanes sp{};
            int sr = 0, sc = 0;
            std::string serr;
            if (!slice_canonical_planes(du.form, du.rows, du.cols, du.planes, row_ranges, col_ranges, sr, sc, sp,
                                        *du.sliced_hold, serr)) {
                err = path + ": " + hf_name + ": " + serr;
                return false;
            }
            du.rows = sr;
            du.cols = sc;
            du.planes = sp;
        }
        if (is_mix_v2_) {
            if (is_head || is_embed) {
                if (du.form.kind != iqr::Kind::SignedI8 || du.form.rotated ||
                    du.form.scale != iqr::ScaleKind::Bf16Group128) {
                    err = path + ": " + hf_name + ": MIX2 v2 embed/head must be unrotated i8/G";
                    return false;
                }
                du.form.xform_id = 0;
            } else if (xform_layer >= 0 && xform_grp != V2XformGroup::None) {
                const auto& xb = xform_groups_[xform_slot(xform_layer, xform_grp)];
                du.form.xform_id = xb.xform_id;
                du.xform_smooth_inv = xb.dev_smooth_inv;
                du.xform_sign = xb.dev_sign;
            }
        }
        du.codes_bytes = iqr::repacked_codes_bytes(du.form, du.rows, du.cols);
        du.scale_bytes = iqr::repacked_scale_bytes(du.form, du.rows, du.cols);
        du.scale2_bytes = (du.form.scale == iqr::ScaleKind::RowF32 && !du.planes.col_factor)
                              ? 0u
                              : iqr::repacked_scale2_bytes(du.form, du.rows, du.cols);
        du.aux_bytes = iqr::repacked_aux_bytes(du.form, du.rows, du.cols);
        denses.push_back(std::move(du));
        return true;
    };

    if (need_embed &&
        !add_iqr(std::string(kHfPfx) + "embed_tokens.weight", "token_embd.weight", /*is_head=*/false,
                 /*is_embed=*/true)) {
        release_all();
        return false;
    }
    if (own_head && !add_iqr("lm_head.weight", "output.weight", /*is_head=*/true)) {
        release_all();
        return false;
    }

    for (int64_t l = stage_lb; l < stage_le; ++l) {
        const std::string hp = std::string(kHfPfx) + "layers." + std::to_string(l) + ".";
        const std::string dp = "blk." + std::to_string(l) + ".";
        const bool qsa = is_qsa_layer(g, l);
        std::vector<ShardRange> sh_r, q_r, kv_r, wo_c, qkv_r, z_r, ssm_c;
        if (tp_on) {
            if (tp_manifest_.has_dense_ffn) sh_r = {tp_manifest_.ffn_slices[static_cast<size_t>(tp_rank_)]};
            if (qsa && tp_manifest_.has_attn) {
                const AttnTpMap& am = tp_manifest_.attn;
                q_r = {{am.q_heads[static_cast<size_t>(tp_rank_)].begin * 2 * am.head_dim,
                        am.q_heads[static_cast<size_t>(tp_rank_)].len * 2 * am.head_dim}};
                kv_r = {{am.kv_heads[static_cast<size_t>(tp_rank_)].begin * am.head_dim,
                         am.kv_heads[static_cast<size_t>(tp_rank_)].len * am.head_dim}};
                wo_c = {am.wo_i_slices[static_cast<size_t>(tp_rank_)]};
            } else if (!qsa && tp_manifest_.has_gdn) {
                const GdnTpMap& gm = tp_manifest_.gdn;
                const int64_t S = gm.S;
                const int64_t k0 = tp_rank_ * gm.h_k_r;
                const int64_t v0 = tp_rank_ * gm.h_v_r;
                qkv_r = {{k0 * S, gm.h_k_r * S}, {(gm.h_k + k0) * S, gm.h_k_r * S}, {(2 * gm.h_k + v0) * S, gm.h_v_r * S}};
                z_r = {{v0 * S, gm.h_v_r * S}};
                ssm_c = {gm.ssm_out_i_slices[static_cast<size_t>(tp_rank_)]};
            }
        }
        if (!add_iqr(hp + "mlp.shared_expert.gate_proj.weight", dp + "ffn_gate_shexp.weight", false, false, l,
                     V2XformGroup::MlpIn, sh_r, {}) ||
            !add_iqr(hp + "mlp.shared_expert.up_proj.weight", dp + "ffn_up_shexp.weight", false, false, l,
                     V2XformGroup::MlpIn, sh_r, {}) ||
            !add_iqr(hp + "mlp.shared_expert.down_proj.weight", dp + "ffn_down_shexp.weight", false, false, l,
                     V2XformGroup::SharedDn, {}, sh_r)) {
            release_all();
            return false;
        }
        if (!qsa) {
            if (!add_iqr(hp + "linear_attn.in_proj_qkv.weight", dp + "attn_qkv.weight", false, false, l,
                         V2XformGroup::AttnIn, qkv_r, {}) ||
                !add_iqr(hp + "linear_attn.in_proj_z.weight", dp + "attn_gate.weight", false, false, l,
                         V2XformGroup::AttnIn, z_r, {}) ||
                !add_iqr(hp + "linear_attn.out_proj.weight", dp + "ssm_out.weight", false, false, l,
                         V2XformGroup::GdnOut, {}, ssm_c)) {
                release_all();
                return false;
            }
        } else {
            if (!add_iqr(hp + "self_attn.q_proj.weight", dp + "attn_q.weight", false, false, l,
                         V2XformGroup::AttnIn, q_r, {}) ||
                !add_iqr(hp + "self_attn.k_proj.weight", dp + "attn_k.weight", false, false, l,
                         V2XformGroup::AttnIn, kv_r, {}) ||
                !add_iqr(hp + "self_attn.v_proj.weight", dp + "attn_v.weight", false, false, l,
                         V2XformGroup::AttnIn, kv_r, {}) ||
                !add_iqr(hp + "self_attn.o_proj.weight", dp + "attn_output.weight", false, false, l,
                         V2XformGroup::QsaOut, {}, wo_c)) {
                release_all();
                return false;
            }
        }
    }

    // Respect the device's single-allocation cap (including XESTRATA_MAX_ALLOC_MIB) when placing dense and MoE chunks.
    const uint64_t dev_max_alloc = strata::core::max_alloc_bytes();
    const uint64_t chunk_cap =
        (dev_max_alloc >= (64ull << 20)) ? ((dev_max_alloc / kAlign) * kAlign) : (512ull << 20);

    // Place `token_embd.weight` (~516 MiB) in mapped pinned host USM (matching NativeEmbed) so all VRAM goes to
    // dense projections, KV cache, and MoE experts; fall back to VRAM only if host USM / device alias is unavailable.
    void* embed_dev_alias = nullptr;
    std::vector<uint64_t> dense_chunk_sizes;
    uint64_t dense_total = 0;
    int64_t max_k = g.n_embd;
    for (auto& du : denses) {
        max_k = std::max<int64_t>(max_k, du.cols);
        const uint64_t need = align_up(du.codes_bytes) + align_up(du.scale_bytes) +
                              (du.scale2_bytes ? align_up(du.scale2_bytes) : 0u) +
                              (du.aux_bytes ? align_up(du.aux_bytes) : 0u);
        if (du.is_embed && !stage.load_embed_on_device && embed_host_ == nullptr && need > 0u) {
            void* hptr = nullptr;
            void* dptr = nullptr;
            if (strata::gpu::alloc_host(&hptr, static_cast<size_t>(need)) &&
                strata::gpu::device_pointer(&dptr, hptr)) {
                embed_host_ = hptr;
                embed_host_bytes_ = need;
                embed_dev_alias = dptr;
                du.on_host = true;
                uint64_t off = 0;
                du.codes_off = off;
                off += align_up(du.codes_bytes);
                du.scale_off = off;
                off += align_up(du.scale_bytes);
                if (du.scale2_bytes > 0) {
                    du.scale2_off = off;
                    off += align_up(du.scale2_bytes);
                }
                if (du.aux_bytes > 0) {
                    du.aux_off = off;
                }
                continue;
            }
            if (hptr) strata::gpu::free(hptr);
        }
        if (dense_chunk_sizes.empty() ||
            (dense_chunk_sizes.back() > 0 && dense_chunk_sizes.back() + need > chunk_cap)) {
            dense_chunk_sizes.push_back(0u);
        }
        du.chunk_idx = dense_chunk_sizes.size() - 1u;
        uint64_t off = dense_chunk_sizes.back();
        du.codes_off = off;
        off += align_up(du.codes_bytes);
        du.scale_off = off;
        off += align_up(du.scale_bytes);
        if (du.scale2_bytes > 0) {
            du.scale2_off = off;
            off += align_up(du.scale2_bytes);
        }
        if (du.aux_bytes > 0) {
            du.aux_off = off;
            off += align_up(du.aux_bytes);
        }
        dense_chunk_sizes.back() = off;
        dense_total += need;
    }

    dense_arenas_.resize(dense_chunk_sizes.size(), nullptr);
    for (size_t ci = 0; ci < dense_chunk_sizes.size(); ++ci) {
        if (dense_chunk_sizes[ci] == 0) continue;
        if (!strata::gpu::alloc_device(&dense_arenas_[ci], dense_chunk_sizes[ci])) {
            err = std::string("mix loader: dense/embed/head VRAM chunk alloc (") +
                  std::to_string(dense_chunk_sizes[ci] >> 20) + " MiB) failed: " + strata::gpu::last_error();
            release_all();
            return false;
        }
    }
    dense_bytes_ = dense_total;

    // Shared activation quantization scratch for single-token / verify-window projections (up to kWindowMaxT tokens).
    const size_t xq_bytes = static_cast<size_t>(strata::kernels::kWindowMaxT) * static_cast<size_t>(max_k);
    const size_t xs_bytes =
        static_cast<size_t>(strata::kernels::kWindowMaxT) * static_cast<size_t>(max_k / iqr::kBlockK) * sizeof(float);
    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&iq_xq_), xq_bytes) ||
        !strata::gpu::alloc_device(reinterpret_cast<void**>(&iq_xs_), xs_bytes)) {
        err = std::string("mix loader: IQR activation scratch alloc failed: ") + strata::gpu::last_error();
        release_all();
        return false;
    }

    // Parallel helper shared by dense and MoE repacking.
    const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const size_t n_workers = std::min<size_t>(std::max<size_t>(1u, hw_threads > 2u ? hw_threads - 2u : 1u), 20u);

    auto parallel_run = [&](size_t count, auto&& fn) -> bool {
        if (count == 0) return true;
        if (n_workers <= 1 || count <= 1) {
            for (size_t i = 0; i < count; ++i) {
                if (!fn(i)) return false;
            }
            return true;
        }
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        const size_t nw = std::min(n_workers, count);
        std::vector<std::thread> threads;
        threads.reserve(nw);
        for (size_t t = 0; t < nw; ++t) {
            threads.emplace_back([&] {
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    if (!fn(i)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        return !failed.load(std::memory_order_relaxed);
    };

    std::mutex err_mu;
    std::string first_err;
    auto record_err = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (first_err.empty()) first_err = msg;
    };

    // Repack host-resident embedding directly into `embed_host_` and device-resident dense chunks in parallel into
    // contiguous staging stripes before one bulk DMA upload per chunk.
    for (const auto& du : denses) {
        if (!du.on_host) continue;
        auto* hbase = static_cast<uint8_t*>(embed_host_);
        std::string rerr;
        if (!iqr::repack_weight(du.form, du.rows, du.cols, du.planes, hbase + du.codes_off, du.codes_bytes,
                                hbase + du.scale_off, du.scale_bytes,
                                du.scale2_bytes ? (hbase + du.scale2_off) : nullptr, du.scale2_bytes,
                                du.aux_bytes ? (hbase + du.aux_off) : nullptr, du.aux_bytes, &rerr)) {
            err = path;
            err += ": repack ";
            err += du.dst_name;
            err += ": ";
            err += rerr;
            release_all();
            return false;
        }
    }

    for (size_t ci = 0; ci < dense_chunk_sizes.size(); ++ci) {
        const uint64_t csz = dense_chunk_sizes[ci];
        if (csz == 0) continue;
        std::vector<size_t> idxs;
        for (size_t i = 0; i < denses.size(); ++i) {
            if (!denses[i].on_host && denses[i].chunk_idx == ci) idxs.push_back(i);
        }
        if (idxs.empty()) continue;
        uint8_t* pstage = nullptr;
        std::vector<uint8_t> vstage;
        uint8_t* sbase = nullptr;
        if (strata::gpu::alloc_host(reinterpret_cast<void**>(&pstage), static_cast<size_t>(csz))) {
            sbase = pstage;
        } else {
            vstage.resize(static_cast<size_t>(csz));
            sbase = vstage.data();
        }
        const bool ok_d = parallel_run(idxs.size(), [&](size_t j) -> bool {
            const auto& du = denses[idxs[j]];
            std::string rerr;
            if (!iqr::repack_weight(du.form, du.rows, du.cols, du.planes, sbase + du.codes_off, du.codes_bytes,
                                    sbase + du.scale_off, du.scale_bytes,
                                    du.scale2_bytes ? (sbase + du.scale2_off) : nullptr, du.scale2_bytes,
                                    du.aux_bytes ? (sbase + du.aux_off) : nullptr, du.aux_bytes, &rerr)) {
                std::string msg = path;
                msg += ": repack ";
                msg += du.dst_name;
                msg += ": ";
                msg += rerr;
                record_err(msg);
                return false;
            }
            return true;
        });
        if (!ok_d) {
            if (pstage) strata::gpu::free(pstage);
            err = first_err;
            release_all();
            return false;
        }
        const bool ok_cp = strata::gpu::copy(dense_arenas_[ci], sbase, static_cast<size_t>(csz));
        if (pstage) strata::gpu::free(pstage);
        if (!ok_cp) {
            err = std::string("mix loader: bulk upload dense chunk failed: ") + strata::gpu::last_error();
            release_all();
            return false;
        }
    }

    for (const auto& du : denses) {
        auto* dense_base =
            du.on_host ? static_cast<uint8_t*>(embed_dev_alias) : static_cast<uint8_t*>(dense_arenas_[du.chunk_idx]);
        iqr::WeightDev wdev;
        wdev.form = du.form;
        wdev.rows = du.rows;
        wdev.cols = du.cols;
        wdev.codes = dense_base + du.codes_off;
        wdev.scale = dense_base + du.scale_off;
        wdev.scale2 = du.scale2_bytes ? (dense_base + du.scale2_off) : nullptr;
        if (du.aux_bytes) {
            if (du.form.kind == iqr::Kind::Zero) wdev.zeros = dense_base + du.aux_off;
            else wdev.lut = reinterpret_cast<const int8_t*>(dense_base + du.aux_off);
        }
        wdev.xform_smooth_inv = du.xform_smooth_inv;
        wdev.xform_sign = du.xform_sign;
        dense_weights_.push_back(wdev);
        const iqr::WeightDev* wptr = &dense_weights_.back();

        WeightRef ref;
        ref.data = nullptr;
        ref.bytes = du.codes_bytes + du.scale_bytes + du.scale2_bytes + du.aux_bytes;
        ref.ne0 = du.cols;
        ref.ne1 = du.rows;
        ref.elements = static_cast<int64_t>(du.rows) * static_cast<int64_t>(du.cols);
        ref.kind = WeightKind::Verbatim;
        ref.resident = !du.on_host;
        ref.iq = wptr;
        ref.iq_xq = iq_xq_;
        ref.iq_xs = iq_xs_;
        wt.insert(du.dst_name, ref);

        if (du.is_head && head != nullptr) {
            if (!head->load_iqr(wdev, ref.bytes, err, iq_xq_, iq_xs_)) {
                release_all();
                return false;
            }
        }
    }

    // Verify tensor names, shapes, and engine forms against layout.cpp (full model or stage-local [lb, le)).
    if (tp_on) {
        if (tp_manifest_.has_attn) {
            g.n_head = tp_manifest_.attn.q_heads[static_cast<size_t>(tp_rank_)].len;
            g.n_head_kv = tp_manifest_.attn.kv_heads[static_cast<size_t>(tp_rank_)].len;
        }
        if (tp_manifest_.has_gdn) {
            g.ssm_k_heads = tp_manifest_.gdn.h_k_r;
            g.ssm_v_heads = tp_manifest_.gdn.h_v_r;
            g.ssm_conv_channels = tp_manifest_.gdn.local_qkv_channels;
            g.ssm_value_dim = tp_manifest_.gdn.h_v_r * tp_manifest_.gdn.S;
        }
        g_ = g;
    } else if (full_model) {
        if (!check_all(wt, g, err)) {
            release_all();
            return false;
        }
    } else {
        for (int64_t l = stage_lb; l < stage_le; ++l) {
            if (!check_layer(wt, g, l, err)) {
                release_all();
                return false;
            }
        }
        if (need_embed && wt.find("token_embd.weight") == nullptr) {
            err = path + ": missing stage token_embd.weight";
            release_all();
            return false;
        }
        if (own_head && (wt.find("output.weight") == nullptr || wt.find("output_hc_norm.weight") == nullptr ||
                         wt.find("output_hc_down.weight") == nullptr || wt.find("output_hc_up.weight") == nullptr)) {
            err = path + ": missing last-stage output / output_hc weights";
            release_all();
            return false;
        }
    }

    // Pre-compile oneDNN group-scaled INT8 matmul kernels on background CPU threads (zero VRAM / GPU exec)
    // during the MoE expert unpack/upload phase so the very first prompt avoids synchronous JIT stalls and
    // driver-lock contention on Intel GPUs.
    {
        std::set<std::tuple<int, int64_t, int64_t, int64_t>> seen;
        std::vector<strata::kernels::I8GroupWarmShape> warm_shapes;
        auto add_warm = [&](int out_kind, int64_t n, int64_t k, int64_t gk) {
            if (seen.emplace(out_kind, n, k, gk).second) {
                warm_shapes.push_back({out_kind, n, k, gk, false});
            }
        };
        for (const auto& dw : dense_weights_) {
            if (dw.rows <= 0 || dw.cols <= 0 || (dw.cols % iqr::kBlockK) != 0) continue;
            if (dw.rows == n_vocab_) continue;  // lm_head uses LogitsI8Kernel, not prefill group-128 matmul
            const int64_t gk = (dw.form.scale == iqr::ScaleKind::U8Group256RowBf16) ? 256 : iqr::kBlockK;
            add_warm(0, dw.rows, dw.cols, gk);
            if (dw.rows == g_.n_embd &&
                (dw.cols == g_.n_ff || dw.cols == g_.ssm_value_dim || dw.cols == g_.n_head * g_.head_dim)) {
                add_warm(1, dw.rows, dw.cols, gk);  // BF16 shared-expert / GDN / QSA output projections
            }
            if (dw.rows == g_.n_head * 2 * g_.head_dim && dw.cols == g_.n_embd) {
                add_warm(1, dw.rows, dw.cols, gk);  // BF16 QSA attn_q (query+gate) projection
            }
            if ((dw.rows == g_.ssm_conv_channels || dw.rows == g_.ssm_value_dim) && dw.cols == g_.n_embd) {
                add_warm(1, dw.rows, dw.cols, gk);  // BF16 GDN qkv / z projections
                add_warm(1, g_.ssm_conv_channels + g_.ssm_value_dim, g_.n_embd, gk);
            }
        }
        if (!warm_shapes.empty()) {
            strata::kernels::onednn_i8_group_warm_async(warm_shapes, {2048, 8192, 10240, 12288}, nullptr);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Plan MoE expert residency (profile-ordered VRAM + automatic CPU overflow).
    // -------------------------------------------------------------------------
    struct ExpertMeta {
        int32_t layer = 0;
        int32_t expert = 0;
        iqr::ExpertMatLayout gu_lay{};
        iqr::ExpertMatLayout dn_lay{};
        iqr::CanonicalPlanes gu_planes{};
        iqr::CanonicalPlanes dn_planes{};
        bool gu_has_cf = false;
        bool dn_has_cf = false;
        size_t total_bytes = 0;
        bool owned = true;
        bool on_gpu = false;
        size_t gpu_chunk = 0;
        uint64_t gu_off = 0;
        uint64_t dn_off = 0;
    };

    const int64_t L = g.n_layers;
    const int64_t L_own = stage_le - stage_lb;
    const int64_t E = g.n_expert;
    std::vector<ExpertMeta> experts(static_cast<size_t>(L_own * E));

    for (int64_t l = stage_lb; l < stage_le; ++l) {
        const auto* grp = rd.group_for_layer(static_cast<int32_t>(l));
        if (!grp || grp->n_expert != E || grp->n_slot != 2) {
            err = path + ": layer " + std::to_string(l) + " missing expected " + std::to_string(E) +
                  " x 2 MoE expert group";
            release_all();
            return false;
        }
        for (int64_t e = 0; e < E; ++e) {
            auto& em = experts[static_cast<size_t>((l - stage_lb) * E + e)];
            em.layer = static_cast<int32_t>(l);
            em.expert = static_cast<int32_t>(e);
            const auto& ge = rd.expert_entry(*grp, static_cast<int32_t>(e), 0);
            const auto& de = rd.expert_entry(*grp, static_cast<int32_t>(e), 1);
            iqr::Form gf{}, df{};
            int gr = 0, gc = 0, dr = 0, dc = 0;
            std::string perr;
            if (!iqr::extract_canonical_planes(rd, ge, gf, gr, gc, em.gu_planes, &perr)) {
                err = path;
                err += ": L";
                err += std::to_string(l);
                err += " E";
                err += std::to_string(e);
                err += " GU: ";
                err += perr;
                release_all();
                return false;
            }
            if (!iqr::extract_canonical_planes(rd, de, df, dr, dc, em.dn_planes, &perr)) {
                err = path;
                err += ": L";
                err += std::to_string(l);
                err += " E";
                err += std::to_string(e);
                err += " DN: ";
                err += perr;
                release_all();
                return false;
            }
            if (gr != 2 * g.n_ff || gc != g.n_embd || dr != g.n_embd || dc != g.n_ff) {
                err = path + ": L" + std::to_string(l) + " E" + std::to_string(e) + " shape mismatch";
                release_all();
                return false;
            }
            if (is_mix_v2_) {
                gf.xform_id = xform_groups_[xform_slot(l, V2XformGroup::MlpIn)].xform_id;
                df.xform_id = xform_groups_[xform_slot(l, V2XformGroup::MoeDn)].xform_id;
            }
            em.gu_has_cf = (gf.scale == iqr::ScaleKind::RowF32 && em.gu_planes.col_factor != nullptr);
            em.dn_has_cf = (df.scale == iqr::ScaleKind::RowF32 && em.dn_planes.col_factor != nullptr);
            em.gu_lay = iqr::make_expert_mat_layout(gf, gr, gc, em.gu_has_cf);
            em.dn_lay = iqr::make_expert_mat_layout(df, dr, dc, em.dn_has_cf);
            em.owned = !(tp_on && tp_manifest_.has_moe && !tp_manifest_.moe.is_owned(l, e, tp_rank_));
            em.total_bytes = em.owned ? (align_up(em.gu_lay.total_bytes) + align_up(em.dn_lay.total_bytes)) : 0u;
        }
    }

    // Build residency order: descending profile weight when a profile exists, else sequential (layer, expert).
    std::vector<size_t> order(experts.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::vector<float> score(experts.size(), 1.0f);
    if (rd.profile_count() > 0 && rd.profile() != nullptr) {
        score.assign(experts.size(), 0.0f);
        const auto* prof = rd.profile();
        for (size_t i = 0; i < rd.profile_count(); ++i) {
            const int32_t pl = prof[i].layer;
            const int32_t pe = prof[i].expert;
            if (pl >= stage_lb && pl < stage_le && pe >= 0 && pe < E) {
                score[static_cast<size_t>(pl - stage_lb) * static_cast<size_t>(E) + static_cast<size_t>(pe)] =
                    prof[i].share;
            }
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });
    }

    const uint64_t fixed_used = plain_bytes_ + dense_bytes_ + xform_bytes_ + static_cast<uint64_t>(xq_bytes + xs_bytes);
    uint64_t all_experts_bytes = 0;
    for (const auto& em : experts) all_experts_bytes += static_cast<uint64_t>(em.total_bytes);
    if (budget_fn) {
        vram_budget_bytes = budget_fn(wt, fixed_used, all_experts_bytes);
    }
    const uint64_t moe_budget_total = (vram_budget_bytes > fixed_used) ? (vram_budget_bytes - fixed_used) : 0u;

    std::vector<uint64_t> moe_chunk_sizes;
    uint64_t gpu_total = 0;
    uint64_t cpu_off = 0;
    std::vector<uint64_t> layer_cpu_off(static_cast<size_t>(L), 0u);
    std::vector<uint64_t> layer_cpu_bytes(static_cast<size_t>(L), 0u);
    uint64_t max_layer_cpu_bytes = 0;

    auto plan_placement = [&](uint64_t gpu_cap) {
        moe_chunk_sizes.clear();
        gpu_total = 0;
        gpu_experts_ = 0;
        cpu_experts_ = 0;
        for (size_t idx : order) {
            auto& em = experts[idx];
            if (!em.owned) {
                em.on_gpu = false;
                em.gpu_chunk = 0;
                em.gu_off = 0;
                em.dn_off = 0;
                continue;
            }
            const uint64_t need = static_cast<uint64_t>(em.total_bytes);
            if (gpu_total + need <= gpu_cap) {
                if (moe_chunk_sizes.empty() ||
                    (moe_chunk_sizes.back() > 0 && moe_chunk_sizes.back() + need > chunk_cap)) {
                    moe_chunk_sizes.push_back(0u);
                }
                em.on_gpu = true;
                em.gpu_chunk = moe_chunk_sizes.size() - 1u;
                uint64_t off = moe_chunk_sizes.back();
                em.gu_off = off;
                off += align_up(em.gu_lay.total_bytes);
                em.dn_off = off;
                off += align_up(em.dn_lay.total_bytes);
                moe_chunk_sizes.back() = off;
                gpu_total += need;
                ++gpu_experts_;
            } else {
                em.on_gpu = false;
                em.gpu_chunk = 0;
                em.gu_off = 0;
                em.dn_off = 0;
                ++cpu_experts_;
            }
        }
        // Lay out CPU overflow experts contiguously per layer so prefill streams an entire layer's overflow experts
        // to the dedicated reusable GPU slab in a single bulk PCIe DMA overlapped with Attention / GPU MoE.
        cpu_off = 0;
        max_layer_cpu_bytes = 0;
        for (int64_t l = stage_lb; l < stage_le; ++l) {
            const uint64_t l0 = cpu_off;
            for (int64_t e = 0; e < E; ++e) {
                auto& em = experts[static_cast<size_t>((l - stage_lb) * E + e)];
                if (!em.owned || em.on_gpu) continue;
                em.gu_off = cpu_off;
                cpu_off += align_up(em.gu_lay.total_bytes);
                em.dn_off = cpu_off;
                cpu_off += align_up(em.dn_lay.total_bytes);
            }
            layer_cpu_off[static_cast<size_t>(l)] = l0;
            layer_cpu_bytes[static_cast<size_t>(l)] = cpu_off - l0;
            max_layer_cpu_bytes = std::max(max_layer_cpu_bytes, layer_cpu_bytes[static_cast<size_t>(l)]);
        }
    };

    // Deterministic slab reservation (v5 §3.1.1):
    // 1. Check full-fit with slab = 0 first (no slab on all-resident stages).
    // 2. Otherwise reserve fixed upper bound slab_est = max_l align256(sum_e c(l,e)) without iterative shrinking.
    //    If slab_est alone does not fit, fall back to slab disabled (full CPU overflow prefill).
    bool allow_slab = true;
    if (all_experts_bytes <= moe_budget_total) {
        plan_placement(moe_budget_total);
    } else {
        uint64_t slab_est = 0;
        for (int64_t l = stage_lb; l < stage_le; ++l) {
            uint64_t lsum = 0;
            for (int64_t e = 0; e < E; ++e) {
                lsum += static_cast<uint64_t>(experts[static_cast<size_t>((l - stage_lb) * E + e)].total_bytes);
            }
            slab_est = std::max(slab_est, align_up(lsum));
        }
        if (slab_est < moe_budget_total) {
            plan_placement(moe_budget_total - slab_est);
        } else {
            allow_slab = false;
            plan_placement(moe_budget_total);
        }
    }

    moe_vram_chunks_.resize(moe_chunk_sizes.size(), nullptr);
    for (size_t ci = 0; ci < moe_chunk_sizes.size(); ++ci) {
        if (moe_chunk_sizes[ci] == 0) continue;
        if (!strata::gpu::alloc_device(&moe_vram_chunks_[ci], moe_chunk_sizes[ci])) {
            err = std::string("mix loader: MoE VRAM chunk alloc (") +
                  std::to_string(moe_chunk_sizes[ci] >> 20) + " MiB) failed: " + strata::gpu::last_error();
            release_all();
            return false;
        }
    }
    moe_vram_bytes_ = gpu_total;
    uint8_t* moe_cpu_base = nullptr;
    if (cpu_off > 0) {
        // Prefer pinned host USM so per-layer overflow PCIe streaming transfers at full DMA bandwidth.
        if (strata::gpu::alloc_host(&moe_cpu_pinned_, static_cast<size_t>(cpu_off))) {
            std::memset(moe_cpu_pinned_, 0, static_cast<size_t>(cpu_off));
            moe_cpu_base = static_cast<uint8_t*>(moe_cpu_pinned_);
        } else {
            moe_cpu_arena_.resize(static_cast<size_t>(cpu_off), 0u);
            moe_cpu_base = moe_cpu_arena_.data();
        }
        moe_cpu_bytes_ = cpu_off;

        // Pre-allocate the dedicated single-layer PCIe stream slab up front so pointer tables bind once at load time
        // (zero mid-prefill stream_sync) and prefill never degrades to CPU overflow fallback.
        if (allow_slab && max_layer_cpu_bytes > 0) {
            const uint64_t slab_bytes = align_up(max_layer_cpu_bytes);
            if (strata::gpu::alloc_device(&d_stream_slab_, static_cast<size_t>(slab_bytes))) {
                d_stream_slab_bytes_ = static_cast<size_t>(slab_bytes);
            }
        }
        // Dedicated copy stream + sync events for overlapping layer L+1 DMA with layer L compute, and for overlapping
        // decode GPU MoE with CPU overflow compute.
        copy_stream_ = strata::gpu::stream_create_copy();
        if (copy_stream_) {
            if (!strata::gpu::event_create(&ev_slab_ready_, false) ||
                !strata::gpu::event_create(&ev_slab_done_, false)) {
                if (ev_slab_ready_) { strata::gpu::event_destroy(ev_slab_ready_); ev_slab_ready_ = nullptr; }
                if (ev_slab_done_) { strata::gpu::event_destroy(ev_slab_done_); ev_slab_done_ = nullptr; }
                strata::gpu::stream_destroy(copy_stream_);
                copy_stream_ = nullptr;
            }
        }
        (void) strata::gpu::event_create(&ev_d2h_done_, false);
    }

    // Repack every expert in parallel across physical CPU cores and upload GPU chunks in large contiguous stripes
    // (<= 256 MiB host staging, preferring pinned host USM so Level Zero / CUDA / HIP transfer at full PCIe speed).

    // 1) CPU overflow experts repack directly into moe_cpu_arena_ in parallel.
    std::vector<size_t> cpu_list;
    std::vector<std::vector<size_t>> gpu_by_chunk(moe_chunk_sizes.size());
    for (size_t idx = 0; idx < experts.size(); ++idx) {
        if (!experts[idx].owned) continue;
        if (experts[idx].on_gpu) gpu_by_chunk[experts[idx].gpu_chunk].push_back(idx);
        else cpu_list.push_back(idx);
    }
    if (!cpu_list.empty()) {
        const bool ok_cpu = parallel_run(cpu_list.size(), [&](size_t j) -> bool {
            const auto& em = experts[cpu_list[j]];
            std::string rerr;
            if (!iqr::repack_expert_mat(em.gu_lay, em.gu_planes, moe_cpu_base + em.gu_off, em.gu_lay.total_bytes,
                                        &rerr) ||
                !iqr::repack_expert_mat(em.dn_lay, em.dn_planes, moe_cpu_base + em.dn_off, em.dn_lay.total_bytes,
                                        &rerr)) {
                std::string msg = path;
                msg += ": CPU repack L";
                msg += std::to_string(em.layer);
                msg += " E";
                msg += std::to_string(em.expert);
                msg += ": ";
                msg += rerr;
                record_err(msg);
                return false;
            }
            return true;
        });
        if (!ok_cpu) {
            err = first_err;
            release_all();
            return false;
        }
    }

    // 2) GPU experts: repack each chunk in <= 256 MiB stripes in parallel, then bulk-copy each stripe once.
    constexpr uint64_t kStripeMaxBytes = 256ull << 20;
    uint64_t max_stripe_need = 0;
    for (size_t ci = 0; ci < gpu_by_chunk.size(); ++ci) {
        auto& list = gpu_by_chunk[ci];
        if (list.empty()) continue;
        std::sort(list.begin(), list.end(), [&](size_t a, size_t b) { return experts[a].gu_off < experts[b].gu_off; });
        size_t pos = 0;
        while (pos < list.size()) {
            const uint64_t s0 = experts[list[pos]].gu_off;
            size_t end = pos + 1;
            uint64_t s_end = experts[list[pos]].dn_off + align_up(experts[list[pos]].dn_lay.total_bytes);
            while (end < list.size()) {
                const uint64_t cand_end = experts[list[end]].dn_off + align_up(experts[list[end]].dn_lay.total_bytes);
                if (cand_end - s0 > kStripeMaxBytes) break;
                s_end = cand_end;
                ++end;
            }
            max_stripe_need = std::max(max_stripe_need, s_end - s0);
            pos = end;
        }
    }

    uint8_t* pinned_stage = nullptr;
    std::vector<uint8_t> vec_stage;
    uint8_t* stage_base = nullptr;
    if (max_stripe_need > 0) {
        if (strata::gpu::alloc_host(reinterpret_cast<void**>(&pinned_stage), static_cast<size_t>(max_stripe_need))) {
            stage_base = pinned_stage;
        } else {
            vec_stage.resize(static_cast<size_t>(max_stripe_need));
            stage_base = vec_stage.data();
        }
    }

    for (size_t ci = 0; ci < gpu_by_chunk.size(); ++ci) {
        const auto& list = gpu_by_chunk[ci];
        if (list.empty()) continue;
        auto* moe_gpu_base = static_cast<uint8_t*>(moe_vram_chunks_[ci]);
        size_t pos = 0;
        while (pos < list.size()) {
            const uint64_t s0 = experts[list[pos]].gu_off;
            size_t end = pos + 1;
            uint64_t s_end = experts[list[pos]].dn_off + align_up(experts[list[pos]].dn_lay.total_bytes);
            while (end < list.size()) {
                const uint64_t cand_end = experts[list[end]].dn_off + align_up(experts[list[end]].dn_lay.total_bytes);
                if (cand_end - s0 > kStripeMaxBytes) break;
                s_end = cand_end;
                ++end;
            }
            const size_t stripe_bytes = static_cast<size_t>(s_end - s0);
            const bool ok_st = parallel_run(end - pos, [&](size_t j) -> bool {
                const auto& em = experts[list[pos + j]];
                std::string rerr;
                if (!iqr::repack_expert_mat(em.gu_lay, em.gu_planes, stage_base + (em.gu_off - s0),
                                            em.gu_lay.total_bytes, &rerr) ||
                    !iqr::repack_expert_mat(em.dn_lay, em.dn_planes, stage_base + (em.dn_off - s0),
                                            em.dn_lay.total_bytes, &rerr)) {
                    std::string msg = path;
                    msg += ": GPU repack L";
                    msg += std::to_string(em.layer);
                    msg += " E";
                    msg += std::to_string(em.expert);
                    msg += ": ";
                    msg += rerr;
                    record_err(msg);
                    return false;
                }
                return true;
            });
            if (!ok_st) {
                if (pinned_stage) strata::gpu::free(pinned_stage);
                err = first_err;
                release_all();
                return false;
            }
            if (!strata::gpu::copy(moe_gpu_base + s0, stage_base, stripe_bytes)) {
                if (pinned_stage) strata::gpu::free(pinned_stage);
                err = path + ": bulk upload MoE stripe failed: " + strata::gpu::last_error();
                release_all();
                return false;
            }
            pos = end;
        }
    }
    if (pinned_stage) strata::gpu::free(pinned_stage);

    // -------------------------------------------------------------------------
    // 4. Build per-layer Mode 3 pointer-table buckets (GPU + CPU overflow).
    // -------------------------------------------------------------------------
    static const int mapped_ovf_mode = parse_mix_mapped_overflow_env();
    int mapped_max_t = 0;
    if (moe_cpu_pinned_ != nullptr && cpu_experts_ > 0 && mapped_ovf_mode != 0) {
        if (mapped_ovf_mode == 1) {
            mapped_max_t = 1;
        } else if (mapped_ovf_mode == 8) {
            mapped_max_t = 8;
        } else if (moe_cpu_bytes_ <= (uint64_t{3} << 29) && gpu_experts_ * 5u >= (gpu_experts_ + cpu_experts_) * 4u) {
            // Auto mode defaults to T==1 mapped overflow + resident T=1 graph capture (accelerating V(1) decode
            // without saturating low-bandwidth PCIe links at T=2..8 where overlapped CPU AVX2/AVX-512 wins).
            // On HIP (high-bandwidth host-mapped PCIe zero-copy, e.g. RX 9060 XT Gen4 x16), small overflow
            // (<= 1.0 GiB and >= 85% GPU-resident) wins across T<=8 as well.
            const bool is_hip = (strata::core::device_info(0).backend == "HIP");
            const bool hip_wide_ok =
                is_hip && moe_cpu_bytes_ <= (uint64_t{1} << 30) &&
                gpu_experts_ * 20u >= (gpu_experts_ + cpu_experts_) * 17u;
            mapped_max_t = hip_wide_ok ? 8 : 1;
        }
    }
    decode_mapped_max_t_ = mapped_max_t;
    bool want_decode_mapped = (decode_mapped_max_t_ > 0);

    // Record immutable overflow shadow metadata so MixHelperGpu can attach/detach cleanly without reopening the file.
    ++overflow_gen_;
    overflow_meta_.clear();
    overflow_meta_.reserve(cpu_list.size());
    {
        std::vector<int32_t> rank_of(experts.size(), 0);
        for (size_t r = 0; r < order.size(); ++r) rank_of[order[r]] = static_cast<int32_t>(r);
        for (size_t idx : order) {
            const auto& em = experts[idx];
            if (!em.owned || em.on_gpu) continue;
            OverflowExpertMeta om;
            om.layer = em.layer;
            om.expert = em.expert;
            om.gu_lay = em.gu_lay;
            om.dn_lay = em.dn_lay;
            om.gu_has_cf = em.gu_has_cf;
            om.dn_has_cf = em.dn_has_cf;
            om.gu_off = em.gu_off;
            om.dn_off = em.dn_off;
            om.total_bytes = static_cast<uint64_t>(em.total_bytes);
            om.score = score[idx];
            om.rank = rank_of[idx];
            overflow_meta_.push_back(om);
        }
    }

    layers_.resize(static_cast<size_t>(L));
    for (int64_t l = stage_lb; l < stage_le; ++l) {
        auto& lay = layers_[static_cast<size_t>(l)];
        lay.is_gpu_res.assign(static_cast<size_t>(E), 0u);
        lay.is_helper_res.assign(static_cast<size_t>(E), 0u);
        std::vector<int32_t> gpu_live(static_cast<size_t>(E), -1);
        lay.cpu_live_res_slot.assign(static_cast<size_t>(E), -1);
        lay.decode_residual_live_slot.assign(static_cast<size_t>(E), -1);

        struct BucketBuild {
            iqr::ExpertMatLayout mat{};
            HostPtrTable host{};
            int n_experts = 0;
        };
        std::map<FormKey, BucketBuild> gpu_gu_map, gpu_dn_map, cpu_gu_map, cpu_dn_map, mapped_gu_map, mapped_dn_map;

        auto record_mat = [&](std::map<FormKey, BucketBuild>& bmap, const iqr::ExpertMatLayout& mlay, bool has_cf,
                              const uint8_t* base_addr, int64_t e) {
            const FormKey fk = make_form_key(mlay.form, has_cf);
            auto it = bmap.find(fk);
            if (it == bmap.end()) {
                BucketBuild bb;
                bb.mat = mlay;
                bb.host.codes.assign(static_cast<size_t>(E), 0u);
                bb.host.scale.assign(static_cast<size_t>(E), 0u);
                if (mlay.has_scale2) bb.host.scale2.assign(static_cast<size_t>(E), 0u);
                if (mlay.has_aux) bb.host.aux.assign(static_cast<size_t>(E), 0u);
                it = bmap.emplace(fk, std::move(bb)).first;
            }
            const auto base_u64 = reinterpret_cast<uintptr_t>(base_addr);
            it->second.host.codes[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.codes_off);
            it->second.host.scale[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.scale_off);
            if (mlay.has_scale2)
                it->second.host.scale2[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.scale2_off);
            if (mlay.has_aux)
                it->second.host.aux[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.aux_off);
            ++it->second.n_experts;
        };

        for (int64_t e = 0; e < E; ++e) {
            const auto& em = experts[static_cast<size_t>((l - stage_lb) * E + e)];
            if (!em.owned) continue;
            if (em.on_gpu) {
                const auto* moe_gpu_base = static_cast<const uint8_t*>(moe_vram_chunks_[em.gpu_chunk]);
                lay.has_gpu = true;
                lay.is_gpu_res[static_cast<size_t>(e)] = 1u;
                gpu_live[static_cast<size_t>(e)] = static_cast<int32_t>(e);
                record_mat(gpu_gu_map, em.gu_lay, em.gu_has_cf, moe_gpu_base + em.gu_off, e);
                record_mat(gpu_dn_map, em.dn_lay, em.dn_has_cf, moe_gpu_base + em.dn_off, e);
                if (want_decode_mapped) {
                    record_mat(mapped_gu_map, em.gu_lay, em.gu_has_cf, moe_gpu_base + em.gu_off, e);
                    record_mat(mapped_dn_map, em.dn_lay, em.dn_has_cf, moe_gpu_base + em.dn_off, e);
                }
            } else {
                lay.has_cpu = true;
                lay.cpu_live_res_slot[static_cast<size_t>(e)] = static_cast<int32_t>(e);
                lay.decode_residual_live_slot[static_cast<size_t>(e)] = static_cast<int32_t>(e);
                record_mat(cpu_gu_map, em.gu_lay, em.gu_has_cf, moe_cpu_base + em.gu_off, e);
                record_mat(cpu_dn_map, em.dn_lay, em.dn_has_cf, moe_cpu_base + em.dn_off, e);
                if (want_decode_mapped) {
                    record_mat(mapped_gu_map, em.gu_lay, em.gu_has_cf, moe_cpu_base + em.gu_off, e);
                    record_mat(mapped_dn_map, em.dn_lay, em.dn_has_cf, moe_cpu_base + em.dn_off, e);
                }
            }
        }

        auto upload_dev_buckets = [&](std::map<FormKey, BucketBuild>& bmap,
                                      std::vector<iqr::MoeExpertWeights>& dst_buckets,
                                      std::vector<DevicePtrTable>& dst_ptrs, const XformGroupBuf* xf_buf) -> bool {
            for (auto& [k, bb] : bmap) {
                (void) k;
                DevicePtrTable dt{};
                const size_t ptr_bytes = static_cast<size_t>(E) * sizeof(uint64_t);
                if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.codes), ptr_bytes) ||
                    !strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.scale), ptr_bytes) ||
                    !strata::gpu::copy(dt.codes, bb.host.codes.data(), ptr_bytes) ||
                    !strata::gpu::copy(dt.scale, bb.host.scale.data(), ptr_bytes)) {
                    err = std::string("mix loader: pointer table alloc/upload failed: ") + strata::gpu::last_error();
                    if (dt.codes) strata::gpu::free(dt.codes);
                    if (dt.scale) strata::gpu::free(dt.scale);
                    return false;
                }
                if (!bb.host.scale2.empty()) {
                    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.scale2), ptr_bytes) ||
                        !strata::gpu::copy(dt.scale2, bb.host.scale2.data(), ptr_bytes)) {
                        err = std::string("mix loader: scale2 pointer table failed: ") + strata::gpu::last_error();
                        strata::gpu::free(dt.codes);
                        strata::gpu::free(dt.scale);
                        if (dt.scale2) strata::gpu::free(dt.scale2);
                        return false;
                    }
                }
                if (!bb.host.aux.empty()) {
                    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.aux), ptr_bytes) ||
                        !strata::gpu::copy(dt.aux, bb.host.aux.data(), ptr_bytes)) {
                        err = std::string("mix loader: aux pointer table failed: ") + strata::gpu::last_error();
                        strata::gpu::free(dt.codes);
                        strata::gpu::free(dt.scale);
                        if (dt.scale2) strata::gpu::free(dt.scale2);
                        if (dt.aux) strata::gpu::free(dt.aux);
                        return false;
                    }
                }
                dst_ptrs.push_back(dt);
                iqr::MoeExpertWeights mw;
                mw.mat = bb.mat;
                mw.n_expert = static_cast<int>(E);
                mw.n_active = bb.n_experts;
                mw.codes_ptrs = dt.codes;
                mw.scale_ptrs = dt.scale;
                mw.scale2_ptrs = dt.scale2;
                mw.aux_ptrs = dt.aux;
                if (xf_buf != nullptr) {
                    mw.xform_smooth_inv = xf_buf->dev_smooth_inv;
                    mw.xform_sign = xf_buf->dev_sign;
                }
                dst_buckets.push_back(mw);
            }
            return true;
        };

        const XformGroupBuf* xf_gu = is_mix_v2_ ? &xform_groups_[xform_slot(l, V2XformGroup::MlpIn)] : nullptr;
        const XformGroupBuf* xf_dn = is_mix_v2_ ? &xform_groups_[xform_slot(l, V2XformGroup::MoeDn)] : nullptr;

        if (lay.has_gpu) {
            if (!upload_dev_buckets(gpu_gu_map, lay.gpu_gu, lay.gpu_ptrs, xf_gu) ||
                !upload_dev_buckets(gpu_dn_map, lay.gpu_dn, lay.gpu_ptrs, xf_dn)) {
                release_all();
                return false;
            }
            if (lay.has_cpu) {
                const size_t live_bytes = static_cast<size_t>(E) * sizeof(int32_t);
                if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&lay.gpu_live_res_slot), live_bytes) ||
                    !strata::gpu::copy(lay.gpu_live_res_slot, gpu_live.data(), live_bytes)) {
                    err = std::string("mix loader: live_res_slot upload failed: ") + strata::gpu::last_error();
                    release_all();
                    return false;
                }
            }
        }
        if (want_decode_mapped && lay.has_cpu) {
            std::string saved_err = err;
            if (upload_dev_buckets(mapped_gu_map, lay.mapped_gu, lay.mapped_ptrs, xf_gu) &&
                upload_dev_buckets(mapped_dn_map, lay.mapped_dn, lay.mapped_ptrs, xf_dn)) {
                lay.decode_mapped_ready = true;
            } else {
                err = saved_err;
                want_decode_mapped = false;
                decode_mapped_max_t_ = 0;
                for (int64_t pl = stage_lb; pl <= l; ++pl) {
                    auto& play = layers_[static_cast<size_t>(pl)];
                    for (auto& p : play.mapped_ptrs) {
                        if (p.codes) strata::gpu::free(p.codes);
                        if (p.scale) strata::gpu::free(p.scale);
                        if (p.scale2) strata::gpu::free(p.scale2);
                        if (p.aux) strata::gpu::free(p.aux);
                    }
                    play.mapped_ptrs.clear();
                    play.mapped_gu.clear();
                    play.mapped_dn.clear();
                    play.decode_mapped_ready = false;
                }
            }
        }

        auto store_cpu_buckets = [&](std::map<FormKey, BucketBuild>& bmap,
                                     std::vector<iqr::MoeExpertWeights>& dst_buckets,
                                     const XformGroupBuf* xf_buf) {
            for (auto& [k, bb] : bmap) {
                (void) k;
                lay.cpu_ptrs.push_back(std::move(bb.host));
                const auto& hp = lay.cpu_ptrs.back();
                iqr::MoeExpertWeights mw;
                mw.mat = bb.mat;
                mw.n_expert = static_cast<int>(E);
                mw.n_active = bb.n_experts;
                mw.codes_ptrs = hp.codes.data();
                mw.scale_ptrs = hp.scale.data();
                mw.scale2_ptrs = hp.scale2.empty() ? nullptr : hp.scale2.data();
                mw.aux_ptrs = hp.aux.empty() ? nullptr : hp.aux.data();
                if (xf_buf != nullptr && xf_buf->fwht_block > 0) {
                    mw.xform_smooth_inv = xf_buf->host_smooth_inv.data();
                    mw.xform_sign = xf_buf->host_sign.data();
                }
                dst_buckets.push_back(mw);
            }
        };

        if (lay.has_cpu) {
            lay.cpu_blob_off = layer_cpu_off[static_cast<size_t>(l)];
            lay.cpu_blob_bytes = layer_cpu_bytes[static_cast<size_t>(l)];
            lay.cpu_ptrs.reserve(cpu_gu_map.size() + cpu_dn_map.size());
            store_cpu_buckets(cpu_gu_map, lay.cpu_gu, xf_gu);
            store_cpu_buckets(cpu_dn_map, lay.cpu_dn, xf_dn);

            // Prepare PCIe streaming pointer-table placeholders & relative offsets (from lay.cpu_blob_off) so
            // prefill (T >= 16) can upload this layer's overflow experts in one DMA and run GPU MoE MMA directly.
            const auto layer_host_base = reinterpret_cast<uintptr_t>(moe_cpu_base + lay.cpu_blob_off);
            const size_t ptr_bytes = static_cast<size_t>(E) * sizeof(uint64_t);
            auto init_stream_buckets = [&](const std::vector<iqr::MoeExpertWeights>& src_buckets,
                                           std::vector<iqr::MoeExpertWeights>& dst_buckets,
                                           const XformGroupBuf* xf_buf) -> bool {
                for (const auto& src : src_buckets) {
                    HostPtrTable rel;
                    rel.codes.assign(static_cast<size_t>(E), 0u);
                    rel.scale.assign(static_cast<size_t>(E), 0u);
                    if (src.scale2_ptrs) rel.scale2.assign(static_cast<size_t>(E), 0u);
                    if (src.aux_ptrs) rel.aux.assign(static_cast<size_t>(E), 0u);
                    for (int64_t e = 0; e < E; ++e) {
                        if (src.codes_ptrs[e] != 0u) {
                            rel.codes[static_cast<size_t>(e)] =
                                src.codes_ptrs[e] - static_cast<uint64_t>(layer_host_base) + 1u;
                            rel.scale[static_cast<size_t>(e)] =
                                src.scale_ptrs[e] - static_cast<uint64_t>(layer_host_base) + 1u;
                            if (src.scale2_ptrs && src.scale2_ptrs[e] != 0u) {
                                rel.scale2[static_cast<size_t>(e)] =
                                    src.scale2_ptrs[e] - static_cast<uint64_t>(layer_host_base) + 1u;
                            }
                            if (src.aux_ptrs && src.aux_ptrs[e] != 0u) {
                                rel.aux[static_cast<size_t>(e)] =
                                    src.aux_ptrs[e] - static_cast<uint64_t>(layer_host_base) + 1u;
                            }
                        }
                    }
                    DevicePtrTable dt{};
                    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.codes), ptr_bytes) ||
                        !strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.scale), ptr_bytes)) {
                        if (dt.codes) strata::gpu::free(dt.codes);
                        if (dt.scale) strata::gpu::free(dt.scale);
                        return false;
                    }
                    if (!rel.scale2.empty() &&
                        !strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.scale2), ptr_bytes)) {
                        strata::gpu::free(dt.codes);
                        strata::gpu::free(dt.scale);
                        return false;
                    }
                    if (!rel.aux.empty() && !strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.aux), ptr_bytes)) {
                        strata::gpu::free(dt.codes);
                        strata::gpu::free(dt.scale);
                        if (dt.scale2) strata::gpu::free(dt.scale2);
                        return false;
                    }
                    lay.stream_rel_ptrs.push_back(std::move(rel));
                    lay.stream_ptrs.push_back(dt);
                    iqr::MoeExpertWeights mw = src;
                    mw.codes_ptrs = dt.codes;
                    mw.scale_ptrs = dt.scale;
                    mw.scale2_ptrs = dt.scale2;
                    mw.aux_ptrs = dt.aux;
                    if (xf_buf != nullptr) {
                        mw.xform_smooth_inv = xf_buf->dev_smooth_inv;
                        mw.xform_sign = xf_buf->dev_sign;
                    }
                    dst_buckets.push_back(mw);
                }
                return true;
            };
            const size_t live_bytes = static_cast<size_t>(E) * sizeof(int32_t);
            if (!init_stream_buckets(lay.cpu_gu, lay.stream_gu, xf_gu) ||
                !init_stream_buckets(lay.cpu_dn, lay.stream_dn, xf_dn) ||
                !strata::gpu::alloc_device(reinterpret_cast<void**>(&lay.stream_live_res_slot), live_bytes) ||
                !strata::gpu::copy(lay.stream_live_res_slot, lay.cpu_live_res_slot.data(), live_bytes)) {
                // Non-fatal: prefill will fall back to batched CPU overflow if device pointer tables could not be allocated.
                for (auto& p : lay.stream_ptrs) {
                    if (p.codes) strata::gpu::free(p.codes);
                    if (p.scale) strata::gpu::free(p.scale);
                    if (p.scale2) strata::gpu::free(p.scale2);
                    if (p.aux) strata::gpu::free(p.aux);
                }
                lay.stream_ptrs.clear();
                lay.stream_rel_ptrs.clear();
                lay.stream_gu.clear();
                lay.stream_dn.clear();
                if (lay.stream_live_res_slot) {
                    strata::gpu::free(lay.stream_live_res_slot);
                    lay.stream_live_res_slot = nullptr;
                }
            }
            if (d_stream_slab_ != nullptr && !lay.stream_ptrs.empty()) {
                std::string berr;
                if (!bind_stream_slab(lay, d_stream_slab_, nullptr, berr)) {
                    lay.stream_bound_slab = 0;
                }
            }
        }
    }

    if (!strata::gpu::device_sync()) {
        err = std::string("mix loader: device sync failed: ") + strata::gpu::last_error();
        release_all();
        return false;
    }

    rd.drop_blob_cache();
    rd.close();
    // MIX1 stores Hugging Face safetensors GDN heads directly (repeat_interleave / grouped pairing),
    // unlike GGUF's tiled modulo pairing.
    strata::kernels::gdn_set_grouped_heads(true);

    if (decode_mapped_max_t_ > 0) {
        std::fprintf(stderr,
                     "xestrata: MIX decode mapped overflow active for T<=%d (%.2f GiB pinned host USM, %zu/%zu "
                     "experts GPU; XESTRATA_MIX_MAPPED_OVERFLOW=0|1|8)\n",
                     decode_mapped_max_t_, static_cast<double>(moe_cpu_bytes_) / (1024.0 * 1024.0 * 1024.0),
                     gpu_experts_, gpu_experts_ + cpu_experts_);
    }

    loaded_ = true;
    return true;
}

bool MixLoader::reserve_moe_scratch(int max_t, int top_k, std::string& err) {
    if (!loaded_ || max_t <= 0 || top_k <= 0) return true;
    return ensure_moe_scratch(max_t, top_k, err);
}

bool MixLoader::ensure_moe_scratch(int T, int top_k, std::string& err) {
    namespace iqr = strata::kernels::iqr;
    const size_t need = iqr::moe_ffn_scratch_bytes(T, top_k, static_cast<int>(g_.n_expert), static_cast<int>(g_.n_embd),
                                                   static_cast<int>(g_.n_ff), /*has_gate=*/true, /*bf16_io=*/false,
                                                   iqr::ActScaleMode::Group128);
    if (moe_scratch_bytes_ >= need) return true;
    if (moe_scratch_) {
        strata::gpu::device_sync();
        strata::gpu::free(moe_scratch_);
        moe_scratch_ = nullptr;
        moe_scratch_bytes_ = 0;
    }
    if (!strata::gpu::alloc_device(&moe_scratch_, need)) {
        err = std::string("mix loader: MoE scratch alloc failed: ") + strata::gpu::last_error();
        return false;
    }
    moe_scratch_bytes_ = need;
    return true;
}

bool MixLoader::ensure_cpu_out_dev(size_t elems, std::string& err) {
    if (d_cpu_out_elems_ >= elems) return true;
    if (d_cpu_out_) {
        strata::gpu::device_sync();
        strata::gpu::free(d_cpu_out_);
        d_cpu_out_ = nullptr;
        d_cpu_out_elems_ = 0;
    }
    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&d_cpu_out_), elems * sizeof(float))) {
        err = std::string("mix loader: CPU MoE merge buffer alloc failed: ") + strata::gpu::last_error();
        return false;
    }
    d_cpu_out_elems_ = elems;
    return true;
}

bool MixLoader::ensure_helper_out_dev(size_t elems, std::string& err) {
    if (d_helper_out_elems_ >= elems) return true;
    if (d_helper_out_) {
        strata::gpu::device_sync();
        strata::gpu::free(d_helper_out_);
        d_helper_out_ = nullptr;
        d_helper_out_elems_ = 0;
    }
    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&d_helper_out_), elems * sizeof(float))) {
        err = std::string("mix loader: helper MoE merge buffer alloc failed: ") + strata::gpu::last_error();
        return false;
    }
    d_helper_out_elems_ = elems;
    return true;
}

bool MixLoader::open_helper(int helper_dev, uint64_t vram_cap_bytes, std::string& err, bool fit, int max_t, int top_k,
                            bool balance_mass, double bw0, double bwh, double cpu_bw, double submit_ms,
                            double rt_ms) {
    if (!loaded_) {
        err = "mix loader: cannot open helper before model is loaded";
        return false;
    }
    if (helper_active_) {
        err = "mix loader: helper is already active";
        return false;
    }
    const int primary_dev = strata::core::current_device();
    if (helper_dev < 0 || helper_dev == primary_dev) {
        err = "mix loader: invalid helper device ordinal";
        return false;
    }
    if (max_t <= 0 || max_t > strata::kernels::kWindowMaxT || top_k <= 0) {
        err = "mix loader: invalid helper window shape";
        return false;
    }
    const OverflowShadowSpan shadow = overflow_shadow_span();
    if (overflow_meta_.empty() || !shadow.valid()) {
        helper_.dev = helper_dev;
        helper_.n_experts = 0;
        helper_.vram_bytes = 0;
        helper_.fixed_bytes = 0;
        return true;
    }

    namespace iqr = strata::kernels::iqr;
    const int64_t L = g_.n_layers;
    const int64_t E = g_.n_expert;
    const int64_t N = g_.n_embd;
    const auto xform_slot = [](int64_t layer, V2XformGroup g) noexcept -> size_t {
        return static_cast<size_t>(layer) * static_cast<size_t>(V2XformGroup::Count) + static_cast<size_t>(g);
    };

    // Determine whether overflow carries positive profile scores; if all 0, fall back to equal mass (v5 §3.2.1).
    bool any_pos_score = false;
    for (const auto& om : overflow_meta_) {
        if (om.score > 0.0f) {
            any_pos_score = true;
            break;
        }
    }

    // Upper-bound fixed helper allocations: MIX2 xform arena, MoE scratch, FP32 wire buffers, per-layer Mode-3
    // pointer tables + live_res_slot.
    std::vector<uint8_t> ovf_layer_has(static_cast<size_t>(L), 0u);
    std::vector<std::set<FormKey>> ovf_gu_forms(static_cast<size_t>(L));
    std::vector<std::set<FormKey>> ovf_dn_forms(static_cast<size_t>(L));
    for (const auto& om : overflow_meta_) {
        if (om.layer < 0 || om.layer >= L) continue;
        ovf_layer_has[static_cast<size_t>(om.layer)] = 1u;
        ovf_gu_forms[static_cast<size_t>(om.layer)].insert(make_form_key(om.gu_lay.form, om.gu_has_cf));
        ovf_dn_forms[static_cast<size_t>(om.layer)].insert(make_form_key(om.dn_lay.form, om.dn_has_cf));
    }

    uint64_t xform_need = 0;
    if (is_mix_v2_ && !xform_groups_.empty()) {
        for (int64_t l = stage_lb_; l < stage_le_; ++l) {
            if (!ovf_layer_has[static_cast<size_t>(l)]) continue;
            for (V2XformGroup grp : {V2XformGroup::MlpIn, V2XformGroup::MoeDn}) {
                const size_t si = xform_slot(l, grp);
                if (si >= xform_groups_.size()) continue;
                const auto& xf = xform_groups_[si];
                if (xf.fwht_block <= 0) continue;
                if (!xf.host_smooth_inv.empty()) xform_need += align_up(xf.host_smooth_inv.size() * sizeof(float));
                if (!xf.host_sign.empty()) xform_need += align_up(xf.host_sign.size());
            }
        }
    }
    const size_t scratch_need = iqr::moe_ffn_scratch_bytes(
        max_t, top_k, static_cast<int>(E), static_cast<int>(N), static_cast<int>(g_.n_ff), /*has_gate=*/true,
        /*bf16_io=*/false, iqr::ActScaleMode::Group128);
    const size_t x_bytes = static_cast<size_t>(max_t) * static_cast<size_t>(N) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(max_t) * static_cast<size_t>(top_k) * sizeof(int32_t);
    const size_t w_bytes = static_cast<size_t>(max_t) * static_cast<size_t>(top_k) * sizeof(float);
    const uint64_t wire_dev_bytes =
        align_up(x_bytes) + align_up(ids_bytes) + align_up(w_bytes) + align_up(x_bytes);
    uint64_t ptr_tbl_upper = 0;
    const uint64_t one_ptr_tbl = align_up(static_cast<uint64_t>(E) * sizeof(uint64_t));
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
        if (!ovf_layer_has[static_cast<size_t>(l)]) continue;
        const uint64_t nb = static_cast<uint64_t>(ovf_gu_forms[static_cast<size_t>(l)].size() +
                                                  ovf_dn_forms[static_cast<size_t>(l)].size());
        ptr_tbl_upper += nb * 4u * one_ptr_tbl + align_up(static_cast<uint64_t>(E) * sizeof(int32_t));
    }
    const uint64_t fixed_need = xform_need + align_up(scratch_need) + wire_dev_bytes + ptr_tbl_upper;

    auto cleanup_tmp = [&](MixHelperState& st) noexcept {
        strata::core::OnDevice od_c(helper_dev);
        if (st.stream) (void) strata::gpu::stream_sync(st.stream);
        if (st.copy_stream && st.copy_stream != st.stream) (void) strata::gpu::stream_sync(st.copy_stream);
        std::vector<const void*> ptrs;
        auto push_ptr = [&](const void* p) {
            if (p) ptrs.push_back(p);
        };
        push_ptr(st.xform_arena);
        for (void* p : st.vram_chunks) push_ptr(p);
        for (auto& hl : st.layers) {
            for (auto& dt : hl.ptrs) {
                push_ptr(dt.codes);
                push_ptr(dt.scale);
                push_ptr(dt.scale2);
                push_ptr(dt.aux);
            }
            push_ptr(hl.live_res_slot);
        }
        push_ptr(st.scratch);
        push_ptr(st.d_x);
        push_ptr(st.d_ids);
        push_ptr(st.d_w);
        push_ptr(st.d_out);
        push_ptr(st.h_x);
        push_ptr(st.h_ids);
        push_ptr(st.h_w);
        push_ptr(st.h_out);
        if (!ptrs.empty()) {
            strata::gpu::free_batch_synced(helper_dev, ptrs.data(), ptrs.size());
            strata::gpu::settle_vram_fast(helper_dev);
        }
        if (st.copy_stream && st.copy_stream != st.stream) strata::gpu::stream_destroy(st.copy_stream);
        if (st.stream) strata::gpu::stream_destroy(st.stream);
        st = MixHelperState{};
    };

    // Up to 2 attempts: cold OOM drains/frees unpublished trial allocations, re-queries live free, and retries once
    // (v5 §3.1.1).
    for (int attempt = 0; attempt < 2; ++attempt) {
        strata::core::OnDevice od(helper_dev);
        size_t free_raw = 0, total_raw = 0;
        if (!strata::gpu::mem_info(&free_raw, &total_raw)) {
            err = std::string("mix loader: helper mem_info failed: ") + strata::gpu::last_error();
            return false;
        }
        uint64_t fb = static_cast<uint64_t>(free_raw);
        uint64_t tb = static_cast<uint64_t>(total_raw);
        strata::core::apply_vram_limit(fb, tb);
        const uint64_t dev_max_alloc = strata::core::max_alloc_bytes();
        const uint64_t usable = (vram_cap_bytes > 0) ? std::min<uint64_t>(fb, vram_cap_bytes) : fb;
        const uint64_t caph =
            (usable > kHelperMarginBytes + fixed_need) ? (usable - kHelperMarginBytes - fixed_need) : 0ull;
        if (caph == 0) {
            helper_.dev = helper_dev;
            helper_.fixed_bytes = fixed_need;
            if (fit) return true;
            err = "mix loader: insufficient VRAM on helper device after 512 MiB margin and scratch";
            return false;
        }

        // Select helper subset via the shared versioned placement table (v5 §3.1.1).
        PlacementInputs pi;
        pi.generation = helper_gen_ + 1u;
        pi.is_mix = false;  // Primary already reserves MIX prefill slab; this is the overflow complement problem.
        pi.n_layers = L;
        pi.n_expert = E;
        pi.cap0_alone = 0;
        pi.cap0_helper = 0;
        pi.caph = caph;
        pi.max_alloch = dev_max_alloc;
        pi.balance_mass = balance_mass;
        pi.elastic_borrower = false;
        pi.force_helper = true;
        pi.bw0 = (bw0 > 0.0) ? bw0 : 400.0e6;
        pi.bwh = (bwh > 0.0) ? bwh : 400.0e6;
        pi.cpu_bw = (cpu_bw > 0.0) ? cpu_bw : 40.0e6;
        pi.submit_ms = (submit_ms >= 0.0) ? submit_ms : 0.0;
        pi.rt_ms = (rt_ms >= 0.0) ? rt_ms : 0.0;
        pi.candidates.reserve(overflow_meta_.size());
        for (const auto& om : overflow_meta_) {
            PlacementCandidate pc;
            pc.layer = om.layer;
            pc.expert = om.expert;
            pc.aligned_bytes = om.total_bytes;
            pc.mass = any_pos_score ? static_cast<double>(std::max(0.0f, om.score)) : 1.0;
            pc.rank = om.rank;
            pi.candidates.push_back(pc);
        }

        const ExpertPlacementTable pt = plan_expert_placement(pi);
        if (!pt.valid || !pt.eligible || pt.helper_held <= 0) {
            helper_.dev = helper_dev;
            helper_.fixed_bytes = fixed_need;
            if (fit) return true;
            err = std::string("mix loader: helper placement ineligible: ") + pt.reject_reason;
            return false;
        }

        // Collect selected overflow indices and chunk by dev_max_alloc.
        struct SelEntry {
            size_t om_idx = 0;
            size_t chunk_idx = 0;
            uint64_t gu_dst_off = 0;
            uint64_t dn_dst_off = 0;
        };
        std::vector<SelEntry> selected;
        selected.reserve(static_cast<size_t>(pt.helper_held));
        std::vector<uint64_t> chunk_sizes;
        uint64_t cur_chunk_off = 0;
        for (size_t i = 0; i < pt.items.size(); ++i) {
            if (pt.items[i].owner != ExpertOwner::Helper) continue;
            const auto& om = overflow_meta_[i];
            const uint64_t gu_sz = align_up(om.gu_lay.total_bytes);
            const uint64_t dn_sz = align_up(om.dn_lay.total_bytes);
            const uint64_t need = gu_sz + dn_sz;
            if (dev_max_alloc > 0 && need > dev_max_alloc) continue;
            if (chunk_sizes.empty() || (dev_max_alloc > 0 && cur_chunk_off + need > dev_max_alloc)) {
                chunk_sizes.push_back(0);
                cur_chunk_off = 0;
            }
            SelEntry se;
            se.om_idx = i;
            se.chunk_idx = chunk_sizes.size() - 1u;
            se.gu_dst_off = cur_chunk_off;
            cur_chunk_off += gu_sz;
            se.dn_dst_off = cur_chunk_off;
            cur_chunk_off += dn_sz;
            chunk_sizes.back() = cur_chunk_off;
            selected.push_back(se);
        }
        if (selected.empty()) {
            helper_.dev = helper_dev;
            helper_.fixed_bytes = fixed_need;
            if (fit) return true;
            err = "mix loader: no overflow experts fit helper max_alloc_bytes";
            return false;
        }

        MixHelperState tmp;
        tmp.dev = helper_dev;
        tmp.max_t = max_t;
        tmp.max_k = top_k;
        tmp.stream = strata::gpu::stream_create();
        tmp.copy_stream = strata::gpu::stream_create_copy();
        if (!tmp.stream || !tmp.copy_stream) {
            err = std::string("mix loader: helper stream creation failed: ") + strata::gpu::last_error();
            cleanup_tmp(tmp);
            return false;
        }

        bool oom_retry = false;
        uint64_t actual_fixed = 0;
        uint64_t actual_weights = 0;

        // 1) Duplicate MIX2 xform tables onto helper VRAM (never copying primary device pointers).
        if (is_mix_v2_ && xform_need > 0) {
            tmp.xform_smooth_inv.assign(xform_groups_.size(), nullptr);
            tmp.xform_sign.assign(xform_groups_.size(), nullptr);
            if (!strata::gpu::alloc_device(&tmp.xform_arena, static_cast<size_t>(xform_need))) {
                oom_retry = true;
            } else {
                tmp.xform_bytes = xform_need;
                actual_fixed += xform_need;
                auto* dst_base = static_cast<uint8_t*>(tmp.xform_arena);
                uint64_t xoff = 0;
                bool xok = true;
                for (int64_t l = stage_lb_; l < stage_le_ && xok; ++l) {
                    if (!ovf_layer_has[static_cast<size_t>(l)]) continue;
                    for (V2XformGroup grp : {V2XformGroup::MlpIn, V2XformGroup::MoeDn}) {
                        const size_t si = xform_slot(l, grp);
                        if (si >= xform_groups_.size()) continue;
                        const auto& xf = xform_groups_[si];
                        if (xf.fwht_block <= 0) continue;
                        if (!xf.host_smooth_inv.empty()) {
                            const size_t sb = xf.host_smooth_inv.size() * sizeof(float);
                            if (!strata::gpu::copy(dst_base + xoff, xf.host_smooth_inv.data(), sb)) {
                                xok = false;
                                break;
                            }
                            tmp.xform_smooth_inv[si] = reinterpret_cast<const float*>(dst_base + xoff);
                            xoff += align_up(sb);
                        }
                        if (!xf.host_sign.empty()) {
                            const size_t sb = xf.host_sign.size();
                            if (!strata::gpu::copy(dst_base + xoff, xf.host_sign.data(), sb)) {
                                xok = false;
                                break;
                            }
                            tmp.xform_sign[si] = dst_base + xoff;
                            xoff += align_up(sb);
                        }
                    }
                }
                if (!xok) {
                    err = std::string("mix loader: helper xform upload failed: ") + strata::gpu::last_error();
                    cleanup_tmp(tmp);
                    return false;
                }
            }
        }

        // 2) Allocate helper VRAM chunks and upload selected overflow experts from the immutable shadow span.
        if (!oom_retry) {
            tmp.vram_chunks.resize(chunk_sizes.size(), nullptr);
            for (size_t ci = 0; ci < chunk_sizes.size(); ++ci) {
                if (chunk_sizes[ci] == 0) continue;
                if (!strata::gpu::alloc_device(&tmp.vram_chunks[ci], static_cast<size_t>(chunk_sizes[ci]))) {
                    oom_retry = true;
                    break;
                }
                actual_weights += chunk_sizes[ci];
            }
        }

        if (!oom_retry) {
            constexpr uint64_t kStageMax = 64ull << 20;
            void* stage_pin = nullptr;
            std::vector<uint8_t> stage_vec;
            uint8_t* stage_buf = nullptr;
            size_t stage_cap = 0;
            uint64_t max_chunk_sz = 0;
            for (uint64_t cs : chunk_sizes) max_chunk_sz = std::max(max_chunk_sz, cs);
            const size_t want_stage = static_cast<size_t>(std::min<uint64_t>(max_chunk_sz, kStageMax));
            if (want_stage > 0) {
                if (strata::gpu::alloc_host(&stage_pin, want_stage)) {
                    stage_buf = static_cast<uint8_t*>(stage_pin);
                    stage_cap = want_stage;
                } else {
                    stage_vec.resize(want_stage);
                    stage_buf = stage_vec.data();
                    stage_cap = want_stage;
                }
            }

            bool copy_ok = true;
            for (size_t ci = 0; ci < chunk_sizes.size() && copy_ok; ++ci) {
                auto* dst_chunk = static_cast<uint8_t*>(tmp.vram_chunks[ci]);
                uint64_t stripe_start = 0;
                uint64_t stripe_len = 0;
                auto flush_stripe = [&]() -> bool {
                    if (stripe_len == 0) return true;
                    const bool ok =
                        strata::gpu::copy_async(dst_chunk + stripe_start, stage_buf, static_cast<size_t>(stripe_len),
                                                tmp.copy_stream) &&
                        strata::gpu::stream_sync(tmp.copy_stream);
                    stripe_len = 0;
                    return ok;
                };
                for (const auto& se : selected) {
                    if (se.chunk_idx != ci) continue;
                    const auto& om = overflow_meta_[se.om_idx];
                    if (overflow_gen_ != shadow.gen || om.gu_off + om.gu_lay.total_bytes > shadow.bytes ||
                        om.dn_off + om.dn_lay.total_bytes > shadow.bytes) {
                        err = "mix loader: overflow shadow span invalidated during helper upload";
                        copy_ok = false;
                        break;
                    }
                    const uint64_t gu_sz = align_up(om.gu_lay.total_bytes);
                    const uint64_t dn_sz = align_up(om.dn_lay.total_bytes);
                    const uint64_t need = gu_sz + dn_sz;
                    if (need > stage_cap) {
                        if (!flush_stripe()) {
                            err = std::string("mix loader: helper stripe upload failed: ") + strata::gpu::last_error();
                            copy_ok = false;
                            break;
                        }
                        if (!strata::gpu::copy(dst_chunk + se.gu_dst_off, shadow.ptr + om.gu_off,
                                               static_cast<size_t>(om.gu_lay.total_bytes)) ||
                            !strata::gpu::copy(dst_chunk + se.dn_dst_off, shadow.ptr + om.dn_off,
                                               static_cast<size_t>(om.dn_lay.total_bytes))) {
                            err = std::string("mix loader: helper direct upload failed: ") + strata::gpu::last_error();
                            copy_ok = false;
                            break;
                        }
                        continue;
                    }
                    if (stripe_len > 0 && (se.gu_dst_off != stripe_start + stripe_len || stripe_len + need > stage_cap)) {
                        if (!flush_stripe()) {
                            err = std::string("mix loader: helper stripe upload failed: ") + strata::gpu::last_error();
                            copy_ok = false;
                            break;
                        }
                    }
                    if (stripe_len == 0) stripe_start = se.gu_dst_off;
                    std::memcpy(stage_buf + stripe_len, shadow.ptr + om.gu_off,
                                static_cast<size_t>(om.gu_lay.total_bytes));
                    if (gu_sz > om.gu_lay.total_bytes) {
                        std::memset(stage_buf + stripe_len + om.gu_lay.total_bytes, 0,
                                    static_cast<size_t>(gu_sz - om.gu_lay.total_bytes));
                    }
                    stripe_len += gu_sz;
                    std::memcpy(stage_buf + stripe_len, shadow.ptr + om.dn_off,
                                static_cast<size_t>(om.dn_lay.total_bytes));
                    if (dn_sz > om.dn_lay.total_bytes) {
                        std::memset(stage_buf + stripe_len + om.dn_lay.total_bytes, 0,
                                    static_cast<size_t>(dn_sz - om.dn_lay.total_bytes));
                    }
                    stripe_len += dn_sz;
                }
                if (copy_ok && !flush_stripe()) {
                    err = std::string("mix loader: helper stripe upload failed: ") + strata::gpu::last_error();
                    copy_ok = false;
                }
            }
            if (stage_pin) strata::gpu::free(stage_pin);
            if (!copy_ok) {
                cleanup_tmp(tmp);
                return false;
            }
        }

        // 3) Build per-layer Mode-3 pointer tables strictly for helper-owned experts (v5 §3.2.1):
        //    non-helper experts (both Primary and CPU residual) MUST have 0 in codes/scale/scale2/aux, and empty
        //    buckets are omitted.
        if (!oom_retry) {
            tmp.layers.resize(static_cast<size_t>(L));
            struct HelperBucketBuild {
                iqr::ExpertMatLayout mat{};
                HostPtrTable host{};
                int n_experts = 0;
            };
            std::vector<std::map<FormKey, HelperBucketBuild>> gu_maps(static_cast<size_t>(L));
            std::vector<std::map<FormKey, HelperBucketBuild>> dn_maps(static_cast<size_t>(L));
            std::vector<std::vector<int32_t>> h_live(static_cast<size_t>(L));

            auto record_hmat = [&](std::map<FormKey, HelperBucketBuild>& bmap, const iqr::ExpertMatLayout& mlay,
                                   bool has_cf, const uint8_t* base_addr, int64_t e) {
                const FormKey fk = make_form_key(mlay.form, has_cf);
                auto it = bmap.find(fk);
                if (it == bmap.end()) {
                    HelperBucketBuild bb;
                    bb.mat = mlay;
                    bb.host.codes.assign(static_cast<size_t>(E), 0u);
                    bb.host.scale.assign(static_cast<size_t>(E), 0u);
                    if (mlay.has_scale2) bb.host.scale2.assign(static_cast<size_t>(E), 0u);
                    if (mlay.has_aux) bb.host.aux.assign(static_cast<size_t>(E), 0u);
                    it = bmap.emplace(fk, std::move(bb)).first;
                }
                const auto base_u64 = reinterpret_cast<uintptr_t>(base_addr);
                it->second.host.codes[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.codes_off);
                it->second.host.scale[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.scale_off);
                if (mlay.has_scale2)
                    it->second.host.scale2[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.scale2_off);
                if (mlay.has_aux)
                    it->second.host.aux[static_cast<size_t>(e)] = static_cast<uint64_t>(base_u64 + mlay.aux_off);
                ++it->second.n_experts;
            };

            for (const auto& se : selected) {
                const auto& om = overflow_meta_[se.om_idx];
                const auto* chunk_base = static_cast<const uint8_t*>(tmp.vram_chunks[se.chunk_idx]);
                const size_t l = static_cast<size_t>(om.layer);
                if (h_live[l].empty()) h_live[l].assign(static_cast<size_t>(E), -1);
                h_live[l][static_cast<size_t>(om.expert)] = om.expert;
                record_hmat(gu_maps[l], om.gu_lay, om.gu_has_cf, chunk_base + se.gu_dst_off, om.expert);
                record_hmat(dn_maps[l], om.dn_lay, om.dn_has_cf, chunk_base + se.dn_dst_off, om.expert);
            }

            const size_t ptr_bytes = static_cast<size_t>(E) * sizeof(uint64_t);
            const size_t live_bytes = static_cast<size_t>(E) * sizeof(int32_t);
            auto upload_hbucket = [&](std::map<FormKey, HelperBucketBuild>& bmap, HelperLayerMoe& hl,
                                      std::vector<iqr::MoeExpertWeights>& dst_b, const float* xf_s,
                                      const uint8_t* xf_sg) -> bool {
                for (auto& [fk, bb] : bmap) {
                    (void) fk;
                    if (bb.n_experts <= 0) continue;
                    DevicePtrTable dt{};
                    if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.codes), ptr_bytes) ||
                        !strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.scale), ptr_bytes)) {
                        if (dt.codes) strata::gpu::free(dt.codes);
                        if (dt.scale) strata::gpu::free(dt.scale);
                        return false;
                    }
                    actual_fixed += 2u * ptr_bytes;
                    if (!bb.host.scale2.empty()) {
                        if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.scale2), ptr_bytes)) {
                            strata::gpu::free(dt.codes);
                            strata::gpu::free(dt.scale);
                            return false;
                        }
                        actual_fixed += ptr_bytes;
                    }
                    if (!bb.host.aux.empty()) {
                        if (!strata::gpu::alloc_device(reinterpret_cast<void**>(&dt.aux), ptr_bytes)) {
                            strata::gpu::free(dt.codes);
                            strata::gpu::free(dt.scale);
                            if (dt.scale2) strata::gpu::free(dt.scale2);
                            return false;
                        }
                        actual_fixed += ptr_bytes;
                    }
                    if (!strata::gpu::copy(dt.codes, bb.host.codes.data(), ptr_bytes) ||
                        !strata::gpu::copy(dt.scale, bb.host.scale.data(), ptr_bytes) ||
                        (dt.scale2 && !strata::gpu::copy(dt.scale2, bb.host.scale2.data(), ptr_bytes)) ||
                        (dt.aux && !strata::gpu::copy(dt.aux, bb.host.aux.data(), ptr_bytes))) {
                        strata::gpu::free(dt.codes);
                        strata::gpu::free(dt.scale);
                        if (dt.scale2) strata::gpu::free(dt.scale2);
                        if (dt.aux) strata::gpu::free(dt.aux);
                        return false;
                    }
                    hl.ptrs.push_back(dt);
                    iqr::MoeExpertWeights mw;
                    mw.mat = bb.mat;
                    mw.n_expert = static_cast<int>(E);
                    mw.n_active = bb.n_experts;
                    mw.codes_ptrs = dt.codes;
                    mw.scale_ptrs = dt.scale;
                    mw.scale2_ptrs = dt.scale2;
                    mw.aux_ptrs = dt.aux;
                    mw.xform_smooth_inv = xf_s;
                    mw.xform_sign = xf_sg;
                    dst_b.push_back(mw);
                }
                return true;
            };

            for (int64_t l = stage_lb_; l < stage_le_; ++l) {
                const size_t lu = static_cast<size_t>(l);
                if (h_live[lu].empty()) continue;
                auto& hl = tmp.layers[lu];
                const float* gu_xs = nullptr;
                const uint8_t* gu_sg = nullptr;
                const float* dn_xs = nullptr;
                const uint8_t* dn_sg = nullptr;
                if (is_mix_v2_ && !tmp.xform_smooth_inv.empty()) {
                    const size_t s_gu = xform_slot(l, V2XformGroup::MlpIn);
                    const size_t s_dn = xform_slot(l, V2XformGroup::MoeDn);
                    if (s_gu < tmp.xform_smooth_inv.size()) {
                        gu_xs = tmp.xform_smooth_inv[s_gu];
                        gu_sg = tmp.xform_sign[s_gu];
                    }
                    if (s_dn < tmp.xform_smooth_inv.size()) {
                        dn_xs = tmp.xform_smooth_inv[s_dn];
                        dn_sg = tmp.xform_sign[s_dn];
                    }
                }
                if (!upload_hbucket(gu_maps[lu], hl, hl.gu, gu_xs, gu_sg) ||
                    !upload_hbucket(dn_maps[lu], hl, hl.dn, dn_xs, dn_sg) ||
                    !strata::gpu::alloc_device(reinterpret_cast<void**>(&hl.live_res_slot), live_bytes) ||
                    !strata::gpu::copy(hl.live_res_slot, h_live[lu].data(), live_bytes)) {
                    oom_retry = true;
                    break;
                }
                actual_fixed += live_bytes;
                hl.has_experts = !hl.gu.empty() && !hl.dn.empty();
            }
        }

        // 4) Allocate helper scratch + FP32 wire device and pinned host buffers.
        if (!oom_retry) {
            if (!strata::gpu::alloc_device(&tmp.scratch, scratch_need) ||
                !strata::gpu::alloc_device(reinterpret_cast<void**>(&tmp.d_x), x_bytes) ||
                !strata::gpu::alloc_device(reinterpret_cast<void**>(&tmp.d_ids), ids_bytes) ||
                !strata::gpu::alloc_device(reinterpret_cast<void**>(&tmp.d_w), w_bytes) ||
                !strata::gpu::alloc_device(reinterpret_cast<void**>(&tmp.d_out), x_bytes) ||
                !strata::gpu::alloc_host(reinterpret_cast<void**>(&tmp.h_x), x_bytes) ||
                !strata::gpu::alloc_host(reinterpret_cast<void**>(&tmp.h_ids), ids_bytes) ||
                !strata::gpu::alloc_host(reinterpret_cast<void**>(&tmp.h_w), w_bytes) ||
                !strata::gpu::alloc_host(reinterpret_cast<void**>(&tmp.h_out), x_bytes)) {
                oom_retry = true;
            } else {
                tmp.scratch_bytes = scratch_need;
                actual_fixed += scratch_need + x_bytes + ids_bytes + w_bytes + x_bytes;
            }
        }

        if (oom_retry) {
            cleanup_tmp(tmp);
            if (attempt == 0) continue;
            helper_.dev = helper_dev;
            helper_.fixed_bytes = fixed_need;
            if (fit) return true;
            err = std::string("mix loader: helper GPU allocation failed after retry: ") + strata::gpu::last_error();
            return false;
        }

        // Verify all helper device uploads completed cleanly before publishing.
        const bool ok_s = strata::gpu::stream_sync(tmp.stream);
        const bool ok_c = (tmp.copy_stream == tmp.stream) ? true : strata::gpu::stream_sync(tmp.copy_stream);
        const bool ok_d = strata::gpu::device_sync();
        if (!ok_s || !ok_c || !ok_d) {
            err = std::string("mix loader: helper attach sync failed: ") + strata::gpu::last_error();
            cleanup_tmp(tmp);
            return false;
        }

        tmp.n_experts = selected.size();
        tmp.fixed_bytes = actual_fixed;
        tmp.vram_bytes = actual_weights + actual_fixed;

        // Publish helper ownership snapshot atomically to primary layer residual tables (v5 §3.2.3).
        for (int64_t l = stage_lb_; l < stage_le_; ++l) {
            auto& lay = layers_[static_cast<size_t>(l)];
            std::fill(lay.is_helper_res.begin(), lay.is_helper_res.end(), uint8_t{0});
            lay.decode_residual_live_slot = lay.cpu_live_res_slot;
        }
        for (const auto& se : selected) {
            const auto& om = overflow_meta_[se.om_idx];
            auto& lay = layers_[static_cast<size_t>(om.layer)];
            lay.is_helper_res[static_cast<size_t>(om.expert)] = 1u;
            lay.decode_residual_live_slot[static_cast<size_t>(om.expert)] = -1;
        }

        helper_ = std::move(tmp);
        helper_active_ = true;
        ++helper_gen_;
        std::fprintf(stderr,
                     "xestrata: MixHelperGpu active on dev %d (%zu/%zu overflow experts, %.2f GiB VRAM, FP32 wire)\n",
                     helper_.dev, helper_.n_experts, overflow_meta_.size(),
                     static_cast<double>(helper_.vram_bytes) / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    err = "mix loader: helper open failed";
    return false;
}

bool MixLoader::drain_and_close_helper(std::string& err) {
    auto restore_residual = [&]() noexcept {
        for (auto& lay : layers_) {
            std::fill(lay.is_helper_res.begin(), lay.is_helper_res.end(), uint8_t{0});
            lay.decode_residual_live_slot = lay.cpu_live_res_slot;
        }
    };

    if (!helper_active_ && helper_.dev < 0) {
        restore_residual();
        return true;
    }
    const int hdev = helper_.dev;
    if (hdev < 0) {
        restore_residual();
        helper_active_ = false;
        ++helper_gen_;
        return true;
    }

    // Drain both helper streams without short-circuiting so in-flight work cannot outlive buffer release.
    bool ok_s = true;
    bool ok_c = true;
    {
        strata::core::OnDevice od(hdev);
        if (helper_.stream) ok_s = strata::gpu::stream_sync(helper_.stream);
        if (helper_.copy_stream && helper_.copy_stream != helper_.stream) {
            ok_c = strata::gpu::stream_sync(helper_.copy_stream);
        }
    }
    if (!ok_s || !ok_c) {
        err = std::string("mix loader: helper stream drain failed: ") + strata::gpu::last_error();
        helper_active_ = false;
        return false;
    }

    std::vector<const void*> ptrs;
    auto push_ptr = [&](const void* p) {
        if (p) ptrs.push_back(p);
    };
    push_ptr(helper_.xform_arena);
    for (void* p : helper_.vram_chunks) push_ptr(p);
    for (auto& hl : helper_.layers) {
        for (auto& dt : hl.ptrs) {
            push_ptr(dt.codes);
            push_ptr(dt.scale);
            push_ptr(dt.scale2);
            push_ptr(dt.aux);
        }
        push_ptr(hl.live_res_slot);
    }
    push_ptr(helper_.scratch);
    push_ptr(helper_.d_x);
    push_ptr(helper_.d_ids);
    push_ptr(helper_.d_w);
    push_ptr(helper_.d_out);
    push_ptr(helper_.h_x);
    push_ptr(helper_.h_ids);
    push_ptr(helper_.h_w);
    push_ptr(helper_.h_out);

    {
        strata::core::OnDevice od(hdev);
        if (!ptrs.empty()) {
            strata::gpu::free_batch_synced(hdev, ptrs.data(), ptrs.size());
            strata::gpu::settle_vram_fast(hdev);
        }
        if (helper_.copy_stream && helper_.copy_stream != helper_.stream) {
            strata::gpu::stream_destroy(helper_.copy_stream);
        }
        if (helper_.stream) strata::gpu::stream_destroy(helper_.stream);
    }

    const uint64_t kept_fixed = helper_.fixed_bytes;
    helper_ = MixHelperState{};
    helper_.dev = hdev;
    helper_.fixed_bytes = kept_fixed;
    restore_residual();
    helper_active_ = false;
    ++helper_gen_;
    return true;
}

bool MixLoader::bind_stream_slab(LayerMoe& lay, void* slab, void* stream, std::string& err) {
    (void) stream;
    const auto slab_addr = reinterpret_cast<uintptr_t>(slab);
    if (lay.stream_bound_slab == slab_addr) return true;
    const size_t E = static_cast<size_t>(g_.n_expert);
    const size_t ptr_bytes = E * sizeof(uint64_t);
    std::vector<uint64_t> tmp(E);
    // Synchronous per-table upload (only ~2 KiB each, done once at load time) so `tmp` is never overwritten while
    // an asynchronous copy is still reading it.
    auto upload_tbl = [&](const std::vector<uint64_t>& rel, uint64_t* dst) -> bool {
        if (rel.empty() || !dst) return true;
        for (size_t e = 0; e < E; ++e) {
            tmp[e] = rel[e] ? (static_cast<uint64_t>(slab_addr) + (rel[e] - 1u)) : 0u;
        }
        return strata::gpu::copy(dst, tmp.data(), ptr_bytes);
    };
    for (size_t i = 0; i < lay.stream_ptrs.size(); ++i) {
        const auto& rel = lay.stream_rel_ptrs[i];
        const auto& dt = lay.stream_ptrs[i];
        if (!upload_tbl(rel.codes, dt.codes) || !upload_tbl(rel.scale, dt.scale) ||
            !upload_tbl(rel.scale2, dt.scale2) || !upload_tbl(rel.aux, dt.aux)) {
            err = std::string("mix loader: upload stream pointer table failed: ") + strata::gpu::last_error();
            return false;
        }
    }
    lay.stream_bound_slab = slab_addr;
    return true;
}

bool MixLoader::ensure_decode_host_pin(size_t n_slots, size_t x_elems, size_t T) noexcept {
    const size_t slot_bytes = align_up(n_slots * sizeof(int32_t)) + align_up(n_slots * sizeof(float)) +
                              align_up(x_elems * sizeof(float)) + align_up(x_elems * sizeof(float)) +
                              align_up(T * sizeof(float)) + align_up(x_elems * sizeof(float));
    const size_t need = slot_bytes * 2u;
    if (decode_host_pin_ != nullptr && decode_host_pin_bytes_ >= need) return true;
    if (decode_host_pin_ != nullptr) {
        strata::gpu::device_sync();
        strata::gpu::free(decode_host_pin_);
        decode_host_pin_ = nullptr;
        decode_host_pin_bytes_ = 0;
    }
    const size_t alloc_sz = std::max<size_t>(need, size_t{512} * 1024u);
    if (!strata::gpu::alloc_host(&decode_host_pin_, alloc_sz)) {
        decode_host_pin_ = nullptr;
        decode_host_pin_bytes_ = 0;
        return false;
    }
    decode_host_pin_bytes_ = alloc_sz;
    return true;
}

void MixLoader::prefetch_layer(int64_t layer, void* /*compute_stream*/) noexcept {
    if (!loaded_ || !copy_stream_ || !d_stream_slab_ || !ev_slab_ready_ || !ev_slab_done_) return;
    if (layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return;
    const auto& lay = layers_[static_cast<size_t>(layer)];
    if (!lay.has_cpu || lay.cpu_blob_bytes == 0 || lay.stream_gu.empty() || lay.stream_dn.empty() ||
        lay.stream_live_res_slot == nullptr || lay.cpu_blob_bytes > d_stream_slab_bytes_) {
        return;
    }
    if (prefetched_layer_ == layer) return;
    const uint8_t* moe_cpu_base = moe_cpu_pinned_ ? static_cast<const uint8_t*>(moe_cpu_pinned_) : moe_cpu_arena_.data();
    if (!moe_cpu_base) return;
    if (slab_busy_) {
        (void) strata::gpu::stream_wait_event(copy_stream_, ev_slab_done_);
        slab_busy_ = false;
    }
    if (strata::gpu::copy_async(d_stream_slab_, moe_cpu_base + lay.cpu_blob_off,
                                static_cast<size_t>(lay.cpu_blob_bytes), copy_stream_) &&
        strata::gpu::event_record(ev_slab_ready_, copy_stream_)) {
        prefetched_layer_ = layer;
    } else {
        prefetched_layer_ = -1;
    }
}

void MixLoader::reset_prefetch(void* compute_stream) noexcept {
    if (prefetched_layer_ >= 0 && ev_slab_ready_ != nullptr && compute_stream != nullptr) {
        (void) strata::gpu::stream_wait_event(compute_stream, ev_slab_ready_);
    }
    prefetched_layer_ = -1;
}

int MixLoader::small_batch_dedup_kcap(int64_t layer, int64_t T, int64_t top_k, void* stream) const noexcept {
    if (!loaded_ || helper_active_ || layer < 0 || static_cast<size_t>(layer) >= layers_.size()) return 0;
    if (T < 2 || T > 8 || top_k <= 0 || T * top_k > 128 || g_.n_expert > 512) return 0;
    const auto& lay = layers_[static_cast<size_t>(layer)];
    const bool use_mapped = lay.has_cpu && lay.decode_mapped_ready && T <= decode_mapped_max_t_ &&
                            !lay.mapped_gu.empty() && !lay.mapped_dn.empty();
    if (!use_mapped && (!lay.has_gpu || lay.gpu_gu.empty() || lay.gpu_dn.empty())) return 0;
    const auto& gu_v = use_mapped ? lay.mapped_gu : lay.gpu_gu;
    const auto& dn_v = use_mapped ? lay.mapped_dn : lay.gpu_dn;
    const int32_t* gpu_live = (lay.has_cpu && !use_mapped) ? lay.gpu_live_res_slot : nullptr;
    return strata::kernels::iqr::moe_small_batch_dedup_kcap(
        gu_v.data(), static_cast<int>(gu_v.size()), dn_v.data(), static_cast<int>(dn_v.size()), static_cast<int>(T),
        static_cast<int>(top_k), stream, gpu_live);
}

bool MixLoader::run_moe(int64_t layer, const float* x_f32, const int32_t* ids_dev, const float* weights_dev, int64_t T,
                        int64_t top_k, float* out_f32, const float* shared_f32, const float* shared_gate_f32,
                        void* stream, std::string& err, MixExecMode exec_mode, void* ext_scratch,
                        size_t ext_scratch_bytes, const int8_t* pre_xq, const float* pre_xs, bool pre_xq_rotated,
                        bool pre_xq_g256, strata::kernels::iqr::MoeDeferredCombine* deferred_out, bool add_to_out,
                        bool pre_xq_is_v2, int pre_xq_fwht_block, uint64_t pre_xq_xform_id, void* shared_join_stream,
                        const uint32_t* pre_dedup_n, const void* pre_dedup_entries, int pre_dedup_kcap,
                        DecodeStats* decode_stats) {
    if (deferred_out != nullptr) *deferred_out = {};
    auto join_shared = [&]() -> bool {
        if (shared_join_stream != nullptr) {
            void* s = shared_join_stream;
            shared_join_stream = nullptr;
            if (!strata::gpu::stream_join(stream, s)) {
                err = std::string("mix loader: shared branch join failed: ") + strata::gpu::last_error();
                return false;
            }
        }
        return true;
    };
    if (!loaded_ || layer < 0 || static_cast<size_t>(layer) >= layers_.size()) {
        err = "mix loader: invalid layer for run_moe";
        return false;
    }
    if (T <= 0 || top_k <= 0 || !x_f32 || !ids_dev || !weights_dev || !out_f32) {
        err = "mix loader: invalid arguments to run_moe";
        return false;
    }

    namespace iqr = strata::kernels::iqr;
    auto& lay = layers_[static_cast<size_t>(layer)];
    const int64_t N = g_.n_embd;
    const iqr::MoeActParams act{iqr::MoeActKind::SwiGLU, /*has_gate=*/true, 4.0f, 25.0f};
    const size_t x_elems = static_cast<size_t>(T) * static_cast<size_t>(N);
    const size_t n_slots = static_cast<size_t>(T) * static_cast<size_t>(top_k);
    const uint8_t* moe_cpu_base = moe_cpu_pinned_ ? static_cast<const uint8_t*>(moe_cpu_pinned_) : moe_cpu_arena_.data();

    try {
        if (!lay.has_gpu && !lay.has_cpu) {
            if (!join_shared()) return false;
            strata::kernels::init_moe_base(out_f32, shared_f32, shared_gate_f32, T, N, add_to_out, stream);
            return true;
        }
        const size_t scratch_need =
            iqr::moe_ffn_scratch_bytes(static_cast<int>(T), static_cast<int>(top_k), static_cast<int>(g_.n_expert),
                                       static_cast<int>(g_.n_embd), static_cast<int>(g_.n_ff), /*has_gate=*/true,
                                       /*bf16_io=*/false, iqr::ActScaleMode::Group128);
        const int32_t* gpu_live = (lay.has_cpu || tp_degree_ > 1) ? lay.gpu_live_res_slot : nullptr;

        // ---------------------------------------------------------------------
        // Outer branch 1: Decode with MixHelperGpu active (v5 §3.2.2 truth table).
        // Eager, never touches d_stream_slab_ or decode_mapped, never prefetches.
        // ---------------------------------------------------------------------
        if (helper_active_ && exec_mode == MixExecMode::Decode) {
            if (!join_shared()) return false;
            if (!lay.has_cpu) {
                if (!lay.has_gpu || lay.gpu_gu.empty() || lay.gpu_dn.empty()) {
                    strata::kernels::init_moe_base(out_f32, shared_f32, shared_gate_f32, T, N, add_to_out, stream);
                    return true;
                }
                if (!ensure_moe_scratch(static_cast<int>(T), static_cast<int>(top_k), err)) return false;
                iqr::moe_ffn_multi(lay.gpu_gu.data(), static_cast<int>(lay.gpu_gu.size()), lay.gpu_dn.data(),
                                   static_cast<int>(lay.gpu_dn.size()), x_f32, N, ids_dev, weights_dev,
                                   static_cast<int>(T), static_cast<int>(top_k), act, out_f32, N, moe_scratch_, stream,
                                   shared_f32, shared_gate_f32, /*add_out=*/add_to_out, gpu_live, nullptr, nullptr);
                return true;
            }
            if (T > helper_.max_t || top_k > helper_.max_k || T > strata::kernels::kWindowMaxT) {
                err = "mix loader: Decode window exceeds MixHelperGpu capacity";
                return false;
            }

            int32_t* p_ids = nullptr;
            float* p_w = nullptr;
            float* p_x = nullptr;
            float* p_helper_out = nullptr;
            float* p_cpu_out = nullptr;
            if (ensure_decode_host_pin(n_slots, x_elems, static_cast<size_t>(T)) && decode_host_pin_ != nullptr) {
                const size_t slot_bytes = align_up(n_slots * sizeof(int32_t)) + align_up(n_slots * sizeof(float)) +
                                          align_up(x_elems * sizeof(float)) + align_up(x_elems * sizeof(float)) +
                                          align_up(static_cast<size_t>(T) * sizeof(float)) +
                                          align_up(x_elems * sizeof(float));
                const size_t slot_idx = static_cast<size_t>((decode_pin_slot_++) & 1u);
                auto* b = static_cast<uint8_t*>(decode_host_pin_) + slot_idx * slot_bytes;
                p_ids = reinterpret_cast<int32_t*>(b);
                b += align_up(n_slots * sizeof(int32_t));
                p_w = reinterpret_cast<float*>(b);
                b += align_up(n_slots * sizeof(float));
                p_x = reinterpret_cast<float*>(b);
                b += align_up(x_elems * sizeof(float));
                p_helper_out = reinterpret_cast<float*>(b);
                b += align_up(x_elems * sizeof(float));
                b += align_up(static_cast<size_t>(T) * sizeof(float));
                p_cpu_out = reinterpret_cast<float*>(b);
            } else {
                h_ids_.resize(n_slots);
                h_w_.resize(n_slots);
                h_x_.resize(x_elems);
                h_shared_.resize(x_elems);
                h_cpu_out_.resize(x_elems);
                p_ids = h_ids_.data();
                p_w = h_w_.data();
                p_x = h_x_.data();
                p_helper_out = h_shared_.data();
                p_cpu_out = h_cpu_out_.data();
            }

            if (!strata::gpu::copy_async(p_ids, ids_dev, n_slots * sizeof(int32_t), stream) ||
                !strata::gpu::copy_async(p_x, x_f32, x_elems * sizeof(float), stream) ||
                !strata::gpu::copy_async(p_w, weights_dev, n_slots * sizeof(float), stream)) {
                err = std::string("mix loader: D2H routing/inputs for MixHelperGpu failed: ") +
                      strata::gpu::last_error();
                return false;
            }
            using Clock = std::chrono::steady_clock;
            const auto t_wait0 = decode_stats ? Clock::now() : Clock::time_point{};
            if (ev_d2h_done_ != nullptr) {
                if (!strata::gpu::event_record(ev_d2h_done_, stream) || !strata::gpu::event_sync(ev_d2h_done_)) {
                    err = std::string("mix loader: D2H wait for MixHelperGpu failed: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (!strata::gpu::stream_sync(stream)) {
                err = std::string("mix loader: stream_sync for MixHelperGpu failed: ") + strata::gpu::last_error();
                return false;
            }
            if (decode_stats) {
                decode_stats->wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_wait0).count();
            }

            // Classify each routed slot exclusively into Primary (P), Helper (H), or CPU residual (C).
            bool any_primary_hit = false;
            bool any_helper_hit = false;
            bool any_cpu_hit = false;
            std::array<bool, strata::kernels::kWindowMaxT> tok_has_h{};
            std::array<bool, strata::kernels::kWindowMaxT> tok_has_c{};
            int32_t seen_cpu[64];
            int n_seen_cpu = 0;
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t s = 0; s < top_k; ++s) {
                    const int32_t eid = p_ids[static_cast<size_t>(t * top_k + s)];
                    if (eid < 0 || eid >= g_.n_expert) continue;
                    const size_t eu = static_cast<size_t>(eid);
                    if (lay.is_gpu_res[eu]) {
                        any_primary_hit = true;
                    } else if (lay.is_helper_res[eu]) {
                        any_helper_hit = true;
                        tok_has_h[static_cast<size_t>(t)] = true;
                    } else if (lay.decode_residual_live_slot[eu] >= 0) {
                        any_cpu_hit = true;
                        tok_has_c[static_cast<size_t>(t)] = true;
                        if (decode_stats != nullptr) {
                            ++decode_stats->cpu_routed;
                            bool dup = false;
                            for (int j = 0; j < n_seen_cpu; ++j) {
                                if (seen_cpu[j] == eid) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup) {
                                if (n_seen_cpu < 64) seen_cpu[n_seen_cpu++] = eid;
                                ++decode_stats->cpu_distinct;
                            }
                        }
                    }
                }
            }

            // Exclusive single base creator on primary (v5 §3.2.2 mixed-window rule):
            // Never run both iqr::moe_ffn_multi and init_moe_base on the same window.
            if (lay.has_gpu && any_primary_hit && !lay.gpu_gu.empty() && !lay.gpu_dn.empty()) {
                if (!ensure_moe_scratch(static_cast<int>(T), static_cast<int>(top_k), err)) return false;
                iqr::moe_ffn_multi(lay.gpu_gu.data(), static_cast<int>(lay.gpu_gu.size()), lay.gpu_dn.data(),
                                   static_cast<int>(lay.gpu_dn.size()), x_f32, N, ids_dev, weights_dev,
                                   static_cast<int>(T), static_cast<int>(top_k), act, out_f32, N, moe_scratch_, stream,
                                   shared_f32, shared_gate_f32, /*add_out=*/add_to_out, gpu_live, nullptr, nullptr);
            } else {
                strata::kernels::init_moe_base(out_f32, shared_f32, shared_gate_f32, T, N, add_to_out, stream);
            }

            // Launch Helper GPU asynchronously in parallel with primary & CPU residual.
            const auto& hlay = helper_.layers[static_cast<size_t>(layer)];
            const bool run_helper = any_helper_hit && hlay.has_experts;
            if (run_helper) {
                std::memcpy(helper_.h_x, p_x, x_elems * sizeof(float));
                std::memcpy(helper_.h_ids, p_ids, n_slots * sizeof(int32_t));
                std::memcpy(helper_.h_w, p_w, n_slots * sizeof(float));
                strata::core::OnDevice od(helper_.dev);
                if (!strata::gpu::copy_async(helper_.d_x, helper_.h_x, x_elems * sizeof(float), helper_.stream) ||
                    !strata::gpu::copy_async(helper_.d_ids, helper_.h_ids, n_slots * sizeof(int32_t), helper_.stream) ||
                    !strata::gpu::copy_async(helper_.d_w, helper_.h_w, n_slots * sizeof(float), helper_.stream)) {
                    err = std::string("mix loader: helper H2D failed: ") + strata::gpu::last_error();
                    return false;
                }
                iqr::moe_ffn_multi(hlay.gu.data(), static_cast<int>(hlay.gu.size()), hlay.dn.data(),
                                   static_cast<int>(hlay.dn.size()), helper_.d_x, N, helper_.d_ids, helper_.d_w,
                                   static_cast<int>(T), static_cast<int>(top_k), act, helper_.d_out, N,
                                   helper_.scratch, helper_.stream, /*shared=*/nullptr, /*shared_gate=*/nullptr,
                                   /*add_out=*/false, hlay.live_res_slot, nullptr, nullptr);
                if (!strata::gpu::copy_async(helper_.h_out, helper_.d_out, x_elems * sizeof(float), helper_.stream)) {
                    err = std::string("mix loader: helper D2H failed: ") + strata::gpu::last_error();
                    return false;
                }
            }

            // Run CPU residual in parallel with both GPUs (shared=nullptr, add_out=false).
            if (any_cpu_hit) {
                const auto t_cpu0 = decode_stats ? Clock::now() : Clock::time_point{};
                std::memset(p_cpu_out, 0, x_elems * sizeof(float));
                iqr::cpu::moe_ffn_multi(lay.cpu_gu.data(), static_cast<int>(lay.cpu_gu.size()), lay.cpu_dn.data(),
                                        static_cast<int>(lay.cpu_dn.size()), p_x, N, p_ids, p_w, static_cast<int>(T),
                                        static_cast<int>(top_k), act, p_cpu_out, N, /*shared=*/nullptr,
                                        /*shared_gate=*/nullptr, /*add_out=*/false,
                                        lay.decode_residual_live_slot.data(), nullptr);
                if (decode_stats) {
                    decode_stats->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_cpu0).count();
                }
            }

            // Merge strictly in H -> C order on primary stream, touching ONLY active token rows.
            if (run_helper) {
                {
                    strata::core::OnDevice od(helper_.dev);
                    if (!strata::gpu::stream_sync(helper_.stream)) {
                        err = std::string("mix loader: helper stream sync failed: ") + strata::gpu::last_error();
                        return false;
                    }
                }
                if (!ensure_helper_out_dev(x_elems, err)) return false;
                int64_t t = 0;
                while (t < T) {
                    if (!tok_has_h[static_cast<size_t>(t)]) {
                        ++t;
                        continue;
                    }
                    int64_t t_end = t + 1;
                    while (t_end < T && tok_has_h[static_cast<size_t>(t_end)]) ++t_end;
                    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(N);
                    const size_t cnt = static_cast<size_t>(t_end - t) * static_cast<size_t>(N);
                    std::memcpy(p_helper_out + row_off, helper_.h_out + row_off, cnt * sizeof(float));
                    if (!strata::gpu::copy_async(d_helper_out_ + row_off, p_helper_out + row_off,
                                                 cnt * sizeof(float), stream)) {
                        err = std::string("mix loader: upload helper MoE output failed: ") + strata::gpu::last_error();
                        return false;
                    }
                    strata::kernels::add_inplace(out_f32 + row_off, d_helper_out_ + row_off, static_cast<int64_t>(cnt),
                                                 stream);
                    t = t_end;
                }
            }

            if (any_cpu_hit) {
                if (!ensure_cpu_out_dev(x_elems, err)) return false;
                int64_t t = 0;
                while (t < T) {
                    if (!tok_has_c[static_cast<size_t>(t)]) {
                        ++t;
                        continue;
                    }
                    int64_t t_end = t + 1;
                    while (t_end < T && tok_has_c[static_cast<size_t>(t_end)]) ++t_end;
                    const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(N);
                    const size_t cnt = static_cast<size_t>(t_end - t) * static_cast<size_t>(N);
                    if (!strata::gpu::copy_async(d_cpu_out_ + row_off, p_cpu_out + row_off, cnt * sizeof(float),
                                                 stream)) {
                        err = std::string("mix loader: upload CPU residual output failed: ") +
                              strata::gpu::last_error();
                        return false;
                    }
                    strata::kernels::add_inplace(out_f32 + row_off, d_cpu_out_ + row_off, static_cast<int64_t>(cnt),
                                                 stream);
                    t = t_end;
                }
            }
            return true;
        }

        // Prefill (exec_mode == Prefill && T >= 16): always uses Primary + invariant full overflow table
        // (`cpu_live_res_slot` / `stream_live_res_slot`) and never touches MixHelperGpu. Decode NEVER enters
        // `d_stream_slab_` or prefetches even if T >= 16 (v5 §3.2.2).
        if (exec_mode == MixExecMode::Prefill && T >= 16) {
            if (!join_shared()) return false;
            const bool want_stream = lay.has_cpu && lay.cpu_blob_bytes > 0 && !lay.stream_gu.empty() &&
                                     !lay.stream_dn.empty() && lay.stream_live_res_slot != nullptr &&
                                     moe_cpu_base != nullptr;
            void* pf_scratch = nullptr;
            void* slab = nullptr;
            int64_t step = T;

            if (want_stream && d_stream_slab_ != nullptr && d_stream_slab_bytes_ >= lay.cpu_blob_bytes) {
                slab = d_stream_slab_;
            }
            if (ext_scratch != nullptr && ext_scratch_bytes >= scratch_need) {
                pf_scratch = ext_scratch;
            }
            if (pf_scratch == nullptr || (want_stream && slab == nullptr)) {
                const uint64_t scr_al = align_up(scratch_need);
                const uint64_t total_need = (pf_scratch ? 0u : scr_al) +
                                            ((want_stream && !slab) ? align_up(lay.cpu_blob_bytes) : 0u);
                const auto grant = total_need > 0u ? core::PrefillVramBudget::for_stream(stream).acquire(
                                                         core::BudgetSlot::AuxIqrScratch, total_need, total_need, 256u,
                                                         stream)
                                                   : core::BudgetGrant{};
                if (grant.ok() && grant.bytes >= total_need) {
                    auto* gp = static_cast<uint8_t*>(grant.ptr);
                    if (!pf_scratch) {
                        pf_scratch = gp;
                        gp += scr_al;
                    }
                    if (want_stream && !slab) slab = gp;
                } else {
                    if (want_stream && !slab) {
                        const auto slab_grant = core::PrefillVramBudget::for_stream(stream).acquire(
                            core::BudgetSlot::AuxIqrScratch, lay.cpu_blob_bytes, lay.cpu_blob_bytes, 256u, stream);
                        if (slab_grant.ok() && slab_grant.bytes >= lay.cpu_blob_bytes) {
                            slab = slab_grant.ptr;
                        } else if (d_stream_slab_bytes_ < lay.cpu_blob_bytes) {
                            if (d_stream_slab_) {
                                strata::gpu::device_sync();
                                strata::gpu::free(d_stream_slab_);
                                d_stream_slab_ = nullptr;
                                d_stream_slab_bytes_ = 0;
                            }
                            if (strata::gpu::alloc_device(&d_stream_slab_, static_cast<size_t>(lay.cpu_blob_bytes))) {
                                d_stream_slab_bytes_ = static_cast<size_t>(lay.cpu_blob_bytes);
                            }
                            slab = (d_stream_slab_bytes_ >= lay.cpu_blob_bytes) ? d_stream_slab_ : nullptr;
                        }
                    }
                    if (!pf_scratch && (!lay.has_cpu || slab != nullptr)) {
                        if (ext_scratch != nullptr && ext_scratch_bytes > 0) {
                            const auto need_for = [&](int64_t s) {
                                return iqr::moe_ffn_scratch_bytes(static_cast<int>(s), static_cast<int>(top_k),
                                                                  static_cast<int>(g_.n_expert),
                                                                  static_cast<int>(g_.n_embd),
                                                                  static_cast<int>(g_.n_ff), /*has_gate=*/true,
                                                                  /*bf16_io=*/false, iqr::ActScaleMode::Group128);
                            };
                            if (need_for(64) <= ext_scratch_bytes) {
                                int64_t lo = 64, hi = T;
                                while (lo < hi) {
                                    const int64_t mid = lo + (hi - lo + 1) / 2;
                                    if (need_for(mid) <= ext_scratch_bytes) lo = mid;
                                    else hi = mid - 1;
                                }
                                step = (lo >= 128 && lo < T) ? (lo & ~int64_t{63}) : lo;
                                pf_scratch = ext_scratch;
                            }
                        }
                        if (!pf_scratch) {
                            size_t fb = 0, tb = 0;
                            const bool has_mem = strata::gpu::mem_info(&fb, &tb);
                            const uint64_t headroom = 32ull << 20;
                            while (step > 128) {
                                const size_t sub_need = iqr::moe_ffn_scratch_bytes(
                                    static_cast<int>(step), static_cast<int>(top_k), static_cast<int>(g_.n_expert),
                                    static_cast<int>(g_.n_embd), static_cast<int>(g_.n_ff), /*has_gate=*/true,
                                    /*bf16_io=*/false, iqr::ActScaleMode::Group128);
                                if (moe_scratch_bytes_ >= sub_need || !has_mem || sub_need + headroom <= fb) break;
                                step /= 2;
                            }
                            std::string serr;
                            while (!ensure_moe_scratch(static_cast<int>(step), static_cast<int>(top_k), serr)) {
                                if (step <= 64) {
                                    err = serr;
                                    return false;
                                }
                                step /= 2;
                            }
                            pf_scratch = moe_scratch_;
                        }
                    }
                }
            }

            if (pf_scratch != nullptr && (!lay.has_cpu || slab != nullptr)) {
                bool waited_prefetch = false;
                if (want_stream) {
                    if (!bind_stream_slab(lay, slab, stream, err)) return false;
                    if (slab == d_stream_slab_ && copy_stream_ != nullptr && prefetched_layer_ == layer &&
                        ev_slab_ready_ != nullptr) {
                        // Prefetch already issued on copy_stream_; run GPU MoE first so DMA finishes behind GPU MoE
                        // whenever this layer has GPU experts, and wait right before Stream MoE reads `slab`.
                        waited_prefetch = true;
                    } else {
                        if (slab == d_stream_slab_ && prefetched_layer_ >= 0 && ev_slab_ready_ != nullptr) {
                            (void) strata::gpu::stream_wait_event(stream, ev_slab_ready_);
                            prefetched_layer_ = -1;
                        }
                        if (!strata::gpu::copy_async(slab, moe_cpu_base + lay.cpu_blob_off,
                                                     static_cast<size_t>(lay.cpu_blob_bytes), stream)) {
                            err = std::string("mix loader: PCIe stream overflow upload failed: ") +
                                  strata::gpu::last_error();
                            return false;
                        }
                    }
                }

                // Reuse caller-quantized INT8 activations (e.g. from shared-expert Gate/Up) when contract matches
                // and the full prompt chunk runs in a single pass (so `pf_scratch` never overwrites `pre_xq` for
                // subsequent sub-chunks).
                auto matches_pre = [&](const iqr::Form& f) noexcept -> bool {
                    if (f.is_mix_v2() != pre_xq_is_v2) return false;
                    if (pre_xq_is_v2) return f.fwht_block == pre_xq_fwht_block && f.xform_id == pre_xq_xform_id;
                    return f.rotated == pre_xq_rotated &&
                           (f.scale == iqr::ScaleKind::U8Group256RowBf16) == pre_xq_g256;
                };
                const bool pre_safe = (step >= T) || (static_cast<const void*>(pre_xq) != pf_scratch);
                const bool use_pre_gpu =
                    pre_safe && pre_xq != nullptr && pre_xs != nullptr && lay.has_gpu && !lay.gpu_gu.empty() &&
                    matches_pre(lay.gpu_gu[0].mat.form);
                const bool use_pre_stream =
                    pre_safe && pre_xq != nullptr && pre_xs != nullptr && want_stream && !lay.stream_gu.empty() &&
                    matches_pre(lay.stream_gu[0].mat.form);
                const int64_t pre_ngrp = N / ((!pre_xq_is_v2 && pre_xq_g256) ? 256 : iqr::kBlockK);

                // Share the quantized FP32->i8 input written at the front of `pf_scratch` between GPU and Stream MoE
                // whenever both halves use the same rotation & activation scale contract.
                const bool share_xq =
                    !use_pre_stream && lay.has_gpu && want_stream && !lay.gpu_gu.empty() && !lay.stream_gu.empty() &&
                    lay.gpu_gu[0].mat.form.same_act_contract(lay.stream_gu[0].mat.form);

                iqr::MoeDeferredCombine* const def_ptr =
                    (tp_degree_ <= 1 && deferred_out != nullptr && !add_to_out && !want_stream && lay.has_gpu &&
                     !lay.has_cpu && step >= T)
                        ? deferred_out
                        : nullptr;
                const bool stream_add = lay.has_gpu || add_to_out;
                for (int64_t t0 = 0; t0 < T; t0 += step) {
                    const int64_t tc = std::min(step, T - t0);
                    const float* x_sub = x_f32 + t0 * N;
                    const int32_t* ids_sub = ids_dev + t0 * top_k;
                    const float* w_sub = weights_dev + t0 * top_k;
                    float* out_sub = out_f32 + t0 * N;
                    const float* sh_sub = shared_f32 ? (shared_f32 + t0 * N) : nullptr;
                    const float* sg_sub = shared_gate_f32 ? (shared_gate_f32 + t0) : nullptr;
                    if (lay.has_gpu) {
                        if (use_pre_gpu) {
                            iqr::moe_ffn_from_i8_multi(
                                lay.gpu_gu.data(), static_cast<int>(lay.gpu_gu.size()), lay.gpu_dn.data(),
                                static_cast<int>(lay.gpu_dn.size()), pre_xq + t0 * N, pre_xs + t0 * pre_ngrp, ids_sub,
                                w_sub, static_cast<int>(tc), static_cast<int>(top_k), act, out_sub, N, pf_scratch,
                                stream, sh_sub, sg_sub, /*add_out=*/add_to_out, gpu_live, nullptr, def_ptr);
                        } else {
                            iqr::moe_ffn_multi(lay.gpu_gu.data(), static_cast<int>(lay.gpu_gu.size()),
                                               lay.gpu_dn.data(), static_cast<int>(lay.gpu_dn.size()), x_sub, N,
                                               ids_sub, w_sub, static_cast<int>(tc), static_cast<int>(top_k), act,
                                               out_sub, N, pf_scratch, stream, sh_sub, sg_sub, /*add_out=*/add_to_out,
                                               gpu_live, nullptr, def_ptr);
                        }
                    }
                    if (want_stream) {
                        if (waited_prefetch) {
                            (void) strata::gpu::stream_wait_event(stream, ev_slab_ready_);
                            waited_prefetch = false;
                        }
                        if (use_pre_stream) {
                            iqr::moe_ffn_from_i8_multi(
                                lay.stream_gu.data(), static_cast<int>(lay.stream_gu.size()), lay.stream_dn.data(),
                                static_cast<int>(lay.stream_dn.size()), pre_xq + t0 * N, pre_xs + t0 * pre_ngrp,
                                ids_sub, w_sub, static_cast<int>(tc), static_cast<int>(top_k), act, out_sub, N,
                                pf_scratch, stream, lay.has_gpu ? nullptr : sh_sub, lay.has_gpu ? nullptr : sg_sub,
                                /*add_out=*/stream_add, lay.stream_live_res_slot, nullptr);
                        } else if (share_xq) {
                            const auto* xq_cached = static_cast<const int8_t*>(pf_scratch);
                            const auto* xs_cached = reinterpret_cast<const float*>(
                                static_cast<const uint8_t*>(pf_scratch) +
                                align_up(static_cast<uint64_t>(tc) * static_cast<uint64_t>(N)));
                            iqr::moe_ffn_from_i8_multi(
                                lay.stream_gu.data(), static_cast<int>(lay.stream_gu.size()), lay.stream_dn.data(),
                                static_cast<int>(lay.stream_dn.size()), xq_cached, xs_cached, ids_sub, w_sub,
                                static_cast<int>(tc), static_cast<int>(top_k), act, out_sub, N, pf_scratch, stream,
                                nullptr, nullptr, /*add_out=*/true, lay.stream_live_res_slot, nullptr);
                        } else {
                            iqr::moe_ffn_multi(lay.stream_gu.data(), static_cast<int>(lay.stream_gu.size()),
                                               lay.stream_dn.data(), static_cast<int>(lay.stream_dn.size()), x_sub, N,
                                               ids_sub, w_sub, static_cast<int>(tc), static_cast<int>(top_k), act,
                                               out_sub, N, pf_scratch, stream, lay.has_gpu ? nullptr : sh_sub,
                                               lay.has_gpu ? nullptr : sg_sub, /*add_out=*/stream_add,
                                               lay.stream_live_res_slot, nullptr);
                        }
                    }
                }
                if (want_stream && slab == d_stream_slab_ && copy_stream_ != nullptr && ev_slab_done_ != nullptr) {
                    (void) strata::gpu::event_record(ev_slab_done_, stream);
                    slab_busy_ = true;
                    prefetched_layer_ = -1;
                    // Immediately queue the next CPU-overflow layer's DMA so it hides behind next layer's Attention.
                    for (int64_t nl = layer + 1; nl < static_cast<int64_t>(layers_.size()); ++nl) {
                        if (layers_[static_cast<size_t>(nl)].has_cpu &&
                            layers_[static_cast<size_t>(nl)].cpu_blob_bytes > 0) {
                            prefetch_layer(nl, stream);
                            break;
                        }
                    }
                }
                return true;
            }
        }

        // Small-batch decode (exec_mode == Decode, helper OFF, T <= decode_mapped_max_t_) with mapped overflow:
        // GPU kernels read resident VRAM experts and pinned host USM overflow experts directly in ONE fused pass.
        if (exec_mode == MixExecMode::Decode && !helper_active_ && T >= 1 && T <= decode_mapped_max_t_ &&
            lay.has_cpu && lay.decode_mapped_ready && !lay.mapped_gu.empty() && !lay.mapped_dn.empty()) {
            if (!ensure_moe_scratch(static_cast<int>(T), static_cast<int>(top_k), err)) return false;
            const bool use_pre_mapped =
                pre_xq != nullptr && pre_xs != nullptr &&
                (lay.mapped_gu[0].mat.form.is_mix_v2() == pre_xq_is_v2) &&
                (pre_xq_is_v2
                     ? (lay.mapped_gu[0].mat.form.fwht_block == pre_xq_fwht_block &&
                        lay.mapped_gu[0].mat.form.xform_id == pre_xq_xform_id)
                     : (lay.mapped_gu[0].mat.form.rotated == pre_xq_rotated &&
                        (lay.mapped_gu[0].mat.form.scale == iqr::ScaleKind::U8Group256RowBf16) == pre_xq_g256));
            if (use_pre_mapped) {
                iqr::moe_ffn_from_i8_multi(lay.mapped_gu.data(), static_cast<int>(lay.mapped_gu.size()),
                                           lay.mapped_dn.data(), static_cast<int>(lay.mapped_dn.size()), pre_xq, pre_xs,
                                           ids_dev, weights_dev, static_cast<int>(T), static_cast<int>(top_k), act,
                                           out_f32, N, moe_scratch_, stream, shared_f32, shared_gate_f32,
                                           /*add_out=*/add_to_out, /*live_res_slot=*/nullptr, nullptr, nullptr,
                                           shared_join_stream, pre_dedup_n, pre_dedup_entries, pre_dedup_kcap);
            } else {
                iqr::moe_ffn_multi(lay.mapped_gu.data(), static_cast<int>(lay.mapped_gu.size()), lay.mapped_dn.data(),
                                   static_cast<int>(lay.mapped_dn.size()), x_f32, N, ids_dev, weights_dev,
                                   static_cast<int>(T), static_cast<int>(top_k), act, out_f32, N, moe_scratch_, stream,
                                   shared_f32, shared_gate_f32, /*add_out=*/add_to_out, /*live_res_slot=*/nullptr,
                                   nullptr, nullptr, shared_join_stream, pre_dedup_n, pre_dedup_entries,
                                   pre_dedup_kcap);
            }
            return true;
        }

        // Decode / small-T (or fallback if PCIe slab unavailable): copy routing ids & inputs into pinned host USM,
        // launch GPU MoE FIRST on `stream`, then wait only for `ev_d2h_done_` so CPU overflow computes in parallel
        // with GPU MoE instead of serializing behind `stream_sync`.
        int32_t* p_ids = nullptr;
        float* p_w = nullptr;
        float* p_x = nullptr;
        float* p_shared = nullptr;
        float* p_shared_gate = nullptr;
        float* p_cpu_out = nullptr;
        const float* cpu_shared = nullptr;
        const float* cpu_shared_gate = nullptr;

        if (lay.has_cpu) {
            if (!join_shared()) return false;
            if (ensure_decode_host_pin(n_slots, x_elems, static_cast<size_t>(T)) && decode_host_pin_ != nullptr) {
                const size_t slot_bytes = align_up(n_slots * sizeof(int32_t)) + align_up(n_slots * sizeof(float)) +
                                          align_up(x_elems * sizeof(float)) + align_up(x_elems * sizeof(float)) +
                                          align_up(static_cast<size_t>(T) * sizeof(float)) +
                                          align_up(x_elems * sizeof(float));
                const size_t slot_idx = static_cast<size_t>((decode_pin_slot_++) & 1u);
                auto* b = static_cast<uint8_t*>(decode_host_pin_) + slot_idx * slot_bytes;
                p_ids = reinterpret_cast<int32_t*>(b);
                b += align_up(n_slots * sizeof(int32_t));
                p_w = reinterpret_cast<float*>(b);
                b += align_up(n_slots * sizeof(float));
                p_x = reinterpret_cast<float*>(b);
                b += align_up(x_elems * sizeof(float));
                p_shared = reinterpret_cast<float*>(b);
                b += align_up(x_elems * sizeof(float));
                p_shared_gate = reinterpret_cast<float*>(b);
                b += align_up(static_cast<size_t>(T) * sizeof(float));
                p_cpu_out = reinterpret_cast<float*>(b);
            } else {
                h_ids_.resize(n_slots);
                h_w_.resize(n_slots);
                h_x_.resize(x_elems);
                h_shared_.resize(x_elems);
                h_shared_gate_.resize(static_cast<size_t>(T));
                h_cpu_out_.resize(x_elems);
                p_ids = h_ids_.data();
                p_w = h_w_.data();
                p_x = h_x_.data();
                p_shared = h_shared_.data();
                p_shared_gate = h_shared_gate_.data();
                p_cpu_out = h_cpu_out_.data();
            }
            if (!strata::gpu::copy_async(p_ids, ids_dev, n_slots * sizeof(int32_t), stream) ||
                !strata::gpu::copy_async(p_x, x_f32, x_elems * sizeof(float), stream) ||
                !strata::gpu::copy_async(p_w, weights_dev, n_slots * sizeof(float), stream)) {
                err = std::string("mix loader: sync CPU overflow inputs failed: ") + strata::gpu::last_error();
                return false;
            }
            if (!lay.has_gpu && shared_f32) {
                if (!strata::gpu::copy_async(p_shared, shared_f32, x_elems * sizeof(float), stream)) {
                    err = std::string("mix loader: sync CPU shared failed: ") + strata::gpu::last_error();
                    return false;
                }
                cpu_shared = p_shared;
                if (shared_gate_f32) {
                    if (!strata::gpu::copy_async(p_shared_gate, shared_gate_f32,
                                                 static_cast<size_t>(T) * sizeof(float), stream)) {
                        err = std::string("mix loader: sync CPU shared gate failed: ") + strata::gpu::last_error();
                        return false;
                    }
                    cpu_shared_gate = p_shared_gate;
                }
            }
            if (ev_d2h_done_ != nullptr) {
                if (!strata::gpu::event_record(ev_d2h_done_, stream)) {
                    err = std::string("mix loader: record D2H event failed: ") + strata::gpu::last_error();
                    return false;
                }
            }
        }

        if (lay.has_gpu) {
            if (!ensure_moe_scratch(static_cast<int>(T), static_cast<int>(top_k), err)) return false;
            const bool use_pre_gpu =
                pre_xq != nullptr && pre_xs != nullptr && !lay.gpu_gu.empty() &&
                (lay.gpu_gu[0].mat.form.is_mix_v2() == pre_xq_is_v2) &&
                (pre_xq_is_v2
                     ? (lay.gpu_gu[0].mat.form.fwht_block == pre_xq_fwht_block &&
                        lay.gpu_gu[0].mat.form.xform_id == pre_xq_xform_id)
                     : (lay.gpu_gu[0].mat.form.rotated == pre_xq_rotated &&
                        (lay.gpu_gu[0].mat.form.scale == iqr::ScaleKind::U8Group256RowBf16) == pre_xq_g256));
            const uint32_t* pd_n = (T <= 8) ? pre_dedup_n : nullptr;
            const void* pd_entries = (T <= 8) ? pre_dedup_entries : nullptr;
            const int pd_kcap = (T <= 8) ? pre_dedup_kcap : 0;
            if (use_pre_gpu) {
                iqr::moe_ffn_from_i8_multi(lay.gpu_gu.data(), static_cast<int>(lay.gpu_gu.size()), lay.gpu_dn.data(),
                                           static_cast<int>(lay.gpu_dn.size()), pre_xq, pre_xs, ids_dev, weights_dev,
                                           static_cast<int>(T), static_cast<int>(top_k), act, out_f32, N, moe_scratch_,
                                           stream, shared_f32, shared_gate_f32, /*add_out=*/add_to_out, gpu_live,
                                           nullptr, nullptr, shared_join_stream, pd_n, pd_entries, pd_kcap);
            } else {
                iqr::moe_ffn_multi(lay.gpu_gu.data(), static_cast<int>(lay.gpu_gu.size()), lay.gpu_dn.data(),
                                   static_cast<int>(lay.gpu_dn.size()), x_f32, N, ids_dev, weights_dev,
                                   static_cast<int>(T), static_cast<int>(top_k), act, out_f32, N, moe_scratch_, stream,
                                   shared_f32, shared_gate_f32, /*add_out=*/add_to_out, gpu_live, nullptr, nullptr,
                                   shared_join_stream, pd_n, pd_entries, pd_kcap);
            }
            shared_join_stream = nullptr;
        }
        if (!join_shared()) return false;

        if (lay.has_cpu) {
            using Clock = std::chrono::steady_clock;
            const auto t_wait0 = decode_stats ? Clock::now() : Clock::time_point{};
            if (ev_d2h_done_ != nullptr) {
                if (!strata::gpu::event_sync(ev_d2h_done_)) {
                    err = std::string("mix loader: wait D2H event failed: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (!strata::gpu::stream_sync(stream)) {
                err = std::string("mix loader: sync CPU overflow stream failed: ") + strata::gpu::last_error();
                return false;
            }
            if (decode_stats) {
                decode_stats->wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_wait0).count();
            }
            const int32_t* cpu_live_tbl =
                (exec_mode == MixExecMode::Prefill) ? lay.cpu_live_res_slot.data() : lay.decode_residual_live_slot.data();
            bool any_cpu = !lay.has_gpu && (!add_to_out || shared_f32 != nullptr);
            if (p_ids != nullptr && (decode_stats != nullptr || !any_cpu)) {
                int32_t seen_buf[64];
                int n_seen = 0;
                for (size_t s = 0; s < n_slots; ++s) {
                    const int32_t eid = p_ids[s];
                    if (eid >= 0 && eid < g_.n_expert && cpu_live_tbl[static_cast<size_t>(eid)] >= 0) {
                        any_cpu = true;
                        if (decode_stats == nullptr) break;
                        ++decode_stats->cpu_routed;
                        bool dup = false;
                        for (int j = 0; j < n_seen; ++j) {
                            if (seen_buf[j] == eid) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            if (n_seen < 64) seen_buf[n_seen++] = eid;
                            ++decode_stats->cpu_distinct;
                        }
                    }
                }
            }
            if (any_cpu && p_cpu_out != nullptr) {
                const auto t_cpu0 = decode_stats ? Clock::now() : Clock::time_point{};
                std::memset(p_cpu_out, 0, x_elems * sizeof(float));
                iqr::cpu::moe_ffn_multi(lay.cpu_gu.data(), static_cast<int>(lay.cpu_gu.size()), lay.cpu_dn.data(),
                                        static_cast<int>(lay.cpu_dn.size()), p_x, N, p_ids, p_w, static_cast<int>(T),
                                        static_cast<int>(top_k), act, p_cpu_out, N, cpu_shared, cpu_shared_gate,
                                        /*add_out=*/false, cpu_live_tbl, nullptr);
                if (decode_stats) {
                    decode_stats->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_cpu0).count();
                }
                if (!lay.has_gpu && !add_to_out) {
                    if (!strata::gpu::copy_async(out_f32, p_cpu_out, x_elems * sizeof(float), stream)) {
                        err = std::string("mix loader: upload CPU-only MoE output failed: ") +
                              strata::gpu::last_error();
                        return false;
                    }
                } else {
                    if (!ensure_cpu_out_dev(x_elems, err)) return false;
                    if (!strata::gpu::copy_async(d_cpu_out_, p_cpu_out, x_elems * sizeof(float), stream)) {
                        err = std::string("mix loader: upload CPU overflow output failed: ") +
                              strata::gpu::last_error();
                        return false;
                    }
                    strata::kernels::add_inplace(out_f32, d_cpu_out_, static_cast<int64_t>(x_elems), stream);
                }
            }
        }
    } catch (const std::exception& e) {
        err = std::string("mix loader: run_moe: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace strata::core
