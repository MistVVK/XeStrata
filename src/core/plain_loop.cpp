// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_loop.cpp - ModelArch::Inkling2Loop (both GGUF and .strata v1.1) inside PlainModel, built on the
// shared kernels and runtimes: VisitSchedule, loop_ops, relpos_sink_gqa_attn, qsa_select (U4), DsparkDrafter
// (.strata only), prefill::Gemm, native_mmvq, ExpertCache/MoeWindow/prompt_routed (GGUF), and strata_experts +
// sk_codecs (.strata).  Zero hardcoded model dimensions; every size comes from ModelSpec / VisitSchedule at run time.
#include "strata/core/plain_model.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/strata_manifest.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/yskn.hpp"
#include "strata/core/device.hpp"
#include "strata/core/dspark.hpp"
#include "strata/core/elastic_kv_ssd.hpp"
#include "strata/core/expert_tier.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/graph.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/twindex.hpp"
#include "strata/core/visit_schedule.hpp"
#include "strata/core/vram_budget.hpp"
#include "strata/core/vram_profile.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/expert_act.hpp"
#include "strata/kernels/i8_gemm.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iqr.hpp"
#include "strata/kernels/iqr_moe.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/relpos_attn.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/strata_experts.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/platform/env.hpp"
#include "strata/platform/memory.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/quant/sk_codecs.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;
namespace art = strata::artifact;
namespace sk = strata::quant::sk;
namespace rad = strata::rad;
namespace iqr = strata::kernels::iqr;
using Clock = std::chrono::steady_clock;

constexpr int kF32 = 0;
constexpr int kBF16 = 30;
constexpr int kMaxLoopSlots = 16;

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t m = man;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Compute Gate/Up + SiTU (+ optional precomputed 1/sq_xd_dn) for output rows [ff0, ff1) of one .strata expert.
// Uses a fixed L1-resident stack tile for interleaved [g, u] values; zero heap allocations.
void eval_strata_gu_rows(const k::StrataExpertDev& ed, const float* inv_sq, const float* const* xptrs_f32,
                         const sk::BlockQ8_1_G64* const* xptrs_q8, int n, int D, int FF, int ff0, int ff1,
                         float situ_beta, float situ_linear_beta, float* h_base) noexcept {
    if (n <= 0 || ff0 >= ff1) return;
    const uint8_t* body = ed.body_ptr;
    constexpr int kMTile = 16;
    constexpr int kFfTile = 32;
    alignas(64) float gu_tile[kMTile * 2 * kFfTile];

    if (ed.gu_code == k::kStrataFmtSf4) {
        float hdr[4] = {};
        std::memcpy(hdr, body, 16);
        const float outer = hdr[0] / hdr[1];
        const size_t pb_sz = 2u * (size_t) FF * (size_t) (D / 2);
        const uint8_t* pb = body + 16;
        const uint8_t* sb = pb + pb_sz;
        for (int f0 = ff0; f0 < ff1; f0 += kFfTile) {
            const int f1 = std::min(ff1, f0 + kFfTile);
            const int fc = f1 - f0;
            const float* isq = (inv_sq != nullptr) ? (inv_sq + (size_t) f0) : nullptr;
            for (int m0 = 0; m0 < n; m0 += kMTile) {
                const int mt = std::min(kMTile, n - m0);
                sk::gemm_sf4_f32_rows(pb, sb, outer, nullptr, xptrs_f32 + (size_t) m0, gu_tile, 2u * (size_t) FF,
                                      (size_t) D, (size_t) mt, 2u * (size_t) f0, 2u * (size_t) f1, 2u * (size_t) fc);
                for (int t = 0; t < mt; ++t) {
                    sk::situ_invsq_interleaved_f32(gu_tile + (size_t) t * (2u * (size_t) fc), isq,
                                                   h_base + (size_t) (m0 + t) * (size_t) FF + (size_t) f0, (size_t) fc,
                                                   situ_beta, situ_linear_beta);
                }
            }
        }
    } else if (ed.gu_code == k::kStrataFmtMx8) {
        const size_t wb_sz = 2u * (size_t) FF * (size_t) D;
        const uint8_t* wb = body;
        const uint8_t* sb = wb + wb_sz;
        for (int f0 = ff0; f0 < ff1; f0 += kFfTile) {
            const int f1 = std::min(ff1, f0 + kFfTile);
            const int fc = f1 - f0;
            const float* isq = (inv_sq != nullptr) ? (inv_sq + (size_t) f0) : nullptr;
            for (int m0 = 0; m0 < n; m0 += kMTile) {
                const int mt = std::min(kMTile, n - m0);
                sk::gemm_mx8_f32_rows(wb, sb, nullptr, xptrs_f32 + (size_t) m0, gu_tile, 2u * (size_t) FF, (size_t) D,
                                      (size_t) mt, 2u * (size_t) f0, 2u * (size_t) f1, 2u * (size_t) fc);
                for (int t = 0; t < mt; ++t) {
                    sk::situ_invsq_interleaved_f32(gu_tile + (size_t) t * (2u * (size_t) fc), isq,
                                                   h_base + (size_t) (m0 + t) * (size_t) FF + (size_t) f0, (size_t) fc,
                                                   situ_beta, situ_linear_beta);
                }
            }
        }
    } else {
        const auto code = static_cast<sk::SkCode>(ed.gu_code);
        const size_t gu_rows = 2u * (size_t) FF;
        const uint8_t* gu = body + gu_rows;
        for (int f0 = ff0; f0 < ff1; f0 += kFfTile) {
            const int f1 = std::min(ff1, f0 + kFfTile);
            const int fc = f1 - f0;
            const float* isq = (inv_sq != nullptr) ? (inv_sq + (size_t) f0) : nullptr;
            for (int m0 = 0; m0 < n; m0 += kMTile) {
                const int mt = std::min(kMTile, n - m0);
                sk::gemm_sk_q8_1_rows_indexed(gu, code, xptrs_q8 + (size_t) m0, gu_tile, gu_rows, (size_t) D,
                                              (size_t) mt, 2u * (size_t) f0, 2u * (size_t) f1, 2u * (size_t) fc);
                for (int t = 0; t < mt; ++t) {
                    sk::situ_invsq_interleaved_f32(gu_tile + (size_t) t * (2u * (size_t) fc), isq,
                                                   h_base + (size_t) (m0 + t) * (size_t) FF + (size_t) f0, (size_t) fc,
                                                   situ_beta, situ_linear_beta);
                }
            }
        }
    }
}

// Compute Down projection for output rows [d0, d1) directly into y_base[i * D + d0..d1) and scale in-place by rw[i].
// For paired 2-row S_K down weights, d0 and d1 must be even.
void eval_strata_dn_rows(const k::StrataExpertDev& ed, const float* h_base, const sk::BlockQ8_1_G64* hq_base,
                         const float* rw_base, int n, int D, int FF, int d0, int d1, float* y_base) noexcept {
    if (n <= 0 || d0 >= d1) return;
    const uint8_t* body = ed.body_ptr;
    const size_t dc = (size_t) (d1 - d0);
    if (ed.dn_code == k::kStrataFmtSf4) {
        float hdr[4] = {};
        std::memcpy(hdr, body, 16);
        const float outer = hdr[2] / hdr[3];
        const size_t pb_sz = (size_t) D * (size_t) (FF / 2);
        const uint8_t* pb = body + ed.dn_off;
        const uint8_t* sb = pb + pb_sz;
        sk::gemm_sf4_f32_rows(pb, sb, outer, h_base, nullptr, y_base + (size_t) d0, (size_t) D, (size_t) FF, (size_t) n,
                              (size_t) d0, (size_t) d1, (size_t) D);
    } else if (ed.dn_code == k::kStrataFmtMx8) {
        const size_t wb_sz = (size_t) D * (size_t) FF;
        const uint8_t* wb = body + ed.dn_off;
        const uint8_t* sb = wb + wb_sz;
        sk::gemm_mx8_f32_rows(wb, sb, h_base, nullptr, y_base + (size_t) d0, (size_t) D, (size_t) FF, (size_t) n,
                              (size_t) d0, (size_t) d1, (size_t) D);
    } else {
        const auto code = static_cast<sk::SkCode>(ed.dn_code);
        sk::gemm_paired2_sk_q8_1_rows(body + ed.dn_off, code, hq_base, y_base + (size_t) d0, (size_t) D, (size_t) FF,
                                      (size_t) n, (size_t) (d0 / 2), (size_t) (d1 / 2), (size_t) D);
    }
    for (int i = 0; i < n; ++i) {
        sk::scale_f32_inplace(y_base + (size_t) i * (size_t) D + (size_t) d0, dc, rw_base[i]);
    }
}

bool read_gguf_f32(const GgufModel& m, const std::string& name, std::vector<float>& out, std::string& err) {
    size_t at = 0;
    const TensorInfo* ti = m.find(name, &at);
    if (ti == nullptr || !m.in_bounds(*ti, at)) {
        err = "plain loop: missing GGUF tensor " + name;
        return false;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(m.shard(at).tensor_data(*ti));
    const size_t raw_bytes = (size_t) tensor_payload_bytes(*ti);
    const int64_t cols = (int64_t) ti->shape[0];
    const int64_t rows = (int64_t) (ti->elements() / (uint64_t) cols);
    out.resize((size_t) rows * (size_t) cols);
    if (ti->type == 0) {
        std::memcpy(out.data(), ptr, out.size() * 4);
        strata::core::release_mapped_pages(ptr, raw_bytes);
        return true;
    }
    if (ti->type == 30) {
        const auto* p = reinterpret_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < out.size(); ++i) {
            const uint32_t u = (uint32_t) p[i] << 16;
            std::memcpy(&out[i], &u, 4);
        }
        strata::core::release_mapped_pages(ptr, raw_bytes);
        return true;
    }
    if (ti->type == 1) {
        const auto* p = reinterpret_cast<const uint16_t*>(ptr);
        for (size_t i = 0; i < out.size(); ++i) out[i] = f16_bits_to_f32(p[i]);
        strata::core::release_mapped_pages(ptr, raw_bytes);
        return true;
    }
    const size_t rb = k::cpu::native_row_bytes((int) ti->type, cols);
    if (rb == 0) {
        err = "plain loop: unsupported tensor type " + std::string(ti->type_name()) + " for " + name;
        return false;
    }
    for (int64_t r = 0; r < rows; ++r) {
        if (!k::cpu::native_row_to_float((int) ti->type, ptr + (size_t) r * rb, out.data() + (size_t) r * (size_t) cols, cols)) {
            err = "plain loop: dequant failed for " + name;
            return false;
        }
    }
    strata::core::release_mapped_pages(ptr, raw_bytes);
    return true;
}

// ---- .yskn v2 text models (Inkling-2-Mini): the shape, and the tensors placed in the .strata layouts ----

// The ModelSpec of a .yskn v2 text model from its text_config: the fields parse_strata_manifest reads from a .strata
// manifest's text_config, with the same defaults.
bool yskn_spec(const art::YsknV2TextConfig& tc, ModelSpec& s, std::string& err) {
    if (tc.num_hidden_layers <= 0 || tc.hidden_size <= 0 || tc.num_attention_heads <= 0 || tc.head_dim <= 0 ||
        tc.n_routed_experts <= 0 || tc.num_experts_per_tok <= 0 || tc.intermediate_size <= 0 || tc.vocab_size <= 0) {
        err = "plain loop: the .yskn text_config lacks the model's shape";
        return false;
    }
    s = ModelSpec{};
    s.arch = ModelArch::Inkling2Loop;
    s.arch_name = "inkling2_loop";
    s.n_layer = tc.num_hidden_layers;
    s.n_embd = tc.hidden_size;
    s.n_ff_exp = tc.intermediate_size;
    s.n_head = tc.num_attention_heads;
    s.n_head_kv.assign((size_t) s.n_layer, tc.num_key_value_heads > 0 ? tc.num_key_value_heads : 8);
    s.key_length = tc.head_dim;
    s.value_length = s.key_length;
    s.relative_length = tc.d_rel > 0 ? tc.d_rel : 16;
    s.relative_extent = tc.rel_extent > 0 ? tc.rel_extent : 1024;
    s.swa_window = tc.sliding_window_size > 0 ? tc.sliding_window_size : 1024;
    s.sconv_l_cache = tc.sconv_kernel_size > 0 ? tc.sconv_kernel_size : 4;
    s.attn_res_block = tc.n_layers_per_attn_res_block > 0 ? tc.n_layers_per_attn_res_block : 6;
    s.n_expert = tc.n_routed_experts;
    s.n_expert_used = tc.num_experts_per_tok;
    s.gating = ExpertGating::Sigmoid;
    s.expert_gate_bias = true;
    s.expert_weights_scale = tc.route_scale > 0.f ? tc.route_scale : 8.0;
    s.vocab_padded = tc.vocab_size;
    s.vocab_unpadded = tc.unpadded_vocab_size > 0 ? tc.unpadded_vocab_size : tc.vocab_size;
    s.context_length = tc.model_max_length > 0 ? tc.model_max_length : 1048576;
    s.rms_eps = tc.rms_norm_eps > 0.f ? tc.rms_norm_eps : 1e-6;
    s.qk_clip = tc.qk_l2_clip_threshold > 0.f ? tc.qk_l2_clip_threshold : 22.627416997969522;
    s.relative_clip = tc.rel_l2_clip_threshold > 0.f ? tc.rel_l2_clip_threshold : 8.0;
    s.log_scale_floor = tc.log_scaling_n_floor > 0 ? tc.log_scaling_n_floor : 8192;
    s.log_scale_alpha = tc.log_scaling_alpha > 0.f ? tc.log_scaling_alpha : 0.1;
    s.situ_beta = tc.mlp_gate_softcap > 0.f ? tc.mlp_gate_softcap : 4.0;
    s.situ_linear_beta = tc.mlp_up_softcap > 0.f ? tc.mlp_up_softcap : 25.0;
    s.final_logit_softcap = tc.final_logit_softcapping > 0.f ? tc.final_logit_softcapping : 30.0;
    if (tc.has_loop_config) {
        s.loop_start = tc.loop_config.core_start;
        s.loop_end = tc.loop_config.core_end;
        s.loop_count = tc.loop_config.num_passes;
        s.loop_gate_rank = tc.loop_config.gate_rank;
    }
    s.swa.assign((size_t) s.n_layer, false);
    s.recurrent.assign((size_t) s.n_layer, false);
    for (int id : tc.local_layer_ids)
        if (id >= 0 && id < s.n_layer) s.swa[(size_t) id] = true;
    return true;
}

// The end-of-sequence id the config.json beside a .yskn model names (the converter copies the model's config there),
// left as it is when there is none.
void yskn_sibling_ids(const std::string& model_path, int32_t& eos) {
    const std::filesystem::path cfg = std::filesystem::path(model_path).parent_path() / "config.json";
    std::ifstream f(cfg, std::ios::binary);
    if (!f) return;
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    try {
        art::manifest_detail::JsonParser p{text.data(), text.size(), 0};
        const art::manifest_detail::JsonVal root = p.parse_val();
        if (const auto* v = root.get("eos_token_id"); v != nullptr) {
            if (v->kind == art::manifest_detail::JsonVal::Int) {
                eos = (int32_t) v->as_i64(eos);
            } else if (v->kind == art::manifest_detail::JsonVal::Arr && !v->av.empty() &&
                       v->av[0].kind == art::manifest_detail::JsonVal::Int) {
                eos = (int32_t) v->av[0].as_i64(eos);
            }
        }
    } catch (const std::exception&) {
        // a config.json the parser does not take leaves the default, as a .strata manifest without the key does
        return;
    }
}

// The trunk matrices the loop multiplies through loop_linear_strata, which stay in their stored NVFP4 / MXFP8 code
// (the dense SF4 / MX8 layouts of strata_experts.hpp); every other trunk tensor is read as FP32 (the device vectors,
// the host tables, the router as a .strata file holds it) and is decoded exactly once at the load.
bool yskn_keeps_code(const std::string& name) {
    static constexpr const char* kSuffix[] = {
        ".attn.wq_du.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight", ".attn.wr_du.weight",
        ".attn.attn_sink_proj.weight", ".attn.gate_attn.weight", ".attn.wo_ud.weight",
        ".attn.k_sconv.weight_proj", ".attn.v_sconv.weight_proj", ".down_weight",
    };
    if (name == "model.llm.embed.weight" || name == "model.llm.unembed.weight") return true;
    for (const char* sfx : kSuffix) {
        const size_t n = std::strlen(sfx);
        if (name.size() > n && name.compare(name.size() - n, n, sfx) == 0) return true;
    }
    return false;
}

// One trunk tensor of a .yskn model as the loop holds it: its format and its bytes in that layout.
bool yskn_trunk_meta(const art::YsknV2TensorDesc& t, art::StrataTensorMeta& m, std::string& err) {
    using Enc = art::YsknV2Encoding;
    m = art::StrataTensorMeta{};
    m.name = t.name;
    m.shape = t.shape;
    // strata_embed_lookup handles BF16 / Q8Row / MX8 / F32 (not SF4); decode an NVFP4 embed table to FP32 at load.
    if (!yskn_keeps_code(t.name) || t.encoding == Enc::F32 ||
        (t.name == "model.llm.embed.weight" && t.encoding == Enc::Nvfp4)) {
        m.fmt = k::kStrataFmtF32;
        m.bytes = (uint64_t) t.numel() * 4u;
        return true;
    }
    if (t.encoding == Enc::Bf16) {
        m.fmt = k::kStrataFmtBf16;
        m.bytes = (uint64_t) t.numel() * 2u;
        return true;
    }
    if (t.shape.size() != 2 || (t.shape[1] & 31) != 0) {
        err = "plain loop: " + t.name + " is not a matrix of whole 32-column blocks";
        return false;
    }
    const art::YsknV2PartDesc* w = t.find_part("weight");
    const art::YsknV2PartDesc* s = t.find_part("scale");
    if (w == nullptr || s == nullptr) {
        err = "plain loop: " + t.name + " lacks its codes or scales";
        return false;
    }
    m.fmt = t.encoding == Enc::Nvfp4 ? k::kStrataFmtSf4 : k::kStrataFmtMx8;
    m.bytes = (m.fmt == k::kStrataFmtSf4 ? 16u : 0u) + w->nbytes + s->nbytes;
    return true;
}

// The bytes of `m` (yskn_trunk_meta's) for tensor `t`, into `dst` (m.bytes): the FP32 decode, the stored BF16 / F32
// data, or the codes and scales after SF4's {amax, denominator, 0, 0} header.
void yskn_trunk_bytes(const art::YsknFile& c, const art::YsknV2TensorDesc& t, const art::StrataTensorMeta& m,
                      uint8_t* dst) {
    using Enc = art::YsknV2Encoding;
    if (m.fmt == k::kStrataFmtF32 && t.encoding != Enc::F32) {
        art::decode_v2_f32(c, t, reinterpret_cast<float*>(dst));
        return;
    }
    if (m.fmt == k::kStrataFmtF32 || m.fmt == k::kStrataFmtBf16) {
        const art::YsknV2PartDesc* d = t.find_part("data");
        std::memcpy(dst, c.part_data(*d), (size_t) d->nbytes);
        return;
    }
    size_t at = 0;
    if (m.fmt == k::kStrataFmtSf4) {
        const float denom = c.tensor_denominator(t);
        if (!(denom > 0.0f) || !std::isfinite(denom))
            throw std::runtime_error("invalid NVFP4 denominator (" + std::to_string(denom) + ")");
        const float hdr[4] = {c.dense_nvfp4_amax(t), denom, 0.0f, 0.0f};
        std::memcpy(dst, hdr, sizeof(hdr));
        at = sizeof(hdr);
    }
    for (const char* part : {"weight", "scale"}) {
        const art::YsknV2PartDesc* p = t.find_part(part);
        std::memcpy(dst + at, c.part_data(*p), (size_t) p->nbytes);
        at += (size_t) p->nbytes;
    }
}

// ---- .rad v2 looped MoE (Inkling-2-Mini): the shape from the container metadata, and the trunk in IQR layouts ----

// A .rad trunk matrix runs through the IQR kernels (iqr::gemm / logits_i8).  It is placed in L.strunk as a
// StrataTensorMeta whose fmt is this tag and whose dev_ptr points at the device-resident iqr::WeightDev descriptor
// (loop_linear_strata casts it back).  Every other trunk tensor keeps its BF16 / F32 strata fmt.
constexpr int32_t kRadFmtIqr = 200;

bool rad_loop_i64(const rad::RadReader& rd, std::initializer_list<const char*> keys, int64_t& out) {
    for (const char* k : keys) {
        if (rd.get_i(k, out)) return true;
    }
    return false;
}

bool rad_loop_f64(const rad::RadReader& rd, std::initializer_list<const char*> keys, double& out) {
    for (const char* k : keys) {
        if (rd.get_f(k, out)) return true;
    }
    return false;
}

// The ModelSpec of a .rad looped MoE from its metadata: the same fields yskn_spec reads from a .yskn text_config,
// with the same defaults, so any inkling2_loop container (loop core, E, top_k, SiTU, SWA layers) loads dynamically.
bool rad_loop_spec(const rad::RadReader& rd, ModelSpec& s, std::string& err) {
    auto gi = [&](std::initializer_list<const char*> keys, int64_t def) -> int64_t {
        int64_t v = 0;
        return rad_loop_i64(rd, keys, v) ? v : def;
    };
    auto gf = [&](std::initializer_list<const char*> keys, double def) -> double {
        double v = 0.0;
        return rad_loop_f64(rd, keys, v) ? v : def;
    };
    s = ModelSpec{};
    s.arch = ModelArch::Inkling2Loop;
    s.arch_name = "inkling2_loop";
    s.n_layer = gi({"n_layers", "text_config.num_hidden_layers"}, 0);
    s.n_embd = gi({"n_embd", "text_config.hidden_size"}, 0);
    s.n_ff_exp = gi({"n_ff", "text_config.intermediate_size"}, 0);
    s.n_head = gi({"n_head", "text_config.num_attention_heads"}, 0);
    const int64_t nkv = gi({"n_head_kv", "text_config.num_key_value_heads"}, 8);
    s.key_length = gi({"head_dim", "text_config.head_dim"}, 0);
    s.value_length = s.key_length;
    s.n_expert = gi({"n_expert", "text_config.n_routed_experts"}, 0);
    s.n_expert_used = gi({"n_expert_used", "text_config.num_experts_per_tok"}, 0);
    s.vocab_padded = gi({"n_vocab", "text_config.vocab_size"}, 0);
    s.vocab_unpadded = gi({"text_config.unpadded_vocab_size", "unpadded_vocab_size"}, s.vocab_padded);
    if (s.n_layer <= 0 || s.n_embd <= 0 || s.n_head <= 0 || s.key_length <= 0 || s.n_ff_exp <= 0 ||
        s.n_expert <= 0 || s.n_expert_used <= 0 || s.vocab_padded <= 0) {
        err = "plain loop: the .rad metadata lacks the model's shape";
        return false;
    }
    s.n_head_kv.assign((size_t) s.n_layer, nkv);
    s.relative_length = gi({"text_config.d_rel", "d_rel"}, 16);
    s.relative_extent = gi({"text_config.rel_extent", "rel_extent"}, 1024);
    s.swa_window = gi({"text_config.sliding_window_size", "sliding_window_size"}, 1024);
    s.sconv_l_cache = gi({"text_config.sconv_kernel_size", "sconv_kernel_size"}, 4);
    s.attn_res_block = gi({"text_config.n_layers_per_attn_res_block", "n_layers_per_attn_res_block"}, 6);
    s.gating = ExpertGating::Sigmoid;
    s.expert_gate_bias = true;
    s.expert_weights_scale = gf({"text_config.route_scale", "route_scale"}, 8.0);
    s.context_length = gi({"text_config.model_max_length", "model_max_length"}, 1048576);
    s.rms_eps = gf({"rms_eps", "text_config.rms_norm_eps"}, 1e-6);
    s.qk_clip = gf({"text_config.qk_l2_clip_threshold", "qk_l2_clip_threshold"}, 22.627416997969522);
    s.relative_clip = gf({"text_config.rel_l2_clip_threshold", "rel_l2_clip_threshold"}, 8.0);
    s.log_scale_floor = gi({"text_config.log_scaling_n_floor", "log_scaling_n_floor"}, 8192);
    s.log_scale_alpha = gf({"text_config.log_scaling_alpha", "log_scaling_alpha"}, 0.1);
    s.situ_beta = gf({"text_config.mlp_gate_softcap", "mlp_gate_softcap"}, 4.0);
    s.situ_linear_beta = gf({"text_config.mlp_up_softcap", "mlp_up_softcap"}, 25.0);
    s.final_logit_softcap = gf({"text_config.final_logit_softcapping", "final_logit_softcapping"}, 30.0);
    s.loop_start = gi({"text_config.loop_config.core_start", "loop_config.core_start"}, 0);
    s.loop_end = gi({"text_config.loop_config.core_end", "loop_config.core_end"}, 0);
    s.loop_count = gi({"text_config.loop_config.num_passes", "loop_config.num_passes"}, 1);
    s.loop_gate_rank = gi({"text_config.loop_config.gate_rank", "loop_config.gate_rank"}, 0);
    s.swa.assign((size_t) s.n_layer, false);
    s.recurrent.assign((size_t) s.n_layer, false);
    if (const char* lt = rd.get_s("text_config.local_layer_ids", rd.get_s("local_layer_ids", nullptr));
        lt != nullptr) {
        std::istringstream iss(lt);
        int id = 0;
        while (iss >> id)
            if (id >= 0 && id < s.n_layer) s.swa[(size_t) id] = true;
    }
    return true;
}

}  // namespace

struct PlainModel::LoopState {
    bool is_strata = false;   ///< the container path (.strata v1.1, or a .yskn v2 placed in its layouts), not GGUF
    bool is_yskn = false;     ///< ...of which a .yskn v2 text model
    std::string build_label;
    int32_t eos_id = 200006;
    int32_t eot_id = 199999;
    int32_t image_pad_id = 200054;
    VisitSchedule sched;
    int n_phys = 0, n_visits = 0, D = 0, FF = 0, NH = 0, NKV = 0, HD = 0;
    int d_rel = 0, rel_extent = 0, swa_win = 0, sconv_k = 4, block_size = 6;
    int core_start = 0, core_end = 0, num_passes = 0, gate_rank = 0;
    int E = 0, K = 0, K_dec = 0, K_pf = 0, K_core = 0, V_pad = 0, V_un = 0;
    int ced_native_k = 0;
    float ced_theta = 0.0f;
    uint32_t* d_ced_active_dec = nullptr;
    int64_t ced_dec_token_visits = 0;
    int total_slots = 1;       // slot 0 = live session (-1), slots 1..batch_slots = batch slots
    int batch_slots = 0;
    int max_ctx = 4096;
    int max_batch = 512;
    int ring_cap = 8;
    float eps = 1e-6f;

    // Shared GEMM handle (for dense prefill, QSA indexer, .strata expert prefill)
    prefill::Gemm gemm;
    uint16_t* gemm_scratch = nullptr;
    int64_t gemm_scratch_elems = 0;
    uint16_t* x16_dev = nullptr;

    // Device allocations owned by LoopState
    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;

    template <typename T>
    T* dalloc(size_t n) {
        void* p = nullptr;
        if (!strata::gpu::alloc_device(&p, std::max<size_t>(n, 1) * sizeof(T))) return nullptr;
        dev_allocs.push_back(p);
        return static_cast<T*>(p);
    }
    template <typename T>
    T* halloc(size_t n) {
        void* p = nullptr;
        if (!strata::gpu::alloc_host(&p, std::max<size_t>(n, 1) * sizeof(T))) return nullptr;
        host_allocs.push_back(p);
        return static_cast<T*>(p);
    }

    // ---- GGUF dense weights ----
    struct GgufLayer {
        W wq, wk, wv, wr, wgate_attn, wo;
        W wsink, wrouter;
        W wk_dyn, wv_dyn;
        const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *v_norm = nullptr;
        const float *mlp_norm = nullptr, *router_bias = nullptr;
        const float *q_clip_scale = nullptr, *r_clip_scale = nullptr;
        const float *attn_res_q = nullptr, *mlp_res_q = nullptr;
        W ctrl_down[4];
        const float *ctrl_gain[4] = {}, *ctrl_forget[4] = {};
    };
    std::vector<GgufLayer> glayers;
    const float *embed_norm_w = nullptr, *output_res_q = nullptr, *final_norm_w = nullptr;
    W gguf_head;

    // ---- .strata weights & heterogeneous expert slabs ----
    art::StrataManifest sman;
    std::unordered_map<std::string, art::StrataTensorMeta> strunk;
    struct StrataLayer {
        const art::StrataTensorMeta *wq = nullptr, *wk = nullptr, *wv = nullptr, *wr = nullptr;
        const art::StrataTensorMeta *wsink = nullptr, *wgate_attn = nullptr, *wo = nullptr;
        const art::StrataTensorMeta *wk_dyn = nullptr, *wv_dyn = nullptr, *wrouter = nullptr;
        const art::StrataTensorMeta* ctrl_down[4] = {};
        const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *v_norm = nullptr;
        const float *mlp_norm = nullptr, *router_bias = nullptr;
        const float *attn_res_q = nullptr, *mlp_res_q = nullptr;
        const float *ctrl_gain[4] = {}, *ctrl_forget[4] = {};
    };
    std::vector<StrataLayer> slayers;
    const art::StrataTensorMeta *s_embed = nullptr, *s_unembed = nullptr;
    const float *s_embed_norm = nullptr, *s_output_res_q = nullptr, *s_final_norm = nullptr;
    std::vector<k::StrataExpertDev> h_ed;
    k::StrataExpertDev* d_ed = nullptr;
    int n_vram_experts = 0, n_host_experts = 0;
    int64_t strata_hits = 0, strata_misses = 0;
    int8_t* xq_s8_dev = nullptr;
    float* xsc_dev = nullptr;
    k::StrataQ8_1_G64* s_xq_g64 = nullptr;
    k::StrataQ8_1_G64* s_hq_g64 = nullptr;
    float* s_moe_h = nullptr;
    float* s_moe_yp = nullptr;
    int32_t *s_moe_uexp = nullptr, *s_moe_uoff = nullptr, *s_moe_ucnt = nullptr, *s_moe_pairs = nullptr,
            *s_moe_n_uniq = nullptr;
    int32_t *s_moe_tile_exp = nullptr, *s_moe_tile_off = nullptr, *s_moe_tile_cnt = nullptr, *s_moe_n_tiles = nullptr;
    // Shared INT8 matrix-engine grouped prefill state (iq_mmq_grouped for .strata S_K experts)
    struct StrataMmqBucket {
        int code = 0;
        int start = 0;
        int count = 0;
    };
    std::vector<uint8_t> s_mmq_layer_ok;
    std::vector<std::vector<StrataMmqBucket>> s_mmq_gu_bkts, s_mmq_dn_bkts;
    const uint8_t **d_mmq_gu_wtab = nullptr, **d_mmq_dn_wtab = nullptr;
    int32_t *d_mmq_gu_slot_of_exp = nullptr, *d_mmq_dn_slot_of_exp = nullptr;
    int32_t *d_mmq_gu_bkt_of_slot = nullptr, *d_mmq_dn_bkt_of_slot = nullptr;
    int32_t *s_mmq_gu_bounds = nullptr, *s_mmq_dn_bounds = nullptr;
    int32_t *s_mmq_gu_slot_of_pair = nullptr, *s_mmq_gu_to_dn_row = nullptr;
    int32_t *s_mmq_gu_row_exp = nullptr, *s_mmq_dn_pairs = nullptr;
    int32_t *s_mmq_ident = nullptr, *s_mmq_stats = nullptr, *h_mmq_stats = nullptr;
    uint8_t *s_mmq_xq = nullptr, *s_mmq_hq = nullptr;
    float* s_mmq_ygu = nullptr;
    bool s_mmq_ready = false;
    std::vector<uint8_t> layer_all_sk;
    std::vector<uint8_t> layer_has_sf4_mx8;
    std::vector<uint8_t> layer_all_sf4_mx8;
    bool s_sk_tc_ready = false;
    bool s_sf4_tc_ready = false;
    // Prefill FP16 buffers for .strata experts
    uint16_t *s_dq_gu = nullptr, *s_dq_dn = nullptr, *s_ex_x16 = nullptr, *s_ex_h16 = nullptr;
    float *s_ex_ygu = nullptr, *s_ex_ydn = nullptr;
    // Host-overflow & host-binned staging for .strata experts (pinned for async H2D/D2H)
    float *h_s_xin = nullptr, *h_s_ycpu = nullptr, *d_s_ycpu = nullptr;
    int32_t *h_s_topk = nullptr, *h_s_pairs = nullptr, *h_s_uexp = nullptr, *h_s_uoff = nullptr, *h_s_ucnt = nullptr,
            *h_s_n_uniq = nullptr, *h_s_cpairs = nullptr, *d_s_cpairs = nullptr;
    float* h_s_topkw = nullptr;
    int32_t* h_dspark_tok = nullptr;
    struct StrataMoeItem { int e, off, cnt; };
    std::vector<int32_t> s_moe_cnt, s_moe_head, s_moe_next;
    std::vector<StrataMoeItem> s_gemm_items, s_cpu_items;
    std::vector<uint8_t> layer_has_host;                   // [n_phys]: 1 when any expert in layer resides on host
    std::vector<int32_t> h_s_inv_sq_idx;                   // [n_phys * E]: index into h_s_inv_sq (x FF), or -1
    std::vector<float> h_s_inv_sq;                         // precomputed 1.0f / sq_xd_dn for host S_K-down experts
    std::vector<sk::BlockQ8_1_G64> h_s_xq;                 // [MB, D / 64]: per-layer pre-quantized Q8_1 inputs
    std::vector<float> h_s_hbuf;                           // [MB * K, FF]: per-pair intermediate SiTU activations
    std::vector<sk::BlockQ8_1_G64> h_s_hq;                 // [MB * K, FF / 64]: per-pair quantized h for S_K down
    std::vector<const float*> h_s_xptrs_f32;               // [MB * K]: FP32 input token pointers per CPU pair
    std::vector<const sk::BlockQ8_1_G64*> h_s_xptrs_q8;    // [MB * K]: Q8_1 input token pointers per CPU pair
    std::vector<float> h_s_rw;                             // [MB * K]: router weights per CPU pair
    std::vector<int> h_s_cpu_off, h_s_order, h_s_hq_rows;  // pre-allocated task-planning buffers
    std::vector<int32_t> g_moe_cnt, g_moe_head, g_moe_next, g_cpu_exps;

    // ---- .rad v2 looped MoE (IQR trunk + tiered IQR experts) ----
    bool is_rad = false;
    std::vector<std::unique_ptr<iqr::WeightDev>> rad_wdevs;   // trunk / embed / head descriptors (dev_ptr targets)
    iqr::WeightDev rad_embed{};                               // canonical repacked token table for embed_lookup
    iqr::ExpertBlobLayout rad_blob{};                         // uniform [gu|dn] expert blob layout
    iqr::MoeActParams rad_act{};                              // SiTU (beta, linear_beta) from the metadata
    int32_t* d_rad_res = nullptr;                             // [n_phys * E] 0 = GPU-readable (VRAM or PCIe), -1 = CPU
    uint64_t *d_rad_gu_codes = nullptr, *d_rad_gu_scale = nullptr, *d_rad_gu_scale2 = nullptr, *d_rad_gu_aux = nullptr;
    uint64_t *d_rad_dn_codes = nullptr, *d_rad_dn_scale = nullptr, *d_rad_dn_scale2 = nullptr, *d_rad_dn_aux = nullptr;
    std::vector<iqr::WeightDev> rad_host_gu, rad_host_dn;     // [n_phys * E] host-blob views for the CPU offload
    void* rad_moe_scratch = nullptr;                          // moe_ffn scratch (max_batch * K rows)
    int8_t* rad_lin_xq = nullptr;                             // fwht128 int8 trunk activations [max_batch, max_K]
    float* rad_lin_xs = nullptr;                              // their per-128 scales [max_batch, max_K / 128]
    float *h_rad_xin = nullptr, *h_rad_miss = nullptr, *d_rad_miss = nullptr;
    int32_t* h_rad_topk = nullptr;
    float* h_rad_topkw = nullptr;
    std::vector<int8_t> h_rad_xq, h_rad_gxq;                  // [max_batch, D] token inputs; [max_pairs, D] gathered
    std::vector<float> h_rad_xs, h_rad_gxs, h_rad_y;          // scales; gathered scales; [max_pairs, D] CPU outputs
    std::vector<int32_t> h_rad_cpairs, h_rad_pairoff;         // compacted pair ids; pid -> compacted row (-1 resident)
    std::vector<int32_t> rad_cpu_exp, rad_cpu_off, rad_cpu_cnt;

    // ---- Pre-oriented shared device tables ----
    float* msg_queries_dev = nullptr;    // [core_len, 4, D]
    float* static_sconv_dev = nullptr;   // [n_phys, (2*kv_dim + 2*D) * sconv_k]
    float* rel_proj_pad_dev = nullptr;   // [n_phys, d_rel, rel_extent + 1]
    size_t sconv_layer_floats = 0, sconv_k_off = 0, sconv_v_off = 0, sconv_attn_off = 0, sconv_mlp_off = 0;
    // Per-layer all-head clip scales (broadcast from [head_dim] / [d_rel] if needed)
    std::vector<const float*> strata_q_clip, strata_r_clip;

    // ---- Per-visit KV cache & ShortConv state ----
    std::vector<int> visit_kv_stride;
    std::vector<uint16_t*> kv_k, kv_v;
    std::unique_ptr<ElasticKvSsd> elastic_kv;   // opt-in 3-tier global KV (XESTRATA_ELASTIC_KV_SSD / XESTRATA_ELASTIC_1M)
    std::vector<float*> sc_hist_k, sc_hist_v, sc_hist_attn, sc_hist_mlp;
    std::vector<float*> sc_snap_k, sc_snap_v, sc_snap_attn, sc_snap_mlp;
    std::vector<float*> sc_ring_k, sc_ring_v, sc_ring_attn, sc_ring_mlp;
    int last_ver_slot = -1, last_ver_pos0 = -1, last_ver_m = 0;

    // ---- Shared U4 QSA Indexer (QSAW v1) ----
    struct QsaState {
        static constexpr uint32_t kMagic = 0x51534157u;
        bool loaded = false;
        int n_full = 0, n_embd = 0, h_idx = 0, d_idx = 0, idx_block = 4;
        int budget = 2048, local = 256, sink = 16;
        int max_blocks = 0, cap = 0;
        std::string indexer_sha256;
        std::vector<int> fidx_of_visit;
        std::vector<uint16_t*> wq, wk;
        std::vector<float*> q_norm, k_norm, w_head;
        float *k_comp = nullptr, *tail = nullptr, *dummy_dead = nullptr;
        std::vector<float*> k_comp_layer;   ///< total_slots == 1: per-layer VRAM (native) or host USM (Twindex)
        std::unique_ptr<TwindexEngine> twindex;
        std::vector<uint8_t> slot_on;
        int n_new = 0, n_tail = 0;
        bool any_sparse = false;
        int32_t *new_dst = nullptr, *new_src = nullptr, *tail_row = nullptr, *tail_dst = nullptr, *q_slot = nullptr;
        uint8_t* use = nullptr;
        int32_t* steps = nullptr;
        uint16_t *kmean16 = nullptr, *q16 = nullptr;
        float *kraw = nullptr, *qraw = nullptr, *scores = nullptr;
        int32_t* ids = nullptr;
        int32_t *h_new_dst = nullptr, *h_new_src = nullptr, *h_tail_row = nullptr, *h_tail_dst = nullptr,
                *h_q_slot = nullptr, *h_steps = nullptr;
        uint8_t* h_use = nullptr;
        std::vector<int> s_latest;

        k::QsaShapes shapes() const {
            k::QsaShapes s;
            s.idx_n_head = h_idx;
            s.idx_dim = d_idx;
            s.idx_block = idx_block;
            s.idx_top_k = budget;
            s.page_size = 1;
            return s;
        }
    } qsa;

    // ---- Shared DSpark Drafter (.strata only, U5(a)) ----
    DsparkDrafter dspark;
    std::unique_ptr<DraftShortlist> dspark_shortlist;
    const void* dspark_unemb_dev = nullptr;
    float* b_taps4 = nullptr;
    int32_t pending_tok = -1;
    int64_t pending_pos = 0;
    std::vector<int32_t> pending_drafts;
    std::vector<strata::spec::DraftDist> pending_draft_dists;
    int64_t spec_windows = 0, spec_drafted = 0, spec_accepted = 0;
    double spec_ms_check = 0.0, spec_ms_draft = 0.0;

    // ---- Activation buffers ----
    uint8_t* b_scratch_arena = nullptr;   // unified aliased PrefillScratch arena
    int32_t *b_meta = nullptr, *h_meta = nullptr;
    uint8_t* h_is_img = nullptr;
    int32_t *b_tok_ids = nullptr, *b_slot_ids = nullptr, *b_pos = nullptr;
    uint8_t* b_is_img = nullptr;
    float *b_raw_emb = nullptr, *b_img_emb = nullptr;
    int32_t *b_active_slots = nullptr, *b_slot_tok_off = nullptr, *b_slot_tok_cnt = nullptr, *b_slot_tok_idx = nullptr;
    float *b_cur = nullptr, *b_res = nullptr, *b_blocks = nullptr, *b_prelude = nullptr;
    float *b_bank_blk = nullptr, *b_bank_out = nullptr, *b_msgs = nullptr, *b_in3 = nullptr;
    float *b_cat = nullptr, *b_ctrl_gate = nullptr;
    float *b_q = nullptr, *b_k_raw = nullptr, *b_v_raw = nullptr, *b_k = nullptr, *b_v = nullptr, *b_r = nullptr;
    float *b_kd_taps = nullptr, *b_vd_taps = nullptr, *b_sinks = nullptr, *b_gate_attn = nullptr;
    float *b_attn_out = nullptr, *b_wo_raw = nullptr, *b_wo = nullptr;
    float *b_mlp_in = nullptr, *b_r_logits = nullptr, *b_topk_w = nullptr, *b_moe_raw = nullptr, *b_moe_out = nullptr;
    int32_t* b_topk_idx = nullptr;
    float *b_h_out = nullptr, *b_h_norm = nullptr, *b_logits = nullptr;
    int32_t* b_out_tok = nullptr;
    uint8_t* b_xq8 = nullptr;   // q8_1 activations for GGUF decode linears & experts
    float* h_emb_stage = nullptr;
    int32_t* h_out_stage = nullptr;

    // ---- GGUF resident-decode fast-path device tables ----
    int32_t* d_res_table = nullptr;   // [n_phys * E] slot id per expert (-1 if not in VRAM)
    uint64_t* d_slot_off = nullptr;   // [n_slots] byte offsets in cache_.device_slot(0)
    int32_t* d_res_plan = nullptr;    // device plan buffer for strata::kernels::resident_plan
    uint32_t* d_res_skip = nullptr;   // device skip flag for resident_plan
    int64_t res_plan_capx = 0;
    int64_t gguf_dec_max_entries = 0;
    std::vector<int32_t> res_shadow;
    bool all_gguf_resident = false;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
    const uint8_t** d_grp_ptr = nullptr;
    void* d_exp_scratch = nullptr;
    float* d_exp_parts = nullptr;
    int32_t* h_res_topk = nullptr;
    float* h_res_topkw = nullptr;
    float* h_res_xin = nullptr;
    float* h_res_parts = nullptr;
    float* d_helper_tok = nullptr;
    float* h_helper_tok = nullptr;
    float* d_topk_w_masked = nullptr;
    float* h_topk_w_masked = nullptr;
    const uint8_t** h_grp_ptr_p = nullptr;
    int32_t *h_grp_start_p = nullptr, *h_ent_tok_p = nullptr, *h_ent_dst_p = nullptr, *h_ng_p = nullptr;
    std::vector<uint8_t> h_cpu_nact;
    int64_t gguf_hits = 0, gguf_misses = 0, gguf_offloaded = 0, gguf_ram_reads = 0, gguf_file_reads = 0;
    uint64_t gguf_file_bytes = 0;
    bool gguf_f32_situ = false;
    int logit_cap = 64;

    // ---- Precomputed visit schedule metadata & static decode graph cache ----
    struct VisitMeta {
        int ip = 0;
        int visit = 0;
        bool has_msgs = false;
        bool save_prelude = false;
        bool start_next_pass = false;
        int prelude_n_blocks = 0;
        int bank_n = 0;
        int n_blocks_pre = 0;
        int n_blocks_post = 0;
        int qsa_f = -1;
    };
    std::vector<VisitMeta> visit_meta;
    int final_n_blocks = 0;

    struct GraphKey {
        int M = 0;
        int n_active_slots = 0;
        bool save_ring = false;
        bool record_dspark = false;
        bool qsa_sparse = false;
        bool moe_host = false;
        bool is_prefill = false;
        bool operator<(const GraphKey& o) const noexcept {
            return std::tie(M, n_active_slots, save_ring, record_dspark, qsa_sparse, moe_host, is_prefill) <
                   std::tie(o.M, o.n_active_slots, o.save_ring, o.record_dspark, o.qsa_sparse, o.moe_host, o.is_prefill);
        }
        bool operator==(const GraphKey& o) const noexcept {
            return std::tie(M, n_active_slots, save_ring, record_dspark, qsa_sparse, moe_host, is_prefill) ==
                   std::tie(o.M, o.n_active_slots, o.save_ring, o.record_dspark, o.qsa_sparse, o.moe_host, o.is_prefill);
        }
    };
    struct LlkvTarget {
        int tgt_visit = -1;
        int src_visit = -1;
        int qsa_f = -1;
        uint16_t* wk = nullptr;    // FP16 [kv_dim, hidden]
        float* bk = nullptr;       // FP32 [kv_dim]
        uint16_t* wv = nullptr;    // FP16 [kv_dim, hidden]
        float* bv = nullptr;       // FP32 [kv_dim]
        uint16_t* wqsa = nullptr;  // FP16 [qsa_dim, hidden]
        float* bqsa = nullptr;     // FP32 [qsa_dim]
    };
    struct LlkvState {
        static constexpr uint32_t kMagic = 0x314B4C4Cu;  // "LLK1"
        bool loaded = false;
        int mode = 0;          // 24 or 36
        int min_tokens = 256;
        int hidden = 0;
        int kv_dim = 0;
        int qsa_dim = 0;
        uint16_t* fc1_w = nullptr;      // FP16 [hidden, D]
        float* fc1_b = nullptr;         // FP32 [hidden]
        uint16_t* fc2_w = nullptr;      // FP16 [hidden, hidden]
        float* fc2_b = nullptr;         // FP32 [hidden]
        float* h_p_f32 = nullptr;       // scratch FP32 [max_batch, hidden]
        uint16_t* h_p_f16 = nullptr;    // scratch FP16 [max_batch, hidden]
        uint16_t* h_mean_f16 = nullptr; // scratch FP16 [max_batch / 4 + 1, hidden]
        std::vector<LlkvTarget> targets;
        std::unordered_map<int, int> target_by_visit;
        int64_t chunks_applied = 0;
        int64_t tokens_applied = 0;
    } llkv;

    struct GraphBoundary {
        enum Kind : uint8_t { kQsa = 0, kMoe = 1, kLlkv = 2 };
        Kind kind = kQsa;
        int ip = 0;
        int qsa_f = -1;
        int k_used = 0;
    };
    struct GraphPlan {
        bool warmed = false;
        std::vector<strata::gpu::Graph*> segs;
        std::vector<GraphBoundary> boundaries;
    };
    std::map<GraphKey, GraphPlan> graphs;
    uint64_t cached_graph_epoch = 0;
    ShortPrefillGraphCache short_prefill_graphs;
    ShortPrefillMeta* d_short_meta = nullptr;
    ShortPrefillMeta* h_short_meta = nullptr;
    uint64_t kv_layout_epoch = 0;
    strata::gpu::Stream last_cs = nullptr;
    bool has_timing_key = false;
    GraphKey timing_key{};
    int timing_trial = 0;               // 0..9: 2 warmup + 4 straight (even) + 4 graph (odd), matching StepForm
    double timing_ms[2] = {0.0, 0.0};   // [0] graph, [1] straight
    bool graph_disabled_log = false;

    void clear_graphs() {
        for (auto& kv : graphs) {
            for (auto* g : kv.second.segs) strata::gpu::graph_destroy(g);
            kv.second.segs.clear();
            kv.second.boundaries.clear();
        }
        graphs.clear();
    }

    // ---- Sampler state ----
    k::SamplerParams sampler;
    k::SamplerParams bonus_sampler;
    bool bonus_sampler_on = false;
    bool capture_cands = false;
    k::SampleCandidates* d_cand = nullptr;
    k::SampleCandidates* h_cand = nullptr;
    int cand_cap = 0;
    float* logit_bias_dev = nullptr;
    float* logit_bias_alt_dev = nullptr;
    uint64_t logit_bias_alt_mask = 0;
    uint32_t* allowed_dev = nullptr;
    int allowed_rows = 0;
    int32_t* hist_dev = nullptr;
    int hist_len = 0;
    std::vector<std::vector<int32_t>> slot_hist;
    std::vector<float*> slot_bias_dev;
    k::SamplerParams* slot_sp_dev = nullptr;

    ~LoopState() {
        if (d_ced_active_dec != nullptr && ced_dec_token_visits > 0 && (ced_theta > 0.0f || ced_native_k > 0)) {
            uint32_t active = 0;
            if (strata::gpu::copy(&active, d_ced_active_dec, sizeof(uint32_t))) {
                const double avg_k = (double) active / (double) ced_dec_token_visits;
                std::fprintf(stderr,
                             "xestrata (inkling2_loop): CED decode active K = %.3f (%u / %lld token-visits, "
                             "cap K=%d, native_k=%d, theta=%.3f)\n",
                             avg_k, active, (long long) ced_dec_token_visits, K_dec, ced_native_k, (double) ced_theta);
            }
        }
        if (llkv.loaded && llkv.chunks_applied > 0) {
            std::fprintf(stderr,
                         "xestrata (inkling2_loop): LLKV %d/48L applied on %lld intermediate chunk(s) (%lld tokens)\n",
                         llkv.mode, (long long) llkv.chunks_applied, (long long) llkv.tokens_applied);
        }
        clear_graphs();
        short_prefill_graphs.clear(last_cs);
        strata::gpu::free(d_short_meta);
        d_short_meta = nullptr;
        strata::gpu::free(h_short_meta);
        h_short_meta = nullptr;
        qsa.twindex.reset();
        elastic_kv.reset();
        dspark.release();
        for (void* p : dev_allocs) strata::gpu::free(p);
        for (void* p : host_allocs) strata::gpu::free(p);
        strata::gpu::free(logit_bias_dev);
        strata::gpu::free(logit_bias_alt_dev);
        strata::gpu::free(allowed_dev);
        strata::gpu::free(hist_dev);
        strata::gpu::free(d_cand);
        strata::gpu::free(h_cand);
        for (float* p : slot_bias_dev) strata::gpu::free(p);
    }

    int map_slot(int s) const noexcept {
        if (s < 0) return 0;
        return std::clamp(s + 1, 0, total_slots - 1);
    }
};

namespace {

bool loop_load_qsa(PlainModel::LoopState& L, const std::string& path, const std::string& model_path, int budget,
                   int local, int sink, strata::gpu::Stream cs, std::string& err) {
    auto& q = L.qsa;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "plain loop: cannot open QSA indexer " + path; return false; }
    {
        art::manifest_detail::Sha256 hasher;
        std::vector<uint8_t> hbuf(1u << 20);
        for (;;) {
            const size_t nr = std::fread(hbuf.data(), 1, hbuf.size(), fp);
            if (nr > 0) hasher.update(hbuf.data(), nr);
            if (nr < hbuf.size()) {
                if (std::ferror(fp)) {
                    std::fclose(fp);
                    err = path + ": failed reading QSA indexer for SHA-256";
                    return false;
                }
                break;
            }
            if (std::feof(fp) || std::ferror(fp)) {
                if (std::ferror(fp)) {
                    std::fclose(fp);
                    err = path + ": failed reading QSA indexer for SHA-256";
                    return false;
                }
                break;
            }
        }
        if (std::fseek(fp, 0, SEEK_SET) != 0) {
            std::fclose(fp);
            err = path + ": failed seeking QSA indexer";
            return false;
        }
        const auto dg = hasher.finish();
        static const char kHex[] = "0123456789abcdef";
        q.indexer_sha256.assign(64, '0');
        for (size_t bi = 0; bi < 32; ++bi) {
            q.indexer_sha256[2 * bi] = kHex[dg[bi] >> 4];
            q.indexer_sha256[2 * bi + 1] = kHex[dg[bi] & 0x0fu];
        }
    }
    int32_t h[7] = {};
    float theta = 0.0f;
    const bool head_ok = std::fread(h, 4, 7, fp) == 7 && std::fread(&theta, 4, 1, fp) == 1;
    auto fail = [&](const std::string& why) { std::fclose(fp); err = path + ": " + why; return false; };
    if (!head_ok || (uint32_t) h[0] != PlainModel::LoopState::QsaState::kMagic) return fail("not a QSA indexer (QSAW)");
    if (h[1] != 1) return fail("QSAW version " + std::to_string(h[1]) + " (expected 1)");
    q.n_full = h[2]; q.n_embd = h[3]; q.h_idx = h[4]; q.d_idx = h[5]; q.idx_block = h[6];
    if (q.n_embd != L.D || q.idx_block != 4 || q.d_idx != 128 || q.h_idx < 1 || q.h_idx > 16 ||
        q.n_full < 1 || q.n_full > L.n_visits)
        return fail("indexer shape mismatch (n_embd=" + std::to_string(q.n_embd) + " block=" +
                    std::to_string(q.idx_block) + " d_idx=" + std::to_string(q.d_idx) + ")");
    if (theta != 0.0f) return fail("RoPE QSA indexer not supported by NoPE loop path");
    std::vector<int32_t> vls((size_t) q.n_full);
    if (std::fread(vls.data(), 4, vls.size(), fp) != vls.size()) return fail("truncated visit list");
    q.fidx_of_visit.assign((size_t) L.n_visits, -1);
    for (int f = 0; f < q.n_full; ++f) {
        if (vls[(size_t) f] < 0 || vls[(size_t) f] >= L.n_visits) return fail("visit out of range");
        q.fidx_of_visit[(size_t) vls[(size_t) f]] = f;
    }
    const size_t nq = (size_t) q.h_idx * (size_t) q.d_idx * (size_t) q.n_embd;
    const size_t nk = (size_t) q.d_idx * (size_t) q.n_embd;
    std::vector<uint16_t> hq(nq), hk(nk);
    std::vector<float> hqn((size_t) q.d_idx), hkn((size_t) q.d_idx), hwh((size_t) q.h_idx);
    // NOLINTBEGIN(clang-analyzer-unix.Stream)
    for (int f = 0; f < q.n_full; ++f) {
        if (std::fread(hq.data(), 2, nq, fp) != nq || std::fread(hk.data(), 2, nk, fp) != nk ||
            std::fread(hqn.data(), 4, hqn.size(), fp) != hqn.size() ||
            std::fread(hkn.data(), 4, hkn.size(), fp) != hkn.size() ||
            std::fread(hwh.data(), 4, hwh.size(), fp) != hwh.size())
            return fail("truncated at full-attention layer " + std::to_string(f));
        uint16_t* dwq = L.dalloc<uint16_t>(nq);
        uint16_t* dwk = L.dalloc<uint16_t>(nk);
        float* dqn = L.dalloc<float>(hqn.size());
        float* dkn = L.dalloc<float>(hkn.size());
        float* dwh = L.dalloc<float>(hwh.size());
        if (!dwq || !dwk || !dqn || !dkn || !dwh ||
            !strata::gpu::copy(dwq, hq.data(), nq * 2) || !strata::gpu::copy(dwk, hk.data(), nk * 2) ||
            !strata::gpu::copy(dqn, hqn.data(), hqn.size() * 4) ||
            !strata::gpu::copy(dkn, hkn.data(), hkn.size() * 4) ||
            !strata::gpu::copy(dwh, hwh.data(), hwh.size() * 4))
            return fail("no VRAM for QSA indexer weights");
        q.wq.push_back(dwq); q.wk.push_back(dwk);
        q.q_norm.push_back(dqn); q.k_norm.push_back(dkn); q.w_head.push_back(dwh);
    }
    if (std::fgetc(fp) != EOF) return fail("longer than its header says");
    // NOLINTEND(clang-analyzer-unix.Stream)
    std::fclose(fp);

    q.budget = budget; q.local = local; q.sink = sink;
    q.max_blocks = (L.max_ctx + q.idx_block - 1) / q.idx_block + 1;
    q.cap = q.budget + q.idx_block;
    const size_t new_cap = (size_t) L.max_batch / (size_t) q.idx_block + (size_t) L.total_slots + 1u;

    const int sink_blk = q.sink / q.idx_block;
    const int local_blk = q.local / q.idx_block;
    TwindexFit tw_fit;
    TwindexStartupDecision tw_dec;
    bool tw_want = false;
    int64_t tw_native_first = 0;
    const int64_t tw_max_nq = std::max<int64_t>(16, L.max_batch);
    if (L.total_slots == 1 && twindex_requested() && q.h_idx == k::kTwindexHeads && q.d_idx == k::kTwindexIdxDim &&
        q.idx_block == 4) {
        const auto& tw_cfg = twindex_config();
        tw_native_first = std::clamp<int64_t>(tw_cfg.native_first, 0, q.n_full);
        const int64_t active_tw_layers = q.n_full - tw_native_first;
        if (active_tw_layers > 0) {
            std::string tw_err;
            bool tw_not_found = false;
            std::vector<std::string> tw_hints;
            if (!path.empty()) tw_hints.push_back(path);
            if (!model_path.empty()) tw_hints.push_back(model_path);
            if (twindex_load_fit(q.indexer_sha256, q.n_full, tw_fit, tw_err, tw_hints, &tw_not_found)) {
                size_t free_b = 0, total_b = 0;
                const bool mem_ok = strata::gpu::mem_info(&free_b, &total_b) && free_b > 0;
                tw_dec = twindex_decide_startup(active_tw_layers, q.max_blocks, tw_max_nq, free_b, mem_ok,
                                                /*with_current=*/true, /*native_use_rows=*/false, k::RopeScaling{},
                                                /*rope_bf16_table=*/false, tw_fit, "xestrata (inkling2_loop)", cs,
                                                sink_blk, local_blk);
                tw_want = tw_dec.enable;
            } else if (!tw_not_found || tw_cfg.force_on()) {
                std::fprintf(stderr, "xestrata (inkling2_loop): twindex disabled: %s (falling back to native QSA)\n",
                             tw_err.c_str());
            }
        }
    }

    q.k_comp_layer.clear();
    std::vector<const float*> tw_pooled((size_t) q.n_full, nullptr);
    size_t vram_key_bytes = 0;
    if (L.total_slots == 1) {
        q.k_comp_layer.assign((size_t) q.n_full, nullptr);
        const size_t layer_elems = (size_t) q.max_blocks * (size_t) q.d_idx;
        const size_t layer_bytes = layer_elems * sizeof(float);
        for (int f = 0; f < q.n_full; ++f) {
            bool use_host = tw_want && f >= tw_native_first;
            if (use_host) {
                void* hp = nullptr;
                void* dp = nullptr;
                if (strata::gpu::alloc_host(&hp, layer_bytes) && strata::gpu::device_pointer(&dp, hp)) {
                    std::memset(hp, 0, layer_bytes);
                    L.host_allocs.push_back(hp);
                    q.k_comp_layer[(size_t) f] = static_cast<float*>(dp);
                    tw_pooled[(size_t) f] = static_cast<const float*>(dp);
                } else {
                    std::fprintf(stderr,
                                 "xestrata (inkling2_loop): twindex: cannot pin %.1f MiB host RAM (falling back to VRAM)\n",
                                 (double) layer_bytes / 1048576.0);
                    tw_want = false;
                    use_host = false;
                }
            }
            if (!use_host) {
                q.k_comp_layer[(size_t) f] = L.dalloc<float>(layer_elems);
                if (!q.k_comp_layer[(size_t) f]) {
                    err = "plain loop: no VRAM for QSA indexer keys";
                    return false;
                }
                vram_key_bytes += layer_bytes;
            }
        }
    } else {
        const size_t tot_elems = (size_t) L.total_slots * (size_t) q.n_full * (size_t) q.max_blocks * (size_t) q.d_idx;
        q.k_comp = L.dalloc<float>(tot_elems);
        vram_key_bytes = tot_elems * sizeof(float);
    }
    q.tail = L.dalloc<float>((size_t) L.total_slots * (size_t) q.n_full * (size_t) q.idx_block * (size_t) q.n_embd);
    q.new_dst = L.dalloc<int32_t>(new_cap);
    q.new_src = L.dalloc<int32_t>(new_cap * (size_t) q.idx_block);
    q.tail_row = L.dalloc<int32_t>((size_t) L.max_batch);
    q.tail_dst = L.dalloc<int32_t>((size_t) L.max_batch);
    q.use = L.dalloc<uint8_t>((size_t) L.max_batch);
    q.steps = L.dalloc<int32_t>((size_t) L.max_batch * k::kStepCount);
    q.q_slot = L.dalloc<int32_t>((size_t) L.max_batch);
    q.kmean16 = L.dalloc<uint16_t>(new_cap * (size_t) q.n_embd);
    q.kraw = L.dalloc<float>(new_cap * (size_t) q.d_idx);
    q.q16 = L.dalloc<uint16_t>((size_t) L.max_batch * (size_t) q.n_embd);
    q.qraw = L.dalloc<float>((size_t) L.max_batch * (size_t) q.h_idx * (size_t) q.d_idx);
    q.scores = L.dalloc<float>((size_t) L.max_batch * (size_t) q.max_blocks);
    q.ids = L.dalloc<int32_t>((size_t) L.max_batch * (size_t) q.cap);
    q.h_new_dst = L.halloc<int32_t>(new_cap);
    q.h_new_src = L.halloc<int32_t>(new_cap * (size_t) q.idx_block);
    q.h_tail_row = L.halloc<int32_t>((size_t) L.max_batch);
    q.h_tail_dst = L.halloc<int32_t>((size_t) L.max_batch);
    q.h_use = L.halloc<uint8_t>((size_t) L.max_batch);
    q.h_steps = L.halloc<int32_t>((size_t) L.max_batch * k::kStepCount);
    q.h_q_slot = L.halloc<int32_t>((size_t) L.max_batch);
    q.s_latest.assign((size_t) L.total_slots * (size_t) q.idx_block, -1);
    if ((q.k_comp_layer.empty() && !q.k_comp) || !q.tail || !q.new_dst || !q.new_src || !q.tail_row || !q.tail_dst ||
        !q.use || !q.steps || !q.q_slot || !q.kmean16 || !q.kraw || !q.q16 || !q.qraw || !q.scores || !q.ids ||
        !q.h_new_dst || !q.h_new_src || !q.h_tail_row || !q.h_tail_dst || !q.h_use || !q.h_steps || !q.h_q_slot) {
        err = "plain loop: no VRAM for QSA indexer buffers";
        return false;
    }
    if (tw_want) {
        q.dummy_dead = L.dalloc<float>((size_t) q.d_idx);
        if (!q.dummy_dead) {
            err = "plain loop: no VRAM for Twindex dead buffer";
            return false;
        }
        strata::gpu::memset_async(q.dummy_dead, 0, (size_t) q.d_idx * sizeof(float), cs);
        auto tw = std::make_unique<TwindexEngine>();
        std::string tw_err;
        if (tw->init(tw_fit, tw_pooled, q.max_blocks, tw_max_nq, k::RopeScaling{}, /*rope_bf16_table=*/false, tw_err,
                     0, true, &tw_dec, sink_blk, local_blk)) {
            q.twindex = std::move(tw);
            if (tw_native_first > 0) {
                std::fprintf(stderr,
                             "xestrata (inkling2_loop): twindex keeping first %lld/%d QSA layer(s) native in VRAM "
                             "(%.1f MiB)\n",
                             (long long) tw_native_first, q.n_full, (double) vram_key_bytes / 1048576.0);
            }
        } else {
            std::fprintf(stderr, "xestrata (inkling2_loop): twindex init failed: %s (falling back to native QSA)\n",
                         tw_err.c_str());
        }
    }
    strata::gpu::memset_async(q.tail, 0,
                              (size_t) L.total_slots * (size_t) q.n_full * (size_t) q.idx_block * (size_t) q.n_embd * 4, cs);
    strata::gpu::stream_sync(cs);
    q.slot_on.assign((size_t) L.total_slots, 0);
    q.loaded = true;
    std::fprintf(stderr, "xestrata (inkling2_loop): QSA indexer %s: %d full visits, budget %d (sink %d, local %d), "
                         "VRAM keys %.1f MiB\n",
                 path.c_str(), q.n_full, q.budget, q.sink, q.local, (double) vram_key_bytes / 1048576.0);
    return true;
}

void loop_qsa_plan(PlainModel::LoopState& L, const int32_t* slot_ids, const int32_t* positions, int M,
                   strata::gpu::Stream cs) {
    auto& q = L.qsa;
    if (!q.loaded) return;
    const auto sh = q.shapes();
    q.any_sparse = false;
    if (M == 1) {
        const int s = slot_ids[0], p = positions[0];
        q.h_q_slot[0] = s;
        q.h_tail_row[0] = 0;
        q.h_tail_dst[0] = s * q.idx_block + (p & 3);
        q.n_tail = 1;
        q.n_new = 0;
        if ((p & 3) == 3) {
            q.h_new_dst[0] = s * q.max_blocks + (p >> 2);
            for (int i = 0; i < 3; ++i) q.h_new_src[i] = -1 - (s * q.idx_block + ((p - 3 + i) & 3));
            q.h_new_src[3] = 0;
            q.n_new = 1;
        }
        k::qsa_step_fill(q.h_steps, p, sh);
        q.h_use[0] = (q.slot_on[(size_t) s] && p + 1 > q.budget + q.idx_block - 1) ? 1 : 0;
        q.any_sparse = (q.h_use[0] != 0);
        if (q.n_new > 0) {
            strata::gpu::copy_async(q.new_dst, q.h_new_dst, 4, cs);
            strata::gpu::copy_async(q.new_src, q.h_new_src, 16, cs);
        }
        strata::gpu::copy_async(q.tail_row, q.h_tail_row, 4, cs);
        strata::gpu::copy_async(q.tail_dst, q.h_tail_dst, 4, cs);
        strata::gpu::copy_async(q.use, q.h_use, 1, cs);
        strata::gpu::copy_async(q.steps, q.h_steps, (size_t) k::kStepCount * 4, cs);
        strata::gpu::copy_async(q.q_slot, q.h_q_slot, 4, cs);
        return;
    }
    auto row_of = [&](int s, int p) {
        for (int m = 0; m < M; ++m) if (slot_ids[m] == s && positions[m] == p) return m;
        return -1;
    };
    std::fill(q.s_latest.begin(), q.s_latest.end(), -1);
    int n_new = 0, n_tail = 0;
    for (int m = 0; m < M; ++m) {
        const int s = slot_ids[m], p = positions[m];
        q.h_q_slot[m] = s;
        int& l = q.s_latest[(size_t) s * (size_t) q.idx_block + (size_t) (p & 3)];
        if (l < 0 || positions[l] < p) l = m;
        if ((p & 3) == 3) {
            q.h_new_dst[n_new] = s * q.max_blocks + (p >> 2);
            for (int rpos = p - 3; rpos <= p; ++rpos) {
                const int r = row_of(s, rpos);
                q.h_new_src[(size_t) n_new * (size_t) q.idx_block + (size_t) (rpos - (p - 3))] =
                    r >= 0 ? r : -1 - (s * q.idx_block + (rpos & 3));
            }
            ++n_new;
        }
        k::qsa_step_fill(q.h_steps + (size_t) m * k::kStepCount, p, sh);
        q.h_use[m] = (q.slot_on[(size_t) s] && p + 1 > q.budget + q.idx_block - 1) ? 1 : 0;
        q.any_sparse = q.any_sparse || (q.h_use[m] != 0);
    }
    for (size_t i = 0; i < q.s_latest.size(); ++i) {
        if (q.s_latest[i] >= 0) {
            q.h_tail_row[n_tail] = q.s_latest[i];
            q.h_tail_dst[n_tail] = (int32_t) i;
            ++n_tail;
        }
    }
    q.n_new = n_new;
    q.n_tail = n_tail;
    if (n_new > 0) {
        strata::gpu::copy_async(q.new_dst, q.h_new_dst, (size_t) n_new * 4, cs);
        strata::gpu::copy_async(q.new_src, q.h_new_src, (size_t) n_new * (size_t) q.idx_block * 4, cs);
    }
    if (n_tail > 0) {
        strata::gpu::copy_async(q.tail_row, q.h_tail_row, (size_t) n_tail * 4, cs);
        strata::gpu::copy_async(q.tail_dst, q.h_tail_dst, (size_t) n_tail * 4, cs);
    }
    strata::gpu::copy_async(q.use, q.h_use, (size_t) M, cs);
    strata::gpu::copy_async(q.steps, q.h_steps, (size_t) M * k::kStepCount * 4, cs);
    strata::gpu::copy_async(q.q_slot, q.h_q_slot, (size_t) M * 4, cs);
}

void loop_qsa_keys(PlainModel::LoopState& L, int f, const float* in_k, const int32_t* d_pos, int M,
                   strata::gpu::Stream cs) {
    auto& q = L.qsa;
    float* kc = q.k_comp_layer.empty() ? q.k_comp : q.k_comp_layer[(size_t) f];
    const int kc_nf = q.k_comp_layer.empty() ? q.n_full : 1;
    const int kc_fi = q.k_comp_layer.empty() ? f : 0;
    if (q.n_new > 0) {
        k::qsa_pool_preproj_f16(in_k, q.tail, q.new_src, q.kmean16, q.n_new, q.n_embd, q.n_full, f, q.idx_block, cs);
        L.gemm.f16(q.kmean16, q.wk[(size_t) f], q.kraw, q.n_new, q.d_idx, q.n_embd, q.d_idx);
        k::qsa_rmsnorm_scatter_blocks(q.kraw, q.k_norm[(size_t) f], q.new_dst, kc, q.n_new, q.d_idx, kc_nf, kc_fi,
                                      q.max_blocks, L.eps, cs);
        if (q.twindex && q.twindex->has_layer(f)) {
            bool contiguous = true;
            const int32_t b0 = q.h_new_dst[0];
            for (int i = 1; i < q.n_new; ++i) {
                if (q.h_new_dst[i] != b0 + i) { contiguous = false; break; }
            }
            if (contiguous && b0 >= 0 && b0 + q.n_new <= q.max_blocks)
                q.twindex->compress_range(f, b0, q.n_new, cs);
            else
                q.twindex->compress_steps(f, d_pos, 1, M, L.max_ctx, cs);
        }
    }
    if (q.n_tail > 0) {
        k::qsa_tail_scatter(in_k, q.tail_row, q.tail_dst, q.tail, q.n_tail, q.n_embd, q.n_full, f, q.idx_block, cs);
    }
}

void loop_qsa_select(PlainModel::LoopState& L, int f, const float* in_q, const int32_t* positions, int M,
                     strata::gpu::Stream cs) {
    auto& q = L.qsa;
    k::f32_to_f16_bulk(in_q, q.q16, (int64_t) M * q.n_embd, cs);
    L.gemm.f16(q.q16, q.wq[(size_t) f], q.qraw, M, (int64_t) q.h_idx * q.d_idx, q.n_embd, (int64_t) q.h_idx * q.d_idx);
    int64_t max_n_kv = 0;
    for (int m = 0; m < M; ++m) max_n_kv = std::max<int64_t>(max_n_kv, (int64_t) positions[m] + 1);
    const bool use_tw =
        q.twindex && q.twindex->has_layer(f) &&
        q.twindex->should_select(max_n_kv, std::min<int64_t>(M, k::kTwindexMaxBatch), q.budget);
    const auto sh = q.shapes();
    if (use_tw) {
        const float idx_scale = 1.0f / std::sqrt((float) q.d_idx);
        k::qsa_rmsnorm_heads_inplace(q.qraw, q.q_norm[(size_t) f], M * q.h_idx, q.d_idx, L.eps, cs,
                                     q.w_head[(size_t) f], q.h_idx, idx_scale);
        const int64_t active_blk = std::min<int64_t>(max_n_kv / q.idx_block + 1, q.max_blocks);
        q.twindex->select(f, q.dummy_dead, q.qraw, q.steps, M, q.cap, /*with_current=*/true, sh, q.ids, cs,
                          M > 4 ? active_blk : 0);
        return;
    }
    k::qsa_rmsnorm_heads_inplace(q.qraw, q.q_norm[(size_t) f], M * q.h_idx, q.d_idx, L.eps, cs);
    float* kc = q.k_comp_layer.empty() ? q.k_comp : q.k_comp_layer[(size_t) f];
    const int kc_nf = q.k_comp_layer.empty() ? q.n_full : 1;
    const int kc_fi = q.k_comp_layer.empty() ? f : 0;
    k::qsa_weighted_block_scores(kc, q.qraw, q.w_head[(size_t) f], q.steps, q.q_slot, q.use, M, kc_nf, kc_fi,
                                 q.max_blocks, q.h_idx, q.d_idx, q.idx_block, q.sink / q.idx_block, q.local / q.idx_block,
                                 q.scores, cs);
    const int64_t active_blk = std::min<int64_t>(max_n_kv / q.idx_block + 1, q.max_blocks);
    k::qsa_block_topk_with_current(q.scores, q.steps, M, q.max_blocks, q.cap, sh, q.ids, cs, M >= 16 ? active_blk : -1);
}

bool loop_load_llkv(PlainModel::LoopState& L, const std::string& path, int min_tokens, const ModelSpec& spec,
                    std::string& err) {
    auto& ll = L.llkv;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "plain loop: cannot open LLKV projector " + path; return false; }
    auto fail = [&](const std::string& why) {
        std::fclose(fp);
        err = path + ": " + why;
        return false;
    };
    int32_t hdr[8] = {};
    if (std::fread(hdr, sizeof(int32_t), 8, fp) != 8) return fail("failed reading LLK1 header");
    const uint32_t magic = (uint32_t) hdr[0];
    const int ver = hdr[1];
    const int mode_l = hdr[2];
    const int in_dim = hdr[3];
    const int hidden = hdr[4];
    const int kv_dim = hdr[5];
    const int qsa_dim = hdr[6];
    const int n_targets = hdr[7];
    const int expected_kv = L.NKV * L.HD;
    if (magic != PlainModel::LoopState::LlkvState::kMagic || ver != 1 || (mode_l != 24 && mode_l != 36) ||
        in_dim != L.D || hidden <= 0 || kv_dim != expected_kv || qsa_dim != 128 || n_targets <= 0 || n_targets > 8) {
        return fail("invalid LLK1 header (mode=" + std::to_string(mode_l) + " in=" + std::to_string(in_dim) +
                    " hid=" + std::to_string(hidden) + " kv=" + std::to_string(kv_dim) + " qsa=" +
                    std::to_string(qsa_dim) + " nt=" + std::to_string(n_targets) + ")");
    }
    const int exec_passes = (mode_l == 24) ? 1 : 2;
    if (L.num_passes <= exec_passes) {
        return fail("LLK1 mode " + std::to_string(mode_l) + " requires > " + std::to_string(exec_passes) +
                    " core passes (model has " + std::to_string(L.num_passes) + ")");
    }
    std::vector<int32_t> tgt_vls((size_t) n_targets), src_vls((size_t) n_targets);
    if (std::fread(tgt_vls.data(), sizeof(int32_t), (size_t) n_targets, fp) != (size_t) n_targets ||
        std::fread(src_vls.data(), sizeof(int32_t), (size_t) n_targets, fp) != (size_t) n_targets) {
        return fail("failed reading LLK1 target/src virtual layers");
    }
    const int core_len = L.core_end - L.core_start;
    const int skip_first_v = L.core_start + exec_passes * core_len;
    const int skip_last_v = L.core_start + L.num_passes * core_len - 1;
    auto visit_to_ip = [&](int v) -> int {
        if (v < L.core_start) return v;
        if (v <= skip_last_v) return L.core_start + (v - L.core_start) % core_len;
        return L.core_end + (v - (skip_last_v + 1));
    };
    for (int i = 0; i < n_targets; ++i) {
        const int tv = tgt_vls[(size_t) i];
        const int sv = src_vls[(size_t) i];
        if (tv < skip_first_v || tv > skip_last_v || sv < 0 || sv >= skip_first_v) {
            return fail("LLK1 target/src visit out of range (tgt=" + std::to_string(tv) + " src=" +
                        std::to_string(sv) + ")");
        }
        if (spec.layer_swa(visit_to_ip(tv)) || spec.layer_swa(visit_to_ip(sv))) {
            return fail("LLK1 target/src visit must be a global attention layer");
        }
    }

    size_t vram_bytes = 0;
    auto read_f16_dev = [&](size_t elems, uint16_t*& dst, const char* what) -> bool {
        std::vector<uint16_t> tmp(elems);
        if (std::fread(tmp.data(), sizeof(uint16_t), elems, fp) != elems) {
            err = path + ": truncated LLK1 payload at " + what;
            return false;
        }
        dst = L.dalloc<uint16_t>(elems);
        if (!dst || !strata::gpu::copy(dst, tmp.data(), elems * sizeof(uint16_t))) {
            err = "plain loop: no VRAM for LLKV " + std::string(what);
            return false;
        }
        vram_bytes += elems * sizeof(uint16_t);
        return true;
    };
    auto read_f16_as_f32_dev = [&](size_t elems, float*& dst, const char* what) -> bool {
        std::vector<uint16_t> tmp16(elems);
        if (std::fread(tmp16.data(), sizeof(uint16_t), elems, fp) != elems) {
            err = path + ": truncated LLK1 bias at " + what;
            return false;
        }
        std::vector<float> tmp32(elems);
        for (size_t i = 0; i < elems; ++i) tmp32[i] = f16_bits_to_f32(tmp16[i]);
        dst = L.dalloc<float>(elems);
        if (!dst || !strata::gpu::copy(dst, tmp32.data(), elems * sizeof(float))) {
            err = "plain loop: no VRAM for LLKV " + std::string(what);
            return false;
        }
        vram_bytes += elems * sizeof(float);
        return true;
    };

    // NOLINTBEGIN(clang-analyzer-unix.Stream)
    if (!read_f16_dev((size_t) hidden * (size_t) in_dim, ll.fc1_w, "fc1.w") ||
        !read_f16_as_f32_dev((size_t) hidden, ll.fc1_b, "fc1.b") ||
        !read_f16_dev((size_t) hidden * (size_t) hidden, ll.fc2_w, "fc2.w") ||
        !read_f16_as_f32_dev((size_t) hidden, ll.fc2_b, "fc2.b")) {
        std::fclose(fp);
        return false;
    }
    ll.targets.clear();
    ll.target_by_visit.clear();
    ll.targets.resize((size_t) n_targets);
    for (int i = 0; i < n_targets; ++i) {
        auto& lt = ll.targets[(size_t) i];
        lt.tgt_visit = tgt_vls[(size_t) i];
        lt.src_visit = src_vls[(size_t) i];
        lt.qsa_f = L.qsa.loaded ? L.qsa.fidx_of_visit[(size_t) lt.tgt_visit] : -1;
        ll.target_by_visit[lt.tgt_visit] = i;
        if (!read_f16_dev((size_t) kv_dim * (size_t) hidden, lt.wk, "wk") ||
            !read_f16_as_f32_dev((size_t) kv_dim, lt.bk, "bk") ||
            !read_f16_dev((size_t) kv_dim * (size_t) hidden, lt.wv, "wv") ||
            !read_f16_as_f32_dev((size_t) kv_dim, lt.bv, "bv") ||
            !read_f16_dev((size_t) qsa_dim * (size_t) hidden, lt.wqsa, "wqsa") ||
            !read_f16_as_f32_dev((size_t) qsa_dim, lt.bqsa, "bqsa")) {
            std::fclose(fp);
            return false;
        }
    }
    if (std::fgetc(fp) != EOF) return fail("longer than its header says");
    // NOLINTEND(clang-analyzer-unix.Stream)
    std::fclose(fp);

    const size_t mb = (size_t) L.max_batch;
    ll.h_p_f32 = L.dalloc<float>(mb * (size_t) hidden);
    ll.h_p_f16 = L.dalloc<uint16_t>(mb * (size_t) hidden);
    ll.h_mean_f16 = L.dalloc<uint16_t>((mb / 4u + 1u) * (size_t) hidden);
    if (!ll.h_p_f32 || !ll.h_p_f16 || !ll.h_mean_f16) {
        err = "plain loop: no VRAM for LLKV scratch buffers";
        return false;
    }
    ll.mode = mode_l;
    ll.min_tokens = std::max(64, min_tokens);
    ll.hidden = hidden;
    ll.kv_dim = kv_dim;
    ll.qsa_dim = qsa_dim;
    ll.loaded = true;
    std::fprintf(stderr,
                 "xestrata (inkling2_loop): loaded Coda-preserving %d/48L LLKV+QSA projector (%d targets, %.2f MiB, "
                 "min_tokens=%d)\n",
                 ll.mode, n_targets, (double) vram_bytes / (1024.0 * 1024.0), ll.min_tokens);
    return true;
}

void loop_run_llkv(PlainModel::LoopState& L, const ModelSpec& spec, const int32_t* d_slot_ids, const int32_t* d_pos,
                   int slot0, int M, int skip_first_v, int skip_last_v, int exec_passes, strata::gpu::Stream cs) {
    auto& ll = L.llkv;
    const int H = ll.hidden;
    const int kv_dim = L.NKV * L.HD;
    const int core_len = L.core_end - L.core_start;
    const size_t sc_kv_bytes = (size_t) (L.sconv_k - 1) * (size_t) kv_dim * sizeof(float);
    const size_t sc_d_bytes = (size_t) (L.sconv_k - 1) * (size_t) L.D * sizeof(float);
    const size_t sc_kv_off = (size_t) slot0 * (size_t) (L.sconv_k - 1) * (size_t) kv_dim;
    const size_t sc_d_off = (size_t) slot0 * (size_t) (L.sconv_k - 1) * (size_t) L.D;

    // 1. Compact O(T) residual MLP from end of executed pass: h_p = SiLU(fc2(SiLU(fc1(rms_norm(cur)))))
    k::llkv_rms_norm_f16(L.b_cur, L.x16_dev, M, L.D, L.eps, cs);
    L.gemm.f16(L.x16_dev, ll.fc1_w, ll.h_p_f32, M, H, L.D, H);
    k::llkv_bias_silu_f16(ll.h_p_f32, ll.fc1_b, ll.h_p_f16, M, H, cs);
    L.gemm.f16(ll.h_p_f16, ll.fc2_w, ll.h_p_f32, M, H, H, H);
    k::llkv_bias_silu_f16(ll.h_p_f32, ll.fc2_b, ll.h_p_f16, M, H, cs);

    const bool do_qsa = L.qsa.loaded && L.qsa.n_new > 0 && L.qsa.n_new == M / 4;
    if (do_qsa) {
        k::llkv_pool4_f16(ll.h_p_f16, ll.h_mean_f16, L.qsa.n_new, H, cs);
    }

    // 2. Project skipped global KV (+ QSA v3 keys) and copy latest executed pass SWA KV (+ ShortConv history).
    for (int v = skip_first_v; v <= skip_last_v; ++v) {
        const auto& vm = L.visit_meta[(size_t) v];
        const int src_pass_v = L.core_start + (exec_passes - 1) * core_len + (vm.ip - L.core_start);
        auto it = ll.target_by_visit.find(v);
        if (it != ll.target_by_visit.end()) {
            const auto& lt = ll.targets[(size_t) it->second];
            L.gemm.f16(ll.h_p_f16, lt.wk, L.b_k, M, kv_dim, H, kv_dim);
            L.gemm.f16(ll.h_p_f16, lt.wv, L.b_v, M, kv_dim, H, kv_dim);
            k::llkv_residual_kv_clip_rms_store_f16(L.kv_k[(size_t) lt.src_visit], L.kv_v[(size_t) lt.src_visit], L.b_k,
                                                   lt.bk, L.b_v, lt.bv, L.kv_k[(size_t) v], L.kv_v[(size_t) v],
                                                   d_slot_ids, d_pos, M, L.NKV, L.HD, (float) spec.qk_clip, L.eps,
                                                   L.visit_kv_stride[(size_t) v], cs);
            if (do_qsa && lt.qsa_f >= 0) {
                auto& q = L.qsa;
                const int f = lt.qsa_f;
                float* kc = q.k_comp_layer.empty() ? q.k_comp : q.k_comp_layer[(size_t) f];
                const int kc_nf = q.k_comp_layer.empty() ? q.n_full : 1;
                const int kc_fi = q.k_comp_layer.empty() ? f : 0;
                L.gemm.f16(ll.h_mean_f16, lt.wqsa, q.kraw, q.n_new, q.d_idx, H, q.d_idx);
                k::llkv_add_bias_inplace(q.kraw, lt.bqsa, q.n_new, q.d_idx, cs);
                k::qsa_rmsnorm_scatter_blocks(q.kraw, q.k_norm[(size_t) f], q.new_dst, kc, q.n_new, q.d_idx, kc_nf,
                                              kc_fi, q.max_blocks, L.eps, cs);
                if (q.twindex && q.twindex->has_layer(f)) {
                    bool contiguous = true;
                    const int32_t b0 = q.h_new_dst[0];
                    for (int i = 1; i < q.n_new; ++i) {
                        if (q.h_new_dst[i] != b0 + i) { contiguous = false; break; }
                    }
                    if (contiguous && b0 >= 0 && b0 + q.n_new <= q.max_blocks)
                        q.twindex->compress_range(f, b0, q.n_new, cs);
                    else
                        q.twindex->compress_steps(f, d_pos, 1, M, L.max_ctx, cs);
                }
            }
        } else {
            k::llkv_copy_swa_kv_f16(L.kv_k[(size_t) src_pass_v], L.kv_v[(size_t) src_pass_v], L.kv_k[(size_t) v],
                                    L.kv_v[(size_t) v], d_slot_ids, d_pos, M, kv_dim, L.visit_kv_stride[(size_t) v], cs);
        }
        strata::gpu::copy_async(L.sc_hist_k[(size_t) v] + sc_kv_off, L.sc_hist_k[(size_t) src_pass_v] + sc_kv_off,
                                sc_kv_bytes, cs);
        strata::gpu::copy_async(L.sc_hist_v[(size_t) v] + sc_kv_off, L.sc_hist_v[(size_t) src_pass_v] + sc_kv_off,
                                sc_kv_bytes, cs);
        strata::gpu::copy_async(L.sc_hist_attn[(size_t) v] + sc_d_off, L.sc_hist_attn[(size_t) src_pass_v] + sc_d_off,
                                sc_d_bytes, cs);
        strata::gpu::copy_async(L.sc_hist_mlp[(size_t) v] + sc_d_off, L.sc_hist_mlp[(size_t) src_pass_v] + sc_d_off,
                                sc_d_bytes, cs);
    }
    ++ll.chunks_applied;
    ll.tokens_applied += M;
}

// Defined below; load_loop's warm-up calls them.
// A cache scoped to one projection group. The backing slot is overwritten on the next distinct input;
// it must never be reused across a writer to the source (even if the address is the same).
struct LoopIqrInput {
    const float* source = nullptr;
    int cols = 0;
};

bool loop_linear_gemm_enabled() {
    static const bool on = strata::env_auto("LOOP_LINEAR_GEMM") != 0;
    return on && !prefill::prefill_fp32_ref_enabled();
}

void loop_linear_strata(PlainModel::LoopState& L, const art::StrataTensorMeta& ti, const float* X, float* Y, int M,
                        int N_override, strata::gpu::Stream cs, bool q8_ready = false, bool x16_ready = false,
                        LoopIqrInput* prepared = nullptr);
void loop_run_moe_rad(PlainModel::LoopState& L, int ip, int M, int k_used, k::cpu::ExpertPool* pool,
                      strata::gpu::Stream cs, double* cpu_ms_acc = nullptr);

}  // namespace

// Repack one .rad IQR matrix into device buffers and return its WeightDev (owned by L.rad_wdevs).  `rows_override`
// truncates the row count (the head is read at the unpadded vocabulary width).
static const iqr::WeightDev* rad_upload_iqr(rad::RadReader& rd, const std::string& name, PlainModel::LoopState& L,
                                            std::string& err, int rows_override = -1) {
    const rad::RadFileEntry* e = rd.find(name);
    if (e == nullptr) { err = "plain loop: .rad missing matrix " + name; return nullptr; }
    iqr::Form form{};
    int r = 0, c = 0;
    iqr::CanonicalPlanes src{};
    if (!iqr::extract_canonical_planes(rd, *e, form, r, c, src, &err)) {
        err = "plain loop: .rad " + name + ": " + err;
        return nullptr;
    }
    if (rows_override >= 0) r = rows_override;
    const size_t cb = iqr::repacked_codes_bytes(form, r, c);
    const size_t sb = iqr::repacked_scale_bytes(form, r, c);
    const size_t s2b = (form.scale == iqr::ScaleKind::RowF32 && src.col_factor == nullptr)
                           ? 0u : iqr::repacked_scale2_bytes(form, r, c);
    const size_t ab = iqr::repacked_aux_bytes(form, r, c);
    std::vector<uint8_t> hc(cb), hs(sb), hs2(s2b), ha(ab);
    if (!iqr::repack_weight(form, r, c, src, hc.data(), cb, hs.data(), sb, s2b ? hs2.data() : nullptr, s2b,
                            ab ? ha.data() : nullptr, ab, &err)) {
        err = "plain loop: .rad repack " + name + ": " + err;
        return nullptr;
    }
    rd.drop_cache(e->offset, e->bytes);
    auto put = [&](const uint8_t* p, size_t n) -> void* {
        if (n == 0) return nullptr;
        void* d = L.dalloc<uint8_t>(n);
        if (d == nullptr || !strata::gpu::copy(d, p, n)) return nullptr;
        return d;
    };
    auto dev = std::make_unique<iqr::WeightDev>();
    dev->form = form;
    dev->rows = r;
    dev->cols = c;
    dev->codes = static_cast<const uint8_t*>(put(hc.data(), cb));
    dev->scale = put(hs.data(), sb);
    if (s2b) dev->scale2 = put(hs2.data(), s2b);
    if (ab) {
        void* da = put(ha.data(), ab);
        if (da == nullptr) { err = "plain loop: no VRAM for .rad aux of " + name; return nullptr; }
        if (form.kind == iqr::Kind::Zero) dev->zeros = static_cast<const uint8_t*>(da);
        else dev->lut = static_cast<const int8_t*>(da);
    }
    if (dev->codes == nullptr || dev->scale == nullptr || (s2b && dev->scale2 == nullptr)) {
        err = "plain loop: no VRAM for .rad matrix " + name;
        return nullptr;
    }
    const iqr::WeightDev* out = dev.get();
    L.rad_wdevs.push_back(std::move(dev));
    return out;
}

// Place a .rad looped MoE's trunk into the .strata layouts the loop forward runs (L.strunk / L.slayers), the IQR
// matrices tagged kRadFmtIqr, and build the pre-oriented ShortConv / relative-position / message-query / clip tables.
static bool load_rad_trunk(rad::RadReader& rd, PlainModel::LoopState& L, const ModelSpec& spec,
                           std::vector<float>& msg_q_host, std::vector<float>& sconv_host,
                           std::vector<float>& rel_pad_host, std::string& err) {
    const int D = L.D, NH = L.NH, NKV = L.NKV, HD = L.HD, FF = L.FF;
    const int kv_dim = NKV * HD;

    auto iqr_meta = [&](const std::string& rad_name, const std::string& strata_name, int rows_override = -1) -> bool {
        const iqr::WeightDev* w = rad_upload_iqr(rd, rad_name, L, err, rows_override);
        if (w == nullptr) return false;
        art::StrataTensorMeta m;
        m.name = strata_name;
        m.fmt = kRadFmtIqr;
        m.shape = {w->rows, w->cols};
        m.dev_ptr = reinterpret_cast<const uint8_t*>(w);
        L.strunk[strata_name] = std::move(m);
        return true;
    };
    // A bf16 / f32 matrix kept in its stored form (router, sink, dynamic conv projections, controller down).
    auto plain_meta = [&](const std::string& rad_name, const std::string& strata_name) -> bool {
        const rad::RadFileEntry* e = rd.find(rad_name);
        if (e == nullptr) { err = "plain loop: .rad missing matrix " + rad_name; return false; }
        const rad::RadEncoding& enc = rd.encoding(*e);
        if (!rad::rad_enc_is(enc, "plain")) { err = "plain loop: " + rad_name + " is not plain"; return false; }
        const uint32_t dt = enc.plane[0].dtype;
        if (dt != rad::kRadBf16 && dt != rad::kRadF32) {
            err = "plain loop: " + rad_name + " has unsupported dtype";
            return false;
        }
        int64_t rows = 0, cols = 0;
        rad::rad_enc_view(e->rank, e->shape, rows, cols);
        const size_t bytes = (size_t) rd.plane(*e, 0).bytes;
        uint8_t* d = L.dalloc<uint8_t>(bytes);
        if (d == nullptr || !strata::gpu::copy(d, rd.plane_data(*e, 0), bytes)) {
            err = "plain loop: no VRAM for " + rad_name;
            return false;
        }
        rd.drop_cache(e->offset, e->bytes);
        art::StrataTensorMeta m;
        m.name = strata_name;
        m.fmt = dt == rad::kRadBf16 ? k::kStrataFmtBf16 : k::kStrataFmtF32;
        m.shape = {rows, cols};
        m.bytes = bytes;
        m.dev_ptr = d;
        L.strunk[strata_name] = std::move(m);
        return true;
    };
    // A vector decoded to FP32 on the device (norms, biases, residual queries): st_ptr reads it as float*.
    auto f32_vec = [&](const std::string& rad_name, const std::string& strata_name, size_t n) -> const float* {
        const rad::RadFileEntry* e = rd.find(rad_name);
        if (e == nullptr) { err = "plain loop: .rad missing vector " + rad_name; return nullptr; }
        const rad::RadEncPlane* ep = nullptr;
        const uint8_t* p = rd.find_plane(*e, "codes", nullptr, &ep);
        if (p == nullptr || ep == nullptr) { err = "plain loop: " + rad_name + " has no codes"; return nullptr; }
        std::vector<float> h(n);
        if (ep->dtype == rad::kRadF32) {
            std::memcpy(h.data(), p, n * 4);
        } else if (ep->dtype == rad::kRadBf16) {
            const auto* b = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < n; ++i) { const uint32_t u = (uint32_t) b[i] << 16; std::memcpy(&h[i], &u, 4); }
        } else {
            err = "plain loop: " + rad_name + " has unsupported vector dtype";
            return nullptr;
        }
        float* d = L.dalloc<float>(n);
        if (d == nullptr || !strata::gpu::copy(d, h.data(), n * 4)) {
            err = "plain loop: no VRAM for " + rad_name;
            return nullptr;
        }
        rd.drop_cache(e->offset, e->bytes);
        art::StrataTensorMeta m;
        m.name = strata_name;
        m.fmt = k::kStrataFmtF32;
        m.shape = {(int64_t) n};
        m.dev_ptr = reinterpret_cast<const uint8_t*>(d);
        L.strunk[strata_name] = std::move(m);
        return d;
    };
    auto fptr = [&](const std::string& strata_name) -> const float* {
        return reinterpret_cast<const float*>(L.strunk.at(strata_name).dev_ptr);
    };

    // Embedding (full padded table, gathered by iqr::embed_lookup) and head (unpadded rows, iqr::logits_i8).
    const iqr::WeightDev* emb = rad_upload_iqr(rd, "token_embd.weight", L, err);
    if (emb == nullptr) return false;
    L.rad_embed = *emb;
    if (!iqr_meta("output.weight", "model.llm.unembed.weight", L.V_un)) return false;
    {
        art::StrataTensorMeta m;
        m.name = "model.llm.embed.weight";
        m.fmt = kRadFmtIqr;
        m.shape = {emb->rows, emb->cols};
        m.dev_ptr = reinterpret_cast<const uint8_t*>(emb);
        L.strunk["model.llm.embed.weight"] = std::move(m);
    }
    if (!f32_vec("embed_norm.weight", "model.llm.embed_norm.weight", (size_t) D) ||
        !f32_vec("output_norm.weight", "model.llm.norm.weight", (size_t) D) ||
        !f32_vec("output_query", "model.llm.attn_res.output_query", (size_t) D))
        return false;

    L.strata_q_clip.resize((size_t) L.n_phys, nullptr);
    L.strata_r_clip.resize((size_t) L.n_phys, nullptr);
    L.slayers.resize((size_t) L.n_phys);
    for (int il = 0; il < L.n_phys; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const std::string p = "model.llm.layers." + std::to_string(il);
        auto& sl = L.slayers[(size_t) il];
        const bool is_swa = spec.layer_swa(il);

        if (!iqr_meta(b + "wq", p + ".attn.wq_du.weight") ||
            !iqr_meta(b + "wk", p + ".attn.wk_dv.weight") ||
            !iqr_meta(b + "wv", p + ".attn.wv_dv.weight") ||
            !iqr_meta(b + "wr", p + ".attn.wr_du.weight") ||
            !iqr_meta(b + "gate", p + ".attn.gate_attn.weight") ||
            !iqr_meta(b + "wo", p + ".attn.wo_ud.weight") ||
            !plain_meta(b + "sink", p + ".attn.attn_sink_proj.weight") ||
            !plain_meta(b + "router", p + ".mlp.gate.weight"))
            return false;
        sl.wq = &L.strunk.at(p + ".attn.wq_du.weight");
        sl.wk = &L.strunk.at(p + ".attn.wk_dv.weight");
        sl.wv = &L.strunk.at(p + ".attn.wv_dv.weight");
        sl.wr = &L.strunk.at(p + ".attn.wr_du.weight");
        sl.wsink = &L.strunk.at(p + ".attn.attn_sink_proj.weight");
        sl.wgate_attn = &L.strunk.at(p + ".attn.gate_attn.weight");
        sl.wo = &L.strunk.at(p + ".attn.wo_ud.weight");
        sl.wrouter = &L.strunk.at(p + ".mlp.gate.weight");
        if (!f32_vec(b + "router_bias", p + ".mlp.gate.bias", (size_t) L.E) ||
            !f32_vec(b + "mlp_norm", p + ".mlp_norm.weight", (size_t) D) ||
            !f32_vec(b + "mlpq", "model.llm.attn_res.mlp_queries." + std::to_string(il), (size_t) D))
            return false;
        sl.router_bias = fptr(p + ".mlp.gate.bias");
        sl.mlp_norm = fptr(p + ".mlp_norm.weight");
        sl.mlp_res_q = fptr("model.llm.attn_res.mlp_queries." + std::to_string(il));

        // Attention-residual queries of the previous layer (SWA: 1, full: 3), concatenated as the loop reads them.
        if (il > 0) {
            const int nq = is_swa ? 1 : 3;
            const std::string an = "model.llm.attn_res.attn_queries." + std::to_string(il - 1);
            std::vector<float> aq((size_t) nq * (size_t) D);
            for (int j = 0; j < nq; ++j) {
                const rad::RadFileEntry* e = rd.find(b + "mixq" + std::to_string(j));
                if (e == nullptr) { err = "plain loop: .rad missing " + b + "mixq" + std::to_string(j); return false; }
                const rad::RadEncPlane* ep = nullptr;
                const uint8_t* mp = rd.find_plane(*e, "codes", nullptr, &ep);
                if (mp == nullptr || ep == nullptr || ep->dtype != rad::kRadF32) {
                    err = "plain loop: " + b + "mixq" + std::to_string(j) + " is not f32";
                    return false;
                }
                std::memcpy(aq.data() + (size_t) j * (size_t) D, mp, (size_t) D * 4);
                rd.drop_cache(e->offset, e->bytes);
            }
            float* d = L.dalloc<float>(aq.size());
            if (d == nullptr || !strata::gpu::copy(d, aq.data(), aq.size() * 4)) {
                err = "plain loop: no VRAM for attn residual queries";
                return false;
            }
            art::StrataTensorMeta m;
            m.name = an;
            m.fmt = k::kStrataFmtF32;
            m.shape = {(int64_t) aq.size()};
            m.dev_ptr = reinterpret_cast<const uint8_t*>(d);
            L.strunk[an] = std::move(m);
            sl.attn_res_q = d;
        }

        if (is_swa) {
            if (!f32_vec(b + "attn_norm", p + ".attn_norm.weight", (size_t) D)) return false;
            sl.attn_norm = fptr(p + ".attn_norm.weight");
        } else {
            if (!f32_vec(b + "norm0", p + ".q_input_norm.weight", (size_t) D) ||
                !f32_vec(b + "norm1", p + ".k_input_norm.weight", (size_t) D) ||
                !f32_vec(b + "norm2", p + ".v_input_norm.weight", (size_t) D) ||
                !plain_meta(b + "dk", p + ".attn.k_sconv.weight_proj") ||
                !plain_meta(b + "dv", p + ".attn.v_sconv.weight_proj"))
                return false;
            sl.q_norm = fptr(p + ".q_input_norm.weight");
            sl.k_norm = fptr(p + ".k_input_norm.weight");
            sl.v_norm = fptr(p + ".v_input_norm.weight");
            sl.wk_dyn = &L.strunk.at(p + ".attn.k_sconv.weight_proj");
            sl.wv_dyn = &L.strunk.at(p + ".attn.v_sconv.weight_proj");
        }

        // ShortConv taps: radiance stores them channel-major [C, k] (as the radiance-style GGUF), copied straight in.
        float* sc = sconv_host.data() + (size_t) il * L.sconv_layer_floats;
        auto conv = [&](const std::string& rad_name, size_t off, int C, bool rev) -> bool {
            const rad::RadFileEntry* e = rd.find(rad_name);
            if (e == nullptr) { err = "plain loop: .rad missing conv " + rad_name; return false; }
            const rad::RadEncPlane* ep = nullptr;
            const uint8_t* cp = rd.find_plane(*e, "codes", nullptr, &ep);
            if (cp == nullptr || ep == nullptr || ep->dtype != rad::kRadBf16) {
                err = "plain loop: " + rad_name + " is not bf16";
                return false;
            }
            const auto* bh = reinterpret_cast<const uint16_t*>(cp);
            const int k = L.sconv_k;
            for (int c = 0; c < C; ++c)
                for (int t = 0; t < k; ++t) {
                    const uint32_t u = (uint32_t) bh[(size_t) c * k + (rev ? k - 1 - t : t)] << 16;
                    std::memcpy(&sc[off + (size_t) c * k + t], &u, 4);
                }
            rd.drop_cache(e->offset, e->bytes);
            return true;
        };
        if (!conv(b + "aconv", L.sconv_attn_off, D, false) || !conv(b + "mconv", L.sconv_mlp_off, D, false) ||
            !conv(b + "kconv", L.sconv_k_off, kv_dim, false) || !conv(b + "vconv", L.sconv_v_off, kv_dim, false))
            return false;

        // Relative-position logits projection [d_rel, rel_extent], padded to rel_extent + 1.
        {
            const rad::RadFileEntry* e = rd.find(b + "rel");
            if (e == nullptr) { err = "plain loop: .rad missing " + b + "rel"; return false; }
            const rad::RadEncPlane* ep = nullptr;
            const uint8_t* rp = rd.find_plane(*e, "codes", nullptr, &ep);
            if (rp == nullptr || ep == nullptr || ep->dtype != rad::kRadBf16) {
                err = "plain loop: " + b + "rel is not bf16";
                return false;
            }
            const auto* bh = reinterpret_cast<const uint16_t*>(rp);
            float* dst = rel_pad_host.data() + (size_t) il * (size_t) L.d_rel * (size_t) (L.rel_extent + 1);
            for (size_t i = 0; i < (size_t) L.d_rel * (size_t) L.rel_extent; ++i) {
                const uint32_t u = (uint32_t) bh[i] << 16;
                const size_t j = i + i / (size_t) L.rel_extent;
                std::memcpy(&dst[j], &u, 4);
            }
            rd.drop_cache(e->offset, e->bytes);
        }

        // Per-head Q / relative clip scales (already [NH, HD] / [NH, d_rel]).
        auto clip = [&](const std::string& rad_name, int per_head, const float*& out) -> bool {
            const rad::RadFileEntry* e = rd.find(rad_name);
            if (e == nullptr) { err = "plain loop: .rad missing " + rad_name; return false; }
            const rad::RadEncPlane* ep = nullptr;
            const uint8_t* cp = rd.find_plane(*e, "codes", nullptr, &ep);
            if (cp == nullptr || ep == nullptr || ep->dtype != rad::kRadBf16) {
                err = "plain loop: " + rad_name + " is not bf16";
                return false;
            }
            const size_t n = (size_t) NH * (size_t) per_head;
            std::vector<float> h(n);
            const auto* bh = reinterpret_cast<const uint16_t*>(cp);
            for (size_t i = 0; i < n; ++i) { const uint32_t u = (uint32_t) bh[i] << 16; std::memcpy(&h[i], &u, 4); }
            float* d = L.dalloc<float>(n);
            if (d == nullptr || !strata::gpu::copy(d, h.data(), n * 4)) {
                err = "plain loop: no VRAM for clip scales";
                return false;
            }
            rd.drop_cache(e->offset, e->bytes);
            out = d;
            return true;
        };
        if (!clip(b + "qscale", HD, L.strata_q_clip[(size_t) il]) ||
            !clip(b + "rscale", L.d_rel, L.strata_r_clip[(size_t) il]))
            return false;

        // Loop controllers and cross-pass message queries of the core layers.
        if (L.num_passes > 1 && il >= L.core_start && il < L.core_end) {
            static const char* cnames[4] = {"attn", "k", "v", "mlp"};
            for (int mi = 0; mi < 4; ++mi) {
                const std::string cb = b + "c" + std::to_string(mi) + ".";
                const std::string cp = p + ".controllers." + cnames[mi] + ".";
                if (!plain_meta(cb + "down", cp + "down_weight") ||
                    !f32_vec(cb + "gain", cp + "gain_weight", (size_t) D * (size_t) L.gate_rank) ||
                    !f32_vec(cb + "forget", cp + "forget_weight", (size_t) D * (size_t) L.gate_rank))
                    return false;
                sl.ctrl_down[mi] = &L.strunk.at(cp + "down_weight");
                sl.ctrl_gain[mi] = fptr(cp + "gain_weight");
                sl.ctrl_forget[mi] = fptr(cp + "forget_weight");
            }
            const int ci = il - L.core_start;
            for (int j = 0; j < 4; ++j) {
                const rad::RadFileEntry* e = rd.find(b + "msgq" + std::to_string(j));
                if (e == nullptr) { err = "plain loop: .rad missing " + b + "msgq" + std::to_string(j); return false; }
                const rad::RadEncPlane* ep = nullptr;
                const uint8_t* mp = rd.find_plane(*e, "codes", nullptr, &ep);
                if (mp == nullptr || ep == nullptr || ep->dtype != rad::kRadF32) {
                    err = "plain loop: " + b + "msgq" + std::to_string(j) + " is not f32";
                    return false;
                }
                std::memcpy(msg_q_host.data() + ((size_t) ci * 4u + (size_t) j) * (size_t) D, mp, (size_t) D * 4);
                rd.drop_cache(e->offset, e->bytes);
            }
        }
    }
    L.s_embed = &L.strunk.at("model.llm.embed.weight");
    L.s_unembed = &L.strunk.at("model.llm.unembed.weight");
    L.s_embed_norm = fptr("model.llm.embed_norm.weight");
    L.s_output_res_q = fptr("model.llm.attn_res.output_query");
    L.s_final_norm = fptr("model.llm.norm.weight");
    const int max_k = std::max<int>({D, NH * HD, 2 * D, FF});
    L.rad_lin_xq = L.dalloc<int8_t>((size_t) L.max_batch * (size_t) max_k);
    L.rad_lin_xs = L.dalloc<float>((size_t) L.max_batch * (size_t) ((max_k + 127) / 128));
    if (L.rad_lin_xq == nullptr || L.rad_lin_xs == nullptr) {
        err = "plain loop: no VRAM for .rad trunk activation quantization";
        return false;
    }
    return true;
}

void PlainModel::loop_free(LoopState* p) { delete p; }

bool PlainModel::load_loop(std::string& err) {
    loop_.reset(new LoopState());
    LoopState& L = *loop_;
    L.sampler = sampler_;
    L.is_strata = art::is_strata_file(opt_.gguf);
    // A .rad v2 looped MoE (open_rad already ran in load()) places its trunk in the same .strata layouts.
    L.is_rad = (rad_ != nullptr);
    if (L.is_rad) L.is_strata = true;
    // A .yskn v2 text model runs the container path too: its tensors are placed in the .strata layouts at the load.
    std::unique_ptr<art::YsknFile> yf;
    if (!L.is_strata && art::is_yskn_text_file(opt_.gguf)) {
        // as PlainModel::load does for a GGUF: on Level Zero the model file leaves the file cache before the device
        // allocations, which the cached pages would otherwise refuse
        if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero)
            strata::platform::drop_file_cache(opt_.gguf);
        try {
            yf = std::make_unique<art::YsknFile>(opt_.gguf);
        } catch (const std::exception& e) {
            err = std::string("plain loop: ") + e.what();
            return false;
        }
        L.is_strata = true;
        L.is_yskn = true;
    }
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain loop: stream create failed"; return false; }

    art::StrataFileReader srd;
    if (L.is_rad) {
        if (!rad_loop_spec(*rad_, spec_, err)) return false;
        L.sman.spec = spec_;
        L.build_label = "rad-" + std::string(rad_->arch_id());
        if (opt_.draft != "off" && rad_->find("dflash.fc.weight") != nullptr) {
            std::fprintf(stderr, "xestrata (inkling2_loop): embedded DFlash 2 is not supported; using ordinary decode\n");
        }
        if (const rad::RadVocabSection& v = rad_->vocab(); v) {
            if (v.hdr->eos >= 0) L.eos_id = v.hdr->eos;
            if (v.hdr->eot >= 0) L.eot_id = v.hdr->eot;
        }
        int64_t eos = 0;
        if (rad_loop_i64(*rad_, {"eos_token_id", "generation.eos_token_id"}, eos) && eos >= 0) L.eos_id = (int32_t) eos;
        if (const char* it = rad_->get_s("processor.image_token", nullptr); it != nullptr) {
            if (const char* d = std::strstr(it, "unused_"); d != nullptr) L.image_pad_id = (int32_t) std::strtol(d + 7, nullptr, 10);
        }
    } else if (L.is_yskn) {
        const auto& md = yf->v2_model();
        if (!md.has_text_config || !yskn_spec(md.text_config, spec_, err)) {
            if (err.empty()) err = "plain loop: " + opt_.gguf + " has no text_config";
            return false;
        }
        L.sman.spec = spec_;
        L.build_label = "yskn-" + (md.scheme_name.empty() ? std::string("v2") : md.scheme_name);
        yskn_sibling_ids(opt_.gguf, L.eos_id);
    } else if (L.is_strata) {
        if (!srd.open(opt_.gguf, err)) return false;
        if (!art::parse_strata_manifest(srd.manifest_json(), L.sman, err)) return false;
        spec_ = L.sman.spec;
        L.build_label = L.sman.build.empty() ? "pack" : L.sman.build;
        L.eos_id = L.sman.eos_token_id;
        L.eot_id = L.sman.eot_token_id;
        L.image_pad_id = L.sman.image_token_id;
    } else {
        if (const auto* eos = model_->meta().get("tokenizer.ggml.eos_token_id"); eos && eos->is_num())
            L.eos_id = (int32_t) eos->u;
        const bool rw = model_->find("blk.0.ffn_gate_up_exps.weight") != nullptr;
        const TensorInfo* ex0 = model_->find(rw ? "blk.0.ffn_gate_up_exps.weight" : "blk.0.ffn_gate_exps.weight");
        L.build_label = std::string("GGUF-") + (ex0 ? ex0->type_name() : "CUSTOM");
    }

    if (!spec_.build_visit_schedule(L.sched, err)) return false;
    L.n_phys = L.sched.n_phys_layers;
    L.n_visits = L.sched.n_visits();
    L.D = (int) spec_.n_embd;
    L.FF = (int) spec_.n_ff_exp;
    L.NH = (int) spec_.n_head;
    L.NKV = (int) (spec_.n_head_kv.empty() ? 8 : spec_.n_head_kv[0]);
    L.HD = (int) spec_.key_length;
    L.d_rel = (int) spec_.relative_length;
    L.rel_extent = (int) spec_.relative_extent;
    L.swa_win = (int) spec_.swa_window;
    L.sconv_k = (int) spec_.sconv_l_cache;
    L.block_size = (int) spec_.attn_res_block;
    L.core_start = (int) spec_.loop_start;
    L.core_end = (int) spec_.loop_end;
    L.num_passes = (int) spec_.loop_count;
    L.gate_rank = (int) spec_.loop_gate_rank;
    L.E = (int) spec_.n_expert;
    L.K = (int) spec_.n_expert_used;
    if (opt_.moe_top_k > L.K || opt_.moe_top_k_prefill > L.K || opt_.moe_top_k_core > L.K) {
        err = "plain loop: --moe-top-k* (" + std::to_string(opt_.moe_top_k) + "/" +
              std::to_string(opt_.moe_top_k_prefill) + "/" + std::to_string(opt_.moe_top_k_core) +
              ") exceeds the model's n_expert_used (" + std::to_string(L.K) + ")";
        return false;
    }
    if (opt_.moe_ced_native_k > L.E) {
        err = "plain loop: --moe-ced-native-k (" + std::to_string(opt_.moe_ced_native_k) +
              ") exceeds n_expert (" + std::to_string(L.E) + ")";
        return false;
    }
    L.ced_theta = opt_.moe_ced_theta;
    L.ced_native_k = opt_.moe_ced_native_k > 0 ? opt_.moe_ced_native_k : (L.ced_theta > 0.0f ? L.K : 0);
    L.K_dec = opt_.moe_top_k > 0 ? opt_.moe_top_k : L.K;
    L.K_pf = opt_.moe_top_k_prefill > 0 ? opt_.moe_top_k_prefill : L.K_dec;
    L.K_core = opt_.moe_top_k_core > 0 ? opt_.moe_top_k_core : L.K_pf;
    if (L.ced_theta > 0.0f && L.ced_theta < 0.99f) {
        const int k_sel = std::max(L.ced_native_k, L.K_dec);
        const int cap_k = std::clamp((int) std::ceil(1.0 / (double) L.ced_theta - 1e-9) - 1, 1, std::max(1, k_sel));
        L.K_dec = std::min(L.K_dec, cap_k);
    }
    if (L.K_dec != L.K || L.K_pf != L.K || L.K_core != L.K || L.ced_native_k > 0 || L.ced_theta > 0.0f) {
        std::fprintf(stderr,
                     "xestrata (inkling2_loop): MoE top-k = decode %d, prefill %d, prefill-core %d (model %d; "
                     "CED native_k=%d, theta=%.3f)\n",
                     L.K_dec, L.K_pf, L.K_core, L.K, L.ced_native_k, (double) L.ced_theta);
    }
    L.V_pad = (int) spec_.vocab_padded;
    L.V_un = (int) spec_.vocab_unpadded;
    L.eps = (float) spec_.rms_eps;
    n_vocab_ = L.V_un;
    nkv_ = L.NKV;
    if (L.sconv_k != 4) {
        err = "plain loop: shortconv kernel size " + std::to_string(L.sconv_k) + " (expected 4)";
        return false;
    }

    L.batch_slots = std::clamp(opt_.batch_slots, 0, kMaxLoopSlots);
    L.total_slots = 1 + L.batch_slots;
    if (opt_.max_cells <= 0) {
        const int64_t cap = std::clamp<int64_t>(spec_.context_length > 0 ? spec_.context_length : 32768, 4096, 131072);
        int64_t picked = std::min<int64_t>(cap, 32768);
        size_t vf = 0, vt = 0;
        if (strata::gpu::mem_info(&vf, &vt) && vf > 0) {
            int n_glob = 0;
            for (int v = 0; v < L.n_visits; ++v) {
                if (!spec_.layer_swa(L.sched.visits[(size_t) v].phys_layer)) ++n_glob;
            }
            std::error_code ec;
            const uint64_t model_b = std::filesystem::file_size(opt_.gguf, ec);
            const uint64_t fixed_b = (!ec ? std::min<uint64_t>(model_b, vf / 2) : 0ull) +
                                     std::max<uint64_t>(2ull << 30, vt / 6);
            const uint64_t room = vf > fixed_b ? (vf - fixed_b) : 0ull;
            const uint64_t per_cell =
                (uint64_t) std::max(1, n_glob) * (uint64_t) L.total_slots * (uint64_t) (L.NKV * L.HD) * 4ull;
            if (per_cell > 0 && room >= 4096ull * per_cell) {
                picked = std::clamp<int64_t>((int64_t) (room / per_cell / 1024 * 1024), 4096, cap);
            } else {
                picked = 4096;
            }
        }
        opt_.max_cells = picked;
    }
    L.max_ctx = (int) std::max<int64_t>(256, opt_.max_cells);
    opt_.max_cells = L.max_ctx;
    int64_t want_chunk = 512;
    if (opt_.prompt_chunk_given) {
        want_chunk = opt_.prompt_chunk > 0 ? opt_.prompt_chunk : 512;
    } else if (L.total_slots == 1) {
        size_t vf = 0, vt = 0;
        if (strata::gpu::mem_info(&vf, &vt)) {
            int n_glob = 0;
            for (int v = 0; v < L.n_visits; ++v) {
                if (!spec_.layer_swa(L.sched.visits[(size_t) v].phys_layer)) ++n_glob;
            }
            const uint64_t kv_glob =
                (uint64_t) n_glob * (uint64_t) L.max_ctx * (uint64_t) (L.NKV * L.HD) * 4ull;
            const uint64_t avail = vf > kv_glob ? (vf - kv_glob) : 0ull;
            std::error_code ec;
            const uint64_t model_b = std::filesystem::file_size(opt_.gguf, ec);
            const uint64_t headroom = (!ec && avail > model_b) ? (avail - model_b) : 0ull;
            if (headroom >= (5ull << 30)) want_chunk = 4096;
            else if (headroom >= (3ull << 30) || avail >= (14ull << 30)) want_chunk = 2048;
            else if (headroom >= (1536ull << 20) || avail >= (9ull << 30)) want_chunk = 1024;
        }
    }
    L.max_batch = (int) std::clamp<int64_t>(want_chunk, 64, 4096);
    opt_.prompt_chunk = L.max_batch;
    L.ring_cap = std::max(8, opt_.max_t);
    L.logit_cap = std::min(L.max_batch, 64);

    const int q_dim = L.NH * L.HD;
    const int kv_dim = L.NKV * L.HD;
    const int core_len = L.core_end - L.core_start;
    L.sconv_k_off = 0;
    L.sconv_v_off = (size_t) kv_dim * (size_t) L.sconv_k;
    L.sconv_attn_off = 2u * (size_t) kv_dim * (size_t) L.sconv_k;
    L.sconv_mlp_off = (2u * (size_t) kv_dim + (size_t) L.D) * (size_t) L.sconv_k;
    L.sconv_layer_floats = (2u * (size_t) kv_dim + 2u * (size_t) L.D) * (size_t) L.sconv_k;

    // Shared GEMM scratch (C1): sized dynamically via W0-3 PrefillVramBudget instead of a fixed 64 MiB cap.
    const int64_t max_dense_elems = std::max<int64_t>({(int64_t) q_dim * L.D, (int64_t) L.D * q_dim,
                                                       (int64_t) 2 * L.FF * L.D, (int64_t) L.D * L.FF,
                                                       (int64_t) 4096 * L.D});
    const int64_t max_dense_k = std::max<int64_t>({(int64_t) L.D, (int64_t) q_dim, (int64_t) L.FF});
    const int64_t min_strip_elems = std::min<int64_t>(max_dense_elems, 16LL * std::max<int64_t>(max_dense_k, 1));
    {
        size_t vf = 0, vt = 0;
        if (strata::gpu::mem_info(&vf, &vt)) {
            const uint64_t reserve = core::vram_room(vt, 1, kTierRoomLeast);
            const uint64_t pool = vf > reserve ? (vf - reserve) : 0;
            const bool is_uma = integrated_gpu(Runtime::get().device());
            const bool tight = detect_vram_tier_profile(vt, vf, 0).tight;
            PrefillVramBudget::for_device(dev_).configure(pool, reserve, tight, is_uma);
        }
    }
    const uint64_t planned_b = PrefillVramBudget::for_device(dev_).plan_gemm_scratch_bytes(
        static_cast<uint64_t>(max_dense_elems) * 2, static_cast<uint64_t>(min_strip_elems) * 2);
    L.gemm_scratch_elems = std::min<int64_t>(
        max_dense_elems, std::max<int64_t>(static_cast<int64_t>(planned_b / 2), min_strip_elems));
    L.gemm_scratch = L.dalloc<uint16_t>((size_t) L.gemm_scratch_elems);
    if (!L.gemm_scratch && L.gemm_scratch_elems > min_strip_elems) {
        L.gemm_scratch_elems = min_strip_elems;
        L.gemm_scratch = L.dalloc<uint16_t>((size_t) L.gemm_scratch_elems);
    }
    const int64_t max_x_in = std::max<int64_t>({L.D, q_dim, (int64_t) 2 * L.D, L.FF});
    L.x16_dev = L.dalloc<uint16_t>((size_t) L.max_batch * (size_t) max_x_in);
    if (!L.gemm_scratch || !L.x16_dev) { err = "plain loop: no VRAM for GEMM scratch"; return false; }
    PrefillVramBudget::for_device(dev_).reserve_external(
        BudgetSlot::GemmScratch, static_cast<uint64_t>(L.gemm_scratch_elems) * 2);
    L.gemm.init_external(cs_, L.gemm_scratch, L.gemm_scratch_elems);

    // ---- 1. Load dense trunk weights ----
    std::vector<float> msg_q_host((size_t) std::max(1, core_len) * 4u * (size_t) L.D, 0.0f);
    std::vector<float> sconv_host((size_t) L.n_phys * L.sconv_layer_floats, 0.0f);
    std::vector<float> rel_pad_host((size_t) L.n_phys * (size_t) L.d_rel * (size_t) (L.rel_extent + 1), 0.0f);

    if (L.is_rad) {
        if (!load_rad_trunk(*rad_, L, spec_, msg_q_host, sconv_host, rel_pad_host, err)) return false;
        // Pre-compile oneDNN group-scaled INT8 matmul kernels on background CPU threads during the MoE expert
        // unpack/upload phase so the first prompt avoids synchronous JIT stalls on Intel GPUs.
        std::set<std::tuple<int, int64_t, int64_t, int64_t>> seen;
        std::vector<k::I8GroupWarmShape> warm_shapes;
        for (const auto& wd : L.rad_wdevs) {
            if (!wd || wd->rows <= 0 || wd->cols <= 0 || (wd->cols % iqr::kBlockK) != 0) continue;
            if (wd->rows == L.V_un || wd->rows == L.rad_embed.rows) continue;
            const int64_t gk = (wd->form.scale == iqr::ScaleKind::U8Group256RowBf16) ? 256 : iqr::kBlockK;
            if (seen.emplace(0, wd->rows, wd->cols, gk).second) {
                warm_shapes.push_back({0, wd->rows, wd->cols, gk, false});
            }
        }
        if (!warm_shapes.empty()) {
            const std::vector<int64_t> ms =
                opt_.prompt_chunk >= 4096 ? std::vector<int64_t>{2048, 8192} : std::vector<int64_t>{2048};
            k::onednn_i8_group_warm_async(warm_shapes, ms, cs_);
        }
    } else if (L.is_strata) {
        // the trunk's tensors: the .strata manifest's, or the .yskn container's (all but the routed experts) in the
        // layouts the .strata path runs, each read into the staging buffer by read_tensor
        std::unordered_map<std::string, const art::YsknV2TensorDesc*> ydesc;
        if (L.is_yskn) {
            uint64_t order = 0;
            for (const art::YsknV2TensorDesc& t : yf->v2_tensors()) {
                if (t.role == "experts") continue;
                art::StrataTensorMeta m;
                if (!yskn_trunk_meta(t, m, err)) return false;
                m.off = order++;   // the slabs' order: the container's
                L.strunk[t.name] = std::move(m);
                ydesc[t.name] = &t;
            }
        } else {
            L.strunk = L.sman.trunk;
        }
        const uint64_t sec1_off = L.is_yskn ? 0 : srd.header().sections[1].file_offset;
        auto read_tensor = [&](const art::StrataTensorMeta& ti, uint8_t* dst) -> bool {
            if (!L.is_yskn) return srd.read_at(sec1_off + ti.off, dst, (size_t) ti.bytes, err);
            try {
                yskn_trunk_bytes(*yf, *ydesc.at(ti.name), ti, dst);
            } catch (const std::exception& e) {
                err = std::string("plain loop: ") + ti.name + ": " + e.what();
                return false;
            }
            return true;
        };
        const size_t kMaxSlab = std::max<size_t>(64u << 20, max_alloc_bytes() * 7u / 8u);
        std::vector<art::StrataTensorMeta*> ordered;
        ordered.reserve(L.strunk.size());
        for (auto& kv : L.strunk) ordered.push_back(&kv.second);
        std::sort(ordered.begin(), ordered.end(),
                  [](const art::StrataTensorMeta* a, const art::StrataTensorMeta* b) { return a->off < b->off; });
        std::unordered_map<std::string, std::vector<uint8_t>> host_tmp;
        size_t idx = 0;
        std::vector<uint8_t> staging;
        while (idx < ordered.size()) {
            size_t slab_sz = 0, start = idx;
            while (idx < ordered.size()) {
                const size_t tb = ((ordered[idx]->bytes + 63u) / 64u) * 64u;
                if (slab_sz > 0 && slab_sz + tb > kMaxSlab) break;
                slab_sz += tb;
                ++idx;
            }
            uint8_t* slab = L.dalloc<uint8_t>(slab_sz);
            if (!slab) { err = "plain loop: no VRAM for .strata trunk slab"; return false; }
            size_t cur = 0;
            for (size_t j = start; j < idx; ++j) {
                auto* ti = ordered[j];
                staging.resize((size_t) ti->bytes);
                if (!read_tensor(*ti, staging.data())) return false;
                if (!strata::gpu::copy(slab + cur, staging.data(), (size_t) ti->bytes)) {
                    err = "plain loop: uploading " + ti->name + " failed";
                    return false;
                }
                ti->dev_ptr = slab + cur;
                if (ti->name.find("sconv") != std::string::npos ||
                    ti->name.find("middle_cycle_cross_pass") != std::string::npos ||
                    ti->name.find("rel_logits_proj") != std::string::npos ||
                    ti->name.find("l2_clip.scale") != std::string::npos) {
                    host_tmp[ti->name] = staging;
                }
                cur += ((ti->bytes + 63u) / 64u) * 64u;
            }
        }
        auto fptr = [&](const std::string& kname) -> const float* {
            return reinterpret_cast<const float*>(host_tmp.at(kname).data());
        };
        if (core_len > 0 && host_tmp.count("model.llm.middle_cycle_cross_pass_queries")) {
            const float* q_cp = fptr("model.llm.middle_cycle_cross_pass_queries");
            const float* kv_cp = fptr("model.llm.middle_cycle_cross_pass_kv_queries");
            for (int i = 0; i < core_len; ++i) {
                float* dst = msg_q_host.data() + (size_t) i * 4u * (size_t) L.D;
                std::memcpy(dst + 0u * (size_t) L.D, q_cp + (size_t) (2 * i) * (size_t) L.D, (size_t) L.D * 4);
                std::memcpy(dst + 1u * (size_t) L.D, kv_cp + (size_t) (2 * i) * (size_t) L.D, (size_t) L.D * 4);
                std::memcpy(dst + 2u * (size_t) L.D, kv_cp + (size_t) (2 * i + 1) * (size_t) L.D, (size_t) L.D * 4);
                std::memcpy(dst + 3u * (size_t) L.D, q_cp + (size_t) (2 * i + 1) * (size_t) L.D, (size_t) L.D * 4);
            }
        }
        L.strata_q_clip.resize((size_t) L.n_phys, nullptr);
        L.strata_r_clip.resize((size_t) L.n_phys, nullptr);
        for (int il = 0; il < L.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            float* dst = sconv_host.data() + (size_t) il * L.sconv_layer_floats;
            std::memcpy(dst + L.sconv_attn_off, fptr(p + ".attn_sconv.weight"), (size_t) L.D * (size_t) L.sconv_k * 4);
            std::memcpy(dst + L.sconv_mlp_off, fptr(p + ".mlp_sconv.weight"), (size_t) L.D * (size_t) L.sconv_k * 4);
            if (spec_.layer_swa(il)) {
                std::memcpy(dst + L.sconv_k_off, fptr(p + ".attn.k_sconv.weight"), (size_t) kv_dim * (size_t) L.sconv_k * 4);
                std::memcpy(dst + L.sconv_v_off, fptr(p + ".attn.v_sconv.weight"), (size_t) kv_dim * (size_t) L.sconv_k * 4);
            } else {
                const float* kw = fptr(p + ".attn.k_sconv.static_w");
                const float* vw = fptr(p + ".attn.v_sconv.static_w");
                for (int c = 0; c < kv_dim; ++c) {
                    for (int t = 0; t < L.sconv_k; ++t) {
                        dst[L.sconv_k_off + (size_t) c * (size_t) L.sconv_k + (size_t) t] = kw[(size_t) (L.sconv_k - 1 - t) * (size_t) kv_dim + (size_t) c];
                        dst[L.sconv_v_off + (size_t) c * (size_t) L.sconv_k + (size_t) t] = vw[(size_t) (L.sconv_k - 1 - t) * (size_t) kv_dim + (size_t) c];
                    }
                }
            }
            const float* rp_src = fptr(p + ".attn.rel_logits_proj.proj");
            float* rp_dst = rel_pad_host.data() + (size_t) il * (size_t) L.d_rel * (size_t) (L.rel_extent + 1);
            for (int r = 0; r < L.d_rel; ++r)
                std::memcpy(rp_dst + (size_t) r * (size_t) (L.rel_extent + 1), rp_src + (size_t) r * (size_t) L.rel_extent,
                            (size_t) L.rel_extent * 4);
            // Ensure q/r clip scales are broadcast to [NH, HD] and [NH, d_rel] for qr_l2_clip_tau.
            auto upload_clip = [&](const std::string& key, int per_head) -> const float* {
                const auto& raw = host_tmp.at(key);
                const size_t n_f = raw.size() / 4;
                if ((int) n_f == L.NH * per_head) return reinterpret_cast<const float*>(L.strunk.at(key).dev_ptr);
                std::vector<float> exp_v((size_t) L.NH * (size_t) per_head);
                const float* src = reinterpret_cast<const float*>(raw.data());
                for (int h = 0; h < L.NH; ++h)
                    std::memcpy(exp_v.data() + (size_t) h * (size_t) per_head, src, (size_t) per_head * 4);
                float* d = L.dalloc<float>(exp_v.size());
                if (!d || !strata::gpu::copy(d, exp_v.data(), exp_v.size() * 4)) return nullptr;
                return d;
            };
            L.strata_q_clip[(size_t) il] = upload_clip(p + ".attn.q_l2_clip.scale", L.HD);
            L.strata_r_clip[(size_t) il] = upload_clip(p + ".attn.rel_l2_clip.scale", L.d_rel);
            if (!L.strata_q_clip[(size_t) il] || !L.strata_r_clip[(size_t) il]) {
                err = "plain loop: no VRAM for clip scales";
                return false;
            }
        }
        // Pre-resolve .strata trunk tensor pointers so decode visits do zero string/hash lookups.
        auto st_meta = [&](const std::string& name) -> const art::StrataTensorMeta* {
            return &L.strunk.at(name);
        };
        auto st_ptr = [&](const std::string& name) -> const float* {
            return reinterpret_cast<const float*>(L.strunk.at(name).dev_ptr);
        };
        L.s_embed = st_meta("model.llm.embed.weight");
        L.s_unembed = st_meta("model.llm.unembed.weight");
        L.s_embed_norm = st_ptr("model.llm.embed_norm.weight");
        L.s_output_res_q = st_ptr("model.llm.attn_res.output_query");
        L.s_final_norm = st_ptr("model.llm.norm.weight");
        L.slayers.resize((size_t) L.n_phys);
        for (int il = 0; il < L.n_phys; ++il) {
            const std::string p = "model.llm.layers." + std::to_string(il);
            auto& sl = L.slayers[(size_t) il];
            const bool is_swa = spec_.layer_swa(il);
            sl.wq = st_meta(p + ".attn.wq_du.weight");
            sl.wk = st_meta(p + ".attn.wk_dv.weight");
            sl.wv = st_meta(p + ".attn.wv_dv.weight");
            sl.wr = st_meta(p + ".attn.wr_du.weight");
            sl.wsink = st_meta(p + ".attn.attn_sink_proj.weight");
            sl.wgate_attn = st_meta(p + ".attn.gate_attn.weight");
            sl.wo = st_meta(p + ".attn.wo_ud.weight");
            sl.wrouter = st_meta(p + ".mlp.gate.weight");
            sl.router_bias = st_ptr(p + ".mlp.gate.bias");
            sl.mlp_norm = st_ptr(p + ".mlp_norm.weight");
            sl.mlp_res_q = st_ptr("model.llm.attn_res.mlp_queries." + std::to_string(il));
            if (il > 0) sl.attn_res_q = st_ptr("model.llm.attn_res.attn_queries." + std::to_string(il - 1));
            if (is_swa) {
                sl.attn_norm = st_ptr(p + ".attn_norm.weight");
            } else {
                sl.q_norm = st_ptr(p + ".q_input_norm.weight");
                sl.k_norm = st_ptr(p + ".k_input_norm.weight");
                sl.v_norm = st_ptr(p + ".v_input_norm.weight");
                sl.wk_dyn = st_meta(p + ".attn.k_sconv.weight_proj");
                sl.wv_dyn = st_meta(p + ".attn.v_sconv.weight_proj");
            }
            if (L.num_passes > 1 && il >= L.core_start && il < L.core_end) {
                static const char* cnames[4] = {"attn", "k", "v", "mlp"};
                for (int mi = 0; mi < 4; ++mi) {
                    const std::string cp = p + ".controllers." + cnames[mi] + ".";
                    sl.ctrl_down[mi] = st_meta(cp + "down_weight");
                    sl.ctrl_gain[mi] = st_ptr(cp + "gain_weight");
                    sl.ctrl_forget[mi] = st_ptr(cp + "forget_weight");
                }
            }
        }
    } else {
        // ---- GGUF dense trunk upload through PlainModel's shared upload/upload_f32 ----
        const GgufModel& m = *model_;
        const bool rw = m.find("blk.0.ffn_gate_up_exps.weight") != nullptr;
        auto nm = [&](const std::string& b, const char* pr_name) -> std::string {
            static const std::unordered_map<std::string, std::string> rw_map = {
                {"attn_r.weight", "attn_rel.weight"},
                {"attn_r_clip.weight", "attn_rel_clip.weight"},
                {"attn_rel_proj.weight", "attn_rel_bias.weight"},
                {"attn_res_score.weight", "attn_res_query.weight"},
                {"ffn_res_score.weight", "ffn_res_query.weight"},
                {"output_res_score.weight", "output_res_query.weight"},
                {"attn_q_in_norm.weight", "attn_q_inp_norm.weight"},
                {"attn_k_in_norm.weight", "attn_k_inp_norm.weight"},
                {"attn_v_in_norm.weight", "attn_v_inp_norm.weight"},
                {"shortconv_k.weight", "attn_k_conv.weight"},
                {"shortconv_v.weight", "attn_v_conv.weight"},
                {"shortconv_attn.weight", "attn_post_conv.weight"},
                {"shortconv_mlp.weight", "ffn_post_conv.weight"},
                {"shortconv_k_dyn.weight", "attn_k_conv_proj.weight"},
                {"shortconv_v_dyn.weight", "attn_v_conv_proj.weight"},
            };
            auto it = rw_map.find(pr_name);
            return b + ((rw && it != rw_map.end()) ? it->second : std::string(pr_name));
        };
        if (!load_embedding(err)) return false;
        n_vocab_ = L.V_un;
        if (!upload(m, "output.weight", L.gguf_head, err) ||
            !upload_f32(m, "token_embd_norm.weight", (uint64_t) L.D, L.embed_norm_w, err) ||
            !upload_f32(m, "output_norm.weight", (uint64_t) L.D, L.final_norm_w, err) ||
            !upload_f32(m, nm("", "output_res_score.weight"), (uint64_t) L.D, L.output_res_q, err))
            return false;

        if (L.num_passes > 1 && core_len > 0) {
            if (m.find("loop_res_query.weight") != nullptr) {
                std::vector<float> q_cp, kv_cp;
                if (!read_gguf_f32(m, "loop_res_query.weight", q_cp, err) ||
                    !read_gguf_f32(m, "loop_kv_res_query.weight", kv_cp, err)) return false;
                for (int i = 0; i < core_len; ++i) {
                    float* dst = msg_q_host.data() + (size_t) i * 4u * (size_t) L.D;
                    std::memcpy(dst + 0u * (size_t) L.D, q_cp.data() + (size_t) (2 * i) * (size_t) L.D, (size_t) L.D * 4);
                    std::memcpy(dst + 1u * (size_t) L.D, kv_cp.data() + (size_t) (2 * i) * (size_t) L.D, (size_t) L.D * 4);
                    std::memcpy(dst + 2u * (size_t) L.D, kv_cp.data() + (size_t) (2 * i + 1) * (size_t) L.D, (size_t) L.D * 4);
                    std::memcpy(dst + 3u * (size_t) L.D, q_cp.data() + (size_t) (2 * i + 1) * (size_t) L.D, (size_t) L.D * 4);
                }
            } else {
                for (int i = 0; i < core_len; ++i) {
                    const std::string n = "blk." + std::to_string(L.core_start + i) + ".loop_msg_query.weight";
                    std::vector<float> v;
                    if (!read_gguf_f32(m, n, v, err)) return false;
                    if ((int) v.size() != 4 * L.D) { err = "plain loop: " + n + " is not [D,4]"; return false; }
                    std::memcpy(msg_q_host.data() + (size_t) i * 4u * (size_t) L.D, v.data(), (size_t) (4 * L.D) * 4);
                }
            }
        }

        auto load_raw_conv = [&](const std::string& gname, int C, bool dynamic, std::vector<float>& out) -> bool {
            if (!read_gguf_f32(m, gname, out, err)) return false;
            if (!rw) {
                const float inv_sc = std::sqrt((float) ((dynamic ? 2 : 1) * L.sconv_k + 1));
                for (int ch = 0; ch < C; ++ch) {
                    for (int j = 0; j < L.sconv_k; ++j) out[(size_t) ch * (size_t) L.sconv_k + (size_t) j] *= inv_sc;
                    out[(size_t) ch * (size_t) L.sconv_k + (size_t) (L.sconv_k - 1)] -= 1.0f;
                }
            }
            return true;
        };

        auto upload_vec = [&](const std::vector<float>& v, const float*& out_ptr) -> bool {
            float* d = L.dalloc<float>(v.size());
            if (!d || !strata::gpu::copy(d, v.data(), v.size() * 4)) {
                err = "plain loop: no VRAM for vector upload";
                return false;
            }
            out_ptr = d;
            return true;
        };

        auto upload_mat_f32 = [&](const std::string& gname, int n_in, int n_out, W& out) -> bool {
            std::vector<float> v;
            if (!read_gguf_f32(m, gname, v, err)) return false;
            if (v.size() != (size_t) n_in * (size_t) n_out) {
                err = "plain loop: " + gname + " has unexpected size";
                return false;
            }
            float* d = L.dalloc<float>(v.size());
            if (!d || !strata::gpu::copy(d, v.data(), v.size() * 4)) {
                err = "plain loop: no VRAM for " + gname;
                return false;
            }
            out = W{d, kF32, n_in, n_out};
            return true;
        };

        L.glayers.resize((size_t) L.n_phys);
        for (int il = 0; il < L.n_phys; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            auto& gl = L.glayers[(size_t) il];
            const bool is_swa = spec_.layer_swa(il);

            if (!upload(m, b + "attn_q.weight", gl.wq, err) ||
                !upload(m, b + "attn_k.weight", gl.wk, err) ||
                !upload(m, b + "attn_v.weight", gl.wv, err) ||
                !upload(m, nm(b, "attn_r.weight"), gl.wr, err) ||
                !upload_mat_f32(b + "attn_sink_proj.weight", L.D, L.NH, gl.wsink) ||
                !upload(m, b + "attn_gate.weight", gl.wgate_attn, err) ||
                !upload(m, b + "attn_output.weight", gl.wo, err) ||
                !upload_mat_f32(b + "ffn_gate_inp.weight", L.D, L.E, gl.wrouter) ||
                !upload_f32(m, b + "exp_probs_b.bias", (uint64_t) L.E, gl.router_bias, err) ||
                !upload_f32(m, b + "ffn_norm.weight", (uint64_t) L.D, gl.mlp_norm, err))
                return false;

            if (is_swa) {
                if (!upload_f32(m, b + "attn_norm.weight", (uint64_t) L.D, gl.attn_norm, err)) return false;
            } else {
                if (!upload_f32(m, nm(b, "attn_q_in_norm.weight"), (uint64_t) L.D, gl.q_norm, err) ||
                    !upload_f32(m, nm(b, "attn_k_in_norm.weight"), (uint64_t) L.D, gl.k_norm, err) ||
                    !upload_f32(m, nm(b, "attn_v_in_norm.weight"), (uint64_t) L.D, gl.v_norm, err))
                    return false;
            }

            {
                std::vector<float> qc, rc;
                if (!read_gguf_f32(m, b + "attn_q_clip.weight", qc, err) ||
                    !read_gguf_f32(m, nm(b, "attn_r_clip.weight"), rc, err)) return false;
                if ((int) qc.size() == L.HD) {
                    std::vector<float> bq((size_t) L.NH * (size_t) L.HD);
                    for (int h = 0; h < L.NH; ++h) std::memcpy(bq.data() + (size_t) h * (size_t) L.HD, qc.data(), (size_t) L.HD * 4);
                    qc = std::move(bq);
                }
                if ((int) rc.size() == L.d_rel) {
                    std::vector<float> br((size_t) L.NH * (size_t) L.d_rel);
                    for (int h = 0; h < L.NH; ++h) std::memcpy(br.data() + (size_t) h * (size_t) L.d_rel, rc.data(), (size_t) L.d_rel * 4);
                    rc = std::move(br);
                }
                if (!upload_vec(qc, gl.q_clip_scale) || !upload_vec(rc, gl.r_clip_scale)) return false;
            }

            {
                std::vector<float> rp;
                if (!read_gguf_f32(m, nm(b, "attn_rel_proj.weight"), rp, err)) return false;
                float* rp_dst = rel_pad_host.data() + (size_t) il * (size_t) L.d_rel * (size_t) (L.rel_extent + 1);
                if (rw) {
                    for (int e = 0; e < L.rel_extent; ++e)
                        for (int r = 0; r < L.d_rel; ++r)
                            rp_dst[(size_t) r * (size_t) (L.rel_extent + 1) + (size_t) e] = rp[(size_t) e * (size_t) L.d_rel + (size_t) r];
                } else {
                    for (int r = 0; r < L.d_rel; ++r)
                        std::memcpy(rp_dst + (size_t) r * (size_t) (L.rel_extent + 1), rp.data() + (size_t) r * (size_t) L.rel_extent,
                                    (size_t) L.rel_extent * 4);
                }
            }

            {
                std::vector<float> ac, mc, kc, vc;
                if (!load_raw_conv(nm(b, "shortconv_attn.weight"), L.D, false, ac) ||
                    !load_raw_conv(nm(b, "shortconv_mlp.weight"), L.D, false, mc) ||
                    !load_raw_conv(nm(b, "shortconv_k.weight"), kv_dim, !is_swa, kc) ||
                    !load_raw_conv(nm(b, "shortconv_v.weight"), kv_dim, !is_swa, vc))
                    return false;
                float* dst = sconv_host.data() + (size_t) il * L.sconv_layer_floats;
                std::memcpy(dst + L.sconv_attn_off, ac.data(), ac.size() * 4);
                std::memcpy(dst + L.sconv_mlp_off, mc.data(), mc.size() * 4);
                std::memcpy(dst + L.sconv_k_off, kc.data(), kc.size() * 4);
                std::memcpy(dst + L.sconv_v_off, vc.data(), vc.size() * 4);
                if (!is_swa) {
                    std::vector<float> kd, vd;
                    if (!read_gguf_f32(m, nm(b, "shortconv_k_dyn.weight"), kd, err) ||
                        !read_gguf_f32(m, nm(b, "shortconv_v_dyn.weight"), vd, err))
                        return false;
                    if (!rw) {
                        for (float& x : kd) x *= 3.0f;
                        for (float& x : vd) x *= 3.0f;
                    }
                    float *dkd = L.dalloc<float>(kd.size()), *dvd = L.dalloc<float>(vd.size());
                    if (!dkd || !dvd || !strata::gpu::copy(dkd, kd.data(), kd.size() * 4) ||
                        !strata::gpu::copy(dvd, vd.data(), vd.size() * 4)) {
                        err = "plain loop: no VRAM for shortconv dynamic projections";
                        return false;
                    }
                    gl.wk_dyn = W{dkd, kF32, L.D, L.NKV * L.sconv_k};
                    gl.wv_dyn = W{dvd, kF32, L.D, L.NKV * L.sconv_k};
                }
            }

            if (il > 0) {
                const int nq = is_swa ? 1 : 3;
                if (!upload_f32(m, nm(b, "attn_res_score.weight"), (uint64_t) nq * (uint64_t) L.D, gl.attn_res_q, err))
                    return false;
            }
            if (!upload_f32(m, nm(b, "ffn_res_score.weight"), (uint64_t) L.D, gl.mlp_res_q, err)) return false;

            if (L.num_passes > 1 && il >= L.core_start && il < L.core_end) {
                static const char* mods_old[4] = {"attn", "k", "v", "mlp"};
                static const char* mods_new[4] = {"q", "k", "v", "ffn"};
                const char** mods = rw ? mods_new : mods_old;
                const std::string sep = m.find(b + "loop_" + mods[0] + "_ctrl_down.weight") ? "_ctrl_" : "_";
                for (int mi = 0; mi < 4; ++mi) {
                    std::string gp = b;
                    gp += "loop_";
                    gp += mods[mi];
                    gp += sep;
                    if (!upload_mat_f32(gp + "down.weight", 2 * L.D, L.gate_rank, gl.ctrl_down[mi]) ||
                        !upload_f32(m, gp + "gain.weight", (uint64_t) L.D * (uint64_t) L.gate_rank, gl.ctrl_gain[mi], err) ||
                        !upload_f32(m, gp + "forget.weight", (uint64_t) L.D * (uint64_t) L.gate_rank, gl.ctrl_forget[mi], err))
                        return false;
                }
            }
        }
        if (!tune_uploaded(err)) return false;
        for (const auto& gl : L.glayers) {
            for (const W* w : {&gl.wq, &gl.wk, &gl.wv, &gl.wr, &gl.wgate_attn, &gl.wo})
                if (w->type == kBF16) k::bf16_gemv_fp32_mmvf_multi_tune(w->n_in, w->n_out, cs_);
        }
    }

    L.msg_queries_dev = L.dalloc<float>(msg_q_host.size());
    L.static_sconv_dev = L.dalloc<float>(sconv_host.size());
    L.rel_proj_pad_dev = L.dalloc<float>(rel_pad_host.size());
    if (!L.msg_queries_dev || !L.static_sconv_dev || !L.rel_proj_pad_dev ||
        !strata::gpu::copy(L.msg_queries_dev, msg_q_host.data(), msg_q_host.size() * 4) ||
        !strata::gpu::copy(L.static_sconv_dev, sconv_host.data(), sconv_host.size() * 4) ||
        !strata::gpu::copy(L.rel_proj_pad_dev, rel_pad_host.data(), rel_pad_host.size() * 4)) {
        err = "plain loop: no VRAM for pre-oriented tables";
        return false;
    }

    // ---- 2. Allocate per-visit KV cache, ShortConv state, activations, QSA, DSpark ----
    L.visit_kv_stride.resize((size_t) L.n_visits);
    L.kv_k.resize((size_t) L.n_visits, nullptr);
    L.kv_v.resize((size_t) L.n_visits, nullptr);
    L.sc_hist_k.resize((size_t) L.n_visits, nullptr);
    L.sc_hist_v.resize((size_t) L.n_visits, nullptr);
    L.sc_hist_attn.resize((size_t) L.n_visits, nullptr);
    L.sc_hist_mlp.resize((size_t) L.n_visits, nullptr);
    L.sc_snap_k.resize((size_t) L.n_visits, nullptr);
    L.sc_snap_v.resize((size_t) L.n_visits, nullptr);
    L.sc_snap_attn.resize((size_t) L.n_visits, nullptr);
    L.sc_snap_mlp.resize((size_t) L.n_visits, nullptr);
    L.sc_ring_k.resize((size_t) L.n_visits, nullptr);
    L.sc_ring_v.resize((size_t) L.n_visits, nullptr);
    L.sc_ring_attn.resize((size_t) L.n_visits, nullptr);
    L.sc_ring_mlp.resize((size_t) L.n_visits, nullptr);

    const size_t sc_kv_elems = (size_t) L.total_slots * (size_t) (L.sconv_k - 1) * (size_t) kv_dim;
    const size_t sc_d_elems = (size_t) L.total_slots * (size_t) (L.sconv_k - 1) * (size_t) L.D;
    const size_t ring_kv_elems = (size_t) L.ring_cap * (size_t) (L.sconv_k - 1) * (size_t) kv_dim;
    const size_t ring_d_elems = (size_t) L.ring_cap * (size_t) (L.sconv_k - 1) * (size_t) L.D;

    // Opt-in 3-tier Elastic Global KV-SSD (OFF by default; XESTRATA_ELASTIC_KV_SSD=1 or XESTRATA_ELASTIC_1M=1):
    // when active, global (non-SWA) visits keep only their Tier-0 VRAM prefix in kv_k/kv_v and spill elastically
    // into lazy Host RAM (Tier 1) and double-buffered 16 KiB-aligned NVMe SSD pages (Tier 2).
    ElasticKvPlan elastic_plan{};
    std::vector<int> elastic_gvs;
    if (elastic_kv_ssd_enabled()) {
        int n_swa = 0;
        for (int v = 0; v < L.n_visits; ++v) {
            const int ip = L.sched.visits[(size_t) v].phys_layer;
            if (spec_.layer_swa(ip)) ++n_swa;
            else elastic_gvs.push_back(v);
        }
        if (!elastic_gvs.empty()) {
            size_t vf = 0, vt = 0;
            int vram_fit_ctx = L.max_ctx;
            if (strata::gpu::mem_info(&vf, &vt)) {
                const uint64_t swa_b =
                    (uint64_t) n_swa * (uint64_t) L.total_slots * (uint64_t) L.swa_win * (uint64_t) kv_dim * 4ull;
                const uint64_t sc_b =
                    (uint64_t) L.n_visits * (uint64_t) (4u * sc_kv_elems + 4u * sc_d_elems + 2u * ring_kv_elems +
                                                        2u * ring_d_elems) * 4ull;
                const uint64_t overhead = swa_b + sc_b + (512ull << 20);
                const uint64_t per_tok_g =
                    (uint64_t) elastic_gvs.size() * (uint64_t) L.total_slots * (uint64_t) kv_dim * 4ull;
                const uint64_t avail_v = vf > overhead ? (vf - overhead) : 0ull;
                vram_fit_ctx = per_tok_g > 0 ? (int) std::min<uint64_t>((uint64_t) L.max_ctx, avail_v / per_tok_g) : 0;
            }
            ElasticKvConfig ecfg{};
            ecfg.n_visits = L.n_visits;
            ecfg.global_visits = elastic_gvs;
            ecfg.max_slots = L.total_slots;
            ecfg.max_ctx = L.max_ctx;
            ecfg.n_head = L.NH;
            ecfg.n_head_kv = L.NKV;
            ecfg.head_dim = L.HD;
            ecfg.vram_fit_ctx = vram_fit_ctx;
            ecfg.kv_offload_mode = 0;
            auto ekv = std::make_unique<ElasticKvSsd>();
            if (!ekv->plan(ecfg, elastic_plan, err)) return false;
            L.elastic_kv = std::move(ekv);
        }
    }

    const int swa_need = L.swa_win + L.max_batch;
    int swa_stride = L.swa_win;
    if (L.max_ctx > L.swa_win) {
        const int aligned = (swa_need + 63) & ~63;
        swa_stride = std::min(aligned, L.max_ctx);
    }
    for (int v = 0; v < L.n_visits; ++v) {
        const int ip = L.sched.visits[(size_t) v].phys_layer;
        const bool is_swa = spec_.layer_swa(ip);
        const bool use_elastic = !is_swa && L.elastic_kv && L.elastic_kv->enabled();
        const int stride = is_swa ? swa_stride : (use_elastic ? elastic_plan.dev_cap : L.max_ctx);
        L.visit_kv_stride[(size_t) v] = stride;
        const size_t kve = (size_t) L.total_slots * (size_t) stride * (size_t) kv_dim;
        if (kve > 0) {
            L.kv_k[(size_t) v] = L.dalloc<uint16_t>(kve);
            L.kv_v[(size_t) v] = L.dalloc<uint16_t>(kve);
        }
        L.sc_hist_k[(size_t) v] = L.dalloc<float>(sc_kv_elems);
        L.sc_hist_v[(size_t) v] = L.dalloc<float>(sc_kv_elems);
        L.sc_hist_attn[(size_t) v] = L.dalloc<float>(sc_d_elems);
        L.sc_hist_mlp[(size_t) v] = L.dalloc<float>(sc_d_elems);
        L.sc_snap_k[(size_t) v] = L.dalloc<float>(sc_kv_elems);
        L.sc_snap_v[(size_t) v] = L.dalloc<float>(sc_kv_elems);
        L.sc_snap_attn[(size_t) v] = L.dalloc<float>(sc_d_elems);
        L.sc_snap_mlp[(size_t) v] = L.dalloc<float>(sc_d_elems);
        L.sc_ring_k[(size_t) v] = L.dalloc<float>(ring_kv_elems);
        L.sc_ring_v[(size_t) v] = L.dalloc<float>(ring_kv_elems);
        L.sc_ring_attn[(size_t) v] = L.dalloc<float>(ring_d_elems);
        L.sc_ring_mlp[(size_t) v] = L.dalloc<float>(ring_d_elems);
        if ((kve > 0 && (!L.kv_k[(size_t) v] || !L.kv_v[(size_t) v])) || !L.sc_hist_k[(size_t) v] ||
            !L.sc_ring_mlp[(size_t) v]) {
            err = "plain loop: no VRAM for KV cache and ShortConv state";
            return false;
        }
    }
    if (L.elastic_kv && L.elastic_kv->enabled()) {
        std::vector<uint16_t*> t0k, t0v;
        t0k.reserve(elastic_gvs.size());
        t0v.reserve(elastic_gvs.size());
        for (int v : elastic_gvs) {
            t0k.push_back(L.kv_k[(size_t) v]);
            t0v.push_back(L.kv_v[(size_t) v]);
        }
        L.elastic_kv->attach_tier0(t0k, t0v);
    }

    const size_t MB = (size_t) L.max_batch;
    const size_t max_blk_slots = (size_t) (L.n_phys / std::max(1, L.block_size) + 2);
    const size_t max_bank_slots = (size_t) (std::max(1, core_len) / std::max(1, L.block_size) + 2);
    const size_t meta_ints = 4u * MB + 3u * (size_t) L.total_slots;
    L.b_meta = L.dalloc<int32_t>(meta_ints);
    L.h_meta = L.halloc<int32_t>(meta_ints);
    L.h_is_img = L.halloc<uint8_t>(MB);
    L.h_dspark_tok = L.halloc<int32_t>(1);
    L.b_tok_ids = L.dalloc<int32_t>(MB);
    L.b_slot_ids = L.dalloc<int32_t>(MB);
    L.b_pos = L.dalloc<int32_t>(MB);
    L.b_is_img = L.dalloc<uint8_t>(MB);
    L.b_active_slots = L.dalloc<int32_t>((size_t) L.total_slots);
    L.b_slot_tok_off = L.dalloc<int32_t>((size_t) L.total_slots);
    L.b_slot_tok_cnt = L.dalloc<int32_t>((size_t) L.total_slots);
    L.b_slot_tok_idx = L.dalloc<int32_t>(MB);
    L.b_cur = L.dalloc<float>(MB * (size_t) L.D);
    L.b_blocks = L.dalloc<float>(max_blk_slots * MB * (size_t) L.D);
    L.b_prelude = L.dalloc<float>(MB * (size_t) L.D);
    L.b_bank_blk = L.dalloc<float>(max_bank_slots * MB * (size_t) L.D);
    L.b_bank_out = L.dalloc<float>(MB * (size_t) L.D);
    L.b_msgs = L.dalloc<float>(4u * MB * (size_t) L.D);
    {
        // Unified 2-slot aliased PrefillScratch arena (256-byte aligned slices):
        //   Slot 0 overlays non-overlapping phases:
        //     0-A (Embed):          b_raw_emb, b_img_emb
        //     0-B (Attn Q/R/G/S):   b_q, b_r, b_sinks, b_gate_attn
        //     0-C (Ctrl / Out):     b_wo_raw, b_wo, b_cat, b_ctrl_gate, b_moe_out
        //     0-D (Final Norm):     b_h_norm
        //   Slot 1 overlays phases live concurrently with Slot 0:
        //     1-A (Attn In + KV):   b_in3, b_k_raw, b_v_raw, b_k, b_v, b_kd_taps, b_vd_taps
        //     1-B (Attn Out):       b_attn_out
        //     1-C (MLP / MoE):      b_mlp_in, b_r_logits, b_topk_idx, b_topk_w, b_moe_raw
        auto a256 = [](size_t n) noexcept -> size_t { return (n + 255u) & ~size_t{255u}; };
        const size_t sz_d = a256(MB * (size_t) L.D * sizeof(float));
        const size_t sz_q = a256(MB * (size_t) q_dim * sizeof(float));
        const size_t sz_kv = a256(MB * (size_t) kv_dim * sizeof(float));
        const size_t sz_r = a256(MB * (size_t) (L.NH * L.d_rel) * sizeof(float));
        const size_t sz_sinks = a256(MB * (size_t) L.NH * sizeof(float));
        const size_t sz_taps = a256(MB * (size_t) (L.NKV * L.sconv_k) * sizeof(float));
        const size_t sz_in3 = a256(3u * MB * (size_t) L.D * sizeof(float));
        const size_t sz_cat = a256(2u * MB * (size_t) L.D * sizeof(float));
        const size_t sz_cgate = a256(MB * (size_t) std::max(1, L.gate_rank) * sizeof(float));
        const size_t sz_rlog = a256(MB * (size_t) L.E * sizeof(float));
        const size_t sz_tki = a256(MB * (size_t) L.K * sizeof(int32_t));
        const size_t sz_tkw = a256(MB * (size_t) L.K * sizeof(float));

        const size_t s0_a = 2u * sz_d;
        const size_t s0_b = sz_q + sz_r + sz_sinks + sz_q;
        const size_t s0_c = sz_d + sz_d + sz_cat + sz_cgate + sz_d;
        const size_t s0_bytes = std::max({s0_a, s0_b, s0_c, sz_d});

        const size_t s1_a = sz_in3 + 4u * sz_kv + 2u * sz_taps;
        const size_t s1_b = sz_q;
        const size_t s1_c = sz_d + sz_rlog + sz_tki + sz_tkw + sz_d;
        const size_t s1_bytes = std::max({s1_a, s1_b, s1_c});

        L.b_scratch_arena = L.dalloc<uint8_t>(s0_bytes + s1_bytes);
        if (L.b_scratch_arena) {
            uint8_t* const s0 = L.b_scratch_arena;
            uint8_t* const s1 = L.b_scratch_arena + s0_bytes;
            // Slot 0-A (Embed)
            L.b_raw_emb = reinterpret_cast<float*>(s0);
            L.b_img_emb = reinterpret_cast<float*>(s0 + sz_d);
            // Slot 0-B (Attention Q/R/Sink/Gate)
            size_t o = 0;
            L.b_q = reinterpret_cast<float*>(s0 + o); o += sz_q;
            L.b_r = reinterpret_cast<float*>(s0 + o); o += sz_r;
            L.b_sinks = reinterpret_cast<float*>(s0 + o); o += sz_sinks;
            L.b_gate_attn = reinterpret_cast<float*>(s0 + o);
            // Slot 0-C (Controller + Wo + MoE post-sconv)
            o = 0;
            L.b_wo_raw = reinterpret_cast<float*>(s0 + o); o += sz_d;
            L.b_wo = reinterpret_cast<float*>(s0 + o); o += sz_d;
            L.b_cat = reinterpret_cast<float*>(s0 + o); o += sz_cat;
            L.b_ctrl_gate = reinterpret_cast<float*>(s0 + o); o += sz_cgate;
            L.b_moe_out = reinterpret_cast<float*>(s0 + o);
            // Slot 0-D (Final Norm)
            L.b_h_norm = reinterpret_cast<float*>(s0);
            // Slot 1-A (Attention Input + KV)
            o = 0;
            L.b_in3 = reinterpret_cast<float*>(s1 + o); o += sz_in3;
            L.b_k_raw = reinterpret_cast<float*>(s1 + o); o += sz_kv;
            L.b_v_raw = reinterpret_cast<float*>(s1 + o); o += sz_kv;
            L.b_k = reinterpret_cast<float*>(s1 + o); o += sz_kv;
            L.b_v = reinterpret_cast<float*>(s1 + o); o += sz_kv;
            L.b_kd_taps = reinterpret_cast<float*>(s1 + o); o += sz_taps;
            L.b_vd_taps = reinterpret_cast<float*>(s1 + o);
            // Slot 1-B (Attention Output)
            L.b_attn_out = reinterpret_cast<float*>(s1);
            // Slot 1-C (MLP / MoE)
            o = 0;
            L.b_mlp_in = reinterpret_cast<float*>(s1 + o); o += sz_d;
            L.b_r_logits = reinterpret_cast<float*>(s1 + o); o += sz_rlog;
            L.b_topk_idx = reinterpret_cast<int32_t*>(s1 + o); o += sz_tki;
            L.b_topk_w = reinterpret_cast<float*>(s1 + o); o += sz_tkw;
            L.b_moe_raw = reinterpret_cast<float*>(s1 + o);
        }
    }
    L.b_logits = L.dalloc<float>((size_t) L.logit_cap * (size_t) L.V_un);
    L.b_out_tok = L.dalloc<int32_t>(MB);
    L.b_xq8 = L.dalloc<uint8_t>(k::native_q8_1_bytes((int) max_x_in, std::max(16, opt_.max_t)));
    L.h_emb_stage = L.halloc<float>(MB * (size_t) L.D);
    L.h_out_stage = L.halloc<int32_t>(MB);
    L.slot_sp_dev = L.dalloc<k::SamplerParams>((size_t) L.total_slots);
    L.d_ced_active_dec = L.dalloc<uint32_t>(1);
    L.slot_hist.resize((size_t) L.total_slots);
    L.slot_bias_dev.assign((size_t) L.total_slots, nullptr);
    if (!L.b_meta || !L.h_meta || !L.h_is_img || !L.h_dspark_tok || !L.b_cur || !L.b_raw_emb || !L.b_h_norm ||
        !L.b_logits || !L.b_xq8 || !L.h_emb_stage || !L.h_out_stage || !L.slot_sp_dev || !L.d_ced_active_dec) {
        err = "plain loop: no VRAM for activation buffers";
        return false;
    }
    strata::gpu::memset_async(L.d_ced_active_dec, 0, sizeof(uint32_t), cs_);

    if (!opt_.qsa_indexer.empty()) {
        if (!loop_load_qsa(L, opt_.qsa_indexer, opt_.gguf, opt_.qsa_budget, opt_.qsa_local, opt_.qsa_sink, cs_, err))
            return false;
        std::fill(L.qsa.slot_on.begin(), L.qsa.slot_on.end(), opt_.qsa_default ? 1 : 0);
    }
    if (!opt_.llkv_path.empty()) {
        if (!loop_load_llkv(L, opt_.llkv_path, opt_.llkv_min_tokens, spec_, err)) return false;
    }

    // Load DSpark / YASAKANI MTP drafter from .strata (embedded Section 2) or .yskn v2 (explicit --draft-model or
    // sibling mtp_d4.yskn).
    const bool want_dspark =
        L.is_strata && opt_.draft != "off" && opt_.draft != "dflash2" && (L.is_yskn || L.sman.has_dspark);
    if (want_dspark) {
        bool ds_ok = false;
        if (!L.is_yskn) {
            ds_ok = L.dspark.load_from_strata(opt_.gguf, L.total_slots, L.max_ctx, L.max_batch, cs_, err);
        } else {
            std::string dp = opt_.draft_model;
            if (dp.empty()) {
                std::error_code ec;
                const std::filesystem::path cand = std::filesystem::path(opt_.gguf).parent_path() / "mtp_d4.yskn";
                if (std::filesystem::is_regular_file(cand, ec)) dp = cand.string();
            }
            if (!dp.empty()) {
                const art::YsknModelKind dk = strata::yskn::probe_kind(dp);
                if (dk == art::YsknModelKind::Inkling2Drafter) {
                    std::string fp;
                    try {
                        fp = yf->unembed_fingerprint(L.V_un);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "xestrata (inkling2_loop): unembed fingerprint skipped (%s)\n", e.what());
                    }
                    ds_ok = L.dspark.load_from_yskn(dp, L.V_un, (float) spec_.final_logit_softcap, fp, L.total_slots,
                                                    L.max_ctx, L.max_batch, cs_, err);
                } else if (!opt_.draft_model.empty()) {
                    std::fprintf(stderr,
                                 "xestrata (inkling2_loop): --draft-model %s is not an inkling2-drafter .yskn "
                                 "(kind=%s); skipping MTP drafter\n",
                                 dp.c_str(), art::model_kind_name(dk));
                }
            }
        }
        if (!ds_ok) {
            if (!err.empty()) {
                std::fprintf(stderr, "xestrata (inkling2_loop): DSpark not loaded (%s); continuing without drafter\n",
                             err.c_str());
                err.clear();
            }
        } else {
            L.b_taps4 = L.dalloc<float>((size_t) L.dspark.config().n_taps * MB * (size_t) L.D);
            if (!L.b_taps4) { err = "plain loop: no VRAM for DSpark taps"; return false; }
        }
    }

    // ---- 3. Load routed experts ----
    if (L.is_rad) {
        // Put the reused core layers first in VRAM. The grouped GPU MoE can also read pinned host slabs in place.
        const auto load_start = Clock::now();
        const size_t n_total = (size_t) L.n_phys * (size_t) L.E;
        const rad::RadReader& reader = *rad_;
        auto expert_planes = [&](size_t gid, bool gate_up, iqr::Form& form, iqr::CanonicalPlanes& pl,
                                 uint64_t& first, uint64_t& last, std::string& why) -> bool {
            const std::string nm = "blk." + std::to_string(gid / (size_t) L.E) + ".e" +
                                   std::to_string(gid % (size_t) L.E) + (gate_up ? ".gu" : ".dn");
            const rad::RadFileEntry* en = reader.find(nm);
            if (en == nullptr) { why = "plain loop: .rad missing expert " + nm; return false; }
            int r = 0, c = 0;
            if (!iqr::extract_canonical_planes(reader, *en, form, r, c, pl, &why)) {
                why = "plain loop: .rad expert " + nm + ": " + why;
                return false;
            }
            if (r != (gate_up ? 2 * L.FF : L.D) || c != (gate_up ? L.D : L.FF)) {
                why = "plain loop: .rad expert " + nm + " has the wrong shape";
                return false;
            }
            first = std::min(first, en->offset);
            last = std::max(last, en->offset + en->bytes);
            return true;
        };
        iqr::Form gu_form{}, dn_form{};
        iqr::CanonicalPlanes gp{}, dp{};
        uint64_t first = std::numeric_limits<uint64_t>::max(), last = 0;
        if (!expert_planes(0, true, gu_form, gp, first, last, err) ||
            !expert_planes(0, false, dn_form, dp, first, last, err)) return false;
        const bool gu_cf = gp.col_factor != nullptr, dn_cf = dp.col_factor != nullptr;
        L.rad_blob = iqr::make_expert_blob_layout(gu_form, dn_form, L.D, L.FF, true, gu_cf, dn_cf);
        const size_t stride = L.rad_blob.total_bytes;
        if (stride == 0) { err = "plain loop: invalid .rad expert layout"; return false; }
        L.rad_act.kind = iqr::MoeActKind::SiTU;
        L.rad_act.has_gate = true;
        L.rad_act.beta = (float) spec_.situ_beta;
        L.rad_act.linear_beta = (float) spec_.situ_linear_beta;

        std::vector<size_t> order;
        order.reserve(n_total);
        for (int l = L.core_start; l < L.core_end; ++l)
            for (int e = 0; e < L.E; ++e) order.push_back((size_t) l * (size_t) L.E + (size_t) e);
        for (int l = 0; l < L.core_start; ++l)
            for (int e = 0; e < L.E; ++e) order.push_back((size_t) l * (size_t) L.E + (size_t) e);
        for (int l = L.core_end; l < L.n_phys; ++l)
            for (int e = 0; e < L.E; ++e) order.push_back((size_t) l * (size_t) L.E + (size_t) e);

        size_t free_b = 0, total_b = 0;
        if (!strata::gpu::mem_info(&free_b, &total_b)) { err = "plain loop: GPU memory unknown"; return false; }
        const size_t room = opt_.reserve_mib >= 0 ? ((size_t) opt_.reserve_mib << 20) : (size_t) vram_room(total_b);
        size_t vram_budget = free_b > room ? (free_b - room) : 0;
        if (opt_.vram_experts_gb >= 0.0) vram_budget = (size_t) (opt_.vram_experts_gb * 1073741824.0);
        const size_t n_vram = std::min(order.size(), vram_budget / stride);
        const size_t vram_acc = n_vram * stride;
        L.n_vram_experts = (int) n_vram;
        const char* wsl_env = strata::env_get("WSL_PCIE_SPLIT");
        const bool allow_pcie = opt_.pcie_split && (!strata::platform::under_wsl() ||
                                                   (wsl_env != nullptr && std::strtol(wsl_env, nullptr, 10) != 0));
        size_t n_pcie = 0;
        std::vector<const uint8_t*> dev_blobs(n_total, nullptr), cpu_blobs(n_total, nullptr);
        const size_t slab_experts = std::max<size_t>(1, (max_alloc_bytes() / 8u * 7u) / stride);
        // Bound temporary host memory independently of the device's largest allocation.
        const size_t chunk_experts = std::max<size_t>(1, (128u << 20) / stride);
        const size_t workers = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
        auto same_form = [](const iqr::Form& a, const iqr::Form& b) {
            return a.kind == b.kind && a.scale == b.scale && a.bits == b.bits && a.state_bits == b.state_bits &&
                   a.run_rows == b.run_rows && a.rotated == b.rotated && a.mad_a == b.mad_a && a.mad_b == b.mad_b;
        };
        struct RepackResult {
            uint64_t first = std::numeric_limits<uint64_t>::max(), last = 0;
            std::string error;
        };
        auto populate = [&](size_t start, size_t end, bool to_dev) -> bool {
            std::vector<uint8_t> buf(to_dev ? std::min(chunk_experts, end - start) * stride : 0);
            while (start < end) {
                const size_t slab_end = start + std::min(slab_experts, end - start);
                const size_t slab_size = (slab_end - start) * stride;
                uint8_t* slab = to_dev ? L.dalloc<uint8_t>(slab_size) : L.halloc<uint8_t>(slab_size);
                if (slab == nullptr) {
                    err = to_dev ? "plain loop: no VRAM for expert slab" : "plain loop: no host RAM for expert slab";
                    return false;
                }
                void* mapped = nullptr;
                const bool pcie = !to_dev && allow_pcie && strata::gpu::kernels_read_host(slab) &&
                                  strata::gpu::device_pointer(&mapped, slab);
                const uint8_t* device_base = to_dev ? slab : static_cast<const uint8_t*>(mapped);
                if (pcie) n_pcie += slab_end - start;
                for (size_t begin = start; begin < slab_end;) {
                    // Avoid dropping a broad mmap range when the core-first order moves between layers.
                    const size_t end_layer = (order[begin] / (size_t) L.E + 1) * (size_t) L.E;
                    const size_t count = std::min({chunk_experts, slab_end - begin, end_layer - order[begin]});
                    uint8_t* dst = slab + (begin - start) * stride;
                    uint8_t* out = to_dev ? buf.data() : dst;
                    auto repack = [&](size_t j0, size_t j1) {
                        RepackResult result;
                        for (size_t j = j0; j < j1; ++j) {
                            const size_t gid = order[begin + j];
                            iqr::Form gf{}, df{};
                            iqr::CanonicalPlanes gpl{}, dpl{};
                            if (!expert_planes(gid, true, gf, gpl, result.first, result.last, result.error) ||
                                !expert_planes(gid, false, df, dpl, result.first, result.last, result.error)) break;
                            if (!same_form(gf, gu_form) || !same_form(df, dn_form) ||
                                (gpl.col_factor != nullptr) != gu_cf || (dpl.col_factor != nullptr) != dn_cf) {
                                result.error = "plain loop: .rad expert " + std::to_string(gid) + " has a mixed encoding";
                                break;
                            }
                            if (!iqr::repack_expert_blob(L.rad_blob, gpl, dpl, out + j * stride, stride,
                                                         &result.error)) break;
                        }
                        return result;
                    };
                    // RadReader lookups and mmap reads are const. Workers write into disjoint output slices.
                    const size_t lanes = std::min(workers, count);
                    std::vector<std::future<RepackResult>> pending;
                    for (size_t lane = 1; lane < lanes; ++lane)
                        pending.push_back(std::async(std::launch::async, repack, count * lane / lanes,
                                                     count * (lane + 1) / lanes));
                    RepackResult span = repack(0, count / lanes);
                    for (auto& f : pending) {
                        auto result = f.get();
                        span.first = std::min(span.first, result.first);
                        span.last = std::max(span.last, result.last);
                        if (span.error.empty()) span.error = std::move(result.error);
                    }
                    if (!span.error.empty()) { err = std::move(span.error); return false; }
                    if (to_dev && !strata::gpu::copy(dst, out, count * stride)) {
                        err = "plain loop: copying expert chunk to VRAM failed: " + std::string(strata::gpu::last_error());
                        return false;
                    }
                    if (span.last > span.first) reader.drop_cache(span.first, span.last - span.first);
                    for (size_t j = 0; j < count; ++j) {
                        const size_t gid = order[begin + j];
                        if (device_base != nullptr) dev_blobs[gid] = device_base + (begin - start + j) * stride;
                        else cpu_blobs[gid] = dst + j * stride;
                    }
                    begin += count;
                }
                start = slab_end;
            }
            return true;
        };
        if (!populate(0, n_vram, true) || !populate(n_vram, order.size(), false)) return false;
        L.n_host_experts = (int) (n_total - n_vram - n_pcie);

        // Per-expert device pointer tables (mode 3) and the residency flag the act/combine skip logic reads.
        std::vector<int32_t> h_res(n_total, -1);
        std::vector<uint64_t> gc(n_total, 0), gs(n_total, 0), gs2(n_total, 0), ga(n_total, 0);
        std::vector<uint64_t> dc(n_total, 0), ds(n_total, 0), ds2(n_total, 0), da(n_total, 0);
        L.rad_host_gu.assign(n_total, iqr::WeightDev{});
        L.rad_host_dn.assign(n_total, iqr::WeightDev{});
        auto plane_addr = [](const uint8_t* base, size_t off) -> uint64_t {
            return base ? (uint64_t) (uintptr_t) (base + off) : 0u;
        };
        for (size_t gid = 0; gid < n_total; ++gid) {
            const uint8_t* bp = dev_blobs[gid];
            if (bp == nullptr) continue;
            h_res[gid] = 0;
            const uint8_t* gm = bp + L.rad_blob.gu_off;
            const uint8_t* dm = bp + L.rad_blob.dn_off;
            gc[gid] = plane_addr(gm, L.rad_blob.gu.codes_off);
            gs[gid] = plane_addr(gm, L.rad_blob.gu.scale_off);
            gs2[gid] = L.rad_blob.gu.has_scale2 ? plane_addr(gm, L.rad_blob.gu.scale2_off) : 0u;
            ga[gid] = L.rad_blob.gu.has_aux ? plane_addr(gm, L.rad_blob.gu.aux_off) : 0u;
            dc[gid] = plane_addr(dm, L.rad_blob.dn.codes_off);
            ds[gid] = plane_addr(dm, L.rad_blob.dn.scale_off);
            ds2[gid] = L.rad_blob.dn.has_scale2 ? plane_addr(dm, L.rad_blob.dn.scale2_off) : 0u;
            da[gid] = L.rad_blob.dn.has_aux ? plane_addr(dm, L.rad_blob.dn.aux_off) : 0u;
        }
        L.layer_has_host.assign((size_t) L.n_phys, 0);
        for (size_t gid = 0; gid < n_total; ++gid) {
            const uint8_t* bp = cpu_blobs[gid];
            if (bp == nullptr) continue;
            L.layer_has_host[gid / (size_t) L.E] = 1;
            L.rad_host_gu[gid] = iqr::weight_dev_from_blob(L.rad_blob.gu, bp + L.rad_blob.gu_off);
            L.rad_host_dn[gid] = iqr::weight_dev_from_blob(L.rad_blob.dn, bp + L.rad_blob.dn_off);
        }
        auto up64 = [&](std::vector<uint64_t>& h, uint64_t*& d) -> bool {
            d = L.dalloc<uint64_t>(n_total);
            return d != nullptr && strata::gpu::copy(d, h.data(), n_total * sizeof(uint64_t));
        };
        L.d_rad_res = L.dalloc<int32_t>(n_total);
        if (!L.d_rad_res || !strata::gpu::copy(L.d_rad_res, h_res.data(), n_total * sizeof(int32_t)) ||
            !up64(gc, L.d_rad_gu_codes) || !up64(gs, L.d_rad_gu_scale) || !up64(gs2, L.d_rad_gu_scale2) ||
            !up64(ga, L.d_rad_gu_aux) || !up64(dc, L.d_rad_dn_codes) || !up64(ds, L.d_rad_dn_scale) ||
            !up64(ds2, L.d_rad_dn_scale2) || !up64(da, L.d_rad_dn_aux)) {
            err = "plain loop: uploading expert tables failed";
            return false;
        }
        const size_t max_pairs = MB * (size_t) L.K;
        const size_t scr = iqr::moe_ffn_scratch_bytes(L.max_batch, L.K, L.E, L.D, L.FF, true, false);
        L.rad_moe_scratch = L.dalloc<uint8_t>(scr);
        if (L.rad_moe_scratch == nullptr) { err = "plain loop: no VRAM for .rad MoE scratch"; return false; }
        if (L.n_host_experts > 0) {
            L.h_rad_xin = L.halloc<float>(MB * (size_t) L.D);
            L.h_rad_miss = L.halloc<float>(MB * (size_t) L.D);
            L.d_rad_miss = L.dalloc<float>(MB * (size_t) L.D);
            L.h_rad_topk = L.halloc<int32_t>(max_pairs);
            L.h_rad_topkw = L.halloc<float>(max_pairs);
            L.h_rad_xq.resize(MB * (size_t) L.D);
            L.h_rad_xs.resize(MB * (size_t) (L.D / 128));
            L.h_rad_gxq.resize(max_pairs * (size_t) L.D);
            L.h_rad_gxs.resize(max_pairs * (size_t) (L.D / 128));
            L.h_rad_y.resize(max_pairs * (size_t) L.D);
            L.h_rad_cpairs.resize(max_pairs);
            L.h_rad_pairoff.resize(max_pairs);
            if (!L.h_rad_xin || !L.h_rad_miss || !L.d_rad_miss || !L.h_rad_topk || !L.h_rad_topkw) {
                err = "plain loop: no memory for .rad host-overflow buffers";
                return false;
            }
            if (pool_ == nullptr) {
                pool_own_ = std::make_unique<k::cpu::ExpertPool>(opt_.pool_workers, /*pin=*/true, opt_.pool_host_works,
                                                                 /*first_core=*/0, opt_.pool_tasks);
                pool_ = pool_own_.get();
            }
        }
        std::fprintf(stderr, "xestrata (inkling2_loop): loaded .rad (%s) | IQR VRAM experts=%d/%zu (%.2f GiB), "
                     "PCIe=%zu, Host(CPU)=%d; expert tier loaded in %.1f s\n", L.build_label.c_str(), L.n_vram_experts,
                     n_total, (double) vram_acc / 1073741824.0, n_pcie, L.n_host_experts,
                     std::chrono::duration<double>(Clock::now() - load_start).count());
        if (n_pcie > 0)
            std::fprintf(stderr, "xestrata (inkling2_loop): IQR routing counts GPU-served pairs together (VRAM and PCIe)\n");
    } else if (L.is_strata) {
        const size_t n_total = (size_t) L.n_phys * (size_t) L.E;
        const int max_sk_k = std::max<int>({L.D, q_dim, 2 * L.D, 9216});
        const size_t max_tile_cap = MB * (size_t) L.K;
        L.xq_s8_dev = L.dalloc<int8_t>(MB * (size_t) max_sk_k);
        L.xsc_dev = L.dalloc<float>(MB);
        L.s_xq_g64 = L.dalloc<k::StrataQ8_1_G64>(MB * (size_t) ((max_sk_k + 63) / 64));
        L.s_hq_g64 = L.dalloc<k::StrataQ8_1_G64>(max_tile_cap * (size_t) ((L.FF + 63) / 64));
        L.s_moe_uexp = L.dalloc<int32_t>((size_t) L.E);
        L.s_moe_uoff = L.dalloc<int32_t>((size_t) L.E);
        L.s_moe_ucnt = L.dalloc<int32_t>((size_t) L.E);
        L.s_moe_pairs = L.dalloc<int32_t>(max_tile_cap);
        L.s_moe_n_uniq = L.dalloc<int32_t>(1);
        L.s_moe_tile_exp = L.dalloc<int32_t>(max_tile_cap);
        L.s_moe_tile_off = L.dalloc<int32_t>(max_tile_cap);
        L.s_moe_tile_cnt = L.dalloc<int32_t>(max_tile_cap);
        L.s_moe_n_tiles = L.dalloc<int32_t>(1);
        L.s_moe_h = L.dalloc<float>(max_tile_cap * (size_t) L.FF);
        L.s_moe_yp = L.dalloc<float>(max_tile_cap * (size_t) L.D);
        L.s_dq_gu = L.dalloc<uint16_t>((size_t) (2 * L.FF) * (size_t) L.D);
        L.s_dq_dn = L.dalloc<uint16_t>((size_t) L.D * (size_t) L.FF);
        L.s_ex_x16 = L.dalloc<uint16_t>(MB * (size_t) L.D);
        L.s_ex_h16 = L.dalloc<uint16_t>(MB * (size_t) L.FF);
        L.s_ex_ygu = L.dalloc<float>(MB * (size_t) (2 * L.FF));
        L.s_ex_ydn = L.dalloc<float>(MB * (size_t) L.D);
        L.h_s_topk = L.halloc<int32_t>(max_tile_cap);
        L.h_s_pairs = L.halloc<int32_t>(max_tile_cap);
        L.h_s_uexp = L.halloc<int32_t>((size_t) L.E);
        L.h_s_uoff = L.halloc<int32_t>((size_t) L.E);
        L.h_s_ucnt = L.halloc<int32_t>((size_t) L.E);
        L.h_s_n_uniq = L.halloc<int32_t>(1);
        L.s_moe_cnt.assign((size_t) L.E, 0);
        L.s_moe_head.assign((size_t) L.E, -1);
        L.s_moe_next.assign(max_tile_cap, -1);
        if (!L.xq_s8_dev || !L.s_xq_g64 || !L.s_hq_g64 || !L.s_moe_tile_exp || !L.s_moe_tile_off ||
            !L.s_moe_tile_cnt || !L.s_moe_n_tiles || !L.s_moe_h || !L.s_moe_yp ||
            !L.s_dq_gu || !L.s_ex_ygu || !L.h_s_topk || !L.h_s_pairs || !L.h_s_uexp || !L.h_s_uoff ||
            !L.h_s_ucnt || !L.h_s_n_uniq) {
            err = "plain loop: no VRAM for .strata MoE scratch";
            return false;
        }

        // The routed experts' directory: the .strata Section 3's, or for a .yskn model one SF4 body per expert packed
        // from its layer's w13 / w2 banks (strata_experts.hpp's layout: {gu amax, gu denominator, dn amax, dn
        // denominator}, w13 codes and scales, then w2 codes and scales at dn_offset), read into place by read_body.
        std::vector<art::StrataExpertEntry> ents(n_total);
        std::vector<std::pair<const art::YsknV2TensorDesc*, const art::YsknV2TensorDesc*>> ybank;
        std::vector<uint16_t> order;
        if (L.is_yskn) {
            ybank.resize((size_t) L.n_phys, {nullptr, nullptr});
            for (int l = 0; l < L.n_phys; ++l) {
                const art::YsknV2ExpertBank* b = yf->find_expert_bank(l);
                if (b == nullptr || !b->has_w13 || !b->has_w2) {
                    err = "plain loop: the .yskn model has no expert bank for layer " + std::to_string(l);
                    return false;
                }
                const art::YsknV2TensorDesc& w13 = yf->v2_tensors()[b->w13_index];
                const art::YsknV2TensorDesc& w2 = yf->v2_tensors()[b->w2_index];
                const std::vector<int64_t> gu_shape = {L.E, int64_t{2} * L.FF, L.D}, dn_shape = {L.E, L.D, L.FF};
                if (w13.encoding != art::YsknV2Encoding::Nvfp4 || w2.encoding != art::YsknV2Encoding::Nvfp4 ||
                    w13.shape != gu_shape || w2.shape != dn_shape) {
                    err = "plain loop: layer " + std::to_string(l) + "'s experts are not NVFP4 [E, 2 FF, D] / [E, D, FF]";
                    return false;
                }
                ybank[(size_t) l] = {&w13, &w2};
                const size_t gu_b = yf->expert_weight_bytes(w13) + yf->expert_scale_bytes(w13);
                const size_t dn_b = yf->expert_weight_bytes(w2) + yf->expert_scale_bytes(w2);
                for (int e = 0; e < L.E; ++e) {
                    art::StrataExpertEntry& en = ents[(size_t) l * (size_t) L.E + (size_t) e];
                    en.expert_id = (uint16_t) e;
                    en.gu_code_id = (uint8_t) k::kStrataFmtSf4;
                    en.dn_code_id = (uint8_t) k::kStrataFmtSf4;
                    en.dn_offset = (uint32_t) (16u + gu_b);
                    en.body_bytes = (uint32_t) (16u + gu_b + dn_b);
                }
            }
        } else {
            const auto& dir = srd.expert_directory();
            for (size_t i = 0; i < std::min(dir.size(), n_total); ++i) {
                const size_t layer = i / (size_t) L.E;
                const size_t gid = layer * (size_t) L.E + (size_t) dir[i].expert_id;
                if (gid < n_total) ents[gid] = dir[i];
            }
            order = srd.vram_load_order();
        }
        const uint64_t sec4_off = L.is_yskn ? 0 : srd.header().sections[4].file_offset;
        auto read_body = [&](size_t gid, uint8_t* dst) -> bool {
            const art::StrataExpertEntry& en = ents[gid];
            if (!L.is_yskn) return srd.read_at(sec4_off + en.body_offset, dst, en.body_bytes, err);
            const auto& [w13, w2] = ybank[gid / (size_t) L.E];
            const int e = (int) (gid % (size_t) L.E);
            try {
                const float d13 = yf->tensor_denominator(*w13);
                const float d2 = yf->tensor_denominator(*w2);
                if (!(d13 > 0.0f) || !std::isfinite(d13) || !(d2 > 0.0f) || !std::isfinite(d2))
                    throw std::runtime_error("invalid NVFP4 expert denominator");
                const float hdr[4] = {yf->expert_amax(*w13, e), d13, yf->expert_amax(*w2, e), d2};
                std::memcpy(dst, hdr, sizeof(hdr));
                size_t at = sizeof(hdr);
                for (const art::YsknV2TensorDesc* t : {w13, w2}) {
                    const uint8_t* w = yf->expert_weight_ptr(*t, e);
                    const uint8_t* s = yf->expert_scale_ptr(*t, e);
                    const size_t wb = yf->expert_weight_bytes(*t), sb = yf->expert_scale_bytes(*t);
                    std::memcpy(dst + at, w, wb);
                    std::memcpy(dst + at + wb, s, sb);
                    strata::core::release_mapped_pages(w, wb);
                    strata::core::release_mapped_pages(s, sb);
                    at += wb + sb;
                }
            } catch (const std::exception& ex) {
                err = std::string("plain loop: expert ") + std::to_string(gid) + ": " + ex.what();
                return false;
            }
            return true;
        };
        if (order.size() != n_total) {
            order.clear();
            for (int l = L.core_start; l < L.core_end; ++l)
                for (int e = 0; e < L.E; ++e) order.push_back((uint16_t) (l * L.E + e));
            for (int l = 0; l < L.core_start; ++l)
                for (int e = 0; e < L.E; ++e) order.push_back((uint16_t) (l * L.E + e));
            for (int l = L.core_end; l < L.n_phys; ++l)
                for (int e = 0; e < L.E; ++e) order.push_back((uint16_t) (l * L.E + e));
        }

        size_t free_b = 0, total_b = 0;
        if (!strata::gpu::mem_info(&free_b, &total_b)) { err = "plain loop: GPU memory unknown"; return false; }
        const size_t room = opt_.reserve_mib >= 0 ? ((size_t) opt_.reserve_mib << 20) : (size_t) vram_room(total_b);
        size_t vram_budget = free_b > room ? (free_b - room) : 0;
        if (opt_.vram_experts_gb >= 0.0) vram_budget = (size_t) (opt_.vram_experts_gb * 1073741824.0);
        std::vector<size_t> vram_gids, host_gids;
        size_t vram_acc = 0;
        for (uint16_t gid : order) {
            if (gid >= n_total) continue;
            const size_t eb = ents[gid].body_bytes;
            if (vram_acc + eb <= vram_budget) { vram_gids.push_back(gid); vram_acc += eb; }
            else host_gids.push_back(gid);
        }
        L.n_vram_experts = (int) vram_gids.size();
        L.n_host_experts = (int) host_gids.size();
        L.h_ed.assign(n_total, k::StrataExpertDev{});
        const size_t kMaxSlab = std::max<size_t>(64u << 20, max_alloc_bytes() * 7u / 8u);
        auto populate = [&](const std::vector<size_t>& gids, bool to_dev) -> bool {
            size_t i = 0;
            std::vector<uint8_t> buf;
            while (i < gids.size()) {
                size_t slab_sz = 0, start = i;
                while (i < gids.size()) {
                    const size_t eb = (((size_t) ents[gids[i]].body_bytes + 4095u) / 4096u) * 4096u;
                    if (slab_sz > 0 && slab_sz + eb > kMaxSlab) break;
                    slab_sz += eb;
                    ++i;
                }
                uint8_t* slab = to_dev ? L.dalloc<uint8_t>(slab_sz) : L.halloc<uint8_t>(slab_sz);
                if (!slab) { err = to_dev ? "plain loop: no VRAM for expert slab" : "plain loop: no host RAM for expert slab"; return false; }
                size_t off = 0;
                for (size_t j = start; j < i; ++j) {
                    const size_t gid = gids[j];
                    const auto& e = ents[gid];
                    if (to_dev) {
                        buf.resize(e.body_bytes);
                        if (!read_body(gid, buf.data())) return false;
                        if (!strata::gpu::copy(slab + off, buf.data(), e.body_bytes)) {
                            err = "plain loop: copying expert to VRAM failed";
                            return false;
                        }
                    } else {
                        if (!read_body(gid, slab + off)) return false;
                    }
                    L.h_ed[gid] = k::StrataExpertDev{slab + off, e.dn_offset, e.gu_code_id, e.dn_code_id,
                                                     (uint8_t) (to_dev ? 1 : 0), 0};
                    off += (((size_t) e.body_bytes + 4095u) / 4096u) * 4096u;
                }
            }
            return true;
        };
        if (!populate(vram_gids, true) || !populate(host_gids, false)) return false;
        L.d_ed = L.dalloc<k::StrataExpertDev>(n_total);
        if (!L.d_ed || !strata::gpu::copy(L.d_ed, L.h_ed.data(), n_total * sizeof(k::StrataExpertDev))) {
            err = "plain loop: uploading expert table failed";
            return false;
        }
        L.layer_has_host.assign((size_t) L.n_phys, 0);
        L.h_s_inv_sq_idx.assign(n_total, -1);
        if (L.n_host_experts > 0) {
            L.h_s_xin = L.halloc<float>(MB * (size_t) L.D);
            L.h_s_ycpu = L.halloc<float>(MB * (size_t) L.K * (size_t) L.D);
            L.d_s_ycpu = L.dalloc<float>(MB * (size_t) L.K * (size_t) L.D);
            L.h_s_cpairs = L.halloc<int32_t>(MB * (size_t) L.K);
            L.d_s_cpairs = L.dalloc<int32_t>(MB * (size_t) L.K);
            L.h_s_topkw = L.halloc<float>(MB * (size_t) L.K);
            if (!L.h_s_xin || !L.h_s_ycpu || !L.d_s_ycpu || !L.h_s_cpairs || !L.d_s_cpairs || !L.h_s_topkw) {
                err = "plain loop: no memory for host-overflow expert buffers";
                return false;
            }
            const size_t max_pairs = MB * (size_t) L.K;
            if (L.D >= sk::SUB_G && L.D % sk::SUB_G == 0) {
                L.h_s_xq.resize(MB * (size_t) (L.D / sk::SUB_G));
            }
            L.h_s_hbuf.resize(max_pairs * (size_t) L.FF);
            if (L.FF >= sk::SUB_G && L.FF % sk::SUB_G == 0) {
                L.h_s_hq.resize(max_pairs * (size_t) (L.FF / sk::SUB_G));
            }
            L.h_s_xptrs_f32.resize(max_pairs);
            L.h_s_xptrs_q8.resize(max_pairs);
            L.h_s_rw.resize(max_pairs);
            L.h_s_cpu_off.reserve((size_t) L.E);
            L.h_s_order.reserve((size_t) L.E);
            L.h_s_hq_rows.reserve(max_pairs);

            size_t n_sk_dn_host = 0;
            for (size_t gid : host_gids) {
                L.layer_has_host[gid / (size_t) L.E] = 1;
                const auto& ed = L.h_ed[gid];
                if (ed.dn_code != k::kStrataFmtSf4 && ed.dn_code != k::kStrataFmtMx8) ++n_sk_dn_host;
            }
            L.h_s_inv_sq.reserve(n_sk_dn_host * (size_t) L.FF);
            for (size_t gid : host_gids) {
                const auto& ed = L.h_ed[gid];
                if (ed.dn_code != k::kStrataFmtSf4 && ed.dn_code != k::kStrataFmtMx8) {
                    const size_t base = L.h_s_inv_sq.size();
                    L.h_s_inv_sq_idx[gid] = (int32_t) (base / (size_t) L.FF);
                    L.h_s_inv_sq.resize(base + (size_t) L.FF);
                    for (int r = 0; r < L.FF; ++r) {
                        uint16_t bits = 0;
                        std::memcpy(&bits, ed.body_ptr + 2u * (size_t) r, 2);
                        L.h_s_inv_sq[base + (size_t) r] = 1.0f / f16_bits_to_f32(bits);
                    }
                }
            }
            if (pool_ == nullptr) {
                pool_own_ = std::make_unique<k::cpu::ExpertPool>(opt_.pool_workers, /*pin=*/true, opt_.pool_host_works,
                                                                 /*first_core=*/0, opt_.pool_tasks);
                pool_ = pool_own_.get();
            }
        }
        // Track physical layers whose VRAM experts partition cleanly into S_K (gu+dn both S_K) and optional SF4/MX8
        // (gu+dn both SF4/MX8) so lean S_K DP4a / TC / MMQ runs on 100% of S_K experts across all visits, with a tiny
        // SF4/MX8 companion kernel launched only on layers that contain any SF4/MX8 expert.
        auto is_mmq_sk_code = [](int c) -> bool {
            return c == k::kStrataFmtS2 || c == k::kStrataFmtS3 || c == k::kStrataFmtS4 ||
                   c == k::kStrataFmtS5 || c == k::kStrataFmtS6 || c == k::kStrataFmtS8;
        };
        auto is_sf4_mx8_code = [](int c) -> bool {
            return c == k::kStrataFmtSf4 || c == k::kStrataFmtMx8;
        };
        L.layer_all_sk.assign((size_t) L.n_phys, 0);
        L.layer_has_sf4_mx8.assign((size_t) L.n_phys, 0);
        L.layer_all_sf4_mx8.assign((size_t) L.n_phys, 0);
        int n_all_sk_layers = 0;
        int n_all_sf4_layers = 0;
        for (int ip = 0; ip < L.n_phys; ++ip) {
            if (L.layer_has_host[(size_t) ip]) continue;
            const size_t base = (size_t) ip * (size_t) L.E;
            bool any_sk = false, any_sf4 = false, bad = false;
            for (int e = 0; e < L.E; ++e) {
                const auto& ed = L.h_ed[base + (size_t) e];
                if (!ed.in_vram) { bad = true; break; }
                const bool gu_sk = is_mmq_sk_code(ed.gu_code);
                const bool dn_sk = is_mmq_sk_code(ed.dn_code);
                const bool gu_sf = is_sf4_mx8_code(ed.gu_code);
                const bool dn_sf = is_sf4_mx8_code(ed.dn_code);
                if (gu_sk && dn_sk) {
                    any_sk = true;
                } else if (gu_sf && dn_sf) {
                    any_sf4 = true;
                } else {
                    bad = true;
                    break;
                }
            }
            if (!bad && any_sk) {
                L.layer_all_sk[(size_t) ip] = 1;
                L.layer_has_sf4_mx8[(size_t) ip] = any_sf4 ? 1 : 0;
                ++n_all_sk_layers;
            } else if (!bad && !any_sk && any_sf4) {
                L.layer_all_sf4_mx8[(size_t) ip] = 1;
                ++n_all_sf4_layers;
            }
        }
        // Single-launch zero-host-sync heterogeneous S_K INT8 matrix-engine prefill (NVIDIA MMA / AMD WMMA).
        if (n_all_sk_layers > 0 && k::strata_moe_sk_tc_usable(cs_) && L.s_xq_g64 != nullptr &&
            L.s_hq_g64 != nullptr && (L.D % 256) == 0 && (L.FF % 64) == 0 && ((2 * L.FF) % 128) == 0 &&
            (L.D % 128) == 0) {
            L.s_sk_tc_ready = true;
        }
        if (n_all_sf4_layers > 0 && k::strata_moe_sk_tc_usable(cs_) && (L.D % 128) == 0 && ((2 * L.FF) % 128) == 0 &&
            (L.FF % 32) == 0) {
            L.s_sf4_tc_ready = true;
        }
        // Optional shared INT8 matrix-engine prefill state (`iq_mmq_grouped` on `kStrataSk` / `kStrataSkPaired`).
        if (!L.s_sk_tc_ready && n_all_sk_layers > 0 && k::strata_mmq_usable(cs_) && L.n_vram_experts > 0 &&
            L.E <= 256 && (L.D % 256) == 0 && ((2 * L.FF) % 128) == 0 && (L.D % 128) == 0 && (L.FF % 128) == 0) {
            L.s_mmq_layer_ok.assign((size_t) L.n_phys, 0);
            L.s_mmq_gu_bkts.resize((size_t) L.n_phys);
            L.s_mmq_dn_bkts.resize((size_t) L.n_phys);
            std::vector<const uint8_t*> h_gu_wtab(n_total, nullptr), h_dn_wtab(n_total, nullptr);
            std::vector<int32_t> h_gu_soe(n_total, 0), h_dn_soe(n_total, 0);
            std::vector<int32_t> h_gu_bos(n_total, -1), h_dn_bos(n_total, -1);
            static constexpr int kSkCodes[6] = {
                k::kStrataFmtS2, k::kStrataFmtS3, k::kStrataFmtS4, k::kStrataFmtS5, k::kStrataFmtS6, k::kStrataFmtS8,
            };
            int n_ok_layers = 0;
            for (int ip = 0; ip < L.n_phys; ++ip) {
                if (!L.layer_all_sk[(size_t) ip]) continue;
                const size_t base = (size_t) ip * (size_t) L.E;
                int gu_pos = 0, dn_pos = 0;
                for (int code : kSkCodes) {
                    const int g0 = gu_pos;
                    const int gb = (int) L.s_mmq_gu_bkts[(size_t) ip].size();
                    for (int e = 0; e < L.E; ++e) {
                        const auto& ed = L.h_ed[base + (size_t) e];
                        if (ed.gu_code == code) {
                            h_gu_soe[base + (size_t) e] = gu_pos;
                            h_gu_bos[base + (size_t) gu_pos] = gb;
                            h_gu_wtab[base + (size_t) gu_pos] = ed.body_ptr + (size_t) L.FF * 2u;
                            ++gu_pos;
                        }
                    }
                    if (gu_pos > g0) L.s_mmq_gu_bkts[(size_t) ip].push_back({code, g0, gu_pos - g0});
                    const int d0 = dn_pos;
                    const int db = (int) L.s_mmq_dn_bkts[(size_t) ip].size();
                    for (int e = 0; e < L.E; ++e) {
                        const auto& ed = L.h_ed[base + (size_t) e];
                        if (ed.dn_code == code) {
                            h_dn_soe[base + (size_t) e] = dn_pos;
                            h_dn_bos[base + (size_t) dn_pos] = db;
                            h_dn_wtab[base + (size_t) dn_pos] = ed.body_ptr + ed.dn_off;
                            ++dn_pos;
                        }
                    }
                    if (dn_pos > d0) L.s_mmq_dn_bkts[(size_t) ip].push_back({code, d0, dn_pos - d0});
                }
                // Place any non-S_K (SF4/MX8) experts into tail slots with bucket = -1 (handled by SF4/MX8 companion).
                for (int e = 0; e < L.E; ++e) {
                    const auto& ed = L.h_ed[base + (size_t) e];
                    if (!is_mmq_sk_code(ed.gu_code)) {
                        h_gu_soe[base + (size_t) e] = gu_pos;
                        h_gu_bos[base + (size_t) gu_pos] = -1;
                        ++gu_pos;
                    }
                    if (!is_mmq_sk_code(ed.dn_code)) {
                        h_dn_soe[base + (size_t) e] = dn_pos;
                        h_dn_bos[base + (size_t) dn_pos] = -1;
                        ++dn_pos;
                    }
                }
                L.s_mmq_layer_ok[(size_t) ip] = 1;
                ++n_ok_layers;
            }
            if (n_ok_layers > 0) {
                const size_t xq_b = k::strata_mmq_act_bytes((int64_t) max_tile_cap, L.D);
                const size_t hq_b = k::strata_mmq_act_bytes((int64_t) max_tile_cap, L.FF);
                const size_t ygu_b = max_tile_cap * (size_t) (2 * L.FF) * sizeof(float);
                size_t fa = 0, ta = 0;
                if (strata::gpu::mem_info(&fa, &ta) && fa > xq_b + hq_b + ygu_b + (128ull << 20)) {
                    L.d_mmq_gu_wtab = L.dalloc<const uint8_t*>(n_total);
                    L.d_mmq_dn_wtab = L.dalloc<const uint8_t*>(n_total);
                    L.d_mmq_gu_slot_of_exp = L.dalloc<int32_t>(n_total);
                    L.d_mmq_dn_slot_of_exp = L.dalloc<int32_t>(n_total);
                    L.d_mmq_gu_bkt_of_slot = L.dalloc<int32_t>(n_total);
                    L.d_mmq_dn_bkt_of_slot = L.dalloc<int32_t>(n_total);
                    L.s_mmq_gu_bounds = L.dalloc<int32_t>((size_t) L.E + 1u);
                    L.s_mmq_dn_bounds = L.dalloc<int32_t>((size_t) L.E + 1u);
                    L.s_mmq_gu_slot_of_pair = L.dalloc<int32_t>(max_tile_cap);
                    L.s_mmq_gu_to_dn_row = L.dalloc<int32_t>(max_tile_cap);
                    L.s_mmq_gu_row_exp = L.dalloc<int32_t>(max_tile_cap);
                    L.s_mmq_dn_pairs = L.dalloc<int32_t>(max_tile_cap);
                    L.s_mmq_ident = L.dalloc<int32_t>(max_tile_cap);
                    L.s_mmq_stats = L.dalloc<int32_t>(24);
                    L.h_mmq_stats = L.halloc<int32_t>(24);
                    L.s_mmq_xq = L.dalloc<uint8_t>(xq_b);
                    L.s_mmq_hq = L.dalloc<uint8_t>(hq_b);
                    L.s_mmq_ygu = L.dalloc<float>(max_tile_cap * (size_t) (2 * L.FF));
                    if (L.d_mmq_gu_wtab && L.d_mmq_dn_wtab && L.d_mmq_gu_slot_of_exp && L.d_mmq_dn_slot_of_exp &&
                        L.d_mmq_gu_bkt_of_slot && L.d_mmq_dn_bkt_of_slot && L.s_mmq_gu_bounds && L.s_mmq_dn_bounds &&
                        L.s_mmq_gu_slot_of_pair && L.s_mmq_gu_to_dn_row && L.s_mmq_gu_row_exp && L.s_mmq_dn_pairs &&
                        L.s_mmq_ident && L.s_mmq_stats && L.h_mmq_stats && L.s_mmq_xq && L.s_mmq_hq && L.s_mmq_ygu) {
                        std::vector<int32_t> ident(max_tile_cap);
                        for (size_t i = 0; i < max_tile_cap; ++i) ident[i] = (int32_t) i;
                        if (strata::gpu::copy(static_cast<void*>(L.d_mmq_gu_wtab),
                                              static_cast<const void*>(h_gu_wtab.data()),
                                              n_total * sizeof(const uint8_t*)) &&
                            strata::gpu::copy(static_cast<void*>(L.d_mmq_dn_wtab),
                                              static_cast<const void*>(h_dn_wtab.data()),
                                              n_total * sizeof(const uint8_t*)) &&
                            strata::gpu::copy(L.d_mmq_gu_slot_of_exp, h_gu_soe.data(), n_total * sizeof(int32_t)) &&
                            strata::gpu::copy(L.d_mmq_dn_slot_of_exp, h_dn_soe.data(), n_total * sizeof(int32_t)) &&
                            strata::gpu::copy(L.d_mmq_gu_bkt_of_slot, h_gu_bos.data(), n_total * sizeof(int32_t)) &&
                            strata::gpu::copy(L.d_mmq_dn_bkt_of_slot, h_dn_bos.data(), n_total * sizeof(int32_t)) &&
                            strata::gpu::copy(L.s_mmq_ident, ident.data(), max_tile_cap * sizeof(int32_t))) {
                            L.s_mmq_ready = true;
                        }
                    }
                }
            }
        }
        // Bind DSpark target callbacks using .strata device embed & unembed.
        if (L.dspark.loaded()) {
            const auto& emb_t = L.strunk.at("model.llm.embed.weight");
            const float* emb_n = reinterpret_cast<const float*>(L.strunk.at("model.llm.embed_norm.weight").dev_ptr);
            const auto& unemb_t = L.strunk.at("model.llm.unembed.weight");
            L.dspark_unemb_dev = unemb_t.dev_ptr;
            const bool unemb_sk = (unemb_t.fmt == k::kStrataFmtS2 || unemb_t.fmt == k::kStrataFmtS3 ||
                                   unemb_t.fmt == k::kStrataFmtS4 || unemb_t.fmt == k::kStrataFmtS5 ||
                                   unemb_t.fmt == k::kStrataFmtS6 || unemb_t.fmt == k::kStrataFmtS8) &&
                                  L.s_xq_g64 != nullptr && (((int) unemb_t.cols() & 255) == 0);
            auto run_unemb_rows = [&L, unemb_t, unemb_sk](const uint8_t* wptr, int rows, int rows_tot, const float* x,
                                                          float* logits_out, int m, void* st) {
                const int cols = (int) unemb_t.cols();
                if (unemb_sk) {
                    k::strata_quantize_q8_1_g64(x, m, cols, L.s_xq_g64, st);
                    k::strata_linear_sk_q8(unemb_t.fmt, wptr, rows, cols, L.s_xq_g64, logits_out, m, st);
                } else {
                    k::strata_linear_decode(unemb_t.fmt, wptr, rows, rows_tot, cols, x, logits_out, m, L.xq_s8_dev,
                                            L.xsc_dev, st);
                }
            };
            auto run_unemb_m1 = [run_unemb_rows](const uint8_t* wptr, int rows, int rows_tot, const float* x,
                                                 float* logits_out, void* st) {
                run_unemb_rows(wptr, rows, rows_tot, x, logits_out, 1, st);
            };
            L.dspark.bind_target(
                [&L, emb_t, emb_n](int32_t tok, float* dst, void* st) {
                    *L.h_dspark_tok = tok;
                    strata::gpu::copy_async(L.b_tok_ids, L.h_dspark_tok, 4, st);
                    k::strata_embed_lookup(emb_t.fmt, emb_t.dev_ptr, L.V_pad, L.D, L.b_tok_ids, L.b_raw_emb, 1, st);
                    k::embed_norm_rows(L.b_raw_emb, emb_n, nullptr, nullptr, dst, 1, L.D, L.eps, st);
                },
                [run_unemb_m1, unemb_t](const float* x, float* logits_out, int V_un, void* st) {
                    run_unemb_m1(unemb_t.dev_ptr, V_un, (int) unemb_t.rows(), x, logits_out, st);
                });
            L.dspark.bind_target_rows(
                [run_unemb_rows, unemb_t](const float* x, float* logits_out, int rows, int V_un, void* st) {
                    run_unemb_rows(unemb_t.dev_ptr, V_un, (int) unemb_t.rows(), x, logits_out, rows, st);
                });
            // Optional dynamic shortlist for row-contiguous .strata unembed heads (S2_K..S8_K, BF16, F32).
            size_t unemb_rb = 0;
            const int64_t ucols = unemb_t.cols();
            switch (unemb_t.fmt) {
                case k::kStrataFmtF32: unemb_rb = (size_t) ucols * 4; break;
                case k::kStrataFmtBf16: unemb_rb = (size_t) ucols * 2; break;
                case k::kStrataFmtS2: unemb_rb = (size_t) (ucols / 256) * sk::superblock_bytes(sk::SkCode::S2_K); break;
                case k::kStrataFmtS3: unemb_rb = (size_t) (ucols / 256) * sk::superblock_bytes(sk::SkCode::S3_K); break;
                case k::kStrataFmtS4: unemb_rb = (size_t) (ucols / 256) * sk::superblock_bytes(sk::SkCode::S4_K); break;
                case k::kStrataFmtS5: unemb_rb = (size_t) (ucols / 256) * sk::superblock_bytes(sk::SkCode::S5_K); break;
                case k::kStrataFmtS6: unemb_rb = (size_t) (ucols / 256) * sk::superblock_bytes(sk::SkCode::S6_K); break;
                case k::kStrataFmtS8: unemb_rb = (size_t) (ucols / 256) * sk::superblock_bytes(sk::SkCode::S8_K); break;
                default: break;
            }
            if (unemb_rb > 0 && unemb_t.dev_ptr != nullptr) {
                auto sl = std::make_unique<DraftShortlist>();
                std::string sl_err;
                if (sl->init(L.V_un, unemb_t.dev_ptr, unemb_rb, cs_, "xestrata dspark", sl_err)) {
                    (void) strata::gpu::memset(L.b_cur, 0, (size_t) L.D * sizeof(float));
                    const int sl_rows = (int) sl->count();
                    const uint8_t* sl_ptr = sl->rows();
                    const bool on = sl->choose(
                        [&L, run_unemb_m1, sl_ptr, sl_rows](float* out_l, void* st) {
                            run_unemb_m1(sl_ptr, sl_rows, sl_rows, L.b_cur, out_l, st);
                        },
                        [&L, run_unemb_m1, unemb_t](float* out_l, void* st) {
                            run_unemb_m1(unemb_t.dev_ptr, L.V_un, (int) unemb_t.rows(), L.b_cur, out_l, st);
                        },
                        L.b_logits, cs_, "xestrata dspark");
                    if (on) {
                        L.dspark_shortlist = std::move(sl);
                        L.dspark.bind_shortlist(
                            L.dspark_shortlist.get(), unemb_t.dev_ptr,
                            [&L, run_unemb_m1](const float* x, float* logits_out, int sl_cap, void* st) {
                                run_unemb_m1(L.dspark_shortlist->rows(), sl_cap, sl_cap, x, logits_out, st);
                            });
                    }
                }
            }
        }
        std::fprintf(stderr, "xestrata (inkling2_loop): loaded %s (%s) | VRAM experts=%d/%zu (%.2f GiB), Host=%d, "
                             "DSpark=%d (folded=%d), sk_isa=%s\n",
                     L.is_yskn ? ".yskn" : ".strata", L.build_label.c_str(), L.n_vram_experts, n_total,
                     (double) vram_acc / 1073741824.0, L.n_host_experts, (int) L.dspark.loaded(),
                     (int) L.dspark.folded_head(), sk::active_sk_isa());
        if (L.n_host_experts > 0 && pool_ != nullptr) {
            if (const std::string where = pool_->placement_line(); !where.empty())
                std::fprintf(stderr, "xestrata (inkling2_loop): %s\n", where.c_str());
        }
    } else {
        // ---- GGUF routed experts through PlainModel's shared ExpertCache + FileExpertSource/Arena + ExpertPool ----
        lb_ = 0;
        le_ = spec_.n_layer;
        nkv_ = L.NKV;
        if (!preflight_helpers({}, err)) return false;
        if (opt_.vram_experts_gb >= 0.0 && opt_.expert_slots < 0) {
            // Translate explicit --vram-experts-gb into an upper bound on free VRAM seen by open_experts.
            opt_.vram_free_mib = (int64_t) std::llround(opt_.vram_experts_gb * 1024.0) + 512;
        }
        if (!open_experts(err)) return false;
        // Mark SiTU activation parameters on every MoE layer in expert_layout() so MoeWindow, native_expert_grouped,
        // native_gu_rows (CPU), and prompt_routed (moe_mmq) all use SiTU automatically!
        auto lay_copy = k::cpu::expert_layout();
        for (auto& f : lay_copy.fmt) {
            f.act = k::kActSitu;
            f.situ_beta = (float) spec_.situ_beta;
            f.situ_linear_beta = (float) spec_.situ_linear_beta;
        }
        k::cpu::expert_layout_set(lay_copy);

        // Determine if all MoE layers use SiTU on native NVFP4 (40) / Q8_0 (8) weights.
        bool all_f32_situ = !lay_copy.fmt.empty();
        for (const auto& f : lay_copy.fmt) {
            const int eff_up = f.up_type >= 0 ? f.up_type : f.gu_type;
            if (f.act != k::kActSitu || (f.gu_type != 40 && f.gu_type != 8) ||
                (eff_up != 40 && eff_up != 8) || (f.d_type != 40 && f.d_type != 8)) {
                all_f32_situ = false;
                break;
            }
        }
        L.gguf_f32_situ = all_f32_situ;

        // If no explicit --expert-profile was provided, fill VRAM tier in 3x loop-weighted core-first priority!
        if (opt_.profile.empty()) {
            std::vector<std::pair<int64_t, int32_t>> core_first;
            core_first.reserve((size_t) L.n_phys * (size_t) L.E);
            for (int l = L.core_start; l < L.core_end; ++l)
                for (int e = 0; e < L.E; ++e) core_first.emplace_back(l, e);
            for (int l = 0; l < L.core_start; ++l)
                for (int e = 0; e < L.E; ++e) core_first.emplace_back(l, e);
            for (int l = L.core_end; l < L.n_phys; ++l)
                for (int e = 0; e < L.E; ++e) core_first.emplace_back(l, e);
            // Re-fill slots cleanly with core layers prioritized when not all experts fit in VRAM.
            if (!tier_whole_) {
                for (auto& r : res_) r = -1;
                for (auto& fv : free_) fv.clear();
                for (int64_t s = cache_.slots() - 1; s >= 0; --s) free_[(size_t) slot_layer_[(size_t) s]].push_back((int32_t) s);
                int64_t filled = 0;
                if (!fill_tier(core_first, filled, err)) return false;
                prior_.clear();
                prior_.reserve(core_first.size());
                for (const auto& p : core_first) prior_.emplace_back((int32_t) p.first, p.second);
            }
        }
        finish_experts();
        if (!open_helpers(err)) return false;

        // Allocate compact GGUF decode MoE buffers for direct native_expert_grouped / gguf_moe_*_f32 + CPU fallback.
        const int max_dec_t = L.gguf_f32_situ ? L.max_batch : std::max(16, opt_.max_t);
        const int max_dec_entries = max_dec_t * L.K;
        L.gguf_dec_max_entries = max_dec_entries;
        const size_t exp_scratch_b = std::max(
            k::native_expert_scratch_bytes(max_dec_entries, L.FF),
            L.gguf_f32_situ ? (size_t) max_dec_entries * (size_t) L.FF * sizeof(float) : (size_t) 0);
        L.d_exp_scratch = L.dalloc<uint8_t>(exp_scratch_b);
        L.d_exp_parts = L.dalloc<float>((size_t) max_dec_entries * (size_t) L.D);
        L.d_grp_ptr = L.dalloc<const uint8_t*>((size_t) max_dec_entries);
        L.d_grp_start = L.dalloc<int32_t>((size_t) max_dec_entries + 1u);
        L.d_n_groups = L.dalloc<int32_t>(1);
        L.d_ent_tok = L.dalloc<int32_t>((size_t) max_dec_entries);
        L.d_ent_dst = L.dalloc<int32_t>((size_t) max_dec_entries);
        L.h_res_topk = L.halloc<int32_t>((size_t) max_dec_entries);
        L.h_res_topkw = L.halloc<float>((size_t) max_dec_entries);
        L.h_res_xin = L.halloc<float>((size_t) max_dec_t * (size_t) L.D);
        L.h_res_parts = L.halloc<float>((size_t) max_dec_entries * (size_t) L.D);
        L.d_helper_tok = L.dalloc<float>((size_t) max_dec_t * (size_t) L.D);
        L.h_helper_tok = L.halloc<float>((size_t) max_dec_t * (size_t) L.D);
        L.d_topk_w_masked = L.dalloc<float>((size_t) max_dec_entries);
        L.h_topk_w_masked = L.halloc<float>((size_t) max_dec_entries);
        L.h_grp_ptr_p = L.halloc<const uint8_t*>((size_t) max_dec_entries);
        L.h_grp_start_p = L.halloc<int32_t>((size_t) max_dec_entries + 1u);
        L.h_ent_tok_p = L.halloc<int32_t>((size_t) max_dec_entries);
        L.h_ent_dst_p = L.halloc<int32_t>((size_t) max_dec_entries);
        L.h_ng_p = L.halloc<int32_t>(1);
        L.h_cpu_nact.resize((size_t) max_dec_t * k::cpu::kNativeActBytes);
        L.g_moe_cnt.assign((size_t) L.E, 0);
        L.g_moe_head.assign((size_t) L.E, -1);
        L.g_moe_next.assign((size_t) max_dec_entries, -1);
        if (!L.d_exp_scratch || !L.d_exp_parts || !L.d_grp_ptr || !L.d_grp_start || !L.d_n_groups ||
            !L.d_ent_tok || !L.d_ent_dst || !L.h_res_topk || !L.h_res_topkw || !L.h_res_xin || !L.h_res_parts ||
            !L.d_helper_tok || !L.h_helper_tok || !L.d_topk_w_masked || !L.h_topk_w_masked ||
            !L.h_grp_ptr_p || !L.h_grp_start_p || !L.h_ent_tok_p || !L.h_ent_dst_p || !L.h_ng_p) {
            err = "plain loop: no memory for GGUF decode MoE buffers";
            return false;
        }
        if (L.gguf_f32_situ) {
            L.s_moe_pairs = L.dalloc<int32_t>(MB * (size_t) L.K);
            L.h_s_pairs = L.halloc<int32_t>(MB * (size_t) L.K);
            L.s_dq_gu = L.dalloc<uint16_t>((size_t) (2 * L.FF) * (size_t) L.D);
            L.s_dq_dn = L.dalloc<uint16_t>((size_t) L.D * (size_t) L.FF);
            L.s_ex_x16 = L.dalloc<uint16_t>(MB * (size_t) L.D);
            L.s_ex_h16 = L.dalloc<uint16_t>(MB * (size_t) L.FF);
            L.s_ex_ygu = L.dalloc<float>(MB * (size_t) (2 * L.FF));
            L.s_ex_ydn = L.dalloc<float>(MB * (size_t) L.D);
            if (!L.s_moe_pairs || !L.h_s_pairs || !L.s_dq_gu || !L.s_dq_dn ||
                !L.s_ex_x16 || !L.s_ex_h16 || !L.s_ex_ygu || !L.s_ex_ydn) {
                err = "plain loop: no VRAM for GGUF SiTU MoE FP16 scratch";
                return false;
            }
        }
        // Device residency table & plan buffer for zero-host-sync GPU-side decode MoE when all experts are in VRAM.
        if (cache_.slots() > 0 && cache_.device_slot(0) != nullptr &&
            res_.size() == (size_t) L.n_phys * (size_t) L.E) {
            const int64_t capx = std::min<int64_t>(256, std::min<int64_t>((int64_t) 16 * L.K, L.gguf_dec_max_entries));
            const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            const int64_t plan_i32 = ptr_off + 4 * capx + capx + 16;
            L.d_res_table = L.dalloc<int32_t>(res_.size());
            L.d_res_plan = L.dalloc<int32_t>((size_t) plan_i32);
            L.d_res_skip = L.dalloc<uint32_t>(1);
            bool ok_res = L.d_res_table != nullptr && L.d_res_plan != nullptr && L.d_res_skip != nullptr &&
                          strata::gpu::copy(L.d_res_table, res_.data(), res_.size() * 4);
            if (ok_res && cache_.slot_offsets() != nullptr) {
                L.d_slot_off = L.dalloc<uint64_t>((size_t) cache_.slots());
                ok_res = L.d_slot_off != nullptr &&
                         strata::gpu::copy(L.d_slot_off, cache_.slot_offsets(),
                                           (size_t) cache_.slots() * sizeof(uint64_t));
            }
            if (ok_res) {
                L.res_plan_capx = capx;
                L.res_shadow = res_;
                L.all_gguf_resident = true;
                for (int32_t r : res_) {
                    if (r < 0) { L.all_gguf_resident = false; break; }
                }
            }
        }
    }

    // Precompute per-visit Attention-Residual block counts & QSA indices once for stateless segment capture/replay.
    L.visit_meta.clear();
    L.visit_meta.reserve((size_t) L.n_visits);
    {
        int n_blocks = 0;
        int prelude_n_blocks = 0;
        int visit = 0;
        auto push_visit = [&](int ip, bool has_msgs, bool save_prelude, bool start_next_pass, int bank_n) {
            LoopState::VisitMeta vm;
            vm.ip = ip;
            vm.visit = visit;
            vm.has_msgs = has_msgs;
            vm.save_prelude = save_prelude;
            vm.start_next_pass = start_next_pass;
            vm.prelude_n_blocks = prelude_n_blocks;
            vm.bank_n = bank_n;
            vm.n_blocks_pre = n_blocks;
            if (ip % L.block_size == 0) ++n_blocks;
            vm.n_blocks_post = n_blocks;
            vm.qsa_f = (L.qsa.loaded && !spec_.layer_swa(ip)) ? L.qsa.fidx_of_visit[(size_t) visit] : -1;
            L.visit_meta.push_back(vm);
            ++visit;
        };
        for (int ip = 0; ip < L.core_start; ++ip) push_visit(ip, false, false, false, 0);
        prelude_n_blocks = n_blocks;
        for (int p_idx = 0; p_idx < L.num_passes; ++p_idx) {
            int bank_n = 0;
            if (p_idx > 0) {
                bank_n = n_blocks - (prelude_n_blocks + 1);
                n_blocks = prelude_n_blocks;
            }
            for (int ip = L.core_start; ip < L.core_end; ++ip) {
                const bool first_core = (ip == L.core_start);
                push_visit(ip, p_idx > 0, p_idx == 0 && first_core, p_idx > 0 && first_core, bank_n);
            }
        }
        for (int ip = L.core_end; ip < L.n_phys; ++ip) push_visit(ip, false, false, false, 0);
        L.final_n_blocks = n_blocks;
    }
    L.cached_graph_epoch = graph_epoch();

    // Warm up device kernel modules during load so one-time driver JIT/module load is not charged to the first prompt.
    if (L.b_raw_emb && L.b_cur && L.b_wo && L.b_slot_ids && L.b_pos && L.b_q && L.b_r && L.b_sinks && L.b_gate_attn &&
        L.b_attn_out && !L.kv_k.empty() && L.kv_k[0] && L.kv_v[0] && L.rel_proj_pad_dev) {
        const float* emb_n = L.is_strata ? L.s_embed_norm : L.embed_norm_w;
        const int wm = std::min(L.max_batch, 2);
        strata::gpu::memset_async(L.b_tok_ids, 0, (size_t) wm * sizeof(int32_t), cs_);
        strata::gpu::memset_async(L.b_slot_ids, 0, (size_t) wm * sizeof(int32_t), cs_);
        strata::gpu::memset_async(L.b_pos, 0, (size_t) wm * sizeof(int32_t), cs_);
        strata::gpu::memset_async(L.b_raw_emb, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
        strata::gpu::memset_async(L.b_wo, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
        if (L.s_moe_yp) {
            strata::gpu::memset_async(L.s_moe_yp, 0, (size_t) wm * (size_t) L.K * (size_t) L.D * sizeof(float), cs_);
        }
        strata::gpu::memset_async(L.kv_k[0], 0, (size_t) wm * (size_t) kv_dim * sizeof(uint16_t), cs_);
        strata::gpu::memset_async(L.kv_v[0], 0, (size_t) wm * (size_t) kv_dim * sizeof(uint16_t), cs_);
        if (L.is_rad) {
            iqr::embed_lookup(L.rad_embed, L.b_tok_ids, 1, L.b_raw_emb, L.D, cs_);
        } else if (L.is_strata && L.s_embed != nullptr) {
            k::strata_embed_lookup(L.s_embed->fmt, L.s_embed->dev_ptr, L.V_pad, L.D, L.b_tok_ids, L.b_raw_emb, 1, cs_);
        }
        if (emb_n != nullptr) {
            k::embed_norm_rows(L.b_raw_emb, emb_n, nullptr, nullptr, L.b_cur, 1, L.D, L.eps, cs_);
        } else {
            strata::gpu::memset_async(L.b_cur, 0, (size_t) L.D * sizeof(float), cs_);
        }
        k::add_inplace(L.b_cur, L.b_wo, std::min(L.D, 64), cs_);
        strata::gpu::memset_async(L.b_q, 0, (size_t) wm * (size_t) (L.NH * L.HD) * sizeof(float), cs_);
        strata::gpu::memset_async(L.b_r, 0, (size_t) wm * (size_t) (L.NH * L.d_rel) * sizeof(float), cs_);
        strata::gpu::memset_async(L.b_sinks, 0, (size_t) wm * (size_t) L.NH * sizeof(float), cs_);
        strata::gpu::memset_async(L.b_gate_attn, 0, (size_t) wm * (size_t) (L.NH * L.HD) * sizeof(float), cs_);
        strata::gpu::memset_async(L.b_k_raw, 0, (size_t) wm * (size_t) kv_dim * sizeof(float), cs_);
        strata::gpu::memset_async(L.b_v_raw, 0, (size_t) wm * (size_t) kv_dim * sizeof(float), cs_);
        k::RelPosAttnShape wsh{};
        wsh.n_head = L.NH;
        wsh.n_head_kv = L.NKV;
        wsh.head_dim = L.HD;
        wsh.d_rel = L.d_rel;
        wsh.rel_extent = L.rel_extent;
        wsh.is_swa = spec_.layer_swa(0) ? 1 : 0;
        wsh.swa_win = L.swa_win;
        wsh.kv_stride = L.visit_kv_stride[0];
        k::relpos_sink_gqa_attn(L.b_q, L.b_r, L.rel_proj_pad_dev, L.b_sinks, L.b_gate_attn, L.kv_k[0], L.kv_v[0],
                                L.b_slot_ids, L.b_pos, L.b_attn_out, 1, wsh, cs_);
        if (wm >= 2) {
            k::relpos_sink_gqa_attn(L.b_q, L.b_r, L.rel_proj_pad_dev, L.b_sinks, L.b_gate_attn, L.kv_k[0], L.kv_v[0],
                                    L.b_slot_ids, L.b_pos, L.b_attn_out, 2, wsh, cs_);
        }
        if (L.is_rad && !L.slayers.empty() && L.rad_moe_scratch != nullptr) {
            // Warm the IQR trunk GEMM, the head and the grouped MoE so their module load is not charged to the first
            // prompt.  Inputs are zeroed; the outputs are discarded.
            const auto& sl0 = L.slayers[0];
            strata::gpu::memset_async(L.b_in3, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
            loop_linear_strata(L, *sl0.wq, L.b_in3, L.b_q, wm, -1, cs_);
            strata::gpu::memset_async(L.b_mlp_in, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
            loop_linear_strata(L, *sl0.wrouter, L.b_mlp_in, L.b_r_logits, wm, -1, cs_);
            strata::gpu::memset_async(L.b_topk_idx, 0, (size_t) wm * (size_t) L.K * sizeof(int32_t), cs_);
            strata::gpu::memset_async(L.b_topk_w, 0, (size_t) wm * (size_t) L.K * sizeof(float), cs_);
            loop_run_moe_rad(L, 0, wm, L.K, nullptr, cs_);
            strata::gpu::memset_async(L.b_h_norm, 0, (size_t) L.D * sizeof(float), cs_);
            loop_linear_strata(L, *L.s_unembed, L.b_h_norm, L.b_logits, 1, L.V_un, cs_);
        }
        if (L.is_strata && !L.is_rad && !L.slayers.empty()) {
            strata::gpu::memset_async(L.b_wo_raw, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
            strata::gpu::memset_async(L.b_wo, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
            strata::gpu::memset_async(L.b_mlp_in, 0, (size_t) wm * (size_t) L.D * sizeof(float), cs_);
            strata::gpu::memset_async(L.b_r_logits, 0, (size_t) wm * (size_t) L.E * sizeof(float), cs_);
            const auto& sl0 = L.slayers[0];
            if (wm >= 2 && L.D >= 64) {
                k::strata_linear_decode(k::kStrataFmtF32, reinterpret_cast<const uint8_t*>(L.b_cur), 16, 16, 64,
                                        L.b_wo, L.b_r_logits, 2, L.xq_s8_dev, L.xsc_dev, cs_);
            }
            if (L.xq_s8_dev && L.xsc_dev && sl0.wk && sl0.wk->fmt == k::kStrataFmtQ8Row && L.max_batch >= 9) {
                strata::gpu::memset_async(L.b_in3, 0, 9u * (size_t) L.D * sizeof(float), cs_);
                k::strata_quantize_x_q8(L.b_in3, 9, L.D, L.xq_s8_dev, L.xsc_dev, cs_);
                k::strata_linear_q8row_prequant(sl0.wk->dev_ptr, 16, (int) sl0.wk->rows(), L.D, L.xq_s8_dev, L.xsc_dev,
                                                L.b_k_raw, 9, cs_);
            }
            if (L.s_xq_g64 && L.D >= 64) {
                k::strata_quantize_q8_1_g64(L.b_mlp_in, 1, L.D, L.s_xq_g64, cs_);
                if (L.s_unembed && (L.s_unembed->fmt == k::kStrataFmtS2 || L.s_unembed->fmt == k::kStrataFmtS3 ||
                                    L.s_unembed->fmt == k::kStrataFmtS4 || L.s_unembed->fmt == k::kStrataFmtS5 ||
                                    L.s_unembed->fmt == k::kStrataFmtS6 || L.s_unembed->fmt == k::kStrataFmtS8) &&
                    ((int) L.s_unembed->cols() == L.D) && ((L.D & 255) == 0)) {
                    k::strata_linear_sk_q8(L.s_unembed->fmt, L.s_unembed->dev_ptr, 64, L.D, L.s_xq_g64, L.b_logits, 1,
                                           cs_);
                }
                if (L.d_ed && L.s_hq_g64 && L.s_moe_tile_exp && L.s_moe_yp && L.s_moe_h && (L.D & 255) == 0 &&
                    (L.FF & 63) == 0 && !L.layer_all_sk.empty() && L.layer_all_sk[0]) {
                    strata::gpu::memset_async(L.b_topk_idx, 0, (size_t) L.K * sizeof(int32_t), cs_);
                    strata::gpu::memset_async(L.b_topk_w, 0, (size_t) L.K * sizeof(float), cs_);
                    k::strata_moe_plan_tiles(L.b_topk_idx, 1, L.E, 4, L.s_moe_tile_exp, L.s_moe_tile_off,
                                             L.s_moe_tile_cnt, L.s_moe_pairs, L.s_moe_n_tiles, cs_);
                    k::strata_moe_gu_situ_q8(L.d_ed, L.b_mlp_in, L.s_xq_g64, L.s_moe_tile_exp, L.s_moe_tile_off,
                                             L.s_moe_tile_cnt, L.s_moe_pairs, L.s_moe_n_tiles, 1, 4, L.D, L.FF, L.K,
                                             (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta,
                                             L.s_moe_h, L.s_hq_g64, cs_, /*all_sk=*/true);
                    k::strata_moe_down_q8(L.d_ed, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                          L.s_moe_pairs, L.s_moe_n_tiles, 1, 4, L.D, L.FF, L.s_moe_h, L.s_hq_g64,
                                          L.s_moe_yp, cs_, /*all_sk=*/true);
                    k::strata_moe_sf4_mx8_gu(L.d_ed, L.b_mlp_in, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                             L.s_moe_pairs, L.s_moe_n_tiles, 1, L.D, L.FF, L.K,
                                             (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta,
                                             L.s_moe_h, L.s_hq_g64, cs_);
                    k::strata_moe_sf4_mx8_dn(L.d_ed, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                             L.s_moe_pairs, L.s_moe_n_tiles, 1, L.D, L.FF, L.s_moe_h, L.s_moe_yp,
                                             /*apply_topk_w=*/true, cs_);
                }
            }
            if (wm >= 2 && L.static_sconv_dev && L.HD <= 256 && !L.strata_q_clip.empty() && L.strata_q_clip[0] &&
                L.strata_r_clip[0] && sl0.router_bias && sl0.mlp_norm && sl0.mlp_res_q) {
                k::post_qkv_fused_multi(L.b_q, L.strata_q_clip[0], L.b_r, L.strata_r_clip[0], L.b_k_raw, L.b_v_raw,
                                        L.static_sconv_dev + L.sconv_k_off, L.static_sconv_dev + L.sconv_v_off,
                                        nullptr, nullptr, L.sc_hist_k[0], L.sc_hist_v[0], L.kv_k[0], L.kv_v[0],
                                        L.b_slot_ids, L.b_pos, 2, L.NH, L.NKV, L.HD, L.d_rel, (float) spec_.qk_clip,
                                        (float) spec_.relative_clip, (int) spec_.log_scale_floor,
                                        (float) spec_.log_scale_alpha, L.eps, true, L.swa_win, L.visit_kv_stride[0],
                                        cs_);
                k::sconv4_res_or_block_multi(L.b_wo_raw, L.static_sconv_dev + L.sconv_attn_off, L.sc_hist_attn[0],
                                             L.b_slot_ids, L.b_cur, nullptr, 2, L.D, false, cs_);
                k::attn_res_mix_norm(L.b_blocks, L.b_cur, sl0.mlp_res_q, sl0.mlp_norm, L.b_mlp_in, 0,
                                     L.max_batch * L.D, 2, L.D, L.eps, cs_);
                k::router_sigmoid_bias_topk(L.b_r_logits, sl0.router_bias, L.b_topk_idx, L.b_topk_w, 2, L.E, L.K,
                                            (float) spec_.expert_weights_scale, cs_);
                if (L.s_moe_yp) {
                    k::moe_reduce_sconv4_add_multi(L.s_moe_yp, L.static_sconv_dev + L.sconv_mlp_off, L.sc_hist_mlp[0],
                                                   L.b_slot_ids, L.b_cur, 2, L.D, L.K, cs_);
                }
            }
        }
        strata::gpu::memset_async(L.kv_k[0], 0, (size_t) wm * (size_t) kv_dim * sizeof(uint16_t), cs_);
        strata::gpu::memset_async(L.kv_v[0], 0, (size_t) wm * (size_t) kv_dim * sizeof(uint16_t), cs_);
    }

    if (!loop_reset(err)) return false;
    return true;
}

bool PlainModel::loop_reset(std::string& err) {
    LoopState& L = *loop_;
    const int kv_dim = L.NKV * L.HD;
    const size_t sc_kv_bytes = (size_t) L.total_slots * (size_t) (L.sconv_k - 1) * (size_t) kv_dim * 4;
    const size_t sc_d_bytes = (size_t) L.total_slots * (size_t) (L.sconv_k - 1) * (size_t) L.D * 4;
    for (int v = 0; v < L.n_visits; ++v) {
        strata::gpu::memset_async(L.sc_hist_k[(size_t) v], 0, sc_kv_bytes, cs_);
        strata::gpu::memset_async(L.sc_hist_v[(size_t) v], 0, sc_kv_bytes, cs_);
        strata::gpu::memset_async(L.sc_hist_attn[(size_t) v], 0, sc_d_bytes, cs_);
        strata::gpu::memset_async(L.sc_hist_mlp[(size_t) v], 0, sc_d_bytes, cs_);
    }
    if (L.qsa.loaded) {
        strata::gpu::memset_async(L.qsa.tail, 0,
                                  (size_t) L.total_slots * (size_t) L.qsa.n_full * (size_t) L.qsa.idx_block *
                                      (size_t) L.qsa.n_embd * 4, cs_);
        if (L.qsa.twindex && L.qsa.twindex->ready()) L.qsa.twindex->reset_all(cs_);
    }
    if (L.dspark.loaded()) {
        for (int s = 0; s < L.total_slots; ++s) L.dspark.reset_slot(s);
    }
    if (L.elastic_kv && L.elastic_kv->enabled()) L.elastic_kv->reset_all();
    if (L.d_ced_active_dec != nullptr) strata::gpu::memset_async(L.d_ced_active_dec, 0, sizeof(uint32_t), cs_);
    L.ced_dec_token_visits = 0;
    L.pending_tok = -1;
    L.pending_pos = 0;
    L.pending_drafts.clear();
    L.pending_draft_dists.clear();
    L.last_ver_slot = -1;
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain loop: reset: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

namespace {

void loop_linear_gguf(PlainModel::LoopState& L, const void* w_data, int w_type, int n_in, int n_out, const float* X,
                      float* Y, int M, int N_override, strata::gpu::Stream cs, bool q8_ready = false,
                      bool x16_ready = false) {
    const int N = N_override > 0 ? N_override : n_out;
    if (w_type == kF32) {
        if (M >= 16) {
            k::strata_linear_decode(k::kStrataFmtF32, static_cast<const uint8_t*>(w_data), N, n_out, n_in, X, Y, M,
                                    nullptr, nullptr, cs);
            return;
        }
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mm = std::min(8, M - m0);
            k::f32_gemv_fp32_mmvf_multi(X + (size_t) m0 * (size_t) n_in, n_in, static_cast<const float*>(w_data),
                                        Y + (size_t) m0 * (size_t) N, N, n_in, N, mm, cs);
        }
        return;
    }
    if (M >= 16) {
        if (!x16_ready) k::f32_to_f16_bulk(X, L.x16_dev, (int64_t) M * n_in, cs);
        L.gemm.native(L.x16_dev, w_type, w_data, Y, M, N, n_in, N);
        return;
    }
    if (w_type == kBF16) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mm = std::min(8, M - m0);
            k::bf16_gemv_fp32_mmvf_multi(X + (size_t) m0 * (size_t) n_in, n_in, static_cast<const uint16_t*>(w_data),
                                         Y + (size_t) m0 * (size_t) N, N, n_in, N, mm, cs);
        }
    } else if (w_type == k::kNativeQ8Rows || w_type == 8) {
        k::gguf_linear_q8_0_f32(w_type, w_data, N, n_in, X, Y, M, cs);
    } else {
        if (!q8_ready) k::quantize_q8_1(X, L.b_xq8, n_in, M, k::Q81Rule::Decode, cs);
        k::native_mmvq(w_type, w_data, L.b_xq8, Y, n_in, N, M, cs);
    }
}

bool is_sk_fmt(int32_t fmt) noexcept {
    return fmt == k::kStrataFmtS2 || fmt == k::kStrataFmtS3 || fmt == k::kStrataFmtS4 || fmt == k::kStrataFmtS5 ||
           fmt == k::kStrataFmtS6 || fmt == k::kStrataFmtS8;
}

void loop_linear_strata(PlainModel::LoopState& L, const art::StrataTensorMeta& ti, const float* X, float* Y, int M,
                        int N_override, strata::gpu::Stream cs, bool q8_ready, bool x16_ready, LoopIqrInput* prepared) {
    const int N = N_override > 0 ? N_override : (int) ti.rows();
    const int N_tot = (int) ti.rows();
    const int K = (int) ti.cols();
    // A .rad IQR matrix: dev_ptr is the WeightDev descriptor. An unrotated int8 head uses FP32 dot products
    // or shared Gemm; a rotated matrix uses fwht128 int8 inputs and the shared iqr::gemm.
    if (ti.fmt == kRadFmtIqr) {
        const auto* w = reinterpret_cast<const iqr::WeightDev*>(ti.dev_ptr);
        if (w->form.kind == iqr::Kind::SignedI8 && !w->form.rotated) {
            if (loop_linear_gemm_enabled() && M >= 32 && N == w->rows &&
                L.gemm.iqr_signed_i8(*w, {const_cast<float*>(X), M, K, K, prefill::ActDtype::FP32},
                                     {Y, M, N, N, prefill::ActDtype::FP32},
                                     {L.x16_dev, M, K, K, prefill::ActDtype::FP16})) return;
            iqr::logits_i8(*w, X, K, M, Y, N, cs);
            return;
        }
        if (!prepared || prepared->source != X || prepared->cols != K || !loop_linear_gemm_enabled()) {
            iqr::had_quant_act_i8(X, K, M, K, L.rad_lin_xq, L.rad_lin_xs, iqr::ActScaleMode::Group128, cs);
            if (prepared) *prepared = {X, K};
        }
        iqr::gemm(*w, L.rad_lin_xq, L.rad_lin_xs, M, Y, N, cs);
        return;
    }
    const int x16_min_m = (ti.fmt == k::kStrataFmtBf16) ? 16 : 32;
    if (M >= x16_min_m && k::f16_matrix_engines()) {
        if (!x16_ready) k::f32_to_f16_bulk(X, L.x16_dev, (int64_t) M * K, cs);
        const int raw_tn = (int) std::min<int64_t>(N, L.gemm_scratch_elems / std::max(1, K));
        const int tile_n = std::max(1, raw_tn >= 64 ? (raw_tn & ~63) : raw_tn);
        for (int n0 = 0; n0 < N; n0 += tile_n) {
            const int nc = std::min(tile_n, N - n0);
            k::strata_dequant_dense_f16(ti.fmt, ti.dev_ptr, n0, nc, K, N_tot, L.gemm_scratch, cs);
            L.gemm.f16(L.x16_dev, L.gemm_scratch, Y + n0, M, nc, K, N);
        }
        return;
    }
    if (ti.fmt == k::kStrataFmtQ8Row && q8_ready) {
        k::strata_linear_q8row_prequant(ti.dev_ptr, N, N_tot, K, L.xq_s8_dev, L.xsc_dev, Y, M, cs);
        return;
    }
    if (is_sk_fmt(ti.fmt) && L.s_xq_g64 != nullptr && (K & 255) == 0) {
        k::strata_quantize_q8_1_g64(X, M, K, L.s_xq_g64, cs);
        k::strata_linear_sk_q8(ti.fmt, ti.dev_ptr, N, K, L.s_xq_g64, Y, M, cs);
        return;
    }
    k::strata_linear_decode(ti.fmt, ti.dev_ptr, N, N_tot, K, X, Y, M, L.xq_s8_dev, L.xsc_dev, cs);
}

void loop_run_moe_strata(PlainModel::LoopState& L, int ip, int M, int k_used, k::cpu::ExpertPool* pool,
                         strata::gpu::Stream cs, double* cpu_ms_acc = nullptr, bool skip_reduce = false) {
    const int P = M * k_used;
    const int32_t* ced_idx = (L.ced_theta > 0.0f) ? L.b_topk_idx : nullptr;
    const k::StrataExpertDev* ex_layer = L.d_ed + (size_t) ip * (size_t) L.E;
    const k::StrataExpertDev* h_layer = L.h_ed.data() + (size_t) ip * (size_t) L.E;
    const bool single_tok = (M == 1);
    const bool layer_host = (!L.layer_has_host.empty() && L.layer_has_host[(size_t) ip] != 0);

    const bool all_sk_layer = (!L.layer_all_sk.empty() && L.layer_all_sk[(size_t) ip] != 0);
    const bool has_sf4_layer = (!L.layer_has_sf4_mx8.empty() && L.layer_has_sf4_mx8[(size_t) ip] != 0);
    const bool all_sf4_layer = (!L.layer_all_sf4_mx8.empty() && L.layer_all_sf4_mx8[(size_t) ip] != 0);

    // Pure SF4/MX8 VRAM-resident layers (e.g. .yskn v2 NVFP4 experts): skip Q8_1_G64 quantization altogether.
    // On MMA/WMMA devices use zero-sync FP16 matrix-engine tiles for prefill; on XMX-only devices fall through to
    // host-binned dequant + prefill::Gemm::f16 for M >= 32; for decode (M < 32) or non-matrix devices run tiled SF4/MX8.
    if (!layer_host && all_sf4_layer) {
        if (M >= 32 && L.s_sf4_tc_ready) {
            const int tile_m = (M >= 128) ? 64 : (M >= 64 ? 32 : 16);
            const int max_tiles = std::min(P, L.E + (P - 1) / tile_m);
            k::strata_moe_plan_tiles(L.b_topk_idx, P, L.E, tile_m, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, cs);
            k::strata_moe_sf4_mx8_gu(ex_layer, L.b_mlp_in, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, k_used,
                                     (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_moe_h,
                                     nullptr, cs, tile_m);
            k::strata_moe_sf4_mx8_dn(ex_layer, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, L.s_moe_h, L.s_moe_yp,
                                     /*apply_topk_w=*/true, cs, tile_m);
            if (!skip_reduce) k::strata_moe_reduce(L.s_moe_yp, L.b_moe_raw, M, L.D, k_used, cs, ced_idx);
            L.strata_hits += P;
            return;
        }
        if (M < 32 || !k::f16_matrix_engines()) {
            const int tile_m = (M == 1) ? 1 : (M <= 8 ? 2 : 4);
            const int max_tiles = std::min(P, L.E + (P - 1) / tile_m);
            k::strata_moe_plan_tiles(L.b_topk_idx, P, L.E, tile_m, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, cs);
            k::strata_moe_sf4_mx8_gu(ex_layer, L.b_mlp_in, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, k_used,
                                     (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_moe_h,
                                     nullptr, cs, tile_m);
            k::strata_moe_sf4_mx8_dn(ex_layer, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, L.s_moe_h, L.s_moe_yp,
                                     /*apply_topk_w=*/true, cs, tile_m);
            if (!skip_reduce) k::strata_moe_reduce(L.s_moe_yp, L.b_moe_raw, M, L.D, k_used, cs, ced_idx);
            L.strata_hits += P;
            return;
        }
    }

    // Zero-host-sync single-launch heterogeneous S_K INT8 matrix-engine prefill (fused SiTU + Q8_1_G64 epilogue),
    // paired with the tiny SF4/MX8 companion kernel on layers that contain any SF4/MX8 experts.
    if (!layer_host && M >= 32 && L.s_sk_tc_ready && all_sk_layer) {
        const int tile_m = (M >= 128) ? 64 : (M >= 64 ? 32 : 16);
        const int max_tiles = std::min(P, L.E + (P - 1) / tile_m);
        k::strata_quantize_q8_1_g64(L.b_mlp_in, M, L.D, L.s_xq_g64, cs);
        k::strata_moe_plan_tiles(L.b_topk_idx, P, L.E, tile_m, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                 L.s_moe_pairs, L.s_moe_n_tiles, cs);
        k::strata_moe_sk_tc_gu(ex_layer, L.s_xq_g64, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                               L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, tile_m, L.D, L.FF, k_used,
                               (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_hq_g64, cs);
        if (has_sf4_layer) {
            k::strata_moe_sf4_mx8_gu(ex_layer, L.b_mlp_in, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, k_used,
                                     (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_moe_h,
                                     L.s_hq_g64, cs, tile_m);
        }
        k::strata_moe_sk_tc_dn(ex_layer, L.b_topk_w, L.s_hq_g64, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                               L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, tile_m, L.D, L.FF, L.s_moe_yp, cs);
        if (has_sf4_layer) {
            k::strata_moe_sf4_mx8_dn(ex_layer, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, L.s_moe_h, L.s_moe_yp,
                                     /*apply_topk_w=*/true, cs, tile_m);
        }
        if (!skip_reduce) k::strata_moe_reduce(L.s_moe_yp, L.b_moe_raw, M, L.D, k_used, cs, ced_idx);
        L.strata_hits += P;
        return;
    }

    // Shared INT8 matrix-engine grouped prefill (`iq_mmq_grouped` on `kStrataSk` / `kStrataSkPaired`):
    // decodes S_K weights directly in SLM with zero DRAM FP16 expansion across XMX / WMMA / NVIDIA TC.
    if (!layer_host && M >= 32 && L.s_mmq_ready && L.s_mmq_layer_ok[(size_t) ip]) {
        const size_t loff = (size_t) ip * (size_t) L.E;
        k::strata_moe_plan_mmq(L.b_topk_idx, L.d_mmq_gu_slot_of_exp + loff, L.d_mmq_dn_slot_of_exp + loff,
                               L.d_mmq_gu_bkt_of_slot + loff, L.d_mmq_dn_bkt_of_slot + loff, P, L.E, L.s_mmq_gu_bounds,
                               L.s_mmq_dn_bounds, L.s_mmq_gu_slot_of_pair, L.s_mmq_gu_to_dn_row, L.s_mmq_gu_row_exp,
                               L.s_mmq_dn_pairs, L.s_mmq_stats, cs);
        strata::gpu::copy_async(L.h_mmq_stats, L.s_mmq_stats, 24u * sizeof(int32_t), cs);
        k::strata_mmq_quantize_scatter(L.b_mlp_in, L.s_mmq_gu_slot_of_pair, L.s_mmq_xq, L.D, M, k_used, cs);
        strata::gpu::stream_sync(cs);

        const auto& gu_bkts = L.s_mmq_gu_bkts[(size_t) ip];
        for (size_t bi = 0; bi < gu_bkts.size(); ++bi) {
            const int32_t max_r = L.h_mmq_stats[bi];
            const int32_t tot_r = L.h_mmq_stats[6u + bi];
            if (tot_r <= 0 || max_r <= 0) continue;
            const auto& b = gu_bkts[bi];
            k::strata_mmq_grouped_sk(b.code, /*paired=*/false, (int64_t) 2 * L.FF, L.D, b.count, L.s_mmq_xq, P,
                                     L.s_mmq_gu_bounds + b.start, max_r, L.s_mmq_ident, L.s_mmq_ygu,
                                     (int64_t) 2 * L.FF, L.d_mmq_gu_wtab + loff + b.start, tot_r, cs);
        }
        k::strata_moe_situ_invsq_quant_mmq(ex_layer, L.s_mmq_ygu, L.s_mmq_gu_row_exp, L.s_mmq_gu_to_dn_row, P, L.FF,
                                           (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta,
                                           L.s_mmq_hq, cs);
        const auto& dn_bkts = L.s_mmq_dn_bkts[(size_t) ip];
        for (size_t bi = 0; bi < dn_bkts.size(); ++bi) {
            const int32_t max_r = L.h_mmq_stats[12u + bi];
            const int32_t tot_r = L.h_mmq_stats[18u + bi];
            if (tot_r <= 0 || max_r <= 0) continue;
            const auto& b = dn_bkts[bi];
            k::strata_mmq_grouped_sk(b.code, /*paired=*/true, L.D, L.FF, b.count, L.s_mmq_hq, P,
                                     L.s_mmq_dn_bounds + b.start, max_r, L.s_mmq_dn_pairs, L.s_moe_yp, L.D,
                                     L.d_mmq_dn_wtab + loff + b.start, tot_r, cs);
        }
        if (has_sf4_layer) {
            const int tile_m = 64;
            const int max_tiles = std::min(P, L.E + (P - 1) / tile_m);
            k::strata_moe_plan_tiles(L.b_topk_idx, P, L.E, tile_m, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, cs);
            k::strata_moe_sf4_mx8_gu(ex_layer, L.b_mlp_in, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, k_used,
                                     (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_moe_h,
                                     nullptr, cs);
            k::strata_moe_sf4_mx8_dn(ex_layer, nullptr, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, L.s_moe_h, L.s_moe_yp,
                                     /*apply_topk_w=*/false, cs);
        }
        if (!skip_reduce) k::strata_moe_weighted_reduce(L.s_moe_yp, L.b_topk_w, L.b_moe_raw, M, L.D, k_used, cs);
        L.strata_hits += P;
        return;
    }

    const bool can_gpu_tiled = !layer_host && !all_sf4_layer && L.s_xq_g64 != nullptr && L.s_hq_g64 != nullptr &&
                               L.s_moe_tile_exp != nullptr && (L.D & 255) == 0 && (L.FF & 63) == 0;

    if (can_gpu_tiled) {
        const int tile_m = (M == 1) ? 1 : (M <= 8 ? 2 : (M <= 32 ? 4 : 8));
        const int max_tiles = std::min(P, L.E + (P - 1) / tile_m);
        k::strata_quantize_q8_1_g64(L.b_mlp_in, M, L.D, L.s_xq_g64, cs);
        k::strata_moe_plan_tiles(L.b_topk_idx, P, L.E, tile_m, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                 L.s_moe_pairs, L.s_moe_n_tiles, cs);
        k::strata_moe_gu_situ_q8(ex_layer, L.b_mlp_in, L.s_xq_g64, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                 L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, tile_m, L.D, L.FF, k_used,
                                 (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_moe_h,
                                 L.s_hq_g64, cs, all_sk_layer);
        if (all_sk_layer && has_sf4_layer) {
            k::strata_moe_sf4_mx8_gu(ex_layer, L.b_mlp_in, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, k_used,
                                     (float) L.sman.spec.situ_beta, (float) L.sman.spec.situ_linear_beta, L.s_moe_h,
                                     L.s_hq_g64, cs);
        }
        k::strata_moe_down_q8(ex_layer, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt, L.s_moe_pairs,
                              L.s_moe_n_tiles, max_tiles, tile_m, L.D, L.FF, L.s_moe_h, L.s_hq_g64, L.s_moe_yp, cs,
                              all_sk_layer);
        if (all_sk_layer && has_sf4_layer) {
            k::strata_moe_sf4_mx8_dn(ex_layer, L.b_topk_w, L.s_moe_tile_exp, L.s_moe_tile_off, L.s_moe_tile_cnt,
                                     L.s_moe_pairs, L.s_moe_n_tiles, max_tiles, L.D, L.FF, L.s_moe_h, L.s_moe_yp,
                                     /*apply_topk_w=*/true, cs);
        }
        if (!skip_reduce) k::strata_moe_reduce(L.s_moe_yp, L.b_moe_raw, M, L.D, k_used, cs, ced_idx);
        L.strata_hits += P;
        return;
    }

    if (!layer_host && !(M >= 32 && k::f16_matrix_engines())) {
        const int max_uniq = std::min(L.E, P);
        k::strata_moe_plan(L.b_topk_idx, P, L.E, L.s_moe_uexp, L.s_moe_uoff, L.s_moe_ucnt, L.s_moe_pairs,
                           L.s_moe_n_uniq, cs);
        k::strata_moe_gu_situ(ex_layer, L.b_mlp_in, L.s_moe_uexp, L.s_moe_uoff, L.s_moe_ucnt, L.s_moe_pairs,
                              L.s_moe_n_uniq, max_uniq, L.D, L.FF, k_used, (float) L.sman.spec.situ_beta,
                              (float) L.sman.spec.situ_linear_beta, L.s_moe_h, cs, single_tok);
        k::strata_moe_down(ex_layer, L.b_topk_w, L.s_moe_uexp, L.s_moe_uoff, L.s_moe_ucnt, L.s_moe_pairs,
                           L.s_moe_n_uniq, max_uniq, L.D, L.FF, L.s_moe_h, L.s_moe_yp, cs, single_tok);
        if (!skip_reduce) k::strata_moe_reduce(L.s_moe_yp, L.b_moe_raw, M, L.D, k_used, cs, ced_idx);
        L.strata_hits += P;
        return;
    }

    // Host binning (for prefill XMX GEMM path and/or host-overflow hybrid execution)
    // All H2D copies stage through pinned LoopState buffers so no stack memory is read asynchronously.
    strata::gpu::copy_async(L.h_s_topk, L.b_topk_idx, (size_t) P * 4, cs);
    if (layer_host) {
        strata::gpu::copy_async(L.h_s_xin, L.b_mlp_in, (size_t) M * (size_t) L.D * 4, cs);
        strata::gpu::copy_async(L.h_s_topkw, L.b_topk_w, (size_t) P * 4, cs);
    }
    strata::gpu::stream_sync(cs);

    std::fill(L.s_moe_cnt.begin(), L.s_moe_cnt.end(), 0);
    std::fill(L.s_moe_head.begin(), L.s_moe_head.end(), -1);
    for (int pid = P - 1; pid >= 0; --pid) {
        const int e = L.h_s_topk[pid];
        if (e >= 0 && e < L.E) {
            L.s_moe_next[(size_t) pid] = L.s_moe_head[(size_t) e];
            L.s_moe_head[(size_t) e] = pid;
            ++L.s_moe_cnt[(size_t) e];
        }
    }
    int n_all_pairs = 0, n_gu = 0;
    L.s_gemm_items.clear();
    L.s_cpu_items.clear();
    const bool use_gemm = (M >= 32 && k::f16_matrix_engines());
    for (int e = 0; e < L.E; ++e) {
        const int cnt = L.s_moe_cnt[(size_t) e];
        if (cnt == 0) continue;
        const int off = n_all_pairs;
        for (int pid = L.s_moe_head[(size_t) e]; pid >= 0; pid = L.s_moe_next[(size_t) pid]) {
            L.h_s_pairs[n_all_pairs++] = pid;
        }
        if (h_layer[e].in_vram) {
            L.strata_hits += cnt;
            if (use_gemm && cnt >= 12) {
                L.s_gemm_items.push_back({e, off, cnt});
            } else {
                L.h_s_uexp[n_gu] = e;
                L.h_s_uoff[n_gu] = off;
                L.h_s_ucnt[n_gu] = cnt;
                ++n_gu;
            }
        } else {
            L.strata_misses += cnt;
            L.s_cpu_items.push_back({e, off, cnt});
        }
    }
    if (n_all_pairs < P) {
        strata::gpu::memset_async(L.s_moe_yp, 0, (size_t) P * (size_t) L.D * 4, cs);
    }

    const bool has_gpu_work = (n_gu > 0 || !L.s_gemm_items.empty());
    if (has_gpu_work) {
        if (n_all_pairs > 0)
            strata::gpu::copy_async(L.s_moe_pairs, L.h_s_pairs, (size_t) n_all_pairs * 4, cs);

        for (const auto& it : L.s_gemm_items) {
            const auto ed = h_layer[it.e];
            k::strata_dequant_expert_gu_f16(ed, L.D, L.FF, L.s_dq_gu, cs);
            k::strata_moe_gather_f16(L.b_mlp_in, L.s_moe_pairs, it.off, it.cnt, L.D, k_used, L.s_ex_x16, cs);
            L.gemm.f16(L.s_ex_x16, L.s_dq_gu, L.s_ex_ygu, it.cnt, (int64_t) 2 * L.FF, L.D, (int64_t) 2 * L.FF);
            k::strata_moe_situ_invsq_f16(ed, L.s_ex_ygu, it.cnt, L.FF, (float) L.sman.spec.situ_beta,
                                         (float) L.sman.spec.situ_linear_beta, L.s_ex_h16, cs);
            k::strata_dequant_expert_dn_f16(ed, L.D, L.FF, L.s_dq_dn, cs);
            L.gemm.f16(L.s_ex_h16, L.s_dq_dn, L.s_ex_ydn, it.cnt, L.D, L.FF, L.D);
            k::strata_moe_scatter_w(L.s_ex_ydn, L.b_topk_w, L.s_moe_pairs, it.off, it.cnt, L.D, L.s_moe_yp, cs);
        }
        if (n_gu > 0) {
            *L.h_s_n_uniq = n_gu;
            strata::gpu::copy_async(L.s_moe_uexp, L.h_s_uexp, (size_t) n_gu * 4, cs);
            strata::gpu::copy_async(L.s_moe_uoff, L.h_s_uoff, (size_t) n_gu * 4, cs);
            strata::gpu::copy_async(L.s_moe_ucnt, L.h_s_ucnt, (size_t) n_gu * 4, cs);
            strata::gpu::copy_async(L.s_moe_n_uniq, L.h_s_n_uniq, 4, cs);
            k::strata_moe_gu_situ(ex_layer, L.b_mlp_in, L.s_moe_uexp, L.s_moe_uoff, L.s_moe_ucnt, L.s_moe_pairs,
                                  L.s_moe_n_uniq, n_gu, L.D, L.FF, k_used, (float) L.sman.spec.situ_beta,
                                  (float) L.sman.spec.situ_linear_beta, L.s_moe_h, cs, single_tok);
            k::strata_moe_down(ex_layer, L.b_topk_w, L.s_moe_uexp, L.s_moe_uoff, L.s_moe_ucnt, L.s_moe_pairs,
                               L.s_moe_n_uniq, n_gu, L.D, L.FF, L.s_moe_h, L.s_moe_yp, cs, single_tok);
        }
        // Flush queued GPU work asynchronously so resident experts execute concurrently with CPU ExpertPool.
        if (!L.s_cpu_items.empty()) (void) strata::gpu::stream_idle(cs);
    }

    const int n_items = (int) L.s_cpu_items.size();
    if (n_items > 0) {
        const auto tc0 = Clock::now();
        const int W = (pool != nullptr) ? pool->size() : 1;
        const size_t xq_stride = (size_t) (L.D / sk::SUB_G);
        const size_t hq_stride = (size_t) (L.FF / sk::SUB_G);
        const float situ_beta = (float) L.sman.spec.situ_beta;
        const float situ_linear_beta = (float) L.sman.spec.situ_linear_beta;
        const size_t layer_base = (size_t) ip * (size_t) L.E;

        int cpu_off = 0;
        bool any_sk_gu = false;
        L.h_s_cpu_off.resize((size_t) n_items);
        for (int idx = 0; idx < n_items; ++idx) {
            const auto& it = L.s_cpu_items[(size_t) idx];
            L.h_s_cpu_off[(size_t) idx] = cpu_off;
            const auto& ed = h_layer[it.e];
            if (ed.gu_code != k::kStrataFmtSf4 && ed.gu_code != k::kStrataFmtMx8) any_sk_gu = true;
            for (int i = 0; i < it.cnt; ++i) {
                const int pid = L.h_s_pairs[it.off + i];
                const int tk = pid / k_used;
                const size_t dst_i = (size_t) cpu_off + (size_t) i;
                L.h_s_cpairs[dst_i] = pid;
                L.h_s_rw[dst_i] = L.h_s_topkw[pid];
                L.h_s_xptrs_f32[dst_i] = L.h_s_xin + (size_t) tk * (size_t) L.D;
                if (!L.h_s_xq.empty()) L.h_s_xptrs_q8[dst_i] = L.h_s_xq.data() + (size_t) tk * xq_stride;
            }
            cpu_off += it.cnt;
        }

        // Pre-quantize layer inputs once (instead of repeating per expert).
        if (any_sk_gu && !L.h_s_xq.empty()) {
            if (W > 1 && M >= 4) {
                const int q_chunk = std::max(1, M / (2 * W));
                pool->run_items(M, q_chunk, 4, [&](int m) {
                    sk::quantize_q8_1_g64(L.h_s_xin + (size_t) m * (size_t) L.D,
                                          L.h_s_xq.data() + (size_t) m * xq_stride, (size_t) L.D);
                });
            } else {
                for (int m = 0; m < M; ++m) {
                    sk::quantize_q8_1_g64(L.h_s_xin + (size_t) m * (size_t) L.D,
                                          L.h_s_xq.data() + (size_t) m * xq_stride, (size_t) L.D);
                }
            }
        }

        auto inv_sq_of = [&](int e) noexcept -> const float* {
            const int32_t ii = L.h_s_inv_sq_idx[layer_base + (size_t) e];
            return (ii >= 0) ? (L.h_s_inv_sq.data() + (size_t) ii * (size_t) L.FF) : nullptr;
        };

        auto run_whole_expert = [&](int idx) noexcept {
            const auto& it = L.s_cpu_items[(size_t) idx];
            const auto& ed = h_layer[it.e];
            const int co = L.h_s_cpu_off[(size_t) idx];
            float* h_base = L.h_s_hbuf.data() + (size_t) co * (size_t) L.FF;
            sk::BlockQ8_1_G64* hq_base = L.h_s_hq.empty() ? nullptr : (L.h_s_hq.data() + (size_t) co * hq_stride);
            eval_strata_gu_rows(ed, inv_sq_of(it.e), L.h_s_xptrs_f32.data() + (size_t) co,
                                L.h_s_xptrs_q8.data() + (size_t) co, it.cnt, L.D, L.FF, 0, L.FF, situ_beta,
                                situ_linear_beta, h_base);
            const bool is_sk_dn = (ed.dn_code != k::kStrataFmtSf4 && ed.dn_code != k::kStrataFmtMx8);
            if (is_sk_dn && hq_base != nullptr) {
                for (int i = 0; i < it.cnt; ++i) {
                    sk::quantize_q8_1_g64(h_base + (size_t) i * (size_t) L.FF, hq_base + (size_t) i * hq_stride,
                                          (size_t) L.FF);
                }
            }
            eval_strata_dn_rows(ed, h_base, hq_base, L.h_s_rw.data() + (size_t) co, it.cnt, L.D, L.FF, 0, L.D,
                                L.h_s_ycpu + (size_t) co * (size_t) L.D);
        };

        if (W <= 1) {
            for (int idx = 0; idx < n_items; ++idx) run_whole_expert(idx);
        } else if (n_items >= W) {
            // Case A: enough host-overflow experts to saturate all threads with expert-level tasks (LPT order).
            L.h_s_order.resize((size_t) n_items);
            for (int idx = 0; idx < n_items; ++idx) L.h_s_order[(size_t) idx] = idx;
            std::sort(L.h_s_order.begin(), L.h_s_order.end(), [&](int a, int b) {
                return L.s_cpu_items[(size_t) a].cnt > L.s_cpu_items[(size_t) b].cnt;
            });
            pool->run(n_items, [&](int tid) { run_whole_expert(L.h_s_order[(size_t) tid]); });
        } else {
            // Case B: fewer host-overflow experts than threads (e.g. 1..4 on 12 GiB cards) -> row-chunk parallel.
            constexpr int kRowGran = 16;  // 64-byte cache-line aligned & even (required for paired2 S_K down)
            const int ff_blks = (L.FF + kRowGran - 1) / kRowGran;
            const int k_gu = std::clamp((3 * W + n_items - 1) / n_items, 1, std::max(1, ff_blks));
            pool->run(n_items * k_gu, [&](int tid) {
                const int idx = tid / k_gu;
                const int p = tid % k_gu;
                const int ff0 = (int) (((int64_t) ff_blks * p / k_gu) * kRowGran);
                const int ff1 = std::min(L.FF, (int) (((int64_t) ff_blks * (p + 1) / k_gu) * kRowGran));
                const auto& it = L.s_cpu_items[(size_t) idx];
                const int co = L.h_s_cpu_off[(size_t) idx];
                eval_strata_gu_rows(h_layer[it.e], inv_sq_of(it.e), L.h_s_xptrs_f32.data() + (size_t) co,
                                    L.h_s_xptrs_q8.data() + (size_t) co, it.cnt, L.D, L.FF, ff0, ff1, situ_beta,
                                    situ_linear_beta, L.h_s_hbuf.data() + (size_t) co * (size_t) L.FF);
            });

            L.h_s_hq_rows.clear();
            if (!L.h_s_hq.empty()) {
                for (int idx = 0; idx < n_items; ++idx) {
                    const auto& it = L.s_cpu_items[(size_t) idx];
                    const auto& ed = h_layer[it.e];
                    if (ed.dn_code != k::kStrataFmtSf4 && ed.dn_code != k::kStrataFmtMx8) {
                        const int co = L.h_s_cpu_off[(size_t) idx];
                        for (int i = 0; i < it.cnt; ++i) L.h_s_hq_rows.push_back(co + i);
                    }
                }
            }
            const int n_hq_rows = (int) L.h_s_hq_rows.size();
            if (n_hq_rows >= 4) {
                const int hq_chunk = std::max(1, n_hq_rows / (2 * W));
                pool->run_items(n_hq_rows, hq_chunk, 4, [&](int j) {
                    const int row = L.h_s_hq_rows[(size_t) j];
                    sk::quantize_q8_1_g64(L.h_s_hbuf.data() + (size_t) row * (size_t) L.FF,
                                          L.h_s_hq.data() + (size_t) row * hq_stride, (size_t) L.FF);
                });
            } else {
                for (int j = 0; j < n_hq_rows; ++j) {
                    const int row = L.h_s_hq_rows[(size_t) j];
                    sk::quantize_q8_1_g64(L.h_s_hbuf.data() + (size_t) row * (size_t) L.FF,
                                          L.h_s_hq.data() + (size_t) row * hq_stride, (size_t) L.FF);
                }
            }

            const int d_blks = (L.D + kRowGran - 1) / kRowGran;
            const int k_dn = std::clamp((3 * W + n_items - 1) / n_items, 1, std::max(1, d_blks));
            pool->run(n_items * k_dn, [&](int tid) {
                const int idx = tid / k_dn;
                const int p = tid % k_dn;
                const int d0 = (int) (((int64_t) d_blks * p / k_dn) * kRowGran);
                const int d1 = std::min(L.D, (int) (((int64_t) d_blks * (p + 1) / k_dn) * kRowGran));
                const auto& it = L.s_cpu_items[(size_t) idx];
                const int co = L.h_s_cpu_off[(size_t) idx];
                const sk::BlockQ8_1_G64* hq_base =
                    L.h_s_hq.empty() ? nullptr : (L.h_s_hq.data() + (size_t) co * hq_stride);
                eval_strata_dn_rows(h_layer[it.e], L.h_s_hbuf.data() + (size_t) co * (size_t) L.FF, hq_base,
                                    L.h_s_rw.data() + (size_t) co, it.cnt, L.D, L.FF, d0, d1,
                                    L.h_s_ycpu + (size_t) co * (size_t) L.D);
            });
        }

        if (cpu_ms_acc != nullptr)
            *cpu_ms_acc += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
        strata::gpu::copy_async(L.d_s_ycpu, L.h_s_ycpu, (size_t) cpu_off * (size_t) L.D * 4, cs);
        strata::gpu::copy_async(L.d_s_cpairs, L.h_s_cpairs, (size_t) cpu_off * 4, cs);
        k::strata_moe_scatter_cpu(L.d_s_ycpu, L.d_s_cpairs, L.s_moe_yp, cpu_off, L.D, cs);
    }
    k::strata_moe_reduce(L.s_moe_yp, L.b_moe_raw, M, L.D, k_used, cs, ced_idx);
}

// One .rad MoE layer: the GPU grouped IQR FFN over the VRAM-resident experts (iqr::moe_ffn, which skips the host
// misses through the residency flag), then the CPU pool computes the host experts (iqr::cpu::moe_expert_gu_dn) and
// adds their router-weighted contribution to the same output row.
void loop_run_moe_rad(PlainModel::LoopState& L, int ip, int M, int k_used, k::cpu::ExpertPool* pool,
                      strata::gpu::Stream cs, double* cpu_ms_acc) {
    const int P = M * k_used;
    const size_t loff = (size_t) ip * (size_t) L.E;
    const int xs_stride = L.D / 128;
    iqr::MoeExpertWeights gu{}, dn{};
    gu.mat = L.rad_blob.gu;
    gu.n_expert = L.E;
    gu.codes_ptrs = L.d_rad_gu_codes + loff;
    gu.scale_ptrs = L.d_rad_gu_scale + loff;
    gu.scale2_ptrs = L.d_rad_gu_scale2 + loff;
    gu.aux_ptrs = L.d_rad_gu_aux + loff;
    gu.res_slot = L.d_rad_res + loff;
    dn.mat = L.rad_blob.dn;
    dn.n_expert = L.E;
    dn.codes_ptrs = L.d_rad_dn_codes + loff;
    dn.scale_ptrs = L.d_rad_dn_scale + loff;
    dn.scale2_ptrs = L.d_rad_dn_scale2 + loff;
    dn.aux_ptrs = L.d_rad_dn_aux + loff;
    dn.res_slot = L.d_rad_res + loff;
    iqr::moe_ffn(gu, dn, L.b_mlp_in, L.D, L.b_topk_idx, L.b_topk_w, M, k_used, L.rad_act, L.b_moe_raw, L.D,
                 L.rad_moe_scratch, cs);

    const bool layer_host = !L.layer_has_host.empty() && L.layer_has_host[(size_t) ip] != 0;
    if (!layer_host) {
        L.strata_hits += P;
        return;
    }
    // CPU fallback: bin the pairs not served by the GPU and add their weighted contributions to b_moe_raw.
    strata::gpu::copy_async(L.h_rad_topk, L.b_topk_idx, (size_t) P * 4, cs);
    strata::gpu::copy_async(L.h_rad_topkw, L.b_topk_w, (size_t) P * 4, cs);
    strata::gpu::copy_async(L.h_rad_xin, L.b_mlp_in, (size_t) M * (size_t) L.D * 4, cs);
    strata::gpu::stream_sync(cs);

    L.rad_cpu_cnt.assign((size_t) L.E, 0);
    for (int pid = 0; pid < P; ++pid) {
        const int e = L.h_rad_topk[pid];
        L.h_rad_pairoff[(size_t) pid] = -1;
        if (e >= 0 && e < L.E && L.rad_host_gu[loff + (size_t) e].codes != nullptr) ++L.rad_cpu_cnt[(size_t) e];
    }
    L.rad_cpu_exp.clear();
    L.rad_cpu_off.clear();
    std::vector<int32_t> off_of((size_t) L.E, -1);
    int off = 0;
    for (int e = 0; e < L.E; ++e) {
        if (L.rad_cpu_cnt[(size_t) e] == 0) continue;
        off_of[(size_t) e] = off;
        L.rad_cpu_exp.push_back(e);
        L.rad_cpu_off.push_back(off);
        off += L.rad_cpu_cnt[(size_t) e];
    }
    const int n_host_pairs = off;
    L.strata_misses += n_host_pairs;
    L.strata_hits += P - n_host_pairs;
    if (n_host_pairs == 0) return;

    // Quantize the layer's token rows once, then scatter the host pairs' ids and gather their quantized inputs.
    iqr::cpu::had_quant_act_i8(L.h_rad_xin, L.D, M, L.D, L.h_rad_xq.data(), L.h_rad_xs.data(),
                               iqr::ActScaleMode::Group128);
    std::vector<int32_t> cursor((size_t) L.E, 0);
    for (int pid = 0; pid < P; ++pid) {
        const int e = L.h_rad_topk[pid];
        if (e < 0 || e >= L.E || off_of[(size_t) e] < 0) continue;
        const int row = off_of[(size_t) e] + cursor[(size_t) e]++;
        L.h_rad_cpairs[(size_t) row] = pid;
        L.h_rad_pairoff[(size_t) pid] = row;
        const int tok = pid / k_used;
        std::memcpy(L.h_rad_gxq.data() + (size_t) row * (size_t) L.D,
                    L.h_rad_xq.data() + (size_t) tok * (size_t) L.D, (size_t) L.D);
        std::memcpy(L.h_rad_gxs.data() + (size_t) row * (size_t) xs_stride,
                    L.h_rad_xs.data() + (size_t) tok * (size_t) xs_stride, (size_t) xs_stride * 4);
    }

    const auto tc0 = Clock::now();
    const int n_exp = (int) L.rad_cpu_exp.size();
    const int W = pool != nullptr ? pool->size() : 1;
    auto run_expert = [&](int idx) noexcept {
        const int e = L.rad_cpu_exp[(size_t) idx];
        const int co = L.rad_cpu_off[(size_t) idx];
        const int cnt = L.rad_cpu_cnt[(size_t) e];
        iqr::cpu::moe_expert_gu_dn(L.rad_host_gu[loff + (size_t) e], L.rad_host_dn[loff + (size_t) e],
                                 L.h_rad_gxq.data() + (size_t) co * (size_t) L.D,
                                 L.h_rad_gxs.data() + (size_t) co * (size_t) xs_stride, cnt, L.rad_act,
                                 L.h_rad_y.data() + (size_t) co * (size_t) L.D, L.D);
    };
    if (W <= 1 || n_exp == 1) {
        for (int idx = 0; idx < n_exp; ++idx) run_expert(idx);
    } else {
        pool->run(n_exp, [&](int tid) { run_expert(tid); });
    }
    // Race-free weighted reduction of the host pairs into one row per token.
    std::memset(L.h_rad_miss, 0, (size_t) M * (size_t) L.D * 4);
    auto reduce_token = [&](int m) noexcept {
        float* dst = L.h_rad_miss + (size_t) m * (size_t) L.D;
        for (int kk = 0; kk < k_used; ++kk) {
            const int pid = m * k_used + kk;
            const int row = L.h_rad_pairoff[(size_t) pid];
            if (row < 0) continue;
            const float w = L.h_rad_topkw[(size_t) pid];
            const float* y = L.h_rad_y.data() + (size_t) row * (size_t) L.D;
            for (int d = 0; d < L.D; ++d) dst[d] += w * y[d];
        }
    };
    if (W <= 1 || M == 1) {
        for (int m = 0; m < M; ++m) reduce_token(m);
    } else {
        pool->run(M, [&](int tid) { reduce_token(tid); });
    }
    if (cpu_ms_acc != nullptr)
        *cpu_ms_acc += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
    strata::gpu::copy_async(L.d_rad_miss, L.h_rad_miss, (size_t) M * (size_t) L.D * 4, cs);
    k::add_inplace(L.b_moe_raw, L.d_rad_miss, (int64_t) M * L.D, cs);
}

}  // namespace

// Core forward for Inkling2Loop over M tokens across arbitrary slots/positions.
// logits_mode: 0 = none, 1 = last row only, 2 = all M rows (sampled with `sp_rows` or `L.sampler`).
static bool run_loop_forward(PlainModel& self, PlainModel::LoopState& L, const ModelSpec& spec,
                             ExpertCache& cache, const std::vector<int32_t>& res_table, ExpertSource* src,
                             k::cpu::ExpertPool* pool, const std::vector<const float*>* emb_rows,
                             strata::gpu::Stream cs, StepForm& step_form, bool allow_timing, const int32_t* tok_ids,
                             const int32_t* slot_ids, const int32_t* positions, int M, int logits_mode,
                             int32_t* out_toks, float* out_logits, bool record_dspark,
                             const k::SamplerParams* sp_rows,
                             const std::function<bool(int, int, int, std::string&)>& run_gguf_prefill_moe,
                             std::string& err, int dspark_prompt_end = -1, bool dspark_is_last = false,
                             bool is_prefill = false) {
    if (M <= 0 || M > L.max_batch) { err = "plain loop: batch size out of range"; return false; }
    L.last_cs = cs;
    const int D = L.D, kv_dim = L.NKV * L.HD;
    const int block_stride = L.max_batch * D;
    const int M_stride = M * D;

    // Group tokens per active slot in ascending order for race-free multi-slot ShortConv.
    int n_active_slots = 0;
    int32_t single_as = 0, single_off = 0, single_cnt = 1, single_idx = 0;
    std::vector<int32_t> h_as, h_off, h_cnt, h_idx;
    if (M == 1) {
        n_active_slots = 1;
        single_as = slot_ids[0];
    } else {
        std::unordered_map<int, std::vector<int>> by_slot;
        for (int m = 0; m < M; ++m) by_slot[slot_ids[m]].push_back(m);
        for (const auto& kv : by_slot) {
            h_as.push_back(kv.first);
            h_off.push_back((int32_t) h_idx.size());
            h_cnt.push_back((int32_t) kv.second.size());
            for (int m : kv.second) h_idx.push_back(m);
        }
        n_active_slots = (int) h_as.size();
    }
    const bool save_ring = (n_active_slots == 1 && M > 1 && M <= L.ring_cap);
    if (save_ring) {
        L.last_ver_slot = slot_ids[0];
        L.last_ver_pos0 = positions[0];
        L.last_ver_m = M;
    }

    if (L.qsa.loaded) loop_qsa_plan(L, slot_ids, positions, M, cs);

    int p_min = positions[0], p_max = positions[0];
    for (int m = 1; m < M; ++m) {
        if (positions[m] < p_min) p_min = positions[m];
        if (positions[m] > p_max) p_max = positions[m];
    }
    bool elastic_step = false;
    std::string elastic_err;
    if (L.elastic_kv && L.elastic_kv->enabled()) {
        bool grew_t1 = false;
        if (!L.elastic_kv->ensure_cap(p_max + 1, cs, grew_t1, err)) return false;
        if (grew_t1) {
            ++L.kv_layout_epoch;
            L.clear_graphs();
            L.short_prefill_graphs.clear(cs);
        }
        elastic_step = L.elastic_kv->needs_eager_for_pos(p_max);
    }

    // Stage vision rows first so short-prefill graph eligibility knows whether any image embeddings are present.
    std::memset(L.h_is_img, 0, (size_t) M);
    bool any_img = false;
    if (emb_rows != nullptr) {
        for (int m = 0; m < M; ++m) {
            const int64_t p = positions[m];
            if (p >= 0 && (size_t) p < emb_rows->size() && (*emb_rows)[(size_t) p] != nullptr) {
                L.h_is_img[m] = 1;
                any_img = true;
                std::memcpy(L.h_emb_stage + (size_t) m * (size_t) D, (*emb_rows)[(size_t) p], (size_t) D * 4);
            }
        }
    }

    static const bool sp_profile = strata::env_get("PROMPT_PROFILE") != nullptr;
    const int32_t sp_bucket = is_prefill ? core::short_prefill_bucket(M) : 0;
    const bool strata_gpu_tiled = L.is_strata && L.s_xq_g64 != nullptr && L.s_hq_g64 != nullptr &&
                                  L.s_moe_tile_exp != nullptr && (L.D & 255) == 0 && (L.FF & 63) == 0;
    auto sp_moe_host_for = [&](int m_cand) -> bool {
        if (L.is_rad) return L.n_host_experts > 0;
        if (L.is_strata) {
            if (L.n_host_experts > 0) return true;
            if (!strata_gpu_tiled && m_cand >= 32 && k::f16_matrix_engines()) return true;
            if (m_cand >= 32 && !L.s_sf4_tc_ready && k::f16_matrix_engines()) {
                for (int ip = 0; ip < L.n_phys; ++ip) {
                    if (!L.layer_all_sf4_mx8.empty() && L.layer_all_sf4_mx8[(size_t) ip] != 0) return true;
                }
            }
            return false;
        }
        return true;   // GGUF resident-only path requires M < 16; buckets >= 16 need host MoE
    };
    const bool rec_ds = record_dspark && L.dspark.loaded();
    bool sp_eligible = is_prefill && sp_bucket > 0 && sp_bucket <= L.max_batch && n_active_slots == 1 && !any_img &&
                       !elastic_step && !L.qsa.loaded && !rec_ds && !sp_profile && !sp_moe_host_for(sp_bucket);
    if (sp_eligible) {
        L.short_prefill_graphs.init_probe(cs, "loop", false, L.n_visits, L.D, 0);
        if (!L.short_prefill_graphs.enabled(cs)) sp_eligible = false;
    }
    if (sp_eligible) {
        if (L.d_short_meta == nullptr && !strata::gpu::alloc_device(&L.d_short_meta, sizeof(ShortPrefillMeta))) {
            err = std::string("plain loop: short-prefill device meta: ") + strata::gpu::last_error();
            return false;
        }
        if (L.h_short_meta == nullptr && !strata::gpu::alloc_host(&L.h_short_meta, sizeof(ShortPrefillMeta))) {
            err = std::string("plain loop: short-prefill host meta: ") + strata::gpu::last_error();
            return false;
        }
        *L.h_short_meta = ShortPrefillMeta{M, positions[0], positions[0] + M, M - 1, {}};
        if (!strata::gpu::copy_async(L.d_short_meta, L.h_short_meta, sizeof(ShortPrefillMeta), cs)) {
            err = std::string("plain loop: short-prefill meta upload: ") + strata::gpu::last_error();
            return false;
        }
    }

    // Pack all 7 per-step metadata arrays into one pinned host buffer -> one H2D copy.
    // When short-prefill graph capture is eligible, lay out arrays at fixed bucket_T offsets with pad rows
    // [M, bucket_T) carrying pos = -1 (skips KV writes and attention) and slot_tok_cnt[0] = M (guards ShortConv).
    int32_t* hm = L.h_meta;
    int32_t* dm = L.b_meta;
    const int M_meta = sp_eligible ? (int) sp_bucket : M;
    const size_t off_tok = 0;
    const size_t off_slot = off_tok + (size_t) M_meta;
    const size_t off_pos = off_slot + (size_t) M_meta;
    const size_t off_as = off_pos + (size_t) M_meta;
    const size_t off_soff = off_as + (size_t) n_active_slots;
    const size_t off_scnt = off_soff + (size_t) n_active_slots;
    const size_t off_sidx = off_scnt + (size_t) n_active_slots;
    const size_t meta_total = off_sidx + (size_t) M_meta;
    std::memcpy(hm + off_tok, tok_ids, (size_t) M * 4);
    std::memcpy(hm + off_slot, slot_ids, (size_t) M * 4);
    std::memcpy(hm + off_pos, positions, (size_t) M * 4);
    if (sp_eligible) {
        const int32_t active_sl = slot_ids[0];
        for (int m = M; m < M_meta; ++m) {
            hm[off_tok + (size_t) m] = 0;
            hm[off_slot + (size_t) m] = active_sl;
            hm[off_pos + (size_t) m] = -1;
        }
        hm[off_as] = active_sl;
        hm[off_soff] = 0;
        hm[off_scnt] = M;
        for (int m = 0; m < M_meta; ++m) hm[off_sidx + (size_t) m] = m;
    } else if (M == 1) {
        hm[off_as] = single_as;
        hm[off_soff] = single_off;
        hm[off_scnt] = single_cnt;
        hm[off_sidx] = single_idx;
    } else {
        std::memcpy(hm + off_as, h_as.data(), (size_t) n_active_slots * 4);
        std::memcpy(hm + off_soff, h_off.data(), (size_t) n_active_slots * 4);
        std::memcpy(hm + off_scnt, h_cnt.data(), (size_t) n_active_slots * 4);
        std::memcpy(hm + off_sidx, h_idx.data(), (size_t) M * 4);
    }
    strata::gpu::copy_async(dm, hm, meta_total * 4, cs);
    const int32_t* d_tok_ids = dm + off_tok;
    const int32_t* d_slot_ids = dm + off_slot;
    const int32_t* d_pos = dm + off_pos;
    const int32_t* d_active_slots = dm + off_as;
    const int32_t* d_slot_tok_off = dm + off_soff;
    const int32_t* d_slot_tok_cnt = dm + off_scnt;
    const int32_t* d_slot_tok_idx = dm + off_sidx;

    if (L.is_strata) {
        if (any_img) {
            strata::gpu::copy_async(L.b_is_img, L.h_is_img, (size_t) M, cs);
            strata::gpu::copy_async(L.b_img_emb, L.h_emb_stage, (size_t) M_stride * 4, cs);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            if (L.h_is_img[m]) continue;
            if (!self.embed_token(tok_ids[m], L.h_emb_stage + (size_t) m * (size_t) D)) {
                err = "plain loop: token id out of vocabulary";
                return false;
            }
        }
        if (M_meta > M) {
            std::memset(L.h_emb_stage + (size_t) M * (size_t) D, 0, (size_t) (M_meta - M) * (size_t) D * 4);
        }
        strata::gpu::copy_async(L.b_raw_emb, L.h_emb_stage, (size_t) M_meta * (size_t) D * 4, cs);
        if (any_img) strata::gpu::copy_async(L.b_is_img, L.h_is_img, (size_t) M, cs);
        if (L.d_res_table != nullptr && L.res_shadow != res_table) {
            if (!strata::gpu::copy(L.d_res_table, res_table.data(), res_table.size() * 4)) {
                err = std::string("plain loop: residency table upload: ") + strata::gpu::last_error();
                return false;
            }
            L.res_shadow = res_table;
            L.all_gguf_resident = true;
            for (int32_t r : res_table) {
                if (r < 0) { L.all_gguf_resident = false; break; }
            }
        }
    }

    auto k_for_layer = [&](int ip) noexcept -> int {
        if (!is_prefill) return L.K_dec;
        return (L.num_passes > 1 && ip >= L.core_start && ip < L.core_end) ? L.K_core : L.K_pf;
    };
    const int max_k_step = is_prefill ? std::max(L.K_pf, L.K_core) : L.K_dec;
    const bool gguf_res_ok = !L.is_strata && L.all_gguf_resident && M < 16 &&
                             (int64_t) M * (int64_t) max_k_step <=
                                 std::min<int64_t>(L.res_plan_capx, L.gguf_dec_max_entries);
    const bool strata_use_gemm = L.is_strata && !L.is_rad && !strata_gpu_tiled && (M >= 32 && k::f16_matrix_engines());
    auto visit_moe_host = [&](int ip) noexcept -> bool {
        // .rad runs the grouped IQR FFN on the device at every batch size; only a layer with host experts needs the
        // CPU boundary.
        if (L.is_rad) return !L.layer_has_host.empty() && L.layer_has_host[(size_t) ip] != 0;
        if (L.is_strata) {
            if (!L.layer_has_host.empty() && L.layer_has_host[(size_t) ip] != 0) return true;
            if (M >= 32 && !L.layer_all_sf4_mx8.empty() && L.layer_all_sf4_mx8[(size_t) ip] != 0 &&
                !L.s_sf4_tc_ready && k::f16_matrix_engines()) {
                return true;
            }
            return strata_use_gemm;
        }
        return !gguf_res_ok;
    };
    bool moe_needs_host = L.is_rad ? (L.n_host_experts > 0)
                                   : (!L.is_strata ? !gguf_res_ok : (L.n_host_experts > 0 || strata_use_gemm));
    if (L.is_strata && !L.is_rad && !moe_needs_host && M >= 32 && !L.s_sf4_tc_ready && k::f16_matrix_engines()) {
        for (int ip = 0; ip < L.n_phys; ++ip) {
            if (!L.layer_all_sf4_mx8.empty() && L.layer_all_sf4_mx8[(size_t) ip] != 0) {
                moe_needs_host = true;
                break;
            }
        }
    }
    const bool qsa_sparse = L.qsa.loaded && L.qsa.any_sparse;
    double cpu_ms_acc = 0.0;

    auto run_gguf_decode_moe_resident = [&](int ip, int k_used) {
        const auto& lay = k::cpu::expert_layout();
        const auto& f = lay.fmt[(size_t) ip];
        const int P = M * k_used;
        const int eff_up = f.up_type >= 0 ? f.up_type : f.gu_type;
        const bool use_f32_situ =
            (f.act == k::kActSitu && (f.gu_type == 40 || f.gu_type == 8) && (eff_up == 40 || eff_up == 8) &&
             (f.d_type == 40 || f.d_type == 8));
        if (!use_f32_situ) {
            auto small_blk = [](int t) {
                return t < 0 || t == 2 || t == 3 || t == 6 || t == 7 || t == 8 || t == 20 || t == 40 || t == 42;
            };
            const auto q8_rule =
                (small_blk(f.gu_type) && small_blk(f.up_type)) ? k::Q81Rule::Decode : k::Q81Rule::Canon;
            k::quantize_q8_1(L.b_mlp_in, L.b_xq8, D, M, q8_rule, cs);
        }
        const int64_t capx = L.res_plan_capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        k::resident_plan(L.b_topk_idx, P, k_used, L.d_res_table + (size_t) ip * (size_t) L.E, L.E,
                         cache.device_slot(0), reinterpret_cast<const unsigned long long*>(L.d_slot_off),
                         (long long) lay.max_blob, L.d_res_plan, capx, L.d_res_skip, 1u, cs);
        const int32_t* p_counts = L.d_res_plan;
        const int32_t* p_start = L.d_res_plan + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const auto* p_ptr = reinterpret_cast<const unsigned long long*>(L.d_res_plan + ptr_off);
        if (use_f32_situ) {
            float* h_act = static_cast<float*>(L.d_exp_scratch);
            k::gguf_moe_gu_situ_f32(f.gu_type, eff_up, f.up_off, f.tail_off, p_ptr, p_start, p_counts, p_tok,
                                    P, D, L.FF, f.situ_beta, f.situ_linear_beta, L.b_mlp_in, h_act, M == 1, cs);
            k::gguf_moe_down_f32(f.d_type, f.down_off, f.tail_off, p_ptr, p_start, p_counts, p_dst,
                                 P, D, L.FF, h_act, L.d_exp_parts, M == 1, cs);
        } else {
            k::NativeExpertLayout nl{};
            nl.gu_type = f.gu_type; nl.up_type = f.up_type; nl.d_type = f.d_type;
            nl.n_embd = f.n_embd; nl.n_ff = f.n_ff;
            nl.gu_row = f.gu_row; nl.up_row = f.up_row; nl.d_row = f.d_row;
            nl.up_off = f.up_off; nl.down_off = f.down_off; nl.tail_off = f.tail_off;
            nl.act = f.act; nl.situ_beta = f.situ_beta; nl.situ_linear_beta = f.situ_linear_beta;
            k::native_expert_grouped(nl, p_ptr, p_start, p_counts, p_dst, p_tok, P, P, L.b_xq8,
                                     L.d_exp_scratch, L.d_exp_parts, cs);
        }
        k::native_moe_combine_multi(L.d_exp_parts, L.b_topk_w, nullptr, L.b_moe_raw, D, k_used, M, cs);
        L.gguf_hits += P;
    };

    auto run_gguf_decode_moe = [&](int ip, int k_used) -> bool {
        const auto& lay = k::cpu::expert_layout();
        const auto& f = lay.fmt[(size_t) ip];
        const int P = M * k_used;
        const int eff_up = f.up_type >= 0 ? f.up_type : f.gu_type;
        const bool use_f32_situ =
            (f.act == k::kActSitu && (f.gu_type == 40 || f.gu_type == 8) && (eff_up == 40 || eff_up == 8) &&
             (f.d_type == 40 || f.d_type == 8));
        strata::gpu::copy_async(L.h_res_topk, L.b_topk_idx, (size_t) P * 4, cs);
        strata::gpu::copy_async(L.h_res_topkw, L.b_topk_w, (size_t) P * 4, cs);
        if (!use_f32_situ) {
            // Formats with block size <= 64 (NVFP4, Q8_0, Q4_0, Q5_0, IQ4_NL, Q2_0) read each 32-element block_q8_1
            // scale independently; use per-32 Decode quantization instead of per-256 Canon to preserve dynamic range.
            auto small_blk = [](int t) {
                return t < 0 || t == 2 || t == 3 || t == 6 || t == 7 || t == 8 || t == 20 || t == 40 || t == 42;
            };
            const auto q8_rule =
                (small_blk(f.gu_type) && small_blk(f.up_type)) ? k::Q81Rule::Decode : k::Q81Rule::Canon;
            k::quantize_q8_1(L.b_mlp_in, L.b_xq8, D, M, q8_rule, cs);
        }
        strata::gpu::stream_sync(cs);

        // Bin routed pairs into resident VRAM experts vs host/CPU misses.
        std::fill(L.g_moe_cnt.begin(), L.g_moe_cnt.end(), 0);
        std::fill(L.g_moe_head.begin(), L.g_moe_head.end(), -1);
        bool any_miss = false;
        for (int pid = P - 1; pid >= 0; --pid) {
            const int e = L.h_res_topk[pid];
            if (e == -1) continue;   // CED-MoE deferred sentinel: 0 FLOPs / 0 PCIe / 0 CPU compute
            if (e < 0 || e >= L.E) { err = "plain loop: routed expert out of range"; return false; }
            L.g_moe_next[(size_t) pid] = L.g_moe_head[(size_t) e];
            L.g_moe_head[(size_t) e] = pid;
            ++L.g_moe_cnt[(size_t) e];
            if (res_table[(size_t) ip * (size_t) L.E + (size_t) e] < 0) any_miss = true;
        }
        if (any_miss) {
            strata::gpu::copy(L.h_res_xin, L.b_mlp_in, (size_t) M_stride * 4);
        }
        // Optional helper GPUs (--remote-device / --expert-cache-device1..3): claim misses they hold and run in
        // parallel with GPU 0 hits and CPU misses.
        std::vector<RemoteExperts*> active_helpers;
        if (any_miss) {
            for (const auto& hp : self.remote_helpers()) {
                if (hp != nullptr && hp->resident() > 0) active_helpers.push_back(hp.get());
            }
        }
        std::vector<uint8_t> remote_owned;
        std::vector<int32_t> remote_kind;
        const bool helper_single_pass =
            !active_helpers.empty() && RemoteExperts::supports_window(M, k_used) && P <= (int) RemoteExperts::kMaxWindowEntries;
        bool helper_reduce = false;
        if (helper_single_pass) {
            remote_owned.assign((size_t) P, 0);
            remote_kind.assign((size_t) P, -1);
            for (int pid = 0; pid < P; ++pid) {
                const int e = L.h_res_topk[pid];
                if (e < 0) {
                    remote_kind[(size_t) pid] = -2;
                    continue;
                }
                if (res_table[(size_t) ip * (size_t) L.E + (size_t) e] >= 0) remote_kind[(size_t) pid] = 0;
            }
            const float* const reduce_w =
                (strata::env_auto("REMOTE_REDUCE") != 0 && L.h_res_topkw != nullptr) ? L.h_res_topkw : nullptr;
            for (RemoteExperts* h : active_helpers) {
                if (!h->begin(ip, L.h_res_xin, L.h_res_topk, M, k_used, remote_kind.data(), res_table.data(), err,
                              reduce_w))
                    return false;
                if (h->reduce_mode()) helper_reduce = true;
                for (int pid = 0; pid < P; ++pid) {
                    if (h->owns(pid)) {
                        remote_owned[(size_t) pid] = 1;
                        remote_kind[(size_t) pid] = 2;
                    }
                }
            }
        }
        int ng = 0, n_ent = 0, n_gemm_pairs = 0;
        L.s_gemm_items.clear();
        L.g_cpu_exps.clear();
        const bool use_gemm = L.gguf_f32_situ && use_f32_situ && (M >= 32 && k::f16_matrix_engines());
        for (int e = 0; e < L.E; ++e) {
            const int cnt = L.g_moe_cnt[(size_t) e];
            if (cnt == 0) continue;
            const int32_t sl = res_table[(size_t) ip * (size_t) L.E + (size_t) e];
            if (sl >= 0) {
                L.gguf_hits += (int64_t) cnt;
                const uint8_t* blob = cache.device_slot(sl);
                if (use_gemm && cnt >= 12) {
                    const int off = n_gemm_pairs;
                    for (int pid = L.g_moe_head[(size_t) e]; pid >= 0; pid = L.g_moe_next[(size_t) pid]) {
                        L.h_s_pairs[n_gemm_pairs++] = pid;
                    }
                    L.s_gemm_items.push_back({e, off, cnt});
                } else {
                    L.h_grp_start_p[ng] = n_ent;
                    L.h_grp_ptr_p[ng] = blob;
                    ++ng;
                    for (int pid = L.g_moe_head[(size_t) e]; pid >= 0; pid = L.g_moe_next[(size_t) pid]) {
                        L.h_ent_tok_p[n_ent] = pid / k_used;
                        L.h_ent_dst_p[n_ent] = pid;
                        ++n_ent;
                    }
                }
            } else {
                const int head_pid = L.g_moe_head[(size_t) e];
                const bool by_remote = helper_single_pass && head_pid >= 0 && remote_owned[(size_t) head_pid] != 0;
                if (!by_remote) {
                    L.gguf_misses += (int64_t) cnt;
                    L.g_cpu_exps.push_back(e);
                }
            }
        }
        L.h_grp_start_p[ng] = n_ent;

        if (!L.s_gemm_items.empty()) {
            strata::gpu::copy_async(L.s_moe_pairs, L.h_s_pairs, (size_t) n_gemm_pairs * 4, cs);
            k::StrataExpertDev dummy_ed{};
            dummy_ed.dn_code = k::kStrataFmtSf4;
            for (const auto& it : L.s_gemm_items) {
                const int32_t sl = res_table[(size_t) ip * (size_t) L.E + (size_t) it.e];
                const uint8_t* blob = cache.device_slot(sl);
                k::gguf_dequant_expert_gu_f16(f.gu_type, eff_up, blob, f.up_off, f.tail_off, D, L.FF, L.s_dq_gu, cs);
                k::strata_moe_gather_f16(L.b_mlp_in, L.s_moe_pairs, it.off, it.cnt, D, k_used, L.s_ex_x16, cs);
                L.gemm.f16(L.s_ex_x16, L.s_dq_gu, L.s_ex_ygu, it.cnt, (int64_t) 2 * L.FF, D, (int64_t) 2 * L.FF);
                k::strata_moe_situ_invsq_f16(dummy_ed, L.s_ex_ygu, it.cnt, L.FF, f.situ_beta, f.situ_linear_beta,
                                             L.s_ex_h16, cs);
                k::gguf_dequant_expert_dn_f16(f.d_type, blob, f.down_off, f.tail_off, D, L.FF, L.s_dq_dn, cs);
                L.gemm.f16(L.s_ex_h16, L.s_dq_dn, L.s_ex_ydn, it.cnt, D, L.FF, D);
                k::strata_moe_scatter_w(L.s_ex_ydn, nullptr, L.s_moe_pairs, it.off, it.cnt, D, L.d_exp_parts, cs);
            }
        }

        if (ng > 0) {
            *L.h_ng_p = ng;
            strata::gpu::copy_async(static_cast<void*>(L.d_grp_ptr), static_cast<const void*>(L.h_grp_ptr_p),
                                    (size_t) ng * sizeof(void*), cs);
            strata::gpu::copy_async(L.d_grp_start, L.h_grp_start_p, (size_t) (ng + 1) * 4, cs);
            strata::gpu::copy_async(L.d_n_groups, L.h_ng_p, 4, cs);
            strata::gpu::copy_async(L.d_ent_tok, L.h_ent_tok_p, (size_t) n_ent * 4, cs);
            strata::gpu::copy_async(L.d_ent_dst, L.h_ent_dst_p, (size_t) n_ent * 4, cs);

            if (use_f32_situ) {
                float* h_act = static_cast<float*>(L.d_exp_scratch);
                k::gguf_moe_gu_situ_f32(f.gu_type, eff_up, f.up_off, f.tail_off,
                                        reinterpret_cast<const unsigned long long*>(L.d_grp_ptr), L.d_grp_start,
                                        L.d_n_groups, L.d_ent_tok, ng, D, L.FF, f.situ_beta, f.situ_linear_beta,
                                        L.b_mlp_in, h_act, M == 1, cs);
                k::gguf_moe_down_f32(f.d_type, f.down_off, f.tail_off,
                                     reinterpret_cast<const unsigned long long*>(L.d_grp_ptr), L.d_grp_start,
                                     L.d_n_groups, L.d_ent_dst, ng, D, L.FF, h_act, L.d_exp_parts, M == 1, cs);
            } else {
                k::NativeExpertLayout nl{};
                nl.gu_type = f.gu_type; nl.up_type = f.up_type; nl.d_type = f.d_type;
                nl.n_embd = f.n_embd; nl.n_ff = f.n_ff;
                nl.gu_row = f.gu_row; nl.up_row = f.up_row; nl.d_row = f.d_row;
                nl.up_off = f.up_off; nl.down_off = f.down_off; nl.tail_off = f.tail_off;
                nl.act = f.act; nl.situ_beta = f.situ_beta; nl.situ_linear_beta = f.situ_linear_beta;
                k::native_expert_grouped(nl, reinterpret_cast<const unsigned long long*>(L.d_grp_ptr), L.d_grp_start,
                                         L.d_n_groups, L.d_ent_dst, L.d_ent_tok, ng, n_ent, L.b_xq8,
                                         L.d_exp_scratch, L.d_exp_parts, cs);
            }
        }

        if (!L.g_cpu_exps.empty()) {
            const auto tc0 = Clock::now();
            // Compute missed experts on the CPU pool in parallel with the GPU's resident experts,
            // writing directly into pinned L.h_res_parts so async H2D copies never read freed stack memory.
            for (int m = 0; m < M; ++m)
                k::cpu::native_quant_act(f, L.h_res_xin + (size_t) m * (size_t) D,
                                         L.h_cpu_nact.data() + (size_t) m * k::cpu::kNativeActBytes);
            for (int e : L.g_cpu_exps) {
                const uint8_t* blob = src ? src->blob(ip, e) : nullptr;
                if (blob == nullptr) { err = "plain loop: missing expert blob on host"; return false; }
                if (src->transient(ip, e)) { ++L.gguf_file_reads; L.gguf_file_bytes += f.bytes; }
                else ++L.gguf_ram_reads;
                const int cnt = L.g_moe_cnt[(size_t) e];
                std::vector<const void*> acts((size_t) cnt);
                std::vector<float> h_tmp((size_t) cnt * (size_t) L.FF);
                std::vector<float*> h_ptrs((size_t) cnt), y_ptrs((size_t) cnt);
                int idx = 0;
                for (int pid = L.g_moe_head[(size_t) e]; pid >= 0; pid = L.g_moe_next[(size_t) pid], ++idx) {
                    acts[(size_t) idx] = L.h_cpu_nact.data() + (size_t) (pid / k_used) * k::cpu::kNativeActBytes;
                    h_ptrs[(size_t) idx] = h_tmp.data() + (size_t) idx * (size_t) L.FF;
                    y_ptrs[(size_t) idx] = L.h_res_parts + (size_t) pid * (size_t) D;
                }
                for (int t0 = 0; t0 < cnt; t0 += k::cpu::MAXT) {
                    const int tc = std::min(k::cpu::MAXT, cnt - t0);
                    k::cpu::native_gu_rows(f, blob, acts.data() + t0, tc, h_ptrs.data() + t0, 0, L.FF);
                }
                std::vector<uint8_t> hq((size_t) cnt * k::cpu::kNativeActBytes);
                std::vector<const void*> hacts((size_t) cnt);
                for (int i = 0; i < cnt; ++i) {
                    k::cpu::native_quant_h(f, h_ptrs[(size_t) i], hq.data() + (size_t) i * k::cpu::kNativeActBytes);
                    hacts[(size_t) i] = hq.data() + (size_t) i * k::cpu::kNativeActBytes;
                }
                for (int t0 = 0; t0 < cnt; t0 += k::cpu::MAXT) {
                    const int tc = std::min(k::cpu::MAXT, cnt - t0);
                    k::cpu::native_down_rows(f, blob, hacts.data() + t0, tc, y_ptrs.data() + t0, 0, D);
                }
                idx = 0;
                for (int pid = L.g_moe_head[(size_t) e]; pid >= 0; pid = L.g_moe_next[(size_t) pid], ++idx) {
                    strata::gpu::copy_async(L.d_exp_parts + (size_t) pid * (size_t) D,
                                            y_ptrs[(size_t) idx], (size_t) D * 4, cs);
                }
            }
            cpu_ms_acc += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
            (void) pool;
        }
        if (helper_single_pass && helper_reduce) {
            std::memset(L.h_helper_tok, 0, (size_t) M * (size_t) D * sizeof(float));
            std::vector<RemoteExperts*> ordered = active_helpers;
            std::sort(ordered.begin(), ordered.end(), [](RemoteExperts* a, RemoteExperts* b) {
                const int da = a->device(), db = b->device();
                const std::string pa = da >= 0 ? device_info(da).pci : std::string();
                const std::string pb = db >= 0 ? device_info(db).pci : std::string();
                return pa != pb ? pa < pb : da < db;
            });
            bool acc = false;
            for (RemoteExperts* h : ordered) {
                if (!h->finish_reduced(L.h_helper_tok, acc, err)) return false;
                acc = true;
            }
            // Mask helper-owned slots to 0.0f in a temporary device weight vector so native_moe_combine_multi skips
            // unwritten L.d_exp_parts rows (`native_moe.cpp:41-48`) without copying zeros across PCIe.
            for (int pid = 0; pid < P; ++pid) {
                L.h_topk_w_masked[pid] = remote_owned[(size_t) pid] != 0 ? 0.0f : L.h_res_topkw[pid];
            }
            if (!strata::gpu::copy_async(L.d_topk_w_masked, L.h_topk_w_masked, (size_t) P * sizeof(float), cs) ||
                !strata::gpu::copy_async(L.d_helper_tok, L.h_helper_tok, (size_t) M * (size_t) D * sizeof(float), cs)) {
                err = std::string("plain loop: helper reduced H2D: ") + strata::gpu::last_error();
                return false;
            }
            k::native_moe_combine_multi(L.d_exp_parts, L.d_topk_w_masked, nullptr, L.b_moe_raw, D, k_used, M, cs);
            k::helper_tok_add_guarded(L.b_moe_raw, L.d_helper_tok, (int64_t) M * (int64_t) D, nullptr, nullptr, cs);
        } else {
            if (helper_single_pass) {
                for (RemoteExperts* h : active_helpers) {
                    if (!h->finish(L.h_res_parts, err)) return false;
                }
                for (int pid = 0; pid < P; ++pid) {
                    if (remote_owned[(size_t) pid] != 0) {
                        strata::gpu::copy_async(L.d_exp_parts + (size_t) pid * (size_t) D,
                                                L.h_res_parts + (size_t) pid * (size_t) D, (size_t) D * 4, cs);
                    }
                }
            }
            k::native_moe_combine_multi(L.d_exp_parts, L.b_topk_w, nullptr, L.b_moe_raw, D, k_used, M, cs);
        }
        return true;
    };

    // Emit one static device-only stage in [0, 3 * L.n_visits + 1]:
    //   0             : device embed lookup + embed_norm
    //   3*v + 1 (A)   : pass setup, tap, attn_res, ctrl/norm, QKV/R/gate/sink/dyn, sconv K/V, QR clip, KV store
    //   3*v + 2 (B)   : relpos attention, Wo, attn sconv, block boundary, MLP attn_res/ctrl/norm, router (+ device MoE)
    //   3*v + 3 (C)   : MLP sconv + residual add
    //   3*n_visits + 1: final output attn_res + final norm + optional DSpark last tap copy
    const int last_stage = 3 * L.n_visits + 1;
    static const bool loop_ops_on = strata::env_auto("LOOP_OPS_FUSE") != 0;
    // Short/decode dispatch stays as before except when explicitly asking for the unfused FP32 reference.
    const bool ops_ref = prefill::prefill_fp32_ref_enabled();
    auto emit_stage_ex = [&](int stage, int M, bool sp_pad) {
        const int M_stride = M * D;
        const bool fuse_ops = loop_ops_on && !ops_ref && !sp_pad && is_prefill && M >= 32;
        if (stage == 0) {
            if (L.is_rad) {
                iqr::embed_lookup(L.rad_embed, d_tok_ids, M, L.b_raw_emb, D, cs);
                k::embed_norm_rows(L.b_raw_emb, L.s_embed_norm, any_img ? L.b_is_img : nullptr,
                                   any_img ? L.b_img_emb : nullptr, L.b_cur, M, D, L.eps, cs);
            } else if (L.is_strata) {
                k::strata_embed_lookup(L.s_embed->fmt, L.s_embed->dev_ptr, L.V_pad, D, d_tok_ids, L.b_raw_emb, M, cs);
                k::embed_norm_rows(L.b_raw_emb, L.s_embed_norm, any_img ? L.b_is_img : nullptr,
                                   any_img ? L.b_img_emb : nullptr, L.b_cur, M, D, L.eps, cs);
            } else if (any_img) {
                k::embed_norm_rows(L.b_raw_emb, L.embed_norm_w, L.b_is_img, L.b_raw_emb, L.b_cur, M, D, L.eps, cs);
            } else {
                k::embed_norm_rows(L.b_raw_emb, L.embed_norm_w, nullptr, nullptr, L.b_cur, M, D, L.eps, cs);
            }
            return;
        }
        if (stage == last_stage) {
            const float* oq = L.is_strata ? L.s_output_res_q : L.output_res_q;
            const float* fn = L.is_strata ? L.s_final_norm : L.final_norm_w;
            k::attn_res_mix_norm(L.b_blocks, L.b_cur, oq, fn, L.b_h_norm, L.final_n_blocks, block_stride, M, D, L.eps,
                                 cs);
            if (rec_ds) {
                const int last_tap = L.dspark.config().n_taps - 1;
                strata::gpu::copy_async(L.b_taps4 + (size_t) last_tap * (size_t) M_stride, L.b_h_norm,
                                        (size_t) M_stride * 4, cs);
            }
            return;
        }
        const int v = (stage - 1) / 3;
        const int part = (stage - 1) % 3;
        const auto& vm = L.visit_meta[(size_t) v];
        const int ip = vm.ip;
        const int visit = vm.visit;
        const bool has_msgs = vm.has_msgs;
        const bool is_swa = spec.layer_swa(ip);
        const float* sc_layer = L.static_sconv_dev + (size_t) ip * L.sconv_layer_floats;

        if (part == 0) {
            if (vm.save_prelude) {
                strata::gpu::copy_async(L.b_prelude, L.b_cur, (size_t) M_stride * 4, cs);
            }
            if (vm.start_next_pass) {
                for (int bi = 0; bi < vm.bank_n; ++bi) {
                    strata::gpu::copy_async(L.b_bank_blk + (size_t) bi * (size_t) block_stride,
                                            L.b_blocks + (size_t) (vm.prelude_n_blocks + 1 + bi) * (size_t) block_stride,
                                            (size_t) M_stride * 4, cs);
                }
                strata::gpu::copy_async(L.b_bank_out, L.b_cur, (size_t) M_stride * 4, cs);
                strata::gpu::copy_async(L.b_cur, L.b_prelude, (size_t) M_stride * 4, cs);
            }
            if (has_msgs) {
                k::attn_res_mix(L.b_bank_blk, L.b_bank_out,
                                L.msg_queries_dev + (size_t) (ip - L.core_start) * 4u * (size_t) D,
                                L.b_msgs, vm.bank_n, block_stride, M, D, 4, L.eps, cs);
            }
            if (rec_ds) {
                const auto& tv = L.dspark.config().tap_visits;
                for (int ti = 0; ti + 1 < (int) tv.size(); ++ti) {
                    if (visit == tv[(size_t) ti]) {
                        strata::gpu::copy_async(L.b_taps4 + (size_t) ti * (size_t) M_stride, L.b_cur,
                                                (size_t) M_stride * 4, cs);
                    }
                }
            }
            const bool fused_swa_res_norm = (ip > 0 && is_swa && !has_msgs);
            if (fused_swa_res_norm) {
                const float* aq = L.is_strata ? L.slayers[(size_t) ip].attn_res_q : L.glayers[(size_t) ip].attn_res_q;
                const float* nw = L.is_strata ? L.slayers[(size_t) ip].attn_norm : L.glayers[(size_t) ip].attn_norm;
                k::attn_res_mix_norm(L.b_blocks, L.b_cur, aq, nw, L.b_in3, vm.n_blocks_pre, block_stride, M, D, L.eps,
                                     cs);
            } else if (ip > 0) {
                const int nq = is_swa ? 1 : 3;
                const float* aq = L.is_strata ? L.slayers[(size_t) ip].attn_res_q : L.glayers[(size_t) ip].attn_res_q;
                k::attn_res_mix(L.b_blocks, L.b_cur, aq, L.b_in3, vm.n_blocks_pre, block_stride, M, D, nq, L.eps, cs);
                if (is_swa && has_msgs) {
                    strata::gpu::copy_async(L.b_in3 + M_stride, L.b_in3, (size_t) M_stride * 4, cs);
                    strata::gpu::copy_async(L.b_in3 + (size_t) 2 * (size_t) M_stride, L.b_in3, (size_t) M_stride * 4, cs);
                }
            } else {
                strata::gpu::copy_async(L.b_in3, L.b_cur, (size_t) M_stride * 4, cs);
            }

            if (has_msgs) {
                // WO and MoE outputs are dead until the next stages. Use them for gate rows rather than
                // allocating a second controller arena (the concatenated input slot is still reused).
                const bool batch = fuse_ops && L.gate_rank <= D && D >= 64;
                float* const gates[3] = {L.b_ctrl_gate, batch ? L.b_wo : L.b_ctrl_gate,
                                        batch ? L.b_moe_out : L.b_ctrl_gate};
                k::LoopCtrlApply ctrl[3]{};
                auto apply = [&](const k::LoopCtrlApply& c) {
                    k::loop_ctrl_apply_norm(c.cur, c.msg, c.gate, c.gain, c.forget, c.norm, c.out,
                                            M, D, L.gate_rank, L.eps, true, cs);
                };
                for (int j = 0; j < 3; ++j) {
                    float* inp = L.b_in3 + (size_t) j * (size_t) M_stride;
                    const float* mp = L.b_msgs + (size_t) j * (size_t) M_stride;
                    k::loop_ctrl_cat_rms(inp, mp, L.b_cat, M, D, L.eps, cs);
                    if (L.is_strata) {
                        const auto& sl = L.slayers[(size_t) ip];
                        loop_linear_strata(L, *sl.ctrl_down[j], L.b_cat, gates[j], M, -1, cs);
                        const float* nw = is_swa ? sl.attn_norm : (j == 0 ? sl.q_norm : j == 1 ? sl.k_norm : sl.v_norm);
                        ctrl[j] = {inp, mp, gates[j], sl.ctrl_gain[j], sl.ctrl_forget[j], nw, inp};
                    } else {
                        const auto& gl = L.glayers[(size_t) ip];
                        loop_linear_gguf(L, gl.ctrl_down[j].data, gl.ctrl_down[j].type, gl.ctrl_down[j].n_in,
                                         gl.ctrl_down[j].n_out, L.b_cat, gates[j], M, -1, cs);
                        const float* nw = is_swa ? gl.attn_norm : (j == 0 ? gl.q_norm : j == 1 ? gl.k_norm : gl.v_norm);
                        ctrl[j] = {inp, mp, gates[j], gl.ctrl_gain[j], gl.ctrl_forget[j], nw, inp};
                    }
                    if (!batch) apply(ctrl[j]);
                }
                if (batch && !k::loop_ctrl_apply_norm3(ctrl, M, D, L.gate_rank, L.eps, cs)) {
                    for (const auto& c : ctrl) apply(c);
                }
            } else if (is_swa && !fused_swa_res_norm) {
                const float* nw = L.is_strata ? L.slayers[(size_t) ip].attn_norm : L.glayers[(size_t) ip].attn_norm;
                k::native_qsa_rms_norm_weighted(L.b_in3, nw, L.b_in3, D, M, L.eps, cs);
            } else if (!is_swa) {
                for (int j = 0; j < 3; ++j) {
                    float* inp = L.b_in3 + (size_t) j * (size_t) M_stride;
                    const float* nw = L.is_strata
                                          ? (j == 0 ? L.slayers[(size_t) ip].q_norm
                                                    : j == 1 ? L.slayers[(size_t) ip].k_norm
                                                             : L.slayers[(size_t) ip].v_norm)
                                          : (j == 0 ? L.glayers[(size_t) ip].q_norm
                                                    : j == 1 ? L.glayers[(size_t) ip].k_norm
                                                             : L.glayers[(size_t) ip].v_norm);
                    k::native_qsa_rms_norm_weighted(inp, nw, inp, D, M, L.eps, cs);
                }
            }

            const bool shared_qkv = (is_swa && !has_msgs);
            const float* in_q = L.b_in3;
            const float* in_k = shared_qkv ? L.b_in3 : (L.b_in3 + M_stride);
            const float* in_v = shared_qkv ? L.b_in3 : (L.b_in3 + (size_t) 2 * (size_t) M_stride);

            if (L.is_strata) {
                const auto& sl = L.slayers[(size_t) ip];
                const bool q_is_x16 = M >= 32 && k::f16_matrix_engines();
                const bool linear_opt = L.is_rad && loop_linear_gemm_enabled();
                LoopIqrInput iqr_input;
                auto* prepared = linear_opt ? &iqr_input : nullptr;
                // SignedI8 via Gemm also uses x16_dev. Do not keep a preconverted row live across it.
                const bool share_x16 = q_is_x16 && !linear_opt;
                if (share_x16) k::f32_to_f16_bulk(in_q, L.x16_dev, (int64_t) M * D, cs);
                const bool decode_q8 = (M < 32 || !k::f16_matrix_engines());
                const bool q_is_q8 = decode_q8 && sl.wq->fmt == k::kStrataFmtQ8Row;
                if (q_is_q8) k::strata_quantize_x_q8(in_q, M, D, L.xq_s8_dev, L.xsc_dev, cs);
                loop_linear_strata(L, *sl.wq, in_q, L.b_q, M, -1, cs, q_is_q8, share_x16, prepared);
                loop_linear_strata(L, *sl.wr, in_q, L.b_r, M, -1, cs,
                                   q_is_q8 && sl.wr->fmt == k::kStrataFmtQ8Row, share_x16, prepared);
                loop_linear_strata(L, *sl.wgate_attn, in_q, L.b_gate_attn, M, -1, cs,
                                   q_is_q8 && sl.wgate_attn->fmt == k::kStrataFmtQ8Row, share_x16, prepared);
                loop_linear_strata(L, *sl.wsink, in_q, L.b_sinks, M, -1, cs,
                                   q_is_q8 && sl.wsink->fmt == k::kStrataFmtQ8Row, share_x16, prepared);
                loop_linear_strata(L, *sl.wk, in_k, L.b_k_raw, M, -1, cs,
                                   shared_qkv && q_is_q8 && sl.wk->fmt == k::kStrataFmtQ8Row, shared_qkv && share_x16, prepared);
                if (!is_swa && linear_opt)
                    loop_linear_strata(L, *sl.wk_dyn, in_k, L.b_kd_taps, M, -1, cs, false, false, prepared);
                loop_linear_strata(L, *sl.wv, in_v, L.b_v_raw, M, -1, cs,
                                   shared_qkv && q_is_q8 && sl.wv->fmt == k::kStrataFmtQ8Row, shared_qkv && share_x16, prepared);
                if (!is_swa) {
                    if (!linear_opt) loop_linear_strata(L, *sl.wk_dyn, in_k, L.b_kd_taps, M, -1, cs);
                    loop_linear_strata(L, *sl.wv_dyn, in_v, L.b_vd_taps, M, -1, cs, false, false, prepared);
                }
            } else {
                const auto& gl = L.glayers[(size_t) ip];
                auto is_q8_w = [](int t) {
                    return t != kF32 && t != kBF16 && t != k::kNativeQ8Rows && t != 8;
                };
                const bool q_is_x16 = (M >= 16) && (gl.wq.type != kF32 || gl.wr.type != kF32 ||
                                                    gl.wgate_attn.type != kF32 || gl.wsink.type != kF32 ||
                                                    (shared_qkv && (gl.wk.type != kF32 || gl.wv.type != kF32)));
                if (q_is_x16) k::f32_to_f16_bulk(in_q, L.x16_dev, (int64_t) M * D, cs);
                const bool q_is_q8 = (M < 16) && (is_q8_w(gl.wq.type) || is_q8_w(gl.wr.type) ||
                                                  is_q8_w(gl.wgate_attn.type) || is_q8_w(gl.wsink.type) ||
                                                  (shared_qkv && (is_q8_w(gl.wk.type) || is_q8_w(gl.wv.type))));
                if (q_is_q8) k::quantize_q8_1(in_q, L.b_xq8, D, M, k::Q81Rule::Decode, cs);
                loop_linear_gguf(L, gl.wq.data, gl.wq.type, gl.wq.n_in, gl.wq.n_out, in_q, L.b_q, M, -1, cs, q_is_q8,
                                 q_is_x16);
                loop_linear_gguf(L, gl.wr.data, gl.wr.type, gl.wr.n_in, gl.wr.n_out, in_q, L.b_r, M, -1, cs,
                                 q_is_q8 && is_q8_w(gl.wr.type), q_is_x16);
                loop_linear_gguf(L, gl.wgate_attn.data, gl.wgate_attn.type, gl.wgate_attn.n_in, gl.wgate_attn.n_out, in_q,
                                 L.b_gate_attn, M, -1, cs, q_is_q8 && is_q8_w(gl.wgate_attn.type), q_is_x16);
                loop_linear_gguf(L, gl.wsink.data, gl.wsink.type, gl.wsink.n_in, gl.wsink.n_out, in_q, L.b_sinks, M, -1, cs,
                                 q_is_q8 && is_q8_w(gl.wsink.type), q_is_x16);
                loop_linear_gguf(L, gl.wk.data, gl.wk.type, gl.wk.n_in, gl.wk.n_out, in_k, L.b_k_raw, M, -1, cs,
                                 shared_qkv && q_is_q8 && is_q8_w(gl.wk.type), shared_qkv && q_is_x16);
                loop_linear_gguf(L, gl.wv.data, gl.wv.type, gl.wv.n_in, gl.wv.n_out, in_v, L.b_v_raw, M, -1, cs,
                                 shared_qkv && q_is_q8 && is_q8_w(gl.wv.type), shared_qkv && q_is_x16);
                if (!is_swa) {
                    loop_linear_gguf(L, gl.wk_dyn.data, gl.wk_dyn.type, gl.wk_dyn.n_in, gl.wk_dyn.n_out, in_k, L.b_kd_taps,
                                     M, -1, cs);
                    loop_linear_gguf(L, gl.wv_dyn.data, gl.wv_dyn.type, gl.wv_dyn.n_in, gl.wv_dyn.n_out, in_v, L.b_vd_taps,
                                     M, -1, cs);
                }
            }

            const float* qcs = L.is_strata ? L.strata_q_clip[(size_t) ip] : L.glayers[(size_t) ip].q_clip_scale;
            const float* rcs = L.is_strata ? L.strata_r_clip[(size_t) ip] : L.glayers[(size_t) ip].r_clip_scale;
            const bool use_elastic_v = elastic_step && !is_swa && L.elastic_kv && L.elastic_kv->is_global_visit(visit);
            if (!ops_ref && !sp_pad && M == 1 && n_active_slots == 1 && !save_ring && !use_elastic_v && L.HD <= 256) {
                k::post_qkv_fused_m1(L.b_q, qcs, L.b_r, rcs, L.b_k_raw, L.b_v_raw, sc_layer + L.sconv_k_off,
                                     sc_layer + L.sconv_v_off, is_swa ? nullptr : L.b_kd_taps,
                                     is_swa ? nullptr : L.b_vd_taps, L.sc_hist_k[(size_t) visit],
                                     L.sc_hist_v[(size_t) visit], L.kv_k[(size_t) visit], L.kv_v[(size_t) visit],
                                     d_slot_ids, d_pos, L.NH, L.NKV, L.HD, L.d_rel, (float) spec.qk_clip,
                                     (float) spec.relative_clip, (int) spec.log_scale_floor,
                                     (float) spec.log_scale_alpha, L.eps, is_swa, L.swa_win,
                                     L.visit_kv_stride[(size_t) visit], cs);
            } else if (!ops_ref && !sp_pad && M > 1 && n_active_slots == 1 && !save_ring && !use_elastic_v && L.HD <= 256 &&
                       (M < 32 || (fuse_ops && (!is_swa || M <= L.visit_kv_stride[(size_t) visit])))) {
                k::post_qkv_fused_multi(L.b_q, qcs, L.b_r, rcs, L.b_k_raw, L.b_v_raw, sc_layer + L.sconv_k_off,
                                        sc_layer + L.sconv_v_off, is_swa ? nullptr : L.b_kd_taps,
                                        is_swa ? nullptr : L.b_vd_taps, L.sc_hist_k[(size_t) visit],
                                        L.sc_hist_v[(size_t) visit], L.kv_k[(size_t) visit], L.kv_v[(size_t) visit],
                                        d_slot_ids, d_pos, M, L.NH, L.NKV, L.HD, L.d_rel, (float) spec.qk_clip,
                                        (float) spec.relative_clip, (int) spec.log_scale_floor,
                                        (float) spec.log_scale_alpha, L.eps, is_swa, L.swa_win,
                                        L.visit_kv_stride[(size_t) visit], cs, /*tile_kv=*/M >= 32);
            } else {
                k::shortconv4_multi(L.b_k_raw, sc_layer + L.sconv_k_off, is_swa ? nullptr : L.b_kd_taps,
                                    L.sc_hist_k[(size_t) visit], d_active_slots, d_slot_tok_off, d_slot_tok_cnt,
                                    d_slot_tok_idx, L.b_k, n_active_slots, kv_dim, is_swa ? 0 : L.NKV, L.HD, cs,
                                    save_ring ? L.sc_ring_k[(size_t) visit] : nullptr, save_ring ? L.ring_cap : 0, M);
                k::shortconv4_multi(L.b_v_raw, sc_layer + L.sconv_v_off, is_swa ? nullptr : L.b_vd_taps,
                                    L.sc_hist_v[(size_t) visit], d_active_slots, d_slot_tok_off, d_slot_tok_cnt,
                                    d_slot_tok_idx, L.b_v, n_active_slots, kv_dim, is_swa ? 0 : L.NKV, L.HD, cs,
                                    save_ring ? L.sc_ring_v[(size_t) visit] : nullptr, save_ring ? L.ring_cap : 0, M);

                k::qr_l2_clip_tau(L.b_q, qcs, L.b_r, rcs, d_pos, M, L.NH, L.HD, L.d_rel, (float) spec.qk_clip,
                                  (float) spec.relative_clip, (int) spec.log_scale_floor, (float) spec.log_scale_alpha,
                                  is_swa, cs);
                if (use_elastic_v) {
                    if (elastic_err.empty()) {
                        (void) L.elastic_kv->store_batch(visit, L.b_k, L.b_v, d_slot_ids, d_pos, p_min, p_max, M,
                                                         (float) spec.qk_clip, L.eps, cs, elastic_err);
                    }
                } else {
                    k::kv_clip_rms_store_f16(L.b_k, L.b_v, L.kv_k[(size_t) visit], L.kv_v[(size_t) visit], d_slot_ids,
                                             d_pos, M, L.NKV, L.HD, (float) spec.qk_clip, L.eps, is_swa, L.swa_win,
                                             L.visit_kv_stride[(size_t) visit], cs);
                }
            }
            return;
        }

        if (part == 1) {
            const bool qsel = (vm.qsa_f >= 0 && qsa_sparse);
            k::RelPosAttnShape ash{};
            ash.n_head = L.NH;
            ash.n_head_kv = L.NKV;
            ash.head_dim = L.HD;
            ash.d_rel = L.d_rel;
            ash.rel_extent = L.rel_extent;
            ash.is_swa = is_swa ? 1 : 0;
            ash.swa_win = L.swa_win;
            ash.kv_stride = L.visit_kv_stride[(size_t) visit];
            const float* rel_pad = L.rel_proj_pad_dev + (size_t) ip * (size_t) L.d_rel * (size_t) (L.rel_extent + 1);
            if (elastic_step && !is_swa && L.elastic_kv && L.elastic_kv->is_global_visit(visit)) {
                if (elastic_err.empty()) {
                    (void) L.elastic_kv->attend_batch(visit, L.b_q, L.b_r, rel_pad, L.b_sinks, L.b_gate_attn,
                                                      d_slot_ids, d_pos, p_max, L.b_attn_out, M, ash, cs, elastic_err);
                }
            } else {
                k::relpos_sink_gqa_attn(L.b_q, L.b_r, rel_pad, L.b_sinks, L.b_gate_attn, L.kv_k[(size_t) visit],
                                        L.kv_v[(size_t) visit], d_slot_ids, d_pos, L.b_attn_out, M, ash, cs,
                                        qsel ? L.qsa.ids : nullptr, qsel ? L.qsa.steps : nullptr,
                                        qsel ? L.qsa.use : nullptr, L.qsa.cap);
            }

            if (L.is_strata) {
                loop_linear_strata(L, *L.slayers[(size_t) ip].wo, L.b_attn_out, L.b_wo_raw, M, -1, cs);
            } else {
                const auto& gl = L.glayers[(size_t) ip];
                loop_linear_gguf(L, gl.wo.data, gl.wo.type, gl.wo.n_in, gl.wo.n_out, L.b_attn_out, L.b_wo_raw, M, -1, cs);
            }
            // block-project on this model projects the attention output projection's result (indexed by the physical
            // layer, so a looped layer's every pass): (I - s v v^T) W_o x is what an orthogonalised attn.wo_ud computes,
            // and the projection must come before the short convolution, which mixes each channel over time with its
            // own taps and so does not commute with it.  Its output keeps the fused paths below; a vector switched off
            // for the request leaves b_wo_raw untouched.
            if (k::cvec().covers_block_out(ip, 0)) k::cvec_apply_block_out(L.b_wo_raw, ip, M, D, cs, 0);
            if (!ops_ref && !sp_pad && M == 1 && n_active_slots == 1 && !save_ring) {
                k::sconv4_m1_res_or_block(L.b_wo_raw, sc_layer + L.sconv_attn_off, L.sc_hist_attn[(size_t) visit],
                                          d_slot_ids, L.b_cur,
                                          L.b_blocks + (size_t) vm.n_blocks_pre * (size_t) block_stride, D,
                                          (ip % L.block_size == 0), cs);
            } else if (!ops_ref && !sp_pad && M > 1 && M < 32 && n_active_slots == 1 && !save_ring) {
                k::sconv4_res_or_block_multi(L.b_wo_raw, sc_layer + L.sconv_attn_off, L.sc_hist_attn[(size_t) visit],
                                             d_slot_ids, L.b_cur,
                                             L.b_blocks + (size_t) vm.n_blocks_pre * (size_t) block_stride, M, D,
                                             (ip % L.block_size == 0), cs);
            } else if (fuse_ops) {
                float* block_dst = ip % L.block_size == 0
                                       ? L.b_blocks + (size_t) vm.n_blocks_pre * (size_t) block_stride : nullptr;
                k::shortconv4_multi(L.b_wo_raw, sc_layer + L.sconv_attn_off, nullptr, L.sc_hist_attn[(size_t) visit],
                                    d_active_slots, d_slot_tok_off, d_slot_tok_cnt, d_slot_tok_idx, nullptr,
                                    n_active_slots, D, 0, 0, cs, save_ring ? L.sc_ring_attn[(size_t) visit] : nullptr,
                                    L.ring_cap, M, {L.b_cur, block_dst});
            } else {
                k::shortconv4_multi(L.b_wo_raw, sc_layer + L.sconv_attn_off, nullptr, L.sc_hist_attn[(size_t) visit],
                                    d_active_slots, d_slot_tok_off, d_slot_tok_cnt, d_slot_tok_idx, L.b_wo,
                                    n_active_slots, D, 0, 0, cs, save_ring ? L.sc_ring_attn[(size_t) visit] : nullptr,
                                    save_ring ? L.ring_cap : 0, M);

                if (ip % L.block_size == 0) {
                    strata::gpu::copy_async(L.b_blocks + (size_t) vm.n_blocks_pre * (size_t) block_stride, L.b_cur,
                                            (size_t) M_stride * 4, cs);
                    strata::gpu::copy_async(L.b_cur, L.b_wo, (size_t) M_stride * 4, cs);
                } else {
                    k::add_inplace(L.b_cur, L.b_wo, M_stride, cs);
                }
            }

            const float* mq = L.is_strata ? L.slayers[(size_t) ip].mlp_res_q : L.glayers[(size_t) ip].mlp_res_q;
            if (has_msgs) {
                k::attn_res_mix(L.b_blocks, L.b_cur, mq, L.b_mlp_in, vm.n_blocks_post, block_stride, M, D, 1, L.eps, cs);
                const float* mp = L.b_msgs + 3u * (size_t) M_stride;
                k::loop_ctrl_cat_rms(L.b_mlp_in, mp, L.b_cat, M, D, L.eps, cs);
                if (L.is_strata) {
                    const auto& sl = L.slayers[(size_t) ip];
                    loop_linear_strata(L, *sl.ctrl_down[3], L.b_cat, L.b_ctrl_gate, M, -1, cs);
                    k::loop_ctrl_apply_norm(L.b_mlp_in, mp, L.b_ctrl_gate, sl.ctrl_gain[3], sl.ctrl_forget[3], sl.mlp_norm,
                                            L.b_mlp_in, M, D, L.gate_rank, L.eps, true, cs);
                } else {
                    const auto& gl = L.glayers[(size_t) ip];
                    loop_linear_gguf(L, gl.ctrl_down[3].data, gl.ctrl_down[3].type, gl.ctrl_down[3].n_in,
                                     gl.ctrl_down[3].n_out, L.b_cat, L.b_ctrl_gate, M, -1, cs);
                    k::loop_ctrl_apply_norm(L.b_mlp_in, mp, L.b_ctrl_gate, gl.ctrl_gain[3], gl.ctrl_forget[3],
                                            gl.mlp_norm, L.b_mlp_in, M, D, L.gate_rank, L.eps, true, cs);
                }
            } else {
                const float* mn = L.is_strata ? L.slayers[(size_t) ip].mlp_norm : L.glayers[(size_t) ip].mlp_norm;
                k::attn_res_mix_norm(L.b_blocks, L.b_cur, mq, mn, L.b_mlp_in, vm.n_blocks_post, block_stride, M, D,
                                     L.eps, cs);
            }

            const int k_used = k_for_layer(ip);
            const int ced_nk = (L.ced_native_k > k_used || (!is_prefill && L.ced_theta > 0.0f)) ? L.ced_native_k : 0;
            const float ced_th = (!is_prefill && L.ced_theta > 0.0f) ? L.ced_theta : 0.0f;
            uint32_t* ced_acc =
                (!is_prefill && (L.ced_theta > 0.0f || L.ced_native_k > 0)) ? L.d_ced_active_dec : nullptr;
            const bool fused_moe_post = !ops_ref && !sp_pad && L.is_strata && !L.is_rad && M >= 1 && M < 32 &&
                                        n_active_slots == 1 && !save_ring && !visit_moe_host(ip) &&
                                        !k::cvec().covers(ip);
            if (L.is_strata) {
                const auto& sl = L.slayers[(size_t) ip];
                loop_linear_strata(L, *sl.wrouter, L.b_mlp_in, L.b_r_logits, M, -1, cs);
                k::router_sigmoid_bias_topk(L.b_r_logits, sl.router_bias, L.b_topk_idx, L.b_topk_w,
                                            M, L.E, k_used, (float) spec.expert_weights_scale, cs, ced_nk, ced_th,
                                            ced_acc);
                if (!visit_moe_host(ip)) {
                    if (L.is_rad) loop_run_moe_rad(L, ip, M, k_used, nullptr, cs);
                    else loop_run_moe_strata(L, ip, M, k_used, nullptr, cs, nullptr, fused_moe_post);
                }
            } else {
                const auto& gl = L.glayers[(size_t) ip];
                loop_linear_gguf(L, gl.wrouter.data, gl.wrouter.type, gl.wrouter.n_in, gl.wrouter.n_out, L.b_mlp_in,
                                 L.b_r_logits, M, -1, cs);
                k::router_sigmoid_bias_topk(L.b_r_logits, gl.router_bias, L.b_topk_idx, L.b_topk_w, M, L.E, k_used,
                                            (float) spec.expert_weights_scale, cs, ced_nk, ced_th, ced_acc);
                if (!moe_needs_host) run_gguf_decode_moe_resident(ip, k_used);
            }
            return;
        }

        // part == 2: post-MoE ShortConv + residual add (block-project leaves the experts' output as it is: see part 1)
        const int k_used = k_for_layer(ip);
        if (!ops_ref && !sp_pad && L.is_strata && !L.is_rad && M >= 1 && M < 32 && n_active_slots == 1 && !save_ring &&
            !visit_moe_host(ip) && !k::cvec().covers(ip)) {
            const int32_t* ced_idx = (!is_prefill && L.ced_theta > 0.0f) ? L.b_topk_idx : nullptr;
            if (M == 1) {
                k::moe_reduce_sconv4_add_m1(L.s_moe_yp, sc_layer + L.sconv_mlp_off, L.sc_hist_mlp[(size_t) visit],
                                            d_slot_ids, L.b_cur, D, k_used, cs, ced_idx);
            } else {
                k::moe_reduce_sconv4_add_multi(L.s_moe_yp, sc_layer + L.sconv_mlp_off, L.sc_hist_mlp[(size_t) visit],
                                               d_slot_ids, L.b_cur, M, D, k_used, cs, ced_idx);
            }
            return;
        }
        k::shortconv4_multi(L.b_moe_raw, sc_layer + L.sconv_mlp_off, nullptr, L.sc_hist_mlp[(size_t) visit],
                            d_active_slots, d_slot_tok_off, d_slot_tok_cnt, d_slot_tok_idx, fuse_ops ? nullptr : L.b_moe_out,
                            n_active_slots, D, 0, 0, cs, save_ring ? L.sc_ring_mlp[(size_t) visit] : nullptr,
                            save_ring ? L.ring_cap : 0, M, {fuse_ops ? L.b_cur : nullptr, nullptr});
        if (!fuse_ops) k::add_inplace(L.b_cur, L.b_moe_out, M_stride, cs);
        if (k::cvec().covers(ip)) k::cvec_apply(L.b_cur, ip, M, D, nullptr, 0, nullptr, 0, false, cs);
    };

    auto emit_range_ex = [&](int first_st, int last_st, int m_cur, bool sp_pad) {
        for (int st = first_st; st <= last_st; ++st) emit_stage_ex(st, m_cur, sp_pad);
    };
    auto emit_range = [&](int first_st, int last_st) { emit_range_ex(first_st, last_st, M, false); };

    const bool use_llkv = L.llkv.loaded && is_prefill && logits_mode == 0 && n_active_slots == 1 &&
                          !elastic_step && !rec_ds && M >= L.llkv.min_tokens &&
                          (!L.qsa.loaded || ((positions[0] & 3) == 0 && (M & 3) == 0 && L.qsa.n_new == M / 4));
    const int llkv_exec_passes = !use_llkv ? L.num_passes : (L.llkv.mode == 24 ? 1 : std::min(2, L.num_passes));
    const int llkv_core_len = L.core_end - L.core_start;
    const int llkv_skip_first = L.core_start + llkv_exec_passes * llkv_core_len;
    const int llkv_skip_last = L.core_start + L.num_passes * llkv_core_len - 1;

    auto run_boundary = [&](const PlainModel::LoopState::GraphBoundary& b) -> bool {
        if (b.kind == PlainModel::LoopState::GraphBoundary::kLlkv) {
            loop_run_llkv(L, spec, d_slot_ids, d_pos, slot_ids[0], M, llkv_skip_first, llkv_skip_last,
                          llkv_exec_passes, cs);
            return true;
        }
        if (b.kind == PlainModel::LoopState::GraphBoundary::kQsa) {
            // Full-attention visits never share in_q/in_k: in_q = L.b_in3, in_k = L.b_in3 + M_stride.
            loop_qsa_keys(L, b.qsa_f, L.b_in3 + M_stride, d_pos, M, cs);
            if (qsa_sparse) loop_qsa_select(L, b.qsa_f, L.b_in3, positions, M, cs);
            return true;
        }
        if (L.is_rad) {
            loop_run_moe_rad(L, b.ip, M, b.k_used, pool, cs, &cpu_ms_acc);
            return true;
        }
        if (L.is_strata) {
            loop_run_moe_strata(L, b.ip, M, b.k_used, pool, cs, &cpu_ms_acc);
            return true;
        }
        if (M > std::max(16, self.options().max_t) && run_gguf_prefill_moe) {
            return run_gguf_prefill_moe(b.ip, M, b.k_used, err);
        }
        return run_gguf_decode_moe(b.ip, b.k_used);
    };

    // Build segment ranges around QSA (8 full-attention visits when loaded), optional LLKV skip, and host-MoE boundaries.
    // When !L.qsa.loaded && !moe_needs_host && !use_llkv, seg_ranges has a single monolithic segment [0, last_stage].
    std::vector<std::pair<int, int>> seg_ranges;
    std::vector<PlainModel::LoopState::GraphBoundary> boundaries;
    int64_t graph_moe_pairs = 0;
    {
        int seg_start = 0;
        for (int v = 0; v < L.n_visits; ++v) {
            if (use_llkv && v == llkv_skip_first) {
                seg_ranges.emplace_back(seg_start, 3 * (llkv_skip_first - 1) + 3);
                boundaries.push_back({PlainModel::LoopState::GraphBoundary::kLlkv, 0, -1, 0});
                v = llkv_skip_last;
                seg_start = 3 * (llkv_skip_last + 1) + 1;
                continue;
            }
            const auto& vm = L.visit_meta[(size_t) v];
            if (L.qsa.loaded && vm.qsa_f >= 0) {
                seg_ranges.emplace_back(seg_start, 3 * v + 1);
                boundaries.push_back({PlainModel::LoopState::GraphBoundary::kQsa, vm.ip, vm.qsa_f, 0});
                seg_start = 3 * v + 2;
            }
            if (visit_moe_host(vm.ip)) {
                seg_ranges.emplace_back(seg_start, 3 * v + 2);
                boundaries.push_back({PlainModel::LoopState::GraphBoundary::kMoe, vm.ip, -1, k_for_layer(vm.ip)});
                seg_start = 3 * v + 3;
            } else {
                graph_moe_pairs += (int64_t) M * (int64_t) k_for_layer(vm.ip);
            }
        }
        seg_ranges.emplace_back(seg_start, last_stage);
    }
    if (!is_prefill && (L.ced_theta > 0.0f || L.ced_native_k > 0)) {
        L.ced_dec_token_visits += (int64_t) M * (int64_t) L.n_visits;
    }

    // Short-prefill SYCL/HIP/CUDA Graph capture/replay (W0-4 §2.3, B5):
    // Buckets {16, 32, 64, 128} with pad rows guarded by d_slot_tok_cnt[0]=M and d_pos[M..B)=-1.
    // Step 7 (Unembed + softcap + sample) stays outside the graph.
    const bool use_sp_graph = sp_eligible && !use_llkv && boundaries.empty();
    const bool graph_eligible = (!is_prefill && M < 16 && !any_img && !elastic_step && !use_llkv);
    if (L.cached_graph_epoch != graph_epoch()) {
        L.clear_graphs();
        L.cached_graph_epoch = graph_epoch();
    }
    const PlainModel::LoopState::GraphKey gkey{M, n_active_slots, save_ring, rec_ds, qsa_sparse, moe_needs_host,
                                               is_prefill};
    const bool qsa_step_even = !L.qsa.loaded || L.qsa.n_new == 0;
    if (allow_timing && graph_eligible && qsa_step_even)
        step_form.init_probe(cs, "loop", false, L.n_visits, L.D, 0);   // FP16 KV
    const bool timing_this = allow_timing && graph_eligible && step_form.form() == -1 && qsa_step_even;
    if (timing_this && (!L.has_timing_key || !(L.timing_key == gkey))) {
        // Key changed before 10 homogeneous trials finished (e.g., short BGEN M=2->1, QSA threshold
        // crossing, or DSpark M change): reset the local trial window to the active key so timing
        // always completes cleanly instead of wedging on a stale key.
        L.has_timing_key = true;
        L.timing_key = gkey;
        L.timing_trial = 0;
        L.timing_ms[0] = 0.0;
        L.timing_ms[1] = 0.0;
    }
    const bool want_graph =
        graph_eligible && step_form.form() != 1 && (!timing_this || (L.timing_trial & 1) != 0);

    bool did_graph_setup = false;
    const auto t_step0 = Clock::now();
    if (use_sp_graph) {
        ShortPrefillGraphKey sp_key;
        sp_key.bucket_T = sp_bucket;
        sp_key.exact_T = 0;
        if (positions[0] == 0) sp_key.resume_class = 0;
        else if (positions[0] + M <= 4096) sp_key.resume_class = 1;
        else sp_key.resume_class = 2;
        uint8_t sp_flags = 0;
        if (k::cvec().loaded() && k::cvec_enabled()) sp_flags |= ShortPrefillGraphKey::kFlagCvecOn;
        if (positions[0] + M > L.swa_win) sp_flags |= ShortPrefillGraphKey::kFlagSwaActive;
        if (L.is_rad) sp_flags |= ShortPrefillGraphKey::kFlagRadF16Path;
        if (save_ring) sp_flags |= ShortPrefillGraphKey::kFlagLowp16Path;
        sp_key.flags = sp_flags;

        uint64_t fp = fnv1a64_init();
        fp = fnv1a64_mix(fp, static_cast<uint64_t>(L.max_batch));
        fp = fnv1a64_ptr(fp, L.b_meta);
        fp = fnv1a64_ptr(fp, L.d_short_meta);
        fp = fnv1a64_ptr(fp, L.b_raw_emb);
        fp = fnv1a64_ptr(fp, L.b_cur);
        fp = fnv1a64_ptr(fp, L.b_blocks);
        fp = fnv1a64_ptr(fp, L.b_h_norm);
        fp = fnv1a64_ptr(fp, L.b_in3);
        fp = fnv1a64_ptr(fp, L.b_q);
        fp = fnv1a64_ptr(fp, L.b_k);
        fp = fnv1a64_ptr(fp, L.b_v);
        fp = fnv1a64_ptr(fp, L.b_mlp_in);
        fp = fnv1a64_ptr(fp, L.b_moe_raw);
        fp = fnv1a64_ptr(fp, L.x16_dev);
        if (!L.kv_k.empty()) fp = fnv1a64_ptr(fp, L.kv_k[0]);
        if (!L.kv_v.empty()) fp = fnv1a64_ptr(fp, L.kv_v[0]);
        if (!L.sc_hist_k.empty()) fp = fnv1a64_ptr(fp, L.sc_hist_k[0]);
        if (!L.sc_hist_v.empty()) fp = fnv1a64_ptr(fp, L.sc_hist_v[0]);
        if (!L.sc_hist_attn.empty()) fp = fnv1a64_ptr(fp, L.sc_hist_attn[0]);
        if (!L.sc_hist_mlp.empty()) fp = fnv1a64_ptr(fp, L.sc_hist_mlp[0]);
        if (!L.visit_kv_stride.empty()) fp = fnv1a64_mix(fp, static_cast<uint64_t>(L.visit_kv_stride[0]));
        sp_key.buf_fingerprint = fp;

        const int active_slot = slot_ids[0];
        const size_t kv_hist_floats = 3u * (size_t) kv_dim;
        const size_t d_hist_floats = 3u * (size_t) D;
        const size_t per_visit_floats = 2u * kv_hist_floats + 2u * d_hist_floats;
        std::vector<float> sc_bak;
        ShortPrefillGraphCache::VerifyHooks vhooks;
        vhooks.save_state = [&](std::string& verr) -> bool {
            if (!strata::gpu::stream_sync(cs)) {
                verr = std::string("plain loop: verify sync: ") + strata::gpu::last_error();
                return false;
            }
            sc_bak.resize((size_t) L.n_visits * per_visit_floats);
            for (int v = 0; v < L.n_visits; ++v) {
                float* dst = sc_bak.data() + (size_t) v * per_visit_floats;
                const size_t kv_off = (size_t) active_slot * kv_hist_floats;
                const size_t d_off = (size_t) active_slot * d_hist_floats;
                if (!strata::gpu::copy(dst, L.sc_hist_k[(size_t) v] + kv_off, kv_hist_floats * sizeof(float)) ||
                    !strata::gpu::copy(dst + kv_hist_floats, L.sc_hist_v[(size_t) v] + kv_off,
                                       kv_hist_floats * sizeof(float)) ||
                    !strata::gpu::copy(dst + 2u * kv_hist_floats, L.sc_hist_attn[(size_t) v] + d_off,
                                       d_hist_floats * sizeof(float)) ||
                    !strata::gpu::copy(dst + 2u * kv_hist_floats + d_hist_floats, L.sc_hist_mlp[(size_t) v] + d_off,
                                       d_hist_floats * sizeof(float))) {
                    verr = std::string("plain loop: verify save sconv: ") + strata::gpu::last_error();
                    return false;
                }
            }
            return true;
        };
        vhooks.restore_state = [&](std::string& verr) -> bool {
            if (!strata::gpu::stream_sync(cs)) {
                verr = std::string("plain loop: verify restore sync: ") + strata::gpu::last_error();
                return false;
            }
            if (!sc_bak.empty()) {
                for (int v = 0; v < L.n_visits; ++v) {
                    const float* src = sc_bak.data() + (size_t) v * per_visit_floats;
                    const size_t kv_off = (size_t) active_slot * kv_hist_floats;
                    const size_t d_off = (size_t) active_slot * d_hist_floats;
                    if (!strata::gpu::copy(L.sc_hist_k[(size_t) v] + kv_off, src, kv_hist_floats * sizeof(float)) ||
                        !strata::gpu::copy(L.sc_hist_v[(size_t) v] + kv_off, src + kv_hist_floats,
                                           kv_hist_floats * sizeof(float)) ||
                        !strata::gpu::copy(L.sc_hist_attn[(size_t) v] + d_off, src + 2u * kv_hist_floats,
                                           d_hist_floats * sizeof(float)) ||
                        !strata::gpu::copy(L.sc_hist_mlp[(size_t) v] + d_off, src + 2u * kv_hist_floats + d_hist_floats,
                                           d_hist_floats * sizeof(float))) {
                        verr = std::string("plain loop: verify restore sconv: ") + strata::gpu::last_error();
                        return false;
                    }
                }
            }
            (void) strata::gpu::memset_async(L.b_h_norm, 0, (size_t) sp_bucket * (size_t) D * sizeof(float), cs);
            (void) strata::gpu::memset_async(L.b_cur, 0, (size_t) sp_bucket * (size_t) D * sizeof(float), cs);
            return strata::gpu::stream_sync(cs);
        };
        vhooks.read_output = [&](std::vector<float>& dst, std::string& verr) -> bool {
            if (!strata::gpu::stream_sync(cs)) {
                verr = std::string("plain loop: verify output sync: ") + strata::gpu::last_error();
                return false;
            }
            dst.resize((size_t) M * (size_t) D);
            if (!strata::gpu::copy(dst.data(), L.b_h_norm, dst.size() * sizeof(float))) {
                verr = std::string("plain loop: verify read output: ") + strata::gpu::last_error();
                return false;
            }
            return true;
        };
        if (!L.short_prefill_graphs.run_monolithic(
                sp_key, cs, L.kv_layout_epoch, 0,
                [&](bool fg, std::string&) -> bool {
                    emit_range_ex(0, last_stage, fg ? (int) sp_bucket : M, fg);
                    return true;
                },
                vhooks, "xestrata (inkling2_loop)", err))
            return false;
        if (graph_moe_pairs > 0) {
            if (L.is_strata) L.strata_hits += graph_moe_pairs;
            else L.gguf_hits += graph_moe_pairs;
        }
    } else if (graph_eligible && step_form.form() != 1) {
        if (L.graphs.size() >= 16 && L.graphs.find(gkey) == L.graphs.end()) L.clear_graphs();
        auto& plan = L.graphs[gkey];
        if (!want_graph || !plan.warmed) {
            if (want_graph) did_graph_setup = true;
            // Warmup straight run (or straight trial while timing graph vs direct submit).
            plan.warmed = true;
            for (size_t si = 0; si < seg_ranges.size(); ++si) {
                emit_range(seg_ranges[si].first, seg_ranges[si].second);
                if (si < boundaries.size() && !run_boundary(boundaries[si])) return false;
            }
        } else if (!plan.segs.empty()) {
            // Cached static graph replay.
            for (size_t si = 0; si < plan.segs.size(); ++si) {
                if (!strata::gpu::graph_launch(plan.segs[si], cs)) {
                    err = std::string("plain loop: graph launch: ") + strata::gpu::last_error();
                    return false;
                }
                if (si < plan.boundaries.size() && !run_boundary(plan.boundaries[si])) return false;
            }
            if (graph_moe_pairs > 0) {
                if (L.is_strata) L.strata_hits += graph_moe_pairs;
                else L.gguf_hits += graph_moe_pairs;
            }
        } else {
            did_graph_setup = true;
            // One-time capture + lockstep launch of each segment (atomic straight fallback on any capture failure).
            bool capturing_ok = true;
            std::vector<strata::gpu::Graph*> cap_segs;
            cap_segs.reserve(seg_ranges.size());
            for (size_t si = 0; si < seg_ranges.size(); ++si) {
                if (capturing_ok) {
                    (void) strata::gpu::stream_sync(cs);
                    strata::gpu::Graph* g = nullptr;
                    bool seg_ok = strata::gpu::begin_capture(cs);
                    if (seg_ok) {
                        try {
                            emit_range(seg_ranges[si].first, seg_ranges[si].second);
                        } catch (const std::exception& e) {
                            strata::gpu::abandon_capture(cs);
                            seg_ok = false;
                            if (!L.graph_disabled_log) {
                                std::fprintf(stderr, "xestrata (inkling2_loop): graph capture failed (%s); "
                                                     "using direct submit\n", e.what());
                                L.graph_disabled_log = true;
                            }
                        }
                        if (seg_ok && !strata::gpu::end_capture(cs, &g)) {
                            seg_ok = false;
                            if (!L.graph_disabled_log) {
                                std::fprintf(stderr, "xestrata (inkling2_loop): graph capture failed (%s); "
                                                     "using direct submit\n", strata::gpu::last_error());
                                L.graph_disabled_log = true;
                            }
                        }
                    } else if (!L.graph_disabled_log) {
                        std::fprintf(stderr, "xestrata (inkling2_loop): graph capture failed (%s); "
                                             "using direct submit\n", strata::gpu::last_error());
                        L.graph_disabled_log = true;
                    }
                    if (seg_ok && g != nullptr) {
                        cap_segs.push_back(g);
                        if (!strata::gpu::graph_launch(g, cs)) {
                            err = std::string("plain loop: graph launch: ") + strata::gpu::last_error();
                            for (auto* cg : cap_segs) strata::gpu::graph_destroy(cg);
                            return false;
                        }
                    } else {
                        for (auto* cg : cap_segs) strata::gpu::graph_destroy(cg);
                        cap_segs.clear();
                        capturing_ok = false;
                        step_form.select(1);
                        emit_range(seg_ranges[si].first, seg_ranges[si].second);
                    }
                } else {
                    emit_range(seg_ranges[si].first, seg_ranges[si].second);
                }
                if (si < boundaries.size() && !run_boundary(boundaries[si])) {
                    for (auto* cg : cap_segs) strata::gpu::graph_destroy(cg);
                    return false;
                }
            }
            if (capturing_ok) {
                plan.segs = std::move(cap_segs);
                plan.boundaries = std::move(boundaries);
            }
        }
    } else {
        for (size_t si = 0; si < seg_ranges.size(); ++si) {
            emit_range(seg_ranges[si].first, seg_ranges[si].second);
            if (si < boundaries.size() && !run_boundary(boundaries[si])) return false;
        }
    }
    if (!elastic_err.empty()) {
        err = std::move(elastic_err);
        return false;
    }

    // 6. Optional DSpark context update (kept outside the static graph: slot_ids_host and gemm_ vary per step)
    if (rec_ds) {
        if (dspark_prompt_end >= 0) {
            L.dspark.record_context_prefill(L.b_taps4, d_slot_ids, d_pos, slot_ids, M, positions[0], dspark_prompt_end,
                                            dspark_is_last);
        } else {
            L.dspark.record_context(L.b_taps4, d_slot_ids, d_pos, slot_ids, M);
        }
    }

    // 7. Unembed + softcap + sample
    if (logits_mode > 0) {
        const int V_un = L.V_un;
        auto unembed_rows = [&](const float* x_src, int rc) {
            if (L.is_strata) {
                loop_linear_strata(L, *L.s_unembed, x_src, L.b_logits, rc, V_un, cs);
            } else {
                loop_linear_gguf(L, L.gguf_head.data, L.gguf_head.type, L.gguf_head.n_in, L.gguf_head.n_out,
                                 x_src, L.b_logits, rc, V_un, cs);
            }
            self.guard_logits(L.b_logits, rc, V_un, cs);
            k::logit_softcap(L.b_logits, (int64_t) rc * V_un, (float) spec.final_logit_softcap, cs);
        };

        if (logits_mode == 1) {
            unembed_rows(L.b_h_norm + (size_t) (M - 1) * (size_t) D, 1);
            if (out_logits != nullptr) strata::gpu::copy_async(out_logits, L.b_logits, (size_t) V_un * 4, cs);
            if (out_toks != nullptr) {
                k::SamplerParams p = sp_rows ? sp_rows[M - 1] : L.sampler;
                p.counter = (uint64_t) positions[M - 1];
                p.logit_bias = L.logit_bias_dev;
                p.logit_bias_alt = L.logit_bias_alt_dev;
                p.logit_bias_alt_mask = (L.logit_bias_alt_dev != nullptr && M - 1 < 64)
                                            ? ((L.logit_bias_alt_mask >> (M - 1)) & 1ull)
                                            : 0ull;
                p.allowed = L.allowed_dev;
                k::sample_tokens(L.b_logits, 1, V_un, L.hist_dev, L.hist_len, p, L.b_out_tok, cs);
                strata::gpu::copy_async(out_toks, L.b_out_tok, 4, cs);
            }
        } else {
            for (int r0 = 0; r0 < M; r0 += L.logit_cap) {
                const int rc = std::min(L.logit_cap, M - r0);
                unembed_rows(L.b_h_norm + (size_t) r0 * (size_t) D, rc);
                if (out_logits != nullptr)
                    strata::gpu::copy_async(out_logits + (size_t) r0 * (size_t) V_un, L.b_logits,
                                            (size_t) rc * (size_t) V_un * 4, cs);
                if (out_toks != nullptr) {
                    if (sp_rows != nullptr) {
                        std::vector<k::SamplerParams> sps((size_t) rc);
                        for (int j = 0; j < rc; ++j) {
                            sps[(size_t) j] = sp_rows[r0 + j];
                            sps[(size_t) j].counter = (uint64_t) positions[r0 + j];
                            const int sl = slot_ids[r0 + j];
                            if (sl >= 0 && sl < L.total_slots && L.slot_bias_dev[(size_t) sl] != nullptr)
                                sps[(size_t) j].logit_bias = L.slot_bias_dev[(size_t) sl];
                        }
                        strata::gpu::copy_async(L.slot_sp_dev, sps.data(), (size_t) rc * sizeof(k::SamplerParams), cs);
                        k::sample_token_rows(L.b_logits, rc, V_un, nullptr, 0, L.slot_sp_dev, L.b_out_tok, cs);
                    } else {
                        k::SamplerParams p = L.sampler;
                        p.counter = (uint64_t) positions[r0];
                        p.logit_bias = L.logit_bias_dev;
                        p.logit_bias_alt = L.logit_bias_alt_dev;
                        p.logit_bias_alt_mask = (L.logit_bias_alt_dev != nullptr && r0 < 64)
                                                    ? (L.logit_bias_alt_mask >> r0)
                                                    : 0ull;
                        p.allowed = L.allowed_dev;
                        const bool cap_cands = L.capture_cands && L.d_cand != nullptr && L.h_cand != nullptr &&
                                               r0 + rc <= L.cand_cap && !p.greedy && p.temperature > 0.0f;
                        if (L.bonus_sampler_on && M >= 2 && r0 + rc == M) {
                            if (rc > 1) {
                                if (cap_cands) {
                                    k::sample_candidates(L.b_logits, rc - 1, V_un, L.hist_dev, L.hist_len, p,
                                                         L.d_cand + r0, L.b_out_tok, cs);
                                } else {
                                    k::sample_tokens(L.b_logits, rc - 1, V_un, L.hist_dev, L.hist_len, p, L.b_out_tok,
                                                     cs);
                                }
                            }
                            k::SamplerParams bp = L.bonus_sampler;
                            bp.counter = (uint64_t) positions[M - 1];
                            bp.logit_bias = L.logit_bias_dev;
                            bp.logit_bias_alt = L.logit_bias_alt_dev;
                            bp.logit_bias_alt_mask = (L.logit_bias_alt_dev != nullptr && M - 1 < 64)
                                                         ? ((L.logit_bias_alt_mask >> (M - 1)) & 1ull)
                                                         : 0ull;
                            const size_t words = ((size_t) V_un + 31) / 32;
                            bp.allowed = (L.allowed_dev != nullptr && L.allowed_rows >= M)
                                             ? L.allowed_dev + (size_t) (M - 1) * words
                                             : L.allowed_dev;
                            const int32_t* b_hist = (bp.penalty_last_n > 0) ? L.hist_dev : nullptr;
                            const int b_hlen = b_hist != nullptr ? L.hist_len : 0;
                            if (cap_cands) {
                                k::sample_candidates(L.b_logits + (size_t) (rc - 1) * (size_t) V_un, 1, V_un, b_hist,
                                                     b_hlen, bp, L.d_cand + (r0 + rc - 1), L.b_out_tok + (rc - 1), cs);
                            } else {
                                k::sample_tokens(L.b_logits + (size_t) (rc - 1) * (size_t) V_un, 1, V_un, b_hist,
                                                 b_hlen, bp, L.b_out_tok + (rc - 1), cs);
                            }
                        } else if (cap_cands) {
                            k::sample_candidates(L.b_logits, rc, V_un, L.hist_dev, L.hist_len, p, L.d_cand + r0,
                                                 L.b_out_tok, cs);
                        } else {
                            k::sample_tokens(L.b_logits, rc, V_un, L.hist_dev, L.hist_len, p, L.b_out_tok, cs);
                        }
                        if (cap_cands) {
                            strata::gpu::copy_async(L.h_cand + r0, L.d_cand + r0,
                                                    (size_t) rc * sizeof(k::SampleCandidates), cs);
                        }
                    }
                    strata::gpu::copy_async(out_toks + r0, L.b_out_tok, (size_t) rc * 4, cs);
                }
                if (!strata::gpu::stream_sync(cs)) {
                    err = std::string("plain loop: ") + strata::gpu::last_error();
                    return false;
                }
            }
        }
    }

    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain loop: ") + strata::gpu::last_error();
        return false;
    }
    if (timing_this && step_form.form() == -1 && !did_graph_setup) {
        const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_step0).count();
        const double gpu_ms = std::max(0.0, total_ms - cpu_ms_acc);
        if (L.timing_trial >= 2) L.timing_ms[(L.timing_trial & 1) == 0 ? 1 : 0] += gpu_ms;
        if (++L.timing_trial == 10) {
            const int chosen = L.timing_ms[1] < L.timing_ms[0] ? 1 : 0;
            step_form.select(chosen);
            std::fprintf(stderr, "xestrata (inkling2_loop): the decode loop %s (timed: %.2f ms with a graph, "
                                 "%.2f ms without)\n",
                         chosen == 1 ? "without a graph" : "with a graph", L.timing_ms[0] / 4.0,
                         L.timing_ms[1] / 4.0);
        }
    }
    return true;
}

void PlainModel::loop_drop_short_prefill_graphs() {
    if (loop_ != nullptr) loop_->short_prefill_graphs.clear(cs_);
}

bool PlainModel::loop_forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits,
                              std::string& err, bool /*defer*/) {
    LoopState& L = *loop_;
    std::vector<int32_t> sids((size_t) T, 0), posv((size_t) T);
    for (int t = 0; t < T; ++t) posv[(size_t) t] = (int32_t) (pos + t);
    const bool rec = L.dspark.loaded();
    return run_loop_forward(*this, L, spec_, cache_, res_, src_, pool_, emb_rows_, cs_, step_form_,
                            /*allow_timing=*/true, tokens, sids.data(), posv.data(), T, (out || logits) ? 2 : 0, out,
                            logits, rec, nullptr, {}, err);
}

bool PlainModel::loop_prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                             std::string& err) {
    LoopState& L = *loop_;
    if (n <= 0) { err = "plain loop: empty prompt"; return false; }

    const bool use_gguf_prefill = !L.is_strata && !L.gguf_f32_situ && n > std::max(16, opt_.max_t);
    bool borrowed = false;
    int64_t chunk_cap = L.max_batch;
    if (use_gguf_prefill) {
        if (prompt_borrow(std::min<int64_t>(n, L.max_batch), err)) {
            borrowed = true;
            chunk_cap = std::min<int64_t>(L.max_batch, pb_.T);
        } else {
            err.clear();
        }
    }

    auto gguf_prefill_moe = [&](int ip, int M, int k_used, std::string& perr) -> bool {
        if (!borrowed) return false;
        strata::gpu::copy_async(pb_.hn, L.b_mlp_in, (size_t) M * (size_t) L.D * 4, cs_);
        if (!pb_.int8 || pb_.f16) k::f32_to_f16_bulk(pb_.hn, pb_.x16, (int64_t) M * L.D, cs_);
        strata::gpu::copy_async(pb_.ids, L.b_topk_idx, (size_t) M * (size_t) k_used * 4, cs_);
        strata::gpu::copy_async(pb_.w, L.b_topk_w, (size_t) M * (size_t) k_used * 4, cs_);
        PromptRouted st{};
        if (!prompt_routed(ip, M, /*cpu_share=*/true, /*large_share=*/false, L.E, nullptr, [](int) {}, st, perr,
                           k_used))
            return false;
        k::native_moe_combine_multi(pb_.parts, pb_.w, nullptr, L.b_moe_raw, L.D, k_used, M, cs_);
        return true;
    };

    const bool ds_loaded = L.dspark.loaded();
    const bool ds_all_swa = ds_loaded && L.dspark.all_layers_swa();
    const int ds_end = (int) (pos + n);
    const int ds_keep = ds_loaded ? L.dspark.swa_keep_from(ds_end) : 0;
    for (int64_t off = 0; off < n; ) {
        const int64_t rem = n - off;
        const int64_t cur_pos = pos + off;
        int M = (int) std::min<int64_t>(chunk_cap, rem);
        if (L.llkv.loaded && rem > chunk_cap) {
            // Keep LLKV intermediate chunks aligned to 4-token QSA blocks and preserve >= 64 tokens for the final 48L chunk.
            if ((cur_pos & 3) != 0) {
                M = (int) (4 - (cur_pos & 3));
            } else {
                if (rem - M < 64 && chunk_cap - 64 >= L.llkv.min_tokens) {
                    M = (int) ((chunk_cap - 64) & ~int64_t(3));
                } else {
                    M = (int) (M & ~int64_t(3));
                }
                if (M < 4) M = (int) std::min<int64_t>(chunk_cap, rem);
            }
        }
        const bool is_last = (off + M == n);
        const int chunk_pos0 = (int) cur_pos;
        const bool rec = ds_loaded && (!ds_all_swa || is_last || chunk_pos0 + M > ds_keep);
        std::vector<int32_t> sids((size_t) M, 0), posv((size_t) M);
        for (int i = 0; i < M; ++i) posv[(size_t) i] = (int32_t) (pos + off + i);
        const bool ok = run_loop_forward(*this, L, spec_, cache_, res_, src_, pool_, emb_rows_, cs_, step_form_,
                                         /*allow_timing=*/false, tokens + off, sids.data(), posv.data(), M,
                                         is_last ? 1 : 0, is_last ? out : nullptr, is_last ? logits : nullptr, rec,
                                         nullptr,
                                         borrowed ? std::function<bool(int, int, int, std::string&)>(gguf_prefill_moe)
                                                  : std::function<bool(int, int, int, std::string&)>{},
                                         err, ds_end, is_last, /*is_prefill=*/true);
        if (!ok) {
            if (borrowed) { std::string rerr; (void) prompt_return(rerr); }
            return false;
        }
        off += M;
        if (prompt_progress_) prompt_progress_(off, n);
    }

    if (L.dspark_shortlist && L.dspark_shortlist->active() && L.dspark_unemb_dev != nullptr) {
        L.dspark_shortlist->seed_tokens(tokens, n, L.dspark_unemb_dev, cs_);
    }
    if (borrowed && !prompt_return(err)) return false;
    return true;
}

bool PlainModel::loop_forward_slots(const int32_t* tokens, const int* slot, const int64_t* pos,
                                    const k::SamplerParams* sp, int T, int32_t* out, std::string& err) {
    LoopState& L = *loop_;
    std::vector<int32_t> sids((size_t) T), posv((size_t) T);
    for (int t = 0; t < T; ++t) {
        sids[(size_t) t] = L.map_slot(slot[t]);
        posv[(size_t) t] = (int32_t) pos[t];
    }
    return run_loop_forward(*this, L, spec_, cache_, res_, src_, pool_, emb_rows_, cs_, step_form_,
                            /*allow_timing=*/true, tokens, sids.data(), posv.data(), T, 2, out, nullptr, false, sp, {},
                            err);
}

namespace {

void dspark_conf_thresholds(const PlainOptions& opt, float& min_p, float& min_cum_p) {
    auto parse_env_f = [](const char* name, float def) -> float {
        const char* v = strata::env_get(name);
        if (v == nullptr || v[0] == 0) return def;
        char* end = nullptr;
        const float f = std::strtof(v, &end);
        return end == v ? def : std::clamp(f, 0.0f, 1.0f);
    };
    min_p = parse_env_f("DSPARK_MIN_P", 0.45f);
    min_cum_p = parse_env_f("DSPARK_CUM_P", 0.25f);
    if (opt.spec_window == "min-p" && opt.spec_min_p > 0.0) {
        min_p = (float) std::clamp(opt.spec_min_p, 0.0, 1.0);
    }
}

}  // namespace

bool PlainModel::loop_spec_start(int32_t first, int64_t pos, std::string& err, bool no_mtp) {
    LoopState& L = *loop_;
    L.pending_tok = first;
    L.pending_pos = pos;
    L.pending_drafts.clear();
    L.pending_draft_dists.clear();
    if (L.dspark_shortlist && L.dspark_shortlist->active() && L.dspark_unemb_dev != nullptr) {
        L.dspark_shortlist->observe_tokens(&first, 1, L.dspark_unemb_dev, cs_);
    }
    if (!no_mtp && L.dspark.loaded() && pos > 0 && pos + L.dspark.config().block_rows < L.max_ctx) {
        const auto t0 = Clock::now();
        L.dspark.set_draft_sampling(L.sampler, opt_.coupled_draft);
        const int max_d = opt_.spec >= 2 ? std::min(L.dspark.config().block_rows - 1, opt_.spec - 1)
                                         : (L.dspark.config().block_rows - 1);
        float min_p = 0.0f, min_cum_p = 0.0f;
        dspark_conf_thresholds(opt_, min_p, min_cum_p);
        std::vector<int32_t> d((size_t) std::max(1, max_d));
        const int nd = L.dspark.draft_block(0, first, (int) pos, d.data(), max_d, min_p, min_cum_p);
        L.spec_ms_draft += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        L.pending_drafts.assign(d.begin(), d.begin() + nd);
        if (L.dspark.n_draft_dists() > 0 && L.dspark.draft_dists() != nullptr) {
            const int nc = std::min(nd, L.dspark.n_draft_dists());
            L.pending_draft_dists.assign(L.dspark.draft_dists(), L.dspark.draft_dists() + nc);
        }
    }
    (void) err;
    return true;
}

bool PlainModel::loop_spec_step(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit,
                                float* logits, std::string& err, const int32_t* follow, const int32_t* ext,
                                int n_ext, int /*match*/, bool no_mtp) {
    LoopState& L = *loop_;
    n_emit = 0;
    if (limit <= 0 || L.pending_tok < 0) return true;
    const int32_t* draft_ptr = nullptr;
    int nd = 0;
    if (ext != nullptr && n_ext > 0) {
        draft_ptr = ext;
        nd = std::min(n_ext, (int) std::min<int64_t>(limit - 1, L.ring_cap - 1));
    } else if (!no_mtp && !L.pending_drafts.empty()) {
        draft_ptr = L.pending_drafts.data();
        nd = std::min((int) L.pending_drafts.size(), (int) std::min<int64_t>(limit - 1, L.ring_cap - 1));
    }

    int M = 1 + nd;
    std::vector<int32_t> win((size_t) M), sids((size_t) M, 0), posv((size_t) M), out((size_t) M);
    win[0] = L.pending_tok;
    posv[0] = (int32_t) L.pending_pos;
    for (int i = 0; i < nd; ++i) {
        win[(size_t) i + 1u] = draft_ptr[i];
        posv[(size_t) i + 1u] = (int32_t) (L.pending_pos + 1 + i);
    }
    const auto pcut = strata::program::cut_window_at_phase(phase_sampling_, cur_phase_, win.data(), M);
    if (pcut.T < M) {
        M = pcut.T;
        nd = M - 1;
        win.resize((size_t) M);
        sids.resize((size_t) M);
        posv.resize((size_t) M);
        out.resize((size_t) M);
    }
    if (pcut.split_bonus) {
        const auto bsp = strata::program::resolve_phase_sampling(base_sampler_, phase_sampling_, pcut.bonus_phase,
                                                                 phase_grammar_, phase_hist_n_);
        if (!strata::program::same_phase_sampling(L.sampler, bsp)) loop_set_bonus_sampler(&bsp);
        else loop_set_bonus_sampler(nullptr);
    } else {
        loop_set_bonus_sampler(nullptr);
    }

    // Snapshot ShortConv before verify window if needed.
    const int kv_dim = L.NKV * L.HD;
    const size_t sc_kv_bytes = (size_t) (L.sconv_k - 1) * (size_t) kv_dim * 4;
    const size_t sc_d_bytes = (size_t) (L.sconv_k - 1) * (size_t) L.D * 4;
    if (nd > 0) {
        for (int v = 0; v < L.n_visits; ++v) {
            strata::gpu::copy_async(L.sc_snap_k[(size_t) v], L.sc_hist_k[(size_t) v], sc_kv_bytes, cs_);
            strata::gpu::copy_async(L.sc_snap_v[(size_t) v], L.sc_hist_v[(size_t) v], sc_kv_bytes, cs_);
            strata::gpu::copy_async(L.sc_snap_attn[(size_t) v], L.sc_hist_attn[(size_t) v], sc_d_bytes, cs_);
            strata::gpu::copy_async(L.sc_snap_mlp[(size_t) v], L.sc_hist_mlp[(size_t) v], sc_d_bytes, cs_);
        }
    }

    const bool sampled = !L.sampler.greedy && L.sampler.temperature > 0.0f;
    const bool from_dspark = (ext == nullptr || n_ext <= 0) && !no_mtp && !L.pending_draft_dists.empty();
    int valid_trav_nd = 0;
    if (sampled && opt_.coupled_draft && strata::core::draft_verify_traversal_active() && from_dspark &&
        follow == nullptr && nd > 0) {
        const int cap_d = std::min(nd, (int) L.pending_draft_dists.size());
        while (valid_trav_nd < cap_d &&
               strata::spec::draft_dist_binds(L.pending_draft_dists[(size_t) valid_trav_nd], L.sampler.seed,
                                              (uint64_t) (L.pending_pos + valid_trav_nd), win[(size_t) valid_trav_nd + 1u],
                                              L.V_un)) {
            ++valid_trav_nd;
        }
        if (valid_trav_nd > 0 && L.cand_cap < M) {
            strata::gpu::free(L.d_cand);
            strata::gpu::free(L.h_cand);
            L.d_cand = nullptr;
            L.h_cand = nullptr;
            L.cand_cap = 0;
            const int want = std::max(M, (int) k::kWindowMaxT);
            if (!strata::gpu::alloc_device(&L.d_cand, (size_t) want * sizeof(k::SampleCandidates)) ||
                !strata::gpu::alloc_host(&L.h_cand, (size_t) want * sizeof(k::SampleCandidates))) {
                strata::gpu::free(L.d_cand);
                strata::gpu::free(L.h_cand);
                L.d_cand = nullptr;
                L.h_cand = nullptr;
                loop_set_bonus_sampler(nullptr);
                err = "plain loop: traversal candidate staging allocation failed";
                return false;
            }
            L.cand_cap = want;
        }
    }

    const auto t0 = Clock::now();
    bool fwd_ok = false;
    {
        struct LoopCandGuard {
            bool& flag;
            ~LoopCandGuard() { flag = false; }
        } guard{L.capture_cands};
        L.capture_cands = (valid_trav_nd > 0);
        fwd_ok = run_loop_forward(*this, L, spec_, cache_, res_, src_, pool_, emb_rows_, cs_, step_form_,
                                  /*allow_timing=*/true, win.data(), sids.data(), posv.data(), M, 2, out.data(),
                                  logits, L.dspark.loaded(), nullptr, {}, err);
    }
    loop_set_bonus_sampler(nullptr);
    if (!fwd_ok) return false;
    if (valid_trav_nd > 0 && L.h_cand != nullptr && M <= strata::spec::kTravMaxRows) {
        strata::spec::TargetRowView rows[strata::spec::kTravMaxRows];
        for (int t = 0; t < M; ++t) {
            rows[t].ids = L.h_cand[t].ids;
            rows[t].val = L.h_cand[t].val;
            rows[t].n = L.h_cand[t].count;
        }
        (void) strata::spec::trav_verify_chain(win.data(), M, L.pending_draft_dists.data(), valid_trav_nd, rows,
                                               L.V_un, L.sampler.seed, (uint64_t) L.pending_pos, out.data());
    }
    L.spec_ms_check += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    auto is_stop = [&](int32_t t) { return std::find(stop.begin(), stop.end(), t) != stop.end(); };
    int kept = 0;
    for (int i = 0; i < M; ++i) {
        const int32_t tok = follow ? follow[i] : out[(size_t) i];
        emitted[kept++] = tok;
        if (i == nd || tok != draft_ptr[i] || is_stop(tok) || kept >= limit) break;
    }
    n_emit = kept;
    advance_phase(emitted, kept);

    // O(1) ShortConv + DSpark rollback when any draft was rejected.
    ++L.spec_windows;
    L.spec_drafted += nd;
    L.spec_accepted += kept - 1;
    if (nd > 0) {
        if (kept <= nd) {
            const int step_idx = kept - 1;
            for (int v = 0; v < L.n_visits; ++v) {
                strata::gpu::copy_async(L.sc_hist_k[(size_t) v],
                                        L.sc_ring_k[(size_t) v] + (size_t) step_idx * (size_t) (L.sconv_k - 1) * (size_t) kv_dim,
                                        sc_kv_bytes, cs_);
                strata::gpu::copy_async(L.sc_hist_v[(size_t) v],
                                        L.sc_ring_v[(size_t) v] + (size_t) step_idx * (size_t) (L.sconv_k - 1) * (size_t) kv_dim,
                                        sc_kv_bytes, cs_);
                strata::gpu::copy_async(L.sc_hist_attn[(size_t) v],
                                        L.sc_ring_attn[(size_t) v] + (size_t) step_idx * (size_t) (L.sconv_k - 1) * (size_t) L.D,
                                        sc_d_bytes, cs_);
                strata::gpu::copy_async(L.sc_hist_mlp[(size_t) v],
                                        L.sc_ring_mlp[(size_t) v] + (size_t) step_idx * (size_t) (L.sconv_k - 1) * (size_t) L.D,
                                        sc_d_bytes, cs_);
            }
            if (L.dspark.loaded()) L.dspark.rollback_slot(0, step_idx);
        }
    }

    L.pending_pos += kept;
    L.pending_tok = emitted[kept - 1];
    L.pending_drafts.clear();
    L.pending_draft_dists.clear();
    if (L.dspark_shortlist && L.dspark_shortlist->active() && L.dspark_unemb_dev != nullptr && kept > 0) {
        L.dspark_shortlist->observe_tokens(emitted, kept, L.dspark_unemb_dev, cs_);
    }
    const bool will_draft = !no_mtp && L.dspark.loaded() && !is_stop(L.pending_tok) && kept < limit &&
                            L.pending_pos + L.dspark.config().block_rows < L.max_ctx;
    if (will_draft) {
        const auto td0 = Clock::now();
        L.dspark.set_draft_sampling(L.sampler, opt_.coupled_draft);
        const int max_d = opt_.spec >= 2 ? std::min(L.dspark.config().block_rows - 1, opt_.spec - 1)
                                         : (L.dspark.config().block_rows - 1);
        float min_p = 0.0f, min_cum_p = 0.0f;
        dspark_conf_thresholds(opt_, min_p, min_cum_p);
        std::vector<int32_t> d((size_t) std::max(1, max_d));
        const int nnew = L.dspark.draft_block(0, L.pending_tok, (int) L.pending_pos, d.data(), max_d, min_p, min_cum_p);
        L.spec_ms_draft += std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
        L.pending_drafts.assign(d.begin(), d.begin() + nnew);
        if (L.dspark.n_draft_dists() > 0 && L.dspark.draft_dists() != nullptr) {
            const int nc = std::min(nnew, L.dspark.n_draft_dists());
            L.pending_draft_dists.assign(L.dspark.draft_dists(), L.dspark.draft_dists() + nc);
        }
    } else if (nd > 0 && kept <= nd) {
        strata::gpu::stream_sync(cs_);
    }
    return true;
}

bool PlainModel::loop_save_state(int64_t tokens, Snapshot& snap, std::string& err, int slot) {
    LoopState& L = *loop_;
    if (L.elastic_kv && L.elastic_kv->enabled() && tokens > L.elastic_kv->dev_cap()) {
        err = "plain loop: save_state beyond Tier-0 VRAM is not supported when 3-tier elastic KV is active";
        return false;
    }
    const int s = L.map_slot(slot);
    if (!strata::gpu::stream_sync(cs_)) { err = "plain loop: save sync failed"; return false; }
    snap.tokens = tokens;
    snap.parts.clear();
    snap.typesize.clear();
    const int kv_dim = L.NKV * L.HD;
    const size_t sc_kv_b = (size_t) (L.sconv_k - 1) * (size_t) kv_dim * 4;
    const size_t sc_d_b = (size_t) (L.sconv_k - 1) * (size_t) L.D * 4;
    auto push_copy = [&](const void* src, size_t bytes, uint8_t ts) -> bool {
        snap.parts.emplace_back(bytes);
        snap.typesize.push_back(ts);
        return bytes == 0 || strata::gpu::copy(snap.parts.back().data(), src, bytes);
    };
    for (int v = 0; v < L.n_visits; ++v) {
        const int stride = L.visit_kv_stride[(size_t) v];
        const int64_t cells = std::min<int64_t>(tokens, stride);
        const size_t kv_b = (size_t) cells * (size_t) kv_dim * 2;
        const size_t kv_off = (size_t) s * (size_t) stride * (size_t) kv_dim;
        if (!push_copy(L.kv_k[(size_t) v] + kv_off, kv_b, 2) ||
            !push_copy(L.kv_v[(size_t) v] + kv_off, kv_b, 2) ||
            !push_copy(L.sc_hist_k[(size_t) v] + (size_t) s * (size_t) (L.sconv_k - 1) * (size_t) kv_dim, sc_kv_b, 4) ||
            !push_copy(L.sc_hist_v[(size_t) v] + (size_t) s * (size_t) (L.sconv_k - 1) * (size_t) kv_dim, sc_kv_b, 4) ||
            !push_copy(L.sc_hist_attn[(size_t) v] + (size_t) s * (size_t) (L.sconv_k - 1) * (size_t) L.D, sc_d_b, 4) ||
            !push_copy(L.sc_hist_mlp[(size_t) v] + (size_t) s * (size_t) (L.sconv_k - 1) * (size_t) L.D, sc_d_b, 4)) {
            err = "plain loop: save_state copy failed";
            return false;
        }
    }
    return true;
}

bool PlainModel::loop_restore_state(const Snapshot& snap, std::string& err) {
    LoopState& L = *loop_;
    if ((int) snap.parts.size() != L.n_visits * 6) {
        err = "plain loop: snapshot part count mismatch";
        return false;
    }
    size_t pi = 0;
    for (int v = 0; v < L.n_visits; ++v) {
        auto copy_part = [&](void* dst) -> bool {
            const auto& p = snap.parts[pi++];
            return p.empty() || strata::gpu::copy(dst, p.data(), p.size());
        };
        if (!copy_part(L.kv_k[(size_t) v]) || !copy_part(L.kv_v[(size_t) v]) ||
            !copy_part(L.sc_hist_k[(size_t) v]) || !copy_part(L.sc_hist_v[(size_t) v]) ||
            !copy_part(L.sc_hist_attn[(size_t) v]) || !copy_part(L.sc_hist_mlp[(size_t) v])) {
            err = "plain loop: restore_state copy failed";
            return false;
        }
    }
    L.pending_tok = -1;
    L.pending_drafts.clear();
    L.pending_draft_dists.clear();
    return true;
}

bool PlainModel::loop_copy_session(int from, int to, int64_t tokens, bool recurrent_only, std::string& err) {
    LoopState& L = *loop_;
    if (!recurrent_only && L.elastic_kv && L.elastic_kv->enabled() && tokens > L.elastic_kv->dev_cap()) {
        err = "plain loop: copy_session beyond Tier-0 VRAM is not supported when 3-tier elastic KV is active";
        return false;
    }
    const int sf = L.map_slot(from), st = L.map_slot(to);
    if (sf == st) return true;
    const int kv_dim = L.NKV * L.HD;
    const size_t sc_kv_elems = (size_t) (L.sconv_k - 1) * (size_t) kv_dim;
    const size_t sc_d_elems = (size_t) (L.sconv_k - 1) * (size_t) L.D;
    for (int v = 0; v < L.n_visits; ++v) {
        if (!recurrent_only) {
            const int stride = L.visit_kv_stride[(size_t) v];
            const int64_t cells = std::min<int64_t>(tokens, stride);
            const size_t kv_b = (size_t) cells * (size_t) kv_dim * 2;
            if (kv_b > 0) {
                strata::gpu::copy_async(L.kv_k[(size_t) v] + (size_t) st * (size_t) stride * (size_t) kv_dim,
                                        L.kv_k[(size_t) v] + (size_t) sf * (size_t) stride * (size_t) kv_dim, kv_b, cs_);
                strata::gpu::copy_async(L.kv_v[(size_t) v] + (size_t) st * (size_t) stride * (size_t) kv_dim,
                                        L.kv_v[(size_t) v] + (size_t) sf * (size_t) stride * (size_t) kv_dim, kv_b, cs_);
            }
        }
        strata::gpu::copy_async(L.sc_hist_k[(size_t) v] + (size_t) st * sc_kv_elems,
                                L.sc_hist_k[(size_t) v] + (size_t) sf * sc_kv_elems, sc_kv_elems * 4, cs_);
        strata::gpu::copy_async(L.sc_hist_v[(size_t) v] + (size_t) st * sc_kv_elems,
                                L.sc_hist_v[(size_t) v] + (size_t) sf * sc_kv_elems, sc_kv_elems * 4, cs_);
        strata::gpu::copy_async(L.sc_hist_attn[(size_t) v] + (size_t) st * sc_d_elems,
                                L.sc_hist_attn[(size_t) v] + (size_t) sf * sc_d_elems, sc_d_elems * 4, cs_);
        strata::gpu::copy_async(L.sc_hist_mlp[(size_t) v] + (size_t) st * sc_d_elems,
                                L.sc_hist_mlp[(size_t) v] + (size_t) sf * sc_d_elems, sc_d_elems * 4, cs_);
    }
    if (!strata::gpu::stream_sync(cs_)) { err = "plain loop: copy_session failed"; return false; }
    return true;
}

size_t PlainModel::loop_state_bytes(int64_t tokens) const {
    const LoopState& L = *loop_;
    const int kv_dim = L.NKV * L.HD;
    size_t total = 0;
    for (int v = 0; v < L.n_visits; ++v) {
        const int64_t cells = std::min<int64_t>(tokens, L.visit_kv_stride[(size_t) v]);
        total += (size_t) cells * (size_t) kv_dim * 4;
        total += (size_t) (L.sconv_k - 1) * (size_t) (2 * kv_dim + 2 * L.D) * 4;
    }
    return total;
}

int PlainModel::loop_batch_slot_count() const { return loop_->batch_slots; }
int PlainModel::loop_drafts() const { return loop_->dspark.loaded() ? (loop_->dspark.config().block_rows - 1) : 0; }
int PlainModel::loop_window_drafts() const { return loop_->ring_cap - 1; }
bool PlainModel::has_qsa() const noexcept {
    return (loop_ != nullptr && loop_->qsa.loaded) || sparse_qsa_;
}
bool PlainModel::has_dspark() const noexcept { return loop_ != nullptr && loop_->dspark.loaded(); }

void PlainModel::set_qsa_enabled(bool on, int slot) {
    if (loop_ != nullptr && loop_->qsa.loaded) {
        if (slot < -1) {
            std::fill(loop_->qsa.slot_on.begin(), loop_->qsa.slot_on.end(), on ? 1 : 0);
        } else {
            loop_->qsa.slot_on[(size_t) loop_->map_slot(slot)] = on ? 1 : 0;
        }
        return;
    }
    if (!sparse_qsa_) return;
    qsa_runtime_on_ = on;
    for (auto& st : next_) st->qsa_runtime_on_ = on;
}

std::string PlainModel::loop_build() const { return loop_ ? loop_->build_label : std::string(); }

std::vector<int32_t> PlainModel::loop_eos_tokens() const {
    if (!loop_) return {};
    std::vector<int32_t> out = {loop_->eos_id};
    if (loop_->eot_id != loop_->eos_id) out.push_back(loop_->eot_id);
    return out;
}

bool PlainModel::loop_selfcheck(std::string& err) {
    if (!loop_) { err = "plain loop: not loaded"; return false; }
    if (!loop_reset(err)) return false;
    LoopState& L = *loop_;
    const int32_t tok = 1, sid = 0, pos = 0;
    int32_t out = -1;
    std::vector<float> logits((size_t) L.V_un, 0.0f);
    if (!run_loop_forward(*this, L, spec_, cache_, res_, src_, pool_, emb_rows_, cs_, step_form_,
                          /*allow_timing=*/false, &tok, &sid, &pos, 1, 2, &out, logits.data(), L.dspark.loaded(),
                          nullptr, {}, err))
        return false;
    for (float v : logits) {
        if (!std::isfinite(v)) { err = "plain loop: non-finite logit in selfcheck"; return false; }
    }
    return loop_reset(err);
}

bool PlainModel::loop_embed_token(int32_t tok, float* dst) const {
    if (!loop_->is_strata) return embed(tok, -1, dst);
    const LoopState& L = *loop_;
    strata::gpu::copy_async(L.b_tok_ids, &tok, 4, cs_);
    if (L.is_rad) {
        iqr::embed_lookup(L.rad_embed, L.b_tok_ids, 1, L.b_raw_emb, L.D, cs_);
    } else {
        const auto& emb_t = L.strunk.at("model.llm.embed.weight");
        k::strata_embed_lookup(emb_t.fmt, emb_t.dev_ptr, L.V_pad, L.D, L.b_tok_ids, L.b_raw_emb, 1, cs_);
    }
    strata::gpu::copy_async(dst, L.b_raw_emb, (size_t) L.D * 4, cs_);
    return strata::gpu::stream_sync(cs_);
}

bool PlainModel::loop_set_logit_bias(const std::vector<float>& bias, std::string& err) {
    LoopState& L = *loop_;
    if (bias.empty()) {
        strata::gpu::free(L.logit_bias_dev);
        L.logit_bias_dev = nullptr;
        return true;
    }
    if ((int) bias.size() != L.V_un) { err = "plain loop: logit bias size mismatch"; return false; }
    if (L.logit_bias_dev == nullptr && !strata::gpu::alloc_device((void**) &L.logit_bias_dev, bias.size() * 4)) {
        err = "plain loop: no VRAM for logit bias";
        return false;
    }
    return strata::gpu::copy(L.logit_bias_dev, bias.data(), bias.size() * 4);
}

bool PlainModel::loop_set_logit_bias_alt(const std::vector<float>& bias, std::string& err) {
    LoopState& L = *loop_;
    if (bias.empty()) {
        strata::gpu::free(L.logit_bias_alt_dev);
        L.logit_bias_alt_dev = nullptr;
        L.logit_bias_alt_mask = 0;
        return true;
    }
    if ((int) bias.size() != L.V_un) { err = "plain loop: alternate logit bias size mismatch"; return false; }
    if (L.logit_bias_alt_dev == nullptr && !strata::gpu::alloc_device((void**) &L.logit_bias_alt_dev, bias.size() * 4)) {
        err = "plain loop: no VRAM for alternate logit bias";
        return false;
    }
    return strata::gpu::copy(L.logit_bias_alt_dev, bias.data(), bias.size() * 4);
}

void PlainModel::loop_set_logit_bias_alt_mask(uint64_t mask) {
    loop_->logit_bias_alt_mask = mask;
}

bool PlainModel::loop_set_allowed(const uint32_t* row, std::string& err) {
    return loop_set_allowed_rows(row, row ? 1 : 0, err);
}

bool PlainModel::loop_set_allowed_rows(const uint32_t* rows, int T, std::string& err) {
    LoopState& L = *loop_;
    if (rows == nullptr || T <= 0) {
        strata::gpu::free(L.allowed_dev);
        L.allowed_dev = nullptr;
        L.allowed_rows = 0;
        return true;
    }
    const size_t words = (size_t) ((L.V_un + 31) / 32) * (size_t) T;
    if (T > L.allowed_rows) {
        strata::gpu::free(L.allowed_dev);
        L.allowed_dev = nullptr;
        if (!strata::gpu::alloc_device((void**) &L.allowed_dev, words * 4)) {
            err = "plain loop: no VRAM for allowed mask";
            return false;
        }
        L.allowed_rows = T;
    }
    return strata::gpu::copy(L.allowed_dev, rows, words * 4);
}

bool PlainModel::loop_set_history(const int32_t* tokens, int n, std::string& err) {
    LoopState& L = *loop_;
    if (tokens == nullptr || n <= 0) { L.hist_len = 0; return true; }
    if (n > L.hist_len) {
        strata::gpu::free(L.hist_dev);
        L.hist_dev = nullptr;
        if (!strata::gpu::alloc_device((void**) &L.hist_dev, (size_t) n * 4)) {
            err = "plain loop: no VRAM for penalty history";
            return false;
        }
    }
    L.hist_len = n;
    return strata::gpu::copy(L.hist_dev, tokens, (size_t) n * 4);
}

void PlainModel::loop_set_slot_history(int slot, const int32_t* tail, int64_t n) {
    LoopState& L = *loop_;
    const int s = L.map_slot(slot);
    if (tail == nullptr || n <= 0) L.slot_hist[(size_t) s].clear();
    else L.slot_hist[(size_t) s].assign(tail, tail + n);
}

bool PlainModel::loop_set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    LoopState& L = *loop_;
    const int s = L.map_slot(slot);
    if (bias.empty()) {
        strata::gpu::free(L.slot_bias_dev[(size_t) s]);
        L.slot_bias_dev[(size_t) s] = nullptr;
        return true;
    }
    if ((int) bias.size() != L.V_un) { err = "plain loop: slot logit bias size mismatch"; return false; }
    if (L.slot_bias_dev[(size_t) s] == nullptr &&
        !strata::gpu::alloc_device((void**) &L.slot_bias_dev[(size_t) s], bias.size() * 4)) {
        err = "plain loop: no VRAM for slot logit bias";
        return false;
    }
    return strata::gpu::copy(L.slot_bias_dev[(size_t) s], bias.data(), bias.size() * 4);
}

void PlainModel::loop_set_sampler(const k::SamplerParams& sp) {
    loop_->sampler = sp;
    loop_->bonus_sampler_on = false;
}
void PlainModel::loop_set_bonus_sampler(const k::SamplerParams* sp) {
    if (sp != nullptr) {
        loop_->bonus_sampler = *sp;
        loop_->bonus_sampler_on = true;
    } else {
        loop_->bonus_sampler_on = false;
    }
}

bool PlainModel::loop_prompt_warm(std::string& err) {
    auto& L = *loop_;
    if (!L.is_strata || L.slayers.empty() || opt_.prompt_chunk <= 0) return true;
    // Only disposable projection scratch, not the recurrence, convolution histories or paged KV.
    try {
        auto& q = Runtime::get().stream(cs_);
        const int cap = (int) std::min<int64_t>(L.max_batch, opt_.prompt_chunk);
        // Run the real dispatch so FP16 products use Gemm's in-process choices and Wave 1 tune_cache keys.
        // A cache hit restores the choice, not the device code/library residency; still submit the product.
        std::set<int> bands{std::min(cap, 32), std::min(cap, 256), cap};
        if (L.is_rad && loop_linear_gemm_enabled()) {
            bands.insert(std::min(cap, 16));
            bands.insert(std::min(cap, 1024));
        }
        for (const int rows : bands) {
            q.memset(L.b_in3, 0, (size_t) rows * L.D * sizeof(float));
            q.memset(L.b_cat, 0, (size_t) rows * L.D * 2 * sizeof(float));
            q.memset(L.b_attn_out, 0, (size_t) rows * L.NH * L.HD * sizeof(float));
            std::set<std::tuple<int, int64_t, int64_t, int, int, int, bool>> seen;
            auto warm = [&](const art::StrataTensorMeta* w, const float* x, float* y) {
                if (!w || !w->dev_ptr) return;
                const auto* iw = w->fmt == kRadFmtIqr ? reinterpret_cast<const iqr::WeightDev*>(w->dev_ptr) : nullptr;
                if (!seen.emplace(w->fmt, w->rows(), w->cols(), iw ? (int) iw->form.kind : 0,
                                  iw ? (int) iw->form.scale : 0, iw ? iw->form.bits : 0,
                                  iw && iw->form.rotated).second) return;
                loop_linear_strata(L, *w, x, y, rows, -1, cs_);
            };
            for (const auto& sl : L.slayers) {
                warm(sl.wq, L.b_in3, L.b_q);
                warm(sl.wk, L.b_in3, L.b_k_raw);
                warm(sl.wv, L.b_in3, L.b_v_raw);
                warm(sl.wr, L.b_in3, L.b_r);
                warm(sl.wsink, L.b_in3, L.b_sinks);
                warm(sl.wgate_attn, L.b_in3, L.b_gate_attn);
                warm(sl.wk_dyn, L.b_in3, L.b_kd_taps);
                warm(sl.wv_dyn, L.b_in3, L.b_vd_taps);
                warm(sl.wo, L.b_attn_out, L.b_wo_raw);
                warm(sl.wrouter, L.b_in3, L.b_r_logits);
                for (const auto* ctrl : sl.ctrl_down) warm(ctrl, L.b_cat, L.b_ctrl_gate);
            }
        }
        q.wait_and_throw();
    } catch (const std::exception& e) {
        err = std::string("plain loop: warming prompt products: ") + e.what();
        return false;
    }
    return true;
}

int64_t PlainModel::loop_slots() const { return loop_->is_strata ? (int64_t) loop_->n_vram_experts : cache_.slots(); }
int64_t PlainModel::loop_resident() const {
    if (loop_->is_strata) return loop_->n_vram_experts;
    int64_t n = 0;
    for (int32_t r : res_) n += (r >= 0);
    return n;
}
int64_t PlainModel::loop_hits() const { return loop_->is_strata ? loop_->strata_hits : loop_->gguf_hits; }
int64_t PlainModel::loop_misses() const { return loop_->is_strata ? loop_->strata_misses : loop_->gguf_misses; }
int64_t PlainModel::loop_swaps() const { return 0; }
int64_t PlainModel::loop_offloaded() const { return loop_->is_strata ? 0 : loop_->gguf_offloaded; }
int64_t PlainModel::loop_ram_reads() const { return loop_->is_strata ? loop_->strata_misses : loop_->gguf_ram_reads; }
int64_t PlainModel::loop_file_reads() const { return loop_->is_strata ? 0 : loop_->gguf_file_reads; }
uint64_t PlainModel::loop_file_read_bytes() const { return loop_->is_strata ? 0 : loop_->gguf_file_bytes; }
int64_t PlainModel::loop_spec_windows() const { return loop_->spec_windows; }
int64_t PlainModel::loop_spec_drafted() const { return loop_->spec_drafted; }
int64_t PlainModel::loop_spec_accepted() const { return loop_->spec_accepted; }
double PlainModel::loop_spec_ms_check() const { return loop_->spec_ms_check; }
double PlainModel::loop_spec_ms_draft() const { return loop_->spec_ms_draft; }
int64_t PlainModel::loop_pending_pos() const { return loop_->pending_pos; }
const std::vector<int32_t>& PlainModel::loop_pending_drafts() const { return loop_->pending_drafts; }

}  // namespace strata::core
