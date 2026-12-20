// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/plain_prompt_glm5.cpp - GLM-5.3-Flash's prompt in chunks of batched products (PlainModel::prompt).
//
// The block of plain_glm5.cpp (after llama.cpp's glm5-next graph at f9a95ae; MIT License, Copyright (c) 2023-2026 The
// ggml authors, see third_party/main/ggml/LICENSE), T tokens at a time: every projection a matrix product of the
// chunk's rows (the int8 products where the weight's type and shape are theirs, else the weight dequantized to FP16),
// the mHC, the KDA's convolutions, gates and norms, the indexer, the MLA attention and the router the window's
// kernels over the chunk's rows (they take any number of rows), the KDA recurrence in one scan, the routed
// experts grouped by expert (prompt_routed).  The state is left as the windows leave it: the KDA recurrence and
// convolution histories, the indexer's cells and pooled keys and the MLA latent of the chunk's positions.
#include "strata/core/plain_model.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cvec.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/share_rules.hpp"
#include "strata/platform/env.hpp"
#include "plain_prompt.hpp"
#include "other_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <vector>

namespace strata::core {

namespace k = strata::kernels;

namespace {
constexpr float kL2Eps = 1e-6f;   // llama.cpp's FLA l2 norm
constexpr int kF32 = 0, kBF16 = 30;
int file_type(int t) { return t == k::kNativeQ6KRows ? 14 : t == k::kNativeQ8Rows ? 8 : t; }
size_t head_bytes(int type, int n_in, int n_out) {
    if (type == kBF16) return (size_t) n_in * (size_t) n_out * 2;
    if (type == kF32) return (size_t) n_in * (size_t) n_out * 4;
    return k::native_mmvq_weight_bytes(file_type(type), n_in, n_out);
}
}  // namespace

bool PlainModel::prompt_chunks_glm5(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                                    std::string& err, int64_t c_begin, int64_t c_end, const float* hand_in) {
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, H = s.n_head, S = s.kda_head_dim, C = H * S, E = s.n_expert, K = moe_kp();
    const int64_t HK = s.ssm_n_group, HV = s.ssm_dt_rank;
    const int64_t QLR = s.q_lora_rank, KVR = s.kv_lora_rank, QK = s.key_length_mla, VD = s.value_length_mla;
    const int64_t QK_NOPE = QK - g_qk_rope_;
    const int64_t IH = s.idx_n_head, ID = s.idx_key_length, HC = g_hc_;
    const float eps = (float) s.rms_eps, hc_eps = (float) s.hc_eps;
    const float gscale = g_pre_post_ ? 2.0f : 1.0f;
    const int iters = (int) s.hc_sinkhorn_iters;
    const int kpool = s.idx_kpool > 0 ? (int) s.idx_kpool : 1;
    const int topk = s.idx_top_k > 0 ? (int) s.idx_top_k : (int) opt_.max_cells;
    const k::QsaShapes qs = attn_shapes();   // the step records' positions (glm5_idx_steps reads kStepPos only)
    const bool opt = prefill::other_prefill_opt();
    const bool fp32_ref = prefill::prefill_fp32_ref_enabled();
    prefill::log_prefill_fp32_ref_once();
    k::QsaShapes sel;
    sel.idx_block = kpool;
    sel.idx_top_k = topk;
    strata::gpu::Stream cs = cs_;
    PromptGemm& pg = prompt_gemm();
    prefill::Gemm& gm = pg.gemm;
    const bool matrix = prefill::other_prefill_matrix(cs);
    // Same maximum input width as the GLM layout in prompt_carve.
    const int64_t x16_elems = P.T * std::max<int64_t>({N, s.ssm_d_inner, HC * N, H * VD, s.n_ff,
                                                      s.n_ff_shexp, C, QLR, KVR, s.n_ff_exp,
                                                      has_mtp_ ? 2 * N : int64_t{0}});
    const prefill::ActSlot x_slot{P.x16, static_cast<uint64_t>(x16_elems) * 2};
    // x [T][n_in] (ldx a row) through the weight into y [T][n_out] (ldy a row): F32/BF16 directly, int8 where the
    // weight's type and shape are the int8 products', else from an FP16 copy of x (contiguous rows)
    static const bool dense_env = [] {   // STRATA_PLAIN_DENSE_MMQ=0: every dense product from FP16
        const char* v = strata::env_get("PLAIN_DENSE_MMQ");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool dense_on = dense_env && prefill::mmq::chosen();
    auto prod = [&](int type, const void* w, int64_t n_in, int64_t n_out, const float* x, int64_t ldx, float* y,
                    int64_t T, int64_t ldy) {
        if (type == kF32 || fp32_ref) {
            prefill::other_project_f32(type, w, x, ldx, y, ldy, T, n_out, n_in,
                                        reinterpret_cast<float*>(gm.scratch()), gm.scratch_elems() / 2, cs);
            return;
        }
        if (type == kBF16 && ldx == n_in) {
            const auto x_bf16 = x_slot.bind(prefill::ActDtype::BF16, T, n_in);
            prefill::to_bf16(x, x_bf16.as_bf16(), T * n_in, cs);
            gm.bf16(x_bf16.as_bf16(), static_cast<const uint16_t*>(w), y, T, n_out, n_in, ldy);
            return;
        }
        if (dense_on && prefill::mmq::supported(type) && n_out % 128 == 0 && n_in % 32 == 0) {
            prefill::mmq::quantize(x, nullptr, P.xq, type, n_in, ldx, T, cs);
            prefill::mmq::Product p;
            p.w = w; p.type = type; p.w_rows = n_out; p.w_cols = n_in; p.n = 1; p.xq = P.xq;
            p.bounds = P.dense_bounds; p.ids = P.identity; p.total_rows = T; p.max_rows = T;
            p.dst = y; p.ld_dst = ldy;
            pg.mmq.run(p, cs);
            return;
        }
        if (ldx != n_in) throw std::runtime_error("plain prompt (MLA/DSA): an FP16 product of strided rows");
        const auto x_f16 = x_slot.bind(prefill::ActDtype::FP16, T, n_in);
        kernels::f32_to_f16_bulk(x, x_f16.as_f16(), T * n_in, cs);
        const prefill::ActSlot tail{x_f16.as_f16() + T * n_in, x_slot.cap_bytes - x_f16.used_bytes()};
        if (matrix && ldy == n_out && prefill::other_project_16(gm, x_f16, type, w, tail, y, n_out)) return;
        if (matrix && type == 1)
            gm.f16_llm(x_f16.as_f16(), static_cast<const uint16_t*>(w), y, T, n_out, n_in, false, ldy);
        else
            gm.native(x_f16.as_f16(), type, w, y, T, n_out, n_in, ldy);
    };
    auto dense = [&](const W& w, const float* x, float* y, int64_t T, int64_t ldy = 0) {
        prod(w.type, w.data, w.n_in, w.n_out, x, w.n_in, y, T, ldy > 0 ? ldy : w.n_out);
    };
    // GatedNorm / RMSNorm for a prompt chunk: small chunks run the fused single-WG kernel; longer chunks use tiled
    // f32_gemm_rows so the rank-R gating matrices are read once per chunk instead of once per token.
    auto gnorm_p = [&](const GatedNormW& g, const float* plain_w, const float* x, float* out_buf, int64_t dim,
                       int64_t in_stride, int64_t T, float scale, bool add_to_out, float* tmp = nullptr) {
        if (g.gated()) {
            if (T <= 16) {
                k::glm5_gated_rms_norm(x, g.w, g.gate_up, g.gate_down, out_buf, dim, s.norm_gate_rank, in_stride, T,
                                       eps, scale, add_to_out, cs);
                return;
            }
            float* cur = add_to_out ? tmp : out_buf;
            if (in_stride > 0 && in_stride != dim)
                k::glm5_rms_norm_strided(x, g.w, cur, dim, in_stride, T, eps, cs);
            else
                k::native_qsa_rms_norm_weighted(x, g.w, cur, (int) dim, (int) T, eps, cs);
            k::f32_gemm_rows(cur, dim, g.gate_up, P.g_gn_h, s.norm_gate_rank, dim, s.norm_gate_rank, T, cs);
            k::glm5_silu_inplace(P.g_gn_h, T * s.norm_gate_rank, cs);
            k::f32_gemm_rows(P.g_gn_h, s.norm_gate_rank, g.gate_down, P.g_gn_g, dim, s.norm_gate_rank, dim, T, cs);
            k::glm5_sigmoid_gate_mul(cur, P.g_gn_g, out_buf, T * dim, scale, add_to_out, cs);
            return;
        }
        if (add_to_out) {
            if (in_stride > 0 && in_stride != dim)
                k::glm5_rms_norm_strided(x, plain_w, tmp, dim, in_stride, T, eps, cs);
            else
                k::native_qsa_rms_norm_weighted(x, plain_w, tmp, (int) dim, (int) T, eps, cs);
            k::add_inplace(out_buf, tmp, T * dim, cs, scale);
            return;
        }
        if (in_stride > 0 && in_stride != dim)
            k::glm5_rms_norm_strided(x, plain_w, out_buf, dim, in_stride, T, eps, cs);
        else
            k::native_qsa_rms_norm_weighted(x, plain_w, out_buf, (int) dim, (int) T, eps, cs);
        if (scale != 1.0f) k::scale_inplace(out_buf, T * dim, scale, cs);
    };
    // the routed experts' CPU share, as the Qwen-family chunks take it (plain_prompt.cpp)
    static const bool cpu_env = [] {
        const char* v = strata::env_get("PLAIN_CPU_SHARE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const double share_setting = strata::prefill::cpu_share_setting();
    const bool cpu_share = cpu_env && share_setting != 0.0 &&
                           (share_setting > 0.0 || (split_.c > 0.0 && split_.p > 0.0)) && P.cpu_cap > 0;
    static const bool profile = strata::env_get("PROMPT_PROFILE") != nullptr;
    // 0 KDA (its parts 5 projections, 6 convolutions and gates, 7 recurrence, 8 output), 1 DSA projections (its parts
    // 12 indexer scores, 13 top-k, 14 MLA attention), 2 grouping, 3 experts, 4 shared expert / mHC / dense FFN
    double stage_ms[17] = {};   // 9 the chunk's staging, 10 the head, 11 what is left at the end
    auto t_mark = std::chrono::steady_clock::now();
    auto mark = [&](int stage) {
        if (!profile) return;
        strata::gpu::stream_sync(cs);
        if (pg.xs != nullptr) strata::gpu::stream_sync(pg.xs);   // the experts' copies too
        const auto now = std::chrono::steady_clock::now();
        stage_ms[stage] += std::chrono::duration<double, std::milli>(now - t_mark).count();
        t_mark = now;
    };
    auto stage_inputs = [&](const int32_t* ids, int64_t rows, int64_t p0, int64_t available, bool mtp,
                            const float* hand) {
        if (first() || mtp) {
            if (opt) {
                if (!prompt_embed(ids, rows, p0, P, err, available, mtp)) return false;
            } else {
                if (!mtp || mtp_emb_ == nullptr) embed_ahead(ids, available);
                for (int64_t i = 0; i < rows; ++i) {
                    if (!embed(ids[std::min(i, available - 1)], p0 + i, P.emb + i * N, mtp)) {
                        err = "plain prompt: embedding decode failed";
                        return false;
                    }
                }
                if (!strata::gpu::copy_async(P.x, P.emb, (size_t) (rows * N) * sizeof(float), cs)) {
                    err = std::string("plain prompt: embedding upload: ") + strata::gpu::last_error();
                    return false;
                }
            }
            mark(mtp ? 16 : 15);
        } else if (!strata::gpu::copy_async(HC > 1 ? P.g_hs : P.x, hand, (size_t) (rows * hand_w_) * 4, cs)) {
            err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
            return false;
        }
        if (opt) {
            k::glm5_prompt_steps(P.g_steps, P.dense_bounds, p0, rows, kpool, topk, cs);
        } else {
            k::qsa_prompt_steps(P.steps, nullptr, nullptr, P.dense_bounds, p0, rows, qs, cs);
            k::glm5_idx_steps(P.steps, rows, kpool, topk, P.g_steps, cs);
        }
        return true;
    };
    PromptRouted rst;
    if (!pg.identity) {
        prefill::mmq::iota(P.identity, P.T * K, cs);
        pg.identity = true;
    }
    try {
        const int64_t L = n_moe_;
        std::vector<int32_t> routes(prompt_routed_.empty() ? 0 : (size_t) (L * P.T * K));
        const int64_t c_last = std::min(n, c_end);
        // the rows handed on, into this stage's own pinned memory (and its rows out from there); XESTRATA_TP2_PEER
        // (prompt_split): read where they are and written on into the next stage's, both pinned on the two GPUs
        if (!first() && c_last > c_begin) {
            if (hand_in == nullptr) {
                err = "plain prompt: missing incoming stage handoff buffer";
                return false;
            }
            if (!hand_in_peer_)
                std::memcpy(hand_host_, hand_in, (size_t) ((c_last - c_begin) * hand_w_) * 4);
        }
        for (int64_t c0 = c_begin; c0 < c_last; c0 += P.T) {
            const int64_t T = std::min<int64_t>(P.T, c_last - c0), p0 = pos + c0;
            float* hand = hand_host_ != nullptr ? hand_host_ + (c0 - c_begin) * hand_w_ : nullptr;
            float* hand_wr = hand_out_ != nullptr ? hand_out_ + (c0 - c_begin) * hand_w_ : hand;
            if (!stage_inputs(tokens + c0, T, p0, T, false, hand_in_peer_ ? hand_in + (c0 - c_begin) * hand_w_ : hand))
                return false;
            if (first() && HC > 1) k::glm5_hc_init(P.x, P.g_hs, N, T, cs);
            mark(9);
            // pre-block read: mHC 4-stream mix or single-stream GatedNorm / RMSNorm into hn
            auto read_norm = [&](const W& fn, const float* scale, const float* base, const GatedNormW& g,
                                 const float* norm) {
                if (HC > 1) {
                    if (fn.type == 0 && T > 8) {
                        k::glm5_hc4_route_pre_norm(P.g_hs, static_cast<const float*>(fn.data), scale, base, eps, hc_eps,
                                                   iters, norm, eps, P.g_post, P.g_comb, nullptr, P.hn, nullptr, N, T,
                                                   cs);
                    } else {
                        dense(fn, P.g_hs, P.g_mixes, T);
                        k::glm5_hc_pre(P.g_hs, P.g_mixes, scale, base, eps, hc_eps, iters, P.g_y, P.g_post, P.g_comb, N,
                                       T, cs);
                        k::native_qsa_rms_norm_weighted(P.g_y, norm, P.hn, (int) N, (int) T, eps, cs);
                    }
                } else {
                    gnorm_p(g, norm, P.x, P.hn, N, 0, T, gscale, false);
                }
            };
            auto swiglu = [&](const GBlock& b, float* dst) {   // gate / up from hn, the clamp, down
                const int64_t FW = b.ffn_gate.n_out;
                dense(b.ffn_gate, P.hn, P.g_ffg, T);
                dense(b.ffn_up, P.hn, P.g_ffu, T);
                k::glm5_swiglu_clamp(P.g_ffg, P.g_ffu, P.g_ffg, T * FW, b.clamp, cs);
                dense(b.ffn_down, P.g_ffg, dst, T);
            };
            for (int64_t l = lb_; l < le_; ++l) {
                const GBlock& b = gblocks_[(size_t) l];
                read_norm(b.hc_attn_fn, b.hc_attn_scale, b.hc_attn_base, b.attn_norm_g, b.attn_norm);
                if (b.kda) {
                    float* state = gdn_state_[(size_t) b.idx];
                    float* conv = gdn_conv_[(size_t) b.idx];
                    const int64_t hist = C * (s.ssm_d_conv - 1);
                    dense(b.q, P.hn, P.g_q, T);
                    dense(b.k, P.hn, P.g_k, T);
                    dense(b.v, P.hn, P.g_v, T);
                    dense(b.f_a, P.hn, P.g_fa, T);
                    dense(b.g_a, P.hn, P.g_ga, T);
                    dense(b.beta, P.hn, P.g_beta, T);
                    dense(b.f_b, P.g_fa, P.g_f, T);
                    dense(b.g_b, P.g_ga, P.g_g2, T);
                    mark(5);
                    k::glm5_kda_conv(P.g_q, conv, b.conv_q, P.g_qc, C, T, true, cs);
                    k::glm5_kda_conv(P.g_k, conv + hist, b.conv_k, P.g_kc, C, T, true, cs);
                    k::glm5_kda_conv(P.g_v, conv + 2 * hist, b.conv_v, P.g_vc, C, T, true, cs);
                    k::glm5_l2_heads(P.g_qc, H, kL2Eps, T, cs);
                    k::glm5_l2_heads(P.g_kc, H, kL2Eps, T, cs);
                    k::glm5_kda_gate(P.g_f, b.dt, b.a, (float) s.kda_gate_lower_bound, P.g_gate, H, S, T, cs);
                    // the gate takes at most 65535 values a launch: the chunk's H T in slices (64 heads: a chunk past 1023
                    // tokens refused every prompt longer than that)
                    for (int64_t r = 0; r < H * T; r += 65535)
                        k::native_gdn_beta_gate(P.g_beta + r, (int) std::min<int64_t>(65535, H * T - r), cs);
                    mark(6);
                    k::glm5_kda_scan(state, P.g_qc, P.g_kc, P.g_vc, P.g_gate, P.g_beta, P.g_o, H, T, cs);
                    mark(7);
                    k::glm5_kda_out(P.g_o, P.g_g2, b.o_norm, eps, P.g_oy, H, T, cs);
                    dense(b.o, P.g_oy, P.mix, T);
                    mark(8);
                } else if (b.gdn) {
                    dense(b.gdn_qkv, P.hn, P.qkv, T);
                    dense(b.gdn_z, P.hn, P.z, T);
                    const W& wa = b.gdn_alpha_f.type >= 0 ? b.gdn_alpha_f : b.gdn_alpha;
                    const W& wb = b.gdn_alpha_f.type >= 0 ? b.gdn_beta_f : b.gdn_beta;
                    dense(wa, P.hn, P.ab, T, 2 * HV);
                    dense(wb, P.hn, P.ab + HV, T, 2 * HV);
                    mark(5);
                    prefill::gdn_gates(P.ab, b.dt, b.a, P.gate, P.beta, T, cs, HK, HV);
                    prefill::gdn_conv(gdn_conv_[(size_t) b.idx], P.qkv, b.gdn_conv, P.h, T, eps, cs, HK, HV);
                    mark(6);
                    prefill::gdn_recurrence(gdn_state_[(size_t) b.idx], P.h, P.gate, P.beta, P.z, b.o_norm, eps, P.y,
                                            P.y16, T, cs, HK, HV, /*silu=*/false);
                    mark(7);
                    if (fp32_ref) dense(b.o, P.y, P.mix, T);
                    else gm.native(P.y16, b.o.type, b.o.data, P.mix, T, b.o.n_out, b.o.n_in, 0, dense_half_sums_);
                    mark(8);
                } else {
                    const int64_t d = b.idx;
                    dense(b.q_a, P.hn, P.g_qa, T);
                    float* kv_in = g_qk_rope_ > 0 ? P.g_kvraw : P.g_absT;
                    dense(b.kv_a, P.hn, kv_in, T);
                    if (g_gated_attn_) dense(b.attn_gate, P.hn, P.g_agate, T);
                    const float scale_q = gscale * (g_mla_scale_ ? std::sqrt((float) N / (float) QLR) : 1.0f);
                    const float scale_kv = gscale * (g_mla_scale_ ? std::sqrt((float) N / (float) KVR) : 1.0f);
                    gnorm_p(b.kv_a_norm_g, b.kv_a_norm, kv_in, P.g_kv, KVR, g_qk_rope_ > 0 ? g_lat_w_ : 0, T, scale_kv,
                            false);
                    gnorm_p(b.q_a_norm_g, b.q_a_norm, P.g_qa, P.g_qr, QLR, 0, T, scale_q, false);
                    dense(b.q_b, P.g_qr, P.g_qb, T);
                    // Token-level DSA (kpool == 1) whose entire chunk lies within idx_top_k selects every causal cell:
                    // populate the indexer key cache for later chunks and skip scoring + top-k.
                    const bool need_topk = b.indexed && !(s.idx_kpool == 1 && p0 + T <= s.idx_top_k);
                    if (b.indexed) {
                        dense(b.idx_k, P.hn, P.g_ik, T);
                        if (s.idx_kpool > 1) {
                            dense(b.idx_gate, P.hn, P.g_ig, T);
                            k::glm5_idx_append(P.g_ik, P.g_ig, b.idx_k_norm, b.idx_k_norm_b,
                                               s.norm_eps > 0 ? (float) s.norm_eps : 1e-6f, P.g_steps, T,
                                               g_idx_cache_[(size_t) d], cs);
                            k::glm5_idx_pool(g_idx_cache_[(size_t) d], b.idx_ape, (int) s.idx_kpool, P.g_steps, T,
                                             g_pooled_[(size_t) d], cs);
                        } else {
                            k::glm5_idx_append_rms_rope(P.g_ik, b.idx_k_norm, 1e-6f, P.g_steps, T, g_qk_rope_,
                                                        rope_full_, g_pooled_[(size_t) d], cs);
                        }
                        if (need_topk) {
                            dense(b.idx_q_b, P.g_qr, P.g_iq, T);
                            if (s.idx_kpool == 1 && g_qk_rope_ > 0)
                                k::glm5_idx_rope_q(P.g_iq, P.g_steps, T, IH, ID, g_qk_rope_, rope_full_, cs);
                            dense(b.idx_proj_w, P.hn, P.g_iw, T);
                            k::scale_inplace(P.g_iw, T * IH, 1.0f / std::sqrt((float) (ID * IH)), cs);
                            const int64_t sr = P.g_score_rows > 0 ? P.g_score_rows : T;
                            mark(1);
                            for (int64_t r0 = 0; r0 < T; r0 += sr) {
                                const int64_t rn = std::min(sr, T - r0);
                                const int64_t active_blocks = (p0 + r0 + rn) / kpool + 1;
                                k::glm5_idx_scores(g_pooled_[(size_t) d], P.g_iq + r0 * IH * ID, P.g_iw + r0 * IH,
                                                   (int) IH, P.g_steps + r0 * k::kStepCount, rn, g_max_blocks_,
                                                   P.g_scores, cs, active_blocks);
                                mark(12);
                                k::qsa_block_topk(P.g_scores, P.g_steps + r0 * k::kStepCount, rn, g_max_blocks_, g_cap_,
                                                  sel, P.g_ids + r0 * g_cap_, cs);
                                mark(13);
                            }
                        }
                    }
                    if (g_qk_rope_ > 0) {
                        k::glm5_mla_rope_k_pe(P.g_kvraw, P.g_steps, T, KVR, g_qk_rope_, rope_full_, P.g_kpe, cs);
                        k::glm5_latent_store(P.g_kv, P.g_steps, T, KVR, g_latent_[(size_t) d], cs, P.g_kpe, g_qk_rope_);
                        k::glm5_mla_split_rope_q(P.g_qb, P.g_steps, T, H, QK_NOPE, g_qk_rope_, rope_full_, P.g_qbT,
                                                 P.g_qpe, cs);
                    } else {
                        k::glm5_latent_store(P.g_kv, P.g_steps, T, KVR, g_latent_[(size_t) d], cs);
                        k::glm5_transpose_abd(P.g_qb, P.g_qbT, T, H, QK, cs);
                    }
                    // each head's q through its wk_b into the latent, the attention, each head's wv_b: batch across
                    // heads via dequant_f16 + Gemm::f16_batch when oneMath supports strided-batched FP16 products,
                    // cutting 32..64 tiny launches per tensor down to 1..2.
                    auto head_proj = [&](const W& w, int64_t n_in, int64_t n_out, const float* src, float* dst) {
                        const bool batchable = !fp32_ref && w.type != kF32 && w.type != kBF16 && gm.f16_batch_ex_ok();
                        const int64_t hb_w = gm.scratch_elems() / (n_out * n_in);
                        const int64_t hb_x = x16_elems / (T * n_in);
                        const int64_t hb = batchable ? std::min({H, hb_w, hb_x}) : int64_t{0};
                        if (hb >= 2) {
                            for (int64_t h0 = 0; h0 < H; h0 += hb) {
                                const int64_t nh = std::min(hb, H - h0);
                                const auto batch = x_slot.bind(prefill::ActDtype::FP16, nh * T, n_in);
                                kernels::f32_to_f16_bulk(src + h0 * T * n_in, batch.as_f16(), nh * T * n_in, cs);
                                const uint16_t* wf = nullptr;
                                if (w.type == 1) {
                                    wf = static_cast<const uint16_t*>(w.data) + h0 * n_out * n_in;
                                } else {
                                    kernels::dequant_f16(w.type, w.data, h0 * n_out, nh * n_out, n_in, gm.scratch(), cs);
                                    wf = gm.scratch();
                                }
                                gm.f16_batch(batch.as_f16(), wf, dst + h0 * T * n_out, T, n_out, n_in, nh, T * n_in,
                                             n_out * n_in, T * n_out, n_out);
                            }
                            return;
                        }
                        const size_t stride = head_bytes(w.type, (int) n_in, (int) n_out);
                        for (int64_t h = 0; h < H; ++h)
                            prod(w.type, (const uint8_t*) w.data + h * stride, n_in, n_out, src + h * T * n_in, n_in,
                                 dst + h * T * n_out, T, n_out);
                    };
                    head_proj(b.k_b, QK_NOPE, KVR, P.g_qbT, P.g_absT);
                    k::glm5_transpose_abd(P.g_absT, P.g_abs, H, T, KVR, cs);
                    // --kv-ram: the layer's cells up to the chunk's last into VRAM, read there
                    const uint16_t* lat = g_latent_[(size_t) d];
                    if (g_lat_stage_ != nullptr) {
                        if (!strata::gpu::copy_async(g_lat_stage_, lat, (size_t) ((p0 + T) * g_lat_w_) * 2, cs)) {
                            err = std::string("plain prompt: --kv-ram's cells: ") + strata::gpu::last_error();
                            return false;
                        }
                        lat = g_lat_stage_;
                    }
                    const int32_t* sel_ids = need_topk ? P.g_ids : nullptr;
                    const int tail = (need_topk && s.idx_kpool_select_tail && s.idx_kpool > 1) ? (int) s.idx_kpool : 0;
                    mark(1);
                    k::glm5_mla_attn(P.g_abs, lat, sel_ids, g_cap_, P.g_steps, (int) H, g_kq_scale_, T, P.g_lat, cs,
                                     tail, 0, P.g_qpe, (int) g_qk_rope_);
                    mark(14);
                    k::glm5_transpose_abd(P.g_lat, P.g_latT, T, H, KVR, cs);
                    head_proj(b.v_b, KVR, VD, P.g_latT, P.g_voT);
                    k::glm5_transpose_abd(P.g_voT, P.g_vo, H, T, VD, cs);
                    if (g_gated_attn_)
                        k::glm5_sigmoid_gate_mul(P.g_vo, P.g_agate, P.g_vo, T * H * VD, 1.0f, false, cs);
                    dense(b.o, P.g_vo, P.mix, T);
                    mark(1);
                }
                if (k::cvec().covers_block_out(l, 0)) k::cvec_apply_block_out(P.mix, l, T, N, cs, 0);
                if (HC > 1) {
                    k::glm5_hc_post(P.mix, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs);
                } else if (g_pre_post_) {
                    gnorm_p(b.attn_post_g, b.attn_post_g.w, P.mix, P.x, N, 0, T, 2.0f, true, P.hn);
                } else {
                    k::add_inplace(P.x, P.mix, T * N, cs);
                }

                // the FFN
                read_norm(b.hc_ffn_fn, b.hc_ffn_scale, b.hc_ffn_base, b.ffn_norm_g, b.ffn_norm);
                float* ffn_out = P.mix;
                if (l < s.n_dense_lead) {
                    swiglu(b, P.mix);
                    mark(4);
                } else {
                    k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                    const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
                    k::glm5_router_sigmoid(P.rlog, b.router_b, (int) T, (int) E, (int) K, s.expert_weights_norm, scale,
                                           P.ids, P.w, cs);
                    if (P.f16) {
                        const auto routed = x_slot.bind(prefill::ActDtype::FP16, T, N);
                        kernels::f32_to_f16_bulk(P.hn, routed.as_f16(), T * N, cs);
                    }
                    const int64_t ml = s.moe_index(l);
                    if (!prompt_routed_tuned(ml, T, cpu_share, routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                       [&](int stage) { mark(stage == 1 ? 2 : 3); }, rst, err))
                        return false;
                    swiglu(b, P.shared);   // the shared expert (no gate)
                    k::native_moe_combine_multi(P.parts, P.w, P.shared, P.moe_out, N, K, (int) T, cs);
                    ffn_out = P.moe_out;
                    mark(4);
                }
                if (k::cvec().covers_block_out(l, 1)) k::cvec_apply_block_out(ffn_out, l, T, N, cs, 1);
                if (HC > 1) {
                    k::glm5_hc_post(ffn_out, P.g_hs, P.g_post, P.g_comb, P.g_hs, N, T, cs);
                    tap_rows(l, P.g_hs, (int) HC, T, p0, false, cs);   // DFlash2's prompt taps: the streams' mean
                } else if (g_pre_post_) {
                    gnorm_p(b.ffn_post_g, b.ffn_post_g.w, ffn_out, P.x, N, 0, T, 2.0f, true, P.hn);
                    if (k::cvec().covers(l)) k::cvec_apply(P.x, l, T, N, nullptr, 0, nullptr, 0, false, cs);
                    tap_rows(l, P.x, 1, T, p0, false, cs);
                } else {
                    k::add_inplace(P.x, ffn_out, T * N, cs);
                    if (k::cvec().covers(l)) k::cvec_apply(P.x, l, T, N, nullptr, 0, nullptr, 0, false, cs);
                    tap_rows(l, P.x, 1, T, p0, false, cs);
                }
            }
            if (!prompt_taps_deliver(ptap_dev_, T, p0, cs, err)) return false;
            // the MTP layer after the trunk, its caches a cell ahead: row t pairs the trunk's normed row t with the
            // token after it (the prompt's last row with a stand-in, rewritten by spec_start once the token is picked).
            // Only its caches are wanted here, so of its block only the latent and the indexer's keys are made.
            if (!last() && !strata::gpu::copy_async(hand_wr, HC > 1 ? P.g_hs : P.x, (size_t) (T * hand_w_) * 4, cs)) {
                err = std::string("plain prompt: the rows to the next GPU: ") + strata::gpu::last_error();
                return false;
            }
            const auto mtp_sl = strata::prefill::share_rules::mtp_prefill_slice(
                has_mtp_, pos, n, c0, T, opt_.max_cells, s.layer_swa(s.n_layer), s.swa_window);
            const bool mtp_chunk = mtp_sl.run;
            const int64_t mT = mtp_chunk ? mtp_sl.rows : 0;
            const int64_t rows = mtp_chunk ? mT : 1;   // the trunk's normed rows: active MTP rows, else the last row
            if (last() && (mtp_chunk || c0 + T >= n)) {
                if (HC > 1) k::glm5_hc_mean(P.g_hs + (T - rows) * HC * N, P.x, N, rows, cs);
                const float* src_x = HC > 1 ? P.x : P.x + (T - rows) * N;
                gnorm_p(out_norm_g_, out_norm_, src_x, P.hn, N, 0, rows, gscale, false);
            }
            if (last() && c0 + T >= n) {   // the last token's logits, by the decode's head
                const float* last_row = P.hn + (rows - 1) * N;
                head_logits(last_row, 1, cs);
                pick(logits_, 1, p0 + T - 1, m_out_, cs);
                if (mtp_chunk && !strata::gpu::copy_async(mtp_h_, last_row, (size_t) N * 4, cs)) {
                    err = std::string("plain prompt: the MTP layer's input: ") + strata::gpu::last_error();
                    return false;
                }
            }
            if (mtp_chunk) {
                const GBlock& b = gmtp_;
                const int64_t d = b.idx;
                const int64_t t0 = mtp_sl.row0;
                gnorm_p(mtp_hnorm_g_, mtp_hnorm_, P.hn, P.mix, N, 0, mT, gscale, false);
                if (!strata::gpu::stream_sync(cs)) {   // the host's staging is rewritten below
                    err = std::string("plain prompt: ") + strata::gpu::last_error();
                    return false;
                }
                const int64_t ci = std::min(c0 + t0 + 1, n - 1);
                const int64_t pi = p0 + t0 + 1;
                mark(10);
                if (!stage_inputs(tokens + ci, mT, pi, std::min(mT, n - ci), true, nullptr)) return false;
                gnorm_p(mtp_enorm_g_, mtp_enorm_, P.x, P.hn, N, 0, mT, gscale, false);
                k::concat_rows(P.g_qbT, P.hn, P.mix, N, mT, cs);
                dense(mtp_eh_, P.g_qbT, P.x, mT);
                gnorm_p(b.attn_norm_g, b.attn_norm, P.x, P.hn, N, 0, mT, gscale, false);
                float* kv_in = g_qk_rope_ > 0 ? P.g_kvraw : P.g_absT;
                dense(b.kv_a, P.hn, kv_in, mT);
                const float scale_kv = gscale * (g_mla_scale_ ? std::sqrt((float) N / (float) KVR) : 1.0f);
                gnorm_p(b.kv_a_norm_g, b.kv_a_norm, kv_in, P.g_kv, KVR, g_qk_rope_ > 0 ? g_lat_w_ : 0, mT, scale_kv,
                        false);
                if (g_qk_rope_ > 0) {
                    k::glm5_mla_rope_k_pe(P.g_kvraw, P.g_steps, mT, KVR, g_qk_rope_, rope_full_, P.g_kpe, cs);
                    k::glm5_latent_store(P.g_kv, P.g_steps, mT, KVR, g_latent_[(size_t) d], cs, P.g_kpe, g_qk_rope_);
                } else {
                    k::glm5_latent_store(P.g_kv, P.g_steps, mT, KVR, g_latent_[(size_t) d], cs);
                }
                if (b.indexed) {
                    dense(b.idx_k, P.hn, P.g_ik, mT);
                    if (s.idx_kpool > 1) {
                        dense(b.idx_gate, P.hn, P.g_ig, mT);
                        k::glm5_idx_append(P.g_ik, P.g_ig, b.idx_k_norm, b.idx_k_norm_b,
                                           s.norm_eps > 0 ? (float) s.norm_eps : 1e-6f, P.g_steps, mT,
                                           g_idx_cache_[(size_t) d], cs);
                        k::glm5_idx_pool(g_idx_cache_[(size_t) d], b.idx_ape, (int) s.idx_kpool, P.g_steps, mT,
                                         g_pooled_[(size_t) d], cs);
                    } else {
                        k::glm5_idx_append_rms_rope(P.g_ik, b.idx_k_norm, 1e-6f, P.g_steps, mT, g_qk_rope_, rope_full_,
                                                    g_pooled_[(size_t) d], cs);
                    }
                }
            }
            mark(10);
            if (!routes.empty()) {   // the prompt's routings, as plain_prompt.cpp counts them (MTP is KV-only)
                for (int64_t ml : trunk_layers_)   // this stage's trunk layers' routes (seed_usage at the prompt's end)
                    for (int64_t i = 0; i < T * K; ++i) ++prompt_routed_[(size_t) (ml * E + routes[(size_t) (ml * P.T * K + i)])];
            }
            if (prompt_progress_ && c_begin == 0 && c_end >= n) prompt_progress_(c0 + T, n);   // as plain_prompt.cpp
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: ") + e.what();
        return false;
    }
    mark(11);
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: ") + strata::gpu::last_error();
        return false;
    }
    if (c_end < n) return true;   // a layer split's chunk: the stage's part of the prompt goes on with the next
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    if (profile)
        std::fprintf(stderr, "xestrata plain: MLA/DSA prompt of %lld tokens: recurrent %.1f ms (projections %.1f, "
                             "convolutions and gates %.1f, recurrence %.1f, output %.1f), DSA %.1f (proj %.1f, "
                             "scores %.1f, topk %.1f, attn %.1f), grouping %.1f, experts %.1f, shared and dense FFN "
                             "%.1f, staging %.1f, head %.1f, the rest %.1f, embed %.1f, MTP embed %.1f; "
                             "experts not in VRAM %lld, on the CPU %lld (%lld rows)\n",
                     (long long) n, stage_ms[5] + stage_ms[6] + stage_ms[7] + stage_ms[8], stage_ms[5], stage_ms[6],
                     stage_ms[7], stage_ms[8], stage_ms[1] + stage_ms[12] + stage_ms[13] + stage_ms[14], stage_ms[1],
                     stage_ms[12], stage_ms[13], stage_ms[14], stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[9],
                     stage_ms[10], stage_ms[11], stage_ms[15], stage_ms[16], (long long) rst.miss_n, (long long) rst.cpu_n,
                     (long long) rst.cpu_rows);
    mtp_h_set_ = has_mtp_ && pos + n < opt_.max_cells;   // the trunk's last row is in mtp_h_ for spec_start
    if (!last()) return true;
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt: reading the logits failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
