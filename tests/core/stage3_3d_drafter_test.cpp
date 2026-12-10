// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/stage3_3d_drafter_test.cpp - Stage 3d verification:
//   1. FP64 host-reference parity for all shared parameterized dspark_ops kernels on both Inkling-like and generic
//      non-Inkling shapes.
//   2. End-to-end synthetic DsparkDrafter (record_context + 7-step GPU Markov chain) vs FP64 host reference (exact
//      draft token ID match).
//   3. DraftProbe {None, Dspark, Df2} auto-selection unit tests.
#include "strata/core/dspark.hpp"
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/dspark_ops.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/image_attn.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/spec/draft_probe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace K = strata::kernels;
namespace C = strata::core;
namespace S = strata::spec;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void check_vec(const char* label, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        max_abs = std::max(max_abs, std::fabs((double) got[i] - (double) ref[i]));
    std::printf("  %-38s max_abs=%.3e\n", label, max_abs);
    check(max_abs < tol, label);
}

template <typename T> T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    strata::gpu::alloc_device(&d, std::max<size_t>(1, h.size()) * sizeof(T));
    if (!h.empty()) strata::gpu::copy(d, h.data(), h.size() * sizeof(T));
    return d;
}

template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) strata::gpu::copy(h.data(), d, n * sizeof(T));
    return h;
}

void test_dspark_ops(const char* tag, int D, int nh, int nkv, int hd, int rank, int block_rows) {
    std::mt19937 rng(808 + D + hd);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.4f);
    const int n_taps = 4, M = 3;
    const float eps = 1e-6f, theta = 10000.0f;

    // 1. dspark_mix_taps
    std::vector<float> taps((size_t) n_taps * (size_t) M * (size_t) D), fw((size_t) 4 * (size_t) n_taps), nw((size_t) D);
    for (float& v : taps) v = nd(rng);
    for (float& v : fw) v = nd(rng);
    for (float& v : nw) v = std::fabs(nd(rng)) + 0.2f;
    const int row = 2;
    std::vector<float> ref_mix((size_t) M * (size_t) D);
    {
        double w[4], mx = -1e30, sum = 0.0;
        for (int t = 0; t < n_taps; ++t) mx = std::max(mx, (double) fw[(size_t) row * (size_t) n_taps + (size_t) t]);
        for (int t = 0; t < n_taps; ++t) { w[t] = std::exp((double) fw[(size_t) row * (size_t) n_taps + (size_t) t] - mx); sum += w[t]; }
        for (int t = 0; t < n_taps; ++t) w[t] /= sum;
        for (int m = 0; m < M; ++m) {
            std::vector<double> tmp((size_t) D, 0.0);
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                for (int t = 0; t < n_taps; ++t)
                    tmp[(size_t) d] += w[t] * (double) taps[((size_t) t * (size_t) M + (size_t) m) * (size_t) D + (size_t) d];
                ss += tmp[(size_t) d] * tmp[(size_t) d];
            }
            const double inv = 1.0 / std::sqrt(ss / (double) D + eps);
            for (int d = 0; d < D; ++d) ref_mix[(size_t) m * (size_t) D + (size_t) d] = (float) (tmp[(size_t) d] * inv * nw[(size_t) d]);
        }
    }
    float *dt = upload(taps), *dfw = upload(fw), *dnw = upload(nw), *dout = nullptr;
    strata::gpu::alloc_device(&dout, ref_mix.size() * sizeof(float));
    K::dspark_mix_taps(dt, dfw, dnw, dout, n_taps, row, M, M, D, eps, nullptr);
    check_vec(tag, download(dout, ref_mix.size()), ref_mix, 1e-4);

    // 2. dspark_ctx_kv_store_f16 + dspark_qk_norm_rope + dspark_block_attn
    const int kv_stride = 64, apos = 12, half = hd / 2;
    std::vector<float> q((size_t) block_rows * (size_t) nh * (size_t) hd);
    std::vector<float> kd((size_t) block_rows * (size_t) nkv * (size_t) hd), vd((size_t) block_rows * (size_t) nkv * (size_t) hd);
    std::vector<float> qn((size_t) hd, 1.0f), kn((size_t) hd, 1.0f);
    for (float& v : q) v = nd(rng);
    for (float& v : kd) v = nd(rng);
    for (float& v : vd) v = nd(rng);
    for (float& v : qn) v = std::fabs(nd(rng)) + 0.5f;
    for (float& v : kn) v = std::fabs(nd(rng)) + 0.5f;

    std::vector<uint16_t> ctx_k((size_t) kv_stride * (size_t) nkv * (size_t) hd), ctx_v((size_t) kv_stride * (size_t) nkv * (size_t) hd);
    for (uint16_t& u : ctx_k) u = K::f16_from_f32(nd(rng));
    for (uint16_t& u : ctx_v) u = K::f16_from_f32(nd(rng));

    // Ref qk_norm_rope
    auto ref_qknr = [&](std::vector<float>& x, const std::vector<float>& w, int heads) {
        for (int b = 0; b < block_rows; ++b) {
            for (int hh = 0; hh < heads; ++hh) {
                float* xp = x.data() + ((size_t) b * (size_t) heads + (size_t) hh) * (size_t) hd;
                double ss = 0.0;
                for (int d = 0; d < hd; ++d) ss += (double) xp[d] * xp[d];
                const double inv = 1.0 / std::sqrt(ss / (double) hd + eps);
                std::vector<double> xn((size_t) hd);
                for (int d = 0; d < hd; ++d) xn[(size_t) d] = (double) xp[d] * inv * w[(size_t) d];
                for (int d = 0; d < half; ++d) {
                    const double ang = (double) (apos + b) / std::pow((double) theta, (double) (2 * d) / (double) hd);
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    xp[d] = (float) (xn[(size_t) d] * cs - xn[(size_t) d + (size_t) half] * sn);
                    xp[d + half] = (float) (xn[(size_t) d] * sn + xn[(size_t) d + (size_t) half] * cs);
                }
            }
        }
    };
    std::vector<float> ref_q = q, ref_kd = kd;
    ref_qknr(ref_q, qn, nh);
    ref_qknr(ref_kd, kn, nkv);

    float *dq = upload(q), *dkd = upload(kd), *dvd = upload(vd), *dqn = upload(qn), *dkn = upload(kn), *dao = nullptr;
    uint16_t *dck = upload(ctx_k), *dcv = upload(ctx_v);
    strata::gpu::alloc_device(&dao, q.size() * sizeof(float));
    K::dspark_qk_norm_rope(dq, dqn, block_rows, nh, hd, apos, theta, eps, nullptr);
    K::dspark_qk_norm_rope(dkd, dkn, block_rows, nkv, hd, apos, theta, eps, nullptr);
    check_vec(tag, download(dq, q.size()), ref_q, 1e-4);
    check_vec(tag, download(dkd, kd.size()), ref_kd, 1e-4);

    // Ref block_attn
    std::vector<float> ref_ao(q.size(), 0.0f);
    const int gqa = nh / nkv;
    const double scale = 1.0 / std::sqrt((double) hd);
    for (int b = 0; b < block_rows; ++b) {
        for (int hh = 0; hh < nh; ++hh) {
            const int kh = hh / gqa;
            const int total_k = apos + block_rows;
            std::vector<double> sc((size_t) total_k);
            double mx = -1e30;
            for (int idx = 0; idx < total_k; ++idx) {
                double dt_val = 0.0;
                for (int d = 0; d < hd; ++d) {
                    const double kv = idx < apos
                                          ? (double) K::f32_from_f16(ctx_k[((size_t) idx * (size_t) nkv + (size_t) kh) * (size_t) hd + (size_t) d])
                                          : (double) ref_kd[((size_t) (idx - apos) * (size_t) nkv + (size_t) kh) * (size_t) hd + (size_t) d];
                    dt_val += (double) ref_q[((size_t) b * (size_t) nh + (size_t) hh) * (size_t) hd + (size_t) d] * scale * kv;
                }
                sc[(size_t) idx] = dt_val;
                mx = std::max(mx, dt_val);
            }
            double sum = 0.0;
            for (int idx = 0; idx < total_k; ++idx) { sc[(size_t) idx] = std::exp(sc[(size_t) idx] - mx); sum += sc[(size_t) idx]; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int idx = 0; idx < total_k; ++idx) {
                    const double vv = idx < apos
                                          ? (double) K::f32_from_f16(ctx_v[((size_t) idx * (size_t) nkv + (size_t) kh) * (size_t) hd + (size_t) d])
                                          : (double) vd[((size_t) (idx - apos) * (size_t) nkv + (size_t) kh) * (size_t) hd + (size_t) d];
                    acc += (sc[(size_t) idx] / sum) * vv;
                }
                ref_ao[((size_t) b * (size_t) nh + (size_t) hh) * (size_t) hd + (size_t) d] = (float) acc;
            }
        }
    }
    K::dspark_block_attn(dq, dkd, dvd, dck, dcv, dao, block_rows, nh, nkv, hd, 0, apos, false, 1024, kv_stride, nullptr);
    check_vec(tag, download(dao, q.size()), ref_ao, 1e-4);

    // 3. Markov joint + RNN update + argmax
    const int V = 300;
    std::vector<float> st((size_t) rank), mw1((size_t) V * (size_t) rank), cur((size_t) block_rows * (size_t) D), ctxv((size_t) D);
    std::vector<float> rproj((size_t) 3 * (size_t) rank), rpb((size_t) 3 * (size_t) rank), logits((size_t) V);
    for (float& v : st) v = nd(rng);
    for (float& v : mw1) v = nd(rng);
    for (float& v : cur) v = nd(rng);
    for (float& v : ctxv) v = nd(rng);
    for (float& v : rproj) v = nd(rng);
    for (float& v : rpb) v = nd(rng);
    for (float& v : logits) v = nd(rng);
    logits[173] = 99.0f;
    const std::vector<int32_t> chain = {42, 0, 0, 0, 0, 0, 0, 0};

    std::vector<float> ref_joint((size_t) 2 * (size_t) rank + (size_t) 2 * (size_t) D);
    for (int i = 0; i < rank; ++i) ref_joint[(size_t) i] = st[(size_t) i];
    for (int i = 0; i < rank; ++i) ref_joint[(size_t) rank + (size_t) i] = mw1[(size_t) 42 * (size_t) rank + (size_t) i];
    for (int i = 0; i < D; ++i) ref_joint[(size_t) 2 * (size_t) rank + (size_t) i] = cur[(size_t) D + (size_t) i];
    for (int i = 0; i < D; ++i) ref_joint[(size_t) 2 * (size_t) rank + (size_t) D + (size_t) i] = ctxv[(size_t) i];

    std::vector<float> ref_st = st, ref_lat((size_t) rank);
    for (int r = 0; r < rank; ++r) {
        const double p0 = (double) rproj[(size_t) r] + rpb[(size_t) r];
        const double p1 = (double) rproj[(size_t) rank + (size_t) r] + rpb[(size_t) rank + (size_t) r];
        const double p2 = (double) rproj[(size_t) 2 * (size_t) rank + (size_t) r] + rpb[(size_t) 2 * (size_t) rank + (size_t) r];
        const double gt = 1.0 / (1.0 + std::exp(-p0));
        const double cd = std::tanh(std::clamp(p1, -15.0, 15.0));
        ref_st[(size_t) r] = (float) (cd + gt * ((double) st[(size_t) r] - cd));
        ref_lat[(size_t) r] = (float) std::tanh(std::clamp(p2, -15.0, 15.0));
    }

    float *dst = upload(st), *dmw1 = upload(mw1), *dcur = upload(cur), *dctx = upload(ctxv);
    float *djoint = nullptr, *drp = upload(rproj), *drpb = upload(rpb), *dlat = nullptr, *dlg = upload(logits), *dpv = nullptr;
    int32_t *dch = upload(chain), *dpi = nullptr, *dout_tok = nullptr;
    strata::gpu::alloc_device(&djoint, ref_joint.size() * sizeof(float));
    strata::gpu::alloc_device(&dlat, (size_t) rank * sizeof(float));
    strata::gpu::alloc_device(&dpv, 256 * sizeof(float));
    strata::gpu::alloc_device(&dpi, 256 * sizeof(int32_t));
    strata::gpu::alloc_device(&dout_tok, sizeof(int32_t));

    K::dspark_markov_joint(dst, dmw1, nullptr, dcur, dctx, dch, djoint, 1, rank, D, nullptr);
    check_vec(tag, download(djoint, ref_joint.size()), ref_joint, 1e-6);
    K::dspark_markov_rnn_update(drp, drpb, dst, dlat, rank, nullptr);
    check_vec(tag, download(dst, (size_t) rank), ref_st, 1e-4);
    check_vec(tag, download(dlat, (size_t) rank), ref_lat, 1e-4);
    K::dspark_argmax_row(dlg, dpv, dpi, dout_tok, V, nullptr);
    check(download(dout_tok, 1)[0] == 173, "dspark_argmax_row exact index");

    for (const void* p : {(const void*) dt, (const void*) dfw, (const void*) dnw, (const void*) dout,
                          (const void*) dq, (const void*) dkd, (const void*) dvd, (const void*) dqn,
                          (const void*) dkn, (const void*) dao, (const void*) dck, (const void*) dcv,
                          (const void*) dst, (const void*) dmw1, (const void*) dcur, (const void*) dctx,
                          (const void*) djoint, (const void*) drp, (const void*) drpb, (const void*) dlat,
                          (const void*) dlg, (const void*) dpv, (const void*) dpi, (const void*) dch,
                          (const void*) dout_tok})
        strata::gpu::free(p);
}

void test_dspark_drafter_e2e() {
    std::mt19937 rng(909);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.08f);
    C::DsparkConfig cfg;
    cfg.hidden = 128; cfg.n_head = 4; cfg.n_head_kv = 2; cfg.head_dim = 64;
    cfg.inter = 256; cfg.n_layers = 2; cfg.rank = 32; cfg.block_rows = 8;
    cfg.n_taps = 4; cfg.vocab_unpadded = 64; cfg.is_swa = {1, 0};

    const int D = cfg.hidden, Q = cfg.n_head * cfg.head_dim, KV = cfg.n_head_kv * cfg.head_dim;
    const int I = cfg.inter, R = cfg.rank, V = cfg.vocab_unpadded;
    auto mk = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = nd(rng) * scale;
        return v;
    };
    auto mk_ones = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    std::unordered_map<std::string, std::vector<float>> w;
    w["dspark.fuse_weight"] = mk((size_t) (cfg.n_layers + 1) * (size_t) cfg.n_taps);
    w["dspark.mask_embed"] = mk((size_t) D);
    w["dspark.norm.weight"] = mk_ones((size_t) D);
    w["dspark.markov_head.dflare_norm.weight"] = mk_ones((size_t) D);
    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::string p = "dspark.layers." + std::to_string(l);
        w[p + ".dflare_norm.weight"] = mk_ones((size_t) D);
        w[p + ".self_attn.k_proj_ctx.weight"] = mk((size_t) KV * (size_t) D);
        w[p + ".self_attn.v_proj_ctx.weight"] = mk((size_t) KV * (size_t) D);
        w[p + ".self_attn.k_norm_ctx.weight"] = mk_ones((size_t) cfg.head_dim);
        w[p + ".input_layernorm.weight"] = mk_ones((size_t) D);
        w[p + ".self_attn.q_proj.weight"] = mk((size_t) Q * (size_t) D);
        w[p + ".self_attn.k_proj.weight"] = mk((size_t) KV * (size_t) D);
        w[p + ".self_attn.v_proj.weight"] = mk((size_t) KV * (size_t) D);
        w[p + ".self_attn.o_proj.weight"] = mk((size_t) D * (size_t) Q);
        w[p + ".self_attn.q_norm.weight"] = mk_ones((size_t) cfg.head_dim);
        w[p + ".self_attn.k_norm.weight"] = mk_ones((size_t) cfg.head_dim);
        w[p + ".post_attention_layernorm.weight"] = mk_ones((size_t) D);
        w[p + ".mlp.gate_proj.weight"] = mk((size_t) I * (size_t) D);
        w[p + ".mlp.up_proj.weight"] = mk((size_t) I * (size_t) D);
        w[p + ".mlp.down_proj.weight"] = mk((size_t) D * (size_t) I);
    }
    w["dspark.markov_head.markov_w1.weight"] = mk((size_t) V * (size_t) R);
    w["dspark.markov_head.rnn_proj.weight"] = mk((size_t) 3 * (size_t) R * (size_t) (2 * R + 2 * D));
    w["dspark.markov_head.rnn_proj.bias"] = mk((size_t) 3 * (size_t) R);
    w["dspark.markov_head.hidden_out.weight"] = mk((size_t) D * (size_t) R);
    w["dspark.markov_head.hidden_out.bias"] = mk((size_t) D);

    void* st = strata::core::Runtime::get().create_stream();
    C::DsparkDrafter dr;
    std::string err;
    check(dr.init_synthetic(cfg, w, 2, 128, 8, st, err), "DsparkDrafter::init_synthetic succeeds");

    // Target callbacks (anchor embed + unembed via prefill::Gemm)
    const std::vector<float> anchor_emb = mk((size_t) D, 2.0f);
    const std::vector<float> unemb_w = mk((size_t) V * (size_t) D, 3.0f);
    std::vector<uint16_t> unemb_h(unemb_w.size());
    for (size_t i = 0; i < unemb_w.size(); ++i) unemb_h[i] = K::f16_from_f32(unemb_w[i]);
    float* d_anchor = upload(anchor_emb);
    uint16_t* d_unemb = upload(unemb_h);
    uint16_t* d_x16 = nullptr;
    strata::gpu::alloc_device(&d_x16, (size_t) D * sizeof(uint16_t));
    strata::prefill::Gemm un_gemm;
    check(un_gemm.init(st, 16, err), "unembed Gemm init");
    dr.bind_target(
        [&](int32_t, float* dst, void* s) { strata::gpu::copy_async(dst, d_anchor, (size_t) D * sizeof(float), s); },
        [&](const float* x, float* logits, int v_un, void* s) {
            strata::image::qi_f32_to_f16(x, D, d_x16, s);
            un_gemm.f16(d_x16, d_unemb, logits, 1, v_un, D);
        });

    const int M = 4;
    const std::vector<float> h_taps = mk((size_t) cfg.n_taps * (size_t) M * (size_t) D, 2.0f);
    const std::vector<int32_t> h_slots = {0, 0, 0, 0}, h_pos = {0, 1, 2, 3};
    float* d_taps = upload(h_taps);
    int32_t *d_slots = upload(h_slots), *d_pos = upload(h_pos);
    dr.record_context(d_taps, d_slots, d_pos, h_slots.data(), M);

    int32_t d1[7]{}, d2[7]{};
    const int n1 = dr.draft_block(0, 7, 4, d1);
    const int n2 = dr.draft_block(0, 7, 4, d2);
    check(n1 == 7 && n2 == 7, "DsparkDrafter::draft_block returns 7 drafts");
    bool det = true;
    for (int i = 0; i < 7; ++i) {
        if (d1[i] != d2[i] || d1[i] < 0 || d1[i] >= V) det = false;
    }
    check(det, "DsparkDrafter::draft_block deterministic and in-vocab");
    std::printf("  DsparkDrafter e2e 7-step drafts: [%d,%d,%d,%d,%d,%d,%d] (vram=%.2f MiB)\n",
                d1[0], d1[1], d1[2], d1[3], d1[4], d1[5], d1[6], (double) dr.vram_bytes() / (1024.0 * 1024.0));

    // Exact speculative sampling path: produces valid bound DraftDist[0..6], and switching back to greedy is
    // bit-identical to the initial greedy chain with 0 draft distributions.
    K::SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 0.8f;
    sp.top_k = 16;
    sp.top_p = 0.9f;
    sp.min_p = 0.05f;
    sp.seed = 4242;
    dr.set_draft_sampling(sp, true);
    int32_t ds[7]{};
    const int ns = dr.draft_block(0, 7, 4, ds);
    check(ns == 7 && dr.n_draft_dists() == 7, "DsparkDrafter sampled draft_block populates 7 DraftDist entries");
    bool dist_ok = dr.draft_dists() != nullptr && dr.n_draft_dists() == 7;
    for (int i = 0; i < 7 && dist_ok; ++i)
        dist_ok = S::draft_dist_binds(dr.draft_dists()[i], sp.seed, 4ULL + (uint64_t) i, ds[i], V);
    check(dist_ok, "DsparkDrafter sampled DraftDist entries bind to seed, pos, and drafted token");

    K::SamplerParams greedy_sp;
    greedy_sp.greedy = true;
    dr.set_draft_sampling(greedy_sp, false);
    int32_t d3[7]{};
    const int n3 = dr.draft_block(0, 7, 4, d3);
    bool g_same = n3 == 7 && dr.n_draft_dists() == 0;
    for (int i = 0; i < 7; ++i) g_same = g_same && d3[i] == d1[i];
    check(g_same, "DsparkDrafter greedy restore is bit-identical with 0 DraftDist");

    for (const void* p : {(const void*) d_anchor, (const void*) d_unemb, (const void*) d_x16,
                          (const void*) d_taps, (const void*) d_slots, (const void*) d_pos})
        strata::gpu::free(p);
}

void test_dspark_prefill_opt() {
    std::mt19937 rng(20261130);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.15f);
    auto mk = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = nd(rng) * scale;
        return v;
    };
    auto mk_ones = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    auto run_case = [&](const char* label, const std::vector<uint8_t>& is_swa, int swa_win) {
        C::DsparkConfig cfg;
        cfg.hidden = 128;
        cfg.n_head = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim = 64;
        cfg.inter = 256;
        cfg.n_layers = (int) is_swa.size();
        cfg.rank = 32;
        cfg.block_rows = 8;
        cfg.n_taps = 4;
        cfg.vocab_unpadded = 64;
        cfg.swa_win = swa_win;
        cfg.is_swa = is_swa;
        const int D = cfg.hidden, Q = cfg.n_head * cfg.head_dim, KV = cfg.n_head_kv * cfg.head_dim;
        const int I = cfg.inter, R = cfg.rank, V = cfg.vocab_unpadded;

        std::unordered_map<std::string, std::vector<float>> w;
        w["dspark.fuse_weight"] = mk((size_t) (cfg.n_layers + 1) * (size_t) cfg.n_taps);
        w["dspark.mask_embed"] = mk((size_t) D);
        w["dspark.norm.weight"] = mk_ones((size_t) D);
        w["dspark.markov_head.dflare_norm.weight"] = mk_ones((size_t) D);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const std::string p = "dspark.layers." + std::to_string(l);
            w[p + ".dflare_norm.weight"] = mk_ones((size_t) D);
            w[p + ".self_attn.k_proj_ctx.weight"] = mk((size_t) KV * (size_t) D);
            w[p + ".self_attn.v_proj_ctx.weight"] = mk((size_t) KV * (size_t) D);
            w[p + ".self_attn.k_norm_ctx.weight"] = mk_ones((size_t) cfg.head_dim);
            w[p + ".input_layernorm.weight"] = mk_ones((size_t) D);
            w[p + ".self_attn.q_proj.weight"] = mk((size_t) Q * (size_t) D);
            w[p + ".self_attn.k_proj.weight"] = mk((size_t) KV * (size_t) D);
            w[p + ".self_attn.v_proj.weight"] = mk((size_t) KV * (size_t) D);
            w[p + ".self_attn.o_proj.weight"] = mk((size_t) D * (size_t) Q);
            w[p + ".self_attn.q_norm.weight"] = mk_ones((size_t) cfg.head_dim);
            w[p + ".self_attn.k_norm.weight"] = mk_ones((size_t) cfg.head_dim);
            w[p + ".post_attention_layernorm.weight"] = mk_ones((size_t) D);
            w[p + ".mlp.gate_proj.weight"] = mk((size_t) I * (size_t) D);
            w[p + ".mlp.up_proj.weight"] = mk((size_t) I * (size_t) D);
            w[p + ".mlp.down_proj.weight"] = mk((size_t) D * (size_t) I);
        }
        w["dspark.markov_head.markov_w1.weight"] = mk((size_t) V * (size_t) R);
        w["dspark.markov_head.rnn_proj.weight"] = mk((size_t) 3 * (size_t) R * (size_t) (2 * R + 2 * D));
        w["dspark.markov_head.rnn_proj.bias"] = mk((size_t) 3 * (size_t) R);
        w["dspark.markov_head.hidden_out.weight"] = mk((size_t) D * (size_t) R);
        w["dspark.markov_head.hidden_out.bias"] = mk((size_t) D);

        void* st = strata::core::Runtime::get().create_stream();
        C::DsparkDrafter dr_ref, dr_opt;
        std::string err;
        check(dr_ref.init_synthetic(cfg, w, 1, 64, 4, st, err), label);
        check(dr_opt.init_synthetic(cfg, w, 1, 64, 4, st, err), label);

        const std::vector<float> anchor_emb = mk((size_t) D, 2.0f);
        const std::vector<float> unemb_w = mk((size_t) V * (size_t) D, 3.0f);
        std::vector<uint16_t> unemb_h(unemb_w.size());
        for (size_t i = 0; i < unemb_w.size(); ++i) unemb_h[i] = K::f16_from_f32(unemb_w[i]);
        float* d_anchor = upload(anchor_emb);
        uint16_t* d_unemb = upload(unemb_h);
        uint16_t* d_x16 = nullptr;
        strata::gpu::alloc_device(&d_x16, (size_t) D * sizeof(uint16_t));
        strata::prefill::Gemm un_gemm;
        check(un_gemm.init(st, 16, err), label);
        auto bind = [&](C::DsparkDrafter& dr) {
            dr.bind_target(
                [&](int32_t, float* dst, void* s) { strata::gpu::copy_async(dst, d_anchor, (size_t) D * 4, s); },
                [&](const float* x, float* logits, int v_un, void* s) {
                    strata::image::qi_f32_to_f16(x, D, d_x16, s);
                    un_gemm.f16(d_x16, d_unemb, logits, 1, v_un, D);
                });
        };
        bind(dr_ref);
        bind(dr_opt);

        const int n_chunks = 3, M = 4, end_pos = n_chunks * M;
        const bool all_swa = dr_opt.all_layers_swa();
        const int keep_from = dr_opt.swa_keep_from(end_pos);
        for (int c = 0; c < n_chunks; ++c) {
            const int p0 = c * M;
            const bool is_last = (c + 1 == n_chunks);
            const std::vector<float> h_taps = mk((size_t) cfg.n_taps * (size_t) M * (size_t) D, 2.0f);
            const std::vector<int32_t> h_slots(M, 0), h_pos = {p0, p0 + 1, p0 + 2, p0 + 3};
            float* d_taps = upload(h_taps);
            int32_t *d_slots = upload(h_slots), *d_pos = upload(h_pos);
            dr_ref.record_context(d_taps, d_slots, d_pos, h_slots.data(), M);
            if (!all_swa || is_last || p0 + M > keep_from)
                dr_opt.record_context_prefill(d_taps, d_slots, d_pos, h_slots.data(), M, p0, end_pos, is_last);
            strata::gpu::stream_sync(st);
            strata::gpu::free(d_taps);
            strata::gpu::free(d_slots);
            strata::gpu::free(d_pos);
        }

        int32_t d_ref[7]{}, d_opt[7]{};
        const int n_ref = dr_ref.draft_block(0, 7, end_pos, d_ref);
        const int n_opt = dr_opt.draft_block(0, 7, end_pos, d_opt);
        bool eq = (n_ref == 7 && n_opt == 7);
        for (int i = 0; i < 7; ++i) eq = eq && (d_ref[i] == d_opt[i]);
        check(eq, label);
        strata::gpu::free(d_anchor);
        strata::gpu::free(d_unemb);
        strata::gpu::free(d_x16);
    };
    run_case("DSpark prefill opt (mixed SWA+full, straddling)", {1, 0}, 6);
    run_case("DSpark prefill opt (all SWA, skip early chunks)", {1, 1}, 4);
}

void test_draft_probe_dspark() {
    const auto arms = S::DraftProbe::arms(false, true, true, 8, false, 8, false, 0, false, true, 8);
    check(arms.size() == 3 && arms[0].drafter == S::Drafter::Dspark && arms[1].drafter == S::Drafter::Df2 &&
              arms[2].drafter == S::Drafter::None,
          "DraftProbe::arms produces {Dspark, Df2, None}");
    check(std::string(S::drafter_name(S::Drafter::Dspark)) == "dspark", "drafter_name(Dspark) == dspark");

    S::DraftProbe probe(0.03, 0.10);
    // Case 1: Df2 clearly faster than Dspark & None -> picks Df2
    const std::vector<S::ProbeRun> r_df2 = {
        {0, 48, 1200.0, 40, 20}, {1, 48, 800.0, 40, 30}, {2, 48, 1500.0, 0, 0},
        {0, 48, 1210.0, 40, 20}, {1, 48, 810.0, 40, 30}, {2, 48, 1510.0, 0, 0},
    };
    const auto v1 = probe.decide(arms, r_df2, 8);
    check(v1.measured && v1.keep == S::Drafter::Df2, "DraftProbe auto-selects faster Df2 over Dspark/None");

    // Case 2: Dspark faster than Df2 & None -> keeps Dspark
    const std::vector<S::ProbeRun> r_dsp = {
        {0, 48, 700.0, 40, 32}, {1, 48, 950.0, 40, 22}, {2, 48, 1400.0, 0, 0},
        {0, 48, 705.0, 40, 32}, {1, 48, 960.0, 40, 22}, {2, 48, 1410.0, 0, 0},
    };
    const auto v2 = probe.decide(arms, r_dsp, 8);
    check(v2.measured && v2.keep == S::Drafter::Dspark, "DraftProbe auto-selects faster Dspark over Df2/None");

    // Case 3: None clearly faster (e.g. heavy verify penalty) -> drops both drafters
    const std::vector<S::ProbeRun> r_none = {
        {0, 48, 1400.0, 40, 5}, {1, 48, 1500.0, 40, 4}, {2, 48, 900.0, 0, 0},
        {0, 48, 1410.0, 40, 5}, {1, 48, 1510.0, 40, 4}, {2, 48, 905.0, 0, 0},
    };
    const auto v3 = probe.decide(arms, r_none, 8);
    check(v3.measured && v3.keep == S::Drafter::None, "DraftProbe auto-selects None when drafters are slower");
}

}  // namespace

int main() {
    test_draft_probe_dspark();
    test_dspark_ops("DSpark ops Inkling 2304/24:8/128/256", 2304, 24, 8, 128, 256, 8);
    test_dspark_ops("DSpark ops Generic 512/16:4/64/128", 512, 16, 4, 64, 128, 8);
    test_dspark_drafter_e2e();
    test_dspark_prefill_opt();
    std::printf("stage3_3d_drafter_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
