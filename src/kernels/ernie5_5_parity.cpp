// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/ernie5_5_parity.cpp - ERNIE 5.5's kernels (ernie5_5.hpp, and glm5_hc_pre's ERNIE form) against host
// references in double written from the formulas of vLLM 0.32.0's torch references (tests/kernels/
// test_deepseek_v4_cpu_kernels.py's _run_compress_eager, _flash_mla_eager, _qnorm_kv_insert_eager,
// _inverse_gptj_rope_o_proj_eager, _hc_head_torch, _reference_paged_mqa_logits; kernels/mhc/torch.py; activation.py's
// SituAndMul) and vLLM-ERNIE's (moe.py's routing, attention.py's VHAPostMix and merge_swa_topk, model.py's multimax),
// as the data folder's ERNIE-IMPL2 ARITH-2.md records them.  Random inputs at the model's shapes where they matter
// (head 512, rope 64 at the end, ratio 128, window 128, 512 experts top 10); fewer heads and tokens.
#include "strata/kernels/ernie5_5.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/mxfp4.hpp"
#include "strata/kernels/qsa.hpp"

#include "parity_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;

std::mt19937& rng() {
    static std::mt19937 r(5505);   // NOLINT(bugprone-random-generator-seed): fixed, so a failure repeats
    return r;
}

std::vector<float> randn(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng());
    return v;
}

double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

int compare(const char* what, const std::vector<float>& got, const std::vector<double>& want, double tol) {
    double worst = 0;
    long long bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs((double) got[i] - want[i]) / std::max(1.0, std::fabs(want[i]));
        worst = std::max(worst, err);
        if (!(err <= tol)) ++bad;
    }
    std::printf("  %-40s worst %.2e  %s\n", what, worst, bad ? "*** FAIL ***" : "ok");
    return bad ? 1 : 0;
}

template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    strata::parity::copy_out(h.data(), d, n);
    return h;
}

// ---- RoPE

int test_rope_freqs() {
    float plain[32], yarn[32];
    k::ernie5_5_rope_freqs(8e6, 64, 1.0, 1048576, 32, 1, plain);
    k::ernie5_5_rope_freqs(160000, 64, 16.0, 65536, 32, 1, yarn);
    std::vector<double> want(32);
    std::vector<float> got(plain, plain + 32);
    for (int i = 0; i < 32; ++i) want[i] = std::pow(8e6, -2.0 * i / 64);
    int bad = compare("rope freqs: plain theta 8e6", got, want, 1e-6);
    // YaRN: the fast pairs keep theta's frequency, the slow ones divide it by the factor, the ramp between
    constexpr double kPi = 3.14159265358979323846;
    const double lo = std::floor(64 * std::log(65536 / (32 * 2 * kPi)) / (2 * std::log(160000.0)));
    const double hi = std::ceil(64 * std::log(65536 / (1 * 2 * kPi)) / (2 * std::log(160000.0)));
    got.assign(yarn, yarn + 32);
    for (int i = 0; i < 32; ++i) {
        const double ex = std::pow(160000.0, -2.0 * i / 64), ramp = std::clamp((i - lo) / (hi - lo), 0.0, 1.0);
        want[i] = ex / 16 * ramp + ex * (1 - ramp);
    }
    bad += compare("rope freqs: YaRN theta 160000 x16", got, want, 1e-6);
    std::printf("  (YaRN ramp from pair %.0f to %.0f of 32)\n", lo, hi);
    return bad;
}

/// The angle as vLLM's float32 table has it (positions times inv_freq in FP32: at position 70000 the product's rounding
/// alone moves it by ~4e-3 rad, so a double angle is not the reference), its cos and sin in double.
double ang32(int32_t pos, float inv) { return (double) ((float) pos * inv); }

void ref_turn(double& a, double& b, double ang, bool inverse) {
    const double c = std::cos(ang), s = inverse ? -std::sin(ang) : std::sin(ang);
    const double a2 = a * c - b * s, b2 = a * s + b * c;
    a = a2;
    b = b2;
}

int test_rope() {
    strata::parity::Device dev;
    int bad = 0;
    const int T = 5, H = 6, HD = 512, R = 64;
    std::vector<int32_t> pos = {0, 1, 127, 4000, 70000};
    float inv[32];
    k::ernie5_5_rope_freqs(160000, R, 16.0, 65536, 32, 1, inv);
    std::vector<float> invv(inv, inv + 32), ones(HD, 1.0f), x = randn((size_t) T * H * HD, 3.0f);
    float *dx = dev.upload(x), *di = dev.upload(invv), *d1 = dev.upload(ones);
    int32_t* dp = dev.upload(pos);
    // HCA's q: the head normed without weight, then its last 64 turned GPT-J
    k::ernie5_5_rope(dx, dp, di, T, H, HD, R, k::Ernie5_5Rope::gptj_tail, false, d1, 1e-6f, nullptr);
    std::vector<double> want(x.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const float* xh = &x[((size_t) t * H + h) * HD];
            double ss = 0;
            for (int d = 0; d < HD; ++d) ss += (double) xh[d] * xh[d];
            const double r = 1.0 / std::sqrt(ss / HD + 1e-6);
            double* w = &want[((size_t) t * H + h) * HD];
            for (int d = 0; d < HD; ++d) w[d] = xh[d] * r;
            for (int i = 0; i < R / 2; ++i) ref_turn(w[HD - R + 2 * i], w[HD - R + 2 * i + 1], ang32(pos[t], inv[i]), false);
        }
    bad += compare("rope gptj_tail + head norm (HCA q)", down(dx, x.size()), want, 2e-5);
    // the output's de-rotation turns it back: the normed head again
    k::ernie5_5_rope(dx, dp, di, T, H, HD, R, k::Ernie5_5Rope::gptj_tail, true, nullptr, 0.0f, nullptr);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int i = 0; i < R / 2; ++i) {
                double* w = &want[((size_t) t * H + h) * HD];
                ref_turn(w[HD - R + 2 * i], w[HD - R + 2 * i + 1], ang32(pos[t], inv[i]), true);
            }
    bad += compare("rope gptj_tail inverse (HCA output)", down(dx, x.size()), want, 2e-5);
    // the indexer's: neox over the first 64 of 128, no norm
    const int IH = 4, ID = 128;
    float pinv[32];
    k::ernie5_5_rope_freqs(8e6, R, 1.0, 1048576, 32, 1, pinv);
    std::vector<float> y = randn((size_t) T * IH * ID), pv(pinv, pinv + 32);
    float *dy = dev.upload(y), *dpi = dev.upload(pv);
    k::ernie5_5_rope(dy, dp, dpi, T, IH, ID, R, k::Ernie5_5Rope::neox_head, false, nullptr, 0.0f, nullptr);
    std::vector<double> wy(y.begin(), y.end());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < IH; ++h)
            for (int i = 0; i < R / 2; ++i) {
                double* w = &wy[((size_t) t * IH + h) * ID];
                ref_turn(w[i], w[i + R / 2], ang32(pos[t], pinv[i]), false);
            }
    bad += compare("rope neox_head (indexer q)", down(dy, y.size()), wy, 2e-5);
    return bad;
}

// ---- HCA

int test_compress() {
    strata::parity::Device dev;
    const int RATIO = 128, D = 512, CELLS = 3 * RATIO;
    std::vector<int32_t> pos = {5, 127, 200, 255, 383};   // 127, 255 and 383 complete blocks 0, 1 and 2
    const int T = (int) pos.size();
    std::vector<float> kv = randn((size_t) CELLS * D), score = randn((size_t) CELLS * D, 2.0f),
                       ape = randn((size_t) RATIO * D, 0.5f), w = randn(D, 0.3f);
    for (auto& v : w) v += 1.0f;
    std::vector<float> outh((size_t) 3 * D, 0.0f);
    float *dkv = dev.upload(kv), *ds = dev.upload(score), *da = dev.upload(ape), *dw = dev.upload(w),
          *dout = dev.upload(outh);
    int32_t* dp = dev.upload(pos);
    k::ernie5_5_compress(dkv, ds, da, dw, 1e-6f, RATIO, dp, T, D, dout, nullptr);
    std::vector<double> want((size_t) 3 * D, 0.0);
    for (int c = 0; c < 3; ++c) {
        std::vector<double> C(D);
        for (int d = 0; d < D; ++d) {
            double mx = -HUGE_VAL;
            for (int j = 0; j < RATIO; ++j) mx = std::max(mx, (double) score[(size_t) (c * RATIO + j) * D + d] + ape[(size_t) j * D + d]);
            double sum = 0, acc = 0;
            for (int j = 0; j < RATIO; ++j) {
                const double e = std::exp(score[(size_t) (c * RATIO + j) * D + d] + ape[(size_t) j * D + d] - mx);
                sum += e;
                acc += e * kv[(size_t) (c * RATIO + j) * D + d];
            }
            C[d] = acc / sum;
        }
        double ss = 0;
        for (double v : C) ss += v * v;
        const double r = 1.0 / std::sqrt(ss / D + 1e-6);
        for (int d = 0; d < D; ++d) want[(size_t) c * D + d] = C[d] * r * w[d];
    }
    return compare("compress (ratio 128, softmax pool + norm)", down(dout, outh.size()), want, 2e-5);
}

/// softmax over rows with a sink of zero value: out = sum P_j row_j
void ref_attn(const std::vector<const float*>& rows, const std::vector<const float*>& pe_rows, const float* q,
              const float* qpe, int D, int R, double scale, double sink, double* out) {
    std::vector<double> s(rows.size());
    double mx = sink;
    for (size_t j = 0; j < rows.size(); ++j) {
        double d = 0;
        for (int i = 0; i < D; ++i) d += (double) q[i] * rows[j][i];
        for (int i = 0; i < R; ++i) d += (double) qpe[i] * pe_rows[j][i];
        s[j] = d * scale;
        mx = std::max(mx, s[j]);
    }
    double den = std::exp(sink - mx);
    for (double& v : s) v = std::exp(v - mx), den += v;
    for (int i = 0; i < D; ++i) {
        double acc = 0;
        for (size_t j = 0; j < rows.size(); ++j) acc += s[j] * rows[j][i];
        out[i] = acc / den;
    }
}

int test_hca_attn() {
    strata::parity::Device dev;
    const int D = 512, H = 4, WIN = 128, RATIO = 128;
    std::vector<int32_t> pos = {0, 9, 127, 128, 300, 1100};
    const int T = (int) pos.size(), CELLS = 1101, BLOCKS = CELLS / RATIO;
    std::vector<float> q = randn((size_t) T * H * D, 0.06f), kv = randn((size_t) CELLS * D),
                       comp = randn((size_t) BLOCKS * D), sink = randn(H, 2.0f), outh((size_t) T * H * D);
    float *dq = dev.upload(q), *dkv = dev.upload(kv), *dc = dev.upload(comp), *dsk = dev.upload(sink),
          *dout = dev.upload(outh);
    int32_t* dp = dev.upload(pos);
    const double scale = 1.0 / std::sqrt(512.0);
    k::ernie5_5_hca_attn(dq, dkv, dc, dsk, dp, T, H, WIN, RATIO, (float) scale, dout, nullptr);
    std::vector<double> want(outh.size());
    for (int t = 0; t < T; ++t) {
        std::vector<const float*> rows;
        const int p = pos[t], nwin = std::min(p + 1, WIN);
        for (int j = p + 1 - nwin; j <= p; ++j) rows.push_back(&kv[(size_t) j * D]);
        for (int c = 0; c < (p + 1) / RATIO; ++c) rows.push_back(&comp[(size_t) c * D]);
        for (int h = 0; h < H; ++h)
            ref_attn(rows, rows, &q[((size_t) t * H + h) * D], nullptr, D, 0, scale, sink[h], &want[((size_t) t * H + h) * D]);
    }
    return compare("hca attention (window + blocks + sink)", down(dout, outh.size()), want, 2e-5);
}

int test_vha() {
    strata::parity::Device dev;
    const int H = 64, RK = 16, D = 40, T = 3;
    std::vector<float> u = randn((size_t) H * RK, 0.2f), v = randn((size_t) H * RK, 0.2f), m((size_t) H * H),
                       o = randn((size_t) T * H * D), outh(o.size());
    k::ernie5_5_vha_matrix(u.data(), v.data(), H, RK, m.data());
    float *dm = dev.upload(m), *dout = dev.upload(outh), *dov = dev.upload(o);
    k::ernie5_5_vha(dm, dov, dout, T, H, D, nullptr);
    std::vector<double> want(o.size());
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int g = 0; g < H; ++g) {
                    double mhg = h == g ? 1.0 : 0.0;
                    for (int r = 0; r < RK; ++r) mhg += (double) v[(size_t) h * RK + r] * u[(size_t) g * RK + r];
                    acc += mhg * o[((size_t) t * H + g) * D + d];
                }
                want[((size_t) t * H + h) * D + d] = acc;
            }
    return compare("vha (I + V U^T over heads)", down(dout, outh.size()), want, 1e-5);
}

// ---- DSA

int test_indexer() {
    strata::parity::Device dev;
    const int D = 128, H = 8, WIN = 128, TOPK = 2048;
    std::vector<int32_t> pos(300);
    std::iota(pos.begin(), pos.end(), 0);   // the whole prompt: every cell gets its key
    const int T = (int) pos.size();
    std::vector<float> kr = randn((size_t) T * D, 2.0f), lw = randn(D, 0.2f), lb = randn(D, 0.1f),
                       q = randn((size_t) T * H * D), wt = randn((size_t) T * H), keysh((size_t) T * D);
    for (auto& v : lw) v += 1.0f;
    float pinv[32];
    k::ernie5_5_rope_freqs(8e6, 64, 1.0, 1048576, 32, 1, pinv);
    std::vector<float> pv(pinv, pinv + 32);
    float *dkr = dev.upload(kr), *dlw = dev.upload(lw), *dlb = dev.upload(lb), *dpi = dev.upload(pv),
          *dkeys = dev.upload(keysh);
    int32_t* dp = dev.upload(pos);
    k::ernie5_5_idx_keys(dkr, dlw, dlb, 1e-6f, dpi, 64, dp, T, dkeys, nullptr);
    std::vector<double> keys((size_t) T * D);
    for (int t = 0; t < T; ++t) {
        double mean = 0, var = 0;
        for (int d = 0; d < D; ++d) mean += kr[(size_t) t * D + d];
        mean /= D;
        for (int d = 0; d < D; ++d) var += (kr[(size_t) t * D + d] - mean) * (kr[(size_t) t * D + d] - mean);
        const double r = 1.0 / std::sqrt(var / D + 1e-6);
        double* kk = &keys[(size_t) pos[t] * D];
        for (int d = 0; d < D; ++d) kk[d] = (kr[(size_t) t * D + d] - mean) * r * lw[d] + lb[d];
        for (int i = 0; i < 32; ++i) ref_turn(kk[i], kk[i + 32], ang32(pos[t], pinv[i]), false);
    }
    int bad = compare("indexer keys (LayerNorm + neox 64)", down(dkeys, keysh.size()), keys, 2e-5);

    // the steps without the window, then GLM's per-key scores over them
    std::vector<int32_t> steps((size_t) T * k::kStepCount, 0), so((size_t) T * k::kStepCount, 0);
    for (int t = 0; t < T; ++t) steps[(size_t) t * k::kStepCount + k::kStepPos] = pos[t];
    int32_t *dsi = dev.upload(steps), *dso = dev.upload(so);
    k::ernie5_5_idx_steps(dsi, T, WIN, TOPK, dso, nullptr);
    so = down(dso, so.size());
    int step_bad = 0;
    for (int t = 0; t < T; ++t) {
        const int n = std::max(pos[t] + 1 - WIN, 0);
        const int32_t* s = &so[(size_t) t * k::kStepCount];
        step_bad += s[k::kStepNBid] != n || s[k::kStepNKv] != n || s[k::kStepWidth] != std::min(n, TOPK);
    }
    std::printf("  %-40s %s\n", "indexer steps (window left out)", step_bad ? "*** FAIL ***" : "ok");
    bad += step_bad ? 1 : 0;
    const int64_t MAXB = T;
    std::vector<float> sc((size_t) T * MAXB, -7.0f);
    float *dq = dev.upload(q), *dw = dev.upload(wt), *dsc = dev.upload(sc);
    k::glm5_idx_scores(dkeys, dq, dw, H, dso, T, MAXB, dsc, nullptr);
    sc = down(dsc, sc.size());
    std::vector<float> got;
    std::vector<double> want;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < std::max(pos[t] + 1 - WIN, 0); ++j) {
            double s = 0;
            for (int h = 0; h < H; ++h) {
                double d = 0;
                for (int i = 0; i < D; ++i) d += (double) q[((size_t) t * H + h) * D + i] * keys[(size_t) j * D + i];
                s += std::max(d, 0.0) * wt[(size_t) t * H + h];
            }
            got.push_back(sc[(size_t) t * MAXB + j]);
            want.push_back(s);
        }
    bad += compare("indexer scores (sum_h w relu(q.k))", got, want, 1e-4);
    return bad;
}

int test_dsa() {
    strata::parity::Device dev;
    const int L = 512, R = 64, H = 4, WIN = 128, TOPK = 16, CAP = TOPK + WIN;
    std::vector<int32_t> pos = {3, 140, 600};
    const int T = (int) pos.size(), CELLS = 601;
    // the indexer's picks: distinct cells before the window
    std::vector<int32_t> topk((size_t) T * TOPK, -1);
    for (int t = 0; t < T; ++t) {
        const int n = std::min(std::max(pos[t] + 1 - WIN, 0), TOPK);
        std::vector<int32_t> c(std::max(pos[t] + 1 - WIN, 0));
        std::iota(c.begin(), c.end(), 0);
        std::shuffle(c.begin(), c.end(), rng());
        for (int i = 0; i < n; ++i) topk[(size_t) t * TOPK + i] = c[i];
    }
    std::vector<int32_t> ids((size_t) T * CAP);
    int32_t *dt = dev.upload(topk), *dp = dev.upload(pos), *di = dev.upload(ids);
    k::ernie5_5_dsa_ids(dt, TOPK, dp, TOPK, WIN, T, CAP, di, nullptr);
    ids = down(di, ids.size());
    int id_bad = 0;
    for (int t = 0; t < T; ++t) {
        const int seq = pos[t] + 1, n = std::min(std::max(seq - WIN, 0), TOPK), w = std::min(seq, WIN);
        for (int j = 0; j < CAP; ++j) {
            const int32_t want = j < n ? topk[(size_t) t * TOPK + j] : j < n + w ? seq - w + (j - n) : -1;
            id_bad += ids[(size_t) t * CAP + j] != want;
        }
    }
    std::printf("  %-40s %s\n", "dsa ids (picks, then the window)", id_bad ? "*** FAIL ***" : "ok");
    std::vector<float> ql = randn((size_t) T * H * L, 0.05f), qp = randn((size_t) T * H * R, 0.1f),
                       lat = randn((size_t) CELLS * L), kpe = randn((size_t) CELLS * R), sink = randn(H, 2.0f),
                       outh((size_t) T * H * L);
    float *dql = dev.upload(ql), *dqp = dev.upload(qp), *dl = dev.upload(lat), *dk = dev.upload(kpe),
          *ds = dev.upload(sink), *dout = dev.upload(outh);
    const double scale = 1.0 / std::sqrt(256.0);
    k::ernie5_5_mla_attn(dql, dqp, dl, dk, di, CAP, ds, H, (float) scale, T, dout, nullptr);
    std::vector<double> want(outh.size());
    for (int t = 0; t < T; ++t) {
        std::vector<const float*> rows, pes;
        for (int j = 0; j < CAP; ++j) {
            const int32_t c = ids[(size_t) t * CAP + j];
            if (c < 0) continue;
            rows.push_back(&lat[(size_t) c * L]);
            pes.push_back(&kpe[(size_t) c * R]);
        }
        for (int h = 0; h < H; ++h)
            ref_attn(rows, pes, &ql[((size_t) t * H + h) * L], &qp[((size_t) t * H + h) * R], L, R, scale, sink[h],
                     &want[((size_t) t * H + h) * L]);
    }
    return (id_bad ? 1 : 0) + compare("sparse MLA (latent + rope part + sink)", down(dout, outh.size()), want, 2e-5);
}

// ---- FFN and output

int test_router() {
    strata::parity::Device dev;
    const int T = 4, E = 512, K = 10;
    std::vector<float> lg = randn((size_t) T * 2 * E, 2.0f), bias = randn(E, 0.1f), sc = randn(E, 0.3f);
    for (auto& v : sc) v = 1.0f + std::fabs(v);
    std::vector<int32_t> ids((size_t) T * K);
    std::vector<float> w((size_t) T * K);
    float *dl = dev.upload(lg), *db = dev.upload(bias), *ds = dev.upload(sc), *dw = dev.upload(w);
    int32_t* di = dev.upload(ids);
    k::ernie5_5_router(dl, db, ds, T, E, K, di, dw, nullptr);
    ids = down(di, ids.size());
    w = down(dw, w.size());
    int id_bad = 0;
    std::vector<double> want;
    std::vector<float> got;
    for (int t = 0; t < T; ++t) {
        std::vector<double> s(E);
        for (int e = 0; e < E; ++e) s[e] = sigm(lg[(size_t) t * 2 * E + e]) + sigm(lg[(size_t) t * 2 * E + E + e]);
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += s[order[i]];
        for (int i = 0; i < K; ++i) {
            id_bad += ids[(size_t) t * K + i] != order[i];
            want.push_back(s[order[i]] / std::max(sum, 1e-20) * sc[order[i]]);
            got.push_back(w[(size_t) t * K + i]);
        }
    }
    std::printf("  %-40s %s\n", "router picks (sigmoid sum + bias)", id_bad ? "*** FAIL ***" : "ok");
    return (id_bad ? 1 : 0) + compare("router weights (renorm x expert scale)", got, want, 1e-5);
}

int test_situ_head_multimax() {
    strata::parity::Device dev;
    int bad = 0;
    {
        const int T = 3, W = 2048;
        std::vector<float> gu = randn((size_t) T * 2 * W, 6.0f), outh((size_t) T * W);
        float *dg = dev.upload(gu), *dout = dev.upload(outh);
        k::ernie5_5_situ_glu(dg, dout, W, T, 4.0f, 25.0f, nullptr);
        std::vector<double> want(outh.size());
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < W; ++i) {
                const double g = gu[(size_t) t * 2 * W + i], u = gu[(size_t) t * 2 * W + W + i];
                want[(size_t) t * W + i] = 4.0 * std::tanh(g / 4.0) * sigm(g) * 25.0 * std::tanh(u / 25.0);
            }
        bad += compare("SiTU-GLU (beta 4, linear 25)", down(dout, outh.size()), want, 2e-6);
    }
    {
        const int T = 3, N = 4096;
        std::vector<float> x = randn((size_t) T * 4 * N), mixes = randn((size_t) T * 4, 3.0f), base = randn(4, 0.5f),
                           y((size_t) T * N);
        float *dx = dev.upload(x), *dm = dev.upload(mixes), *db = dev.upload(base), *dy = dev.upload(y);
        k::ernie5_5_hc_head(dx, dm, 0.7f, db, 1e-6f, 1e-6f, dy, N, T, nullptr);
        std::vector<double> want(y.size());
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int i = 0; i < 4 * N; ++i) ss += (double) x[(size_t) t * 4 * N + i] * x[(size_t) t * 4 * N + i];
            const double r = 1.0 / std::sqrt(ss / (4 * N) + 1e-6);
            double pre[4];
            for (int s = 0; s < 4; ++s) pre[s] = sigm(mixes[(size_t) t * 4 + s] * r * 0.7 + base[s]) + 1e-6;
            for (int n = 0; n < N; ++n) {
                double v = 0;
                for (int s = 0; s < 4; ++s) v += pre[s] * x[((size_t) t * 4 + s) * N + n];
                want[(size_t) t * N + n] = v;
            }
        }
        bad += compare("hc_head (eps inside the root)", down(dy, y.size()), want, 1e-5);
    }
    {
        const int N = 4096;
        std::vector<float> lg = randn(N, 20.0f), rg = {-15.0f, 10.0f, -30.0f, 25.0f}, ts = {0.3f, -0.2f, 0.01f, -0.02f};
        float *dl = dev.upload(lg), *dr = dev.upload(rg), *dt = dev.upload(ts);
        k::ernie5_5_multimax(dl, N, dr, dt, nullptr);
        std::vector<double> want(N);
        for (int i = 0; i < N; ++i) {
            const double x = lg[i];
            const double c = std::max(rg[2] - x, 0.0), d = std::max(x - rg[3], 0.0);
            want[i] = x + ts[0] * std::max(rg[0] - x, 0.0) + ts[1] * std::max(x - rg[1], 0.0) + ts[2] * c * c + ts[3] * d * d;
        }
        bad += compare("multimax", down(dl, (size_t) N), want, 1e-6);
    }
    return bad;
}

/// glm5_hc_pre's ERNIE form: 1 / (sqrt(mean) + eps), with a large eps so the two forms differ visibly
int test_hc_pre_outside() {
    strata::parity::Device dev;
    const int T = 3, N = 4096, HC = 4, MIX = 24;
    const float scale[3] = {0.9f, 1.1f, 1.7f};
    const float rms_eps = 0.5f, hc_eps = 1e-6f;
    std::vector<float> x = randn((size_t) T * HC * N, 0.3f), mixes = randn((size_t) T * MIX, 5.0f), base = randn(MIX, 0.5f),
                       sc(scale, scale + 3), y((size_t) T * N), post((size_t) T * HC), comb((size_t) T * HC * HC);
    float *dx = dev.upload(x), *dm = dev.upload(mixes), *ds = dev.upload(sc), *db = dev.upload(base), *dy = dev.upload(y),
          *dpo = dev.upload(post), *dc = dev.upload(comb);
    k::glm5_hc_pre(dx, dm, ds, db, rms_eps, hc_eps, 20, dy, dpo, dc, N, T, nullptr, 4, 1.0f, k::HcRms::eps_outside_sqrt);
    std::vector<double> wy(y.size()), wp(post.size()), wc(comb.size());
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int i = 0; i < HC * N; ++i) ss += (double) x[(size_t) t * HC * N + i] * x[(size_t) t * HC * N + i];
        const double inv = 1.0 / (std::sqrt(ss / (HC * N)) + rms_eps);
        double m[MIX];
        for (int i = 0; i < MIX; ++i) m[i] = mixes[(size_t) t * MIX + i] * inv;
        double pre[HC];
        for (int s = 0; s < HC; ++s) {
            pre[s] = sigm(m[s] * scale[0] + base[s]) + hc_eps;
            wp[(size_t) t * HC + s] = 2.0 * sigm(m[HC + s] * scale[1] + base[HC + s]);
        }
        // vLLM's mhc_pre_torch on the [src][dst] matrix: softmax over dst, + eps, then columns, then rows and columns
        double c[HC][HC];
        for (int i = 0; i < HC; ++i) {
            double mx = -HUGE_VAL, sum = 0;
            for (int j = 0; j < HC; ++j) mx = std::max(mx, m[2 * HC + HC * i + j] * scale[2] + base[2 * HC + HC * i + j]);
            for (int j = 0; j < HC; ++j) sum += c[i][j] = std::exp(m[2 * HC + HC * i + j] * scale[2] + base[2 * HC + HC * i + j] - mx);
            for (int j = 0; j < HC; ++j) c[i][j] = c[i][j] / sum + hc_eps;
        }
        auto cols = [&] {
            for (int j = 0; j < HC; ++j) {
                double s = hc_eps;
                for (int i = 0; i < HC; ++i) s += c[i][j];
                for (int i = 0; i < HC; ++i) c[i][j] /= s;
            }
        };
        auto rows = [&] {
            for (int i = 0; i < HC; ++i) {
                double s = hc_eps;
                for (int j = 0; j < HC; ++j) s += c[i][j];
                for (int j = 0; j < HC; ++j) c[i][j] /= s;
            }
        };
        cols();
        for (int r = 1; r < 20; ++r) { rows(); cols(); }
        for (int i = 0; i < HC; ++i)
            for (int j = 0; j < HC; ++j) wc[(size_t) t * HC * HC + (size_t) (HC * i + j)] = c[i][j];
        for (int n = 0; n < N; ++n) {
            double v = 0;
            for (int s = 0; s < HC; ++s) v += pre[s] * x[((size_t) t * HC + s) * N + n];
            wy[(size_t) t * N + n] = v;
        }
    }
    return compare("hc_pre eps outside: y", down(dy, y.size()), wy, 1e-5) +
           compare("hc_pre eps outside: post", down(dpo, post.size()), wp, 1e-5) +
           compare("hc_pre eps outside: comb", down(dc, comb.size()), wc, 1e-4);
}

/// The engine's glue: the token-level top-k (ties to the lower cell, ascending ids), the experts' gather and
/// weighted sum, the gate, MXFP4 to BF16 against mxfp4.hpp's host reading
int test_glue() {
    strata::parity::Device dev;
    // top-k over rows of 0, 5, 300 and 3000 candidates, scores with many exact ties and negatives
    const int TOPK = 64;
    const std::vector<int32_t> n = {0, 5, 300, 3000};
    const int T = (int) n.size(), STRIDE = 3001;
    std::vector<float> sc((size_t) T * STRIDE);
    for (auto& v : sc) v = (float) ((int) (rng()() % 41) - 20) * 0.25f;
    std::vector<int32_t> steps((size_t) T * k::kStepCount, 0), ids((size_t) T * TOPK, 7);
    for (int t = 0; t < T; ++t) steps[(size_t) t * k::kStepCount + k::kStepNBid] = n[(size_t) t];
    float* dsc = dev.upload(sc);
    int32_t *dst = dev.upload(steps), *dids = dev.upload(ids);
    k::ernie5_5_topk(dsc, dst, T, STRIDE, TOPK, dids, nullptr);
    ids = down(dids, ids.size());
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> order((size_t) n[(size_t) t]);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return sc[(size_t) t * STRIDE + a] > sc[(size_t) t * STRIDE + b];
        });
        order.resize(std::min<size_t>(order.size(), TOPK));
        std::sort(order.begin(), order.end());
        for (int j = 0; j < TOPK; ++j)
            bad += ids[(size_t) t * TOPK + j] != (j < (int) order.size() ? order[(size_t) j] : -1);
    }
    std::printf("  %-40s %s\n", "token top-k (ties to the lower cell)", bad ? "*** FAIL ***" : "ok");
    int fails = bad ? 1 : 0;
    // the gather and the weighted sum of k picks a token
    const int TT = 5, K = 3, W = 40;
    std::vector<float> src = randn((size_t) TT * W), w = randn((size_t) TT * K), y = randn((size_t) TT * K * W);
    std::vector<int32_t> rows((size_t) TT * K), slot((size_t) TT * K);
    for (int i = 0; i < TT * K; ++i) rows[(size_t) i] = (int32_t) (rng()() % TT), slot[(size_t) i] = TT * K - 1 - i;
    std::vector<float> g((size_t) TT * K * W), out((size_t) TT * W);
    float *dsrc = dev.upload(src), *dg = dev.upload(g), *dy = dev.upload(y), *dw = dev.upload(w),
          *dout = dev.upload(out);
    int32_t *drows = dev.upload(rows), *dslot = dev.upload(slot);
    k::ernie5_5_gather_rows(dsrc, drows, (int64_t) TT * K, W, dg, nullptr);
    k::ernie5_5_moe_combine(dy, dslot, dw, TT, K, W, dout, nullptr);
    std::vector<double> wg(g.size()), wo(out.size(), 0.0);
    for (int i = 0; i < TT * K; ++i)
        for (int c = 0; c < W; ++c) wg[(size_t) i * W + c] = src[(size_t) rows[(size_t) i] * W + c];
    for (int t = 0; t < TT; ++t)
        for (int j = 0; j < K; ++j)
            for (int c = 0; c < W; ++c)
                wo[(size_t) t * W + c] += (double) w[(size_t) t * K + j] * y[(size_t) slot[(size_t) t * K + j] * W + c];
    fails += compare("gather rows", down(dg, g.size()), wg, 0);
    fails += compare("experts' weighted sum", down(dout, out.size()), wo, 1e-6);
    std::vector<float> gate = randn(64, 3.0f), x = randn(64);
    float *dx = dev.upload(x), *dgate = dev.upload(gate);
    k::ernie5_5_sigmoid_mul(dx, dgate, 64, nullptr);
    std::vector<double> wx(64);
    for (int i = 0; i < 64; ++i) wx[(size_t) i] = x[(size_t) i] * sigm(gate[(size_t) i]);
    fails += compare("sigmoid gate", down(dx, 64), wx, 1e-6);
    // MXFP4: every code in every position, scales across the range (0 the subnormal 2^-127)
    const int R = 6, KK = 128;
    std::vector<uint8_t> codes((size_t) R * KK / 2), scales((size_t) R * KK / 32);
    for (auto& c : codes) c = (uint8_t) (rng()() & 0xFF);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = (uint8_t) (i == 0 ? 0 : 100 + rng()() % 60);
    std::vector<uint16_t> want((size_t) R * KK), got(want.size());
    strata::kernels::mxfp4::dequant_bf16(codes.data(), scales.data(), R, KK, want.data());
    uint8_t *dc = dev.upload(codes), *ds = dev.upload(scales);
    uint16_t* dgot = dev.upload(got);
    k::ernie5_5_mxfp4_bf16(dc, ds, R, KK, dgot, nullptr);
    got = down(dgot, got.size());
    const bool same = got == want;
    std::printf("  %-40s %s\n", "MXFP4 to BF16 (bit for bit)", same ? "ok" : "*** FAIL ***");
    return fails + (same ? 0 : 1);
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    try {
        int bad = 0;
        std::printf("ernie5_5_parity\n");
        bad += test_rope_freqs();
        bad += test_rope();
        bad += test_compress();
        bad += test_hca_attn();
        bad += test_vha();
        bad += test_indexer();
        bad += test_dsa();
        bad += test_router();
        bad += test_situ_head_multimax();
        bad += test_hc_pre_outside();
        bad += test_glue();
        std::printf(bad ? "ernie5_5_parity: %d FAILED\n" : "ernie5_5_parity: all passed\n", bad);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
