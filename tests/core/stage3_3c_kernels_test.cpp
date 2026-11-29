// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// tests/core/stage3_3c_kernels_test.cpp - FP64 host-reference parity tests for all Stage 3c shared parameterized
// kernels (B1 embed_norm_rows, B3 attn_res_mix, B4 loop_ctrl_cat_rms/apply_norm, B6 shortconv4_multi + dynamic taps +
// rollback ring, B7 qr_l2_clip_tau & kv_clip_rms_store_f16, B12 situ_f32, B14 logit_softcap & router_sigmoid_bias_topk,
// and U4 QSA pre-projection pooling + head-weighted NoPE scoring + top-k), verified on both Inkling-like and generic
// non-Inkling geometries.
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_ops.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace K = strata::kernels;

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
    std::printf("  %-36s max_abs=%.3e\n", label, max_abs);
    check(max_abs < tol, label);
}

template <typename T> T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    strata::gpu::alloc_device(&d, h.size() * sizeof(T));
    if (!h.empty()) strata::gpu::copy(d, h.data(), h.size() * sizeof(T));
    return d;
}

template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) strata::gpu::copy(h.data(), d, n * sizeof(T));
    return h;
}

void test_b1(const char* tag, int M, int D) {
    std::mt19937 rng(101 + D);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> raw((size_t) M * D), nw((size_t) D), img((size_t) M * D), ref((size_t) M * D);
    std::vector<uint8_t> is_img((size_t) M, 0);
    for (float& v : raw) v = nd(rng);
    for (float& v : nw) v = nd(rng);
    for (float& v : img) v = nd(rng);
    is_img[1] = 1;
    const float eps = 1e-6f;
    for (int m = 0; m < M; ++m) {
        if (is_img[(size_t) m]) {
            for (int d = 0; d < D; ++d) ref[(size_t) m * D + d] = img[(size_t) m * D + d];
        } else {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += (double) raw[(size_t) m * D + d] * raw[(size_t) m * D + d];
            const double inv = 1.0 / std::sqrt(ss / (double) D + (double) eps);
            for (int d = 0; d < D; ++d) ref[(size_t) m * D + d] = (float) ((double) raw[(size_t) m * D + d] * inv * nw[(size_t) d]);
        }
    }
    float *dr = upload(raw), *dn = upload(nw), *di = upload(img), *dout = nullptr;
    uint8_t* df = upload(is_img);
    strata::gpu::alloc_device(&dout, raw.size() * sizeof(float));
    K::embed_norm_rows(dr, dn, df, di, dout, M, D, eps, nullptr);
    check_vec(tag, download(dout, raw.size()), ref, 1e-4);
    for (const void* p : {(const void*) dr, (const void*) dn, (const void*) di, (const void*) dout, (const void*) df})
        strata::gpu::free(p);
}

void test_b3(const char* tag, int M, int D, int n_blocks, int n_queries) {
    std::mt19937 rng(202 + D);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int block_stride = (M + 2) * D;
    std::vector<float> blk((size_t) n_blocks * block_stride), cur((size_t) M * D), qv((size_t) n_queries * D);
    for (float& v : blk) v = nd(rng);
    for (float& v : cur) v = nd(rng);
    for (float& v : qv) v = nd(rng);
    const float eps = 1e-6f;
    const int S = n_blocks + 1;
    std::vector<float> ref((size_t) n_queries * M * D, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<double> inv_s((size_t) S);
        auto src_ptr = [&](int s) -> const float* {
            return s < n_blocks ? (blk.data() + (size_t) s * block_stride + (size_t) m * D) : (cur.data() + (size_t) m * D);
        };
        for (int s = 0; s < S; ++s) {
            const float* sp = src_ptr(s);
            double ss = 0.0;
            for (int d = 0; d < D; ++d) ss += (double) sp[d] * sp[d];
            inv_s[(size_t) s] = 1.0 / std::sqrt(ss / (double) D + (double) eps);
        }
        for (int q = 0; q < n_queries; ++q) {
            std::vector<double> sc((size_t) S);
            double mx = -1e30;
            for (int s = 0; s < S; ++s) {
                const float* sp = src_ptr(s);
                double dt = 0.0;
                for (int d = 0; d < D; ++d) dt += (double) sp[d] * qv[(size_t) q * D + d];
                sc[(size_t) s] = dt * inv_s[(size_t) s] / std::sqrt((double) D);
                mx = std::max(mx, sc[(size_t) s]);
            }
            double sum = 0.0;
            for (int s = 0; s < S; ++s) { sc[(size_t) s] = std::exp(sc[(size_t) s] - mx); sum += sc[(size_t) s]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int s = 0; s < S; ++s) acc += (sc[(size_t) s] / sum) * inv_s[(size_t) s] * src_ptr(s)[d];
                ref[((size_t) q * M + m) * D + d] = (float) acc;
            }
        }
    }
    float *db = upload(blk), *dc = upload(cur), *dq = upload(qv), *dout = nullptr;
    strata::gpu::alloc_device(&dout, ref.size() * sizeof(float));
    K::attn_res_mix(db, dc, dq, dout, n_blocks, block_stride, M, D, n_queries, eps, nullptr);
    check_vec(tag, download(dout, ref.size()), ref, 1e-4);
    for (const void* p : {(const void*) db, (const void*) dc, (const void*) dq, (const void*) dout})
        strata::gpu::free(p);
}

void test_b4(const char* tag, int M, int D, int rank) {
    std::mt19937 rng(303 + D);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> cur((size_t) M * D), msg((size_t) M * D), gate((size_t) M * rank);
    std::vector<float> wg((size_t) D * rank), wf((size_t) D * rank), nw((size_t) D);
    for (float& v : cur) v = nd(rng);
    for (float& v : msg) v = nd(rng);
    for (float& v : gate) v = nd(rng);
    for (float& v : wg) v = nd(rng);
    for (float& v : wf) v = nd(rng);
    for (float& v : nw) v = nd(rng);
    const float eps = 1e-6f;
    std::vector<float> ref_cat((size_t) M * 2 * D), ref_out((size_t) M * D);
    for (int m = 0; m < M; ++m) {
        double ssc = 0.0, ssm = 0.0;
        for (int d = 0; d < D; ++d) {
            ssc += (double) cur[(size_t) m * D + d] * cur[(size_t) m * D + d];
            ssm += (double) msg[(size_t) m * D + d] * msg[(size_t) m * D + d];
        }
        const double invc = 1.0 / std::sqrt(ssc / (double) D + eps);
        const double invm = 1.0 / std::sqrt(ssm / (double) D + eps);
        for (int d = 0; d < D; ++d) {
            ref_cat[(size_t) m * 2 * D + d] = (float) (cur[(size_t) m * D + d] * invc);
            ref_cat[(size_t) m * 2 * D + D + d] = (float) (msg[(size_t) m * D + d] * invm);
        }
        std::vector<double> tmp((size_t) D);
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double sg = 0.0, sf = 0.0;
            for (int r = 0; r < rank; ++r) {
                sg += (double) wg[(size_t) d * rank + r] * gate[(size_t) m * rank + r];
                sf += (double) wf[(size_t) d * rank + r] * gate[(size_t) m * rank + r];
            }
            const double v = (1.0 - std::tanh(std::clamp(sf, -15.0, 15.0))) * cur[(size_t) m * D + d] +
                             std::tanh(std::clamp(sg, -15.0, 15.0)) * msg[(size_t) m * D + d];
            tmp[(size_t) d] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / (double) D + eps);
        for (int d = 0; d < D; ++d) ref_out[(size_t) m * D + d] = (float) (tmp[(size_t) d] * inv * nw[(size_t) d]);
    }
    float *dc = upload(cur), *dm = upload(msg), *dg = upload(gate), *dwg = upload(wg), *dwf = upload(wf), *dnw = upload(nw);
    float *dcat = nullptr, *dout = nullptr;
    strata::gpu::alloc_device(&dcat, ref_cat.size() * sizeof(float));
    strata::gpu::alloc_device(&dout, ref_out.size() * sizeof(float));
    K::loop_ctrl_cat_rms(dc, dm, dcat, M, D, eps, nullptr);
    K::loop_ctrl_apply_norm(dc, dm, dg, dwg, dwf, dnw, dout, M, D, rank, eps, true, nullptr);
    check_vec(tag, download(dcat, ref_cat.size()), ref_cat, 1e-4);
    check_vec(tag, download(dout, ref_out.size()), ref_out, 1e-4);
    for (const void* p : {(const void*) dc, (const void*) dm, (const void*) dg, (const void*) dwg,
                          (const void*) dwf, (const void*) dnw, (const void*) dcat, (const void*) dout})
        strata::gpu::free(p);
}

void test_b6(const char* tag, int C, int n_dyn_heads, int head_dim) {
    std::mt19937 rng(404 + C);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int n_slots = 2, M = 6;
    const bool has_dyn = n_dyn_heads > 0;
    std::vector<float> xin((size_t) M * C), sw((size_t) C * 4), hist((size_t) n_slots * 3 * C);
    std::vector<float> dyn(has_dyn ? (size_t) M * n_dyn_heads * 4 : 1, 0.0f);
    for (float& v : xin) v = nd(rng);
    for (float& v : sw) v = nd(rng);
    for (float& v : hist) v = nd(rng);
    if (has_dyn) for (float& v : dyn) v = nd(rng);
    const std::vector<int32_t> as = {0, 1}, off = {0, 4}, cnt = {4, 2}, idx = {0, 2, 4, 5, 1, 3};
    std::vector<float> ref_y((size_t) M * C, 0.0f), ref_h = hist, ref_ring((size_t) 4 * 3 * C, 0.0f);
    const double scale = has_dyn ? (1.0 / 3.0) : 0.4472135954999579;
    for (int si = 0; si < n_slots; ++si) {
        const int slot = as[(size_t) si];
        for (int c = 0; c < C; ++c) {
            double h0 = ref_h[((size_t) slot * 3 + 0) * C + c];
            double h1 = ref_h[((size_t) slot * 3 + 1) * C + c];
            double h2 = ref_h[((size_t) slot * 3 + 2) * C + c];
            for (int k = 0; k < cnt[(size_t) si]; ++k) {
                const int m = idx[(size_t) off[(size_t) si] + (size_t) k];
                const double cur = xin[(size_t) m * C + c];
                double acc = h0 * sw[(size_t) c * 4 + 0] + h1 * sw[(size_t) c * 4 + 1] +
                             h2 * sw[(size_t) c * 4 + 2] + cur * sw[(size_t) c * 4 + 3];
                if (has_dyn) {
                    const int hd_idx = c / head_dim;
                    const float* dt = dyn.data() + ((size_t) m * n_dyn_heads + hd_idx) * 4;
                    acc += cur * dt[0] + h2 * dt[1] + h1 * dt[2] + h0 * dt[3];
                }
                ref_y[(size_t) m * C + c] = (float) ((cur + acc) * scale);
                h0 = h1; h1 = h2; h2 = cur;
                if (si == 0 && k < 4) {
                    ref_ring[((size_t) k * 3 + 0) * C + c] = (float) h0;
                    ref_ring[((size_t) k * 3 + 1) * C + c] = (float) h1;
                    ref_ring[((size_t) k * 3 + 2) * C + c] = (float) h2;
                }
            }
            ref_h[((size_t) slot * 3 + 0) * C + c] = (float) h0;
            ref_h[((size_t) slot * 3 + 1) * C + c] = (float) h1;
            ref_h[((size_t) slot * 3 + 2) * C + c] = (float) h2;
        }
    }
    float *dx = upload(xin), *dsw = upload(sw), *ddyn = has_dyn ? upload(dyn) : nullptr, *dh = upload(hist);
    float *dy = nullptr, *dring = nullptr;
    strata::gpu::alloc_device(&dy, ref_y.size() * sizeof(float));
    strata::gpu::alloc_device(&dring, ref_ring.size() * sizeof(float));
    int32_t *das = upload(as), *doff = upload(off), *dcnt = upload(cnt), *didx = upload(idx);
    K::shortconv4_multi(dx, dsw, ddyn, dh, das, doff, dcnt, didx, dy, n_slots, C, n_dyn_heads, head_dim, nullptr, dring, 4);
    check_vec(tag, download(dy, ref_y.size()), ref_y, 1e-4);
    check_vec(tag, download(dh, ref_h.size()), ref_h, 1e-5);
    check_vec(tag, download(dring, ref_ring.size()), ref_ring, 1e-5);
    for (const void* p : {(const void*) dx, (const void*) dsw, (const void*) ddyn, (const void*) dh,
                          (const void*) dy, (const void*) dring, (const void*) das, (const void*) doff,
                          (const void*) dcnt, (const void*) didx})
        strata::gpu::free(p);
}

void test_b7(const char* tag, int M, int nh, int nkv, int hd, int drel) {
    std::mt19937 rng(505 + hd);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> q((size_t) M * nh * hd), qs((size_t) nh * hd), r((size_t) M * nh * drel), rs((size_t) nh * drel);
    std::vector<float> ki((size_t) M * nkv * hd), vi((size_t) M * nkv * hd);
    for (float& v : q) v = nd(rng);
    for (float& v : qs) v = std::fabs(nd(rng)) + 0.1f;
    for (float& v : r) v = nd(rng);
    for (float& v : rs) v = std::fabs(nd(rng)) + 0.1f;
    for (float& v : ki) v = nd(rng);
    for (float& v : vi) v = nd(rng);
    const std::vector<int32_t> slots = {0, 1, 0, 1}, pos = {10, 9000, 16384, 512};
    const float qk_clip = 22.627416997969522f, rel_clip = 8.0f, alpha = 0.1f, eps = 1e-6f;
    const int floor_pos = 8192, swa_win = 1024, kv_stride = 1024;
    std::vector<float> ref_q = q, ref_r = r;
    for (int m = 0; m < M; ++m) {
        const double tau = 1.0 + alpha * std::log(std::max(1.0, (double) (pos[(size_t) m] + 1) / (double) floor_pos));
        for (int h = 0; h < nh; ++h) {
            double qss = 0.0;
            for (int d = 0; d < hd; ++d) {
                const double v = (double) q[((size_t) m * nh + h) * hd + d] * qs[(size_t) h * hd + d];
                qss += v * v;
            }
            const double qf = std::min(1.0, (double) qk_clip / (std::sqrt(qss) + 1e-6)) * tau;
            for (int d = 0; d < hd; ++d)
                ref_q[((size_t) m * nh + h) * hd + d] = (float) ((double) q[((size_t) m * nh + h) * hd + d] * qs[(size_t) h * hd + d] * qf);
            double rss = 0.0;
            for (int d = 0; d < drel; ++d) {
                const double v = (double) r[((size_t) m * nh + h) * drel + d] * rs[(size_t) h * drel + d];
                rss += v * v;
            }
            const double rf = std::min(1.0, (double) rel_clip / (std::sqrt(rss) + 1e-6)) * tau;
            for (int d = 0; d < drel; ++d)
                ref_r[((size_t) m * nh + h) * drel + d] = (float) ((double) r[((size_t) m * nh + h) * drel + d] * rs[(size_t) h * drel + d] * rf);
        }
    }
    float *dq = upload(q), *dqs = upload(qs), *dr = upload(r), *drs = upload(rs), *dki = upload(ki), *dvi = upload(vi);
    int32_t *dsl = upload(slots), *dpos = upload(pos);
    K::qr_l2_clip_tau(dq, dqs, dr, drs, dpos, M, nh, hd, drel, qk_clip, rel_clip, floor_pos, alpha, false, nullptr);
    check_vec(tag, download(dq, q.size()), ref_q, 1e-3);
    check_vec(tag, download(dr, r.size()), ref_r, 1e-3);

    const size_t kv_elems = (size_t) 2 * kv_stride * nkv * hd;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    strata::gpu::alloc_device(&dkc, kv_elems * sizeof(uint16_t));
    strata::gpu::alloc_device(&dvc, kv_elems * sizeof(uint16_t));
    K::kv_clip_rms_store_f16(dki, dvi, dkc, dvc, dsl, dpos, M, nkv, hd, qk_clip, eps, true, swa_win, kv_stride, nullptr);
    const std::vector<uint16_t> hkc = download(dkc, kv_elems), hvc = download(dvc, kv_elems);
    double max_k = 0.0, max_v = 0.0;
    for (int m = 0; m < M; ++m) {
        const int s = slots[(size_t) m], kp = pos[(size_t) m] % swa_win;
        for (int kh = 0; kh < nkv; ++kh) {
            double kss = 0.0, vss = 0.0;
            for (int d = 0; d < hd; ++d) {
                const double kv = ki[((size_t) m * nkv + kh) * hd + d];
                const double vv = vi[((size_t) m * nkv + kh) * hd + d];
                kss += kv * kv; vss += vv * vv;
            }
            const double kf = std::min(1.0, (double) qk_clip / (std::sqrt(kss) + 1e-6));
            const double vf = 1.0 / std::sqrt(vss / (double) hd + eps);
            for (int d = 0; d < hd; ++d) {
                const size_t off = (((size_t) s * kv_stride + kp) * nkv + kh) * hd + d;
                max_k = std::max(max_k, std::fabs((double) K::f32_from_f16(hkc[off]) - ki[((size_t) m * nkv + kh) * hd + d] * kf));
                max_v = std::max(max_v, std::fabs((double) K::f32_from_f16(hvc[off]) - vi[((size_t) m * nkv + kh) * hd + d] * vf));
            }
        }
    }
    std::printf("  %-36s kv_f16 max_k=%.3e max_v=%.3e\n", tag, max_k, max_v);
    check(max_k < 5e-2 && max_v < 5e-2, tag);
    for (const void* p : {(const void*) dq, (const void*) dqs, (const void*) dr, (const void*) drs,
                          (const void*) dki, (const void*) dvi, (const void*) dsl, (const void*) dpos,
                          (const void*) dkc, (const void*) dvc})
        strata::gpu::free(p);
}

void test_b12_b14(const char* tag, int M, int n_exp, int k_used, float beta, float lbeta) {
    std::mt19937 rng(606 + n_exp);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> g(256), u(256), ref_s(256);
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = nd(rng); u[i] = nd(rng);
        const double sig = 1.0 / (1.0 + std::exp(-(double) g[i]));
        const double ga = (double) beta * std::tanh(std::clamp((double) g[i] / beta, -15.0, 15.0)) * sig;
        const double ua = (double) lbeta * std::tanh(std::clamp((double) u[i] / lbeta, -15.0, 15.0));
        ref_s[i] = (float) (ga * ua);
    }
    float *dg = upload(g), *du = upload(u), *ds = nullptr;
    strata::gpu::alloc_device(&ds, g.size() * sizeof(float));
    K::situ_f32(dg, du, ds, (int64_t) g.size(), beta, lbeta, nullptr);
    check_vec(tag, download(ds, g.size()), ref_s, 1e-4);

    // Softcap
    std::vector<float> lg(512), ref_sc(512);
    const float cap = 30.0f;
    for (size_t i = 0; i < lg.size(); ++i) {
        lg[i] = nd(rng) * 15.0f;
        ref_sc[i] = (float) (cap * std::tanh(std::clamp((double) lg[i] / cap, -15.0, 15.0)));
    }
    float* dlg = upload(lg);
    K::logit_softcap(dlg, (int64_t) lg.size(), cap, nullptr);
    check_vec(tag, download(dlg, lg.size()), ref_sc, 1e-4);

    // Router sigmoid + bias top-k
    std::vector<float> rl((size_t) M * n_exp), rb((size_t) n_exp);
    for (float& v : rl) v = nd(rng);
    for (float& v : rb) v = nd(rng) * 0.2f;
    const float rscale = 2.5f;
    std::vector<int32_t> ref_idx((size_t) M * k_used);
    std::vector<float> ref_w((size_t) M * k_used);
    for (int m = 0; m < M; ++m) {
        std::vector<double> p((size_t) n_exp), s((size_t) n_exp);
        for (int e = 0; e < n_exp; ++e) {
            p[(size_t) e] = 1.0 / (1.0 + std::exp(-(double) rl[(size_t) m * n_exp + e]));
            s[(size_t) e] = p[(size_t) e] + rb[(size_t) e];
        }
        double sum = 0.0;
        for (int k = 0; k < k_used; ++k) {
            int bi = 0;
            for (int e = 1; e < n_exp; ++e) if (s[(size_t) e] > s[(size_t) bi]) bi = e;
            ref_idx[(size_t) m * k_used + k] = bi;
            ref_w[(size_t) m * k_used + k] = (float) p[(size_t) bi];
            sum += p[(size_t) bi];
            s[(size_t) bi] = -1e30;
        }
        for (int k = 0; k < k_used; ++k) ref_w[(size_t) m * k_used + k] = (float) (ref_w[(size_t) m * k_used + k] * rscale / (sum + 1e-20));
    }
    float *drl = upload(rl), *drb = upload(rb), *dtw = nullptr;
    int32_t* dti = nullptr;
    strata::gpu::alloc_device(&dti, ref_idx.size() * sizeof(int32_t));
    strata::gpu::alloc_device(&dtw, ref_w.size() * sizeof(float));
    K::router_sigmoid_bias_topk(drl, drb, dti, dtw, M, n_exp, k_used, rscale, nullptr);
    const std::vector<int32_t> got_idx = download(dti, ref_idx.size());
    check(got_idx == ref_idx, "router_sigmoid_bias_topk exact indices");
    check_vec(tag, download(dtw, ref_w.size()), ref_w, 1e-4);
    for (const void* p : {(const void*) dg, (const void*) du, (const void*) ds, (const void*) dlg,
                          (const void*) drl, (const void*) drb, (const void*) dti, (const void*) dtw})
        strata::gpu::free(p);
}

void test_u4_qsa(const char* tag, int h_idx, int d_idx) {
    std::mt19937 rng(707 + h_idx * 17 + d_idx);  // NOLINT(bugprone-random-generator-seed): reproducible test
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int n_embd = 64, n_full = 2, fidx = 1, idx_block = 4, n_slots = 2, max_blocks = 12, M = 2;
    const int sink_b = 1, local_b = 2;

    // 1. Pre-proj pool + tail scatter
    std::vector<float> in_k((size_t) 6 * n_embd), tail((size_t) n_slots * n_full * idx_block * n_embd);
    for (float& v : in_k) v = nd(rng);
    for (float& v : tail) v = nd(rng);
    // Block 0 from batch rows 0,1,2,3; Block 1 from tail[slot=1, q=0,1] + batch rows 4,5
    const std::vector<int32_t> new_src = {0, 1, 2, 3, -1 - (1 * idx_block + 0), -1 - (1 * idx_block + 1), 4, 5};
    float *dink = upload(in_k), *dtail = upload(tail);
    int32_t* dsrc = upload(new_src);
    uint16_t* dkm = nullptr;
    strata::gpu::alloc_device(&dkm, (size_t) 2 * n_embd * sizeof(uint16_t));
    K::qsa_pool_preproj_f16(dink, dtail, dsrc, dkm, 2, n_embd, n_full, fidx, idx_block, nullptr);
    const std::vector<uint16_t> hkm = download(dkm, (size_t) 2 * n_embd);
    double pool_err = 0.0;
    for (int d = 0; d < n_embd; ++d) {
        const auto du = (size_t) d;
        const auto ne = (size_t) n_embd;
        const double ref0 = 0.25 * (in_k[du] + in_k[ne + du] + in_k[2 * ne + du] + in_k[3 * ne + du]);
        const size_t tb = ((size_t) 1 * (size_t) n_full + (size_t) fidx) * (size_t) idx_block * ne;
        const double ref1 = 0.25 * (tail[tb + du] + tail[tb + ne + du] + in_k[4 * ne + du] + in_k[5 * ne + du]);
        pool_err = std::max(pool_err, std::fabs((double) K::f32_from_f16(hkm[du]) - ref0));
        pool_err = std::max(pool_err, std::fabs((double) K::f32_from_f16(hkm[ne + du]) - ref1));
    }
    check(pool_err < 1e-2, "U4 qsa_pool_preproj_f16");

    // 2. RMSNorm scatter & heads inplace + weighted block scores
    std::vector<float> kcomp((size_t) n_slots * n_full * max_blocks * d_idx), qidx((size_t) M * h_idx * d_idx);
    std::vector<float> wh((size_t) h_idx), qn((size_t) d_idx, 1.0f), kn((size_t) d_idx, 1.0f);
    for (float& v : kcomp) v = nd(rng);
    for (float& v : qidx) v = nd(rng);
    for (float& v : wh) v = std::fabs(nd(rng)) + 0.1f;

    std::vector<int32_t> steps((size_t) M * K::kStepCount, 0), qslot = {0, 1};
    std::vector<uint8_t> use = {1, 1};
    K::QsaShapes qsh;
    qsh.idx_n_head = h_idx; qsh.idx_dim = d_idx; qsh.idx_block = idx_block; qsh.idx_top_k = 16; qsh.page_size = 1;
    K::qsa_step_fill(steps.data(), 38, qsh);                 // n_kv=39, n_bid=9
    K::qsa_step_fill(steps.data() + K::kStepCount, 43, qsh); // n_kv=44, n_bid=11

    std::vector<float> ref_sc((size_t) M * max_blocks, -1.0f);
    const double scale = 1.0 / std::sqrt((double) d_idx);
    for (int m = 0; m < M; ++m) {
        const int n_bid = steps[(size_t) m * K::kStepCount + K::kStepNKv] / idx_block;
        for (int b = 0; b < max_blocks; ++b) {
            if (b >= n_bid) { ref_sc[(size_t) m * max_blocks + b] = -1.0f; continue; }
            if (b < sink_b || b >= n_bid - local_b) { ref_sc[(size_t) m * max_blocks + b] = 1e6f; continue; }
            double sc = 0.0;
            const float* kp = kcomp.data() + (((size_t) qslot[(size_t) m] * n_full + fidx) * max_blocks + b) * d_idx;
            for (int h = 0; h < h_idx; ++h) {
                const float* qp = qidx.data() + ((size_t) m * h_idx + h) * d_idx;
                double d = 0.0;
                for (int t = 0; t < d_idx; ++t) d += (double) qp[t] * kp[t];
                sc += (double) wh[(size_t) h] * std::max(d * scale, 0.0);
            }
            ref_sc[(size_t) m * max_blocks + b] = (float) sc;
        }
    }
    float *dkc = upload(kcomp), *dq = upload(qidx), *dwh = upload(wh), *dsc = nullptr;
    int32_t *dst = upload(steps), *dqsl = upload(qslot), *dids = nullptr;
    uint8_t* duse = upload(use);
    strata::gpu::alloc_device(&dsc, ref_sc.size() * sizeof(float));
    const int cap = (int) qsh.idx_top_k + idx_block;
    strata::gpu::alloc_device(&dids, (size_t) M * cap * sizeof(int32_t));
    K::qsa_weighted_block_scores(dkc, dq, dwh, dst, dqsl, duse, M, n_full, fidx, max_blocks, h_idx, d_idx, idx_block,
                                 sink_b, local_b, dsc, nullptr);
    check_vec(tag, download(dsc, ref_sc.size()), ref_sc, 1e-4);

    // Feed directly into shared qsa_block_topk_with_current using a non-null stream
    void* st = strata::core::Runtime::get().create_stream();
    K::qsa_block_topk_with_current(dsc, dst, M, max_blocks, cap, qsh, dids, st);
    strata::gpu::stream_sync(st);
    const std::vector<int32_t> hsteps = download(dst, steps.size());
    const std::vector<int32_t> hids = download(dids, (size_t) M * cap);
    // Query 0: n_kv=39, budget=16 + tail 3 = 19 cells, sink block 0 (0..3) and local blocks 7,8 (28..35) + tail 36..38 must be present
    check(hsteps[K::kStepWidth] == 19, "U4 topk_with_current width for n_kv=39");
    check(hids[0] == 0 && hids[18] == 38, "U4 topk_with_current keeps sink=0 and current tail=38");
    for (const void* p : {(const void*) dink, (const void*) dtail, (const void*) dsrc, (const void*) dkm,
                          (const void*) dkc, (const void*) dq, (const void*) dwh, (const void*) dsc,
                          (const void*) dst, (const void*) dqsl, (const void*) dids, (const void*) duse})
        strata::gpu::free(p);
}

}  // namespace

int main() {
    // Inkling-like geometry
    test_b1("B1 embed_norm 2304", 4, 2304);
    test_b3("B3 attn_res 2304 (4 blk, 3 q)", 4, 2304, 4, 3);
    test_b4("B4 loop_ctrl 2304 rank=64", 4, 2304, 64);
    test_b6("B6 shortconv4 C=1024 dyn 8x128", 1024, 8, 128);
    test_b6("B6 shortconv4 C=2304 static", 2304, 0, 0);
    test_b7("B7 qr/kv 24:8 HD=128 drel=16", 4, 24, 8, 128, 16);
    test_b12_b14("B12/14 situ+cap+router 128/8", 4, 128, 8, 4.0f, 25.0f);
    test_u4_qsa("U4 QSA weighted HI=4 DI=128", 4, 128);

    // Non-Inkling geometry (proves zero baked constants)
    test_b1("B1 embed_norm 512", 4, 512);
    test_b3("B3 attn_res 512 (2 blk, 4 q)", 4, 512, 2, 4);
    test_b4("B4 loop_ctrl 512 rank=32", 4, 512, 32);
    test_b6("B6 shortconv4 C=256 dyn 4x64", 256, 4, 64);
    test_b7("B7 qr/kv 16:4 HD=64 drel=8", 4, 16, 4, 64, 8);
    test_b12_b14("B12/14 situ+cap+router 32/4", 4, 32, 4, 2.0f, 10.0f);
    test_u4_qsa("U4 QSA weighted HI=8 DI=64", 8, 64);

    std::printf("stage3_3c_kernels_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
