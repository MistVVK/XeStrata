// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/image/p_h3_image_train_block.cpp - see include/strata/image/p_h3_image_train.hpp.
#include "strata/image/p_h3_image_train.hpp"

#include "dit_rows.hpp"

#include "strata/core/gpu.hpp"
#include "strata/image/qi_kernels.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace strata::image {

namespace p_h3_image_train_block_detail {

constexpr int64_t kBand = 1024;   // QKV and MLP band rows (matches inference kBand = 1024)

// Modality-tagged RMSNorm + AdaLN modulation on FP32 x [R][C]:
// y[t][c] = x[t][c] * inv[t] * (w ? w[c] : 1) * (mod ? (1 + scale[mod_idx[t]][c]) : 1) + (mod ? shift[mod_idx[t]][c] : 0)
struct RmsModF32 {
    const float* x;
    const float* w;
    const float* mod;
    const int32_t* mod_idx;
    int64_t C;
    int64_t shift_slot;
    float eps;
    template <class R> dit_rows::Stats stats(int64_t t, int64_t lane, int64_t step, R reduce) const {
        const float* r = x + t * C;
        return kernels::row_stats::calculate<kernels::row_stats::Kind::rms>(
            lane, step, C, eps, [=](int64_t c) { return r[c]; }, reduce);
    }
    float value(int64_t t, int64_t c, const dit_rows::Stats& st) const {
        const float wn = w != nullptr ? w[c] : 1.f;
        const float base = x[t * C + c] * st.inv * wn;
        if (mod == nullptr) return base;
        const int64_t mr = (int64_t) mod_idx[t];
        const float sh = mod[(mr * 6 + shift_slot) * C + c];
        const float sc = mod[(mr * 6 + shift_slot + 1) * C + c];
        return base * (1.f + sc) + sh;
    }
};

// Modality-tagged RMSNorm backward: dx[t][c] from x[t][c], inv[t], w[c], mod[mod_idx[t]][scale_slot][c], dy[t][c]
void rms_mod_bwd(const float* x, const float* inv, const float* w, const float* mod, const int32_t* mod_idx,
                 int64_t scale_slot, const float* dy, int64_t rows, int64_t cols, float* dx, void* s) {
    constexpr int64_t kWG = 256;
    const float inv_c = 1.f / (float) cols;
    dit_rows::q_of(s).parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) rows * kWG), sycl::range<1>(kWG)), [=](sycl::nd_item<1> it) {
            const int64_t t = (int64_t) it.get_group_linear_id();
            const float iv = inv[t];
            const float* sc = mod != nullptr ? mod + ((int64_t) mod_idx[t] * 6 + scale_slot) * cols : nullptr;
            float s1 = 0.f;
            for (int64_t c = (int64_t) it.get_local_linear_id(); c < cols; c += kWG) {
                const float wn = w != nullptr ? w[c] : 1.f;
                const float g = sc != nullptr ? 1.f + sc[c] : 1.f;
                s1 += dy[t * cols + c] * wn * g * x[t * cols + c] * iv;
            }
            s1 = sycl::reduce_over_group(it.get_group(), s1, sycl::plus<float>());
            for (int64_t c = (int64_t) it.get_local_linear_id(); c < cols; c += kWG) {
                const float wn = w != nullptr ? w[c] : 1.f;
                const float g = sc != nullptr ? 1.f + sc[c] : 1.f;
                const float m = dy[t * cols + c] * wn * g;
                dx[t * cols + c] = iv * (m - x[t * cols + c] * iv * s1 * inv_c);
            }
        });
}

// Modality-tagged gated residual add: out[t][c] = x[t][c] + (mod ? mod[mod_idx[t]][gate_slot][c] : 1) * y[t][c]
void gate_add_mod_to(float* out, const float* x, const float* y, const float* mod, const int32_t* mod_idx,
                     int64_t gate_slot, int64_t rows, int64_t cols, void* s) {
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) (rows * cols)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t t = i / cols, c = i - t * cols;
        const float g = mod != nullptr ? mod[((int64_t) mod_idx[t] * 6 + gate_slot) * cols + c] : 1.f;
        out[i] = x[i] + g * y[i];
    });
}

// Modality-tagged gate multiply for backward: dst[t][c] = src[t][c] * (mod ? mod[mod_idx[t]][gate_slot][c] : 1)
void mul_gate_mod(const float* src, const float* mod, const int32_t* mod_idx, int64_t gate_slot, int64_t rows,
                  int64_t cols, float* dst, void* s) {
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) (rows * cols)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t t = i / cols, c = i - t * cols;
        const float g = mod != nullptr ? mod[((int64_t) mod_idx[t] * 6 + gate_slot) * cols + c] : 1.f;
        dst[i] = src[i] * g;
    });
}

// Split banded QKV [n][3*D] into q, k, v [n][D] at offset r0
void split3_band(const float* qkv, int64_t n, int64_t D, float* q, float* k, float* v, void* s) {
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) (n * D)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t t = i / D, d = i - t * D;
        q[i] = qkv[t * 3 * D + d];
        k[i] = qkv[(t * 3 + 1) * D + d];
        v[i] = qkv[(t * 3 + 2) * D + d];
    });
}

// Join [n][D] q, k, v into banded dQKV [n][3*D]
void join3_band(const float* q, const float* k, const float* v, int64_t n, int64_t D, float* qkv, void* s) {
    dit_rows::q_of(s).parallel_for(sycl::range<1>((size_t) (n * D)), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        const int64_t t = i / D, d = i - t * D;
        qkv[t * 3 * D + d] = q[i];
        qkv[(t * 3 + 1) * D + d] = k[i];
        qkv[(t * 3 + 2) * D + d] = v[i];
    });
}

// SwiGLU forward into row-scaled FP16 act16 [n][F] + act_s [n]: yug is [n][2*F] = [gate | up]
struct SwiGluRow {
    const float* yug;
    int64_t F;
    float value(int64_t t, int64_t c) const {
        const float g = yug[t * 2 * F + c];
        const float u = yug[t * 2 * F + F + c];
        return (g / (1.f + sycl::exp(-g))) * u;
    }
    dit_rows::Stats stats(int64_t, int64_t, int64_t, auto) const { return {}; }
    float value(int64_t t, int64_t c, const dit_rows::Stats&) const { return value(t, c); }
};

struct Tape {
    uint16_t *ln1_16, *ln1_t, *ln2_16, *ln2_t, *act16, *act_t, *jq, *jk, *jv, *jo;
    float *ln1_s, *ln2_s, *inv1, *inv2, *yq, *yk, *h1, *yug, *act_s, *jof, *vs, *lse;
    train::AdKeep keep[kPH3Products];
};

bool needs_xt(const PH3ImageBlockRun& run, prefill::Gemm& gemm) {
    for (int i = 0; i < kPH3Products; ++i)
        if (train::ad_needs_xt(run.p[i], run.ad[i], gemm)) return true;
    return false;
}

template <class Take> Tape take_tape(Take& t, const PH3ImageBlockRun& run, bool xt) {
    const int64_t C = run.C, D = run.D, F = run.F, R = run.rows, Rp = qi_attn_rows(R);
    Tape p{};
    p.ln1_16 = t.ru(R * C);
    p.ln1_t = xt ? t.ru(R * C) : nullptr;
    p.ln2_16 = t.ru(R * C);
    p.ln2_t = xt ? t.ru(R * C) : nullptr;
    p.ln1_s = t.rf(R);
    p.ln2_s = t.rf(R);
    p.inv1 = t.rf(R);
    p.inv2 = t.rf(R);
    p.yq = t.rf(R * D);
    p.yk = t.rf(R * D);
    p.h1 = t.rf(R * C);
    p.yug = run.recompute_mlp ? nullptr : t.rf(R * 2 * F);
    p.act16 = t.ru(R * F);
    p.act_t = xt ? t.ru(R * F) : nullptr;
    p.act_s = t.rf(R);
    p.jq = t.u(Rp * D);
    p.jk = t.u(Rp * D);
    p.jv = t.u(Rp * D);
    p.jo = t.ru(R * D);
    p.jof = t.rf(R * D);
    p.vs = t.rf(R + 1);
    p.lse = t.rf(R * run.heads);
    for (int i = 0; i < kPH3Products; ++i)
        if (run.ad[i] != nullptr) {
            const int64_t rk = run.ad[i]->rank;
            p.keep[i] = train::AdKeep{t.ru(R * rk), t.rf(R), t.ru(R * rk)};
        }
    return p;
}

train::StageTimes& times() {
    static train::StageTimes t("p_h3_image_block");
    return t;
}

}  // namespace p_h3_image_train_block_detail

using namespace p_h3_image_train_block_detail;

void p_h3_image_block_profile_report() { times().report(); }

size_t p_h3_image_block_tape_bytes(const PH3ImageBlockRun& run, prefill::Gemm& gemm) {
    train::Sizer z;
    take_tape(z, run, needs_xt(run, gemm));
    return z.bytes;
}

void p_h3_image_block(const PH3ImageBlockRun& run, prefill::Gemm& gemm, void* stream, train::Arena* arena) {
    const int64_t C = run.C, D = run.D, F = run.F, heads = run.heads, hd = run.hd, R = run.rows;
    if (heads * hd != D) throw std::invalid_argument("p_h3_image_block: heads * head_dim must equal D");

    train::Pool pool(stream, arena);
    const bool replay = run.tape != nullptr && run.tape_replay;
    if (replay && run.dout == nullptr)
        throw std::invalid_argument("p_h3_image_block: a kept tape is read by the backward");
    std::optional<train::Pool> tpool;
    if (run.tape != nullptr) tpool.emplace(stream, run.tape, replay);

    const bool xt = needs_xt(run, gemm);
    const Tape tp = run.tape != nullptr ? take_tape(*tpool, run, xt) : take_tape(pool, run, xt);
    uint16_t *ln1_16 = tp.ln1_16, *ln1_t = tp.ln1_t, *ln2_16 = tp.ln2_16, *ln2_t = tp.ln2_t, *act16 = tp.act16,
             *act_t = tp.act_t, *jq = tp.jq, *jk = tp.jk, *jv = tp.jv, *jo = tp.jo;
    float *ln1_s = tp.ln1_s, *ln2_s = tp.ln2_s, *inv1 = tp.inv1, *inv2 = tp.inv2, *yq = tp.yq, *yk = tp.yk,
          *h1 = tp.h1, *yug_full = tp.yug, *act_s = tp.act_s, *jof = tp.jof, *vs = tp.vs, *lse = tp.lse;
    const train::AdKeep* keep = tp.keep;

    const int64_t Bq = xt ? R : std::min(R, kBand);
    const int64_t Bm = xt ? R : std::min(R, kBand);
    auto rows_of_product = [&](int i) {
        if (i == kPH3Qkv) return Bq;
        if (i == kPH3Fc1 || i == kPH3Fc2) return Bm;
        return R;
    };

    float* mean = pool.rf(R);
    float* yqkv_band = pool.rf(Bq * 3 * D);
    float* yv = pool.rf(R * D);
    float* yo = pool.rf(R * C);
    float* ym2 = pool.rf(R * C);
    float* yug_band = run.recompute_mlp ? pool.rf(Bm * 2 * F) : nullptr;
    uint32_t* vamax = reinterpret_cast<uint32_t*>(pool.f(1));
    float* hsv = pool.rf(heads);

    const train::Product* prods[kPH3Products];
    for (int i = 0; i < kPH3Products; ++i) prods[i] = &run.p[i];
    train::AdScratch adsc =
        train::take_ad_scratch(pool, train::ad_sizes(prods, run.ad, kPH3Products, rows_of_product));

    const bool has_quant = (run.p[0].w8 != nullptr || run.p[0].w4_codes != nullptr);
    int8_t* x8 = nullptr;
    float* sx = nullptr;
    uint16_t *x16f = nullptr, *w16f = nullptr;
    const int64_t mx_in = std::max({Bq * C, R * D, Bm * F});
    if (has_quant) {
        x8 = reinterpret_cast<int8_t*>(pool.ru((mx_in + 1) / 2));
        sx = pool.rf(R);
        if (!train::w8_int8(stream)) {
            int64_t max_nk = 0;
            for (int i = 0; i < kPH3Products; ++i) max_nk = std::max(max_nk, run.p[i].N * run.p[i].K);
            x16f = pool.ru(mx_in);
            w16f = pool.ru(max_nk);
        }
    }

    auto base = [&](int i, const uint16_t* x16, float* y, int64_t n) {
        const train::Product& P = run.p[i];
        if (P.w8 != nullptr || P.w4_codes != nullptr)
            train::w8_product(x16, n, P, y, x8, sx, x16f, w16f, gemm, stream);
        else
            gemm.f16(x16, P.w, y, n, P.N, P.K);
    };

    auto keep_at = [&](int i, int64_t r0) {
        train::AdKeep k = keep[i];
        if (run.ad[i] != nullptr && r0 > 0) {
            const int64_t rk = run.ad[i]->rank;
            k.h16 += r0 * rk;
            k.hr += r0;
            if (k.h16t != nullptr) k.h16t += r0 * rk;
        }
        return k;
    };

    // ---- forward
    train::StageTimes& tm = times();
    tm.begin(stream);
    if (!replay) {
        dit_rows::rows16(RmsModF32{run.x, run.n1, run.mod, run.mod_idx, C, 0, run.eps}, R, C, ln1_16, ln1_s, stream,
                         mean, inv1);
        if (xt) train::transpose_f16(ln1_16, R, C, ln1_t, stream);
        for (int64_t r0 = 0; r0 < R; r0 += Bq) {
            const int64_t n = std::min(Bq, R - r0);
            base(kPH3Qkv, ln1_16 + r0 * C, yqkv_band, n);
            train::ad_product_fwd(run.ad[kPH3Qkv], ln1_16 + r0 * C, ln1_s + r0, yqkv_band, nullptr, n, 3 * D, C,
                                  keep_at(kPH3Qkv, r0), adsc, gemm, stream, run.p[kPH3Qkv].assist);
            split3_band(yqkv_band, n, D, yq + r0 * D, yk + r0 * D, yv + r0 * D, stream);
        }
        tm.mark("fwd norm + qkv", stream);

        train::v_scale(yv, R * D, nullptr, 0, vamax, vs, R, stream);
        dit_rows::q_of(stream).parallel_for(sycl::range<1>((size_t) heads), [=](sycl::id<1> id) { hsv[id[0]] = vs[0]; });
        dit_rows::qk_rope16(rows_of(yq, D), rows_of(yk, D), rows_of(yv, D), run.nq, run.nk,
                            run.n_rot > 0 ? run.cos : nullptr, run.n_rot > 0 ? run.sin : nullptr, hsv, R, heads, hd,
                            /*neox=*/true, jq, jk, jv, stream, run.eps, run.n_rot);
        tm.mark("fwd rope", stream);

        qi_attention_train(jq, jk, jv, R, heads, hd, jof, lse, stream);
        tm.mark("fwd attention", stream);

        train::f16_copy(jof, R * D, jo, stream);
        base(kPH3O, jo, yo, R);
        train::ad_product_fwd(run.ad[kPH3O], jo, vs + 1, yo, nullptr, R, C, D, keep[kPH3O], adsc, gemm, stream,
                              run.p[kPH3O].assist);
        gate_add_mod_to(h1, run.x, yo, run.mod, run.mod_idx, 2, R, C, stream);
        tm.mark("fwd o", stream);

        dit_rows::rows16(RmsModF32{h1, run.n2, run.mod, run.mod_idx, C, 3, run.eps}, R, C, ln2_16, ln2_s, stream, mean,
                         inv2);
        if (xt) train::transpose_f16(ln2_16, R, C, ln2_t, stream);
        for (int64_t r0 = 0; r0 < R; r0 += Bm) {
            const int64_t n = std::min(Bm, R - r0);
            float* dst_yug = run.recompute_mlp ? yug_band : (yug_full + r0 * 2 * F);
            base(kPH3Fc1, ln2_16 + r0 * C, dst_yug, n);
            train::ad_product_fwd(run.ad[kPH3Fc1], ln2_16 + r0 * C, ln2_s + r0, dst_yug, nullptr, n, 2 * F, C,
                                  keep_at(kPH3Fc1, r0), adsc, gemm, stream, run.p[kPH3Fc1].assist);
            dit_rows::rows16(SwiGluRow{dst_yug, F}, n, F, act16 + r0 * F, act_s + r0, stream);
        }
        if (xt) train::transpose_f16(act16, R, F, act_t, stream);
        tm.mark("fwd norm + fc1 + swiglu", stream);

        for (int64_t r0 = 0; r0 < R; r0 += Bm) {
            const int64_t n = std::min(Bm, R - r0);
            base(kPH3Fc2, act16 + r0 * F, ym2 + r0 * C, n);
            train::ad_product_fwd(run.ad[kPH3Fc2], act16 + r0 * F, act_s + r0, ym2 + r0 * C, nullptr, n, C, F,
                                  keep_at(kPH3Fc2, r0), adsc, gemm, stream, run.p[kPH3Fc2].assist);
        }
        gate_add_mod_to(run.out, h1, ym2, run.mod, run.mod_idx, 5, R, C, stream);
        tm.mark("fwd fc2", stream);
    }
    if (run.dout == nullptr) return;

    // ---- backward
    float* dh1 = pool.rf(R * C);
    float* dym2 = pool.rf(R * C);
    float* dact = pool.rf(Bm * F);
    float* dug = pool.rf(Bm * 2 * F);
    float* dln = pool.rf(R * C);
    float* dtmp = pool.rf(R * C);
    float* dyo = pool.rf(R * C);
    float* dattn = pool.rf(R * D);
    float* jdq = pool.rf(R * D);
    float* jdk = pool.f(R * D);
    float* jdv = pool.f(R * D);
    float* jdo = pool.rf(R * D);
    float* dyq = pool.rf(R * D);
    float* dyk = pool.rf(R * D);
    float* dqkv_band = pool.rf(Bq * 3 * D);
    uint16_t* attn_t = xt ? pool.ru(R * D) : nullptr;

    const int64_t mx_TNb = std::max({Bq * 3 * D, R * C, Bm * 2 * F});
    const int64_t mx_TK = std::max({Bq * C, R * D, Bm * F});
    uint16_t* t16 = pool.ru(mx_TNb);
    uint16_t* t16t = xt ? pool.ru(mx_TNb) : nullptr;
    float* trs = pool.rf(R);
    float* sums = pool.rf(mx_TK);

    auto bwd = [&](int i, const uint16_t* x16, const float* rsx, const uint16_t* xti, float* dy, float* dxv,
                   int64_t n = -1, int64_t r0 = 0) {
        train::ad_product_bwd(run.p[i], run.ad[i], x16, rsx, xti, dy, dxv, false, keep_at(i, r0), adsc, t16, trs,
                              t16t, sums, n < 0 ? R : n, gemm, stream);
    };

    // MLP gated residual backward
    train::copy_rows(run.dout, R * C, dh1, stream);
    mul_gate_mod(run.dout, run.mod, run.mod_idx, 5, R, C, dym2, stream);
    for (int64_t r0 = 0; r0 < R; r0 += Bm) {
        const int64_t n = std::min(Bm, R - r0);
        bwd(kPH3Fc2, act16 + r0 * F, act_s + r0, act_t, dym2 + r0 * C, dact, n, r0);
        const float* yug_cur = yug_full != nullptr ? (yug_full + r0 * 2 * F) : yug_band;
        if (run.recompute_mlp) {
            base(kPH3Fc1, ln2_16 + r0 * C, yug_band, n);
            train::ad_product_fwd(run.ad[kPH3Fc1], ln2_16 + r0 * C, ln2_s + r0, yug_band, nullptr, n, 2 * F, C,
                                  keep_at(kPH3Fc1, r0), adsc, gemm, stream, run.p[kPH3Fc1].assist);
        }
        dit_rows::swiglu_bwd(yug_cur, dact, n, F, dug, stream);
        bwd(kPH3Fc1, ln2_16 + r0 * C, ln2_s + r0, ln2_t, dug, dln + r0 * C, n, r0);
    }
    tm.mark("bwd mlp", stream);

    rms_mod_bwd(h1, inv2, run.n2, run.mod, run.mod_idx, 4, dln, R, C, dtmp, stream);
    train::add_into(dh1, dtmp, R * C, stream);
    tm.mark("bwd norm2", stream);

    // Attention gated residual backward
    mul_gate_mod(dh1, run.mod, run.mod_idx, 2, R, C, dyo, stream);
    if (run.dx != nullptr) train::add_into(run.dx, dh1, R * C, stream);
    if (xt) train::transpose_f16(jo, R, D, attn_t, stream);
    bwd(kPH3O, jo, vs + 1, attn_t, dyo, dattn);
    tm.mark("bwd o", stream);

    train::copy_rows(dattn, R * D, jdo, stream);
    train::scale_by(jdo, R * D, vs, false, stream);
    qi_attention_bwd(jq, jk, jv, jof, lse, jdo, R, heads, hd, jdq, jdk, jdv, true, gemm, stream);
    train::scale_by(jdv, R * D, vs, true, stream);
    tm.mark("bwd attention", stream);

    dit_rows::qk_rope_bwd(yq, yk, run.nq, run.nk, run.n_rot > 0 ? run.cos : nullptr,
                          run.n_rot > 0 ? run.sin : nullptr, run.n_rot > 0, jdq, jdk, R, heads, hd, dyq, dyk, nullptr,
                          nullptr, stream, /*neox=*/true, run.eps, run.n_rot);
    tm.mark("bwd rope", stream);

    for (int64_t r0 = 0; r0 < R; r0 += Bq) {
        const int64_t n = std::min(Bq, R - r0);
        join3_band(dyq + r0 * D, dyk + r0 * D, jdv + r0 * D, n, D, dqkv_band, stream);
        bwd(kPH3Qkv, ln1_16 + r0 * C, ln1_s + r0, ln1_t, dqkv_band, dln + r0 * C, n, r0);
    }
    tm.mark("bwd qkv", stream);

    rms_mod_bwd(run.x, inv1, run.n1, run.mod, run.mod_idx, 1, dln, R, C, dtmp, stream);
    if (run.dx != nullptr) train::add_into(run.dx, dtmp, R * C, stream);
    tm.mark("bwd norm1", stream);
}

}  // namespace strata::image
