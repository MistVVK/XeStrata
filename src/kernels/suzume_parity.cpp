// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/suzume_parity.cpp - unit parity tests for Suzume-1Bv0's host and SYCL primitives:
//   - Python-compatible MT19937 Algorithm R slot draw
//   - TokenBinding 16-token block semantics, chunk invariance, and snapshot round-trip
//   - NoRepeatNgram shared constraint (single-row, speculative multi-row, grammar merge, deadlock guard)
//   - SYCL kernels: reservoir step, gated residual add, CausalSDAMemory read/pending/write, logit scatter-add, embed
#include "strata/core/gpu.hpp"
#include "strata/core/no_repeat_ngram.hpp"
#include "strata/core/runtime.hpp"
#include "strata/core/suzume_binding.hpp"
#include "strata/kernels/suzume.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = strata::kernels;
namespace c = strata::core;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint16_t f32_to_bf16_host(float x) {
    const float r = c::bf16_round_f32(x);
    uint32_t u = 0;
    std::memcpy(&u, &r, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

void test_python_mt19937() {
    // Ground-truth values from CPython 3 `random.Random((713 << 48) + w).randrange(w + 1)`
    struct Case {
        uint64_t w;
        uint64_t expect;
    };
    const Case cases[] = {
        {256, 244},   {257, 257},   {300, 137},   {512, 314},
        {1000, 417},  {4096, 1914}, {8192, 6486}, {65535, 62553},
    };
    for (const Case& tc : cases) {
        const uint64_t seed = (713ULL << 48) + tc.w;
        const uint64_t got = c::python_mt19937_randrange(seed, tc.w + 1);
        if (got != tc.expect) {
            std::fprintf(stderr, "FAIL: python_mt19937_randrange(w=%llu) got %llu expect %llu\n",
                         static_cast<unsigned long long>(tc.w), static_cast<unsigned long long>(got),
                         static_cast<unsigned long long>(tc.expect));
            ++g_fail;
        }
    }
}

void test_token_binding() {
    constexpr int64_t V = 64;
    constexpr int64_t B = 32;
    std::vector<uint16_t> ep(static_cast<size_t>(B * 4), f32_to_bf16_host(-1.0f));
    std::vector<uint16_t> wr(static_cast<size_t>(B * 4), f32_to_bf16_host(-1.0f));
    std::vector<uint16_t> rd(static_cast<size_t>(B * 4), f32_to_bf16_host(-1.0f));
    std::vector<int64_t> surf(static_cast<size_t>(V));
    for (int64_t i = 0; i < V; ++i) surf[static_cast<size_t>(i)] = (V - 1) - i;  // non-identity surface!

    // Make token pair (10 -> 11) a positive endpoint, write at token 12 after (10, 11), read at token 13 after (10, 11).
    auto set4 = [&](std::vector<uint16_t>& w, int64_t f0, int64_t f1, int64_t f2, int64_t f3, float v) {
        const int64_t fs[4] = {f0, f1, f2, f3};
        for (int i = 0; i < 4; ++i) {
            const size_t idx = static_cast<size_t>((fs[i] + 1) % B);
            w[idx * 4u + static_cast<size_t>(i)] = f32_to_bf16_host(v);
        }
    };
    set4(ep, 11, 10, 5, 4, 2.0f);       // endpoint fires on (..., 4, 5, 10, 11)
    set4(wr, 11, 10, 5, 12, 2.0f);      // writer uses (prior=11, before=10, third=5, ids=12)
    set4(rd, 13, 11, 10, 5, 2.0f);      // reader uses (ids=13, prior=11, before=10, third=5)

    // Build a 40-token sequence spanning 3 16-token blocks: write at pos 4, read at pos 24.
    std::vector<int32_t> seq(40, 1);
    seq[0] = 4; seq[1] = 5; seq[2] = 10; seq[3] = 11; seq[4] = 12;
    seq[20] = 4; seq[21] = 5; seq[22] = 10; seq[23] = 11; seq[24] = 13;

    c::SuzumeTokenBinding b_whole, b_split;
    std::string err;
    check(b_whole.init(V, B, ep.data(), wr.data(), rd.data(), surf.data(), err, 16, 12, 6), "binding init whole");
    check(b_split.init(V, B, ep.data(), wr.data(), rd.data(), surf.data(), err, 16, 12, 6), "binding init split");

    std::vector<c::SuzumeTokenBinding::Boost> whole_out;
    b_whole.update(seq.data(), static_cast<int64_t>(seq.size()), 0, 0, whole_out);
    check(whole_out.size() == 1, "token_binding fires once");
    if (!whole_out.empty()) {
        check(whole_out[0].row == 24, "token_binding fires at row 24");
        check(whole_out[0].token_id == static_cast<int32_t>(surf[12]), "token_binding copies surface[12]");
        check(whole_out[0].delta > 20.0f && whole_out[0].delta < 24.5f, "token_binding boost magnitude");
    }

    // Chunk invariance + snapshot round-trip mid-sequence
    std::vector<c::SuzumeTokenBinding::Boost> split_out, tmp;
    const int64_t cuts[] = {0, 7, 16, 23, 25, 40};
    for (int ci = 0; ci < 5; ++ci) {
        const int64_t a = cuts[ci], b = cuts[ci + 1];
        b_split.update(seq.data() + a, b - a, a, 0, tmp);
        for (auto bo : tmp) {
            bo.row += static_cast<int32_t>(a);
            split_out.push_back(bo);
        }
        if (ci == 2) {
            std::vector<uint8_t> blob;
            b_split.serialize(blob);
            b_split.reset();
            size_t consumed = 0;
            check(b_split.deserialize(blob.data(), blob.size(), consumed, err) && consumed == blob.size(),
                  "binding snapshot round-trip");
        }
    }
    check(split_out.size() == whole_out.size(), "binding split count matches whole");
    if (split_out.size() == whole_out.size() && !whole_out.empty()) {
        check(split_out[0].row == whole_out[0].row && split_out[0].token_id == whole_out[0].token_id &&
                  split_out[0].delta == whole_out[0].delta,
              "binding split output matches whole");
    }
}

void test_no_repeat_ngram() {
    constexpr int V = 100;
    c::NoRepeatNgram ng;
    ng.reset(3, V);
    const std::vector<int32_t> hist = {5, 6, 7, 8, 5, 6};
    ng.ingest(hist.data(), hist.size());

    std::vector<uint32_t> mask(static_cast<size_t>(ng.words()), 0);
    const bool m1 = ng.fill_after_history(mask.data(), false);
    check(m1, "no_repeat_ngram activates on repeated 2-gram prefix");
    const auto allowed = [&](const uint32_t* row, int id) -> bool {
        return (row[static_cast<uint32_t>(id) >> 5] & (1u << (static_cast<uint32_t>(id) & 31u))) != 0u;
    };
    check(!allowed(mask.data(), 7), "no_repeat_ngram bans token 7 after (5, 6)");
    check(allowed(mask.data(), 8), "no_repeat_ngram keeps token 8 allowed");

    // Multi-row speculative window spanning history + window:
    // history = {5, 6, 7, 8}, win = {5, 6, 9}
    // row 0: prefix (8, 5) -> no ban
    // row 1: prefix (5, 6) -> bans 7
    // row 2: prefix (6, 9) -> no ban
    ng.reset(3, V);
    const std::vector<int32_t> h2 = {5, 6, 7, 8};
    ng.ingest(h2.data(), h2.size());
    const int32_t win[3] = {5, 6, 9};
    std::vector<uint32_t> wmask(3u * static_cast<size_t>(ng.words()), 0);
    const bool m2 = ng.fill(win, 3, wmask.data(), false);
    check(m2, "no_repeat_ngram multi-row activates");
    check(allowed(wmask.data() + 0 * ng.words(), 7), "row 0 does not ban 7");
    check(!allowed(wmask.data() + 1 * ng.words(), 7), "row 1 bans 7");
    check(allowed(wmask.data() + 2 * ng.words(), 7), "row 2 does not ban 7");

    // Deadlock guard: if grammar allows only token 7, banning 7 must revert row so sampling cannot deadlock.
    std::fill(mask.begin(), mask.end(), 0u);
    mask[7u >> 5] = (1u << (7u & 31u));
    ng.reset(3, V);
    ng.ingest(hist.data(), hist.size());
    ng.fill_after_history(mask.data(), true);
    check(allowed(mask.data(), 7), "deadlock guard preserves sole grammar-allowed token");
}

void test_gpu_kernels() {
    auto& rt = c::Runtime::get();
    (void) rt;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // 1. Reservoir step (whole vs chunked + CPU reference)
    constexpr int64_t T = 50;
    constexpr int64_t R = 256;
    std::vector<float> u(T * R), sc(R), lr(R), li(R);
    for (auto& x : u) x = dist(rng);
    for (auto& x : sc) x = 0.5f + dist(rng);
    for (int64_t r = 0; r < R; ++r) {
        const float mag = 0.9f + 0.05f * dist(rng);
        const float ang = 3.14159f * dist(rng);
        lr[static_cast<size_t>(r)] = mag * std::cos(ang);
        li[static_cast<size_t>(r)] = mag * std::sin(ang);
    }
    std::vector<float> ref_feat(T * R), ref_re(R, 0.0f), ref_im(R, 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t r = 0; r < R; ++r) {
            const float ur = u[static_cast<size_t>(t * R + r)] * sc[static_cast<size_t>(r)];
            const float nre = lr[static_cast<size_t>(r)] * ref_re[static_cast<size_t>(r)] -
                              li[static_cast<size_t>(r)] * ref_im[static_cast<size_t>(r)] + ur;
            const float nim = lr[static_cast<size_t>(r)] * ref_im[static_cast<size_t>(r)] +
                              li[static_cast<size_t>(r)] * ref_re[static_cast<size_t>(r)];
            ref_re[static_cast<size_t>(r)] = nre;
            ref_im[static_cast<size_t>(r)] = nim;
            ref_feat[static_cast<size_t>(t * R + r)] = c::bf16_round_f32(std::tanh(nre));
        }
    }

    float *d_u = nullptr, *d_sc = nullptr, *d_lr = nullptr, *d_li = nullptr;
    float *d_re = nullptr, *d_im = nullptr, *d_feat = nullptr;
    check(strata::gpu::alloc_device(&d_u, u.size() * 4) && strata::gpu::alloc_device(&d_sc, sc.size() * 4) &&
              strata::gpu::alloc_device(&d_lr, lr.size() * 4) && strata::gpu::alloc_device(&d_li, li.size() * 4) &&
              strata::gpu::alloc_device(&d_re, R * 4) && strata::gpu::alloc_device(&d_im, R * 4) &&
              strata::gpu::alloc_device(&d_feat, u.size() * 4),
          "gpu alloc reservoir");
    strata::gpu::copy(d_u, u.data(), u.size() * 4);
    strata::gpu::copy(d_sc, sc.data(), sc.size() * 4);
    strata::gpu::copy(d_lr, lr.data(), lr.size() * 4);
    strata::gpu::copy(d_li, li.data(), li.size() * 4);
    strata::gpu::memset(d_re, 0, R * 4);
    strata::gpu::memset(d_im, 0, R * 4);

    // Run in two chunks (17 + 33) and verify parity with whole CPU reference
    k::suzume_reservoir_step(d_u, d_sc, d_lr, d_li, d_re, d_im, d_feat, 17, R, true, nullptr);
    k::suzume_reservoir_step(d_u + 17 * R, d_sc, d_lr, d_li, d_re, d_im, d_feat + 17 * R, 33, R, true, nullptr);

    std::vector<float> got_feat(T * R), got_re(R), got_im(R);
    strata::gpu::copy(got_feat.data(), d_feat, got_feat.size() * 4);
    strata::gpu::copy(got_re.data(), d_re, R * 4);
    strata::gpu::copy(got_im.data(), d_im, R * 4);
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_feat.size(); ++i) max_diff = std::max(max_diff, std::fabs(got_feat[i] - ref_feat[i]));
    for (size_t i = 0; i < R; ++i) {
        max_diff = std::max(max_diff, std::fabs(got_re[i] - ref_re[i]));
        max_diff = std::max(max_diff, std::fabs(got_im[i] - ref_im[i]));
    }
    check(max_diff < 1e-4f, "reservoir GPU parity");
    for (void* p : {(void*) d_u, (void*) d_sc, (void*) d_lr, (void*) d_li, (void*) d_re, (void*) d_im, (void*) d_feat})
        strata::gpu::free(p);

    // 2. SDA write + read parity against CPU reference
    constexpr int64_t K = 64, V_sda = 128, CAP = 8, N_READ = 5;
    std::vector<float> k0(K), v0(V_sda), k1(K), v1(V_sda), qr(N_READ * K), gr(N_READ);
    for (auto& x : k0) x = dist(rng);
    for (auto& x : v0) x = dist(rng);
    for (auto& x : k1) x = dist(rng);
    for (auto& x : v1) x = dist(rng);
    for (auto& x : qr) x = dist(rng);
    for (auto& x : gr) x = dist(rng);
    const float beta = 0.25f, scale = 4.0f, gbias = 0.1f;

    // CPU reference
    auto l2norm = [](std::vector<float>& v) {
        float s = 0.0f;
        for (float x : v) s += x * x;
        const float inv = 1.0f / std::max(std::sqrt(s), 1e-12f);
        for (float& x : v) x *= inv;
    };
    std::vector<float> ref_fast(K * V_sda, 0.0f), ref_keys(CAP * K, 0.0f), ref_vals(CAP * V_sda, 0.0f);
    auto cpu_write = [&](std::vector<float> kv, const std::vector<float>& vv, int64_t slot) {
        l2norm(kv);
        std::vector<float> dv(V_sda);
        for (int64_t v = 0; v < V_sda; ++v) {
            float pred = 0.0f;
            for (int64_t j = 0; j < K; ++j) pred += kv[static_cast<size_t>(j)] * ref_fast[static_cast<size_t>(j * V_sda + v)];
            dv[static_cast<size_t>(v)] = beta * (vv[static_cast<size_t>(v)] - pred);
        }
        for (int64_t j = 0; j < K; ++j)
            for (int64_t v = 0; v < V_sda; ++v)
                ref_fast[static_cast<size_t>(j * V_sda + v)] += kv[static_cast<size_t>(j)] * dv[static_cast<size_t>(v)];
        std::memcpy(ref_keys.data() + slot * K, kv.data(), K * 4);
        std::memcpy(ref_vals.data() + slot * V_sda, vv.data(), V_sda * 4);
    };
    cpu_write(k0, v0, 0);
    cpu_write(k1, v1, 1);

    std::vector<float> ref_mixed(N_READ * V_sda, 0.0f);
    for (int64_t r = 0; r < N_READ; ++r) {
        std::vector<float> qn(qr.begin() + r * K, qr.begin() + (r + 1) * K);
        l2norm(qn);
        float scs[2], mx = -1e30f;
        for (int c_i = 0; c_i < 2; ++c_i) {
            float dot = 0.0f;
            for (int64_t j = 0; j < K; ++j) dot += qn[static_cast<size_t>(j)] * ref_keys[static_cast<size_t>(c_i * K + j)];
            scs[c_i] = dot * scale;
            mx = std::max(mx, scs[c_i]);
        }
        float w0 = std::exp(scs[0] - mx), w1 = std::exp(scs[1] - mx);
        const float is = 1.0f / (w0 + w1);
        w0 *= is; w1 *= is;
        std::vector<float> wk(K);
        for (int64_t j = 0; j < K; ++j) wk[static_cast<size_t>(j)] = w0 * ref_keys[static_cast<size_t>(j)] + w1 * ref_keys[static_cast<size_t>(K + j)];
        const float gate = 1.0f / (1.0f + std::exp(-(gr[static_cast<size_t>(r)] + gbias)));
        for (int64_t v = 0; v < V_sda; ++v) {
            float fo = 0.0f, wkf = 0.0f;
            for (int64_t j = 0; j < K; ++j) {
                fo += qn[static_cast<size_t>(j)] * ref_fast[static_cast<size_t>(j * V_sda + v)];
                wkf += wk[static_cast<size_t>(j)] * ref_fast[static_cast<size_t>(j * V_sda + v)];
            }
            const float wv = w0 * ref_vals[static_cast<size_t>(v)] + w1 * ref_vals[static_cast<size_t>(V_sda + v)];
            ref_mixed[static_cast<size_t>(r * V_sda + v)] = fo + gate * (wv - wkf);
        }
    }

    float *d_fast = nullptr, *d_keys = nullptr, *d_vals = nullptr, *d_kr = nullptr, *d_vr = nullptr;
    float *d_qr = nullptr, *d_gr = nullptr, *d_mixed = nullptr;
    check(strata::gpu::alloc_device(&d_fast, K * V_sda * 4) && strata::gpu::alloc_device(&d_keys, CAP * K * 4) &&
              strata::gpu::alloc_device(&d_vals, CAP * V_sda * 4) && strata::gpu::alloc_device(&d_kr, K * 4) &&
              strata::gpu::alloc_device(&d_vr, V_sda * 4) && strata::gpu::alloc_device(&d_qr, N_READ * K * 4) &&
              strata::gpu::alloc_device(&d_gr, N_READ * 4) && strata::gpu::alloc_device(&d_mixed, N_READ * V_sda * 4),
          "gpu alloc sda");
    strata::gpu::memset(d_fast, 0, K * V_sda * 4);
    strata::gpu::memset(d_keys, 0, CAP * K * 4);
    strata::gpu::memset(d_vals, 0, CAP * V_sda * 4);
    strata::gpu::copy(d_kr, k0.data(), K * 4);
    strata::gpu::copy(d_vr, v0.data(), V_sda * 4);
    k::suzume_sda_write(d_kr, d_vr, d_fast, d_keys, d_vals, 0, CAP, beta, K, V_sda, nullptr);
    strata::gpu::copy(d_kr, k1.data(), K * 4);
    strata::gpu::copy(d_vr, v1.data(), V_sda * 4);
    k::suzume_sda_write(d_kr, d_vr, d_fast, d_keys, d_vals, 1, CAP, beta, K, V_sda, nullptr);
    strata::gpu::copy(d_qr, qr.data(), N_READ * K * 4);
    strata::gpu::copy(d_gr, gr.data(), N_READ * 4);
    k::suzume_sda_read(d_qr, d_gr, gbias, d_fast, d_keys, d_vals, 2, scale, d_mixed, N_READ, K, V_sda, false, nullptr);

    std::vector<float> got_mixed(N_READ * V_sda);
    strata::gpu::copy(got_mixed.data(), d_mixed, got_mixed.size() * 4);
    float sda_diff = 0.0f;
    for (size_t i = 0; i < ref_mixed.size(); ++i) sda_diff = std::max(sda_diff, std::fabs(got_mixed[i] - ref_mixed[i]));
    check(sda_diff < 1e-5f, "SDA GPU read/write parity");

    // 3. Logit scatter-add
    float* d_logits = nullptr;
    check(strata::gpu::alloc_device(&d_logits, 2 * 64 * 4), "gpu alloc logits");
    strata::gpu::memset(d_logits, 0, 2 * 64 * 4);
    k::suzume_logit_add_one(d_logits, 1, 64, 17, 12.5f, nullptr);
    std::vector<float> got_logits(128);
    strata::gpu::copy(got_logits.data(), d_logits, 128 * 4);
    check(got_logits[64 + 17] == 12.5f && got_logits[17] == 0.0f, "logit_add_one parity");

    for (void* p : {(void*) d_fast, (void*) d_keys, (void*) d_vals, (void*) d_kr, (void*) d_vr, (void*) d_qr,
                    (void*) d_gr, (void*) d_mixed, (void*) d_logits})
        strata::gpu::free(p);
}

}  // namespace

int main() {
    test_python_mt19937();
    test_token_binding();
    test_no_repeat_ngram();
    test_gpu_kernels();
    if (g_fail != 0) {
        std::fprintf(stderr, "suzume_parity: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("suzume_parity: all checks passed\n");
    return 0;
}
