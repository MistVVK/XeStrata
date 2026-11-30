// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/kernels/qsa_scan_bench.cpp - portable SYCL timing bench and self-check for QSA index scanning
// (native qsa_block_scores + qsa_block_topk[_with_current] vs Twindex compressed coarse-to-fine scan)
// at long decode contexts (32K / 128K / 262K), using distinct per-layer key arrays so L2 cache
// residency matches the real model.
#include "strata/core/gpu.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/twindex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace gpu = strata::gpu;

namespace {

template <class T>
T* upload_dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (!gpu::alloc_device(&d, h.size() * sizeof(T) + 64)) {
        std::fprintf(stderr, "qsa_scan_bench: alloc_device failed: %s\n", gpu::last_error());
        std::exit(2);
    }
    if (!gpu::copy(d, h.data(), h.size() * sizeof(T))) {
        std::fprintf(stderr, "qsa_scan_bench: copy failed: %s\n", gpu::last_error());
        std::exit(2);
    }
    return d;
}

template <class T>
T* upload_host_usm(const std::vector<T>& h) {
    void* p = nullptr;
    void* d = nullptr;
    if (!gpu::alloc_host(&p, h.size() * sizeof(T) + 64) || !gpu::device_pointer(&d, p)) {
        std::fprintf(stderr, "qsa_scan_bench: alloc_host failed: %s\n", gpu::last_error());
        std::exit(2);
    }
    std::memcpy(p, h.data(), h.size() * sizeof(T));
    return static_cast<T*>(d);
}

double measure_graph_ms(gpu::Stream cs, int reps, const std::function<void()>& body) {
    // Warm up >= 0.6 s so GPUs ramp from idle clocks before timing.
    const auto w0 = std::chrono::steady_clock::now();
    do {
        body();
        gpu::stream_sync(cs);
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.6);

    gpu::Graph* g = nullptr;
    bool graphed = false;
    if (gpu::begin_capture(cs)) {
        body();
        if (gpu::end_capture(cs, &g)) {
            graphed = true;
        } else {
            gpu::abandon_capture(cs);
        }
    }
    if (graphed) {
        for (int i = 0; i < 3; ++i) gpu::graph_launch(g, cs);
        gpu::stream_sync(cs);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) gpu::graph_launch(g, cs);
        gpu::stream_sync(cs);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        gpu::graph_destroy(g);
        return ms / (double) reps;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) body();
    gpu::stream_sync(cs);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ms / (double) reps;
}

// Synthetic QSA keys with shared pre-RoPE mean `mu` + orthonormal 64-D residual subspace (matches real indexer structure).
struct SynthTwindexData {
    std::vector<float> mu;       // [128]
    std::vector<float> proj_a;   // [64, 128] (orthonormal rows)
    std::vector<float> proj_bt;  // [64, 128] (= proj_a for orthonormal basis)
    std::vector<float> pooled;   // [max_blocks, 128]
    std::vector<float> dead;     // [128]
};

SynthTwindexData make_synth_data(int64_t max_blocks, const k::TwindexRopeArgs& rope, uint32_t seed,
                                 bool add_ties = false) {
    constexpr int D = k::kTwindexIdxDim;
    constexpr int P = k::kTwindexProjDim;
    constexpr int RPAIRS = k::kTwindexRotPairs;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    SynthTwindexData out;
    out.mu.resize(D);
    for (float& x : out.mu) x = 0.8f * dist(rng);

    // Orthonormal 64x128 projection matrix via Gram-Schmidt so B^T = A gives exact rank-64 reconstruction.
    out.proj_a.assign(static_cast<size_t>(P) * D, 0.0f);
    for (int j = 0; j < P; ++j) {
        float* row = out.proj_a.data() + static_cast<size_t>(j) * D;
        for (int d = 0; d < D; ++d) row[d] = dist(rng);
        for (int prev = 0; prev < j; ++prev) {
            const float* pr = out.proj_a.data() + static_cast<size_t>(prev) * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += static_cast<double>(row[d]) * pr[d];
            for (int d = 0; d < D; ++d) row[d] -= static_cast<float>(dot) * pr[d];
        }
        double norm = 0.0;
        for (int d = 0; d < D; ++d) norm += static_cast<double>(row[d]) * row[d];
        const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(norm, 1e-12)));
        for (int d = 0; d < D; ++d) row[d] *= inv;
    }
    out.proj_bt = out.proj_a;

    out.pooled.assign(static_cast<size_t>(max_blocks) * D, 0.0f);
    std::vector<float> z(P);
    for (int64_t b = 0; b < max_blocks; ++b) {
        float* kp = out.pooled.data() + static_cast<size_t>(b) * D;
        // Apply forward RoPE to mu at pos = pos_base + 4*b.
        for (int pair = 0; pair < RPAIRS; ++pair) {
            const float ang = static_cast<float>(rope.pos_base + 4 * static_cast<int32_t>(b)) * rope.inv_freq[pair];
            float c = std::cos(ang) * rope.mscale;
            float s = std::sin(ang) * rope.mscale;
            if (rope.bf16_table) {
                uint32_t uc = 0, us = 0;
                std::memcpy(&uc, &c, 4);
                std::memcpy(&us, &s, 4);
                uc = (uc + ((uc >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
                us = (us + ((us >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
                std::memcpy(&c, &uc, 4);
                std::memcpy(&s, &us, 4);
            }
            kp[pair] = out.mu[pair] * c - out.mu[pair + RPAIRS] * s;
            kp[pair + RPAIRS] = out.mu[pair] * s + out.mu[pair + RPAIRS] * c;
        }
        for (int d = 64; d < D; ++d) kp[d] = out.mu[d];
        // Add low-rank signal in span(A) + tiny orthogonal noise.
        const float amp = (b % 37 == 0) ? 1.8f : 0.45f;
        for (int j = 0; j < P; ++j) z[j] = amp * dist(rng);
        for (int j = 0; j < P; ++j) {
            const float* arow = out.proj_a.data() + static_cast<size_t>(j) * D;
            for (int d = 0; d < D; ++d) kp[d] += z[j] * arow[d];
        }
        for (int d = 0; d < D; ++d) kp[d] += 0.02f * dist(rng);
    }
    if (add_ties && max_blocks >= 200) {
        // Duplicate several blocks identically so exact-score tie-breaking is exercised.
        for (int64_t b = 100; b < 160; ++b)
            std::memcpy(out.pooled.data() + static_cast<size_t>(b) * D,
                        out.pooled.data() + static_cast<size_t>(100) * D, D * sizeof(float));
    }
    out.dead.resize(D);
    for (float& x : out.dead) x = dist(rng);
    return out;
}

struct TwindexFixture {
    k::TwindexLayerBufs layer;
    k::TwindexScratch sc;
    void* sc_mem = nullptr;
    float* d_mu = nullptr;
    float* d_a = nullptr;
    float* d_bt = nullptr;
    float* h_pooled = nullptr;
    void* d_codes = nullptr;
    uint32_t* d_scales = nullptr;
    float* d_hot_keys = nullptr;
    int32_t* d_hot_tags = nullptr;
    int32_t* d_hot_claim = nullptr;
    int32_t* d_hot_rr = nullptr;

    void init(const SynthTwindexData& data, int64_t max_blocks, int64_t max_nq, int64_t cand_m, int64_t hot_cap,
              k::TwindexFmt fmt, const k::TwindexRopeArgs& rope, gpu::Stream cs) {
        d_mu = upload_dev(data.mu);
        d_a = upload_dev(data.proj_a);
        d_bt = upload_dev(data.proj_bt);
        h_pooled = upload_host_usm(data.pooled);
        const uint64_t cb = k::twindex_codes_bytes(max_blocks, fmt);
        const uint64_t sb = k::twindex_scales_bytes(max_blocks, fmt);
        if (!gpu::alloc_device(&d_codes, static_cast<size_t>(cb))) std::exit(2);
        if (sb > 0 && !gpu::alloc_device(&d_scales, static_cast<size_t>(sb))) std::exit(2);
        if (hot_cap > 0) {
            if (!gpu::alloc_device(&d_hot_keys, static_cast<size_t>(hot_cap) * k::kTwindexIdxDim * sizeof(float)) ||
                !gpu::alloc_device(&d_hot_tags, static_cast<size_t>(hot_cap) * sizeof(int32_t)) ||
                !gpu::alloc_device(&d_hot_claim, static_cast<size_t>(hot_cap) * sizeof(int32_t)) ||
                !gpu::alloc_device(&d_hot_rr, static_cast<size_t>(hot_cap / k::kTwindexHotWays) * sizeof(int32_t)))
                std::exit(2);
        }
        const uint64_t sc_b = k::twindex_scratch_bytes(max_nq, max_blocks, cand_m);
        if (!gpu::alloc_device(&sc_mem, static_cast<size_t>(sc_b))) std::exit(2);
        k::twindex_scratch_init(max_nq, max_blocks, cand_m, sc_mem, sc);
        k::twindex_scratch_reset(sc, cs);

        layer.mu = d_mu;
        layer.proj_a = d_a;
        layer.proj_bt = d_bt;
        layer.host_pooled = h_pooled;
        layer.codes = d_codes;
        layer.scales = d_scales;
        layer.hot_keys = d_hot_keys;
        layer.hot_tags = d_hot_tags;
        layer.hot_claim = d_hot_claim;
        layer.hot_rr = d_hot_rr;
        layer.max_blocks = max_blocks;
        layer.hot_cap = hot_cap;
        layer.fmt = fmt;

        k::twindex_reset_hot(layer, cs);
        k::twindex_compress_range(layer, 0, max_blocks, rope, cs);
        gpu::stream_sync(cs);
    }

    void free_all() {
        gpu::free(sc_mem);
        gpu::free(d_mu);
        gpu::free(d_a);
        gpu::free(d_bt);
        gpu::free(h_pooled);
        gpu::free(d_codes);
        gpu::free(d_scales);
        gpu::free(d_hot_keys);
        gpu::free(d_hot_tags);
        gpu::free(d_hot_claim);
        gpu::free(d_hot_rr);
    }
};

int run_selftest(gpu::Stream cs) {
    const k::QsaShapes s = k::qsa_real_shapes();
    k::RopeScaling rs_f1;
    rs_f1.freq_base = 1e7;
    k::RopeScaling rs_f2;
    rs_f2.type = k::RopeScalingType::YaRN;
    rs_f2.freq_base = 1e7;
    rs_f2.factor = 2.0;
    rs_f2.orig_ctx = 262144.0;
    rs_f2.ext_factor = 1.0;

    const k::TwindexRopeArgs rope_f1 = k::twindex_make_rope_args(rs_f1, 64, false, 0);
    const k::TwindexRopeArgs rope_f2 = k::twindex_make_rope_args(rs_f2, 64, true, 0);

    // ---- 1. Exact bit-parity tests for n_kv <= 2051 and n_bid <= cand_m (both F1 and F2, ties, nq=1 & 4) ----
    {
        const int64_t max_blocks = 1280;
        const int64_t cand_m = 1280;
        const SynthTwindexData data = make_synth_data(max_blocks, rope_f1, 101, true);
        TwindexFixture fx;
        fx.init(data, max_blocks, 4, cand_m, 512, k::TwindexFmt::Nvfp4, rope_f1, cs);
        float* d_pooled_ref = upload_dev(data.pooled);
        float* d_dead = upload_dev(data.dead);

        std::mt19937 rng(202);  // NOLINT(bugprone-random-generator-seed): reproducible parity fixture.
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_q(static_cast<size_t>(4 * s.idx_n_head * s.idx_dim));
        for (float& x : h_q) x = dist(rng);
        float* d_q = upload_dev(h_q);

        const int64_t cap = s.idx_top_k + s.idx_block;
        float* d_scores = nullptr;
        int32_t* d_ids_ref = nullptr;
        int32_t* d_ids_tw = nullptr;
        int32_t* d_steps_ref = nullptr;
        int32_t* d_steps_tw = nullptr;
        if (!gpu::alloc_device(&d_scores, static_cast<size_t>(4 * max_blocks) * sizeof(float)) ||
            !gpu::alloc_device(&d_ids_ref, static_cast<size_t>(4 * cap) * sizeof(int32_t)) ||
            !gpu::alloc_device(&d_ids_tw, static_cast<size_t>(4 * cap) * sizeof(int32_t)) ||
            !gpu::alloc_device(&d_steps_ref, static_cast<size_t>(4 * k::kStepCount) * sizeof(int32_t)) ||
            !gpu::alloc_device(&d_steps_tw, static_cast<size_t>(4 * k::kStepCount) * sizeof(int32_t)))
            return 2;

        const int64_t test_nkvs[] = {1, 17, 2048, 2049, 2051, 2052, 2053, 2054, 2055, 3500, 4096, 5119};
        for (const bool with_current : {false, true}) {
            for (const int64_t nq : {1, 4}) {
                for (const int64_t n_kv0 : test_nkvs) {
                    if (n_kv0 + nq > max_blocks * 4) continue;
                    std::vector<int32_t> h_steps(static_cast<size_t>(nq * k::kStepCount));
                    for (int64_t qi = 0; qi < nq; ++qi)
                        k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, n_kv0 - 1 + qi, s);
                    gpu::copy(d_steps_ref, h_steps.data(), h_steps.size() * sizeof(int32_t));
                    gpu::copy(d_steps_tw, h_steps.data(), h_steps.size() * sizeof(int32_t));
                    gpu::memset(d_ids_ref, 0xCC, static_cast<size_t>(nq * cap) * sizeof(int32_t));
                    gpu::memset(d_ids_tw, 0xDD, static_cast<size_t>(nq * cap) * sizeof(int32_t));

                    k::qsa_block_scores(d_pooled_ref, d_dead, d_q, d_steps_ref, nq, max_blocks, s, d_scores, cs);
                    if (with_current)
                        k::qsa_block_topk_with_current(d_scores, d_steps_ref, nq, max_blocks, cap, s, d_ids_ref, cs);
                    else
                        k::qsa_block_topk(d_scores, d_steps_ref, nq, max_blocks, cap, s, d_ids_ref, cs);

                    k::twindex_select(fx.layer, d_dead, d_q, d_steps_tw, nq, cap, cand_m, with_current, s, rope_f1,
                                      fx.sc, d_ids_tw, cs);
                    gpu::stream_sync(cs);

                    std::vector<int32_t> st_ref(h_steps.size()), st_tw(h_steps.size());
                    std::vector<int32_t> ids_ref(static_cast<size_t>(nq * cap)), ids_tw(static_cast<size_t>(nq * cap));
                    gpu::copy(st_ref.data(), d_steps_ref, st_ref.size() * sizeof(int32_t));
                    gpu::copy(st_tw.data(), d_steps_tw, st_tw.size() * sizeof(int32_t));
                    gpu::copy(ids_ref.data(), d_ids_ref, ids_ref.size() * sizeof(int32_t));
                    gpu::copy(ids_tw.data(), d_ids_tw, ids_tw.size() * sizeof(int32_t));

                    for (int64_t qi = 0; qi < nq; ++qi) {
                        const int64_t kv_i = n_kv0 + qi;
                        const int32_t w_ref = st_ref[static_cast<size_t>(qi * k::kStepCount + k::kStepWidth)];
                        const int32_t w_tw = st_tw[static_cast<size_t>(qi * k::kStepCount + k::kStepWidth)];
                        if (w_ref != w_tw) {
                            std::fprintf(stderr, "FAIL exact width: wc=%d nq=%lld n_kv=%lld qi=%lld ref=%d tw=%d\n",
                                         (int) with_current, (long long) nq, (long long) kv_i, (long long) qi,
                                         w_ref, w_tw);
                            return 1;
                        }
                        for (int32_t j = 0; j < w_ref; ++j) {
                            const int32_t a = ids_ref[static_cast<size_t>(qi * cap + j)];
                            const int32_t b = ids_tw[static_cast<size_t>(qi * cap + j)];
                            if (a != b) {
                                std::fprintf(stderr,
                                             "FAIL exact id: wc=%d nq=%lld n_kv=%lld qi=%lld j=%d ref=%d tw=%d\n",
                                             (int) with_current, (long long) nq, (long long) kv_i,
                                             (long long) qi, j, a, b);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
        std::printf("PASS [1/4] bit-exact parity for n_kv <= 2051 and n_bid <= M (F1 & F2, ties, nq=1/4)\n");
        gpu::free(d_pooled_ref);
        gpu::free(d_dead);
        gpu::free(d_q);
        gpu::free(d_scores);
        gpu::free(d_ids_ref);
        gpu::free(d_ids_tw);
        gpu::free(d_steps_ref);
        gpu::free(d_steps_tw);
        fx.free_all();
    }

    // ---- 2. Long-context screening (32K = 8192 blocks, M=1280) across NVFP4/FP16/BF16, nq=1 & 4, F1 & F2 ----
    for (const bool with_current : {false, true}) {
        const k::TwindexRopeArgs& rope = with_current ? rope_f2 : rope_f1;
        const int64_t ctx = 32768;
        const int64_t max_blocks = ctx / 4 + 2;
        const int64_t cand_m = 1280;
        const int64_t cap = s.idx_top_k + s.idx_block;

        const SynthTwindexData data = make_synth_data(max_blocks, rope, with_current ? 404 : 303);
        float* d_pooled_ref = upload_dev(data.pooled);
        float* d_dead = upload_dev(data.dead);
        std::mt19937 rng(505);  // NOLINT(bugprone-random-generator-seed): reproducible parity fixture.
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_q(static_cast<size_t>(4 * s.idx_n_head * s.idx_dim));
        std::vector<float> h_q2(static_cast<size_t>(4 * s.idx_n_head * s.idx_dim));
        for (float& x : h_q) x = dist(rng);
        for (float& x : h_q2) x = dist(rng);
        float* d_q = upload_dev(h_q);
        float* d_q2 = upload_dev(h_q2);

        for (const int64_t nq : {1, 4}) {
            std::vector<int32_t> h_steps(static_cast<size_t>(nq * k::kStepCount));
            for (int64_t qi = 0; qi < nq; ++qi)
                k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, ctx - nq + qi, s);
            int32_t* d_steps_ref = upload_dev(h_steps);
            float* d_scores = nullptr;
            int32_t* d_ids_ref = nullptr;
            if (!gpu::alloc_device(&d_scores, static_cast<size_t>(nq * max_blocks) * sizeof(float)) ||
                !gpu::alloc_device(&d_ids_ref, static_cast<size_t>(nq * cap) * sizeof(int32_t)))
                return 2;
            k::qsa_block_scores(d_pooled_ref, d_dead, d_q2, d_steps_ref, nq, max_blocks, s, d_scores, cs);
            if (with_current)
                k::qsa_block_topk_with_current(d_scores, d_steps_ref, nq, max_blocks, cap, s, d_ids_ref, cs);
            else
                k::qsa_block_topk(d_scores, d_steps_ref, nq, max_blocks, cap, s, d_ids_ref, cs);
            gpu::stream_sync(cs);

            std::vector<int32_t> st_ref(h_steps.size()), ids_ref(static_cast<size_t>(nq * cap));
            gpu::copy(st_ref.data(), d_steps_ref, st_ref.size() * sizeof(int32_t));
            gpu::copy(ids_ref.data(), d_ids_ref, ids_ref.size() * sizeof(int32_t));

            for (const k::TwindexFmt fmt : {k::TwindexFmt::Nvfp4, k::TwindexFmt::Fp16, k::TwindexFmt::Bf16}) {
                TwindexFixture fx_hot, fx_nohot;
                fx_hot.init(data, max_blocks, nq, cand_m, 2048, fmt, rope, cs);
                fx_nohot.init(data, max_blocks, nq, cand_m, 0, fmt, rope, cs);
                int32_t* d_steps_a = upload_dev(h_steps);
                int32_t* d_steps_b = upload_dev(h_steps);
                int32_t* d_ids_a = nullptr;
                int32_t* d_ids_b = nullptr;
                if (!gpu::alloc_device(&d_ids_a, static_cast<size_t>(nq * cap) * sizeof(int32_t)) ||
                    !gpu::alloc_device(&d_ids_b, static_cast<size_t>(nq * cap) * sizeof(int32_t)))
                    return 2;

                // Run 5 iterations shifting query from d_q -> d_q2 to exercise 4-way hot fills, hits, and evictions.
                for (int it = 0; it < 5; ++it) {
                    const float* cur_q = (it < 2) ? d_q : d_q2;
                    gpu::copy(d_steps_a, h_steps.data(), h_steps.size() * sizeof(int32_t));
                    gpu::copy(d_steps_b, h_steps.data(), h_steps.size() * sizeof(int32_t));
                    k::twindex_select(fx_hot.layer, d_dead, cur_q, d_steps_a, nq, cap, cand_m, with_current, s, rope,
                                      fx_hot.sc, d_ids_a, cs);
                    k::twindex_select(fx_nohot.layer, d_dead, cur_q, d_steps_b, nq, cap, cand_m, with_current, s, rope,
                                      fx_nohot.sc, d_ids_b, cs);
                }
                gpu::stream_sync(cs);

                std::vector<int32_t> st_a(h_steps.size()), st_b(h_steps.size());
                std::vector<int32_t> ids_a(static_cast<size_t>(nq * cap)), ids_b(static_cast<size_t>(nq * cap));
                gpu::copy(st_a.data(), d_steps_a, st_a.size() * sizeof(int32_t));
                gpu::copy(st_b.data(), d_steps_b, st_b.size() * sizeof(int32_t));
                gpu::copy(ids_a.data(), d_ids_a, ids_a.size() * sizeof(int32_t));
                gpu::copy(ids_b.data(), d_ids_b, ids_b.size() * sizeof(int32_t));

                double recall_sum = 0.0;
                for (int64_t qi = 0; qi < nq; ++qi) {
                    const int32_t w_ref = st_ref[static_cast<size_t>(qi * k::kStepCount + k::kStepWidth)];
                    const int32_t w_a = st_a[static_cast<size_t>(qi * k::kStepCount + k::kStepWidth)];
                    const int32_t w_b = st_b[static_cast<size_t>(qi * k::kStepCount + k::kStepWidth)];
                    if (w_a != w_b) {
                        std::fprintf(stderr, "FAIL hot vs nohot width mismatch: wc=%d nq=%lld fmt=%d w_a=%d w_b=%d\n",
                                     (int) with_current, (long long) nq, (int) fmt, w_a, w_b);
                        return 1;
                    }
                    std::set<int32_t> ref_set;
                    for (int32_t j = 0; j < w_ref; ++j) ref_set.insert(ids_ref[static_cast<size_t>(qi * cap + j)]);
                    int32_t hit = 0;
                    for (int32_t j = 0; j < w_a; ++j) {
                        const int32_t v = ids_a[static_cast<size_t>(qi * cap + j)];
                        if (v != ids_b[static_cast<size_t>(qi * cap + j)]) {
                            std::fprintf(stderr, "FAIL hot vs nohot id mismatch: wc=%d nq=%lld fmt=%d j=%d\n",
                                         (int) with_current, (long long) nq, (int) fmt, j);
                            return 1;
                        }
                        if (j > 0 && v <= ids_a[static_cast<size_t>(qi * cap + j - 1)]) {
                            std::fprintf(stderr, "FAIL non-ascending/duplicate id at j=%d: %d <= %d\n", j, v,
                                         ids_a[static_cast<size_t>(qi * cap + j - 1)]);
                            return 1;
                        }
                        if (ref_set.count(v)) ++hit;
                    }
                    recall_sum += static_cast<double>(hit) / static_cast<double>(w_ref);
                }
                const double mean_rec = recall_sum / static_cast<double>(nq);
                if (mean_rec < 0.99) {
                    std::fprintf(stderr, "FAIL long-context recall too low: wc=%d nq=%lld fmt=%d recall=%.4f\n",
                                 (int) with_current, (long long) nq, (int) fmt, mean_rec);
                    return 1;
                }
                gpu::free(d_steps_a);
                gpu::free(d_steps_b);
                gpu::free(d_ids_a);
                gpu::free(d_ids_b);
                fx_hot.free_all();
                fx_nohot.free_all();
            }
            gpu::free(d_steps_ref);
            gpu::free(d_scores);
            gpu::free(d_ids_ref);
        }
        gpu::free(d_pooled_ref);
        gpu::free(d_dead);
        gpu::free(d_q);
        gpu::free(d_q2);
    }
    std::printf("PASS [2/4] 32K screening (NVFP4/FP16/BF16, nq=1/4, F1 & F2, 4-way hot==nohot bit-exact, recall >= 99%%)\n");

    // ---- 3. Online twindex_compress_steps vs twindex_compress_range bit-exactness ----
    {
        const int64_t max_blocks = 128;
        const SynthTwindexData data = make_synth_data(max_blocks, rope_f1, 606);
        TwindexFixture fx_range, fx_steps;
        fx_range.init(data, max_blocks, 1, 1280, 512, k::TwindexFmt::Nvfp4, rope_f1, cs);
        fx_steps.init(data, max_blocks, 1, 1280, 512, k::TwindexFmt::Nvfp4, rope_f1, cs);
        gpu::memset(fx_steps.d_codes, 0, static_cast<size_t>(k::twindex_codes_bytes(max_blocks, k::TwindexFmt::Nvfp4)));
        gpu::memset(fx_steps.d_scales, 0,
                    static_cast<size_t>(k::twindex_scales_bytes(max_blocks, k::TwindexFmt::Nvfp4)));
        std::vector<int32_t> pos(static_cast<size_t>(max_blocks * 4));
        for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>(i);
        int32_t* d_pos = upload_dev(pos);
        for (int64_t p0 = 0; p0 < max_blocks * 4; p0 += 4)
            k::twindex_compress_steps(fx_steps.layer, d_pos + p0, 1, 4, max_blocks * 4, rope_f1, cs);
        gpu::stream_sync(cs);

        const size_t cb = static_cast<size_t>(k::twindex_codes_bytes(max_blocks, k::TwindexFmt::Nvfp4));
        const size_t sb = static_cast<size_t>(k::twindex_scales_bytes(max_blocks, k::TwindexFmt::Nvfp4));
        std::vector<uint8_t> c1(cb), c2(cb);
        std::vector<uint32_t> s1(sb / 4), s2(sb / 4);
        gpu::copy(c1.data(), fx_range.d_codes, cb);
        gpu::copy(c2.data(), fx_steps.d_codes, cb);
        gpu::copy(s1.data(), fx_range.d_scales, sb);
        gpu::copy(s2.data(), fx_steps.d_scales, sb);
        if (c1 != c2 || s1 != s2) {
            std::fprintf(stderr, "FAIL compress_steps != compress_range\n");
            return 1;
        }
        gpu::free(d_pos);
        fx_range.free_all();
        fx_steps.free_all();
    }
    std::printf("PASS [3/4] twindex_compress_steps bit-exact vs twindex_compress_range\n");

    // ---- 4. SYCL graph capture & multi-replay parity (nq=1 and nq=4) ----
    {
        const int64_t ctx = 16384;
        const int64_t max_blocks = ctx / 4 + 2;
        const int64_t cand_m = 1280;
        const int64_t cap = s.idx_top_k + s.idx_block;
        const SynthTwindexData data = make_synth_data(max_blocks, rope_f1, 707);
        TwindexFixture fx;
        fx.init(data, max_blocks, 4, cand_m, 2048, k::TwindexFmt::Nvfp4, rope_f1, cs);
        float* d_dead = upload_dev(data.dead);
        std::mt19937 rng(808);  // NOLINT(bugprone-random-generator-seed): reproducible parity fixture.
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> h_q(static_cast<size_t>(4 * s.idx_n_head * s.idx_dim));
        for (float& x : h_q) x = dist(rng);
        float* d_q = upload_dev(h_q);
        std::vector<int32_t> h_steps(static_cast<size_t>(4 * k::kStepCount));
        for (int64_t qi = 0; qi < 4; ++qi) k::qsa_step_fill(h_steps.data() + qi * k::kStepCount, ctx - 4 + qi, s);
        int32_t* d_steps = upload_dev(h_steps);
        int32_t* d_ids_eager = nullptr;
        int32_t* d_ids_graph = nullptr;
        if (!gpu::alloc_device(&d_ids_eager, static_cast<size_t>(4 * cap) * sizeof(int32_t)) ||
            !gpu::alloc_device(&d_ids_graph, static_cast<size_t>(4 * cap) * sizeof(int32_t)))
            return 2;

        bool graphed_any = false;
        for (const int64_t nq_g : {1, 4}) {
            k::twindex_select(fx.layer, d_dead, d_q, d_steps, nq_g, cap, cand_m, false, s, rope_f1, fx.sc,
                              d_ids_eager, cs);
            gpu::stream_sync(cs);

            gpu::Graph* g = nullptr;
            if (gpu::begin_capture(cs)) {
                graphed_any = true;
                k::twindex_select(fx.layer, d_dead, d_q, d_steps, nq_g, cap, cand_m, false, s, rope_f1, fx.sc,
                                  d_ids_graph, cs);
                if (!gpu::end_capture(cs, &g)) {
                    gpu::abandon_capture(cs);
                    std::fprintf(stderr, "FAIL graph capture nq=%lld\n", (long long) nq_g);
                    return 1;
                }
                for (int r = 0; r < 3; ++r) gpu::graph_launch(g, cs);
                gpu::stream_sync(cs);
                gpu::graph_destroy(g);
                std::vector<int32_t> a(static_cast<size_t>(nq_g * cap)), b(static_cast<size_t>(nq_g * cap));
                gpu::copy(a.data(), d_ids_eager, a.size() * sizeof(int32_t));
                gpu::copy(b.data(), d_ids_graph, b.size() * sizeof(int32_t));
                for (int64_t qi = 0; qi < nq_g; ++qi) {
                    const int32_t w = h_steps[static_cast<size_t>(qi * k::kStepCount + k::kStepWidth)];
                    for (int32_t j = 0; j < w; ++j)
                        if (a[static_cast<size_t>(qi * cap + j)] != b[static_cast<size_t>(qi * cap + j)]) {
                            std::fprintf(stderr, "FAIL graph replay mismatch at nq=%lld qi=%lld j=%d\n",
                                         (long long) nq_g, (long long) qi, j);
                            return 1;
                        }
                }
            }
        }
        if (graphed_any) std::printf("PASS [4/4] SYCL graph capture & 3x replay bit-exact (nq=1/4)\n");
        else std::printf("SKIP [4/4] SYCL graph capture unsupported on this backend\n");
        gpu::free(d_dead);
        gpu::free(d_q);
        gpu::free(d_steps);
        gpu::free(d_ids_eager);
        gpu::free(d_ids_graph);
        fx.free_all();
    }
    return 0;
}

void bench_ctx(gpu::Stream cs, int64_t ctx, int64_t nq, bool with_current, int layers, int reps, bool run_twindex) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = ctx / s.idx_block + 2;
    const int64_t cap = with_current ? (s.idx_top_k + s.idx_block) : k::qsa_selection_width(k::kTopkMaxCells, s);
    k::RopeScaling rs;
    rs.freq_base = 1e7;
    if (with_current) {
        rs.type = k::RopeScalingType::YaRN;
        rs.factor = 2.0;
        rs.orig_ctx = 262144.0;
        rs.ext_factor = 1.0;
    }
    const k::TwindexRopeArgs rope = k::twindex_make_rope_args(rs, 64, with_current, 0);
    const SynthTwindexData data = make_synth_data(max_blocks, rope, 42);

    std::mt19937 rng(99);  // NOLINT(bugprone-random-generator-seed): reproducible bench fixture.
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> q(static_cast<size_t>(nq * s.idx_n_head * s.idx_dim));
    for (float& x : q) x = dist(rng);
    std::vector<int32_t> steps(static_cast<size_t>(nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i)
        k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx - nq + i, s);

    std::vector<float*> d_pooled(static_cast<size_t>(layers), nullptr);
    for (int l = 0; l < layers; ++l) d_pooled[static_cast<size_t>(l)] = upload_dev(data.pooled);
    float* d_dead = upload_dev(data.dead);
    float* d_q = upload_dev(q);
    int32_t* d_steps = upload_dev(steps);
    float* d_scores = nullptr;
    int32_t* d_ids = nullptr;
    if (!gpu::alloc_device(&d_scores, static_cast<size_t>(nq * max_blocks) * sizeof(float) + 64) ||
        !gpu::alloc_device(&d_ids, static_cast<size_t>(nq * cap) * sizeof(int32_t) + 64)) {
        std::fprintf(stderr, "qsa_scan_bench: scratch alloc failed\n");
        std::exit(2);
    }

    const auto run_scores = [&] {
        for (int l = 0; l < layers; ++l) {
            if (nq > 1 && !with_current)
                k::qsa_block_scores_rows(d_pooled[static_cast<size_t>(l)], d_dead, d_q, d_steps, nq, max_blocks, s,
                                         d_scores, cs);
            else
                k::qsa_block_scores(d_pooled[static_cast<size_t>(l)], d_dead, d_q, d_steps, nq, max_blocks, s, d_scores,
                                    cs);
        }
    };
    const auto run_topk = [&] {
        for (int l = 0; l < layers; ++l) {
            if (with_current)
                k::qsa_block_topk_with_current(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
            else
                k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
        }
    };
    const auto run_both = [&] {
        for (int l = 0; l < layers; ++l) {
            if (nq > 1 && !with_current)
                k::qsa_block_scores_rows(d_pooled[static_cast<size_t>(l)], d_dead, d_q, d_steps, nq, max_blocks, s,
                                         d_scores, cs);
            else
                k::qsa_block_scores(d_pooled[static_cast<size_t>(l)], d_dead, d_q, d_steps, nq, max_blocks, s, d_scores,
                                    cs);
            if (with_current)
                k::qsa_block_topk_with_current(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
            else
                k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, d_ids, cs);
        }
    };

    const double ms_scores = measure_graph_ms(cs, reps, run_scores);
    const double ms_topk = measure_graph_ms(cs, reps, run_topk);
    const double ms_both = measure_graph_ms(cs, reps, run_both);

    for (float* p : d_pooled) gpu::free(p);
    d_pooled.clear();

    if (!run_twindex) {
        const int64_t n_blk = ctx / s.idx_block;
        const double bytes_mb =
            static_cast<double>(layers) * static_cast<double>(n_blk) * static_cast<double>(s.idx_dim) * 4.0 / 1e6;
        std::printf("ctx=%-6lld nq=%-2lld mode=%-4s layers=%-2d: scores=%6.3f ms  topk=%6.3f ms  combined=%6.3f ms  "
                    "(%.1f MB scanned, %.1f GB/s eff on scores)\n",
                    (long long) ctx, (long long) nq, with_current ? "F2" : "F1", layers,
                    ms_scores, ms_topk, ms_both, bytes_mb, ms_scores > 0.0 ? bytes_mb / ms_scores : 0.0);
    } else {
        auto time_tw = [&](k::TwindexFmt fmt) -> double {
            const int64_t cand_m = 1280;
            const int64_t hot_cap = 4096;
            void* sc_mem = nullptr;
            k::TwindexScratch sc;
            if (!gpu::alloc_device(&sc_mem, static_cast<size_t>(k::twindex_scratch_bytes(nq, max_blocks, cand_m))))
                std::exit(2);
            k::twindex_scratch_init(nq, max_blocks, cand_m, sc_mem, sc);
            k::twindex_scratch_reset(sc, cs);

            float* d_mu = upload_dev(data.mu);
            float* d_a = upload_dev(data.proj_a);
            float* d_bt = upload_dev(data.proj_bt);
            float* h_pooled = upload_host_usm(data.pooled);

            std::vector<k::TwindexLayerBufs> lbs(static_cast<size_t>(layers));
            for (int l = 0; l < layers; ++l) {
                auto& lb = lbs[static_cast<size_t>(l)];
                lb.mu = d_mu;
                lb.proj_a = d_a;
                lb.proj_bt = d_bt;
                lb.host_pooled = h_pooled;
                lb.max_blocks = max_blocks;
                lb.hot_cap = hot_cap;
                lb.fmt = fmt;
                const uint64_t cb = k::twindex_codes_bytes(max_blocks, fmt);
                const uint64_t sb = k::twindex_scales_bytes(max_blocks, fmt);
                if (!gpu::alloc_device(&lb.codes, static_cast<size_t>(cb))) std::exit(2);
                if (sb > 0 && !gpu::alloc_device(&lb.scales, static_cast<size_t>(sb))) std::exit(2);
                if (!gpu::alloc_device(&lb.hot_keys, static_cast<size_t>(hot_cap) * k::kTwindexIdxDim * sizeof(float)) ||
                    !gpu::alloc_device(&lb.hot_tags, static_cast<size_t>(hot_cap) * sizeof(int32_t)) ||
                    !gpu::alloc_device(&lb.hot_claim, static_cast<size_t>(hot_cap) * sizeof(int32_t)) ||
                    !gpu::alloc_device(&lb.hot_rr, static_cast<size_t>(hot_cap / k::kTwindexHotWays) * sizeof(int32_t)))
                    std::exit(2);
                k::twindex_reset_hot(lb, cs);
                k::twindex_compress_range(lb, 0, max_blocks, rope, cs);
            }
            gpu::stream_sync(cs);

            const auto run_tw = [&] {
                for (int l = 0; l < layers; ++l)
                    k::twindex_select(lbs[static_cast<size_t>(l)], d_dead, d_q, d_steps, nq, cap, cand_m, with_current,
                                      s, rope, sc, d_ids, cs);
            };
            const double ms = measure_graph_ms(cs, reps, run_tw);
            for (auto& lb : lbs) {
                gpu::free(lb.codes);
                gpu::free(lb.scales);
                gpu::free(lb.hot_keys);
                gpu::free(lb.hot_tags);
                gpu::free(lb.hot_claim);
                gpu::free(lb.hot_rr);
            }
            gpu::free(h_pooled);
            gpu::free(d_mu);
            gpu::free(d_a);
            gpu::free(d_bt);
            gpu::free(sc_mem);
            return ms;
        };
        const double ms_nvfp4 = time_tw(k::TwindexFmt::Nvfp4);
        const double ms_fp16 = time_tw(k::TwindexFmt::Fp16);
        std::printf("ctx=%-6lld nq=%-2lld mode=%-4s L=%-2d: native=%6.3f ms (sc=%5.3f tk=%5.3f) | "
                    "twindex-nvfp4=%6.3f ms (%4.2fx) | twindex-fp16=%6.3f ms (%4.2fx)\n",
                    (long long) ctx, (long long) nq, with_current ? "F2" : "F1", layers, ms_both, ms_scores, ms_topk,
                    ms_nvfp4, ms_nvfp4 > 0.0 ? ms_both / ms_nvfp4 : 0.0, ms_fp16,
                    ms_fp16 > 0.0 ? ms_both / ms_fp16 : 0.0);
    }

    gpu::free(d_dead);
    gpu::free(d_q);
    gpu::free(d_steps);
    gpu::free(d_scores);
    gpu::free(d_ids);
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    bool twindex_bench = false;
    int reps = 25;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--selftest") selftest = true;
        else if (arg == "--twindex") twindex_bench = true;
        else reps = std::max(1, static_cast<int>(std::strtol(argv[i], nullptr, 10)));
    }
    auto& rt = strata::core::Runtime::get();
    const std::string dev = rt.device().get_info<sycl::info::device::name>();
    std::printf("qsa_scan_bench: device=%s mode=%s reps=%d\n", dev.c_str(),
                selftest ? "selftest" : (twindex_bench ? "twindex" : "native"), reps);
    gpu::Stream cs = gpu::stream_create();
    if (!cs) {
        std::fprintf(stderr, "qsa_scan_bench: stream_create failed\n");
        return 1;
    }
    if (selftest) {
        const int rc = run_selftest(cs);
        gpu::stream_destroy(cs);
        return rc;
    }
    const int64_t ctxs[] = {32768, 131072, 262144};
    for (const int64_t c : ctxs) {
        bench_ctx(cs, c, 1, false, 12, reps, twindex_bench);
        bench_ctx(cs, c, 4, false, 12, reps, twindex_bench);
        bench_ctx(cs, c, 1, true, 14, reps, twindex_bench);
    }
    gpu::stream_destroy(cs);
    return 0;
}
